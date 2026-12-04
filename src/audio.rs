use std::process::Stdio;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use tokio::io::AsyncReadExt;
use tokio::process::Command;
use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use tracing::{debug, info, warn};

use crate::session::Speaker;
use crate::vad::{FRAME_SAMPLES, SAMPLE_RATE, SpeechSegmenter, VadConfig};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioSourceInfo {
    pub index: String,
    pub name: String,
    pub driver: String,
    pub spec: String,
    pub state: String,
    pub is_monitor: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioDevicesSnapshot {
    pub default_sink: Option<String>,
    pub default_source: Option<String>,
    pub sources: Vec<AudioSourceInfo>,
}

/// Discovers PipeWire/PulseAudio sources via `pactl`.
pub async fn list_audio_devices() -> Result<AudioDevicesSnapshot> {
    let default_sink = run_pactl(&["get-default-sink"]).await.ok();
    let default_source = run_pactl(&["get-default-source"]).await.ok();
    let raw = run_pactl(&["list", "short", "sources"])
        .await
        .context("running `pactl list short sources`")?;

    let mut sources = Vec::new();
    for line in raw.lines() {
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() < 5 {
            continue;
        }
        let name = cols[1].trim().to_string();
        sources.push(AudioSourceInfo {
            index: cols[0].trim().to_string(),
            is_monitor: name.ends_with(".monitor"),
            name,
            driver: cols[2].trim().to_string(),
            spec: cols[3].trim().to_string(),
            state: cols[4].trim().to_string(),
        });
    }

    Ok(AudioDevicesSnapshot {
        default_sink,
        default_source,
        sources,
    })
}

async fn run_pactl(args: &[&str]) -> Result<String> {
    let out = Command::new("pactl")
        .args(args)
        .output()
        .await
        .with_context(|| format!("spawning pactl {:?}", args))?;
    if !out.status.success() {
        anyhow::bail!(
            "pactl {:?} failed: {}",
            args,
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

#[derive(Debug)]
pub struct CapturedUtterance {
    pub speaker: Speaker,
    pub wav_bytes: Vec<u8>,
    pub duration_ms: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct LevelUpdate {
    pub speaker: Speaker,
    pub level: f32,
    pub speaking: bool,
}

/// Manages one running `parec` capture worker for a single speaker channel.
pub struct ChannelCapture {
    stop_tx: tokio::sync::watch::Sender<bool>,
    handle: JoinHandle<()>,
}

impl ChannelCapture {
    pub fn spawn(
        speaker: Speaker,
        source: String,
        utterance_tx: mpsc::Sender<CapturedUtterance>,
        level_tx: mpsc::Sender<LevelUpdate>,
    ) -> Self {
        let (stop_tx, stop_rx) = tokio::sync::watch::channel(false);
        let handle = tokio::spawn(async move {
            capture_loop(speaker, source, utterance_tx, level_tx, stop_rx).await;
        });
        Self { stop_tx, handle }
    }

    pub async fn stop(self) {
        let _ = self.stop_tx.send(true);
        let mut handle = self.handle;
        if tokio::time::timeout(std::time::Duration::from_secs(2), &mut handle)
            .await
            .is_err()
        {
            handle.abort();
        }
    }
}

async fn flush_utterance(
    speaker: Speaker,
    segmenter: &mut SpeechSegmenter,
    utterance_tx: &mpsc::Sender<CapturedUtterance>,
) {
    if let Some(samples) = segmenter.flush() {
        let duration_ms = (samples.len() as u64 * 1000) / SAMPLE_RATE as u64;
        let wav_bytes = encode_pcm16_wav(&samples, SAMPLE_RATE);
        let _ = utterance_tx
            .send(CapturedUtterance {
                speaker,
                wav_bytes,
                duration_ms,
            })
            .await;
    }
}

async fn capture_loop(
    speaker: Speaker,
    source: String,
    utterance_tx: mpsc::Sender<CapturedUtterance>,
    level_tx: mpsc::Sender<LevelUpdate>,
    mut stop_rx: tokio::sync::watch::Receiver<bool>,
) {
    loop {
        if *stop_rx.borrow() {
            return;
        }
        info!(%speaker, %source, "starting parec audio capture");
        let mut child = match Command::new("parec")
            .args([
                "--device",
                &source,
                "--rate=16000",
                "--channels=1",
                "--format=s16le",
                "--raw",
                "--latency-msec=40",
            ])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
        {
            Ok(c) => c,
            Err(err) => {
                warn!(%speaker, %source, error = %err, "failed to spawn parec; retrying in 3s");
                tokio::select! {
                    _ = tokio::time::sleep(std::time::Duration::from_secs(3)) => {}
                    _ = stop_rx.changed() => return,
                }
                continue;
            }
        };

        let Some(mut stdout) = child.stdout.take() else {
            warn!(%speaker, "parec stdout missing");
            let _ = child.kill().await;
            tokio::select! {
                _ = tokio::time::sleep(std::time::Duration::from_secs(3)) => {}
                _ = stop_rx.changed() => return,
            }
            continue;
        };

        let mut segmenter = SpeechSegmenter::new(VadConfig::default());
        let mut raw_buf = [0u8; FRAME_SAMPLES * 2];
        let mut frame = [0i16; FRAME_SAMPLES];
        let mut frame_counter: u64 = 0;

        loop {
            let read_res = tokio::select! {
                _ = stop_rx.changed() => {
                    let _ = child.kill().await;
                    let _ = child.wait().await;
                    flush_utterance(speaker, &mut segmenter, &utterance_tx).await;
                    return;
                }
                res = stdout.read_exact(&mut raw_buf) => res,
            };
            match read_res {
                Ok(_) => {
                    for (i, &chunk) in raw_buf.as_chunks::<2>().0.iter().enumerate() {
                        frame[i] = i16::from_le_bytes(chunk);
                    }
                    let step = segmenter.push_frame(&frame);
                    frame_counter += 1;

                    // Emit UI audio meter updates at ~10 Hz (every 5th 20 ms frame).
                    if frame_counter.is_multiple_of(5) {
                        let _ = level_tx.try_send(LevelUpdate {
                            speaker,
                            level: step.level,
                            speaking: step.speaking,
                        });
                    }

                    if let Some(samples) = step.utterance {
                        let duration_ms = (samples.len() as u64 * 1000) / SAMPLE_RATE as u64;
                        let wav_bytes = encode_pcm16_wav(&samples, SAMPLE_RATE);
                        debug!(%speaker, duration_ms, bytes = wav_bytes.len(), "captured utterance");
                        if utterance_tx
                            .send(CapturedUtterance {
                                speaker,
                                wav_bytes,
                                duration_ms,
                            })
                            .await
                            .is_err()
                        {
                            return;
                        }
                    }
                }
                Err(err) => {
                    flush_utterance(speaker, &mut segmenter, &utterance_tx).await;
                    let status = child.wait().await.ok();
                    warn!(%speaker, %source, error = %err, ?status, "parec stream ended; reconnecting in 2s");
                    break;
                }
            }
        }

        tokio::time::sleep(std::time::Duration::from_secs(2)).await;
    }
}

/// Encodes 16-bit signed mono PCM into a standard RIFF WAV container.
pub fn encode_pcm16_wav(samples: &[i16], sample_rate: u32) -> Vec<u8> {
    let data_bytes = (samples.len() * 2) as u32;
    let riff_size = 36u32.saturating_add(data_bytes);
    let byte_rate = sample_rate * 2;
    let mut out = Vec::with_capacity(44 + data_bytes as usize);

    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");

    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes()); // PCM chunk size
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM format
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes()); // block align
    out.extend_from_slice(&16u16.to_le_bytes()); // bits per sample

    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_valid_wav_header() {
        let wav = encode_pcm16_wav(&[0, 1000, -1000, 500], 16_000);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(&wav[36..40], b"data");
        assert_eq!(wav.len(), 44 + 8);
    }
}
