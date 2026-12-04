use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use anyhow::{Context, Result};
use reqwest::multipart::{Form, Part};
use serde::Deserialize;
use tokio::process::{Child, Command};
use tracing::{info, warn};

/// Client that speaks multipart WAV transcription to either:
/// - local `whisper-server` (`/inference` or `/v1/audio/transcriptions`), or
/// - `mesh-llm` / Skippy / OpenAI (`/v1/audio/transcriptions`).
#[derive(Clone)]
pub struct SttClient {
    http: reqwest::Client,
    endpoint: String,
    model: Option<String>,
}

#[derive(Debug, Deserialize)]
struct SttResponse {
    #[serde(default)]
    text: String,
}

impl SttClient {
    pub fn new(endpoint: String, model: Option<String>) -> Result<Self> {
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(30))
            .build()
            .context("building STT HTTP client")?;
        Ok(Self {
            http,
            endpoint,
            model,
        })
    }

    pub fn endpoint(&self) -> &str {
        &self.endpoint
    }

    pub async fn transcribe_wav(&self, wav_bytes: Vec<u8>) -> Result<String> {
        let file_part = Part::bytes(wav_bytes)
            .file_name("chunk.wav")
            .mime_str("audio/wav")
            .context("building WAV multipart part")?;

        let mut form = Form::new()
            .part("file", file_part)
            .text("response_format", "json")
            .text("temperature", "0.0")
            .text("language", "en");

        if let Some(model) = &self.model {
            form = form.text("model", model.clone());
        }

        let resp = self
            .http
            .post(&self.endpoint)
            .multipart(form)
            .send()
            .await
            .with_context(|| format!("POST {}", self.endpoint))?;

        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            anyhow::bail!("STT {} returned {}: {}", self.endpoint, status, body.trim());
        }

        let parsed: SttResponse = serde_json::from_str(&body)
            .with_context(|| format!("parsing STT JSON response: {}", body.trim()))?;

        Ok(clean_whisper_text(&parsed.text))
    }

    pub async fn health_check(&self) -> bool {
        // whisper-server exposes /health; Skippy/mesh-llm exposes /health or /v1/models.
        let base = self
            .endpoint
            .split_once("/v1/")
            .map(|(b, _)| b)
            .or_else(|| self.endpoint.split_once("/inference").map(|(b, _)| b))
            .unwrap_or(&self.endpoint)
            .trim_end_matches('/');
        let health_url = format!("{base}/health");
        matches!(
            self.http.get(&health_url).send().await,
            Ok(resp) if resp.status().is_success()
        )
    }
}

fn is_sound_marker(inner: &str) -> bool {
    matches!(
        inner.trim().to_ascii_lowercase().as_str(),
        "blank_audio"
            | "music"
            | "silence"
            | "applause"
            | "laughter"
            | "cough"
            | "sigh"
            | "inaudible"
            | "noise"
            | "background noise"
            | "music playing"
            | "speaking"
            | "crosstalk"
    )
}

/// Filters common Whisper non-speech sound markers so they don't pollute the transcript.
pub fn clean_whisper_text(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }

    // Strip only recognised bracketed/parenthesized sound markers like [BLANK_AUDIO], (cough), [Music].
    let mut cleaned = String::with_capacity(trimmed.len());
    let chars: Vec<char> = trimmed.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let open = chars[i];
        let close = match open {
            '[' => Some(']'),
            '(' => Some(')'),
            _ => None,
        };
        if let Some(close_ch) = close
            && let Some(rel_end) = chars[i + 1..].iter().position(|&c| c == close_ch)
        {
            let inner: String = chars[i + 1..i + 1 + rel_end].iter().collect();
            if is_sound_marker(&inner) {
                i += rel_end + 2;
                continue;
            }
        }
        cleaned.push(open);
        i += 1;
    }

    let collapsed = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed == "..." {
        return String::new();
    }
    collapsed
}

/// Discards likely Whisper silence hallucinations only when supported by low confidence.
pub fn filter_hallucination(text: &str, low_confidence: bool) -> String {
    if !low_confidence {
        return text.to_string();
    }
    let lower = text.to_ascii_lowercase();
    let hallucinations = [
        "thank you.",
        "thank you",
        "thanks for watching.",
        "thanks for watching!",
        "you",
        "bye.",
        "bye",
    ];
    if hallucinations.contains(&lower.as_str()) {
        String::new()
    } else {
        text.to_string()
    }
}

/// Supervised local CPU-only `whisper-server` child process.
/// Keeps the GPU 100% free for Mesh-LLM/Skippy while transcribing on CPU AVX-512.
pub struct SupervisedWhisperServer {
    child: Child,
    pub endpoint: String,
}

impl SupervisedWhisperServer {
    pub async fn spawn(model_path: &Path, port: u16, threads: usize) -> Result<Self> {
        let model_str = model_path
            .to_str()
            .context("whisper model path is not valid UTF-8")?;

        info!(
            model = %model_path.display(),
            port,
            threads,
            "starting CPU-only whisper-server"
        );

        let mut child = Command::new("whisper-server")
            .args([
                "--model",
                model_str,
                "--host",
                "127.0.0.1",
                "--port",
                &port.to_string(),
                "--threads",
                &threads.to_string(),
                "--language",
                "en",
                "--no-gpu",
                "--suppress-nst",
                "--inference-path",
                "/v1/audio/transcriptions",
            ])
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .context(
                "spawning `whisper-server` (is whisper-cpp on PATH / inside `nix develop`?)",
            )?;

        if let Some(mut stderr) = child.stderr.take() {
            tokio::spawn(async move {
                let _ = tokio::io::copy(&mut stderr, &mut tokio::io::sink()).await;
            });
        }

        let endpoint = format!("http://127.0.0.1:{port}/v1/audio/transcriptions");
        let mut server = Self { child, endpoint };

        // Wait up to 20s for whisper-server to load the model into RAM.
        let client = SttClient::new(server.endpoint.clone(), None)?;
        for _ in 0..80 {
            if let Ok(Some(status)) = server.child.try_wait() {
                anyhow::bail!("whisper-server exited early with status {status}");
            }
            if client.health_check().await {
                info!(endpoint = %server.endpoint, "whisper-server ready");
                return Ok(server);
            }
            tokio::time::sleep(Duration::from_millis(250)).await;
        }

        warn!(endpoint = %server.endpoint, "whisper-server did not report /health within 20s; continuing anyway");
        Ok(server)
    }
}

/// Downloads a GGML Whisper model from ggerganov/whisper.cpp on Hugging Face.
pub async fn download_whisper_model(variant: &str, dest_dir: &Path) -> Result<PathBuf> {
    tokio::fs::create_dir_all(dest_dir)
        .await
        .with_context(|| format!("creating {}", dest_dir.display()))?;

    let filename = if variant.starts_with("ggml-") && variant.ends_with(".bin") {
        variant.to_string()
    } else {
        format!("ggml-{variant}.bin")
    };
    let target = dest_dir.join(&filename);
    if target.is_file() {
        println!("Model already present: {}", target.display());
        return Ok(target);
    }

    let url = format!("https://huggingface.co/ggerganov/whisper.cpp/resolve/main/{filename}");
    println!("Downloading {url}\n  -> {}", target.display());

    let http = reqwest::Client::builder()
        .timeout(Duration::from_secs(600))
        .build()?;
    let resp = http
        .get(&url)
        .send()
        .await
        .with_context(|| format!("GET {url}"))?;
    if !resp.status().is_success() {
        anyhow::bail!("failed to download {url}: HTTP {}", resp.status());
    }

    let tmp_path = dest_dir.join(format!("{filename}.part"));
    let mut file = tokio::fs::File::create(&tmp_path)
        .await
        .with_context(|| format!("creating {}", tmp_path.display()))?;

    use futures_util::StreamExt;
    use tokio::io::AsyncWriteExt;

    let total = resp.content_length();
    let mut downloaded: u64 = 0;
    let mut last_pct: u64 = 0;
    let mut stream = resp.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let bytes = chunk.context("reading download stream")?;
        file.write_all(&bytes).await?;
        downloaded += bytes.len() as u64;
        if let Some(t) = total
            && t > 0
        {
            let pct = (downloaded * 100) / t;
            if pct >= last_pct + 10 {
                println!(
                    "  {pct}% ({:.1} / {:.1} MiB)",
                    downloaded as f64 / 1_048_576.0,
                    t as f64 / 1_048_576.0
                );
                last_pct = pct;
            }
        }
    }
    file.flush().await?;
    drop(file);

    tokio::fs::rename(&tmp_path, &target).await?;
    println!("Saved model to {}", target.display());
    Ok(target)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cleans_whisper_markers_and_hallucinations() {
        assert_eq!(clean_whisper_text(" [BLANK_AUDIO] "), "");
        assert_eq!(clean_whisper_text("Thank you."), "Thank you.");
        assert_eq!(filter_hallucination("Thank you.", true), "");
        assert_eq!(
            clean_whisper_text("We are (not staging) yet (cough) [Music] "),
            "We are (not staging) yet"
        );
        assert_eq!(
            clean_whisper_text("  (cough) How does your backup work? [Music] "),
            "How does your backup work?"
        );
    }
}
