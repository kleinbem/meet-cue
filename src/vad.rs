use std::collections::VecDeque;

pub const SAMPLE_RATE: u32 = 16_000;
/// 20 ms frame at 16 kHz mono = 320 samples.
pub const FRAME_SAMPLES: usize = 320;

#[derive(Debug, Clone)]
pub struct VadConfig {
    /// Minimum RMS amplitude (0.0..1.0) above adaptive floor to trigger speech.
    pub min_rms: f32,
    /// Multiplier over running noise floor RMS required to enter speech.
    pub floor_multiplier: f32,
    /// Number of 20 ms frames to retain before speech onset (avoids clipping first syllable).
    pub pre_roll_frames: usize,
    /// Number of consecutive speech frames to confirm speech onset.
    pub onset_frames: usize,
    /// Trailing silence frames (20 ms each) before finalizing an utterance.
    pub hangover_frames: usize,
    /// Minimum speech frames required to emit an utterance (filters clicks/coughs).
    pub min_speech_frames: usize,
    /// Hard ceiling per utterance chunk (20 ms frames) so monologues still stream.
    pub max_utterance_frames: usize,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            min_rms: 0.012,
            floor_multiplier: 2.6,
            pre_roll_frames: 15,       // 300 ms
            onset_frames: 4,           // 80 ms
            hangover_frames: 32,       // 640 ms
            min_speech_frames: 16,     // 320 ms
            max_utterance_frames: 600, // 12 s
        }
    }
}

/// Output of feeding one 20 ms frame into [`SpeechSegmenter`].
#[derive(Debug)]
pub struct FrameStep {
    /// Normalized 0.0..1.0 level suitable for a UI meter.
    pub level: f32,
    /// True while currently inside an active speech utterance.
    pub speaking: bool,
    /// Completed utterance PCM samples (16 kHz mono i16) ready for Whisper.
    pub utterance: Option<Vec<i16>>,
}

/// Lightweight, deterministic voice activity detector + utterance segmenter
/// designed for 16 kHz mono s16le streams from PipeWire.
pub struct SpeechSegmenter {
    cfg: VadConfig,
    noise_floor: f32,
    pre_roll: VecDeque<[i16; FRAME_SAMPLES]>,
    pending_onset: Vec<[i16; FRAME_SAMPLES]>,
    in_speech: bool,
    continuing_speech: bool,
    active_samples: Vec<i16>,
    active_speech_frames: usize,
    active_total_frames: usize,
    silence_frames: usize,
}

impl SpeechSegmenter {
    pub fn new(cfg: VadConfig) -> Self {
        Self {
            pre_roll: VecDeque::with_capacity(cfg.pre_roll_frames + 1),
            pending_onset: Vec::with_capacity(cfg.onset_frames),
            cfg,
            noise_floor: 0.004,
            in_speech: false,
            continuing_speech: false,
            active_samples: Vec::new(),
            active_speech_frames: 0,
            active_total_frames: 0,
            silence_frames: 0,
        }
    }

    pub fn push_frame(&mut self, frame: &[i16; FRAME_SAMPLES]) -> FrameStep {
        let rms = frame_rms(frame);
        let zcr = frame_zcr(frame);
        let threshold = (self.noise_floor * self.cfg.floor_multiplier).max(self.cfg.min_rms);
        // Human speech at 16 kHz sits well below 0.45 zero-crossing rate; pure hiss/clicks sit higher.
        let is_voice = rms >= threshold && zcr <= 0.45;

        if !self.in_speech && !is_voice {
            // Slowly adapt ambient floor while silent.
            self.noise_floor = (self.noise_floor * 0.985 + rms * 0.015).clamp(0.001, 0.03);
        }

        let mut utterance = None;

        if !self.in_speech {
            if is_voice {
                self.pending_onset.push(*frame);
                if self.pending_onset.len() >= self.cfg.onset_frames {
                    self.in_speech = true;
                    self.active_samples.clear();
                    for pre in &self.pre_roll {
                        self.active_samples.extend_from_slice(pre);
                    }
                    self.pre_roll.clear();
                    for f in self.pending_onset.drain(..) {
                        self.active_samples.extend_from_slice(&f);
                    }
                    self.active_speech_frames = self.cfg.onset_frames;
                    self.active_total_frames = self.cfg.onset_frames;
                    self.silence_frames = 0;
                }
            } else {
                for f in self.pending_onset.drain(..) {
                    push_pre_roll(&mut self.pre_roll, self.cfg.pre_roll_frames, f);
                }
                push_pre_roll(&mut self.pre_roll, self.cfg.pre_roll_frames, *frame);
            }
        } else {
            self.active_samples.extend_from_slice(frame);
            self.active_total_frames += 1;

            if is_voice {
                self.active_speech_frames += 1;
                self.silence_frames = 0;
            } else {
                self.silence_frames += 1;
            }

            let reached_silence = self.silence_frames >= self.cfg.hangover_frames;
            let reached_cap = self.active_total_frames >= self.cfg.max_utterance_frames;

            if reached_silence || reached_cap {
                let keep_continuing = reached_cap && !reached_silence;
                utterance = self.finalize(keep_continuing);
            }
        }

        FrameStep {
            level: (rms * 8.0).clamp(0.0, 1.0),
            speaking: self.in_speech,
            utterance,
        }
    }

    /// Flushes any in-progress utterance (e.g. when stopping audio capture).
    pub fn flush(&mut self) -> Option<Vec<i16>> {
        if self.in_speech {
            self.finalize(false)
        } else {
            None
        }
    }

    fn finalize(&mut self, keep_continuing: bool) -> Option<Vec<i16>> {
        self.in_speech = keep_continuing;
        let speech_frames = self.active_speech_frames;
        let was_continuing = self.continuing_speech;
        self.continuing_speech = keep_continuing;
        self.active_speech_frames = 0;
        self.active_total_frames = 0;
        self.silence_frames = 0;

        let samples = std::mem::take(&mut self.active_samples);
        if (was_continuing && !samples.is_empty()) || speech_frames >= self.cfg.min_speech_frames {
            Some(samples)
        } else {
            None
        }
    }
}

fn push_pre_roll(
    pre_roll: &mut VecDeque<[i16; FRAME_SAMPLES]>,
    limit: usize,
    frame: [i16; FRAME_SAMPLES],
) {
    if pre_roll.len() >= limit {
        pre_roll.pop_front();
    }
    pre_roll.push_back(frame);
}

pub fn frame_rms(frame: &[i16]) -> f32 {
    if frame.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = frame
        .iter()
        .map(|&s| {
            let v = s as f64 / i16::MAX as f64;
            v * v
        })
        .sum();
    (sum_sq / frame.len() as f64).sqrt() as f32
}

fn frame_zcr(frame: &[i16]) -> f32 {
    if frame.len() < 2 {
        return 0.0;
    }
    let crossings = frame
        .windows(2)
        .filter(|w| (w[0] >= 0) != (w[1] >= 0))
        .count();
    crossings as f32 / (frame.len() - 1) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine_frame(freq_hz: f32, amp: f32, phase_offset: usize) -> [i16; FRAME_SAMPLES] {
        let mut out = [0i16; FRAME_SAMPLES];
        for (i, slot) in out.iter_mut().enumerate() {
            let t = (phase_offset + i) as f32 / SAMPLE_RATE as f32;
            let v = (2.0 * std::f32::consts::PI * freq_hz * t).sin() * amp;
            *slot = (v * i16::MAX as f32) as i16;
        }
        out
    }

    #[test]
    fn segments_voice_utterance_with_pre_roll_and_hangover() {
        let mut seg = SpeechSegmenter::new(VadConfig::default());
        let silence = [0i16; FRAME_SAMPLES];

        for _ in 0..20 {
            assert!(seg.push_frame(&silence).utterance.is_none());
        }

        // 30 frames (600 ms) of 440 Hz tone
        for i in 0..30 {
            let f = sine_frame(440.0, 0.25, i * FRAME_SAMPLES);
            assert!(seg.push_frame(&f).utterance.is_none());
        }

        // Trailing silence triggers utterance finalization
        let mut emitted = None;
        for _ in 0..40 {
            if let Some(u) = seg.push_frame(&silence).utterance {
                emitted = Some(u);
                break;
            }
        }
        let samples = emitted.expect("utterance should be emitted after hangover");
        assert!(samples.len() > 30 * FRAME_SAMPLES);
    }

    #[test]
    fn ignores_short_click_noise() {
        let mut seg = SpeechSegmenter::new(VadConfig::default());
        let silence = [0i16; FRAME_SAMPLES];

        // 5 frames (100 ms) is below min_speech_frames (16)
        for i in 0..5 {
            let f = sine_frame(440.0, 0.3, i * FRAME_SAMPLES);
            assert!(seg.push_frame(&f).utterance.is_none());
        }
        for _ in 0..40 {
            assert!(seg.push_frame(&silence).utterance.is_none());
        }
    }
}
