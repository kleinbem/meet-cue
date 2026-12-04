use std::fmt;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result};
use chrono::{DateTime, Local};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Speaker {
    Them,
    Me,
}

impl Speaker {
    pub fn tag(self) -> &'static str {
        match self {
            Speaker::Them => "THEM",
            Speaker::Me => "ME",
        }
    }
}

impl fmt::Display for Speaker {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.tag())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscriptEntry {
    pub id: String,
    pub speaker: Speaker,
    pub text: String,
    pub timestamp: DateTime<Local>,
    pub duration_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CueCard {
    pub id: String,
    pub trigger: String,
    pub model: String,
    pub content: String,
    pub timestamp: DateTime<Local>,
    pub done: bool,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SessionEvent {
    Transcript(TranscriptEntry),
    CueStart {
        id: String,
        trigger: String,
        timestamp: DateTime<Local>,
    },
    CueThinking {
        id: String,
    },
    CueDelta {
        id: String,
        delta: String,
    },
    CueDone {
        id: String,
        model: String,
        error: Option<String>,
    },
    Level {
        speaker: Speaker,
        level: f32,
        speaking: bool,
    },
    SettingsUpdated {
        auto_cue: bool,
        model: Option<String>,
        them_source: String,
        me_source: String,
        audio_paused: bool,
    },
    ContextUpdated {
        length: usize,
    },
    Resync,
    Cleared,
}

#[derive(Debug, Clone, Serialize)]
pub struct SessionSnapshot {
    pub transcript: Vec<TranscriptEntry>,
    pub cues: Vec<CueCard>,
    pub context: String,
    pub auto_cue: bool,
    pub model: Option<String>,
    pub llm_url: String,
    pub stt_url: Option<String>,
    pub them_source: String,
    pub me_source: String,
    pub audio_paused: bool,
}

pub struct MeetingSession {
    pub id: String,
    pub generation: u64,
    pub started_at: DateTime<Local>,
    pub transcript: Vec<TranscriptEntry>,
    pub cues: Vec<CueCard>,
    pub context: String,
    pub auto_cue: bool,
    pub model_override: Option<String>,
    pub them_source: String,
    pub me_source: String,
    pub audio_paused: bool,
    pub last_auto_cue: Option<Instant>,
    pub transcript_window: usize,
    pub auto_cue_cooldown_secs: u64,
}

impl MeetingSession {
    pub fn from_config(cfg: &crate::config::AppConfig, context: String) -> Self {
        Self {
            id: Uuid::new_v4().to_string(),
            generation: 0,
            started_at: Local::now(),
            transcript: Vec::new(),
            cues: Vec::new(),
            context,
            auto_cue: cfg.auto_cue,
            model_override: cfg.model.clone(),
            them_source: cfg.them_source.clone(),
            me_source: cfg.me_source.clone(),
            audio_paused: cfg.no_audio,
            last_auto_cue: None,
            transcript_window: cfg.transcript_window_entries,
            auto_cue_cooldown_secs: cfg.auto_cue_cooldown_secs,
        }
    }

    pub fn push_transcript(
        &mut self,
        speaker: Speaker,
        text: String,
        duration_ms: u64,
    ) -> TranscriptEntry {
        let entry = TranscriptEntry {
            id: Uuid::new_v4().to_string(),
            speaker,
            text,
            timestamp: Local::now(),
            duration_ms,
        };
        self.transcript.push(entry.clone());
        entry
    }

    pub fn recent_transcript(&self) -> Vec<TranscriptEntry> {
        let len = self.transcript.len();
        let start = len.saturating_sub(self.transcript_window);
        self.transcript[start..].to_vec()
    }

    pub fn can_auto_cue(&self) -> bool {
        if !self.auto_cue {
            return false;
        }
        match self.last_auto_cue {
            None => true,
            Some(prev) => prev.elapsed().as_secs() >= self.auto_cue_cooldown_secs,
        }
    }

    pub fn start_cue(&mut self, trigger: String) -> CueCard {
        let cue = CueCard {
            id: Uuid::new_v4().to_string(),
            trigger,
            model: String::new(),
            content: String::new(),
            timestamp: Local::now(),
            done: false,
            error: None,
        };
        self.cues.push(cue.clone());
        cue
    }

    pub fn append_cue_delta(&mut self, id: &str, delta: &str) {
        if let Some(cue) = self.cues.iter_mut().rev().find(|c| c.id == id) {
            cue.content.push_str(delta);
        }
    }

    pub fn finish_cue(&mut self, id: &str, model: String, error: Option<String>) {
        if let Some(cue) = self.cues.iter_mut().rev().find(|c| c.id == id) {
            cue.model = model;
            cue.done = true;
            cue.error = error;
        }
    }

    pub fn to_markdown(&self) -> String {
        let mut out = format!(
            "# Meeting Notes ({})\n\n",
            self.started_at.format("%Y-%m-%d %H:%M")
        );

        if !self.cues.is_empty() {
            out.push_str("## Cues\n\n");
            for cue in &self.cues {
                out.push_str(&format!(
                    "### {} — {}\n\n{}\n\n",
                    cue.timestamp.format("%H:%M:%S"),
                    cue.trigger,
                    cue.content.trim()
                ));
            }
        }

        out.push_str("## Transcript\n\n");
        for entry in &self.transcript {
            out.push_str(&format!(
                "- **{} [{}]** {}\n",
                entry.timestamp.format("%H:%M:%S"),
                entry.speaker.tag(),
                entry.text
            ));
        }
        out
    }

    pub fn export_markdown(&self, export_dir: &PathBuf) -> Result<PathBuf> {
        use std::io::Write;
        std::fs::create_dir_all(export_dir)
            .with_context(|| format!("creating export dir {}", export_dir.display()))?;
        let short_id = &self.id[..8.min(self.id.len())];
        let base = format!(
            "meeting-{}-{short_id}",
            self.started_at.format("%Y-%m-%d_%H-%M-%S")
        );
        let body = self.to_markdown();
        for suffix in 0u32..1000 {
            let filename = if suffix == 0 {
                format!("{base}.md")
            } else {
                format!("{base}-{suffix}.md")
            };
            let path = export_dir.join(filename);
            match std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&path)
            {
                Ok(mut file) => {
                    file.write_all(body.as_bytes())
                        .with_context(|| format!("writing transcript to {}", path.display()))?;
                    return Ok(path);
                }
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(err) => {
                    return Err(err)
                        .with_context(|| format!("writing transcript to {}", path.display()));
                }
            }
        }
        anyhow::bail!(
            "could not allocate unique export filename in {}",
            export_dir.display()
        )
    }
}
