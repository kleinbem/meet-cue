use std::time::Duration;

use anyhow::{Context, Result};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;

use crate::session::TranscriptEntry;

#[derive(Clone)]
pub struct LlmClient {
    http: reqwest::Client,
    base_url: String,
    configured_model: Option<String>,
    api_key: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
struct ChatMessage {
    role: &'static str,
    content: String,
}

#[derive(Debug, Serialize)]
struct ChatCompletionRequest {
    model: String,
    messages: Vec<ChatMessage>,
    stream: bool,
    temperature: f32,
    max_tokens: u32,
}

#[derive(Debug, Deserialize)]
struct ModelsResponse {
    #[serde(default)]
    data: Vec<ModelEntry>,
}

#[derive(Debug, Deserialize)]
struct ModelEntry {
    id: String,
}

#[derive(Debug, Deserialize)]
struct StreamChunk {
    #[serde(default)]
    choices: Vec<StreamChoice>,
}

#[derive(Debug, Deserialize)]
struct StreamChoice {
    #[serde(default)]
    delta: StreamDelta,
}

#[derive(Debug, Default, Deserialize)]
struct StreamDelta {
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    reasoning_content: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CueToken {
    Thinking,
    Text(String),
}

impl LlmClient {
    pub fn new(
        base_url: String,
        configured_model: Option<String>,
        api_key: Option<String>,
    ) -> Result<Self> {
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .build()
            .context("building LLM HTTP client")?;
        Ok(Self {
            http,
            base_url: base_url.trim_end_matches('/').to_string(),
            configured_model,
            api_key,
        })
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// Queries `{base_url}/models` to discover loaded models (e.g. from Mesh-LLM).
    pub async fn list_models(&self) -> Result<Vec<String>> {
        let url = format!("{}/models", self.base_url);
        let mut req = self.http.get(&url).timeout(Duration::from_secs(4));
        if let Some(key) = &self.api_key {
            req = req.bearer_auth(key);
        }
        let resp = req.send().await.with_context(|| format!("GET {url}"))?;
        if !resp.status().is_success() {
            anyhow::bail!("GET {url} returned HTTP {}", resp.status());
        }
        let parsed: ModelsResponse = resp.json().await.context("parsing /v1/models response")?;
        Ok(parsed.data.into_iter().map(|m| m.id).collect())
    }

    pub async fn resolve_model(&self, override_model: Option<&str>) -> Result<String> {
        if let Some(m) = override_model.filter(|s| !s.trim().is_empty()) {
            return Ok(m.to_string());
        }
        if let Some(m) = self
            .configured_model
            .as_deref()
            .filter(|s| !s.trim().is_empty())
        {
            return Ok(m.to_string());
        }
        let models = self
            .list_models()
            .await
            .context("auto-discovering model from LLM /models endpoint")?;
        models.into_iter().next().context(
            "no models advertised by LLM endpoint; pass --model or load a model in mesh-llm",
        )
    }

    /// Streams a concise cue from the OpenAI-compatible chat completions endpoint.
    ///
    /// Keeps the system message (instructions + static meeting context) byte-identical across
    /// calls so Skippy's ResidentKv prefix cache reuses the prompt KV state for low TTFT.
    pub async fn stream_cue(
        &self,
        model_override: Option<&str>,
        system_prompt: &str,
        meeting_context: &str,
        transcript: &[TranscriptEntry],
        custom_instruction: Option<&str>,
        token_tx: mpsc::Sender<CueToken>,
    ) -> Result<String> {
        let model = self.resolve_model(model_override).await?;
        let system_content = build_system_prefix(system_prompt, meeting_context);
        let user_content = build_user_prompt(transcript, custom_instruction);

        let payload = ChatCompletionRequest {
            model: model.clone(),
            messages: vec![
                ChatMessage {
                    role: "system",
                    content: system_content,
                },
                ChatMessage {
                    role: "user",
                    content: user_content,
                },
            ],
            stream: true,
            temperature: 0.2,
            max_tokens: 320,
        };

        let url = format!("{}/chat/completions", self.base_url);
        let mut req = self
            .http
            .post(&url)
            .timeout(Duration::from_secs(90))
            .json(&payload);
        if let Some(key) = &self.api_key {
            req = req.bearer_auth(key);
        }

        let mut resp = req.send().await.with_context(|| format!("POST {url}"))?;
        if !resp.status().is_success() {
            let status = resp.status();
            const MAX_ERR_BYTES: usize = 4096;
            let mut err_bytes = Vec::new();
            let mut truncated = false;
            while let Ok(Some(chunk)) = resp.chunk().await {
                let remaining = MAX_ERR_BYTES.saturating_sub(err_bytes.len());
                if chunk.len() > remaining {
                    err_bytes.extend_from_slice(&chunk[..remaining]);
                    truncated = true;
                    break;
                }
                err_bytes.extend_from_slice(&chunk);
            }
            let err_body = String::from_utf8_lossy(&err_bytes);
            let suffix = if truncated { " (truncated)" } else { "" };
            anyhow::bail!("LLM {url} returned {status}: {}{suffix}", err_body.trim());
        }

        const MAX_SSE_LINE_BYTES: usize = 1024 * 1024;
        let mut bytes_stream = resp.bytes_stream();
        let mut line_buf: Vec<u8> = Vec::new();
        let mut think_filter = ThinkTagFilter::default();
        let mut emitted_thinking = false;
        let mut has_visible = false;

        'stream: while let Some(chunk) = bytes_stream.next().await {
            let bytes = chunk.context("reading LLM SSE stream")?;
            line_buf.extend_from_slice(&bytes);

            while let Some(pos) = line_buf.iter().position(|&b| b == b'\n') {
                let raw_line: Vec<u8> = line_buf.drain(..=pos).collect();
                let line_bytes = raw_line.strip_suffix(b"\n").unwrap_or(&raw_line);
                let line_bytes = line_bytes.strip_suffix(b"\r").unwrap_or(line_bytes);
                if line_bytes.len() > MAX_SSE_LINE_BYTES {
                    anyhow::bail!("LLM SSE line exceeded {MAX_SSE_LINE_BYTES} bytes");
                }
                let line = String::from_utf8_lossy(line_bytes);

                let Some(data) = line.strip_prefix("data:") else {
                    continue;
                };
                let data = data.trim();
                if data.is_empty() {
                    continue;
                }
                if data == "[DONE]" {
                    break 'stream;
                }

                let Ok(parsed) = serde_json::from_str::<StreamChunk>(data) else {
                    continue;
                };
                let Some(choice) = parsed.choices.into_iter().next() else {
                    continue;
                };

                if choice
                    .delta
                    .reasoning_content
                    .as_deref()
                    .is_some_and(|s| !s.is_empty())
                    && !emitted_thinking
                {
                    emitted_thinking = true;
                    let _ = token_tx.send(CueToken::Thinking).await;
                }

                if let Some(content) = choice.delta.content {
                    let (visible, saw_think) = think_filter.push(&content);
                    if saw_think && !emitted_thinking {
                        emitted_thinking = true;
                        let _ = token_tx.send(CueToken::Thinking).await;
                    }
                    if !visible.is_empty() {
                        if !visible.trim().is_empty() {
                            has_visible = true;
                        }
                        if token_tx.send(CueToken::Text(visible)).await.is_err() {
                            return Ok(model);
                        }
                    }
                }
            }

            if line_buf.len() > MAX_SSE_LINE_BYTES {
                anyhow::bail!("LLM SSE line exceeded {MAX_SSE_LINE_BYTES} bytes");
            }
        }

        let tail = think_filter.finish();
        if !tail.is_empty() {
            if !tail.trim().is_empty() {
                has_visible = true;
            }
            let _ = token_tx.send(CueToken::Text(tail)).await;
        }

        if !has_visible {
            anyhow::bail!("LLM stream ended without visible cue text");
        }

        Ok(model)
    }
}

pub fn build_system_prefix(system_prompt: &str, meeting_context: &str) -> String {
    let ctx = meeting_context.trim();
    if ctx.is_empty() {
        system_prompt.trim().to_string()
    } else {
        format!(
            "{}\n\n---\n## Meeting Context\n{}",
            system_prompt.trim(),
            ctx
        )
    }
}

pub fn build_user_prompt(
    transcript: &[TranscriptEntry],
    custom_instruction: Option<&str>,
) -> String {
    let mut out = String::from("## Recent Live Transcript\n");
    if transcript.is_empty() {
        out.push_str("(No transcript captured yet.)\n");
    } else {
        for entry in transcript {
            out.push_str(&format!(
                "[{} {}] {}\n",
                entry.timestamp.format("%H:%M:%S"),
                entry.speaker.tag(),
                entry.text
            ));
        }
    }

    out.push('\n');
    if let Some(custom) = custom_instruction.filter(|s| !s.trim().is_empty()) {
        out.push_str("Task for [ME]: ");
        out.push_str(custom.trim());
    } else {
        out.push_str(
            "Help [ME] answer the latest question or point raised by [THEM]. Give 2-4 crisp bullet points.",
        );
    }
    out
}

/// Fast heuristic to decide whether a completed `[THEM]` utterance warrants an automatic cue.
pub fn looks_like_question(text: &str) -> bool {
    let trimmed = text.trim();
    let words: Vec<&str> = trimmed.split_whitespace().collect();
    if words.len() < 4 {
        return false;
    }
    if trimmed.ends_with('?') {
        return true;
    }
    let lower = trimmed.to_ascii_lowercase();
    let starters = [
        "what ",
        "how ",
        "why ",
        "when ",
        "where ",
        "who ",
        "which ",
        "can you ",
        "could you ",
        "would you ",
        "do you ",
        "did you ",
        "have you ",
        "is there ",
        "are there ",
        "will you ",
        "should we ",
        "tell me ",
        "walk me through ",
        "explain ",
    ];
    starters.iter().any(|p| lower.starts_with(p))
}

/// Stateful streaming filter that strips inline `<think>...</think>` blocks emitted by Qwen3/R1
/// models so live cues stay ultra-clean and scannable.
#[derive(Default)]
struct ThinkTagFilter {
    in_think: bool,
    pending: String,
}

impl ThinkTagFilter {
    fn push(&mut self, chunk: &str) -> (String, bool) {
        self.pending.push_str(chunk);
        let mut out = String::new();
        let mut saw_think = false;

        loop {
            if self.in_think {
                if let Some(end_idx) = self.pending.find("</think>") {
                    self.pending.drain(..end_idx + "</think>".len());
                    self.in_think = false;
                    // Drop leading newlines right after </think>
                    let trimmed_len =
                        self.pending.len() - self.pending.trim_start_matches(['\n', '\r']).len();
                    if trimmed_len > 0 {
                        self.pending.drain(..trimmed_len);
                    }
                    continue;
                }
                // Keep only enough tail to catch a split closing tag.
                if self.pending.len() > 8 {
                    let keep_from = floor_char_boundary(&self.pending, self.pending.len() - 8);
                    self.pending.drain(..keep_from);
                }
                break;
            } else {
                if let Some(start_idx) = self.pending.find("<think>") {
                    out.push_str(&self.pending[..start_idx]);
                    self.pending.drain(..start_idx + "<think>".len());
                    self.in_think = true;
                    saw_think = true;
                    continue;
                }
                // Flush everything except a potential split `<think>` prefix at the tail.
                let safe_len = safe_prefix_len(&self.pending, "<think>");
                if safe_len > 0 {
                    out.push_str(&self.pending[..safe_len]);
                    self.pending.drain(..safe_len);
                }
                break;
            }
        }

        (out, saw_think)
    }

    fn finish(mut self) -> String {
        if self.in_think {
            String::new()
        } else {
            std::mem::take(&mut self.pending)
        }
    }
}

fn safe_prefix_len(s: &str, needle: &str) -> usize {
    let max_overlap = (needle.len() - 1).min(s.len());
    for overlap in (1..=max_overlap).rev() {
        let start = s.len() - overlap;
        if s.is_char_boundary(start) && needle.starts_with(&s[start..]) {
            return start;
        }
    }
    s.len()
}

fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_split_think_tags() {
        let mut f = ThinkTagFilter::default();
        let (a, t1) = f.push("<thi");
        let (b, t2) = f.push("nk>internal reasoning</thi");
        let (c, t3) = f.push("nk>\n- Bullet one");
        let tail = f.finish();
        assert_eq!(format!("{a}{b}{c}{tail}"), "- Bullet one");
        assert!(!t1 && t2 && !t3);
    }

    #[test]
    fn detects_questions_without_false_positives() {
        assert!(looks_like_question(
            "How does your backup strategy handle ransomware?"
        ));
        assert!(looks_like_question("Can you walk through the architecture"));
        assert!(!looks_like_question("Sounds good."));
        assert!(!looks_like_question(
            "Okay thanks everyone for joining today."
        ));
    }
}
