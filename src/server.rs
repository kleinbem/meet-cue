use std::convert::Infallible;
use std::sync::Arc;
use std::time::Instant;

use anyhow::Result;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{Html, IntoResponse};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use tokio::sync::{Mutex, RwLock, broadcast, mpsc};
use tokio::task::JoinHandle;
use tokio_stream::StreamExt;
use tokio_stream::wrappers::BroadcastStream;
use tracing::{error, info, warn};

use crate::audio::{CapturedUtterance, ChannelCapture, LevelUpdate, list_audio_devices};
use crate::config::AppConfig;
use crate::llm::{CueToken, LlmClient, looks_like_question};
use crate::session::{MeetingSession, SessionEvent, SessionSnapshot, Speaker};
use crate::stt::SttClient;

const INDEX_HTML: &str = include_str!("ui/index.html");

struct CaptureHandles {
    them: Option<ChannelCapture>,
    me: Option<ChannelCapture>,
}

impl CaptureHandles {
    fn stop_all(&mut self) {
        if let Some(h) = self.them.take() {
            h.stop();
        }
        if let Some(h) = self.me.take() {
            h.stop();
        }
    }
}

pub struct AppState {
    pub cfg: AppConfig,
    pub llm: LlmClient,
    pub stt: Option<SttClient>,
    pub session: RwLock<MeetingSession>,
    pub events_tx: broadcast::Sender<SessionEvent>,
    active_cue_task: Mutex<Option<JoinHandle<()>>>,
    captures: Mutex<CaptureHandles>,
    utterance_tx: mpsc::Sender<CapturedUtterance>,
    level_tx: mpsc::Sender<LevelUpdate>,
}

impl AppState {
    pub fn new(
        cfg: AppConfig,
        llm: LlmClient,
        stt: Option<SttClient>,
        initial_context: String,
    ) -> (
        Arc<Self>,
        mpsc::Receiver<CapturedUtterance>,
        mpsc::Receiver<LevelUpdate>,
    ) {
        let (events_tx, _) = broadcast::channel(512);
        let (utterance_tx, utterance_rx) = mpsc::channel(32);
        let (level_tx, level_rx) = mpsc::channel(64);

        let session = MeetingSession::from_config(&cfg, initial_context);

        let state = Arc::new(Self {
            cfg,
            llm,
            stt,
            session: RwLock::new(session),
            events_tx,
            active_cue_task: Mutex::new(None),
            captures: Mutex::new(CaptureHandles {
                them: None,
                me: None,
            }),
            utterance_tx,
            level_tx,
        });
        (state, utterance_rx, level_rx)
    }

    pub async fn start_or_restart_audio(self: &Arc<Self>) {
        let (paused, them_src, me_src) = {
            let s = self.session.read().await;
            (s.audio_paused, s.them_source.clone(), s.me_source.clone())
        };

        let mut caps = self.captures.lock().await;
        caps.stop_all();
        if paused {
            info!("audio capture paused");
            return;
        }
        if self.stt.is_none() {
            warn!(
                "audio capture running without STT configured — levels work, transcription skipped"
            );
        }

        caps.them = Some(ChannelCapture::spawn(
            Speaker::Them,
            them_src,
            self.utterance_tx.clone(),
            self.level_tx.clone(),
        ));
        caps.me = Some(ChannelCapture::spawn(
            Speaker::Me,
            me_src,
            self.utterance_tx.clone(),
            self.level_tx.clone(),
        ));
    }

    /// Spawns background workers that consume audio levels and transcribe completed utterances.
    pub fn spawn_audio_workers(
        self: &Arc<Self>,
        mut utterance_rx: mpsc::Receiver<CapturedUtterance>,
        mut level_rx: mpsc::Receiver<LevelUpdate>,
    ) {
        let state_lvl = Arc::clone(self);
        tokio::spawn(async move {
            while let Some(u) = level_rx.recv().await {
                let _ = state_lvl.events_tx.send(SessionEvent::Level {
                    speaker: u.speaker,
                    level: u.level,
                    speaking: u.speaking,
                });
            }
        });

        let state_stt = Arc::clone(self);
        tokio::spawn(async move {
            while let Some(utt) = utterance_rx.recv().await {
                let Some(stt) = state_stt.stt.clone() else {
                    continue;
                };
                match stt.transcribe_wav(utt.wav_bytes).await {
                    Ok(text) if !text.is_empty() => {
                        info!(speaker = %utt.speaker, ms = utt.duration_ms, %text, "transcribed");
                        let (entry, should_auto) = {
                            let mut s = state_stt.session.write().await;
                            let entry =
                                s.push_transcript(utt.speaker, text.clone(), utt.duration_ms);
                            let auto = utt.speaker == Speaker::Them
                                && s.can_auto_cue()
                                && looks_like_question(&text);
                            if auto {
                                s.last_auto_cue = Some(Instant::now());
                            }
                            (entry, auto)
                        };
                        let _ = state_stt.events_tx.send(SessionEvent::Transcript(entry));
                        if should_auto {
                            state_stt
                                .trigger_cue(None, "Auto-detected question".to_string())
                                .await;
                        }
                    }
                    Ok(_) => {}
                    Err(err) => {
                        warn!(speaker = %utt.speaker, error = %err, "STT transcription failed");
                    }
                }
            }
        });
    }

    /// Fires a streaming LLM cue, cancelling any previous in-flight cue first.
    pub async fn trigger_cue(
        self: &Arc<Self>,
        custom_instruction: Option<String>,
        trigger_label: String,
    ) -> String {
        let mut guard = self.active_cue_task.lock().await;
        if let Some(prev) = guard.take() {
            prev.abort();
        }

        let (cue, transcript, context, model_override) = {
            let mut s = self.session.write().await;
            let cue = s.start_cue(trigger_label.clone());
            (
                cue,
                s.recent_transcript(),
                s.context.clone(),
                s.model_override.clone(),
            )
        };

        let cue_id = cue.id.clone();
        let _ = self.events_tx.send(SessionEvent::CueStart {
            id: cue.id.clone(),
            trigger: trigger_label,
            timestamp: cue.timestamp,
        });

        let state = Arc::clone(self);
        let id_for_task = cue_id.clone();
        let handle = tokio::spawn(async move {
            let (tok_tx, mut tok_rx) = mpsc::channel::<CueToken>(128);
            let state_rx = Arc::clone(&state);
            let id_rx = id_for_task.clone();

            let forwarder = tokio::spawn(async move {
                while let Some(tok) = tok_rx.recv().await {
                    match tok {
                        CueToken::Thinking => {
                            let _ = state_rx
                                .events_tx
                                .send(SessionEvent::CueThinking { id: id_rx.clone() });
                        }
                        CueToken::Text(delta) => {
                            {
                                let mut s = state_rx.session.write().await;
                                s.append_cue_delta(&id_rx, &delta);
                            }
                            let _ = state_rx.events_tx.send(SessionEvent::CueDelta {
                                id: id_rx.clone(),
                                delta,
                            });
                        }
                    }
                }
            });

            let result = state
                .llm
                .stream_cue(
                    model_override.as_deref(),
                    &state.cfg.system_prompt,
                    &context,
                    &transcript,
                    custom_instruction.as_deref(),
                    tok_tx,
                )
                .await;

            let _ = forwarder.await;

            let (model, err_msg) = match result {
                Ok(model) => (model, None),
                Err(err) => {
                    error!(error = %err, "LLM cue failed");
                    (String::new(), Some(err.to_string()))
                }
            };

            {
                let mut s = state.session.write().await;
                s.finish_cue(&id_for_task, model.clone(), err_msg.clone());
            }
            let _ = state.events_tx.send(SessionEvent::CueDone {
                id: id_for_task,
                model,
                error: err_msg,
            });
        });

        *guard = Some(handle);
        cue_id
    }
}

pub fn build_router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/", get(index_page))
        .route("/api/health", get(api_health))
        .route("/api/state", get(api_state))
        .route("/api/events", get(api_events))
        .route("/api/trigger", post(api_trigger))
        .route("/api/transcript", post(api_inject_transcript))
        .route("/api/context", post(api_set_context))
        .route("/api/settings", post(api_update_settings))
        .route("/api/devices", get(api_devices))
        .route("/api/models", get(api_models))
        .route("/api/export", post(api_export))
        .route("/api/clear", post(api_clear))
        .with_state(state)
}

async fn index_page() -> Html<&'static str> {
    Html(INDEX_HTML)
}

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
    llm_url: String,
    stt_url: Option<String>,
    stt_ready: bool,
}

async fn api_health(State(state): State<Arc<AppState>>) -> Json<HealthResponse> {
    let stt_ready = match &state.stt {
        Some(stt) => stt.health_check().await,
        None => false,
    };
    Json(HealthResponse {
        status: "ok",
        llm_url: state.llm.base_url().to_string(),
        stt_url: state.stt.as_ref().map(|s| s.endpoint().to_string()),
        stt_ready,
    })
}

async fn api_state(State(state): State<Arc<AppState>>) -> Json<SessionSnapshot> {
    let s = state.session.read().await;
    Json(SessionSnapshot {
        transcript: s.transcript.clone(),
        cues: s.cues.clone(),
        context: s.context.clone(),
        auto_cue: s.auto_cue,
        model: s.model_override.clone(),
        llm_url: state.llm.base_url().to_string(),
        stt_url: state.stt.as_ref().map(|stt| stt.endpoint().to_string()),
        them_source: s.them_source.clone(),
        me_source: s.me_source.clone(),
        audio_paused: s.audio_paused,
    })
}

async fn api_events(
    State(state): State<Arc<AppState>>,
) -> Sse<impl futures_util::Stream<Item = Result<Event, Infallible>>> {
    let rx = state.events_tx.subscribe();
    let stream = BroadcastStream::new(rx).filter_map(|item| match item {
        Ok(ev) => serde_json::to_string(&ev)
            .ok()
            .map(|json| Ok(Event::default().data(json))),
        Err(_) => None,
    });
    Sse::new(stream).keep_alive(KeepAlive::default())
}

#[derive(Debug, Default, Deserialize)]
struct TriggerBody {
    #[serde(default)]
    prompt: Option<String>,
}

#[derive(Serialize)]
struct TriggerResponse {
    cue_id: String,
}

async fn api_trigger(
    State(state): State<Arc<AppState>>,
    body: Option<Json<TriggerBody>>,
) -> Json<TriggerResponse> {
    let custom = body
        .and_then(|Json(b)| b.prompt)
        .filter(|s| !s.trim().is_empty());
    let label = custom
        .clone()
        .unwrap_or_else(|| "Answer latest question".to_string());
    let cue_id = state.trigger_cue(custom, label).await;
    Json(TriggerResponse { cue_id })
}

#[derive(Debug, Deserialize)]
struct InjectTranscriptBody {
    speaker: Speaker,
    text: String,
}

async fn api_inject_transcript(
    State(state): State<Arc<AppState>>,
    Json(body): Json<InjectTranscriptBody>,
) -> impl IntoResponse {
    let trimmed = body.text.trim().to_string();
    if trimmed.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({"error": "empty text"})),
        )
            .into_response();
    }
    let entry = {
        let mut s = state.session.write().await;
        s.push_transcript(body.speaker, trimmed, 0)
    };
    let _ = state
        .events_tx
        .send(SessionEvent::Transcript(entry.clone()));
    (StatusCode::OK, Json(entry)).into_response()
}

#[derive(Debug, Deserialize)]
struct ContextBody {
    context: String,
}

async fn api_set_context(
    State(state): State<Arc<AppState>>,
    Json(body): Json<ContextBody>,
) -> Json<serde_json::Value> {
    let length = body.context.len();
    {
        let mut s = state.session.write().await;
        s.context = body.context;
    }
    let _ = state
        .events_tx
        .send(SessionEvent::ContextUpdated { length });
    Json(serde_json::json!({ "ok": true, "length": length }))
}

#[derive(Debug, Deserialize)]
struct SettingsBody {
    auto_cue: Option<bool>,
    model: Option<String>,
    them_source: Option<String>,
    me_source: Option<String>,
    audio_paused: Option<bool>,
}

async fn api_update_settings(
    State(state): State<Arc<AppState>>,
    Json(body): Json<SettingsBody>,
) -> Json<serde_json::Value> {
    let mut audio_changed = false;
    let snapshot = {
        let mut s = state.session.write().await;
        if let Some(v) = body.auto_cue {
            s.auto_cue = v;
        }
        if let Some(m) = body.model {
            let cleaned = m.trim().to_string();
            s.model_override = (!cleaned.is_empty()).then_some(cleaned);
        }
        if let Some(src) = body.them_source.filter(|v| !v.trim().is_empty())
            && src != s.them_source
        {
            s.them_source = src;
            audio_changed = true;
        }
        if let Some(src) = body.me_source.filter(|v| !v.trim().is_empty())
            && src != s.me_source
        {
            s.me_source = src;
            audio_changed = true;
        }
        if let Some(paused) = body.audio_paused
            && paused != s.audio_paused
        {
            s.audio_paused = paused;
            audio_changed = true;
        }
        SessionEvent::SettingsUpdated {
            auto_cue: s.auto_cue,
            model: s.model_override.clone(),
            them_source: s.them_source.clone(),
            me_source: s.me_source.clone(),
            audio_paused: s.audio_paused,
        }
    };

    if audio_changed {
        state.start_or_restart_audio().await;
    }
    let _ = state.events_tx.send(snapshot);
    Json(serde_json::json!({ "ok": true }))
}

async fn api_devices() -> impl IntoResponse {
    match list_audio_devices().await {
        Ok(devs) => (StatusCode::OK, Json(devs)).into_response(),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": err.to_string() })),
        )
            .into_response(),
    }
}

async fn api_models(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    match state.llm.list_models().await {
        Ok(models) => (
            StatusCode::OK,
            Json(serde_json::json!({ "models": models })),
        )
            .into_response(),
        Err(err) => (
            StatusCode::BAD_GATEWAY,
            Json(serde_json::json!({ "models": [], "error": err.to_string() })),
        )
            .into_response(),
    }
}

async fn api_export(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let s = state.session.read().await;
    match s.export_markdown(&state.cfg.export_dir) {
        Ok(path) => (
            StatusCode::OK,
            Json(serde_json::json!({ "path": path.display().to_string() })),
        )
            .into_response(),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": err.to_string() })),
        )
            .into_response(),
    }
}

async fn api_clear(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    {
        let mut s = state.session.write().await;
        s.transcript.clear();
        s.cues.clear();
    }
    let _ = state.events_tx.send(SessionEvent::Cleared);
    Json(serde_json::json!({ "ok": true }))
}
