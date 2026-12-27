use std::sync::Arc;
use std::time::Duration;

use axum::extract::Multipart;
use axum::http::header;
use axum::response::IntoResponse;
use axum::routing::{get, post};
use axum::{Json, Router};
use meet_cue::audio::encode_pcm16_wav;
use meet_cue::config::{AppConfig, ServeArgs};
use meet_cue::llm::LlmClient;
use meet_cue::server::{AppState, build_router};
use meet_cue::stt::SttClient;
use serde_json::json;

async fn spawn_mock_llm_and_stt() -> String {
    let app = Router::new()
        .route(
            "/v1/models",
            get(|| async { Json(json!({ "data": [{ "id": "mock-qwen3-30b-a3b" }] })) }),
        )
        .route(
            "/v1/chat/completions",
            post(|| async {
                let body = concat!(
                    "data: {\"choices\":[{\"delta\":{\"content\":\"<think>checking notes</think>\\n- Backups use \"}}]}\n\n",
                    "data: {\"choices\":[{\"delta\":{\"content\":\"encrypted Btrfs + restic.\"}}]}\n\n",
                    "data: [DONE]\n\n"
                );
                ([(header::CONTENT_TYPE, "text/event-stream")], body).into_response()
            }),
        )
        .route(
            "/v1/audio/transcriptions",
            post(|mut multipart: Multipart| async move {
                let mut saw_wav = false;
                while let Ok(Some(field)) = multipart.next_field().await {
                    if field.name() == Some("file") {
                        let bytes = field.bytes().await.unwrap_or_default();
                        if bytes.starts_with(b"RIFF") {
                            saw_wav = true;
                        }
                    }
                }
                let text = if saw_wav {
                    "[Music] How do your backups work?"
                } else {
                    ""
                };
                Json(json!({ "text": text }))
            }),
        );

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    format!("http://{addr}")
}

#[tokio::test]
async fn end_to_end_stt_transcript_and_streaming_cue() {
    let mock_base = spawn_mock_llm_and_stt().await;

    // 1. Verify SttClient multipart WAV upload + Whisper marker stripping
    let stt = SttClient::new(
        format!("{mock_base}/v1/audio/transcriptions"),
        Some("whisper-small-en".to_string()),
    )
    .unwrap();
    let wav = encode_pcm16_wav(&[0, 1200, -1200, 400], 16_000);
    let transcribed = stt.transcribe_wav(wav).await.unwrap();
    assert_eq!(transcribed, "How do your backups work?");

    // 2. Spin up meet-cue server pointing at the mock Mesh-LLM backend
    let tmp_dir = tempfile::tempdir().unwrap();
    let cfg_path = tmp_dir.path().join("empty-config.toml");
    std::fs::write(&cfg_path, "").unwrap();
    let mut cfg = AppConfig::load(ServeArgs {
        config: Some(cfg_path),
        llm_url: Some(format!("{mock_base}/v1")),
        no_audio: true,
        export_dir: Some(tmp_dir.path().to_path_buf()),
        ..ServeArgs::default()
    })
    .unwrap();
    cfg.stt_url = Some(format!("{mock_base}/v1/audio/transcriptions"));

    let llm = LlmClient::new(cfg.llm_url.clone(), None, None).unwrap();
    let (state, _utt_rx, _lvl_rx) = AppState::new(
        cfg,
        llm,
        Some(stt),
        "Backup stack: Btrfs snapshots + encrypted restic.".to_string(),
    );

    let app = build_router(Arc::clone(&state));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let app_addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    let http = reqwest::Client::new();
    let base = format!("http://{app_addr}");

    // 3. Inject transcript line and trigger a cue
    let resp = http
        .post(format!("{base}/api/transcript"))
        .json(&json!({ "speaker": "them", "text": transcribed }))
        .send()
        .await
        .unwrap();
    assert!(resp.status().is_success());

    let trig = http
        .post(format!("{base}/api/trigger"))
        .json(&json!({}))
        .send()
        .await
        .unwrap();
    assert!(trig.status().is_success());

    // Wait briefly for the streamed mock response to finish
    for _ in 0..40 {
        let s = state.session.read().await;
        if s.cues.last().is_some_and(|c| c.done) {
            break;
        }
        drop(s);
        tokio::time::sleep(Duration::from_millis(25)).await;
    }

    let snap: serde_json::Value = http
        .get(format!("{base}/api/state"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();

    let cues = snap["cues"].as_array().unwrap();
    assert_eq!(cues.len(), 1);
    assert_eq!(cues[0]["model"], "mock-qwen3-30b-a3b");
    assert_eq!(
        cues[0]["content"],
        "- Backups use encrypted Btrfs + restic."
    );
    assert!(cues[0]["error"].is_null());

    // 4. Verify Markdown export
    let exp: serde_json::Value = http
        .post(format!("{base}/api/export"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let exported_path = exp["path"].as_str().unwrap();
    let exported_md = std::fs::read_to_string(exported_path).unwrap();
    assert!(exported_md.contains("[THEM]"));
    assert!(exported_md.contains("encrypted Btrfs + restic."));

    // 5. Verify health, context, settings, and clear endpoints
    let health: serde_json::Value = http
        .get(format!("{base}/api/health"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(health["status"], "ok");

    let ctx_resp = http
        .post(format!("{base}/api/context"))
        .json(&json!({ "context": "Updated meeting notes" }))
        .send()
        .await
        .unwrap();
    assert!(ctx_resp.status().is_success());

    let set_resp = http
        .post(format!("{base}/api/settings"))
        .json(&json!({ "auto_cue": true, "model": "custom-model" }))
        .send()
        .await
        .unwrap();
    assert!(set_resp.status().is_success());

    let after_settings: serde_json::Value = http
        .get(format!("{base}/api/state"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(after_settings["context"], "Updated meeting notes");
    assert_eq!(after_settings["auto_cue"], true);
    assert_eq!(after_settings["model"], "custom-model");

    let clear_resp = http.post(format!("{base}/api/clear")).send().await.unwrap();
    assert!(clear_resp.status().is_success());
    let after_clear: serde_json::Value = http
        .get(format!("{base}/api/state"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(after_clear["transcript"].as_array().unwrap().is_empty());
    assert!(after_clear["cues"].as_array().unwrap().is_empty());
}
