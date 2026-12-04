use std::net::SocketAddr;
use std::sync::Arc;

use anyhow::{Context, Result};
use clap::Parser;
use tracing::{info, warn};
use tracing_subscriber::EnvFilter;

use meet_cue::audio::list_audio_devices;
use meet_cue::config::{
    AppConfig, Cli, Command, DownloadModelArgs, ServeArgs, TriggerArgs, default_models_dir,
    load_context_files,
};
use meet_cue::llm::LlmClient;
use meet_cue::server::{AppState, build_router};
use meet_cue::stt::{SttClient, SupervisedWhisperServer, download_whisper_model};

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("meet_cue=info")),
        )
        .with_target(false)
        .init();

    let cli = Cli::parse();
    match cli.command {
        Some(Command::Serve(args)) => run_serve(*args).await,
        Some(Command::Trigger(args)) => run_trigger(args).await,
        Some(Command::Devices) => run_devices().await,
        Some(Command::DownloadModel(args)) => run_download_model(args).await,
        None => run_serve(cli.serve).await,
    }
}

async fn run_serve(args: ServeArgs) -> Result<()> {
    let cfg = AppConfig::load(args)?;
    let initial_context = load_context_files(&cfg.context_paths)?;

    // Keep supervised child alive for the lifetime of `serve`.
    let mut _supervised_whisper: Option<SupervisedWhisperServer> = None;
    let stt_client = if let Some(url) = cfg.stt_url.clone() {
        info!(stt_url = %url, "using external STT endpoint");
        Some(SttClient::new(url, cfg.stt_model.clone())?)
    } else if let Some(model_path) = cfg.whisper_model.clone() {
        match SupervisedWhisperServer::spawn(&model_path, cfg.whisper_port, cfg.whisper_threads)
            .await
        {
            Ok(srv) => {
                let client = SttClient::new(srv.endpoint.clone(), None)?;
                _supervised_whisper = Some(srv);
                Some(client)
            }
            Err(err) => {
                warn!(error = %err, "could not start local whisper-server; continuing without STT");
                None
            }
        }
    } else {
        warn!(
            "no Whisper model found in {} — run `meet-cue download-model` or pass --stt-url",
            default_models_dir().display()
        );
        None
    };

    let llm = LlmClient::new(
        cfg.llm_url.clone(),
        cfg.model.clone(),
        cfg.llm_api_key.clone(),
    )?;

    let (state, utterance_rx, level_rx) =
        AppState::new(cfg.clone(), llm, stt_client, initial_context);
    let stt_worker = state.spawn_audio_workers(utterance_rx, level_rx);
    state.start_or_restart_audio().await;

    let raw_host = cfg.host.trim();
    let ip_str = raw_host
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(raw_host);
    let ip: std::net::IpAddr = ip_str
        .parse()
        .with_context(|| format!("invalid bind host {raw_host:?}"))?;
    let addr = SocketAddr::new(ip, cfg.port);
    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .with_context(|| format!("binding {addr}"))?;

    println!("meet-cue listening on http://{addr}");
    println!("  LLM:  {}", cfg.llm_url);
    if let Some(stt) = &state.stt {
        println!("  STT:  {}", stt.endpoint());
    } else {
        println!("  STT:  (disabled — run `meet-cue download-model` or pass --stt-url)");
    }
    println!("  THEM: {}", cfg.them_source);
    println!("  ME:   {}", cfg.me_source);
    println!("  Hotkey trigger: `meet-cue trigger` (or POST http://{addr}/api/trigger)");

    let app = build_router(state.clone());
    let shutdown_state = Arc::clone(&state);
    axum::serve(listener, app)
        .with_graceful_shutdown(async move {
            shutdown_signal().await;
            shutdown_state.begin_shutdown();
        })
        .await?;

    state.stop_audio_and_close_utterances().await;
    let _ = stt_worker.await;

    // Auto-export non-empty transcript on clean exit.
    let s = state.session.read().await;
    if !s.transcript.is_empty() {
        match s.export_markdown(&cfg.export_dir) {
            Ok(path) => info!(path = %path.display(), "saved meeting transcript on exit"),
            Err(err) => warn!(error = %err, "failed to save transcript on exit"),
        }
    }

    Ok(())
}

async fn run_trigger(args: TriggerArgs) -> Result<()> {
    let url = format!("{}/api/trigger", args.url.trim_end_matches('/'));
    let http = reqwest::Client::new();
    let resp = http
        .post(&url)
        .json(&serde_json::json!({ "prompt": args.prompt }))
        .send()
        .await
        .with_context(|| format!("connecting to {url} — is `meet-cue serve` running?"))?;

    if !resp.status().is_success() {
        anyhow::bail!("trigger failed: HTTP {}", resp.status());
    }
    let body = resp.text().await.unwrap_or_default();
    println!("{body}");
    Ok(())
}

async fn run_devices() -> Result<()> {
    let devs = list_audio_devices().await?;
    println!(
        "Default sink:   {}",
        devs.default_sink.as_deref().unwrap_or("(unknown)")
    );
    println!(
        "Default source: {}",
        devs.default_source.as_deref().unwrap_or("(unknown)")
    );
    println!("\nMonitors (for --them-source):");
    for s in devs.sources.iter().filter(|s| s.is_monitor) {
        println!("  [{}] {} ({})", s.state, s.name, s.spec);
    }
    println!("\nMicrophones (for --me-source):");
    for s in devs.sources.iter().filter(|s| !s.is_monitor) {
        println!("  [{}] {} ({})", s.state, s.name, s.spec);
    }
    Ok(())
}

async fn run_download_model(args: DownloadModelArgs) -> Result<()> {
    let dir = args.dir.unwrap_or_else(default_models_dir);
    download_whisper_model(&args.model, &dir).await?;
    Ok(())
}

async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
    info!("received Ctrl+C, shutting down");
}
