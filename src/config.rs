use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use clap::{Args, Parser, Subcommand};
use serde::{Deserialize, Serialize};

pub const DEFAULT_PORT: u16 = 4190;
pub const DEFAULT_LLM_URL: &str = "http://127.0.0.1:9337/v1";
pub const DEFAULT_WHISPER_PORT: u16 = 8178;
pub const DEFAULT_WHISPER_MODEL_NAME: &str = "small.en-q5_1";

pub const DEFAULT_SYSTEM_PROMPT: &str = "\
You are a silent, real-time meeting copilot assisting the user ([ME]) during a live call with [THEM].

Rules:
- Output 2 to 4 ultra-concise bullet points the user can scan in 2 seconds while speaking.
- No preamble, no greetings, no filler ('Sure, here is...', 'You could say...').
- Ground every claim in the provided meeting context when relevant; never invent numbers, dates, or commitments.
- If the question is ambiguous or depends on a tradeoff, state the direct answer first, then one crisp clarifying question [ME] can ask back.
- Keep each bullet under 18 words. Plain, natural spoken phrasing.";

#[derive(Debug, Parser)]
#[command(
    name = "meet-cue",
    version,
    about = "Live local meeting copilot for PipeWire + CPU Whisper + Mesh-LLM",
    args_conflicts_with_subcommands = true
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Option<Command>,

    #[command(flatten)]
    pub serve: ServeArgs,
}

#[derive(Debug, Subcommand)]
pub enum Command {
    /// Start the live meeting copilot daemon and floating web UI (default)
    Serve(Box<ServeArgs>),
    /// Fire a live cue on the running meet-cue daemon (ideal for Hyprland keybinds)
    Trigger(TriggerArgs),
    /// List available PipeWire/PulseAudio audio sources (monitors for [THEM] and mics for [ME])
    Devices,
    /// Download a GGML English Whisper model into ~/.local/share/meet-cue/models/
    DownloadModel(DownloadModelArgs),
}

#[derive(Debug, Clone, Default, Args)]
pub struct ServeArgs {
    /// Optional TOML config file (defaults to ~/.config/meet-cue/config.toml if present)
    #[arg(long, env = "MEET_CUE_CONFIG")]
    pub config: Option<PathBuf>,

    /// Bind host for the local web UI and API
    #[arg(long, env = "MEET_CUE_HOST")]
    pub host: Option<String>,

    /// Bind port for the local web UI and API
    #[arg(long, env = "MEET_CUE_PORT")]
    pub port: Option<u16>,

    /// OpenAI-compatible LLM base URL (defaults to Mesh-LLM on http://127.0.0.1:9337/v1)
    #[arg(long, env = "MEET_CUE_LLM_URL")]
    pub llm_url: Option<String>,

    /// Model ID to send to the LLM endpoint (auto-discovers from /v1/models when omitted)
    #[arg(long, env = "MEET_CUE_MODEL")]
    pub model: Option<String>,

    /// Optional Bearer API key for the LLM endpoint
    #[arg(long, env = "MEET_CUE_LLM_API_KEY")]
    pub llm_api_key: Option<String>,

    /// External STT transcription URL (e.g. http://127.0.0.1:9337/v1/audio/transcriptions).
    /// When omitted, meet-cue auto-spawns CPU-only whisper-server if a local model exists.
    #[arg(long, env = "MEET_CUE_STT_URL")]
    pub stt_url: Option<String>,

    /// Optional model field sent to external OpenAI/Skippy STT endpoints
    #[arg(long, env = "MEET_CUE_STT_MODEL")]
    pub stt_model: Option<String>,

    /// Local GGML Whisper model path for supervised CPU whisper-server
    #[arg(long, env = "MEET_CUE_WHISPER_MODEL")]
    pub whisper_model: Option<PathBuf>,

    /// CPU threads for supervised whisper-server (defaults to half of logical cores, min 2, max 6)
    #[arg(long, env = "MEET_CUE_WHISPER_THREADS")]
    pub whisper_threads: Option<usize>,

    /// Port for supervised local whisper-server
    #[arg(long, env = "MEET_CUE_WHISPER_PORT")]
    pub whisper_port: Option<u16>,

    /// PipeWire/PulseAudio source for [THEM] (default: @DEFAULT_MONITOR@)
    #[arg(long, env = "MEET_CUE_THEM_SOURCE")]
    pub them_source: Option<String>,

    /// PipeWire/PulseAudio source for [ME] (default: @DEFAULT_SOURCE@)
    #[arg(long, env = "MEET_CUE_ME_SOURCE")]
    pub me_source: Option<String>,

    /// Start without capturing audio (useful for UI/LLM testing)
    #[arg(long)]
    pub no_audio: bool,

    /// Automatically trigger cues when [THEM] asks a question
    #[arg(long)]
    pub auto_cue: bool,

    /// Markdown/text files or directories to preload as meeting context (repeatable)
    #[arg(long = "context", short = 'c')]
    pub context_paths: Vec<PathBuf>,

    /// Directory for exported Markdown meeting transcripts
    #[arg(long, env = "MEET_CUE_EXPORT_DIR")]
    pub export_dir: Option<PathBuf>,
}

#[derive(Debug, Clone, Args)]
pub struct TriggerArgs {
    /// Base URL of the running meet-cue server
    #[arg(long, env = "MEET_CUE_URL", default_value = "http://127.0.0.1:4190")]
    pub url: String,

    /// Optional custom instruction (e.g. "Give a concise pushback on timeline")
    #[arg(long, short = 'p')]
    pub prompt: Option<String>,
}

#[derive(Debug, Clone, Args)]
pub struct DownloadModelArgs {
    /// Whisper GGML model variant (e.g. small.en-q5_1, base.en-q5_1, medium.en-q5_0, tiny.en-q5_1)
    #[arg(long, default_value = DEFAULT_WHISPER_MODEL_NAME)]
    pub model: String,

    /// Target directory (defaults to ~/.local/share/meet-cue/models)
    #[arg(long)]
    pub dir: Option<PathBuf>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
struct FileConfig {
    host: Option<String>,
    port: Option<u16>,
    llm_url: Option<String>,
    model: Option<String>,
    llm_api_key: Option<String>,
    stt_url: Option<String>,
    stt_model: Option<String>,
    whisper_model: Option<PathBuf>,
    whisper_threads: Option<usize>,
    whisper_port: Option<u16>,
    them_source: Option<String>,
    me_source: Option<String>,
    auto_cue: Option<bool>,
    auto_cue_cooldown_secs: Option<u64>,
    transcript_window_entries: Option<usize>,
    system_prompt: Option<String>,
    context_paths: Option<Vec<PathBuf>>,
    export_dir: Option<PathBuf>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppConfig {
    pub host: String,
    pub port: u16,
    pub llm_url: String,
    pub model: Option<String>,
    #[serde(skip_serializing)]
    pub llm_api_key: Option<String>,
    pub stt_url: Option<String>,
    pub stt_model: Option<String>,
    pub whisper_model: Option<PathBuf>,
    pub whisper_threads: usize,
    pub whisper_port: u16,
    pub them_source: String,
    pub me_source: String,
    pub no_audio: bool,
    pub auto_cue: bool,
    pub auto_cue_cooldown_secs: u64,
    pub transcript_window_entries: usize,
    pub system_prompt: String,
    pub context_paths: Vec<PathBuf>,
    pub export_dir: PathBuf,
}

impl AppConfig {
    pub fn load(args: ServeArgs) -> Result<Self> {
        let cfg_path = args.config.clone().or_else(|| {
            let p = default_config_path();
            p.exists().then_some(p)
        });

        let file_cfg: FileConfig = if let Some(path) = cfg_path {
            let raw = std::fs::read_to_string(&path)
                .with_context(|| format!("reading config {}", path.display()))?;
            toml::from_str(&raw).with_context(|| format!("parsing config {}", path.display()))?
        } else {
            FileConfig::default()
        };

        let logical_cpus = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        let default_threads = (logical_cpus / 2).clamp(2, 6);

        let mut context_paths = file_cfg.context_paths.unwrap_or_default();
        context_paths.extend(args.context_paths);

        let explicit_whisper = args.whisper_model.or(file_cfg.whisper_model);
        let whisper_model = explicit_whisper.or_else(find_default_whisper_model);

        Ok(Self {
            host: args
                .host
                .or(file_cfg.host)
                .unwrap_or_else(|| "127.0.0.1".to_string()),
            port: args.port.or(file_cfg.port).unwrap_or(DEFAULT_PORT),
            llm_url: args
                .llm_url
                .or(file_cfg.llm_url)
                .unwrap_or_else(|| DEFAULT_LLM_URL.to_string()),
            model: args.model.or(file_cfg.model),
            llm_api_key: args.llm_api_key.or(file_cfg.llm_api_key),
            stt_url: args.stt_url.or(file_cfg.stt_url),
            stt_model: args.stt_model.or(file_cfg.stt_model),
            whisper_model,
            whisper_threads: args
                .whisper_threads
                .or(file_cfg.whisper_threads)
                .unwrap_or(default_threads),
            whisper_port: args
                .whisper_port
                .or(file_cfg.whisper_port)
                .unwrap_or(DEFAULT_WHISPER_PORT),
            them_source: args
                .them_source
                .or(file_cfg.them_source)
                .unwrap_or_else(|| "@DEFAULT_MONITOR@".to_string()),
            me_source: args
                .me_source
                .or(file_cfg.me_source)
                .unwrap_or_else(|| "@DEFAULT_SOURCE@".to_string()),
            no_audio: args.no_audio,
            auto_cue: args.auto_cue || file_cfg.auto_cue.unwrap_or(false),
            auto_cue_cooldown_secs: file_cfg.auto_cue_cooldown_secs.unwrap_or(10),
            transcript_window_entries: file_cfg.transcript_window_entries.unwrap_or(40),
            system_prompt: file_cfg
                .system_prompt
                .unwrap_or_else(|| DEFAULT_SYSTEM_PROMPT.to_string()),
            context_paths,
            export_dir: args
                .export_dir
                .or(file_cfg.export_dir)
                .unwrap_or_else(default_export_dir),
        })
    }
}

pub fn default_config_path() -> PathBuf {
    dirs::config_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("meet-cue")
        .join("config.toml")
}

pub fn default_models_dir() -> PathBuf {
    dirs::data_local_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("meet-cue")
        .join("models")
}

pub fn default_export_dir() -> PathBuf {
    dirs::data_local_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("meet-cue")
        .join("transcripts")
}

/// Searches ~/.local/share/meet-cue/models for a downloaded English GGML model.
pub fn find_default_whisper_model() -> Option<PathBuf> {
    let dir = default_models_dir();
    let preferred = [
        "ggml-small.en-q5_1.bin",
        "ggml-small.en.bin",
        "ggml-base.en-q5_1.bin",
        "ggml-base.en.bin",
        "ggml-medium.en-q5_0.bin",
        "ggml-tiny.en-q5_1.bin",
    ];
    for name in preferred {
        let p = dir.join(name);
        if p.is_file() {
            return Some(p);
        }
    }
    let entries = std::fs::read_dir(&dir).ok()?;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) == Some("bin") && path.is_file() {
            return Some(path);
        }
    }
    None
}

/// Loads all Markdown/text context files (and files inside provided directories).
pub fn load_context_files(paths: &[PathBuf]) -> Result<String> {
    let mut sections = Vec::new();
    for path in paths {
        collect_context_path(path, &mut sections)?;
    }
    Ok(sections.join("\n\n"))
}

fn collect_context_path(path: &Path, out: &mut Vec<String>) -> Result<()> {
    if path.is_file() {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("reading context file {}", path.display()))?;
        let trimmed = text.trim();
        if !trimmed.is_empty() {
            out.push(format!("### {}\n{}", path.display(), trimmed));
        }
        return Ok(());
    }
    if path.is_dir() {
        let mut files: Vec<PathBuf> = std::fs::read_dir(path)
            .with_context(|| format!("reading context dir {}", path.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.is_file()
                    && matches!(
                        p.extension().and_then(|e| e.to_str()),
                        Some("md" | "txt" | "org" | "rst")
                    )
            })
            .collect();
        files.sort();
        for f in files {
            collect_context_path(&f, out)?;
        }
        return Ok(());
    }
    anyhow::bail!(
        "context path {} does not exist or is not a file/directory",
        path.display()
    );
}
