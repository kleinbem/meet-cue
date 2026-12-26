# Architecture

`meet-cue` is a local Linux meeting copilot built in Rust (Axum + Tokio) that captures dual-channel audio, transcribes utterances locally via Whisper, and streams concise LLM cue responses to a browser UI over Server-Sent Events (SSE).

## Module Boundaries

| Layer | Path | Responsibility |
|---|---|---|
| CLI & bootstrap | `src/main.rs`, `src/lib.rs`, `src/config.rs` | Clap CLI (`serve`, `trigger`, `devices`, `download-model`), TOML/env/flag config merging (`AppConfig`), context-file loading (`load_context_files`), and runtime wiring of audio, STT, LLM, and HTTP server. |
| Audio capture & VAD | `src/audio.rs`, `src/vad.rs` | Dual-channel PipeWire/PulseAudio capture (`ChannelCapture` via `parec`, `list_audio_devices`) and 16 kHz / 20 ms frame RMS voice-activity detection (`VadConfig`) emitting segmented utterances and live audio levels. |
| Speech-to-text | `src/stt.rs` | Local `whisper-server` child-process supervisor (`SupervisedWhisperServer`), model downloader (`download_whisper_model`), and multipart WAV transcription client (`SttClient`) supporting local Whisper and OpenAI-compatible endpoints. |
| Session & transcript | `src/session.rs` | Speaker-tagged (`THEM` / `ME`) transcript ring/history (`TranscriptEntry`, `Speaker`), cue history, and session context management. |
| LLM streaming client | `src/llm.rs` | OpenAI-compatible streaming chat client (`LlmClient`) that formats meeting context + recent transcript and streams concise spoken cue bullets back over an `mpsc` channel. |
| HTTP/SSE server & UI | `src/server.rs`, `src/ui/index.html` | Axum router (`build_router`, `AppState`) exposing SSE event stream, cue trigger/context/device endpoints, and the embedded single-file HTML/JS live UI. |
| Integration tests & Nix | `tests/e2e.rs`, `flake.nix`, `Justfile` | End-to-end HTTP/SSE and mock STT/LLM integration tests, plus Nix package wrapping `whisper-cpp`, `pulseaudio`, and `pipewire` onto `PATH`. |

## Key Invariants

- **Dual-channel attribution**: Remote audio (`THEM`) and local microphone (`ME`) stay separated end-to-end from `ChannelCapture` through `Speaker` tags into LLM prompts.
- **Supervised child lifecycle**: `SupervisedWhisperServer` and `parec` capture children must terminate cleanly when `serve` exits or audio sources restart.
- **Loopback privacy by default**: Default bind host is loopback; meeting audio and transcripts never leave the host unless the operator explicitly points `--llm-url` or `--stt-url` at a remote endpoint.
- **Zero-warning verification**: `just check` (`cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test`) is the canonical gate.
