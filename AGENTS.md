# AGENTS.md

Guidance for AI assistants working on `meet-cue`.

## Architecture

See `docs/architecture.md` for module boundaries, audio/STT/LLM pipeline flow, and invariants.

`meet-cue` is a single-binary local Rust meeting copilot (`edition = "2024"`) that captures dual-channel PipeWire/PulseAudio audio (`THEM` + `ME`), segments speech with RMS VAD, transcribes locally via `whisper-server` (or OpenAI-compatible STT), streams live SSE transcripts and LLM cues from an Axum web server, and serves a single-file web UI (`src/ui/index.html`).

## Development & Verification

```bash
just check          # cargo fmt --all -- --check, cargo clippy --all-targets -- -D warnings, cargo test
just test           # cargo test (unit + e2e mock HTTP/SSE tests in tests/e2e.rs)
just devices        # List PipeWire/PulseAudio sources
nix build           # Build wrapped binary with whisper-cpp, pulseaudio, and pipewire on PATH
```

## Conventions

- **Local-only default bind**: Keep default HTTP binding on loopback (`127.0.0.1`) so live meeting audio/transcripts are never exposed on LAN unintentionally.
- **No blocking in async tasks**: Subprocess audio capture (`parec`) and `whisper-server` supervision run via `tokio::process` with clean shutdown on drop/cancellation.
- **Zero-warning clippy**: `just check` enforces `cargo fmt --all -- --check` and `cargo clippy --all-targets -- -D warnings`.
