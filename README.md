# meet-cue

Live, 100% local meeting copilot for Linux (PipeWire + CPU Whisper + Mesh-LLM).

- **Dual-channel PipeWire capture:** taps your output monitor (`[THEM]`) and microphone (`[ME]`) separately at 16 kHz mono for clean speaker attribution without diarization overhead.
- **CPU-only English Whisper:** auto-supervises `whisper-server --no-gpu --language en --suppress-nst` so your GPU (e.g. Radeon 780M / Intel iGPU) stays 100% free for `mesh-llm` (Skippy). Or point `--stt-url` directly at `mesh-llm`'s `/v1/audio/transcriptions` anytime.
- **Skippy KV-prefix friendly:** keeps your instructions and preloaded meeting notes immutable in the system prompt so Skippy's `ResidentKv` reuses the prefix across every cue for low time-to-first-token.
- **Floating dark UI + Hyprland hotkey:** open `http://127.0.0.1:4190` in a small borderless side window (e.g. via `chrome-open-in-app`), hit your hotkey (`meet-cue trigger`), and scan 2–4 concise streaming bullets while speaking.

## Quickstart (`nix run`)

The Nix package wraps `meet-cue` with `whisper-cpp`, `pulseaudio` (`parec`/`pactl`), and `pipewire` on `PATH`:

```bash
# 1. Download a fast English Whisper GGML model (~190 MiB, saved to ~/.local/share/meet-cue/models/)
nix run . -- download-model --model small.en-q5_1

# 2. (Optional) Inspect PipeWire monitors & mics
nix run . -- devices

# 3. Start meet-cue (connects to Mesh-LLM on http://127.0.0.1:9337/v1 by default)
nix run . -- serve --context ./meeting-notes.md
```

Then open `http://127.0.0.1:4190` in a small side window.

*(For local hacking, enter `nix develop` and run `cargo run -- ...` or `just check`.)*

## Using the Live UI

- **Header meters (`THEM` / `ME`):** live PipeWire audio levels so you can verify both channels are active before/during a call.
- **Cue (`Ctrl+Enter` or `Cue` button):** streams 2–4 concise bullet points answering the latest `[THEM]` question, pinning the newest card at the top. Triggering again cancels any stale in-flight stream immediately. Inline `<think>...</think>` blocks are stripped automatically.
- **Auto (`Auto: Off` / `Auto: On`):** optional heuristic trigger that automatically fires a cue when `[THEM]` finishes a question (with cooldown). Off by default so small talk never spams you.
- **Context popover:** view or edit your meeting agenda/facts mid-call without restarting. Preload files or directories at startup via repeatable `--context /path/to/notes.md`.
- **Setup popover:** hot-switch `[THEM]` monitor and `[ME]` microphone sources on the fly (handy if Google Meet outputs to a headset/Jabra while your default system sink is HDMI), override the Mesh-LLM model, pause/resume audio capture, clear the session, or export Markdown.
- **Silent follow-up bar (bottom):** type a custom instruction mid-call (e.g. `"give a 1-sentence tradeoff"` or `"push back gently on timeline"`) and press `Enter`.
- **Transcript export:** click **Export MD** in Setup or press `Ctrl+C` to auto-save non-empty sessions to `~/.local/share/meet-cue/transcripts/meeting-<timestamp>.md`.

## Hyprland Integration

Bind a global hotkey to fire a cue without leaving Google Meet:

```hyprlang
bind = SUPER SHIFT, A, exec, curl -fsS -X POST http://127.0.0.1:4190/api/trigger
```

Or using the CLI (supports custom prompts per shortcut):

```hyprlang
bind = SUPER SHIFT, A, exec, meet-cue trigger
bind = SUPER SHIFT, S, exec, meet-cue trigger --prompt "Give a 1-sentence clarifying question to buy time"
```

## Hardware & Mesh-LLM Tuning (e.g. Ryzen 7 8700G + 64 GB RAM)

- **LLM (`mesh-llm` / Skippy on Vulkan):** keep a resident sparse MoE model such as `Qwen3-30B-A3B` or `Gemma-4-26B-A4B` (~16–20 GB). Avoid running Ollama or a second `llama.cpp` server alongside `mesh-llm` so Vulkan memory and DDR5 bandwidth stay uncontended.
- **STT (CPU AVX-512):** `meet-cue` runs `whisper-server --no-gpu` on CPU (`--whisper-threads` defaults to half of logical cores, clamped to 2–6) so live transcription never stalls LLM token streaming.
- **English Whisper model options** (`meet-cue download-model --model <name>`):
  - `base.en-q5_1` (~60 MiB) — fastest, lowest RAM
  - `small.en-q5_1` (~190 MiB, default) — best speed/accuracy balance for live English calls
  - `medium.en-q5_0` (~539 MiB) — higher accuracy for dense technical jargon

## Using External STT (e.g. Mesh-LLM / Skippy `/v1/audio/transcriptions`)

Skip the supervised local `whisper-server` and point STT at a shared Mesh-LLM or OpenAI-compatible transcription endpoint:

```bash
meet-cue serve \
  --llm-url http://127.0.0.1:9337/v1 \
  --stt-url http://127.0.0.1:9337/v1/audio/transcriptions \
  --stt-model whisper-small-en
```

## Configuration

CLI flags override `~/.config/meet-cue/config.toml` (or `--config <path>`), and major flags also accept `MEET_CUE_*` environment variables (see `meet-cue serve --help`).

Example `~/.config/meet-cue/config.toml`:

```toml
host = "127.0.0.1"
port = 4190
llm_url = "http://127.0.0.1:9337/v1"
# model = "Qwen3-30B-A3B-Q4_K_M"   # omit to auto-discover from /v1/models
# stt_url = "http://127.0.0.1:9337/v1/audio/transcriptions"
# stt_model = "whisper-small-en"
# whisper_model = "/home/martin/.local/share/meet-cue/models/ggml-small.en-q5_1.bin"
# whisper_threads = 4
them_source = "@DEFAULT_MONITOR@"
me_source = "@DEFAULT_SOURCE@"
auto_cue = false
auto_cue_cooldown_secs = 10
transcript_window_entries = 40
context_paths = ["/home/martin/notes/current-project.md"]
# export_dir = "/home/martin/.local/share/meet-cue/transcripts"
```

## Local HTTP API

- `GET /` — floating web UI
- `GET /api/health` — STT readiness and configured LLM endpoint information
- `GET /api/state` — current transcript, cues, context, and settings
- `GET /api/events` — SSE stream (`transcript`, `cue_start`, `cue_thinking`, `cue_delta`, `cue_done`, `level`, `settings_updated`, `context_updated`, `cleared`)
- `POST /api/trigger` — fire a cue (`{"prompt": "..."}` optional)
- `POST /api/transcript` — manually inject a line (`{"speaker": "them"|"me", "text": "..."}`)
- `POST /api/context` — update meeting context (`{"context": "..."}`)
- `POST /api/settings` — hot-update `auto_cue`, `model`, `them_source`, `me_source`, or `audio_paused`
- `GET /api/devices` / `GET /api/models` — live PipeWire sources and LLM `/v1/models`
- `POST /api/export` / `POST /api/clear` — export Markdown transcript or clear session

## Development

```bash
nix develop -c just check   # cargo fmt --check, clippy -D warnings, cargo test
nix build --no-link         # full Nix package build + sandbox tests
```
