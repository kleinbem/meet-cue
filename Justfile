default:
    @just --list

# Format, clippy, and unit/integration tests
check:
    cargo fmt --all -- --check
    cargo clippy --all-targets -- -D warnings
    cargo test

# Run tests only
test:
    cargo test

# Download default English Whisper model (small.en-q5_1, ~190 MB)
download-model model="small.en-q5_1":
    cargo run -- download-model --model {{model}}

# List PipeWire/PulseAudio sources (monitors and mics)
devices:
    cargo run -- devices

# Run meet-cue live server
[positional-arguments]
run *args:
    cargo run -- serve "$@"

# Trigger a cue on the running daemon
[positional-arguments]
trigger *args:
    cargo run -- trigger "$@"
