{
  description = "meet-cue: live local meeting copilot for PipeWire + Whisper CPU + Mesh-LLM";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/2786a2a72088ecf32aea5b3ec52099e6a7cff78f";
  };

  outputs =
    {
      self,
      nixpkgs,
    }:
    let
      inherit (nixpkgs) lib;
      systems = [
        "x86_64-linux"
        "aarch64-linux"
      ];
      forAllSystems = f: lib.genAttrs systems (system: f (import nixpkgs { inherit system; }));
    in
    {
      formatter = forAllSystems (pkgs: pkgs.nixfmt-tree);

      packages = forAllSystems (
        pkgs:
        let
          runtimeDeps = [
            pkgs.whisper-cpp
            pkgs.pulseaudio
            pkgs.pipewire
          ];
          meet-cue = pkgs.rustPlatform.buildRustPackage {
            pname = "meet-cue";
            version = "0.1.0";
            src = ./.;
            cargoLock.lockFile = ./Cargo.lock;

            nativeBuildInputs = [ pkgs.makeWrapper ];

            postFixup = ''
              wrapProgram $out/bin/meet-cue \
                --prefix PATH : ${lib.makeBinPath runtimeDeps}
            '';

            meta = with lib; {
              description = "Live local meeting copilot for Google Meet on Linux (PipeWire + CPU Whisper + Mesh-LLM)";
              license = licenses.mit;
              mainProgram = "meet-cue";
              platforms = platforms.linux;
            };
          };
        in
        {
          default = meet-cue;
          inherit meet-cue;
        }
      );

      devShells = forAllSystems (pkgs: {
        default = pkgs.mkShell {
          packages = with pkgs; [
            rustc
            cargo
            rustfmt
            clippy
            just
            curl
            jq
            whisper-cpp
            pulseaudio
            pipewire
          ];
        };
      });
    };
}
