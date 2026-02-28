{
  description = "Speech Emotion Recognition";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = nixpkgs.legacyPackages.${system};

        pythonEnv = pkgs.python312.withPackages (ps: with ps; [
          numpy
          torch
          transformers
          librosa
        ]);

      in
      {
        devShells.default = pkgs.mkShell {
          buildInputs = [
            pythonEnv
            pkgs.ffmpeg
            pkgs.alsa-utils
          ];

          shellHook = ''
            echo -e "\033[0;32mSpeech Emotion Recognition environment ready.\033[0m"
            echo ""
            echo "Run: bash record_audio.sh to record a 5 second audio file."
            echo "Run: python emo.py file.wav to start the emotional recognition inference."
          '';
        };

        apps.default = flake-utils.lib.mkApp {
          drv = pkgs.writeShellScriptBin "emo" ''
            exec ${pythonEnv}/bin/python ${./emo.py} "$@"
          '';
        };
      }
      
    );}
