{ pkgs ? import <nixpkgs> {} }:

let
  myPython = pkgs.python312.withPackages (ps: with ps; [
    numpy
    torch
    transformers
    librosa
  ]);
in
pkgs.mkShell {
  buildInputs = [
    myPython
    pkgs.ffmpeg
    pkgs.alsa-utils
  ];

  shellHook = ''
    echo -e "\033[0;32mSpeech Emotion Recognition environment ready.\033[0m"
    echo ""
    echo "Run: bash record_audio.sh to record a 5 second audio file."
    echo "Run: python emo.py file.wav to start the emotional recognition inference."
  '';
}
