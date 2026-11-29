#!/usr/bin/env bash
# One-time download. Models live outside the repo and are never committed.
set -euo pipefail

DATA_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/readalong/models"
CACHE="$DATA_DIR/.downloads"
mkdir -p "$CACHE"

fetch() {
  local name="$1" url="$2" sha="$3"
  local path="$CACHE/$name"
  if [[ -f "$path" ]] && echo "$sha  $path" | sha256sum -c --status; then
    echo "Using cached $name"
    return
  fi
  echo "Downloading $name..."
  curl -fL --retry 3 -o "$path" "$url"
  echo "$sha  $path" | sha256sum -c -
}

fetch kokoro-en-v0_19.tar.bz2 \
  https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/kokoro-en-v0_19.tar.bz2 \
  912804855a04745fa77a30be545b3f9a5d15c4d66db00b88cbcd4921df605ac7
fetch lexicon-en-us.txt \
  https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/lexicon-en-us.txt \
  8b67ae549a465eee78f92ecb74644ad90c3c58ce65f19c68baf85878a10ef73a
fetch english-mfa-v3.1.0.tar.bz2 \
  https://github.com/k2-fsa/sherpa-onnx/releases/download/fa-models/english-mfa-v3.1.0.tar.bz2 \
  86235e50fc9a8d9351c5622756c2cacd5164e3211fcbdf84bedbd00c98e916da

tar -xjf "$CACHE/kokoro-en-v0_19.tar.bz2" -C "$DATA_DIR"
cp "$CACHE/lexicon-en-us.txt" "$DATA_DIR/lexicon-en-us.txt"
tar -xjf "$CACHE/english-mfa-v3.1.0.tar.bz2" -C "$DATA_DIR"

echo "Models ready in $DATA_DIR"
