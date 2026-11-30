#!/usr/bin/env bash
# One-time download. Models live outside the repo and are never committed.
set -euo pipefail

for tool in espeak-ng rubberband; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    echo "$tool is required. Install it with your package manager." >&2
    exit 1
  fi
done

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

fetch kokoro-multi-lang-v1_1.tar.bz2 \
  https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/kokoro-multi-lang-v1_1.tar.bz2 \
  b78e1ac42b852e839cceaafbe88f66806bf5860992d1d7b9a3f2ad1198427aed
fetch english-mfa-v3.1.0.tar.bz2 \
  https://github.com/k2-fsa/sherpa-onnx/releases/download/fa-models/english-mfa-v3.1.0.tar.bz2 \
  86235e50fc9a8d9351c5622756c2cacd5164e3211fcbdf84bedbd00c98e916da
fetch pdfium-linux-x64.tgz \
  https://github.com/bblanchon/pdfium-binaries/releases/download/chromium/8179/pdfium-linux-x64.tgz \
  b4766a6bf2856efbcc6c3cc7d6ae9022bdc6bb36ddc1acdd92d1f1873f773f4b

tar -xjf "$CACHE/kokoro-multi-lang-v1_1.tar.bz2" -C "$DATA_DIR"
tar -xjf "$CACHE/english-mfa-v3.1.0.tar.bz2" -C "$DATA_DIR"
mkdir -p "$DATA_DIR/pdfium"
tar -xzf "$CACHE/pdfium-linux-x64.tgz" -C "$DATA_DIR/pdfium" --strip-components=1

echo "Models ready in $DATA_DIR"
