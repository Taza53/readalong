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

fetch_file() {
  local name="$1" url="$2" sha="$3" dest="$4"
  local path="$CACHE/$name"
  if [[ -f "$path" ]] && echo "$sha  $path" | sha256sum -c --status; then
    echo "Using cached $name"
  else
    echo "Downloading $name..."
    curl -fL --retry 3 -o "$path" "$url"
    echo "$sha  $path" | sha256sum -c -
  fi
  mkdir -p "$(dirname "$dest")"
  cp "$path" "$dest"
}

# ONNX Runtime / WebGPU backend (READALONG_TTS=webgpu).
KOKORO_V1="$DATA_DIR/kokoro-v1_0-onnx"
V1_URL=https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/main
fetch_file kokoro-v1_0-tokenizer.json "$V1_URL/tokenizer.json" \
  77a02c8e164413299b4b4c403b14f8e0e1c1b727db4d46a09d6327b861060a34 \
  "$KOKORO_V1/tokenizer.json"
fetch_file kokoro-v1_0-config.json "$V1_URL/config.json" \
  df34b4f930b23447cd4dc410fabfb42eb3f24e803e6c3f97d618fb359380a36f \
  "$KOKORO_V1/config.json"
SPLIT_URL=https://huggingface.co/safwan-o/Kokoro-82M-split-ONNX/resolve/main
fetch_file kokoro-webgpu-enc.onnx "$SPLIT_URL/enc.onnx" \
  c7d12d0ac666d809ffa49162023b822854a43185195a9f5e82c1d4ac605db680 \
  "$KOKORO_V1/onnx/enc.onnx"
fetch_file dec_webgpu_fp16.onnx "$SPLIT_URL/dec_webgpu_fp16.onnx" \
  19571ca8e3018edbe70ffb1294a4040f4c31ceb025a1eb11398e5bf49fa8a50e \
  "$KOKORO_V1/onnx/dec_webgpu_fp16.onnx"
tar -xjf "$CACHE/kokoro-multi-lang-v1_1.tar.bz2" -C "$DATA_DIR"
# af_maple is v1.1 speaker 0 in sherpa's voices.bin; the v1.0 ONNX repo has no af_maple.bin.
mkdir -p "$KOKORO_V1/voices"
head -c $((510 * 256 * 4)) "$DATA_DIR/kokoro-multi-lang-v1_1/voices.bin" \
  > "$KOKORO_V1/voices/af_maple.bin"
tar -xjf "$CACHE/english-mfa-v3.1.0.tar.bz2" -C "$DATA_DIR"
mkdir -p "$DATA_DIR/pdfium"
tar -xzf "$CACHE/pdfium-linux-x64.tgz" -C "$DATA_DIR/pdfium" --strip-components=1

echo "Models ready in $DATA_DIR"
