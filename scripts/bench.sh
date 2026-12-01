#!/usr/bin/env bash
# Fixed-corpus TTS benchmark. Usage: scripts/bench.sh <webgpu|fastapi|cpu> [runs] [output.csv]
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"

backend=${1:-webgpu}
runs=${2:-3}
out=${3:-bench-results.csv}

export SHERPA_ONNX_LIB_DIR=${SHERPA_ONNX_LIB_DIR:-/tmp/opencode/sherpa/lib}
export LD_LIBRARY_PATH="$SHERPA_ONNX_LIB_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export READALONG_TTS="$backend"

cargo build --release --bin bench

if [[ ! -f "$out" ]]; then
  echo "backend,sentences,duration_s,samples,sample_rate,nan,inf,min,max,rms,wall_s" > "$out"
fi

for ((i = 0; i < runs; i++)); do
  data=$(mktemp -d)
  mkdir -p "$data/readalong"
  ln -s "${XDG_DATA_HOME:-$HOME/.local/share}/readalong/models" "$data/readalong/models"
  if [[ -d "${XDG_DATA_HOME:-$HOME/.local/share}/readalong/kokoro-fastapi" ]]; then
    ln -s "${XDG_DATA_HOME:-$HOME/.local/share}/readalong/kokoro-fastapi" "$data/readalong/kokoro-fastapi"
  fi
  echo "run $((i + 1))/$runs ($backend)" >&2
  XDG_DATA_HOME="$data" ./target/release/bench >> "$out"
  rm -rf "$data"
done

cat "$out"
