#!/usr/bin/env bash
# Start Kokoro-FastAPI on port 8880 for READALONG_TTS=fastapi.
set -euo pipefail

service=${KOKORO_FASTAPI_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/readalong/kokoro-fastapi}
pidfile=${XDG_DATA_HOME:-$HOME/.local/share}/readalong/fastapi.pid

if [[ ! -x "$service/.venv/bin/python" ]]; then
  echo "Kokoro-FastAPI is not set up at $service" >&2
  exit 1
fi

mkdir -p "$(dirname "$pidfile")"
echo "$$" > "$pidfile"
child=
cleanup() {
  if [[ -n "$child" ]]; then
    kill "$child" 2>/dev/null || true
  fi
  rm -f "$pidfile"
}
trap cleanup EXIT
trap 'exit 143' INT TERM

cd "$service"
env \
  USE_GPU=true \
  ENABLE_MIOPEN=false \
  MODEL_DIR="$service/api/src/models" \
  VOICES_DIR="$service/api/src/voices/v1_0" \
  PYTHONPATH="$service:$service/api" \
  WEB_PLAYER_PATH="$service/web" \
  "$service/.venv/bin/python" -m uvicorn api.src.main:app --host "${HOST:-127.0.0.1}" --port "${PORT:-8880}" &
child=$!
wait "$child"
