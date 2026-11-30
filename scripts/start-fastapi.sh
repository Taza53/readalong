#!/usr/bin/env bash
# Start Kokoro-FastAPI on port 8880 for READALONG_TTS=fastapi.
set -euo pipefail

service=${KOKORO_FASTAPI_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/readalong/kokoro-fastapi}

if [[ ! -x "$service/.venv/bin/python" ]]; then
  echo "Kokoro-FastAPI is not set up at $service" >&2
  exit 1
fi

cd "$service"
exec env \
  USE_GPU=true \
  ENABLE_MIOPEN=false \
  MODEL_DIR="$service/api/src/models" \
  VOICES_DIR="$service/api/src/voices/v1_0" \
  PYTHONPATH="$service:$service/api" \
  WEB_PLAYER_PATH="$service/web" \
  "$service/.venv/bin/python" -m uvicorn api.src.main:app --host "${HOST:-127.0.0.1}" --port "${PORT:-8880}"
