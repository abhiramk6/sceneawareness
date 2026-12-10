#!/bin/zsh
# Starts the local API/website, loading GEMINI_API_KEY from the git-ignored .env file.
cd "$(dirname "$0")"
export DEPTH_MODEL="${DEPTH_MODEL:-depth-anything/Depth-Anything-V2-Small-hf}"
export FASTSAM_IMGSZ="${FASTSAM_IMGSZ:-640}"
[ -f .env ] && set -a && source .env && set +a
exec .venv/bin/python -m uvicorn smart_glasses.main:app --host "${SERVER_HOST:-0.0.0.0}" --port "${SERVER_PORT:-8000}"
