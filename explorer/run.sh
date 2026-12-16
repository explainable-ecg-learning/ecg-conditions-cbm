#!/usr/bin/env bash
# Launch the ECG Conditions CBM Explorer FastAPI server.
# Usage: ./explorer/run.sh [PORT=8044] [HOST=127.0.0.1]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
UVICORN="$REPO_ROOT/.venv/bin/uvicorn"

if [[ ! -x "$UVICORN" ]]; then
  echo "uvicorn not found at $UVICORN" >&2
  exit 1
fi

PORT="${1:-${EXPLORER_PORT:-8044}}"
HOST="${2:-${EXPLORER_HOST:-127.0.0.1}}"

cd "$REPO_ROOT"
echo "Starting ECG Conditions CBM Explorer at http://${HOST}:${PORT}"
exec "$UVICORN" explorer.app:app --host "$HOST" --port "$PORT"
