#!/usr/bin/env bash
# One-command launcher for Credo: creates the virtualenv, installs anything
# missing, then runs the backend and the frontend together.
set -euo pipefail
cd "$(dirname "$0")"

PYTHON_BIN="${CREDO_PYTHON:-python3}"
BACKEND_PORT="${CREDO_PORT:-8000}"

command -v "$PYTHON_BIN" >/dev/null 2>&1 || {
  echo "Python 3.12+ is required but '$PYTHON_BIN' was not found." >&2
  exit 1
}
command -v npm >/dev/null 2>&1 || {
  echo "Node.js 20+ is required but 'npm' was not found." >&2
  exit 1
}
command -v ffmpeg >/dev/null 2>&1 || {
  echo "Warning: ffmpeg was not found on PATH. Video analysis needs it." >&2
}

if [ ! -d .venv ]; then
  echo "==> Creating virtual environment (.venv)"
  "$PYTHON_BIN" -m venv .venv
fi

# shellcheck disable=SC1091
. .venv/bin/activate

if [ ! -f .venv/.credo-installed ] || [ requirements.txt -nt .venv/.credo-installed ]; then
  echo "==> Installing Python dependencies"
  python -m pip install --upgrade pip
  python -m pip install -r requirements.txt
  python -m pip install -e .
  date > .venv/.credo-installed
fi

if [ ! -f .env ] && [ -f .env.example ]; then
  cp .env.example .env
fi

if [ ! -d frontend/node_modules ]; then
  echo "==> Installing frontend dependencies"
  (cd frontend && npm install)
fi

echo "==> Starting Credo backend on http://127.0.0.1:${BACKEND_PORT}"
python -m uvicorn credo.api.app:app --host 127.0.0.1 --port "${BACKEND_PORT}" &
BACKEND_PID=$!
cleanup() {
  kill "$BACKEND_PID" >/dev/null 2>&1 || true
}
trap cleanup EXIT INT TERM

for _ in $(seq 1 90); do
  if curl -sf "http://127.0.0.1:${BACKEND_PORT}/health" >/dev/null 2>&1; then
    break
  fi
  sleep 1
done

echo "==> Starting Credo UI on http://localhost:5173"
(cd frontend && CREDO_API_PORT="${BACKEND_PORT}" npm run dev)
