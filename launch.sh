#!/usr/bin/env bash
# One-command launcher for Credo: creates the virtualenv, installs anything
# missing, then runs the backend and the frontend together.
set -euo pipefail
cd "$(dirname "$0")"

# Detect terminal color capabilities
if [ -t 1 ]; then
  BOLD='\033[1m'
  CYAN='\033[36m'
  GREEN='\033[32m'
  YELLOW='\033[33m'
  RED='\033[31m'
  GRAY='\033[90m'
  NC='\033[0m'
else
  BOLD=''
  CYAN=''
  GREEN=''
  YELLOW=''
  RED=''
  GRAY=''
  NC=''
fi

echo ""

AUTO_YES_FLAG=0
INSTALL_FFMPEG_FLAG=0
REPAIR_FRONTEND_FLAG=0
SETUP_FLAG=0
for arg in "$@"; do
  if [ "$arg" = "--install-ffmpeg" ]; then
    INSTALL_FFMPEG_FLAG=1
  elif [ "$arg" = "--repair-frontend" ]; then
    REPAIR_FRONTEND_FLAG=1
  elif [ "$arg" = "--setup" ]; then
    SETUP_FLAG=1
  elif [ "$arg" = "--auto" ] || [ "$arg" = "--yes" ] || [ "$arg" = "-y" ]; then
    AUTO_YES_FLAG=1
  fi
done

# Clean stray pip redirect files (e.g. =2.15.0)
for stray in "$PWD"/=*; do
  [ -e "$stray" ] || continue
  echo -e "  ${YELLOW}[!] Detected stray pip artifact:${NC} $(basename "$stray")"
  if [ "$AUTO_YES_FLAG" -eq 1 ] || [ ! -t 0 ]; then
    rm -f "$stray"
    echo -e "      ${GREEN}[+]${NC} Automatically removed $(basename "$stray")."
  else
    read -r -p "      Delete stray file automatically now? [Y/n]: " reply
    reply="${reply:-Y}"
    if [ "$reply" = "y" ] || [ "$reply" = "Y" ]; then
      rm -f "$stray"
      echo -e "      ${GREEN}[+]${NC} Removed $(basename "$stray")."
    else
      echo -e "      ${RED}[!] Please delete $(basename "$stray") manually and re-run.${NC}" >&2
      exit 1
    fi
  fi
done

cat << 'EOF'
   ██████╗██████╗ ███████╗██████╗  ██████╗
  ██╔════╝██╔══██╗██╔════╝██╔══██╗██╔═══██╗
  ██║     ██████╔╝█████╗  ██║  ██║██║   ██║
  ██║     ██╔══██╗██╔══╝  ██║  ██║██║   ██║
  ╚██████╗██║  ██║███████╗██████╔╝╚██████╔╝
   ╚═════╝╚═╝  ╚═╝╚══════╝╚═════╝  ╚═════╝

  Credo Platform v0.4.6 Alpha
EOF

echo ""

PYTHON_BIN="${CREDO_PYTHON:-python3}"
BACKEND_PORT="${CREDO_PORT:-8000}"
OLLAMA_URL="${CREDO_OLLAMA_URL:-http://127.0.0.1:11434}"

echo -e "  ${CYAN}[*]${NC} ${BOLD}Checking prerequisites...${NC}"

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo -e "      ${RED}[!] ERROR:${NC} Python 3.12+ was not found ($PYTHON_BIN)." >&2
  exit 1
fi

if ! "$PYTHON_BIN" -c "import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)" >/dev/null 2>&1; then
  PY_VER="$("$PYTHON_BIN" --version 2>&1 || true)"
  echo -e "      ${RED}[!] ERROR:${NC} Python 3.12+ is required. Found: ${PY_VER}" >&2
  exit 1
fi
PY_VER="$("$PYTHON_BIN" --version 2>&1 || true)"
echo -e "      ${GREEN}[+]${NC} Python:          ${BOLD}${PY_VER}${NC}"

if ! command -v node >/dev/null 2>&1; then
  echo -e "      ${RED}[!] ERROR:${NC} Node.js 20+ was not found on PATH." >&2
  exit 1
fi

if ! node -e "process.exit(Number(process.versions.node.split('.')[0]) >= 20 ? 0 : 1)" >/dev/null 2>&1; then
  NODE_VER="$(node --version 2>&1 || true)"
  echo -e "      ${RED}[!] ERROR:${NC} Node.js 20+ is required. Found: ${NODE_VER}" >&2
  exit 1
fi

if ! command -v npm >/dev/null 2>&1; then
  echo -e "      ${RED}[!] ERROR:${NC} npm was not found on PATH." >&2
  exit 1
fi
NPM_VER="$(npm --version 2>&1 || true)"
echo -e "      ${GREEN}[+]${NC} Node.js / npm:   ${BOLD}v${NPM_VER}${NC}"

# Discover FFmpeg and inject into PATH
FFMPEG_STATUS=""
if [ -f "$(pwd)/.tools/ffmpeg/bin/ffmpeg" ] || [ -f "$(pwd)/.tools/ffmpeg/bin/ffmpeg.exe" ]; then
  export PATH="$(pwd)/.tools/ffmpeg/bin:$PATH"
  FFMPEG_STATUS="portable in .tools/ffmpeg"
elif command -v ffmpeg >/dev/null 2>&1; then
  FFMPEG_STATUS="available on PATH"
else
  for candidate in \
    "/usr/bin/ffmpeg" \
    "/usr/local/bin/ffmpeg" \
    "/opt/homebrew/bin/ffmpeg" \
    "$HOME/scoop/shims/ffmpeg.exe" \
    "/c/Program Files/Jellyfin/Server/ffmpeg.exe" \
    "/c/Program Files/Softdeluxe/Free Download Manager/ffmpeg.exe" \
    "/c/Program Files/ffmpeg/bin/ffmpeg.exe" \
    "/c/ffmpeg/bin/ffmpeg.exe" \
    "/c/ProgramData/chocolatey/bin/ffmpeg.exe"; do
    if [ -f "$candidate" ]; then
      export PATH="$(dirname "$candidate"):$PATH"
      FFMPEG_STATUS="discovered in $(dirname "$candidate")"
      break
    fi
  done
fi

if [ -z "$FFMPEG_STATUS" ] && [ "$INSTALL_FFMPEG_FLAG" -eq 1 ]; then
  echo -e "      ${CYAN}[*]${NC} --install-ffmpeg flag detected. Installing portable FFmpeg..."
  "$PYTHON_BIN" scripts/install_ffmpeg.py
  if [ -f "$(pwd)/.tools/ffmpeg/bin/ffmpeg" ] || [ -f "$(pwd)/.tools/ffmpeg/bin/ffmpeg.exe" ]; then
    export PATH="$(pwd)/.tools/ffmpeg/bin:$PATH"
    FFMPEG_STATUS="installed into .tools/ffmpeg"
  fi
fi

if [ -n "$FFMPEG_STATUS" ]; then
  echo -e "      ${GREEN}[+]${NC} Media engine:    FFmpeg [${FFMPEG_STATUS}]"
else
  echo -e "      ${YELLOW}[-]${NC} Media engine:    Warning - ffmpeg not found [video analysis disabled]"
fi

echo ""
echo -e "  ${CYAN}[*]${NC} ${BOLD}Preparing environment...${NC}"

if [ ! -d .venv ] || [ ! -f .venv/bin/python ] || [ ! -f .venv/bin/activate ]; then
  if [ -d .venv ]; then
    echo -e "      ${YELLOW}[!] Detected corrupted virtualenv. Rebuilding .venv...${NC}"
    rm -rf .venv
  fi
  echo -e "      ${GREEN}[+]${NC} Creating virtual environment [.venv]..."
  "$PYTHON_BIN" -m venv .venv
else
  echo -e "      ${GREEN}[+]${NC} Virtualenv:      .venv [ready]"
fi

# shellcheck disable=SC1091
. .venv/bin/activate

if [ ! -f .venv/.credo-deps-v4 ] || [ requirements.txt -nt .venv/.credo-deps-v4 ]; then
  echo -e "      ${GREEN}[+]${NC} Installing/updating dependencies into .venv [one-time setup]..."
  echo -e "          Includes PyTorch + Transformers + IndicTrans2 NLP dependencies."
  python -m pip install --upgrade pip >/dev/null 2>&1 || true
  python -m pip install -r requirements.txt
  python -m pip install -e . >/dev/null 2>&1 || true
  date > .venv/.credo-deps-v4
  echo -e "      ${GREEN}[+]${NC} Python packages: installed and verified"
else
  echo -e "      ${GREEN}[+]${NC} Dependencies:    Python packages verified"
fi

if [ ! -f .env ] && [ -f .env.example ]; then
  cp .env.example .env
  echo -e "      ${GREEN}[+]${NC} Configuration:   Created .env from .env.example"
else
  echo -e "      ${GREEN}[+]${NC} Configuration:   .env loaded"
fi

if ! curl -m 2 -sf "${OLLAMA_URL}/api/version" >/dev/null 2>&1 && command -v ollama >/dev/null 2>&1; then
  echo -e "      ${GREEN}[+]${NC} Starting Ollama daemon before model detection..."
  ollama serve >/dev/null 2>&1 &
  for _ in $(seq 1 10); do
    if curl -m 2 -sf "${OLLAMA_URL}/api/version" >/dev/null 2>&1; then
      break
    fi
    sleep 1
  done
fi

# Run interactive First-Launch Setup Wizard or Model Bootstrap
if [ ! -f .venv/.credo-first-run-v1 ] || [ "$SETUP_FLAG" -eq 1 ]; then
  if [ "$AUTO_YES_FLAG" -eq 1 ]; then
    python scripts/setup_wizard.py --auto
  else
    python scripts/setup_wizard.py
  fi
else
  python scripts/bootstrap_models.py --auto
fi

FRONTEND_SYNC_NEEDED=0
if [ "$REPAIR_FRONTEND_FLAG" -eq 1 ]; then
  FRONTEND_SYNC_NEEDED=1
elif ! "$PYTHON_BIN" scripts/repair_frontend.py --check >/dev/null 2>&1; then
  FRONTEND_SYNC_NEEDED=1
fi

if [ "$FRONTEND_SYNC_NEEDED" -eq 1 ]; then
  echo -e "      ${GREEN}[+]${NC} Synchronizing frontend dependencies [auto-repair/install]..."
  if ! "$PYTHON_BIN" scripts/repair_frontend.py --repair; then
    echo -e "      ${RED}[!] ERROR:${NC} Frontend dependency setup failed." >&2
    echo -e "          Run: python3 scripts/repair_frontend.py --deep-repair" >&2
    exit 1
  fi
  echo -e "      ${GREEN}[+]${NC} Frontend:        node_modules verified and ready"
else
  echo -e "      ${GREEN}[+]${NC} Frontend:        node_modules verified [ready]"
fi
echo ""

echo -e "  ${CYAN}[*]${NC} ${BOLD}Launching Credo services...${NC}"

# 1. Report Ollama status
OLLAMA_READY=0
if curl -m 2 -sf "${OLLAMA_URL}/api/version" >/dev/null 2>&1; then
  OLLAMA_READY=1
fi

if [ "$OLLAMA_READY" -eq 1 ]; then
  echo -e "      ${GREEN}[+]${NC} Ollama daemon:   ${BOLD}${OLLAMA_URL}${NC}  ${GREEN}[online]${NC}"
else
  echo -e "      ${YELLOW}[-]${NC} Ollama daemon:   offline [offline rule engine active]"
fi

# 2. Launch Credo API Backend if not already online
BACKEND_OK=0
if curl -m 2 -sf "http://127.0.0.1:${BACKEND_PORT}/health" >/dev/null 2>&1; then
  BACKEND_OK=1
  echo -e "      ${GREEN}[+]${NC} Credo API:       ${BOLD}http://127.0.0.1:${BACKEND_PORT}${NC}  ${GREEN}[online]${NC}"
  echo -e "      ${GREEN}[+]${NC} API Docs:        ${BOLD}http://127.0.0.1:${BACKEND_PORT}/docs${NC}"
else
  echo -e "      ${GREEN}[+]${NC} Starting Credo API backend on http://127.0.0.1:${BACKEND_PORT} ..."
  python -m uvicorn credo.api.app:app --host 127.0.0.1 --port "${BACKEND_PORT}" &
  BACKEND_PID=$!

  cleanup() {
    echo ""
    echo -e "  ${CYAN}[*]${NC} Shutting down Credo backend (PID ${BACKEND_PID})..."
    kill "$BACKEND_PID" >/dev/null 2>&1 || true
  }
  trap cleanup EXIT INT TERM

  for _ in $(seq 1 30); do
    if curl -m 2 -sf "http://127.0.0.1:${BACKEND_PORT}/health" >/dev/null 2>&1; then
      BACKEND_OK=1
      break
    fi
    sleep 1
  done

  if [ "$BACKEND_OK" -eq 1 ]; then
    echo -e "      ${GREEN}[+]${NC} Credo API:       ${BOLD}http://127.0.0.1:${BACKEND_PORT}${NC}  ${GREEN}[online]${NC}"
    echo -e "      ${GREEN}[+]${NC} API Docs:        ${BOLD}http://127.0.0.1:${BACKEND_PORT}/docs${NC}"
  else
    echo -e "      ${RED}[!] ERROR:${NC} Backend failed to respond on http://127.0.0.1:${BACKEND_PORT}/health" >&2
  fi
fi

# 3. Launch or Reuse Credo Web UI (verifying that localhost:5173 is Credo)
if curl -m 2 -sf "http://localhost:5173/__credo/system/status" >/dev/null 2>&1; then
  echo -e "      ${GREEN}[+]${NC} Credo Web UI:    ${BOLD}http://localhost:5173${NC}  ${GREEN}[already active - reusing]${NC}"
  echo ""
  echo -e "  ${GRAY}────────────────────────────────────────────────────────────────────────${NC}"
  echo -e "  ${BOLD}Reusing active Vite server. Opening browser at http://localhost:5173 ...${NC}"
  echo -e "  ${GRAY}────────────────────────────────────────────────────────────────────────${NC}"
  echo ""
  if command -v xdg-open >/dev/null 2>&1; then
    xdg-open "http://localhost:5173" >/dev/null 2>&1 || true
  elif command -v open >/dev/null 2>&1; then
    open "http://localhost:5173" >/dev/null 2>&1 || true
  fi
else
  echo -e "      ${GREEN}[+]${NC} Credo Web UI:    ${BOLD}http://localhost:5173${NC}"
  echo ""
  echo -e "  ${GRAY}────────────────────────────────────────────────────────────────────────${NC}"
  echo -e "  ${BOLD}Opening browser at http://localhost:5173 ... [Press Ctrl+C to stop]${NC}"
  echo -e "  ${GRAY}────────────────────────────────────────────────────────────────────────${NC}"
  echo ""
  CREDO_API_PORT="${BACKEND_PORT}" "$PYTHON_BIN" scripts/repair_frontend.py --launch || true
fi
