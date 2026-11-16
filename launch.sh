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
# An unquoted version spec such as `pip install pkg>=2.15.0` is a shell
# redirection: it creates a file named "=2.15.0" and installs the wrong version.
# Refuse to start while such artifacts are still in the project root.
for stray in "$PWD"/=*; do
  [ -e "$stray" ] || continue
  echo -e "  ${RED}[!] ERROR:${NC} Stray file '$(basename "$stray")' in the project root." >&2
  echo -e "      It comes from an unquoted pip version spec, e.g." >&2
  echo -e "      ${BOLD}pip install 'pkg>=2.15.0'${NC} (quotes required). Delete it and re-run." >&2
  exit 1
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
PY_VER="$("$PYTHON_BIN" --version 2>&1 || true)"
echo -e "      ${GREEN}[+]${NC} Python:          ${BOLD}${PY_VER}${NC}"

if ! command -v npm >/dev/null 2>&1; then
  echo -e "      ${RED}[!] ERROR:${NC} Node.js 20+ was not found on PATH." >&2
  exit 1
fi
NPM_VER="$(npm --version 2>&1 || true)"
echo -e "      ${GREEN}[+]${NC} Node.js / npm:   ${BOLD}v${NPM_VER}${NC}"

INSTALL_FFMPEG_FLAG=0
REPAIR_FRONTEND_FLAG=0
for arg in "$@"; do
  if [ "$arg" = "--install-ffmpeg" ]; then
    INSTALL_FFMPEG_FLAG=1
  elif [ "$arg" = "--repair-frontend" ]; then
    REPAIR_FRONTEND_FLAG=1
  fi
done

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

if [ -z "$FFMPEG_STATUS" ]; then
  if [ "$INSTALL_FFMPEG_FLAG" -eq 1 ]; then
    echo -e "      ${CYAN}[*]${NC} --install-ffmpeg flag detected. Installing portable FFmpeg..."
    "$PYTHON_BIN" scripts/install_ffmpeg.py
    if [ -f "$(pwd)/.tools/ffmpeg/bin/ffmpeg" ] || [ -f "$(pwd)/.tools/ffmpeg/bin/ffmpeg.exe" ]; then
      export PATH="$(pwd)/.tools/ffmpeg/bin:$PATH"
      FFMPEG_STATUS="installed into .tools/ffmpeg"
    fi
  elif [ -t 0 ]; then
    echo -e "      ${YELLOW}[-]${NC} Media engine:    Warning - ffmpeg not found [video analysis disabled]"
    echo -e "          Portable FFmpeg can be installed automatically into .tools/ffmpeg."
    read -r -p "          Download and install portable FFmpeg now? [Y/n]: " reply
    reply="${reply:-Y}"
    if [ "$reply" = "y" ] || [ "$reply" = "Y" ]; then
      "$PYTHON_BIN" scripts/install_ffmpeg.py
      if [ -f "$(pwd)/.tools/ffmpeg/bin/ffmpeg" ] || [ -f "$(pwd)/.tools/ffmpeg/bin/ffmpeg.exe" ]; then
        export PATH="$(pwd)/.tools/ffmpeg/bin:$PATH"
        FFMPEG_STATUS="installed into .tools/ffmpeg"
      fi
    fi
  fi
fi

if [ -n "$FFMPEG_STATUS" ]; then
  echo -e "      ${GREEN}[+]${NC} Media engine:    FFmpeg [${FFMPEG_STATUS}]"
else
  echo -e "      ${YELLOW}[-]${NC} Media engine:    Warning - ffmpeg not found [video analysis disabled]"
fi

# Detect Ollama presence
OLLAMA_BIN_PATH=""
if [ -n "${OLLAMA_BIN:-}" ] && [ -x "$OLLAMA_BIN" ]; then
  OLLAMA_BIN_PATH="$OLLAMA_BIN"
elif command -v ollama >/dev/null 2>&1; then
  OLLAMA_BIN_PATH="$(command -v ollama)"
else
  for cand in \
    "$HOME/AppData/Local/Programs/Ollama/ollama.exe" \
    "/c/Program Files/Ollama/ollama.exe" \
    "/Applications/Ollama.app/Contents/Resources/ollama" \
    "/usr/local/bin/ollama" \
    "/usr/bin/ollama" \
    "/opt/homebrew/bin/ollama"; do
    if [ -x "$cand" ] || [ -f "$cand" ]; then
      OLLAMA_BIN_PATH="$cand"
      break
    fi
  done
fi

OLLAMA_PRECHECK=""
if curl -m 2 -sf "${OLLAMA_URL}/api/version" >/dev/null 2>&1; then
  OLLAMA_PRECHECK="running"
elif [ -n "$OLLAMA_BIN_PATH" ]; then
  OLLAMA_PRECHECK="installed"
fi

if [ -n "$OLLAMA_PRECHECK" ]; then
  echo -e "      ${GREEN}[+]${NC} Local LLM:       Ollama [${OLLAMA_PRECHECK}]"
else
  echo -e "      ${YELLOW}[-]${NC} Local LLM:       Ollama not detected [offline rule engine fallback]"
fi
echo ""

echo -e "  ${CYAN}[*]${NC} ${BOLD}Preparing environment...${NC}"

if [ ! -d .venv ]; then
  echo -e "      ${GREEN}[+]${NC} Creating virtual environment [.venv]..."
  "$PYTHON_BIN" -m venv .venv
else
  echo -e "      ${GREEN}[+]${NC} Virtualenv:      .venv [ready]"
fi

# shellcheck disable=SC1091
. .venv/bin/activate

if [ ! -f .venv/.credo-deps-v4 ] || [ requirements.txt -nt .venv/.credo-deps-v4 ]; then
  echo -e "      ${GREEN}[+]${NC} Installing dependencies into .venv [one-time setup]..."
  echo -e "          Includes PyTorch + Transformers + IndicTrans2 NLP dependencies."
  python -m pip install --upgrade pip >/dev/null 2>&1 || true
  python -m pip install -r requirements.txt
  python -m pip install -e . >/dev/null 2>&1 || true
  date > .venv/.credo-deps-v4
  echo -e "      ${GREEN}[+]${NC} Python packages: installed and verified"
else
  echo -e "      ${GREEN}[+]${NC} Dependencies:    Python packages verified"
fi

VISION_STATUS="$(python -c 'import importlib.util as u; print("installed" if u.find_spec("torch") and u.find_spec("transformers") else "missing")' 2>/dev/null || echo missing)"
if [ "$VISION_STATUS" = "installed" ]; then
  echo -e "      ${GREEN}[+]${NC} Vision model:    AI-frame classifier ready [torch + transformers]"
else
  echo -e "      ${YELLOW}[-]${NC} Vision model:    heuristics only [torch/transformers missing]"
fi

TRANS_STATUS="$(python -c 'import importlib.util as u; print("installed" if u.find_spec("sentencepiece") else "missing")' 2>/dev/null || echo missing)"
if [ "$TRANS_STATUS" = "installed" ]; then
  echo -e "      ${GREEN}[+]${NC} Translation:     IndicTrans2 INT8 local engine ready"
else
  echo -e "      ${YELLOW}[-]${NC} Translation:     cloud fallback [sentencepiece missing]"
fi

if [ ! -f .env ] && [ -f .env.example ]; then
  cp .env.example .env
  echo -e "      ${GREEN}[+]${NC} Configuration:   Created .env from .env.example"
else
  echo -e "      ${GREEN}[+]${NC} Configuration:   .env loaded"
fi

python scripts/bootstrap_models.py --auto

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

# 1. Launch Ollama if installed and not already answering
OLLAMA_READY=0
if curl -m 2 -sf "${OLLAMA_URL}/api/version" >/dev/null 2>&1; then
  OLLAMA_READY=1
elif [ -n "$OLLAMA_BIN_PATH" ]; then
  echo -e "      ${GREEN}[+]${NC} Starting Ollama daemon in background..."
  "$OLLAMA_BIN_PATH" serve >/dev/null 2>&1 &
  for _ in $(seq 1 10); do
    if curl -m 2 -sf "${OLLAMA_URL}/api/version" >/dev/null 2>&1; then
      OLLAMA_READY=1
      break
    fi
    sleep 1
  done
fi

if [ "$OLLAMA_READY" -eq 1 ]; then
  echo -e "      ${GREEN}[+]${NC} Ollama daemon:   ${BOLD}${OLLAMA_URL}${NC}  ${GREEN}[online]${NC}"
else
  if [ -n "$OLLAMA_BIN_PATH" ]; then
    echo -e "      ${YELLOW}[-]${NC} Ollama daemon:   started in background [waiting for response]"
  else
    echo -e "      ${YELLOW}[-]${NC} Ollama daemon:   not configured [offline rule engine active]"
  fi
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

# 3. Launch or Reuse Credo Web UI
if curl -m 2 -sf "http://localhost:5173" >/dev/null 2>&1; then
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
