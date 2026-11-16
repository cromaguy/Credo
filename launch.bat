@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion
cd /d "%~dp0"
title Credo Platform

REM An unquoted version spec such as pip install pkg>=2.15.0 is a redirection:
REM it creates a file named "=2.15.0" and installs the wrong version. Refuse to
REM start while such artifacts are still in the project root.
for /f "delims=" %%F in ('dir /b /a-d "%~dp0=*" 2^>nul') do (
  echo.
  echo       [-] ERROR: Stray file "%%F" in the project root.
  echo           It comes from an unquoted pip version spec, e.g.
  echo           pip install "pkg^>=2.15.0" ^(quotes required^).
  echo           Delete it and re-run.
  exit /b 1
)

echo.
echo    ██████╗██████╗ ███████╗██████╗  ██████╗
echo   ██╔════╝██╔══██╗██╔════╝██╔══██╗██╔═══██╗
echo   ██║     ██████╔╝█████╗  ██║  ██║██║   ██║
echo   ██║     ██╔══██╗██╔══╝  ██║  ██║██║   ██║
echo   ╚██████╗██║  ██║███████╗██████╔╝╚██████╔╝
echo    ╚═════╝╚═╝  ╚═╝╚══════╝╚═════╝  ╚═════╝
echo.
echo   Credo Platform v0.4.6 Alpha
echo.

echo   [*] Checking prerequisites...

where python >nul 2>nul
if %errorlevel% neq 0 (
  echo       [-] ERROR: Python 3.12+ was not found on PATH.
  echo           Please install Python 3.12+ and add it to your PATH.
  exit /b 1
)
for /f "delims=" %%v in ('python --version 2^>^&1') do set "PY_VER=%%v"
echo       [+] Python:          !PY_VER!

where npm >nul 2>nul
if %errorlevel% neq 0 (
  echo       [-] ERROR: Node.js 20+ was not found on PATH.
  echo           Please install Node.js 20+ from https://nodejs.org/
  exit /b 1
)
for /f "delims=" %%v in ('npm --version 2^>^&1') do set "NPM_VER=%%v"
echo       [+] Node.js / npm:   v!NPM_VER!

set "INSTALL_FFMPEG_FLAG="
set "REPAIR_FRONTEND_FLAG="
for %%A in (%*) do (
  if /i "%%A"=="--install-ffmpeg" set "INSTALL_FFMPEG_FLAG=1"
  if /i "%%A"=="--repair-frontend" set "REPAIR_FRONTEND_FLAG=1"
)

set "FFMPEG_STATUS="
if exist "%~dp0.tools\ffmpeg\bin\ffmpeg.exe" (
  set "PATH=%~dp0.tools\ffmpeg\bin;%PATH%"
  set "FFMPEG_STATUS=portable in .tools\ffmpeg"
)

if not defined FFMPEG_STATUS (
  where ffmpeg >nul 2>nul && set "FFMPEG_STATUS=available on PATH"
)
if not defined FFMPEG_STATUS (
  for %%P in (
    "C:\Program Files\Jellyfin\Server\ffmpeg.exe"
    "C:\Program Files\ffmpeg\bin\ffmpeg.exe"
    "C:\ffmpeg\bin\ffmpeg.exe"
    "C:\ProgramData\chocolatey\bin\ffmpeg.exe"
    "%USERPROFILE%\scoop\shims\ffmpeg.exe"
  ) do (
    if not defined FFMPEG_STATUS if exist %%P (
      set "PATH=%%~dpP;%PATH%"
      set "FFMPEG_STATUS=discovered in %%~dpP"
    )
  )
)

if not defined FFMPEG_STATUS (
  if defined INSTALL_FFMPEG_FLAG (
    echo       [*] --install-ffmpeg flag detected. Installing portable FFmpeg...
    python "%~dp0scripts\install_ffmpeg.py"
    if exist "%~dp0.tools\ffmpeg\bin\ffmpeg.exe" (
      set "PATH=%~dp0.tools\ffmpeg\bin;%PATH%"
      set "FFMPEG_STATUS=installed into .tools\ffmpeg"
    )
  ) else (
    echo       [-] Media engine:    Warning - ffmpeg not found [video analysis disabled]
    echo           Portable FFmpeg can be installed automatically into .tools\ffmpeg.
    set "AUTO_FFMPEG="
    set /p "AUTO_FFMPEG=          Download and install portable FFmpeg now? [Y/n]: "
    if /i "!AUTO_FFMPEG!"=="" set "AUTO_FFMPEG=Y"
    if /i "!AUTO_FFMPEG!"=="Y" (
      python "%~dp0scripts\install_ffmpeg.py"
      if exist "%~dp0.tools\ffmpeg\bin\ffmpeg.exe" (
        set "PATH=%~dp0.tools\ffmpeg\bin;%PATH%"
        set "FFMPEG_STATUS=installed into .tools\ffmpeg"
      )
    )
  )
)

if defined FFMPEG_STATUS (
  echo       [+] Media engine:    FFmpeg [!FFMPEG_STATUS!]
) else (
  echo       [-] Media engine:    Warning - ffmpeg not found [video analysis disabled]
)

set "OLLAMA_EXE="
if defined OLLAMA_BIN if exist "%OLLAMA_BIN%" set "OLLAMA_EXE=%OLLAMA_BIN%"
if not defined OLLAMA_EXE if exist "%LOCALAPPDATA%\Programs\Ollama\ollama.exe" set "OLLAMA_EXE=%LOCALAPPDATA%\Programs\Ollama\ollama.exe"
if not defined OLLAMA_EXE if exist "C:\Program Files\Ollama\ollama.exe" set "OLLAMA_EXE=C:\Program Files\Ollama\ollama.exe"
if not defined OLLAMA_EXE (
  where ollama >nul 2>nul && set "OLLAMA_EXE=ollama"
)

set "OLLAMA_PRECHECK="
curl.exe -m 2 -sf "http://127.0.0.1:11434/api/version" >nul 2>nul && set "OLLAMA_PRECHECK=running"
if not defined OLLAMA_PRECHECK if defined OLLAMA_EXE set "OLLAMA_PRECHECK=installed"

if defined OLLAMA_PRECHECK (
  echo       [+] Local LLM:       Ollama [!OLLAMA_PRECHECK!]
) else (
  echo       [-] Local LLM:       Ollama not detected [offline rule engine fallback]
)
echo.

echo   [*] Preparing environment...

if not exist ".venv" (
  echo       [+] Creating virtual environment [.venv]...
  python -m venv .venv || (
    echo       [-] ERROR: Failed to create virtual environment.
    exit /b 1
  )
) else (
  echo       [+] Virtualenv:      .venv [ready]
)
call ".venv\Scripts\activate.bat"

if not exist ".venv\.credo-deps-v4" (
  echo       [+] Installing dependencies into .venv [one-time setup]...
  echo           Includes PyTorch + Transformers + IndicTrans2 NLP dependencies.
  python -m pip install --upgrade pip >nul 2>nul || exit /b 1
  python -m pip install -r requirements.txt || (
    echo       [-] ERROR: Python dependency installation failed.
    exit /b 1
  )
  python -m pip install -e . >nul 2>nul || exit /b 1
  echo installed> ".venv\.credo-deps-v4"
  echo       [+] Python packages: installed and verified
) else (
  echo       [+] Dependencies:    Python packages verified
)

".venv\Scripts\python.exe" -c "import importlib.util as u, sys; sys.exit(0 if u.find_spec('torch') and u.find_spec('transformers') else 1)" >nul 2>nul
if errorlevel 1 (
  echo       [-] Vision model:    heuristics only [torch/transformers missing]
) else (
  echo       [+] Vision model:    AI-frame classifier ready [torch + transformers]
)

".venv\Scripts\python.exe" -c "import importlib.util as u, sys; sys.exit(0 if u.find_spec('sentencepiece') else 1)" >nul 2>nul
if errorlevel 1 (
  echo       [-] Translation:     cloud fallback [sentencepiece missing]
) else (
  echo       [+] Translation:     IndicTrans2 INT8 local engine ready
)

if not exist ".env" (
  if exist ".env.example" (
    copy ".env.example" ".env" >nul
    echo       [+] Configuration:   Created .env from .env.example
  )
) else (
  echo       [+] Configuration:   .env loaded
)

python "%~dp0scripts\bootstrap_models.py" --auto

set "FRONTEND_SYNC_NEEDED="
if defined REPAIR_FRONTEND_FLAG (
  set "FRONTEND_SYNC_NEEDED=1"
) else (
  python "%~dp0scripts\repair_frontend.py" --check >nul 2>nul
  if errorlevel 1 set "FRONTEND_SYNC_NEEDED=1"
)

if defined FRONTEND_SYNC_NEEDED (
  echo       [+] Synchronizing frontend dependencies [auto-repair/install]...
  python "%~dp0scripts\repair_frontend.py" --repair
  if errorlevel 1 (
    echo       [-] ERROR: Frontend dependency setup failed.
    echo           Run: python scripts\repair_frontend.py --deep-repair
    pause
    exit /b 1
  )
  echo       [+] Frontend:        node_modules verified and ready
) else (
  echo       [+] Frontend:        node_modules verified [ready]
)
echo.

echo   [*] Launching Credo services...

REM 1. Ensure Ollama is running if installed/configured
set "OLLAMA_READY="
curl.exe -m 2 -sf "http://127.0.0.1:11434/api/version" >nul 2>nul && set "OLLAMA_READY=online"

if not defined OLLAMA_READY (
  if defined OLLAMA_EXE (
    echo       [+] Starting Ollama daemon in background...
    start "Ollama" /min "!OLLAMA_EXE!" serve
    for /l %%i in (1,1,10) do (
      if not defined OLLAMA_READY (
        curl.exe -m 2 -sf "http://127.0.0.1:11434/api/version" >nul 2>nul && (
          set "OLLAMA_READY=online"
        ) || (
          ping -n 2 127.0.0.1 >nul
        )
      )
    )
  )
)

if defined OLLAMA_READY (
  echo       [+] Ollama daemon:   http://127.0.0.1:11434  [online]
) else (
  if defined OLLAMA_EXE (
    echo       [-] Ollama daemon:   started in background [waiting for response]
  ) else (
    echo       [-] Ollama daemon:   not configured [offline rule engine active]
  )
)

REM 2. Ensure Credo API Backend is running
set "BACKEND_READY="
curl.exe -m 2 -sf "http://127.0.0.1:8000/health" >nul 2>nul && set "BACKEND_READY=online"

if not defined BACKEND_READY (
  echo       [+] Starting Credo API backend on http://127.0.0.1:8000 ...
  start "Credo API" /min cmd /c "call .venv\Scripts\activate.bat && set \"PYTHONUTF8=1\" && set \"PYTHONIOENCODING=utf-8\" && python -m uvicorn credo.api.app:app --host 127.0.0.1 --port 8000 --reload"
  for /l %%i in (1,1,30) do (
    if not defined BACKEND_READY (
      curl.exe -m 2 -sf "http://127.0.0.1:8000/health" >nul 2>nul && (
        set "BACKEND_READY=online"
      ) || (
        ping -n 2 127.0.0.1 >nul
      )
    )
  )
)

if defined BACKEND_READY (
  echo       [+] Credo API:       http://127.0.0.1:8000  [online]
  echo       [+] API Docs:        http://127.0.0.1:8000/docs
) else (
  echo       [-] ERROR: Backend failed to respond on http://127.0.0.1:8000/health.
  echo           Check the minimized "Credo API" window for error details.
)

REM 3. Launch or Reuse Credo Web UI
set "VITE_ACTIVE="
curl.exe -m 2 -sf "http://localhost:5173" >nul 2>nul && set "VITE_ACTIVE=1"

if defined VITE_ACTIVE (
  echo       [+] Credo Web UI:    http://localhost:5173  [already active - reusing]
  echo.
  echo   ────────────────────────────────────────────────────────────────────────
  echo   Reusing active Vite server. Opening browser at http://localhost:5173 ...
  echo   ────────────────────────────────────────────────────────────────────────
  echo.
  start http://localhost:5173
) else (
  echo       [+] Credo Web UI:    http://localhost:5173
  echo.
  echo   ────────────────────────────────────────────────────────────────────────
  echo   Opening browser at http://localhost:5173 ... [Press Ctrl+C to stop]
  echo   ────────────────────────────────────────────────────────────────────────
  echo.
  python "%~dp0scripts\repair_frontend.py" --launch
  if errorlevel 1 (
    echo.
    echo   [-] Vite exited with failure. Window kept open for inspection.
    echo       Press any key to exit...
    pause >nul
  )
)
