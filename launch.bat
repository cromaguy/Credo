@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion
cd /d "%~dp0"
title Credo Platform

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

set "INSTALL_FFMPEG_FLAG="
set "REPAIR_FRONTEND_FLAG="
set "SETUP_FLAG="
set "CHECK_FLAG="
set "AUTO_YES_FLAG="
for %%A in (%*) do (
  if /i "%%A"=="--install-ffmpeg" set "INSTALL_FFMPEG_FLAG=1"
  if /i "%%A"=="--repair-frontend" set "REPAIR_FRONTEND_FLAG=1"
  if /i "%%A"=="--setup" set "SETUP_FLAG=1"
  if /i "%%A"=="--check" set "CHECK_FLAG=1"
  if /i "%%A"=="--auto" set "AUTO_YES_FLAG=1"
  if /i "%%A"=="--yes" set "AUTO_YES_FLAG=1"
  if /i "%%A"=="-y" set "AUTO_YES_FLAG=1"
)

REM 1. Stray pip redirect file check (e.g. =2.15.0)
for /f "delims=" %%F in ('dir /b /a-d "%~dp0=*" 2^>nul') do (
  echo.
  echo       [!] Detected stray pip artifact: "%%F"
  if defined AUTO_YES_FLAG (
    del /f /q "%~dp0%%F" >nul 2>nul
    echo           [+] Automatically deleted "%%F".
  ) else (
    set "CLEAN_STRAY=Y"
    set /p "CLEAN_STRAY=          Delete stray file automatically now? [Y/n]: "
    if /i "!CLEAN_STRAY!"=="" set "CLEAN_STRAY=Y"
    if /i "!CLEAN_STRAY!"=="Y" (
      del /f /q "%~dp0%%F" >nul 2>nul
      echo           [+] Deleted "%%F".
    ) else (
      echo       [-] Please remove "%%F" manually before running Credo.
      exit /b 1
    )
  )
)

echo   [*] Checking prerequisites...

REM 2. Verify Python 3.12+ (guarding against Windows Store 0-byte stub)
set "PYTHON_EXE="

where python >nul 2>nul
if not errorlevel 1 (
  python -c "import sys; sys.exit(0 if sys.version_info[0] == 3 and sys.version_info[1] >= 12 else 1)" >nul 2>nul
  if not errorlevel 1 (
    set "PYTHON_EXE=python"
  )
)

if not defined PYTHON_EXE (
  where py >nul 2>nul
  if not errorlevel 1 (
    py -3.12 -c "import sys; sys.exit(0 if sys.version_info[0] == 3 and sys.version_info[1] >= 12 else 1)" >nul 2>nul
    if not errorlevel 1 (
      set "PYTHON_EXE=py -3.12"
    ) else (
      py -3 -c "import sys; sys.exit(0 if sys.version_info[0] == 3 and sys.version_info[1] >= 12 else 1)" >nul 2>nul
      if not errorlevel 1 set "PYTHON_EXE=py -3"
    )
  )
)

if not defined PYTHON_EXE (
  echo       [-] ERROR: Python 3.12+ was not found on PATH or via py launcher.
  echo           Please install Python 3.12 or newer from https://www.python.org/
  echo           Ensure "Add python.exe to PATH" is checked during installation.
  exit /b 1
)

for /f "delims=" %%v in ('!PYTHON_EXE! --version 2^>^&1') do set "PY_VER=%%v"
echo       [+] Python:          !PY_VER!

REM 3. Verify Node.js 20+ and npm
where node >nul 2>nul
if errorlevel 1 (
  echo       [-] ERROR: Node.js 20+ was not found on PATH.
  echo           Please install Node.js 20+ from https://nodejs.org/
  exit /b 1
)

node -e "const v = parseInt(process.versions.node.split('.')[0], 10); process.exit(v >= 20 ? 0 : 1)" >nul 2>nul
if errorlevel 1 (
  for /f "delims=" %%v in ('node --version 2^>^&1') do set "NODE_VER=%%v"
  echo       [-] ERROR: Node.js version !NODE_VER! is unsupported. Credo requires Node.js 20+.
  exit /b 1
)

where npm >nul 2>nul
if errorlevel 1 (
  echo       [-] ERROR: npm was not found on PATH.
  exit /b 1
)
for /f "delims=" %%v in ('npm --version 2^>^&1') do set "NPM_VER=%%v"
echo       [+] Node.js / npm:   v!NPM_VER!

REM 4. Discover FFmpeg and inject into PATH
set "FFMPEG_STATUS="
if exist "%~dp0.tools\ffmpeg\bin\ffmpeg.exe" (
  set "PATH=%~dp0.tools\ffmpeg\bin;!PATH!"
  set "FFMPEG_STATUS=portable in .tools\ffmpeg"
)

if not defined FFMPEG_STATUS (
  where ffmpeg >nul 2>nul && set "FFMPEG_STATUS=available on PATH"
)

if not defined FFMPEG_STATUS (
  for %%P in (
    "C:\Program Files\Jellyfin\Server\ffmpeg.exe"
    "C:\Program Files\Softdeluxe\Free Download Manager\ffmpeg.exe"
    "C:\Program Files\ffmpeg\bin\ffmpeg.exe"
    "C:\ffmpeg\bin\ffmpeg.exe"
    "C:\ProgramData\chocolatey\bin\ffmpeg.exe"
    "%USERPROFILE%\scoop\shims\ffmpeg.exe"
    "%LOCALAPPDATA%\Credo\tools\ffmpeg\bin\ffmpeg.exe"
  ) do (
    if not defined FFMPEG_STATUS if exist %%P (
      set "PATH=%%~dpP;!PATH!"
      set "FFMPEG_STATUS=discovered in %%~dpP"
    )
  )
)

if not defined FFMPEG_STATUS (
  if defined INSTALL_FFMPEG_FLAG (
    echo       [*] --install-ffmpeg flag detected. Installing portable FFmpeg...
    !PYTHON_EXE! "%~dp0scripts\install_ffmpeg.py"
    if exist "%~dp0.tools\ffmpeg\bin\ffmpeg.exe" (
      set "PATH=%~dp0.tools\ffmpeg\bin;!PATH!"
      set "FFMPEG_STATUS=installed into .tools\ffmpeg"
    )
  )
)

if defined FFMPEG_STATUS (
  echo       [+] Media engine:    FFmpeg [!FFMPEG_STATUS!]
) else (
  echo       [-] Media engine:    Warning - ffmpeg not found [video analysis disabled]
)

REM 5. Virtual Environment Integrity
echo.
echo   [*] Preparing environment...

set "REBUILD_VENV="
if exist ".venv" (
  if not exist ".venv\Scripts\python.exe" set "REBUILD_VENV=1"
  if not exist ".venv\Scripts\activate.bat" set "REBUILD_VENV=1"
)

if defined REBUILD_VENV (
  echo       [!] Detected corrupted virtual environment [.venv].
  echo           Rebuilding virtual environment cleanly...
  rmdir /s /q ".venv" >nul 2>nul
)

if not exist ".venv" (
  echo       [+] Creating virtual environment [.venv]...
  !PYTHON_EXE! -m venv .venv || (
    echo       [-] ERROR: Failed to create virtual environment.
    exit /b 1
  )
) else (
  echo       [+] Virtualenv:      .venv [ready]
)

call ".venv\Scripts\activate.bat"

REM 6. Dependency Sync (with timestamp detection)
set "DEPS_SYNC_NEEDED="
if not exist ".venv\.credo-deps-v4" (
  set "DEPS_SYNC_NEEDED=1"
) else (
  python -c "import os, sys; m=os.path.getmtime; sys.exit(0 if max(0.0, m('requirements.txt') - m('.venv/.credo-deps-v4')) == 0.0 else 1)" >nul 2>nul
  if errorlevel 1 set "DEPS_SYNC_NEEDED=1"
)

if defined DEPS_SYNC_NEEDED (
  echo       [+] Installing/updating dependencies into .venv [one-time setup]...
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

if not exist ".env" (
  if exist ".env.example" (
    copy ".env.example" ".env" >nul
    echo       [+] Configuration:   Created .env from .env.example
  )
) else (
  echo       [+] Configuration:   .env loaded
)

REM 7. Start Ollama before hardware/model detection.
REM The wizard and bootstrap probe the daemon to decide whether to provision a
REM local model, so starting it afterwards made detection always report offline.
set "OLLAMA_URL=!CREDO_OLLAMA_URL!"
if not defined OLLAMA_URL set "OLLAMA_URL=http://127.0.0.1:11434"

set "OLLAMA_READY="
curl.exe -m 2 -sf "!OLLAMA_URL!/api/version" >nul 2>nul && set "OLLAMA_READY=online"

if not defined OLLAMA_READY (
  set "OLLAMA_EXE="
  if defined OLLAMA_BIN if exist "%OLLAMA_BIN%" set "OLLAMA_EXE=%OLLAMA_BIN%"
  if not defined OLLAMA_EXE if exist "%LOCALAPPDATA%\Programs\Ollama\ollama.exe" set "OLLAMA_EXE=%LOCALAPPDATA%\Programs\Ollama\ollama.exe"
  if not defined OLLAMA_EXE if exist "C:\Program Files\Ollama\ollama.exe" set "OLLAMA_EXE=C:\Program Files\Ollama\ollama.exe"
  if not defined OLLAMA_EXE (
    where ollama >nul 2>nul && set "OLLAMA_EXE=ollama"
  )
  if not defined CHECK_FLAG if defined OLLAMA_EXE (
    echo       [+] Starting Ollama daemon before model detection...
    start "Ollama" /min "!OLLAMA_EXE!" serve
    for /l %%i in (1,1,10) do (
      if not defined OLLAMA_READY (
        curl.exe -m 2 -sf "!OLLAMA_URL!/api/version" >nul 2>nul && (
          set "OLLAMA_READY=online"
        ) || (
          ping -n 2 127.0.0.1 >nul
        )
      )
    )
  )
)

REM 8. First-Launch Setup Wizard or Model Bootstrap
set "RUN_WIZARD="
if not exist ".venv\.credo-first-run-v1" set "RUN_WIZARD=1"
if defined SETUP_FLAG set "RUN_WIZARD=1"

if defined CHECK_FLAG (
  python "%~dp0scripts\setup_wizard.py" --check
  exit /b 0
)

if defined RUN_WIZARD (
  if defined AUTO_YES_FLAG (
    python "%~dp0scripts\setup_wizard.py" --auto
  ) else (
    python "%~dp0scripts\setup_wizard.py"
  )
) else (
  python "%~dp0scripts\bootstrap_models.py" --auto
)

REM 9. Frontend Dependency Synchronization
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

REM 10. Report Ollama status (the daemon was started before model detection)
set "OLLAMA_READY="
curl.exe -m 2 -sf "!OLLAMA_URL!/api/version" >nul 2>nul && set "OLLAMA_READY=online"

if defined OLLAMA_READY (
  echo       [+] Ollama daemon:   !OLLAMA_URL!  [online]
) else (
  echo       [-] Ollama daemon:   offline [offline rule engine active]
)

REM 11. Ensure Credo API Backend is running
set "BACKEND_PORT=!CREDO_PORT!"
if not defined BACKEND_PORT set "BACKEND_PORT=8000"

set "BACKEND_READY="
curl.exe -m 2 -sf "http://127.0.0.1:!BACKEND_PORT!/health" >nul 2>nul && set "BACKEND_READY=online"

if not defined BACKEND_READY (
  echo       [+] Starting Credo API backend on http://127.0.0.1:!BACKEND_PORT! ...
  start "Credo API" /min cmd /c "call .venv\Scripts\activate.bat && set \"PYTHONUTF8=1\" && set \"PYTHONIOENCODING=utf-8\" && python -m uvicorn credo.api.app:app --host 127.0.0.1 --port !BACKEND_PORT! --reload"
  for /l %%i in (1,1,30) do (
    if not defined BACKEND_READY (
      curl.exe -m 2 -sf "http://127.0.0.1:!BACKEND_PORT!/health" >nul 2>nul && (
        set "BACKEND_READY=online"
      ) || (
        ping -n 2 127.0.0.1 >nul
      )
    )
  )
)

if defined BACKEND_READY (
  echo       [+] Credo API:       http://127.0.0.1:!BACKEND_PORT!  [online]
  echo       [+] API Docs:        http://127.0.0.1:!BACKEND_PORT!/docs
) else (
  echo       [-] ERROR: Backend failed to respond on http://127.0.0.1:!BACKEND_PORT!/health.
  echo           Check the minimized "Credo API" window for error details.
)

REM 12. Launch or Reuse Credo Web UI (with Credo supervisor verification)
set "VITE_ACTIVE="
curl.exe -m 2 -sf "http://localhost:5173/__credo/system/status" >nul 2>nul && set "VITE_ACTIVE=1"

if defined VITE_ACTIVE (
  echo       [+] Credo Web UI:    http://localhost:5173  [already active - reusing]
  echo.
  echo   ------------------------------------------------------------------------
  echo   Reusing active Vite server. Opening browser at http://localhost:5173 ...
  echo   ------------------------------------------------------------------------
  echo.
  start http://localhost:5173
) else (
  echo       [+] Credo Web UI:    http://localhost:5173
  echo.
  echo   ------------------------------------------------------------------------
  echo   Opening browser at http://localhost:5173 ... [Press Ctrl+C to stop]
  echo   ------------------------------------------------------------------------
  echo.
  python "%~dp0scripts\repair_frontend.py" --launch
  if errorlevel 1 (
    echo.
    echo   [-] Vite exited with failure. Window kept open for inspection.
    echo       Press any key to exit...
    pause >nul
  )
)
