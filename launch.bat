@echo off
REM One-command launcher for Credo: creates the virtualenv, installs anything
REM missing, then runs the backend and the frontend together.
setlocal
cd /d "%~dp0"

where python >nul 2>nul || (
  echo Python 3.12+ is required but was not found on PATH.
  exit /b 1
)
where npm >nul 2>nul || (
  echo Node.js 20+ is required but npm was not found on PATH.
  exit /b 1
)
where ffmpeg >nul 2>nul || echo Warning: ffmpeg was not found on PATH. Video analysis needs it.

if not exist ".venv" (
  echo ==^> Creating virtual environment [.venv]
  python -m venv .venv || exit /b 1
)
call ".venv\Scripts\activate.bat"

if not exist ".venv\.credo-installed" (
  echo ==^> Installing Python dependencies
  python -m pip install --upgrade pip || exit /b 1
  python -m pip install -r requirements.txt || exit /b 1
  python -m pip install -e . || exit /b 1
  echo installed> ".venv\.credo-installed"
)

if not exist ".env" (
  if exist ".env.example" copy ".env.example" ".env" >nul
)

if not exist "frontend\node_modules" (
  echo ==^> Installing frontend dependencies
  pushd frontend
  call npm install || (popd & exit /b 1)
  popd
)

echo ==^> Starting Credo backend on http://127.0.0.1:8000
start "Credo API" /min cmd /c "call .venv\Scripts\activate.bat && python -m uvicorn credo.api.app:app --host 127.0.0.1 --port 8000"

echo ==^> Starting Credo UI on http://localhost:5173
cd frontend
call npm run dev
