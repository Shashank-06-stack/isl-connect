@echo off
REM ISL Connect - one-click start (Windows).
REM Builds the frontend on first run, then serves everything from http://127.0.0.1:8000
cd /d "%~dp0"
if not exist "frontend\dist\index.html" (
  echo Building frontend...
  pushd frontend
  if not exist node_modules call npm install
  call npm run build
  popd
)
start "" http://127.0.0.1:8000
cd backend
python run.py
