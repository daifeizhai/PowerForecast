@echo off
setlocal
cd /d "%~dp0"
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
set "HF_HUB_DISABLE_TELEMETRY=1"
set "OMP_NUM_THREADS=4"
set "OPENBLAS_NUM_THREADS=2"
if not exist "%~dp0.venv\Scripts\python.exe" (
  echo Run Setup-Environment.cmd first. See README.md.
  exit /b 1
)
"%~dp0.venv\Scripts\python.exe" -E -s -B -u -X utf8 -m scripts.serve_web %*
if errorlevel 1 if "%~1"=="" pause
exit /b %errorlevel%
