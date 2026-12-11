@echo off
setlocal
cd /d "%~dp0"
set "PF_VENV=%~dp0.venv\Scripts\python.exe"
set "PF_VALIDATE=import sys,platform; assert sys.version_info[:2] == (3,12) and platform.machine().upper() == 'AMD64'"
if exist "%PF_VENV%" goto install
if not "%~1"=="" goto supplied
py -3.12 -I -c "%PF_VALIDATE%" >nul 2>nul
if not errorlevel 1 goto launcher
python -I -c "%PF_VALIDATE%" >nul 2>nul
if errorlevel 1 goto no_python
python -I -m venv ".venv"
if errorlevel 1 exit /b 1
goto install

:supplied
"%~1" -I -c "%PF_VALIDATE%"
if errorlevel 1 goto no_python
"%~1" -I -m venv ".venv"
if errorlevel 1 exit /b 1
goto install

:launcher
py -3.12 -I -m venv ".venv"
if errorlevel 1 exit /b 1

:install
"%PF_VENV%" -I -c "%PF_VALIDATE%"
if errorlevel 1 goto no_python
echo Installing PyTorch CPU and PowerForecast dependencies...
"%PF_VENV%" -E -s -B -u -X utf8 -m scripts.install_cpu_torch
if errorlevel 1 goto install_error
"%PF_VENV%" -m pip --isolated --disable-pip-version-check install --index-url https://pypi.org/simple -r requirements-release.txt -c licenses/python-packages.txt
if errorlevel 1 goto install_error
"%PF_VENV%" -m pip --disable-pip-version-check check
if errorlevel 1 goto install_error
"%PF_VENV%" -I -c "import torch, chronos, tirex2, lightgbm, pandas, pyarrow, scipy, yaml; assert torch.version.cuda is None"
if errorlevel 1 goto install_error
echo Installation complete. Run Start-Web.cmd.
exit /b 0

:no_python
echo Python 3.12 x64 is required. See README.md.
echo If .venv was created with another version, rename .venv before retrying.
exit /b 1

:install_error
echo Installation failed. See README.md and the error above.
exit /b 1
