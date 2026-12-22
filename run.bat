@echo off
setlocal EnableExtensions DisableDelayedExpansion
title LiteLens
pushd "%~dp0" || goto exit_error

if not exist "app.py" goto missing
if not exist "requirements.txt" goto missing
set "PYTHON_EXE=.venv\Scripts\python.exe"
if exist "%PYTHON_EXE%" goto install

echo Creating the LiteLens Python environment...
py -3 -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>&1
if not errorlevel 1 (
    py -3 -m venv .venv
) else (
    python -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>&1
    if errorlevel 1 goto no_python
    python -m venv .venv
)
if errorlevel 1 goto failed

:install
echo Checking LiteLens dependencies...
"%PYTHON_EXE%" -m pip install --disable-pip-version-check -q -r requirements.txt
if errorlevel 1 goto failed

echo Starting LiteLens. Keep this window open while using the app.
"%PYTHON_EXE%" app.py --open-browser --port 0
if errorlevel 1 goto failed
popd
exit /b 0

:missing
echo Extract the full project and keep run.bat beside app.py and requirements.txt.
goto failed

:no_python
echo Install Python 3.10 or newer from https://www.python.org/downloads/windows/
echo Enable "Add Python to PATH" during installation, then run this file again.

:failed
popd
:exit_error
echo LiteLens could not start. Check the message above.
pause
exit /b 1
