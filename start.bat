@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

set "PORT=8000"
if not "%~1"=="" set "PORT=%~1"

set "HF_HOME=%CD%\.hfcache"
set "HF_MODULES_CACHE=%CD%\.hfcache\modules"
set "HF_HUB_DISABLE_SYMLINKS_WARNING=1"
set "PYTHONIOENCODING=utf-8"
set "PY=%~dp0.venv\Scripts\python.exe"

title audio-sense  :%PORT%

echo.
echo  ============================================================
echo    audio-sense  -  Environment Sound Event Monitor
echo  ============================================================
echo.

if not exist "%PY%" (
    echo  [ERROR] venv not found: %PY%
    echo.
    echo  Setup steps:
    echo      uv venv --python 3.11 .venv
    echo      uv pip install --python .venv\Scripts\python.exe -r requirements.txt
    echo.
    pause
    exit /b 1
)

echo  [1/3] Starting server on port %PORT% ...
echo        First start loads the model, about 40-60 seconds.
echo.

start "" /b "%PY%" "src\server.py" --port %PORT%

echo  [2/3] Waiting for server ...
set /a TICKS=0

:waitloop
set /a TICKS+=1
if %TICKS% gtr 100 goto timeout
timeout /t 1 /nobreak >nul

"%PY%" -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:%PORT%/api/status',timeout=2)" >nul 2>&1
if errorlevel 1 (
    <nul set /p "=."
    goto waitloop
)

echo.
echo.
echo  [3/3] Ready. Opening browser ...
echo.
echo  ============================================================
echo    URL: http://127.0.0.1:%PORT%
echo.
echo    How to use:
echo      1. Click  [Replay file]  on the toolbar
echo      2. Pick a file from the dropdown
echo      3. Keep  [Loop]  checked
echo      4. Events appear on the right in a few seconds
echo.
echo    URL open: http://127.0.0.1:%PORT%
echo    Stop:    run stop.bat
echo  ============================================================
echo.

start "" "http://127.0.0.1:%PORT%"

echo  ---- server is running; close this window to keep it alive ----
echo.
goto :hold

:hold
timeout /t 600 /nobreak >nul
goto :hold

:timeout
echo.
echo.
echo  [TIMEOUT] server not ready in 100 seconds.
echo.
echo  Check:
echo    - port occupied?  try:  start.bat 8010
echo    - model files ok?  %PY% _tools\fetch_models.py --check
echo    - deps ok?         %PY% tests\regression.py
echo.
pause
exit /b 1
