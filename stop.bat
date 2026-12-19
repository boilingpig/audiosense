@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

echo 正在停止 audio-sense 服务...

".venv\Scripts\python.exe" -c "import psutil" >nul 2>&1
if errorlevel 1 (
    echo   [提示] 缺少 psutil，改用端口方式停止
    for /f "tokens=5" %%p in ('netstat -ano ^| findstr ":8000" ^| findstr "LISTENING"') do (
        taskkill /f /pid %%p >nul 2>&1 && echo   已停止进程 %%p
    )
) else (
    ".venv\Scripts\python.exe" "%~dp0_tools\stop_server.py"
)

echo.
echo 完成。
timeout /t 3 /nobreak >nul
