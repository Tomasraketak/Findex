@echo off
chcp 65001 >nul
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [INFO] Virtualni prostredi .venv nebylo nalezeno, spoustim instalaci...
    call setup.bat --no-launch
)

".\.venv\Scripts\python.exe" "%~dp0update_and_launch.py" %*
