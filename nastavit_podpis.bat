@echo off
chcp 65001 >nul
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (".\.venv\Scripts\python.exe" tools\setup_signing.py) else (python tools\setup_signing.py)
pause
