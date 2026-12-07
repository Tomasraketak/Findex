@echo off
chcp 65001 >nul
cd /d "%~dp0"
title Findex - oprava GPU akcelerace

if not exist ".venv\Scripts\python.exe" (
    echo [INFO] Virtualni prostredi .venv neexistuje - spoustim kompletni instalaci...
    call setup.bat --no-launch
    goto :end
)

echo Zavrete prosim okno Findexu (webovy server), pokud bezi - jinak nepujdou prepsat knihovny.
echo.
".\.venv\Scripts\python.exe" -m findex.gpu_repair --pause

:end
