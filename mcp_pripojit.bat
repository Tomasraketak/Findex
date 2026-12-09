@echo off
chcp 65001 >nul
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [CHYBA] Nejdriv spustte setup.bat ^(instalace Findexu^).
    pause
    exit /b 1
)

rem Pripoji Findex k AI agentum (Claude Code, Antigravity) pres MCP server
".\.venv\Scripts\python.exe" -m findex.mcp_setup %*
echo.
pause
