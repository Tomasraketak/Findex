@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ============================================================================
echo   FINDEX - AUTOMATICKA INSTALACE (RTX 5060 Ti CUDA 12.8 + AMD Ryzen 9700X)
echo ============================================================================
echo.

echo [1/5] Kontroluji Python a vytvarim virtualni prostredi (.venv)...
if exist ".venv\Scripts\python.exe" goto :venv_ready
rem Preferujeme Python 3.12 (plna podpora RapidOCR / InsightFace / onnxruntime-gpu), pak 3.11, pak vychozi.
set "FINDEX_PY=python"
py -3.11 -c "import sys" >nul 2>&1 && set "FINDEX_PY=py -3.11"
py -3.12 -c "import sys" >nul 2>&1 && set "FINDEX_PY=py -3.12"
echo Pouzivam interpret: %FINDEX_PY%
%FINDEX_PY% -m venv .venv
if errorlevel 1 (
    echo [CHYBA] Python nebyl nalezen. Nainstalujte prosim Python 3.12 z python.org.
    pause
    exit /b 1
)
:venv_ready

".\.venv\Scripts\python.exe" -c "import sys; sys.exit(0 if sys.version_info < (3, 13) else 4)"
if errorlevel 4 (
    echo [UPOZORNENI] .venv bezi na Pythonu 3.13+. RapidOCR pro nej zatim neexistuje, OCR bude vypnute.
    echo              Pro plnou funkcnost nainstalujte Python 3.12, smazte slozku .venv a spustte setup.bat znovu.
)

".\.venv\Scripts\python.exe" -m pip install --upgrade pip

echo.
echo [2/5] Instaluji PyTorch s CUDA 12.8+ (plna podpora RTX 5060 Ti / Blackwell)...
".\.venv\Scripts\pip.exe" install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 (
    echo [UPOZORNENI] CUDA 12.8 index selhal, zkousim vychozi PyTorch...
    ".\.venv\Scripts\pip.exe" install --upgrade torch torchvision
)

".\.venv\Scripts\python.exe" -c "import sys; from findex.gpu_runtime import configure_windows_dll_paths; configure_windows_dll_paths(); import torch; sys.exit(0 if torch.cuda.is_available() else 3)"
if errorlevel 3 (
    echo [UPOZORNENI] PyTorch nevidi NVIDIA GPU - zkousim preinstalovat CUDA 12.8 verzi...
    ".\.venv\Scripts\pip.exe" install --force-reinstall --no-deps torch torchvision --index-url https://download.pytorch.org/whl/cu128
)

echo.
echo [3/5] Instaluji knihovny Findex (SigLIP 2, YOLO11m, InsightFace, onnxruntime-gpu, RapidOCR, FastAPI)...
".\.venv\Scripts\pip.exe" install -r requirements.txt
".\.venv\Scripts\pip.exe" install --no-deps -e .

echo.
echo Kontroluji GPU akceleraci (PyTorch CUDA + onnxruntime-gpu misto CPU onnxruntime)...
".\.venv\Scripts\python.exe" -m findex.gpu_repair

echo.
echo [4/5] Generuji ikonu a vytvarim auto-update zastupce "Findex" na Plose...
".\.venv\Scripts\python.exe" generate_icon.py
".\.venv\Scripts\python.exe" create_shortcut.py

echo.
echo [5/5] Diagnostika prostredi (GPU / CUDA / onnxruntime-gpu / FFmpeg / SQLite FTS5):
".\.venv\Scripts\python.exe" -m findex.cli check-env

echo.
echo ============================================================================
echo   INSTALACE DOKONCENA! Zastupce "Findex" byl vytvoren na Plose.
echo   Prvni indexace archivu: .venv\Scripts\findex.exe index --archive "E:\Fotky" --with-post
echo   Spoustim webove rozhrani Findex (http://127.0.0.1:8765)...
echo ============================================================================
if /i "%~1"=="--no-launch" exit /b 0
if /i "%~2"=="--no-launch" exit /b 0
start "Findex" "%~dp0.venv\Scripts\python.exe" "%~dp0app.py"
