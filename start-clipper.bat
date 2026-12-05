@echo off
setlocal
cd /d "%~dp0"

REM Keep all Python, HuggingFace, Whisper, Torch, and Pip caches inside D:\auto clips
set "PATH=%~dp0.venv\Scripts;%PATH%"
set "HF_HOME=%~dp0.cache\hf"
set "HUGGINGFACE_HUB_CACHE=%~dp0.cache\hf\hub"
set "TORCH_HOME=%~dp0.cache\torch"
set "PIP_CACHE_DIR=%~dp0.cache\pip"
set "TMP=%~dp0.cache\tmp"
set "TEMP=%~dp0.cache\tmp"
if not exist "%TMP%" mkdir "%TMP%"

if not exist "%~dp0.venv\Scripts\python.exe" (
    echo [ERROR] Local virtual environment not found in "%~dp0.venv".
    pause
    exit /b 1
)

if "%~1"=="" (
    "%~dp0.venv\Scripts\python.exe" -m clipper run
) else (
    "%~dp0.venv\Scripts\python.exe" -m clipper %*
)
pause
