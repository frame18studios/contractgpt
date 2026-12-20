@echo off
REM ClauseVault launcher: sets everything up and starts the app.
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment...
    py -3.11 -m venv .venv
    if errorlevel 1 (
        echo Python 3.11 not found. Install it from python.org and retry.
        pause
        exit /b 1
    )
)

echo Installing dependencies (first run only)...
".venv\Scripts\python.exe" -m pip install --quiet --upgrade pip
".venv\Scripts\python.exe" -m pip install --quiet torch --index-url https://download.pytorch.org/whl/cu128
".venv\Scripts\python.exe" -m pip install --quiet -r requirements.txt
if errorlevel 1 (
    echo Dependency install failed.
    pause
    exit /b 1
)

echo Starting ClauseVault at http://localhost:8501 ...
".venv\Scripts\python.exe" -m streamlit run app.py
pause
