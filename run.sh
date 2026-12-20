#!/usr/bin/env bash
# ClauseVault launcher: sets everything up and starts the app.
set -e
cd "$(dirname "$0")"

if [ ! -x ".venv/bin/python" ]; then
  echo "Creating virtual environment..."
  python3.11 -m venv .venv || python3 -m venv .venv
fi

echo "Installing dependencies (first run only)..."
.venv/bin/python -m pip install --quiet --upgrade pip
.venv/bin/python -m pip install --quiet torch --index-url https://download.pytorch.org/whl/cu128
.venv/bin/python -m pip install --quiet -r requirements.txt

echo "Starting ClauseVault at http://localhost:8501 ..."
.venv/bin/python -m streamlit run app.py
