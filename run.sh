#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PYTHON_BIN=""
for candidate in python3.11 python3; do
  if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c 'import sys; assert (3,10) <= sys.version_info[:2] < (3,12)' >/dev/null 2>&1; then PYTHON_BIN="$candidate"; break; fi
done
if [[ -z "$PYTHON_BIN" ]]; then echo "Python 3.10 or 3.11 is required."; exit 2; fi
if [[ ! -x .venv/bin/python ]]; then echo "[1/4] Creating virtual environment"; "$PYTHON_BIN" -m venv .venv; fi
echo "[2/4] Installing libraries (first run may take several minutes)"
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/check_environment.py
if [[ ! -f data/processed/manifest.json ]]; then
  echo "[3/4] Downloading and preparing official ABO dataset (small-image archive is about 3 GB)"
  .venv/bin/python scripts/setup_data.py
else echo "[3/4] Dataset manifest exists; skipping download"; fi
echo "[4/4] Starting dashboard at http://127.0.0.1:5000"
if command -v xdg-open >/dev/null 2>&1; then xdg-open http://127.0.0.1:5000 >/dev/null 2>&1 || true; fi
exec .venv/bin/python app.py
