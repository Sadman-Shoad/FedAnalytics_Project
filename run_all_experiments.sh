#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -x .venv/bin/python ]]; then echo "Run ./run.sh first."; exit 1; fi
ROUNDS="${1:-10}"
SEEDS="${2:-42}"
exec .venv/bin/python scripts/run_all_experiments.py --rounds "$ROUNDS" --seeds "$SEEDS"
