#!/usr/bin/env bash
set -euo pipefail
training_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$training_root"
test -f training_package.json || { echo 'Use the exported GPU training package.' >&2; exit 1; }
training_python="${PYTHON:-python3}"
if [[ ! -x .gpu-venv/bin/python ]]; then "$training_python" -m venv .gpu-venv; fi
training_python="$training_root/.gpu-venv/bin/python"
"$training_python" -m pip install torch==2.8.0 --index-url "${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
"$training_python" -m pip install -r gpu/requirements.txt
"$training_python" -m pip install -e . --no-deps
"$training_python" -u -m scripts.power_engineering train-gpu --package "$training_root" --engine "${ENGINE:-foundation}" "$@"
