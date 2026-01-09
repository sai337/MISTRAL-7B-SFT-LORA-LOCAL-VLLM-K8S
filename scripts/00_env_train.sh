#!/usr/bin/env bash
set -euo pipefail
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements-train.txt
python -c "import torch, transformers; print('OK', torch.__version__, transformers.__version__)"
