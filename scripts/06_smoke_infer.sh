#!/usr/bin/env bash
set -euo pipefail
MODEL_DIR="${1:-models/merged/mistral7b_local}"
python training/smoke_infer_transformers.py --model_dir "${MODEL_DIR}"
