#!/usr/bin/env bash
set -euo pipefail
BASE_DIR="${1:-models/base/mistral7b}"
LORA_DIR="${2:-outputs/mistral7b_lora/lora_adapter}"
OUT_DIR="${3:-models/merged/mistral7b_local}"
python training/merge_lora.py --base_model_dir "${BASE_DIR}" --lora_dir "${LORA_DIR}" --out_dir "${OUT_DIR}"
