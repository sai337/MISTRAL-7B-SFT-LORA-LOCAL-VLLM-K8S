#!/usr/bin/env bash
set -euo pipefail
RUN_CFG="${1:-configs/run_sft_lora.yaml}"
BASE_DIR="${2:-models/base/mistral7b}"
TRAIN_JSONL="${3:-data/sft/train.jsonl}"
OUT_DIR="${4:-outputs/mistral7b_lora}"
python training/train_sft_lora.py --run_config "${RUN_CFG}" --base_model_dir "${BASE_DIR}" --train_jsonl "${TRAIN_JSONL}" --out_dir "${OUT_DIR}"
