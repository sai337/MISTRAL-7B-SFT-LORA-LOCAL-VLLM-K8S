#!/usr/bin/env bash
set -euo pipefail
RUN_CFG="${1:-configs/run_sft_lora.yaml}"
OUT="${2:-data/sft/train.jsonl}"
python training/build_sft_jsonl.py --run_config "${RUN_CFG}" --out "${OUT}"
