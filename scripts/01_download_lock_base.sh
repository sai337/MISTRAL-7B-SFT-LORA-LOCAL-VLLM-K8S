#!/usr/bin/env bash
set -euo pipefail
CFG="${1:-configs/run_sft_lora.yaml}"
OUT="${2:-models/base/mistral7b}"
export HF_HOME="${HF_HOME:-$PWD/.hf_cache}"
python training/download_lock_base.py --config "${CFG}" --out "${OUT}"
