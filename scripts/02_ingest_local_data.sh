#!/usr/bin/env bash
set -euo pipefail
LOCAL_CFG="${1:-configs/local_data.yaml}"
OUT="${2:-data/ingested_chunks.jsonl}"
python training/ingest_local_data.py --local_config "${LOCAL_CFG}" --out "${OUT}"
