#!/usr/bin/env python
import argparse
from pathlib import Path
from src.config import YamlConfig
from src.ingest.build_dataset import load_pairs_jsonl, write_jsonl

ap = argparse.ArgumentParser()
ap.add_argument("--run_config", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()

cfg = YamlConfig.load(args.run_config).raw
pairs_path = Path(cfg["data"]["sft_builder"]["jsonl_pairs_path"])
rows = load_pairs_jsonl(pairs_path)
for i,r in enumerate(rows[:50]):
    if "prompt" not in r or "response" not in r:
        raise SystemExit(f"Row {i} missing prompt/response")
write_jsonl(rows, Path(args.out))
print(f"OK wrote SFT JSONL -> {args.out} rows={len(rows)}")
