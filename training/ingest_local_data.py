#!/usr/bin/env python
import argparse, json
from pathlib import Path
from src.config import YamlConfig
from src.ingest.build_dataset import ingest_local_sources

ap = argparse.ArgumentParser()
ap.add_argument("--local_config", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()

cfg = YamlConfig.load(args.local_config).raw
local_cfg = {
  "local_sources": [{"name":"local","path": r["path"], "glob": r.get("glob","**/*"), "weight": 1.0} for r in cfg["local_data"]["roots"]],
  "csv": cfg["local_data"].get("csv", {}),
  "json": cfg["local_data"].get("json", {}),
  "jsonl": cfg["local_data"].get("jsonl", {}),
  "pdf": cfg["local_data"].get("pdf", {}),
  "chunk": cfg["local_data"].get("chunk", {}),
}
chunks = ingest_local_sources(local_cfg)
outp = Path(args.out); outp.parent.mkdir(parents=True, exist_ok=True)
with outp.open("w", encoding="utf-8") as f:
    for c in chunks:
        f.write(json.dumps(c, ensure_ascii=False)+"\n")
print(f"OK wrote {len(chunks)} chunks -> {outp}")
