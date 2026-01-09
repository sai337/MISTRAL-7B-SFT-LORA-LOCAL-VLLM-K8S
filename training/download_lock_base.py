#!/usr/bin/env python
import argparse
from pathlib import Path
from src.config import YamlConfig
from src.lock_model import download_and_lock

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()
cfg = YamlConfig.load(args.config).raw
m = download_and_lock(cfg["model"]["base_model"], cfg["model"].get("revision","main"), Path(args.out))
print(f"OK downloaded+locked -> {m['path']}")
