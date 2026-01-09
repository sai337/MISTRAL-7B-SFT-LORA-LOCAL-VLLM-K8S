#!/usr/bin/env python
import argparse
from src.config import YamlConfig
from src.training.sft_lora_trainer import train_lora

ap = argparse.ArgumentParser()
ap.add_argument("--run_config", required=True)
ap.add_argument("--base_model_dir", required=True)
ap.add_argument("--train_jsonl", required=True)
ap.add_argument("--out_dir", required=True)
args = ap.parse_args()
cfg = YamlConfig.load(args.run_config).raw
train_lora(args.base_model_dir, args.train_jsonl, args.out_dir, cfg)
