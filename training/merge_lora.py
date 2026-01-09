#!/usr/bin/env python
import argparse, torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

ap = argparse.ArgumentParser()
ap.add_argument("--base_model_dir", required=True)
ap.add_argument("--lora_dir", required=True)
ap.add_argument("--out_dir", required=True)
args = ap.parse_args()

tok = AutoTokenizer.from_pretrained(args.base_model_dir, use_fast=True)
if tok.pad_token is None: tok.pad_token = tok.eos_token
base = AutoModelForCausalLM.from_pretrained(args.base_model_dir, torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32, low_cpu_mem_usage=True)
peft = PeftModel.from_pretrained(base, args.lora_dir)
merged = peft.merge_and_unload()
out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
merged.save_pretrained(str(out), safe_serialization=True)
tok.save_pretrained(str(out))
print(f"OK merged -> {out}")
