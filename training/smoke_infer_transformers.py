#!/usr/bin/env python
import argparse, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
ap = argparse.ArgumentParser()
ap.add_argument("--model_dir", required=True)
ap.add_argument("--prompt", default="Explain what AWS IAM is in 2 sentences.")
args = ap.parse_args()
tok = AutoTokenizer.from_pretrained(args.model_dir, use_fast=True)
mdl = AutoModelForCausalLM.from_pretrained(args.model_dir, torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32)
mdl.eval()
inp = tok(args.prompt, return_tensors="pt")
with torch.no_grad():
    out = mdl.generate(**inp, max_new_tokens=120, do_sample=True, temperature=0.2, top_p=0.9, repetition_penalty=1.08)
print(tok.decode(out[0], skip_special_tokens=True))
