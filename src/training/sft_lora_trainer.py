from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, List
import torch
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, DataCollatorForLanguageModeling
from peft import LoraConfig, get_peft_model
from .callbacks import ETAProgressCallback

class MaskedSFTDataset(Dataset):
    def __init__(self, jsonl_path: Path, tokenizer, max_len: int):
        self.rows: List[Dict[str, str]] = [json.loads(l) for l in jsonl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        self.tok = tokenizer
        self.max_len = max_len
    def __len__(self): return len(self.rows)
    def __getitem__(self, idx):
        r = self.rows[idx]
        prefix = f"<|user|>\n{r['prompt']}\n<|assistant|>\n"
        full = prefix + r["response"]
        enc_full = self.tok(full, truncation=True, max_length=self.max_len, padding="max_length", return_tensors="pt")
        enc_prefix = self.tok(prefix, truncation=True, max_length=self.max_len, return_tensors="pt")
        input_ids = enc_full["input_ids"].squeeze(0)
        attn = enc_full["attention_mask"].squeeze(0)
        labels = input_ids.clone()
        labels[: enc_prefix["input_ids"].shape[1]] = -100
        labels[attn == 0] = -100
        return {"input_ids": input_ids, "attention_mask": attn, "labels": labels}

def train_lora(base_model_dir: str, train_jsonl: str, out_dir: str, cfg: Dict) -> None:
    max_len = int(cfg["model"].get("max_length", 2048))
    lr = float(cfg["train"].get("learning_rate", 2e-4))
    bs = int(cfg["train"].get("per_device_batch_size", 1))
    ga = int(cfg["train"].get("grad_accum_steps", 8))
    max_steps = int(cfg["train"].get("max_steps", 800))
    save_steps = int(cfg["train"].get("save_every", 100))
    log_steps = int(cfg["train"].get("log_every", 10))
    seed = int(cfg["train"].get("seed", 123))
    lora_r = int(cfg["lora"].get("r", 16))
    lora_alpha = int(cfg["lora"].get("alpha", 32))
    lora_dropout = float(cfg["lora"].get("dropout", 0.05))
    target_modules = list(cfg["lora"].get("target_modules", ["q_proj","v_proj"]))

    tok = AutoTokenizer.from_pretrained(base_model_dir, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    device = cfg.get("compute", {}).get("device", "auto")
    dtype = cfg.get("compute", {}).get("dtype", "float16")
    torch_dtype = torch.float32 if device == "cpu" else (torch.bfloat16 if dtype == "bfloat16" else torch.float16)
    model = AutoModelForCausalLM.from_pretrained(base_model_dir, torch_dtype=torch_dtype, low_cpu_mem_usage=True)

    lora_cfg = LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout, bias="none", task_type="CAUSAL_LM", target_modules=target_modules)
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    ds = MaskedSFTDataset(Path(train_jsonl), tok, max_len=max_len)
    collator = DataCollatorForLanguageModeling(tokenizer=tok, mlm=False)
    args = TrainingArguments(output_dir=out_dir, per_device_train_batch_size=bs, gradient_accumulation_steps=ga,
                            learning_rate=lr, max_steps=max_steps, save_steps=save_steps, logging_steps=log_steps,
                            evaluation_strategy="no", fp16=(device != "cpu" and dtype == "float16"),
                            bf16=(device != "cpu" and dtype == "bfloat16"), seed=seed, report_to=[])
    trainer = Trainer(model=model, args=args, train_dataset=ds, data_collator=collator, callbacks=[ETAProgressCallback()])
    trainer.train()

    outp = Path(out_dir)
    (outp / "lora_adapter").mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(outp / "lora_adapter"))
    tok.save_pretrained(str(outp / "lora_adapter"))

    import transformers, datasets, peft, accelerate
    manifest = {"hyperparams": {"max_length": max_len, "learning_rate": lr, "batch_size": bs, "grad_accum_steps": ga,
                                "max_steps": max_steps, "lora_r": lora_r, "lora_alpha": lora_alpha, "lora_dropout": lora_dropout,
                                "target_modules": target_modules},
                "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                             "datasets": datasets.__version__, "peft": peft.__version__, "accelerate": accelerate.__version__}}
    (outp / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
