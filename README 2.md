# Mistral 7B Local-Data Fine-tuning + vLLM (K8s) + Guardrails + Open WebUI

This repo trains **mistralai/Mistral-7B-Instruct-v0.3** locally (your Linux VM data) using **LoRA (PEFT)** and serves the merged model on Kubernetes via **vLLM OpenAI-compatible API**, with a **FastAPI Guardrail Gateway** in front, plus **Open WebUI** as a UI.

Key features:
- Local data ingestion for txt/md/pdf/csv/json/jsonl
- Explicit SFT prompt/response JSONL (recommended) + validation
- Base model download + lock (hash manifest + chmod read-only)
- LoRA training (HF Trainer + PEFT) + run manifest (hyperparams + library versions)
- Merge LoRA into base model (safetensors)
- vLLM serving on K8s + Guardrails gateway + Open WebUI Helm values

Runbooks:
- runbooks/RUNBOOK_TRAIN_LOCALDATA.md
- runbooks/RUNBOOK_K8S_SERVE.md
- runbooks/RUNBOOK_OPENWEBUI.md
