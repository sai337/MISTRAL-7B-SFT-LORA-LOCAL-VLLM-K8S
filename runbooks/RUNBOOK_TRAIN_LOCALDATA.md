# Train Mistral 7B with local VM data (LoRA)

## 1) Env
```bash
bash scripts/00_env_train.sh
source .venv/bin/activate
```

## 2) Download + lock base model
```bash
export HUGGINGFACE_HUB_TOKEN="..."
bash scripts/01_download_lock_base.sh configs/run_sft_lora.yaml models/base/mistral7b
```

## 3) Put your local files under:
- `data/local_docs/` (txt/md/pdf/csv/json/jsonl)

Optional: inspect ingestion output
```bash
bash scripts/02_ingest_local_data.sh configs/local_data.yaml data/ingested_chunks.jsonl
```

## 4) Provide prompt/response pairs (best practice)
Create `data/sft/train_pairs.jsonl` with:
```json
{"prompt":"...","response":"..."}
```

Build SFT JSONL:
```bash
bash scripts/03_prepare_sft_jsonl.sh configs/run_sft_lora.yaml data/sft/train.jsonl
```

## 5) Train LoRA
```bash
bash scripts/04_train_lora.sh configs/run_sft_lora.yaml models/base/mistral7b data/sft/train.jsonl outputs/mistral7b_lora
```
Check `outputs/mistral7b_lora/run_manifest.json` for hyperparams + versions.

## 6) Merge
```bash
bash scripts/05_merge_lora.sh models/base/mistral7b outputs/mistral7b_lora/lora_adapter models/merged/mistral7b_local
```

## 7) Smoke test
```bash
bash scripts/06_smoke_infer.sh models/merged/mistral7b_local
```
