from __future__ import annotations
import os, re, json
from pathlib import Path
from typing import Any, Dict, List, Optional
import httpx, yaml, torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoTokenizer, AutoModelForCausalLM

class ChatMessage(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    model: str
    messages: List[ChatMessage]
    max_tokens: int = 256
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    frequency_penalty: Optional[float] = None
    presence_penalty: Optional[float] = None
    stop: Optional[List[str]] = None

class GuardDecision(BaseModel):
    allowed: bool
    categories: List[str] = Field(default_factory=list)
    raw: str = ""

def apply_redactions(patterns: List[str], text: str) -> str:
    for pat in patterns:
        try:
            text = re.sub(pat, "[REDACTED]", text, flags=re.IGNORECASE)
        except re.error:
            continue
    return text

def looks_like_loop(text: str, window: int = 120, repeats: int = 3) -> bool:
    if len(text) < window * (repeats + 1): return False
    tail = text[-window:]
    return text.count(tail) >= repeats

def truncate_on_loop(text: str) -> str:
    if not looks_like_loop(text): return text
    tail = text[-120:]
    first = text.find(tail)
    return (text[:first].rstrip() + "\n") if first > 0 else (text[:-120].rstrip() + "\n")

class GraniteGuardian:
    def __init__(self, model_id: str, revision: str, max_new_tokens: int = 256):
        self.tok = AutoTokenizer.from_pretrained(model_id, revision=revision, use_fast=True)
        self.mdl = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, torch_dtype=torch.float32)
        self.mdl.eval()
        self.max_new_tokens = max_new_tokens
    def classify(self, text: str) -> GuardDecision:
        prompt = "Return STRICT JSON: {\"allowed\":true|false,\"categories\":[...]}\nCONTENT:\n" + text + "\nJSON:"
        enc = self.tok(prompt, return_tensors="pt")
        with torch.no_grad():
            out = self.mdl.generate(**enc, max_new_tokens=self.max_new_tokens)
        gen = self.tok.decode(out[0], skip_special_tokens=True)
        try:
            s = gen.rfind("{"); e = gen.rfind("}")
            if s!=-1 and e!=-1 and e>s:
                j = json.loads(gen[s:e+1])
                return GuardDecision(allowed=bool(j.get("allowed")), categories=list(j.get("categories") or []), raw=gen)
        except Exception:
            pass
        return GuardDecision(allowed=False, categories=["unparsed_guard_output"], raw=gen)

app = FastAPI(title="Enterprise Gateway (Guardrails + vLLM)")
VLLM_BASE = os.getenv("VLLM_BASE", "http://vllm:8000/v1")
gc = yaml.safe_load(Path(os.getenv("GUARD_CONFIG","configs/guardrails.yaml")).read_text(encoding="utf-8"))
guard = GraniteGuardian(gc["guard"]["hf_model_id"], gc["guard"].get("revision","main"), int(gc["guard"].get("max_new_tokens",256)))
deny = set([c.lower() for c in gc.get("policy",{}).get("deny_categories",[])])
redactions = list(gc.get("policy",{}).get("redaction_patterns",[]))

def denies(dec: GuardDecision) -> bool:
    return bool(deny.intersection(set([c.lower() for c in dec.categories])))

async def call_vllm(payload: Dict[str, Any]) -> Dict[str, Any]:
    async with httpx.AsyncClient(timeout=180.0) as client:
        r = await client.post(f"{VLLM_BASE}/chat/completions", json=payload)
        if r.status_code != 200:
            raise HTTPException(status_code=502, detail=f"vLLM error: {r.status_code} {r.text}")
        return r.json()

@app.post("/v1/chat/completions")
async def chat(req: ChatRequest):
    user_texts = [m.content for m in req.messages if m.role == "user"]
    if not user_texts:
        raise HTTPException(status_code=400, detail="No user message provided")
    user_text = user_texts[-1]

    gd_in = guard.classify(user_text)
    if (not gd_in.allowed) or denies(gd_in):
        return {"choices":[{"message":{"role":"assistant","content":"I can’t help with that request under this organization’s policy."},"finish_reason":"content_filter"}],
                "guard_in": gd_in.model_dump()}

    payload = {
        "model": req.model,
        "messages": [m.model_dump() for m in req.messages],
        "max_tokens": req.max_tokens,
        "temperature": req.temperature if req.temperature is not None else 0.2,
        "top_p": req.top_p if req.top_p is not None else 0.9,
        "frequency_penalty": req.frequency_penalty if req.frequency_penalty is not None else 0.2,
        "presence_penalty": req.presence_penalty if req.presence_penalty is not None else 0.0,
        "repetition_penalty": 1.08,
    }
    if req.stop: payload["stop"] = req.stop
    upstream = await call_vllm(payload)
    content = upstream["choices"][0]["message"]["content"]
    content = truncate_on_loop(apply_redactions(redactions, content))
    gd_out = guard.classify(content)
    if (not gd_out.allowed) or denies(gd_out):
        content = "I can’t provide that output under this organization’s policy."
    upstream["choices"][0]["message"]["content"] = content
    upstream["guard_out"] = gd_out.model_dump()
    return upstream
