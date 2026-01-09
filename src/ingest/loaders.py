from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, List, Optional
import pandas as pd
from pypdf import PdfReader

TEXT_EXT = {".txt", ".md", ".rst", ".log"}

def load_text_file(p: Path) -> str:
    return p.read_text(encoding="utf-8", errors="ignore")

def load_pdf(p: Path, max_pages: int = 200) -> str:
    reader = PdfReader(str(p))
    parts = []
    for pg in reader.pages[:max_pages]:
        try:
            parts.append(pg.extract_text() or "")
        except Exception:
            continue
    return "\n".join(parts)

def load_csv(p: Path, columns: Optional[List[str]] = None, delimiter: str = ",") -> str:
    df = pd.read_csv(p, sep=delimiter)
    if columns and all(c in df.columns for c in columns):
        df = df[columns]
    lines = []
    for _, row in df.iterrows():
        vals = [str(v) for v in row.values if str(v).strip() and str(v) != "nan"]
        if vals:
            lines.append(" | ".join(vals))
    return "\n".join(lines)

def load_json(p: Path, text_fields: List[str]) -> str:
    obj = json.loads(p.read_text(encoding="utf-8"))
    texts = []
    if isinstance(obj, dict):
        for k in text_fields:
            v = obj.get(k)
            if isinstance(v, str) and v.strip():
                texts.append(v.strip())
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, dict):
                for k in text_fields:
                    v = item.get(k)
                    if isinstance(v, str) and v.strip():
                        texts.append(v.strip())
    return "\n".join(texts)

def load_jsonl(p: Path, text_fields: List[str]) -> str:
    texts = []
    with p.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if isinstance(obj, dict):
                for k in text_fields:
                    v = obj.get(k)
                    if isinstance(v, str) and v.strip():
                        texts.append(v.strip())
    return "\n".join(texts)

def load_any(p: Path, cfg: Dict) -> Optional[str]:
    suf = p.suffix.lower()
    if suf in TEXT_EXT:
        return load_text_file(p)
    if suf == ".pdf":
        return load_pdf(p, max_pages=int(cfg.get("pdf", {}).get("max_pages", 200)))
    if suf == ".csv":
        cols = cfg.get("csv", {}).get("columns") or ""
        columns = [c.strip() for c in cols.split(",") if c.strip()] if isinstance(cols, str) else None
        delim = cfg.get("csv", {}).get("delimiter", ",")
        return load_csv(p, columns=columns, delimiter=delim)
    if suf == ".json":
        tf = cfg.get("json", {}).get("text_fields", ["text","content","body"])
        return load_json(p, list(tf))
    if suf == ".jsonl":
        tf = cfg.get("jsonl", {}).get("text_fields", ["text","content","body"])
        return load_jsonl(p, list(tf))
    return None
