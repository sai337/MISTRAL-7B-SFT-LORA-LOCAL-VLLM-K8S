from __future__ import annotations
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List
from .chunk import ChunkSpec, chunk_text
from .loaders import load_any

@dataclass
class LocalSource:
    name: str
    path: str
    glob: str = "**/*"
    weight: float = 1.0

def iter_files(root: Path, pattern: str) -> Iterable[Path]:
    for p in root.glob(pattern):
        if p.is_file():
            yield p

def ingest_local_sources(cfg: Dict) -> List[Dict]:
    cs = ChunkSpec(max_chars=int(cfg.get("chunk", {}).get("max_chars", 1600)),
                   overlap_chars=int(cfg.get("chunk", {}).get("overlap_chars", 200)))
    out = []
    for src in cfg.get("local_sources", []):
        root = Path(src["path"])
        pat = src.get("glob", "**/*")
        for p in iter_files(root, pat):
            txt = load_any(p, cfg)
            if not txt:
                continue
            for ch in chunk_text(txt, cs):
                out.append({"source": src.get("name", "local"), "path": str(p), "text": ch})
    return out

def load_pairs_jsonl(path: Path) -> List[Dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line=line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows

def write_jsonl(rows: List[Dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
