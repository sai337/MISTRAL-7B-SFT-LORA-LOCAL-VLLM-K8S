from __future__ import annotations
from dataclasses import dataclass
from typing import List

@dataclass
class ChunkSpec:
    max_chars: int = 1600
    overlap_chars: int = 200

def chunk_text(text: str, spec: ChunkSpec) -> List[str]:
    t = (text or "").strip()
    if not t:
        return []
    out = []
    i = 0
    n = len(t)
    while i < n:
        j = min(n, i + spec.max_chars)
        out.append(t[i:j].strip())
        if j >= n:
            break
        i = max(0, j - spec.overlap_chars)
    return [c for c in out if c]
