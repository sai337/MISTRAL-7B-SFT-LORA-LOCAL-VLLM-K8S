from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict
import yaml

@dataclass
class YamlConfig:
    raw: Dict[str, Any]

    @staticmethod
    def load(path: str | Path) -> "YamlConfig":
        p = Path(path)
        raw = yaml.safe_load(p.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("YAML config must be a mapping")
        return YamlConfig(raw=raw)
