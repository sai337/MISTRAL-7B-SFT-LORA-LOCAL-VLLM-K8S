from pathlib import Path
from src.ingest.loaders import load_text_file
def test_load_text(tmp_path: Path):
    p = tmp_path / "a.txt"
    p.write_text("hello", encoding="utf-8")
    assert load_text_file(p) == "hello"
