from __future__ import annotations
import hashlib, json
from pathlib import Path
from huggingface_hub import snapshot_download

def sha256_file(p: Path, chunk: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

def lock_dir_readonly(model_dir: Path) -> None:
    for p in model_dir.rglob("*"):
        if p.is_file():
            try:
                p.chmod(0o444)
            except PermissionError:
                pass

def download_and_lock(repo_id: str, revision: str, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    local = snapshot_download(repo_id=repo_id, revision=revision, local_dir=str(out_dir), local_dir_use_symlinks=False)
    md = Path(local)
    manifest = {"repo_id": repo_id, "revision": revision, "path": str(md), "files": []}
    for p in sorted(md.rglob("*")):
        if p.is_file():
            manifest["files"].append({"path": str(p.relative_to(md)), "sha256": sha256_file(p), "bytes": p.stat().st_size})
    (md / "MANIFEST.sha256.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    lock_dir_readonly(md)
    return manifest
