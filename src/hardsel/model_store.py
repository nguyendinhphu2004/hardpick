"""Pretrained weights: one catalog, checked by SHA-256 (docs/DESKTOP_ARCHITECTURE.md section 4.3).

    from hardsel import model_store
    path = model_store.path("yolox_m_coco")   # verified file, downloaded from the official URL if missing

The catalog is configs/models/catalog.json. Files live in the store (<data>/models, <data> = HARDPICK_DATA or the per-user
app-data folder); a file already present in one of the entry's legacy_dirs (where earlier versions put it) is used in
place once its hash matches, so nothing is downloaded twice. A file whose hash does not match is never used.
Verified hashes are remembered by (size, mtime) in <store>/installed.json, so a 400 MB file is hashed once, not per run.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CATALOG = ROOT / "configs" / "models" / "catalog.json"
_LOCK = threading.Lock()


class WeightsError(RuntimeError):
    """Missing, unreachable or corrupt weights. The message is meant for the user."""


def data_dir() -> Path:
    env = os.environ.get("HARDPICK_DATA")
    if env:
        return Path(env)
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "HardPick"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "HardPick"
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "hardpick"


def store_dir() -> Path:
    return Path(os.environ.get("HARDPICK_MODELS") or data_dir() / "models")


def catalog() -> dict[str, dict]:
    return {m["id"]: m for m in json.loads(CATALOG.read_text(encoding="utf-8"))["models"]}


def entry(mid: str) -> dict:
    cat = catalog()
    if mid not in cat:
        raise KeyError(f"unknown model {mid!r}; known: {', '.join(cat)}")
    return cat[mid]


def _installed() -> dict:
    try:
        return json.loads((store_dir() / "installed.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _remember(mid: str, f: Path, sha: str) -> None:
    with _LOCK:
        d = _installed()
        st = f.stat()
        d[mid] = {"path": str(f), "size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": sha, "verified_at": time.time()}
        store_dir().mkdir(parents=True, exist_ok=True)
        tmp = store_dir() / "installed.json.tmp"
        tmp.write_text(json.dumps(d, indent=1), encoding="utf-8")
        os.replace(tmp, store_dir() / "installed.json")


def sha256(f: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        while b := fh.read(chunk):
            h.update(b)
    return h.hexdigest()


def _candidates(e: dict) -> list[Path]:
    out = [store_dir() / e["file"]]
    for d in e.get("legacy_dirs", []):
        base = Path(os.path.expanduser(d))
        out.append(base if base.is_absolute() else ROOT / base)
    return [c if c.name == e["file"] else c / e["file"] for c in out]


def _verified(mid: str, e: dict, f: Path) -> bool:
    """True if f is the catalogued file; hashes only when size or mtime changed since the last check."""
    if not f.is_file() or f.stat().st_size != e["size"]:
        return False
    rec = _installed().get(mid)
    st = f.stat()
    if rec and rec["path"] == str(f) and rec["size"] == st.st_size and rec["mtime_ns"] == st.st_mtime_ns and rec["sha256"] == e["sha256"]:
        return True
    ok = sha256(f) == e["sha256"]
    if ok:
        _remember(mid, f, e["sha256"])
    return ok


def find(mid: str) -> Path | None:
    """The verified file if it is on disk, else None. Never downloads."""
    e = entry(mid)
    return next((c for c in _candidates(e) if _verified(mid, e, c)), None)


def download(mid: str, progress=None) -> Path:
    """Fetch from the catalog URL into the store, check the hash, then move into place."""
    e = entry(mid)
    dst = store_dir() / e["file"]
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_suffix(dst.suffix + ".part")
    try:
        with urllib.request.urlopen(e["url"], timeout=60) as r, open(part, "wb") as out:
            total, done = int(r.headers.get("Content-Length") or e["size"]), 0
            while b := r.read(1 << 20):
                out.write(b)
                done += len(b)
                if progress:
                    progress(done, total)
    except OSError as ex:
        part.unlink(missing_ok=True)
        raise WeightsError(f"Could not download {e['name']} from {e['url']}: {ex}") from ex
    got = sha256(part)
    if got != e["sha256"]:
        part.unlink(missing_ok=True)
        raise WeightsError(f"{e['name']}: the downloaded file does not match its checksum (got {got[:12]}…, expected {e['sha256'][:12]}…). "
                           "Nothing was installed.")
    os.replace(part, dst)
    _remember(mid, dst, got)
    return dst


def path(mid: str, allow_download: bool = True) -> Path:
    """Verified local file for `mid`; downloads it when missing and allowed (HARDPICK_OFFLINE=1 forbids it)."""
    f = find(mid)
    if f:
        return f
    if not allow_download or os.environ.get("HARDPICK_OFFLINE") == "1":
        raise WeightsError(f"{entry(mid)['name']} weights are not on this computer and downloading is off.")
    return download(mid)


def status() -> list[dict]:
    """For the UI: every catalogued model, whether it is here and verified, and its license."""
    out = []
    for mid, e in catalog().items():
        f = find(mid)
        out.append({"id": mid, "name": e["name"], "role": e["role"], "size_mb": round(e["size"] / 2**20), "license": e["license"],
                    "redistributable": e["redistributable"], "present": bool(f), "path": str(f) if f else None, "url": e["url"]})
    return out
