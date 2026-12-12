"""Stage manifests: what each pipeline step was run with and what it produced (docs/DESKTOP_ARCHITECTURE.md section 4.3).

After a step finishes, <workspace>/manifests/<stage>.json records:
  run_id, the input fingerprint, the run_id of each upstream step it was built on (lineage), the code version, the
  runtime and device, the parameters, every output file with size and SHA-256, and timings.
Every manifest is also appended to manifests/history.jsonl, so earlier runs stay traceable after a step is run again.
Manifests are written by the server from the job record, so worker scripts need no change. Standard library only.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from functools import lru_cache
from pathlib import Path

SCHEMA = 1
APP_VERSION = "0.4.0"
REPO = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=1)
def code_version() -> dict:
    out = {"app": APP_VERSION}
    try:
        r = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5,
                           creationflags=0x08000000 if os.name == "nt" else 0)
        if r.returncode == 0:
            out["git"] = r.stdout.strip()
            d = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True, timeout=10,
                               creationflags=0x08000000 if os.name == "nt" else 0)
            out["git_dirty"] = bool(d.stdout.strip())
    except (OSError, subprocess.TimeoutExpired):
        pass
    return out


def sha256(f: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        while b := fh.read(chunk):
            h.update(b)
    return h.hexdigest()


def _dir(ws: Path) -> Path:
    d = ws / "manifests"
    d.mkdir(exist_ok=True)
    return d


def read(ws: Path, stage: str) -> dict | None:
    try:
        return json.loads((ws / "manifests" / f"{stage}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def describe_outputs(ws: Path, files: list[Path]) -> list[dict]:
    out = []
    for f in files:
        if f.is_file():
            out.append({"path": f.relative_to(ws).as_posix(), "size": f.stat().st_size, "sha256": sha256(f)})
    return out


def build(stage: str, needs: tuple[str, ...], ws: Path, job: dict, files: list[Path], backfilled: bool = False) -> dict:
    env = job.get("env") or {}
    metrics = job.get("metrics") or {}
    return {
        "schema_version": SCHEMA,
        "stage": stage,
        "run_id": job["id"],
        "state": "complete",
        "backfilled": backfilled,  # True: written later from an old job record by a migration, not when the step ran
        "input_fingerprint": job.get("input_fp") or "",
        "upstream": {d: (read(ws, d) or {}).get("run_id") for d in needs},
        "code": code_version(),
        "runtime": {"python": (job.get("argv") or [""])[0], "id": env.get("HARDPICK_RUNTIME")},
        "device": {"asked": env.get("HARDPICK_DEVICE"), "used": metrics.get("device"), "peak_vram_gb": metrics.get("peak_vram_gb")},
        "params": job.get("params") or {},
        "attempt": job.get("attempt"),
        "outputs": describe_outputs(ws, files),
        "started_at": job.get("started_at"),
        "finished_at": job.get("finished_at") or time.time(),
        "duration_s": round((job.get("finished_at") or time.time()) - (job.get("started_at") or time.time()), 1),
    }


def write(ws: Path, man: dict) -> None:
    d = _dir(ws)
    tmp = d / f"{man['stage']}.json.tmp"
    tmp.write_text(json.dumps(man, indent=1), encoding="utf-8")
    os.replace(tmp, d / f"{man['stage']}.json")
    with open(d / "history.jsonl", "a", encoding="utf-8") as h:
        h.write(json.dumps(man) + "\n")


def remove(ws: Path, stage: str) -> None:
    (ws / "manifests" / f"{stage}.json").unlink(missing_ok=True)
