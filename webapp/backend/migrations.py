"""Bring a workspace folder up to the layout this app writes (docs/DESKTOP_ARCHITECTURE.md section 4.5).

The layout version is `schema_version` in <workspace>/project.json (no field = version 0, before versions existed).
On start the server runs every pending step in order; each step is a plain function with a test. Before a step changes a
file it copies it to <workspace>/.backup/<time>/. A workspace with a NEWER version than this app knows is never written:
its project is marked read only and the pipeline refuses to run there.

    v0 -> v1   add schema_version; write the stage manifests (manifests/<stage>.json) of steps that ran before manifests
               existed, from their job records and the files on disk (marked "backfilled": true)
"""
from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Callable

import jobs as J
import manifests as MF

CURRENT = 1


def version(ws: Path) -> int | None:
    """Layout version of the workspace, or None when it has no project.json yet (import not finished)."""
    try:
        return int(json.loads((ws / "project.json").read_text(encoding="utf-8")).get("schema_version", 0))
    except (OSError, ValueError):
        return None


def _backup(ws: Path, files: list[str]) -> Path:
    d = ws / ".backup" / time.strftime("%Y%m%d-%H%M%S")
    d.mkdir(parents=True, exist_ok=True)
    for f in files:
        if (ws / f).exists():
            shutil.copy2(ws / f, d / f)
    return d


def _set_version(ws: Path, v: int) -> None:
    pj = json.loads((ws / "project.json").read_text(encoding="utf-8"))
    pj = {"schema_version": v, **{k: x for k, x in pj.items() if k != "schema_version"}}
    tmp = ws / "project.json.tmp"
    tmp.write_text(json.dumps(pj, indent=1), encoding="utf-8", newline="\n")
    os.replace(tmp, ws / "project.json")


def _v0_to_v1(ws: Path, stages: dict) -> str:
    """Backfill manifests for the stages whose last run finished and whose outputs are all on disk."""
    _backup(ws, ["project.json"])
    done = []
    for key, st in stages.items():  # pipeline order, so upstream run ids resolve
        if MF.read(ws, key):
            continue
        job = next((j for j in J.list_jobs(ws / "jobs", key) if j["state"] == "done"), None)
        files = [f for f in st["files"](ws)]
        if job is None or not files or not all(f.exists() for f in st["outputs"](ws)):
            continue
        MF.write(ws, MF.build(key, st["needs"], ws, job, files, backfilled=True))
        done.append(key)
    _set_version(ws, 1)
    return "manifests written for " + (", ".join(done) or "no stage")


STEPS: dict[int, Callable[[Path, dict], str]] = {0: _v0_to_v1}


def migrate(ws: Path, stages: dict) -> dict:
    """Run every pending step. `stages`: {key: {"needs", "outputs", "files"}} in pipeline order (from pipeline.py).
    Returns {"from", "to", "log": [...]} or {"newer": version} when the folder is newer than this app."""
    v = version(ws)
    if v is None:
        return {"from": None, "to": None, "log": []}
    if v > CURRENT:
        return {"newer": v}
    log, start = [], v
    while v < CURRENT:
        msg = STEPS[v](ws, stages)
        log.append(f"v{v} -> v{v + 1}: {msg}")
        v += 1
    if log:
        with open(ws / "migrations.log", "a", encoding="utf-8") as h:
            for line in log:
                h.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {line}\n")
    return {"from": start, "to": v, "log": log}
