"""What a worker script tells the job runner, one event per stdout line (docs/DESKTOP_ARCHITECTURE.md section 2.4).

    from hardsel import protocol as HP
    HP.progress(120, 170, "YOLOX-m 120/170", member="c2_yolox")
    HP.metrics({"img_per_s": 3.1, "peak_vram_gb": 2.3})
    HP.error("oom", "Out of GPU memory at batch size 8")

Each event is the line `@@hp {"v": 1, "type": ..., ...}`. The prefix keeps our events apart from whatever a library prints;
`v` lets a newer runner read an older worker and refuse a newer one cleanly. Types:
    progress  done, total, msg (+ any context such as member or arm)
    metrics   data: a dict kept on the job record (speed, peak VRAM, ...)
    artifact  path, sha256, rows: a file the step produced
    warning   code, msg: shown to the user, the step goes on
    error     code, msg: why the step failed, in words for the user; code is machine-readable
Error codes: oom, driver, weights, disk_full, bad_input, missing_input, cancelled, internal.

The older lines `@@progress done total msg` and `@@metrics {json}` are still read (old job logs, scripts not yet moved).
Standard library only: the webapp process imports this too.
"""
from __future__ import annotations

import json
import sys

VERSION = 1
PREFIX = "@@hp "
ERROR_CODES = ("oom", "driver", "weights", "disk_full", "network", "bad_input", "missing_input", "cancelled", "internal")


def emit(type_: str, **fields) -> None:
    print(PREFIX + json.dumps({"v": VERSION, "type": type_, **fields}, ensure_ascii=False, default=str), flush=True)


def progress(done: int, total: int, msg: str = "", **ctx) -> None:
    emit("progress", done=int(done), total=int(total), msg=msg, **ctx)


def metrics(data: dict) -> None:
    emit("metrics", data=data)


def artifact(path: str, sha256: str | None = None, rows: int | None = None) -> None:
    emit("artifact", path=path, sha256=sha256, rows=rows)


def warning(code: str, msg: str) -> None:
    emit("warning", code=code, msg=msg)


def error(code: str, msg: str) -> None:
    """Report why the step fails (call before exiting non-zero). Also printed as `error: msg` on stderr for people reading the log."""
    emit("error", code=code if code in ERROR_CODES else "internal", msg=msg)
    print(f"error: {msg}", file=sys.stderr, flush=True)


def parse(line: str) -> dict | None:
    """The event on this line, or None. Old-style lines come back as the same event shapes (with v = 0)."""
    line = line.strip()
    if line.startswith(PREFIX):
        try:
            ev = json.loads(line[len(PREFIX):])
        except ValueError:
            return None
        return ev if isinstance(ev, dict) and ev.get("v", 0) <= VERSION and "type" in ev else None
    if line.startswith("@@progress "):
        parts = line.split(" ", 3)
        try:
            return {"v": 0, "type": "progress", "done": int(parts[1]), "total": int(parts[2]), "msg": parts[3] if len(parts) > 3 else ""}
        except (ValueError, IndexError):
            return None
    if line.startswith("@@metrics "):
        try:
            return {"v": 0, "type": "metrics", "data": json.loads(line[len("@@metrics "):])}
        except ValueError:
            return None
    return None


def is_event(line: str) -> bool:
    return line.lstrip().startswith((PREFIX, "@@progress ", "@@metrics "))
