"""Run context: every script / training / inference session is logged the same way.

    with RunContext("score", config=cfg, tag="n2") as run:
        run.log.info("...")
        run.log_metrics({"lift@1000": 2.1})
        run.main_metric = "lift@1000=2.10"
        out = run.out("scores.parquet")

creates ``runs/<YYYYmmdd-HHMMSS>_<name>[_<tag>]/`` with

    config.yaml    resolved config
    env.json       python / packages / GPU / host / machine env / git SHA / command line
    run.log        everything: logging records AND raw stdout/stderr (third-party prints, tqdm)
    metrics.json   metrics written incrementally
    summary.json   status, start/end time, duration, main metric, error traceback if any
    outputs/       large outputs (git-ignored)

and appends one line to ``runs/index.csv``.
"""
from __future__ import annotations

import csv
import datetime as _dt
import importlib.metadata as _md
import json
import logging
import os
import platform
import random
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

from .config import dump_yaml
from .paths import detect_env, get_paths, project_root

_KEY_PACKAGES = (
    "hardsel", "numpy", "scipy", "pandas", "pyarrow", "scikit-learn", "pycocotools",
    "torch", "torchvision", "transformers", "rfdetr", "yolox", "kaggle",
)
INDEX_HEADER = ["run_id", "script", "host", "status", "main_metric"]


class _Tee:
    """Duplicate a text stream into the run log file."""

    def __init__(self, stream, fh):
        self._stream, self._fh = stream, fh

    def write(self, s):
        try:
            self._stream.write(s)
        except UnicodeEncodeError:  # Windows consoles with legacy code pages
            self._stream.write(s.encode("ascii", "replace").decode("ascii"))
        self._fh.write(s)
        return len(s)

    def flush(self):
        self._stream.flush()
        self._fh.flush()

    def isatty(self):
        return False

    def __getattr__(self, name):
        return getattr(self._stream, name)


def set_seed(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def git_sha() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=project_root(),
            capture_output=True, text=True, timeout=5,
        )
        sha = out.stdout.strip()
        if not sha:
            return None
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], cwd=project_root(),
            capture_output=True, text=True, timeout=5,
        ).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return None


def collect_env() -> dict[str, Any]:
    info: dict[str, Any] = {
        "machine_env": detect_env(),
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "cwd": str(Path.cwd()),
        "argv": sys.argv,
        "git_sha": git_sha(),
        "packages": {},
    }
    for pkg in _KEY_PACKAGES:
        try:
            info["packages"][pkg] = _md.version(pkg)
        except _md.PackageNotFoundError:
            pass
    if "torch" in info["packages"]:
        try:
            import torch

            info["cuda_available"] = torch.cuda.is_available()
            info["torch_cuda"] = torch.version.cuda
            if torch.cuda.is_available():
                p = torch.cuda.get_device_properties(0)
                info["gpu"] = {"name": p.name, "vram_gb": round(p.total_memory / 2**30, 2),
                               "count": torch.cuda.device_count()}
        except Exception as e:  # never fail a run because of env probing
            info["torch_probe_error"] = repr(e)
    return info


class RunContext:
    def __init__(self, name: str, config: dict | None = None, tag: str = "",
                 seed: int | None = None, runs_dir: str | Path | None = None,
                 capture_std: bool = True, level: int = logging.INFO):
        self.name = name
        self.config = config or {}
        self.tag = tag
        self.seed = seed
        self.capture_std = capture_std
        self.level = level
        self.runs_dir = Path(runs_dir) if runs_dir else get_paths()["runs"]
        stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        self.run_id = f"{stamp}_{name}" + (f"_{tag}" if tag else "")
        self.dir = self.runs_dir / self.run_id
        self.main_metric = ""
        self.metrics: dict[str, Any] = {}
        self.log = logging.getLogger(f"hardsel.{name}")

    # ------------------------------------------------------------------ helpers
    def out(self, *parts: str) -> Path:
        p = self.dir.joinpath("outputs", *parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def log_metrics(self, metrics: dict[str, Any], step: str | None = None) -> None:
        if step is None:
            self.metrics.update(metrics)
        else:
            self.metrics.setdefault(step, {}).update(metrics)
        self._write_json("metrics.json", self.metrics)
        self.log.info("metrics%s: %s", f"[{step}]" if step else "", json.dumps(metrics, default=str))

    def _write_json(self, fname: str, obj: Any) -> None:
        with open(self.dir / fname, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, ensure_ascii=False, default=str)

    # ---------------------------------------------------------------- lifecycle
    def __enter__(self) -> "RunContext":
        self.dir.mkdir(parents=True, exist_ok=True)
        self._t0 = time.time()
        self._fh = open(self.dir / "run.log", "a", encoding="utf-8", buffering=1)

        root = logging.getLogger()
        root.setLevel(self.level)
        fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
                                "%Y-%m-%d %H:%M:%S")
        self._handlers = [logging.StreamHandler(self._fh), logging.StreamHandler(sys.__stderr__)]
        for h in self._handlers:
            h.setFormatter(fmt)
            root.addHandler(h)
        logging.captureWarnings(True)

        if self.capture_std:
            self._old_std = (sys.stdout, sys.stderr)
            sys.stdout = _Tee(sys.stdout, self._fh)
            sys.stderr = _Tee(sys.stderr, self._fh)

        if self.seed is not None:
            set_seed(self.seed)
        self.env = collect_env()
        self.env["seed"] = self.seed
        dump_yaml(self.config, self.dir / "config.yaml")
        self._write_json("env.json", self.env)
        self.log.info("run %s started on %s (%s)", self.run_id, self.env["host"], self.env["machine_env"])
        self.log.info("run dir: %s", self.dir)
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        status = "ok"
        summary: dict[str, Any] = {}
        if exc_type is not None:
            custom_status = getattr(exc, "run_status", None)
            if custom_status:
                status = str(custom_status)
            else:
                status = "interrupted" if exc_type is KeyboardInterrupt else "failed"
            if status == "paused":
                self.log.info("run %s paused: %s", self.run_id, exc)
            else:
                summary["error"] = "".join(traceback.format_exception(exc_type, exc, tb))
                self.log.error("run %s %s:\n%s", self.run_id, status, summary["error"])
        dur = time.time() - self._t0
        summary.update({
            "run_id": self.run_id, "status": status, "main_metric": self.main_metric,
            "started": _dt.datetime.fromtimestamp(self._t0).isoformat(timespec="seconds"),
            "ended": _dt.datetime.now().isoformat(timespec="seconds"),
            "duration_s": round(dur, 1),
        })
        self._write_json("summary.json", summary)
        self.log.info("run %s finished: %s in %.1fs", self.run_id, status, dur)
        self._append_index(status)

        if self.capture_std:
            sys.stdout, sys.stderr = self._old_std
        root = logging.getLogger()
        for h in self._handlers:
            root.removeHandler(h)
        self._fh.close()
        return False  # never swallow exceptions

    def _append_index(self, status: str) -> None:
        index = self.runs_dir / "index.csv"
        new = not index.exists()
        with open(index, "a", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(INDEX_HEADER)
            w.writerow([self.run_id, self.name, self.env.get("host"), status, self.main_metric])
