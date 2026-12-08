"""Machine-aware paths (local Windows box, Kaggle, Colab) from configs/paths.yaml."""
from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def project_root() -> Path:
    """Project root: $HARDSEL_ROOT, else the folder holding pyproject.toml above this file."""
    env = os.environ.get("HARDSEL_ROOT")
    if env:
        return Path(env).resolve()
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").exists() and (parent / "configs").exists():
            return parent
    return Path.cwd()


def detect_env() -> str:
    """'local' | 'kaggle' | 'colab' (override with $HARDSEL_ENV)."""
    env = os.environ.get("HARDSEL_ENV")
    if env:
        return env
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or Path("/kaggle/working").exists():
        return "kaggle"
    if "google.colab" in sys.modules or os.environ.get("COLAB_RELEASE_TAG"):
        return "colab"
    return "local"


def get_paths(env: str | None = None) -> dict[str, Path]:
    """Return the path table for ``env``; relative entries are resolved against project root.

    Any entry can be overridden with an env var ``HARDSEL_PATH_<KEY>`` (e.g. HARDSEL_PATH_IMAGES):
    the Kaggle/Colab bootstrap uses this after discovering where the datasets are mounted.
    """
    from .config import load_yaml  # local import avoids a cycle

    env = env or detect_env()
    table = load_yaml(project_root() / "configs" / "paths.yaml")[env]
    root = project_root()
    out: dict[str, Path] = {}
    for k, v in table.items():
        p = Path(os.environ.get(f"HARDSEL_PATH_{k.upper()}", v))
        out[k] = p if p.is_absolute() else (root / p)
    return out
