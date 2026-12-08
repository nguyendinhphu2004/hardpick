"""YAML config loading with includes and command-line overrides.

A config file may contain an ``_include`` mapping ``{key: path}``: each referenced file is
loaded under ``key`` and the file's own keys are deep-merged on top. Overrides are given as
``dotted.key=value`` strings; values are parsed as YAML (so ``0.5``, ``true``, ``[1,2]`` work).

Example (configs/experiments/e2_ranking.yaml)::

    _include: {scoring: configs/scoring.yaml, data: configs/data.yaml}
    members: [rfdetr_m, frcnn_r50v2]
    scoring: {topk: 3}          # overrides configs/scoring.yaml
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Iterable

import yaml

from .paths import project_root


def load_yaml(path: str | Path) -> dict:
    # utf-8-sig: tolerate BOM written by Windows PowerShell 5.1
    with open(path, "r", encoding="utf-8-sig") as f:
        return yaml.safe_load(f) or {}


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else project_root() / p


def load_config(path: str | Path, overrides: Iterable[str] = ()) -> dict:
    """Load a YAML config, resolve ``_include`` recursively and apply ``a.b=v`` overrides."""
    raw = load_yaml(_resolve(path))
    includes = raw.pop("_include", {}) or {}
    cfg: dict[str, Any] = {}
    for key, inc_path in includes.items():
        cfg[key] = load_config(inc_path)
    cfg = deep_merge(cfg, raw)
    for ov in overrides:
        set_by_dotted(cfg, *ov.split("=", 1))
    return cfg


def set_by_dotted(cfg: dict, dotted: str, value: str) -> None:
    keys = dotted.strip().split(".")
    node = cfg
    for k in keys[:-1]:
        node = node.setdefault(k, {})
    node[keys[-1]] = yaml.safe_load(value)


def dump_yaml(cfg: dict, path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
