"""Per-framework detector adapters. Each exposes ``train(...)`` and ``Predictor(cfg, ckpt).predict_batch``.

``get_adapter(framework)`` imports lazily so the core venv (no torch) can still import hardsel.models.
"""
from __future__ import annotations

import importlib

ADAPTERS = {
    "rfdetr": "rfdetr_adapter",
    "torchvision": "torchvision_adapter",
    "yolox": "yolox_adapter",
    "dfine": "dfine_adapter",
    "yoloworld": "yoloworld_adapter",
}
VENV_OF = {
    "rfdetr": "rfdetr",
    "torchvision": "torchvision",
    "yolox": "yolox",
    "dfine": "dfine",
    "yoloworld": "yoloworld",
}


def get_adapter(framework: str):
    if framework not in ADAPTERS:
        raise KeyError(f"no adapter for framework {framework!r} (have {sorted(ADAPTERS)})")
    return importlib.import_module(f"{__name__}.{ADAPTERS[framework]}")
