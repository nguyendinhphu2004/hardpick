"""Cluster -> image aggregation (pipeline step 8). Default: zero-padded top-k mean, never sum."""
from __future__ import annotations

import numpy as np


def aggregate(values: np.ndarray, method: str = "topk_mean", k: int = 5, cap: float = 0.95) -> float:
    v = np.asarray(values, np.float64)
    if method == "topk_mean":
        if k <= 0:
            raise ValueError("k must be >= 1")
        top = np.sort(v)[::-1][:k]
        return float(top.sum() / k)  # zero padding when fewer than k clusters
    if v.size == 0:
        return 0.0
    if method == "max":
        return float(v.max())
    if method == "noisy_or":
        return float(1.0 - np.prod(1.0 - np.clip(v, 0.0, cap)))
    if method == "sum":
        return float(v.sum())
    if method == "mean":
        return float(v.mean())
    raise ValueError(f"unknown aggregation {method!r}")
