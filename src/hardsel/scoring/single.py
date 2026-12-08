"""Single-model baselines (one forward pass per image): BoxCnt, S1 margin-max, S3 top-k entropy."""
from __future__ import annotations

import numpy as np

from ..data.predictions import ImageDets
from .aggregate import aggregate


def binary_entropy(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, np.float64), 1e-12, 1 - 1e-12)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def box_count(d: ImageDets, thr: float = 0.5) -> float:
    """BoxCnt: number of predicted boxes above a (deployment / F1-optimal) threshold."""
    return float((d.scores >= thr).sum())


def margin_max(d: ImageDets) -> float:
    """S1: max over boxes of 1 - (p_top1 - p_top2). Uses per-class probs if cached,
    otherwise the binary margin against background, 1 - |2p - 1|."""
    if len(d) == 0:
        return 0.0
    if d.probs is not None and d.probs.shape[1] >= 2:
        s = np.sort(d.probs, axis=1)
        m = 1.0 - (s[:, -1] - s[:, -2])
    else:
        m = 1.0 - np.abs(2 * d.scores - 1)
    return float(m.max())


def topk_entropy(d: ImageDets, k: int = 5) -> float:
    """S3: mean of the k largest per-box binary entropies (zero-padded)."""
    return aggregate(binary_entropy(d.scores) if len(d) else np.zeros(0), "topk_mean", k)
