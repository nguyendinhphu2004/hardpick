"""Cluster-level committee disagreement for N members (pipeline step 7).

For cluster c and member m the 11-d vector q_m holds (10 classes + background):
  present with label l and calibrated score p -> q_m[l] = p, q_m[bg] = 1 - p
  absent                                       -> q_m = pure background
With qbar = sum_m w_m q_m (uniform w = 1/N by default) and H = Shannon entropy (nats):

  total_c = H(qbar)                     predictive ("total") entropy
  alea_c  = sum_m w_m H(q_m)            expected entropy
  jsd_c   = total_c - alea_c            generalised Jensen-Shannon = epistemic / BALD-like
  jsd_n   = jsd_c / ln N                (or / H(w) for non-uniform weights) in [0, 1]
  loc_c   = score-weighted mean over PRESENT pairs of (1 - IoU) / (1 - iou_thr), clipped to 1
  u_c     = clip(jsd_n + lambda * loc_c * max_m p_m, 0, 1)

Alternatives computed from the same tensors (A: vote entropy, B: pairwise JSD + (1-IoU),
C: coverage / missing) and S_total = H(qbar) / ln 2 (well defined for N = 1).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .. import BACKGROUND, NUM_CLASSES
from ..data.predictions import ImageDets
from ..utils.boxes import iou_matrix

K = NUM_CLASSES + 1  # outcomes incl. background
LN2 = np.log(2.0)


def entropy(q: np.ndarray, axis: int = -1) -> np.ndarray:
    q = np.clip(q, 0.0, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(q > 0, -q * np.log(q), 0.0)
    return t.sum(axis=axis)


@dataclass
class ClusterTensors:
    """Per-cluster member data. present: (C,N) bool; p: (C,N); label: (C,N); boxes: (C,N,4)."""

    present: np.ndarray
    p: np.ndarray
    label: np.ndarray
    boxes: np.ndarray
    q: np.ndarray  # (C, N, K)


def build_tensors(dets: Sequence[ImageDets], clusters: np.ndarray) -> ClusterTensors:
    C, N = clusters.shape
    present = clusters >= 0
    p = np.zeros((C, N), np.float64)
    label = np.full((C, N), BACKGROUND, np.int64)
    boxes = np.zeros((C, N, 4), np.float64)
    q = np.zeros((C, N, K), np.float64)
    q[..., BACKGROUND] = 1.0
    for m in range(N):
        rows = np.flatnonzero(present[:, m])
        if len(rows) == 0:
            continue
        idx = clusters[rows, m]
        pm = np.clip(dets[m].scores[idx].astype(np.float64), 0.0, 1.0)
        lm = dets[m].labels[idx]
        p[rows, m] = pm
        label[rows, m] = lm
        boxes[rows, m] = dets[m].boxes[idx]
        q[rows, m, :] = 0.0
        q[rows, m, lm] = pm
        q[rows, m, BACKGROUND] = 1.0 - pm
    return ClusterTensors(present, p, label, boxes, q)


def _weights(N: int, weights: np.ndarray | None) -> tuple[np.ndarray, float]:
    if weights is None:
        w = np.full(N, 1.0 / N)
    else:
        w = np.asarray(weights, np.float64)
        w = w / w.sum()
    norm = float(entropy(w)) if N > 1 else 1.0  # equals ln N for uniform weights
    return w, (norm if norm > 0 else 1.0)


def jsd_terms(t: ClusterTensors, weights: np.ndarray | None = None) -> dict[str, np.ndarray]:
    N = t.q.shape[1]
    w, norm = _weights(N, weights)
    qbar = np.einsum("n,cnk->ck", w, t.q)
    total = entropy(qbar)
    alea = np.einsum("n,cn->c", w, entropy(t.q))
    jsd = np.clip(total - alea, 0.0, None)
    jsd_n = jsd / norm if N > 1 else np.zeros_like(jsd)
    return {"total": total, "alea": alea, "jsd": jsd, "jsd_n": jsd_n, "qbar": qbar}


def loc_disagreement(t: ClusterTensors, iou_thr: float) -> np.ndarray:
    """Score-weighted mean pairwise (1-IoU)/(1-iou_thr) over present members; 0 if < 2 present."""
    C, N = t.present.shape
    out = np.zeros(C)
    if N < 2:
        return out
    for c in np.flatnonzero(t.present.sum(1) >= 2):
        ms = np.flatnonzero(t.present[c])
        iou = iou_matrix(t.boxes[c, ms], t.boxes[c, ms]).astype(np.float64)
        iu = np.triu_indices(len(ms), 1)
        d = np.clip((1.0 - iou[iu]) / max(1.0 - iou_thr, 1e-6), 0.0, 1.0)
        wgt = t.p[c, ms][iu[0]] * t.p[c, ms][iu[1]]
        out[c] = float((wgt * d).sum() / wgt.sum()) if wgt.sum() > 0 else float(d.mean())
    return out


def s_cmt_clusters(t: ClusterTensors, iou_thr: float = 0.55, lam: float = 0.5,
                   weights: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Main score u_c plus its components (all per cluster)."""
    j = jsd_terms(t, weights)
    loc = loc_disagreement(t, iou_thr)
    pmax = t.p.max(axis=1) if t.p.size else np.zeros(0)
    loc_term = lam * loc * pmax
    u = np.clip(j["jsd_n"] + loc_term, 0.0, 1.0)
    return {"u": u, "jsd_n": j["jsd_n"], "loc": loc, "loc_term": loc_term,
            "total": j["total"], "s_total": j["total"] / LN2, "alea": j["alea"]}


# ----------------------------------------------------------------- alternatives
def vote_entropy(t: ClusterTensors, tau: Sequence[float]) -> np.ndarray:
    """A: hard votes v_m = label if p_m >= tau_m else 'none'; entropy of vote shares / ln N."""
    C, N = t.present.shape
    if N < 2 or C == 0:
        return np.zeros(C)
    votes = np.where(t.present & (t.p >= np.asarray(tau)[None, :]), t.label, BACKGROUND)
    counts = np.zeros((C, K))
    for m in range(N):
        counts[np.arange(C), votes[:, m]] += 1
    return entropy(counts / N) / np.log(N)


def _js2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    m = 0.5 * (a + b)
    return entropy(m) - 0.5 * (entropy(a) + entropy(b))


def pairwise_jsd_iou(t: ClusterTensors) -> np.ndarray:
    """B: mean over member pairs of [JS(q_i,q_j)/ln2 + loc_ij] / 2, loc_ij = 1-IoU (1 if one absent)."""
    C, N = t.present.shape
    if N < 2 or C == 0:
        return np.zeros(C)
    acc = np.zeros(C)
    pairs = 0
    for i in range(N):
        for j in range(i + 1, N):
            js = _js2(t.q[:, i], t.q[:, j]) / LN2
            both = t.present[:, i] & t.present[:, j]
            one = t.present[:, i] ^ t.present[:, j]
            loc = np.zeros(C)
            if both.any():
                bi, bj = t.boxes[both, i], t.boxes[both, j]
                loc[both] = 1.0 - np.array([iou_matrix(bi[k:k + 1], bj[k:k + 1])[0, 0]
                                            for k in range(len(bi))])
            loc[one] = 1.0
            acc += 0.5 * (js + loc)
            pairs += 1
    return acc / pairs


def coverage_missing(t: ClusterTensors, symmetric: bool = False) -> np.ndarray:
    """C: miss = max p * (1 - cov) or, symmetric, max p * 4 cov (1 - cov)."""
    C, N = t.present.shape
    if N < 2 or C == 0:
        return np.zeros(C)
    cov = t.present.mean(axis=1)
    pmax = t.p.max(axis=1)
    return pmax * (4 * cov * (1 - cov) if symmetric else (1 - cov))
