"""Ranking metrics for "hard images in top-K vs random" (research/docs/references/tuan-04.md, metrics section).

Tier 1: precision@K, recall@K, lift@K = precision@K / p, normalized lift, random reference.
Tier 2: AUROC, AUPRC (also reported as AP / p), NDCG@K.
Statistics: Wilson CI, paired bootstrap of image indices (shared across methods), Holm.
Ties in scores are broken randomly but reproducibly (seeded) -- never by image order.
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
from scipy import stats


def rank_order(scores: np.ndarray, seed: int = 0) -> np.ndarray:
    """Indices sorted by descending score with seeded random tie-breaking."""
    rng = np.random.default_rng(seed)
    jitter = rng.random(len(scores))
    return np.lexsort((jitter, -np.asarray(scores, np.float64)))


def precision_at_k(scores, hard, k: int, seed: int = 0) -> float:
    hard = np.asarray(hard, bool)
    return float(hard[rank_order(scores, seed)[:k]].mean())


def recall_at_k(scores, hard, k: int, seed: int = 0) -> float:
    hard = np.asarray(hard, bool)
    return float(hard[rank_order(scores, seed)[:k]].sum() / max(hard.sum(), 1))


def lift_at_k(scores, hard, k: int, seed: int = 0) -> float:
    p = float(np.mean(hard))
    return precision_at_k(scores, hard, k, seed) / p if p > 0 else float("nan")


def normalized_lift(scores, hard, k: int, seed: int = 0) -> float:
    """(precision@K - p) / (min(1, P/K) - p): share of the achievable gap closed (oracle = 1)."""
    hard = np.asarray(hard, bool)
    p, P = hard.mean(), hard.sum()
    ceil = min(1.0, P / k)
    return float((precision_at_k(scores, hard, k, seed) - p) / (ceil - p)) if ceil > p else float("nan")


def random_precision_at_k(hard, k: int, draws: int = 200, seed: int = 0) -> tuple[float, float]:
    """Mean and sd of precision@K over random selections (the reference with lift = 1)."""
    hard = np.asarray(hard, bool)
    rng = np.random.default_rng(seed)
    vals = [hard[rng.choice(len(hard), size=k, replace=False)].mean() for _ in range(draws)]
    return float(np.mean(vals)), float(np.std(vals, ddof=1))


def auroc(scores, hard) -> float:
    from sklearn.metrics import roc_auc_score

    hard = np.asarray(hard, bool)
    return float(roc_auc_score(hard, scores)) if 0 < hard.sum() < len(hard) else float("nan")


def auprc(scores, hard) -> float:
    from sklearn.metrics import average_precision_score

    hard = np.asarray(hard, bool)
    return float(average_precision_score(hard, scores)) if hard.any() else float("nan")


def ndcg_at_k(scores, relevance, k: int, seed: int = 0) -> float:
    """NDCG@K with graded relevance (e.g. #FN or 1 - F1 per image)."""
    rel = np.asarray(relevance, np.float64)
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = (rel[rank_order(scores, seed)[:k]] * disc[: min(k, len(rel))]).sum()
    idcg = (np.sort(rel)[::-1][:k] * disc[: min(k, len(rel))]).sum()
    return float(dcg / idcg) if idcg > 0 else float("nan")


def wilson_ci(successes: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    z = stats.norm.ppf(1 - alpha / 2)
    ph = successes / n
    den = 1 + z**2 / n
    centre = (ph + z**2 / (2 * n)) / den
    half = z * np.sqrt(ph * (1 - ph) / n + z**2 / (4 * n**2)) / den
    return float(centre - half), float(centre + half)


def k_values(n_pool: int, ks: Sequence[int], fracs: Sequence[float]) -> list[int]:
    out = {k for k in ks if k <= n_pool} | {max(1, int(round(f * n_pool))) for f in fracs}
    return sorted(out)


def ranking_report(scores, hard, ks: Sequence[int], relevance=None, seed: int = 0,
                   random_draws: int = 200) -> dict:
    """All tier-1/2 metrics of one score against one hard-label vector."""
    hard = np.asarray(hard, bool)
    out = {"p": float(hard.mean()), "n": int(len(hard)), "n_hard": int(hard.sum()),
           "auroc": auroc(scores, hard), "auprc": auprc(scores, hard)}
    out["ap_over_p"] = out["auprc"] / out["p"] if out["p"] > 0 else float("nan")
    for k in ks:
        prec = precision_at_k(scores, hard, k, seed)
        lo, hi = wilson_ci(int(round(prec * k)), k)
        rmean, rsd = random_precision_at_k(hard, k, random_draws, seed)
        out.update({
            f"precision@{k}": prec, f"precision@{k}_ci": [lo, hi],
            f"recall@{k}": recall_at_k(scores, hard, k, seed),
            f"lift@{k}": prec / out["p"] if out["p"] > 0 else float("nan"),
            f"nlift@{k}": normalized_lift(scores, hard, k, seed),
            f"random_precision@{k}": [rmean, rsd],
        })
        if relevance is not None:
            out[f"ndcg@{k}"] = ndcg_at_k(scores, relevance, k, seed)
    return out


def paired_bootstrap_lift(score_table: Mapping[str, np.ndarray], hard, k_frac: float,
                          n_boot: int = 1000, seed: int = 0) -> dict[str, np.ndarray]:
    """Bootstrap lift@(k_frac * n) for several methods using the SAME resampled image indices.

    Resampling numerator and denominator jointly; returns {method: array of n_boot lifts}.
    """
    hard = np.asarray(hard, bool)
    n = len(hard)
    k = max(1, int(round(k_frac * n)))
    rng = np.random.default_rng(seed)
    out = {m: np.empty(n_boot) for m in score_table}
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        h = hard[idx]
        p = h.mean()
        for m, s in score_table.items():
            out[m][b] = precision_at_k(np.asarray(s)[idx], h, k, seed + b) / p if p > 0 else np.nan
    return out


def holm(pvalues: Mapping[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values."""
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(items)
    adj, running = {}, 0.0
    for i, (name, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        adj[name] = running
    return adj
