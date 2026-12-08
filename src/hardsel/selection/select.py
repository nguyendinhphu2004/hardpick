"""Selectors of docs/PLAN.md section 4. All return a list of B image ids, never two near-duplicates.

Every selector builds a candidate ORDER and hands it to ``dedup_greedy``, which walks the order and skips any
image that is a near-duplicate of one already taken (pairs from data/processed/near_duplicates.parquet).

    select_random    RND      random permutation (seeded)
    select_top       CMT/ENT/CNT  descending score
    select_top_div   CMT-DIV  top-(factor*B) by score -> k-means (K = B) on embeddings -> best score per cluster
    select_div       DIV      k-means (K = B) on all embeddings -> image closest to each centroid (TypiClust-like)
"""
from __future__ import annotations

from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd


# ----------------------------------------------------------------------------- helpers
def dup_neighbours(pairs: pd.DataFrame, max_hamming: int = 4) -> dict[str, set[str]]:
    p = pairs[pairs["hamming"] <= max_hamming]
    nb: dict[str, set[str]] = {}
    for a, b in zip(p["image_a"], p["image_b"]):
        nb.setdefault(a, set()).add(b)
        nb.setdefault(b, set()).add(a)
    return nb


def dedup_greedy(order: Iterable[str], budget: int, neighbours: Mapping[str, set[str]] | None = None) -> list[str]:
    neighbours = neighbours or {}
    taken: list[str] = []
    seen: set[str] = set()
    for i in order:
        if i in seen:
            continue
        if neighbours.get(i) and neighbours[i] & seen:
            continue
        taken.append(i)
        seen.add(i)
        if len(taken) == budget:
            break
    if len(taken) < budget:
        raise ValueError(f"only {len(taken)} images available for budget {budget}")
    return taken


def kmeans(x: np.ndarray, k: int, seed: int = 0, iters: int = 30, chunk: int = 8192):
    """k-means++ init + Lloyd on cosine-normalised rows (torch, GPU if available). Returns (labels, centers, d2)."""
    import torch

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    g = torch.Generator(device=dev).manual_seed(seed)
    X = torch.as_tensor(np.asarray(x, np.float32), device=dev)
    n = X.shape[0]
    if k > n:
        raise ValueError(f"k={k} > n={n}")
    sq = (X * X).sum(1)

    def d2_to(c: torch.Tensor) -> torch.Tensor:  # (n,) squared distance to one center
        return (sq - 2 * X @ c + (c * c).sum()).clamp_min_(0)

    centers = torch.empty((k, X.shape[1]), device=dev)
    first = torch.randint(n, (1,), generator=g, device=dev).item()
    centers[0] = X[first]
    best = d2_to(centers[0])
    for j in range(1, k):  # k-means++ (D^2 sampling)
        idx = torch.multinomial(best / best.sum(), 1, generator=g).item() if best.sum() > 0 else \
            torch.randint(n, (1,), generator=g, device=dev).item()
        centers[j] = X[idx]
        best = torch.minimum(best, d2_to(centers[j]))

    def assign(C: torch.Tensor):
        csq = (C * C).sum(1)
        lab = torch.empty(n, dtype=torch.long, device=dev)
        dist = torch.empty(n, device=dev)
        for s in range(0, n, chunk):
            D = sq[s:s + chunk, None] - 2 * X[s:s + chunk] @ C.T + csq[None]
            dist[s:s + chunk], lab[s:s + chunk] = D.min(1)
        return lab, dist.clamp_min_(0)

    lab, dist = assign(centers)
    for _ in range(iters):
        sums = torch.zeros_like(centers).index_add_(0, lab, X)
        cnt = torch.bincount(lab, minlength=k).float()
        nonempty = cnt > 0
        centers[nonempty] = sums[nonempty] / cnt[nonempty, None]
        new_lab, dist = assign(centers)
        if torch.equal(new_lab, lab):
            break
        lab = new_lab
    return lab.cpu().numpy(), centers.cpu().numpy(), dist.cpu().numpy()


# ----------------------------------------------------------------------------- selectors
def select_random(ids: Sequence[str], budget: int, seed: int, neighbours=None) -> list[str]:
    order = np.random.default_rng(seed).permutation(np.asarray(sorted(ids)))
    return dedup_greedy(order.tolist(), budget, neighbours)


def _desc(scores: pd.Series) -> list[str]:
    s = scores.sort_index()  # deterministic tie-break by id
    return s.iloc[np.argsort(-s.to_numpy(), kind="stable")].index.tolist()


def select_top(scores: pd.Series, budget: int, neighbours=None) -> list[str]:
    return dedup_greedy(_desc(scores), budget, neighbours)


def select_cluster_best(cand: Sequence[str], labels: np.ndarray, scores: pd.Series, budget: int,
                        neighbours=None) -> list[str]:
    """Best-scoring image of every cluster (clusters ordered by that score), then the rest by score."""
    df = pd.DataFrame({"id": list(cand), "c": labels, "s": scores.reindex(list(cand)).to_numpy()})
    df = df.sort_values(["s", "id"], ascending=[False, True], kind="stable")
    heads = df.drop_duplicates("c")
    order = heads["id"].tolist() + df.loc[~df["id"].isin(set(heads["id"])), "id"].tolist()
    return dedup_greedy(order, budget, neighbours)


def select_top_div(scores: pd.Series, emb: np.ndarray, emb_ids: Sequence[str], budget: int, factor: int = 2,
                   seed: int = 0, neighbours=None) -> list[str]:
    short = dedup_greedy(_desc(scores), factor * budget, neighbours)
    row = {i: r for r, i in enumerate(emb_ids)}
    lab, _, _ = kmeans(emb[[row[i] for i in short]], budget, seed=seed)
    return select_cluster_best(short, lab, scores, budget, neighbours)


def select_div(emb: np.ndarray, emb_ids: Sequence[str], budget: int, seed: int = 0, neighbours=None) -> list[str]:
    lab, _, d2 = kmeans(emb, budget, seed=seed)
    df = pd.DataFrame({"id": list(emb_ids), "c": lab, "d": d2})
    size = df["c"].value_counts()
    df["size"] = df["c"].map(size)
    df = df.sort_values(["d", "id"], kind="stable")
    heads = df.drop_duplicates("c").sort_values(["size", "d"], ascending=[False, True], kind="stable")
    order = heads["id"].tolist() + df.loc[~df["id"].isin(set(heads["id"])), "id"].tolist()
    return dedup_greedy(order, budget, neighbours)


__all__ = ["dup_neighbours", "dedup_greedy", "kmeans", "select_random", "select_top", "select_cluster_best",
           "select_top_div", "select_div"]
