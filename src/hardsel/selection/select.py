"""Selectors of research/docs/PLAN.md section 4. All return a list of B image ids, never two near-duplicates.

Every selector builds a candidate ORDER and hands it to ``dedup_greedy``, which walks the order and skips any
image that is a near-duplicate of one already taken (pairs from research/data/processed/near_duplicates.parquet).

    select_random    RND      random permutation (seeded)
    select_top       CMT/ENT/CNT  descending score
    select_top_div   CMT-DIV  top-(factor*B) by score -> k-means (K = B) on embeddings -> best score per cluster
    select_div       DIV      k-means (K = B) on all embeddings -> image closest to each centroid (TypiClust-like)
    select_div_e     DIV-E    (exploratory, PLAN section 13) DIV with e-means (Meta FAIR, spherical) instead of Lloyd
    select_div_cmt   DIV-CMT  (exploratory, PLAN section 12) k-means (K_c) on ALL embeddings -> trim the farthest
                              images of each cluster -> split the budget over clusters by size^(1-a) * mean_score^a ->
                              top score inside every cluster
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

    from .. import device as DV

    dev = DV.pick()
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
    return select_closest_per_cluster(emb_ids, lab, d2, budget, neighbours)


def select_div_e(emb: np.ndarray, emb_ids: Sequence[str], budget: int, seed: int = 0, neighbours=None,
                 spherical: bool = True) -> tuple[list[str], dict]:
    """DIV-E (exploratory, PLAN section 13): DIV with e-means (Meta FAIR) instead of Lloyd k-means.

    Returns the list and the e-means recipe (for the run log)."""
    from .emeans import emeans

    lab, _, d2, recipe = emeans(emb, budget, seed=seed, spherical=spherical)
    return select_closest_per_cluster(emb_ids, lab, d2, budget, neighbours), recipe


def select_closest_per_cluster(emb_ids: Sequence[str], lab: np.ndarray, d2: np.ndarray, budget: int,
                               neighbours=None) -> list[str]:
    """Image closest to its centroid in every cluster (largest clusters first), then the rest by distance."""
    df = pd.DataFrame({"id": list(emb_ids), "c": lab, "d": d2})
    size = df["c"].value_counts()
    df["size"] = df["c"].map(size)
    df = df.sort_values(["d", "id"], kind="stable")
    heads = df.drop_duplicates("c").sort_values(["size", "d"], ascending=[False, True], kind="stable")
    order = heads["id"].tolist() + df.loc[~df["id"].isin(set(heads["id"])), "id"].tolist()
    return dedup_greedy(order, budget, neighbours)


def allocate_budget(sizes: Sequence[int], mean_scores: Sequence[float], budget: int, alpha: float = 0.5) -> np.ndarray:
    """Quota per cluster ~ size^(1-alpha) * mean_score^alpha, largest-remainder rounding, >= 1 per non-empty
    cluster and never more than the cluster holds. Sums to ``budget`` (requires budget <= sum(sizes))."""
    size = np.asarray(sizes, dtype=np.int64)
    ms = np.clip(np.asarray(mean_scores, dtype=np.float64), 1e-12, None)
    if budget > size.sum():
        raise ValueError(f"budget {budget} > {size.sum()} available images")
    w = np.where(size > 0, size.astype(np.float64) ** (1 - alpha) * ms ** alpha, 0.0)
    q = np.zeros(len(size), dtype=np.int64)
    free = size > 0
    if budget < free.sum():
        raise ValueError("budget smaller than the number of clusters")
    q[free] = 1
    left = budget - q.sum()
    while left > 0:
        open_ = q < size
        raw = np.where(open_, w, 0.0)
        share = raw / raw.sum() * left
        add = np.minimum(np.floor(share).astype(np.int64), size - q)
        q += add
        left -= int(add.sum())
        if left > 0:  # largest remainders among clusters that still have room
            frac = np.where(q < size, share - np.floor(share), -1.0)
            for c in np.argsort(-frac, kind="stable"):
                if left == 0 or frac[c] < 0:
                    break
                q[c] += 1
                left -= 1
    return q


def select_cmt_in_clusters(ids: Sequence[str], labels: np.ndarray, dist: np.ndarray, scores: pd.Series,
                           budget: int, trim: float = 0.02, alpha: float = 0.5, neighbours=None) -> list[str]:
    """Core of DIV-CMT given cluster labels and distances to the own centroid (no torch needed)."""
    neighbours = neighbours or {}
    df = pd.DataFrame({"id": list(ids), "c": np.asarray(labels), "d": np.asarray(dist, dtype=np.float64)})
    df["s"] = scores.reindex(df["id"]).to_numpy()
    if df["s"].isna().any():
        raise ValueError("scores missing for some ids")
    if trim > 0:  # drop the farthest `trim` share of every cluster (keep at least one image)
        rank = df.groupby("c")["d"].rank(method="first", ascending=True)
        n = df["c"].map(df["c"].value_counts())
        keep_n = np.maximum(1, np.ceil(n * (1 - trim))).astype(int)
        df = df[rank <= keep_n]
    df = df.sort_values(["s", "id"], ascending=[False, True], kind="stable")
    g = df.groupby("c", sort=True)
    clusters = list(g.groups.keys())
    sizes = g.size().reindex(clusters).to_numpy()
    means = g["s"].mean().reindex(clusters).to_numpy()
    quota = dict(zip(clusters, allocate_budget(sizes, means, budget, alpha)))
    taken: list[str] = []
    seen: set[str] = set()

    def ok(i: str) -> bool:
        return i not in seen and not (neighbours.get(i) and neighbours[i] & seen)

    # clusters with the largest quota first, then by id: deterministic
    for c in sorted(clusters, key=lambda c: (-quota[c], c)):
        k = 0
        for i in g.get_group(c)["id"]:
            if k == quota[c]:
                break
            if ok(i):
                taken.append(i)
                seen.add(i)
                k += 1
    for i in df["id"]:  # shortfall caused by near-duplicates: fill by global score order
        if len(taken) == budget:
            break
        if ok(i):
            taken.append(i)
            seen.add(i)
    if len(taken) < budget:
        raise ValueError(f"only {len(taken)} images available for budget {budget}")
    return taken


def select_div_cmt(scores: pd.Series, emb: np.ndarray, emb_ids: Sequence[str], budget: int, n_clusters: int = 100,
                   trim: float = 0.02, alpha: float = 0.5, seed: int = 0, neighbours=None) -> list[str]:
    lab, _, d2 = kmeans(emb, n_clusters, seed=seed)
    return select_cmt_in_clusters(emb_ids, lab, d2, scores, budget, trim=trim, alpha=alpha, neighbours=neighbours)


__all__ = ["dup_neighbours", "dedup_greedy", "kmeans", "select_random", "select_top", "select_cluster_best",
           "select_top_div", "select_div", "select_div_e", "select_closest_per_cluster", "allocate_budget", "select_cmt_in_clusters", "select_div_cmt"]
