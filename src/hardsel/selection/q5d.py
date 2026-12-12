"""Q5d exploratory selectors (preregistration amendment 2026-12-09, Q5d). No labels are read.

* ``hierarchical_kmeans`` + ``balanced_allocation`` + ``select_div_cmt_h``: hierarchical k-means with balanced top-down
  sampling (Vo et al., arXiv 2405.15613; without their resampling step), top S_cmt inside every leaf cluster.
* ``concepts_per_class`` + ``select_concept_cover``: ConCore-style concept cover + residual concept risk
  (arXiv 2612.10905), with committee disagreement instead of GT misses as concept difficulty.
"""
from __future__ import annotations

import heapq
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from .select import dedup_greedy, kmeans


# ------------------------------------------------------------------ hierarchical k-means + balanced sampling
def hierarchical_kmeans(x: np.ndarray, ks: Sequence[int], seed: int = 0) -> list[np.ndarray]:
    """Level 1 clusters the points into ks[0]; level l clusters the centroids of level l-1 into ks[l].

    Returns, per level, the cluster id of every POINT (labels of level l composed through the lower levels)."""
    out = []
    lab, cen, _ = kmeans(x, ks[0], seed=seed)
    out.append(np.asarray(lab))
    cen = np.asarray(cen, dtype=np.float32)
    for k in ks[1:]:
        lab_c, cen, _ = kmeans(cen, k, seed=seed)
        out.append(np.asarray(lab_c)[out[-1]])
        cen = np.asarray(cen, dtype=np.float32)
    return out


def balanced_split(budget: int, caps: Sequence[int]) -> np.ndarray:
    """Split ``budget`` as evenly as possible over children with capacities ``caps`` (water filling: a child smaller
    than the even share takes everything; the rest is split again). Remainders go to the largest children first."""
    caps = np.asarray(caps, dtype=np.int64)
    q = np.zeros(len(caps), dtype=np.int64)
    left = min(int(budget), int(caps.sum()))
    while left > 0:
        open_ = np.flatnonzero(q < caps)
        share = left // len(open_)
        if share == 0:  # fewer units than open children: one each, largest remaining capacity first (stable)
            for c in open_[np.argsort(-(caps[open_] - q[open_]), kind="stable")][:left]:
                q[c] += 1
            break
        add = np.minimum(share, caps[open_] - q[open_])
        q[open_] += add
        left -= int(add.sum())
    return q


def balanced_allocation(levels: Sequence[np.ndarray], budget: int) -> dict[int, int]:
    """Top-down balanced quota for every LEAF cluster (level-1 id). ``levels`` from ``hierarchical_kmeans``."""
    leaf = levels[0]
    n = len(leaf)
    leaf_size = np.bincount(leaf)
    # tree: parent of a level-l node is its level-(l+1) node; read it from any member point
    paths = np.stack(levels, axis=1)  # (n, L): ids from leaf to top
    L = paths.shape[1]
    nodes = [pd.DataFrame({"node": paths[:, l], "parent": paths[:, l + 1] if l + 1 < L else 0}).drop_duplicates("node")
             for l in range(L)]
    size = [np.bincount(paths[:, l]) for l in range(L)]
    # quotas at the top level: split over all top nodes
    top = nodes[L - 1]["node"].to_numpy()
    q_top = balanced_split(budget, size[L - 1][top])
    cur = dict(zip(top.tolist(), q_top.tolist()))
    for l in range(L - 2, -1, -1):
        nxt: dict[int, int] = {}
        children = nodes[l].groupby("parent")["node"].apply(lambda s: np.sort(s.to_numpy()))
        for p, b in cur.items():
            ch = children.loc[p]
            for c, qc in zip(ch.tolist(), balanced_split(b, size[l][ch]).tolist()):
                nxt[c] = qc
        cur = nxt
    assert sum(cur.values()) == min(budget, n) and all(cur[c] <= leaf_size[c] for c in cur)
    return cur


def select_div_cmt_h(scores: pd.Series, emb: np.ndarray, emb_ids: Sequence[str], budget: int,
                     ks: Sequence[int] = (5000, 500, 50), seed: int = 0, neighbours=None) -> tuple[list[str], dict]:
    neighbours = neighbours or {}
    levels = hierarchical_kmeans(emb, ks, seed=seed)
    quota = balanced_allocation(levels, budget)
    df = pd.DataFrame({"id": list(emb_ids), "c": levels[0], "s": scores.reindex(list(emb_ids)).to_numpy()})
    if df["s"].isna().any():
        raise ValueError("scores missing for some ids")
    df = df.sort_values(["s", "id"], ascending=[False, True], kind="stable")
    taken, seen = [], set()

    def ok(i):
        return i not in seen and not (neighbours.get(i) and neighbours[i] & seen)

    for c, g in df.groupby("c", sort=True):
        k = 0
        for i in g["id"]:
            if k == quota.get(c, 0):
                break
            if ok(i):
                taken.append(i)
                seen.add(i)
                k += 1
    for i in df["id"]:  # near-duplicate shortfall: global S_cmt order
        if len(taken) == budget:
            break
        if ok(i):
            taken.append(i)
            seen.add(i)
    q = np.array(list(quota.values()))
    info = {"leaf_clusters_with_quota": int((q > 0).sum()), "quota_max": int(q.max()),
            "quota_1": int((q == 1).sum()), "singleton_leaves": int((np.bincount(levels[0]) == 1).sum())}
    return taken, info


# ------------------------------------------------------------------ OBJ-CMT: concept cover + residual risk
def concepts_per_class(emb: np.ndarray, cls: np.ndarray, seed: int = 0, k_min: int = 8, k_max: int = 128,
                       div: float = 4.0, min_size: int = 10) -> tuple[np.ndarray, pd.DataFrame]:
    """Spherical k-means inside every pseudo-class, K_c = clip(round(sqrt(n_c)/div), k_min, k_max); clusters with
    < min_size objects are merged into the nearest valid cluster of the same class. Returns global concept ids."""
    out = np.full(len(cls), -1, dtype=np.int64)
    rows, base = [], 0
    for c in np.unique(cls):
        idx = np.flatnonzero(cls == c)
        x = emb[idx].astype(np.float32)
        k = int(np.clip(round(np.sqrt(len(idx)) / div), k_min, k_max))
        k = max(1, min(k, len(idx) // min_size)) if len(idx) >= min_size else 1
        lab, cen, _ = kmeans(x, k, seed=seed)
        lab = np.asarray(lab)
        cen = np.asarray(cen, dtype=np.float32)
        cen /= np.clip(np.linalg.norm(cen, axis=1, keepdims=True), 1e-12, None)
        sz = np.bincount(lab, minlength=k)
        valid = np.flatnonzero(sz >= min_size)
        if len(valid) == 0:
            valid = np.array([int(sz.argmax())])
        small = np.flatnonzero(~np.isin(lab, valid))
        if len(small):  # merge to nearest valid centroid (cosine)
            lab[small] = valid[np.argmax(x[small] @ cen[valid].T, axis=1)]
        remap = {v: base + j for j, v in enumerate(valid.tolist())}
        out[idx] = [remap[v] for v in lab.tolist()]
        rows.append({"class": int(c), "n_objects": len(idx), "k_init": k, "k_valid": len(valid)})
        base += len(valid)
    return out, pd.DataFrame(rows)


def concept_difficulty(concept: np.ndarray, u: np.ndarray) -> np.ndarray:
    """D_u = 1 + percentile rank (0..1] of the mean object disagreement of concept u."""
    if not len(concept):  # no object anywhere in the pool: no concepts
        return np.ones(0)
    m = pd.Series(u).groupby(concept).mean()
    r = m.rank(method="average", pct=True)
    d = np.ones(concept.max() + 1)
    d[m.index.to_numpy()] = 1.0 + r.to_numpy()
    return d


def select_concept_cover(img_concepts: Mapping[str, np.ndarray], D: np.ndarray, budget: int,
                         neighbours=None) -> tuple[list[str], dict]:
    """Stage 1: greedy cover (max sum of D over uncovered concepts) until every concept is in >= 1 image.
    Stage 2: lazy greedy on the residual risk R = sum_u D_u / h_u, gain_i = sum_u a_iu D_u / (h_u (h_u + 1)).
    a_iu = 1 if image i holds concept u. Ties: image id. Images without objects are never picked by the greedy;
    if the budget is not filled, the rest is filled by number of concepts (then id)."""
    neighbours = neighbours or {}
    ids = sorted(img_concepts)
    sets = [np.unique(img_concepts[i]) for i in ids]
    h = np.zeros(len(D), dtype=np.int64)
    taken, seen = [], set()

    def ok(i):
        return i not in seen and not (neighbours.get(i) and neighbours[i] & seen)

    def gain(j):
        u = sets[j]
        hu = h[u]
        if (hu == 0).any():  # stage 1 value: uncovered concepts dominate
            return 1e6 * float(D[u][hu == 0].sum()) + float((D[u][hu > 0] / (hu[hu > 0] * (hu[hu > 0] + 1))).sum())
        return float((D[u] / (hu * (hu + 1))).sum())

    heap = [(-gain(j), ids[j], j) for j in range(len(ids)) if len(sets[j])]
    heapq.heapify(heap)
    n_cover = None
    while heap and len(taken) < budget:
        g, iid, j = heapq.heappop(heap)
        if not ok(iid):
            continue
        fresh = gain(j)
        if heap and fresh < -heap[0][0] - 1e-12:  # stale: push back with the fresh value
            heapq.heappush(heap, (-fresh, iid, j))
            continue
        taken.append(iid)
        seen.add(iid)
        h[sets[j]] += 1
        if n_cover is None and (h > 0).all():
            n_cover = len(taken)
    if len(taken) < budget:
        rest = sorted((i for i in ids if i not in seen), key=lambda i: (-len(img_concepts[i]), i))
        taken = dedup_greedy(taken + rest, budget, neighbours)
    info = {"n_concepts": int(len(D)), "images_for_full_cover": n_cover,
            "concepts_covered": int((h > 0).sum()), "h_min": int(h.min()) if len(h) else 0, "h_median": float(np.median(h)) if len(h) else 0.0}
    return taken, info


__all__ = ["hierarchical_kmeans", "balanced_split", "balanced_allocation", "select_div_cmt_h", "concepts_per_class",
           "concept_difficulty", "select_concept_cover"]
