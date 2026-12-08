"""Group-aware stratified project splits (pipeline step 1).

official train -> L0 (seed set for members), R_train (reference detector only), pool (scored)
official val   -> V (calibration / early stopping / thresholds), T (test mAP, out-of-pool check)

Each image is a keyframe of a distinct video, BUT videos of one recording session share the
name prefix (``<prefix>-<suffix>``) and, when the car is stopped, give near-identical keyframes
(found in E0, decision D7). The official train/val split already respects the prefix, so the
project splits must too: images are split by GROUP = connected component of
"same prefix" OR "pHash Hamming distance <= dup_threshold".
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def name_prefix(image_ids) -> pd.Series:
    s = pd.Series(list(image_ids), index=list(image_ids))
    return s.str.split("-").str[0]


def build_groups(image_ids, dup_pairs: pd.DataFrame | None = None, dup_threshold: int = 4) -> pd.Series:
    """Union-find over same-prefix and near-duplicate edges -> Series image_id -> group id (int)."""
    ids = list(image_ids)
    pos = {iid: k for k, iid in enumerate(ids)}
    parent = np.arange(len(ids))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    first: dict[str, int] = {}
    for iid, pre in name_prefix(ids).items():
        k = pos[iid]
        if pre in first:
            union(first[pre], k)
        else:
            first[pre] = k
    if dup_pairs is not None and len(dup_pairs):
        close = dup_pairs[dup_pairs["hamming"] <= dup_threshold]
        for a, b in zip(close["image_a"], close["image_b"]):
            if a in pos and b in pos:
                union(pos[a], pos[b])
    roots = np.array([find(k) for k in range(len(ids))])
    _, gid = np.unique(roots, return_inverse=True)
    return pd.Series(gid, index=ids, name="group")


def group_stratified_take(df: pd.DataFrame, n: int, strata: list[str], groups: pd.Series,
                          rng: np.random.Generator) -> pd.Index:
    """Pick whole groups so that ~n images are taken, proportionally to strata.

    A group's stratum is the stratum of its first image (groups are mostly one session, i.e.
    homogeneous in time of day / weather). Groups are added in random order until each
    stratum's quota is reached (overshoot <= one group).
    """
    if n >= len(df):
        return df.index
    g = groups.reindex(df.index)
    key = df[strata].astype(str).agg("|".join, axis=1)
    gkey = key.groupby(g).first()
    gsize = g.value_counts()
    sizes = key.value_counts()
    quota = sizes / sizes.sum() * n
    picked: list[int] = []
    for k, q in quota.items():
        cand = gkey.index[gkey == k].to_numpy().copy()  # pandas 3 returns read-only arrays
        rng.shuffle(cand)
        total = 0
        for grp in cand:
            if total >= q - 0.5:
                break
            picked.append(grp)
            total += gsize[grp]
    return df.index[g.isin(picked).to_numpy()].sort_values()


def stratified_take(df: pd.DataFrame, n: int, strata: list[str], rng: np.random.Generator) -> pd.Index:
    """Pick ``n`` rows proportionally to strata sizes (largest-remainder rounding)."""
    if n >= len(df):
        return df.index
    key = df[strata].astype(str).agg("|".join, axis=1)
    sizes = key.value_counts()
    quota = sizes / sizes.sum() * n
    alloc = np.floor(quota).astype(int)
    rest = n - alloc.sum()
    if rest:
        order = (quota - alloc).sort_values(ascending=False).index[:rest]
        alloc.loc[order] += 1
    picked = []
    for k, m in alloc.items():
        if m == 0:
            continue
        idx = df.index[key == k].to_numpy()
        picked.append(rng.choice(idx, size=m, replace=False))
    return pd.Index(np.concatenate(picked)).sort_values()


def make_splits(images: pd.DataFrame, cfg: dict, groups: pd.Series | None = None) -> pd.Series:
    """Return a Series image_id -> project split name (L0, R_train, pool, V, T).

    With ``groups`` (from build_groups) whole groups are assigned (recommended); without, the
    split is per image (kept only for comparison / tests).
    """
    rng = np.random.default_rng(cfg.get("seed", 0))
    strata = cfg.get("stratify_by", ["timeofday", "weather"])
    tr = images[images["split"] == "train"].set_index("image_id")
    va = images[images["split"] == "val"].set_index("image_id")
    out = pd.Series(index=images["image_id"].to_numpy(), dtype=object)

    if groups is not None:
        # Groups that already straddle the OFFICIAL train/val split cannot be kept whole:
        # their val images are excluded from V/T so evaluation never sees a near-copy of a
        # training image.
        off = images.set_index("image_id")["split"]
        span = off.groupby(groups.reindex(off.index)).nunique()
        leak_groups = span.index[span > 1]
        leak_val = va.index[groups.reindex(va.index).isin(leak_groups).to_numpy()]
        out[leak_val] = "excluded_leak"
        va = va.drop(index=leak_val)

    def take(df, n):
        if groups is None:
            return stratified_take(df, n, strata, rng)
        return group_stratified_take(df, n, strata, groups, rng)

    ts = cfg["train_source"]
    l0 = take(tr, ts["L0"])
    rest = tr.drop(index=l0)
    rtr = take(rest, ts["R_train"])
    pool = rest.drop(index=rtr)
    if cfg.get("pool_max"):
        pool = pool.loc[take(pool, cfg["pool_max"])]
    out[l0] = "L0"
    out[rtr] = "R_train"
    out[pool.index] = "pool"

    vs = cfg["val_source"]
    v = take(va, vs["V"])
    out[v] = "V"
    out[va.drop(index=v).index] = "T"
    return out.dropna().rename("project_split")


def check_disjoint(assign: pd.Series, groups: pd.Series | None = None) -> dict:
    """Each image in exactly one split; no group spans two splits."""
    dup = int(assign.index.duplicated().sum())
    counts = assign.value_counts().to_dict()
    split_groups = 0
    if groups is not None:
        a = assign[assign != "excluded_leak"]
        split_groups = int((a.groupby(groups.reindex(a.index)).nunique() > 1).sum())
    return {"duplicates": dup, "groups_spanning_splits": split_groups, "counts": counts,
            "ok": dup == 0 and split_groups == 0}
