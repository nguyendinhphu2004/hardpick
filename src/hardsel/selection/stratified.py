"""v3 label-free stratified hybrid-diversity selection (domain strata + within-stratum rank + hybrid k-means)."""
from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from .select import kmeans


def assign_domain_strata(lighting_df: pd.DataFrame) -> pd.Series:
    """Assign each image to a label-free domain stratum: ``night``, ``adverse_day``, or ``clear_day``.

    Uses zero-shot CLIP probabilities (``clip_p_night``, ``clip_p_adverse``) when available,
    otherwise falls back to a deterministic 2-component GMM on ``[mean_luma, dark_frac]``
    plus a lower-quartile split of daytime brightness for dusk/overcast frames.
    """
    idx = lighting_df.index
    if "clip_p_night" in lighting_df.columns and lighting_df["clip_p_night"].notna().all():
        p_night = lighting_df["clip_p_night"].to_numpy(dtype=np.float64)
        p_adv = (
            lighting_df["clip_p_adverse"].to_numpy(dtype=np.float64)
            if "clip_p_adverse" in lighting_df.columns and lighting_df["clip_p_adverse"].notna().all()
            else np.zeros(len(lighting_df), dtype=np.float64)
        )
        out = np.where(p_night >= 0.50, "night", np.where(p_adv >= 0.45, "adverse_day", "clear_day"))
        return pd.Series(out, index=idx, name="stratum")

    from sklearn.mixture import GaussianMixture

    feats = lighting_df[["mean_luma", "dark_frac"]].to_numpy(dtype=np.float64)
    if len(feats) < 4:
        is_night = lighting_df["mean_luma"].to_numpy(dtype=np.float64) < 75.0
    else:
        gmm = GaussianMixture(n_components=2, random_state=0, n_init=3)
        comp = gmm.fit_predict(feats)
        mean0 = feats[comp == 0, 0].mean() if (comp == 0).any() else np.inf
        mean1 = feats[comp == 1, 0].mean() if (comp == 1).any() else np.inf
        night_comp = 0 if mean0 <= mean1 else 1
        is_night = comp == night_comp

    luma = lighting_df["mean_luma"].to_numpy(dtype=np.float64)
    day_luma = luma[~is_night]
    dusk_thr = float(np.percentile(day_luma, 25)) if len(day_luma) >= 4 else 85.0
    out = np.where(is_night, "night", np.where(luma <= dusk_thr, "adverse_day", "clear_day"))
    return pd.Series(out, index=idx, name="stratum")


def within_stratum_combined_score(
    scores_df: pd.DataFrame,
    strata: pd.Series,
    weights: tuple[float, float, float] = (0.45, 0.25, 0.30),
    lighting_df: pd.DataFrame | None = None,
) -> pd.Series:
    """Percentile-rank normalize active signals ``(s_cb_cmt, s_tta, s_rare)`` inside each stratum."""
    raw_w = [float(x) for x in weights]
    cols = ("s_cb_cmt", "s_tta", "s_rare")
    active = [
        (c in scores_df.columns and scores_df[c].nunique(dropna=True) > 1)
        for c in cols
    ]
    eff_w = [w if ok else 0.0 for w, ok in zip(raw_w, active)]
    w_sum = sum(eff_w)
    if w_sum > 0.0:
        w_cb, w_tta, w_rare = (w / w_sum for w in eff_w)
    else:
        w_cb, w_tta, w_rare = 0.0, 0.0, 0.0

    s_aligned = strata.reindex(scores_df.index)
    out = pd.Series(0.0, index=scores_df.index, dtype=np.float64)

    for s_name in s_aligned.unique():
        mask = s_aligned == s_name
        sub = scores_df.loc[mask]
        if w_sum <= 0.0:
            out.loc[mask] = 0.5
            continue
        r_cb = sub["s_cb_cmt"].rank(pct=True, method="average") if w_cb > 0.0 else 0.0
        r_tta = sub["s_tta"].rank(pct=True, method="average") if w_tta > 0.0 else 0.0
        r_rare = sub["s_rare"].rank(pct=True, method="average") if w_rare > 0.0 else 0.0
        out.loc[mask] = w_cb * r_cb + w_tta * r_tta + w_rare * r_rare

    # Anti-noise guard: penalize degenerate zero-detection or severely blurred/blank frames
    bad = pd.Series(False, index=scores_df.index)
    if "total_pred_dets" in scores_df.columns:
        bad |= scores_df["total_pred_dets"] <= 0
    if lighting_df is not None and "laplacian_var" in lighting_df.columns:
        lap = lighting_df.reindex(scores_df.index)["laplacian_var"].fillna(100.0)
        bad |= lap < 5.0
    out.loc[bad] = out.loc[bad] * 0.05
    return out


def _l2_normalise(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return np.divide(x, np.maximum(norms, 1e-8), out=np.zeros_like(x), where=norms > 0)


def build_hybrid_embeddings(emb: np.ndarray, pred_counts: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Concatenate L2-normalised visual embedding with scaled L2-normalised ``log1p(pred_counts)``."""
    v = _l2_normalise(emb)
    if alpha <= 0.0 or pred_counts.shape[1] == 0:
        return v
    c = _l2_normalise(np.log1p(np.clip(np.asarray(pred_counts, dtype=np.float32), 0.0, None)))
    return _l2_normalise(np.concatenate([v, float(alpha) * c], axis=1))


def _kmeans_auto(x: np.ndarray, k: int, seed: int = 0, iters: int = 30) -> np.ndarray:
    n = len(x)
    if k >= n:
        return np.arange(n, dtype=np.int64)
    try:
        import torch

        if torch.cuda.is_available() or n <= 4096:
            lab, _, _ = kmeans(x, k, seed=seed, iters=iters)
            return lab
    except ImportError:
        pass
    from sklearn.cluster import MiniBatchKMeans

    km = MiniBatchKMeans(n_clusters=k, random_state=seed, n_init=3, max_iter=iters, batch_size=min(4096, n))
    return km.fit_predict(x).astype(np.int64)


def _stratum_budgets(strata: pd.Series, budget: int, night_target: float | None) -> dict[str, int]:
    counts = strata.value_counts()
    names = sorted(counts.index.tolist())
    if night_target is None or "night" not in counts.index or len(names) == 1:
        raw = {s: budget * float(counts[s]) / float(len(strata)) for s in names}
    else:
        b_night = min(int(round(budget * float(night_target))), int(counts["night"]))
        rem = budget - b_night
        other_names = [s for s in names if s != "night"]
        other_total = float(sum(counts[s] for s in other_names))
        raw = {"night": float(b_night)}
        for s in other_names:
            raw[s] = rem * float(counts[s]) / max(other_total, 1.0)

    alloc = {s: min(int(math.floor(raw[s])), int(counts[s])) for s in names}
    deficit = budget - sum(alloc.values())
    if deficit > 0:
        # Largest-remainder allocation respecting available counts
        order = sorted(names, key=lambda s: (raw[s] - alloc[s], counts[s]), reverse=True)
        for s in order:
            if deficit == 0:
                break
            cap = int(counts[s]) - alloc[s]
            if cap > 0:
                add = min(cap, deficit)
                alloc[s] += add
                deficit -= add
    return alloc


def _filter_available(order: Sequence[str], seen: set[str], neighbours: Mapping[str, set[str]]) -> list[str]:
    out: list[str] = []
    local_seen = set(seen)
    for iid in order:
        if iid in local_seen:
            continue
        if neighbours.get(iid) and (neighbours[iid] & local_seen):
            continue
        out.append(iid)
        local_seen.add(iid)
    return out


def select_cb_strat_div(
    combined_score: pd.Series,
    strata: pd.Series,
    emb: np.ndarray,
    emb_ids: Sequence[str],
    pred_counts: pd.DataFrame,
    budget: int = 10000,
    factor: float = 3.5,
    class_emb_alpha: float = 0.5,
    night_target: float | None = None,
    neighbours: Mapping[str, set[str]] | None = None,
    seed: int = 0,
) -> list[str]:
    """Stratified hybrid-diversity selection across domain strata with cross-stratum near-duplicate exclusion."""
    neighbours = neighbours or {}
    row_of = {iid: r for r, iid in enumerate(emb_ids)}
    strata = strata.reindex(combined_score.index)
    alloc = _stratum_budgets(strata, budget, night_target)

    # Process smallest strata first so rare strata aren't squeezed by cross-stratum dedup
    stratum_order = sorted(alloc.keys(), key=lambda s: alloc[s])
    selected: list[str] = []
    seen: set[str] = set()
    leftovers: list[str] = []

    for s_name in stratum_order:
        b_s = alloc[s_name]
        if b_s <= 0:
            continue
        s_scores = combined_score.loc[strata == s_name].sort_index()
        s_sorted = s_scores.iloc[np.argsort(-s_scores.to_numpy(), kind="stable")].index.tolist()
        avail = _filter_available(s_sorted, seen, neighbours)
        short_len = min(len(avail), max(b_s, int(math.ceil(factor * b_s))))
        short = avail[:short_len]
        leftovers.extend(avail[short_len:])

        if len(short) <= b_s:
            chosen = short
        else:
            idx_rows = [row_of[i] for i in short]
            cnt_mat = pred_counts.reindex(short).to_numpy(dtype=np.float32)
            hyb = build_hybrid_embeddings(emb[idx_rows], cnt_mat, alpha=class_emb_alpha)
            lab = _kmeans_auto(hyb, b_s, seed=seed)

            df = pd.DataFrame({"id": short, "c": lab, "s": combined_score.reindex(short).to_numpy()})
            df = df.sort_values(["s", "id"], ascending=[False, True], kind="stable")
            heads = df.drop_duplicates("c")
            cand_order = heads["id"].tolist() + df.loc[~df["id"].isin(set(heads["id"])), "id"].tolist()
            chosen = cand_order[:b_s]
            leftovers.extend(cand_order[b_s:])

        for iid in chosen:
            if iid in seen or (neighbours.get(iid) and (neighbours[iid] & seen)):
                continue
            selected.append(iid)
            seen.add(iid)
            if len(selected) == budget:
                break

    if len(selected) < budget:
        # Deterministic global backfill sorted by combined_score
        rem_pool = [i for i in combined_score.sort_index().iloc[
            np.argsort(-combined_score.sort_index().to_numpy(), kind="stable")
        ].index.tolist() if i not in seen]
        for iid in rem_pool:
            if neighbours.get(iid) and (neighbours[iid] & seen):
                continue
            selected.append(iid)
            seen.add(iid)
            if len(selected) == budget:
                break

    if len(selected) < budget:
        raise ValueError(f"only {len(selected)} non-duplicate images available for budget {budget}")
    return selected


__all__ = [
    "assign_domain_strata",
    "within_stratum_combined_score",
    "build_hybrid_embeddings",
    "select_cb_strat_div",
]
