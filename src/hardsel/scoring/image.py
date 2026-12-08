"""Image-level scoring: clusters -> every committee score + components, one row per image.

All committee scores share ONE clustering per image (so switching A/B/C/S_cmt is one line), and
are computed for any subset of members (ablation over N = 1..4 reuses the same function).
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from tqdm import tqdm

from ..data.predictions import ImageDets
from .clustering import cluster_boxes
from . import committee as cm
from .aggregate import aggregate
from .single import box_count, margin_max, topk_entropy

DEFAULTS = dict(cluster_iou=0.55, lambda_loc=0.5, aggregation="topk_mean", topk=5,
                noisy_or_cap=0.95, t_low=0.05)


def score_image(dets: Sequence[ImageDets], cfg: Mapping | None = None,
                tau: Sequence[float] | None = None, weights: np.ndarray | None = None) -> dict:
    """Committee scores for one image. ``dets``: one (calibrated, floor-filtered) ImageDets per member."""
    c = {**DEFAULTS, **(cfg or {})}
    agg = lambda v, method=c["aggregation"]: aggregate(v, method, c["topk"], c["noisy_or_cap"])  # noqa: E731
    N = len(dets)
    clusters = cluster_boxes(dets, c["cluster_iou"])
    t = cm.build_tensors(dets, clusters)
    s = cm.s_cmt_clusters(t, c["cluster_iou"], c["lambda_loc"], weights)
    tau = tau if tau is not None else [0.5] * N
    return {
        "n_clusters": int(len(clusters)),
        "s_cmt": agg(s["u"]),
        "s_cmt_jsd": agg(s["jsd_n"]),          # epistemic component
        "s_cmt_loc": agg(s["loc_term"]),       # localisation component
        "s_total": agg(s["s_total"]),          # predictive entropy H(qbar)/ln2 (defined for N=1)
        "alt_a_vote": agg(cm.vote_entropy(t, tau)),
        "alt_b_pairwise": agg(cm.pairwise_jsd_iou(t)),
        "alt_c_missing": agg(cm.coverage_missing(t)),
        "alt_c_sym": agg(cm.coverage_missing(t, symmetric=True)),
    }


def score_single(d: ImageDets, tau: float = 0.5, k: int = 5) -> dict:
    return {"boxcnt": box_count(d, tau), "s1_margin": margin_max(d), "s3_topk_entropy": topk_entropy(d, k)}


def score_pool(member_dets: Mapping[str, Mapping[str, ImageDets]], members: Sequence[str],
               cfg: Mapping | None = None, tau: Mapping[str, float] | None = None,
               progress: bool = True) -> pd.DataFrame:
    """Score every image for the committee ``members`` (subset of member_dets keys).

    member_dets: {member: {image_id: ImageDets}} -- already calibrated and floor-filtered.
    Returns DataFrame indexed by image_id with committee scores and, per member, single-model baselines.
    """
    c = {**DEFAULTS, **(cfg or {})}
    tau = tau or {}
    ids = sorted(set().union(*[member_dets[m].keys() for m in members]))
    rows = []
    for iid in tqdm(ids, disable=not progress, desc=f"score[{'+'.join(members)}]", mininterval=5):
        ds = [member_dets[m].get(iid) or ImageDets.empty() for m in members]
        row = {"image_id": iid, **score_image(ds, c, [tau.get(m, 0.5) for m in members])}
        for m, d in zip(members, ds):
            for k, v in score_single(d, tau.get(m, 0.5), c["topk"]).items():
                row[f"{k}@{m}"] = v
        rows.append(row)
    return pd.DataFrame(rows).set_index("image_id")
