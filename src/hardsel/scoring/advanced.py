"""v3 label-free scoring: class-balanced QBC, virtual rider proxy, TTA consistency, rare richness, and lighting stats."""
from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from .. import NUM_CLASSES
from ..data.predictions import ImageDets
from ..utils.boxes import box_area, iou_matrix
from .aggregate import aggregate
from .clustering import cluster_boxes
from .committee import build_tensors, s_cmt_clusters

PEDESTRIAN_ID = 0
RIDER_ID = 1
MOTORCYCLE_ID = 6
BICYCLE_ID = 7
TRAFFIC_SIGN_ID = 9
SMALL_AREA_PX = 48.0 * 48.0  # 2304 px^2 threshold to boost small/distant objects


def synthesize_rider_boxes(
    d: ImageDets,
    min_person_score: float = 0.25,
    min_bike_score: float = 0.25,
    iou_thr: float = 0.05,
) -> ImageDets:
    """Create label-free virtual ``rider`` detections for COCO-pretrained detectors.

    COCO has ``person``, ``bicycle``, and ``motorcycle`` but no ``rider`` class.
    When a pedestrian box overlaps or sits directly atop a two-wheeler box, we emit a
    virtual ``rider`` detection (using the person box, matching BDD100K convention) with
    score ``sqrt(p_person * p_bike)`` so COCO members participate in ``rider`` voting.
    """
    if len(d) == 0:
        return d

    p_idx = np.flatnonzero((d.labels == PEDESTRIAN_ID) & (d.scores >= min_person_score))
    b_idx = np.flatnonzero(np.isin(d.labels, (MOTORCYCLE_ID, BICYCLE_ID)) & (d.scores >= min_bike_score))
    if len(p_idx) == 0 or len(b_idx) == 0:
        return d

    pb = d.boxes[p_idx]
    bb = d.boxes[b_idx]
    ious = iou_matrix(pb, bb)

    # Vectorised spatial "sitting on top of two-wheeler" check
    px1, py1, px2, py2 = pb[:, 0:1], pb[:, 1:2], pb[:, 2:3], pb[:, 3:4]
    bx1, by1, bx2, by2 = bb[:, 0][None, :], bb[:, 1][None, :], bb[:, 2][None, :], bb[:, 3][None, :]
    x_overlap = np.minimum(px2, bx2) - np.maximum(px1, bx1)
    bh = np.maximum(by2 - by1, 1.0)
    p_cy = 0.5 * (py1 + py2)
    spatial_match = (
        (x_overlap > 0.0)
        & (py2 >= by1 - 0.15 * bh)
        & (py2 <= by2 + 0.10 * bh)
        & (p_cy <= by2)
    )
    valid_pairs = (ious >= iou_thr) | spatial_match
    if not valid_pairs.any():
        return d

    new_boxes: list[np.ndarray] = []
    new_scores: list[float] = []
    for i, pi in enumerate(p_idx):
        matched_b = np.flatnonzero(valid_pairs[i])
        if len(matched_b) == 0:
            continue
        best_j = matched_b[int(np.argmax(d.scores[b_idx[matched_b]]))]
        bi = b_idx[best_j]
        new_boxes.append(d.boxes[pi])
        new_scores.append(float(np.sqrt(max(float(d.scores[pi]), 0.0) * max(float(d.scores[bi]), 0.0))))

    if not new_boxes:
        return d

    r_boxes = np.stack(new_boxes, axis=0).astype(np.float32)
    r_scores = np.asarray(new_scores, dtype=np.float32)
    r_labels = np.full(len(r_scores), RIDER_ID, dtype=np.int64)
    if d.probs is not None:
        r_probs = np.zeros((len(r_scores), d.probs.shape[1]), dtype=np.float32)
        r_probs[:, RIDER_ID] = r_scores
        probs = np.concatenate([d.probs, r_probs], axis=0)
    else:
        probs = None
    return ImageDets(
        boxes=np.concatenate([d.boxes, r_boxes], axis=0),
        scores=np.concatenate([d.scores, r_scores], axis=0),
        labels=np.concatenate([d.labels, r_labels], axis=0),
        probs=probs,
    )


def fit_class_weights(
    member_dets: Mapping[str, Mapping[str, ImageDets]],
    members: Sequence[str],
    score_thr: float = 0.40,
    gamma: float = 0.5,
    w_max: float = 5.0,
) -> np.ndarray:
    """Estimate inverse-frequency class weights ``w_c in [1, w_max]`` purely from predictions on U."""
    counts = np.zeros(NUM_CLASSES, dtype=np.float64)
    for m in members:
        for d in member_dets[m].values():
            if len(d) == 0:
                continue
            keep = d.scores >= score_thr
            if not keep.any():
                continue
            labs = d.labels[keep]
            valid = (labs >= 0) & (labs < NUM_CLASSES)
            if valid.any():
                counts += np.bincount(labs[valid], minlength=NUM_CLASSES)
    max_c = float(counts.max())
    if max_c <= 0.0:
        return np.ones(NUM_CLASSES, dtype=np.float64)
    weights = np.empty(NUM_CLASSES, dtype=np.float64)
    for c in range(NUM_CLASSES):
        if counts[c] > 0.0:
            weights[c] = (max_c / counts[c]) ** gamma
        else:
            weights[c] = w_max
    return np.clip(weights, 1.0, float(w_max))


def _cluster_rep(t) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(rep_label, rep_area)`` from the highest-scoring member in each cluster."""
    C = len(t.p)
    best_m = np.argmax(t.p, axis=1)
    rows = np.arange(C)
    rep_lab = np.clip(t.label[rows, best_m], 0, NUM_CLASSES - 1)
    rep_area = box_area(t.boxes[rows, best_m])
    return rep_lab, rep_area


def score_cb_committee_image(
    dets: Sequence[ImageDets],
    class_weights: np.ndarray,
    iou_thr: float = 0.55,
    lam: float = 0.5,
    topk: int = 8,
    small_boost: float = 1.25,
) -> dict[str, float | int]:
    """Class-balanced & small-object-boosted committee disagreement for one image."""
    clusters = cluster_boxes(dets, iou_thr)
    if len(clusters) == 0:
        return {"s_cb_cmt": 0.0, "s_cmt": 0.0, "n_clusters": 0, "n_small_clusters": 0}
    t = build_tensors(dets, clusters)
    s = s_cmt_clusters(t, iou_thr=iou_thr, lam=lam)
    rep_lab, rep_area = _cluster_rep(t)
    is_small = rep_area < SMALL_AREA_PX
    w_cluster = np.asarray(class_weights, dtype=np.float64)[rep_lab] * np.where(is_small, small_boost, 1.0)
    u_cb = s["u"] * w_cluster
    return {
        "s_cb_cmt": aggregate(u_cb, "topk_mean", k=topk),
        "s_cmt": aggregate(s["u"], "topk_mean", k=topk),
        "n_clusters": int(len(clusters)),
        "n_small_clusters": int(is_small.sum()),
    }


def score_tta_consistency(
    orig: ImageDets,
    hflip: ImageDets,
    class_weights: np.ndarray,
    iou_thr: float = 0.55,
    topk: int = 8,
    min_score: float = 0.25,
) -> float:
    """CALD-style orig vs unflipped-hflip inconsistency weighted by predicted class rarity."""
    o_f = orig.filter(orig.scores >= min_score) if len(orig) else orig
    h_f = hflip.filter(hflip.scores >= min_score) if len(hflip) else hflip
    if len(o_f) == 0 and len(h_f) == 0:
        return 0.0
    clusters = cluster_boxes([o_f, h_f], iou_thr)
    if len(clusters) == 0:
        return 0.0
    t = build_tensors([o_f, h_f], clusters)
    s = s_cmt_clusters(t, iou_thr=iou_thr, lam=0.5)
    rep_lab, _ = _cluster_rep(t)
    one_view = t.present.sum(axis=1) == 1
    pmax = t.p.max(axis=1)
    # Unilateral detections (present in orig xor hflip) receive an explicit miss/hallucination penalty
    instability = s["u"] + np.where(one_view, 0.25 * pmax, 0.0)
    weighted = instability * np.asarray(class_weights, dtype=np.float64)[rep_lab]
    return aggregate(weighted, "topk_mean", k=topk)


def consensus_class_counts(
    dets: Sequence[ImageDets],
    members: Sequence[str],
    iou_thr: float = 0.55,
    common_thr: float = 0.45,
    ov_only_thr: float = 0.35,
    ov_members: set[str] | None = None,
) -> np.ndarray:
    """Count reliable consensus objects per class (0..9) without ground-truth labels."""
    counts = np.zeros(NUM_CLASSES, dtype=np.float32)
    clusters = cluster_boxes(dets, iou_thr)
    if len(clusters) == 0:
        return counts
    t = build_tensors(dets, clusters)
    rep_lab, _ = _cluster_rep(t)
    ov_idx = [i for i, m in enumerate(members) if ov_members and m in ov_members]
    min_votes = min(2, max(1, len(members)))
    n_strong = (t.present & (t.p >= common_thr)).sum(axis=1)
    p_max = t.p.max(axis=1)
    for c in range(len(clusters)):
        cid = int(rep_lab[c])
        keep = (n_strong[c] >= min_votes) or (p_max[c] >= 0.70)
        if not keep and ov_idx and cid in (RIDER_ID, TRAFFIC_SIGN_ID):
            keep = any(bool(t.present[c, mi]) and float(t.p[c, mi]) >= ov_only_thr for mi in ov_idx)
        if keep:
            counts[cid] += 1.0
    return counts


def score_rare_richness(counts: np.ndarray, class_weights: np.ndarray) -> float:
    """Log-damped rare-class richness ``sum_c w_c * log(1 + count_c)``."""
    return float(np.sum(np.asarray(class_weights, dtype=np.float64) * np.log1p(np.asarray(counts, dtype=np.float64))))


def compute_lighting_row(path: str | Path) -> dict[str, float]:
    """Fast grayscale brightness + sharpness (Laplacian variance) statistics for one image."""
    from PIL import Image

    with Image.open(path) as im:
        im.draft("L", (320, 180))
        arr = np.asarray(im.convert("L"), dtype=np.float32)
    mean_luma = float(arr.mean())
    p90_luma = float(np.percentile(arr, 90))
    dark_frac = float((arr < 40.0).mean())
    if arr.shape[0] >= 3 and arr.shape[1] >= 3:
        lap = -4.0 * arr[1:-1, 1:-1] + arr[:-2, 1:-1] + arr[2:, 1:-1] + arr[1:-1, :-2] + arr[1:-1, 2:]
        lap_var = float(lap.var())
    else:
        lap_var = 0.0
    return {
        "mean_luma": mean_luma,
        "p90_luma": p90_luma,
        "dark_frac": dark_frac,
        "laplacian_var": lap_var,
    }


__all__ = [
    "PEDESTRIAN_ID",
    "RIDER_ID",
    "MOTORCYCLE_ID",
    "BICYCLE_ID",
    "TRAFFIC_SIGN_ID",
    "SMALL_AREA_PX",
    "synthesize_rider_boxes",
    "fit_class_weights",
    "score_cb_committee_image",
    "score_tta_consistency",
    "consensus_class_counts",
    "score_rare_richness",
    "compute_lighting_row",
]
