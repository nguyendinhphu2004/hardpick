"""Greedy per-image matching of predictions to GT (same class, IoU >= thr, by descending score).

Used ONLY at scoring/evaluation time (GT never reaches the selector), for:
  * calibration labels (is a detection a TP?)              -> calibration.temperature
  * per-image FN counts e_m(i) of members and of R         -> labels.hard
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..data.predictions import ImageDets
from ..utils.boxes import iou_matrix


@dataclass
class MatchResult:
    pred_tp: np.ndarray     # (n_pred,) bool
    gt_matched: np.ndarray  # (n_gt,) bool
    n_fn: int               # unmatched VALID GT
    n_fp: int               # unmatched predictions


def match_image(pred: ImageDets, gt_boxes: np.ndarray, gt_labels: np.ndarray,
                gt_valid: np.ndarray | None = None, iou_thr: float = 0.5,
                score_thr: float = 0.0) -> MatchResult:
    keep = pred.scores >= score_thr
    pb, ps, pl = pred.boxes[keep], pred.scores[keep], pred.labels[keep]
    n_gt = len(gt_boxes)
    gt_valid = np.ones(n_gt, bool) if gt_valid is None else gt_valid.astype(bool)
    tp_kept = np.zeros(len(pb), bool)
    matched = np.zeros(n_gt, bool)
    if len(pb) and n_gt:
        iou = iou_matrix(pb, gt_boxes)
        iou[pl[:, None] != gt_labels[None, :]] = -1.0
        for i in np.argsort(-ps, kind="stable"):
            cand = np.where(~matched, iou[i], -1.0)
            j = int(np.argmax(cand))
            if cand[j] >= iou_thr:
                matched[j] = True
                tp_kept[i] = True
    pred_tp = np.zeros(len(pred), bool)
    pred_tp[np.flatnonzero(keep)] = tp_kept
    return MatchResult(pred_tp=pred_tp, gt_matched=matched,
                       n_fn=int((~matched & gt_valid).sum()), n_fp=int((~tp_kept).sum()))


def f1_optimal_threshold(scores: np.ndarray, is_tp: np.ndarray, n_gt: int) -> tuple[float, float]:
    """Threshold maximising F1 over a set of detections (all images pooled). Returns (tau, f1)."""
    if len(scores) == 0 or n_gt == 0:
        return 0.5, 0.0
    order = np.argsort(-scores, kind="stable")
    tp = np.cumsum(is_tp[order])
    k = np.arange(1, len(order) + 1)
    prec, rec = tp / k, tp / n_gt
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0)
    b = int(np.argmax(f1))
    return float(scores[order][b]), float(f1[b])
