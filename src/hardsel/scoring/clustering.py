"""Greedy, class-agnostic clustering of boxes across committee members (pipeline step 6).

Algorithm (research/docs/references/tuan-04.md):
  * sort all boxes of all members by score, descending;
  * the highest-scoring free box becomes the cluster seed;
  * every other member contributes AT MOST one box: its highest-scoring free box whose IoU
    with the seed is >= iou_thr;
  * remaining free boxes of a contributing member (or of the seed's member) that overlap the
    seed with the SAME label as that member's representative are absorbed (duplicates);
  * a member without a box in the cluster is "absent".
Only IoU with the seed is used (one precomputed IoU matrix). WBF output is never used here,
because per-member values must be kept.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from ..data.predictions import ImageDets
from ..utils.boxes import iou_matrix


def cluster_boxes(dets: Sequence[ImageDets], iou_thr: float = 0.55) -> np.ndarray:
    """Return an int array (n_clusters, n_members): index into member m's detections or -1."""
    n_members = len(dets)
    sizes = [len(d) for d in dets]
    total = sum(sizes)
    if total == 0:
        return np.zeros((0, n_members), np.int64)

    boxes = np.concatenate([d.boxes for d in dets if len(d)], axis=0)
    scores = np.concatenate([d.scores for d in dets if len(d)])
    labels = np.concatenate([d.labels for d in dets if len(d)])
    member = np.concatenate([np.full(s, m) for m, s in enumerate(sizes) if s])
    local = np.concatenate([np.arange(s) for s in sizes if s])

    iou = iou_matrix(boxes, boxes)
    order = np.argsort(-scores, kind="stable")
    rank = np.empty(total, np.int64)
    rank[order] = np.arange(total)  # lower rank = higher score (stable tie-break)
    free = np.ones(total, bool)
    rows: list[np.ndarray] = []

    for s in order:
        if not free[s]:
            continue
        row = np.full(n_members, -1, np.int64)
        row[member[s]] = local[s]
        free[s] = False
        cand = free & (iou[s] >= iou_thr)
        for m in range(n_members):
            idx = np.flatnonzero(cand & (member == m))
            if m == member[s]:
                rep_label = labels[s]
            else:
                if len(idx) == 0:
                    continue
                pick = idx[np.argmin(rank[idx])]
                row[m] = local[pick]
                free[pick] = False
                rep_label = labels[pick]
                idx = idx[idx != pick]
            dup = idx[labels[idx] == rep_label]
            free[dup] = False
        rows.append(row)
    return np.stack(rows, axis=0)
