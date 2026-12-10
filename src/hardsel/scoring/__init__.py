"""Scoring: box clustering, score calibration, committee disagreement and single-model baselines."""
from .aggregate import aggregate
from .advanced import (
    compute_lighting_row,
    consensus_class_counts,
    fit_class_weights,
    score_cb_committee_image,
    score_rare_richness,
    score_tta_consistency,
    synthesize_rider_boxes,
)
from .calibration import Calibrator, fit_temperature
from .clustering import cluster_boxes
from .committee import build_tensors, coverage_missing, entropy, jsd_terms, pairwise_jsd_iou, \
    s_cmt_clusters, vote_entropy
from .image import score_image, score_pool, score_single
from .single import binary_entropy, box_count, margin_max, topk_entropy

__all__ = [
    "Calibrator", "aggregate", "cluster_boxes", "fit_temperature", "binary_entropy", "box_count", "build_tensors",
    "coverage_missing", "entropy", "jsd_terms", "margin_max", "pairwise_jsd_iou", "s_cmt_clusters",
    "score_image", "score_pool", "score_single", "topk_entropy", "vote_entropy",
    "compute_lighting_row", "consensus_class_counts", "fit_class_weights", "score_cb_committee_image",
    "score_rare_richness", "score_tta_consistency", "synthesize_rider_boxes",
]
