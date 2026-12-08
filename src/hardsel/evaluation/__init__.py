"""Evaluation: box matching, hard-image labels, ranking metrics, bootstrap, Shapley."""
from .matching import MatchResult, f1_optimal_threshold, match_image
from .hard_labels import choose_h_ref, committee_wrong, fn_counts, h_struct
from .metrics import (auprc, auroc, holm, k_values, lift_at_k, ndcg_at_k, normalized_lift,
                      paired_bootstrap_lift, precision_at_k, random_precision_at_k, rank_order,
                      ranking_report, recall_at_k, wilson_ci)
from .shapley import all_subsets, forward_selection, leave_one_out, shapley

__all__ = [
    "MatchResult", "choose_h_ref", "committee_wrong", "fn_counts", "h_struct", "all_subsets", "auprc", "auroc", "f1_optimal_threshold", "forward_selection",
    "holm", "k_values", "leave_one_out", "lift_at_k", "match_image", "ndcg_at_k",
    "normalized_lift", "paired_bootstrap_lift", "precision_at_k", "random_precision_at_k",
    "rank_order", "ranking_report", "recall_at_k", "shapley", "wilson_ci",
]
