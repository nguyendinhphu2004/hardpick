"""Definitions of "hard" images (research/docs/references/tuan-04.md, "Định nghĩa ca khó").

H_ref   (primary)  reference detector R (outside the committee, trained on R_train) misses >= 1
                   valid GT at its F1-optimal threshold. Ladder if base rate p > 20%:
                   >=1 FN -> >=2 FN -> top decile of FN. Rule fixed in research/docs/preregistration.md.
H_struct (secondary, model-free)  rare class present / night + bad weather / densest decile.
W_i, H_any, H_maj, H_all (E2b)   number of committee members that miss >= 1 valid GT.
GT is used here only, never by the selector.
"""
from __future__ import annotations

import math
from typing import Mapping

import numpy as np
import pandas as pd

from ..data.predictions import ImageDets
from .matching import match_image


def fn_counts(dets: Mapping[str, ImageDets], gt: Mapping[str, dict], tau: float,
              iou_thr: float = 0.5) -> pd.DataFrame:
    """Per image: #FN (valid GT missed), #FP, #valid GT, image-level F1 at threshold tau.

    gt[image_id] = {"boxes": (n,4), "labels": (n,), "valid": (n,) bool}
    """
    rows = []
    for iid, g in gt.items():
        d = dets.get(iid) or ImageDets.empty()
        r = match_image(d, g["boxes"], g["labels"], g.get("valid"), iou_thr, tau)
        n_valid = int(np.asarray(g.get("valid", np.ones(len(g["labels"]), bool))).sum())
        tp = int(r.pred_tp.sum())
        n_pred = int((d.scores >= tau).sum()) if len(d) else 0
        prec = tp / n_pred if n_pred else 1.0
        rec = tp / len(g["labels"]) if len(g["labels"]) else 1.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        rows.append({"image_id": iid, "fn": r.n_fn, "fp": r.n_fp, "n_gt_valid": n_valid, "f1": f1})
    return pd.DataFrame(rows).set_index("image_id")


def committee_wrong(fn_by_member: Mapping[str, pd.Series], min_fn: int = 1) -> pd.DataFrame:
    """wrong_m = [e_m >= min_fn]; W = sum_m wrong_m; H_any / H_maj / H_all."""
    df = pd.DataFrame({f"wrong@{m}": (s >= min_fn) for m, s in fn_by_member.items()})
    n = df.shape[1]
    df["W"] = df.sum(axis=1).astype(int)
    df["H_any"] = df["W"] >= 1
    df["H_maj"] = df["W"] >= math.ceil(n / 2)
    df["H_all"] = df["W"] == n
    return df


def choose_h_ref(fn_ref: pd.Series, max_p: float = 0.20) -> tuple[pd.Series, str, float]:
    """Apply the pre-registered ladder; return (label, rule, base rate)."""
    ladder = [(">=1FN", fn_ref >= 1), (">=2FN", fn_ref >= 2)]
    for name, lab in ladder:
        if lab.mean() <= max_p:
            return lab.rename("H_ref"), name, float(lab.mean())
    q = fn_ref.quantile(0.9)
    lab = (fn_ref > q) if (fn_ref > q).mean() > 0 else (fn_ref >= q)
    return lab.rename("H_ref"), f"top-decile FN (>{q:g})", float(lab.mean())


def h_struct(attrs: pd.DataFrame, rare_classes=("rider", "motorcycle", "bicycle", "train"),
             bad_weather=("rainy", "snowy", "foggy"), dense_quantile: float = 0.9) -> pd.DataFrame:
    """attrs: index image_id, columns timeofday, weather, n_gt, and count_<class> per class."""
    out = pd.DataFrame(index=attrs.index)
    rare_cols = [f"count_{c}" for c in rare_classes if f"count_{c}" in attrs]
    out["rare_class"] = attrs[rare_cols].sum(axis=1) > 0 if rare_cols else False
    out["night_bad_weather"] = (attrs["timeofday"] == "night") & attrs["weather"].isin(bad_weather)
    out["dense"] = attrs["n_gt"] >= attrs["n_gt"].quantile(dense_quantile)
    out["H_struct"] = out.any(axis=1)
    return out
