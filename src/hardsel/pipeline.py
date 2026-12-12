"""Shared I/O for the scoring / labelling / evaluation scripts (P4+): caches, calibration, GT.

Everything here only READS the prediction caches written by research/scripts/11_predict.py and the processed
GT tables; nothing calls a detector.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .data.predictions import ImageDets, PredictionCache
from .scoring.calibration import Calibrator
from .data.bdd import gt_dict
from .utils import get_paths


def cache_file(member: str, split: str, view: str, tag: str) -> Path:
    return get_paths()["artifacts"] / "cache" / member / f"{split}_{view}_{tag}.parquet"


def member_tag(exp: dict, member: str) -> str:
    """Cache tag of a member: exp['member_tags'][member] if set, else exp['tag']."""
    return (exp.get("member_tags") or {}).get(member, exp["tag"])


def out_tag(exp: dict) -> str:
    """Suffix of the scores / labels files of an experiment (defaults to the cache tag)."""
    return exp.get("out_tag", exp["tag"])


def short_name(member: str) -> str:
    return {"rfdetr_m": "M1", "frcnn_r50v2": "M2", "yolox_m": "M3", "dfine_m": "M4"}.get(member, member)


def calib_file(calib_dir: str | Path, member: str) -> Path:
    d = Path(calib_dir)
    d = d if d.is_absolute() else get_paths()["root"] / d
    return d / f"{member}.json"


def load_dets(member: str, split: str, view: str, tag: str, calib: Calibrator | None = None,
              t_low: float | None = None) -> tuple[dict[str, ImageDets], dict]:
    """{image_id: ImageDets} for every processed image. Calibration is applied to the scores, then the
    common floor t_low is applied to the CALIBRATED scores (same meaning of "absent" for every member)."""
    c = PredictionCache.read(cache_file(member, split, view, tag))
    by = c.by_image()
    if calib is not None:
        by = {i: calib.apply(d) for i, d in by.items()}
    if t_low is not None:
        by = {i: d.filter(d.scores >= t_low) for i, d in by.items()}
    return by, c.meta


def load_gt(image_ids, exclude_class: int | None = None) -> dict[str, dict]:
    """GT per image (valid = not tiny, see data.bdd). exclude_class: mark that class invalid (D15)."""
    boxes = pd.read_parquet(get_paths()["data_processed"] / "boxes.parquet",
                            columns=["image_id", "x1", "y1", "x2", "y2", "label", "valid"])
    if exclude_class is not None:
        boxes = boxes.assign(valid=boxes["valid"] & (boxes["label"] != exclude_class))
    return gt_dict(boxes, list(image_ids))


def image_table() -> pd.DataFrame:
    return pd.read_parquet(get_paths()["data_processed"] / "images.parquet").set_index("image_id")


__all__ = ["cache_file", "calib_file", "member_tag", "out_tag", "short_name", "image_table", "load_dets", "load_gt", "np"]
