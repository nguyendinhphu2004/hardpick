"""Parse BDD100K labels into two flat tables (the project's single source of truth for GT).

images table (one row per image):
    image_id, split (official: train/val), file (relative to images root, e.g. train/<id>.jpg),
    weather, scene, timeofday, n_gt, n_gt_valid, n_small, n_occluded, count_<class> (10 columns)
boxes table (one row per GT box of the 10 detection classes):
    image_id, x1, y1, x2, y2 (float32, pixels), label (int8 0..9), area, valid, occluded, truncated,
    traffic_light_color

Supports the official 2018 per-image JSON (labels/100k/<split>/<id>.json, decision D6). Lane/area
polygons are ignored. Category names are mapped through configs/data.yaml:name_map.
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

from .. import CLASSES

CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}


def _parse_file(args: tuple[str, str, dict, float]) -> tuple[dict, list[dict]]:
    path, split, name_map, min_area = args
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    iid = d["name"]
    attrs = d.get("attributes", {}) or {}
    objects = d["frames"][0]["objects"] if "frames" in d else d.get("labels", []) or []
    boxes = []
    for o in objects:
        b = o.get("box2d")
        if not b:
            continue
        cat = name_map.get(o["category"], o["category"])
        if cat not in CLASS_TO_ID:
            continue
        oa = o.get("attributes", {}) or {}
        if oa.get("crowd", False):
            continue
        x1, y1, x2, y2 = float(b["x1"]), float(b["y1"]), float(b["x2"]), float(b["y2"])
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        boxes.append({
            "image_id": iid, "x1": x1, "y1": y1, "x2": x2, "y2": y2, "label": CLASS_TO_ID[cat],
            "area": area, "valid": area >= min_area,
            "occluded": bool(oa.get("occluded", False)), "truncated": bool(oa.get("truncated", False)),
            "traffic_light_color": oa.get("trafficLightColor", "none"),
        })
    row = {"image_id": iid, "split": split, "file": f"{split}/{iid}.jpg",
           "weather": attrs.get("weather", "undefined"), "scene": attrs.get("scene", "undefined"),
           "timeofday": attrs.get("timeofday", "undefined"),
           "n_gt": len(boxes), "n_gt_valid": sum(b["valid"] for b in boxes),
           "n_small": sum(not b["valid"] for b in boxes),
           "n_occluded": sum(b["occluded"] for b in boxes)}
    for c, i in CLASS_TO_ID.items():
        row[f"count_{c}"] = sum(b["label"] == i for b in boxes)
    return row, boxes


def parse_bdd2018(labels_root: Path, splits=("train", "val"), name_map: Mapping | None = None,
                  min_area: float = 1024.0, workers: int = 6) -> tuple[pd.DataFrame, pd.DataFrame]:
    name_map = {k: v for k, v in (name_map or {}).items()}
    # null in YAML = drop -> map to a name that is not a class
    name_map = {k: (v if v is not None else "__drop__") for k, v in name_map.items()}
    jobs = [(str(p), s, name_map, min_area) for s in splits
            for p in sorted((Path(labels_root) / s).glob("*.json"))]
    rows, boxes = [], []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r, b in ex.map(_parse_file, jobs, chunksize=256):
            rows.append(r)
            boxes.extend(b)
    images = pd.DataFrame(rows).sort_values("image_id").reset_index(drop=True)
    bx = pd.DataFrame(boxes)
    for c in ("x1", "y1", "x2", "y2", "area"):
        bx[c] = bx[c].astype(np.float32)
    bx["label"] = bx["label"].astype(np.int8)
    return images, bx


def gt_dict(boxes: pd.DataFrame, image_ids=None) -> dict[str, dict]:
    """{image_id: {"boxes": (n,4), "labels": (n,), "valid": (n,)}} for hardsel.evaluation / evaluation."""
    out: dict[str, dict] = {}
    if image_ids is not None:
        keep = set(image_ids)
        boxes = boxes[boxes["image_id"].isin(keep)]
    for iid, g in boxes.groupby("image_id", sort=False):
        out[iid] = {"boxes": g[["x1", "y1", "x2", "y2"]].to_numpy(np.float32),
                    "labels": g["label"].to_numpy(np.int64), "valid": g["valid"].to_numpy(bool)}
    if image_ids is not None:
        empty = {"boxes": np.zeros((0, 4), np.float32), "labels": np.zeros(0, np.int64),
                 "valid": np.zeros(0, bool)}
        for iid in image_ids:
            out.setdefault(iid, empty)
    return out
