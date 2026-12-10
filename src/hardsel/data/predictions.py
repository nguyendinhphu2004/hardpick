"""Unified prediction cache: the ONLY interface between detector frameworks and scoring.

One parquet file per (member, split, view), e.g.
``outputs/cache/<seed>/rfdetr_m/pool_orig.parquet``. One row per kept detection:

    image_id  str      BDD image name without extension
    x1,y1,x2,y2 float32  absolute pixels in the ORIGINAL 1280x720 frame (fp32: fp16 is too coarse)
    score     float32  raw top-1 class score (before calibration)
    label     int8     class id 0..9 (project taxonomy, see hardsel.CLASSES)
    probs     list<float16>[10] optional per-class scores (sigmoid: independent; softmax: excl. bg)

File-level metadata (parquet schema metadata, key b"hardsel"): JSON with
``member, framework, score_type ('sigmoid'|'softmax'), t_low, top_n, split, view,
checkpoint, created, n_images``. ``n_images`` / the image list matters because images with
zero detections still have to be scored (S = 0) -> the list of all processed image ids is
stored in a sidecar ``<file>.images.txt``.
"""
from __future__ import annotations

import datetime as _dt
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .. import NUM_CLASSES

COLUMNS = ["image_id", "x1", "y1", "x2", "y2", "score", "label"]
_META_KEY = b"hardsel"


@dataclass
class ImageDets:
    """Detections of one member on one image (numpy, ready for clustering)."""

    boxes: np.ndarray            # (n, 4) float32 xyxy
    scores: np.ndarray           # (n,) float32 (calibrated if a calibrator was applied)
    labels: np.ndarray           # (n,) int64
    probs: np.ndarray | None = None  # (n, C) float32 or None

    @staticmethod
    def empty(with_probs: bool = False) -> "ImageDets":
        return ImageDets(np.zeros((0, 4), np.float32), np.zeros(0, np.float32),
                         np.zeros(0, np.int64),
                         np.zeros((0, NUM_CLASSES), np.float32) if with_probs else None)

    def __len__(self) -> int:
        return len(self.scores)

    def filter(self, mask: np.ndarray) -> "ImageDets":
        return ImageDets(self.boxes[mask], self.scores[mask], self.labels[mask],
                         None if self.probs is None else self.probs[mask])


@dataclass
class PredictionCache:
    df: pd.DataFrame
    meta: dict = field(default_factory=dict)
    image_ids: list[str] = field(default_factory=list)

    # ------------------------------------------------------------------ io
    def write(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        df = self.df.copy()
        df["image_id"] = df["image_id"].astype(str)
        for c in ("x1", "y1", "x2", "y2", "score"):
            df[c] = df[c].astype(np.float32)
        df["label"] = df["label"].astype(np.int8)
        table = pa.Table.from_pandas(df, preserve_index=False)
        if "probs" in df.columns:
            probs = pa.array([np.asarray(p, np.float16) for p in df["probs"]],
                             type=pa.list_(pa.float16()))
            table = table.set_column(table.schema.get_field_index("probs"), "probs", probs)
        meta = dict(self.meta)
        meta.setdefault("created", _dt.datetime.now().isoformat(timespec="seconds"))
        meta["n_images"] = len(self.image_ids)
        meta["n_dets"] = int(len(df))
        table = table.replace_schema_metadata({**(table.schema.metadata or {}),
                                               _META_KEY: json.dumps(meta).encode()})
        tmp = path.with_name(path.name + ".part")
        tmp.unlink(missing_ok=True)
        pq.write_table(table, tmp, compression="zstd")
        tmp.replace(path)
        Path(str(path) + ".images.txt").write_text("\n".join(self.image_ids), encoding="utf-8")

    @staticmethod
    def read(path: str | Path) -> "PredictionCache":
        path = Path(path)
        table = pq.read_table(path)
        meta = json.loads((table.schema.metadata or {}).get(_META_KEY, b"{}"))
        df = table.to_pandas()
        side = Path(str(path) + ".images.txt")
        ids = side.read_text(encoding="utf-8").split("\n") if side.exists() else \
            sorted(df["image_id"].unique().tolist())
        ids = [i for i in ids if i]
        return PredictionCache(df=df, meta=meta, image_ids=ids)

    # ------------------------------------------------------------- building
    @staticmethod
    def from_records(records: Iterable[dict], meta: dict, image_ids: list[str]) -> "PredictionCache":
        """records: dicts with image_id, boxes (n,4), scores (n,), labels (n,), optional probs (n,C)."""
        rows = []
        n_degenerate = 0
        for r in records:
            n = len(r["scores"])
            if n == 0:
                continue
            # Zero/negative-area boxes have IoU 0 even with themselves and would break clustering.
            b = np.asarray(r["boxes"], np.float32).reshape(-1, 4)
            ok = (b[:, 2] > b[:, 0]) & (b[:, 3] > b[:, 1])
            if not ok.all():
                n_degenerate += int((~ok).sum())
                r = {**r, "boxes": b[ok], "scores": np.asarray(r["scores"])[ok],
                     "labels": np.asarray(r["labels"])[ok],
                     "probs": None if r.get("probs") is None else np.asarray(r["probs"])[ok]}
                n = int(ok.sum())
                if n == 0:
                    continue
            part = pd.DataFrame({
                "image_id": [r["image_id"]] * n,
                "x1": r["boxes"][:, 0], "y1": r["boxes"][:, 1],
                "x2": r["boxes"][:, 2], "y2": r["boxes"][:, 3],
                "score": r["scores"], "label": r["labels"],
            })
            if r.get("probs") is not None:
                part["probs"] = list(np.asarray(r["probs"], np.float32))
            rows.append(part)
        df = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=COLUMNS)
        meta = {**meta, "n_degenerate_dropped": n_degenerate}
        return PredictionCache(df=df, meta=meta, image_ids=list(image_ids))

    # ------------------------------------------------------------- access
    def by_image(self, t_low: float | None = None) -> dict[str, ImageDets]:
        """Group into {image_id: ImageDets}; every processed image is present (maybe empty)."""
        df = self.df if t_low is None else self.df[self.df["score"] >= t_low]
        has_probs = "probs" in df.columns
        out: dict[str, ImageDets] = {i: ImageDets.empty(has_probs) for i in self.image_ids}
        for iid, g in df.groupby("image_id", sort=False):
            out[iid] = ImageDets(
                boxes=g[["x1", "y1", "x2", "y2"]].to_numpy(np.float32),
                scores=g["score"].to_numpy(np.float32),
                labels=g["label"].to_numpy(np.int64),
                probs=np.stack(g["probs"].to_numpy()).astype(np.float32) if has_probs else None,
            )
        return out
