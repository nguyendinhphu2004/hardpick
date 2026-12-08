"""Torch helpers shared by adapters: image loading, the batched prediction loop, COCO evaluation.

Imported only inside the detector venvs (.venvs/rfdetr, .venvs/torchvision) or on Kaggle/Colab.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.io import ImageReadMode, decode_image

from ..data.predictions import PredictionCache
from .common import check_probs_shape, clip_boxes, unflip_boxes


class ImageFiles(Dataset):
    """(image_id, uint8 CHW tensor) for a list of files; view='hflip' flips horizontally."""

    def __init__(self, ids: list[str], files: list[Path], view: str = "orig"):
        self.ids, self.files, self.view = ids, files, view

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int):
        img = decode_image(str(self.files[i]), mode=ImageReadMode.RGB)
        if self.view == "hflip":
            img = img.flip(-1)
        return self.ids[i], img


def _collate(batch):
    ids, imgs = zip(*batch)
    return list(ids), list(imgs)


def predict_to_cache(predict_batch: Callable[[list[torch.Tensor]], list[dict]], ids: list[str],
                     files: list[Path], meta: dict, view: str = "orig", batch_size: int = 4,
                     workers: int = 2, log=None, log_every: int = 200) -> tuple[PredictionCache, dict]:
    """Run ``predict_batch`` over all images and build the unified cache (boxes in the original frame).

    Returns the cache and timing stats (images/s, ms/img, peak VRAM) for the run log.
    """
    dl = DataLoader(ImageFiles(ids, files, view), batch_size=batch_size, num_workers=workers,
                    collate_fn=_collate, pin_memory=torch.cuda.is_available(),
                    persistent_workers=workers > 0)
    records, n_done = [], 0
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    t_model = 0.0
    for bids, imgs in dl:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        tm = time.time()
        outs = predict_batch(imgs)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_model += time.time() - tm
        for iid, o in zip(bids, outs):
            b = o["boxes"]
            if view == "hflip":
                b = unflip_boxes(b)
            check_probs_shape(o.get("probs"))
            records.append({"image_id": iid, "boxes": clip_boxes(b), "scores": o["scores"],
                            "labels": o["labels"], "probs": o.get("probs")})
        n_done += len(bids)
        if log is not None and (n_done // batch_size) % max(1, log_every // batch_size) == 0:
            el = time.time() - t0
            log.info("predicted %d/%d images (%.1f img/s, ETA %.1f min)", n_done, len(ids),
                     n_done / el, (len(ids) - n_done) / max(n_done / el, 1e-9) / 60)
    wall = time.time() - t0
    stats = {"n_images": len(ids), "wall_s": round(wall, 1), "img_per_s": round(len(ids) / wall, 2),
             "model_ms_per_img": round(1000 * t_model / max(len(ids), 1), 1),
             "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)
             if torch.cuda.is_available() else None}
    cache = PredictionCache.from_records(records, {**meta, "view": view}, ids)
    stats["n_dets"] = int(len(cache.df))
    stats["dets_per_img"] = round(len(cache.df) / max(len(ids), 1), 1)
    return cache, stats


def coco_eval(cache: PredictionCache, coco_json: Path, min_score: float = 0.0) -> dict:
    """COCO mAP of a prediction cache against a project COCO file (ids by bdd_name, cats 0..9)."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    import contextlib
    import io

    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(coco_json))
    name2id = {im["bdd_name"]: im["id"] for im in gt.dataset["images"]}
    df = cache.df[cache.df["score"] >= min_score]
    df = df[df["image_id"].isin(name2id)]
    dets = [{"image_id": name2id[r.image_id], "category_id": int(r.label),
             "bbox": [float(r.x1), float(r.y1), float(r.x2 - r.x1), float(r.y2 - r.y1)],
             "score": float(r.score)} for r in df.itertuples()]
    if not dets:
        return {"mAP": 0.0, "AP50": 0.0}
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        dt = gt.loadRes(dets)
        ev = COCOeval(gt, dt, "bbox")
        ev.params.imgIds = sorted({name2id[i] for i in cache.image_ids if i in name2id})
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    s = ev.stats
    out = {"mAP": float(s[0]), "AP50": float(s[1]), "AP75": float(s[2]), "AP_small": float(s[3]),
           "AP_medium": float(s[4]), "AP_large": float(s[5]), "AR100": float(s[8])}
    # per-class AP@[.5:.95]
    prec = ev.eval["precision"]  # T, R, K, A, M
    for k, cid in enumerate(ev.params.catIds):
        p = prec[:, :, k, 0, -1]
        out[f"AP_cls{cid}"] = float(p[p > -1].mean()) if (p > -1).any() else float("nan")
    return out


def save_json(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float), encoding="utf-8")


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


__all__ = ["ImageFiles", "predict_to_cache", "coco_eval", "save_json", "device", "np"]
