"""Framework-independent helpers shared by every detector adapter (no torch import here).

Adapters (``rfdetr_adapter``, ``torchvision_adapter``, later ``yolox``/``dfine``) only have to provide
    train(cfg, data_dir, out_dir, log) -> checkpoint path
    Predictor(cfg, checkpoint).predict_batch(list[np.ndarray HWC uint8]) -> list[dict]
and everything else (image lists, dataset layout, per-query selection, writing the cache) lives here.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .. import NUM_CLASSES
from ..utils import get_paths, load_config, project_root

W, H = 1280, 720


# ------------------------------------------------------------------ config / ids
def read_selection(path: str | Path) -> tuple[list[str], str]:
    """Image ids of a locked selection list + its name; checks the SHA-256 recorded in manifest.json (E4)."""
    import hashlib

    path = Path(path)
    ids = [i for i in path.read_text(encoding="utf-8").split("\n") if i]
    man = json.loads((path.parent / "manifest.json").read_text(encoding="utf-8"))["lists"]
    name = path.stem
    digest = hashlib.sha256("\n".join(ids).encode()).hexdigest()
    if name not in man or man[name]["sha256"] != digest:
        raise ValueError(f"selection {path} does not match its locked SHA-256 in manifest.json")
    return ids, name


def load_model_cfg(path: str | Path, overrides: list[str] | None = None) -> dict:
    cfg = load_config(path, overrides or [])
    cfg.setdefault("predict", {})
    cfg.setdefault("train", {})
    return cfg


def split_image_ids(split: str, limit: int | None = None, seed: int = 0) -> list[str]:
    """Image ids of a project split (research/data/splits/<split>.txt); ``limit`` takes a seeded random subset."""
    ids = (get_paths()["splits"] / f"{split}.txt").read_text(encoding="utf-8").split()
    if limit and limit < len(ids):
        rng = np.random.default_rng(seed)
        ids = sorted(rng.choice(ids, size=limit, replace=False).tolist())
    return ids


def image_paths(ids: list[str]) -> list[Path]:
    """Resolve image ids to files through the official split recorded in assignment.csv."""
    paths = get_paths()
    a = pd.read_csv(paths["splits"] / "assignment.csv", usecols=["image_id", "official_split"])
    off = dict(zip(a["image_id"], a["official_split"]))
    return [paths["images"] / off[i] / f"{i}.jpg" for i in ids]


# ------------------------------------------------------------------ datasets
def subset_coco(coco: dict, ids: list[str] | None) -> dict:
    if ids is None:
        return coco
    keep = set(ids)
    imgs = [im for im in coco["images"] if im["bdd_name"] in keep]
    kid = {im["id"] for im in imgs}
    return {**coco, "images": imgs, "annotations": [a for a in coco["annotations"] if a["image_id"] in kid]}


def coco_with_abs_paths(coco: dict, images_root: Path) -> dict:
    """Absolute file_name: os.path.join / Path('/') then ignore the split folder of the layout."""
    imgs = [{**im, "file_name": str((images_root / im["file_name"]).resolve()).replace("\\", "/")}
            for im in coco["images"]]
    return {**coco, "images": imgs}


def build_roboflow_layout(out_dir: Path, train_split: str, val_split: str,
                          limit_train: int | None = None, limit_val: int | None = None,
                          seed: int = 0, train_ids: list[str] | None = None) -> Path:
    """Write <out_dir>/{train,valid,test}/_annotations.coco.json (no image copies: absolute paths).

    The project COCO files (research/data/processed/coco/<split>.json) stay the single source of truth.
    'test' is a copy of 'valid' because rfdetr evaluates on it at the end of training.
    """
    paths = get_paths()
    out_dir = Path(out_dir)
    for folder, split, lim in (("train", train_split, limit_train), ("valid", val_split, limit_val)):
        coco = json.loads((paths["data_processed"] / "coco" / f"{split}.json").read_text(encoding="utf-8"))
        ids = split_image_ids(split, lim, seed) if lim else None
        if folder == "train" and train_ids is not None:  # v2: a locked selection list (subset of U)
            ids = list(train_ids)
        coco = coco_with_abs_paths(subset_coco(coco, ids), paths["images"])
        if ids is not None and len(coco["images"]) != len(set(ids)):
            raise ValueError(f"{len(set(ids)) - len(coco['images'])} ids of the {folder} list are not in {split}")
        targets = [folder] + (["test"] if folder == "valid" else [])
        for t in targets:
            (out_dir / t).mkdir(parents=True, exist_ok=True)
            (out_dir / t / "_annotations.coco.json").write_text(json.dumps(coco), encoding="utf-8")
    return out_dir


# ------------------------------------------------------------------ outputs
def select_per_query(boxes: np.ndarray, probs: np.ndarray, t_low: float, top_n: int) -> dict:
    """DETR-style outputs -> one detection per query (top-1 class), score >= t_low, best top_n.

    boxes: (Q, 4) xyxy pixels; probs: (Q, C) independent sigmoid scores.
    """
    probs = np.asarray(probs, np.float32)
    scores = probs.max(1)
    labels = probs.argmax(1)
    keep = np.flatnonzero(scores >= t_low)
    keep = keep[np.argsort(-scores[keep], kind="stable")][:top_n]
    return {"boxes": np.asarray(boxes, np.float32)[keep], "scores": scores[keep],
            "labels": labels[keep].astype(np.int64), "probs": probs[keep]}


# ------------------------------------------------------------------ COCO-pretrained committee (v2)
# Project class k <- COCO class (research/docs/PLAN.md 3.2). rider has no COCO counterpart (-1 -> probability 0);
# traffic sign is only partly covered by "stop sign".
#   COCO80  : contiguous 0..79 order (YOLOX, D-FINE heads)
#   COCO91  : torchvision category ids minus 1 (its softmax without the background column, 90 columns)
COCO80_FOR_PROJECT = (0, -1, 2, 7, 5, 6, 3, 1, 9, 11)
COCO91_FOR_PROJECT = (0, -1, 2, 7, 5, 6, 3, 1, 9, 12)
# The 8 classes with a full COCO counterpart (preregistration: S_cmt and zero-shot mAP use these 8).
# traffic sign <- stop sign is kept in the probability vector but is NOT counted as mapped.
MAPPED_CLASSES = (0, 2, 3, 4, 5, 6, 7, 8)


def coco_to_project_probs(probs, index: tuple[int, ...] = COCO80_FOR_PROJECT):
    """(..., C_coco) class scores -> (..., 10) project scores (last axis = classes); unmapped classes get 0.

    Works on numpy arrays and torch tensors. Scores of COCO classes outside the BDD taxonomy (dog, chair ...)
    are dropped, so a box whose best class is unmapped ends up with a low project score and is filtered by t_low.
    """
    cols = [max(c, 0) for c in index]
    out = probs[..., cols] * 1.0
    for k, c in enumerate(index):
        if c < 0:
            out[..., k] = 0
    return out


def clip_boxes(b: np.ndarray, w: int = W, h: int = H) -> np.ndarray:
    b = np.asarray(b, np.float32).copy()
    b[:, [0, 2]] = b[:, [0, 2]].clip(0, w)
    b[:, [1, 3]] = b[:, [1, 3]].clip(0, h)
    return b


def unflip_boxes(b: np.ndarray, w: int = W) -> np.ndarray:
    """Map boxes predicted on a horizontally flipped image back to the original frame."""
    b = np.asarray(b, np.float32).copy()
    x1 = w - b[:, 2]
    x2 = w - b[:, 0]
    b[:, 0], b[:, 2] = x1, x2
    return b


def cache_path(member: str, split: str, view: str = "orig", tag: str = "") -> Path:
    """outputs/cache/<member>/<split>_<view>[_<tag>].parquet"""
    name = f"{split}_{view}" + (f"_{tag}" if tag else "") + ".parquet"
    return get_paths()["artifacts"] / "cache" / member / name


def model_dir(member: str, run_id: str) -> Path:
    return get_paths()["artifacts"] / "models" / member / run_id


CKPT_NAMES = ("checkpoint_best_ema.pth", "checkpoint_best_total.pth", "checkpoint_best_regular.pth",
              "checkpoint.pth", "model_final.pt", "best_ema.pt", "last.pt")


def resolve_checkpoint(member: str, checkpoint: str, tag: str | None = None) -> Path:
    """'latest' (optionally restricted to run dirs containing ``tag``) -> newest checkpoint of the member."""
    if checkpoint == "coco":  # v2 committee: official COCO weights, no finetune (adapter loads them itself)
        return Path("coco")
    if checkpoint != "latest":
        return Path(checkpoint)
    runs = sorted((get_paths()["artifacts"] / "models" / member).glob("*"), reverse=True)
    for r in runs:
        if tag and tag not in r.name:
            continue
        for n in CKPT_NAMES:
            if (r / n).exists():
                return r / n
    raise FileNotFoundError(f"no checkpoint for {member} (tag={tag}) under outputs/models")


def check_probs_shape(probs: np.ndarray | None) -> None:
    if probs is not None and probs.shape[-1] != NUM_CLASSES:
        raise ValueError(f"probs must have {NUM_CLASSES} columns, got {probs.shape}")


__all__ = ["W", "H", "load_model_cfg", "split_image_ids", "image_paths", "subset_coco",
           "coco_with_abs_paths", "build_roboflow_layout", "select_per_query", "clip_boxes",
           "unflip_boxes", "cache_path", "COCO80_FOR_PROJECT", "COCO91_FOR_PROJECT", "MAPPED_CLASSES",
           "coco_to_project_probs", "resolve_checkpoint", "model_dir", "check_probs_shape", "project_root"]
