"""YOLO-Worldv2 Open-Vocabulary adapter (C4 committee member, zero-shot 10 BDD100K classes).

Covers all 10 BDD100K classes directly via text prompts — crucially including ``rider``,
``traffic sign``, and ``train`` which COCO-80/91 detectors miss or severely under-detect.
Only used as a zero-shot predictor (``--checkpoint coco`` or weights path); ``train`` is not
implemented for this committee member.
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from .. import NUM_CLASSES
from ..utils.boxes import iou_matrix
from .common import H, W

# Multi-synonym prompts mapped to BDD100K class ids 0..9 (hardsel.CLASSES).
DEFAULT_PROMPTS: dict[int, list[str]] = {
    0: ["pedestrian", "person walking"],
    1: ["person riding bicycle", "person riding motorcycle", "cyclist", "motorcyclist"],
    2: ["car", "sedan", "suv", "van"],
    3: ["truck", "pickup truck", "semi truck"],
    4: ["bus"],
    5: ["train"],
    6: ["motorcycle", "motorbike", "scooter"],
    7: ["bicycle"],
    8: ["traffic light"],
    9: ["traffic sign", "road sign", "street sign", "stop sign"],
}


def build_prompt_table(prompt_map: Mapping[int, Sequence[str]] | None = None) -> tuple[list[str], list[int]]:
    """Flatten ``{class_id: [synonym, ...]}`` into ``(prompts, prompt_idx_to_class_id)``."""
    pm = prompt_map or DEFAULT_PROMPTS
    prompts: list[str] = []
    idx_to_cls: list[int] = []
    for cid in range(NUM_CLASSES):
        for phrase in pm.get(cid, ()):
            prompts.append(str(phrase))
            idx_to_cls.append(int(cid))
    return prompts, idx_to_cls


def _nms_single_class(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> np.ndarray:
    order = np.argsort(-scores, kind="stable")
    keep: list[int] = []
    while len(order):
        i = int(order[0])
        keep.append(i)
        if len(order) == 1:
            break
        ious = iou_matrix(boxes[i:i + 1], boxes[order[1:]])[0]
        order = order[1:][ious <= iou_thr]
    return np.asarray(keep, dtype=np.int64)


def merge_synonym_detections(
    boxes: np.ndarray,
    scores: np.ndarray,
    prompt_ids: np.ndarray,
    prompt_to_class: Sequence[int],
    iou_thr: float = 0.65,
    top_n: int = 300,
) -> dict[str, np.ndarray]:
    """Map synonym prompt indices to BDD classes 0..9 and apply class-aware NMS + top-N."""
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    prompt_ids = np.asarray(prompt_ids, dtype=np.int64).reshape(-1)
    if len(boxes) == 0:
        return {
            "boxes": np.zeros((0, 4), dtype=np.float32),
            "scores": np.zeros(0, dtype=np.float32),
            "labels": np.zeros(0, dtype=np.int64),
            "probs": np.zeros((0, NUM_CLASSES), dtype=np.float32),
        }

    mapped = np.asarray([prompt_to_class[int(pid)] for pid in prompt_ids], dtype=np.int64)
    valid = (mapped >= 0) & (mapped < NUM_CLASSES)
    boxes, scores, mapped = boxes[valid], scores[valid], mapped[valid]
    if len(boxes) == 0:
        return merge_synonym_detections(boxes, scores, np.zeros(0, np.int64), prompt_to_class, iou_thr, top_n)

    keep_indices: list[np.ndarray] = []
    for cid in np.unique(mapped):
        mask = np.flatnonzero(mapped == cid)
        kept = _nms_single_class(boxes[mask], scores[mask], iou_thr)
        keep_indices.append(mask[kept])
    keep = np.concatenate(keep_indices)
    keep = keep[np.argsort(-scores[keep], kind="stable")][:top_n]

    out_boxes = boxes[keep].copy()
    out_boxes[:, [0, 2]] = np.clip(out_boxes[:, [0, 2]], 0.0, float(W))
    out_boxes[:, [1, 3]] = np.clip(out_boxes[:, [1, 3]], 0.0, float(H))
    out_scores = scores[keep].astype(np.float32)
    out_labels = mapped[keep].astype(np.int64)
    probs = np.zeros((len(keep), NUM_CLASSES), dtype=np.float32)
    probs[np.arange(len(keep)), out_labels] = out_scores
    return {"boxes": out_boxes, "scores": out_scores, "labels": out_labels, "probs": probs}


def train(*args, **kwargs):
    raise NotImplementedError("C4 YOLO-Worldv2 is a zero-shot committee member only (no finetuning)")


class Predictor:
    """Batched open-vocabulary predictor using Ultralytics YOLOWorld."""

    score_type = "sigmoid"

    def __init__(self, cfg: dict, checkpoint: str | Path, device=None, amp: bool = True):
        import torch
        from ultralytics import YOLOWorld

        self.cfg = cfg
        dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device_str = str(dev)
        self.amp = bool(amp and dev.type == "cuda")

        weights = cfg.get("weights", "yolov8l-worldv2.pt") if str(checkpoint) in {"coco", ""} else str(checkpoint)
        prompt_map_raw = cfg.get("prompts")
        prompt_map = {int(k): list(v) for k, v in prompt_map_raw.items()} if prompt_map_raw else DEFAULT_PROMPTS
        self.prompts, self.prompt_to_class = build_prompt_table(prompt_map)

        self.model = YOLOWorld(weights)
        self.model.set_classes(self.prompts)

        self.res = int(cfg["input"].get("resolution", 640))
        p = cfg["predict"]
        self.t_low = float(p.get("t_low", 0.03))
        self.top_n = int(p.get("top_n", 300))
        self.nms_iou = float(p.get("nms_iou", 0.65))

    def predict_batch(self, imgs: list) -> list[dict[str, np.ndarray]]:
        # Convert uint8 CHW RGB tensors -> contiguous HWC BGR uint8 arrays expected by Ultralytics
        bgr_imgs = [im.permute(1, 2, 0).cpu().numpy()[:, :, ::-1].copy() for im in imgs]
        results = self.model.predict(
            bgr_imgs,
            imgsz=self.res,
            conf=self.t_low,
            iou=self.nms_iou,
            max_det=self.top_n,
            half=self.amp,
            device=self.device_str,
            verbose=False,
        )
        out: list[dict[str, np.ndarray]] = []
        for r in results:
            if r.boxes is None or len(r.boxes) == 0:
                out.append(merge_synonym_detections(
                    np.zeros((0, 4), np.float32), np.zeros(0, np.float32),
                    np.zeros(0, np.int64), self.prompt_to_class, self.nms_iou, self.top_n
                ))
                continue
            xyxy = r.boxes.xyxy.detach().cpu().numpy()
            conf = r.boxes.conf.detach().cpu().numpy()
            cls_idx = r.boxes.cls.detach().cpu().numpy().astype(np.int64)
            out.append(merge_synonym_detections(
                xyxy, conf, cls_idx, self.prompt_to_class, self.nms_iou, self.top_n
            ))
        return out


__all__ = ["DEFAULT_PROMPTS", "build_prompt_table", "merge_synonym_detections", "train", "Predictor"]
