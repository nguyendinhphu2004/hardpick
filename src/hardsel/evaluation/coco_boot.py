"""Fast COCO mAP under image re-weighting, for the paired bootstrap of preregistration section 4.

pycocotools' ``evaluate()`` (matching of detections to GT, per image and class) is run ONCE per run. Its per-image
results are packed into flat arrays per class, sorted exactly as ``COCOeval.accumulate`` sorts them. A bootstrap
sample of T is then a vector of image weights (how many times each image was drawn): drawing an image twice is the
same as counting its detections and GT boxes twice, so ``accumulate`` reduces to weighted cumulative sums. With all
weights 1 the result equals ``COCOeval.stats[0]`` (checked in tests/test_coco_boot.py and at run time).

Only area range 'all' and maxDets = 100 are packed (the primary metric and AP50 / per-class AP).
"""
from __future__ import annotations

import contextlib
import io
from dataclasses import dataclass

import numpy as np

REC_THRS = np.linspace(0.0, 1.00, 101)


@dataclass
class ClassPack:
    img: np.ndarray      # (D,) image index of every detection, in accumulate's sorted order
    tp: np.ndarray       # (T, D) bool: matched to a non-ignored GT at IoU threshold t
    fp: np.ndarray       # (T, D) bool: not matched and not ignored
    npig: np.ndarray     # (I,) non-ignored GT boxes of this class per image


@dataclass
class EvalPack:
    img_ids: list        # COCO image ids in evaluation order (index = position in the weight vector)
    cat_ids: list
    iou_thrs: np.ndarray
    classes: list[ClassPack]


def pack_cocoeval(ev) -> EvalPack:
    """Pack an evaluated ``COCOeval`` (``evaluate()`` done) for area 'all' / maxDet = max(maxDets)."""
    p = ev.params
    I, A = len(p.imgIds), len(p.areaRng)
    a0 = [list(r) for r in p.areaRng].index([0 ** 2, 1e5 ** 2])
    maxdet = max(p.maxDets)
    T = len(p.iouThrs)
    classes = []
    for k in range(len(p.catIds)):
        scores, tps, fps, imgs = [], [], [], []
        npig = np.zeros(I, dtype=np.int64)
        for i in range(I):
            e = ev.evalImgs[k * A * I + a0 * I + i]
            if e is None:
                continue
            gi = np.asarray(e["gtIgnore"], dtype=bool)
            npig[i] = int((~gi).sum())
            s = np.asarray(e["dtScores"][:maxdet])
            if len(s) == 0:
                continue
            m = np.asarray(e["dtMatches"])[:, :maxdet]
            ig = np.asarray(e["dtIgnore"])[:, :maxdet].astype(bool)
            scores.append(s)
            tps.append((m > 0) & ~ig)
            fps.append((m == 0) & ~ig)
            imgs.append(np.full(len(s), i, dtype=np.int32))
        if scores:
            s = np.concatenate(scores)
            order = np.argsort(-s, kind="mergesort")  # same as COCOeval.accumulate
            classes.append(ClassPack(np.concatenate(imgs)[order], np.concatenate(tps, 1)[:, order],
                                     np.concatenate(fps, 1)[:, order], npig))
        else:
            classes.append(ClassPack(np.zeros(0, np.int32), np.zeros((T, 0), bool), np.zeros((T, 0), bool), npig))
    return EvalPack(list(p.imgIds), list(p.catIds), np.asarray(p.iouThrs), classes)


def class_precision(c: ClassPack, w: np.ndarray) -> np.ndarray | None:
    """(T, R) interpolated precision of one class under image weights ``w`` (None if no weighted GT)."""
    npig = float((c.npig * w).sum())
    if npig == 0:
        return None
    T = c.tp.shape[0]
    q = np.zeros((T, len(REC_THRS)))
    if c.img.size == 0:
        return q
    wd = w[c.img].astype(np.float64)
    tps = np.cumsum(c.tp * wd, axis=1)
    fps = np.cumsum(c.fp * wd, axis=1)
    rc = tps / npig
    pr = tps / (fps + tps + np.spacing(1))
    pr = np.maximum.accumulate(pr[:, ::-1], axis=1)[:, ::-1]
    nd = pr.shape[1]
    for t in range(T):
        inds = np.searchsorted(rc[t], REC_THRS, side="left")
        ok = inds < nd
        q[t, ok] = pr[t, inds[ok]]
    return q


def weighted_ap(pack: EvalPack, w: np.ndarray | None = None) -> dict:
    """mAP@[.5:.95], AP50 and per-class AP@[.5:.95] under image weights (default: all 1).

    Classes without (weighted) GT are left out of the mean, like COCOeval (precision -1)."""
    w = np.ones(len(pack.img_ids)) if w is None else np.asarray(w, dtype=np.float64)
    per_cls, per_cls50 = {}, {}
    for cid, c in zip(pack.cat_ids, pack.classes):
        q = class_precision(c, w)
        per_cls[cid] = float(q.mean()) if q is not None else np.nan
        per_cls50[cid] = float(q[0].mean()) if q is not None else np.nan
    v = np.array(list(per_cls.values()))
    v50 = np.array(list(per_cls50.values()))
    return {"mAP": float(np.nanmean(v)), "AP50": float(np.nanmean(v50)), "per_class": per_cls}


class TorchPack:
    """The same pack on a torch device (GPU), for fast bootstrap loops. Bootstrap weights are integers, so the
    cumulative TP / FP counts are summed in int64 (exact, order-independent) and results equal the numpy path."""

    def __init__(self, pack: EvalPack, device="cuda"):
        import torch

        self.torch, self.dev = torch, torch.device(device)
        self.cat_ids = pack.cat_ids
        self.n_images = len(pack.img_ids)
        self.rec = torch.as_tensor(REC_THRS, dtype=torch.float64, device=self.dev)
        self.cls = [(torch.as_tensor(c.img, dtype=torch.long, device=self.dev),
                     torch.as_tensor(c.tp, device=self.dev).to(torch.uint8),  # promoted to int64 by * wd
                     torch.as_tensor(c.fp, device=self.dev).to(torch.uint8),
                     torch.as_tensor(c.npig, dtype=torch.float64, device=self.dev)) for c in pack.classes]

    def weighted_ap(self, w) -> dict:
        torch = self.torch
        w = torch.as_tensor(w, dtype=torch.float64, device=self.dev)
        per, per50 = {}, {}
        for cid, (img, tp, fp, npig) in zip(self.cat_ids, self.cls):
            n = float((npig * w).sum())
            if n == 0:
                per[cid] = per50[cid] = float("nan")
                continue
            if img.numel() == 0:
                per[cid] = per50[cid] = 0.0
                continue
            wd = w[img].round().to(torch.int64)
            tps = torch.cumsum(tp * wd, dim=1).to(torch.float64)
            fps = torch.cumsum(fp * wd, dim=1).to(torch.float64)
            rc = (tps / torch.full_like(tps, n)).contiguous()  # tensor/scalar on CUDA multiplies by 1/n: not exact
            pr = tps / (fps + tps + float(np.spacing(1)))
            pr = torch.flip(torch.cummax(torch.flip(pr, [1]), dim=1).values, [1])
            inds = torch.searchsorted(rc, self.rec.expand(rc.shape[0], -1).contiguous(), side="left")
            ok = inds < pr.shape[1]
            q = torch.where(ok, torch.gather(pr, 1, inds.clamp_max(pr.shape[1] - 1)), torch.zeros((), dtype=pr.dtype,
                                                                                                  device=self.dev))
            per[cid] = float(q.mean())
            per50[cid] = float(q[0].mean())
        v, v50 = np.array(list(per.values())), np.array(list(per50.values()))
        return {"mAP": float(np.nanmean(v)), "AP50": float(np.nanmean(v50)), "per_class": per}


def evaluate_dets(gt, dets: list[dict], img_ids: list[int]):
    """Run pycocotools evaluate() (no accumulate) on detections; returns the COCOeval object."""
    from pycocotools.cocoeval import COCOeval

    with contextlib.redirect_stdout(io.StringIO()):
        dt = gt.loadRes(dets)
        ev = COCOeval(gt, dt, "bbox")
        ev.params.imgIds = sorted(img_ids)
        ev.evaluate()
    return ev


__all__ = ["ClassPack", "EvalPack", "TorchPack", "pack_cocoeval", "class_precision", "weighted_ap", "evaluate_dets", "REC_THRS"]
