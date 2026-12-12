"""Faster R-CNN R50-FPN v2 adapter (M2). venv: .venvs/torchvision.

Class ids: torchvision uses 0 = background, so project label k <-> torchvision k + 1.
train   : plain SGD loop (AMP, multi-scale min_size, hflip), checkpoint every epoch with
          optimizer/scaler/scheduler state so a Kaggle session can resume (``--resume``).
          lr follows the linear scaling rule: lr = cfg.lr * batch_size / 16 (logged).
predict : model.roi_heads.postprocess_detections is replaced by a copy that also returns the
          full softmax vector (foreground part, 10 classes) of the proposal behind every box.
"""
from __future__ import annotations

import json
import math
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.io import ImageReadMode, decode_image
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops import boxes as box_ops

from .. import NUM_CLASSES
from .. import device as DV
from ..utils import get_paths


# ----------------------------------------------------------------------------- model
def build_model(cfg: dict, pretrained: bool = True, coco_head: bool = False):
    inp = cfg["input"]
    p = cfg["predict"]
    kw = dict(min_size=int(inp["min_size"]), max_size=int(inp["max_size"]),
              box_score_thresh=float(p.get("box_score_thresh", 0.001)),
              box_detections_per_img=int(p.get("detections_per_img", 300)))
    if pretrained and cfg["weights"].endswith("COCO_V1"):
        # the official torchvision COCO weights, taken from the model catalog (SHA-256 checked) instead of torchvision's own cache
        from .. import model_store
        model = fasterrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None, num_classes=91, **kw)
        model.load_state_dict(torch.load(model_store.path("frcnn_r50v2_coco"), map_location="cpu", weights_only=True))
    elif pretrained:
        from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights as Wt
        model = fasterrcnn_resnet50_fpn_v2(weights=getattr(Wt, cfg["weights"].split(".")[-1]), **kw)
    else:
        model = fasterrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None, **kw)
    if not coco_head:  # v1: new 10-class head for finetuning. v2 committee keeps the official 91-class COCO head.
        in_f = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_f, NUM_CLASSES + 1)
    _patch_postprocess(model)
    return model


def _postprocess_with_probs(self, class_logits, box_regression, proposals, image_shapes):
    """torchvision RoIHeads.postprocess_detections + the full softmax of each kept box."""
    device = class_logits.device
    num_classes = class_logits.shape[-1]
    boxes_per_image = [b.shape[0] for b in proposals]
    pred_boxes = self.box_coder.decode(box_regression, proposals)
    pred_scores = F.softmax(class_logits, -1)
    all_boxes, all_scores, all_labels, all_probs = [], [], [], []
    for boxes, scores, shape in zip(pred_boxes.split(boxes_per_image, 0),
                                    pred_scores.split(boxes_per_image, 0), image_shapes):
        boxes = box_ops.clip_boxes_to_image(boxes, shape)
        full = scores
        n = scores.shape[0]
        labels = torch.arange(num_classes, device=device).view(1, -1).expand_as(scores)
        prop = torch.arange(n, device=device).view(-1, 1).expand_as(scores)
        boxes, scores = boxes[:, 1:].reshape(-1, 4), scores[:, 1:].reshape(-1)
        labels, prop = labels[:, 1:].reshape(-1), prop[:, 1:].reshape(-1)
        keep = torch.where(scores > self.score_thresh)[0]
        boxes, scores, labels, prop = boxes[keep], scores[keep], labels[keep], prop[keep]
        keep = box_ops.remove_small_boxes(boxes, min_size=1e-2)
        boxes, scores, labels, prop = boxes[keep], scores[keep], labels[keep], prop[keep]
        keep = box_ops.batched_nms(boxes, scores, labels, self.nms_thresh)[: self.detections_per_img]
        all_boxes.append(boxes[keep])
        all_scores.append(scores[keep])
        all_labels.append(labels[keep])
        all_probs.append(full[prop[keep]][:, 1:])
    self._last_probs = all_probs
    return all_boxes, all_scores, all_labels


def _patch_postprocess(model) -> None:
    model.roi_heads.postprocess_detections = types.MethodType(_postprocess_with_probs, model.roi_heads)


# ----------------------------------------------------------------------------- data
class CocoTrainSet(Dataset):
    def __init__(self, coco_json: Path, images_root: Path, ids: list[str] | None = None,
                 hflip: float = 0.5, min_area: float = 1.0):
        coco = json.loads(Path(coco_json).read_text(encoding="utf-8"))
        imgs = coco["images"]
        if ids is not None:
            keep = set(ids)
            imgs = [im for im in imgs if im["bdd_name"] in keep]
        by_img: dict[int, list] = {}
        for a in coco["annotations"]:
            by_img.setdefault(a["image_id"], []).append(a)
        self.items = []
        for im in imgs:
            anns = [a for a in by_img.get(im["id"], []) if a["bbox"][2] * a["bbox"][3] >= min_area
                    and a["bbox"][2] > 1 and a["bbox"][3] > 1]
            b = np.array([[a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2],
                           a["bbox"][1] + a["bbox"][3]] for a in anns], np.float32).reshape(-1, 4)
            lab = np.array([a["category_id"] + 1 for a in anns], np.int64)
            self.items.append((images_root / im["file_name"], b, lab))
        self.hflip = hflip

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        path, b, lab = self.items[i]
        img = decode_image(str(path), mode=ImageReadMode.RGB).float().div_(255)
        b = torch.from_numpy(b.copy())
        if torch.rand(()) < self.hflip:
            img = img.flip(-1)
            w = img.shape[-1]
            b = torch.stack([w - b[:, 2], b[:, 1], w - b[:, 0], b[:, 3]], 1) if len(b) else b
        return img, {"boxes": b, "labels": torch.from_numpy(lab)}


def _collate(batch):
    return tuple(zip(*batch))


# ----------------------------------------------------------------------------- train
def train(cfg: dict, data_dir: Path, out_dir: Path, log, resume: str | None = None,
          train_split: str = "L0", train_ids: list[str] | None = None) -> Path:
    tc, inp = cfg["train"], cfg["input"]
    dev = DV.pick()
    torch.manual_seed(int(tc.get("seed", 0)))
    paths = get_paths()
    ds = CocoTrainSet(paths["data_processed"] / "coco" / f"{train_split}.json", paths["images"], train_ids)
    bs = int(tc["batch_size"])
    dl = DataLoader(ds, batch_size=bs, shuffle=True, num_workers=int(tc.get("num_workers", 2)),
                    collate_fn=_collate, drop_last=True, persistent_workers=True)
    model = build_model(cfg, pretrained=True).to(dev)
    if inp.get("multiscale_train"):
        model.transform.min_size = tuple(int(s) for s in inp["multiscale_train"])
    lr = float(tc["lr"]) * bs / 16.0
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=float(tc.get("weight_decay", 1e-4)))
    epochs = int(tc["epochs"])
    steps = [int(s) for s in tc.get("lr_steps", [int(epochs * 2 / 3), int(epochs * 11 / 12)])]
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=steps, gamma=0.1)
    scaler = DV.grad_scaler(dev, bool(tc.get("amp", True)))
    warmup = int(tc.get("warmup_iters", 500))
    start_epoch, it = 0, 0
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if resume:
        ck = torch.load(resume, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, it = ck["epoch"] + 1, ck["iter"]
        log.info("resumed from %s at epoch %d", resume, start_epoch)
    log.info("frcnn train: %d images, bs=%d, lr=%.5f (scaled from %s), epochs=%d, steps=%s, amp=%s",
             len(ds), bs, lr, tc["lr"], epochs, steps, scaler.is_enabled())
    history = []
    for ep in range(start_epoch, epochs):
        model.train()
        t0, run_loss, n = time.time(), 0.0, 0
        for imgs, tgts in dl:
            if it < warmup:
                for g in opt.param_groups:
                    g["lr"] = lr * (0.001 + 0.999 * it / warmup) * (0.1 ** sum(ep >= s for s in steps))
            imgs = [i.to(dev, non_blocking=True) for i in imgs]
            tgts = [{k: v.to(dev) for k, v in t.items()} for t in tgts]
            with DV.autocast(dev, scaler.is_enabled(), torch.float16):
                losses = model(imgs, tgts)
                loss = sum(losses.values())
            if not math.isfinite(loss.item()):
                raise FloatingPointError(f"non-finite loss {loss.item()} at iter {it}: {losses}")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            run_loss += loss.item()
            n += 1
            it += 1
            if it % 50 == 0:
                log.info("ep %d it %d loss %.4f (%s) lr %.5f", ep, it, loss.item(),
                         ", ".join(f"{k}={v.item():.3f}" for k, v in losses.items()), opt.param_groups[0]["lr"])
        sched.step()
        rec = {"epoch": ep, "loss": run_loss / max(n, 1), "epoch_s": round(time.time() - t0, 1),
               "peak_vram_gb": DV.peak_vram_gb(dev)}
        history.append(rec)
        log.info("epoch done: %s", rec)
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": ep, "iter": it, "cfg": cfg}, out_dir / "last.pt")
    (out_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    final = out_dir / "model_final.pt"
    torch.save({"model": model.state_dict(), "cfg": cfg}, final)
    return final


# ----------------------------------------------------------------------------- predict
class Predictor:
    score_type = "softmax"

    def __init__(self, cfg: dict, checkpoint: str | Path, device: torch.device | None = None,
                 amp: bool = True):
        self.device = device or DV.pick()
        # checkpoint "coco" (v2 committee): official torchvision COCO weights, 91-class head, no finetune;
        # the class vector is mapped to the project taxonomy in predict_batch (common.COCO91_FOR_PROJECT).
        self.coco = str(checkpoint) == "coco"
        if self.coco:
            self.model = build_model(cfg, pretrained=True, coco_head=True)
        else:
            self.model = build_model(cfg, pretrained=False)
            ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
            self.model.load_state_dict(ck["model"])
        self.model.to(self.device).eval()
        self.model.transform.min_size = (int(cfg["input"]["min_size"]),)
        self.amp = DV.amp_ok(self.device, amp)
        p = cfg["predict"]
        self.t_low, self.top_n = float(p.get("t_low", 0.05)), int(p.get("top_n", 300))

    @torch.no_grad()
    def predict_batch(self, imgs: list[torch.Tensor]) -> list[dict]:
        x = [i.to(self.device, non_blocking=True).float().div_(255) for i in imgs]
        with DV.autocast(self.device, self.amp, torch.float16):
            outs = self.model(x)
        probs = self.model.roi_heads._last_probs
        res = []
        for o, pr in zip(outs, probs):
            if self.coco:
                res.append(self._coco_dets(o, pr))
                continue
            s = o["scores"].float().cpu().numpy()
            keep = np.flatnonzero(s >= self.t_low)
            keep = keep[np.argsort(-s[keep], kind="stable")][: self.top_n]
            res.append({"boxes": o["boxes"].float().cpu().numpy()[keep], "scores": s[keep],
                        "labels": o["labels"].cpu().numpy()[keep].astype(np.int64) - 1,
                        "probs": pr.float().cpu().numpy()[keep]})
        return res


    def _coco_dets(self, o: dict, pr: torch.Tensor) -> dict:
        """COCO detections (NMS per COCO class already done) -> project classes; unmapped COCO classes dropped."""
        from .common import COCO91_FOR_PROJECT, coco_to_project_probs

        p10 = coco_to_project_probs(pr.float().cpu().numpy(), COCO91_FOR_PROJECT)
        s, lab = p10.max(1), p10.argmax(1)
        tv = o["labels"].cpu().numpy() - 1  # torchvision category id - 1 = column of pr
        mapped = np.isin(tv, [c for c in COCO91_FOR_PROJECT if c >= 0])
        keep = np.flatnonzero(mapped & (s >= self.t_low))
        keep = keep[np.argsort(-s[keep], kind="stable")][: self.top_n]
        return {"boxes": o["boxes"].float().cpu().numpy()[keep], "scores": s[keep].astype(np.float32),
                "labels": lab[keep].astype(np.int64), "probs": p10[keep].astype(np.float32)}


__all__ = ["build_model", "train", "Predictor"]
