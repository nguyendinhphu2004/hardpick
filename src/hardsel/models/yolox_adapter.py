"""YOLOX-m adapter (M3). venv: .venvs/yolox (official YOLOX 0.3.0 source in third_party/YOLOX, decision D17).

Input convention of YOLOX 0.3.0 (legacy=False): BGR, 0..255 float, NO mean/std normalisation, pad value 114.
The 1280x720 frame is resized to width ``input.resolution`` (aspect kept) and padded at the bottom/right to a
multiple of 32 (640 -> 640x384), i.e. YOLOX's top-left letterbox without the useless square padding.

train   : own loop around the official model + loss (the YOLOX Trainer is Linux/launcher oriented): COCO
          checkpoint yolox_m.pth (official GitHub release) with a new 10-class cls head; SGD nesterov,
          lr = base_lr_per_img x batch, warmup + cosine to 5%, no weight decay on BN/bias, EMA (0.9998),
          hflip + HSV + per-batch multi-scale width, no mosaic/mixup (report step 3), L1 loss in the last
          ``no_aug_epochs`` epochs as in YOLOX. Every ``eval_interval`` epochs the EMA model is evaluated on
          ``val_limit`` V images; best mAP -> best_ema.pt. last.pt holds the full state for --resume.
predict : decoded head outputs, per-anchor class vector p = obj x cls (10 independent sigmoids), top-1 class
          per anchor, score >= t_low, class-aware NMS (iou ``predict.nms_iou``, YOLOX default 0.65), top_n.
"""
from __future__ import annotations

import json
import math
import random
import time
import urllib.request
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.ops import batched_nms

from .. import NUM_CLASSES
from ..utils import get_paths
from .common import H, W

WEIGHTS_URL = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_m.pth"
PAD = 114.0


# ----------------------------------------------------------------------------- model
def build_model(cfg: dict, num_classes: int = NUM_CLASSES):
    from yolox.models import YOLOX, YOLOPAFPN, YOLOXHead

    depth, width = float(cfg.get("depth", 0.67)), float(cfg.get("width", 0.75))
    in_ch = [256, 512, 1024]
    model = YOLOX(YOLOPAFPN(depth, width, in_channels=in_ch), YOLOXHead(num_classes, width, in_channels=in_ch))
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eps, m.momentum = 1e-3, 0.03
    model.head.initialize_biases(1e-2)
    return model


def pretrained_path() -> Path:
    """Official COCO checkpoint, downloaded once into outputs/checkpoints/ (GitHub release of YOLOX)."""
    p = get_paths()["artifacts"] / "checkpoints" / "yolox_m.pth"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".part")
        urllib.request.urlretrieve(WEIGHTS_URL, tmp)
        tmp.rename(p)
    return p


def load_pretrained(model, log) -> None:
    ck = torch.load(pretrained_path(), map_location="cpu", weights_only=False)
    sd = ck.get("model", ck)
    own = model.state_dict()
    keep = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
    skipped = sorted(k for k in sd if k not in keep)
    model.load_state_dict(keep, strict=False)
    log.info("yolox pretrained: loaded %d/%d tensors, skipped %d (new 10-class head): %s",
             len(keep), len(own), len(skipped), skipped[:6])


def input_hw(width: int) -> tuple[int, int]:
    h = int(math.ceil(width * H / W / 32) * 32)
    return h, int(width)


def to_input(x: torch.Tensor, width: int) -> tuple[torch.Tensor, float]:
    """x: (B,3,720,1280) float BGR 0..255 on device -> resized + padded (B,3,h,w), scale r."""
    h, w = input_hw(width)
    r = width / W
    nh = int(round(H * r))
    y = F.interpolate(x, size=(nh, width), mode="bilinear", align_corners=False)
    if nh < h:
        y = F.pad(y, (0, 0, 0, h - nh), value=PAD)
    return y, r


# ----------------------------------------------------------------------------- data
class YoloxTrainSet(Dataset):
    """Full-resolution BGR uint8 image + (n,5) [cls, x1, y1, x2, y2] in the 1280x720 frame (augmented)."""

    def __init__(self, coco_json: Path, images_root: Path, ids: list[str] | None, hflip: float = 0.5,
                 hsv: bool = True):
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
            anns = [a for a in by_img.get(im["id"], []) if a["bbox"][2] > 1 and a["bbox"][3] > 1]
            t = np.array([[a["category_id"], a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2],
                           a["bbox"][1] + a["bbox"][3]] for a in anns], np.float32).reshape(-1, 5)
            self.items.append((images_root / im["file_name"], t))
        self.hflip, self.hsv = hflip, hsv

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        from yolox.data.data_augment import augment_hsv

        path, t = self.items[i]
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(path)
        if img.shape[:2] != (H, W):
            sx, sy = W / img.shape[1], H / img.shape[0]
            img = cv2.resize(img, (W, H))
            t = t.copy()
            t[:, [1, 3]] *= sx
            t[:, [2, 4]] *= sy
        t = t.copy()
        if self.hsv:
            augment_hsv(img)
        if random.random() < self.hflip:
            img = img[:, ::-1]
            x1 = W - t[:, 3]
            x2 = W - t[:, 1]
            t[:, 1], t[:, 3] = x1, x2
        return torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1), torch.from_numpy(t)


def _collate(batch):
    imgs, tg = zip(*batch)
    return torch.stack(imgs), list(tg)


def _targets(tg: list[torch.Tensor], r: float, max_obj: int, dev) -> torch.Tensor:
    """-> (B, max_obj, 5) [cls, cx, cy, w, h] in input pixels (YOLOX loss format)."""
    out = torch.zeros(len(tg), max_obj, 5, device=dev)
    for b, t in enumerate(tg):
        if len(t) == 0:
            continue
        t = t[:max_obj].to(dev)
        xy = t[:, 1:] * r
        out[b, : len(t), 0] = t[:, 0]
        out[b, : len(t), 1] = (xy[:, 0] + xy[:, 2]) / 2
        out[b, : len(t), 2] = (xy[:, 1] + xy[:, 3]) / 2
        out[b, : len(t), 3] = xy[:, 2] - xy[:, 0]
        out[b, : len(t), 4] = xy[:, 3] - xy[:, 1]
    return out


# ----------------------------------------------------------------------------- train
def _param_groups(model, wd: float):
    bn, w, b = [], [], []
    for _, m in model.named_modules():
        if hasattr(m, "bias") and isinstance(m.bias, nn.Parameter):
            b.append(m.bias)
        if isinstance(m, nn.BatchNorm2d) or "bn" in type(m).__name__.lower():
            bn.append(m.weight)
        elif hasattr(m, "weight") and isinstance(m.weight, nn.Parameter):
            w.append(m.weight)
    return [{"params": bn, "weight_decay": 0.0}, {"params": w, "weight_decay": wd},
            {"params": b, "weight_decay": 0.0}]


def _evaluate(model, cfg: dict, ids: list[str], log) -> dict:
    from .common import image_paths
    from .torch_utils import coco_eval, predict_to_cache

    pred = Predictor(cfg, model=model)
    cache, stats = predict_to_cache(pred.predict_batch, ids, image_paths(ids), {"member": cfg["name"]},
                                    batch_size=int(cfg["predict"].get("batch_size", 8)), log=None)
    ev = coco_eval(cache, get_paths()["data_processed"] / "coco" / "V.json")
    return {**{k: ev[k] for k in ("mAP", "AP50", "AR100")}, "img_per_s": stats["img_per_s"]}


def train(cfg: dict, data_dir: Path, out_dir: Path, log, resume: str | None = None,
          train_split: str = "L0", train_ids: list[str] | None = None) -> Path:
    from yolox.utils import ModelEMA

    from .common import split_image_ids

    tc = cfg["train"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed = int(tc.get("seed", 0))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    paths = get_paths()
    ds = YoloxTrainSet(paths["data_processed"] / "coco" / f"{train_split}.json", paths["images"], train_ids,
                       hsv=bool(tc.get("hsv", True)))
    bs = int(tc["batch_size"])
    accum = int(tc.get("grad_accum", 1))
    dl = DataLoader(ds, batch_size=bs, shuffle=True, num_workers=int(tc.get("num_workers", 4)),
                    collate_fn=_collate, drop_last=True, persistent_workers=True, pin_memory=dev.type == "cuda")
    model = build_model(cfg)
    load_pretrained(model, log)
    model.to(dev).train()
    eff = bs * accum
    lr = float(tc.get("base_lr_per_img", 0.01 / 64)) * eff
    opt = torch.optim.SGD(_param_groups(model, float(tc.get("weight_decay", 5e-4))), lr=lr, momentum=0.9,
                          nesterov=True)
    epochs = int(tc["epochs"])
    warm = int(tc.get("warmup_epochs", 1))
    no_aug = int(tc.get("no_aug_epochs", max(1, epochs // 10)))
    iters_ep = len(dl) // accum
    total = epochs * iters_ep
    min_ratio = float(tc.get("min_lr_ratio", 0.05))

    def lr_at(it: int) -> float:
        if it < warm * iters_ep:
            return lr * (it / max(warm * iters_ep, 1)) ** 2
        t = (it - warm * iters_ep) / max(total - warm * iters_ep - no_aug * iters_ep, 1)
        if t >= 1:
            return lr * min_ratio
        return lr * min_ratio + 0.5 * lr * (1 - min_ratio) * (1 + math.cos(math.pi * t))

    scaler = torch.amp.GradScaler("cuda", enabled=bool(tc.get("amp", True)) and dev.type == "cuda")
    ema = ModelEMA(model, float(tc.get("ema_decay", 0.9998)))
    widths = [int(w) for w in tc.get("multiscale_widths", [int(cfg["input"]["resolution"])])]
    max_obj = int(tc.get("max_objects", 120))
    val_ids = split_image_ids("V", int(tc.get("val_limit", 500)), seed)
    eval_every = int(tc.get("eval_interval", 5))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    start_ep, it, best, history = 0, 0, -1.0, []
    if resume:
        ck = torch.load(resume, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        ema.ema.load_state_dict(ck["ema"])
        ema.updates = ck["ema_updates"]
        opt.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        start_ep, it, best, history = ck["epoch"] + 1, ck["iter"], ck["best"], ck["history"]
        log.info("resumed from %s at epoch %d (best mAP %.4f)", resume, start_ep, best)
    log.info("yolox train: %d images, bs=%d x accum %d, lr=%.5f, epochs=%d (warmup %d, no-aug/L1 last %d), "
             "widths=%s, amp=%s, %d iters/epoch", len(ds), bs, accum, lr, epochs, warm, no_aug, widths,
             scaler.is_enabled(), iters_ep)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for ep in range(start_ep, epochs):
        last_phase = ep >= epochs - no_aug
        model.head.use_l1 = last_phase
        ds.hsv = bool(tc.get("hsv", True)) and not last_phase
        model.train()
        t0, run, n = time.time(), 0.0, 0
        opt.zero_grad(set_to_none=True)
        for k, (imgs, tg) in enumerate(dl):
            width = random.choice(widths) if not last_phase else int(cfg["input"]["resolution"])
            x, r = to_input(imgs.to(dev, non_blocking=True).float(), width)
            tgt = _targets(tg, r, max_obj, dev)
            with torch.autocast("cuda", dtype=torch.float16, enabled=scaler.is_enabled()):
                out = model(x, tgt)
            loss = out["total_loss"]
            if not math.isfinite(loss.item()):
                raise FloatingPointError(f"non-finite loss at epoch {ep} batch {k}: "
                                         f"{ {a: float(b) for a, b in out.items()} }")
            scaler.scale(loss / accum).backward()
            if (k + 1) % accum:
                continue
            for g in opt.param_groups:
                g["lr"] = lr_at(it)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            ema.update(model)
            run += loss.item()
            n += 1
            it += 1
            if it % 50 == 0:
                log.info("ep %d it %d loss %.3f (iou %.3f obj %.3f cls %.3f l1 %.3f, fg %.1f) lr %.5f w %d",
                         ep, it, loss.item(), float(out["iou_loss"]), float(out["conf_loss"]),
                         float(out["cls_loss"]), float(out["l1_loss"]), float(out["num_fg"]), lr_at(it), width)
        rec = {"epoch": ep, "loss": run / max(n, 1), "epoch_s": round(time.time() - t0, 1),
               "lr": lr_at(it), "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)
               if dev.type == "cuda" else None}
        if (ep + 1) % eval_every == 0 or ep == epochs - 1:
            ev = _evaluate(ema.ema, cfg, val_ids, log)
            rec.update({f"val_{k}": v for k, v in ev.items()})
            if ev["mAP"] > best:
                best = ev["mAP"]
                torch.save({"model": ema.ema.state_dict(), "cfg": cfg, "epoch": ep, "val_mAP": best},
                           out_dir / "best_ema.pt")
                rec["saved_best"] = True
        history.append(rec)
        log.info("epoch done: %s", rec)
        torch.save({"model": model.state_dict(), "ema": ema.ema.state_dict(), "ema_updates": ema.updates,
                    "optimizer": opt.state_dict(), "scaler": scaler.state_dict(), "epoch": ep, "iter": it,
                    "best": best, "history": history, "cfg": cfg}, out_dir / "last.pt")
    (out_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    final = out_dir / "best_ema.pt"
    if not final.exists():
        torch.save({"model": ema.ema.state_dict(), "cfg": cfg, "epoch": epochs - 1}, final)
    return final


# ----------------------------------------------------------------------------- predict
class Predictor:
    score_type = "sigmoid"

    def __init__(self, cfg: dict, checkpoint: str | Path | None = None, device: torch.device | None = None,
                 amp: bool = True, model=None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # checkpoint "coco" (v2 committee): official yolox_m.pth with its 80-class head, no finetune; class
        # vectors are mapped to the project taxonomy in predict_batch (common.COCO80_FOR_PROJECT).
        self.coco = model is None and str(checkpoint) == "coco"
        if model is None:
            if self.coco:
                model = build_model(cfg, num_classes=80)
                ck = torch.load(pretrained_path(), map_location="cpu", weights_only=False)
            else:
                model = build_model(cfg)
                ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
            model.load_state_dict(ck["model"])
            model.to(self.device)
        self.model = model
        self.amp = amp and self.device.type == "cuda"
        p = cfg["predict"]
        self.width = int(cfg["input"]["resolution"])
        self.t_low, self.top_n = float(p.get("t_low", 0.05)), int(p.get("top_n", 300))
        self.nms_iou = float(p.get("nms_iou", 0.65))

    @torch.no_grad()
    def predict_batch(self, imgs: list[torch.Tensor]) -> list[dict]:
        was_training = self.model.training
        self.model.eval()
        x = torch.stack(imgs).to(self.device, non_blocking=True).float().flip(1)  # RGB -> BGR
        x, r = to_input(x, self.width)
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp):
            out = self.model(x)
        out = out.float()
        if was_training:
            self.model.train()
        res = []
        for o in out:
            if self.coco:
                from .common import coco_to_project_probs
                probs = coco_to_project_probs(o[:, 4:5] * o[:, 5: 5 + 80])
            else:
                probs = o[:, 4:5] * o[:, 5: 5 + NUM_CLASSES]
            scores, labels = probs.max(1)
            keep = scores >= self.t_low
            o, probs, scores, labels = o[keep], probs[keep], scores[keep], labels[keep]
            cx, cy, w, h = (o[:, i] / r for i in range(4))
            boxes = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
            k = batched_nms(boxes, scores, labels, self.nms_iou)[: self.top_n]
            res.append({"boxes": boxes[k].cpu().numpy(), "scores": scores[k].cpu().numpy(),
                        "labels": labels[k].cpu().numpy().astype(np.int64), "probs": probs[k].cpu().numpy()})
        return res


__all__ = ["build_model", "train", "Predictor", "deepcopy"]
