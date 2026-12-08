"""D-FINE-M adapter (M4). venv: .venvs/dfine; official Peterande/D-FINE source in third_party/D-FINE (decision D19).

The official code is used for everything model-related: the model / criterion are built by its YAMLConfig from
configs/dfine/objects365/dfine_hgnetv2_m_obj2coco.yml (num_classes -> 10), and the train data pipeline is its own
CocoDetection + transforms (RandomPhotometricDistort, RandomZoomOut, RandomIoUCrop, hflip, Resize 640x640,
SanitizeBoundingBoxes, normalized cxcywh) + BatchImageCollateFunction (multi-scale) with the official
"stop_epoch" policy (no augmentation / no multi-scale in the last epochs). The training loop mirrors
src/solver/det_engine.py (AMP forward, criterion in fp32, clip_grad_norm 0.1, EMA update, linear LR warmup) and
det_solver.py (at stop_epoch: reload the best stage-1 EMA weights and restart the EMA with a new decay);
it is re-written here only to log into runs/ and to evaluate with the project's COCO evaluation.

Input convention (official val transform): RGB, Resize to 640x640 (aspect NOT kept), scale 1/255, no mean/std.
Weights: dfine_m_obj2coco.pth from the authors' GitHub release (Peterande/storage, tag dfinev1.0), class heads
re-initialised for 10 classes. Objects365-derived checkpoint: research use only (README caveat), as BDD100K.
predict : one detection per query (300 queries): sigmoid class vector, top-1 class, score >= t_low, top_n
          (common.select_per_query, same as RF-DETR) - no NMS, as in the official postprocessor.
"""
from __future__ import annotations

import json
import math
import sys
import time
import urllib.request
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .. import NUM_CLASSES
from ..utils import get_paths, project_root
from .common import H, W, select_per_query

DFINE_DIR = project_root() / "third_party" / "D-FINE"
BASE_CFG = DFINE_DIR / "configs" / "dfine" / "objects365" / "dfine_hgnetv2_m_obj2coco.yml"
WEIGHTS_URL = "https://github.com/Peterande/storage/releases/download/dfinev1.0/dfine_m_obj2coco.pth"


def _import_dfine():
    """Put the official source on sys.path (its package is literally named ``src``) and register its modules."""
    p = str(DFINE_DIR)
    if p not in sys.path:
        sys.path.insert(0, p)
    import src  # noqa: F401  (registers model / criterion / transforms in the D-FINE workspace)
    from src.core import YAMLConfig
    return YAMLConfig


def _yaml_cfg(cfg: dict, coco_json: Path | None = None, images_root: Path | None = None,
              num_classes: int = NUM_CLASSES):
    YAMLConfig = _import_dfine()
    tc = cfg["train"]
    stop = int(tc.get("stop_epoch", int(tc["epochs"]) - 8))
    over = {
        "num_classes": num_classes,
        "remap_mscoco_category": False,
        "HGNetv2": {"pretrained": False},  # full obj2coco weights are loaded below instead of ImageNet stages
        "train_dataloader": {
            "total_batch_size": int(tc["batch_size"]),
            "num_workers": int(tc.get("num_workers", 4)),
            "dataset": {"img_folder": str(images_root or ""), "ann_file": str(coco_json or ""),
                        "transforms": {"policy": {"epoch": stop}}},
            "collate_fn": {"stop_epoch": stop, "base_size_repeat": int(tc.get("base_size_repeat", 6))},
        },
    }
    return YAMLConfig(str(BASE_CFG), **over), stop


def pretrained_path() -> Path:
    """Official obj2coco checkpoint, downloaded once into outputs/checkpoints/ (authors' GitHub release)."""
    p = get_paths()["artifacts"] / "checkpoints" / "dfine_m_obj2coco.pth"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".part")
        urllib.request.urlretrieve(WEIGHTS_URL, tmp)
        tmp.rename(p)
    return p


def load_pretrained(model, log) -> None:
    ck = torch.load(pretrained_path(), map_location="cpu", weights_only=False)
    sd = ck["ema"]["module"] if "ema" in ck else ck.get("model", ck)
    own = model.state_dict()
    keep = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
    skipped = sorted(k for k in sd if k not in keep)
    missing = sorted(k for k in own if k not in keep)
    model.load_state_dict(keep, strict=False)
    log.info("dfine pretrained: loaded %d/%d tensors; skipped %d (class-dependent): %s; not loaded: %s",
             len(keep), len(own), len(skipped), skipped[:8], missing[:8])


def build_model(cfg: dict, num_classes: int = NUM_CLASSES):
    yc, _ = _yaml_cfg(cfg, num_classes=num_classes)
    return yc.model


def to_input(imgs: list[torch.Tensor] | torch.Tensor, size: int, dev) -> torch.Tensor:
    """uint8 RGB CHW (any size) -> float (B,3,size,size) in [0,1] (official val transform: Resize + 1/255)."""
    x = torch.stack(list(imgs)) if not isinstance(imgs, torch.Tensor) else imgs
    x = x.to(dev, non_blocking=True).float() / 255.0
    return F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False, antialias=True)


# ----------------------------------------------------------------------------- train
def _evaluate(ema_model, cfg: dict, ids: list[str]) -> dict:
    from .common import image_paths
    from .torch_utils import coco_eval, predict_to_cache

    pred = Predictor(cfg, model=ema_model)
    cache, stats = predict_to_cache(pred.predict_batch, ids, image_paths(ids), {"member": cfg["name"]},
                                    batch_size=int(cfg["predict"].get("batch_size", 8)), log=None)
    ev = coco_eval(cache, get_paths()["data_processed"] / "coco" / "V.json")
    return {**{k: ev.get(k, 0.0) for k in ("mAP", "AP50", "AR100")}, "img_per_s": stats["img_per_s"],
            "dets_per_img": stats["dets_per_img"]}


def _set_ema_decay(ema, decay: float, warmups: int) -> None:
    # the official ModelEMA bakes ``decay`` into decay_fn, so assigning ema.decay alone has no effect
    ema.decay, ema.warmups = decay, warmups
    ema.decay_fn = (lambda x: decay) if warmups == 0 else (lambda x: decay * (1 - math.exp(-x / warmups)))


def train(cfg: dict, data_dir: Path, out_dir: Path, log, resume: str | None = None,
          train_split: str = "L0", train_ids: list[str] | None = None) -> Path:
    from ..utils import set_seed
    from .common import split_image_ids, subset_coco

    tc = cfg["train"]
    seed = int(tc.get("seed", 0))
    set_seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    paths = get_paths()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    coco_json = paths["data_processed"] / "coco" / f"{train_split}.json"
    if train_ids is not None:  # smoke test subset: a reduced COCO file next to the checkpoint
        coco = subset_coco(json.loads(coco_json.read_text(encoding="utf-8")), train_ids)
        coco_json = out_dir / f"{train_split}_subset.json"
        coco_json.write_text(json.dumps(coco), encoding="utf-8")
    yc, stop = _yaml_cfg(cfg, coco_json, paths["images"])
    _import_dfine()
    from src.optim import ModelEMA

    model = yc.model
    load_pretrained(model, log)
    model.to(dev)
    criterion = yc.criterion.to(dev)
    dl = yc.train_dataloader
    lr = float(tc.get("lr", 1.25e-4))
    lr_bb = float(tc.get("lr_backbone", lr / 10))
    wd = float(tc.get("weight_decay", 1.25e-4))
    ocfg = deepcopy(yc.yaml_cfg["optimizer"])
    ocfg["params"][0]["lr"] = lr_bb
    ocfg["params"][1]["lr"] = lr_bb
    groups = yc.get_optim_params(ocfg, model)
    opt = torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.999), weight_decay=wd)
    for g in opt.param_groups:
        g["base_lr"] = g["lr"]
    accum = int(tc.get("grad_accum", 1))
    epochs = int(tc["epochs"])
    warm = int(tc.get("warmup_iters", 500))
    clip = float(tc.get("clip_max_norm", 0.1))
    amp = bool(tc.get("amp", True)) and dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    ema = ModelEMA(model, decay=float(tc.get("ema_decay", 0.9998)), warmups=int(tc.get("ema_warmups", 1000)))
    val_ids = split_image_ids("V", int(tc.get("val_limit", 500)), seed)
    eval_every = int(tc.get("eval_interval", 5))
    start_ep, it, best, history = 0, 0, -1.0, []
    if resume:
        ck = torch.load(resume, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        ema.module.load_state_dict(ck["ema"])
        ema.updates = ck["ema_updates"]
        opt.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        start_ep, it, best, history = ck["epoch"] + 1, ck["iter"], ck["best"], ck["history"]
        if start_ep >= stop:
            _set_ema_decay(ema, float(tc.get("ema_restart_decay", 0.999)), 0)
        log.info("resumed from %s at epoch %d (best mAP %.4f)", resume, start_ep, best)
    n_params = sum(p.numel() for p in model.parameters())
    log.info("dfine train: %d images, bs=%d x accum %d, lr=%.2e (backbone %.2e), wd=%.2e, epochs=%d, "
             "stop_epoch=%d (no aug / no multi-scale after), warmup %d it, EMA %.4f, amp=%s, %d batches/epoch, "
             "%.1fM params", len(dl.dataset), dl.batch_size, accum, lr, lr_bb, wd, epochs, stop, warm,
             ema.decay, amp, len(dl), n_params / 1e6)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for ep in range(start_ep, epochs):
        dl.set_epoch(ep)
        if ep == stop and start_ep < stop:
            # official det_solver: at stop_epoch, go back to the best stage-1 weights and refresh the EMA
            b = out_dir / "best_stg1.pt"
            if b.exists():
                sd = torch.load(b, map_location=dev, weights_only=False)["model"]
                model.load_state_dict(sd)
                ema.module.load_state_dict(sd)
            _set_ema_decay(ema, float(tc.get("ema_restart_decay", 0.999)), 0)
            log.info("stop_epoch %d: reloaded best stage-1 weights (%s), EMA decay -> %.4f", ep, b.exists(),
                     ema.decay)
        model.train()
        criterion.train()
        t0, run, n = time.time(), 0.0, 0
        opt.zero_grad(set_to_none=True)
        for k, (samples, targets) in enumerate(dl):
            samples = samples.to(dev, non_blocking=True)
            targets = [{kk: v.to(dev) if isinstance(v, torch.Tensor) else v for kk, v in t.items()} for t in targets]
            metas = dict(epoch=ep, step=k, global_step=it, epoch_step=len(dl) // accum)
            with torch.autocast("cuda", enabled=amp):
                outputs = model(samples, targets=targets)
            with torch.autocast("cuda", enabled=False):
                loss_dict = criterion(outputs, targets, **metas)
            loss = sum(loss_dict.values())
            if not math.isfinite(loss.item()):
                raise FloatingPointError(f"non-finite loss at epoch {ep} batch {k}: "
                                         f"{ {a: float(b) for a, b in loss_dict.items()} }")
            scaler.scale(loss / accum).backward()
            if (k + 1) % accum:
                continue
            f = min(1.0, (it + 1) / warm) if warm > 0 else 1.0
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * f
            if clip > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            ema.update(model)
            run += loss.item()
            n += 1
            it += 1
            if it % 50 == 0:
                log.info("ep %d it %d loss %.3f (%s) lr %.2e size %s", ep, it, loss.item(),
                         " ".join(f"{a[5:]}={float(b):.3f}" for a, b in loss_dict.items()
                                  if not any(c.isdigit() for c in a) and "dn" not in a and "pre" not in a
                                  and "enc" not in a),
                         opt.param_groups[-1]["lr"], tuple(samples.shape[-2:]))
        rec = {"epoch": ep, "loss": run / max(n, 1), "epoch_s": round(time.time() - t0, 1),
               "stage": 1 if ep < stop else 2,
               "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev.type == "cuda" else None}
        if (ep + 1) % eval_every == 0 or ep == epochs - 1 or ep == stop - 1:
            ev = _evaluate(ema.module, cfg, val_ids)
            rec.update({f"val_{k}": v for k, v in ev.items()})
            if ev["mAP"] > best:
                best = ev["mAP"]
                state = {"model": ema.module.state_dict(), "cfg": cfg, "epoch": ep, "val_mAP": best}
                torch.save(state, out_dir / "best_ema.pt")
                if ep < stop:
                    torch.save(state, out_dir / "best_stg1.pt")
                rec["saved_best"] = True
        history.append(rec)
        log.info("epoch done: %s", rec)
        torch.save({"model": model.state_dict(), "ema": ema.module.state_dict(), "ema_updates": ema.updates,
                    "optimizer": opt.state_dict(), "scaler": scaler.state_dict(), "epoch": ep, "iter": it,
                    "best": best, "history": history, "cfg": cfg}, out_dir / "last.pt")
    (out_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    final = out_dir / "best_ema.pt"
    if not final.exists():
        torch.save({"model": ema.module.state_dict(), "cfg": cfg, "epoch": epochs - 1}, final)
    return final


# ----------------------------------------------------------------------------- predict
class Predictor:
    score_type = "sigmoid"

    def __init__(self, cfg: dict, checkpoint: str | Path | None = None, device: torch.device | None = None,
                 amp: bool = True, model=None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # checkpoint "coco" (v2 committee): official dfine_m_obj2coco.pth (EMA weights) with its 80-class head,
        # no finetune; class vectors are mapped to the project taxonomy (common.COCO80_FOR_PROJECT).
        self.coco = model is None and str(checkpoint) == "coco"
        if model is None:
            if self.coco:
                model = build_model(cfg, num_classes=80)
                ck = torch.load(pretrained_path(), map_location="cpu", weights_only=False)
                sd = ck["ema"]["module"] if "ema" in ck else ck.get("model", ck)
                missing, unexpected = model.load_state_dict(sd, strict=False)
                if missing or unexpected:
                    raise RuntimeError(f"obj2coco weights do not match the 80-class model: "
                                       f"missing={missing[:5]} unexpected={unexpected[:5]}")
            else:
                model = build_model(cfg)
                ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
                model.load_state_dict(ck["model"])
            model.to(self.device)
        self.model = model
        self.amp = amp and self.device.type == "cuda"
        p = cfg["predict"]
        self.size = int(cfg["input"]["resolution"])
        self.t_low, self.top_n = float(p.get("t_low", 0.05)), int(p.get("top_n", 300))

    @torch.no_grad()
    def predict_batch(self, imgs: list[torch.Tensor]) -> list[dict]:
        was_training = self.model.training
        self.model.eval()
        x = to_input(imgs, self.size, self.device)
        with torch.autocast("cuda", enabled=self.amp):
            out = self.model(x)
        logits, boxes = out["pred_logits"].float(), out["pred_boxes"].float()
        if was_training:
            self.model.train()
        probs = logits.sigmoid().cpu().numpy()
        if self.coco:
            from .common import coco_to_project_probs
            probs = coco_to_project_probs(probs)
        cx, cy, w, h = boxes.unbind(-1)
        xyxy = torch.stack([(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H], -1)
        xyxy = xyxy.cpu().numpy()
        return [select_per_query(xyxy[i], probs[i], self.t_low, self.top_n) for i in range(len(probs))]


__all__ = ["build_model", "train", "Predictor"]
