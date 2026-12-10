"""RF-DETR adapter (M1 = medium, R = large). venv: .venvs/rfdetr (rfdetr 1.13).

train   : official Lightning trainer (``RFDETRX.train``) on a Roboflow-layout folder built from the
          project COCO files (absolute image paths, no copies).
predict : raw forward of the underlying LWDETR module -> per-query sigmoid over the 10 classes
          (``probs``), top-1 class per query (decision D9). The high-level ``predict()`` is not used
          because it keeps only top-k (query, class) pairs and drops the per-class vector.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .. import NUM_CLASSES
from .common import H, SessionEpochLimitReached, SessionEpochTracker, W, select_per_query

VARIANTS = {"medium": "RFDETRMedium", "large": "RFDETRLarge", "small": "RFDETRSmall",
            "base": "RFDETRBase", "nano": "RFDETRNano"}


def _model_cls(variant: str):
    import rfdetr

    return getattr(rfdetr, VARIANTS[variant])


def _install_session_cap_patches(tracker: SessionEpochTracker, log) -> list[tuple[type, str, object]]:
    """Temporarily hook Lightning Trainer fit/test to pause cleanly after ``tracker.max_session_epochs``."""
    trainer_mods: list[tuple[type, type]] = []
    seen: set[int] = set()
    for mod_name in ("pytorch_lightning", "lightning.pytorch"):
        try:
            mod = __import__(mod_name, fromlist=["Trainer", "Callback"])
            t_cls, cb_cls = mod.Trainer, mod.Callback
        except Exception:
            continue
        if id(t_cls) not in seen:
            seen.add(id(t_cls))
            trainer_mods.append((t_cls, cb_cls))

    saved: list[tuple[type, str, object]] = []
    for t_cls, cb_cls in trainer_mods:
        class _CapCallback(cb_cls):
            def on_train_epoch_end(self, trainer, pl_module) -> None:
                if tracker.on_epoch_end(trainer):
                    log.info(
                        "Session epoch cap reached (%d/%d epochs, +%d this session) — stopping cleanly after checkpoint save.",
                        tracker.completed_epochs,
                        tracker.total_epochs,
                        tracker.ran_epochs,
                    )

        orig_fit = t_cls.fit
        orig_test = t_cls.test
        saved.append((t_cls, "fit", orig_fit))
        saved.append((t_cls, "test", orig_test))

        def _wrapped_fit(self, *f_args, _orig=orig_fit, _cb_cls=_CapCallback, **f_kwargs):
            cbs = list(getattr(self, "callbacks", []) or [])
            if not any(isinstance(c, _cb_cls) for c in cbs):
                cbs.append(_cb_cls())
                self.callbacks = cbs
            return _orig(self, *f_args, **f_kwargs)

        def _wrapped_test(self, *t_args, _orig=orig_test, **t_kwargs):
            if tracker.stopped_early:
                log.info("Skipping post-fit test() because session paused early for handoff.")
                return []
            return _orig(self, *t_args, **t_kwargs)

        t_cls.fit = _wrapped_fit
        t_cls.test = _wrapped_test
    return saved


def train(
    cfg: dict,
    data_dir: Path,
    out_dir: Path,
    log,
    resume: str | None = None,
    max_session_epochs: int | None = None,
) -> Path:
    """Fine-tune from the official COCO/Objects365 checkpoint; returns the best EMA checkpoint."""
    tc = cfg["train"]
    total_epochs = int(tc["epochs"])
    model = _model_cls(cfg["variant"])(resolution=int(cfg["input"]["resolution"]))
    kwargs = dict(dataset_dir=str(data_dir), output_dir=str(out_dir), epochs=total_epochs,
                  batch_size=int(tc["batch_size"]), grad_accum_steps=int(tc.get("grad_accum", 1)),
                  lr=float(tc["lr"]), num_workers=int(tc.get("num_workers", 2)),
                  checkpoint_interval=int(tc.get("checkpoint_interval", 1)),
                  early_stopping=bool(tc.get("early_stopping", False)), seed=int(tc.get("seed", 0)))
    for k in ("lr_encoder", "warmup_epochs", "weight_decay", "eval_batch_size"):
        if k in tc:
            kwargs[k] = tc[k]
    # LR schedule (decision D13): rfdetr's "step" preset drops lr x0.1 after lr_drop epochs, default 100,
    # i.e. never within our runs. Always pass it explicitly.
    if "lr_drop" in tc:
        kwargs["lr_scheduler_kwargs"] = {"lr_drop": int(tc["lr_drop"])}
    # Multi-GPU (decision D12): Lightning DDP. batch_size is PER DEVICE, so the effective batch is
    # batch_size x grad_accum x devices; keep it at 16 (e.g. 4 x 2 x 2) to leave lr unchanged.
    if int(tc.get("devices", 1)) > 1:
        kwargs["devices"] = int(tc["devices"])
        kwargs["strategy"] = str(tc.get("strategy", "ddp"))
    if resume:
        kwargs["resume"] = resume
    log.info("rfdetr train kwargs: %s", kwargs)

    cap = int(max_session_epochs or 0)
    if cap > 0:
        tracker = SessionEpochTracker(cap, total_epochs)
        saved_patches = _install_session_cap_patches(tracker, log)
        try:
            model.train(**kwargs)
        finally:
            for cls, attr, orig in saved_patches:
                setattr(cls, attr, orig)
        if tracker.stopped_early:
            raise SessionEpochLimitReached(tracker.completed_epochs, total_epochs, out_dir)
    else:
        model.train(**kwargs)

    for name in ("checkpoint_best_ema.pth", "checkpoint_best_total.pth", "checkpoint_best_regular.pth",
                 "checkpoint.pth", "last.ckpt"):
        p = Path(out_dir) / name
        if p.exists():
            return p
    raise FileNotFoundError(f"no checkpoint written in {out_dir}")


class Predictor:
    """Batched raw-logit predictor. Input: list of uint8 CHW tensors in the 1280x720 frame."""

    score_type = "sigmoid"

    def __init__(self, cfg: dict, checkpoint: str | Path, device: torch.device | None = None,
                 amp: bool = True):
        from rfdetr.detr import RFDETR

        self.cfg = cfg
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        m = RFDETR.from_checkpoint(str(checkpoint))
        ctx = m.model
        self.net = ctx.model.to(self.device).eval()
        self.res = int(ctx.resolution)
        self.mean = torch.tensor(m.means, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(m.stds, device=self.device).view(1, 3, 1, 1)
        self.class_names = list(ctx.class_names or [])
        self.amp = amp and self.device.type == "cuda"
        p = cfg["predict"]
        self.t_low, self.top_n = float(p.get("t_low", 0.05)), int(p.get("top_n", 300))

    @torch.no_grad()
    def predict_batch(self, imgs: list[torch.Tensor]) -> list[dict]:
        x = torch.stack(imgs).to(self.device, non_blocking=True).float().div_(255)
        x = F.interpolate(x, size=(self.res, self.res), mode="bilinear", align_corners=False)
        x = (x - self.mean) / self.std
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp):
            out = self.net(x)
        logits = out["pred_logits"].float()
        if logits.shape[-1] < NUM_CLASSES:
            raise ValueError(f"model head has {logits.shape[-1]} logits < {NUM_CLASSES}")
        probs = logits.sigmoid()[..., :NUM_CLASSES]  # extra slots (if any) are unused classes
        cx, cy, w, h = out["pred_boxes"].float().unbind(-1)
        boxes = torch.stack([(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H], -1)
        probs, boxes = probs.cpu().numpy(), boxes.cpu().numpy()
        return [select_per_query(boxes[i], probs[i], self.t_low, self.top_n) for i in range(len(imgs))]


__all__ = ["train", "Predictor", "np"]
