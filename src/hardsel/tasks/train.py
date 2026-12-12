"""Train RF-DETR-M on the labelled images of one list of a webapp project (stage "train"), one epoch at a time, resumable.

    .venvs/rfdetr/Scripts/python.exe scripts/56_train_workspace.py --workspace workspaces/<id> --arms obj-cmt_101,rnd-s0_101 --epochs 1

Each "arm" is one list (the chosen list, then its random control). Per arm, in order:
  * the training set is the labelled images of the list (labels/labels.parquet, column "list"); the validation set is the V split
    with its GT (gt/gt.parquet). The test split T is never read here.
  * the model starts from the official COCO checkpoint, or, when models/<arm>/run holds a checkpoint, continues from it
    (resume: the optimiser, the schedule and the epoch counter are restored), up to the TOTAL number of epochs asked for.
  * a checkpoint is written after every epoch, so stopping the job loses at most the epoch in progress.
models/<arm>/state.json records what is on disk: epochs done, the checkpoint, the training settings.
The learning rate is constant (decision D13's step drop is not used: with a few epochs there is nothing to drop, and a constant rate
is what lets "train 2 more epochs" continue exactly where it stopped).
Environment: HARDPICK_BATCH_SCALE (default 1) halves the per-step batch and doubles the accumulation (same effective batch) for the
out-of-memory retry of the job runner. The last line printed is `@@metrics {json}`.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from hardsel import protocol as HP  # noqa: E402

from hardsel.utils.paths import project_root  # noqa: E402
REPO = project_root()
H, W = 720, 1280
NUM_CLASSES = 10
EFFECTIVE_BATCH = 8  # small labelled sets: ~12 optimiser steps per epoch for 100 images


def read_state(arm_dir: Path) -> dict:
    f = arm_dir / "state.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


def checkpoint_epochs(run_dir: Path) -> tuple[Path | None, int]:
    """The newest readable resumable checkpoint of a run folder and the number of epochs it holds.

    The trainer writes checkpoint_<epoch>.ckpt (epoch counted from 0) after every epoch. A file cut short by a stop in the middle of its
    writing is not a valid zip archive and is skipped, so a resume never starts from a broken file.
    """
    import re
    import zipfile
    best, best_ep = None, 0
    for f in run_dir.glob("checkpoint_*.ckpt"):
        m = re.fullmatch(r"checkpoint_(\d+)\.ckpt", f.name)
        if m and int(m.group(1)) + 1 > best_ep and f.stat().st_size > 0 and zipfile.is_zipfile(f):
            best, best_ep = f, int(m.group(1)) + 1
    return best, best_ep


def tidy_checkpoints(run_dir: Path, keep: Path | None) -> None:
    """Resumable checkpoints are about 0.5 GB each; only the newest is needed."""
    for f in run_dir.glob("checkpoint_*.ckpt"):
        if keep is None or f != keep:
            try:
                f.unlink()
            except OSError:
                pass


def record_epochs(arm_dir: Path) -> int:
    """Write what is on disk into state.json (called while training runs, so a stop keeps the finished epochs)."""
    ck, ep = checkpoint_epochs(arm_dir / "run")
    if ck is not None:
        tidy_checkpoints(arm_dir / "run", ck)  # the older ones are never needed again, and each is about 0.5 GB
    st = read_state(arm_dir)
    if ep and (st.get("epochs_done") != ep or st.get("checkpoint") != (ck.name if ck else None)):
        st.update({"epochs_done": ep, "checkpoint": ck.name if ck else None, "updated": time.time()})
        tmp = arm_dir / "state.json.tmp"
        tmp.write_text(json.dumps(st, indent=1), encoding="utf-8")
        os.replace(tmp, arm_dir / "state.json")
    return ep


def letterboxed_file(table, image_id: str, folder: Path) -> Path:
    from PIL import Image, ImageOps
    f = folder / f"{image_id}.jpg"
    if f.exists():
        return f
    r = table.loc[image_id]
    im = ImageOps.exif_transpose(Image.open(r["path"])).convert("RGB")
    if im.size != (W, H):
        canvas = Image.new("RGB", (W, H), (114, 114, 114))
        canvas.paste(im.resize((int(r["new_w"]), int(r["new_h"])), Image.BILINEAR), (int(r["pad_x"]), int(r["pad_y"])))
        im = canvas
    tmp = f.with_suffix(".tmp.jpg")
    im.save(tmp, quality=95)
    os.replace(tmp, f)
    return f


def coco_for(ids, boxes, table, folder):
    images, anns = [], []
    by = {k: g for k, g in boxes.groupby("image_id")}
    for k, i in enumerate(ids):
        images.append({"id": k, "file_name": str(letterboxed_file(table, i, folder)), "width": W, "height": H})
        g = by.get(i)
        if g is None:
            continue
        for b in g.itertuples():
            w, h = float(b.x2 - b.x1), float(b.y2 - b.y1)
            if w > 0 and h > 0:
                anns.append({"id": len(anns), "image_id": k, "category_id": int(b.label), "bbox": [float(b.x1), float(b.y1), w, h], "area": w * h, "iscrowd": 0})
    return {"images": images, "annotations": anns, "categories": [{"id": c, "name": str(c)} for c in range(NUM_CLASSES)]}


def write_dataset(ws: Path, arm: str, arm_dir: Path) -> dict:
    import pandas as pd
    table = pd.read_parquet(ws / "images.parquet").set_index("image_id")
    lab = pd.read_parquet(ws / "labels" / "labels.parquet")
    lab = lab[lab["list"] == arm]
    removed = []
    rf = ws / "selections" / "removed.json"
    if rf.exists():
        removed = json.loads(rf.read_text(encoding="utf-8"))
    ids = [i for i in (ws / "selections" / f"{arm}.txt").read_text(encoding="utf-8").split() if i not in set(removed)]
    val = (ws / "splits" / "V.txt").read_text(encoding="utf-8").split()
    gt = pd.read_parquet(ws / "gt" / "gt.parquet")
    imgs = ws / "models" / "_images"
    imgs.mkdir(parents=True, exist_ok=True)
    train = coco_for(ids, lab, table, imgs)
    valid = coco_for(val, gt, table, imgs)
    for folder, d in (("train", train), ("valid", valid), ("test", valid)):  # rfdetr also scores "test" at the end: it is V, never T
        (arm_dir / "dataset" / folder).mkdir(parents=True, exist_ok=True)
        (arm_dir / "dataset" / folder / "_annotations.coco.json").write_text(json.dumps(d), encoding="utf-8")
    return {"n_train": len(train["images"]), "n_train_boxes": len(train["annotations"]), "n_val": len(valid["images"])}


def worker(a) -> None:
    import torch

    from hardsel import device as DV

    dev = DV.pick()
    from rfdetr import RFDETRMedium

    ws = Path(a.workspace).resolve()
    arm_dir = ws / "models" / a.arm
    run_dir = arm_dir / "run"
    arm_dir.mkdir(parents=True, exist_ok=True)
    scale = float(os.environ.get("HARDPICK_BATCH_SCALE", "1"))
    bs = max(1, int(a.batch_size * scale))
    accum = max(1, round(EFFECTIVE_BATCH / bs))
    info = write_dataset(ws, a.arm, arm_dir)
    ckpt, done = checkpoint_epochs(run_dir) if run_dir.exists() else (None, 0)
    print(f"[train] arm {a.arm}: {info['n_train']} images, {info['n_train_boxes']} boxes; validation {info['n_val']} images; "
          f"batch {bs} x {accum}; already trained {done} epoch(s), target {a.epochs}", flush=True)
    if done >= a.epochs:
        print(f"[train] arm {a.arm}: nothing to do ({done} epochs already trained)", flush=True)
    else:
        from hardsel import model_store
        model = RFDETRMedium(resolution=a.resolution, pretrain_weights=str(model_store.path("rfdetr_m_coco")))
        kw = dict(dataset_dir=str(arm_dir / "dataset"), output_dir=str(run_dir), epochs=a.epochs, batch_size=bs, grad_accum_steps=accum, lr=1e-4,
                  num_workers=2, checkpoint_interval=1, device=str(dev), early_stopping=False, seed=a.seed, lr_scheduler_kwargs={"lr_drop": 10_000})
        if ckpt is not None:
            kw["resume"] = str(ckpt)
            print(f"[train] resuming from {ckpt.name} at epoch {done}", flush=True)
        t0 = time.time()
        model.train(**kw)
        ckpt, done = checkpoint_epochs(run_dir)
        tidy_checkpoints(run_dir, ckpt)
        st = read_state(arm_dir)
        st.update({"arm": a.arm, "epochs_done": done, "checkpoint": ckpt.name if ckpt else None, "n_train": info["n_train"], "n_val": info["n_val"],
                   "batch": bs, "grad_accum": accum, "resolution": a.resolution, "seed": a.seed, "updated": time.time(),
                   "train_s": round(st.get("train_s", 0) + time.time() - t0, 1),
                   "device": dev.type, "peak_vram_gb": round(max(st.get("peak_vram_gb") or 0, DV.peak_vram_gb(dev) or 0), 2) if DV.is_cuda(dev) else None})
        (arm_dir / "state.json").write_text(json.dumps(st, indent=1), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    # the trainer's progress bar prints box-drawing characters: a redirected stdout on Windows is cp1252 and would crash it
    os.environ["PYTHONUTF8"] = "1"
    os.environ["PYTHONIOENCODING"] = "utf-8"
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--arms", required=True, help="comma separated list names, trained one after the other")
    ap.add_argument("--epochs", type=int, default=1, help="TOTAL epochs wanted per arm (an arm that has more is left alone)")
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--resolution", type=int, default=576)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--worker", action="store_true", help="internal: train the single arm in --arms in this process")
    ap.add_argument("--job", default="")
    a = ap.parse_args(argv)
    if a.worker:
        a.arm = a.arms
        worker(a)
        return
    arms = [x for x in a.arms.split(",") if x]
    t0 = time.time()
    ws = Path(a.workspace).resolve()
    start = {arm: checkpoint_epochs(ws / "models" / arm / "run")[1] for arm in arms}
    total = sum(max(0, a.epochs - start[arm]) for arm in arms)
    for arm in arms:
        if start[arm] >= a.epochs:
            print(f"[train] {arm}: already has {start[arm]} epoch(s), nothing to do", flush=True)
    for arm in arms:
        if start[arm] >= a.epochs:
            record_epochs(ws / "models" / arm)
            continue
        argv = [sys.executable, "-u", "-m", "hardsel.worker", "train", "--workspace", str(ws), "--arms", arm, "--epochs", str(a.epochs),
                "--batch-size", str(a.batch_size), "--resolution", str(a.resolution), "--seed", str(a.seed), "--worker"]
        # one process per arm: the GPU memory of the first is fully released before the second starts
        proc = subprocess.Popen(argv, cwd=REPO)
        last = -1
        while proc.poll() is None:
            time.sleep(3)
            ep = record_epochs(ws / "models" / arm)
            done_all = sum(max(0, min(a.epochs, (ep if x == arm else checkpoint_epochs(ws / "models" / x / "run")[1])) - start[x]) for x in arms)
            if done_all != last:
                last = done_all
                HP.progress(done_all, total, f"{arm}: {ep} of {a.epochs} epochs")
        if proc.returncode:
            sys.exit(proc.returncode)
        record_epochs(ws / "models" / arm)
    HP.progress(total, total, f"done")
    states = {arm: read_state(Path(a.workspace) / "models" / arm) for arm in arms}
    HP.metrics({"arms": {k: {"epochs_done": v.get("epochs_done"), "train_s": v.get("train_s"), "peak_vram_gb": v.get("peak_vram_gb")} for k, v in states.items()},
                                     "wall_s": round(time.time() - t0, 1), "peak_vram_gb": max([v.get("peak_vram_gb") or 0 for v in states.values()] or [0]), "batch_size": a.batch_size,
                "device": next((v.get("device") for v in states.values() if v.get("device")), None)})


if __name__ == "__main__":
    main()
