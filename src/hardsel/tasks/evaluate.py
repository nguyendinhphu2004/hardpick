"""Evaluate the trained arms of a webapp project on its locked test split T (stage "evaluate").

    .venvs/rfdetr/Scripts/python.exe scripts/57_eval_workspace.py --workspace workspaces/<id> --arms obj-cmt_101,rnd-s0_101

For every arm that has a checkpoint (models/<arm>/state.json): predict T through the same 1280x720 letterbox the training used, then
COCO-evaluate against the test GT (gt/gt.parquet, the only place T labels live). Writes evaluation/results.json with, per arm, the number
of epochs it was trained for, mAP, AP50, AP75 and per-class AP, plus the chosen-minus-random difference and whether the comparison is
fair (same epochs on both arms). It never trains and never writes into models/.
Environment: HARDPICK_BATCH_SCALE as in the other stages. The last line printed is `@@metrics {json}`.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
import time
from pathlib import Path

from hardsel.utils.paths import project_root  # noqa: E402
REPO = project_root()
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from hardsel import device as DV  # noqa: E402
from hardsel import protocol as HP  # noqa: E402

CLASSES = ["pedestrian", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle", "traffic light", "traffic sign"]
H, W = 720, 1280


def coco_gt(ids: list[str], gt: pd.DataFrame) -> dict:
    by = {k: g for k, g in gt.groupby("image_id")}
    images, anns = [], []
    for k, i in enumerate(ids):
        images.append({"id": k, "width": W, "height": H})
        for b in by.get(i, pd.DataFrame(columns=gt.columns)).itertuples():
            w, h = float(b.x2 - b.x1), float(b.y2 - b.y1)
            if w > 0 and h > 0:
                anns.append({"id": len(anns), "image_id": k, "category_id": int(b.label), "bbox": [float(b.x1), float(b.y1), w, h], "area": w * h, "iscrowd": 0})
    return {"images": images, "annotations": anns, "categories": [{"id": c, "name": n} for c, n in enumerate(CLASSES)]}


def score(dets: list[dict], gt_dict: dict) -> dict:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = gt_dict
        gt.createIndex()
    if not dets or not gt_dict["annotations"]:
        return {"mAP": 0.0, "AP50": 0.0, "AP75": 0.0, "per_class": {}}
    with contextlib.redirect_stdout(io.StringIO()):
        dt = gt.loadRes(dets)
        ev = COCOeval(gt, dt, "bbox")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    s = ev.stats
    per = {}
    prec = ev.eval["precision"]
    for k, cid in enumerate(ev.params.catIds):
        p = prec[:, :, k, 0, -1]
        if (p > -1).any():
            per[CLASSES[cid]] = round(float(p[p > -1].mean()), 4)
    return {"mAP": round(float(s[0]), 4), "AP50": round(float(s[1]), 4), "AP75": round(float(s[2]), 4), "per_class": per}


def find_weights(arm_dir: Path, state: dict) -> Path:
    """The file RF-DETR can load for prediction: the best EMA weights if the run wrote them, else the newest checkpoint."""
    run = arm_dir / "run"
    for name in ("checkpoint_best_ema.pth", "checkpoint_best_total.pth", "checkpoint_best_regular.pth", "checkpoint.pth"):
        if (run / name).exists():
            return run / name
    if state.get("checkpoint") and (run / state["checkpoint"]).exists():
        return run / state["checkpoint"]
    raise FileNotFoundError(f"no checkpoint in {run}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--arms", required=True)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--job", default="")
    a = ap.parse_args(argv)
    ws = Path(a.workspace).resolve()
    from hardsel.models import get_adapter
    from hardsel.models.common import load_model_cfg
    from hardsel.models.letterbox import LetterboxFiles

    cfg = load_model_cfg("configs/models/ds_rfdetr_m.yaml")
    table = pd.read_parquet(ws / "images.parquet").set_index("image_id")
    ids = (ws / "splits" / "T.txt").read_text(encoding="utf-8").split()
    gt = pd.read_parquet(ws / "gt" / "gt.parquet")
    missing = [i for i in ids if i not in set(gt["image_id"]) and i not in set(json.loads((ws / "gt" / "images.json").read_text(encoding="utf-8")))]
    if missing:
        print(f"error: {len(missing)} of the {len(ids)} test images have no labels (for example {table.at[missing[0], 'file']}). Import the test labels first.", flush=True)
        sys.exit(2)
    gt_dict = coco_gt(ids, gt)
    index = {i: k for k, i in enumerate(ids)}
    scale = float(os.environ.get("HARDPICK_BATCH_SCALE", "1"))
    bs = max(1, int(a.batch_size * scale))
    out: dict = {"n_test_images": len(ids), "n_test_boxes": len(gt_dict["annotations"]), "arms": {}, "time": time.time()}
    arms = [x for x in a.arms.split(",") if x]
    ad = get_adapter(cfg["framework"])
    for n, arm in enumerate(arms):
        HP.progress(n, len(arms), f"evaluating {arm}")
        arm_dir = ws / "models" / arm
        state = json.loads((arm_dir / "state.json").read_text(encoding="utf-8"))
        weights = find_weights(arm_dir, state)
        pred = ad.Predictor(cfg, weights)
        ds = LetterboxFiles(ids, table)
        dets, t0 = [], time.time()
        for s in range(0, len(ids), bs):
            batch = [ds[i] for i in range(s, min(s + bs, len(ids)))]
            res = pred.predict_batch([b[1] for b in batch])
            for (iid, _), r in zip(batch, res):
                for box, sc, lab in zip(r["boxes"], r["scores"], r["labels"]):
                    dets.append({"image_id": index[iid], "category_id": int(lab), "bbox": [float(box[0]), float(box[1]), float(box[2] - box[0]), float(box[3] - box[1])], "score": float(sc)})
            HP.progress(n, len(arms), f"{arm}: {min(s + bs, len(ids))}/{len(ids)} test images")
        r = score(dets, gt_dict)
        r.update({"epochs": int(state.get("epochs_done", 0)), "weights": weights.name, "n_train": state.get("n_train"), "predict_s": round(time.time() - t0, 1)})
        out["arms"][arm] = r
        print(f"[eval] {arm}: epochs {r['epochs']}, mAP {r['mAP']:.4f}, AP50 {r['AP50']:.4f} on {len(ids)} test images", flush=True)
        del pred
        DV.empty_cache(DV.pick())
    names = list(out["arms"])
    if len(names) == 2:
        x, y = out["arms"][names[0]], out["arms"][names[1]]
        out["difference"] = {"first": names[0], "second": names[1], "mAP": round(x["mAP"] - y["mAP"], 4), "AP50": round(x["AP50"] - y["AP50"], 4),
                             "same_epochs": x["epochs"] == y["epochs"]}
    (ws / "evaluation").mkdir(exist_ok=True)
    tmp = ws / "evaluation" / "results.json.tmp"
    tmp.write_text(json.dumps(out, indent=1), encoding="utf-8")
    os.replace(tmp, ws / "evaluation" / "results.json")
    HP.progress(len(arms), len(arms), f"done")
    HP.metrics({"n_test_images": len(ids), "arms": {k: {"epochs": v["epochs"], "mAP": v["mAP"], "AP50": v["AP50"]} for k, v in out["arms"].items()},
                                     "peak_vram_gb": DV.peak_vram_gb(DV.pick()), "device": DV.pick().type})


if __name__ == "__main__":
    main()
