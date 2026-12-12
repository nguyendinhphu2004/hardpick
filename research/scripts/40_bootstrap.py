"""Q5 analysis step 1: paired bootstrap of T mAP for every Q5 / Q5b run (preregistration section 4).

1. For every run: pycocotools evaluate() once on its T prediction cache, packed by hardsel.evaluation.coco_boot
   (cached in research/outputs/analysis/packs/). The packed mAP with all weights 1 must equal pycocotools' own mAP.
2. B paired bootstrap draws of the T images (same draws for every run). In every draw: mAP, AP50, per-class AP,
   rare-class AP (mean of rider, motorcycle, bicycle) and mAP on the slices night, rainy/snowy and the densest
   decile (top 10% of T images by GT boxes).
Output: research/outputs/analysis/<out>_bootstrap.parquet (default out = q5; long table; boot = -1 is the point estimate on the full T).
Run ids that start with "q5d-" or "q6-" read T_orig_<id>.parquet; all others read T_orig_q5-<id>.parquet. The draws depend only on
--seed and the number of T images, so every output file uses the same resamples and runs can be compared across files.
Conclusions (delta, Holm, preregistered rules) are computed by research/scripts/41_q5_tables.py.

    .venvs/torchvision/Scripts/python.exe research/scripts/40_bootstrap.py [--boots 1000]
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from hardsel.data.predictions import PredictionCache  # noqa: E402
from hardsel.evaluation.coco_boot import TorchPack, evaluate_dets, pack_cocoeval, weighted_ap  # noqa: E402
from hardsel.utils import RunContext, get_paths  # noqa: E402

RUNS = ["rnd-s0", "rnd-s1", "rnd-s2", "rnd-isobox", "cmt-div-s0", "cmt-div-s1", "cmt", "cnt", "ent", "div",
        "div-cmt-s0", "div-cmt-s1"]
RARE = (1, 6, 7)  # rider, motorcycle, bicycle


def load_pack(gt, name2id, run: str, cache_dir: Path, pack_dir: Path, log):
    pf = pack_dir / f"{run}.pkl"
    if pf.exists():
        return pickle.loads(pf.read_bytes())
    t0 = time.time()
    fname = f"T_orig_{run}.parquet" if run.startswith(("q5d-", "q6-")) else f"T_orig_q5-{run}.parquet"
    cache = PredictionCache.read(cache_dir / fname)
    df = cache.df[cache.df["image_id"].isin(name2id)]
    dets = [{"image_id": name2id[r.image_id], "category_id": int(r.label),
             "bbox": [float(r.x1), float(r.y1), float(r.x2 - r.x1), float(r.y2 - r.y1)], "score": float(r.score)}
            for r in df.itertuples()]
    ev = evaluate_dets(gt, dets, [name2id[i] for i in cache.image_ids if i in name2id])
    pack = pack_cocoeval(ev)
    with contextlib.redirect_stdout(io.StringIO()):
        ev.accumulate()
        ev.summarize()
    official = float(ev.stats[0])
    mine = weighted_ap(pack)["mAP"]
    if abs(official - mine) > 1e-9:
        raise RuntimeError(f"{run}: packed mAP {mine} != pycocotools {official}")
    log.info("%s: %d dets, pycocotools mAP %.4f = packed %.4f (%.0f s)", run, len(dets), official, mine,
             time.time() - t0)
    pack_dir.mkdir(parents=True, exist_ok=True)
    pf.write_bytes(pickle.dumps(pack, protocol=pickle.HIGHEST_PROTOCOL))
    return pack


def metrics(ap_fn, w: np.ndarray, masks: dict[str, np.ndarray]) -> dict[str, float]:
    r = ap_fn(w)
    out = {"mAP": r["mAP"], "AP50": r["AP50"]}
    for c, v in r["per_class"].items():
        out[f"AP_cls{c}"] = v
    out["AP_rare"] = float(np.nanmean([r["per_class"][c] for c in RARE]))
    for name, m in masks.items():
        out[f"mAP_{name}"] = ap_fn(w * m)["mAP"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boots", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--runs", nargs="+", default=RUNS)
    ap.add_argument("--out", default="q5", help="output stem: research/outputs/analysis/<out>_bootstrap.parquet")
    args = ap.parse_args()

    tag = f"T-q5-B{args.boots}" + (f"-{args.runs[0]}" if len(args.runs) == 1 else "")  # parallel packing: own run dir
    with RunContext("bootstrap", config=vars(args), tag=tag) as run:
        from pycocotools.coco import COCO

        paths = get_paths()
        with contextlib.redirect_stdout(io.StringIO()):
            gt = COCO(str(paths["data_processed"] / "coco" / "T.json"))
        name2id = {im["bdd_name"]: im["id"] for im in gt.dataset["images"]}
        out_dir = paths["artifacts"] / "analysis"
        packs = {r: load_pack(gt, name2id, r, paths["artifacts"] / "cache" / "ds_rfdetr_m", out_dir / "packs", run.log)
                 for r in args.runs}
        img_ids = packs[args.runs[0]].img_ids
        if any(p.img_ids != img_ids for p in packs.values()):
            raise RuntimeError("runs were evaluated on different T image lists")

        # slices (descriptive labels of T only, never used for selection)
        info = {im["id"]: im for im in gt.dataset["images"]}
        n_gt = pd.Series(0, index=img_ids)
        n_gt.update(pd.Series([a["image_id"] for a in gt.dataset["annotations"]]).value_counts())
        dense_thr = float(np.quantile(n_gt.to_numpy(), 0.9))
        masks = {"night": np.array([info[i].get("timeofday") == "night" for i in img_ids], float),
                 "rainy_snowy": np.array([info[i].get("weather") in ("rainy", "snowy") for i in img_ids], float),
                 "dense": (n_gt.to_numpy() >= dense_thr).astype(float)}
        run.log.info("T: %d images; slices night %d, rainy/snowy %d, dense (>= %.0f GT) %d", len(img_ids),
                     *[int(masks["night"].sum()), int(masks["rainy_snowy"].sum())], dense_thr,
                     int(masks["dense"].sum()))

        import torch

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        tpacks = {r: TorchPack(pk, dev) for r, pk in packs.items()}  # exact same numbers as numpy (int64 sums)
        run.log.info("bootstrap device: %s", dev)
        rows = []
        t0 = time.time()
        for r, pk in packs.items():  # point estimate: numpy path, equals pycocotools
            rows += [{"boot": -1, "run": r, "metric": k, "value": v}
                     for k, v in metrics(lambda w, pk=pk: weighted_ap(pk, w), np.ones(len(img_ids)), masks).items()]
        rng = np.random.default_rng(args.seed)
        n = len(img_ids)
        for b in range(args.boots):
            w = np.bincount(rng.integers(0, n, n), minlength=n).astype(np.float64)
            for r, tp in tpacks.items():
                rows += [{"boot": b, "run": r, "metric": k, "value": v} for k, v in metrics(tp.weighted_ap, w, masks).items()]
            if b in (0, 9) or (b + 1) % 100 == 0:
                el = time.time() - t0
                run.log.info("boot %d/%d, %.0f s elapsed, ~%.0f min left", b + 1, args.boots, el,
                             el / (b + 1) * (args.boots - b - 1) / 60)
        df = pd.DataFrame(rows)
        out_dir.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out_dir / f"{args.out}_bootstrap.parquet")
        (out_dir / f"{args.out}_bootstrap.meta.json").write_text(json.dumps(
            {"run_id": run.run_id, "boots": args.boots, "seed": args.seed, "runs": args.runs,
             "n_images": n, "slices": {k: int(v.sum()) for k, v in masks.items()}, "dense_min_gt": dense_thr},
            indent=2), encoding="utf-8")
        pt = df[df["boot"] == -1].pivot(index="run", columns="metric", values="value")
        run.log.info("point estimates:\n%s", pt[["mAP", "AP50", "AP_rare", "mAP_night", "mAP_rainy_snowy",
                                                  "mAP_dense"]].round(4).to_string())
        run.log_metrics({"point": pt["mAP"].round(5).to_dict()}, step="point")
        run.main_metric = f"{args.boots} paired boots x {len(packs)} runs on {n} T images"


if __name__ == "__main__":
    main()
