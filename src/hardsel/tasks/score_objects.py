"""Q5d: object-level committee table for U (preregistration amendment 2026-12-09, Q5d). No labels are read.

Exactly the Q3 S_cmt pipeline (research/scripts/20_score.py: 8 mapped classes, count matching from count_matching_q3.json, floor
t_low, clusters IoU >= 0.55), but instead of aggregating to an image score it keeps one row per committee cluster:
  image_id, k (cluster index), x1..y2 (score-weighted mean of the member boxes), label (argmax of mean class mass),
  p_max, n_present, u (S_cmt cluster score), jsd_n, loc_term.
Sanity check: the top-5 mean of u per image must equal s_cmt of U_scores_q3.parquet.

    .venvs/core/Scripts/python.exe research/scripts/21_score_objects.py [--limit 2000] [--workers 6]

Output: outputs/scores/U_objects_q3.parquet
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from hardsel import BACKGROUND  # noqa: E402
from hardsel.models.common import split_image_ids  # noqa: E402
from hardsel.scoring import committee as cm  # noqa: E402
from hardsel.scoring.aggregate import aggregate  # noqa: E402
from hardsel.scoring.clustering import cluster_boxes  # noqa: E402
from hardsel.scoring.count_match import CountMatcher  # noqa: E402
from hardsel.utils import RunContext, get_paths, load_config  # noqa: E402

from hardsel.tasks import score_images as score20  # noqa: E402
MEMBERS = score20.MEMBERS


def objects_of_image(iid, ds, c):
    clusters = cluster_boxes(ds, c["cluster_iou"])
    if len(clusters) == 0:
        return None
    t = cm.build_tensors(ds, clusters)
    s = cm.s_cmt_clusters(t, c["cluster_iou"], c["lambda_loc"])
    qbar = t.q.mean(axis=1)
    cls = qbar.copy()
    cls[:, BACKGROUND] = -1.0
    w = t.p * t.present
    wsum = np.clip(w.sum(1, keepdims=True), 1e-12, None)
    box = (t.boxes * w[..., None]).sum(1) / wsum
    n = len(clusters)
    return pd.DataFrame({"image_id": iid, "k": np.arange(n, dtype=np.int32),
                         "x1": box[:, 0].astype(np.float32), "y1": box[:, 1].astype(np.float32),
                         "x2": box[:, 2].astype(np.float32), "y2": box[:, 3].astype(np.float32),
                         "label": cls.argmax(1).astype(np.int8), "p_max": t.p.max(1).astype(np.float32),
                         "n_present": t.present.sum(1).astype(np.int8), "u": s["u"].astype(np.float32),
                         "jsd_n": s["jsd_n"].astype(np.float32), "loc_term": s["loc_term"].astype(np.float32)})


def _chunk(args):
    member_dets, ids, c = args
    parts = [objects_of_image(i, [member_dets[m][i] for m in MEMBERS], c) for i in ids]
    parts = [p for p in parts if p is not None]
    return pd.concat(parts, ignore_index=True) if parts else None


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="U")
    ap.add_argument("--tag", default="q2")
    ap.add_argument("--out-tag", default="q3")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args(argv)
    cfg = load_config("configs/scoring.yaml")
    c = {k: cfg[k] for k in ("cluster_iou", "lambda_loc", "aggregation", "topk", "noisy_or_cap", "t_low")}

    with RunContext("score_objects", config={"args": vars(args), "scoring": c, "members": MEMBERS},
                    tag=f"{args.split}-{args.out_tag}") as run:
        paths = get_paths()
        ids = split_image_ids(args.split, args.limit)
        cmatch = CountMatcher.load(paths["artifacts"] / "scores" / f"count_matching_{args.out_tag}.json")
        dets = {}
        for m in MEMBERS:
            d = score20.read_cache(m, args.split, "orig", args.tag)
            if args.limit:
                d = d[d["image_id"].isin(set(ids))]
            d = d.copy()
            d["score"] = cmatch.apply(m, d["score"].to_numpy())
            d = d[d["score"] >= c["t_low"]]
            dets[m] = score20.to_dets(d, ids)
            run.log.info("%s: %.1f boxes / image after matching + floor", m, len(d) / len(ids))
        chunks = np.array_split(np.asarray(ids), max(1, args.workers * 8))
        jobs = [({m: {i: dets[m][i] for i in ch} for m in MEMBERS}, list(ch), c) for ch in chunks]
        del dets
        with ProcessPoolExecutor(args.workers) as ex:
            parts = [p for p in ex.map(_chunk, jobs) if p is not None]
        obj = pd.concat(parts, ignore_index=True)

        # sanity: top-5 mean of u per image == s_cmt of the Q3 scores
        sc = pd.read_parquet(paths["artifacts"] / "scores" / f"{args.split}_scores_{args.out_tag}.parquet")
        agg = obj.groupby("image_id")["u"].apply(lambda v: aggregate(v.to_numpy(np.float64), c["aggregation"],
                                                                      c["topk"], c["noisy_or_cap"]))
        agg = agg.reindex(ids).fillna(0.0)
        err = float(np.abs(agg.to_numpy() - sc.loc[ids, "s_cmt"].to_numpy()).max())
        run.log.info("max |top-5 mean u - s_cmt| = %.2e", err)
        if err > 1e-5:
            raise RuntimeError(f"object table does not reproduce s_cmt (max err {err})")
        conf = obj["p_max"] >= 0.5
        dst = paths["artifacts"] / "scores" / f"{args.split}_objects_{args.out_tag}.parquet"
        obj.to_parquet(dst, index=False)
        run.log_metrics({"n_objects": int(len(obj)), "n_confident": int(conf.sum()), "max_err_vs_s_cmt": err,
                         "confident_per_image": round(float(conf.sum()) / len(ids), 2), "file": str(dst)})
        run.main_metric = f"{len(obj)} clusters, {conf.sum()} with p_max>=0.5 ({conf.sum() / len(ids):.1f}/img), err {err:.1e}"


if __name__ == "__main__":
    main()
