"""Q3 step 1: score every image of U with the pretrained committee (no labels are read).

1. read the Q2 caches (orig view) of C1..C3, keep the 8 fully mapped classes (preregistration section 2);
2. label-free count matching of the scores across members (hardsel.scoring.count_match), floor t_low;
3. per image: S_cmt and its components (clusters IoU >= 0.55, JSD, top-5 mean; configs/scoring.yaml),
   and per member BoxCnt (matched score >= 0.5), S1 margin, S3 top-k entropy;
   CNT = mean BoxCnt over members; ENT = mean binary entropy of the C3 D-FINE boxes with matched score >= 0.3
   (S3 top-5 entropy saturates at ln 2 for a 300-query DETR, see decisions.md E3).

    .venvs/core/bin/python research/scripts/20_score.py [--limit 2000] [--workers 14]

Output: outputs/scores/U_scores_q3.parquet (index image_id) + outputs/scores/count_matching_q3.json.
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from hardsel.data.predictions import ImageDets  # noqa: E402
from hardsel.models.common import MAPPED_CLASSES, split_image_ids  # noqa: E402
from hardsel.scoring import score_pool  # noqa: E402
from hardsel.scoring.count_match import CountMatcher  # noqa: E402
from hardsel.utils import RunContext, get_paths, load_config  # noqa: E402

MEMBERS = ["c1_frcnn", "c2_yolox", "c3_dfine"]
ENT_MEMBER = "c3_dfine"
BOXCNT_THR = 0.5
ENT_THR = 0.3


def mean_entropy(d: ImageDets, thr: float = ENT_THR) -> float:
    p = np.clip(d.scores[d.scores >= thr].astype(np.float64), 1e-12, 1 - 1e-12)
    return float((-(p * np.log(p) + (1 - p) * np.log1p(-p))).mean()) if len(p) else 0.0


def read_cache(member: str, split: str, view: str, tag: str) -> pd.DataFrame:
    p = get_paths()["artifacts"] / "cache" / member / f"{split}_{view}_{tag}.parquet"
    df = pq.read_table(p, columns=["image_id", "x1", "y1", "x2", "y2", "score", "label"]).to_pandas()
    return df[df["label"].isin(MAPPED_CLASSES)]


def to_dets(df: pd.DataFrame, ids: list[str]) -> dict[str, ImageDets]:
    out = {i: ImageDets.empty() for i in ids}
    df = df.sort_values("image_id", kind="stable")
    keys = df["image_id"].to_numpy()
    if not len(keys):  # the member found nothing in any image (a folder of plain scenes): every image keeps no boxes
        return out
    b = df[["x1", "y1", "x2", "y2"]].to_numpy(np.float32)
    s = df["score"].to_numpy(np.float32)
    lab = df["label"].to_numpy(np.int64)
    starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
    ends = np.r_[starts[1:], len(keys)]
    for a, z in zip(starts, ends):
        if keys[a] in out:
            out[keys[a]] = ImageDets(b[a:z], s[a:z], lab[a:z])
    return out


def _score_chunk(args):
    member_dets, cfg = args
    return score_pool(member_dets, MEMBERS, cfg, tau={m: BOXCNT_THR for m in MEMBERS}, progress=False)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="U")
    ap.add_argument("--tag", default="q2", help="cache tag written by research/scripts/queue_q2.sh")
    ap.add_argument("--out-tag", default="q3")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=14)
    args = ap.parse_args(argv)
    cfg = load_config("configs/scoring.yaml")
    scfg = {k: cfg[k] for k in ("cluster_iou", "lambda_loc", "aggregation", "topk", "noisy_or_cap", "t_low")}

    with RunContext("score", config={"args": vars(args), "scoring": scfg, "members": MEMBERS,
                                     "boxcnt_thr": BOXCNT_THR, "ent_member": ENT_MEMBER, "ent_thr": ENT_THR},
                    tag=f"{args.split}-{args.out_tag}") as run:
        ids = split_image_ids(args.split, args.limit)
        raw = {m: read_cache(m, args.split, "orig", args.tag) for m in MEMBERS}
        if args.limit:
            keep = set(ids)
            raw = {m: d[d["image_id"].isin(keep)] for m, d in raw.items()}
        for m, d in raw.items():
            run.log.info("%s: %d boxes on 8 mapped classes (%.1f / image)", m, len(d), len(d) / len(ids))
        cm = CountMatcher.fit({m: d["score"].to_numpy() for m, d in raw.items()}, {m: len(ids) for m in MEMBERS})
        out_dir = get_paths()["artifacts"] / "scores"
        cm.save(out_dir / f"count_matching_{args.out_tag}.json")
        run.log_metrics({"boxes_per_image_at_raw_threshold": cm.summary()}, step="count_matching")
        dets = {}
        for m, d in raw.items():
            d = d.copy()
            d["score"] = cm.apply(m, d["score"].to_numpy())
            d = d[d["score"] >= scfg["t_low"]]
            run.log.info("%s after matching + floor %.2f: %.1f boxes / image, %.2f with score >= %.1f", m,
                         scfg["t_low"], len(d) / len(ids), (d["score"] >= BOXCNT_THR).sum() / len(ids), BOXCNT_THR)
            dets[m] = to_dets(d, ids)
        del raw
        chunks = [c for c in np.array_split(np.asarray(ids), max(1, args.workers * 4)) if len(c)]  # a small pool gives empty chunks
        jobs = [({m: {i: dets[m][i] for i in ch} for m in MEMBERS}, scfg) for ch in chunks]
        with ProcessPoolExecutor(args.workers) as ex:
            parts = []
            for k, part in enumerate(ex.map(_score_chunk, jobs)):
                parts.append(part)
                if (k + 1) % args.workers == 0:
                    run.log.info("scored %d/%d chunks", k + 1, len(jobs))
        sc = pd.concat(parts).sort_index()
        sc["cnt"] = sc[[f"boxcnt@{m}" for m in MEMBERS]].mean(axis=1)
        sc["ent"] = pd.Series({i: mean_entropy(dets[ENT_MEMBER][i]) for i in sc.index})
        dst = out_dir / f"{args.split}_scores_{args.out_tag}.parquet"
        sc.to_parquet(dst)
        desc = sc[["s_cmt", "s_cmt_jsd", "s_cmt_loc", "cnt", "ent", "n_clusters"]].describe().round(4)
        run.log.info("score summary:\n%s", desc.to_string())
        corr = sc[["s_cmt", "cnt", "ent", "n_clusters"]].corr(method="spearman").round(3)
        run.log.info("spearman:\n%s", corr.to_string())
        run.log_metrics({"n_images": int(len(sc)), "file": str(dst),
                         "spearman_scmt_cnt": float(corr.loc["s_cmt", "cnt"]),
                         "spearman_scmt_ent": float(corr.loc["s_cmt", "ent"])})
        run.main_metric = f"{len(sc)} images, rho(S_cmt, CNT)={corr.loc['s_cmt', 'cnt']:.2f}"


if __name__ == "__main__":
    main()
