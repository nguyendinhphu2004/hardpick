"""Q5b: build and LOCK the exploratory DIV-CMT list (research/docs/PLAN.md section 12, decisions.md E7).

Parameters are fixed in the PLAN before any DIV-CMT model exists: K_c = 100 DINOv2 clusters over ALL of U, trim the 2%
farthest images of every cluster, quota per cluster ~ size^0.5 * mean_S_cmt^0.5, top S_cmt inside every cluster,
k-means seed 0, near-duplicates (pHash Hamming <= 4) never together. No labels are read to build the list.

The 25 lists locked in Q3 are NOT touched: the new list is ADDED to manifest.json (with its own run id) and one
descriptive row (reads GT counts, after locking) is appended to stats.csv.

    .venvs/torchvision/bin/python research/scripts/31_select_divcmt.py [--budget 10000]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from hardsel.models.common import split_image_ids  # noqa: E402
from hardsel.selection import dup_neighbours, kmeans, select_cmt_in_clusters  # noqa: E402
from hardsel.utils import RunContext, get_paths  # noqa: E402


def sha(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="U")
    ap.add_argument("--scores", default="q3")
    ap.add_argument("--embedding", default="dinov2_vits14")
    ap.add_argument("--budget", type=int, default=10000)
    ap.add_argument("--clusters", type=int, default=100)
    ap.add_argument("--trim", type=float, default=0.02)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="selections")
    args = ap.parse_args()

    with RunContext("select", config=vars(args), tag=f"{args.split}-divcmt-q5b") as run:
        paths = get_paths()
        ids = split_image_ids(args.split)
        sc = pd.read_parquet(paths["artifacts"] / "scores" / f"{args.split}_scores_{args.scores}.parquet")
        if set(sc.index) != set(ids):
            raise RuntimeError("scores do not cover the split exactly")
        emb_file = paths["artifacts"] / "embeddings" / f"{args.split}_{args.embedding}.npy"
        emb = np.load(emb_file).astype(np.float32)
        emb_ids = Path(str(emb_file) + ".ids.txt").read_text(encoding="utf-8").split("\n")
        if emb_ids != ids:
            raise RuntimeError("embedding rows do not follow the split order")
        nb = dup_neighbours(pd.read_parquet(paths["data_processed"] / "near_duplicates.parquet"))
        nb = {k: v for k, v in nb.items() if k in set(ids)}

        lab, _, d2 = kmeans(emb, args.clusters, seed=args.seed)
        sizes = np.bincount(lab, minlength=args.clusters)
        run.log.info("k-means K=%d on %d images: cluster sizes min %d / median %d / max %d", args.clusters, len(ids),
                     sizes.min(), int(np.median(sizes)), sizes.max())
        sel = select_cmt_in_clusters(emb_ids, lab, d2, sc["s_cmt"], args.budget, trim=args.trim, alpha=args.alpha,
                                     neighbours=nb)
        assert len(sel) == len(set(sel)) == args.budget

        name = f"div-cmt_{args.budget}"
        out = paths["splits"] / args.out
        mf_path = out / "manifest.json"
        mf = json.loads(mf_path.read_text(encoding="utf-8"))
        if name in mf["lists"]:
            raise RuntimeError(f"{name} is already locked in {mf_path}; refusing to overwrite")
        (out / f"{name}.txt").write_bytes("\n".join(sel).encode("utf-8"))  # LF also on Windows (server checks SHA)
        mf["lists"][name] = {"n": len(sel), "sha256": sha(sel), "run_id": run.run_id, "exploratory": "Q5b",
                             "params": {k: getattr(args, k) for k in ("clusters", "trim", "alpha", "seed")}}
        mf_path.write_bytes(json.dumps(mf, indent=2).encode("utf-8"))
        run.log_metrics({"locked": {name: mf["lists"][name]}}, step="lock")
        per_cluster = pd.Series(lab, index=emb_ids).loc[sel].value_counts()
        run.log.info("clusters used %d / %d; images per cluster min %d / median %d / max %d", len(per_cluster),
                     args.clusters, per_cluster.min(), int(per_cluster.median()), per_cluster.max())

        # ---- after locking: descriptive row (reads GT counts), same columns as Q3 stats.csv
        im = pd.read_parquet(paths["data_processed"] / "images.parquet").set_index("image_id")
        sub = im.loc[sel]
        r = {"list": name, "n_images": len(sel), "n_boxes": int(sub["n_gt"].sum()),
             "gt_per_image": round(float(sub["n_gt"].mean()), 2),
             "night": round(float((sub["timeofday"] == "night").mean()), 4),
             "rainy_snowy": round(float(sub["weather"].isin(["rainy", "snowy"]).mean()), 4),
             "small_per_image": round(float(sub["n_small"].mean()), 2),
             "zero_gt": int((sub["n_gt"] == 0).sum()),
             "mean_s_cmt": round(float(sc.loc[sel, "s_cmt"].mean()), 4)}
        for c in [c for c in im.columns if c.startswith("count_")]:
            r[c.replace("count_", "n_")] = int(sub[c].sum())
        st = pd.read_csv(out / "stats.csv", index_col="list")
        st.loc[name] = pd.Series(r).drop("list")
        st.to_csv(out / "stats.csv", lineterminator="\n")
        cols = ["n_images", "n_boxes", "gt_per_image", "night", "rainy_snowy", "mean_s_cmt"]
        run.log.info("stats:\n%s", st.loc[["rnd-s0_10000", "cmt-div_10000", "div_10000", name], cols].to_string())
        run.main_metric = (f"{name} locked: {r['gt_per_image']} GT/img, night {r['night']:.1%}, "
                           f"{r['n_boxes']} boxes, {len(per_cluster)} clusters")


if __name__ == "__main__":
    main()
