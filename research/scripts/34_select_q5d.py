"""Q5d: build and LOCK the four exploratory lists (preregistration amendment 2026-12-09, Q5d). No labels are read to
build a list; GT counts are read only after locking, for the descriptive stats.csv row.

  cmt-n      S_mean = mean u over committee objects (p_max >= 0.5), selected like CMT-DIV (2x shortlist, k-means)
  div-cmt-h  hierarchical k-means 5000/500/50 on DINOv2 + balanced top-down quotas, top S_cmt per leaf
  div-cmt-s  DIV-CMT with SigLIP 2 image embeddings (needs research/outputs/embeddings/U_siglip2_base.npy)
  obj-cmt    concept cover + residual concept risk over committee-object crops (needs U_objects_dinov2_vits14.npy)

    .venvs/torchvision/bin/python research/scripts/34_select_q5d.py --method cmt-n [--budget 10000]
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
from hardsel.selection import dup_neighbours, select_div_cmt, select_top_div  # noqa: E402
from hardsel.selection.q5d import (concept_difficulty, concepts_per_class, select_concept_cover,  # noqa: E402
                                   select_div_cmt_h)
from hardsel.utils import RunContext, get_paths  # noqa: E402

P_MIN = 0.5


def sha(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def load_emb(paths, split, name, ids):
    f = paths["artifacts"] / "embeddings" / f"{split}_{name}.npy"
    emb = np.load(f).astype(np.float32)
    if Path(str(f) + ".ids.txt").read_text(encoding="utf-8").split("\n") != ids:
        raise RuntimeError(f"{f.name}: rows do not follow the split order")
    return emb


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["cmt-n", "div-cmt-h", "div-cmt-s", "obj-cmt"])
    ap.add_argument("--split", default="U")
    ap.add_argument("--scores", default="q3")
    ap.add_argument("--budget", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="selections")
    args = ap.parse_args()

    with RunContext("select", config=vars(args), tag=f"{args.split}-{args.method}-q5d") as run:
        paths = get_paths()
        name = f"{args.method}_{args.budget}"
        out = paths["splits"] / args.out
        mf_path = out / "manifest.json"
        mf = json.loads(mf_path.read_text(encoding="utf-8"))
        if name in mf["lists"]:
            raise RuntimeError(f"{name} is already locked in {mf_path}; refusing to overwrite")
        ids = split_image_ids(args.split)
        sc = pd.read_parquet(paths["artifacts"] / "scores" / f"{args.split}_scores_{args.scores}.parquet")
        if set(sc.index) != set(ids):
            raise RuntimeError("scores do not cover the split exactly")
        nb = dup_neighbours(pd.read_parquet(paths["data_processed"] / "near_duplicates.parquet"))
        nb = {k: v for k, v in nb.items() if k in set(ids)}
        info: dict = {}
        params: dict = {"seed": args.seed}

        if args.method == "cmt-n":
            obj = pd.read_parquet(paths["artifacts"] / "scores" / f"{args.split}_objects_{args.scores}.parquet",
                                  columns=["image_id", "u", "p_max"])
            obj = obj[obj["p_max"] >= P_MIN]
            s_mean = obj.groupby("image_id")["u"].mean().reindex(ids).fillna(0.0)
            info["spearman_smean_scmt"] = float(s_mean.corr(sc.loc[ids, "s_cmt"], method="spearman"))
            info["spearman_smean_cnt"] = float(s_mean.corr(sc.loc[ids, "cnt"], method="spearman"))
            emb = load_emb(paths, args.split, "dinov2_vits14", ids)
            sel = select_top_div(s_mean, emb, ids, args.budget, factor=2, seed=args.seed, neighbours=nb)
            params.update(score="mean u over objects p_max>=0.5", shortlist_factor=2)
        elif args.method == "div-cmt-h":
            emb = load_emb(paths, args.split, "dinov2_vits14", ids)
            ks = (5000, 500, 50)
            sel, info = select_div_cmt_h(sc["s_cmt"], emb, ids, args.budget, ks=ks, seed=args.seed, neighbours=nb)
            params.update(levels=list(ks), leaf_score="s_cmt", resampling=False)
        elif args.method == "div-cmt-s":
            emb = load_emb(paths, args.split, "siglip2_base", ids)
            sel = select_div_cmt(sc["s_cmt"], emb, ids, args.budget, n_clusters=100, trim=0.02, alpha=0.5,
                                 seed=args.seed, neighbours=nb)
            params.update(embedding="google/siglip2-base-patch16-224", clusters=100, trim=0.02, alpha=0.5)
        else:  # obj-cmt
            f = paths["artifacts"] / "embeddings" / f"{args.split}_objects_dinov2_vits14.npy"
            oemb = np.load(f).astype(np.float32)
            keys = pd.read_parquet(str(f) + ".keys.parquet")
            obj = pd.read_parquet(paths["artifacts"] / "scores" / f"{args.split}_objects_{args.scores}.parquet",
                                  columns=["image_id", "k", "label", "u"])
            keys = keys.merge(obj, on=["image_id", "k"], how="left", validate="one_to_one")
            if keys["u"].isna().any() or len(keys) != len(oemb):
                raise RuntimeError("object embeddings and object table do not match")
            concept, tab = concepts_per_class(oemb, keys["label"].to_numpy(), seed=args.seed)
            run.log.info("concepts per pseudo-class:\n%s", tab.to_string(index=False))
            D = concept_difficulty(concept, keys["u"].to_numpy())
            img_concepts = {i: g for i, g in pd.Series(concept).groupby(keys["image_id"].to_numpy())}
            img_concepts = {i: v.to_numpy() for i, v in img_concepts.items()}
            sel, info = select_concept_cover(img_concepts, D, args.budget, neighbours=nb)
            info["concept_table"] = tab.to_dict(orient="records")
            params.update(k_rule="clip(round(sqrt(n_c)/4), 8, 128)", min_size=10, difficulty="1+pct rank mean u",
                          objects="p_max>=0.5, side>=8px", crop="112px, pad 10%, mean patch tokens")
        assert len(sel) == len(set(sel)) == args.budget
        run.log_metrics({"selector_info": info}, step="select")

        (out / f"{name}.txt").write_bytes("\n".join(sel).encode("utf-8"))  # LF on every OS (server checks SHA)
        mf["lists"][name] = {"n": len(sel), "sha256": sha(sel), "run_id": run.run_id, "exploratory": "Q5d",
                             "params": params}
        mf_path.write_bytes(json.dumps(mf, indent=2).encode("utf-8"))
        run.log_metrics({"locked": {name: mf["lists"][name]}}, step="lock")

        # ---- after locking: descriptive row (reads GT counts), same columns as stats.csv
        im = pd.read_parquet(paths["data_processed"] / "images.parquet").set_index("image_id")
        sub = im.loc[sel]
        r = {"n_images": len(sel), "n_boxes": int(sub["n_gt"].sum()),
             "gt_per_image": round(float(sub["n_gt"].mean()), 2),
             "night": round(float((sub["timeofday"] == "night").mean()), 4),
             "rainy_snowy": round(float(sub["weather"].isin(["rainy", "snowy"]).mean()), 4),
             "small_per_image": round(float(sub["n_small"].mean()), 2),
             "zero_gt": int((sub["n_gt"] == 0).sum()),
             "mean_s_cmt": round(float(sc.loc[sel, "s_cmt"].mean()), 4)}
        for c in [c for c in im.columns if c.startswith("count_")]:
            r[c.replace("count_", "n_")] = int(sub[c].sum())
        st = pd.read_csv(out / "stats.csv", index_col="list")
        st.loc[name] = pd.Series(r)
        st.to_csv(out / "stats.csv", lineterminator="\n")
        ref = [x for x in ["rnd-s0_10000", "cmt-div_10000", "div-cmt_10000", name] if x in st.index]
        cols = ["n_boxes", "gt_per_image", "night", "rainy_snowy", "mean_s_cmt"]
        run.log.info("stats:\n%s", st.loc[ref, cols].to_string())
        overlap = {x: round(len(set(sel) & set((out / f"{x}.txt").read_text(encoding="utf-8").split("\n"))) / len(sel), 4)
                   for x in ["cmt-div_10000", "div-cmt_10000", "cnt_10000", "rnd-s0_10000"]}
        run.log_metrics({"overlap": overlap, "stats": r}, step="describe")
        run.main_metric = (f"{name} locked: {r['gt_per_image']} GT/img, night {r['night']:.1%}, "
                           f"overlap div-cmt {overlap['div-cmt_10000']:.0%} cmt-div {overlap['cmt-div_10000']:.0%}")


if __name__ == "__main__":
    main()
