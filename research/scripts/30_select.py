"""Q3 step 2: build and LOCK the image lists of every selector and budget (research/docs/PLAN.md section 4).

Selectors (no labels): RND (3 draws), CMT (top S_cmt), CMT-DIV (top-2B S_cmt -> DINOv2 k-means K=B -> best per
cluster; primary method), ENT (D-FINE mean entropy), CNT (committee box count), DIV (DINOv2 k-means, closest to
centroid). Near-duplicates (pHash Hamming <= 4) are never selected together.
After locking, one extra evaluation construct is built: RND_ISOBOX, random images until the number of GT boxes
equals that of CMT-DIV@10k (labelling-cost-matched control, preregistration H3) - this one reads GT counts.

    .venvs/torchvision/bin/python research/scripts/30_select.py [--budgets 2500 5000 10000]

Output: research/data/splits/selections/<method>_<B>.txt, manifest.json (sha256 of every list), stats.csv (descriptive,
computed only after the lists are written).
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
from hardsel.selection import (dup_neighbours, select_div, select_random, select_top,  # noqa: E402
                               select_top_div)
from hardsel.utils import RunContext, get_paths  # noqa: E402

RND_SEEDS = (0, 1, 2)


def sha(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="U")
    ap.add_argument("--scores", default="q3")
    ap.add_argument("--embedding", default="dinov2_vits14")
    ap.add_argument("--budgets", type=int, nargs="+", default=[2500, 5000, 10000])
    ap.add_argument("--out", default="selections")
    args = ap.parse_args()

    with RunContext("select", config=vars(args), tag=f"{args.split}-{args.scores}") as run:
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
        run.log.info("%d images, %d with a near-duplicate in the split", len(ids), len(nb))

        out = paths["splits"] / args.out
        out.mkdir(parents=True, exist_ok=True)
        lists: dict[str, list[str]] = {}
        for B in args.budgets:
            for s in RND_SEEDS:
                lists[f"rnd-s{s}_{B}"] = select_random(ids, B, seed=s, neighbours=nb)
            lists[f"cmt_{B}"] = select_top(sc["s_cmt"], B, nb)
            lists[f"ent_{B}"] = select_top(sc["ent"], B, nb)
            lists[f"cnt_{B}"] = select_top(sc["cnt"], B, nb)
            lists[f"cmt-div_{B}"] = select_top_div(sc["s_cmt"], emb, emb_ids, B, factor=2, seed=0, neighbours=nb)
            run.log.info("budget %d: CMT-DIV done", B)
            lists[f"div_{B}"] = select_div(emb, emb_ids, B, seed=0, neighbours=nb)
            run.log.info("budget %d: DIV done", B)
        manifest = {}
        for name, sel in lists.items():
            assert len(sel) == len(set(sel)), name
            (out / f"{name}.txt").write_text("\n".join(sel), encoding="utf-8")
            manifest[name] = {"n": len(sel), "sha256": sha(sel)}
        (out / "manifest.json").write_text(json.dumps({"run_id": run.run_id, "lists": manifest}, indent=2),
                                           encoding="utf-8")
        run.log_metrics({"locked": manifest}, step="lock")

        # ---- after locking: labelling-cost control + descriptive statistics (these read GT counts)
        im = pd.read_parquet(paths["data_processed"] / "images.parquet").set_index("image_id")
        Bmax = max(args.budgets)
        target = int(im.loc[lists[f"cmt-div_{Bmax}"], "n_gt"].sum())
        iso, seen, total = [], set(), 0
        for i in np.random.default_rng(100).permutation(np.asarray(sorted(ids))).tolist():
            if total >= target:
                break
            if nb.get(i) and nb[i] & seen:
                continue
            iso.append(i)
            seen.add(i)
            total += int(im.at[i, "n_gt"])
        name = f"rnd-isobox_{Bmax}"
        (out / f"{name}.txt").write_text("\n".join(iso), encoding="utf-8")
        manifest[name] = {"n": len(iso), "sha256": sha(iso), "matched_boxes_of": f"cmt-div_{Bmax}",
                          "n_boxes": int(im.loc[iso, "n_gt"].sum())}
        (out / "manifest.json").write_text(json.dumps({"run_id": run.run_id, "lists": manifest}, indent=2),
                                           encoding="utf-8")
        lists[name] = iso
        rows = []
        cls_cols = [c for c in im.columns if c.startswith("count_")]
        for name, sel in lists.items():
            sub = im.loc[sel]
            r = {"list": name, "n_images": len(sel), "n_boxes": int(sub["n_gt"].sum()),
                 "gt_per_image": round(float(sub["n_gt"].mean()), 2),
                 "night": round(float((sub["timeofday"] == "night").mean()), 4),
                 "rainy_snowy": round(float(sub["weather"].isin(["rainy", "snowy"]).mean()), 4),
                 "small_per_image": round(float(sub["n_small"].mean()), 2),
                 "zero_gt": int((sub["n_gt"] == 0).sum()),
                 "mean_s_cmt": round(float(sc.loc[sel, "s_cmt"].mean()), 4)}
            for c in cls_cols:
                r[c.replace("count_", "n_")] = int(sub[c].sum())
            rows.append(r)
        st = pd.DataFrame(rows).set_index("list")
        st.to_csv(out / "stats.csv")
        run.log.info("selection stats:\n%s", st.iloc[:, :9].to_string())
        run.main_metric = f"{len(lists)} lists locked; cmt-div_{Bmax}: {target} boxes, isobox RND {len(iso)} images"


if __name__ == "__main__":
    main()
