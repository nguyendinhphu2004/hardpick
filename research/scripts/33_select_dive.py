"""Q5c step 1 (exploratory, PLAN section 13): build and LOCK `div-e_10000` (DIV with e-means), then compare it with DIV.

No training. Parameters fixed in preregistration ("Sửa đổi 2026-12-09") before this ran:
e-means (vendored Faiss contrib/e_means, commit b36ac6d), k = budget, spherical, seed 0, library defaults (5 epochs),
final nearest-centroid assignment; selection = DIV rule (closest image per cluster, largest clusters first, no
near-duplicates). Controls (not locked, not trained): Lloyd k-means seed 0 (must reproduce the locked `div_10000`)
and seed 1 (how much a list changes from the seed alone).

Compared AFTER locking: within-cluster MSE (centroids recomputed as member means, same for every partition),
singleton clusters, list overlap, share of selected heads that are singletons, and descriptive label statistics.
The preregistered stopping rule is applied and written to the log and research/analysis/tables/Q5c_dive_step1.csv.

    .venvs/torchvision/Scripts/python.exe research/scripts/33_select_dive.py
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
from hardsel.selection import dup_neighbours, kmeans, select_closest_per_cluster  # noqa: E402
from hardsel.selection.emeans import emeans  # noqa: E402
from hardsel.utils import RunContext, get_paths  # noqa: E402

VENDOR_COMMIT = "b36ac6d7a4bd5576c74bb2e980c7af06aa3c5d76"


def sha(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def structure(x: np.ndarray, lab: np.ndarray, k: int) -> dict:
    size = np.bincount(lab, minlength=k)
    sums = np.zeros((k, x.shape[1]), np.float64)
    np.add.at(sums, lab, x)
    mean = sums / np.maximum(size, 1)[:, None]
    mse = float(((x - mean[lab]) ** 2).sum(1).mean())
    return {"within_mse": round(mse, 5), "empty": int((size == 0).sum()), "singletons": int((size == 1).sum()),
            "size_median": int(np.median(size[size > 0])), "size_max": int(size.max())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="U")
    ap.add_argument("--embedding", default="dinov2_vits14")
    ap.add_argument("--budget", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="selections")
    args = ap.parse_args()

    with RunContext("select", config={**vars(args), "vendor_commit": VENDOR_COMMIT}, tag=f"{args.split}-dive-q5c") as run:
        paths = get_paths()
        ids = split_image_ids(args.split)
        emb_file = paths["artifacts"] / "embeddings" / f"{args.split}_{args.embedding}.npy"
        emb = np.load(emb_file).astype(np.float32)
        emb_ids = Path(str(emb_file) + ".ids.txt").read_text(encoding="utf-8").split("\n")
        if emb_ids != ids:
            raise RuntimeError("embedding rows do not follow the split order")
        nb = dup_neighbours(pd.read_parquet(paths["data_processed"] / "near_duplicates.parquet"))
        nb = {k: v for k, v in nb.items() if k in set(ids)}
        B = args.budget
        out = paths["splits"] / args.out
        mf_path = out / "manifest.json"
        mf = json.loads(mf_path.read_text(encoding="utf-8"))
        name = f"div-e_{B}"
        if name in mf["lists"]:
            raise RuntimeError(f"{name} is already locked in {mf_path}; refusing to overwrite")

        # ---- 1. e-means -> DIV rule -> LOCK (nothing else is looked at before this point)
        lab_e, _, d2_e, recipe = emeans(emb, B, seed=args.seed, spherical=True)
        sel_e = select_closest_per_cluster(emb_ids, lab_e, d2_e, B, nb)
        assert len(sel_e) == len(set(sel_e)) == B
        (out / f"{name}.txt").write_bytes("\n".join(sel_e).encode("utf-8"))  # LF on every OS
        mf["lists"][name] = {"n": B, "sha256": sha(sel_e), "run_id": run.run_id, "exploratory": "Q5c",
                             "params": {"algorithm": "e-means (Faiss contrib/e_means)", "vendor_commit": VENDOR_COMMIT,
                                        "k": B, "spherical": True, "seed": args.seed, "nepochs": 5,
                                        "assignment": "nearest final centroid", "rule": "DIV closest-per-cluster"}}
        mf_path.write_bytes(json.dumps(mf, indent=2).encode("utf-8"))
        run.log_metrics({"locked": {name: mf["lists"][name]}, "emeans_recipe": recipe}, step="lock")
        run.log.info("locked %s (sha %s); e-means recipe: batch %s, alpha0 %.4g, %s epochs, law %s", name,
                     mf["lists"][name]["sha256"][:12], recipe.get("batch_size"), recipe.get("alpha0", float("nan")),
                     recipe.get("nepochs"), recipe.get("batch_law"))

        # ---- 2. controls: Lloyd seed 0 (= locked DIV?) and seed 1
        locked_div = (out / f"div_{B}.txt").read_text(encoding="utf-8").split("\n")
        parts = {"e-means s0": lab_e}
        lists = {"e-means s0": sel_e, "DIV locked (Lloyd s0, Q3)": locked_div}
        for s in (0, 1):
            lab, _, d2 = kmeans(emb, B, seed=s)
            parts[f"Lloyd s{s}"] = lab
            lists[f"Lloyd s{s}"] = select_closest_per_cluster(emb_ids, lab, d2, B, nb)
        same = lists["Lloyd s0"] == locked_div
        run.log.info("Lloyd seed 0 recomputed here reproduces the locked div_%d list: %s", B, same)

        # ---- 3. structure of every partition + overlap with the locked DIV list
        row_of = {i: r for r, i in enumerate(emb_ids)}
        rows = []
        for p, lab in parts.items():
            st = structure(emb, lab, B)
            size = np.bincount(lab, minlength=B)
            sel = lists[p]
            st["selected_singleton_heads"] = int(sum(size[lab[row_of[i]]] == 1 for i in sel))
            st["overlap_with_locked_div"] = round(len(set(sel) & set(locked_div)) / B, 4)
            rows.append({"partition": p, **st})
        tab = pd.DataFrame(rows).set_index("partition")
        tab.loc["DIV locked (Lloyd s0, Q3)", "overlap_with_locked_div"] = 1.0

        # ---- 4. descriptive label statistics (after locking)
        im = pd.read_parquet(paths["data_processed"] / "images.parquet").set_index("image_id")
        for p, sel in lists.items():
            sub = im.loc[sel]
            tab.loc[p, "gt_per_image"] = round(float(sub["n_gt"].mean()), 2)
            tab.loc[p, "night"] = round(float((sub["timeofday"] == "night").mean()), 4)
            tab.loc[p, "rare_boxes"] = int(sub[["count_rider", "count_motorcycle", "count_bicycle"]].sum().sum())
        st = pd.read_csv(out / "stats.csv", index_col="list")
        sub = im.loc[sel_e]
        sc = pd.read_parquet(paths["artifacts"] / "scores" / f"{args.split}_scores_q3.parquet")
        r = {"n_images": B, "n_boxes": int(sub["n_gt"].sum()), "gt_per_image": round(float(sub["n_gt"].mean()), 2),
             "night": round(float((sub["timeofday"] == "night").mean()), 4),
             "rainy_snowy": round(float(sub["weather"].isin(["rainy", "snowy"]).mean()), 4),
             "small_per_image": round(float(sub["n_small"].mean()), 2), "zero_gt": int((sub["n_gt"] == 0).sum()),
             "mean_s_cmt": round(float(sc.loc[sel_e, "s_cmt"].mean()), 4)}
        for c in [c for c in im.columns if c.startswith("count_")]:
            r[c.replace("count_", "n_")] = int(sub[c].sum())
        st.loc[name] = pd.Series(r)
        st.to_csv(out / "stats.csv", lineterminator="\n")

        # ---- 5. preregistered stopping rule
        e, l0, l1 = tab.loc["e-means s0"], tab.loc["Lloyd s0"], tab.loc["Lloyd s1"]
        seed_overlap = len(set(lists["Lloyd s1"]) & set(lists["Lloyd s0"])) / B
        seed_mse_gap = abs(l1["within_mse"] - l0["within_mse"])
        c1 = bool(e["overlap_with_locked_div"] < min(seed_overlap, 0.85))
        c2 = bool(e["singletons"] <= 0.5 * l0["singletons"] or (l0["within_mse"] - e["within_mse"]) > seed_mse_gap)
        rule = {"overlap_e_vs_div": float(e["overlap_with_locked_div"]), "overlap_lloyd_s1_vs_s0": round(seed_overlap, 4),
                "singletons_e": int(e["singletons"]), "singletons_lloyd_s0": int(l0["singletons"]),
                "mse_e": float(e["within_mse"]), "mse_lloyd_s0": float(l0["within_mse"]),
                "mse_seed_gap": round(float(seed_mse_gap), 5), "cond1_list_differs": c1, "cond2_structure_differs": c2,
                "propose_step2": c1 and c2, "lloyd_s0_reproduces_locked_div": same}
        tab_dir = paths["analysis"] / "tables"
        tab.to_csv(tab_dir / "Q5c_dive_step1.csv", lineterminator="\n")
        (tab_dir / "Q5c_dive_step1_rule.json").write_text(json.dumps(rule, indent=2), encoding="utf-8")
        run.log.info("partitions:\n%s", tab.to_string())
        run.log.info("stopping rule: %s", json.dumps(rule))
        run.log_metrics({"table": tab.reset_index().to_dict("records"), "rule": rule}, step="compare")
        run.main_metric = (f"{name} locked; overlap with DIV {e['overlap_with_locked_div']:.1%} (seed control "
                           f"{seed_overlap:.1%}); singletons {int(e['singletons'])} vs {int(l0['singletons'])}; "
                           f"step 2 proposed: {c1 and c2}")


if __name__ == "__main__":
    main()
