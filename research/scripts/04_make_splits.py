"""Q0: v2 splits U / V / T, derived from the v1 group-aware split (research/docs/PLAN.md section 2).

    U  = all of official train (v1 L0 + R_train + pool)   - unlabeled pool the selectors choose from
    V  = v1 V (official val, 2,018)                       - checkpoint selection of the downstream model
    T  = v1 T (official val, 7,943)                       - final mAP only
    excluded_leak (39 official-val images grouped with train images) stays excluded.

Input : research/data/splits/v1_assignment.csv (copy of v1/data/splits/assignment.csv, keeps the leakage groups).
Output: research/data/splits/{assignment.csv, U.txt, V.txt, T.txt, summary.json}, research/data/processed/coco/{U,V,T}.json.

    .venvs/core/bin/python research/scripts/04_make_splits.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from hardsel.data import to_coco, write_coco  # noqa: E402
from hardsel.utils import RunContext, get_paths  # noqa: E402

V1_TO_V2 = {"L0": "U", "R_train": "U", "pool": "U", "V": "V", "T": "T", "excluded_leak": "excluded_leak"}
SPLITS = ["U", "V", "T"]


def main() -> None:
    with RunContext("make_splits", config={"mapping": V1_TO_V2}, tag="v2") as run:
        paths = get_paths()
        sp, proc = paths["splits"], paths["data_processed"]
        a = pd.read_csv(sp / "v1_assignment.csv", index_col="image_id")
        a["project_split"] = a["project_split"].map(V1_TO_V2)
        if a["project_split"].isna().any():
            raise RuntimeError("unknown v1 split name in v1_assignment.csv")
        bad = a[((a["project_split"] == "U") & (a["official_split"] != "train")) |
                (a["project_split"].isin(["V", "T"]) & (a["official_split"] != "val"))]
        if len(bad):
            raise RuntimeError(f"{len(bad)} images assigned across official splits")
        # leakage: no group may span U and V/T (v1 groups = recording prefix + near-duplicates)
        g = a[a["project_split"] != "excluded_leak"].groupby("group")["project_split"].nunique()
        n_cross = int((g > 1).sum())
        run.log_metrics({"groups_spanning_splits": n_cross}, step="leakage")
        if n_cross:
            raise RuntimeError(f"{n_cross} groups span several v2 splits")

        images = pd.read_parquet(proc / "images.parquet")
        boxes = pd.read_parquet(proc / "boxes.parquet")
        a.to_csv(sp / "assignment.csv")
        im = images.set_index("image_id").join(a[["project_split"]])
        balance = {}
        for s in SPLITS:
            ids = sorted(a.index[a["project_split"] == s])
            (sp / f"{s}.txt").write_text("\n".join(ids), encoding="utf-8")
            write_coco(to_coco(images[images["image_id"].isin(ids)], boxes,
                               f"BDD100K 2018 labels, v2 split {s}"), proc / "coco" / f"{s}.json")
            sub = im.loc[ids]
            balance[s] = {"n": len(ids),
                          "night": round(float((sub["timeofday"] == "night").mean()), 4),
                          "rainy_snowy": round(float(sub["weather"].isin(["rainy", "snowy"]).mean()), 4),
                          "mean_gt": round(float(sub["n_gt"].mean()), 2),
                          "n_boxes": int(sub["n_gt"].sum())}
        counts = a["project_split"].value_counts().to_dict()
        summary = {"source": "v1_assignment.csv (v1 split, decision D7 of v1)", "mapping": V1_TO_V2,
                   "counts": counts, "balance": balance, "run_id": run.run_id}
        (sp / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        run.log_metrics({"counts": counts, "balance": balance})
        run.main_metric = " ".join(f"{s}={counts.get(s, 0)}" for s in SPLITS)


if __name__ == "__main__":
    main()
