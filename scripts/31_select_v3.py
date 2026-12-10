"""v3 step 2: build and LOCK the upgraded 10k hard-sample selection lists under data/splits/selections_v3/.

Reads outputs/scores/U_scores_v3.parquet, outputs/scores/U_lighting_v3.parquet, and DINOv2 embeddings
(100% label-free during selection). Locks SHA-256 hashes into manifest.json compatible with
``hardsel.models.common.read_selection``. Only AFTER locking does it read ``images.parquet`` to report
descriptive statistics (stats_v3.csv) vs main's selections.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hardsel import NUM_CLASSES  # noqa: E402
from hardsel.models.common import split_image_ids  # noqa: E402
from hardsel.selection import (  # noqa: E402
    assign_domain_strata,
    dup_neighbours,
    select_cb_strat_div,
    within_stratum_combined_score,
)
from hardsel.utils import RunContext, get_paths  # noqa: E402


def _sha(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="U")
    ap.add_argument("--scores", default="v3")
    ap.add_argument("--embedding", default="dinov2_vitb14")
    ap.add_argument("--budgets", type=int, nargs="+", default=[10000])
    ap.add_argument("--factor", type=float, default=3.5)
    ap.add_argument("--class-emb-alpha", type=float, default=0.5)
    ap.add_argument("--out", default="selections_v3")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    with RunContext("select_v3", config=vars(args), tag=f"{args.split}-{args.scores}") as run:
        paths = get_paths()
        ids = split_image_ids(args.split)
        scores_dir = paths["artifacts"] / "scores"
        sc = pd.read_parquet(scores_dir / f"{args.split}_scores_{args.scores}.parquet")
        light = pd.read_parquet(scores_dir / f"{args.split}_lighting_{args.scores}.parquet")
        if set(sc.index) != set(ids):
            raise RuntimeError("scores do not cover split exactly")

        emb_file = paths["artifacts"] / "embeddings" / f"{args.split}_{args.embedding}.npy"
        if not emb_file.exists() and args.embedding == "dinov2_vitb14":
            fallback = paths["artifacts"] / "embeddings" / f"{args.split}_dinov2_vits14.npy"
            if fallback.exists():
                run.log.warning("%s missing, falling back to %s", emb_file.name, fallback.name)
                emb_file = fallback
        emb = np.load(emb_file).astype(np.float32)
        emb_ids = [i for i in Path(str(emb_file) + ".ids.txt").read_text(encoding="utf-8").split("\n") if i]
        if emb_ids != ids:
            raise RuntimeError("embedding rows do not follow split order")

        nb = dup_neighbours(pd.read_parquet(paths["data_processed"] / "near_duplicates.parquet"))
        id_set = set(ids)
        nb = {k: (v & id_set) for k, v in nb.items() if k in id_set}

        strata = assign_domain_strata(light.reindex(ids))
        run.log.info("domain strata on %s:\n%s", args.split, strata.value_counts(normalize=True).round(4).to_string())

        pred_cols = [f"pred_count_{c}" for c in range(NUM_CLASSES)]
        pred_counts = sc[pred_cols]

        comb_main = within_stratum_combined_score(sc, strata, weights=(0.45, 0.25, 0.30), lighting_df=light)
        comb_mild = within_stratum_combined_score(sc, strata, weights=(0.40, 0.20, 0.40), lighting_df=light)

        out = paths["splits"] / args.out
        out.mkdir(parents=True, exist_ok=True)
        lists: dict[str, list[str]] = {}
        for B in args.budgets:
            lists[f"cb-strat-qbc-div_{B}"] = select_cb_strat_div(
                comb_main, strata, emb, emb_ids, pred_counts,
                budget=B, factor=args.factor, class_emb_alpha=args.class_emb_alpha,
                night_target=None, neighbours=nb, seed=args.seed,
            )
            lists[f"cb-qbc-div-mildnight_{B}"] = select_cb_strat_div(
                comb_mild, strata, emb, emb_ids, pred_counts,
                budget=B, factor=args.factor, class_emb_alpha=args.class_emb_alpha,
                night_target=0.30, neighbours=nb, seed=args.seed,
            )

        manifest = {}
        for name, sel in lists.items():
            assert len(sel) == len(set(sel)), name
            (out / f"{name}.txt").write_text("\n".join(sel), encoding="utf-8")
            manifest[name] = {"n": len(sel), "sha256": _sha(sel)}
        (out / "manifest.json").write_text(
            json.dumps({"run_id": run.run_id, "lists": manifest}, indent=2),
            encoding="utf-8",
        )
        run.log_metrics({"locked": manifest}, step="lock")

        # Post-lock descriptive statistics (reads GT counts only after lists are written & locked)
        im = pd.read_parquet(paths["data_processed"] / "images.parquet").set_index("image_id")
        cls_cols = [c for c in im.columns if c.startswith("count_")]
        rows = []
        for name, sel in lists.items():
            sub = im.loc[sel]
            r = {
                "list": name,
                "n_images": len(sel),
                "n_boxes": int(sub["n_gt"].sum()),
                "gt_per_image": round(float(sub["n_gt"].mean()), 2),
                "night": round(float((sub["timeofday"] == "night").mean()), 4),
                "rainy_snowy": round(float(sub["weather"].isin(["rainy", "snowy"]).mean()), 4),
                "small_per_image": round(float(sub["n_small"].mean()), 2),
                "zero_gt": int((sub["n_gt"] == 0).sum()),
                "mean_s_cb_cmt": round(float(sc.loc[sel, "s_cb_cmt"].mean()), 4),
            }
            for c in cls_cols:
                r[c.replace("count_", "n_")] = int(sub[c].sum())
            rows.append(r)
        st = pd.DataFrame(rows).set_index("list")
        st.to_csv(out / "stats_v3.csv")
        run.log.info("v3 selection stats:\n%s", st.iloc[:, :9].to_string())
        run.main_metric = f"{len(lists)} v3 lists locked"


if __name__ == "__main__":
    main()
