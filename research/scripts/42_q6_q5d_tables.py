"""Q6 and Q5d analysis: paired bootstrap comparisons from research/outputs/analysis/q6q5d_bootstrap.parquet (research/scripts/40_bootstrap.py --out q6q5d).

The draws are the same resamples as Q5 (same seed, same T), so numbers here are comparable with research/analysis/tables/Q5_*.csv.
Everything here is EXPLORATORY (preregistration, amendment 2026-12-09, Q5d): no confirmatory claim, whatever the result.

- Q5d: each of OBJ-CMT, CMT-N, DIV-CMT-H, DIV-CMT-S (mean of seeds 0 and 1) vs RND (mean of 3 seeds), Holm over the 4;
  then vs the reference method of each direction (unadjusted). Verdict labels reuse the Q5 rules with delta from the RND seeds.
- Q6: CMT-DIV vs RND at 2,500 / 5,000 / 10,000 images, one training seed per cell, so no seed rule and no Holm: delta, CI, p only.
- Sensitivity (not preregistered): mAP over 9 classes without "train" (13 boxes in 12 T images; V has 2 boxes), because
  OBJ-CMT is the only direction that gets non-zero AP on that class and the 10-class mAP is noisy because of it.

    .venvs/core/Scripts/python.exe research/scripts/42_q6_q5d_tables.py
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from hardsel.evaluation.metrics import holm  # noqa: E402
from hardsel.utils import RunContext, get_paths  # noqa: E402

spec = importlib.util.spec_from_file_location("q5tables", Path(__file__).with_name("41_q5_tables.py"))
Q5 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(Q5)

Q5.GROUPS.update({
    "OBJ-CMT": ["q5d-obj-cmt-s0", "q5d-obj-cmt-s1"], "CMT-N": ["q5d-cmt-n-s0", "q5d-cmt-n-s1"],
    "DIV-CMT-H": ["q5d-div-cmt-h-s0", "q5d-div-cmt-h-s1"], "DIV-CMT-S": ["q5d-div-cmt-s-s0", "q5d-div-cmt-s-s1"],
    "RND 2.5k": ["q6-rnd-s0-2k5"], "CMT-DIV 2.5k": ["q6-cmt-div-2k5"],
    "RND 5k": ["q6-rnd-s0-5k"], "CMT-DIV 5k": ["q6-cmt-div-5k"],
    "RND-s0 10k": ["rnd-s0"], "CMT-DIV-s0 10k": ["cmt-div-s0"],
})
Q5D = ["OBJ-CMT", "CMT-N", "DIV-CMT-H", "DIV-CMT-S"]
REF = {"OBJ-CMT": ["DIV-CMT", "CMT-DIV"], "CMT-N": ["CMT-DIV"], "DIV-CMT-H": ["DIV-CMT"], "DIV-CMT-S": ["DIV-CMT"]}
SLICES = list(Q5.SLICES)


def main() -> None:
    with RunContext("analysis", config={}, tag="q6-q5d-tables") as run:
        paths = get_paths()
        raw = pd.read_parquet(paths["artifacts"] / "analysis" / "q6q5d_bootstrap.parquet")
        cls = raw[raw["metric"].isin([f"AP_cls{k}" for k in range(10) if k != 5])]
        no_train = cls.groupby(["boot", "run"], as_index=False)["value"].mean().assign(metric="mAP_no_train")
        bt = Q5.Boot(pd.concat([raw, no_train], ignore_index=True))
        meta = json.loads((paths["artifacts"] / "analysis" / "q6q5d_bootstrap.meta.json").read_text(encoding="utf-8"))
        tab = paths["analysis"] / "tables"
        rnd = [bt.run("mAP", r)[0] * 100 for r in Q5.GROUPS["RND"]]
        delta = max(0.5, 2 * float(np.std(rnd, ddof=1)))
        run.log.info("bootstrap %s: B=%d; RND mAP %s; delta = %.3f points", meta["run_id"], bt.B, [round(x, 2) for x in rnd], delta)

        # ---- Q5d: methods table (point estimates per group)
        rows = []
        for g in ["RND", "CMT-DIV", "DIV-CMT"] + Q5D:
            row = {"method": g, "n_seeds": len(Q5.GROUPS[g])}
            for m in SLICES + ["mAP_no_train"]:
                row[m] = round(bt.group(m, g)[0] * 100, 2)
            row["seed_mAP"] = " / ".join(f"{bt.run('mAP', r)[0] * 100:.2f}" for r in Q5.GROUPS[g])
            rows.append(row)
        meth = pd.DataFrame(rows)
        meth.to_csv(tab / "Q5d_methods.csv", index=False, lineterminator="\n")
        run.log.info("Q5d methods (point estimates):\n%s", Q5.md(meth))

        # ---- Q5d vs RND, Holm over the 4
        fam = Q5.family(bt, [(g, "RND") for g in Q5D], delta)
        fam.to_csv(tab / "Q5d_vs_rnd.csv", index=False, lineterminator="\n")
        run.log.info("Q5d vs RND (Holm over 4, exploratory):\n%s", Q5.md(fam))

        # ---- Q5d vs the reference of each direction (unadjusted)
        refs = pd.DataFrame([Q5.compare(bt, a, b) for a in Q5D for b in REF[a]])
        refs.to_csv(tab / "Q5d_vs_ref.csv", index=False, lineterminator="\n")
        run.log.info("Q5d vs reference method (unadjusted):\n%s", Q5.md(refs.drop(columns=["boot_sd", "n_seeds", "seeds_below"])))

        # ---- slices vs RND (unadjusted)
        sl = pd.DataFrame([Q5.compare(bt, g, "RND", m) for g in Q5D for m in SLICES])
        sl.to_csv(tab / "Q5d_slices_vs_rnd.csv", index=False, lineterminator="\n")
        run.log.info("Q5d slices vs RND (unadjusted):\n%s", Q5.md(sl[["A", "metric", "A_value", "B_value", "delta", "ci_low", "ci_high"]]))

        # ---- sensitivity: 9-class mAP without "train"
        rows = [Q5.compare(bt, g, "RND", "mAP_no_train") for g in Q5D]
        adj = holm({r["A"]: r["p"] for r in rows})
        for r in rows:
            r["p_holm"] = adj[r["A"]]
            r["verdict"] = Q5.verdict(r, delta)
        sens = pd.DataFrame(rows + [Q5.compare(bt, a, b, "mAP_no_train") for a in Q5D for b in REF[a]])
        sens.to_csv(tab / "Q5d_sensitivity_no_train.csv", index=False, lineterminator="\n")
        run.log.info("SENSITIVITY (not preregistered), 9-class mAP without train:\n%s", Q5.md(sens.drop(columns=["boot_sd", "n_seeds", "seeds_below"])))

        # ---- per-class AP
        groups = ["RND", "CMT-DIV", "DIV-CMT"] + Q5D
        pc = pd.DataFrame({g: [bt.group(f"AP_cls{k}", g)[0] * 100 for k in range(10)] for g in groups}, index=Q5.CLASSES).round(2)
        pc.to_csv(tab / "Q5d_per_class.csv", lineterminator="\n")
        run.log.info("Q5d per-class AP:\n%s", Q5.md(pc.reset_index()))

        # ---- Q6: CMT-DIV vs RND by budget (one seed per cell)
        pairs = [("CMT-DIV 2.5k", "RND 2.5k", 2500), ("CMT-DIV 5k", "RND 5k", 5000), ("CMT-DIV-s0 10k", "RND-s0 10k", 10000)]
        q6 = []
        for a, b, bud in pairs:
            for m in SLICES:
                r = Q5.compare(bt, a, b, m)
                r["budget"] = bud
                q6.append(r)
        q6 = pd.DataFrame(q6).drop(columns=["seeds_above", "seeds_below", "n_seeds"])
        q6.to_csv(tab / "Q6_budget.csv", index=False, lineterminator="\n")
        run.log.info("Q6 CMT-DIV vs RND by budget (1 seed per cell; delta, CI and p only):\n%s",
                     Q5.md(q6[["budget", "metric", "A_value", "B_value", "delta", "ci_low", "ci_high", "p"]]))
        run.log_metrics({"delta": delta, "Q5d_vs_rnd": fam.set_index("A")[["delta", "ci_low", "ci_high", "p_holm", "verdict"]].to_dict("index")}, step="verdicts")
        run.main_metric = "Q5d vs RND: " + "; ".join(f"{r.A} {r.delta:+.2f} [{r.ci_low:+.2f}, {r.ci_high:+.2f}] {r.verdict}" for r in fam.itertuples())


if __name__ == "__main__":
    main()
