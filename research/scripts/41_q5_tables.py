"""Q5 analysis step 2: apply the preregistered decision rules (preregistration section 4) to the bootstrap draws.

Reads research/outputs/analysis/q5_bootstrap.parquet (research/scripts/40_bootstrap.py). Methods with several training seeds are the
mean of their seeds in every draw; RND is the mean of its 3 draws.

- delta = max(0.5 points, 2 x SD of the 3 RND mAPs).
- "better than B": Delta >= delta, lower bound of the paired 95% CI > 0, Holm-adjusted p < 0.05, every seed above B.
  "worse": the mirror image. Otherwise "not distinguishable".
- Holm families: {CMT, CMT-DIV, ENT, CNT, DIV} vs RND (H1 family); {H2: CMT-DIV vs CNT, H3: CMT-DIV vs RND iso-box}.
- Exploratory (no confirmatory claim): H4 slices, DIV-CMT (E1 night slice, E2 non-inferiority vs CMT-DIV).
- Sensitivity (added after seeing the draws, NOT preregistered): the class "train" has 13 boxes in 12 T images, so
  its AP jumps between 0 and ~0.3 across draws and makes the 10-class bootstrap noisy and skewed. The H1 family is
  repeated on mAP over the other 9 classes (metric mAP_no_train). The preregistered 10-class result stays primary.

Output: research/analysis/tables/Q5_*.csv and a run log with the markdown tables.

    .venvs/core/Scripts/python.exe research/scripts/41_q5_tables.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from hardsel.evaluation.metrics import holm  # noqa: E402
from hardsel.utils import RunContext, get_paths  # noqa: E402

GROUPS = {"RND": ["rnd-s0", "rnd-s1", "rnd-s2"], "CMT-DIV": ["cmt-div-s0", "cmt-div-s1"], "CMT": ["cmt"],
          "CNT": ["cnt"], "ENT": ["ent"], "DIV": ["div"], "RND iso-box": ["rnd-isobox"],
          "DIV-CMT": ["div-cmt-s0", "div-cmt-s1"]}
CLASSES = ["pedestrian", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle", "traffic light",
           "traffic sign"]
SLICES = {"mAP": "toàn T", "mAP_night": "đêm", "mAP_rainy_snowy": "mưa/tuyết", "mAP_dense": "10% ảnh đông nhất",
          "AP_rare": "lớp hiếm (rider, motorcycle, bicycle)", "AP50": "AP50"}


class Boot:
    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.B = int(df["boot"].max()) + 1

    def run(self, metric: str, run: str) -> tuple[float, np.ndarray]:
        s = self.df[(self.df["metric"] == metric) & (self.df["run"] == run)].set_index("boot")["value"]
        return float(s.loc[-1]), s.drop(-1).sort_index().to_numpy()

    def group(self, metric: str, g: str) -> tuple[float, np.ndarray, list[float]]:
        vals = [self.run(metric, r) for r in GROUPS[g]]
        return float(np.mean([v[0] for v in vals])), np.mean([v[1] for v in vals], axis=0), [v[0] for v in vals]


def compare(bt: Boot, a: str, b: str, metric: str = "mAP") -> dict:
    pa, ba, seeds_a = bt.group(metric, a)
    pb, bb, seeds_b = bt.group(metric, b)
    d = (ba - bb) * 100
    lo, hi = np.percentile(d, [2.5, 97.5])
    n = len(d)
    p = min(1.0, 2 * min((np.sum(d <= 0) + 1) / (n + 1), (np.sum(d >= 0) + 1) / (n + 1)))
    return {"A": a, "B": b, "metric": metric, "A_value": round(pa * 100, 2), "B_value": round(pb * 100, 2),
            "delta": round((pa - pb) * 100, 3), "ci_low": round(lo, 3), "ci_high": round(hi, 3),
            "boot_sd": round(float(d.std(ddof=1)), 3), "p": p,
            "seeds_above": all(s > pb for s in seeds_a), "seeds_below": all(s < pb for s in seeds_a),
            "n_seeds": len(seeds_a)}


def verdict(r: dict, delta: float) -> str:
    if r["delta"] >= delta and r["ci_low"] > 0 and r["p_holm"] < 0.05 and r["seeds_above"]:
        return "tốt hơn"
    if r["delta"] <= -delta and r["ci_high"] < 0 and r["p_holm"] < 0.05 and r["seeds_below"]:
        return "kém hơn"
    return "không phân biệt được"


def family(bt: Boot, pairs: list[tuple[str, str]], delta: float) -> pd.DataFrame:
    rows = [compare(bt, a, b) for a, b in pairs]
    adj = holm({f"{r['A']}|{r['B']}": r["p"] for r in rows})
    for r in rows:
        r["p_holm"] = adj[f"{r['A']}|{r['B']}"]
        r["verdict"] = verdict(r, delta)
    return pd.DataFrame(rows)


def md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(f"{v:.4g}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(out)


def main() -> None:
    with RunContext("analysis", config={}, tag="q5-tables") as run:
        paths = get_paths()
        src = paths["artifacts"] / "analysis" / "q5_bootstrap.parquet"
        raw = pd.read_parquet(src)
        cls = raw[raw["metric"].isin([f"AP_cls{k}" for k in range(10) if k != 5])]  # sensitivity: drop "train"
        no_train = cls.groupby(["boot", "run"], as_index=False)["value"].mean().assign(metric="mAP_no_train")
        bt = Boot(pd.concat([raw, no_train], ignore_index=True))
        meta = json.loads((paths["artifacts"] / "analysis" / "q5_bootstrap.meta.json").read_text(encoding="utf-8"))
        tab = paths["analysis"] / "tables"
        tab.mkdir(parents=True, exist_ok=True)

        rnd = [bt.run("mAP", r)[0] * 100 for r in GROUPS["RND"]]
        delta = max(0.5, 2 * float(np.std(rnd, ddof=1)))
        run.log.info("bootstrap %s: B=%d, %d T images; RND mAP %s -> SD %.3f, delta = %.3f points", meta["run_id"],
                     bt.B, meta["n_images"], [round(x, 2) for x in rnd], float(np.std(rnd, ddof=1)), delta)

        # ---- overview: every run and group, point estimate + bootstrap SD of the metric itself
        over = []
        for g, runs in GROUPS.items():
            for r in runs:
                row = {"method": g, "run": r}
                for m in SLICES:
                    pt, bs = bt.run(m, r)
                    row[m] = round(pt * 100, 2)
                row["mAP_boot_sd"] = round(float(np.std(bt.run("mAP", r)[1], ddof=1) * 100), 3)
                over.append(row)
        over = pd.DataFrame(over)
        over.to_csv(tab / "Q5_runs.csv", index=False, lineterminator="\n")
        grp = over.groupby("method", sort=False)[list(SLICES)].mean().round(2)
        grp.insert(0, "n_seeds", over.groupby("method", sort=False).size())
        grp.to_csv(tab / "Q5_methods.csv", lineterminator="\n")
        run.log.info("runs:\n%s\n\nmethods:\n%s", md(over), md(grp.reset_index()))

        # ---- confirmatory families
        f1 = family(bt, [(g, "RND") for g in ["CMT", "CMT-DIV", "ENT", "CNT", "DIV"]], delta)
        f2 = family(bt, [("CMT-DIV", "CNT"), ("CMT-DIV", "RND iso-box")], delta)
        f2.insert(0, "hypothesis", ["H2", "H3"])
        f1.to_csv(tab / "Q5_H1_family.csv", index=False, lineterminator="\n")
        f2.to_csv(tab / "Q5_H2_H3.csv", index=False, lineterminator="\n")
        run.log.info("H1 family (vs RND, Holm over 5):\n%s\n\nH2/H3 (Holm over 2):\n%s", md(f1), md(f2))

        # ---- sensitivity (not preregistered): H1 family on 9-class mAP without "train"
        rows = [compare(bt, g, "RND", "mAP_no_train") for g in ["CMT", "CMT-DIV", "ENT", "CNT", "DIV"]]
        adj = holm({r["A"]: r["p"] for r in rows})
        for r in rows:
            r["p_holm"] = adj[r["A"]]
            r["verdict"] = verdict(r, delta)
        sens = pd.DataFrame(rows + [compare(bt, a, b, "mAP_no_train") for a, b in
                                    [("CMT-DIV", "CNT"), ("CMT-DIV", "RND iso-box"), ("DIV-CMT", "RND"),
                                     ("DIV-CMT", "CMT-DIV")]])
        sens.to_csv(tab / "Q5_sensitivity_no_train.csv", index=False, lineterminator="\n")
        run.log.info("SENSITIVITY (not preregistered), 9-class mAP without train:\n%s", md(sens))

        # ---- exploratory: H4 slices (CMT-DIV vs RND) and all methods vs RND on slices
        h4 = pd.DataFrame([compare(bt, g, "RND", m) for g in GROUPS if g != "RND" for m in SLICES])
        h4.to_csv(tab / "Q5_slices_vs_rnd.csv", index=False, lineterminator="\n")
        run.log.info("slices vs RND (exploratory, unadjusted):\n%s",
                     md(h4[["A", "metric", "A_value", "B_value", "delta", "ci_low", "ci_high"]]))

        # ---- exploratory Q5b: DIV-CMT
        q5b = pd.DataFrame([compare(bt, "DIV-CMT", "RND"), compare(bt, "DIV-CMT", "CMT-DIV"),
                            compare(bt, "DIV-CMT", "CMT-DIV", "mAP_night"), compare(bt, "DIV-CMT", "CNT"),
                            compare(bt, "DIV-CMT", "CMT")]
                           + [compare(bt, "DIV-CMT", "CMT-DIV", m) for m in SLICES if m not in ("mAP", "mAP_night")])
        q5b["E1_night_better"] = None
        q5b.loc[(q5b["B"] == "CMT-DIV") & (q5b["metric"] == "mAP_night"), "E1_night_better"] = \
            bool(q5b.loc[(q5b["B"] == "CMT-DIV") & (q5b["metric"] == "mAP_night"), "ci_low"].iloc[0] > 0)
        q5b["E2_noninferior"] = None
        q5b.loc[(q5b["B"] == "CMT-DIV") & (q5b["metric"] == "mAP"), "E2_noninferior"] = \
            bool(q5b.loc[(q5b["B"] == "CMT-DIV") & (q5b["metric"] == "mAP"), "ci_low"].iloc[0] > -delta)
        q5b.to_csv(tab / "Q5b_divcmt.csv", index=False, lineterminator="\n")
        run.log.info("Q5b DIV-CMT (exploratory):\n%s", md(q5b.drop(columns=["boot_sd", "n_seeds"])))

        # ---- per-class AP (point estimates)
        pc = pd.DataFrame({g: [bt.group(f"AP_cls{k}", g)[0] * 100 for k in range(10)] for g in GROUPS},
                          index=CLASSES).round(2)
        pc.to_csv(tab / "Q5_per_class.csv", lineterminator="\n")
        run.log.info("per-class AP:\n%s", md(pc.reset_index()))

        run.log_metrics({"delta": delta, "H1_family": f1.set_index("A")["verdict"].to_dict(),
                         "H2": f2.iloc[0]["verdict"], "H3": f2.iloc[1]["verdict"]}, step="verdicts")
        run.main_metric = (f"delta {delta:.2f}; CMT-DIV vs RND: {f1.set_index('A').loc['CMT-DIV', 'verdict']}; "
                           f"H2 {f2.iloc[0]['verdict']}; H3 {f2.iloc[1]['verdict']}")


if __name__ == "__main__":
    main()
