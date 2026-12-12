"""P1 / E0: data audit. Tables -> research/analysis/tables/E0_*.csv + E0_tables.md, figures -> research/analysis/figures/.

What it answers (research/docs/references/tuan-04.md, experiment E0): class / attribute / density distributions per
project split, box-size mix, structural-hardness (H_struct) base rates in the pool, and the split
leakage check. H_ref base rates need the reference detector R and are added after P3.

    .venvs/core/Scripts/python.exe research/scripts/05_audit_data.py
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from hardsel import CLASSES
from hardsel.evaluation import h_struct
from hardsel.utils import RunContext, get_paths, load_config

SPLITS = ["L0", "R_train", "pool", "V", "T"]
BLUE, INK, INK2, GRID = "#257de0", "#191919", "#666666", "#e6e6e6"


def pct(x: float) -> float:
    return round(100 * float(x), 2)


def md_table(df: pd.DataFrame, floatfmt: str = "{:,.2f}") -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join([df.index.name or ""] + cols) + " |",
             "|" + "---|" * (len(cols) + 1)]
    is_int = [pd.api.types.is_integer_dtype(df[c]) for c in df.columns]
    is_flt = [pd.api.types.is_float_dtype(df[c]) for c in df.columns]
    for idx, *vals in df.itertuples(name=None):  # per-column dtype (iterrows would upcast ints)
        cells = [f"{v:,}" if ii else (floatfmt.format(v) if ff else str(v))
                 for v, ii, ff in zip(vals, is_int, is_flt)]
        lines.append("| " + " | ".join([str(idx)] + cells) + " |")
    return "\n".join(lines)


def style(ax) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def main() -> None:
    data_cfg = load_config("configs/data.yaml")
    with RunContext("audit_data", config=data_cfg) as run:
        paths = get_paths()
        proc, tables, figs = paths["data_processed"], paths["analysis"] / "tables", paths["analysis"] / "figures"
        images = pd.read_parquet(proc / "images.parquet").set_index("image_id")
        boxes = pd.read_parquet(proc / "boxes.parquet")
        assign = pd.read_csv(paths["splits"] / "assignment.csv", index_col=0)
        images = images.join(assign[["project_split"]])
        boxes["project_split"] = images.loc[boxes["image_id"], "project_split"].to_numpy()
        md: list[str] = ["# E0 — bảng số liệu tự sinh (không sửa tay; chạy lại research/scripts/05_audit_data.py)\n"]

        # T1 overview per split
        t1 = pd.DataFrame({
            s: {"images": int((images["project_split"] == s).sum()),
                "boxes": int((boxes["project_split"] == s).sum()),
                "valid_boxes(>=32x32)": int(((boxes["project_split"] == s) & boxes["valid"]).sum()),
                "images_without_gt": int(((images["project_split"] == s) & (images["n_gt"] == 0)).sum())}
            for s in SPLITS + ["excluded_leak"]}).T
        t1.index.name = "split"
        md += ["## T1. Tổng quan theo split", md_table(t1)]

        # T2 class distribution
        cls = boxes.groupby(["project_split", "label"]).size().unstack(0).reindex(columns=SPLITS) \
            .fillna(0).astype(int)
        cls.index = [CLASSES[i] for i in cls.index]
        img_has = pd.DataFrame({s: [pct((images.loc[images["project_split"] == s, f"count_{c}"] > 0).mean())
                                    for c in CLASSES] for s in SPLITS}, index=list(CLASSES))
        t2 = pd.DataFrame({"boxes_all": cls.sum(axis=1).astype(int),
                           "share_boxes_%": (100 * cls.sum(axis=1) / cls.values.sum()).round(2),
                           **{f"%img_has@{s}": img_has[s] for s in SPLITS}})
        t2.index.name = "class"
        md += ["## T2. Phân bố lớp (số hộp; % ảnh có lớp đó theo split)", md_table(t2)]

        # T3 attributes per split
        att_rows = {}
        for col in ("timeofday", "weather", "scene"):
            for v in sorted(images[col].unique()):
                att_rows[f"{col}={v}"] = {s: pct((images.loc[images["project_split"] == s, col] == v).mean())
                                          for s in SPLITS}
        t3 = pd.DataFrame(att_rows).T
        t3.index.name = "attribute (% ảnh)"
        md += ["## T3. Thuộc tính ảnh theo split (%)", md_table(t3)]

        # T4 density and box size
        dens = {s: images.loc[images["project_split"] == s, "n_gt"].describe(percentiles=[.5, .9, .99])
                for s in SPLITS}
        t4 = pd.DataFrame(dens).T[["mean", "50%", "90%", "99%", "max"]].round(2)
        t4.index.name = "split (#GT/ảnh)"
        md += ["## T4. Mật độ GT mỗi ảnh", md_table(t4)]
        area = boxes["area"]
        size = pd.cut(area, [-1, 32 ** 2, 96 ** 2, np.inf], labels=["small<32²", "medium", "large>96²"])
        t5 = (pd.crosstab(boxes["label"], size, normalize="index") * 100).round(1)
        t5.index = [CLASSES[i] for i in t5.index]
        t5["occluded_%"] = (boxes.groupby("label")["occluded"].mean() * 100).round(1).to_numpy()
        t5["truncated_%"] = (boxes.groupby("label")["truncated"].mean() * 100).round(1).to_numpy()
        t5.index.name = "class (% hộp)"
        md += ["## T5. Kích thước hộp (ngưỡng COCO) và che khuất theo lớp", md_table(t5, "{:.1f}")]

        # T6 structural hardness base rates in the pool (H_struct) + report reference numbers
        hcfg = data_cfg["h_struct"]
        pool = images[images["project_split"] == "pool"]
        hs = h_struct(pool, hcfg["rare_classes"], hcfg["bad_weather"])
        t6 = pd.DataFrame({"base_rate_%": {
            "rare_class (rider/motorcycle/bicycle/train)": pct(hs["rare_class"].mean()),
            "night & (rain/snow/fog)": pct(hs["night_bad_weather"].mean()),
            "dense (top decile #GT)": pct(hs["dense"].mean()),
            "H_struct (any of the above)": pct(hs["H_struct"].mean()),
            "night": pct((pool["timeofday"] == "night").mean()),
            "rainy": pct((pool["weather"] == "rainy").mean()),
            "snowy": pct((pool["weather"] == "snowy").mean()),
            "foggy": pct((pool["weather"] == "foggy").mean()),
            "has rider": pct((pool["count_rider"] > 0).mean()),
            "has bicycle": pct((pool["count_bicycle"] > 0).mean()),
        }})
        t6.index.name = "pool (n=%d)" % len(pool)
        md += ["## T6. Tỉ lệ nền của nhãn khó cấu trúc H_struct trên Pool", md_table(t6)]
        hs.to_parquet(proc / "h_struct_pool.parquet")

        # T7 leakage (from splits summary)
        summ = json.loads((paths["splits"] / "summary.json").read_text(encoding="utf-8"))
        md += ["## T7. Rò rỉ giữa các split (pHash)",
               "```json\n" + json.dumps(summ.get("leakage", {}), indent=2) + "\n```"]

        for name, t in {"overview": t1, "classes": t2, "attributes": t3, "density": t4,
                        "box_sizes": t5, "h_struct_pool": t6}.items():
            t.to_csv(tables / f"E0_{name}.csv")
        (tables / "E0_tables.md").write_text("\n\n".join(md) + "\n", encoding="utf-8")

        # ---------------------------------------------------------------- figures
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK2})
        # F1 boxes per class (log scale: car dominates by 3+ orders of magnitude over train)
        c = t2["boxes_all"].sort_values()
        fig, ax = plt.subplots(figsize=(6.4, 3.4))
        ax.barh(c.index, c.values, color=BLUE, height=0.6)
        ax.set_xscale("log")
        for y, v in enumerate(c.values):
            ax.text(v * 1.08, y, f"{v:,}", va="center", fontsize=7.5, color=INK2)
        ax.set_title("Số hộp GT theo lớp (train + val, thang log)", loc="left", fontsize=10)
        style(ax)
        fig.tight_layout()
        fig.savefig(figs / "E0_boxes_per_class.png", dpi=150)
        plt.close(fig)

        # F2 GT per image distribution in the pool
        n = pool["n_gt"].clip(upper=80)
        fig, ax = plt.subplots(figsize=(6.4, 3.0))
        ax.hist(n, bins=np.arange(0, 82, 2), color=BLUE, edgecolor="white", linewidth=1.0)
        med, p90 = pool["n_gt"].median(), pool["n_gt"].quantile(0.9)
        for v, lab in ((med, f"trung vị {med:.0f}"), (p90, f"p90 {p90:.0f}")):
            ax.axvline(v, color=INK2, linewidth=1, linestyle="--")
            ax.text(v + 0.8, ax.get_ylim()[1] * 0.92, lab, fontsize=7.5, color=INK2)
        ax.set_title("Số GT mỗi ảnh trong Pool (cắt ở 80)", loc="left", fontsize=10)
        ax.set_xlabel("số hộp GT / ảnh")
        ax.set_ylabel("số ảnh")
        style(ax)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.grid(axis="x", visible=False)
        fig.tight_layout()
        fig.savefig(figs / "E0_gt_per_image_pool.png", dpi=150)
        plt.close(fig)

        run.log_metrics({"overview": t1.to_dict(), "h_struct_pool_%": t6["base_rate_%"].to_dict()})
        run.main_metric = f"H_struct(pool)={t6.loc['H_struct (any of the above)', 'base_rate_%']}%"


if __name__ == "__main__":
    main()
