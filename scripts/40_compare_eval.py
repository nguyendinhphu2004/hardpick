"""Statistical comparison & slice evaluation on test split T (1,000x paired bootstrap + charts).

Example:
    python scripts/40_compare_eval.py \\
        --baseline rnd-s0=outputs/cache/ds_rfdetr_m/T_orig_colab-rnd-s0.parquet \\
        --candidates ours=outputs/cache/ds_rfdetr_m/T_orig_colab-cb-strat-qbc-div.parquet \\
        --out-dir docs/analysis/v3_eval
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import io
import json
import math
import sys
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hardsel import CLASSES  # noqa: E402
from hardsel.data.predictions import PredictionCache  # noqa: E402
from hardsel.utils import RunContext, get_paths  # noqa: E402

RARE_CLASS_IDS = (1, 6, 7, 5)  # rider, motorcycle, bicycle, train


def _build_coco_eval(coco_json: Path, cache: PredictionCache, img_ids: Sequence[str] | None = None):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(coco_json))
    name2id = {im["bdd_name"]: im["id"] for im in gt.dataset["images"]}
    eval_names = list(img_ids) if img_ids is not None else list(cache.image_ids)
    eval_coco_ids = sorted({name2id[n] for n in eval_names if n in name2id})
    df = cache.df[cache.df["image_id"].isin(set(eval_names))]
    dets = [
        {
            "image_id": name2id[r.image_id],
            "category_id": int(r.label),
            "bbox": [float(r.x1), float(r.y1), float(r.x2 - r.x1), float(r.y2 - r.y1)],
            "score": float(r.score),
        }
        for r in df.itertuples()
        if r.image_id in name2id
    ]
    with contextlib.redirect_stdout(io.StringIO()):
        dt = gt.loadRes(dets) if dets else gt.loadRes([])
        ev = COCOeval(gt, dt, "bbox")
        ev.params.imgIds = eval_coco_ids
        ev.evaluate()
    return ev


def _metrics_from_eval(ev) -> dict[str, float]:
    with contextlib.redirect_stdout(io.StringIO()):
        ev.accumulate()
        ev.summarize()
    s = ev.stats
    out = {
        "mAP": float(s[0]),
        "AP50": float(s[1]),
        "AP75": float(s[2]),
        "AP_small": float(s[3]),
        "AP_medium": float(s[4]),
        "AP_large": float(s[5]),
        "AR100": float(s[8]),
    }
    prec = ev.eval["precision"]  # (T, R, K, A, M)
    rare_aps = []
    for k, cid in enumerate(ev.params.catIds):
        p = prec[:, :, k, 0, -1]
        ap = float(p[p > -1].mean()) if (p > -1).any() else float("nan")
        out[f"AP_{CLASSES[cid]}"] = ap
        if cid in RARE_CLASS_IDS and not math.isnan(ap):
            rare_aps.append(ap)
    out["AP_rare"] = float(np.mean(rare_aps)) if rare_aps else float("nan")
    return out


def _map_at_indices(ev, orig_eval_imgs: list, orig_params_eval, boot_idx: np.ndarray) -> float:
    """Exact COCO mAP@[.5:.95] on a resampled list of image indices without re-running IoU matching."""
    K0 = len(orig_params_eval.catIds) if orig_params_eval.useCats else 1
    A0 = len(orig_params_eval.areaRng)
    I0 = len(orig_params_eval.imgIds)
    n_b = len(boot_idx)
    new_eval_imgs = [None] * (K0 * A0 * n_b)
    for k0 in range(K0):
        for a0 in range(A0):
            src_base = (k0 * A0 + a0) * I0
            dst_base = (k0 * A0 + a0) * n_b
            for pos, idx in enumerate(boot_idx):
                new_eval_imgs[dst_base + pos] = orig_eval_imgs[src_base + int(idx)]

    ev.evalImgs = new_eval_imgs
    fake_ids = list(range(n_b))
    ev.params.imgIds = fake_ids
    ev._paramsEval.imgIds = fake_ids
    with contextlib.redirect_stdout(io.StringIO()):
        ev.accumulate()
    p = ev.eval["precision"][:, :, :, 0, -1]
    valid = p > -1
    return float(p[valid].mean()) if valid.any() else 0.0


def paired_bootstrap_coco_map(
    coco_json: Path,
    baseline_cache: PredictionCache,
    candidate_caches: Mapping[str, PredictionCache],
    img_ids: Sequence[str],
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, dict[str, float]]:
    """Paired bootstrap over ``img_ids`` comparing each candidate vs baseline on exact COCO mAP."""
    ev_base = _build_coco_eval(coco_json, baseline_cache, img_ids)
    base_orig_imgs = list(ev_base.evalImgs)
    base_orig_pe = copy.deepcopy(ev_base._paramsEval)

    evs = {}
    orig_imgs = {}
    orig_pes = {}
    for name, cache in candidate_caches.items():
        ev = _build_coco_eval(coco_json, cache, img_ids)
        if ev._paramsEval.imgIds != base_orig_pe.imgIds:
            raise RuntimeError(f"image id mismatch in COCOeval for {name}")
        evs[name] = ev
        orig_imgs[name] = list(ev.evalImgs)
        orig_pes[name] = copy.deepcopy(ev._paramsEval)

    n_imgs = len(base_orig_pe.imgIds)
    rng = np.random.default_rng(seed)
    deltas: dict[str, np.ndarray] = {name: np.empty(n_boot, dtype=np.float64) for name in candidate_caches}
    for b in range(n_boot):
        boot_idx = rng.integers(0, n_imgs, size=n_imgs)
        base_map = _map_at_indices(ev_base, base_orig_imgs, base_orig_pe, boot_idx)
        for name in candidate_caches:
            cand_map = _map_at_indices(evs[name], orig_imgs[name], orig_pes[name], boot_idx)
            deltas[name][b] = (cand_map - base_map) * 100.0  # percentage points

    out: dict[str, dict[str, float]] = {}
    for name, d in deltas.items():
        lo, hi = np.percentile(d, [2.5, 97.5])
        p_one_sided = float((d <= 0.0).mean())
        out[name] = {
            "delta_mean_pp": round(float(d.mean()), 4),
            "ci95_lo_pp": round(float(lo), 4),
            "ci95_hi_pp": round(float(hi), 4),
            "p_le_0": round(p_one_sided, 4),
            "ci_gt_0": bool(lo > 0.0),
        }
    return out


def _plot_charts(summary: dict[str, dict], out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = list(summary.keys())
    # 1) Slice comparison
    slices = ["overall", "night", "daytime", "rainy_snowy", "dense_top10pct", "AP_rare", "AP_small"]
    x = np.arange(len(slices))
    width = 0.8 / max(len(models), 1)
    fig, ax = plt.subplots(figsize=(11, 4.8))
    for idx, m in enumerate(models):
        vals = [
            summary[m]["overall"]["mAP"] if s == "overall"
            else summary[m]["overall"].get(s, summary[m]["slices"].get(s, {}).get("mAP", np.nan))
            for s in slices
        ]
        ax.bar(x + (idx - (len(models) - 1) / 2) * width, vals, width=width, label=m)
    ax.set_xticks(x)
    ax.set_xticklabels(["All", "Night", "Daytime", "Rain/Snow", "Dense 10%", "Rare Cls", "Small"])
    ax.set_ylabel("mAP@[.5:.95]")
    ax.set_title("Downstream Detection Performance Across Domain Slices (T)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "slice_comparison.png", dpi=150)
    plt.close(fig)

    # 2) Per-class AP
    xc = np.arange(len(CLASSES))
    fig, ax = plt.subplots(figsize=(12, 4.8))
    for idx, m in enumerate(models):
        vals = [summary[m]["overall"].get(f"AP_{c}", np.nan) for c in CLASSES]
        ax.bar(xc + (idx - (len(models) - 1) / 2) * width, vals, width=width, label=m)
    ax.set_xticks(xc)
    ax.set_xticklabels(CLASSES, rotation=25, ha="right")
    ax.set_ylabel("AP@[.5:.95]")
    ax.set_title("Per-Class AP@[.5:.95] on Test Split T")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "per_class_ap.png", dpi=150)
    plt.close(fig)


def _parse_kv(items: Sequence[str]) -> dict[str, Path]:
    out = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"expected name=path, got {item!r}")
        k, v = item.split("=", 1)
        out[k] = Path(v)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", required=True, help="name=path_to_T_cache.parquet")
    ap.add_argument("--candidates", nargs="+", required=True, help="one or more name=path_to_T_cache.parquet")
    ap.add_argument("--split", default="T")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default="docs/analysis/v3_eval")
    args = ap.parse_args()

    with RunContext("compare_eval", config=vars(args), tag=args.split) as run:
        paths = get_paths()
        coco_json = paths["data_processed"] / "coco" / f"{args.split}.json"
        im = pd.read_parquet(paths["data_processed"] / "images.parquet").set_index("image_id")

        base_map = _parse_kv([args.baseline])
        cand_map = _parse_kv(args.candidates)
        all_paths = {**base_map, **cand_map}
        caches = {k: PredictionCache.read(p) for k, p in all_paths.items()}

        base_name = next(iter(base_map))
        base_ids = caches[base_name].image_ids
        im_sub = im.reindex(base_ids)
        dense_thr = float(im_sub["n_gt"].quantile(0.90))
        slice_ids = {
            "night": im_sub.index[im_sub["timeofday"] == "night"].tolist(),
            "daytime": im_sub.index[im_sub["timeofday"] == "daytime"].tolist(),
            "rainy_snowy": im_sub.index[im_sub["weather"].isin(["rainy", "snowy"])].tolist(),
            "dense_top10pct": im_sub.index[im_sub["n_gt"] >= dense_thr].tolist(),
        }

        summary: dict[str, dict] = {}
        for name, cache in caches.items():
            ev_all = _build_coco_eval(coco_json, cache, base_ids)
            ov = _metrics_from_eval(ev_all)
            sl_res = {}
            for sl_name, sids in slice_ids.items():
                if sids:
                    ev_sl = _build_coco_eval(coco_json, cache, sids)
                    sl_res[sl_name] = _metrics_from_eval(ev_sl)
            summary[name] = {"overall": ov, "slices": sl_res}

        boot = paired_bootstrap_coco_map(
            coco_json,
            caches[base_name],
            {k: caches[k] for k in cand_map},
            base_ids,
            n_boot=args.n_boot,
            seed=args.seed,
        )

        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        payload = {"baseline": base_name, "summary": summary, "paired_bootstrap_vs_baseline": boot}
        (out_dir / "comparison_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        _plot_charts(summary, out_dir)

        lines = [
            f"# Evaluation Comparison on Split `{args.split}` (Baseline: `{base_name}`)",
            "",
            "| Model / Selection | mAP@[.5:.95] | AP50 | AP_small | AP_rare | Night mAP | Rain/Snow mAP | Δ vs Base (pp) | 95% Boot CI |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for name, s in summary.items():
            ov = s["overall"]
            sl = s["slices"]
            b = boot.get(name)
            delta_s = f"{(ov['mAP'] - summary[base_name]['overall']['mAP']) * 100:+.2f}" if name != base_name else "0.00"
            ci_s = f"[{b['ci95_lo_pp']:+.2f}, {b['ci95_hi_pp']:+.2f}]" if b else "—"
            lines.append(
                f"| `{name}` | {ov['mAP']:.4f} | {ov['AP50']:.4f} | {ov['AP_small']:.4f} | {ov['AP_rare']:.4f} | "
                f"{sl.get('night', {}).get('mAP', float('nan')):.4f} | "
                f"{sl.get('rainy_snowy', {}).get('mAP', float('nan')):.4f} | {delta_s} | {ci_s} |"
            )
        md_text = "\n".join(lines) + "\n"
        (out_dir / "comparison_table.md").write_text(md_text, encoding="utf-8")
        run.log.info("\n%s", md_text)
        run.log_metrics(payload)
        run.main_metric = f"evaluated {len(caches)} runs vs {base_name}"


if __name__ == "__main__":
    main()
