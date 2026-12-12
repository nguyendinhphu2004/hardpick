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
import io
import json
import math
import multiprocessing
import os
import queue
import sys
import time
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


def _extract_fast_eval_data(orig_eval_imgs: list, orig_params_eval) -> dict:
    """Pre-extract sorted detection and GT arrays per class/image for fast NumPy COCO mAP."""
    k_cnt = len(orig_params_eval.catIds) if orig_params_eval.useCats else 1
    a_cnt = len(orig_params_eval.areaRng)
    i_cnt = len(orig_params_eval.imgIds)
    t_cnt = len(orig_params_eval.iouThrs)
    max_det = int(orig_params_eval.maxDets[-1])
    rec_thrs = np.asarray(orig_params_eval.recThrs, dtype=np.float64)

    gt_counts = np.zeros((k_cnt, i_cnt), dtype=np.int32)
    classes: list[dict] = []

    for k0 in range(k_cnt):
        nk = (k0 * a_cnt) * i_cnt
        score_chunks: list[np.ndarray] = []
        img_chunks: list[np.ndarray] = []
        dtm_chunks: list[np.ndarray] = []
        dtig_chunks: list[np.ndarray] = []

        for i in range(i_cnt):
            e = orig_eval_imgs[nk + i]
            if e is None:
                continue
            gt_counts[k0, i] = int(np.count_nonzero(np.asarray(e["gtIgnore"]) == 0))
            sc = np.asarray(e["dtScores"][:max_det], dtype=np.float64)
            if sc.size == 0:
                continue
            score_chunks.append(sc)
            img_chunks.append(np.full(sc.size, i, dtype=np.int32))
            dtm_chunks.append(np.asarray(e["dtMatches"][:, :max_det]) != 0)
            dtig_chunks.append(np.asarray(e["dtIgnore"][:, :max_det], dtype=bool))

        if not score_chunks:
            classes.append({
                "det_img": np.empty(0, dtype=np.int32),
                "tp_pos": None,
                "tp_img": None,
                "ig_pos": None,
                "tie_runs": None,
                "tie_img_ids": None,
                "tps_dense": None,
                "not_ig_dense": None,
            })
            continue

        dt_scores = np.concatenate(score_chunks)
        det_img = np.concatenate(img_chunks)
        dtm = np.concatenate(dtm_chunks, axis=1)
        dtig = np.concatenate(dtig_chunks, axis=1)

        # Preserve COCOeval mergesort order (-dtScores ascending image index tie-break).
        inds = np.argsort(-dt_scores, kind="mergesort")
        scores_s = dt_scores[inds]
        img_s = det_img[inds]
        dtm_s = dtm[:, inds]
        dtig_s = dtig[:, inds]

        # Detections ignored at every IoU threshold add 0 to both tp_sum and (fp_sum + tp_sum).
        keep = ~np.all(dtig_s, axis=0)
        if not keep.any():
            classes.append({
                "det_img": np.empty(0, dtype=np.int32),
                "tp_pos": None,
                "tp_img": None,
                "ig_pos": None,
                "tie_runs": None,
                "tie_img_ids": None,
                "tps_dense": None,
                "not_ig_dense": None,
            })
            continue

        if not keep.all():
            scores_s = scores_s[keep]
            img_s = img_s[keep]
            dtm_s = dtm_s[:, keep]
            dtig_s = dtig_s[:, keep]

        not_ig_s = np.logical_not(dtig_s)
        tps_s = np.logical_and(dtm_s, not_ig_s)

        tie_runs = None
        tie_img_ids = None
        tps_dense = None
        not_ig_dense = None
        if scores_s.size > 1:
            same_tie = (scores_s[:-1] == scores_s[1:]) & (img_s[:-1] == img_s[1:])
            if np.any(same_tie):
                diff = np.diff(np.concatenate(([False], same_tie, [False])).astype(np.int8))
                starts = np.flatnonzero(diff == 1)
                ends = np.flatnonzero(diff == -1) + 1
                tie_runs = [(int(s), int(e), int(img_s[s])) for s, e in zip(starts, ends)]
                tie_img_ids = np.unique(np.array([g for _, _, g in tie_runs], dtype=np.int32))
                tps_dense = tps_s
                not_ig_dense = not_ig_s

        tp_pos = [np.flatnonzero(tps_s[t]).astype(np.int32) for t in range(t_cnt)]
        tp_img = [img_s[pos] for pos in tp_pos]
        ig_pos = [np.flatnonzero(dtig_s[t]).astype(np.int32) for t in range(t_cnt)] if np.any(dtig_s) else None

        classes.append({
            "det_img": img_s,
            "tp_pos": tp_pos,
            "tp_img": tp_img,
            "ig_pos": ig_pos,
            "tie_runs": tie_runs,
            "tie_img_ids": tie_img_ids,
            "tps_dense": tps_dense,
            "not_ig_dense": not_ig_dense,
        })

    return {
        "T": t_cnt,
        "R": int(rec_thrs.size),
        "K": k_cnt,
        "I0": i_cnt,
        "rec_thrs": rec_thrs,
        "gt_counts": gt_counts,
        "classes": classes,
    }


def _expand_tie_indices(
    det_img: np.ndarray,
    weights: np.ndarray,
    tie_runs: list[tuple[int, int, int]],
) -> tuple[np.ndarray, np.ndarray]:
    """Expand intra-image tied score blocks so multiplicity > 1 interleaves bit-exactly like COCOeval."""
    parts_idx: list[np.ndarray] = []
    parts_w: list[np.ndarray] = []
    cursor = 0
    for s, e, g in tie_runs:
        w_g = int(weights[g])
        if w_g <= 1:
            continue
        if s > cursor:
            pos = cursor + np.flatnonzero(weights[det_img[cursor:s]])
            if pos.size:
                parts_idx.append(pos.astype(np.int32))
                parts_w.append(weights[det_img[pos]].astype(np.int64))
        blk = np.tile(np.arange(s, e, dtype=np.int32), w_g)
        parts_idx.append(blk)
        parts_w.append(np.ones(blk.size, dtype=np.int64))
        cursor = e

    if cursor < det_img.size:
        pos = cursor + np.flatnonzero(weights[det_img[cursor:]])
        if pos.size:
            parts_idx.append(pos.astype(np.int32))
            parts_w.append(weights[det_img[pos]].astype(np.int64))

    if not parts_idx:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int64)
    return np.concatenate(parts_idx), np.concatenate(parts_w)


def _fast_map_from_weights(fast_data: dict, weights: np.ndarray) -> float:
    """Pure-NumPy exact COCO mAP@[.5:.95] for multiset image weights ``weights``."""
    t_cnt = fast_data["T"]
    r_cnt = fast_data["R"]
    k_cnt = fast_data["K"]
    rec_thrs = fast_data["rec_thrs"]
    eps = np.spacing(1)
    w_i64 = np.asarray(weights, dtype=np.int64)
    npigs = (fast_data["gt_counts"] * w_i64).sum(axis=1)

    prec = -np.ones((t_cnt, r_cnt, k_cnt), dtype=np.float64)
    classes = fast_data["classes"]

    for k0 in range(k_cnt):
        npig = int(npigs[k0])
        if npig == 0:
            continue
        prec[:, :, k0] = 0.0
        cdata = classes[k0]
        det_img = cdata["det_img"]
        if det_img.size == 0:
            continue

        tie_runs = cdata["tie_runs"]
        if tie_runs is not None and np.any(weights[cdata["tie_img_ids"]] > 1):
            sel_idx, wa = _expand_tie_indices(det_img, weights, tie_runs)
            if sel_idx.size == 0:
                continue
            tps_sub = cdata["tps_dense"][:, sel_idx]
            not_ig_sub = cdata["not_ig_dense"][:, sel_idx]
            for t in range(t_cnt):
                tp_sum = np.cumsum(np.where(tps_sub[t], wa, 0), dtype=np.float64)
                if tp_sum[-1] == 0.0:
                    continue
                den_sum = np.cumsum(np.where(not_ig_sub[t], wa, 0), dtype=np.float64)
                rc = tp_sum / npig
                pr = tp_sum / (den_sum + eps)
                pr = np.maximum.accumulate(pr[::-1])[::-1]
                idx = np.searchsorted(rc, rec_thrs, side="left")
                valid_r = idx < pr.size
                if valid_r.any():
                    prec[t, valid_r, k0] = pr[idx[valid_r]]
            continue

        w_det = weights[det_img]
        denom_full = np.cumsum(w_det, dtype=np.int64)
        if denom_full[-1] == 0:
            continue

        ig_pos = cdata["ig_pos"]
        tp_pos_list = cdata["tp_pos"]
        tp_img_list = cdata["tp_img"]

        for t in range(t_cnt):
            tp_pos_t = tp_pos_list[t]
            if tp_pos_t.size == 0:
                continue
            w_tp = weights[tp_img_list[t]]
            act = np.flatnonzero(w_tp)
            if act.size == 0:
                continue

            tp_c = np.cumsum(w_tp[act], dtype=np.float64)
            tp_locs = tp_pos_t[act]
            if ig_pos is None or ig_pos[t].size == 0:
                den_c = denom_full[tp_locs].astype(np.float64) + eps
            else:
                w_t = w_det.copy()
                w_t[ig_pos[t]] = 0
                denom_t = np.cumsum(w_t, dtype=np.int64)
                den_c = denom_t[tp_locs].astype(np.float64) + eps

            rc = tp_c / npig
            pr = tp_c / den_c
            pr = np.maximum.accumulate(pr[::-1])[::-1]
            idx = np.searchsorted(rc, rec_thrs, side="left")
            valid_r = idx < pr.size
            if valid_r.any():
                prec[t, valid_r, k0] = pr[idx[valid_r]]

    valid = prec > -1.0
    return float(prec[valid].mean()) if valid.any() else 0.0


def _map_at_indices(ev, orig_eval_imgs: list, orig_params_eval, boot_idx: np.ndarray) -> float:
    """Exact COCO mAP@[.5:.95] on a resampled list of image indices without re-running IoU matching."""
    del ev
    fast_data = _extract_fast_eval_data(orig_eval_imgs, orig_params_eval)
    weights = np.bincount(np.asarray(boot_idx, dtype=np.int64), minlength=fast_data["I0"]).astype(np.int32)
    return _fast_map_from_weights(fast_data, weights)


def _resolve_workers(workers: int | None, n_boot: int) -> int:
    has_fork = "fork" in multiprocessing.get_all_start_methods()
    if not has_fork or n_boot <= 1:
        return 1
    if workers is not None and int(workers) == 1:
        return 1
    if workers is None or int(workers) <= 0:
        return min(os.cpu_count() or 1, 8, n_boot) if n_boot >= 64 else 1
    return min(int(workers), n_boot)


def _bootstrap_worker(
    tasks: list[tuple[int, int]],
    all_weights: list[np.ndarray],
    base_fast: dict,
    cand_fasts: list[tuple[str, dict]],
    out_q,
) -> None:
    try:
        for start, end in tasks:
            cand_vals = {name: np.empty(end - start, dtype=np.float64) for name, _ in cand_fasts}
            for offset, b in enumerate(range(start, end)):
                w = all_weights[b]
                base_map = _fast_map_from_weights(base_fast, w)
                for name, cfast in cand_fasts:
                    cand_vals[name][offset] = (_fast_map_from_weights(cfast, w) - base_map) * 100.0
            out_q.put(("ok", start, end, cand_vals))
    except BaseException as exc:
        out_q.put(("err", f"{type(exc).__name__}: {exc}", -1, None))


def paired_bootstrap_coco_map(
    coco_json: Path,
    baseline_cache: PredictionCache,
    candidate_caches: Mapping[str, PredictionCache],
    img_ids: Sequence[str],
    n_boot: int = 1000,
    seed: int = 0,
    progress_label: str | None = None,
    workers: int = 0,
) -> dict[str, dict[str, float]]:
    """Paired bootstrap over ``img_ids`` comparing each candidate vs baseline on exact COCO mAP."""
    ev_base = _build_coco_eval(coco_json, baseline_cache, img_ids)
    base_img_ids = list(ev_base._paramsEval.imgIds)
    base_fast = _extract_fast_eval_data(list(ev_base.evalImgs), ev_base._paramsEval)
    del ev_base

    cand_fasts: list[tuple[str, dict]] = []
    for name, cache in candidate_caches.items():
        ev = _build_coco_eval(coco_json, cache, img_ids)
        if list(ev._paramsEval.imgIds) != base_img_ids:
            raise RuntimeError(f"image id mismatch in COCOeval for {name}")
        cand_fasts.append((name, _extract_fast_eval_data(list(ev.evalImgs), ev._paramsEval)))
        del ev

    n_imgs = len(base_img_ids)
    rng = np.random.default_rng(seed)
    all_weights = [
        np.bincount(rng.integers(0, n_imgs, size=n_imgs), minlength=n_imgs).astype(np.int32)
        for _ in range(n_boot)
    ]

    deltas: dict[str, np.ndarray] = {name: np.empty(n_boot, dtype=np.float64) for name in candidate_caches}
    step = max(1, n_boot // 5)
    tag = f" ({progress_label})" if progress_label else ""
    n_workers = _resolve_workers(workers, n_boot)
    t0 = time.perf_counter()

    if n_workers == 1:
        for b in range(n_boot):
            w = all_weights[b]
            base_map = _fast_map_from_weights(base_fast, w)
            for name, cfast in cand_fasts:
                deltas[name][b] = (_fast_map_from_weights(cfast, w) - base_map) * 100.0
            if (b + 1) % step == 0 or (b + 1) == n_boot:
                print(f"  [bootstrap{tag}] {b + 1}/{n_boot} ({time.perf_counter() - t0:.1f}s)", flush=True)
    else:
        chunk_size = max(1, min(50, (n_boot + n_workers * 4 - 1) // (n_workers * 4)))
        chunks = [(s, min(s + chunk_size, n_boot)) for s in range(0, n_boot, chunk_size)]
        n_workers = min(n_workers, len(chunks))

        ctx = multiprocessing.get_context("fork")
        out_q = ctx.Queue()
        procs = [
            ctx.Process(
                target=_bootstrap_worker,
                args=(chunks[w::n_workers], all_weights, base_fast, cand_fasts, out_q),
            )
            for w in range(n_workers)
        ]
        completed = 0
        next_log = step
        try:
            for p in procs:
                p.start()
            received = 0
            while received < len(chunks):
                try:
                    msg = out_q.get(timeout=1.0)
                except queue.Empty:
                    failed = [p.exitcode for p in procs if p.exitcode not in (None, 0)]
                    if failed:
                        raise RuntimeError(f"bootstrap worker crashed with exit codes {failed}")
                    if all(not p.is_alive() for p in procs) and out_q.empty():
                        raise RuntimeError("bootstrap workers exited before returning all chunks")
                    continue
                status, a1, a2, cand_vals = msg
                if status != "ok":
                    raise RuntimeError(f"bootstrap worker error: {a1}")
                start, end = int(a1), int(a2)
                for name, arr in cand_vals.items():
                    deltas[name][start:end] = arr
                received += 1
                completed += end - start
                if completed >= next_log or received == len(chunks):
                    print(
                        f"  [bootstrap{tag}] {completed}/{n_boot} "
                        f"({time.perf_counter() - t0:.1f}s, workers={n_workers})",
                        flush=True,
                    )
                    while next_log <= completed:
                        next_log += step
        finally:
            for p in procs:
                if p.is_alive():
                    p.terminate()
            for p in procs:
                p.join(timeout=5.0)
            out_q.close()
            out_q.join_thread()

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
    ap.add_argument("--workers", type=int, default=0, help="0=auto multiprocessing when n_boot >= 64, 1=sequential")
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
            progress_label="overall",
            workers=args.workers,
        )
        boot_night: dict[str, dict[str, float]] = {}
        if slice_ids["night"]:
            boot_night = paired_bootstrap_coco_map(
                coco_json,
                caches[base_name],
                {k: caches[k] for k in cand_map},
                slice_ids["night"],
                n_boot=args.n_boot,
                seed=args.seed + 1,
                progress_label="night",
                workers=args.workers,
            )

        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "baseline": base_name,
            "summary": summary,
            "paired_bootstrap_vs_baseline": boot,
            "paired_bootstrap_night_vs_baseline": boot_night,
        }
        (out_dir / "comparison_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        _plot_charts(summary, out_dir)

        lines = [
            f"# Evaluation Comparison on Split `{args.split}` (Baseline: `{base_name}`, n_boot={args.n_boot})",
            "",
            "| Model / Selection | mAP@[.5:.95] | AP50 | AP_small | AP_rare | Night mAP | Rain/Snow mAP | Δ vs Base (pp) | 95% Boot CI | p(Δ≤0) | Night 95% CI |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for name, s in summary.items():
            ov = s["overall"]
            sl = s["slices"]
            b = boot.get(name)
            bn = boot_night.get(name)
            delta_s = f"{(ov['mAP'] - summary[base_name]['overall']['mAP']) * 100:+.2f}" if name != base_name else "0.00"
            ci_s = f"[{b['ci95_lo_pp']:+.2f}, {b['ci95_hi_pp']:+.2f}]" if b else "—"
            p_s = f"{b['p_le_0']:.4f}" if b else "—"
            cin_s = f"[{bn['ci95_lo_pp']:+.2f}, {bn['ci95_hi_pp']:+.2f}]" if bn else "—"
            lines.append(
                f"| `{name}` | {ov['mAP']:.4f} | {ov['AP50']:.4f} | {ov['AP_small']:.4f} | {ov['AP_rare']:.4f} | "
                f"{sl.get('night', {}).get('mAP', float('nan')):.4f} | "
                f"{sl.get('rainy_snowy', {}).get('mAP', float('nan')):.4f} | {delta_s} | {ci_s} | {p_s} | {cin_s} |"
            )
        lines.append("")
        lines.append("### Statistical Significance Verdict (α = 0.05)")
        for cname, b in boot.items():
            sig = "**Statistically significant (CI95 > 0, α=0.05)** — Đạt ý nghĩa thống kê" if b["ci_gt_0"] else "Not significant at α=0.05 (CI95 crosses 0)"
            bn = boot_night.get(cname)
            night_txt = f" | Night CI95: [{bn['ci95_lo_pp']:+.2f}, {bn['ci95_hi_pp']:+.2f}] pp" if bn else ""
            lines.append(
                f"- `{cname}` vs `{base_name}`: mean Δ = {b['delta_mean_pp']:+.2f} pp, "
                f"CI95 = [{b['ci95_lo_pp']:+.2f}, {b['ci95_hi_pp']:+.2f}] pp, p(Δ≤0) = {b['p_le_0']:.4f}{night_txt} → {sig}"
            )
        md_text = "\n".join(lines) + "\n"
        (out_dir / "comparison_table.md").write_text(md_text, encoding="utf-8")
        run.log.info("\n%s", md_text)
        run.log_metrics(payload)
        run.main_metric = f"evaluated {len(caches)} runs vs {base_name}"


if __name__ == "__main__":
    main()
