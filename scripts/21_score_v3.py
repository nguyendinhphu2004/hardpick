"""v3 step 1: score every image of U with the 4-member 10-class committee + TTA + lighting stats (100% label-free).

1. Read Q2/v3 caches (orig view) for active committee members; synthesize virtual ``rider`` boxes for COCO
   members (C1/C2/C3) and retain all 10 classes for open-vocab C4 (YOLO-Worldv2-L).
2. Fit label-free CountMatcher across active members on the 8 shared mapped classes and calibrate all scores.
3. Fit label-free inverse-frequency class weights ``w_c`` on U predictions.
4. Compute per-image: ``s_cb_cmt``, ``s_cmt``, ``s_tta`` (orig vs hflip), ``s_rare``, ``pred_count_0..9``.
5. Compute fast image lighting stats (mean_luma, p90_luma, dark_frac, laplacian_var) and merge optional
   CLIP lighting probabilities if available.

Output:
    outputs/scores/<split>_scores_<out_tag>.parquet
    outputs/scores/<split>_lighting_<out_tag>.parquet
    outputs/scores/count_matching_<out_tag>.json
    outputs/scores/class_weights_<out_tag>.json
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hardsel import CLASSES, NUM_CLASSES  # noqa: E402
from hardsel.data.predictions import ImageDets  # noqa: E402
from hardsel.models.common import MAPPED_CLASSES, cache_path, image_paths, split_image_ids  # noqa: E402
from hardsel.scoring.advanced import (  # noqa: E402
    compute_lighting_row,
    consensus_class_counts,
    fit_class_weights,
    score_cb_committee_image,
    score_rare_richness,
    score_tta_consistency,
    synthesize_rider_boxes,
)
from hardsel.scoring.count_match import CountMatcher  # noqa: E402
from hardsel.utils import RunContext, get_paths  # noqa: E402

DEFAULT_MEMBERS = ["c1_frcnn", "c2_yolox", "c3_dfine", "c4_yoloworld_l"]
DEFAULT_TTA_MEMBERS = ["c3_dfine", "c4_yoloworld_l"]
OV_MEMBERS = {"c4_yoloworld_l"}


def _read_cache_df(member: str, split: str, view: str, tag: str, keep_ids: set[str] | None = None) -> pd.DataFrame:
    p = cache_path(member, split, view, tag)
    df = pq.read_table(p, columns=["image_id", "x1", "y1", "x2", "y2", "score", "label"]).to_pandas()
    if keep_ids is not None:
        df = df[df["image_id"].isin(keep_ids)]
    if member not in OV_MEMBERS:
        # Keep only the 8 mapped COCO classes; rider is synthesized later via spatial proxy
        df = df[df["label"].isin(MAPPED_CLASSES)]
    return df


def _df_to_dets(df: pd.DataFrame, ids: list[str]) -> dict[str, ImageDets]:
    out = {i: ImageDets.empty() for i in ids}
    if len(df) == 0:
        return out
    df = df.sort_values("image_id", kind="stable")
    keys = df["image_id"].to_numpy()
    b = df[["x1", "y1", "x2", "y2"]].to_numpy(np.float32)
    s = df["score"].to_numpy(np.float32)
    lab = df["label"].to_numpy(np.int64)
    starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
    ends = np.r_[starts[1:], len(keys)]
    for a, z in zip(starts, ends):
        iid = keys[a]
        if iid in out:
            out[iid] = ImageDets(b[a:z], s[a:z], lab[a:z])
    return out


def _score_chunk(args):
    chunk_ids, orig_sub, hflip_sub, members, tta_members, class_weights, t_low, iou_thr, lam, topk, small_boost = args
    ov_set = set(members) & OV_MEMBERS
    rows = []
    for iid in chunk_ids:
        ds = [orig_sub[m][iid] for m in members]
        cb = score_cb_committee_image(ds, class_weights, iou_thr=iou_thr, lam=lam, topk=topk, small_boost=small_boost)
        tta_vals = [
            score_tta_consistency(hflip_sub[m]["orig"][iid], hflip_sub[m]["hflip"][iid], class_weights,
                                  iou_thr=iou_thr, topk=topk)
            for m in tta_members
        ]
        s_tta = float(np.mean(tta_vals)) if tta_vals else 0.0
        counts = consensus_class_counts(ds, members, iou_thr=iou_thr, ov_members=ov_set)
        s_rare = score_rare_richness(counts, class_weights)
        total_dets = int(sum(len(d.filter(d.scores >= max(t_low, 0.20))) for d in ds))
        row = {
            "image_id": iid,
            "s_cb_cmt": cb["s_cb_cmt"],
            "s_cmt": cb["s_cmt"],
            "s_tta": s_tta,
            "s_rare": s_rare,
            "n_clusters": cb["n_clusters"],
            "n_small_clusters": cb["n_small_clusters"],
            "total_pred_dets": total_dets,
        }
        for cid in range(NUM_CLASSES):
            row[f"pred_count_{cid}"] = float(counts[cid])
        rows.append(row)
    return pd.DataFrame(rows).set_index("image_id")


def _lighting_worker(args):
    iid, path = args
    return iid, compute_lighting_row(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="U")
    ap.add_argument("--members", nargs="+", default=DEFAULT_MEMBERS)
    ap.add_argument("--tta-members", nargs="+", default=DEFAULT_TTA_MEMBERS)
    ap.add_argument("--allow-missing", action="store_true",
                    help="skip members whose cache parquet does not exist (useful for FAST_MODE)")
    ap.add_argument("--tag", default="v3", help="prediction cache tag")
    ap.add_argument("--out-tag", default="v3")
    ap.add_argument("--gamma", type=float, default=0.5)
    ap.add_argument("--w-max", type=float, default=5.0)
    ap.add_argument("--t-low", type=float, default=0.05)
    ap.add_argument("--iou-thr", type=float, default=0.55)
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--small-boost", type=float, default=1.25)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    with RunContext("score_v3", config=vars(args), tag=f"{args.split}-{args.out_tag}") as run:
        paths = get_paths()
        ids = split_image_ids(args.split, args.limit)
        keep_ids = set(ids) if args.limit else None

        active_members = []
        for m in args.members:
            p = cache_path(m, args.split, "orig", args.tag)
            if p.exists():
                active_members.append(m)
            elif args.allow_missing:
                run.log.warning("missing cache %s -> skipped (--allow-missing)", p)
            else:
                raise FileNotFoundError(f"missing committee cache: {p}")
        if not active_members:
            raise RuntimeError("no active committee caches found")

        active_tta = [
            m for m in args.tta_members
            if m in active_members and cache_path(m, args.split, "hflip", args.tag).exists()
        ]
        run.log.info("active members: %s | active TTA: %s", active_members, active_tta)

        raw_orig = {m: _read_cache_df(m, args.split, "orig", args.tag, keep_ids) for m in active_members}
        for m, d in raw_orig.items():
            run.log.info("%s orig: %d raw dets (%.1f / img)", m, len(d), len(d) / len(ids))

        # Fit CountMatcher purely on the 8 shared mapped classes so OV extra classes don't skew calibration
        shared_scores = {
            m: d.loc[d["label"].isin(MAPPED_CLASSES), "score"].to_numpy()
            for m, d in raw_orig.items()
        }
        cm = CountMatcher.fit(shared_scores, {m: len(ids) for m in active_members})
        out_dir = paths["artifacts"] / "scores"
        out_dir.mkdir(parents=True, exist_ok=True)
        cm.save(out_dir / f"count_matching_{args.out_tag}.json")
        run.log_metrics({"boxes_per_image_at_raw_threshold": cm.summary()}, step="count_matching")

        orig_dets: dict[str, dict[str, ImageDets]] = {}
        for m, d in raw_orig.items():
            dc = d.copy()
            dc["score"] = cm.apply(m, dc["score"].to_numpy())
            dc = dc[dc["score"] >= args.t_low]
            dets_m = _df_to_dets(dc, ids)
            if m not in OV_MEMBERS:
                dets_m = {iid: synthesize_rider_boxes(det) for iid, det in dets_m.items()}
            orig_dets[m] = dets_m
            run.log.info("%s calibrated (>= %.2f + proxy): %.1f dets / img",
                         m, args.t_low, sum(len(v) for v in dets_m.values()) / len(ids))
        del raw_orig

        hflip_dets: dict[str, dict[str, ImageDets]] = {}
        for m in active_tta:
            hf = _read_cache_df(m, args.split, "hflip", args.tag, keep_ids)
            hf = hf.copy()
            hf["score"] = cm.apply(m, hf["score"].to_numpy())
            hf = hf[hf["score"] >= args.t_low]
            dets_hf = _df_to_dets(hf, ids)
            if m not in OV_MEMBERS:
                dets_hf = {iid: synthesize_rider_boxes(det) for iid, det in dets_hf.items()}
            hflip_dets[m] = dets_hf

        class_weights = fit_class_weights(orig_dets, active_members, gamma=args.gamma, w_max=args.w_max)
        cw_map = {CLASSES[c]: round(float(class_weights[c]), 4) for c in range(NUM_CLASSES)}
        (out_dir / f"class_weights_{args.out_tag}.json").write_text(
            json.dumps({"gamma": args.gamma, "w_max": args.w_max, "weights": cw_map}, indent=2),
            encoding="utf-8",
        )
        run.log.info("label-free class weights: %s", cw_map)

        chunks = np.array_split(np.asarray(ids), max(1, args.workers * 4))
        jobs = []
        for ch in chunks:
            ch_list = ch.tolist()
            orig_sub = {m: {i: orig_dets[m][i] for i in ch_list} for m in active_members}
            hf_sub = {
                m: {
                    "orig": {i: orig_dets[m][i] for i in ch_list},
                    "hflip": {i: hflip_dets[m][i] for i in ch_list},
                }
                for m in active_tta
            }
            jobs.append((ch_list, orig_sub, hf_sub, active_members, active_tta, class_weights,
                         args.t_low, args.iou_thr, args.lam, args.topk, args.small_boost))

        if args.workers > 1:
            with ProcessPoolExecutor(args.workers) as ex:
                parts = list(ex.map(_score_chunk, jobs))
        else:
            parts = [_score_chunk(j) for j in jobs]
        sc = pd.concat(parts).sort_index()
        sc_dst = out_dir / f"{args.split}_scores_{args.out_tag}.parquet"
        sc_tmp = sc_dst.with_name(sc_dst.name + ".part")
        sc.to_parquet(sc_tmp)
        sc_tmp.replace(sc_dst)

        # Image lighting stats (cached)
        light_dst = out_dir / f"{args.split}_lighting_{args.out_tag}.parquet"
        light_df = None
        if light_dst.exists() and not args.limit:
            try:
                cand_df = pd.read_parquet(light_dst)
                if len(cand_df) == len(ids):
                    light_df = cand_df
                    run.log.info("reused existing lighting table: %s", light_dst)
            except Exception as exc:
                run.log.warning("corrupt lighting cache %s (%r) -> rebuilding", light_dst, exc)
                light_dst.unlink(missing_ok=True)
        if light_df is None:
            img_p = image_paths(ids)
            pairs = list(zip(ids, [str(p) for p in img_p]))
            if args.workers > 1:
                with ProcessPoolExecutor(args.workers) as ex:
                    res = list(ex.map(_lighting_worker, pairs, chunksize=128))
            else:
                res = [_lighting_worker(p) for p in pairs]
            light_df = pd.DataFrame([{"image_id": iid, **vals} for iid, vals in res]).set_index("image_id").sort_index()
            clip_p = out_dir / f"{args.split}_clip_lighting.parquet"
            if clip_p.exists():
                try:
                    clip_df = pd.read_parquet(clip_p)
                    if "image_id" in clip_df.columns:
                        clip_df = clip_df.set_index("image_id")
                    if len(clip_df) >= len(ids):
                        light_df = light_df.join(clip_df, how="left")
                        run.log.info("merged CLIP lighting scores from %s", clip_p)
                    else:
                        run.log.warning("ignoring incomplete CLIP lighting cache (%d < %d)", len(clip_df), len(ids))
                except Exception as exc:
                    run.log.warning("ignoring unreadable CLIP lighting cache %s (%r)", clip_p, exc)
            light_tmp = light_dst.with_name(light_dst.name + ".part")
            light_df.to_parquet(light_tmp)
            light_tmp.replace(light_dst)

        corr = sc[["s_cb_cmt", "s_cmt", "s_tta", "s_rare", "n_clusters"]].corr(method="spearman").round(3)
        run.log.info("score summary:\n%s", sc[["s_cb_cmt", "s_cmt", "s_tta", "s_rare", "total_pred_dets"]].describe().round(4).to_string())
        run.log.info("spearman:\n%s", corr.to_string())
        run.log_metrics({"n_images": int(len(sc)), "scores_file": str(sc_dst), "lighting_file": str(light_dst),
                         "class_weights": cw_map})
        run.main_metric = f"{len(sc)} images scored (members={len(active_members)}, tta={len(active_tta)})"


if __name__ == "__main__":
    main()
