"""Run a trained detector over a split and write the unified prediction cache. Logs to runs/.

    .venvs/rfdetr/Scripts/python.exe research/scripts/11_predict.py --model configs/models/rfdetr_m.yaml \
        --checkpoint research/outputs/models/rfdetr_m/<run>/checkpoint_best_ema.pth --split pool [--view hflip] [--limit 500]

Output: research/outputs/cache/<model>/<split>_<view>[_<tag>].parquet (+ .images.txt). With --eval the
split's COCO mAP is logged too (meaningful for V / T / L0, the pool labels are only for evaluation).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from hardsel.models import get_adapter  # noqa: E402
from hardsel.models.common import (cache_path, image_paths, load_model_cfg, resolve_checkpoint,  # noqa: E402
                                   split_image_ids)  # noqa: E402
from hardsel.utils import RunContext, get_paths  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--checkpoint", required=True, help="path, or 'latest' (newest run of this model)")
    ap.add_argument("--checkpoint-tag", help="with 'latest': only run dirs whose name contains this")
    ap.add_argument("--split", required=True)
    ap.add_argument("--view", default="orig", choices=["orig", "hflip"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out")
    args = ap.parse_args()

    cfg = load_model_cfg(args.model, args.set)
    tag = "-".join(t for t in (cfg["name"], args.split, args.view, args.tag) if t)
    with RunContext("predict", config={"model": cfg, "args": vars(args)}, tag=tag) as run:
        ad = get_adapter(cfg["framework"])
        ckpt = resolve_checkpoint(cfg["name"], args.checkpoint, args.checkpoint_tag)
        run.log.info("checkpoint: %s", ckpt)
        pred = ad.Predictor(cfg, ckpt)
        ids = split_image_ids(args.split, args.limit)
        bs = args.batch_size or int(cfg["predict"].get("batch_size", 4))
        meta = {"member": cfg["name"], "member_id": cfg.get("member_id"), "framework": cfg["framework"],
                "score_type": pred.score_type, "t_low": pred.t_low, "top_n": pred.top_n,
                "split": args.split, "checkpoint": str(ckpt), "run_id": run.run_id}
        cache, stats = predict_to_cache_wrapper(pred, ids, meta, args, bs, run)
        out = Path(args.out) if args.out else cache_path(cfg["name"], args.split, args.view, args.tag)
        cache.write(out)
        run.log.info("cache written: %s (%d dets, %d images)", out, len(cache.df), len(ids))
        run.log_metrics({**stats, "cache": str(out)}, step="predict")
        run.main_metric = f"{stats['img_per_s']} img/s, {stats['dets_per_img']} dets/img"
        if args.eval:
            from hardsel.models.torch_utils import coco_eval
            ev = coco_eval(cache, get_paths()["data_processed"] / "coco" / f"{args.split}.json")
            if str(ckpt) == "coco":  # v2 committee: rider / most traffic signs cannot be predicted by COCO models
                import math
                from hardsel.models.common import MAPPED_CLASSES
                ap = [ev[f"AP_cls{k}"] for k in MAPPED_CLASSES if not math.isnan(ev.get(f"AP_cls{k}", math.nan))]
                ev["mAP_mapped8"] = sum(ap) / len(ap) if ap else 0.0
            run.log_metrics(ev, step="coco_eval")
            run.main_metric += f", mAP={ev['mAP']:.4f}"
            if "mAP_mapped8" in ev:
                run.main_metric += f", mAP_mapped8={ev['mAP_mapped8']:.4f}"


def predict_to_cache_wrapper(pred, ids, meta, args, bs, run):
    from hardsel.models.torch_utils import predict_to_cache

    return predict_to_cache(pred.predict_batch, ids, image_paths(ids), meta, view=args.view,
                            batch_size=bs, workers=args.workers, log=run.log)


if __name__ == "__main__":
    main()
