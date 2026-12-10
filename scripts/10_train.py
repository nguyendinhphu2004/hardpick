"""Train one detector (committee member or reference R). Logs to runs/<ts>_train_<model>_<tag>/.

    .venvs/rfdetr/Scripts/python.exe      scripts/10_train.py --model configs/models/rfdetr_m.yaml --train L0 --val V
    .venvs/torchvision/Scripts/python.exe scripts/10_train.py --model configs/models/frcnn_r50v2.yaml --train L0 --val V
    # reference detector:  --model configs/models/ref_rfdetr_l.yaml --train R_train --val V
    # smoke test:          --limit-train 64 --limit-val 32 --set train.epochs=1 --tag smoke
    # v2 downstream:       --model configs/models/ds_rfdetr_m.yaml --train U --train-list data/splits/selections/rnd-s0_10000.txt

The checkpoint goes to outputs/models/<model>/<run_id>/ ; the run dir records config, env, timing,
and (after training) a COCO evaluation on the val split (with --eval).
"""
from __future__ import annotations

import argparse
import logging
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hardsel.models import get_adapter  # noqa: E402
from hardsel.models.common import (SESSION_PAUSE_EXIT_CODE, SessionEpochLimitReached,  # noqa: E402
                                   build_roboflow_layout, load_model_cfg, model_dir, read_selection,
                                   split_image_ids)
from hardsel.utils import RunContext, get_paths, set_seed  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--train", default="L0")
    ap.add_argument("--val", default="V")
    ap.add_argument("--limit-train", type=int)
    ap.add_argument("--limit-val", type=int)
    ap.add_argument("--train-list", help="v2: locked selection list (data/splits/selections/<name>.txt), "
                                         "SHA-256 checked against manifest.json; images come from --train")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides a.b=v")
    ap.add_argument("--resume")
    ap.add_argument("--out-dir", help="reuse an existing model output directory when resuming across sessions")
    ap.add_argument(
        "--max-session-epochs",
        type=int,
        default=0,
        help="pause cleanly after N epochs in this session while keeping full train.epochs LR schedule (0 = disabled); exits with code 42",
    )
    ap.add_argument("--eval", action="store_true", help="COCO-evaluate the checkpoint on --val after training")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    cfg = load_model_cfg(args.model, args.set)
    seed = int(cfg["train"].get("seed", 0))
    if os.environ.get("LOCAL_RANK", "0") != "0" and os.environ.get("HARDSEL_DDP_OUT"):
        # DDP worker re-launched by Lightning (strategy "ddp" re-runs this script with LOCAL_RANK>0).
        # It joins the parent's training in the parent's folders: no new run dir, no dataset rebuild,
        # no eval. Its console output goes to the parent's run.log through the launcher.
        out = Path(os.environ["HARDSEL_DDP_OUT"])
        log = logging.getLogger(f"hardsel.ddp_rank{os.environ['LOCAL_RANK']}")
        set_seed(seed)
        try:
            kwargs = {"resume": args.resume}
            if cfg["framework"] == "rfdetr":
                kwargs["max_session_epochs"] = args.max_session_epochs
            get_adapter(cfg["framework"]).train(cfg, out / "dataset", out, log, **kwargs)
        except (FileNotFoundError, SessionEpochLimitReached):
            pass  # checkpoints and pause status are managed by rank 0
        return
    train_ids, list_name = read_selection(args.train_list) if args.train_list else (None, "")
    tag = "-".join(t for t in (cfg["name"], list_name, args.tag) if t)
    try:
        with RunContext("train", config={"model": cfg, "args": vars(args)}, tag=tag, seed=seed) as run:
            set_seed(seed)
            ad = get_adapter(cfg["framework"])
            out = Path(args.out_dir) if args.out_dir else model_dir(cfg["name"], run.run_id)
            out.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            try:
                if cfg["framework"] == "rfdetr":
                    data_dir = out / "dataset"
                    build_roboflow_layout(data_dir, args.train, args.val, args.limit_train, args.limit_val, seed,
                                          train_ids=train_ids)
                    os.environ["HARDSEL_DDP_OUT"] = str(out)  # inherited by DDP workers (see top of main)
                    ckpt = ad.train(cfg, data_dir, out, run.log, resume=args.resume,
                                    max_session_epochs=args.max_session_epochs)
                else:
                    ids = train_ids or (split_image_ids(args.train, args.limit_train, seed) if args.limit_train else None)
                    ckpt = ad.train(cfg, None, out, run.log, resume=args.resume, train_split=args.train, train_ids=ids)
            except SessionEpochLimitReached as exc:
                run.log_metrics({
                    "completed_epochs": exc.completed_epochs,
                    "total_epochs": exc.total_epochs,
                    "out_dir": str(exc.out_dir),
                }, step="session_pause")
                run.main_metric = f"paused {exc.completed_epochs}/{exc.total_epochs}ep (resume ready)"
                raise
            train_s = time.time() - t0
            metrics = {"train_s": round(train_s, 1), "checkpoint": str(ckpt),
                       "n_train": len(train_ids) if train_ids else len(split_image_ids(args.train, args.limit_train, seed)),
                       "train_list": list_name or None}
            try:
                import torch
                if torch.cuda.is_available():
                    metrics["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
                    metrics["gpu"] = torch.cuda.get_device_name(0)
            except ImportError:
                pass
            run.log_metrics(metrics, step="train")
            (run.dir / "checkpoint_path.txt").write_text(str(ckpt), encoding="utf-8")

            if args.eval:
                # Free the trainer's cached GPU memory first: on the 4 GB laptop GPU the in-run eval of M2 ran
                # at 1.3 img/s (vs 7.35 img/s standalone, run 20261206-120101_predict_frcnn_r50v2-V-orig-m2speedcheck)
                # because the training allocations were still held while the predictor loaded.
                import gc
                gc.collect()
                try:
                    import torch
                    torch.cuda.empty_cache()
                except ImportError:
                    pass
                from hardsel.models.common import image_paths
                from hardsel.models.torch_utils import coco_eval, predict_to_cache
                pred = ad.Predictor(cfg, ckpt)
                ids = split_image_ids(args.val, args.limit_val, seed)
                cache, stats = predict_to_cache(pred.predict_batch, ids, image_paths(ids),
                                                {"member": cfg["name"], "split": args.val, "checkpoint": str(ckpt)},
                                                batch_size=int(cfg["predict"].get("batch_size", 4)), log=run.log)
                ev = coco_eval(cache, get_paths()["data_processed"] / "coco" / f"{args.val}.json")
                run.log_metrics({**stats, **ev}, step=f"eval_{args.val}")
                run.main_metric = f"mAP={ev['mAP']:.4f} AP50={ev['AP50']:.4f} train={train_s/60:.1f}min"
            else:
                run.main_metric = f"train={train_s/60:.1f}min"
            # Small text artifacts of the trainer (metrics csv/json, configs) are copied into the run dir.
            for f in out.glob("*"):
                if f.is_file() and f.suffix in {".json", ".csv", ".yaml", ".txt", ".log"} and f.stat().st_size < 5e6:
                    shutil.copy2(f, run.dir / f"trainer_{f.name}")
    except SessionEpochLimitReached as exc:
        print(f"[PAUSED] {exc}", flush=True)
        sys.exit(SESSION_PAUSE_EXIT_CODE)


if __name__ == "__main__":
    main()
