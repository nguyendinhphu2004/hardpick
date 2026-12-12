"""One committee member predicts the pool of a webapp project workspace. No labels are read. The webapp never runs a member on
its own: scripts/50_committee_workspace.py runs the three as one committee run and passes --out (its staging folder).

    .venvs/torchvision/Scripts/python.exe scripts/51_predict_workspace.py --member c1_frcnn --workspace workspaces/<id>

Reads  <ws>/images.parquet (path, letterbox transform) and <ws>/splits/U.txt.
Writes <ws>/cache/<member>/U_orig_ws.parquet (+ .images.txt), boxes in the 1280x720 letterbox frame the committee works in
(docs/WEBAPP_PLAN.md 4.3): the picture is turned upright by EXIF, scaled by the stored factor and padded with grey.
Environment: HARDPICK_BATCH_SCALE (default 1) multiplies the batch size; the job runner sets 0.5 for the out-of-memory retry.
The last line printed is `@@metrics {json}` (speed, peak VRAM) for the job record.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd  # noqa: E402
import torch  # noqa: E402

from hardsel.models import get_adapter  # noqa: E402
from hardsel.models.common import H, W, load_model_cfg  # noqa: E402
from hardsel.models.letterbox import LetterboxFiles  # noqa: E402
from hardsel.models.torch_utils import predict_to_cache  # noqa: E402
from hardsel.utils import RunContext  # noqa: E402
from hardsel import protocol as HP  # noqa: E402

MEMBERS = {"c1_frcnn": "configs/models/c1_frcnn.yaml", "c2_yolox": "configs/models/c2_yolox.yaml", "c3_dfine": "configs/models/c3_dfine.yaml"}
def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--member", required=True, choices=sorted(MEMBERS))
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--out", help="folder to write the cache into (default <ws>/cache/<member>); the committee run stages here")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--job", default="")  # carried so the job runner can recognise its own process
    args = ap.parse_args(argv)
    ws = Path(args.workspace)
    cfg = load_model_cfg(MEMBERS[args.member])
    with RunContext("predict", config={"model": cfg, "args": vars(args)}, tag=f"{args.member}-U-orig-ws") as run:
        table = pd.read_parquet(ws / "images.parquet").set_index("image_id")
        ids = (ws / "splits" / "U.txt").read_text(encoding="utf-8").split()
        if args.limit:
            ids = ids[: args.limit]
        pred = get_adapter(cfg["framework"]).Predictor(cfg, Path("coco"))
        scale = float(os.environ.get("HARDPICK_BATCH_SCALE", "1"))
        bs = max(1, int((args.batch_size or int(cfg["predict"].get("batch_size", 4))) * scale))
        run.log.info("member %s on %d images, batch size %d (scale %.2f)", args.member, len(ids), bs, scale)
        meta = {"member": args.member, "member_id": cfg.get("member_id"), "framework": cfg["framework"], "score_type": pred.score_type,
                "t_low": pred.t_low, "top_n": pred.top_n, "split": "U", "checkpoint": "coco", "run_id": run.run_id, "frame": [W, H]}
        cache, stats = predict_to_cache(pred.predict_batch, ids, [], meta, view="orig", batch_size=bs, workers=args.workers, log=run.log,
                                        log_every=max(bs, len(ids) // 40), dataset=LetterboxFiles(ids, table))
        out_dir = Path(args.out) if args.out else ws / "cache" / args.member
        tmp = out_dir / "_part" / "U_orig_ws.parquet"
        cache.write(tmp)  # written aside, moved into place only when complete
        for suffix in ("", ".images.txt"):
            os.replace(str(tmp) + suffix, str(out_dir / "U_orig_ws.parquet") + suffix)
        run.log.info("cache written: %d detections on %d images", len(cache.df), len(ids))
        run.log_metrics(stats, step="predict")
        run.main_metric = f"{stats['img_per_s']} img/s, {stats['dets_per_img']} dets/img"
    HP.metrics({**stats, "member": args.member, "batch_size": bs})


if __name__ == "__main__":
    main()
