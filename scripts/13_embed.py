"""Q2: DINOv2 ViT-S/14 image embeddings for the diversity selectors (CMT-DIV, DIV; preregistration section 2).

Official model: torch.hub facebookresearch/dinov2 (GitHub, Meta; weights from dl.fbaipublicfiles.com).
Image -> RGB, resize to 224x392 (16:9 kept, multiples of the 14 px patch), ImageNet mean/std, CLS token,
L2-normalised. No labels are read.

    .venvs/torchvision/bin/python scripts/13_embed.py --split U [--limit 500] [--batch-size 64]

Output: outputs/embeddings/<split>_dinov2_vits14.npy (float16, n x 384) + .ids.txt (row order).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hardsel.models.common import image_paths, split_image_ids  # noqa: E402
from hardsel.models.torch_utils import ImageFiles  # noqa: E402
from hardsel.utils import RunContext, get_paths  # noqa: E402

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
SIZE = (224, 392)  # H, W


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="U")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--model", default="dinov2_vits14")
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    with RunContext("embed", config=vars(args), tag=f"{args.model}-{args.split}") as run:
        ids = split_image_ids(args.split, args.limit)
        dst = get_paths()["artifacts"] / "embeddings" / f"{args.split}_{args.model}.npy"
        ids_dst = Path(str(dst) + ".ids.txt")
        if args.skip_existing and dst.exists() and ids_dst.exists():
            existing_ids = [i for i in ids_dst.read_text(encoding="utf-8").split("\n") if i]
            if existing_ids == ids:
                run.log.info("skip existing embeddings: %s (%d images)", dst, len(ids))
                run.main_metric = f"skipped ({len(ids)} existing)"
                return

        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = torch.hub.load("facebookresearch/dinov2", args.model).to(dev).eval()
        dl = torch.utils.data.DataLoader(
            ImageFiles(ids, image_paths(ids)),
            batch_size=args.batch_size,
            num_workers=args.workers,
            collate_fn=lambda b: list(zip(*b)),
            pin_memory=torch.cuda.is_available(),
            persistent_workers=args.workers > 0,
        )
        mean, std = MEAN.to(dev), STD.to(dev)
        out, done, t0 = [], 0, time.time()
        with torch.no_grad():
            for _, imgs in dl:
                x = torch.stack(imgs).to(dev, non_blocking=True).float().div_(255)
                x = F.interpolate(x, size=SIZE, mode="bilinear", align_corners=False, antialias=True)
                with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                    e = model((x - mean) / std)
                out.append(F.normalize(e.float(), dim=1).cpu().numpy().astype(np.float16))
                done += len(imgs)
                if done % (args.batch_size * 50) < args.batch_size:
                    el = time.time() - t0
                    run.log.info("embedded %d/%d (%.0f img/s)", done, len(ids), done / el)
        emb = np.concatenate(out)
        dst.parent.mkdir(parents=True, exist_ok=True)
        np.save(dst, emb)
        ids_dst.write_text("\n".join(ids), encoding="utf-8")
        wall = time.time() - t0
        run.log_metrics({"n": int(len(emb)), "dim": int(emb.shape[1]), "img_per_s": round(len(ids) / wall, 1),
                         "file": str(dst)})
        run.main_metric = f"{len(emb)} x {emb.shape[1]}, {len(ids) / wall:.0f} img/s"


if __name__ == "__main__":
    main()
