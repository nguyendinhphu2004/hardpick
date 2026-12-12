"""Q5d (OBJ-CMT): DINOv2 ViT-S/14 embeddings of committee objects (preregistration amendment 2026-12-09). No labels.

Objects = rows of research/outputs/scores/<split>_objects_q3.parquet with p_max >= 0.5 and short side >= 8 px. Each crop is
enlarged by 10% per side (clipped to the image), resized to 112x112 (antialiased), ImageNet mean/std; embedding = mean
of the patch tokens (x_norm_patchtokens), L2-normalised.

    .venvs/torchvision/bin/python research/scripts/14_embed_objects.py [--limit 200] [--batch-images 32]

Output: research/outputs/embeddings/<split>_objects_dinov2_vits14.npy (float16, n x 384) + .keys.parquet (image_id, k).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.io import ImageReadMode, decode_image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from hardsel.models.common import image_paths, split_image_ids  # noqa: E402
from hardsel.utils import RunContext, get_paths  # noqa: E402

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
CROP = 112
P_MIN, SIDE_MIN, PAD = 0.5, 8.0, 0.10


class Crops(Dataset):
    def __init__(self, ids, files, boxes):
        self.ids, self.files, self.boxes = ids, files, boxes

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        img = decode_image(str(self.files[i]), mode=ImageReadMode.RGB)
        H, W = img.shape[1:]
        out = []
        for x1, y1, x2, y2 in self.boxes[i]:
            pw, ph = PAD * (x2 - x1), PAD * (y2 - y1)
            a, b = int(max(0, np.floor(x1 - pw))), int(max(0, np.floor(y1 - ph)))
            c, d = int(min(W, np.ceil(x2 + pw))), int(min(H, np.ceil(y2 + ph)))
            crop = img[:, b:max(d, b + 1), a:max(c, a + 1)].unsqueeze(0).float()
            out.append(F.interpolate(crop, size=(CROP, CROP), mode="bilinear", align_corners=False, antialias=True))
        return torch.cat(out).to(torch.uint8) if out else torch.zeros((0, 3, CROP, CROP), dtype=torch.uint8)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="U")
    ap.add_argument("--objects", default="q3")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--batch-images", type=int, default=32)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--model", default="dinov2_vits14")
    args = ap.parse_args()

    with RunContext("embed_objects", config=vars(args), tag=f"{args.model}-{args.split}") as run:
        paths = get_paths()
        ids = split_image_ids(args.split, args.limit)
        obj = pd.read_parquet(paths["artifacts"] / "scores" / f"{args.split}_objects_{args.objects}.parquet",
                              columns=["image_id", "k", "x1", "y1", "x2", "y2", "p_max"])
        keep = (obj["p_max"] >= P_MIN) & (np.minimum(obj["x2"] - obj["x1"], obj["y2"] - obj["y1"]) >= SIDE_MIN)
        obj = obj[keep & obj["image_id"].isin(set(ids))]
        order = {i: r for r, i in enumerate(ids)}
        obj = obj.assign(_r=obj["image_id"].map(order)).sort_values(["_r", "k"], kind="stable")
        g = obj.groupby("image_id", sort=False)
        img_ids = list(g.groups.keys())
        boxes = [grp[["x1", "y1", "x2", "y2"]].to_numpy(np.float64) for _, grp in g]
        run.log.info("%d objects (p_max >= %.1f, side >= %.0f px) in %d images", len(obj), P_MIN, SIDE_MIN, len(img_ids))
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = torch.hub.load("facebookresearch/dinov2", args.model).to(dev).eval()
        mean, std = MEAN.to(dev), STD.to(dev)
        dl = DataLoader(Crops(img_ids, image_paths(img_ids), boxes), batch_size=args.batch_images,
                        num_workers=args.workers, collate_fn=lambda b: torch.cat(b))
        out, done, t0 = [], 0, time.time()
        with torch.no_grad():
            for x in dl:
                for part in x.split(1024):
                    xp = part.to(dev, non_blocking=True).float().div_(255)
                    with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                        f = model.forward_features((xp - mean) / std)["x_norm_patchtokens"].float().mean(1)
                    out.append(F.normalize(f, dim=1).cpu().numpy().astype(np.float16))
                done += len(x)
                if len(out) % 200 == 0:
                    run.log.info("embedded %d/%d crops (%.0f/s)", done, len(obj), done / (time.time() - t0))
        emb = np.concatenate(out)
        if len(emb) != len(obj):
            raise RuntimeError(f"{len(emb)} embeddings for {len(obj)} objects")
        dst = paths["artifacts"] / "embeddings" / f"{args.split}_objects_{args.model}.npy"
        np.save(dst, emb)
        obj[["image_id", "k"]].to_parquet(str(dst) + ".keys.parquet", index=False)
        wall = time.time() - t0
        run.log_metrics({"n": int(len(emb)), "images": len(img_ids), "crops_per_s": round(len(emb) / wall, 1),
                         "file": str(dst)})
        run.main_metric = f"{len(emb)} crops x {emb.shape[1]} from {len(img_ids)} images, {len(emb) / wall:.0f}/s"


if __name__ == "__main__":
    main()
