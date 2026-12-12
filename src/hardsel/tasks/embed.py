"""DINOv2 embeddings of a webapp project workspace (stage "embed"). No labels are read.

    .venvs/torchvision/Scripts/python.exe scripts/54_embed_workspace.py --workspace workspaces/<id>

1. image embeddings of the pool U (research/scripts/13_embed.py recipe: 224x392, ImageNet mean/std, CLS token, L2-normalised);
2. embeddings of the committee objects (research/scripts/14_embed_objects.py recipe: p_max >= 0.5, short side >= 8 px, +10% margin,
   112x112 crop, mean of the patch tokens), cut from the same 1280x720 frame the committee saw.
Writes <ws>/embeddings/U_dinov2_vits14.npy (+ .ids.txt) and U_objects_dinov2_vits14.npy (+ .keys.parquet).
Needs the score stage (object table). Last line: `@@metrics {json}`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from hardsel.utils.paths import project_root  # noqa: E402
ROOT = project_root()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

from hardsel.models.letterbox import LetterboxFiles  # noqa: E402
from hardsel import device as DV  # noqa: E402
from hardsel.utils import RunContext  # noqa: E402
from hardsel import protocol as HP  # noqa: E402

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
SIZE, CROP, P_MIN, SIDE_MIN, PAD = (224, 392), 112, 0.5, 8.0, 0.10
MODEL = "dinov2_vits14"


class ObjectCrops(Dataset):
    """For each image: its confident committee objects as 112x112 uint8 crops of the letterboxed frame."""

    def __init__(self, base: LetterboxFiles, boxes: list[np.ndarray]):
        self.base, self.boxes = base, boxes

    def __len__(self):
        return len(self.boxes)

    def __getitem__(self, i):
        _, img = self.base[i]
        _, H, W = img.shape
        out = []
        for x1, y1, x2, y2 in self.boxes[i]:
            pw, ph = PAD * (x2 - x1), PAD * (y2 - y1)
            a, b = int(max(0, np.floor(x1 - pw))), int(max(0, np.floor(y1 - ph)))
            c, d = int(min(W, np.ceil(x2 + pw))), int(min(H, np.ceil(y2 + ph)))
            crop = img[:, b:max(d, b + 1), a:max(c, a + 1)].unsqueeze(0).float()
            out.append(F.interpolate(crop, size=(CROP, CROP), mode="bilinear", align_corners=False, antialias=True))
        return torch.cat(out).to(torch.uint8) if out else torch.zeros((0, 3, CROP, CROP), dtype=torch.uint8)


def collate_pairs(b):
    return list(zip(*b))


def collate_crops(b):
    return torch.cat(b)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--job", default="")
    args = ap.parse_args(argv)
    ws = Path(args.workspace)
    with RunContext("embed", config=vars(args), tag=f"{MODEL}-U-ws") as run:
        scale = float(os.environ.get("HARDPICK_BATCH_SCALE", "1"))
        bs = max(1, int(args.batch_size * scale))
        dev = DV.pick()
        DV.reset_peak(dev)
        # vendored model code (third_party/dinov2, Apache-2.0) + catalogued weights: no network, no code fetched at run time
        from hardsel import model_store
        model = torch.hub.load(str(ROOT / "third_party" / "dinov2"), MODEL, source="local", pretrained=False)
        model.load_state_dict(torch.load(model_store.path("dinov2_vits14"), map_location="cpu", weights_only=True))
        model = model.to(dev).eval()
        mean, std = MEAN.to(dev), STD.to(dev)
        table = pd.read_parquet(ws / "images.parquet").set_index("image_id")
        ids = (ws / "splits" / "U.txt").read_text(encoding="utf-8").split()
        out_dir = ws / "embeddings"
        out_dir.mkdir(exist_ok=True)
        t0 = time.time()

        # ---- 1. images
        dl = DataLoader(LetterboxFiles(ids, table), batch_size=bs, num_workers=args.workers, collate_fn=collate_pairs)
        out, done = [], 0
        with torch.no_grad():
            for _, imgs in dl:
                x = torch.stack(imgs).to(dev, non_blocking=True).float().div_(255)
                x = F.interpolate(x, size=SIZE, mode="bilinear", align_corners=False, antialias=True)
                with DV.autocast(dev, True, torch.float16):
                    e = model((x - mean) / std)
                out.append(F.normalize(e.float(), dim=1).cpu().numpy().astype(np.float16))
                done += len(imgs)
                HP.progress(done, len(ids), f"embedding images")
        emb = np.concatenate(out)
        np.save(out_dir / "_U.npy", emb)

        # ---- 2. committee objects
        obj = pd.read_parquet(ws / "scores" / "U_objects_ws.parquet", columns=["image_id", "k", "x1", "y1", "x2", "y2", "p_max"])
        keep = (obj["p_max"] >= P_MIN) & (np.minimum(obj["x2"] - obj["x1"], obj["y2"] - obj["y1"]) >= SIDE_MIN)
        obj = obj[keep]
        order = {i: r for r, i in enumerate(ids)}
        obj = obj.assign(_r=obj["image_id"].map(order)).sort_values(["_r", "k"], kind="stable")
        g = obj.groupby("image_id", sort=False)
        img_ids = list(g.groups.keys())
        boxes = [grp[["x1", "y1", "x2", "y2"]].to_numpy(np.float64) for _, grp in g]
        run.log.info("%d objects (p_max >= %.1f, side >= %.0f px) in %d images", len(obj), P_MIN, SIDE_MIN, len(img_ids))
        oe = []
        if img_ids:
            dl = DataLoader(ObjectCrops(LetterboxFiles(img_ids, table), boxes), batch_size=max(1, bs // 2), num_workers=args.workers, collate_fn=collate_crops)
            n = 0
            with torch.no_grad():
                for x in dl:
                    for part in x.split(512):
                        xp = part.to(dev, non_blocking=True).float().div_(255)
                        with DV.autocast(dev, True, torch.float16):
                            f = model.forward_features((xp - mean) / std)["x_norm_patchtokens"].float().mean(1)
                        oe.append(F.normalize(f, dim=1).cpu().numpy().astype(np.float16))
                    n += len(x)
                    HP.progress(n, len(obj), f"embedding objects")
        oemb = np.concatenate(oe) if oe else np.zeros((0, emb.shape[1]), np.float16)
        if len(oemb) != len(obj):
            raise RuntimeError(f"{len(oemb)} embeddings for {len(obj)} objects")

        # written last and moved into place together, so a cancelled run leaves no half set
        np.save(out_dir / "_O.npy", oemb)
        obj[["image_id", "k"]].to_parquet(out_dir / "_O.keys.parquet", index=False)
        (out_dir / "_U.ids.txt").write_text("\n".join(ids), encoding="utf-8")
        os.replace(out_dir / "_O.keys.parquet", out_dir / "U_objects_dinov2_vits14.npy.keys.parquet")
        os.replace(out_dir / "_O.npy", out_dir / "U_objects_dinov2_vits14.npy")
        os.replace(out_dir / "_U.ids.txt", out_dir / "U_dinov2_vits14.npy.ids.txt")
        os.replace(out_dir / "_U.npy", out_dir / "U_dinov2_vits14.npy")
        wall = time.time() - t0
        stats = {"n_images": len(ids), "n_objects": int(len(oemb)), "wall_s": round(wall, 1), "img_per_s": round(len(ids) / wall, 2),
                 "peak_vram_gb": DV.peak_vram_gb(dev), "device": dev.type, "batch_size": bs}
        run.log_metrics(stats, step="embed")
        run.main_metric = f"{len(ids)} images + {len(oemb)} objects in {wall:.0f}s"
    HP.metrics(stats)


if __name__ == "__main__":
    main()
