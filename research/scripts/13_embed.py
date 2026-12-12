"""Q2: DINOv2 ViT-S/14 image embeddings for the diversity selectors (CMT-DIV, DIV; preregistration section 2).

Official model: torch.hub facebookresearch/dinov2 (GitHub, Meta; weights from dl.fbaipublicfiles.com).
Image -> RGB, resize to 224x392 (16:9 kept, multiples of the 14 px patch), ImageNet mean/std, CLS token,
L2-normalised. No labels are read.

    .venvs/torchvision/bin/python research/scripts/13_embed.py --split U [--limit 500] [--batch-size 64]

Output: research/outputs/embeddings/<split>_dinov2_vits14.npy (float16, n x 384) + .ids.txt (row order).

Q5d (DIV-CMT-S): --model siglip2_base -> google/siglip2-base-patch16-224 (Hugging Face, official Google account,
Apache-2.0): resize to the processor size (224x224), processor mean/std, pooled image embedding, L2-normalised.
Output name: <split>_siglip2_base.npy.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from hardsel.models.common import image_paths, split_image_ids  # noqa: E402
from hardsel.models.torch_utils import ImageFiles  # noqa: E402
from hardsel.utils import RunContext, get_paths  # noqa: E402

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
SIZE = (224, 392)  # H, W
HF_MODELS = {"siglip2_base": "google/siglip2-base-patch16-224"}


def load_model(name: str, dev):
    """Returns (forward(x01) -> embeddings, size, mean, std) for x01 = float images in [0, 1]."""
    if name not in HF_MODELS:
        model = torch.hub.load("facebookresearch/dinov2", name).to(dev).eval()
        return model, SIZE, MEAN.to(dev), STD.to(dev)
    from transformers import AutoImageProcessor, AutoModel

    proc = AutoImageProcessor.from_pretrained(HF_MODELS[name])
    model = AutoModel.from_pretrained(HF_MODELS[name]).to(dev).eval()
    size = (int(proc.size["height"]), int(proc.size["width"]))
    mean = torch.tensor(proc.image_mean).view(1, 3, 1, 1).to(dev)
    std = torch.tensor(proc.image_std).view(1, 3, 1, 1).to(dev)

    def fwd(x):
        out = model.get_image_features(pixel_values=x)
        return out if torch.is_tensor(out) else out.pooler_output

    return fwd, size, mean, std


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="U")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--model", default="dinov2_vits14")
    args = ap.parse_args()

    with RunContext("embed", config=vars(args), tag=f"{args.model}-{args.split}") as run:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, size, mean, std = load_model(args.model, dev)
        ids = split_image_ids(args.split, args.limit)
        dl = torch.utils.data.DataLoader(ImageFiles(ids, image_paths(ids)), batch_size=args.batch_size,
                                         num_workers=args.workers, collate_fn=lambda b: list(zip(*b)))
        out, done, t0 = [], 0, time.time()
        with torch.no_grad():
            for _, imgs in dl:
                x = torch.stack(imgs).to(dev, non_blocking=True).float().div_(255)
                x = F.interpolate(x, size=size, mode="bilinear", align_corners=False, antialias=True)
                with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                    e = model((x - mean) / std)
                out.append(F.normalize(e.float(), dim=1).cpu().numpy().astype(np.float16))
                done += len(imgs)
                if done % (args.batch_size * 50) < args.batch_size:
                    el = time.time() - t0
                    run.log.info("embedded %d/%d (%.0f img/s)", done, len(ids), done / el)
        emb = np.concatenate(out)
        dst = get_paths()["artifacts"] / "embeddings" / f"{args.split}_{args.model}.npy"
        dst.parent.mkdir(parents=True, exist_ok=True)
        np.save(dst, emb)
        Path(str(dst) + ".ids.txt").write_text("\n".join(ids), encoding="utf-8")
        wall = time.time() - t0
        run.log_metrics({"n": int(len(emb)), "dim": int(emb.shape[1]), "img_per_s": round(len(ids) / wall, 1),
                         "file": str(dst)})
        run.main_metric = f"{len(emb)} x {emb.shape[1]}, {len(ids) / wall:.0f} img/s"


if __name__ == "__main__":
    main()
