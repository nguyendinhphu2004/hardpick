"""Shared Google Colab helpers: GPU profiling, selective fast unzip, Drive/SSD path wiring, CLIP lighting."""
from __future__ import annotations

import os
import zipfile
from pathlib import Path
from typing import Iterable, Mapping

CHUNK = 8 * 2**20


def detect_gpu_profile(model_kind: str = "rfdetr_m") -> dict:
    """Detect Colab GPU (T4 / L4 / A100 / CPU) and keep effective batch size == 16."""
    gpu_name = "CPU"
    vram_gb = 0.0
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            gpu_name = props.name
            vram_gb = round(props.total_memory / (2**30), 1)
    except ImportError:
        pass

    cpu_count = os.cpu_count() or 2
    workers = min(8, max(2, cpu_count))

    if model_kind == "rfdetr_l":
        if vram_gb >= 38.0:
            bs, accum, pred_bs = 8, 2, 16
        elif vram_gb >= 21.0:
            bs, accum, pred_bs = 4, 4, 8
        else:
            bs, accum, pred_bs = 2, 8, 8
    else:  # rfdetr_m default
        if vram_gb >= 38.0:
            bs, accum, pred_bs = 16, 1, 32
        elif vram_gb >= 21.0:
            bs, accum, pred_bs = 8, 2, 16
        else:
            bs, accum, pred_bs = 4, 4, 16

    return {
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "batch_size": bs,
        "grad_accum": accum,
        "effective_batch": bs * accum,
        "num_workers": workers,
        "predict_batch_size": pred_bs,
    }


def configure_colab_paths(
    repo_root: str | Path,
    drive_root: str | Path = "/content/drive/MyDrive/ai20k_hardsel",
    local_data_root: str | Path = "/content/data/bdd100k",
) -> dict[str, Path]:
    """Configure HARDSEL_ENV=colab so images sit on local SSD while artifacts/checkpoints persist on Drive."""
    repo = Path(repo_root).resolve()
    drive = Path(drive_root)
    local_data = Path(local_data_root)

    mapping = {
        "HARDSEL_ENV": "colab",
        "HARDSEL_ROOT": str(repo),
        "HARDSEL_PATH_DATA_RAW": str(local_data),
        "HARDSEL_PATH_IMAGES": str(local_data / "images" / "100k"),
        "HARDSEL_PATH_LABELS": str(local_data / "labels" / "100k"),
        "HARDSEL_PATH_DATA_PROCESSED": str(drive / "processed"),
        "HARDSEL_PATH_SPLITS": str(repo / "data" / "splits"),
        "HARDSEL_PATH_ARTIFACTS": str(drive / "outputs"),
        "HARDSEL_PATH_RUNS": str(drive / "outputs" / "runs"),
        "HARDSEL_PATH_ANALYSIS": str(drive / "analysis"),
    }
    for k, v in mapping.items():
        os.environ[k] = v
        if k.startswith("HARDSEL_PATH_") and not k.endswith("_SPLITS"):
            Path(v).mkdir(parents=True, exist_ok=True)
    return {k: Path(v) for k, v in mapping.items() if k != "HARDSEL_ENV"}


def fast_extract_subset(
    zip_path: str | Path,
    dest_images_root: str | Path,
    image_ids_by_split: Mapping[str, Iterable[str]],
    prefix: str = "100k/",
) -> int:
    """Extract only the specified ``{official_split: [image_id, ...]}`` JPEGs from ``bdd100k_images_100k.zip``."""
    zip_path = Path(zip_path)
    dest_root = Path(dest_images_root)
    wanted: set[str] = set()
    for split, ids in image_ids_by_split.items():
        for iid in ids:
            wanted.add(f"{split}/{iid}.jpg")

    extracted = 0
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            if f"/{prefix}" in info.filename:
                rel = info.filename.split(f"/{prefix}", 1)[1]
            elif info.filename.startswith(prefix):
                rel = info.filename[len(prefix):]
            else:
                continue
            if rel not in wanted:
                continue
            target = dest_root / rel
            if target.exists() and target.stat().st_size == info.file_size:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, open(target, "wb") as out:
                while buf := src.read(CHUNK):
                    out.write(buf)
            extracted += 1
    return extracted


def find_latest_resume_ckpt(models_dir: str | Path, run_substring: str) -> Path | None:
    """Find newest resumable ``checkpoint.pth`` on Google Drive for a given model/list tag."""
    root = Path(models_dir)
    if not root.exists():
        return None
    dirs = sorted((d for d in root.iterdir() if d.is_dir() and run_substring in d.name), reverse=True)
    for d in dirs:
        for name in ("checkpoint.pth", "last.pth"):
            p = d / name
            if p.exists():
                return p
    return None


def compute_clip_lighting(
    ids: list[str],
    img_paths: list[Path],
    out_parquet: str | Path,
    batch_size: int = 128,
    workers: int = 4,
) -> Path:
    """Zero-shot CLIP lighting & weather stratum probabilities (label-free)."""
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn.functional as F
    import open_clip
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset

    out_p = Path(out_parquet)
    if out_p.exists():
        existing = pd.read_parquet(out_p)
        if len(existing) == len(ids):
            return out_p

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
    model = model.to(dev).eval()
    tokenizer = open_clip.get_tokenizer("ViT-B-32")

    light_prompts = [
        "a dashcam photo taken at night in the dark",
        "a dashcam photo taken at dawn or dusk",
        "a dashcam photo taken during daytime in daylight",
    ]
    weather_prompts = [
        "a dashcam photo in heavy rain, snow, or fog",
        "a dashcam photo in clear dry weather",
    ]
    with torch.no_grad():
        t_light = F.normalize(model.encode_text(tokenizer(light_prompts).to(dev)).float(), dim=-1)
        t_weather = F.normalize(model.encode_text(tokenizer(weather_prompts).to(dev)).float(), dim=-1)

    class _ClipDS(Dataset):
        def __len__(self):
            return len(img_paths)

        def __getitem__(self, idx):
            with Image.open(img_paths[idx]) as im:
                return preprocess(im.convert("RGB"))

    dl = DataLoader(_ClipDS(), batch_size=batch_size, num_workers=workers, pin_memory=dev.type == "cuda")
    p_night, p_dusk, p_adv = [], [], []
    with torch.no_grad():
        for xb in dl:
            xb = xb.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                feat = model.encode_image(xb)
            feat = F.normalize(feat.float(), dim=-1)
            l_prob = (100.0 * feat @ t_light.T).softmax(dim=-1).cpu().numpy()
            w_prob = (100.0 * feat @ t_weather.T).softmax(dim=-1).cpu().numpy()
            p_night.append(l_prob[:, 0])
            p_dusk.append(l_prob[:, 1])
            p_adv.append(w_prob[:, 0])

    df = pd.DataFrame({
        "image_id": ids,
        "clip_p_night": np.concatenate(p_night).astype(np.float32),
        "clip_p_dusk": np.concatenate(p_dusk).astype(np.float32),
        "clip_p_adverse": np.concatenate(p_adv).astype(np.float32),
    }).set_index("image_id")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_p)
    return out_p


__all__ = [
    "detect_gpu_profile",
    "configure_colab_paths",
    "fast_extract_subset",
    "find_latest_resume_ckpt",
    "compute_clip_lighting",
]
