"""Shared Google Colab helpers: GPU profiling, selective fast unzip, Drive/SSD path wiring, CLIP lighting."""
from __future__ import annotations

import collections
import json
import os
import re
import shutil
import subprocess
import zipfile
from pathlib import Path
from typing import Iterable, Mapping, Sequence

CHUNK = 8 * 2**20
_PERIODIC_CKPT_RE = re.compile(r"^checkpoint_?(\d+)\.(ckpt|pth)$")
_LIGHTNING_EPOCH_RE = re.compile(r"epoch=(\d+)")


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
    (Path(mapping["HARDSEL_PATH_ANALYSIS"]) / "figures").mkdir(parents=True, exist_ok=True)
    return {k: Path(v) for k, v in mapping.items() if k != "HARDSEL_ENV"}


def run_cmd(
    cmd: Sequence[str],
    env: Mapping[str, str] | None = None,
    cwd: str | Path | None = None,
    ok_codes: Iterable[int] = (0,),
) -> int:
    """Run a subprocess with live merged stdout/stderr streaming (for Colab notebook cells)."""
    child_env = dict(os.environ if env is None else env)
    child_env["PYTHONUNBUFFERED"] = "1"
    cmd_list = [str(c) for c in cmd]
    proc = subprocess.Popen(
        cmd_list,
        env=child_env,
        cwd=str(cwd) if cwd is not None else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    tail: collections.deque[str] = collections.deque(maxlen=80)
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
        tail.append(line)
    rc = proc.wait()
    if rc not in set(ok_codes):
        print(f"\n[ERROR] Command failed (exit {rc}): {' '.join(cmd_list)}", flush=True)
        raise subprocess.CalledProcessError(rc, cmd_list, output="".join(tail))
    return rc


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


def _is_valid_pth(path: Path) -> bool:
    """Return True when ``path`` is a non-empty, intact checkpoint file."""
    try:
        if not path.is_file() or path.stat().st_size <= 0:
            return False
        if path.suffix.lower() in {".pth", ".pt", ".ckpt"}:
            return zipfile.is_zipfile(path)
        return True
    except OSError:
        return False


def find_latest_resume_ckpt(models_dir: str | Path, run_substring: str) -> Path | None:
    """Find newest intact resumable checkpoint on Google Drive for a given model/list tag."""
    root = Path(models_dir)
    if not root.exists():
        return None
    dirs = sorted((d for d in root.iterdir() if d.is_dir() and run_substring in d.name), reverse=True)
    for d in dirs:
        pri: Path | None = None
        for name in ("last.ckpt", "checkpoint.pth", "last.pth"):
            p = d / name
            if _is_valid_pth(p):
                pri = p
                break

        numbered: list[tuple[int, int, Path]] = []
        other_ckpt: list[tuple[int, Path]] = []
        for item in d.iterdir():
            if not item.is_file():
                continue
            lname = item.name.lower()
            if "best" in lname:
                continue
            m = _PERIODIC_CKPT_RE.match(item.name) or (_LIGHTNING_EPOCH_RE.search(item.name) if lname.endswith(".ckpt") else None)
            if m and _is_valid_pth(item):
                numbered.append((int(m.group(1)), item.stat().st_mtime_ns, item))
            elif lname.endswith(".ckpt") and item.name not in {"last.ckpt"} and _is_valid_pth(item):
                other_ckpt.append((item.stat().st_mtime_ns, item))

        numbered.sort(key=lambda t: (t[0], t[1]), reverse=True)
        other_ckpt.sort(key=lambda t: t[0], reverse=True)
        num_best = numbered[0][2] if numbered else None

        if pri is not None and num_best is not None:
            if num_best.stat().st_mtime_ns > pri.stat().st_mtime_ns + 5_000_000_000:
                return num_best
            return pri
        if pri is not None:
            return pri
        if num_best is not None:
            return num_best
        if other_ckpt:
            return other_ckpt[0][1]
    return None


def _find_complete_train_run(
    runs_dir: Path,
    models_dir: Path,
    run_substring: str,
    min_epochs: int | None = None,
) -> tuple[Path | None, Path | None]:
    """Return ``(summary_json, best_ckpt)`` for the newest completed run matching ``run_substring``."""
    if not runs_dir.exists():
        return None, None

    suffix = f"_train_{run_substring}"
    matched_runs = sorted(
        (d for d in runs_dir.iterdir() if d.is_dir() and d.name.endswith(suffix)),
        reverse=True,
    )
    for rdir in matched_runs:
        summary_f = rdir / "summary.json"
        if not summary_f.is_file():
            continue
        try:
            summary = json.loads(summary_f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if summary.get("status") != "ok":
            continue

        if min_epochs is not None:
            cfg_f = rdir / "config.yaml"
            if cfg_f.is_file():
                try:
                    import yaml

                    cfg = yaml.safe_load(cfg_f.read_text(encoding="utf-8")) or {}
                    ep = cfg.get("model", {}).get("train", {}).get("epochs")
                    if ep is not None and int(ep) < int(min_epochs):
                        continue
                except Exception:
                    pass

        candidates: list[Path] = []
        ckpt_txt = rdir / "checkpoint_path.txt"
        if ckpt_txt.is_file():
            try:
                raw = ckpt_txt.read_text(encoding="utf-8").strip()
                if raw:
                    candidates.append(Path(raw))
                    candidates.append(models_dir / rdir.name / Path(raw).name)
            except OSError:
                pass

        metrics_f = rdir / "metrics.json"
        if metrics_f.is_file():
            try:
                metrics = json.loads(metrics_f.read_text(encoding="utf-8"))
                raw = str(metrics.get("train", {}).get("checkpoint") or "").strip()
                if raw:
                    candidates.append(Path(raw))
                    candidates.append(models_dir / rdir.name / Path(raw).name)
            except (OSError, ValueError):
                pass

        for name in (
            "checkpoint_best_ema.pth",
            "checkpoint_best_total.pth",
            "checkpoint_best_regular.pth",
            "checkpoint.pth",
            "last.ckpt",
        ):
            candidates.append(models_dir / rdir.name / name)

        for cand in candidates:
            if _is_valid_pth(cand):
                return summary_f, cand
    return None, None


def is_train_run_complete(
    runs_dir: str | Path,
    models_dir: str | Path,
    run_substring: str,
    min_epochs: int | None = None,
) -> tuple[bool, Path | None]:
    """Return ``(True, best_ckpt)`` only when a matching train run exited with status ``ok``."""
    summary_f, best_ckpt = _find_complete_train_run(
        Path(runs_dir), Path(models_dir), run_substring, min_epochs=min_epochs
    )
    return (summary_f is not None and best_ckpt is not None), best_ckpt


def is_eval_cache_fresh(
    runs_dir: str | Path,
    models_dir: str | Path,
    run_substring: str,
    cache_path: str | Path,
    expected_images: int | None = None,
    min_epochs: int | None = None,
) -> tuple[bool, str]:
    """Return ``(True, msg)`` only if training finished and ``cache_path`` is newer than train outputs."""
    summary_f, best_ckpt = _find_complete_train_run(
        Path(runs_dir), Path(models_dir), run_substring, min_epochs=min_epochs
    )
    if summary_f is None or best_ckpt is None:
        return False, "training incomplete"

    ok_p, msg_p = is_valid_parquet(cache_path, expected_images=expected_images)
    if not ok_p:
        return False, msg_p

    ref_mtime = max(best_ckpt.stat().st_mtime, summary_f.stat().st_mtime)
    if Path(cache_path).stat().st_mtime < ref_mtime:
        return False, "eval cache older than completed train run"
    return True, msg_p


def prune_old_periodic_ckpts(
    models_dir: str | Path,
    run_substring: str,
    keep_ckpt: str | Path | None,
) -> list[Path]:
    """Delete strictly older periodic epoch checkpoints on Drive while preserving active/best files."""
    if keep_ckpt is None:
        return []
    keep_p = Path(keep_ckpt).resolve()
    if not _is_valid_pth(keep_p):
        return []

    root = Path(models_dir)
    if not root.exists():
        return []

    protected = {"last.ckpt", "checkpoint.pth", "last.pth"}
    removed: list[Path] = []
    for d in sorted(root.iterdir()):
        if not d.is_dir() or run_substring not in d.name:
            continue
        for item in sorted(d.iterdir()):
            if not item.is_file():
                continue
            lname = item.name.lower()
            if item.name in protected or "best" in lname:
                continue
            if not _PERIODIC_CKPT_RE.match(item.name):
                continue
            try:
                if item.resolve() == keep_p:
                    continue
                item.unlink()
                removed.append(item)
            except OSError:
                continue
    return removed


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


def is_valid_parquet(path: str | Path, expected_images: int | None = None) -> tuple[bool, str]:
    """Validate that a parquet file is non-empty, readable (PAR1 metadata), and matches its .images.txt sidecar."""
    import pyarrow.parquet as pq

    p = Path(path)
    if not p.exists() or not p.is_file():
        return False, "missing"
    try:
        size = p.stat().st_size
    except OSError as exc:
        return False, f"stat failed ({exc})"
    if size == 0:
        return False, "empty (0 bytes)"
    try:
        pf = pq.ParquetFile(p)
        meta = pf.metadata
        if meta is None or meta.num_columns <= 0:
            return False, "invalid parquet metadata"
        num_rows = int(meta.num_rows)
    except Exception as exc:
        return False, f"corrupt parquet ({exc})"

    side = Path(str(p) + ".images.txt")
    if expected_images is not None and side.exists():
        try:
            n_ids = sum(1 for ln in side.read_text(encoding="utf-8").splitlines() if ln.strip())
        except OSError as exc:
            return False, f"unreadable sidecar ({exc})"
        if n_ids != expected_images:
            return False, f"sidecar mismatch ({n_ids} != {expected_images})"
        return True, f"ok ({num_rows:,} rows, {n_ids:,} imgs, {size / 2**20:.1f} MB)"
    return True, f"ok ({num_rows:,} rows, {size / 2**20:.1f} MB)"


def sync_selections_v3(repo_root: str | Path, drive_root: str | Path, direction: str = "restore") -> int:
    """Backup or restore ``data/splits/selections_v3`` between repo and Google Drive."""
    repo_sel = Path(repo_root) / "data" / "splits" / "selections_v3"
    drive_sel = Path(drive_root) / "selections_v3"
    if direction == "backup":
        src_dir, dst_dir = repo_sel, drive_sel
    elif direction == "restore":
        src_dir, dst_dir = drive_sel, repo_sel
    else:
        raise ValueError(f"unknown direction {direction!r}; expected 'backup' or 'restore'")

    if not src_dir.exists():
        return 0
    dst_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    for item in sorted(src_dir.iterdir()):
        if item.is_file():
            shutil.copy2(item, dst_dir / item.name)
            copied += 1
    return copied


def package_results_bundle(
    repo_root: str | Path,
    drive_root: str | Path,
    out_zip: str | Path | None = None,
    max_run_file_mb: float = 10.0,
) -> dict:
    """Bundle lightweight repo-ready outputs (selections_v3, runs logs, v3_eval) into a zip file."""
    repo = Path(repo_root)
    drive = Path(drive_root)
    zip_path = Path(out_zip) if out_zip is not None else (drive / "exports" / "yusei_results_bundle.zip")
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = zip_path.with_suffix(".zip.tmp")

    skip_suffixes = {".pt", ".pth", ".ckpt", ".parquet", ".npy", ".bin"}
    max_bytes = max_run_file_mb * 1024 * 1024
    seen_arc: set[str] = set()
    sections = {"selections_v3": 0, "runs": 0, "v3_eval": 0}

    def _add_dir(zf: zipfile.ZipFile, src_dir: Path, arc_prefix: str, section_key: str, filter_runs: bool = False) -> None:
        if not src_dir.exists():
            return
        for p in sorted(src_dir.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(src_dir)
            if filter_runs:
                if p.suffix.lower() in skip_suffixes:
                    continue
                if "outputs" in rel.parts:
                    continue
                if p.stat().st_size > max_bytes:
                    continue
            arcname = f"{arc_prefix}/{rel.as_posix()}"
            if arcname in seen_arc:
                continue
            zf.write(p, arcname=arcname)
            seen_arc.add(arcname)
            sections[section_key] += 1

    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        _add_dir(zf, drive / "selections_v3", "data/splits/selections_v3", "selections_v3")
        _add_dir(zf, repo / "data" / "splits" / "selections_v3", "data/splits/selections_v3", "selections_v3")
        _add_dir(zf, drive / "outputs" / "runs", "outputs/runs", "runs", filter_runs=True)
        _add_dir(zf, drive / "analysis" / "v3_eval", "docs/analysis/v3_eval", "v3_eval")
        _add_dir(zf, repo / "docs" / "analysis" / "v3_eval", "docs/analysis/v3_eval", "v3_eval")

    tmp_zip.replace(zip_path)
    return {
        "zip_path": zip_path,
        "n_files": sum(sections.values()),
        "size_mb": round(zip_path.stat().st_size / (2**20), 3),
        "sections": sections,
    }


__all__ = [
    "detect_gpu_profile",
    "configure_colab_paths",
    "run_cmd",
    "fast_extract_subset",
    "find_latest_resume_ckpt",
    "is_train_run_complete",
    "is_eval_cache_fresh",
    "prune_old_periodic_ckpts",
    "compute_clip_lighting",
    "is_valid_parquet",
    "sync_selections_v3",
    "package_results_bundle",
]


if __name__ == "__main__":
    import argparse
    import sys

    ap = argparse.ArgumentParser(description="Colab helper CLI")
    ap.add_argument("--clip-lighting", action="store_true", help="compute zero-shot CLIP lighting scores")
    ap.add_argument("--split", default="U")
    ap.add_argument("--out", required=False, default="outputs/scores/U_clip_lighting.parquet")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    if args.clip_lighting:
        sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
        from hardsel.models.common import image_paths, split_image_ids

        ids = split_image_ids(args.split)
        out_p = compute_clip_lighting(ids, image_paths(ids), args.out, batch_size=args.batch_size, workers=args.workers)
        print("CLIP lighting saved:", out_p)
    else:
        ap.print_help()
