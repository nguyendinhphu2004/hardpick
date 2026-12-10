"""Framework-independent helpers shared by every detector adapter (no torch import here).

Adapters (``rfdetr_adapter``, ``torchvision_adapter``, later ``yolox``/``dfine``) only have to provide
    train(cfg, data_dir, out_dir, log) -> checkpoint path
    Predictor(cfg, checkpoint).predict_batch(list[np.ndarray HWC uint8]) -> list[dict]
and everything else (image lists, dataset layout, per-query selection, writing the cache) lives here.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .. import NUM_CLASSES
from ..utils import get_paths, load_config, project_root

W, H = 1280, 720


# ------------------------------------------------------------------ config / ids
def read_selection(path: str | Path) -> tuple[list[str], str]:
    """Image ids of a locked selection list + its name; checks the SHA-256 recorded in manifest.json (E4)."""
    import hashlib

    path = Path(path)
    ids = [i for i in path.read_text(encoding="utf-8").split("\n") if i]
    man = json.loads((path.parent / "manifest.json").read_text(encoding="utf-8"))["lists"]
    name = path.stem
    digest = hashlib.sha256("\n".join(ids).encode()).hexdigest()
    if name not in man or man[name]["sha256"] != digest:
        raise ValueError(f"selection {path} does not match its locked SHA-256 in manifest.json")
    return ids, name


def load_model_cfg(path: str | Path, overrides: list[str] | None = None) -> dict:
    cfg = load_config(path, overrides or [])
    cfg.setdefault("predict", {})
    cfg.setdefault("train", {})
    return cfg


def split_image_ids(split: str, limit: int | None = None, seed: int = 0) -> list[str]:
    """Image ids of a project split (data/splits/<split>.txt); ``limit`` takes a seeded random subset."""
    ids = (get_paths()["splits"] / f"{split}.txt").read_text(encoding="utf-8").split()
    if limit and limit < len(ids):
        rng = np.random.default_rng(seed)
        ids = sorted(rng.choice(ids, size=limit, replace=False).tolist())
    return ids


def image_paths(ids: list[str]) -> list[Path]:
    """Resolve image ids to files through the official split recorded in assignment.csv."""
    paths = get_paths()
    a = pd.read_csv(paths["splits"] / "assignment.csv", usecols=["image_id", "official_split"])
    off = dict(zip(a["image_id"], a["official_split"]))
    return [paths["images"] / off[i] / f"{i}.jpg" for i in ids]


# ------------------------------------------------------------------ datasets
def subset_coco(coco: dict, ids: list[str] | None) -> dict:
    if ids is None:
        return coco
    keep = set(ids)
    imgs = [im for im in coco["images"] if im["bdd_name"] in keep]
    kid = {im["id"] for im in imgs}
    return {**coco, "images": imgs, "annotations": [a for a in coco["annotations"] if a["image_id"] in kid]}


def coco_with_abs_paths(coco: dict, images_root: Path) -> dict:
    """Absolute file_name: os.path.join / Path('/') then ignore the split folder of the layout."""
    imgs = [{**im, "file_name": str((images_root / im["file_name"]).resolve()).replace("\\", "/")}
            for im in coco["images"]]
    return {**coco, "images": imgs}


def build_roboflow_layout(out_dir: Path, train_split: str, val_split: str,
                          limit_train: int | None = None, limit_val: int | None = None,
                          seed: int = 0, train_ids: list[str] | None = None) -> Path:
    """Write <out_dir>/{train,valid,test}/_annotations.coco.json (no image copies: absolute paths).

    The project COCO files (data/processed/coco/<split>.json) stay the single source of truth.
    'test' is a copy of 'valid' because rfdetr evaluates on it at the end of training.
    """
    paths = get_paths()
    out_dir = Path(out_dir)
    for folder, split, lim in (("train", train_split, limit_train), ("valid", val_split, limit_val)):
        coco = json.loads((paths["data_processed"] / "coco" / f"{split}.json").read_text(encoding="utf-8"))
        ids = split_image_ids(split, lim, seed) if lim else None
        if folder == "train" and train_ids is not None:  # v2: a locked selection list (subset of U)
            ids = list(train_ids)
        coco = coco_with_abs_paths(subset_coco(coco, ids), paths["images"])
        if ids is not None and len(coco["images"]) != len(set(ids)):
            raise ValueError(f"{len(set(ids)) - len(coco['images'])} ids of the {folder} list are not in {split}")
        targets = [folder] + (["test"] if folder == "valid" else [])
        for t in targets:
            (out_dir / t).mkdir(parents=True, exist_ok=True)
            (out_dir / t / "_annotations.coco.json").write_text(json.dumps(coco), encoding="utf-8")
    return out_dir


# ------------------------------------------------------------------ outputs
def select_per_query(boxes: np.ndarray, probs: np.ndarray, t_low: float, top_n: int) -> dict:
    """DETR-style outputs -> one detection per query (top-1 class), score >= t_low, best top_n.

    boxes: (Q, 4) xyxy pixels; probs: (Q, C) independent sigmoid scores.
    """
    probs = np.asarray(probs, np.float32)
    scores = probs.max(1)
    labels = probs.argmax(1)
    keep = np.flatnonzero(scores >= t_low)
    keep = keep[np.argsort(-scores[keep], kind="stable")][:top_n]
    return {"boxes": np.asarray(boxes, np.float32)[keep], "scores": scores[keep],
            "labels": labels[keep].astype(np.int64), "probs": probs[keep]}


# ------------------------------------------------------------------ COCO-pretrained committee (v2)
# Project class k <- COCO class (docs/PLAN.md 3.2). rider has no COCO counterpart (-1 -> probability 0);
# traffic sign is only partly covered by "stop sign".
#   COCO80  : contiguous 0..79 order (YOLOX, D-FINE heads)
#   COCO91  : torchvision category ids minus 1 (its softmax without the background column, 90 columns)
COCO80_FOR_PROJECT = (0, -1, 2, 7, 5, 6, 3, 1, 9, 11)
COCO91_FOR_PROJECT = (0, -1, 2, 7, 5, 6, 3, 1, 9, 12)
# The 8 classes with a full COCO counterpart (preregistration: S_cmt and zero-shot mAP use these 8).
# traffic sign <- stop sign is kept in the probability vector but is NOT counted as mapped.
MAPPED_CLASSES = (0, 2, 3, 4, 5, 6, 7, 8)


def coco_to_project_probs(probs, index: tuple[int, ...] = COCO80_FOR_PROJECT):
    """(..., C_coco) class scores -> (..., 10) project scores (last axis = classes); unmapped classes get 0.

    Works on numpy arrays and torch tensors. Scores of COCO classes outside the BDD taxonomy (dog, chair ...)
    are dropped, so a box whose best class is unmapped ends up with a low project score and is filtered by t_low.
    """
    cols = [max(c, 0) for c in index]
    out = probs[..., cols] * 1.0
    for k, c in enumerate(index):
        if c < 0:
            out[..., k] = 0
    return out


def clip_boxes(b: np.ndarray, w: int = W, h: int = H) -> np.ndarray:
    b = np.asarray(b, np.float32).copy()
    b[:, [0, 2]] = b[:, [0, 2]].clip(0, w)
    b[:, [1, 3]] = b[:, [1, 3]].clip(0, h)
    return b


def unflip_boxes(b: np.ndarray, w: int = W) -> np.ndarray:
    """Map boxes predicted on a horizontally flipped image back to the original frame."""
    b = np.asarray(b, np.float32).copy()
    x1 = w - b[:, 2]
    x2 = w - b[:, 0]
    b[:, 0], b[:, 2] = x1, x2
    return b


def cache_path(member: str, split: str, view: str = "orig", tag: str = "") -> Path:
    """outputs/cache/<member>/<split>_<view>[_<tag>].parquet"""
    name = f"{split}_{view}" + (f"_{tag}" if tag else "") + ".parquet"
    return get_paths()["artifacts"] / "cache" / member / name


def model_dir(member: str, run_id: str) -> Path:
    return get_paths()["artifacts"] / "models" / member / run_id


CKPT_NAMES = ("checkpoint_best_ema.pth", "checkpoint_best_total.pth", "checkpoint_best_regular.pth",
              "checkpoint.pth", "model_final.pt", "best_ema.pt", "last.pt")


def resolve_checkpoint(member: str, checkpoint: str, tag: str | None = None) -> Path:
    """'latest' (optionally restricted to run dirs containing ``tag``) -> newest checkpoint of the member."""
    if checkpoint == "coco":  # v2 committee: official COCO weights, no finetune (adapter loads them itself)
        return Path("coco")
    if checkpoint != "latest":
        return Path(checkpoint)
    runs = sorted((get_paths()["artifacts"] / "models" / member).glob("*"), reverse=True)
    for r in runs:
        if tag and tag not in r.name:
            continue
        for n in CKPT_NAMES:
            if (r / n).exists():
                return r / n
    raise FileNotFoundError(f"no checkpoint for {member} (tag={tag}) under outputs/models")


def check_probs_shape(probs: np.ndarray | None) -> None:
    if probs is not None and probs.shape[-1] != NUM_CLASSES:
        raise ValueError(f"probs must have {NUM_CLASSES} columns, got {probs.shape}")


# ------------------------------------------------------------------ verified pretrained downloads
PRETRAINED_CHECKPOINTS: dict[str, dict] = {
    "yolox_m.pth": {
        "url": "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_m.pth",
        "bytes": 203114461,
        "require_zip": True,
    },
    "dfine_m_obj2coco.pth": {
        "url": "https://github.com/Peterande/storage/releases/download/dfinev1.0/dfine_m_obj2coco.pth",
        "bytes": 79117378,
        "require_zip": True,
    },
}


def is_valid_checkpoint(path: str | Path, expected_bytes: int, require_zip: bool = True) -> tuple[bool, str]:
    """Validate existence, non-empty exact byte size, and PyTorch ZIP central directory integrity."""
    import zipfile

    p = Path(path)
    if not p.exists() or not p.is_file():
        return False, "missing"
    try:
        size = p.stat().st_size
    except OSError as exc:
        return False, f"stat failed ({exc})"
    if size == 0:
        return False, "empty (0 bytes)"
    if expected_bytes > 0 and size != expected_bytes:
        return False, f"size mismatch ({size} != {expected_bytes})"
    if require_zip:
        try:
            if not zipfile.is_zipfile(p):
                return False, "corrupt zip (bad header/central directory)"
            with zipfile.ZipFile(p, "r") as zf:
                if len(zf.namelist()) == 0:
                    return False, "corrupt zip (empty archive)"
        except (zipfile.BadZipFile, OSError, EOFError) as exc:
            return False, f"corrupt zip ({exc})"
    return True, f"ok ({size} bytes)"


def download_verified_checkpoint(
    url: str,
    dest: str | Path,
    expected_bytes: int,
    *,
    require_zip: bool = True,
    retries: int = 5,
    timeout: int = 60,
    chunk_bytes: int = 4 * 1024 * 1024,
    local_cache_dir: str | Path | None = None,
    backoff_s: float = 2.0,
    log=None,
) -> Path:
    """Download a pretrained checkpoint safely to local SSD, verify size + zip, and mirror atomically to ``dest``.

    Always returns the local SSD path when valid so PyTorch avoids reading large checkpoints over slow FUSE
    filesystems such as Google Drive, while persisting a verified copy at ``dest``.
    """
    import shutil
    import tempfile
    import time
    import urllib.error
    import urllib.request

    def _emit(msg: str) -> None:
        if log is not None:
            log.info("%s", msg)
        else:
            print(msg, flush=True)

    dest = Path(dest)
    dest_part = dest.with_name(dest.name + ".part")
    legacy_part = dest.with_suffix(".part")
    local_dir = Path(local_cache_dir) if local_cache_dir is not None else (Path(tempfile.gettempdir()) / "hardsel_checkpoints")
    local_dir.mkdir(parents=True, exist_ok=True)
    local_path = local_dir / dest.name
    local_part = local_dir / (dest.name + ".part")

    def _sync_to_dest(src_local: Path) -> None:
        if src_local.resolve() == dest.resolve():
            return
        ok_d, _ = is_valid_checkpoint(dest, expected_bytes, require_zip)
        if ok_d:
            return
        dest.parent.mkdir(parents=True, exist_ok=True)
        for stale in (dest, dest_part, legacy_part):
            stale.unlink(missing_ok=True)
        shutil.copyfile(src_local, dest_part)
        ok_p, reason_p = is_valid_checkpoint(dest_part, expected_bytes, require_zip)
        if not ok_p:
            dest_part.unlink(missing_ok=True)
            raise OSError(f"mirrored checkpoint at {dest_part} failed verification: {reason_p}")
        dest_part.replace(dest)
        ok_final, reason_final = is_valid_checkpoint(dest, expected_bytes, require_zip)
        if not ok_final:
            dest.unlink(missing_ok=True)
            raise OSError(f"checkpoint at {dest} failed verification after rename: {reason_final}")

    # 1) Fast path: valid local SSD cache already exists
    if is_valid_checkpoint(local_path, expected_bytes, require_zip)[0]:
        _sync_to_dest(local_path)
        return local_path

    # 2) Persistent destination check (e.g., Google Drive): verify and copy to local SSD
    ok_dest, reason_dest = is_valid_checkpoint(dest, expected_bytes, require_zip)
    if ok_dest:
        if dest.resolve() == local_path.resolve():
            return dest
        local_part.unlink(missing_ok=True)
        try:
            shutil.copyfile(dest, local_part)
            ok_loc, _ = is_valid_checkpoint(local_part, expected_bytes, require_zip)
            if ok_loc:
                local_part.replace(local_path)
                return local_path
        except OSError as exc:
            _emit(f"[ckpt] failed copying {dest} to local SSD ({exc!r}); will re-download")
        local_part.unlink(missing_ok=True)
    elif dest.exists() or dest_part.exists() or legacy_part.exists():
        _emit(f"[ckpt] removing invalid {dest} ({reason_dest}) and stale .part files")
        for stale in (dest, dest_part, legacy_part):
            stale.unlink(missing_ok=True)

    local_path.unlink(missing_ok=True)

    # 3) Resumable chunked download to local SSD with timeout, progress, and verification
    last_err: BaseException | None = None
    for attempt in range(1, retries + 1):
        have = local_part.stat().st_size if local_part.exists() else 0
        if expected_bytes > 0 and have >= expected_bytes:
            local_part.unlink(missing_ok=True)
            have = 0
        headers = {"User-Agent": "hardsel-ckpt/1.0"}
        if have > 0:
            headers["Range"] = f"bytes={have}-"
        req = urllib.request.Request(url, headers=headers)
        try:
            _emit(f"[ckpt] downloading {dest.name} (attempt {attempt}/{retries}, start={have:,} / {expected_bytes:,} bytes)")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = getattr(resp, "status", None) or resp.getcode()
                if status not in (200, 206):
                    raise OSError(f"unexpected HTTP status {status}")
                if have > 0 and status == 200:
                    have = 0
                    mode = "wb"
                else:
                    mode = "ab" if have > 0 else "wb"
                done = have
                t0 = time.time()
                last_log_t = t0
                last_log_b = done
                with open(local_part, mode) as fh:
                    while True:
                        buf = resp.read(chunk_bytes)
                        if not buf:
                            break
                        fh.write(buf)
                        done += len(buf)
                        now = time.time()
                        if (done - last_log_b) >= 20 * 1024 * 1024 or (now - last_log_t) >= 10.0:
                            dt = max(now - t0, 1e-6)
                            speed = (done - have) / dt / (1024 * 1024)
                            pct = (100.0 * done / expected_bytes) if expected_bytes > 0 else 0.0
                            _emit(f"  {dest.name}: {done / 2**20:.1f} / {expected_bytes / 2**20:.1f} MB ({pct:.1f}%) @ {speed:.1f} MB/s")
                            last_log_t = now
                            last_log_b = done

            ok_dl, reason_dl = is_valid_checkpoint(local_part, expected_bytes, require_zip)
            if not ok_dl:
                local_part.unlink(missing_ok=True)
                raise OSError(f"downloaded file failed validation: {reason_dl}")

            local_part.replace(local_path)
            _sync_to_dest(local_path)
            _emit(f"[ckpt] verified {dest.name} ({expected_bytes:,} bytes) ready at {local_path}")
            return local_path
        except urllib.error.HTTPError as exc:
            last_err = exc
            _emit(f"[ckpt] attempt {attempt}/{retries} HTTP error for {dest.name}: {exc.code} {exc.reason}")
            if 400 <= exc.code < 500:
                local_part.unlink(missing_ok=True)
        except Exception as exc:
            last_err = exc
            _emit(f"[ckpt] attempt {attempt}/{retries} failed for {dest.name}: {exc!r}")
            if "validation" in str(exc) or "size" in str(exc):
                local_part.unlink(missing_ok=True)
        if attempt < retries and backoff_s > 0:
            time.sleep(min(15.0, backoff_s * attempt))

    raise RuntimeError(f"failed to download verified checkpoint {dest.name} from {url} after {retries} attempts: {last_err}")


SESSION_PAUSE_EXIT_CODE = 42


class SessionEpochLimitReached(Exception):
    """Raised when a training run pauses cleanly after its per-session epoch cap."""

    run_status = "paused"

    def __init__(self, completed_epochs: int, total_epochs: int, out_dir: str | Path):
        self.completed_epochs = int(completed_epochs)
        self.total_epochs = int(total_epochs)
        self.out_dir = Path(out_dir)
        super().__init__(
            f"Paused cleanly after {self.completed_epochs}/{self.total_epochs} epochs in {self.out_dir}"
        )


class SessionEpochTracker:
    """Track epochs completed in the current process and request clean stop before total_epochs."""

    def __init__(self, max_session_epochs: int, total_epochs: int):
        self.max_session_epochs = int(max_session_epochs)
        self.total_epochs = int(total_epochs)
        self.ran_epochs = 0
        self.completed_epochs = 0
        self.stopped_early = False

    def on_epoch_end(self, trainer) -> bool:
        if getattr(trainer, "sanity_checking", False):
            return False
        self.ran_epochs += 1
        self.completed_epochs = int(getattr(trainer, "current_epoch", 0)) + 1
        if (
            self.max_session_epochs > 0
            and self.ran_epochs >= self.max_session_epochs
            and self.completed_epochs < self.total_epochs
        ):
            trainer.should_stop = True
            self.stopped_early = True
            return True
        return False


__all__ = ["W", "H", "load_model_cfg", "split_image_ids", "image_paths", "subset_coco",
           "coco_with_abs_paths", "build_roboflow_layout", "select_per_query", "clip_boxes",
           "unflip_boxes", "cache_path", "COCO80_FOR_PROJECT", "COCO91_FOR_PROJECT", "MAPPED_CLASSES",
           "coco_to_project_probs", "resolve_checkpoint", "model_dir", "check_probs_shape", "project_root",
           "PRETRAINED_CHECKPOINTS", "is_valid_checkpoint", "download_verified_checkpoint",
           "SESSION_PAUSE_EXIT_CODE", "SessionEpochLimitReached", "SessionEpochTracker"]
