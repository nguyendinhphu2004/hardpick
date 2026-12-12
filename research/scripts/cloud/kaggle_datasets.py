"""Stage and upload the project's PRIVATE Kaggle datasets (P2). Everything is logged in runs/.

    .venvs/core/Scripts/python.exe research/scripts/cloud/kaggle_datasets.py stage  images labels code
    .venvs/core/Scripts/python.exe research/scripts/cloud/kaggle_datasets.py upload images labels code [--message "..."]

stage  : builds data/kaggle_staging/<slug>/ (+ dataset-metadata.json) from local files
upload : `kaggle datasets create` the first time, `kaggle datasets version` afterwards
The code dataset is re-staged and versioned on every push so a kernel always runs a known
code version (its content hash is written to CODE_VERSION.txt and logged by the kernel).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

from hardsel.utils import RunContext, get_paths, load_config, project_root

ROOT = project_root()
CODE_ITEMS = ["src", "configs", "scripts", "envs", "pyproject.toml", "README.md",
              "third_party/D-FINE"]  # official D-FINE source (M4, D19), imported by hardsel.models.dfine_adapter


def kaggle_exe() -> str:
    return str(Path(sys.executable).with_name("kaggle.exe" if os.name == "nt" else "kaggle"))


def run_cli(args: list[str], log) -> int:
    """Run the Kaggle CLI, streaming its output into run.log."""
    log.info("$ kaggle %s", " ".join(args))
    p = subprocess.Popen([kaggle_exe(), *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, encoding="utf-8", errors="replace",
                         env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    for line in p.stdout:
        line = line.rstrip()
        if line:
            print(line)
    return p.wait()


def write_meta(d: Path, user: str, slug: str, title: str, subtitle: str) -> None:
    if not 20 <= len(subtitle) <= 80 or not 6 <= len(title) <= 50:
        raise ValueError(f"Kaggle needs title 6-50 / subtitle 20-80 chars: {title!r} {subtitle!r}")
    meta = {"title": title, "id": f"{user}/{slug}", "subtitle": subtitle,
            "licenses": [{"name": "other"}]}
    (d / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def stage_images(d: Path, log) -> dict:
    """Re-zip official train+val images (ZIP_STORED: JPEGs do not compress) - test is never used."""
    paths = get_paths()
    zp = d / "bdd100k_images_trainval.zip"
    n = 0
    tmp = zp.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
        for split in ("train", "val"):
            for f in sorted((paths["images"] / split).glob("*.jpg")):
                z.write(f, f"images/100k/{split}/{f.name}")
                n += 1
    tmp.replace(zp)
    log.info("staged %d images into %s (%.2f GB)", n, zp, zp.stat().st_size / 2**30)
    return {"n_images": n, "bytes": zp.stat().st_size}


def stage_labels(d: Path, log) -> dict:
    paths = get_paths()
    proc, sp = paths["data_processed"], paths["splits"]
    (d / "coco").mkdir(exist_ok=True)
    (d / "splits").mkdir(exist_ok=True)
    for f in (proc / "coco").glob("*.json"):
        shutil.copy2(f, d / "coco" / f.name)
    for f in ("images.parquet", "boxes.parquet", "near_duplicates.parquet"):
        shutil.copy2(proc / f, d / f)
    for f in sp.iterdir():
        if f.is_file():
            shutil.copy2(f, d / "splits" / f.name)
    shutil.copy2(paths["data_raw"].parent / "_downloads" / "manifest.json", d / "source_manifest.json")
    files = [p for p in d.rglob("*") if p.is_file()]
    return {"n_files": len(files), "bytes": sum(p.stat().st_size for p in files)}


def stage_code(d: Path, log) -> dict:
    h = hashlib.sha256()
    for item in CODE_ITEMS:
        src = ROOT / item
        dst = d / item
        if src.is_dir():
            # job specs are embedded into each kernel's run.py, so they stay out of the code hash:
            # editing a spec must not create a code version that breaks already-queued kernels.
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.egg-info",
                                                                     "kaggle_staging", "jobs"))
        else:
            shutil.copy2(src, dst)
    for f in sorted(p for p in d.rglob("*") if p.is_file() and p.name != "dataset-metadata.json"):
        h.update(str(f.relative_to(d)).encode())
        h.update(f.read_bytes())
    version = h.hexdigest()[:12]
    (d / "CODE_VERSION.txt").write_text(version, encoding="utf-8")
    log.info("code version %s", version)
    return {"code_version": version}


STAGERS = {"images": stage_images, "labels": stage_labels, "code": stage_code}
TITLES = {
    "images": ("BDD100K train+val images (private copy)",
               "Official BDD100K 100K train+val images (dl.yf.io), research use only"),
    "labels": ("hardsel labels and splits",
               "BDD100K 2018 labels as 10-class COCO per project split + group-aware split files"),
    "code": ("hardsel code", "Code snapshot of the hard-image selection project (auto-versioned)"),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["stage", "upload"])
    ap.add_argument("which", nargs="+", choices=list(STAGERS))
    ap.add_argument("--message", default="update")
    args = ap.parse_args()
    cfg = load_config("configs/cloud.yaml")["kaggle"]
    # Kaggle account name comes from the environment, not from the shared repo
    cfg["user"] = os.environ.get("KAGGLE_USERNAME") or sys.exit("set KAGGLE_USERNAME (your Kaggle user name)")

    with RunContext(f"kaggle_{args.action}", config={**cfg, **vars(args)}, tag="-".join(args.which)) as run:
        base = ROOT / cfg["staging_dir"]
        for key in args.which:
            slug = cfg["datasets"][key]
            d = base / slug
            if args.action == "stage":
                if d.exists() and key != "images":
                    shutil.rmtree(d)
                d.mkdir(parents=True, exist_ok=True)
                if key == "images" and (d / "bdd100k_images_trainval.zip").exists():
                    run.log.info("images already staged, keeping %s", d)
                    m = {"bytes": (d / "bdd100k_images_trainval.zip").stat().st_size}
                else:
                    m = STAGERS[key](d, run.log)
                write_meta(d, cfg["user"], slug, *TITLES[key])
                run.log_metrics(m, step=key)
            else:
                write_meta(d, cfg["user"], slug, *TITLES[key])  # metadata always matches the code
                # "create" only when Kaggle answers that the dataset does not exist; a network error must
                # not be read as "missing" (2026-12-07: api.kaggle.com timeouts made the old check say new).
                st = subprocess.run([kaggle_exe(), "datasets", "status", f"{cfg['user']}/{slug}"],
                                    capture_output=True, text=True, encoding="utf-8", errors="replace",
                                    env={**os.environ, "PYTHONIOENCODING": "utf-8"})
                out = (st.stdout + st.stderr).lower()
                run.log.info("datasets status rc=%d: %s", st.returncode, out.strip()[-300:])
                if st.returncode == 0:
                    exists = True
                elif "404" in out or "not found" in out:
                    exists = False
                else:
                    raise RuntimeError(f"cannot tell whether {slug} exists (network?): {out.strip()[-200:]}")
                dir_mode = ["--dir-mode", "zip"]
                if exists:
                    rc = run_cli(["datasets", "version", "-p", str(d), "-m", args.message, *dir_mode], run.log)
                else:
                    rc = run_cli(["datasets", "create", "-p", str(d), *dir_mode], run.log)  # private by default
                run.log_metrics({"returncode": rc, "new_dataset": not exists}, step=key)
                if rc != 0:
                    raise RuntimeError(f"kaggle upload failed for {slug} (rc={rc})")
        run.main_metric = f"{args.action} {','.join(args.which)} ok"


if __name__ == "__main__":
    main()
