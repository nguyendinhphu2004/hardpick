"""Run a job on Kaggle from a spec in research/scripts/cloud/kaggle/jobs/<job>.yaml, then bring the results home.

    .venvs/core/Scripts/python.exe research/scripts/cloud/kaggle_job.py push   research/scripts/cloud/kaggle/jobs/p2_timing_rfdetr.yaml
    .venvs/core/Scripts/python.exe research/scripts/cloud/kaggle_job.py status research/scripts/cloud/kaggle/jobs/p2_timing_rfdetr.yaml
    .venvs/core/Scripts/python.exe research/scripts/cloud/kaggle_job.py pull   research/scripts/cloud/kaggle/jobs/p2_timing_rfdetr.yaml

push   : re-stage the code dataset, upload a new version if its hash changed, wait until Kaggle has
         processed it, render research/scripts/cloud/kaggle/bootstrap.py into data/kaggle_staging/kernels/<slug>/run.py
         and `kaggle kernels push` it (private, GPU, internet on for pip/weights).
status : `kaggle kernels status`.
pull   : download the kernel output into runs/_kaggle/<slug>/<ts>/, then move every run dir into
         runs/ (rows appended to runs/index.csv with host=kaggle) and outputs into outputs/.
Every action is itself a logged run (runs/<ts>_kaggle_<action>_<job>/).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from hardsel.utils import RunContext, get_paths, load_config, project_root  # noqa: E402
from kaggle_datasets import kaggle_exe, run_cli  # noqa: E402

ROOT = project_root()


def cli_output(args: list[str]) -> str:
    import os
    r = subprocess.run([kaggle_exe(), *args], capture_output=True, text=True, encoding="utf-8",
                       errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    return (r.stdout + r.stderr).strip()


def ensure_code_dataset(cfg: dict, log) -> str:
    """Stage the code; upload a new dataset version only if the hash changed; wait until ready."""
    py = sys.executable
    subprocess.run([py, str(ROOT / "research/scripts/cloud/kaggle_datasets.py"), "stage", "code"], check=True,
                   capture_output=True)
    staged = ROOT / cfg["staging_dir"] / cfg["datasets"]["code"]
    version = (staged / "CODE_VERSION.txt").read_text().strip()
    marker = ROOT / cfg["staging_dir"] / "uploaded_code_version.txt"
    last = marker.read_text().strip() if marker.exists() else ""
    if version != last:
        log.info("code changed (%s -> %s): uploading a new version of the code dataset", last, version)
        r = subprocess.run([py, str(ROOT / "research/scripts/cloud/kaggle_datasets.py"), "upload", "code",
                            "--message", f"code {version}"])
        if r.returncode:
            raise RuntimeError("code dataset upload failed (see its own run dir)")
        marker.write_text(version)
    else:
        log.info("code dataset already at version %s", version)
    slug = f"{cfg['user']}/{cfg['datasets']['code']}"
    for _ in range(60):
        st = cli_output(["datasets", "status", slug]).splitlines()[-1].strip().lower()
        if st == "ready":
            break
        log.info("code dataset status: %s (waiting)", st)
        time.sleep(20)
    return version


def render_kernel(job: dict, cfg: dict, version: str) -> Path:
    d = ROOT / cfg["staging_dir"] / "kernels" / job["slug"]
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    spec = {"slug": job["slug"], "code_version": version, "pip": job.get("pip", []),
            "commands": job["commands"], "continue_on_error": job.get("continue_on_error", False),
            "drop_after_success": job.get("drop_after_success", [])}
    src = (ROOT / "research/scripts/cloud/kaggle/bootstrap.py").read_text(encoding="utf-8")
    (d / "run.py").write_text(src.replace("__JOB__", json.dumps(spec)), encoding="utf-8")
    user = cfg["user"]
    meta = {"id": f"{user}/{job['slug']}", "title": job.get("title", job["slug"]), "code_file": "run.py",
            "language": "python", "kernel_type": "script", "is_private": True,
            "enable_gpu": job.get("accelerator", "") != "", "enable_internet": True,
            "dataset_sources": [f"{user}/{cfg['datasets'][k]}" for k in ("code", "labels", "images")],
            "competition_sources": [], "kernel_sources": []}
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return d


def pull(job: dict, cfg: dict, run) -> dict:
    paths = get_paths()
    dst = paths["runs"] / "_kaggle" / job["slug"] / time.strftime("%Y%m%d-%H%M%S")
    dst.mkdir(parents=True)
    rc = run_cli(["kernels", "output", f"{cfg['user']}/{job['slug']}", "-p", str(dst), "-o"], run.log)
    if rc:
        raise RuntimeError("kernels output failed")
    moved_runs, moved_art = [], []
    remote_runs = dst / "runs"
    if remote_runs.exists():
        rows = []
        idx = remote_runs / "index.csv"
        if idx.exists():
            with open(idx, encoding="utf-8-sig") as f:
                rows = list(csv.reader(f))[1:]
        for r in sorted(p for p in remote_runs.iterdir() if p.is_dir()):
            target = paths["runs"] / r.name
            if not target.exists():
                shutil.move(str(r), target)
                moved_runs.append(r.name)
        with open(paths["runs"] / "index.csv", "a", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            for row in rows:
                if row and row[0] in moved_runs:
                    w.writerow([row[0], row[1], f"kaggle:{row[2]}", *row[3:]])
    remote_art = dst / "outputs"
    if remote_art.exists():
        for f in remote_art.rglob("*"):
            if f.is_file():
                rel = f.relative_to(remote_art)
                target = paths["artifacts"] / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(f), target)
                moved_art.append(str(rel))
    status = dst / "job_status.json"
    out = {"download_dir": str(dst), "runs": moved_runs, "n_artifacts": len(moved_art),
           "job_status": json.loads(status.read_text()) if status.exists() else None}
    run.log.info("moved runs: %s", moved_runs)
    run.log.info("moved artifacts: %s", moved_art[:50])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["push", "status", "pull"])
    ap.add_argument("job")
    ap.add_argument("--no-run", action="store_true", help="push without running (save only)")
    args = ap.parse_args()
    job = load_config(args.job)
    cfg = load_config("configs/cloud.yaml")["kaggle"]
    # Kaggle account name comes from the environment, not from the shared repo
    cfg["user"] = os.environ.get("KAGGLE_USERNAME") or sys.exit("set KAGGLE_USERNAME (your Kaggle user name)")
    with RunContext(f"kaggle_{args.action}", config={"job": job, "args": vars(args)}, tag=job["slug"]) as run:
        if args.action == "push":
            version = ensure_code_dataset(cfg, run.log)
            d = render_kernel(job, cfg, version)
            cmd = ["kernels", "push", "-p", str(d)]
            if job.get("accelerator"):
                cmd += ["--accelerator", job["accelerator"]]
            if job.get("timeout_s"):
                cmd += ["-t", str(job["timeout_s"])]
            if args.no_run:
                cmd.append("--no-run")
            rc = run_cli(cmd, run.log)
            if rc:
                raise RuntimeError(f"kernels push failed rc={rc}")
            shutil.copy2(d / "kernel-metadata.json", run.dir / "kernel-metadata.json")
            run.log_metrics({"code_version": version, "kernel": f"{cfg['user']}/{job['slug']}"})
            run.main_metric = f"pushed {job['slug']} code={version}"
        elif args.action == "status":
            txt = cli_output(["kernels", "status", f"{cfg['user']}/{job['slug']}"])
            print(txt)
            run.main_metric = txt.splitlines()[-1][-80:] if txt else ""
        else:
            res = pull(job, cfg, run)
            run.log_metrics(res)
            run.main_metric = f"pulled {len(res['runs'])} runs, {res['n_artifacts']} artifacts"


if __name__ == "__main__":
    main()
