"""Kaggle kernel entry point. NOT run locally: research/scripts/cloud/kaggle_job.py renders it into the kernel's run.py
with the job spec substituted for __JOB__ (a script kernel uploads only its code file).

Steps (all printed to the kernel log and to /kaggle/working/bootstrap.log):
  1. discover where the 3 private datasets are mounted (code / labels / images)
  2. check the code dataset version == the version the job was pushed with (fail fast otherwise)
  3. pip install the job's extra packages, record versions
  4. copy the code to /kaggle/working/hardsel, export HARDSEL_ENV / HARDSEL_ROOT / HARDSEL_PATH_*
  5. run the job's commands (each one writes its own runs/<ts>_... dir through RunContext)
  6. clean bulky temporary files so the output download stays small
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

JOB = json.loads(r'''__JOB__''')
WORK = Path("/kaggle/working")
LOG = open(WORK / "bootstrap.log", "a", buffering=1, encoding="utf-8")


def say(msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} | bootstrap | {msg}"
    print(line, flush=True)
    LOG.write(line + "\n")


def find_one(patterns: list[str], what: str) -> Path:
    for pat in patterns:
        hits = sorted(glob.glob(pat))
        if hits:
            say(f"{what}: {hits[0]}")
            return Path(hits[0])
    raise FileNotFoundError(f"{what} not found; tried {patterns}; /kaggle/input has "
                            f"{sorted(glob.glob('/kaggle/input/*'))}")


def roots(rel: str) -> list[str]:
    return [f"/kaggle/input/{rel}", f"/kaggle/input/*/{rel}", f"/kaggle/input/*/*/{rel}",
            f"/kaggle/input/*/*/*/{rel}"]


def run(cmd: list[str], **kw) -> int:
    say("$ " + " ".join(cmd))
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, **kw)
    for line in p.stdout:
        print(line, end="", flush=True)
        LOG.write(line)
    return p.wait()


def main() -> None:
    t0 = time.time()
    say(f"job {JOB['slug']} expected code version {JOB['code_version']}")
    code = find_one(roots("CODE_VERSION.txt"), "code dataset").parent
    got = (code / "CODE_VERSION.txt").read_text().strip()
    if got != JOB["code_version"]:
        raise SystemExit(f"code dataset version {got} != pushed {JOB['code_version']} "
                         "(dataset still processing? re-run the kernel)")
    labels = find_one(roots("coco/V.json"), "labels dataset").parent.parent
    try:
        images = find_one(roots("images/100k/train"), "images").parent
    except FileNotFoundError:
        z = find_one(roots("bdd100k_images_trainval.zip"), "images zip")
        dst = Path("/kaggle/tmp/bdd")
        say(f"extracting {z} -> {dst}")
        dst.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(z) as f:
            f.extractall(dst)
        images = dst / "images" / "100k"
    say(f"n train images: {len(os.listdir(images / 'train'))}, val: {len(os.listdir(images / 'val'))}")

    if JOB.get("pip"):
        rc = run([sys.executable, "-m", "pip", "install", "-q", *JOB["pip"]])
        if rc:
            raise SystemExit(f"pip install failed rc={rc}")
    run([sys.executable, "-m", "pip", "list", "--format=freeze"], env={**os.environ})

    root = WORK / "hardsel"
    if root.exists():
        shutil.rmtree(root)
    shutil.copytree(code, root, ignore=shutil.ignore_patterns("dataset-metadata.json"))
    env = {**os.environ, "HARDSEL_ENV": "kaggle", "HARDSEL_ROOT": str(root), "PYTHONUNBUFFERED": "1",
           "HARDSEL_PATH_IMAGES": str(images), "HARDSEL_PATH_DATA_PROCESSED": str(labels),
           "HARDSEL_PATH_SPLITS": str(labels / "splits"), "HARDSEL_PATH_RUNS": str(WORK / "runs"),
           "HARDSEL_PATH_ARTIFACTS": str(WORK / "outputs"), "HARDSEL_PATH_ANALYSIS": str(WORK / "analysis"),
           "HARDSEL_PATH_ROOT": str(root)}
    failed = []
    for i, cmd in enumerate(JOB["commands"]):
        rc = run([sys.executable, *cmd], cwd=root, env=env)
        say(f"command {i} rc={rc} after {(time.time() - t0) / 60:.1f} min")
        if rc:
            failed.append(i)
            if not JOB.get("continue_on_error", False):
                break
    # bulky intermediates: rfdetr dataset layout JSONs (rebuilt from the labels dataset when needed)
    for d in glob.glob(str(WORK / "research/outputs/models/*/*/dataset")):
        shutil.rmtree(d, ignore_errors=True)
    # optional per-job drop list (e.g. per-epoch Lightning .ckpt resume states), only when all commands passed
    if not failed:
        for pat in JOB.get("drop_after_success", []):
            for f in glob.glob(str(WORK / pat)):
                say(f"drop {f} ({os.path.getsize(f) / 2**30:.2f} GB)")
                os.remove(f)
    shutil.rmtree(root, ignore_errors=True)
    say(f"done in {(time.time() - t0) / 60:.1f} min, failed commands: {failed}")
    (WORK / "job_status.json").write_text(json.dumps({"slug": JOB["slug"], "failed": failed,
                                                      "minutes": round((time.time() - t0) / 60, 1)}))
    if failed:
        raise SystemExit(f"commands failed: {failed}")


if __name__ == "__main__":
    main()
