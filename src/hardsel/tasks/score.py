"""Committee scoring of a webapp project workspace (stage "score"): the BDD scripts 20_score.py and 21_score_objects.py,
run unchanged on the workspace through path overrides. No labels are read.

    .venvs/core/Scripts/python.exe scripts/52_score_workspace.py --workspace workspaces/<id>

Needs <ws>/cache/<member>/U_orig_ws.parquet for the three members. Writes <ws>/scores/{U_scores_ws.parquet,
count_matching_ws.json, U_objects_ws.parquet}. Progress lines: `@@progress done total message`.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from hardsel import protocol as HP  # noqa: E402

from hardsel.utils.paths import project_root  # noqa: E402
ROOT = project_root()
MEMBERS = ("c1_frcnn", "c2_yolox", "c3_dfine")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--job", default="")
    args = ap.parse_args(argv)
    ws = Path(args.workspace).resolve()
    missing = [m for m in MEMBERS if not (ws / "cache" / m / "U_orig_ws.parquet").exists()]
    if missing:
        HP.error("missing_input", f"predictions missing for {', '.join(missing)}")
        return 2
    env = {**os.environ, "HARDSEL_PATH_ARTIFACTS": str(ws), "HARDSEL_PATH_SPLITS": str(ws / "splits"), "HARDSEL_PATH_RUNS": str(ws / "runs")}
    (ws / "scores").mkdir(exist_ok=True)
    for k, (script, what) in enumerate((("score-images", "scoring images"), ("score-objects", "scoring objects"))):
        HP.progress(k, 2, what)
        r = subprocess.run([sys.executable, "-m", "hardsel.worker", script, "--tag", "ws", "--out-tag", "ws", "--workers", str(args.workers)],
                           cwd=ROOT, env=env)
        if r.returncode:
            HP.error("internal", f"{script} failed with exit code {r.returncode}")
            return r.returncode
    HP.progress(2, 2, f"done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
