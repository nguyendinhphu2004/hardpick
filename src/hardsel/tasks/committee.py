"""The whole committee predicts the pool of a webapp project workspace, as ONE run (stage "committee"). No labels are read.

    python scripts/50_committee_workspace.py --workspace workspaces/<id> --plan '<json>' [--fresh] [--job <id>]

Why one run: the score step (research/scripts/20_score.py) calibrates the three members against each other (label-free count matching,
fitted jointly on their score distributions over the same images) and then measures how much they disagree per image. A member is
therefore not an independent unit: the three prediction sets are only comparable when they come from the same run, on the same
images, with the same settings. This script runs the members one after another (each in its own environment, one at a time on
the GPU) and makes their caches live together, or not at all.

The plan (built by webapp/backend/pipeline.py) is {"key": <input key>, "members": [{"key", "label", "argv"}]}; each member's argv
holds "{out}", the staging folder it must write U_orig_ws.parquet (+ .images.txt) into.

Staging and resume:
  <ws>/cache/_next/<member>/      a member's finished output, with stamp.json {key, job, metrics}
  A member whose stamp matches the plan key is kept: this is how Resume continues the SAME committee run after a failure or a stop,
  and how the job runner's out-of-memory retry (same job, same argv) skips the members already done. --fresh clears staging first,
  except what this same job staged (the retry case).
Commit: only after all members finished: committee.json is removed, the caches are moved into <ws>/cache/<member>/, then a new
committee.json is written. If the run fails or is stopped, the committee that was live before stays untouched and consistent.

Progress: `@@progress done total message` over all members (images x members); the member's own lines are echoed with a prefix.
The last line is `@@metrics {"members": {...}}`.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from hardsel import protocol as HP  # noqa: E402

COUNT = re.compile(r"predicted (\d+)/(\d+) images")
FILES = ("U_orig_ws.parquet", "U_orig_ws.parquet.images.txt")


def _rmtree_retry(d: Path, tries: int = 10) -> None:
    for i in range(tries):
        shutil.rmtree(d, ignore_errors=True)
        if not d.exists():
            return
        time.sleep(0.2 * (i + 1))
    print(f"warning: could not remove {d}; it is removed at the next run", file=sys.stderr)


def _write_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def _stamp(d: Path) -> dict | None:
    try:
        return json.loads((d / "stamp.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _run_member(m: dict, out: Path, k: int, n_members: int, n_img: int) -> tuple[int, dict | None, str]:
    """Run one member, echoing its lines; returns (exit code, its @@metrics, its last meaningful line)."""
    argv = [a.replace("{out}", str(out)) for a in m["argv"]]
    proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                            env={**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"})
    metrics, last = None, ""
    for raw in proc.stdout:
        line = raw.decode("utf-8", errors="replace").rstrip()
        ev = HP.parse(line)
        if ev is not None:  # the member's own events: keep its metrics and its error reason, re-emit nothing else
            if ev["type"] == "metrics":
                metrics = ev.get("data")
            elif ev["type"] == "error":
                last = ev.get("msg") or last
            continue
        print(f"[{m['key']}] {line}", flush=True)
        if line.strip():
            last = line.strip()
        c = COUNT.search(line)
        if c and n_img:
            done = min(int(c.group(1)), n_img)
            HP.progress(k * n_img + done, n_members * n_img, f"{m['label']} · {done}/{n_img} (model {k + 1} of {n_members})")
    return proc.wait(), metrics, last


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--job", default="")
    args = ap.parse_args(argv)
    ws = Path(args.workspace).resolve()
    plan = json.loads(args.plan)
    members = plan["members"]
    n_img = len((ws / "splits" / "U.txt").read_text(encoding="utf-8").split())
    nxt = ws / "cache" / "_next"

    if args.fresh and nxt.exists():  # start the committee over, but keep what this very job staged (out-of-memory retry)
        for d in nxt.iterdir():
            st = _stamp(d) if d.is_dir() else None
            if not (st and args.job and st.get("job") == args.job):
                shutil.rmtree(d, ignore_errors=True) if d.is_dir() else d.unlink(missing_ok=True)
    nxt.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    stats = {}
    for k, m in enumerate(members):
        out = nxt / m["key"]
        st = _stamp(out)
        if st and st.get("key") == plan["key"] and all((out / f).exists() for f in FILES):
            HP.progress((k + 1) * n_img, len(members) * n_img, f"{m['label']} kept from the unfinished run")
            print(f"[committee] {m['label']}: kept, it finished earlier in this same committee run (job {st.get('job')})", flush=True)
            stats[m["key"]] = {**(st.get("metrics") or {}), "kept": True}
            continue
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True)
        HP.progress(k * n_img, len(members) * n_img, f"{m['label']} starting (model {k + 1} of {len(members)})")
        print(f"[committee] {m['label']}: predicting {n_img} images (model {k + 1} of {len(members)})", flush=True)
        code, metrics, last = _run_member(m, out, k, len(members), n_img)
        if code != 0 or not all((out / f).exists() for f in FILES):
            # The runner looks for out-of-memory text in the log, so the member's own last line goes into the error.
            HP.error("oom" if "out of memory" in last.lower() else "internal", f"{m['label']} failed (exit code {code}): {last[:200]}")
            return code or 3
        _write_json(out / "stamp.json", {"key": plan["key"], "job": args.job, "metrics": metrics, "finished": time.time()})
        stats[m["key"]] = metrics or {}

    # commit: all members or none
    live = ws / "cache" / "committee.json"
    live.unlink(missing_ok=True)
    for m in members:
        dst = ws / "cache" / m["key"]
        dst.mkdir(parents=True, exist_ok=True)
        for f in FILES:
            os.replace(nxt / m["key"] / f, dst / f)
    _write_json(live, {"run": args.job, "key": plan["key"], "images": n_img, "members": stats, "seconds": round(time.time() - t0, 1),
                       "finished": time.strftime("%Y-%m-%d %H:%M:%S"), "migrated": False})
    _rmtree_retry(nxt)  # Windows: a file just written can stay locked for a moment (antivirus, indexer)
    HP.progress(len(members) * n_img, len(members) * n_img, f"committee done")
    devs = sorted({str(v.get("device")) for v in stats.values() if v.get("device")})
    peaks = [v["peak_vram_gb"] for v in stats.values() if v.get("peak_vram_gb") is not None]
    HP.metrics({"members": stats, "device": ", ".join(devs) or None, "peak_vram_gb": max(peaks) if peaks else None})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
