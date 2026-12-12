"""Install one runtime from its lockfile (docs/DESKTOP_ARCHITECTURE.md 2.2). Runs in the app's Python, standard library only.

    python scripts/60_install_runtime.py --id ml-cu126 --dest <data>/runtimes/ml-cu126 --lock envs/lock/runtime-ml-cu126.txt \
        --kind ml --index https://download.pytorch.org/whl/cu126 --extra-index https://pypi.org/simple --python 3.12 \
        --check probe --uv uv --repo .

Steps, each safe to repeat, so a run that was stopped (closed app, lost network) is resumed by running it again:
  1. runtime.json is written first with verified: false; the app never uses an unverified runtime.
  2. uv makes the environment (kept if it is already there).
  3. uv pip sync installs exactly the lockfile, every file checked against its hash (--require-hashes). Downloads land in uv's
     cache, so a second run only fetches what is missing.
  4. the repository's own code (src/, third_party/YOLOX) is put on the runtime's path with a .pth file, not installed.
  5. the runtime checks itself: the ml kind runs the device probe (torch, CUDA, a small matrix product), core imports its packages.
  6. runtime.json is rewritten with verified: true, the lockfile's hash and what the check found.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from hardsel import protocol as HP  # noqa: E402

STEPS = 5


def _exe(dest: Path) -> Path:
    return dest / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def _write(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def _run(argv: list[str], step: int, what: str) -> str:
    """Run one command, pass uv's own lines on as progress messages, return its output; raise with its last line on failure."""
    HP.progress(step - 1, STEPS, what)
    flags = 0x08000000 if os.name == "nt" else 0
    p = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", creationflags=flags,
                         env={**os.environ, "PYTHONUTF8": "1", "UV_NO_PROGRESS": "1"})
    out = []
    for line in p.stdout:
        line = line.rstrip()
        if not line:
            continue
        out.append(line)
        print(line, flush=True)
        m = re.match(r"\s*(Resolved|Prepared|Installed|Uninstalled|Downloading|Audited)\b(.*)", line)
        if m:
            HP.progress(step - 1, STEPS, f"{what}: {m.group(1)}{m.group(2)}"[:160])
    code = p.wait()
    if code:
        raise RuntimeError(next((l for l in reversed(out) if l.strip()), f"exit code {code}"))
    return "\n".join(out)


def _error_code(msg: str) -> str:
    low = msg.lower()
    if "no space" in low or "disk full" in low or "os error 112" in low:
        return "disk_full"
    if "hash mismatch" in low or "hashes" in low:
        return "bad_input"
    if any(k in low for k in ("network", "connect", "dns", "timed out", "offline", "failed to fetch", "certificate")):
        return "network"
    return "internal"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--id", required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--lock", required=True)
    ap.add_argument("--kind", choices=("core", "ml"), required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--extra-index", default="")
    ap.add_argument("--python", default="3.12")
    ap.add_argument("--check", default="")
    ap.add_argument("--uv", default="uv")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--job", default="")
    args = ap.parse_args(argv)
    dest, lock, repo = Path(args.dest), Path(args.lock), Path(args.repo)
    uv = [sys.executable, args.uv] if args.uv.endswith(".py") else [args.uv]  # a .py stands in for uv in the tests
    t0 = time.time()
    try:
        lock_sha = hashlib.sha256(lock.read_bytes()).hexdigest()
    except OSError:
        HP.error("missing_input", f"The lockfile {lock} is missing.")
        return 2
    if "--hash=" not in lock.read_text(encoding="utf-8"):
        HP.error("bad_input", f"{lock.name} has no hashes; make it with scripts/lock_runtimes.py.")
        return 2
    free = shutil.disk_usage(dest.parent if dest.parent.exists() else dest.anchor).free / 1e9
    dest.mkdir(parents=True, exist_ok=True)
    info = {"schema_version": 1, "id": args.id, "kind": args.kind, "verified": False, "state": "installing", "lock": lock.name,
            "lock_sha256": lock_sha, "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "job": args.job, "free_gb_at_start": round(free, 1)}
    _write(dest / "runtime.json", info)
    try:
        if not _exe(dest).exists():
            _run([*uv, "venv", str(dest), "--python", args.python, "--allow-existing"], 1, "Making the environment")
        else:
            HP.progress(1, STEPS, "The environment is already there")
        sync = [*uv, "pip", "sync", str(lock), "--python", str(_exe(dest)), "--require-hashes", "--index-url", args.index]
        if args.extra_index:
            sync += ["--extra-index-url", args.extra_index, "--index-strategy", "unsafe-best-match"]
        _run(sync, 2, "Installing packages")
        HP.progress(3, STEPS, "Linking the app's own code")
        site = Path(subprocess.check_output([str(_exe(dest)), "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
                                            text=True, encoding="utf-8").strip())
        paths = [repo / "src"] + ([repo / "third_party" / "YOLOX"] if args.kind == "ml" else [])
        (site / "hardpick_app.pth").write_text("\n".join(str(p) for p in paths) + "\n", encoding="utf-8")
        HP.progress(4, STEPS, "Checking the runtime")
        found: dict = {}
        if args.check == "probe":
            out = subprocess.run([str(_exe(dest)), str(repo / "scripts" / "59_probe_device.py")], capture_output=True, text=True,
                                 encoding="utf-8", errors="replace", env={**os.environ, "PYTHONUTF8": "1", "HARDPICK_DEVICE": "auto"})
            line = next((l for l in reversed(out.stdout.splitlines()) if l.startswith("{")), None)
            if out.returncode or not line:
                raise RuntimeError("The check failed: " + (out.stderr.strip().splitlines() or [f"exit code {out.returncode}"])[-1])
            probe = json.loads(line)
            found = {"torch": probe.get("torch"), "torch_cuda": probe.get("torch_cuda"), "cuda": probe.get("cuda"), "picked": probe.get("picked")}
        elif args.check:
            subprocess.run([str(_exe(dest)), "-c", args.check], check=True, capture_output=True, text=True)
        ver = subprocess.check_output([str(_exe(dest)), "-c", "import platform; print(platform.python_version())"], text=True).strip()
    except Exception as e:  # noqa: BLE001 - every failure leaves an unverified runtime and a reason; running again resumes
        msg = str(e) or e.__class__.__name__
        _write(dest / "runtime.json", {**info, "state": "failed", "error": msg[:500]})
        HP.error(_error_code(msg), msg[:300])
        return 1
    _write(dest / "runtime.json", {**info, "state": "verified", "verified": True, "python": ver, **found,
                                   "installed_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "seconds": round(time.time() - t0, 1)})
    HP.progress(STEPS, STEPS, "Runtime ready")
    HP.metrics({"runtime": args.id, "python": ver, **found})
    return 0


if __name__ == "__main__":
    sys.exit(main())
