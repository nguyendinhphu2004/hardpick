"""Make the lockfile of one runtime: every package pinned to one version, with the SHA-256 of each allowed file.

    python scripts/61_lock_runtime.py --id ml-cu126          (or core, ml-cpu; --all for every runtime)

Reads configs/runtimes.json and envs/runtime/<kind>.in, writes envs/lock/runtime-<id>.txt. Needs the network: uv reads the package
indexes (PyPI, download.pytorch.org) to resolve versions and hashes. Nothing is installed. Commit the lockfile: the installer
(scripts/60_install_runtime.py) installs exactly what it lists, with --require-hashes.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PLATFORM = {"win32": "x86_64-pc-windows-msvc", "linux": "x86_64-unknown-linux-gnu", "darwin": "aarch64-apple-darwin"}


def lock(rid: str, cfg: dict, uv: str, platform: str) -> int:
    spec = cfg["runtimes"][rid]
    out = REPO / spec["lock"]
    out.parent.mkdir(parents=True, exist_ok=True)
    argv = [uv, "pip", "compile", str(REPO / spec["input"]), "--generate-hashes", "--python-version", cfg["python"],
            "--python-platform", platform, "--index-url", spec["index"], "-o", str(out),
            "--custom-compile-command", f"python scripts/61_lock_runtime.py --id {rid}"]
    if spec.get("extra_index"):
        argv += ["--extra-index-url", spec["extra_index"], "--index-strategy", "unsafe-best-match"]
    print(" ".join(argv), flush=True)
    return subprocess.call(argv)


def main() -> int:
    cfg = json.loads((REPO / "configs" / "runtimes.json").read_text(encoding="utf-8"))
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--id", choices=sorted(cfg["runtimes"]))
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--platform", default=PLATFORM.get(sys.platform, "x86_64-pc-windows-msvc"))
    ap.add_argument("--uv", default=shutil.which("uv") or "uv")
    args = ap.parse_args()
    ids = sorted(cfg["runtimes"]) if args.all else [args.id]
    if ids == [None]:
        ap.error("give --id or --all")
    return max(lock(r, cfg, args.uv, args.platform) for r in ids)


if __name__ == "__main__":
    sys.exit(main())
