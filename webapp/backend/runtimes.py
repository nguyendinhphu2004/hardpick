"""Python runtimes the jobs run in (docs/DESKTOP_ARCHITECTURE.md 2.2-2.3).

Two runtimes replace the six development venvs: `core` (the app and the CPU steps, no torch) and one `ml` runtime picked for this
computer (`ml-cu126` with an NVIDIA GPU, else `ml-cpu`). They are installed into <data>/runtimes/<id> from a lockfile with hashes
(scripts/60_install_runtime.py) and used only once the installer has checked them (runtime.json says verified).

Until a runtime is verified the pipeline keeps using the old .venvs/<role>, so nothing changes on a development machine that has
not installed the new runtimes. configs/runtimes.json holds the runtimes and which role uses which kind.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import machine as M

BACKEND = Path(__file__).resolve().parent
REPO = BACKEND.parents[1]
CONFIG = REPO / "configs" / "runtimes.json"
SCHEMA = 1


def config() -> dict:
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def root() -> Path:
    """Where runtimes are installed: HARDPICK_RUNTIMES, else <data>/runtimes (outside the install folder, so updates keep them)."""
    return Path(os.environ.get("HARDPICK_RUNTIMES") or (M.data_dir() / "runtimes"))


def exe_of(folder: Path) -> Path:
    return folder / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def _sha(f: Path) -> str | None:
    return hashlib.sha256(f.read_bytes()).hexdigest() if f.is_file() else None


def read(rid: str) -> dict | None:
    try:
        return json.loads((root() / rid / "runtime.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def state(rid: str) -> dict:
    """One runtime as the app sees it: not_installed, partial (an install stopped half way), verified, or outdated (verified, but
    the lockfile changed since: still usable, an update is offered)."""
    spec = config()["runtimes"][rid]
    folder, info = root() / rid, read(rid)
    lock = REPO / spec["lock"]
    lock_sha = _sha(lock)
    if info and info.get("verified") and exe_of(folder).exists():
        st = "outdated" if lock_sha and info.get("lock_sha256") != lock_sha else "verified"
    elif folder.exists():
        st = "partial"
    else:
        st = "not_installed"
    return {"id": rid, "kind": spec["kind"], "label": spec["label"], "accelerator": spec.get("accelerator"), "size_gb": spec.get("size_gb"),
            "state": st, "path": str(folder), "lock": spec["lock"], "lock_ready": lock_sha is not None,
            "info": info if info and info.get("verified") else None}


def usable(rid: str) -> bool:
    return state(rid)["state"] in ("verified", "outdated")


def preferred_ml() -> str:
    """The ml runtime this computer should have: the CUDA one when jobs run on an NVIDIA GPU, else the CPU one."""
    hw = M.snapshot()
    dev = hw["decision"]["device"]
    return "ml-cu126" if dev.startswith("cuda") else "ml-cpu"


def worker_env() -> dict:
    """What every job needs, whatever runtime it runs in: the app's package on the path, and where its resources are
    (configs/, third_party/: hardsel.utils.paths.project_root). Both point into the app's install folder, not a repository."""
    src = str(REPO / "src")
    old = os.environ.get("PYTHONPATH")
    return {"PYTHONPATH": src + (os.pathsep + old if old else ""), "HARDSEL_ROOT": str(REPO)}


def python_for(role: str) -> tuple[str, str]:
    """(python, which runtime) for a pipeline role such as "torchvision" or "rfdetr".
    Order: the preferred runtime if verified, then the old development venv, then any other verified runtime of that kind."""
    cfg = config()
    kind = cfg["roles"].get(role, "ml")
    if kind == "ml":
        pref = preferred_ml()
        order = [pref] + [r for r, s in cfg["runtimes"].items() if s["kind"] == "ml" and r != pref]
    else:
        order = [r for r, s in cfg["runtimes"].items() if s["kind"] == kind]
    if usable(order[0]):
        return str(exe_of(root() / order[0])), order[0]
    legacy = exe_of(REPO / ".venvs" / role)
    if legacy.exists():
        return str(legacy), f"dev venv {role}"
    for rid in order[1:]:
        if usable(rid):
            return str(exe_of(root() / rid)), rid
    return sys.executable, "app"


def which(python: str) -> str:
    """Which runtime a python path belongs to, for the job's manifest."""
    py = Path(python).resolve()
    for rid in config()["runtimes"]:
        if exe_of(root() / rid).resolve() == py:
            return rid
    if py.parent.parent.parent.resolve() == (REPO / ".venvs").resolve():
        return f"dev venv {py.parent.parent.name}"
    return "app"


def uv_path() -> str | None:
    """uv installs the runtimes. HARDPICK_UV, else a uv next to the app (the desktop build ships one), else the one on PATH."""
    if os.environ.get("HARDPICK_UV"):
        return os.environ["HARDPICK_UV"]
    here = REPO / ("uv.exe" if sys.platform == "win32" else "uv")
    return str(here) if here.exists() else shutil.which("uv")


def status() -> dict:
    cfg = config()
    pref = preferred_ml()
    roles = {}
    for role in cfg["roles"]:
        _, used = python_for(role)
        roles[role] = used
    return {"schema_version": SCHEMA, "root": str(root()), "uv": uv_path(), "preferred_ml": pref,
            "runtimes": [state(r) for r in cfg["runtimes"]], "roles": roles}


def install_argv(rid: str) -> list[str]:
    """The installer job: it runs in the app's own Python (stdlib only) and drives uv."""
    spec = config()["runtimes"][rid]
    uv = uv_path()
    if not uv:
        raise RuntimeError("uv was not found, so runtimes cannot be installed. Install uv or set HARDPICK_UV.")
    if not (REPO / spec["lock"]).is_file():
        raise RuntimeError(f"The lockfile {spec['lock']} has not been made yet (scripts/lock_runtimes.py --id {rid}).")
    argv = [sys.executable, "-u", "-m", "hardsel.worker", "install-runtime", "--id", rid, "--dest", str(root() / rid),
            "--lock", str(REPO / spec["lock"]), "--kind", spec["kind"], "--index", spec["index"], "--python", config()["python"],
            "--check", spec.get("check", ""), "--uv", uv, "--repo", str(REPO)]
    if spec.get("extra_index"):
        argv += ["--extra-index", spec["extra_index"]]
    return argv
