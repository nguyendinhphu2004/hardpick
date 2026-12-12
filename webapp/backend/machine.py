"""This computer: what hardware it has, which device jobs run on, and why (docs/DESKTOP_ARCHITECTURE.md section 3).

Two probes, both outside the webapp process:
  light  no torch, under 2 s: NVIDIA GPUs through nvidia-smi, CPU, RAM, free disk, OS. Runs when asked and at start.
  deep   in the ML runtime (scripts/59_probe_device.py): PyTorch build, CUDA/MPS available, a tiny kernel on the device,
         a matrix-multiply speed. Run from the "This computer" page.
Results live in <data>/machine/hardware.json; the user's choices in <data>/machine/settings.json. Neither is ever written
into a project, so a project stays portable between machines.

<data> is HARDPICK_DATA, or the platform's per-user app-data folder (Windows %LOCALAPPDATA%\\HardPick).
The decision rules and thresholds are in compat.json next to this file, not in code.
"""
from __future__ import annotations

import ctypes
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

BACKEND = Path(__file__).resolve().parent
REPO = BACKEND.parents[1]
SCHEMA = 1
COMPAT = json.loads((BACKEND / "compat.json").read_text(encoding="utf-8"))
_LOCK = threading.Lock()


def data_dir() -> Path:
    env = os.environ.get("HARDPICK_DATA")
    if env:
        return Path(env)
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "HardPick"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "HardPick"
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "hardpick"


def _mdir() -> Path:
    d = data_dir() / "machine"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _write(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _read(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


# ---------------------------------------------------------------------------------------------- light probe
def _ram_gb() -> tuple[float | None, float | None]:
    """(total, available) in GB without psutil."""
    try:
        if sys.platform == "win32":
            class MS(ctypes.Structure):
                _fields_ = [("len", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong), ("avail", ctypes.c_ulonglong),
                            ("tp", ctypes.c_ulonglong), ("ap", ctypes.c_ulonglong), ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong),
                            ("ae", ctypes.c_ulonglong)]
            m = MS()
            m.len = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return round(m.total / 2**30, 1), round(m.avail / 2**30, 1)
        if sys.platform.startswith("linux"):
            info = dict(l.split(":", 1) for l in Path("/proc/meminfo").read_text().splitlines() if ":" in l)
            kb = lambda k: int(info[k].split()[0])  # noqa: E731
            return round(kb("MemTotal") / 2**20, 1), round(kb("MemAvailable") / 2**20, 1)
        if sys.platform == "darwin":
            total = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=5).stdout)
            return round(total / 2**30, 1), None
    except Exception:  # noqa: BLE001 - unknown RAM is shown as unknown, never an error
        pass
    return None, None


def _nvidia() -> tuple[list[dict], str]:
    """GPUs from nvidia-smi, and '' or why none could be read."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return [], "nvidia-smi not found (no NVIDIA driver installed)"
    try:
        r = subprocess.run([exe, "--query-gpu=index,name,memory.total,memory.used,driver_version,compute_cap", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10, creationflags=0x08000000 if os.name == "nt" else 0)
    except (OSError, subprocess.TimeoutExpired) as e:
        return [], f"nvidia-smi did not answer ({type(e).__name__})"
    if r.returncode:
        return [], (r.stderr or r.stdout).strip()[:200] or f"nvidia-smi exit code {r.returncode}"
    gpus = []
    for line in r.stdout.strip().splitlines():
        f = [x.strip() for x in line.split(",")]
        if len(f) < 6:
            continue
        num = lambda x: float(x) if x.replace(".", "", 1).isdigit() else None  # noqa: E731
        gpus.append({"vendor": "nvidia", "index": int(f[0]), "name": f[1], "vram_gb": round(num(f[2]) / 1024, 1) if num(f[2]) else None,
                     "vram_used_gb": round(num(f[3]) / 1024, 1) if num(f[3]) else None, "driver": f[4], "compute": f[5]})
    return gpus, ""


def light_probe(disk_paths: list[Path] | None = None) -> dict:
    gpus, why = _nvidia()
    total, avail = _ram_gb()
    home = str(Path.home())
    disks = []
    for p in disk_paths or []:
        try:
            u = shutil.disk_usage(p)
            disks.append({"path": str(p), "free_gb": round(u.free / 2**30, 1), "total_gb": round(u.total / 2**30, 1)})
        except OSError:
            pass
    return {"probed_at": time.time(), "os": {"name": platform.system(), "version": platform.version(), "release": platform.release(),
                                              "machine": platform.machine(), "non_ascii_home": not home.isascii()},
            "cpu": {"model": platform.processor() or platform.machine(), "cores": os.cpu_count()},
            "ram_gb": total, "ram_free_gb": avail, "gpus": gpus, "gpu_note": why, "disks": disks,
            "apple_silicon": sys.platform == "darwin" and platform.machine() == "arm64"}


# ---------------------------------------------------------------------------------------------- deep probe
def ml_python() -> Path:
    """Python of the ML runtime used for the deep probe (the one that trains; it has torch)."""
    import runtimes  # imports this module: loaded late
    py, which = runtimes.python_for(COMPAT["probe_runtime"])
    return Path(py) if which != "app" else REPO / ".venvs" / "_no_ml_runtime" / "python"  # the app's own Python has no torch


def deep_probe(timeout: float = 180) -> dict:
    exe = ml_python()
    if not exe.exists():
        return {"ok": False, "error": "The ML runtime is not installed (Settings, Computer, Runtimes).", "ran_at": time.time()}
    import runtimes as RT  # imports this module: loaded late
    env = {**os.environ, **RT.worker_env(), "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "HARDPICK_DEVICE": "auto"}
    try:
        r = subprocess.run([str(exe), "-m", "hardsel.worker", "probe"], capture_output=True, text=True, timeout=timeout, env=env,
                           cwd=REPO, encoding="utf-8", errors="replace", creationflags=0x08000000 if os.name == "nt" else 0)
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"The check did not finish in {timeout:.0f} s.", "ran_at": time.time()}
    line = next((l for l in reversed(r.stdout.splitlines()) if l.startswith("{")), None)
    if r.returncode or not line:
        last = next((l for l in reversed((r.stderr or r.stdout).splitlines()) if l.strip()), f"exit code {r.returncode}")
        return {"ok": False, "error": last.strip()[:300], "ran_at": time.time()}
    out = json.loads(line)
    out.update(ok=True, ran_at=time.time())
    return out


# ---------------------------------------------------------------------------------------------- decision
DEFAULT_SETTINGS = {"schema_version": SCHEMA, "device": "auto", "allow_cpu_training": False}


def settings() -> dict:
    s = _read(_mdir() / "settings.json") or {}
    return {**DEFAULT_SETTINGS, **{k: v for k, v in s.items() if k in DEFAULT_SETTINGS}}


def save_settings(patch: dict) -> dict:
    s = settings()
    if "device" in patch:
        d = str(patch["device"]).lower()
        if d not in ("auto", "cpu") and not (d.startswith("cuda") and (d == "cuda" or d[5:].isdigit())) and d != "mps":
            raise ValueError("device must be auto, cpu, mps, cuda or cuda:N")
        s["device"] = d
    if "allow_cpu_training" in patch:
        s["allow_cpu_training"] = bool(patch["allow_cpu_training"])
    with _LOCK:
        _write(_mdir() / "settings.json", s)
    return s


def _ver(v: str) -> tuple:
    try:
        return tuple(int(x) for x in v.split(".")[:2])
    except ValueError:
        return (0,)


def decide(hw: dict, deep: dict | None, st: dict) -> dict:
    """Which device jobs use, whether training is allowed, and the reasons in plain words (docs section 3.2)."""
    c = COMPAT
    reasons, warnings = [], []
    gpus = hw.get("gpus") or []
    gpu = gpus[0] if gpus else None
    torch_cuda = bool(deep and deep.get("ok") and deep.get("cuda"))
    torch_mps = bool(deep and deep.get("ok") and deep.get("mps"))
    usable_gpu = False
    if gpu:
        if _ver(gpu.get("compute") or "0") < _ver(c["min_compute"]):
            reasons.append(f"{gpu['name']} (compute {gpu['compute']}) is older than this PyTorch build supports ({c['min_compute']}+).")
        elif (gpu.get("vram_gb") or 0) < c["min_vram_gb"]:
            reasons.append(f"{gpu['name']} has {gpu['vram_gb']} GB of video memory; at least {c['min_vram_gb']} GB is needed.")
        elif deep and deep.get("ok") and not torch_cuda:
            reasons.append(f"The GPU is there but PyTorch cannot use it: {deep.get('cuda_error') or 'CUDA not available'}. "
                           "Updating the NVIDIA driver usually fixes this.")
        else:
            usable_gpu = True
            if not deep:
                warnings.append("Not checked with PyTorch yet: press “Check with PyTorch”.")
    elif hw.get("apple_silicon"):
        pass
    else:
        reasons.append(hw.get("gpu_note") or "No NVIDIA GPU found.")
    want = st["device"]
    if want == "cpu":
        device, how = "cpu", "You chose to run on the processor."
    elif want == "mps":
        device, how = ("mps", "Apple GPU, as you chose.") if torch_mps else ("cpu", "Apple GPU chosen but not available; using the processor.")
    elif want.startswith("cuda"):
        device, how = (want if want != "cuda" else "cuda:0", "NVIDIA GPU, as you chose.") if usable_gpu else ("cpu", "GPU chosen but not usable; using the processor.")
    elif usable_gpu:
        device, how = "cuda:0", f"{gpu['name']}, picked automatically."
    elif torch_mps:
        device, how = "mps", "Apple GPU, picked automatically."
    else:
        device, how = "cpu", "No usable GPU, so jobs run on the processor."
    vram = (gpu or {}).get("vram_gb") or 0
    if device.startswith("cuda"):
        train_ok, train_why = (vram >= c["train_min_vram_gb"]), ""
        if not train_ok:
            train_why = f"Training needs about {c['train_min_vram_gb']} GB of video memory; this GPU has {vram} GB."
        elif vram < c["train_comfort_vram_gb"]:
            warnings.append(f"{vram} GB of video memory is enough for small batches only; training is slower than on a bigger GPU.")
    elif device == "mps":
        train_ok, train_why = False, "Training on the Apple GPU is not supported yet."
    else:
        train_ok = st["allow_cpu_training"]
        train_why = "" if train_ok else "Training RF-DETR on the processor takes hours even for a small list. Allow it on the This computer page if you still want to."
    if (hw.get("ram_gb") or 99) < c["min_ram_gb"]:
        warnings.append(f"{hw['ram_gb']} GB of RAM is below the {c['min_ram_gb']} GB HardPick is tested with; large folders may fail.")
    if hw.get("os", {}).get("non_ascii_home"):
        warnings.append("Your user folder name has accented letters; HardPick handles them, but report any path error you see.")
    return {"device": device, "how": how, "train_allowed": train_ok, "train_why": train_why, "reasons": reasons, "warnings": warnings}


def snapshot(disk_paths: list[Path] | None = None, refresh: bool = False) -> dict:
    """hardware.json: the last probes plus the decision. A light probe is re-run when asked or when older than an hour."""
    path = _mdir() / "hardware.json"
    hw = _read(path) or {}
    if refresh or not hw.get("light") or time.time() - hw["light"].get("probed_at", 0) > 3600:
        hw["light"] = light_probe(disk_paths)
    hw["schema_version"] = SCHEMA
    hw["decision"] = decide(hw["light"], hw.get("deep"), settings())
    with _LOCK:
        _write(path, hw)
    return {**hw, "settings": settings(), "data_dir": str(data_dir()), "models": model_status()}


def model_status() -> list[dict]:
    """The weight catalog (configs/models/catalog.json) and what is on this computer, checked by SHA-256."""
    if str(REPO / "src") not in sys.path:
        sys.path.insert(0, str(REPO / "src"))
    from hardsel import model_store  # stdlib only: safe in the webapp process
    try:
        return model_store.status()
    except OSError:
        return []


def run_deep(disk_paths: list[Path] | None = None) -> dict:
    path = _mdir() / "hardware.json"
    deep = deep_probe()
    with _LOCK:
        hw = _read(path) or {}
        hw["deep"] = deep
        _write(path, hw)
    return snapshot(disk_paths, refresh=True)


def job_env() -> dict:
    """Environment every pipeline job gets: the device to use and UTF-8 everywhere (paths with accents)."""
    hw = _read(_mdir() / "hardware.json") or {}
    dec = hw.get("decision") or decide(hw.get("light") or light_probe(), hw.get("deep"), settings())
    return {"HARDPICK_DEVICE": dec["device"], "PYTHONUTF8": "1"}


def train_block() -> str:
    """'' when training may run on this machine, else why not."""
    hw = _read(_mdir() / "hardware.json") or {}
    if not hw.get("light"):
        return ""  # never probed: do not block (the snapshot is taken when the app starts)
    dec = decide(hw["light"], hw.get("deep"), settings())
    return "" if dec["train_allowed"] else dec["train_why"]
