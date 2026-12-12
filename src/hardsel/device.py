"""The one place that decides which device a job runs on (docs/DESKTOP_ARCHITECTURE.md section 3.3).

No other module may write "cuda": adapters and scripts call `pick()` and the helpers below. The choice comes from the
environment variable HARDPICK_DEVICE, which the webapp sets from the machine profile:

    auto (default)  CUDA if a working NVIDIA GPU is found, else Apple MPS, else CPU
    cuda | cuda:N   that NVIDIA GPU; falls back to CPU with a warning if it does not work
    mps             Apple GPU; falls back to CPU if missing
    cpu             always CPU

Mixed precision (AMP) is used only on CUDA: MPS fp16 autocast is not reliable for these detectors, and CPU gains nothing.
torch is imported lazily so that importing this module stays cheap.
"""
from __future__ import annotations

import contextlib
import logging
import os
from typing import Any

log = logging.getLogger(__name__)
ENV = "HARDPICK_DEVICE"
_cache: dict[str, Any] = {}


def _torch():
    import torch
    return torch


def _cuda_works(torch, index: int) -> str:
    """'' if a tiny kernel runs on GPU `index`, else why not (old driver, unsupported architecture, ...)."""
    try:
        if not torch.cuda.is_available():
            return "CUDA is not available in this PyTorch build or driver"
        if index >= torch.cuda.device_count():
            return f"there is no GPU number {index}"
        x = torch.ones(8, device=f"cuda:{index}")
        float((x * 2).sum().item())
        return ""
    except Exception as e:  # noqa: BLE001 - any failure means "do not use this GPU"
        return f"{type(e).__name__}: {e}"


def _mps_works(torch) -> bool:
    try:
        return bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    except Exception:  # noqa: BLE001
        return False


def pick(prefer: str | None = None):
    """The torch.device to use. `prefer` overrides HARDPICK_DEVICE. Cached per preference."""
    want = (prefer or os.environ.get(ENV) or "auto").strip().lower()
    if want in _cache:
        return _cache[want]
    torch = _torch()
    dev = None
    if want == "cpu":
        dev = torch.device("cpu")
    elif want.startswith("cuda"):
        idx = int(want.split(":")[1]) if ":" in want else 0
        why = _cuda_works(torch, idx)
        if why:
            log.warning("GPU cuda:%d asked for but not usable (%s); running on CPU", idx, why)
        dev = torch.device("cpu") if why else torch.device(f"cuda:{idx}")
    elif want == "mps":
        dev = torch.device("mps") if _mps_works(torch) else torch.device("cpu")
    else:
        if want != "auto":
            log.warning("unknown %s=%r; using auto", ENV, want)
        dev = torch.device("cuda:0") if not _cuda_works(torch, 0) else torch.device("mps") if _mps_works(torch) else torch.device("cpu")
    _cache[want] = dev
    return dev


def is_cuda(dev) -> bool:
    return getattr(dev, "type", str(dev)) == "cuda"


def amp_ok(dev, wanted: bool = True) -> bool:
    """Mixed precision only on CUDA."""
    return bool(wanted) and is_cuda(dev)


def autocast(dev, enabled: bool = True, dtype=None):
    """torch.autocast on CUDA when enabled; a no-op context elsewhere."""
    if not amp_ok(dev, enabled):
        return contextlib.nullcontext()
    torch = _torch()
    return torch.autocast("cuda", dtype=dtype) if dtype is not None else torch.autocast("cuda")


def no_autocast(dev):
    """Turn autocast off inside an autocast block (for example a loss that must run in fp32); a no-op off CUDA."""
    if not is_cuda(dev):
        return contextlib.nullcontext()
    return _torch().autocast("cuda", enabled=False)


def grad_scaler(dev, enabled: bool = True):
    torch = _torch()
    return torch.amp.GradScaler("cuda", enabled=amp_ok(dev, enabled))


def pin_memory(dev) -> bool:
    return is_cuda(dev)


def synchronize(dev) -> None:
    if is_cuda(dev):
        _torch().cuda.synchronize(dev)
    elif getattr(dev, "type", "") == "mps":
        _torch().mps.synchronize()


def reset_peak(dev) -> None:
    if is_cuda(dev):
        _torch().cuda.reset_peak_memory_stats(dev)


def peak_vram_gb(dev) -> float | None:
    if is_cuda(dev):
        return round(_torch().cuda.max_memory_allocated(dev) / 2**30, 2)
    return None


def empty_cache(dev) -> None:
    if is_cuda(dev):
        _torch().cuda.empty_cache()
    elif getattr(dev, "type", "") == "mps":
        _torch().mps.empty_cache()


def describe(dev) -> dict:
    """What a run log or stage manifest should record about the device."""
    torch = _torch()
    d = {"kind": dev.type, "torch": torch.__version__, "torch_cuda": torch.version.cuda}
    if is_cuda(dev):
        p = torch.cuda.get_device_properties(dev)
        d.update(name=p.name, vram_gb=round(p.total_memory / 2**30, 2), compute=f"{p.major}.{p.minor}")
    return d
