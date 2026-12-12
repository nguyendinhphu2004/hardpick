"""Deep device check for the webapp's "This computer" page (docs/DESKTOP_ARCHITECTURE.md section 3.1). No project data is read.

    .venvs/rfdetr/Scripts/python.exe scripts/59_probe_device.py

Prints one JSON line: the PyTorch build, whether CUDA and Apple MPS work (a tiny kernel actually runs), the device
hardsel.device picks, and a matrix-multiply speed on it (fp32, and fp16 on CUDA) as a rough "how fast is this machine".
"""
from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

def _matmul_tflops(torch, dev, dtype, n: int = 2048, reps: int = 10) -> float:
    a = torch.randn(n, n, device=dev, dtype=dtype)
    b = torch.randn(n, n, device=dev, dtype=dtype)
    for _ in range(2):
        a @ b
    sync = (lambda: torch.cuda.synchronize(dev)) if dev.type == "cuda" else (lambda: torch.mps.synchronize()) if dev.type == "mps" else (lambda: None)
    sync()
    t = time.perf_counter()
    for _ in range(reps):
        a @ b
    sync()
    return round(2 * n**3 * reps / (time.perf_counter() - t) / 1e12, 2)


def main(argv: list[str] | None = None) -> int:
    import torch

    from hardsel import device as DV

    out = {"python": platform.python_version(), "torch": torch.__version__, "torch_cuda": torch.version.cuda,
           "cuda": False, "cuda_error": "", "mps": False, "gpus": []}
    out["cuda_error"] = DV._cuda_works(torch, 0)
    out["cuda"] = not out["cuda_error"]
    out["mps"] = DV._mps_works(torch)
    if out["cuda"]:
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            out["gpus"].append({"index": i, "name": p.name, "vram_gb": round(p.total_memory / 2**30, 2), "compute": f"{p.major}.{p.minor}"})
        out["arch_list"] = torch.cuda.get_arch_list()
    dev = DV.pick("auto")
    out["picked"] = str(dev)
    out["cpu_threads"] = torch.get_num_threads()
    out["tflops_fp32"] = _matmul_tflops(torch, dev, torch.float32, n=1024 if dev.type == "cpu" else 2048, reps=3 if dev.type == "cpu" else 10)
    if dev.type == "cuda":
        out["tflops_fp16"] = _matmul_tflops(torch, dev, torch.float16)
        out["peak_vram_gb"] = DV.peak_vram_gb(dev)
    print(json.dumps(out), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
