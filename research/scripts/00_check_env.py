"""P0: check the current venv / machine and log everything to runs/<ts>_check_env_<venv>/.

Usage (one call per venv):
    .venvs/core/Scripts/python.exe        research/scripts/00_check_env.py --pytest
    .venvs/torchvision/Scripts/python.exe research/scripts/00_check_env.py --gpu-smoke
    .venvs/rfdetr/Scripts/python.exe      research/scripts/00_check_env.py --gpu-smoke
On Kaggle/Colab the same script records the cloud machine (HARDSEL_ENV is auto-detected).
"""
from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import shutil
import subprocess
import sys
import time
from pathlib import Path


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from hardsel.utils import RunContext, get_paths, project_root

    ap = argparse.ArgumentParser()
    ap.add_argument("--pytest", action="store_true", help="run the unit tests and log the output")
    ap.add_argument("--gpu-smoke", action="store_true", help="tiny CUDA + detector forward test")
    ap.add_argument("--kaggle", action="store_true", help="check Kaggle CLI authentication (no secrets logged)")
    args = ap.parse_args()

    venv = Path(sys.prefix).name
    with RunContext("check_env", config=vars(args), tag=venv) as run:
        paths = get_paths()
        root = project_root()
        checks: dict[str, object] = {"venv": venv, "packages": run.env["packages"]}

        # Disk & data presence
        free_gb = shutil.disk_usage(root).free / 2**30
        checks["disk_free_gb"] = round(free_gb, 1)
        img = paths["images"]
        checks["bdd_images_train"] = (img / "train").exists()
        checks["bdd_labels_det20"] = any(paths["data_raw"].rglob("det_train.json")) \
            if paths["data_raw"].exists() else False
        kdir = Path.home() / ".kaggle"
        checks["kaggle_token"] = (kdir / "kaggle.json").exists() or (kdir / "access_token").exists()
        if free_gb < 20:
            run.log.warning("less than 20 GB free on the project drive")

        # Framework imports available in this venv
        for mod in ("torch", "torchvision", "rfdetr", "transformers", "sklearn", "pycocotools"):
            try:
                m = importlib.import_module(mod)
                checks[f"import_{mod}"] = getattr(m, "__version__", "ok")
            except Exception as e:  # noqa: BLE001
                checks[f"import_{mod}"] = f"missing ({type(e).__name__})"
        # `import kaggle` authenticates on import, so only check that the CLI is installed.
        try:
            checks["kaggle_cli"] = importlib.metadata.version("kaggle")
        except importlib.metadata.PackageNotFoundError:
            checks["kaggle_cli"] = "missing"

        if args.gpu_smoke:
            checks.update(gpu_smoke(run.log))

        if args.kaggle:
            checks.update(kaggle_check(run.log))

        if args.pytest:
            t0 = time.time()
            res = subprocess.run([sys.executable, "-m", "pytest", "-rA"], cwd=root,
                                 capture_output=True, text=True)
            print(res.stdout[-6000:])
            print(res.stderr[-2000:])
            checks["pytest_returncode"] = res.returncode
            summary = [ln for ln in res.stdout.splitlines() if " passed" in ln or " failed" in ln]
            checks["pytest_summary"] = summary[-1].strip("= ") if summary else ""
            checks["pytest_seconds"] = round(time.time() - t0, 1)

        run.log_metrics(checks)
        run.main_metric = f"cuda={checks.get('cuda_ok', 'n/a')} pytest={checks.get('pytest_summary', 'n/a')}"
        if args.pytest and checks["pytest_returncode"] != 0:
            raise SystemExit("unit tests failed")


def kaggle_check(log) -> dict:
    """Run authenticated, read-only Kaggle CLI calls. Never prints or logs the token."""
    exe = Path(sys.executable).with_name("kaggle.exe" if sys.platform == "win32" else "kaggle")
    out: dict[str, object] = {}
    for name, cmd in {"datasets_mine": ["datasets", "list", "--mine"],
                      "kernels_mine": ["kernels", "list", "--mine"]}.items():
        res = subprocess.run([str(exe), *cmd], capture_output=True, text=True, timeout=120,
                             encoding="utf-8", errors="replace",
                             env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"})
        txt = (res.stdout + res.stderr).strip()
        print(f"$ kaggle {' '.join(cmd)}\n{txt[-1500:]}")
        out[f"kaggle_{name}_rc"] = res.returncode
    out["kaggle_auth_ok"] = all(v == 0 for k, v in out.items() if k.endswith("_rc"))
    if not out["kaggle_auth_ok"]:
        log.warning("Kaggle CLI authentication failed; see run.log")
    return out


def gpu_smoke(log) -> dict:
    out: dict[str, object] = {}
    try:
        import torch
    except ImportError:
        return {"cuda_ok": False, "gpu_note": "torch not installed in this venv"}
    out["cuda_ok"] = torch.cuda.is_available()
    if not out["cuda_ok"]:
        return out
    dev = torch.device("cuda")
    a = torch.randn(2048, 2048, device=dev)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(10):
        a = a @ a.T / 2048
    torch.cuda.synchronize()
    out["matmul_10x2048_ms"] = round((time.time() - t0) * 1000, 1)
    try:
        import torchvision

        # Architecture only (weights=None): no download. Real weights are fetched in P2.
        model = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(
            weights=None, weights_backbone=None, num_classes=11).to(dev).eval()
        torch.cuda.reset_peak_memory_stats()
        x = [torch.rand(3, 720, 1280, device=dev)]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            model(x)
            torch.cuda.synchronize()
            t0 = time.time()
            for _ in range(5):
                model(x)
            torch.cuda.synchronize()
        out["frcnn_v2_infer_720p_ms"] = round((time.time() - t0) * 200, 1)
        out["frcnn_v2_infer_peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    except Exception as e:  # noqa: BLE001
        log.warning("detector smoke test skipped: %r", e)
        out["frcnn_smoke_error"] = repr(e)
    return out


if __name__ == "__main__":
    main()
