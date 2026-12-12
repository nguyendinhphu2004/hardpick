"""Stand-ins for the RF-DETR trainer and evaluator: they write the same files the real scripts write, in a second."""
import json
import sys
import time
import zipfile
from pathlib import Path


def fake_train(ws: Path, arms: list[str], epochs: int, fail_after: int | None = None) -> None:
    for arm in arms:
        run = ws / "models" / arm / "run"
        run.mkdir(parents=True, exist_ok=True)
        done = max([int(f.stem.split("_")[1]) + 1 for f in run.glob("checkpoint_*.ckpt")] or [0])
        for ep in range(done, epochs):
            if fail_after is not None and ep >= fail_after:
                print("simulated stop", flush=True)
                sys.exit(5)
            with zipfile.ZipFile(run / f"checkpoint_{ep}.ckpt", "w") as z:
                z.writestr("data.pkl", "x")
            print(f"@@progress {ep + 1} {epochs} {arm}", flush=True)
        n = max([int(f.stem.split("_")[1]) + 1 for f in run.glob("checkpoint_*.ckpt")] or [0])
        (ws / "models" / arm / "state.json").write_text(json.dumps({"arm": arm, "epochs_done": n, "n_train": 5, "train_s": 1.0, "peak_vram_gb": 1.5, "batch": 2, "grad_accum": 4,
                                                                    "resolution": 576, "updated": time.time()}), encoding="utf-8")
        (run / "checkpoint_best_ema.pth").write_bytes(b"w")


def fake_eval(ws: Path, arms: list[str]) -> None:
    out = {"n_test_images": 3, "n_test_boxes": 9, "time": time.time(), "arms": {}}
    for k, arm in enumerate(arms):
        st = json.loads((ws / "models" / arm / "state.json").read_text())
        out["arms"][arm] = {"mAP": 0.1 + 0.05 * k, "AP50": 0.2, "AP75": 0.1, "epochs": st["epochs_done"], "n_train": 5, "per_class": {"car": 0.3}}
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from hardsel.tasks.labels import compare  # the real script's comparison
    out.update(compare(out["arms"]))
    (ws / "evaluation").mkdir(exist_ok=True)
    (ws / "evaluation" / "results.json").write_text(json.dumps(out), encoding="utf-8")
