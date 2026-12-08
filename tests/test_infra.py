import json

import numpy as np

from hardsel.data import PredictionCache
from hardsel.utils import RunContext, load_config


def test_cache_roundtrip_keeps_empty_images(tmp_path):
    recs = [
        {"image_id": "a", "boxes": np.array([[1, 2, 3, 4]], np.float32), "scores": np.array([0.7]),
         "labels": np.array([3]), "probs": np.eye(10)[[3]] * 0.7},
        {"image_id": "b", "boxes": np.zeros((0, 4)), "scores": np.zeros(0), "labels": np.zeros(0)},
        {"image_id": "c", "boxes": np.array([[5, 5, 5, 9]], np.float32), "scores": np.array([0.9]),
         "labels": np.array([1]), "probs": np.eye(10)[[1]]},   # degenerate -> dropped
    ]
    c = PredictionCache.from_records(recs, {"member": "m", "score_type": "sigmoid"}, ["a", "b", "c"])
    c.write(tmp_path / "x.parquet")
    r = PredictionCache.read(tmp_path / "x.parquet")
    assert r.meta["member"] == "m" and r.meta["n_images"] == 3 and r.meta["n_degenerate_dropped"] == 1
    by = r.by_image()
    assert set(by) == {"a", "b", "c"} and len(by["b"]) == 0 and len(by["c"]) == 0
    assert by["a"].boxes.dtype == np.float32 and abs(by["a"].probs[0, 3] - 0.7) < 1e-3


def test_run_context_writes_everything(tmp_path):
    with RunContext("unit", config={"x": 1}, tag="t", seed=1, runs_dir=tmp_path) as run:
        print("hello from print")
        run.log_metrics({"m": 2.0})
        run.main_metric = "m=2"
    d = run.dir
    for f in ("config.yaml", "env.json", "run.log", "metrics.json", "summary.json"):
        assert (d / f).exists(), f
    log = (d / "run.log").read_text(encoding="utf-8")
    assert "hello from print" in log and "metrics" in log
    assert json.loads((d / "summary.json").read_text())["status"] == "ok"
    assert "unit" in (tmp_path / "index.csv").read_text()


def test_config_include_and_override(tmp_path):
    cfg = load_config("configs/scoring.yaml", ["topk=3", "selection.budget_K=500"])
    assert cfg["topk"] == 3 and cfg["selection"]["budget_K"] == 500
