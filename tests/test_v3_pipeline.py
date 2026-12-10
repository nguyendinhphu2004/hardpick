"""Offline unit tests for v3 scoring, stratified selection, C4 adapter helpers, paired bootstrap, and Colab notebooks."""
from __future__ import annotations

import importlib.util
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hardsel.data import ImageDets, PredictionCache
from hardsel.models.yoloworld_adapter import DEFAULT_PROMPTS, build_prompt_table, merge_synonym_detections
from hardsel.scoring.advanced import (
    BICYCLE_ID,
    PEDESTRIAN_ID,
    RIDER_ID,
    consensus_class_counts,
    fit_class_weights,
    score_cb_committee_image,
    score_rare_richness,
    score_tta_consistency,
    synthesize_rider_boxes,
)
from hardsel.selection import (
    assign_domain_strata,
    dup_neighbours,
    select_cb_strat_div,
    within_stratum_combined_score,
)


def _dets(boxes, scores, labels) -> ImageDets:
    return ImageDets(
        np.asarray(boxes, np.float32).reshape(-1, 4),
        np.asarray(scores, np.float32),
        np.asarray(labels, np.int64),
    )


def test_yoloworld_prompt_table_and_synonym_nms():
    prompts, p2c = build_prompt_table(DEFAULT_PROMPTS)
    assert len(prompts) == len(p2c)
    assert set(p2c) == set(range(10))  # covers all 10 BDD100K classes

    # Find two synonym prompt ids that map to traffic sign (class 9) and one for car (class 2)
    sign_pids = [i for i, c in enumerate(p2c) if c == 9]
    car_pid = next(i for i, c in enumerate(p2c) if c == 2)
    boxes = np.array([
        [100, 100, 140, 140],  # sign synonym 1
        [102, 102, 141, 141],  # sign synonym 2 (same physical sign -> should merge)
        [300, 300, 420, 380],  # car
    ], dtype=np.float32)
    scores = np.array([0.85, 0.72, 0.90], dtype=np.float32)
    pids = np.array([sign_pids[0], sign_pids[1], car_pid], dtype=np.int64)
    out = merge_synonym_detections(boxes, scores, pids, p2c, iou_thr=0.65, top_n=10)
    assert len(out["boxes"]) == 2
    assert set(out["labels"].tolist()) == {2, 9}
    assert out["probs"].shape == (2, 10)


def test_synthesize_rider_boxes_geometry():
    # Person sitting on bicycle (overlapping + bottom near bike) vs unrelated pedestrian
    d = _dets(
        boxes=[
            [100, 100, 150, 210],  # person 0 on bike
            [95, 160, 165, 225],   # bicycle
            [500, 100, 540, 220],  # distant pedestrian 1
        ],
        scores=[0.90, 0.81, 0.95],
        labels=[PEDESTRIAN_ID, BICYCLE_ID, PEDESTRIAN_ID],
    )
    out = synthesize_rider_boxes(d)
    riders = out.filter(out.labels == RIDER_ID)
    assert len(riders) == 1
    assert np.allclose(riders.boxes[0], [100, 100, 150, 210])
    assert riders.scores[0] == pytest.approx(np.sqrt(0.90 * 0.81), rel=1e-4)


def test_class_weights_and_cb_committee_scoring():
    # Frequent class 2 (car) vs rare class 6 (motorcycle)
    m_dets = {
        "c1": {
            "i0": _dets([[10, 10, 90, 90], [100, 100, 180, 180], [200, 200, 280, 280]], [0.9, 0.9, 0.9], [2, 2, 2]),
            "i1": _dets([[10, 10, 90, 90], [300, 300, 330, 330]], [0.9, 0.85], [2, 6]),
        },
        "c2": {
            "i0": _dets([[10, 10, 90, 90], [100, 100, 180, 180], [200, 200, 280, 280]], [0.9, 0.9, 0.9], [2, 2, 2]),
            "i1": _dets([[10, 10, 90, 90], [300, 300, 330, 330]], [0.9, 0.85], [2, 6]),
        },
    }
    w = fit_class_weights(m_dets, ["c1", "c2"], score_thr=0.4, gamma=0.5, w_max=5.0)
    assert w[2] == pytest.approx(1.0)
    assert w[6] > w[2]
    assert np.all((w >= 1.0) & (w <= 5.0))

    # Identical agreement -> 0 disagreement
    agree = [_dets([[10, 10, 80, 80]], [0.9], [2]), _dets([[10, 10, 80, 80]], [0.9], [2])]
    assert score_cb_committee_image(agree, w)["s_cb_cmt"] == pytest.approx(0.0, abs=1e-7)

    # Disagreement on small rare box > disagreement on large common box
    dis_common = [_dets([[10, 10, 200, 200]], [0.9], [2]), _dets([], [], [])]
    dis_rare_small = [_dets([[10, 10, 30, 30]], [0.9], [6]), _dets([], [], [])]
    assert score_cb_committee_image(dis_rare_small, w)["s_cb_cmt"] > score_cb_committee_image(dis_common, w)["s_cb_cmt"]


def test_tta_consistency_and_rare_richness():
    w = np.ones(10, dtype=np.float64)
    w[1] = 3.0
    d0 = _dets([[50, 50, 120, 120]], [0.85], [1])
    assert score_tta_consistency(d0, d0, w) == pytest.approx(0.0, abs=1e-6)
    d_miss = _dets([], [], [])
    assert score_tta_consistency(d0, d_miss, w) > 0.0

    cnts = consensus_class_counts([d0, _dets([[52, 50, 122, 120]], [0.80], [1])], ["c1", "c4"], ov_members={"c4"})
    assert cnts[1] == 1.0
    assert score_rare_richness(cnts, w) == pytest.approx(3.0 * np.log1p(1.0))


def test_stratified_selection_preserves_night_and_dedup():
    rng = np.random.default_rng(42)
    n = 200
    ids = [f"img_{i:04d}" for i in range(n)]
    # 80 dark (night), 120 bright (day)
    luma = np.r_[rng.normal(25, 5, 80), rng.normal(140, 15, 120)]
    dark_f = np.r_[rng.uniform(0.6, 0.9, 80), rng.uniform(0.0, 0.1, 120)]
    light_df = pd.DataFrame({"mean_luma": luma, "p90_luma": luma + 20, "dark_frac": dark_f, "laplacian_var": 50.0}, index=ids)
    strata = assign_domain_strata(light_df)
    assert (strata == "night").sum() == 80

    # Make daytime images have much higher raw s_cb_cmt than night images (simulating COCO night bias!)
    raw_cb = np.r_[rng.uniform(0.05, 0.25, 80), rng.uniform(0.50, 0.95, 120)]
    sc_df = pd.DataFrame({
        "s_cb_cmt": raw_cb,
        "s_tta": rng.uniform(0.0, 0.5, n),
        "s_rare": rng.uniform(0.0, 3.0, n),
        "total_pred_dets": np.full(n, 5),
        **{f"pred_count_{c}": rng.integers(0, 3, n).astype(np.float32) for c in range(10)},
    }, index=ids)
    comb = within_stratum_combined_score(sc_df, strata, lighting_df=light_df)
    # Top night image should rank near 1.0 just like top day image
    assert comb.loc[strata == "night"].max() > 0.90

    emb = rng.normal(0, 1, (n, 32)).astype(np.float32)
    nb = dup_neighbours(pd.DataFrame({"image_a": [ids[0], ids[10]], "image_b": [ids[1], ids[100]], "hamming": [2, 3]}))
    pred_counts = sc_df[[f"pred_count_{c}" for c in range(10)]]

    sel1 = select_cb_strat_div(comb, strata, emb, ids, pred_counts, budget=50, factor=2.5, neighbours=nb, seed=0)
    sel2 = select_cb_strat_div(comb, strata, emb, ids, pred_counts, budget=50, factor=2.5, neighbours=nb, seed=0)
    assert sel1 == sel2  # deterministic
    assert len(sel1) == 50 and len(set(sel1)) == 50
    # Night ratio preserved (~40% of 50 = 20)
    night_picked = sum(strata[i] == "night" for i in sel1)
    assert 18 <= night_picked <= 22
    # Near-duplicates never coexist
    sel_set = set(sel1)
    assert not ({ids[0], ids[1]} <= sel_set)
    assert not ({ids[10], ids[100]} <= sel_set)


def test_fast_paired_bootstrap_matches_direct_cocoeval(tmp_path):
    spec = importlib.util.spec_from_file_location("compare_eval", Path("scripts/40_compare_eval.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Build tiny synthetic COCO GT + 2 caches (cand clearly better than base)
    coco = {
        "images": [{"id": i + 1, "bdd_name": f"im_{i}", "file_name": f"val/im_{i}.jpg", "width": 1280, "height": 720}
                   for i in range(6)],
        "categories": [{"id": c, "name": f"c{c}"} for c in range(10)],
        "annotations": [
            {"id": i + 1, "image_id": i + 1, "category_id": 2, "bbox": [100.0, 100.0, 80.0, 80.0], "area": 6400.0, "iscrowd": 0}
            for i in range(6)
        ],
    }
    coco_p = tmp_path / "T.json"
    coco_p.write_text(json.dumps(coco), encoding="utf-8")

    ids = [f"im_{i}" for i in range(6)]
    base_recs = [
        {"image_id": f"im_{i}", "boxes": np.array([[100, 100, 180, 180]], np.float32) if i < 2 else np.zeros((0, 4), np.float32),
         "scores": np.array([0.9], np.float32) if i < 2 else np.zeros(0, np.float32),
         "labels": np.array([2], np.int64) if i < 2 else np.zeros(0, np.int64)}
        for i in range(6)
    ]
    cand_recs = [
        {"image_id": f"im_{i}", "boxes": np.array([[100, 100, 180, 180]], np.float32),
         "scores": np.array([0.95], np.float32), "labels": np.array([2], np.int64)}
        for i in range(6)
    ]
    c_base = PredictionCache.from_records(base_recs, {}, ids)
    c_cand = PredictionCache.from_records(cand_recs, {}, ids)

    # Verify _map_at_indices on unresampled full index matches standard COCOeval mAP
    ev_cand = mod._build_coco_eval(coco_p, c_cand, ids)
    direct_map = mod._metrics_from_eval(ev_cand)["mAP"]
    import copy
    fast_map = mod._map_at_indices(ev_cand, list(ev_cand.evalImgs), copy.deepcopy(ev_cand._paramsEval), np.arange(6))
    assert fast_map == pytest.approx(direct_map, abs=1e-9)

    boot = mod.paired_bootstrap_coco_map(coco_p, c_base, {"cand": c_cand}, ids, n_boot=50, seed=0)
    assert boot["cand"]["delta_mean_pp"] > 30.0
    assert boot["cand"]["ci_gt_0"] is True


def test_colab_utils_and_notebooks_clean(tmp_path):
    sys.path.insert(0, str(Path("scripts/cloud/colab").resolve()))
    import colab_utils

    for kind in ("rfdetr_m", "rfdetr_l"):
        prof = colab_utils.detect_gpu_profile(kind)
        assert prof["effective_batch"] == 16

    # Selective zip extraction test
    zpath = tmp_path / "bdd100k_images_100k.zip"
    with zipfile.ZipFile(zpath, "w") as z:
        z.writestr("bdd100k/images/100k/train/a.jpg", b"imgA")
        z.writestr("bdd100k/images/100k/train/b.jpg", b"imgB")
        z.writestr("bdd100k/images/100k/val/c.jpg", b"imgC")
    dest = tmp_path / "out_imgs"
    n_ext = colab_utils.fast_extract_subset(zpath, dest, {"train": ["a"], "val": ["c"]})
    assert n_ext == 2
    assert (dest / "train" / "a.jpg").read_bytes() == b"imgA"
    assert not (dest / "train" / "b.jpg").exists()
    assert (dest / "val" / "c.jpg").read_bytes() == b"imgC"

    # Validate all 5 Colab notebooks: valid JSON, valid Python syntax, zero leaked tokens
    nbs = sorted(Path("notebooks").glob("*.ipynb"))
    assert len(nbs) == 5
    for nb_path in nbs:
        raw = nb_path.read_text(encoding="utf-8")
        assert "ghp_" not in raw, f"Token leaked in {nb_path}"
        data = json.loads(raw)
        assert data["nbformat"] == 4
        assert len(data["cells"]) >= 4
        for idx, cell in enumerate(data["cells"]):
            if cell["cell_type"] != "code":
                continue
            src = "".join(cell["source"])
            py_lines = [ln for ln in src.splitlines() if not ln.lstrip().startswith(("!", "%"))]
            compile("\n".join(py_lines), f"{nb_path}:cell{idx}", "exec")


def test_sync_selections_v3_backup_and_restore(tmp_path):
    sys.path.insert(0, str(Path("scripts/cloud/colab").resolve()))
    import colab_utils

    repo1 = tmp_path / "repo1"
    drive = tmp_path / "drive"
    sel1 = repo1 / "data" / "splits" / "selections_v3"
    sel1.mkdir(parents=True)
    (sel1 / "cb-strat-qbc-div_10000.txt").write_text("img1\nimg2\n", encoding="utf-8")
    (sel1 / "manifest.json").write_text('{"lists": {}}', encoding="utf-8")

    n_bak = colab_utils.sync_selections_v3(repo1, drive, direction="backup")
    assert n_bak == 2
    assert (drive / "selections_v3" / "cb-strat-qbc-div_10000.txt").read_text(encoding="utf-8") == "img1\nimg2\n"

    repo2 = tmp_path / "repo2"
    n_res = colab_utils.sync_selections_v3(repo2, drive, direction="restore")
    assert n_res == 2
    assert (repo2 / "data" / "splits" / "selections_v3" / "manifest.json").read_text(encoding="utf-8") == '{"lists": {}}'

    with pytest.raises(ValueError):
        colab_utils.sync_selections_v3(repo2, drive, direction="invalid")


def test_package_results_bundle_filters_and_partial(tmp_path):
    sys.path.insert(0, str(Path("scripts/cloud/colab").resolve()))
    import colab_utils

    # Partial stage: only selections_v3 present
    repo = tmp_path / "repo"
    drive = tmp_path / "drive"
    (drive / "selections_v3").mkdir(parents=True)
    (drive / "selections_v3" / "cb-strat-qbc-div_10000.txt").write_text("im1\n", encoding="utf-8")

    partial = colab_utils.package_results_bundle(repo, drive)
    assert partial["zip_path"].exists()
    assert partial["n_files"] == 1
    assert partial["sections"] == {"selections_v3": 1, "runs": 0, "v3_eval": 0}

    # Full stage with heavy/excluded files mixed into outputs/runs
    run_dir = drive / "outputs" / "runs" / "r1"
    (run_dir / "outputs").mkdir(parents=True)
    (run_dir / "metrics.json").write_text('{"mAP": 0.30}', encoding="utf-8")
    (run_dir / "run.log").write_text("ok", encoding="utf-8")
    (run_dir / "model.pth").write_bytes(b"weights")
    (run_dir / "cache.parquet").write_bytes(b"parquet")
    (run_dir / "outputs" / "nested.txt").write_text("skip", encoding="utf-8")
    (drive / "outputs" / "runs" / "index.csv").write_text("run_id\nr1\n", encoding="utf-8")
    (drive / "analysis" / "v3_eval").mkdir(parents=True)
    (drive / "analysis" / "v3_eval" / "comparison_table.md").write_text("# ok\n", encoding="utf-8")
    (drive / "analysis" / "v3_eval" / "per_class_ap.png").write_bytes(b"png")

    full = colab_utils.package_results_bundle(repo, drive)
    assert full["n_files"] == 6
    assert full["sections"] == {"selections_v3": 1, "runs": 3, "v3_eval": 2}
    with zipfile.ZipFile(full["zip_path"]) as zf:
        names = set(zf.namelist())
    assert names == {
        "data/splits/selections_v3/cb-strat-qbc-div_10000.txt",
        "outputs/runs/r1/metrics.json",
        "outputs/runs/r1/run.log",
        "outputs/runs/index.csv",
        "docs/analysis/v3_eval/comparison_table.md",
        "docs/analysis/v3_eval/per_class_ap.png",
    }


def test_all_in_one_notebook_requirements():
    nb_path = Path("notebooks/00_all_in_one_colab.ipynb")
    assert nb_path.exists()
    raw = nb_path.read_text(encoding="utf-8")
    assert "ghp_" not in raw
    assert "git commit" not in raw
    assert "git push" not in raw

    for req in (
        "RUN_STEP1_SETUP",
        "RUN_STEP2_SELECT",
        "FAST_MODE",
        "RUN_STEP3_TRAIN_OURS",
        "RUN_STEP3_TRAIN_RND",
        "RUN_STEP3_TRAIN_RFDETR_L",
        "RUN_STEP4_REPORT",
        "AUTO_RESUME",
        "AUTO_DOWNLOAD_ZIP",
        "/content/.venvs",
        "yusei_results_bundle.zip",
        "--no-managed-python",
        "--seed",
        "--system-site-packages",
        "UV_SYSTEM_PYTHON",
        "only-if-needed",
        "run_cmd",
        "pandas",
        "tensorboard",
        "transformers",
    ):
        assert req in raw, f"Missing {req} in 00_all_in_one_colab.ipynb"
    assert "colab_pins.txt" not in raw

    data = json.loads(raw)
    assert data["nbformat"] == 4
    code_src = "\n".join("".join(c["source"]) for c in data["cells"] if c["cell_type"] == "code")
    assert '_build_venv("select"' in code_src
    assert '_build_venv("rfdetr"' in code_src


def test_run_cmd_and_colab_paths_config():
    import subprocess
    import tomllib
    import yaml

    sys.path.insert(0, str(Path("scripts/cloud/colab").resolve()))
    import colab_utils

    colab_utils.run_cmd([sys.executable, "-c", "print('hello')"])
    with pytest.raises(subprocess.CalledProcessError) as exc_info:
        colab_utils.run_cmd([sys.executable, "-c", "import sys; print('boom', file=sys.stderr); sys.exit(2)"])
    assert exc_info.value.returncode == 2
    assert "boom" in exc_info.value.output

    paths_cfg = yaml.safe_load(Path("configs/paths.yaml").read_text(encoding="utf-8"))
    assert "labels" in paths_cfg["colab"]

    pyproj = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    req_py = pyproj["project"]["requires-python"]
    assert "<3.15" in req_py and "<3.13" not in req_py
