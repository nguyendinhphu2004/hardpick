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


def test_fast_numpy_bootstrap_bit_exact_and_parallel(tmp_path):
    import copy

    spec = importlib.util.spec_from_file_location("compare_eval", Path("scripts/40_compare_eval.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    n_imgs = 20
    ids = [f"im_{i:02d}" for i in range(n_imgs)]
    anns = []
    ann_id = 1
    rng = np.random.default_rng(123)

    # Edge cases:
    # - class 5: completely absent (0 GT, 0 DT)
    # - class 4: GTs present on images 0..3, 0 detections
    # - images 18..19: completely empty (0 GT, 0 DT)
    # - class 3: iscrowd=1 ignored GT overlapped partially by candidate detections
    # - class 2: intra-image score tie (0.75 shared by TP & FP in image 2) + cross-image tie (0.80) + 105 dets (> maxDet=100) in image 0
    for i in range(18):
        anns.append({
            "id": ann_id, "image_id": i + 1, "category_id": 2,
            "bbox": [100.0, 100.0, 80.0, 80.0], "area": 6400.0, "iscrowd": 0,
        })
        ann_id += 1
        if i % 2 == 0:
            anns.append({
                "id": ann_id, "image_id": i + 1, "category_id": 0,
                "bbox": [220.0, 120.0, 60.0, 60.0], "area": 3600.0, "iscrowd": 0,
            })
            ann_id += 1
        if i % 3 == 0:
            anns.append({
                "id": ann_id, "image_id": i + 1, "category_id": 1,
                "bbox": [340.0, 200.0, 40.0, 50.0], "area": 2000.0, "iscrowd": 0,
            })
            ann_id += 1
        if i < 4:
            anns.append({
                "id": ann_id, "image_id": i + 1, "category_id": 4,
                "bbox": [50.0, 300.0, 40.0, 40.0], "area": 1600.0, "iscrowd": 0,
            })
            ann_id += 1
        if i in (1, 5, 9):
            anns.append({
                "id": ann_id, "image_id": i + 1, "category_id": 3,
                "bbox": [450.0, 400.0, 100.0, 100.0], "area": 10000.0, "iscrowd": 1,
            })
            ann_id += 1
        if i in (2, 7, 14):
            anns.append({
                "id": ann_id, "image_id": i + 1, "category_id": 6,
                "bbox": [600.0, 250.0, 50.0, 50.0], "area": 2500.0, "iscrowd": 0,
            })
            ann_id += 1
        if i in (4, 11):
            anns.append({
                "id": ann_id, "image_id": i + 1, "category_id": 9,
                "bbox": [700.0, 150.0, 30.0, 30.0], "area": 900.0, "iscrowd": 0,
            })
            ann_id += 1

    coco = {
        "images": [
            {"id": i + 1, "bdd_name": ids[i], "file_name": f"val/{ids[i]}.jpg", "width": 1280, "height": 720}
            for i in range(n_imgs)
        ],
        "categories": [{"id": c, "name": f"c{c}"} for c in range(10)],
        "annotations": anns,
    }
    coco_p = tmp_path / "T_edge.json"
    coco_p.write_text(json.dumps(coco), encoding="utf-8")

    def _make_cache(cand: bool) -> PredictionCache:
        recs = []
        for i in range(n_imgs):
            if i >= 18:
                recs.append({
                    "image_id": ids[i],
                    "boxes": np.zeros((0, 4), np.float32),
                    "scores": np.zeros(0, np.float32),
                    "labels": np.zeros(0, np.int64),
                })
                continue
            boxes, scores, labels = [], [], []
            if i == 0:
                # 105 detections for class 2 to exercise maxDet=100 truncation
                boxes.append([100.0, 100.0, 180.0, 180.0])
                scores.append(0.92 if cand else 0.70)
                labels.append(2)
                for k in range(104):
                    boxes.append([800.0 + (k % 10), 500.0 + (k // 10), 820.0 + (k % 10), 520.0 + (k // 10)])
                    scores.append(0.50 - k * 0.002)
                    labels.append(2)
            elif i == 2:
                # Intra-image exact score tie: FP and TP both with score 0.75 on class 2
                boxes.extend([[10.0, 10.0, 60.0, 60.0], [100.0, 100.0, 180.0, 180.0]])
                scores.extend([0.75, 0.75])
                labels.extend([2, 2])
            else:
                # Cross-image tie (0.80) + varied IoU matches
                shift = 0.0 if cand else (12.0 if i % 3 == 0 else 4.0)
                boxes.append([100.0 + shift, 100.0 + shift, 180.0 + shift, 180.0 + shift])
                scores.append(0.80 if i % 2 == 0 else float(0.60 + 0.02 * i))
                labels.append(2)
                if i % 2 == 0:
                    boxes.append([10.0, 10.0, 50.0, 50.0])  # FP
                    scores.append(0.80)
                    labels.append(2)

            if i % 2 == 0 and (cand or i < 10):
                boxes.append([220.0, 120.0, 280.0, 180.0])
                scores.append(0.85 if cand else 0.55)
                labels.append(0)
            if i % 3 == 0 and cand:
                boxes.append([342.0, 202.0, 380.0, 248.0])
                scores.append(0.77)
                labels.append(1)
            if i in (1, 5, 9):
                # Partial overlap with iscrowd=1 GT -> ignored at low IoU, FP at high IoU
                boxes.append([450.0, 400.0, 520.0, 470.0])
                scores.append(0.66)
                labels.append(3)
            if cand and i in (2, 7, 14):
                boxes.append([600.0, 250.0, 650.0, 300.0])
                scores.append(0.88)
                labels.append(6)

            recs.append({
                "image_id": ids[i],
                "boxes": np.asarray(boxes, np.float32),
                "scores": np.asarray(scores, np.float32),
                "labels": np.asarray(labels, np.int64),
            })
        return PredictionCache.from_records(recs, {"cand": cand}, ids)

    c_base = _make_cache(False)
    c_cand = _make_cache(True)

    def _ref_cocoeval_map(ev, orig_eval_imgs, orig_pe, sorted_boot_idx: np.ndarray) -> float:
        k0_cnt = len(orig_pe.catIds)
        a0_cnt = len(orig_pe.areaRng)
        i0_cnt = len(orig_pe.imgIds)
        n_b = len(sorted_boot_idx)
        new_eval_imgs = [None] * (k0_cnt * n_b)
        for k0 in range(k0_cnt):
            src_base = (k0 * a0_cnt) * i0_cnt
            dst_base = k0 * n_b
            for pos, idx in enumerate(sorted_boot_idx):
                new_eval_imgs[dst_base + pos] = orig_eval_imgs[src_base + int(idx)]
        ev_copy = copy.copy(ev)
        ev_copy.evalImgs = new_eval_imgs
        ev_copy.params = copy.deepcopy(orig_pe)
        ev_copy._paramsEval = copy.deepcopy(orig_pe)
        fake_ids = list(range(n_b))
        ev_copy.params.imgIds = fake_ids
        ev_copy._paramsEval.imgIds = fake_ids
        ev_copy.params.areaRng = [orig_pe.areaRng[0]]
        ev_copy._paramsEval.areaRng = [orig_pe.areaRng[0]]
        ev_copy.params.areaRngLbl = [orig_pe.areaRngLbl[0]]
        ev_copy._paramsEval.areaRngLbl = [orig_pe.areaRngLbl[0]]
        ev_copy.params.maxDets = [orig_pe.maxDets[-1]]
        ev_copy._paramsEval.maxDets = [orig_pe.maxDets[-1]]
        import contextlib, io
        with contextlib.redirect_stdout(io.StringIO()):
            ev_copy.accumulate()
        p = ev_copy.eval["precision"][:, :, :, 0, -1]
        valid = p > -1
        return float(p[valid].mean()) if valid.any() else 0.0

    for cache in (c_base, c_cand):
        ev = mod._build_coco_eval(coco_p, cache, ids)
        orig_imgs = list(ev.evalImgs)
        orig_pe = copy.deepcopy(ev._paramsEval)
        fast_data = mod._extract_fast_eval_data(orig_imgs, orig_pe)

        # Unresampled full index
        full_idx = np.arange(n_imgs)
        w_full = np.bincount(full_idx, minlength=n_imgs).astype(np.int32)
        assert mod._fast_map_from_weights(fast_data, w_full) == pytest.approx(
            _ref_cocoeval_map(ev, orig_imgs, orig_pe, full_idx), abs=1e-12
        )

        # All-empty images only
        empty_idx = np.array([18, 19, 18, 19])
        w_empty = np.bincount(empty_idx, minlength=n_imgs).astype(np.int32)
        assert mod._fast_map_from_weights(fast_data, w_empty) == 0.0
        assert _ref_cocoeval_map(ev, orig_imgs, orig_pe, empty_idx) == 0.0

        # Explicit draw forcing weights[2] >= 3 (intra-image score tie expansion) + 12 random draws
        tie_draw = np.array([2, 2, 2, 0, 1, 5, 7, 14, 18, 19, 0, 2, 4, 9, 11, 3, 6, 8, 10, 12])
        draws = [tie_draw] + [rng.integers(0, n_imgs, size=n_imgs) for _ in range(12)]
        for draw in draws:
            s_draw = np.sort(draw)
            w = np.bincount(s_draw, minlength=n_imgs).astype(np.int32)
            got = mod._fast_map_from_weights(fast_data, w)
            exp = _ref_cocoeval_map(ev, orig_imgs, orig_pe, s_draw)
            assert got == pytest.approx(exp, abs=1e-12)

    r1 = mod.paired_bootstrap_coco_map(coco_p, c_base, {"cand": c_cand}, ids, n_boot=40, seed=7, workers=1)
    r2 = mod.paired_bootstrap_coco_map(coco_p, c_base, {"cand": c_cand}, ids, n_boot=40, seed=7, workers=2)
    assert r1 == r2
    assert r1["cand"]["ci_gt_0"] is True
    assert '"--workers"' in Path("scripts/40_compare_eval.py").read_text(encoding="utf-8")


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

    # Validate all 7 Colab notebooks: valid JSON, valid Python syntax, zero leaked tokens
    nbs = sorted(Path("notebooks").glob("*.ipynb"))
    assert len(nbs) == 7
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
            code = "\n".join(py_lines)
            import ast
            ast.parse(code, filename=f"{nb_path}:cell{idx}")
            compile(code, f"{nb_path}:cell{idx}", "exec")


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
    assert "wget " not in raw

    data = json.loads(raw)
    assert data["nbformat"] == 4
    code_src = "\n".join("".join(c["source"]) for c in data["cells"] if c["cell_type"] == "code")

    for req in (
        "RUN_STEP1_SETUP = True",
        "RUN_STEP2_SELECT = True",
        "FAST_MODE = True",
        "INCLUDE_YOLOX = True",
        'EMBED_MODEL = "dinov2_vits14"',
        "RUN_CLIP_LIGHTING = False",
        "RUN_STEP3_TRAIN_OURS = True",
        "RUN_STEP3_TRAIN_RND = False",
        "RUN_STEP3_TRAIN_RFDETR_L = False",
        "RUN_STEP4_REPORT = True",
        "AUTO_RESUME = True",
        "AUTO_DOWNLOAD_ZIP = True",
        "/content/.venvs",
        "yusei_results_bundle.zip",
        "--no-managed-python",
        "--seed",
        "--system-site-packages",
        "UV_SYSTEM_PYTHON",
        "only-if-needed",
        "run_cmd",
        "is_valid_parquet",
        "is_valid_checkpoint",
        "is_train_run_complete",
        "pandas",
        "tensorboard",
        "transformers",
    ):
        assert req in code_src, f"Missing {req} in 00_all_in_one_colab.ipynb"
    assert "colab_pins.txt" not in raw
    assert '_build_venv("select"' in code_src
    assert '_build_venv("rfdetr"' in code_src


def test_run_cmd_and_colab_paths_config():
    import re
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

    # Verify adapter byte constants without importing torch
    yolox_src = Path("src/hardsel/models/yolox_adapter.py").read_text(encoding="utf-8")
    dfine_src = Path("src/hardsel/models/dfine_adapter.py").read_text(encoding="utf-8")
    assert re.search(r"WEIGHTS_BYTES\s*=\s*203114461", yolox_src)
    assert re.search(r"WEIGHTS_BYTES\s*=\s*79117378", dfine_src)


def test_download_verified_checkpoint_auto_recovers(tmp_path):
    import http.server
    import shutil
    import threading
    from hardsel.models.common import download_verified_checkpoint, is_valid_checkpoint

    # Build a valid zip archive resembling a PyTorch checkpoint
    valid_zip = tmp_path / "upstream_model.pth"
    with zipfile.ZipFile(valid_zip, "w") as zf:
        zf.writestr("archive/data.pkl", b"pytorch-dummy-payload-" * 64)
    payload = valid_zip.read_bytes()
    expected_len = len(payload)
    hits = {"ok": 0}

    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_GET(self):
            if self.path == "/fail500":
                self.send_response(500)
                self.end_headers()
                return
            if self.path == "/truncated":
                part = payload[: expected_len // 2]
                self.send_response(200)
                self.send_header("Content-Length", str(len(part)))
                self.end_headers()
                self.wfile.write(part)
                return
            hits["ok"] += 1
            rng_hdr = self.headers.get("Range")
            if rng_hdr and rng_hdr.startswith("bytes="):
                start = int(rng_hdr.split("=", 1)[1].split("-", 1)[0])
                chunk = payload[start:]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{expected_len - 1}/{expected_len}")
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(expected_len))
            self.end_headers()
            self.wfile.write(payload)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        base_url = f"http://127.0.0.1:{port}"
        drive_dest = tmp_path / "drive" / "checkpoints" / "yolox_m.pth"
        local_dir = tmp_path / "local_ssd"

        # 1) Fresh download
        got = download_verified_checkpoint(
            f"{base_url}/yolox_m.pth", drive_dest, expected_len,
            require_zip=True, local_cache_dir=local_dir, backoff_s=0.0,
        )
        assert got.parent == local_dir
        assert got.read_bytes() == payload
        assert drive_dest.read_bytes() == payload
        assert hits["ok"] == 1

        # 2) Empty 0-byte Drive file + stale .part files -> auto-deleted and recovered
        shutil.rmtree(local_dir)
        drive_dest.write_bytes(b"")
        drive_dest.with_name(drive_dest.name + ".part").write_bytes(b"stale1")
        drive_dest.with_suffix(".part").write_bytes(b"stale2")
        got2 = download_verified_checkpoint(
            f"{base_url}/yolox_m.pth", drive_dest, expected_len,
            require_zip=True, local_cache_dir=local_dir, backoff_s=0.0,
        )
        assert got2.read_bytes() == payload
        assert drive_dest.read_bytes() == payload
        assert not drive_dest.with_name(drive_dest.name + ".part").exists()
        assert not drive_dest.with_suffix(".part").exists()
        assert hits["ok"] == 2

        # 3) Truncated Drive file -> auto-deleted and recovered
        shutil.rmtree(local_dir)
        drive_dest.write_bytes(payload[: expected_len // 2])
        got3 = download_verified_checkpoint(
            f"{base_url}/yolox_m.pth", drive_dest, expected_len,
            require_zip=True, local_cache_dir=local_dir, backoff_s=0.0,
        )
        assert got3.read_bytes() == payload
        assert hits["ok"] == 3

        # 4) Exact byte length but corrupt non-zip content -> rejected and recovered
        shutil.rmtree(local_dir)
        drive_dest.write_bytes(b"X" * expected_len)
        assert not is_valid_checkpoint(drive_dest, expected_len, require_zip=True)[0]
        got4 = download_verified_checkpoint(
            f"{base_url}/yolox_m.pth", drive_dest, expected_len,
            require_zip=True, local_cache_dir=local_dir, backoff_s=0.0,
        )
        assert got4.read_bytes() == payload
        assert hits["ok"] == 4

        # 5) Valid Drive file with empty local SSD -> copied locally WITHOUT hitting HTTP server
        shutil.rmtree(local_dir)
        got5 = download_verified_checkpoint(
            f"{base_url}/yolox_m.pth", drive_dest, expected_len,
            require_zip=True, local_cache_dir=local_dir, backoff_s=0.0,
        )
        assert got5.read_bytes() == payload
        assert hits["ok"] == 4  # zero extra HTTP requests

        # 6) HTTP 500 & truncated stream fail loudly
        shutil.rmtree(local_dir)
        bad_dest = tmp_path / "drive" / "checkpoints" / "bad.pth"
        with pytest.raises(RuntimeError):
            download_verified_checkpoint(
                f"{base_url}/fail500", bad_dest, expected_len,
                require_zip=True, retries=2, local_cache_dir=local_dir, backoff_s=0.0,
            )
        with pytest.raises(RuntimeError):
            download_verified_checkpoint(
                f"{base_url}/truncated", bad_dest, expected_len,
                require_zip=True, retries=2, local_cache_dir=local_dir, backoff_s=0.0,
            )
    finally:
        srv.shutdown()


def test_is_valid_parquet(tmp_path):
    sys.path.insert(0, str(Path("scripts/cloud/colab").resolve()))
    import colab_utils

    p = tmp_path / "sample.parquet"
    assert not colab_utils.is_valid_parquet(p)[0]

    p.write_bytes(b"")
    assert not colab_utils.is_valid_parquet(p)[0]

    p.write_bytes(b"NOT_A_PARQUET_FILE")
    assert not colab_utils.is_valid_parquet(p)[0]

    ids = ["a", "b", "c"]
    cache = PredictionCache.from_records(
        [{"image_id": "a", "boxes": np.array([[10, 10, 50, 50]], np.float32),
          "scores": np.array([0.8], np.float32), "labels": np.array([2], np.int64)}],
        {"member": "test"},
        ids,
    )
    cache.write(p)
    assert colab_utils.is_valid_parquet(p, expected_images=3)[0]
    assert not colab_utils.is_valid_parquet(p, expected_images=5)[0]


def test_score_and_select_v3_cli_one_and_two_members(tmp_path):
    import os
    import subprocess
    from PIL import Image
    from hardsel import CLASSES
    from hardsel.models.common import read_selection

    # Create synthetic workspace matching all HARDSEL_PATH_* overrides
    imgs_root = tmp_path / "images" / "100k"
    train_dir = imgs_root / "train"
    train_dir.mkdir(parents=True)
    splits_dir = tmp_path / "splits"
    splits_dir.mkdir(parents=True)
    proc_dir = tmp_path / "processed"
    proc_dir.mkdir(parents=True)
    artifacts = tmp_path / "outputs"
    runs_dir = artifacts / "runs"
    runs_dir.mkdir(parents=True)
    analysis_dir = tmp_path / "analysis"
    analysis_dir.mkdir(parents=True)

    n = 24
    ids = [f"u_{i:04d}" for i in range(n)]
    rng = np.random.default_rng(7)
    im_rows = []
    assign_rows = []
    for i, iid in enumerate(ids):
        is_night = i < 10
        val = int(20 + (i % 5) * 3) if is_night else int(150 + (i % 5) * 5)
        arr = np.full((36, 64, 3), val, dtype=np.uint8)
        arr[:, ::4, :] = np.clip(arr[:, ::4, :] + 15, 0, 255)
        Image.fromarray(arr).save(train_dir / f"{iid}.jpg")
        row = {
            "image_id": iid, "split": "train", "file": f"train/{iid}.jpg",
            "weather": "clear", "scene": "city street",
            "timeofday": "night" if is_night else "daytime",
            "n_gt": 2 + (i % 3), "n_gt_valid": 1, "n_small": 1, "n_occluded": 0,
        }
        for c in CLASSES:
            row[f"count_{c}"] = 1 if c in ("car", "rider") else 0
        im_rows.append(row)
        assign_rows.append({"image_id": iid, "official_split": "train", "project_split": "U", "group": f"g{i}"})

    (splits_dir / "U.txt").write_text("\n".join(ids), encoding="utf-8")
    pd.DataFrame(assign_rows).to_csv(splits_dir / "assignment.csv", index=False)
    pd.DataFrame(im_rows).to_parquet(proc_dir / "images.parquet", index=False)
    pd.DataFrame({"image_a": [ids[0]], "image_b": [ids[1]], "hamming": [2], "same_prefix": [False]}).to_parquet(
        proc_dir / "near_duplicates.parquet", index=False
    )

    emb_dir = artifacts / "embeddings"
    emb_dir.mkdir(parents=True)
    emb = rng.normal(0, 1, (n, 16)).astype(np.float16)
    np.save(emb_dir / "U_dinov2_vits14.npy", emb)
    (emb_dir / "U_dinov2_vits14.npy.ids.txt").write_text("\n".join(ids), encoding="utf-8")

    def _write_cache(member: str, view: str, jitter: float, drop_odd: bool):
        recs = []
        for i, iid in enumerate(ids):
            boxes = np.array([
                [100.0 + (i % 4) * 5, 100.0, 220.0, 200.0],
                [300.0, 120.0, 330.0, 190.0],
            ], dtype=np.float32)
            scores = np.array([0.85 - 0.02 * i, 0.72 - 0.01 * i], dtype=np.float32)
            labels = np.array([2, 1 if member == "c4_yoloworld_l" else 0], dtype=np.int64)
            if view == "hflip":
                boxes = boxes + jitter
                if drop_odd and (i % 2 == 1):
                    boxes, scores, labels = boxes[:1], scores[:1], labels[:1]
            recs.append({"image_id": iid, "boxes": boxes, "scores": scores, "labels": labels})
        c_path = artifacts / "cache" / member / f"U_{view}_v3.parquet"
        PredictionCache.from_records(recs, {"member": member, "view": view}, ids).write(c_path)

    _write_cache("c4_yoloworld_l", "orig", 0.0, False)
    _write_cache("c4_yoloworld_l", "hflip", 18.0, True)
    _write_cache("c2_yolox", "orig", 0.0, False)

    repo_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env.update({
        "HARDSEL_ENV": "local",
        "HARDSEL_ROOT": str(repo_root),
        "HARDSEL_PATH_DATA_RAW": str(tmp_path),
        "HARDSEL_PATH_IMAGES": str(imgs_root),
        "HARDSEL_PATH_DATA_PROCESSED": str(proc_dir),
        "HARDSEL_PATH_SPLITS": str(splits_dir),
        "HARDSEL_PATH_ARTIFACTS": str(artifacts),
        "HARDSEL_PATH_RUNS": str(runs_dir),
        "HARDSEL_PATH_ANALYSIS": str(analysis_dir),
    })

    # Case A: 2 members (c4_yoloworld_l orig+hflip + c2_yolox orig)
    subprocess.run([
        sys.executable, str(repo_root / "scripts" / "21_score_v3.py"),
        "--split", "U", "--members", "c4_yoloworld_l", "c2_yolox",
        "--tta-members", "c4_yoloworld_l", "--tag", "v3", "--out-tag", "v3_two",
        "--allow-missing", "--workers", "1",
    ], env=env, check=True)
    sc_two = pd.read_parquet(artifacts / "scores" / "U_scores_v3_two.parquet")
    assert float(sc_two["s_cb_cmt"].sum()) > 0.0
    assert float(sc_two["s_tta"].sum()) > 0.0
    assert float(sc_two["s_rare"].sum()) > 0.0

    subprocess.run([
        sys.executable, str(repo_root / "scripts" / "31_select_v3.py"),
        "--split", "U", "--scores", "v3_two", "--embedding", "dinov2_vits14",
        "--budgets", "8", "--out", "sel_two",
    ], env=env, check=True)
    sel_a, _ = read_selection(splits_dir / "sel_two" / "cb-strat-qbc-div_8.txt")
    assert len(sel_a) == 8 and len(set(sel_a)) == 8
    assert not ({ids[0], ids[1]} <= set(sel_a))
    assert (splits_dir / "sel_two" / "stats_v3.csv").exists()

    # Case B: 1 member (c4_yoloworld_l orig+hflip only, INCLUDE_YOLOX=False)
    subprocess.run([
        sys.executable, str(repo_root / "scripts" / "21_score_v3.py"),
        "--split", "U", "--members", "c4_yoloworld_l",
        "--tta-members", "c4_yoloworld_l", "--tag", "v3", "--out-tag", "v3_one",
        "--allow-missing", "--workers", "1",
    ], env=env, check=True)
    sc_one = pd.read_parquet(artifacts / "scores" / "U_scores_v3_one.parquet")
    assert float(sc_one["s_tta"].sum()) > 0.0
    assert float(sc_one["s_rare"].sum()) > 0.0

    subprocess.run([
        sys.executable, str(repo_root / "scripts" / "31_select_v3.py"),
        "--split", "U", "--scores", "v3_one", "--embedding", "dinov2_vits14",
        "--budgets", "8", "--out", "sel_one",
    ], env=env, check=True)
    sel_b, _ = read_selection(splits_dir / "sel_one" / "cb-strat-qbc-div_8.txt")
    sel_b_mild, _ = read_selection(splits_dir / "sel_one" / "cb-qbc-div-mildnight_8.txt")
    assert len(sel_b) == 8 and len(set(sel_b)) == 8
    assert len(sel_b_mild) == 8 and len(set(sel_b_mild)) == 8
    assert (splits_dir / "sel_one" / "stats_v3.csv").exists()


def test_is_train_run_complete_and_resume_ckpt(tmp_path):
    sys.path.insert(0, str(Path("scripts/cloud/colab").resolve()))
    import colab_utils

    def _write_dummy_pth(path: Path, tag: str = "ckpt") -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(path, "w") as zf:
            zf.writestr("archive/data.pkl", tag.encode("utf-8"))
        return path

    runs_dir = tmp_path / "runs"
    models_dir = tmp_path / "models" / "ds_rfdetr_m"
    run_key = "ds_rfdetr_m-cb-strat-qbc-div_10000-colab-s0"

    # Case 1: Interrupted epoch-2 run (checkpoint_best_ema.pth + checkpoint.pth exist, no summary.json)
    r1_id = f"20261210-113520_train_{run_key}"
    r1_dir = runs_dir / r1_id
    m1_dir = models_dir / r1_id
    r1_dir.mkdir(parents=True)
    (r1_dir / "config.yaml").write_text("model:\n  train:\n    epochs: 20\n", encoding="utf-8")
    _write_dummy_pth(m1_dir / "checkpoint_best_ema.pth", "ema-ep2")
    ckpt1 = _write_dummy_pth(m1_dir / "checkpoint.pth", "resume-ep2")

    done1, best1 = colab_utils.is_train_run_complete(runs_dir, models_dir, run_key, min_epochs=20)
    assert (done1, best1) == (False, None)
    assert colab_utils.find_latest_resume_ckpt(models_dir, run_key) == ckpt1

    # Case 2: Explicitly interrupted summary.json must still return (False, None)
    (r1_dir / "summary.json").write_text('{"status": "interrupted"}', encoding="utf-8")
    assert colab_utils.is_train_run_complete(runs_dir, models_dir, run_key, min_epochs=20) == (False, None)

    # Case 3: Newer dir has corrupt 0-byte checkpoint.pth -> falls back; numeric checkpoints sorted desc
    r2_id = f"20261210-120000_train_{run_key}"
    r2_dir = runs_dir / r2_id
    m2_dir = models_dir / r2_id
    r2_dir.mkdir(parents=True)
    m2_dir.mkdir(parents=True)
    (m2_dir / "checkpoint.pth").write_bytes(b"")  # corrupt
    assert colab_utils.find_latest_resume_ckpt(models_dir, run_key) == ckpt1

    _write_dummy_pth(m2_dir / "checkpoint0002.pth", "ep2")
    ep5 = _write_dummy_pth(m2_dir / "checkpoint0005.pth", "ep5")
    assert colab_utils.find_latest_resume_ckpt(models_dir, run_key) == ep5

    # Case 4: Under-target completed run (epochs: 2 < min_epochs: 20)
    (r2_dir / "config.yaml").write_text("model:\n  train:\n    epochs: 2\n", encoding="utf-8")
    (r2_dir / "summary.json").write_text('{"status": "ok"}', encoding="utf-8")
    best2 = _write_dummy_pth(m2_dir / "checkpoint_best_ema.pth", "ema-ep2-ok")
    assert colab_utils.is_train_run_complete(runs_dir, models_dir, run_key, min_epochs=20) == (False, None)
    assert colab_utils.is_train_run_complete(runs_dir, models_dir, run_key, min_epochs=2) == (True, best2)

    # Case 5: Genuinely completed 20-epoch run
    r3_id = f"20261210-180000_train_{run_key}"
    r3_dir = runs_dir / r3_id
    m3_dir = models_dir / r3_id
    r3_dir.mkdir(parents=True)
    (r3_dir / "config.yaml").write_text("model:\n  train:\n    epochs: 20\n", encoding="utf-8")
    (r3_dir / "summary.json").write_text('{"status": "ok"}', encoding="utf-8")
    best3 = _write_dummy_pth(m3_dir / "checkpoint_best_ema.pth", "ema-ep20")
    (r3_dir / "checkpoint_path.txt").write_text(str(best3), encoding="utf-8")
    assert colab_utils.is_train_run_complete(runs_dir, models_dir, run_key, min_epochs=20) == (True, best3)

    # Case 6: Strict suffix check (colab-s00 must not match colab-s0)
    r4_dir = runs_dir / f"20261210-190000_train_{run_key}0"
    m4_dir = models_dir / f"20261210-190000_train_{run_key}0"
    r4_dir.mkdir(parents=True)
    (r4_dir / "summary.json").write_text('{"status": "ok"}', encoding="utf-8")
    _write_dummy_pth(m4_dir / "checkpoint_best_ema.pth", "s00")
    assert colab_utils.is_train_run_complete(runs_dir, models_dir, run_key, min_epochs=20) == (True, best3)
    assert colab_utils.is_train_run_complete(runs_dir, models_dir, f"{run_key}_missing") == (False, None)

    # Case 7: RF-DETR 1.13 Lightning periodic checkpoints (checkpoint_<epoch>.ckpt & last.ckpt)
    import os
    import time

    r5_dir = tmp_path / "lightning_models" / f"20261210-200000_train_{run_key}"
    ckpt_0 = _write_dummy_pth(r5_dir / "checkpoint_0.ckpt", "lt-ep0")
    ckpt_4 = _write_dummy_pth(r5_dir / "checkpoint_4.ckpt", "lt-ep4")
    last_ckpt = _write_dummy_pth(r5_dir / "last.ckpt", "lt-last")
    # Default: prefer last.ckpt when periodic checkpoints are not >5s newer
    assert colab_utils.find_latest_resume_ckpt(tmp_path / "lightning_models", run_key) == last_ckpt
    # When checkpoint_4.ckpt is >5s newer than a stale last.ckpt, pick checkpoint_4.ckpt
    now = time.time()
    os.utime(last_ckpt, (now - 30, now - 30))
    os.utime(ckpt_4, (now, now))
    assert colab_utils.find_latest_resume_ckpt(tmp_path / "lightning_models", run_key) == ckpt_4

    # Pruning removes strictly older periodic checkpoints but preserves active/last/best files
    extra_pth = _write_dummy_pth(r5_dir / "checkpoint0002.pth", "old-pth")
    best_lt = _write_dummy_pth(r5_dir / "checkpoint_best_ema.pth", "lt-best")
    removed = colab_utils.prune_old_periodic_ckpts(tmp_path / "lightning_models", run_key, keep_ckpt=ckpt_4)
    assert set(removed) == {ckpt_0, extra_pth}
    assert ckpt_4.exists() and last_ckpt.exists() and best_lt.exists()

    # Case 8: is_eval_cache_fresh checks training completion AND mtime >= max(best_ckpt, summary.json)
    t_pq = tmp_path / "T_orig.parquet"
    ids = ["im0", "im1"]
    PredictionCache.from_records(
        [{"image_id": "im0", "boxes": np.array([[10, 10, 40, 40]], np.float32),
          "scores": np.array([0.9], np.float32), "labels": np.array([2], np.int64)}],
        {"member": "ds_rfdetr_m"},
        ids,
    ).write(t_pq)
    # Incomplete run -> always stale
    assert not colab_utils.is_eval_cache_fresh(
        runs_dir, models_dir, run_key, t_pq, expected_images=2, min_epochs=25
    )[0]
    # Bump summary.json newer than t_pq (simulating resumed run whose best_ckpt came from earlier session)
    sum3 = r3_dir / "summary.json"
    os.utime(best3, (now - 20, now - 20))
    os.utime(t_pq, (now - 10, now - 10))
    os.utime(sum3, (now, now))
    assert not colab_utils.is_eval_cache_fresh(
        runs_dir, models_dir, run_key, t_pq, expected_images=2, min_epochs=20
    )[0]
    os.utime(t_pq, (now + 5, now + 5))
    assert colab_utils.is_eval_cache_fresh(
        runs_dir, models_dir, run_key, t_pq, expected_images=2, min_epochs=20
    )[0]

    # Verify scripts/10_train.py exposes --out-dir
    train_script = Path("scripts/10_train.py").read_text(encoding="utf-8")
    assert '"--out-dir"' in train_script


def test_resume_train_notebook_requirements():
    nb_path = Path("notebooks/05_resume_train_colab.ipynb")
    assert nb_path.exists()
    raw = nb_path.read_text(encoding="utf-8")
    assert "ghp_" not in raw
    assert "git commit" not in raw
    assert "git push" not in raw
    assert "wget " not in raw
    assert "colab_pins.txt" not in raw

    data = json.loads(raw)
    assert data["nbformat"] == 4
    code_src = "\n".join("".join(c["source"]) for c in data["cells"] if c["cell_type"] == "code")
    for req in (
        "is_train_run_complete",
        "is_eval_cache_fresh",
        "find_latest_resume_ckpt",
        "prune_old_periodic_ckpts",
        "--out-dir",
        'DRIVE_ROOT = "/content/drive/MyDrive/ai20k_hardsel"',
        "MAX_EPOCHS_THIS_SESSION = 5",
        "--max-session-epochs",
        "ok_codes=(0, 42)",
        ".colab_write_check",
        "DOWNLOAD_ZIP_WHEN_DONE = True",
        "FORCE_DOWNLOAD_PARTIAL_ZIP = False",
        "yusei_results_final_",
    ):
        assert req in code_src, f"Missing {req} in 05_resume_train_colab.ipynb"


def test_validate_100pct_notebook_requirements():
    nb_path = Path("notebooks/06_validate_100pct_colab.ipynb")
    assert nb_path.exists()
    raw = nb_path.read_text(encoding="utf-8")
    assert "ghp_" not in raw
    assert "git commit" not in raw
    assert "git push" not in raw
    assert "wget " not in raw
    assert "nguyendinhphu2004" not in raw

    data = json.loads(raw)
    assert data["nbformat"] == 4
    code_src = "\n".join("".join(c["source"]) for c in data["cells"] if c["cell_type"] == "code")
    for req in (
        "TASK_MODE",
        "1_train_rnd_s0_and_bootstrap",
        "2_train_ours_seed1_and_bootstrap",
        "3_bootstrap_only",
        "40_compare_eval.py",
        "MAX_EPOCHS_THIS_SESSION = 5",
        "--max-session-epochs",
        "ok_codes=(0, 42)",
        "yusei_results_100pct_bootstrap.zip",
    ):
        assert req in code_src, f"Missing {req} in 06_validate_100pct_colab.ipynb"


def test_session_epoch_tracker_and_run_context_paused(tmp_path):
    import csv
    import subprocess
    from types import SimpleNamespace
    from hardsel.models.common import SessionEpochLimitReached, SessionEpochTracker
    from hardsel.utils.run import RunContext

    sys.path.insert(0, str(Path("scripts/cloud/colab").resolve()))
    import colab_utils

    # Case 1: Resuming at epoch 2 with max_session_epochs=5 stops after epoch 6 (completed 7/20)
    t1 = SessionEpochTracker(max_session_epochs=5, total_epochs=20)
    trainer = SimpleNamespace(sanity_checking=True, current_epoch=2, should_stop=False)
    assert t1.on_epoch_end(trainer) is False
    assert t1.ran_epochs == 0

    trainer.sanity_checking = False
    for ep in range(2, 6):
        trainer.current_epoch = ep
        assert t1.on_epoch_end(trainer) is False
        assert trainer.should_stop is False
    trainer.current_epoch = 6
    assert t1.on_epoch_end(trainer) is True
    assert trainer.should_stop is True
    assert t1.stopped_early is True
    assert t1.completed_epochs == 7

    # Case 2: Resuming at epoch 15 with 5 remaining finishes epoch 20 cleanly without early stop
    t2 = SessionEpochTracker(max_session_epochs=5, total_epochs=20)
    trainer2 = SimpleNamespace(sanity_checking=False, current_epoch=15, should_stop=False)
    for ep in range(15, 20):
        trainer2.current_epoch = ep
        assert t2.on_epoch_end(trainer2) is False
    assert trainer2.should_stop is False
    assert t2.stopped_early is False
    assert t2.completed_epochs == 20

    # Case 3: RunContext records status == "paused" without error traceback; is_train_run_complete -> False
    runs_dir = tmp_path / "runs"
    models_dir = tmp_path / "models" / "ds_rfdetr_m"
    run_key = "ds_rfdetr_m-cb-strat-qbc-div_10000-colab-s0"
    tag = run_key
    with pytest.raises(SessionEpochLimitReached):
        with RunContext("train", config={"model": {"train": {"epochs": 20}}}, tag=tag, runs_dir=runs_dir) as run:
            paused_dir = models_dir / run.run_id
            paused_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(paused_dir / "checkpoint_best_ema.pth", "w") as zf:
                zf.writestr("archive/data.pkl", b"ema-ep7")
            run.main_metric = "paused 7/20ep (resume ready)"
            raise SessionEpochLimitReached(7, 20, paused_dir)

    rdirs = list(runs_dir.glob(f"*_train_{run_key}"))
    assert len(rdirs) == 1
    summary = json.loads((rdirs[0] / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "paused"
    assert "error" not in summary
    with open(runs_dir / "index.csv", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1 and rows[0]["status"] == "paused"
    assert colab_utils.is_train_run_complete(runs_dir, models_dir, run_key, min_epochs=20) == (False, None)

    # Case 4: run_cmd(..., ok_codes=(0, 42)) returns 42 without raising
    rc = colab_utils.run_cmd([sys.executable, "-c", "import sys; sys.exit(42)"], ok_codes=(0, 42))
    assert rc == 42
    with pytest.raises(subprocess.CalledProcessError):
        colab_utils.run_cmd([sys.executable, "-c", "import sys; sys.exit(42)"])

    assert '"--max-session-epochs"' in Path("scripts/10_train.py").read_text(encoding="utf-8")


def test_locked_v3_selections_integrity():
    from hardsel.models.common import read_selection

    sel_dir = Path("data/splits/selections_v3")
    for fname in ("cb-strat-qbc-div_10000.txt", "cb-qbc-div-mildnight_10000.txt"):
        ids, name = read_selection(sel_dir / fname)
        assert len(ids) == 10000 and len(set(ids)) == 10000
        assert name == Path(fname).stem

    stats_df = pd.read_csv(sel_dir / "stats_v3.csv")
    assert len(stats_df) == 2
    assert set(stats_df["list"]) == {"cb-strat-qbc-div_10000", "cb-qbc-div-mildnight_10000"}
