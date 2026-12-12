"""coco_boot must reproduce pycocotools exactly (weights 1) and treat weight 2 as a duplicated image."""
import contextlib
import io

import numpy as np
import pytest

pytest.importorskip("pycocotools")
from pycocotools.coco import COCO  # noqa: E402
from pycocotools.cocoeval import COCOeval  # noqa: E402

from hardsel.evaluation.coco_boot import evaluate_dets, pack_cocoeval, weighted_ap  # noqa: E402


def _synthetic(n_img=12, seed=0, dup=None):
    rng = np.random.default_rng(seed)
    images, anns, dets = [], [], []
    src = list(range(n_img)) + ([dup] if dup is not None else [])
    gts = {}
    for i in range(n_img):
        g = []
        for _ in range(rng.integers(0, 6)):
            x, y, w, h = rng.uniform(0, 500), rng.uniform(0, 300), rng.uniform(8, 120), rng.uniform(8, 120)
            g.append((int(rng.integers(0, 3)), [x, y, w, h]))
        d = []
        for c, b in g:
            if rng.random() < 0.8:
                j = np.array(b) + rng.normal(0, 4, 4)
                d.append((c if rng.random() < 0.85 else int(rng.integers(0, 3)), j.tolist(), float(rng.random())))
        for _ in range(rng.integers(0, 4)):
            d.append((int(rng.integers(0, 3)), [rng.uniform(0, 500), rng.uniform(0, 300), 40.0, 40.0],
                      float(rng.random())))
        gts[i] = (g, d)
    aid = 1
    for new_id, i in enumerate(src):
        images.append({"id": new_id, "width": 640, "height": 480})
        g, d = gts[i]
        for c, b in g:
            anns.append({"id": aid, "image_id": new_id, "category_id": c, "bbox": b, "area": b[2] * b[3],
                         "iscrowd": 0})
            aid += 1
        for c, b, s in d:
            dets.append({"image_id": new_id, "category_id": c, "bbox": b, "score": s})
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = {"images": images, "annotations": anns, "categories": [{"id": k} for k in range(3)]}
        gt.createIndex()
    return gt, dets, [im["id"] for im in images]


def _official(gt, dets, ids):
    with contextlib.redirect_stdout(io.StringIO()):
        ev = COCOeval(gt, gt.loadRes(dets), "bbox")
        ev.params.imgIds = ids
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return ev.stats


def test_weights_one_reproduce_pycocotools():
    gt, dets, ids = _synthetic()
    pack = pack_cocoeval(evaluate_dets(gt, dets, ids))
    r = weighted_ap(pack)
    s = _official(gt, dets, ids)
    assert r["mAP"] == pytest.approx(s[0], abs=1e-9)
    assert r["AP50"] == pytest.approx(s[1], abs=1e-9)


def test_weight_two_equals_duplicated_image():
    gt, dets, ids = _synthetic()
    pack = pack_cocoeval(evaluate_dets(gt, dets, ids))
    w = np.ones(len(ids))
    w[3] = 2
    w[5] = 0
    gt2, dets2, ids2 = _synthetic(dup=3)
    keep = [i for i in ids2 if i != 5]
    s = _official(gt2, [d for d in dets2 if d["image_id"] != 5], keep)
    assert weighted_ap(pack, w)["mAP"] == pytest.approx(s[0], abs=1e-9)


def test_torch_pack_equals_numpy():
    torch = pytest.importorskip("torch")
    from hardsel.evaluation.coco_boot import TorchPack

    gt, dets, ids = _synthetic(n_img=30, seed=1)
    pack = pack_cocoeval(evaluate_dets(gt, dets, ids))
    tp = TorchPack(pack, "cuda" if torch.cuda.is_available() else "cpu")
    for s in range(5):
        w = np.bincount(np.random.default_rng(s).integers(0, len(ids), len(ids)), minlength=len(ids)).astype(float)
        assert tp.weighted_ap(w)["mAP"] == pytest.approx(weighted_ap(pack, w)["mAP"], abs=1e-12)
