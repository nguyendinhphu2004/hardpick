import json

import numpy as np
import pandas as pd

from hardsel.data import build_groups, make_splits, to_coco
from hardsel.data.bdd import _parse_file


def _images(n_train=400, n_val=100, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for split, n in (("train", n_train), ("val", n_val)):
        for k in range(n):
            pre = f"{split[0]}{k // 3:07x}"  # 3 images per "session" prefix
            rows.append({"image_id": f"{pre}-{k:08x}", "split": split, "file": f"{split}/x.jpg",
                         "timeofday": rng.choice(["day", "night"]), "weather": rng.choice(["clear", "rainy"]),
                         "n_gt": 5})
    return pd.DataFrame(rows)


def test_groups_merge_prefix_and_near_duplicates():
    ids = ["aaa-1", "aaa-2", "bbb-1", "ccc-1"]
    pairs = pd.DataFrame({"image_a": ["bbb-1"], "image_b": ["ccc-1"], "hamming": [2]})
    g = build_groups(ids, pairs, 4)
    assert g["aaa-1"] == g["aaa-2"] and g["bbb-1"] == g["ccc-1"] and g["aaa-1"] != g["bbb-1"]
    g2 = build_groups(ids, pairs.assign(hamming=6), 4)
    assert g2["bbb-1"] != g2["ccc-1"]


def test_group_split_never_breaks_groups():
    im = _images()
    groups = build_groups(im["image_id"])
    cfg = {"seed": 0, "stratify_by": ["timeofday", "weather"],
           "train_source": {"L0": 60, "R_train": 120}, "val_source": {"V": 30}}
    a = make_splits(im, cfg, groups)
    assert (a.groupby(groups.reindex(a.index)).nunique() == 1).all()
    assert set(a.unique()) == {"L0", "R_train", "pool", "V", "T"}
    assert abs((a == "L0").sum() - 60) <= 4 * 3  # overshoot <= one group (3 imgs) per stratum (4)


def test_parse_2018_and_coco(tmp_path):
    lab = {"name": "abc-1", "attributes": {"weather": "clear", "scene": "highway", "timeofday": "night"},
           "frames": [{"objects": [
               {"category": "person", "attributes": {"occluded": True, "truncated": False},
                "box2d": {"x1": 0, "y1": 0, "x2": 40, "y2": 40}},
               {"category": "traffic light", "attributes": {}, "box2d": {"x1": 0, "y1": 0, "x2": 5, "y2": 10}},
               {"category": "lane/single white", "poly2d": []}]}]}
    p = tmp_path / "abc-1.json"
    p.write_text(json.dumps(lab))
    row, boxes = _parse_file((str(p), "train", {"person": "pedestrian"}, 1024.0))
    assert row["n_gt"] == 2 and row["n_gt_valid"] == 1 and row["count_pedestrian"] == 1
    assert boxes[0]["label"] == 0 and boxes[1]["valid"] is False
    coco = to_coco(pd.DataFrame([row]), pd.DataFrame(boxes))
    assert len(coco["images"]) == 1 and len(coco["annotations"]) == 2
    assert coco["annotations"][0]["bbox"] == [0.0, 0.0, 40.0, 40.0]
