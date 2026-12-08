"""Write COCO detection JSON from the images/boxes tables.

Category ids are 0..9 (project convention, report step 3); torchvision adapters add +1.
file_name is relative to the images root (e.g. "train/<id>.jpg"), so the same JSON works locally
and on Kaggle/Colab with a different images root.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .. import CLASSES

W, H = 1280, 720


def to_coco(images: pd.DataFrame, boxes: pd.DataFrame, description: str = "") -> dict:
    images = images.sort_values("image_id").reset_index(drop=True)
    id_of = {iid: i for i, iid in enumerate(images["image_id"])}
    coco_images = [{"id": id_of[r.image_id], "file_name": r.file, "width": W, "height": H,
                    "bdd_name": r.image_id, "weather": r.weather, "scene": r.scene,
                    "timeofday": r.timeofday} for r in images.itertuples()]
    bx = boxes[boxes["image_id"].isin(id_of)]
    anns = []
    for k, r in enumerate(bx.itertuples()):
        w, h = float(r.x2 - r.x1), float(r.y2 - r.y1)
        anns.append({"id": k, "image_id": id_of[r.image_id], "category_id": int(r.label),
                     "bbox": [round(float(r.x1), 2), round(float(r.y1), 2), round(w, 2), round(h, 2)],
                     "area": round(w * h, 2), "iscrowd": 0,
                     "occluded": bool(r.occluded), "truncated": bool(r.truncated)})
    return {"info": {"description": description or "BDD100K (2018 labels) -> 10-class COCO",
                     "version": "hardsel-0.1"},
            "licenses": [{"name": "BDD100K license (UC Regents), non-commercial research",
                          "url": "http://dl.yf.io/bdd100k/LICENSE.txt"}],
            "categories": [{"id": i, "name": c, "supercategory": "bdd"} for i, c in enumerate(CLASSES)],
            "images": coco_images, "annotations": anns}


def write_coco(coco: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(coco, f)
