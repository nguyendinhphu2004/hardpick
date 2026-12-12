"""P1: BDD100K labels -> research/data/processed/{images,boxes}.parquet (single source of truth for GT).

    .venvs/core/Scripts/python.exe research/scripts/02_prepare_data.py [--config configs/data.yaml] [key=value ...]
"""
from __future__ import annotations

import argparse

from hardsel.data import parse_bdd2018
from hardsel.utils import RunContext, get_paths, load_config


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)

    with RunContext("prepare_data", config=cfg) as run:
        paths = get_paths()
        labels_root = paths.get("labels", paths["data_raw"] / "labels" / "100k")
        run.log.info("parsing %s labels from %s", cfg["label_source"], labels_root)
        images, boxes = parse_bdd2018(labels_root, cfg["splits_used"], cfg.get("name_map"),
                                      cfg["gt_filter"]["min_box_area"])
        # every image must exist on disk
        missing = [f for f in images["file"] if not (paths["images"] / f).exists()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} label files without image, e.g. {missing[:3]}")

        out = paths["data_processed"]
        out.mkdir(parents=True, exist_ok=True)
        images.to_parquet(out / "images.parquet", index=False)
        boxes.to_parquet(out / "boxes.parquet", index=False)
        m = {
            "n_images": {s: int((images["split"] == s).sum()) for s in cfg["splits_used"]},
            "n_boxes": int(len(boxes)), "n_boxes_valid": int(boxes["valid"].sum()),
            "images_without_gt": int((images["n_gt"] == 0).sum()),
            "boxes_per_class": {cfg["classes"][k]: int(v) for k, v in boxes["label"].value_counts().sort_index().items()},
        }
        run.log_metrics(m)
        run.main_metric = f"images={len(images)} boxes={len(boxes)}"


if __name__ == "__main__":
    main()
