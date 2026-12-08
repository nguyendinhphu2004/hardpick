"""Data: BDD100K -> tables + COCO conversion, splits, and the unified prediction cache (ImageDets)."""
from .bdd import CLASS_TO_ID, gt_dict, parse_bdd2018
from .coco import to_coco, write_coco
from .predictions import COLUMNS, ImageDets, PredictionCache
from .splits import (build_groups, check_disjoint, group_stratified_take, make_splits, name_prefix,
                     stratified_take)

__all__ = ["CLASS_TO_ID", "COLUMNS", "ImageDets", "PredictionCache", "build_groups", "check_disjoint",
           "group_stratified_take", "gt_dict", "make_splits", "name_prefix", "parse_bdd2018",
           "stratified_take", "to_coco", "write_coco"]
