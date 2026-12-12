"""Data readers for the HardPick webapp, bound to the active workspace (workspace.py).

Nothing is simulated in this module. For the BDD demo project the sources are (all under the v2 folder):
  research/data/splits/*            splits, locked selection lists (manifest.json, stats.csv)
  research/data/processed/*         BDD100K image table (time of day, weather), near-duplicate pairs
  research/outputs/scores/*         committee scores per image (U_scores_q3) and per object (U_objects_q3)
  research/outputs/cache/*          raw predictions of the three committee members
  research/analysis/tables/*   mAP tables of Q5 / Q6 / Q5d
  research/outputs/runs/*           run logs (GPU time)
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from workspace import NoData, Workspace

ROOT = Path(__file__).resolve().parents[2]  # .../v2

# The data readers below all go through the ACTIVE workspace: the one of the project that is open in the app.
# app.py installs the provider; there is no module-level data, so projects cannot see each other's files.
_provider: Callable[[], Workspace | None] = lambda: None


def set_provider(fn: Callable[[], Workspace | None]) -> None:
    global _provider
    _provider = fn


def ws() -> Workspace:
    w = _provider()
    if w is None:
        raise NoData("this project has no data behind it")
    return w

CLASSES = ["pedestrian", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle", "traffic light", "traffic sign"]
RARE = ["pedestrian", "rider", "motorcycle", "bicycle"]
MEMBERS = [("c1_frcnn", "Faster R-CNN v2", "Two-stage · torchvision"), ("c2_yolox", "YOLOX-m", "One-stage · Megvii"),
           ("c3_dfine", "D-FINE-M", "Transformer (DETR) · D-FINE")]
COCO_NAME = {0: "person", 2: "car", 3: "motorcycle", 5: "bus", 6: "train", 7: "truck", 1: "bicycle", 9: "traffic light", 11: "stop sign"}
COCO80 = (0, -1, 2, 7, 5, 6, 3, 1, 9, 11)  # project class k <- COCO class (src/hardsel/models/common.py)

# Method catalogue. `id` is the list prefix in research/data/splits/selections (<id>_10000).
METHODS = {
    "rnd": dict(name="Random", badge="Baseline", tone="gray",
                desc="Random draw from the pool. The baseline every other method is compared with.",
                params=["Fixed seed per list (3 independent draws at 10,000 images)"]),
    "rnd-isobox": dict(name="Random, same box count", badge="Control", tone="gray",
                       desc="Random images, added until the total box count equals Hard-then-diverse. Separates 'more boxes' from 'harder images'.",
                       params=["Seed 100; stops when the GT box total matches CMT-DIV @10k"]),
    "cnt": dict(name="Most objects", badge="Control", tone="gray",
                desc="Ranks images by how many objects the committee detects. If hard-image selection only wins by picking crowded images, this wins too.",
                params=["Mean over the 3 models of boxes with calibrated score ≥ 0.5"]),
    "ent": dict(name="One model's uncertainty", badge="Single model", tone="gray",
                desc="Ranks images by the binary entropy of D-FINE alone, the usual single-model baseline.",
                params=["Mean binary entropy of D-FINE boxes with calibrated score ≥ 0.3"]),
    "div": dict(name="Diversity only", badge="Single signal", tone="gray",
                desc="Ignores difficulty: k-means on DINOv2 embeddings, takes the image nearest each centre.",
                params=["K = budget clusters on the whole pool (DINOv2 ViT-S/14)", "One image per cluster, nearest to the centre"]),
    "cmt": dict(name="Committee disagreement", badge="Validated", tone="gray",
                desc="Takes the images the three detectors disagree on most, with no diversity step.",
                params=["Group boxes of the 3 models at IoU ≥ 0.55", "Object disagreement = JSD of class distributions + 0.5 × localization spread × top confidence", "Image score = mean of the 5 most disputed objects"]),
    "cmt-div": dict(name="Hard, then diverse", badge="Validated", tone="gray",
                    desc="Takes twice the budget of the hardest images, then clusters them to drop near-identical ones.",
                    params=["Take 2 × budget images with the highest committee disagreement", "k-means with K = budget, keep the hardest image per cluster"]),
    "div-cmt": dict(name="Scene coverage, then hard", badge="Validated", tone="green",
                    desc="Splits the pool into 100 scene types, shares the budget by size and difficulty, takes the most disputed images in each.",
                    params=["100 scene clusters (k-means on DINOv2)", "Drop 2% of images farthest from each centre", "Cluster share ∝ size^0.5 × difficulty^0.5"]),
    "cmt-n": dict(name="Disagreement per object", badge="Exploratory", tone="gray",
                  desc="Like Hard-then-diverse, but scores an image by the mean disagreement per object, so crowded images get no bonus.",
                  params=["Image score = mean disagreement over committee objects (no top-5 padding)", "Then selected like Hard-then-diverse"]),
    "div-cmt-h": dict(name="Hierarchical scene coverage", badge="Exploratory", tone="gray",
                      desc="Three-level k-means (5,000 / 500 / 50) with a balanced budget split, hardest image in each leaf.",
                      params=["Hierarchical k-means on DINOv2", "Budget shared evenly down the tree", "Highest committee disagreement per leaf"]),
    "div-cmt-s": dict(name="Scene coverage, SigLIP 2", badge="Exploratory", tone="gray",
                      desc="The same selection as Scene coverage, then hard, with SigLIP 2 image embeddings instead of DINOv2.",
                      params=["google/siglip2-base-patch16-224", "Everything else identical to Scene coverage, then hard"]),
    "obj-cmt": dict(name="Object-concept coverage", badge="Exploratory", tone="orange",
                    desc="Groups committee objects into 490 kinds (concepts), covers every kind, then favours kinds the committee disagrees on.",
                    params=["Object crops with short side ≥ 8 px, DINOv2 ViT-S/14", "Concepts per class = √n / 4, clipped to 8–128", "Concept difficulty D ∈ [1, 2] from mean disagreement",
                            "Greedy: cover every concept, then reduce Σ D / images per concept"]),
    "div-e": dict(name="Diversity, e-means", badge="Stopped", tone="gray",
                  desc="Diversity-only selection with Meta's e-means clustering. Stopped before training: it did not reduce singleton clusters.", params=["See research/analysis/Q5c_dive.md"]),
}
# Q5 run name -> locked list
Q5_LIST = {"rnd-s0": "rnd-s0_10000", "rnd-s1": "rnd-s1_10000", "rnd-s2": "rnd-s2_10000", "cmt-div-s0": "cmt-div_10000", "cmt-div-s1": "cmt-div_10000",
           "cmt": "cmt_10000", "cnt": "cnt_10000", "ent": "ent_10000", "div": "div_10000", "rnd-isobox": "rnd-isobox_10000",
           "div-cmt-s0": "div-cmt_10000", "div-cmt-s1": "div-cmt_10000"}


def method_of(list_name: str) -> str:
    base = list_name.rsplit("_", 1)[0]
    return "rnd" if base.startswith("rnd-s") else base


def budget_of(list_name: str) -> int:
    return int(list_name.rsplit("_", 1)[1])


def read_ids(path: Path) -> list[str]:
    return [x for x in path.read_text().split() if x]


def splits() -> dict[str, list[str]]:
    return ws().splits()


def images() -> pd.DataFrame:
    return ws().images()


def image_file(image_id: str) -> Path:
    return ws().image_file(image_id)


def near_duplicates() -> pd.DataFrame:
    return ws().near_duplicates()


def boxes() -> pd.DataFrame:
    return ws().boxes()


def scores() -> pd.DataFrame:
    return ws().scores()


def objects() -> pd.DataFrame:
    """Committee objects (p_max >= 0.5) of every pool image, sorted by image."""
    return ws().objects()


def object_index() -> dict[str, tuple[int, int]]:
    return ws().object_index()


def stats() -> pd.DataFrame:
    return ws().stats()


def manifest() -> dict:
    return ws().manifest()


def selection(list_name: str) -> list[str]:
    return ws().selection(list_name)


def count_matching() -> dict:
    return ws().count_matching()


def runs_dir() -> Path:
    return ws().runs_dir


def table(name: str) -> pd.DataFrame:
    return ws().table(name)


def table_exists(name: str) -> bool:
    return ws().table_exists(name)


# ---------------------------------------------------------------- results (T mAP)

_RUN_COLS = ["list", "run", "seed", "mAP", "AP50", "mAP_night", "mAP_rainy_snowy", "mAP_dense", "AP_rare", "phase"]


def runs() -> pd.DataFrame:
    """One row per trained model: list, seed, T mAP and friends (percent). BDD: Q5 + Q6 + Q5d tables."""
    w = ws()

    def make():
        if w.kind != "bdd":
            return pd.DataFrame(columns=_RUN_COLS)
        rows = []
        q5 = w.table("Q5_runs.csv")
        for _, r in q5.iterrows():
            seed = int(r.run.rsplit("-s", 1)[1]) if "-s" in r.run and r.run[-1].isdigit() else 0
            rows.append(dict(list=Q5_LIST[r.run], run=r.run, seed=seed, mAP=r.mAP, AP50=r.AP50, mAP_night=r.mAP_night,
                             mAP_rainy_snowy=r.mAP_rainy_snowy, mAP_dense=r.mAP_dense, AP_rare=r.AP_rare, phase="Q5"))
        q = w.table("Q6_Q5d_runs.csv")
        for _, r in q[q.status == "ok"].iterrows():
            if pd.isna(r.get("T_mAP")):
                continue
            row = dict(list=r.train_list, run=r.tag, seed=int(r.seed), mAP=r.T_mAP, AP50=r.T_AP50, phase=r.phase.upper(),
                       **{f"AP_cls{i}": r[f"T_AP_cls{i}"] for i in range(10)})
            rows.append(row)
        return pd.DataFrame(rows)
    return w._cached("runs", make)


def per_class_q5() -> pd.DataFrame:
    w = ws()

    def make():
        pc = pd.read_csv(w.tables_dir / "Q5_per_class.csv", index_col=0)
        f = w.tables_dir / "Q5d_per_class.csv"
        if f.exists():  # exploratory Q5d methods, same class order as Q5
            q5d = pd.read_csv(f, index_col=0)
            pc = pc.join(q5d[[c for c in q5d.columns if c not in pc.columns]])
        return pc
    return w._cached("per_class_q5", make)


def slices_vs_rnd() -> pd.DataFrame:
    return ws().table("Q5_slices_vs_rnd.csv")


def rnd_ratio(list_name: str) -> list[float]:
    """Box counts of the rare classes relative to the random list of the same budget (seed 0)."""
    st = stats()
    ref = st.loc[f"rnd-s0_{budget_of(list_name)}"]
    return [round(float(st.loc[list_name][f"n_{c}"] / ref[f"n_{c}"]), 2) for c in RARE]


def gpu_hours() -> float:
    return ws().gpu_hours()


def member_hours() -> dict[str, float]:
    return ws().member_hours()


# ---------------------------------------------------------------- committee predictions of one image

def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x1 = np.maximum(a[0], b[:, 0]); y1 = np.maximum(a[1], b[:, 1]); x2 = np.minimum(a[2], b[:, 2]); y2 = np.minimum(a[3], b[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - inter
    return inter / np.maximum(ua, 1e-9)


def member_preds(ids: list[str]) -> dict[str, pd.DataFrame]:
    """Boxes of the 3 members for the given images (original view), read lazily from the prediction cache."""
    return ws().member_preds(ids)


def histogram(values: np.ndarray, bins: int = 20, hi: float = 0.8) -> list[int]:
    return np.histogram(np.clip(values, 0, hi - 1e-9), bins=bins, range=(0, hi))[0].tolist()
