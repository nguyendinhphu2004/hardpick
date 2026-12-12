"""Simulated data for the HardPick web app.

Numbers marked REAL come from the v2 experiments (research/analysis, research/data/splits/selections/stats.csv).
Everything else is simulated so the UI can be built before the backend is wired to the pipeline.
"""
import math

PROJECT = {
    "name": "Urban dashcam",
    "round": 3,
    "pool_total": 70_000,
    "available": 55_500,
    "labeled": 12_500,
    "labeled_boxes": 230_000,
    "test_set": 2_000,
    "gpu_hours_used": 7.2,
    "gpu_hours_quota": 40,
    "box_budget_used": 230_000,
    "box_budget_total": 500_000,
    "best_model": {"name": "M2", "map": 28.6},
}

STEPS = [
    {"key": "pool", "title": "Image pool", "desc": "Ingest, dedupe, hold out test set", "status": "done"},
    {"key": "committee", "title": "Committee scoring", "desc": "3 detectors × original + flipped", "status": "done"},
    {"key": "select", "title": "Selection", "desc": "10,000 images · concept coverage", "status": "done"},
    {"key": "review", "title": "Review", "desc": "312 / 10,000 reviewed", "status": "active"},
    {"key": "labeling", "title": "Labeling", "desc": "Export package, import labels", "status": "todo"},
    {"key": "evaluate", "title": "Train & evaluate", "desc": "Compare with previous model", "status": "todo"},
]

ROUNDS = [
    {"id": 3, "method": "obj", "images": 10_000, "boxes": 258_700, "boxes_estimated": True, "label_status": "review", "model": None, "night": 27.2},
    {"id": 2, "method": "divcmt", "images": 10_000, "boxes": 184_600, "boxes_estimated": False, "label_status": "done", "model": {"name": "M2", "map": 28.6}, "night": 33.5},
    {"id": 1, "method": "rnd", "images": 2_500, "boxes": 45_400, "boxes_estimated": False, "label_status": "done", "model": {"name": "M1", "map": 24.9}, "night": 41.8},
]

ALERTS = [
    {"level": "warn", "text": "The committee cannot see riders or traffic signs (not in COCO). These classes are only selected indirectly.", "link": "/committee", "link_text": "View class mapping"},
    {"level": "warn", "text": "M2 gained least on night images (+2.1 points vs +3.7 overall): round 2 had only 33% night images, the pool has 41%.", "link": "/evaluate", "link_text": "View by slice"},
    {"level": "info", "text": "Hard-image selection helps most on small budgets: at 2,500 images it beat random by 1.7 mAP points in our experiments.", "link": "/select", "link_text": "Configure round"},
]

# REAL: selection methods at 10k on BDD100K (T mAP, GT/img, night share, rare-class box ratios vs RND)
METHODS = [
    {"id": "obj", "name": "Object-concept coverage", "badge": "New", "map": None,
     "desc": "Groups objects into 490 kinds (concepts), covers every kind, then favours kinds the committee disagrees on.",
     "gt": 25.87, "night": 27.2, "rare": [3.08, 3.81, 3.85, 4.09],
     "params": ["Object crops with short side ≥ 8 px, DINOv2 ViT-S/14", "Concepts per class = √n / 4, clipped to 8–128",
                "Concept difficulty D ∈ [1, 2] from mean disagreement", "Greedy: cover every concept, then reduce Σ D / images per concept"]},
    {"id": "divcmt", "name": "Scene coverage, then hard", "badge": "Best validated", "map": 28.24,
     "desc": "Splits the pool into 100 scene types, shares the budget by size and difficulty, takes the most disputed images in each.",
     "gt": 23.20, "night": 33.5, "rare": [1.56, 1.86, 2.01, 1.76],
     "params": ["100 scene clusters (k-means on DINOv2)", "Drop 2% of images farthest from each centre (odd, broken)", "Cluster share ∝ size^0.5 × difficulty^0.5"]},
    {"id": "cmtdiv", "name": "Hard, then diverse", "badge": "Validated", "map": 27.99,
     "desc": "Takes twice the budget of the hardest images, then clusters them to drop near-identical ones.",
     "gt": 23.76, "night": 18.8, "rare": [1.81, 2.07, 2.14, 1.97],
     "params": ["Take 2 × budget images with the highest difficulty", "k-means with clusters = budget, keep the hardest image per cluster"]},
    {"id": "rnd", "name": "Random", "badge": "Baseline", "map": 27.55,
     "desc": "Random draw from the remaining pool. Use it to bootstrap or as a comparison.",
     "gt": 18.24, "night": 40.7, "rare": [1.0, 1.0, 1.0, 1.0], "params": ["Fixed seed, recorded in the round log"]},
]
RARE_NAMES = ["Pedestrian", "Rider", "Motorcycle", "Bicycle"]

# REAL: Q6 budget curve (T mAP, one seed per point; 10k = seed 0 of Q5)
BUDGET_CURVE = [
    {"budget": 2500, "random": 24.86, "hard": 26.52},
    {"budget": 5000, "random": 27.38, "hard": 27.05},
    {"budget": 10000, "random": 27.63, "hard": 28.12},
]

MODELS = [
    {"id": "c1", "name": "Faster R-CNN v2", "kind": "Two-stage · torchvision", "time": "41 min", "boxes": 24.1},
    {"id": "c2", "name": "YOLOX-m", "kind": "One-stage · Megvii", "time": "19 min", "boxes": 21.7},
    {"id": "c3", "name": "D-FINE-M", "kind": "Transformer (DETR) · D-FINE", "time": "27 min", "boxes": 23.0},
]

CLASS_MAP = [
    {"ours": "Pedestrian", "coco": "person", "ok": True},
    {"ours": "Car · Truck · Bus", "coco": "car · truck · bus", "ok": True},
    {"ours": "Train", "coco": "train", "ok": True},
    {"ours": "Motorcycle · Bicycle", "coco": "motorcycle · bicycle", "ok": True},
    {"ours": "Traffic light", "coco": "traffic light", "ok": True},
    {"ours": "Rider", "coco": None, "ok": False, "options": ["person"]},
    {"ours": "Traffic sign", "coco": None, "ok": False, "options": ["stop sign"]},
]

# Simulated shape of the image-difficulty distribution (20 bins over [0, 1])
DIFFICULTY_HIST = [2, 5, 11, 22, 41, 66, 88, 100, 94, 80, 63, 47, 34, 24, 16, 10, 6, 4, 2, 1]


def _rnd(s: float) -> float:
    x = math.sin(s * 9301 + 49297) * 233280
    return x - math.floor(x)


def pool_images(filter_: str):
    kinds = ["free", "free", "lab", "free", "dup", "free", "test", "free", "lab", "free", "free", "dup",
             "free", "lab", "free", "free", "test", "free", "free", "lab", "free", "dup", "free", "free"]
    imgs = []
    for i, k in enumerate(kinds):
        night = (i * 7) % 5 < 2
        rain = i % 6 == 3
        imgs.append({"id": f"IMG-{10231 + i * 377:05d}", "status": k, "night": night, "rain": rain})
    keep = {
        "night": lambda m: m["night"], "day": lambda m: not m["night"], "rain": lambda m: m["rain"],
        "dup": lambda m: m["status"] == "dup",
    }.get(filter_, lambda m: True)
    totals = {"all": 70_000, "night": 28_490, "day": 41_510, "rain": 10_500, "dup": 3_412}
    return {"total": totals.get(filter_, 70_000), "images": [m for m in imgs if keep(m)][:12]}


# REAL: total 490 concepts on 8 pseudo-classes; per-class split simulated
CONCEPT_CLASSES = [
    {"id": "car", "name": "Car", "n": 128, "confuse": "truck 12%, bus 3%"},
    {"id": "pedestrian", "name": "Pedestrian", "n": 96, "confuse": "rider 9% (not in COCO)"},
    {"id": "light", "name": "Traffic light", "n": 84, "confuse": "background / not an object 21%"},
    {"id": "truck", "name": "Truck", "n": 52, "confuse": "car 31%, bus 8%"},
    {"id": "bus", "name": "Bus", "n": 38, "confuse": "truck 26%, train 5%"},
    {"id": "bicycle", "name": "Bicycle", "n": 34, "confuse": "motorcycle 41%"},
    {"id": "motorcycle", "name": "Motorcycle", "n": 32, "confuse": "bicycle 36%"},
    {"id": "train", "name": "Train", "n": 26, "confuse": "bus 22%, truck 18%"},
]


def concepts(cls: str):
    ci = next((i for i, c in enumerate(CONCEPT_CLASSES) if c["id"] == cls), 0)
    out = []
    for i in range(8):
        s = ci * 100 + i
        d = 1.95 - i * 0.07 - _rnd(s) * 0.04
        crops = []
        for j in range(8):
            t = s * 10 + j
            crops.append({"night": _rnd(t) < 0.45, "w": 34 + round(_rnd(t + 1) * 44), "h": 34 + round(_rnd(t + 2) * 44)})
        out.append({
            "id": 100 + ci * 60 + round(_rnd(s + 7) * 50), "objects": round(400 + _rnd(s + 3) * 5200),
            "difficulty": round(d, 2), "in_round": max(3, round(4 + _rnd(s + 4) * 60 * (2.2 - d))),
            "night": round(20 + _rnd(s + 5) * 60), "size_px": round(14 + _rnd(s + 6) * 60),
            "partial": round(25 + _rnd(s + 8) * 40), "loc": round(0.18 + _rnd(s + 9) * 0.25, 2), "crops": crops,
        })
    return {"class": CONCEPT_CLASSES[ci], "concepts": out}


REVIEW_IMAGES = [
    {"id": "IMG-00412", "score": 0.91, "objects": 34, "tags": ["Night", "Rain", "3 rare concepts"], "night": True, "rare": True,
     "boxes": [[8, 46, 18, 22, 1], [30, 50, 10, 16, 0], [44, 48, 8, 20, 1], [62, 52, 14, 12, 0], [80, 44, 12, 26, 1]],
     "rows": [["Motorcycle / bicycle", "0.62 motorcycle", "—", "0.58 bicycle", 0.94], ["Car", "0.91", "0.88", "0.93", 0.05], ["Pedestrian", "0.55", "0.31", "—", 0.71], ["Car", "0.87", "0.90", "0.84", 0.07], ["Truck / car", "0.71 truck", "0.64 car", "0.69 truck", 0.66]],
     "reason": "Two models call object 1 a motorcycle and a bicycle, the third misses it; object 3 is seen by only 2 of 3 models, at night in rain.", "concepts": "#341 bicycle at night, #388 occluded motorcycle"},
    {"id": "IMG-02977", "score": 0.88, "objects": 41, "tags": ["Day", "Busy junction", "Bicycle"], "night": False, "rare": True,
     "boxes": [[6, 50, 12, 18, 0], [22, 44, 8, 24, 1], [36, 52, 16, 14, 0], [58, 46, 9, 22, 1], [74, 54, 18, 12, 0]],
     "rows": [["Car", "0.93", "0.90", "0.95", 0.04], ["Person / bicycle", "0.66 person", "0.52 bicycle", "0.61 person", 0.77], ["Car", "0.89", "0.85", "0.91", 0.06], ["Bicycle", "0.58", "—", "0.49", 0.69], ["Bus", "0.82", "0.79", "0.88", 0.10]],
     "reason": "A person walking a bicycle at a junction: the models split and merge it differently (person / bicycle). Crowded image, 41 objects.", "concepts": "#352 bicycle at a junction"},
    {"id": "IMG-05130", "score": 0.86, "objects": 27, "tags": ["Night", "Glare", "Motorcycle"], "night": True, "rare": True,
     "boxes": [[12, 48, 20, 20, 1], [40, 54, 12, 10, 0], [60, 42, 10, 30, 1], [78, 50, 14, 16, 0]],
     "rows": [["Motorcycle", "0.57", "0.22", "0.61", 0.58], ["Car", "0.90", "0.86", "0.92", 0.05], ["Person / lamp post", "0.51 person", "—", "—", 0.83], ["Car", "0.84", "0.80", "0.79", 0.09]],
     "reason": "Headlight glare makes YOLOX nearly miss the motorcycle; object 3 is seen by one model only (possibly a lamp post).", "concepts": "#394 backlit motorcycle"},
    {"id": "IMG-01748", "score": 0.84, "objects": 19, "tags": ["Dusk", "Occluded bus"], "night": False, "rare": False,
     "boxes": [[10, 30, 34, 40, 1], [50, 50, 12, 14, 0], [68, 48, 10, 18, 1]],
     "rows": [["Bus / truck", "0.74 bus", "0.69 truck", "0.58 truck", 0.72], ["Car", "0.92", "0.88", "0.94", 0.04], ["Pedestrian", "0.63", "0.41", "—", 0.64]],
     "reason": "A half-occluded bus: the models do not agree whether it is a bus or a truck.", "concepts": "#262 occluded bus"},
    {"id": "IMG-06633", "score": 0.83, "objects": 22, "tags": ["Day", "Distant pedestrians"], "night": False, "rare": False,
     "boxes": [[14, 50, 5, 12, 1], [24, 50, 5, 12, 1], [46, 52, 18, 14, 0], [72, 48, 6, 14, 1]],
     "rows": [["Pedestrian", "0.52", "—", "0.47", 0.70], ["Pedestrian", "0.49", "0.38", "—", 0.68], ["Car", "0.94", "0.91", "0.95", 0.03], ["Pedestrian", "0.58", "0.33", "0.44", 0.52]],
     "reason": "Many small, distant pedestrians (< 20 px): no model finds all of them.", "concepts": "#161 small distant person"},
    {"id": "IMG-03390", "score": 0.81, "objects": 30, "tags": ["Night", "Snow", "Truck"], "night": True, "rare": False,
     "boxes": [[6, 34, 30, 36, 0], [44, 50, 10, 14, 1], [62, 46, 22, 22, 1]],
     "rows": [["Truck", "0.88", "0.84", "0.90", 0.08], ["Car", "0.55", "—", "0.42", 0.74], ["Truck / bus", "0.61 truck", "0.58 bus", "0.47 truck", 0.67]],
     "reason": "Night snow hides vehicle shapes; two objects get different classes and boxes from each model.", "concepts": "#228 truck in snow"},
    {"id": "IMG-04021", "score": 0.80, "objects": 16, "tags": ["Day", "Narrow street", "Rider"], "night": False, "rare": True,
     "boxes": [[20, 40, 10, 30, 1], [40, 52, 20, 14, 0], [70, 50, 12, 16, 0]],
     "rows": [["Pedestrian", "0.71", "0.66", "0.59", 0.48], ["Car", "0.93", "0.90", "0.92", 0.04], ["Car", "0.86", "0.81", "0.88", 0.06]],
     "reason": "A person riding a motorcycle: the committee calls it a pedestrian because COCO has no \"rider\" class. Label it by hand with the right class.", "concepts": "#130 rider"},
    {"id": "IMG-00987", "score": 0.79, "objects": 25, "tags": ["Night", "Traffic lights"], "night": True, "rare": False,
     "boxes": [[30, 10, 4, 10, 1], [50, 12, 4, 10, 1], [18, 52, 20, 16, 0], [60, 50, 16, 16, 0]],
     "rows": [["Traffic light", "0.48", "0.61", "—", 0.63], ["Traffic light", "—", "0.52", "0.45", 0.66], ["Car", "0.91", "0.89", "0.90", 0.04], ["Car", "0.88", "0.84", "0.87", 0.05]],
     "reason": "Small traffic lights at night, easily confused with street lamps: each light is seen by only 2 of 3 models.", "concepts": "#214 small light at night"},
]

# REAL: obj-cmt_10000 box counts and ratio vs rnd-s0_10000
CLASS_BOXES = [
    {"name": "Car", "boxes": 107_359, "ratio": 1.06}, {"name": "Pedestrian", "boxes": 38_255, "ratio": 3.08},
    {"name": "Truck · Bus", "boxes": 12_115, "ratio": 2.09}, {"name": "Bicycle", "boxes": 4_357, "ratio": 4.09},
    {"name": "Rider", "boxes": 2_397, "ratio": 3.81}, {"name": "Motorcycle", "boxes": 1_502, "ratio": 3.85},
]

LABELING = [
    {"round": "Round 3", "team": "[VENDOR]", "done": 0, "total": 10_000, "qa": None, "status": "not_sent"},
    {"round": "Round 2", "team": "[VENDOR]", "done": 10_000, "total": 10_000, "qa": 98.2, "status": "imported"},
    {"round": "Round 1", "team": "In-house", "done": 2_500, "total": 2_500, "qa": 97.6, "status": "imported"},
    {"round": "Test set", "team": "In-house, 2 people", "done": 2_000, "total": 2_000, "qa": 99.4, "status": "locked"},
]

EVAL = {
    "models": [
        {"name": "M1", "data": "round 1 · 2,500 random images", "map": 24.9, "ap50": 46.8},
        {"name": "M2", "data": "rounds 1 + 2 · 12,500 images", "map": 28.6, "delta": 3.7, "ci": [3.1, 4.3]},
        {"name": "M3", "data": "rounds 1 + 2 + 3 · 22,500 images", "map": None, "eta": "≈ 4.5 GPU hours once labeled"},
    ],
    "slices": [["Whole test set", 24.9, 28.6], ["Day", 25.9, 29.8], ["Night", 22.8, 24.9], ["Rain / snow", 24.1, 27.6],
               ["Crowded (≥ 30 objects)", 21.6, 25.4], ["Rare classes", 18.7, 23.9]],
    "classes": [["Car", 43.2, 46.1], ["Pedestrian", 30.1, 33.8], ["Truck", 33.0, 37.2], ["Bus", 34.4, 38.5], ["Motorcycle", 15.8, 20.4],
                ["Bicycle", 16.9, 21.9], ["Rider", 15.4, 19.7], ["Traffic light", 19.0, 21.3], ["Traffic sign", 31.2, 33.6], ["Train", 0.0, 0.0]],
    # REAL: BDD100K, 10k images, RF-DETR-M, T mAP
    "benchmark": [["Random (3 runs)", 27.55], ["Hard, then diverse", 27.99], ["Scene coverage, then hard", 28.24], ["Object-concept coverage", None]],
}
