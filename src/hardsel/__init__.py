"""hardsel: hard-image selection on BDD100K by detector-committee disagreement (v2: pretrained committee).

Sub-packages (pipeline order, see research/docs/PLAN.md):
    utils       config loading, machine paths, run context (logging, env info, run index)
    data        BDD100K -> tables / COCO, splits, unified prediction cache (ImageDets, PredictionCache)
    models      per-framework adapters (train / Predictor -> cache); COCO -> project class mapping
    scoring     box clustering, score calibration, S_cmt and single-model baselines, image aggregation
    selection   budgeted selection (top-M -> DINOv2 k-means) and export
    evaluation  matching, ranking metrics, bootstrap / Holm, hard labels of v1, Shapley
"""

__version__ = "0.1.0"

# The 10 BDD100K det_20 classes; ids 0..9 everywhere in this project.
# (torchvision adapters add +1 because id 0 is background there.)
CLASSES = (
    "pedestrian",
    "rider",
    "car",
    "truck",
    "bus",
    "train",
    "motorcycle",
    "bicycle",
    "traffic light",
    "traffic sign",
)
NUM_CLASSES = len(CLASSES)
BACKGROUND = NUM_CLASSES  # index of the "background / absent" outcome in 11-d vectors
