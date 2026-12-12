# Third-party notices

HardPick's own code is under the Apache License 2.0 ([LICENSE](LICENSE)). It includes or downloads the following.

## Source code included in this repository

Each folder keeps its original license file.

| Folder | Project | License |
|---|---|---|
| `third_party/YOLOX` | [Megvii-BaseDetection/YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) | Apache-2.0 |
| `third_party/D-FINE` | [Peterande/D-FINE](https://github.com/Peterande/D-FINE) | Apache-2.0 |
| `third_party/dinov2` | [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2) | Apache-2.0 for DINOv2. The folder also carries the licenses of Cell-DINO and X-Ray DINO, which HardPick does not use |
| `third_party/faiss_e_means` | [facebookresearch/faiss](https://github.com/facebookresearch/faiss), `contrib/e_means` (see its `SOURCE.md`) | MIT |

## Model weights downloaded on first use

The app downloads these from the official URLs in `configs/models/catalog.json` and checks each file's SHA-256. They are not
part of this repository and keep their own terms.

| Weights | Source | Terms |
|---|---|---|
| Faster R-CNN R50-FPN v2, COCO | download.pytorch.org (torchvision) | torchvision code is BSD-3-Clause; trained on COCO |
| YOLOX-m, COCO | YOLOX GitHub release | Apache-2.0 |
| **D-FINE-M, Objects365 → COCO** | D-FINE GitHub release | Code Apache-2.0. The authors note that checkpoints pretrained on Objects365 may be subject to the Objects365 terms; check them before commercial use |
| DINOv2 ViT-S/14 | dl.fbaipublicfiles.com | Apache-2.0 |
| RF-DETR-M, COCO | Roboflow | Apache-2.0 |

## Python and JavaScript packages

The runtimes install pinned packages from PyPI and download.pytorch.org (`envs/lock/runtime-*.txt`); the web UI uses the
packages in `webapp/frontend/package-lock.json`. Each package keeps its own license.

## Data

The study in `research/` used [BDD100K](https://bdd-data.berkeley.edu/). No BDD100K images or annotations are in this repository.
`research/data/splits/` holds lists of image names and the split each one belongs to; `research/analysis/` and
`research/data/splits/selections/stats.csv` hold aggregate results (counts, mAP tables).
