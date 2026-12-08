# Closed-set detector roster for a 4-model query-by-committee on BDD100K (as of 2026-12-03)

Scope: 3-4 (plus a possible 5th) closed-set detectors, Windows 10, one 8-24 GB consumer GPU, ~2-5K labelled BDD100K images (10 classes, 1280x720). All facts below were fetched on 2026-12-03 unless explicitly listed under "Gaps / UNVERIFIED". Where a fetch tool summarised a page, numbers are as reported by that summary. "Estimate" means my own extrapolation, not a source.

---

## Q1. Candidate-by-candidate facts: family, pretraining, license (code AND weights), maintenance, Windows, COCO accuracy

### Takeaway
Permissive (Apache/BSD/MIT) and actively maintained candidates as of Dec 2026 are RF-DETR (Nano-Large detection only), D-FINE, RT-DETR/v2 (and RT-DETRv4), original DEIM, YOLOX, torchvision detectors and Detectron2. Ultralytics YOLO (11/12/26), YOLOv10 and YOLOv9 are copyleft (AGPL/GPL). DEIMv2 carries a non-commercial custom license, and MMDetection/Co-DETR/DINO(IDEA) are Apache/MIT but effectively unmaintained (last push 2024).

### Cited Findings

**RF-DETR (Roboflow) - DETR-family, DINOv2 ViT backbone**
- Latest PyPI release is rfdetr 1.12.1 (2026-11-12); license field Apache License 2.0; requires Python >=3.10; core deps include torch>=2.2, transformers>=5.1,<6, supervision>=0.29; training needs the `rfdetr[train]` extra — [PyPI JSON](https://pypi.org/pypi/rfdetr/json); [GitHub release 1.12.1](https://api.github.com/repos/roboflow/rf-detr/releases/latest)
- Detection sizes and COCO AP50:95 / T4-TensorRT-FP16 latency: Atto 30.5/1.0 ms, Femto 37.8/1.4, Pico 41.6/1.7 (all PML 1.0); Nano 48.4/2.3, Small 53.0/3.5, Medium 54.7/4.4, Large 56.5/6.8 (all Apache-2.0); XLarge 58.6/11.5 and 2XLarge 60.1/17.2 (PML 1.0) — [RF-DETR README](https://github.com/roboflow/rf-detr)
- License split: the `rfdetr` package and Nano-Large detection, all Seg sizes and Keypoint are Apache-2.0; Atto/Femto/Pico/XL/2XL detection (installed via `rfdetr[plus]`) and the NAS models fall under the Roboflow Platform Model License (PML 1.0): commercial use is included when deploying on Roboflow, self-hosting commercially needs an Enterprise add-on — [RF-DETR README](https://github.com/roboflow/rf-detr); [RF-DETR docs](https://rfdetr.roboflow.com/latest/)
- Backbone DINOv2 ViT (Atto/Femto/Pico use PE-Core-T); pre-training on Objects365 with SAM2-pseudo-labelled masks; COCO training resolutions N=384, S=512, M=576, L=704 (patch 16), XL=700 / 2XL=880 (patch 20) — [RF-DETR README](https://github.com/roboflow/rf-detr); [RF-DETR paper arXiv 2511.09554](https://arxiv.org/html/2511.09554)
- Architecture: windowed/non-windowed DINOv2 attention interleaved, C2f multi-scale projector, 3-layer deformable-attention decoder, Group-DETR one-to-many training for faster convergence — [HF RF-DETR docs](https://huggingface.co/docs/transformers/model_doc/rf_detr)
- Also in Hugging Face transformers (AutoModelForObjectDetection; checkpoints under the Roboflow org; model card `Roboflow/rf-detr-medium` lists license apache-2.0, 33.7M params, COCO 80-class label space); transformers' own object-detection task guide now fine-tunes RF-DETR-medium — [HF model card](https://huggingface.co/Roboflow/rf-detr-medium); [HF object-detection guide](https://huggingface.co/docs/transformers/tasks/object_detection)
- Docs recommend a CUDA GPU with >=8 GB VRAM for fine-tuning; accepts COCO (`train/_annotations.coco.json`) and YOLO (`data.yaml`) formats; best checkpoint `checkpoint_best_total.pth` — [RF-DETR docs](https://rfdetr.roboflow.com/latest/); [RF-DETR train docs](https://rfdetr.roboflow.com/latest/learn/train/)
- Windows: docs do not state Windows support; the PyTorch-Lightning cookbook warns that on macOS/Windows spawn-based multiprocessing re-imports the script as `__main__` and can retrigger training (guard the entry point with `if __name__ == "__main__":`, use num_workers=0 in plain-script runs) — [RF-DETR Lightning cookbook](https://rfdetr.roboflow.com/latest/cookbooks/pytorch-lightning/)
- Open-issue titles seen mention `batch_size="auto"` sizing on cuda:0 when training on another GPU and `train()` leaving final weights in memory unless `run_test=True` (minor) — [GitHub issues API](https://api.github.com/repos/roboflow/rf-detr/issues?state=all&per_page=30&q=windows)

**D-FINE (USTC) - DETR-family, HGNetv2 CNN backbone + RT-DETR-style hybrid encoder, distribution-based box regression**
- Repo license Apache-2.0; last push 2026-10-05; 3.4k stars; not archived — [GitHub API](https://api.github.com/repos/Peterande/D-FINE)
- COCO val AP / params / T4-TRT-FP16 latency: N 42.8 / 4M / 2.12 ms; S 48.5 / 10M / 3.49; M 52.3 / 19M / 5.62; L 54.0 / 31M / 8.07; X 55.8 / 62M / 12.89 — [D-FINE README](https://github.com/Peterande/D-FINE)
- Objects365-pretrained variants exist (S/M/L/X; `obj2coco` COCO-fine-tuned: S 50.7, M 55.1, L 57.3, X 59.3 AP). README warns O365 pretraining "may overfit and underperform if your categories are very simple" and that O365-trained checkpoints (`*_obj365`, `*_obj2coco`) "should not be assumed to be commercially cleared under the D-FINE license" — [D-FINE README](https://github.com/Peterande/D-FINE)
- Custom-dataset recipe: COCO-JSON, set `remap_mscoco_category: False`, edit `configs/dataset/custom_detection.yml`, train with `configs/dfine/custom/dfine_hgnetv2_${model}_custom.yml --use-amp --seed=0`; optional `obj365_ids` remap to speed convergence — [D-FINE README](https://github.com/Peterande/D-FINE)
- Official instructions are bash/`torchrun` style with no Windows notes (Windows has only the gloo backend for DDP; a single-GPU launch avoids DDP) — [D-FINE README](https://github.com/Peterande/D-FINE); [Microsoft/PyTorch Windows DDP note via search](https://opensource.microsoft.com/blog/?p=87762)
- In HF transformers (v5.25.0 docs): `DFineForObjectDetection`; checkpoints `ustc-community/dfine-*` (e.g. `dfine-medium-obj2coco` license apache-2.0, trained O365 then COCO) — [HF D-FINE docs](https://huggingface.co/docs/transformers/model_doc/d_fine); [HF dfine-medium-obj2coco](https://huggingface.co/ustc-community/dfine-medium-obj2coco)

**RT-DETR / RT-DETRv2 / RT-DETRv4 (lyuwenyu, Baidu) - DETR-family, ResNet(-vd) backbone + hybrid encoder**
- Repo Apache-2.0. RT-DETRv2 zoo (COCO, T4 FP16): S 48.1 AP/20M/217 FPS; M* 49.9/31M/161; M 51.9/36M/145; L 53.4/42M/108; X 54.3/76M/74. Latest news item on the page: 2025-11-18 RT-DETRv4 release; RT-DETRv3 not mentioned. RT-DETR is available in HF transformers and Ultralytics — [RT-DETR repo](https://github.com/lyuwenyu/RT-DETR)
- RT-DETRv4 (arXiv 2510.25257): training-only distillation from vision foundation models, no inference change; reports L 55.4 AP @124 FPS, X 57.0 AP; repo `RT-DETRs/RT-DETRv4` Apache-2.0, last push 2026-07-06, 706 stars, tagged [ECCV 2026] — [arXiv search result](https://arxiv.org/abs/2510.25257); [GitHub API](https://api.github.com/repos/RT-DETRs/RT-DETRv4)
- HF: `RTDetrV2ForObjectDetection`, checkpoints `PekingU/rtdetr_v2_*` (r18vd: 20.2M params, license apache-2.0, trained on COCO train2017); HF doc says images should be 640x640 and "reshaping to other sizes will generally degrade performance"; community fine-tune notebook exists — [HF RT-DETRv2 docs](https://huggingface.co/docs/transformers/model_doc/rt_detr_v2); [HF PekingU/rtdetr_v2_r18vd](https://huggingface.co/PekingU/rtdetr_v2_r18vd)

**DEIM / DEIMv2 (Intellindust)**
- Original DEIM repo: LICENSE file is Apache-2.0 (GitHub SPDX tag shows NOASSERTION), last push 2026-03-24 — [DEIM LICENSE](https://raw.githubusercontent.com/Intellindust-AI-Lab/DEIM/main/LICENSE); [GitHub API](https://api.github.com/repos/Intellindust-AI-Lab/DEIM)
- DEIMv2 (arXiv 2509.20787, Sept 2025): custom "DEIMv2 License" - free for academic research / non-commercial; commercial use, SaaS and inclusion in commercial products not permitted without separate license; model weights fall under the same restriction; third-party parts (D-FINE, DEIM, DINOv3) keep their own licenses — [DEIMv2 LICENSE.md](https://raw.githubusercontent.com/Intellindust-AI-Lab/DEIMv2/main/LICENSE.md)
- DEIMv2 zoo (COCO AP / params / latency ms): Atto 23.8/0.5M/1.10; Femto 31.0/1.0M/1.45; Pico 38.5/1.5M/2.13; N 43.0/3.6M/2.32 (HGNetv2); S 50.9/9.7M/5.78 (distilled ViT-Tiny); M 53.0/18.1M/8.80; L 56.0/32.2M/10.47 (DINOv3-S); X 57.8/50.3M/13.75 (DINOv3-S+). Latest README news entry 2026-10-22; DINOv3 backbones must be downloaded separately under the DINOv3 license — [DEIMv2 README](https://github.com/Intellindust-AI-Lab/DEIMv2)
- DEIMv2 is in HF transformers v5.25.0 (`Deimv2ForObjectDetection`; community checkpoint `harshaljanjani/DEIMv2_HGNetv2_N_COCO_Transformers`); the license of HF-converted weights was not checked — [HF DEIMv2 docs](https://huggingface.co/docs/transformers/model_doc/deimv2)
- COCO epochs for DEIMv2: X 50, L 60, M 90, S 120 — [DEIMv2 paper](https://arxiv.org/html/2509.20787v4)

**Ultralytics YOLO (YOLO11 / YOLO12 / YOLO26) - one-stage CNN (YOLO12 attention-centric: unverified)**
- `ultralytics` PyPI latest 8.4.226 (released 2026-12-02; daily releases), license field AGPL-3.0 — [PyPI JSON](https://pypi.org/pypi/ultralytics/json); [GitHub releases API](https://api.github.com/repos/ultralytics/ultralytics/releases?per_page=15)
- YOLO26: AGPL-3.0 or paid Enterprise license; AGPL covers training code AND models produced by it; reported release dates conflict (Jan 14 2026 vs "Oct 2025" vs "Sept 2025" in different secondary sources); Ultralytics docs mention a YOLO27 preview "not yet available" — [Roboflow license page / search summary](https://roboflow.com/model-licenses/yolo26); [Ultralytics license](https://www.ultralytics.com/license)
- YOLO26 features: DFL removed, native NMS-free one-to-one head, MuSGD optimizer; COCO mAP50-95 (640px): n 40.9, s 48.6, m 53.1, l 55.0, x 57.5 (e2e head ~0.5-0.8 lower); T4 TensorRT10 latency n 1.7 / s 2.5 / m 4.7 / l 6.2 / x 11.8 ms — [Ultralytics YOLO26 docs](https://docs.ultralytics.com/models/yolo26/)
- Ultralytics RT-DETR implementation also sits under the Ultralytics AGPL package; the BDD100K thesis below used it — [Leiden thesis](https://theses.liacs.nl/pdf/2025-2026-BernotasRRapolas.pdf)

**YOLOv9 / YOLOv10 official repos**
- WongKinYiu/yolov9: GPL-3.0, last push 2024-08-09 — [GitHub API](https://api.github.com/repos/WongKinYiu/yolov9)
- THU-MIG/yolov10: AGPL-3.0, last push 2025-03-14 — [GitHub API](https://api.github.com/repos/THU-MIG/yolov10)

**YOLOX (Megvii) - one-stage anchor-free CNN (decoupled head, SimOTA)**
- Apache-2.0; last push 2025-06-08; 10.7k stars; README's latest dated update is 2023/02/28; COCO val mAP (640): s 40.5, m 46.9, l 49.7, x 51.1; has a "training on custom data" doc; no Windows notes on README — [YOLOX GitHub](https://github.com/Megvii-BaseDetection/YOLOX); [GitHub API](https://api.github.com/repos/Megvii-BaseDetection/YOLOX)

**torchvision detectors (Faster R-CNN, RetinaNet, FCOS, SSD) - BSD**
- torchvision 0.29.2 on PyPI, license BSD — [PyPI JSON](https://pypi.org/pypi/torchvision/json)
- COCO val2017 box mAP / params: FasterRCNN_ResNet50_FPN_V2 46.7 / 43.7M; FasterRCNN_ResNet50_FPN 37.0 / 41.8M; RetinaNet_ResNet50_FPN_V2 41.5 / 38.2M; RetinaNet v1 36.4; FCOS_ResNet50_FPN 39.2 / 32.3M; SSD300_VGG16 25.1; SSDlite320 21.3 — [torchvision models docs](https://docs.pytorch.org/vision/stable/models.html)
- Docs state no explicit license for pretrained weights; they say pretrained models "may have their own licenses or terms and conditions derived from the dataset used for training" and the user must verify permission — [torchvision models docs](https://docs.pytorch.org/vision/stable/models.html)
- Faster R-CNN v2 `trainable_backbone_layers` default 3; `box_score_thresh`, `box_nms_thresh`, `box_detections_per_img` pass through `**kwargs` to the `FasterRCNN` base class — [torchvision fasterrcnn_resnet50_fpn_v2](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.fasterrcnn_resnet50_fpn_v2.html)

**MMDetection / RTMDet / Cascade R-CNN / Sparse R-CNN / Co-DETR / DINO**
- MMDetection: Apache-2.0; PyPI `mmdet` 3.3.0 (README highlight "v3.3.0 released 5/1/2024"); GitHub last push 2024-08-21 (~2.3 years stale), 1,967 open issues; README lists RTMDet, Cascade R-CNN, Sparse R-CNN, DINO, Co-DETR (`projects/CO-DETR`) — [MMDetection GitHub](https://github.com/open-mmlab/mmdetection); [GitHub API](https://api.github.com/repos/open-mmlab/mmdetection); [PyPI JSON](https://pypi.org/pypi/mmdet/json)
- Install friction: MMDet 3.x needs MMEngine + MMCV 2.0-2.1 range via MIM; FAQ covers MSVC build-tools error on Windows; a GitHub issue reports mmdet not installable with PyTorch 2.3; pycocotools must be installed first on Windows per community reports — [MMDet get_started](https://mmdetection.readthedocs.io/en/3.x/get_started.html); [search summary](https://github.com/open-mmlab/mmcv/issues/2938)
- Co-DETR (Sense-X): MIT, last push 2024-12-29; DINO (IDEA-Research): Apache-2.0, last push 2024-07-31 — [Co-DETR API](https://api.github.com/repos/Sense-X/Co-DETR); [DINO API](https://api.github.com/repos/IDEA-Research/DINO)
- RTMDet sits in `configs/rtmdet` in MMDetection (Apache-2.0) — [MMDetection GitHub](https://github.com/open-mmlab/mmdetection)

**Detectron2**
- Apache-2.0; last push 2026-10-27 (still receiving commits); 35k stars, 599 open issues; includes Cascade R-CNN, ViTDet projects. Windows is not mentioned on the README — [Detectron2 GitHub](https://github.com/facebookresearch/detectron2); [GitHub API](https://api.github.com/repos/facebookresearch/detectron2)

**HF transformers as a unified permissive stack**
- transformers v5.25.0 docs include D-FINE, RT-DETRv2, RF-DETR, DEIMv2 object-detection classes with uniform API: outputs `logits` and `pred_boxes` (cx, cy, w, h normalised) for all 300 queries; `post_process_object_detection` — [HF D-FINE docs](https://huggingface.co/docs/transformers/model_doc/d_fine); [HF RT-DETRv2 docs](https://huggingface.co/docs/transformers/model_doc/rt_detr_v2); [HF DEIMv2 docs](https://huggingface.co/docs/transformers/model_doc/deimv2)

### Inferences
- Architectural families (my classification): RF-DETR = ViT(DINOv2)+DETR decoder (most distinct pretraining: self-supervised DINOv2 + O365); D-FINE/RT-DETR/DEIM = CNN backbone (HGNetv2/ResNet) + hybrid encoder + DETR decoder (D-FINE, DEIM and RT-DETRv4 are all RT-DETR descendants, so they are strongly correlated with each other; pick at most one); YOLOX = one-stage anchor-free CNN with NMS; torchvision Faster R-CNN = two-stage anchor-based CNN with NMS; RetinaNet/FCOS = one-stage dense (anchor / anchor-free) with focal loss.
- For a permissive-only committee, DEIMv2 is excluded unless the project is strictly academic/non-commercial; Ultralytics, YOLOv9/10 are excluded outright.
- MMDetection is a poor fit for Windows + modern PyTorch: unmaintained since mid-2024 and pins old mmcv/PyTorch. Its strongest assets (Cascade R-CNN with Swin/ConvNeXt, DINO, Co-DETR) can be approximated with torchvision/HF instead.
- Detectron2 is maintained but Windows support is a risk (see Gaps), so I do not recommend it as a committee member for a Windows 10 target.

### Gaps
- UNVERIFIED (from memory, not fetched): Detectron2 has no official Windows support; YOLOX installs and trains on Windows with `pip install -e .`; DINOv2 weights are Apache-2.0; YOLO12 uses attention (area-attention) blocks; HF has Conditional DETR, Deformable DETR, DETR, YOLOS, DETA (DETA may have been deprecated/removed in v5).
- DINOv3 license (needed for DEIMv2 L/X backbones) not checked.
- License of the HF-converted DEIMv2 checkpoints not checked.
- Whether PML 1.0 / Apache-2.0 for RF-DETR also covers the DINOv2 backbone weights was not independently verified.
- ConvNeXt/Swin/ViTDet as plug-in backbones for permissive detectors: BDD100K model-zoo numbers exist (Q4) but I did not verify any ready-to-use Windows-friendly torchvision/HF recipe for them. torchvision's pretrained detection list (above) has only ResNet/MobileNet/VGG backbones.
- Did not check mmcv 2.x / PyTorch 2.x wheel availability on Windows (latest mmcv version not fetched).

---

## Q2. Recommended quartets (diversity vs. license vs. Windows risk)

### Takeaway
Best permissive quartet: RF-DETR-Medium + D-FINE-M (or RT-DETRv2-R50) + YOLOX-m + torchvision Faster R-CNN R50-FPN v2. It spans ViT/DINOv2-DETR, CNN-hybrid-DETR, one-stage anchor-free CNN, and two-stage CNN. The AGPL alternative swaps in Ultralytics YOLO26-m and Ultralytics RT-DETR-L.

### Cited Findings
- (Evidence for family diversity helping) In the only BDD100K multi-detector study found, the best WBF pair was YOLOv12s + RT-DETR-L (CNN-attn YOLO + transformer), mAP50:95 0.3077 vs best single 0.299, i.e. +0.0085; all ten pairs from five detectors were evaluated — [Leiden thesis](https://theses.liacs.nl/pdf/2025-2026-BernotasRRapolas.pdf)
- All five of those detectors were COCO-pretrained, fine-tuned with a common 100-epoch budget at 640px, early-stopping disabled, per-framework optimisers/batch sizes — [Leiden thesis](https://theses.liacs.nl/pdf/2025-2026-BernotasRRapolas.pdf)

### Inferences (ranked quartets; trade-offs are my judgement)
**Quartet A (recommended, all permissive, 4 distinct paradigms)**
1. RF-DETR-Medium (Apache-2.0; DINOv2 ViT; DETR; 54.7 COCO AP) - own `rfdetr` pip package.
2. D-FINE-M (Apache-2.0; HGNetv2 CNN + DETR; 52.3 AP; optionally O365-pretrained `obj2coco` init for a different pretraining mix, but its commercial clearance is explicitly unclear). Substitute RT-DETRv2-R50/R18 (HF, Apache-2.0, ImageNet ResNet) if D-FINE's repo is awkward on Windows; use the HF `DFineForObjectDetection` Trainer path as fallback.
3. YOLOX-m (Apache-2.0; one-stage anchor-free CNN, CSPDarknet, SimOTA, NMS; 46.9 AP). Trade-off: repo last pushed June 2025 and ageing (older PyTorch idioms), but simple to train.
4. torchvision Faster R-CNN ResNet50-FPN v2 (BSD; two-stage; 46.7 AP COCO). Trade-off: slowest to train/infer of the four, weights licence is "derived from dataset" wording only.
- Trade-off: two DETRs share the decoder family; mitigated by very different backbones/pretraining. Four frameworks = four data loaders (mitigate with COCO JSON as single source of truth).

**Quartet B (fewest frameworks / lowest Windows risk, weaker DETR diversity)**
RF-DETR-M + torchvision Faster R-CNN v2 + torchvision RetinaNet v2 (41.5 AP) + torchvision FCOS (39.2 AP). Two engines only (rfdetr + torchvision), all pip-installable, BSD/Apache. Trade-off: three members share ResNet50-FPN ImageNet/COCO pretraining and a training loop, so disagreement is mostly head-type disagreement; weaker than A for diversity. Note Leiden study found torchvision Faster R-CNN/RetinaNet far below YOLO/RT-DETR under a generic recipe (see Q4), so use tuned recipes.

**Quartet C (HF transformers only; single training stack via Trainer, Windows-friendly)**
RF-DETR-M (HF) + RT-DETRv2-R50 (HF) + D-FINE-M (HF) + one non-DETR (torchvision RetinaNet v2 or YOLOX). Trade-off: three DETR-family members, so lower diversity; best engineering simplicity. Not recommended unless time is short.

**Quartet D (AGPL allowed)**
Ultralytics YOLO26-m (one-stage NMS-free CNN; 53.1 COCO AP) + Ultralytics RT-DETR-L (transformer, same package/API) + RF-DETR-M + torchvision Faster R-CNN v2. Trade-offs: simplest training (one `yolo train` API for two members, native Windows pip), best accuracy per fine-tuning hour, but AGPL-3.0 applies to the code and to models trained with it (obligations if you distribute/serve; fine for internal research/course use). The Leiden thesis used exactly the Ultralytics models for its YOLOv8s/YOLOv12s/RT-DETR-L baselines.

**Fifth member discussion**
- DEIMv2-M/L (DINOv3 backbone, 53.0/56.0 AP) adds a DINOv3 feature extractor but is non-commercial-licensed and correlated with D-FINE; acceptable only if the project is research-only.
- Cascade R-CNN with ConvNeXt-S/Swin-T backbone (36.1/35.95 AP on BDD100K val in the official model zoo) is the strongest "different backbone" two-stage option but requires MMDetection (unmaintained, Windows install friction) — not recommended for Windows 10.
- Co-DETR (MIT) and DINO (Apache-2.0) are accurate but heavy (large backbones, mmdet stack, last pushed 2024), ill-suited to 8-24 GB and 2-5K images.
- Open-set models (e.g. Grounding DINO) are out of scope for this closed-set roster.

### Gaps
- No source directly measures committee disagreement quality (QBC) with these specific detectors on BDD100K; the diversity ranking above is reasoned, not measured.
- Did not verify that RF-DETR, D-FINE, YOLOX and torchvision all install together in one Windows 10 env (dependency conflicts, e.g. transformers>=5.1 pin of rfdetr vs other tools). Recommend one venv per member or a smoke test.

---

## Q3. Failure modes when fine-tuning on small data; mitigations; time budget

### Takeaway
DETR-family models can need many epochs on small datasets, but DINOv2-initialised RF-DETR and Objects365-pretrained D-FINE are the best-mitigated. Budget on the order of 50-100 epochs for every member; wall-clock for 3K images is tens of minutes to a few hours per member on an RTX 3060-4090 (estimates).

### Cited Findings
- RF-DETR authors say DINOv2 initialisation significantly improves accuracy on small datasets, but the architecture-augmentation regulariser "requires more than 100 epochs to converge on small datasets"; the scheduler-free recipe uses lr 1e-4, EMA, grad-clip 0.1, batch 128 on COCO — [RF-DETR paper](https://arxiv.org/html/2511.09554)
- RF-DETR fine-tuning cookbook: fine-tuning beats scratch on small data, use a small learning rate; reference timing "50 epochs on a ~1,500-image dataset takes roughly 10-25 minutes on a modern GPU" (via search summary of the cookbook) — [RF-DETR fine-tune cookbook](https://rfdetr.roboflow.com/latest/cookbooks/fine-tune_detection/)
- HF transformers RF-DETR-medium fine-tune example: 6.7K training images, 5 epochs, ~35-39 min on an A100, bf16, batch 8, lr 5e-5, cosine, weight-decay 1e-4, max_grad_norm 0.01; mAP rose 0.13 -> 0.28 over only 5 epochs and was still climbing — [HF object-detection guide](https://huggingface.co/docs/transformers/tasks/object_detection)
- D-FINE README: use O365 weights for complex scenes but expect possible overfitting/underperformance for simple categories; optional O365-class ID mapping (e.g. Person, Car) "for faster convergence" — [D-FINE README](https://github.com/Peterande/D-FINE)
- DEIMv2 COCO schedules: 50-120 epochs depending on size (DEIM's Dense-O2O is claimed to give faster convergence than D-FINE; claim from paper abstract/search snippet) — [DEIMv2 paper](https://arxiv.org/html/2509.20787v4)
- RT-DETRv2 HF notes: use 640x640; other sizes degrade performance — [HF RT-DETRv2 docs](https://huggingface.co/docs/transformers/model_doc/rt_detr_v2)
- BDD100K study: RT-DETR-L (COCO-pretrained, Ultralytics) was best at small and occluded objects; used 100 epochs, batch chosen per model, ~one L40S GPU per run — [Leiden thesis](https://theses.liacs.nl/pdf/2025-2026-BernotasRRapolas.pdf)
- torchvision Faster R-CNN recipe (thesis Table 17): SGD lr 2.5e-3, StepLR x0.1 every 30 epochs, batch 24; RetinaNet SGD lr 1e-3 batch 16 — [Leiden thesis](https://theses.liacs.nl/pdf/2025-2026-BernotasRRapolas.pdf)

### Inferences
- Mitigations: start from COCO (or O365->COCO) checkpoints, never from scratch; freeze nothing for RF-DETR but use its small LR; use EMA; fix epochs at >=50-100 with checkpoint-by-val-mAP; train all members with one shared augmentation family (hflip, mild scale/color jitter); disable aggressive mosaic/mixup for DETRs unless the recipe's defaults say otherwise.
- Time estimates (ESTIMATES, not cited): scale the cookbook figure (75K image-iterations in 10-25 min on a modern GPU) -> 3K images x 100 epochs = 300K image-iterations ~ 40-100 min for a mid-size RF-DETR on an A100-class card; ~2-3x longer on RTX 3060 12 GB, ~3-5x on Colab T4; RTX 4090 roughly on par with an A100 for these sizes. Two-stage Faster R-CNN v2 at 1280x720 likely the slowest per epoch; YOLOX-m and D-FINE-M in the same range as RF-DETR-M. Plan ~1-3 GPU-hours per member on a 3060 for a 100-epoch run.
- Re-training the committee each AL round multiplies this by (rounds x 4); consider warm-starting each round from the previous round's weights, or fewer epochs on incremental data.
- RF-DETR resolutions are square (e.g. 576 for M); BDD frames are 16:9, so expect either stretch or padding inside the framework (not verified) which affects small objects (traffic lights/signs).

### Gaps
- No source gives measured fine-tune time of D-FINE, YOLOX or torchvision Faster R-CNN on 3K images on RTX 3060/4090/T4; all times above are estimates.
- No source found on DETR failure modes specific to 2-5K driving images (e.g. traffic-light/sign small-object recall); only the general statements above.
- RF-DETR "early stopping" and "small-dataset recommended settings" pages were not retrievable from the docs (advanced-training page not fetched).

---

## Q4. Reported BDD100K detection accuracy

### Takeaway
There is no BDD100K number for RF-DETR, D-FINE, DEIM(v2), RT-DETRv2 or YOLOX in any source found. Available anchors: the official BDD100K MMDetection model zoo (full 70K train, 10 classes, box AP 27-36) and a 2026 Leiden thesis (60K train, 640px, 100 epochs: RT-DETR-L 0.299 mAP50:95, YOLOv8s/12s ~0.285-0.287, torchvision Faster R-CNN/RetinaNet 0.195/0.105 under a generic recipe).

### Cited Findings
- Official BDD100K detection model zoo (MMDetection settings, 8 GPUs, batch 32, val Box AP): Faster R-CNN R50-FPN 1x 31.04, 3x-MS 32.30; RetinaNet R50 1x 28.58, 3x-MS 30.91; Cascade R-CNN R50 3x-MS 33.72; FCOS R50 3x-MS 30.60; ATSS R50 3x-MS 34.17; Sparse R-CNN R50 3x-MS 31.31; DyHead 34.56; Faster R-CNN Swin-T 3x-MS 34.12; Cascade R-CNN Swin-T 35.95; Cascade R-CNN ConvNeXt-T 35.84, ConvNeXt-S 36.11 (best listed); AP50 and per-class values not reported on the page — [BDD100K model zoo](https://github.com/SysCV/bdd100k-models/blob/main/det/README.md)
- Model zoo repo license Apache-2.0, last push 2022-11-26 — [GitHub API](https://api.github.com/repos/SysCV/bdd100k-models)
- Leiden bachelor thesis (Aug 2026): 10 classes, official BDD100K val (10K) retained as validation, original 70K train split into 60K train / 10K test (seed 0), 640px, max 100 epochs, early stopping off, one L40S. Test results (mAP50:95 / mAP50 / mAP75 / P / R): YOLOv8s 0.285/0.510/0.269/0.747/0.675; YOLOv12s 0.287/0.508/0.271/0.759/0.669; RT-DETR-L 0.299/0.551/0.273/0.509/0.809; Faster R-CNN R50-FPN 0.195/0.385/0.170; RetinaNet R50-FPN 0.105/0.195/0.098. YOLOv8s 3.45 ms (289.7 FPS). Best WBF pair YOLOv12s+RT-DETR-L 0.3077 at 26.88 ms; weighted-box-fusion gain +0.0085 over best single — [Leiden thesis](https://theses.liacs.nl/pdf/2025-2026-BernotasRRapolas.pdf)
- A replication/benchmark paper (YOLOv7, RTMDet, ViTDet, DETR) uses only COCO 2017 and no BDD100K — [arXiv 2405.06911](https://arxiv.org/html/2405.06911v2)
- Web search found no direct YOLOX or Deformable-DETR BDD100K comparison; the YOLOX streaming-perception report is on Argoverse-HD — [search summary](https://arxiv.org/pdf/2108.04230.pdf)

### Inferences
- A 2-5K-image seed will land well below these full-data numbers; expect roughly 15-25 mAP50:95 (my rough guess, no source) with DETR/YOLO > torchvision, and AP grows with AL rounds.
- The thesis's torchvision numbers (0.195 / 0.105) are far below the BDD model zoo's Faster R-CNN (~31-32 AP, MMDet, longer multi-scale schedule at higher resolution) and RetinaNet (~29-31), so the thesis recipe (640px, torchvision default-ish lr/schedule) likely under-tuned them. Use a tuned recipe (v2 weights, higher res, multi-scale, longer schedule) or treat torchvision numbers as lower bounds. Metric definitions (full-data COCO-style AP vs thesis split) also differ, so the two tables are not directly comparable.
- RT-DETR-L's higher recall but lower precision (0.809 R / 0.509 P at conf 0.25) indicates calibration differs between DETR-style and YOLO-style scores; for disagreement, use calibrated/normalised scores or compare at matched thresholds.

### Gaps
- No BDD100K AP for any of the primary recommended members (RF-DETR, D-FINE, YOLOX). Needs our own baseline run.
- Per-class and per-size tables of the thesis were not read in full (only text mention that RT-DETR-L led in most classes, YOLOv12s led car and truck, and RT-DETR-L good for small and occluded objects).
- The thesis does not state which torchvision Faster R-CNN version (v1 vs v2) it used.

---

## Q5. Common data format, training budget, input resolution, and extracting raw per-class probabilities

### Takeaway
Use one COCO-JSON annotation set (contiguous 10-class ids) as the source of truth, train all members for the same epoch budget on the same images, but let each member use its own native input size and map predictions back to original 1280x720 pixel coordinates. All candidates expose per-query/per-box class scores; DETR-family models expose them most directly (logits for all 300 queries, un-NMS'd by design).

### Cited Findings
- COCO JSON is accepted natively by RF-DETR (`train/_annotations.coco.json`), D-FINE/DEIM/DEIMv2 (`instances_train.json`, `remap_mscoco_category: False`), YOLOX (COCO-style), HF image processors (COCO annotation dicts), torchvision (via custom dataset); RF-DETR and Ultralytics also accept YOLO txt — [RF-DETR train docs](https://rfdetr.roboflow.com/latest/learn/train/); [D-FINE README](https://github.com/Peterande/D-FINE); [DEIMv2 README](https://github.com/Intellindust-AI-Lab/DEIMv2); [HF guide](https://huggingface.co/docs/transformers/tasks/object_detection)
- HF DETR-family detectors (D-FINE, RT-DETRv2, DEIMv2, RF-DETR) output `logits` of shape (batch, 300 queries, num_labels) and `pred_boxes` (cx, cy, w, h normalised to [0,1]) for ALL queries before any thresholding; `post_process_object_detection(outputs, threshold, target_sizes)` converts to xyxy pixels. Config shows `use_focal_loss=True`, i.e. sigmoid per-class scores. D-FINE/RT-DETR also expose `intermediate_logits` for every decoder layer — [HF D-FINE docs](https://huggingface.co/docs/transformers/model_doc/d_fine); [HF RT-DETRv2 docs](https://huggingface.co/docs/transformers/model_doc/rt_detr_v2)
  - Doc inconsistency: the output description says logits shape `num_classes + 1` but the code examples print `[1, 300, 80]` for the 80 COCO classes, i.e. no extra no-object column — [HF D-FINE docs](https://huggingface.co/docs/transformers/model_doc/d_fine)
- Ultralytics YOLO26: one-to-many head outputs `(N, nc+4, 8400)` and requires NMS; the NMS-free one-to-one head is the default end-to-end path (`nms=False` speed columns); the `end2end=False` argument was not documented on the fetched page — [Ultralytics YOLO26 docs](https://docs.ultralytics.com/models/yolo26/)
- RF-DETR native `predict()` returns `sv.Detections` stored in `detections`; the docs fetched do not describe raw outputs or thresholds; RF-DETR is also loadable via transformers (`RfDetrForObjectDetection`, which gives raw logits) and HF can import RF-DETR-trained weights — [RF-DETR train docs](https://rfdetr.roboflow.com/latest/learn/train/); [HF RF-DETR docs](https://huggingface.co/docs/transformers/model_doc/rf_detr)
- torchvision detectors accept `box_score_thresh`, `box_nms_thresh`, `box_detections_per_img` as constructor kwargs — [torchvision fasterrcnn v2 docs](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.fasterrcnn_resnet50_fpn_v2.html)
- Leiden protocol that kept things comparable: all predictions converted to absolute (xmin,ymin,xmax,ymax) pixel boxes, class indices normalised to 0-9, exported with confidence threshold 0.001, same budget (100 epochs), same partitions, per-framework batch size/optimiser — [Leiden thesis](https://theses.liacs.nl/pdf/2025-2026-BernotasRRapolas.pdf)
- BDD100K labels: 10 detection classes (from the BDD model zoo page) — [BDD100K model zoo](https://github.com/SysCV/bdd100k-models/blob/main/det/README.md)

### Inferences (recommendations)
- Data format: store BDD100K subset as COCO JSON with category ids 0-9 (add +1 shift at load time for torchvision which reserves 0 for background); generate YOLO txt from the same source only for Ultralytics. Keep a single `images/{train,val,pool}` tree and one seed split with a fixed seed shared by all members.
- Resolution: no need for identical input size. Use each model's native preprocessing (RF-DETR M 576 square; RT-DETRv2/D-FINE/YOLOX 640; Faster R-CNN v2 longer side ~1024-1280 for small objects) and always convert outputs to original-image pixel coordinates (or normalised to original size) before computing disagreement. Optionally train all at "long side 640, letterboxed" for a strictly equal-resolution ablation.
- Budget: same images, same augmentation family, same number of epochs (suggest 50-100) with early stopping disabled and best-by-val-mAP checkpoint; batch size / optimiser per framework default (as in the Leiden protocol); fixed seeds; report val mAP50:95 per member each round. Equalise "epochs" not wall-clock.
- Raw probabilities for committee scoring: (a) DETR-family via HF `logits` -> `sigmoid` per query, cx-cy-w-h boxes, no NMS needed (queries are already one-to-one); (b) YOLOX: keep obj_conf x cls_conf before NMS (from memory, see Gaps) or run NMS with a low threshold and iou=1.0; (c) torchvision: set `box_score_thresh=0.001-0.0`, large `box_detections_per_img`, and note the class-wise softmax over C+1 classes means probabilities are not sigmoid-comparable with DETR scores; (d) Ultralytics: export/predict with the one-to-many head or very low `conf` and `iou=1.0` for un-suppressed boxes.
- Match detections across members by IoU>=0.5 on class-agnostic then compare class distributions; calibrate scores per member (e.g. temperature scaling on the val split) because DETR vs YOLO score scales differ (see Q4 precision/recall observation).

### Gaps
- UNVERIFIED (from memory): YOLOX output tensor layout `[cx,cy,w,h,obj,cls...]` and `yolox.utils.postprocess(conf_thre, nms_thre)` semantics; torchvision's `RoIHeads.postprocess_detections` applies softmax over classes and per-class NMS; RF-DETR native `predict` internal threshold default; Ultralytics `end2end=False` option name for YOLO26.
- RF-DETR native API access to raw query logits (outside HF) not verified; the HF route is documented but HF-vs-native fine-tuning parity was not checked.
- Not checked whether RF-DETR stretches or letterboxes non-square BDD frames.
- D-FINE/RT-DETR repos' exact script for exporting raw per-query scores (README only shows ONNX/TRT inference scripts).
