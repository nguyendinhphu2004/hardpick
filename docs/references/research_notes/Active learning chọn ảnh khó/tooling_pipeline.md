# Tooling and implementation pipeline: detector committee, uncertainty/disagreement, ranking and export for a 70K BDD100K pool (state as of 2026-12-03)

Reading guide: "Cited Findings" contain only facts I fetched or saw in search results (with URL). Code, compute numbers and design advice that are my own engineering judgment are under "Inferences" and are labelled UNVERIFIED where I did not test them. Many cited pages were summarized by a fetch tool, so numbers should be re-checked against the primary page before they go in a final report. Tool budget was exceeded slightly (about 25 calls) because the scope was very wide.

---

## Key Question 1: Which concrete model pair + libraries is the best, most reproducible, license-safe choice for a student/intern project in 2026?

### Takeaway
Best license-safe, reproducible pair: Model A = RF-DETR (Roboflow, `pip install rfdetr`, Apache-2.0 for Nano/Small/Medium/Large, DINOv2 transformer backbone) and Model B = a CNN-family detector with a different head design: torchvision Faster R-CNN ResNet50-FPN v2 (two-stage CNN, COCO weights, 46.7 box AP), or D-FINE-M/L (Apache-2.0, available in HF transformers) if you want a second DETR-style model. Ultralytics YOLO11/YOLO26 are the easiest to operate but are AGPL-3.0 (commercial use needs an Enterprise license), so use them only if the project is purely internal/academic or you accept AGPL. Open-vocabulary models (Grounding DINO, OWLv2, Florence-2) are permissively licensed second opinions but are slow and not trained on the BDD100K label taxonomy.

### Cited Findings
**Ultralytics (YOLO11 / YOLO26) - versions and license**
- `ultralytics` on PyPI: latest 8.4.226 released Dec 2, 2026; license AGPL-3.0-or-later, Enterprise license available by contacting Ultralytics; 8.4.44/8.4.45 (Apr 29, 2026) were yanked (reason shown for 8.4.44: "removes pretrained weights"); frequent releases (almost daily) so pin the version. — [PyPI ultralytics](https://pypi.org/project/ultralytics/)
- YOLO26 is AGPL-3.0; Ultralytics says all Ultralytics YOLO trained models fall under AGPL-3.0 by default; Roboflow's page gives release date Jan 14, 2026 (BusinessWire press release same date) in five sizes n-x, whereas another Roboflow playground page says "Released Oct 2025" - dates conflict. — [Roboflow YOLO26 licensing](https://roboflow.com/model-licenses/yolo26), [Roboflow playground](https://playground.roboflow.com/models/ultralytics/yolo26), [BusinessWire](https://www.businesswire.com/news/home/20260114168538/en)
- YOLO26 COCO mAP50-95 (NMS head / end-to-end head) and T4 TensorRT10 latency (NMS-free head): n 40.9/40.1, 1.7 ms; s 48.6/47.8, 2.5 ms; m 53.1/52.5, 4.7 ms; l 55.0/54.4, 6.2 ms; x 57.5/56.9, 11.8 ms. Removed DFL, new MuSGD optimizer; docs cite arXiv 2606.03748. — [Ultralytics YOLO26 docs](https://docs.ultralytics.com/models/yolo26/)
- YOLO11 (released Sept 27, 2024, AGPL-3.0): n 39.5 / s 47.0 / m 51.5 / l 53.4 / x 54.7 mAP; T4 TRT10 latency 1.5 / 2.5 / 4.7 / 6.2 / 11.3 ms. — [Ultralytics YOLO11 docs](https://docs.ultralytics.com/models/yolo11/)
- YOLO26 has a dual head: one-to-many head (output `(N, nc+4, 8400)`, needs NMS) and a one-to-one NMS-free head (output `(N, 300, 6)`: x1,y1,x2,y2,conf,cls). Predict/val use the one-to-many head + NMS by default; `nms=False` selects the one-to-one head; `nms=None` on export gives raw one-to-many outputs; `max_det` is baked into exported graphs. — [Ultralytics end-to-end guide](https://docs.ultralytics.com/guides/end2end-detection/)
- YOLO-World is GPL-3.0 (Roboflow's statement), YOLOE (Mar 2025) is AGPL-3.0; Grounding DINO Apache-2.0; Florence-2 MIT (Roboflow listings, secondary sources; verify on the original repos). — [Roboflow playground summary via search](https://playground.roboflow.com/models/tencent%20ai%20lab/yolo-world), [Roboflow Grounding DINO vs YOLO World](https://playground.roboflow.com/models/compare/grounding-dino-vs-yolo-world)

**RF-DETR (Roboflow)**
- `rfdetr` on PyPI: latest 1.12.1 (Nov 12, 2026), Python >=3.10, Apache-2.0 for the base package; DINOv2 backbone (smallest models use PE-Core-T); supports detection, instance segmentation, keypoints (preview). — [PyPI rfdetr](https://pypi.org/project/rfdetr/)
- COCO AP50:95 / T4 TensorRT FP16 latency / license: Atto 30.5/1.0 ms PML; Femto 37.8/1.4 PML; Pico 41.6/1.7 PML; **Nano 48.4/2.3 ms Apache**; **Small 53.0/3.5 ms Apache**; **Medium 54.7/4.4 ms Apache**; **Large 56.5/6.8 ms Apache**; XL 58.6/11.5 ms PML; 2XL 60.1/17.2 ms PML. PML 1.0 = Roboflow Platform Model License (commercial self-hosting needs Enterprise add-on); those models are in `rfdetr[plus]`. All RF-DETR-Seg sizes are Apache-2.0. — [GitHub roboflow/rf-detr](https://github.com/roboflow/rf-detr)
- API: `RFDETRMedium().predict(source, threshold=0.5)` returns `supervision.Detections`; Python >=3.10. Input resolutions reported by mirrors: N 384, S 512, M 576, L 704. Paper: arXiv 2511.09554 (NAS for real-time detection transformers; 2XL first real-time >60 AP). — [GitHub roboflow/rf-detr](https://github.com/roboflow/rf-detr), [arXiv HTML](https://arxiv.org/html/2511.09554v2), mirror README via [search results](https://github.com/pantment/rfdetr)

**D-FINE / DEIM / DEIMv2**
- D-FINE: Apache-2.0; COCO AP/T4 TRT latency: N 42.8/2.12 ms, S 48.5/3.49, M 52.3/5.62, L 54.0/8.07, X 55.8/12.89; checkpoints in GitHub releases (tag `dfinev1.0`); Objects365 checkpoints (`*_obj365`, `*_obj2coco`) may be subject to Objects365 terms; custom training needs COCO-format JSON with `remap_mscoco_category: False`. — [GitHub Peterande/D-FINE](https://github.com/Peterande/D-FINE)
- D-FINE is in HF transformers (`DFineForObjectDetection`, checkpoints such as `ustc-community/dfine_x_coco`, `ustc-community/dfine-xlarge-coco`); docs version v5.25.0; outputs `logits` and `pred_boxes` for 300 queries, plus `intermediate_logits` per decoder layer. — [HF transformers D-FINE](https://huggingface.co/docs/transformers/model_doc/d_fine)
- DEIMv2 (DINOv3-based real-time DETR): model table AP/latency: N 43.0/2.32 ms, S 50.9/5.78, M 53.0/8.80, L 56.0/10.47, X 57.8/13.75 (hardware for latency not stated); license is a custom "DEIMv2 License" (see LICENSE.md; commercial licensing by contacting Intellindust), i.e. not clearly Apache; L/X use DINOv3 backbones that you must download separately; weights on HF and Google Drive; TensorRT >=10.6 recommended for FP16. — [GitHub DEIMv2](https://github.com/Intellindust-AI-Lab/DEIMv2), [arXiv 2509.20787](https://arxiv.org/abs/2509.20787)

**CNN / other families**
- torchvision `fasterrcnn_resnet50_fpn_v2`: COCO_V1 weights, 46.7 box AP, 43.7M params, 280.37 GFLOPS; torchvision detection module is flagged "Beta"; other builders: `fasterrcnn_resnet50_fpn`, `fasterrcnn_mobilenet_v3_large_fpn` (and 320 variant). The page did not state a license. — [torchvision fasterrcnn_resnet50_fpn_v2](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.detection.fasterrcnn_resnet50_fpn_v2.html), [torchvision Faster R-CNN](https://docs.pytorch.org/vision/main/models/faster_rcnn.html)
- MMDetection: v3.3.0 (Jan 5, 2024; Grounding DINO highlight) appears to be the latest release found; RTMDet is in the 3.x line. I could not confirm a newer release. — [MMDetection changelog](https://mmdetection.readthedocs.io/en/stable/notes/changelog.html)
- Detectron2: Windows is not officially supported (CI builds only); a HF forum thread asks whether it is still maintained; a package listing shows last updated Mar 15, 2026 (low-reliability). — [Detectron2 install docs](https://detectron2.readthedocs.io/tutorials/install.html), [HF forum](https://discuss.huggingface.co/t/is-detectron2-not-maintained-anymore/110766)

**Open-vocabulary / foundation detectors**
- OWLv2 `google/owlv2-base-patch16-ensemble`: Apache-2.0, ~0.2B params, usable via `Owlv2Processor` / `Owlv2ForObjectDetection` in transformers. — [HF OWLv2 card](https://huggingface.co/google/owlv2-base-patch16-ensemble)
- Grounding DINO is integrated in HF transformers (52.5 zero-shot COCO AP in paper); also in MMDetection 3.3.0. — [HF Grounding DINO docs](https://huggingface.co/docs/transformers/model_doc/grounding-dino)
- Roboflow lists Florence-2 as MIT; one source notes IDEA's Grounding DINO 1.5 / DINO-X are paid API products (distinct from the open Apache-2.0 Grounding DINO). — [Roboflow comparison](https://playground.roboflow.com/models/compare/grounding-dino-vs-yolo-world)

**Dataset facts**
- BDD100K: all 79,863 labelled images are 1280x720; the 2018 label file has 69,863 train and 10,000 val entries (test labels are not public). License is contested across sources: HF mirror reproduces a UC Regents notice (research/not-for-profit free; commercial rights only for BDD/BAIR Commons members), while the Zenodo record shows BSD-3-Clause; treat images as non-commercial unless Berkeley says otherwise. Official doc.bdd100k.com could not be fetched. — [2026 paper via search](https://arxiv.org/pdf/2611.34252), [HF dgural/bdd100k README](https://huggingface.co/datasets/dgural/bdd100k/blob/main/README.md?code=true), [Zenodo](https://zenodo.org/record/7332349), [BDD100K paper](https://arxiv.org/abs/1805.04687)

**Embedding models (for diversity)**
- DINOv3 uses a custom "DINOv3 License" (not Apache/MIT), permitting commercial use with a non-exclusive, non-transferable, royalty-free license, redistribution must carry the license, and military/weapons uses are prohibited; DINOv2 is Apache-2.0. One non-Meta site claims CC-BY-NC for DINOv3, which conflicts with Meta's official license and looks unreliable. — [Meta DINOv3 license](https://ai.meta.com/resources/models-and-libraries/dinov3-license), [Meta blog](https://ai.meta.com/blog/dinov3-self-supervised-vision-model/), [timm DINOv3 license file](https://huggingface.co/timm/vit_small_plus_patch16_dinov3.lvd1689m/blob/main/LICENSE.md)

### Inferences
- **Recommended pairs (my judgment, ranked):**
  1. *License-clean, max diversity, simplest*: A = RF-DETR-M (or L) [DINOv2-ViT backbone + DETR decoder, set prediction, sigmoid class logits per query]; B = torchvision Faster R-CNN R50-FPN-v2 [ResNet-50 CNN, RPN + RoI head, softmax over K+1 classes, NMS]. Different backbone family, different head (one-stage query-based vs two-stage proposal-based), different assignment (one-to-one Hungarian vs IoU-assigner) -> errors decorrelate most. Pure `torch`/`torchvision`/`rfdetr`, all installable with pip on Windows.
  2. *All-DETR but different backbone*: RF-DETR-M + D-FINE-M (HGNetv2 CNN backbone + distribution-refined boxes) via HF transformers. Less diverse in head type but both give clean per-query logits.
  3. *Ultralytics path* (fastest tooling, AGPL): YOLO11m or YOLO26m + RF-DETR-M. Fine for an internal, non-distributed intern/academic project, but I am not a lawyer; Ultralytics itself says trained models are AGPL, and BDD100K images are non-commercial anyway.
  4. *Avoid on Windows for a 2-4 week project*: Detectron2 (no official Windows support, uncertain maintenance), MMDetection (last release found Jan 2024; mmcv build pain). Only use if you already have a Linux/Colab environment.
- **Open-vocabulary models are not a drop-in "model B"**: they predict free-text phrases not the 10 BDD classes, are 10-50x slower (Grounding DINO / OWLv2 are ViT+text models with ~100-300 ms/img estimated, UNVERIFIED), and their scores are not calibrated against fine-tuned detectors. Best use: run them only on the top ~2-5K ranked images as a third opinion (e.g. detect "traffic cone", "construction barrier", "animal" categories absent from BDD) or to find novel-object images (OWLv2 Apache-2.0, Grounding DINO Apache-2.0, Florence-2 MIT are all license-safe; YOLO-World GPL-3.0 and YOLOE AGPL-3.0 are not).
- **Both models must be fine-tuned on BDD100K labels** (a small labeled seed, e.g. 2-5K images) before disagreement is meaningful, because COCO classes do not match BDD (rider, traffic sign, etc.). Fine-tuned model scores on the unlabeled pool are the "model A/B predictions".
- DEIMv2 is attractive in AP/latency but the license is custom and L/X need the separately licensed DINOv3 backbone -> not the "license-safe" default.
- For embeddings: DINOv2 (Apache-2.0) is the license-safest diversity embedding; DINOv3 is usable but with custom license terms; CLIP/SigLIP not verified in this research.

### Gaps
- YOLOv12 (Ultralytics) status/licence not verified (not searched directly; repo `sunsmarterjie/yolov12` is AGPL-3.0 by my memory, UNVERIFIED).
- No authoritative source found for official COCO-pretrained-weight BDD100K-trained checkpoints of any model; no verified RF-DETR license page beyond README summary.
- torchvision license (BSD-3-Clause per my memory) was not shown on fetched pages.
- RT-DETR/RT-DETRv2 (Apache-2.0 in my memory), RTMDet details, SAM-based pipelines, SigLIP/CLIP details were not researched.
- BDD100K official page (doc.bdd100k.com) could not be reached (DNS failure); the 10-class detection list (pedestrian, rider, car, truck, bus, train, motorcycle, bicycle, traffic light, traffic sign) is from memory; search results were conflicting about 8 vs 10 classes (8 is likely the tracking subset).

---

## Key Question 2: How do I get unfiltered per-box class probabilities for entropy calculations from each recommended framework?

### Takeaway
Every framework computes the full per-class score vector for every candidate box before it discards it; you must read it at that point. DETR-family (RF-DETR, D-FINE, RT-DETR) is easiest: the forward pass already returns `(B, num_queries, num_classes)` logits for all 300 queries with no NMS. Ultralytics requires calling the head output directly or a custom NMS (raw `(B, 4+nc, anchors)` tensor). torchvision Faster R-CNN and MMDetection need a small monkey-patch because post-processing keeps only the best class per box (or per class box).

### Cited Findings
- **Ultralytics**: `non_max_suppression(prediction, conf_thres=0.25, iou_thres, classes, agnostic, multi_label=False, max_det=300, nc=0, max_time_img=0.05, max_nms=30000, max_wh=7680, rotated, end2end=False, return_idxs=False)`; input layout `(B, 4+nc+extras, num_boxes)` = xywh then nc class-score channels; returns per image `(n, 6+extras)` = xyxy, conf, cls; `return_idxs=True` returns kept input indices so you can look up the full class vector afterwards. Source does not state whether class scores are sigmoid-activated (applies no activation itself). — [ultralytics/utils/nms.py (raw)](https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/utils/nms.py)
- YOLO26 raw one-to-many output at imgsz=640 is `(N, nc+4, 8400)`, one-to-one `(N, 300, 6)` (no class vector, only top class); docs do not document in-memory hooks for raw tensors. — [Ultralytics end-to-end guide](https://docs.ultralytics.com/guides/end2end-detection/)
- Community YOLOv5/8 pointers: raw YOLOv8 output is `{1, 84, 8400}` (4 box + 80 class scores) and applying your own NMS gives all class probabilities; the `Detect._inference` method in `ultralytics/nn/modules/head.py` decodes boxes and class scores; I found no documented setting that exposes the vector, and no confirmation that `conf=0.001` changes what is exposed (it only changes the filter). — [search results: YOLOv5 discussion #7463](https://github.com/ultralytics/yolov5/discussions/7463), [Ultralytics head reference](https://docs.ultralytics.com/reference/nn/modules/head)
- **HF D-FINE (and RT-DETR)**: `DFineForObjectDetection` forward returns `logits` and `pred_boxes` for all 300 queries, plus `intermediate_logits` (per decoder layer) and `last_hidden_state`; docs text says logits shape `(batch, num_queries, num_classes + 1)` but the doc's own example prints `[1, 300, 80]` (80 COCO classes, so no extra no-object column); config has `use_focal_loss=True`, `num_queries=300`, `dropout=0.0`, `attention_dropout=0.0`. `post_process_object_detection(outputs, target_sizes, threshold)` filters; so call `model(**inputs)` and keep `outputs.logits` yourself. — [HF D-FINE docs](https://huggingface.co/docs/transformers/model_doc/d_fine)
- **RF-DETR**: the underlying LWDETR forward returns a dict `{'pred_logits': [B, num_queries, num_classes], 'pred_boxes': ...}` (plus aux outputs); the Roboflow docs expose the wrapped module via `model.model` (a ModelContext), and a community HF wrapper uses `rf_detr_model.model.model` as the nn.Module; export mode swaps `forward`. A forward hook on the inner module should see the dict, but this was not confirmed in a source - verify on a real run. — [search results: LWDETR source mirror](https://huggingface.co/spaces/AI-DrivenTesting/CU1-X/blob/77da9e2572e0812646a0629131b8c443c557a233/rfdetr/models/lwdetr.py), [community wrapper](https://huggingface.co/Thastp/rf-detr-base/blob/main/modeling_rf_detr.py), [Mintlify RF-DETR docs](https://www.mintlify.com/roboflow/rf-detr/reference/rfdetr)
- **MMDetection 3.1.0**: default `inference_detector` drops per-class scores in `_predict_by_feat_single()` (`mmdet/models/dense_heads/base_dense_head.py`); fix = copy the method, keep unfiltered class scores, apply same `keep_idxs`, attach as `results.raw_scores`, bind via `MethodType(fn, model.bbox_head)`; patch is version/detector specific. — [Y-T-G tutorial](https://y-t-g.github.io/tutorials/mmdetection-patching-probabilities)
- **torchvision Faster R-CNN**: a PyTorch forum thread exists on retrieving class logits (content not fetched). — [PyTorch forum](https://discuss.pytorch.org/t/retrieving-the-logits-for-the-class-predictions-for-the-faster-rcnn-model-in-torchvision/69732)
- **FiftyOne** `compute_mistakenness` supports `use_logits` (logits give better results); needs ground truth. — [FiftyOne Brain API](https://docs.voxel51.com/api/fiftyone.brain.html), [detection mistakes tutorial](https://docs.voxel51.com/tutorials/detection_mistakes.html)
- Cleanlab object detection predictions format: list per image of length K (classes), each `(M,5)` array `[x1,y1,x2,y2,prob]`; labels are dicts `{labels, bboxes[xyxy]}`; predictions must be out-of-sample; format matches MMDetection / Detectron2 output. — [Cleanlab OD tutorial](https://docs.cleanlab.ai/stable/tutorials/object_detection.html)

### Inferences
(Everything in code blocks is UNVERIFIED design; test on 20 images before trusting. Pin library versions.)

**Uncertainty definitions that work with each output type**
- DETR-family and YOLO (v8+/YOLO11/26 one-to-many head) use independent per-class *sigmoid* scores (focal/varifocal/BCE losses), not softmax. So "class probability vector" = sigmoid scores `s_c`. Two valid entropies: (i) normalized vector `p = s/ sum(s)` -> categorical entropy (class confusion), (ii) per-box binary entropy of max score `H(s_max)` (objectness/uncertain-existence). Keep both plus `1 - s_max`, margin `s_(1) - s_(2)`.
- Faster R-CNN uses softmax over K+1 (incl. background) -> true categorical distribution; background probability = detection-existence uncertainty.

**Ultralytics (YOLO11 / YOLO26-nms-path)** - option A, call the network directly (bypass `predict`):
```python
from ultralytics import YOLO
import torch
m = YOLO("yolo11m.pt"); net = m.model.eval().cuda().half()
# x: (B,3,H,W) float 0-1, letterboxed to multiple of 32 (e.g. 736x1280 for 1280x720; keep aspect, pad)
with torch.no_grad():
    y = net(x)            # eval mode: tuple; y[0] is (B, 4+nc, A) = xywh(px) + sigmoid class scores
    pred = y[0] if isinstance(y, (list, tuple)) else y
boxes = pred[:, :4]; scores = pred[:, 4:]            # (B,4,A), (B,nc,A)
# prefilter per image: keep anchors with scores.max(1) > 0.001-0.01, top-K (e.g. 300-1000) by max score,
# then class-aware NMS (torchvision.ops.batched_nms) keeping the index -> keep full (nc,) vector for each kept box.
```
Option B: `ultralytics.utils.nms.non_max_suppression(pred, conf_thres=0.001, iou_thres=0.6, max_det=300, return_idxs=True)` then index `scores[..., keepi]` to recover the full vectors. Use `predict(conf=0.001, iou=0.6, max_det=300, stream=True, batch=16)` only when you need top-class confidences (the Results object does not carry the other classes). For YOLO26 use the one-to-many head (the `nms=None/True` default) since the one-to-one `(N,300,6)` output has no per-class vector. Whether `Detect` in eval returns sigmoid scores and whether YOLO26 head returns a tuple differ by version: verify `pred[:,4:].max() <= 1`.

**RF-DETR**:
```python
from rfdetr import RFDETRMedium
det = RFDETRMedium(pretrain_weights="ckpt.pth")   # after fine-tuning
det.optimize_for_inference()                      # optional; check it does not swap forward to export mode
nn_model = det.model.model.eval()                 # (inner LWDETR) path per community wrappers - verify
captured = {}
h = nn_model.register_forward_hook(lambda m, i, o: captured.update(o if isinstance(o, dict) else {}))
_ = det.predict(img, threshold=0.0)               # threshold=0 -> keep all; hook gives pred_logits (1,300,K) & pred_boxes (cxcywh, normalized)
probs = captured["pred_logits"].sigmoid()
```
Fallback if the hook path is wrong: call the inner module directly with a normalized tensor (resize to model resolution: N 384/S 512/M 576/L 704, ImageNet mean/std). Note: RF-DETR class logits may include a background/extra index; check `pred_logits.shape[-1]` vs your `num_classes`.

**D-FINE / RT-DETR (HF)**: simplest of all - `out = model(**inputs); p = out.logits.sigmoid()` (B,300,K); boxes `out.pred_boxes` (cxcywh normalized). `output_hidden_states=True` gives query embeddings (`last_hidden_state`, 300x256) which can double as per-detection feature vectors.

**torchvision Faster R-CNN**: set `box_score_thresh=0.001, box_nms_thresh=0.5, box_detections_per_img=300` at construction (constructor kwargs of `FasterRCNN`). To get the full softmax vector: subclass/monkey-patch `RoIHeads.postprocess_detections` to also return `pred_scores` rows (before the loop that flattens per-class and removes the background column), or register a forward hook on `model.roi_heads.box_predictor` (output `(class_logits (R,K+1), box_regression)`) and map RoI -> final box through the kept indices. Rows = proposals (1000 in eval by default via `rpn_post_nms_top_n_test`), softmax them yourself.

**MC-Dropout / TTA / ensembles cheaply**
- DETR/YOLO/Faster R-CNN models have little or no dropout (D-FINE HF config: dropout 0.0, attention_dropout 0.0). Enable MC-Dropout only if you add dropout layers at fine-tune time (e.g. `nn.Dropout(0.1)` before the class head/box predictor; Faster R-CNN's TwoMLPHead is the natural place); then `m.eval(); for mod in m.modules(): if isinstance(mod, nn.Dropout): mod.train()` and run T=5-10 passes; cost = T x head only if you cache backbone features (compute backbone once, run only the head T times). This is cheap for Faster R-CNN (RoI heads) and DETR (decoder only).
- **TTA** is the cheapest uncertainty on a fixed model: 2-3 views (original, hflip, scale 0.8/1.2); map boxes back; compare with the same matching code as cross-model disagreement. Horizontal flip is valid for driving scenes except text/lane-handedness-related classes (traffic sign text irrelevant to boxes).
- **Cheap "ensemble"**: use training checkpoints (last-N epoch snapshots / EMA vs raw weights) as additional members; inference cost = N x forward passes but no extra training.
- With only two committee members, disagreement is the main signal; add TTA-disagreement within each member (no extra training) to reduce variance of the score.

### Gaps
- No primary source confirms that Ultralytics' `Detect` head returns sigmoid scores vs logits in the current version (8.4.x) or exactly what YOLO26's eval-mode head returns; must be tested.
- No primary source confirming the RF-DETR hook path (`det.model.model`) in rfdetr 1.12.1.
- torchvision `postprocess_detections` internals described from memory, not fetched.
- `conf=0.001` claim: nothing found that says it exposes more than a threshold change (it is the standard mAP-evaluation setting in Ultralytics val, from memory).

---

## Key Question 3: What is the fastest route to a working baseline-to-pilot in ~2-4 weeks, and what compute is needed? (includes disagreement math, curation tooling, pipeline, compute and Windows notes)

### Takeaway
Week 1: seed-train 2 detectors (RF-DETR-M + Faster R-CNN v2 or YOLO11m) on a small labeled BDD100K subset, cache raw outputs for the 70K pool (about 30-90 min of GPU per model on an RTX 3060-class card, UNVERIFIED estimate). Week 2: implement matching-based disagreement + entropy scoring in numpy/torch from cached parquet/npz, add DINOv2 embeddings (about 20-40 min) for k-center diversity filtering. Week 3-4: export top-N (e.g. 1-3K) to FiftyOne/CVAT/Label Studio, label a batch, retrain, compare with random-sampling baseline. A single consumer GPU (even free Colab/Kaggle T4) is enough.

### Cited Findings
**Latency anchors (T4, TensorRT FP16, batch 1; vendor-reported, NOT eager PyTorch)**: RF-DETR N/S/M/L 2.3/3.5/4.4/6.8 ms; D-FINE-M/L 5.62/8.07 ms; YOLO11m 4.7 ms, YOLO26m 4.7 ms; DEIMv2-M 8.80 ms - see sources under Q1 ([RF-DETR](https://github.com/roboflow/rf-detr), [D-FINE](https://github.com/Peterande/D-FINE), [YOLO11](https://docs.ultralytics.com/models/yolo11/), [YOLO26](https://docs.ultralytics.com/models/yolo26/), [DEIMv2](https://github.com/Intellindust-AI-Lab/DEIMv2)). One mirror notes RF-DETR latency was measured on a T4 with TensorRT10 FP16 following LW-DETR methodology, and the RF-DETR paper notes latency reporting methodology varies across papers. — [arXiv 2511.09554](https://arxiv.org/html/2511.09554v2)

**FiftyOne (Voxel51)**
- `fiftyone` 1.22.1 on PyPI (Sept 29, 2026), Apache-2.0, Python 3.10-3.13. — [PyPI fiftyone](https://pypi.org/project/fiftyone/)
- Brain features: uniqueness (compares every image to all others, no labels needed, optional `roi_field` of Detections), mistakenness (needs ground truth + predictions; works on detections to find missed objects, wrong labels, localization issues; `use_logits` option), hardness ("how easily a model understands a sample"; API reference lists it for classification label fields), representativeness, similarity, near-duplicates, leaky splits, `compute_visualization` (UMAP default, also t-SNE/PCA/manual; `embeddings` arg accepts precomputed arrays/field name/model zoo name; first UMAP run asks you to install `umap-learn`). — [FiftyOne Brain docs](https://docs.voxel51.com/brain/index.html), [Brain API](https://docs.voxel51.com/api/fiftyone.brain.html)
- `compute_mistakenness(dataset, "predictions", label_field="ground_truth")` writes on GT objects: `mistakenness`, `mistakenness_loc`, `possible_spurious`; on predictions `possible_missing`; sample-level `mistakenness` (max), `possible_spurious` / `possible_missing` counts; it runs detection evaluation internally. — [Detection mistakes tutorial](https://docs.voxel51.com/tutorials/detection_mistakes.html)
- FiftyOne's own docs frame active learning as an exercise; the Voxel51 active-learning plugin (modAL based) supports classification only. A London CV meetup workshop describes a rare-class mining loop in FiftyOne on large unlabeled pools (event listing only). — [Voxel51 DEV post](https://dev.to/voxel51/supercharge-your-annotation-workflow-with-active-learning-1gkg), [object detection summary](https://docs.voxel51.com/getting_started/object_detection/summary.html), [evaluate detections tutorial](https://docs.voxel51.com/tutorials/evaluate_detections.html)
- FiftyOne dataset zoo has a BDD100K entry. — [FiftyOne BDD100K zoo](https://docs.voxel51.com/dataset_zoo/datasets/bdd100k.html)

**Cleanlab** (Apache-2.0, Python 3.10+, Windows/Linux/macOS): `cleanlab.object_detection` has `find_label_issues(labels, predictions)`, `get_label_quality_scores`, `issues_from_scores(scores, threshold=0.5)`, `visualize`, plus summary helpers; needs out-of-sample (cross-validated) predictions; scores are per image, lower = more likely mislabeled. — [Cleanlab GitHub](https://github.com/cleanlab/cleanlab), [OD tutorial](https://docs.cleanlab.ai/stable/tutorials/object_detection.html)

**Lightly**: LightlyTrain license tiers: AGPL-3.0 default, paid commercial license, and free community tier for students/researchers/early-stage startups; latest docs list LTDETRv2 for detection. No LightlyOne license/pricing information found. — [LightlyTrain licensing](https://docs.lightly.ai/train/stable/licensing.html), [LightlyTrain docs](https://docs.lightly.ai/train/stable/), [LightlyTrain OD](https://docs.lightly.ai/train/stable/object_detection.html)

**Windows / loading**
- Generic PyTorch advice: Windows uses `spawn`, so DataLoader `num_workers>0` needs `if __name__ == "__main__":` guards; many guides recommend `num_workers=0` on Windows. Ultralytics predict returns a generator only if `stream=True`, otherwise accumulates all Results in RAM for a directory source. — [Windows num_workers guide](https://theneuralbase.com/torchvision/learn/beginner/num-workers-on-windows/), [Ultralytics predict docs](https://docs.ultralytics.com/modes/predict/)
- Detectron2 is not officially supported on Windows. — [Detectron2 install](https://detectron2.readthedocs.io/tutorials/install.html)

**Other tools**: `ensemble-boxes`, Encord Active, Roboflow Active Learning, Label Studio and CVAT export details were not retrieved (see Gaps).

### Inferences
**A. Pipeline architecture (my recommended design)**
```
pool/ (70K jpg)            -> manifest.parquet (image_id, relpath, w, h, sha1)             [step 0]
seed training              -> modelA.pt, modelB.pt (fine-tuned on 2-5K labeled seed)       [step 1, ~1-3 h each]
inference cache            -> cache/A/{shard}.parquet, cache/B/{shard}.parquet             [step 2]
  per image: arrays boxes_xyxy (K,4) float16, probs (K,C) float16, [feat (K,D) optional], K = top 100-300
  store: image_id, model, tta_id, version hash, preproc params (resize, letterbox), config hash
embeddings                 -> emb/dinov2_vits14.npy (N,384) float16 + id order             [step 3, ~20-40 min]
scores                     -> scores.parquet (per-image features: n_boxes, mean/max entropy, n_unmatched_A/B,
                              mean(1-IoU) of matched, JS div, class-flip rate, TTA var, per-image symmetric AP gap)
ranking                    -> weighted sum of z-scored/rank-normalized components (weights in YAML)
diversity de-dup           -> greedy k-center (farthest-first) on top-M (e.g. M=20K) candidates, pick N=1-3K;
                              or MiniBatchKMeans(k=N) + pick highest-score per cluster; optionally mix 80% score/20% random
export                     -> selected.csv (rank, id, score, components), selected.json, COCO-style pseudo-labels (model-A/B
                              boxes as pre-annotations), YOLO txt, FiftyOne view (tags + saved view), CVAT/Label Studio import JSON
repro                      -> config.yaml + git sha + pip freeze + seeds + sha1 manifest + model checksums saved with each run
```
Storage: keep top-K detections only, not raw 8400-anchor tensors. fp16 `(300 x (4+10))` ~ 8.4 KB/img -> about 0.6 GB per model per 70K; with 8400 anchors x 14 fp16 = ~235 KB/img -> ~16 GB (not worth it). Embeddings 70K x 384 x 2 B = 54 MB (ViT-S) or 70K x 768 x 2 B = ~108 MB (ViT-B). Pool images themselves at 1280x720 JPEG about 100-200 KB each -> ~7-14 GB for the images.

**B. Disagreement implementation (vectorized sketch; UNVERIFIED but standard)**
```python
import numpy as np, torch
from scipy.optimize import linear_sum_assignment
from torchvision.ops import box_iou

def js(p, q, eps=1e-8):                       # p,q: (n,C) rows normalized to sum 1
    m = 0.5*(p+q)
    kl = lambda a,b: (a*(np.log(a+eps)-np.log(b+eps))).sum(-1)
    return 0.5*kl(p,m)+0.5*kl(q,m)             # in [0, ln2]

def entropy(p, eps=1e-8): return -(p*np.log(p+eps)).sum(-1)

def disagree(bA, pA, bB, pB, conf_min=0.1, iou_min=0.5):
    """bA (nA,4) xyxy, pA (nA,C) sigmoid or softmax scores; same for B. Returns per-image dict."""
    mA = pA.max(1) >= conf_min; mB = pB.max(1) >= conf_min        # keep confident-ish boxes
    bA,pA,bB,pB = bA[mA],pA[mA],bB[mB],pB[mB]
    nA,nB = len(bA), len(bB)
    if nA==0 or nB==0: return dict(unA=nA, unB=nB, jsd=0., iou_gap=0., n_match=0)
    iou = box_iou(torch.from_numpy(bA).float(), torch.from_numpy(bB).float()).numpy()
    # cost: class-aware: penalize different argmax class; or cost = 1-iou only, then compare classes via JSD
    r,c = linear_sum_assignment(1-iou)                              # Hungarian
    ok = iou[r,c] >= iou_min; r,c = r[ok], c[ok]
    qA = pA[r]/pA[r].sum(1,keepdims=True); qB = pB[c]/pB[c].sum(1,keepdims=True)
    return dict(n_match=len(r), unA=nA-len(r), unB=nB-len(r),
                jsd=float(js(qA,qB).mean()) if len(r) else 0.,
                class_flip=float((qA.argmax(1)!=qB.argmax(1)).mean()) if len(r) else 0.,
                iou_gap=float((1-iou[r,c]).mean()) if len(r) else 0.,
                # unmatched confident boxes weighted by their max score:
                unmatched_mass=float(pA.max(1)[np.setdiff1d(np.arange(nA),r)].sum()+pB.max(1)[np.setdiff1d(np.arange(nB),c)].sum()))
```
- For a batch version, build the IoU for padded `(B,K,K)` tensors with `torchvision.ops.box_iou` per image or write a batched IoU; Hungarian is CPU-only per image (SciPy) but K<=100-300 -> ~0.2-1 ms/image, so 70K images ~1-2 min (UNVERIFIED). A greedy IoU-sorted matching is a vectorizable approximation.
- Per-image symmetric AP: treat A's detections as GT, evaluate B (class-aware, IoU 0.5), and vice versa; score = 1 - 0.5(AP_{B|A}+AP_{A|B}) (use `pycocotools`/`torchmetrics` MeanAveragePrecision or a hand-rolled 11-point AP; per-image AP is noisy so combine with the matching metrics above).
- WBF consensus (ensemble-boxes `weighted_boxes_fusion`, MIT license from my memory, UNVERIFIED): fuse A+B, then disagreement = boxes whose fused cluster has only one model contributing (WBF gives `conf` scaled by `min(n_models, count)/n_models`), or large box spread inside clusters. This gives a consensus pseudo-label set to export as pre-annotations.
- Image-level aggregation: use max over boxes (any hard object) + mean (overall difficulty) + a count-normalized term so crowded night/rain frames do not dominate; rank-normalize each component and combine with YAML weights; check Spearman correlation between components to avoid double counting.
- Class-imbalance awareness: BDD100K has rare classes (train, rider, motorcycle, bicycle); add a bonus for images with detected rare-class boxes (min-prob over any box of rare class >0.05) or run stratified selection by detected-class set.

**C. Curation-tool fit**
- FiftyOne is best as the *viewer/exporter*: load pool as `fo.Dataset`, attach predictions A/B as `fo.Detections` with `confidence` and a custom `probs` list attribute, store `disagreement`/`entropy` as sample fields, build a view `dataset.sort_by("score", reverse=True).take(N)`, tag `to_label`, then `export(..., fo.types.COCODetectionDataset | YOLOv5Dataset | CVATImageDataset)`. `compute_uniqueness` / `compute_visualization` (UMAP) are good for sanity checks and diversity visualization on a 70K pool (embeddings from DINOv2 via model zoo or precomputed). Mistakenness / Cleanlab need GT, so they are for auditing the labeled seed set or for later rounds, not for ranking the unlabeled pool. FiftyOne hardness is documented for classification fields, so for detection compute your own.
- Lightly (AGPL default; community tier for students) is an alternative for embedding-based selection/pretraining; I did not verify LightlyOne's current offering, so keep it optional.

**D. Compute / time estimates (all UNVERIFIED engineering estimates derived from the cited T4-TRT latencies; measure on 500 images first)**
- Pure-GPU time = 70,000 x latency: RF-DETR-M 4.4 ms -> ~5 min; YOLO11m 4.7 ms -> ~5.5 min; Faster R-CNN v2 (280 GFLOPS) eager FP16 maybe 30-60 ms on a 3060 -> 35-70 min. In practice eager PyTorch + JPEG decode of 1280x720 images + preprocessing is the bottleneck: expect 30-100 img/s for DETR/YOLO (12-40 min per model) and 15-30 img/s for Faster R-CNN. RTX 3060 (12 GB) ~ T4-class or a bit faster in FP16; RTX 4090 ~3-4x faster; free Colab T4 is fine but sessions/time quotas (not verified) mean writing resumable shards.
- Seed fine-tuning (2-5K images, 640-704 px, ~30-50 epochs): about 1-3 h per model on a 3060/T4 (guess); training at full 1280x720 is 3-4x slower, so train at ~640-800 px long side and run the pool at the same scale (BDD objects are small: traffic lights/signs suffer at 640; consider 960-1280 for A if VRAM allows).
- DINOv2 ViT-S/14 embeddings at 224 px: ~300-800 img/s on a 3060 (guess) -> 3-5 min of GPU, but decoding dominates -> ~10-30 min total. Run embeddings and detectors in one pass over the images (decode once) to halve I/O.
- Grounding DINO / OWLv2 on the top 2-5K candidates only: roughly 0.1-0.5 s/img -> 5-40 min.
- Disk: ~1-2 GB of caches in total (see above) plus 7-14 GB images.

**E. Windows 10 gotchas**
- Use `if __name__ == "__main__":` in every script; start with `num_workers=0-4` (spawn is slow to start; each worker re-imports torch); put image decoding on a thread pool (`concurrent.futures.ThreadPoolExecutor`, PIL/OpenCV release the GIL) instead of DataLoader workers if workers hang. Ultralytics: use `stream=True` and `workers` low; `batch` is for predict in recent versions.
- Paths: use `pathlib.Path`, avoid backslashes in YAML (use forward slashes), keep the repo path short (260-char limit) and without non-ASCII characters (your notes folder has Vietnamese diacritics; keep code/data paths ASCII), store `relpath` (POSIX style) in the manifest not absolute Windows paths.
- Install PyTorch with the matching CUDA wheel from the official index; `pip install rfdetr` needs Python >=3.10; Detectron2/mmcv builds are not Windows-friendly (use WSL2 or Colab if you need them). Use Python 3.10-3.12 to satisfy both FiftyOne (3.10-3.13) and rfdetr (>=3.10).
- Persist caches in shards (e.g. 2,000 images per parquet) with an index file so a crash/Colab disconnect resumes; write float16 and use `pyarrow` list columns or `.npz` with `allow_pickle=False`.
- FiftyOne stores its metadata in MongoDB (bundled `fiftyone-db`) under `~/.fiftyone`; works on Windows 10 but first launch can take a while; `fo.launch_app()` needs a free port.

**F. Recommended library set (pin exact versions in `requirements.txt` after a smoke test; versions below are the latest I verified)**
| Package | Version verified | License |
|---|---|---|
| ultralytics (optional) | 8.4.226 (Dec 2, 2026) | AGPL-3.0 |
| rfdetr | 1.12.1 (Nov 12, 2026) | Apache-2.0 (+PML for `[plus]`) |
| fiftyone | 1.22.1 (Sep 29, 2026) | Apache-2.0 |
| transformers (D-FINE, OWLv2, Grounding DINO) | docs v5.25.0 | Apache-2.0 (my memory) |
| cleanlab | version not captured | Apache-2.0 |
| torch/torchvision | not captured; use matching CUDA wheels | BSD-3 (my memory) |
| scipy, numpy, pandas, pyarrow, scikit-learn, umap-learn, ensemble-boxes, pycocotools/torchmetrics | not verified | permissive (my memory) |

**G. Reference project layout (UNVERIFIED suggestion)**
```
al-bdd100k/
  configs/{pipeline.yaml, weights.yaml}
  data/{raw -> junction to BDD images, manifest.parquet, seed_coco/}
  src/albdd/{manifest.py, models/{rfdetr_wrap.py, frcnn_wrap.py, yolo_wrap.py, dfine_wrap.py}, infer.py,
             embed.py, match.py, scores.py, rank.py, select_kcenter.py, export.py, fo_view.py}
  runs/<run_id>/{config.yaml, env.txt, cache/, scores.parquet, selected.csv, selected.json}
  tests/{test_match.py, test_js.py}      # synthetic boxes with known answers
  notebooks/{01_smoke_raw_probs.ipynb, 02_inspect_fiftyone.ipynb}
  requirements.txt  README.md
```

**H. Two-to-four-week plan**
- Days 1-3: download BDD100K images/labels, convert to COCO; manifest; smoke-test raw-probability extraction on 20 images per framework (the KQ2 verification items).
- Days 4-8: fine-tune A and B on a ~3K seed (stratified by weather/time of day); validate mAP on BDD val (10K); cache pool outputs (resumable shards).
- Days 9-12: implement/test matching, JSD, entropy, TTA disagreement; unit tests on synthetic boxes; embeddings; k-center; FiftyOne dashboard to eyeball top-100 / bottom-100.
- Days 13-18: select 1K batch (hard + diverse), label (CVAT/Label Studio, or simulate with held-out BDD labels), retrain on seed+batch.
- Days 19-28: compare against random / entropy-only / disagreement-only / disagreement+k-center at equal label budget (mAP on BDD val, rare-class AP); write up. Simulation using BDD's existing labels (hide labels, "reveal" selected ones) makes the pilot feasible without human labeling.

### Gaps
- No verified numbers for eager-PyTorch throughput on RTX 3060-4090 or Colab/Kaggle T4 quotas; all compute estimates above are derived, not measured.
- Not researched or not retrievable: Encord Active, Roboflow Active Learning, Label Studio/CVAT export formats and import of pre-annotations, `ensemble-boxes` license/version, CLIP/SigLIP details, SAM-based tools, YOLOv12, RTMDet details, RT-DETRv2 details, LightlyOne.
- FiftyOne `compute_hardness` for detections is not documented in what I could read (API lists classification); exact `compute_representativeness` / `compute_uniqueness` signatures were not retrieved (the API page fetch was truncated).
- Official BDD100K site could not be fetched; license for commercial use should be confirmed with Berkeley; I could not verify the 20K test count or the class list from a primary source.
- Public evidence of active-learning gains specifically from two-detector disagreement on BDD100K was not searched for (no benchmark numbers cited here).
