# Compute cost and ablation design for scaling a disagreement-based image-selection committee from 2 to 4 detectors (BDD100K, one consumer GPU)

Conventions: "Cited" items come from pages I fetched or search results that explicitly stated them. Anything marked **(ESTIMATE)** is my own derivation and is not measured. "3090-h" means GPU-hours on an RTX 3090. Assumptions: train set about 3K images at 1280x720, pool about 47K images, BDD100K 10 classes, current 2-member committee = Faster R-CNN R50-FPN v2 + one DETR-style model (adjust if different). Date context: December 2026. Research budget was limited (about 20 tool calls); several primary sources were PDFs that did not parse, so some items are flagged as gaps.

---

## (a) Compute cost: training time, inference throughput, storage, VRAM, GPU-hours for a 4-model vs 2-model committee

### Takeaway
No published benchmark gives fine-tuning wall-clock for these six detectors on 3K BDD100K images on a 3060/3090/4090/T4; only COCO accuracy and T4 TensorRT latency are officially published. My estimates put a 4-member committee at roughly 8-15 3090-h for training plus inference (one seed), plus 2-6 h for a held-out reference detector; the all-subset N ablation itself costs about zero GPU time if member outputs are cached. Storage is negligible (under 2 GB for 4 models at top-300 with 10 classes in fp16). The binding constraint on free Colab/Kaggle is quota and session reliability, not VRAM.

### Cited Findings
- Faster R-CNN R50-FPN v2 (torchvision): 46.7 box AP on COCO val2017, 43.7M params, 280.37 GFLOPS, trained with an "enhanced training recipe" (weights file about 167 MB). — [torchvision docs](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.detection.fasterrcnn_resnet50_fpn_v2.html)
- RF-DETR official table (latency on T4, TensorRT 10.4, CUDA 12.4, FP16, batch 1): RF-DETR-N 384px 30.5M 2.3 ms 48.4 AP; S 512px 32.1M 3.5 ms 53.0 AP; **M 576x576, 33.7M, 4.4 ms, 54.7 AP**; L 704px 33.9M 6.8 ms 56.5 AP. The page itself says this is single-image latency, not sustained throughput, and gives no training time/VRAM. — [RF-DETR benchmarks](https://rfdetr.roboflow.com/latest/learn/benchmarks/)
- RF-DETR RF100-VL fine-tuning score for M is 61.2 AP50:95 (averaged after "fine-tuning to convergence"); no fine-tune recipe given. — [RF-DETR paper](https://arxiv.org/html/2511.09554v2)
- RF-DETR training API: examples use `epochs=100`, `batch_size="auto"` on CUDA, `lr=1e-4`, `grad_accum_steps` available (with a warning that accumulation is not optimization-equivalent). Docs give no VRAM, training-time, or non-square (1280x720) guidance. — [RF-DETR train docs](https://rfdetr.roboflow.com/latest/learn/train/)
- RF-DETR training speed anecdotes: a community user reported about 20 h for 72 epochs vs YOLOv12 300 epochs in about 15 h (GPU, dataset, resolution not stated); Roboflow staff replied RF-DETR is slower per epoch but needs fewer epochs. — [Roboflow forum](https://discuss.roboflow.com/t/rf-detr-training-for-a-long-time-please-help/9255)
- RF-DETR maintainer write-up (seen only via a search summary; the page returned HTTP 403 to me): RF-DETR-L COCO epoch time fell from 59 min (v1.9) to 13 min (v1.11) on an RTX PRO 6000 96 GB; a 40-epoch L run under 9 h; Nano from about 44 h to under 4 h. Treat as unverified and not a consumer-GPU number. — [gitconnected article](https://levelup.gitconnected.com/closing-the-training-gap-between-detr-and-yolo-12-faster-from-engineering-not-a-new-architecture-1e91b84bf70e)
- D-FINE (T4, TensorRT 10.4, FP16, batch 1, COCO): S 48.5 AP 10M 25 GFLOPs 3.49 ms; **M 52.3 AP, 19M, 57 GFLOPs, 5.62 ms**; L 54.0 AP 8.07 ms; X 55.8 AP 12.89 ms. Official commands use 4 GPUs, default total batch 32; custom-dataset configs exist (`dfine_hgnetv2_${model}_custom.yml`), COCO-format annotations, optional Objects365-pretrained start (`-t model.pth`). README gives no epoch count or VRAM for custom fine-tuning. — [D-FINE GitHub](https://github.com/Peterande/D-FINE)
- D-FINE fine-tune data points: Datature fine-tuned D-FINE-Nano at 320px for 5,000 steps at batch 8 on 150 images (about 400 epochs); a community document-layout model used 640px and 35 epochs (30 heavy augmentation + 5 without); one HF forum user reported 3+ h for 15 epochs with poor results (GPU not stated). — [Datature](https://datature.io/blog/real-time-object-detection-d-fine), [HF forum](https://discuss.huggingface.co/t/i-was-excited-about-the-d-fine-model-but-i-have-got-abysmal-results/154483)
- RT-DETR (Ultralytics): RT-DETR-L 53.0 AP, 114 FPS on T4 (TensorRT: 8.0 ms / 52.7 mAP); RT-DETR-X 54.8 AP, 74 FPS. Docs state no params or training-memory figures. — [Ultralytics RT-DETR](https://docs.ultralytics.com/models/rtdetr/)
- YOLO11 (COCO, 640px, T4 TensorRT10): n 39.5 AP 1.5 ms; s 47.0 AP 2.5 ms; **m 51.5 AP 4.7 ms 20.1M params 68.1 GFLOPs**; l 53.4 AP 6.2 ms; x 54.7 AP 11.3 ms. — [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/). Ultralytics also now has a YOLO11-vs-YOLO26 comparison page (YOLO26 exists; I did not read its numbers). — [search result](https://docs.ultralytics.com/compare/yolo11-vs-yolo26)
- No BDD100K/RTX 3090/1280px YOLO11 training-time or VRAM benchmark was found; only a VisDrone forum thread (yolo11s, imgsz 1280, `batch=-1`, A100, 20-30 epoch sanity run advised) and a KITTI yolo11x model card (imgsz 1280, batch 4, stopped at 34 epochs). — [Ultralytics community](https://community.ultralytics.com/t/standard-epochs-and-imgsz-for-training-yolo11-yolov12-on-visdrone-dataset/1614), [HF model card](https://huggingface.co/dronefreak/kitti-yolo11x)
- RTMDet (MMDetection, COCO 640px, TensorRT-FP16 bs1 without NMS): tiny 41.1 AP; s 44.6 AP 8.89M 2.96 ms T4 / 1.22 ms 3090; **m 49.4 AP 24.7M 39.3 GFLOPs 6.41 ms T4 / 1.62 ms 3090**; l 51.5 AP; configs are 300 epochs on 8 GPUs x 32 (inferred from file names); a 1280px P6 variant exists. GPU-hours and memory are not listed. — [MMDetection RTMDet](https://github.com/open-mmlab/mmdetection/tree/main/configs/rtmdet)
- Scale reference from Riedlinger et al.: on BDD100K (V100-16GB, batch 4) one AL step (train to convergence + query evaluation) took about 11.4-17.9 h with 160K-175K training iterations for YOLOv3/Faster R-CNN/RetinaNet; their sandbox saves up to 32x on BDD100K and 14x on VOC. Total GPU-hours not reported. — [Riedlinger et al. via alphaxiv](https://www.alphaxiv.org/abs/2212.10836.md)
- BDD100K: 100K keyframes (10th second of each video) annotated with boxes for 10 classes; 720p; weather/scene/time-of-day tags exist (distributions in paper appendix). Exact split sizes and day/night counts were not retrieved. — [BDD100K paper](https://arxiv.org/pdf/1805.04687), [ar5iv](https://ar5iv.labs.arxiv.org/html/1805.04687)
- Kaggle: 12 h session cap (some sources say 9 h for GPU/TPU commit runs); weekly GPU quota reported by third parties as about 30 h, not stated in official docs; an idle interactive session still counts; T4 x2 option exists. Colab free: limits are not published, GPU (usually T4) not guaranteed, sessions up to about 12 h. — [Google Colab FAQ](https://research.google.com/colaboratory/faq.html), [gpuperhour](https://gpuperhour.com/blog/free-cloud-gpus-and-credits), [NVIDIA blog on Kaggle GPUs](https://developer.nvidia.com/blog/how-kaggle-makes-gpus-accessible-to-5-million-data-scientists/)

### Inferences
All numbers in this block are **(ESTIMATE)**, derived from the cited FLOPs/latency plus typical consumer-GPU scaling. Replace with measurements from a 100-image / 200-iteration timing run per model (do this first; it takes about 1 h total).

**Formula to plug your own measurements in:** train hours = epochs x 3000 / (img/s x 3600); inference minutes = 47,000 / (img/s x 60).

**1. Per-member training on about 3K images (3090, AMP, fine-tune from COCO weights) (ESTIMATE)**

| Member | Input I'd use | Epochs needed (est.) | Train img/s (est.) | 3090-h | 4090 | 3060 12GB | T4 (free) |
|---|---|---|---|---|---|---|---|
| Faster R-CNN R50-FPN v2 | 720x1280 (min_size=720,max_size=1280) | 12-24 | 8-12 | 1.0-2.5 | 0.6-1.5 h | 2.5-6 h | 4-10 h |
| RF-DETR-M | 576 (or about 640x360 multiple of its patch size; verify) | 30-60 | 25-45 | 0.8-2.0 | 0.5-1.2 h | 2-5 h | 3-8 h |
| D-FINE-M | 640 | 40-80 (slower to converge; one bad-result report) | 20-40 | 1.2-3.0 | 0.7-1.8 h | 3-7 h | 5-12 h |
| RT-DETR-L (Ultralytics) | 640 | 40-80 | 15-30 | 1.4-3.5 | 0.9-2.2 h | 3.5-8 h | 6-14 h |
| YOLO11m (or newer YOLO) | 1280 (rect 1280x736) | 40-100 | 15-25 | 1.7-5.0 | 1.0-3.0 h | 4-12 h | 7-20 h |
| RTMDet-m | 1280x720 | 40-100 | 15-25 | 1.7-5.0 (+ setup pain on Windows) | 1.0-3.0 h | 4-12 h | 7-20 h |

Scaling assumptions: 4090 about 0.6x the 3090 time; 3060 about 2-2.5x (12 GB VRAM forces batch 2-4, memory bandwidth 360 vs 936 GB/s); T4 about 3.5-4x (also needs FP16/AMP and 16 GB). Sanity check: Riedlinger's V100 BDD100K step (about 640K image-passes in 11-18 h incl. query inference, mmdet-style resolution) implies about 10-16 img/s, consistent with the Faster R-CNN row (72K image-passes at 24 epochs is about 1.3-2.0 h).

**2. Inference over the 47K pool at 1280x720 (FP16, PyTorch eager, includes writing cache) (ESTIMATE)**

| Member | 3090 img/s | 3090 minutes | T4 minutes | Note |
|---|---|---|---|---|
| Faster R-CNN v2 @720x1280 | 18-25 | 30-45 | 110-160 | slowest; RoI head scales with proposals |
| RF-DETR-M @576 | 60-120 | 7-13 | 25-45 | official 4.4 ms is TensorRT, eager is about 3-6x slower |
| D-FINE-M @640 | 50-100 | 8-16 | 30-55 | 5.62 ms TRT |
| RT-DETR-L @640 | 40-80 | 10-20 | 35-65 | 8.0 ms TRT |
| YOLO11m @1280 | 45-70 | 11-17 | 40-60 | 4x pixels vs the 4.7 ms 640px figure |
| RTMDet-m @1280x720 | 35-60 | 13-22 | 45-80 | |

JPEG decode of 1280x720 is about 6-12 ms/core; with 4+ workers it is not the bottleneck on Linux but Windows `spawn` DataLoaders can be (use `persistent_workers=True`, or run all members in one pass so each image is decoded once). Running the 4 members in a single pass over the pool saves 3 decodes.

Resolution validity note: models run at 576-640 px see traffic lights/signs and distant cars at about 1/2 to 1/4 the pixel count that the 1280 models see; part of "disagreement" will then be a resolution artifact rather than epistemic uncertainty. Either run all members at a common effective resolution or report this as a diversity source.

**3. Cache storage (top-K detections x (4 box + C class probs + 1 objectness/score), fp16 = 2 B/value) (ESTIMATE, simple arithmetic)**
- C=10 (BDD), K=300: 15 values x 2 B x 300 = 9 KB/img; x 47K = 423 MB per model; 4 models = 1.7 GB. K=100: 141 MB/model (0.56 GB for 4). K=200: 282 MB/model.
- C=80 (if someone keeps COCO head): 84 x 2 x 300 = 50 KB/img = 2.4 GB/model, about 9.5 GB for 4. Still fine for disk.
- Store boxes as fp32 or normalised fp16 (fp16 gives about 1 px resolution at 1024-2048 coordinates, borderline for IoU matching on small objects).
- Semantics differ per family: Faster R-CNN gives a softmax over C+1 (incl. background); DETR-family (RF-DETR, D-FINE, RT-DETR) and YOLO give per-class sigmoid scores (no normalization). Cache raw per-class scores plus a `score_type` field, and for DETR-family cache all queries pre-NMS (300 queries, no NMS needed); for Faster R-CNN and YOLO use a low score threshold (about 0.001-0.05) and a loose NMS so the top-300 cache includes low-confidence alternatives. This harmonization is a hidden engineering cost of going from 2 to 4 models.

**4. VRAM (ESTIMATE)**
- Faster R-CNN v2 @720x1280, AMP, batch 2-4: about 6-10 GB (fits 3060 12 GB at batch 2-4).
- RF-DETR-M @576, batch 4 + grad-accum: about 8-12 GB.
- D-FINE-M @640 batch 8: about 9-13 GB; batch 4 on a 12 GB card.
- RT-DETR-L @640 batch 8: about 11-15 GB (transformer decoder heavier than YOLO); use batch 4 on 12 GB.
- YOLO11m @1280 batch 4-8: about 8-14 GB.
- Inference for all: under 4 GB at batch 8-16 FP16. T4 (16 GB) can run all of these, but slowly.

**5. GPU-hour budget table, 3090-h (ESTIMATE; train + inference + scoring, one training seed unless stated)**

| Item | 2-model (e.g. FRCNN + RF-DETR-M) | 4-model (FRCNN, YOLO, RF-DETR-M, D-FINE-M) | Assumption |
|---|---|---|---|
| Member training | 2-4.5 | 5-12 | table 1 |
| Pool inference (47K) | 0.6-1.0 | 1.0-1.7 | table 2; single pass |
| Scoring S_dis (CPU mostly) | 0.3-1.5 CPU-h | 0.5-3 CPU-h | match each pair once (6 pairs at N=4) and cache; do not rematch per subset |
| Held-out reference detector R (disjoint data) | 2-6 | 2-6 (same R) | one strong model, e.g. RF-DETR-L/YOLO-l on 3-10K disjoint images |
| **Subtotal committee** | **5-12** | **9-21** | |
| N ablation over all 15 subsets | 0 GPU, 0.5-2 CPU-h | 0 GPU, 1-4 CPU-h | uses cached outputs and cached pair matches |
| Cost-matched baselines | | | |
|  - single best arch + TTA x4 | +0.5-2.5 (inference only; flips/scales, then box fusion) | same | 4x inference of one model |
|  - 4 training seeds of one arch (3 extra) | +2-6 train, +0.3-2 inference | same | one arch cheap enough, e.g. RF-DETR-M or Faster R-CNN |
|  - MC-Dropout x4 (and x10) | +1-2.5 retrain with dropout, +0.5-3 inference | same | torchvision heads have no dropout by default, so a retrain is needed |
| **Committee + baselines, 1 seed** | ~10-25 | ~15-35 | |
| 3 independent training seeds of whole committee | x3 on training/inference | 27-65 | recommended for credibility; see (c) |
| Free tier (T4 x 3.5-4) | 20-50 T4-h | 35-140 T4-h | vs about 30 GPU-h/week Kaggle quota (third-party figure) |

Full plan with 3 seeds is about 35-80 3090-h; on 4090 about 20-50 h; on 3060 about 80-200 h (impractical in 4 weeks, so cut seeds or models); on free T4 tiers about 3-6 weeks of quota (not 4-week feasible with full plan). Going 2 to 4 members roughly doubles committee cost; incremental cost of members 3-4 is about 3-8 h training + about 0.5-1 h inference per seed.

**6. Windows 10 notes (ESTIMATE / practical knowledge, not cited)**: torchvision, Ultralytics, and `pip install rfdetr` are straightforward on Windows; D-FINE (torchrun/DDP scripts, set single-GPU) and especially MMDetection/RTMDet (mmcv builds) are the most likely to waste days. WSL2 is available on Windows 10 build 19041+ for those two. Cache resized or re-encoded images on local SSD to avoid decode bottlenecks.

### Gaps
- No measured fine-tuning wall-clock for Faster R-CNN v2, RF-DETR-M, D-FINE-M, RT-DETR, YOLO or RTMDet on RTX 3060/3090/4090 or T4 on BDD100K or any 3K-image 1280x720 set was found. All times in the tables are my estimates.
- RF-DETR: no official VRAM numbers; resolution divisibility rule and non-square input handling not confirmed in the docs I fetched.
- D-FINE: no official epoch recommendations for small custom sets or VRAM.
- The Riedlinger PDF and the SciTePress PDF did not parse; the figures come from the alphaxiv markdown rendering (V100-16GB, per-step times read off a figure that could not be mapped to individual detectors).
- BDD100K exact split sizes and day/night counts not retrieved.
- Kaggle weekly quota is a third-party figure; Colab limits are unpublished.

---

## (b) Cost-matched baselines: how to make "4 different detectors" fair against "1 detector run 4 times"

### Takeaway
I found no active-learning-for-detection paper that reports an equal-compute (iso-FLOPs/GPU-hours) comparison between committees, TTA, MC-Dropout, and seed ensembles; the closest published guidance is to document hardware and per-step cost (Riedlinger), use many repeated runs (Munjal), and to be aware that an ensemble's gains can sometimes be matched by one larger model (Abe et al.) while other work shows ensembles can be cheaper in FLOPs than one big model (Kondratyuk et al.). The design below is therefore my own synthesis: define cost in measured GPU-seconds (training + inference), compare at both equal member count N and equal GPU-hours, and hold the disagreement scoring function fixed across all variants.

### Cited Findings
- Riedlinger et al. recommend documenting hardware and per-step training time so compute costs can be compared, using multiple seeds (they used 4 random initializations), reporting image-aggregation method (sum/avg/max), score threshold and NMS settings, pretrained-weight choice, and AUC of the AL curve besides performance at a fixed mark. Their MC-Dropout baseline used dropout 0.5 with 10 forward passes. — [Riedlinger et al.](https://www.alphaxiv.org/abs/2212.10836.md)
- Munjal et al.: AL gains over random sampling are inconsistent when seeds/regularization change; they used 5 random initial labeled sets x 5 training seeds = 25 models per AL method and report 1-2.5% std in accuracy among AL methods; under strong regularization AL methods show marginal or no advantage over random. Code: TorchAL. — [Munjal et al., CVPR 2022](https://arxiv.org/abs/2002.09564)
- LabelBench: retraining large models makes large AL experiments prohibitively expensive; "selection-via-proxy" trades model training cost against annotation cost. Seed/repetition protocol not found in the search summary. — [LabelBench](https://arxiv.org/pdf/2306.09910)
- Abe et al.: ensemble benefit for OOD detection is strongly determined by in-distribution accuracy, ensemble diversity does not meaningfully contribute, and a single larger model can match it; a third-party summary notes that this compares predictions, not wall-clock or compute. — [Abe et al., NeurIPS 2022](https://arxiv.org/abs/2202.06985)
- Kondratyuk et al.: ensembles of smaller models can achieve higher accuracy with fewer total FLOPs than a single large model (CIFAR-10, ImageNet), with the gap widening for larger models. — [Kondratyuk et al.](https://arxiv.org/pdf/2005.00570)
- A review notes MC-Dropout needs multiple stochastic test-time runs (typically 10-50) which makes it expensive. A theses-level comparison of deep ensembles vs MC-Dropout for YOLOv8 and a TUM thesis on TTA for real-time detection uncertainty exist, but I did not confirm either matches compute. — [Review of probabilistic detection](https://arxiv.org/pdf/2011.10671), [TUM thesis](https://mediatum.ub.tum.de/doc/1747489/1747489.pdf), [Heidelberg thesis](https://archiv.ub.uni-heidelberg.de/volltextserver/37851/1/Mielke_Maximilian.pdf)
- Classification evidence: TTA hurt log-likelihood of plain deep ensembles before temperature scaling but helped after (reported in a search summary, source paper not identified by me). — [search result](https://arxiv.org/pdf/2011.10671) (unverified attribution)

### Inferences
**Cost accounting (all measured, not FLOP-only):** C(method) = sum of training GPU-s of all trained models + sum of inference GPU-s over the 47K pool (same GPU, same batch size, same I/O path; include NMS/post-processing, exclude one-time data decoding if shared). Report FLOPs too, but decisions are on wall-clock because architectures differ in hardware efficiency (the TRT latencies in the cited tables do not transfer to eager PyTorch).

**Two matching regimes, both reported:**
1. **Iso-N (same number of forward models):** committee of 4 heterogeneous architectures vs 4 seeds of one arch vs 1 model x 4 TTA views vs 1 model x 4 MC-Dropout passes. This isolates the source of diversity at a fixed ensemble size and equal inference passes.
2. **Iso-GPU-hours (total train+infer):** because members differ in cost (Faster R-CNN is about 3-4x slower at inference than RF-DETR-M by my estimates), give the cheap comparators more members/views until the measured cost equals the committee's (e.g., 6-8 TTA views of RF-DETR-M, or 6-8 seeds of RF-DETR-M). TTA and MC-Dropout have much lower training cost than the committee (1-2 trainings vs 4), so also report an "iso-inference-only" row and an "iso-total" row; do not hide that committee training is the dominant fixed cost.

**Baseline set (minimum):**
- B0 random selection; B1 single-model self-uncertainty (max-confidence / entropy of the best member), i.e., what the committee must beat at N=1;
- B2 same-architecture seed ensemble, N=4 (reuse the committee's best-arch model as seed 0 and train 3 more); also 2-arch x 2-seed mixed ensemble to decompose "architecture diversity" vs "N";
- B3 TTA x4 (hflip, 2 scales, brightness) with box fusion (WBF/matching), same S_dis formula applied across views;
- B4 MC-Dropout x4 (and x10 as the published standard from Riedlinger) on one model (requires retraining with dropout in the heads; Faster R-CNN's box head has none by default);
- B5 single larger model (e.g., same-family L/X with FLOPs/time about equal to the 4-member sum), using its own uncertainty, to address the Abe et al. critique;
- B6 2-member committee (current system).
- Keep the scoring function, matching thresholds, aggregation (max/mean/sum over detections), top-K cache and selection budget K identical for all. Match the member quality: report each variant's mAP, because ensembles of stronger models trivially select different images.

**Seeds for the baselines:** at least 3 for the cheap one (seed ensemble uses 4 models per replicate, so 3 replicates = 12 trainings of the cheap arch; if RF-DETR-M at about 1-2 h each that is 12-24 3090-h, which is probably too much, so use 2 replicates of 4 or bootstrap-resample members from a pool of 6 trained seeds).

**What claim is safe:** "heterogeneous committee beats same-architecture seed ensemble at iso-N" supports architectural diversity; "beats at iso-GPU-hours" supports practicality; if it only wins at iso-N, say so.

### Gaps
- No published detection-AL paper found that does iso-compute comparison between committee/TTA/MC-Dropout/seed-ensemble; I could not verify whether the theses above matched compute.
- I did not locate a paper that evaluates TTA-based disagreement vs committee disagreement for image selection in detection at equal budget (CALD-style consistency AL was not fetched).
- LabelBench seed protocol not retrieved.

---

## (c) Ablation design over committee size N = 1, 2, 3, 4

### Takeaway
Because member outputs are cached, all 15 non-empty subsets of 4 members (4 singles, 6 pairs, 4 triples, 1 quad) can be scored for essentially zero extra GPU cost, so do the all-subsets design rather than a fixed add-order; average over subsets within each N (equivalent to averaging over all orderings) and use the 16-coalition game for an exact Shapley value per member. The statistical unit should be images (paired bootstrap) nested in training seeds; with 3 seeds an exact Wilcoxon cannot reach p<0.05, so lean on paired-bootstrap CIs and effect sizes with Holm over the few planned contrasts.

### Cited Findings
- Rozemberczki and Sarkar ("Troupe", arXiv 2101.02153) treat each classifier as a player in a cooperative ensemble game and use Shapley values for ensemble member valuation and pruning, approximated by expected marginal contributions over coalitions of varying size, with a probabilistic error bound; adversarial members get low value. — [Shapley Value of Classifiers in Ensemble Games](https://ar5iv.labs.arxiv.org/html/2101.02153)
- Data Shapley truncated Monte Carlo (skip once marginal contributions are negligible) is the standard approximation for large games; not needed at N=4. — [search summary](https://www.arxiv.org/pdf/2101.02153)
- Demšar (2006): Wilcoxon signed-ranks for two classifiers over multiple data sets, Friedman + post-hoc for more than two, critical-difference diagrams; later work replaced Nemenyi with pairwise Wilcoxon + Holm (less conservative than Bonferroni); Garcia et al. found Holm, Hochberg, Hommel, Holland, Rom give equivalent results; some authors argue omnibus tests are inappropriate for diverse benchmark sets. — [Demšar JMLR](https://jmlr.org/papers/v7/demsar06a.html), [search summary](https://arxiv.org/pdf/1810.07758)
- Seed/variance reference: Munjal used 25 trained models per method and found 1-2.5% accuracy std across methods; Riedlinger used 4 seeds. — [Munjal](https://arxiv.org/abs/2002.09564), [Riedlinger](https://www.alphaxiv.org/abs/2212.10836.md)
- Kuncheva and Whitaker found the ten diversity statistics they studied broadly yield similar results and raised doubts about their usefulness for building ensembles; Tang et al. (2006) argue the measures are naturally ineffective. — [Kuncheva and Whitaker](https://www.lucykuncheva.co.uk/papers/lkml.pdf), [search summary](https://link.springer.com/article/10.1007/s10994-006-9449-2)

### Inferences
**Design (recommended minimal-yet-rigorous):**
1. **Train 4 members once per training seed; 3 training seeds** per member if budget allows (otherwise 2, and downgrade claims). Cache outputs. Members ordered A..D; define the value function v(S) for S subset of members: v(S) = lift@K or AUROC of S_dis(S) against the oracle label (see (d),(e)). N=1 cannot use disagreement; define v({m}) with that member's own uncertainty (1 - max score, or mean entropy), the same as baseline B1.
2. **All 15 subsets** (not a fixed order): reporting only one add-order (e.g. A, AB, ABC, ABCD) confounds N with which member was added last. Report for each N: mean, min, max over C(4,N) subsets (N=1: 4, N=2: 6, N=3: 4, N=4: 1) plus the full list in an appendix heat-table.
3. **Member ranking:** compute exact Shapley phi_m = average of marginal contributions over all 4! orderings (needs the 16 coalition values; 15 plus the empty set convention v(empty)=random baseline), leave-one-out LOO_m = v(ABCD) - v(ABCD \ m), and forward selection (greedy add). Report all three; LOO underestimates a member that is redundant with another (two near-identical members each get about 0 LOO) and Shapley handles it; also expect DETR-family members (RF-DETR, D-FINE, RT-DETR are lineage-related; D-FINE builds on RT-DETR) to overlap, so prefer cross-family members (two-stage CNN, one-stage CNN/YOLO, DETR-with-DINOv2 backbone, DETR-with-HGNet/ResNet).
4. **Control for member quality:** record per-member pool mAP/recall and per-image error rate. (i) include member quality as a covariate: regress v(S) on mean member mAP and on a diversity measure (mean pairwise double-fault or Q) to separate "better members" from "more diverse members"; (ii) a quality-matched contrast: compare subsets with similar mean member mAP; (iii) an equal-quality control by using same-architecture seed ensembles (B2). Abe et al. suggest quality may explain much of the gain, so this control is essential.
5. **Statistics:** 
 - Within a training seed: paired bootstrap over pool images (e.g., 1,000-2,000 resamples, same resampled image indices for all compared subsets); BDD100K is one keyframe per video, so images are close to independent, but stratify the bootstrap by day/night and density bin. Report a 95% CI for v(S) and for differences.
 - Across seeds: treat seeds as blocks. The minimum two-sided p of an exact Wilcoxon signed-rank test is 0.25 at n=3 and 0.0625 at n=5 (0.031 at n=6) (**ESTIMATE from the combinatorics**), so with 3 seeds do not rely on Wilcoxon for significance; report mean difference with seed-level range and a hierarchical bootstrap (resample seeds then images) or a mixed-effects model with random intercept for seed.
 - Planned contrasts only: 1->2, 2->3, 3->4 (three tests) per metric, Holm-adjusted; secondary: 4-arch vs seed-ensemble at N=4. Do not test all 105 subset pairs. If you report a Friedman/Nemenyi across strata as "datasets" (Demšar style), note the number of blocks (e.g. 2 time-of-day x 4 density bins = 8) is small.
6. **Metrics:** lift@K (precision of selected top-K on hard images divided by the base rate; use K in {100, 500, 1000, 3000} and a fraction curve), AUROC and AUPRC of S_dis for the hard label, and curves vs N (mean over subsets with min-max band). Because "hard" base rate is not tiny, also report AUPRC.
7. **Diminishing returns diagnostics:** with only 4 points do not fit a 3-parameter saturation curve. Use (i) marginal gains Delta(N->N+1) with bootstrap CIs and the ratio Delta(2->3)/Delta(1->2); (ii) a 2-parameter fit v(N) = a - b/N (variance-reduction heuristic) as a descriptive check; (iii) to extend the curve cheaply, add same-architecture seeds of the cheapest model to reach N=6-8 as a "saturation probe" (needs 2-4 extra cheap trainings); (iv) ensemble diversity at each N (mean pairwise Q) to see whether the new member is just redundant.
8. **Meaningful effect size (ESTIMATE, set a priori and pre-register):** noise floor from seed/training variation in AL is about 1-2.5 points of accuracy per Munjal; I'd treat a change under about 0.02 AUROC or under about 10% relative lift@K as within noise unless it holds across all 3 seeds and CI excludes 0; call N=3 or 4 "worth it" only if the added GPU-hours/inference cost (about 2x for N=4 vs 2) buys at least about 0.03 AUROC or about 15-20% relative lift@K on the primary label, with CI excluding the threshold.

**Compute for the N ablation:** zero extra GPU after caching. CPU: compute and cache all 6 pairwise detection matchings once, then build S_dis for any subset from pair cache (do not re-run Hungarian matching per subset).

### Gaps
- I did not find a paper that applies Shapley/LOO/forward selection specifically to detector committees for AL selection; Troupe is classification-only.
- Statistical power for 3 seeds cannot be sourced; the Wilcoxon minimum-p values are my combinatorial reasoning, not cited.
- Meaningful-effect-size thresholds are my judgment; no field standard was found for lift@K in detection AL.

---

## (d) Extending the ground-truth vs model-error analysis (E2b) from a 2x2 matrix to N models

### Takeaway
Replace the 2x2 (member A wrong x member B wrong) table with the distribution of K_i = number of members wrong on image i (0..N), compare it against the independence null (Poisson-binomial from the members' marginal error rates) to expose correlated blind spots, and examine S_dis as a function of K_i because disagreement is expected to peak at intermediate K and to be low at both K=0 and K=N. Use pairwise diversity statistics only as diagnostics; the literature doubts they predict ensemble gains.

### Cited Findings
- Kuncheva and Whitaker (Machine Learning 51, 2003) studied ten diversity statistics for binary classifier outputs: four averaged pairwise (Q statistic, correlation, disagreement, double fault) and six non-pairwise; Q is 0 for statistically independent classifiers; double-fault is how often both fail; disagreement is the share of cases where exactly one is correct. — [Kuncheva paper](https://www.lucykuncheva.co.uk/papers/lkml.pdf), [Springer page](https://link.springer.com/article/10.1007/s10994-006-9449-2)
- Their conclusion is that the measures give similar results and their usefulness for ensemble building is doubtful. — [Kuncheva paper](https://www.lucykuncheva.co.uk/papers/lkml.pdf)
- A 2026 arXiv paper, "Are Diversity Metrics Measuring Diversity? A Capability-Controlled Audit of Majority-Vote Gain in LLM Ensembles" (title seen in search results; I did not read it), is directly about whether diversity metrics survive controlling for member capability. — [arXiv 2607.20768](https://arxiv.org/pdf/2607.20768)
- Riedlinger et al. stress that image-level aggregation (sum/avg/max) and score thresholds/NMS change AL results substantially; they also evaluate against both queried images and queried boxes. — [Riedlinger](https://www.alphaxiv.org/abs/2212.10836.md)

### Inferences
(All design recommendations; not cited as published methods.)

**Define "wrong" at two levels, and report both:**
- **Box level (primary):** for each GT box (class-aware, IoU>=0.5; also a COCO-style 0.5:0.95 sensitivity), member m is wrong if no matched detection above a score threshold tau exists. For each GT box, k_b in 0..N = number of members missing it. All-miss rate P(k_b = N) = box-level blind-spot rate. This is finer than image level and avoids aggregation artifacts.
- **Image level:** member wrong on image i if image-level error exceeds a criterion (any FN at IoU 0.5 of non-tiny GT, or F1 < threshold, or per-image AP < threshold, or FN + FP count >= j). Report at 2-3 thresholds because the label definition drives results. K_i = sum_m wrong_m(i).

**Tables/plots for N=4:**
1. Histogram of K_i in {0,1,2,3,4}, with the expected histogram under independence (Poisson-binomial from each member's marginal error rate p_m). Excess mass at K=N and K=0 versus null = correlated errors. "All-wrong blind spot rate" = P(K=N) with bootstrap CI; also P(K>=ceil(N/2)) = majority-wrong rate.
2. Mean and distribution of S_dis for each K value (violin or boxplot): expect an inverted U; blind spots (K=N) are exactly the images the committee cannot flag, so measure "fraction of K=N images in the top-K selection" and the fraction of K>=1 images captured.
3. Rank correlation: Spearman and Kendall tau-b between S_dis and K_i (and K_i/N); K is discrete with heavy ties, so tau-b is preferable; because the relationship is non-monotonic, also report (a) AUROC of S_dis for "K>=1", "K>=ceil(N/2)", "K=N"; (b) correlation between S_dis and an ensemble-level continuous oracle error (e.g., 1 - per-image F1 or per-image AP of the averaged/fused committee prediction, or mean per-member loss), which does not depend on discretizing K.
4. Pairwise diagnostics (6 pairs at N=4): Q statistic, double-fault, disagreement measure, correlation of per-image error indicator, and Jaccard overlap between members' hard-image sets (|H_a and H_b| / |H_a or H_b|), shown as a 4x4 heat map; add non-pairwise Kohavi-Wolpert variance or entropy measure computed from K_i (these are functions of the K histogram, so no extra computation). Interpret with the Kuncheva caveat: use as descriptive diagnostics, and check them against the empirical gain of each subset (correlate subset diversity with subset v(S) across the 15 subsets, with 15 points, control for mean quality).
5. Marginal blind-spot reduction: P(K=N) at N=1 (a model's own error rate), N=2, 3, 4 averaged over subsets: this is a natural "diversity-saturation" curve parallel to the AUROC-vs-N curve.

**Always compare S_dis against trivial baselines:** number of detections, number of GT boxes (density), mean max-confidence; a disagreement signal that merely tracks scene density is not a finding.

### Gaps
- I did not retrieve the full Kuncheva and Whitaker formulas; use the standard 2x2 definitions (N11, N10, N01, N00) from the paper.
- I did not read the 2026 capability-controlled diversity audit; its conclusions are not reported here.
- No published N-way "number of members wrong" analysis for detectors was found.

---

## (e) Avoiding circularity when committee members define "hard"

### Takeaway
Circularity arises if hard images are defined by member errors and S_dis is computed from the same members. Break it with (1) GT-based labels on the pool (BDD100K labeled), (2) a held-out reference detector R trained on disjoint data as an independent difficulty label, and (3) a leave-one-member-out protocol (score from the other N-1 members, label from the held-out member), reporting all three and claiming a result only where they agree; stratify by GT box count and by time-of-day.

### Cited Findings
- BDD100K provides box labels for all 100K keyframes on 10 classes, and per-image weather/scene/time-of-day tags (distributions in the appendix), so day/night and GT-box-count strata are available without extra annotation. — [BDD100K paper](https://arxiv.org/pdf/1805.04687)
- Riedlinger et al. caution that rankings of AL methods do not transfer reliably across datasets/detectors, and recommend reporting aggregation method, thresholds and NMS. — [Riedlinger](https://www.alphaxiv.org/abs/2212.10836.md)
- I found no source defining a "three-label-set approach" by that name for detector committees; the scheme below is my construction.

### Inferences
**Three label sets (my proposal):**
- **L1 oracle-GT hardness of the committee's consensus:** error of the committee-mean/fused prediction vs GT. This is the primary "does disagreement predict real error" test. It is mildly circular (same models produce score and label) but GT-grounded.
- **L2 reference-detector hardness:** error (vs GT) of a held-out detector R trained on data disjoint from both the committee's training set and the evaluation pool (e.g., 3-10K different BDD100K images; strongest affordable architecture, ideally a family not in the committee, or at least a different seed/data split). Hard = R wrong at the same criterion. This decouples label from committee members; report AUROC(S_dis -> L2). Cost 2-6 3090-h.
- **L3 majority-vote hardness (K >= ceil(N/2)):** the member-error-based label from (d); consider it descriptive/circular and show it only next to L1/L2.
- **Leave-one-member-out validity (strongest circularity break):** for each member m, S_dis is computed from S minus {m}; the label is m's own error (and R's error). If disagreement among the others predicts what m gets wrong, that's out-of-member generalization. Averaged over members and subsets.

**Stratification and confound controls:**
- Density: bin by number of GT boxes (e.g., 0, 1-5, 6-15, 16+ or terciles) because any-miss image error rises mechanically with box count and sum/max aggregated S_dis rises with detection count; report AUROC/lift within each bin, a pooled Mantel-Haenszel-style or stratified-bootstrap estimate, and logistic regression of hardness on S_dis adjusting for n_boxes and time-of-day. Include "n_boxes alone" as a baseline predictor.
- Day/night (and dawn/dusk) using BDD100K timeofday attribute; report each stratum and the interaction; night images are hard for all members, so disagreement at night may be low-variance and high-error (blind spots).
- Exclude or separately report empty-GT images (false-positive-only errors).
- Hold the pool, image IDs, and strata fixed across all baselines so tests are paired.
- Avoid leakage: committee training images and R training images must be excluded from the 47K pool and from each other (check overlap by image ID); BDD100K videos contribute one keyframe per video so near-duplicate leakage is low, though similar scenes occur.
- Resolution caveat: small-object misses (traffic lights/signs) at low input resolution produce hardness labels that are partly resolution-driven; check by stratifying by GT box size (small/medium/large).

### Gaps
- No published protocol for "three-label-set" hardness for detection committees found; the scheme is a design proposal.
- No source found on how much label noise or bias a held-out reference detector introduces; recommend a sanity check that AUROC(S_dis -> L1) and AUROC(S_dis -> L2) are within about 0.03 of each other.

---

## (f) Practical scheduling for a student with one GPU: 4-week plan, what to cut first, over-investment risk

### Takeaway
Spend week 1 on measuring real throughput and building a single unified cache schema, then train the two extra members with the cheapest-to-set-up frameworks (Ultralytics YOLO and RT-DETR/RF-DETR are pip-installable), and put the freed compute into the held-out reference R and the seed baseline rather than into a 5th/6th detector. Cut MMDetection/RTMDet and extra training seeds of the whole committee first.

### Cited Findings
- Riedlinger et al. recommend a sandbox (smaller datasets/detectors) for rapid prototyping before validating on full benchmarks, report that this saves up to 32x on BDD100K, and let methods be tested in under half a day. — [Riedlinger](https://www.alphaxiv.org/abs/2212.10836.md)
- Free-tier GPUs: Kaggle caps sessions at about 12 h (9 h in some run types) and a third-party-reported weekly quota of about 30 h; Colab does not publish limits and may not give a GPU. — [Colab FAQ](https://research.google.com/colaboratory/faq.html), [gpuperhour](https://gpuperhour.com/blog/free-cloud-gpus-and-credits)
- RF-DETR forum thread: staff say RF-DETR takes longer per epoch but fewer epochs, and early stopping plus better time estimates were released. — [Roboflow forum](https://discuss.roboflow.com/t/rf-detr-training-for-a-long-time-please-help/9255)

### Inferences
**Which 4 members (my recommendation):** (1) Faster R-CNN R50-FPN v2 (torchvision, two-stage CNN; already in hand), (2) RF-DETR-M (DINOv2-backbone DETR; assumed already in hand), (3) a YOLO-family model via Ultralytics (one-stage CNN, easiest), (4) D-FINE-M or RT-DETR-L as the 4th DETR-lineage member, whichever trains with less friction; avoid carrying both D-FINE and RT-DETR (D-FINE builds on RT-DETR, so errors will be correlated). RTMDet is the first to drop: MMDetection setup on Windows is the highest risk for the lowest marginal diversity.

**4-week plan (3090-class GPU; ESTIMATE):**
- **Week 1:** (a) Timing pilot: 200 training iterations + 200 inference images per candidate to replace every estimate in (a); (b) write the unified cache writer (box fp32, scores fp16, top-300, `score_type`, image_id, resolution) and a pair-matching + S_dis module; (c) train reference R on disjoint data (about 2-6 h) in the background; (d) finish/cache the existing 2 members. Gate: S_dis for N=2 reproduces the current result from cache.
- **Week 2:** train members 3 and 4 (about 3-8 h total, one seed); run all four over the 47K pool in one pass (about 1-1.7 h); build GT-based labels and strata. Gate: sanity histograms of K_i (0..4) look reasonable.
- **Week 3:** E2b N-model analysis (histogram vs independence null, S_dis by K, diversity matrices); 15-subset ablation, Shapley/LOO/forward selection; paired bootstrap CIs and Holm. If time, a second training seed of the committee (about 6-15 h) to run the seed-block analysis.
- **Week 4:** cost-matched baselines (TTA x4, 3 extra seeds of the cheapest arch, MC-Dropout only if time), stratified analyses (day/night, density), write-up, 20-30% time buffer. Optionally a pilot downstream retraining (select K images, retrain once) only if everything else is done.

**Cut order (first to last):** (1) 5th/6th detector and RTMDet; (2) MC-Dropout baseline (needs retraining; replace with TTA + seed ensemble and state it); (3) additional whole-committee training seeds beyond 2 (keep 2-3 seeds only for the cheapest member and the seed baseline); (4) downstream AL retraining loop (lift@K against oracle hardness is a legitimate proxy; Riedlinger's sandbox motivation); (5) Shapley sampling variants (exact is trivial at N=4, keep it); (6) high-resolution (1280) runs for all members, fall back to 960 or 640 for YOLO/RT-DETR if time slips. Never cut: the held-out reference R, the same-architecture seed ensemble baseline at N=4, the all-subset ablation, the density/day-night stratification.

**Over-investment risks:**
- Marginal members are costly in engineering, not GPU time (output semantics, score calibration across softmax vs sigmoid heads, class mapping, resolution). Budget 1-2 days per new framework.
- Diminishing returns are plausible; Abe et al. and the Kuncheva literature caution that diversity metrics/ensemble gains can be mostly explained by member accuracy; do not train a 5th model before the N=1..4 curve shows nonzero slope between 3 and 4 beyond noise.
- Free tiers: a 4-member plan at about 35-140 T4-h will not fit in 4 weeks of Kaggle quota (about 30 h/week, third-party figure) with session interruptions; use checkpoint-resume and shrink (fewer epochs, 640px, 2-3 members) or use the local GPU for training and Kaggle only for pool inference.
- Windows: use persistent workers, local SSD, and avoid DDP; WSL2 only if MMDetection is retained.

### Gaps
- No empirical data on student-scale schedules; the plan is my synthesis based on estimates in (a).
- Kaggle/Colab quota numbers are third-party and variable.
