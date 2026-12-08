# BDD100K and operational definitions of "hard cases" for driving-image detection (ground truth for hard-case rate in top-K vs random)

Research date: 2026-12-03. Method note: ~25 web searches/fetches. Several primary sources (official doc.bdd100k.com, bdd-data.berkeley.edu, nuscenes.org, acdc site, CVPR supplement) could not be fetched (DNS failure / 403 / empty body), and PDF text extraction failed for some arXiv PDFs. Numbers that come from search-engine summaries of PDFs rather than from reading the page myself are flagged "[secondary]". Items from my own background knowledge and NOT verified in this session are marked "[UNVERIFIED]" and placed in Inferences or Gaps only.

---

## Q1. BDD100K facts: size, splits, classes, imbalance, attributes, formats, license, download, noise, other tasks

### Takeaway
BDD100K = 100K driving videos; one keyframe per video (10th second) carries 2D box labels, split 70K train / 10K val / 20K test (test labels are not public). There are 10 detection classes with a very strong car-dominated long tail (rider, bike, motor, train are rare), and every image carries weather / scene / time-of-day tags, so attribute-based hard subsets are available for free. No quantified audit of BDD100K detection label noise was found; the literature uses BDD100K mostly as a base for synthetic label-error benchmarks.

### Cited Findings
**Size and splits**
- Abstract: "100K videos and 10 tasks"; geographic, environmental and weather diversity. — [arXiv 1805.04687](https://arxiv.org/abs/1805.04687)
- Split of the full dataset: 70K train / 10K val / 20K test (100K videos). The reference frame of each video is annotated; the 10th-second frame is used for image tasks. — [BDD100K paper via ar5iv](https://ar5iv.labs.arxiv.org/html/1805.04687); same split and "10th-second frame" in [FiftyOne BDD100K docs](https://docs.voxel51.com/dataset_zoo/datasets/bdd100k.html)
- Dataset Ninja lists the same 3 splits: train 70,000, test 20,000, val 10,000 images. — [Dataset Ninja BDD100K](https://datasetninja.com/bdd100k)
- Related tasks have smaller splits: instance segmentation 7K/1K/2K images; MOT 1,400/200/400 videos; MOTS 60/10/20 videos. — [ar5iv paper](https://ar5iv.labs.arxiv.org/html/1805.04687)
- The 2018-release label files: `bdd100k_labels_images_train.json` has 69,863 entries (not 70,000) and `..._val.json` has 10,000 entries. — reported in a search summary of a paper [secondary]; consistent with the training row total of 69,863 in the table cited below ([arXiv 2611.34252](https://arxiv.org/pdf/2611.34252)).

**Classes and imbalance**
- Paper says the boxes cover 10 categories; its Table 11 names person, rider, car, truck, bus, train, motorcycle, bicycle (plus traffic light and traffic sign make 10). — [ar5iv paper](https://ar5iv.labs.arxiv.org/html/1805.04687)
- Dataset Ninja per-class counts (objects / images containing the class), apparently over all labeled images (denominator not stated; page is internally inconsistent, e.g. says 2,221,128 labeled objects in one place): car 815,717 / 78,951; traffic sign 274,594 / 65,375; traffic light 213,002 / 44,890; person 104,611 / 25,296; truck 34,216 / 21,579; bus 13,269 / 10,235; bike 8,217 / 4,921; rider 5,166 / 4,101. Motor and train are not displayed on the page. Lane and drivable-area are also listed (they are separate tasks). — [Dataset Ninja](https://datasetninja.com/bdd100k)
- Training-set pedestrian count in the paper: 86,047 persons, 1.2 per image (vs Cityscapes 19,654, KITTI 6,336). — [ar5iv paper](https://ar5iv.labs.arxiv.org/html/1805.04687)
- Train class in MOT: only 34 train tracks vs 97K car tracks — shows how rare "train" is. — [ar5iv paper](https://ar5iv.labs.arxiv.org/html/1805.04687)
- Other papers describe BDD100K as long-tailed with car dominant and rider/train/motorcycle rare. — [Tracking Every Thing in the Wild (ECCV'22)](https://arxiv.org/pdf/2207.12978) [secondary]; a class-imbalance paper uses 7 on-road BDD classes (Car, Truck, Bus, Person, Rider, Motor, Bike) — [arXiv 2006.01413](https://arxiv.org/pdf/2006.01413)
- One paper reports ~701,507 car objects in the 70K train images [secondary]; other papers report different train counts (e.g. 443,160 car in a subset) — counts depend on release (2018 vs det_20) and ignore/crowd handling. — search summary of [arXiv 2305.06940](https://arxiv.org/pdf/2305.06940) and others [secondary; conflicting]

**Per-image attributes (weather / scene / time of day)**
- Each image has tags for six weather conditions, six scene types, three times of day; day and night videos are about equal in number according to the paper text. — [ar5iv paper](https://ar5iv.labs.arxiv.org/html/1805.04687)
- Training-split counts (2018 labels, total 69,863), obtained by summing a table in a 2026 preprint [secondary; I computed the sums from its summary]: night (all weather) 27,971 (= 40.0% of 69,863); clear (all times) 37,344 (53.5%); rainy about 5,070 (7.3%; 2,522 day + 2,208 night + 328 dawn/dusk + 12 undefined); snowy about 5,549 (7.9%); foggy 130 (0.19%; 67 night + 48 day + 15 dawn/dusk); rainy-night and snowy-night about 2,200 each; foggy-night 67. — [arXiv 2611.34252 (Becker et al.)](https://arxiv.org/pdf/2611.34252)
- CVPR 2020 supplement chart (full dataset, read from extracted chart text, approximate): ~53,525 clear, 7,125 rainy, 7,888 snowy, 181 foggy, ~39,986 night. — [CVPR 2020 supplement](https://openaccess.thecvf.com/content_CVPR_2020/supplemental/Yu_BDD100K_A_Diverse_CVPR_2020_supplemental.pdf) [secondary, chart text]
- Box-level occlusion/truncation: paper text says roughly half of instances are occluded and ~7% truncated (Fig. 3); for MOT boxes Table 11 gives ~2.2M of 3.3M occluded (~67%) and ~346K truncated (~10%) - the two statements disagree, likely different subsets. — [ar5iv paper](https://ar5iv.labs.arxiv.org/html/1805.04687)
- Fairness-study caveat: per-attribute AP is sensitive to number of positives; small attribute subsets (fog) give noisy AP. — [arXiv 2306.04482](https://www.arxiv.org/pdf/2306.04482) [secondary]

**Label formats and conversion**
- Two label generations: old `bdd100k_labels_images_{train,val}.json` (FiftyOne expects `labels/bdd100k_labels_images_train.json`, `images/100k/{train,val,test}`) — [FiftyOne docs](https://docs.voxel51.com/dataset_zoo/datasets/bdd100k.html); and "Detection 2020 Labels" at `labels/det_20/det_train.json` / `det_val.json` — [SysCV bdd100k-models PREPARE_DATASET](https://www.github.com/SysCV/bdd100k-models/blob/main/doc/PREPARE_DATASET.md)
- Official COCO conversion: `python -m bdd100k.label.to_coco -m det -i bdd100k/labels/det_20/det_${SET}.json -o bdd100k/jsons/det_${SET}_cocofmt.json` (SET = train or val; create `bdd100k/jsons` first). — [PREPARE_DATASET.md](https://www.github.com/SysCV/bdd100k-models/blob/main/doc/PREPARE_DATASET.md)
- Boxes are stored as `box2d` with x1,y1,x2,y2; crowd-attributed boxes are treated as ignore regions in TrackEval's loader; labels include an `occluded` attribute (shown on a related BDD-style dataset). — [TrackEval bdd100k.py](https://www.github.com/JonathonLuiten/TrackEval/blob/master/trackeval/datasets/bdd100k.py); [Sama Drives HF viewer](https://huggingface.co/datasets/SamaAI/sama-drives-california) (not official BDD).
- No official YOLO converter found in sources; a community PyPI package `bdd100-to-yolo` exists. — [PyPI bdd100-to-yolo](https://pypi.org/project/bdd100-to-yolo/)
- The toolkit is `bdd100k` on PyPI built on Scalabel; repo license BSD-3-Clause. — [GitHub bdd100k/bdd100k](https://github.com/bdd100k/bdd100k); [PyPI bdd100k](https://pypi.org/project/bdd100k/1.0.1/)

**License, download, size, mirrors**
- Dataset (not code) license text quoted by Dataset Ninja: Regents of the University of California 2018 copyright; free for educational, research and not-for-profit use; commercial use for BDD/BAIR Commons members. — [Dataset Ninja](https://datasetninja.com/bdd100k)
- Official download requires registration at bdd-data.berkeley.edu (FiftyOne docs: "must download the source data manually"); FiftyOne states 7.10 GB. — [FiftyOne docs](https://docs.voxel51.com/dataset_zoo/datasets/bdd100k.html)
- Dataset Ninja gives 5.39 GB (Supervisely format, full dataset); a Zenodo record lists a bdd100k.zip of 5.8 GB. — [Dataset Ninja](https://datasetninja.com/bdd100k); [Zenodo record 7332349](https://zenodo.org/record/7332349) [size varies by packaging; the 100K-image zip alone is reported by me as ~5.3 GB only from memory - UNVERIFIED]
- Hugging Face mirrors exist, e.g. `karthik789338/BDD100K-Images` (images/100k/{train,val,test}, terms: educational/research/non-profit), `dgural/bdd100k` (FiftyOne, only 10,000 samples = val), `hirundo-io/bdd100k-val`, `ShantyCam/bdd100k-det`, `linxxx3/bdd100k_videos`. — [HF karthik789338](https://huggingface.co/datasets/karthik789338/BDD100K-Images), [HF dgural](https://huggingface.co/datasets/dgural/bdd100k), [HF hirundo-io](https://huggingface.co/datasets/hirundo-io/bdd100k-val/tree/main), [HF ShantyCam](https://huggingface.co/datasets/ShantyCam/bdd100k-det). Unofficial mirrors: check completeness and license before use.

**Test labels**
- FiftyOne docs note test split has no ground truth for closed-set use ("test sample does not provide ground truth"), as reported in a paper summary; the 20K test images are evaluated through the online benchmark. — [FiftyOne docs](https://docs.voxel51.com/dataset_zoo/datasets/bdd100k.html); a paper using only train/val for closed-set detection [secondary]. Practical consequence: only the 80K train+val images have public box labels.

**Annotation noise**
- No systematic quantified audit of BDD100K box labels was found. Schubert et al. (WACV 2024) build a label-error benchmark by simulating errors (drops, flips, shifts) on BDD100K; real errors found by their loss-based method are mostly class flips. — [Schubert et al., WACV 2024](https://openaccess.thecvf.com/content/WACV2024/papers/Schubert_Identifying_Label_Errors_in_Object_Detection_Datasets_by_Loss_Inspection_WACV_2024_paper.pdf)
- Mues et al. flag inconsistent drivable-area labels in BDD100K via N-version validation. — [Mues et al. 2020](https://aqua.cs.tu-dortmund.de/storages/aqua-cs/r/Publications/Mues2020IdentificationSpuriousLabels_-_Identification_of_Spurious_Labels_in_Machine_Learning_Data_Sets_Using_N_Version_Validation.pdf)
- Missing-label detection is the hardest label-error type (REC check paper: up to 66% of errors unidentified, on KITTI pedestrians). — [arXiv 2508.06556](https://arxiv.org/html/2508.06556v2)
- Ground-truth errors in KITTI/nuScenes-style automotive sets affect DNN evaluation. — [Cambridge "inconvenient truth of GT errors"](https://resolve-he.cambridge.org/core/services/aop-cambridge-core/content/view/E6DD1635FACE3CF49C67019E9A10BB5E/S263267362400039Xa.pdf/the-inconvenient-truth-of-ground-truth-errors-in-automotive-datasets-and-dnn-based-detection.pdf)

**Other BDD100K tasks as extra signals**
- Tasks: image tagging, detection, drivable area, lane marking, semantic/instance segmentation (7K/1K/2K), MOT (1,400/200/400 videos), MOTS, plus pose, etc. — [ar5iv paper](https://ar5iv.labs.arxiv.org/html/1805.04687). The drivable-area and lane sets cover ~100K frames (drivable area listed in 76,352 images, lane 76,059 images in [Dataset Ninja](https://datasetninja.com/bdd100k)), so they overlap the detection images and can yield side signals (e.g. no lane / complex lane layouts) for the pool. Instance-seg set is only 10K images, and MOT tracks give occlusion/truncation per box.

### Inferences
- Because test labels are hidden, the usable labelled universe is ~80K images (69,863 + 10,000 entries in the 2018 files). The pool/test protocol must be inside train+val.
- Class imbalance means that "contains rare-class object" flags a small share: images with rider ~4,101 / ~80K labeled ≈ 5% (my computation; the Dataset Ninja denominator is not stated, so treat as approximate), bike ≈ 6%; train images are probably <0.1% [UNVERIFIED, from memory: only a few hundred train instances overall]. Motor was not shown on the source page; its count must be computed directly from the JSON.
- Attribute shares (train, from the 2026 preprint table): night ≈ 40%, rain ≈ 7%, snow ≈ 8%, fog ≈ 0.2%, so random baselines for attribute-based "hard" sets are known and large for night but tiny for fog. Fog is too small to be used as a stable hard set; merge into "adverse weather".

### Gaps
- Official docs (doc.bdd100k.com, bdd-data.berkeley.edu) were not reachable, so the exact current download file names/sizes, exact det_20 JSON schema (attribute keys `occluded`, `truncated`, `crowd`, traffic-light color) and the official license text were not verified first-hand.
- Exact per-class instance counts for train vs val separately (including motor, train) were not found; compute from JSON.
- No source quantifying the rate of missing boxes in BDD100K.
- Primary-source numbers for scene-type (6 values: city street, highway, residential, parking lot, gas station, tunnel - from memory, UNVERIFIED) distribution not retrieved.

---

## Q2. How the literature defines hard / rare / long-tail / corner cases in driving data

### Takeaway
There is no single standard. Definitions fall into: (1) detector-failure-based (false negatives, low IoU, high loss, uncertainty), (2) attribute-based (night, weather, occlusion, small, rare class), (3) density/rareness-based (feature-space density) which is explicitly distinct from difficulty, (4) distribution-shift-based, and (5) scenario/level-based corner-case taxonomies (Breitenstein et al.: pixel, domain, object, scene, scenario levels). Object-level false negatives are the most direct operational definition for 2D detection.

### Cited Findings
- Breitenstein et al. systematize camera-based corner cases in levels: pixel, domain, object, scene, scenario (each harder to detect); follow-up groups detection approaches into reconstruction, prediction, generative, confidence-score and feature-extraction families; Heidecker et al. extended to lidar/radar. — [Systematization of Corner Cases (IEEE)](https://ieeexplore.ieee.org/document/9304789); [Corner Cases for Visual Perception: Guidance on Detection Approaches, arXiv 2102.05897](https://arxiv.org/abs/2102.05897); [Anomaly Detection in AV survey, arXiv 2204.07974](https://arxiv.org/html/2204.07974v2)
- Bogdoll, Breitenstein et al. tie corner-case description to scenario abstraction levels (functional, logical, concrete). — [Description of Corner Cases in Automated Driving, arXiv 2109.09607](https://arxiv.org/pdf/2109.09607)
- Rare vs hard are distinct: "rareness" = lack of data support (low density in detector feature space, estimated by normalizing flows) vs "difficulty" = fundamental ambiguity; improvement on rare examples reported (figure cut off in the fetched text). — [Jiang et al., ECCV 2022, arXiv 2210.08375](https://arxiv.org/abs/2210.08375)
- Failure-based hardness: Ayers et al. define hardness at test time from a detector's FN and FP boxes, allowing composable queries (e.g. missed distant pedestrians). — [arXiv 2209.11559](https://arxiv.org/html/2209.11559v2)
- ReMiss/MissBank argues common hard-example definitions are at image, proposal, class or loss level and do not retain recurring object-level failures after post-processing; it tracks missed-object history in driving data. — [techscience CMC v89n3](https://www.techscience.com/cmc/v89n3/69358/html)
- FocalFormer3D "Hard Instance Probing" defines hard instances as false negatives, identified automatically. — [FocalFormer3D ICCV 2023](https://openaccess.thecvf.com/content/ICCV2023/papers/Chen_FocalFormer3D_Focusing_on_Hard_Instance_for_3D_Object_Detection_ICCV_2023_paper.pdf)
- Missed-detection candidates can be found without GT by comparing detector outputs on similar images/frames (2017) and by detector flicker in video. — [arXiv 1707.00051](https://arxiv.org/abs/1707.00051v3); [arXiv 1808.04285](https://ar5iv.labs.arxiv.org/html/1808.04285)
- OHEM / focal loss are loss-level hard-example methods (training-time, not pool-selection). — summarized in a 2025 paper listed in search results [secondary]; [arXiv 2512.05482](https://arxiv.org/abs/2512.05482) (concept-based explainable mining)
- Attribute-based hardness is reported as condition-dependent: training on clear-day BDD, rain and night hurt pedestrians, buses drop at night, fog/snow comparatively stable (figures from ACDC-based tests, garbled tables; directional only). — [arXiv 2611.00071](https://arxiv.org/pdf/2611.00071) [secondary]
- Per-attribute AP is noisy for rare attribute values. — [arXiv 2306.04482](https://www.arxiv.org/pdf/2306.04482) [secondary]
- Uncertainty/entropy of detector class probabilities is the conventional per-image difficulty baseline in active learning, contrasted with failure-based methods. — [Ayers et al. / ReMiss references above] [secondary]

### Inferences
- For a "hard-case rate in top-K vs random" metric, the cleanest bridge is: map Breitenstein's object-level (small/occluded/truncated/rare-class objects) and domain-level (night/weather) corner cases to concrete measurable flags on BDD100K; scene/scenario-level corner cases are not annotated and cannot be scored.
- Hard (model difficulty) and rare (low density) are different constructs; report both and don't mix them.

### Gaps
- Breitenstein et al. full text was not read (only abstracts/summaries). Exact definitions of each level are from search summaries.
- No source gave a canonical numeric threshold (e.g. "IoU 0.5 and conf 0.3") for "failure"; those are common practice [UNVERIFIED as a standard].
- Per-image loss / per-image AP-based hard-set definitions: no specific paper found in this session that standardizes them.

---

## Q3. A defensible proxy ground truth for hardness on fully-labelled BDD100K, share flagged by each definition, circularity and mitigation

### Takeaway
Use a stack of reproducible definitions, computed on labelled BDD100K: (A) reference-detector failure (image contains >=1 GT FN at IoU 0.5), (B) object-property flags from GT alone (small / occluded / truncated / rare class / crowded), (C) attribute flags (night, rain, snow, fog). Only (B) and (C) are model-independent, and their random-baseline rates can be calculated exactly from the labels. (A) rates depend on the reference model and thresholds and must be measured, not assumed. This section is largely my synthesis; cited facts are limited to attribute shares and general literature.

### Cited Findings
- Attribute-based hard sets with known train shares (2018 labels, 69,863 train images): night ≈ 40.0%, rainy ≈ 7.3%, snowy ≈ 7.9%, foggy ≈ 0.19%, clear ≈ 53.5% (non-clear ≈ 46%). — computed from the table in [arXiv 2611.34252](https://arxiv.org/pdf/2611.34252) [secondary]
- Rare-class sets (per Dataset Ninja images-containing-class counts, denominator ~80K assumed): rider 4,101 images, bike 4,921, bus 10,235, truck 21,579, person 25,296. — [Dataset Ninja](https://datasetninja.com/bdd100k)
- Occlusion: ~half of box instances occluded, ~7% truncated per paper text; ~67% occluded and ~10% truncated per MOT table. So per-image "contains an occluded/truncated object" would flag a majority of images (almost uninformative as a hard criterion) — an inference from the cited stats. — [ar5iv paper](https://ar5iv.labs.arxiv.org/html/1805.04687)
- Label-error caveat: BDD100K GT may miss objects; missing labels are the hardest label error type to detect, so "FPs" of a strong detector can be true unlabelled objects, and "hard = has FN" is robust to this (FN is measured against existing labels) while "hard = has FP" is not. — [arXiv 2508.06556](https://arxiv.org/html/2508.06556v2); [Schubert WACV 2024](https://openaccess.thecvf.com/content/WACV2024/papers/Schubert_Identifying_Label_Errors_in_Object_Detection_Datasets_by_Loss_Inspection_WACV_2024_paper.pdf)
- Hardness is task/detector-specific, so definitions should be query-style and composable. — [Ayers et al., arXiv 2209.11559](https://arxiv.org/html/2209.11559v2)
- Rarity (density) is distinct from difficulty. — [Jiang et al. ECCV 2022](https://arxiv.org/abs/2210.08375)

### Inferences
Candidate definitions (my proposals; rates marked "measure" cannot be known without running a model):
1. **H_FN (detector-failure)**: reference detector (strong, different from the model being evaluated, e.g. a larger detector trained on BDD train only) run on all images; image is hard if >=1 GT box (non-ignore, non-crowd, area >= some minimum e.g. 32x32 px, labelled class matched) has no detection with IoU>=0.5 and conf>=0.3 (class-aware). Expected rate: measure; dense scenes with ~10 cars/image and many tiny distant objects mean the share may be very high (plausibly well above 30-50% if small objects are included) [UNVERIFIED guess]. Fix: restrict to GT above a size/visibility floor, or define on quantile so the rate is controlled.
2. **H_AP / H_loss quantile**: per-image AP (or mean per-GT best IoU, or per-image detection loss) of the reference model; hard = worst decile or quintile. Rate is 10%/20% by construction, giving a clean random baseline; downside: the definition is relative, and per-image AP is undefined/noisy for images with 1-2 GT boxes. Use per-image recall or sum of FN-weighted loss instead.
3. **H_rare-class**: image contains >=1 rider/motor/train/bike (model-independent). Random baseline ≈ 5-10% [computed approx. from cited counts; compute exactly from JSON]; very small for train.
4. **H_small/occluded/crowded**: contains >= N small GT boxes (e.g. area < 32^2 px) / contains occluded+truncated target / GT count above 90th percentile. Compute exactly from labels.
5. **H_attr**: night, rain/snow/fog (≈40%, ≈15%) and intersections (rainy-night, snowy-night, ≈3% each). Model-independent; note fog is only ~0.2% so merge into adverse weather.
6. **H_union / H_count**: score = number of definitions satisfied; report top-K hard rate for each definition and for the union separately, not only a pooled number.
7. **Human-verified subset**: manually label ~200-500 images as "hard / not hard" (from a stratified sample across top-K and random) to validate the proxy (precision of H_* vs human), reporting inter-annotator agreement.

Circularity risks and mitigations:
- Risk: if the same model both ranks images and defines hardness, top-K hard rate is inflated (self-consistency, not usefulness). Mitigation: define H_* with a different architecture / different training data (e.g. reference detector trained with other data or a held-out model from a different family), or use model-independent flags (3-5); report agreement across several reference detectors (e.g. Cohen's kappa between H_FN sets from two detectors).
- Risk: label noise (missing boxes) makes FN-based hardness noisy; use only FN (not FP) definitions, ignore crowd/ignored boxes, and apply a min box size. Spot-check by human review.
- Risk: base-rate sensitivity; always report lift = hard rate in top-K / hard rate in random, with bootstrap CI, and also precision@K and recall of hard cases at K for several K (e.g. 1%, 5%, 10%).
- Risk: threshold arbitrariness (IoU 0.5, conf 0.3); report sensitivity grid (IoU 0.5/0.75, conf 0.25/0.3/0.5).
- Per-attribute AP noise for tiny subsets (fog) → report counts and CIs. — [arXiv 2306.04482](https://www.arxiv.org/pdf/2306.04482)

### Gaps
- No published reference gives the share of BDD100K images that contain >=1 GT FN for a strong detector; must be measured empirically. I did not find per-image-AP- or loss-quantile-based hardness papers on BDD100K to cite.
- No published per-class instance counts for train and val separately including motor and train; compute from det_20 JSON.
- Whether the specific thresholds (IoU 0.5, conf 0.3, 32 px floor, decile) are "most credible" is not settled by any source; this is a design judgement.

---

## Q4. Alternative / complement datasets for the same protocol

### Takeaway
nuImages (93K images, CC BY-NC-SA 4.0, includes rain/snow/night frames) and ACDC (4,006 adverse + 1,503 normal, fully labelled with condition tags) are the best attribute-aligned complements; Foggy Cityscapes gives synthetic-fog pairs; SODA10M offers a huge unlabeled pool but only 20K labelled images in 6 classes; Waymo 2D has only vehicle/pedestrian/cyclist boxes. Per-image condition metadata is the key requirement for attribute-based hard sets.

### Cited Findings
- **nuImages**: ~93,000 labelled images (Dataset Ninja: 93,476 images / 2,122,939 objects) with 2D boxes and instance masks for ~800K foreground objects and 100K semantic masks; includes rain, snow, night; each keyframe has 6 preceding and 6 following frames at 2 Hz; class count 25 (Dataset Ninja) vs 23 (Emergent Mind) - conflicting; license CC BY-NC-SA 4.0 per Dataset Ninja. — [Dataset Ninja nuImages](https://datasetninja.com/nu-images); [Emergent Mind](https://www.emergentmind.com/topics/nuimages); [mmdet3d nuImages README](https://github.com/open-mmlab/mmdetection3d/blob/main/configs/nuimages/README.md/)
- **ACDC**: 4,006 adverse-condition images evenly split across fog, night, rain, snow (+ 1,503 normal in the original; extended version totals 8,012 with half adverse), with fine pixel-level semantic annotation, reference images and uncertainty masks; supports semantic, instance, panoptic segmentation and object detection tasks; extended in IEEE TPAMI 2025. — [ACDC arXiv 2104.13395](https://arxiv.org/html/2104.13395v5)
- **Foggy Cityscapes**: 20,550 images; 550 refined synthetic foggy images with fine annotations, 20,000 others unannotated (coarse set); fog simulated on Cityscapes. — [Sakaridis et al. arXiv 1708.07819](https://ar5iv.arxiv.org/html/1708.07819)
- **SODA10M**: 10 million unlabeled images + 20K labelled images with 6 categories (one table version says 32 - conflict, abstract's 6 is used); 27,833 hours, four seasons, varied weather/period/location. — [SODA10M arXiv 2106.11118](https://arxiv.org/abs/2106.11118v3)
- **Waymo Open (2D camera)**: tight axis-aligned 2D boxes with tracking IDs for vehicles, pedestrians, cyclists (visible part only); weather/time-of-day diversity stated; per-frame context labels not confirmed by search. — [Waymo Open perception](https://waymo.com/intl/en-ca/open/data/perception/)
- Waymo-based rare-vs-hard mining is 3D (Jiang et al.). — [arXiv 2210.08375](https://arxiv.org/abs/2210.08375)
- BDD-based adverse-weather detection research uses subsets like rainy-night/snowy-night (~2,200 train images each) and fog-night (67). — [arXiv 2611.34252](https://arxiv.org/pdf/2611.34252) [secondary]

### Inferences
- Protocol fit: nuImages (night/rain/snow tags exist in scene descriptions [UNVERIFIED mechanism], class-rich, 2D boxes) and ACDC (4 condition tags, detection labels via instance masks) allow the same "attribute + rare-class + FN" definitions. Waymo has few classes (rare-class definition weak). SODA10M is useful as a large unlabeled pool but its 20K labelled images limit GT-based hardness. Foggy Cityscapes is synthetic and fog is too clean as a real hard-case proxy.
- Cityscapes (fine annotated 5,000 images, 8 instance classes - [UNVERIFIED in this session, from memory]) and KITTI (7,481 train images, car/ped/cyclist, with official easy/moderate/hard difficulty from box height, occlusion, truncation - [UNVERIFIED in this session]) can serve as small-scale secondary checks; KITTI's built-in difficulty levels are a precedent for GT-property-based hard definition.

### Gaps
- nuScenes/nuImages official docs and nuscenes.org could not be fetched; class count (23 vs 25) and attribute tag availability unresolved.
- Rainy Cityscapes size (9,432 images was in the query) not verified. Cityscapes and KITTI facts not verified. Waymo context-label schema not verified.

---

## Q5. Data-mining-for-rare-cases works

### Takeaway
Related work spans active learning for detection on BDD100K (benchmarks and frameworks), rare-vs-hard mining by density estimation (Waymo), VLM-based long-tail mining (VLMine, concept-based mining) and failure-history-based mining (ReMiss/MissBank). No source found that directly evaluates "hard-case rate in top-K vs random" on BDD100K.

### Cited Findings
- Active learning for detection on BDD100K: Riedlinger et al. propose a sandbox for fast prototyping/transparent evaluation, results generalize between Pascal VOC and BDD100K; ALBench standardizes AL evaluation for detection; Schneegans et al. evaluate pool-based utility functions with Faster R-CNN on BDD100K; Sbeyti et al. (2025) evaluate on KITTI, BDD100K, CODA. — [arXiv 2212.10836](https://arxiv.org/pdf/2212.10836); [ALBench arXiv 2207.13339](https://arxiv.org/pdf/2207.13339); [Schneegans, SciTePress 2024](https://www.scitepress.org/Papers/2024/123154/123154.pdf); [Sbeyti et al. arXiv 2508.19906](https://arxiv.org/html/2508.19906v1) [all via search summaries]
- Rare-example mining by feature-space density (flow models), cost-aware track mining (Waymo, 3D). — [Jiang et al. ECCV 2022](https://arxiv.org/abs/2210.08375)
- VLMine: long-tail data mining with VLMs (3D detection). — [arXiv 2409.15486](https://arxiv.org/pdf/2409.15486)
- Concept-based explainable data mining with VLM for 3D detection. — [arXiv 2512.05482](https://arxiv.org/pdf/2512.05482)
- Failure-history mining ReMiss/MissBank (driving). — [techscience CMC](https://www.techscience.com/cmc/v89n3/69358/html)
- Query-by-failure at test time (Ayers et al.). — [arXiv 2209.11559](https://arxiv.org/html/2209.11559v2)
- Rare-class BDD gains in tracking (rider +4.7 MOTA, train/motor TETA gains) with long-tail class handling. — [Tracking Every Thing in the Wild](https://arxiv.org/pdf/2207.12978)
- Retrieval-augmented corner case comprehension with VLMs (RAC3). — [arXiv 2412.11050](https://arxiv.org/pdf/2412.11050)

### Inferences
- A useful framing for the project: "top-K selected by uncertainty/score X vs random" is the standard AL-for-detection comparison; the added value is reporting hard-case lift.

### Gaps
- Tesla-style data engine: no citable primary source found in this session (public talks only, [UNVERIFIED]). DiffusionAL (diffusion-based active learning) not searched/found. Edge-case-mining surveys beyond Breitenstein not covered in detail. No AL-for-BDD100K paper's exact pool/test/budget protocol retrieved.

---

## Q6. Practical steps and gotchas to download/convert BDD100K on Windows

### Takeaway
Register on the official site, download "100K Images" and "Detection 2020 Labels" (plus old labels if needed), install the `bdd100k` toolkit, run `python -m bdd100k.label.to_coco -m det ...` per split, then optionally convert COCO to YOLO. Expect Python-version/OpenCV wheel issues on Windows and long-path/zip issues; verify counts after extraction.

### Cited Findings
- Needed files for detection: "100K Images" and "Detection 2020 Labels" from the official site. Unpack labels into `bdd100k/labels/det_20/`; create `bdd100k/jsons`; run COCO converter per split. — [PREPARE_DATASET.md](https://www.github.com/SysCV/bdd100k-models/blob/main/doc/PREPARE_DATASET.md)
- Run the converter as a module (`python -m bdd100k.label.to_coco`). Toolkit depends on `scalabel`; `python3 -m pip install -U scalabel` was suggested. — [PREPARE_DATASET.md](https://www.github.com/SysCV/bdd100k-models/blob/main/doc/PREPARE_DATASET.md); [Scalabel PyPI](https://pypi.org/project/scalabel/0.3.1/)
- A related project reports pip install failures on Python 3.9 / Windows 10 caused by an `opencv-python` version pin (different project, similar symptom). — [datasetinsights issues](https://www.github.com/Unity-Technologies/datasetinsights/issues) [secondary]
- Registration is mandatory and manual download is required for FiftyOne's zoo loader; FiftyOne reports 7.10 GB for its package. — [FiftyOne docs](https://docs.voxel51.com/dataset_zoo/datasets/bdd100k.html)
- Official file list / layout expected by tools: `images/100k/{train,val,test}`, `labels/det_20/det_{train,val}.json`. — [PREPARE_DATASET.md](https://www.github.com/SysCV/bdd100k-models/blob/main/doc/PREPARE_DATASET.md)
- Community YOLO converter on PyPI: `bdd100-to-yolo`. — [PyPI](https://pypi.org/project/bdd100-to-yolo/)

### Inferences
- Windows gotchas (my suggestions, not verified in sources): use a Python 3.8-3.10 virtualenv matching the pinned dependencies; install via `pip install bdd100k` or from GitHub; use `python -m` invocation with forward slashes or quoted paths (PowerShell has no `${SET}` brace expansion: use `$SET`); extract zips with 7-Zip to a short path (e.g. `D:\data\bdd100k`) to avoid the 260-char path limit; 100K images are 70K+10K+20K small JPEGs so extraction on NTFS with antivirus scanning is slow; disk needs ~6-8 GB for the zip plus the same for extracted data; reading images with PIL/OpenCV needs an `imread` that handles non-ASCII paths (project folder here contains Vietnamese characters in `research_notes`, so keep the data path ASCII). [UNVERIFIED]
- Sanity checks after conversion: count images (69,863 or 70,000 depending on label version, 10,000 val), class names (10), and compare COCO category ids; note that the COCO converter may drop/ignore crowd boxes depending on flags.
- For an alternative without official download, the unofficial HF mirrors can be used, but verify license and completeness.

### Gaps
- No Windows-specific official instructions were found; the Windows gotchas above are unverified inferences. The exact pinned Python/OpenCV versions of `bdd100k` were not retrieved.

---

## Q7. Splits for simulating an "unlabeled pool"

### Takeaway
Use the labelled train split (~70K; 69,863 entries in the 2018 JSON) as the unlabeled pool (ignore labels for selection, keep them for ground-truthing hardness) and the 10K val set as a held-out evaluation/test; test 20K has no public labels so it cannot be used. Establish the reference model on a disjoint portion to avoid circularity.

### Cited Findings
- Labelled splits: train 70K, val 10K, test 20K (test unlabeled for closed-set work). — [Dataset Ninja](https://datasetninja.com/bdd100k); [FiftyOne docs](https://docs.voxel51.com/dataset_zoo/datasets/bdd100k.html)
- AL benchmarks for detection on BDD100K use pool-based cycles with train/test partitions; exact budgets vary by paper (see Riedlinger sandbox, ALBench). — [arXiv 2212.10836](https://arxiv.org/pdf/2212.10836); [arXiv 2207.13339](https://arxiv.org/pdf/2207.13339)
- Closed-set detection papers use train and val only since test has no GT. — [search summary of Table III paper] [secondary]

### Inferences
Suggested protocol (my design):
- Pool = train 69,863/70,000. Hard-case GT computed on the pool with a reference model trained on a *different* data partition (e.g. train a reference detector on 50% of train, evaluate hardness on the other 50%, or use val for the reference detector's training only if the final evaluation is done elsewhere) so that the ranking model and the hardness-defining model differ.
- Final test = val 10K (rank and measure the top-K hard rate within val too, as an out-of-pool check).
- Optional second pool split to test generalization: nuImages / ACDC as external sets with the same attribute/FN definitions.
- Report: hard rate in random-K (mean of >=20 random draws, with CI) vs top-K for K in {100, 500, 1,000, 5,000}, lift, and precision/recall at K, for each definition separately.

### Gaps
- No published standard pool/test split for "hard-case mining" specifically on BDD100K.
