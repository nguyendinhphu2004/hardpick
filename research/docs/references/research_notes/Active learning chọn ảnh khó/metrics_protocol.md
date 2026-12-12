# Evaluation metrics and experimental protocol for validating "hard-sample selection by model uncertainty/disagreement" ranking for object detection (BDD100K-style)

Scope note: as of 2026-12. Sources were fetched in this session unless marked "(not fetched)". Facts in "Cited Findings" are from sources; formulas, code hints and recommendations in "Inferences" are my own derivations or standard textbook material and are labeled as such. Several PDFs (Zhan et al., ALBench, Ji et al. WACV'23, Riedlinger PDF) came back unreadable; where I could not read them I say so in Gaps.

---

## Q1. Which exact metric set should a mid-level project report to be both on-spec (hard-case rate in top-K vs random) and scientifically rigorous?

### Takeaway
Report three tiers: (1) on-spec primary = hard-case rate (precision@K) in top-K vs random, with lift, Wilson/cluster-bootstrap CIs, at several K; (2) ranking-quality = AUROC/AUPRC, NDCG@K, Spearman/Kendall, gain curve, risk-coverage/AURC; (3) downstream AL = mAP vs labeled images AND vs labeled boxes, AUC of the AL curve, labels-to-X%-of-full-data, rare-class/attribute-slice AP, plus selected-set diversity/redundancy. Literature on detection-AL shows that image-wise gains can vanish when counted in boxes, so tier (3) must include a box-wise axis.

### Cited Findings
- Riedlinger et al. (AL for detection "sandbox", datasets include BDD100k, Pascal VOC; YOLOv3/RetinaNet/Faster R-CNN) report results against both queried images and queried bounding boxes; uncertainty methods usually beat Random counted in images, but with boxes the gap narrows or vanishes, which they attribute to uncertainty methods favoring images with many GT boxes — [arXiv 2212.10836 (HTML v1)](https://arxiv.org/html/2212.10836v1)
- Same paper: on BDD100k, to reach 90% of full-data mAP50, YOLOv3 needed 5871 images with Random vs 5913 with Mutual Information; in boxes 116,362 (Random) vs 125,050 (MI). For Faster R-CNN, Random beat MC Dropout and MI in boxes (129,219 vs 130,534 / 132,856); the paper states Random beat an informed baseline in six cases overall — [arXiv 2212.10836 (HTML v1)](https://arxiv.org/html/2212.10836v1)
- Same paper recommends reporting both image-wise and instance-wise curves, and using AUC of the AL curve alongside a fixed-mark metric because a fixed mark "may lead to wrong conclusions" when curves cross; AUC rank correlations with the final 90%-mark ranking averaged above 0.72 and AUC was more stable than mAP50 at a single point. Image score = sum over predicted instances; baselines Random, Entropy, Probability Margin, MC Dropout, Mutual Information — [arXiv 2212.10836 (HTML v1)](https://arxiv.org/html/2212.10836v1)
- LabelBench reports accuracy vs label budget after each batch, and "label savings" = reduction in annotation cost to reach the same accuracy as random (>4x on CIFAR-10); it does not report area under the curve; balanced accuracy/macro-F1 used for imbalanced data; high variance on iWildCam attributed to rare classes possibly getting no labels — [LabelBench arXiv 2306.09910 v4](https://arxiv.org/html/2306.09910v4)
- CALD evaluates with mAP@IoU0.5 on VOC and COCO-style mAP (IoU 0.5:0.95) on COCO, Faster R-CNN and RetinaNet (ResNet50-FPN), averages of three trials — [CALD arXiv 2103.10374 via search](https://arxiv.org/pdf/2103.10374.pdf). (The "+2.9/2.8/0.8 mAP over random" figure came from an aggregator summary only; unverified.)
- PPAL = two-stage (difficulty-calibrated uncertainty sampling, then category-conditioned matching similarity + k-means++ diversity); official code on MMDetection; initial labeled sets 2% (COCO) and 5% (VOC) — [PPAL arXiv 2211.11612](https://arxiv.org/abs/2211.11612v2), [PPAL GitHub](https://github.com/ChenhongyiYang/PPAL)
- MI-AOD: image uncertainty via MIL re-weighting of instance uncertainties from two adversarial instance classifiers; reported against 5-20% labeled on VOC07+12 and 2-10% labeled on COCO (RetinaNet) — [MI-AOD arXiv 2104.02324](https://arxiv.org/abs/2104.02324)
- TIDE decomposes detection errors into six types (classification, localization, both, duplicate, background, missed; plus FP/FN effect) from prediction files only; packaged as `tidecv` (drop-in for COCO toolkit; supports COCO, LVIS, Pascal, Cityscapes) — [TIDE arXiv 2008.08115](https://arxiv.org/pdf/2008.08115.pdf), [tidecv on PyPI](https://pypi.org/project/tidecv/)
- Selective classification: risk-coverage curve = selective risk (loss averaged over accepted inputs) as a function of coverage (probability mass of accepted region); AURC is the standard summary (Cattelan and Silva 2023 describe it so; max softmax probability is the standard baseline) — [Geifman & El-Yaniv 2017, arXiv 1705.08500](https://arxiv.org/abs/1705.08500), [arXiv 2305.15508](https://arxiv.org/pdf/2305.15508v2)

### Inferences
Recommended metric set (names + formulas; own derivation / standard, not from a single fetched source).

**Definitions.** Pool/eval set of N images, each with a binary hard label y_i in {0,1} and a continuous per-image error e_i >= 0. Base rate p = P/N with P = sum y_i. Score s_i (higher = harder). Top-K = K highest scores.
- Hard label options (report the primary + 1-2 sensitivity variants): H1 = image has >=1 missed GT object (FN at IoU 0.5, score thr tuned for F1) by the current model; H2 = per-image F1@0.5 < 0.5 (or per-image error in top decile); H3 = contains a rare-class/slice object that is missed; H4 = hard for an independent reference model (other seed/architecture) -> tests that "hard" is not just idiosyncratic to the scorer. Compute y_i against GT on the pool offline (GT exists for a benchmark pool), but only for evaluation, never fed to the selector.
- e_i for NDCG/correlation: e.g. e_i = FN_i + FP_i at the operating threshold, or 1 - F1_i, or per-image detection loss.

**Tier 1 (on-spec):**
- precision@K (= hard-case rate in top-K) = (1/K) * sum_{i in TopK} y_i
- recall@K = sum_{i in TopK} y_i / P
- lift@K = precision@K / p (enrichment factor, same as EF in virtual screening); also "excess hard cases" = K*(precision@K - p).
- normalized lift (own suggestion; avoids saturation confusion) = (precision@K - p) / (min(1, P/K) - p) in [0,1], 1 = oracle.
- Random reference: E[precision@K] = p; report the empirical mean +/- sd over >=200 random draws (not just a single draw) plus the analytic hypergeometric variance Var = p(1-p)/K * (N-K)/(N-1).
- Oracle reference: select by true e_i. Also report trivial-heuristic baselines (score = number of predicted boxes; mean brightness; image-level max confidence) because uncertainty sums correlate with box count (Riedlinger finding above).

**Tier 2 (ranking quality):**
- AUROC (`sklearn.metrics.roc_auc_score(y, s)`), AUPRC/AP (`average_precision_score(y, s)`; chance level = p, so report AP/p too).
- NDCG@K with graded relevance e_i: DCG@K = sum_{r=1..K} (2^{e_(r)} - 1)/log2(r+1) or the linear gain e_(r)/log2(r+1); NDCG = DCG/IDCG. `sklearn.metrics.ndcg_score(y_true[None], y_score[None], k=K)` (note: ties handling via `ignore_ties`; gains linear by default; clip/scale e_i so exponential gain does not blow up).
- Spearman `scipy.stats.spearmanr(s, e)`, Kendall tau-b `scipy.stats.kendalltau(s, e)`; also partial correlation controlling for #GT boxes and image brightness to show signal beyond object density.
- Gain / cumulative-capture curve: x = fraction of pool inspected (top-q), y = fraction of all hard images captured = recall@(qN); lift curve = y / x. Report area between curve and diagonal (equiv. to rank-AUC-like quantity).
- Risk-coverage for "selective prediction" view: sort images ascending by s, keep the least-hard c fraction; risk(c) = mean e (or hard rate) among kept; AURC = integral_0^1 risk(c) dc (numerical trapezoid); compare with random (flat at mean e) and oracle (sort by e); excess-AURC = AURC - AURC_oracle. A good hardness score gives low risk at low coverage (it correctly puts easy images first). This is the same information as the gain curve, expressed in the Geifman & El-Yaniv framework; use it only as a secondary plot.

**Tier 3 (downstream; see Q4 for details).**

**Code-level hints.** `pycocotools.cocoeval.COCOeval`: `stats[0]`=AP@[.5:.95], `stats[1]`=AP50, `stats[3..5]`=APs/m/l; per-class AP from `E.eval['precision']` (shape [T,R,K,A,M]; use `[:, :, k, 0, 2]`, drop entries == -1, mean); slice AP by setting `E.params.imgIds = ids_of_slice` before `evaluate()`. Per-image TP/FP/FN: use `E.evalImgs` or write own matcher at IoU 0.5 (needed for y_i, e_i). TIDE: `from tidecv import TIDE, datasets; tide=TIDE(); tide.evaluate(datasets.COCO(gt), datasets.COCOResult(res), mode=TIDE.BOX); tide.summarize()` to compare error-type composition of top-K-selected vs random-selected images (API from package docs; not re-verified).

### Gaps
- No source found that defines "hard-case rate / lift@K" specifically for detection-AL ranking validation; the Tier 1/2 formulas are adapted from IR / virtual screening / selective-prediction conventions (NDCG, enrichment factor) and not cited to a detection paper.
- AURC/E-AURC original definitions: the Geifman & El-Yaniv 2017 paper defines risk-coverage; the name "AURC" attribution was not confirmed in fetched text.
- Did not fetch TIDE docs for exact API; snippet-level only.

---

## Q2. How should K and the base rate be chosen so the comparison is meaningful (e.g., base rate 30% => max lift 3.3x)?

### Takeaway
Max lift is capped: lift_max = min(1/p, N/K). With p = 0.30 the cap is 3.33x only while K <= P (= pN); beyond that it falls to N/K. Choose a hard definition giving roughly p = 5-20% (so the cap is >= 5x and there is room to see differences), report multiple K tied to the AL batch size and as percentiles of the pool, and put CIs on each.

### Cited Findings
- AL experiments in the literature fix the initial labeled fraction and per-round batch to specific budgets (e.g., PPAL: 2% COCO / 5% VOC initial set; MI-AOD: 2-10% COCO and 5-20% VOC budgets; LabelBench: batches 30,000 of ImageNet over 20 iterations, CIFAR-10 batches 1,000/200, first batch random) — so K should be tied to a realistic batch/budget rather than arbitrary — [PPAL GitHub](https://github.com/ChenhongyiYang/PPAL), [MI-AOD arXiv](https://arxiv.org/abs/2104.02324), [LabelBench v4](https://arxiv.org/html/2306.09910v4)
- Riedlinger et al. BDD100k sandbox restricts to clear-weather daytime (pool 12,454 images; val split halved into 882 val / 882 test) — an example of a reduced, controlled pool for fast iteration — [arXiv 2212.10836 (HTML v1)](https://arxiv.org/html/2212.10836v1)
- BDD100K: detection keyframe is the frame at the 10th second of each video; 100K videos split 70K/10K/20K; public detection labels exist only for train (69,863 entries) and val (10,000 entries) — [BDD100K via search](https://arxiv.org/abs/1805.04687), [Voxel51 docs](https://docs.voxel51.com/dataset_zoo/datasets/bdd100k.html). (Sources conflict on clip length details; not important for this task.)

### Inferences
**Bounds.** precision@K <= min(1, P/K); lift@K <= min(1/p, N/K). Examples: p=0.30: cap 3.33x for K<=0.30N, and N/K for larger K (K=0.5N -> 2x). p=0.10: cap 10x for K<=0.1N. A lift of 1.8x with p=0.30 is 54% of the cap — report normalized lift to make the headroom explicit.

**Choosing p (hard definition).** Pick the threshold so that p is about 5-20% on the pool; avoid p > 30% (little headroom; random is already strong: Bernoulli noise dominates). Report sensitivity at 2 other thresholds (e.g., p ~ 10% and 20%). If p is naturally high (e.g., "any FN at IoU 0.5" in crowded BDD scenes can be >50%), switch to a stricter definition (>=2 FN, or F1 < 0.5) rather than reporting lifts near 1.

**Choosing K.**
- Report K in {100, 500, 1000, 5000} (the task's grid) AND percentile cut-offs {1%, 5%, 10%} of the pool, so results transfer between pool sizes. Primary K = the AL batch size used in the downstream experiment (so that precision@K describes exactly the set that will be labeled).
- Keep K <= P for the interpretable cap 1/p; if K > P, switch headline to normalized lift.
- Precision CI half-width at precision~0.6 (Wilson, 95%): K=100 -> about +/-0.095; K=500 -> +/-0.043; K=1000 -> +/-0.030; K=5000 -> +/-0.014 (own calculation, i.i.d. assumption). At K=100 a lift difference smaller than about 0.3 (with p=0.3) cannot be resolved; use K=100 only as a "head of ranking" diagnostic, not for a verdict.
- Clustering caveat: images from the same video/trip are correlated, so the effective sample size is smaller than K; CIs must be cluster-aware (see Q3).

**Finite pool vs generalization.** On a fixed pool the top-K precision is an exact number, not an estimate; CIs reflect (a) seed-to-seed variation in the model and (b) generalization to new data. To get (b), evaluate the scorer on a held-out set split by video (never used to train the scorer) and use percentile-K.

**Random baseline.** E[precision@K]=p, but report p with its own CI (it is estimated on the pool/test); lift = ratio of two estimated quantities -> use bootstrap for the ratio, not a delta of Wilson endpoints.

### Gaps
- No source specifying recommended p or K for hardness-ranking validation; the above is derived from first principles.
- The exact BDD100K hard-case base rate for any chosen definition is unknown until computed on the project's detector; I did not find a published number.

---

## Q3. What statistical procedure should be used to compare methods across seeds/folds?

### Takeaway
Use a paired design (same initial sets/seeds across methods), >=5 seeds (3 is the literature minimum but cannot reach significance in rank tests), report mean +/- sd and bootstrap CIs of paired differences vs Random, apply Holm correction when comparing many methods to the Random control, and use cluster (video-level) resampling for image-level metrics.

### Cited Findings
- Munjal et al.: drew 5 random initial labeled sets and trained 5 times on each (25 runs per AL method); checked normality (Kolmogorov-Smirnov) and equal variance (Levene); normality failed in all experiments and equal variance was rejected in 4 of 6, so they used non-parametric Kruskal-Wallis followed by Games-Howell post-hoc at alpha=0.05; reported mean +/- std; most AL differences were comparable to 1-2% std — [Munjal et al. via ar5iv](https://ar5iv.labs.arxiv.org/html/2002.09564), [CVPR 2022 page](https://openaccess.thecvf.com/content/CVPR2022/html/Munjal_Towards_Robust_and_Reproducible_Active_Learning_Using_Neural_Networks_CVPR_2022_paper.html)
- Munjal et al.: with strong regularization (random augmentation + SWA, optionally Shake-Shake) CIFAR10 random baseline went 69.16% -> 84.45% and CIFAR100 34.73% -> 48.92%, and the differences among AL methods became negligible; hyperparameters tuned with Optuna (50 trials) at every AL iteration — [Munjal et al. via ar5iv](https://ar5iv.labs.arxiv.org/html/2002.09564)
- Ji et al. (WACV 2023): uncontrolled sources of randomness (e.g., random initial sets) lead to contradictory conclusions; they group factors into learning setup, randomness, execution environment, test 7 AL methods on CIFAR-10/100, and give a framework to fix/contain randomness; code github.com/intellisec/eval-al — [Ji et al. WACV 2023 via search](https://openaccess.thecvf.com/content/WACV2023/papers/Ji_Randomness_Is_the_Root_of_All_Evil_More_Reliable_Evaluation_WACV_2023_paper.pdf), [project page](https://intellisec.de/research/eval-al) (full text not read; 403/binary)
- Riedlinger: AL curves averaged over four random initializations with pointwise std across seeds; rankings of methods unstable across tables/detectors; the paper says AL curves "do not trivially generalize" across dataset/detector/metric combinations — [arXiv 2212.10836 (HTML v1)](https://arxiv.org/html/2212.10836v1)
- LabelBench: 4 trials on CIFAR-10/100/fMoW, 2 on ImageNet (compute), uncertainty as standard error shown as confidence intervals; tune hyperparameters on a ~10% validation set held fixed across batches — [LabelBench v4](https://arxiv.org/html/2306.09910v4)
- CALD: 3 trials per method and detector — [CALD](https://arxiv.org/pdf/2103.10374.pdf)

### Inferences
(Standard statistics; own recommendations. Items marked * are well-known references not fetched this session: Demsar 2006 JMLR https://jmlr.org/papers/v7/demsar06a.html; Dietterich 1998 Neural Computation; Nadeau & Bengio 2003; Agarwal et al. 2021 "Deep RL at the edge of the statistical precipice" (rliable) arXiv 2108.13264; Brown, Cai, DasGupta 2001 binomial intervals.)*

1. **Unit of replication = seed** (initial set + training seed + any stochastic scoring such as MC-dropout). Image-level observations within a seed are not independent replicates.
2. **Paired design.** All methods share the same L0 per seed and the same retraining recipe; analyze d_s = metric_method(s) - metric_random(s). Report mean(d), sd(d), and a 95% CI.
3. **Seeds.** 3 is the literature floor (CALD) but a two-sided exact Wilcoxon signed-rank test needs n >= 6 to reach p < 0.05 (minimum p = 2/2^n: n=5 -> 0.0625, n=6 -> 0.031). Use >= 5 for the main comparison (>= 6 for a rank test) and 10 for the cheap Tier-1/2 ranking metrics (they need no retraining of the AL loop, only scorer training). With few seeds prefer estimation (CI of paired difference, effect size) over p-values; say so.
4. **Tests.** Paired t-test on d_s only if n >= ~8 and d_s looks symmetric; otherwise Wilcoxon signed-rank or a sign-flip permutation test on d_s (exact, no normality assumption — cf. Munjal's normality failures). For a method-vs-all comparison on one dataset: Friedman over seeds as blocks + Holm-corrected pairwise tests vs Random as control (Demsar*). Avoid i.i.d. t-tests on image-level data and avoid Nadeau-Bengio-free resampled t-tests (inflated type I error)*.
5. **CIs for Tier-1/2 metrics.**
   - precision@K (single seed, one set of K images): Wilson interval (`scipy.stats.binomtest(k, K).proportion_ci(method='wilson')` or `statsmodels.stats.proportion.proportion_confint(k, K, method='wilson')`); Clopper-Pearson (`method='beta'`) when k/K near 0/1 or K small (K=100). Wilson is preferred for coverage at small K; Clopper-Pearson is conservative (Brown-Cai-DasGupta*).
   - Because frames/clips are correlated, the Wilson CI is optimistic: also compute a **cluster bootstrap** (resample videos/sequences, not images; >= 2000 resamples; percentile or BCa via `scipy.stats.bootstrap` with `paired=True` where applicable) and report the wider one.
   - lift: bootstrap the ratio precision@K/p jointly (same resampled videos for numerator and denominator); do not divide Wilson endpoints unless p is treated as known.
   - AUROC: DeLong or cluster bootstrap; AUPRC: bootstrap only.
   - precision@K vs random: one-sided hypergeometric/Fisher exact test (`scipy.stats.hypergeom.sf(k-1, N, P, K)`) gives the p-value that random selection would do as well on this fixed pool; cluster-permutation (shuffle score labels at video level) is the stricter version.
   - Across seeds: aggregate per-seed lift; report mean, sd, min-max, and bootstrap CI over seeds; consider interquartile mean/stratified bootstrap (rliable*) only if >= 10 runs.
6. **Multiple comparisons.** Pre-declare primary metric (lift@K at the batch-size K + AUBC); treat everything else as secondary; Holm-correct across methods in the primary family.
7. **Curve comparisons.** Compare AUBC (single number) per seed; do not claim wins from a single budget point if curves cross (Riedlinger).

### Gaps
- Could not read the full Ji et al. text (403 / binary PDF) so their exact recommended number of runs and statistics are not reported; Zhan et al. (DeepAL+) statistical protocol also unread (PDF binary).
- No fetched source on detection-specific tests; Demsar, Dietterich, rliable cited from memory (not fetched).

---

## Q4. Compact experiment table and minimal plan with approximate compute budget (covers downstream AL metrics, baselines, ablations, protocol, BDD100K leakage)

### Takeaway
Run a two-stage plan: Stage A (cheap, no AL loop): train the detector on a small labeled set L0 per seed, score the unlabeled pool with each selector, and report Tier-1/2 ranking metrics on a video-disjoint evaluation set. Stage B (pilot): 3-5 rounds of AL with a fixed retraining recipe and a random baseline, report mAP/AP50/rare-class/slice AP vs images AND boxes, AUBC, labels-to-90%, and selected-set diversity. Split by video/trip; BDD100K detection keyframes are one per video, but multi-frame extractions are not.

### Cited Findings
- BDD100K detection frames: one keyframe (10th second) per video; official split by video 70K/10K/20K, labels public only for train+val — [BDD100K paper](https://arxiv.org/abs/1805.04687), [Voxel51 BDD100K docs](https://docs.voxel51.com/dataset_zoo/datasets/bdd100k.html)
- Riedlinger sandbox: BDD100k compute reduced up to 32x and VOC up to 14x with down-scaled detectors (YOLOv3 61.6M->10.3M params; RetinaNet/Faster R-CNN with ResNet18) and a reduced pool; experiments run in under half a day on one V100; sandbox AUC rankings correlate with the full setup (Faster R-CNN VOC-BDD 0.9) but "do not trivially generalize" — [arXiv 2212.10836 (HTML v1)](https://arxiv.org/html/2212.10836v1)
- Riedlinger baselines: Random, Entropy, Probability Margin, MC Dropout, Mutual Information; 4 random inits; reference mark 90% of full-data mAP50 — [arXiv 2212.10836 (HTML v1)](https://arxiv.org/html/2212.10836v1)
- Detection-AL methods to include as stronger baselines: MI-AOD (instance uncertainty + MIL), CALD (consistency under augmentation), PPAL (uncertainty then diversity via k-means++) — [MI-AOD](https://arxiv.org/abs/2104.02324), [CALD](https://arxiv.org/pdf/2103.10374.pdf), [PPAL](https://arxiv.org/abs/2211.11612v2)
- Munjal et al. guidelines: repeat across architectures and budget sizes; include a strongly-regularized random baseline; test transferability of AL-selected sets across architectures; share config files and the index sets for train/val/test/AL-drawn splits and training scripts — [Munjal et al. via ar5iv](https://ar5iv.labs.arxiv.org/html/2002.09564)
- LabelBench: tune hyperparameters on ~10% validation set, fix across batches, report configs; label efficiency depended more on the semi-supervised method than the AL strategy; first batch random; selection-via-proxy about 1% lower pool accuracy on fMoW/ImageNet — [LabelBench v4](https://arxiv.org/html/2306.09910v4)
- Zhan et al. DeepAL+ re-implements 19 DAL methods across 10 image-classification datasets, studies batch size and number of epochs; claimed as the largest comparative study — [arXiv 2203.13450](https://arxiv.org/abs/2203.13450)
- ALBench / Riedlinger-style findings: random-selection performance is reported inconsistently across works; some published AL methods fall below random when re-run; ALBench proposes a shared framework — [ALBench arXiv 2207.13339 (via search summary)](https://arxiv.org/pdf/2207.13339), [Deep AL: A Reality Check arXiv 2403.14800 (via search)](https://arxiv.org/html/2403.14800v1)

### Inferences
**Downstream AL metrics (formulas / code).**
- Learning curve: mAP (COCO AP@[.5:.95]) and AP50 on a fixed held-out test set vs (a) number of labeled images and (b) number of labeled boxes (and, if available, annotation time model T = a*images + b*boxes; a, b not sourced here; use measured times or state assumed values).
- AUBC / ALC = (1/(B_max - B_0)) * integral_{B0}^{Bmax} mAP(b) db by `numpy.trapz` on the round points (linear interpolation, like Riedlinger); normalize by x-range so different-budget runs are comparable. Report as mean +/- sd over seeds, and as paired difference vs Random.
- Label-efficiency: labels(M, X) = smallest budget where mean mAP >= X% of full-data mAP (Riedlinger: X=90%); labeling saving = 1 - labels(M)/labels(Random). Report with bootstrap CI over seeds; if the curve never reaches X within budget say "not reached" rather than extrapolating.
- Per-class / long-tail: AP per class, mean AP of rare classes (train, rider, motorcycle, bicycle, etc. in BDD100K; define rare = bottom-k by train count), class-wise count histogram of selected boxes; macro-average. Slices: AP on night / rain / snow / foggy / tunnel subsets from BDD100K attribute labels (`weather`, `timeofday`, `scene`) via `params.imgIds`. Report slice sample sizes (small slices => wide CIs).
- Selected-set diversity/coverage (computed on each round's query batch Q): (i) class histogram vs pool, JS divergence JS(hist_Q || hist_pool), and entropy of box-class distribution; (ii) embedding coverage: mean over pool of min distance to Q (k-center objective) and covering radius, using backbone/global-pooled or CLIP features; (iii) redundancy / near-duplicate rate = fraction of pairs in Q with cosine sim > tau (tau chosen from validation, e.g., pHash/feature distance) or share the same video/trip, plus number of unique videos / |Q|; (iv) mean #GT boxes per selected image vs pool (density confound). Top-K uncertainty is expected to cluster; this is an hypothesis to test, I did not find a cited quantitative source.

**Baselines (rows).** Random (multi-draw); Max-entropy / least-confidence / margin (per-image aggregation: sum, mean, max over predicted boxes); MC-dropout (T=5-10 passes) or deep ensemble of 2-3 models/TTA-disagreement; CALD (consistency); loss-prediction (Yoo & Kweon, not fetched); core-set / k-center greedy (Sener & Savarese, not fetched); MI-AOD or PPAL as strong detection-specific references (PPAL's reference code is the easiest to run since it builds on MMDetection); the proposed method: two-model disagreement (e.g., box-matched IoU/class disagreement between two detectors) and hybrid disagreement + diversity (k-means++ on embeddings in top-M pool, as in PPAL's second stage).

**Ablations.** (1) aggregation over boxes (sum / mean / max / top-n / class-difficulty-weighted); (2) K / batch size (100/500/1000/5000); (3) score calibration (raw vs temperature-scaled vs rank-normalized/per-class z-score; matters because disagreement and entropy are on different scales); (4) single model vs two-model disagreement vs hybrid with diversity; (5) number of ensemble members/TTA transforms/MC passes (cost-benefit); (6) removing trivial-density confound (stratify by #boxes bucket).

**Protocol checklist.**
- Splits (by video/trip): pool P (unlabeled, labels hidden to AL), validation V (for model selection/early stopping only; ~10% in LabelBench; keep constant across methods and rounds), test T (never used for selection, hyperparameter tuning), plus a ranking-evaluation set R for Tier-1/2 (video-disjoint from the data used to train the scorer; may be P itself with GT hidden to the selector). Publish index files (Munjal).
- Same retraining recipe in each round (re-train from pre-trained init or continue; pick one, keep fixed; same epochs/LR/augmentation; strong augmentation for Random as in Munjal). Fixed rounds (e.g., 5) with fixed batch size; first batch random and shared.
- Seeds >= 5 (3 if compute-bound, then report as exploratory), same L0 per seed across methods; record seed for model init, data order, MC-dropout, and k-means.
- Report both images and boxes on the x-axis; report test mAP on the full test set plus slices.
- **BDD100K leakage.** The standard 100K detection set has one keyframe per video, so the official 70K/10K/20K split is already by video (cited). Leakage arises (i) if you extract several frames per video (video/MOT/tracking sets or 100K videos), (ii) if you re-split train/val randomly across images that come from the same trip/session (clips from the same drive can look near-identical; not verified for BDD100K, but BDD100K videos are crowd-sourced from drivers), (iii) if you carve the test set out of val and the pool from train without checking near-duplicates. Practice: group by `videoName`/sequence id (and optionally by GPS/trip/timestamp cluster if metadata exists) and use `sklearn.model_selection.GroupShuffleSplit` / `GroupKFold`; add a near-duplicate check (perceptual hash or embedding cosine > tau) between P and T and drop leaking pairs; keep all frames of a video on the same side. For frame sets from MOT-style videos, additionally subsample the pool to >= 1-2 s gap or cap the number of selected frames per video (a hybrid-with-diversity ablation).
- Statistical: see Q3.

**Compact experiment table (rows = methods, columns = metrics).** Fill with mean +/- sd over seeds and [95% CI].

| Method | Prec@K / Lift@K (K=100,500,1000,5000; K=1,5,10%) | norm. lift | AUROC / AUPRC | NDCG@K | Spearman / Kendall | Cost (fwd passes / model count) | mAP, AP50 @ final budget | AUBC (img) / AUBC (box) | Labels-to-90% (img/box) | Rare-class AP / night+rain AP | JS(class hist) | cover radius | near-dup rate / unique videos |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Random (multi-draw) | p (ref) | 0 | 0.5 / p | ref | ~0 | 0 | ... | ... | ref | ... | ... | ... | ... |
| Oracle (select by true e_i) | upper bound | 1 | - | 1 | - | - | upper ref | | | | | | |
| Trivial heuristics (#boxes, brightness) | | | | | | | | | | | | | |
| Least-conf / Margin / Entropy | | | | | | 1x | | | | | | | |
| MC-dropout (T=5-10) | | | | | | 5-10x | | | | | | | |
| Ensemble / TTA (n=3) | | | | | | 3x | | | | | | | |
| CALD | | | | | | ~augment x | | | | | | | |
| Core-set (k-center) | n/a (not a hardness score; still report diversity) | | | | | | | | | | | | |
| Loss prediction | | | | | | 1x + head | | | | | | | |
| Proposed: 2-model disagreement | | | | | | 2x | | | | | | | |
| Proposed: hybrid disagreement + diversity | | | | | | 2x + clustering | | | | | | | |

**Minimal plan and approximate compute (assumptions, not sourced).** Assume a small detector (e.g., YOLO-n/s or Faster R-CNN R18; Riedlinger shows down-scaled backbones make BDD100K AL 32x cheaper) and one consumer/V100-class GPU.
- Stage 0 (0.5 day): data audit, define hard labels (H1-H4), compute p, build video-grouped splits and the near-duplicate check; baseline per-image error stats.
- Stage A, ranking validation (~1 day): per seed train detector on L0 (2-5% of pool, ~2-3.5K images); score the pool with every selector (single pass for entropy/margin; 2-3 models for ensemble/disagreement; 5-10 passes MC-dropout). Estimated ~5 seeds x (30-60 min training + 10-30 min scoring) ~ 5-10 GPU-hours. Output Tier 1/2 table.
- Stage B, AL pilot (~2-3 days): 6-8 methods x 3-5 seeds x 4-5 rounds = 72-200 short fine-tunes; at ~15-30 min each (small detector, capped epochs) about 20-100 GPU-hours. Start with 3 seeds x top-4 methods (Random, entropy, 2-model disagreement, hybrid), expand to 5 seeds if the pilot shows a signal.
- Stage C (0.5 day): statistics, plots (lift-vs-K, gain curve, learning curves in images and boxes, AUBC bars, class histograms), error analysis with TIDE.
- Decision rule fixed before running: primary = lift@K (K = AL batch size) with cluster-bootstrap CI > 1 and AUBC paired difference vs Random > 0 in at least 4 of 5 seeds, reported even if not met.

### Gaps
- Zhan et al. and ALBench full texts unread (binary PDFs); their detailed protocols/findings not included beyond abstract-level claims.
- No fetched source for the Kao/Yoo-Kweon/Sener-Savarese baselines; names only.
- No cited source quantifying that top-K uncertainty selects redundant video frames in detection AL; I treat this as a hypothesis to measure with the redundancy metrics above.
- Annotation-time cost parameters (seconds per image / per box) not sourced; use measured values or sensitivity analysis.
- Compute estimates are my own assumptions.

---

## Q5. Pitfalls and good practice from reproducibility papers; how to report honestly

### Takeaway
The reproducibility literature consistently finds that AL gains over random are small, brittle to training recipe, seeds and metric (images vs boxes), and often vanish with a well-tuned random baseline; report negative results, variance, and full configs, and use a strong random baseline.

### Cited Findings
- Munjal et al.: AL gains over random appear only under a brittle combination of conditions; with proper regularization/tuning all methods including random improve and differences become negligible; they release TorchAL and recommend common platforms, config sharing, multi-architecture/multi-budget repetition and transferability tests — [arXiv 2002.09564](https://arxiv.org/abs/2002.09564), [CVPR 2022 page](https://openaccess.thecvf.com/content/CVPR2022/html/Munjal_Towards_Robust_and_Reproducible_Active_Learning_Using_Neural_Networks_CVPR_2022_paper.html), [ar5iv](https://ar5iv.labs.arxiv.org/html/2002.09564)
- Ji et al.: randomness (initial sets etc.) is the root of contradictory AL conclusions; provides a framework and recommendations — [WACV 2023 paper](https://openaccess.thecvf.com/content/WACV2023/papers/Ji_Randomness_Is_the_Root_of_All_Evil_More_Reliable_Evaluation_WACV_2023_paper.pdf), [project](https://intellisec.de/research/eval-al)
- Riedlinger et al.: Random beats informed baselines in six cases under instance-wise evaluation, and Random beats MI on BDD100k for YOLOv3; AL rankings are unstable across detectors/datasets — [arXiv 2212.10836 (HTML v1)](https://arxiv.org/html/2212.10836v1)
- LabelBench: transparent tuning, fixed hyperparameters across rounds, report config files; ImageNet only 2 trials due to compute; results only in-distribution; rare-class variance — [LabelBench v4](https://arxiv.org/html/2306.09910v4)
- A detection-AL survey/benchmark summary states that reported random-sampling performance differs significantly across works and a method of Kao et al. was found worse than random in ALBench, contradicting its original paper — [ALBench via search summary](https://arxiv.org/pdf/2207.13339), [Deep Active Learning for Computer Vision: Past and Future](https://arxiv.org/pdf/2211.14819) (search snippets only)

### Inferences
Honest-reporting checklist (own synthesis):
1. Pre-register primary metric, K, hard definition, seeds; report all runs, including seeds where the method loses; show per-seed lines (spaghetti plot) next to mean+/-sd.
2. Always include a strong-augmentation random baseline and multi-draw random for Tier-1 metrics; match the training recipe to the strongest baseline's best published recipe.
3. Report images and boxes; report slices and rare classes, including where the method hurts head classes.
4. Report negative / null results ("lift at K=5000 not distinguishable from 1; CI [0.9, 1.2]"), and the confound analysis (signal explained by #boxes or density?).
5. State limitations: single dataset (BDD100K), single detector family, small seed count, hard-label definition depends on current model; do not claim generalization (Riedlinger: curves "do not trivially generalize").
6. Release: split index files (video-grouped), config files, scoring code, per-image scores/labels CSV, seeds, library versions (pycocotools, scikit-learn, scipy, tidecv).
7. Avoid test-set peeking: model selection/early stopping on V only; do not tune the aggregation/calibration on T; if tuning selection hyperparameters (e.g., K, calibration) on the ranking set R, evaluate final claims on a separate video-disjoint set.
8. Compute/cost transparency: forward passes per image for each selector (MC-dropout 5-10x, ensembles Nx) because a gain that costs 10x scoring is not equal to one that costs 1x.

### Gaps
- Pitfalls about specific detection-AL practices (e.g., NMS/score-threshold dependence of per-image scores, class-imbalance in selection) are not supported by fetched sources; treat as plausible but unverified.
- 2025-2026 benchmark papers on detection AL beyond those found (a "Deep Active Learning: A Reality Check" 2024 entry and search hits with unfamiliar 2026-style arXiv IDs were seen in search results but not opened or verified) were not reviewed.
