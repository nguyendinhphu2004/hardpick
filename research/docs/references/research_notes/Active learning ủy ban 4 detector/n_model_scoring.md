# N-model (N=3-5) image-level disagreement / uncertainty scoring for query-by-committee object detection

Date of research: 2026-12-03. Tags used throughout:
- [SRC] = fact read in a fetched source this session (URL given).
- [MEM] = standard definition recalled from memory, NOT re-verified this session (verify before citing in a paper).
- [OWN] = my own derivation / design recommendation, not from a source.

Tool-call budget note: several primary PDFs (BayesOD, PDQ, Miller et al., Beluch PDF, CALD CVF PDF) could not be read in full (size limit / HTTP 403 / abstract-only). Those gaps are flagged per section.

---

## (a) Box-level correspondence across N models (clustering into consensus groups) and boxes seen by only k of N models

### Takeaway
Use a greedy score-ordered IoU clustering with a "one box per model per cluster" constraint (this is the ProbEn Algorithm-1 pattern and the NMS-style grouping used by Lyu et al. and Miller et al.), and keep per-member scores/boxes inside each cluster rather than collapsing them (do NOT use the WBF output directly, because disagreement needs the per-member values). Missing members should be represented explicitly (score 0 / background) so that "seen by k of N" becomes a signal, not a nuisance.

### Cited Findings
- ensemble-boxes / Weighted-Boxes-Fusion (ZFTurbo) is listed under an MIT license on the GitHub landing page (license text itself not displayed in the fetch; PyPI metadata not checked). Boxes must be normalized to [0,1] in x1,y1,x2,y2; params: weights, iou_thr, skip_box_thr, conf_type. Parameter naming is inconsistent across functions (thresh vs skip_box_thr) — [SRC](https://github.com/ZFTurbo/Weighted-Boxes-Fusion)
- WBF code (ensemble_boxes_wbf.py): scores are multiplied by the model weight in prefilter_boxes; fused coords = sum(score_i * coords_i) / sum(score_i); fused score before rescaling = conf / len(boxes) (mean over boxes in cluster) — [SRC](https://raw.githubusercontent.com/ZFTurbo/Weighted-Boxes-Fusion/master/ensemble_boxes/ensemble_boxes_wbf.py)
- WBF rescaling for boxes found by fewer models (final loop): conf_type='avg' (default, allows_overflow=False): score * min(len(weights), len(clustered_boxes)) / weights.sum(); allows_overflow=True removes the cap so score can exceed 1.0; 'max': score / weights.max(); 'box_and_model_avg': score * len(cluster) / w_sum_in_cluster, then multiplied by (sum of weights of unique models present / weights.sum()); 'absent_model_aware_avg': score * len(cluster) / (w_sum_in_cluster + sum of weights of models ABSENT from cluster) — [SRC](https://raw.githubusercontent.com/ZFTurbo/Weighted-Boxes-Fusion/master/ensemble_boxes/ensemble_boxes_wbf.py)
- WBF paper: Solovyev, Wang, Gabruseva, "Weighted boxes fusion: Ensembling boxes from different object detection models", Image and Vision Computing vol. 115, art. 104117, 2021 (arXiv 1910.13302, v1 Oct 2019). Abstract: uses confidence scores of all proposed boxes to construct averaged boxes (full text not parsed) — [SRC](https://arxiv.org/abs/1910.13302)
- ProbEn (Chen, Shi, Ye, Mertz, Ramanan, Kong; "Multimodal Object Detection via Probabilistic Ensembling", ECCV 2022 oral; arXiv 2104.02904). Algorithm 1 (grouping): (1) take highest-posterior detection d in pool D; (2) collect T = all detections in D with IoU > 0.5 with d; (3) for ProbEn take the highest-scoring detection from EACH modality in T (set S); (4) fuse S into d' by score rule and box rule; (5) output d', remove T from D, repeat. NMS is the same loop with d' = d — [SRC](https://arxiv.org/html/2104.02904v3)
- ProbEn score fusion (conditional independence): p(y | x_1..x_M) ∝ prod_i p(y|x_i) / p(y)^(M-1); in logit form: exp(sum_i s_i[k]) / p(y=k)^(M-1); with uniform prior this is sum of logits then softmax. The paper notes that omitting the prior division over-counts the prior as M grows — [SRC](https://arxiv.org/html/2104.02904v3)
- ProbEn box fusion (Gaussian, inverse-variance): mu = sum_i(mu_i / sigma_i^2) / sum_i(1/sigma_i^2); fused precision = sum_i 1/sigma_i^2. Variants: avg (sigma^2=1), s-avg (sigma^2 ≈ 1/p(y=k|x_i)), v-avg (detector-predicted variance, trained with Gaussian NLL; best). Missing modalities: paper says handled by "probabilistic marginalization"; no explicit equation read; in Algorithm 1 only modalities that fire appear in S (absent ones contribute no factor) — [SRC](https://arxiv.org/html/2104.02904v3). (Last ~7k characters of the page were not read.)
- ProbEn ablation (KAIST, LAMR lower=better): MaxFusion/NMS 10.78; AvgScore 19.53; AvgLogits 16.28; LogReg 9.08; ProbEn 8.62; ProbEn v-avg 8.50 — [SRC](https://arxiv.org/html/2104.02904v3). (These measure fused-detection quality, not AL.)
- Lyu et al. (arXiv 2106.15007 "An Uncertainty Estimation Framework for Probabilistic Object Detection", extended version of the ECCV-W 2020 "Probabilistic Object Detection via Deep Ensembles"): NMS-style grouping with pairwise IoU >= lambda inside a group; best lambda = 0.3 of tested 0.1-0.5 (PDQ 22.569); the merged box is the most-confident member's box (averaging boxes scored much worse: PDQ 12.642 vs 22.569); label/score also those of the most-confident member; covariance NOT from ensemble variance but diagonal set to 30% of box size; ensemble = 2 members (HTC and Grid R-CNN, ResNeXt101); paper does not say how single-member detections are handled — [SRC](https://ar5iv.arxiv.org/html/2106.15007)
- Miller, Dayoub, Milford, Sünderhauf, "Evaluating Merging Strategies for Sampling-based Uncertainty Techniques in Object Detection", ICRA 2019 (arXiv 1809.06006): compares 3 spatial + 2 semantic affinity measures x 4 clustering methods for MC-dropout SSD; finds a poor merging strategy degrades detection and makes uncertainty unreliable. (Abstract only; strategy details and the handling of detections seen in fewer than all passes NOT read.) — [SRC](https://arxiv.org/abs/1809.06006)
- BayesOD (Harakeh, Smart, Waslander, arXiv 1903.03838, v2 Sep 2019; ICRA 2020 per my memory [MEM], page lists no venue): replaces NMS by a Bayesian inference formulation to avoid losing information in NMS; reports minimum Gaussian uncertainty error reductions 9.77-13.13% and categorical 1.63-5.23%. Fusion equations/cluster-size handling not read — [SRC](https://arxiv.org/abs/1903.03838)
- ComPAS (CVPR 2023, "Box-Level Active Detection", Lyu et al., code github.com/lyumengyao/blad) matches committee members to a "chairman" (EMA of the detector) box-by-box using the detector's own max-IoU assigner, i.e. reference-based matching, not consensus clustering — [SRC](https://ar5iv.labs.arxiv.org/html/2303.13089)
- CALD matches each original-image (reference) box to the augmented-image box with the highest IoU and takes that box's score — [SRC](https://ar5iv.labs.arxiv.org/html/2103.10374)

### Inferences
- [OWN] Reference-model matching (Hungarian/max-IoU to one model, as CALD/ComPAS do) is asymmetric and misses objects the reference misses; with N heterogeneous peers there is no natural reference. A symmetric greedy clustering over the pooled boxes avoids this. Hungarian is only natural for N=2.
- [OWN] WBF's `len(boxes)` counts BOXES not unique models. A model emitting duplicates (un-NMSed DETR variants, one-to-many heads) inflates a cluster's apparent support; `box_and_model_avg` and `absent_model_aware_avg` exist for this reason (they count unique models / absent weights). Pitfall inferred from the code, not from a paper.
- [OWN] Because WBF returns only fused boxes/scores/labels (as I recall, [MEM]; cluster membership is not returned), it cannot give per-member scores; re-implementing the ~30-line clustering is easier than hacking the lib. Use ensemble-boxes only as a reference / sanity check (MIT).
- [OWN] DBSCAN / agglomerative on 1-IoU distance is a possible alternative but needs an explicit "<=1 box per model" post-constraint; greedy score-ordered seeding gives that for free. No source found that compares them for AL.
- [OWN] Seed-only IoU (compare to the seed box, ProbEn style) vs running fused-box IoU (WBF style): seed-only is vectorizable with one precomputed IoU matrix; WBF's running update is sequential. Use seed-only.

### Gaps
- BayesOD fusion equations (Bayesian cluster fusion, covariance, how cluster size enters), Miller et al. detailed merging results, ProbEn missing-modality marginalization equation: not read (abstract-only pages / size limit).
- No source found that evaluates clustering IoU thresholds specifically for AL scoring (only Lyu: 0.3 best for PDQ, ProbEn: 0.5 fixed).
- Licenses of ProbEn code (github.com/Jamie725/RGBT-detection), BayesOD code, PDQ code (github.com/jskinn/rvc_evaluation_tools) not checked. Only ensemble-boxes = MIT is verified (landing page).

---

## (b) Classification disagreement for N models (vote entropy, KL-to-mean, generalized JSD / BALD, pairwise JSD, margin), sigmoid heads, DETR logits, total vs aleatoric vs epistemic

### Takeaway
For an ensemble, total predictive entropy H[mean p] splits exactly into expected (aleatoric-like) entropy mean H[p_m] plus mutual information (= generalized JSD = BALD form) H[mean p] - mean H[p_m]; only the MI term measures disagreement between members. Use generalized JSD over (K+1)-way vectors (classes + background) per cluster, where a member that does not fire contributes a pure-background vector.

### Cited Findings
- Decomposition (Smith & Gal, UAI 2018, PMLR R16:559-568, "Understanding Measures of Uncertainty for Adversarial Example Detection"): predictive entropy H[p(y|x,D)] = -sum_y p log p (total uncertainty, cannot separate epistemic from aleatoric, high for inherently ambiguous inputs); expected entropy E_w[H[p(y|x,w)]]; mutual information I = H[p(y|x,D)] - E_w[H[p(y|x,w)]] = epistemic; MC estimate I ≈ H[(1/T) sum_i p_i] - (1/T) sum_i H[p_i]. The paper does not explicitly label expected entropy "aleatoric" (that reading is the standard inference) — [SRC](https://ar5iv.labs.arxiv.org/html/1803.08533)
- Beluch, Genewein, Nürnberger, Köhler, "The Power of Ensembles for Active Learning in Image Classification", CVPR 2018 pp. 9368-9377: ensembles outperform MC-dropout and geometric approaches in AL and give better-calibrated uncertainties; N=5 networks, softmax outputs averaged (per a secondary write-up; the vitalab page also gives variation ratio = 2/5 when 2 of 5 disagree with the mode). Formal definitions of acquisition functions NOT read from the PDF (HTTP 403) — [SRC](https://openaccess.thecvf.com/content_cvpr_2018/html/Beluch_The_Power_of_CVPR_2018_paper.html); secondary: [SRC](https://vitalab.github.io/article/2019/05/23/ensembles-active-learning.html)
- Choi et al. ICCV 2021 state their ensemble baseline follows Beluch (3 independent models) with image score = average classification entropy — [SRC](https://ar5iv.labs.arxiv.org/html/2103.16130)
- ProbEn: temperature scaling of logits per model (s_i[k] <- s_i[k]/T), and for an off-the-shelf detector a logit shift b was also needed; for in-house detectors T=1 was near-optimal — [SRC](https://arxiv.org/html/2104.02904v3)
- Choi et al. classification-head variant (efficient, Eq. 8): class probs c_k = Softmax(mu_k), aleatoric u_al = sum_k pi_k (diag(c_k) - c_k c_k^T); epistemic u_ep = sum_k pi_k ||mu_k - sum_i pi_i mu_i||^2 (mixture-variance form of the same law-of-total-variance decomposition) — [SRC](https://ar5iv.labs.arxiv.org/html/2103.16130)
- ComPAS classification disagreement for a chairman box i and member box j: d_c^ij = -E_{q^i}[log q^j] (cross-entropy of member posterior against chairman's one-hot), averaged over matched member boxes and members — not KL/JS — [SRC](https://ar5iv.labs.arxiv.org/html/2303.13089)
- CALD classification consistency: 1 - JS divergence between the two class distributions, weighted by the mean of the two max confidences (so a JS gap between low-confidence boxes counts little) — [SRC](https://ar5iv.labs.arxiv.org/html/2103.10374)
- MI-AOD instance discrepancy is an L1 difference between two instance classifiers: l_dis(x) = sum_i |y_i^f1 - y_i^f2|, weighted by MIL image classification score — [SRC](https://ar5iv.labs.arxiv.org/html/2104.02324)

### Inferences (formulas; [MEM] = standard, verify; [OWN] = my adaptation)
Notation: member m has probability vector q_m over K+1 outcomes (K classes + background) for a cluster; weights w_m (sum 1); qbar = sum_m w_m q_m; H(q) = -sum_c q_c log q_c.
- [MEM] Vote entropy (Dagan & Engelson 1995; Settles 2009 survey, "Active Learning Literature Survey", UW-Madison CS TR 1648): VE = -sum_c (V(c)/C) log(V(c)/C), V(c) = number of committee members voting class c, C = committee size. Hard votes; max log(min(C, #classes)). Settles: https://burrsettles.com/pub/settles.activelearning.pdf (not fetched).
- [MEM] KL-to-mean / consensus (McCallum & Nigam 1998): (1/C) sum_m KL(q_m || qbar). Equal to the generalized JSD with equal weights. Consensus entropy = H(qbar) (total).
- [MEM] Generalized JSD = BALD form = ensemble mutual information: JSD_w(q_1..q_N) = H(sum w_m q_m) - sum w_m H(q_m) = sum_m w_m KL(q_m || qbar). Bounded: 0 <= JSD_w <= H(w) = log N for equal weights (reached only when members put all mass on distinct outcomes). Houlsby et al. 2011 (BALD) / Gal et al. 2017.
- [MEM] Average pairwise JSD: (2/(N(N-1))) sum_{m<m'} JSD(q_m, q_m'); for N=2 it equals the generalized JSD; for N>2 it is a different (less principled but interpretable) quantity with max log 2.
- [MEM] Margin of mean probability: 1 - (qbar_(1) - qbar_(2)); a "total uncertainty" signal (not a disagreement measure), ablation only.
- [OWN] Decomposition per cluster: total = H(qbar); aleatoric = sum_m w_m H(q_m); epistemic (disagreement) = total - aleatoric = JSD_w. Example (binary present/absent, N=4, equal weights, calibrated): all four say p=0.5 -> JSD=0 (aleatoric only, ignored by the disagreement score); all four say p=0.9 -> 0; one member says 0.9 and three absent -> qbar=(0.225,0.775), H=0.534, mean H=0.081, JSD=0.453 nats (0.327 after /ln4); one member says 0.1, three absent -> JSD=0.036 (weak phantom boxes are automatically down-weighted). Worth the "total vs epistemic" report: for a QBC you want epistemic, but total (H(qbar)) is the only quantity that exists for N=1.
- [OWN] Building q_m from detector outputs: (i) softmax-head or softmax-DETR (K+1 logits incl. no-object): use softmax directly (already includes background). (ii) sigmoid / focal-loss heads (YOLOX/RetinaNet/FCOS/Deformable-DETR/DINO): class scores are independent Bernoullis, not a simplex. Practical mapping: take the member's top box in the cluster with label c and calibrated score s; set q[c]=s, q[bg]=1-s (top-1 only), OR for multi-class ambiguity: q[c'] = s_c' / max(1, sum s_c'), q[bg]=1-sum. Alternatively keep each class as an independent Bernoulli and sum per-class binary JSDs (cleaner for sigmoid heads, K-times the compute). For DETR query logits: each query is a box + class vector; treat queries as detections with score = max sigmoid (or 1 - P(no-object) for softmax variants), then cluster as for any detector.
- [OWN] Because q_m includes background and an absent member is a one-hot background vector, JSD_w jointly captures label disagreement AND missing-detection disagreement in one number.

### Gaps
- Exact Beluch acquisition definitions (entropy / mutual information / variation ratio formulas) not read from the PDF; recalled formulas above are standard but unverified in this session. Settles survey and Houlsby/Gal BALD not fetched.
- No source found that specifies how to apply generalized JSD to sigmoid (focal-loss) heads — the mapping above is my own design.

---

## (c) Localization disagreement (variance/covariance of coordinates, mean pairwise 1-IoU, spread of fused box)

### Takeaway
Two sourced choices exist: normalized per-coordinate standard deviation across members (ComPAS: d_r = mean of the 4 coordinate stds / mean(h,w)) and IoU-based consistency (CALD). Mean pairwise (1-IoU) over present members is the simplest, scale-free, bounded alternative.

### Cited Findings
- ComPAS localization uncertainty: member boxes mapped back with inverse augmentation, d_r^i = (1/4) sum_k sigma_k, where sigma_k is the std of each of the four coordinates, normalized by the mean of box height and width; final box score d^i = d_c^i x d_r^i (product of classification and localization terms, Eq. 5) — [SRC](https://ar5iv.labs.arxiv.org/html/2303.13089)
- CALD box term: C^b_k = IoU between reference box and its matched augmented box; per-prediction consistency m_k = C^b_k + C^s_k in [0,2] — [SRC](https://ar5iv.labs.arxiv.org/html/2103.10374)
- Choi et al.: per-object localization uncertainty is the MAX over the 4 coordinate uncertainties (x,y,w,h) and max beat mean/sum — [SRC](https://ar5iv.labs.arxiv.org/html/2103.16130)
- Lyu et al.: spatial uncertainty as a 2D Gaussian covariance per box corner; ensemble-variance covariance was not used (diagonal = 30% of box size, tuned); box = most-confident member box (beat averaging) — [SRC](https://ar5iv.labs.arxiv.org/html/2106.15007)
- ProbEn: inverse-variance fusion mu = sum(mu_i/sigma_i^2)/sum(1/sigma_i^2), precision adds — gives a fused covariance for free if detectors predict variance (v-avg) — [SRC](https://arxiv.org/html/2104.02904v3)

### Inferences
- [OWN] Recommended: loc_k = 1 - [sum_{m<m'} a_m a_m' p_m p_m' IoU(b_m,b_m')] / [sum_{m<m'} a_m a_m' p_m p_m'] (confidence-weighted mean pairwise (1-IoU) over PRESENT members, a = presence indicator; 0 if fewer than 2 present). Missing members are NOT counted here — they are already in the JSD term; double counting would over-reward clusters seen by 1 of N.
- [OWN] Scale-free alternative: std of (x1,y1,x2,y2) across present members divided by sqrt(w*h) of the fused box (equivalent to ComPAS's normalization up to the choice of mean(h,w)). With n_k=2 std is the half-difference; with n_k=1 undefined -> 0.
- [OWN] IoU is poorly behaved for tiny boxes (1-pixel offset -> large drop) and saturates for non-overlapping boxes (which would not be in the same cluster anyway when iou_thr>0). Clusters are by construction >= iou_thr, so loc_k ∈ [0, 1-iou_thr].  Rescale loc_k/(1-iou_thr) if it is to be on the same scale as the JSD term.
- [OWN] Multiply loc_k by max_m p_m (presence credibility) so that jitter between boxes no one trusts does not rank images.

### Gaps
- No source compares IoU-based vs coordinate-variance-based localization disagreement for ranking in AL.

---

## (d) "Missing detection" signal (coverage ratio, confidence-weighted)

### Takeaway
No fetched AL paper defines a coverage ratio explicitly; closest sourced precedents are WBF's absent-model-aware score and ProbEn's treatment of absent modalities. In the JSD formulation absent members are one-hot background, which gives a principled confidence-weighted missing-detection signal; a simple hard-vote coverage ratio is a good ablation.

### Cited Findings
- WBF 'absent_model_aware_avg' penalizes clusters by adding the weights of models ABSENT from the cluster to the denominator; 'box_and_model_avg' multiplies by (weights of unique models present / total weights) — [SRC](https://raw.githubusercontent.com/ZFTurbo/Weighted-Boxes-Fusion/master/ensemble_boxes/ensemble_boxes_wbf.py)
- ProbEn: absent modalities contribute no factor in the grouping algorithm (only firing modalities are in S) — so the fused posterior does not itself reflect absence — [SRC](https://arxiv.org/html/2104.02904v3)
- CALD takes the min over predictions of |m_k - beta| (beta=1.3) so that the image is judged by its LEAST consistent local region rather than an average — [SRC](https://ar5iv.labs.arxiv.org/html/2103.10374)
- PDQ (Hall et al., WACV 2020, arXiv 1811.10800) explicitly penalizes false positives and false negatives and rewards foreground/background separation; it is an evaluation measure with no thresholds. Formulas not read — [SRC](https://arxiv.org/abs/1811.10800)

### Inferences
- [OWN] Coverage with hard votes: vote v_m = 1[p_m >= tau_m] (tau_m = member's calibrated threshold, e.g. F1-optimal on validation), cov_k = sum_m w_m v_m. Missing score miss_k = pmax_k * (1 - cov_k) for cov_k > 0 (confidence of the most confident finder times fraction of absent members). Symmetric "split" variant: 4 cov_k (1 - cov_k) peaks at 50/50 and treats 1-of-4 and 3-of-4 differently from miss_k. miss_k conflates likely-false-positive (1 of N) with likely-miss (N-1 of N); the symmetric/"cov(1-cov)" form acknowledges that. Soft variant (no thresholds): range_k = max_m p_m - min_m p_m (min over all N members with absent=0).
- [OWN] N=2: cov ∈ {0.5, 1}; N=3: {1/3, 2/3, 1}; coarse but fine. For N=1: always 1 -> score 0 (undefined disagreement).
- [OWN] Optional use of PDQ-style pairwise matching to measure "member vs member" detection-set disagreement; not tried, not recommended for the first version (no AL source).

### Gaps
- No found paper reports an ablation of coverage ratio as an AL acquisition function for detection.

---

## (e) Aggregation to image level; why sum favors crowded scenes; normalization/calibration across members

### Takeaway
Use max or capped top-k mean over cluster scores (sourced as better than all-instance aggregation by Choi and MI-AOD), optionally noisy-OR; avoid plain sums. Calibrate each member separately on a validation split (temperature scaling; ProbEn shows a logit shift can also be needed) and set a common low score floor before clustering.

### Cited Findings
- Choi et al. ICCV 2021: z-score normalize each uncertainty type across the unlabeled pool, take the MAX over objects in the image, then take the max over the four image scores (epistemic/aleatoric x cls/box); "tested sums and reports the maximum performed best"; max over coordinates and objects beat averaging — [SRC](https://ar5iv.labs.arxiv.org/html/2103.16130)
- MI-AOD: using all instances (k = N) performs worse than the top-k instances (k ≈ 10k of ~100k anchors, ≈ 10%) when aggregating per-image discrepancy — [SRC](https://ar5iv.labs.arxiv.org/html/2104.02324)
- CALD: image metric M = E_A[ min_k |m_k - beta| ], the minimum over predictions (local focus) and mean over augmentations; beta = 1.3 by grid search — [SRC](https://ar5iv.labs.arxiv.org/html/2103.10374)
- ComPAS: box-level score (product of cls and loc terms); top-ranked BOXES (not images) are selected — [SRC](https://ar5iv.labs.arxiv.org/html/2303.13089)
- ProbEn calibration: per-modality temperature scaling of logits; a ~free shift b needed for off-the-shelf detector (GAFF); monotone transforms do not change ranking within a model but matter when fusing — [SRC](https://arxiv.org/html/2104.02904v3)
- ProbEn: AvgScore (19.53 LAMR) was far worse than MaxFusion (10.78) and ProbEn (8.62), i.e. naive probability averaging of uncalibrated detector scores is a weak baseline — [SRC](https://arxiv.org/html/2104.02904v3)
- Choi et al.: z-score normalization across the pool is used before max aggregation (to put different uncertainty types on a comparable scale) — [SRC](https://ar5iv.labs.arxiv.org/html/2103.16130)

### Inferences
- [OWN] Why sum favors crowded scenes: sum_k u_k grows linearly with the number of clusters even if each is small; a 40-object image with u_k=0.05 beats a 2-object image with one genuinely disputed object (u=0.9). Plus more clusters => more chances for noise from low-score floor boxes. Choi's and MI-AOD's empirical findings (max / top-k > all) support not summing.
- [OWN] Aggregation options (u_k ∈ [0,1] per cluster): (1) max_k u_k; (2) top-k mean with zero padding, S = (1/k) sum of the k largest u_k (k=5; with fewer than k clusters the missing slots count 0, so almost-empty images are not inflated by one lonely cluster); (3) noisy-OR S = 1 - prod_k (1 - u_k) (probability that at least one cluster is "in disagreement", assuming independence; grows with crowding but saturates; cap u_k <= 0.95 to avoid saturation). Recommend (2) as primary, (1) and (3) as ablations.
- [OWN] Normalization across members with different calibration: (i) per-model temperature scaling on a held-out validation split: fit T_m (and optionally shift b_m) minimizing NLL of a per-detection binary target (matched to GT at IoU>=0.5, same class) on score logit; (ii) alternatively Platt/isotonic per model; (iii) rank-normalization (replace the score by its percentile within the model's detections over the pool) is calibration-free but destroys absolute confidence meaning (a 0.99 and 0.6 box could be treated alike) and makes entropy numbers meaningless; use only as fallback; (iv) per-model thresholds at the F1-optimal point tau_m only for HARD votes (vote entropy, coverage), not for the soft JSD. Use ONE low floor t_low (e.g., 0.05 calibrated) for all models so that "absent" means the same thing.
- [OWN] Pool-level z-score normalization of each component before combining (as Choi) is an option if mixing JSD and loc terms with different scales; I prefer fixed normalization (JSD/H(w), loc/(1-iou_thr)) because it is pool-independent and stable across AL cycles.

### Gaps
- No source found comparing noisy-OR vs top-k vs max for committee-based detection AL; those comparisons need to be run.
- No fetched source gives a rank-normalization procedure for detectors.

---

## (f) Existing AL-for-detection papers using committees/ensembles: exact score definitions and cost

### Takeaway
Ensemble-style detection AL papers either average classification entropy over a Beluch-style ensemble (Choi baseline), compare member predictions to a reference via cross-entropy x coordinate std (ComPAS), or use consistency under augmentation (CALD). None uses heterogeneous-detector clustering with generalized JSD, so the recommended recipe is a recombination, not a replication. Cost of an N-model committee is N inference passes (plus training of N models if not pre-existing).

### Cited Findings
- Choi et al., "Active Learning for Deep Object Detection via Probabilistic Modeling", ICCV 2021 (arXiv 2103.16130; code NVlabs/AL-MDN): one SSD with mixture density heads; u_al = sum_k pi_k Sigma_k, u_ep = sum_k pi_k ||mu_k - mu_bar||^2; image score = max over objects of z-scored uncertainties, max over 4 scores (cls/box x al/ep). Costs (VOC07, 3rd cycle, 4k images; Table 4): Ensemble (3 models) 69.26 mAP, 157.05M params, 0.093 s fwd; MC-dropout (25 passes) 69.39, 52.35M, 0.689 s; Ours (GMM) 69.43, 52.35M, 0.031 s; Ours (efficient) 69.66, 41.12M, 0.029 s. COCO (7th cycle): ensemble 30.02 mAP, 349.53M params, 0.456 s; Ours (GMM) 30.51 mAP, 116.51M, 0.152 s. Table 13 gives different ensemble size numbers (78.87M, 0.069 s) so costs not consistent across tables — [SRC](https://ar5iv.labs.arxiv.org/html/2103.16130)
- ComPAS (Lyu et al., CVPR 2023): M=10 input-end committee members + chairman; d_c = (1/M) sum_m (1/k_mi) sum_j [-E_{q^i} log q^j]; d_r = mean coordinate std / mean(h,w); d = d_c * d_r. Cost per image (VOC-sup, Table 3): MeanEntropy-Ensemble (3 independently trained detectors, 123.51M params) 0.0310 s; MeanEntropy-MCDropout (25 passes, 41.17M) 0.2400 s; ComPAS 0.0277 s (M=1), 0.1667 s (M=10), 0.2582 s (M=15); Members2Members (all pairs) 0.6739 s. The paper reports 100% of full-supervision performance on VOC0712 with 19% of box annotations and up to +4.3 mAP on COCO vs second best, over 10 competitors — [SRC](https://ar5iv.labs.arxiv.org/html/2303.13089), [SRC](https://arxiv.org/pdf/2303.13089)(search snippet)
- CALD (Yu, Zhu, Yang, Chen; CVPRW L3D-IVU 2022; arXiv 2103.10374; code github.com/we1pingyu/CALD): augmentations FCDR = flip, cutout, downsize, rotation (Gaussian/salt-pepper dropped); reference-box matching by max IoU; m_k = IoU + (1 - JS) weighted by mean of max confidences; M = E_A[min_k |m_k - 1.3|]; stage 2: select images iteratively by JS divergence between softmax-of-per-class-max-confidence distribution of the image and the labeled-pool class distribution (pool = 1.2 x budget). Faster R-CNN gains over random: +2.9/+2.8/+0.8 mAP avg on VOC07/VOC12/COCO — [SRC](https://ar5iv.labs.arxiv.org/html/2103.10374), [SRC](https://openaccess.thecvf.com/content/CVPR2022W/L3D-IVU/html/Yu_Consistency-Based_Active_Learning_for_Object_Detection_CVPRW_2022_paper.html)
- MI-AOD (Yuan et al., arXiv 2104.02324; CVPR 2021 per my memory [MEM]): two adversarial instance classifiers; instance uncertainty = L1 discrepancy sum |y^f1 - y^f2|, instance weighted by MIL image classification score; top-k instances (k ≈ 10% of anchors) better than all — [SRC](https://ar5iv.labs.arxiv.org/html/2104.02324)
- Beluch et al., CVPR 2018: ensembles (N=5) > MC dropout for AL (classification) — [SRC](https://openaccess.thecvf.com/content_cvpr_2018/html/Beluch_The_Power_of_CVPR_2018_paper.html)
- Lyu, Gutierrez, Rajguru, Beksi, "Probabilistic Object Detection via Deep Ensembles", ECCV Workshops 2020 pp. 67-75 (DOI 10.1007/978-3-030-65414-6_7), 4th in ACRV Robotic Vision Challenge on Probabilistic Object Detection; an uncertainty-estimation (not AL) paper. Extended version arXiv 2106.15007 combines ensembles + MC dropout (3 dropout passes; 2 ensemble members) and reports no inference timings — [SRC](https://mlanthology.org/eccvw/2020/lyu2020eccvw-probabilistic), [SRC](https://ar5iv.arxiv.org/html/2106.15007)
- Miller et al. ICRA 2019, Hall et al. PDQ WACV 2020, BayesOD (arXiv 2019): uncertainty estimation/evaluation papers, not AL — see sections (a),(d).
- Feng et al., "Deep Active Learning for Efficient Training of a LiDAR 3D Object Detector" (arXiv 1901.10609; IV 2019 per my memory [MEM]): explores MC-dropout and deep-ensemble uncertainty for 3D detection AL on KITTI (per later surveys); exact score definition NOT retrieved — [SRC](https://arxiv.org/abs/1901.10609v2) (via search listing), survey mention [SRC](https://arxiv.org/pdf/2402.03235)

### Inferences
- [OWN] Cost of the recommended N=4 committee for scoring U unlabeled images: 4U forward passes (no extra training if the four detectors already exist), plus clustering O(P^2) per image with P <= ~400 boxes after floor (milliseconds on GPU/numpy). Compare Choi: 3-model ensemble 0.093 s vs MC-dropout 25 passes 0.689 s on SSD, so a committee of 4 pre-trained heterogeneous models is of the same order as an ensemble, i.e. the cost is dominated by the slowest member's inference.
- [OWN] Note the AL-literature "ensemble" has all members trained on the SAME labeled set from different initializations; the user's 4 heterogeneous detectors may differ in architecture/pretraining (greater diversity, but also greater calibration mismatch and one member may be weaker).

### Gaps
- Feng et al. score definition; Brust et al. 2019 / Haussmann et al. 2020 / Kao et al. 2018 (Localization-aware AL) not fetched.
- PDQ formulas (spatial/label quality, geometric mean) not read (abstract only).
- CALD cost not stated in what was read.

---

## (g) Weighting members by validation reliability vs equal weights

### Takeaway
No fetched source ablates reliability weights for committee disagreement in AL. Sourced precedents: WBF per-model weights (user-supplied, multiply scores), ProbEn s-avg/v-avg (confidence/variance-based weighting in box fusion). Equal weights are the defensible default; reliability weights are an ablation and must be coupled to the normalizer H(w) so scores stay in [0,1].

### Cited Findings
- WBF scales each model's scores by `weights[t]` and divides by weights.sum() in the rescaling; also exposes weights in `weights=[2,1]` examples — [SRC](https://github.com/ZFTurbo/Weighted-Boxes-Fusion), [SRC](https://raw.githubusercontent.com/ZFTurbo/Weighted-Boxes-Fusion/master/ensemble_boxes/ensemble_boxes_wbf.py)
- ProbEn: confidence-based weighting (s-avg) and learned variance weighting (v-avg) of boxes; v-avg best (LAMR 8.50 vs 8.62 for plain) — a modest gain from weighting — [SRC](https://arxiv.org/html/2104.02904v3)
- ProbEn: a learned LogRegFusion (9.08) was slightly worse than non-learned ProbEn (8.62) — fitting fusion weights did not beat a principled probabilistic rule — [SRC](https://arxiv.org/html/2104.02904v3)

### Inferences
- [OWN] Equal weights w_m = 1/N (default). Reliability weights option: w_m ∝ softmax(-NLL_m / tau) or ∝ validation mAP (or F1) per member; normalize JSD by H(w) (generalized JSD upper bound) not log N. Note the generalized JSD formula already supports arbitrary weights.
- [OWN] Danger: weighting by accuracy collapses the committee toward the strongest member, shrinking disagreement and the very diversity QBC relies on. Prefer to fix equal weights and handle a weak member through diagnostics (section h).
- [OWN] Diagnostic: leave-one-member-out Spearman correlation of the image score; a member whose removal changes the ranking most is dominating.

### Gaps
- No found AL study comparing equal vs reliability-weighted committees for detection.

---

## (h) Pitfalls: dominated by a weak member, NMS before comparing, thresholds, zero-detection images, DETR

### Takeaway
Most documented problems concern merging quality and threshold choices. DETR-specific and zero-detection issues are my own reasoning, not sourced.

### Cited Findings
- Poor merging strategy degrades detection quality and makes uncertainty estimates unreliable (Miller et al. ICRA 2019) — [SRC](https://arxiv.org/abs/1809.06006)
- Merging by averaging boxes was much worse than most-confident-box merging for PDQ (12.642 vs 22.569); IoU clustering threshold matters (0.1-0.5 tested, best 0.3) — [SRC](https://ar5iv.arxiv.org/html/2106.15007)
- BayesOD's motivation: NMS discards information needed for uncertainty (cluster of raw detections); detector uncertainties lost after NMS — [SRC](https://arxiv.org/abs/1903.03838)
- ProbEn: summing logits without dividing by the class prior over-counts the prior as M grows; AvgScore of uncalibrated detector scores (19.53) far worse than MaxFusion (10.78) — [SRC](https://arxiv.org/html/2104.02904v3)
- WBF: boxes must be normalized to [0,1]; non-square images distort rotated-box angles; inconsistent parameter names (thresh vs skip_box_thr); with allows_overflow=True fused scores can exceed 1 — [SRC](https://github.com/ZFTurbo/Weighted-Boxes-Fusion), [SRC](https://raw.githubusercontent.com/ZFTurbo/Weighted-Boxes-Fusion/master/ensemble_boxes/ensemble_boxes_wbf.py)
- ComPAS at M=15 members is slower than 25-pass MC-dropout (0.2582 s vs 0.2400 s), i.e. committee size drives cost — [SRC](https://ar5iv.labs.arxiv.org/html/2303.13089)
- Choi's own table shows inconsistent ensemble cost numbers across tables (benchmarks differ in input size) — [SRC](https://ar5iv.labs.arxiv.org/html/2103.16130)

### Inferences
- [OWN] Weak-member domination: a member with systematically low/high scores on everything adds a near-constant disagreement offset (OK) but one that hallucinates on specific textures/classes will put those images at the top (bad). Mitigations: per-model calibration; low-floor shared across members; diagnostic leave-one-out correlation; optionally the "disagreement only counts if >= 2 members agree on something" rule (i.e. require n_k >= 2 for the loc term, and cap the JSD contribution of clusters with n_k=1 and p<0.3).
- [OWN] NMS before comparing: apply each model's NATIVE post-processing but with a permissive score floor (e.g., conf 0.01-0.05 rather than the framework default such as 0.25 for YOLO CLIs — [MEM], check your library) and the same class-aware NMS IoU for all CNN models. A high default confidence makes "absent" mean "below 0.25" which differs by model and creates false missing-detection signals. If post-NMS duplicates remain within a model, the one-box-per-model-per-cluster constraint absorbs them (extra boxes of that model seed new clusters; to avoid spurious clusters suppress any box that has IoU >= iou_thr with an already-assigned box of the same model and same class).
- [OWN] NMS-free DETR outputs: 100-900 queries with mostly tiny scores; floor at t_low before clustering (otherwise the pool is dominated by junk and clusters all appear as 1-of-N phantoms); per-model score distributions of DETR (sigmoid focal) are not comparable with CNN softmax scores -> calibrate separately. Some DETR variants emit near-duplicate high-score queries (early epochs, one-to-many auxiliary heads); keep the per-model dedup rule above. No sources fetched on this topic.
- [OWN] Thresholds: iou_thr 0.5-0.55 default (ProbEn 0.5; Lyu found 0.3 best for PDQ but that is a probabilistic-detection measure on 2-member ensembles); t_low 0.05 calibrated; vote threshold tau_m F1-optimal per model on validation. Sensitivity sweep recommended: iou_thr in {0.4, 0.5, 0.6}, t_low in {0.02, 0.05, 0.1}; report Spearman between rankings.
- [OWN] Zero-detection images: no clusters -> S=0 for all scores, tied at the bottom. These can be (i) truly empty (fine) or (ii) hard images ALL members miss (not detectable by QBC). Break ties: add a small epsilon term for the highest total entropy among sub-floor boxes (e.g., max_m max_box p_m below t_low), or sample zero-score images uniformly at random as a small exploration fraction (e.g., 5-10% of budget). Also consider images with detections in only one member as the maximum-disagreement case (already handled by JSD).
- [OWN] Label-space mismatches among heterogeneous detectors (different class lists, e.g. COCO-80 vs custom) must be mapped to one taxonomy before clustering; unmapped classes should be dropped from ALL members, otherwise they always look like "missing".
- [OWN] Crowded images: top-k cap, plus per-image clusters limit (e.g. keep the top 100 clusters by pmax) bounds the O(P^2) IoU matrix.

### Gaps
- No source documents DETR-specific problems for committee AL scoring.
- No source on label-space harmonization across heterogeneous detectors.

---

## KEY QUESTION 1: Recommended concrete N=4 scoring recipe (primary + 3 alternatives)

### Takeaway
Primary: cluster-level generalized JSD (epistemic) over (K+1)-way vectors with absent members = background, plus a presence-weighted localization term, aggregated by top-k mean with zero padding. Alternatives: A) vote entropy over fused clusters, B) mean pairwise JSD + (1-IoU), C) coverage/missing score. All derived from the same cluster tensor so the ablation is a one-line swap.

### Cited Findings
- Components are sourced individually: generalized-JSD/MI decomposition (Smith & Gal) [SRC](https://ar5iv.labs.arxiv.org/html/1803.08533); score-ordered IoU>0.5 grouping with one box per model (ProbEn Alg. 1) [SRC](https://arxiv.org/html/2104.02904v3); cls x loc product score and normalized coordinate std (ComPAS) [SRC](https://ar5iv.labs.arxiv.org/html/2303.13089); JS + IoU consistency (CALD) [SRC](https://ar5iv.labs.arxiv.org/html/2103.10374); max / top-k image aggregation (Choi, MI-AOD) [SRC](https://ar5iv.labs.arxiv.org/html/2103.16130), [SRC](https://ar5iv.labs.arxiv.org/html/2104.02324); per-model temperature scaling (ProbEn) [SRC](https://arxiv.org/html/2104.02904v3).
- The assembled recipe itself is NOT from any single paper.

### Inferences (the recipe) — [OWN] assembly; every formula marked above
Step 0 (offline, once): per-model calibration on a validation split: for each detection with raw score s (top-class probability), label y=1 if it matches a GT of same class at IoU>=0.5 (greedy by score), else 0. Fit temperature T_m (and shift b_m) on logit(s): p = sigmoid((logit(s)+b_m)/T_m) by NLL. Store tau_m = F1-optimal calibrated threshold (for hard-vote alternatives only). Fix t_low = 0.05, iou_thr = 0.55, k = 5, lambda = 0.5.

Step 1 (per image, per model): run native inference with permissive confidence floor, keep model's native NMS; map labels to the shared taxonomy; normalize boxes to [0,1] xyxy; calibrate scores; drop boxes with p < t_low.

Step 2 (clustering, numpy/torch):
```
def cluster(dets, N, iou_thr=0.55):
    # dets[m] = (boxes[n,4], p[n], lab[n])  already calibrated, floored
    B = cat(boxes); P = cat(p); L = cat(lab); M = cat(model_id)
    order = argsort(-P); B,P,L,M = B[order],P[order],L[order],M[order]
    iou = box_iou(B, B)                      # [T,T], T <= ~400
    free = ones(T, bool); clusters = []
    for i in range(T):
        if not free[i]: continue
        cand = free & (iou[i] >= iou_thr)    # includes i
        seen = zeros(N, bool); chosen = []
        for j in nonzero(cand):              # already in descending score order
            if not seen[M[j]]:
                seen[M[j]] = True; chosen.append(j)
            elif L[j] == L[chosen_of_model(M[j])]:   # duplicate of same model & class
                free[j] = False                      # absorb duplicate
        free[chosen] = False
        clusters.append(chosen)
    # build dense per-cluster tensors, C = #clusters
    Pm  = zeros(C,N);  Lm = full((C,N), -1);  Bm = zeros(C,N,4)
    for c,ch in enumerate(clusters):
        for j in ch: Pm[c,M[j]]=P[j]; Lm[c,M[j]]=L[j]; Bm[c,M[j]]=B[j]
    return Pm, Lm, Bm
```
Step 3 (per-cluster tensors): present a = Pm>0.
Q = zeros(C,N,K+1); Q.scatter(-1, Lm.clamp(min=0), Pm where present); Q[...,K] = 1 - Pm (absent -> Pm=0, so Q[...,K]=1, i.e., one-hot background). For sigmoid heads with a full score vector, use the normalization in section (b).

Step 4 (primary score):
```
w    = ones(N)/N                                  # or reliability weights
qbar = einsum('m,cmk->ck', w, Q)
H    = lambda q: -(q * log(q.clamp_min(1e-12))).sum(-1)
total = H(qbar)                                   # consensus entropy
alea  = einsum('m,cm->c', w, H(Q))                # expected entropy
jsd   = (total - alea).clamp_min(0)               # epistemic / BALD
jsd_n = jsd / H(w)                                # H(w)=log N for equal weights, in [0,1]
# localization: confidence-weighted mean pairwise (1-IoU) among present members
IoU = pairwise_iou(Bm)                            # [C,N,N]
W   = Pm[:,:,None]*Pm[:,None,:] * a[:,:,None]*a[:,None,:] * triu_mask(N)   # m<m'
loc = ((1-IoU)*W).sum((1,2)) / W.sum((1,2)).clamp_min(1e-9)
loc = loc / (1 - iou_thr)                         # rescale to [0,1]
u   = clip(jsd_n + lam * loc * Pm.max(1).values, 0, 1)
S_img = u.topk(min(k, C)).values.sum() / k        # zero padded top-k mean; S=0 if C==0
```
Alternative A (vote entropy over clusters): v = (Pm >= tau_m); category per member = Lm if v else 'none'; counts per category -> VE_c = -sum (n/N) log (n/N) / log N; image = same top-k mean. [MEM Settles/Dagan-Engelson]
Alternative B (mean pairwise JSD + (1-IoU)): for each pair m<m': d_cls = JSD(Q_m, Q_m')/log 2; d_loc = 1 - IoU if both present, 1 if exactly one present, 0 if both absent; u_c = mean over pairs of (0.5 d_cls + 0.5 d_loc); image = same top-k mean.
Alternative C (coverage/missing): cov_c = sum_m w_m [Pm >= tau_m]; miss_c = Pm.max * (1 - cov_c) (cov>0); optionally 4*cov*(1-cov); image = top-k mean or max.
Further ablation rows: aggregation (max / top-k / noisy-OR 1-prod(1-u) / sum); total entropy H(qbar) instead of JSD; margin of qbar; no-loc (lambda=0); equal vs reliability weights; hard vs soft votes.
Complexity: IoU matrix T x T per image and C x N x N pair IoUs; a Python loop over clusters is acceptable (T<=400); batch over images with padding if needed.
Reporting hints: record the three diagnostics per image (total, epistemic, loc) so the report can state which component is driving the selection.

### Gaps
- Unvalidated on any data; lambda, k, iou_thr, t_low are untuned defaults. The sigmoid-head mapping to (K+1) vectors is my design.

---

## KEY QUESTION 2: Graceful degradation N=4 -> 3 -> 2 -> 1 (fair ablation over N)

### Takeaway
Define all scores on a member subset S with equal weights 1/|S| and N-normalized bounds (H(w)=log|S|), and average results over all C(4,|S|) subsets. For N=1 disagreement is undefined (JSD, vote entropy, coverage = 0), so the fair "same family" anchor across N is total (consensus) entropy H(qbar), which reduces to the standard confidence-entropy baseline at N=1; the epistemic part is reported for N>=2.

### Cited Findings
- Decomposition total = expected + mutual information and the MC approximation with T samples (so N=1 gives MI=0 and total = expected entropy) — [SRC](https://ar5iv.labs.arxiv.org/html/1803.08533)
- Classic single-model detection AL baseline (average classification entropy) is what Choi uses for the ensemble score and is the standard N=1 reference — [SRC](https://ar5iv.labs.arxiv.org/html/2103.16130)
- Cost scaling data points: ensemble of 3 = 0.093 s vs single efficient model 0.029 s (SSD, VOC07) — [SRC](https://ar5iv.labs.arxiv.org/html/2103.16130)

### Inferences
- [OWN] Table of what each score does when N shrinks (equal weights, normalized by log N):
  - N=1: clusters = the model's own boxes; Q_1 = (p, 1-p); total = H_b(p) (classic entropy); JSD = 0; loc = 0; vote entropy = 0; coverage = 0. Image score = top-k mean of H(qbar). This is "same formula family" (S_total).
  - N=2: JSD = standard Jensen-Shannon (max ln 2), pairwise = generalized (identical); vote entropy values {0, ln2}; coverage {0.5,1}; Hungarian matching is exactly equivalent to greedy clustering (one-to-one). loc defined for the single pair.
  - N=3: vote entropy ∈ {0, 0.637, 1.099}; coverage {1/3,2/3,1}; mean pairwise JSD differs from generalized JSD.
  - N=4: as in the recipe.
- [OWN] Fair protocol: (1) same t_low, iou_thr, calibration per model across subsets; (2) for each N average the AL result (or Spearman with the N=4 ranking) over all subsets of that size (4, 6, 4, 1 subsets for N=1,2,3,4); (3) report two curves: "total entropy" (N=1..4) and "epistemic JSD + loc" (N=2..4); (4) include a random-selection and a cost-matched control (1 model with TTA, CALD-style) because N models cost N inferences; (5) because normalization by log N makes absolute scale differ with N, only ranks/selection quality should be compared across N, never raw score values.
- [OWN] If the AL loop needs a single formula valid for all N: S = top-k mean of [H(qbar_c) ] for N=1, and top-k mean of [jsd_n + lam*loc] for N>=2, with the switch documented; or use the always-defined mixed score u = H(qbar)/log2 * (1-alpha) + alpha*jsd_n with alpha=0 at N=1 (then ablate alpha).

### Gaps
- No published ablation over committee size for detection AL found in what was read; Beluch N=5 is the only committee size mentioned.

---

## KEY QUESTION 3: Documented implementation pitfalls (WBF conf-averaging with missing models, NMS-free DETR with many low-score queries, etc.)

### Takeaway
Sourced pitfalls: WBF's default rescaling uses min(#models, #boxes) / sum(weights) and counts boxes not models, with alternative conf_types for absent models; boxes need [0,1] normalization; ensembles-merging strategy (affinity+clustering, averaging vs most-confident) materially changes uncertainty quality; probability combination needs a prior correction and calibration. DETR-specific pitfalls are not documented in the fetched sources.

### Cited Findings
- WBF 'avg' default: fused score = (sum score_i*w_i / n_boxes) * min(len(weights), n_boxes) / weights.sum(); n_boxes counts boxes, so duplicates from one model count; `allows_overflow=True` can push scores above 1; `absent_model_aware_avg` and `box_and_model_avg` are the options that explicitly account for models missing from the cluster — [SRC](https://raw.githubusercontent.com/ZFTurbo/Weighted-Boxes-Fusion/master/ensemble_boxes/ensemble_boxes_wbf.py)
- WBF requires normalized coordinates in [0,1]; rotated boxes require equal x/y scaling; inconsistent threshold-name parameters across functions — [SRC](https://github.com/ZFTurbo/Weighted-Boxes-Fusion)
- ensemble-boxes: MIT license (per GitHub landing page) — [SRC](https://github.com/ZFTurbo/Weighted-Boxes-Fusion)
- Merging-strategy sensitivity (Miller; Lyu averaging vs most-confident box; clustering threshold) — [SRC](https://arxiv.org/abs/1809.06006), [SRC](https://ar5iv.arxiv.org/html/2106.15007)
- Prior over-counting when multiplying probabilities from M detectors; calibration needed (temperature, shift) — [SRC](https://arxiv.org/html/2104.02904v3)
- Max/top-k beats sum/all-instance aggregation — [SRC](https://ar5iv.labs.arxiv.org/html/2103.16130), [SRC](https://ar5iv.labs.arxiv.org/html/2104.02324)

### Inferences
- [OWN] DETR: floor, dedupe, calibrate per model (see (h)). Query-level top-K (e.g. 300) outputs contain only a handful of true detections; skipping the floor makes the cluster count scale with queries rather than objects, and the image score then tracks number of queries above noise.
- [OWN] Treat the WBF fused confidence only as a convenience feature; for disagreement use per-member vectors. Using WBF's fused score variance across conf_types as a signal would mix the algorithm's rescaling with true disagreement.
- [OWN] Implementation checks: (i) unit-test that identical members give score 0; (ii) permuting members leaves the score unchanged; (iii) adding a duplicate model (copy of member 1) shifts ranking only slightly (weight-sensitivity); (iv) a synthetic one-of-N missing object yields JSD equal to the analytic value (0.453 nats for p=0.9, N=4).

### Gaps
- No documentation found for ensemble-boxes handling of NMS-free DETR outputs beyond the generic skip_box_thr filter.
- ensemble-boxes PyPI license field and current release version/date (as of Dec 2026) not verified; only the GitHub "MIT license" label was seen.

---

## Source list (consolidated)
- WBF repo (MIT per landing page): https://github.com/ZFTurbo/Weighted-Boxes-Fusion ; code: https://raw.githubusercontent.com/ZFTurbo/Weighted-Boxes-Fusion/master/ensemble_boxes/ensemble_boxes_wbf.py ; paper arXiv 1910.13302 (Image and Vision Computing 115:104117, 2021).
- ProbEn: https://arxiv.org/abs/2104.02904 (ECCV 2022 oral), HTML https://arxiv.org/html/2104.02904v3
- BayesOD: https://arxiv.org/abs/1903.03838
- Miller et al. ICRA 2019: https://arxiv.org/abs/1809.06006
- Lyu et al. ECCV-W 2020 / arXiv 2106.15007: https://ar5iv.arxiv.org/html/2106.15007 ; https://mlanthology.org/eccvw/2020/lyu2020eccvw-probabilistic
- Hall et al. PDQ WACV 2020: https://arxiv.org/abs/1811.10800
- ComPAS / Box-Level Active Detection CVPR 2023: https://arxiv.org/abs/2303.13089 ; https://ar5iv.labs.arxiv.org/html/2303.13089 ; code github.com/lyumengyao/blad
- CALD CVPRW 2022: https://arxiv.org/abs/2103.10374 ; https://ar5iv.labs.arxiv.org/html/2103.10374 ; code github.com/we1pingyu/CALD
- MI-AOD: https://arxiv.org/abs/2104.02324
- Choi et al. ICCV 2021: https://arxiv.org/abs/2103.16130 ; code github.com/NVlabs/AL-MDN
- Beluch et al. CVPR 2018: https://openaccess.thecvf.com/content_cvpr_2018/html/Beluch_The_Power_of_CVPR_2018_paper.html
- Smith & Gal UAI 2018: https://arxiv.org/abs/1803.08533
- Feng et al.: https://arxiv.org/abs/1901.10609
- Settles survey (not fetched): https://burrsettles.com/pub/settles.activelearning.pdf
