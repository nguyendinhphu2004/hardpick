# Open-vocabulary / foundation-model detector as committee member or outside reviewer for BDD100K disagreement ranking (state as of 2026-12-03)

Notes on sourcing: all facts below were fetched/searched on 2026-12-03. Where a number came from a search-engine summary of a page I could not open (e.g. 403 or oversized PDF) it is marked "[secondary]". Items marked "[UNVERIFIED]" are from my background knowledge and not confirmed by a fetched source. "Inference" sections are my own reasoning.

## Q1. Zero-shot / fine-tuned performance of open-vocab detectors on driving data (BDD100K, Cityscapes, KITTI, nuImages) and which models exist (incl. 2026)

### Takeaway
No source I could find reports per-class zero-shot AP50 on the BDD100K 10-class taxonomy for any open-vocab detector. The only directly usable numbers: Grounding DINO zero-shot mAP@0.5 = 24.6 on BDD100K and 32.8 on Cityscapes (UNCOVER paper, mixed known+unknown prompt set, hardware unspecified); YOLO-World 21.4 / 22.1. MM-Grounding-DINO on Cityscapes (≈3k train images) goes from 34.2 AP zero-shot to 51.5 AP fine-tuned. Realistic expectation: zero-shot ~20-35 AP50-ish overall on BDD classes, far below a fine-tuned closed-set detector, with traffic light/sign/rider expected weakest (the latter is inference, not measured).

### Cited Findings
- UNCOVER (arXiv 2412.03986) Table 4, Appendix C.1: Grounding DINO (GDINO) mAP / R@100 = 32.76 / 30.54 on Cityscapes and 24.58 / 78.41 on BDD100K; YOLO-World = 22.14 / 12.23 (Cityscapes) and 21.44 / 29.24 (BDD100K). mAP is at IoU 0.5 (so ≈AP50). Speed in that table: GDINO 6.05 FPS, YOLO-World 30.59 FPS. Per-class AP is NOT reported; protocol/hardware not explicit; prompt set mixes known classes (person, rider, car, truck, bus, train, motorcycle, bicycle) and ~49 "unknown" prompts, so the mAP is not a clean 10-class number. — [UNCOVER arXiv 2412.03986 (HTML)](https://arxiv.org/html/2412.03986)
- MM-Grounding-DINO paper Table 11 (Cityscapes, ~3k train / 500 val images): zero-shot 34.2 AP; fine-tuned (50 epochs) 51.5 AP (+17.3); closed-set baselines Faster R-CNN 30.1, Cascade R-CNN 31.8, DINO 34.5, Cascade-DINO 34.8. Authors say zero-shot model "already performed on par with" closed-set fine-tuned baselines. Prompts/category names not listed on the fetched page. — [MM-Grounding-DINO arXiv 2401.02361](https://arxiv.org/html/2401.02361)
- ROADWork (ICCV 2025) supplement [secondary, page returned 403]: zero-shot Grounding DINO work-zone AP 28.5 on BDD100K-derived images; fine-tuning on ROADWork gave +19.7 AP on BDD100K and +17.7 on Mapillary; supplement also evaluates GDINO on Cityscapes and BDD100K using their label sets as vocabularies (numbers not retrieved). — [ROADWork supplemental](https://www.openaccess.thecvf.com/content/ICCV2025/supplemental/Ghosh_ROADWork_A_Dataset_ICCV_2025_supplemental.pdf) (403 on fetch; figures via search summary)
- Zeng & Boehm (ISPRS IJGI 2024) evaluated Grounded SAM zero-shot on Cityscapes, BDD100K, GTA5, KITTI (semantic segmentation of street scenes) and concluded open-vocab models give "averagely good" results vs. closed-vocab SOTA with prompt-dependent accuracy; numbers not retrieved (PDF too large). — [UCL Discovery PDF](https://discovery.ucl.ac.uk/id/eprint/10191931/1/ijgi-13-00153.pdf), [MDPI landing](https://mdpi.com/2220-9964/13/5/153)
- A data-augmentation paper reports Grounding DINO on BDD100K at 65.54 mAP50 / 38.04 mAP50-95 [secondary]; I could not locate this number in the paper's fetched text and it is described as "dataset-specific GroundingDINO detectors" (likely fine-tuned) — do NOT treat as zero-shot. — [arXiv 2610.26922](https://arxiv.org/html/2610.26922)
- Generic zero-shot reference numbers: Grounding DINO 52.5 AP COCO zero-shot (Swin-T/B claims in paper/HF card); GDINO-T 48.4 zero-shot / 57.2 fine-tuned COCO per repo model zoo, GDINO-B 56.7. — [IDEA-Research/GroundingDINO](https://github.com/IDEA-Research/GroundingDINO), [HF grounding-dino-base](https://huggingface.co/IDEA-Research/grounding-dino-base)
- MM-Grounding-DINO zero-shot COCO: T 48.5-50.6, B 52.5, L 53.0 (starred B*/L* 59.5/60.3 trained on COCO-containing "ALL", not zero-shot); LVIS minival AP up to 41.4 (T, +GRIT+V3Det). — [mmdetection MM-GDINO README](https://github.com/open-mmlab/mmdetection/tree/main/configs/mm_grounding_dino), [HF transformers docs](https://huggingface.co/docs/transformers/model_doc/mm-grounding-dino)
- LLMDet (CVPR 2025; fine-tuned from MM-Grounding-DINO with LLM caption supervision, GroundingCap-1M): the LLMDet model card lists LVIS APmini/APval = 44.7/34.9 (Swin-T), 48.3/38.5 (B), 51.1/42.0 (L). The transformers MM-GDINO docs table lists different values (e.g. tiny MiniVal 44.7 APr-column / 50.7 AP, Val1.0 AP 44.3; base 54.3/47.8; large 56.6/50.2), apparently with a different column/protocol labelling. The two sources conflict; use the model-card numbers as the conservative ones. — [HF fushh7/LLMDet](https://huggingface.co/fushh7/LLMDet), [HF transformers MM-GDINO page](https://huggingface.co/docs/transformers/model_doc/mm-grounding-dino)
- OWLv2 (arXiv 2306.09683) LVIS val AP/APrare: B/16 OWL-ST 27.0/29.6; L/14 OWL-ST 33.5/34.9; "+FT" (LVIS-base fine-tuned, not zero-shot) B/16 41.8/36.2, L/14 49.4/44.6. ODinW13 AP: 48.8 (B/16), 53.0 (L/14), best L/14 weight-ensemble 56.3. Input res 960 for B/16, 1008 for L/14. Has an objectness head. — [OWLv2 arXiv HTML](https://arxiv.org/html/2306.09683)
- YOLO-World-V2.1 zero-shot COCO AP50: S 51.0, M 58.6, L 60.4, X 62.5 (640 input); LVIS AP 18.5-28.6. — [AILab-CVC/YOLO-World](https://github.com/AILab-CVC/YOLO-World)
- YOLOE LVIS minival text-prompt AP: v8-S/M/L 27.9/32.6/35.9; prompt-free v8-L 27.2. — [THU-MIG/yoloe](https://github.com/THU-MIG/yoloe)
- Florence-2-large: 0.77-0.8B params; COCO OD zero-shot 37.5 (table) vs 39.8 (header note, inconsistent on the card); large-ft 43.4. — [HF microsoft/Florence-2-large](https://huggingface.co/microsoft/Florence-2-large)
- OmDet-Turbo: Tiny 21.5 FPS PyTorch / 140 FPS TensorRT on A100; Base 100.2 FPS TensorRT+language cache. — [OmDet search summary: arXiv 2403.06892 / HF](https://huggingface.co/docs/transformers/model_doc/omdet-turbo)
- Domain-transfer benchmarks outside driving agree on the ordering: Grounding DINO best accuracy and YOLO-World highest throughput (mine-personnel benchmark); OWLv2 higher recall, GDINO merges nearby instances (aerial LAE-80C: OWLv2 F1 27.6, recall 24.7). — [MDPI Sensors 26/17/5646](https://www.mdpi.com/1424-8220/26/17/5646), [arXiv 2601.22164](https://arxiv.org/html/2601.22164v1)
- Models that exist as of Dec 2026 (from searches/fetches): Grounding DINO 1.0 (open weights); Grounding DINO 1.5/1.6 and DINO-X (API-only; DINO-X Pro beats GDINO 1.6 Pro by 5.8/5.0 AP on LVIS-rare); MM-Grounding-DINO; LLMDet; OWLv2; YOLO-World-V2.1; YOLOE (v8/11) and YOLOE-26 (announced Jan 2026 with YOLO26; arXiv 2602.00168); OmDet-Turbo; Florence-2; SAM 3 (848M params) and SAM 3.1 (released 2026-03-27); 2026 research models HDINO (arXiv Mar 2026, HDINO-T 49.2 COCO mAP w/o grounding data, no license/weights found) and OV-DEIM (Mar 2026, claims code+weights on GitHub, license not checked). — [DINO-X arXiv 2411.14347](https://arxiv.org/pdf/2411.14347), [YOLOE-26 arXiv 2602.00168](https://arxiv.org/html/2602.00168), [facebookresearch/sam3](https://github.com/facebookresearch/sam3), [LLMDet search result listing HDINO/OV-DEIM](https://huggingface.co/fushh7/LLMDet)
- Transformers docs are at v5.25.0 (Dec 2026) and include Grounding DINO, MM-Grounding-DINO (also runs LLMDet), OWLv2, OmDet-Turbo, Florence-2 (native). — [HF Grounding DINO docs](https://huggingface.co/docs/transformers/model_doc/grounding-dino), [HF MM-GDINO docs](https://huggingface.co/docs/transformers/model_doc/mm-grounding-dino)

### Inferences
- Expect BDD100K zero-shot AP50 for a 10-class mapping to be in roughly the 20-35 range overall (anchored on UNCOVER 24.6 BDD / 32.8 Cityscapes; MM-GDINO 34.2 Cityscapes), with large per-class spread; a closed-set detector fine-tuned on 3K BDD images will likely beat this on most classes. Not measured by any source I found.
- LLMDet-base/large and MM-Grounding-DINO-B/L are the strongest openly available Grounding-DINO-family checkpoints; LLMDet's reported LVIS gain over MM-GDINO-T (≈31.9 → ≈35 val AP for the same Swin-T size per the model card) is real but modest, and LVIS ≠ driving.
- Rank order for zero-shot accuracy on driving-like scenes: GDINO/MM-GDINO/LLMDet > OWLv2 ≈ OmDet > YOLO-World/YOLOE (by transfer from other domain benchmarks, not driving data).

### Gaps
- No per-class (pedestrian/rider/traffic light/traffic sign...) zero-shot AP50 on BDD100K for any model; no nuImages or KITTI zero-shot OV numbers found. ROADWork supplement (403) and Zeng & Boehm PDF (too large) might contain more.
- No evidence found for any 2026 model that clearly supersedes Grounding DINO / OWLv2 for permissively-licensed driving use (HDINO, OV-DEIM unverified).
- LLMDet table column-label conflict (see above) not resolved.

---

## Q2. Licenses (code AND weights), inference cost per image on one consumer GPU, Windows support

### Takeaway
Permissive options (Apache-2.0/MIT): Grounding DINO (code Apache-2.0; HF base weights Apache-2.0), OWLv2 (HF weights Apache-2.0), LLMDet (Apache-2.0), OmDet-Turbo (Apache-2.0 HF), Florence-2 (MIT). Copyleft: YOLO-World (GPL-3.0) and YOLOE/YOLOE-26 (AGPL-3.0). API-only: Grounding DINO 1.5/1.6, DINO-X. All permissive ones load through Hugging Face transformers (pure PyTorch, no mandatory compile), which is the Windows-friendly path. Latency reports are scattered and hardware is rarely stated; order of magnitude 0.15-0.55 s/image for GDINO/OWLv2-L, ~0.03-0.05 s for YOLO-World/YOLOE.

### Cited Findings
- Grounding DINO code: Apache-2.0 (repo); repo page gives no weight license; install needs `CUDA_HOME` + `pip install -e .` (compiled ops), no Windows notes. — [IDEA-Research/GroundingDINO](https://github.com/IDEA-Research/GroundingDINO)
- Grounding DINO HF `IDEA-Research/grounding-dino-base`: license Apache-2.0, 0.2B params, safetensors; text queries "need to be lowercased + end with a dot"; example thresholds box_threshold=0.4, text_threshold=0.3; ~1.44M downloads/month. Tiny: `IDEA-Research/grounding-dino-tiny`. — [HF grounding-dino-base](https://huggingface.co/IDEA-Research/grounding-dino-base), [HF docs](https://huggingface.co/docs/transformers/model_doc/grounding-dino)
- Transformers Grounding-DINO-family config: `disable_custom_kernels` flag ("necessary for ONNX export, custom kernels not supported by PyTorch ONNX export"), 900 queries, max_text_len 256, 6 enc/6 dec layers. Implies custom CUDA/CPU kernels are optional, pure-PyTorch fallback exists. — [HF MM-GDINO docs](https://huggingface.co/docs/transformers/model_doc/mm-grounding-dino)
- MM-Grounding-DINO: mmdetection page states no license ("release all our models to the research community"); HF community ports at `openmmlab-community/mm_grounding_dino_*` (tiny/base/large); native transformers class `MMGroundingDinoForObjectDetection` (accepts `labels` for training loss). — [mmdetection README](https://github.com/open-mmlab/mmdetection/tree/main/configs/mm_grounding_dino), [HF docs](https://huggingface.co/docs/transformers/model_doc/mm-grounding-dino)
- LLMDet: Apache-2.0 (model card + repo); inference identical to MM-Grounding-DINO; official HF checkpoints `iSEE-Laboratory/llmdet_tiny|base|large` (inference-only, no LLM) and merged into transformers (claimed ≥4.55.0 per a repo mirror; transformers docs confirm MM-GDINO class "supports LLMDet inference"). — [HF fushh7/LLMDet](https://huggingface.co/fushh7/LLMDet), [HF MM-GDINO docs](https://huggingface.co/docs/transformers/model_doc/mm-grounding-dino), [llmdet_large card via search](https://huggingface.co/iSEE-Laboratory/llmdet_large/blob/main/README.md)
- OWLv2: HF `google/owlv2-large-patch14-ensemble` tagged Apache-2.0 (also mirrored as published by Google LLC under Apache-2.0), model.safetensors 1.75 GB; transformers classes `Owlv2Processor`, `Owlv2ForObjectDetection`; processor pads to square, default size 960x960; `post_process_grounded_object_detection(threshold=0.1)`. — [HF OWLv2 repo listing](https://huggingface.co/google/owlv2-large-patch14-ensemble/tree/main), [HF OWLv2 docs](https://huggingface.co/docs/transformers/model_doc/owlv2)
- OWLv2 latency: Roboflow reports 541.2 ms for owlv2-large-patch14-ensemble with two text prompts (GPU/batch not stated); Qualcomm B/16 960 px on NPU ≈1267-1429 ms (edge, not GPU-relevant); HF forum thread "OwlV2 significantly slower than OwlViT". — [Roboflow docs OWLv2](https://docs.roboflow.com/models/supported-models/owlv2), [Qualcomm OWL-V2](https://huggingface.co/qualcomm/OWL-V2), [HF forum](https://discuss.huggingface.co/t/owlv2-significantly-slower-than-owlvit/73223)
- Grounding DINO latency: practitioner guide ~200-400 ms/image GPU [secondary]; UNCOVER table 6.05 FPS (~165 ms) vs YOLO-World 30.59 FPS (~33 ms), hardware unspecified. — [Mixpeek guide](https://mixpeek.com/guides/open-vocabulary-object-detection), [UNCOVER](https://arxiv.org/html/2412.03986)
- YOLOE-11L-Seg FP16 on RTX 3090: 2.1 GB VRAM, 0.04 s latency (25 fps); used as a low-threshold (0.15) prior on nuScenes in Semantic-Drive. — [Semantic-Drive arXiv 2512.12012](https://arxiv.org/html/2512.12012)
- YOLO-World: repo GPL-3.0, README: "supported for commercial usage" with contact for commercial license; weights license not separately stated on page; ONNX export + demo, TFLite INT8; training stack is old (torch 1.11.0, mmyolo 0.6.0, mmdet 3.0.0). — [AILab-CVC/YOLO-World](https://github.com/AILab-CVC/YOLO-World)
- YOLOE: repo AGPL-3.0; built on Ultralytics (`from ultralytics import YOLOE`); weights license not separately stated; Roboflow: network/hosted use triggers AGPL source-disclosure; YOLOE-26 licence not confirmed (YOLO26 reported AGPL-3.0 by Roboflow). — [THU-MIG/yoloe](https://github.com/THU-MIG/yoloe), [Roboflow YOLOE licensing](https://roboflow.com/model-licenses/yoloe), [Ultralytics licensing](https://www.ultralytics.com/licensing)
- Florence-2: MIT; remote-code variant (`trust_remote_code=True`) on microsoft repos; native `Florence2ForConditionalGeneration` with `florence-community/Florence-2-*` checkpoints in transformers docs; user reports of `_supports_sdpa` breakage with remote code on newer transformers; confidence scores only via `output_scores`/`compute_transition_scores` hack; `<OD>` and `<CAPTION_TO_PHRASE_GROUNDING>` tasks. — [HF Florence-2-large](https://huggingface.co/microsoft/Florence-2-large), [transformers Florence2 docs](https://huggingface.co/docs/transformers/model_doc/florence2), [transformers issue 36886](https://github.com/huggingface/transformers/issues/36886)
- OmDet-Turbo: HF `omlab/omdet-turbo-swin-tiny-hf` Apache-2.0; in transformers ≥4.45. — [HF omdet card](https://huggingface.co/omlab/omdet-turbo-swin-tiny-hf), [HF docs](https://huggingface.co/docs/transformers/model_doc/omdet-turbo)
- Grounding DINO 1.5 API repo: needs DeepDataSpace token, Apache-2.0 on the wrapper; DINO-X API repo: license section ambiguous ("DINO-X API License" heading yet says Apache 2.0); no open weights found for 1.5/1.6/DINO-X. NVIDIA also advertises a commercially licensed pretrained Grounding DINO NIM. — [grounding-dino-1.5-api](https://github.com/idea-research/grounding-dino-1.5-api), [dino-x-api](https://github.com/idea-research/dino-x-api), [NVIDIA nv-grounding-dino](https://build.nvidia.com/nvidia/nv-grounding-dino/modelcard)
- Detic: "majority" Apache-2.0, third-party parts MIT; no weight license stated; last dated update April 2022 (effectively dormant). — [facebookresearch/Detic](https://github.com/facebookresearch/Detic)
- SAM 3: "SAM License" (terms not read), gated HF checkpoints, 848M params, SAM 3.1 (2026-03-27); needs Python 3.12+, PyTorch 2.7+, CUDA 12.6+; Linux-style install, no Windows statement; own `sam3` package, no transformers integration found. — [facebookresearch/sam3](https://github.com/facebookresearch/sam3)
- LLMDet/GLIP/Grounding-DINO-T fine-tuning compute is dominated by 8-GPU scripts in official repos; HF-native training is possible via `labels` argument (see Q4).

### Inferences
- Cost arithmetic (NOT measured; derived from the latencies above): BDD100K train split is 70k images (background knowledge [UNVERIFIED here]). Full pool at ~165 ms (GDINO, 6 FPS) ≈ 3.2 h; at 200-400 ms ≈ 3.9-7.8 h; OWLv2-L at ~541 ms ≈ 10.5 h; YOLO-World/YOLOE at 33-40 ms ≈ 0.7-0.8 h. A top-M shortlist of 3,000 images at 0.2-0.55 s ≈ 10-28 min. A consumer GPU (e.g. 8-12 GB) may be slower than the unspecified hardware behind these figures; benchmark once on the target card before committing. Prompt ensembling (K paraphrases) multiplies Grounding-DINO cost by ~K; OWLv2 text embeddings are cacheable so extra prompts are nearly free.
- On Windows 10, the transformers path (GroundingDino/MMGroundingDino/LLMDet/OWLv2/OmDet/Florence-2 native) avoids compiling CUDA ops; the original IDEA repo and mmdet/mmyolo stacks are the risky ones. This is an inference from the `disable_custom_kernels` fallback, not an explicit Windows test.
- Licensing safest picks (code+weights Apache/MIT): LLMDet, Grounding DINO (tiny/base), OWLv2, OmDet-Turbo, Florence-2. Avoid YOLO-World/YOLOE if the project may ever be redistributed/served (GPL/AGPL). MM-Grounding-DINO weight license is unclear (mmdetection is Apache-2.0 [UNVERIFIED], HF ports not checked).

### Gaps
- No measured per-image latency on a consumer GPU (RTX 3060/4070-class) for any of these models; hardware is unspecified in all sources.
- Grounding DINO tiny HF license tag not read directly (only base); LLMDet `iSEE-Laboratory/*` license tags not read (only `fushh7/LLMDet`); OWLv2 code (google-research/scenic) license not fetched; GLIP license not checked; SAM License terms not read.
- Windows-specific test reports not found.

---

## Q3. Mapping BDD100K 10 classes to text prompts; prompt-sensitivity problems

### Takeaway
Prompt wording matters a lot: equivalent paraphrases swing AP50 by 5-30 points (LexiDet-OVD, COCO/LVIS). "Rider" is ambiguous for OV detectors (a person on a bike), "traffic sign/traffic light" are small objects with multi-word names, and Grounding DINO's multi-word names create token-level label ambiguity. The one driving paper that lists prompts used exactly: person, rider, car, truck, bus, train, motorcycle, bicycle (+ traffic sign / traffic light handled separately).

### Cited Findings
- UNCOVER used known-class prompts "person, rider, car, truck, bus, train, motorcycle, bicycle" for Cityscapes/BDD; traffic sign and traffic light were placed in the "unknown" prompt list; authors note names overlap ("animal" vs "dog", "bicycle" in both lists) and that recall depends on the chosen names. — [UNCOVER Appendix B.4/C.1](https://arxiv.org/html/2412.03986)
- LexiDet-OVD (arXiv 2611.29851): prompt best-to-worst gap for equivalent prompts 5.3-23.4 AP50 (COCO, 1000 images) and 5.1-29.9 (LVIS, 1000 imgs/30 classes); strong average accuracy ≠ lexical stability; max-score selection, weighted box fusion, "Prompt Consensus" help but none dominates. Models are not named in the fetched abstract. — [LexiDet-OVD](https://arxiv.org/abs/2611.29851)
- OWL-ViT: same box for an object under different prompts, but scores may straddle a fixed threshold → thresholding fragile (per LexiDet-OVD, via search summary). — [search summary of arXiv 2611.29851](https://arxiv.org/pdf/2611.29851)
- Waste-detection study: optimized prompts raised OWLv2 mAP 7.3→13.5 and GDINO 7.0→12.4 (domain-specific but shows prompt-tuning effect size). — [arXiv 2508.18799](https://arxiv.org/html/2508.18799)
- Grounding DINO input convention: lowercase, period-terminated, classes separated by " . "; HF `post_process_grounded_object_detection` uses `box_threshold` and `text_threshold`; max text length 256 tokens; for MM-GDINO/LLMDet HF uses list-of-lists `text_labels=[["a cat","a remote control"]]`. — [HF grounding-dino-base](https://huggingface.co/IDEA-Research/grounding-dino-base), [HF MM-GDINO docs](https://huggingface.co/docs/transformers/model_doc/mm-grounding-dino)
- Open-vocab detectors can produce confident false positives on images lacking the object (e.g. "tractor" on a golden retriever, ICLR 2026, Ruis et al. [secondary]). — [arXiv 2610.29788 search summary / OpenReview](https://arxiv.org/pdf/2610.29788)

### Inferences
- Suggested prompt table (my design, untested): pedestrian → "person" (not "pedestrian", which can bias against riders and people in vehicles); rider → "person riding a bicycle" / "person riding a motorcycle" / "cyclist" / "motorcyclist" (union of paraphrases, suppress overlap with plain "person" via IoU/containment check); car → "car"; truck → "truck"; bus → "bus"; train → "train" (and "tram"); motorcycle → "motorcycle"; bicycle → "bicycle"; traffic light → "traffic light"; traffic sign → "traffic sign" (+ "road sign"). BDD "rider" boxes cover the rider only while the bike is a separate box [UNVERIFIED background knowledge], so rider vs pedestrian vs bicycle/motorcycle disagreement will be structurally high for zero-shot models and should be collapsed (e.g. merge pedestrian+rider into a "person" super-class and bicycle+motorcycle into "two-wheeler" when computing OV-vs-closed-set disagreement).
- Grounding DINO multi-word classes share tokens ("traffic light" / "traffic sign"), so token-span-based label assignment in post-processing can mis-assign; safer to read the raw per-token logits and score each class phrase by its own token span (or run traffic light / traffic sign in separate prompt passes). [UNVERIFIED mechanism; standard behavior of the HF post-processor, not confirmed from fetched text.]
- Small distant traffic lights/signs: GDINO resizes to ~800-1333 px short side and OWLv2 to 960/1008 square with padding; 1280x720 BDD frames are small enough that tiny lights/signs lose pixels; expect low recall on these classes. No driving-specific measurement found.
- To reduce paraphrase noise use 2-3 paraphrases per class with max-score or weighted-box fusion (LexiDet-OVD), but this multiplies cost for Grounding DINO.

### Gaps
- No source reports prompt-sensitivity numbers on BDD100K specifically or on "rider" vs "person".
- Which exact checkpoint(s) LexiDet-OVD evaluated is not in the retrieved text.
- No evidence on how the HF post-processor handles shared tokens between "traffic light" and "traffic sign".

---

## Q4. Fine-tuning from ~3K labelled images with a closed-set head vs zero-shot-only

### Takeaway
Fine-tuning works and helps a lot at ~3K images (MM-Grounding-DINO Cityscapes: 34.2 → 51.5 AP, a dataset of almost exactly that size), but a detector fine-tuned on the same 3K labels is no longer an independent "outside opinion". Keep one zero-shot instance as the independent reviewer; treat a fine-tuned OV model as just another (correlated) closed-set member.

### Cited Findings
- MM-GDINO Cityscapes (≈3k train images): zero-shot 34.2 AP; fine-tuned 51.5 AP after 50 epochs; closed-set baselines 30.1-34.8. — [arXiv 2401.02361](https://arxiv.org/html/2401.02361)
- ROADWork: fine-tuning GDINO on ROADWork added +19.7 AP on BDD100K work-zone images [secondary]. — [ROADWork supplemental](https://www.openaccess.thecvf.com/content/ICCV2025/supplemental/Ghosh_ROADWork_A_Dataset_ICCV_2025_supplemental.pdf)
- Roadside-infrastructure paper: after closed-set fine-tuning, MM-GD reached 83.1 mAP@50 vs 69.1 for fine-tuned YOLO-World (YOLOv8-L) [secondary; abstract fetched only reports 58.9 mAP for the full framework, so figure not directly confirmed]. — [arXiv 2601.10551](https://arxiv.org/abs/2601.10551)
- YOLOE: after transfer to a closed-set dataset it is "exactly the same" as YOLOv8/YOLO11 at inference; COCO linear-probe (only the last conv/prompt embedding trainable) v8-L 45.4 AP, full tuning 53.0 AP. — [THU-MIG/yoloe](https://github.com/THU-MIG/yoloe)
- YOLO-World fine-tuning recipes: normal, prompt tuning, reparameterized; heavy legacy stack (torch 1.11, mmyolo, mmdet 3.0). — [AILab-CVC/YOLO-World](https://github.com/AILab-CVC/YOLO-World)
- MMGroundingDinoForObjectDetection in transformers accepts `labels` (class_labels + boxes) for Hungarian-matching loss → HF-native fine-tuning is possible; mmdetection ships a `grounding_dino_swin-t_finetune_8xb4_20e_cat.py` config (single-class "cat" example, unexplained on page). — [HF MM-GDINO docs](https://huggingface.co/docs/transformers/model_doc/mm-grounding-dino), [mmdetection README](https://github.com/open-mmlab/mmdetection/tree/main/configs/mm_grounding_dino)
- OWLv2 authors note fine-tuned models may be poorly calibrated on out-of-distribution queries and depend on exact query wording; weight-space ensembling (self-trained + fine-tuned) mitigates. — [OWLv2 arXiv](https://arxiv.org/html/2306.09683)
- Fine-tuning Grounding DINO tutorial exists (LearnOpenCV). — [learnopencv](https://learnopencv.com/fine-tuning-grounding-dino/)

### Inferences
- Zero-shot use: independent, cheap to set up, no training risk, but systematically mismatched to BDD annotation conventions (class definitions, what counts as an object, minimum size), which inflates disagreement for reasons unrelated to label/model errors.
- Fine-tuned OV (MM-GDINO/LLMDet with 3K labels): much better agreement with BDD conventions, but trained on the same labelled set as the other three members → error profile partly correlated (shared label noise, shared data). It also costs training compute (MM-GDINO-T/LLMDet-T are ~0.2B-param models; a 3K-image fine-tune on one consumer GPU is feasible with small batch/AMP but not tested here).
- A mixed strategy is attractive: zero-shot OV as outside reviewer on shortlist, and compare its output only at class-agnostic or super-class level (see Q5/Q7).

### Gaps
- No head-to-head fine-tuned-on-BDD comparison of GDINO/MM-GDINO/LLMDet vs YOLO found (the BDD100K thesis found only evaluated YOLO/RT-DETR/Faster R-CNN).
- No VRAM/time numbers for fine-tuning on a consumer GPU.
- "Closed-set head" conversion for Grounding-DINO-family (replacing text-contrastive head by fixed class embeddings) not documented in what I retrieved.

---

## Q5. Per-box class scores comparable with closed-set detectors; calibration mismatch; normalizing disagreement when mixing

### Takeaway
OV detectors output independent per-query sigmoid text-similarity scores that are neither probabilities nor comparable across models/prompts; best-F1 thresholds differ by model (GDINO ≈0.30, OWLv2 ≈0.10, SAM3 ≈0.41 in one study). Temperature scaling cut YOLO-World ECE 6.78%→2.31% in one paper. Do not subtract raw scores across members; work at the box-set level with per-member operating points calibrated on the labelled 3K, and convert disagreement to ranks.

### Cited Findings
- OWLv2 head: per-text-query sigmoid logits per box plus a separate query-agnostic objectness score "usable to rank or filter predictions independently of text queries"; so a K-class score vector per box is directly available. — [HF OWLv2 docs](https://huggingface.co/docs/transformers/model_doc/owlv2)
- Grounding DINO / MM-GDINO: logits over text tokens (max_text_len 256) per each of 900 queries, focal-loss training (focal_alpha 0.25); post-processing thresholds on `threshold` (box) and `text_threshold`. — [HF MM-GDINO config docs](https://huggingface.co/docs/transformers/model_doc/mm-grounding-dino)
- Reported best-F1 thresholds differ strongly: 0.30 (Grounding DINO), 0.10 (OWLv2), 0.41 (SAM3). — [arXiv 2604.09920 via search summary](https://arxiv.org/pdf/2604.09920)
- Grounding DINO confidences "not always reliable" (cited in ICAIIT 2025), temperature scaling of YOLO-World reduced ECE 6.78% → 2.31% but still over-confident in some bins. — [ICAIIT 2025 paper](https://opendata.uni-halle.de/bitstream/1981185920/121186/1/3-1-ICAIIT_2025_13%281%29.pdf)
- Post-hoc detection calibration (Platt, isotonic regression) exists for closed-set detectors; calibration techniques fail on unseen classes for CLIP-based models (Wang et al., via search summary). — [search results listing](https://arxiv.org/pdf/2611.20715)
- OWLv2 paper: pseudo-label scores from curated queries run higher than from machine-generated queries; authors rescale by 0.3 when mixing label spaces — evidence that score scale depends on prompt source. — [OWLv2 arXiv](https://arxiv.org/html/2306.09683)
- LexiDet-OVD: scores for different paraphrases straddle thresholds for same box; aggregation rules (max, WBF, consensus) do not dominate. — [LexiDet-OVD](https://arxiv.org/abs/2611.29851)
- ProCal (arXiv 2607.01759): inference-time proposal calibration for OV detection (existence confirmed in search; content not read). — [ProCal](https://arxiv.org/pdf/2607.01759)

### Inferences
- Recommended recipe (design proposal): (1) for each member produce a class-conditional detection set {box, class, score}; (2) fit per-member, per-class monotone calibration (isotonic or Platt/temperature) on the labelled 3K held-out split so that score ≈ P(TP match at IoU 0.5), or alternatively pick per-member per-class operating thresholds at equal precision (e.g. 0.8) on that split; (3) compute disagreement from box-matching (IoU ≥ 0.5 greedy/Hungarian) — number of unmatched boxes per member at its calibrated threshold, class-flip count among matched boxes, plus calibrated-score variance for matched boxes — rather than raw score differences; (4) turn each per-image disagreement statistic into a percentile rank (or z-score of the log) per member/pair before averaging; (5) for the OV member, collapse classes (person super-class, two-wheeler, vehicle) and optionally drop traffic light/sign to avoid structural disagreement; (6) rank-aggregate (e.g. mean percentile or Borda) so the OV member influences ordering without its scale dominating.
- For OWLv2 the objectness score can serve as a separate class-agnostic "is there an object here" signal for missing-label proposals.
- With sigmoid-vs-softmax heads: closed-set softmax detectors have a background class and scores sum to ≤1, sigmoid/focal heads (YOLOv8-style, RT-DETR) are per-class independent like OV heads; compare after calibration, not before.

### Gaps
- No paper found that mixes OV and closed-set detectors in an ensemble/disagreement metric with a stated normalization recipe.
- ProCal and Wang et al. details not read.
- No numbers on how well isotonic/Platt generalizes from BDD labelled 3K to the OV zero-shot score distribution.

---

## Q6. Evidence that OV/foundation detectors provide an independent error profile; shortlist-only (cascade) use as a standard cost control

### Takeaway
Missing labels dominate annotation errors in standard detection benchmarks (KITTI +60% objects when re-annotated, Cityscapes +5.1%), and Grounding DINO is used as the base detector in a label-error-detection benchmark where its score baseline is the best-performing method. Independent evidence on BDD100K itself is thin (Schubert et al. found real BDD errors were mostly class flips, found with a closed-set detector). Detector-as-cheap-prior then expensive VLM review is an established pattern in curation papers, but I found no source calling "run OV only on a top-M shortlist" a standard active-learning practice.

### Cited Findings
- Penquitt et al. (NeurIPS 2026 poster; arXiv 2609.21822) re-annotated COCO, Pascal VOC, Cityscapes, KITTI: missing boxes dominate; Cityscapes 62,649→65,856 objects (+5.1%), FNR 11.1%→3.8%; KITTI 39,597→63,348 (+60%), FNR 41.5%→11.6%; missing boxes (less restrictive/stricter GT): Cityscapes 5,249 (8.4%) / 2,229 (3.6%), KITTI 22,710 (57.4%) / 961 (2.4%). BDD100K and nuImages are not in this study. — [arXiv 2609.21822 (abs)](https://arxiv.org/abs/2609.21822), [HTML](https://arxiv.org/html/2609.21822)
- Same paper, Table 9 (label error detection, Grounding DINO is the underlying detector for all methods except loss inspection): score baseline (rank false-positive proposals by detector confidence) is best: Cityscapes AP/F1 23.44/34.21, KITTI 59.65/59.29, COCO 38.21/43.53, VOC 36.68/44.06; ObjectLab and MetaDetect worse; naive "review all FPs" precision only 0.4-2%. Whether Grounding DINO was run zero-shot or fine-tuned is not stated in the retrieved text. — [arXiv 2609.21822 HTML](https://arxiv.org/html/2609.21822)
- Klees et al. (arXiv 2610.29788): NMS-filtered Grounding DINO predictions used as label-error candidates / pseudo-label region proposals; works best on Cityscapes (few label errors) and worst on KITTI (original vs refined annotations differ strongly); COCO semi-supervised 40.5% AP vs 40.9% fully labelled at ~1% labelling cost (abstract). — [arXiv 2610.29788](https://arxiv.org/abs/2610.29788), [PDF](https://arxiv.org/pdf/2610.29788)
- Caution: OV detectors hallucinate confident false positives (ICLR 2026, Ruis et al. [secondary]) → proposals need verification. — [arXiv 2610.29788 listing](https://arxiv.org/pdf/2610.29788)
- Schubert et al. (WACV 2024): benchmark with simulated drops/flips/shifts/spawns on BDD100K; among real errors found on BDD all were flips (wrong class) except one — found by loss inspection with a closed-set detector. — [arXiv 2303.06999](https://arxiv.org/pdf/2303.06999)
- REC✓D (arXiv 2508.06556): missing boxes are the hardest error type to find; KITTI pedestrian audit found ≥24% missing/inaccurate original annotations. — [arXiv 2508.06556](https://arxiv.org/html/2508.06556v2)
- Semantic-Drive (arXiv 2512.12012): YOLOE-11L-Seg at low threshold 0.15 acts as a recall-oriented "attention prior" feeding a local VLM consensus on nuScenes (single RTX 3090); cost ≈ $0.85 per 1k frames local vs ≈$30 for GPT-4o; YOLOE + Qwen3 scout recall 0.932 vs pure VLM 0.814 on a 108-frame gold set; it does not gate frames with a cheap filter (every keyframe goes through all scouts). — [arXiv 2512.12012](https://arxiv.org/html/2512.12012)
- FLAME (arXiv 2510.17670): OV detector gives high-recall proposals, a lightweight few-shot classifier filters, with active selection of marginal samples — closest published OV+active-learning design; shortlist-then-rerank cost reductions not reported. — [FLAME arXiv 2510.17670](https://arxiv.org/pdf/2510.17670v1)
- CMU project on cooperative foundation models for detection active learning: multiple foundation models assist different stages, humans do binary verification. — [CMU MSCV project](https://mscvprojects.ri.cmu.edu/2026teamf11/?p=34)

### Inferences
- The "independence" argument is reasonable: OV models are trained on different (web/grounding) data and have no BDD labels, so their errors should be less correlated with the other three (BDD-trained) members; but their systematic taxonomy/convention mismatch yields many disagreements that are not label errors → high false-alarm rate unless class-collapsed and thresholded.
- Evidence supports using OV detectors to propose missing boxes (high-recall candidates) and the detector confidence as ranking score (Penquitt "score baseline"); precision of such proposals at the 0.5-0.6 AP level on well-annotated benchmarks, much lower on Cityscapes (AP 23).
- Cascades (cheap detector → expensive reviewer on survivors) are a common engineering pattern and consistent with Semantic-Drive/FLAME designs, but "standard practice" is not established by any source I found.

### Gaps
- No direct BDD100K or nuImages missing-label audit with an OV detector; no per-class (traffic sign/light) analysis.
- Whether Grounding DINO in Penquitt et al. was zero-shot is unknown (appendix text truncated; remaining 126k chars not read).
- No quantitative cost/benefit study of shortlist-only OV review in active learning.

---

## Q7. Recommendation: 4th committee member on full pool vs second-stage reviewer on top-M shortlist; best permissive Windows-friendly model; expected zero-shot AP50

### Takeaway
Recommend the open-vocab detector as a second-stage "outside opinion" on the top-M shortlist (M ≈ 3-5k), not as a 4th voting member over the full pool. Cost does not forbid a full-pool pass (≈3-10 h one-time for 70k images, cacheable), but score incompatibility, taxonomy mismatch (rider/sign/light), and prompt sensitivity would let it dominate or pollute the disagreement ranking. Best permissive/Windows-friendly choice: LLMDet (Apache-2.0) or Grounding DINO base/tiny via Hugging Face transformers; OWLv2 (Apache-2.0) as the simplest alternative with clean per-class sigmoid scores and objectness; Florence-2 (MIT) is the weakest fit (no native calibrated per-box class scores).

### Cited Findings
- (Synthesis of the findings above; sources per item) Licenses/cost/transformers support: see Q2. Zero-shot AP50 evidence: GDINO 24.6 (BDD100K mixed prompts), 32.8 (Cityscapes) — [UNCOVER](https://arxiv.org/html/2412.03986); MM-GDINO Cityscapes 34.2 AP zero-shot — [arXiv 2401.02361](https://arxiv.org/html/2401.02361). Fine-tuning gain on ~3k images: +17.3 AP — same source.
- OWLv2 L/14 ≈541 ms/img, GDINO ≈165-400 ms/img, YOLO-World ≈33 ms/img, YOLOE-11L 40 ms/img (RTX 3090) — [Roboflow](https://docs.roboflow.com/models/supported-models/owlv2), [UNCOVER](https://arxiv.org/html/2412.03986), [Semantic-Drive](https://arxiv.org/html/2512.12012).

### Inferences
- Cost table (arithmetic from reported latencies; hardware unspecified, treat ±2x): full pool 70k images: GDINO ≈3-8 h, OWLv2-L ≈10 h, YOLOE/YOLO-World ≈0.8 h. Shortlist M=3,000: GDINO ≈10-20 min, OWLv2-L ≈27 min. Shortlist reviewer is ~20x cheaper, trivial; full-pool is "overnight". Therefore cost is not the deciding factor; signal quality is.
- Why second stage: (a) zero-shot AP50 ~25-35 vs fine-tuned closed-set members means the OV member would be the "outlier" on a large share of images purely from taxonomy/convention gaps, flooding the ranking; (b) it can't be calibrated to BDD without losing independence; (c) ranking by OV-disagreement over the full pool amplifies hallucinated FPs (Ruis et al.). As a reviewer on a shortlist already flagged by the 3 closed-set members, it acts as a tie-breaker/veto and as a missing-label proposer, with prompt-sensitivity limited to a smaller set, where 2-3 paraphrases are affordable.
- If the committee needs exactly 4 voting members and a 4th closed-set model is available, prefer that; use the OV model as an advisory 5th signal. If OV must be the 4th voter, use rank-normalized, class-collapsed, calibrated-on-3K box-set disagreement (Q5) and cap its weight.
- Model ranking for this project (permissive + Windows + HF-native): 1) LLMDet-base (Apache-2.0, strongest Grounding-DINO-family zero-shot; weights license on iSEE-Laboratory repo cards to be checked) or Grounding DINO-base (Apache-2.0 verified for base card); 2) OWLv2 L/14 or B/16 ensemble (Apache-2.0; per-class sigmoid scores + objectness, text embeddings cacheable; ~0.5 s/img for L/14); 3) OmDet-Turbo-tiny (Apache-2.0, fast but weaker, little driving evidence); Florence-2 (MIT) only for caption/phrase-grounding experiments. Avoid for redistributable code: YOLO-World (GPL-3.0), YOLOE/YOLOE-26 (AGPL-3.0). API-only (Grounding DINO 1.5/1.6, DINO-X) conflict with offline Windows pipeline and data-privacy; SAM 3 has custom license + Linux-style install.
- Expected zero-shot AP50 on BDD100K: ≈20-30 for 10-class overall (anchor: UNCOVER 24.6 for GDINO, 21.4 YOLO-World; includes unknown-class prompts so uncertain), lower for traffic light/sign/rider; not reported per class anywhere I found.

### Gaps
- Needs a small pilot (200-500 val images) measuring: per-class zero-shot AP50 for LLMDet-base / GDINO-base / OWLv2 on the 10 BDD classes, latency on the target GPU, and agreement of OV-vs-3 closed-set disagreement ranking with ground-truth label-error finds — none of this exists in the literature I could find.
- Unverified: HDINO / OV-DEIM / YOLOE-26 licensing and weights; any 2026 model with better driving results.
