# Research: hard-image selection on BDD100K

The study behind HardPick. It asks one question: with 70,000 unlabeled dashcam images and a budget to label 10,000, does
choosing images where a committee of three COCO-pretrained detectors disagrees give a better downstream detector than choosing
at random? The criteria for an answer were fixed before training, in [docs/preregistration.md](docs/preregistration.md).

The documents are in Vietnamese. They are kept as a record: paths inside them refer to the repository layout at the time
(`scripts/`, `docs/analysis/`, `data/`, `outputs/`), which now live under `research/`.

## Results in short

Full report: [analysis/REPORT_v2.md](analysis/REPORT_v2.md) ([HTML](analysis/REPORT_v2.html)). Downstream model RF-DETR-M,
mAP@[.5:.95] on 7,943 test images, paired bootstrap with 1,000 resamples.

| Finding | Difference vs random, 95% interval |
|---|---|
| Main hypothesis (CMT-DIV at 10,000 images) not confirmed: below the preregistered margin of 0.5 | +0.43 [−0.31, +0.69] |
| Choosing by box count (CNT) does as well, so disagreement is not separated from "many objects" | −0.10 [−0.37, +0.20] vs CMT-DIV |
| Single-model uncertainty (ENT) is worse than random; it picks 85.5% night images | −2.30 [−3.12, −2.00] |
| The gain is larger at a small budget (CMT-DIV, 2,500 images, one seed) | +1.66 [+1.29, +2.04] |
| Best exploratory method, OBJ-CMT (cover object concepts, then pick hard ones); designed after seeing Q5, so not confirmatory | +1.16 [+0.69, +1.71] |

## Layout

| Folder | What |
|---|---|
| `docs/` | [PLAN.md](docs/PLAN.md) (design), [preregistration.md](docs/preregistration.md), [decisions.md](docs/decisions.md), [experiment_log.md](docs/experiment_log.md), `references/` (literature notes) |
| `analysis/` | One report per stage (Q1 to Q6), the final report, tables and figures |
| `scripts/` | The numbered pipeline (`00_` to `43_`) and the queue scripts used on the training server |
| `data/splits/` | The splits (U, V, T) and every locked selection list, as BDD100K image names |
| `envs/` | The per-framework environments used for the study (the app uses `envs/` at the repository root instead) |

`data/raw/`, `data/processed/` and `outputs/` (predictions, scores, checkpoints, run logs) are not in git.

## Reproducing

1. Get BDD100K from <https://bdd-data.berkeley.edu/> (images 100K and labels) under its license, and place it as described in
   `scripts/01_download_data.py`.
2. Create the study environments with `envs/setup_envs.ps1` (Windows) or `envs/setup_envs.sh` (Linux).
3. Run the numbered scripts in order; [docs/PLAN.md](docs/PLAN.md) and the queue scripts in `scripts/` show the exact
   commands and settings of each stage. The splits and selection lists in `data/splits/` let you skip straight to training a
   given list.

Training at 10,000 images took about 2 hours per run on one rented GPU; the full study is roughly 30 training runs.
