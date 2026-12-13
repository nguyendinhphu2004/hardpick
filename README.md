<p align="center">
  <img src="docs/images/hardpick-banner.png" alt="HardPick: pick the images worth labeling" width="100%">
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-E8804A"></a>
  <img alt="Python 3.12" src="https://img.shields.io/badge/python-3.12-3776AB">
  <img alt="Windows tested" src="https://img.shields.io/badge/tested%20on-Windows-0078D4">
  <img alt="Runs locally" src="https://img.shields.io/badge/runs-locally-2E7D32">
</p>


**Pick the images worth labeling.** HardPick looks at a folder of unlabeled images with three pretrained object
detectors, finds the images where the detectors disagree, and builds a short list for you to label. It then trains a
detector on your list and on a random list of the same size, so you can see whether the choice paid off on your own data.

**Website:** [hardpick.vercel.app](https://hardpick.vercel.app) · [Tiếng Việt](README.vi.md)

- Runs on your own computer. Images and labels never leave it.
- A web UI walks you through eight steps, from importing a folder to comparing the two trained models.
- No labels are needed to choose the images. Labels are only used to train and to measure.

> **What to expect.** On BDD100K (70,000 dashcam images) we ran 12 ways of choosing 10,000 images, two of them random, and
> trained RF-DETR-M on each list. The best was object-concept coverage, then hard: 28.72 mAP, +1.16 over random
> [+0.69, +1.71], but it is exploratory (designed after the main results, with more boxes per image) and still needs a
> confirmation run. The main pre-registered method, disagreement then diverse, gained only +0.43, within the noise.
> Picking by a single model's uncertainty was clearly worse than random (−2.30). The full study, including the negative
> results, is in [research/](research/README.md).

## Video

A three-minute tour: the idea, installing, one project from a folder of images to the comparison, and the BDD100K results.
Vietnamese voice-over with subtitles.

[![HardPick, a three-minute tour](docs/images/video-thumb.jpg)](https://hardpick.vercel.app/#video)

## Screenshots

**Selection center.** How hard each image is for the committee, and how each way of choosing compares with random.

![Selection center](docs/images/screen-overview.png)

**Run pipeline.** The eight steps from importing a folder to evaluating, with their state and log.

![Run pipeline](docs/images/screen-pipeline.png)

**Model committee.** The three detectors, how their classes map to yours, and how the difficulty score is computed.

![Model committee](docs/images/screen-committee.png)

The screenshots show the BDD100K demo and a 200-image test project. BDD100K images are not part of this repository.

## Requirements

| | |
|---|---|
| Operating system | Windows 10 or 11 (tested). Linux and macOS: the scripts are there, but they have not been tested yet |
| GPU | An NVIDIA GPU with 4 GB of memory or more is recommended. Without one, scoring runs on the processor (slow) and training is off unless you allow it |
| Disk | About 1 GB for the app, 5 GB for the model runtime, 1 GB for model weights, plus your images |
| Tools | [uv](https://docs.astral.sh/uv/getting-started/installation/) and [Node.js](https://nodejs.org) 20 or newer (only to build the web UI once). You do not need to install Python yourself: uv brings Python 3.12 |

## Quick start

```powershell
git clone https://github.com/nguyendinhphu2004/hardpick.git
cd hardpick
.\hardpick.cmd setup
.\hardpick.cmd start
```

On Linux or macOS use `./hardpick setup` and `./hardpick start`.

`setup` installs the app runtime (about 0.4 GB) from pinned, hash-checked lockfiles and builds the web UI. `start` opens the
app in your browser at http://127.0.0.1:8000.

The model runtime (PyTorch and the detectors, about 5 GB) is installed separately, because it depends on your computer:

- in the app: **Settings → Computer → Runtimes → Install**, or
- from the terminal: `hardpick setup --ml auto` (picks CUDA 12.6 for an NVIDIA GPU, otherwise the CPU build).

Model weights (about 950 MB) are downloaded from their official sources the first time a step needs them, and checked
against SHA-256 hashes. `hardpick doctor` shows what is installed.

## How it works

| Step | What happens | Runs on |
|---|---|---|
| 1. Import | Reads your image folder, finds unreadable files and near duplicates, and splits off a validation and a test set | CPU |
| 2. Committee predicts | Faster R-CNN v2, YOLOX-m and D-FINE-M, all pretrained on COCO, detect objects in every image. The three run as one block | GPU |
| 3. Score | Matches boxes across the three models and scores how much they disagree, per object and per image | CPU |
| 4. Embeddings | DINOv2 describes every image and object, so the lists can cover different scenes and object types | GPU |
| 5. Select | Builds the lists: several selection methods, plus random lists of the same size as controls. Lists are locked with a hash before any training | CPU |
| 6. Labels | You tick one or more methods, label their lists, one random list and the test images in your own tool, and upload COCO JSON. A method can be added later | you |
| 7. Train | Trains RF-DETR-M on each chosen list and on the random list, one after another, with the same settings. Models already trained are kept | GPU |
| 8. Evaluate | Scores every model on the test images (mAP, AP50, AP75, per class) and compares each method with the random one | GPU |

The selection never looks at labels. Each step writes a manifest with hashes of its inputs and outputs, the code version and
the device, and a step can be resumed after a crash.

A note on reading the result: one training run on a small test set is noisy. The app says so on the results page; a
difference of one or two mAP points between the two lists can easily be chance.

## Documentation

Written in Vietnamese.

| Document | What it covers |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Architecture diagrams: components, the 8-step data flow, how a job runs, where data is stored |
| [docs/SPEC.md](docs/SPEC.md) | Specification and design: problem, functional requirements, invariants, non-functional requirements, design decisions |
| [docs/TESTING.md](docs/TESTING.md) | Testing: strategy, test suites, how to run them, latest results, manual checks |
| [docs/WEBAPP_PLAN.md](docs/WEBAPP_PLAN.md), [docs/DESKTOP_ARCHITECTURE.md](docs/DESKTOP_ARCHITECTURE.md) | Development plan and log; target architecture of the desktop version |
| [docs/tien-do-tuan/](docs/tien-do-tuan/README.md) | Weekly progress log (weeks 4 and 5) |
| [research/analysis/REPORT_v2.md](research/analysis/REPORT_v2.md) | The BDD100K study and its results |

## Where things are stored

| What | Where |
|---|---|
| Your projects (caches, lists, models, labels) | `workspaces/` in the repository, or the folder given to `hardpick start --data` |
| Runtimes, model weights, logs | `%LOCALAPPDATA%\HardPick` (Windows), `~/.local/share/hardpick` (Linux), `~/Library/Application Support/HardPick` (macOS) |

Your images stay where they are; a project only stores their paths.

## Model weights and licenses

HardPick's code is under the [Apache License 2.0](LICENSE). The weights it downloads keep their own terms, listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). One needs attention: **D-FINE-M** was pretrained on Objects365, and its
authors say those checkpoints may be subject to the Objects365 terms. Check them before any commercial use.

## Repository layout

```
hardpick.cmd, hardpick       launchers: setup, start, doctor, test
scripts/hardpick.py          what the launchers run
src/hardsel/                 the method: models, scoring, selection, evaluation; tasks/ holds the pipeline steps
webapp/backend/              FastAPI server, job runner, pipeline
webapp/frontend/             React web UI
configs/                     model configs, weight catalogue, runtimes
envs/                        runtime inputs and hashed lockfiles
third_party/                 vendored YOLOX, D-FINE, DINOv2, Faiss e-means (with their licenses)
research/                    the BDD100K study: plan, preregistration, scripts, analysis
docs/                        architecture, specification, testing, design notes (Vietnamese)
tests/, webapp/tests/        tests
```

## Development

```powershell
.\hardpick.cmd test                         # the app's test suite, on the app runtime
cd webapp\frontend; npm run dev             # the UI with hot reload (calls the API on port 8000)
```

See [CONTRIBUTING.md](CONTRIBUTING.md).

## Acknowledgements

HardPick builds on [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX), [D-FINE](https://github.com/Peterande/D-FINE),
[torchvision](https://github.com/pytorch/vision), [DINOv2](https://github.com/facebookresearch/dinov2),
[RF-DETR](https://github.com/roboflow/rf-detr), [Faiss e-means](https://github.com/facebookresearch/faiss) and
[uv](https://github.com/astral-sh/uv). The study used [BDD100K](https://bdd-data.berkeley.edu/), which is not included in this
repository.
