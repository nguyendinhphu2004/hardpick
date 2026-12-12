"""One entry point for every job the app runs (docs/DESKTOP_ARCHITECTURE.md 2.4):

    python -m hardsel.worker <task> [the task's own arguments]
    python -m hardsel.worker --list

Each task is a module in hardsel.tasks with a main(argv) that returns an exit code and speaks the @@hp event lines
(hardsel.protocol). Nothing here needs the source repository: no script paths, only the installed package.
"""
from __future__ import annotations

import importlib
import sys

TASKS = {  # task name -> (module in hardsel.tasks, what it does)
    "ingest": ("ingest", "Read an image folder into a project"),
    "committee": ("committee", "Run the three committee models as one block"),
    "predict": ("predict", "One committee model predicts on the pool"),
    "score": ("score", "Calibrate the committee and score every image"),
    "score-images": ("score_images", "Image scores of the committee (used by score)"),
    "score-objects": ("score_objects", "Object scores of the committee (used by score)"),
    "embed": ("embed", "DINOv2 vectors of images and objects"),
    "select": ("select", "Build every selection list"),
    "labels": ("labels", "Bring in labels for a list and the test images"),
    "train": ("train", "Train RF-DETR-M on a list and its random control"),
    "evaluate": ("evaluate", "Measure the trained models on the test images"),
    "concepts": ("concepts", "Group detected objects into concepts"),
    "probe": ("probe", "Check torch and the device"),
    "install-runtime": ("install_runtime", "Install a runtime from its lockfile"),
}


def module(task: str):
    return importlib.import_module(f"hardsel.tasks.{TASKS[task][0]}")


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help", "--list"):
        print("usage: python -m hardsel.worker <task> [args]\n\ntasks:")
        for k, (_, what) in TASKS.items():
            print(f"  {k:<16}{what}")
        return 0 if argv else 2
    task = argv.pop(0)
    if task not in TASKS:
        print(f"error: unknown task {task!r}; see --list", file=sys.stderr)
        return 2
    sys.argv = [f"hardsel.worker {task}", *argv]  # what argparse shows in its usage line
    try:
        code = module(task).main(argv)
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    return code if isinstance(code, int) else 0


if __name__ == "__main__":
    sys.exit(main())
