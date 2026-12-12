"""Moved to src/hardsel/tasks/score_images.py (P1b); the app runs it as `python -m hardsel.worker score-images`.
This file stays so the research commands and queue scripts keep working."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from hardsel.tasks.score_images import *  # noqa: E402,F401,F403
from hardsel.tasks.score_images import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
