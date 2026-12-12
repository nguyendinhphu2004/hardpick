"""Moved to src/hardsel/tasks/score_objects.py (P1b); the app runs it as `python -m hardsel.worker score-objects`.
This file stays so the research commands and queue scripts keep working."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from hardsel.tasks.score_objects import *  # noqa: E402,F401,F403
from hardsel.tasks.score_objects import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
