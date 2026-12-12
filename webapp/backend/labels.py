"""Moved to src/hardsel/tasks/labels.py (P1b). This name stays because the backend imports it as `labels`."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from hardsel.tasks import labels as _m  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(_m.main())
sys.modules[__name__] = _m
