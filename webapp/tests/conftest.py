import os
import sys
import tempfile
from pathlib import Path

# The installed runtimes are used as they are (read only), so the tests run the steps in the same Python as the app does.
# Found before HARDPICK_DATA is pointed at a temporary folder below.
if not os.environ.get("HARDPICK_RUNTIMES"):
    _data = os.environ.get("HARDPICK_DATA") or (
        os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~/AppData/Local"), "HardPick") if sys.platform == "win32"
        else os.path.expanduser("~/Library/Application Support/HardPick") if sys.platform == "darwin"
        else os.path.join(os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share"), "hardpick"))
    os.environ["HARDPICK_RUNTIMES"] = os.path.join(_data, "runtimes")
# The registry must never be the real one: set it before the app is imported.
os.environ["HARDPICK_WORKSPACES"] = tempfile.mkdtemp(prefix="hardpick-test-")
os.environ["HARDPICK_ALLOWED_HOSTS"] = "testserver"  # the host name the test client sends
os.environ.setdefault("HARDPICK_DEMO", "1")  # most API tests use the demo projects
# This computer's profile must not be the real one either; training is allowed so the stub-trainer tests run on any machine.
os.environ["HARDPICK_DATA"] = tempfile.mkdtemp(prefix="hardpick-data-")
(Path(os.environ["HARDPICK_DATA"]) / "machine").mkdir()
(Path(os.environ["HARDPICK_DATA"]) / "machine" / "settings.json").write_text('{"device": "auto", "allow_cpu_training": true}', encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))


# ------------------------------------------------------------------------------------ what a test needs from this computer
import pytest  # noqa: E402

import runtimes as _RT  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
# Steps that run models (select, embed, committee, train) need a model runtime: an installed ml-* runtime or a dev venv.
needs_ml = pytest.mark.skipif(_RT.python_for("torchvision")[1] == "app",
                              reason="no model runtime: install one with  hardpick setup --ml auto")
# The BDD100K demo reads the study's outputs, which only exist on the machine that ran it (not in git).
needs_bdd = pytest.mark.skipif(not (REPO_ROOT / "research" / "outputs" / "scores" / "U_scores_q3.parquet").exists(),
                               reason="the BDD100K study outputs are not on this computer")
