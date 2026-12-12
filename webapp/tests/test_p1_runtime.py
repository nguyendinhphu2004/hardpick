"""P1 of docs/DESKTOP_ARCHITECTURE.md: runtimes installed from a hashed lockfile, picked per role, and the one worker entry point.
uv is replaced by tests/fakeuv.py: nothing is downloaded."""
import json
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app as A
import jobs as J
import pipeline as PL
import runtimes as RT

REPO = Path(__file__).resolve().parents[2]
FAKEUV = Path(__file__).with_name("fakeuv.py")
LOCK = "numpy==2.5.4 \\\n    --hash=sha256:" + "a" * 64 + "\n"


@pytest.fixture
def rt(tmp_path, monkeypatch):
    """A runtime config whose lockfiles live in tmp, runtimes installed under tmp, and the fake uv."""
    lock = tmp_path / "core.lock.txt"
    lock.write_text(LOCK)
    cfg = {"schema_version": 1, "python": "3.12", "roles": {"core": "core", "torchvision": "ml"},
           "runtimes": {"core": {"kind": "core", "label": "Core", "input": "x.in", "lock": str(lock), "index": "https://pypi.org/simple",
                                 "check": "import json"},
                        "ml-cpu": {"kind": "ml", "label": "ML", "accelerator": "cpu", "input": "x.in", "lock": str(tmp_path / "none.txt"),
                                   "index": "https://download.pytorch.org/whl/cpu", "check": "probe"}}}
    (tmp_path / "runtimes.json").write_text(json.dumps(cfg))
    monkeypatch.setattr(RT, "CONFIG", tmp_path / "runtimes.json")
    monkeypatch.setenv("HARDPICK_RUNTIMES", str(tmp_path / "rt"))
    monkeypatch.setenv("HARDPICK_UV", str(FAKEUV))
    monkeypatch.setenv("FAKEUV_LOG", str(tmp_path / "uv.log"))
    monkeypatch.setattr(RT, "preferred_ml", lambda: "ml-cpu")
    return tmp_path


def install(rid="core"):
    r = subprocess.run(RT.install_argv(rid), capture_output=True, text=True, encoding="utf-8", cwd=REPO)
    events = [e for e in map(__import__("hardsel.protocol", fromlist=["parse"]).parse, r.stdout.splitlines()) if e]
    return r.returncode, events


def uv_calls(tmp):
    return [json.loads(l)[0] for l in (tmp / "uv.log").read_text().splitlines()] if (tmp / "uv.log").exists() else []


def test_a_runtime_is_used_only_once_it_is_verified(rt):
    assert RT.state("core")["state"] == "not_installed"
    legacy = RT.python_for("core")
    assert legacy[1] in ("dev venv core", "app")  # nothing installed: the old venv (or the app's python)
    code, events = install()
    assert code == 0, events
    info = json.loads((rt / "rt" / "core" / "runtime.json").read_text())
    assert info["verified"] and info["state"] == "verified" and len(info["lock_sha256"]) == 64 and info["python"].startswith("3.")
    assert RT.state("core")["state"] == "verified"
    py, which = RT.python_for("core")
    assert which == "core" and Path(py) == RT.exe_of(rt / "rt" / "core") and RT.which(py) == "core"
    pth = next((rt / "rt" / "core").rglob("hardpick_app.pth")).read_text().splitlines()
    assert pth == [str(REPO / "src")]  # the app's code is linked, not installed; YOLOX only in ml runtimes
    assert [e["done"] for e in events if e["type"] == "progress"][-1] == 5
    sync = next(json.loads(l) for l in (rt / "uv.log").read_text().splitlines() if json.loads(l)[:2] == ["pip", "sync"])
    assert "--require-hashes" in sync and "https://pypi.org/simple" in sync


def test_a_cut_install_stays_unused_and_resumes(rt, monkeypatch):
    monkeypatch.setenv("FAKEUV_FAIL", "network")
    code, events = install()
    assert code == 1 and next(e for e in events if e["type"] == "error")["code"] == "network"
    info = json.loads((rt / "rt" / "core" / "runtime.json").read_text())
    assert info["verified"] is False and info["state"] == "failed" and "connection refused" in info["error"]
    assert RT.state("core")["state"] == "partial" and RT.python_for("core")[1] != "core"
    monkeypatch.delenv("FAKEUV_FAIL")
    code, _ = install()
    assert code == 0 and RT.state("core")["state"] == "verified"
    assert uv_calls(rt).count("venv") == 1  # the environment made by the first run is kept


def test_a_lock_without_hashes_is_refused(rt):
    (rt / "core.lock.txt").write_text("numpy==2.5.4\n")
    code, events = install()
    assert code == 2 and next(e for e in events if e["type"] == "error")["code"] == "bad_input"
    assert not (rt / "uv.log").exists()


def test_a_changed_lock_marks_the_runtime_outdated_but_usable(rt):
    assert install()[0] == 0
    (rt / "core.lock.txt").write_text(LOCK + "pandas==3.1.2 \\\n    --hash=sha256:" + "b" * 64 + "\n")
    assert RT.state("core")["state"] == "outdated" and RT.python_for("core")[1] == "core"


def test_no_lockfile_no_install(rt):
    with pytest.raises(RuntimeError, match="lockfile"):
        RT.install_argv("ml-cpu")


def test_runtime_api(rt):
    c = TestClient(A.app)
    s = c.get("/api/runtimes").json()
    assert [r["id"] for r in s["runtimes"]] == ["core", "ml-cpu"] and s["runtimes"][1]["lock_ready"] is False
    assert c.post("/api/runtimes/ml-cpu/install").status_code == 409
    assert c.post("/api/runtimes/nope/install").status_code == 404
    s = c.post("/api/runtimes/core/install").json()
    assert J.RUNNER.wait_idle(120)
    s = c.get("/api/runtimes").json()
    core = s["runtimes"][0]
    assert core["state"] == "verified" and core["job"]["state"] == "done", core
    assert c.get(f"/api/runtimes/jobs/{core['job']['id']}/log").json()["lines"]


# ---------------------------------------------------------------------------------------------- the worker entry point
def worker(*args):
    return subprocess.run([sys.executable, "-m", "hardsel.worker", *args], capture_output=True, text=True, cwd=REPO,
                          env={**__import__("os").environ, **PL.worker_env()})


def test_worker_lists_and_refuses_unknown_tasks():
    assert worker("--list").returncode == 0 and "committee" in worker("--list").stdout
    r = worker("nope")
    assert r.returncode == 2 and "unknown task" in r.stderr
    assert worker("install-runtime", "--help").returncode == 0


def test_every_pipeline_step_goes_through_the_worker():
    argv = PL._task("core", "score", "--workspace", "w")
    assert argv[1:5] == ["-m", "hardsel.worker", "score", "--workspace"]
    from hardsel import worker as W
    import importlib.util
    assert all(importlib.util.find_spec(f"hardsel.tasks.{m}") for m, _ in W.TASKS.values())  # every task is a module, none a script path
    src = (REPO / "webapp" / "backend" / "pipeline.py").read_text(encoding="utf-8")
    assert 'REPO / "scripts"' not in src  # no step launches a script path directly any more
