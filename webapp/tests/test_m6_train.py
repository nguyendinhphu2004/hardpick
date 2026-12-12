"""M6: train in pieces (start, stop, resume), evaluate, test labels, and starting over."""
import importlib.util
import json
import sys
import time
import zipfile
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import app as A
import pipeline as PL
import projects as P

from test_m2_pipeline import run, states, wait_stage
from test_m3_committee import fake_predict  # noqa: F401  (fixture)
from test_m4_select import fake_embed  # noqa: F401  (fixture)
from test_m5_labels import coco_gt, labelled_ready, run_labels
from conftest import needs_ml  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
TESTS = Path(__file__).parent


@pytest.fixture(autouse=True)
def registry(tmp_path):
    P.configure(tmp_path / "ws")
    yield
    P.configure(tmp_path / "ws-after")


@pytest.fixture
def client():
    return TestClient(A.app)


@pytest.fixture
def fake_models(monkeypatch):
    """Train and Evaluate run stand-in scripts. FAIL_AFTER (env of the test process) makes the trainer stop after that many epochs."""
    stages = dict(PL.STAGES)

    def train_build(p, ws, params):
        base = PL._train_build(p, ws, params)  # the real validation of the request
        code = "import sys; sys.path.insert(0, %r); import fakemodels as F, pathlib, os; fa = os.environ.get('FAIL_AFTER'); F.fake_train(pathlib.Path(%r), %r, %d, int(fa) if fa else None)" % (
            str(TESTS), str(ws), PL._arms(p), int(params.get("epochs", 1)))
        return {"argv": [sys.executable, "-c", code], "cwd": ws}

    def eval_build(p, ws, params):
        PL._eval_build(p, ws, params)
        code = "import sys; sys.path.insert(0, %r); import fakemodels as F, pathlib; F.fake_eval(pathlib.Path(%r), %r)" % (str(TESTS), str(ws), PL._arms(p))
        return {"argv": [sys.executable, "-c", code], "cwd": ws}
    stages["train"] = PL.Stage(**{**stages["train"].__dict__, "build": train_build})
    stages["evaluate"] = PL.Stage(**{**stages["evaluate"].__dict__, "build": eval_build})
    monkeypatch.setattr(PL, "STAGES", stages)


def trained_ready(client, tmp_path, fake_predict, fake_embed, n=100, budget=14):
    pid, ws = labelled_ready(client, tmp_path, n, budget)
    gt = coco_gt(ws, tmp_path / "gt.json")
    run_labels(client, pid, {"source": "simulate", "path": str(gt), "list": "obj-cmt_14"})
    return pid, ws, gt


def train(client, pid, epochs, want=("done",)):
    r = client.post(f"/api/projects/{pid}/stages/train/run", json={"params": {"epochs": epochs}})
    if r.status_code != 200:
        return r, None
    return r, wait_stage(client, pid, "train", ("done", "failed", "cancelled"), timeout=60)


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "src" / "hardsel" / "tasks" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ------------------------------------------------------------------------------------------------ the real script's helpers
def test_checkpoint_epochs_counts_finished_epochs_and_skips_broken_files(tmp_path):
    m = load_script("train")
    run = tmp_path / "run"
    run.mkdir()
    assert m.checkpoint_epochs(run) == (None, 0)
    for ep in (0, 1):
        with zipfile.ZipFile(run / f"checkpoint_{ep}.ckpt", "w") as z:
            z.writestr("a", "b")
    (run / "checkpoint_2.ckpt").write_bytes(b"PK\x03\x04 cut off while writing")  # a stop in the middle of a save
    (run / "checkpoint_best_ema.pth").write_bytes(b"x")
    f, n = m.checkpoint_epochs(run)
    assert n == 2 and f.name == "checkpoint_1.ckpt"
    m.tidy_checkpoints(run, f)
    assert sorted(x.name for x in run.glob("checkpoint_*.ckpt")) == ["checkpoint_1.ckpt"]


def test_record_epochs_keeps_a_stop_in_the_middle(tmp_path):
    m = load_script("train")
    arm = tmp_path / "arm"
    (arm / "run").mkdir(parents=True)
    with zipfile.ZipFile(arm / "run" / "checkpoint_0.ckpt", "w") as z:
        z.writestr("a", "b")
    assert m.record_epochs(arm) == 1
    assert json.loads((arm / "state.json").read_text())["epochs_done"] == 1
    assert m.record_epochs(arm) == 1


def test_training_and_evaluation_scripts_keep_the_test_labels_apart():
    tr = (REPO / "src" / "hardsel" / "tasks" / "train.py").read_text(encoding="utf-8")
    ev = (REPO / "src" / "hardsel" / "tasks" / "evaluate.py").read_text(encoding="utf-8")
    code_tr = "\n".join(l for l in tr.splitlines() if not l.lstrip().startswith(("#", '"""')))
    assert '"T.txt"' not in code_tr and "'T.txt'" not in code_tr  # training reads V (validation) and the labelled lists, never T
    assert '"V.txt"' in tr and "labels.parquet" in tr
    assert '"T.txt"' in ev and "models" in ev and "train(" not in ev  # evaluation reads T and never trains


# ------------------------------------------------------------------------------------------------ the stage
@needs_ml
def test_train_waits_for_labels_and_checks_its_request(client, tmp_path, fake_predict, fake_embed, fake_models):
    pid, ws, gt = trained_ready(client, tmp_path, fake_predict, fake_embed)
    s = states(client, pid)
    assert s["train"]["state"] == "ready" and s["evaluate"]["state"] == "locked"
    opt = s["train"]["options"]["train"]
    assert opt["arms"] == ["obj-cmt_14", "rnd-s0_14"] and opt["default"] == 1 and opt["epochs_done"] == {"obj-cmt_14": 0, "rnd-s0_14": 0} and not opt["has_models"]
    assert client.post(f"/api/projects/{pid}/stages/evaluate/run").status_code == 409  # needs training first
    for bad in (0, 101, -1, "x", None):
        assert client.post(f"/api/projects/{pid}/stages/train/run", json={"params": {"epochs": bad}}).status_code == 409
    assert not PL.models_exist(ws)  # nothing started


@needs_ml
def test_one_epoch_then_more_continues_and_skips_what_is_done(client, tmp_path, fake_predict, fake_embed, fake_models):
    pid, ws, gt = trained_ready(client, tmp_path, fake_predict, fake_embed)
    r, s = train(client, pid, 1)
    assert s["state"] == "done"
    st = {a: PL.arm_state(ws, a) for a in ("obj-cmt_14", "rnd-s0_14")}
    assert all(v["epochs_done"] == 1 for v in st.values())
    facts = dict(states(client, pid)["train"]["facts"])
    assert facts["obj-cmt_14"].startswith("1 epoch ")
    assert states(client, pid)["train"]["options"]["train"]["epochs_done"] == {"obj-cmt_14": 1, "rnd-s0_14": 1}
    assert states(client, pid)["evaluate"]["state"] == "ready"
    r, s = train(client, pid, 3)  # train more: continues from epoch 1, does not start over
    assert s["state"] == "done"
    assert {PL.arm_state(ws, a)["epochs_done"] for a in st} == {3}
    assert len(list((ws / "models" / "obj-cmt_14" / "run").glob("checkpoint_*.ckpt"))) == 3  # the fake keeps them; the real script tidies
    r, s = train(client, pid, 2)  # fewer than already done: nothing is undone
    assert s["state"] == "done" and PL.arm_state(ws, "obj-cmt_14")["epochs_done"] == 3


@needs_ml
def test_a_stopped_training_keeps_its_finished_epochs_and_resumes(client, tmp_path, fake_predict, fake_embed, fake_models, monkeypatch):
    pid, ws, gt = trained_ready(client, tmp_path, fake_predict, fake_embed)
    monkeypatch.setenv("FAIL_AFTER", "2")  # the stand-in stops with an error after two epochs of the first model
    r, s = train(client, pid, 4)
    assert s["state"] == "failed"
    assert PL.arm_state(ws, "obj-cmt_14").get("epochs_done") in (None, 0)  # the fake only writes state when it finishes; the real one records every epoch
    assert len(list((ws / "models" / "obj-cmt_14" / "run").glob("checkpoint_*.ckpt"))) == 2
    assert states(client, pid)["evaluate"]["state"] == "locked"  # a model that has not reached the asked epochs is not evaluated
    monkeypatch.delenv("FAIL_AFTER")
    r, s = train(client, pid, 4)  # resume: epochs 3 and 4 of the first model, 1 to 4 of the second
    assert s["state"] == "done"
    assert {PL.arm_state(ws, a)["epochs_done"] for a in ("obj-cmt_14", "rnd-s0_14")} == {4}


@needs_ml
def test_evaluate_needs_both_models_and_test_labels_then_reports_fairness(client, tmp_path, fake_predict, fake_embed, fake_models):
    pid, ws, gt = trained_ready(client, tmp_path, fake_predict, fake_embed)
    train(client, pid, 1)
    assert client.post(f"/api/projects/{pid}/stages/evaluate/run").status_code == 200
    s = wait_stage(client, pid, "evaluate", ("done", "failed"), timeout=60)
    assert s["state"] == "done"
    assert any(k == "Test images" for k, _ in s["facts"]) and any("Chosen minus random" in k for k, _ in s["facts"])
    page = client.get("/api/evaluation").json()
    assert page["results"]["difference"]["same_epochs"] and set(page["arms"]) == {"obj-cmt_14", "rnd-s0_14"} and page["gt"]["T"][0] == page["gt"]["T"][1]
    train(client, pid, 2)  # models changed: the numbers are out of date
    assert states(client, pid)["evaluate"]["state"] == "stale"


@needs_ml
def test_evaluate_refuses_when_the_test_images_have_no_labels(client, tmp_path, fake_predict, fake_embed, fake_models):
    pid, ws, gt = trained_ready(client, tmp_path, fake_predict, fake_embed)
    train(client, pid, 1)
    (ws / "gt" / "images.json").write_text("[]", encoding="utf-8")
    r = client.post(f"/api/projects/{pid}/stages/evaluate/run")
    assert r.status_code == 409 and "test images need labels" in r.json()["detail"][0]
    r = client.post(f"/api/projects/{pid}/stages/train/run", json={"params": {"epochs": 2}})
    assert r.status_code == 409 and "validation images need labels" in r.json()["detail"][0]


# ------------------------------------------------------------------------------------------------ test labels and starting over
@needs_ml
def test_test_labels_can_be_imported_without_the_simulator(client, tmp_path, fake_predict, fake_embed, fake_models):
    pid, ws = labelled_ready(client, tmp_path)
    page = client.get("/api/labeling").json()
    assert page["gt_cover"]["T"][0] == 0 and not page["models"]
    pk = client.get("/api/export/_test.json").json()
    t = pd.read_parquet(ws / "images.parquet")
    n_vt = int((t["split"].isin(["V", "T"])).sum())
    assert len(pk["images"]) == n_vt and not pk["annotations"] and all("hardpick_id" in i for i in pk["images"])
    assert client.get("/api/export/_test.csv").text.count("\n") == n_vt + 1 and len(client.get("/api/export/_test.txt").text.split()) == n_vt
    # a file that leaves out some of the images is explained, nothing is stored
    ids = [i["hardpick_id"] for i in pk["images"]]
    only = set(ids[:-1])
    short = coco_gt(ws, tmp_path / "short.json", only=only)
    up = client.post(f"/api/projects/{pid}/labels/upload?name=s.json", content=short.read_bytes()).json()
    r = client.post(f"/api/projects/{pid}/testlabels", json={"path": up["path"]})
    assert r.status_code == 422 and "validation and test images are not in the file" in r.json()["detail"]
    assert not (ws / "gt" / "gt.parquet").exists()
    full = coco_gt(ws, tmp_path / "full.json", only=set(ids))
    up = client.post(f"/api/projects/{pid}/labels/upload?name=f.json", content=full.read_bytes()).json()
    r = client.post(f"/api/projects/{pid}/testlabels", json={"path": up["path"]})
    assert r.status_code == 200 and r.json()["gt"]["images"] == n_vt
    page = client.get("/api/labeling").json()
    assert page["gt_cover"]["T"][0] == page["gt_cover"]["T"][1] > 0
    assert client.post(f"/api/projects/{pid}/testlabels", json={"path": str(tmp_path / "nope.json")}).status_code == 409


@needs_ml
def test_resetting_models_allows_new_labels_and_is_refused_while_running(client, tmp_path, fake_predict, fake_embed, fake_models):
    pid, ws, gt = trained_ready(client, tmp_path, fake_predict, fake_embed)
    train(client, pid, 1)
    assert PL.models_exist(ws)
    r = client.post(f"/api/projects/{pid}/testlabels", json={"path": str(gt)})
    assert r.status_code == 409 and "Remove trained models" in r.json()["detail"][0]
    lb = states(client, pid)["labels"]
    assert lb["can_run"] is False and "Remove trained models" in lb["why"]  # the page shows why instead of a button that gets refused
    r2 = client.post(f"/api/projects/{pid}/stages/labels/run", json={"params": {"source": "simulate", "path": str(gt), "list": "obj-cmt_14"}})
    assert r2.status_code == 409 and "Remove trained models" in r2.json()["detail"][0]  # labels cannot change under trained models
    assert client.post(f"/api/projects/{pid}/models/reset").json()["removed"] >= 1
    assert not PL.models_exist(ws) and states(client, pid)["train"]["options"]["train"]["epochs_done"] == {"obj-cmt_14": 0, "rnd-s0_14": 0}
    assert client.post(f"/api/projects/{pid}/stages/labels/run", json={"params": {"source": "simulate", "path": str(gt), "list": "obj-cmt_14"}}).status_code == 200
    wait_stage(client, pid, "labels", ("done", "failed"), timeout=60)
