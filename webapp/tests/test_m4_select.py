"""M4: embeddings and selection stages on a folder project, and the Select / Review pages for it."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import app as A
import pipeline as PL
import projects as P

from test_m1_api import make_source
from test_m2_pipeline import make_project, run, states, wait_stage
from test_m3_committee import fake_predict, run_predicts  # noqa: F401  (fixture)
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
def fake_embed(monkeypatch):
    """The embed stage runs a stand-in that writes synthetic vectors (the real DINOv2 run is the test at the end)."""
    stages = dict(PL.STAGES)

    def build(p, ws, params):
        code = "import sys; sys.path.insert(0, %r); import fakeembed as F, pathlib; F.fake_embed(pathlib.Path(%r))" % (str(TESTS), str(ws))
        return {"argv": [sys.executable, "-c", code], "cwd": ws}
    stages["embed"] = PL.Stage(**{**stages["embed"].__dict__, "build": build, "on_done": None})
    monkeypatch.setattr(PL, "STAGES", stages)


def scored_project(client, tmp_path, n=60):
    pid = make_project(client, tmp_path, n)
    run_predicts(client, pid)
    assert run(client, pid, "score").status_code == 200
    assert wait_stage(client, pid, "score", ("done", "failed"), timeout=120)["state"] == "done"
    return pid


def embedded_project(client, tmp_path, n=60):
    pid = scored_project(client, tmp_path, n)
    assert run(client, pid, "embed").status_code == 200
    assert wait_stage(client, pid, "embed", ("done", "failed"))["state"] == "done"
    return pid


def select(client, pid, budget=None, timeout=240):
    r = client.post(f"/api/projects/{pid}/stages/select/run", json={"params": {"budget": budget} if budget is not None else {}})
    if r.status_code != 200:
        return r
    s = wait_stage(client, pid, "select", ("done", "failed"), timeout=timeout)
    assert s["state"] == "done", s["job"]
    return r


def test_embed_and_select_wait_for_their_inputs(client, tmp_path, fake_predict):
    pid = make_project(client, tmp_path, 30)
    s = states(client, pid)
    assert s["embed"]["state"] == "locked" and "Score" in s["embed"]["why"]
    assert s["select"]["state"] == "locked" and s["select"]["options"] is None
    run_predicts(client, pid)
    assert run(client, pid, "embed").status_code == 409  # predictions alone are not enough
    assert run(client, pid, "select").status_code == 409


def test_budget_options_follow_the_pool_and_bad_budgets_are_refused(client, tmp_path, fake_predict, fake_embed):
    pid = embedded_project(client, tmp_path, 60)
    n = len((P.workspace_for(pid).root / "splits" / "U.txt").read_text().split())
    o = states(client, pid)["select"]["options"]["budget"]
    assert o["pool"] == n and o["min"] == 5 and o["max"] == n // 2 and o["min"] <= o["default"] <= o["max"]
    for bad in (4, n // 2 + 1, 0, -3, "many"):
        r = select(client, pid, bad)
        assert r.status_code == 409, bad
    assert "most" in r.json()["detail"][0] or "whole number" in r.json()["detail"][0]
    assert states(client, pid)["select"]["state"] == "ready"  # nothing was started


@needs_ml
def test_select_locks_one_list_per_method_with_matching_hashes(client, tmp_path, fake_predict, fake_embed):
    pid = embedded_project(client, tmp_path, 80)
    ws = P.workspace_for(pid).root
    ids = set((ws / "splits" / "U.txt").read_text().split())
    B = 12
    select(client, pid, B)
    mf = json.loads((ws / "selections" / "manifest.json").read_text())["lists"]
    assert sorted(mf) == sorted(f"{m}_{B}" for m in ("rnd-s0", "rnd-s1", "rnd-s2", "cnt", "cmt", "ent", "div", "cmt-div", "div-cmt", "obj-cmt"))
    for name, meta in mf.items():
        raw = (ws / "selections" / f"{name}.txt").read_bytes()
        sel = raw.decode().split("\n")
        assert len(sel) == len(set(sel)) == B == meta["n"] and set(sel) <= ids, name
        assert hashlib.sha256("\n".join(sel).encode()).hexdigest() == meta["sha256"], name
        assert b"\r" not in raw
    st = pd.read_csv(ws / "selections" / "stats.csv")
    assert len(st) == len(mf) and (st.n_images == B).all()
    # the committee-based lists carry more disagreement than a random list
    s = st.set_index("list").mean_s_cmt
    assert s[f"cmt_{B}"] > s[f"rnd-s0_{B}"]
    assert states(client, pid)["select"]["state"] == "done"
    # the sidebar unlocks Selection, Review and Labeling from the project stage
    assert P.get(pid)["stage"] == "active" and P.get(pid)["round"] == 1


@needs_ml
def test_select_never_puts_near_duplicates_together(client, tmp_path, fake_predict, fake_embed):
    pid = embedded_project(client, tmp_path, 100)
    ws = P.workspace_for(pid).root
    ids = (ws / "splits" / "U.txt").read_text().split()
    pairs = pd.DataFrame({"image_a": ids[0:20:2], "image_b": ids[1:20:2], "hamming": [1] * 10})  # ten near-duplicate pairs inside the pool
    pairs.to_parquet(ws / "near_duplicates.parquet", index=False)
    assert select(client, pid, 25).status_code == 200
    mf = json.loads((ws / "selections" / "manifest.json").read_text())["lists"]
    for name in mf:
        sel = set((ws / "selections" / f"{name}.txt").read_text().split())
        assert not any(a in sel and b in sel for a, b in zip(pairs.image_a, pairs.image_b)), name


@needs_ml
def test_select_again_replaces_the_lists_and_a_new_budget_makes_it_stale(client, tmp_path, fake_predict, fake_embed):
    pid = embedded_project(client, tmp_path, 60)
    ws = P.workspace_for(pid).root
    select(client, pid, 10)
    assert states(client, pid)["select"]["state"] == "done"
    select(client, pid, 14)  # different budget: the old lists are replaced, not mixed in
    mf = json.loads((ws / "selections" / "manifest.json").read_text())["lists"]
    assert all(n.endswith("_14") for n in mf) and not list((ws / "selections").glob("*_10.txt"))
    assert states(client, pid)["select"]["state"] == "done"
    PL.P.STATE  # noqa: B018  (the project card keeps the budget the lists were built with)
    assert P.get(pid)["select"]["budget"] == 14


@needs_ml
def test_lists_are_locked_once_labels_depend_on_them(client, tmp_path, fake_predict, fake_embed):
    pid = embedded_project(client, tmp_path, 60)
    ws = P.workspace_for(pid).root
    select(client, pid, 10)
    (ws / "labels").mkdir()
    (ws / "labels" / "labels.parquet").write_bytes(b"")  # what an import writes: imported labels lock the lists, an upload waiting in labels/incoming does not
    r = select(client, pid, 10)
    assert r.status_code == 409 and "locked" in r.json()["detail"][0]
    assert (ws / "selections" / "manifest.json").exists()


@needs_ml
def test_select_and_review_pages_for_a_folder_project(client, tmp_path, fake_predict, fake_embed):
    pid = embedded_project(client, tmp_path, 80)
    ws = P.workspace_for(pid).root
    select(client, pid, 12)
    client.post(f"/api/projects/{pid}/open")
    m = client.get("/api/methods?budget=10000").json()  # a budget that does not exist falls back to the one built
    assert m["project"] and m["budget"] == 12 and m["budgets"] == [12] and m["budget_curve"] == []
    assert {r["id"] for r in m["methods"]} >= {"rnd", "cnt", "cmt", "ent", "div", "cmt-div", "div-cmt", "obj-cmt"}
    assert all(r["map"] is None and r["boxes"] > 0 for r in m["methods"])
    f = client.post("/api/selection/forecast", json={"method": "cmt-div", "budget": 12, "price": 100}).json()
    assert f["available"] and f["cost"] == f["boxes"] * 100 and f["list"] == "cmt-div_12" and len(f["sha"]) == 12
    assert client.post("/api/selection/forecast", json={"method": "cmt", "budget": 99}).json() == {"available": False}
    r = client.get("/api/review?list=obj-cmt_12&size=5").json()
    assert r["total"] == 12 and r["project"] and len(r["images"]) == 5 and r["coverage"] is None
    for im in r["images"]:
        for x, y, w, h, _ in im["boxes"]:
            assert -1 <= x <= 101 and -1 <= y <= 101 and w > 0 and h > 0
        assert client.get(f"/api/image/{im['id']}?w=200").status_code == 200
    # an unknown list name falls back to the object-coverage list instead of failing
    assert client.get("/api/review?list=obj-cmt_10000").json()["list"] == "obj-cmt_12"
    # removing an image from the reviewed list is kept on disk
    iid = r["images"][0]["id"]
    assert client.post(f"/api/review/{iid}/toggle").json() == {"removed": 1, "is_removed": True}
    assert json.loads((ws / "selections" / "removed.json").read_text()) == [iid]
    assert client.get("/api/review?list=obj-cmt_12").json()["removed"] == 1
    assert client.post("/api/review/not-an-image/toggle").status_code == 404
    assert client.post(f"/api/review/{iid}/toggle").json() == {"removed": 0, "is_removed": False}


def test_budget_page_is_409_before_selection(client, tmp_path, fake_predict, fake_embed):
    pid = embedded_project(client, tmp_path, 40)
    client.post(f"/api/projects/{pid}/open")
    r = client.get("/api/methods")
    assert r.status_code == 409 and r.json()["code"] == "no_data"


def test_box_conversion_to_the_picture_shown(client, tmp_path):
    """A 640x480 picture is scaled by 1.5 into the frame and padded left and right; a frame box maps back to percentages of the original."""
    pid = make_project(client, tmp_path, 12)
    client.post(f"/api/projects/{pid}/open")
    im = A.R.images()
    row = im[(im.w != 1280) | (im.h != 720)].iloc[0]
    iid = row.name
    s, px, py = row.scale, row.pad_x, row.pad_y
    x1, y1, x2, y2 = px + 60.0, py + 40.0, px + 260.0, py + 300.0
    got = A._to_view(iid, x1, y1, x2, y2)
    want = [((x1 - px) / s) / row.w * 100, ((y1 - py) / s) / row.h * 100, ((x2 - x1) / s) / row.w * 100, ((y2 - y1) / s) / row.h * 100]
    assert np.allclose(got, want)
    # a box that reaches into the grey padding is cut at the picture's edge
    edge = A._to_view(iid, 0.0, py + 10.0, px + 100.0, py + 60.0)
    assert edge[0] == 0.0 and 0 < edge[2] <= 100


def test_real_dinov2_embeddings_on_a_tiny_project(client, tmp_path, fake_predict):
    """The real DINOv2 stage on synthetic pictures; skipped when the venv or the cached weights are absent."""
    py = REPO / ".venvs" / "torchvision" / "Scripts" / "python.exe"
    hub = Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "dinov2_vits14_pretrain.pth"
    if not py.exists() or not hub.exists():
        pytest.skip("torchvision venv or DINOv2 weights missing")
    pid = scored_project(client, tmp_path, 20)
    assert run(client, pid, "embed").status_code == 200
    s = wait_stage(client, pid, "embed", ("done", "failed"), timeout=300)
    assert s["state"] == "done", s["job"]
    ws = P.workspace_for(pid).root
    ids = (ws / "splits" / "U.txt").read_text().split()
    e = np.load(ws / "embeddings" / "U_dinov2_vits14.npy")
    assert e.shape == (len(ids), 384) and e.dtype == np.float16
    assert np.allclose(np.linalg.norm(e.astype(np.float32), axis=1), 1, atol=0.01)
    assert (ws / "embeddings" / "U_dinov2_vits14.npy.ids.txt").read_text().split("\n") == ids
    oe = np.load(ws / "embeddings" / "U_objects_dinov2_vits14.npy")
    keys = pd.read_parquet(ws / "embeddings" / "U_objects_dinov2_vits14.npy.keys.parquet")
    assert len(oe) == len(keys) and len(keys) > 0 and s["job"]["metrics"]["n_objects"] == len(keys)
