"""M1 layer 2: the folder-project API (create, import in the background, pool page, folder browser)."""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import app as A
import projects as P
import real as R

from test_m1_ingest import make_source, pattern, save


@pytest.fixture(autouse=True)
def registry(tmp_path):
    P.configure(tmp_path / "ws")
    yield
    P.configure(tmp_path / "ws-after")


@pytest.fixture
def client():
    return TestClient(A.app)


def body(src: Path, **kw):
    b = {"name": "Street test", "domain": "dashcam", "source": {"kind": "folder", "uri": str(src), "recursive": True},
         "classes": ["car", "person"], "round_budget": 2500, "first_round": "random", "test_frac": 0.15, "val_frac": 0.05}
    b.update(kw)
    return b


def wait_done(client, pid, timeout=60):
    t = time.time()
    while time.time() - t < timeout:
        st = client.get(f"/api/projects/{pid}/ingest").json()
        if st["state"] in ("done", "error"):
            return st
        time.sleep(0.1)
    raise AssertionError("ingest did not finish")


def test_folder_project_full_flow(client, tmp_path):
    src = make_source(tmp_path / "src", 30)
    r = client.post("/api/projects", json=body(src))
    assert r.status_code == 200, r.text
    p = r.json()["project"]
    assert p["kind"] == "workspace" and p["source"]["uri"] == str(src.resolve())
    st = wait_done(client, p["id"])
    assert st["state"] == "done" and st["summary"]["counts"]["U"] + st["summary"]["counts"]["V"] + st["summary"]["counts"]["T"] == 30
    # the project card moved on and was saved
    listing = client.get("/api/projects").json()
    card = next(x for x in listing["projects"] if x["id"] == p["id"])
    assert card["stage"] == "scoring" and card["stats"]["pool_total"] == 30 and card["test_set"] == st["summary"]["counts"]["T"]
    assert card["stats"]["available"] == st["summary"]["counts"]["U"] and "error" not in card
    saved = json.loads((P.WORKSPACES / p["workspace"] / P.PROJECT_FILE).read_text(encoding="utf-8"))  # kept in the project's own folder
    assert saved["stage"] == "scoring" and saved["schema_version"] == P.PROJECT_SCHEMA
    # pool page
    pool = client.get("/api/pool").json()
    assert pool["kind"] == "workspace" and pool["summary"]["pool"] == st["summary"]["counts"]["U"] and pool["info"]["needs_letterbox"] == 22
    assert len(pool["images"]) <= 12 and {"id", "status", "night", "tod"} <= set(pool["images"][0])
    assert client.get("/api/pool?filter=rain").json()["total"] == 0
    # an image of the pool is served; one from another project is not
    iid = pool["images"][0]["id"]
    img = client.get(f"/api/image/{iid}?w=120")
    assert img.status_code == 200 and img.headers["content-type"] == "image/jpeg"
    client.post("/api/projects/bdd/open")
    assert client.get(f"/api/image/{iid}?w=120").status_code in (404, 409)  # 409 where the BDD demo has no data on this computer
    client.post(f"/api/projects/{p['id']}/open")
    assert client.get(f"/api/image/{iid}?w=120").status_code == 200


def test_validation_errors(client, tmp_path):
    empty = tmp_path / "empty"; empty.mkdir()
    assert client.post("/api/projects", json=body(empty)).status_code == 422
    assert client.post("/api/projects", json=body(tmp_path / "missing")).status_code == 422
    src = make_source(tmp_path / "src", 4)
    assert client.post("/api/projects", json=body(src, test_frac=0.5)).status_code == 422
    assert client.post("/api/projects", json=body(src, val_frac=0.5)).status_code == 422
    assert client.post("/api/projects", json=body(src, name="ab")).status_code == 422
    assert client.post("/api/projects", json=body(src, classes=[])).status_code == 422
    assert [p["id"] for p in client.get("/api/projects").json()["projects"] if p["kind"] == "workspace"] == []  # nothing half-created


def test_unreadable_source_reports_error_and_can_retry(client, tmp_path):
    src = tmp_path / "src"; src.mkdir()
    (src / "a.jpg").write_bytes(b"junk")
    pid = client.post("/api/projects", json=body(src)).json()["project"]["id"]
    st = wait_done(client, pid)
    assert st["state"] == "error" and "no readable" in st["message"]
    card = next(x for x in client.get("/api/projects").json()["projects"] if x["id"] == pid)
    assert card["stage"] == "preparing" and "no readable" in card["error"]
    save(src / "good.png", pattern(1))
    (src / "a.jpg").unlink()
    assert client.post(f"/api/projects/{pid}/ingest").status_code == 200
    assert wait_done(client, pid)["state"] == "done"
    card = next(x for x in client.get("/api/projects").json()["projects"] if x["id"] == pid)
    assert card["stage"] == "scoring" and "error" not in card


def test_reingest_refused_after_scoring(client, tmp_path):
    src = make_source(tmp_path / "src", 8)
    pid = client.post("/api/projects", json=body(src)).json()["project"]["id"]
    wait_done(client, pid)
    ws = P.WORKSPACES / pid
    (ws / "scores").mkdir(); (ws / "scores" / "U_scores_ws.parquet").write_bytes(b"x")
    assert client.post(f"/api/projects/{pid}/ingest").status_code == 200
    st = wait_done(client, pid)
    assert st["state"] == "error" and "re-ingest" in st["message"]
    assert (ws / "splits" / "U.txt").exists()  # the earlier result is untouched


def test_restart_marks_running_import_as_interrupted(client, tmp_path):
    src = make_source(tmp_path / "src", 4)
    pid = client.post("/api/projects", json=body(src)).json()["project"]["id"]
    wait_done(client, pid)
    import jobs as JB
    jd = P.WORKSPACES / pid / "jobs"
    last = JB.list_jobs(jd)[0]
    last.update(state="running")
    JB._atomic_write(jd / f"{last['id']}.json", last)  # as if the server died mid-import
    P.load()  # what a restart does
    st = client.get(f"/api/projects/{pid}/ingest").json()
    assert st["state"] == "error" and "restarted" in st["message"]
    assert "interrupted" in P.get(pid)["error"]


def test_other_project_kinds_have_no_import_endpoint(client):
    assert client.get("/api/projects/bdd/ingest").status_code == 404
    assert client.post("/api/projects/bdd/ingest").status_code == 409
    assert client.get("/api/projects/nope/ingest").status_code == 404


def test_fs_list(client, tmp_path):
    (tmp_path / "a").mkdir(); (tmp_path / "B").mkdir(); (tmp_path / ".hid").mkdir(); (tmp_path / "$sys").mkdir()
    save(tmp_path / "x.jpg", pattern(1)); (tmp_path / "t.txt").write_text("x")
    j = client.get("/api/fs/list", params={"path": str(tmp_path)}).json()
    assert [d["name"] for d in j["dirs"]] == ["a", "B"] and j["images"] == 1 and j["parent"] == str(tmp_path.parent)
    top = client.get("/api/fs/list").json()
    assert top["path"] == "" and top["dirs"]
    assert client.get("/api/fs/list", params={"path": str(tmp_path / "x.jpg")}).status_code == 404  # a file, not a folder
    assert client.get("/api/fs/list", params={"path": str(tmp_path / "nope")}).status_code == 404


def test_pages_that_need_later_stages_answer_409(client, tmp_path):
    src = make_source(tmp_path / "src", 6)
    pid = client.post("/api/projects", json=body(src)).json()["project"]["id"]
    wait_done(client, pid)
    for u in ("/api/committee", "/api/methods?budget=10", "/api/labeling", "/api/evaluate?method=rnd"):
        assert client.get(u).status_code == 409, u
    # The Overview is the exception: right after the import it says what to do next instead of refusing.
    r = client.get("/api/project")
    assert r.status_code == 200 and r.json()["next"]["key"] == "score"


def test_two_folder_projects_stay_apart(client, tmp_path):
    a = client.post("/api/projects", json=body(make_source(tmp_path / "sa", 10), name="Project A")).json()["project"]["id"]
    wait_done(client, a)
    b = client.post("/api/projects", json=body(make_source(tmp_path / "sb", 16), name="Project B")).json()["project"]["id"]
    wait_done(client, b)
    client.post(f"/api/projects/{a}/open")
    na = client.get("/api/pool").json()["summary"]
    client.post(f"/api/projects/{b}/open")
    nb = client.get("/api/pool").json()["summary"]
    client.post(f"/api/projects/{a}/open")
    assert client.get("/api/pool").json()["summary"] == na and na != nb
    assert na["pool"] + na["val"] + na["test"] == 10 and nb["pool"] + nb["val"] + nb["test"] == 16
