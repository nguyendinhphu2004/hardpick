"""Run pipeline canvas: facts on each node, live log reading, and the run-everything chain."""
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app as A
import jobs as JB
import pipeline as PL
import projects as P

from test_m2_pipeline import make_project, states, wait_stage
from test_m3_committee import fake_predict  # noqa: F401  (fixture)
from test_m4_select import fake_embed, registry  # noqa: F401  (fixtures)
from conftest import needs_ml  # noqa: E402


@pytest.fixture
def client():
    return TestClient(A.app)


def wait_chain(client, pid, timeout=300):
    end = time.time() + timeout
    while time.time() < end:
        c = client.get(f"/api/projects/{pid}/stages").json()["chain"]
        if c and not c["active"]:
            return c
        time.sleep(0.4)
    raise AssertionError("chain did not finish")


def test_log_since_reads_only_new_complete_lines(tmp_path):
    f = tmp_path / "20260101-000000-0000.log"
    f.write_bytes(b"one\ntwo\nthr")
    lines, off = JB.log_since(tmp_path, f.stem, 0)
    assert lines == ["one", "two"] and off == 8  # the half line waits
    with f.open("ab") as h:
        h.write(b"ee\nfour\n")
    lines, off2 = JB.log_since(tmp_path, f.stem, off)
    assert lines == ["three", "four"] and off2 == f.stat().st_size
    assert JB.log_since(tmp_path, f.stem, off2) == ([], off2)
    f.write_bytes(b"new\n")  # replaced by a shorter log: start over
    assert JB.log_since(tmp_path, f.stem, off2)[0] == ["new"]
    assert JB.log_since(tmp_path, "20260101-000000-0001", 0) == ([], 0)


@needs_ml
def test_chain_runs_everything_up_to_select_and_reports_node_facts(client, tmp_path, fake_predict, fake_embed):
    pid = make_project(client, tmp_path, 100)
    s0 = states(client, pid)
    assert s0["ingest"]["facts"] and s0["ingest"]["env"]
    assert s0["score"]["facts"] == []  # nothing produced yet
    r = client.post(f"/api/projects/{pid}/chain/run", json={"until": "select"})
    assert r.status_code == 200 and r.json()["plan"][0] == "committee" and r.json()["plan"][-1] == "select"
    assert client.post(f"/api/projects/{pid}/chain/run", json={"until": "select"}).status_code == 409  # one run at a time
    c = wait_chain(client, pid)
    assert c["reason"] is None and c["done"] == r.json()["plan"]
    s = states(client, pid)
    assert all(s[k]["state"] == "done" for k in ("score", "embed", "select"))
    assert dict(s["score"]["facts"])["Pictures scored"] and dict(s["select"]["facts"])["Images to label"].startswith("15 of")
    assert P.get(pid)["stage"] == "active"
    again = client.post(f"/api/projects/{pid}/chain/run", json={"until": "select"})
    assert again.status_code == 409 and "up to date" in again.json()["detail"][0]
    assert client.post(f"/api/projects/{pid}/chain/run", json={"until": "labels"}).status_code == 409
    assert client.post(f"/api/projects/{pid}/chain/run", json={"until": "nope"}).status_code == 409


def test_chain_stops_at_the_first_failure_and_says_why(client, tmp_path, fake_predict, monkeypatch):
    pid = make_project(client, tmp_path, 40)
    stages = dict(PL.STAGES)

    def boom(p, ws, params):
        import sys
        return {"argv": [sys.executable, "-c", "import sys; print('boom happened'); sys.exit(3)"], "cwd": ws}
    stages["score"] = PL.Stage(**{**stages["score"].__dict__, "build": boom, "on_done": None})
    monkeypatch.setattr(PL, "STAGES", stages)
    assert client.post(f"/api/projects/{pid}/chain/run", json={"until": "select"}).status_code == 200
    c = wait_chain(client, pid)
    assert "Score images" in c["reason"] and "failed" in c["reason"]
    s = states(client, pid)
    assert s["score"]["state"] == "failed" and s["embed"]["state"] == "locked"
    jid = s["score"]["job"]["id"]
    log = client.get(f"/api/jobs/{jid}/log?offset=0").json()
    assert any("boom happened" in l for l in log["lines"]) and log["state"] == "failed"
    assert client.get("/api/jobs/20200101-000000-0000/log").status_code == 404


def test_chain_can_be_stopped(client, tmp_path, fake_predict, monkeypatch):
    pid = make_project(client, tmp_path, 40)
    stages = dict(PL.STAGES)

    def slow(p, ws, params):
        import sys
        return {"argv": [sys.executable, "-c", "import time; print('working', flush=True); time.sleep(60)"], "cwd": ws}
    stages["score"] = PL.Stage(**{**stages["score"].__dict__, "build": slow, "on_done": None})
    monkeypatch.setattr(PL, "STAGES", stages)
    assert client.post(f"/api/projects/{pid}/chain/run", json={"until": "select"}).status_code == 200
    wait_stage(client, pid, "score", ("running",), timeout=60)
    assert client.post(f"/api/projects/{pid}/chain/cancel").status_code == 200
    c = wait_chain(client, pid, 60)
    assert c["reason"] == "Stopped by you."
    assert states(client, pid)["score"]["state"] == "cancelled"
