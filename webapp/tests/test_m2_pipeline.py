"""M2 layer 2: stage states, dependencies, staleness, cancel and logs through the API, with fake stages next to the real import."""
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app as A
import jobs as JB
import pipeline as PL
import projects as P

from test_m1_api import body, make_source, wait_done


@pytest.fixture(autouse=True)
def registry(tmp_path):
    P.configure(tmp_path / "ws")
    yield
    P.configure(tmp_path / "ws-after")


@pytest.fixture
def client():
    return TestClient(A.app)


@pytest.fixture
def fake_stages(monkeypatch):
    """Two stages after the import: `slow` (writes its output after a pause) and `quick` (needs slow)."""
    def build(code):
        return lambda p, ws, params: {"argv": [sys.executable, "-c", code.replace("WS", repr(str(ws)))], "cwd": ws}
    slow = PL.Stage("slow", "Slow", "x", needs=("ingest",), build=build(
        "import time,pathlib\nfor i in range(1,6):\n print(f'@@progress {i} 5 working',flush=True); time.sleep(0.3)\npathlib.Path(WS,'slow.out').write_text('ok')"),
        outputs=lambda ws: [ws / "slow.out"], fingerprint=lambda p, ws: str((ws / "splits" / "U.txt").stat().st_size))
    quick = PL.Stage("quick", "Quick", "x", needs=("slow",), build=build("import pathlib\npathlib.Path(WS,'quick.out').write_text('ok')"), outputs=lambda ws: [ws / "quick.out"])
    liar = PL.Stage("liar", "Liar", "x", needs=("ingest",), build=build("print('done, honest')"), outputs=lambda ws: [ws / "never.out"])
    bad = PL.Stage("bad", "Bad", "x", needs=("ingest",), build=build("import sys\nprint('error: no GPU here',file=sys.stderr)\nsys.exit(4)"))
    stages = dict(PL.STAGES)
    stages.update(slow=slow, quick=quick, liar=liar, bad=bad)
    monkeypatch.setattr(PL, "STAGES", stages)
    return stages


def make_project(client, tmp_path, n=10, name="Pipe test"):
    pid = client.post("/api/projects", json=body(make_source(tmp_path / "src", n), name=name)).json()["project"]["id"]
    wait_done(client, pid)
    return pid


def states(client, pid):
    return {s["key"]: s for s in client.get(f"/api/projects/{pid}/stages").json()["stages"]}


def wait_stage(client, pid, key, want, timeout=40):
    t = time.time()
    while time.time() - t < timeout:
        s = states(client, pid)[key]
        if s["state"] in want:
            return s
        time.sleep(0.1)
    s = states(client, pid)[key]
    raise AssertionError(f"{key} is {s['state']}: {s['why']} {s['job']}")


def run(client, pid, key):
    return client.post(f"/api/projects/{pid}/stages/{key}/run", json={})


def test_stage_list_shows_the_whole_flow_with_reasons(client, tmp_path):
    pid = make_project(client, tmp_path)
    s = states(client, pid)
    assert list(s) == ["ingest", "committee", "score", "embed", "select", "labels", "train", "evaluate"]
    assert s["ingest"]["state"] == "done" and s["ingest"]["job"]["state"] == "done" and s["ingest"]["can_run"]
    assert s["committee"]["state"] == "ready" and s["committee"]["can_run"] and s["committee"]["where"] == "GPU"
    assert s["score"]["state"] == "locked" and "Committee predicts" in s["score"]["why"] and not s["score"]["can_run"]
    assert s["embed"]["state"] == "locked" and s["select"]["state"] == "locked" and s["labels"]["state"] == "locked"
    for k in ("train", "evaluate"):
        assert s[k]["state"] == "locked" and s[k]["can_run"] is False
    assert run(client, pid, "embed").status_code == 409  # locked: not scored yet
    assert run(client, pid, "train").status_code == 409  # locked: no labels yet
    assert run(client, pid, "score").status_code == 409  # locked: predictions missing
    assert run(client, pid, "nope").status_code == 404


def test_ingest_can_be_rerun_and_history_lists_jobs(client, tmp_path):
    pid = make_project(client, tmp_path)
    assert run(client, pid, "ingest").status_code == 200
    wait_done(client, pid)
    hist = client.get(f"/api/projects/{pid}/stages").json()["history"]
    assert len(hist) == 2 and all(h["stage"] == "ingest" and h["state"] == "done" for h in hist)


def test_dependencies_lock_and_unlock(client, tmp_path, fake_stages):
    pid = make_project(client, tmp_path)
    s = states(client, pid)
    assert s["slow"]["state"] == "ready" and s["slow"]["can_run"]
    assert s["quick"]["state"] == "locked" and "Slow" in s["quick"]["why"] and not s["quick"]["can_run"]
    assert run(client, pid, "quick").status_code == 409
    assert run(client, pid, "slow").status_code == 200
    wait_stage(client, pid, "slow", ("done",))
    assert states(client, pid)["quick"]["state"] == "ready"
    assert run(client, pid, "quick").status_code == 200
    assert wait_stage(client, pid, "quick", ("done",))["job"]["state"] == "done"


def test_progress_log_and_double_run(client, tmp_path, fake_stages):
    pid = make_project(client, tmp_path)
    j = run(client, pid, "slow").json()
    assert j["state"] in ("queued", "running")
    assert run(client, pid, "slow").status_code == 409  # already queued or running
    t = time.time()
    while time.time() - t < 20:
        got = client.get(f"/api/jobs/{j['id']}?tail=20").json()
        if got["state"] == "running" and got["progress"]["done"] >= 2:
            break
        time.sleep(0.1)
    assert got["progress"]["total"] == 5 and got["progress"]["message"] == "working" and any("@@progress" in l for l in got["log"])
    wait_stage(client, pid, "slow", ("done",))
    assert client.get(f"/api/jobs/{j['id']}").json()["state"] == "done" and "log" not in client.get(f"/api/jobs/{j['id']}").json()


def test_cancel_through_the_api(client, tmp_path, fake_stages):
    pid = make_project(client, tmp_path)
    j = run(client, pid, "slow").json()
    wait_stage(client, pid, "slow", ("running",))
    r = client.post(f"/api/jobs/{j['id']}/cancel")
    assert r.status_code == 200
    s = wait_stage(client, pid, "slow", ("cancelled",))
    assert s["can_run"] and not (P.WORKSPACES / pid / "slow.out").exists()  # no half-finished output counted
    assert client.post(f"/api/jobs/{j['id']}/cancel").status_code == 409  # already over
    assert client.post("/api/jobs/20260101-000000-abcd/cancel").status_code == 404
    assert run(client, pid, "slow").status_code == 200  # can start again
    wait_stage(client, pid, "slow", ("done",))


def test_a_stage_that_does_not_deliver_its_output_fails(client, tmp_path, fake_stages):
    pid = make_project(client, tmp_path)
    run(client, pid, "liar")
    s = wait_stage(client, pid, "liar", ("failed",))
    assert "never.out" in s["why"]
    assert next(x for x in client.get("/api/projects").json()["projects"] if x["id"] == pid)["error"].startswith("finished but did not produce")


def test_failed_stage_reports_the_scripts_error_and_the_project_card(client, tmp_path, fake_stages):
    pid = make_project(client, tmp_path)
    run(client, pid, "bad")
    s = wait_stage(client, pid, "bad", ("failed",))
    assert s["why"] == "no GPU here" and s["can_run"]
    card = next(x for x in client.get("/api/projects").json()["projects"] if x["id"] == pid)
    assert card["error"] == "no GPU here"
    run(client, pid, "slow")  # a new start clears the old message
    assert "error" not in next(x for x in client.get("/api/projects").json()["projects"] if x["id"] == pid)


def test_stage_becomes_stale_when_its_input_changes(client, tmp_path, fake_stages):
    pid = make_project(client, tmp_path)
    run(client, pid, "slow"); wait_stage(client, pid, "slow", ("done",))
    run(client, pid, "quick"); wait_stage(client, pid, "quick", ("done",))
    u = P.WORKSPACES / pid / "splits" / "U.txt"
    u.write_text(u.read_text() + "extra\n")  # the pool changed under slow's feet
    s = states(client, pid)
    assert s["slow"]["state"] == "stale" and "inputs changed" in s["slow"]["why"]
    assert s["quick"]["state"] == "stale" and "earlier stage" in s["quick"]["why"]  # staleness travels downstream
    assert s["slow"]["can_run"]


def test_missing_output_means_not_done(client, tmp_path, fake_stages):
    pid = make_project(client, tmp_path)
    run(client, pid, "slow"); wait_stage(client, pid, "slow", ("done",))
    (P.WORKSPACES / pid / "slow.out").unlink()
    assert states(client, pid)["slow"]["state"] == "ready"


def test_queue_runs_stages_of_two_projects_one_at_a_time(client, tmp_path, fake_stages):
    a = make_project(client, tmp_path / "a", name="Project A")
    b = make_project(client, tmp_path / "b", name="Project B")
    ja = run(client, a, "slow").json()
    jb = run(client, b, "slow").json()
    assert jb["position"] in (1, 2) and jb["state"] == "queued"
    sb = states(client, b)["slow"]
    assert sb["state"] == "queued" and sb["job"]["position"] in (1, 2)
    wait_stage(client, a, "slow", ("done",)); wait_stage(client, b, "slow", ("done",))
    fa, fb = (JB.read_job(PL.jobs_dir(P.get(x)), j["id"]) for x, j in ((a, ja), (b, jb)))
    assert fa["finished_at"] <= fb["started_at"]


def test_archived_project_cannot_run(client, tmp_path, fake_stages):
    pid = make_project(client, tmp_path)
    client.post(f"/api/projects/{pid}/update", json={"archived": True})
    assert run(client, pid, "slow").status_code == 409


def test_projects_without_pipeline(client):
    assert client.get("/api/projects/bdd/stages").status_code == 404
    assert run(client, "bdd", "ingest").status_code == 409
    assert client.get("/api/jobs/not-an-id").status_code == 404
    r = client.get("/api/jobs/..%2F..%2Fregistry")  # never the registry file: an unknown API address is a plain 404
    assert r.status_code == 404 and "projects" not in r.text


def test_restart_while_a_stage_runs(client, tmp_path, fake_stages):
    pid = make_project(client, tmp_path)
    j = run(client, pid, "slow").json()
    wait_stage(client, pid, "slow", ("running",))
    client.post(f"/api/jobs/{j['id']}/cancel")  # stand-in for the server dying: the record below is rewritten as if it never finished
    wait_stage(client, pid, "slow", ("cancelled",))
    jd = PL.jobs_dir(P.get(pid))
    rec = JB.read_job(jd, j["id"]); rec.update(state="running", finished_at=None, pid=None)
    JB._atomic_write(jd / f"{j['id']}.json", rec)
    P.load(); PL.recover_all()
    s = states(client, pid)["slow"]
    assert s["state"] == "interrupted" and "restarted" in s["why"] and s["can_run"]
