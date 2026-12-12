"""M3: the committee stage (three members as one run), score on a folder project, and the Committee page data for it."""
import os
import sys
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import app as A
import pipeline as PL
import projects as P

from fakecache import fake_cache
from test_m1_api import body, make_source
from test_m2_pipeline import make_project, run, states, wait_stage

REPO = Path(__file__).resolve().parents[2]
MEMBERS = ["c1_frcnn", "c2_yolox", "c3_dfine"]


@pytest.fixture(autouse=True)
def registry(tmp_path):
    P.configure(tmp_path / "ws")
    yield
    P.configure(tmp_path / "ws-after")


@pytest.fixture
def client():
    return TestClient(A.app)


@pytest.fixture
def fake_predict(monkeypatch):
    """The committee run uses stand-in members that write a synthetic cache into their staging folder (the real members are covered
    by the GPU test below). A member fails while a file `fail_<member>` exists in the workspace."""
    def argv(member, venv, ws):
        code = ("import sys, pathlib; sys.path.insert(0, %r); import fakecache as T; ws = pathlib.Path(%r)\n"
                "if (ws / 'fail_%s').exists(): print('error: stand-in failure'); sys.exit(5)\n"
                "ids = T.fake_cache(ws, %r, %d, out=pathlib.Path(r'{out}')); print(f'predicted {len(ids)}/{len(ids)} images')") % (
            str(Path(__file__).parent), str(ws), member, member, MEMBERS.index(member))
        return [sys.executable, "-c", code]
    monkeypatch.setattr(PL, "_member_argv", argv)


def run_predicts(client, pid, want="done", **params):
    """Run the whole committee (the only way it runs)."""
    r = client.post(f"/api/projects/{pid}/stages/committee/run", json={"params": params})
    assert r.status_code == 200, r.text
    s = wait_stage(client, pid, "committee", ("done", "failed"), timeout=120)
    assert s["state"] == want, s["job"]
    return s


def sig(ws):
    return {m: (ws / "cache" / m / "U_orig_ws.parquet").stat().st_mtime_ns for m in MEMBERS}


def test_the_committee_is_one_stage_and_no_member_runs_alone(client, tmp_path):
    pid = make_project(client, tmp_path, 12)
    s = states(client, pid)
    assert "committee" in s and not [k for k in s if k.startswith("predict_")]
    assert s["committee"]["state"] == "ready" and s["committee"]["can_run"] and s["committee"]["where"] == "GPU"
    assert [m["key"] for m in s["committee"]["options"]["committee"]["members"]] == MEMBERS
    assert s["score"]["state"] == "locked" and "Committee predicts" in s["score"]["why"]
    for m in MEMBERS:
        assert run(client, pid, f"predict_{m}").status_code == 404


def test_a_failed_run_keeps_the_live_committee_and_resume_keeps_what_it_finished(client, tmp_path, fake_predict):
    pid = make_project(client, tmp_path, 20)
    ws = P.workspace_for(pid).root
    run_predicts(client, pid)
    info = PL.committee_info(ws)
    assert info and set(info["members"]) == set(MEMBERS) and not info["migrated"] and not (ws / "cache" / "_next").exists()
    assert run(client, pid, "score").status_code == 200
    assert wait_stage(client, pid, "score", ("done", "failed"), timeout=120)["state"] == "done"
    before, live = sig(ws), (ws / "cache" / "committee.json").read_text()
    # run again; the second member fails: the first one is staged, nothing live changes, the score stays valid
    (ws / "fail_c2_yolox").write_text("x")
    s = run_predicts(client, pid, want="failed", fresh=True)
    assert "YOLOX-m failed" in s["why"]
    assert sig(ws) == before and (ws / "cache" / "committee.json").read_text() == live
    st = states(client, pid)
    assert st["score"]["state"] == "done" and st["embed"]["state"] == "ready"
    c = st["committee"]["options"]["committee"]
    assert c["kept"] == ["c1_frcnn"] and [m["state"] for m in c["members"]] == ["kept", "waiting", "waiting"]
    # resume: the finished member is kept (same run), the other two run, then all three go live together
    (ws / "fail_c2_yolox").unlink()
    s = run_predicts(client, pid)
    info = PL.committee_info(ws)
    assert info["members"]["c1_frcnn"].get("kept") and not info["members"]["c2_yolox"].get("kept")
    assert all(sig(ws)[m] != before[m] for m in MEMBERS)  # all three replaced, together
    assert states(client, pid)["score"]["state"] == "stale"
    log = client.get(f"/api/jobs/{s['job']['id']}/log").json()["lines"]
    assert any("kept, it finished earlier in this same committee run" in ln for ln in log)


def test_start_over_runs_all_three_again(client, tmp_path, fake_predict):
    pid = make_project(client, tmp_path, 12)
    ws = P.workspace_for(pid).root
    (ws / "fail_c3_dfine").write_text("x")
    run_predicts(client, pid, want="failed")
    assert states(client, pid)["committee"]["options"]["committee"]["kept"] == ["c1_frcnn", "c2_yolox"]
    (ws / "fail_c3_dfine").unlink()
    run_predicts(client, pid, fresh=True)
    assert not any(v.get("kept") for v in PL.committee_info(ws)["members"].values())


def test_an_old_workspace_with_three_member_jobs_becomes_one_committee_run(client, tmp_path):
    import jobs as J
    pid = make_project(client, tmp_path, 15)
    ws = P.workspace_for(pid).root
    u = PL._u_hash(ws)
    for k, m in enumerate(MEMBERS):
        fake_cache(ws, m, k)
        jid = J.new_id()
        J._atomic_write(ws / "jobs" / f"{jid}.json", {"id": jid, "project": pid, "stage": f"predict_{m}", "params": {}, "state": "done", "input_fp": u,
                                                      "queued_at": 1.0, "started_at": 1.0, "finished_at": 2.0, "metrics": {"img_per_s": 3.0}})
    # a score that ran on these caches before the change: it must stay done
    (ws / "scores").mkdir(exist_ok=True)
    for f in ("U_scores_ws.parquet", "U_objects_ws.parquet", "count_matching_ws.json"):
        (ws / "scores" / f).write_text("x")
    jid = J.new_id()
    J._atomic_write(ws / "jobs" / f"{jid}.json", {"id": jid, "project": pid, "stage": "score", "params": {}, "state": "done",
                                                  "input_fp": PL._score_fp(P.get(pid), ws), "queued_at": 3.0, "started_at": 3.0, "finished_at": 4.0})
    s = states(client, pid)
    assert s["committee"]["state"] == "done" and s["score"]["state"] == "done"
    info = PL.committee_info(ws)
    assert info["migrated"] and info["members"]["c2_yolox"]["img_per_s"] == 3.0
    assert len([j for j in J.list_jobs(ws / "jobs", "committee")]) == 1
    states(client, pid)  # only once
    assert len([j for j in J.list_jobs(ws / "jobs", "committee")]) == 1


def test_an_old_workspace_with_a_partial_member_run_is_not_called_a_committee(client, tmp_path):
    import jobs as J
    pid = make_project(client, tmp_path, 12)
    ws = P.workspace_for(pid).root
    for k, m in enumerate(MEMBERS):
        fake_cache(ws, m, k)
        jid = J.new_id()
        J._atomic_write(ws / "jobs" / f"{jid}.json", {"id": jid, "project": pid, "stage": f"predict_{m}", "params": {"limit": 5} if k == 0 else {},
                                                      "state": "done", "input_fp": PL._u_hash(ws), "queued_at": 1.0, "started_at": 1.0, "finished_at": 2.0})
    assert states(client, pid)["committee"]["state"] == "ready" and PL.committee_info(ws) is None


def test_the_committee_score_and_embeddings_lock_once_labels_depend_on_them(client, tmp_path, fake_predict):
    pid = make_project(client, tmp_path, 12)
    ws = P.workspace_for(pid).root
    run_predicts(client, pid)
    assert states(client, pid)["committee"]["can_run"]
    (ws / "labels").mkdir(exist_ok=True)
    (ws / "labels" / "labels.parquet").write_text("x")
    s = states(client, pid)
    assert not s["committee"]["can_run"] and "Locked" in s["committee"]["why"]
    assert run(client, pid, "committee").status_code == 409


def test_score_runs_on_workspace_caches_and_the_committee_page_answers(client, tmp_path, fake_predict):
    pid = make_project(client, tmp_path, 40)
    ws = P.workspace_for(pid).root
    run_predicts(client, pid)
    ids = (ws / "splits" / "U.txt").read_text().split()
    assert run(client, pid, "score").status_code == 200
    s = wait_stage(client, pid, "score", ("done", "failed"), timeout=120)
    assert s["state"] == "done", s["job"]
    sc = pd.read_parquet(ws / "scores" / "U_scores_ws.parquet")
    assert sorted(sc.index) == sorted(ids) and sc["s_cmt"].between(0, 2).all() and sc["s_cmt"].notna().all()
    obj = pd.read_parquet(ws / "scores" / "U_objects_ws.parquet")
    assert len(obj) > 0 and set(obj["image_id"]) <= set(ids)
    assert (ws / "scores" / "count_matching_ws.json").exists()
    # the Committee page: real numbers for this project, one view, its own hard-set size
    client.post(f"/api/projects/{pid}/open")
    r = client.get("/api/committee")
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["views"] == 1 and d["hard_n"] == max(1, len(ids) // 5) and d["params"]["pool"] == len(ids)
    assert sum(d["hist"]["hist"]) == len(ids)
    # a changed prediction file makes the score stale
    fake_cache(ws, "c3_dfine", 99)
    assert states(client, pid)["score"]["state"] == "stale"


def test_committee_page_is_409_before_scoring(client, tmp_path):
    pid = make_project(client, tmp_path, 12)
    client.post(f"/api/projects/{pid}/open")
    r = client.get("/api/committee")
    assert r.status_code == 409 and r.json()["code"] == "no_data"


def test_score_script_names_what_is_missing(tmp_path):
    import subprocess
    ws = tmp_path / "w"
    ws.mkdir()
    py = REPO / ".venvs" / "core" / "Scripts" / "python.exe"
    if not py.exists():
        pytest.skip("core venv missing")
    r = subprocess.run([str(py), "-m", "hardsel.worker", "score", "--workspace", str(ws)], capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": str(REPO / "src")})
    assert r.returncode == 2 and "c1_frcnn" in r.stderr


def test_real_committee_on_gpu_or_cpu_writes_three_caches_in_the_frame(client, tmp_path):
    """The real committee (three members, their own environments) on a few synthetic pictures of other sizes; skipped when a venv
    or the YOLOX weights are absent. Slow: each member loads its model."""
    import runtimes as RT
    from hardsel import model_store
    for role in ("torchvision", "yolox", "dfine"):
        if RT.python_for(role)[1] == "app":
            pytest.skip(f"no model runtime for {role}")
    missing = [m for m in ("frcnn_r50v2_coco", "yolox_m_coco", "dfine_m_obj2coco") if model_store.find(m) is None]
    if missing:
        pytest.skip(f"weights not downloaded yet: {', '.join(missing)} (this test never downloads)")
    pid = make_project(client, tmp_path, 8)
    ws = P.workspace_for(pid).root
    assert run(client, pid, "committee").status_code == 200
    s = wait_stage(client, pid, "committee", ("done", "failed"), timeout=900)
    assert s["state"] == "done", s["job"]
    ids = set((ws / "splits" / "U.txt").read_text().split())
    for m in MEMBERS:
        df = pd.read_parquet(ws / "cache" / m / "U_orig_ws.parquet")
        assert set(df["image_id"]) <= ids
        if len(df):
            assert df[["x1", "x2"]].to_numpy().min() >= 0 and df[["x1", "x2"]].to_numpy().max() <= 1280
            assert df[["y1", "y2"]].to_numpy().min() >= 0 and df[["y1", "y2"]].to_numpy().max() <= 720
        assert s["job"]["metrics"]["members"][m]["n_images"] == len(ids)
    assert not (ws / "cache" / "_next").exists() and PL.committee_info(ws)["images"] == len(ids)
