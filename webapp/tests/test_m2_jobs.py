"""M2 layer 1: the job runner on fake commands (no GPU, no pipeline stage)."""
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

import jobs as J


@pytest.fixture
def runner():
    r = J.Runner()
    yield r
    r.shutdown()


def py(code: str) -> list[str]:
    return [sys.executable, "-c", code]


def wait_state(ws: Path, jid: str, states=J.FINAL, timeout=30):
    t = time.time()
    while time.time() - t < timeout:
        j = J.read_job(ws / "jobs", jid)
        if j and j["state"] in states:
            return j
        time.sleep(0.05)
    raise AssertionError(f"job {jid} stuck in {J.read_job(ws / 'jobs', jid)['state']}")


def submit(r, ws, code, **kw):
    return r.submit(ws, project="p", stage="fake", argv=py(code), **kw)


# ------------------------------------------------------------------ parsing
def test_parse_progress():
    assert J.parse_progress("@@progress 5 20 reading images") == (5, 20, "reading images")
    assert J.parse_progress("@@progress 5 20") == (5, 20, "")
    assert J.parse_progress("predicted 640/3000 images") == (640, 3000, "predicted 640/3000 images")
    assert J.parse_progress("epoch 3/10 step 40/100")[:2] == (40, 100)  # the last count on the line
    for bad in ("hello", "5/0", "9/3", "@@progress x y", "@@progress 1"):
        assert J.parse_progress(bad) is None


def test_ids_sort_in_creation_order_even_within_one_millisecond():
    ids = [J.new_id() for _ in range(500)]
    assert ids == sorted(ids) and len(set(ids)) == 500 and all(J.valid_id(i) for i in ids)


def test_ids():
    jid = J.new_id()
    assert J.valid_id(jid) and not J.valid_id("../x") and not J.valid_id("20260101-000000-zzzz") and J.new_id() != jid


# ------------------------------------------------------------------ run
def test_success_with_progress_and_log(runner, tmp_path):
    j = submit(runner, tmp_path, "import sys,time\nfor i in range(1,6):\n print(f'@@progress {i} 5 step {i}',flush=True); time.sleep(0.05)\nprint('all done')")
    f = wait_state(tmp_path, j["id"])
    assert f["state"] == "done" and f["exit_code"] == 0 and f["error"] is None and f["pid"] is None
    assert f["progress"] == {"done": 5, "total": 5, "message": "step 5"}
    assert f["started_at"] >= f["queued_at"] and f["finished_at"] >= f["started_at"]
    log = (tmp_path / "jobs" / f"{j['id']}.log").read_text()
    assert "all done" in log and "[runner] attempt 1" in log
    assert J.log_tail(tmp_path / "jobs", j["id"], 2)[-1] == "all done"


def test_failure_keeps_last_error_line(runner, tmp_path):
    j = submit(runner, tmp_path, "import sys\nprint('working')\nprint('error: the folder vanished',file=sys.stderr)\nsys.exit(3)")
    f = wait_state(tmp_path, j["id"])
    assert f["state"] == "failed" and f["exit_code"] == 3 and f["error"] == "the folder vanished"


def test_failure_without_message_reports_exit_code(runner, tmp_path):
    f = wait_state(tmp_path, submit(runner, tmp_path, "import sys; sys.exit(7)")["id"])
    assert f["state"] == "failed" and f["error"] == "exit code 7"


def test_command_that_does_not_exist_fails_cleanly(runner, tmp_path):
    j = runner.submit(tmp_path, project="p", stage="fake", argv=[str(tmp_path / "no-such-program")])
    f = wait_state(tmp_path, j["id"])
    assert f["state"] == "failed" and "runner error" in f["error"]
    j2 = submit(runner, tmp_path, "print('queue still works')")  # the worker survived
    assert wait_state(tmp_path, j2["id"])["state"] == "done"


def test_environment_and_cwd_reach_the_child(runner, tmp_path):
    (tmp_path / "w").mkdir()
    j = submit(runner, tmp_path, "import os;print('V='+os.environ['HARDSEL_X']);print('C='+os.getcwd())", env={"HARDSEL_X": 42}, cwd=tmp_path / "w")
    wait_state(tmp_path, j["id"])
    log = "\n".join(J.log_tail(tmp_path / "jobs", j["id"]))
    assert "V=42" in log
    cwd = next(l for l in log.splitlines() if l.startswith("C="))[2:]
    assert Path(cwd).resolve() == (tmp_path / "w").resolve()


# ------------------------------------------------------------------ one at a time, in order
def test_jobs_never_overlap_and_keep_order(runner, tmp_path):
    mark = tmp_path / "marks.txt"
    code = f"import time\nopen(r'{mark}','a').write('start\\n')\ntime.sleep(0.4)\nopen(r'{mark}','a').write('end\\n')"
    ids = [submit(runner, tmp_path, code)["id"] for _ in range(3)]
    states = {i: J.read_job(tmp_path / "jobs", i)["state"] for i in ids}
    assert list(states.values()).count("queued") >= 2  # they wait, they do not start together
    assert runner.position(tmp_path / "jobs", ids[2]) in (2, 3)
    done = [wait_state(tmp_path, i) for i in ids]
    assert [d["state"] for d in done] == ["done"] * 3
    assert mark.read_text().split() == ["start", "end"] * 3  # strictly alternating
    assert done[0]["finished_at"] <= done[1]["started_at"] <= done[1]["finished_at"] <= done[2]["started_at"]
    assert runner.position(tmp_path / "jobs", ids[0]) is None


# ------------------------------------------------------------------ cancel
def test_cancel_queued_job_never_starts(runner, tmp_path):
    a = submit(runner, tmp_path, "import time; time.sleep(1.0)")
    b = submit(runner, tmp_path, "open(r'" + str(tmp_path / "b_ran") + "','w').write('x')")
    got = runner.cancel(tmp_path / "jobs", b["id"])
    assert got["state"] == "cancelled" and got["finished_at"]
    wait_state(tmp_path, a["id"])
    runner.wait_idle()
    assert not (tmp_path / "b_ran").exists() and J.read_job(tmp_path / "jobs", b["id"])["state"] == "cancelled"


def test_cancel_running_job_kills_the_whole_tree(runner, tmp_path):
    beat = tmp_path / "beat.txt"
    child = f"import time\nwhile True:\n open(r'{beat}','a').write('.')\n time.sleep(0.1)"
    code = f"import subprocess,sys,time\nsubprocess.Popen([sys.executable,'-c',{child!r}])\nprint('@@progress 1 10 parent up',flush=True)\ntime.sleep(60)"
    j = submit(runner, tmp_path, code)
    t = time.time()
    while not beat.exists() and time.time() - t < 20:
        time.sleep(0.05)
    assert beat.exists() and wait_state(tmp_path, j["id"], ("running",))["pid"]
    runner.cancel(tmp_path / "jobs", j["id"])
    f = wait_state(tmp_path, j["id"])
    assert f["state"] == "cancelled" and f["pid"] is None
    time.sleep(0.5)
    size = beat.stat().st_size
    time.sleep(0.8)
    assert beat.stat().st_size == size  # the grandchild is dead too: nothing keeps writing
    assert runner.wait_idle(5)


def test_cancel_finished_or_unknown_job(runner, tmp_path):
    j = submit(runner, tmp_path, "pass")
    wait_state(tmp_path, j["id"])
    with pytest.raises(ValueError):
        runner.cancel(tmp_path / "jobs", j["id"])
    with pytest.raises(KeyError):
        runner.cancel(tmp_path / "jobs", "20260101-000000-abcd")


def test_timeout(runner, tmp_path):
    j = submit(runner, tmp_path, "import time; time.sleep(30)", timeout_s=0.8)
    f = wait_state(tmp_path, j["id"], timeout=20)
    assert f["state"] == "failed" and "Timed out" in f["error"]


# ------------------------------------------------------------------ out of memory retry
OOM = "import os,sys\nif os.environ.get('SMALL')=='1':\n print('ok with small batches')\nelse:\n print('RuntimeError: CUDA out of memory. Tried to allocate 2 GiB',file=sys.stderr); sys.exit(1)"


def test_oom_retries_once_with_smaller_batches(runner, tmp_path):
    j = submit(runner, tmp_path, OOM, retry_env={"SMALL": "1"})
    f = wait_state(tmp_path, j["id"])
    assert f["state"] == "done" and f["attempt"] == 2
    assert "retrying once" in "\n".join(J.log_tail(tmp_path / "jobs", j["id"]))


def test_oom_without_retry_plan_just_fails(runner, tmp_path):
    f = wait_state(tmp_path, submit(runner, tmp_path, OOM)["id"])
    assert f["state"] == "failed" and f["attempt"] == 1 and "out of memory" in f["error"].lower()


def test_oom_retry_happens_only_once(runner, tmp_path):
    f = wait_state(tmp_path, submit(runner, tmp_path, OOM, retry_env={"SMALL": "0"})["id"])
    assert f["state"] == "failed" and f["attempt"] == 2


def test_other_failures_are_not_retried(runner, tmp_path):
    f = wait_state(tmp_path, submit(runner, tmp_path, "import sys; print('boom'); sys.exit(1)", retry_env={"SMALL": "1"})["id"])
    assert f["state"] == "failed" and f["attempt"] == 1


# ------------------------------------------------------------------ hooks
def test_on_finish_hook_sees_final_state_and_cannot_break_the_queue(runner, tmp_path):
    seen = []
    a = submit(runner, tmp_path, "print('x')", on_finish=lambda j: (seen.append(j["state"]), 1 / 0))
    wait_state(tmp_path, a["id"])
    runner.wait_idle()
    assert seen == ["done"]
    assert "hook failed" in "\n".join(J.log_tail(tmp_path / "jobs", a["id"]))
    assert wait_state(tmp_path, submit(runner, tmp_path, "pass")["id"])["state"] == "done"


def test_hook_called_for_cancelled_queued_job(runner, tmp_path):
    seen = []
    a = submit(runner, tmp_path, "import time; time.sleep(0.6)")
    b = submit(runner, tmp_path, "pass", on_finish=lambda j: seen.append(j["state"]))
    runner.cancel(tmp_path / "jobs", b["id"])
    assert seen == ["cancelled"]
    wait_state(tmp_path, a["id"])


# ------------------------------------------------------------------ restart
def test_recover_marks_active_jobs_interrupted(tmp_path):
    jd = tmp_path / "jobs"; jd.mkdir()
    base = {"project": "p", "stage": "fake", "params": {}, "argv": [], "progress": {}, "queued_at": 1, "started_at": None, "finished_at": None,
            "exit_code": None, "pid": None, "error": None, "input_fp": "", "attempt": 1}
    for jid, st in (("20260101-000001-aaaa", "queued"), ("20260101-000002-bbbb", "running"), ("20260101-000003-cccc", "done")):
        (jd / f"{jid}.json").write_text(json.dumps({**base, "id": jid, "state": st}))
    changed = J.recover(jd)
    assert sorted(changed) == ["20260101-000001-aaaa", "20260101-000002-bbbb"]
    assert J.read_job(jd, "20260101-000001-aaaa")["state"] == "interrupted"
    assert "restarted" in J.read_job(jd, "20260101-000002-bbbb")["error"]
    assert J.read_job(jd, "20260101-000003-cccc")["state"] == "done"
    assert J.recover(jd) == []  # idempotent
    assert J.recover(tmp_path / "nothing") == []


def test_recover_kills_an_orphan_of_the_old_server_but_not_a_stranger(tmp_path):
    jd = tmp_path / "jobs"; jd.mkdir()
    jid = "20260101-000009-dddd"
    orphan = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "--job", jid])
    stranger = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        for n, p in ((jid, orphan), ("20260101-000010-eeee", stranger)):
            (jd / f"{n}.json").write_text(json.dumps({"id": n, "state": "running", "pid": p.pid, "stage": "x", "project": "p"}))
        J.recover(jd)
        time.sleep(1.0)
        assert orphan.poll() is not None  # killed: its command line carries the job id
        assert stranger.poll() is None  # same record shape, but the pid belongs to something else: left alone
    finally:
        for p in (orphan, stranger):
            if p.poll() is None:
                p.kill()


def test_corrupt_job_file_is_skipped(tmp_path):
    jd = tmp_path / "jobs"; jd.mkdir()
    (jd / "20260101-000001-aaaa.json").write_text("{broken")
    (jd / "notes.json").write_text("{}")
    assert J.list_jobs(jd) == [] and J.recover(jd) == []
