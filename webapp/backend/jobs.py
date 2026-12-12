"""Job runner: one queue, one job at a time, each job a child process with its own log (docs/WEBAPP_PLAN.md, 4.1).

A job record lives in <workspace>/jobs/<id>.json and its output in <workspace>/jobs/<id>.log. States:
queued -> running -> done | failed | cancelled, and interrupted for a job that was queued or running when the server stopped.

This module knows nothing about projects or pipeline stages. A caller hands it a command, an environment and a workspace
folder. Everything that must survive a restart is on disk; callbacks (`on_finish`) exist only in memory.
"""
from __future__ import annotations

import collections
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from hardsel import protocol as HP  # noqa: E402  (stdlib only)

ACTIVE = ("queued", "running")
FINAL = ("done", "failed", "cancelled", "interrupted")
_ID = re.compile(r"^\d{8}-\d{6}-[0-9a-f]{4}$")
_COUNT = re.compile(r"(\d+)\s*/\s*(\d+)")
_OOM = re.compile(r"out of memory", re.I)
POLL_S = 0.15


def valid_id(job_id: str) -> bool:
    return bool(_ID.match(job_id))


_ID_LOCK = threading.Lock()
_LAST_ID = ""


def new_id() -> str:
    """`YYYYmmdd-HHMMSS-xxxx`. Ids sort in creation order, which "newest job of a stage" relies on: the last four hex digits are
    milliseconds of the second (3 digits) plus a random digit, and an id never goes below the previous one."""
    global _LAST_ID
    with _ID_LOCK:
        now = datetime.now()
        jid = f"{now:%Y%m%d-%H%M%S}-{now.microsecond // 1000:03x}{uuid.uuid4().hex[0]}"
        if jid <= _LAST_ID:  # same millisecond: step the last digit, then the millisecond, so the order stays strict
            head, tail = _LAST_ID[:-1], int(_LAST_ID[-1], 16)
            jid = head + f"{tail + 1:x}" if tail < 15 else _bump(_LAST_ID)
        _LAST_ID = jid
        return jid


def _bump(jid: str) -> str:
    """Next id after `jid` when its last digit is already f: carry into the millisecond part, or the next second."""
    day, clock, tail = jid.split("-")
    n = int(tail, 16) + 1
    if n > 0xFFFF:
        n = 0
        clock = f"{int(clock) + 1:06d}"
    return f"{day}-{clock}-{n:04x}"


def replace_retry(src: Path, dst: Path, tries: int = 60) -> None:
    """os.replace, retried for up to ~3 s: on Windows it is refused while another thread has the target open for reading."""
    for i in range(tries):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if i == tries - 1:
                raise
            time.sleep(0.05)


def _atomic_write(path: Path, data: dict) -> None:
    tmp = path.with_name(path.name + f".{uuid.uuid4().hex[:6]}.tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8", newline="\n")
    try:
        replace_retry(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def read_job(jobs_dir: Path, job_id: str) -> dict | None:
    f = jobs_dir / f"{job_id}.json"
    for _ in range(3):
        try:
            return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None
        except (ValueError, OSError):
            time.sleep(0.03)  # a writer may be replacing the file right now
    return None


def list_jobs(jobs_dir: Path, stage: str | None = None, limit: int | None = None) -> list[dict]:
    """Newest first."""
    out = []
    for f in sorted(jobs_dir.glob("*.json"), reverse=True):
        if not valid_id(f.stem):
            continue
        j = read_job(jobs_dir, f.stem)
        if j and (stage is None or j["stage"] == stage):
            out.append(j)
            if limit and len(out) >= limit:
                break
    return out


def log_tail(jobs_dir: Path, job_id: str, lines: int = 200) -> list[str]:
    f = jobs_dir / f"{job_id}.log"
    if not f.exists():
        return []
    with f.open("rb") as h:
        h.seek(0, os.SEEK_END)
        size = h.tell()
        h.seek(max(0, size - 64 * 1024))
        data = h.read()
    return data.decode("utf-8", errors="replace").splitlines()[-lines:]


def log_since(jobs_dir: Path, job_id: str, offset: int = 0, limit: int = 256 * 1024) -> tuple[list[str], int]:
    """Complete lines of the log written after byte `offset`, and the offset to ask for next. A half-written last line waits for the next call."""
    f = jobs_dir / f"{job_id}.log"
    if not f.exists():
        return [], 0
    with f.open("rb") as h:
        h.seek(0, os.SEEK_END)
        size = h.tell()
        if offset > size:  # the log was replaced (a second attempt starts a new one)
            offset = 0
        h.seek(offset)
        data = h.read(limit)
    cut = data.rfind(b"\n")
    if cut < 0:
        return [], offset
    data = data[: cut + 1]
    return data.decode("utf-8", errors="replace").splitlines(), offset + len(data)


def parse_progress(line: str, strict: bool = False) -> tuple[int, int, str] | None:
    """`@@progress done total message` is the protocol of our own scripts; any `a/b` in a line also counts
    (the existing pipeline scripts log lines such as `predicted 640/3000`)."""
    line = line.strip()
    ev = HP.parse(line)
    if ev is not None:  # our own event (hardsel.protocol, or the older @@progress line)
        return (int(ev["done"]), int(ev["total"]), str(ev.get("msg") or "")) if ev["type"] == "progress" else None
    if strict:  # a trainer prints its own counters ("Epoch 3/3"): only our own protocol counts
        return None
    m = None
    for m in _COUNT.finditer(line):
        pass
    if m and int(m.group(2)) > 0 and int(m.group(1)) <= int(m.group(2)):
        return int(m.group(1)), int(m.group(2)), line[:120]
    return None


def kill_tree(pid: int) -> None:
    """End the process and everything it started."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, check=False)
    else:
        try:
            os.killpg(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


def _pid_runs_job(pid: int, job_id: str) -> bool:
    """True when `pid` is alive and its command line carries this job id (so a reused pid is never touched)."""
    try:
        if os.name == "nt":
            r = subprocess.run(["powershell", "-NoProfile", "-Command",
                                f"(Get-CimInstance Win32_Process -Filter 'ProcessId={int(pid)}').CommandLine"],
                               capture_output=True, text=True, timeout=15)
            return job_id in r.stdout
        return job_id in Path(f"/proc/{int(pid)}/cmdline").read_text(errors="replace")
    except Exception:
        return False


def recover(jobs_dir: Path) -> list[str]:
    """After a restart: nothing is running any more, whatever the records say. Returns the ids that were changed."""
    changed = []
    if not jobs_dir.exists():
        return changed
    for j in list_jobs(jobs_dir):
        if j["state"] not in ACTIVE:
            continue
        if j["state"] == "running" and j.get("pid") and _pid_runs_job(j["pid"], j["id"]):
            kill_tree(j["pid"])  # an orphan of the previous server would keep writing outputs
        j.update(state="interrupted", finished_at=time.time(), error="Interrupted: the server restarted while this job was " + j["state"])
        _atomic_write(jobs_dir / f"{j['id']}.json", j)
        changed.append(j["id"])
    return changed


class Runner:
    def __init__(self):
        self._cond = threading.Condition()
        self._queue: collections.deque[tuple[Path, str]] = collections.deque()
        self._hooks: dict[str, Callable[[dict], None]] = {}
        self._cancel: set[str] = set()
        self._current: tuple[Path, str] | None = None
        self._thread: threading.Thread | None = None
        self._stop = False

    # ------------------------------------------------------------------ public
    def submit(self, ws_root: Path, *, project: str, stage: str, argv: list[str], env: dict | None = None, cwd: Path | None = None,
               params: dict | None = None, input_fp: str = "", retry_env: dict | None = None, timeout_s: float | None = None,
               on_finish: Callable[[dict], None] | None = None) -> dict:
        jobs_dir = Path(ws_root) / "jobs"
        jobs_dir.mkdir(parents=True, exist_ok=True)
        jid = new_id()
        job = {"id": jid, "project": project, "stage": stage, "params": params or {}, "argv": argv + ["--job", jid], "state": "queued",
               "progress": {"done": 0, "total": 0, "message": ""}, "queued_at": time.time(), "started_at": None, "finished_at": None,
               "exit_code": None, "pid": None, "error": None, "input_fp": input_fp, "attempt": 1, "timeout_s": timeout_s,
               "env": env or {}, "retry_env": retry_env, "cwd": str(cwd) if cwd else None}
        with self._cond:
            _atomic_write(jobs_dir / f"{jid}.json", job)
            (jobs_dir / f"{jid}.log").write_text("", encoding="utf-8")
            if on_finish:
                self._hooks[jid] = on_finish
            self._queue.append((jobs_dir, jid))
            self._ensure_thread()
            self._cond.notify_all()
        return job

    def cancel(self, jobs_dir: Path, job_id: str) -> dict:
        with self._cond:
            j = read_job(jobs_dir, job_id)
            if j is None:
                raise KeyError(job_id)
            if j["state"] not in ACTIVE:
                raise ValueError(f"job is already {j['state']}")
            if (jobs_dir, job_id) in self._queue:
                self._queue.remove((jobs_dir, job_id))
                j.update(state="cancelled", finished_at=time.time())
                _atomic_write(jobs_dir / f"{job_id}.json", j)
                hook = self._hooks.pop(job_id, None)
            else:
                self._cancel.add(job_id)
                hook = None
        if hook:
            self._run_hook(hook, j, jobs_dir)
        return j

    def position(self, jobs_dir: Path, job_id: str) -> int | None:
        """0 = running now, 1 = next, None = not waiting."""
        with self._cond:
            if self._current == (jobs_dir, job_id):
                return 0
            for i, q in enumerate(self._queue):
                if q == (jobs_dir, job_id):
                    return i + 1 + (1 if self._current else 0)
        return None

    def busy(self) -> bool:
        with self._cond:
            return bool(self._queue) or self._current is not None

    def wait_idle(self, timeout: float = 30) -> bool:
        t = time.time()
        while time.time() - t < timeout:
            if not self.busy():
                return True
            time.sleep(0.05)
        return False

    def shutdown(self) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify_all()

    # ------------------------------------------------------------------ worker
    def _ensure_thread(self):
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._loop, daemon=True, name="job-runner")
            self._thread.start()

    def _loop(self):
        while True:
            with self._cond:
                while not self._queue and not self._stop:
                    self._cond.wait()
                if self._stop:
                    return
                jobs_dir, jid = self._queue.popleft()
                self._current = (jobs_dir, jid)
            try:
                self._execute(jobs_dir, jid)
            except Exception as e:  # a bug here must not kill the queue
                j = read_job(jobs_dir, jid) or {}
                j.update(state="failed", error=f"runner error: {type(e).__name__}: {e}", finished_at=time.time())
                _atomic_write(jobs_dir / f"{jid}.json", j)
            finally:
                with self._cond:
                    self._current = None
                    hook = self._hooks.pop(jid, None)
                    self._cancel.discard(jid)
                if hook:
                    self._run_hook(hook, read_job(jobs_dir, jid), jobs_dir)

    @staticmethod
    def _run_hook(hook, job, jobs_dir):
        try:
            hook(job)
        except Exception as e:
            with (jobs_dir / f"{job['id']}.log").open("a", encoding="utf-8") as h:
                h.write(f"[runner] on_finish hook failed: {type(e).__name__}: {e}\n")

    def _execute(self, jobs_dir: Path, jid: str):
        job = read_job(jobs_dir, jid)
        logf = jobs_dir / f"{jid}.log"
        job.update(state="running", started_at=time.time())
        while True:
            env = {**os.environ, **{k: str(v) for k, v in job["env"].items()}, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
            if job["attempt"] > 1 and job.get("retry_env"):
                env.update({k: str(v) for k, v in job["retry_env"].items()})
            kw = {"creationflags": 0x08000000 | 0x00000200} if os.name == "nt" else {"start_new_session": True}  # no console window, own process group
            with logf.open("ab") as out:
                out.write(f"[runner] attempt {job['attempt']}: {' '.join(job['argv'])}\n".encode())
                out.flush()
                proc = subprocess.Popen(job["argv"], cwd=job["cwd"], env=env, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, **kw)
                job["pid"] = proc.pid
                _atomic_write(jobs_dir / f"{jid}.json", job)
                code, why = self._watch(job, proc, jobs_dir, logf)
            job["exit_code"] = code
            if why == "cancelled":
                job.update(state="cancelled")
                break
            if why == "timeout":
                job.update(state="failed", error=f"Timed out after {job['timeout_s']:.0f} s")
                break
            if code == 0:
                # the metrics are saved in the same write as "done", so no reader ever sees a finished job without them
                ev = next((e for e in map(HP.parse, reversed(log_tail(jobs_dir, jid, 400))) if e and e["type"] == "metrics"), None)
                job.update(state="done", error=None, **({"metrics": ev["data"]} if ev else {}))
                break
            text = "\n".join(log_tail(jobs_dir, jid, 400))
            if job["attempt"] == 1 and job.get("retry_env") and _OOM.search(text):
                job["attempt"] = 2  # once more with a smaller batch (stage-defined environment)
                with logf.open("a", encoding="utf-8") as h:
                    h.write("[runner] out of memory: retrying once with smaller batches\n")
                continue
            err = next((e for e in map(HP.parse, reversed(text.splitlines())) if e and e["type"] == "error"), None)
            last = next((l for l in reversed(text.splitlines()) if l.strip() and not HP.is_event(l) and not l.startswith("[runner]")), "")
            if err:  # the worker said why, with a code the UI can act on
                job.update(state="failed", error=str(err.get("msg") or "")[:300] or f"exit code {code}", error_code=err.get("code") or "internal")
            else:
                job.update(state="failed", error=re.sub(r"^error:\s*", "", last.strip(), flags=re.I)[:300] or f"exit code {code}",
                           error_code="oom" if _OOM.search(text) else "weights" if "WeightsError" in text else "internal")
            break
        job["finished_at"] = time.time()
        job["pid"] = None
        _atomic_write(jobs_dir / f"{jid}.json", job)

    def _watch(self, job: dict, proc: subprocess.Popen, jobs_dir: Path, logf: Path) -> tuple[int | None, str]:
        """Follow the log for progress until the process ends, is cancelled or times out."""
        pos, last_save, t0 = logf.stat().st_size, 0.0, time.time()
        buf = b""
        while True:
            code = proc.poll()
            with self._cond:
                cancelled = job["id"] in self._cancel
            if cancelled or (job.get("timeout_s") and time.time() - t0 > job["timeout_s"]):
                kill_tree(proc.pid)
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    pass
                return proc.poll(), "cancelled" if cancelled else "timeout"
            with logf.open("rb") as h:
                h.seek(pos)
                new = h.read()
            pos += len(new)
            if new:
                buf += new
                *lines, buf = buf.split(b"\n")
                for ln in lines:
                    pr = parse_progress(ln.decode("utf-8", errors="replace"), strict=str((job.get("env") or {}).get("HARDPICK_STRICT_PROGRESS", "")) == "1")
                    if pr:
                        job["progress"] = {"done": pr[0], "total": pr[1], "message": pr[2]}
                if time.time() - last_save > 0.4 and lines:
                    _atomic_write(jobs_dir / f"{job['id']}.json", job)
                    last_save = time.time()
            if code is not None:
                return code, "exit"
            time.sleep(POLL_S)


RUNNER = Runner()
PYTHON = sys.executable
