"""HardPick API for the BDD100K demo: every number comes from the v2 experiment outputs (see real.py).

Run: .venvs/webapp/Scripts/python.exe -m uvicorn app:app --port 8000 (from webapp/backend)
Only the "projects" screens (create / archive / advance) are still simulated, see projects.py.
"""
import io
import json
import math
import os
import re
import string
import uuid
import functools
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel

import projects as P
import ingest as IG
import jobs as JB
import pipeline as PL
import machine as MC
import runtimes as RT
from workspace import NoData
import real as R
import mock as MK

app = FastAPI(title="HardPick API", version="0.4.0")


# ---------------------------------------------------------------------------------------------- only this computer's own pages
# The server listens on 127.0.0.1, but any web page open in the same browser can still send it requests. Two checks stop that:
#  - Host: a page that rebinds its own domain to 127.0.0.1 (DNS rebinding) arrives with its domain as Host, so only local names pass.
#  - Origin / Sec-Fetch-Site: a request that changes something must come from HardPick's own page, not from another site.
_LOCAL_HOSTS = {"127.0.0.1", "localhost", "[::1]", "::1"} | {h.strip().lower() for h in os.environ.get("HARDPICK_ALLOWED_HOSTS", "").split(",") if h.strip()}
_SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}


def _host_only(v: str) -> str:
    v = v.strip().lower()
    if v.startswith("["):  # [::1]:8000
        return v[: v.find("]") + 1]
    return v.rsplit(":", 1)[0] if v.count(":") == 1 else v


@app.middleware("http")
async def _only_local_pages(request: Request, call_next):
    host = _host_only(request.headers.get("host", ""))
    if host not in _LOCAL_HOSTS:
        return JSONResponse({"detail": "HardPick only answers pages opened from this computer (127.0.0.1 or localhost)."}, status_code=403)
    if request.method not in _SAFE_METHODS:
        origin = request.headers.get("origin")
        if origin is not None and (origin == "null" or _host_only(origin.split("://", 1)[-1].split("/", 1)[0]) not in _LOCAL_HOSTS):
            return JSONResponse({"detail": "Refused: this request came from another website."}, status_code=403)
        if request.headers.get("sec-fetch-site") == "cross-site":
            return JSONResponse({"detail": "Refused: this request came from another website."}, status_code=403)
    return await call_next(request)
PL.recover_all()  # jobs that were running when the server stopped


def wscache(fn):
    """Memoise per open project: a view computed for one workspace is never served for another."""
    store: dict = {}

    @functools.wraps(fn)
    def inner(*a):
        key = (R.ws().uid, a)
        if key not in store:
            store[key] = fn(*a)
        return store[key]
    return inner


R.set_provider(lambda: P.workspace_for(P.STATE["current"]))


def _need_bdd_view():
    """Most pages still read BDD-only tables (ground-truth counts, weather). Until the label-free versions exist
    (docs/WEBAPP_PLAN.md, M3 to M6) a project folder answers 409 instead of failing on a missing column."""
    if R.ws().kind != "bdd":
        raise NoData("this view is not available for your own images yet")


@app.exception_handler(NoData)
def _no_data(_, exc: NoData):
    return JSONResponse({"detail": str(exc), "code": "no_data"}, status_code=409)

STATE = {"removed": set(), "mock_removed": set()}


def _mock() -> bool:
    """True while the simulated project is the open one."""
    return P.STATE["current"] == MK.MOCK_ID

DEFAULT_LIST = "obj-cmt_10000"
W_IMG, H_IMG = 1280, 720
CSV_NAME = {"cmt-div": "CMT-DIV", "cmt": "CMT", "cnt": "CNT", "ent": "ENT", "div": "DIV", "rnd-isobox": "RND iso-box", "div-cmt": "DIV-CMT"}
Q5D_NAME = {"obj-cmt": "OBJ-CMT", "cmt-n": "CMT-N", "div-cmt-h": "DIV-CMT-H", "div-cmt-s": "DIV-CMT-S"}  # exploratory Q5d (tables/Q5d_*.csv)


# ---------- projects (home screen, still simulated except the BDD demo project) ----------

@app.get("/api/projects")
def projects():
    return P.listing()


def _project(pid: str):
    p = P.get(pid)
    if p is None:
        raise HTTPException(404, "unknown project")
    return p


@app.post("/api/projects")
def create_project(body: dict):
    try:
        errs = P.validate(body)
    except (TypeError, ValueError, AttributeError):  # a field of the wrong type (a number for the name, text for a share)
        errs = ["The request has a field of the wrong type."]
    if errs:
        raise HTTPException(422, errs)
    p = P.create(body)
    if p["kind"] == "workspace":
        PL.run_stage(p, "ingest")
    return {**P.listing(), "project": p}


# ---------- folder projects: browse the server's disk, run and watch the import ----------

IMG_EXT = IG.EXTS


@app.get("/api/fs/list")
def fs_list(path: str = ""):
    """Folders of this computer, for choosing an image source. The app listens on 127.0.0.1 only. Lists names, never file contents."""
    if not path:
        drives = [f"{c}:\\" for c in string.ascii_uppercase if Path(f"{c}:\\").exists()]
        return {"path": "", "parent": None, "dirs": [{"name": d, "path": d} for d in drives] or [{"name": "/", "path": "/"}], "images": 0}
    d = Path(path)
    if not d.is_dir():
        raise HTTPException(404, "not a folder")
    dirs, n_img = [], 0
    try:
        with os.scandir(d) as it:
            for e in it:
                if e.name.startswith((".", "$")):
                    continue
                try:
                    if e.is_dir(follow_symlinks=False):
                        dirs.append({"name": e.name, "path": str(Path(e.path))})
                    elif Path(e.name).suffix.lower() in IMG_EXT:
                        n_img += 1
                except OSError:
                    continue
    except PermissionError:
        raise HTTPException(403, "no permission to read this folder")
    dirs.sort(key=lambda x: x["name"].lower())
    parent = str(d.parent) if d.parent != d else ""
    return {"path": str(d), "parent": parent, "dirs": dirs[:500], "truncated": len(dirs) > 500, "images": n_img}


@app.get("/api/fs/count")
def fs_count(path: str, recursive: bool = True):
    try:
        found = IG.scan(Path(path), recursive, limit=200_001)
    except IG.IngestError:
        raise HTTPException(404, "not a folder")
    return {"images": min(len(found), 200_000), "capped": len(found) > 200_000}


@app.get("/api/projects/{pid}/ingest")
def ingest_status(pid: str):
    """The import stage as the older, simpler shape the setup page reads. The general view is /stages."""
    p = _project(pid)
    if p["kind"] != "workspace":
        raise HTTPException(404, "this project has no import stage")
    row = next(r for r in PL.stage_states(p) if r["key"] == "ingest")
    j = row["job"]
    if j is None:
        return {"state": "none", "done": 0, "total": 0}
    st = {"queued": "running", "running": "running", "done": "done"}.get(j["state"], "error")
    out = {"state": st, "done": j["progress"]["done"], "total": j["progress"]["total"], "message": j["progress"]["message"] or j["state"]}
    if st == "error":
        out["message"] = j["error"] or j["state"]
    if st == "done":
        out["summary"] = Workspace_info(p)
    return out


def Workspace_info(p):
    w = P.workspace_for(p["id"])
    try:
        info = dict(w.info())
        info.pop("excluded", None)
        return info
    except NoData:
        return None


@app.post("/api/projects/{pid}/ingest")
def ingest_again(pid: str):
    run_stage(pid, "ingest")
    return ingest_status(pid)


# ---------- pipeline: stages and jobs ----------

@app.get("/api/projects/{pid}/stages")
def stages(pid: str):
    p = _project(pid)
    if p["kind"] != "workspace":
        raise HTTPException(404, "this project has no pipeline")
    rows = PL.stage_states(p)
    return {"project": pid, "stages": rows, "busy": JB.RUNNER.busy(), "chain": PL.chain_status(pid),
            "history": [{k: j.get(k) for k in ("id", "stage", "state", "queued_at", "started_at", "finished_at", "error")}
                        for j in JB.list_jobs(PL.jobs_dir(p), limit=15)]}


# ---------------------------------------------------------------------------------------------- this computer
def _disks() -> list[Path]:
    return [P.WORKSPACES, MC.data_dir()]


@app.on_event("startup")
def _probe_at_start():
    import threading
    threading.Thread(target=lambda: MC.snapshot(_disks(), refresh=True), daemon=True).start()  # light probe, under 2 s
    if (RT.root() / "jobs").exists():
        JB.recover(RT.root() / "jobs")  # an install cut by a restart is marked interrupted; running it again resumes it


@app.get("/api/machine")
def machine(refresh: bool = False):
    import manifests as MFS
    import migrations as MGS
    return {**MC.snapshot(_disks(), refresh=refresh),
            "app": {"version": MFS.APP_VERSION, "code": MFS.code_version(), "layout_version": MGS.CURRENT, "project_schema": P.PROJECT_SCHEMA,
                    "library": str(P.library_file()), "workspaces": str(P.WORKSPACES), "demo": P.demo_enabled()}}


@app.post("/api/machine/probe")
def machine_probe():
    if JB.RUNNER.busy():
        raise HTTPException(409, ["A job is running. Check again when it has finished, so the test does not compete with it for the GPU."])
    return MC.run_deep(_disks())


# ---------- runtimes (docs/DESKTOP_ARCHITECTURE.md 2.2): installed with a job of their own, outside any project ----------
def _rt_jobs() -> Path:
    return RT.root() / "jobs"


def _rt_status() -> dict:
    s = RT.status()
    jobs = JB.list_jobs(_rt_jobs(), limit=20) if _rt_jobs().exists() else []
    for r in s["runtimes"]:
        j = next((x for x in jobs if x.get("stage") == f"runtime:{r['id']}"), None)
        r["job"] = {k: j.get(k) for k in ("id", "state", "progress", "error", "error_code", "started_at", "finished_at")} if j else None
    return s


@app.get("/api/runtimes")
def runtimes_status():
    return _rt_status()


@app.post("/api/runtimes/{rid}/install")
def runtime_install(rid: str):
    if rid not in RT.config()["runtimes"]:
        raise HTTPException(404, ["No such runtime."])
    jobs = JB.list_jobs(_rt_jobs(), limit=20) if _rt_jobs().exists() else []
    if any(j.get("state") in ("queued", "running") and j.get("stage", "").startswith("runtime:") for j in jobs):
        raise HTTPException(409, ["A runtime is already being installed."])
    try:
        argv = RT.install_argv(rid)
    except RuntimeError as e:
        raise HTTPException(409, [str(e)])
    JB.RUNNER.submit(RT.root(), project="_runtimes", stage=f"runtime:{rid}", argv=argv, env={**RT.worker_env(), "PYTHONUTF8": "1"}, cwd=RT.REPO)
    return _rt_status()


@app.post("/api/runtimes/jobs/{job_id}/cancel")
def runtime_cancel(job_id: str):
    if not JB.valid_id(job_id):
        raise HTTPException(404, ["No such job."])
    JB.RUNNER.cancel(_rt_jobs(), job_id)
    return _rt_status()


@app.get("/api/runtimes/jobs/{job_id}/log")
def runtime_log(job_id: str):
    if not JB.valid_id(job_id):
        raise HTTPException(404, ["No such job."])
    return {"lines": JB.log_tail(_rt_jobs(), job_id, 60)}


@app.post("/api/machine/settings")
def machine_settings(body: dict):
    try:
        MC.save_settings(body or {})
    except ValueError as e:
        raise HTTPException(422, [str(e)])
    return MC.snapshot(_disks())


@app.post("/api/projects/{pid}/stages/{stage}/run")
def run_stage(pid: str, stage: str, body: dict | None = None):
    p = _project(pid)
    try:
        return PL._public(PL.run_stage(p, stage, (body or {}).get("params")), JB.RUNNER, p)
    except KeyError:
        raise HTTPException(404, "unknown stage")
    except PL.Refused as e:
        raise HTTPException(409, [str(e)])


@app.get("/api/jobs/{job_id}")
def job(job_id: str, tail: int = Query(0, ge=0, le=1000)):
    f = PL.find_job(job_id)
    if f is None:
        raise HTTPException(404, "unknown job")
    p, j = f
    out = {k: j.get(k) for k in ("id", "project", "stage", "state", "progress", "queued_at", "started_at", "finished_at", "exit_code", "error", "attempt")}
    out["position"] = JB.RUNNER.position(PL.jobs_dir(p), job_id) if j["state"] in JB.ACTIVE else None
    if tail:
        out["log"] = JB.log_tail(PL.jobs_dir(p), job_id, tail)
    return out


@app.get("/api/jobs/{job_id}/log")
def job_log(job_id: str, offset: int = Query(0, ge=0)):
    """The log from byte `offset` on (complete lines), for a live view: ask again with the returned offset."""
    f = PL.find_job(job_id)
    if f is None:
        raise HTTPException(404, "unknown job")
    p, j = f
    lines, nxt = JB.log_since(PL.jobs_dir(p), job_id, offset)
    return {"lines": lines, "offset": nxt, "state": j["state"], "progress": j["progress"]}


class ChainBody(BaseModel):
    until: str = "select"
    params: dict = {}


@app.post("/api/projects/{pid}/chain/run")
def chain_run(pid: str, body: ChainBody):
    p = _project(pid)
    try:
        return PL.run_chain(p, body.until, body.params)
    except PL.Refused as e:
        raise HTTPException(409, [str(e)])


@app.post("/api/projects/{pid}/chain/cancel")
def chain_cancel(pid: str):
    return {"chain": PL.cancel_chain(_project(pid))}


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    try:
        _, j = PL.cancel_job(job_id)
    except KeyError:
        raise HTTPException(404, "unknown job")
    except ValueError as e:
        raise HTTPException(409, [str(e)])
    return {"id": job_id, "state": j["state"]}


@app.post("/api/projects/open-folder")
def open_project_folder(body: dict):
    """Add an existing project folder (with hardpick-project.json), e.g. one copied from another computer."""
    try:
        p = P.open_folder(str((body or {}).get("path") or ""))
    except ValueError as e:
        raise HTTPException(422, [str(e)])
    PL.migrate_workspace(p)
    return {"project": p, **P.listing()}


@app.post("/api/projects/check-name")
def check_name(body: dict):
    return {"error": P.check_name(str(body.get("name", "")))}


@app.post("/api/projects/{pid}/open")
def open_project(pid: str):
    P.set_current(_project(pid)["id"])
    return P.listing()


@app.post("/api/projects/{pid}/update")
def update_project(pid: str, body: dict):
    err = P.update(_project(pid), body)
    if err:
        raise HTTPException(422, [err])
    return P.listing()


@app.post("/api/projects/{pid}/advance")
def advance_project(pid: str, body: dict | None = None):
    p = _project(pid)
    if p["archived"]:
        raise HTTPException(409, ["Archived projects are read only."])
    P.advance(p, int((body or {}).get("images", 0)))
    return P.listing()


@app.post("/api/projects/{pid}/duplicate")
def duplicate_project(pid: str):
    q = P.duplicate(_project(pid))
    return {**P.listing(), "project": q}


@app.post("/api/projects/{pid}/delete")
def delete_project(pid: str):
    p = _project(pid)
    if p.get("kind") == "workspace" and not p.get("missing") and any(r["state"] in JB.ACTIVE for r in PL.stage_states(p)):
        raise HTTPException(409, "A step of this project is running. Stop it on the Run pipeline page first.")
    kept = P.delete(p)
    return {**P.listing(), "kept_folder": kept}


# ---------- shared helpers ----------

def _pool_stats():
    im = R.images().loc[R.splits()["U"]]
    return {"n": len(im), "gt": round(float(im.n_gt.mean()), 2), "night": round(float((im.timeofday == "night").mean() * 100), 1),
            "rain": round(float(im.weather.isin(["rainy", "snowy"]).mean() * 100), 1)}


def _group_stats(list_name: str):
    st = R.stats().loc[list_name]
    return {"gt": float(st.gt_per_image), "night": round(float(st.night) * 100, 1), "rainy": round(float(st.rainy_snowy) * 100, 1), "boxes": int(st.n_boxes)}


def method_table(budget: int = 10000):
    """One row per method at `budget`: locked-list stats plus the T mAP of every trained model (mean over seeds)."""
    runs, st = R.runs(), R.stats()
    rows = []
    for mid, meta in R.METHODS.items():
        lists = [l for l in st.index if R.method_of(l) == mid and R.budget_of(l) == budget]
        if not lists:
            continue
        ref = "rnd-s0_%d" % budget if mid == "rnd" else lists[0]
        mine = runs[runs.list.isin(lists)]
        g = _group_stats(ref)
        rows.append({"id": mid, **{k: meta[k] for k in ("name", "badge", "tone", "desc", "params")}, "list": ref, "budget": budget,
                     "gt": g["gt"], "night": g["night"], "boxes": g["boxes"], "rare": R.rnd_ratio(ref),
                     "map": round(float(mine.mAP.mean()), 2) if len(mine) else None, "seeds": int(len(mine)),
                     "ap50": round(float(mine.AP50.mean()), 2) if len(mine) else None, "sha": R.manifest().get(ref, {}).get("sha256", "")[:12]})
    return rows


@wscache
def hist_info():
    s = R.scores().s_cmt.to_numpy()
    k = 10_000 if R.ws().kind == "bdd" else max(1, len(s) // 5)  # BDD: the locked 10k budget; a folder project: its hardest fifth
    cut = float(np.sort(s)[-k])  # the k hardest images start at this score
    hi = 0.8
    return {"hist": R.histogram(s), "max": hi, "cut_bin": int(cut / hi * 20), "cut": round(cut, 3), "k": k}


# ---------- overview ----------

def _lists() -> dict:
    """The locked lists of the open project, or none yet (a folder project before its Select step)."""
    try:
        return R.manifest()
    except NoData:
        return {}


def _stage_map(p: dict) -> dict:
    return {r["key"]: r for r in PL.stage_states(p)}


def _project_next(st: dict, man: dict, arms: dict, res: dict | None, ws) -> dict:
    """The one thing to do next on a folder project, from what its pipeline really finished. Shown at the top of the Overview."""
    state = lambda k: st.get(k, {}).get("state")  # noqa: E731
    live = next((r for r in st.values() if r.get("state") in ("running", "queued")), None)
    if live:
        return {"key": "running", "title": f"{live['label']} is running", "text": "You can leave this page: the job keeps running and this overview updates when it ends.",
                "action": "Open Run pipeline", "link": "/pipeline"}
    failed = next((r for r in st.values() if r.get("state") in ("failed", "interrupted")), None)
    if failed:
        return {"key": "failed", "title": f"{failed['label']} failed", "text": failed.get("why") or "Open its log on the Run pipeline page and run it again.",
                "action": "Open Run pipeline", "link": "/pipeline"}
    if any(state(k) != "done" for k in ("committee", "score")):
        return {"key": "score", "title": "Score the pool with the committee", "text": "Three COCO detectors look at every pool image; the images they disagree on are the hard ones. No labels are needed.",
                "action": "Open Run pipeline", "link": "/pipeline"}
    if not man or state("select") != "done":
        return {"key": "select", "title": "Select the images to label", "text": "Every method builds a locked list of the same size, plus random lists as the control.",
                "action": "Open Run pipeline", "link": "/pipeline"}
    if state("labels") != "done":
        return {"key": "labels", "title": "Label the chosen lists and the random control", "text": "Tick one or more methods, export the package, have it labeled, and import the file. A random list of the same size is labeled too, so every method is compared fairly.",
                "action": "Open Labeling", "link": "/labeling"}
    t_have, t_all = PL.gt_covers(ws, "T")
    v_have, v_all = PL.gt_covers(ws, "V")
    if t_have < t_all or v_have < v_all:
        return {"key": "testlabels", "title": "Label the test and validation images", "text": f"{t_have} of {t_all} test and {v_have} of {v_all} validation images have labels. The models are scored on them.",
                "action": "Open Labeling", "link": "/labeling"}
    if not arms or any(not v.get("epochs_done") for v in arms.values()):
        return {"key": "train", "title": "Train the models", "text": "RF-DETR-M starts from COCO weights once per chosen list and once on the random control, one after another, with the same settings.",
                "action": "Open Run pipeline", "link": "/pipeline"}
    if state("evaluate") != "done" or not res:
        return {"key": "evaluate", "title": "Score the models on the test images", "text": "The result is out of date or missing." if res else "Evaluate gives each model its mAP on the locked test images.",
                "action": "Open Run pipeline", "link": "/pipeline"}
    return {"key": "done", "title": "Every step is done", "text": "To trust the result, train for more epochs or label more images, then evaluate again.",
            "action": "See the result", "link": "/evaluate"}


def _project_result(rows: list[dict], res: dict | None, arms: dict) -> dict | None:
    """Every chosen list against the random control, as measured on the test images, best first. None before an evaluation."""
    if not res:
        return None
    by = {r["list"]: r for r in rows}
    cmp = PL.comparisons(res)
    ctrl_name = res.get("control") or next((n for n in res["arms"] if n.startswith("rnd-s0")), None)
    if not cmp or ctrl_name not in res["arms"]:
        return None

    def arm(n):
        v = res["arms"][n]
        return {"name": by[n]["name"] if n in by else n, "list": n, "map": round(v["mAP"] * 100, 2), "ap50": round(v["AP50"] * 100, 2), "epochs": v.get("epochs")}
    methods = [{**arm(n), "delta": round(d["mAP"] * 100, 2), "fair": d["same_epochs"]} for n, d in cmp.items() if n in res["arms"]]
    methods.sort(key=lambda m: -m["map"])
    return {"methods": methods, "control": arm(ctrl_name), "n_test": res["n_test_images"], "n_boxes": res["n_test_boxes"]}


def _project_overview():
    """The Selection center of a folder project: the same page as the BDD demo, filled from this project's own run."""
    p = P.get(P.STATE["current"])
    ws = R.ws().root
    st = _stage_map(p)
    sp = R.splits()
    arms = {a: PL.arm_state(ws, a) for a in PL._arms_safe(ws)}
    n_models = sum(1 for v in arms.values() if v.get("epochs_done"))
    res = PL.eval_results(ws)
    man = _lists()
    budgets = sorted({R.budget_of(n) for n in man})
    budget = budgets[-1] if budgets else None
    scored = st.get("score", {}).get("state") == "done"
    rows = []
    if budget:
        for r in _project_method_table(budget):
            got = (res or {}).get("arms", {}).get(r["list"])
            rows.append({"id": r["id"], "list": r["list"], "name": r["name"], "images": budget, "boxes": r["boxes"], "map": round(got["mAP"] * 100, 2) if got else None,
                         "seeds": 1 if got else 0, "night": r["night"], "delta": 0.0, "badge": r["badge"], "trained": bool(got)})
    ctrl = next((r for r in rows if r["trained"] and r["id"] == "rnd"), None)
    for r in rows:
        r["delta"] = round(r["map"] - ctrl["map"], 2) if ctrl and r["trained"] else 0.0
    rows.sort(key=lambda r: (-(r["map"] if r["map"] is not None else -1), -r["boxes"]))
    gpu = float(R.gpu_hours()) if scored else 0.0
    gpu += sum(float(v.get("train_s") or 0) for v in arms.values()) / 3600
    import labels as LB
    seen = {0, 2, 3, 4, 5, 6, 7, 8}  # the classes with a COCO counterpart the committee detects
    blind = [c for c in (p.get("classes") or R.CLASSES) if LB.class_of(c) not in seen]  # only the classes this project chose
    alerts = []
    if blind:
        alerts.append({"level": "warn", "text": f"The committee cannot see {' and '.join(blind)} (not COCO classes). They are only selected indirectly.", "link": "/committee", "link_text": "View class mapping"})
    if len(sp["T"]) < 200:
        alerts.append({"level": "warn", "text": f"Only {len(sp['T'])} test images: a model's mAP moves by several points from run to run at this size, so small gaps mean nothing.", "link": "/labeling", "link_text": "Test labels"})
    best = next((r for r in rows if r["trained"]), None)
    chosen = next((r for r in rows if r["trained"] and r["id"] != "rnd"), None)
    n_methods = sum(1 for r in rows if r["trained"] and r["id"] != "rnd")
    if res and ctrl and chosen and n_methods > 1:
        alerts.append({"level": "info", "text": f"{n_methods} methods measured; the best, {chosen['name']}, scored {chosen['map']:.2f} mAP against random {ctrl['map']:.2f} on {res['n_test_images']} test images, one run each ({chosen['delta']:+.2f}). One run cannot show a real difference.", "link": "/evaluate", "link_text": "See the result"})
    elif res and ctrl and chosen:
        alerts.append({"level": "info", "text": f"{chosen['name']} scored {chosen['map']:.2f} mAP against random {ctrl['map']:.2f} on {res['n_test_images']} test images, one run each ({chosen['delta']:+.2f}). One run cannot show a real difference.", "link": "/evaluate", "link_text": "See the result"})
    elif not n_models and man:
        alerts.append({"level": "info", "text": "No model has been trained yet. Import labels for the methods you ticked, then train them and a random list of the same size.", "link": "/pipeline", "link_text": "Open Run pipeline"})
    elif n_models:
        alerts.append({"level": "info", "text": "Models are trained but not scored on the test images yet.", "link": "/pipeline", "link_text": "Open Run pipeline"})
    ep = max([int(v.get("epochs_done") or 0) for v in arms.values()] or [0])
    labelled = (ws / "labels" / "labels.parquet").exists()
    return {"kind": "project", "budget": budget, "next": _project_next(st, man, arms, res, ws), "result": _project_result(rows, res, arms),
            "labelled": labelled, "epochs": ep, "scored": scored,
            "project": {"pool_total": len(sp["U"]), "available": len(sp["U"]), "test_set": len(sp["T"]), "val_set": len(sp["V"]), "models": n_models, "models_total": len(arms), "gpu_hours": gpu,
                        "lists": len(man), "best": {"name": best["name"], "map": best["map"]} if best else {"name": "", "map": 0}},
            "experiments": rows[:8], "alerts": alerts, "hist": hist_info() if scored else None}


@app.get("/api/project")
def project():
    if _mock():
        return MK.project()
    if _is_project():
        return _project_overview()
    _need_bdd_view()
    pool = _pool_stats()
    sp = R.splits()
    rows = [r for r in method_table(10000) if r["map"] is not None]
    rows.sort(key=lambda r: -r["map"])
    rnd = next(r for r in rows if r["id"] == "rnd")
    exps = [{"id": r["id"], "name": r["name"], "images": r["budget"], "boxes": r["boxes"], "map": r["map"], "seeds": r["seeds"],
             "night": r["night"], "delta": round(r["map"] - rnd["map"], 2), "badge": r["badge"]} for r in rows[:8]]
    n_runs = int(len(R.runs()))
    best = rows[0]
    obj = next((r for r in rows if r["id"] == "obj-cmt"), None)
    alerts = [
        {"level": "warn", "text": "The committee cannot see riders or traffic signs (not COCO classes). They are only selected indirectly.", "link": "/committee", "link_text": "View class mapping"},
        {"level": "warn", "text": "Committee-based methods score below random on night images (Q5), and their lists hold fewer night images than the pool (40%).", "link": "/evaluate", "link_text": "View by slice"},
        {"level": "info", "text": (f"{obj['name']} is the highest so far at {obj['map']:.2f} mAP ({obj['seeds']} seed{'s' if obj['seeds'] != 1 else ''}) against random {rnd['map']:.2f}. Exploratory, not yet confirmed." if obj
                                  else f"Best so far: {best['name']} at {best['map']:.2f} mAP."), "link": "/evaluate", "link_text": "Compare methods"},
    ]
    steps = [
        {"key": "pool", "title": "Image pool", "desc": f"BDD100K · {pool['n']:,} images, test set held out", "status": "done"},
        {"key": "committee", "title": "Committee scoring", "desc": "3 detectors × original + flipped", "status": "done"},
        {"key": "select", "title": "Selection", "desc": "10,000 images · lists locked with SHA-256", "status": "done"},
        {"key": "review", "title": "Review", "desc": "inspect the selected images", "status": "active"},
        {"key": "labeling", "title": "Labeling", "desc": "BDD100K ground truth stands in", "status": "todo"},
        {"key": "evaluate", "title": "Train & evaluate", "desc": f"{n_runs} models trained", "status": "done"},
    ]
    return {"project": {"pool_total": pool["n"], "available": pool["n"], "test_set": len(sp["T"]), "val_set": len(sp["V"]), "models": n_runs,
                        "gpu_hours": R.gpu_hours(), "lists": len(R.manifest()), "best": {"name": best["name"], "map": best["map"]}},
            "steps": steps, "experiments": exps, "alerts": alerts, "hist": hist_info()}


# ---------- pool ----------

@wscache
def _dup_members():
    nd = R.near_duplicates()
    nd = nd[nd.hamming <= 4]
    return set(nd.image_a) | set(nd.image_b), len(nd)


def _dup_groups(members: set) -> int:
    nd = R.near_duplicates()
    nd = nd[(nd.hamming <= 4) & nd.image_a.isin(members) & nd.image_b.isin(members)]
    parent: dict[str, str] = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b in zip(nd.image_a, nd.image_b):
        parent[find(a)] = find(b)
    return len({find(x) for x in list(parent)})


@app.get("/api/pool")
def pool(filter: str = "all"):
    if _mock():
        return MK.pool(filter)
    if R.ws().kind == "project":
        return _pool_project(filter)
    _need_bdd_view()
    sp = R.splits()
    im = R.images().loc[sp["U"]]
    dup, _ = _dup_members()
    chosen = set(R.selection(DEFAULT_LIST))
    masks = {"all": np.ones(len(im), bool), "night": (im.timeofday == "night").to_numpy(), "day": (im.timeofday == "daytime").to_numpy(),
             "rain": im.weather.isin(["rainy", "snowy"]).to_numpy(), "dup": im.index.isin(dup)}
    m = masks.get(filter, masks["all"])
    sub = im[m]
    pick = sub.iloc[np.linspace(0, max(len(sub) - 1, 0), 12).astype(int)] if len(sub) else sub
    cards = [{"id": iid, "status": "sel" if iid in chosen else ("dup" if iid in dup else "free"), "night": bool(r.timeofday == "night"),
              "rain": r.weather in ("rainy", "snowy"), "tod": r.timeofday, "weather": r.weather} for iid, r in pick.iterrows()]
    p = _pool_stats()
    excluded = len(R.images()) - len(sp["U"]) - len(sp["V"]) - len(sp["T"])
    return {"total": int(m.sum()), "images": cards, "summary": {
        "pool": p["n"], "val": len(sp["V"]), "test": len(sp["T"]), "excluded": excluded, "dup_groups": _dup_groups(set(im.index) & dup),
        "night_pct": p["night"], "rain_pct": p["rain"], "gt": p["gt"]}}


def _pool_project(filter: str):
    """Pool page of a folder project: what ingest found. No labels exist, so the tags are brightness and duplicates only."""
    sp, im, info = R.splits(), R.images(), R.ws().info()
    u = im.loc[sp["U"]]
    dup, _ = _dup_members()
    masks = {"all": np.ones(len(u), bool), "night": u.dark.to_numpy(), "day": ~u.dark.to_numpy(), "rain": np.zeros(len(u), bool),
             "dup": u.index.isin(dup)}
    sub = u[masks.get(filter, masks["all"])]
    pick = sub.iloc[np.linspace(0, max(len(sub) - 1, 0), 12).astype(int)] if len(sub) else sub
    cards = [{"id": iid, "status": "dup" if iid in dup else "free", "night": bool(r.dark), "rain": False,
              "tod": "dark" if r.dark else "bright", "weather": f"{int(r.w)}×{int(r.h)}"} for iid, r in pick.iterrows()]
    return {"kind": "workspace", "total": int(len(sub)), "images": cards, "summary": {
        "pool": len(sp["U"]), "val": len(sp["V"]), "test": len(sp["T"]), "excluded": int((im.split == "excluded").sum()),
        "dup_groups": _dup_groups(set(u.index) & dup), "night_pct": float(info["dark_pct"]), "rain_pct": 0.0, "gt": 0.0},
        "info": {"source": info["source"], "found": info["found"], "needs_letterbox": info["needs_letterbox"], "common_sizes": info["common_sizes"],
                 "frame": info["frame"], "seed": info["seed"], "split_sha256": info["split_sha256"], "excluded": R.ws().images().loc[
                     im.split == "excluded", ["file", "reason"]].head(20).to_dict("records")}}


# ---------- images ----------

_ID = re.compile(r"^[A-Za-z0-9._-]{1,80}$")  # shape check only; the image table is the allow-list
_JPEG: dict[tuple, bytes] = {}


def _file(image_id: str) -> Path:
    if not _ID.match(image_id) or image_id not in R.images().index:
        raise HTTPException(404, "unknown image")
    f = R.image_file(image_id)
    if not f.exists():
        raise HTTPException(404, "image file missing")
    return f


def _jpeg(im: Image.Image, q: int = 82) -> bytes:
    buf = io.BytesIO()
    im.convert("RGB").save(buf, "JPEG", quality=q)
    return buf.getvalue()


@app.get("/api/image/{image_id}")
def image(image_id: str, w: int = 480):
    w = min(max(w, 64), 1280)
    key = (R.ws().uid, image_id, w)
    if key not in _JPEG:
        im = ImageOps.exif_transpose(Image.open(_file(image_id)))  # upright, as the committee saw it
        _JPEG[key] = _jpeg(im if w >= im.width else im.resize((w, round(im.height * w / im.width)), Image.LANCZOS))
        if len(_JPEG) > 600:
            _JPEG.pop(next(iter(_JPEG)))
    return Response(_JPEG[key], media_type="image/jpeg", headers={"Cache-Control": "public, max-age=86400"})


@app.get("/api/crop/{image_id}")
def crop(image_id: str, x1: float, y1: float, x2: float, y2: float, size: int = 160):
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)) or not 16 <= size <= 1024:
        raise HTTPException(422, "box corners must be numbers and size 16 to 1024")
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    key = (R.ws().uid, image_id, round(x1), round(y1), round(x2), round(y2), size)
    if key not in _JPEG:
        im = ImageOps.exif_transpose(Image.open(_file(image_id)))
        pw, ph = (x2 - x1) * 0.15 + 6, (y2 - y1) * 0.15 + 6
        box = (max(0, x1 - pw), max(0, y1 - ph), min(im.width, x2 + pw), min(im.height, y2 + ph))
        if box[2] - box[0] < 1 or box[3] - box[1] < 1:
            raise HTTPException(422, "the box lies outside the image")
        c = im.crop(box)
        if max(c.size) < size:  # a small object (a far-away bicycle) is enlarged so that it can be seen, at most four times
            k = min(size / max(c.size), 4.0)
            c = c.resize((max(1, round(c.width * k)), max(1, round(c.height * k))), Image.LANCZOS)
        c.thumbnail((size, size), Image.LANCZOS)
        _JPEG[key] = _jpeg(c)
        if len(_JPEG) > 600:
            _JPEG.pop(next(iter(_JPEG)))
    return Response(_JPEG[key], media_type="image/jpeg", headers={"Cache-Control": "public, max-age=86400"})


# ---------- committee ----------

@app.get("/api/committee")
def committee():
    if _mock():
        return MK.committee()
    sc = R.scores()  # a folder project answers 409 until the committee has scored its pool
    hrs = R.member_hours()
    models = []
    for mid, name, kind in R.MEMBERS:
        h = hrs.get(mid, 0.0)
        models.append({"id": mid, "name": name, "kind": kind, "time": ("< 1 min" if h * 60 < 0.5 else f"{h * 60:.0f} min") if h < 1.5 else f"{h:.1f} h",
                       "boxes": round(float(sc[f"boxcnt@{mid}"].mean()), 1), "enabled": True})
    cmap = []
    for k, cls in enumerate(R.CLASSES):
        c = R.COCO80[k]
        cmap.append({"ours": cls, "coco": R.COCO_NAME.get(c) if c >= 0 else None, "ok": k in (0, 2, 3, 4, 5, 6, 7, 8),
                     "note": "COCO 'stop sign' is kept but not counted as mapped" if cls == "traffic sign" else None})
    return {"models": models, "class_map": cmap, "hist": hist_info(), "views": 2 if R.ws().kind == "bdd" else 1, "hard_n": 10_000 if R.ws().kind == "bdd" else max(1, len(sc) // 5),
            "params": {"iou": 0.55, "topk": 5, "pmax": 0.5, "floor": 0.05, "pool": len(sc)},
            "median_boxes": round(float(sc["boxcnt@c1_frcnn"].median()), 1)}


# ---------- selection ----------

def _removed() -> set:
    """Images the reviewer took out of the lists. A folder project keeps them in its own folder, so a restart does not lose them."""
    if not _is_project():
        return STATE["removed"]
    f = R.ws().root / "selections" / "removed.json"
    return set(json.loads(f.read_text(encoding="utf-8"))) if f.exists() else set()


def _set_removed(ids: set) -> None:
    f = R.ws().root / "selections" / "removed.json"
    JB._atomic_write(f, sorted(ids))


def _is_project() -> bool:
    return R.ws().kind == "project"


def _project_budgets() -> list[int]:
    return sorted({R.budget_of(n) for n in R.manifest()})


@wscache
def _class_counts(list_name: str) -> dict[int, int]:
    """Confident committee objects of the list's images, per class (the stand-in for ground-truth boxes, which a new folder does not have)."""
    o = R.objects()
    return o[o.image_id.isin(set(R.selection(list_name)))].label.value_counts().to_dict()


def _project_group(list_name: str) -> dict:
    st = R.stats().loc[list_name]
    return {"gt": float(st.objects_per_image), "night": round(float(st.dark) * 100, 1), "boxes": int(st.n_objects)}


def _project_rare(list_name: str) -> list[dict]:
    """Objects of the main classes relative to a random list of the same size (classes the random list has fewer than 5 of are left out)."""
    ref = _class_counts(f"rnd-s0_{R.budget_of(list_name)}")
    mine = _class_counts(list_name)
    return [{"name": c.capitalize(), "ratio": round(mine.get(k, 0) / ref[k], 2)} for k, c in enumerate(R.CLASSES) if ref.get(k, 0) >= 5]


def _project_method_text(mid: str, prm: dict) -> dict:
    """The BDD descriptions quote BDD sizes (100 scene types, 490 concepts); a folder project states the sizes its own Select step used."""
    if mid == "div-cmt" and prm.get("clusters"):
        c = int(prm["clusters"])
        return {"desc": f"Splits the pool into {c} scene types, shares the budget by size and difficulty, takes the most disputed images in each.",
                "params": [f"{c} scene clusters (k-means on DINOv2; budget / 100, at least 5)", "Drop 2% of images farthest from each centre", "Cluster share ∝ size^0.5 × difficulty^0.5"]}
    if mid == "obj-cmt" and prm.get("concepts"):
        c, o, n = int(prm["concepts"]), int(prm.get("objects", 0)), int(prm.get("images_for_full_cover", 0))
        return {"desc": f"Groups {o:,} committee objects into {c} kinds (concepts), covers every kind, then favours kinds the committee disagrees on.",
                "params": ["Object crops with short side ≥ 8 px, DINOv2 ViT-S/14", "Concepts per class = √n / 4, clipped to 8–128, then only non-empty ones kept",
                           f"{n} images cover all {c} concepts", "Greedy: cover every concept, then reduce Σ D / images per concept"]}
    return {}


def _project_method_table(budget: int) -> list[dict]:
    st = R.stats()
    rows = []
    for mid, meta in R.METHODS.items():
        lists = [l for l in st.index if R.method_of(l) == mid and R.budget_of(l) == budget]
        if not lists:
            continue
        ref = lists[0]
        g = _project_group(ref)
        meta = {**meta, **_project_method_text(mid, (R.manifest().get(ref) or {}).get("params") or {})}
        rows.append({"id": mid, **{k: meta[k] for k in ("name", "badge", "tone", "desc", "params")}, "list": ref, "budget": budget, "gt": g["gt"],
                     "night": g["night"], "boxes": g["boxes"], "rare": [], "map": None, "seeds": 0, "ap50": None,
                     "sha": R.manifest().get(ref, {}).get("sha256", "")[:12]})
    return rows


@app.get("/api/methods")
def methods(budget: int = 10000):
    if _mock():
        return MK.methods(budget)
    if _is_project():
        budgets = _project_budgets()
        if not budgets:
            raise NoData("no selection lists yet")
        b = budget if budget in budgets else budgets[-1]
        o = R.objects()
        u = R.splits()["U"]
        dark = float(R.images().loc[u, "dark"].mean() * 100)
        prj = P.get(P.STATE["current"])
        sel = _stage_map(prj).get("select", {})
        rng = PL.budget_options(prj, R.ws().root)["budget"]
        # A folder project has one list size at a time (selecting again replaces every list), so the page shows it as a fact,
        # with whether and where it can still be changed.
        change = {"can": bool(sel.get("can_run")), "why": sel.get("why") or "", "min": rng["min"], "max": rng["max"]}
        return {"project": True, "budget": b, "methods": _project_method_table(b), "budgets": budgets, "rare_names": [], "budget_curve": [], "change": change,
                "pool": {"available": len(u), "gt": round(len(o) / max(len(u), 1), 2), "night": round(dark, 1)}}
    _need_bdd_view()
    pool_ = _pool_stats()
    return {"methods": method_table(budget), "budgets": [2500, 5000, 10000], "rare_names": [c.capitalize() for c in R.RARE],
            "budget_curve": budget_curve(), "pool": {"available": pool_["n"], "gt": pool_["gt"], "night": pool_["night"]}}


@wscache
def budget_curve():
    r = R.runs()
    out = []
    for b in (2500, 5000, 10000):
        rn = r[(r.list == f"rnd-s0_{b}") & (r.seed == 0)].mAP
        hd = r[(r.list == f"cmt-div_{b}") & (r.seed == 0)].mAP
        if len(rn) and len(hd):
            out.append({"budget": b, "random": round(float(rn.iloc[0]), 2), "hard": round(float(hd.iloc[0]), 2)})
    return out


class Forecast(BaseModel):
    method: str
    budget: int
    price: float = 0


@app.post("/api/selection/forecast")
def forecast(f: Forecast):
    if _mock():
        return MK.forecast(f.method, f.budget, f.price)
    if _is_project():
        row = next((m for m in _project_method_table(f.budget) if m["id"] == f.method), None)
        if row is None:
            return {"available": False}
        return {"available": True, "boxes": row["boxes"], "gt": row["gt"], "night": row["night"], "list": row["list"], "sha": row["sha"], "map": None, "seeds": 0,
                "cost": row["boxes"] * f.price if f.price > 0 else None, "rare": _project_rare(row["list"])}
    _need_bdd_view()
    row = next((m for m in method_table(f.budget) if m["id"] == f.method), None)
    if row is None:
        return {"available": False}
    boxes = row["boxes"]
    return {"available": True, "boxes": boxes, "gt": row["gt"], "night": row["night"], "list": row["list"], "sha": row["sha"],
            "map": row["map"], "seeds": row["seeds"], "cost": boxes * f.price if f.price > 0 else None,
            "rare": [{"name": n.capitalize(), "ratio": r} for n, r in zip(R.RARE, row["rare"])]}


# ---------- concepts (class level; the per-concept membership is not stored, see Concepts page) ----------

@wscache
def concept_table():
    d = next(iter(R.runs_dir().glob("*select_U-obj-cmt-q5d")), None)
    if d is None:
        return {"concepts": 0, "rows": [], "cover": 0, "h_min": 0}
    m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))["select"]["selector_info"]
    return {"concepts": m["n_concepts"], "cover": m["images_for_full_cover"], "h_min": m["h_min"], "rows": m["concept_table"]}


def _project_concepts():
    """Concepts of a folder project: the same clustering the selection used, computed once by a small script (the web
    environment has no torch) and kept in selections/concepts.json."""
    import subprocess
    ws = R.ws().root
    f = ws / "selections" / "concepts.json"
    if not f.exists():
        if JB.RUNNER.busy():
            raise NoData("a job is running; open this page when it has finished")
        r = subprocess.run(PL._task("torchvision", "concepts", "--workspace", str(ws)), capture_output=True, text=True, timeout=600,
                           env={**os.environ, **PL.worker_env(), "PYTHONUTF8": "1"})
        if r.returncode != 0 or not f.exists():
            raise NoData("cannot build the concepts yet: " + (r.stderr.strip().splitlines() or ["run the embedding step first"])[-1])
    rows = json.loads(f.read_text(encoding="utf-8"))["rows"]
    man = _lists()
    name = next((n for n in man if R.method_of(n) == "obj-cmt"), None)
    prm = man.get(name, {}).get("params", {}) if name else {}
    return {"rows": rows, "cover": prm.get("images_for_full_cover", 0), "budget": R.budget_of(name) if name else 0}


def _project_concepts_view(cls: str):
    ct = _project_concepts()
    by = {r["class"]: r for r in ct["rows"]}
    classes = [{"id": name, "k": k, "name": name.capitalize(), "n": by[k]["k_valid"], "objects": by[k]["n_objects"]} for k, name in enumerate(R.CLASSES) if k in by]
    if not classes:
        raise NoData("the committee found no objects")
    cur = next((c for c in classes if c["id"] == cls), classes[0])
    o = R.objects()
    sub = o[(o.label == cur["k"]) & (o.n_present >= 2)].nlargest(400, "u").drop_duplicates("image_id").head(12)
    im = R.images()
    hardest = []
    for r in sub.itertuples():
        row = im.loc[r.image_id]
        s_, px, py, w, h = float(row["scale"]), float(row["pad_x"]), float(row["pad_y"]), float(row["w"]), float(row["h"])  # frame pixels back to the original picture
        a1, c1 = min(max((r.x1 - px) / s_, 0.0), w), min(max((r.x2 - px) / s_, 0.0), w)
        b1, d1 = min(max((r.y1 - py) / s_, 0.0), h), min(max((r.y2 - py) / s_, 0.0), h)
        hardest.append({"image_id": r.image_id, "x1": a1, "y1": b1, "x2": max(c1, a1 + 1), "y2": max(d1, b1 + 1), "u": round(float(r.u), 2), "n_present": int(r.n_present), "night": bool(row["dark"])})
    allu = o.loc[o.label == cur["k"], "u"].to_numpy()
    return {"project": True, "classes": classes, "class": cur, "total": sum(c["n"] for c in classes), "cover": ct["cover"], "h_min": 1, "budget": ct["budget"], "hardest": hardest,
            "u_hist": np.histogram(allu, bins=20, range=(0, 1))[0].tolist(), "u_mean": round(float(allu.mean()), 3),
            "seen_by_all": round(float((o.loc[o.label == cur["k"], "n_present"] == 3).mean() * 100), 1),
            "seen_by_one": round(float((o.loc[o.label == cur["k"], "n_present"] == 1).mean() * 100), 1)}


@app.get("/api/concepts")
def concepts(cls: str = "car"):
    if _mock():
        return MK.concepts(cls)
    if _is_project():
        return _project_concepts_view(cls)
    _need_bdd_view()
    ct = concept_table()
    by = {r["class"]: r for r in ct["rows"]}
    classes = []
    for k, name in enumerate(R.CLASSES):
        if k in by:
            classes.append({"id": name, "k": k, "name": name.capitalize(), "n": by[k]["k_valid"], "objects": by[k]["n_objects"]})
    cur = next((c for c in classes if c["id"] == cls), classes[0])
    o = R.objects()
    sub = o[(o.label == cur["k"]) & (o.n_present >= 2)].nlargest(400, "u")
    sub = sub.drop_duplicates("image_id").head(12)
    hardest = [{"image_id": r.image_id, "x1": float(r.x1), "y1": float(r.y1), "x2": float(r.x2), "y2": float(r.y2), "u": round(float(r.u), 2),
                "n_present": int(r.n_present), "night": bool(R.images().loc[r.image_id, "timeofday"] == "night")} for r in sub.itertuples()]
    allu = o.loc[o.label == cur["k"], "u"].to_numpy()
    return {"classes": classes, "class": cur, "total": ct["concepts"], "cover": ct["cover"], "h_min": ct["h_min"], "hardest": hardest,
            "u_hist": np.histogram(allu, bins=20, range=(0, 1))[0].tolist(), "u_mean": round(float(allu.mean()), 3),
            "seen_by_all": round(float((o.loc[o.label == cur["k"], "n_present"] == 3).mean() * 100), 1),
            "seen_by_one": round(float((o.loc[o.label == cur["k"], "n_present"] == 1).mean() * 100), 1)}


# ---------- review ----------

def _list_frame(list_name: str) -> pd.DataFrame:
    ids = R.selection(list_name)
    sc = R.scores().loc[ids, ["s_cmt"]]
    if _is_project():  # no weather or time of day in a new folder: brightness stands in for night
        im = pd.DataFrame({"timeofday": np.where(R.images().loc[ids, "dark"], "night", "daytime"), "weather": "clear"}, index=ids)
    else:
        im = R.images().loc[ids, ["timeofday", "weather"]]
    rare = set(R.objects().loc[R.objects().label.isin([6, 7]), "image_id"])
    df = sc.join(im)
    df["rare"] = df.index.isin(rare)
    return df.sort_values("s_cmt", ascending=False)


def _fmt_pred(g: pd.DataFrame | None, box, name: str):
    if g is None or not len(g):
        return "—"
    ov = R.iou(np.array(box), g[["x1", "y1", "x2", "y2"]].to_numpy())
    ok = (ov >= 0.5) & (g.score.to_numpy() >= 0.05)
    if not ok.any():
        return "—"
    r = g[ok].sort_values("score", ascending=False).iloc[0]
    cls = R.CLASSES[int(r.label)]
    return f"{r.score:.2f}" + ("" if cls == name else f" {cls}"), cls


def _to_view(iid: str, x1, y1, x2, y2) -> list[float]:
    """A box of the 1280x720 frame as percentages of the picture shown (a folder project shows the original, not the padded frame)."""
    if not _is_project():
        return [x1 / W_IMG * 100, y1 / H_IMG * 100, (x2 - x1) / W_IMG * 100, (y2 - y1) / H_IMG * 100]
    r = R.images().loc[iid]
    s, px, py = float(r["scale"]), float(r["pad_x"]), float(r["pad_y"])
    w, h = float(r["w"]), float(r["h"])
    a, b, c, d = (x1 - px) / s, (y1 - py) / s, (x2 - px) / s, (y2 - py) / s
    a, c = min(max(a, 0.0), w), min(max(c, 0.0), w)  # the part of a box that falls in the grey padding is not part of the picture
    b, d = min(max(b, 0.0), h), min(max(d, 0.0), h)
    return [a / w * 100, b / h * 100, max(c - a, 0.5) / w * 100, max(d - b, 0.5) / h * 100]


def _describe(iid: str, preds: dict):
    a, b = R.object_index().get(iid, (0, 0))
    o = R.objects().iloc[a:b]
    top = o.head(6)
    rows, boxes = [], []
    for r in top.itertuples():
        name = R.CLASSES[int(r.label)]
        cells, names = [], {name}
        for mid, _, _ in R.MEMBERS:
            got = _fmt_pred(preds.get(mid), (r.x1, r.y1, r.x2, r.y2), name)
            if got == "—":
                cells.append("—")
            else:
                cells.append(got[0]); names.add(got[1])
        label = " / ".join(sorted(names))
        rows.append([label[0].upper() + label[1:], *cells, round(float(r.u), 2)])
        boxes.append([*_to_view(iid, r.x1, r.y1, r.x2, r.y2), 1 if r.u >= 0.4 else 0])
    miss = int((top.n_present < 3).sum())
    cls_dis = int((top.jsd_n >= 0.3).sum())
    bits = []
    if miss:
        bits.append(f"{miss} of the {len(top)} most disputed objects are seen by only 1–2 of the 3 models")
    if cls_dis:
        bits.append(f"{cls_dis} get different classes from different models")
    reason = ("; ".join(bits) + ".") if bits else "The models roughly agree on the top objects; the image scores through its overall object count and box spread."
    return {"objects": int(len(o)), "rows": rows, "boxes": boxes, "reason": reason[0].upper() + reason[1:]}


@app.get("/api/review")
def review(lst: str = Query(DEFAULT_LIST, alias="list"), filter: str = "all", page: int = 1, size: int = 12):
    if _mock():
        return MK.review(STATE["mock_removed"], filter, page, size)
    if _is_project():
        if lst not in R.manifest():
            lst = next((n for n in R.manifest() if R.method_of(n) == "obj-cmt"), next(iter(R.manifest())))
    else:
        _need_bdd_view()
    if lst not in R.manifest():
        raise HTTPException(404, "unknown list")
    df = _list_frame(lst)
    removed = _removed()
    keep = {"night": df.timeofday == "night", "day": df.timeofday == "daytime", "rare": df.rare, "out": df.index.isin(removed)}.get(filter)
    sub = df[keep] if keep is not None else df
    pages = max(1, -(-len(sub) // size))
    page = min(max(page, 1), pages)
    chunk = sub.iloc[(page - 1) * size: page * size]
    preds = R.member_preds(list(chunk.index))
    imgs = []
    for iid, r in chunk.iterrows():
        d = _describe(iid, preds[iid])
        tags = [r.timeofday.capitalize() if r.timeofday != "daytime" else "Day"]
        if r.weather in ("rainy", "snowy", "foggy"):
            tags.append(r.weather.capitalize())
        if r.rare:
            tags.append("Motorcycle / bicycle")
        imgs.append({"id": iid, "score": round(float(r.s_cmt), 2), "objects": d["objects"], "tags": tags, "night": bool(r.timeofday == "night"),
                     "rare": bool(r.rare), "boxes": d["boxes"], "rows": d["rows"], "reason": d["reason"], "removed": iid in removed})
    if _is_project():
        cur_c, ref_c = _class_counts(lst), _class_counts(f"rnd-s0_{R.budget_of(lst)}")
        cb = [{"name": c.capitalize(), "boxes": int(cur_c.get(k, 0)), "ratio": round(cur_c.get(k, 0) / ref_c[k], 2)} for k, c in enumerate(R.CLASSES) if ref_c.get(k, 0) >= 5]
        ct = {"concepts": 0, "cover": 0}
    else:
        st = R.stats()
        ref = st.loc[f"rnd-s0_{R.budget_of(lst)}"]
        cur = st.loc[lst]
        names = [("Car", ["car"]), ("Pedestrian", ["pedestrian"]), ("Truck · Bus", ["truck", "bus"]), ("Bicycle", ["bicycle"]), ("Rider", ["rider"]), ("Motorcycle", ["motorcycle"])]
        cb = []
        for label, cs in names:
            n = int(sum(cur[f"n_{c}"] for c in cs)); n0 = int(sum(ref[f"n_{c}"] for c in cs))
            cb.append({"name": label, "boxes": n, "ratio": round(n / n0, 2)})
        ct = concept_table()
    return {"images": imgs, "list": lst, "name": R.METHODS[R.method_of(lst)]["name"], "removed": len(removed & set(df.index)), "total": len(df), "matching": len(sub),
            "page": page, "pages": pages, "class_boxes": cb, "sha": R.manifest()[lst]["sha256"][:12],
            "coverage": {"covered": ct["concepts"], "total": ct["concepts"], "after": ct["cover"]} if (R.method_of(lst) == "obj-cmt" and ct["concepts"]) else None,
            "lists": [l for l in R.manifest() if l.endswith(f"_{R.budget_of(lst)}" if _is_project() else "_10000")], "project": _is_project()}


@app.post("/api/review/{image_id}/toggle")
def toggle_image(image_id: str):
    if _mock():
        STATE["mock_removed"] ^= {image_id}
        return {"removed": len(STATE["mock_removed"]), "is_removed": image_id in STATE["mock_removed"]}
    if _is_project():
        if image_id not in set(R.splits()["U"]):
            raise HTTPException(404, "unknown image")
        cur = _removed() ^ {image_id}
        _set_removed(cur)
        return {"removed": len(cur), "is_removed": image_id in cur}
    _need_bdd_view()
    STATE["removed"] ^= {image_id}
    return {"removed": len(STATE["removed"]), "is_removed": image_id in STATE["removed"]}


# ---------- labeling & export ----------

@wscache
def _labeling_rows():
    o = R.objects()
    oi = R.object_index()
    st = R.stats()
    rows = []
    for name, meta in R.manifest().items():
        if not name.endswith("_10000"):
            continue
        ids = R.selection(name)
        n_obj = n_agree = 0
        for i in ids:
            a, b = oi.get(i, (0, 0))
            n_obj += b - a
            n_agree += int((o.n_present.to_numpy()[a:b] == 3).sum())
        rows.append({"list": name, "name": R.METHODS[R.method_of(name)]["name"], "images": int(meta["n"]), "boxes": int(st.loc[name].n_boxes), "sha": meta["sha256"],
                     "agreed_pct": round(n_agree / max(n_obj, 1) * 100, 1)})
    return rows


def _labels_index(ws) -> dict | None:
    f = ws.root / "labels" / "index.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


@app.get("/api/labeling")
def labeling():
    if _mock():
        return MK.labeling()
    if _is_project():
        w = R.ws()
        budgets = _project_budgets()
        if not budgets:
            raise NoData("no selection lists yet")
        b = budgets[-1]
        st = R.stats()
        rows = []
        removed = _removed()
        for name, meta in R.manifest().items():
            if R.budget_of(name) != b or name.startswith(("rnd-s1", "rnd-s2")):
                continue
            ids = R.selection(name)
            row = st.loc[name]
            rows.append({"list": name, "name": R.METHODS[R.method_of(name)]["name"], "images": int(meta["n"]), "removed": len(removed & set(ids)),
                         "boxes": int(row.n_objects), "sha": meta["sha256"]})
        idx = _labels_index(w)
        return {"project": True, "budget": b, "rows": rows, "control": f"rnd-s0_{b}", "labels": idx, "gt": (w.root / "gt" / "gt.parquet").exists(),
                "gt_cover": {"V": PL.gt_covers(w.root, "V"), "T": PL.gt_covers(w.root, "T")}, "models": PL.models_exist(w.root),
                "trained": PL.trained_lists(w.root), "labeled": list((idx or {}).get("lists") or {})}
    _need_bdd_view()
    return {"rows": _labeling_rows()}


def _project_export(list_name, fmt: str, prefill: bool, agree: int = 3, with_control: bool = True):
    """What the labelers receive: the chosen list(s) and their random control, minus the images the reviewer removed.
    `list_name` is one name or several; the file is named after the first, or "package" for several."""
    import labels as LB
    w = R.ws()
    ids_by = LB.package_ids(w.root, list_name, _removed(), with_control)
    if not isinstance(list_name, str):
        list_name = list_name[0] if len(list_name) == 1 else "package"
    if fmt == "txt":
        ids = list(dict.fromkeys(i for g in ids_by.values() for i in g))
        return Response("\n".join(ids) + "\n", media_type="text/plain", headers={"Content-Disposition": f"attachment; filename={list_name}_package.txt"})
    im = R.images()
    if fmt == "csv":
        order = list(dict.fromkeys(i for g in ids_by.values() for i in g))
        lines = ["image_id,file,path,width,height,lists"]
        for i in order:
            r = im.loc[i]
            lines.append(",".join(['"%s"' % x if "," in str(x) else str(x) for x in (i, r["file"], r["path"], r["w"], r["h"], "+".join(g for g, ids in ids_by.items() if i in ids))]))
        return Response("\n".join(lines) + "\n", media_type="text/csv", headers={"Content-Disposition": f"attachment; filename={list_name}_package.csv"})
    if fmt == "json":
        pf = None
        if prefill:
            o = R.objects()
            pf = o[o.n_present >= agree]
        pack = LB.build_package(w.root, list(ids_by), _removed(), pf, im, with_control=False)
        return JSONResponse(pack, headers={"Content-Disposition": f"attachment; filename={list_name}_package_coco.json"})
    raise HTTPException(404, "format must be txt, csv or json")


@app.post("/api/projects/{pid}/labels/upload")
async def upload_labels(pid: str, request: Request, name: str = "labels.json"):
    """A labels file chosen in the browser, kept inside the project. Returns what was found in it, so the page can say what it is."""
    import labels as LB
    p = _project(pid)
    if p["kind"] != "workspace" or p["archived"]:
        raise HTTPException(409, "This project cannot take labels.")
    body = await request.body()
    if not body:
        raise HTTPException(400, "The file is empty.")
    if len(body) > 300 * 2**20:
        raise HTTPException(413, "The file is larger than 300 MB.")
    dst = PL.ws_root(p) / "labels" / "incoming"
    dst.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", Path(name).name)[:60] or "labels.json"
    f = dst / f"{uuid.uuid4().hex[:8]}_{safe}"
    f.write_bytes(body)
    try:
        d = LB.read_coco(f)
    except LB.LabelError as e:
        f.unlink(missing_ok=True)
        raise HTTPException(422, str(e))
    return {"path": str(f), "images": len(d["images"]), "annotations": len(d["annotations"]), "categories": [c.get("name") for c in d["categories"]][:100]}


@app.post("/api/projects/{pid}/testlabels")
def import_test_labels(pid: str, body: dict):
    """Labels for the validation and test images (the models are checked on them). The file must hold every one of those images."""
    import labels as LB
    p = _project(pid)
    if p["kind"] != "workspace" or p["archived"]:
        raise HTTPException(409, ["This project cannot take labels."])
    ws = PL.ws_root(p)
    if not (ws / "splits" / "T.txt").exists():
        raise HTTPException(409, ["Import the pictures first."])
    if PL.models_exist(ws):
        raise HTTPException(409, ["Models were already trained on these labels. Remove the trained models first (Run pipeline, Train model, Remove trained models), then change the test labels."])
    f = Path(str(body.get("path") or ""))
    if not f.is_file():
        raise HTTPException(409, ["The labels file was not found. Choose it again."])
    try:
        idx = LB.import_labels(ws, "testset", f, [])
    except LB.LabelError as e:
        raise HTTPException(422, str(e))
    P.forget_workspace(pid)
    return {"gt": idx["gt"]}


@app.post("/api/projects/{pid}/models/reset")
def reset_models(pid: str):
    p = _project(pid)
    try:
        return PL.reset_models(p)
    except PL.Refused as e:
        raise HTTPException(409, [str(e)])


@app.get("/api/evaluation")
def evaluation_of_project():
    """The measured result of a folder project: every model on its test images, and each method against the random control."""
    if not _is_project():
        raise HTTPException(404, "only folder projects have this")
    ws = R.ws().root
    arms = PL._arms_safe(ws)
    res = PL.eval_results(ws)
    names = {}
    for a in arms:
        try:
            names[a] = R.METHODS[R.method_of(a)]["name"]
        except Exception:  # noqa: BLE001 - an unknown list name is shown as it is
            names[a] = a
    return {"arms": {a: PL.arm_state(ws, a) for a in arms}, "names": names, "control": next((a for a in arms if a.startswith("rnd-s0")), None),
            "results": res, "comparisons": PL.comparisons(res), "gt": {"V": PL.gt_covers(ws, "V"), "T": PL.gt_covers(ws, "T")}}


@app.get("/api/package.{fmt}")
def export_package(fmt: str, lists: str = "", prefill: int = 0, agree: int = 3):
    """One package for several lists at once: the images of every list given (each once), and the random control unless it already
    has a trained model (then its labels are kept and it is not sent again)."""
    if not _is_project():
        raise HTTPException(404, "only folder projects have this")
    names = list(dict.fromkeys(x for x in lists.split(",") if x))
    man = R.manifest()
    bad = [n for n in names if n not in man]
    if not names or bad:
        raise HTTPException(404, f"unknown list: {', '.join(bad) or '(none given)'}")
    import labels as LB
    controls = {LB.control_list(n) for n in names if not n.startswith(LB.CONTROL)} | {n for n in names if n.startswith(LB.CONTROL)}
    if len(controls) > 1:
        raise HTTPException(409, "The lists have different sizes: a package holds lists of one size.")
    ctrl = controls.pop()
    trained = set(PL.trained_lists(R.ws().root))
    send = [n for n in names if n not in trained and not n.startswith(LB.CONTROL)] + ([ctrl] if ctrl not in trained and ctrl in man else [])
    if not send:
        raise HTTPException(409, "Every one of these lists already has a trained model: there is nothing new to label.")
    return _project_export(send, fmt, bool(prefill), min(max(agree, 1), 3), with_control=False)


@app.get("/api/export/{list_name}.{fmt}")
def export(list_name: str, fmt: str, prefill: int = 0, agree: int = 3):
    if _is_project() and list_name == "_test":
        import labels as LB
        w = R.ws()
        order = LB.test_package_ids(w.root)
        if fmt == "txt":
            return Response("\n".join(order) + "\n", media_type="text/plain", headers={"Content-Disposition": "attachment; filename=test_images.txt"})
        if fmt == "csv":
            im = R.images()
            lines = ["image_id,file,path,width,height"] + [f"{i},{im.at[i, 'file']},{im.at[i, 'path']},{im.at[i, 'w']},{im.at[i, 'h']}" for i in order]
            return Response("\n".join(lines) + "\n", media_type="text/csv", headers={"Content-Disposition": "attachment; filename=test_images.csv"})
        if fmt == "json":
            return JSONResponse(LB.build_test_package(w.root, R.images()), headers={"Content-Disposition": "attachment; filename=test_images_coco.json"})
        raise HTTPException(404, "format must be txt, csv or json")
    if _is_project() and list_name in R.manifest():
        return _project_export(list_name, fmt, bool(prefill), min(max(agree, 1), 3))
    _need_bdd_view()
    if list_name not in R.manifest():
        raise HTTPException(404, "unknown list")
    ids = R.selection(list_name)
    if fmt == "txt":
        return Response("\n".join(ids) + "\n", media_type="text/plain", headers={"Content-Disposition": f"attachment; filename={list_name}.txt"})
    if fmt == "csv":
        im = R.images().loc[ids]
        csv = "image_id,file\n" + "\n".join(f"{i},{f}" for i, f in zip(im.index, im.file)) + "\n"
        return Response(csv, media_type="text/csv", headers={"Content-Disposition": f"attachment; filename={list_name}.csv"})
    if fmt == "json":
        im = R.images().loc[ids]
        bx = R.boxes()
        bx = bx[bx.image_id.isin(set(ids))].reset_index(drop=True)
        n = {iid: k + 1 for k, iid in enumerate(ids)}
        coco = {"info": {"description": f"BDD100K ground truth for {list_name} (stands in for labeler output)"},
                "images": [{"id": n[i], "file_name": f, "width": W_IMG, "height": H_IMG} for i, f in zip(im.index, im.file)],
                "categories": [{"id": k, "name": c} for k, c in enumerate(R.CLASSES)],
                "annotations": [{"id": j + 1, "image_id": n[r.image_id], "category_id": int(r.label), "bbox": [float(r.x1), float(r.y1), float(r.x2 - r.x1), float(r.y2 - r.y1)],
                                 "area": float(r.area), "iscrowd": 0} for j, r in enumerate(bx.itertuples())]}
        return JSONResponse(coco, headers={"Content-Disposition": f"attachment; filename={list_name}_coco.json"})
    raise HTTPException(404, "format must be txt, csv or json")


# ---------- evaluate ----------

@wscache
def _q5_methods() -> pd.DataFrame:
    q5 = R.table("Q5_methods.csv")
    if q5.empty:
        raise NoData("no trained-model results for this project yet")
    q5 = q5.set_index("method")
    q5d = R.table("Q5d_methods.csv")
    if not q5d.empty:  # Q5d methods share the Q5 columns; RND is already in Q5
        q5d = q5d.set_index("method")
        q5 = pd.concat([q5, q5d.drop(index=["RND", "CMT-DIV", "DIV-CMT"], errors="ignore")[q5.columns.intersection(q5d.columns)]])
    return q5


def _csv(name: str) -> pd.DataFrame:
    return R.table(name)


def _f(x, k=2):
    return None if pd.isna(x) else round(float(x), k)


def _s(x):
    return None if pd.isna(x) else str(x)


def _verdict(nm: str):
    """Pre-registered verdict for a Q5 method (Holm family), or the exploratory Q5d / DIV-CMT result."""
    for name, exploratory in (("Q5_H1_family.csv", False), ("Q5d_vs_rnd.csv", True), ("Q5b_divcmt.csv", True)):
        d = _csv(name)
        if d.empty:
            continue
        h = d[(d.A == nm) & (d.B == "RND") & (d.metric == "mAP")]
        if len(h):
            r = h.iloc[0]
            return {"delta": _f(r.delta), "ci": [_f(r.ci_low), _f(r.ci_high)], "p_holm": _f(r.get("p_holm"), 3), "p": _f(r.p, 3),
                    "verdict": None if name == "Q5b_divcmt.csv" else _s(r.get("verdict")), "exploratory": exploratory}
    return None


def _no_train(nm: str):
    for name in ("Q5_sensitivity_no_train.csv", "Q5d_sensitivity_no_train.csv"):
        d = _csv(name)
        if d.empty:
            continue
        h = d[(d.A == nm) & (d.B == "RND") & (d.metric == "mAP_no_train")]
        if len(h):
            r = h.iloc[0]
            return {"map": _f(r.A_value), "rnd": _f(r.B_value), "delta": _f(r.delta), "ci": [_f(r.ci_low), _f(r.ci_high)],
                    "p_holm": _f(r.p_holm, 3), "verdict": _s(r.verdict)}
    return None


METRIC_LABEL = {"mAP": "mAP", "mAP_night": "Night", "mAP_rainy_snowy": "Rain / snow", "mAP_dense": "Crowded", "AP_rare": "Rare classes", "AP50": "AP50"}


def _q6():
    d = _csv("Q6_budget.csv")
    return [{"budget": int(b), "rows": [{"metric": METRIC_LABEL.get(r.metric, r.metric), "hard": _f(r.A_value), "random": _f(r.B_value), "delta": _f(r.delta),
                                         "ci": [_f(r.ci_low), _f(r.ci_high)], "p": _f(r.p, 3)} for r in g.itertuples()]}
            for b, g in d.groupby("budget")] if len(d) else []


def _h23():
    d = _csv("Q5_H2_H3.csv")
    return [{"id": r.hypothesis, "a": r.A, "b": r.B, "delta": _f(r.delta), "ci": [_f(r.ci_low), _f(r.ci_high)], "p_holm": _f(r.p_holm, 3), "verdict": r.verdict}
            for r in d.itertuples()]


@app.get("/api/evaluate")
def evaluate(method: str = "obj-cmt"):
    if _mock():
        return MK.evaluate(method)
    _need_bdd_view()
    rows = [r for r in method_table(10000) if r["map"] is not None]
    rnd = next(r for r in rows if r["id"] == "rnd")
    sl = R.slices_vs_rnd()
    for r in rows:
        r["delta"] = round(r["map"] - rnd["map"], 2) if r["id"] != "rnd" else None
        nm = CSV_NAME.get(r["id"])
        hit = sl[(sl.A == nm) & (sl.metric == "mAP")] if nm else sl.iloc[0:0]
        if nm is None and r["id"] in Q5D_NAME and R.table_exists("Q5d_vs_rnd.csv"):
            d5 = R.table("Q5d_vs_rnd.csv")
            hit = d5[d5.A == Q5D_NAME[r["id"]]]
        r["ci"] = [round(float(hit.ci_low.iloc[0]), 2), round(float(hit.ci_high.iloc[0]), 2)] if len(hit) else None
        r["exploratory"] = r["badge"] == "Exploratory"
    sel = next((r for r in rows if r["id"] == method), rows[0])
    q5 = _q5_methods()
    nm = CSV_NAME.get(sel["id"]) or Q5D_NAME.get(sel["id"])
    slices = None
    if nm in q5.index:
        pairs = [("Whole test set", "mAP"), ("Night", "mAP_night"), ("Rain / snow", "mAP_rainy_snowy"), ("Crowded", "mAP_dense"), ("Rare classes", "AP_rare")]
        slices = [[lab, float(q5.loc["RND", col]), float(q5.loc[nm, col])] for lab, col in pairs]
    runs = R.runs()
    pc = R.per_class_q5()
    classes = None
    if nm in pc.columns:
        classes = [[c.capitalize(), float(pc.loc[c, "RND"]), float(pc.loc[c, nm])] for c in R.CLASSES]
    else:
        mine = runs[runs.list.isin([f"{sel['id']}_10000"])]
        if len(mine) and "AP_cls0" in mine:
            classes = [[c.capitalize(), float(pc.loc[c, "RND"]), round(float(mine[f"AP_cls{k}"].mean()), 2)] for k, c in enumerate(R.CLASSES)]
    rnd_night = float(q5.loc["RND", "mAP_night"])
    below = [r["name"] for r in rows if r["id"] in ("cmt", "cmt-div", "div-cmt", "cnt") and float(q5.loc[CSV_NAME[r["id"]], "mAP_night"]) < rnd_night]
    return {"methods": rows, "selected": sel["id"], "slices": slices, "classes": classes, "curve": budget_curve(),
            "test": _verdict(nm) if nm else None, "no_train": _no_train(nm) if nm else None, "q6": _q6(), "h23": _h23(),
            "night_below": below, "n_rnd_seeds": rnd["seeds"],
            "runs": [{"list": r.list, "run": r.run, "seed": int(r.seed), "map": round(float(r.mAP), 2), "phase": r.phase} for r in runs.sort_values(["list", "seed"]).itertuples()]}


# ---------- findings (limits, wrong predictions) ----------

FINDINGS = {
    "headline": [
        ["Main hypothesis not confirmed", "Hard-then-diverse (CMT-DIV) beat random by +0.43 mAP [−0.31, +0.69], below the 0.5 margin fixed in advance. The verdict is “not distinguishable”."],
        ["Committee disagreement is not separated from box count", "Picking the images with the most objects (CNT) does as well as CMT-DIV (−0.10 [−0.37, +0.20])."],
        ["One model's uncertainty is a bad signal", "ENT is 2.30 mAP below random [−3.12, −2.00] and fills the list with 85.5% night images."],
        ["The gain is small and sits in crowded scenes and rare classes", "+0.76 on the 10% most crowded images and +1.04 on rare classes. Night images get worse, not better."],
        ["Small budgets benefit more", "At 2,500 images CMT-DIV beats random by +1.66 [+1.29, +2.04]; at 5,000 and 10,000 it is not distinguishable. One seed per cell."],
        ["Best exploratory lead: object-concept coverage", "OBJ-CMT is +1.16 [+0.69, +1.71] over random, both seeds above. It was designed after the main results were known, so it is not confirmed."],
    ],
    "wrong": [
        ["CMT-DIV beats random by more than 0.5", "Wrong (+0.43)"],
        ["Disagreement has value beyond counting boxes (H2)", "Not shown"],
        ["The advantage is larger on night images (H4)", "Wrong: hard-image selectors are below random at night. The COCO committee misses objects at night together, so it does not disagree."],
        ["DIV-CMT: boxes per image fall to 19–22", "Wrong (23.2)"],
        ["DIV-CMT: better night mAP than CMT-DIV", "Not confirmed (+0.16 [−0.39, +0.85])"],
        ["DIV-CMT-S: overlap with DIV-CMT below 50%", "Wrong (81%)"],
        ["DIV-CMT-H: within ±0.5 of DIV-CMT", "Wrong (−0.76)"],
        ["DIV-E: a clearly different diversity list", "Wrong: overlap 18.8% vs 17.3% from a seed change, stopped by the pre-set rule"],
    ],
    "limits": [
        ["Intervals cover test-image sampling only", "They do not include run-to-run training noise. That is controlled by the margin and the “every seed above” rule. Most methods have 1–2 seeds; every Q6 cell has 1."],
        ["The validation set has only 2 train boxes", "Train AP jumps between 0 and 60 on it, so validation mAP is skewed (OBJ-CMT reads 34.7 against about 28 for others) and checkpoint choice is affected. All conclusions use the test set. The test set has 13 train boxes, so the 10-class intervals are also wide; the 9-class view is shown as a check, not as the main result."],
        ["k-means lists are not reproducible across hardware", "Re-running seed 0 on another machine matched only 30% of the locked DIV list. Results are unaffected because every list was locked with a SHA-256 hash before training, but re-running the algorithm elsewhere will not give the same list."],
        ["Exploratory methods were chosen after seeing test results", "DIV-CMT and the four Q5d methods were added after Q5. One configuration each, no tuning, but test-set selection risk remains. They need a new pre-registration and a re-run to be confirmed."],
        ["One dataset, one downstream model, one main budget", "It is unknown whether the findings carry over to other data or detectors."],
        ["Box count is not fully controlled", "OBJ-CMT, CNT and CMT-DIV at 2,500 images carry more boxes than random. A same-box-count control exists only for CMT-DIV at 10,000."],
        ["Metric tool", "mAP was computed with pycocotools, not faster-coco-eval as pre-registered. Same COCO definition, applied to every run."],
    ],
}


def _project_findings():
    """What this project's own run shows, and what it cannot show. Built from the real files, so it changes when the run does."""
    p = P.get(P.STATE["current"])
    ws = R.ws().root
    st = _stage_map(p)
    sp = R.splits()
    sc = R.scores()
    res = PL.eval_results(ws)
    headline, wrong, limits = [], [], []
    s = sc.s_cmt.to_numpy()
    top = max(1, len(s) // 5)
    headline.append(["The committee separates easy from hard images", f"Difficulty runs from {np.min(s):.2f} to {np.max(s):.2f}; the hardest fifth ({top} images) starts at {np.sort(s)[-top]:.2f}."])
    if _lists():
        b = _project_budgets()[-1]
        tab = _project_method_table(b)
        rnd = next((r for r in tab if r["id"] == "rnd"), None)
        obj = next((r for r in tab if r["id"] == "obj-cmt"), None)
        if rnd and obj:
            headline.append(["What the lists contain", f"At {b} images, Object-concept coverage holds {obj['boxes']} committee objects ({obj['gt']:.1f} per image) against {rnd['boxes']} ({rnd['gt']:.1f} per image) for a random list, and {obj['night']:.0f}% dark images against {rnd['night']:.0f}%."])
    cmp = PL.comparisons(res)
    if res and res.get("arms") and cmp:
        arms = res["arms"]
        ctrl = res.get("control") or next(n for n in arms if n.startswith("rnd-s0"))
        c = arms[ctrl]
        parts = [f"{m} {arms[m]['mAP'] * 100:.2f} mAP ({d['mAP'] * 100:+.2f})" for m, d in sorted(cmp.items(), key=lambda kv: -kv[1]["mAP"])]
        eps = sorted({v["epochs"] for v in arms.values()})
        headline.append(["Measured result", f"Against random {ctrl} at {c['mAP'] * 100:.2f} mAP on {res['n_test_images']} test images: " + "; ".join(parts)
                         + f", after {eps[0]} epoch{'' if eps[0] == 1 else 's'} each." if len(eps) == 1 else
                         f"Against random {ctrl} at {c['mAP'] * 100:.2f} mAP on {res['n_test_images']} test images: " + "; ".join(parts) + f", after {' to '.join(str(e) for e in (eps[0], eps[-1]))} epochs."])
        big = max(abs(d["mAP"]) for d in cmp.values()) * 100
        wrong.append(["A chosen list should beat a random list", "Not shown by this run: one training run per list on a small test set cannot separate a real difference from noise. Re-run with more epochs and more images before trusting the sign."]
                     if big < 3 else ["A chosen list should beat a random list", f"The largest gap is {big:.2f} mAP on one run each; repeat the run (another random list) before reading it as an effect."])
        if len(cmp) > 1:
            limits.append(["Several methods, one random list", "Every method is compared with the same random model, so a lucky or unlucky random run moves all the gaps together. Rank the methods by their own mAP, not only by the gap."])
        unfair = [m for m, d in cmp.items() if not d["same_epochs"]]
        if unfair:
            limits.append(["Some models trained for a different number of epochs than the random one", f"{', '.join(unfair)}: the comparison is unfair until they have the same count. Train them to the same number."])
    else:
        wrong.append(["Nothing was predicted in advance for this project", "There is no trained and scored model yet, so there is no result to judge. Train the lists, then evaluate."])
    limits += [
        ["One run per list", "No repeat seeds and no confidence interval: a single training run changes by several mAP points on its own."],
        ["Small test set", f"{len(sp['T'])} test images ({len(sp['V'])} for validation). Rare classes may have only a handful of boxes."],
        ["The committee cannot see some classes", "Classes outside COCO (for example rider, traffic sign) are only selected indirectly, through scene and object similarity."],
        ["Short training", "A few epochs show that the model starts to learn, not which list teaches more."],
        ["Labels", "Training and scoring use the labels you imported; mistakes in them move the numbers."],
    ]
    return {"project": True, "headline": headline, "wrong": wrong, "limits": limits}


@app.get("/api/findings")
def findings():
    if _mock():
        return {"mock": True, "headline": [], "wrong": [], "limits": []}
    if _is_project():
        return _project_findings()
    return FINDINGS


# Serve the built frontend (npm run build) from the same port.
DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"
if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/{path:path}")
    def spa(path: str):
        if path == "api" or path.startswith("api/"):  # an unknown API address is a 404, not the app's page
            raise HTTPException(404, "no such API address")
        f = (DIST / path).resolve()
        inside = f.is_relative_to(DIST.resolve())  # never serve anything outside the built frontend
        target = f if path and inside and f.is_file() else DIST / "index.html"
        # The page names the hashed bundle of the last build: the browser must ask for it every time, or it keeps an old UI after a rebuild.
        return FileResponse(target, headers={"Cache-Control": "no-cache"} if target.suffix == ".html" else None)
