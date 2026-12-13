"""The pipeline of a folder project as a list of stages, each run by the job runner (docs/WEBAPP_PLAN.md, section 3).

A stage knows its dependencies, how to build its command, which files prove it finished, and a fingerprint of its inputs.
A stage whose input fingerprint changed since its last successful job is "stale". Stages that are planned but not built yet
are listed too (so the whole flow is visible), but cannot be run.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import jobs as J
import machine as M
import runtimes as RT
import manifests as MF
import migrations as MG
import projects as P

BACKEND = Path(__file__).resolve().parent


@dataclass
class Stage:
    key: str
    label: str
    desc: str
    needs: tuple[str, ...] = ()
    where: str = "CPU"
    available: bool = True
    note: str = ""  # why a planned stage cannot run yet
    build: Callable[[dict, Path, dict], dict] | None = None  # (project, workspace, params) -> {argv, env, cwd, retry_env, timeout_s}
    outputs: Callable[[Path], list[Path]] = lambda ws: []
    fingerprint: Callable[[dict, Path], str] = lambda p, ws: ""
    on_done: Callable[[dict, Path, dict], None] | None = None  # project, workspace, job
    on_fail: Callable[[dict, Path, dict], None] | None = None
    options: Callable[[dict, Path], dict] | None = None  # settings the user may pass to the run, with defaults and limits
    env: str = ""  # what runs it, in a few words (shown on the node)
    facts: Callable[[dict, Path, dict | None], list] | None = None  # [(label, value)] about what the stage produced, from its files and last job
    atomic: bool = False  # a failed or stopped run leaves the previous outputs untouched and live, so later stages stay valid


def _sha(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------------------------- stage 0: import
def _ingest_build(p, ws, params):
    prm = p["ingest"]
    argv = _task("core", "ingest", "--source", p["source"]["uri"], "--workspace", str(ws),
            "--test-frac", str(prm["test_frac"]), "--val-frac", str(prm["val_frac"]), "--seed", str(prm["seed"]))
    if not p["source"].get("recursive", True):
        argv.append("--no-recursive")
    return {"argv": argv, "cwd": ws, "timeout_s": 6 * 3600}


def _ingest_done(p, ws, job):
    s = json.loads((ws / "project.json").read_text(encoding="utf-8"))
    c = s["counts"]
    with P._LOCK:
        p.pop("error", None)
        p["stage"], p["progress"], p["test_set"], p["val_set"] = "scoring", 0, c["T"], c["V"]
        p["stats"].update(pool_total=s["found"], available=c["U"], labeled=0)
        p["updated"] = P._today()
        P.save()
    P.forget_workspace(p["id"])  # tables changed on disk: drop the cached reader


def _stage_failed(p, ws, job):
    with P._LOCK:
        p["error"] = job.get("error") or f"job {job['state']}"
        p["updated"] = P._today()
        P.save()


# ---------------------------------------------------------------------------------------------- stages 1 and 2: committee
REPO = BACKEND.parents[1]
MEMBERS = [("c1_frcnn", "torchvision", "Faster R-CNN", "two-stage CNN"), ("c2_yolox", "yolox", "YOLOX-m", "one-stage CNN"),
           ("c3_dfine", "dfine", "D-FINE-M", "DETR family")]


def _py(role: str) -> str:
    """Python for a role ("torchvision", "rfdetr", "core"...): a verified runtime, else the old dev venv (runtimes.py)."""
    return RT.python_for(role)[0]


def _task(role: str | None, task: str, *args: str, unbuffered: bool = False) -> list[str]:
    """A job is a task of the one worker entry point (python -m hardsel.worker <task>), run in the role's runtime.
    A step that needs the model runtime is refused with a clear reason when none is installed, instead of failing on import."""
    if role is not None and RT.config()["roles"].get(role, "ml") == "ml" and RT.python_for(role)[1] == "app":
        raise Refused("This step runs models and needs the model runtime, which is not installed yet. "
                      "Install it in Settings, Computer, Runtimes (or run: hardpick setup --ml auto).")
    return [sys.executable if role is None else _py(role), *(["-u"] if unbuffered else []), "-m", "hardsel.worker", task, *args]


worker_env = RT.worker_env  # what every job needs to find the app's code and resources


# The committee is ONE stage. research/scripts/20_score.py calibrates the three members against each other (count matching, fitted jointly
# on their scores over the same images) before it measures how much they disagree, so a member is not a unit of its own: the three
# prediction sets are only comparable when they come from one run, on the same images, with the same settings. There is no way to
# run one member or a pair; a failed run is resumed (the members it finished are kept, same run) or started over, never mixed.
COMMITTEE_FILES = ("U_orig_ws.parquet", "U_orig_ws.parquet.images.txt")


def _u_hash(ws: Path) -> str:
    return hashlib.sha256((ws / "splits" / "U.txt").read_bytes()).hexdigest()[:16]


def _committee_key(p, ws) -> str:
    """What one committee run is defined by: the pool, and each member's config file. Staged members are only kept under this key."""
    cfgs = []
    for m, venv, *_ in MEMBERS:
        f = REPO / "configs" / "models" / f"{m}.yaml"
        cfgs.append([m, venv, hashlib.sha256(f.read_bytes()).hexdigest()[:16] if f.exists() else ""])
    return _sha(_u_hash(ws), cfgs)


def _member_argv(member: str, venv: str, ws: Path) -> list[str]:
    """How one member is run inside the committee run; "{out}" is its staging folder (filled in by the committee script)."""
    return _task(venv, "predict", "--member", member, "--workspace", str(ws), "--out", "{out}")


def _committee_build(p, ws, params):
    plan = {"key": _committee_key(p, ws), "members": [{"key": m, "label": label, "argv": _member_argv(m, venv, ws)} for m, venv, label, _ in MEMBERS]}
    argv = _task("core", "committee", "--workspace", str(ws), "--plan", json.dumps(plan))
    if params.get("fresh"):
        argv.append("--fresh")
    return {"argv": argv, "cwd": REPO, "env": {"HARDSEL_PATH_RUNS": str(ws / "runs"), "HARDPICK_STRICT_PROGRESS": "1"},
            "retry_env": {"HARDPICK_BATCH_SCALE": "0.5"}, "timeout_s": 36 * 3600}


def _committee_outputs(ws: Path) -> list[Path]:
    return [ws / "cache" / m / "U_orig_ws.parquet" for m, *_ in MEMBERS] + [ws / "cache" / "committee.json"]


def committee_info(ws: Path) -> dict | None:
    try:
        return json.loads((ws / "cache" / "committee.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _staged(p, ws) -> list[str]:
    """Members an unfinished committee run already finished, under the current key: Resume keeps them."""
    nxt = ws / "cache" / "_next"
    if not nxt.exists():
        return []
    try:
        key = _committee_key(p, ws)
    except OSError:
        return []
    out = []
    for m, *_ in MEMBERS:
        try:
            st = json.loads((nxt / m / "stamp.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if st.get("key") == key and all((nxt / m / f).exists() for f in COMMITTEE_FILES):
            out.append(m)
    return out


def migrate_committee(p: dict, ws: Path) -> bool:
    """A workspace made before the committee became one stage has three done `predict_<member>` jobs and their caches. If they
    all ran on the current pool, record them as one done committee run, so nothing downstream turns stale. Returns True if it did."""
    jd = ws / "jobs"
    if not jd.exists() or J.list_jobs(jd, "committee", limit=1):
        return False
    try:
        key, u = _committee_key(p, ws), _u_hash(ws)
    except OSError:
        return False
    olds = {}
    for m, *_ in MEMBERS:
        j = next((x for x in J.list_jobs(jd, f"predict_{m}") if x["state"] == "done"), None)
        if not j or j.get("input_fp") != u or (j.get("params") or {}).get("limit") or not (ws / "cache" / m / "U_orig_ws.parquet").exists():
            return False  # a member is missing, ran on another pool, or on part of it: there is no whole committee run to record
        olds[m] = j
    stats = {m: {**(j.get("metrics") or {}), "job": j["id"]} for m, j in olds.items()}
    t0 = min(j.get("started_at") or j["queued_at"] for j in olds.values())
    t1 = max(j.get("finished_at") or 0 for j in olds.values())
    jid = J.new_id()
    J._atomic_write(ws / "cache" / "committee.json", {"run": jid, "key": key, "images": pool_size(ws), "members": stats,
                                                      "seconds": round(t1 - t0, 1), "finished": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t1)),
                                                      "migrated": True, "from_jobs": [j["id"] for j in olds.values()]})
    job = {"id": jid, "project": p["id"], "stage": "committee", "params": {"migrated": True}, "argv": [], "state": "done",
           "progress": {"done": 1, "total": 1, "message": "recorded from the three member runs"}, "queued_at": t0, "started_at": t0, "finished_at": t1,
           "exit_code": 0, "pid": None, "error": None, "input_fp": key, "attempt": 1, "timeout_s": None, "env": {}, "retry_env": None, "cwd": None,
           "metrics": {"members": stats}}
    J._atomic_write(jd / f"{jid}.json", job)
    (jd / f"{jid}.log").write_text("[committee] recorded from the member jobs " + ", ".join(j["id"] for j in olds.values())
                                   + " (made before the committee became one step)\n", encoding="utf-8")
    return True


def _file_sig(f: Path) -> list:
    st = f.stat()
    return [f.name, st.st_size, st.st_mtime_ns]


def _score_fp(p, ws):
    return _sha(_u_hash(ws), [_file_sig(ws / "cache" / m / "U_orig_ws.parquet") for m, *_ in MEMBERS])


def _score_build(p, ws, params):
    return {"argv": _task("core", "score", "--workspace", str(ws)), "cwd": REPO, "timeout_s": 6 * 3600}


def _read_metrics(ws: Path, job: dict) -> dict | None:
    for line in reversed(J.log_tail(ws / "jobs", job["id"], 400)):
        ev = J.HP.parse(line)
        if ev is not None and ev["type"] == "metrics":
            return ev.get("data")
    return None


def _store_metrics(ws, job):
    m = _read_metrics(ws, job)
    if m:
        job["metrics"] = m
        J._atomic_write(ws / "jobs" / f"{job['id']}.json", job)


def _committee_done(p, ws, job):
    _store_metrics(ws, job)
    with P._LOCK:  # the score step then makes it 100
        if p.get("stage") == "scoring":
            p["progress"] = 75
            P.save()


def _score_done(p, ws, job):
    with P._LOCK:
        p.pop("error", None)
        p["stage"], p["progress"], p["round"] = "ready", 100, 0
        p["updated"] = P._today()
        P.save()
    P.forget_workspace(p["id"])


def _embed_build(p, ws, params):
    return {"argv": _task("torchvision", "embed", "--workspace", str(ws)), "cwd": REPO,
            "env": {"HARDSEL_PATH_RUNS": str(ws / "runs")}, "retry_env": {"HARDPICK_BATCH_SCALE": "0.5"}, "timeout_s": 6 * 3600}


def _embed_fp(p, ws):
    return _sha(_u_hash(ws), _file_sig(ws / "scores" / "U_objects_ws.parquet"))


def _embed_done(p, ws, job):
    _store_metrics(ws, job)


def pool_size(ws: Path) -> int:
    return len((ws / "splits" / "U.txt").read_text(encoding="utf-8").split())


def budget_options(p: dict, ws: Path) -> dict:
    """Allowed and default number of images to label for this pool: at most half the pool (hard-then-diverse shortlists twice the budget)."""
    n = pool_size(ws)
    hi = max(5, n // 2)
    chosen = (p.get("select") or {}).get("budget")
    default = chosen if chosen and 5 <= chosen <= hi else max(5, min(int(p.get("round_budget") or 0) or hi, n // 5))
    return {"budget": {"min": 5, "max": hi, "default": int(default), "pool": n}}


def _select_budget(p, ws, params) -> int:
    o = budget_options(p, ws)["budget"]
    b = params.get("budget")
    b = o["default"] if b in (None, "") else b
    try:
        b = int(b)
    except (TypeError, ValueError):
        raise Refused("The number of images to label must be a whole number.")
    if not o["min"] <= b <= o["max"]:
        raise Refused(f"Choose between {o['min']} and {o['max']} images to label (half of the {o['pool']} images in the pool is the most this selection can use).")
    return b


def _locked_reason(ws: Path, key: str) -> str:
    """Why a finished stage cannot run again: later work depends on what it made. Empty when nothing does."""
    has = lambda d: (ws / d).exists() and any((ws / d).iterdir())  # noqa: E731
    if key in ("committee", "score", "embed") and ((ws / "labels" / "labels.parquet").exists() or has("models")):
        return ("Locked: the lists were chosen from these scores and then labeled. Running it again would change the scores "
                "under lists that can no longer change. Start a new project to score the pool again.")
    if key == "select" and (ws / "selections" / "manifest.json").exists():
        if (ws / "labels" / "labels.parquet").exists() or has("models"):  # an uploaded file waiting in labels/incoming does not lock them
            return "The lists are locked: labels were imported for them. Start a new project to select a different set."
    return ""


def _select_build(p, ws, params):
    b = _select_budget(p, ws, params)
    argv = _task("torchvision", "select", "--workspace", str(ws), "--budget", str(b))
    if (ws / "selections" / "manifest.json").exists():
        used = [d for d in ("labels", "models") if (ws / d).exists() and any((ws / d).iterdir())]
        if used:
            raise Refused(_locked_reason(ws, "select"))
        argv.append("--replace")
    (ws / "selections" / "concepts.json").unlink(missing_ok=True)  # the concept table of the Object concepts page belongs to the old lists
    with P._LOCK:
        p["select"] = {"budget": b}
        P.save()
    return {"argv": argv, "cwd": REPO, "env": {"HARDSEL_PATH_RUNS": str(ws / "runs")}, "timeout_s": 3600}


def _select_done(p, ws, job):
    with P._LOCK:  # the sidebar unlocks Selection, Review and Labeling from the project's stage: lists exist, so round 1 is open
        p["stage"], p["round"] = "active", 1
        p["updated"] = P._today()
        P.save()
    P.forget_workspace(p["id"])  # the lists on disk changed: drop what the viewers cached


def _select_fp(p, ws):
    return _sha(_file_sig(ws / "scores" / "U_scores_ws.parquet"), _file_sig(ws / "embeddings" / "U_dinov2_vits14.npy"),
                (p.get("select") or {}).get("budget"))


def _select_outputs(ws: Path) -> list[Path]:
    b = None
    try:
        b = json.loads((ws / "selections" / "manifest.json").read_text(encoding="utf-8"))
        names = [n for n in b["lists"]]
    except (OSError, ValueError, KeyError):
        return [ws / "selections" / "manifest.json"]
    return [ws / "selections" / "manifest.json", ws / "selections" / "stats.csv", *[ws / "selections" / f"{n}.txt" for n in names]]


def trained_lists(ws: Path) -> list[str]:
    """Lists that have a model folder: their labels are what the model was (or is being) trained on, so they stay as they are."""
    d = ws / "models"
    return sorted(x.name for x in d.iterdir() if x.is_dir() and x.name != "_images") if d.exists() else []


def _wanted_lists(params) -> list:
    """The methods asked for: `lists` (several), or `list` (one, as pages before several methods could be compared sent it)."""
    v = params.get("lists")
    if v is None:
        v = [params["list"]] if params.get("list") else []
    if isinstance(v, str):
        v = [x for x in v.split(",") if x]
    if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
        raise Refused("The lists must be given by name.")
    return list(dict.fromkeys(v))


def _labels_params(p, ws, params) -> dict:
    """source simulate|import, the file, and the chosen lists. Every list is compared with the one random control of the same size, which
    is added. Lists already trained stay in the comparison with the labels they were trained on (`keep`); the others are read from the file."""
    import labels as LB
    src = params.get("source")
    if src not in ("simulate", "import"):
        raise Refused('Choose "simulate" (a labelled COCO file stands in for the labelers) or "import" (the labelers\' file).')
    path = Path(str(params.get("path") or ""))
    if not str(params.get("path") or "") or not path.is_file():
        raise Refused("The labels file was not found. Upload it or give its full path.")
    names = _wanted_lists(params)
    mf = ws / "selections" / "manifest.json"
    lists = json.loads(mf.read_text(encoding="utf-8"))["lists"] if mf.exists() else {}
    trained = [t for t in trained_lists(ws) if t in lists]
    if not names and not trained:
        raise Refused("Choose at least one selection method.")
    for name in names:
        if name not in lists:
            raise Refused(f"{name} is not one of the locked lists.")
        if name.startswith("rnd-"):  # a random list compared with the random control says nothing about any method
            raise Refused("A random list is the control, not a method: choose the list of a selection method.")
    methods = list(dict.fromkeys([*[t for t in trained if not t.startswith(LB.CONTROL)], *names]))  # a trained method stays in the comparison
    if not methods:
        raise Refused("Choose at least one selection method.")
    controls = {LB.control_list(n) for n in methods}
    if len(controls) > 1:
        raise Refused("The chosen lists have different sizes. Choose lists of the same size: they share one random control.")
    ctrl = controls.pop()
    if ctrl not in lists:
        raise Refused(f"The random control list {ctrl} is missing: select again.")
    order = [n for n in lists if n in methods]  # the order of the manifest, so the same choice always gives the same arms
    keep = [n for n in [*order, ctrl] if n in trained]
    todo = [n for n in [*order, ctrl] if n not in trained]
    if not todo:
        raise Refused("Every chosen list already has a trained model, so there is nothing new to label. Tick another method to add it.")
    return {"source": src, "path": str(path), "lists": order, "list": order[0], "import": todo, "keep": keep}


def _labels_build(p, ws, params):
    for k in ("train", "evaluate"):  # training reads the labels and makes the model folders that decide which lists are kept
        j = _latest(p, k)
        if j and j["state"] in J.ACTIVE:
            raise Refused(f"{STAGES[k].label} is {j['state']}. Wait for it, or stop it, before importing labels.")
    q = _labels_params(p, ws, params)
    with P._LOCK:
        p["labels"] = q
        P.save()
    argv = _task("core", "labels", "--workspace", str(ws), "--mode", q["source"], "--path", q["path"], "--lists", ",".join(q["import"]))
    if q["keep"]:
        argv += ["--keep", ",".join(q["keep"])]
    return {"argv": argv, "cwd": ws, "timeout_s": 3600}


def _labels_fp(p, ws):
    return _sha((ws / "selections" / "manifest.json").read_bytes(), json.dumps(p.get("labels") or {}, sort_keys=True))


def _labels_done(p, ws, job):
    P.forget_workspace(p["id"])


# ---------------------------------------------------------------------------------------------- what each node shows
_FACT_CACHE: dict = {}


def _cached(key: tuple, make):
    if key not in _FACT_CACHE:
        if len(_FACT_CACHE) > 200:
            _FACT_CACHE.clear()
        _FACT_CACHE[key] = make()
    return _FACT_CACHE[key]


def _mt(f: Path):
    try:
        st = f.stat()
        return (str(f), st.st_size, st.st_mtime_ns)
    except OSError:
        return (str(f), 0, 0)


def _ingest_facts(p, ws, job):
    info = json.loads((ws / "project.json").read_text(encoding="utf-8"))
    c = info.get("counts", {})
    out = [("Folder", Path(info["source"]).name or info["source"]), ("Pictures read", f"{info.get('found', 0):,}"),
           ("Pool · validation · test", f"{c.get('U', 0):,} · {c.get('V', 0):,} · {c.get('T', 0):,}")]
    if c.get("excluded"):
        out.append(("Left out (unreadable or exact copies)", f"{c['excluded']:,}"))
    out += [("Near-duplicate groups", f"{info.get('near_duplicate_groups', 0):,}"), ("Dark pictures", f"{info.get('dark_pct', 0)}%")]
    if info.get("needs_letterbox"):
        out.append(("Resized into 1280×720 frame", f"{info['needs_letterbox']:,}"))
    return out


def _speed(job):
    m = (job or {}).get("metrics") or {}
    out = []
    if m.get("img_per_s"):
        out.append(("Speed", f"{m['img_per_s']:.1f} img/s"))
    if m.get("peak_vram_gb") is not None:
        out.append(("Peak GPU memory", f"{m['peak_vram_gb']:.2f} GB"))
    if m.get("batch_size"):
        out.append(("Batch size", str(m["batch_size"])))
    return out


def _committee_facts(p, ws, job):
    info = committee_info(ws) or {}
    out = [("Pictures, each seen by all three", f"{info.get('images', pool_size(ws)):,}"), ("Weights", "COCO pretrained, no labels")]
    for m, _, label, _ in MEMBERS:
        s = (info.get("members") or {}).get(m) or {}
        bits = []
        if s.get("dets_per_img") is not None:
            bits.append(f"{s['dets_per_img']:.1f} boxes/picture")
        if s.get("img_per_s"):
            bits.append(f"{s['img_per_s']:.1f} img/s")
        if s.get("peak_vram_gb") is not None:
            bits.append(f"{s['peak_vram_gb']:.2f} GB")
        out.append((label, " · ".join(bits) or "done"))
    if info.get("migrated"):
        out.append(("Recorded", "from three member runs made before the committee became one step"))
    return out


def committee_options(p, ws) -> dict:
    """The committee node: each member's place in the run (done, kept from an unfinished run, running, waiting)."""
    j = _latest(p, "committee")
    staged = _staged(p, ws)
    live = j and j["state"] in J.ACTIVE
    n = max(1, pool_size(ws))
    at = None
    if live and j["state"] == "running" and (j.get("progress") or {}).get("total"):
        at = min(len(MEMBERS) - 1, int(j["progress"]["done"] // n))
    info = committee_info(ws) if not live else None
    members = []
    for k, (m, _, label, kind) in enumerate(MEMBERS):
        if live:
            st = "done" if (m in staged or (at is not None and k < at)) else "running" if k == at else "waiting"
        elif m in staged:
            st = "kept"
        elif j and j["state"] in ("failed", "cancelled", "interrupted"):
            st = "waiting"  # the unfinished run has not done this one (the committee still in use is the previous, whole run)
        elif info and m in (info.get("members") or {}):
            st = "done"
        else:
            st = "waiting"
        members.append({"key": m, "label": label, "kind": kind, "state": st})
    return {"committee": {"members": members, "kept": [] if live else staged}}


def _score_facts(p, ws, job):
    import pandas as pd
    f = ws / "scores" / "U_scores_ws.parquet"
    o = ws / "scores" / "U_objects_ws.parquet"

    def make():
        sc = pd.read_parquet(f, columns=["s_cmt"])["s_cmt"]
        ob = pd.read_parquet(o, columns=["p_max"])["p_max"]
        return [("Pictures scored", f"{len(sc):,}"), ("Objects the models group", f"{len(ob):,}"), ("Confident objects (≥ 0.5)", f"{int((ob >= 0.5).sum()):,}"),
                ("Mean disagreement", f"{sc.mean():.3f}"), ("Hardest fifth starts at", f"{sc.quantile(0.8):.3f}")]
    return _cached(("score", _mt(f), _mt(o)), make)


def _embed_facts(p, ws, job):
    m = (job or {}).get("metrics") or {}
    out = [("Model", "DINOv2 ViT-S/14 · 384 numbers per vector")]
    if m.get("n_images") is not None:
        out += [("Pictures embedded", f"{m['n_images']:,}"), ("Objects embedded", f"{m.get('n_objects', 0):,}")]
    return out + _speed(job)


def _select_facts(p, ws, job):
    mf = json.loads((ws / "selections" / "manifest.json").read_text(encoding="utf-8"))["lists"]
    n = pool_size(ws)
    b = next(iter(mf.values()))["budget"] if mf else 0
    return [("Images to label", f"{b:,} of {n:,}"), ("Lists locked", f"{len(mf)} (SHA-256 each)"), ("Methods", "random ×3, most objects, disagreement, uncertainty, diversity, hard-then-diverse, scene coverage, object concepts"),
            ("Which ones are labeled", "you tick them on the Labeling page; each is trained and compared with one random list of the same size"),
            ("Near-duplicates", "never in the same list")]


def _labels_facts(p, ws, job):
    idx = json.loads((ws / "labels" / "index.json").read_text(encoding="utf-8"))
    out = [("Source", "Simulated from a labelled file" if idx["mode"] == "simulate" else "The labelers' file"), ("Pictures", f"{idx['images']:,}"), ("Boxes", f"{idx['boxes']:,}")]
    for name, v in idx["lists"].items():
        out.append((name, f"{v['boxes'] / max(v['images'], 1):.1f} boxes / picture"))
    return out


# ---------------------------------------------------------------------------------------------- stage: train and evaluate (M6)
MAX_EPOCHS = 100


def _arms(p: dict) -> list[str]:
    """The models: one per chosen list, then the random control they are all compared with."""
    import labels as LB
    q = p.get("labels") or {}
    methods = q.get("lists") or ([q["list"]] if q.get("list") else [])
    if not methods:
        raise Refused("Import the labels first.")
    return [*methods, LB.control_list(methods[0])]


def arm_state(ws: Path, arm: str) -> dict:
    f = ws / "models" / arm / "state.json"
    try:
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    except ValueError:
        return {}


def models_exist(ws: Path) -> bool:
    d = ws / "models"
    return d.exists() and any(x.is_dir() and x.name != "_images" for x in d.iterdir())


def gt_covers(ws: Path, split: str) -> tuple[int, int]:
    """(images of the split that have test labels, images in the split)."""
    ids = (ws / "splits" / f"{split}.txt").read_text(encoding="utf-8").split()
    f = ws / "gt" / "images.json"
    have = set(json.loads(f.read_text(encoding="utf-8"))) if f.exists() else set()
    return sum(i in have for i in ids), len(ids)


def train_options(p: dict, ws: Path) -> dict:
    arms = _arms(p)
    done = {a: int(arm_state(ws, a).get("epochs_done") or 0) for a in arms}
    # the default catches every model up with the furthest one, so a list added later is trained as long as the others
    return {"train": {"min": 1, "max": MAX_EPOCHS, "default": max(1, max(done.values())) if done else 1, "arms": arms, "epochs_done": done,
                      "has_models": models_exist(ws), "val": gt_covers(ws, "V")}}


def _train_build(p, ws, params):
    arms = _arms(p)
    try:
        epochs = int(params.get("epochs", 1))
    except (TypeError, ValueError):
        raise Refused("Epochs must be a whole number.")
    if not 1 <= epochs <= MAX_EPOCHS:
        raise Refused(f"Epochs must be between 1 and {MAX_EPOCHS}.")
    have, n = gt_covers(ws, "V")
    if n == 0:
        raise Refused("The project has no validation images: import it again with a larger validation share.")
    if have < n:
        raise Refused(f"The validation images need labels first ({have} of {n} have them). Import the test and validation labels on the Labeling page.")
    with P._LOCK:
        p["train"] = {"arms": arms, "epochs": epochs}
        P.save()
    return {"argv": _task("rfdetr", "train", "--workspace", str(ws), "--arms", ",".join(arms), "--epochs", str(epochs), unbuffered=True),
            "cwd": REPO, "env": {"HARDPICK_BATCH_SCALE": "1", "HARDPICK_STRICT_PROGRESS": "1", "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"},
            "retry_env": {"HARDPICK_BATCH_SCALE": "0.5"}, "timeout_s": 48 * 3600}


def _train_fp(p, ws):
    return _sha(json.dumps(p.get("labels") or {}, sort_keys=True), (ws / "labels" / "index.json").read_bytes() if (ws / "labels" / "index.json").exists() else b"")


def _train_outputs(ws: Path) -> list[Path]:
    return [ws / "models" / a / "state.json" for a in _arms_safe(ws)]


def _arms_safe(ws: Path) -> list[str]:
    """Arms recorded by the last train run (the outputs hook has no project, only the folder)."""
    try:
        q = json.loads((ws / "labels" / "index.json").read_text(encoding="utf-8"))["lists"]
    except (OSError, ValueError, KeyError):
        return []
    return list(q)


def _train_done(p, ws, job):
    m = _read_metrics(ws, job)
    if m:
        job["metrics"] = m
        J._atomic_write(ws / "jobs" / f"{job['id']}.json", job)


def _train_facts(p, ws, job):
    out = []
    for arm in _arms_safe(ws):
        st = arm_state(ws, arm)
        if st.get("epochs_done"):
            out.append((arm, f"{st['epochs_done']} epoch{'s' if st['epochs_done'] != 1 else ''} · {st.get('n_train', '?')} images · {st.get('train_s', 0) / 60:.1f} min"))
    m = (job or {}).get("metrics") or {}
    if m.get("peak_vram_gb"):
        out.append(("Peak GPU memory", f"{m['peak_vram_gb']:.2f} GB"))
    st0 = arm_state(ws, _arms_safe(ws)[0]) if _arms_safe(ws) else {}
    if st0:
        out += [("Batch", f"{st0.get('batch', '?')} × {st0.get('grad_accum', '?')} accumulation"), ("Input size", f"{st0.get('resolution', '?')} px"), ("Learning rate", "1e-4, constant")]
    return out


def _eval_build(p, ws, params):
    arms = _arms(p)
    for a in arms:
        if not arm_state(ws, a).get("epochs_done"):
            raise Refused(f"The model for {a} has not been trained yet.")
    have, n = gt_covers(ws, "T")
    if have < n:
        raise Refused(f"The test images need labels first ({have} of {n} have them). Import the test labels on the Labeling page.")
    return {"argv": _task("rfdetr", "evaluate", "--workspace", str(ws), "--arms", ",".join(arms), unbuffered=True),
            "cwd": REPO, "env": {"HARDPICK_STRICT_PROGRESS": "1", "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}, "retry_env": {"HARDPICK_BATCH_SCALE": "0.5"}, "timeout_s": 3600}


def _eval_fp(p, ws):
    """What the numbers depend on: the epochs and weights of every model and the test labels."""
    parts = []
    for a in _arms_safe(ws):
        st = arm_state(ws, a)
        parts.append([a, st.get("epochs_done"), st.get("updated")])
    gtf = ws / "gt" / "gt.parquet"
    return _sha(parts, _mt(gtf)[1:] if gtf.exists() else None)


def eval_results(ws: Path) -> dict | None:
    f = ws / "evaluation" / "results.json"
    try:
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None
    except ValueError:
        return None


def _eval_facts(p, ws, job):
    r = eval_results(ws)
    if not r:
        return []
    out = [("Test images", f"{r['n_test_images']:,} · {r['n_test_boxes']:,} boxes")]
    for arm, v in r["arms"].items():
        out.append((arm, f"mAP {v['mAP'] * 100:.1f} · AP50 {v['AP50'] * 100:.1f} · {v['epochs']} epoch{'s' if v['epochs'] != 1 else ''}"))
    for m, d in comparisons(r).items():
        out.append((f"{m} minus random", f"{d['mAP'] * 100:+.1f} mAP" + ("" if d["same_epochs"] else " (different epochs: not a fair comparison)")))
    return out


def comparisons(r: dict | None) -> dict:
    """Each method against the random control, from a results file of any age (older ones hold only "difference", or nothing)."""
    if not r or not r.get("arms"):
        return {}
    if r.get("vs_control") is not None:
        return r["vs_control"]
    import labels as LB
    return LB.compare(r["arms"]).get("vs_control", {})


def manifest_files(st: Stage, ws: Path) -> list[Path]:
    """The files a stage's manifest lists: its declared outputs, plus the model checkpoints for training."""
    files = list(st.outputs(ws))
    if st.key == "train":
        files += sorted(f for f in (ws / "models").glob("*/**/*.pth") if "dataset" not in f.parts)
    return files


def reset_models(p: dict, runner: J.Runner = J.RUNNER) -> dict:
    """Delete the trained models and the evaluation so the labels can be imported again or training can start from scratch."""
    if p["kind"] != "workspace" or p["archived"]:
        raise Refused("This project cannot be changed.")
    if any(r["state"] in J.ACTIVE for r in stage_states(p, runner)):
        raise Refused("A step is running. Stop it first.")
    ws = ws_root(p)
    import shutil
    n = 0
    for d in (ws / "models", ws / "evaluation"):
        if d.exists():
            n += sum(1 for _ in d.iterdir())
            shutil.rmtree(d)
    MF.remove(ws, "train")
    MF.remove(ws, "evaluate")
    with P._LOCK:
        p.pop("train", None)
        P.save()
    P.forget_workspace(p["id"])
    return {"removed": n}


STAGES: dict[str, Stage] = {s.key: s for s in [
    Stage("ingest", "Import folder", "Read every image, group near-duplicates, hold out the test and validation sets.", where="CPU",
          build=_ingest_build, outputs=lambda ws: [ws / "images.parquet", ws / "splits" / "U.txt", ws / "project.json"], env="Python · Pillow", facts=_ingest_facts,
          fingerprint=lambda p, ws: _sha(p["source"]["uri"], p["source"].get("recursive", True), p["ingest"]),
          on_done=_ingest_done, on_fail=_stage_failed),
    Stage("committee", "Committee predicts", "Faster R-CNN, YOLOX-m and D-FINE-M, pretrained on COCO, each detect objects on every pool image, "
          "one after another, as one run. Their disagreement only means something between predictions of the same run, so the committee "
          "always runs, and runs again, as a whole.", needs=("ingest",), where="GPU", build=_committee_build, outputs=_committee_outputs,
          fingerprint=_committee_key, on_done=_committee_done, options=committee_options, atomic=True,
          env="3 models in turn · envs torchvision, yolox, dfine", facts=_committee_facts),
    Stage("score", "Score images", "Turn the three prediction sets into one difficulty score per image, and the list of objects they disagree on.",
          needs=("committee",), where="CPU", build=_score_build,
          outputs=lambda ws: [ws / "scores" / "U_scores_ws.parquet", ws / "scores" / "U_objects_ws.parquet", ws / "scores" / "count_matching_ws.json"],
          fingerprint=_score_fp, on_done=_score_done, env="CPU · numpy, clustering at IoU 0.55", facts=_score_facts),
    Stage("embed", "Embeddings", "DINOv2 vectors of every image and of the objects the models agree are there, used to keep the chosen images varied.",
          needs=("score",), where="GPU", build=_embed_build, fingerprint=_embed_fp, on_done=_embed_done, env="DINOv2 · env torchvision", facts=_embed_facts,
          outputs=lambda ws: [ws / "embeddings" / "U_dinov2_vits14.npy", ws / "embeddings" / "U_objects_dinov2_vits14.npy"]),
    Stage("select", "Select images", "Builds a locked list for every method at once (8 methods, plus 2 more random draws), in seconds and with no labels. You pick which list to label later, on the Labeling page.", needs=("score", "embed"), where="GPU",
          build=_select_build, outputs=_select_outputs, fingerprint=_select_fp, options=budget_options, on_done=_select_done, env="k-means · env torchvision", facts=_select_facts),
    Stage("labels", "Import labels", "Bring in the labelers' boxes for the chosen lists and the one random control they are compared with, or simulate the labelers from a labelled COCO file. A list can be added later; lists already trained keep their labels.",
          needs=("select",), where="CPU", build=_labels_build, fingerprint=_labels_fp, on_done=_labels_done,
          outputs=lambda ws: [ws / "labels" / "labels.parquet", ws / "labels" / "index.json"], env="COCO JSON", facts=_labels_facts),
    Stage("train", "Train model", "Train RF-DETR-M on each chosen list and on the random control, one after another, a few epochs at a time. A model that already has the epochs asked for is left alone. Stop whenever you like; Resume continues from the last finished epoch.",
          needs=("labels",), where="GPU", build=_train_build, outputs=_train_outputs, fingerprint=_train_fp, on_done=_train_done, options=train_options,
          env="RF-DETR-M · env rfdetr", facts=_train_facts),
    Stage("evaluate", "Evaluate", "Measure every model on the locked test images and compare each chosen list with the random control.", needs=("train",), where="GPU",
          build=_eval_build, outputs=lambda ws: [ws / "evaluation" / "results.json"], fingerprint=_eval_fp, on_done=_train_done, env="COCO mAP · env rfdetr", facts=_eval_facts),
]}


# ---------------------------------------------------------------------------------------------- status
def ws_root(p: dict) -> Path:
    return P.WORKSPACES / p["workspace"]


def jobs_dir(p: dict) -> Path:
    return ws_root(p) / "jobs"


def _latest(p: dict, stage: str) -> dict | None:
    js = J.list_jobs(jobs_dir(p), stage, limit=1)
    return js[0] if js else None


def stage_states(p: dict, runner: J.Runner = J.RUNNER) -> list[dict]:
    """State of every stage: locked | ready | queued | running | done | stale | failed | cancelled | interrupted | unavailable."""
    ws = ws_root(p)
    if "committee" in STAGES:
        migrate_committee(p, ws)
    out, state_of, ok_of = [], {}, {}
    for st in STAGES.values():
        j = _latest(p, st.key)
        dep_ok = all(ok_of[d] for d in st.needs)
        why = ""
        last_ok, valid = None, False
        if not st.available:
            state, why = "unavailable", st.note
        elif j and j["state"] in J.ACTIVE:
            state = j["state"]
        else:
            fp = _fp(st, p, ws)
            last_ok = next((x for x in J.list_jobs(jobs_dir(p), st.key) if x["state"] == "done"), None)
            valid = bool(last_ok) and all(f.exists() for f in st.outputs(ws))
            if j and j["state"] in ("failed", "cancelled", "interrupted") and (not last_ok or j["id"] > last_ok["id"]):
                state, why = j["state"], j.get("error") or ""  # the newest attempt failed: say so
            elif valid and dep_ok and last_ok.get("input_fp") == fp:
                state = "done"
            elif valid:
                state = "stale"
                why = "Its inputs changed after it ran." if last_ok.get("input_fp") != fp else "An earlier stage is not up to date."
            elif not dep_ok:
                state, why = "locked", "Needs: " + ", ".join(STAGES[k].label for k in st.needs if not ok_of[k])
            else:
                state = "ready"
        state_of[st.key] = state
        # what later stages may use: a done stage, or an atomic one whose newest run failed while its last good run is still live and current
        ok_of[st.key] = state == "done" or (st.atomic and state in ("failed", "cancelled", "interrupted") and valid and dep_ok
                                             and last_ok is not None and last_ok.get("input_fp") == _fp(st, p, ws))
        if ok_of[st.key] and state != "done":
            why = (why + " " if why else "") + "The previous committee run is still in use; nothing after it changed."
        runnable = state in ("ready", "done", "stale", "failed", "cancelled", "interrupted")
        lock = _locked_reason(ws, st.key) if st.key in ("committee", "score", "embed", "select", "labels") and runnable else ""
        if not lock and st.key == "train" and runnable and dep_ok:
            lock = M.train_block()  # this computer cannot train (no usable GPU, and training on the processor not allowed)
        if lock:  # it ran and later work depends on it: show why instead of a button that only gets refused
            runnable, why = False, lock
        out.append({"key": st.key, "label": st.label, "desc": st.desc, "where": st.where, "needs": list(st.needs), "state": state, "why": why,
                    "available": st.available, "job": _public(j, runner, p) if j else None, "can_run": st.available and runnable and dep_ok,
                    "options": _options(st, p, ws) if (st.options and dep_ok) else None, "env": st.env,
                    "facts": _facts(st, p, ws, last_ok if state in ("done", "stale") or (last_ok and valid) else None) if st.facts else []})
    return out


def _facts(st: Stage, p: dict, ws: Path, job: dict | None) -> list:
    """What the stage produced, for its node. Never raises: a missing or half-written file just means there is nothing to show yet."""
    if job is None:
        return []
    try:
        return [[a, b] for a, b in st.facts(p, ws, job)]
    except Exception:
        return []


def _options(st: Stage, p: dict, ws: Path):
    try:
        return st.options(p, ws)
    except OSError:
        return None


def _fp(st: Stage, p: dict, ws: Path) -> str:
    """Fingerprint of a stage's inputs; empty when an input does not exist yet (the stage is then locked anyway)."""
    try:
        return st.fingerprint(p, ws)
    except OSError:
        return ""


def _blocked(deps) -> bool:
    return any(d not in ("done",) for d in deps)


def _public(j: dict, runner: J.Runner, p: dict) -> dict:
    keep = ("id", "stage", "state", "progress", "queued_at", "started_at", "finished_at", "exit_code", "error", "error_code", "attempt", "metrics")
    d = {k: j.get(k) for k in keep}
    d["position"] = runner.position(jobs_dir(p), j["id"]) if j["state"] in J.ACTIVE else None
    return d


# ---------------------------------------------------------------------------------------------- actions
class Refused(Exception):
    """The request is valid in shape but not allowed now (locked, already running, archived). Carries a user-facing reason."""


def run_stage(p: dict, key: str, params: dict | None = None, runner: J.Runner = J.RUNNER) -> dict:
    if p["kind"] != "workspace":
        raise Refused("This project has no pipeline.")
    if p["archived"]:
        raise Refused("Archived projects are read only.")
    st = STAGES.get(key)
    if st is None:
        raise KeyError(key)
    if not st.available:
        raise Refused(f"{st.label} is not available yet. {st.note}")
    v = MG.version(ws_root(p))
    if v is not None and v > MG.CURRENT:
        raise Refused(f"This project was made with a newer HardPick (layout version {v}). Update HardPick to run its steps.")
    row = next(r for r in stage_states(p, runner) if r["key"] == key)
    if row["state"] in J.ACTIVE:
        raise Refused(f"{st.label} is already {row['state']}.")
    if not row["can_run"]:
        raise Refused(row["why"] or f"{st.label} cannot run now.")
    ws = ws_root(p)
    cmd = st.build(p, ws, params or {})
    with P._LOCK:
        p.pop("error", None)
        P.save()

    def finish(job):
        if job["state"] == "done":
            missing = [f.name for f in st.outputs(ws) if not f.exists()]
            if missing:  # a stage is only done when what it promised is on disk
                job["state"], job["error"] = "failed", "finished but did not produce: " + ", ".join(missing)
                J._atomic_write(jobs_dir(p) / f"{job['id']}.json", job)
        if job["state"] == "done" and st.on_done:
            st.on_done(p, ws, job)  # may add the job's metrics, which the manifest records
        if job["state"] == "done":
            try:  # provenance: what this run used and produced; never fails the step
                MF.write(ws, MF.build(st.key, st.needs, ws, job, manifest_files(st, ws)))
            except Exception as e:  # noqa: BLE001
                job["manifest_error"] = f"{type(e).__name__}: {e}"
        else:
            (st.on_fail or _stage_failed)(p, ws, job)

    rt = RT.which(cmd["argv"][0]) if key != "committee" else RT.python_for(MEMBERS[0][1])[1]
    env = {**M.job_env(), **worker_env(), "HARDPICK_RUNTIME": rt, **(cmd.get("env") or {})}
    return runner.submit(ws, project=p["id"], stage=key, argv=cmd["argv"], env=env, cwd=cmd.get("cwd"), params=params or {},
                         input_fp=_fp(st, p, ws), retry_env=cmd.get("retry_env"), timeout_s=cmd.get("timeout_s"), on_finish=finish)


def cancel_job(job_id: str, runner: J.Runner = J.RUNNER) -> tuple[dict, dict]:
    """Returns (project, job). KeyError if the id is unknown."""
    for p in P.STATE["projects"]:
        if p.get("kind") == "workspace" and J.read_job(jobs_dir(p), job_id):
            return p, runner.cancel(jobs_dir(p), job_id)
    raise KeyError(job_id)


def find_job(job_id: str) -> tuple[dict, dict] | None:
    if not J.valid_id(job_id):
        return None
    for p in P.STATE["projects"]:
        if p.get("kind") == "workspace":
            j = J.read_job(jobs_dir(p), job_id)
            if j:
                return p, j
    return None


def migrate_workspace(p: dict) -> dict:
    """Bring the project's workspace folder to the current layout (migrations.py). Marks a newer folder read only."""
    stages = {k: {"needs": st.needs, "outputs": st.outputs, "files": (lambda ws, st=st: manifest_files(st, ws))} for k, st in STAGES.items()}
    r = MG.migrate(ws_root(p), stages)
    if "newer" in r:
        with P._LOCK:
            p["error"] = (f"This project was made with a newer HardPick (layout version {r['newer']}; this app knows up to {MG.CURRENT}). "
                          "It is shown read only; update HardPick to work on it.")
            P.save()
    return r


def recover_all() -> None:
    """Called after the registry is loaded (a restart): active jobs become interrupted, the project cards say so.
    Workspace folders are then migrated to the current layout in the background (hashing outputs can take a few seconds)."""
    def _migrate_all():
        for q in list(P.STATE["projects"]):
            if q.get("kind") == "workspace":
                try:
                    migrate_workspace(q)
                except Exception as e:  # noqa: BLE001 - a broken folder must not stop the server; its project says so
                    with P._LOCK:
                        q["error"] = f"Could not update this project's folder: {type(e).__name__}: {e}"
                        P.save()
    threading.Thread(target=_migrate_all, daemon=True).start()
    for p in P.STATE["projects"]:
        if p.get("kind") != "workspace":
            continue
        ids = J.recover(jobs_dir(p))
        if ids:
            with P._LOCK:
                p["error"] = "The last step was interrupted by a restart. Run it again."
                P.save()


# ---------------------------------------------------------------------------------------------- run several stages in a row
CHAIN_SKIP = {"ingest", "labels", "train", "evaluate"}  # ingest is the project's creation; labels need a file from the user; M6 stages are not built
_CHAIN: dict[str, dict] = {}
_CHAIN_LOCK = threading.Lock()
_CHAIN_STOP: dict[str, threading.Event] = {}


def chain_status(pid: str) -> dict | None:
    with _CHAIN_LOCK:
        c = _CHAIN.get(pid)
        return dict(c, plan=list(c["plan"]), done=list(c["done"])) if c else None


def _chain_plan(p: dict, until: str, runner: J.Runner) -> list[str]:
    keys = list(STAGES)
    allowed = [k for k in keys[: keys.index(until) + 1] if k not in CHAIN_SKIP and STAGES[k].available]
    rows = {r["key"]: r for r in stage_states(p, runner)}
    return [k for k in allowed if rows[k]["state"] != "done"]


def run_chain(p: dict, until: str = "select", params: dict | None = None, runner: J.Runner = J.RUNNER) -> dict:
    """Run every stage up to `until` that is not up to date, one after the other, on the server (the page may be closed meanwhile).
    It stops at the first stage that fails or is cancelled, and says why."""
    if p["kind"] != "workspace":
        raise Refused("This project has no pipeline.")
    if p["archived"]:
        raise Refused("Archived projects are read only.")
    if until not in STAGES or until in CHAIN_SKIP:
        raise Refused(f"Cannot run up to {until}.")
    with _CHAIN_LOCK:
        if _CHAIN.get(p["id"], {}).get("active"):
            raise Refused("A run is already in progress.")
    if runner.busy():
        raise Refused("Another job is running. Wait for it, or cancel it.")
    plan = _chain_plan(p, until, runner)
    if not plan:
        raise Refused(f"Everything up to {STAGES[until].label} is already up to date.")
    stop = threading.Event()
    with _CHAIN_LOCK:
        _CHAIN[p["id"]] = {"active": True, "until": until, "plan": plan, "done": [], "current": None, "reason": None, "started_at": time.time(), "finished_at": None}
        _CHAIN_STOP[p["id"]] = stop
    threading.Thread(target=_chain_loop, args=(p["id"], until, params or {}, runner, stop), daemon=True, name=f"chain-{p['id']}").start()
    return chain_status(p["id"])


def _chain_set(pid: str, **kw) -> None:
    with _CHAIN_LOCK:
        _CHAIN[pid].update(kw)


def _chain_loop(pid: str, until: str, params: dict, runner: J.Runner, stop: threading.Event) -> None:
    reason = None
    try:
        keys = list(STAGES)
        allowed = [k for k in keys[: keys.index(until) + 1] if k not in CHAIN_SKIP and STAGES[k].available]
        while not stop.is_set():
            p = P.get(pid)
            rows = {r["key"]: r for r in stage_states(p, runner)}
            nxt = next((k for k in allowed if rows[k]["state"] in ("ready", "stale", "failed", "cancelled", "interrupted") and rows[k]["can_run"]), None)
            if nxt is None:
                blocked = [k for k in allowed if rows[k]["state"] != "done"]
                if blocked:
                    reason = f"{STAGES[blocked[0]].label} cannot start: {rows[blocked[0]]['why'] or rows[blocked[0]]['state']}"
                break
            _chain_set(pid, current=nxt)
            job = run_stage(p, nxt, params.get(nxt), runner)
            while not stop.is_set():
                j = J.read_job(jobs_dir(p), job["id"])
                if j and j["state"] not in J.ACTIVE:
                    break
                time.sleep(0.3)
            if stop.is_set():
                j = J.read_job(jobs_dir(p), job["id"])
                if j and j["state"] in J.ACTIVE:
                    try:
                        cancel_job(job["id"], runner)
                    except Exception:
                        pass
                reason = "Stopped by you."
                break
            if not j or j["state"] != "done":
                reason = f"{STAGES[nxt].label} {j['state'] if j else 'failed'}" + (f": {j.get('error')}" if j and j.get("error") else ".")
                break
            with _CHAIN_LOCK:
                _CHAIN[pid]["done"].append(nxt)
        else:
            reason = reason or "Stopped by you."
    except Refused as e:
        reason = str(e)
    except Exception as e:  # never leave a run marked active
        reason = f"Unexpected error: {e}"
    finally:
        _chain_set(pid, active=False, current=None, reason=reason, finished_at=time.time())


def cancel_chain(p: dict, runner: J.Runner = J.RUNNER) -> dict | None:
    """Stop the run: no further stage starts, and the stage in progress is cancelled."""
    with _CHAIN_LOCK:
        ev = _CHAIN_STOP.get(p["id"])
        active = _CHAIN.get(p["id"], {}).get("active")
    if ev is not None and active:
        ev.set()
    return chain_status(p["id"])
