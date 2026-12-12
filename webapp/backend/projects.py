"""Project registry for HardPick. Saved to workspaces/registry.json after every change, so projects survive a restart.

kind: "bdd" (the real experiment), "mock" (simulated data), "sim" (a card without data), "workspace" (a folder under workspaces/).

A project is one kind of camera data: its own image pool, locked test set, committee and rounds.
Importing more images of the same kind adds to the existing project; a new project is for data whose
cameras, scenes or classes differ, because its test set and models are not comparable with the old ones.

Lifecycle: draft (no images) -> preparing (dedupe, broken, hold out + label test set)
-> scoring (committee scores the pool) -> ready (round 1 can start) -> active (rounds running).
Archiving is a flag, not a stage: an archived project keeps its stage and is read only.
"""
from datetime import date
from pathlib import Path
import copy
import json
import shutil
import os
import re
import sys
import tempfile
import threading

import ingest as IG
import jobs as JB
from workspace import Workspace

REPO = Path(__file__).resolve().parents[2]  # .../v2
WORKSPACES = Path(os.environ.get("HARDPICK_WORKSPACES", REPO / "workspaces"))

STAGES = ["draft", "preparing", "scoring", "ready", "active"]
DOMAINS = {"dashcam", "cctv", "drone", "other"}
TEST_SIZES = {1000, 2000, 5000}
TEST_FRACS = {0.1, 0.15, 0.2}  # folder projects hold out a share of the images, not a fixed count
VAL_FRACS = {0.05, 0.1}
BUDGETS = {2500, 5000, 10000}
DEMO_ID = "bdd"  # backed by real BDD100K experiment data
MOCK_ID = "urban"  # simulated project with its own mock data (mock.py); the other seeds have no data yet

BDD = ["pedestrian", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle", "traffic light", "traffic sign"]


def _p(**kw):
    base = {"kind": "sim", "desc": "", "domain": "dashcam", "source": {"kind": "later", "uri": ""}, "classes": BDD,
            "test_set": 2000, "round_budget": 10000, "first_round": "random", "night_floor": True,
            "stage": "draft", "progress": 0, "round": 0, "archived": False, "favourite": False,
            "stats": {"pool_total": 0, "available": 0, "labeled": 0, "best_model": None}}
    base.update(kw)
    return base


SEED = [
    _p(id="bdd", kind="bdd", name="BDD100K demo", desc="Real experiment results: 70,000 dashcam images, 3 COCO detectors, 13 selection methods",
       source={"kind": "upload", "uri": ""}, test_set=7943, round_budget=10000, first_round="random", stage="active", round=1,
       favourite=True, created="2026-12-07", updated="2026-12-09",
       stats={"pool_total": 70_000, "available": 70_000, "labeled": 0, "best_model": {"name": "OBJ-CMT", "map": 28.8}}),
    _p(id="urban", kind="mock", name="Urban dashcam (mock)", desc="Simulated data: 3 rounds, M1 to M3, to show what a running project looks like",
       source={"kind": "upload", "uri": ""}, test_set=2000, round_budget=10000, stage="active", round=3, created="2026-11-20", updated="2026-12-08",
       stats={"pool_total": 70_000, "available": 55_500, "labeled": 12_500, "best_model": {"name": "M2", "map": 28.6}}),
    _p(id="depot", name="Depot yard CCTV", desc="Fixed cameras over loading bays", domain="cctv",
       source={"kind": "s3", "uri": "s3://[BUCKET]/depot-cctv/"}, classes=["person", "car", "truck", "forklift", "pallet"],
       test_set=1000, round_budget=5000, night_floor=False, stage="scoring", progress=62,
       created="2026-11-28", updated="2026-12-08",
       stats={"pool_total": 24_300, "available": 21_880, "labeled": 1_000, "best_model": None}),
    _p(id="highway", name="Highway fleet", desc="Long-haul trucks, highway cameras", created="2026-12-07", updated="2026-12-07"),
    _p(id="winter", name="Winter pilot 2025", desc="Snow and rain test run, closed", stage="active", round=2, archived=True,
       source={"kind": "upload", "uri": ""}, round_budget=5000, created="2025-12-02", updated="2026-03-30",
       stats={"pool_total": 18_000, "available": 9_400, "labeled": 7_500, "best_model": {"name": "M2", "map": 22.3}}),
]

SEED_IDS = {p["id"] for p in SEED}
STATE = {"projects": copy.deepcopy(SEED), "current": DEMO_ID}
_LOCK = threading.RLock()  # the ingest thread and the request threads both change and save the registry
_WS: dict[str, Workspace] = {}


# ---------------------------------------------------------------------------------------------- library and project files
# docs/DESKTOP_ARCHITECTURE.md 4.1: the library (WORKSPACES/library.json) is only a list of known projects and the user's
# marks on them (favourite, archived); a folder project's own settings and state live in its folder, in
# hardpick-project.json, so the folder can be moved or copied to another computer and opened there.
# Demo and prototype cards (BDD100K demo, mock, sample cards) have no folder: they stay whole in the library, marked demo.
LIB_SCHEMA = 1
PROJECT_SCHEMA = 1
PROJECT_FILE = "hardpick-project.json"
LIBRARY_ONLY = ("favourite", "archived")
NOT_FOR_FOLDERS = ("first_round", "night_floor")  # BDD round settings: meaningless for a folder project, never written to its file
_written: dict[str, str] = {}  # last text written per project file, so a save rewrites only what changed


def library_file() -> Path:
    return WORKSPACES / "library.json"


def registry_file() -> Path:
    """The single-file registry of earlier versions; read once and turned into the library (see load)."""
    return WORKSPACES / "registry.json"


def ws_dir(p: dict) -> Path:
    """A folder project's directory: `workspace` is a name under WORKSPACES, or an absolute path for a folder opened from elsewhere."""
    return WORKSPACES / p["workspace"]


def demo_enabled() -> bool:
    """HARDPICK_DEMO=1/0 forces it. Unset: the demo projects show only where the BDD100K experiment's outputs exist
    (research/outputs/scores), i.e. on the machine that ran it, not in a fresh clone."""
    v = os.environ.get("HARDPICK_DEMO", "")
    if v in ("0", "1"):
        return v == "1"
    return (REPO / "research" / "outputs" / "scores" / "U_scores_q3.parquet").exists()


def _atomic(f: Path, text: str) -> None:
    f.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=f.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as h:
            h.write(text)
        JB.replace_retry(Path(tmp), f)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _project_doc(p: dict) -> dict:
    return {"schema_version": PROJECT_SCHEMA, **{k: v for k, v in p.items() if k not in LIBRARY_ONLY + NOT_FOR_FOLDERS + ("missing",)}}


def save() -> None:
    """Write the library and every changed project file atomically (temp file, then replace): a crash never leaves half a file."""
    with _LOCK:
        entries = []
        for p in STATE["projects"]:
            if p.get("kind") == "workspace":
                if not p.get("missing"):
                    f = ws_dir(p) / PROJECT_FILE
                    text = json.dumps(_project_doc(p), indent=1, ensure_ascii=False)
                    if _written.get(str(f)) != text or not f.exists():
                        _atomic(f, text)
                        _written[str(f)] = text
                entries.append({"id": p["id"], "kind": "workspace", "workspace": p["workspace"], "name": p["name"],
                                **{k: p.get(k, False) for k in LIBRARY_ONLY}})
            else:
                entries.append({**p, "demo": p["id"] in SEED_IDS})
        _atomic(library_file(), json.dumps({"schema_version": LIB_SCHEMA, "projects": entries, "current": STATE["current"]}, indent=1, ensure_ascii=False))


def _from_entry(e: dict) -> dict:
    """The project behind a library entry: a folder project is read from its own file."""
    if e.get("kind") != "workspace":
        return {k: v for k, v in e.items() if k != "demo"}
    f = WORKSPACES / e["workspace"] / PROJECT_FILE
    try:
        doc = json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        # the folder was moved, deleted or is on a drive that is not connected: keep the entry and say so, never drop it silently
        return _p(id=e["id"], kind="workspace", workspace=e["workspace"], name=e.get("name", e["id"]), missing=True,
                  error=f"The project folder is missing or unreadable: {WORKSPACES / e['workspace']}", stage="draft",
                  **{k: e.get(k, False) for k in LIBRARY_ONLY})
    if int(doc.get("schema_version", 0)) > PROJECT_SCHEMA:
        doc["error"] = "This project was made with a newer HardPick. It is shown read only."
    doc = {k: v for k, v in doc.items() if k != "schema_version"}
    q = _p(**{**doc, "first_round": "random", "night_floor": False})
    q.update({k: e.get(k, False) for k in LIBRARY_ONLY}, id=e["id"], workspace=e["workspace"])
    return q


def load() -> None:
    """Read the library (or turn an old registry.json into one). The BDD demo and mock projects are always present unless
    HARDPICK_DEMO=0 (a build without the demo pack)."""
    _WS.clear()
    _written.clear()
    lib, old = library_file(), registry_file()
    seeds = copy.deepcopy(SEED) if demo_enabled() else []
    first = DEMO_ID if demo_enabled() else None
    if not lib.exists() and not old.exists():
        STATE["projects"], STATE["current"] = seeds, first
        return
    src = lib if lib.exists() else old
    try:
        data = json.loads(src.read_text(encoding="utf-8"))
        if not isinstance(data.get("projects"), list):
            raise ValueError("no project list")
    except (ValueError, OSError):  # unreadable: keep it for inspection and start from the seeds
        src.replace(src.with_name(f"{src.stem}.corrupt-{date.today().isoformat()}.json"))
        STATE["projects"], STATE["current"] = seeds, first
        return
    if src is lib:
        projects = [_from_entry(e) for e in data["projects"] if demo_enabled() or e["id"] not in SEED_IDS]
    else:  # version 0: one registry.json holding everything. Split it, keep the old file as a backup.
        projects = [p if p.get("kind") != "workspace" else {k: v for k, v in p.items() if k != "missing"} for p in data["projects"]]
        projects = [p for p in projects if demo_enabled() or p["id"] not in SEED_IDS]
    projects = list(projects)
    have = {p["id"] for p in projects}
    if demo_enabled():
        projects += [copy.deepcopy(p) for p in SEED if p["id"] in (DEMO_ID, MOCK_ID) and p["id"] not in have]
    STATE["projects"] = projects
    cur = data.get("current")
    STATE["current"] = cur if any(p["id"] == cur for p in projects) else (first if any(p["id"] == first for p in projects) else None)
    if src is old:
        save()
        old.replace(old.with_name(f"registry.v0-backup-{date.today().isoformat()}.json"))
    pl = sys.modules.get("pipeline")  # pipeline imports this module, so it may not be loaded yet (app.py recovers once it is)
    if pl is not None and hasattr(pl, "recover_all"):
        pl.recover_all()


def configure(folder) -> None:
    """Point the registry at another folder (tests) and reload it."""
    global WORKSPACES
    WORKSPACES = Path(folder)
    load()


def open_folder(path: str) -> dict:
    """Add a project folder (with its hardpick-project.json) to the library, e.g. one copied from another computer."""
    d = Path(path).expanduser().resolve()
    f = d / PROJECT_FILE
    if not f.is_file():
        raise ValueError(f"No HardPick project in {d} (it has no {PROJECT_FILE}).")
    try:
        doc = json.loads(f.read_text(encoding="utf-8"))
    except ValueError as e:
        raise ValueError(f"{PROJECT_FILE} in {d} cannot be read: {e}") from e
    with _LOCK:
        for p in STATE["projects"]:
            if p.get("kind") == "workspace" and ws_dir(p).resolve() == d:
                STATE["current"] = p["id"]
                save()
                return p
        try:
            rel = d.relative_to(WORKSPACES.resolve()).as_posix()
        except ValueError:
            rel = str(d)
        pid = doc.get("id") or _slug(doc.get("name") or d.name)
        if get(pid):
            pid = _slug(f"{doc.get('name') or d.name} {d.name}")
        name = doc.get("name") or d.name
        while check_name(name):
            name = f"{name} (opened)"
        p = _from_entry({"id": pid, "kind": "workspace", "workspace": rel, "name": name})
        p["name"] = name
        STATE["projects"].insert(0, p)
        STATE["current"] = pid
        save()
        return p


def workspace_for(pid):
    """The data workspace behind a project, or None when it has none (mock and card-only projects)."""
    p = get(pid)
    if p is None:
        return None
    if p["kind"] == "bdd":
        return _WS.setdefault(pid, Workspace.bdd(REPO))
    if p["kind"] == "workspace":
        return _WS.setdefault(pid, Workspace.project(WORKSPACES / p["workspace"]))
    return None


def set_current(pid):
    STATE["current"] = pid
    save()


def _today():
    return date.today().isoformat()


def listing():
    return {"projects": STATE["projects"], "current": STATE["current"], "demo_id": DEMO_ID, "mock_id": MOCK_ID}


def get(pid):
    return next((p for p in STATE["projects"] if p["id"] == pid), None)


def _slug(name):
    s = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:24] or "project"
    out, i = s, 2
    while get(out) or (WORKSPACES / out).exists():  # a folder left on disk (copied in, or from an older version) is never reused
        out, i = f"{s}-{i}", i + 1
    return out


def check_name(name, skip=None):
    if not isinstance(name, str):
        return "Name must be text."
    name = name.strip()
    if not 3 <= len(name) <= 40:
        return "Name must be 3 to 40 characters."
    if any(p["name"].lower() == name.lower() and p["id"] != skip for p in STATE["projects"]):
        return "A project with this name already exists."
    return None


def validate(body):
    """Return a list of error strings; empty means the project can be created."""
    errs = []
    if (e := check_name(body.get("name", ""))):
        errs.append(e)
    if body.get("domain") not in DOMAINS:
        errs.append("Pick a camera type.")
    src = body.get("source", {})
    if src.get("kind") not in {"upload", "s3", "later", "folder"}:
        errs.append("Pick where the images come from.")
    if src.get("kind") == "s3" and not str(src.get("uri", "")).startswith("s3://"):
        errs.append("S3 path must start with s3://")
    if src.get("kind") == "upload" and int(src.get("images", 0)) <= 0:
        errs.append("Choose a folder to upload.")
    if src.get("kind") == "folder":
        try:
            if not IG.scan(Path(str(src.get("uri", ""))), bool(src.get("recursive", True)), limit=1):
                errs.append("That folder has no images (jpg, png, bmp, webp).")
        except IG.IngestError:
            errs.append("That folder does not exist.")
        if round(float(body.get("test_frac", 0)), 2) not in TEST_FRACS:
            errs.append("Pick a test set share.")
        if round(float(body.get("val_frac", 0)), 2) not in VAL_FRACS:
            errs.append("Pick a validation set share.")
    raw = body.get("classes", [])
    if not isinstance(raw, list) or not all(isinstance(c, str) for c in raw):  # a bare string would split into letters
        errs.append("Classes must be a list of names.")
        raw = []
    classes = [c.strip() for c in raw if c.strip()]
    if not classes and isinstance(body.get("classes", []), list):
        errs.append("Add at least one class.")
    if src.get("kind") != "folder" and body.get("test_set") not in TEST_SIZES:
        errs.append("Pick a test set size.")
    if src.get("kind") == "folder":  # a folder project labels a number of its own images; every method builds a list, so no round-1 choice
        if not isinstance(body.get("round_budget"), int) or body["round_budget"] < 5:
            errs.append("Choose how many images to label (at least 5).")
    else:
        if body.get("round_budget") not in BUDGETS:
            errs.append("Pick a round budget.")
        if body.get("first_round") not in {"random", "hard"}:
            errs.append("Pick how round 1 is chosen.")
    return errs


def create(body):
    src = body["source"]
    if src["kind"] == "folder":
        return create_folder(body)
    images = int(src.get("images", 0)) if src["kind"] == "upload" else (30_000 if src["kind"] == "s3" else 0)
    p = _p(id=_slug(body["name"]), name=body["name"].strip(), desc=body.get("desc", "").strip()[:120],
           domain=body["domain"], source={"kind": src["kind"], "uri": src.get("uri", "")},
           classes=[c.strip() for c in body["classes"] if c.strip()], test_set=body["test_set"],
           round_budget=body["round_budget"], first_round=body["first_round"],
           night_floor=bool(body.get("night_floor", False)), created=_today(), updated=_today(),
           stage="draft" if src["kind"] == "later" else "preparing", progress=0 if src["kind"] == "later" else 5,
           stats={"pool_total": images, "available": 0, "labeled": 0, "best_model": None})
    STATE["projects"].insert(0, p)
    STATE["current"] = p["id"]
    save()
    return p


def create_folder(body):
    """A project on a real folder: it gets a workspace directory and the ingest stage can run. Ingest is started by the caller."""
    src = body["source"]
    pid = _slug(body["name"])
    p = _p(id=pid, kind="workspace", workspace=pid, name=body["name"].strip(), desc=body.get("desc", "").strip()[:120],
           domain=body["domain"], source={"kind": "folder", "uri": str(Path(src["uri"]).resolve()), "recursive": bool(src.get("recursive", True))},
           classes=[c.strip() for c in body["classes"] if c.strip()], test_set=0, round_budget=int(body["round_budget"]),
           first_round="random", night_floor=False, created=_today(), updated=_today(),
           stage="preparing", progress=0, ingest={"test_frac": float(body["test_frac"]), "val_frac": float(body["val_frac"]),
                                                    "seed": int(body.get("seed", 0))},
           stats={"pool_total": 0, "available": 0, "labeled": 0, "best_model": None})
    (WORKSPACES / pid).mkdir(parents=True, exist_ok=True)
    with _LOCK:
        STATE["projects"].insert(0, p)
        STATE["current"] = pid
        save()
    return p


def forget_workspace(pid: str) -> None:
    """Drop the cached reader of a workspace whose files changed on disk."""
    _WS.pop(pid, None)


def advance(p, images=0):
    """Simulate the next pipeline step finishing (the real app would get this from the job queue)."""
    s, st = p["stage"], p["stats"]
    if s == "draft":
        st["pool_total"] = images or 18_240
        p["stage"], p["progress"] = "preparing", 5
    elif s == "preparing":
        dropped = round(st["pool_total"] * 0.06)  # near-duplicates and broken files
        st["available"] = st["pool_total"] - dropped - p["test_set"]
        st["labeled"] = p["test_set"]  # test set is labeled once during preparation
        p["stage"], p["progress"] = "scoring", 0
    elif s == "scoring":
        p["stage"], p["progress"] = "ready", 100
    elif s == "ready":
        p["stage"], p["round"] = "active", 1
    p["updated"] = _today()
    save()
    return p


def update(p, body):
    if "name" in body:
        if (e := check_name(body["name"], skip=p["id"])):
            return e
        p["name"] = body["name"].strip()
    for k in ("favourite", "archived"):
        if k in body:
            p[k] = bool(body[k])
    if "desc" in body:
        p["desc"] = str(body["desc"]).strip()[:120]
    p["updated"] = _today()
    save()
    return None


def duplicate(p):
    """Copy the settings only: a new project starts empty, it never shares images or a test set."""
    n, i = f"{p['name']} copy", 2
    while check_name(n):
        n, i = f"{p['name']} copy {i}", i + 1
    q = _p(id=_slug(n), name=n, desc=p["desc"], domain=p["domain"], classes=list(p["classes"]), test_set=p["test_set"],
           round_budget=p["round_budget"], first_round=p["first_round"], night_floor=p["night_floor"],
           created=_today(), updated=_today())
    STATE["projects"].insert(STATE["projects"].index(p) + 1, q)
    save()
    return q


def delete(p):
    """Remove a project. Its working folder (pool index, splits, scores, lists, models) goes too when HardPick made it
    under its own data folder; a folder added with "Open project folder" from elsewhere is only taken off the list.
    Returns the path of a folder that was kept, else None. The user's images are never touched."""
    with _LOCK:
        STATE["projects"].remove(p)
        if STATE["current"] == p["id"]:
            nxt = next((q for q in STATE["projects"] if not q["archived"]), None)
            STATE["current"] = nxt["id"] if nxt else None
        save()
    if p.get("kind") != "workspace":
        return None
    d = ws_dir(p).resolve()
    _WS.pop(p["id"], None)
    try:
        d.relative_to(WORKSPACES.resolve())
    except ValueError:
        return str(d)  # not ours: leave it where the user put it
    if d == WORKSPACES.resolve():
        return str(d)
    shutil.rmtree(d, ignore_errors=True)
    return str(d) if d.exists() else None


load()
