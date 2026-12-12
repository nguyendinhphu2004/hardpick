"""M0 (docs/WEBAPP_PLAN.md): workspaces, persistence of projects, isolation between projects, BDD regression."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import app as A
import projects as P
import real as R
from workspace import NoData, Workspace
from conftest import needs_bdd  # noqa: E402


@pytest.fixture(autouse=True)
def registry(tmp_path):
    P.configure(tmp_path / "ws")
    yield tmp_path / "ws"
    P.configure(tmp_path / "ws-after")


def make_project(root: Path, n=6, seed=0) -> Path:
    """A synthetic project workspace on disk: real JPEGs plus the tables the readers expect."""
    rng = np.random.default_rng(seed)
    (root / "splits").mkdir(parents=True)
    (root / "images").mkdir()
    ids = [f"img{seed}{i:03d}" for i in range(n)]
    rows = []
    for i in ids:
        f = root / "images" / f"{i}.jpg"
        Image.fromarray(rng.integers(0, 255, (72, 128, 3), dtype=np.uint8)).save(f)
        rows.append({"image_id": i, "file": f"{i}.jpg", "path": str(f), "w": 128, "h": 72})
    pd.DataFrame(rows).to_parquet(root / "images.parquet")
    (root / "splits" / "U.txt").write_text("\n".join(ids))
    (root / "scores").mkdir()
    pd.DataFrame({"s_cmt": rng.random(n)}, index=pd.Index(ids, name="image_id")).to_parquet(root / "scores" / "U_scores_ws.parquet")
    return root


def add_workspace_project(pid, folder: Path):
    P.STATE["projects"].insert(0, P._p(id=pid, kind="workspace", name=f"Test {pid}", workspace=str(folder)))
    P.save()


# ------------------------------------------------------------------ registry
def test_registry_roundtrip(registry):
    p = P.create({"name": "Roundtrip", "domain": "dashcam", "source": {"kind": "later"}, "classes": ["car"],
                  "test_set": 1000, "round_budget": 2500, "first_round": "random"})
    assert (registry / "library.json").exists()
    P.STATE["projects"], P.STATE["current"] = [], None  # forget everything in memory
    P.load()
    assert P.get(p["id"])["name"] == "Roundtrip" and P.STATE["current"] == p["id"]


def test_registry_write_is_atomic(registry):
    P.save()
    assert [f.name for f in registry.iterdir()] == ["library.json"]  # no temp file left behind


def test_old_registry_becomes_a_library_and_keeps_demo_projects(registry):
    registry.mkdir(parents=True)
    (registry / "registry.json").write_text(json.dumps({"projects": [P._p(id="only", name="Only one")], "current": "gone"}))
    P.load()
    ids = {p["id"] for p in P.STATE["projects"]}
    assert {"only", P.DEMO_ID, P.MOCK_ID} <= ids and P.STATE["current"] == P.DEMO_ID
    assert (registry / "library.json").exists() and not (registry / "registry.json").exists()
    assert any(f.name.startswith("registry.v0-backup-") for f in registry.iterdir())


def test_corrupt_registry_is_kept_aside(registry):
    registry.mkdir(parents=True)
    (registry / "library.json").write_text("{not json")
    P.load()
    assert P.STATE["current"] == P.DEMO_ID and len(P.STATE["projects"]) == len(P.SEED)
    assert any(f.name.startswith("library.corrupt-") for f in registry.iterdir())


def test_set_current_is_persisted(registry):
    P.set_current("urban")
    assert json.loads((registry / "library.json").read_text())["current"] == "urban"


def test_workspace_for_kinds(tmp_path):
    assert P.workspace_for("bdd").kind == "bdd"
    assert P.workspace_for("urban") is None and P.workspace_for("depot") is None and P.workspace_for("nope") is None
    add_workspace_project("mine", make_project(tmp_path / "p1"))
    w = P.workspace_for("mine")
    assert w.kind == "project" and P.workspace_for("mine") is w


# ------------------------------------------------------------------ readers
def test_project_workspace_reads_its_own_files(tmp_path):
    w = Workspace.project(make_project(tmp_path / "p1"))
    ids = w.splits()["U"]
    assert len(ids) == 6 and w.splits()["V"] == [] and list(w.images().index) == ids
    assert w.image_file(ids[0]).exists() and len(w.scores()) == 6


def test_missing_stage_output_is_no_data(tmp_path):
    w = Workspace.project(make_project(tmp_path / "p1"))
    for fn in (w.objects, w.count_matching, w.stats, w.manifest, w.boxes, w.near_duplicates):
        with pytest.raises(NoData):
            fn()
    with pytest.raises(NoData):
        w.selection("cmt_10")
    assert w.table("nothing.csv").empty and not w.table_exists("nothing.csv")


@needs_bdd
def test_bdd_workspace_matches_legacy_files():
    w = Workspace.bdd(P.REPO)
    assert len(w.splits()["U"]) == 70000 and len(w.splits()["T"]) == 7943
    first = w.splits()["U"][0]
    assert w.image_file(first).exists() and w.image_file(first).suffix == ".jpg"


# ------------------------------------------------------------------ isolation between projects
def test_wscache_never_mixes_projects(tmp_path):
    add_workspace_project("a", make_project(tmp_path / "pa", n=3, seed=1))
    add_workspace_project("b", make_project(tmp_path / "pb", n=5, seed=2))
    calls = []

    @A.wscache
    def n_images():
        calls.append(1)
        return len(R.splits()["U"])

    P.set_current("a")
    assert n_images() == 3 and n_images() == 3 and len(calls) == 1
    P.set_current("b")
    assert n_images() == 5
    P.set_current("a")
    assert n_images() == 3 and len(calls) == 2  # a is served from its own cache entry


def test_api_serves_only_images_of_the_open_project(tmp_path):
    pa, pb = make_project(tmp_path / "pa", n=3, seed=1), make_project(tmp_path / "pb", n=3, seed=2)
    add_workspace_project("a", pa)
    add_workspace_project("b", pb)
    c = TestClient(A.app)
    P.set_current("a")
    ia = R.ws().splits()["U"][0]
    r = c.get(f"/api/image/{ia}?w=64")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    P.set_current("b")
    assert c.get(f"/api/image/{ia}?w=64").status_code == 404  # id of project a is unknown to project b
    ib = R.ws().splits()["U"][0]
    assert c.get(f"/api/image/{ib}?w=64").status_code == 200


def test_path_tricks_are_refused(tmp_path):
    add_workspace_project("a", make_project(tmp_path / "pa", n=2))
    P.set_current("a")
    c = TestClient(A.app)
    for bad in ("..%2F..%2Fregistry.json", "%2Fetc%2Fpasswd", "img1001%00.jpg", "a" * 200, "C%3A%5CWindows%5Cwin.ini"):
        r = c.get(f"/api/image/{bad}")
        assert r.status_code in (404, 422) or r.headers["content-type"].startswith("text/html"), bad  # html = the app shell
        assert not r.headers["content-type"].startswith("image/"), bad


def test_static_fallback_does_not_leave_the_frontend_folder():
    """The catch-all route must never serve backend source or any other file outside frontend/dist."""
    c = TestClient(A.app)
    for u in ("/..%2f..%2fbackend%2fapp.py", "/%2e%2e%2f%2e%2e%2fbackend%2fapp.py", "/..%5c..%5cbackend%5capp.py",
              "/..%2f..%2f..%2f..%2f..%2f..%2f..%2f..%2fWindows%2fwin.ini"):
        r = c.get(u)
        assert "HardPick API" not in r.text and "[fonts]" not in r.text and r.headers["content-type"].startswith("text/html"), u


@needs_bdd
def test_project_without_results_answers_409_not_500(tmp_path):
    pe = make_project(tmp_path / "pe")  # ingest done, committee not run yet: no scores, no lists, no results
    (pe / "scores" / "U_scores_ws.parquet").unlink()
    add_workspace_project("empty", pe)
    P.set_current("empty")
    c = TestClient(A.app)
    for u in ("/api/pool", "/api/committee", "/api/methods?budget=10", "/api/labeling", "/api/evaluate?method=rnd"):
        r = c.get(u)
        assert r.status_code == 409 and r.json()["code"] == "no_data", (u, r.status_code, r.text[:80])
    P.set_current("bdd")
    assert c.get("/api/project").status_code == 200  # the demo is unaffected


# ------------------------------------------------------------------ regression
@needs_bdd
def test_bdd_and_mock_api_unchanged():
    """Every read-only endpoint of the BDD and mock projects equals the snapshot taken before M0."""
    import compare_snapshots
    import snapshot_api

    here = Path(__file__).parent
    out = here / "snapshots" / "now.json"
    snapshot_api.main(str(out))
    try:
        compare_snapshots.main(str(here / "snapshots" / "before.json"), str(out))
    except SystemExit as e:
        assert e.code == 0
    finally:
        out.unlink(missing_ok=True)
