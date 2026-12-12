"""P0 of docs/DESKTOP_ARCHITECTURE.md: project files and library, layout migration and manifests, worker events,
model catalog, this computer's device decision. No GPU and no torch needed."""
import json
import shutil
import sys
from pathlib import Path

import pytest

import jobs as J
import machine as MC
import manifests as MF
import migrations as MG
import pipeline as PL
import projects as P

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from hardsel import model_store as MS  # noqa: E402
from hardsel import protocol as HP  # noqa: E402


@pytest.fixture(autouse=True)
def lib(tmp_path, monkeypatch):
    P.configure(tmp_path / "ws")
    yield tmp_path / "ws"
    monkeypatch.delenv("HARDPICK_DEMO", raising=False)
    P.configure(tmp_path / "ws-after")


def folder_project(pid="fp", name="Folder one"):
    p = P._p(id=pid, kind="workspace", workspace=pid, name=name, classes=["car", "bus"], stage="ready",
             first_round="random", night_floor=False, ingest={"test_frac": 0.15, "val_frac": 0.05, "seed": 0})
    (P.WORKSPACES / pid).mkdir(parents=True, exist_ok=True)
    P.STATE["projects"].insert(0, p)
    P.STATE["current"] = pid
    P.save()
    return p


# ---------------------------------------------------------------------------------------------- library and project files
def test_folder_project_settings_live_in_its_folder(lib):
    folder_project()
    doc = json.loads((lib / "fp" / P.PROJECT_FILE).read_text(encoding="utf-8"))
    assert doc["schema_version"] == P.PROJECT_SCHEMA and doc["classes"] == ["car", "bus"]
    assert "night_floor" not in doc and "first_round" not in doc and "favourite" not in doc  # BDD-only and per-user fields stay out
    entry = next(e for e in json.loads((lib / "library.json").read_text(encoding="utf-8"))["projects"] if e["id"] == "fp")
    assert set(entry) == {"id", "kind", "workspace", "name", "favourite", "archived"}  # the library is only a list
    P.load()
    assert P.get("fp")["classes"] == ["car", "bus"] and P.STATE["current"] == "fp"


def test_a_missing_project_folder_is_kept_and_named(lib):
    folder_project()
    shutil.rmtree(lib / "fp")
    P.load()
    p = P.get("fp")
    assert p and p.get("missing") and "missing" in p["error"]
    P.save()  # saving must not recreate the folder or forget the entry
    assert not (lib / "fp").exists() and any(e["id"] == "fp" for e in json.loads((lib / "library.json").read_text())["projects"])


def test_a_copied_project_folder_opens_on_another_library(lib, tmp_path):
    folder_project()
    elsewhere = tmp_path / "usb" / "Dự án copy"  # accented path, outside the library folder
    shutil.copytree(lib / "fp", elsewhere)
    P.configure(tmp_path / "other-computer")
    p = P.open_folder(str(elsewhere))
    assert p["classes"] == ["car", "bus"] and P.ws_dir(p).resolve() == elsewhere.resolve() and P.STATE["current"] == p["id"]
    assert P.open_folder(str(elsewhere))["id"] == p["id"]  # opening twice does not duplicate
    with pytest.raises(ValueError):
        P.open_folder(str(tmp_path))


def test_demo_pack_can_be_left_out(lib, monkeypatch):
    folder_project()
    monkeypatch.setenv("HARDPICK_DEMO", "0")
    P.load()
    ids = {p["id"] for p in P.STATE["projects"]}
    assert ids == {"fp"} and P.STATE["current"] == "fp"


def test_old_registry_with_a_folder_project_is_split(lib):
    lib.mkdir(parents=True)
    (lib / "w1").mkdir()
    old = P._p(id="w1", kind="workspace", workspace="w1", name="Old one", classes=["car"], favourite=True)
    (lib / "registry.json").write_text(json.dumps({"version": 1, "projects": [old], "current": "w1"}), encoding="utf-8")
    P.load()
    assert P.get("w1")["favourite"] is True and P.STATE["current"] == "w1"
    assert json.loads((lib / "w1" / P.PROJECT_FILE).read_text())["classes"] == ["car"]


# ---------------------------------------------------------------------------------------------- layout migration + manifests
def _done_job(ws: Path, stage: str, jid: str, fp: str = "fp1"):
    (ws / "jobs").mkdir(exist_ok=True)
    J._atomic_write(ws / "jobs" / f"{jid}.json", {"id": jid, "stage": stage, "state": "done", "input_fp": fp, "argv": ["python"],
                                                   "params": {}, "started_at": 1.0, "finished_at": 3.0, "env": {"HARDPICK_DEVICE": "cpu"}})


def test_v0_workspace_gets_a_version_and_backfilled_manifests(lib):
    p = folder_project()
    ws = P.ws_dir(p)
    (ws / "splits").mkdir()
    (ws / "splits" / "U.txt").write_text("a\nb")
    (ws / "images.parquet").write_bytes(b"x")
    (ws / "project.json").write_text(json.dumps({"found": 2}))  # written by an older ingest: no schema_version
    _done_job(ws, "ingest", "20260101-000000-0001")
    r = PL.migrate_workspace(p)
    assert r["from"] == 0 and r["to"] == MG.CURRENT and MG.version(ws) == MG.CURRENT
    man = MF.read(ws, "ingest")
    assert man["backfilled"] and man["run_id"] == "20260101-000000-0001" and man["device"]["asked"] == "cpu"
    assert {o["path"] for o in man["outputs"]} == {"images.parquet", "splits/U.txt", "project.json"}
    assert all(len(o["sha256"]) == 64 for o in man["outputs"])
    assert (ws / ".backup").exists() and (ws / "migrations.log").exists()
    assert PL.migrate_workspace(p)["log"] == []  # nothing left to do the second time


def test_a_newer_workspace_is_read_only(lib):
    p = folder_project()
    ws = P.ws_dir(p)
    (ws / "project.json").write_text(json.dumps({"schema_version": MG.CURRENT + 1}))
    assert "newer" in PL.migrate_workspace(p) and "newer HardPick" in p["error"]
    with pytest.raises(PL.Refused, match="newer HardPick"):
        PL.run_stage(p, "ingest")
    assert json.loads((ws / "project.json").read_text())["schema_version"] == MG.CURRENT + 1  # never rewritten


def test_manifest_records_lineage(tmp_path):
    ws = tmp_path
    (ws / "a.txt").write_text("hello")
    MF.write(ws, MF.build("score", ("committee",), ws, {"id": "j2", "input_fp": "f"}, [ws / "a.txt"]))
    assert MF.read(ws, "score")["upstream"] == {"committee": None}
    MF.write(ws, MF.build("committee", (), ws, {"id": "j1"}, []))
    MF.write(ws, MF.build("score", ("committee",), ws, {"id": "j3"}, [ws / "a.txt"]))
    m = MF.read(ws, "score")
    assert m["upstream"] == {"committee": "j1"} and m["outputs"][0]["sha256"].startswith("2cf24dba")
    assert len((ws / "manifests" / "history.jsonl").read_text().splitlines()) == 3


# ---------------------------------------------------------------------------------------------- worker events
def test_protocol_reads_new_and_old_lines(capsys):
    HP.progress(3, 10, "três", member="c1")
    HP.metrics({"a": 1})
    out = capsys.readouterr().out.splitlines()
    assert HP.parse(out[0]) == {"v": 1, "type": "progress", "done": 3, "total": 10, "msg": "três", "member": "c1"}
    assert HP.parse(out[1])["data"] == {"a": 1}
    assert HP.parse("@@progress 4 8 old style")["done"] == 4 and HP.parse('@@metrics {"x": 2}')["data"] == {"x": 2}
    assert HP.parse('@@hp {"v": 99, "type": "progress"}') is None  # from a newer worker: not misread
    assert HP.parse("Epoch 3/3") is None and J.parse_progress("@@hp " + json.dumps({"v": 1, "type": "progress", "done": 1, "total": 2, "msg": "m"})) == (1, 2, "m")


def test_runner_keeps_the_error_code(tmp_path):
    code = ("import sys; sys.path.insert(0, %r); from hardsel import protocol as HP; HP.error('bad_input', 'Two images share a name'); sys.exit(2)"
            % str(Path(__file__).resolve().parents[2] / "src"))
    r = J.Runner()
    try:
        j = r.submit(tmp_path, project="t", stage="s", argv=[sys.executable, "-c", code])
        assert r.wait_idle(30)
        j = J.read_job(tmp_path / "jobs", j["id"])
        assert j["state"] == "failed" and j["error"] == "Two images share a name" and j["error_code"] == "bad_input"
    finally:
        r.shutdown()


# ---------------------------------------------------------------------------------------------- model catalog
@pytest.fixture
def small_catalog(tmp_path, monkeypatch):
    f = tmp_path / "w.bin"
    f.write_bytes(b"weights!")
    cat = tmp_path / "catalog.json"
    cat.write_text(json.dumps({"schema_version": 1, "models": [{"id": "m", "name": "Tiny", "role": "committee", "file": "w.bin",
                                                                "url": "http://127.0.0.1:9/none", "sha256": MS.sha256(f), "size": 8,
                                                                "license": "MIT", "redistributable": "yes", "legacy_dirs": [str(tmp_path)]}]}))
    monkeypatch.setattr(MS, "CATALOG", cat)
    monkeypatch.setenv("HARDPICK_MODELS", str(tmp_path / "store"))
    return f


def test_catalog_uses_a_file_only_when_its_hash_matches(small_catalog, monkeypatch):
    assert MS.path("m") == small_catalog and MS.status()[0]["present"]
    small_catalog.write_bytes(b"weightz!")  # same size, other content
    assert MS.find("m") is None
    monkeypatch.setenv("HARDPICK_OFFLINE", "1")
    with pytest.raises(MS.WeightsError, match="not on this computer"):
        MS.path("m")


def test_a_failed_download_installs_nothing(small_catalog):
    small_catalog.unlink()
    with pytest.raises(MS.WeightsError, match="Could not download"):
        MS.download("m")
    assert not list((MS.store_dir()).glob("w.bin*"))


def test_the_real_catalog_is_complete():
    for mid, e in MS.catalog().items():
        assert len(e["sha256"]) == 64 and e["url"].startswith("https://") and e["size"] > 0 and e["license"], mid


# ---------------------------------------------------------------------------------------------- this computer
GPU = {"vendor": "nvidia", "index": 0, "name": "RTX test", "vram_gb": 4.0, "driver": "555.99", "compute": "8.6"}


def hw(*gpus, ram=16.0, apple=False):
    return {"gpus": list(gpus), "gpu_note": "" if gpus else "nvidia-smi not found", "ram_gb": ram, "os": {"non_ascii_home": False}, "apple_silicon": apple}


AUTO = {"device": "auto", "allow_cpu_training": False}


@pytest.mark.parametrize("h, deep, st, device, train", [
    (hw(GPU), {"ok": True, "cuda": True}, AUTO, "cuda:0", True),
    (hw(GPU), None, AUTO, "cuda:0", True),  # not checked with torch yet: trust nvidia-smi, with a warning
    (hw({**GPU, "vram_gb": 3.0}), {"ok": True, "cuda": True}, AUTO, "cuda:0", False),  # runs the committee, too small to train
    (hw({**GPU, "vram_gb": 1.0}), {"ok": True, "cuda": True}, AUTO, "cpu", False),
    (hw({**GPU, "compute": "3.5"}), {"ok": True, "cuda": True}, AUTO, "cpu", False),  # too old for this PyTorch
    (hw(GPU), {"ok": True, "cuda": False, "cuda_error": "driver too old"}, AUTO, "cpu", False),
    (hw(), None, AUTO, "cpu", False),
    (hw(), None, {"device": "auto", "allow_cpu_training": True}, "cpu", True),
    (hw(GPU), {"ok": True, "cuda": True}, {"device": "cpu", "allow_cpu_training": False}, "cpu", False),
    (hw(apple=True), {"ok": True, "mps": True}, AUTO, "mps", False),
])
def test_device_decision(h, deep, st, device, train):
    d = MC.decide(h, deep, st)
    assert d["device"] == device and d["train_allowed"] is train
    assert d["train_allowed"] or d["train_why"]  # a refusal always says why


def test_driver_problem_is_explained():
    d = MC.decide(hw(GPU), {"ok": True, "cuda": False, "cuda_error": "CUDA driver version is insufficient"}, AUTO)
    assert any("driver" in r for r in d["reasons"])


def test_machine_settings_are_validated_and_reach_jobs(tmp_path, monkeypatch):
    monkeypatch.setenv("HARDPICK_DATA", str(tmp_path / "data"))
    with pytest.raises(ValueError):
        MC.save_settings({"device": "tpu"})
    MC.save_settings({"device": "cpu"})
    MC.snapshot()
    assert MC.job_env()["HARDPICK_DEVICE"] == "cpu" and MC.job_env()["PYTHONUTF8"] == "1"
    assert "processor" in MC.train_block()
    MC.save_settings({"allow_cpu_training": True})
    assert MC.train_block() == ""
