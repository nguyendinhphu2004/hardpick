"""The Overview, Object concepts and Findings pages of a folder project show the same things as the BDD demo, from its own files."""
import json

import pytest
from fastapi.testclient import TestClient  # noqa: F401  (fixture type)

import pipeline as PL
from test_m3_committee import fake_predict  # noqa: F401
from test_m4_select import fake_embed  # noqa: F401
from test_m5_labels import labelled_ready
from test_m6_train import client, fake_models, registry, train, trained_ready  # noqa: F401
from conftest import needs_ml  # noqa: E402


@needs_ml
def test_overview_before_any_training_lists_the_locked_lists_untrained(client, tmp_path, fake_predict, fake_embed):
    pid, ws = labelled_ready(client, tmp_path)
    d = client.get("/api/project").json()
    assert d["kind"] == "project" and d["budget"] == 14
    assert d["next"]["key"] == "labels" and d["next"]["link"] == "/labeling" and d["result"] is None
    assert d["project"]["models"] == 0 and d["project"]["lists"] >= 5
    assert d["experiments"] and all(r["trained"] is False and r["map"] is None for r in d["experiments"])
    assert d["hist"]["k"] >= 1 and len(d["hist"]["hist"]) == 20
    assert any("No model has been trained" in a["text"] for a in d["alerts"])
    assert "flow" not in d and "steps" not in d  # the workflow picture is gone from the Overview


@needs_ml
def test_overview_after_evaluation_puts_the_two_trained_lists_first(client, tmp_path, fake_predict, fake_embed, fake_models):
    pid, ws, gt = trained_ready(client, tmp_path, fake_predict, fake_embed)
    train(client, pid, 1)
    assert client.post(f"/api/projects/{pid}/stages/evaluate/run").status_code == 200
    from test_m2_pipeline import wait_stage
    assert wait_stage(client, pid, "evaluate", ("done", "failed"), timeout=60)["state"] == "done"
    d = client.get("/api/project").json()
    assert d["project"]["models"] == 2 and d["next"]["key"] == "done" and d["epochs"] == 1
    r = d["result"]
    (m,) = r["methods"]  # one method was trained
    assert m["list"] != r["control"]["list"] and r["control"]["list"].startswith("rnd") and m["delta"] == round(m["map"] - r["control"]["map"], 2) and m["fair"]
    assert d["project"]["models_total"] == 2
    top = d["experiments"][:2]
    assert all(r["trained"] for r in top) and not any(r["trained"] for r in d["experiments"][2:])
    ev = json.loads((ws / "evaluation" / "results.json").read_text())
    assert {r["list"]: r["map"] for r in top} == {k: round(v["mAP"] * 100, 2) for k, v in ev["arms"].items()}
    rnd = next(r for r in top if r["id"] == "rnd")
    obj = next(r for r in top if r["id"] != "rnd")
    assert rnd["delta"] == 0 and obj["delta"] == round(obj["map"] - rnd["map"], 2)
    assert any("one run each" in a["text"] for a in d["alerts"])  # the honest reading is part of the page


@needs_ml
def test_findings_say_what_the_run_shows_and_its_limits(client, tmp_path, fake_predict, fake_embed, fake_models):
    pid, ws, gt = trained_ready(client, tmp_path, fake_predict, fake_embed)
    d = client.get("/api/findings").json()
    assert d["project"] is True and d["headline"] and d["limits"]
    assert any("Small test set" in k for k, _ in d["limits"]) and "BDD100K" not in json.dumps(d)  # nothing from the demo's experiments leaks in
    train(client, pid, 1)
    client.post(f"/api/projects/{pid}/stages/evaluate/run")
    from test_m2_pipeline import wait_stage
    wait_stage(client, pid, "evaluate", ("done", "failed"), timeout=60)
    d = client.get("/api/findings").json()
    assert any(k == "Measured result" for k, _ in d["headline"]) and d["wrong"]


@needs_ml
def test_concepts_page_uses_the_cached_table_and_asks_nothing_when_it_exists(client, tmp_path, fake_predict, fake_embed):
    pid, ws = labelled_ready(client, tmp_path)
    import app as A
    cls = sorted(A.R.objects().label.unique().tolist())
    (ws / "selections" / "concepts.json").write_text(json.dumps({"seed": 0, "rows": [{"class": int(c), "n_objects": int((A.R.objects().label == c).sum()), "k_init": 3, "k_valid": 3} for c in cls]}))
    d = client.get("/api/concepts").json()
    assert d["project"] is True and d["classes"] and d["total"] == 3 * len(cls) and len(d["u_hist"]) == 20
    for h in d["hardest"]:
        assert 0 <= h["x1"] < h["x2"] and 0 <= h["y1"] < h["y2"]  # crop boxes are in the original picture's pixels
        assert client.get(f"/api/crop/{h['image_id']}?x1={h['x1']}&y1={h['y1']}&x2={h['x2']}&y2={h['y2']}&size=120").status_code == 200


@needs_ml
def test_selecting_again_drops_the_concept_table(client, tmp_path, fake_predict, fake_embed):
    pid, ws = labelled_ready(client, tmp_path)
    f = ws / "selections" / "concepts.json"
    f.write_text("{}")
    assert not any((ws / d).exists() and any((ws / d).iterdir()) for d in ("labels", "models"))  # nothing depends on the lists yet
    PL._select_build(PL.P.get(pid), ws, {"budget": 14})
    assert not f.exists()  # the table belonged to the lists that are about to be replaced


def test_pages_work_after_scoring_before_any_list_is_selected(client, tmp_path, fake_predict, fake_embed):
    """A scored pool with no locked lists yet: Overview, Findings and Object concepts answer instead of failing."""
    from test_m4_select import embedded_project
    pid = embedded_project(client, tmp_path, 60)
    client.post(f"/api/projects/{pid}/open")
    d = client.get("/api/project")
    assert d.status_code == 200, d.text
    d = d.json()
    assert d["kind"] == "project" and d["budget"] is None and d["experiments"] == [] and d["project"]["lists"] == 0
    assert d["next"]["key"] == "select" and d["scored"] is True and d["hist"] is not None
    f = client.get("/api/findings")
    assert f.status_code == 200 and f.json()["project"] is True


def test_folder_project_takes_its_own_number_of_images_to_label(client, tmp_path):
    folder = tmp_path / "imgs"
    folder.mkdir()
    from PIL import Image
    for i in range(30):
        Image.new("RGB", (64, 48), (i * 8 % 255, 10, 10)).save(folder / f"{i:03d}.jpg")
    body = {"name": "Small folder", "domain": "dashcam", "source": {"kind": "folder", "uri": str(folder)}, "classes": ["car"],
            "test_frac": 0.15, "val_frac": 0.05, "round_budget": 5, "first_round": "random", "night_floor": True}
    r = client.post("/api/projects", json=body)
    assert r.status_code == 200, r.text
    p = r.json()
    p = p.get("project", p)
    assert p["round_budget"] == 5 and p["night_floor"] is False
    bad = client.post("/api/projects", json={**body, "name": "Small folder two", "round_budget": 2})
    assert bad.status_code in (400, 422) and "at least 5" in bad.text


def test_the_page_is_never_cached_but_hashed_assets_may_be(client):
    import app as A
    if not A.DIST.exists():
        pytest.skip("frontend not built")
    r = client.get("/labeling")
    assert r.status_code == 200 and r.headers.get("cache-control") == "no-cache"


def test_overview_right_after_import_says_to_score_and_shows_no_empty_figures(client, tmp_path):
    """Before the committee has run, the Overview answers with what to do next instead of failing or showing made-up numbers."""
    from test_m2_pipeline import make_project
    pid = make_project(client, tmp_path, 20, name="Just imported")
    client.post(f"/api/projects/{pid}/open")
    r = client.get("/api/project")
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["next"]["key"] == "score" and d["next"]["link"] == "/pipeline"
    assert d["hist"] is None and d["experiments"] == [] and d["result"] is None and d["scored"] is False
    assert d["project"]["models"] == 0 and d["project"]["lists"] == 0 and d["project"]["gpu_hours"] == 0
    assert not any("trained" in a["text"] for a in d["alerts"])  # nothing about training before there is even a list


def test_blind_class_alert_names_only_the_classes_the_project_chose(client, tmp_path):
    from test_m2_pipeline import make_project
    import projects as P
    pid = make_project(client, tmp_path, 20, name="Few classes")
    P.get(pid)["classes"] = ["car", "pedestrian"]
    client.post(f"/api/projects/{pid}/open")
    assert not any("cannot see" in a["text"] for a in client.get("/api/project").json()["alerts"])
    P.get(pid)["classes"] = ["car", "rider"]
    assert any("cannot see rider" in a["text"] for a in client.get("/api/project").json()["alerts"])
