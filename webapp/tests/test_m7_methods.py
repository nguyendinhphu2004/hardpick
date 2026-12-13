"""M7: several selection methods in one project. Each chosen list is labeled, trained and evaluated against ONE random control of the
same size; a method can be added after others were trained, without touching what they were trained on."""
import json
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import app as A
import labels as LB
import pipeline as PL
import projects as P

from test_m2_pipeline import states, wait_stage
from test_m3_committee import fake_predict  # noqa: F401  (fixture)
from test_m4_select import fake_embed  # noqa: F401  (fixture)
from test_m5_labels import coco_gt, labelled_ready, run_labels
from test_m6_train import fake_models, train  # noqa: F401  (fixture)
from conftest import needs_ml  # noqa: E402


@pytest.fixture(autouse=True)
def registry(tmp_path):
    P.configure(tmp_path / "ws")
    yield
    P.configure(tmp_path / "ws-after")


@pytest.fixture
def client():
    return TestClient(A.app)


def methods_of(ws: Path, budget=14) -> list[str]:
    lists = json.loads((ws / "selections" / "manifest.json").read_text(encoding="utf-8"))["lists"]
    return [n for n in lists if not n.startswith("rnd-") and n.endswith(f"_{budget}")]


def evaluate(client, pid):
    assert client.post(f"/api/projects/{pid}/stages/evaluate/run").status_code == 200
    s = wait_stage(client, pid, "evaluate", ("done", "failed"), timeout=60)
    assert s["state"] == "done", s["job"]
    return s


# ------------------------------------------------------------------------------------------------ the rules, without running anything
def fake_ws(tmp_path, lists, trained=()):
    ws = tmp_path / "w"
    (ws / "selections").mkdir(parents=True)
    (ws / "selections" / "manifest.json").write_text(json.dumps({"lists": {n: {} for n in lists}}), encoding="utf-8")
    for t in trained:
        (ws / "models" / t).mkdir(parents=True)
    (ws / "models").mkdir(exist_ok=True)
    (ws / "models" / "_images").mkdir(exist_ok=True)  # the shared picture cache is not a model
    f = tmp_path / "labels.json"
    f.write_text("{}", encoding="utf-8")
    return ws, str(f)


def test_the_choice_of_lists_is_checked_and_put_in_a_fixed_order(tmp_path):
    lists = ["rnd-s0_14", "rnd-s1_14", "cnt_14", "obj-cmt_14", "div-cmt_14", "obj-cmt_20", "rnd-s0_20"]
    ws, f = fake_ws(tmp_path, lists)
    q = PL._labels_params({}, ws, {"source": "simulate", "path": f, "lists": ["div-cmt_14", "obj-cmt_14", "obj-cmt_14"]})
    assert q["lists"] == ["obj-cmt_14", "div-cmt_14"]  # the manifest's order, each once, whatever order they were ticked in
    assert q["import"] == ["obj-cmt_14", "div-cmt_14", "rnd-s0_14"] and q["keep"] == [] and q["list"] == "obj-cmt_14"
    assert PL._labels_params({}, ws, {"source": "simulate", "path": f, "lists": "cnt_14,obj-cmt_14"})["lists"] == ["cnt_14", "obj-cmt_14"]
    assert PL._labels_params({}, ws, {"source": "import", "path": f, "list": "cnt_14"})["import"] == ["cnt_14", "rnd-s0_14"]  # the old single-list request
    bad = [({"lists": []}, "at least one"), ({"lists": ["rnd-s1_14"]}, "random list is the control"), ({"lists": ["nope_14"]}, "not one of the locked lists"),
           ({"lists": ["obj-cmt_14", "obj-cmt_20"]}, "different sizes"), ({"lists": [3]}, "by name"), ({"lists": "obj-cmt_14", "source": "x"}, "Choose")]
    for extra, why in bad:
        with pytest.raises(PL.Refused, match=why):
            PL._labels_params({}, ws, {"source": "simulate", "path": f, **extra})
    with pytest.raises(PL.Refused, match="not found"):
        PL._labels_params({}, ws, {"source": "simulate", "path": str(tmp_path / "missing.json"), "lists": ["cnt_14"]})


def test_trained_lists_stay_and_only_the_others_are_read(tmp_path):
    ws, f = fake_ws(tmp_path, ["rnd-s0_14", "cnt_14", "obj-cmt_14", "div-cmt_14"], trained=["obj-cmt_14", "rnd-s0_14"])
    assert PL.trained_lists(ws) == ["obj-cmt_14", "rnd-s0_14"]
    q = PL._labels_params({}, ws, {"source": "simulate", "path": f, "lists": ["div-cmt_14"]})  # obj-cmt not ticked: it stays anyway
    assert q["lists"] == ["obj-cmt_14", "div-cmt_14"] and q["import"] == ["div-cmt_14"] and q["keep"] == ["obj-cmt_14", "rnd-s0_14"]
    with pytest.raises(PL.Refused, match="nothing new to label"):
        PL._labels_params({}, ws, {"source": "simulate", "path": f, "lists": ["obj-cmt_14"]})
    with pytest.raises(PL.Refused, match="nothing new to label"):
        PL._labels_params({}, ws, {"source": "simulate", "path": f, "lists": []})
    # a training stopped before the control started: the control has no model yet, so it is read again with the new list
    ws2, f2 = fake_ws(tmp_path / "b", ["rnd-s0_14", "cnt_14", "obj-cmt_14"], trained=["obj-cmt_14"])
    q = PL._labels_params({}, ws2, {"source": "simulate", "path": f2, "lists": ["cnt_14"]})
    assert q["keep"] == ["obj-cmt_14"] and q["import"] == ["cnt_14", "rnd-s0_14"] and q["lists"] == ["cnt_14", "obj-cmt_14"]


def test_labels_are_not_imported_while_a_model_trains(tmp_path, monkeypatch):
    ws, f = fake_ws(tmp_path, ["rnd-s0_14", "cnt_14"])
    monkeypatch.setattr(PL, "_latest", lambda p, k: {"state": "running"} if k == "train" else None)
    with pytest.raises(PL.Refused, match="Train model is running"):
        PL._labels_build({"id": "x"}, ws, {"source": "simulate", "path": f, "lists": ["cnt_14"]})


def test_every_method_is_compared_with_the_one_control():
    arms = {"obj-cmt_14": {"mAP": 0.30, "AP50": 0.5, "epochs": 2}, "cnt_14": {"mAP": 0.20, "AP50": 0.4, "epochs": 1}, "rnd-s0_14": {"mAP": 0.25, "AP50": 0.45, "epochs": 2}}
    c = LB.compare(arms)
    assert c["control"] == "rnd-s0_14" and set(c["vs_control"]) == {"obj-cmt_14", "cnt_14"} and "difference" not in c
    assert c["vs_control"]["obj-cmt_14"] == {"mAP": 0.05, "AP50": 0.05, "same_epochs": True} and c["vs_control"]["cnt_14"]["same_epochs"] is False
    one = LB.compare({k: arms[k] for k in ("obj-cmt_14", "rnd-s0_14")})
    assert one["difference"] == {"first": "obj-cmt_14", "second": "rnd-s0_14", "mAP": 0.05, "AP50": 0.05, "same_epochs": True}
    assert LB.compare({"obj-cmt_14": arms["obj-cmt_14"]}) == {}  # no control: nothing to compare with
    # a results file written before several methods: only "arms" (and "difference"); the comparison is rebuilt from the arms
    assert PL.comparisons({"arms": arms})["cnt_14"]["mAP"] == -0.05 and PL.comparisons(None) == {} and PL.comparisons({"arms": {}}) == {}


def test_a_package_holds_every_list_once_with_one_control(tmp_path):
    ws = tmp_path / "w"
    (ws / "selections").mkdir(parents=True)
    for n, ids in {"a_4": "i1 i2 i3 i4", "b_4": "i3 i4 i5 i6", "rnd-s0_4": "i6 i7 i8 i9"}.items():
        (ws / "selections" / f"{n}.txt").write_text(ids, encoding="utf-8")
    g = LB.package_ids(ws, ["a_4", "b_4"], {"i2"})
    assert list(g) == ["a_4", "b_4", "rnd-s0_4"] and g["a_4"] == ["i1", "i3", "i4"]
    assert list(LB.package_ids(ws, "a_4", set())) == ["a_4", "rnd-s0_4"]  # one list, as before
    assert list(LB.package_ids(ws, ["b_4"], set(), with_control=False)) == ["b_4"]
    with pytest.raises(LB.LabelError):
        LB.package_ids(ws, [], set())


# ------------------------------------------------------------------------------------------------ the whole flow, with stand-in models
@needs_ml
def test_two_methods_are_labeled_trained_one_after_another_and_compared(client, tmp_path, fake_predict, fake_embed, fake_models):
    pid, ws = labelled_ready(client, tmp_path)
    m1, m2 = methods_of(ws)[:2]
    page = client.get("/api/labeling").json()
    assert page["trained"] == [] and page["labeled"] == []
    pk = client.get(f"/api/package.json?lists={m2},{m1}").json()  # one file for both lists and the control
    want = set(LB.package_ids(ws, [m2, m1], set()).keys())
    assert set(pk["info"]["lists"]) == want and len(pk["images"]) == len({i for g in LB.package_ids(ws, [m1, m2], set()).values() for i in g})
    assert client.get(f"/api/package.txt?lists={m1},{m2}").text.split() and client.get(f"/api/package.csv?lists={m1}").status_code == 200
    assert client.get("/api/package.json?lists=nope_14").status_code == 404 and client.get("/api/package.json").status_code == 404

    gt = coco_gt(ws, tmp_path / "gt.json")
    run_labels(client, pid, {"source": "simulate", "path": str(gt), "lists": [m2, m1]})
    idx = json.loads((ws / "labels" / "index.json").read_text(encoding="utf-8"))
    order = [n for n in methods_of(ws) if n in (m1, m2)]
    assert list(idx["lists"]) == [*order, "rnd-s0_14"] and idx["kept"] == []
    assert client.get("/api/labeling").json()["labeled"] == [*order, "rnd-s0_14"]
    opt = states(client, pid)["train"]["options"]["train"]
    assert opt["arms"] == [*order, "rnd-s0_14"] and opt["default"] == 1

    r, s = train(client, pid, 2)
    assert s["state"] == "done" and {PL.arm_state(ws, a)["epochs_done"] for a in opt["arms"]} == {2}
    s = evaluate(client, pid)
    assert {k for k, _ in s["facts"]} >= {f"{m1} minus random", f"{m2} minus random"}
    ev = client.get("/api/evaluation").json()
    assert ev["control"] == "rnd-s0_14" and set(ev["comparisons"]) == {m1, m2} and all(d["same_epochs"] for d in ev["comparisons"].values())
    assert set(ev["names"]) == set(opt["arms"]) and "difference" not in ev["results"]
    ov = client.get("/api/project").json()
    res = ov["result"]
    assert [m["list"] for m in res["methods"]] == sorted([m1, m2], key=lambda n: -ev["results"]["arms"][n]["mAP"])
    assert res["control"]["list"] == "rnd-s0_14" and ov["project"]["models"] == ov["project"]["models_total"] == 3
    fi = client.get("/api/findings").json()
    assert any(h[0] == "Measured result" and m1 in h[1] and m2 in h[1] for h in fi["headline"])
    assert any(lim[0] == "Several methods, one random list" for lim in fi["limits"])


@needs_ml
def test_a_method_added_later_leaves_the_trained_ones_untouched(client, tmp_path, fake_predict, fake_embed, fake_models):
    pid, ws = labelled_ready(client, tmp_path)
    m1, m2 = methods_of(ws)[:2]
    gt = coco_gt(ws, tmp_path / "gt.json")
    run_labels(client, pid, {"source": "simulate", "path": str(gt), "lists": [m1]})
    train(client, pid, 2)
    evaluate(client, pid)
    before = pd.read_parquet(ws / "labels" / "labels.parquet")
    gt_bytes = (ws / "gt" / "gt.parquet").read_bytes()
    states_before = {a: (ws / "models" / a / "state.json").read_text(encoding="utf-8") for a in (m1, "rnd-s0_14")}

    # labels can be imported again with models in place; the package only holds the new list (the control is trained)
    assert states(client, pid)["labels"]["can_run"]
    pk = client.get(f"/api/package.json?lists={m1},{m2}").json()
    assert list(pk["info"]["lists"]) == [m2]
    assert client.get(f"/api/package.json?lists={m1}").status_code == 409  # nothing new in it
    other = coco_gt(ws, tmp_path / "other.json", seed=7)  # another labelled file: the trained lists must not take its boxes
    run_labels(client, pid, {"source": "simulate", "path": str(other), "lists": [m2]})
    idx = json.loads((ws / "labels" / "index.json").read_text(encoding="utf-8"))
    assert list(idx["lists"]) == [n for n in methods_of(ws) if n in (m1, m2)] + ["rnd-s0_14"]
    assert idx["kept"] == [m1, "rnd-s0_14"] and idx["imported"] == [m2] and idx["lists"][m1]["kept"] and "gt" not in idx
    after = pd.read_parquet(ws / "labels" / "labels.parquet")
    for keep in (m1, "rnd-s0_14"):
        a = before[before["list"] == keep].reset_index(drop=True)
        b = after[after["list"] == keep].reset_index(drop=True)
        pd.testing.assert_frame_equal(a, b, check_dtype=False)
    assert (after["list"] == m2).any() and (ws / "gt" / "gt.parquet").read_bytes() == gt_bytes  # the ground truth stays
    assert {a: (ws / "models" / a / "state.json").read_text(encoding="utf-8") for a in states_before} == states_before

    s = states(client, pid)
    opt = s["train"]["options"]["train"]
    assert s["train"]["state"] in ("ready", "stale") and s["train"]["can_run"] and opt["epochs_done"][m2] == 0 and opt["default"] == 2  # catch the new one up with the others
    assert s["evaluate"]["state"] != "done"
    n_ck = len(list((ws / "models" / m1 / "run").glob("checkpoint_*.ckpt")))
    r, s = train(client, pid, 2)
    assert s["state"] == "done" and PL.arm_state(ws, m2)["epochs_done"] == 2
    assert len(list((ws / "models" / m1 / "run").glob("checkpoint_*.ckpt"))) == n_ck  # the trained one was left alone
    evaluate(client, pid)
    ev = client.get("/api/evaluation").json()
    assert set(ev["comparisons"]) == {m1, m2} and set(ev["results"]["arms"]) == {m1, m2, "rnd-s0_14"}


@needs_ml
def test_labelers_file_for_an_added_list_only_needs_its_new_images(client, tmp_path, fake_predict, fake_embed, fake_models):
    pid, ws = labelled_ready(client, tmp_path)
    m1, m2 = methods_of(ws)[:2]
    gt = coco_gt(ws, tmp_path / "gt.json")
    run_labels(client, pid, {"source": "simulate", "path": str(gt), "lists": [m1]})
    train(client, pid, 1)
    pk = client.get(f"/api/package.json?lists={m2}").json()
    ids = {i["hardpick_id"] for i in pk["images"]}
    assert ids == set(LB.package_ids(ws, [m2], set(), with_control=False)[m2])
    returned = coco_gt(ws, tmp_path / "back.json", names=("person", "car"), only=ids)  # the labelers' file holds the package only
    run_labels(client, pid, {"source": "import", "path": str(returned), "lists": [m2]})
    idx = json.loads((ws / "labels" / "index.json").read_text(encoding="utf-8"))
    assert idx["lists"][m2]["mode"] == "import" and idx["lists"][m1]["mode"] == "simulate" and idx["lists"][m1]["kept"]


@needs_ml
def test_reset_then_a_new_choice_of_methods(client, tmp_path, fake_predict, fake_embed, fake_models):
    pid, ws = labelled_ready(client, tmp_path)
    m1, m2, m3 = methods_of(ws)[:3]
    gt = coco_gt(ws, tmp_path / "gt.json")
    run_labels(client, pid, {"source": "simulate", "path": str(gt), "lists": [m1, m2]})
    train(client, pid, 1)
    assert client.post(f"/api/projects/{pid}/models/reset").status_code == 200
    run_labels(client, pid, {"source": "simulate", "path": str(gt), "lists": [m3]})  # nothing trained: the new choice replaces the old one
    idx = json.loads((ws / "labels" / "index.json").read_text(encoding="utf-8"))
    assert list(idx["lists"]) == [m3, "rnd-s0_14"] and set(pd.read_parquet(ws / "labels" / "labels.parquet")["list"]) == {m3, "rnd-s0_14"}
    assert states(client, pid)["train"]["options"]["train"]["arms"] == [m3, "rnd-s0_14"]
