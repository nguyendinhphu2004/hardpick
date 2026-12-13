"""M5: the package sent to labelers, the labels that come back (or a simulated labeler), and what is refused."""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import app as A
import labels as LB
import projects as P

from test_m2_pipeline import run, states, wait_stage
from test_m3_committee import fake_predict  # noqa: F401  (fixture)
from test_m4_select import embedded_project, fake_embed, select  # noqa: F401  (fixtures)
from conftest import needs_ml  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def registry(tmp_path):
    P.configure(tmp_path / "ws")
    yield
    P.configure(tmp_path / "ws-after")


@pytest.fixture
def client():
    return TestClient(A.app)


def table_of(ws: Path) -> pd.DataFrame:
    return pd.read_parquet(ws / "images.parquet").set_index("image_id")


def coco_gt(ws: Path, path: Path, names=("person", "car", "dog"), seed=0, only=None, extra=None) -> Path:
    """A labelled COCO file over the project's pictures: three categories (one of them outside the 10 classes), one crowd box and
    one box that leaves the picture."""
    t = table_of(ws)
    rng = np.random.default_rng(seed)
    imgs, anns = [], []
    for k, (iid, r) in enumerate(t.iterrows(), 1):
        if only is not None and iid not in only:
            continue
        imgs.append({"id": k, "file_name": r["file"], "width": int(r["w"]), "height": int(r["h"])})
        for _ in range(int(rng.integers(1, 5))):
            x, y = rng.uniform(0, r["w"] * 0.6), rng.uniform(0, r["h"] * 0.6)
            anns.append({"id": len(anns) + 1, "image_id": k, "category_id": int(rng.integers(1, len(names) + 1)), "bbox": [x, y, rng.uniform(10, r["w"] * 0.3), rng.uniform(10, r["h"] * 0.3)], "iscrowd": 0})
        anns.append({"id": len(anns) + 1, "image_id": k, "category_id": 1, "bbox": [5, 5, 20, 20], "iscrowd": 1})
        anns.append({"id": len(anns) + 1, "image_id": k, "category_id": 2, "bbox": [r["w"] - 15, r["h"] - 15, 40, 40], "iscrowd": 0})  # leaves the picture
    d = {"images": imgs, "annotations": anns + (extra or []), "categories": [{"id": i + 1, "name": n} for i, n in enumerate(names)]}
    path.write_text(json.dumps(d), encoding="utf-8")
    return path


def labelled_ready(client, tmp_path, n=100, budget=14):
    pid = embedded_project(client, tmp_path, n)
    assert select(client, pid, budget).status_code == 200
    client.post(f"/api/projects/{pid}/open")
    return pid, P.workspace_for(pid).root


def run_labels(client, pid, params, want="done"):
    r = client.post(f"/api/projects/{pid}/stages/labels/run", json={"params": params})
    if r.status_code != 200:
        return r, None
    s = wait_stage(client, pid, "labels", ("done", "failed"), timeout=120)
    assert s["state"] == want, s["job"]
    return r, s


# ------------------------------------------------------------------------------------------------ layer 1: the functions
def test_class_names_and_synonyms():
    assert LB.class_of("Person") == 0 and LB.class_of("stop sign") == 9 and LB.class_of("Traffic_Light") == 8 and LB.class_of("dog") is None


def test_read_coco_explains_what_is_wrong(tmp_path):
    f = tmp_path / "x.json"
    f.write_text("{not json")
    with pytest.raises(LB.LabelError, match="not valid JSON"):
        LB.read_coco(f)
    f.write_text(json.dumps({"images": []}))
    with pytest.raises(LB.LabelError, match="Not a COCO file"):
        LB.read_coco(f)
    with pytest.raises(LB.LabelError, match="Cannot read"):
        LB.read_coco(tmp_path / "missing.json")


@pytest.mark.parametrize("bad", [
    {"images": [{"id": [1], "file_name": "a.jpg"}], "annotations": [], "categories": []},
    {"images": [{"id": 1, "file_name": "a.jpg", "hardpick_id": ["x"]}], "annotations": [], "categories": []},
    {"images": [{"id": 1}], "annotations": [{"id": 1, "image_id": {"a": 1}, "category_id": 1, "bbox": [0, 0, 1, 1]}], "categories": []},
    {"images": [{"id": 1}], "annotations": [{"id": 1, "image_id": 1, "category_id": None, "bbox": [0, 0, 1, 1]}], "categories": []},
    {"images": ["a.jpg"], "annotations": [], "categories": []},
    {"images": [], "annotations": [], "categories": [{"id": True, "name": "car"}]},
])
def test_read_coco_refuses_ids_that_cannot_be_looked_up(tmp_path, bad):
    f = tmp_path / "x.json"
    f.write_text(json.dumps(bad))
    with pytest.raises(LB.LabelError):
        LB.read_coco(f)


def tiny_table():
    rows = [("a1", "x/one.jpg", 640, 480, 1.5, 160, 0), ("b2", "y/two.jpg", 1280, 720, 1.0, 0, 0), ("c3", "x/dup.jpg", 100, 100, 7.2, 280, 0), ("d4", "y/dup.jpg", 100, 100, 7.2, 280, 0)]
    return pd.DataFrame(rows, columns=["image_id", "file", "w", "h", "scale", "pad_x", "pad_y"]).set_index("image_id")


def test_images_are_matched_by_our_id_then_path_then_unique_name():
    t = tiny_table()
    coco = {"images": [{"id": 1, "file_name": "z.jpg", "hardpick_id": "b2"}, {"id": 2, "file_name": "X\\one.jpg"}, {"id": 3, "file_name": "elsewhere/two.jpg"},
                       {"id": 4, "file_name": "dup.jpg"}, {"id": 5, "file_name": "nope.jpg"}]}
    m, un = LB.match_images(coco, t)
    assert m == {1: "b2", 2: "a1", 3: "b2"}  # id; path (case and separator insensitive); name (unique)
    assert un == ["dup.jpg", "nope.jpg"]  # a name shared by two pictures cannot be trusted


def test_boxes_are_converted_into_the_detector_frame_and_odd_ones_counted():
    t = tiny_table()
    coco = {"images": [{"id": 1, "file_name": "x/one.jpg"}], "categories": [{"id": 1, "name": "person"}, {"id": 2, "name": "dog"}],
            "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 20, 100, 50]},
                            {"id": 2, "image_id": 1, "category_id": 1, "bbox": [600, 400, 100, 100]},  # leaves the 640x480 picture
                            {"id": 3, "image_id": 1, "category_id": 1, "bbox": [0, 0, 5, 5], "iscrowd": 1},
                            {"id": 4, "image_id": 1, "category_id": 2, "bbox": [1, 1, 5, 5]}]}
    m, _ = LB.match_images(coco, t)
    df, st = LB.boxes_from_coco(coco, m, t, strict=False)
    assert len(df) == 2 and st["crowd"] == 1 and st["unknown_class"] == 1 and st["clipped"] == 1
    r = df.iloc[0]  # scale 1.5, pad (160, 0)
    assert (r.x1, r.y1, r.x2, r.y2) == (175.0, 30.0, 325.0, 105.0) and r.label == 0
    r = df.iloc[1]  # cut at the picture's edge (640, 480) before it is moved into the frame
    assert (r.x1, r.y1, r.x2, r.y2) == (1060.0, 600.0, 1120.0, 720.0)
    with pytest.raises(LB.LabelError, match="Unknown categories: dog"):
        LB.boxes_from_coco(coco, m, t, strict=True)


def test_strict_mode_rejects_empty_boxes_and_dangling_annotations():
    t = tiny_table()
    base = {"images": [{"id": 1, "file_name": "x/one.jpg"}], "categories": [{"id": 1, "name": "car"}]}
    with pytest.raises(LB.LabelError, match="empty or outside"):
        LB.boxes_from_coco({**base, "annotations": [{"id": 9, "image_id": 1, "category_id": 1, "bbox": [900, 900, 10, 10]}]}, {1: "a1"}, t, strict=True)
    with pytest.raises(LB.LabelError, match="not in the file's image list"):
        LB.boxes_from_coco({**base, "annotations": [{"id": 9, "image_id": 77, "category_id": 1, "bbox": [1, 1, 10, 10]}]}, {1: "a1"}, t, strict=True)
    with pytest.raises(LB.LabelError, match="valid bbox"):
        LB.boxes_from_coco({**base, "annotations": [{"id": 9, "image_id": 1, "category_id": 1, "bbox": [1, 1, "x", 10]}]}, {1: "a1"}, t, strict=True)


def test_the_selection_scripts_never_open_ground_truth_or_labels():
    for name in ("predict.py", "score.py", "score_images.py", "score_objects.py", "embed.py", "select.py", "committee.py"):
        src = (REPO / "src" / "hardsel" / "tasks" / name).read_text(encoding="utf-8")
        assert not re.search(r"""["'/\\]gt["'/\\.]|gt\.parquet|labels\.parquet|["']labels["']""", src), name


# ------------------------------------------------------------------------------------------------ layer 2: through the API
@needs_ml
def test_package_for_labelers_holds_the_list_and_its_control(client, tmp_path, fake_predict, fake_embed):
    pid, ws = labelled_ready(client, tmp_path)
    lst = "obj-cmt_14"
    a, c = (ws / "selections" / f"{lst}.txt").read_text().split(), (ws / "selections" / "rnd-s0_14.txt").read_text().split()
    union = list(dict.fromkeys(a + c))
    gone = a[0]
    assert client.post(f"/api/review/{gone}/toggle").json()["is_removed"]
    want = [i for i in union if i != gone] if gone not in c else union
    txt = client.get(f"/api/export/{lst}.txt").text.split()
    assert sorted(txt) == sorted(i for i in union if i != gone)
    csv = pd.read_csv(__import__("io").StringIO(client.get(f"/api/export/{lst}.csv").text))
    assert len(csv) == len(txt) and set(csv.columns) == {"image_id", "file", "path", "width", "height", "lists"}
    assert set(csv.lists) <= {lst, "rnd-s0_14", f"{lst}+rnd-s0_14"}
    j = client.get(f"/api/export/{lst}.json").json()
    assert len(j["images"]) == len(txt) and j["annotations"] == [] and [c["name"] for c in j["categories"]] == LB.CLASSES
    assert all(im["hardpick_id"] in set(txt) for im in j["images"])
    pf = client.get(f"/api/export/{lst}.json?prefill=1&agree=1").json()
    assert len(pf["annotations"]) > 0 and all(a["attributes"]["prefilled_by_committee"] for a in pf["annotations"])
    sizes = {im["id"]: (im["width"], im["height"]) for im in pf["images"]}
    for a in pf["annotations"]:
        x, y, w, h = a["bbox"]
        assert x >= 0 and y >= 0 and x + w <= sizes[a["image_id"]][0] + 0.2 and y + h <= sizes[a["image_id"]][1] + 0.2 and w >= 1 and h >= 1
    assert client.get(f"/api/export/{lst}.xml").status_code == 404
    assert want  # the exported set is the list plus its control minus what the reviewer removed


@needs_ml
def test_simulated_labeler_writes_labels_and_ground_truth(client, tmp_path, fake_predict, fake_embed):
    pid, ws = labelled_ready(client, tmp_path)
    gt = coco_gt(ws, tmp_path / "gt.json")
    r, s = run_labels(client, pid, {"source": "simulate", "path": str(gt), "list": "obj-cmt_14"})
    lab = pd.read_parquet(ws / "labels" / "labels.parquet")
    sel = set((ws / "selections" / "obj-cmt_14.txt").read_text().split())
    ctl = set((ws / "selections" / "rnd-s0_14.txt").read_text().split())
    assert set(lab.image_id) <= sel | ctl and set(lab[lab["list"] == "obj-cmt_14"].image_id) <= sel
    assert lab[["x1", "x2"]].to_numpy().min() >= 0 and lab[["x1", "x2"]].to_numpy().max() <= 1280
    assert lab[["y1", "y2"]].to_numpy().min() >= 0 and lab[["y1", "y2"]].to_numpy().max() <= 720
    assert set(lab.label) <= {0, 2}  # person -> pedestrian, car -> car; "dog" is not one of our classes, crowd boxes are dropped
    idx = json.loads((ws / "labels" / "index.json").read_text())
    assert idx["mode"] == "simulate" and idx["lists"]["obj-cmt_14"]["images"] == len(sel) and idx["boxes"] == len(lab.drop_duplicates(["image_id", "x1", "y1", "x2", "y2"]))
    gtp = pd.read_parquet(ws / "gt" / "gt.parquet")  # the ground truth also covers the validation and test pictures, for later
    t = table_of(ws)
    assert set(t.loc[gtp.image_id].split) >= {"T"}
    assert s["state"] == "done"
    page = client.get("/api/labeling").json()
    assert page["labels"]["boxes"] == idx["boxes"] and page["gt"] and page["control"] == "rnd-s0_14"
    assert {r_["list"] for r_ in page["rows"]} >= {"obj-cmt_14", "rnd-s0_14"} and not any(r_["list"].startswith("rnd-s1") for r_ in page["rows"])


@needs_ml
def test_labelers_file_round_trip_and_the_ways_it_can_be_wrong(client, tmp_path, fake_predict, fake_embed):
    pid, ws = labelled_ready(client, tmp_path)
    pack = client.get("/api/export/obj-cmt_14.json?prefill=1&agree=1").json()
    good = tmp_path / "good.json"
    good.write_text(json.dumps(pack))  # the labelers accepted every pre-filled box
    r, s = run_labels(client, pid, {"source": "import", "path": str(good), "list": "obj-cmt_14"})
    idx = json.loads((ws / "labels" / "index.json").read_text())
    assert idx["mode"] == "import" and idx["boxes"] == len(pack["annotations"])
    # an image missing from the file
    short = dict(pack, images=pack["images"][:-3])
    short["annotations"] = [a for a in pack["annotations"] if a["image_id"] in {i["id"] for i in short["images"]}]
    f = tmp_path / "short.json"
    f.write_text(json.dumps(short))
    r, s = run_labels(client, pid, {"source": "import", "path": str(f), "list": "obj-cmt_14"}, want="failed")
    assert "not in the file" in s["job"]["error"] and "3 of the" in s["job"]["error"]
    assert json.loads((ws / "labels" / "index.json").read_text())["mode"] == "import"  # the earlier good import is untouched
    # a category we do not know
    bad = json.loads(json.dumps(pack))
    bad["categories"].append({"id": 99, "name": "kangaroo"})
    bad["annotations"].append({"id": 9999, "image_id": bad["images"][0]["id"], "category_id": 99, "bbox": [1, 1, 20, 20]})
    f2 = tmp_path / "bad.json"
    f2.write_text(json.dumps(bad))
    r, s = run_labels(client, pid, {"source": "import", "path": str(f2), "list": "obj-cmt_14"}, want="failed")
    assert "kangaroo" in s["job"]["error"] and "Use these names" in s["job"]["error"]
    # no boxes at all
    empty = dict(pack, annotations=[])
    f3 = tmp_path / "empty.json"
    f3.write_text(json.dumps(empty))
    r, s = run_labels(client, pid, {"source": "import", "path": str(f3), "list": "obj-cmt_14"}, want="failed")
    assert "no boxes" in s["job"]["error"]


@needs_ml
def test_the_stage_refuses_bad_requests_before_starting(client, tmp_path, fake_predict, fake_embed):
    pid, ws = labelled_ready(client, tmp_path)
    f = tmp_path / "f.json"
    f.write_text("{}")
    for params, word in (({}, "simulate"), ({"source": "simulate", "path": str(tmp_path / "none.json"), "list": "obj-cmt_14"}, "not found"),
                         ({"source": "simulate", "path": str(f), "list": "nope_14"}, "locked lists")):
        r, _ = run_labels(client, pid, params)
        assert r.status_code == 409 and word in r.json()["detail"][0], params
    assert states(client, pid)["labels"]["state"] == "ready"
    # a list with a trained model is never labeled again (its model was trained on those labels): nothing new to do
    for arm in ("obj-cmt_14", "rnd-s0_14"):
        (ws / "models" / arm).mkdir(parents=True)
    r, _ = run_labels(client, pid, {"source": "simulate", "path": str(f), "list": "obj-cmt_14"})
    assert r.status_code == 409 and "already has a trained model" in r.json()["detail"][0]


@needs_ml
def test_upload_keeps_the_file_in_the_project_and_checks_it(client, tmp_path, fake_predict, fake_embed):
    pid, ws = labelled_ready(client, tmp_path)
    pack = client.get("/api/export/obj-cmt_14.json?prefill=1&agree=1").json()
    r = client.post(f"/api/projects/{pid}/labels/upload?name=../../evil name.json", content=json.dumps(pack))
    assert r.status_code == 200, r.text
    d = r.json()
    path = Path(d["path"])
    assert path.parent == ws / "labels" / "incoming" and path.name.endswith("evil_name.json") and d["images"] == len(pack["images"])
    assert client.post(f"/api/projects/{pid}/labels/upload", content=b"not json").status_code == 422
    assert client.post(f"/api/projects/{pid}/labels/upload", content=b"").status_code == 400
    assert client.post("/api/projects/nope/labels/upload", content=b"{}").status_code == 404
    r, s = run_labels(client, pid, {"source": "import", "path": d["path"], "list": "obj-cmt_14"})
    assert s["state"] == "done"


@needs_ml
def test_lists_cannot_be_reselected_once_labels_exist(client, tmp_path, fake_predict, fake_embed):
    pid, ws = labelled_ready(client, tmp_path)
    gt = coco_gt(ws, tmp_path / "gt.json")
    run_labels(client, pid, {"source": "simulate", "path": str(gt), "list": "cmt-div_14"})
    r = select(client, pid, 14)
    assert r.status_code == 409 and "locked" in r.json()["detail"][0]
    sel = states(client, pid)["select"]
    assert sel["can_run"] is False and "locked" in sel["why"]


@needs_ml
def test_an_uploaded_file_alone_does_not_lock_the_lists(client, tmp_path, fake_predict, fake_embed):
    pid, ws = labelled_ready(client, tmp_path)
    gt = coco_gt(ws, tmp_path / "gt.json")
    assert client.post(f"/api/projects/{pid}/labels/upload?name=gt.json", content=gt.read_bytes()).status_code == 200
    assert states(client, pid)["select"]["can_run"] is True


@needs_ml
def test_labels_become_stale_when_the_lists_change(client, tmp_path, fake_predict, fake_embed):
    pid, ws = labelled_ready(client, tmp_path)
    gt = coco_gt(ws, tmp_path / "gt.json")
    run_labels(client, pid, {"source": "simulate", "path": str(gt), "list": "obj-cmt_14"})
    assert states(client, pid)["labels"]["state"] == "done"
    (ws / "selections" / "manifest.json").write_bytes((ws / "selections" / "manifest.json").read_bytes() + b" ")
    assert states(client, pid)["labels"]["state"] == "stale"


@needs_ml
def test_selection_page_says_whether_the_list_size_can_still_change(client, tmp_path, fake_predict, fake_embed):
    """One list size at a time: the page shows it as a fact, with the allowed range while it can change and the reason once it cannot."""
    pid, ws = labelled_ready(client, tmp_path)
    d = client.get("/api/methods?budget=14").json()
    assert d["budgets"] == [14] and d["change"]["can"] is True and d["change"]["min"] == 5 and d["change"]["max"] >= 14
    gt = coco_gt(ws, tmp_path / "gt.json")
    run_labels(client, pid, {"source": "simulate", "path": str(gt), "list": "obj-cmt_14"})
    d = client.get("/api/methods?budget=14").json()
    assert d["change"]["can"] is False and "locked" in d["change"]["why"]


def test_a_random_list_cannot_be_the_chosen_list(tmp_path):
    import pipeline as PL
    ws = tmp_path / "ws"
    (ws / "selections").mkdir(parents=True)
    (ws / "selections" / "manifest.json").write_text(json.dumps({"lists": {"rnd-s0_8": {}, "rnd-s1_8": {}, "cmt_8": {}}}))
    f = tmp_path / "l.json"
    f.write_text("{}")
    for name in ("rnd-s0_8", "rnd-s1_8"):
        with pytest.raises(PL.Refused, match="control"):
            PL._labels_params({}, ws, {"source": "simulate", "path": str(f), "list": name})
    assert PL._labels_params({}, ws, {"source": "simulate", "path": str(f), "list": "cmt_8"})["list"] == "cmt_8"
