"""Labels of a folder project: the package sent to labelers, the labels that come back, and a simulated labeler (docs/WEBAPP_PLAN.md D6).

Nothing here reads a label before a list is locked, and selection never reaches this module: the only place a ground-truth file is
read is `main()` (the "labels" stage), which writes the ground truth to gt/ and the labels of the chosen lists to labels/.

Layout written by the stage
    gt/gt.parquet          ground truth of every matched image (simulate mode and test-set mode); read by training and evaluation only
    labels/labels.parquet  image_id, label, x1, y1, x2, y2 (1280x720 frame, the frame the detectors work in), list
    labels/index.json      what was imported: source, lists, per-list counts, problems found, SHA-256 of the source file

Run as a script (the stage does this):  python labels.py --workspace W --mode simulate|import|testset --path FILE --lists a,b
Progress lines: `@@progress done total message`; on a problem with the data: `error: ...` and exit code 2.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from hardsel import protocol as HP  # noqa: E402

CLASSES = ["pedestrian", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle", "traffic light", "traffic sign"]
SYNONYMS = {"person": "pedestrian", "people": "pedestrian", "pedestrians": "pedestrian", "motorbike": "motorcycle", "bike": "bicycle",
            "traffic_light": "traffic light", "trafficlight": "traffic light", "stop sign": "traffic sign", "stop_sign": "traffic sign",
            "traffic_sign": "traffic sign", "trafficsign": "traffic sign"}
MAX_EXAMPLES = 5
CONTROL = "rnd-s0"  # the random list of the same size that every comparison needs labelled too


class LabelError(Exception):
    """The label file cannot be used. The message says what to fix, in words a person doing the labelling can act on."""


def class_of(name: str) -> int | None:
    n = str(name).strip().lower()
    n = SYNONYMS.get(n, n)
    return CLASSES.index(n) if n in CLASSES else None


# ---------------------------------------------------------------------------------------------- reading
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_coco(path: Path) -> dict:
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError) as e:
        raise LabelError(f"Cannot read the file: {e}")
    except ValueError as e:
        raise LabelError(f"The file is not valid JSON: {e}")
    if not isinstance(d, dict) or not all(isinstance(d.get(k), list) for k in ("images", "annotations", "categories")):
        raise LabelError('Not a COCO file: it needs the lists "images", "annotations" and "categories".')
    key = (int, str)  # ids are looked up in tables: a list or an object there is a broken file, not a crash
    for k, fields in (("images", ("id",)), ("annotations", ("image_id", "category_id")), ("categories", ("id",))):
        for x in d[k]:
            if not isinstance(x, dict) or any(isinstance(x.get(f), bool) or not isinstance(x.get(f), key) for f in fields):
                raise LabelError(f"An entry of \"{k}\" has no usable {' / '.join(fields)} (a number or a text is needed): {str(x)[:80]}")
    for x in d["images"]:
        if "hardpick_id" in x and not isinstance(x["hardpick_id"], str):
            raise LabelError(f"An image has a hardpick_id that is not a text: {str(x)[:80]}")
    return d


def match_images(coco: dict, table: pd.DataFrame) -> tuple[dict, list]:
    """COCO image id -> project image id. Order of trust: our own `hardpick_id`, the relative file name, a file name that is unique."""
    by_file = {str(f).replace("\\", "/").lower(): i for i, f in zip(table.index, table["file"])}
    base: dict[str, list] = {}
    for i, f in zip(table.index, table["file"]):
        base.setdefault(Path(str(f)).name.lower(), []).append(i)
    out, unmatched = {}, []
    for im in coco["images"]:
        cid = im.get("id")
        hid = im.get("hardpick_id")
        name = str(im.get("file_name", "")).replace("\\", "/").lower()
        if hid in table.index:
            out[cid] = hid
        elif name in by_file:
            out[cid] = by_file[name]
        elif len(base.get(Path(name).name, [])) == 1:
            out[cid] = base[Path(name).name][0]
        else:
            unmatched.append(im.get("file_name") or im.get("hardpick_id") or cid)
    return out, unmatched


def boxes_from_coco(coco: dict, mapping: dict, table: pd.DataFrame, strict: bool) -> tuple[pd.DataFrame, dict]:
    """Boxes of the matched images, as the 1280x720 frame the detectors use. `strict` (labelers' file): an unknown category or a
    broken box is an error. Not strict (a ground-truth file with its own classes, such as COCO's 80): they are skipped and counted."""
    cats = {c.get("id"): c.get("name") for c in coco["categories"]}
    cls_of = {cid: class_of(n) for cid, n in cats.items()}
    unknown = sorted({str(n) for cid, n in cats.items() if cls_of[cid] is None})
    used_unknown = set()
    stats = {"crowd": 0, "clipped": 0, "unknown_class": 0, "degenerate": 0, "ignored_images": 0}
    known_ids = {im.get("id") for im in coco["images"]}
    rows = []
    for a in coco["annotations"]:
        iid = mapping.get(a.get("image_id"))
        if iid is None:
            if a.get("image_id") not in known_ids:
                raise LabelError(f"An annotation refers to image id {a.get('image_id')!r}, which is not in the file's image list.")
            stats["ignored_images"] += 1
            continue
        if a.get("iscrowd"):
            stats["crowd"] += 1
            continue
        k = cls_of.get(a.get("category_id"), None)
        if k is None:
            if strict:
                used_unknown.add(str(cats.get(a.get("category_id"), a.get("category_id"))))
            stats["unknown_class"] += 1
            continue
        b = a.get("bbox")
        if not (isinstance(b, (list, tuple)) and len(b) == 4 and all(isinstance(v, (int, float)) and np.isfinite(v) for v in b)):
            raise LabelError(f"Annotation {a.get('id')} has no valid bbox [x, y, width, height].")
        r = table.loc[iid]
        x1, y1, x2, y2 = b[0], b[1], b[0] + b[2], b[1] + b[3]
        cx1, cy1, cx2, cy2 = max(0.0, x1), max(0.0, y1), min(float(r["w"]), x2), min(float(r["h"]), y2)
        if (cx1, cy1, cx2, cy2) != (x1, y1, x2, y2):
            stats["clipped"] += 1
        if cx2 - cx1 < 1 or cy2 - cy1 < 1:
            if strict:
                raise LabelError(f"Annotation {a.get('id')} on {r['file']} is empty or outside the picture ({r['w']}x{r['h']}).")
            stats["degenerate"] += 1
            continue
        s, px, py = float(r["scale"]), float(r["pad_x"]), float(r["pad_y"])
        rows.append((iid, k, cx1 * s + px, cy1 * s + py, cx2 * s + px, cy2 * s + py))
    if strict and used_unknown:
        raise LabelError("Unknown categories: " + ", ".join(sorted(used_unknown)) + ". Use these names: " + ", ".join(CLASSES) + ".")
    df = pd.DataFrame(rows, columns=["image_id", "label", "x1", "y1", "x2", "y2"])
    df["label"] = df["label"].astype("int8")
    for c in ("x1", "y1", "x2", "y2"):
        df[c] = df[c].astype("float32")
    stats["unknown_categories"] = unknown
    return df, stats


# ---------------------------------------------------------------------------------------------- the package for labelers
def control_list(name: str) -> str:
    return f"{CONTROL}_{name.rsplit('_', 1)[1]}"


def package_ids(ws: Path, list_name: str, removed: set) -> dict[str, list[str]]:
    """Image ids to label: the chosen list and the random control of the same size (ids in both appear once, in both groups)."""
    out = {}
    for nm in dict.fromkeys([list_name, control_list(list_name)]):
        f = ws / "selections" / f"{nm}.txt"
        if not f.exists():
            raise LabelError(f"The list {nm} does not exist.")
        out[nm] = [i for i in f.read_text(encoding="utf-8").split() if i not in removed]
    return out


def build_package(ws: Path, list_name: str, removed: set, prefill: pd.DataFrame | None = None, table: pd.DataFrame | None = None) -> dict:
    """COCO JSON for the labelers: the images, our id in `hardpick_id`, the 10 classes, and (optional) committee boxes to correct."""
    table = table if table is not None else pd.read_parquet(ws / "images.parquet").set_index("image_id")
    groups = package_ids(ws, list_name, removed)
    order = list(dict.fromkeys(i for g in groups.values() for i in g))
    n = {i: k + 1 for k, i in enumerate(order)}
    member = {i: [g for g, ids in groups.items() if i in ids] for i in order}
    images = [{"id": n[i], "file_name": table.at[i, "file"], "width": int(table.at[i, "w"]), "height": int(table.at[i, "h"]),
               "hardpick_id": i, "lists": member[i]} for i in order]
    anns = []
    if prefill is not None and len(prefill):
        pf = prefill[prefill["image_id"].isin(n)]
        for j, r in enumerate(pf.itertuples(), 1):
            t = table.loc[r.image_id]
            s, px, py = float(t["scale"]), float(t["pad_x"]), float(t["pad_y"])
            x1, y1, x2, y2 = (r.x1 - px) / s, (r.y1 - py) / s, (r.x2 - px) / s, (r.y2 - py) / s
            x1, y1, x2, y2 = max(0.0, x1), max(0.0, y1), min(float(t["w"]), x2), min(float(t["h"]), y2)
            if x2 - x1 < 1 or y2 - y1 < 1:
                continue
            anns.append({"id": j, "image_id": n[r.image_id], "category_id": int(r.label), "bbox": [round(x1, 1), round(y1, 1), round(x2 - x1, 1), round(y2 - y1, 1)],
                         "area": round((x2 - x1) * (y2 - y1), 1), "iscrowd": 0, "attributes": {"prefilled_by_committee": True}})
    return {"info": {"description": f"HardPick labeling package for {list_name} plus its random control {control_list(list_name)}",
                     "lists": {k: len(v) for k, v in groups.items()}},
            "images": images, "annotations": anns, "categories": [{"id": k, "name": c} for k, c in enumerate(CLASSES)]}


def test_package_ids(ws: Path) -> list[str]:
    """The validation and test images: they need labels so models can be checked and compared (the labelers never see which is which)."""
    ids = []
    for s in ("V", "T"):
        ids += (ws / "splits" / f"{s}.txt").read_text(encoding="utf-8").split()
    return ids


def build_test_package(ws: Path, table: pd.DataFrame | None = None) -> dict:
    table = table if table is not None else pd.read_parquet(ws / "images.parquet").set_index("image_id")
    order = test_package_ids(ws)
    images = [{"id": k + 1, "file_name": table.at[i, "file"], "width": int(table.at[i, "w"]), "height": int(table.at[i, "h"]), "hardpick_id": i}
              for k, i in enumerate(order)]
    return {"info": {"description": "HardPick validation and test images to label (kept apart from the training images)"},
            "images": images, "annotations": [], "categories": [{"id": k, "name": c} for k, c in enumerate(CLASSES)]}


# ---------------------------------------------------------------------------------------------- the stage
def _progress(done: int, total: int, msg: str) -> None:
    HP.progress(done, total, f"{msg}")


def _atomic_parquet(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def import_labels(ws: Path, mode: str, path: Path, lists: list[str]) -> dict:
    table = pd.read_parquet(ws / "images.parquet").set_index("image_id")
    want: dict[str, list[str]] = {nm: (ws / "selections" / f"{nm}.txt").read_text(encoding="utf-8").split() for nm in lists}
    for nm, ids in want.items():
        if not ids:
            raise LabelError(f"The list {nm} is empty.")
    union = list(dict.fromkeys(i for ids in want.values() for i in ids))
    _progress(0, 3, "reading the file")
    coco = read_coco(path)
    src_sha = sha256_file(path)
    mapping, unmatched = match_images(coco, table)
    _progress(1, 3, "checking the boxes")
    out = ws / "labels"
    out.mkdir(exist_ok=True)
    problems: dict = {}
    if mode == "import":
        missing = [i for i in union if i not in set(mapping.values())]
        if missing:
            ex = ", ".join(str(table.at[i, "file"]) for i in missing[:MAX_EXAMPLES])
            raise LabelError(f"{len(missing)} of the {len(union)} images to label are not in the file (for example {ex}). "
                             "Every image of the package must be in the file, with no boxes if it has no objects.")
        extra = len(set(mapping.values()) - set(union))
        if extra:
            problems["images_not_in_package"] = extra
        df, st = boxes_from_coco(coco, mapping, table, strict=True)
        df = df[df["image_id"].isin(set(union))]
        if not len(df):
            raise LabelError("The file has no boxes for these images. Check that the labelers' annotations were saved into it.")
        problems.update({k: v for k, v in st.items() if v and k != "unknown_categories"})
        gt_written = None
    else:  # simulate / testset: the file is a labelled COCO set that stands in for the labelers (or for the test set)
        gt_all, st = boxes_from_coco(coco, mapping, table, strict=False)
        have = set(mapping.values())
        if mode == "testset":
            need = test_package_ids(ws)
            absent = [i for i in need if i not in have]
            if absent:
                ex = ", ".join(str(table.at[i, "file"]) for i in absent[:MAX_EXAMPLES])
                raise LabelError(f"{len(absent)} of the {len(need)} validation and test images are not in the file (for example {ex}). "
                                 "Every one of them must be in the file, with no boxes if it has no objects.")
        if mode == "simulate":
            missing = [i for i in union if i not in have]
            if missing:
                ex = ", ".join(str(table.at[i, "file"]) for i in missing[:MAX_EXAMPLES])
                raise LabelError(f"The labelled file does not contain {len(missing)} of the {len(union)} images to label (for example {ex}).")
        (ws / "gt").mkdir(exist_ok=True)
        _atomic_parquet(gt_all, ws / "gt" / "gt.parquet")
        (ws / "gt" / "images.json").write_text(json.dumps(sorted(have)), encoding="utf-8")
        gt_written = {"images": len(have), "boxes": int(len(gt_all)), "not_matched_to_a_picture": len(unmatched),
                      "skipped": {k: v for k, v in st.items() if v and k != "unknown_categories"}}
        if mode == "testset":
            idx = {"mode": mode, "source": str(path), "source_sha256": src_sha, "gt": gt_written}
            (ws / "gt" / "index.json").write_text(json.dumps(idx, indent=1), encoding="utf-8")
            _progress(3, 3, "done")
            return idx
        df = gt_all[gt_all["image_id"].isin(set(union))]
        problems.update({k: v for k, v in st.items() if v and k != "unknown_categories"})
    _progress(2, 3, "writing labels")
    parts = []
    for nm, ids in want.items():
        sub = df[df["image_id"].isin(set(ids))].assign(list=nm)
        parts.append(sub)
    lab = pd.concat(parts, ignore_index=True)
    lab["list"] = lab["list"].astype("string")
    per_list = {nm: {"images": len(ids), "boxes": int((lab["list"] == nm).sum()),
                     "per_class": {CLASSES[k]: int(v) for k, v in lab[lab["list"] == nm]["label"].value_counts().sort_index().items()},
                     "without_boxes": int(len(ids) - lab[lab["list"] == nm]["image_id"].nunique())} for nm, ids in want.items()}
    _atomic_parquet(lab, out / "labels.parquet")
    idx = {"mode": mode, "source": str(path), "source_sha256": src_sha, "lists": per_list, "problems": problems, "images": len(union),
           "boxes": int(len(df)), "unmatched_files_in_source": len(unmatched), **({"gt": gt_written} if gt_written else {})}
    (out / "index.json").write_text(json.dumps(idx, indent=1), encoding="utf-8")
    _progress(3, 3, "done")
    return idx


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--mode", required=True, choices=["simulate", "import", "testset"])
    ap.add_argument("--path", required=True)
    ap.add_argument("--lists", default="")
    ap.add_argument("--job", default="")
    a = ap.parse_args(argv)
    ws = Path(a.workspace)
    try:
        lists = [x for x in a.lists.split(",") if x]
        if a.mode != "testset" and not lists:
            raise LabelError("No list was chosen.")
        idx = import_labels(ws, a.mode, Path(a.path), lists)
    except LabelError as e:
        HP.error("bad_input", f"{e}")
        return 2
    HP.metrics({k: idx[k] for k in ("mode", "images", "boxes") if k in idx})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
