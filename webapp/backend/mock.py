"""Simulated project ("Urban dashcam (mock)"): mock_data.py reshaped to the same JSON the real endpoints return,
so the same pages render both projects. Nothing here reads the experiment outputs. Every response carries mock=True."""
import mock_data as M

MOCK_ID = "urban"
TONE = {"New": "orange", "Best validated": "green", "Validated": "blue", "Baseline": "gray"}


def _methods(budget):
    out = []
    for m in M.METHODS:
        boxes = round(m["gt"] * budget)
        out.append({"id": m["id"], "name": m["name"], "badge": m["badge"], "tone": TONE.get(m["badge"], "gray"), "desc": m["desc"], "params": m["params"],
                    "list": f"mock-{m['id']}_{budget}", "budget": budget, "gt": m["gt"], "night": m["night"], "boxes": boxes, "rare": m["rare"],
                    "map": m["map"], "seeds": 1, "ap50": round(m["map"] * 1.82, 1) if m["map"] else None, "sha": "0" * 12})
    return out


def project():
    p = M.PROJECT
    rows = [m for m in _methods(10000) if m["map"]]
    rnd = next(m for m in rows if m["id"] == "rnd")
    exps = [{"id": m["id"], "name": m["name"], "images": 10000, "boxes": m["boxes"], "map": m["map"], "seeds": 1, "night": m["night"],
             "delta": round(m["map"] - rnd["map"], 2), "badge": m["badge"]} for m in sorted(rows, key=lambda m: -m["map"])]
    n = sum(1 for _ in M.EVAL["models"])
    return {"mock": True, "project": {"pool_total": p["pool_total"], "available": p["available"], "test_set": p["test_set"], "val_set": 0, "models": n,
                                       "gpu_hours": p["gpu_hours_used"], "lists": len(M.ROUNDS), "best": p["best_model"]},
            "steps": M.STEPS, "experiments": exps, "alerts": M.ALERTS,
            "hist": {"hist": M.DIFFICULTY_HIST, "max": 1.0, "cut_bin": 13, "cut": 0.65}}


def pool(filter_):
    d = M.pool_images(filter_)
    imgs = [{"id": m["id"], "status": "sel" if m["status"] == "lab" else ("dup" if m["status"] == "dup" else "free"), "night": m["night"], "rain": m["rain"],
             "tod": "night" if m["night"] else "daytime", "weather": "rainy" if m["rain"] else "clear"} for m in d["images"]]
    return {"mock": True, "total": d["total"], "images": imgs,
            "summary": {"pool": 70_000, "val": 0, "test": 2_000, "excluded": 3_412, "dup_groups": 520, "night_pct": 40.7, "rain_pct": 15.0, "gt": 18.2}}


def committee():
    return {"mock": True, "models": [{"id": m["id"], "name": m["name"], "kind": m["kind"], "time": m["time"], "boxes": m["boxes"], "enabled": True} for m in M.MODELS],
            "class_map": [{"ours": c["ours"], "coco": c["coco"], "ok": c["ok"], "note": None} for c in M.CLASS_MAP],
            "hist": {"hist": M.DIFFICULTY_HIST, "max": 1.0, "cut_bin": 13, "cut": 0.65},
            "params": {"iou": 0.55, "topk": 5, "pmax": 0.5, "floor": 0.05, "pool": 70_000}}


def methods(budget):
    return {"mock": True, "methods": _methods(budget), "budgets": [2500, 5000, 10000], "rare_names": M.RARE_NAMES, "budget_curve": M.BUDGET_CURVE,
            "pool": {"available": 55_500, "gt": 18.2, "night": 40.7}}


def forecast(method, budget, price):
    m = next((x for x in _methods(budget) if x["id"] == method), None)
    if m is None:
        return {"available": False}
    return {"mock": True, "available": True, "boxes": m["boxes"], "gt": m["gt"], "night": m["night"], "list": m["list"], "sha": m["sha"], "map": m["map"], "seeds": 1,
            "cost": m["boxes"] * price if price > 0 else None, "rare": [{"name": n, "ratio": r} for n, r in zip(M.RARE_NAMES, m["rare"])]}


def concepts(cls):
    c = M.concepts(cls)
    k = c["class"]
    hard = [{"image_id": f"mock-{k['id']}-{i}", "x1": 0, "y1": 0, "x2": cr["w"], "y2": cr["h"], "u": round(0.98 - i * 0.04, 2), "n_present": 2 + i % 2, "night": cr["night"]}
            for i, cr in enumerate(c["concepts"][0]["crops"] + c["concepts"][1]["crops"][:4])]
    classes = [{"id": x["id"], "k": i, "name": x["name"], "n": x["n"], "objects": 0} for i, x in enumerate(M.CONCEPT_CLASSES)]
    cur = next(x for x in classes if x["id"] == k["id"])
    cur["objects"] = sum(x["objects"] for x in c["concepts"])
    return {"mock": True, "classes": classes, "class": cur, "total": 490, "cover": 460, "h_min": 3, "hardest": hard,
            "u_hist": [3, 8, 14, 22, 30, 36, 40, 38, 33, 27, 21, 16, 12, 9, 6, 4, 3, 2, 1, 1], "u_mean": 0.31, "seen_by_all": 60.0, "seen_by_one": 12.0}


def review(removed, filter_, page, size):
    imgs = [dict(m, removed=m["id"] in removed) for m in M.REVIEW_IMAGES]
    keep = {"night": lambda m: m["night"], "day": lambda m: not m["night"], "rare": lambda m: m["rare"], "out": lambda m: m["removed"]}.get(filter_)
    sub = [m for m in imgs if keep(m)] if keep else imgs
    pages = max(1, -(-len(sub) // size))
    page = min(max(page, 1), pages)
    chunk = sub[(page - 1) * size: page * size]
    return {"mock": True, "images": chunk, "list": "mock-obj_10000", "name": "Object-concept coverage", "removed": sum(1 for m in imgs if m["removed"]), "total": 10_000,
            "matching": len(sub), "page": page, "pages": pages, "class_boxes": M.CLASS_BOXES, "sha": "0" * 12, "coverage": None, "lists": ["mock-obj_10000"]}


def labeling():
    rows = [{"list": f"mock-{m['id']}_10000", "name": m["name"], "images": 10000, "boxes": round(m["gt"] * 10000), "sha": "0" * 64, "agreed_pct": 55.0} for m in M.METHODS]
    return {"mock": True, "rows": rows}


def evaluate(method):
    rows = [m for m in _methods(10000) if m["map"]]
    rnd = next(m for m in rows if m["id"] == "rnd")
    for m in rows:
        m["delta"] = None if m["id"] == "rnd" else round(m["map"] - rnd["map"], 2)
        m["ci"] = None
        m["exploratory"] = False
    sel = next((m for m in rows if m["id"] == method and m["id"] != "rnd"), rows[0])
    ev = M.EVAL
    return {"mock": True, "methods": rows, "selected": sel["id"], "slices": [list(s) for s in ev["slices"]], "classes": [list(c) for c in ev["classes"]],
            "curve": M.BUDGET_CURVE, "night_below": [], "n_rnd_seeds": 3, "runs": []}
