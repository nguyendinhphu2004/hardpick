"""Record the JSON of the read-only API for the BDD demo project and the mock project.

Used as a regression guard while the backend is refactored (docs/WEBAPP_PLAN.md, M0):
    .venvs/webapp/Scripts/python.exe webapp/tests/snapshot_api.py <out.json>
The same call before and after a change must give identical output (images are compared by SHA-256 of the bytes).
"""
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("HARDPICK_WORKSPACES", tempfile.mkdtemp())  # never touch the real registry
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from fastapi.testclient import TestClient  # noqa: E402

import app as A  # noqa: E402

GET = [
    "/api/projects", "/api/project", "/api/pool?filter=all", "/api/pool?filter=night", "/api/pool?filter=dup",
    "/api/committee", "/api/methods?budget=2500", "/api/methods?budget=10000", "/api/concepts?cls=bicycle", "/api/concepts?cls=car",
    "/api/review?list=obj-cmt_10000&filter=all&page=1", "/api/review?list=obj-cmt_10000&filter=all&page=2",
    "/api/review?list=rnd-s0_10000&filter=all&page=1", "/api/review?list=cmt-div_5000&filter=all&page=1",
    "/api/labeling", "/api/evaluate?method=obj-cmt", "/api/evaluate?method=cmt-div", "/api/evaluate?method=rnd",
    "/api/evaluate?method=div-cmt-s", "/api/findings",
    "/api/export/obj-cmt_10000.csv", "/api/export/cmt-div_2500.csv",
]
POST = [("/api/selection/forecast", {"method": "cmt-div", "budget": 10000, "price": 0.05}),
        ("/api/selection/forecast", {"method": "obj-cmt", "budget": 10000, "price": 0})]


def rec(r):
    ct = r.headers.get("content-type", "")
    if ct.startswith("application/json"):
        return {"status": r.status_code, "json": r.json()}
    return {"status": r.status_code, "type": ct, "sha256": hashlib.sha256(r.content).hexdigest()}


def main(out: str) -> None:
    c = TestClient(A.app)
    res = {}
    for pid in ("bdd", "urban"):
        assert c.post(f"/api/projects/{pid}/open").status_code == 200
        for u in GET:
            res[f"{pid} GET {u}"] = rec(c.get(u))
        for u, b in POST:
            res[f"{pid} POST {u} {json.dumps(b, sort_keys=True)}"] = rec(c.post(u, json=b))
        if pid == "bdd":  # first review image: picture, thumbnail and crop
            first = c.get("/api/review?list=obj-cmt_10000&filter=all&page=1").json()["images"][0]["id"]
            res[f"{pid} GET image"] = rec(c.get(f"/api/image/{first}?w=480"))
            res[f"{pid} GET image big"] = rec(c.get(f"/api/image/{first}?w=1280"))
            res[f"{pid} GET crop"] = rec(c.get(f"/api/crop/{first}?x1=100&y1=100&x2=300&y2=300&size=160"))
    c.post("/api/projects/bdd/open")
    Path(out).write_text(json.dumps(res, sort_keys=True, indent=1), encoding="utf-8")
    bad = [k for k, v in res.items() if v["status"] >= 400]
    print(f"{len(res)} responses, {len(bad)} with status >= 400", *bad[:10], sep="\n  ")


if __name__ == "__main__":
    main(sys.argv[1])
