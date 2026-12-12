"""The local server answers only HardPick's own pages: other hosts (DNS rebinding) and other websites (cross-site requests) are refused."""
from fastapi.testclient import TestClient

import app as A

C = TestClient(A.app)


def test_local_host_names_are_served_and_others_are_refused():
    for h in ("127.0.0.1:8000", "localhost:8000", "[::1]:8000", "testserver"):
        assert C.get("/api/projects", headers={"host": h}).status_code == 200, h
    for h in ("evil.example", "evil.example:8000", "127.0.0.1.evil.example", "localhost.evil.example:8000"):
        r = C.get("/api/projects", headers={"host": h})
        assert r.status_code == 403 and "this computer" in r.json()["detail"], h


def test_changes_from_another_website_are_refused():
    body = {"name": "x"}
    for o in ("https://evil.example", "http://127.0.0.1.evil.example:8000", "null"):
        r = C.post("/api/projects/check-name", json=body, headers={"origin": o})
        assert r.status_code == 403 and "another website" in r.json()["detail"], o
    r = C.post("/api/projects/check-name", json=body, headers={"sec-fetch-site": "cross-site"})
    assert r.status_code == 403
    # the app's own page, a same-site tool, or a client that sends no Origin (curl, the CLI) may
    for h in ({"origin": "http://127.0.0.1:8000"}, {"origin": "http://localhost:5173"}, {"sec-fetch-site": "same-origin"}, {}):
        assert C.post("/api/projects/check-name", json=body, headers=h).status_code == 200, h


def test_reading_is_not_blocked_by_origin_but_still_needs_a_local_host():
    assert C.get("/api/projects", headers={"origin": "https://evil.example"}).status_code == 200  # the browser keeps the answer from that site (no CORS)
    assert C.get("/api/projects", headers={"origin": "https://evil.example", "host": "evil.example"}).status_code == 403
