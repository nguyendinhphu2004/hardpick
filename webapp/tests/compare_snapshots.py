"""Compare two API snapshots (webapp/tests/snapshot_api.py). Exit 1 on any difference not listed in EXPECTED.

    python webapp/tests/compare_snapshots.py before.json after.json
"""
import json
import sys

# Intended behaviour changes, each with the reason.
EXPECTED = {
    "urban GET /api/export/obj-cmt_10000.csv": "the simulated project used to export real BDD lists; it now answers 409 (no data)",
    "urban GET /api/export/cmt-div_2500.csv": "same",
    "bdd GET /api/methods?budget=10000": "the DIV-E note links the study report, which moved from docs/analysis to research/analysis",
}


# project kind (M0); views and hard_n on /api/committee (M3: a folder project has one view and its own hard-set size); project on /api/methods and /api/review (M4);
# hist/k on /api/committee and /api/project (how many images the "hardest" bar marks, so a folder project can say its own number)
ADDED_FIELDS = ("/kind", "/views", "/hard_n", "/project", "/hist/k")


def walk(path, u, v, out):
    if u is None and path.endswith(ADDED_FIELDS):  # fields added on purpose; every value that existed must still be equal
        return
    if isinstance(u, dict) and isinstance(v, dict):
        for k in sorted(set(u) | set(v)):
            walk(f"{path}/{k}", u.get(k), v.get(k), out)
    elif isinstance(u, list) and isinstance(v, list) and len(u) == len(v):
        for i, (a, b) in enumerate(zip(u, v)):
            walk(f"{path}[{i}]", a, b, out)
    elif u != v:
        out.append((path, u, v))


def main(a_file, b_file):
    a, b = (json.load(open(f, encoding="utf-8")) for f in (a_file, b_file))
    bad = 0
    for k in sorted(set(a) | set(b)):
        if a.get(k) == b.get(k):
            continue
        if k in EXPECTED:
            print(f"expected  {k}: {EXPECTED[k]}")
            continue
        x, y = a.get(k), b.get(k)
        out = []
        if x and y and "json" in x and "json" in y:
            walk("", x["json"], y["json"], out)
            if not out and x["status"] == y["status"]:
                continue  # only ignored additions differ
        bad += 1
        print(f"DIFFERENT {k}", out[:3] or (x and x.get("status"), y and y.get("status")))
    print(f"{len(set(a) | set(b))} responses compared, {bad} unexpected differences")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main(*sys.argv[1:3])
