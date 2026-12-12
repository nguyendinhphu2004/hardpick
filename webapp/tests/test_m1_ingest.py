"""M1 (docs/WEBAPP_PLAN.md): folder ingest, letterbox, hashing, splits. Layer 1: pure functions on synthetic images."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

import ingest as I


def save(path: Path, arr_or_img, fmt=None, **kw):
    path.parent.mkdir(parents=True, exist_ok=True)
    im = arr_or_img if isinstance(arr_or_img, Image.Image) else Image.fromarray(arr_or_img)
    im.save(path, fmt, **kw)


def pattern(seed, w=160, h=90):
    """A smooth random picture: different seeds give clearly different perceptual hashes."""
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 255, (9, 16, 3), dtype=np.uint8)
    return np.asarray(Image.fromarray(small).resize((w, h), Image.BICUBIC))


def folder_hash(root: Path) -> dict:
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob("*")) if p.is_file()}


# ------------------------------------------------------------------ geometry
@pytest.mark.parametrize("w,h", [(1280, 720), (640, 480), (1242, 375), (720, 1280), (100, 100), (4000, 3000), (33, 1000)])
def test_letterbox_fits_and_roundtrips(w, h):
    t = I.letterbox(w, h)
    assert t["new_w"] <= 1280 and t["new_h"] <= 720 and t["pad_x"] >= 0 and t["pad_y"] >= 0
    assert t["pad_x"] + t["new_w"] <= 1280 and t["pad_y"] + t["new_h"] <= 720
    assert t["new_w"] == 1280 or t["new_h"] == 720  # touches the frame on the limiting side
    box = (w * 0.1, h * 0.2, w * 0.6, h * 0.9)
    back = I.to_original(I.to_frame(box, t["scale"], t["pad_x"], t["pad_y"]), t["scale"], t["pad_x"], t["pad_y"])
    assert np.allclose(back, box)


def test_letterbox_is_identity_for_bdd_frames():
    t = I.letterbox(1280, 720)
    assert (t["scale"], t["pad_x"], t["pad_y"], t["new_w"], t["new_h"]) == (1.0, 0, 0, 1280, 720)
    assert I.to_frame((1, 2, 3, 4), 1.0, 0, 0) == (1, 2, 3, 4)


def test_letterbox_keeps_iou():
    """Equal scaling and shifting leave IoU unchanged, which is why committee disagreement stays valid."""
    def iou(a, b):
        x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)
    a, b = (10, 20, 200, 150), (50, 40, 260, 170)
    t = I.letterbox(640, 480)
    fa, fb = (I.to_frame(x, t["scale"], t["pad_x"], t["pad_y"]) for x in (a, b))
    assert iou(a, b) == pytest.approx(iou(fa, fb))


# ------------------------------------------------------------------ hashing and duplicates
def gray32(arr):
    return np.asarray(Image.fromarray(arr).convert("L").resize((32, 32), Image.LANCZOS), dtype=np.float64)


def test_phash_stable_under_small_change_and_differs_across_pictures():
    a = pattern(1)
    noisy = np.clip(a.astype(int) + np.random.default_rng(0).integers(-3, 4, a.shape), 0, 255).astype(np.uint8)
    assert I.hamming(I.phash(gray32(a)), I.phash(gray32(noisy))) <= I.HAMMING_MAX
    assert I.hamming(I.phash(gray32(a)), I.phash(gray32(pattern(2)))) > 10


def test_near_duplicate_pairs_match_brute_force():
    rng = np.random.default_rng(3)
    base = rng.integers(0, 2 ** 63, 40, dtype=np.uint64)
    hashes = list(base)
    for i in range(0, 40, 4):  # plant close copies: flip 1 to 4 bits
        h = int(base[i])
        for b in rng.choice(64, size=int(rng.integers(1, 5)), replace=False):
            h ^= 1 << int(b)
        hashes.append(np.uint64(h))
    hashes = [int(x) for x in hashes]
    ids = [f"i{k:03d}" for k in range(len(hashes))]
    got = I.near_duplicate_pairs(ids, hashes)
    want = {(ids[i], ids[j]) for i in range(len(ids)) for j in range(i + 1, len(ids)) if I.hamming(hashes[i], hashes[j]) <= 4}
    assert {(a, b) for a, b in zip(got.image_a, got.image_b)} == want and len(want) >= 10
    assert (got.hamming <= 4).all() and len(got) == len(set(zip(got.image_a, got.image_b)))


def test_all_identical_hashes_do_not_explode():
    ids = [f"i{k}" for k in range(300)]
    got = I.near_duplicate_pairs(ids, [12345] * 300)
    assert len(got) == 300 * 299 // 2


def test_group_ids_and_split_keep_groups_together():
    ids = ["a", "b", "c", "d", "e", "f"]
    pairs = pd.DataFrame({"image_a": ["a", "b", "d"], "image_b": ["b", "c", "e"], "hamming": [1, 2, 3]})
    g = I.group_ids(ids, pairs)
    assert g["a"] == g["b"] == g["c"] == "a" and g["d"] == g["e"] == "d" and g["f"] == "f"
    for seed in range(20):
        s = I.assign_splits(g, 0.3, 0.2, seed)
        assert s["a"] == s["b"] == s["c"] and s["d"] == s["e"]


def test_split_fractions_and_determinism():
    ids = [f"id{k:05d}" for k in range(6000)]
    g = {i: i for i in ids}
    s = I.assign_splits(g, 0.15, 0.05, 7)
    frac = pd.Series(s).value_counts(normalize=True)
    assert abs(frac["T"] - 0.15) < 0.02 and abs(frac["V"] - 0.05) < 0.02
    assert I.assign_splits(g, 0.15, 0.05, 7) == s  # same seed, same answer
    assert I.assign_splits(dict(reversed(list(g.items()))), 0.15, 0.05, 7) == s  # independent of order
    assert I.assign_splits(g, 0.15, 0.05, 8) != s


def test_a_small_folder_always_gets_test_and_validation_images():
    import hashlib
    for n in (12, 48, 100):
        g = {f"img{k}": f"img{k}" for k in range(n)}
        for seed in range(200):
            s = I.assign_splits(g, 0.15, 0.05, seed)
            assert "T" in s.values() and "V" in s.values(), (n, seed)
            assert sum(v == "U" for v in s.values()) >= 3
    # where the plain draw already has both sets, nothing moves (projects split before this rule keep their split)
    g = {f"id{k:05d}": f"id{k:05d}" for k in range(2000)}
    plain = {}
    for i in g:
        u = int(hashlib.sha256(f"7:{i}".encode()).hexdigest()[:12], 16) / 16 ** 12
        plain[i] = "T" if u < 0.15 else ("V" if u < 0.2 else "U")
    assert I.assign_splits(g, 0.15, 0.05, 7) == plain
    # too few groups: the pool is not emptied to fill the held-out sets
    tiny = {"a": "a", "b": "b", "c": "c"}
    assert list(I.assign_splits(tiny, 0.15, 0.05, 0).values()).count("U") >= 1


# ------------------------------------------------------------------ scanning
def test_scan_filters(tmp_path):
    save(tmp_path / "a.jpg", pattern(1)); save(tmp_path / "B.PNG", pattern(2)); save(tmp_path / "sub" / "c.webp", pattern(3), "WEBP")
    save(tmp_path / ".hidden" / "d.jpg", pattern(4)); (tmp_path / "notes.txt").write_text("x"); (tmp_path / ".x.jpg").write_bytes(b"x")
    names = [p.relative_to(tmp_path).as_posix() for p in I.scan(tmp_path)]
    assert names == ["B.PNG", "a.jpg", "sub/c.webp"] or names == sorted(names)
    assert set(names) == {"B.PNG", "a.jpg", "sub/c.webp"}
    assert {p.name for p in I.scan(tmp_path, recursive=False)} == {"B.PNG", "a.jpg"}
    with pytest.raises(I.IngestError):
        I.scan(tmp_path / "nope")


# ------------------------------------------------------------------ whole ingest
def make_source(root: Path, n=40):
    sizes = [(1280, 720), (640, 480), (1242, 375), (480, 640)]
    for k in range(n):
        w, h = sizes[k % 4]
        save(root / f"img{k:03d}.jpg", pattern(k, w // 4, h // 4).repeat(4, 0).repeat(4, 1)[:h, :w] if False else pattern(k, w, h), quality=92)
    return root


def test_ingest_end_to_end(tmp_path):
    src = make_source(tmp_path / "src", 40)
    save(src / "copy_of_img001.jpg", Image.open(src / "img001.jpg"))  # re-encoded: not byte-identical, near-duplicate
    (src / "img002_dup.jpg").write_bytes((src / "img002.jpg").read_bytes())  # byte-identical
    (src / "broken.jpg").write_bytes((src / "img003.jpg").read_bytes()[:300])
    (src / "empty.png").write_bytes(b"")
    before = folder_hash(src)
    seen = []
    s = I.ingest(src, tmp_path / "ws", test_frac=0.2, val_frac=0.1, seed=1, progress=lambda a, b, m: seen.append((a, b, m)))
    assert folder_hash(src) == before  # the source folder is never written
    df = pd.read_parquet(tmp_path / "ws" / "images.parquet")
    assert len(df) == 44 and s["found"] == 44
    bad = df[df.split == "excluded"]
    assert set(bad.file) == {"img002_dup.jpg", "broken.jpg", "empty.png"}
    assert any("identical" in r for r in bad.reason) and sum("unreadable" in r for r in bad.reason) == 2
    ok = df[df.split != "excluded"]
    assert ok.image_id.is_unique and (ok.image_id.str.len() == 16).all()
    # splits: disjoint, complete, groups intact, files agree with the table
    sp = {k: set((tmp_path / "ws" / "splits" / f"{k}.txt").read_text().split()) for k in "UVT"}
    assert sp["U"] | sp["V"] | sp["T"] == set(ok.image_id) and not (sp["U"] & sp["V"]) and not (sp["U"] & sp["T"]) and not (sp["V"] & sp["T"])
    grp = ok.groupby("dup_group").split.nunique()
    assert (grp == 1).all()
    a, b = (ok[ok.file == f].iloc[0] for f in ("img001.jpg", "copy_of_img001.jpg"))
    assert a.dup_group == b.dup_group and a.split == b.split and a.dup_group_size == 2
    nd = pd.read_parquet(tmp_path / "ws" / "near_duplicates.parquet")
    assert {a.image_id, b.image_id} in [{x, y} for x, y in zip(nd.image_a, nd.image_b)]
    # geometry columns
    r = ok[ok.file == "img001.jpg"].iloc[0]
    assert (r.w, r.h) == (640, 480) and r.scale == pytest.approx(1.5) and r.pad_x == 160 and r.pad_y == 0
    r0 = ok[ok.file == "img000.jpg"].iloc[0]
    assert (r0.scale, r0.pad_x, r0.pad_y) == (1.0, 0, 0)
    assert s["needs_letterbox"] == int(((ok.w != 1280) | (ok.h != 720)).sum()) and seen[-1][0] == 44
    # summary and hashes
    pj = json.loads((tmp_path / "ws" / "project.json").read_text())
    assert pj["counts"]["excluded"] == 3 and pj["counts"]["U"] == len(sp["U"])
    for k in "UVT":
        assert pj["split_sha256"][k] == hashlib.sha256("\n".join(sorted(sp[k])).encode()).hexdigest()
    assert list((tmp_path / "ws" / "runs").glob("*_ingest/log.txt")) and list((tmp_path / "ws" / "runs").glob("*_ingest/summary.json"))


def test_ingest_is_reproducible(tmp_path):
    src = make_source(tmp_path / "src", 24)
    a = I.ingest(src, tmp_path / "w1", seed=3)["split_sha256"]
    b = I.ingest(src, tmp_path / "w2", seed=3)["split_sha256"]
    c = I.ingest(src, tmp_path / "w3", seed=4)["split_sha256"]
    assert a == b and a != c


def test_exif_rotation_is_applied(tmp_path):
    src = tmp_path / "src"
    im = Image.fromarray(pattern(5, 200, 100))
    ex = im.getexif(); ex[0x0112] = 6  # stored sideways, to be shown rotated 90 degrees
    save(src / "rot.jpg", im, exif=ex.tobytes())
    I.ingest(src, tmp_path / "ws", test_frac=0, val_frac=0)
    r = pd.read_parquet(tmp_path / "ws" / "images.parquet").iloc[0]
    assert (r.w, r.h) == (100, 200) and bool(r.exif_rotated)


def test_ingest_errors(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(I.IngestError, match="no images"):
        I.ingest(tmp_path / "empty", tmp_path / "w")
    (tmp_path / "junk").mkdir(); (tmp_path / "junk" / "a.jpg").write_bytes(b"not an image")
    with pytest.raises(I.IngestError, match="no readable"):
        I.ingest(tmp_path / "junk", tmp_path / "w2")
    src = make_source(tmp_path / "src", 6)
    with pytest.raises(I.IngestError, match="fractions"):
        I.ingest(src, tmp_path / "w3", test_frac=0.9)
    I.ingest(src, tmp_path / "w4")
    (tmp_path / "w4" / "scores").mkdir(); (tmp_path / "w4" / "scores" / "U_scores.parquet").write_bytes(b"x")
    with pytest.raises(I.IngestError, match="re-ingest"):  # a later stage already depends on this image set
        I.ingest(src, tmp_path / "w4")


def test_dark_images_are_flagged(tmp_path):
    src = tmp_path / "src"
    save(src / "dark.png", np.full((72, 128, 3), 10, np.uint8)); save(src / "bright.png", np.full((72, 128, 3), 200, np.uint8))
    I.ingest(src, tmp_path / "ws", test_frac=0, val_frac=0)
    df = pd.read_parquet(tmp_path / "ws" / "images.parquet").set_index("file")
    assert bool(df.loc["dark.png", "dark"]) and not bool(df.loc["bright.png", "dark"])
