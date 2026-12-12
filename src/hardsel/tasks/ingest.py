"""Stage 0 of a project workspace: turn a folder of images into the image table, the splits and the duplicate table.

Pure functions (no web framework), so every step is unit-testable. Output layout, see docs/WEBAPP_PLAN.md section 3:

    images.parquet          one row per file found (excluded files included, with a reason)
    near_duplicates.parquet pairs of images with pHash Hamming distance <= 4
    splits/{U,V,T}.txt      image ids of the pool, the validation set and the test set
    project.json            source folder, parameters, counts, SHA-256 of the three split lists
    runs/<time>_ingest/     log.txt + summary.json

Nothing here writes into the source folder and nothing copies the images (design decision D3): the table keeps the
absolute path. Ground-truth labels are never read.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import sys  # noqa: E402
from hardsel import protocol as HP  # noqa: E402

WORKSPACE_SCHEMA = 1  # layout version of a workspace folder (webapp/backend/migrations.py)
FRAME_W, FRAME_H = 1280, 720  # the committee's common frame (same as BDD100K)
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
HAMMING_MAX = 4  # near-duplicate threshold, same as the BDD pipeline
DARK_BELOW = 0.25  # mean grey level under which an image counts as dark (stand-in for "night" when there is no tag)
MAX_PIXELS = 100_000_000  # refuse decompression bombs

Image.MAX_IMAGE_PIXELS = MAX_PIXELS


class IngestError(Exception):
    """The source folder cannot be ingested (missing, empty, nothing readable, or the project is already past ingest)."""


# ---------------------------------------------------------------------------------------------- geometry
def letterbox(w: int, h: int, fw: int = FRAME_W, fh: int = FRAME_H) -> dict:
    """Fit a w x h image into the fw x fh frame, keeping the aspect ratio, grey padding around.

    Returns the transform applied: x_frame = x * scale + pad_x, y_frame = y * scale + pad_y. Identity for 1280x720.
    """
    scale = min(fw / w, fh / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    return {"scale": float(scale), "new_w": nw, "new_h": nh, "pad_x": (fw - nw) // 2, "pad_y": (fh - nh) // 2}


def to_frame(box, scale: float, pad_x: float, pad_y: float):
    x1, y1, x2, y2 = box
    return (x1 * scale + pad_x, y1 * scale + pad_y, x2 * scale + pad_x, y2 * scale + pad_y)


def to_original(box, scale: float, pad_x: float, pad_y: float):
    x1, y1, x2, y2 = box
    return ((x1 - pad_x) / scale, (y1 - pad_y) / scale, (x2 - pad_x) / scale, (y2 - pad_y) / scale)


# ---------------------------------------------------------------------------------------------- hashing
_DCT = None


def _dct_matrix(n: int = 32) -> np.ndarray:
    global _DCT
    if _DCT is None:
        k = np.arange(n)[:, None]
        i = np.arange(n)[None, :]
        m = np.cos(np.pi * (2 * i + 1) * k / (2 * n)) * np.sqrt(2 / n)
        m[0] /= np.sqrt(2)
        _DCT = m
    return _DCT


def phash(gray32: np.ndarray) -> int:
    """64-bit perceptual hash of a 32x32 grey image: low 8x8 DCT block against its median (the usual pHash)."""
    m = _dct_matrix(32)
    d = m @ gray32.astype(np.float64) @ m.T
    low = d[:8, :8].ravel()
    bits = low > np.median(low[1:])
    out = 0
    for b in bits:
        out = (out << 1) | int(b)
    return out


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def read_image(path: Path) -> dict:
    """Decode one file completely. Returns its facts, or {'error': reason} when it cannot be used."""
    try:
        raw = path.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        with Image.open(path) as im:
            im.load()  # decode fully: a truncated file fails here, not later in a detector
            before = im.size
            im = ImageOps.exif_transpose(im)  # the committee must see the picture the way people see it
            w, h = im.size
            rotated = (w, h) != before
            g = im.convert("L")
            small = np.asarray(g.resize((32, 32), Image.LANCZOS), dtype=np.float64)
            bright = float(np.asarray(g.resize((64, 36), Image.BILINEAR), dtype=np.float64).mean() / 255.0)
        if w < 32 or h < 32:
            return {"error": "too small (under 32 px)"}
        return {"sha256": sha, "w": int(w), "h": int(h), "exif_rotated": bool(rotated), "brightness": bright, "phash": phash(small), "bytes": len(raw)}
    except Exception as e:  # PIL raises many types for corrupt files
        return {"error": f"unreadable: {type(e).__name__}: {str(e)[:80]}"}


# ---------------------------------------------------------------------------------------------- scanning
def scan(folder: Path, recursive: bool = True, limit: int | None = None) -> list[Path]:
    """Image files under `folder`, sorted, hidden files and links to elsewhere skipped."""
    root = Path(folder)
    if not root.is_dir():
        raise IngestError(f"not a folder: {root}")
    found: list[Path] = []
    for dp, dn, fn in os.walk(root, followlinks=False):
        dn[:] = sorted(d for d in dn if not d.startswith("."))
        for f in sorted(fn):
            if f.startswith(".") or Path(f).suffix.lower() not in EXTS:
                continue
            p = Path(dp) / f
            if p.is_symlink():
                continue
            found.append(p)
            if limit and len(found) >= limit:
                return found
        if not recursive:
            break
    return found


# ---------------------------------------------------------------------------------------------- duplicates
def near_duplicate_pairs(ids: list[str], hashes: list[int], max_dist: int = HAMMING_MAX) -> pd.DataFrame:
    """All pairs with Hamming distance <= max_dist. With 64 bits cut in 5 chunks, a pair that differs in at most 4
    bits shares at least one whole chunk, so only images that share a chunk value are compared (exact, not approximate)."""
    n = len(ids)
    h = np.array(hashes, dtype=np.uint64)
    cuts = [(0, 13), (13, 26), (26, 39), (39, 52), (52, 64)]
    seen: set[tuple[int, int]] = set()
    rows = []
    for lo, hi in cuts:
        key = (h >> np.uint64(lo)) & np.uint64((1 << (hi - lo)) - 1)
        order = np.argsort(key, kind="stable")
        ks = key[order]
        starts = np.r_[0, np.flatnonzero(ks[1:] != ks[:-1]) + 1, n]
        for a, b in zip(starts[:-1], starts[1:]):
            if b - a < 2:
                continue
            members = order[a:b]
            for s in range(0, len(members), 2000):  # a bucket of identical-looking images is compared block by block
                blk = members[s:s + 2000]
                x = h[blk][:, None] ^ h[members][None, :]
                bits = _popcount(x)
                ii, jj = np.nonzero(bits <= max_dist)
                for i, j in zip(blk[ii], members[jj]):
                    if i < j and (int(i), int(j)) not in seen:
                        seen.add((int(i), int(j)))
                        rows.append((ids[i], ids[j], int(_popcount(np.array([h[i] ^ h[j]], dtype=np.uint64))[0])))
    return pd.DataFrame(rows, columns=["image_a", "image_b", "hamming"])


def _popcount(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.uint64)
    out = np.zeros(x.shape, dtype=np.uint8)
    for s in range(0, 64, 8):
        out += _POP8[((x >> np.uint64(s)) & np.uint64(0xFF)).astype(np.uint8)]
    return out


_POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def group_ids(ids: list[str], pairs: pd.DataFrame) -> dict[str, str]:
    """Union-find over the pair table. Maps every id to the smallest id of its group."""
    parent = {i: i for i in ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b in zip(pairs.image_a, pairs.image_b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return {i: find(i) for i in ids}


# ---------------------------------------------------------------------------------------------- splits
def assign_splits(group_of: dict[str, str], test_frac: float, val_frac: float, seed: int) -> dict[str, str]:
    """T / V / U per near-duplicate group, so frames that look alike never straddle the held-out sets.

    The draw depends only on (seed, group id), so it does not change with file order or when files are added.
    A small folder can draw no group at all for a held-out set (48 images at 5 %: about one time in twelve). Then the
    pool group drawn closest to that set's range moves into it, so training (needs V) and evaluation (needs T) can run;
    at least 3 groups stay in the pool. A folder whose draw already gives both sets is split exactly as before."""
    u = {g: int(hashlib.sha256(f"{seed}:{g}".encode()).hexdigest()[:12], 16) / 16 ** 12 for g in set(group_of.values())}
    side = {g: "T" if x < test_frac else ("V" if x < test_frac + val_frac else "U") for g, x in u.items()}
    for s, frac in (("T", test_frac), ("V", val_frac)):
        pool = sorted((g for g in side if side[g] == "U"), key=lambda g: u[g])
        if frac > 0 and s not in side.values() and len(pool) > 3:
            side[pool[0]] = s
    return {iid: side[g] for iid, g in group_of.items()}


# ---------------------------------------------------------------------------------------------- main entry
def ingest(source: Path, workspace: Path, *, test_frac: float = 0.15, val_frac: float = 0.05, seed: int = 0,
           recursive: bool = True, workers: int = 4, progress: Callable[[int, int, str], None] | None = None) -> dict:
    """Build the workspace tables from the images in `source`. Returns the summary (also written to project.json)."""
    t0 = time.time()
    source, workspace = Path(source).resolve(), Path(workspace)
    if not (0 <= test_frac < 1 and 0 <= val_frac < 1 and test_frac + val_frac < 0.9):
        raise IngestError("test and validation fractions must leave most images in the pool")
    for stale in ("scores", "selections", "cache", "labels", "models"):  # later stages exist: changing the image set would make them wrong
        d = workspace / stale
        if d.exists() and any(d.iterdir()):
            raise IngestError(f"cannot re-ingest: stage output already exists ({stale}/)")
    files = scan(source, recursive)
    if not files:
        raise IngestError(f"no images (jpg, png, bmp, webp) in {source}")
    run = workspace / "runs" / f"{datetime.now():%Y%m%d-%H%M%S}_ingest"
    run.mkdir(parents=True, exist_ok=True)
    logf = (run / "log.txt").open("w", encoding="utf-8")

    def log(msg):
        logf.write(f"{datetime.now():%H:%M:%S} {msg}\n")
        logf.flush()

    log(f"ingest source={source} files={len(files)} test={test_frac} val={val_frac} seed={seed}")
    done = 0

    def work(p: Path):
        return p, read_image(p)

    results = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        for p, r in ex.map(work, files):
            results.append((p, r))
            done += 1
            if progress and (done % 25 == 0 or done == len(files)):
                progress(done, len(files), "reading images")
            if done % 500 == 0:
                log(f"read {done}/{len(files)}")

    rows, excluded = [], []
    first_of_sha: dict[str, str] = {}
    for p, r in results:
        rel = p.relative_to(source).as_posix()
        if "error" in r:
            rows.append({"image_id": "x" + hashlib.sha256(str(p).encode()).hexdigest()[:15], "file": rel, "path": str(p), "split": "excluded",
                         "reason": r["error"]})
            excluded.append((rel, r["error"]))
            continue
        iid = r["sha256"][:16]
        row = {"image_id": iid, "file": rel, "path": str(p), "w": r["w"], "h": r["h"], "exif_rotated": r["exif_rotated"],
               "sha256": r["sha256"], "brightness": r["brightness"], "dark": r["brightness"] < DARK_BELOW, "bytes": r["bytes"],
               "phash": f"{r['phash']:016x}", **letterbox(r["w"], r["h"])}
        if iid in first_of_sha:  # identical bytes: keep the first path, drop the others from every split
            row.update(split="excluded", reason=f"identical file as {first_of_sha[iid]}")
            row["image_id"] = "x" + r["sha256"][:7] + hashlib.sha256(str(p).encode()).hexdigest()[:8]
            excluded.append((rel, row["reason"]))
        else:
            first_of_sha[iid] = rel
            row.update(split="", reason="")
        rows.append(row)
    df = pd.DataFrame(rows)
    for c in ("dark", "exif_rotated"):
        if c not in df:
            df[c] = False
        df[c] = df[c].fillna(False).astype(bool)

    ok = df[df.split == ""].copy()
    if ok.empty:
        logf.close()
        raise IngestError("no readable image in the folder")
    ids = ok.image_id.tolist()
    hashes = [int(x, 16) for x in ok.phash]
    if progress:
        progress(len(files), len(files), "finding near-duplicates")
    pairs = near_duplicate_pairs(ids, hashes)
    gmap = group_ids(ids, pairs)
    split = assign_splits(gmap, test_frac, val_frac, seed)
    df.loc[df.split == "", "split"] = df.loc[df.split == "", "image_id"].map(split)
    df["dup_group"] = df.image_id.map(gmap).fillna("")
    sizes = df[df.dup_group != ""].dup_group.value_counts()
    df["dup_group_size"] = df.dup_group.map(sizes).fillna(0).astype(int)

    (workspace / "splits").mkdir(parents=True, exist_ok=True)
    df.to_parquet(workspace / "images.parquet", index=False)
    pairs.to_parquet(workspace / "near_duplicates.parquet", index=False)
    shas = {}
    for k in ("U", "V", "T"):
        lst = sorted(df[df.split == k].image_id)
        (workspace / "splits" / f"{k}.txt").write_text("\n".join(lst) + ("\n" if lst else ""), encoding="utf-8", newline="\n")
        shas[k] = hashlib.sha256("\n".join(lst).encode()).hexdigest()
    counts = {k: int((df.split == k).sum()) for k in ("U", "V", "T", "excluded")}
    sizes_seen = df[df.w.notna()].groupby(["w", "h"]).size().sort_values(ascending=False)
    summary = {
        "source": str(source), "recursive": recursive, "found": len(files), "counts": counts, "seed": seed,
        "test_frac": test_frac, "val_frac": val_frac, "near_duplicate_pairs": int(len(pairs)),
        "near_duplicate_groups": int((sizes >= 2).sum()), "dark_pct": round(float(df[df.split == "U"].dark.mean() * 100), 1) if counts["U"] else 0.0,
        "frame": [FRAME_W, FRAME_H], "needs_letterbox": int(((df.w != FRAME_W) | (df.h != FRAME_H))[df.split.isin(["U", "V", "T"])].sum()),
        "common_sizes": [{"w": int(w), "h": int(h), "n": int(n)} for (w, h), n in sizes_seen.head(5).items()],
        "excluded": [{"file": f, "reason": r} for f, r in excluded[:200]], "split_sha256": shas,
        "duration_s": round(time.time() - t0, 1), "images_per_s": round(len(files) / max(time.time() - t0, 1e-6), 1),
    }
    summary = {"schema_version": WORKSPACE_SCHEMA, **summary}
    (workspace / "project.json").write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")
    (run / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")
    log(f"done {counts} dup_groups={summary['near_duplicate_groups']} in {summary['duration_s']} s")
    logf.close()
    return summary


def main(argv: list[str] | None = None) -> int:
    """Command line used by the job runner: progress goes to stdout as `@@progress done total message`."""
    import argparse
    import sys

    ap = argparse.ArgumentParser(description="Stage 0: import a folder of images into a project workspace")
    ap.add_argument("--source", required=True)
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-recursive", action="store_true")
    ap.add_argument("--job", default="")  # carried only so the runner can recognise its own process
    a = ap.parse_args(argv)
    try:
        s = ingest(Path(a.source), Path(a.workspace), test_frac=a.test_frac, val_frac=a.val_frac, seed=a.seed, recursive=not a.no_recursive,
                   progress=lambda d, t, m: HP.progress(d, t, f"{m}"))
    except IngestError as e:
        HP.error("bad_input", f"{e}")
        return 2
    print(f"imported {s['found']} images: {s['counts']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
