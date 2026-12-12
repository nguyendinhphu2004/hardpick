"""P1: download BDD100K from the authors' official mirror (dl.yf.io, Fisher Yu / Berkeley).

The original portals (bdd-data.berkeley.edu, dl.cv.ethz.ch, doc.bdd100k.com) are offline as of 2026
(see research/docs/decisions.md D6). Downloads resume (HTTP Range), are size-checked against the server's
Content-Length, SHA-256 hashed and recorded in research/data/raw/_downloads/manifest.json. Everything is
logged under runs/<ts>_download_data_<tag>/.

    .venvs/core/Scripts/python.exe research/scripts/01_download_data.py --files labels
    .venvs/core/Scripts/python.exe research/scripts/01_download_data.py --files images labels license
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

BASE = "http://dl.yf.io/bdd100k/"
FILES = {
    "images": "bdd100k_images_100k.zip",     # 100K images (train 70K / val 10K / test 20K)
    # Official 2018 labels (per-image JSON, 100k/{train,val,test}). NOTE: the mirror's
    # bdd100k_det_20_labels.zip is mislabeled (contains 2,003 JPGs, no labels) -> not used (D6).
    "labels": "bdd100k_labels.zip",
    "license": "LICENSE.txt",
}
# zip -> destination folder under research/data/raw/bdd100k, and the in-zip prefix to strip
EXTRACT = {
    "bdd100k_images_100k.zip": ("images/100k", "100k/"),   # zip layout: 100k/{train,val,test}/*.jpg
    "bdd100k_labels.zip": ("labels/100k", "100k/"),
}
CHUNK = 8 * 2**20


def remote_size(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers["Content-Length"])


def download(url: str, dest: Path, log, retries: int = 20) -> int:
    total = remote_size(url)
    for attempt in range(1, retries + 1):
        have = dest.stat().st_size if dest.exists() else 0
        if have == total:
            return total
        if have > total:
            log.warning("local file larger than remote, restarting: %s", dest)
            dest.unlink()
            have = 0
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        log.info("GET %s (attempt %d) from byte %d / %d", url, attempt, have, total)
        t0, last, done = time.time(), time.time(), have
        try:
            with urllib.request.urlopen(req, timeout=120) as r, open(dest, "ab") as f:
                if have and r.status != 206:
                    raise IOError(f"server ignored Range (status {r.status})")
                while chunk := r.read(CHUNK):
                    f.write(chunk)
                    done += len(chunk)
                    if time.time() - last > 30:
                        speed = (done - have) / (time.time() - t0) / 2**20
                        log.info("  %s: %.1f%% (%.2f / %.2f GB) %.1f MB/s", dest.name,
                                 100 * done / total, done / 2**30, total / 2**30, speed)
                        last = time.time()
        except Exception as e:  # noqa: BLE001 - network errors: resume
            log.warning("interrupted: %r -> retry in 10s", e)
            time.sleep(10)
    if dest.stat().st_size != total:
        raise IOError(f"incomplete download {dest}")
    return total


def download_parallel(url: str, dest: Path, log, connections: int = 8) -> int:
    """Segmented download over N HTTP Range connections (resumable per segment).

    An existing single-stream partial file is kept as the prefix; the remaining bytes are split
    into ``connections`` segments written to ``<dest>.partK`` and concatenated at the end.
    """
    import threading

    total = remote_size(url)
    have = dest.stat().st_size if dest.exists() else 0
    if have == total:
        return total
    step = -(-(total - have) // connections)
    segs = [(k, have + k * step, min(total, have + (k + 1) * step) - 1) for k in range(connections)]
    segs = [s for s in segs if s[1] <= s[2]]
    parts = {k: Path(f"{dest}.part{k}") for k, _, _ in segs}
    errors: list[BaseException] = []

    def worker(k: int, start: int, end: int) -> None:
        p = parts[k]
        need = end - start + 1
        for attempt in range(30):
            got = p.stat().st_size if p.exists() else 0
            if got >= need:
                return
            req = urllib.request.Request(url, headers={"Range": f"bytes={start + got}-{end}"})
            try:
                with urllib.request.urlopen(req, timeout=120) as r, open(p, "ab") as f:
                    if r.status != 206:
                        raise IOError(f"no range support (status {r.status})")
                    while chunk := r.read(CHUNK):
                        f.write(chunk)
            except Exception as e:  # noqa: BLE001
                log.warning("segment %d interrupted (%r), retry %d", k, e, attempt + 1)
                time.sleep(5)
        if (p.stat().st_size if p.exists() else 0) < need:
            errors.append(IOError(f"segment {k} incomplete"))

    threads = [threading.Thread(target=worker, args=s, daemon=True) for s in segs]
    t0 = time.time()
    done0 = have + sum(p.stat().st_size for p in parts.values() if p.exists())
    for t in threads:
        t.start()
    while any(t.is_alive() for t in threads):
        time.sleep(30)
        done = have + sum(p.stat().st_size for p in parts.values() if p.exists())
        log.info("  %s: %.1f%% (%.2f / %.2f GB) %.1f MB/s [%d connections]", dest.name,
                 100 * done / total, done / 2**30, total / 2**30,
                 (done - done0) / (time.time() - t0) / 2**20, len(segs))
    if errors:
        raise errors[0]
    with open(dest, "ab") as out:
        for k, _, _ in segs:
            with open(parts[k], "rb") as src:
                while b := src.read(CHUNK):
                    out.write(b)
    for p in parts.values():
        p.unlink()
    if dest.stat().st_size != total:
        raise IOError(f"size mismatch after merge: {dest.stat().st_size} != {total}")
    return total


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(CHUNK):
            h.update(b)
    return h.hexdigest()


def extract(zip_path: Path, raw_root: Path, log) -> dict:
    """Extract into raw_root/<dest>, stripping everything up to the known prefix."""
    import zipfile

    dest_rel, prefix = EXTRACT[zip_path.name]
    dest = raw_root / dest_rel
    counts: dict[str, int] = {}
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            if info.is_dir() or prefix not in info.filename:
                continue
            rel = info.filename.split(prefix, 1)[1]
            target = dest / rel
            split = rel.split("/", 1)[0]
            counts[split] = counts.get(split, 0) + 1
            if target.exists() and target.stat().st_size == info.file_size:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, open(target, "wb") as out:
                while b := src.read(CHUNK):
                    out.write(b)
    log.info("extracted %s -> %s: %s", zip_path.name, dest, counts)
    if not counts:
        raise RuntimeError(f"nothing extracted from {zip_path.name}: prefix {prefix!r} not found")
    return counts


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from hardsel.utils import RunContext, get_paths

    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="+", choices=list(FILES), default=list(FILES))
    ap.add_argument("--extract", action="store_true", help="unzip into research/data/raw/bdd100k after download")
    ap.add_argument("--connections", type=int, default=1, help=">1: parallel HTTP Range segments")
    args = ap.parse_args()

    with RunContext("download_data", config={"base": BASE, **vars(args)}, tag="-".join(args.files)) as run:
        out_dir = get_paths()["data_raw"].parent / "_downloads"
        out_dir.mkdir(parents=True, exist_ok=True)
        manifest_p = out_dir / "manifest.json"

        def update_manifest(name: str, entry: dict) -> None:
            # re-read right before writing: another download process may have updated it
            m = json.loads(manifest_p.read_text(encoding="utf-8-sig") or "{}") if manifest_p.exists() else {}
            m = {k: v for k, v in m.items() if k in FILES.values()}  # drop retired entries
            m[name] = entry
            manifest_p.write_text(json.dumps(m, indent=2), encoding="utf-8")

        for key in args.files:
            name = FILES[key]
            dest = out_dir / name
            t0 = time.time()
            if args.connections > 1:
                size = download_parallel(BASE + name, dest, run.log, args.connections)
            else:
                size = download(BASE + name, dest, run.log)
            digest = sha256(dest)
            update_manifest(name, {"url": BASE + name, "bytes": size, "sha256": digest,
                                   "downloaded": time.strftime("%Y-%m-%d %H:%M:%S"),
                                   "run_id": run.run_id})
            run.log_metrics({"bytes": size, "sha256": digest, "seconds": round(time.time() - t0, 1)}, step=name)
            if args.extract and name in EXTRACT:
                run.log_metrics({"extracted_files": extract(dest, get_paths()["data_raw"], run.log)}, step=name)
        run.main_metric = ",".join(args.files) + " ok"


if __name__ == "__main__":
    main()
