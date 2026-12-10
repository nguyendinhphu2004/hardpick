"""P1: find near-duplicate images (train+val) with 64-bit perceptual hashes, BEFORE splitting.

Pairs with Hamming distance <= --max-dist are saved to data/processed/near_duplicates.parquet
(image_a, image_b, hamming, same_prefix). 04_make_splits.py merges pairs with distance
<= dup_threshold into the same split group (decision D7). Hashes are cached in
outputs/embeddings/phash.parquet. Figure: docs/analysis/figures/E0_near_duplicate_pairs.png.

    .venvs/core/Scripts/python.exe scripts/03_find_duplicates.py [--max-dist 6]
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd


def _phash(path: str) -> int:
    import imagehash
    from PIL import Image

    with Image.open(path) as im:
        im.draft("L", (320, 180))  # fast JPEG DCT downscale
        return int(str(imagehash.phash(im.convert("L"), hash_size=8)), 16)


def main() -> None:
    from hardsel.data import name_prefix
    from hardsel.utils import RunContext, get_paths

    ap = argparse.ArgumentParser()
    ap.add_argument("--max-dist", type=int, default=6, help="keep pairs with Hamming distance <= this")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    with RunContext("find_duplicates", config=vars(args)) as run:
        paths = get_paths()
        images = pd.read_parquet(paths["data_processed"] / "images.parquet").set_index("image_id")
        ids = images.index.to_numpy()
        hp = paths["artifacts"] / "embeddings" / "phash.parquet"
        if hp.exists():
            h = pd.read_parquet(hp).set_index("image_id")["phash"].reindex(ids)
            if h.isna().any():
                raise RuntimeError("phash cache does not cover all images; delete it and re-run")
            run.log.info("loaded cached hashes from %s", hp)
        else:
            files = [str(paths["images"] / f) for f in images["file"]]
            with ProcessPoolExecutor(args.workers) as ex:
                hashes = list(ex.map(_phash, files, chunksize=128))
            h = pd.Series(np.array(hashes, dtype=np.uint64), index=ids)
            hp.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"image_id": ids, "phash": h.to_numpy()}).to_parquet(hp, index=False)
            run.log.info("hashed %d images", len(ids))

        hv = h.to_numpy(np.uint64)
        rows = []
        for s in range(0, len(hv), 1024):
            d = np.bitwise_count(hv[s:s + 1024, None] ^ hv[None, :])
            i, j = np.nonzero(d <= args.max_dist)
            keep = j > i + s
            for a, b in zip(i[keep], j[keep]):
                rows.append((ids[a + s], ids[b], int(d[a, b])))
        df = pd.DataFrame(rows, columns=["image_a", "image_b", "hamming"])
        pre = name_prefix(ids)
        df["same_prefix"] = pre.loc[df["image_a"]].to_numpy() == pre.loc[df["image_b"]].to_numpy()
        df["official_a"] = images.loc[df["image_a"], "split"].to_numpy()
        df["official_b"] = images.loc[df["image_b"], "split"].to_numpy()
        df.sort_values("hamming").to_parquet(paths["data_processed"] / "near_duplicates.parquet", index=False)

        m = {f"pairs_le_{t}": int((df["hamming"] <= t).sum()) for t in (0, 2, 4, args.max_dist)}
        m.update({f"pairs_le_{t}_same_prefix": int(((df["hamming"] <= t) & df["same_prefix"]).sum())
                  for t in (0, 4, args.max_dist)})
        m["pairs_le_4_across_official_train_val"] = int(((df["hamming"] <= 4) &
                                                        (df["official_a"] != df["official_b"])).sum())
        m["n_prefixes"] = int(pre.nunique())
        run.log_metrics(m)
        run.main_metric = f"pairs<=4={m['pairs_le_4']} (same prefix {m['pairs_le_4_same_prefix']})"

        # visual check: closest pairs with and without a shared prefix
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from PIL import Image

        df = df.sort_values("hamming", kind="stable")
        show = pd.concat([df[df["same_prefix"]].head(3), df[~df["same_prefix"]].head(6)])
        fig, axes = plt.subplots(len(show), 2, figsize=(8, 2.4 * len(show)))
        for row, r in zip(np.atleast_2d(axes), show.itertuples()):
            for ax, iid in ((row[0], r.image_a), (row[1], r.image_b)):
                ax.imshow(Image.open(paths["images"] / images.loc[iid, "file"]).reduce(4))
                ax.set_title(f"{iid} · d={r.hamming} · {'cùng' if r.same_prefix else 'khác'} tiền tố",
                             fontsize=7)
                ax.axis("off")
        fig.tight_layout()
        out = paths["analysis"] / "figures" / "E0_near_duplicate_pairs.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=110)
        run.log.info("figure: %s", out)


if __name__ == "__main__":
    main()
