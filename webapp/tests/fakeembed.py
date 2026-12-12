"""Synthetic embeddings for the M4 tests, in the layout the embed script writes (subprocess stand-in; no torch needed)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def fake_embed(ws: Path, seed: int = 0):
    ids = (ws / "splits" / "U.txt").read_text().split()
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(6, 32))
    e = centres[rng.integers(0, 6, len(ids))] + 0.3 * rng.normal(size=(len(ids), 32))
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    d = ws / "embeddings"
    d.mkdir(exist_ok=True)
    np.save(d / "U_dinov2_vits14.npy", e.astype(np.float16))
    (d / "U_dinov2_vits14.npy.ids.txt").write_text("\n".join(ids), encoding="utf-8")
    o = pd.read_parquet(ws / "scores" / "U_objects_ws.parquet", columns=["image_id", "k", "x1", "y1", "x2", "y2", "p_max"])
    o = o[(o.p_max >= 0.5) & (np.minimum(o.x2 - o.x1, o.y2 - o.y1) >= 8)]
    order = {i: r for r, i in enumerate(ids)}
    o = o.assign(_r=o.image_id.map(order)).sort_values(["_r", "k"], kind="stable")
    oe = rng.normal(size=(len(o), 32))
    oe /= np.linalg.norm(oe, axis=1, keepdims=True)
    np.save(d / "U_objects_dinov2_vits14.npy", oe.astype(np.float16))
    o[["image_id", "k"]].to_parquet(d / "U_objects_dinov2_vits14.npy.keys.parquet", index=False)


if __name__ == "__main__":
    fake_embed(Path(sys.argv[1]))
