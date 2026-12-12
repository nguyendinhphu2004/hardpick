"""Synthetic prediction caches for the M3 tests (kept free of app imports: a stand-in predict stage runs this in a subprocess)."""
from pathlib import Path

import numpy as np
import pandas as pd


def fake_cache(ws: Path, member: str, seed: int, out: Path | None = None):
    """A prediction cache the way the predict script writes it: boxes in the 1280x720 frame, label in the 10-class taxonomy."""
    ids = (ws / "splits" / "U.txt").read_text().split()
    rng = np.random.default_rng(seed)
    rows = []
    for i in ids:
        for _ in range(int(rng.integers(0, 7))):
            x, y = rng.uniform(0, 1000), rng.uniform(0, 500)
            rows.append((i, x, y, x + rng.uniform(20, 250), y + rng.uniform(20, 200), float(rng.uniform(0.05, 0.99)), int(rng.choice([0, 2, 3, 4, 5, 6, 7, 8]))))
    df = pd.DataFrame(rows, columns=["image_id", "x1", "y1", "x2", "y2", "score", "label"])
    for c in ("x1", "y1", "x2", "y2", "score"):
        df[c] = df[c].astype("float32")
    df["label"] = df["label"].astype("int8")
    out = (out or ws / "cache" / member) / "U_orig_ws.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    pathlib_ids = Path(str(out) + ".images.txt")
    pathlib_ids.write_text("\n".join(ids), encoding="utf-8")
    return ids
