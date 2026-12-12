"""Object concepts of a webapp project workspace, for the Object concepts page (reads nothing but committee outputs; no labels).

    .venvs/torchvision/Scripts/python.exe scripts/58_concepts_workspace.py --workspace workspaces/<id>

Runs the same clustering the selection used (same function, same seed) and writes <ws>/selections/concepts.json:
one row per class with its object count and number of concepts. The selection stage does not keep this table, so the page
asks for it here once and reuses the file. Which object is in which concept is not stored (see the page).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from hardsel.selection.q5d import concepts_per_class  # noqa: E402

EMB = "dinov2_vits14"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    ws = Path(a.workspace).resolve()
    of = ws / "embeddings" / f"U_objects_{EMB}.npy"
    if not of.exists():
        print("error: run the embedding step first", file=sys.stderr)
        return 2
    oemb = np.load(of).astype(np.float32)
    keys = pd.read_parquet(str(of) + ".keys.parquet")
    obj = pd.read_parquet(ws / "scores" / "U_objects_ws.parquet", columns=["image_id", "k", "label", "u"])
    keys = keys.merge(obj, on=["image_id", "k"], how="left", validate="one_to_one")
    if keys["label"].isna().any() or len(keys) != len(oemb):
        print("error: object embeddings and object table do not match: run the embedding stage again", file=sys.stderr)
        return 2
    _, tab = concepts_per_class(oemb, keys["label"].to_numpy(), seed=a.seed)
    out = ws / "selections" / "concepts.json"
    out.write_text(json.dumps({"seed": a.seed, "rows": tab.to_dict("records")}), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
