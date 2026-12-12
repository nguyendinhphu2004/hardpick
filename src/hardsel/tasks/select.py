"""Select the images to label in a webapp project workspace (stage "select"). No labels exist and none are read.

    .venvs/core/Scripts/python.exe scripts/55_select_workspace.py --workspace workspaces/<id> --budget 100

Builds and LOCKS one list per method for the budget B (docs/WEBAPP_PLAN.md 4.5): the BDD100K selectors, with the settings
that depend on the pool size scaled so that the ratios of the BDD study are kept:
  B <= n_U / 2 (CMT-DIV shortlists 2B images);  DIV-CMT clusters = clamp(B // 100, 5, 100);  everything else as in BDD.
Near-duplicates (Hamming <= 4) are never selected together. Writes <ws>/selections/<method>_<B>.txt, manifest.json (SHA-256 of
every list) and stats.csv (descriptive columns that need no labels). Refuses to overwrite a locked list of the same name.
Progress lines: `@@progress done total message`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from hardsel.selection import (dup_neighbours, select_div, select_div_cmt, select_random, select_top,  # noqa: E402
                               select_top_div)
from hardsel.selection.q5d import concept_difficulty, concepts_per_class, select_concept_cover  # noqa: E402
from hardsel.utils import RunContext  # noqa: E402
from hardsel import protocol as HP  # noqa: E402

EMB = "dinov2_vits14"
RND_SEEDS = (0, 1, 2)


def sha(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def load_emb(ws: Path, ids: list[str]) -> np.ndarray:
    f = ws / "embeddings" / f"U_{EMB}.npy"
    if (Path(str(f) + ".ids.txt")).read_text(encoding="utf-8").split("\n") != ids:
        raise RuntimeError("embedding rows do not follow the pool order: run the embedding stage again")
    return np.load(f).astype(np.float32)


def check_budget(budget: int, n: int) -> None:
    if budget < 5:
        raise ValueError(f"budget {budget} is too small: at least 5 images")
    if budget * 2 > n:
        raise ValueError(f"budget {budget} is too large for a pool of {n} images: at most {n // 2} (the hard-then-diverse method shortlists twice the budget)")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--budget", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--replace", action="store_true", help="delete the lists locked earlier (only when nothing was labelled from them)")
    ap.add_argument("--job", default="")
    args = ap.parse_args(argv)
    ws, B = Path(args.workspace), args.budget
    ids = (ws / "splits" / "U.txt").read_text(encoding="utf-8").split()
    try:
        check_budget(B, len(ids))
    except ValueError as e:
        HP.error("bad_input", f"{e}")
        return 2
    out = ws / "selections"
    out.mkdir(exist_ok=True)
    if args.replace:
        for f in out.iterdir():
            if f.is_file():
                f.unlink()
    mf_path = out / "manifest.json"
    with RunContext("select", config=vars(args), tag=f"U-ws-{B}") as run:
        sc = pd.read_parquet(ws / "scores" / "U_scores_ws.parquet")
        if set(sc.index) != set(ids):
            raise RuntimeError("scores do not cover the pool exactly: run the scoring stage again")
        emb = load_emb(ws, ids)
        nd = pd.read_parquet(ws / "near_duplicates.parquet")
        nb = {k: v for k, v in dup_neighbours(nd).items() if k in set(ids)}
        run.log.info("%d images, budget %d, %d with a near-duplicate", len(ids), B, len(nb))
        clusters = int(min(100, max(5, B // 100)))
        lists: dict[str, list[str]] = {}
        params: dict[str, dict] = {}
        steps = ["rnd", "cnt", "cmt", "ent", "div", "cmt-div", "div-cmt", "obj-cmt"]

        def step(k, msg):
            HP.progress(k, len(steps), f"{msg}")

        step(0, "random")
        for s in RND_SEEDS:
            lists[f"rnd-s{s}_{B}"] = select_random(ids, B, seed=s, neighbours=nb)
        step(1, "most objects")
        lists[f"cnt_{B}"] = select_top(sc["cnt"], B, nb)
        step(2, "committee disagreement")
        lists[f"cmt_{B}"] = select_top(sc["s_cmt"], B, nb)
        step(3, "one model's uncertainty")
        lists[f"ent_{B}"] = select_top(sc["ent"], B, nb)
        step(4, "diversity")
        lists[f"div_{B}"] = select_div(emb, ids, B, seed=args.seed, neighbours=nb)
        step(5, "hard, then diverse")
        lists[f"cmt-div_{B}"] = select_top_div(sc["s_cmt"], emb, ids, B, factor=2, seed=args.seed, neighbours=nb)
        step(6, "scene coverage, then hard")
        lists[f"div-cmt_{B}"] = select_div_cmt(sc["s_cmt"], emb, ids, B, n_clusters=clusters, trim=0.02, alpha=0.5, seed=args.seed, neighbours=nb)
        params[f"div-cmt_{B}"] = {"clusters": clusters, "trim": 0.02, "alpha": 0.5}
        step(7, "object-concept coverage")
        of = ws / "embeddings" / f"U_objects_{EMB}.npy"
        oemb = np.load(of).astype(np.float32)
        keys = pd.read_parquet(str(of) + ".keys.parquet")
        obj = pd.read_parquet(ws / "scores" / "U_objects_ws.parquet", columns=["image_id", "k", "label", "u"])
        keys = keys.merge(obj, on=["image_id", "k"], how="left", validate="one_to_one")
        if keys["u"].isna().any() or len(keys) != len(oemb):
            raise RuntimeError("object embeddings and object table do not match: run the embedding stage again")
        concept, tab = concepts_per_class(oemb, keys["label"].to_numpy(), seed=args.seed)
        D = concept_difficulty(concept, keys["u"].to_numpy())
        # every pool image is a candidate: one without objects is never picked for cover, but it fills the list when too few images
        # have objects, so this list has the same size as the others (and as its random control)
        img_concepts = {i: np.zeros(0, dtype=np.int64) for i in ids}
        img_concepts.update({i: v.to_numpy() for i, v in pd.Series(concept, dtype=np.int64).groupby(keys["image_id"].to_numpy())})
        sel, info = select_concept_cover(img_concepts, D, B, neighbours=nb)
        lists[f"obj-cmt_{B}"] = sel
        params[f"obj-cmt_{B}"] = {"concepts": info["n_concepts"], "images_for_full_cover": info["images_for_full_cover"], "objects": int(len(oemb))}
        step(8, "lock")

        manifest = json.loads(mf_path.read_text(encoding="utf-8"))["lists"] if mf_path.exists() else {}
        clash = [n for n in lists if n in manifest]
        if clash:
            raise RuntimeError(f"already locked, refusing to overwrite: {', '.join(clash)}")
        for name, sel in lists.items():
            assert len(sel) == len(set(sel)) == B, (name, len(sel))
            (out / f"{name}.txt").write_bytes("\n".join(sel).encode("utf-8"))  # LF on every OS: the SHA-256 is of these bytes
            manifest[name] = {"n": len(sel), "sha256": sha(sel), "run_id": run.run_id, "budget": B, **({"params": params[name]} if name in params else {})}
        mf_path.write_bytes(json.dumps({"run_id": run.run_id, "lists": manifest}, indent=2).encode("utf-8"))
        run.log_metrics({"locked": {n: manifest[n]["sha256"][:12] for n in lists}}, step="lock")

        # descriptive statistics (no labels): computed after locking
        im = pd.read_parquet(ws / "images.parquet").set_index("image_id")
        conf = pd.read_parquet(ws / "scores" / "U_objects_ws.parquet", columns=["image_id", "p_max"])
        n_obj = conf[conf["p_max"] >= 0.5].groupby("image_id").size().reindex(ids).fillna(0)
        rows = []
        for name, sel in lists.items():
            rows.append({"list": name, "n_images": len(sel), "n_objects": int(n_obj.loc[sel].sum()), "objects_per_image": round(float(n_obj.loc[sel].mean()), 2),
                         "dark": round(float(im.loc[sel, "dark"].mean()), 4), "mean_s_cmt": round(float(sc.loc[sel, "s_cmt"].mean()), 4)})
        st = pd.DataFrame(rows)
        prev = out / "stats.csv"
        if prev.exists():
            st = pd.concat([pd.read_csv(prev), st]).drop_duplicates("list", keep="last")
        st.to_csv(prev, index=False, lineterminator="\n")
        run.log.info("stats:\n%s", st.to_string(index=False))
        run.main_metric = f"{len(lists)} lists locked at budget {B}"
    HP.progress(8, 8, f"done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
