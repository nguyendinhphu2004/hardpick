"""A workspace is everything the webapp reads for one project: images, splits, committee outputs, locked lists, results.

Two layouts exist:
  bdd      the v2 experiment itself (data/, outputs/, research/analysis/tables), read in place and never written;
  project  a folder under workspaces/<id>/ created for a user's own image folder (docs/WEBAPP_PLAN.md, section 3).

All readers are cached per workspace instance, so two projects can never see each other's data.
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import pyarrow.dataset as pads

_UID = itertools.count(1)
MEMBER_IDS = ("c1_frcnn", "c2_yolox", "c3_dfine")


class NoData(Exception):
    """The project has no usable data behind this view yet (a stage has not run)."""


class Workspace:
    def __init__(self, kind: str, root: Path, **paths: Path):
        self.kind, self.root = kind, Path(root)
        self.splits_dir: Path = paths["splits_dir"]
        self.images_file: Path = paths["images_file"]
        self.scores_file: Path = paths["scores_file"]
        self.objects_file: Path = paths["objects_file"]
        self.count_matching_file: Path = paths["count_matching_file"]
        self.selections_dir: Path = paths["selections_dir"]
        self.tables_dir: Path = paths["tables_dir"]
        self.cache_dir: Path = paths["cache_dir"]
        self.cache_name: str = paths.get("cache_name", "U_orig.parquet")  # type: ignore[assignment]
        self.runs_dir: Path = paths["runs_dir"]
        self.near_dup_file: Path = paths["near_dup_file"]
        self.boxes_file: Path = paths["boxes_file"]
        self.image_root: Path | None = paths.get("image_root")
        self._memo: dict = {}
        self.uid = next(_UID)  # a new instance (e.g. after a re-ingest) never shares cache keys with an older one

    # ------------------------------------------------------------------ constructors
    @classmethod
    def bdd(cls, repo: Path) -> "Workspace":
        """The BDD100K experiment, as laid out under research/ in the repository (its data and outputs are not in git)."""
        r = Path(repo) / "research"
        return cls("bdd", r, splits_dir=r / "data" / "splits", images_file=r / "data" / "processed" / "images.parquet",
                   scores_file=r / "outputs" / "scores" / "U_scores_q3.parquet", objects_file=r / "outputs" / "scores" / "U_objects_q3.parquet",
                   count_matching_file=r / "outputs" / "scores" / "count_matching_q3.json", selections_dir=r / "data" / "splits" / "selections",
                   tables_dir=r / "analysis" / "tables", cache_dir=r / "outputs" / "cache", cache_name="U_orig_q2.parquet",
                   runs_dir=r / "outputs" / "runs", near_dup_file=r / "data" / "processed" / "near_duplicates.parquet",
                   boxes_file=r / "data" / "processed" / "boxes.parquet", image_root=r / "data" / "raw" / "bdd100k" / "images" / "100k")

    @classmethod
    def project(cls, folder: Path) -> "Workspace":
        """A workspace folder written by the pipeline stages (layout in docs/WEBAPP_PLAN.md, section 3)."""
        d = Path(folder)
        return cls("project", d, splits_dir=d / "splits", images_file=d / "images.parquet", scores_file=d / "scores" / "U_scores_ws.parquet",
                   objects_file=d / "scores" / "U_objects_ws.parquet", count_matching_file=d / "scores" / "count_matching_ws.json",
                   selections_dir=d / "selections", tables_dir=d / "tables", cache_dir=d / "cache", cache_name="U_orig_ws.parquet",
                   runs_dir=d / "runs", near_dup_file=d / "near_duplicates.parquet", boxes_file=d / "gt" / "boxes.parquet", image_root=None)

    # ------------------------------------------------------------------ helpers
    def _need(self, f: Path, what: str) -> Path:
        if not f.exists():
            raise NoData(f"{what} not available yet ({f.name})")
        return f

    def _cached(self, key, make: Callable):
        if key not in self._memo:
            self._memo[key] = make()
        return self._memo[key]

    @staticmethod
    def read_ids(path: Path) -> list[str]:
        return [x for x in path.read_text(encoding="utf-8").split() if x]

    # ------------------------------------------------------------------ inputs
    def splits(self) -> dict[str, list[str]]:
        def make():
            out = {}
            for k in ("U", "V", "T"):
                f = self.splits_dir / f"{k}.txt"
                if k == "U":
                    self._need(f, "image split")
                out[k] = self.read_ids(f) if f.exists() else []
            return out
        return self._cached("splits", make)

    def images(self) -> pd.DataFrame:
        return self._cached("images", lambda: pd.read_parquet(self._need(self.images_file, "image table")).set_index("image_id"))

    def image_file(self, image_id: str) -> Path:
        """File of an image. Only ids present in the image table resolve, which is what stops path tricks."""
        row = self.images().loc[image_id]
        if self.kind == "bdd":
            return self.image_root / row["file"]  # type: ignore[operator]
        return Path(row["path"])

    def info(self) -> dict:
        """What ingest recorded (project.json): source folder, counts, parameters, split hashes."""
        f = self.root / "project.json"
        return json.loads(self._need(f, "ingest summary").read_text(encoding="utf-8")) if self.kind == "project" else {}

    def near_duplicates(self) -> pd.DataFrame:
        return self._cached("nd", lambda: pd.read_parquet(self._need(self.near_dup_file, "near-duplicate table")))

    def boxes(self) -> pd.DataFrame:
        """Ground-truth boxes. Only descriptive pages may call this, never a selection stage (leak guard)."""
        return self._cached("boxes", lambda: pd.read_parquet(self._need(self.boxes_file, "ground-truth boxes")))

    # ------------------------------------------------------------------ committee outputs
    def scores(self) -> pd.DataFrame:
        return self._cached("scores", lambda: pd.read_parquet(self._need(self.scores_file, "committee scores")))

    def objects(self) -> pd.DataFrame:
        def make():
            o = pd.read_parquet(self._need(self.objects_file, "committee objects"))
            return o[o.p_max >= 0.5].sort_values(["image_id", "u"], ascending=[True, False]).reset_index(drop=True)
        return self._cached("objects", make)

    def object_index(self) -> dict[str, tuple[int, int]]:
        def make():
            ids = self.objects().image_id.to_numpy()
            if not len(ids):  # the committee found no object in the pool
                return {}
            first = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1]
            last = np.r_[first[1:], len(ids)]
            return {ids[a]: (int(a), int(b)) for a, b in zip(first, last)}
        return self._cached("object_index", make)

    def count_matching(self) -> dict:
        return self._cached("cm", lambda: json.loads(self._need(self.count_matching_file, "count matching").read_text()))

    def member_preds(self, ids: list[str]) -> dict[str, dict[str, pd.DataFrame]]:
        """Boxes of the 3 members for the given images (original view), read lazily from the prediction cache."""
        pred: dict = self._cached("pred", dict)
        need = [i for i in ids if i not in pred]
        if need:
            for m in MEMBER_IDS:
                ds = pads.dataset(self._need(self.cache_dir / m / self.cache_name, f"{m} predictions"))
                df = ds.to_table(columns=["image_id", "x1", "y1", "x2", "y2", "score", "label"],
                                 filter=pads.field("image_id").isin(need)).to_pandas()
                for iid, g in df.groupby("image_id"):
                    pred.setdefault(iid, {})[m] = g
            for i in need:
                pred.setdefault(i, {})
        return {i: pred[i] for i in ids}

    # ------------------------------------------------------------------ locked lists
    def stats(self) -> pd.DataFrame:
        return self._cached("stats", lambda: pd.read_csv(self._need(self.selections_dir / "stats.csv", "list statistics")).set_index("list"))

    def manifest(self) -> dict:
        return self._cached("manifest", lambda: json.loads(self._need(self.selections_dir / "manifest.json", "locked lists").read_text())["lists"])

    def selection(self, list_name: str) -> list[str]:
        return self._cached(("sel", list_name), lambda: self.read_ids(self._need(self.selections_dir / f"{list_name}.txt", f"list {list_name}")))

    # ------------------------------------------------------------------ results
    def table(self, name: str) -> pd.DataFrame:
        """A results table (csv). Empty frame when the table does not exist."""
        f = self.tables_dir / name
        return pd.read_csv(f) if f.exists() else pd.DataFrame()

    def table_exists(self, name: str) -> bool:
        return (self.tables_dir / name).exists()

    def gpu_hours(self) -> float:
        def make():
            tot = 0.0
            for d in self.runs_dir.glob("*"):
                s = d / "summary.json"
                if s.exists() and any(k in d.name for k in ("_train_", "_predict_", "_embed", "_score", "_select_")):
                    try:
                        tot += float(json.loads(s.read_text(encoding="utf-8")).get("duration_s") or 0)
                    except (ValueError, OSError):
                        pass
            return round(tot / 3600, 1)
        return self._cached("gpu_hours", make)

    def member_hours(self) -> dict[str, float]:
        out = {m: 0.0 for m in MEMBER_IDS}
        pattern = "*_predict_c*-U-*-q2" if self.kind == "bdd" else "*_predict_c*"
        for d in self.runs_dir.glob(pattern):
            s = d / "summary.json"
            for m in out:
                if f"_predict_{m}-" in d.name and s.exists():
                    out[m] += float(json.loads(s.read_text(encoding="utf-8")).get("duration_s") or 0) / 3600
        return out
