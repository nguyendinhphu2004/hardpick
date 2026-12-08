"""Label-free score alignment across committee members (v2, preregistration section 2: "quantile matching on U").

Problem: COCO-pretrained members differ a lot in how many boxes they emit and at which scores (Q1 on V:
YOLOX 19 boxes/image, D-FINE 170 at the same floor 0.05), so raw scores are not comparable and the member with
many low-score boxes would dominate the disagreement.

Concrete form used here ("count matching" = quantile matching of the per-image box-count curves):
    N_m(s)   = average number of boxes per image of member m with score >= s   (on U, no labels)
    N_ref(s) = mean over members of N_m(s)
    match_m(s) = N_ref^{-1}( N_m(s) )
After matching, at every threshold t every member emits the same average number of boxes per image as the
reference, so one common floor / threshold means the same thing for all members. The map is monotone, so the
ranking of boxes inside a member is unchanged.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

GRID = np.linspace(0.0, 1.0, 2001)


def count_curve(scores: np.ndarray, n_images: int, grid: np.ndarray = GRID) -> np.ndarray:
    """N(s) on the grid: mean number of boxes per image with score >= s (non-increasing in s)."""
    s = np.sort(np.asarray(scores, np.float64))
    return (len(s) - np.searchsorted(s, grid, side="left")) / max(n_images, 1)


@dataclass
class CountMatcher:
    grid: list = field(default_factory=lambda: GRID.tolist())
    ref: list = field(default_factory=list)                  # N_ref on the grid
    curves: dict = field(default_factory=dict)               # member -> N_m on the grid

    @staticmethod
    def fit(scores: dict[str, np.ndarray], n_images: dict[str, int]) -> "CountMatcher":
        curves = {m: count_curve(s, n_images[m]) for m, s in scores.items()}
        ref = np.mean(np.stack(list(curves.values())), 0)
        return CountMatcher(GRID.tolist(), ref.tolist(), {m: c.tolist() for m, c in curves.items()})

    def apply(self, member: str, scores: np.ndarray) -> np.ndarray:
        g = np.asarray(self.grid)
        n_m = np.interp(np.asarray(scores, np.float64), g, np.asarray(self.curves[member]))
        # invert the non-increasing N_ref: interpolate s as a function of N (reverse to increasing N)
        ref = np.asarray(self.ref)
        return np.interp(n_m, ref[::-1], g[::-1]).astype(np.float32)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps({"grid": self.grid, "ref": self.ref, "curves": self.curves}),
                              encoding="utf-8")

    @staticmethod
    def load(path: str | Path) -> "CountMatcher":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return CountMatcher(d["grid"], d["ref"], d["curves"])

    def summary(self, thresholds=(0.05, 0.1, 0.3, 0.5, 0.7)) -> dict:
        g = np.asarray(self.grid)
        out = {"ref": {t: round(float(np.interp(t, g, self.ref)), 2) for t in thresholds}}
        for m, c in self.curves.items():
            out[m] = {t: round(float(np.interp(t, g, c)), 2) for t in thresholds}
        return out


__all__ = ["CountMatcher", "count_curve"]
