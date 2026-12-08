"""Per-member calibration on V (pipeline step 5): p = sigmoid((logit(s) + b) / T), fit by NLL.

Binary target of each detection: matched to a same-class GT at IoU >= 0.5 (greedy by score).
The fitted (T, b) and the F1-optimal threshold tau are stored as JSON in
outputs/calibration/<seed>/<member>.json and applied to every cached score before clustering.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from ..data.predictions import ImageDets

_EPS = 1e-6


def _logit(s: np.ndarray) -> np.ndarray:
    s = np.clip(s.astype(np.float64), _EPS, 1 - _EPS)
    return np.log(s) - np.log1p(-s)


@dataclass
class Calibrator:
    T: float = 1.0
    b: float = 0.0
    tau: float = 0.5      # F1-optimal threshold on CALIBRATED scores (hard votes, E2b)
    nll_before: float | None = None
    nll_after: float | None = None
    n: int = 0

    def __call__(self, s: np.ndarray) -> np.ndarray:
        z = (_logit(s) + self.b) / self.T
        return (1.0 / (1.0 + np.exp(-z))).astype(np.float32)

    def apply(self, d: ImageDets) -> ImageDets:
        return ImageDets(d.boxes, self(d.scores), d.labels, d.probs)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @staticmethod
    def load(path: str | Path) -> "Calibrator":
        return Calibrator(**json.loads(Path(path).read_text(encoding="utf-8")))


def _nll(params, z, y):
    T, b = params
    t = (z + b) / T
    # log(1 + exp(-t)) for y=1, log(1 + exp(t)) for y=0, numerically stable
    return float(np.mean(np.logaddexp(0, -t) * y + np.logaddexp(0, t) * (1 - y)))


def fit_temperature(scores: np.ndarray, is_tp: np.ndarray) -> Calibrator:
    z = _logit(np.asarray(scores))
    y = np.asarray(is_tp, np.float64)
    before = _nll((1.0, 0.0), z, y)
    res = minimize(_nll, x0=np.array([1.0, 0.0]), args=(z, y), method="L-BFGS-B",
                   bounds=[(0.05, 20.0), (-10.0, 10.0)])
    T, b = map(float, res.x)
    return Calibrator(T=T, b=b, nll_before=before, nll_after=float(res.fun), n=int(len(y)))
