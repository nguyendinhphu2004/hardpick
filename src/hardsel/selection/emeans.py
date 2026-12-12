"""e-means (Meta FAIR, arXiv 2611.09501) from the vendored, unmodified Faiss `contrib/e_means` (third_party/faiss_e_means).

The package's own ``__init__`` imports the compiled ``faiss`` module (for the NumPy path). The PyTorch class ``Emeans``
does not need it, so the submodule is loaded under a bare namespace package instead (PLAN section 13).
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np

_PKG = "_vendored_faiss_e_means"
_DIR = Path(__file__).resolve().parents[3] / "third_party" / "faiss_e_means"


def _emeans_class():
    if _PKG not in sys.modules:
        if not (_DIR / "e_means_torch.py").exists():
            raise FileNotFoundError(f"vendored e-means not found in {_DIR}")
        pkg = types.ModuleType(_PKG)
        pkg.__path__ = [str(_DIR)]  # namespace-style package: __init__.py is never executed
        sys.modules[_PKG] = pkg
    from importlib import import_module

    return import_module(f"{_PKG}.e_means_torch").Emeans


def emeans(x: np.ndarray, k: int, seed: int = 0, spherical: bool = True, nepochs: float = 5):
    """Train e-means on CPU FP32 (library defaults otherwise), then assign every row to the final centroids.

    Returns (labels, centroids, d2) like ``kmeans``: d2 is the squared Euclidean distance of each row to its own centroid
    (with spherical=True and unit rows: 2 - 2 cos). Also returns the library's recipe dict for the run log."""
    import torch

    X = torch.as_tensor(np.ascontiguousarray(x, dtype=np.float32))
    Emeans = _emeans_class()
    em = Emeans(X.shape[1], k, nepochs=nepochs, seed=seed, spherical=spherical)
    em.train(X)
    C = torch.as_tensor(em.centroids).float().cpu()
    # final assignment to the final centroids (exact FP32, chunked), independent of the library's moving-pass labels
    lab = torch.empty(len(X), dtype=torch.long)
    d2 = torch.empty(len(X))
    csq = (C * C).sum(1)
    for s in range(0, len(X), 8192):
        D = (X[s:s + 8192] * X[s:s + 8192]).sum(1, keepdim=True) - 2 * X[s:s + 8192] @ C.T + csq[None]
        d2[s:s + 8192], lab[s:s + 8192] = D.min(1)
    return lab.numpy(), C.numpy(), d2.clamp_min(0).numpy(), dict(em.recipe or {})


__all__ = ["emeans"]
