import numpy as np
import pytest

from hardsel.data import ImageDets


def make_dets(boxes, scores, labels, probs=None) -> ImageDets:
    return ImageDets(np.asarray(boxes, np.float32).reshape(-1, 4), np.asarray(scores, np.float32),
                     np.asarray(labels, np.int64), None if probs is None else np.asarray(probs, np.float32))


def random_image(rng, n_obj=6, n_members=3, jitter=8.0, p_miss=0.25):
    """Synthetic image: shared objects seen by members with box jitter, score noise, misses."""
    centres = rng.uniform([50, 50], [1200, 650], size=(n_obj, 2))
    sizes = rng.uniform(20, 200, size=(n_obj, 2))
    gt = np.concatenate([centres - sizes / 2, centres + sizes / 2], axis=1)
    labels = rng.integers(0, 10, n_obj)
    out = []
    for _ in range(n_members):
        keep = rng.random(n_obj) > p_miss
        b = gt[keep] + rng.normal(0, jitter, size=(keep.sum(), 4))
        b[:, 2:] = np.maximum(b[:, 2:], b[:, :2] + 2)  # keep boxes valid (cache drops degenerate ones)
        s = np.clip(rng.uniform(0.3, 0.95, keep.sum()), 0.05, 0.99)
        lab = np.where(rng.random(keep.sum()) < 0.1, rng.integers(0, 10, keep.sum()), labels[keep])
        out.append(make_dets(b, s, lab))
    return out


@pytest.fixture
def rng():
    return np.random.default_rng(0)
