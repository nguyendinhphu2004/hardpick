"""v2 selection + label-free score alignment."""
import numpy as np
import pandas as pd
import pytest

from hardsel.scoring.count_match import CountMatcher
from hardsel.selection import dedup_greedy, dup_neighbours, select_cluster_best, select_random, select_top


def test_count_matching_equalises_box_counts():
    rng = np.random.default_rng(0)
    few = rng.beta(5, 2, 2000)            # 2 boxes / image, high scores
    many = rng.beta(1, 6, 20000)          # 20 boxes / image, low scores
    cm = CountMatcher.fit({"a": few, "b": many}, {"a": 1000, "b": 1000})
    fa, fb = cm.apply("a", few), cm.apply("b", many)
    g, ref = np.asarray(cm.grid), np.asarray(cm.ref)
    # equal counts wherever the reference asks for no more boxes than the sparse member can emit (2 / image)
    for t in g[(ref < 1.9) & (ref > 0.05)][::50]:
        na, nb = (fa >= t).sum() / 1000, (fb >= t).sum() / 1000
        assert abs(na - nb) <= 0.03 * max(na, nb) + 0.02, (t, na, nb)
    # monotone inside a member
    o = np.argsort(few)
    assert np.all(np.diff(fa[o]) >= -1e-6)


def test_dedup_greedy_skips_near_duplicates():
    nb = dup_neighbours(pd.DataFrame({"image_a": ["a"], "image_b": ["b"], "hamming": [3]}))
    assert dedup_greedy(["a", "b", "c", "d"], 3, nb) == ["a", "c", "d"]
    with pytest.raises(ValueError):
        dedup_greedy(["a", "b"], 2, nb)


def test_select_top_and_random_deterministic():
    s = pd.Series({"x": 0.1, "y": 0.9, "z": 0.5, "w": 0.9})
    assert select_top(s, 2) == ["w", "y"]  # tie broken by id
    ids = [f"i{k}" for k in range(100)]
    assert select_random(ids, 10, 1) == select_random(ids, 10, 1)
    assert select_random(ids, 10, 1) != select_random(ids, 10, 2)


def test_cluster_best_takes_one_per_cluster_first():
    cand = ["a", "b", "c", "d"]
    s = pd.Series({"a": 0.9, "b": 0.8, "c": 0.7, "d": 0.1})
    lab = np.array([0, 0, 1, 1])
    assert select_cluster_best(cand, lab, s, 2) == ["a", "c"]


def test_kmeans_top_div_runs():
    torch = pytest.importorskip("torch")  # noqa: F841
    from hardsel.selection import kmeans, select_top_div

    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(0, 0.05, (50, 8)), rng.normal(1, 0.05, (50, 8))]).astype(np.float32)
    lab, _, _ = kmeans(x, 2, seed=0)
    assert len(set(lab[:50])) == 1 and len(set(lab[50:])) == 1 and lab[0] != lab[50]
    ids = [f"i{k:03d}" for k in range(100)]
    s = pd.Series(np.r_[np.linspace(1, 0.9, 50), np.linspace(0.5, 0.4, 50)], index=ids)
    sel = select_top_div(s, x, ids, 2, factor=50)
    assert sel == ["i000", "i050"]  # best of each cluster, not the two top scores of cluster 0
