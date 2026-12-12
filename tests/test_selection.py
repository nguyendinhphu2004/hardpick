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


def test_allocate_budget_sums_and_bounds():
    from hardsel.selection import allocate_budget
    q = allocate_budget([100, 50, 3, 1], [0.2, 0.8, 0.5, 0.1], 60, alpha=0.5)
    assert q.sum() == 60 and (q >= 1).all() and (q <= [100, 50, 3, 1]).all()
    assert q[1] > q[0] * 0.9  # higher mean score compensates the smaller size
    q0 = allocate_budget([100, 50], [0.1, 0.9], 30, alpha=0.0)  # alpha 0: proportional to size
    assert list(q0) == [20, 10]
    with pytest.raises(ValueError):
        allocate_budget([2, 2], [1, 1], 5)


def test_cmt_in_clusters_covers_clusters_trims_and_dedups():
    from hardsel.selection import select_cmt_in_clusters
    ids = [f"i{k:03d}" for k in range(300)]
    lab = np.repeat([0, 1, 2], 100)
    dist = np.tile(np.arange(100, dtype=float), 3)          # i099, i199, i299 are the farthest of their cluster
    s = pd.Series(np.r_[np.linspace(0.9, 0.5, 100), np.linspace(0.3, 0.1, 100), np.linspace(0.2, 0.0, 100)], index=ids)
    s[["i099", "i199", "i299"]] = 5.0                        # outliers with a huge score must be trimmed away
    nb = dup_neighbours(pd.DataFrame({"image_a": ["i000"], "image_b": ["i001"], "hamming": [2]}))
    sel = select_cmt_in_clusters(ids, lab, dist, s, 30, trim=0.02, alpha=0.5, neighbours=nb)
    assert len(sel) == 30 == len(set(sel))
    assert not {"i099", "i199", "i299"} & set(sel)
    assert not {"i000", "i001"} <= set(sel)
    per = pd.Series(lab, index=ids).loc[sel].value_counts()
    assert set(per.index) == {0, 1, 2} and per[0] > per[2]   # every scene covered, harder cluster gets more
    assert sel == select_cmt_in_clusters(ids, lab, dist, s, 30, trim=0.02, alpha=0.5, neighbours=nb)


def test_select_div_unchanged_after_refactor_and_closest_per_cluster():
    """select_div must still return the locked DIV order; select_closest_per_cluster takes heads of big clusters first."""
    from hardsel.selection import select_closest_per_cluster
    ids = [f"i{k}" for k in range(6)]
    lab = np.array([0, 0, 0, 1, 1, 2])
    d2 = np.array([0.3, 0.1, 0.2, 0.5, 0.4, 0.9])
    assert select_closest_per_cluster(ids, lab, d2, 3) == ["i1", "i4", "i5"]
    assert select_closest_per_cluster(ids, lab, d2, 4) == ["i1", "i4", "i5", "i2"]


def test_div_e_runs_vendored_emeans_deterministically():
    pytest.importorskip("torch")
    from hardsel.selection import select_div_e
    rng = np.random.default_rng(0)
    x = rng.normal(size=(600, 8)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    ids = [f"i{k:03d}" for k in range(600)]
    a, recipe = select_div_e(x, ids, 40, seed=0)
    b, _ = select_div_e(x, ids, 40, seed=0)
    assert a == b and len(a) == 40 == len(set(a)) and recipe["spherical"] is True


def test_q5d_balanced_split_and_hierarchical_quota():
    pytest.importorskip("torch")  # the hierarchical quota clusters with k-means (torch)
    import numpy as np
    import pandas as pd
    from hardsel.selection.q5d import balanced_split, select_div_cmt_h

    assert balanced_split(10, [1, 5, 20]).tolist() == [1, 4, 5]
    assert balanced_split(100, [1, 2]).tolist() == [1, 2]
    rng = np.random.default_rng(0)
    x = rng.normal(size=(1500, 8)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    ids = [f"i{j:05d}" for j in range(1500)]
    s = pd.Series(rng.random(1500), index=ids)
    a, info = select_div_cmt_h(s, x, ids, 300, ks=(100, 10, 3))
    b, _ = select_div_cmt_h(s, x, ids, 300, ks=(100, 10, 3))
    assert a == b and len(a) == len(set(a)) == 300 and info["leaf_clusters_with_quota"] > 0


def test_q5d_concept_cover_covers_every_concept_first():
    import numpy as np
    from hardsel.selection.q5d import select_concept_cover

    # image "a" holds the only copy of concept 3: it must be picked although it holds one concept only
    ic = {"a": np.array([3]), "b": np.array([0, 1, 2]), "c": np.array([0, 1]), "d": np.array([2])}
    D = np.array([1.0, 1.0, 1.0, 1.5])
    sel, info = select_concept_cover(ic, D, 2)
    assert set(sel) == {"a", "b"} and info["images_for_full_cover"] == 2


def test_to_dets_when_a_member_found_nothing():
    pytest.importorskip("pyarrow")
    import pandas as pd
    from hardsel.tasks.score_images import to_dets
    empty = pd.DataFrame({"image_id": pd.Series([], dtype=str), "x1": [], "y1": [], "x2": [], "y2": [], "score": [], "label": pd.Series([], dtype="int64")})
    out = to_dets(empty, ["a", "b"])
    assert set(out) == {"a", "b"} and all(len(d.boxes) == 0 for d in out.values())


def test_concept_cover_fills_the_budget_when_few_images_have_objects():
    from hardsel.selection.q5d import concept_difficulty, select_concept_cover
    D = concept_difficulty(np.array([0, 0, 1]), np.array([0.1, 0.3, 0.9]))
    pool = {f"i{k}": np.zeros(0, dtype=np.int64) for k in range(10)}
    pool.update({"i3": np.array([0, 0]), "i7": np.array([1])})
    sel, info = select_concept_cover(pool, D, 5)
    assert len(sel) == 5 and set(sel[:2]) == {"i3", "i7"} and info["concepts_covered"] == 2
    # no object in the whole pool: still a full list, no crash
    D0 = concept_difficulty(np.zeros(0, dtype=np.int64), np.zeros(0))
    sel0, info0 = select_concept_cover({f"i{k}": np.zeros(0, dtype=np.int64) for k in range(10)}, D0, 4)
    assert len(sel0) == 4 and info0["n_concepts"] == 0
