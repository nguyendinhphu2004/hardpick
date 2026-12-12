"""The four MANDATORY unit tests of research/docs/references/tuan-04.md (before any real run), plus N-collapse checks."""
import numpy as np
from scipy.stats import spearmanr

from hardsel.data import ImageDets
from hardsel.scoring import cluster_boxes
from hardsel.scoring import build_tensors, s_cmt_clusters, score_image

from conftest import make_dets, random_image

BOX = [100, 100, 200, 220]


def _one_of_n(p, n=4):
    return [make_dets([BOX], [p], [2])] + [ImageDets.empty() for _ in range(n - 1)]


def _cluster_scores(dets):
    t = build_tensors(dets, cluster_boxes(dets, 0.55))
    return s_cmt_clusters(t, 0.55, 0.5)


# (i) identical members -> score 0
def test_identical_members_score_zero(rng):
    for _ in range(20):
        d = random_image(rng, n_members=1)[0]
        s = score_image([d, d, d, d])
        assert abs(s["s_cmt"]) < 1e-9
        assert abs(s["alt_a_vote"]) < 1e-9 and abs(s["alt_b_pairwise"]) < 1e-9


# (ii) permuting members does not change the score
def test_permutation_invariance(rng):
    for _ in range(20):
        dets = random_image(rng, n_members=4)
        base = score_image(dets)
        for perm in ([3, 2, 1, 0], [1, 0, 3, 2], [2, 3, 0, 1]):
            s = score_image([dets[i] for i in perm])
            for k in ("s_cmt", "s_cmt_jsd", "s_total", "alt_a_vote", "alt_c_missing"):
                assert abs(s[k] - base[k]) < 1e-6, k


# (iii) adding a copy of a member only shifts the ranking slightly
def test_duplicate_member_small_rank_shift(rng):
    imgs = [random_image(rng, n_members=3) for _ in range(200)]
    s3 = [score_image(d)["s_cmt"] for d in imgs]
    s4 = [score_image(d + [d[0]])["s_cmt"] for d in imgs]
    rho = spearmanr(s3, s4).statistic
    assert rho > 0.8, rho


# (iv) synthetic one-of-four object with p = 0.9 -> JSD = 0.453 nat (0.327 after / ln 4)
def test_one_of_four_jsd_value():
    s = _cluster_scores(_one_of_n(0.9))
    jsd_nat = s["jsd_n"][0] * np.log(4)
    assert abs(jsd_nat - 0.453) < 2e-3, jsd_nat
    assert abs(s["jsd_n"][0] - 0.327) < 2e-3
    # low-confidence "ghost" box is down-weighted
    s_low = _cluster_scores(_one_of_n(0.1))
    assert abs(s_low["jsd_n"][0] * np.log(4) - 0.036) < 2e-3


def test_agreeing_members_zero_epistemic():
    for p in (0.5, 0.9):
        dets = [make_dets([BOX], [p], [2]) for _ in range(4)]
        s = _cluster_scores(dets)
        assert s["jsd_n"][0] < 1e-9 and s["loc"][0] < 1e-9
        assert s["total"][0] > 0  # only aleatoric part remains


def test_n1_collapses_to_binary_entropy():
    s = _cluster_scores([make_dets([BOX], [0.7], [1])])
    hb = -(0.7 * np.log(0.7) + 0.3 * np.log(0.3))
    assert abs(s["s_total"][0] - hb / np.log(2)) < 1e-6  # scores are float32
    assert s["jsd_n"][0] == 0 and s["loc"][0] == 0


def test_label_disagreement_raises_score():
    same = score_image([make_dets([BOX], [0.9], [2]), make_dets([BOX], [0.9], [2])])
    diff = score_image([make_dets([BOX], [0.9], [2]), make_dets([BOX], [0.9], [3])])
    assert diff["s_cmt"] > same["s_cmt"] + 0.05


def test_empty_image_scores_zero():
    s = score_image([ImageDets.empty(), ImageDets.empty()])
    assert s["s_cmt"] == 0 and s["n_clusters"] == 0
