import numpy as np
import pandas as pd

from hardsel.scoring import fit_temperature
from hardsel.evaluation import (auroc, f1_optimal_threshold, holm, lift_at_k, match_image,
                                normalized_lift, ranking_report, shapley, leave_one_out)
from hardsel.evaluation import choose_h_ref, committee_wrong

from conftest import make_dets


def test_lift_oracle_and_random(rng):
    hard = rng.random(20000) < 0.1
    assert abs(lift_at_k(hard.astype(float), hard, 1000) - 1 / hard.mean()) < 1e-9
    assert abs(normalized_lift(hard.astype(float), hard, 1000) - 1.0) < 1e-9
    lifts = [lift_at_k(rng.random(20000), hard, 2000, seed=s) for s in range(20)]
    assert abs(np.mean(lifts) - 1.0) < 0.1
    assert abs(auroc(rng.random(20000), hard) - 0.5) < 0.03


def test_ties_are_not_broken_by_order():
    hard = np.array([True] * 50 + [False] * 950)
    const = np.zeros(1000)
    assert lift_at_k(const, hard, 100) < 3  # would be 20 if ties kept input order


def test_ranking_report_keys(rng):
    hard = rng.random(5000) < 0.15
    rep = ranking_report(rng.random(5000), hard, [100, 500], relevance=hard.astype(float))
    assert {"auroc", "lift@100", "nlift@500", "ndcg@500", "random_precision@100"} <= rep.keys()


def test_holm_monotone():
    adj = holm({"a": 0.01, "b": 0.02, "c": 0.03})
    assert adj == {"a": 0.03, "b": 0.04, "c": 0.04}


def test_matching_and_fn():
    gt_b = np.array([[0, 0, 100, 100], [200, 200, 300, 300]], np.float32)
    gt_l = np.array([2, 0])
    pred = make_dets([[2, 2, 101, 99], [200, 200, 300, 300]], [0.9, 0.8], [2, 1])  # 2nd wrong class
    r = match_image(pred, gt_b, gt_l)
    assert r.n_fn == 1 and r.n_fp == 1 and r.pred_tp.tolist() == [True, False]


def test_f1_threshold():
    s = np.array([0.9, 0.8, 0.7, 0.2])
    tp = np.array([True, True, False, False])
    tau, f1 = f1_optimal_threshold(s, tp, n_gt=2)
    assert tau == 0.8 and abs(f1 - 1.0) < 1e-9


def test_temperature_reduces_nll(rng):
    true_p = rng.uniform(0.05, 0.95, 5000)
    y = rng.random(5000) < true_p
    over = 1 / (1 + np.exp(-3 * np.log(true_p / (1 - true_p))))  # overconfident scores
    cal = fit_temperature(over, y)
    assert cal.nll_after < cal.nll_before and 2.0 < cal.T < 4.0


def test_committee_wrong_and_h_ref():
    fn = {"A": pd.Series([0, 1, 2, 0]), "B": pd.Series([0, 0, 3, 1])}
    w = committee_wrong(fn)
    assert w["W"].tolist() == [0, 1, 2, 1]
    assert w["H_all"].tolist() == [False, False, True, False]
    lab, rule, p = choose_h_ref(pd.Series([0] * 90 + [1] * 5 + [2] * 5))
    assert rule == ">=1FN" and abs(p - 0.10) < 1e-9


def test_shapley_additive_game():
    vals = {"a": 1.0, "b": 2.0, "c": 3.0}
    v = lambda s: sum(vals[m] for m in s)  # noqa: E731
    assert shapley(list(vals), v) == vals
    assert leave_one_out(list(vals), v) == vals
