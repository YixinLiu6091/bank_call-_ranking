import numpy as np
import pytest

from bankcall.metrics import average_precision, evaluate, lift_at_k, monthly_table, n_top, precision_at_k


def test_n_top_rounds_up_and_is_at_least_one():
    assert n_top(100) == 10 and n_top(101) == 11 and n_top(3) == 1
    with pytest.raises(ValueError):
        n_top(10, frac=0)


def test_perfect_and_worst_ranking():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0] * 2)
    assert precision_at_k(y, y.astype(float), 0.1) == 1.0
    assert precision_at_k(y, -y.astype(float), 0.1) == 0.0
    assert lift_at_k(y, y.astype(float), 0.1) == pytest.approx(1 / 0.2)
    assert average_precision(y, y.astype(float)) == 1.0


def test_ties_use_expected_value_not_row_order():
    y = np.array([0, 1, 1, 1, 1, 1, 1, 1, 1, 1])
    assert precision_at_k(y, np.ones(10), 0.1) == pytest.approx(0.9)  # all tied -> base rate
    assert precision_at_k(y[::-1], np.ones(10), 0.1) == pytest.approx(0.9)
    # partial tie at the cut-off: one clear winner, then 3 tied for the second call
    score = np.array([5, 1, 1, 1, 0, 0, 0, 0, 0, 0], dtype=float)
    y2 = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    assert precision_at_k(y2, score, 0.2) == pytest.approx((1 + 1 / 3) / 2)


def test_monthly_differs_from_global_when_base_rates_differ():
    # month A: base rate 50%, month B: base rate 0%. A score that only says "month A is better"
    # (constant within each month) looks good globally but has no within-month information.
    period = np.array(["A"] * 10 + ["B"] * 10)
    y = np.array([0, 1] * 5 + [0] * 10)
    score = np.array([1.0] * 10 + [0.0] * 10)
    res = evaluate(y, score, period, frac=0.1)
    assert res["global_lift"] == pytest.approx(2.0)  # both calls go to month A (50% expected)
    t = monthly_table(y, score, period, frac=0.1)
    assert t.loc["A", "k"] == 1 and t.loc["B", "k"] == 1
    assert res["monthly_lift"] == pytest.approx(1.0)  # no gain over random calling within months


def test_evaluate_without_period_has_no_monthly_keys():
    y = np.array([0, 1] * 10)
    res = evaluate(y, np.arange(20.0))
    assert "monthly_precision" not in res and res["base_rate"] == 0.5


def test_bootstrap_ci_contains_point_estimate_and_is_reproducible():
    from bankcall.metrics import bootstrap_ci

    rng = np.random.default_rng(1)
    period = np.repeat(["A", "B"], 200)
    y = rng.integers(0, 2, 400)
    score = y + rng.normal(0, 1, 400)
    point = evaluate(y, score, period)
    ci = bootstrap_ci(y, score, period, n_boot=100)
    lo, hi = ci["monthly_precision"]
    assert lo <= point["monthly_precision"] <= hi
    assert ci == bootstrap_ci(y, score, period, n_boot=100)


def test_paired_bootstrap_detects_clear_difference_and_not_identical_models():
    from bankcall.metrics import paired_bootstrap

    rng = np.random.default_rng(2)
    period = np.repeat(["A", "B", "C"], 300)
    y = rng.integers(0, 2, 900)
    good = y + rng.normal(0, 0.5, 900)
    noise = rng.normal(0, 1, 900)
    res = paired_bootstrap(y, good, noise, period, n_boot=300)
    assert res["diff"] > 0 and res["lo"] > 0 and res["p_value"] < 0.05
    assert res["p_value"] >= 2 / (300 + 1)  # finite-sample correction: never 0
    same = paired_bootstrap(y, good, good, period, n_boot=100)
    assert same["diff"] == 0 and same["lo"] == 0 and same["hi"] == 0


def test_fast_bootstrap_metrics_match_evaluate():
    from bankcall.metrics import _fast_metrics

    rng = np.random.default_rng(3)
    period = np.repeat(["A", "B"], 150)
    y = rng.integers(0, 2, 300).astype(float)
    s = rng.normal(size=300)
    groups = [np.flatnonzero(period == p) for p in ["A", "B"]]
    fast, full = _fast_metrics(y, s, groups, 0.1), evaluate(y, s, period)
    for m in ("monthly_precision", "global_precision", "ap"):
        assert fast[m] == pytest.approx(full[m])


def test_holm_adjust():
    from bankcall.metrics import holm_adjust

    adj = holm_adjust([0.01, 0.04, 0.03, 0.2])
    # sorted p: 0.01*4=0.04, 0.03*3=0.09, 0.04*2=0.08 -> monotone 0.09, 0.2*1=0.2
    assert np.allclose(adj, [0.04, 0.09, 0.09, 0.2])
    assert np.all(adj >= np.array([0.01, 0.04, 0.03, 0.2]))


def test_bootstrap_ci_includes_lifts():
    from bankcall.metrics import bootstrap_ci

    rng = np.random.default_rng(4)
    period = np.repeat(["A", "B"], 200)
    y = rng.integers(0, 2, 400)
    score = y + rng.normal(0, 1, 400)
    point = evaluate(y, score, period)
    ci = bootstrap_ci(y, score, period, n_boot=200)
    for m in ("monthly_lift", "global_lift"):
        assert ci[m][0] <= point[m] <= ci[m][1]


def test_format_p_never_prints_zero():
    from bankcall.metrics import format_p

    assert format_p(2 / 2001, 2000) == "<0.001"  # resolution of 2,000 resamples
    assert format_p(0.0565) == "0.057" or format_p(0.0565) == "0.056"
    assert "0.000" not in format_p(0.0004, 2000)
