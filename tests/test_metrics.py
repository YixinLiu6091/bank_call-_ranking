import numpy as np
import pytest

from bankcall.metrics import evaluate, lift_at_k, monthly_table, n_top, pr_auc, precision_at_k


def test_n_top_rounds_up_and_is_at_least_one():
    assert n_top(100) == 10 and n_top(101) == 11 and n_top(3) == 1
    with pytest.raises(ValueError):
        n_top(10, frac=0)


def test_perfect_and_worst_ranking():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0] * 2)
    assert precision_at_k(y, y.astype(float), 0.1) == 1.0
    assert precision_at_k(y, -y.astype(float), 0.1) == 0.0
    assert lift_at_k(y, y.astype(float), 0.1) == pytest.approx(1 / 0.2)
    assert pr_auc(y, y.astype(float)) == 1.0


def test_ties_broken_by_row_order():
    y = np.array([0, 1, 1, 1, 1, 1, 1, 1, 1, 1])
    score = np.ones(10)
    assert precision_at_k(y, score, 0.1) == 0.0  # first row wins the tie


def test_monthly_differs_from_global_when_base_rates_differ():
    # month A: base rate 50%, month B: base rate 0%. A score that only says "month A is better"
    # (constant within each month) looks good globally but has no within-month information.
    period = np.array(["A"] * 10 + ["B"] * 10)
    y = np.array([0, 1] * 5 + [0] * 10)
    score = np.array([1.0] * 10 + [0.0] * 10)
    res = evaluate(y, score, period, frac=0.1)
    assert res["global_lift"] == pytest.approx(2.0)  # top 2 = rows 0, 1 of month A
    t = monthly_table(y, score, period, frac=0.1)
    assert t.loc["A", "k"] == 1 and t.loc["B", "k"] == 1
    assert res["monthly_precision"] == 0.0  # ties broken by row order -> row 0 (y=0) in month A
    assert res["monthly_lift"] < res["global_lift"]


def test_evaluate_without_period_has_no_monthly_keys():
    y = np.array([0, 1] * 10)
    res = evaluate(y, np.arange(20.0))
    assert "monthly_precision" not in res and res["base_rate"] == 0.5
