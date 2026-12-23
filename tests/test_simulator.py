"""Marketing budget simulator: checks against the saved evaluation results."""

import math

import numpy as np
import pytest

from dashboard import simulator as sim
from dashboard.data_loader import read_dash, read_result, holdout_size

CURVES = read_result("eval_curves.csv")
N_TEST, TOTAL_POS = holdout_size(read_result("eval_unified.csv"))
MODELS = ["logreg", "gbdt", "mlp", "ft"]
SETS = ["A_base", "A_no_month", "B_lag1", "C_uci_macro", "D_macro_only"]


def run(model, fs="A_base", budget=10, value=100.0, cost=5.0):
    return sim.simulate(CURVES, model, fs, budget, value, cost, N_TEST, TOTAL_POS)


def test_budget_range_is_1_to_100():
    assert sim.BUDGETS == list(range(1, 101))
    for b in (0, 101, -5):
        with pytest.raises(ValueError):
            run("mlp", budget=b)
    assert run("mlp", budget=1).calls >= 1 and run("mlp", budget=100).calls == N_TEST


def test_ten_percent_budget_is_211_calls():
    assert N_TEST == 2058 and TOTAL_POS == 1073
    for m in [*MODELS, "random"]:
        assert run(m).calls == 211


def test_default_mlp_finds_170_subscribers_and_net_value():
    d = sim.DEFAULTS
    o = sim.simulate(CURVES, d["model"], d["feature_set"], d["budget"], d["value"], d["cost"], N_TEST, TOTAL_POS)
    assert o.subscribers == pytest.approx(170)
    assert o.net == pytest.approx(15_945)
    assert o.gross == pytest.approx(17_000) and o.cost == pytest.approx(1_055)


def test_default_table_all_models():
    t = sim.compare_all(CURVES, "A_base", 10, 100.0, 5.0, N_TEST, TOTAL_POS).set_index("model")
    expected = {"random": (110.063, 9_951.30), "logreg": (160, 14_945), "gbdt": (162, 15_145),
                "mlp": (170, 15_945), "ft": (167, 15_645)}
    for m, (subs, net) in expected.items():
        assert t.loc[m, "calls"] == 211
        assert t.loc[m, "subscribers"] == pytest.approx(subs, abs=1e-3)
        assert t.loc[m, "net"] == pytest.approx(net, abs=0.01)


def test_random_uses_same_monthly_budget():
    """Random calls = sum over test months of ceil(budget x customers of the month), same as every model."""
    months = read_dash("monthly_precision.csv").query("model == 'mlp' and feature_set == 'A_base'")
    for b in (1, 5, 10, 33, 50, 100):
        expected = int(sum(max(1, math.ceil(b / 100 * n - 1e-9)) for n in months["n"]))
        r = run("random", budget=b)
        assert r.calls == expected
        assert all(run(m, budget=b).calls == expected for m in MODELS)
        # random precision equals the call-weighted base rate of the months
        k = [max(1, math.ceil(b / 100 * n - 1e-9)) for n in months["n"]]
        assert r.precision == pytest.approx(np.dot(k, months["base_rate"]) / sum(k), abs=1e-6)
        assert r.lift == pytest.approx(1.0)


def test_full_budget_reaches_everyone():
    for fs in SETS:
        for m in MODELS:
            o = run(m, fs, budget=100)
            assert o.coverage == pytest.approx(1.0)
            assert o.lift == pytest.approx(1.0)
            assert o.subscribers == pytest.approx(TOTAL_POS)


def test_matches_saved_business_results():
    biz = read_result("eval_business.csv")
    for _, row in biz.iterrows():
        o = run(row["model"], row["feature_set"], int(round(row["budget"] * 100)))
        assert o.calls == row["calls"]
        assert o.subscribers == pytest.approx(row["subscribers"], abs=1e-6)
        assert o.subscribers - run("random", budget=int(round(row["budget"] * 100))).subscribers == pytest.approx(
            row["vs_random"], abs=1e-6)


def test_matches_saved_cost_benefit_scenarios():
    cb = read_result("eval_cost_benefit.csv")
    for _, row in cb.iterrows():
        for m in [*MODELS, "random"]:
            assert run(m, value=row["V"], cost=row["C"]).net == pytest.approx(row[m], abs=1e-6)


def test_ten_percent_precision_matches_unified_monthly_precision():
    u = read_result("eval_unified.csv")
    for _, row in u.iterrows():
        assert run(row["model"], row["feature_set"]).precision == pytest.approx(row["monthly_precision"], abs=1e-9)


def test_sweep_is_monotone_in_calls():
    sw = sim.sweep(CURVES, "mlp", "A_base", 100.0, 5.0, N_TEST, TOTAL_POS)
    assert len(sw) == 100 and sw["calls"].is_monotonic_increasing and sw["coverage"].is_monotonic_increasing
