import numpy as np
import pytest

from bankcall.evaluate import budget_curve


def test_budget_curve_random_vs_perfect():
    rng = np.random.default_rng(0)
    period = np.repeat(["A", "B"], 100)
    y = rng.integers(0, 2, 200)
    perfect = budget_curve(y, y + 1e-9 * np.arange(200)[::-1], period, fracs=[0.1, 1.0])
    assert perfect.loc[0, "precision"] == 1.0 or y.mean() < 0.1
    assert perfect.loc[1, "gain"] == pytest.approx(1.0)      # calling everyone reaches every subscriber
    const = budget_curve(y, np.zeros(200), period, fracs=[0.3])
    assert const.loc[0, "lift"] == pytest.approx(1.0)         # an uninformative score = random calling


def test_budget_curve_gain_is_monotone():
    rng = np.random.default_rng(1)
    period = np.repeat(["A", "B", "C"], 50)
    y = rng.integers(0, 2, 150)
    c = budget_curve(y, y + rng.normal(0, 1, 150), period)
    assert (np.diff(c["gain"]) >= -1e-12).all() and c["gain"].iloc[-1] == pytest.approx(1.0)
