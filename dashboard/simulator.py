"""Marketing budget simulator: pure functions over the saved budget curves (`eval_curves.csv`).

The curves were computed by `bankcall-evaluate` with the experiment's rule: each test month the top
ceil(budget x customers of the month) customers are called, ranked within the month; random ranking uses
exactly the same per-month calls. Ties at a cut-off count as expected hits. This module only reads them.

    gross value = expected subscribers x value per subscriber
    calling cost = number of calls x cost per call
    net value    = gross value - calling cost
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd

BUDGETS = list(range(1, 101))  # monthly calling budget, % of each month's customers
DEFAULTS = {"model": "mlp", "feature_set": "A_base", "budget": 10, "value": 100.0, "cost": 5.0}


@dataclass(frozen=True)
class Outcome:
    model: str
    feature_set: str
    budget: int
    calls: int
    subscribers: float
    precision: float
    lift: float
    coverage: float
    cost: float
    gross: float
    net: float


def curve_row(curves: pd.DataFrame, model: str, feature_set: str, budget: int) -> pd.Series:
    if not 1 <= int(budget) <= 100:
        raise ValueError("budget must be between 1 and 100 (% of each month's customers)")
    fs = "-" if model in ("random", "perfect") else feature_set
    sel = curves[(curves["model"] == model) & (curves["feature_set"] == fs)
                 & ((curves["budget"] * 100).round().astype(int) == int(budget))]
    if len(sel) != 1:
        raise KeyError(f"no unique curve point for {model} / {fs} at {budget}%")
    return sel.iloc[0]


def simulate(curves: pd.DataFrame, model: str, feature_set: str, budget: int, value: float, cost: float,
             n_test: int, total_subscribers: int) -> Outcome:
    r = curve_row(curves, model, feature_set, budget)
    calls = int(round(r["calls_share"] * n_test))
    subs = float(r["gain"] * total_subscribers)
    gross = subs * value
    spend = calls * cost
    return Outcome(model=model, feature_set="-" if model in ("random", "perfect") else feature_set,
                   budget=int(budget), calls=calls, subscribers=subs, precision=float(r["precision"]),
                   lift=float(r["lift"]), coverage=float(r["gain"]), cost=spend, gross=gross, net=gross - spend)


def compare_all(curves: pd.DataFrame, feature_set: str, budget: int, value: float, cost: float,
                n_test: int, total_subscribers: int, models=("logreg", "gbdt", "mlp", "ft")) -> pd.DataFrame:
    """All models + random + perfect ranking under the same monthly budget."""
    rows = [asdict(simulate(curves, m, feature_set, budget, value, cost, n_test, total_subscribers))
            for m in ("random", *models, "perfect")]
    d = pd.DataFrame(rows)
    rnd = d.loc[d["model"] == "random"].iloc[0]
    d["net_vs_random"] = d["net"] - rnd["net"]
    d["subscribers_vs_random"] = d["subscribers"] - rnd["subscribers"]
    return d


def sweep(curves: pd.DataFrame, model: str, feature_set: str, value: float, cost: float,
          n_test: int, total_subscribers: int) -> pd.DataFrame:
    """Outcome at every budget 1-100% (for the budget curves)."""
    return pd.DataFrame([asdict(simulate(curves, model, feature_set, b, value, cost, n_test, total_subscribers))
                         for b in BUDGETS])
