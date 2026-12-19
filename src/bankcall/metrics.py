"""Ranking metrics for budget-constrained call prioritisation (used from Step 6 on).

Two ways to spend a 10% calling budget:

* Global   - rank all customers of the evaluation period together and call the top 10%.
             A model can score well just by preferring calls from high-base-rate months.
* Monthly  - rank customers *within each month* and call the top 10% of every month.
             Closer to how a bank allocates staff month by month, and immune to
             between-month differences in the base rate.

Metrics
* precision@k : share of subscribers among the called customers
* lift@k      : precision@k / precision of random calling under the same budget
* PR-AUC      : average precision over the whole ranking (threshold-free)

Ties in the score are handled by taking the *expected* number of hits under random tie-breaking
(customers tied at the cut-off share the remaining calls), so results do not depend on row order.
This matters for models whose scores are constant within a month (e.g. macro-only models).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

DEFAULT_FRAC = 0.10


def n_top(n: int, frac: float = DEFAULT_FRAC) -> int:
    """Number of calls for a budget `frac` of `n` customers (at least 1)."""
    if not 0 < frac <= 1:
        raise ValueError("frac must be in (0, 1]")
    return max(1, math.ceil(frac * n))


def expected_hits(y: np.ndarray, score: np.ndarray, k: int) -> float:
    """Expected number of positives among the top-k, with ties at the cut-off broken at random."""
    y, score = np.asarray(y, dtype=float), np.asarray(score, dtype=float)
    threshold = np.sort(score)[::-1][k - 1]
    above = score > threshold
    tied = score == threshold
    remaining = k - int(above.sum())
    return float(y[above].sum() + remaining * y[tied].mean())


def precision_at_k(y: np.ndarray, score: np.ndarray, frac: float = DEFAULT_FRAC) -> float:
    k = n_top(len(y), frac)
    return expected_hits(y, score, k) / k


def lift_at_k(y: np.ndarray, score: np.ndarray, frac: float = DEFAULT_FRAC) -> float:
    base = float(np.mean(y))
    return precision_at_k(y, score, frac) / base if base > 0 else float("nan")


def pr_auc(y: np.ndarray, score: np.ndarray) -> float:
    return float(average_precision_score(y, score))


def monthly_table(y, score, period, frac: float = DEFAULT_FRAC) -> pd.DataFrame:
    """Per-month budget, hits, precision@k, base rate and lift."""
    df = pd.DataFrame({"y": np.asarray(y), "s": np.asarray(score, dtype=float), "p": np.asarray(period)})
    rows = []
    for p, g in df.groupby("p", sort=True):
        k = n_top(len(g), frac)
        hits = expected_hits(g["y"].to_numpy(), g["s"].to_numpy(), k)
        base = float(g["y"].mean())
        rows.append({"period": p, "n": len(g), "k": k, "hits": hits, "precision": hits / k,
                     "base_rate": base, "lift": (hits / k) / base if base > 0 else float("nan")})
    return pd.DataFrame(rows).set_index("period")


def evaluate(y, score, period=None, frac: float = DEFAULT_FRAC) -> dict[str, float]:
    """All headline metrics for one model on one evaluation set."""
    y = np.asarray(y)
    out = {
        "n": float(len(y)),
        "base_rate": float(y.mean()),
        "global_precision": precision_at_k(y, score, frac),
        "global_lift": lift_at_k(y, score, frac),
        "pr_auc": pr_auc(y, score),
    }
    if period is not None:
        t = monthly_table(y, score, period, frac)
        expected_random_hits = float((t["k"] * t["base_rate"]).sum())
        out["monthly_precision"] = float(t["hits"].sum() / t["k"].sum())  # pooled over months
        out["monthly_lift"] = float(t["hits"].sum() / expected_random_hits) if expected_random_hits > 0 else float("nan")
        out["monthly_precision_mean"] = float(t["precision"].mean())  # unweighted mean of months
        out["n_months"] = float(len(t))
    return out


def bootstrap_ci(y, score, period, metrics=("monthly_precision", "global_precision", "pr_auc"),
                 n_boot: int = 500, frac: float = DEFAULT_FRAC, seed: int = 0, alpha: float = 0.05
                 ) -> dict[str, tuple[float, float]]:
    """Percentile bootstrap intervals, resampling calls with replacement *within each month*
    (so every resample keeps the monthly structure and budget)."""
    y, score, period = np.asarray(y), np.asarray(score, dtype=float), np.asarray(period)
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(period == p) for p in np.unique(period)]
    draws: dict[str, list[float]] = {m: [] for m in metrics}
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])
        res = evaluate(y[idx], score[idx], period[idx], frac)
        for m in metrics:
            draws[m].append(res[m])
    return {m: (float(np.quantile(v, alpha / 2)), float(np.quantile(v, 1 - alpha / 2))) for m, v in draws.items()}
