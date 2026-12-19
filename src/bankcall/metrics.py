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

Ties in the score are broken by original row order, so results are deterministic.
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


def top_k_mask(score: np.ndarray, k: int) -> np.ndarray:
    order = np.argsort(-np.asarray(score, dtype=float), kind="stable")
    mask = np.zeros(len(order), dtype=bool)
    mask[order[:k]] = True
    return mask


def precision_at_k(y: np.ndarray, score: np.ndarray, frac: float = DEFAULT_FRAC) -> float:
    y = np.asarray(y)
    return float(y[top_k_mask(score, n_top(len(y), frac))].mean())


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
        hits = int(g["y"].to_numpy()[top_k_mask(g["s"].to_numpy(), k)].sum())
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
