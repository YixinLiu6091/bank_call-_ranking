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
* AP          : average precision (scikit-learn `average_precision_score`), used in this project
                to summarise the whole precision-recall curve; its no-skill reference is the base rate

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


def average_precision(y: np.ndarray, score: np.ndarray) -> float:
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
        "ap": average_precision(y, score),
    }
    if period is not None:
        t = monthly_table(y, score, period, frac)
        expected_random_hits = float((t["k"] * t["base_rate"]).sum())
        out["monthly_precision"] = float(t["hits"].sum() / t["k"].sum())  # pooled over months
        out["monthly_lift"] = float(t["hits"].sum() / expected_random_hits) if expected_random_hits > 0 else float("nan")
        out["monthly_precision_mean"] = float(t["precision"].mean())  # unweighted mean of months
        out["n_months"] = float(len(t))
    return out


def _fast_metrics(y: np.ndarray, score: np.ndarray, groups: list[np.ndarray], frac: float) -> dict[str, float]:
    """Headline metrics without pandas (used inside the bootstrap)."""
    hits = ks = expected_random = 0.0
    for g in groups:
        k = n_top(len(g), frac)
        hits += expected_hits(y[g], score[g], k)
        ks += k
        expected_random += k * y[g].mean()
    gp = precision_at_k(y, score, frac)
    base = y.mean()
    return {"monthly_precision": hits / ks, "global_precision": gp, "ap": average_precision(y, score),
            "monthly_lift": hits / expected_random if expected_random > 0 else float("nan"),
            "global_lift": gp / base if base > 0 else float("nan")}


def _resample(period: np.ndarray, n_boot: int, seed: int):
    """Yield bootstrap index arrays, resampling calls with replacement *within each month*."""
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(period == p) for p in np.unique(period)]
    for _ in range(n_boot):
        parts = [rng.choice(g, size=len(g), replace=True) for g in groups]
        offsets = np.cumsum([0] + [len(x) for x in parts])
        yield np.concatenate(parts), [np.arange(offsets[i], offsets[i + 1]) for i in range(len(parts))]


def bootstrap_ci(y, score, period, metrics=("monthly_precision", "global_precision", "ap", "monthly_lift", "global_lift"),
                 n_boot: int = 1000, frac: float = DEFAULT_FRAC, seed: int = 0, alpha: float = 0.05
                 ) -> dict[str, tuple[float, float]]:
    """Percentile bootstrap intervals, resampling calls within each month.

    Interpretation: uncertainty *conditional on the observed evaluation months*, assuming calls are
    approximately independent within a month. Without client IDs a customer-level cluster bootstrap
    is not possible.
    """
    y, score, period = np.asarray(y, dtype=float), np.asarray(score, dtype=float), np.asarray(period)
    draws: dict[str, list[float]] = {m: [] for m in metrics}
    for idx, groups in _resample(period, n_boot, seed):
        res = _fast_metrics(y[idx], score[idx], groups, frac)
        for m in metrics:
            draws[m].append(res[m])
    return {m: (float(np.quantile(v, alpha / 2)), float(np.quantile(v, 1 - alpha / 2))) for m, v in draws.items()}


def paired_bootstrap(y, score_a, score_b, period, metric: str = "monthly_precision", n_boot: int = 2000,
                     frac: float = DEFAULT_FRAC, seed: int = 0, alpha: float = 0.05) -> dict[str, float]:
    """Paired bootstrap of the difference metric(A) - metric(B) on the *same* resampled calls.

    Returns the observed difference, its percentile CI and a two-sided bootstrap p-value. The
    p-value uses the finite-sample (+1) correction, p = 2 * min(k_le + 1, k_ge + 1) / (n_boot + 1),
    where k_le / k_ge count resampled differences <= 0 / >= 0; so it is never 0 and its smallest
    possible value (the Monte Carlo resolution) is 2 / (n_boot + 1). If the CI contains 0 there is not
    enough evidence that the two models differ on this evaluation set.
    """
    y = np.asarray(y, dtype=float)
    a, b, period = np.asarray(score_a, dtype=float), np.asarray(score_b, dtype=float), np.asarray(period)
    groups0 = [np.flatnonzero(period == p) for p in np.unique(period)]
    observed = _fast_metrics(y, a, groups0, frac)[metric] - _fast_metrics(y, b, groups0, frac)[metric]
    diffs = []
    for idx, groups in _resample(period, n_boot, seed):
        diffs.append(_fast_metrics(y[idx], a[idx], groups, frac)[metric]
                     - _fast_metrics(y[idx], b[idx], groups, frac)[metric])
    diffs = np.asarray(diffs)
    p = 2 * (min((diffs <= 0).sum(), (diffs >= 0).sum()) + 1) / (n_boot + 1)
    return {"diff": float(observed), "lo": float(np.quantile(diffs, alpha / 2)),
            "hi": float(np.quantile(diffs, 1 - alpha / 2)), "p_value": float(min(p, 1.0))}


def holm_adjust(p_values) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (controls the family-wise error rate)."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adjusted[i] = running
    return adjusted


def format_p(p: float, n_boot: int | None = None) -> str:
    """Report a bootstrap p-value without ever printing 'p = 0'."""
    floor = 2 / (n_boot + 1) if n_boot else 0.001
    if p <= floor + 1e-12:
        return f"<{max(floor, 0.001):.3f}" if floor < 0.001 else f"≤{floor:.3f}"
    return f"{p:.3f}"
