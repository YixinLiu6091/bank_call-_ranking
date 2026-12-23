"""Aggregated, non-identifying data files for the Streamlit dashboard.

The dashboard must run from a fresh clone, where `data/` (raw rows, predictions) is not available.
This script writes small aggregate tables to `dashboard/data/`, which are committed:

* `explorer_marginals.csv` - number of calls and subscribers per month for ONE attribute at a time
  (job, education, 5-year age band, previous-campaign outcome, or all calls). One-way counts only: no
  row ids, no cross-tabulation of attributes, so no table row describes an individual customer.
* `monthly_precision.csv` - per test month, Precision@10% / lift of every frozen model x feature set,
  computed from the saved test predictions with the same functions as the evaluation.
* `split_summary.csv`  - calls, subscribers and base rate per split.

Run after the evaluation: `uv run bankcall-dashboard-data`. Nothing is retrained.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from bankcall.data import assign_split, load_with_timeline
from bankcall.metrics import monthly_table
from bankcall.paths import PROCESSED, ROOT

OUT = ROOT / "dashboard" / "data"
PRED = PROCESSED / "predictions"
MODELS = ["logreg", "gbdt", "mlp", "ft"]
FEATURE_SETS = ["A_base", "A_no_month", "B_lag1", "C_uci_macro", "D_macro_only"]
AGE_EDGES = list(range(15, 100, 5))


def age_band(age: pd.Series) -> pd.Series:
    lo = (np.clip(age.to_numpy(), 15, 99) // 5) * 5
    return pd.Series(lo, index=age.index).astype(int)


DIMENSIONS = ["job", "education", "age_band", "poutcome"]


def explorer_marginals(df: pd.DataFrame) -> pd.DataFrame:
    """Long table: period, split, dimension, value, calls, subscribers (one attribute at a time).

    The dashboard computes the same table from the raw rows when they are available locally.
    """
    d = df.assign(split=assign_split(df["period"]), age_band=age_band(df["age"]), all="all calls")
    frames = []
    for dim in DIMENSIONS + ["all"]:
        g = d.groupby(["period", "split", dim], observed=True).agg(calls=("target", "size"),
                                                                  subscribers=("target", "sum")).reset_index()
        frames.append(g.rename(columns={dim: "value"}).assign(dimension=dim))
    out = pd.concat(frames, ignore_index=True)
    out["value"] = out["value"].astype(str)
    return out[["period", "split", "dimension", "value", "calls", "subscribers"]]


def split_summary(df: pd.DataFrame) -> pd.DataFrame:
    d = df.assign(split=assign_split(df["period"]))
    g = d.groupby("split").agg(calls=("target", "size"), subscribers=("target", "sum"),
                               first_month=("period", "min"), last_month=("period", "max")).reset_index()
    g["base_rate"] = g["subscribers"] / g["calls"]
    order = {"train": 0, "val": 1, "test": 2, "unassigned": 3}
    return g.sort_values("split", key=lambda s: s.map(order)).reset_index(drop=True)


def monthly_precision(df: pd.DataFrame) -> pd.DataFrame:
    y_by_row = df.set_index("row_id")["target"]
    frames = []
    for m in MODELS:
        for fs in FEATURE_SETS:
            p = pd.read_parquet(PRED / f"{m}__{fs}.parquet")
            p = p[p["split"] == "test"]
            y = y_by_row.loc[p["row_id"]].to_numpy()
            t = monthly_table(y, p["score"].to_numpy(), p["period"].to_numpy()).reset_index()
            frames.append(t.assign(model=m, feature_set=fs))
    out = pd.concat(frames, ignore_index=True)
    return out[["model", "feature_set", "period", "n", "k", "hits", "precision", "base_rate", "lift"]]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_with_timeline()
    explorer_marginals(df).to_csv(OUT / "explorer_marginals.csv", index=False)
    split_summary(df).to_csv(OUT / "split_summary.csv", index=False)
    monthly_precision(df).to_csv(OUT / "monthly_precision.csv", index=False, float_format="%.6f")
    for f in sorted(OUT.glob("*.csv")):
        print(f"wrote {f.relative_to(ROOT)} ({f.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
