"""Read the committed experiment results (no retraining, nothing is written).

Core pages use only files that are in git: `reports/results/*.csv` and `dashboard/data/*.csv`.
The Data Explorer additionally uses the raw UCI rows when `data/raw/bank-additional-full.csv`
exists locally (after `uv run bankcall-download`); otherwise it falls back to committed one-way
aggregates.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "reports" / "results"
DASH_DATA = ROOT / "dashboard" / "data"
RAW_CSV = ROOT / "data" / "raw" / "bank-additional-full.csv"

REQUIRED: dict[str, list[str]] = {
    "eval_unified.csv": ["model", "feature_set", "n", "base_rate", "global_precision", "global_lift", "ap",
                         "monthly_precision", "monthly_lift", "monthly_precision_lo", "monthly_precision_hi",
                         "global_precision_lo", "global_precision_hi", "ap_lo", "ap_hi", "monthly_lift_lo",
                         "monthly_lift_hi", "global_lift_lo", "global_lift_hi"],
    "eval_curves.csv": ["budget", "calls_share", "precision", "lift", "gain", "model", "feature_set"],
    "eval_monthly.csv": ["period", "n", "k", "base_rate", "logreg", "gbdt", "mlp", "ft", "feature_set"],
    "eval_business.csv": ["budget", "calls", "feature_set", "model", "subscribers", "vs_random", "vs_logreg"],
    "eval_cost_benefit.csv": ["V", "C", "random", "logreg", "gbdt", "mlp", "ft"],
    "deep_paired.csv": ["family", "feature_set", "a", "b", "metric", "diff", "lo", "hi", "p_value", "p_holm"],
    "deep_rolling.csv": ["model", "feature_set", "block", "out_of_sample", "monthly_precision", "monthly_lift",
                         "ap", "base_rate", "n"],
    "baselines_rolling.csv": ["model", "feature_set", "block", "out_of_sample", "monthly_precision",
                              "monthly_lift", "ap", "base_rate", "n"],
    "ablation_seeds.csv": ["model", "feature_set", "val_mean", "val_sd", "test_mean", "test_sd", "test_min",
                           "test_max", "test_ensemble"],
    "ablation_feature_sets.csv": ["model", "a", "b", "question", "metric", "diff", "lo", "hi", "p_value", "p_holm"],
    "interpret_logreg_coefficients.csv": ["feature", "coefficient"],
    "interpret_permutation.csv": ["feature", "columns", "drop_monthly_precision", "drop_monthly_precision_sd",
                                  "drop_ap", "drop_ap_sd", "drop_global_precision_across",
                                  "drop_global_precision_across_sd", "model"],
}
REQUIRED_DASH: dict[str, list[str]] = {
    "explorer_marginals.csv": ["period", "split", "dimension", "value", "calls", "subscribers"],
    "monthly_precision.csv": ["model", "feature_set", "period", "n", "k", "hits", "precision", "base_rate", "lift"],
    "split_summary.csv": ["split", "calls", "subscribers", "first_month", "last_month", "base_rate"],
}


def missing_files() -> list[str]:
    """Required files or columns that are absent (empty list = dashboard can run)."""
    problems = []
    for folder, spec in ((RESULTS, REQUIRED), (DASH_DATA, REQUIRED_DASH)):
        for name, cols in spec.items():
            path = folder / name
            if not path.exists():
                problems.append(f"{path.relative_to(ROOT)} is missing")
                continue
            have = set(pd.read_csv(path, nrows=0).columns)
            lost = [c for c in cols if c not in have]
            if lost:
                problems.append(f"{path.relative_to(ROOT)} lacks columns {lost}")
    return problems


def read_result(name: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS / name)


def read_dash(name: str) -> pd.DataFrame:
    return pd.read_csv(DASH_DATA / name, dtype={"value": str})


@st.cache_data(show_spinner=False)
def result(name: str) -> pd.DataFrame:
    return read_result(name)


@st.cache_data(show_spinner=False)
def dash(name: str) -> pd.DataFrame:
    return read_dash(name)


def holdout_size(unified: pd.DataFrame) -> tuple[int, int]:
    """(test calls, test subscribers) from the evaluation results."""
    row = unified.iloc[0]
    n = int(round(row["n"]))
    return n, int(round(row["n"] * row["base_rate"]))


@st.cache_data(show_spinner=False)
def rolling() -> pd.DataFrame:
    """Baseline and neural rolling-origin results in one table."""
    cols = ["model", "feature_set", "block", "out_of_sample", "n", "base_rate", "monthly_precision",
            "monthly_lift", "global_precision", "global_lift", "ap"]
    d = pd.concat([read_result("baselines_rolling.csv")[cols], read_result("deep_rolling.csv")[cols]],
                  ignore_index=True)
    d["out_of_sample"] = d["out_of_sample"].astype(str).str.lower().eq("true")
    return d


# ----------------------------------------------------------------- Data Explorer rows (optional)

def raw_available() -> bool:
    return RAW_CSV.exists()


@st.cache_data(show_spinner="Loading the UCI rows ...")
def raw_rows() -> pd.DataFrame:
    """Raw rows with the reconstructed timeline and split, using the project's own validated loader."""
    from bankcall.data import assign_split, load_with_timeline

    df = load_with_timeline(RAW_CSV)
    df["split"] = assign_split(df["period"])
    df["age_band"] = ((np.clip(df["age"].to_numpy(), 15, 99) // 5) * 5).astype(int)
    return df[["period", "split", "job", "education", "age", "age_band", "poutcome", "target"]]


def marginals_from_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Same layout as the committed `explorer_marginals.csv`, computed from (filtered) rows."""
    d = df.assign(all="all calls")
    frames = []
    for dim in ["job", "education", "age_band", "poutcome", "all"]:
        g = d.groupby(["period", "split", dim], observed=True).agg(calls=("target", "size"),
                                                                  subscribers=("target", "sum")).reset_index()
        frames.append(g.rename(columns={dim: "value"}).assign(dimension=dim))
    out = pd.concat(frames, ignore_index=True)
    out["value"] = out["value"].astype(str)
    return out[["period", "split", "dimension", "value", "calls", "subscribers"]]
