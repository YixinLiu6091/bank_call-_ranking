"""Loading, schema validation and timeline reconstruction for bank-additional-full.csv.

Key facts this module relies on (verified in docs/data_card.md):
* The file is ordered by date, from May 2008 to November 2010 (UCI documentation).
* There is a `month` column but no `year` column and no day-of-month.
* Rows of the same calendar month are contiguous, so a new year starts exactly
  where the month number goes *down* (e.g. dec -> mar).
* Within one reconstructed (year, month) block the monthly indicator
  `cons.price.idx` takes a single value, which we use to check the reconstruction.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from bankcall.paths import MACRO_CSV, RAW_CSV

EXPECTED_ROWS = 41_188
EXPECTED_COLUMNS = [
    "age", "job", "marital", "education", "default", "housing", "loan",
    "contact", "month", "day_of_week", "duration", "campaign", "pdays",
    "previous", "poutcome", "emp.var.rate", "cons.price.idx",
    "cons.conf.idx", "euribor3m", "nr.employed", "y",
]

# Feature groups (used later in preprocessing / feature engineering).
FEATURE_GROUPS: dict[str, list[str]] = {
    "customer": ["age", "job", "marital", "education"],
    "financial": ["default", "housing", "loan"],
    "campaign": ["contact", "campaign", "month", "day_of_week"],
    "previous_campaign": ["pdays", "previous", "poutcome"],
    "economic": ["emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"],
}
TARGET = "y"

# Experiment feature sets (see docs/data_card.md, "Experiments").
#   A  primary: only information about the customer and the campaign known before the call
#   B  A + external macro series lagged by L months (L = 1, 2, 3 sensitivity), via add_lagged_macro
#   C  A + the original UCI economic columns (retrospective benchmark, comparable to prior work)
BASE_FEATURES = (FEATURE_GROUPS["customer"] + FEATURE_GROUPS["financial"]
                 + FEATURE_GROUPS["campaign"] + FEATURE_GROUPS["previous_campaign"])
MACRO_LAGS = (1, 2, 3)
FEATURE_SETS: dict[str, list[str]] = {
    "A_base": BASE_FEATURES,
    "C_uci_macro": BASE_FEATURES + FEATURE_GROUPS["economic"],
    # "B_lagged_macro_L" columns are created at runtime by add_lagged_macro(lag=L)
}

# `duration` is only known after the call ends and almost determines y
# (duration == 0 implies y == "no"). It must never be used as a predictor.
LEAKAGE_COLUMNS = ["duration"]

# Information-availability assumption for the UCI economic columns (see docs/data_card.md).
# The UCI file stores the value *for the month of the call*; whether the bank could have
# known that value at call time depends on how often and how quickly it is published.
# Publication lags below are assumptions based on the release frequency, not verified dates.
ECON_AVAILABILITY: dict[str, dict[str, str]] = {
    "euribor3m": {"frequency": "daily", "known_at_call": "yes",
                  "note": "market rate published every business day"},
    "cons.conf.idx": {"frequency": "monthly", "known_at_call": "uncertain",
                      "note": "survey for month t is released around the end of month t"},
    "cons.price.idx": {"frequency": "monthly", "known_at_call": "no",
                       "note": "CPI for month t is released after month t ends"},
    "emp.var.rate": {"frequency": "quarterly", "known_at_call": "no",
                     "note": "quarterly labour statistic, released after the quarter ends"},
    "nr.employed": {"frequency": "quarterly", "known_at_call": "no",
                    "note": "quarterly labour statistic, released after the quarter ends"},
}

# Primary chronological split (inclusive periods). Rolling-origin evaluation is added in Step 5.
SPLIT: dict[str, tuple[str, str]] = {
    "train": ("2008-05", "2009-05"),
    "val": ("2009-06", "2009-12"),
    "test": ("2010-03", "2010-11"),
}


def assign_split(period: pd.Series) -> pd.Series:
    """Map each period string (YYYY-MM) to 'train' / 'val' / 'test' / 'unassigned'."""
    out = pd.Series("unassigned", index=period.index)
    for name, (lo, hi) in SPLIT.items():
        out[(period >= lo) & (period <= hi)] = name
    return out


# Rolling-origin evaluation blocks (Step 5, robustness check). For each block the model is
# trained on ALL months before the block start (expanding window) and evaluated on the block.
# Blocks are ~3 calendar months so that each has enough calls for a stable Precision@10%.
ROLLING_BLOCKS: list[tuple[str, str]] = [
    ("2009-06", "2009-08"),
    ("2009-09", "2009-12"),
    ("2010-03", "2010-05"),
    ("2010-06", "2010-08"),
    ("2010-09", "2010-11"),
]


def rolling_folds(period: pd.Series) -> list[tuple[str, pd.Series, pd.Series]]:
    """Return [(block_name, train_mask, eval_mask)] for the expanding-window evaluation."""
    folds = []
    for lo, hi in ROLLING_BLOCKS:
        train = period < lo
        evaluation = (period >= lo) & (period <= hi)
        folds.append((f"{lo}..{hi}", train, evaluation))
    return folds


MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
MONTH_NUM = {m: i + 1 for i, m in enumerate(MONTHS)}
START_YEAR = 2008


def load_raw(path: Path = RAW_CSV) -> pd.DataFrame:
    """Read the semicolon-separated UCI file, preserving the original row order."""
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found. Run `uv run bankcall-download` first.")
    df = pd.read_csv(path, sep=";")
    df.insert(0, "row_id", range(len(df)))  # original position = chronological order
    return df


def raw_problems(df: pd.DataFrame) -> list[str]:
    """Return problems with a raw UCI frame (row count, schema, target labels, NaNs)."""
    problems = []
    if len(df) != EXPECTED_ROWS:
        problems.append(f"expected {EXPECTED_ROWS} rows, got {len(df)}")
    if list(df.columns) != EXPECTED_COLUMNS:
        problems.append(f"unexpected columns: {list(df.columns)}")
    if "y" in df and set(df["y"].unique()) != {"yes", "no"}:
        problems.append(f"unexpected target values: {df['y'].unique()}")
    if df.isna().any().any():
        problems.append("file contains NaN values (UCI encodes missing as 'unknown')")
    return problems


def validate_raw(path: Path = RAW_CSV) -> pd.DataFrame:
    """Read the raw CSV and raise ValueError if it fails `raw_problems`."""
    df = pd.read_csv(path, sep=";")
    problems = raw_problems(df)
    if problems:
        raise ValueError("Raw data validation failed:\n- " + "\n- ".join(problems))
    return df


def add_timeline(df: pd.DataFrame, start_year: int = START_YEAR) -> pd.DataFrame:
    """Add `year`, `month_num`, `period` (YYYY-MM) and `month_index` (0..25) columns.

    A new year begins whenever the month number decreases relative to the previous row.
    """
    out = df.copy()
    month_num = out["month"].map(MONTH_NUM)
    if month_num.isna().any():
        raise ValueError(f"unknown month labels: {out.loc[month_num.isna(), 'month'].unique()}")
    year_bump = (month_num.diff() < 0).cumsum()
    out["year"] = start_year + year_bump
    out["month_num"] = month_num.astype(int)
    out["period"] = pd.PeriodIndex.from_fields(year=out["year"], month=out["month_num"], freq="M").astype(str)
    out["month_index"] = pd.factorize(out["period"])[0]
    return out


def check_timeline(df: pd.DataFrame) -> list[str]:
    """Return a list of problems with a reconstructed timeline (empty list = OK)."""
    problems = []
    # each period must be one contiguous block of rows
    blocks = (df["period"] != df["period"].shift()).cumsum()
    if blocks.nunique() != df["period"].nunique():
        problems.append("some calendar months are split into non-contiguous blocks")
    # the monthly CPI indicator must be constant within a month
    cpi_per_period = df.groupby("period")["cons.price.idx"].nunique()
    bad = cpi_per_period[cpi_per_period > 1]
    if len(bad):
        problems.append(f"cons.price.idx varies within months: {list(bad.index)}")
    first, last = df["period"].iloc[0], df["period"].iloc[-1]
    if (first, last) != ("2008-05", "2010-11"):
        problems.append(f"timeline runs {first} -> {last}, expected 2008-05 -> 2010-11")
    return problems


def load_macro(path: Path = MACRO_CSV) -> pd.DataFrame:
    """Monthly external macro series indexed by period string (YYYY-MM)."""
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found. Run `uv run bankcall-macro` first.")
    return pd.read_csv(path, index_col="period")


EXPECTED_MACRO_SERIES = ["unemployment", "hicp_yoy", "consumer_confidence", "euribor3m_ecb"]


def macro_problems(macro: pd.DataFrame, periods: list[str] | None = None, lags: tuple[int, ...] = (0,)) -> list[str]:
    """Check an external macro table: all expected series present, no duplicate months,
    and (if `periods` is given) no missing values at period - lag for every lag."""
    problems = []
    missing_cols = [c for c in EXPECTED_MACRO_SERIES if c not in macro.columns]
    if missing_cols:
        problems.append(f"missing expected series: {missing_cols}")
    if macro.index.duplicated().any():
        problems.append(f"duplicate months: {sorted(set(macro.index[macro.index.duplicated()]))}")
    if periods is not None and not macro.index.duplicated().any():
        m = macro.copy()
        m.index = pd.PeriodIndex(m.index, freq="M")
        cols = [c for c in EXPECTED_MACRO_SERIES if c in m.columns]
        for lag in lags:
            src = pd.PeriodIndex(sorted(set(periods)), freq="M") - lag
            vals = m.reindex(src)[cols]
            bad = vals.isna().any(axis=1)
            if bad.any():
                problems.append(f"lag {lag}: no complete data for {list(src[bad.to_numpy()].astype(str))}")
    return problems


def add_lagged_macro(df: pd.DataFrame, macro: pd.DataFrame, lag: int = 1, prefix: str = "macro_",
                     allow_missing: bool = False) -> pd.DataFrame:
    """Attach external monthly series as of month (call month - lag).

    With lag >= 1 only statistics for months that have already *ended* are used. A month
    having ended does not guarantee its statistic was already *published* at call time:
    actual 2008-2010 release dates are not verified, so availability is an assumption.
    Experiment B therefore varies the lag (MACRO_LAGS = 1, 2, 3) as a sensitivity analysis.
    """
    if lag < 0:
        raise ValueError("lag must be >= 0 (negative lags would use future information)")
    src = pd.PeriodIndex(df["period"], freq="M") - lag
    m = macro.copy()
    m.index = pd.PeriodIndex(m.index, freq="M")
    vals = m.reindex(src)
    cols = [f"{prefix}{c}_lag{lag}" for c in m.columns]
    if not allow_missing and vals.isna().any().any():
        bad = sorted(set(df["period"][vals.isna().any(axis=1).to_numpy()]))
        raise ValueError(f"external macro data missing for lag {lag} at call months {bad}")
    out = df.copy()
    out[cols] = vals.to_numpy()
    return out


def load_with_timeline(path: Path = RAW_CSV) -> pd.DataFrame:
    """Load raw data, validate it, add and verify the timeline, add a binary target.

    This is the single entry point for all later steps, so a replaced or edited raw file
    (wrong rows, renamed columns, misspelled target labels) stops the pipeline here.
    """
    raw = load_raw(path)
    problems = raw_problems(raw.drop(columns=["row_id"]))
    if problems:
        raise ValueError("Raw data validation failed:\n- " + "\n- ".join(problems))
    df = add_timeline(raw)
    problems = check_timeline(df)
    if problems:
        raise ValueError("Timeline reconstruction failed:\n- " + "\n- ".join(problems))
    df["target"] = (df[TARGET] == "yes").astype(int)
    return df
