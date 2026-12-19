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

from bankcall.paths import RAW_CSV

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

# `duration` is only known after the call ends and almost determines y
# (duration == 0 implies y == "no"). It must never be used as a predictor.
LEAKAGE_COLUMNS = ["duration"]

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


def validate_raw(path: Path = RAW_CSV) -> pd.DataFrame:
    """Check row count, schema, target values and missing data. Raises ValueError on failure."""
    df = pd.read_csv(path, sep=";")
    problems = []
    if len(df) != EXPECTED_ROWS:
        problems.append(f"expected {EXPECTED_ROWS} rows, got {len(df)}")
    if list(df.columns) != EXPECTED_COLUMNS:
        problems.append(f"unexpected columns: {list(df.columns)}")
    if "y" in df and set(df["y"].unique()) != {"yes", "no"}:
        problems.append(f"unexpected target values: {df['y'].unique()}")
    if df.isna().any().any():
        problems.append("file contains NaN values (UCI encodes missing as 'unknown')")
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


def load_with_timeline(path: Path = RAW_CSV) -> pd.DataFrame:
    """Convenience: load raw data, add the timeline, verify it, add a binary target."""
    df = add_timeline(load_raw(path))
    problems = check_timeline(df)
    if problems:
        raise ValueError("Timeline reconstruction failed:\n- " + "\n- ".join(problems))
    df["target"] = (df[TARGET] == "yes").astype(int)
    return df
