"""Step 3b: preprocessing.

Usage:
    uv run bankcall-preprocess                     # all feature sets
    uv run bankcall-preprocess --drop-duplicates   # sensitivity check without the 12 duplicate rows

Rules (from docs/eda.md):
* `duration` (post-call) and the target are never model inputs.
* pdays == 999 ("never contacted") -> binary `pdays_contacted` + `days_since_prev` (0 if never).
* 'unknown' is kept as a normal category level.
* Category levels seen fewer than MIN_COUNT times in TRAINING are merged into one rare bucket;
  levels never seen in training (possible in later months) go to the same bucket (code 0).
* Skewed counts (campaign, previous, days_since_prev) are log1p-transformed.
* Every statistic (category vocabularies, means, standard deviations) is fitted on the
  training split only and then applied unchanged to validation and test.

The same fitted preprocessor produces two views of the data:
* `x_num` (standardised floats) + `x_cat` (integer codes)  -> embeddings in MLP / FT-Transformer
* `onehot()` = x_num + one-hot(x_cat)                      -> logistic regression / GBDT

Outputs: data/processed/features/<set>.npz, data/processed/features/<set>_preprocessor.json,
reports/preprocessing.md
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from bankcall.data import (
    EXPECTED_COLUMNS,
    FEATURE_GROUPS,
    LEAKAGE_COLUMNS,
    MACRO_LAGS,
    SPLIT,
    TARGET,
    add_lagged_macro,
    assign_split,
    load_macro,
    load_with_timeline,
    macro_problems,
)
from bankcall.paths import MACRO_CSV, PROCESSED, REPORTS

MIN_COUNT = 20
RARE_CODE = 0
LOG_COLUMNS = {"campaign", "previous", "days_since_prev"}

NUMERIC_BASE = ["age", "campaign", "previous", "pdays_contacted", "days_since_prev"]
CATEGORICAL_BASE = (FEATURE_GROUPS["customer"][1:] + FEATURE_GROUPS["financial"]
                    + ["contact", "month", "day_of_week", "poutcome"])
FORBIDDEN = set(LEAKAGE_COLUMNS) | {TARGET, "target", "pdays", "row_id", "period", "year",
                                    "month_num", "month_index", "split"}
# metadata saved next to the features for tracing and evaluation only - never model inputs
METADATA = ["row_id", "period", "split"]

AGE_BINS = [0, 25, 30, 35, 40, 45, 50, 55, 60, 70, 200]
AGE_LABELS = ["<25", "25-29", "30-34", "35-39", "40-44", "45-49", "50-54", "55-59", "60-69", "70+"]


# --------------------------------------------------------------------------- columns

def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Row-wise derived features (no fitted statistics, so safe to apply to every split)."""
    out = df.copy()
    out["pdays_contacted"] = (out["pdays"] != 999).astype(int)
    out["days_since_prev"] = out["pdays"].where(out["pdays"] != 999, 0)
    if "age" in out:
        # categorical age group: lets logistic regression model the U-shaped age effect
        out["age_group"] = pd.cut(out["age"], AGE_BINS, right=False, labels=AGE_LABELS).astype(str)
    return out


def feature_columns(feature_set: str, macro_columns: list[str] | None = None) -> tuple[list[str], list[str]]:
    """Return (numeric, categorical) columns for a feature set name.

    A_base       customer + financial + campaign + previous-campaign       (primary)
    A_no_month   A_base without `month` (month acts as a period identifier)
    B_lag{L}     A_base + external macro series lagged L months
    C_uci_macro  A_base + the five original UCI economic columns
    D_macro_only the five UCI economic columns only (no customer information): separates the
                 macro / period signal from the customer signal

    Suffix `_agebins` (e.g. A_base_agebins) adds a categorical `age_group`, used by logistic
    regression to capture the non-linear (U-shaped) age effect.
    """
    if feature_set.endswith("_agebins"):
        num, cat = feature_columns(feature_set.removesuffix("_agebins"), macro_columns)
        if "age" not in num:
            raise ValueError(f"{feature_set}: base set has no age column")
        return num, cat + ["age_group"]
    num, cat = list(NUMERIC_BASE), list(CATEGORICAL_BASE)
    if feature_set == "D_macro_only":
        return list(FEATURE_GROUPS["economic"]), []
    if feature_set == "A_base":
        pass
    elif feature_set == "A_no_month":
        cat.remove("month")
    elif feature_set == "C_uci_macro":
        num += FEATURE_GROUPS["economic"]
    elif feature_set.startswith("B_lag"):
        lag = int(feature_set.removeprefix("B_lag"))
        if not macro_columns:
            raise ValueError("B feature sets need the external macro column names")
        num += [f"macro_{c}_lag{lag}" for c in macro_columns]
    else:
        raise ValueError(f"unknown feature set {feature_set!r}")
    return num, cat


def feature_set_names(with_macro: bool) -> list[str]:
    names = ["A_base", "A_no_month", "A_base_agebins", "A_no_month_agebins", "C_uci_macro", "D_macro_only"]
    if with_macro:
        names += [f"B_lag{lag}" for lag in MACRO_LAGS]
    return names


def drop_raw_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Keep the first of each group of rows identical on the 21 original columns."""
    return df.loc[~df.duplicated(subset=EXPECTED_COLUMNS, keep="first")]


# --------------------------------------------------------------------------- preprocessor

@dataclass
class Encoded:
    x_num: np.ndarray  # float32 [n, n_numeric]
    x_cat: np.ndarray  # int64   [n, n_categorical]; 0 = rare / unseen
    y: np.ndarray | None  # int64 [n]


@dataclass
class TabularPreprocessor:
    numeric: list[str]
    categorical: list[str]
    min_count: int = MIN_COUNT
    means: dict[str, float] = field(default_factory=dict)
    stds: dict[str, float] = field(default_factory=dict)
    vocab: dict[str, list[str]] = field(default_factory=dict)
    rare_levels: dict[str, list[str]] = field(default_factory=dict)
    n_train: int = 0

    def __post_init__(self):
        bad = FORBIDDEN & (set(self.numeric) | set(self.categorical))
        if bad:
            raise ValueError(f"forbidden columns requested as features: {sorted(bad)}")

    # -- fitting (training split only) ------------------------------------
    def _num_values(self, df: pd.DataFrame, col: str) -> np.ndarray:
        v = df[col].astype(float).to_numpy()
        return np.log1p(v) if col in LOG_COLUMNS else v

    def fit(self, train: pd.DataFrame) -> "TabularPreprocessor":
        if train.empty:
            raise ValueError("training data is empty")
        if "split" in train.columns and not train["split"].eq("train").all():
            raise ValueError("the preprocessor must be fitted on training rows only")
        self.n_train = len(train)
        for c in self.numeric:
            v = self._num_values(train, c)
            if not np.isfinite(v).all():
                raise ValueError(f"non-finite values (NaN/inf) in numeric column {c} of the training data")
            sd = float(v.std())
            self.means[c], self.stds[c] = float(v.mean()), (sd if sd > 0 else 1.0)
        for c in self.categorical:
            counts = train[c].astype(str).value_counts()
            self.vocab[c] = sorted(counts[counts >= self.min_count].index)
            self.rare_levels[c] = sorted(counts[counts < self.min_count].index)
        return self

    # -- transforming (any split) -------------------------------------------
    def transform(self, df: pd.DataFrame) -> Encoded:
        if not self.vocab and self.categorical:
            raise RuntimeError("call fit() on the training split first")
        x_num = np.column_stack([(self._num_values(df, c) - self.means[c]) / self.stds[c]
                                 for c in self.numeric]).astype(np.float32) if self.numeric \
            else np.zeros((len(df), 0), np.float32)
        cols = []
        for c in self.categorical:
            mapping = {lvl: i + 1 for i, lvl in enumerate(self.vocab[c])}
            cols.append(df[c].astype(str).map(mapping).fillna(RARE_CODE).astype(np.int64).to_numpy())
        x_cat = np.column_stack(cols) if cols else np.zeros((len(df), 0), np.int64)
        y = df["target"].to_numpy(np.int64) if "target" in df else None
        if not np.isfinite(x_num).all():
            raise ValueError("non-finite values (NaN/inf) produced in numeric features")
        return Encoded(x_num, x_cat, y)

    # -- views ----------------------------------------------------------------
    @property
    def cardinalities(self) -> list[int]:
        """Embedding table sizes (vocabulary + 1 for the rare/unseen bucket)."""
        return [len(self.vocab[c]) + 1 for c in self.categorical]

    def onehot(self, enc: Encoded) -> np.ndarray:
        blocks = [enc.x_num]
        for j, card in enumerate(self.cardinalities):
            blocks.append(np.eye(card, dtype=np.float32)[enc.x_cat[:, j]])
        return np.hstack(blocks)

    def onehot_feature_names(self) -> list[str]:
        names = list(self.numeric)
        for c in self.categorical:
            names += [f"{c}={RARE_CODE}:rare/unseen"] + [f"{c}={lvl}" for lvl in self.vocab[c]]
        return names

    def rare_share(self, df: pd.DataFrame) -> dict[str, float]:
        """Share of rows that fall into the rare/unseen bucket, per categorical column."""
        enc = self.transform(df)
        return {c: float((enc.x_cat[:, j] == RARE_CODE).mean()) for j, c in enumerate(self.categorical)}

    # -- persistence ------------------------------------------------------------
    def to_json(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.__dict__, indent=2))

    @classmethod
    def from_json(cls, path: Path) -> "TabularPreprocessor":
        return cls(**json.loads(Path(path).read_text()))


# --------------------------------------------------------------------------- pipeline

def load_model_frame(drop_duplicates: bool = False) -> tuple[pd.DataFrame, list[str]]:
    """Validated data + timeline + derived columns + split + lagged macro (if downloaded)."""
    df = add_derived(load_with_timeline())
    if drop_duplicates:
        df = drop_raw_duplicates(df)
    df["split"] = assign_split(df["period"])
    macro_cols: list[str] = []
    if MACRO_CSV.exists():
        macro = load_macro()
        problems = macro_problems(macro, periods=df["period"].unique().tolist(), lags=MACRO_LAGS)
        if problems:
            raise ValueError("external macro data incomplete; re-run `uv run bankcall-macro`:\n- "
                             + "\n- ".join(problems))
        macro_cols = list(macro.columns)
        for lag in MACRO_LAGS:
            df = add_lagged_macro(df, macro, lag=lag)
    return df, macro_cols


def build(feature_set: str, df: pd.DataFrame, macro_cols: list[str]) -> tuple[TabularPreprocessor, dict[str, Encoded]]:
    num, cat = feature_columns(feature_set, macro_cols)
    pre = TabularPreprocessor(num, cat).fit(df[df["split"] == "train"])
    return pre, {s: pre.transform(df[df["split"] == s]) for s in SPLIT}


def range_table(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Training min/max of each numeric column (raw scale) and the share of val/test rows outside it."""
    train = df[df["split"] == "train"]
    rows = {}
    for c in columns:
        lo, hi = train[c].min(), train[c].max()
        r = {"train_min": lo, "train_max": hi}
        for s in [s for s in SPLIT if s != "train"]:
            v = df.loc[df["split"] == s, c]
            r[f"{s}_below"] = float((v < lo).mean())
            r[f"{s}_above"] = float((v > hi).mean())
        rows[c] = r
    return pd.DataFrame(rows).T


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fit preprocessing on the training split and save features.")
    parser.add_argument("--drop-duplicates", action="store_true", help="sensitivity check without duplicate rows")
    args = parser.parse_args(argv)

    df, macro_cols = load_model_frame(drop_duplicates=args.drop_duplicates)
    suffix = "_dedup" if args.drop_duplicates else ""
    out_dir = PROCESSED / f"features{suffix}"
    out_dir.mkdir(parents=True, exist_ok=True)

    L = ["# Preprocessing report (Step 3b)", "",
         "Generated by `uv run bankcall-preprocess`" + (" --drop-duplicates" if args.drop_duplicates else "")
         + ". All statistics are fitted on the training split only.", "",
         f"- rows: {len(df):,}" + (" (duplicates dropped)" if args.drop_duplicates else " (duplicates kept)"),
         "- split sizes: " + ", ".join(f"{s} {int((df['split'] == s).sum()):,}" for s in SPLIT),
         f"- rare-level threshold: < {MIN_COUNT} training rows -> bucket 0 (also used for unseen levels)",
         f"- log1p applied to: {sorted(LOG_COLUMNS)}",
         f"- excluded from every feature set: {sorted(FORBIDDEN)}",
         "" if macro_cols else "- external macro file not found: B feature sets skipped (run `uv run bankcall-macro`)",
         "", "## Feature sets", "",
         "| set | numeric | categorical | embedding cardinalities | one-hot width |",
         "|---|---:|---:|---|---:|"]

    shift_rows = []
    pre_a = None
    for name in feature_set_names(bool(macro_cols)):
        pre, enc = build(name, df, macro_cols)
        pre.to_json(out_dir / f"{name}_preprocessor.json")
        arrays = {f"{part}_{s}": getattr(e, part) for s, e in enc.items() for part in ("x_num", "x_cat", "y")}
        for s in SPLIT:  # metadata for tracing / monthly evaluation only, never model inputs
            part = df[df["split"] == s]
            arrays[f"row_id_{s}"] = part["row_id"].to_numpy(np.int64)
            arrays[f"period_{s}"] = part["period"].to_numpy(str)
            arrays[f"split_{s}"] = part["split"].to_numpy(str)
        np.savez_compressed(out_dir / f"{name}.npz", **arrays)
        L.append(f"| {name} | {len(pre.numeric)} | {len(pre.categorical)} | {pre.cardinalities} "
                 f"| {len(pre.onehot_feature_names())} |")
        if name == "A_base":
            pre_a = pre
        for j, c in enumerate(pre.numeric):
            if c not in {r[1] for r in shift_rows} and (name in ("A_base", "C_uci_macro", "B_lag1")):
                shift_rows.append((name, c, *[float(enc[s].x_num[:, j].mean()) for s in SPLIT]))

    assert pre_a is not None
    L += ["", "## Rare levels merged into bucket 0 (A_base, training counts < threshold)", ""]
    for c in pre_a.categorical:
        if pre_a.rare_levels[c]:
            L.append(f"- {c}: {pre_a.rare_levels[c]}")
    L += ["", "## Share of rows in the rare/unseen bucket", "",
          "| column | " + " | ".join(SPLIT) + " |", "|---|" + "---:|" * len(SPLIT)]
    shares = {s: pre_a.rare_share(df[df["split"] == s]) for s in SPLIT}
    for c in pre_a.categorical:
        L.append(f"| {c} | " + " | ".join(f"{shares[s][c]:.2%}" for s in SPLIT) + " |")

    L += ["", "## Covariate shift: mean of each standardised numeric feature per split", "",
          "Training means are 0 by construction. A large mean shift shows the distribution moved; "
          "whether rows fall *outside* the training range is shown in the next table.", "",
          "| feature set | feature | " + " | ".join(SPLIT) + " |", "|---|---|" + "---:|" * len(SPLIT)]
    for name, c, *means in shift_rows:
        L.append(f"| {name} | {c} | " + " | ".join(f"{m:+.2f}" for m in means) + " |")

    range_cols = [r[1] for r in shift_rows if r[1] in df.columns]
    rt = range_table(df, range_cols)
    L += ["", "## Values outside the training range (raw scale)", "",
          "Share of rows whose value is below the training minimum or above the training maximum. "
          "Only these rows require true extrapolation.", "",
          "| feature | train min | train max | val below | val above | test below | test above |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for c, r in rt.iterrows():
        L.append(f"| {c} | {r.train_min:g} | {r.train_max:g} | {r.val_below:.1%} | {r.val_above:.1%} "
                 f"| {r.test_below:.1%} | {r.test_above:.1%} |")
    L.append("")

    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / f"preprocessing{suffix}.md").write_text("\n".join(L))
    print("\n".join(L))
    print(f"\nSaved features to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
