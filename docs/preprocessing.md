# Preprocessing

Code: `src/bankcall/preprocess.py` · run: `uv run bankcall-preprocess` · full numbers:
`reports/preprocessing.md` · tests: `tests/test_preprocess.py`.

## Decisions

| issue | decision | reason |
|---|---|---|
| `duration` known only after the call | never a feature; `TabularPreprocessor` refuses it (and `y`, `target`, raw `pdays`, time indices) | only known after the call (leakage) |
| non-linear (U-shaped) age effect | `age_group` (10 bins) added by the `_agebins` feature-set suffix, for logistic regression | a linear model cannot represent a U shape from raw age |
| invalid inputs | `fit()` refuses empty data and any row whose `split` is not `train`; NaN **and ±inf** are rejected in `fit()` and `transform()`; external macro data must pass `macro_problems()` (all 4 series, no duplicate months, complete at lags 1–3) | guards against silent leakage or corrupt inputs in later code |
| `pdays = 999` means "never contacted" | `pdays_contacted` (0/1) + `days_since_prev` (0 when never contacted) | 999 is a code, not a number of days |
| `unknown` levels | kept as an ordinary category | missingness can itself be informative |
| rare levels | levels with < 20 training rows → bucket 0 (`education=illiterate`, `default=yes`, `month=dec`) | avoids embeddings/one-hot columns learned from a handful of rows |
| levels unseen in training | same bucket 0 | later months can contain new levels |
| skewed counts | `log1p` on `campaign`, `previous`, `days_since_prev` | long right tails |
| scaling | standardise numeric features with **training** mean/std | needed for neural nets; harmless for LR/GBDT |
| duplicates (12 rows) | kept; `--drop-duplicates` re-runs everything without them | cannot confirm they are the same person |
| class imbalance | not handled here; handled in training with positive-class weights | resampling would distort ranking evaluation |

All fitted statistics (vocabularies, means, standard deviations) come from the training split
(2008-05 to 2009-05) only and are stored in `data/processed/features/<set>_preprocessor.json`.

## Two views of the same data

- `x_num` (standardised floats) + `x_cat` (integer codes, 0 = rare/unseen) → embedding-based
  models (MLP with embeddings, FT-Transformer). Embedding sizes = `cardinalities`.
- `onehot()` = `x_num` + one-hot(`x_cat`) → logistic regression and gradient-boosted trees.

Each `<set>.npz` also stores `row_id`, `period` and `split` for every row (e.g. `period_test`).
These are **metadata for tracing predictions back to the original records, monthly evaluation and
the dashboard — never model inputs.**

## Feature sets

| set | numeric | categorical | one-hot width | role |
|---|---:|---:|---:|---|
| A_base | 5 | 10 | 64 | primary |
| A_no_month | 5 | 9 | 55 | primary without the period-like `month` |
| A_base_agebins / A_no_month_agebins | 5 | 11 / 10 | 75 / 66 | same + `age_group`, for logistic regression |
| B_lag1 / 2 / 3 | 9 | 10 | 68 | A + Eurostat/ECB series lagged 1–3 months |
| C_uci_macro | 10 | 10 | 69 | A + original UCI economic columns |
| D_macro_only | 5 | 0 | 5 | UCI economic columns only (no customer information) |

## Distribution diagnostics

`reports/preprocessing.md` lists, per split, the mean of each standardised numeric feature and the
share of validation / test rows outside the training range (raw scale).
