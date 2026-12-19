# Preprocessing (Step 3b)

Code: `src/bankcall/preprocess.py` · run: `uv run bankcall-preprocess` · full numbers:
`reports/preprocessing.md` · tests: `tests/test_preprocess.py`.

## Decisions

| issue (from `docs/eda.md`) | decision | why |
|---|---|---|
| `duration` known only after the call | never a feature; `TabularPreprocessor` refuses it (and `y`, `target`, raw `pdays`, time indices) | leakage (univariate AUC 0.89) |
| non-linear (U-shaped) age effect | `age_group` (10 bins) added by the `_agebins` feature-set suffix, for logistic regression | a linear model cannot represent a U shape from raw age |
| invalid inputs | `fit()` refuses empty data and any row whose `split` is not `train`; NaN **and ±inf** are rejected in `fit()` and `transform()`; external macro data must pass `macro_problems()` (all 4 series, no duplicate months, complete at lags 1–3) | guards against silent leakage or corrupt inputs in later code |
| `pdays = 999` means "never contacted" | `pdays_contacted` (0/1) + `days_since_prev` (0 when never contacted) | 999 is a code, not a number of days |
| `unknown` levels | kept as an ordinary category | carries signal (e.g. `default = unknown`: 4.6% vs 7.4%) |
| rare levels | levels with < 20 training rows → bucket 0 (`education=illiterate`, `default=yes`, `month=dec`) | avoids embeddings/one-hot columns learned from a handful of rows |
| levels unseen in training | same bucket 0 | later months can contain new levels (see `month` below) |
| skewed counts | `log1p` on `campaign`, `previous`, `days_since_prev` | long right tails |
| scaling | standardise numeric features with **training** mean/std | needed for neural nets; harmless for LR/GBDT |
| duplicates (12 rows) | kept; `--drop-duplicates` re-runs everything without them | cannot confirm they are the same person |
| class imbalance | not handled here; handled in training with positive-class weights | resampling would distort ranking evaluation |

All fitted statistics (vocabularies, means, standard deviations) come from the training split
(2008-05 to 2009-05) only and are stored in `data/processed/features/<set>_preprocessor.json`,
so the Streamlit app in Step 11 can apply exactly the same transformation.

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
| D_macro_only | 5 | 0 | 5 | UCI economic columns only — how far can "knowing the period" alone go? |

D vs A separates the macro/period signal from the customer signal: if D ranks almost as well as C,
the macro-augmented models are mainly identifying economic periods rather than promising customers.

## Two findings from preprocessing

**1. `month` is partly unseen in the later periods.** About 15% of validation rows and 15% of
test rows fall into the rare/unseen bucket for `month`: September never occurs in the training
period (2008-09 has no rows) and December has only 10 training rows. Together with the EDA
finding that `month` mostly identifies campaigns, this is a concrete reason to report
**A_no_month** next to A_base.

**2. The distribution shifts strongly; only the macro features require real extrapolation.**
Mean of each standardised feature (training mean = 0, training SD = 1):

| feature | val | test |
|---|---:|---:|
| pdays_contacted | +1.99 | +4.01 |
| previous | +1.18 | +2.49 |
| euribor3m (UCI) | −2.06 | −2.13 |
| nr.employed (UCI) | −2.65 | −3.89 |
| unemployment, lag 1 (Eurostat) | +3.00 | +4.63 |
| ECB Euribor, lag 1 | −2.16 | −2.30 |

A mean shift alone does not show that values leave the training range, so the report also gives
the training min/max and the share of later rows outside it (raw scale):

| feature | train range | val outside | test outside |
|---|---|---:|---:|
| age | 18 – 95 | 0.3% | 0.0% |
| previous | 0 – 3 | 0.1% | 4.4% |
| days_since_prev | 0 – 12 | 1.2% | 4.1% |
| pdays_contacted | 0 – 1 | 0% | 0% |
| euribor3m (UCI) | 1.24 – 5.05 | 77.3% | **100%** |
| nr.employed (UCI) | 5099.1 – 5228.1 | **100%** | **100%** |
| emp.var.rate (UCI) | −1.8 – 1.4 | **100%** | 0% |
| unemployment, lag 1 | 9.0 – 10.8 | **100%** | **100%** |
| ECB Euribor, lag 1 | 1.42 – 5.11 | **100%** | **100%** |

- **Customer and previous-contact features** stay almost entirely inside the training range. The
  large mean shift of `pdays_contacted` (+4 SD) is a change in *composition* (many more
  re-contacted customers in 2010), not values the model has never seen.
- **Economic features** are largely or entirely outside the training range in the later periods,
  so models using them (B, C, D) must **extrapolate**. Neural networks and trees behave differently
  there (a tree predicts a constant beyond the last split), which matters when interpreting B, C
  and D results.
