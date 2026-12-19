# Preprocessing (Step 3b)

Code: `src/bankcall/preprocess.py` · run: `uv run bankcall-preprocess` · full numbers:
`reports/preprocessing.md` · tests: `tests/test_preprocess.py`.

## Decisions

| issue (from `docs/eda.md`) | decision | why |
|---|---|---|
| `duration` known only after the call | never a feature; `TabularPreprocessor` refuses it (and `y`, `target`, raw `pdays`, time indices) | leakage (univariate AUC 0.89) |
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

## Feature sets

| set | numeric | categorical | one-hot width | role |
|---|---:|---:|---:|---|
| A_base | 5 | 10 | 64 | primary |
| A_no_month | 5 | 9 | 55 | primary without the period-like `month` |
| B_lag1 / 2 / 3 | 9 | 10 | 68 | A + Eurostat/ECB series lagged 1–3 months |
| C_uci_macro | 10 | 10 | 69 | A + original UCI economic columns |

## Two findings from preprocessing

**1. `month` is partly unseen in the later periods.** About 15% of validation rows and 15% of
test rows fall into the rare/unseen bucket for `month`: September never occurs in the training
period (2008-09 has no rows) and December has only 10 training rows. Together with the EDA
finding that `month` mostly identifies campaigns, this is a concrete reason to report
**A_no_month** next to A_base.

**2. The later periods lie far outside the training range.** Mean of each standardised feature
(training mean = 0, training SD = 1):

| feature | val | test |
|---|---:|---:|
| pdays_contacted | +1.99 | +4.01 |
| previous | +1.18 | +2.49 |
| euribor3m (UCI) | −2.06 | −2.13 |
| nr.employed (UCI) | −2.65 | −3.89 |
| unemployment, lag 1 (Eurostat) | +3.00 | +4.63 |
| ECB Euribor, lag 1 | −2.16 | −2.30 |

Customer features such as age and campaign move by about 0.3 SD, but previous-contact features
move by 2–4 SD (many more re-contacts in 2010), and the economic features by 2–4.6 SD. Any model
using the macro columns has to **extrapolate** to economic conditions never seen in training,
which neural networks and trees handle differently (trees predict a constant beyond the training
range). This is worth discussing when interpreting B and C results.
