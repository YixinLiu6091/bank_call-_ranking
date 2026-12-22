# Exploratory data analysis

Run: `uv run bankcall-eda`. Output: `reports/eda.md` (tables) and `reports/figures/eda/` (figures).

## Design

- Feature-level statistics (rates by category, mutual information, univariate AUC, correlations) are
  computed on the **training period only** (2008-05 – 2009-05), so that exploring the data does not
  use information from the validation / test months.
- Plots about time and the economic environment (class balance per split, monthly rates, interest-rate
  bins, previous-campaign outcome by period) use all periods. The use of later-period labels in these
  plots is recorded in `docs/experiment_protocol.md`.
- `duration` is excluded everywhere except a leakage check.

## Figures

| file | content |
|---|---|
| `01_class_balance.png` | subscription rate overall and per split |
| `02_age.png` | age distribution and subscription rate by age group |
| `03_job.png` | subscription rate by job |
| `04_education.png` | subscription rate by education |
| `05_poutcome.png` | rate by previous-campaign outcome, training vs later months |
| `06_euribor.png` | rate by Euribor level |
| `07_correlation.png` | correlation of numeric features (training period) |
| `08_time_trend.png` | monthly rate, Euribor and call volume |

## Decisions passed to preprocessing

- `pdays = 999` → binary flag + days since previous contact.
- `unknown` kept as its own category; rare levels merged.
- Age kept numeric, plus age bins for logistic regression.
- Positive-class weighting treated as a tuned factor (E1 / E2), not a default.
- Evaluation with ranking metrics (global and monthly Precision@10%, lift, average precision).
