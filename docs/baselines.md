# Baselines

Code: `src/bankcall/baselines.py` · run: `uv run bankcall-baselines` (about 3–4 minutes) ·
protocol: `docs/experiment_protocol.md` · tests: `tests/test_baselines.py`.

## Models

| model | implementation | input | grid (× E1 / E2 loss) |
|---|---|---|---|
| random ranking | analytic expectation | – | – |
| logistic regression | scikit-learn, L2, `newton-cholesky`, tol 1e-12 | one-hot of the `_agebins` feature set | C ∈ {0.01, 0.1, 1, 10} |
| gradient-boosted trees | scikit-learn `HistGradientBoostingClassifier`, native categorical, no internal early stopping | x_num + x_cat | learning_rate ∈ {0.05, 0.1}, max_leaf_nodes ∈ {15, 31}, max_iter ∈ {100, 200, 300} |

E1 = unweighted loss, E2 = `class_weight="balanced"`.

## Procedure

1. For each model and feature set (A_base, A_no_month, B_lag1–3, C_uci_macro, D_macro_only): fit the
   preprocessor on the training split and train every grid configuration.
2. Select on validation monthly Precision@10% (configurations within 0.5 pp of the best are tied;
   tie-break validation average precision).
3. Score the selected configuration once on the test split: global and monthly Precision@10% and lift,
   average precision, 95% bootstrap intervals (resampling calls within months).
4. Paired bootstrap comparisons between models and feature sets (Holm–Bonferroni, exploratory family).
5. Rolling origin: refit the selected configuration on each block's history and evaluate the block.

## Outputs

| file | content |
|---|---|
| `reports/baselines.md` | all tables |
| `reports/results/baselines_val.csv` | every configuration, validation metrics |
| `reports/results/baselines_test.csv` | selected configurations, test metrics and intervals |
| `reports/results/baselines_paired.csv` | paired comparisons |
| `reports/results/baselines_rolling.csv` | rolling-origin blocks |
| `reports/figures/baselines_test.png` | test monthly Precision@10% by model and feature set |
| `data/processed/predictions/<model>__<set>.parquet` | validation and test scores (not in git) |
