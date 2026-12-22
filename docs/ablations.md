# Ablations and sensitivity analyses

Code: `src/bankcall/ablations.py` · run: `uv run bankcall-ablations` (about 4 minutes; after
`bankcall-baselines` and `bankcall-deep test`) · output: `reports/ablations.md`,
`reports/results/ablation_*.csv`. Nothing is retrained.

| analysis | data | method | output file |
|---|---|---|---|
| loss E1 vs E2 | validation | pairs of grid configurations that differ only in the loss (seed 0); mean difference and share of pairs where E2 is better, for monthly Precision@10% and AP | `ablation_loss.csv` |
| seed stability | validation and test | mean, SD and range over the 3 seeds of each selected neural configuration | `ablation_seeds.csv` |
| single-seed sensitivity | test | the 8 primary comparisons with the neural model represented by the seed ensemble, the seed mean, and the worst / best seed | `ablation_single_seed_sensitivity.csv` |
| lift intervals | test | 95% bootstrap intervals (1,000 resamples within months) for monthly / global Precision@10%, lift and AP, every model and feature set | `ablation_test_lift_ci.csv` |
| feature-set comparisons | test | within each model: A_no_month vs A_base, B_lag1 vs A_base, C vs A_base, C vs D; paired bootstrap (2,000 resamples), one exploratory family, Holm–Bonferroni | `ablation_feature_sets.csv` |

Bootstrap p-values use the finite-sample (+1) correction (`bankcall.metrics.paired_bootstrap`); values at
the resolution limit are printed as "<0.001".
