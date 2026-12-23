# Experiment protocol (frozen before any test-set evaluation)

Written on 2026-12-19, before any model was scored on the test split. Any later deviation will
be listed in the "Changes" section at the bottom with its reason.

Note: before this protocol was written, some exploratory plots (class balance per split, monthly rates,
interest-rate bins, previous-campaign outcome by period) used labels from the validation and test months;
feature-level statistics used the training period only. No model had been fitted or scored on those months.

## Data splits

**Primary chronological split** (`bankcall.data.SPLIT`)

| split | periods | rows | base rate |
|---|---|---:|---:|
| train | 2008-05 – 2009-05 | 36,224 | 6.7% |
| val | 2009-06 – 2009-12 | 2,906 | 39.1% |
| test | 2010-03 – 2010-11 | 2,058 | 52.1% |

- Preprocessing statistics are fitted on train only. Model and hyper-parameter selection use val
  only. The test split is scored once per selected configuration.

**Rolling-origin robustness check** (`bankcall.data.ROLLING_BLOCKS`): five evaluation blocks
(2009-06–08, 2009-09–12, 2010-03–05, 2010-06–08, 2010-09–11). For each block, preprocessing and
model are refitted on *all* months before the block (expanding window) and evaluated on the
block. Hyper-parameters are **fixed** to the configuration selected on the primary validation
split; nothing is tuned on the blocks.

## Feature sets (`bankcall.preprocess.feature_columns`)

A_base (primary), A_no_month, B_lag1/2/3, C_uci_macro, D_macro_only. Logistic regression uses
the `_agebins` variant of each set that contains `age`.

## Models

| model | implementation | input | search space |
|---|---|---|---|
| random ranking | analytic expectation | – | – |
| logistic regression | scikit-learn, L2, newton-cholesky (tol 1e-12) | one-hot | C ∈ {0.01, 0.1, 1, 10} |
| gradient-boosted trees | scikit-learn `HistGradientBoostingClassifier`, native categorical, no internal early stopping | x_num + x_cat | learning_rate ∈ {0.05, 0.1}, max_leaf_nodes ∈ {15, 31}, max_iter ∈ {100, 200, 300} |
| MLP (Step 7) | PyTorch, categorical embeddings | x_num + x_cat | embedding dim ∈ {8, 16}; hidden ∈ {(128, 128), (256, 128)}; dropout ∈ {0.1, 0.3}; AdamW lr 1e-3, weight decay ∈ {1e-5, 1e-4}; ≤ 50 epochs, early stopping (patience 5) on the selection metric |
| FT-Transformer (Step 7) | PyTorch (Gorishniy et al., 2021) | x_num + x_cat | d_token ∈ {32, 64}; blocks ∈ {2, 3}; 4 heads; attention dropout ∈ {0.1, 0.2}; AdamW lr ∈ {1e-4, 3e-4}, weight decay 1e-5; ≤ 50 epochs, early stopping (patience 5) |

Neural models: batch size 512, BCEWithLogitsLoss; hyper-parameters are searched with seed 0 and the
selected configuration is retrained with seeds 1 and 2 (see change 3). Feature sets for the neural
models: A_base, A_no_month, B_lag1, C_uci_macro, D_macro_only.

**Loss / class weighting** is a factor in every model, not an assumption:
E1 = unweighted loss, E2 = positive class weighted by n_neg / n_pos of the training data
(`class_weight="balanced"` in scikit-learn, `pos_weight` in PyTorch).

## Selection and reporting

- **Selection metric:** validation *monthly* Precision@10% (top 10% within each month, pooled;
  `bankcall.metrics.evaluate`). Configurations within **0.5 percentage points** of the best value
  are treated as tied (about one call on the validation split) and the tie is broken by validation
  average precision (AP). Chosen jointly over hyper-parameters and E1/E2 for each (model, feature set).
- **Reported on test** for the selected configuration of each (model, feature set): global and
  monthly Precision@10% and Lift@10%, average precision (AP; no-skill reference = base rate), each
  next to the random baseline of the same split, with 95% bootstrap intervals (resampling calls
  within each month, 1,000 resamples). Model differences are tested with a **paired bootstrap**
  (same resampled calls for both models, 2,000 resamples). Intervals describe uncertainty
  conditional on the observed months, assuming calls are roughly independent within a month
  (no client IDs, so no customer-level cluster bootstrap).
- **Rolling-origin blocks** that fall inside the validation period (2009-06–08, 2009-09–12) are
  reported as *development-period diagnostics*, because the hyper-parameters were selected on that
  period; only the three 2010 blocks are true out-of-sample evaluations.
- Accuracy and calibrated probabilities are not reported.
- **Primary comparison (RQ1):** neural model (MLP, FT-Transformer) vs logistic regression and vs GBDT
  on the *same* feature set, for A_base and A_no_month, on test monthly Precision@10% — 8 paired
  tests, Holm–Bonferroni corrected as one family. Neural test scores = mean of the 3 seeds'
  probabilities (per-seed mean ± SD also reported).
- **Exploratory:** all other comparisons (global metric, other feature sets, MLP vs FT-Transformer,
  feature-set comparisons) — Holm–Bonferroni within the exploratory family; interpreted as
  suggestive. **RQ2:** rolling-origin blocks. **RQ3:** A vs B vs C vs D.

## Changes

1. **2026-12-19, tie handling in Precision@k.** A smoke-test run (`--quick`, small grid) showed
   that macro-only models give (almost) the same score to every call in a month, so the top-10%
   depended on the row order of the file. Precision@k now uses the expected number of hits under
   random tie-breaking (`bankcall.metrics.expected_hits`). This is a correction to the metric
   definition; no feature set, model family, search space or selection rule was changed. The
   smoke-test numbers are discarded.
2. **2026-12-19, after the first full baseline run (commit `6c1b793`), following a methodological
   review.** Test results of that run had been seen; none of the changes below was chosen to
   improve a test score, and the first-run results remain in the git history.
   - *Selection tolerance.* The same code gave different selected logistic-regression
     configurations on two machines (macOS vs Linux, different numpy / scikit-learn builds): the
     validation monthly Precision@10% of the candidates differed by one call (65.19% vs 65.53%), and the
     choice of C flipped. Near-ties (< 0.5 pp) are now broken by validation AP. The root cause was that
     the lbfgs solver stopped before full convergence (75 iterations, coefficients still changing in
     the 6th decimal), so different BLAS builds ended at slightly different points; logistic regression
     now uses the second-order `newton-cholesky` solver (tol 1e-12), which reaches the unique L2
     optimum in 6–7 iterations. Same model and penalty grid; only the numerical solver changed.
   - *GBDT early stopping.* The internal early-stopping split was a random 10% of training rows,
     which ignores time order. It is switched off and the number of boosting rounds
     (100 / 200 / 300) is selected on the chronological validation split instead.
   - *Reporting.* Paired bootstrap tests added; bootstrap resamples raised to 1,000 (CIs) / 2,000
     (paired tests); rolling blocks inside the validation period labelled as development diagnostics;
     "PR-AUC" renamed to average precision (AP) to match the computation.
3. **2026-12-19, before any full neural-model tuning** (after an external review of Step 6).
   - *Compute budget.* Training every neural configuration with 3 seeds on every feature set would
     mean more than 1,300 runs on a laptop CPU. The grid is now searched with seed 0 only, and the
     selected configuration is retrained with seeds 1 and 2; neural models use five feature sets
     (B_lag2 and B_lag3 dropped). Grids, loss factor, early-stopping rule and selection rule are unchanged.
   - *Multiple comparisons.* Holm–Bonferroni correction with an explicit primary family (8 tests,
     defined above) and an exploratory family; the 24 baseline comparisons are exploratory.
   - *Smoke test.* To check the pipeline, a 3-epoch run with 2 configurations on A_base was pushed
     through both stages, including the test stage, in a temporary directory. Those numbers are
     discarded and were not used for any decision.
4. **2026-12-19, after the neural test evaluation (commit `cc1b327`), following a code review.**
   No configuration, test result or selection is changed.
   - *Rolling origin for neural models (RQ2).* The frozen configurations are refitted on each
     rolling block's history for a **fixed number of epochs** — the restored best epoch of each seed
     in the tuning run — and the 3 seeds' probabilities are averaged. Early stopping on the evaluated
     block would leak information and is not used. Blocks and feature sets are the same as for the
     baselines (A_base, A_no_month, C_uci_macro, D_macro_only).
   - *Official vs partial test runs.* The test stage writes official results only when all models,
     all five neural feature sets and all baseline predictions are present, and checks that the
     primary family contains its 8 pre-specified tests; partial runs go to `reports/results/partial/`.
   - *Reproducibility.* At the time of this change the weights were not in git (they are committed since
     change 6). Without them, the tune stage retrains the *frozen* configurations (3 seeds) instead of
     skipping or re-running the grid; a pair is skipped only if weights, preprocessor and a provenance
     file matching the frozen configuration exist.
5. **2026-12-22, following a second code review.** No model, configuration or prediction is changed.
   - *Bootstrap p-values.* Paired-bootstrap p-values now use the finite-sample (+1) correction,
     p = 2·min(k≤0 + 1, k≥0 + 1)/(n + 1), so they are never reported as 0; values at the resolution limit
     are shown as "<0.001". The baseline and neural test reports are regenerated from the frozen
     models/predictions with this definition (Holm-adjusted values change slightly; with 2,000 resamples
     the smallest possible Holm p in a family of m tests is m·2/2,001).
   - *Lift intervals.* Bootstrap intervals now also cover monthly and global lift.
   - *Checkpoint fingerprints.* Each checkpoint's provenance file records the best epoch per seed and
     SHA-256 fingerprints of every weight file, the fitted preprocessor and the raw data, plus the code
     commit and PyTorch version; the test stage refuses checkpoints that do not verify (including a
     preprocessor refitted from the current data that differs from the saved one). Weights trained
     before this change were fingerprinted afterwards (`bankcall-deep fingerprint`), which is noted in
     their provenance files.
   - *Partial rolling runs* write to `reports/results/partial/`, like partial test runs.
   - *Additional exploratory analyses* (`bankcall-ablations`): E1 vs E2 on validation, seed stability and
     single-seed sensitivity, lift intervals for every model, and 32 within-model feature-set comparisons
     (one exploratory family, Holm–Bonferroni).
6. **2026-12-23.** No model, configuration or prediction of the main experiments is changed.
   - *Weights committed.* The final checkpoints (`models/deep/`, `models/sequence/`, about 8 MB) are now in
     git with their preprocessors and provenance files, so a fresh clone can verify them and score the
     test months without retraining; smoke-test weights (`*_quick.pt`) stay out of git.
   - *Post-hoc sequence experiment.* An exploratory customer MLP + macroeconomic LSTM was added after the
     test results above were known. It is not part of this protocol, has its own Holm family and is
     documented in `docs/sequence_experiment.md`.

