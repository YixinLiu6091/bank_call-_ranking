# Neural models (Steps 7–8)

Code: `src/bankcall/models/` (architectures), `src/bankcall/train.py` (training loop),
`src/bankcall/deep_models.py` (experiments). Tests: `tests/test_models.py`, `tests/test_train.py`.
Protocol: `docs/experiment_protocol.md` (change 3 describes the seed / feature-set budget).

## Models

**MLP with categorical embeddings** (`models/mlp.py`)

```
x_num (standardised) ───────────────┐
x_cat → one embedding table / column ┴→ concat → [Linear → ReLU → Dropout] × L → Linear → logit
```

The standard neural baseline for tabular data: each categorical column gets a learned embedding
(code 0 = shared rare/unseen bucket from the preprocessor), concatenated with the numeric features.

**FT-Transformer** (`models/ft_transformer.py`, Gorishniy et al., 2021)

```
feature tokenizer: numeric j → x_j·W_j + b_j ; categorical j → E_j[x_j] + b_j      (d-dim tokens)
append [CLS] → L × pre-norm Transformer block (multi-head self-attention + ReGLU FFN) → [CLS]
→ LayerNorm → ReLU → Linear → logit
```

Every feature becomes a token, so attention can model interactions between any pair of features
(e.g. age × previous outcome, or customer × economic context). Defaults follow the paper: ReGLU
feed-forward with hidden size 4/3·d, FFN dropout 0.1, no residual dropout, no attention LayerNorm in
the first block, 4 heads.

Both models reuse the existing `TabularPreprocessor` (fitted on the training split only) and read
`x_num` / `x_cat` directly, so the neural and baseline models see exactly the same information.

## Training (`train.py`)

- `BCEWithLogitsLoss`; **E1** unweighted vs **E2** `pos_weight = n_neg / n_pos` (≈ 13.9), as a tuned factor.
- AdamW, batch size 512, shuffling with a seeded generator.
- Early stopping on validation monthly Precision@10% (tie-break AP), patience 5, at most 50 epochs;
  the weights of the best epoch are restored. Training curves are stored per epoch.

## Search space (from the protocol)

| model | grid (× E1/E2) | configs |
|---|---|---:|
| MLP | embedding dim {8, 16} × hidden {(128,128), (256,128)} × dropout {0.1, 0.3} × weight decay {1e-5, 1e-4}; lr 1e-3 | 32 |
| FT-Transformer | d_token {32, 64} × blocks {2, 3} × attention dropout {0.1, 0.2} × lr {1e-4, 3e-4}; weight decay 1e-5 | 32 |

Per (model, feature set): 32 configurations with seed 0 → selection (0.5 pp tolerance, tie-break AP) →
selected configuration retrained with seeds 1 and 2. Feature sets: A_base, A_no_month, B_lag1,
C_uci_macro, D_macro_only.

## How to run

```bash
uv run bankcall-deep tune --quick     # ~1 min smoke test (A_base, 2 configs, 3 epochs)
uv run bankcall-deep tune             # full search, validation only; resumable
uv run bankcall-deep test             # once tuning is complete: test scores + paired tests
uv run bankcall-deep rolling          # rolling-origin blocks with the frozen configurations
uv run bankcall-deep curves           # training-curve figures (validation only)
```

- `tune` saves after every (model, feature set), so it can be interrupted and restarted. A pair is
  skipped only if its three seed weights, its preprocessor and a provenance file (`*_meta.json`)
  matching the frozen configuration exist. `--force` re-runs the grid and *replaces* that pair's rows
  in the result files. It can also be run in parts, e.g. `--models mlp` or `--feature-sets A_base`.
- **Fresh clone.** `reports/results/deep_selected.json` (the frozen selection) is in git, the weights are
  not. `uv run bankcall-deep tune` then retrains each frozen configuration for the three seeds — no
  grid search, frozen result files untouched — after which `test` and `rolling` can be run. Retrained
  networks are not bit-identical to the original run (see Reproducibility).
- `test` writes the official results only for the complete design (both models × five feature sets,
  baseline predictions present, 8 primary tests); any partial run writes to `reports/results/partial/`.
- `rolling` refits each frozen configuration on every rolling block's history for the fixed number of
  epochs restored in tuning (per seed) and averages the three seeds; the evaluated block is never used
  for early stopping.
- Rough cost on a 2-core cloud CPU: MLP ≈ 0.8 s/epoch, FT-Transformer 2–9 s/epoch depending on size,
  i.e. about 4 hours for the full search; a recent laptop is several times faster.
- `test` refuses to run until every requested pair has been tuned, so test results cannot influence
  any configuration choice.

Outputs: `reports/results/deep_selected.json`, `deep_val.csv`, `deep_curves.csv` (training curves),
`deep_test.csv`, `deep_test_seeds.csv`, `deep_paired.csv`, `reports/deep_models.md`,
`reports/figures/deep_test.png`; weights in `models/deep/` (not in git).

## Reproducibility

Neural results are not bit-identical across machines (different CPU instruction sets / threading change
floating-point summation order), unlike the logistic-regression baseline. This is why the protocol uses
three seeds and reports their spread, and why the comparison uses the seed ensemble. Use the default
`--device cpu`; `mps` / `cuda` are available but less reproducible.

## Results

Tuning was committed before the test stage was run (commit `77093bb`), so every configuration was
fixed on validation data only. Full tables: `reports/deep_models.md`; raw results:
`reports/results/deep_*.csv`.

### Selected configurations (validation)

| feature set | MLP: val monthly P@10% (3 seeds) | FT-Transformer: val monthly P@10% (3 seeds) |
|---|---:|---:|
| A_base | 66.6% ± 1.9 | 64.4% ± 2.8 |
| A_no_month | 66.1% ± 1.4 | 65.5% ± 1.8 |
| B_lag1 | 66.6% ± 1.5 | 66.3% ± 0.9 |
| C_uci_macro | 66.1% ± 0.9 | 66.9% ± 1.6 |
| D_macro_only | 39.6% ± 3.9 | 41.3% ± 2.2 |

(random calling on validation: 39.1%). Three of the five selected MLPs use the larger embedding (16)
and hidden layers (256, 128); three of the five FT-Transformers use d_token = 64 and three use 2 blocks.
The unweighted loss E1 is selected four times and the weighted E2 six times.

### Test (2010), monthly Precision@10% — neural = mean of the 3 seeds' probabilities

![](../reports/figures/deep_test.png)

| feature set | logistic regression | GBDT | MLP [95% CI] | FT-Transformer [95% CI] |
|---|---:|---:|---:|---:|
| A_base | 75.8% | 76.8% | 80.6% [76.3, 86.7] | 79.1% [73.0, 83.4] |
| A_no_month | 79.1% | 68.7% | 81.0% [76.3, 86.3] | 73.0% [67.8, 79.6] |
| B_lag1 | 78.7% | 82.0% | 82.0% [75.8, 86.7] | 76.8% [71.6, 82.9] |
| C_uci_macro | 76.3% | 83.9% | 78.2% [72.5, 84.4] | 76.3% [70.1, 82.0] |
| D_macro_only | 56.0% | 52.2% | 56.0% [49.9, 62.0] | 46.9% [40.7, 53.5] |

Random calling: 52.2%. Per-seed spread (SD over seeds) is 0.7–2.4 pp for the MLP and 1.3–4.5 pp for the
FT-Transformer.

### Primary comparisons (8 tests, Holm–Bonferroni)

| feature set | comparison | A − B [95% CI] | p | p (Holm) |
|---|---|---:|---:|---:|
| A_base | MLP − logistic regression | +4.7 pp [−0.5, +10.0] | 0.102 | 0.714 |
| A_base | MLP − GBDT | +3.8 pp [−1.7, +11.2] | 0.166 | 0.996 |
| A_base | FT − logistic regression | +3.3 pp [−4.3, +8.1] | 0.641 | 1.000 |
| A_base | FT − GBDT | +2.4 pp [−4.7, +9.0] | 0.643 | 1.000 |
| A_no_month | MLP − logistic regression | +1.9 pp [−1.9, +8.5] | 0.272 | 1.000 |
| A_no_month | MLP − GBDT | +12.3 pp [+3.3, +19.0] | 0.008 | 0.064 |
| A_no_month | FT − logistic regression | −6.2 pp [−10.9, +1.9] | 0.190 | 0.996 |
| A_no_month | FT − GBDT | +4.3 pp [−4.7, +11.8] | 0.388 | 1.000 |

### Findings

**1. RQ1 — no neural model significantly outperforms the baselines.** None of the eight primary
comparisons is significant after Holm correction. The closest is MLP vs GBDT on A_no_month
(+12.3 pp, unadjusted p = 0.008, Holm p = 0.064). Against logistic regression, the MLP's advantage on
A_base (+4.7 pp) has an interval that includes 0. Under strict pre-call information and a chronological
evaluation spanning 2008–2010 (trained on earlier months, tested on a later period with strong distribution
shift), the results provide insufficient evidence that modern tabular deep learning consistently outperforms
a regularised logistic regression on this public dataset — which is not the same as showing that it cannot.

**2. The MLP is the strongest model by point estimate, but only marginally.** It has the highest monthly
Precision@10% on A_base, A_no_month and B_lag1 (80.6–82.0%), and on A_no_month the best global
Precision@10% (80.6%) and the best AP of all models (0.718 vs 0.710 for logistic regression). Its
differences from logistic regression are small and not significant on either metric (global: +1.0 to
+1.9 pp).

**3. No stable advantage of the FT-Transformer over the MLP was observed.** It is below the MLP on every customer-based
feature set (e.g. A_no_month −8.1 pp, unadjusted p = 0.017, Holm p = 0.59) and varies more between seeds.
With ~15 mostly categorical features, ~36k training rows and a strong temporal shift, attention over
feature tokens brings no measurable benefit — consistent with the benchmarks of Grinsztajn et al. (2022)
and Shwartz-Ziv & Armon (2022).

**4. Smooth models rank across months better than trees.** On the global metric both neural models are
similar to logistic regression and far above GBDT on A_base and B_lag1 (+16.0 to +18.9 pp, Holm p = 0.042, the smallest value resolvable for 42 tests with 2,000 resamples).
This matches the baseline finding that GBDT's global ranking is the weakest; a possible explanation is
again that trees fit period-specific patterns and cannot extrapolate.

**5. Macro information does not help the neural models; on its own it does not predict.** MLP: A_base
80.6% → B_lag1 82.0% / C 78.2%; FT: 79.1% → 76.8% / 76.3% (none tested as significant in the exploratory
family). Macro-only models are at or below random calling (MLP 56.0%, FT 46.9% vs 52.2%). The macro-only
MLP and logistic regression produce exactly the same top-10% selections: with features that are constant
within a month except for the daily Euribor, both reduce to the same within-month ordering.

**6. The models peak after one to a few epochs.** The restored best epoch is 1–4 for the MLP and 1–7 for
the FT-Transformer (`reports/figures/deep_curves_A_base.png`): training loss keeps falling while
validation precision drops, i.e. the networks progressively fit 2008-specific patterns that do not hold
in 2009. Early stopping on the later validation period is therefore essential, and it parallels GBDT
always selecting the fewest boosting rounds.

![](../reports/figures/deep_curves_A_base.png)

### Robustness over time (rolling origin, RQ2)

`uv run bankcall-deep rolling` refits each frozen configuration on every block's history for the fixed
number of epochs restored in tuning (per seed; no early stopping on the evaluated block) and averages the
three seeds. Full table, including the baselines: `reports/deep_rolling.md`.

Mean monthly lift over the three out-of-sample 2010 blocks:

| feature set | logistic regression | GBDT | MLP | FT-Transformer |
|---|---:|---:|---:|---:|
| A_base | 1.51 | 1.57 | 1.59 | 1.47 |
| A_no_month | 1.49 | 1.49 | 1.54 | 1.50 |
| C_uci_macro | 1.52 | 1.48 | 1.60 | 1.60 |
| D_macro_only | 1.07 | 0.97 | 0.90 | 0.98 |

- Every customer-based model beats random calling in every block, including the two development
  blocks (lowest monthly lift 1.31), so the ranking ability is stable over time.
- The MLP has the highest (or joint highest) mean out-of-sample lift on each customer-based feature set,
  but the margin over the best baseline is only 0.02–0.08, and no model leads in every block (e.g. GBDT is
  best in 2010-03–05 on A_base, logistic regression in 2010-06–08). Per-block intervals are not computed;
  with 635–773 calls per block these differences are within noise.
- The FT-Transformer does not consistently beat the MLP (equal on C, lower on A_base and A_no_month).
- Macro-only models stay close to random in every block (mean lift 0.90–1.07).

This agrees with the primary test result: neural models are competitive and the MLP is marginally ahead,
but there is no clear, consistent advantage over well-tuned baselines.

### Limitations

- Small test set (2,058 calls, 13–32 calls per month in the top 10%): differences of a few points cannot
  be distinguished; the study has limited power to detect a modest neural advantage.
- One seed for the grid search (compute budget, protocol change 3); selection is noisy because validation
  candidates often differ by a single call.
- Neural results are not bit-identical across machines; the reported numbers come from the tuning run on
  the author's laptop (CPU).
