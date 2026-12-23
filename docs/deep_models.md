# Neural models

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
- **Fresh clone.** The frozen selection (`reports/results/deep_selected.json`) and the final weights
  (`models/deep/`) are in git, so `uv run bankcall-deep test` can be run directly; `tune` verifies the
  weights and skips every pair. If the weights are removed, `tune` retrains each frozen configuration for
  the three seeds (no grid search, frozen result files untouched); retrained networks are not
  bit-identical to the original run (see Reproducibility).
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
`reports/figures/deep_test.png`; weights in `models/deep/` (committed, with preprocessor and `*_meta.json` provenance).

## Reproducibility

Neural results are not bit-identical across machines (different CPU instruction sets / threading change
floating-point summation order), unlike the logistic-regression baseline. This is why the protocol uses
three seeds and reports their spread, and why the comparison uses the seed ensemble. Use the default
`--device cpu`; `mps` / `cuda` are available but less reproducible.

## Results files

Validation selection: `reports/results/deep_selected.json`, `deep_val.csv`, `deep_curves.csv`.
Test: `reports/deep_models.md`, `reports/results/deep_test.csv`, `deep_test_seeds.csv`, `deep_paired.csv`,
`reports/figures/deep_test.png`. Rolling origin: `reports/deep_rolling.md`, `reports/results/deep_rolling.csv`.
Training curves: `reports/figures/deep_curves_A_base.png`, `deep_curves_A_no_month.png`.
