# Exploratory sequence experiment (customer MLP + macroeconomic LSTM)

Code: `src/bankcall/sequence_experiment.py`, `src/bankcall/models/macro_lstm.py` ·
tests: `tests/test_sequence.py` · output: `reports/sequence_experiment.md`, `reports/results/sequence_*.csv`,
`reports/results/sequence_selected.json`.

```bash
uv run bankcall-sequence tune    # validation only (needs data/external/macro_monthly.csv: uv run bankcall-macro)
uv run bankcall-sequence test    # scores the frozen selection once on the test months
```

**Status: post-hoc, exploratory.** Added after the main test results were known; it is not part of
`docs/experiment_protocol.md`, does not change the primary family, and its comparisons are Holm-corrected
as a separate family.

## Architecture

```
previous W months of macro series (t-W ... t-1) -> LSTM encoder -> temporal representation h_t ─┐
customer numeric features + categorical embeddings (feature set A_base) ─────────────────────────┴-> MLP -> logit
```

- Macro series: unemployment, HICP inflation, consumer confidence, 3-month Euribor (`data/external/macro_monthly.csv`).
- The window ends one month before the call month (same availability assumption as feature set B_lag1).
- Each series is standardised with the mean and SD of the months covered by the training windows only.
- One window per calendar month; the LSTM runs once per month and its output is looked up by a month index
  (passed as the last column of `x_num`, never used as a numeric feature).
- Customer branch architecture and optimiser settings are copied from the frozen MLP A_base selection; window
  length, LSTM hidden size and loss weighting are selected on validation (the frozen MLP A_base uses E1, the selected
  hybrid uses E2), so a difference from the MLP is not attributable to the sequence branch alone.

## Search and evaluation

| item | setting |
|---|---|
| grid (seed 0) | LSTM hidden size {16, 32} × window {6, 12} months × loss {E1, E2} = 8 configurations |
| training | AdamW, early stopping on validation monthly Precision@10% (patience 5, max 50 epochs) |
| selection | same rule as the other models (0.5 pp tolerance, tie-break AP) |
| final model | seeds 0, 1, 2; mean of predicted probabilities |
| test metrics | monthly / global Precision@10%, lift, AP, 1,000 bootstrap resamples within months |
| comparisons | paired bootstrap (2,000) vs MLP A_base, MLP B_lag1, logistic regression A_base, GBDT A_base; Holm within this family |

## Constraint

The training period spans 13 calendar months, but only 10 contain calls, so there are 10 distinct training
windows (validation 7, test 9). All customers in a month
share the same window, so the sequence branch can change the within-month ranking only through its interaction
with customer features.
