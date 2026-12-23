# Exploratory sequence experiment: customer MLP + macro LSTM

**Post-hoc and exploratory**: designed after the main test results were seen; not part of the pre-specified protocol. Comparisons below form their own Holm family.

Selected configuration: `E2 lstm_hidden=16, window=6` (customer branch = frozen MLP A_base settings {'emb_dim': 16, 'hidden': [256, 128], 'dropout': 0.1, 'lr': 0.001, 'weight_decay': 1e-05}); 8 configurations tried with seed 0; macro window ends 1 month before the call month.

Window length, LSTM hidden size and loss weighting were selected on validation; the frozen MLP A_base uses the unweighted loss (E1), so differences from the MLP are not due to the sequence branch alone. Distinct macro windows: 10 training months with calls (of 13 calendar months), 7 validation, 9 test.

## Validation (seed 0 grid, then seeds 1-2 for the selection)

| config | seed | best epoch | monthly P@10% | AP |
|---|---:|---:|---:|---:|
| E1 lstm_hidden=16, window=6 | 0 | 4 | 0.652 | 0.509 |
| E1 lstm_hidden=16, window=12 | 0 | 2 | 0.655 | 0.523 |
| E1 lstm_hidden=32, window=6 | 0 | 2 | 0.655 | 0.529 |
| E1 lstm_hidden=32, window=12 | 0 | 2 | 0.648 | 0.528 |
| E2 lstm_hidden=16, window=6 | 0 | 2 | 0.679 | 0.507 |
| E2 lstm_hidden=16, window=12 | 0 | 2 | 0.676 | 0.505 |
| E2 lstm_hidden=32, window=6 | 0 | 2 | 0.676 | 0.494 |
| E2 lstm_hidden=32, window=12 | 0 | 2 | 0.676 | 0.495 |
| E2 lstm_hidden=16, window=6 | 1 | 2 | 0.686 | 0.500 |
| E2 lstm_hidden=16, window=6 | 2 | 1 | 0.669 | 0.526 |

## Test (seed ensemble, 95% bootstrap CI within months)

| metric | value | 95% CI |
|---|---:|---|
| monthly_precision | 0.801 | [0.749, 0.858] |
| monthly_lift | 1.535 | [1.436, 1.649] |
| global_precision | 0.791 | [0.728, 0.840] |
| global_lift | 1.518 | [1.398, 1.619] |
| ap | 0.697 | [0.668, 0.729] |

Per seed monthly P@10%: 0.815, 0.801, 0.777

## Paired comparisons (2,000 paired bootstrap resamples; Holm within this table)

| A | B | metric | diff (pp) | 95% CI (pp) | p | Holm p |
|---|---|---|---:|---|---:|---:|
| mlp_lstm (A_base) | mlp (A_base) | monthly_precision | -0.5 | [-5.7, +4.0] | 0.851 | 1.000 |
| mlp_lstm (A_base) | mlp (A_base) | global_precision | +1.5 | [-3.4, +4.9] | 0.836 | 1.000 |
| mlp_lstm (A_base) | mlp (B_lag1) | monthly_precision | -1.9 | [-4.3, +2.8] | 0.719 | 1.000 |
| mlp_lstm (A_base) | mlp (B_lag1) | global_precision | +1.5 | [-3.4, +4.4] | 0.824 | 1.000 |
| mlp_lstm (A_base) | logreg (A_base) | monthly_precision | +4.3 | [-1.9, +10.0] | 0.231 | 1.000 |
| mlp_lstm (A_base) | logreg (A_base) | global_precision | +3.4 | [-1.0, +7.3] | 0.187 | 1.000 |
| mlp_lstm (A_base) | gbdt (A_base) | monthly_precision | +3.3 | [-2.8, +10.6] | 0.260 | 1.000 |
| mlp_lstm (A_base) | gbdt (A_base) | global_precision | +20.4 | [+13.1, +26.7] | <0.001 | 0.008 |
