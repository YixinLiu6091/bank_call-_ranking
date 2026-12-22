# Evaluation, business view and interpretability

Code: `src/bankcall/evaluate.py`, `src/bankcall/interpret.py` · tests: `tests/test_evaluate.py`,
`tests/test_interpret.py`. All models and hyper-parameters are frozen; these commands only read saved
predictions or recreate the frozen models.

```bash
uv run bankcall-evaluate     # seconds; after baselines, deep test, deep rolling and ablations
uv run bankcall-interpret    # minutes; recreates the frozen models (neural weights needed)
```

## Definitions

- **Monthly budget K.** Each month the top ceil(K × customers of the month) calls are made, ranked within
  the month; budgets are nominal (10% = 211 of 2,058 test calls). Ties at a cut-off are counted as expected
  hits under random tie-breaking.
- **Random reference.** Computed with exactly the same per-month rounding (a constant score).
- **Lift.** Hits ÷ expected hits of random calling with the same calls in the same months.
- **Cumulative gains.** Subscribers reached ÷ all subscribers in the test months.
- **Business back-test.** Expected subscribers found by each ranking for the same number of calls (5%, 10%,
  20% budgets). This measures ranking among customers who were called, not sales caused by calling.
- **Cost–benefit scenarios.** Value = S × V − N × C for assumed V (net contribution per subscriber) and C
  (cost per call); the dataset contains no real costs or margins.
- **Permutation importance.** Each original feature is shuffled within each month (encoded columns derived
  from one feature move together) and the drop in monthly Precision@10% and AP is recorded; a second
  shuffle across months measures the drop in global Precision@10%. 20 repeats. Predictive association only.
- **Integrity check.** `bankcall-interpret` recreates each frozen model and compares its test predictions
  with the saved ones.

## Outputs

| file | content |
|---|---|
| `reports/evaluation.md` | unified comparison, budget curves table, business back-test, cost–benefit scenarios, monthly tables |
| `reports/figures/eval/eval_precision_at_k.png`, `eval_lift.png`, `eval_gains.png` | curves by monthly budget, A_base and A_no_month |
| `reports/figures/eval/eval_monthly.png` | Precision@10% per test month |
| `reports/figures/eval/eval_forest.png` | paired comparisons (primary family + FT-Transformer vs MLP) |
| `reports/figures/eval/eval_rolling.png` | out-of-sample rolling-origin lift |
| `reports/results/eval_*.csv` | underlying numbers |
| `reports/interpretability.md` | coefficients and permutation importance tables |
| `reports/figures/interpret/logreg_coefficients.png`, `permutation_importance.png` | interpretability figures |
| `reports/results/interpret_*.csv` | underlying numbers |
