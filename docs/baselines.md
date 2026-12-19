# Baselines (Steps 5–6)

Run: `uv run bankcall-baselines` (about 1 minute). Full tables: `reports/baselines.md`;
raw results: `reports/results/baselines_*.csv`. Everything follows the frozen protocol in
`docs/experiment_protocol.md` (selection on validation monthly Precision@10%, test scored once).

## Step 5 — splits

- **Primary split:** train 2008-05 – 2009-05 (36,224 calls, 6.7% yes), val 2009-06 – 2009-12
  (2,906, 39.1%), test 2010-03 – 2010-11 (2,058, 52.1%).
- **Rolling origin:** 5 blocks of ~3 months between 2009-06 and 2010-11; for each block the
  preprocessing and the model are refitted on all earlier months, with the hyper-parameters
  selected on the primary validation split.

## Step 6 — results on the test months (2010)

![](../reports/figures/baselines_test.png)

Random calling finds subscribers in 52.2% of calls (monthly budget of 10%).

| feature set | logistic regression: monthly P@10% [95% CI] | GBDT: monthly P@10% [95% CI] |
|---|---:|---:|
| A_base | 79.6% [73.9, 84.8] | 75.3% [69.3, 81.5] |
| A_no_month | 79.6% [72.5, 83.9] | 73.9% [67.0, 79.1] |
| B_lag1 | 80.6% [74.9, 84.8] | 79.1% [73.9, 84.8] |
| B_lag2 | 80.1% [74.9, 84.8] | 78.2% [71.7, 83.1] |
| B_lag3 | 78.2% [73.7, 84.4] | 75.8% [68.7, 81.6] |
| C_uci_macro | 79.6% [74.2, 84.8] | 83.4% [77.7, 88.2] |
| D_macro_only | 56.0% [50.4, 61.9] | 52.2% [50.0, 54.1] |

### Findings

**1. Customer and campaign information ranks well, even two years after the training data.**
With only pre-call customer and campaign features (A), the top 10% called each month contain
about 80% subscribers versus 52% for random calling (lift ≈ 1.5). The 95% intervals stay well
above the random line.

**2. Logistic regression and gradient-boosted trees are statistically indistinguishable.** The
best single number is GBDT on C (83.4%), but its interval overlaps almost every other customer-based
row. On A, logistic regression is slightly ahead of GBDT. These are the numbers the neural models
in Step 7 must beat.

**3. Macro data adds almost nothing *within* a month — and on its own it predicts nothing.**
- A vs B/C: within-month precision barely changes (logistic regression 79.6% → 78.2–80.6%).
- D (macro only) is at the random level for monthly ranking. This is expected, because macro
  values are (almost) the same for everyone in a month. More tellingly, D is **also at or below
  random for the global ranking** (logistic regression 50.5%, GBDT 45.5% vs 52.1%): the relation
  between macro conditions and subscription learned in 2008–09 does not carry over to 2010, where all
  macro values lie outside the training range (`docs/preprocessing.md`).

**4. `month` and macro features damage the *global* ranking.** When all 2010 calls are ranked
together (global P@10%):

| logistic regression | global P@10% | PR-AUC |
|---|---:|---:|
| A_base | 64.1% | 0.615 |
| **A_no_month** | **80.1%** | **0.710** |
| C_uci_macro | 55.3% | 0.626 |

Within each month the three are equal (79.6%), but `month` and the macro columns make the model
prefer calls from the wrong months of 2010, because the month and macro patterns of 2008–09 do not
hold in 2010. Removing `month` gives the best global ranking and the best PR-AUC of all baselines.
This supports the EDA concern that these columns act as period identifiers, and shows why the
monthly metric is the fairer primary metric.

**5. Class weighting (E1 vs E2) makes no consistent difference.** On validation the best E1 and
E2 configurations differ by at most 4.8 points (GBDT on A_base); logistic regression mostly
selects E1, GBDT mostly E2. Weighting is therefore kept as a tuned factor rather than a default.

**6. The ranking is stable over time (rolling origin).** Monthly Precision@10% per block:

| model / set | 2009-06–08 (36%) | 2009-09–12 (44%) | 2010-03–05 (57%) | 2010-06–08 (52%) | 2010-09–11 (47%) | mean lift |
|---|---:|---:|---:|---:|---:|---:|
| logreg A_base | 56.9% | 73.0% | 82.1% | 82.3% | 72.3% | 1.56 |
| logreg C | 56.9% | 77.0% | 83.6% | 79.1% | 76.9% | 1.59 |
| GBDT A_base | 54.5% | 72.2% | 91.0% | 83.5% | 78.5% | 1.61 |
| GBDT C | 57.8% | 73.8% | 89.6% | 80.2% | 86.2% | 1.65 |
| logreg D | 40.5% | 29.0% | 54.1% | 38.4% | 48.5% | 0.90 |
| GBDT D | 37.3% | 43.6% | 56.8% | 39.9% | 41.0% | 0.93 |

Customer-based models beat random calling in every block (lift 1.5–1.65 on average); macro-only
models never do. Lifts are lowest in the first block (summer 2009), right after the strongest shift.

## Caveats

- The test set is small (2,058 calls; 13–32 calls per month in the top 10%), hence the wide
  intervals; differences of a few points between models are not meaningful.
- Baselines use scikit-learn; the neural models (Step 7) are implemented in PyTorch as required.
- One metric correction (tie handling) was made after a smoke-test run; see the "Changes" section
  of the protocol.
