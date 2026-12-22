# Baselines (Steps 5–6)

Run: `uv run bankcall-baselines` (about 3–4 minutes). Full tables: `reports/baselines.md`;
raw results: `reports/results/baselines_*.csv`. Everything follows the protocol in
`docs/experiment_protocol.md` (selection on validation monthly Precision@10% with a 0.5 pp
tie tolerance broken by average precision; test scored once). The changes made after the first
run are listed in the protocol's "Changes" section.

## Step 5 — splits

- **Primary split:** train 2008-05 – 2009-05 (36,224 calls, 6.7% yes), val 2009-06 – 2009-12
  (2,906, 39.1%), test 2010-03 – 2010-11 (2,058, 52.1%).
- **Rolling origin:** 5 blocks of ~3 months between 2009-06 and 2010-11; for each block the
  preprocessing and the model are refitted on all earlier months, with the hyper-parameters selected
  on the primary validation split. The two 2009 blocks overlap the validation period and are
  therefore only *development diagnostics*; the three 2010 blocks are out-of-sample.

## Step 6 — results on the test months (2010)

![](../reports/figures/baselines_test.png)

Random calling finds subscribers in 52.2% of calls (10% monthly budget).

| feature set | logistic regression: monthly P@10% [95% CI] | GBDT: monthly P@10% [95% CI] |
|---|---:|---:|
| A_base | 75.8% [70.6, 82.5] | 76.8% [70.5, 82.5] |
| A_no_month | 79.1% [72.5, 83.4] | 68.7% [63.5, 75.8] |
| B_lag1 | 78.7% [72.5, 83.9] | 82.0% [75.8, 86.8] |
| B_lag2 | 78.2% [72.5, 83.4] | 80.1% [73.9, 84.8] |
| B_lag3 | 78.2% [71.6, 82.9] | 78.7% [73.5, 83.9] |
| C_uci_macro | 76.3% [71.1, 82.9] | 83.9% [79.1, 88.9] |
| D_macro_only | 56.0% [49.9, 62.0] | 52.2% [50.0, 54.3] |

Intervals: percentile bootstrap resampling calls within each month — uncertainty conditional on
the observed months, assuming calls are roughly independent within a month (there are no client
IDs, so a customer-level cluster bootstrap is impossible).

### Paired comparisons (test, 2,000 paired bootstrap resamples)

| comparison | monthly P@10%: A − B [95% CI] | global P@10%: A − B [95% CI] |
|---|---:|---:|
| logreg vs GBDT, A_base | −0.9 [−7.1, +7.1] | **+17.0 [+9.7, +24.3]** |
| logreg vs GBDT, A_no_month | **+10.4 [+0.5, +16.1]** | **+9.1 [+0.5, +16.0]** |
| logreg vs GBDT, C_uci_macro | **−7.6 [−13.7, −0.5]** | **+7.8 [+0.5, +14.6]** |
| logreg vs GBDT, B_lag1 | −3.3 [−9.5, +3.3] | **+16.0 [+9.2, +23.8]** |
| logreg: A_no_month vs A_base | +3.3 [−3.3, +6.6] | +3.9 [−2.4, +9.7] |
| logreg: C vs A_base | +0.5 [−3.3, +4.3] | −1.9 [−7.3, +3.9] |
| logreg: B_lag1 vs A_base | +2.8 [−2.4, +5.7] | +0.5 [−4.4, +5.8] |
| GBDT: A_no_month vs A_base | −8.1 [−13.7, +0.9] | **+11.8 [+4.4, +20.9]** |
| GBDT: C vs A_base | **+7.1 [+1.4, +14.0]** | **+7.3 [+2.9, +12.6]** |
| GBDT: B_lag1 vs A_base | +5.2 [−0.5, +10.9] | +1.5 [−2.9, +5.3] |
| logreg / GBDT: D vs A_base | **−19.9 / −24.6** | **−25.2 / −13.3** |

Percentage points; bold = 95% interval excludes 0 (unadjusted). All 24 baseline comparisons are
exploratory; `reports/baselines.md` also lists Holm–Bonferroni adjusted p-values over the whole family.
After the correction only six comparisons remain significant: logistic regression vs GBDT on the
global metric for A_base (+17.0 pp) and B_lag1 (+16.0 pp), and the four D vs A_base comparisons. All
other bold entries (e.g. GBDT A_no_month vs A_base globally, Holm p = 0.072; GBDT C vs A_base monthly,
Holm p = 0.26) are treated as **suggestive**, not established.

### Findings

**1. Customer and campaign information ranks well on a later period.** With
only pre-call customer and campaign features (A_base / A_no_month), the top 10% called each month
contain 76–79% subscribers versus 52% for random calling (lift ≈ 1.5), with intervals well above random.

**2. Which baseline is "better" depends on the feature set and on the metric.**
- *Within months*, logistic regression and GBDT do not differ on A_base or B_lag1 (intervals contain 0);
  logistic regression is ahead on A_no_month and GBDT is ahead on C, both only marginally (unadjusted p = 0.036–0.050, not significant after Holm correction).
- *Globally* (all 2010 calls ranked together), logistic regression is better than GBDT on all four
  feature sets examined in the paired comparisons (A_base, A_no_month, B_lag1, C; +8 to +17 pp). A
  possible explanation — not tested here — is that GBDT fits sharper period-specific patterns from
  `month` and macro values and, unlike a linear model, predicts a constant beyond the training range
  (`docs/preprocessing.md`), which would hurt it when months are compared with each other.

The neural models in Step 7 therefore face two strong references: logistic regression on
A_no_month (79.1% monthly, best global ranking and AP) and GBDT on C (83.9% monthly).

**3. `month` appears to act as a period identifier — for GBDT, much less for a regularised linear model
(suggestive).** For GBDT, removing `month` leaves within-month precision statistically unchanged and
improves the global ranking by +11.8 pp [+4.4, +20.9] (unadjusted p = 0.004; Holm p = 0.072). For logistic regression the selected (strongly regularised,
C = 0.01) model barely relies on `month`, and the difference is not significant (+3.9 pp [−2.4, +9.7]);
an earlier, weakly regularised fit showed a large effect (see the protocol's change 2), which shows the
month effect depends on how freely the model can fit it. Logistic regression on A_no_month has the best
global P@10% (79.6%) and the best AP (0.710) of all baselines. This supports the EDA concern and is one
reason why the monthly metric is the primary one.

**4. Macro information: some value inside GBDT, little evidence elsewhere, and none on its own.**
- For logistic regression, adding macro data (B, C) does not change monthly or global precision
  significantly.
- For GBDT, the original UCI macro columns (C) improve within-month precision by +7.1 pp
  [+1.4, +14.0] (unadjusted p = 0.016, Holm p = 0.26); the lagged external
  series (B_lag1) give +5.2 pp, not significant. Possible reasons:
  the daily `euribor3m` varies slightly within a month, and trees can form customer × macro
  interactions. This needs to be checked again with the neural models.
- Macro-only models provide limited evidence of within-month ranking value (logistic regression
  56.0% [49.9, 62.0] vs 52.2% random; GBDT exactly random), and their global ranking does not
  generalise to 2010 (logistic regression 50.5%, GBDT 45.5% vs 52.1% random): the macro–subscription
  relation learned in 2008–09 does not carry over to 2010, when `euribor3m` and `nr.employed` (and the lagged
  external unemployment and Euribor series) lie entirely outside their training ranges — a shift that may
  help explain this, without being shown to be the cause.

**5. Class weighting (E1 vs E2) makes no consistent difference.** Both appear among the selected
configurations. On validation the best E1 and E2 configurations differ by at most 0.7 pp for
logistic regression and at most 5.4 pp for GBDT (on C, in favour of E2); GBDT selects E2 for A_base,
B_lag1 and C and E1 for A_no_month, B_lag2 and B_lag3. Weighting stays a tuned factor rather than a
default.

**6. Over time (rolling origin) the customer-based models keep their advantage.** Mean monthly lift
over the three out-of-sample 2010 blocks: logistic regression 1.49–1.52 (A_base, A_no_month, C), GBDT
1.48–1.57; every customer-based model beats random in every block. Macro-only models average 1.07
(logistic regression, one block at 1.22) and 0.97 (GBDT): close to random, with occasional blocks
above it.

## Caveats

- **Selection is fragile on a small validation set.** Candidates often differ by a single call;
  this is why a tie tolerance was introduced (protocol, change 2). Small numerical differences (an
  unconverged solver on different platforms) were enough to change the selected configuration; the
  logistic regression solver now converges to machine precision. GBDT always selected the smallest
  number of rounds (100), at the edge of the grid.
- The test set is small (2,058 calls; 13–32 calls per month in the top 10%), hence wide intervals.
- Baselines use scikit-learn; the neural models (Step 7) are implemented in PyTorch.
