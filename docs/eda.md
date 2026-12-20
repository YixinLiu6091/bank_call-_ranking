# EDA findings (Step 3)

All numbers come from `uv run bankcall-eda` (full tables in `reports/eda.md`, figures in
`reports/figures/eda/`). **Feature-level statistics use the training period only**
(2008-05 to 2009-05, 36,224 calls), so that exploring the data does not leak information from
the validation/test months into modelling choices. Plots about time and the economy use all
periods, because describing the shift is their purpose.

> **Disclosure — later-period labels were looked at.** Q1 (class balance per split), the
> time-trend plot, the previous-campaign plot (figure 05) and the interest-rate analysis use
> labels from the validation and **test** months, and some of these findings shaped the
> experiment design (the A / A_no_month / B / C / D feature sets, monthly evaluation, rolling-origin
> robustness check). No model was fitted on these rows and no test score has been computed, so
> this is not leakage into a model, but the test set is not completely unseen. To limit the
> consequences, **the experimental protocol is frozen before any model is evaluated on the test
> set** (feature sets, metrics, model families, hyper-parameter search spaces; selection on the
> validation split only), and model choices will not be revised after looking at test results.
> Any later change will be reported as such.

## Q1. Is the target imbalanced?

![](../reports/figures/eda/01_class_balance.png)

| subset | calls | subscription rate | no : yes |
|---|---:|---:|---:|
| all | 41,188 | 11.3% | 7.9 : 1 |
| train | 36,224 | 6.7% | 13.9 : 1 |
| val | 2,906 | 39.1% | 1.6 : 1 |
| test | 2,058 | 52.1% | 0.9 : 1 |

**Yes in training, no in testing.** The training data is strongly imbalanced (≈14 : 1), while the test
months are almost balanced. Consequences:
- accuracy is meaningless (a model predicting "no" for everyone is 93% accurate in training);
- whether re-weighting the positive class helps *ranking* is an empirical question, so it is
  tested rather than assumed: **E1 standard BCE vs E2 positive-class-weighted BCE**
  (`pos_weight` in `BCEWithLogitsLoss`, class weights in logistic regression / GBDT), chosen on
  validation Precision@10%. No resampling;
- evaluation uses ranking metrics (Precision@10%, Lift@10%, average precision (AP)), always next to the
  random-ranking baseline (= the base rate of the evaluated period);
- predicted probabilities learned at a 6.7% base rate will be badly calibrated for 52% months;
  this does not affect ranking, but probabilities should not be presented as calibrated.

## Q2. Which features carry signal?

### Univariate signal ranking (training period)

| rank | feature | group | mutual information | univariate AUC* |
|---:|---|---|---:|---:|
| 1 | euribor3m | economic | 0.022 | 0.588 |
| 2 | cons.price.idx | economic | 0.018 | 0.632 |
| 3 | cons.conf.idx | economic | 0.018 | 0.643 |
| 4 | month | campaign | 0.013 | – |
| 5 | emp.var.rate | economic | 0.012 | 0.606 |
| 6 | nr.employed | economic | 0.010 | 0.595 |
| 7 | contact | campaign | 0.004 | – |
| 8 | pdays_contacted | previous campaign | 0.003 | 0.517 |
| 9 | poutcome | previous campaign | 0.002 | – |
| 10 | campaign | campaign | 0.002 | 0.532 |
| 11 | age | customer | 0.002 | 0.533 |
| … | job, default, marital, education | | ≈0.001 | |
| last | day_of_week, housing, loan, previous | | ≈0 | |

\*direction-free ROC-AUC of the raw numeric value; 0.5 = no signal.

**The strongest single signals are the economic columns and `month` — and all of them are
time proxies.** Four of the five economic columns (emp.var.rate, cons.price.idx, cons.conf.idx,
nr.employed) take a single value per month; the daily `euribor3m` also varies within months (up to
22 distinct values in a month) but that within-month variation is less than 0.1% of its total
variance. All five are strongly collinear (|r| between 0.48 and 0.98, figure 07). Inside the training period `month` mostly identifies
specific campaigns: October 2008 (67 calls, 63% yes) and March 2009 (282 calls, 45% yes) are
tiny, highly successful months, while May 2008 + May 2009 contain 13,557 calls at 5.6%. A model can
use these columns to recognise *periods* rather than *customers*, and on a chronological split the
test months have economic values never seen in training. This directly motivates RQ3 and the
A / B / C feature sets; in addition, **Experiment A should be run with and without `month`**,
because `month` in 2010 does not mean what it meant in 2008.

**Customer and campaign features each carry little signal on their own**, but some clear patterns
exist:

| pattern | training-period evidence | figure |
|---|---|---|
| age is U-shaped | 17–24: 12.0%; 30–59: 5–7%; 60–69: 19.5%; 70+: 36.4% (n = 297 and 77) | 02 |
| students and retirees subscribe more | student 16.4%, retired 11.3% vs 4.7–7.3% for other jobs | 03 |
| education matters little | 5.4% (basic.4y) to 7.8% (university); "illiterate" has n = 15 | 04 |
| previous success is the strongest customer-level cue | poutcome = success: 35.2% vs 6.5% (but only 256 rows in training) | 05 |
| being contacted before matters | pdays ≠ 999: 34.8% vs 6.5% (only 270 rows) | – |
| channel | cellular 8.4% vs telephone 4.1% | – |
| unknown default status is informative | default = unknown: 4.6% vs no: 7.4%; default = yes: 3 rows | – |
| housing, loan, day of week | differences ≤ 1.3 points | – |

Implications: the age effect is non-linear (bin it for logistic regression; neural models and
trees can learn it from the raw value); `unknown` levels carry signal and stay as their own
category; the most informative customer-level signals (previous success, previous contact) are
rare in training, so models will see few examples of them.

![](../reports/figures/eda/05_poutcome.png)

### Inputs for preprocessing (Step 3b)

- **pdays**: 999 means "never contacted" (99.3% of training rows). Split into a binary
  `pdays_contacted` flag and `days_since_prev` (missing → filled with a constant plus the flag).
  4,110 rows have `previous > 0` but `pdays = 999` (contacted in an earlier campaign but no day
  count), so `previous`, `poutcome` and `pdays` are not redundant and all three stay.
- **default = yes** appears 3 times; merge into a rare-level bucket or keep and let regularisation
  handle it.
- **Duplicates**: 24 rows are involved in 12 exact duplicate pairs, spread over 8 months. Keep in the
  main analysis; report a de-duplicated sensitivity check.
- **duration** has univariate AUC 0.890 in training — far above any pre-call feature — which
  confirms it must stay excluded.

![](../reports/figures/eda/07_correlation.png)

## Q3. Does behaviour change with the economic environment / over time?

![](../reports/figures/eda/08_time_trend.png)

**Yes, very strongly — but economic change and a change in whom the bank called happen at the
same time and cannot be separated with this data.**

Subscription rate by interest-rate level (all periods):

| euribor3m | calls | rate |
|---|---:|---:|
| 0.60–0.75 | 1,798 | 48.9% |
| 0.75–0.90 | 1,854 | 43.0% |
| 0.90–1.10 | 608 | 44.7% |
| 1.10–1.30 | 4,376 | 14.0% |
| 1.30–1.50 | 4,580 | 13.4% |
| 1.50–4.00 | 296 | 42.9% |
| 4.00–4.90 | 12,713 | 4.0% |
| 4.90–5.10 | 14,963 | 5.6% |

![](../reports/figures/eda/06_euribor.png)

Low rates go with high subscription rates overall, but the relation is not monotonic: the
1.10–1.50 bins (13–14%) are the large spring-2009 campaigns, and the 1.50–4.00 bin (43%) is the tiny
December 2008 / March 2009 campaigns. The rate level mainly identifies *which campaign* a call
belongs to.

Who was called changed at the same time:

| year | calls | rate | mean euribor3m | cellular | previously contacted | previous success |
|---|---:|---:|---:|---:|---:|---:|
| 2008 | 27,690 | 4.8% | 4.82 | 50.5% | 0.1% | 0.1% |
| 2009 | 11,440 | 19.5% | 1.23 | 91.8% | 6.6% | 6.0% |
| 2010 | 2,058 | 52.1% | 0.81 | 81.1% | 35.2% | 31.5% |

By 2010 more than a third of calls go to customers contacted before, and almost a third to
customers whose previous campaign succeeded — groups that barely exist in 2008. Composition does
not explain everything, though: even among customers with **no previous campaign**, the rate rises
from 7% in the training period to 38% later (figure 05). So the shift has at least two parts:
a change in targeting (more re-contacts of known responders, fewer and more selective calls) and a
general rise in the success rate (economic conditions, product terms or call-centre practice — not
observable here).

## What this means for the next steps

| step | decision from the EDA |
|---|---|
| 3b preprocessing | pdays → flag + days; keep `unknown` levels; handle rare levels; keep duplicates (+ sensitivity check); fit encoders/scalers on training data only |
| 4 features | age raw (+ `age_group` bins for logistic regression); feature sets A (with/without `month`), B (lag 1–3), C, and D (macro only, no customer data) |
| 5 split | keep the chronological split as primary; add rolling-origin evaluation because the base rate changes so much between periods |
| 6–8 training | E1 standard vs E2 positive-class-weighted loss, chosen on validation; early stopping on validation Precision@10% / AP, never on the test set |
| 9 evaluation | global and **monthly** Precision@10% / Lift@10% (top 10% within each month) and average precision (AP), each next to the random baseline of the same period (`bankcall.metrics`); no accuracy; no claims about calibrated probabilities |
| sequence models | an LSTM on macro history is **not** part of the core plan: 26 distinct months and no client IDs give it too little to learn; FT-Transformer is completed first |
| report | the subscription-rate rise must not be interpreted as a causal effect of the economy |
