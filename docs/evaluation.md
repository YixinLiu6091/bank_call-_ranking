# Evaluation and conclusions (Step 9)

Run: `uv run bankcall-evaluate` (seconds; after `bankcall-baselines`, `bankcall-deep test`,
`bankcall-deep rolling` and `bankcall-ablations`). Full tables: `reports/evaluation.md`; figures:
`reports/figures/eval/`. All models and hyper-parameters are frozen (Step 8 closed); nothing here
retrains a model or uses test results to change one.

Test set: the nine months 2010-03 to 2010-11, 2,058 calls, 52.1% subscribed. "Monthly budget K" = the
bank calls the top K% of each month's customers, ranked by the model within that month.

## 1. Unified comparison

Monthly Precision@10% and monthly lift (95% bootstrap CI) on the two primary feature sets:

| model | A_base: P@10% | A_base: lift | A_no_month: P@10% | A_no_month: lift |
|---|---:|---:|---:|---:|
| random calling | 52.2% | 1.00 | 52.2% | 1.00 |
| logistic regression | 75.8% [70.6, 82.5] | 1.45 [1.34, 1.58] | 79.1% [72.5, 83.4] | 1.52 [1.39, 1.61] |
| GBDT | 76.8% [70.5, 82.5] | 1.47 [1.35, 1.58] | 68.7% [63.5, 75.8] | 1.32 [1.22, 1.46] |
| MLP | **80.6%** [76.3, 86.7] | **1.54** [1.45, 1.67] | **81.0%** [76.3, 86.3] | **1.55** [1.46, 1.68] |
| FT-Transformer | 79.1% [73.0, 83.4] | 1.52 [1.39, 1.61] | 73.0% [67.8, 79.6] | 1.40 [1.30, 1.53] |

Global P@10%, global lift and AP for every model and feature set: `reports/evaluation.md`, section 1.

## 2–4. Precision@K, lift and cumulative gains

![](../reports/figures/eval/eval_precision_at_k.png)

![](../reports/figures/eval/eval_gains.png)

Share of all 2010 subscribers reached (precision of the calls made), A_base. Budgets are *nominal*: each
month calls ceil(K × customers), so a 10% budget is 211 calls = 10.25% of all calls; the random reference
uses exactly the same per-month rounding.

| nominal monthly budget | random | logistic regression | GBDT | MLP | FT-Transformer | perfect ranking |
|---:|---:|---:|---:|---:|---:|---:|
| 5% | 5.2% (52%) | 8.2% (81%) | 8.0% (79%) | 7.8% (78%) | 7.5% (74%) | 10.1% (100%) |
| 10% | 10.3% (52%) | 14.9% (76%) | 15.1% (77%) | 15.8% (81%) | 15.6% (79%) | 19.7% (100%) |
| 20% | 20.2% (52%) | 29.7% (77%) | 28.6% (74%) | 30.5% (79%) | 29.9% (77%) | 38.7% (100%) |
| 30% | 30.2% (52%) | 44.6% (77%) | 41.7% (72%) | 44.1% (76%) | 43.8% (76%) | 58.0% (100%) |
| 50% | 50.1% (52%) | 66.1% (69%) | 62.2% (65%) | 67.0% (70%) | 65.2% (68%) | 93.8% (98%) |

- With a 10% budget the models reach 14.9–15.8% of all subscribers, against 10.3% for random calling and
  19.7% for a perfect ranking — they close about half to 60% of the gap between random and perfect.
- The curves of logistic regression, MLP and FT-Transformer are almost on top of each other at every
  budget; GBDT is slightly lower from about 20% upward. Differences *between* models are small compared
  with the gap between any model and random calling.
- Precision falls as the budget grows (from ~80% at 10% to ~65–70% at 50%), so the value of ranking is
  concentrated in the first calls of each month. At very small budgets (< 5%, i.e. 7–16 calls per month)
  the curves are noisy and should not be over-read.

![](../reports/figures/eval/eval_lift.png)

## 5. Month by month

![](../reports/figures/eval/eval_monthly.png)

- Every model on A_base, and every model except GBDT on A_no_month, beats random calling in **every** test
  month (lowest monthly lift 1.11). GBDT on A_no_month falls to or below random in April and July 2010.
- Month-to-month swings are large (e.g. MLP on A_base 62–97%) because only 13–32 calls are made per month;
  the best model changes from month to month. The MLP is best or tied best in 5 of 9 months on A_base and
  4 of 9 on A_no_month; logistic regression in 3 of 9 on both.

## 6. Statistical comparisons

![](../reports/figures/eval/eval_forest.png)

None of the 8 pre-specified primary comparisons is significant after Holm correction; the largest is MLP vs
GBDT on A_no_month (+12.3 pp, unadjusted p = 0.008, Holm p = 0.064). FT-Transformer is below the MLP on both
primary sets (A_no_month −8.1 pp, Holm p = 0.59, exploratory).

## 7. Robustness over time

![](../reports/figures/eval/eval_rolling.png)

In the three out-of-sample rolling blocks, every model on A_base and A_no_month achieves a monthly lift of
1.37–1.75 (1.35–1.75 including C_uci_macro); mean out-of-sample lift 1.47–1.60 (`docs/deep_models.md`).

## Business view and model choice (Step 10)

Back-test on the 2010 test months with the same number of calls for every ranking (nominal 10% monthly
budget = 211 calls; 1,073 subscribers among the 2,058 test calls). Expected subscribers found:

| ranking (A_base) | subscribers found | vs random | vs logistic regression |
|---|---:|---:|---:|
| random calling | 110 | – | – |
| logistic regression | 160 | +50 | – |
| GBDT | 162 | +52 | +2 |
| MLP | 170 | +60 | +10 |
| FT-Transformer | 167 | +57 | +7 |
| perfect ranking | 211 | +101 | – |

Moving from random calling to logistic regression finds about **50 more subscribers** with the same 211
calls; moving from logistic regression to the MLP finds about **10 more**. At a smaller budget (5%, 108 calls)
the order even reverses (logistic regression 88, MLP 84). Budgets of 5% and 20% and the A_no_month results
are in `reports/evaluation.md`. This is a back-test of *ranking* among customers the bank actually called; it
is not an estimate of additional sales caused by the calls.

| question | recommended | reason |
|---|---|---|
| best observed performance in the primary setting | MLP | highest monthly Precision@10% on A_base and A_no_month; consistent across seeds |
| interpretability | logistic regression | one coefficient per feature level |
| deployment and maintenance | logistic regression | deterministic, cheap to train, identical results across machines |
| highest single observed score | GBDT on C_uci_macro (83.9%) | relies on macro data and ranks poorly across months (global lift 1.27) |
| neural model of choice | MLP | better and more stable across seeds than the FT-Transformer |
| **practical first choice** | **logistic regression** | most of the value of ranking (+50 of +60 subscribers) at the lowest complexity; the MLP is the option if the extra ~10 subscribers per 211 calls justify a less transparent model |

## Conclusions

**RQ1 — Does deep learning improve call prioritisation before the call?**
The MLP achieved the highest observed monthly Precision@10% on both primary feature sets (80.6% and 81.0%,
about 2–5 pp above logistic regression); its advantage has the same sign for every seed (`docs/ablations.md`),
and it is best or tied best in more test months than any other model. However, none of the eight
pre-specified comparisons remained statistically significant after Holm correction, and the cumulative-gains
curves of logistic regression and the neural models are close at every budget. The results therefore provide
**insufficient evidence that deep learning consistently outperforms traditional models**; they do not show
that it cannot — the test set is too small to detect differences of a few percentage points. No stable
advantage of the FT-Transformer over the simpler MLP was observed. These results hold under a chronological
evaluation spanning 2008–2010, in which the models were trained on earlier observations and evaluated on a
later period with substantial distribution shift, using only information available before the call.

**RQ2 — Is the ranking stable over time?**
Yes, for customer-based models, within the period observed in this study. Trained on 2008–09 data, they still
find about 1.5 times as many subscribers as random calling in 2010, beat random in every test month (except GBDT without `month`), and keep a lift of
1.35–1.75 in every out-of-sample rolling block — even though the base rate rose from 6.7% in training to
52.1% in testing. Which model is best varies from month to month, so the ranking of *models* is not stable
even though the ranking ability of each is.

**RQ3 — Where does the predictive information come from?**
From the customer and campaign attributes. Adding them to the macro columns improves every model by 20–33
percentage points (the only feature-set effects that survive the Holm correction). Macro-economic data adds
no reliable value on top of customer information, whether as the original UCI columns or as lagged external
series, and on its own it ranks no better than random in 2010. Several macro variables shifted strongly
between training and test: in particular, all test observations of `euribor3m` and `nr.employed` (and of the
lagged external unemployment and Euribor series) fall outside their training ranges, while most test values
of `emp.var.rate`, `cons.price.idx` and `cons.conf.idx` stay inside them. This shift may help explain the
weak out-of-sample performance of the macro-only models; the experiments do not establish it as the cause. Removing `month` mainly helps
GBDT's ranking across months (suggestive), consistent with `month` acting as a period identifier.

**Practical implication.** A bank in this situation gains most from ranking customers on pre-call customer
and campaign information with any reasonable model; the choice between logistic regression and a neural
network matters far less than having a ranking at all. Logistic regression would be the pragmatic choice
(simpler, deterministic, interpretable), with an MLP as a marginally stronger but less transparent option.

## Limitations

- Small test set: 2,058 calls and 13–32 top-10% calls per month; the study can detect large differences
  between models but not differences of a few percentage points.
- One bank, one product, 2008–2010, a financial crisis, and only customers the bank chose to call: results
  describe *P(subscribe | called)* and may not transfer to other periods or populations.
- The test months were looked at during EDA (disclosed in `docs/eda.md`); the protocol was frozen before any
  model was scored on them.
- Hyper-parameters were searched with one seed; neural results are not bit-identical across machines.
