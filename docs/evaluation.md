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

Share of all 2010 subscribers reached (precision of the calls made), A_base:

| monthly budget | random | logistic regression | GBDT | MLP | FT-Transformer | perfect ranking |
|---:|---:|---:|---:|---:|---:|---:|
| 5% | 5% | 8% (81%) | 8% (79%) | 8% (78%) | 7% (74%) | 10% (100%) |
| 10% | 10% | 15% (76%) | 15% (77%) | 16% (81%) | 16% (79%) | 20% (100%) |
| 20% | 20% | 30% (77%) | 29% (74%) | 30% (79%) | 30% (77%) | 39% (100%) |
| 30% | 30% | 45% (77%) | 42% (72%) | 44% (76%) | 44% (76%) | 58% (100%) |
| 50% | 50% | 66% (69%) | 62% (65%) | 67% (70%) | 65% (68%) | 94% (98%) |

- With a 10% budget the models reach 15–16% of all subscribers, against 10% for random calling and 20% for
  a perfect ranking — they close about half to 60% of the gap between random and perfect.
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

## Conclusions

**RQ1 — Does deep learning improve call prioritisation before the call?**
Not measurably. The MLP has the best point estimates on the primary feature sets (monthly Precision@10% 80.6%
and 81.0%, about 2–5 pp above logistic regression), its advantage has the same sign for every seed
(`docs/ablations.md`), and it is best or tied best in more test months than any other model. But none of the
8 pre-specified comparisons survives the Holm correction, and the cumulative-gains curves of logistic
regression and the neural models are practically indistinguishable. The FT-Transformer brings no benefit
over the simpler MLP. On this public dataset, with strictly pre-call information and a two-year gap between
training and test data, a well-regularised logistic regression is about as good as modern tabular deep
learning for ranking calls.

**RQ2 — Is the ranking stable over time?**
Yes, for customer-based models. Trained on 2008–09 data, they still find about 1.5 times as many subscribers
as random calling in 2010, beat random in every test month (except GBDT without `month`), and keep a lift of
1.35–1.75 in every out-of-sample rolling block — even though the base rate rose from 6.7% in training to
52.1% in testing. Which model is best varies from month to month, so the ranking of *models* is not stable
even though the ranking ability of each is.

**RQ3 — Where does the predictive information come from?**
From the customer and campaign attributes. Adding them to the macro columns improves every model by 20–33
percentage points (the only feature-set effects that survive the Holm correction). Macro-economic data adds
no reliable value on top of customer information, whether as the original UCI columns or as lagged external
series, and on its own it ranks no better than random in 2010: the macro values of 2010 lie entirely outside
the training range and the relation learned in 2008–09 does not carry over. Removing `month` mainly helps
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
