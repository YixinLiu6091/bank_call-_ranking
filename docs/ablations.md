# Ablations and sensitivity analyses

Run: `uv run bankcall-ablations` (about 4 minutes; needs the outputs of `bankcall-baselines` and
`bankcall-deep test`). Full tables: `reports/ablations.md`; raw: `reports/results/ablation_*.csv`.
Nothing is retrained and no configuration is changed; all analyses are exploratory.

## 1. Loss: E1 (unweighted) vs E2 (positive-class weighted) — validation

Every grid configuration was trained with both losses, so E1 and E2 can be paired on otherwise
identical hyper-parameters (seed 0). Mean difference E2 − E1 in validation monthly Precision@10% and
the share of pairs where E2 is better:

| model | pairs | Δ monthly P@10% | E2 better | Δ AP | E2 better (AP) |
|---|---:|---:|---:|---:|---:|
| logistic regression | 20 | +0.07 pp | 60% | −0.003 | 28% |
| GBDT | 60 | −1.67 pp | 38% | −0.007 | 37% |
| MLP | 80 | +0.34 pp | 72% | +0.005 | 59% |
| FT-Transformer | 80 | −0.05 pp | 44% | −0.001 | 50% |

Class weighting has no consistent effect. It is neutral for logistic regression and the FT-Transformer,
slightly helpful for the MLP on the customer-based feature sets (E2 better in 59–94% of pairs, +0.2 to
+1.5 pp), and harmful for GBDT on several sets (e.g. B_lag1 −6.6 pp, E2 better in 1 of 12 pairs). With a 6.7%
training base rate one might expect weighting to matter; for *ranking* it mostly does not, because a
constant re-weighting changes the scale of the scores more than their order. Keeping E1/E2 as a tuned
factor rather than a default was therefore the right choice.

## 2. Seed stability and single-seed sensitivity (neural models)

| feature set | MLP test, mean ± SD (range) | FT-Transformer test, mean ± SD (range) |
|---|---:|---:|
| A_base | 81.7% ± 1.8 (79.6–82.9) | 77.3% ± 1.3 (75.8–78.2) |
| A_no_month | 80.9% ± 1.4 (80.1–82.5) | 74.4% ± 3.8 (70.6–78.2) |
| B_lag1 | 80.1% ± 2.2 (78.2–82.5) | 75.4% ± 2.5 (73.5–78.2) |
| C_uci_macro | 78.5% ± 0.7 (77.7–79.1) | 78.8% ± 3.9 (74.4–81.5) |
| D_macro_only | 55.4% ± 2.4 (52.9–57.5) | 49.5% ± 4.5 (46.9–54.7) |

The MLP's seed spread is smaller than the FT-Transformer's on four of five feature sets (descriptive;
three seeds only).

**Sensitivity of the primary comparisons.** The pre-specified comparison uses the seed ensemble. If the
neural model is instead represented by single seeds, the picture does not change:
- MLP is above logistic regression and above GBDT with **every** seed on A_base and A_no_month
  (e.g. A_base vs logistic regression: ensemble +4.7 pp, seed mean +5.8, worst seed +3.8).
- FT-Transformer is above the baselines with two of three seeds on A_base, below logistic regression
  with every seed on A_no_month, and above GBDT with every seed on A_no_month.

So the direction of the MLP's advantage is robust to seed choice, but its size is within the range
that the paired tests could not distinguish from zero.

## 3. Lift with confidence intervals (test)

Monthly lift (precision of the top 10% of each month ÷ random calling in the same months), 95% bootstrap:

| feature set | logistic regression | GBDT | MLP | FT-Transformer |
|---|---:|---:|---:|---:|
| A_base | 1.45 [1.34, 1.58] | 1.47 [1.35, 1.58] | 1.54 [1.45, 1.67] | 1.52 [1.39, 1.61] |
| A_no_month | 1.52 [1.39, 1.61] | 1.32 [1.22, 1.46] | 1.55 [1.46, 1.68] | 1.40 [1.30, 1.53] |
| B_lag1 | 1.51 [1.39, 1.61] | 1.57 [1.46, 1.67] | 1.57 [1.45, 1.67] | 1.47 [1.37, 1.60] |
| C_uci_macro | 1.46 [1.37, 1.58] | 1.61 [1.51, 1.71] | 1.50 [1.39, 1.61] | 1.46 [1.34, 1.57] |
| D_macro_only | 1.07 [0.96, 1.18] | 1.00 [1.00, 1.00] | 1.07 [0.96, 1.18] | 0.90 [0.78, 1.02] |

In business terms: with the same number of calls per month, the customer-based models find about
1.45–1.6 times as many subscribers as random calling. All of these intervals exclude 1; none of the
macro-only intervals is clearly above 1. The **global** lift of GBDT on A_base (1.13 [0.99, 1.24]) and
B_lag1 (1.15 [1.01, 1.27]) is barely above random, which quantifies how poorly GBDT ranks calls *across*
months; the full table with global lift for every model is in `reports/ablations.md`.

## 4. Feature-set comparisons within each model (RQ3, test)

32 paired tests (4 models × 4 comparisons × 2 metrics), one exploratory family, Holm–Bonferroni.
Because each feature set was tuned separately, a difference compares two separately optimised
pipelines, not the effect of a single column.

| comparison | logistic regression | GBDT | MLP | FT-Transformer |
|---|---:|---:|---:|---:|
| A_no_month − A_base, monthly | +3.3 | −8.1 | +0.5 | −6.2 |
| A_no_month − A_base, global | +3.9 | +11.8 (p = 0.004, Holm 0.10) | +2.9 | −0.5 |
| B_lag1 − A_base, monthly | +2.8 | +5.2 | +1.4 | −2.4 |
| C_uci_macro − A_base, monthly | +0.5 | +7.1 (p = 0.016, Holm 0.35) | −2.4 | −2.8 |
| C_uci_macro − D_macro_only, monthly | **+20.3** | **+31.7** | **+22.2** | **+29.4** |
| C_uci_macro − D_macro_only, global | **+23.2** | **+20.5** | **+25.2** | **+33.2** |

Percentage points; bold = significant after Holm correction (adjusted p = 0.032 for all eight, the
smallest value possible for 32 tests with 2,000 resamples).

- **Customer and campaign information is what drives the ranking:** adding it to the macro columns
  improves every model by 20–33 pp on both metrics — the only comparisons in this family that survive
  the correction.
- **Macro data adds no reliable value on top of customer information** for any model (the largest gain,
  GBDT C vs A_base +7.1 pp, does not survive the correction).
- **`month`:** removing it improves GBDT's global ranking by +11.8 pp (unadjusted p = 0.004, not
  significant after correction); for the other models the effect is small in either direction.
  The period-identifier concern is therefore supported for GBDT only, and only suggestively.
