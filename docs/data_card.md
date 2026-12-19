# Data Card (Step 2)

All numbers below are produced by `uv run bankcall-check` (full output in
`reports/data_check.md`).

## Source

| | |
|---|---|
| Dataset | UCI Machine Learning Repository, *Bank Marketing* (id 222) — https://archive.ics.uci.edu/dataset/222/bank+marketing |
| File used | `bank-additional-full.csv` (inside `bank-additional.zip`) |
| Citation | Moro, S., Cortez, P., & Rita, P. (2014). *Decision Support Systems*, 62, 22–31. |
| License | CC BY 4.0 (as listed on the UCI page) |
| Rows × columns | 41,188 × 21 (20 inputs + target `y`) |
| Period | May 2008 – November 2010, rows ordered by date |
| Target | `y` = client subscribed a term deposit (yes 11.27%, no 88.73%) |
| Download | `uv run bankcall-download` (validates row count and schema, prints sha256) |

## Variables

| Group | Variables | Known before the call? |
|---|---|---|
| Customer | age, job, marital, education | yes |
| Financial | default, housing, loan | yes |
| Campaign | contact, campaign, month, day_of_week | yes (campaign = contacts *in this campaign including this one*) |
| Previous campaign | pdays, previous, poutcome | yes |
| Economic context | emp.var.rate (quarterly), cons.price.idx (monthly), cons.conf.idx (monthly), euribor3m (daily), nr.employed (quarterly) | yes |
| **Leakage** | **duration** | **no — dropped** |
| Target | y | — |

Data quality notes:
- No NaNs; missing values are coded as the category `"unknown"`. Largest: `default` 20.9%,
  `education` 4.2%, `housing`/`loan` 2.4%. Keep `unknown` as its own category.
- `pdays == 999` means "never contacted before" for 96.3% of rows — must be split into a
  binary flag plus a numeric value, not used as a raw number.
- 12 exact duplicate rows (negligible; keep or drop, but document the choice).
- `duration` correlates 0.41 with the target and `duration == 0` always means `y = no`.
  It is excluded from every model.

## Finding 1 — the calendar timeline can be reconstructed

The file has `month` but no year. Because rows are ordered by date and every calendar month
is one contiguous block, the year increments exactly where the month number goes down
(e.g. Dec → Mar). The reconstruction is verified two ways:

1. the result covers exactly **26 months, 2008-05 → 2010-11**, matching the UCI description;
2. the *monthly* indicator `cons.price.idx` takes **a single value inside every reconstructed
   month**, and a different value in every month.

As a further plausibility check, the average `euribor3m` per reconstructed month follows the
real 3-month Euribor path (≈4.9% in mid-2008, falling to ≈1.6% by March 2009 and ≈0.7% in
late 2009). `uv run bankcall-check` makes this check quantitative once the ECB series has been
downloaded (`uv run bankcall-macro`).

Months absent from the data: 2008-09, 2009-01, 2009-02, 2010-01, 2010-02.

Implementation: `bankcall.data.add_timeline()` / `check_timeline()`; tested in `tests/test_data.py`.

## Finding 2 — strong distribution shift over time

| Year | Calls | Subscription rate |
|---|---:|---:|
| 2008 | 27,690 | 4.8% |
| 2009 | 11,440 | 19.5% |
| 2010 | 2,058 | 52.1% |

![monthly volume and rate](../reports/figures/monthly_volume_rate.png)

Call volume collapses after May 2009 while the success rate jumps from ~5% to ~40–55%. The
bank was evidently calling far fewer, more selected customers later on (and the crisis
changed the economic regime). Consequences for the design:

- **Chronological split is still the right choice** (it is what the bank would face), but the
  test set's base rate is very different from training. With the proposed split:

  | split | periods | rows | yes rate |
  |---|---|---:|---:|
  | train | 2008-05 → 2009-05 | 36,224 | 6.7% |
  | val | 2009-06 → 2009-12 | 2,906 | 39.1% |
  | test | 2010-03 → 2010-11 | 2,058 | 52.1% |

- **Precision@10% must always be reported next to the random-ranking baseline** (= the test
  base rate, 52.1%). On this test set the maximum possible Lift@10% is 1/0.521 ≈ 1.92, so
  lifts will look small compared with Moro et al.; that is a property of the split, not a
  failure of the model.
- Calibrated probabilities from training will be far too low on the test months. Ranking
  metrics (Precision@k, Lift, PR-AUC) are unaffected by a constant shift, which is another
  reason to evaluate as a ranking problem.
- The economic columns are constant within a month, so a model can use them to "recognise"
  months. On a chronological split the test months have economic values never seen in
  training — an ablation **with vs. without economic features** is needed to show whether the
  model learns about customers or about the macro regime.
- Alternative to report as a robustness check (Step 5/9): a rolling-origin evaluation
  (train on months < t, test on month t) to avoid basing conclusions on one split.

## Finding 3 — what the optional macro-sequence experiment can and cannot do

Supported:
- Each row has a reliable (year, month), so **monthly external series can be joined**, and
  each campaign month can receive the sequence of the **preceding 12–24 months** of macro
  history (unemployment, inflation, consumer confidence, Euribor) as an LSTM/GRU input.
  `uv run bankcall-macro` downloads these series (Eurostat and ECB APIs) for 2006-01 → 2010-12.
- To avoid look-ahead, the sequence for month *t* must end at month *t−1* (monthly statistics
  are published after the month ends).

Not supported:
- There is **no client ID and no exact date**, so rows cannot be linked into per-customer
  sequences. Any "customer history" is limited to the provided summary columns
  (`previous`, `pdays`, `poutcome`, `campaign`).
- There are only **26 distinct months**, so every row in a month gets the same macro sequence.
  The sequence model therefore has 26 distinct sequence inputs; it can describe the regime but
  cannot learn rich temporal dynamics. This should be stated honestly in the report and is a
  point worth confirming with the instructor before investing much time.

## Files produced

| Path | Content | In git? |
|---|---|---|
| `data/raw/bank-additional-full.csv` | original UCI file | no (downloaded) |
| `data/external/macro_monthly.csv` | monthly macro series (optional) | no (downloaded) |
| `data/processed/bank_with_timeline.parquet` | raw + `row_id`, `year`, `month_num`, `period`, `month_index`, `target` | no (regenerated) |
| `reports/data_check.md` | verification report | yes |
| `reports/figures/monthly_volume_rate.png` | figure above | yes |
