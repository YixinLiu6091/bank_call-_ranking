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
| SHA-256 of `bank-additional-full.csv` | `74adfc578bf77a7ff4bb1ba4a9f8709d9e3c6907342959c2c8416847e0afb4d8` (downloaded from UCI, 2026-12-19) |

## Variables

| Group | Variables | Known before the call? |
|---|---|---|
| Customer | age, job, marital, education | yes |
| Financial | default, housing, loan | yes |
| Campaign | contact, campaign, month, day_of_week | yes (campaign = contacts *in this campaign including this one*) |
| Previous campaign | pdays, previous, poutcome | yes |
| Economic context | emp.var.rate (quarterly), cons.price.idx (monthly), cons.conf.idx (monthly), euribor3m (daily), nr.employed (quarterly) | **partly — see "Information availability" below** |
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

These two checks confirm the month *boundaries* but not, on their own, the *year*. The year is
verified externally: the monthly mean of the dataset's `euribor3m` and `cons.conf.idx` is compared
with the official series (ECB 3-month Euribor; Eurostat consumer confidence for Portugal) taken
*k* calendar months away from the reconstructed month:

| internal | external | k = −12 | k = −1 | **k = 0** | k = +1 | k = +12 |
|---|---|---:|---:|---:|---:|---:|
| euribor3m | ECB Euribor 3M | 0.415 | 0.991 | **0.999** | 0.986 | −0.308 |
| cons.conf.idx | Eurostat consumer confidence | −0.374 | 0.800 | **0.895** | 0.679 | −0.150 |

(All 26 campaign months have data at every offset, since the external series run to 2011-12. With an older
download ending 2010-12, k = +12 has only 17 months, and restricting all offsets to those 17 common
months gives the same conclusion: Euribor 0.999 at k = 0 vs −0.261 / 0.235 at k = ∓12.)

The correlation peaks at k = 0 for both series and collapses when the year is shifted by one
(k = ±12), so the reconstructed calendar is aligned with real time. (The UCI confidence index has a
different level than the Eurostat series — e.g. −36.4 vs −23.3 in May 2008 — so it probably comes
from a different source or definition; the correlation, not the level, is what matters here.)

Months with **no rows in the public file**: 2008-09, 2009-01, 2009-02, 2010-01, 2010-02. This only
says the released dataset contains no contacts for those months; it is not evidence that the bank
ran no campaign then.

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
  metrics (Precision@k, Lift, average precision) are unaffected by a constant shift, which is another
  reason to evaluate as a ranking problem.
- The economic columns vary almost only between months (four take a single value per month;
  the daily `euribor3m` varies within months, but that is <0.1% of its variance), so a model can
  use them to "recognise" months. On a chronological split the test months have economic values never seen in
  training — an ablation **with vs. without economic features** is needed to show whether the
  model learns about customers or about the macro regime.
- Alternative to report as a robustness check (Step 5/9): a rolling-origin evaluation
  (train on months < t, test on month t) to avoid basing conclusions on one split.

## Finding 3 — what the optional macro-sequence experiment can and cannot do

Supported:
- Each row has a reliable (year, month), so **monthly external series can be joined**, and
  each campaign month can receive the sequence of the **preceding 12–24 months** of macro
  history (unemployment, inflation, consumer confidence, Euribor) as an LSTM/GRU input.
  `uv run bankcall-macro` downloads these series (Eurostat and ECB APIs) for 2006-01 → 2011-12.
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

## Information availability assumption

The UCI economic columns hold the value *for the month (or quarter) of the call*. Whether the bank
could have known that value when it placed the call depends on how often and how fast each series
is published. We use the following working assumption (encoded in `bankcall.data.ECON_AVAILABILITY`;
the release lags are inferred from publication frequency, not from verified release dates):

| column | frequency | known at call time? | reason |
|---|---|---|---|
| euribor3m | daily | yes | market rate published every business day |
| cons.conf.idx | monthly | uncertain | survey for month *t* is released around the end of month *t* |
| cons.price.idx | monthly | no | CPI for month *t* is released after month *t* ends |
| emp.var.rate | quarterly | no | released after the quarter ends |
| nr.employed | quarterly | no | released after the quarter ends |

Note that a month having *ended* does not mean its statistic has been *published*: a call on
1 March may happen before February's unemployment rate is released. Exact release calendars for
2008–2010 are not verified here, so the lag is treated as an assumption and varied.

### Experiments (feature sets, defined in `bankcall.data.FEATURE_SETS`)

| | features | role |
|---|---|---|
| **A** | customer + financial + campaign + previous-campaign (no economic data) | **primary model** — uses only information that is clearly known before the call |
| **B** | A + external macro series lagged by L = 1, 2, 3 months (`add_lagged_macro`) | economic-context experiment; the L = 1/2/3 sensitivity analysis replaces an unverified release calendar |
| **C** | A + the original five UCI economic columns | retrospective benchmark, comparable with prior work; may contain information not yet published at call time |

- A vs B answers RQ3: does economic context that was plausibly available help ranking?
- B vs C differ in **two** ways — timing (lagged vs same period) *and* the indicators themselves
  (Eurostat/ECB unemployment, inflation, confidence, Euribor vs the UCI employment/CPI/confidence/
  Euribor columns) — so their difference cannot be attributed to publication timing alone.
- Every campaign month has complete external data at lags 0–3 (`uv run bankcall-check`, section 6).
- `campaign` (number of contacts in this campaign, including the current one) is treated as known
  at call time: the bank knows how many times it has already called the customer.

## Limitations

- **No client ID.** Repeated contacts of the same person cannot be linked, so there are no
  per-customer behavioural sequences, and the 12 identical rows (identical on all 21 original
  columns) cannot be confirmed to be the same person contacted twice — they may be different people
  with identical attributes. Planned handling (Step 3): keep them in the main analysis and report a
  de-duplicated sensitivity check.
- **No exact date.** Only month and day of week are available; the year is reconstructed.
- **Selection: only contacted customers are in the data.** The bank chose whom to call, and that
  choice clearly changed over time (volume collapses after May 2009 while the success rate jumps).
  The model therefore estimates *P(subscribe | the customer was called)* for customers like those the
  bank chose to call. It does not measure the purchase propensity of the bank's whole customer base,
  and it cannot estimate how many sales the calls *caused* (that would need uplift modelling with a
  control group, which this data does not have).
- **Not causal.** The rise in the subscription rate over time may come from the economic regime,
  from a change in the bank's targeting, or both. The report must not interpret it as the causal
  effect of macro conditions.
- **Few distinct time points.** 26 months, with every row in a month sharing the same economic
  values, limits what any macro or sequence model can learn.
- **Single bank, single country, 2008–2010**, including the financial crisis; external validity is limited.

## Reproducibility

- Python and all package versions are pinned in `uv.lock`; `uv sync` recreates the environment.
  The development machine used Python 3.13.9 on macOS.
- Raw data: `uv run bankcall-download` (UCI), SHA-256 above. If the download fails, download the zip by
  hand and run `uv run bankcall-download --from-file <zip>`.
- External data: `uv run bankcall-macro` (Eurostat `une_rt_m`, `prc_hicp_manr`, `ei_bsco_m`; ECB
  `FM.M.U2.EUR.RT.MM.EURIBOR3MD_.HSTA`), range 2006-01 to 2011-12, downloaded 2026-12-19. These APIs can revise past values,
  so a later download may differ slightly.
- Every number in this card is regenerated by `uv run bankcall-check` (`reports/data_check.md`).
- Tests: `uv run pytest`.

## Files produced

| Path | Content | In git? |
|---|---|---|
| `data/raw/bank-additional-full.csv` | original UCI file | no (downloaded) |
| `data/external/macro_monthly.csv` | monthly macro series (optional) | no (downloaded) |
| `data/processed/bank_with_timeline.parquet` | raw + `row_id`, `year`, `month_num`, `period`, `month_index`, `target` | no (regenerated) |
| `reports/data_check.md` | verification report | yes |
| `reports/figures/monthly_volume_rate.png` | figure above | yes |
