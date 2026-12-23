# Data card

Run `uv run bankcall-download`, `uv run bankcall-macro` and `uv run bankcall-check`; all numbers are
regenerated in `reports/data_check.md`.

## Source

| | |
|---|---|
| Dataset | UCI Machine Learning Repository, *Bank Marketing* (id 222) — https://archive.ics.uci.edu/dataset/222/bank+marketing |
| File used | `bank-additional-full.csv` (inside `bank-additional.zip`) |
| Citation | Moro, S., Cortez, P., & Rita, P. (2014). *Decision Support Systems*, 62, 22–31. |
| License | CC BY 4.0 (as listed on the UCI page) |
| Rows × columns | 41,188 × 21 (20 inputs + target `y`) |
| Period | May 2008 – November 2010, rows ordered by date |
| SHA-256 of `bank-additional-full.csv` | `74adfc578bf77a7ff4bb1ba4a9f8709d9e3c6907342959c2c8416847e0afb4d8` (downloaded 2026-12-19) |
| External series (needed for B_lag1–3 and the LSTM experiment) | Eurostat `une_rt_m`, `prc_hicp_manr`, `ei_bsco_m`; ECB `FM.M.U2.EUR.RT.MM.EURIBOR3MD_.HSTA`; 2006-01 to 2011-12 |

## Variables

| Group | Variables | Used as input |
|---|---|---|
| Customer | age, job, marital, education | yes |
| Financial | default, housing, loan | yes |
| Campaign | contact, campaign, month, day_of_week | yes |
| Previous campaign | pdays, previous, poutcome | yes (pdays recoded, see `docs/preprocessing.md`) |
| Economic context | emp.var.rate, cons.price.idx, cons.conf.idx, euribor3m, nr.employed | only in feature sets C and D |
| Post-call | duration | **never** (only known after the call) |
| Target | y | — |

Missing values are coded as the category `"unknown"`; `pdays = 999` means "never contacted before".

## Timeline reconstruction

The file has `month` but no year. Rows are ordered by date and each calendar month is one
contiguous block, so `bankcall.data.add_timeline()` starts a new year where the month number
decreases. `bankcall.data.check_timeline()` verifies that the result covers 2008-05 to 2010-11
(26 months) and that the monthly indicator `cons.price.idx` is constant within each month.
`bankcall-check` additionally correlates the monthly mean of `euribor3m` and `cons.conf.idx` with
the external ECB / Eurostat series at offsets of −12 … +12 months (table in `reports/data_check.md`).

## Splits

| split | periods | rows |
|---|---|---:|
| train | 2008-05 – 2009-05 | 36,224 |
| val | 2009-06 – 2009-12 | 2,906 |
| test | 2010-03 – 2010-11 | 2,058 |

Rolling-origin blocks: `bankcall.data.ROLLING_BLOCKS` (see `docs/experiment_protocol.md`).

## Information-availability assumption

Encoded in `bankcall.data.ECON_AVAILABILITY` (inferred from publication frequency, not verified
release dates):

| column | frequency | assumed known at call time |
|---|---|---|
| euribor3m | daily | yes |
| cons.conf.idx | monthly | uncertain |
| cons.price.idx | monthly | no |
| emp.var.rate | quarterly | no |
| nr.employed | quarterly | no |

Feature set B therefore uses external series lagged by 1–3 months (`bankcall.data.add_lagged_macro`).

## Files

| Path | Content | In git |
|---|---|---|
| `data/raw/bank-additional-full.csv` | original UCI file | no (downloaded) |
| `data/external/macro_monthly.csv` | monthly external series | no (downloaded) |
| `data/processed/bank_with_timeline.parquet` | raw + `row_id`, `year`, `month_num`, `period`, `month_index`, `target` | no (regenerated) |
| `reports/data_check.md`, `reports/figures/monthly_volume_rate.png` | verification report and figure | yes |
