# Predicting Term Deposit Subscriptions Before a Bank Marketing Call

Code for ranking bank customers by their predicted probability of subscribing to a term deposit,
using only information available *before* the call.

Data: UCI Bank Marketing (`bank-additional-full.csv`, 41,188 calls, May 2008 – Nov 2010).
Models:

- Traditional baselines (scikit-learn): logistic regression and gradient-boosted decision trees.
- Deep learning models (PyTorch): MLP and FT-Transformer.
- Exploratory hybrid model (PyTorch): customer MLP combined with an LSTM encoder for historical macroeconomic sequences.

Main metric: Precision@10% / Lift@10% on later months (chronological split).

## Running without training

**1. Dashboard** (no data download, no weights needed):

```bash
uv sync
uv run streamlit run streamlit_app.py      # http://localhost:8501
```

**2. Reproduce the test results with the committed weights.** The final checkpoints are in the repository:
`models/deep/` (MLP and FT-Transformer, 5 feature sets × 3 seeds, each with its fitted preprocessor and a
`*_meta.json` file recording the configuration and SHA-256 fingerprints) and `models/sequence/` (exploratory
MLP + LSTM, 3 seeds). No neural network is retrained:

```bash
uv sync
uv run bankcall-download     # public UCI data
uv run bankcall-macro        # Eurostat / ECB series (B_lag1 and the LSTM)
uv run bankcall-preprocess
uv run bankcall-baselines    # scikit-learn baselines, a few minutes (needed for the paired tests)
uv run bankcall-deep test    # checks the checkpoint fingerprints, then scores the test months
uv run bankcall-sequence test
```

The scores are written to `reports/results/deep_test.csv` and `reports/results/sequence_test.csv` and should match
the committed files.

## Full pipeline (retrains everything)

```bash
uv sync                    # create .venv and install dependencies
uv run bankcall-download   # download + validate the UCI data into data/raw/
uv run bankcall-macro      # monthly Eurostat / ECB series into data/external/; required for B_lag1-3 and the LSTM experiment
uv run bankcall-check      # verification report -> reports/data_check.md + figure
uv run bankcall-eda        # EDA -> reports/eda.md + reports/figures/eda/
uv run bankcall-preprocess # features -> data/processed/features/ + reports/preprocessing.md
uv run bankcall-baselines  # random / logistic regression / GBDT -> reports/baselines.md
uv run bankcall-deep tune --force  # MLP + FT-Transformer grid search, validation only (hours; resumable).
                                  # Without --force, the committed weights are verified and reused.
                                  # --force replaces the committed weights and validation results.
uv run bankcall-deep test  # score test once, paired tests vs baselines -> reports/deep_models.md
uv run bankcall-deep rolling # rolling-origin robustness for the neural models -> reports/deep_rolling.md
uv run bankcall-deep curves  # training curves of the selected configurations
uv run bankcall-ablations   # E1/E2, seed stability, lift CIs, feature-set comparisons -> reports/ablations.md
uv run bankcall-evaluate    # unified comparison, Precision@K / lift / gains, monthly, forest plot -> reports/evaluation.md
uv run bankcall-interpret   # coefficients + permutation importance -> reports/interpretability.md
uv run bankcall-sequence tune && uv run bankcall-sequence test  # exploratory MLP + macro LSTM (post-hoc); tune replaces models/sequence/
uv run bankcall-dashboard-data # aggregate tables for the dashboard -> dashboard/data/ (no customer rows)
uv run pytest              # tests
```

If the UCI download fails, download the zip by hand from
https://archive.ics.uci.edu/dataset/222/bank+marketing and run
`uv run bankcall-download --from-file path/to/bank+marketing.zip`.

## Interactive dashboard

```bash
uv sync
uv run streamlit run streamlit_app.py      # opens http://localhost:8501
```

The dashboard (Streamlit + Plotly) reads only committed files — `reports/results/*.csv` and the aggregate
tables in `dashboard/data/` — so it runs from a fresh clone without data downloads, model weights or
retraining. Pages:

| page | content |
|---|---|
| Project Overview | dataset and test-set KPIs, research questions, workflow, primary vs exploratory results |
| Data Explorer | subscription rate by job, education, age, month, previous outcome and split; date / split / job / education / age filters |
| Model Comparison | 4 models × 5 feature sets, 5 metrics with 95% bootstrap CIs, heatmap, Precision@K / lift / gains curves, Holm-adjusted forest plot, downloadable table |
| Marketing Budget Simulator | calls, expected subscribers, precision, lift, coverage, cost, gross / net value vs random ranking for a 1–100% monthly budget |
| Model Explainability | logistic-regression coefficients and permutation importance (A_base) per model |
| Temporal Robustness | monthly Precision@10%, monthly base rate, rolling-origin blocks (2009 development vs 2010 out-of-sample), seed stability, feature-set ablation |

Notes:

- The Job / Education / Age filters of the Data Explorer need the public UCI rows locally
  (`uv run bankcall-download`); without them the page uses the committed one-way aggregates and only the
  date and split filters apply.
- The simulator reads the saved budget curves (`eval_curves.csv`): each month the top ceil(budget × customers)
  are called and random ranking uses the same calls. Value per subscriber and cost per call are assumptions.
- After re-running the evaluation, refresh the aggregates with `uv run bankcall-dashboard-data`.
- Code: `streamlit_app.py`, `dashboard/` (separate from the modelling code in `src/bankcall/`);
  tests: `tests/test_dashboard.py`, `tests/test_simulator.py`.

## Repository layout

```
src/bankcall/
  paths.py        project paths
  data.py         schema, validation, timeline reconstruction, splits, feature groups, leakage list
  download.py     UCI download (handles nested zips)
  macro.py        Eurostat / ECB macro series (needed for B_lag1-3 and the LSTM experiment)
  check_data.py   data verification report and figure
  eda.py          exploratory statistics and figures
  preprocess.py   train-only fitted preprocessing; feature sets A, A_no_month, *_agebins, B_lag1-3, C, D
  metrics.py      global and monthly Precision@K / lift, average precision (AP), bootstrap CIs, Holm correction
  baselines.py    tuned baselines, E1/E2 loss factor, rolling-origin evaluation
  models/         PyTorch MLP (embeddings), FT-Transformer, macro-LSTM ranker
  train.py        training loop: BCEWithLogitsLoss (E1/E2), AdamW, early stopping on validation
  deep_models.py  grid search + seeds (tune), test scoring + paired tests (test), rolling origin (rolling),
                  training curves (curves), checkpoint fingerprints (fingerprint)
  ablations.py    loss / seed / lift / feature-set analyses from existing results
  evaluate.py     unified evaluation, budget curves, business back-test, cost scenarios
  interpret.py    logistic-regression coefficients and permutation importance
  sequence_experiment.py exploratory customer MLP + macro LSTM (post-hoc, separate Holm family)
  dashboard_data.py aggregate (non-identifying) tables for the dashboard
streamlit_app.py  dashboard entry point
dashboard/
  data_loader.py, simulator.py, charts.py, components.py, theme.py, views/ (one module per page)
  data/           committed aggregate tables
docs/
  data_card.md           dataset, timeline reconstruction, splits, availability assumptions
  eda.md                 EDA design and outputs
  preprocessing.md       preprocessing rules and feature sets
  experiment_protocol.md experimental protocol (splits, models, search spaces, selection, changes)
  baselines.md           baseline models, procedure, outputs
  deep_models.md         neural architectures, training, search space, how to run, reproducibility
  ablations.md           ablation and sensitivity analyses
  evaluation.md          evaluation, business back-test and interpretability: definitions and outputs
  sequence_experiment.md exploratory macro-sequence (LSTM) experiment
reports/                 generated tables and figures
tests/                   pytest
data/                    raw / external / processed (git-ignored, regenerated by scripts)
models/                  final checkpoints: deep/ (MLP, FT-Transformer) and sequence/ (MLP + LSTM)
```
