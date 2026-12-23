"""Exploratory experiment: customer MLP + LSTM over the previous months of macroeconomic data.

    uv run bankcall-sequence tune     # validation only: grid (seed 0) -> selection -> seeds 1, 2
    uv run bankcall-sequence test     # score the frozen selection once on the test months

STATUS: post-hoc and exploratory. This experiment was designed after the main test results had
been seen. It is NOT part of the pre-specified protocol (docs/experiment_protocol.md) and its
comparisons form their own exploratory family; it does not change any primary result.

Design
  * Customer branch: feature set A_base, encoded exactly as for the MLP (preprocessor fitted on the
    training months only); architecture and optimiser settings copied from the frozen MLP A_base
    selection. The window length, LSTM hidden size and loss weighting (E1/E2) are selected on
    validation, so a difference from the MLP reflects the sequence branch AND that selection
    (the frozen MLP A_base uses E1).
  * Sequence branch: the four external monthly series (unemployment, HICP inflation, consumer
    confidence, 3-month Euribor) for the W months ending one month BEFORE the call month
    (t-W ... t-1; the one-month lag matches feature set B_lag1). Each series is standardised with
    the mean and SD of the months that appear in the training windows only.
  * All customers in a month share one window. The training period spans 13 calendar months but
    only 10 of them contain calls, so there are 10 distinct training windows (7 validation, 9 test). The LSTM output is concatenated with the customer
    representation, so it can affect the within-month ranking only through interactions.
  * Grid (seed 0): LSTM hidden size {16, 32} x window {6, 12} x loss {E1, E2}; selection rule, early
    stopping, seeds and seed ensemble are the same as for the other neural models.
  * Test: metrics with bootstrap CIs, and paired bootstrap comparisons with the frozen MLP A_base,
    MLP B_lag1 (same macro series, one lagged value), logistic regression A_base and GBDT A_base;
    Holm correction within this experiment's own family.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time

import numpy as np
import pandas as pd
import torch

from bankcall.baselines import PRED_DIR, RESULTS, select
from bankcall.data import EXPECTED_MACRO_SERIES, SPLIT, load_macro
from bankcall.metrics import bootstrap_ci, evaluate, format_p, holm_adjust, paired_bootstrap
from bankcall.models.macro_lstm import MacroLSTMRanker
from bankcall.paths import REPORTS, ROOT
from bankcall.preprocess import Encoded, TabularPreprocessor, feature_columns, load_model_frame
from bankcall.train import TrainConfig, fit, predict

KEY = "mlp_lstm__A_base"
FEATURE_SET = "A_base"
LAG = 1
SEEDS = (0, 1, 2)
GRID = {"lstm_hidden": [16, 32], "window": [6, 12]}
N_BOOT_CI, N_BOOT_PAIRED = 1000, 2000
MODEL_DIR = ROOT / "models" / "sequence"
SELECTED_JSON = RESULTS / "sequence_selected.json"
VAL_CSV = RESULTS / "sequence_val.csv"
TEST_CSV = RESULTS / "sequence_test.csv"
SEEDS_CSV = RESULTS / "sequence_test_seeds.csv"
PAIRED_CSV = RESULTS / "sequence_paired.csv"
REPORT_MD = REPORTS / "sequence_experiment.md"
COMPARE_WITH = [("mlp", "A_base"), ("mlp", "B_lag1"), ("logreg", "A_base"), ("gbdt", "A_base")]


# ----------------------------------------------------------------------------- macro windows

def window_months(period: str, window: int, lag: int = LAG) -> list[str]:
    """Months t-lag-window+1 ... t-lag for call month t (oldest first)."""
    end = pd.Period(period, freq="M") - lag
    return [str(end - k) for k in range(window - 1, -1, -1)]


def fit_scaler(macro: pd.DataFrame, train_periods, window: int, lag: int = LAG) -> tuple[pd.Series, pd.Series]:
    """Mean / SD of each series over the months that appear in the training windows only."""
    months = sorted({m for p in set(train_periods) for m in window_months(p, window, lag)})
    vals = macro.loc[months, EXPECTED_MACRO_SERIES].astype(float)
    sd = vals.std(ddof=0).replace(0, 1.0)
    return vals.mean(), sd


def build_windows(macro: pd.DataFrame, periods: list[str], window: int, mean: pd.Series, sd: pd.Series,
                  lag: int = LAG) -> np.ndarray:
    """Array [len(periods), window, n_series] of standardised macro windows."""
    out = np.empty((len(periods), window, len(EXPECTED_MACRO_SERIES)), np.float32)
    for i, p in enumerate(periods):
        months = window_months(p, window, lag)
        missing = [m for m in months if m not in macro.index]
        if missing:
            raise ValueError(f"macro data missing for {missing} (window of {p})")
        out[i] = ((macro.loc[months, EXPECTED_MACRO_SERIES].astype(float) - mean) / sd).to_numpy()
    return out


def with_month_index(enc: Encoded, period: np.ndarray, index: dict[str, int]) -> Encoded:
    """Append the month index as the last numeric column (read by MacroLSTMRanker, not a feature)."""
    idx = np.array([index[p] for p in period], np.float32)[:, None]
    return Encoded(np.hstack([enc.x_num, idx]).astype(np.float32), enc.x_cat, enc.y)


# ----------------------------------------------------------------------------- setup

def base_params() -> dict:
    sel = json.loads((RESULTS / "deep_selected.json").read_text())["mlp__A_base"]["params"]
    return {k: sel[k] for k in ("emb_dim", "hidden", "dropout", "lr", "weight_decay")}


def grid() -> list[dict]:
    keys = sorted(GRID)
    return [{"loss": loss, **dict(zip(keys, vals))}
            for loss in ("E1", "E2") for vals in itertools.product(*(GRID[k] for k in keys))]


def label(params: dict) -> str:
    return f"{params['loss']} " + ", ".join(f"{k}={params[k]}" for k in sorted(params) if k != "loss")


def prepare():
    df, macro_cols = load_model_frame()
    num, cat = feature_columns(FEATURE_SET, macro_cols)
    parts = {s: df[df["split"] == s] for s in SPLIT}
    pre = TabularPreprocessor(num, cat).fit(parts["train"])
    periods = sorted(df["period"].unique())
    index = {p: i for i, p in enumerate(periods)}
    enc = {s: with_month_index(pre.transform(parts[s]), parts[s]["period"].to_numpy(), index) for s in SPLIT}
    return load_macro(), pre, parts, enc, periods


class Setup:
    def __init__(self):
        self.macro, self.pre, self.parts, self.enc, self.periods = prepare()
        self.base = base_params()
        self._windows: dict[int, torch.Tensor] = {}

    def windows(self, window: int) -> torch.Tensor:
        if window not in self._windows:
            mean, sd = fit_scaler(self.macro, self.parts["train"]["period"].unique(), window)
            self._windows[window] = torch.as_tensor(build_windows(self.macro, self.periods, window, mean, sd))
        return self._windows[window]

    def build(self, params: dict) -> MacroLSTMRanker:
        return MacroLSTMRanker(len(self.pre.numeric), self.pre.cardinalities, self.windows(params["window"]),
                               emb_dim=self.base["emb_dim"], hidden=tuple(self.base["hidden"]),
                               dropout=self.base["dropout"], lstm_hidden=params["lstm_hidden"])

    def train(self, params: dict, seed: int, device: str, quick: bool = False):
        torch.manual_seed(seed)
        cfg = TrainConfig(lr=self.base["lr"], weight_decay=self.base["weight_decay"], loss=params["loss"],
                          seed=seed, device=device, max_epochs=3 if quick else 50, patience=2 if quick else 5)
        val_period = self.parts["val"]["period"].to_numpy()
        net, hist = fit(self.build(params), self.enc["train"], self.enc["val"], val_period, cfg)
        res = evaluate(self.enc["val"].y, predict(net, self.enc["val"], device), val_period)
        return net, hist, res


def _weights(seed: int):
    return MODEL_DIR / f"{KEY}__seed{seed}.pt"


# ----------------------------------------------------------------------------- stages

def tune(device: str, quick: bool = False) -> None:
    s = Setup()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    t0, rows, cands = time.time(), [], []
    configs = grid()[:1] if quick else grid()
    for i, params in enumerate(configs, 1):
        net, hist, res = s.train(params, 0, device, quick)
        rows.append({"config": label(params), "seed": 0, "best_epoch": hist[-1]["best_epoch"], **res})
        cands.append((res, params, net))
        print(f"[{i}/{len(configs)}] {label(params):40s} val mP@10 {res['monthly_precision']:.3f} AP {res['ap']:.3f} "
              f"(epoch {hist[-1]['best_epoch']}, {time.time() - t0:.0f}s)")
    res0, params, net0 = select(cands)
    nets, results = {0: net0}, {0: res0}
    for seed in SEEDS[1:]:
        nets[seed], hist, results[seed] = s.train(params, seed, device, quick)
        rows.append({"config": label(params), "seed": seed, "best_epoch": hist[-1]["best_epoch"], **results[seed]})
    if quick:
        print("quick run: nothing saved")
        return
    for seed, net in nets.items():
        torch.save(net.state_dict(), _weights(seed))
    mp = [results[k]["monthly_precision"] for k in SEEDS]
    SELECTED_JSON.write_text(json.dumps({
        "key": KEY, "status": "post-hoc exploratory (designed after the main test results were seen)",
        "feature_set": FEATURE_SET, "lag": LAG, "series": EXPECTED_MACRO_SERIES, "base_mlp_params": s.base,
        "params": params, "label": label(params), "n_configs": len(configs),
        "val_monthly_precision_mean": float(np.mean(mp)), "val_monthly_precision_sd": float(np.std(mp, ddof=1)),
    }, indent=2))
    pd.DataFrame(rows).to_csv(VAL_CSV, index=False)
    print(f"selected [{label(params)}] val mP@10 {np.mean(mp):.3f} ± {np.std(mp, ddof=1):.3f}")


def _scores(model: str, fs: str, row_ids: np.ndarray) -> np.ndarray:
    p = pd.read_parquet(PRED_DIR / f"{model}__{fs}.parquet")
    return p[p["split"] == "test"].set_index("row_id").loc[row_ids, "score"].to_numpy()


def test(device: str) -> None:
    if not SELECTED_JSON.exists():
        raise SystemExit("run `uv run bankcall-sequence tune` first")
    sel = json.loads(SELECTED_JSON.read_text())
    s = Setup()
    if s.base != sel["base_mlp_params"]:
        raise SystemExit("MLP A_base selection changed since tuning; re-run tune")
    part = s.parts["test"]
    y, period, row_ids = part["target"].to_numpy(), part["period"].to_numpy(), part["row_id"].to_numpy()
    probs, seed_rows = [], []
    for seed in SEEDS:
        net = s.build(sel["params"])
        net.load_state_dict(torch.load(_weights(seed), map_location=device))
        p = predict(net.to(device), s.enc["test"], device)
        probs.append(p)
        seed_rows.append({"model": "mlp_lstm", "feature_set": FEATURE_SET, "seed": seed, **evaluate(y, p, period)})
    ens = np.mean(probs, axis=0)
    pd.DataFrame({"row_id": row_ids, "period": period, "split": "test", "score": ens}).to_parquet(
        PRED_DIR / f"{KEY}.parquet", index=False)
    ci = bootstrap_ci(y, ens, period, n_boot=N_BOOT_CI)
    test_row = {"model": "mlp_lstm", "feature_set": FEATURE_SET, "selected": sel["label"], **evaluate(y, ens, period),
                **{f"{m}_lo": v[0] for m, v in ci.items()}, **{f"{m}_hi": v[1] for m, v in ci.items()}}
    pd.DataFrame([test_row]).to_csv(TEST_CSV, index=False)
    pd.DataFrame(seed_rows).to_csv(SEEDS_CSV, index=False)

    rows = []
    for model, fs in COMPARE_WITH:
        other = _scores(model, fs, row_ids)
        for metric in ("monthly_precision", "global_precision"):
            r = paired_bootstrap(y, ens, other, period, metric=metric, n_boot=N_BOOT_PAIRED)
            rows.append({"family": "sequence_exploratory", "a": "mlp_lstm (A_base)", "b": f"{model} ({fs})",
                         "metric": metric, **r})
    paired = pd.DataFrame(rows)
    paired["p_holm"] = holm_adjust(paired["p_value"])
    paired.to_csv(PAIRED_CSV, index=False)
    write_report(sel, test_row, pd.DataFrame(seed_rows), paired)
    print(f"test mP@10 (ensemble) {test_row['monthly_precision']:.3f}; wrote {REPORT_MD.relative_to(ROOT)}")


def write_report(sel: dict, test_row: dict, seeds: pd.DataFrame, paired: pd.DataFrame) -> None:
    val = pd.read_csv(VAL_CSV)
    L = ["# Exploratory sequence experiment: customer MLP + macro LSTM", "",
         "**Post-hoc and exploratory**: designed after the main test results were seen; not part of the "
         "pre-specified protocol. Comparisons below form their own Holm family.", "",
         f"Selected configuration: `{sel['label']}` (customer branch = frozen MLP A_base settings "
         f"{sel['base_mlp_params']}); {sel['n_configs']} configurations tried with seed 0; macro window ends "
         f"{sel['lag']} month before the call month.", "",
         "Window length, LSTM hidden size and loss weighting were selected on validation; the frozen MLP A_base "
         "uses the unweighted loss (E1), so differences from the MLP are not due to the sequence branch alone. "
         "Distinct macro windows: 10 training months with calls (of 13 calendar months), 7 validation, 9 test.", "",
         "## Validation (seed 0 grid, then seeds 1-2 for the selection)", "",
         "| config | seed | best epoch | monthly P@10% | AP |", "|---|---:|---:|---:|---:|"]
    for _, r in val.iterrows():
        L.append(f"| {r['config']} | {r['seed']} | {r['best_epoch']} | {r['monthly_precision']:.3f} | {r['ap']:.3f} |")
    L += ["", "## Test (seed ensemble, 95% bootstrap CI within months)", "",
          "| metric | value | 95% CI |", "|---|---:|---|"]
    for m in ("monthly_precision", "monthly_lift", "global_precision", "global_lift", "ap"):
        L.append(f"| {m} | {test_row[m]:.3f} | [{test_row[m + '_lo']:.3f}, {test_row[m + '_hi']:.3f}] |")
    L += ["", f"Per seed monthly P@10%: " + ", ".join(f"{v:.3f}" for v in seeds["monthly_precision"]), "",
          "## Paired comparisons (2,000 paired bootstrap resamples; Holm within this table)", "",
          "| A | B | metric | diff (pp) | 95% CI (pp) | p | Holm p |", "|---|---|---|---:|---|---:|---:|"]
    for _, r in paired.iterrows():
        L.append(f"| {r['a']} | {r['b']} | {r['metric']} | {r['diff'] * 100:+.1f} | "
                 f"[{r['lo'] * 100:+.1f}, {r['hi'] * 100:+.1f}] | {format_p(r['p_value'], N_BOOT_PAIRED)} | "
                 f"{format_p(r['p_holm'], N_BOOT_PAIRED)} |")
    REPORT_MD.write_text("\n".join(L) + "\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Exploratory customer MLP + macro LSTM experiment (post-hoc).")
    ap.add_argument("stage", choices=["tune", "test"])
    ap.add_argument("--quick", action="store_true", help="tune: one configuration, 3 epochs, nothing saved")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args(argv)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    if args.stage == "tune":
        tune(args.device, args.quick)
    else:
        test(args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
