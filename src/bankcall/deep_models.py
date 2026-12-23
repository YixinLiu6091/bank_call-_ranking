"""Steps 7-8: MLP and FT-Transformer experiments (PyTorch), in two separate stages.

    uv run bankcall-deep tune                 # validation only: grid search + 3 seeds, resumable
    uv run bankcall-deep tune --quick         # smoke test: tiny grid, few epochs, A_base only
    uv run bankcall-deep test                 # once ALL selections exist: score test, compare
    uv run bankcall-deep curves               # training curves of the selected configurations (validation only)
    uv run bankcall-deep rolling              # rolling-origin blocks with frozen configs and fixed epochs
    uv run bankcall-deep fingerprint          # add fingerprints to weights trained before they existed

Stage `tune` (never touches the test split)
  1. For each (model, feature set): train every grid configuration × {E1, E2} with seed 0;
     early stopping on validation monthly Precision@10%.
  2. Select with the same rule as the baselines (within 0.5 pp of the best validation monthly
     Precision@10% = tied, tie-break validation AP).
  3. Retrain the selected configuration with seeds 1 and 2.
  4. Save weights (models/deep/), training curves, all validation results and the selection
     (reports/results/deep_selected.json, committed to git = the frozen experiment).
  Re-running: a pair is skipped only if its 3 seed weights and preprocessor exist *and* were
  trained with the frozen configuration. The final weights are committed, so in a fresh clone
  every pair verifies and is skipped; if the weights are missing, the frozen configuration is
  retrained for the 3 seeds without re-running the grid (frozen result files untouched).
  `--force` re-runs the full grid and *replaces* that pair's rows.

Stage `rolling` (robustness, RQ2): for each rolling-origin block, refit the preprocessor and each
  seed of the frozen configuration on all months before the block, training for the *fixed* number
  of epochs restored in the tuning run (no early stopping on the evaluated block), then average the
  3 seeds' probabilities on the block.

Stage `test` (run once, after tuning is complete for every requested pair)
  * per seed: test metrics -> mean ± SD over the 3 seeds
  * seed ensemble (mean of the 3 seeds' probabilities): metrics + bootstrap CIs, used for the
    paired comparisons with the baselines
  * official run = all models x all neural feature sets with baseline predictions available, so
    the primary family always has its 8 pre-specified tests; any partial run (subset of models or
    feature sets) writes to reports/results/partial/ and never overwrites the official results
  * paired bootstrap comparisons with Holm-Bonferroni correction, in two families:
      primary     : neural model vs logistic regression / GBDT on the same feature set,
                    A_base and A_no_month, monthly Precision@10%
      exploratory : everything else (global metric, other feature sets, MLP vs FT-Transformer)
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import itertools
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from bankcall.baselines import PRED_DIR, RESULTS, ROLLING_SETS, select
from bankcall.data import SPLIT, rolling_folds
from bankcall.metrics import bootstrap_ci, evaluate, format_p, holm_adjust, paired_bootstrap
from bankcall.models import MLP, FTTransformer
from bankcall.paths import FIGURES, RAW_CSV, REPORTS, ROOT
from bankcall.preprocess import TabularPreprocessor, feature_columns, load_model_frame
from bankcall.train import TrainConfig, fit, fit_fixed_epochs, predict

MODEL_DIR = ROOT / "models" / "deep"
SELECTED_JSON = RESULTS / "deep_selected.json"
VAL_CSV = RESULTS / "deep_val.csv"
CURVES_CSV = RESULTS / "deep_curves.csv"
DEEP_SETS = ["A_base", "A_no_month", "B_lag1", "C_uci_macro", "D_macro_only"]
MODELS = ["mlp", "ft"]
SEEDS = (0, 1, 2)
N_BOOT_CI, N_BOOT_PAIRED = 1000, 2000

GRIDS = {
    "mlp": {"emb_dim": [8, 16], "hidden": [(128, 128), (256, 128)], "dropout": [0.1, 0.3],
            "lr": [1e-3], "weight_decay": [1e-5, 1e-4]},
    "ft": {"d_token": [32, 64], "n_blocks": [2, 3], "attention_dropout": [0.1, 0.2],
           "lr": [1e-4, 3e-4], "weight_decay": [1e-5]},
}
QUICK_GRIDS = {
    "mlp": {"emb_dim": [8], "hidden": [(128, 128)], "dropout": [0.1], "lr": [1e-3], "weight_decay": [1e-5]},
    "ft": {"d_token": [32], "n_blocks": [2], "attention_dropout": [0.1], "lr": [3e-4], "weight_decay": [1e-5]},
}
TRAIN_KEYS = {"lr", "weight_decay"}


def grid(model: str, quick: bool) -> list[dict]:
    g = (QUICK_GRIDS if quick else GRIDS)[model]
    keys = sorted(g)
    return [{"loss": loss, **dict(zip(keys, vals))}
            for loss in ("E1", "E2") for vals in itertools.product(*(g[k] for k in keys))]


def label(params: dict) -> str:
    """Readable configuration label. Lists are shown as tuples, so params read back from JSON
    (where tuples become lists) give the same label as at tuning time."""
    def fmt(v):
        return tuple(v) if isinstance(v, list) else v
    return f"{params['loss']} " + ", ".join(f"{k}={fmt(v)}" for k, v in sorted(params.items()) if k != "loss")


def build_model(model: str, params: dict, n_num: int, cards: list[int]) -> torch.nn.Module:
    arch = {k: v for k, v in params.items() if k not in TRAIN_KEYS | {"loss"}}
    if model == "mlp":
        return MLP(n_num, cards, emb_dim=arch["emb_dim"], hidden=tuple(arch["hidden"]), dropout=arch["dropout"])
    return FTTransformer(n_num, cards, d_token=arch["d_token"], n_blocks=arch["n_blocks"],
                         attention_dropout=arch["attention_dropout"])


def train_cfg(params: dict, seed: int, device: str, quick: bool) -> TrainConfig:
    return TrainConfig(lr=params["lr"], weight_decay=params["weight_decay"], loss=params["loss"], seed=seed,
                       device=device, max_epochs=3 if quick else 50, patience=2 if quick else 5)


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def _replace_rows(path: Path, model: str, fs: str, rows: list[dict]) -> None:
    """Write `rows` for (model, feature set), replacing any earlier rows of that pair (no duplicates)."""
    new = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path)
        old = old[~((old["model"] == model) & (old["feature_set"] == fs))]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)


def _weights(key: str, seed: int, quick: bool = False) -> Path:
    return MODEL_DIR / f"{key}__seed{seed}{'_quick' if quick else ''}.pt"


def _meta(key: str) -> Path:
    return MODEL_DIR / f"{key}_meta.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def preprocessor_fingerprint(pre_state: dict) -> str:
    """Hash of a preprocessor's fitted state (vocabularies, means, SDs), independent of key order."""
    return hashlib.sha256(json.dumps(pre_state, sort_keys=True).encode()).hexdigest()


_DATA_SHA: dict[str, str] = {}


def data_fingerprint() -> str | None:
    if not RAW_CSV.exists():
        return None
    if "raw" not in _DATA_SHA:
        _DATA_SHA["raw"] = sha256_file(RAW_CSV)
    return _DATA_SHA["raw"]


def _code_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, timeout=5).stdout.strip() or None
    except Exception:
        return None


def verify_checkpoint(key: str, label_: str, pre: TabularPreprocessor | None = None) -> list[str]:
    """Problems with the saved checkpoint of `key` (empty list = usable).

    Checks: every seed's weights + preprocessor + provenance file exist; the provenance names the
    frozen configuration; weight files match their recorded SHA-256 (not corrupted or replaced); the
    raw data file matches the one used for training; if `pre` is given, the saved preprocessor equals
    the one refitted now from the current data and code.
    """
    files = [_weights(key, s) for s in SEEDS] + [MODEL_DIR / f"{key}_preprocessor.json", _meta(key)]
    missing = [f.name for f in files if not f.exists()]
    if missing:
        return [f"missing files: {missing}"]
    meta = _load_json(_meta(key))
    problems = []
    trained = label(meta["params"]) if "params" in meta else meta.get("label")
    if trained != label_:
        problems.append(f"trained with [{trained}], frozen configuration is [{label_}]")
    recorded = meta.get("weights_sha256")
    if not recorded:
        problems.append("no weight fingerprints recorded (run `uv run bankcall-deep fingerprint`)")
    else:
        bad = [s for s in SEEDS if recorded.get(str(s)) != sha256_file(_weights(key, s))]
        if bad:
            problems.append(f"weight file(s) changed since training for seeds {bad}")
    data_now = data_fingerprint()
    if meta.get("data_sha256") and data_now and meta["data_sha256"] != data_now:
        problems.append("raw data file differs from the one used for training")
    saved_pre = _load_json(MODEL_DIR / f"{key}_preprocessor.json")
    if meta.get("preprocessor_sha256") and preprocessor_fingerprint(saved_pre) != meta["preprocessor_sha256"]:
        problems.append("saved preprocessor file changed since training")
    if pre is not None and preprocessor_fingerprint(pre.__dict__) != preprocessor_fingerprint(saved_pre):
        problems.append("preprocessor refitted from current data/code differs from the saved one")
    return problems


def weights_complete(key: str, label_: str, pre: TabularPreprocessor | None = None) -> bool:
    return not verify_checkpoint(key, label_, pre)


def _train_seed(model: str, params: dict, seed: int, pre, enc, parts, val_period, device, quick):
    torch.manual_seed(seed)
    net = build_model(model, params, len(pre.numeric), pre.cardinalities)
    net, hist = fit(net, enc["train"], enc["val"], val_period, train_cfg(params, seed, device, quick))
    res = evaluate(parts["val"]["target"].to_numpy(), predict(net, enc["val"], device), val_period)
    return net, hist, res


def write_meta(key: str, params: dict, best_epochs: dict[int, int], pre_state: dict, note: str | None = None) -> None:
    """Provenance + fingerprints of a checkpoint: configuration, best epoch per seed, SHA-256 of every
    weight file, of the fitted preprocessor and of the raw data, code commit and library version."""
    meta = {"label": label(params), "params": params,
            "best_epochs": {str(k): int(v) for k, v in best_epochs.items()},
            "weights_sha256": {str(s): sha256_file(_weights(key, s)) for s in SEEDS},
            "preprocessor_sha256": preprocessor_fingerprint(pre_state),
            "data_sha256": data_fingerprint(), "code_commit": _code_commit(), "torch": torch.__version__,
            "written": dt.datetime.now().isoformat(timespec="seconds")}
    if note:
        meta["note"] = note
    _meta(key).write_text(json.dumps(meta, indent=2))


def _save(key: str, nets: dict, pre, params: dict, quick: bool, best_epochs: dict[int, int]) -> None:
    for seed, net in nets.items():
        torch.save(net.state_dict(), _weights(key, seed, quick))
    if not quick:
        pre.to_json(MODEL_DIR / f"{key}_preprocessor.json")
        write_meta(key, params, best_epochs, pre.__dict__)


def prepare(fs: str, df: pd.DataFrame, macro_cols: list[str]):
    num, cat = feature_columns(fs, macro_cols)
    parts = {s: df[df["split"] == s] for s in SPLIT}
    pre = TabularPreprocessor(num, cat).fit(parts["train"])
    return pre, parts, {s: pre.transform(parts[s]) for s in SPLIT}


# --------------------------------------------------------------------------- stage: tune

def tune(models, sets, quick: bool, device: str, force: bool) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    selected_path = RESULTS / ("deep_selected_quick.json" if quick else "deep_selected.json")
    selected = _load_json(selected_path)
    df, macro_cols = load_model_frame()
    t0 = time.time()
    for fs in sets:
        pre, parts, enc = prepare(fs, df, macro_cols)
        val_period = parts["val"]["period"].to_numpy()
        for model in models:
            key = f"{model}__{fs}"
            if key in selected and not force:
                frozen = selected[key]
                problems = verify_checkpoint(key, frozen["label"], pre)
                if not problems:
                    print(f"skip {key} (frozen selection; weights verified; --force re-runs the grid)")
                    continue
                print(f"{key}: checkpoint not usable: {'; '.join(problems)}")
                # fresh clone: selection is committed but weights are not -> retrain the frozen config
                print(f"{key}: weights missing -> retraining the frozen configuration [{frozen['label']}] "
                      f"for seeds {SEEDS} (no grid search; frozen result files unchanged)")
                nets, best = {}, {}
                for seed in SEEDS:
                    nets[seed], hist, res = _train_seed(model, frozen["params"], seed, pre, enc, parts, val_period,
                                                        device, quick)
                    best[seed] = hist[-1]["best_epoch"]
                    print(f"  seed {seed}: val mP@10 {res['monthly_precision']:.3f} (best epoch {best[seed]})")
                _save(key, nets, pre, frozen["params"], quick, best)
                continue
            candidates, val_rows, curve_rows = [], [], []
            configs = grid(model, quick)
            for i, params in enumerate(configs, 1):
                net, hist, res = _train_seed(model, params, 0, pre, enc, parts, val_period, device, quick)
                val_rows.append({"model": model, "feature_set": fs, "config": label(params), "seed": 0,
                                 "best_epoch": hist[-1]["best_epoch"], **res})
                curve_rows += [{"model": model, "feature_set": fs, "config": label(params), "seed": 0, **h} for h in hist]
                candidates.append((res, params, net))
                print(f"{key:22s} [{i:2d}/{len(configs)}] {label(params):60s} val mP@10 {res['monthly_precision']:.3f} "
                      f"AP {res['ap']:.3f} (epoch {hist[-1]['best_epoch']}, {time.time() - t0:.0f}s)")
            res0, params, net0 = select(candidates)
            seed_results, nets = {0: res0}, {0: net0}
            best = {0: next(r["best_epoch"] for r in val_rows if r["config"] == label(params) and r["seed"] == 0)}
            for seed in SEEDS[1:]:
                nets[seed], hist, seed_results[seed] = _train_seed(model, params, seed, pre, enc, parts, val_period,
                                                                   device, quick)
                val_rows.append({"model": model, "feature_set": fs, "config": label(params), "seed": seed,
                                 "best_epoch": hist[-1]["best_epoch"], **seed_results[seed]})
                curve_rows += [{"model": model, "feature_set": fs, "config": label(params), "seed": seed, **h} for h in hist]
                best[seed] = hist[-1]["best_epoch"]
            _save(key, nets, pre, params, quick, best)
            mp = [seed_results[s]["monthly_precision"] for s in SEEDS]
            ap = [seed_results[s]["ap"] for s in SEEDS]
            selected[key] = {"model": model, "feature_set": fs, "params": params, "label": label(params),
                             "n_configs": len(configs),
                             "val_monthly_precision_mean": float(np.mean(mp)), "val_monthly_precision_sd": float(np.std(mp, ddof=1)),
                             "val_ap_mean": float(np.mean(ap)), "val_ap_sd": float(np.std(ap, ddof=1))}
            if not quick:
                _replace_rows(VAL_CSV, model, fs, val_rows)
                _replace_rows(CURVES_CSV, model, fs, curve_rows)
            selected_path.write_text(json.dumps(selected, indent=2))
            print(f"==> {key}: selected [{label(params)}]  val mP@10 {np.mean(mp):.3f} ± {np.std(mp, ddof=1):.3f} over 3 seeds")


# --------------------------------------------------------------------------- stage: test

def _baseline_scores(model: str, fs: str, row_ids: np.ndarray) -> np.ndarray | None:
    path = PRED_DIR / f"{model}__{fs}.parquet"
    if not path.exists():
        return None
    p = pd.read_parquet(path)
    p = p[p["split"] == "test"].set_index("row_id")
    return p.loc[row_ids, "score"].to_numpy()


def test(models, sets, device: str) -> None:
    selected = _load_json(SELECTED_JSON)
    missing = [f"{m}__{fs}" for fs in sets for m in models if f"{m}__{fs}" not in selected]
    if missing:
        raise SystemExit(f"tuning not finished for {missing}; run `uv run bankcall-deep tune` first")
    no_weights = {f"{m}__{fs}": verify_checkpoint(f"{m}__{fs}", selected[f"{m}__{fs}"]["label"])
                  for fs in sets for m in models}
    no_weights = {k: v for k, v in no_weights.items() if v}
    if no_weights:
        raise SystemExit(f"checkpoints not usable: {no_weights}; run `uv run bankcall-deep tune` "
                         "(it retrains frozen configurations) or `uv run bankcall-deep fingerprint`")
    base_missing = [f"{b}__{fs}" for fs in sets for b in ("logreg", "gbdt")
                    if not (PRED_DIR / f"{b}__{fs}.parquet").exists()]
    official = sorted(models) == sorted(MODELS) and sorted(sets) == sorted(DEEP_SETS) and not base_missing
    out_dir, rep_dir = (RESULTS, REPORTS) if official else (RESULTS / "partial", REPORTS / "partial")
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)
    if not official:
        print(f"PARTIAL run (models={models}, sets={sets}, missing baseline predictions={base_missing}): "
              f"results go to {out_dir}, official results are not touched")
    df, macro_cols = load_model_frame()
    seed_rows, ens_rows, scores = [], [], {}
    for fs in sets:
        pre, parts, enc = prepare(fs, df, macro_cols)
        y, period = parts["test"]["target"].to_numpy(), parts["test"]["period"].to_numpy()
        row_ids = parts["test"]["row_id"].to_numpy()
        for model in models:
            key = f"{model}__{fs}"
            params = selected[key]["params"]
            problems = verify_checkpoint(key, selected[key]["label"], pre)
            if problems:
                raise SystemExit(f"{key}: {'; '.join(problems)}")
            probs = []
            for seed in SEEDS:
                net = build_model(model, params, len(pre.numeric), pre.cardinalities)
                net.load_state_dict(torch.load(_weights(key, seed), map_location=device))
                net.to(device)
                p = predict(net, enc["test"], device)
                probs.append(p)
                seed_rows.append({"model": model, "feature_set": fs, "seed": seed, **evaluate(y, p, period)})
            ens = np.mean(probs, axis=0)
            scores[(model, fs)] = ens
            ci = bootstrap_ci(y, ens, period, n_boot=N_BOOT_CI)
            ens_rows.append({"model": model, "feature_set": fs, "selected": selected[key]["label"], **evaluate(y, ens, period),
                             **{f"{m}_lo": v[0] for m, v in ci.items()}, **{f"{m}_hi": v[1] for m, v in ci.items()}})
            if official:
                pd.DataFrame({"row_id": row_ids, "period": period, "split": "test", "score": ens}).to_parquet(
                    PRED_DIR / f"{key}.parquet", index=False)
            print(f"{key:22s} test mP@10 (ensemble) {ens_rows[-1]['monthly_precision']:.3f}")
        for base in ("logreg", "gbdt"):
            s = _baseline_scores(base, fs, row_ids)
            if s is not None:
                scores[(base, fs)] = s
        scores[("_y", fs)], scores[("_period", fs)] = y, period

    # paired comparisons
    rows = []
    for fs in sets:
        y, period = scores[("_y", fs)], scores[("_period", fs)]
        pairs = [(m, b) for m in models for b in ("logreg", "gbdt")]
        if len(models) == 2:
            pairs.append(("ft", "mlp"))
        for a, b in pairs:
            if (a, fs) not in scores or (b, fs) not in scores:
                continue
            for metric in ("monthly_precision", "global_precision"):
                primary = metric == "monthly_precision" and fs in ("A_base", "A_no_month") and b in ("logreg", "gbdt")
                r = paired_bootstrap(y, scores[(a, fs)], scores[(b, fs)], period, metric=metric, n_boot=N_BOOT_PAIRED)
                rows.append({"family": "primary" if primary else "exploratory", "feature_set": fs, "a": a, "b": b,
                             "metric": metric, **r})
    paired = pd.DataFrame(rows)
    n_primary = int((paired["family"] == "primary").sum())
    if official and n_primary != 8:
        raise SystemExit(f"official run must contain the 8 pre-specified primary tests, found {n_primary}")
    paired["p_holm"] = np.nan
    for fam, g in paired.groupby("family"):
        paired.loc[g.index, "p_holm"] = holm_adjust(g["p_value"])

    seed_df, ens_df = pd.DataFrame(seed_rows), pd.DataFrame(ens_rows)
    seed_df.to_csv(out_dir / "deep_test_seeds.csv", index=False)
    ens_df.to_csv(out_dir / "deep_test.csv", index=False)
    paired.to_csv(out_dir / "deep_paired.csv", index=False)
    write_report(selected, seed_df, ens_df, paired, models, sets, rep_dir)
    if official:
        plot_test(ens_df, sets)
    print(f"Wrote {rep_dir / 'deep_models.md'}")


def plot_test(ens_df: pd.DataFrame, sets: list[str]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    base = pd.read_csv(RESULTS / "baselines_test.csv") if (RESULTS / "baselines_test.csv").exists() else pd.DataFrame()
    rows = []
    for fs in sets:
        for m in ("logreg", "gbdt"):
            b = base[(base.get("model") == m) & (base.get("feature_set") == fs)] if len(base) else []
            if len(b):
                rows.append((fs, m, b.iloc[0]))
        for m in ("mlp", "ft"):
            e = ens_df[(ens_df.model == m) & (ens_df.feature_set == fs)]
            if len(e):
                rows.append((fs, m, e.iloc[0]))
    colors = {"logreg": "#257de0", "gbdt": "#f47230", "mlp": "#00b894", "ft": "#f2a600"}
    names = {"logreg": "logistic regression", "gbdt": "GBDT", "mlp": "MLP", "ft": "FT-Transformer"}
    order = [m for m in ("logreg", "gbdt", "mlp", "ft") if any(r[1] == m for r in rows)]
    fig, ax = plt.subplots(figsize=(8.5, 0.9 * len(sets) + 1.6))
    h = 0.8 / len(order)
    for i, fs in enumerate(sets):
        for j, m in enumerate(order):
            r = next((r[2] for r in rows if r[0] == fs and r[1] == m), None)
            if r is None:
                continue
            yy = i + (j - (len(order) - 1) / 2) * h
            v, lo, hi = r["monthly_precision"] * 100, r["monthly_precision_lo"] * 100, r["monthly_precision_hi"] * 100
            ax.barh(yy, v, height=h * 0.9, color=colors[m], label=names[m] if i == 0 else None)
            ax.errorbar(v, yy, xerr=[[max(v - lo, 0)], [max(hi - v, 0)]], fmt="none", ecolor="#666666", elinewidth=1, capsize=2)
            ax.text(max(v, hi) + 1, yy, f"{v:.1f}%", va="center", fontsize=7, color="#191919")
    ax.set_yticks(range(len(sets)), sets)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("monthly Precision@10% on test (2010), 95% bootstrap interval")
    ax.set_title("Neural models vs baselines (neural: mean of 3 seeds' probabilities)", loc="left", fontsize=11, pad=24)
    ax.legend(frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="x", color="#e6e6e6")
    ax.set_axisbelow(True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "deep_test.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def write_report(selected, seed_df, ens_df, paired, models, sets, rep_dir: Path = REPORTS) -> None:
    L = ["# Neural models (Steps 7-8)", "",
         "Generated by `uv run bankcall-deep test`. Protocol: `docs/experiment_protocol.md`.", "",
         "## Selected configurations (validation only)", "",
         "| model | feature set | configs tried | selected | val monthly P@10% (mean ± SD, 3 seeds) | val AP |",
         "|---|---|---:|---|---:|---:|"]
    for key, s in selected.items():
        if s["model"] in models and s["feature_set"] in sets:
            L.append(f"| {s['model']} | {s['feature_set']} | {s['n_configs']} | {s['label']} | "
                     f"{s['val_monthly_precision_mean']:.1%} ± {s['val_monthly_precision_sd']:.1%} | "
                     f"{s['val_ap_mean']:.3f} ± {s['val_ap_sd']:.3f} |")
    L += ["", "## Test results", "", "![](figures/deep_test.png)", "",
          "Per-seed mean ± SD, and the seed ensemble (mean of the 3 seeds' probabilities) with 95% bootstrap CI.", "",
          "| model | feature set | monthly P@10% (seeds) | monthly P@10% ensemble [CI] | global P@10% ensemble [CI] | AP ensemble |",
          "|---|---|---:|---:|---:|---:|"]
    for _, r in ens_df.iterrows():
        sd = seed_df[(seed_df.model == r.model) & (seed_df.feature_set == r.feature_set)]["monthly_precision"]
        L.append(f"| {r.model} | {r.feature_set} | {sd.mean():.1%} ± {sd.std(ddof=1):.1%} | "
                 f"{r.monthly_precision:.1%} [{r.monthly_precision_lo:.1%}, {r.monthly_precision_hi:.1%}] | "
                 f"{r.global_precision:.1%} [{r.global_precision_lo:.1%}, {r.global_precision_hi:.1%}] | {r.ap:.3f} |")
    for fam in ("primary", "exploratory"):
        g = paired[paired.family == fam]
        L += ["", f"## Paired comparisons — {fam} family (Holm–Bonferroni within the family)", "",
              "| feature set | A | B | metric | A − B | 95% CI | p | p (Holm) |", "|---|---|---|---|---:|---|---:|---:|"]
        for _, r in g.iterrows():
            L.append(f"| {r.feature_set} | {r.a} | {r.b} | {r.metric} | {r['diff'] * 100:+.1f} pp | "
                     f"[{r.lo * 100:+.1f}, {r.hi * 100:+.1f}] | {format_p(r.p_value, N_BOOT_PAIRED)} | "
                     f"{format_p(r.p_holm, N_BOOT_PAIRED)} |")
    L.append("")
    (rep_dir / "deep_models.md").write_text("\n".join(L))


# --------------------------------------------------------------------------- stage: rolling

def frozen_best_epochs(key: str, label_: str) -> dict[int, int]:
    """Restored best epoch of each seed of the frozen configuration (from the tuning curves)."""
    c = pd.read_csv(CURVES_CSV)
    c = c[(c["model"] + "__" + c["feature_set"] == key) & (c["config"] == label_)]
    out = {int(seed): int(g["best_epoch"].iloc[0]) for seed, g in c.groupby("seed")}
    if sorted(out) != list(SEEDS):
        raise SystemExit(f"best epochs for {key} not found for all seeds in {CURVES_CSV}")
    return out


ROLLING_DEEP_SETS = [s for s in ROLLING_SETS if s in DEEP_SETS]


def is_official_rolling(models, sets) -> bool:
    """Only the complete design (both models x all rolling feature sets) may write official results."""
    return sorted(models) == sorted(MODELS) and sorted(sets) == sorted(ROLLING_DEEP_SETS)


def rolling(models, sets, device: str) -> None:
    selected = _load_json(SELECTED_JSON)
    official = is_official_rolling(models, sets)
    out_dir, rep_dir = (RESULTS, REPORTS) if official else (RESULTS / "partial", REPORTS / "partial")
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)
    if not official:
        print(f"PARTIAL rolling run (models={models}, sets={sets}): results go to {out_dir}; "
              "official rolling results are not touched")
    df, macro_cols = load_model_frame()
    rows, t0 = [], time.time()
    for fs in sets:
        num, cat = feature_columns(fs, macro_cols)
        for block, tr, ev in rolling_folds(df["period"]):
            train, evald = df[tr].assign(split="train"), df[ev]
            pre = TabularPreprocessor(num, cat).fit(train)
            enc_tr, enc_ev = pre.transform(train), pre.transform(evald)
            y, period = evald["target"].to_numpy(), evald["period"].to_numpy()
            oos = block.split("..")[0] > SPLIT["val"][1]
            for model in models:
                key = f"{model}__{fs}"
                params = selected[key]["params"]
                epochs = frozen_best_epochs(key, selected[key]["label"])
                probs, seed_mp = [], []
                for seed in SEEDS:
                    torch.manual_seed(seed)
                    net = build_model(model, params, len(pre.numeric), pre.cardinalities)
                    net = fit_fixed_epochs(net, enc_tr, train_cfg(params, seed, device, False), epochs[seed])
                    p = predict(net, enc_ev, device)
                    probs.append(p)
                    seed_mp.append(evaluate(y, p, period)["monthly_precision"])
                res = evaluate(y, np.mean(probs, axis=0), period)
                rows.append({"model": model, "feature_set": fs, "block": block, "out_of_sample": oos,
                             "seed_monthly_precision_mean": float(np.mean(seed_mp)),
                             "seed_monthly_precision_sd": float(np.std(seed_mp, ddof=1)), **res})
                print(f"{key:22s} {block}  ensemble mP@10 {res['monthly_precision']:.3f} lift {res['monthly_lift']:.2f} "
                      f"({time.time() - t0:.0f}s)")
    roll = pd.DataFrame(rows)
    roll.to_csv(out_dir / "deep_rolling.csv", index=False)
    write_rolling_report(roll, rep_dir)
    print(f"Wrote {rep_dir / 'deep_rolling.md'}")


def write_rolling_report(roll: pd.DataFrame, rep_dir: Path = REPORTS) -> None:
    base = pd.read_csv(RESULTS / "baselines_rolling.csv") if (RESULTS / "baselines_rolling.csv").exists() else None
    allr = pd.concat([base, roll], ignore_index=True) if base is not None else roll
    blocks = list(dict.fromkeys(allr["block"]))
    br = allr.groupby("block")["base_rate"].first()
    oos = allr.groupby("block")["out_of_sample"].first()
    L = ["# Rolling-origin robustness, all models", "",
         "Generated by `uv run bankcall-deep rolling` (neural) and `uv run bankcall-baselines` (baselines). "
         "Each block: preprocessing and models refitted on all earlier months; hyper-parameters frozen from the "
         "primary validation split. Neural models train for the *fixed* number of epochs restored in tuning "
         "(per seed) and the 3 seeds' probabilities are averaged; the evaluated block is never used for early "
         "stopping. Cells: monthly Precision@10% (monthly lift). *dev* blocks lie inside the validation period "
         "(development diagnostics); only *OOS* blocks are out-of-sample.", "",
         "| model | feature set | " + " | ".join(f"{b} ({br[b]:.0%}, {'OOS' if oos[b] else 'dev'})" for b in blocks)
         + " | mean lift, OOS blocks |", "|---|---|" + "---:|" * (len(blocks) + 1)]
    for fs in list(dict.fromkeys(allr["feature_set"])):
        for model in ("logreg", "gbdt", "mlp", "ft"):
            g = allr[(allr.model == model) & (allr.feature_set == fs)].set_index("block").reindex(blocks)
            if g["monthly_precision"].isna().all():
                continue
            cells = [f"{p:.1%} ({l:.2f})" for p, l in zip(g["monthly_precision"], g["monthly_lift"])]
            L.append(f"| {model} | {fs} | " + " | ".join(cells)
                     + f" | {g.loc[g['out_of_sample'].astype(bool), 'monthly_lift'].mean():.2f} |")
    L.append("")
    (rep_dir / "deep_rolling.md").write_text("\n".join(L))


# --------------------------------------------------------------------------- stage: fingerprint

def fingerprint(models, sets) -> None:
    """Record fingerprints for checkpoints trained before fingerprints existed.

    Only checkpoints whose provenance file already names the frozen configuration are fingerprinted;
    best epochs come from the frozen tuning curves. The note in the provenance file says the
    fingerprints were added after training.
    """
    selected = _load_json(SELECTED_JSON)
    df, macro_cols = load_model_frame()
    for fs in sets:
        pre, _, _ = prepare(fs, df, macro_cols)
        for model in models:
            key = f"{model}__{fs}"
            frozen = selected.get(key)
            meta = _load_json(_meta(key))
            trained = label(meta["params"]) if "params" in meta else meta.get("label")
            if frozen is None or trained != frozen["label"]:
                print(f"{key}: no checkpoint of the frozen configuration; skipped")
                continue
            if meta.get("weights_sha256"):
                print(f"{key}: already fingerprinted; {verify_checkpoint(key, frozen['label'], pre) or 'verified'}")
                continue
            saved_pre = _load_json(MODEL_DIR / f"{key}_preprocessor.json")
            if preprocessor_fingerprint(saved_pre) != preprocessor_fingerprint(pre.__dict__):
                print(f"{key}: saved preprocessor differs from the one refitted now; NOT fingerprinted")
                continue
            write_meta(key, frozen["params"], frozen_best_epochs(key, frozen["label"]), saved_pre,
                       note="fingerprints added after training, for weights produced by the frozen tuning run")
            print(f"{key}: fingerprinted; {verify_checkpoint(key, frozen['label'], pre) or 'verified'}")


# --------------------------------------------------------------------------- stage: curves

def plot_curves(feature_set: str = "A_base") -> None:
    """Training loss and validation monthly Precision@10% per epoch for the selected configuration
    of each model (3 seeds), with the restored best epoch marked. Uses validation data only."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    curves = pd.read_csv(CURVES_CSV)
    selected = _load_json(SELECTED_JSON)
    seed_colors = ["#257de0", "#f47230", "#00b894"]
    names = {"mlp": "MLP", "ft": "FT-Transformer"}
    models = [m for m in MODELS if f"{m}__{feature_set}" in selected]
    fig, axes = plt.subplots(2, len(models), figsize=(5.2 * len(models), 6.2), sharex="col", squeeze=False,
                             gridspec_kw={"hspace": 0.3, "wspace": 0.25})
    for j, model in enumerate(models):
        cfg = selected[f"{model}__{feature_set}"]["label"]
        c = curves[(curves.model == model) & (curves.feature_set == feature_set) & (curves.config == cfg)]
        for seed, g in c.groupby("seed"):
            col = seed_colors[int(seed) % 3]
            best = int(g["best_epoch"].iloc[0])
            axes[0, j].plot(g["epoch"], g["train_loss"], color=col, linewidth=2, label=f"seed {seed}")
            axes[1, j].plot(g["epoch"], g["val_monthly_precision"] * 100, color=col, linewidth=2, marker="o", markersize=3)
            b = g[g["epoch"] == best].iloc[0]
            axes[1, j].plot(best, b["val_monthly_precision"] * 100, marker="o", markersize=9, markerfacecolor="none",
                            markeredgecolor=col, markeredgewidth=2)
        axes[0, j].set_title(f"{names[model]} — training loss", loc="left", fontsize=10)
        axes[1, j].set_title(f"{names[model]} — validation monthly P@10% (%)", loc="left", fontsize=10)
        axes[1, j].set_xlabel("epoch (circle = restored best epoch)")
        axes[0, j].legend(frameon=False, fontsize=8)
        for ax in axes[:, j]:
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color="#e6e6e6")
            ax.set_axisbelow(True)
    fig.suptitle(f"Training curves of the selected configurations ({feature_set})", x=0.02, ha="left", fontsize=11)
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"deep_curves_{feature_set}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Neural model experiments (two stages: tune, test).")
    parser.add_argument("stage", choices=["tune", "test", "curves", "rolling", "fingerprint"])
    parser.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    parser.add_argument("--feature-sets", nargs="+", default=None)
    parser.add_argument("--quick", action="store_true", help="smoke test (tune only): tiny grid, 3 epochs, A_base")
    parser.add_argument("--device", default="cpu", help="cpu (default, most reproducible), mps or cuda")
    parser.add_argument("--force", action="store_true", help="re-tune pairs that are already finished")
    args = parser.parse_args(argv)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    sets = args.feature_sets or (["A_base"] if args.quick else DEEP_SETS)
    if args.stage == "tune":
        tune(args.models, sets, args.quick, args.device, args.force or args.quick)
    elif args.stage == "rolling":
        rolling(args.models, args.feature_sets or ROLLING_DEEP_SETS, args.device)
    elif args.stage == "fingerprint":
        fingerprint(args.models, args.feature_sets or DEEP_SETS)
    elif args.stage == "curves":
        for fs in args.feature_sets or ["A_base", "A_no_month"]:
            plot_curves(fs)
    else:
        if args.quick:
            raise SystemExit("--quick is only for the tune stage")
        test(args.models, sets, args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
