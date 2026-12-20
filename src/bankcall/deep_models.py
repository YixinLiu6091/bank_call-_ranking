"""Steps 7-8: MLP and FT-Transformer experiments (PyTorch), in two separate stages.

    uv run bankcall-deep tune                 # validation only: grid search + 3 seeds, resumable
    uv run bankcall-deep tune --quick         # smoke test: tiny grid, few epochs, A_base only
    uv run bankcall-deep test                 # once ALL selections exist: score test, compare

Stage `tune` (never touches the test split)
  1. For each (model, feature set): train every grid configuration × {E1, E2} with seed 0;
     early stopping on validation monthly Precision@10%.
  2. Select with the same rule as the baselines (within 0.5 pp of the best validation monthly
     Precision@10% = tied, tie-break validation AP).
  3. Retrain the selected configuration with seeds 1 and 2.
  4. Save weights (models/deep/), training curves, all validation results and the selection
     (reports/results/deep_selected.json). Re-running skips finished (model, feature set) pairs.

Stage `test` (run once, after tuning is complete for every requested pair)
  * per seed: test metrics -> mean ± SD over the 3 seeds
  * seed ensemble (mean of the 3 seeds' probabilities): metrics + bootstrap CIs, used for the
    paired comparisons with the baselines
  * paired bootstrap comparisons with Holm-Bonferroni correction, in two families:
      primary     : neural model vs logistic regression / GBDT on the same feature set,
                    A_base and A_no_month, monthly Precision@10%
      exploratory : everything else (global metric, other feature sets, MLP vs FT-Transformer)
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from bankcall.baselines import PRED_DIR, RESULTS, select
from bankcall.data import SPLIT
from bankcall.metrics import bootstrap_ci, evaluate, holm_adjust, paired_bootstrap
from bankcall.models import MLP, FTTransformer
from bankcall.paths import FIGURES, REPORTS, ROOT
from bankcall.preprocess import TabularPreprocessor, feature_columns, load_model_frame
from bankcall.train import TrainConfig, fit, predict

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
    return f"{params['loss']} " + ", ".join(f"{k}={v}" for k, v in sorted(params.items()) if k != "loss")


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


def _append_csv(path: Path, rows: list[dict]) -> None:
    df = pd.DataFrame(rows)
    df.to_csv(path, mode="a", header=not path.exists(), index=False)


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
                print(f"skip {key} (already tuned; use --force to redo)")
                continue
            candidates, val_rows, curve_rows = [], [], []
            configs = grid(model, quick)
            for i, params in enumerate(configs, 1):
                torch.manual_seed(0)
                net = build_model(model, params, len(pre.numeric), pre.cardinalities)
                net, hist = fit(net, enc["train"], enc["val"], val_period, train_cfg(params, 0, device, quick))
                res = evaluate(parts["val"]["target"].to_numpy(), predict(net, enc["val"], device), val_period)
                val_rows.append({"model": model, "feature_set": fs, "config": label(params), "seed": 0,
                                 "best_epoch": hist[-1]["best_epoch"], **res})
                curve_rows += [{"model": model, "feature_set": fs, "config": label(params), "seed": 0, **h} for h in hist]
                candidates.append((res, params, net))
                print(f"{key:22s} [{i:2d}/{len(configs)}] {label(params):60s} val mP@10 {res['monthly_precision']:.3f} "
                      f"AP {res['ap']:.3f} (epoch {hist[-1]['best_epoch']}, {time.time() - t0:.0f}s)")
            res0, params, net0 = select(candidates)
            seed_results = {0: res0}
            nets = {0: net0}
            for seed in SEEDS[1:]:
                torch.manual_seed(seed)
                net = build_model(model, params, len(pre.numeric), pre.cardinalities)
                net, hist = fit(net, enc["train"], enc["val"], val_period, train_cfg(params, seed, device, quick))
                seed_results[seed] = evaluate(parts["val"]["target"].to_numpy(), predict(net, enc["val"], device), val_period)
                val_rows.append({"model": model, "feature_set": fs, "config": label(params), "seed": seed,
                                 "best_epoch": hist[-1]["best_epoch"], **seed_results[seed]})
                curve_rows += [{"model": model, "feature_set": fs, "config": label(params), "seed": seed, **h} for h in hist]
                nets[seed] = net
            for seed, net in nets.items():
                torch.save(net.state_dict(), MODEL_DIR / f"{key}__seed{seed}{'_quick' if quick else ''}.pt")
            pre.to_json(MODEL_DIR / f"{key}_preprocessor.json")
            mp = [seed_results[s]["monthly_precision"] for s in SEEDS]
            ap = [seed_results[s]["ap"] for s in SEEDS]
            selected[key] = {"model": model, "feature_set": fs, "params": params, "label": label(params),
                             "n_configs": len(configs),
                             "val_monthly_precision_mean": float(np.mean(mp)), "val_monthly_precision_sd": float(np.std(mp, ddof=1)),
                             "val_ap_mean": float(np.mean(ap)), "val_ap_sd": float(np.std(ap, ddof=1))}
            if not quick:
                _append_csv(VAL_CSV, val_rows)
                _append_csv(CURVES_CSV, curve_rows)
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
    df, macro_cols = load_model_frame()
    seed_rows, ens_rows, scores = [], [], {}
    for fs in sets:
        pre, parts, enc = prepare(fs, df, macro_cols)
        y, period = parts["test"]["target"].to_numpy(), parts["test"]["period"].to_numpy()
        row_ids = parts["test"]["row_id"].to_numpy()
        for model in models:
            key = f"{model}__{fs}"
            params = selected[key]["params"]
            probs = []
            for seed in SEEDS:
                net = build_model(model, params, len(pre.numeric), pre.cardinalities)
                net.load_state_dict(torch.load(MODEL_DIR / f"{key}__seed{seed}.pt", map_location=device))
                net.to(device)
                p = predict(net, enc["test"], device)
                probs.append(p)
                seed_rows.append({"model": model, "feature_set": fs, "seed": seed, **evaluate(y, p, period)})
            ens = np.mean(probs, axis=0)
            scores[(model, fs)] = ens
            ci = bootstrap_ci(y, ens, period, n_boot=N_BOOT_CI)
            ens_rows.append({"model": model, "feature_set": fs, "selected": selected[key]["label"], **evaluate(y, ens, period),
                             **{f"{m}_lo": v[0] for m, v in ci.items()}, **{f"{m}_hi": v[1] for m, v in ci.items()}})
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
    paired["p_holm"] = np.nan
    for fam, g in paired.groupby("family"):
        paired.loc[g.index, "p_holm"] = holm_adjust(g["p_value"])

    seed_df, ens_df = pd.DataFrame(seed_rows), pd.DataFrame(ens_rows)
    seed_df.to_csv(RESULTS / "deep_test_seeds.csv", index=False)
    ens_df.to_csv(RESULTS / "deep_test.csv", index=False)
    paired.to_csv(RESULTS / "deep_paired.csv", index=False)
    write_report(selected, seed_df, ens_df, paired, models, sets)
    plot_test(ens_df, sets)
    print("Wrote reports/deep_models.md")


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


def write_report(selected, seed_df, ens_df, paired, models, sets) -> None:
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
                     f"[{r.lo * 100:+.1f}, {r.hi * 100:+.1f}] | {r.p_value:.3f} | {r.p_holm:.3f} |")
    L.append("")
    (REPORTS / "deep_models.md").write_text("\n".join(L))


# --------------------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Neural model experiments (two stages: tune, test).")
    parser.add_argument("stage", choices=["tune", "test"])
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
    else:
        if args.quick:
            raise SystemExit("--quick is only for the tune stage")
        test(args.models, sets, args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
