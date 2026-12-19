"""Steps 5-6: baseline models under the frozen protocol (docs/experiment_protocol.md).

Usage:
    uv run bankcall-baselines            # full run (~ a few minutes on a laptop)
    uv run bankcall-baselines --quick    # smaller grid, for a smoke test

Models: random ranking (analytic), logistic regression, gradient-boosted trees.
Each (model, feature set) is tuned on the validation split over its hyper-parameter grid
and the E1 (unweighted) / E2 (positive-class-weighted) loss factor, using validation monthly
Precision@10% (tie-break PR-AUC). The selected configuration is then scored once on test and
re-fitted on the rolling-origin blocks with fixed hyper-parameters.

Outputs
    reports/baselines.md
    reports/results/baselines_val.csv      every configuration, validation metrics
    reports/results/baselines_test.csv     selected configurations, test metrics + bootstrap CIs
    reports/results/baselines_rolling.csv  rolling-origin blocks
    reports/figures/baselines_test.png
    data/processed/predictions/<model>__<set>.parquet   (row_id, period, split, score)
"""

from __future__ import annotations

import argparse
import itertools
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from bankcall.data import SPLIT, rolling_folds
from bankcall.metrics import bootstrap_ci, evaluate, n_top
from bankcall.paths import FIGURES, PROCESSED, REPORTS
from bankcall.preprocess import Encoded, TabularPreprocessor, feature_columns, feature_set_names, load_model_frame

RESULTS = REPORTS / "results"
PRED_DIR = PROCESSED / "predictions"
SEED = 0
ROLLING_SETS = ["A_base", "A_no_month", "C_uci_macro", "D_macro_only"]


@dataclass(frozen=True)
class Config:
    model: str          # "logreg" | "gbdt"
    loss: str           # "E1" unweighted | "E2" positive-class weighted
    params: tuple       # sorted (name, value) pairs

    @property
    def p(self) -> dict:
        return dict(self.params)

    def label(self) -> str:
        return f"{self.loss} " + ", ".join(f"{k}={v}" for k, v in self.params)


def configs(model: str, quick: bool = False) -> list[Config]:
    if model == "logreg":
        grid = {"C": [0.1, 1.0] if quick else [0.01, 0.1, 1.0, 10.0]}
    else:
        grid = {"learning_rate": [0.1] if quick else [0.05, 0.1],
                "max_leaf_nodes": [15] if quick else [15, 31]}
    keys = sorted(grid)
    return [Config(model, loss, tuple(zip(keys, vals)))
            for loss in ("E1", "E2") for vals in itertools.product(*(grid[k] for k in keys))]


def model_feature_set(model: str, feature_set: str) -> str:
    """Logistic regression gets the age bins wherever the set contains age."""
    if model == "logreg" and feature_set != "D_macro_only":
        return feature_set + "_agebins"
    return feature_set


# --------------------------------------------------------------------------- fitting

def _design(model: str, pre: TabularPreprocessor, enc: Encoded) -> np.ndarray:
    if model == "logreg":
        return pre.onehot(enc)
    return np.hstack([enc.x_num, enc.x_cat.astype(np.float32)])


def fit_model(cfg: Config, pre: TabularPreprocessor, train: Encoded):
    X, y = _design(cfg.model, pre, train), train.y
    weight = "balanced" if cfg.loss == "E2" else None
    if cfg.model == "logreg":
        clf = LogisticRegression(C=cfg.p["C"], class_weight=weight, max_iter=3000)
    else:
        n_num, n_cat = train.x_num.shape[1], train.x_cat.shape[1]
        cat_mask = [False] * n_num + [True] * n_cat
        clf = HistGradientBoostingClassifier(
            learning_rate=cfg.p["learning_rate"], max_leaf_nodes=cfg.p["max_leaf_nodes"], max_iter=300,
            early_stopping=True, validation_fraction=0.1, n_iter_no_change=20,
            categorical_features=cat_mask if n_cat else None, class_weight=weight, random_state=SEED)
    return clf.fit(X, y)


def score(clf, cfg: Config, pre: TabularPreprocessor, enc: Encoded) -> np.ndarray:
    return clf.predict_proba(_design(cfg.model, pre, enc))[:, 1]


def random_baseline(y: np.ndarray, period: np.ndarray) -> dict[str, float]:
    """Expected metrics of a random ranking (analytic)."""
    t = pd.DataFrame({"y": y, "p": period}).groupby("p")["y"].agg(["size", "mean"])
    k = t["size"].map(n_top)
    base = float(np.mean(y))
    return {"n": float(len(y)), "base_rate": base, "global_precision": base, "global_lift": 1.0,
            "pr_auc": base, "monthly_precision": float((k * t["mean"]).sum() / k.sum()), "monthly_lift": 1.0}


# --------------------------------------------------------------------------- main

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Baseline models under the frozen protocol.")
    parser.add_argument("--quick", action="store_true", help="small grid / fewer bootstrap draws")
    args = parser.parse_args(argv)
    n_boot = 100 if args.quick else 500
    t0 = time.time()

    df, macro_cols = load_model_frame()
    sets = [s for s in feature_set_names(bool(macro_cols)) if not s.endswith("_agebins")]
    parts = {s: df[df["split"] == s] for s in SPLIT}
    meta = {s: (parts[s]["target"].to_numpy(), parts[s]["period"].to_numpy()) for s in SPLIT}

    val_rows, test_rows, selected = [], [], {}
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    for model in ("logreg", "gbdt"):
        for fs in sets:
            mfs = model_feature_set(model, fs)
            num, cat = feature_columns(mfs, macro_cols)
            pre = TabularPreprocessor(num, cat).fit(parts["train"])
            enc = {s: pre.transform(parts[s]) for s in SPLIT}
            best = None
            for cfg in configs(model, args.quick):
                clf = fit_model(cfg, pre, enc["train"])
                res = evaluate(meta["val"][0], score(clf, cfg, pre, enc["val"]), meta["val"][1])
                val_rows.append({"model": model, "feature_set": fs, "loss": cfg.loss, "config": cfg.label(), **res})
                key = (res["monthly_precision"], res["pr_auc"])
                if best is None or key > best[0]:
                    best = (key, cfg, clf)
            _, cfg, clf = best
            selected[(model, fs)] = cfg
            s_val, s_test = score(clf, cfg, pre, enc["val"]), score(clf, cfg, pre, enc["test"])
            res = evaluate(meta["test"][0], s_test, meta["test"][1])
            ci = bootstrap_ci(meta["test"][0], s_test, meta["test"][1], n_boot=n_boot)
            test_rows.append({"model": model, "feature_set": fs, "selected": cfg.label(), "loss": cfg.loss, **res,
                              **{f"{m}_lo": v[0] for m, v in ci.items()}, **{f"{m}_hi": v[1] for m, v in ci.items()}})
            pd.DataFrame({
                "row_id": np.concatenate([parts["val"]["row_id"], parts["test"]["row_id"]]),
                "period": np.concatenate([meta["val"][1], meta["test"][1]]),
                "split": ["val"] * len(s_val) + ["test"] * len(s_test),
                "score": np.concatenate([s_val, s_test]),
            }).to_parquet(PRED_DIR / f"{model}__{fs}.parquet", index=False)
            print(f"{model:7s} {fs:13s} selected [{cfg.label()}]  test monthly P@10 = {res['monthly_precision']:.3f}"
                  f"  ({time.time() - t0:.0f}s)")

    # random baseline rows
    rand_val = random_baseline(*meta["val"])
    rand_test = random_baseline(*meta["test"])

    # rolling-origin with fixed hyper-parameters
    roll_rows = []
    for model in ("logreg", "gbdt"):
        for fs in [s for s in ROLLING_SETS if s in sets]:
            cfg = selected[(model, fs)]
            num, cat = feature_columns(model_feature_set(model, fs), macro_cols)
            for block, tr, ev in rolling_folds(df["period"]):
                train = df[tr].assign(split="train")
                evald = df[ev]
                pre = TabularPreprocessor(num, cat).fit(train)
                clf = fit_model(cfg, pre, pre.transform(train))
                res = evaluate(evald["target"].to_numpy(), score(clf, cfg, pre, pre.transform(evald)),
                               evald["period"].to_numpy())
                roll_rows.append({"model": model, "feature_set": fs, "block": block, **res})
    print(f"rolling-origin done ({time.time() - t0:.0f}s)")

    RESULTS.mkdir(parents=True, exist_ok=True)
    val_df, test_df, roll_df = pd.DataFrame(val_rows), pd.DataFrame(test_rows), pd.DataFrame(roll_rows)
    val_df.to_csv(RESULTS / "baselines_val.csv", index=False)
    test_df.to_csv(RESULTS / "baselines_test.csv", index=False)
    roll_df.to_csv(RESULTS / "baselines_rolling.csv", index=False)
    plot_test(test_df, rand_test)
    write_report(val_df, test_df, roll_df, rand_val, rand_test, sets, args.quick)
    print(f"Wrote reports/baselines.md and results ({time.time() - t0:.0f}s)")
    return 0


# --------------------------------------------------------------------------- reporting

def plot_test(test_df: pd.DataFrame, rand: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"logreg": "#257de0", "gbdt": "#f47230"}
    names = {"logreg": "logistic regression", "gbdt": "gradient-boosted trees"}
    sets = list(dict.fromkeys(test_df["feature_set"]))
    y = np.arange(len(sets))
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(sets) + 1.5))
    for i, model in enumerate(("logreg", "gbdt")):
        d = test_df[test_df["model"] == model].set_index("feature_set").reindex(sets)
        v = d["monthly_precision"] * 100
        err = np.clip(np.vstack([v - d["monthly_precision_lo"] * 100, d["monthly_precision_hi"] * 100 - v]), 0, None)
        yy = y + (i - 0.5) * 0.38
        ax.barh(yy, v, height=0.34, color=colors[model], label=names[model])
        ax.errorbar(v, yy, xerr=err, fmt="none", ecolor="#666666", elinewidth=1, capsize=2)
        for yi, vi, hi in zip(yy, v, d["monthly_precision_hi"] * 100):
            ax.text(max(vi, hi) + 1.2, yi, f"{vi:.1f}%", va="center", fontsize=8, color="#191919")
    ax.axvline(rand["monthly_precision"] * 100, color="#666666", linestyle="--", linewidth=1)
    ax.text(rand["monthly_precision"] * 100 + 0.5, len(sets) - 0.35,
            f"random calling {rand['monthly_precision']:.1%}", fontsize=8, color="#666666")
    ax.set_yticks(y, sets)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("monthly Precision@10% on test (2010), 95% bootstrap interval")
    ax.set_title("Baselines: share of subscribers among the top 10% called each month", loc="left",
                 fontsize=11, pad=24)
    ax.legend(frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="x", color="#e6e6e6")
    ax.set_axisbelow(True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "baselines_test.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _fmt_ci(r, m):
    return f"{r[m]:.1%} [{r[m + '_lo']:.1%}, {r[m + '_hi']:.1%}]"


def write_report(val_df, test_df, roll_df, rand_val, rand_test, sets, quick):
    L = ["# Baselines (Steps 5-6)", "",
         "Generated by `uv run bankcall-baselines`" + (" --quick (smoke test, not final)" if quick else "")
         + ". Protocol: `docs/experiment_protocol.md`. Selection on validation monthly Precision@10% "
           "(tie-break PR-AUC); test scored once per selected configuration.", "",
         "## Random-calling reference", "",
         "| split | base rate | global P@10% | monthly P@10% | PR-AUC |", "|---|---:|---:|---:|---:|",
         f"| val | {rand_val['base_rate']:.1%} | {rand_val['global_precision']:.1%} | {rand_val['monthly_precision']:.1%} | {rand_val['pr_auc']:.3f} |",
         f"| test | {rand_test['base_rate']:.1%} | {rand_test['global_precision']:.1%} | {rand_test['monthly_precision']:.1%} | {rand_test['pr_auc']:.3f} |",
         "", "## Test results (selected configurations)", "", "![](figures/baselines_test.png)", "",
         "| model | feature set | selected | monthly P@10% [95% CI] | monthly lift | global P@10% [95% CI] | global lift | PR-AUC [95% CI] |",
         "|---|---|---|---:|---:|---:|---:|---:|"]
    for _, r in test_df.iterrows():
        L.append(f"| {r.model} | {r.feature_set} | {r.selected} | {_fmt_ci(r, 'monthly_precision')} | {r.monthly_lift:.2f} "
                 f"| {_fmt_ci(r, 'global_precision')} | {r.global_lift:.2f} | {r.pr_auc:.3f} [{r.pr_auc_lo:.3f}, {r.pr_auc_hi:.3f}] |")

    L += ["", "## E1 (unweighted) vs E2 (positive-class weighted) on validation", "",
          "Best validation monthly P@10% for each loss (over the hyper-parameter grid).", "",
          "| model | feature set | E1 | E2 | selected |", "|---|---|---:|---:|---|"]
    best = val_df.sort_values(["monthly_precision", "pr_auc"]).groupby(["model", "feature_set", "loss"]).tail(1)
    for (model, fs), g in best.groupby(["model", "feature_set"], sort=False):
        g = g.set_index("loss")
        sel = test_df[(test_df.model == model) & (test_df.feature_set == fs)]["loss"].iloc[0]
        L.append(f"| {model} | {fs} | {g.loc['E1', 'monthly_precision']:.1%} | {g.loc['E2', 'monthly_precision']:.1%} | {sel} |")

    L += ["", "## Validation results (selected configurations)", "",
          "| model | feature set | monthly P@10% | monthly lift | global P@10% | PR-AUC |", "|---|---|---:|---:|---:|---:|"]
    for _, r in test_df.iterrows():
        v = val_df[(val_df.model == r.model) & (val_df.feature_set == r.feature_set) & (val_df.config == r.selected)].iloc[0]
        L.append(f"| {r.model} | {r.feature_set} | {v.monthly_precision:.1%} | {v.monthly_lift:.2f} | {v.global_precision:.1%} | {v.pr_auc:.3f} |")

    L += ["", "## Rolling-origin robustness (fixed hyper-parameters, expanding window)", "",
          "Monthly Precision@10% per evaluation block; base rate of the block in the header.", ""]
    blocks = list(dict.fromkeys(roll_df["block"]))
    base = roll_df.groupby("block")["base_rate"].first()
    L += ["| model | feature set | " + " | ".join(f"{b} ({base[b]:.0%})" for b in blocks) + " | mean lift |",
          "|---|---|" + "---:|" * (len(blocks) + 1)]
    for (model, fs), g in roll_df.groupby(["model", "feature_set"], sort=False):
        g = g.set_index("block").reindex(blocks)
        L.append(f"| {model} | {fs} | " + " | ".join(f"{x:.1%}" for x in g["monthly_precision"])
                 + f" | {g['monthly_lift'].mean():.2f} |")
    L.append("")
    (REPORTS / "baselines.md").write_text("\n".join(L))


if __name__ == "__main__":
    raise SystemExit(main())
