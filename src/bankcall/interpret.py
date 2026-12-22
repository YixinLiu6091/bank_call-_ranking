"""Step 10: model interpretability (predictive association only, not causal effects).

Usage:
    uv run bankcall-interpret                    # all four models (neural models need their weights)
    uv run bankcall-interpret --models logreg gbdt

1. Logistic-regression coefficients of the frozen configuration (refitted deterministically on the
   training split; its test predictions are checked against the saved ones).
2. Permutation importance on the test months for logistic regression, GBDT, MLP and FT-Transformer:
   each original feature is shuffled *within each month* (all encoded columns derived from it move
   together, e.g. pdays -> contacted flag + days, age -> age + age group), the frozen model re-scores
   the calls, and the drop in monthly Precision@10% and AP is recorded (mean over repeats).
   Features that are constant within a month (`month`, the macro columns) cannot change under a
   within-month shuffle, so a second, *across-month* shuffle measures their effect on the global
   ranking (drop in global Precision@10%).

Outputs: reports/interpretability.md, reports/figures/interpret/*.png, reports/results/interpret_*.csv
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from bankcall.baselines import PRED_DIR, RESULTS, configs, fit_model, model_feature_set, score
from bankcall.metrics import evaluate
from bankcall.paths import FIGURES, REPORTS
from bankcall.preprocess import TabularPreprocessor, feature_columns, load_model_frame

OUT = FIGURES / "interpret"
FEATURE_SET = "A_base"
NAMES = {"logreg": "logistic regression", "gbdt": "GBDT", "mlp": "MLP", "ft": "FT-Transformer"}
COLORS = {"logreg": "#257de0", "gbdt": "#f47230", "mlp": "#00b894", "ft": "#f2a600"}
# original features -> derived model columns that must be permuted together
GROUPS = {"age": ["age", "age_group"], "pdays": ["pdays_contacted", "days_since_prev"]}
N_REPEATS = 20


def feature_groups(columns: list[str]) -> dict[str, list[str]]:
    """Map each original feature to the model columns derived from it."""
    groups: dict[str, list[str]] = {}
    for c in columns:
        name = next((g for g, cols in GROUPS.items() if c in cols), c)
        groups.setdefault(name, []).append(c)
    return groups


def permute_within_month(df: pd.DataFrame, cols: list[str], rng: np.random.Generator,
                         across_months: bool = False) -> pd.DataFrame:
    """Shuffle the rows of `cols` jointly inside each month (or across all rows); the rest stays in place."""
    out = df.copy()
    blocks = {"all": np.arange(len(df))} if across_months else df.groupby("period").indices
    for _, idx in blocks.items():
        perm = rng.permutation(idx)
        out.iloc[idx, [df.columns.get_loc(c) for c in cols]] = df.iloc[perm][cols].to_numpy()
    return out


def permutation_importance(predict, test: pd.DataFrame, columns: list[str], n_repeats: int = N_REPEATS,
                           seed: int = 0) -> pd.DataFrame:
    """Drop in monthly P@10% / AP when each original feature is shuffled within months."""
    y, period = test["target"].to_numpy(), test["period"].to_numpy()
    base = evaluate(y, predict(test), period)
    rng = np.random.default_rng(seed)
    rows = []
    for name, cols in feature_groups(columns).items():
        mp, ap, gp = [], [], []
        for _ in range(n_repeats):
            r = evaluate(y, predict(permute_within_month(test, cols, rng)), period)
            mp.append(base["monthly_precision"] - r["monthly_precision"])
            ap.append(base["ap"] - r["ap"])
            g = evaluate(y, predict(permute_within_month(test, cols, rng, across_months=True)), period)
            gp.append(base["global_precision"] - g["global_precision"])
        rows.append({"feature": name, "columns": "+".join(cols), "drop_monthly_precision": float(np.mean(mp)),
                     "drop_monthly_precision_sd": float(np.std(mp, ddof=1)), "drop_ap": float(np.mean(ap)),
                     "drop_ap_sd": float(np.std(ap, ddof=1)), "drop_global_precision_across": float(np.mean(gp)),
                     "drop_global_precision_across_sd": float(np.std(gp, ddof=1))})
    return pd.DataFrame(rows).sort_values("drop_ap", ascending=False)


# --------------------------------------------------------------------------- frozen predictors

def baseline_predictor(model: str, df: pd.DataFrame, macro_cols: list[str]):
    sel = pd.read_csv(RESULTS / "baselines_test.csv")
    label = sel[(sel.model == model) & (sel.feature_set == FEATURE_SET)]["selected"].iloc[0]
    cfg = next(c for c in configs(model) if c.label() == label)
    num, cat = feature_columns(model_feature_set(model, FEATURE_SET), macro_cols)
    train = df[df["split"] == "train"]
    pre = TabularPreprocessor(num, cat).fit(train)
    clf = fit_model(cfg, pre, pre.transform(train))
    predict = lambda d: score(clf, cfg, pre, pre.transform(d))  # noqa: E731
    return predict, pre, clf, num + cat


def neural_predictor(model: str, df: pd.DataFrame, macro_cols: list[str]):
    import json

    import torch

    from bankcall import deep_models as D
    from bankcall.train import predict as nn_predict

    selected = json.loads(D.SELECTED_JSON.read_text())
    key = f"{model}__{FEATURE_SET}"
    num, cat = feature_columns(FEATURE_SET, macro_cols)
    pre = TabularPreprocessor(num, cat).fit(df[df["split"] == "train"])
    problems = D.verify_checkpoint(key, selected[key]["label"], pre)
    if problems:
        raise SystemExit(f"{key}: {'; '.join(problems)}")
    nets = []
    for seed in D.SEEDS:
        net = D.build_model(model, selected[key]["params"], len(pre.numeric), pre.cardinalities)
        net.load_state_dict(torch.load(D._weights(key, seed), map_location="cpu"))
        nets.append(net)
    predict = lambda d: np.mean([nn_predict(n, pre.transform(d)) for n in nets], axis=0)  # noqa: E731
    return predict, pre, None, num + cat


def check_against_saved(model: str, predict, test: pd.DataFrame) -> float:
    """Max abs difference between re-created and saved test predictions (integrity check)."""
    p = pd.read_parquet(PRED_DIR / f"{model}__{FEATURE_SET}.parquet")
    p = p[p["split"] == "test"].set_index("row_id").loc[test["row_id"], "score"].to_numpy()
    return float(np.max(np.abs(predict(test) - p)))


# --------------------------------------------------------------------------- figures

def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.titlelocation": "left",
                         "axes.edgecolor": "#e6e6e6", "axes.labelcolor": "#666666",
                         "xtick.color": "#666666", "ytick.color": "#666666"})
    return plt


def plot_coefficients(coef: pd.DataFrame, top: int = 12) -> None:
    plt = _plt()
    d = pd.concat([coef.nlargest(top, "coefficient"), coef.nsmallest(top, "coefficient")]).drop_duplicates()
    d = d.sort_values("coefficient")
    fig, ax = plt.subplots(figsize=(7.5, 0.26 * len(d) + 1.4))
    colors = ["#257de0" if v > 0 else "#e34a4a" for v in d["coefficient"]]
    ax.barh(range(len(d)), d["coefficient"], color=colors, height=0.7)
    ax.axvline(0, color="#666666", linewidth=1)
    ax.set_yticks(range(len(d)), d["feature"], fontsize=8)
    ax.set_xlabel("coefficient (log-odds; numeric features standardised, categories vs the model's other levels)")
    ax.set_title(f"Logistic regression ({FEATURE_SET}): strongest positive (blue) and negative (red) associations",
                 color="#191919")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color="#e6e6e6")
    ax.set_axisbelow(True)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "logreg_coefficients.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_importance(imp: pd.DataFrame) -> None:
    plt = _plt()
    models = [m for m in NAMES if m in set(imp["model"])]
    order = imp.groupby("feature")["drop_ap"].mean().sort_values().index.tolist()
    fig, axes = plt.subplots(1, 3, figsize=(15, 0.32 * len(order) + 1.8), sharey=True, gridspec_kw={"wspace": 0.06})
    h = 0.8 / len(models)
    for ax, metric, xlab in [(axes[0], "drop_ap", "drop in AP (within-month shuffle)"),
                             (axes[1], "drop_monthly_precision", "drop in monthly P@10%, pp (within-month)"),
                             (axes[2], "drop_global_precision_across", "drop in global P@10%, pp (across-month shuffle)")]:
        for j, m in enumerate(models):
            d = imp[imp.model == m].set_index("feature").reindex(order)
            scale = 1 if metric == "drop_ap" else 100
            yy = np.arange(len(order)) + (j - (len(models) - 1) / 2) * h
            ax.barh(yy, d[metric] * scale, height=h * 0.9, color=COLORS[m], label=NAMES[m])
        ax.axvline(0, color="#666666", linewidth=1)
        ax.set_xlabel(xlab)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", color="#e6e6e6")
        ax.set_axisbelow(True)
    axes[0].set_yticks(range(len(order)), order)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=4)
    fig.suptitle(f"Permutation importance on the test months ({FEATURE_SET}; shuffled within each month, "
                 f"mean of {N_REPEATS} repeats)", x=0.02, y=1.05, ha="left", fontsize=11)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "permutation_importance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- main

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Interpretability of the frozen models.")
    parser.add_argument("--models", nargs="+", default=list(NAMES), choices=list(NAMES))
    parser.add_argument("--repeats", type=int, default=N_REPEATS)
    args = parser.parse_args(argv)

    df, macro_cols = load_model_frame()
    test = df[df["split"] == "test"].reset_index(drop=True)
    imps, checks = [], {}
    coef = None
    for m in args.models:
        maker = baseline_predictor if m in ("logreg", "gbdt") else neural_predictor
        predict, pre, clf, columns = maker(m, df, macro_cols)
        checks[m] = check_against_saved(m, predict, test)
        print(f"{m}: re-created vs saved test predictions, max |diff| = {checks[m]:.2e}")
        if m == "logreg":
            coef = pd.DataFrame({"feature": pre.onehot_feature_names(), "coefficient": clf.coef_[0]})
            coef = coef[~coef["feature"].str.contains("rare/unseen")]
            coef.to_csv(RESULTS / "interpret_logreg_coefficients.csv", index=False)
            plot_coefficients(coef)
        imp = permutation_importance(predict, test, columns, n_repeats=args.repeats).assign(model=m)
        imps.append(imp)
        print(imp[["feature", "drop_monthly_precision", "drop_ap"]].round(4).to_string(index=False))
    imp = pd.concat(imps, ignore_index=True)
    imp.to_csv(RESULTS / "interpret_permutation.csv", index=False)
    plot_importance(imp)

    L = ["# Interpretability (Step 10)", "",
         f"Generated by `uv run bankcall-interpret` for the frozen models on {FEATURE_SET}. These are predictive "
         "associations of the fitted models, not causal effects of the features.", "",
         "Integrity check — max |difference| between re-created and saved test predictions: "
         + ", ".join(f"{NAMES[m]} {v:.1e}" for m, v in checks.items()), ""]
    if coef is not None:
        L += ["## Logistic regression coefficients", "", "![](figures/interpret/logreg_coefficients.png)", "",
              "| feature | coefficient |", "|---|---:|"]
        for _, r in pd.concat([coef.nlargest(10, "coefficient"), coef.nsmallest(10, "coefficient")]).iterrows():
            L.append(f"| {r.feature} | {r.coefficient:+.3f} |")
    L += ["", "## Permutation importance (test months, shuffled within month)", "",
          "![](figures/interpret/permutation_importance.png)", "",
          "Within-month shuffle: Δ AP and Δ monthly P@10% (pp). Across-month shuffle: Δ global P@10% (pp) — the only "
          "way to see features that are constant within a month (`month`). Negative values = noise (shuffling "
          "happened to help).", "",
          "| feature | " + " | ".join(f"{NAMES[m]}: Δ AP" for m in args.models) + " | "
          + " | ".join(f"{NAMES[m]}: Δ mP@10%" for m in args.models) + " | "
          + " | ".join(f"{NAMES[m]}: Δ gP@10% across" for m in args.models) + " |",
          "|---|" + "---:|" * (3 * len(args.models))]
    order = imp.groupby("feature")["drop_ap"].mean().sort_values(ascending=False).index
    for f in order:
        cells_ap = [f"{imp[(imp.model == m) & (imp.feature == f)]['drop_ap'].iloc[0]:+.4f}" for m in args.models]
        cells_mp = [f"{imp[(imp.model == m) & (imp.feature == f)]['drop_monthly_precision'].iloc[0] * 100:+.1f}"
                    for m in args.models]
        cells_gp = [f"{imp[(imp.model == m) & (imp.feature == f)]['drop_global_precision_across'].iloc[0] * 100:+.1f}"
                    for m in args.models]
        L.append(f"| {f} | " + " | ".join(cells_ap) + " | " + " | ".join(cells_mp) + " | " + " | ".join(cells_gp) + " |")
    L.append("")
    (REPORTS / "interpretability.md").write_text("\n".join(L))
    print("Wrote reports/interpretability.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
