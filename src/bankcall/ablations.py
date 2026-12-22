"""Ablation and sensitivity analyses computed from existing results (no retraining).

Usage:
    uv run bankcall-ablations

Requires the outputs of `bankcall-baselines` and `bankcall-deep test`.

1. Loss ablation, E1 (unweighted) vs E2 (positive-class weighted) — VALIDATION only.
   Every grid configuration was trained with both losses (seed 0), so E1 and E2 can be paired on
   otherwise identical hyper-parameters.
2. Seed stability of the neural models (validation and test, 3 seeds), and a single-seed
   sensitivity check for the 8 primary comparisons (seed-mean instead of the seed ensemble).
3. Test metrics of every model with 95% bootstrap intervals, including monthly and global lift.
4. Feature-set comparisons within each model (RQ3), paired bootstrap on the test calls,
   Holm–Bonferroni over this whole exploratory family.

Outputs: reports/ablations.md, reports/results/ablation_*.csv
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from bankcall.baselines import PRED_DIR, RESULTS
from bankcall.metrics import bootstrap_ci, evaluate, format_p, holm_adjust, paired_bootstrap
from bankcall.paths import REPORTS
from bankcall.preprocess import load_model_frame

MODELS = ["logreg", "gbdt", "mlp", "ft"]
NAMES = {"logreg": "logistic regression", "gbdt": "GBDT", "mlp": "MLP", "ft": "FT-Transformer"}
SETS = ["A_base", "A_no_month", "B_lag1", "C_uci_macro", "D_macro_only"]
FEATURE_PAIRS = [  # (A, B, question)
    ("A_no_month", "A_base", "contribution of `month` (removing it)"),
    ("B_lag1", "A_base", "incremental value of lagged external macro series"),
    ("C_uci_macro", "A_base", "incremental value of the original UCI macro columns"),
    ("C_uci_macro", "D_macro_only", "contribution of customer and campaign features (given macro)"),
]
N_BOOT_CI, N_BOOT_PAIRED = 1000, 2000


def _strip_loss(label: str) -> tuple[str, str]:
    loss, _, rest = label.partition(" ")
    return loss, rest


# --------------------------------------------------------------------------- 1. E1 vs E2

def loss_ablation() -> pd.DataFrame:
    frames = []
    base = pd.read_csv(RESULTS / "baselines_val.csv")
    frames.append(base.assign(seed=0))
    deep = pd.read_csv(RESULTS / "deep_val.csv")
    frames.append(deep[deep["seed"] == 0])
    v = pd.concat(frames, ignore_index=True)
    v = v[v["feature_set"].isin(SETS)]
    v[["loss", "rest"]] = v["config"].apply(lambda c: pd.Series(_strip_loss(c)))
    wide = v.pivot_table(index=["model", "feature_set", "rest"], columns="loss",
                         values=["monthly_precision", "ap"], aggfunc="first").dropna()
    d_mp = wide[("monthly_precision", "E2")] - wide[("monthly_precision", "E1")]
    d_ap = wide[("ap", "E2")] - wide[("ap", "E1")]
    pairs = pd.DataFrame({"d_mp": d_mp, "d_ap": d_ap}).reset_index()
    rows = []
    for (model, fs), g in pairs.groupby(["model", "feature_set"]):
        rows.append({"model": model, "feature_set": fs, "n_pairs": len(g),
                     "mean_diff_monthly_precision": g["d_mp"].mean(),
                     "e2_win_rate_monthly_precision": ((g["d_mp"] > 0) + 0.5 * (g["d_mp"] == 0)).mean(),
                     "mean_diff_ap": g["d_ap"].mean(), "e2_win_rate_ap": ((g["d_ap"] > 0) + 0.5 * (g["d_ap"] == 0)).mean()})
    for model, g in pairs.groupby("model"):
        rows.append({"model": model, "feature_set": "ALL", "n_pairs": len(g),
                     "mean_diff_monthly_precision": g["d_mp"].mean(),
                     "e2_win_rate_monthly_precision": ((g["d_mp"] > 0) + 0.5 * (g["d_mp"] == 0)).mean(),
                     "mean_diff_ap": g["d_ap"].mean(), "e2_win_rate_ap": ((g["d_ap"] > 0) + 0.5 * (g["d_ap"] == 0)).mean()})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- 2. seeds

def seed_stability() -> tuple[pd.DataFrame, pd.DataFrame]:
    selected = json.loads((RESULTS / "deep_selected.json").read_text())
    val = pd.read_csv(RESULTS / "deep_val.csv")
    test_seeds = pd.read_csv(RESULTS / "deep_test_seeds.csv")
    ens = pd.read_csv(RESULTS / "deep_test.csv").set_index(["model", "feature_set"])
    base = pd.read_csv(RESULTS / "baselines_test.csv").set_index(["model", "feature_set"])
    rows, sens = [], []
    for key, s in selected.items():
        m, fs = s["model"], s["feature_set"]
        vv = val[(val.model == m) & (val.feature_set == fs) & (val.config == s["label"])]["monthly_precision"]
        tt = test_seeds[(test_seeds.model == m) & (test_seeds.feature_set == fs)]["monthly_precision"]
        rows.append({"model": m, "feature_set": fs, "val_mean": vv.mean(), "val_sd": vv.std(ddof=1),
                     "test_mean": tt.mean(), "test_sd": tt.std(ddof=1), "test_min": tt.min(), "test_max": tt.max(),
                     "test_ensemble": ens.loc[(m, fs), "monthly_precision"]})
        if fs in ("A_base", "A_no_month"):
            for b in ("logreg", "gbdt"):
                ref = base.loc[(b, fs), "monthly_precision"]
                sens.append({"feature_set": fs, "model": m, "baseline": b,
                             "diff_ensemble": ens.loc[(m, fs), "monthly_precision"] - ref,
                             "diff_seed_mean": tt.mean() - ref, "diff_seed_min": tt.min() - ref,
                             "diff_seed_max": tt.max() - ref, "seeds_above_baseline": int((tt > ref).sum())})
    return pd.DataFrame(rows), pd.DataFrame(sens)


# --------------------------------------------------------------------------- 3 + 4: test predictions

def load_test_scores() -> tuple[np.ndarray, np.ndarray, dict]:
    df, _ = load_model_frame()
    test = df[df["split"] == "test"]
    row_ids = test["row_id"].to_numpy()
    scores = {}
    for m in MODELS:
        for fs in SETS:
            path = PRED_DIR / f"{m}__{fs}.parquet"
            if path.exists():
                p = pd.read_parquet(path)
                p = p[p["split"] == "test"].set_index("row_id")
                scores[(m, fs)] = p.loc[row_ids, "score"].to_numpy()
    return test["target"].to_numpy(), test["period"].to_numpy(), scores


def test_metrics_with_lift_ci(y, period, scores) -> pd.DataFrame:
    rows = []
    for (m, fs), s in scores.items():
        ci = bootstrap_ci(y, s, period, n_boot=N_BOOT_CI)
        rows.append({"model": m, "feature_set": fs, **evaluate(y, s, period),
                     **{f"{k}_lo": v[0] for k, v in ci.items()}, **{f"{k}_hi": v[1] for k, v in ci.items()}})
    return pd.DataFrame(rows)


def feature_set_comparisons(y, period, scores) -> pd.DataFrame:
    rows = []
    for m in MODELS:
        for a, b, question in FEATURE_PAIRS:
            if (m, a) not in scores or (m, b) not in scores:
                continue
            for metric in ("monthly_precision", "global_precision"):
                r = paired_bootstrap(y, scores[(m, a)], scores[(m, b)], period, metric=metric, n_boot=N_BOOT_PAIRED)
                rows.append({"model": m, "a": a, "b": b, "question": question, "metric": metric, **r})
    out = pd.DataFrame(rows)
    out["p_holm"] = holm_adjust(out["p_value"])
    return out


# --------------------------------------------------------------------------- report

def main(argv: list[str] | None = None) -> int:
    loss = loss_ablation()
    stab, sens = seed_stability()
    y, period, scores = load_test_scores()
    lifts = test_metrics_with_lift_ci(y, period, scores)
    feats = feature_set_comparisons(y, period, scores)
    for name, d in [("loss", loss), ("seeds", stab), ("single_seed_sensitivity", sens), ("test_lift_ci", lifts),
                    ("feature_sets", feats)]:
        d.to_csv(RESULTS / f"ablation_{name}.csv", index=False)

    L = ["# Ablations and sensitivity analyses", "",
         "Generated by `uv run bankcall-ablations` from existing results; no model was retrained and no "
         "configuration was changed.", "",
         "## 1. Loss: E2 (positive-class weighted) − E1 (unweighted), validation", "",
         "Each grid configuration was trained with both losses (seed 0); pairs share all other "
         "hyper-parameters. Validation data only — this describes the tuning stage, not test performance.", "",
         "| model | feature set | pairs | Δ monthly P@10% (pp) | E2 wins (monthly) | Δ AP | E2 wins (AP) |",
         "|---|---|---:|---:|---:|---:|---:|"]
    for _, r in loss.sort_values(["model", "feature_set"]).iterrows():
        L.append(f"| {NAMES[r.model]} | {r.feature_set} | {r.n_pairs} | {r.mean_diff_monthly_precision * 100:+.2f} | "
                 f"{r.e2_win_rate_monthly_precision:.0%} | {r.mean_diff_ap:+.4f} | {r.e2_win_rate_ap:.0%} |")

    L += ["", "## 2. Seed stability (neural models, 3 seeds)", "",
          "Monthly P@10%. SD over 3 seeds is descriptive only.", "",
          "| model | feature set | val mean ± SD | test mean ± SD | test range | test ensemble |",
          "|---|---|---:|---:|---:|---:|"]
    for _, r in stab.iterrows():
        L.append(f"| {NAMES[r.model]} | {r.feature_set} | {r.val_mean:.1%} ± {r.val_sd * 100:.1f} | "
                 f"{r.test_mean:.1%} ± {r.test_sd * 100:.1f} | {r.test_min:.1%}–{r.test_max:.1%} | {r.test_ensemble:.1%} |")
    L += ["", "### Single-seed sensitivity of the primary comparisons", "",
          "Difference to the baseline in monthly P@10% (pp) when the neural model is represented by the "
          "pre-specified seed ensemble, by the mean of the single seeds, or by the worst / best seed.", "",
          "| feature set | neural | baseline | ensemble | seed mean | worst seed | best seed | seeds above baseline |",
          "|---|---|---|---:|---:|---:|---:|---:|"]
    for _, r in sens.iterrows():
        L.append(f"| {r.feature_set} | {NAMES[r.model]} | {NAMES[r.baseline]} | {r.diff_ensemble * 100:+.1f} | "
                 f"{r.diff_seed_mean * 100:+.1f} | {r.diff_seed_min * 100:+.1f} | {r.diff_seed_max * 100:+.1f} | "
                 f"{r.seeds_above_baseline}/3 |")

    L += ["", "## 3. Test metrics with lift intervals", "",
          "95% percentile bootstrap (1,000 resamples within months). Random calling has lift 1.", "",
          "| model | feature set | monthly P@10% [CI] | monthly lift [CI] | global P@10% [CI] | global lift [CI] | AP [CI] |",
          "|---|---|---:|---:|---:|---:|---:|"]
    for _, r in lifts.iterrows():
        L.append(f"| {NAMES[r.model]} | {r.feature_set} | {r.monthly_precision:.1%} [{r.monthly_precision_lo:.1%}, "
                 f"{r.monthly_precision_hi:.1%}] | {r.monthly_lift:.2f} [{r.monthly_lift_lo:.2f}, {r.monthly_lift_hi:.2f}] | "
                 f"{r.global_precision:.1%} [{r.global_precision_lo:.1%}, {r.global_precision_hi:.1%}] | "
                 f"{r.global_lift:.2f} [{r.global_lift_lo:.2f}, {r.global_lift_hi:.2f}] | "
                 f"{r.ap:.3f} [{r.ap_lo:.3f}, {r.ap_hi:.3f}] |")

    L += ["", "## 4. Feature-set comparisons within each model (RQ3), test", "",
          f"Paired bootstrap on the same test calls ({N_BOOT_PAIRED:,} resamples); one exploratory family of "
          f"{len(feats)} tests, Holm–Bonferroni. Each feature set was tuned separately, so a difference compares "
          "two separately optimised pipelines, not the effect of one column in isolation. Bootstrap p-values use the "
          f"finite-sample (+1) correction, so the smallest possible p is 2/{N_BOOT_PAIRED + 1:,} and the smallest "
          f"possible Holm-adjusted p in this family is {len(feats)} × that ≈ {len(feats) * 2 / (N_BOOT_PAIRED + 1):.3f}.", "",
          "| model | A vs B | question | metric | A − B | 95% CI | p | p (Holm) |", "|---|---|---|---|---:|---|---:|---:|"]
    for _, r in feats.iterrows():
        L.append(f"| {NAMES[r.model]} | {r.a} vs {r.b} | {r.question} | {r.metric} | {r['diff'] * 100:+.1f} pp | "
                 f"[{r.lo * 100:+.1f}, {r.hi * 100:+.1f}] | {format_p(r.p_value, N_BOOT_PAIRED)} | "
                 f"{format_p(r.p_holm, N_BOOT_PAIRED)} |")
    L.append("")
    (REPORTS / "ablations.md").write_text("\n".join(L))
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
