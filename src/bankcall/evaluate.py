"""Step 9: unified evaluation of all frozen models on the test months (no retraining).

Usage:
    uv run bankcall-evaluate

Requires the outputs of `bankcall-baselines`, `bankcall-deep test`, `bankcall-deep rolling` and
`bankcall-ablations`.

Produces
  1. unified comparison table (all models × feature sets, point estimates + 95% CIs)
  2. Precision@K curves      - monthly budget K = 1 … 100% of each month's calls
  3. Lift curves             - Precision@K ÷ random calling in the same months
  4. Cumulative gains charts - share of all subscribers reached vs share of calls made
  5. monthly performance     - Precision@10% per test month vs the month's base rate
  6. statistical comparisons - forest plot of the paired-bootstrap differences (Holm marked)
  7. rolling-origin summary  - out-of-sample lift per block

Outputs: reports/evaluation.md, reports/figures/eval/*.png, reports/results/eval_*.csv
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from bankcall.baselines import RESULTS
from bankcall.metrics import expected_hits
from bankcall.paths import FIGURES, REPORTS
from bankcall.ablations import MODELS, NAMES, SETS, load_test_scores

OUT = FIGURES / "eval"
COLORS = {"logreg": "#257de0", "gbdt": "#f47230", "mlp": "#00b894", "ft": "#f2a600"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
PRIMARY_SETS = ["A_base", "A_no_month"]
FRACS = np.round(np.arange(0.01, 1.0001, 0.01), 2)


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.titlelocation": "left",
                         "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
    return plt


def _style(ax, grid="y"):
    ax.spines[["top", "right"]].set_visible(False)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=150, bbox_inches="tight")
    import matplotlib.pyplot as plt

    plt.close(fig)


# --------------------------------------------------------------------------- curves

def budget_curve(y: np.ndarray, score: np.ndarray, period: np.ndarray, fracs=FRACS) -> pd.DataFrame:
    """For each monthly budget f: calls = ceil(f · n_month) per month, ranked within the month.

    Returns precision, lift (vs random calling in the same months) and gain (share of all
    subscribers reached). Ties at a month's cut-off use expected hits under random tie-breaking.
    """
    months = [np.flatnonzero(period == p) for p in np.unique(period)]
    total_pos = y.sum()
    rows = []
    for f in fracs:
        hits = calls = rand = 0.0
        for g in months:
            k = max(1, math.ceil(f * len(g) - 1e-9))
            hits += expected_hits(y[g], score[g], k)
            calls += k
            rand += k * y[g].mean()
        rows.append({"budget": f, "calls_share": calls / len(y), "precision": hits / calls,
                     "lift": hits / rand, "gain": hits / total_pos})
    return pd.DataFrame(rows)


def all_curves(y, period, scores) -> pd.DataFrame:
    frames = []
    for (m, fs), s in scores.items():
        frames.append(budget_curve(y, s, period).assign(model=m, feature_set=fs))
    perfect = budget_curve(y, y.astype(float) + 1e-9 * np.arange(len(y))[::-1], period).assign(model="perfect", feature_set="-")
    # random calling under exactly the same per-month rounding as the models: a constant score makes every
    # customer tie, so expected hits = k_month x base rate of the month
    random = budget_curve(y, np.zeros(len(y)), period).assign(model="random", feature_set="-")
    frames += [perfect, random]
    return pd.concat(frames, ignore_index=True)


def plot_curves(curves: pd.DataFrame, base_rate: float) -> None:
    plt = _plt()
    specs = [("precision", "Precision@K (%)", "eval_precision_at_k.png", "Share of subscribers among the calls made"),
             ("lift", "lift vs random calling", "eval_lift.png", "Lift over random calling in the same months"),
             ("gain", "share of all subscribers reached (%)", "eval_gains.png", "Cumulative gains")]
    for metric, ylab, fname, title in specs:
        fig, axes = plt.subplots(1, len(PRIMARY_SETS), figsize=(5.6 * len(PRIMARY_SETS), 4.2), sharey=True,
                                 gridspec_kw={"wspace": 0.08})
        for ax, fs in zip(axes, PRIMARY_SETS):
            for m in MODELS:
                c = curves[(curves.model == m) & (curves.feature_set == fs)]
                if len(c):
                    v = c[metric] * (100 if metric != "lift" else 1)
                    ax.plot(c["budget"] * 100, v, color=COLORS[m], linewidth=2, label=NAMES[m])
            rnd = curves[curves.model == "random"]
            ax.plot(rnd["budget"] * 100, rnd[metric] * (100 if metric != "lift" else 1), color=INK2, linestyle="--",
                    linewidth=1, label="random calling (same monthly budget)")
            if metric == "gain":
                p = curves[curves.model == "perfect"]
                ax.plot(p["budget"] * 100, p["gain"] * 100, color=INK2, linestyle=":", linewidth=1, label="perfect ranking")
            ax.axvline(10, color=GRID, linewidth=1)
            ax.set_title(f"{fs}", color=INK)
            ax.set_xlabel("nominal monthly budget K (calls = ceil(K x customers) in each month)")
            if metric != "gain":
                ax.set_xlim(0, 60)
            _style(ax, "both" if metric == "gain" else "y")
        axes[0].set_ylabel(ylab)
        axes[-1].legend(frameon=False, fontsize=8, loc="lower right" if metric == "gain" else "upper right")
        fig.suptitle(f"{title} — test months 2010 (vertical line: 10% budget used in the study)", x=0.02, ha="left",
                     fontsize=11)
        _save(fig, fname)


# --------------------------------------------------------------------------- monthly

def monthly_table(y, period, scores, fs: str) -> pd.DataFrame:
    rows = []
    for p in np.unique(period):
        g = np.flatnonzero(period == p)
        k = max(1, math.ceil(0.1 * len(g) - 1e-9))
        row = {"period": p, "n": len(g), "k": k, "base_rate": y[g].mean()}
        for m in MODELS:
            if (m, fs) in scores:
                row[m] = expected_hits(y[g], scores[(m, fs)][g], k) / k
        rows.append(row)
    return pd.DataFrame(rows)


def plot_monthly(tabs: dict[str, pd.DataFrame]) -> None:
    plt = _plt()
    fig, axes = plt.subplots(1, len(tabs), figsize=(5.6 * len(tabs), 4.0), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, (fs, t) in zip(axes, tabs.items()):
        x = np.arange(len(t))
        for m in MODELS:
            if m in t:
                ax.plot(x, t[m] * 100, color=COLORS[m], linewidth=2, marker="o", markersize=4, label=NAMES[m])
        ax.plot(x, t["base_rate"] * 100, color=INK2, linestyle="--", linewidth=1, label="random calling (base rate)")
        ax.set_xticks(x, [f"{p}\nk={k}" for p, k in zip(t["period"], t["k"])], fontsize=7)
        ax.set_title(fs, color=INK)
        _style(ax)
    axes[0].set_ylabel("Precision@10% within the month (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=5)
    fig.suptitle("Precision@10% per test month (k = calls made that month)", x=0.02, y=1.07, ha="left", fontsize=11)
    _save(fig, "eval_monthly.png")


# --------------------------------------------------------------------------- statistics

def forest_data() -> pd.DataFrame:
    d = pd.read_csv(RESULTS / "deep_paired.csv")
    d = d[d["metric"] == "monthly_precision"]
    # the 8 primary tests + the architecture comparison (FT-Transformer vs MLP) on the primary sets
    d = d[(d["family"] == "primary") | ((d["a"] == "ft") & (d["b"] == "mlp") & d["feature_set"].isin(PRIMARY_SETS))]
    d["label"] = d.apply(lambda r: f"{NAMES[r.a]} − {NAMES[r.b]}  ({r.feature_set})", axis=1)
    order = {fs: i for i, fs in enumerate(SETS)}
    d["o_fs"] = d["feature_set"].map(order)
    d["o_fam"] = (d["family"] != "primary").astype(int)
    return d.sort_values(["o_fam", "o_fs", "a", "b"]).reset_index(drop=True)


def plot_forest(d: pd.DataFrame) -> None:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8.5, 0.38 * len(d) + 1.4))
    y = np.arange(len(d))
    for i, r in d.iterrows():
        sig = r["p_holm"] < 0.05
        col = INK if r["family"] == "primary" else INK2
        ax.plot([r["lo"] * 100, r["hi"] * 100], [i, i], color=col, linewidth=1.5)
        ax.plot(r["diff"] * 100, i, marker="o", markersize=6, color=col,
                markerfacecolor=col if sig else "white", markeredgewidth=1.5)
    ax.axvline(0, color=INK2, linewidth=1)
    n_primary = int((d["family"] == "primary").sum())
    ax.axhline(n_primary - 0.5, color=GRID, linewidth=1)
    ax.text(0.99, n_primary - 0.75, "above: primary (8 pre-specified tests) · below: exploratory",
            transform=ax.get_yaxis_transform(), ha="right", fontsize=7, color=INK2)
    ax.set_yticks(y, d["label"], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("difference in test monthly Precision@10% (percentage points), 95% paired-bootstrap CI")
    ax.set_title("Paired comparisons (filled dot = significant after Holm correction within its family)",
                 color=INK, fontsize=10)
    _style(ax, "x")
    _save(fig, "eval_forest.png")


def plot_rolling() -> pd.DataFrame:
    plt = _plt()
    r = pd.concat([pd.read_csv(RESULTS / "baselines_rolling.csv"), pd.read_csv(RESULTS / "deep_rolling.csv")], ignore_index=True)
    r = r[r["out_of_sample"].astype(bool)]
    fig, axes = plt.subplots(1, len(PRIMARY_SETS), figsize=(5.6 * len(PRIMARY_SETS), 3.8), sharey=True,
                             gridspec_kw={"wspace": 0.08})
    blocks = list(dict.fromkeys(r["block"]))
    w = 0.2
    for ax, fs in zip(axes, PRIMARY_SETS):
        for j, m in enumerate(MODELS):
            g = r[(r.model == m) & (r.feature_set == fs)].set_index("block").reindex(blocks)
            x = np.arange(len(blocks)) + (j - 1.5) * w
            ax.bar(x, g["monthly_lift"], width=w * 0.9, color=COLORS[m], label=NAMES[m])
        ax.axhline(1, color=INK2, linestyle="--", linewidth=1)
        ax.set_xticks(np.arange(len(blocks)), [b.replace("..", "–") for b in blocks], fontsize=8)
        ax.set_title(fs, color=INK)
        ax.set_ylim(0, 2)
        _style(ax)
    axes[0].set_ylabel("monthly lift @10% (1 = random)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=4)
    fig.suptitle("Rolling origin: out-of-sample blocks (models refitted on all earlier months)", x=0.02, y=1.07,
                 ha="left", fontsize=11)
    _save(fig, "eval_rolling.png")
    return r


# --------------------------------------------------------------------------- main

def main(argv: list[str] | None = None) -> int:
    y, period, scores = load_test_scores()
    base_rate = float(y.mean())

    # 1. unified table (CIs from the ablation run, which bootstraps every model's test predictions)
    unified = pd.read_csv(RESULTS / "ablation_test_lift_ci.csv")
    unified["model_name"] = unified["model"].map(NAMES)
    unified.to_csv(RESULTS / "eval_unified.csv", index=False)

    curves = all_curves(y, period, scores)
    curves.to_csv(RESULTS / "eval_curves.csv", index=False)
    plot_curves(curves, base_rate)
    tabs = {fs: monthly_table(y, period, scores, fs) for fs in PRIMARY_SETS}
    pd.concat([t.assign(feature_set=fs) for fs, t in tabs.items()]).to_csv(RESULTS / "eval_monthly.csv", index=False)
    plot_monthly(tabs)
    forest = forest_data()
    plot_forest(forest)
    roll = plot_rolling()

    L = ["# Evaluation (Step 9)", "",
         "Generated by `uv run bankcall-evaluate` from the frozen models' test predictions (2010-03 to 2010-11, "
         f"{len(y):,} calls, base rate {base_rate:.1%}). No model was retrained.", "",
         "## 1. Unified comparison (test)", "",
         "95% bootstrap intervals (1,000 resamples within months). Neural models = mean of 3 seeds' probabilities.", "",
         "| feature set | model | monthly P@10% [CI] | monthly lift [CI] | global P@10% [CI] | global lift [CI] | AP [CI] |",
         "|---|---|---:|---:|---:|---:|---:|"]
    for fs in SETS:
        for m in MODELS:
            r = unified[(unified.model == m) & (unified.feature_set == fs)]
            if not len(r):
                continue
            r = r.iloc[0]
            L.append(f"| {fs} | {NAMES[m]} | {r.monthly_precision:.1%} [{r.monthly_precision_lo:.1%}, {r.monthly_precision_hi:.1%}] | "
                     f"{r.monthly_lift:.2f} [{r.monthly_lift_lo:.2f}, {r.monthly_lift_hi:.2f}] | "
                     f"{r.global_precision:.1%} [{r.global_precision_lo:.1%}, {r.global_precision_hi:.1%}] | "
                     f"{r.global_lift:.2f} [{r.global_lift_lo:.2f}, {r.global_lift_hi:.2f}] | {r.ap:.3f} [{r.ap_lo:.3f}, {r.ap_hi:.3f}] |")
    L += [f"| – | random calling | {base_rate:.1%} | 1.00 | {base_rate:.1%} | 1.00 | {base_rate:.3f} (no-skill) |", ""]

    L += ["## 2–4. Precision@K, lift and cumulative gains by monthly budget", "",
          "![](figures/eval/eval_precision_at_k.png)", "", "![](figures/eval/eval_lift.png)", "",
          "![](figures/eval/eval_gains.png)", "",
          "Share of all 2010 subscribers reached and precision at selected monthly budgets:", "",
          "| feature set | model | 5% | 10% | 20% | 30% | 50% |", "|---|---|---:|---:|---:|---:|---:|"]
    extra_names = {"perfect": "perfect ranking", "random": "random calling"}
    for fs in PRIMARY_SETS:
        for m in ["random"] + MODELS + ["perfect"]:
            c = curves[(curves.model == m) & (curves.feature_set == (fs if m in MODELS else "-"))].set_index("budget")
            if not len(c):
                continue
            cells = [f"{c.loc[b, 'gain']:.1%} ({c.loc[b, 'precision']:.0%})" for b in (0.05, 0.10, 0.20, 0.30, 0.50)]
            L.append(f"| {fs if m in MODELS else '–'} | {NAMES.get(m, extra_names.get(m))} | " + " | ".join(cells) + " |")
    L += ["", "Cells: share of all subscribers reached (precision of the calls made). Budgets are nominal: each month "
          "calls ceil(K x customers), so the realised share of calls is slightly higher (10% nominal = "
          f"{curves[(curves.model == 'random') & (curves.budget == 0.10)]['calls_share'].iloc[0]:.2%} of calls); the random "
          "reference uses the same rounding.", ""]

    # Step 10: business view - subscribers found with the same number of calls
    total_pos = int(y.sum())
    L += ["## Business view: subscribers found with the same calls", "",
          "Back-test on the 2010 test months: expected number of subscribers among the calls each ranking would have "
          "made (ties at a month's cut-off counted as expected values). This measures how well each model *ranks* "
          "customers who were called; it is not an estimate of extra sales caused by calling.", ""]
    biz = []
    for b in (0.05, 0.10, 0.20):
        rnd = curves[(curves.model == "random") & (curves.budget == b)].iloc[0]
        calls = int(round(rnd["calls_share"] * len(y)))
        L += [f"**Nominal monthly budget {b:.0%} — {calls} calls ({total_pos:,} subscribers in total)**", "",
              "| feature set | ranking | subscribers found | vs random | vs logistic regression |",
              "|---|---|---:|---:|---:|"]
        r_hits = rnd["gain"] * total_pos
        L.append(f"| – | random calling | {r_hits:.0f} | – | – |")
        for fs in PRIMARY_SETS:
            lr = curves[(curves.model == "logreg") & (curves.feature_set == fs) & (curves.budget == b)].iloc[0]["gain"] * total_pos
            for m in MODELS:
                h = curves[(curves.model == m) & (curves.feature_set == fs) & (curves.budget == b)].iloc[0]["gain"] * total_pos
                L.append(f"| {fs} | {NAMES[m]} | {h:.0f} | {h - r_hits:+.0f} | {'–' if m == 'logreg' else f'{h - lr:+.0f}'} |")
                biz.append({"budget": b, "calls": calls, "feature_set": fs, "model": m, "subscribers": h,
                            "vs_random": h - r_hits, "vs_logreg": h - lr})
        per = curves[(curves.model == "perfect") & (curves.budget == b)].iloc[0]["gain"] * total_pos
        L += [f"| – | perfect ranking | {per:.0f} | {per - r_hits:+.0f} | – |", ""]
    pd.DataFrame(biz).to_csv(RESULTS / "eval_business.csv", index=False)

    # hypothetical cost-benefit: value = S x V - N x C, at the nominal 10% budget, A_base
    b10 = [r for r in biz if r["budget"] == 0.10 and r["feature_set"] == "A_base"]
    calls = b10[0]["calls"]
    r_hits = curves[(curves.model == "random") & (curves.budget == 0.10)].iloc[0]["gain"] * total_pos
    L += ["## Hypothetical cost–benefit sensitivity (A_base, nominal 10% budget)", "",
          f"Value = S × V − N × C with N = {calls} calls, S = subscribers found, V = assumed net contribution per "
          "subscriber, C = assumed cost per call. The dataset contains **no** real costs, margins or causal uplift; "
          "these are illustrative scenarios only.", "",
          "| V (€/subscriber) | C (€/call) | random | " + " | ".join(NAMES[m] for m in MODELS)
          + " | MLP − logistic regression | break-even precision C/V |",
          "|---:|---:|---:|" + "---:|" * len(MODELS) + "---:|---:|"]
    cb = []
    for v in (50, 100, 200):
        for c in (2, 5, 10):
            vals = {r["model"]: r["subscribers"] * v - calls * c for r in b10}
            rv = r_hits * v - calls * c
            L.append(f"| {v} | {c} | €{rv:,.0f} | " + " | ".join(f"€{vals[m]:,.0f}" for m in MODELS)
                     + f" | €{vals['mlp'] - vals['logreg']:,.0f} | {c / v:.0%} |")
            cb.append({"V": v, "C": c, "random": rv, **vals})
    L += ["", "With the number of calls fixed, the call cost is the same for every ranking, so the *difference* between "
          "two models is (ΔS) × V and does not depend on C. Every model's precision in these months (≥ 69% at a 10% "
          "budget) is far above any break-even precision in the table, so with these assumptions the binding "
          "constraint is the calling capacity, not the call cost.", ""]
    pd.DataFrame(cb).to_csv(RESULTS / "eval_cost_benefit.csv", index=False)

    L += ["## 5. Performance per test month", "", "![](figures/eval/eval_monthly.png)", ""]
    for fs, t in tabs.items():
        L += [f"**{fs}**", "", "| month | calls | top 10% (k) | base rate | " + " | ".join(NAMES[m] for m in MODELS) + " |",
              "|---|---:|---:|---:|" + "---:|" * len(MODELS)]
        for _, r in t.iterrows():
            L.append(f"| {r.period} | {int(r.n)} | {int(r.k)} | {r.base_rate:.0%} | "
                     + " | ".join(f"{r[m]:.0%}" for m in MODELS) + " |")
        wins = {m: int(sum(t[m] >= t[MODELS].max(axis=1) - 1e-12)) for m in MODELS}
        L += ["", "Months in which each model is best or tied best: " + ", ".join(f"{NAMES[m]} {wins[m]}" for m in MODELS), ""]

    L += ["## 6. Statistical comparisons", "", "![](figures/eval/eval_forest.png)", "",
          "Source: `reports/results/deep_paired.csv` (primary family: 8 tests; exploratory family: Holm within the "
          "family). Feature-set comparisons: `reports/ablations.md`.", ""]
    L += ["## 7. Rolling origin (out-of-sample blocks)", "", "![](figures/eval/eval_rolling.png)", ""]
    L.append("")
    (REPORTS / "evaluation.md").write_text("\n".join(L))
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
