"""Step 3: exploratory data analysis.

Usage:
    uv run bankcall-eda

Answers three questions:
  Q1  Is the target imbalanced?
  Q2  Which pre-call features carry signal?
  Q3  Does subscription behaviour change with the economic environment / over time?

Design choice: feature-level statistics (Q2) are computed on the TRAINING period only
(2008-05 .. 2009-05), so that looking at the data does not leak information from the
validation/test months into modelling decisions. Full-period numbers are shown next to
them for reference, and the time/economy plots (Q3) use the full timeline because
describing the shift is their purpose. `duration` is excluded everywhere except the
leakage note.

Outputs: reports/eda.md and reports/figures/eda/*.png
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import roc_auc_score

from bankcall.check_data import SPLIT, assign_split
from bankcall.data import EXPECTED_COLUMNS, FEATURE_GROUPS, load_with_timeline
from bankcall.paths import FIGURES, REPORTS

OUT = FIGURES / "eda"

# palette (validated default slots; see the dataviz reference palette)
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
DIVERGING = ["#1757ac", "#519ced", "#b6d5f8", "#efefef", "#f9c0bf", "#f07a7a", "#c42f30"]

CATEGORICAL = (FEATURE_GROUPS["customer"][1:] + FEATURE_GROUPS["financial"]
               + ["contact", "month", "day_of_week", "poutcome"])
NUMERIC = ["age", "campaign", "previous", "pdays_contacted", "days_since_prev",
           *FEATURE_GROUPS["economic"]]


# --------------------------------------------------------------------------- helpers

def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.titlesize": 11, "axes.titlelocation": "left",
                         "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2})
    return plt


def _style(ax, grid_axis="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=150, bbox_inches="tight")
    import matplotlib.pyplot as plt

    plt.close(fig)


def add_eda_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["split"] = assign_split(out["period"])
    out["pdays_contacted"] = (out["pdays"] != 999).astype(int)
    out["days_since_prev"] = out["pdays"].where(out["pdays"] != 999)  # NaN if never contacted
    return out


def rate_table(df: pd.DataFrame, col: str, ref: pd.DataFrame | None = None) -> pd.DataFrame:
    t = df.groupby(col, observed=True)["target"].agg(n="size", rate="mean")
    if ref is not None:
        t["rate_all_periods"] = ref.groupby(col, observed=True)["target"].mean()
    return t.sort_values("rate", ascending=False)


def _md_table(t: pd.DataFrame, pct_cols=("rate", "rate_all_periods", "share")) -> list[str]:
    cols = [t.index.name or ""] + list(t.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for idx, r in t.iterrows():
        cells = [str(idx)]
        for c in t.columns:
            v = r[c]
            if c in pct_cols:
                cells.append("" if pd.isna(v) else f"{v:.1%}")
            elif isinstance(v, str):
                cells.append(v)
            elif pd.isna(v):
                cells.append("")
            elif isinstance(v, (float, np.floating)) and not float(v).is_integer():
                cells.append(f"{v:.3f}")
            else:
                cells.append(f"{int(v):,}")
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def _hbar_rates(t: pd.DataFrame, title: str, overall: float, name: str) -> None:
    plt = _plt()
    t = t.sort_values("rate")
    fig, ax = plt.subplots(figsize=(7, 0.35 * len(t) + 1.2))
    y = np.arange(len(t))
    ax.barh(y, t["rate"] * 100, color=BLUE, height=0.65)
    for yi, (rate, n) in enumerate(zip(t["rate"], t["n"])):
        ax.text(rate * 100 + 0.3, yi, f"{rate:.1%}  (n={n:,})", va="center", color=INK, fontsize=8)
    ax.set_yticks(y, t.index.astype(str))
    ax.set_xlabel("subscription rate (%) — training period")
    ax.set_xlim(0, t["rate"].max() * 100 * 1.35)
    ax.set_title(f"{title} (training-period average {overall:.1%})", color=INK)
    _style(ax, "x")
    _save(fig, name)


# --------------------------------------------------------------------------- figures

def fig_class_balance(df):
    plt = _plt()
    groups = [("All", df)] + [(s.capitalize(), df[df["split"] == s]) for s in SPLIT]
    names = [g for g, _ in groups]
    rates = [d["target"].mean() * 100 for _, d in groups]
    ns = [len(d) for _, d in groups]
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.bar(names, rates, color=BLUE, width=0.55)
    for i, (r, n) in enumerate(zip(rates, ns)):
        ax.text(i, r + 1, f"{r:.1f}%\nn={n:,}", ha="center", color=INK, fontsize=8)
    ax.set_ylim(0, max(rates) * 1.3)
    ax.set_ylabel("subscribed (%)")
    ax.set_title("Share of calls ending in a subscription", color=INK)
    _style(ax)
    _save(fig, "01_class_balance.png")


def fig_age(train):
    plt = _plt()
    bins = [17, 25, 30, 35, 40, 45, 50, 55, 60, 70, 100]
    labels = ["17-24", "25-29", "30-34", "35-39", "40-44", "45-49", "50-54", "55-59", "60-69", "70+"]
    t = train.assign(age_bin=pd.cut(train["age"], bins, right=False, labels=labels))
    t = t.groupby("age_bin", observed=True)["target"].agg(n="size", rate="mean")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 5.5), gridspec_kw={"hspace": 0.45})
    ax1.hist(train["age"], bins=range(17, int(train["age"].max()) + 3, 2), color=BLUE, edgecolor="white", linewidth=0.5)
    ax1.set_title("Age distribution (training period)", color=INK)
    ax1.set_ylabel("calls")
    ax2.bar(range(len(t)), t["rate"] * 100, color=BLUE, width=0.7)
    for i, (r, n) in enumerate(zip(t["rate"], t["n"])):
        ax2.text(i, r * 100 + 0.4, f"{r:.0%}", ha="center", fontsize=8, color=INK)
    ax2.set_xticks(range(len(t)), [f"{lab}\nn={n:,}" for lab, n in zip(t.index, t["n"])], fontsize=7)
    ax2.set_ylabel("subscription rate (%)")
    ax2.set_title("Subscription rate by age group", color=INK)
    for ax in (ax1, ax2):
        _style(ax)
    _save(fig, "02_age.png")
    return t


def fig_poutcome(df):
    plt = _plt()
    order = ["nonexistent", "failure", "success"]
    later = df["split"].isin(["val", "test"])
    a = df[~later].groupby("poutcome")["target"].mean().reindex(order) * 100
    b = df[later].groupby("poutcome")["target"].mean().reindex(order) * 100
    x, w = np.arange(len(order)), 0.36
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.bar(x - w / 2 - 0.01, a, w, color=BLUE, label="training period (2008-05 to 2009-05)")
    ax.bar(x + w / 2 + 0.01, b, w, color=ORANGE, label="later months (2009-06 to 2010-11)")
    for xi, v in zip(x - w / 2, a):
        ax.text(xi, v + 1, f"{v:.0f}%", ha="center", fontsize=8, color=INK)
    for xi, v in zip(x + w / 2, b):
        ax.text(xi, v + 1, f"{v:.0f}%", ha="center", fontsize=8, color=INK)
    ax.set_xticks(x, ["no previous campaign", "previous: failure", "previous: success"])
    ax.set_ylabel("subscription rate (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Outcome of the previous campaign vs subscription now", color=INK)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    _style(ax)
    _save(fig, "05_poutcome.png")


def fig_euribor(df):
    plt = _plt()
    edges = [0.6, 0.75, 0.9, 1.1, 1.3, 1.5, 4.0, 4.9, 5.1]
    t = df.assign(b=pd.cut(df["euribor3m"], edges)).groupby("b", observed=True).agg(
        n=("target", "size"), rate=("target", "mean"), x=("euribor3m", "median"))
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.plot(range(len(t)), t["rate"] * 100, color=BLUE, linewidth=2, marker="o", markersize=6)
    for i, (r, n) in enumerate(zip(t["rate"], t["n"])):
        ax.text(i, r * 100 + 3, f"{r:.0%}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(range(len(t)), [f"{iv.left:.2f}–{iv.right:.2f}\nn={n:,}" for iv, n in zip(t.index, t["n"])],
                  fontsize=7)
    ax.set_xlabel("3-month Euribor on the call date (%) — all periods")
    ax.set_ylabel("subscription rate (%)")
    ax.set_ylim(0, 75)
    ax.set_title("Subscription rate by interest-rate level", color=INK)
    _style(ax)
    _save(fig, "06_euribor.png")
    return t


def fig_corr(train):
    plt = _plt()
    from matplotlib.colors import LinearSegmentedColormap

    cols = NUMERIC + ["target"]
    # pairwise; days_since_prev uses previously-contacted rows only, so its correlation with
    # pdays_contacted is undefined (constant = 1 on those rows) and shown as n/a
    c = train[cols].corr()
    cmap = LinearSegmentedColormap.from_list("div", DIVERGING)
    fig, ax = plt.subplots(figsize=(8, 6.8))
    im = ax.imshow(c.values, cmap=cmap, vmin=-1, vmax=1)
    for i in range(len(cols)):
        for j in range(len(cols)):
            v = c.values[i, j]
            ax.text(j, i, "n/a" if np.isnan(v) else f"{v:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(v) > 0.6 else INK)
    ax.set_xticks(range(len(cols)), cols, rotation=50, ha="right")
    ax.set_yticks(range(len(cols)), cols)
    ax.set_title("Pearson correlation, numeric features (training period)", color=INK)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.colorbar(im, ax=ax, shrink=0.75)
    _save(fig, "07_correlation.png")
    return c


def fig_time(df):
    plt = _plt()
    m = df.groupby("period", sort=False).agg(rate=("target", "mean"), euribor=("euribor3m", "mean"),
                                              calls=("target", "size"))
    x = range(len(m))
    fig, axes = plt.subplots(3, 1, figsize=(10, 7.5), sharex=True, gridspec_kw={"hspace": 0.35})
    axes[0].plot(x, m["rate"] * 100, color=BLUE, linewidth=2, marker="o", markersize=4)
    axes[0].set_title("Subscription rate per month (%)", color=INK)
    axes[1].plot(x, m["euribor"], color=BLUE, linewidth=2, marker="o", markersize=4)
    axes[1].set_title("3-month Euribor, monthly mean (%)", color=INK)
    axes[2].bar(x, m["calls"], color=BLUE, width=0.75)
    axes[2].set_title("Calls per month", color=INK)
    periods = list(m.index)
    for name, (lo, _) in list(SPLIT.items())[1:]:
        i = periods.index(lo) - 0.5
        for ax in axes:
            ax.axvline(i, color=INK2, linewidth=1, linestyle="--")
        axes[0].text(i + 0.2, 60, f"{name} starts", color=INK2, fontsize=8)
    for ax in axes:
        _style(ax)
    axes[2].set_xticks(list(x), periods, rotation=60, ha="right")
    _save(fig, "08_time_trend.png")


# --------------------------------------------------------------------------- statistics

def signal_ranking(train: pd.DataFrame) -> pd.DataFrame:
    """Mutual information (train) for every pre-call feature + univariate AUC for numeric ones."""
    feats = CATEGORICAL + ["age", "campaign", "previous", "pdays_contacted", *FEATURE_GROUPS["economic"]]
    X = pd.DataFrame(index=train.index)
    discrete = []
    for f in feats:
        if f in CATEGORICAL:
            X[f] = train[f].astype("category").cat.codes
            discrete.append(True)
        else:
            X[f] = train[f].astype(float)
            discrete.append(f in ("pdays_contacted",))
    mi = mutual_info_classif(X, train["target"], discrete_features=np.array(discrete), random_state=0)
    out = pd.DataFrame({"mutual_info": mi}, index=pd.Index(feats, name="feature"))
    out["type"] = ["categorical" if f in CATEGORICAL else "numeric" for f in feats]
    out["group"] = [next(g for g, cols in FEATURE_GROUPS.items() if f in cols) if f != "pdays_contacted"
                    else "previous_campaign" for f in feats]
    aucs = {}
    for f in feats:
        if f not in CATEGORICAL:
            a = roc_auc_score(train["target"], train[f])
            aucs[f] = max(a, 1 - a)  # direction-free
    out["univariate_auc"] = pd.Series(aucs)
    return out.sort_values("mutual_info", ascending=False)


def main(argv: list[str] | None = None) -> int:
    df = add_eda_columns(load_with_timeline())
    train = df[df["split"] == "train"]
    L: list[str] = ["# EDA report (Step 3)", "",
                    "Generated by `uv run bankcall-eda`. Feature statistics use the **training period "
                    f"({SPLIT['train'][0]} to {SPLIT['train'][1]}, n = {len(train):,})** only; "
                    "time/economy sections use all periods. Figures: `reports/figures/eda/`.", ""]

    # Q1 ---------------------------------------------------------------------
    fig_class_balance(df)
    L += ["## Q1. Class balance", "", "![](figures/eda/01_class_balance.png)", "",
          "| subset | calls | subscribed | rate | no : yes |", "|---|---:|---:|---:|---:|"]
    for name, d in [("all", df)] + [(s, df[df["split"] == s]) for s in SPLIT]:
        y = d["target"]
        L.append(f"| {name} | {len(d):,} | {int(y.sum()):,} | {y.mean():.1%} | {(1 - y.mean()) / y.mean():.1f} : 1 |")
    L.append("")

    # Q2 ---------------------------------------------------------------------
    overall = train["target"].mean()
    L += ["## Q2. Which features carry signal?", "",
          "### Signal ranking (training period)", "",
          "Mutual information with the target (higher = more informative on its own) and, for numeric "
          "features, the univariate ROC-AUC (0.5 = no signal; direction ignored).", ""]
    rank = signal_ranking(train)
    L += _md_table(rank[["group", "type", "mutual_info", "univariate_auc"]]) + [""]

    age_t = fig_age(train)
    L += ["### Age", "", "![](figures/eda/02_age.png)", ""] + _md_table(age_t) + [""]

    for col, fig_name, title in [("job", "03_job.png", "Subscription rate by job"),
                                 ("education", "04_education.png", "Subscription rate by education")]:
        t = rate_table(train, col, df)
        _hbar_rates(t, title, overall, fig_name)
        L += [f"### {col.capitalize()}", "", f"![](figures/eda/{fig_name})", ""] + _md_table(t) + [""]

    fig_poutcome(df)
    L += ["### Previous campaign outcome", "", "![](figures/eda/05_poutcome.png)", ""]
    L += _md_table(rate_table(train, "poutcome", df)) + [""]

    L += ["### Other categorical features (training period)", ""]
    for col in ["contact", "default", "housing", "loan", "marital", "day_of_week", "month"]:
        L += [f"**{col}**", ""] + _md_table(rate_table(train, col, df)) + [""]

    # inputs to preprocessing decisions
    pc = train.groupby("pdays_contacted")["target"].agg(n="size", rate="mean")
    pc.index = pc.index.map({0: "never contacted (pdays = 999)", 1: "contacted before"})
    pc.index.name = "pdays"
    dup = df.duplicated(subset=EXPECTED_COLUMNS, keep=False)
    L += ["### Inputs for preprocessing decisions", "", "**pdays**", ""] + _md_table(pc) + [
        "", f"- among previously contacted customers, median days since last contact: "
            f"{train['days_since_prev'].median():.0f}",
        f"- `previous > 0` but `pdays == 999`: {int(((df['previous'] > 0) & (df['pdays'] == 999)).sum()):,} rows "
        "(contacted in an earlier campaign but no day count recorded) — `previous`/`poutcome` and "
        "`pdays` are not redundant.", "",
        f"**duplicates**: {int(dup.sum())} rows are involved in exact duplicates (21 original columns); "
        f"periods: {sorted(df.loc[dup, 'period'].unique())}", ""]
    L += ["**Leakage reminder**: `duration` has univariate AUC "
          f"{max(roc_auc_score(train['target'], train['duration']), 0.5):.3f} on the training period — "
          "far above any pre-call feature — and is excluded from all models.", ""]

    corr = fig_corr(train)
    econ = FEATURE_GROUPS["economic"]
    L += ["### Correlation between numeric features", "", "![](figures/eda/07_correlation.png)", "",
          "Correlation with the target (training period):", ""]
    L += [f"- {c}: {corr.loc[c, 'target']:+.3f}" for c in NUMERIC]
    sub = corr.loc[econ, econ].where(~np.eye(len(econ), dtype=bool))
    L += ["", f"- economic columns are strongly collinear: smallest |r| among the five = "
              f"{sub.abs().min().min():.2f}, largest = {sub.abs().max().max():.2f}", ""]

    # Q3 ---------------------------------------------------------------------
    eur = fig_euribor(df)
    fig_time(df)
    by_year = df.groupby("year").agg(calls=("target", "size"), rate=("target", "mean"),
                                     euribor=("euribor3m", "mean"),
                                     cellular_share=("contact", lambda s: (s == "cellular").mean()),
                                     prev_contacted_share=("pdays_contacted", "mean"),
                                     prev_success_share=("poutcome", lambda s: (s == "success").mean()))
    L += ["## Q3. Does behaviour change with the economic environment / over time?", "",
          "![](figures/eda/06_euribor.png)", "", "![](figures/eda/08_time_trend.png)", "",
          "Subscription rate by Euribor level (all periods):", ""]
    eur_t = eur[["n", "rate"]].copy()
    eur_t.index = [f"{iv.left:.2f}-{iv.right:.2f}" for iv in eur.index]
    eur_t.index.name = "euribor3m"
    L += _md_table(eur_t) + ["", "Who was called changes together with the economy (all periods):", ""]
    yt = by_year.copy()
    L += ["| year | calls | rate | mean euribor3m | cellular share | previously contacted | previous success |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for yr, r in yt.iterrows():
        L.append(f"| {yr} | {int(r.calls):,} | {r.rate:.1%} | {r.euribor:.2f} | {r.cellular_share:.1%} "
                 f"| {r.prev_contacted_share:.1%} | {r.prev_success_share:.1%} |")
    L.append("")

    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "eda.md").write_text("\n".join(L))
    print("\n".join(L))
    print(f"\nWrote {REPORTS / 'eda.md'} and {len(list(OUT.glob('*.png')))} figures in {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
