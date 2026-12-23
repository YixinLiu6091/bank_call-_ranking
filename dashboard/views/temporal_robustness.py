"""Page 6 — Temporal Robustness."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from dashboard import charts
from dashboard.components import header, notice, section
from dashboard.data_loader import dash, result, rolling
from dashboard.theme import (
    FS_HELP,
    FEATURE_SETS,
    MODEL_COLORS,
    MODEL_NAMES,
    MODELS,
    MUTED,
    NAVY,
    SEQUENTIAL,
    TEAL,
    style,
)

ROLL_METRICS = {"monthly_lift": ("Monthly Lift@10%", 1.0, ".2f", "×"),
                "monthly_precision": ("Monthly Precision@10% (%)", 100.0, ".1f", "%"),
                "ap": ("Average Precision", 1.0, ".3f", "")}


def _rolling_chart(d, metric: str, title: str, height: int = 380) -> go.Figure:
    label, s, fmt, unit = ROLL_METRICS[metric]
    fig = go.Figure()
    for m in MODELS:
        e = d[d["model"] == m].sort_values("block")
        fig.add_bar(x=e["block"], y=e[metric] * s, name=MODEL_NAMES[m], marker_color=MODEL_COLORS[m],
                    marker_line=dict(color="white", width=2), customdata=e[["n", "base_rate"]].assign(
                        base_rate=e["base_rate"] * 100),
                    hovertemplate=f"<b>{MODEL_NAMES[m]}</b> · %{{x}}<br>{label}: %{{y:{fmt}}}{unit if unit == '%' else ''}"
                                  "<br>%{customdata[0]:,} calls · base rate %{customdata[1]:.1f}%<extra></extra>")
    if metric == "monthly_lift":
        charts.reference_line(fig, 1.0, "Random ranking (1.0×)")
    fig.update_layout(barmode="group", bargap=0.25)
    fig.update_yaxes(title=label, rangemode="tozero")
    fig.update_xaxes(title="Evaluation block (months)", type="category")
    return style(fig, height, title)


def render() -> None:
    header("Temporal Robustness", "How rankings behave month by month and when models are refitted over time.")
    mp = dash("monthly_precision.csv")
    roll = rolling()
    seeds = result("ablation_seeds.csv")
    abl = result("ablation_feature_sets.csv")

    with st.container(border=True):
        c1, c2, c3 = st.columns([2.2, 1.8, 1.4], gap="small")
        with c1:
            models = st.pills("Models", MODELS, default=MODELS, selection_mode="multi",
                              format_func=MODEL_NAMES.get) or []
        with c2:
            fs = st.selectbox("Feature set", FEATURE_SETS, help=FS_HELP)
        with c3:
            metric = st.selectbox("Evaluation metric", ["precision", "lift"],
                                  format_func=lambda m: "Precision@10%" if m == "precision" else "Lift@10%")
    if not models:
        st.info("Select at least one model.")
        return

    section("Test months (2010): frozen models, one score per month")
    st.plotly_chart(charts.monthly_lines(mp, fs, models, metric,
                                         title=f"Monthly {'Precision' if metric == 'precision' else 'Lift'}@10% by "
                                               f"model — {fs}"), width="stretch")

    d = mp[(mp["feature_set"] == fs) & mp["model"].isin(models)]
    c1, c2 = st.columns([1, 1.25], gap="medium")
    with c1:
        b = mp[mp["feature_set"] == fs].drop_duplicates("period").sort_values("period")
        fig = go.Figure(go.Bar(x=b["period"], y=b["base_rate"] * 100, marker_color=NAVY,
                               marker_line=dict(color="white", width=2), customdata=b[["n", "k"]],
                               text=[f"{v * 100:.0f}%" for v in b["base_rate"]], textposition="outside",
                               hovertemplate="<b>%{x}</b><br>Subscription rate: %{y:.1f}%<br>%{customdata[0]} customers"
                                             " · %{customdata[1]} calls at 10%<extra></extra>"))
        fig.update_xaxes(type="category", title="Test month")
        fig.update_yaxes(title="Subscription rate (%) = random-ranking precision", range=[0, 100])
        st.plotly_chart(style(fig, 380, "Monthly subscription rate (random baseline)", legend=False),
                        width="stretch")
    with c2:
        val = "precision" if metric == "precision" else "lift"
        piv = d.pivot(index="model", columns="period", values=val).reindex([m for m in MODELS if m in models])
        s = 100 if metric == "precision" else 1
        best = piv.max(axis=0)
        text = [[(f"<b>{v * s:.0f}</b>" if np.isclose(v, best[c]) else f"{v * s:.0f}") if metric == "precision"
                 else (f"<b>{v:.2f}</b>" if np.isclose(v, best[c]) else f"{v:.2f}") for c, v in row.items()]
                for _, row in piv.iterrows()]
        fig = go.Figure(go.Heatmap(z=piv.to_numpy() * s, x=list(piv.columns), y=[MODEL_NAMES[m] for m in piv.index],
                                   colorscale=SEQUENTIAL, text=text, texttemplate="%{text}", textfont=dict(size=13), xgap=2, ygap=2,
                                   colorbar=dict(thickness=12),
                                   hovertemplate="<b>%{y}</b> · %{x}: %{z:.2f}<extra></extra>"))
        fig.update_yaxes(autorange="reversed", showgrid=False)
        fig.update_xaxes(type="category", showgrid=False)
        st.plotly_chart(style(fig, 380, "Best model per month (bold = highest; ties shared)", legend=False),
                        width="stretch")
    wins = {m: int(sum(np.isclose(piv.loc[m, c], best[c]) for c in piv.columns)) for m in piv.index}
    st.caption("Months in which each model has the highest value (ties counted for every tied model): "
               + " · ".join(f"{MODEL_NAMES[m]} {w}" for m, w in wins.items())
               + f". Each month has only {int(b['k'].min())}–{int(b['k'].max())} calls at a 10% budget, so monthly "
                 "winners change easily.")

    section("Rolling-origin evaluation (models refitted on all earlier months)")
    avail = [f for f in FEATURE_SETS if f in set(roll["feature_set"])]
    c1, c2 = st.columns([1.6, 1.4], gap="small")
    with c1:
        rfs = st.selectbox("Feature set (rolling origin)", avail, index=avail.index(fs) if fs in avail else 0,
                           help="Rolling-origin runs exist for A_base, A_no_month, C_uci_macro and D_macro_only.  \n"
                                + FS_HELP)
    with c2:
        rmetric = st.selectbox("Rolling metric", list(ROLL_METRICS), format_func=lambda k: ROLL_METRICS[k][0])
    r = roll[(roll["feature_set"] == rfs) & roll["model"].isin(models)]
    dev, oos = r[~r["out_of_sample"]], r[r["out_of_sample"]]
    notice("<b>Development-period diagnostics (2009)</b> overlap the validation months used to choose "
           "hyper-parameters, so they are <b>not</b> out-of-sample results. Only the three <b>2010 blocks</b> are "
           "out-of-sample tests.", "warn")
    c1, c2 = st.columns([1, 1.4], gap="medium")
    with c1:
        st.plotly_chart(_rolling_chart(dev, rmetric, "Development-period diagnostics (2009, not OOS)"),
                        width="stretch")
    with c2:
        st.plotly_chart(_rolling_chart(oos, rmetric, "Out-of-sample rolling blocks (2010)"), width="stretch")
    lab, sc, fmt, unit = ROLL_METRICS[rmetric]
    mean_oos = oos.groupby("model")[rmetric].mean().reindex([m for m in MODELS if m in models]) * sc
    st.caption("Mean over the three 2010 out-of-sample blocks — "
               + " · ".join(f"{MODEL_NAMES[m]} {v:{fmt}}{unit}" for m, v in mean_oos.items()))

    section("Seed stability of the neural models (3 seeds each)",
            "Test monthly Precision@10% of each seed: dot = seed mean, thick bar = ±1 SD, thin line = min–max, "
            "diamond = ensemble of the 3 seeds (the score reported elsewhere).")
    fig = go.Figure()
    for i, m in enumerate(["mlp", "ft"]):
        e = seeds[seeds["model"] == m].set_index("feature_set").reindex(FEATURE_SETS).reset_index()
        x = [f"{f}" for f in e["feature_set"]]
        off = -0.15 if i == 0 else 0.15
        xs = np.arange(len(x)) + off
        for xi, lo, hi in zip(xs, e["test_min"], e["test_max"]):
            fig.add_scatter(x=[xi, xi], y=[lo * 100, hi * 100], mode="lines", line=dict(color=MODEL_COLORS[m], width=1.5),
                            showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=xs, y=e["test_mean"] * 100, mode="markers", name=f"{MODEL_NAMES[m]} seed mean ± SD",
                        marker=dict(size=10, color=MODEL_COLORS[m]),
                        error_y=dict(type="data", array=e["test_sd"] * 100, color=MODEL_COLORS[m], thickness=5, width=0),
                        customdata=np.stack([e["test_sd"] * 100, e["test_min"] * 100, e["test_max"] * 100,
                                             e["val_mean"] * 100, e["feature_set"]], axis=1),
                        hovertemplate=f"<b>{MODEL_NAMES[m]}</b> · %{{customdata[4]}}<br>Seed mean %{{y:.1f}}% ± "
                                      "%{customdata[0]:.1f}<br>Range %{customdata[1]:.1f}–%{customdata[2]:.1f}%<br>"
                                      "Validation mean %{customdata[3]:.1f}%<extra></extra>")
        fig.add_scatter(x=xs, y=e["test_ensemble"] * 100, mode="markers", name=f"{MODEL_NAMES[m]} ensemble",
                        marker=dict(size=11, symbol="diamond-open", color=MODEL_COLORS[m], line=dict(width=2)),
                        hovertemplate=f"<b>{MODEL_NAMES[m]} ensemble</b><br>%{{y:.1f}}%<extra></extra>")
    fig.update_xaxes(tickvals=list(range(len(FEATURE_SETS))), ticktext=FEATURE_SETS, title="Feature set")
    fig.update_yaxes(title="Test monthly Precision@10% (%)")
    st.plotly_chart(style(fig, 400), width="stretch")

    section("Feature-set ablation (paired bootstrap, Holm-adjusted, exploratory)",
            "Difference between two feature sets for the same model on the same test calls.")
    am = st.radio("Ablation metric", ["monthly_precision", "global_precision"], horizontal=True,
                  format_func=lambda k: "Monthly Precision@10%" if k == "monthly_precision" else "Global Precision@10%")
    a = abl[(abl["metric"] == am) & abl["model"].isin(models)].copy()
    a = a.rename(columns={"model": "m"})
    fig = go.Figure()
    a["label"] = a["m"].map(MODEL_NAMES) + " · " + a["a"] + " − " + a["b"]
    a = a.iloc[::-1]
    for flag, name in ((False, "not significant after Holm"), (True, "significant after Holm (p < 0.05)")):
        e = a[(a["p_holm"] < 0.05) == flag]
        if e.empty:
            continue
        fig.add_scatter(x=e["diff"] * 100, y=e["label"], mode="markers", name=name,
                        marker=dict(size=10, color=TEAL if flag else "white", line=dict(color=TEAL if flag else NAVY, width=2)),
                        error_x=dict(type="data", symmetric=False, array=(e["hi"] - e["diff"]) * 100,
                                     arrayminus=(e["diff"] - e["lo"]) * 100, color="#475569", thickness=1.4, width=0),
                        customdata=np.stack([e["question"], e["p_holm"]], axis=1),
                        hovertemplate="<b>%{y}</b><br>%{customdata[0]}<br>Difference %{x:+.1f} pp · Holm p = "
                                      "%{customdata[1]:.3f}<extra></extra>")
    fig.add_vline(x=0, line=dict(color=MUTED, width=1.5))
    fig.update_xaxes(title="Difference (percentage points)")
    fig.update_yaxes(showgrid=False)
    st.plotly_chart(style(fig, max(320, 30 * len(a) + 100)), width="stretch")
