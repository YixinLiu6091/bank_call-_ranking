"""Plotly figures used by several pages. Every chart has hover text and names models explicitly."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from dashboard.theme import (
    FEATURE_SETS,
    METRICS,
    MODEL_COLORS,
    MODEL_NAMES,
    MODELS,
    MUTED,
    NAVY,
    SEQUENTIAL,
    TEAL,
    style,
)


def reference_line(fig: go.Figure, y: float, name: str) -> None:
    """Dashed horizontal reference, named in the legend (no label drawn over the bars)."""
    fig.add_hline(y=y, line=dict(color=MUTED, dash="dash", width=1.5))
    fig.add_scatter(x=[None], y=[None], mode="lines", name=name, line=dict(color=MUTED, dash="dash", width=1.5),
                    hoverinfo="skip")


def _scale(kind: str) -> float:
    return 100.0 if kind == "pct" else 1.0


def _axis_title(metric: str) -> str:
    label, kind = METRICS[metric]
    return f"{label} (%)" if kind == "pct" else label


def _hover_fmt(kind: str) -> str:
    return ".1f" if kind == "pct" else (".2f" if kind == "x" else ".3f")


def model_bars(unified: pd.DataFrame, metric: str, feature_sets: list[str], ci: bool = True,
               height: int = 400, title: str | None = None) -> go.Figure:
    """Grouped bars: feature sets on x, one bar per model, optional 95% bootstrap interval."""
    label, kind = METRICS[metric]
    s = _scale(kind)
    fmt = _hover_fmt(kind)
    unit = "%" if kind == "pct" else ""
    fig = go.Figure()
    for m in MODELS:
        d = unified[(unified["model"] == m) & unified["feature_set"].isin(feature_sets)].set_index("feature_set")
        d = d.reindex([f for f in feature_sets if f in d.index])
        err = None
        if ci and f"{metric}_lo" in d:
            err = dict(type="data", symmetric=False, array=(d[f"{metric}_hi"] - d[metric]) * s,
                       arrayminus=(d[metric] - d[f"{metric}_lo"]) * s, color="#475569", thickness=1.2, width=3)
        custom = np.stack([d[f"{metric}_lo"] * s, d[f"{metric}_hi"] * s], axis=1) if ci else None
        hover = (f"<b>{MODEL_NAMES[m]}</b><br>%{{x}}<br>{label}: %{{y:{fmt}}}{unit}"
                 + (f"<br>95% CI: %{{customdata[0]:{fmt}}}{unit} – %{{customdata[1]:{fmt}}}{unit}" if ci else "")
                 + "<extra></extra>")
        fig.add_bar(x=d.index, y=d[metric] * s, name=MODEL_NAMES[m], marker_color=MODEL_COLORS[m],
                    marker_line=dict(color="white", width=2), error_y=err, customdata=custom, hovertemplate=hover)
    if metric in ("monthly_precision", "global_precision"):
        base = unified["base_rate"].iloc[0] * 100
        reference_line(fig, base, f"Random ranking ({base:.1f}%)")
    if metric in ("monthly_lift", "global_lift"):
        reference_line(fig, 1.0, "Random ranking (1.0×)")
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.05)
    fig.update_yaxes(title=_axis_title(metric), rangemode="tozero")
    return style(fig, height=height, title=title)


def heatmap(unified: pd.DataFrame, metric: str, height: int = 330) -> go.Figure:
    label, kind = METRICS[metric]
    s = _scale(kind)
    fmt = _hover_fmt(kind)
    unit = "%" if kind == "pct" else ""
    z = unified.pivot(index="model", columns="feature_set", values=metric).reindex(index=MODELS, columns=FEATURE_SETS)
    text = [[f"{v * s:{fmt}}{unit}" for v in row] for row in z.to_numpy()]
    fig = go.Figure(go.Heatmap(
        z=z.to_numpy() * s, x=FEATURE_SETS, y=[MODEL_NAMES[m] for m in MODELS], colorscale=SEQUENTIAL,
        text=text, texttemplate="%{text}", textfont=dict(size=13), xgap=2, ygap=2,
        colorbar=dict(title=dict(text=unit or "", side="right"), thickness=12),
        hovertemplate=f"<b>%{{y}}</b> · %{{x}}<br>{label}: %{{z:{fmt}}}{unit}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False, side="bottom")
    return style(fig, height=height, legend=False)


CURVE_SPEC = {
    "precision": ("Precision@K (%)", 100.0, ".1f", "%"),
    "lift": ("Lift vs random calling", 1.0, ".2f", "×"),
    "gain": ("Subscribers reached (%)", 100.0, ".1f", "%"),
}


def budget_curves(curves: pd.DataFrame, feature_set: str, metric: str, height: int = 380,
                  title: str | None = None, marker_budget: int | None = None) -> go.Figure:
    ylab, s, fmt, unit = CURVE_SPEC[metric]
    fig = go.Figure()
    for m in ["random", *MODELS, "perfect"]:
        fs = "-" if m in ("random", "perfect") else feature_set
        d = curves[(curves["model"] == m) & (curves["feature_set"] == fs)].sort_values("budget")
        if m == "perfect" and metric == "lift":
            continue
        dash = "dash" if m == "random" else ("dot" if m == "perfect" else "solid")
        fig.add_scatter(x=d["budget"] * 100, y=d[metric] * s, name=MODEL_NAMES[m], mode="lines",
                        line=dict(color=MODEL_COLORS[m] if m != "perfect" else "#94A3B8", width=2, dash=dash),
                        hovertemplate=f"<b>{MODEL_NAMES[m]}</b><br>Budget %{{x:.0f}}%<br>{ylab}: "
                                      f"%{{y:{fmt}}}{unit if unit == '%' else ''}<extra></extra>")
    if marker_budget:
        fig.add_vline(x=marker_budget, line=dict(color=NAVY, width=1, dash="dot"))
    fig.update_xaxes(title="Monthly calling budget (% of each month's customers)", range=[0, 100])
    fig.update_yaxes(title=ylab)
    fig.update_layout(hovermode="x unified")
    return style(fig, height=height, title=title)


METRIC_NAMES = {"monthly_precision": "Monthly P@10%", "global_precision": "Global P@10%"}


def forest(paired: pd.DataFrame, height: int | None = None, title: str | None = None) -> go.Figure:
    """Paired-bootstrap differences (A − B, percentage points) with 95% CI; filled = Holm p < 0.05."""
    d = paired.copy()
    d["label"] = (d["feature_set"] + " · " + d["a"].map(MODEL_NAMES) + " − " + d["b"].map(MODEL_NAMES)
                  + " (" + d["metric"].map(METRIC_NAMES).fillna(d["metric"]) + ")")
    d = d.iloc[::-1]
    sig = d["p_holm"] < 0.05
    fig = go.Figure()
    for flag, name in ((False, "not significant after Holm"), (True, "significant after Holm (p < 0.05)")):
        e = d[sig == flag]
        if e.empty:
            continue
        fig.add_scatter(
            x=e["diff"] * 100, y=e["label"], mode="markers", name=name,
            marker=dict(size=10, color=TEAL if flag else "white", line=dict(color=TEAL if flag else NAVY, width=2)),
            error_x=dict(type="data", symmetric=False, array=(e["hi"] - e["diff"]) * 100,
                         arrayminus=(e["diff"] - e["lo"]) * 100, color="#475569", thickness=1.4, width=0),
            customdata=np.stack([e["lo"] * 100, e["hi"] * 100, e["p_value"], e["p_holm"]], axis=1),
            hovertemplate="<b>%{y}</b><br>Difference: %{x:+.1f} pp<br>95% CI: %{customdata[0]:+.1f} to "
                          "%{customdata[1]:+.1f} pp<br>p = %{customdata[2]:.3f} · Holm p = %{customdata[3]:.3f}"
                          "<extra></extra>")
    fig.add_vline(x=0, line=dict(color=MUTED, width=1.5))
    fig.update_xaxes(title="Difference A − B (percentage points)")
    fig.update_yaxes(showgrid=False)
    return style(fig, height=height or max(300, 34 * len(d) + 90), title=title)


def monthly_lines(mp: pd.DataFrame, feature_set: str, models: list[str], metric: str = "precision",
                  height: int = 400, title: str | None = None) -> go.Figure:
    """Precision@10% (or lift) per test month for each model, with the random baseline (= base rate)."""
    d = mp[mp["feature_set"] == feature_set]
    s = 100.0 if metric == "precision" else 1.0
    unit = "%" if metric == "precision" else "×"
    fmt = ".1f" if metric == "precision" else ".2f"
    fig = go.Figure()
    base = d.drop_duplicates("period").sort_values("period")
    if metric == "precision":
        fig.add_scatter(x=base["period"], y=base["base_rate"] * 100, name="Random ranking (monthly base rate)",
                        mode="lines+markers", line=dict(color=MODEL_COLORS["random"], dash="dash", width=2),
                        marker=dict(size=7), customdata=base[["n", "k"]],
                        hovertemplate="<b>Random ranking</b><br>%{x}: %{y:.1f}%<br>%{customdata[0]} customers, "
                                      "%{customdata[1]} calls<extra></extra>")
    else:
        reference_line(fig, 1.0, "Random ranking (1.0×)")
    for m in models:
        e = d[d["model"] == m].sort_values("period")
        fig.add_scatter(x=e["period"], y=e[metric] * s, name=MODEL_NAMES[m], mode="lines+markers",
                        line=dict(color=MODEL_COLORS[m], width=2), marker=dict(size=8, line=dict(color="white", width=2)),
                        customdata=e[["k", "hits"]],
                        hovertemplate=f"<b>{MODEL_NAMES[m]}</b><br>%{{x}}: %{{y:{fmt}}}{unit if metric == 'precision' else '×'}"
                                      "<br>%{customdata[1]:.1f} subscribers in %{customdata[0]} calls<extra></extra>")
    fig.update_yaxes(title="Precision@10% (%)" if metric == "precision" else "Lift@10% (×)")
    fig.update_xaxes(title="Test month", type="category")
    fig.update_layout(hovermode="x unified")
    return style(fig, height=height, title=title)
