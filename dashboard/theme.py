"""Colours, names and Plotly styling shared by every page (one colour per model everywhere)."""

from __future__ import annotations

import plotly.graph_objects as go

NAVY = "#102A43"
BLUE = "#2563EB"
TEAL = "#0F9D8A"
BACKGROUND = "#F4F7FB"
CARD = "#FFFFFF"
TEXT = "#172B4D"
MUTED = "#64748B"
GRID = "#E2E8F0"

MODELS = ["logreg", "gbdt", "mlp", "ft"]
MODEL_NAMES = {
    "logreg": "Logistic Regression",
    "gbdt": "GBDT",
    "mlp": "MLP",
    "ft": "FT-Transformer",
    "random": "Random ranking",
    "perfect": "Perfect ranking",
}
# validated categorical palette (lightness band, chroma floor, CVD and normal-vision separation, contrast);
# legends, axis labels and hover text name every model, so colour is never the only cue
MODEL_COLORS = {
    "logreg": "#257de0",
    "gbdt": "#e8630a",
    "mlp": "#0F9D8A",
    "ft": "#b8429a",
    "random": "#94A3B8",
    "perfect": "#CBD5E1",
}

FEATURE_SETS = ["A_base", "A_no_month", "B_lag1", "C_uci_macro", "D_macro_only"]
PRIMARY_SETS = ["A_base", "A_no_month"]
FEATURE_SET_LABELS = {
    "A_base": "A_base — customer + campaign",
    "A_no_month": "A_no_month — A without month",
    "B_lag1": "B_lag1 — A + lagged external macro",
    "C_uci_macro": "C_uci_macro — A + UCI macro columns",
    "D_macro_only": "D_macro_only — macro columns only",
}

FS_HELP = "  \n".join(FEATURE_SET_LABELS.values())

METRICS = {
    "monthly_precision": ("Monthly Precision@10%", "pct"),
    "monthly_lift": ("Monthly Lift@10%", "x"),
    "global_precision": ("Global Precision@10%", "pct"),
    "global_lift": ("Global Lift@10%", "x"),
    "ap": ("Average Precision", "num"),
}

SPLIT_NAMES = {"train": "Train", "val": "Validation", "test": "Test"}
SPLIT_COLORS = {"train": "#94A3B8", "val": BLUE, "test": NAVY}

SEQUENTIAL = [[0.0, "#EFF6FF"], [0.5, "#6aabf1"], [1.0, "#0e3d7e"]]
DIVERGING = [[0.0, "#e8630a"], [0.5, "#F1F5F9"], [1.0, "#257de0"]]

CSS = f"""
<style>
.stApp {{ background: {BACKGROUND}; }}
.block-container {{ padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1400px; }}
h1, h2, h3, h4 {{ color: {NAVY}; letter-spacing: -0.01em; }}
section[data-testid="stSidebar"] {{ background: {NAVY}; }}
section[data-testid="stSidebar"] * {{ color: #E2E8F0; }}
section[data-testid="stSidebar"] a[aria-current="page"] {{ background: rgba(15,157,138,0.28); border-radius: 6px; }}
.kpi {{ background: {CARD}; border: 1px solid {GRID}; border-radius: 10px; padding: 16px 18px; height: 132px;
        box-shadow: 0 1px 2px rgba(16,42,67,0.05); display: flex; flex-direction: column; justify-content: space-between; }}
.kpi .label {{ color: {MUTED}; font-size: 0.80rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em; }}
.kpi .value {{ color: {NAVY}; font-size: 1.75rem; font-weight: 700; line-height: 1.1; }}
.kpi .note {{ color: {MUTED}; font-size: 0.80rem; line-height: 1.25; }}
.kpi.accent {{ border-top: 4px solid {TEAL}; }}
.card {{ background: {CARD}; border: 1px solid {GRID}; border-radius: 10px; padding: 18px 20px; height: 100%; }}
.card h4 {{ margin: 0 0 6px 0; font-size: 1.0rem; }}
.card p, .card li {{ color: {TEXT}; font-size: 0.92rem; line-height: 1.5; }}
.subtitle {{ color: {MUTED}; font-size: 1.05rem; margin-top: -0.6rem; margin-bottom: 1.2rem; }}
.notice {{ background: #E6F6F3; border-left: 4px solid {TEAL}; padding: 12px 16px; border-radius: 6px;
           color: {TEXT}; font-size: 0.93rem; margin: 0.4rem 0 1rem 0; }}
.warning-note {{ background: #FFF7ED; border-left: 4px solid #e8630a; padding: 12px 16px; border-radius: 6px;
                 color: {TEXT}; font-size: 0.93rem; margin: 0.4rem 0 1rem 0; }}
.steps {{ display: flex; gap: 8px; flex-wrap: wrap; }}
.step {{ background: {CARD}; border: 1px solid {GRID}; border-radius: 8px; padding: 8px 12px; font-size: 0.85rem;
         color: {TEXT}; }}
.step b {{ color: {TEAL}; margin-right: 4px; }}
.tag {{ display: inline-block; font-size: 0.72rem; font-weight: 700; padding: 2px 8px; border-radius: 10px;
        margin-left: 6px; vertical-align: middle; }}
.tag.primary {{ background: #DBEAFE; color: #1E3A8A; }}
.tag.exploratory {{ background: #F1F5F9; color: {MUTED}; }}
</style>
"""


def style(fig: go.Figure, height: int = 380, title: str | None = None, legend: bool = True) -> go.Figure:
    """Common Plotly layout: white plot area, recessive grid, readable text, hover on."""
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=10, r=10, t=12, b=10),
        font=dict(family="Inter, Segoe UI, Helvetica, Arial, sans-serif", size=13, color=TEXT),
        title=dict(text=title, x=0, xanchor="left", xref="paper", y=1, yanchor="bottom", yref="paper",
                   pad=dict(b=14), automargin=True, font=dict(size=15, color=NAVY)) if title else None,
        paper_bgcolor=CARD,
        plot_bgcolor=CARD,
        hoverlabel=dict(bgcolor="white", bordercolor=GRID, font=dict(color=TEXT, size=12)),
        showlegend=legend,
        # legend at the bottom of the figure (container coordinates) so it never collides with the title
        legend=dict(orientation="h", yref="container", yanchor="bottom", y=0.01, xanchor="left", x=0.0,
                    title=None, font=dict(size=12)),
    )
    fig.update_xaxes(gridcolor=GRID, linecolor=GRID, zeroline=False, title_font=dict(size=12, color=MUTED))
    fig.update_yaxes(gridcolor=GRID, linecolor=GRID, zeroline=False, title_font=dict(size=12, color=MUTED))
    return fig


def fmt_pct(x: float, digits: int = 1) -> str:
    return f"{x * 100:.{digits}f}%"


def fmt_eur(x: float, digits: int = 0) -> str:
    sign = "−" if x < 0 else ""
    return f"{sign}€{abs(x):,.{digits}f}"


def fmt_metric(value: float, kind: str) -> str:
    if kind == "pct":
        return fmt_pct(value)
    if kind == "x":
        return f"{value:.2f}×"
    return f"{value:.3f}"
