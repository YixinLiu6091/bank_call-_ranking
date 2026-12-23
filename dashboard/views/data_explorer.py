"""Page 2 — Data Explorer."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.components import card, header, kpi_row, notice, section
from dashboard.data_loader import dash, marginals_from_rows, raw_available, raw_rows
from dashboard.theme import BLUE, MUTED, NAVY, SPLIT_COLORS, SPLIT_NAMES, TEAL, fmt_pct, style

EDU_ORDER = ["illiterate", "basic.4y", "basic.6y", "basic.9y", "high.school", "professional.course",
             "university.degree", "unknown"]
POUT_ORDER = ["nonexistent", "failure", "success"]


def _rate(g: pd.DataFrame) -> pd.DataFrame:
    g = g.groupby("value", as_index=False)[["calls", "subscribers"]].sum()
    g["rate"] = g["subscribers"] / g["calls"]
    return g


def _rate_bars(g: pd.DataFrame, title: str, order: list[str] | None = None, horizontal: bool = True,
               height: int = 380) -> go.Figure:
    g = _rate(g)
    if order:
        g["o"] = g["value"].map({v: i for i, v in enumerate(order)}).fillna(len(order))
        g = g.sort_values("o", ascending=not horizontal)
    else:
        g = g.sort_values("rate")
    fig = go.Figure(go.Bar(
        x=g["rate"] * 100 if horizontal else g["value"], y=g["value"] if horizontal else g["rate"] * 100,
        orientation="h" if horizontal else "v", marker_color=BLUE, marker_line=dict(color="white", width=2),
        customdata=g[["calls", "subscribers"]],
        hovertemplate="<b>%{" + ("y" if horizontal else "x") + "}</b><br>Subscription rate: %{"
                      + ("x" if horizontal else "y") + ":.1f}%<br>%{customdata[1]:,} of %{customdata[0]:,} calls"
                      "<extra></extra>"))
    if horizontal:
        fig.update_xaxes(title="Subscription rate (%)", rangemode="tozero")
    else:
        fig.update_yaxes(title="Subscription rate (%)", rangemode="tozero")
    return style(fig, height=height, title=title, legend=False)


def render() -> None:
    header("Data Explorer", "UCI Bank Marketing (bank-additional-full), May 2008 – November 2010.")

    full = raw_available()
    marg = dash("explorer_marginals.csv")
    periods = sorted(marg["period"].unique())

    with st.container(border=True):
        c1, c2, c3, c4, c5 = st.columns([2.2, 1.4, 1.6, 1.6, 1.4], gap="small")
        with c1:
            lo, hi = st.select_slider("Date range", options=periods, value=(periods[0], periods[-1]),
                                      help="Calendar months reconstructed from the row order.")
        with c2:
            splits = st.pills("Dataset split", ["train", "val", "test"], default=["train", "val", "test"],
                              selection_mode="multi", format_func=SPLIT_NAMES.get) or []
        jobs_all = sorted(marg.loc[marg["dimension"] == "job", "value"].unique())
        edu_all = [e for e in EDU_ORDER if e in set(marg.loc[marg["dimension"] == "education", "value"])]
        with c3:
            jobs = st.multiselect("Job", jobs_all, default=[], placeholder="All jobs", disabled=not full)
        with c4:
            edus = st.multiselect("Education", edu_all, default=[], placeholder="All levels", disabled=not full)
        with c5:
            ages = st.slider("Age range", 17, 98, (17, 98), disabled=not full)
    if not full:
        notice("Running from the committed one-way aggregates (no customer-level rows are stored in the repository). "
               "Date range and split filters apply; to enable the Job, Education and Age filters, download the "
               "public UCI file locally with <code>uv run bankcall-download</code> and reload the page.", "warn")

    if full:
        rows = raw_rows()
        r = rows[(rows["period"] >= lo) & (rows["period"] <= hi) & rows["split"].isin(splits)]
        if jobs:
            r = r[r["job"].isin(jobs)]
        if edus:
            r = r[r["education"].isin(edus)]
        r = r[(r["age"] >= ages[0]) & (r["age"] <= ages[1])]
        m = marginals_from_rows(r)
    else:
        m = marg[(marg["period"] >= lo) & (marg["period"] <= hi) & marg["split"].isin(splits)]

    allc = m[m["dimension"] == "all"]
    if allc.empty:
        st.warning("No calls match the current filters.")
        return
    n, pos = int(allc["calls"].sum()), int(allc["subscribers"].sum())
    kpi_row([
        dict(label="Calls in selection", value=f"{n:,}", note=f"{lo} to {hi}"),
        dict(label="Subscribers", value=f"{pos:,}", note="target y = yes"),
        dict(label="Subscription rate", value=fmt_pct(pos / n), note="subscribers ÷ calls", accent=True),
        dict(label="Months covered", value=f"{allc['period'].nunique()}", note="months with calls"),
    ])
    st.write("")

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        fig = go.Figure(go.Bar(x=["No", "Yes"], y=[n - pos, pos], marker_color=[MUTED, TEAL],
                               marker_line=dict(color="white", width=2), text=[fmt_pct(1 - pos / n), fmt_pct(pos / n)],
                               textposition="outside", textfont=dict(color=NAVY),
                               hovertemplate="<b>Subscribed: %{x}</b><br>%{y:,} calls<extra></extra>"))
        fig.update_yaxes(title="Calls")
        st.plotly_chart(style(fig, 360, "Subscription distribution", legend=False), width="stretch")
    with c2:
        a = _rate(m[m["dimension"] == "age_band"])
        a["band"] = a["value"].astype(int)
        a = a.sort_values("band")
        a["label"] = a["band"].astype(str) + "–" + (a["band"] + 4).astype(str)
        fig = go.Figure()
        fig.add_bar(x=a["label"], y=a["calls"] - a["subscribers"], name="Not subscribed", marker_color="#CBD5E1",
                    marker_line=dict(color="white", width=1),
                    hovertemplate="<b>Age %{x}</b><br>Not subscribed: %{y:,}<extra></extra>")
        fig.add_bar(x=a["label"], y=a["subscribers"], name="Subscribed", marker_color=TEAL,
                    marker_line=dict(color="white", width=1), customdata=a["rate"] * 100,
                    hovertemplate="<b>Age %{x}</b><br>Subscribed: %{y:,}<br>Rate: %{customdata:.1f}%<extra></extra>")
        fig.update_layout(barmode="stack")
        fig.update_xaxes(title="Age band (years)")
        fig.update_yaxes(title="Calls")
        st.plotly_chart(style(fig, 360, "Customer age distribution"), width="stretch")

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        st.plotly_chart(_rate_bars(m[m["dimension"] == "job"], "Subscription rate by job", height=420),
                        width="stretch")
    with c2:
        st.plotly_chart(_rate_bars(m[m["dimension"] == "education"], "Subscription rate by education",
                                   order=EDU_ORDER, height=420), width="stretch")

    # monthly volume and rate: two charts on one shared x-axis (no dual y-axis)
    mon = allc.groupby(["period", "split"], as_index=False)[["calls", "subscribers"]].sum().sort_values("period")
    mon["rate"] = mon["subscribers"] / mon["calls"]
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        fig = go.Figure()
        for sp in ["train", "val", "test"]:
            e = mon[mon["split"] == sp]
            fig.add_scatter(x=e["period"], y=e["rate"] * 100, name=SPLIT_NAMES[sp], mode="lines+markers",
                            line=dict(color=SPLIT_COLORS[sp], width=2), marker=dict(size=7),
                            customdata=e[["calls", "subscribers"]],
                            hovertemplate="<b>%{x}</b><br>Rate: %{y:.1f}%<br>%{customdata[1]:,} of "
                                          "%{customdata[0]:,} calls<extra></extra>")
        fig.update_xaxes(title="Month", type="category")
        fig.update_yaxes(title="Subscription rate (%)", rangemode="tozero")
        st.plotly_chart(style(fig, 380, "Monthly subscription rate"), width="stretch")
    with c2:
        fig = go.Figure()
        for sp in ["train", "val", "test"]:
            e = mon[mon["split"] == sp]
            fig.add_bar(x=e["period"], y=e["calls"], name=SPLIT_NAMES[sp], marker_color=SPLIT_COLORS[sp],
                        marker_line=dict(color="white", width=1),
                        hovertemplate="<b>%{x}</b><br>%{y:,} calls<extra></extra>")
        fig.update_xaxes(title="Month", type="category")
        fig.update_yaxes(title="Calls")
        st.plotly_chart(style(fig, 380, "Monthly call volume (time distribution of the data)"),
                        width="stretch")

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        p = m[m["dimension"] == "poutcome"].groupby(["split", "value"], as_index=False)[["calls", "subscribers"]].sum()
        p["rate"] = p["subscribers"] / p["calls"]
        fig = go.Figure()
        for sp in ["train", "val", "test"]:
            e = p[p["split"] == sp].set_index("value").reindex(POUT_ORDER).dropna().reset_index()
            fig.add_bar(x=e["value"], y=e["rate"] * 100, name=SPLIT_NAMES[sp], marker_color=SPLIT_COLORS[sp],
                        marker_line=dict(color="white", width=2), customdata=e[["calls", "subscribers"]],
                        hovertemplate=f"<b>{SPLIT_NAMES[sp]}</b> · %{{x}}<br>Rate: %{{y:.1f}}%<br>"
                                      "%{customdata[1]:,} of %{customdata[0]:,} calls<extra></extra>")
        fig.update_layout(barmode="group")
        fig.update_xaxes(title="Outcome of the previous campaign")
        fig.update_yaxes(title="Subscription rate (%)", rangemode="tozero")
        st.plotly_chart(style(fig, 380, "Previous campaign outcome"), width="stretch")
    with c2:
        s = allc.groupby("split", as_index=False)[["calls", "subscribers"]].sum()
        s["rate"] = s["subscribers"] / s["calls"]
        s = s.set_index("split").reindex([x for x in ["train", "val", "test"] if x in set(s["split"])]).reset_index()
        fig = go.Figure(go.Bar(x=[SPLIT_NAMES[x] for x in s["split"]], y=s["calls"],
                               marker_color=[SPLIT_COLORS[x] for x in s["split"]],
                               marker_line=dict(color="white", width=2),
                               text=[f"{c:,} calls · {fmt_pct(r)}" for c, r in zip(s["calls"], s["rate"])],
                               textposition="outside", textfont=dict(color=NAVY), customdata=s["rate"] * 100,
                               hovertemplate="<b>%{x}</b><br>%{y:,} calls<br>Subscription rate: "
                                             "%{customdata:.1f}%<extra></extra>"))
        fig.update_yaxes(title="Calls", rangemode="tozero")
        st.plotly_chart(style(fig, 380, "Train / validation / test distribution", legend=False),
                        width="stretch")

    split_tab = dash("split_summary.csv")
    tr = split_tab.set_index("split")
    section("Methodology notes")
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        card("Chronological data splitting",
             f"<p>Models are trained on earlier months and evaluated on later ones, as a bank would use them: "
             f"train {tr.loc['train', 'first_month']}–{tr.loc['train', 'last_month']} "
             f"({int(tr.loc['train', 'calls']):,} calls), validation {tr.loc['val', 'first_month']}–"
             f"{tr.loc['val', 'last_month']} ({int(tr.loc['val', 'calls']):,}), test "
             f"{tr.loc['test', 'first_month']}–{tr.loc['test', 'last_month']} ({int(tr.loc['test', 'calls']):,}). "
             "Preprocessing statistics are fitted on the training months only.</p>")
    with c2:
        card("Pre-call feature availability",
             "<p>Inputs are customer attributes (age, job, marital status, education, credit default, housing and "
             "personal loans), campaign details (contact type, number of contacts, month, weekday) and previous-"
             "campaign history (pdays, previous, poutcome). Macro-economic columns are used only in feature sets "
             "B, C and D.</p>")
    st.write("")
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        card("Duration leakage prevention",
             "<p><code>duration</code> (length of the call) is known only after the call has ended and strongly "
             "reveals the outcome. It is never used as a model input; the preprocessor refuses it.</p>")
    with c2:
        card("Distribution shift",
             f"<p>The subscription rate rises from {fmt_pct(tr.loc['train', 'base_rate'])} in the training months to "
             f"{fmt_pct(tr.loc['val', 'base_rate'])} (validation) and {fmt_pct(tr.loc['test', 'base_rate'])} (test), "
             "while monthly call volume falls sharply. Rankings are therefore evaluated within each month, and "
             "absolute probabilities from the training period should not be read as calibrated for later months.</p>")
