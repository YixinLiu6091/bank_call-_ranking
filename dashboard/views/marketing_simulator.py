"""Page 4 — Marketing Budget Simulator."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from dashboard import simulator as sim
from dashboard.components import header, kpi_row, notice, section
from dashboard.data_loader import result, holdout_size
from dashboard.theme import (
    FS_HELP,
    FEATURE_SETS,
    MODEL_COLORS,
    MODEL_NAMES,
    MODELS,
    MUTED,
    NAVY,
    fmt_eur,
    fmt_pct,
    style,
)

DISCLAIMER = ("This simulator uses historical ranking performance and hypothetical economic assumptions. "
              "It does not estimate the causal effect of marketing calls or guarantee future profits.")


def render() -> None:
    header("Marketing Budget Simulator",
           "How many subscribers would each ranking have reached on the 2010 test months for a given calling budget?")
    notice(f"<b>{DISCLAIMER}</b>", "warn")

    curves = result("eval_curves.csv")
    n_test, total_pos = holdout_size(result("eval_unified.csv"))
    d = sim.DEFAULTS

    with st.container(border=True):
        c1, c2, c3, c4, c5 = st.columns([1.3, 1.6, 2.2, 1.2, 1.2], gap="small")
        with c1:
            model = st.selectbox("Model", MODELS, index=MODELS.index(d["model"]), format_func=MODEL_NAMES.get)
        with c2:
            fs = st.selectbox("Feature set", FEATURE_SETS, index=FEATURE_SETS.index(d["feature_set"]),
                              help=FS_HELP)
        with c3:
            budget = st.slider("Monthly calling budget (%)", 1, 100, d["budget"],
                               help="Each month the top ceil(budget × customers of the month) ranked customers are "
                                    "called. Random ranking uses exactly the same calls per month.")
        with c4:
            value = st.number_input("Value / subscriber (€)", min_value=0.0, max_value=100000.0,
                                    value=d["value"], step=10.0, help="Assumed net contribution of one subscription.")
        with c5:
            cost = st.number_input("Cost / call (€)", min_value=0.0, max_value=10000.0, value=d["cost"],
                                   step=1.0, help="Assumed cost of one call (agent time, overhead).")

    o = sim.simulate(curves, model, fs, budget, value, cost, n_test, total_pos)
    r = sim.simulate(curves, "random", fs, budget, value, cost, n_test, total_pos)
    lr = sim.simulate(curves, "logreg", fs, budget, value, cost, n_test, total_pos)

    st.markdown(f"#### {MODEL_NAMES[model]} · {fs} · {budget}% monthly budget")
    kpi_row([
        dict(label="Number of calls", value=f"{o.calls:,}", note=f"of {n_test:,} test customers ({fmt_pct(o.calls / n_test)})"),
        dict(label="Expected subscribers identified", value=f"{o.subscribers:,.1f}".rstrip("0").rstrip("."),
             note=f"random ranking: {r.subscribers:,.1f}", accent=True),
        dict(label="Precision@K", value=fmt_pct(o.precision), note="subscribers ÷ calls"),
    ])
    st.write("")
    kpi_row([
        dict(label="Lift@K", value=f"{o.lift:.2f}×", note="vs random calling in the same months"),
        dict(label="Subscriber coverage", value=fmt_pct(o.coverage),
             note=f"share of all {total_pos:,} test subscribers reached"),
        dict(label="Estimated calling cost", value=fmt_eur(o.cost), note=f"{o.calls:,} calls × {fmt_eur(cost, 2)}"),
    ])
    st.write("")
    kpi_row([
        dict(label="Estimated gross value", value=fmt_eur(o.gross),
             note=f"{o.subscribers:,.1f} subscribers × {fmt_eur(value, 2)}"),
        dict(label="Estimated net value", value=fmt_eur(o.net), note="gross value − calling cost", accent=True),
        dict(label="Estimated value vs random ranking", value=("+" if o.net >= r.net else "") + fmt_eur(o.net - r.net),
             note=f"random ranking net value: {fmt_eur(r.net)}"),
    ])
    st.write("")

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        fig = go.Figure()
        for key, out in (("random", r), ("logreg", lr), (model, o)):
            if key == model and model == "logreg":
                continue
            label = MODEL_NAMES[key] + (" (selected)" if key == model else "")
            fig.add_bar(x=[label], y=[out.net], marker_color=MODEL_COLORS[key], marker_line=dict(color="white", width=2),
                        text=[fmt_eur(out.net)], textposition="outside", textfont=dict(color=NAVY),
                        customdata=[[out.subscribers, out.calls]], showlegend=False,
                        hovertemplate="<b>%{x}</b><br>Net value: €%{y:,.0f}<br>%{customdata[0]:.1f} subscribers in "
                                      "%{customdata[1]} calls<extra></extra>")
        fig.update_yaxes(title="Estimated net value (€)", rangemode="tozero")
        st.plotly_chart(style(fig, 380, "Selected model vs random ranking and logistic regression", legend=False),
                        width="stretch")
        dlr = o.subscribers - lr.subscribers
        st.caption(f"Same {o.calls} calls for all three. Difference vs logistic regression: {dlr:+.1f} subscribers, "
                   f"{fmt_eur((o.net - lr.net))} net. With the number of calls fixed, cost is identical, so value "
                   "differences equal subscriber differences × value per subscriber.")
    with c2:
        allm = sim.compare_all(curves, fs, budget, value, cost, n_test, total_pos)
        show = allm[allm["model"] != "perfect"]
        fig = go.Figure(go.Bar(
            y=[MODEL_NAMES[m] for m in show["model"]], x=show["subscribers"], orientation="h",
            marker_color=[MODEL_COLORS[m] for m in show["model"]], marker_line=dict(color="white", width=2),
            text=[f"{s:.1f}" for s in show["subscribers"]], textposition="outside", textfont=dict(color=NAVY),
            customdata=show[["net", "precision"]].assign(precision=show["precision"] * 100),
            hovertemplate="<b>%{y}</b><br>%{x:.1f} subscribers<br>Precision: %{customdata[1]:.1f}%<br>"
                          "Net value: €%{customdata[0]:,.0f}<extra></extra>"))
        per = allm[allm["model"] == "perfect"].iloc[0]
        fig.add_vline(x=per["subscribers"], line=dict(color=MUTED, dash="dot"),
                      annotation_text=f"perfect ranking {per['subscribers']:.0f}", annotation_position="bottom left")
        fig.update_xaxes(title="Expected subscribers identified", rangemode="tozero")
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(style(fig, 380, f"All models under the same budget ({o.calls} calls)", legend=False),
                        width="stretch")

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        fig = go.Figure()
        for m in ["random", *MODELS]:
            sw = sim.sweep(curves, m, fs, value, cost, n_test, total_pos)
            fig.add_scatter(x=sw["budget"], y=sw["net"], name=MODEL_NAMES[m], mode="lines",
                            line=dict(color=MODEL_COLORS[m], width=3 if m == model else 1.6,
                                      dash="dash" if m == "random" else "solid"),
                            customdata=sw[["calls", "subscribers"]],
                            hovertemplate=f"<b>{MODEL_NAMES[m]}</b><br>Budget %{{x}}%: €%{{y:,.0f}}<br>"
                                          "%{customdata[1]:.1f} subscribers in %{customdata[0]} calls<extra></extra>")
        fig.add_vline(x=budget, line=dict(color=NAVY, width=1, dash="dot"))
        fig.add_hline(y=0, line=dict(color=MUTED, width=1))
        fig.update_xaxes(title="Monthly calling budget (%)", range=[0, 100])
        fig.update_yaxes(title="Estimated net value (€)")
        st.plotly_chart(style(fig, 400, "Net value vs marketing budget"), width="stretch")
    with c2:
        fig = go.Figure()
        for m in ["random", model, "perfect"]:
            sw = sim.sweep(curves, m, fs, value, cost, n_test, total_pos)
            fig.add_scatter(x=sw["coverage"] * 100, y=sw["precision"] * 100, name=MODEL_NAMES[m], mode="lines",
                            line=dict(color=MODEL_COLORS[m] if m != "perfect" else "#94A3B8", width=2.4,
                                      dash="dash" if m == "random" else ("dot" if m == "perfect" else "solid")),
                            customdata=sw[["budget", "calls"]],
                            hovertemplate=f"<b>{MODEL_NAMES[m]}</b><br>Coverage %{{x:.1f}}% · Precision %{{y:.1f}}%"
                                          "<br>Budget %{customdata[0]}% (%{customdata[1]} calls)<extra></extra>")
        fig.add_scatter(x=[o.coverage * 100], y=[o.precision * 100], mode="markers", name="Selected budget",
                        marker=dict(size=13, color=MODEL_COLORS[model], line=dict(color=NAVY, width=2)),
                        hovertemplate=f"<b>Selected: {budget}%</b><br>Coverage %{{x:.1f}}% · Precision %{{y:.1f}}%"
                                      "<extra></extra>")
        fig.update_xaxes(title="Subscriber coverage (% of all test subscribers)", range=[0, 101])
        fig.update_yaxes(title="Precision (%)", range=[40, 101])
        st.plotly_chart(style(fig, 400, "Precision vs subscriber coverage"), width="stretch")

    section("All models under the same budget")
    t = allm.copy()
    t["Model"] = t["model"].map(MODEL_NAMES)
    t = t.assign(**{"Precision (%)": t["precision"] * 100, "Coverage (%)": t["coverage"] * 100})
    t = t.rename(columns={"calls": "Calls", "subscribers": "Subscribers", "lift": "Lift", "cost": "Calling cost (€)",
                          "gross": "Gross value (€)", "net": "Net value (€)", "net_vs_random": "Net vs random (€)"})
    t = t[["Model", "Calls", "Subscribers", "Precision (%)", "Lift", "Coverage (%)", "Calling cost (€)",
           "Gross value (€)", "Net value (€)", "Net vs random (€)"]]
    eur = st.column_config.NumberColumn(format="€%,.0f")
    st.dataframe(t, hide_index=True, width="stretch", column_config={
        "Subscribers": st.column_config.NumberColumn(format="%.1f"),
        "Precision (%)": st.column_config.NumberColumn(format="%.1f"),
        "Coverage (%)": st.column_config.NumberColumn(format="%.1f"),
        "Lift": st.column_config.NumberColumn(format="%.2f"),
        "Calling cost (€)": eur, "Gross value (€)": eur, "Net value (€)": eur, "Net vs random (€)": eur})
    st.download_button("Download scenario (CSV)", t.to_csv(index=False).encode(),
                       f"simulation_{fs}_{budget}pct.csv", "text/csv")
    st.caption("Source: reports/results/eval_curves.csv (expected hits per monthly budget, ties counted as expected "
               "values; random ranking uses the same per-month rounding). Value and cost are user assumptions; "
               "the dataset contains no costs or margins.")
