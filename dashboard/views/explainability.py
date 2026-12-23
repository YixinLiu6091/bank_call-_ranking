"""Page 5 — Model Explainability."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from dashboard.components import card, header, notice, section
from dashboard.data_loader import result
from dashboard.theme import DIVERGING, MODEL_COLORS, MODEL_NAMES, MODELS, NAVY, style

GROUPS = {
    "Previous campaign contact history": ["pdays", "previous", "poutcome"],
    "Customer characteristics": ["age", "job", "marital", "education", "default", "housing", "loan"],
    "Campaign information": ["contact", "campaign", "month", "day_of_week"],
}
CMP = {
    "drop_monthly_precision": ("Monthly P@10% drop (within-month shuffle)", "pp"),
    "drop_ap": ("AP drop ×100 (within-month shuffle)", "×100"),
    "drop_global_precision_across": ("Global P@10% drop (across-month shuffle)", "pp"),
}
GROUP_OF = {f: g for g, fs in GROUPS.items() for f in fs}
LABELS = {"pdays": "pdays (days since previous contact / never contacted)", "previous": "previous (number of contacts)",
          "poutcome": "poutcome (previous outcome)", "campaign": "campaign (contacts this campaign)",
          "day_of_week": "day_of_week", "default": "default (credit in default)"}


def _coef_bars(c, positive: bool, top: int):
    d = c.sort_values("coefficient", ascending=not positive).head(top).iloc[::-1]
    fig = go.Figure(go.Bar(
        x=d["coefficient"], y=d["feature"], orientation="h",
        marker_color=MODEL_COLORS["logreg"] if positive else "#e8630a", marker_line=dict(color="white", width=2),
        hovertemplate="<b>%{y}</b><br>Coefficient: %{x:+.3f}<extra></extra>"))
    fig.update_xaxes(title="Coefficient (log-odds, standardised numeric inputs)")
    return style(fig, max(300, 26 * top + 90),
                 f"Top {'positive' if positive else 'negative'} logistic regression coefficients", legend=False)


def render() -> None:
    header("Model Explainability", "Which inputs do the frozen A_base models rely on when ranking the 2010 test months?")
    notice("<b>Feature importance represents predictive association, not causal influence.</b> All analyses on this "
           "page use the frozen models on feature set A_base and cannot be generalised directly to other feature sets.")

    coef = result("interpret_logreg_coefficients.csv")
    perm = result("interpret_permutation.csv")

    with st.container(border=True):
        c1, c2 = st.columns([1.5, 2], gap="medium")
        with c1:
            model = st.selectbox("Model", MODELS, index=MODELS.index("mlp"), format_func=MODEL_NAMES.get)
        with c2:
            top = st.slider("Top-N features", 3, 14, 10)

    section("Permutation feature importance",
            "Each original feature is shuffled within each test month (its encoded columns move together; 20 repeats). "
            "Bars show the drop in the metric; error bars ±1 SD over repeats. Negative values: shuffling did not hurt.")
    p = perm[perm["model"] == model].sort_values("drop_monthly_precision", ascending=False).head(top).iloc[::-1]
    c1, c2 = st.columns(2, gap="medium")
    for col, (m, sd, title, ax) in zip((c1, c2), [
        ("drop_monthly_precision", "drop_monthly_precision_sd", "Monthly Precision@10% drop after permutation",
         "Drop in monthly Precision@10% (pp)"),
        ("drop_ap", "drop_ap_sd", "Average Precision drop after permutation", "Drop in average precision (×100)"),
    ]):
        with col:
            fig = go.Figure(go.Bar(
                x=p[m] * 100, y=p["feature"], orientation="h", marker_color=MODEL_COLORS[model],
                marker_line=dict(color="white", width=2),
                error_x=dict(type="data", array=p[sd] * 100, color="#475569", thickness=1.2, width=3),
                customdata=p[["columns"]].assign(g=p["feature"].map(GROUP_OF)),
                hovertemplate="<b>%{y}</b> (%{customdata[1]})<br>Drop: %{x:.2f}<br>Columns: %{customdata[0]}"
                              "<extra></extra>"))
            fig.add_vline(x=0, line=dict(color=NAVY, width=1))
            fig.update_xaxes(title=ax)
            st.plotly_chart(style(fig, max(320, 28 * top + 100), f"{MODEL_NAMES[model]}: {title}", legend=False),
                            width="stretch")

    section("Feature importance comparison across models")
    cmp_metric = st.radio(
        "Importance measure", list(CMP), horizontal=True, format_func=lambda k: CMP[k][0],
        help="Within-month shuffles keep each month's mix intact. The across-month shuffle also moves values "
             "between months and is the only measure in which `month` can matter (it is constant within a month).")
    piv = perm.pivot(index="feature", columns="model", values=cmp_metric)[MODELS] * 100
    order = piv.mean(axis=1).sort_values(ascending=False).index
    piv = piv.loc[order]
    lim = float(abs(piv.to_numpy()).max())
    fig = go.Figure(go.Heatmap(
        z=piv.to_numpy(), x=[MODEL_NAMES[m] for m in MODELS], y=[f"{f} · {GROUP_OF.get(f, '')}" for f in piv.index],
        colorscale=DIVERGING, zmin=-lim, zmax=lim, xgap=2, ygap=2,
        text=[[f"{v:+.1f}" for v in row] for row in piv.to_numpy()], texttemplate="%{text}",
        colorbar=dict(title=CMP[cmp_metric][1], thickness=12),
        hovertemplate="<b>%{y}</b><br>%{x}: %{z:+.2f}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False, side="top")
    st.plotly_chart(style(fig, 560, legend=False), width="stretch")

    grp = perm.assign(group=perm["feature"].map(GROUP_OF)).groupby(["model", "group"], as_index=False)[
        "drop_monthly_precision"].sum()
    fig = go.Figure()
    for m in MODELS:
        e = grp[grp["model"] == m].set_index("group").reindex(list(GROUPS)).reset_index()
        fig.add_bar(x=e["group"], y=e["drop_monthly_precision"] * 100, name=MODEL_NAMES[m], marker_color=MODEL_COLORS[m],
                    marker_line=dict(color="white", width=2),
                    hovertemplate=f"<b>{MODEL_NAMES[m]}</b><br>%{{x}}: %{{y:+.1f}} pp (sum of single-feature drops)"
                                  "<extra></extra>")
    fig.update_layout(barmode="group")
    fig.update_yaxes(title="Sum of single-feature drops (pp)")
    st.plotly_chart(style(fig, 380, "Feature groups: previous contact history vs customer vs campaign"),
                    width="stretch")
    st.caption("Sums of single-feature drops are a rough summary: features are shuffled one at a time, so "
               "interactions and shared information are not additive.")

    section("Logistic regression coefficients",
            "Interpretable only for the linear model. One-hot levels are relative to the other levels of the same "
            "variable; numeric inputs are standardised (log1p for counts).")
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        st.plotly_chart(_coef_bars(coef, True, top), width="stretch")
    with c2:
        st.plotly_chart(_coef_bars(coef, False, top), width="stretch")

    pm = perm.pivot(index="feature", columns="model", values="drop_monthly_precision")[MODELS] * 100
    across = perm.pivot(index="feature", columns="model", values="drop_global_precision_across")[MODELS] * 100
    second = {m: pm[m].drop("pdays").idxmax() for m in MODELS}
    demo = pm.loc[["age", "job", "marital", "education"]]
    month_better = [MODEL_NAMES[m] for m in MODELS if across.loc["month", m] < 0]
    section("Interpretation")
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        card("Why pdays matters for all four models",
             f"<p>Shuffling <code>pdays</code> lowers monthly Precision@10% by {pm.loc['pdays'].min():.1f}–"
             f"{pm.loc['pdays'].max():.1f} pp, the largest drop for every model. In this project <code>pdays</code> is "
             "encoded as <i>contacted in a previous campaign</i> (yes/no) plus <i>days since that contact</i>. Customers "
             "reached in an earlier campaign subscribe far more often than first-time contacts, and this history is "
             "known before the call. The second most important feature differs: "
             + ", ".join(f"{MODEL_NAMES[m]} — <code>{second[m]}</code>" for m in MODELS)
             + ". <code>poutcome</code> and <code>previous</code> overlap with <code>pdays</code>, so a linear model can "
               "take most of that signal from <code>pdays</code> alone.</p>")
    with c2:
        card("Customer characteristics and campaign information",
             f"<p>Shuffling demographic variables (age, job, marital status, education) changes monthly precision by "
             f"between {demo.min().min():+.1f} and {demo.max().max():+.1f} pp: little or no measurable reliance. Among "
             f"campaign variables, <code>day_of_week</code> has the largest effect ({pm.loc['day_of_week'].min():.1f}–"
             f"{pm.loc['day_of_week'].max():.1f} pp). <code>month</code> is constant within a month, so it shows no "
             "within-month effect; when shuffled across months, global precision "
             + (f"<b>improves</b> for {', '.join(month_better)}, i.e. month acts partly as a proxy for the period "
                "rather than for the customer." if month_better else "does not improve for any model.")
             + " Differences between models reflect how each uses correlated inputs, not causal mechanisms.</p>")
