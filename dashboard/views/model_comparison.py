"""Page 3 — Model Comparison."""

from __future__ import annotations

import streamlit as st

from dashboard import charts
from dashboard.components import header, notice, section, tag
from dashboard.data_loader import result
from dashboard.theme import FS_HELP, FEATURE_SETS, METRICS, MODEL_NAMES, PRIMARY_SETS


def render() -> None:
    header("Model Comparison", "Four models × five feature sets, scored once on the 2010 test months (2,058 calls).")
    unified = result("eval_unified.csv")
    curves = result("eval_curves.csv")
    paired = result("deep_paired.csv")
    prim = paired[paired["family"] == "primary"]

    n_sig = int((prim["p_holm"] < 0.05).sum())
    notice(f"<b>Statistical evidence.</b> {'None' if n_sig == 0 else n_sig} of the {len(prim)} primary comparisons "
           f"(deep model vs baseline, monthly Precision@10%, A_base and A_no_month) "
           f"{'is' if n_sig == 0 else 'are'} significant at the 5% level after Holm–Bonferroni correction "
           f"(smallest Holm-adjusted p = {prim['p_holm'].min():.3f}). The highest observed score is therefore "
           "<b>not</b> evidence that one model is better than the others.")

    with st.container(border=True):
        c1, c2 = st.columns([3, 1.4], gap="medium")
        with c1:
            sets = st.multiselect("Feature sets", FEATURE_SETS, default=FEATURE_SETS,
                                  help=FS_HELP)
        with c2:
            metric = st.selectbox("Metric", list(METRICS), format_func=lambda m: METRICS[m][0],
                                  help="Monthly: ranked and cut within each test month (pooled). Global: ranked "
                                       "over all 2,058 test calls at once. AP: average precision over the full ranking.")
    if not sets:
        st.info("Select at least one feature set.")
        return
    st.markdown(f"A_base and A_no_month {tag('primary')} · B_lag1, C_uci_macro, D_macro_only {tag('exploratory')}",
                unsafe_allow_html=True)
    st.plotly_chart(charts.model_bars(unified, metric, sets, height=430,
                                      title=f"{METRICS[metric][0]} with 95% bootstrap confidence intervals"),
                    width="stretch")
    st.caption("Intervals: 1,000 bootstrap resamples of test calls within months. Overlapping or non-overlapping "
               "intervals are not a significance test; see the paired comparisons below.")

    section(f"Model × feature set — {METRICS[metric][0]}")
    st.plotly_chart(charts.heatmap(unified, metric), width="stretch")

    section("Precision@K, lift and cumulative gains by monthly budget",
            "Each month the top K% of that month's customers are called; random ranking uses the same calls.")
    fs = st.selectbox("Feature set for the curves", FEATURE_SETS, help=FS_HELP,
                      key="curve_fs")
    t1, t2, t3 = st.tabs(["Precision@K", "Lift", "Cumulative gains"])
    with t1:
        st.plotly_chart(charts.budget_curves(curves, fs, "precision"), width="stretch")
    with t2:
        st.plotly_chart(charts.budget_curves(curves, fs, "lift"), width="stretch")
    with t3:
        st.plotly_chart(charts.budget_curves(curves, fs, "gain"), width="stretch")

    section("Statistical comparisons (paired bootstrap, Holm-adjusted)",
            "Difference A − B on the same resampled test calls (2,000 resamples). Hollow markers: not significant "
            "after Holm correction within the family.")
    c1, c2 = st.columns([1.2, 2], gap="medium")
    with c1:
        family = st.radio("Family", ["primary", "exploratory"], horizontal=True,
                          format_func=lambda f: "Primary (8 pre-registered tests)" if f == "primary"
                          else "Exploratory")
    with c2:
        fsel = st.multiselect("Feature sets", sorted(paired.loc[paired["family"] == family, "feature_set"].unique(),
                                                     key=FEATURE_SETS.index),
                              default=PRIMARY_SETS if family == "primary" else ["A_base"], key="forest_fs")
    d = paired[(paired["family"] == family) & paired["feature_set"].isin(fsel)]
    if d.empty:
        st.info("No comparisons for this selection.")
    else:
        st.plotly_chart(charts.forest(d), width="stretch")

    section("Comparison table", "Click a column header to sort. Values are on the test months.")
    t = unified[["model", "feature_set", "monthly_precision", "monthly_precision_lo", "monthly_precision_hi",
                 "monthly_lift", "global_precision", "global_lift", "ap"]].copy()
    t["model"] = t["model"].map(MODEL_NAMES)
    t["role"] = t["feature_set"].map(lambda f: "primary" if f in PRIMARY_SETS else "exploratory")
    for c in ["monthly_precision", "monthly_precision_lo", "monthly_precision_hi", "global_precision"]:
        t[c] = t[c] * 100
    t = t.rename(columns={"model": "Model", "feature_set": "Feature set", "role": "Role",
                          "monthly_precision": "Monthly P@10% (%)", "monthly_precision_lo": "CI low (%)",
                          "monthly_precision_hi": "CI high (%)", "monthly_lift": "Monthly lift",
                          "global_precision": "Global P@10% (%)", "global_lift": "Global lift", "ap": "AP"})
    t = t[["Model", "Feature set", "Role", "Monthly P@10% (%)", "CI low (%)", "CI high (%)", "Monthly lift",
           "Global P@10% (%)", "Global lift", "AP"]]
    st.dataframe(t, hide_index=True, width="stretch", height=38 + 35 * len(t), column_config={
        c: st.column_config.NumberColumn(format="%.1f") for c in
        ["Monthly P@10% (%)", "CI low (%)", "CI high (%)", "Global P@10% (%)"]} | {
        "Monthly lift": st.column_config.NumberColumn(format="%.2f"),
        "Global lift": st.column_config.NumberColumn(format="%.2f"),
        "AP": st.column_config.NumberColumn(format="%.3f")})
    st.download_button("Download table (CSV)", t.to_csv(index=False).encode(), "model_comparison.csv", "text/csv")
