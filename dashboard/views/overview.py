"""Page 1 — Project Overview."""

from __future__ import annotations

import streamlit as st

from dashboard import charts
from dashboard.components import card, header, kpi_row, notice, section, tag
from dashboard.data_loader import dash, result, rolling
from dashboard.theme import FEATURE_SET_LABELS, MODEL_NAMES, PRIMARY_SETS, fmt_pct


def render() -> None:
    header("Bank Marketing Intelligence — Customer Prioritisation Dashboard",
           "Evaluating traditional and deep learning models for pre-call customer ranking.")

    unified = result("eval_unified.csv")
    splits = dash("split_summary.csv")
    paired = result("deep_paired.csv")
    business = result("eval_business.csv")
    perm = result("interpret_permutation.csv")
    roll = rolling()

    test = splits[splits["split"] == "test"].iloc[0]
    best_p = unified.loc[unified["monthly_precision"].idxmax()]
    best_l = unified.loc[unified["monthly_lift"].idxmax()]
    kpi_row([
        dict(label="Total observations", value=f"{int(splits['calls'].sum()):,}",
             note=f"UCI calls, {splits['first_month'].min()} to {splits['last_month'].max()}"),
        dict(label="Test set customers / calls", value=f"{int(test['calls']):,}",
             note=f"{test['first_month']} to {test['last_month']} · base rate {fmt_pct(test['base_rate'])}"),
        dict(label="Best observed monthly Precision@10%", value=fmt_pct(best_p["monthly_precision"]),
             note=f"{MODEL_NAMES[best_p['model']]} · {best_p['feature_set']} (highest observed, not a significance claim)",
             accent=True, help_text="Share of subscribers among the top 10% ranked customers of each test month, "
                                    "pooled over the 9 test months."),
        dict(label="Best observed monthly Lift@10%", value=f"{best_l['monthly_lift']:.2f}×",
             note=f"{MODEL_NAMES[best_l['model']]} · {best_l['feature_set']} vs random calling in the same months",
             accent=True, help_text="Subscribers found ÷ subscribers expected from random calling with the same "
                                    "calls in the same months."),
    ])
    st.write("")

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        card("Business problem",
             "<p>A bank calls customers to sell term deposits. Calls are costly and capacity is limited, so the "
             "question is <b>whom to call first</b>. The models rank customers by their predicted probability of "
             "subscribing, using only information available <i>before</i> the call (call duration is excluded).</p>")
    with c2:
        card("Research objectives",
             "<ul><li><b>RQ1</b> — Do deep tabular models (MLP, FT-Transformer) rank customers better than logistic "
             "regression and gradient-boosted trees on later months?</li>"
             "<li><b>RQ2</b> — How stable is each ranking over time (rolling-origin evaluation)?</li>"
             "<li><b>RQ3</b> — How much do the month and macro-economic variables contribute?</li></ul>")
    st.write("")

    section("Project workflow")
    steps = ["Literature review", "Data collection & timeline", "EDA & preprocessing", "Feature sets A–D",
             "Chronological split", "Baselines", "MLP & FT-Transformer", "Tuning & ablations", "Evaluation",
             "Business view", "Dashboard"]
    st.markdown('<div class="steps">' + "".join(f'<div class="step"><b>{i}</b>{s}</div>'
                                                 for i, s in enumerate(steps, 1)) + "</div>", unsafe_allow_html=True)
    st.write("")

    section("Four models compared")
    m1, m2, m3, m4 = st.columns(4, gap="small")
    for col, (name, text) in zip((m1, m2, m3, m4), [
        ("Logistic Regression", "L2-regularised linear baseline on one-hot features with age bands."),
        ("GBDT", "Histogram gradient-boosted trees (scikit-learn) with native categorical handling."),
        ("MLP", "PyTorch multilayer perceptron with categorical embeddings; ensemble of 3 seeds."),
        ("FT-Transformer", "PyTorch feature-tokenizer transformer (CLS token, pre-norm); ensemble of 3 seeds."),
    ]):
        with col:
            card(name, f"<p>{text}</p>")
    st.write("")

    section("Main results on the test months")
    st.markdown(f"Primary feature sets {tag('primary')} — the eight pre-registered comparisons use these two sets. "
                f"Results for B_lag1, C_uci_macro and D_macro_only are {tag('exploratory')} and are on the "
                "Model Comparison page.", unsafe_allow_html=True)
    st.plotly_chart(charts.model_bars(unified, "monthly_precision", PRIMARY_SETS, height=420,
                                      title="Monthly Precision@10% with 95% bootstrap intervals"),
                    width="stretch")
    st.caption(" · ".join(FEATURE_SET_LABELS[f] for f in PRIMARY_SETS))

    # key findings, every number read from the result files
    prim = paired[paired["family"] == "primary"]
    a10 = business[(business["budget"].round(2) == 0.10) & (business["feature_set"] == "A_base")].set_index("model")
    rnd = (a10["subscribers"] - a10["vs_random"]).iloc[0]
    top_feature = perm.loc[perm.groupby("model")["drop_monthly_precision"].idxmax()]
    n_top_pdays = int((top_feature["feature"] == "pdays").sum())
    oos = roll[roll["out_of_sample"]].groupby(["model", "feature_set"])["monthly_lift"].mean()
    oos_ab = oos[oos.index.get_level_values(1).isin(PRIMARY_SETS)]
    d_only = unified[unified["feature_set"] == "D_macro_only"]["monthly_precision"]
    base = unified["base_rate"].iloc[0]

    section("Key findings")
    f1, f2 = st.columns(2, gap="medium")
    with f1:
        card("Ranking quality", f"""<ul>
<li>On the primary sets, monthly Precision@10% ranges from {fmt_pct(unified[unified.feature_set.isin(PRIMARY_SETS)].monthly_precision.min())}
to {fmt_pct(unified[unified.feature_set.isin(PRIMARY_SETS)].monthly_precision.max())}, against {fmt_pct(base)} for random ranking.</li>
<li><b>None of the {len(prim)} primary comparisons is significant at 5% after Holm correction</b>
(smallest Holm-adjusted p = {prim['p_holm'].min():.3f}). The deep models' higher observed scores are not
evidence that they are better.</li>
<li>Macro variables alone (D_macro_only) give {fmt_pct(d_only.min())}–{fmt_pct(d_only.max())}, close to random.</li>
</ul>""")
    with f2:
        card("Business and robustness", f"""<ul>
<li>With 10% of each month's customers called (A_base, {int(a10['calls'].iloc[0])} calls), random calling is expected
to reach {rnd:.0f} subscribers; the models reach {a10['subscribers'].min():.0f}–{a10['subscribers'].max():.0f}.</li>
<li>Previous-campaign contact (pdays) is the most important feature for {n_top_pdays} of 4 models (permutation importance, A_base).</li>
<li>In the three 2010 out-of-sample rolling blocks, mean monthly lift is {oos_ab.min():.2f}–{oos_ab.max():.2f}×
across models on the primary sets.</li>
</ul>""")
    st.write("")
    notice("<b>How to read Monthly Precision@10%.</b> Every test month, each model calls the 10% of that month's "
           "customers it ranks highest (rounded up). Monthly Precision@10% is the share of those calls that "
           "subscribed, pooled over the 9 test months. Ranking within each month keeps the comparison fair when "
           "the subscription rate changes from month to month; random ranking with the same calls scores the "
           "monthly base rate.")
