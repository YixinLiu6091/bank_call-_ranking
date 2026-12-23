"""Bank Marketing Intelligence — Customer Prioritisation Dashboard.

Run with:  uv run streamlit run streamlit_app.py
Reads committed results only (reports/results/, dashboard/data/); nothing is retrained.
"""

import streamlit as st

from dashboard.components import inject_css
from dashboard.data_loader import missing_files
from dashboard.views import (
    data_explorer,
    explainability,
    marketing_simulator,
    model_comparison,
    overview,
    temporal_robustness,
)

st.set_page_config(page_title="Bank Marketing Intelligence", layout="wide", initial_sidebar_state="expanded")
inject_css()

problems = missing_files()
if problems:
    st.error("Some result files the dashboard needs are missing. Run the pipeline (see README) or "
             "`uv run bankcall-dashboard-data`, then reload.\n\n- " + "\n- ".join(problems))
    st.stop()

PAGES = [
    st.Page(overview.render, title="Project Overview", url_path="overview", default=True),
    st.Page(data_explorer.render, title="Data Explorer", url_path="data-explorer"),
    st.Page(model_comparison.render, title="Model Comparison", url_path="model-comparison"),
    st.Page(marketing_simulator.render, title="Marketing Budget Simulator", url_path="budget-simulator"),
    st.Page(explainability.render, title="Model Explainability", url_path="explainability"),
    st.Page(temporal_robustness.render, title="Temporal Robustness", url_path="temporal-robustness"),
]

with st.sidebar:
    st.markdown("### Bank Marketing Intelligence")
    st.caption("Pre-call customer ranking · UCI Bank Marketing · test months 2010-03 to 2010-11")

page = st.navigation(PAGES, position="sidebar")
page.run()

with st.sidebar:
    st.divider()
    st.caption("Results are read from frozen experiments; no model is retrained in this app.")
