"""Dashboard data files and pages."""

import pytest
from streamlit.testing.v1 import AppTest

from dashboard import data_loader as dl

PAGES = ["overview", "data_explorer", "model_comparison", "marketing_simulator", "explainability",
         "temporal_robustness"]


def test_required_files_and_columns_exist():
    assert dl.missing_files() == []


def test_twenty_model_comparisons_complete():
    u = dl.read_result("eval_unified.csv")
    pairs = set(zip(u["model"], u["feature_set"]))
    assert len(u) == 20 and len(pairs) == 20
    assert pairs == {(m, f) for m in ["logreg", "gbdt", "mlp", "ft"]
                     for f in ["A_base", "A_no_month", "B_lag1", "C_uci_macro", "D_macro_only"]}
    assert not u.drop(columns=["model_name"], errors="ignore").isna().any().any()
    c = dl.read_result("eval_curves.csv")
    assert c.groupby(["model", "feature_set"]).size().eq(100).all() and len(c) == 22 * 100


def test_primary_family_has_eight_tests_none_significant():
    p = dl.read_result("deep_paired.csv")
    prim = p[p["family"] == "primary"]
    assert len(prim) == 8
    assert (prim["p_holm"] >= 0.05).all()


def test_development_and_oos_blocks_separated():
    r = dl.rolling.__wrapped__() if hasattr(dl.rolling, "__wrapped__") else dl.rolling()
    dev = set(r.loc[~r["out_of_sample"], "block"])
    oos = set(r.loc[r["out_of_sample"], "block"])
    assert dev == {"2009-06..2009-08", "2009-09..2009-12"}
    assert oos == {"2010-03..2010-05", "2010-06..2010-08", "2010-09..2010-11"}
    assert not dev & oos
    assert r.groupby(["model", "feature_set"])["out_of_sample"].sum().eq(3).all()


def test_monthly_precision_matches_saved_evaluation():
    mp = dl.read_dash("monthly_precision.csv")
    ev = dl.read_result("eval_monthly.csv")
    for fs in ["A_base", "A_no_month"]:
        for m in ["logreg", "gbdt", "mlp", "ft"]:
            a = mp[(mp.feature_set == fs) & (mp.model == m)].sort_values("period")["precision"].to_numpy()
            b = ev[ev.feature_set == fs].sort_values("period")[m].to_numpy()
            assert a == pytest.approx(b, abs=1e-5)
    assert len(mp) == 20 * 9


def test_aggregates_contain_no_customer_rows():
    m = dl.read_dash("explorer_marginals.csv")
    assert set(m.columns) == {"period", "split", "dimension", "value", "calls", "subscribers"}
    assert set(m["dimension"]) == {"job", "education", "age_band", "poutcome", "all"}
    # each dimension is a one-way count table covering every call exactly once
    totals = m.groupby("dimension")["calls"].sum()
    assert totals.eq(41_188).all()
    s = dl.read_dash("split_summary.csv").set_index("split")
    assert s.loc["test", "calls"] == 2058 and s["calls"].sum() == 41_188


def _page(name: str) -> None:
    import importlib

    from dashboard.components import inject_css

    inject_css()
    importlib.import_module(f"dashboard.views.{name}").render()


@pytest.mark.parametrize("name", PAGES)
def test_page_loads_without_errors(name):
    at = AppTest.from_function(_page, args=(name,), default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    assert len(at.error) == 0


def test_simulator_page_defaults():
    at = AppTest.from_function(_page, args=("marketing_simulator",), default_timeout=60)
    at.run()
    assert at.slider[0].value == 10
    assert at.selectbox[0].value == "mlp" and at.selectbox[1].value == "A_base"
    html = " ".join(m.value for m in at.markdown)
    assert "€15,945" in html and "211" in html
    assert "does not estimate the causal effect" in html
    at.slider[0].set_value(100).run()
    html = " ".join(m.value for m in at.markdown)
    assert "100.0%" in html and "1.00×" in html


def test_full_app_entrypoint_runs():
    at = AppTest.from_file("../streamlit_app.py", default_timeout=60)
    at.run()
    assert not at.exception, at.exception


def test_data_explorer_without_raw_rows(monkeypatch, tmp_path):
    """Fresh clone: no data/raw file -> committed aggregates, demographic filters disabled, no error."""
    monkeypatch.setattr(dl, "RAW_CSV", tmp_path / "missing.csv")
    at = AppTest.from_function(_page, args=("data_explorer",), default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    assert at.multiselect[1].disabled and at.slider[0].disabled
    assert "41,188" in " ".join(m.value for m in at.markdown)


def test_interactive_filters_update_pages():
    # Data Explorer: a job filter narrows the selection (raw rows needed for demographic filters)
    if dl.raw_available():
        at = AppTest.from_function(_page, args=("data_explorer",), default_timeout=60).run()
        at.multiselect[0].set_value(["student"]).run()
        assert not at.exception
        assert "41,188" not in " ".join(m.value for m in at.markdown)
    # Model Comparison: switching metric and family works
    at = AppTest.from_function(_page, args=("model_comparison",), default_timeout=60).run()
    at.selectbox[0].set_value("ap").run()
    at.radio[0].set_value("exploratory").run()
    assert not at.exception
    # Simulator: another model and feature set
    at = AppTest.from_function(_page, args=("marketing_simulator",), default_timeout=60).run()
    at.selectbox[0].set_value("gbdt").run()
    at.selectbox[1].set_value("C_uci_macro").run()
    assert not at.exception
    # Temporal: rolling metric for a feature set without rolling runs falls back cleanly
    at = AppTest.from_function(_page, args=("temporal_robustness",), default_timeout=60).run()
    at.selectbox[0].set_value("B_lag1").run()
    at.selectbox[3].set_value("ap").run()
    assert not at.exception
    # Explainability: model and top-N
    at = AppTest.from_function(_page, args=("explainability",), default_timeout=60).run()
    at.selectbox[0].set_value("logreg").run()
    at.slider[0].set_value(5).run()
    assert not at.exception
