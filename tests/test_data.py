import io
import json
import zipfile

import pandas as pd
import pytest

from bankcall.data import (
    ECON_AVAILABILITY,
    EXPECTED_COLUMNS,
    EXPECTED_MACRO_SERIES,
    FEATURE_SETS,
    FEATURE_GROUPS,
    LEAKAGE_COLUMNS,
    TARGET,
    add_lagged_macro,
    add_timeline,
    check_timeline,
    macro_problems,
    raw_problems,
)
from bankcall.download import _find_in_zip
from bankcall.macro import decode_jsonstat


def _toy(months, cpis):
    return pd.DataFrame({"month": months, "cons.price.idx": cpis})


def test_year_increments_when_month_goes_down():
    df = add_timeline(_toy(["nov", "dec", "mar", "mar", "apr"], [1, 2, 3, 3, 4]))
    assert df["period"].tolist() == ["2008-11", "2008-12", "2009-03", "2009-03", "2009-04"]
    assert df["month_index"].tolist() == [0, 1, 2, 2, 3]


def test_check_timeline_flags_varying_cpi():
    df = add_timeline(_toy(["may", "may", "nov"], [1.0, 2.0, 3.0]))
    problems = check_timeline(df)
    assert any("cons.price.idx" in p for p in problems)


def test_find_csv_in_nested_zip():
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as z:
        z.writestr("bank-additional/bank-additional-full.csv", "a;b\n1;2\n")
    outer = io.BytesIO()
    with zipfile.ZipFile(outer, "w") as z:
        z.writestr("bank-additional.zip", inner.getvalue())
    with zipfile.ZipFile(io.BytesIO(outer.getvalue())) as z:
        assert _find_in_zip(z, "bank-additional-full.csv") == b"a;b\n1;2\n"


def test_decode_jsonstat():
    payload = json.loads("""{
      "id": ["geo", "time"], "size": [1, 3],
      "dimension": {"geo": {"category": {"index": {"PT": 0}}},
                    "time": {"category": {"index": {"2008M01": 0, "2008M02": 1, "2008M03": 2}}}},
      "value": {"0": 7.9, "2": 8.1}
    }""")
    df = decode_jsonstat(payload)
    assert df["time"].tolist() == ["2008M01", "2008M03"]
    assert df["value"].tolist() == [7.9, 8.1]


# ---- timeline edge cases -------------------------------------------------

def test_year_increments_across_two_wraps():
    df = add_timeline(_toy(["dec", "mar", "dec", "mar"], [1, 2, 3, 4]))
    assert df["year"].tolist() == [2008, 2009, 2009, 2010]


def test_unknown_month_label_raises():
    with pytest.raises(ValueError):
        add_timeline(_toy(["may", "foo"], [1, 2]))


# ---- leakage / feature bookkeeping --------------------------------------

def test_duration_is_never_a_feature():
    features = {c for cols in FEATURE_GROUPS.values() for c in cols}
    assert "duration" in LEAKAGE_COLUMNS
    assert not features & set(LEAKAGE_COLUMNS)
    assert TARGET not in features


def test_every_raw_column_is_accounted_for():
    features = {c for cols in FEATURE_GROUPS.values() for c in cols}
    assert features | set(LEAKAGE_COLUMNS) | {TARGET} == set(EXPECTED_COLUMNS)


def test_every_economic_column_has_an_availability_assumption():
    assert set(ECON_AVAILABILITY) == set(FEATURE_GROUPS["economic"])


# ---- lagged macro join ---------------------------------------------------

def test_lagged_macro_uses_previous_calendar_month():
    macro = pd.DataFrame({"rate": [1.0, 2.0, 3.0]}, index=pd.Index(["2009-01", "2009-02", "2009-03"], name="period"))
    df = pd.DataFrame({"period": ["2009-03", "2009-02"]})
    out = add_lagged_macro(df, macro, lag=1)
    assert out["macro_rate_lag1"].tolist() == [2.0, 1.0]


def test_lagged_macro_skips_missing_campaign_months():
    # 2009-03 follows 2008-12 in the campaign data, but lag 1 must still mean 2009-02
    macro = pd.DataFrame({"rate": [5.0, 6.0, 7.0]}, index=pd.Index(["2008-12", "2009-01", "2009-02"], name="period"))
    out = add_lagged_macro(pd.DataFrame({"period": ["2009-03"]}), macro, lag=1)
    assert out["macro_rate_lag1"].tolist() == [7.0]


def test_negative_lag_is_rejected():
    macro = pd.DataFrame({"rate": [1.0]}, index=pd.Index(["2009-01"], name="period"))
    with pytest.raises(ValueError):
        add_lagged_macro(pd.DataFrame({"period": ["2009-01"]}), macro, lag=-1)


# ---- raw validation --------------------------------------------------------

def _raw_frame(n=3, y=("yes", "no", "no")):
    df = pd.DataFrame({c: ["x"] * n for c in EXPECTED_COLUMNS})
    df["y"] = list(y)
    return df


def test_invalid_target_label_is_rejected():
    problems = raw_problems(_raw_frame(y=("yes", "no", "Yes ")))
    assert any("target" in p for p in problems)


def test_renamed_column_is_rejected():
    df = _raw_frame().rename(columns={"age": "Age"})
    assert any("columns" in p for p in raw_problems(df))


# ---- external macro validation ------------------------------------------

def _macro(periods):
    return pd.DataFrame({c: 1.0 for c in EXPECTED_MACRO_SERIES}, index=pd.Index(periods, name="period"))


def test_missing_macro_series_is_reported():
    macro = _macro(["2009-01", "2009-02"]).drop(columns=["euribor3m_ecb"])
    assert any("missing expected series" in p for p in macro_problems(macro))


def test_duplicate_macro_month_is_reported():
    assert any("duplicate" in p for p in macro_problems(_macro(["2009-01", "2009-01"])))


def test_macro_coverage_checked_at_each_lag():
    macro = _macro(["2009-02", "2009-03"])
    assert macro_problems(macro, ["2009-03"], lags=(0, 1)) == []
    assert any("lag 2" in p for p in macro_problems(macro, ["2009-03"], lags=(2,)))


def test_lagged_macro_missing_values_raise_by_default():
    macro = pd.DataFrame({"rate": [1.0]}, index=pd.Index(["2009-01"], name="period"))
    df = pd.DataFrame({"period": ["2009-05"]})
    with pytest.raises(ValueError):
        add_lagged_macro(df, macro, lag=1)
    assert add_lagged_macro(df, macro, lag=1, allow_missing=True)["macro_rate_lag1"].isna().all()


# ---- experiment feature sets --------------------------------------------

def test_feature_sets_exclude_target_and_leakage():
    for cols in FEATURE_SETS.values():
        assert TARGET not in cols
        assert not set(cols) & set(LEAKAGE_COLUMNS)


def test_primary_feature_set_has_no_economic_columns():
    assert not set(FEATURE_SETS["A_base"]) & set(FEATURE_GROUPS["economic"])
    assert set(FEATURE_GROUPS["economic"]) <= set(FEATURE_SETS["C_uci_macro"])
