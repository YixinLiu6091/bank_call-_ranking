import pandas as pd

from bankcall.eda import add_eda_columns, rate_table


def _frame():
    return pd.DataFrame({
        "period": ["2008-05", "2009-07", "2010-04"],
        "pdays": [999, 3, 999],
        "target": [0, 1, 1],
        "job": ["admin.", "admin.", "student"],
    })


def test_pdays_999_becomes_flag_and_missing_days():
    out = add_eda_columns(_frame())
    assert out["pdays_contacted"].tolist() == [0, 1, 0]
    assert out["days_since_prev"].isna().tolist() == [True, False, True]
    assert out.loc[1, "days_since_prev"] == 3


def test_eda_split_assignment_follows_proposed_split():
    out = add_eda_columns(_frame())
    assert out["split"].tolist() == ["train", "val", "test"]


def test_rate_table():
    t = rate_table(_frame(), "job")
    assert t.loc["admin.", "n"] == 2 and t.loc["admin.", "rate"] == 0.5
