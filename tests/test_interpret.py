import numpy as np
import pandas as pd

from bankcall.interpret import feature_groups, permutation_importance, permute_within_month


def _frame():
    return pd.DataFrame({"period": ["A"] * 4 + ["B"] * 4, "x": np.arange(8.0), "flag": [0, 1] * 4,
                         "days": [0, 3] * 4, "target": [0, 1] * 4, "row_id": range(8)})


def test_encoded_columns_of_one_feature_move_together():
    g = feature_groups(["age", "age_group", "pdays_contacted", "days_since_prev", "job"])
    assert g == {"age": ["age", "age_group"], "pdays": ["pdays_contacted", "days_since_prev"], "job": ["job"]}


def test_within_month_shuffle_keeps_values_inside_their_month():
    df = _frame()
    out = permute_within_month(df, ["x"], np.random.default_rng(0))
    for p in ("A", "B"):
        assert sorted(out.loc[out.period == p, "x"]) == sorted(df.loc[df.period == p, "x"])
    assert (out["target"] == df["target"]).all()  # labels never move


def test_joint_shuffle_keeps_rows_of_a_group_aligned():
    df = _frame()
    out = permute_within_month(df, ["flag", "days"], np.random.default_rng(1))
    assert ((out["flag"] == 1) == (out["days"] == 3)).all()


def test_importance_is_large_for_the_feature_the_model_uses_and_zero_for_others():
    df = _frame()
    predict = lambda d: d["flag"].to_numpy(dtype=float)  # noqa: E731  (model uses only `flag`)
    imp = permutation_importance(predict, df, ["flag", "x"], n_repeats=5).set_index("feature")
    assert imp.loc["flag", "drop_ap"] > 0
    assert imp.loc["x", "drop_ap"] == 0 and imp.loc["x", "drop_monthly_precision"] == 0
