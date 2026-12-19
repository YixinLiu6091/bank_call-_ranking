import numpy as np
import pandas as pd
import pytest

from bankcall.data import LEAKAGE_COLUMNS, SPLIT, TARGET, assign_split
from bankcall.preprocess import (
    CATEGORICAL_BASE,
    FORBIDDEN,
    RARE_CODE,
    TabularPreprocessor,
    add_derived,
    drop_raw_duplicates,
    feature_columns,
    feature_set_names,
)


def _frame(n_train=40, seed=0):
    """Toy frame shaped like the real data (only the columns the preprocessor needs)."""
    rng = np.random.default_rng(seed)
    n = n_train + 6
    df = pd.DataFrame({
        "age": rng.integers(20, 70, n),
        "campaign": rng.integers(1, 10, n),
        "previous": rng.integers(0, 3, n),
        "pdays": np.where(rng.random(n) < 0.8, 999, rng.integers(1, 20, n)),
        "job": ["admin."] * (n_train - 1) + ["astronaut"] + ["admin."] * 3 + ["pilot"] * 3,
        "target": rng.integers(0, 2, n),
        "duration": rng.integers(0, 500, n),
        "y": "no",
    })
    df["split"] = ["train"] * n_train + ["test"] * 6
    return add_derived(df)


def _fit(df, numeric=("age", "campaign", "previous", "pdays_contacted", "days_since_prev"), cat=("job",)):
    pre = TabularPreprocessor(list(numeric), list(cat), min_count=5)
    return pre.fit(df[df["split"] == "train"])


# ---- leakage ---------------------------------------------------------------

def test_no_target_or_duration_in_any_feature_set():
    for name in feature_set_names(with_macro=True):
        num, cat = feature_columns(name, macro_columns=["unemployment"])
        cols = set(num) | set(cat)
        assert TARGET not in cols and "target" not in cols
        assert not cols & set(LEAKAGE_COLUMNS)
        assert "pdays" not in cols  # replaced by the two derived columns


def test_forbidden_columns_are_rejected():
    for bad in ["duration", "target", "y", "pdays"]:
        with pytest.raises(ValueError):
            TabularPreprocessor(["age", bad], [])


def test_model_matrix_does_not_contain_target_or_duration():
    df = _frame()
    pre = _fit(df)
    names = pre.onehot_feature_names()
    assert not any(n.split("=")[0] in FORBIDDEN for n in names)
    x = pre.onehot(pre.transform(df))
    assert x.shape[1] == len(names)


# ---- fitted on training data only ---------------------------------------

def test_preprocessor_fitted_on_train_only():
    df = _frame()
    pre = _fit(df)
    train = df[df["split"] == "train"]
    assert pre.means["age"] == pytest.approx(train["age"].mean())
    assert pre.n_train == len(train)
    # changing the test rows must not change anything that was fitted
    df2 = df.copy()
    df2.loc[df2["split"] == "test", "age"] = 1000
    df2.loc[df2["split"] == "test", "job"] = "pilot"
    pre2 = _fit(df2)
    assert pre2.means == pre.means and pre2.stds == pre.stds and pre2.vocab == pre.vocab


def test_train_features_are_standardised():
    df = _frame(n_train=200)
    pre = _fit(df)
    x = pre.transform(df[df["split"] == "train"]).x_num
    assert np.allclose(x.mean(axis=0), 0, atol=1e-5)


# ---- pdays / categories --------------------------------------------------

def test_pdays_999_handling():
    out = add_derived(pd.DataFrame({"pdays": [999, 0, 6]}))
    assert out["pdays_contacted"].tolist() == [0, 1, 1]
    assert out["days_since_prev"].tolist() == [0, 0, 6]


def test_rare_levels_go_to_bucket_zero():
    df = _frame()
    pre = _fit(df)
    assert pre.rare_levels["job"] == ["astronaut"]
    assert pre.vocab["job"] == ["admin."]
    enc = pre.transform(df[df["job"] == "astronaut"])
    assert (enc.x_cat == RARE_CODE).all()


def test_unseen_categories_go_to_bucket_zero():
    df = _frame()
    pre = _fit(df)
    enc = pre.transform(df[df["job"] == "pilot"])  # never seen in training
    assert (enc.x_cat == RARE_CODE).all()
    assert pre.cardinalities == [2]  # 'admin.' + rare/unseen bucket


def test_transform_before_fit_raises():
    with pytest.raises(RuntimeError):
        TabularPreprocessor(["age"], ["job"]).transform(_frame())


def test_json_round_trip(tmp_path):
    df = _frame()
    pre = _fit(df)
    pre.to_json(tmp_path / "p.json")
    pre2 = TabularPreprocessor.from_json(tmp_path / "p.json")
    a, b = pre.transform(df), pre2.transform(df)
    assert np.array_equal(a.x_num, b.x_num) and np.array_equal(a.x_cat, b.x_cat)


# ---- feature sets / split / duplicates ----------------------------------

def test_a_no_month_drops_only_month():
    _, cat_a = feature_columns("A_base")
    _, cat_n = feature_columns("A_no_month")
    assert set(cat_a) - set(cat_n) == {"month"} and cat_a == CATEGORICAL_BASE


def test_chronological_split_no_overlap_and_ordered():
    periods = pd.Series(pd.period_range("2008-05", "2010-11", freq="M").astype(str))
    split = assign_split(periods)
    order = ["train", "val", "test"]
    assert list(SPLIT) == order
    last_seen = {s: periods[split == s].max() for s in order}
    first_seen = {s: periods[split == s].min() for s in order}
    assert last_seen["train"] < first_seen["val"] and last_seen["val"] < first_seen["test"]
    assert split.isin(order + ["unassigned"]).all()


def test_drop_raw_duplicates_keeps_first():
    from bankcall.data import EXPECTED_COLUMNS

    row = {c: "x" for c in EXPECTED_COLUMNS}
    df = pd.DataFrame([row, row, {**row, "age": "y"}])
    assert len(drop_raw_duplicates(df)) == 2
