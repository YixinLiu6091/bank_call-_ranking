"""Exploratory macro-sequence model: window construction (no look-ahead), scaling, model shapes."""

import numpy as np
import pandas as pd
import pytest
import torch

from bankcall.data import EXPECTED_MACRO_SERIES
from bankcall.models.macro_lstm import MacroLSTMRanker
from bankcall.preprocess import Encoded
from bankcall.sequence_experiment import build_windows, fit_scaler, grid, window_months, with_month_index


def _macro():
    idx = [str(p) for p in pd.period_range("2006-01", "2011-12", freq="M")]
    rng = np.random.default_rng(0)
    return pd.DataFrame(rng.normal(size=(len(idx), 4)), index=idx, columns=EXPECTED_MACRO_SERIES)


def test_window_ends_one_month_before_call_month():
    w = window_months("2010-03", 12)
    assert len(w) == 12 and w[-1] == "2010-02" and w[0] == "2009-03"
    assert "2010-03" not in w
    assert window_months("2008-05", 6) == ["2007-11", "2007-12", "2008-01", "2008-02", "2008-03", "2008-04"]


def test_scaler_uses_training_windows_only():
    m = _macro()
    train = ["2008-05", "2008-06"]
    mean, sd = fit_scaler(m, train, window=3)
    months = ["2008-02", "2008-03", "2008-04", "2008-05"]  # union of the two training windows
    assert np.allclose(mean, m.loc[months].mean())
    m2 = m.copy()
    m2.loc["2010-06":] += 1000  # changing later months must not change the scaler
    mean2, _ = fit_scaler(m2, train, window=3)
    assert np.allclose(mean, mean2)


def test_build_windows_shape_and_missing_data():
    m = _macro()
    mean, sd = fit_scaler(m, ["2008-05"], 12)
    w = build_windows(m, ["2008-05", "2010-11"], 12, mean, sd)
    assert w.shape == (2, 12, 4) and np.isfinite(w).all()
    with pytest.raises(ValueError):
        build_windows(m.loc[:"2009-12"], ["2010-11"], 12, mean, sd)


def test_month_index_column_and_model_forward():
    enc = Encoded(np.zeros((4, 3), np.float32), np.ones((4, 2), np.int64), np.array([0, 1, 0, 1]))
    e = with_month_index(enc, np.array(["a", "b", "b", "c"]), {"a": 0, "b": 1, "c": 2})
    assert e.x_num.shape == (4, 4) and e.x_num[:, -1].tolist() == [0, 1, 1, 2]
    torch.manual_seed(0)
    net = MacroLSTMRanker(3, [3, 3], torch.randn(3, 6, 4), emb_dim=4, hidden=(8,), lstm_hidden=5).eval()
    out = net(torch.as_tensor(e.x_num), torch.as_tensor(e.x_cat))
    assert out.shape == (4,)
    assert net.temporal().shape == (3, 5)
    # the month index is not a numeric input: same customer, same month -> same score
    assert torch.allclose(out[1], out[2])


def test_grid_is_small_and_balanced():
    g = grid()
    assert len(g) == 8 and {p["loss"] for p in g} == {"E1", "E2"}
