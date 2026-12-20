import numpy as np
import pandas as pd

from bankcall.baselines import configs, model_feature_set, random_baseline
from bankcall.data import ROLLING_BLOCKS, rolling_folds


def test_rolling_folds_train_strictly_before_eval_and_disjoint():
    periods = pd.Series(pd.period_range("2008-05", "2010-11", freq="M").astype(str))
    folds = rolling_folds(periods)
    assert len(folds) == len(ROLLING_BLOCKS)
    for _, tr, ev in folds:
        assert not (tr & ev).any()
        assert periods[tr].max() < periods[ev].min()
    # expanding window: each fold trains on at least as much as the previous one
    sizes = [int(tr.sum()) for _, tr, _ in folds]
    assert sizes == sorted(sizes)


def test_every_config_has_both_loss_variants():
    for model in ("logreg", "gbdt"):
        cs = configs(model)
        assert {c.loss for c in cs} == {"E1", "E2"}
        assert len([c for c in cs if c.loss == "E1"]) == len([c for c in cs if c.loss == "E2"])


def test_logreg_uses_age_bins_except_macro_only():
    assert model_feature_set("logreg", "A_base") == "A_base_agebins"
    assert model_feature_set("logreg", "D_macro_only") == "D_macro_only"
    assert model_feature_set("gbdt", "A_base") == "A_base"


def test_random_baseline_matches_base_rate():
    y = np.array([1, 0, 0, 0] * 5 + [1, 1, 0, 0] * 5)
    period = np.array(["A"] * 20 + ["B"] * 20)
    r = random_baseline(y, period)
    assert r["global_precision"] == r["base_rate"] == np.mean(y)
    assert r["monthly_precision"] == 0.375  # k = 2 in each month: (2*0.25 + 2*0.5) / 4


def test_selection_treats_near_ties_as_ties_and_uses_ap():
    from bankcall.baselines import select

    cands = [({"monthly_precision": 0.655, "ap": 0.46}, "c1", None),
             ({"monthly_precision": 0.652, "ap": 0.53}, "c2", None),   # within 0.5 pp -> tied, better AP
             ({"monthly_precision": 0.600, "ap": 0.90}, "c3", None)]   # clearly worse -> not eligible
    assert select(cands)[1] == "c2"


def test_gbdt_grid_tunes_number_of_rounds():
    assert {c.p["max_iter"] for c in configs("gbdt")} == {100, 200, 300}


def test_deep_grids_match_the_protocol():
    from bankcall.deep_models import grid

    assert len(grid("mlp", quick=False)) == 32 and len(grid("ft", quick=False)) == 32
    assert {p["loss"] for p in grid("ft", quick=False)} == {"E1", "E2"}
