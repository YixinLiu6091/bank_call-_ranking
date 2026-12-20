import json

import numpy as np
import pandas as pd
import pytest
import torch

import bankcall.deep_models as D
from bankcall.models import MLP
from bankcall.preprocess import Encoded
from bankcall.train import TrainConfig, fit_fixed_epochs, predict


@pytest.fixture
def tmp_dirs(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "MODEL_DIR", tmp_path / "models")
    monkeypatch.setattr(D, "CURVES_CSV", tmp_path / "curves.csv")
    (tmp_path / "models").mkdir()
    return tmp_path


def _touch_weights(key, label, with_meta=True):
    for s in D.SEEDS:
        D._weights(key, s).write_bytes(b"x")
    (D.MODEL_DIR / f"{key}_preprocessor.json").write_text("{}")
    if with_meta:
        D._meta(key).write_text(json.dumps({"label": label}))


def test_skip_only_when_weights_preprocessor_and_matching_config_exist(tmp_dirs):
    key = "mlp__A_base"
    assert not D.weights_complete(key, "E1 a=1")            # fresh clone: nothing on disk
    _touch_weights(key, "E1 a=1", with_meta=False)
    assert not D.weights_complete(key, "E1 a=1")            # weights without provenance
    D._meta(key).write_text(json.dumps({"label": "E2 a=1"}))
    assert not D.weights_complete(key, "E1 a=1")            # trained with another configuration
    D._meta(key).write_text(json.dumps({"label": "E1 a=1"}))
    assert D.weights_complete(key, "E1 a=1")
    D._weights(key, 2).unlink()
    assert not D.weights_complete(key, "E1 a=1")            # one seed missing


def test_replace_rows_does_not_duplicate(tmp_path):
    path = tmp_path / "val.csv"
    D._replace_rows(path, "mlp", "A_base", [{"model": "mlp", "feature_set": "A_base", "v": 1}])
    D._replace_rows(path, "ft", "A_base", [{"model": "ft", "feature_set": "A_base", "v": 2}])
    D._replace_rows(path, "mlp", "A_base", [{"model": "mlp", "feature_set": "A_base", "v": 3}])
    df = pd.read_csv(path)
    assert len(df) == 2 and df.set_index("model").loc["mlp", "v"] == 3


def test_frozen_best_epochs_read_from_curves(tmp_dirs):
    rows = []
    for seed, best in [(0, 2), (1, 4), (2, 1)]:
        rows += [{"model": "mlp", "feature_set": "A_base", "config": "E1 a=1", "seed": seed, "epoch": e,
                  "best_epoch": best} for e in range(1, 6)]
    rows += [{"model": "mlp", "feature_set": "A_base", "config": "E2 a=1", "seed": 0, "epoch": 1, "best_epoch": 9}]
    pd.DataFrame(rows).to_csv(D.CURVES_CSV, index=False)
    assert D.frozen_best_epochs("mlp__A_base", "E1 a=1") == {0: 2, 1: 4, 2: 1}
    with pytest.raises(SystemExit):
        D.frozen_best_epochs("ft__A_base", "E1 a=1")


def test_fit_fixed_epochs_uses_no_validation_data_and_is_seeded():
    rng = np.random.default_rng(0)
    enc = Encoded(rng.normal(size=(200, 3)).astype(np.float32), rng.integers(0, 3, (200, 1)), rng.integers(0, 2, 200))
    cfg = TrainConfig(lr=1e-2, batch_size=32, seed=3)
    outs = []
    for _ in range(2):
        torch.manual_seed(3)
        outs.append(predict(fit_fixed_epochs(MLP(3, [3], emb_dim=4, hidden=(8,)), enc, cfg, epochs=2), enc))
    assert np.array_equal(outs[0], outs[1])
