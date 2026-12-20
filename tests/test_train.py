import numpy as np
import torch

from bankcall.models import MLP
from bankcall.preprocess import Encoded
from bankcall.train import TrainConfig, fit, predict


def _data(n=600, seed=0):
    rng = np.random.default_rng(seed)
    x_num = rng.normal(size=(n, 3)).astype(np.float32)
    x_cat = rng.integers(0, 4, size=(n, 1))
    logit = 2.5 * x_num[:, 0] + (x_cat[:, 0] == 2) * 1.5 - 1.5
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(np.int64)
    return Encoded(x_num, x_cat, y)


def _period(n):
    return np.repeat(["A", "B", "C"], n // 3)


def test_training_learns_a_simple_signal():
    tr, va = _data(seed=0), _data(seed=1)
    model, hist = fit(MLP(3, [4], emb_dim=4, hidden=(16,)), tr, va, _period(600),
                      TrainConfig(lr=1e-2, max_epochs=15, patience=15, batch_size=64))
    assert hist[-1]["train_loss"] < hist[0]["train_loss"]
    best = max(h["val_monthly_precision"] for h in hist)
    assert best > va.y.mean() + 0.2  # far better than random calling


def test_early_stopping_restores_best_epoch():
    tr, va = _data(seed=0), _data(seed=1)
    model, hist = fit(MLP(3, [4], emb_dim=4, hidden=(16,)), tr, va, _period(600),
                      TrainConfig(lr=1e-2, max_epochs=30, patience=3, batch_size=64))
    best_epoch = hist[0]["best_epoch"]
    assert len(hist) <= best_epoch + 3
    from bankcall.metrics import evaluate
    restored = evaluate(va.y, predict(model, va), _period(600))["monthly_precision"]
    assert restored == hist[best_epoch - 1]["val_monthly_precision"]


def test_same_seed_gives_same_model():
    tr, va = _data(seed=0), _data(seed=1)
    cfg = TrainConfig(lr=1e-2, max_epochs=3, patience=3, batch_size=64, seed=7)
    torch.manual_seed(7)
    m1, _ = fit(MLP(3, [4], emb_dim=4, hidden=(16,)), tr, va, _period(600), cfg)
    torch.manual_seed(7)
    m2, _ = fit(MLP(3, [4], emb_dim=4, hidden=(16,)), tr, va, _period(600), cfg)
    assert np.array_equal(predict(m1, va), predict(m2, va))


def test_weighted_loss_raises_predicted_probabilities():
    tr, va = _data(seed=0), _data(seed=1)
    preds = {}
    for loss in ("E1", "E2"):
        torch.manual_seed(0)
        m, _ = fit(MLP(3, [4], emb_dim=4, hidden=(16,)), tr, va, _period(600),
                   TrainConfig(lr=1e-2, max_epochs=5, patience=5, batch_size=64, loss=loss))
        preds[loss] = predict(m, va)
    assert preds["E2"].mean() > preds["E1"].mean()  # pos_weight pushes scores towards the positive class
    assert ((preds["E1"] >= 0) & (preds["E1"] <= 1)).all()
