"""Training loop shared by all neural models (Step 7-8).

* Loss: BCEWithLogitsLoss. E1 = unweighted, E2 = pos_weight = n_neg / n_pos of the training data.
* Optimiser: AdamW. Mini-batches are shuffled with a seeded generator.
* Early stopping on the validation selection metric (monthly Precision@10%, tie-break AP):
  training stops after `patience` epochs without improvement and the best epoch's weights are
  restored. Only the validation split is ever looked at here.
* `history` records train loss and validation metrics per epoch (training curves).
"""

from __future__ import annotations

import copy
import random
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn

from bankcall.metrics import evaluate
from bankcall.preprocess import Encoded


@dataclass
class TrainConfig:
    lr: float = 1e-3
    weight_decay: float = 1e-5
    batch_size: int = 512
    max_epochs: int = 50
    patience: int = 5
    loss: str = "E1"  # "E1" unweighted | "E2" positive-class weighted
    seed: int = 0
    device: str = "cpu"

    def to_dict(self) -> dict:
        return asdict(self)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _tensors(enc: Encoded, device: str):
    return (torch.as_tensor(enc.x_num, dtype=torch.float32, device=device),
            torch.as_tensor(enc.x_cat, dtype=torch.long, device=device))


@torch.no_grad()
def predict(model: nn.Module, enc: Encoded, device: str = "cpu", batch_size: int = 4096) -> np.ndarray:
    """Predicted subscription probabilities."""
    model.eval()
    x_num, x_cat = _tensors(enc, device)
    out = [torch.sigmoid(model(x_num[i:i + batch_size], x_cat[i:i + batch_size])).cpu()
           for i in range(0, len(x_num), batch_size)]
    return torch.cat(out).numpy().astype(np.float64)


def fit(model: nn.Module, train: Encoded, val: Encoded, val_period: np.ndarray, cfg: TrainConfig,
        verbose: bool = False) -> tuple[nn.Module, list[dict]]:
    """Train with early stopping on validation monthly Precision@10%; returns (best model, history)."""
    set_seed(cfg.seed)
    model = model.to(cfg.device)
    x_num, x_cat = _tensors(train, cfg.device)
    y = torch.as_tensor(train.y, dtype=torch.float32, device=cfg.device)
    n_pos = float(train.y.sum())
    pos_weight = torch.tensor((len(train.y) - n_pos) / n_pos, device=cfg.device) if cfg.loss == "E2" else None
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    gen = torch.Generator().manual_seed(cfg.seed)

    history, best_key, best_state, best_epoch, stale = [], None, None, 0, 0
    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        perm = torch.randperm(len(y), generator=gen).to(cfg.device)
        total = 0.0
        for i in range(0, len(y), cfg.batch_size):
            idx = perm[i:i + cfg.batch_size]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x_num[idx], x_cat[idx]), y[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        res = evaluate(val.y, predict(model, val, cfg.device), val_period)
        history.append({"epoch": epoch, "train_loss": total / len(y),
                        "val_monthly_precision": res["monthly_precision"], "val_ap": res["ap"],
                        "val_global_precision": res["global_precision"]})
        key = (res["monthly_precision"], res["ap"])
        if best_key is None or key > best_key:
            best_key, best_state, best_epoch, stale = key, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            stale += 1
        if verbose:
            print(f"  epoch {epoch:2d} loss {total / len(y):.4f} val mP@10 {res['monthly_precision']:.3f} "
                  f"AP {res['ap']:.3f}{' *' if stale == 0 else ''}")
        if stale >= cfg.patience:
            break
    model.load_state_dict(best_state)
    for h in history:
        h["best_epoch"] = best_epoch
    return model, history


def fit_fixed_epochs(model: nn.Module, train: Encoded, cfg: TrainConfig, epochs: int) -> nn.Module:
    """Train for a fixed number of epochs with no validation data at all.

    Used by the rolling-origin evaluation: the number of epochs comes from the frozen tuning run
    (the restored best epoch on the primary validation split), so the block being evaluated is
    never used to decide when to stop.
    """
    set_seed(cfg.seed)
    model = model.to(cfg.device)
    x_num, x_cat = _tensors(train, cfg.device)
    y = torch.as_tensor(train.y, dtype=torch.float32, device=cfg.device)
    n_pos = float(train.y.sum())
    pos_weight = torch.tensor((len(train.y) - n_pos) / n_pos, device=cfg.device) if cfg.loss == "E2" else None
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    gen = torch.Generator().manual_seed(cfg.seed)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(y), generator=gen).to(cfg.device)
        for i in range(0, len(y), cfg.batch_size):
            idx = perm[i:i + cfg.batch_size]
            opt.zero_grad(set_to_none=True)
            loss_fn(model(x_num[idx], x_cat[idx]), y[idx]).backward()
            opt.step()
    return model
