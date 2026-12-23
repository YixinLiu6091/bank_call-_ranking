"""Customer MLP + macroeconomic LSTM (exploratory sequence model).

    previous W months of external macro series ─► LSTM encoder ─► temporal representation h_t ─┐
    x_num (standardised) + categorical embeddings ─────────────────────────────────────────────┴► MLP ─► logit

All customers called in the same month share the same macro window, so the LSTM is run once per
calendar month (a small table of windows registered as a buffer) and its output is looked up by a
month index. The month index travels as the LAST column of `x_num`, which keeps the model
compatible with the project's training loop (`model(x_num, x_cat)`); it is an integer stored as
float and is never used as a numeric feature.

Because h_t is constant within a month, it can change the within-month ranking only through its
interaction with the customer features in the MLP layers.
"""

from __future__ import annotations

import torch
from torch import nn


class MacroLSTMRanker(nn.Module):
    def __init__(self, n_num: int, cardinalities: list[int], windows: torch.Tensor, emb_dim: int = 16,
                 hidden: tuple[int, ...] = (256, 128), dropout: float = 0.1, lstm_hidden: int = 16):
        """`n_num` excludes the month-index column; `windows` has shape [n_months, W, n_series]."""
        super().__init__()
        if windows.dim() != 3:
            raise ValueError("windows must have shape [n_months, window, n_series]")
        self.register_buffer("windows", windows.float())
        self.lstm = nn.LSTM(input_size=windows.shape[2], hidden_size=lstm_hidden, batch_first=True)
        self.embeddings = nn.ModuleList(nn.Embedding(c, emb_dim) for c in cardinalities)
        d_in = n_num + emb_dim * len(cardinalities) + lstm_hidden
        layers: list[nn.Module] = []
        for h in hidden:
            layers += [nn.Linear(d_in, h), nn.ReLU(), nn.Dropout(dropout)]
            d_in = h
        layers.append(nn.Linear(d_in, 1))
        self.net = nn.Sequential(*layers)

    def temporal(self) -> torch.Tensor:
        """Temporal representation of every month's window, shape [n_months, lstm_hidden]."""
        _, (h_n, _) = self.lstm(self.windows)
        return h_n[-1]

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        month = x_num[:, -1].round().long()
        h = self.temporal()[month]
        parts = [x_num[:, :-1], h] + [emb(x_cat[:, j]) for j, emb in enumerate(self.embeddings)]
        return self.net(torch.cat(parts, dim=1)).squeeze(-1)
