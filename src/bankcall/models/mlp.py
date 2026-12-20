"""MLP with categorical embeddings.

    x_num (standardised)  ─┐
    x_cat → one embedding ─┴─ concat → [Linear → ReLU → Dropout] × L → Linear → logit
            table per column

Category code 0 is the shared rare/unseen bucket produced by the preprocessor, so every
embedding table has one learned row for it.
"""

from __future__ import annotations

import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, n_num: int, cardinalities: list[int], emb_dim: int = 8,
                 hidden: tuple[int, ...] = (128, 128), dropout: float = 0.1):
        super().__init__()
        self.embeddings = nn.ModuleList(nn.Embedding(c, emb_dim) for c in cardinalities)
        d_in = n_num + emb_dim * len(cardinalities)
        if d_in == 0:
            raise ValueError("model has no inputs")
        layers: list[nn.Module] = []
        for h in hidden:
            layers += [nn.Linear(d_in, h), nn.ReLU(), nn.Dropout(dropout)]
            d_in = h
        layers.append(nn.Linear(d_in, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        parts = [x_num] + [emb(x_cat[:, j]) for j, emb in enumerate(self.embeddings)]
        return self.net(torch.cat(parts, dim=1)).squeeze(-1)  # logits, shape [batch]
