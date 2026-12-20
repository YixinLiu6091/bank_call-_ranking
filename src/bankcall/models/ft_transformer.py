"""FT-Transformer (Gorishniy et al., 2021, "Revisiting Deep Learning Models for Tabular Data").

1. Feature Tokenizer: every feature becomes a d-dimensional token
     numeric j     : t_j = x_j * W_j + b_j            (W_j, b_j learned vectors)
     categorical j : t_j = E_j[x_j] + b_j             (embedding lookup + bias)
2. A learned [CLS] token is appended.
3. L pre-norm Transformer blocks (multi-head self-attention over the feature tokens + ReGLU
   feed-forward), so every feature can attend to every other feature.
4. Prediction head on the final [CLS] token: LayerNorm → ReLU → Linear → logit.

Defaults follow the paper's recommended configuration (ReGLU FFN with hidden size 4/3·d,
FFN dropout 0.1, no residual dropout, first block without its attention LayerNorm).
"""

from __future__ import annotations

import math

import torch
from torch import nn


class FeatureTokenizer(nn.Module):
    def __init__(self, n_num: int, cardinalities: list[int], d_token: int):
        super().__init__()
        self.n_num, self.n_cat = n_num, len(cardinalities)
        bound = 1 / math.sqrt(d_token)
        self.num_weight = nn.Parameter(torch.empty(n_num, d_token).uniform_(-bound, bound))
        self.num_bias = nn.Parameter(torch.empty(n_num, d_token).uniform_(-bound, bound))
        if cardinalities:
            # one table for all categorical columns, with per-column offsets
            self.register_buffer("cat_offsets", torch.tensor([0] + list(cardinalities[:-1])).cumsum(0))
            self.cat_embedding = nn.Embedding(sum(cardinalities), d_token)
            nn.init.uniform_(self.cat_embedding.weight, -bound, bound)
            self.cat_bias = nn.Parameter(torch.empty(len(cardinalities), d_token).uniform_(-bound, bound))

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        tokens = []
        if self.n_num:
            tokens.append(x_num.unsqueeze(-1) * self.num_weight + self.num_bias)  # [B, n_num, d]
        if self.n_cat:
            tokens.append(self.cat_embedding(x_cat + self.cat_offsets) + self.cat_bias)  # [B, n_cat, d]
        return torch.cat(tokens, dim=1)


class ReGLU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = x.chunk(2, dim=-1)
        return a * torch.relu(b)


class TransformerBlock(nn.Module):
    def __init__(self, d_token: int, n_heads: int, attention_dropout: float, ffn_dropout: float,
                 ffn_factor: float, first: bool):
        super().__init__()
        d_ffn = int(d_token * ffn_factor)
        self.attn_norm = nn.Identity() if first else nn.LayerNorm(d_token)
        self.attn = nn.MultiheadAttention(d_token, n_heads, dropout=attention_dropout, batch_first=True)
        self.ffn_norm = nn.LayerNorm(d_token)
        self.ffn = nn.Sequential(nn.Linear(d_token, 2 * d_ffn), ReGLU(), nn.Dropout(ffn_dropout),
                                 nn.Linear(d_ffn, d_token))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.attn_norm(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        return x + self.ffn(self.ffn_norm(x))


class FTTransformer(nn.Module):
    def __init__(self, n_num: int, cardinalities: list[int], d_token: int = 32, n_blocks: int = 2,
                 n_heads: int = 4, attention_dropout: float = 0.1, ffn_dropout: float = 0.1,
                 ffn_factor: float = 4 / 3):
        super().__init__()
        if n_num + len(cardinalities) == 0:
            raise ValueError("model has no inputs")
        if d_token % n_heads:
            raise ValueError("d_token must be divisible by n_heads")
        self.tokenizer = FeatureTokenizer(n_num, cardinalities, d_token)
        self.cls = nn.Parameter(torch.empty(1, 1, d_token).uniform_(-1 / math.sqrt(d_token), 1 / math.sqrt(d_token)))
        self.blocks = nn.ModuleList(
            TransformerBlock(d_token, n_heads, attention_dropout, ffn_dropout, ffn_factor, first=(i == 0))
            for i in range(n_blocks))
        self.head = nn.Sequential(nn.LayerNorm(d_token), nn.ReLU(), nn.Linear(d_token, 1))

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        x = self.tokenizer(x_num, x_cat)
        x = torch.cat([x, self.cls.expand(x.shape[0], -1, -1)], dim=1)  # [CLS] appended last
        for block in self.blocks:
            x = block(x)
        return self.head(x[:, -1]).squeeze(-1)  # logits from [CLS]
