"""
Text encoder.

A lightweight Transformer encoder built from scratch. It takes integer token
ids (from CharTokenizer) and returns:

    * `tokens`  — per-position contextual embeddings, used as keys/values for
                  the cross-attention layers in the UNet.
    * `pooled`  — a single CLS-style vector (mean over non-pad tokens), used
                  to modulate the UNet's timestep conditioning.

Architecture decisions:

* Sinusoidal position embedding (parameter-free, supports any length up to
  `max_len`) plus a learned token embedding.
* Pre-LayerNorm Transformer blocks — slightly more stable than post-LN at
  small scale.
* Padding mask passed through self-attention so PAD tokens don't leak.
"""
from __future__ import annotations
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def sinusoidal_position_embedding(max_len: int, dim: int) -> torch.Tensor:
    pos = torch.arange(max_len).unsqueeze(1).float()
    div = torch.exp(torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim))
    pe = torch.zeros(max_len, dim)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, heads: int, ff_dim: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + attn_out
        x = x + self.ff(self.norm2(x))
        return x


class TextEncoder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 192,
        num_heads: int = 4,
        num_layers: int = 3,
        ff_dim: int = 512,
        max_len: int = 24,
        pad_id: int = 0,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.pad_id = pad_id
        self.embed_dim = embed_dim
        self.token_emb = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.register_buffer(
            "pos_emb", sinusoidal_position_embedding(max_len, embed_dim), persistent=False
        )
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(embed_dim, num_heads, ff_dim, dropout) for _ in range(num_layers)]
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, token_ids: torch.Tensor):
        """
        token_ids: (B, L) int64
        returns:
            tokens: (B, L, D)  — contextual per-token embeddings
            pooled: (B, D)     — masked mean over non-pad tokens
            mask:   (B, L) bool — True where the position is PAD (for x-attn masking)
        """
        pad_mask = token_ids.eq(self.pad_id)                # (B, L)  True = PAD
        x = self.token_emb(token_ids) * math.sqrt(self.embed_dim)
        x = x + self.pos_emb[: x.size(1)].unsqueeze(0)
        x = self.dropout(x)
        for block in self.blocks:
            x = block(x, key_padding_mask=pad_mask)
        x = self.norm(x)

        # masked mean pool — only over real (non-pad) tokens
        valid = (~pad_mask).float().unsqueeze(-1)           # (B, L, 1)
        pooled = (x * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
        return x, pooled, pad_mask
