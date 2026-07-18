"""Minimal single-image NaViT-style Vision Transformer."""

from __future__ import annotations

import torch
import torch.nn as nn

from data_utils import MAX_PATCHES, PATCH_DIM


class MultiHeadSelfAttention(nn.Module):
    """2-head self-attention; Q/K/V projected to 192 total (96 per head)."""

    def __init__(self, dim: int = 192, num_heads: int = 2, dropout: float = 0.1):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads  # 96
        self.scale = self.head_dim**-0.5

        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: [B, L, D], mask: [B, L] True = real patch
        b, l, d = x.shape
        qkv = self.qkv(x).reshape(b, l, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # [3, B, H, L, Hd]
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale  # [B, H, L, L]

        # Ignore padding keys (and prevent padded queries from mattering via pool mask later)
        key_mask = mask[:, None, None, :]  # [B, 1, 1, L]
        attn = attn.masked_fill(~key_mask, float("-inf"))
        attn = torch.softmax(attn, dim=-1)
        # Rows that were all -inf (fully padded queries) become NaN; zero them out
        attn = torch.nan_to_num(attn, nan=0.0)
        attn = self.attn_drop(attn)

        out = (attn @ v).transpose(1, 2).reshape(b, l, d)
        return self.proj(out)


class TransformerBlock(nn.Module):
    def __init__(self, dim: int = 192, num_heads: int = 2, mlp_ratio: int = 4, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MultiHeadSelfAttention(dim, num_heads=num_heads, dropout=dropout)
        self.drop1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(dim)
        hidden = dim * mlp_ratio  # 768
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
        )
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = x + self.drop1(self.attn(self.norm1(x), mask))
        x = x + self.drop2(self.ffn(self.norm2(x)))
        return x


class NaViTClassifier(nn.Module):
    """
    Patch embed 192 -> 128, position embed (128), project to model dim 192,
    one transformer block, masked mean-pool, sigmoid head.
    """

    def __init__(
        self,
        max_patches: int = MAX_PATCHES,
        patch_dim: int = PATCH_DIM,
        embed_dim: int = 128,
        model_dim: int = 192,
        num_heads: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.max_patches = max_patches

        self.patch_embed = nn.Linear(patch_dim, embed_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, max_patches, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        # Bridge 128 -> 192 so attention / FFN / head match the stated widths
        self.token_proj = nn.Linear(embed_dim, model_dim)
        self.embed_drop = nn.Dropout(dropout)

        self.block = TransformerBlock(
            dim=model_dim, num_heads=num_heads, mlp_ratio=4, dropout=dropout
        )
        self.head = nn.Linear(model_dim, 1)

    def forward(self, patches: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # patches: [B, L, 192], mask: [B, L] bool
        x = self.patch_embed(patches) + self.pos_embed[:, : patches.size(1), :]
        x = self.token_proj(x)
        x = self.embed_drop(x)
        x = self.block(x, mask)

        # Masked mean-pool over real patches -> [B, 192]
        mask_f = mask.unsqueeze(-1).float()
        pooled = (x * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)

        logits = self.head(pooled)
        return torch.sigmoid(logits)
