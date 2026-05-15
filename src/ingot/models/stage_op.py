"""Full-attention stage operator (SPEC §3.2.1).

One pre-norm causal transformer block over `(B, T, D)`:

    h <- h + Attention(LN(h))
    h <- h + MLP(LN(h))

with RoPE on positions `0..T-1` and a strictly lower-triangular causal mask
(via `is_causal=True` in `scaled_dot_product_attention`). MLP is the standard
2-layer `D -> D*mlp_ratio -> D` with GELU.

Mirrors `chronos.models.backbone.{CausalSelfAttention, MLP, Block}` in module
composition; the only structural deviation is that we take direct keyword
arguments rather than a config dataclass (the spec's API contract).

This is the F-axis "off" path: identical to B0's transformer block. The
F-axis "on" path (`FractalCell`) lives in `fractal_cell.py` (other agent).
"""

from __future__ import annotations

import torch
from torch import nn

from ingot.models.rope import apply_rope, rope_angles


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with RoPE on q/k.

    Uses `torch.nn.functional.scaled_dot_product_attention` with `is_causal=True`,
    so the strictly lower-triangular mask is enforced by the kernel rather than
    materialised as a tensor.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
            )
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout_p = dropout

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, D) -> (B, T, D)."""
        B, T, D = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, T, Dh)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        cos, sin = rope_angles(T, self.head_dim, x.device, x.dtype)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        out = torch.nn.functional.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=True,
        )
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.dropout(self.proj(out))


class MLP(nn.Module):
    """Standard 2-layer GELU MLP: D -> D*mlp_ratio -> D."""

    def __init__(self, d_model: int, mlp_ratio: int, dropout: float = 0.0) -> None:
        super().__init__()
        hidden = mlp_ratio * d_model
        self.fc1 = nn.Linear(d_model, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, d_model, bias=False)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.fc2(self.act(self.fc1(x))))


class FullAttnBlock(nn.Module):
    """One pre-norm causal transformer block over (B, T, D)."""

    def __init__(
        self,
        *,
        d_model: int,
        n_heads: int,
        mlp_ratio: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model=d_model, n_heads=n_heads, dropout=dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = MLP(d_model=d_model, mlp_ratio=mlp_ratio, dropout=dropout)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """h: (B, T, D) -> (B, T, D)."""
        h = h + self.attn(self.norm1(h))
        h = h + self.mlp(self.norm2(h))
        return h
