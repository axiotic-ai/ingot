"""ElementEmbedder E: bytes (B, U) -> fine tokens (B, T_0, D).

SPEC §3.1. Three kinds:
    - "per_byte": learned lookup, T_0 = U. B0 default.
    - "element_txf": causal mini-transformer over W-byte windows; emits one fine
      token per byte (T_0 = U). Causality property E1: output at index `kW + r`
      depends only on bytes 0..kW + r — strictly causal in-window, ZERO
      cross-window leakage (each window processed independently).
    - "element_txf_window": last-position-only variant (T_0 = U/W). Deferred.

Mirrors the structural style of `chronos.models.backbone` (pre-norm causal
self-attention with `scaled_dot_product_attention(is_causal=True)`, GELU MLP,
RoPE applied locally inside the W positions).
"""

from __future__ import annotations

import torch
from torch import nn

from ingot.models.rope import apply_rope, rope_angles
from ingot.utils.config import EmbedConfig


class _CausalSelfAttention(nn.Module):
    """Pre-norm causal self-attention block (in-window). RoPE local to W positions."""

    def __init__(self, d_embed: int, n_heads: int) -> None:
        super().__init__()
        assert d_embed % n_heads == 0, f"d_embed {d_embed} must be divisible by n_heads {n_heads}"
        self.n_heads = n_heads
        self.head_dim = d_embed // n_heads
        self.qkv = nn.Linear(d_embed, 3 * d_embed, bias=False)
        self.proj = nn.Linear(d_embed, d_embed, bias=False)

    def forward(self, x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        # x: (B*, W, d_embed) — window dim folded into batch by caller.
        B, T, D = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, T, Dh)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        cos, sin = rope
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        out = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.proj(out)


class _MLP(nn.Module):
    """GELU MLP with mlp_ratio=4 (matches chronos default)."""

    def __init__(self, d_embed: int, mlp_ratio: int = 4) -> None:
        super().__init__()
        hidden = mlp_ratio * d_embed
        self.fc1 = nn.Linear(d_embed, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, d_embed, bias=False)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class _Block(nn.Module):
    """Pre-norm causal block: x = x + attn(LN(x)); x = x + mlp(LN(x))."""

    def __init__(self, d_embed: int, n_heads: int, mlp_ratio: int = 4) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_embed)
        self.attn = _CausalSelfAttention(d_embed, n_heads)
        self.norm2 = nn.LayerNorm(d_embed)
        self.mlp = _MLP(d_embed, mlp_ratio)

    def forward(self, x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), rope)
        x = x + self.mlp(self.norm2(x))
        return x


class ElementEmbedder(nn.Module):
    """E: bytes (B, U) -> fine tokens (B, T_0, D).

    SPEC §3.1. Vocab = 256 bytes + 3 specials (bos=256, eos=257, pad=258).
    """

    def __init__(self, embed_cfg: EmbedConfig, d_model: int, vocab_size: int = 259) -> None:
        super().__init__()
        if embed_cfg.kind == "element_txf_window":
            raise NotImplementedError("element_txf_window deferred to Phase 1 sub-ablation")
        if embed_cfg.kind not in {"per_byte", "element_txf"}:
            raise ValueError(f"unknown embed.kind: {embed_cfg.kind!r}")

        self.kind = embed_cfg.kind
        self.window_size = embed_cfg.window_size
        self.d_model = d_model
        self.vocab_size = vocab_size

        if self.kind == "per_byte":
            # Trivial path: learned table mapping byte_id -> R^D directly.
            self.byte_emb = nn.Embedding(vocab_size, d_model)
            return

        # element_txf path -------------------------------------------------
        d_embed = embed_cfg.d_embed
        # Convention: pick n_heads so head_dim ~= 64 (matches chronos defaults
        # at d_model=384, n_heads=6 -> head_dim=64). Always >= 1.
        n_heads = max(1, d_embed // 64)
        # head_dim must be even for RoPE; ensure d_embed/n_heads is even.
        # For d_embed in {128, 192, 256} this is naturally satisfied.
        assert (d_embed // n_heads) % 2 == 0, (
            f"head_dim {d_embed // n_heads} must be even for RoPE "
            f"(d_embed={d_embed}, n_heads={n_heads})"
        )

        self.n_heads = n_heads
        self.d_embed = d_embed
        self.byte_emb = nn.Embedding(vocab_size, d_embed)
        self.blocks = nn.ModuleList(
            [_Block(d_embed, n_heads) for _ in range(embed_cfg.n_layers)]
        )
        self.norm_f = nn.LayerNorm(d_embed)
        self.proj = nn.Linear(d_embed, d_model, bias=False)

    def forward(self, u: torch.LongTensor) -> torch.Tensor:
        """u: (B, U) uint8/long. Returns (B, T_0, D) float32.

        For both kinds, T_0 = U (per-byte fine resolution; SPEC §3.1).
        """
        if u.dtype != torch.long:
            u = u.long()

        if self.kind == "per_byte":
            return self.byte_emb(u)

        # element_txf -----------------------------------------------------
        B, U = u.shape
        W = self.window_size
        assert U % W == 0, (
            f"element_txf requires U ({U}) divisible by window_size ({W}); "
            "padding to next multiple is deferred to caller (loss mask handles it)."
        )
        n_windows = U // W

        # (B, U, d_embed) -> (B, n_windows, W, d_embed) -> (B*n_windows, W, d_embed).
        # Folding window dim into batch is what enforces NO cross-window leakage:
        # every window is processed completely independently (E1's cross-window
        # half), while in-window causal attention enforces the within-window half.
        x = self.byte_emb(u).view(B, n_windows, W, self.d_embed)
        x = x.reshape(B * n_windows, W, self.d_embed)

        rope = rope_angles(W, self.d_embed // self.n_heads, x.device, x.dtype)
        for block in self.blocks:
            x = block(x, rope)
        x = self.norm_f(x)

        # Restore (B, U, d_embed), then project to D.
        x = x.view(B, n_windows, W, self.d_embed).reshape(B, U, self.d_embed)
        return self.proj(x)
