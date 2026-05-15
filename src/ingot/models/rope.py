"""Local RoPE (rotary position embedding) helper.

Mirrors the implementation style of `chronos.models.backbone._rope_angles` /
`_apply_rope`, but kept local because chronos exposes those symbols as private
(underscore-prefixed) helpers inside its `backbone.py`. We avoid reaching into
chronos internals; the implementation is tiny and standard.
"""

from __future__ import annotations

import torch


def rope_angles(
    seq_len: int, head_dim: int, device: torch.device, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute (cos, sin) tables of shape (seq_len, head_dim/2) for RoPE."""
    assert head_dim % 2 == 0, "RoPE requires even head_dim"
    half = head_dim // 2
    inv_freq = 1.0 / (10000 ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.einsum("t,d->td", pos, inv_freq)
    return freqs.cos().to(dtype), freqs.sin().to(dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply RoPE rotation. x: (B, H, T, Dh). cos/sin: (T, Dh/2). Returns same shape."""
    d_half = x.shape[-1] // 2
    x1, x2 = x[..., :d_half], x[..., d_half:]
    cos = cos[None, None, :, :]
    sin = sin[None, None, :, :]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
