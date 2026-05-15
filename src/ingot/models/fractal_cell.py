"""FractalCell + WindowedFractalApply (SPEC §3.2.2).

The fractal cell is a small **shared-weight** causal pre-norm transformer of
context length ``M`` and hidden width ``D``. ``WindowedFractalApply`` slides
the (single) cell instance across overlapping windows of a longer ``(B, T, D)``
sequence and aggregates per-position deltas with **count-normalised
overlap-aware residuals** — every position gets a unit-magnitude residual
regardless of how many windows touch it (SPEC §3.2.2, the v1.0→v1.1 fix).

Causality:
    - **Within a window:** strictly lower-triangular attention (SDPA
      ``is_causal=True``). RoPE on positions ``0..M-1``.
    - **Across windows:** windows are enumerated left-to-right; cells are
      causal within each window; the residual is additive. Therefore output
      at position ``t`` depends only on inputs at positions ``≤ t`` (SPEC §4
      contract C1, cell-internal half).

API mirrors the spec text:
    >>> cell = FractalCell(d_model=64, n_heads=4, mlp_ratio=4, d_cell_stack=1, M=32)
    >>> apply = WindowedFractalApply(cell, M=32, S_stride=16, n_layers=4, n_stages=3)
    >>> out = apply(h, stage_idx=0, layer_idx=2)  # h: (B, T, D); out: (B, T, D)

RoPE provenance: reuses the local helper at ``ingot.models.rope`` (created by a
sibling agent), which itself mirrors chronos's private ``_rope_angles`` /
``_apply_rope`` symbols. We do not reach into chronos internals.
"""

from __future__ import annotations

import torch
from torch import nn

from ingot.models.rope import apply_rope, rope_angles

# ---------------------------------------------------------------------------
# Internal building blocks (private to this module).
# ---------------------------------------------------------------------------


class _CausalSelfAttention(nn.Module):
    """Pre-norm causal self-attention block. RoPE applied to ``q, k`` over the
    fixed cell window length ``M``. Uses fused SDPA with ``is_causal=True``."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        assert d_model % n_heads == 0, (
            f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
        )
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        assert self.head_dim % 2 == 0, (
            f"head_dim {self.head_dim} must be even for RoPE"
        )
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = dropout

    def forward(
        self, x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor]
    ) -> torch.Tensor:
        # x: (B, M, D)
        B, T, D = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, T, Dh)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        cos, sin = rope
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        out = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0
        )
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.proj(out)


class _MLP(nn.Module):
    """GELU MLP (SPEC §3.2.2: GELU; mlp_ratio per cfg)."""

    def __init__(self, d_model: int, mlp_ratio: int) -> None:
        super().__init__()
        hidden = mlp_ratio * d_model
        self.fc1 = nn.Linear(d_model, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, d_model, bias=False)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class _Block(nn.Module):
    """Pre-norm causal transformer block:
        ``h = h + Attn(LN(h)); h = h + MLP(LN(h))`` (SPEC §3.2.2).
    """

    def __init__(self, d_model: int, n_heads: int, mlp_ratio: int,
                 dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = _CausalSelfAttention(d_model, n_heads, dropout=dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = _MLP(d_model, mlp_ratio)

    def forward(
        self, x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor]
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), rope)
        x = x + self.mlp(self.norm2(x))
        return x


# ---------------------------------------------------------------------------
# Public API.
# ---------------------------------------------------------------------------


class FractalCell(nn.Module):
    """Shared-weight causal mini-transformer of context length ``M``, hidden ``D``.

    SPEC §3.2.2. Pre-norm causal transformer of depth ``d_cell_stack ∈ {1, 2}``,
    inner hidden fixed to ``D`` (``d_cell`` symbol retired in v1.1; SPEC §2),
    GELU MLP, RoPE on positions ``0..M-1``.

    Per the SPEC pseudocode ``delta = FractalCell(LN(h[:, a:b]) + γ_k)``: this
    implementation moves the outer ``LN`` and ``+ γ`` *inside* the cell, so the
    caller (``WindowedFractalApply``) passes the raw window ``h[:, a:b]`` and
    the (optional) depth-conditioning vector ``γ_k``. End-to-end semantics are
    identical to the SPEC text. The returned tensor is the **cell delta** —
    the caller is responsible for residual aggregation (count-normalised).
    """

    def __init__(
        self,
        *,
        d_model: int,
        n_heads: int,
        mlp_ratio: int,
        d_cell_stack: int = 1,
        M: int = 32,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if d_cell_stack not in {1, 2}:
            raise ValueError(
                f"d_cell_stack must be 1 or 2 (SPEC §3.2.2); got {d_cell_stack}"
            )
        self.d_model = d_model
        self.n_heads = n_heads
        self.M = M
        # Outer pre-norm applied to the window before adding gamma; matches the
        # SPEC's ``LN(h[:, a:b]) + γ_k`` term. Kept inside the cell per the
        # task contract.
        self.outer_norm = nn.LayerNorm(d_model)
        self.blocks = nn.ModuleList(
            [
                _Block(d_model, n_heads, mlp_ratio, dropout=dropout)
                for _ in range(d_cell_stack)
            ]
        )

        # Cache RoPE tables for the fixed cell context length M as a buffer.
        # head_dim is even (asserted in _CausalSelfAttention).
        head_dim = d_model // n_heads
        cos, sin = rope_angles(M, head_dim, torch.device("cpu"), torch.float32)
        self.register_buffer("_rope_cos", cos, persistent=False)
        self.register_buffer("_rope_sin", sin, persistent=False)

    def _rope(self, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        cos = self._rope_cos.to(device=device, dtype=dtype)
        sin = self._rope_sin.to(device=device, dtype=dtype)
        return cos, sin

    def forward(
        self, h_window: torch.Tensor, gamma: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Cell forward.

        Args:
            h_window: ``(B, M, D)`` — the window of hidden states to process.
            gamma: optional depth-conditioning vector ``(D,)``, broadcast over
                ``(B, M)`` and added to the LN-normalised window before the
                stack. ``None`` → no depth conditioning.

        Returns:
            ``(B, M, D)`` cell delta. The caller residual-adds (with count
            normalisation across overlapping windows).
        """
        B, T, D = h_window.shape
        assert T == self.M, (
            f"FractalCell expects window length M={self.M}; got T={T}"
        )
        assert self.d_model == D, (
            f"FractalCell expects hidden D={self.d_model}; got {D}"
        )
        x = self.outer_norm(h_window)
        if gamma is not None:
            # gamma: (D,) → broadcast over (B, M).
            x = x + gamma
        rope = self._rope(x.device, x.dtype)
        for block in self.blocks:
            x = block(x, rope)
        return x


class WindowedFractalApply(nn.Module):
    """Apply a SHARED ``FractalCell`` across overlapping windows of a
    ``(B, T, D)`` sequence with overlap-aware count-normalised residuals.

    SPEC §3.2.2 pseudocode (verbatim semantics):

    .. code-block:: python

        scratch = zeros_like(h); counts = zeros(T)
        for (a, b) in windows:                       # left-to-right
            delta = FractalCell(LN(h[:, a:b]) + γ_k)
            scratch[:, a:b] += delta
            counts[a:b] += 1
        h ← h + scratch / counts.clamp(min=1).unsqueeze(-1)

    Window enumeration: stride ``S_stride`` from 0; if ``pad_last`` and the
    final stride window does not reach ``T``, append a right-aligned window
    starting at ``T - M`` (SPEC §3.2.2). Windows iterate strictly left-to-right.
    """

    def __init__(
        self,
        cell: FractalCell,
        *,
        M: int,
        S_stride: int,
        n_layers: int,
        n_stages: int,
        depth_cond: bool = True,
        pad_last: bool = True,
    ) -> None:
        super().__init__()
        if M != cell.M:
            raise ValueError(
                f"WindowedFractalApply M ({M}) must match cell.M ({cell.M})"
            )
        if S_stride <= 0:
            raise ValueError(f"S_stride must be > 0; got {S_stride}")

        self.cell = cell
        self.M = M
        self.S_stride = S_stride
        self.n_layers = n_layers
        self.n_stages = n_stages
        self.depth_cond = depth_cond
        self.pad_last = pad_last

        if depth_cond:
            # One depth-conditioning vector per global application index
            # k = stage_idx * n_layers + layer_idx (SPEC §3.2.2). Small-random
            # init (std=0.02) so distinct (s, ℓ) slots are identifiable from
            # step 0 and gradients flow into individual rows immediately.
            n_apps = n_layers * n_stages
            self.gamma = nn.Parameter(0.02 * torch.randn(n_apps, cell.d_model))
        else:
            self.gamma = None

    def _starts(self, T: int) -> list[int]:
        """Compute window start indices for sequence length ``T``."""
        S = self.S_stride
        M = self.M
        starts = list(range(0, T - M + 1, S))
        # Append right-aligned final window if stride leaves a tail.
        if self.pad_last and (len(starts) == 0 or starts[-1] + M < T):
            tail = T - M
            if not starts or starts[-1] != tail:
                starts.append(tail)
        return starts

    def forward(
        self, h: torch.Tensor, *, stage_idx: int, layer_idx: int
    ) -> torch.Tensor:
        """Apply the (shared) cell across windows of ``h`` and return the
        count-normalised overlap-aware residual sum.

        Args:
            h: ``(B, T, D)`` hidden states.
            stage_idx: stage index (used for depth conditioning).
            layer_idx: layer-within-stage index (used for depth conditioning).

        Returns:
            ``(B, T, D)`` — ``h + scratch / counts.clamp(min=1)``.
        """
        B, T, D = h.shape
        assert self.M <= T, (
            f"cell window must fit in sequence: M={self.M}, T={T}"
        )

        starts = self._starts(T)

        if self.depth_cond:
            assert self.gamma is not None
            k = stage_idx * self.n_layers + layer_idx
            gamma = self.gamma[k]
        else:
            gamma = None

        scratch = torch.zeros_like(h)
        counts = torch.zeros(T, device=h.device, dtype=h.dtype)

        M = self.M
        for a in starts:
            b = a + M
            delta = self.cell(h[:, a:b], gamma)  # (B, M, D)
            scratch[:, a:b] = scratch[:, a:b] + delta
            counts[a:b] = counts[a:b] + 1.0

        return h + scratch / counts.clamp(min=1.0).unsqueeze(-1)
