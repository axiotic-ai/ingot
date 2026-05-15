"""Causal compressors C: (B, T_in, D) -> (B, T_out, D).

SPEC §3.3 / contract C2 (§4): output coarse position `j` depends only on input
fine positions `0..e_s(j)`, where `e_s` is non-decreasing.

Three implementations declared via `compress.kind`:
    - "xattn"        : learned query slots cross-attend to fine keys/values with
                       a monotone causal bipartite mask. Default for the headline.
    - "merge"        : adjacent-pair causal merges (token i absorbs i-1) gated by
                       a learned saliency MLP. v1 supports target_ratio ~ 0.5
                       only (one merge round); higher ratios raise.
    - "pool_prefix"  : equal-width contiguous mean pool + thin learnable linear
                       projection (the pool itself is parameter-free; the
                       projection gives gradient something to flow through).

The aux side-channel (`compress.n_aux > 0`) is deferred to Phase 3 (Ingot+);
constructing a compressor with `n_aux > 0` raises `NotImplementedError` in v1.

Notes on dynamic T_in
---------------------
The compressor's first dim T_in is not known at module-construction time in the
test suite (it is in the backbone, but `from_config` only takes `d_model`). For
the `xattn` variant we therefore preallocate a `t_in_max`-sized query buffer
(default 8192, ample for byte-level seq_len 2048..4096) and slice to the actual
T_out at every forward. Receptive-field maps and masks are recomputed per
forward as a function of the runtime T_in.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from ingot.utils.config import CompressConfig

# ---------------------------------------------------------------------------
# Base class.
# ---------------------------------------------------------------------------


class Compressor(nn.Module):
    """Abstract base for causal compressors. Subclasses implement xattn / merge / pool_prefix."""

    @staticmethod
    def from_config(compress_cfg: CompressConfig, *, d_model: int) -> Compressor:
        """Factory: dispatch on `compress_cfg.kind` and return a concrete `Compressor`.

        Args:
            compress_cfg: The `compress` section of `RunConfig`. Reads `kind`,
                `target_ratio`, and `n_aux`.
            d_model: Backbone hidden width `D`.

        Returns:
            A concrete `Compressor` subclass instance.

        Raises:
            NotImplementedError: If `n_aux > 0` (deferred to Phase 3) or if
                `kind="merge"` with `target_ratio > 0.55` (only single-round
                merges supported in v1).
            ValueError: If `kind` is unknown.
        """
        if compress_cfg.n_aux > 0:
            raise NotImplementedError("aux side-channel deferred to Phase 3")

        kind = compress_cfg.kind
        if kind == "xattn":
            return XAttnCompressor(d_model=d_model, target_ratio=compress_cfg.target_ratio)
        if kind == "merge":
            if compress_cfg.target_ratio > 0.55:
                raise NotImplementedError(
                    "merge compressor v1 only supports a single round of adjacent merges; "
                    f"target_ratio > 0.55 is unsupported (got {compress_cfg.target_ratio})."
                )
            return MergeCompressor(d_model=d_model, target_ratio=compress_cfg.target_ratio)
        if kind == "pool_prefix":
            return PoolPrefixCompressor(d_model=d_model, target_ratio=compress_cfg.target_ratio)
        raise ValueError(f"unknown compress.kind: {kind!r}")

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """h: (B, T_in, D) -> (B, T_out, D). Subclasses override."""
        raise NotImplementedError

    def receptive_field_map(self, T_in: int) -> list[int]:
        """Return e_s such that coarse j depends only on fine indices 0..e_s[j].

        Must be non-decreasing. The upsampler reads this to enforce U1 causality.
        """
        raise NotImplementedError


# ---------------------------------------------------------------------------
# 1. XAttnCompressor (default).
# ---------------------------------------------------------------------------


class XAttnCompressor(Compressor):
    """Cross-attention compressor with a monotone causal bipartite mask.

    `T_out = ceil(T_in * target_ratio)`. Learned query slots `Q_j` (one per
    coarse position) attend to keys/values from `h` (the fine sequence) via
    multi-head scaled dot-product attention. The mask permits query `j` to
    attend only to keys `i ≤ e_s(j) = ceil((j+1) * T_in / T_out) - 1`.

    Multi-head: `n_heads = max(1, D // 64)` to keep head_dim ~ 64 (matches the
    convention used in `embedder.py` and `chronos.models.backbone`).

    Queries are preallocated for `T_in <= t_in_max` (default 8192) and sliced
    to the runtime T_out, so a single instance handles any T_in in the range.
    """

    def __init__(
        self,
        *,
        d_model: int,
        target_ratio: float,
        t_in_max: int = 8192,
    ) -> None:
        super().__init__()
        if not (0.0 < target_ratio <= 1.0):
            raise ValueError(
                f"target_ratio must be in (0, 1]; got {target_ratio} for XAttnCompressor."
            )

        self.d_model = d_model
        self.target_ratio = target_ratio
        self.t_in_max = t_in_max

        # n_heads convention: head_dim ~= 64 (see SPEC §3.3 implementation note).
        self.n_heads = max(1, d_model // 64)
        if d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by n_heads ({self.n_heads})."
            )
        self.head_dim = d_model // self.n_heads

        t_out_max = max(1, math.ceil(t_in_max * target_ratio))
        # Learned queries: small init so initial output is near-zero before training.
        self.queries = nn.Parameter(torch.randn(t_out_max, d_model) * 0.02)
        self.kv = nn.Linear(d_model, 2 * d_model, bias=False)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def _t_out(self, T_in: int) -> int:
        return max(1, math.ceil(T_in * self.target_ratio))

    def receptive_field_map(self, T_in: int) -> list[int]:
        T_out = self._t_out(T_in)
        e = [math.ceil((j + 1) * T_in / T_out) - 1 for j in range(T_out)]
        # Clamp to T_in - 1 (guards against any FP edge-case at j = T_out - 1).
        e = [min(T_in - 1, max(0, v)) for v in e]
        # Non-decreasing invariant (CRITICAL for U1).
        for j in range(1, len(e)):
            assert e[j] >= e[j - 1], f"e is not non-decreasing at j={j}: {e}"
        return e

    def _build_mask(self, T_in: int, T_out: int, device: torch.device) -> torch.Tensor:
        """Boolean mask of shape (T_out, T_in); True means *allowed* to attend.

        SDPA convention: `attn_mask` is added to attention scores. We build a
        bool mask where `True` = keep, `False` = mask out (will become -inf).
        """
        e = self.receptive_field_map(T_in)
        # mask[j, i] = (i <= e[j])
        i_idx = torch.arange(T_in, device=device).unsqueeze(0)  # (1, T_in)
        e_t = torch.tensor(e, device=device, dtype=i_idx.dtype).unsqueeze(1)  # (T_out, 1)
        return i_idx <= e_t  # (T_out, T_in) bool

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """h: (B, T_in, D) -> (B, T_out, D)."""
        B, T_in, D = h.shape
        if T_in > self.t_in_max:
            raise ValueError(
                f"XAttnCompressor was sized for t_in_max={self.t_in_max}; got T_in={T_in}."
            )
        T_out = self._t_out(T_in)

        # Project queries/keys/values.
        q_raw = self.queries[:T_out]  # (T_out, D)
        q = self.q_proj(q_raw).view(T_out, self.n_heads, self.head_dim)
        # (B, T_out, H, Dh) -> (B, H, T_out, Dh).
        q = q.unsqueeze(0).expand(B, T_out, self.n_heads, self.head_dim).transpose(1, 2)

        kv = self.kv(h).view(B, T_in, 2, self.n_heads, self.head_dim)
        k, v = kv.unbind(dim=2)
        k = k.transpose(1, 2)  # (B, H, T_in, Dh)
        v = v.transpose(1, 2)

        # Causal bipartite mask (T_out, T_in). Broadcast to (B, H, T_out, T_in).
        mask = self._build_mask(T_in=T_in, T_out=T_out, device=h.device)

        out = torch.nn.functional.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask,  # bool: True = attend, False = mask out
        )
        # (B, H, T_out, Dh) -> (B, T_out, D).
        out = out.transpose(1, 2).contiguous().view(B, T_out, D)
        return self.out_proj(out)


# ---------------------------------------------------------------------------
# 2. MergeCompressor.
# ---------------------------------------------------------------------------


class MergeCompressor(Compressor):
    """Adjacent-pair causal merges with a learned saliency gate.

    Each output position `j` is a gated combination of fine pair `(2j, 2j+1)`:

        out[j] = (1 - g_j) * h[2j] + g_j * h[2j+1]

    where `g_j = sigmoid(MLP([h[2j], h[2j+1]]))` is a per-pair saliency gate
    (small 2-layer MLP from `2D -> 1`). For odd `T_in`, the final fine token is
    emitted as a singleton (so output length = ceil(T_in/2)) — the choice of
    `ceil` (rather than `floor`) is so we never drop information.

    This is the v1 causal restriction of ToMe: only same-stage adjacent pairs
    merge, no bipartite shuffling, and no recursive merging. As a consequence
    `target_ratio` near 0.5 maps cleanly to a single round of merges; ratios
    above ~0.55 are not supported in v1 (would require recursion).

    Note on gate causality vs the SPEC's "i absorbs i-1" formula
    -----------------------------------------------------------
    SPEC §3.3.2 phrases the merge as "token i absorbs i-1, gated by a saliency
    g_i ∈ [0,1]". Concretely: pair = (left, right) = (h[2j], h[2j+1]); gate
    `g_j` is computed from the pair; output absorbs left into right. The
    receptive field of coarse j is `[2j, 2j+1]` so e[j] = 2j+1 (or T_in-1 for
    the trailing singleton when T_in is odd). All pair gates are computed
    in parallel from local pairs, so causality is automatic.
    """

    def __init__(self, *, d_model: int, target_ratio: float) -> None:
        super().__init__()
        if not (0.0 < target_ratio <= 1.0):
            raise ValueError(
                f"target_ratio must be in (0, 1]; got {target_ratio} for MergeCompressor."
            )
        self.d_model = d_model
        self.target_ratio = target_ratio

        # Saliency gate: (2D -> hidden -> 1) + sigmoid. SPEC says "small MLP";
        # we use a single hidden layer of width D (cheap, expressive enough).
        self.gate = nn.Sequential(
            nn.Linear(2 * d_model, d_model, bias=True),
            nn.GELU(),
            nn.Linear(d_model, 1, bias=True),
        )

    def receptive_field_map(self, T_in: int) -> list[int]:
        T_out = math.ceil(T_in / 2)
        e = []
        for j in range(T_out):
            right = 2 * j + 1
            if right >= T_in:
                # Trailing singleton: only fine index 2j is consumed.
                right = T_in - 1
            e.append(right)
        # Non-decreasing by construction.
        for j in range(1, len(e)):
            assert e[j] >= e[j - 1], f"e is not non-decreasing at j={j}: {e}"
        return e

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """h: (B, T_in, D) -> (B, ceil(T_in/2), D)."""
        B, T_in, D = h.shape
        T_out = math.ceil(T_in / 2)

        # Even body: indices 0, 2, 4, ..., 2*(T_pairs - 1).
        T_pairs = T_in // 2  # number of full (2j, 2j+1) pairs
        if T_pairs > 0:
            left = h[:, 0 : 2 * T_pairs : 2, :]   # (B, T_pairs, D) — h[2j]
            right = h[:, 1 : 2 * T_pairs : 2, :]  # (B, T_pairs, D) — h[2j+1]
            pair = torch.cat([left, right], dim=-1)  # (B, T_pairs, 2D)
            g = torch.sigmoid(self.gate(pair))  # (B, T_pairs, 1)
            merged = (1.0 - g) * left + g * right  # (B, T_pairs, D)
        else:
            merged = h.new_zeros((B, 0, D))

        if T_in % 2 == 1:
            # Trailing singleton: pass h[T_in - 1] through unchanged.
            tail = h[:, T_in - 1 : T_in, :]
            out = torch.cat([merged, tail], dim=1)
        else:
            out = merged

        assert out.shape == (B, T_out, D), f"shape mismatch: {out.shape} vs {(B, T_out, D)}"
        return out


# ---------------------------------------------------------------------------
# 3. PoolPrefixCompressor.
# ---------------------------------------------------------------------------


class PoolPrefixCompressor(Compressor):
    """Equal-width contiguous mean-pool with a thin learnable linear projection.

    `T_out = ceil(T_in * target_ratio)`. Coarse position `j` is the mean of
    `h[b(j) : b(j+1)]` with `b(j) = floor(j * T_in / T_out)`. Non-overlapping
    chunks; non-causal block pooling that bridges into the future is forbidden
    by construction (e_s[j] = b(j+1) - 1 is non-decreasing and strictly < T_in).

    The mean-pool is parameter-free; we add a single `nn.Linear(D, D)` after
    pooling so the gradient can update *something* (otherwise the compressor
    has zero learnable params and the C-axis ablation degenerates trivially).
    """

    def __init__(self, *, d_model: int, target_ratio: float) -> None:
        super().__init__()
        # Forbidden case (test_pool_prefix_target_ratio_zero_raises).
        assert target_ratio > 0.0, (
            f"PoolPrefixCompressor requires target_ratio > 0; got {target_ratio}."
        )
        if target_ratio > 1.0:
            raise ValueError(
                f"target_ratio must be in (0, 1]; got {target_ratio} for PoolPrefixCompressor."
            )
        self.d_model = d_model
        self.target_ratio = target_ratio
        self.proj = nn.Linear(d_model, d_model, bias=True)

    def _boundaries(self, T_in: int) -> list[int]:
        """Compute b(j) for j in 0..T_out (inclusive) — len T_out + 1."""
        T_out = max(1, math.ceil(T_in * self.target_ratio))
        b = [math.floor(j * T_in / T_out) for j in range(T_out + 1)]
        # Force the last boundary to T_in (handles FP edge-cases at j = T_out).
        b[-1] = T_in
        # Ensure each chunk is non-empty: if b[j+1] == b[j], bump b[j+1].
        # (For ceil(T_in * r) with r > 0 and T_in > 0, this should not happen,
        # but we defensively guarantee non-emptiness so mean is well-defined.)
        for j in range(1, len(b)):
            if b[j] <= b[j - 1]:
                b[j] = min(T_in, b[j - 1] + 1)
        return b

    def receptive_field_map(self, T_in: int) -> list[int]:
        b = self._boundaries(T_in)
        e = [b[j + 1] - 1 for j in range(len(b) - 1)]
        for j in range(1, len(e)):
            assert e[j] >= e[j - 1], f"e is not non-decreasing at j={j}: {e}"
        return e

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """h: (B, T_in, D) -> (B, T_out, D)."""
        B, T_in, D = h.shape
        b = self._boundaries(T_in)
        T_out = len(b) - 1

        chunks = []
        for j in range(T_out):
            chunk = h[:, b[j] : b[j + 1], :].mean(dim=1, keepdim=True)  # (B, 1, D)
            chunks.append(chunk)
        pooled = torch.cat(chunks, dim=1)  # (B, T_out, D)
        return self.proj(pooled)
