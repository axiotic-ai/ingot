"""Upsampler U: maps post-compression coarse states back to fine resolution.

SPEC §3.4 / contract U1 (§4): output `g_i` depends only on coarse states whose
composed receptive field is strictly prior to fine index `i`, plus on fine
states `0..i`. Implemented via a precomputed index `j_star_minus_1[i]` =
"the largest coarse `j` whose composed receptive field ends ≤ i - 1" (or -1
if none — in which case a learned start vector is used).

The composition walks back from the last stage's compressor through all upstream
compressors in reverse, each applying its `receptive_field_map(T_in)`.

Modes (selected by `upsample_cfg.mode`):
    - "broadcast_linear" (default): g_i = LN(W_c c_i + W_h h_fine_i [+ W_pos p])
    - "mlp"                       : same, then a 2-layer MLP D -> mlp_hidden -> D.
    - "broadcast_only"            : g_i = c_i. Only valid when embed.kind=
                                    "element_txf" AND embed.window_size==1
                                    (assertion at construction).

Degenerate case: `n_stages == 1` ⇒ no compressors ⇒ identity pass-through of
`h_fine`. `set_lengths(T_0, T_0)` is then trivially valid.
"""

from __future__ import annotations

import torch
from torch import nn

from ingot.models.compress import Compressor
from ingot.utils.config import EmbedConfig, UpsampleConfig

# ---------------------------------------------------------------------------
# Composed receptive-field algorithm (U1).
# ---------------------------------------------------------------------------


def _compose_e_total(
    j_coarse: int,
    compressors_in_stage_order: list[Compressor],
    T_per_stage: list[int],
) -> int:
    """Map a last-stage coarse index back to fine-stage-0.

    `T_per_stage[s]` is the input length to stage `s`. Stage `s` has compressor
    `compressors_in_stage_order[s]` mapping `T_per_stage[s] -> T_per_stage[s+1]`.
    Walking from the last compressor down to stage 0, this returns the largest
    fine-stage-0 index that the last-stage coarse index `j_coarse` depends on.
    """
    k = j_coarse
    for s in reversed(range(len(compressors_in_stage_order))):
        e_s = compressors_in_stage_order[s].receptive_field_map(T_per_stage[s])
        # `e_s[k]` is the largest stage-s INPUT index that stage-(s+1) coarse k depends on.
        k = e_s[k]
    return k


def _compute_j_star_minus_1(
    T_0: int,
    T_coarse: int,
    compressors: list[Compressor],
    T_per_stage: list[int],
) -> torch.Tensor:
    """For each fine i in [0, T_0), find the largest coarse j with E_total(j) ≤ i - 1.

    Returns a `LongTensor` of shape `(T_0,)`. Entries equal to -1 mean no
    coarse token is strictly prior to fine index `i`; the caller substitutes a
    learned start vector for those positions.
    """
    e_total = [
        _compose_e_total(j, compressors, T_per_stage) for j in range(T_coarse)
    ]
    # `e_total` is non-decreasing because each per-stage `e_s` is non-decreasing.
    j_star = torch.full((T_0,), -1, dtype=torch.long)
    for i in range(T_0):
        lo, hi = 0, T_coarse - 1
        result = -1
        target = i - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            if e_total[mid] <= target:
                result = mid
                lo = mid + 1
            else:
                hi = mid - 1
        j_star[i] = result
    return j_star


def _compute_t_per_stage(T_0: int, compressors: list[Compressor]) -> list[int]:
    """Walk compressors to derive `[T_0, T_1, ..., T_{S-1}]`."""
    T_per: list[int] = [T_0]
    for c in compressors:
        T_per.append(len(c.receptive_field_map(T_per[-1])))
    return T_per


# ---------------------------------------------------------------------------
# Upsampler module.
# ---------------------------------------------------------------------------


class Upsampler(nn.Module):
    """Maps coarse states `(B, T_{S-1}, D)` + fine residual `(B, T_0, D)` → `(B, T_0, D)`.

    SPEC §3.4. The forward is byte-causal at every fine index `i` because:
      1. `c_i = h_coarse[j_star_minus_1[i]]` is a coarse state whose composed
         receptive field ends strictly before fine index `i`, or a learned
         start vector when no such coarse exists (`j_star_minus_1[i] = -1`).
      2. `h_fine[:, i]` is E's fine state at byte `i`, which by E1 depends only
         on bytes `≤ i`.
      3. `pos_emb(i mod W)` is a static positional bias that depends only on
         `i`, not on any input.
    """

    def __init__(
        self,
        upsample_cfg: UpsampleConfig,
        embed_cfg: EmbedConfig,
        *,
        d_model: int,
        compressors: list[Compressor],
        n_stages: int,
    ) -> None:
        super().__init__()
        if len(compressors) != n_stages - 1:
            raise ValueError(
                f"len(compressors) must equal n_stages - 1; got "
                f"{len(compressors)} vs {n_stages - 1}."
            )

        self.mode = upsample_cfg.mode
        self.d_model = d_model
        self.n_stages = n_stages
        self.window_size = embed_cfg.window_size

        # broadcast_only is highly restrictive (SPEC §3.4): only valid when E is
        # element_txf with W=1 (i.e., per-byte fine path inside E), else U1 fails
        # because there is no h_fine residual term to bring byte i's information.
        if self.mode == "broadcast_only" and (
            embed_cfg.kind != "element_txf" or embed_cfg.window_size != 1
        ):
            raise AssertionError(
                "upsample.mode='broadcast_only' requires embed.kind='element_txf' "
                "AND embed.window_size==1 (SPEC §3.4); got "
                f"kind={embed_cfg.kind!r}, window_size={embed_cfg.window_size}."
            )

        # Keep the compressors as a sub-list: we only ever READ their
        # `receptive_field_map`s; their parameters live in their owning backbone.
        # We store them in a `nn.ModuleList` only for trace-friendliness — but
        # since they're already registered elsewhere, we use a plain list to
        # avoid double-registration of params in the optimiser.
        self._compressors: list[Compressor] = list(compressors)

        # ---- Module wiring (mode-dependent) ---------------------------------
        if self.n_stages == 1:
            # Identity pass-through; no learnable params needed.
            return

        # Learned start vector for positions where j_star_minus_1[i] = -1.
        self.c_start = nn.Parameter(torch.zeros(d_model))

        if self.mode in ("broadcast_linear", "mlp"):
            self.W_c = nn.Linear(d_model, d_model, bias=False)
            self.W_h = nn.Linear(d_model, d_model, bias=False)
            # Drop the position term entirely when W==1: it would be a single
            # learned constant per fine position, which is redundant with the
            # downstream LayerNorm bias and the W_h / W_c biases (SPEC §3.4
            # explicitly says: "If W == 1, omit the position term entirely").
            if self.window_size > 1:
                self.pos_emb = nn.Embedding(self.window_size, d_model)
                self.W_pos = nn.Linear(d_model, d_model, bias=False)
            self.norm = nn.LayerNorm(d_model)

            if self.mode == "mlp":
                hidden = upsample_cfg.mlp_hidden
                self.mlp = nn.Sequential(
                    nn.Linear(d_model, hidden),
                    nn.GELU(),
                    nn.Linear(hidden, d_model),
                )
        elif self.mode == "broadcast_only":
            # No projection needed: g_i = c_i directly.
            pass
        else:
            raise ValueError(f"unknown upsample.mode: {self.mode!r}")

    # ----------------------------------------------------------------- caching
    def set_lengths(self, T_0: int, T_coarse: int) -> None:
        """Precompute `j_star_minus_1` for the given fine/coarse lengths.

        Stores the result and a complementary `is_start` boolean mask as
        non-persistent buffers (so they ride along to whatever device the
        module is on, but are not saved in checkpoints — they're a pure
        function of the lengths and compressor receptive fields).

        For `n_stages == 1` (no compressors), this is a no-op apart from
        recording `T_0` and asserting `T_coarse == T_0`.
        """
        if self.n_stages == 1:
            if T_coarse != T_0:
                raise ValueError(
                    f"n_stages==1: identity upsampler requires T_coarse == T_0; "
                    f"got T_0={T_0}, T_coarse={T_coarse}."
                )
            self._cached_T_0 = T_0
            self._cached_T_coarse = T_coarse
            return

        T_per_stage = _compute_t_per_stage(T_0, self._compressors)
        if T_per_stage[-1] != T_coarse:
            raise ValueError(
                f"T_coarse derived from compressors ({T_per_stage[-1]}) does not "
                f"match the value passed to set_lengths ({T_coarse})."
            )

        j_star = _compute_j_star_minus_1(
            T_0=T_0,
            T_coarse=T_coarse,
            compressors=self._compressors,
            T_per_stage=T_per_stage,
        )
        # Replace -1 sentinels with 0 in the gather index (we mask them out
        # afterwards with `c_start`). Keep the original index in a separate
        # buffer so callers can inspect `j_star_minus_1` directly.
        is_start = j_star.lt(0)
        gather_idx = j_star.clamp(min=0)

        # Re-register buffers (overwrite if already present).
        for name in ("j_star_minus_1", "_gather_idx", "_is_start"):
            if name in self._buffers:
                del self._buffers[name]
        self.register_buffer("j_star_minus_1", j_star, persistent=False)
        self.register_buffer("_gather_idx", gather_idx, persistent=False)
        self.register_buffer("_is_start", is_start, persistent=False)

        self._cached_T_0 = T_0
        self._cached_T_coarse = T_coarse

    # ------------------------------------------------------------------ forward
    def forward(self, h_coarse: torch.Tensor, h_fine: torch.Tensor) -> torch.Tensor:
        """`h_coarse: (B, T_{S-1}, D)`, `h_fine: (B, T_0, D)` → `(B, T_0, D)`."""
        if self.n_stages == 1:
            # Identity pass-through (h_coarse and h_fine should be equal upstream).
            return h_fine

        if "j_star_minus_1" not in self._buffers:
            raise RuntimeError(
                "Upsampler.forward called before set_lengths(); "
                "the backbone must call set_lengths(T_0, T_coarse) once before forward."
            )

        B, T_0, D = h_fine.shape
        _, T_coarse, _ = h_coarse.shape
        if self._cached_T_0 != T_0 or self._cached_T_coarse != T_coarse:
            raise RuntimeError(
                f"Upsampler input lengths (T_0={T_0}, T_coarse={T_coarse}) "
                f"do not match cached lengths "
                f"(T_0={self._cached_T_0}, T_coarse={self._cached_T_coarse}); "
                "call set_lengths() again."
            )

        # Gather coarse states at j_star_minus_1[i] for each fine i, then mask
        # out the -1 sentinels with the learned start vector.
        # gather_idx: (T_0,) → expand to (B, T_0, D) for torch.gather.
        gather_idx = self._gather_idx.view(1, T_0, 1).expand(B, T_0, D)
        c = h_coarse.gather(dim=1, index=gather_idx)  # (B, T_0, D)
        # Replace -1 entries with c_start (broadcast over batch & D).
        is_start = self._is_start.view(1, T_0, 1)  # (1, T_0, 1) bool
        c = torch.where(is_start, self.c_start.view(1, 1, D), c)

        if self.mode == "broadcast_only":
            return c

        # Linear mix of coarse and fine paths.
        g = self.W_c(c) + self.W_h(h_fine)
        if self.window_size > 1:
            # pos_idx[i] = i mod W. Cached on the right device via h_fine.
            pos_idx = torch.arange(T_0, device=h_fine.device) % self.window_size
            p = self.pos_emb(pos_idx)  # (T_0, D)
            g = g + self.W_pos(p).unsqueeze(0)  # broadcast over batch
        g = self.norm(g)

        if self.mode == "mlp":
            g = self.mlp(g)
        return g
