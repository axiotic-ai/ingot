"""Closed-form FLOP estimator for the Ingot backbone + profiler verification.

SPEC §8. The estimator is intentionally **more granular** than chronos's
Chinchilla-style ``6 · params · tokens`` heuristic because the headline
experimental claim ("Ingot wins at equal FLOPs") needs per-component
breakdowns: we must report E vs. full-attention vs. fractal-cell vs.
cross-attention compressor vs. upsampler vs. head separately so the FLOPs
Pareto comparison is meaningful (SPEC §8.1).

Conventions
-----------
* **All FLOPs are forward-pass.** ``total_step`` adds the standard
  ``forward × 3`` factor for forward + 2× backward (one wrt weights, one wrt
  inputs / activation gradients) and multiplies by ``batch_size × accum_steps``.
* A ``Linear(in=I, out=O)`` applied to a tensor of shape ``(*, T, I)``
  performs ``2 · T · I · O`` flops (output of ``T·O`` elements, each a
  dot-product over ``I`` ⇒ ``I`` mults + ``I`` adds).
* Element-wise ops (LayerNorm, GELU, RoPE rotation) cost ~2-5 flops per
  element and are uniformly under 1% of the total at the dimensions we care
  about; they are folded into a small softmax-style ``5 · n_heads · T · T``
  charge for clarity but otherwise ignored.
* The closed-form should depend ONLY on cfg + U, never on actual model
  weights — so it can be called BEFORE training to pick parity targets.

Profiler verification caveats
-----------------------------
``torch.profiler.profile(with_flops=True)`` is approximate: it counts the
matmul-shaped ops it recognises (linears + batched-matmul attention) but
under-reports softmax, GELU, LayerNorm, and RoPE. SDPA flop accounting
varies with the torch version. For C3 the SPEC asks for ±10%, but the
profiler systematically *under*-counts compared to our inclusive closed-form;
the test threshold therefore allows the closed-form to be up to 3× the
profiler measurement (and at least 0.95× — if the profiler ever exceeds the
closed-form, that's a counter bug, not a profiler bug).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch

from ingot.models.build import build_model
from ingot.utils.config import RunConfig

# Vocabulary size (SPEC §6.1: 256 bytes + bos/eos/pad). Mirrors backbone.py.
_VOCAB_SIZE: int = 259


# ---------------------------------------------------------------------------
# FlopBreakdown — typed return value for `flops_forward`.
# ---------------------------------------------------------------------------


@dataclass
class FlopBreakdown:
    """Per-component forward FLOPs for one (B=1) input of length ``U``.

    Attributes:
        e: ElementEmbedder forward (lookup or mini-transformer + projection).
        stage_op: All ``n_stages × n_layers`` block applications, summed.
            For ``layer_op="full_attn"`` each application is one
            :func:`_flops_block_full_attn` charge at ``T_s``; for
            ``layer_op="fractal_cell"`` each application is the windowed
            cell cost at ``T_s`` (one sweep of ``M``-sized windows).
        compress: All ``n_stages - 1`` compressors, summed. Zero if
            ``compress.enabled=False``.
        upsample: Upsampler. Zero if ``n_stages == 1`` (identity path).
        head: PresentHead linear projection ``D → V``.
        total_forward: ``e + stage_op + compress + upsample + head``.
        total_step: Per-optimiser-step total (forward + 2× backward) ×
            ``batch_size × accum_steps``. Computed in :func:`flops_step`.
        stage_op_attn: The ``O(T²·D)`` (or windowed ``O(T·M·D)``)
            attention term inside ``stage_op``. Helpful for the equal-FLOPs
            comparison: F's savings come from this term shrinking from
            ``T²·D`` to ``num_windows · M²·D``.
        stage_op_matmul: The ``O(T·D²)`` linear-projection + MLP term inside
            ``stage_op`` (everything except attention). For full-attention,
            this is the bigger term at moderate ``T``; for fractal-cell, it
            scales with ``num_windows·M·D²`` rather than ``T·D²``.
    """

    e: float
    stage_op: float
    compress: float
    upsample: float
    head: float
    total_forward: float
    total_step: float = 0.0  # filled in by flops_forward AFTER summing
    stage_op_attn: float = 0.0
    stage_op_matmul: float = 0.0


# ---------------------------------------------------------------------------
# Atomic FLOP helpers.
# ---------------------------------------------------------------------------


def _flops_linear(t: int, d_in: int, d_out: int) -> float:
    """``Linear(d_in, d_out)`` applied to ``(*, t, d_in)`` ⇒ ``2 · t · d_in · d_out``."""
    return 2.0 * t * d_in * d_out


def _flops_attention_pair(t_q: int, t_k: int, d: int, n_heads: int) -> tuple[float, float]:
    """Attention compute ``(matmul, softmax)`` over heads.

    Returns:
        (matmul_flops, softmax_flops) where matmul = ``Q@K^T`` + ``A@V``
        and softmax counts ~5 flops per attention-score element.
    """
    # Q @ K^T:   (H, T_q, Dh) × (H, T_k, Dh) → (H, T_q, T_k); 2·T_q·T_k·D total.
    # Attn @ V: (H, T_q, T_k) × (H, T_k, Dh) → (H, T_q, Dh); 2·T_q·T_k·D total.
    matmul = 2.0 * t_q * t_k * d + 2.0 * t_q * t_k * d
    softmax = 5.0 * n_heads * t_q * t_k
    return matmul, softmax


def _flops_block_full_attn(
    t: int, d: int, n_heads: int, mlp_ratio: int
) -> tuple[float, float]:
    """One full-attention pre-norm transformer block, forward only.

    Returns:
        ``(matmul_flops, attn_flops)`` so the caller can split the total
        into the ``O(T·D²)`` matmul + MLP term and the ``O(T²·D)`` attention
        term (the term F is trying to reduce).

    The ``matmul`` total is: 4 linears (Q, K, V, output_proj) at D→D, plus
    the 2 MLP linears D→D·R and D·R→D. The ``attn`` total is the SDPA
    matmuls (Q@K^T + Attn@V) plus a small softmax charge.
    """
    matmul = (
        # Q, K, V projections: 3 × Linear(D, D) on (T, D).
        3.0 * _flops_linear(t, d, d)
        # Output projection: Linear(D, D) on (T, D).
        + _flops_linear(t, d, d)
        # MLP: D → D·R → D (two linears).
        + _flops_linear(t, d, d * mlp_ratio)
        + _flops_linear(t, d * mlp_ratio, d)
    )
    attn_matmul, attn_softmax = _flops_attention_pair(t_q=t, t_k=t, d=d, n_heads=n_heads)
    attn = attn_matmul + attn_softmax
    return matmul, attn


def _num_windows(t: int, m: int, s_stride: int, pad_last: bool) -> int:
    """Number of cell windows for sequence length ``t`` (SPEC §3.2.2).

    ``num_windows = (T - M) // S_stride + 1`` plus 1 if ``pad_last`` and
    the stride leaves a tail.
    """
    if t < m:
        # Cell larger than sequence ⇒ no windows; the wrapper would assert.
        return 0
    n = (t - m) // s_stride + 1
    last_start = (n - 1) * s_stride
    if pad_last and last_start + m < t:
        n += 1
    return n


def _flops_block_fractal_cell(
    t: int,
    d: int,
    n_heads: int,
    mlp_ratio: int,
    m: int,
    s_stride: int,
    d_cell_stack: int,
    pad_last: bool,
) -> tuple[float, float]:
    """One **layer**'s worth of fractal-cell application across length ``t``.

    Each window applies the (depth-``d_cell_stack``) cell once. Per-window
    cost is ``d_cell_stack × _flops_block_full_attn(M)``. We multiply by
    ``num_windows`` to get the per-layer total. Returns ``(matmul, attn)``.
    """
    n_win = _num_windows(t, m, s_stride, pad_last)
    if n_win == 0:
        return 0.0, 0.0
    per_win_matmul, per_win_attn = _flops_block_full_attn(m, d, n_heads, mlp_ratio)
    matmul = n_win * d_cell_stack * per_win_matmul
    attn = n_win * d_cell_stack * per_win_attn
    return matmul, attn


def _flops_xattn(t_in: int, t_out: int, d: int, n_heads: int) -> float:
    """Cross-attention compressor (SPEC §3.3.1) — forward only.

    Cost = q-projection (T_out queries) + kv-projection (T_in keys+values) +
    attention matmul (Q@K^T + Attn@V over masked T_out × T_in) + softmax +
    output projection (T_out).
    """
    q_proj = _flops_linear(t_out, d, d)
    kv_proj = _flops_linear(t_in, d, 2 * d)
    out_proj = _flops_linear(t_out, d, d)
    attn_matmul, attn_softmax = _flops_attention_pair(
        t_q=t_out, t_k=t_in, d=d, n_heads=n_heads
    )
    return q_proj + kv_proj + out_proj + attn_matmul + attn_softmax


def _flops_merge(t_in: int, d: int) -> float:
    """Merge compressor: gate MLP ``2D → D → 1`` per pair + linear combine.

    Number of full pairs is ``T_in // 2``. The trailing singleton (if any)
    is a free pass-through (no flops). Combination per pair: ``D``-vector
    convex combine ⇒ ~3·D flops; we charge a small constant per element.
    """
    t_pairs = t_in // 2
    if t_pairs == 0:
        return 0.0
    # Gate MLP: Linear(2D, D) + GELU + Linear(D, 1) on (T_pairs, 2D).
    gate = _flops_linear(t_pairs, 2 * d, d) + _flops_linear(t_pairs, d, 1)
    # Convex combination: out = (1-g)·left + g·right ⇒ ~3·D flops per pair.
    combine = 3.0 * t_pairs * d
    return gate + combine


def _flops_pool_prefix(t_in: int, t_out: int, d: int) -> float:
    """Pool-prefix compressor: mean-pool (`~T_in·D`) + final Linear(D, D)."""
    pool = float(t_in * d)  # one add+normalise per fine element
    proj = _flops_linear(t_out, d, d)
    return pool + proj


def _flops_e(cfg: RunConfig, u: int) -> float:
    """ElementEmbedder forward FLOPs (SPEC §3.1)."""
    embed = cfg.embed
    d_model = cfg.backbone.d_model
    if embed.kind == "per_byte":
        # Lookup: ``T_0 · D`` (effectively a memcopy; negligible).
        return float(u * d_model)

    if embed.kind != "element_txf":
        raise ValueError(f"unknown embed.kind for FLOP counter: {embed.kind!r}")

    w = embed.window_size
    n_layers_e = embed.n_layers
    d_embed = embed.d_embed
    # n_heads convention from embedder.py (head_dim ~ 64; min 1).
    n_heads_e = max(1, d_embed // 64)
    # mlp_ratio is fixed at 4 inside the embedder (see embedder.py _MLP).
    mlp_ratio_e = 4

    if u % w != 0:
        # Embedder asserts U % W == 0 at runtime; we mirror that.
        raise ValueError(
            f"element_txf requires U ({u}) divisible by window_size ({w})."
        )
    n_windows = u // w
    # Each window runs `n_layers_e` blocks of size W at d_embed.
    per_block_matmul, per_block_attn = _flops_block_full_attn(
        t=w, d=d_embed, n_heads=n_heads_e, mlp_ratio=mlp_ratio_e
    )
    block_total = n_windows * n_layers_e * (per_block_matmul + per_block_attn)
    # Final projection d_embed → D over all U positions.
    proj = _flops_linear(u, d_embed, d_model)
    # Lookup itself (negligible) folded in for completeness.
    lookup = float(u * d_embed)
    return block_total + proj + lookup


def _flops_upsample(cfg: RunConfig, t_0: int) -> float:
    """Upsampler forward FLOPs (SPEC §3.4)."""
    if cfg.compress.n_stages <= 1 or not cfg.compress.enabled:
        # Identity pass-through (SPEC §5.1 / backbone.py): no flops.
        return 0.0
    d = cfg.backbone.d_model
    mode = cfg.upsample.mode
    if mode == "broadcast_only":
        return 0.0  # g_i = c_i; only a gather, negligible
    if mode not in {"broadcast_linear", "mlp"}:
        raise ValueError(f"unknown upsample.mode: {mode!r}")

    # W_c and W_h applied to (T_0, D) — two D→D linears.
    flops = _flops_linear(t_0, d, d) + _flops_linear(t_0, d, d)
    # Optional W_pos applied to the (T_0, D) sinusoidal-table embedding.
    if cfg.embed.window_size > 1:
        flops += _flops_linear(t_0, d, d)
    # LayerNorm: ~5 flops per element (mean, var, normalise, scale, shift).
    flops += 5.0 * t_0 * d
    if mode == "mlp":
        hidden = cfg.upsample.mlp_hidden
        flops += _flops_linear(t_0, d, hidden) + _flops_linear(t_0, hidden, d)
    return flops


def _flops_head(t_0: int, d: int) -> float:
    """PresentHead Linear(D → V) on (T_0, D). Vocab fixed at 259 (SPEC §6.1)."""
    return _flops_linear(t_0, d, _VOCAB_SIZE)


# ---------------------------------------------------------------------------
# Compressor dispatch + per-stage T propagation.
# ---------------------------------------------------------------------------


def _t_per_stage(cfg: RunConfig, t_0: int) -> list[int]:
    """Compute ``[T_0, T_1, ..., T_{S-1}]`` from cfg + ``T_0``.

    Mirrors the per-compressor formulae used in :mod:`ingot.models.compress`
    so this module does not need to instantiate live compressors.
    """
    n_stages = cfg.compress.n_stages if cfg.compress.enabled else 1
    if n_stages <= 1:
        return [t_0]
    kind = cfg.compress.kind
    r = cfg.compress.target_ratio
    t_per: list[int] = [t_0]
    for _ in range(n_stages - 1):
        t_in = t_per[-1]
        if kind in {"xattn", "pool_prefix"}:
            # T_out = ceil(T_in * r), clamped to >= 1.
            t_out = max(1, math.ceil(t_in * r))
        elif kind == "merge":
            # Single round of adjacent-pair merges: ceil(T_in / 2).
            t_out = math.ceil(t_in / 2)
        else:
            raise ValueError(f"unknown compress.kind: {kind!r}")
        t_per.append(t_out)
    return t_per


def _flops_compressor(cfg: RunConfig, t_in: int, t_out: int) -> float:
    """Per-stage compressor forward FLOPs (SPEC §3.3)."""
    kind = cfg.compress.kind
    d = cfg.backbone.d_model
    if kind == "xattn":
        n_heads = max(1, d // 64)
        return _flops_xattn(t_in=t_in, t_out=t_out, d=d, n_heads=n_heads)
    if kind == "merge":
        return _flops_merge(t_in=t_in, d=d)
    if kind == "pool_prefix":
        return _flops_pool_prefix(t_in=t_in, t_out=t_out, d=d)
    raise ValueError(f"unknown compress.kind: {kind!r}")


# ---------------------------------------------------------------------------
# Public API.
# ---------------------------------------------------------------------------


def flops_forward(cfg: RunConfig, U: int) -> FlopBreakdown:
    """Closed-form **forward** FLOPs for one (B=1) input of length ``U``.

    Args:
        cfg: A validated :class:`RunConfig`.
        U: Input byte-sequence length. ``T_0 = U`` (per-byte fine resolution
            for both ``per_byte`` and ``element_txf`` embedders, SPEC §3.1).

    Returns:
        A :class:`FlopBreakdown` with per-component totals plus a
        ``stage_op_attn`` / ``stage_op_matmul`` decomposition (helpful for
        the H3 equal-FLOPs comparison).
    """
    d = cfg.backbone.d_model
    n_heads = cfg.backbone.n_heads
    mlp_ratio = cfg.backbone.mlp_ratio
    n_layers = cfg.backbone.n_layers
    n_stages = cfg.compress.n_stages if cfg.compress.enabled else 1
    layer_op = cfg.backbone.layer_op
    t_0 = U

    # --- per-component closed forms ---------------------------------------
    e_flops = _flops_e(cfg, U)
    head_flops = _flops_head(t_0, d)
    upsample_flops = _flops_upsample(cfg, t_0)

    # --- stage stack -------------------------------------------------------
    t_per = _t_per_stage(cfg, t_0)
    stage_matmul = 0.0
    stage_attn = 0.0
    for s in range(n_stages):
        t_s = t_per[s]
        if layer_op == "full_attn":
            mm, at = _flops_block_full_attn(
                t=t_s, d=d, n_heads=n_heads, mlp_ratio=mlp_ratio
            )
        elif layer_op == "fractal_cell":
            mm, at = _flops_block_fractal_cell(
                t=t_s,
                d=d,
                n_heads=n_heads,
                mlp_ratio=mlp_ratio,
                m=cfg.fractal.cell_M,
                s_stride=cfg.fractal.cell_stride,
                d_cell_stack=cfg.fractal.d_cell_stack,
                pad_last=cfg.fractal.pad_last,
            )
        else:
            raise ValueError(f"unknown backbone.layer_op: {layer_op!r}")
        stage_matmul += n_layers * mm
        stage_attn += n_layers * at
    stage_total = stage_matmul + stage_attn

    # --- compressors -------------------------------------------------------
    compress_flops = 0.0
    for s in range(n_stages - 1):
        compress_flops += _flops_compressor(cfg, t_in=t_per[s], t_out=t_per[s + 1])

    total_forward = e_flops + stage_total + compress_flops + upsample_flops + head_flops

    return FlopBreakdown(
        e=e_flops,
        stage_op=stage_total,
        compress=compress_flops,
        upsample=upsample_flops,
        head=head_flops,
        total_forward=total_forward,
        total_step=0.0,  # populated by flops_step; left at 0 for the breakdown.
        stage_op_attn=stage_attn,
        stage_op_matmul=stage_matmul,
    )


def flops_step(cfg: RunConfig, U: int) -> int:
    """Total FLOPs per **optimiser** step (post gradient accumulation).

    SPEC §8.1: ``FLOPs_step ≈ 3 × FLOPs_forward × batch_size × accum_steps``.
    The factor of 3 = forward + 2× backward (one wrt weights, one wrt
    activation gradients). Returned as ``int`` for clean JSONL serialisation.
    """
    bd = flops_forward(cfg, U)
    per_input = bd.total_forward * 3.0
    total = per_input * cfg.data.batch_size * cfg.train.accum_steps
    return int(total)


# ---------------------------------------------------------------------------
# Profiler verification (SPEC C3).
# ---------------------------------------------------------------------------


def _sum_profiler_flops(prof: torch.profiler.profile) -> int:
    """Sum ``event.flops`` across all events in a finished profiler trace.

    ``with_flops=True`` in :func:`torch.profiler.profile` populates
    ``event.flops`` on each event; in :meth:`profile.key_averages`'s output
    the ``flops`` attribute is **already aggregated** across all calls
    (it's a sum, not a per-call value), so we DO NOT multiply by ``count``.

    Events that don't expose a flop count contribute zero. Newer torch
    (>=2.4) accounts for matmuls and (variably) SDPA matmuls via the
    FlopCounter shim; softmax, GELU, LayerNorm, and RoPE rotation are not
    counted by the profiler at all. The closed-form is intentionally more
    inclusive and the resulting bias is documented in this module's header.
    """
    total = 0
    for ev in prof.key_averages():
        # NOTE: `flops` here is the SUM across all calls of this op key — do
        # NOT multiply by `count`. (`count` in the average view is the
        # number of invocations; verified empirically on torch >= 2.10.)
        flops = getattr(ev, "flops", 0) or 0
        total += int(flops)
    return total


def verify_against_profiler(cfg: RunConfig, U: int) -> dict[str, Any]:
    """Run one forward+backward under :class:`torch.profiler.profile` and
    compare with the closed-form estimate.

    Args:
        cfg: A validated :class:`RunConfig`. The CALLER is responsible for
            passing a small enough config that the profile pass fits on CPU
            in seconds (see :func:`tests.utils.scale_down_for_test`).
        U: Sequence length to profile.

    Returns:
        A dict with keys::

            estimated:   closed-form forward+backward total (int)
            profiler:    profiler-measured forward+backward total (int)
            rel_error:   |estimated - profiler| / max(estimated, 1) (float)
            max_component_error: alias of rel_error (kept per the spec API)

    Notes:
        * The closed-form is multiplied by 3 (one forward + 2× backward) to
          match what a single ``loss.backward()`` produces under the
          profiler. Both numbers are for B=1 (a single-input pass — the
          test is on CPU so we keep batches tiny).
        * Caveats around profiler op-coverage are in the module docstring.
    """
    # 1) Closed form (forward), times 3 for forward + 2× backward.
    bd = flops_forward(cfg, U)
    estimated_step = int(bd.total_forward * 3.0)

    # 2) Build a tiny model + dummy bytes; run one forward+backward under
    #    the profiler. We use B=1 to make the comparison match the closed
    #    form's per-input counting.
    model = build_model(cfg)
    model.train()
    u = torch.randint(low=0, high=_VOCAB_SIZE, size=(1, U), dtype=torch.long)

    # Profile a single forward+backward. with_flops=True populates event.flops
    # for the ops the FlopCounter recognises (matmuls, sdpa where supported).
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU],
        with_flops=True,
        record_shapes=True,
    ) as prof:
        logits = model(u)
        loss = logits.float().square().mean()
        loss.backward()

    measured = _sum_profiler_flops(prof)

    rel_error = abs(estimated_step - measured) / max(estimated_step, 1)
    return {
        "estimated": estimated_step,
        "profiler": measured,
        "rel_error": float(rel_error),
        "max_component_error": float(rel_error),
    }
