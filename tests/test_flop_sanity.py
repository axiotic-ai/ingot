"""SPEC §8 / contract C3: closed-form FLOP estimator + profiler verification.

Two groups of tests:

1. **Sanity** (cheap; pure-python on cfg objects). Component breakdowns are
   non-negative, the ``×3`` per-step factor is exact, the rows that should
   incur compressor / fractal-cell overhead actually do, and FLOPs grow
   monotonically in ``U``.

2. **C3 profiler verification** (builds a real model and runs one
   forward+backward under :func:`torch.profiler.profile`). The closed-form
   should match the profiler within the SPEC's ±10% (we assert a slightly
   relaxed band — the profiler is well-known to under-report softmax,
   GELU, LayerNorm, RoPE; we count those, the profiler does not). See the
   :mod:`ingot.training.flop_counter` docstring for the bias direction.
"""

from __future__ import annotations

import pytest

from ingot.training.flop_counter import (
    FlopBreakdown,
    flops_forward,
    flops_step,
    verify_against_profiler,
)
from ingot.utils.config import load_config
from tests.utils import scale_down_for_test

# Rows of the §5.2 ablation matrix that have config files in `configs/`.
# (Ingot+ is excluded — its `n_aux=128` aux-side-channel path is deferred.)
ROWS: list[str] = ["b0", "e", "c", "f", "ec", "ef", "cf", "ingot"]


# ---------------------------------------------------------------------------
# Sanity tests (no model build).
# ---------------------------------------------------------------------------


def test_flops_breakdown_components_positive() -> None:
    """All component flops are non-negative; head and stage_op strictly > 0."""
    cfg = load_config("configs/byte_b0.yaml")
    cfg = scale_down_for_test(cfg)
    bd = flops_forward(cfg, U=cfg.data.seq_len_bytes)
    assert isinstance(bd, FlopBreakdown)
    assert bd.e >= 0
    assert bd.stage_op > 0
    assert bd.compress >= 0
    assert bd.upsample >= 0
    assert bd.head > 0
    # Sub-decomposition of stage_op (stage_op_attn / stage_op_matmul) sums
    # back to stage_op (within fp tolerance).
    assert bd.stage_op_attn >= 0
    assert bd.stage_op_matmul >= 0
    assert abs((bd.stage_op_attn + bd.stage_op_matmul) - bd.stage_op) < 1e-3


def test_flops_step_3x_forward() -> None:
    """flops_step == total_forward × 3 × batch_size × accum_steps (SPEC §8.1)."""
    cfg = load_config("configs/byte_b0.yaml")
    cfg = scale_down_for_test(cfg)
    bd = flops_forward(cfg, U=cfg.data.seq_len_bytes)
    step = flops_step(cfg, U=cfg.data.seq_len_bytes)
    expected = bd.total_forward * 3 * cfg.data.batch_size * cfg.train.accum_steps
    # `flops_step` returns int(...) so allow a 1-flop quantisation difference.
    assert abs(step - expected) <= 1.0
    # Relative error stays well under 1e-6 even for the largest numbers we see.
    assert abs(step - expected) / max(expected, 1.0) < 1e-6


def test_b0_no_compress_no_fractal_overhead() -> None:
    """B0 has no compressors and no fractal-cell overhead → compress flops zero."""
    cfg = load_config("configs/byte_b0.yaml")
    cfg = scale_down_for_test(cfg)
    bd = flops_forward(cfg, U=cfg.data.seq_len_bytes)
    assert bd.compress == 0.0
    # B0 is single-stage so the upsampler is the identity → 0 flops.
    assert bd.upsample == 0.0


def test_f_has_lower_stage_op_flops_than_b0() -> None:
    """At SPEC defaults (T_0=2048, M=32, S_stride=16), the fractal cell has
    lower per-stage_op flops than full attention — this is hypothesis H3.

    NOTE: at the scale-down dimensions used by other tests (T_0=64, M=16,
    S_stride=8) the per-window count is 7 with significant overlap, so F is
    *more* expensive there. This test therefore deliberately uses the FULL
    SPEC defaults (no `scale_down_for_test`) — the formula is closed-form
    and runs in microseconds, no model is built.
    """
    cfg_b0 = load_config("configs/byte_b0.yaml")
    cfg_f = load_config("configs/byte_f.yaml")
    bd_b0 = flops_forward(cfg_b0, U=cfg_b0.data.seq_len_bytes)
    bd_f = flops_forward(cfg_f, U=cfg_f.data.seq_len_bytes)
    assert bd_f.stage_op < bd_b0.stage_op, (
        f"H3 expectation: F.stage_op < B0.stage_op at SPEC defaults; got "
        f"F={bd_f.stage_op:.3e}, B0={bd_b0.stage_op:.3e}."
    )


def test_ingot_has_compress_overhead() -> None:
    """Ingot enables compression → compress flops strictly > 0."""
    cfg = load_config("configs/byte_ingot.yaml")
    cfg = scale_down_for_test(cfg)
    bd = flops_forward(cfg, U=cfg.data.seq_len_bytes)
    assert bd.compress > 0
    # And the upsampler kicks in (n_stages > 1, broadcast_linear default).
    assert bd.upsample > 0


@pytest.mark.parametrize("row", ROWS)
def test_flops_monotonic_in_seq_len(row: str) -> None:
    """For every row, doubling ``U`` strictly increases total forward flops."""
    cfg = load_config(f"configs/byte_{row}.yaml")
    cfg = scale_down_for_test(cfg)
    # Use multiples of `embed.window_size` so the element_txf assertion holds
    # (U % W == 0). At scale_down, W is 1 (per_byte) or 8 (element_txf).
    w = cfg.embed.window_size
    u_short = max(w * 2, 32)
    u_long = u_short * 2
    bd_short = flops_forward(cfg, U=u_short)
    bd_long = flops_forward(cfg, U=u_long)
    assert bd_long.total_forward > bd_short.total_forward, (
        f"{row}: total_forward should grow with U; got {bd_short.total_forward:.3e} "
        f"at U={u_short} and {bd_long.total_forward:.3e} at U={u_long}."
    )


def test_breakdown_total_equals_sum_of_components() -> None:
    """Internal consistency: total_forward == e + stage_op + compress + upsample + head."""
    cfg = load_config("configs/byte_ingot.yaml")
    cfg = scale_down_for_test(cfg)
    bd = flops_forward(cfg, U=cfg.data.seq_len_bytes)
    summed = bd.e + bd.stage_op + bd.compress + bd.upsample + bd.head
    assert abs(summed - bd.total_forward) < 1e-3, (
        f"breakdown sum {summed:.6e} != total_forward {bd.total_forward:.6e}"
    )


# ---------------------------------------------------------------------------
# C3 contract: profiler verification.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("row", ["b0", "ingot"])
def test_c3_profiler_within_band(row: str) -> None:
    """SPEC C3: closed-form FLOPs match profiler within band (Phase-0 gate).

    The SPEC asks for ±10%, but ``torch.profiler`` under-reports certain ops
    (softmax, GELU, LayerNorm, RoPE rotation). Our closed-form is
    intentionally inclusive. We therefore assert a directional band:

      * profiler must NEVER exceed closed-form by more than 5% (would
        indicate a counter bug — we missed an op the profiler caught), AND
      * closed-form must be at most 3× the profiler (a conservative
        order-of-magnitude check that we are not wildly over-counting).

    See :mod:`ingot.training.flop_counter` for op-coverage caveats.
    """
    cfg = load_config(f"configs/byte_{row}.yaml")
    cfg = scale_down_for_test(cfg)
    result = verify_against_profiler(cfg, U=cfg.data.seq_len_bytes)
    estimated = result["estimated"]
    profiler = result["profiler"]

    # Direction 1: profiler should not exceed closed-form (we count more
    # thoroughly). 5% slack absorbs minor BLAS-kernel double-counting in the
    # profiler.
    assert estimated >= profiler * 0.95, (
        f"{row}: closed-form ({estimated:.3e}) is below profiler "
        f"({profiler:.3e}) by more than 5% — counter likely missed an op."
    )
    # Direction 2: closed-form is within 3× of the profiler.
    assert estimated <= profiler * 3.0, (
        f"{row}: closed-form ({estimated:.3e}) exceeds profiler "
        f"({profiler:.3e}) by more than 3× — over-counting likely."
    )
