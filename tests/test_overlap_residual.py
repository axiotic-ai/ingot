"""Tests for FractalCell + WindowedFractalApply.

Covers SPEC §3.2.2 (shared-weight fractal cell, overlap-aware count-normalised
residual) and the cell-internal half of causality contract C1 (SPEC §4).

Test names map to the spec checklist in the task brief:
    1.  test_cell_shape
    2.  test_cell_internal_causality
    3.  test_overlap_count_normalisation
    4.  test_overlap_byte_causality
    5.  test_no_overlap_degenerate
    6.  test_pad_last_alignment
    7.  test_depth_cond_changes_output / _disabled
    8.  test_shared_params
    9.  test_gradient_flow
    10. test_M_equal_T_degenerate
    11. test_assertion_M_gt_T
"""

from __future__ import annotations

import pytest
import torch

from ingot.models.fractal_cell import FractalCell, WindowedFractalApply

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_cell(d_model: int = 32, n_heads: int = 4, mlp_ratio: int = 2,
               d_cell_stack: int = 1, M: int = 8) -> FractalCell:
    return FractalCell(
        d_model=d_model,
        n_heads=n_heads,
        mlp_ratio=mlp_ratio,
        d_cell_stack=d_cell_stack,
        M=M,
        dropout=0.0,
    )


def _make_apply(*, M: int, S_stride: int, T_for_gamma_only: int = 0,
                n_layers: int = 1, n_stages: int = 1, depth_cond: bool = True,
                pad_last: bool = True, d_model: int = 32, n_heads: int = 4,
                mlp_ratio: int = 2, d_cell_stack: int = 1) -> WindowedFractalApply:
    del T_for_gamma_only  # not used; gamma sized by n_layers*n_stages
    cell = _make_cell(
        d_model=d_model, n_heads=n_heads, mlp_ratio=mlp_ratio,
        d_cell_stack=d_cell_stack, M=M,
    )
    return WindowedFractalApply(
        cell=cell, M=M, S_stride=S_stride, n_layers=n_layers, n_stages=n_stages,
        depth_cond=depth_cond, pad_last=pad_last,
    )


# ---------------------------------------------------------------------------
# 1. Cell shape
# ---------------------------------------------------------------------------


def test_cell_shape() -> None:
    cell = FractalCell(d_model=64, n_heads=4, mlp_ratio=4, d_cell_stack=1, M=16)
    h = torch.randn(2, 16, 64)
    out = cell(h, None)
    assert out.shape == (2, 16, 64)


def test_cell_shape_d_cell_stack_2() -> None:
    cell = FractalCell(d_model=32, n_heads=4, mlp_ratio=2, d_cell_stack=2, M=8)
    h = torch.randn(2, 8, 32)
    out = cell(h, None)
    assert out.shape == (2, 8, 32)


# ---------------------------------------------------------------------------
# 2. Cell internal causality (within the M window)
# ---------------------------------------------------------------------------


def test_cell_internal_causality() -> None:
    """Perturbing h_window[:, j+1:] must not change cell(h_window)[:, :j+1]."""
    M, D = 8, 32
    cell = _make_cell(d_model=D, n_heads=4, mlp_ratio=2, d_cell_stack=1, M=M).eval()
    gamma = torch.randn(D)

    h = torch.randn(2, M, D)
    with torch.no_grad():
        y_ref = cell(h, gamma)

    for j in range(M - 1):
        h_pert = h.clone()
        h_pert[:, j + 1:] = torch.randn_like(h[:, j + 1:])
        with torch.no_grad():
            y = cell(h_pert, gamma)
        assert torch.allclose(y[:, : j + 1], y_ref[:, : j + 1], atol=1e-5), (
            f"causality leak: perturbation at >{j} changed output at <={j}"
        )


def test_cell_internal_causality_d_cell_stack_2() -> None:
    M, D = 8, 32
    cell = _make_cell(d_model=D, n_heads=4, mlp_ratio=2, d_cell_stack=2, M=M).eval()
    gamma = torch.randn(D)
    h = torch.randn(2, M, D)
    with torch.no_grad():
        y_ref = cell(h, gamma)
    for j in range(M - 1):
        h_pert = h.clone()
        h_pert[:, j + 1:] = torch.randn_like(h[:, j + 1:])
        with torch.no_grad():
            y = cell(h_pert, gamma)
        assert torch.allclose(y[:, : j + 1], y_ref[:, : j + 1], atol=1e-5)


# ---------------------------------------------------------------------------
# 3. Overlap count-normalisation
# ---------------------------------------------------------------------------


def test_overlap_count_normalisation() -> None:
    """With M=4, S=2, T=8 → starts {0,2,4}; pad_last hits no extra (last start
    + M = 4 + 4 = 8 == T, exactly).

    Position coverage (1-indexed-from-0): [1,1,2,2,2,2,1,1].
    Force the cell to return constant ones; the count-normalised residual must
    be exactly 1 at every position (NOT 2 at overlapping positions).
    """
    M, S, T, B, D = 4, 2, 8, 2, 16
    apply = _make_apply(M=M, S_stride=S, n_layers=1, n_stages=1, depth_cond=False,
                        pad_last=True, d_model=D, n_heads=4, mlp_ratio=2)

    # Monkey-patch cell.forward to return a constant tensor of ones.
    def _const_ones(h_window: torch.Tensor, gamma: torch.Tensor | None = None) -> torch.Tensor:
        return torch.ones_like(h_window)

    apply.cell.forward = _const_ones  # type: ignore[assignment]

    h = torch.randn(B, T, D)
    out = apply(h, stage_idx=0, layer_idx=0)

    residual = out - h
    assert torch.allclose(residual, torch.ones_like(h), atol=1e-6), (
        "overlap-aware residual must yield unit magnitude everywhere; "
        f"got per-position means {residual.mean(dim=(0, 2))}"
    )


# ---------------------------------------------------------------------------
# 4. End-to-end byte causality across overlapping windows
# ---------------------------------------------------------------------------


def test_overlap_byte_causality() -> None:
    """Perturb h[:, i+1:]: WindowedFractalApply output at positions ≤ i must be
    unchanged. Tests for all i in [0, T-1)."""
    M, S, T, B, D = 4, 2, 8, 2, 32
    apply = _make_apply(M=M, S_stride=S, n_layers=1, n_stages=1, depth_cond=True,
                        pad_last=True, d_model=D, n_heads=4, mlp_ratio=2).eval()

    h = torch.randn(B, T, D)
    with torch.no_grad():
        y_ref = apply(h, stage_idx=0, layer_idx=0)

    for i in range(T - 1):
        h_pert = h.clone()
        h_pert[:, i + 1:] = torch.randn_like(h[:, i + 1:])
        with torch.no_grad():
            y = apply(h_pert, stage_idx=0, layer_idx=0)
        assert torch.allclose(y[:, : i + 1], y_ref[:, : i + 1], atol=1e-5), (
            f"byte-causality leak: perturbation at >{i} altered output at <={i}"
        )


# ---------------------------------------------------------------------------
# 5. No-overlap degenerate path
# ---------------------------------------------------------------------------


def test_no_overlap_degenerate() -> None:
    """M=4, S=4, T=8 → 2 disjoint windows {0..3, 4..7}; counts=1 everywhere."""
    M, S, T, B, D = 4, 4, 8, 2, 32
    apply = _make_apply(M=M, S_stride=S, n_layers=1, n_stages=1, depth_cond=True,
                        pad_last=True, d_model=D, n_heads=4, mlp_ratio=2).eval()

    h = torch.randn(B, T, D)
    gamma = apply.gamma[0]  # k=0
    with torch.no_grad():
        y = apply(h, stage_idx=0, layer_idx=0)

        # Manual reference: apply cell on each window, residual-add once each.
        d0 = apply.cell(h[:, 0:M], gamma)
        d1 = apply.cell(h[:, M : 2 * M], gamma)
        manual = h.clone()
        manual[:, 0:M] = manual[:, 0:M] + d0
        manual[:, M : 2 * M] = manual[:, M : 2 * M] + d1

    assert torch.allclose(y, manual, atol=1e-6), (
        f"no-overlap path mismatch: max |diff| = {(y - manual).abs().max().item():.3e}"
    )


# ---------------------------------------------------------------------------
# 6. pad_last alignment
# ---------------------------------------------------------------------------


def test_pad_last_alignment() -> None:
    """M=4, S=4, T=10, pad_last=True. Strided starts: {0, 4} (next would be 8,
    but 8+4=12 > 10). pad_last appends start = T - M = 6, so windows touch
    [0..3], [4..7], [6..9]. Positions 6,7 covered twice; 0..5 and 8,9 once.

    Verify shape, byte-causality, and that the right-aligned final window does
    in fact get added (output != identity).
    """
    M, S, T, B, D = 4, 4, 10, 2, 32
    apply = _make_apply(M=M, S_stride=S, n_layers=1, n_stages=1, depth_cond=True,
                        pad_last=True, d_model=D, n_heads=4, mlp_ratio=2).eval()

    h = torch.randn(B, T, D)
    with torch.no_grad():
        y = apply(h, stage_idx=0, layer_idx=0)
    assert y.shape == (B, T, D)
    # Output should differ from h (cell is non-trivial).
    assert not torch.allclose(y, h)

    # Causality at the boundary positions touched by the right-aligned window.
    for i in range(T - 1):
        h_pert = h.clone()
        h_pert[:, i + 1:] = torch.randn_like(h[:, i + 1:])
        with torch.no_grad():
            y_p = apply(h_pert, stage_idx=0, layer_idx=0)
        assert torch.allclose(y_p[:, : i + 1], y[:, : i + 1], atol=1e-5), (
            f"pad_last leak at i={i}"
        )


def test_pad_last_disabled_skips_tail() -> None:
    """With pad_last=False and T not a multiple of (M, S), tail positions get
    no residual (counts = 0 there → division clamps to 1, residual stays 0)."""
    M, S, T, B, D = 4, 4, 10, 2, 32
    apply = _make_apply(M=M, S_stride=S, n_layers=1, n_stages=1, depth_cond=False,
                        pad_last=False, d_model=D, n_heads=4, mlp_ratio=2).eval()

    h = torch.randn(B, T, D)
    with torch.no_grad():
        y = apply(h, stage_idx=0, layer_idx=0)
    # Positions 8, 9 are never touched by any window (last start = 4, b=8).
    assert torch.allclose(y[:, 8:], h[:, 8:], atol=1e-6)
    # Earlier positions are touched.
    assert not torch.allclose(y[:, :8], h[:, :8])


# ---------------------------------------------------------------------------
# 7. depth_cond toggles output across (stage_idx, layer_idx)
# ---------------------------------------------------------------------------


def test_depth_cond_changes_output() -> None:
    M, S, T, B, D = 4, 2, 8, 2, 32
    apply = _make_apply(M=M, S_stride=S, n_layers=2, n_stages=2, depth_cond=True,
                        pad_last=True, d_model=D, n_heads=4, mlp_ratio=2).eval()
    h = torch.randn(B, T, D)
    with torch.no_grad():
        y_00 = apply(h, stage_idx=0, layer_idx=0)
        y_11 = apply(h, stage_idx=1, layer_idx=1)
    assert not torch.allclose(y_00, y_11), "depth_cond=True should differentiate (s,ℓ) pairs"


def test_depth_cond_disabled_invariant_to_idx() -> None:
    M, S, T, B, D = 4, 2, 8, 2, 32
    apply = _make_apply(M=M, S_stride=S, n_layers=2, n_stages=2, depth_cond=False,
                        pad_last=True, d_model=D, n_heads=4, mlp_ratio=2).eval()
    h = torch.randn(B, T, D)
    with torch.no_grad():
        y_00 = apply(h, stage_idx=0, layer_idx=0)
        y_11 = apply(h, stage_idx=1, layer_idx=1)
    assert torch.allclose(y_00, y_11, atol=1e-6), "depth_cond=False must collapse all (s,ℓ)"


# ---------------------------------------------------------------------------
# 8. Shared parameters (one cell, one gamma tensor)
# ---------------------------------------------------------------------------


def test_shared_params() -> None:
    """Exactly ONE FractalCell module inside WindowedFractalApply, and gamma is
    a single parameter of shape (n_layers * n_stages, D)."""
    M, S, D = 4, 2, 32
    n_layers, n_stages = 4, 3
    apply = _make_apply(M=M, S_stride=S, n_layers=n_layers, n_stages=n_stages,
                        depth_cond=True, pad_last=True, d_model=D, n_heads=4,
                        mlp_ratio=2)
    cells = [m for m in apply.modules() if isinstance(m, FractalCell)]
    assert len(cells) == 1, f"expected 1 FractalCell, got {len(cells)}"

    assert apply.gamma is not None
    assert apply.gamma.shape == (n_layers * n_stages, D)


def test_no_gamma_when_depth_cond_off() -> None:
    M, S, D = 4, 2, 32
    apply = _make_apply(M=M, S_stride=S, n_layers=2, n_stages=2, depth_cond=False,
                        pad_last=True, d_model=D, n_heads=4, mlp_ratio=2)
    assert apply.gamma is None or (
        isinstance(apply.gamma, torch.Tensor) and apply.gamma.numel() == 0
    )


# ---------------------------------------------------------------------------
# 9. Gradient flow
# ---------------------------------------------------------------------------


def test_gradient_flow() -> None:
    M, S, T, B, D = 4, 2, 8, 2, 32
    apply = _make_apply(M=M, S_stride=S, n_layers=2, n_stages=2, depth_cond=True,
                        pad_last=True, d_model=D, n_heads=4, mlp_ratio=2)
    h = torch.randn(B, T, D, requires_grad=True)
    out = apply(h, stage_idx=1, layer_idx=0)
    out.sum().backward()

    # Cell params have gradients.
    has_grad = 0
    for p in apply.cell.parameters():
        assert p.grad is not None, "cell param has no grad"
        has_grad += 1
    assert has_grad > 0

    # Gamma has gradient at the active slice (k = stage*n_layers + layer = 2).
    assert apply.gamma.grad is not None
    # The active row should have non-zero grad; inactive rows may be zero.
    k = 1 * 2 + 0
    assert apply.gamma.grad[k].abs().sum().item() > 0


# ---------------------------------------------------------------------------
# 10/11. Edge cases on M vs T
# ---------------------------------------------------------------------------


def test_M_equal_T_degenerate() -> None:
    """M = T → exactly one window covering everything; output is h + cell(h)."""
    M, S, T, B, D = 8, 4, 8, 2, 32
    apply = _make_apply(M=M, S_stride=S, n_layers=1, n_stages=1, depth_cond=True,
                        pad_last=True, d_model=D, n_heads=4, mlp_ratio=2).eval()
    h = torch.randn(B, T, D)
    gamma = apply.gamma[0]
    with torch.no_grad():
        y = apply(h, stage_idx=0, layer_idx=0)
        manual = h + apply.cell(h, gamma)
    assert y.shape == (B, T, D)
    assert torch.allclose(y, manual, atol=1e-6)


def test_assertion_M_gt_T() -> None:
    """M > T must raise an AssertionError with a clear message."""
    M, S, T, B, D = 16, 4, 8, 2, 32
    apply = _make_apply(M=M, S_stride=S, n_layers=1, n_stages=1, depth_cond=True,
                        pad_last=True, d_model=D, n_heads=4, mlp_ratio=2)
    h = torch.randn(B, T, D)
    with pytest.raises(AssertionError, match="cell window must fit"):
        apply(h, stage_idx=0, layer_idx=0)
