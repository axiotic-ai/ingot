"""Tests for `FullAttnBlock` (SPEC §3.2.1).

One pre-norm causal transformer block with RoPE; verifies shape preservation,
byte-causality (sub-test of C1 at the block level), head-divisibility guard,
gradient flow, and finiteness at init.
"""

from __future__ import annotations

import pytest
import torch

from ingot.models.stage_op import FullAttnBlock


def test_shape_preserved() -> None:
    block = FullAttnBlock(d_model=64, n_heads=4, mlp_ratio=4)
    h = torch.randn(2, 16, 64)
    out = block(h)
    assert out.shape == (2, 16, 64)


def test_causal_mask_honored() -> None:
    """Permuting positions > i in the INPUT must not change output positions <= i."""
    block = FullAttnBlock(d_model=64, n_heads=4, mlp_ratio=4).eval()
    h = torch.randn(2, 16, 64)
    with torch.no_grad():
        ref = block(h)
    for i in [0, 5, 10, 15]:
        h_perturbed = h.clone()
        h_perturbed[:, i + 1 :] = torch.randn_like(h_perturbed[:, i + 1 :])
        with torch.no_grad():
            out = block(h_perturbed)
        torch.testing.assert_close(out[:, : i + 1], ref[:, : i + 1], atol=1e-5, rtol=1e-5)


def test_n_heads_must_divide_d_model() -> None:
    with pytest.raises((AssertionError, ValueError)):
        FullAttnBlock(d_model=64, n_heads=3, mlp_ratio=4)


def test_gradient_flow() -> None:
    block = FullAttnBlock(d_model=64, n_heads=4, mlp_ratio=4)
    h = torch.randn(2, 16, 64, requires_grad=True)
    out = block(h)
    loss = out.sum()
    loss.backward()
    assert h.grad is not None
    # Verify all parameters got gradients
    for p in block.parameters():
        assert p.grad is not None


def test_residual_path_at_init() -> None:
    """At init with small weights, output should be finite (not NaN)."""
    block = FullAttnBlock(d_model=64, n_heads=4, mlp_ratio=4).eval()
    with torch.no_grad():
        h = torch.randn(2, 16, 64)
        out = block(h)
    assert not torch.isnan(out).any()
