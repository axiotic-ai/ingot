"""Tests for the Compressor family (SPEC §3.3, contract C2).

Five test groups:
    1. Receptive-field-map invariants (non-decreasing, in-range).
    2. C2 causality: perturbing fine inputs > e_s[j] must not change coarse j.
    3. Output shape contracts.
    4. Forbidden-config errors (target_ratio=0 for pool_prefix, target_ratio>0.55
       for merge, n_aux>0 for any kind in v1).
    5. Gradient flow through every learnable parameter.

Merge's odd-T_in convention used here: `ceil(T_in/2)` (last fine token becomes
a trailing singleton). See `MergeCompressor.__init__` docstring for rationale.
"""

from __future__ import annotations

import math

import pytest
import torch

from ingot.models.compress import Compressor
from ingot.utils.config import CompressConfig


def make_cfg(
    kind: str, target_ratio: float = 0.7, n_aux: int = 0
) -> CompressConfig:
    return CompressConfig(
        enabled=True,
        kind=kind,
        target_ratio=target_ratio,
        n_stages=2,
        n_aux=n_aux,
    )


# ---------------------------------------------------------------------------
# 1. Receptive-field-map invariants.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["xattn", "merge", "pool_prefix"])
def test_receptive_field_non_decreasing(kind: str) -> None:
    cfg = make_cfg(kind, target_ratio=0.5 if kind == "merge" else 0.7)
    C = Compressor.from_config(cfg, d_model=64)
    e = C.receptive_field_map(T_in=32)
    assert all(e[j + 1] >= e[j] for j in range(len(e) - 1))


@pytest.mark.parametrize("kind", ["xattn", "merge", "pool_prefix"])
def test_receptive_field_max_lt_T_in(kind: str) -> None:
    cfg = make_cfg(kind, target_ratio=0.5 if kind == "merge" else 0.7)
    C = Compressor.from_config(cfg, d_model=64)
    T_in = 32
    e = C.receptive_field_map(T_in=T_in)
    assert max(e) <= T_in - 1
    assert min(e) >= 0


# ---------------------------------------------------------------------------
# 2. C2 causality: perturbing fine inputs > e_s[j] must leave coarse j fixed.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["xattn", "pool_prefix"])
def test_c2_causality(kind: str) -> None:
    cfg = make_cfg(kind, target_ratio=0.7)
    C = Compressor.from_config(cfg, d_model=64).eval()
    T_in, D = 32, 64
    h = torch.randn(2, T_in, D)
    e = C.receptive_field_map(T_in)

    with torch.no_grad():
        ref = C(h)

    for j in range(len(e)):
        cutoff = e[j]
        if cutoff >= T_in - 1:
            continue
        h_perturbed = h.clone()
        h_perturbed[:, cutoff + 1 :] = torch.randn_like(h_perturbed[:, cutoff + 1 :])
        with torch.no_grad():
            out = C(h_perturbed)
        torch.testing.assert_close(
            out[:, j : j + 1], ref[:, j : j + 1], atol=1e-5, rtol=1e-5
        )


def test_merge_c2_causality() -> None:
    cfg = make_cfg("merge", target_ratio=0.5)
    C = Compressor.from_config(cfg, d_model=64).eval()
    T_in, D = 32, 64
    h = torch.randn(2, T_in, D)
    e = C.receptive_field_map(T_in)

    with torch.no_grad():
        ref = C(h)

    for j in range(len(e)):
        cutoff = e[j]
        if cutoff >= T_in - 1:
            continue
        h_perturbed = h.clone()
        h_perturbed[:, cutoff + 1 :] = torch.randn_like(h_perturbed[:, cutoff + 1 :])
        with torch.no_grad():
            out = C(h_perturbed)
        torch.testing.assert_close(
            out[:, j : j + 1], ref[:, j : j + 1], atol=1e-5, rtol=1e-5
        )


# ---------------------------------------------------------------------------
# 3. Output shape contracts.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["xattn", "pool_prefix"])
def test_output_shape_target_ratio_07(kind: str) -> None:
    cfg = make_cfg(kind, target_ratio=0.7)
    C = Compressor.from_config(cfg, d_model=64)
    h = torch.randn(2, 32, 64)
    out = C(h)
    expected_T_out = math.ceil(32 * 0.7)  # 23
    assert out.shape == (2, expected_T_out, 64)


def test_merge_output_shape() -> None:
    cfg = make_cfg("merge", target_ratio=0.5)
    C = Compressor.from_config(cfg, d_model=64)
    h = torch.randn(2, 32, 64)
    out = C(h)
    # Our implementation uses ceil(T_in/2). For T_in=32 (even) this is 16.
    assert out.shape[1] in {16, 17}


# ---------------------------------------------------------------------------
# 4. Forbidden cases.
# ---------------------------------------------------------------------------


def test_pool_prefix_target_ratio_zero_raises() -> None:
    with pytest.raises((AssertionError, ValueError)):
        Compressor.from_config(make_cfg("pool_prefix", target_ratio=0.0), d_model=64)


def test_merge_high_ratio_not_implemented() -> None:
    with pytest.raises(NotImplementedError):
        Compressor.from_config(make_cfg("merge", target_ratio=0.7), d_model=64)


def test_n_aux_not_implemented_in_v1() -> None:
    with pytest.raises(NotImplementedError):
        Compressor.from_config(make_cfg("xattn", n_aux=128), d_model=64)


# ---------------------------------------------------------------------------
# 5. Gradient flow.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["xattn", "merge", "pool_prefix"])
def test_grad_flow(kind: str) -> None:
    cfg = make_cfg(kind, target_ratio=0.5 if kind == "merge" else 0.7)
    C = Compressor.from_config(cfg, d_model=64)
    h = torch.randn(2, 32, 64, requires_grad=True)
    out = C(h)
    out.sum().backward()
    assert h.grad is not None
    if list(C.parameters()):
        for p in C.parameters():
            assert p.grad is not None
