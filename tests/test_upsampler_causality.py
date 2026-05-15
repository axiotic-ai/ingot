"""Upsampler tests — SPEC §3.4, contract U1.

The test fixture and parametrisations come verbatim from the spec for L1e.
The most important test here is `test_u1_byte_causality`: perturbing
`h_coarse[j]` for `j > j_star_minus_1[i]` OR `h_fine[i+1:]` must not change
output `[:, i, :]`.
"""

from __future__ import annotations

import math

import pytest
import torch

from ingot.models.compress import Compressor
from ingot.models.upsampler import Upsampler
from ingot.utils.config import CompressConfig, EmbedConfig, UpsampleConfig


def make_upsampler(
    mode: str = "broadcast_linear",
    n_stages: int = 2,
    W: int = 1,
    D: int = 64,
    target_ratio: float = 0.7,
) -> tuple[Upsampler, list[Compressor]]:
    upsample_cfg = UpsampleConfig(mode=mode)
    embed_cfg = EmbedConfig(
        kind="per_byte" if W == 1 else "element_txf",
        window_size=W,
        n_layers=2 if W > 1 else 0,
        d_embed=D,
    )
    compress_cfg = CompressConfig(
        enabled=True,
        kind="xattn",
        target_ratio=target_ratio,
        n_stages=n_stages,
    )
    compressors = [
        Compressor.from_config(compress_cfg, d_model=D) for _ in range(n_stages - 1)
    ]
    upsampler = Upsampler(
        upsample_cfg,
        embed_cfg,
        d_model=D,
        compressors=compressors,
        n_stages=n_stages,
    )
    return upsampler, compressors


def test_n_stages_1_is_identity():
    cfg_u = UpsampleConfig(mode="broadcast_linear")
    cfg_e = EmbedConfig(kind="per_byte", window_size=1)
    U = Upsampler(cfg_u, cfg_e, d_model=64, compressors=[], n_stages=1)
    U.set_lengths(T_0=32, T_coarse=32)
    h_fine = torch.randn(2, 32, 64)
    out = U(h_fine, h_fine)
    torch.testing.assert_close(out, h_fine, atol=0, rtol=0)


def test_set_lengths_required():
    """Forward without set_lengths should raise."""
    U, _ = make_upsampler(n_stages=2)
    with pytest.raises((RuntimeError, AssertionError)):
        U(torch.randn(2, 23, 64), torch.randn(2, 32, 64))


def test_shape_broadcast_linear():
    U, _ = make_upsampler(n_stages=2, target_ratio=0.7)
    T_0 = 32
    T_coarse = math.ceil(T_0 * 0.7)
    U.set_lengths(T_0=T_0, T_coarse=T_coarse)
    h_coarse = torch.randn(2, T_coarse, 64)
    h_fine = torch.randn(2, T_0, 64)
    out = U(h_coarse, h_fine)
    assert out.shape == (2, T_0, 64)


def test_shape_mlp():
    U, _ = make_upsampler(mode="mlp", n_stages=2, target_ratio=0.7)
    T_0 = 32
    T_coarse = math.ceil(T_0 * 0.7)
    U.set_lengths(T_0=T_0, T_coarse=T_coarse)
    out = U(torch.randn(2, T_coarse, 64), torch.randn(2, T_0, 64))
    assert out.shape == (2, T_0, 64)


def test_u1_byte_causality():
    """Perturbing h_coarse[j] for j > j_star_minus_1[i] OR h_fine[i+1:]
    must not change output[:, i, :]."""
    U, _ = make_upsampler(n_stages=2, target_ratio=0.7)
    U.eval()
    T_0 = 32
    T_coarse = math.ceil(T_0 * 0.7)
    U.set_lengths(T_0=T_0, T_coarse=T_coarse)
    h_coarse = torch.randn(2, T_coarse, 64)
    h_fine = torch.randn(2, T_0, 64)

    with torch.no_grad():
        ref = U(h_coarse, h_fine)

    j_star = U.j_star_minus_1  # (T_0,)

    for i in [0, 5, 10, 15, 25, 31]:
        # Perturb fine bytes > i.
        h_fine_p = h_fine.clone()
        h_fine_p[:, i + 1 :] = torch.randn_like(h_fine_p[:, i + 1 :])
        with torch.no_grad():
            out = U(h_coarse, h_fine_p)
        torch.testing.assert_close(
            out[:, : i + 1], ref[:, : i + 1], atol=1e-5, rtol=1e-5
        )

        # Perturb coarse j > j_star_minus_1[i].
        j_cut = int(j_star[i].item())
        if j_cut + 1 < T_coarse:
            h_coarse_p = h_coarse.clone()
            h_coarse_p[:, j_cut + 1 :] = torch.randn_like(h_coarse_p[:, j_cut + 1 :])
            with torch.no_grad():
                out = U(h_coarse_p, h_fine)
            torch.testing.assert_close(
                out[:, i : i + 1], ref[:, i : i + 1], atol=1e-5, rtol=1e-5
            )


def test_u1_three_stages():
    """Compose receptive fields across 3 stages; same causality test."""
    U, comps = make_upsampler(n_stages=3, target_ratio=0.7)
    U.eval()
    T_0 = 32
    T_per = [T_0]
    for c in comps:
        T_per.append(len(c.receptive_field_map(T_per[-1])))
    T_coarse = T_per[-1]
    U.set_lengths(T_0=T_0, T_coarse=T_coarse)
    h_coarse = torch.randn(2, T_coarse, 64)
    h_fine = torch.randn(2, T_0, 64)
    with torch.no_grad():
        ref = U(h_coarse, h_fine)
    for i in [0, 7, 15, 23, 31]:
        h_fine_p = h_fine.clone()
        h_fine_p[:, i + 1 :] = torch.randn_like(h_fine_p[:, i + 1 :])
        with torch.no_grad():
            out = U(h_coarse, h_fine_p)
        torch.testing.assert_close(
            out[:, : i + 1], ref[:, : i + 1], atol=1e-5, rtol=1e-5
        )


def test_j_star_minus_1_first_byte_uses_start_vector():
    """For i=0, no coarse token is strictly prior — j_star_minus_1[0] should be -1."""
    U, _ = make_upsampler(n_stages=2)
    U.set_lengths(T_0=32, T_coarse=23)
    assert U.j_star_minus_1[0].item() == -1


def test_broadcast_only_assertion():
    """broadcast_only requires element_txf with W=1; else asserts."""
    upsample_cfg = UpsampleConfig(mode="broadcast_only")
    embed_cfg = EmbedConfig(kind="per_byte", window_size=1)
    with pytest.raises((AssertionError, ValueError)):
        Upsampler(
            upsample_cfg,
            embed_cfg,
            d_model=64,
            compressors=[
                Compressor.from_config(
                    CompressConfig(
                        enabled=True, kind="xattn", target_ratio=0.7, n_stages=2
                    ),
                    d_model=64,
                )
            ],
            n_stages=2,
        )


def test_grad_flow():
    U, _ = make_upsampler(n_stages=2)
    U.set_lengths(T_0=32, T_coarse=23)
    h_coarse = torch.randn(2, 23, 64, requires_grad=True)
    h_fine = torch.randn(2, 32, 64, requires_grad=True)
    out = U(h_coarse, h_fine)
    out.sum().backward()
    assert h_coarse.grad is not None
    assert h_fine.grad is not None
    for p in U.parameters():
        assert p.grad is not None or p.requires_grad is False
