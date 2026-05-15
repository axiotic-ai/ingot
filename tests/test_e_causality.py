"""Tests for ElementEmbedder (SPEC §3.1, causality property E1).

E1 (in-window causal + zero cross-window leakage): output at fine-token index
`kW + r` depends only on bytes 0..kW + r.
"""

from __future__ import annotations

import pytest
import torch

from ingot.models.embedder import ElementEmbedder
from ingot.utils.config import EmbedConfig

# ---------------------------------------------------------------------------
# E1 causality: parametrised over kind × W.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["per_byte", "element_txf"])
@pytest.mark.parametrize("W", [1, 4, 8])
def test_e1_causality(kind: str, W: int) -> None:
    if kind == "per_byte" and W != 1:
        pytest.skip("per_byte forces W=1")
    cfg = EmbedConfig(
        kind=kind,
        window_size=W,
        n_layers=2 if kind == "element_txf" else 0,
        d_embed=64,
    )
    E = ElementEmbedder(cfg, d_model=64).eval()

    U = 32
    u = torch.randint(0, 256, (2, U))

    with torch.no_grad():
        h_ref = E(u)

    # Permute bytes at positions > i; output at indices <= i must be unchanged.
    for trial_i in [0, 5, 15, 23, 31]:
        u_perturbed = u.clone()
        u_perturbed[:, trial_i + 1 :] = torch.randint(
            0, 256, u_perturbed[:, trial_i + 1 :].shape
        )
        with torch.no_grad():
            h = E(u_perturbed)
        torch.testing.assert_close(
            h[:, : trial_i + 1], h_ref[:, : trial_i + 1], atol=1e-5, rtol=1e-5
        )


# ---------------------------------------------------------------------------
# Shape contracts.
# ---------------------------------------------------------------------------


def test_per_byte_shape() -> None:
    cfg = EmbedConfig(kind="per_byte", window_size=1, n_layers=0, d_embed=192)
    E = ElementEmbedder(cfg, d_model=64).eval()
    u = torch.randint(0, 256, (2, 32))
    with torch.no_grad():
        h = E(u)
    assert h.shape == (2, 32, 64)


def test_element_txf_shape() -> None:
    cfg = EmbedConfig(kind="element_txf", window_size=8, n_layers=2, d_embed=64)
    E = ElementEmbedder(cfg, d_model=64).eval()
    u = torch.randint(0, 256, (2, 32))
    with torch.no_grad():
        h = E(u)
    # Per-byte fine resolution: T_0 = U.
    assert h.shape == (2, 32, 64)


# ---------------------------------------------------------------------------
# Deferred / structural assertions.
# ---------------------------------------------------------------------------


def test_element_txf_window_not_implemented() -> None:
    cfg = EmbedConfig(kind="element_txf_window", window_size=8, n_layers=2, d_embed=64)
    with pytest.raises(NotImplementedError, match="element_txf_window"):
        ElementEmbedder(cfg, d_model=64)


def test_window_size_must_divide_U() -> None:
    """element_txf forwards must assert U % W == 0 (cross-window padding deferred)."""
    cfg = EmbedConfig(kind="element_txf", window_size=8, n_layers=2, d_embed=64)
    E = ElementEmbedder(cfg, d_model=64).eval()
    u = torch.randint(0, 256, (2, 33))  # 33 % 8 != 0
    with pytest.raises(AssertionError, match="divisible by window_size"):
        E(u)


# ---------------------------------------------------------------------------
# Cross-window leakage: perturbing window k must not affect window k' != k.
# ---------------------------------------------------------------------------


def test_no_cross_window_leakage() -> None:
    W = 8
    U = 32  # 4 windows
    cfg = EmbedConfig(kind="element_txf", window_size=W, n_layers=2, d_embed=64)
    E = ElementEmbedder(cfg, d_model=64).eval()

    u = torch.randint(0, 256, (2, U))
    with torch.no_grad():
        h_ref = E(u)

    n_windows = U // W
    for k in range(n_windows):
        u_perturbed = u.clone()
        # Replace ALL bytes in window k with random bytes.
        u_perturbed[:, k * W : (k + 1) * W] = torch.randint(
            0, 256, u_perturbed[:, k * W : (k + 1) * W].shape
        )
        with torch.no_grad():
            h = E(u_perturbed)
        # Every window k' != k must be byte-for-byte identical.
        for kp in range(n_windows):
            if kp == k:
                continue
            torch.testing.assert_close(
                h[:, kp * W : (kp + 1) * W],
                h_ref[:, kp * W : (kp + 1) * W],
                atol=1e-5,
                rtol=1e-5,
            )
