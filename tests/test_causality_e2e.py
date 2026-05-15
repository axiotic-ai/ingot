"""End-to-end byte-causality tests (SPEC §4 contract C1, §11 test suite).

The most important test in the project. C1: for ANY config and ANY input,
perturbing bytes at positions `> i` must NOT change `logits[:, i, :]`.

Parametrised over the §5.2 matrix. `ingot_plus` is intentionally excluded
because the aux side-channel (`compress.n_aux > 0`) raises `NotImplementedError`
in v1 (SPEC §3.3, deferred to Phase 3).

Failure-localisation guide (which atomic module is broken given which row
fails C1, all others pass):

* B0  → ``FullAttnBlock`` causal mask (L1b)
* E   → ``ElementEmbedder`` cross-window or in-window leakage (L1a)
* F   → ``FractalCell`` / ``WindowedFractalApply`` (L1c)
* C   → ``Compressor`` receptive-field map (L1d)
* C/EC/CF/Ingot fail while singletons pass → ``Upsampler`` U1 broken (L1e)
* Ingot/Ingot+ fail while pairs and singletons pass → backbone composition (L2)
"""

from __future__ import annotations

import pytest
import torch

from ingot.models.build import build_model
from ingot.utils.config import load_config
from tests.utils import scale_down_for_test

# §5.2 matrix. ingot_plus skipped because aux side-channel is NotImplemented in v1.
ROWS: list[str] = ["b0", "e", "c", "f", "ec", "ef", "cf", "ingot"]


# ---------------------------------------------------------------------------
# Diagnostic assertion helper.
# ---------------------------------------------------------------------------


def _assert_close_with_diag(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    atol: float,
    rtol: float,
    row: str,
    i: int,
    trial: int = 0,
) -> None:
    """torch.testing.assert_close with an actionable failure message.

    Reports `row`, the smallest cut index `i` where the violation manifested,
    and the worst element-wise absolute diff in the violated logits region.
    """
    diff = (actual - expected).abs()
    tol = atol + rtol * expected.abs()
    if (diff > tol).any():
        max_diff = diff.max().item()
        mean_diff = diff.mean().item()
        pytest.fail(
            f"C1 violated for row={row!r} at i={i} (trial={trial}): "
            f"max_diff={max_diff:.3e}, mean_diff={mean_diff:.3e} "
            f"(atol={atol}, rtol={rtol})."
        )


# ---------------------------------------------------------------------------
# Permutation-based byte-causality probe.
# ---------------------------------------------------------------------------


def _assert_byte_causal(
    model: torch.nn.Module,
    *,
    U: int,
    row: str,
    n_trials: int = 4,
    atol: float = 1e-5,
    rtol: float = 1e-5,
) -> None:
    """Permutation-based C1 probe.

    For random byte sequences, perturb the tail (positions `> i`) and check
    that head logits at indices `0..i` are unchanged. We sweep `i` across a
    spread of cut points (start / quarter / half / three-quarter / end-1).
    """
    model.eval()
    rng = torch.Generator().manual_seed(0)
    u = torch.randint(0, 256, (2, U), generator=rng)

    with torch.no_grad():
        ref = model(u)

    # Spread cuts across the sequence; drop dups and out-of-range.
    cuts = sorted({0, 1, U // 4, U // 2, 3 * U // 4, U - 2})
    cuts = [i for i in cuts if 0 <= i < U - 1]

    for trial in range(n_trials):
        for i in cuts:
            u_perturbed = u.clone()
            tail_rng = torch.Generator().manual_seed(trial * 1000 + i)
            new_tail = torch.randint(
                0, 256, (u.shape[0], U - i - 1), generator=tail_rng
            )
            u_perturbed[:, i + 1 :] = new_tail
            with torch.no_grad():
                out = model(u_perturbed)
            _assert_close_with_diag(
                out[:, : i + 1, :],
                ref[:, : i + 1, :],
                atol=atol,
                rtol=rtol,
                row=row,
                i=i,
                trial=trial,
            )


# ---------------------------------------------------------------------------
# C1 e2e: the headline test.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("row", ROWS)
def test_c1_byte_causality_e2e(row: str) -> None:
    """The most important test: end-to-end byte-level causality across all matrix rows."""
    cfg = load_config(f"configs/byte_{row}.yaml")
    cfg = scale_down_for_test(cfg)
    model = build_model(cfg)
    _assert_byte_causal(model, U=cfg.data.seq_len_bytes, row=row, n_trials=4)


# ---------------------------------------------------------------------------
# C1 with bos/eos/pad in the input vocab range.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("row", ROWS)
def test_c1_with_specials(row: str) -> None:
    """C1 must also hold when the input includes special tokens (bos/eos/pad)."""
    cfg = load_config(f"configs/byte_{row}.yaml")
    cfg = scale_down_for_test(cfg)
    model = build_model(cfg).eval()

    U = cfg.data.seq_len_bytes
    rng = torch.Generator().manual_seed(42)
    u = torch.randint(0, 259, (2, U), generator=rng)  # includes 256, 257, 258

    with torch.no_grad():
        ref = model(u)

    for i in [0, 5, U // 2, U - 2]:
        u_p = u.clone()
        tail_rng = torch.Generator().manual_seed(i + 100)
        u_p[:, i + 1 :] = torch.randint(
            0, 259, (2, U - i - 1), generator=tail_rng
        )
        with torch.no_grad():
            out = model(u_p)
        _assert_close_with_diag(
            out[:, : i + 1, :],
            ref[:, : i + 1, :],
            atol=1e-5,
            rtol=1e-5,
            row=row,
            i=i,
        )


# ---------------------------------------------------------------------------
# Numerical-sanity guards (small but cheap; they catch nan/inf regressions).
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("row", ROWS)
def test_no_nan_inf_on_random(row: str) -> None:
    """Sanity: forward should never produce NaN/Inf on random byte input."""
    cfg = load_config(f"configs/byte_{row}.yaml")
    cfg = scale_down_for_test(cfg)
    model = build_model(cfg).eval()
    rng = torch.Generator().manual_seed(7)
    u = torch.randint(0, 256, (2, cfg.data.seq_len_bytes), generator=rng)
    with torch.no_grad():
        out = model(u)
    assert not torch.isnan(out).any(), f"NaN in logits for row={row!r}"
    assert not torch.isinf(out).any(), f"Inf in logits for row={row!r}"


@pytest.mark.parametrize("row", ROWS)
def test_logits_change_with_input(row: str) -> None:
    """Sanity: different input -> different logits (model isn't a constant function)."""
    cfg = load_config(f"configs/byte_{row}.yaml")
    cfg = scale_down_for_test(cfg)
    model = build_model(cfg).eval()
    g1 = torch.Generator().manual_seed(1)
    g2 = torch.Generator().manual_seed(2)
    u1 = torch.randint(0, 256, (1, cfg.data.seq_len_bytes), generator=g1)
    u2 = torch.randint(0, 256, (1, cfg.data.seq_len_bytes), generator=g2)
    with torch.no_grad():
        o1 = model(u1)
        o2 = model(u2)
    # The last position sees the full input; the two outputs MUST differ there.
    assert not torch.allclose(o1[:, -1, :], o2[:, -1, :], atol=1e-3), (
        f"Model appears to be a constant function for row={row!r}: "
        f"logits at U-1 are identical for two different inputs."
    )
