"""Tests for the C0 invariant: pad bytes never contribute to loss (SPEC §4).

The canonical ``byte_ce_with_pad_mask`` lives in ``ingot.training.loss``
(lifted there in task L3c). These tests now exercise the same primitive
through the import path the trainer uses.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ingot.models.build import build_model
from ingot.training.loss import PAD_ID as _PAD_ID
from ingot.training.loss import byte_ce_with_pad_mask
from ingot.utils.config import load_config
from tests.utils import scale_down_for_test

_VOCAB_SIZE: int = 259


# ---------------------------------------------------------------------------
# C0: pad-position masking semantics.
# ---------------------------------------------------------------------------


def test_pad_positions_excluded_from_mean() -> None:
    """If half the targets are pad, masked loss equals CE over the non-pad half."""
    torch.manual_seed(0)
    B, T, V = 2, 8, _VOCAB_SIZE
    logits = torch.randn(B, T, V)
    targets_all = torch.randint(0, 256, (B, T))

    targets_with_pad = targets_all.clone()
    targets_with_pad[:, T // 2 :] = _PAD_ID

    masked_loss = byte_ce_with_pad_mask(logits, targets_with_pad)

    # Equivalent restricted loss computed manually over the non-pad half.
    restricted = F.cross_entropy(
        logits[:, : T // 2].reshape(-1, V),
        targets_all[:, : T // 2].reshape(-1),
    )

    torch.testing.assert_close(masked_loss, restricted)


def test_zero_pad_grad_through() -> None:
    """A position with pad target produces zero contribution to its logits' grad."""
    torch.manual_seed(0)
    B, T, V = 1, 4, _VOCAB_SIZE
    logits = torch.randn(B, T, V, requires_grad=True)
    targets = torch.tensor([[0, 1, _PAD_ID, _PAD_ID]])
    loss = byte_ce_with_pad_mask(logits, targets)
    loss.backward()
    assert logits.grad is not None
    grad_at_pad = logits.grad[:, 2:, :].abs().sum()
    grad_at_real = logits.grad[:, :2, :].abs().sum()
    assert grad_at_pad.item() == 0.0
    assert grad_at_real.item() > 0.0


def test_all_pad_does_not_nan() -> None:
    """Edge case: all-pad batch returns finite loss (n_valid clamped to 1)."""
    torch.manual_seed(0)
    logits = torch.randn(2, 4, _VOCAB_SIZE)
    targets = torch.full((2, 4), _PAD_ID, dtype=torch.long)
    loss = byte_ce_with_pad_mask(logits, targets)
    assert not torch.isnan(loss).any()
    assert not torch.isinf(loss).any()


# ---------------------------------------------------------------------------
# Sanity: model accepts pad ids in input and emits logits over the full vocab.
# ---------------------------------------------------------------------------


def test_e2e_model_handles_pad_in_input() -> None:
    """Sanity: model accepts pad-id (258) in input and produces logits over full V."""
    cfg = load_config("configs/byte_b0.yaml")
    cfg = scale_down_for_test(cfg)
    model = build_model(cfg).eval()

    u = torch.full((2, cfg.data.seq_len_bytes), _PAD_ID, dtype=torch.long)
    with torch.no_grad():
        out = model(u)
    assert out.shape == (2, cfg.data.seq_len_bytes, model.vocab_size)
    assert not torch.isnan(out).any()
    assert not torch.isinf(out).any()
