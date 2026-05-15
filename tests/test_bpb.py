"""Unit tests for ``ingot.eval.bpb.evaluate_bpb``.

Three tests:
  * ``test_bpb_uniform_logits`` -- uniform logits give bpb = log2(V).
  * ``test_bpb_pad_excluded`` -- the trailing shift-pad position is excluded
    from the byte counter.
  * ``test_bpb_e2e_with_real_model`` -- a freshly-built backbone produces a
    finite, plausible bpb on random byte input (~log2(259) ≈ 8 ± slack).
"""

from __future__ import annotations

import math

import torch
from torch.utils.data import DataLoader

from ingot.eval.bpb import evaluate_bpb
from ingot.models.build import build_model
from ingot.utils.config import load_config
from tests.utils import scale_down_for_test

_VOCAB_SIZE = 259
_PAD_ID = 258


class _UniformModel(torch.nn.Module):
    """Toy model that emits uniform logits (zeros) over a fixed vocab."""

    def __init__(self, vocab_size: int = _VOCAB_SIZE) -> None:
        super().__init__()
        self.vocab_size = vocab_size

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        B, T = u.shape
        return torch.zeros(B, T, self.vocab_size)


def test_bpb_uniform_logits() -> None:
    """Uniform logits over V = 259 ⇒ bpb ≈ log2(259) ≈ 8.017."""
    model = _UniformModel(vocab_size=_VOCAB_SIZE)
    u = torch.randint(0, 256, (4, 16))
    dl = DataLoader([u[i] for i in range(4)], batch_size=2)
    out = evaluate_bpb(model, dl, torch.device("cpu"))
    expected = math.log(_VOCAB_SIZE) / math.log(2)
    assert abs(out["val_bpb"] - expected) < 0.01
    assert out["val_loss_nats"] > 0
    assert out["val_n_batches"] == 2


def test_bpb_pad_excluded() -> None:
    """Trailing shift-pad position is excluded from the non-pad byte counter."""
    model = _UniformModel(vocab_size=_VOCAB_SIZE)
    u = torch.randint(0, 256, (1, 16))
    dl = DataLoader([u[0]], batch_size=1)
    out = evaluate_bpb(model, dl, torch.device("cpu"))
    # shift_for_ntp pads position 15 with PAD; only 15 of 16 contribute.
    assert out["val_n_bytes"] == 15
    assert out["val_n_batches"] == 1


def test_bpb_pad_excluded_in_input() -> None:
    """Pad bytes anywhere in the target are excluded; bpb stays well-defined."""
    model = _UniformModel(vocab_size=_VOCAB_SIZE)
    # Build a sequence whose 2nd half (post-shift) is pads.
    u = torch.cat(
        [
            torch.randint(0, 256, (1, 8)),
            torch.full((1, 8), _PAD_ID, dtype=torch.long),
        ],
        dim=1,
    )
    dl = DataLoader([u[0]], batch_size=1)
    out = evaluate_bpb(model, dl, torch.device("cpu"))
    # Targets after shift: u[1:], plus a PAD trailing slot.
    # Non-pad targets are u[1:8] = 7 positions.
    assert out["val_n_bytes"] == 7
    expected = math.log(_VOCAB_SIZE) / math.log(2)
    assert abs(out["val_bpb"] - expected) < 0.01


def test_bpb_max_batches_caps_consumption() -> None:
    """``max_batches`` hard-caps batches consumed."""
    model = _UniformModel(vocab_size=_VOCAB_SIZE)
    u = torch.randint(0, 256, (8, 16))
    dl = DataLoader([u[i] for i in range(8)], batch_size=2)
    out = evaluate_bpb(model, dl, torch.device("cpu"), max_batches=2)
    assert out["val_n_batches"] == 2


def test_bpb_e2e_with_real_model() -> None:
    """A fresh backbone yields a finite, plausible bpb on random input."""
    cfg = load_config("configs/byte_b0.yaml")
    cfg = scale_down_for_test(cfg)
    model = build_model(cfg)
    u = torch.randint(0, 256, (2, cfg.data.seq_len_bytes))
    dl = DataLoader([u[i] for i in range(2)], batch_size=1)
    out = evaluate_bpb(model, dl, torch.device("cpu"))
    # Untrained backbone: bpb should be roughly in the (log2 V ± slack) band.
    assert out["val_bpb"] == out["val_bpb"]  # not NaN
    assert out["val_bpb"] > 5.0
    assert out["val_bpb"] < 12.0
