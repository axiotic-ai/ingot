"""Byte cross-entropy with pad masking (C0 contract from SPEC §4).

This is the canonical loss for byte-level NTP training. Pad-positions
(``targets == pad_id``) never contribute to the mean or to gradients --
this is C0 from SPEC §4 ("padding bytes never contribute to training loss
or to validation bpb").

Lifted from ``tests/test_loss_mask.py`` (the canonical pre-trainer location)
into the trainer module per task L3c. The two helpers below are the sole
loss primitives the trainer (``ingot.training.trainer``) and the bpb
evaluator (``ingot.eval.bpb``) call.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

# Pad id (SPEC §6.1: 256=bos, 257=eos, 258=pad).
PAD_ID: int = 258


def byte_ce_with_pad_mask(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    pad_id: int = PAD_ID,
    reduction: str = "mean",
) -> torch.Tensor:
    """Byte-level cross-entropy (in nats) with pad positions masked out.

    Args:
        logits: ``(B, T, V)`` float tensor of logits.
        targets: ``(B, T)`` long tensor of target byte ids.
        pad_id: Vocab id whose target positions are masked out (default: 258).
        reduction: ``"mean"`` -> scalar mean over non-pad positions;
            ``"none"`` -> per-position ``(B, T)`` tensor (pad positions
            contain zero so the caller can re-aggregate as needed).

    Returns:
        Scalar mean CE over positions where ``targets != pad_id`` (if
        ``reduction="mean"``, with the denominator clamped to ``1`` so an
        all-pad batch still produces a finite scalar). For
        ``reduction="none"``, a ``(B, T)`` tensor with pad positions zeroed.
    """
    B, T, V = logits.shape
    flat_logits = logits.reshape(-1, V)
    flat_targets = targets.reshape(-1)
    losses = F.cross_entropy(flat_logits, flat_targets, reduction="none")
    mask = (flat_targets != pad_id).float()
    if reduction == "none":
        return (losses * mask).reshape(B, T)
    if reduction != "mean":
        raise ValueError(f"reduction must be 'mean' or 'none'; got {reduction!r}")
    n_valid = mask.sum().clamp(min=1.0)
    return (losses * mask).sum() / n_valid


def shift_for_ntp(
    u: torch.Tensor, pad_id: int = PAD_ID
) -> tuple[torch.Tensor, torch.Tensor]:
    """Standard next-token-prediction shift.

    Input is ``u``; target is ``u`` rolled left by one with the trailing
    position masked out (filled with ``pad_id`` so byte-CE excludes it).

    Args:
        u: ``(B, T)`` long tensor of byte ids.
        pad_id: Vocab id placed at the trailing target position.

    Returns:
        ``(inp, tgt)`` both with shape ``(B, T)``. ``inp == u``;
        ``tgt[:, :-1] == u[:, 1:]`` and ``tgt[:, -1] == pad_id``.
    """
    inp = u
    tgt = torch.roll(u, shifts=-1, dims=1).clone()
    tgt[:, -1] = pad_id  # last position has no successor; mask out
    return inp, tgt
