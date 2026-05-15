"""Validation bits-per-byte: mean CE in bits over non-pad target positions.

SPEC §7.3 / §10: ``val_bpb`` is the headline eval metric for byte-level
runs. We compute it as ``mean_nats / log(2)``, where ``mean_nats`` is the
pad-masked mean cross-entropy over ``max_batches`` validation batches.

Pad positions never count: the ``shift_for_ntp`` shift fills the trailing
target with ``pad_id`` (so it's masked), and any pad bytes in the input
sequence are also excluded from the numerator AND the denominator (C0
contract from SPEC §4).
"""

from __future__ import annotations

import math

import torch
from torch.utils.data import DataLoader

from ingot.training.loss import PAD_ID, byte_ce_with_pad_mask, shift_for_ntp


@torch.no_grad()
def evaluate_bpb(
    model: torch.nn.Module,
    val_dl: DataLoader,
    device: torch.device,
    *,
    max_batches: int | None = None,
    pad_id: int = PAD_ID,
) -> dict[str, float]:
    """Compute mean ``val_bpb`` over up to ``max_batches`` validation batches.

    The dataloader yields raw byte sequences ``u: (B, T)`` of long ids; we
    apply :func:`shift_for_ntp` internally and run the model on ``inp``.

    Args:
        model: A byte-level model whose ``forward(inp) -> (B, T, V)`` returns
            logits aligned with the shifted targets.
        val_dl: DataLoader yielding ``(B, T)`` long tensors.
        device: Device the model lives on.
        max_batches: If set, stop after this many batches (used by the
            trainer for fast in-loop evals); ``None`` means all batches.
        pad_id: Pad id to mask out (default ``PAD_ID = 258``).

    Returns:
        A dict with keys::

            val_bpb:        mean cross-entropy in BITS per non-pad byte
            val_loss_nats:  mean cross-entropy in NATS per non-pad byte
            val_n_batches:  actual batches consumed
            val_n_bytes:    total non-pad target positions

        If ``val_n_bytes == 0`` (no non-pad positions seen), ``val_bpb`` and
        ``val_loss_nats`` are NaN.
    """
    model.eval()
    total_loss_nats = 0.0
    total_count = 0
    n_batches = 0
    for i, u in enumerate(val_dl):
        if max_batches is not None and i >= max_batches:
            break
        u = u.to(device)
        inp, tgt = shift_for_ntp(u, pad_id=pad_id)
        logits = model(inp)
        per_pos_loss = byte_ce_with_pad_mask(
            logits, tgt, pad_id=pad_id, reduction="none"
        )  # (B, T) nats; pad positions already zero
        mask = (tgt != pad_id).float()
        total_loss_nats += float((per_pos_loss * mask).sum().item())
        total_count += int(mask.sum().item())
        n_batches += 1
    if total_count == 0:
        return {
            "val_bpb": float("nan"),
            "val_loss_nats": float("nan"),
            "val_n_batches": n_batches,
            "val_n_bytes": 0,
        }
    mean_nats = total_loss_nats / total_count
    return {
        "val_bpb": mean_nats / math.log(2),
        "val_loss_nats": mean_nats,
        "val_n_batches": n_batches,
        "val_n_bytes": int(total_count),
    }
