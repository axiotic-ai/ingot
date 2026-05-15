"""AdamW factory + cosine LR schedule with warmup.

Mirrors ``chronos.training.trainer._cosine_lr`` (SPEC §7.1: AdamW with
``lr=3e-4, betas=(0.9, 0.95), wd=0.1``; linear warmup for ``warmup_frac``
of ``max_steps``, cosine decay to ``0.1 × lr``).

The two functions here are the sole optimiser primitives the trainer calls.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import torch


def make_optimizer(
    params: Iterable[torch.nn.Parameter],
    *,
    lr: float = 3e-4,
    weight_decay: float = 0.1,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
) -> torch.optim.AdamW:
    """Build an AdamW optimiser with the SPEC §7.1 defaults.

    Args:
        params: Iterable of parameters to optimise (typically
            ``model.parameters()``).
        lr: Peak learning rate (default ``3e-4``).
        weight_decay: AdamW weight decay (default ``0.1``).
        betas: Adam beta coefficients (default ``(0.9, 0.95)``).
        eps: Adam epsilon (default ``1e-8``).

    Returns:
        A new :class:`torch.optim.AdamW`.
    """
    return torch.optim.AdamW(
        params, lr=lr, betas=betas, weight_decay=weight_decay, eps=eps
    )


def cosine_lr(
    step: int,
    *,
    max_steps: int,
    lr: float,
    warmup_frac: float,
    min_lr_frac: float = 0.1,
) -> float:
    """Linear warmup over ``warmup_frac × max_steps``; then cosine to ``min_lr_frac × lr``.

    Identical in shape to chronos's ``_cosine_lr``. The function is
    deterministic in ``step`` and does not mutate state -- the trainer calls
    it once per optim step and writes the value into every param group.

    Args:
        step: Current optimiser step (0-indexed). Past ``max_steps``, the
            schedule clamps to ``min_lr_frac × lr``.
        max_steps: Total scheduled optimiser steps.
        lr: Peak learning rate.
        warmup_frac: Fraction of ``max_steps`` spent in linear warmup.
        min_lr_frac: Floor of the cosine decay relative to ``lr`` (default
            ``0.1`` -> decays to ``0.1·lr``, matching SPEC §7.1).

    Returns:
        The scheduled learning rate at ``step`` (a Python float).
    """
    warmup_steps = max(1, int(warmup_frac * max_steps))
    if step < warmup_steps:
        return lr * step / warmup_steps
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    cos = 0.5 * (1.0 + math.cos(math.pi * progress))
    return lr * (min_lr_frac + (1.0 - min_lr_frac) * cos)
