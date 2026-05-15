"""Shared pytest fixtures."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ingot.utils.config import RunConfig


@pytest.fixture(autouse=True)
def _set_seed() -> None:
    torch.manual_seed(0)
    np.random.seed(0)


@pytest.fixture
def tiny_cfg() -> RunConfig:
    """A minimal RunConfig sized for CPU smoke / causality tests.

    Mirrors the prior dict-based fixture's shape (B0 corner of the matrix), but
    returns a typed `RunConfig` now that `ingot.utils.config` exists.
    """
    cfg = RunConfig()
    cfg.run_name = "tiny_test"
    cfg.seed = 0
    cfg.data.seq_len_bytes = 64
    cfg.data.batch_size = 2
    cfg.data.num_workers = 0
    cfg.backbone.d_model = 32
    cfg.backbone.n_heads = 2
    cfg.backbone.mlp_ratio = 2
    cfg.backbone.n_layers = 1
    cfg.train.max_steps = 2
    cfg.train.warmup_frac = 0.0
    cfg.train.lr = 1e-3
    cfg.train.weight_decay = 0.0
    return cfg
