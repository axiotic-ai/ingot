"""Composition + smoke tests for ``IngotBackbone`` over the SPEC §5.2 matrix.

The backbone is the composer of all six atomic modules; these tests assert that:
    * Every one of the 9 axis configurations builds and forwards without NaN/inf.
    * Gradient flows to every learnable parameter (no stranded params).
    * F-axis ON variants share exactly ONE ``FractalCell`` instance (SPEC §3.2.2).
    * F-axis OFF variants instantiate ``n_stages × n_layers`` distinct
      ``FullAttnBlock``s (SPEC §3.2.1).
    * Compressor count is exactly ``n_stages - 1`` when ``compress.enabled`` and 0
      otherwise (SPEC §3.3 / §13).
    * Param counts are within a sane band for the scaled-down configs.
    * Weight tying produces pointer equality between embedder table and head
      weight (SPEC §3.5).
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

from ingot.models.build import build_model
from ingot.models.compress import Compressor
from ingot.models.fractal_cell import FractalCell
from ingot.models.head import PresentHead
from ingot.models.stage_op import FullAttnBlock
from ingot.utils.config import RunConfig, load_config

ROW_CONFIGS: list[str] = [
    "b0",
    "e",
    "c",
    "f",
    "ec",
    "ef",
    "cf",
    "ingot",
    "ingot_plus",
]

# ``ingot_plus`` enables the aux side-channel (n_aux=128) which is gated as
# NotImplementedError in ``Compressor.from_config`` (Phase 3 deferral).
ROWS_WITH_AUX_DEFERRAL: set[str] = {"ingot_plus"}


def _scaled_cfg(row: str, *, want_compressors: int | None = None) -> RunConfig:
    """Load a row's YAML and shrink it to CPU-friendly dimensions for unit tests.

    ``want_compressors`` overrides ``compress.n_stages`` when ``compress.enabled``
    is true (else SPEC §13 forces ``n_stages = 1`` and the override is ignored).
    """
    cfg = load_config(f"configs/byte_{row}.yaml")
    cfg.data.seq_len_bytes = 64
    cfg.data.batch_size = 2
    cfg.backbone.d_model = 32
    cfg.backbone.n_heads = 2
    cfg.backbone.n_layers = 2
    cfg.embed.d_embed = 32  # only used when kind=element_txf
    if cfg.embed.kind == "element_txf":
        cfg.embed.n_layers = 2
    cfg.fractal.cell_M = 16
    cfg.fractal.cell_stride = 8
    if want_compressors is not None and cfg.compress.enabled:
        cfg.compress.n_stages = want_compressors + 1
    return cfg


# ---------------------------------------------------------------------------
# 1) Build + smoke forward across all 9 rows.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("row", ROW_CONFIGS)
def test_build_succeeds(row: str) -> None:
    """Build + smoke forward for every row of the SPEC §5.2 matrix."""
    cfg = _scaled_cfg(row, want_compressors=2 if row not in {"b0", "e", "f", "ef"} else None)
    if row in ROWS_WITH_AUX_DEFERRAL:
        with pytest.raises(NotImplementedError):
            build_model(cfg)
        return

    model = build_model(cfg)
    assert model is not None
    assert model.vocab_size == 259

    u = torch.randint(0, 256, (cfg.data.batch_size, cfg.data.seq_len_bytes))
    out = model(u)
    assert out.shape == (cfg.data.batch_size, cfg.data.seq_len_bytes, model.vocab_size)
    assert not torch.isnan(out).any(), f"{row}: NaN in logits"
    assert not torch.isinf(out).any(), f"{row}: inf in logits"


# ---------------------------------------------------------------------------
# 2) Gradient flows to every learnable parameter.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("row", ROW_CONFIGS)
def test_grad_flows_to_all_params(row: str) -> None:
    """Every parameter with ``requires_grad`` must receive a gradient."""
    cfg = _scaled_cfg(row, want_compressors=2 if row not in {"b0", "e", "f", "ef"} else None)
    if row in ROWS_WITH_AUX_DEFERRAL:
        pytest.skip("ingot_plus aux side-channel deferred to Phase 3")

    model = build_model(cfg)
    u = torch.randint(0, 256, (cfg.data.batch_size, cfg.data.seq_len_bytes))
    out = model(u)
    out.sum().backward()
    no_grad = [n for n, p in model.named_parameters() if p.grad is None and p.requires_grad]
    assert not no_grad, f"{row}: params without grad: {no_grad}"


# ---------------------------------------------------------------------------
# 3) F axis ON: exactly one FractalCell instance is constructed.
# ---------------------------------------------------------------------------


def test_fractal_cell_is_shared() -> None:
    """For F / EF / CF / Ingot: only ONE ``FractalCell`` (SPEC §3.2.2)."""
    for row in ["f", "ef", "cf", "ingot"]:
        cfg = _scaled_cfg(row, want_compressors=1 if row in {"cf", "ingot"} else None)
        model = build_model(cfg)
        n_cells = sum(1 for m in model.modules() if isinstance(m, FractalCell))
        assert n_cells == 1, f"{row}: expected 1 FractalCell, got {n_cells}"


# ---------------------------------------------------------------------------
# 4) F axis OFF: n_stages × n_layers distinct FullAttnBlock instances.
# ---------------------------------------------------------------------------


def test_full_attn_blocks_are_distinct() -> None:
    """For B0 / E / C / EC: ``n_stages × n_layers`` distinct ``FullAttnBlock``s.

    With ``compress.enabled`` False, the SPEC §13 invariant forces
    ``n_stages = 1``; with it true we use the YAML's value (or our override).
    """
    for row in ["b0", "e", "c", "ec"]:
        cfg = _scaled_cfg(row, want_compressors=1 if row in {"c", "ec"} else None)
        model = build_model(cfg)
        n_blocks = sum(1 for m in model.modules() if isinstance(m, FullAttnBlock))
        effective_stages = cfg.compress.n_stages if cfg.compress.enabled else 1
        expected = cfg.backbone.n_layers * effective_stages
        assert n_blocks == expected, (
            f"{row}: expected {expected} FullAttnBlocks "
            f"(n_layers={cfg.backbone.n_layers}, n_stages={effective_stages}); "
            f"got {n_blocks}"
        )


# ---------------------------------------------------------------------------
# 5) Compressors are present iff compress.enabled.
# ---------------------------------------------------------------------------


def test_compressors_only_when_enabled() -> None:
    """B0 / E / F / EF: 0 compressors. C / EC / CF / Ingot: ``n_stages - 1``."""
    cases = [
        ("b0", 0),
        ("e", 0),
        ("f", 0),
        ("ef", 0),
        ("c", 1),
        ("ec", 1),
        ("cf", 1),
        ("ingot", 2),
    ]
    for row, expected in cases:
        cfg = _scaled_cfg(
            row,
            want_compressors=expected if expected != 0 else None,
        )
        model = build_model(cfg)
        n_comp = sum(1 for m in model.modules() if isinstance(m, Compressor))
        assert n_comp == expected, f"{row}: expected {expected} compressors, got {n_comp}"


# ---------------------------------------------------------------------------
# 6) Param counts in a sane band.
# ---------------------------------------------------------------------------


def test_param_counts_reasonable() -> None:
    """Param counts are between 10k and 1M for the scaled-down configs."""
    for row in ROW_CONFIGS:
        if row in ROWS_WITH_AUX_DEFERRAL:
            continue
        cfg = _scaled_cfg(
            row,
            want_compressors=2 if row not in {"b0", "e", "f", "ef"} else None,
        )
        model = build_model(cfg)
        n = model.num_parameters()
        assert 10_000 < n < 1_000_000, f"{row}: {n} params outside sane band"


# ---------------------------------------------------------------------------
# 7) Tied weights: pointer equality between embedder table and head weight.
# ---------------------------------------------------------------------------


def test_tied_weights_when_enabled() -> None:
    """Enabling ``head.tie_weights`` on B0 yields pointer-equal head/embed weights."""
    cfg = load_config("configs/byte_b0.yaml")
    cfg.data.seq_len_bytes = 64
    cfg.backbone.d_model = 32
    cfg.backbone.n_heads = 2
    cfg.backbone.n_layers = 2
    cfg.head.tie_weights = True
    model = build_model(cfg)

    # Locate the embedder's per-byte table (SPEC §3.5: only nn.Embedding with
    # shape (vocab_size, d_model)).
    byte_table: nn.Embedding | None = None
    for m in model.embedder.modules():
        if (
            isinstance(m, nn.Embedding)
            and m.num_embeddings == model.vocab_size
            and m.embedding_dim == cfg.backbone.d_model
        ):
            byte_table = m
            break
    assert byte_table is not None, "could not locate per-byte embedding table"

    head = next(m for m in model.modules() if isinstance(m, PresentHead))
    assert head.tie_weights is True
    assert head.weight.data_ptr() == byte_table.weight.data_ptr()
    # Sanity: a forward still works with the tied weight.
    u = torch.randint(0, 256, (2, cfg.data.seq_len_bytes))
    out = model(u)
    assert out.shape == (2, cfg.data.seq_len_bytes, model.vocab_size)


# ---------------------------------------------------------------------------
# 8) build_model is the sole entry point: tests use it (not IngotBackbone).
# ---------------------------------------------------------------------------


def test_build_model_returns_correct_type() -> None:
    """``build_model`` returns a callable nn.Module with the expected API."""
    from ingot.models.backbone import IngotBackbone

    cfg = _scaled_cfg("b0")
    model = build_model(cfg)
    assert isinstance(model, IngotBackbone)
    assert isinstance(model, nn.Module)
    assert hasattr(model, "vocab_size") and hasattr(model, "num_parameters")
    assert callable(model.forward)
