"""PresentHead tests (SPEC §3.5).

Covers:
    * Default (untied) `nn.Linear` head: forward shape and grad flow.
    * Compatibility assertions for `tie_weights=True` (per_byte + broadcast_linear
      + non-None embedder).
    * Pointer-equality of the head's weight with the embedder's per-byte lookup.
    * Tied-mode forward shape and grad accumulation on the shared parameter.
"""

from __future__ import annotations

import pytest
import torch

from ingot.models.embedder import ElementEmbedder
from ingot.models.head import PresentHead
from ingot.utils.config import EmbedConfig, HeadConfig

D = 64
V = 259  # 256 bytes + bos/eos/pad


def test_default_shape() -> None:
    head = PresentHead(HeadConfig(tie_weights=False), d_model=D, vocab_size=V)
    g = torch.randn(2, 32, D)
    out = head(g)
    assert out.shape == (2, 32, V)


def test_default_no_tying_no_embedder_required() -> None:
    """When tie_weights=False, embedder=None should be valid."""
    head = PresentHead(HeadConfig(tie_weights=False), d_model=D, vocab_size=V, embedder=None)
    g = torch.randn(2, 32, D)
    out = head(g)
    assert out.shape == (2, 32, V)


def test_tie_weights_requires_per_byte() -> None:
    embed = ElementEmbedder(
        EmbedConfig(kind="element_txf", window_size=8, n_layers=2, d_embed=D),
        d_model=D,
        vocab_size=V,
    )
    with pytest.raises((ValueError, AssertionError)):
        PresentHead(
            HeadConfig(tie_weights=True),
            d_model=D,
            vocab_size=V,
            embedder=embed,
            upsample_mode="broadcast_linear",
            embed_kind="element_txf",
        )


def test_tie_weights_requires_broadcast_linear() -> None:
    embed = ElementEmbedder(
        EmbedConfig(kind="per_byte", window_size=1, n_layers=0, d_embed=0),
        d_model=D,
        vocab_size=V,
    )
    with pytest.raises((ValueError, AssertionError)):
        PresentHead(
            HeadConfig(tie_weights=True),
            d_model=D,
            vocab_size=V,
            embedder=embed,
            upsample_mode="mlp",
            embed_kind="per_byte",
        )


def test_tie_weights_requires_embedder() -> None:
    with pytest.raises((ValueError, AssertionError)):
        PresentHead(
            HeadConfig(tie_weights=True),
            d_model=D,
            vocab_size=V,
            embedder=None,
            upsample_mode="broadcast_linear",
            embed_kind="per_byte",
        )


def test_tie_weights_pointer_equality() -> None:
    embed = ElementEmbedder(
        EmbedConfig(kind="per_byte", window_size=1, n_layers=0, d_embed=0),
        d_model=D,
        vocab_size=V,
    )
    head = PresentHead(
        HeadConfig(tie_weights=True),
        d_model=D,
        vocab_size=V,
        embedder=embed,
        upsample_mode="broadcast_linear",
        embed_kind="per_byte",
    )
    # Find the embedder's byte table.
    byte_table = None
    for m in embed.modules():
        if isinstance(m, torch.nn.Embedding) and m.num_embeddings == V:
            byte_table = m
            break
    assert byte_table is not None
    # Head must use the same parameter object.
    head_param_data_ptrs = {p.data_ptr() for p in head.parameters()}
    embed_table_ptr = byte_table.weight.data_ptr()
    assert embed_table_ptr in head_param_data_ptrs


def test_tie_weights_forward_shape() -> None:
    embed = ElementEmbedder(
        EmbedConfig(kind="per_byte", window_size=1, n_layers=0, d_embed=0),
        d_model=D,
        vocab_size=V,
    )
    head = PresentHead(
        HeadConfig(tie_weights=True),
        d_model=D,
        vocab_size=V,
        embedder=embed,
        upsample_mode="broadcast_linear",
        embed_kind="per_byte",
    )
    g = torch.randn(2, 32, D)
    out = head(g)
    assert out.shape == (2, 32, V)


def test_grad_flow_default() -> None:
    head = PresentHead(HeadConfig(tie_weights=False), d_model=D, vocab_size=V)
    g = torch.randn(2, 32, D, requires_grad=True)
    out = head(g)
    out.sum().backward()
    assert g.grad is not None
    for p in head.parameters():
        assert p.grad is not None


def test_grad_flow_tied() -> None:
    embed = ElementEmbedder(
        EmbedConfig(kind="per_byte", window_size=1, n_layers=0, d_embed=0),
        d_model=D,
        vocab_size=V,
    )
    head = PresentHead(
        HeadConfig(tie_weights=True),
        d_model=D,
        vocab_size=V,
        embedder=embed,
        upsample_mode="broadcast_linear",
        embed_kind="per_byte",
    )
    g = torch.randn(2, 32, D, requires_grad=True)
    out = head(g)
    out.sum().backward()
    assert g.grad is not None
    # The shared embedding weight should accumulate gradient.
    byte_table = next(
        m for m in embed.modules() if isinstance(m, torch.nn.Embedding) and m.num_embeddings == V
    )
    assert byte_table.weight.grad is not None
