"""``build_model(cfg)`` — the SOLE entry point for backbone construction.

SPEC §12 mandates that ``build_model`` is the only place a backbone is
instantiated; tests, training scripts, and eval scripts must all go through
this function. Atomic modules never import each other; they are composed
exclusively in ``backbone.py`` and exposed here.

Usage::

    from ingot.utils.config import load_config
    from ingot.models.build import build_model

    cfg = load_config("configs/byte_ingot.yaml")
    model = build_model(cfg)        # ready for forward(u) on cfg.data.seq_len_bytes
"""

from __future__ import annotations

from ingot.models.backbone import IngotBackbone
from ingot.utils.config import RunConfig


def build_model(cfg: RunConfig) -> IngotBackbone:
    """Construct an ``IngotBackbone`` from a fully-resolved ``RunConfig``.

    The returned model is ready for ``forward(u)`` on inputs of length
    ``cfg.data.seq_len_bytes`` (the upsampler's per-length tables populate
    lazily on the first forward; subsequent forwards with a different ``U``
    re-populate transparently).

    Args:
        cfg: A validated ``RunConfig`` (typically the output of
            ``ingot.utils.config.load_config``).

    Returns:
        A new ``IngotBackbone`` instance on CPU. Move it to a device with
        ``model.to(device)`` after construction.
    """
    return IngotBackbone(cfg)
