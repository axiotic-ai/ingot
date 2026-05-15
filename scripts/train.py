"""Single-config training entry point for ingot.

Mirrors ``chronos/scripts/train.py``: a thin fire-based CLI that loads a YAML
config, applies dot-notation overrides, builds dataloaders + model via the
canonical entry points, and runs the trainer to completion.

Usage::

    uv run python scripts/train.py configs/byte_b0.yaml
    uv run python scripts/train.py configs/byte_ingot.yaml \\
        --override "['train.max_steps=200', 'data.batch_size=4']"

The trainer writes the fully-resolved config + metrics + checkpoints under
``cfg.output_root/<run_id>/`` (SPEC §7.3).
"""

from __future__ import annotations

import sys
from pathlib import Path

import fire

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from chronos.utils import seed_everything  # noqa: E402

from ingot.data.bytes.tinystories import (  # noqa: E402
    TinyStoriesByteSpec,
    make_dataloaders,
)
from ingot.models.build import build_model  # noqa: E402
from ingot.training.trainer import Trainer  # noqa: E402
from ingot.utils.config import apply_overrides, load_config  # noqa: E402


def main(config: str, override: list[str] | str | None = None) -> dict:
    """Train an ingot model from ``config`` (YAML), with optional overrides.

    Args:
        config: Path to a YAML config (one of ``configs/byte_*.yaml``, or a
            user-authored YAML matching SPEC §13).
        override: Optional list of ``"a.b.c=value"`` strings (or a single such
            string). Applied after YAML load, before validation invariants
            re-fire via :func:`apply_overrides`'s downstream caller.

    Returns:
        The :class:`Trainer.fit` summary dict.
    """
    cfg = load_config(config)
    if override:
        items = [override] if isinstance(override, str) else list(override)
        cfg = apply_overrides(cfg, items)

    seed_everything(cfg.seed)

    spec = TinyStoriesByteSpec(seq_len_bytes=cfg.data.seq_len_bytes)
    train_dl, val_dl = make_dataloaders(
        spec,
        batch_size=cfg.data.batch_size,
        num_workers=cfg.data.num_workers,
    )

    model = build_model(cfg)
    trainer = Trainer(cfg, model, train_dl, val_dl)
    summary = trainer.fit()
    print("\nSummary:")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    return summary


if __name__ == "__main__":
    fire.Fire(main)
