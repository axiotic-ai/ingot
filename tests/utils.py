"""Test utilities. Keep this small and stable - it's imported by every e2e test."""

from __future__ import annotations

from copy import deepcopy

from ingot.utils.config import RunConfig, validate


def scale_down_for_test(cfg: RunConfig) -> RunConfig:
    """Shrink a config to dimensions that fit on CPU in <30s per forward.

    Conservative choices: D=64 (was 256), n_layers=2 (was 4), n_heads=4,
    seq_len=64 (was 2048), batch=2 (was 8), cell_M=16, cell_stride=8.

    Mutates a deep copy and returns it. Original cfg untouched.

    Args:
        cfg: A validated `RunConfig` (typically from `load_config`).

    Returns:
        A new validated `RunConfig` with reduced dimensions suitable for
        CPU-bound test runs. The input `cfg` is never mutated.
    """
    cfg = deepcopy(cfg)

    cfg.data.seq_len_bytes = 64
    cfg.data.batch_size = 2
    cfg.data.num_workers = 0

    cfg.backbone.d_model = 64
    cfg.backbone.n_heads = 4
    cfg.backbone.n_layers = 2
    cfg.backbone.dropout = 0.0

    if cfg.embed.kind == "element_txf":
        cfg.embed.window_size = 8
        cfg.embed.n_layers = 2
        cfg.embed.d_embed = 64

    cfg.fractal.cell_M = 16
    cfg.fractal.cell_stride = 8
    cfg.fractal.d_cell_stack = 1

    if cfg.compress.enabled:
        cfg.compress.n_stages = 2
        # target_ratio=0.5 so T_in=64 -> T_out=32 cleanly.
        cfg.compress.target_ratio = 0.5

    cfg.train.max_steps = 4

    # Re-apply structural invariants (SPEC §13) after mutation. This is a no-op
    # for clean configs but guards against accidental drift if a caller relies
    # on validate's soft-overrides (e.g. n_stages forced to 1 when compress
    # disabled).
    return validate(cfg)
