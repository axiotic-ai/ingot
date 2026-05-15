"""Tests for ingot.utils.config.

Covers SPEC §13 (YAML schema), §5.2 (matrix → axis mapping), §3 (module contracts).
TDD: these were written before config.py existed.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import pytest
import yaml

from ingot.utils.config import (
    RunConfig,
    apply_overrides,
    dump_config,
    load_config,
    run_id,
    validate,
)

CONFIGS_DIR = Path(__file__).resolve().parents[1] / "configs"

MATRIX_ROWS = {
    "byte_b0": ("per_byte", "full_attn", False),
    "byte_e": ("element_txf", "full_attn", False),
    "byte_c": ("per_byte", "full_attn", True),
    "byte_f": ("per_byte", "fractal_cell", False),
    "byte_ec": ("element_txf", "full_attn", True),
    "byte_ef": ("element_txf", "fractal_cell", False),
    "byte_cf": ("per_byte", "fractal_cell", True),
    "byte_ingot": ("element_txf", "fractal_cell", True),
    "byte_ingot_plus": ("element_txf", "fractal_cell", True),
}


def _write_yaml(tmp_path: Path, data: dict) -> Path:
    p = tmp_path / "cfg.yaml"
    with p.open("w") as fh:
        yaml.safe_dump(data, fh)
    return p


# --- defaults ---


def test_defaults_load(tmp_path: Path) -> None:
    """Empty YAML → RunConfig with all defaults filled in."""
    p = _write_yaml(tmp_path, {})
    cfg = load_config(p)
    assert isinstance(cfg, RunConfig)
    # SPEC §7.2 / §13 defaults
    assert cfg.data.seq_len_bytes == 2048
    assert cfg.data.batch_size == 8
    assert cfg.backbone.d_model == 256
    assert cfg.backbone.n_heads == 4
    assert cfg.backbone.n_layers == 4
    assert cfg.fractal.cell_M == 32
    assert cfg.fractal.cell_stride == 16
    assert cfg.train.max_steps == 5000
    assert cfg.train.lr == pytest.approx(3.0e-4)


# --- validate() rules ---


def test_validate_per_byte_forces_w1(tmp_path: Path) -> None:
    """SPEC §13: per_byte → window_size=1, n_layers=0 (force-overridden, warning)."""
    p = _write_yaml(
        tmp_path,
        {
            "embed": {"kind": "per_byte", "window_size": 16, "n_layers": 2},
            "backbone": {"layer_op": "full_attn"},
            "compress": {"enabled": False},
        },
    )
    with pytest.warns(UserWarning):
        cfg = load_config(p)
    assert cfg.embed.window_size == 1
    assert cfg.embed.n_layers == 0


def test_validate_compress_disabled_forces_single_stage(tmp_path: Path) -> None:
    """SPEC §13: compress.enabled=False → n_stages=1 (force-overridden, warning)."""
    p = _write_yaml(
        tmp_path,
        {
            "compress": {"enabled": False, "n_stages": 3},
        },
    )
    with pytest.warns(UserWarning):
        cfg = load_config(p)
    assert cfg.compress.n_stages == 1


def test_validate_tie_weights_incompatible() -> None:
    """SPEC §3.5: tie_weights requires per_byte + broadcast_linear."""
    cfg = RunConfig()
    cfg.head.tie_weights = True
    cfg.embed.kind = "element_txf"
    cfg.upsample.mode = "broadcast_linear"
    with pytest.raises(ValueError):
        validate(cfg)


def test_validate_broadcast_only_assertion() -> None:
    """SPEC §3.4: broadcast_only only legal under element_txf with W=1."""
    cfg = RunConfig()
    cfg.upsample.mode = "broadcast_only"
    cfg.embed.kind = "per_byte"
    with pytest.raises(ValueError):
        validate(cfg)


def test_validate_target_ratio_range() -> None:
    """target_ratio must be in (0, 1]."""
    cfg = RunConfig()
    cfg.compress.target_ratio = 0.0
    with pytest.raises(ValueError):
        validate(cfg)
    cfg2 = RunConfig()
    cfg2.compress.target_ratio = 1.5
    with pytest.raises(ValueError):
        validate(cfg2)


def test_validate_n_heads_divides_d_model() -> None:
    """SPEC: n_heads must divide d_model."""
    cfg = RunConfig()
    cfg.backbone.d_model = 256
    cfg.backbone.n_heads = 3
    with pytest.raises(ValueError):
        validate(cfg)


# --- overrides ---


def test_apply_overrides_dot_notation() -> None:
    """`train.max_steps=100` → cfg.train.max_steps == 100, type-coerced to int."""
    cfg = RunConfig()
    cfg = apply_overrides(cfg, ["train.max_steps=100"])
    assert cfg.train.max_steps == 100
    assert isinstance(cfg.train.max_steps, int)


def test_apply_overrides_type_coercion() -> None:
    """Bool, float, str all coerce via the field annotation."""
    cfg = RunConfig()
    cfg = apply_overrides(
        cfg,
        [
            "head.tie_weights=true",
            "train.lr=1e-3",
            "embed.kind=element_txf",
            "compress.enabled=false",
        ],
    )
    assert cfg.head.tie_weights is True
    assert isinstance(cfg.head.tie_weights, bool)
    assert cfg.train.lr == pytest.approx(1e-3)
    assert isinstance(cfg.train.lr, float)
    assert cfg.embed.kind == "element_txf"
    assert cfg.compress.enabled is False


# --- roundtrip ---


def test_dump_load_roundtrip(tmp_path: Path) -> None:
    """dump → load yields equal config (after both pass validate)."""
    cfg = RunConfig()
    cfg.run_name = "round_trip"
    cfg.embed.kind = "element_txf"
    cfg.embed.window_size = 16
    cfg.backbone.layer_op = "fractal_cell"
    cfg.compress.enabled = True
    cfg.compress.n_stages = 3
    cfg = validate(cfg)

    out = tmp_path / "out.yaml"
    dump_config(cfg, out)
    cfg2 = load_config(out)
    assert asdict(cfg) == asdict(cfg2)


# --- run_id ---


def test_run_id_deterministic(monkeypatch: pytest.MonkeyPatch) -> None:
    """Same cfg + frozen timestamp → same run_id (and a stable 6-char hash)."""
    cfg = RunConfig()
    cfg.run_name = "byte_b0"
    cfg.seed = 7

    import ingot.utils.config as config_mod

    class _FrozenDT:
        @staticmethod
        def now() -> _FrozenDT:
            return _FrozenDT()

        def strftime(self, fmt: str) -> str:
            return "20260101-120000"

    monkeypatch.setattr(config_mod, "_now", lambda: _FrozenDT())

    a = run_id(cfg)
    b = run_id(cfg)
    assert a == b
    assert a.startswith("ingot_byte_b0_7_20260101-120000_")
    # last segment is exactly 6 chars
    assert len(a.rsplit("_", 1)[-1]) == 6


# --- matrix YAMLs ---


@pytest.mark.parametrize("stem", sorted(MATRIX_ROWS.keys()))
def test_all_nine_matrix_configs_valid(stem: str) -> None:
    """Each of the 9 SPEC §12 matrix YAMLs loads + validates without raising."""
    p = CONFIGS_DIR / f"{stem}.yaml"
    assert p.exists(), f"missing config file: {p}"
    cfg = load_config(p)
    assert isinstance(cfg, RunConfig)


@pytest.mark.parametrize(
    "stem,expected", sorted(MATRIX_ROWS.items()), ids=lambda x: x if isinstance(x, str) else None
)
def test_matrix_axis_mapping(stem: str, expected: tuple[str, str, bool]) -> None:
    """SPEC §5.2: each row has the correct (embed.kind, layer_op, compress.enabled) triple."""
    p = CONFIGS_DIR / f"{stem}.yaml"
    cfg = load_config(p)
    embed_kind, layer_op, compress_enabled = expected
    assert cfg.embed.kind == embed_kind, f"{stem}: embed.kind"
    assert cfg.backbone.layer_op == layer_op, f"{stem}: layer_op"
    assert cfg.compress.enabled is compress_enabled, f"{stem}: compress.enabled"
