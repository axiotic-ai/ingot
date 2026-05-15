"""RunConfig: nested dataclasses + YAML loader / dumper / overrides / validation.

The dataclasses are the source of truth; YAML is just serialization. A `RunConfig`
round-trips through YAML losslessly. SPEC §13 defines the schema; §3 / §5.2 / §7.2
define the structural invariants enforced by `validate`.

Mirrors `chronos/src/chronos/utils/config.py` (nested dataclasses, no pydantic).
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import warnings
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, get_args, get_origin

import yaml

# ---------------------------------------------------------------------------
# Nested dataclasses (SPEC §13).
# ---------------------------------------------------------------------------


@dataclass
class DataConfig:
    name: str = "tinystories"
    seq_len_bytes: int = 2048
    batch_size: int = 8
    num_workers: int = 2


@dataclass
class EmbedConfig:
    kind: str = "per_byte"  # per_byte | element_txf | element_txf_window
    window_size: int = 1
    n_layers: int = 0
    d_embed: int = 192


@dataclass
class BackboneConfig:
    d_model: int = 256
    n_heads: int = 4
    mlp_ratio: int = 4
    layer_op: str = "full_attn"  # full_attn | fractal_cell
    n_layers: int = 4
    dropout: float = 0.0
    pos_embed: str = "rope"


@dataclass
class FractalConfig:
    cell_M: int = 32
    cell_stride: int = 16
    d_cell_stack: int = 1
    depth_cond: bool = True
    pad_last: bool = True


@dataclass
class CompressConfig:
    enabled: bool = False
    kind: str = "xattn"  # xattn | merge | pool_prefix
    target_ratio: float = 0.7
    n_stages: int = 1
    n_aux: int = 0


@dataclass
class UpsampleConfig:
    mode: str = "broadcast_linear"  # broadcast_linear | mlp | broadcast_only
    mlp_hidden: int = 512


@dataclass
class HeadConfig:
    tie_weights: bool = False


@dataclass
class TrainConfig:
    max_steps: int = 5000
    warmup_frac: float = 0.05
    lr: float = 3.0e-4
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    accum_steps: int = 1
    precision: str = "auto"  # auto | bf16 | fp32


@dataclass
class EvalConfig:
    every_steps: int = 500
    val_batches: int = 50
    generate_samples: bool = True
    n_samples: int = 8
    llm_judge: bool = False


@dataclass
class FlopParityConfig:
    match_to_run: str | None = None


@dataclass
class RunConfig:
    run_name: str = "unnamed"
    seed: int = 42
    output_root: str = "experiments/runs"

    data: DataConfig = field(default_factory=DataConfig)
    embed: EmbedConfig = field(default_factory=EmbedConfig)
    backbone: BackboneConfig = field(default_factory=BackboneConfig)
    fractal: FractalConfig = field(default_factory=FractalConfig)
    compress: CompressConfig = field(default_factory=CompressConfig)
    upsample: UpsampleConfig = field(default_factory=UpsampleConfig)
    head: HeadConfig = field(default_factory=HeadConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    flop_parity: FlopParityConfig = field(default_factory=FlopParityConfig)


# Map RunConfig field name → nested dataclass type (for `_from_dict`).
_NESTED_TYPES: dict[str, type] = {
    "data": DataConfig,
    "embed": EmbedConfig,
    "backbone": BackboneConfig,
    "fractal": FractalConfig,
    "compress": CompressConfig,
    "upsample": UpsampleConfig,
    "head": HeadConfig,
    "train": TrainConfig,
    "eval": EvalConfig,
    "flop_parity": FlopParityConfig,
}


# ---------------------------------------------------------------------------
# YAML <-> RunConfig.
# ---------------------------------------------------------------------------


def _from_dict(cls: type, data: dict[str, Any]) -> Any:
    """Recursively build a dataclass instance from a (possibly partial) dict.

    Unknown keys are ignored; missing keys inherit the dataclass default.
    """
    if not is_dataclass(cls):
        return data
    kwargs: dict[str, Any] = {}
    for f in fields(cls):
        if f.name not in data:
            continue
        value = data[f.name]
        nested = _NESTED_TYPES.get(f.name) if cls is RunConfig else None
        if nested is not None and isinstance(value, dict):
            kwargs[f.name] = _from_dict(nested, value)
        else:
            kwargs[f.name] = value
    return cls(**kwargs)


def load_config(path: str | Path) -> RunConfig:
    """Load a YAML file into a `RunConfig` with defaults filled and validated.

    Args:
        path: Path to a YAML config file. Empty / partial YAML is allowed; missing
            sections inherit the dataclass defaults.

    Returns:
        A validated `RunConfig`. `validate` is always called before returning.
    """
    with Path(path).open("r") as fh:
        raw = yaml.safe_load(fh) or {}
    cfg = _from_dict(RunConfig, raw)
    return validate(cfg)


def dump_config(cfg: RunConfig, path: str | Path) -> None:
    """Write the fully resolved `RunConfig` to YAML.

    Used by the trainer to write `experiments/runs/<run_id>/config.yaml`.

    Args:
        cfg: A resolved `RunConfig` (defaults already filled).
        path: Output YAML path. Parent dirs are created if missing.
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w") as fh:
        yaml.safe_dump(asdict(cfg), fh, sort_keys=False)


# ---------------------------------------------------------------------------
# Override application (dot-notation, type-coerced).
# ---------------------------------------------------------------------------


def _coerce(raw: str, annotation: Any, current: Any) -> Any:
    """Coerce a CLI string `raw` into the target type implied by `annotation` / `current`."""
    # Resolve `T | None` annotations to T.
    origin = get_origin(annotation)
    if origin is not None:
        args = [a for a in get_args(annotation) if a is not type(None)]
        if len(args) == 1:
            annotation = args[0]

    if raw.lower() in {"none", "null"} and (current is None or origin is not None):
        return None

    target = annotation if isinstance(annotation, type) else type(current)
    if target is bool:
        return raw.lower() in {"1", "true", "yes", "y"}
    if target is int:
        return int(raw)
    if target is float:
        return float(raw)
    return raw


def apply_overrides(cfg: RunConfig, overrides: list[str]) -> RunConfig:
    """Apply `--override a.b.c=value` style strings to a `RunConfig` in-place.

    Args:
        cfg: The config to mutate (also returned for chaining).
        overrides: List of `"path.to.field=value"` strings. Type coercion uses the
            field's dataclass annotation.

    Returns:
        The same `cfg`, mutated. Mirrors chronos's `_override` from `scripts/train.py`.
    """
    if not overrides:
        return cfg
    for kv in overrides:
        path, _, raw = kv.partition("=")
        parts = path.split(".")
        target: Any = cfg
        for p in parts[:-1]:
            target = getattr(target, p)
        leaf = parts[-1]
        # Find annotation on the *target's* dataclass.
        annotation: Any = type(getattr(target, leaf))
        if is_dataclass(target):
            for f in fields(target):
                if f.name == leaf:
                    annotation = f.type
                    break
        current = getattr(target, leaf)
        setattr(target, leaf, _coerce(raw, annotation, current))
    return cfg


# ---------------------------------------------------------------------------
# Structural validation (SPEC §13 / §3).
# ---------------------------------------------------------------------------


def validate(cfg: RunConfig) -> RunConfig:
    """Enforce SPEC §13 / §3 structural invariants on a `RunConfig`.

    Soft-overrides (with a `UserWarning`):
      - `embed.kind == "per_byte"` → forces `window_size=1, n_layers=0`.
      - `compress.enabled is False` → forces `n_stages=1`.

    Hard errors (raise `ValueError`):
      - `head.tie_weights` requires `embed.kind == "per_byte"` AND
        `upsample.mode == "broadcast_linear"` (SPEC §3.5).
      - `upsample.mode == "broadcast_only"` requires `embed.kind == "element_txf"`
        AND `embed.window_size == 1` (SPEC §3.4).
      - `compress.target_ratio` must be in (0, 1].
      - `backbone.n_heads` must divide `backbone.d_model`.

    Returns:
        The same `cfg`, mutated (defaults force-overridden where required).
    """
    # Soft overrides --------------------------------------------------------
    if cfg.embed.kind == "per_byte" and (cfg.embed.window_size != 1 or cfg.embed.n_layers != 0):
        warnings.warn(
            "embed.kind='per_byte' forces window_size=1 and n_layers=0; "
            f"got window_size={cfg.embed.window_size}, n_layers={cfg.embed.n_layers}.",
            UserWarning,
            stacklevel=2,
        )
        cfg.embed.window_size = 1
        cfg.embed.n_layers = 0

    if not cfg.compress.enabled and cfg.compress.n_stages != 1:
        warnings.warn(
            f"compress.enabled=False forces n_stages=1; got n_stages={cfg.compress.n_stages}.",
            UserWarning,
            stacklevel=2,
        )
        cfg.compress.n_stages = 1

    # Hard errors -----------------------------------------------------------
    if cfg.head.tie_weights and (
        cfg.embed.kind != "per_byte" or cfg.upsample.mode != "broadcast_linear"
    ):
        raise ValueError(
            "head.tie_weights requires embed.kind='per_byte' AND "
            "upsample.mode='broadcast_linear' (SPEC §3.5); "
            f"got embed.kind={cfg.embed.kind!r}, upsample.mode={cfg.upsample.mode!r}."
        )

    if cfg.upsample.mode == "broadcast_only" and (
        cfg.embed.kind != "element_txf" or cfg.embed.window_size != 1
    ):
        raise ValueError(
            "upsample.mode='broadcast_only' requires embed.kind='element_txf' AND "
            "embed.window_size=1 (SPEC §3.4); "
            f"got embed.kind={cfg.embed.kind!r}, "
            f"embed.window_size={cfg.embed.window_size}."
        )

    if not (0.0 < cfg.compress.target_ratio <= 1.0):
        raise ValueError(
            f"compress.target_ratio must be in (0, 1]; got {cfg.compress.target_ratio}."
        )

    if cfg.backbone.d_model % cfg.backbone.n_heads != 0:
        raise ValueError(
            f"backbone.n_heads ({cfg.backbone.n_heads}) must divide "
            f"backbone.d_model ({cfg.backbone.d_model})."
        )

    return cfg


# ---------------------------------------------------------------------------
# run_id (SPEC §7.3).
# ---------------------------------------------------------------------------


def _now() -> _dt.datetime:
    """Indirection for tests to monkeypatch the wall clock."""
    return _dt.datetime.now()


def run_id(cfg: RunConfig) -> str:
    """Build the canonical run id: `ingot_<run_name>_<seed>_<YYYYmmdd-HHMMSS>_<short_hash>`.

    `short_hash` is the first 6 chars of `sha256(yaml.safe_dump(asdict(cfg), sort_keys=True))`,
    which makes the id deterministic given the resolved config + a frozen timestamp.
    """
    canonical = yaml.safe_dump(asdict(cfg), sort_keys=True)
    short_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:6]
    ts = _now().strftime("%Y%m%d-%H%M%S")
    return f"ingot_{cfg.run_name}_{cfg.seed}_{ts}_{short_hash}"
