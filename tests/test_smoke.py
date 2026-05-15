"""L0 smoke test — confirms scaffolding wires up correctly.

Replaced/extended in later tasks once real modules land (§11).
"""

from __future__ import annotations

from chronos.utils import seed_everything

import ingot
from ingot.utils.config import RunConfig


def test_ingot_version() -> None:
    assert ingot.__version__ == "0.1.0"


def test_chronos_path_dep_importable() -> None:
    # Load-bearing: ingot's path-dep on ../chronos must expose chronos.utils.
    assert callable(seed_everything)


def test_tiny_cfg_factory(tiny_cfg: RunConfig) -> None:
    assert tiny_cfg.run_name == "tiny_test"
    assert tiny_cfg.backbone.d_model == 32
