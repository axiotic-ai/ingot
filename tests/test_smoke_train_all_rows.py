"""Integration smoke test: train every buildable matrix row for 4 steps.

For each of the 8 SPEC §5.2 buildable rows ({B0, E, C, F, EC, EF, CF, Ingot}),
this test:

  1. Loads the YAML config.
  2. Scales it down with :func:`tests.utils.scale_down_for_test`.
  3. Replaces the dataloaders with **synthetic byte data** (no HF download).
  4. Runs :class:`Trainer.fit` for 4 steps on CPU.
  5. Asserts the run-dir layout from SPEC §7.3 exists and the summary numbers
     are sane (param_count > 0, val_bpb in a plausible range, no NaN).

Ingot+ is intentionally excluded: it depends on the optional ``n_aux=128``
side-channel which is not in the buildable matrix for v1.

Synthetic data is plain ``torch.randint(0, 256, ...)`` over the 256-byte
prefix of the vocab; the model has full vocab (259 incl. specials) so the
forward path is exercised end-to-end.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader

from ingot.models.build import build_model
from ingot.training.trainer import Trainer
from ingot.utils.config import load_config
from tests.utils import scale_down_for_test

CONFIGS_DIR = Path(__file__).resolve().parents[1] / "configs"

# 8 buildable rows -- excludes Ingot+ (n_aux side-channel is optional, not
# part of the buildable matrix for v1).
ROWS = ["b0", "e", "c", "f", "ec", "ef", "cf", "ingot"]


def _make_synthetic_dl(cfg, n_blocks: int) -> DataLoader:
    """Build a tiny in-memory synthetic byte DataLoader.

    Returns a DataLoader yielding ``(B, T)`` int64 tensors with random byte ids
    in ``[0, 256)`` (no specials, no padding).
    """
    blocks = torch.randint(0, 256, (n_blocks, cfg.data.seq_len_bytes), dtype=torch.long)
    items = [blocks[i] for i in range(n_blocks)]
    return DataLoader(items, batch_size=cfg.data.batch_size, shuffle=False)


@pytest.mark.parametrize("row", ROWS)
def test_train_4_steps_per_row(row: str, tmp_path: Path) -> None:
    """End-to-end: each row trains 4 steps on synthetic CPU data without crashing."""
    cfg = load_config(CONFIGS_DIR / f"byte_{row}.yaml")
    cfg = scale_down_for_test(cfg)

    cfg.run_name = f"smoke_{row}"
    cfg.train.max_steps = 4
    cfg.eval.every_steps = 4  # one in-loop eval right at the end
    cfg.eval.val_batches = 1
    cfg.output_root = str(tmp_path)
    cfg.train.warmup_frac = 0.0  # skip warmup ramp at this scale

    model = build_model(cfg)
    train_dl = _make_synthetic_dl(cfg, n_blocks=8)
    val_dl = _make_synthetic_dl(cfg, n_blocks=2)

    trainer = Trainer(cfg, model, train_dl, val_dl, device=torch.device("cpu"))
    summary = trainer.fit()

    # ---- SPEC §7.3 run-dir layout -------------------------------------
    assert (trainer.run_dir / "config.yaml").exists(), f"{row}: config.yaml missing"
    assert (trainer.run_dir / "metrics.jsonl").exists(), f"{row}: metrics.jsonl missing"
    assert (trainer.run_dir / "summary.json").exists(), f"{row}: summary.json missing"
    assert (trainer.run_dir / "checkpoints" / "last.pt").exists(), f"{row}: last.pt missing"

    # ---- summary sanity -------------------------------------------------
    assert summary["final_step"] == 4, f"{row}: ran wrong number of steps"
    assert summary["param_count"] > 0, f"{row}: zero params?"

    val_bpb = summary["final_val_bpb"]
    # NaN check (NaN != NaN); guard the inequality with a NaN screen first.
    assert val_bpb == val_bpb, f"{row}: NaN val_bpb"
    # Untrained tiny byte model: random over 256 vocab -> ~8 bpb upper bound.
    # Allow generous range to absorb seed noise on a 4-step run.
    assert 0.5 < val_bpb < 12.0, f"{row}: val_bpb={val_bpb} out of plausible range"


def test_smoke_runtime_under_30s(tmp_path: Path) -> None:
    """Smoke runtime guard: a single row should train in well under 30 seconds.

    This isn't strictly a correctness check but catches accidental scale-up
    regressions in the test config. We pick the smallest row (B0) and time it.
    """
    cfg = load_config(CONFIGS_DIR / "byte_b0.yaml")
    cfg = scale_down_for_test(cfg)
    cfg.run_name = "smoke_timing"
    cfg.train.max_steps = 4
    cfg.eval.every_steps = 4
    cfg.eval.val_batches = 1
    cfg.output_root = str(tmp_path)
    cfg.train.warmup_frac = 0.0

    model = build_model(cfg)
    train_dl = _make_synthetic_dl(cfg, n_blocks=8)
    val_dl = _make_synthetic_dl(cfg, n_blocks=2)

    t0 = time.perf_counter()
    trainer = Trainer(cfg, model, train_dl, val_dl, device=torch.device("cpu"))
    trainer.fit()
    elapsed = time.perf_counter() - t0

    assert elapsed < 30.0, f"smoke run took {elapsed:.1f}s; scale-down may have drifted"
