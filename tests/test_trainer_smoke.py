"""Smoke tests for ``ingot.training.trainer.Trainer``.

Four tests:
  * ``test_trainer_smoke_b0`` -- end-to-end short run on a scaled-down B0;
    asserts artefacts are written and final loss is finite.
  * ``test_trainer_resume`` -- resume from ``last.pt`` advances ``global_step``.
  * ``test_trainer_metrics_schema`` -- ``metrics.jsonl`` rows carry the
    keys the SPEC §7.3 schema requires.
  * ``test_summary_schema`` -- ``summary.json`` contains the documented keys.

All run on CPU with synthetic random-byte data (no HF download).
"""

from __future__ import annotations

import json

import torch
from torch.utils.data import DataLoader

from ingot.models.build import build_model
from ingot.training.trainer import Trainer
from ingot.utils.config import load_config
from tests.utils import scale_down_for_test


def _make_synthetic_dl(cfg, n_blocks: int = 8) -> DataLoader:
    """Build a DataLoader from random byte data; mirrors tinystories shape."""
    u = torch.randint(0, 256, (n_blocks, cfg.data.seq_len_bytes))
    return DataLoader(
        [u[i] for i in range(n_blocks)],
        batch_size=cfg.data.batch_size,
        shuffle=False,
    )


def test_trainer_smoke_b0(tmp_path) -> None:
    cfg = load_config("configs/byte_b0.yaml")
    cfg = scale_down_for_test(cfg)
    cfg.train.max_steps = 8
    cfg.eval.every_steps = 4
    cfg.eval.val_batches = 2
    cfg.output_root = str(tmp_path)

    model = build_model(cfg)
    train_dl = _make_synthetic_dl(cfg, n_blocks=16)
    val_dl = _make_synthetic_dl(cfg, n_blocks=4)

    trainer = Trainer(cfg, model, train_dl, val_dl, device=torch.device("cpu"))
    summary = trainer.fit()

    # Artefacts (SPEC §7.3).
    assert (trainer.run_dir / "config.yaml").exists()
    assert (trainer.run_dir / "metrics.jsonl").exists()
    assert (trainer.run_dir / "summary.json").exists()
    assert (trainer.run_dir / "checkpoints" / "last.pt").exists()

    # Sanity: no NaN.
    assert summary["final_val_bpb"] == summary["final_val_bpb"]
    assert summary["final_step"] == 8

    # Metrics file has at least one eval row with the expected keys.
    with open(trainer.run_dir / "metrics.jsonl") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    assert len(rows) >= 1
    assert "val_bpb" in rows[0]
    assert "flops" in rows[0]


def test_trainer_resume(tmp_path) -> None:
    cfg = load_config("configs/byte_b0.yaml")
    cfg = scale_down_for_test(cfg)
    cfg.train.max_steps = 4
    cfg.eval.every_steps = 2
    cfg.eval.val_batches = 1
    cfg.output_root = str(tmp_path)

    model = build_model(cfg)
    train_dl = _make_synthetic_dl(cfg, n_blocks=8)
    val_dl = _make_synthetic_dl(cfg, n_blocks=2)

    trainer = Trainer(cfg, model, train_dl, val_dl, device=torch.device("cpu"))
    trainer.fit()
    ckpt_path = trainer.run_dir / "checkpoints" / "last.pt"
    assert ckpt_path.exists()

    # Resume in a fresh trainer reusing the same run_dir.
    cfg2 = load_config("configs/byte_b0.yaml")
    cfg2 = scale_down_for_test(cfg2)
    cfg2.train.max_steps = 6  # advance two more steps post-resume
    cfg2.eval.every_steps = 2
    cfg2.eval.val_batches = 1
    cfg2.output_root = str(tmp_path)

    model2 = build_model(cfg2)
    trainer2 = Trainer(
        cfg2, model2, train_dl, val_dl,
        run_dir=trainer.run_dir, device=torch.device("cpu"),
    )
    trainer2.load_checkpoint(ckpt_path)
    assert trainer2.global_step == 4
    summary2 = trainer2.fit()
    assert summary2["final_step"] == 6


def test_trainer_metrics_schema(tmp_path) -> None:
    cfg = load_config("configs/byte_b0.yaml")
    cfg = scale_down_for_test(cfg)
    cfg.train.max_steps = 4
    cfg.eval.every_steps = 2
    cfg.eval.val_batches = 1
    cfg.output_root = str(tmp_path)

    model = build_model(cfg)
    train_dl = _make_synthetic_dl(cfg, n_blocks=8)
    val_dl = _make_synthetic_dl(cfg, n_blocks=2)

    trainer = Trainer(cfg, model, train_dl, val_dl, device=torch.device("cpu"))
    trainer.fit()

    with open(trainer.run_dir / "metrics.jsonl") as fh:
        first = json.loads(fh.readline())
    expected_keys = {"step", "bytes", "flops", "train_loss", "lr", "val_bpb"}
    assert expected_keys.issubset(first.keys()), (
        f"metrics.jsonl row missing keys: "
        f"{expected_keys - set(first.keys())}; got {sorted(first.keys())}"
    )


def test_summary_schema(tmp_path) -> None:
    cfg = load_config("configs/byte_b0.yaml")
    cfg = scale_down_for_test(cfg)
    cfg.train.max_steps = 4
    cfg.eval.every_steps = 4
    cfg.eval.val_batches = 1
    cfg.output_root = str(tmp_path)

    model = build_model(cfg)
    train_dl = _make_synthetic_dl(cfg, n_blocks=4)
    val_dl = _make_synthetic_dl(cfg, n_blocks=2)

    trainer = Trainer(cfg, model, train_dl, val_dl, device=torch.device("cpu"))
    summary = trainer.fit()

    expected = {
        "run_id",
        "final_step",
        "final_val_bpb",
        "best_val_bpb",
        "cum_bytes",
        "cum_flops",
        "wall_seconds",
        "param_count",
        "device",
        "precision_used",
    }
    assert expected.issubset(summary.keys()), (
        f"summary missing keys: {expected - set(summary.keys())}"
    )
    # Independent re-read to make sure summary.json matches the returned dict.
    with open(trainer.run_dir / "summary.json") as fh:
        on_disk = json.load(fh)
    assert expected.issubset(on_disk.keys())
