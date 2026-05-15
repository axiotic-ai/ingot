"""Training loop. Mirrors ``chronos.training.trainer.Trainer`` structurally.

Diverges from chronos only in:
  * Loss = pad-masked byte CE (``ingot.training.loss.byte_ce_with_pad_mask``)
    rather than chronos's triad objective.
  * Eval metric = ``val_bpb`` in bits (``ingot.eval.bpb.evaluate_bpb``)
    rather than ``val/L_present`` in nats.
  * FLOP counter is ``ingot.training.flop_counter.flops_forward(cfg, U)``,
    which returns a per-component :class:`FlopBreakdown`.

Run-dir layout (SPEC §7.3) -- identical to chronos::

    <output_root>/<run_id>/
        config.yaml             # fully resolved RunConfig
        metrics.jsonl           # one record per eval
        summary.json            # final + best
        checkpoints/last.pt
        checkpoints/best.pt
"""

from __future__ import annotations

import contextlib
import json
import time
from pathlib import Path

import torch
from chronos.utils import JSONLLogger, get_console, seed_everything
from torch.utils.data import DataLoader

from ingot.eval.bpb import evaluate_bpb
from ingot.models.backbone import IngotBackbone
from ingot.training.flop_counter import flops_forward
from ingot.training.loss import byte_ce_with_pad_mask, shift_for_ntp
from ingot.training.optim import cosine_lr, make_optimizer
from ingot.utils.config import RunConfig, dump_config, run_id


def _pick_device(preferred: str | None = None) -> torch.device:
    """Best available torch device. Order: explicit > cuda > mps > cpu."""
    if preferred is not None and preferred != "auto":
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class Trainer:
    """Single-process trainer for the Ingot byte-level backbone.

    Use::

        cfg = load_config("configs/byte_b0.yaml")
        model = build_model(cfg)
        train_dl, val_dl = make_dataloaders(...)
        t = Trainer(cfg, model, train_dl, val_dl)
        summary = t.fit()

    State lives in ``self.run_dir``; calling :meth:`load_checkpoint` before
    :meth:`fit` resumes from a saved step (the ``run_dir`` is reused so
    ``metrics.jsonl`` is appended in place).

    Args:
        cfg: A validated :class:`RunConfig`.
        model: An :class:`IngotBackbone` (typically from
            :func:`ingot.models.build.build_model`).
        train_dl: Train DataLoader yielding ``(B, T)`` long byte tensors.
        val_dl: Val DataLoader yielding ``(B, T)`` long byte tensors.
        run_dir: Optional explicit run directory (overrides
            ``<output_root>/<run_id>`` resolution). Used for resume.
        device: Optional explicit device; auto-detected otherwise.
    """

    def __init__(
        self,
        cfg: RunConfig,
        model: IngotBackbone,
        train_dl: DataLoader,
        val_dl: DataLoader,
        *,
        run_dir: Path | None = None,
        device: torch.device | None = None,
    ) -> None:
        self.cfg = cfg
        self.model = model
        self.train_dl = train_dl
        self.val_dl = val_dl

        # ---- Run dir + resolved-config dump --------------------------------
        if run_dir is None:
            self.run_id = run_id(cfg)
            self.run_dir = Path(cfg.output_root) / self.run_id
        else:
            self.run_dir = Path(run_dir)
            self.run_id = self.run_dir.name
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "checkpoints").mkdir(exist_ok=True)
        dump_config(cfg, self.run_dir / "config.yaml")

        # ---- Device --------------------------------------------------------
        self.device = device if device is not None else _pick_device()
        self.model.to(self.device)

        # ---- Optimiser -----------------------------------------------------
        self.optim = make_optimizer(
            self.model.parameters(),
            lr=cfg.train.lr,
            weight_decay=cfg.train.weight_decay,
            betas=(cfg.train.beta1, cfg.train.beta2),
        )

        # ---- Logger + console ---------------------------------------------
        self.logger = JSONLLogger(self.run_dir / "metrics.jsonl")
        self.console = get_console()

        # ---- Mixed precision ----------------------------------------------
        self._setup_amp()

        # ---- FLOP accounting (forward breakdown × 3 for fwd + 2× bwd) -----
        self.flop_breakdown = flops_forward(cfg, U=cfg.data.seq_len_bytes)
        # Per-optim-step flops: forward × 3 × batch × accum.
        self.flops_per_optim_step = (
            self.flop_breakdown.total_forward
            * 3.0
            * cfg.data.batch_size
            * cfg.train.accum_steps
        )

        # ---- Mutable state -------------------------------------------------
        self.global_step: int = 0
        self.cum_bytes: int = 0
        self.cum_flops: float = 0.0
        self.best_val_bpb: float = float("inf")
        self._t_start: float | None = None

    # ------------------------------------------------------------------
    # Setup helpers.
    # ------------------------------------------------------------------

    def _setup_amp(self) -> None:
        """Resolve ``cfg.train.precision`` into ``(amp_dtype, amp_enabled)``."""
        precision = self.cfg.train.precision
        if precision == "fp32":
            self.amp_dtype = torch.float32
            self.amp_enabled = False
            return
        if precision == "bf16":
            # bf16 only on CUDA reliably; CPU/MPS fall back to fp32.
            self.amp_dtype = torch.bfloat16
            self.amp_enabled = self.device.type == "cuda"
            return
        # auto
        if self.device.type == "cuda":
            self.amp_dtype = torch.bfloat16
            self.amp_enabled = True
        else:
            self.amp_dtype = torch.float32
            self.amp_enabled = False

    def _autocast_ctx(self):
        """Return an autocast context (or a null context if AMP disabled)."""
        if self.amp_enabled:
            return torch.autocast(device_type=self.device.type, dtype=self.amp_dtype)
        return contextlib.nullcontext()

    # ------------------------------------------------------------------
    # Step primitives.
    # ------------------------------------------------------------------

    def _train_step(self, batch: torch.Tensor) -> dict[str, float]:
        """Forward + backward on one batch. Caller does the optim step."""
        self.model.train()
        u = batch.to(self.device, non_blocking=True)
        inp, tgt = shift_for_ntp(u)
        with self._autocast_ctx():
            logits = self.model(inp)
            loss = byte_ce_with_pad_mask(logits, tgt) / max(
                1, self.cfg.train.accum_steps
            )
        loss.backward()
        return {"loss": float(loss.item()) * max(1, self.cfg.train.accum_steps)}

    def _optim_step(self) -> float:
        """Apply a single optim step: schedule LR, clip grads, step, zero."""
        lr_now = cosine_lr(
            self.global_step,
            max_steps=self.cfg.train.max_steps,
            lr=self.cfg.train.lr,
            warmup_frac=self.cfg.train.warmup_frac,
        )
        for pg in self.optim.param_groups:
            pg["lr"] = lr_now
        torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), self.cfg.train.grad_clip
        )
        self.optim.step()
        self.optim.zero_grad(set_to_none=True)
        return lr_now

    def _evaluate(self) -> dict[str, float]:
        """Compute ``val_bpb`` over ``cfg.eval.val_batches`` batches."""
        return evaluate_bpb(
            self.model,
            self.val_dl,
            self.device,
            max_batches=self.cfg.eval.val_batches,
        )

    # ------------------------------------------------------------------
    # Main loop.
    # ------------------------------------------------------------------

    def fit(self) -> dict:
        """Run the training loop until ``cfg.train.max_steps`` and return summary.

        Side effects:
          * Appends one JSONL record to ``metrics.jsonl`` per eval (cadence
            = ``cfg.eval.every_steps``).
          * Writes ``checkpoints/best.pt`` whenever val_bpb improves.
          * Writes ``checkpoints/last.pt`` and ``summary.json`` at exit.

        Returns:
            A dict with ``run_id``, ``final_step``, ``final_val_bpb``,
            ``best_val_bpb``, ``cum_bytes``, ``cum_flops``, ``wall_seconds``,
            ``param_count``, ``device``, ``precision_used``.
        """
        seed_everything(self.cfg.seed)
        self._t_start = time.time()
        self.console.print(
            f"[bold cyan]Ingot[/] starting run {self.run_id} on "
            f"{self.device.type} (dtype={self.amp_dtype}, "
            f"max_steps={self.cfg.train.max_steps})"
        )
        self.console.print(
            f"  params: {sum(p.numel() for p in self.model.parameters()):_} | "
            f"flops/step: {self.flops_per_optim_step:.2e}"
        )

        train_iter = iter(self.train_dl)

        while self.global_step < self.cfg.train.max_steps:
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = iter(self.train_dl)
                batch = next(train_iter)

            report = self._train_step(batch)
            lr_now: float | None = None

            if (self.global_step + 1) % max(1, self.cfg.train.accum_steps) == 0:
                lr_now = self._optim_step()
                self.cum_bytes += (
                    self.cfg.data.batch_size
                    * self.cfg.data.seq_len_bytes
                    * max(1, self.cfg.train.accum_steps)
                )
                self.cum_flops += self.flops_per_optim_step

                if (self.global_step + 1) % max(1, self.cfg.eval.every_steps) == 0:
                    self._do_eval(lr_now=lr_now, train_loss=report["loss"])

            self.global_step += 1

        # Final eval + save.
        final = self._evaluate()
        self._save_checkpoint("last.pt")
        wall = time.time() - self._t_start
        summary = {
            "run_id": self.run_id,
            "final_step": self.global_step,
            "final_val_bpb": float(final["val_bpb"]),
            "best_val_bpb": float(self.best_val_bpb),
            "cum_bytes": int(self.cum_bytes),
            "cum_flops": float(self.cum_flops),
            "wall_seconds": float(wall),
            "param_count": int(sum(p.numel() for p in self.model.parameters())),
            "device": str(self.device),
            "precision_used": str(self.amp_dtype),
        }
        with (self.run_dir / "summary.json").open("w") as fh:
            json.dump(summary, fh, indent=2, sort_keys=True)
        self.logger.close()
        self.console.print(
            f"[bold green]done[/] {self.run_id}: "
            f"final_val_bpb={summary['final_val_bpb']:.4f} "
            f"best_val_bpb={summary['best_val_bpb']:.4f} "
            f"({wall:.1f}s)"
        )
        return summary

    # ------------------------------------------------------------------
    # Eval helper (split for clarity).
    # ------------------------------------------------------------------

    def _do_eval(self, *, lr_now: float, train_loss: float) -> None:
        """Run eval, write a JSONL row, update ``best_val_bpb`` + checkpoint."""
        metrics = self._evaluate()
        record = {
            "step": self.global_step + 1,
            "bytes": int(self.cum_bytes),
            "flops": float(self.cum_flops),
            "train_loss": float(train_loss),
            "lr": float(lr_now),
            "wall_seconds": float(time.time() - (self._t_start or time.time())),
            **{k: float(v) if isinstance(v, (int, float)) else v
               for k, v in metrics.items()},
        }
        self.logger.log(record)
        if metrics["val_bpb"] == metrics["val_bpb"] and metrics["val_bpb"] < self.best_val_bpb:
            # Guard against NaN (NaN != NaN).
            self.best_val_bpb = float(metrics["val_bpb"])
            self._save_checkpoint("best.pt")
        self.console.print(
            f"  [eval] step={self.global_step + 1}/{self.cfg.train.max_steps} "
            f"loss={train_loss:.4f}  val_bpb={metrics['val_bpb']:.4f}  "
            f"flops={self.cum_flops:.2e}"
        )

    # ------------------------------------------------------------------
    # Checkpointing.
    # ------------------------------------------------------------------

    def _save_checkpoint(self, name: str) -> None:
        """Persist trainer state to ``checkpoints/<name>``."""
        ckpt = {
            "global_step": self.global_step,
            "cum_bytes": self.cum_bytes,
            "cum_flops": self.cum_flops,
            "best_val_bpb": self.best_val_bpb,
            "model": self.model.state_dict(),
            "optim": self.optim.state_dict(),
        }
        torch.save(ckpt, self.run_dir / "checkpoints" / name)

    def load_checkpoint(self, path: Path | str) -> None:
        """Restore trainer state from a checkpoint produced by :meth:`_save_checkpoint`."""
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.global_step = int(ckpt["global_step"])
        self.cum_bytes = int(ckpt["cum_bytes"])
        self.cum_flops = float(ckpt["cum_flops"])
        self.best_val_bpb = float(ckpt["best_val_bpb"])
        self.model.load_state_dict(ckpt["model"])
        self.optim.load_state_dict(ckpt["optim"])
