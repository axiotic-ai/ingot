"""Evaluate a trained ingot checkpoint (val_bpb + optional LLM-judge + samples).

Mirrors ``chronos/scripts/eval.py`` but specialised to byte-level NTP: the
primary metric is ``val_bpb`` from :func:`ingot.eval.bpb.evaluate_bpb`. The
LLM-judge path is **lazy-imported** (gated by ``--judge``) and falls back
gracefully when the chronos coherence harness isn't installed.

Usage::

    uv run python scripts/eval.py experiments/runs/<run_id>/
    uv run python scripts/eval.py experiments/runs/<run_id>/ --judge
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import fire
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ingot.data.bytes.tinystories import (  # noqa: E402
    BOS_ID,
    EOS_ID,
    TinyStoriesByteSpec,
    make_dataloaders,
)
from ingot.eval.bpb import evaluate_bpb  # noqa: E402
from ingot.models.build import build_model  # noqa: E402
from ingot.utils.config import RunConfig, load_config  # noqa: E402


def _pick_device() -> torch.device:
    """Best available torch device. Order: cuda > mps > cpu."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def _generate_samples(
    model: torch.nn.Module,
    cfg: RunConfig,
    device: torch.device,
    *,
    n: int = 50,
    max_bytes: int = 200,
) -> list[str]:
    """Greedy-decode ``n`` short completions, each starting from ``<bos>``.

    Args:
        model: An ingot backbone whose ``forward(u) -> (B, T, V)`` returns
            logits over the byte vocab.
        cfg: The run config (only ``cfg.data.seq_len_bytes`` is consulted as a
            soft cap on context length).
        device: Where the model lives.
        n: Number of samples to draw.
        max_bytes: Hard cap on per-sample generation length.

    Returns:
        List of UTF-8 decoded strings (replacement-char on invalid bytes).
    """
    samples: list[str] = []
    for _ in range(n):
        tokens = torch.tensor([[BOS_ID]], dtype=torch.long, device=device)
        for _ in range(max_bytes):
            logits = model(tokens)
            next_byte = logits[:, -1, :].argmax(dim=-1)
            if int(next_byte.item()) == EOS_ID:
                break
            tokens = torch.cat([tokens, next_byte.unsqueeze(0)], dim=1)
        ids = [int(b) for b in tokens[0].cpu().numpy()[1:] if int(b) < 256]
        samples.append(bytes(ids).decode("utf-8", errors="replace"))
    return samples


def main(
    run_dir: str,
    judge: bool = False,
    n_judge_samples: int = 50,
) -> dict:
    """Re-evaluate a finished ingot run (``val_bpb`` + optional LLM-judge).

    Args:
        run_dir: Path to a completed run directory containing ``config.yaml``
            and ``checkpoints/best.pt``.
        judge: If True, generate ``n_judge_samples`` greedy completions and
            score them through ``chronos.eval.coherence.score_samples``. Lazy
            import; missing dependency reports under ``judge_error`` instead
            of raising.
        n_judge_samples: Number of samples for the judge pass.

    Returns:
        Metrics dict (printed as JSON to stdout).
    """
    rd = Path(run_dir)
    cfg = load_config(rd / "config.yaml")

    spec = TinyStoriesByteSpec(seq_len_bytes=cfg.data.seq_len_bytes)
    _, val_dl = make_dataloaders(spec, batch_size=cfg.data.batch_size, num_workers=0)

    device = _pick_device()
    model = build_model(cfg).to(device)
    ckpt_path = rd / "checkpoints" / "best.pt"
    if not ckpt_path.exists():
        ckpt_path = rd / "checkpoints" / "last.pt"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()

    metrics = evaluate_bpb(
        model, val_dl, device, max_batches=cfg.eval.val_batches
    )

    if judge:
        try:
            from chronos.eval.coherence import score_samples

            samples = _generate_samples(
                model, cfg, device, n=n_judge_samples
            )
            judge_result = score_samples(
                samples, cache_path=rd / "judge_cache.json"
            )
            metrics["judge"] = (
                judge_result.__dict__
                if hasattr(judge_result, "__dict__")
                else judge_result
            )
        except ImportError:
            metrics["judge_error"] = (
                "chronos.eval.coherence not importable; install [judge] extra"
            )

    print(json.dumps(metrics, indent=2, default=str))
    return metrics


if __name__ == "__main__":
    fire.Fire(main)
