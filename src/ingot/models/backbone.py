"""IngotBackbone — composes the 6 atomic modules into the SPEC §5.1 graph.

Module graph (axis-parameterised, SPEC §5.1)::

    u (bytes, length U)
        |
        v
    ElementEmbedder E [embed.kind]   ->  h_0 ∈ (B, T_0, D)     # T_0 = U
        |        cache h_0 for upsampler residual (SPEC §5.3)
        v
    for s in 0..n_stages-1:
        for ℓ in 0..n_layers-1:
            h_s ← StageOp [layer_op] (h_s)
        if s < n_stages-1:
            h_{s+1} ← Compressor[s] (h_s)
        |
        v
    Upsampler U(h_{S-1}, h_0)        ->  g ∈ (B, T_0, D)
        |
        v
    PresentHead                      ->  logits ∈ (B, T_0, V)

Atomic modules (frozen) and their roles:
    - ``ElementEmbedder``     (embedder.py)    — the E axis lookup / mini-txf.
    - ``FullAttnBlock``       (stage_op.py)    — F-axis OFF: standard pre-norm block.
    - ``FractalCell``         (fractal_cell.py)— F-axis ON: shared-weight cell.
    - ``WindowedFractalApply``(fractal_cell.py)— sliding-window cell applicator.
    - ``Compressor``          (compress.py)    — C axis: xattn / merge / pool_prefix.
    - ``Upsampler``           (upsampler.py)   — coarse→fine remix with U1 causality.
    - ``PresentHead``         (head.py)        — D → vocab, optional weight tying.

Conventions enforced here (matter for tests / param sharing):
    - F axis ON: exactly ONE ``FractalCell`` instance is constructed; the
      ``WindowedFractalApply`` wrapper (with the per-(stage, layer) γ table)
      drives application across stages/layers/windows. SPEC §3.2.2.
    - F axis OFF: ``n_stages × n_layers`` distinct ``FullAttnBlock``s. SPEC §3.2.1.
    - Effective ``n_stages``: if ``compress.enabled is False``, the SPEC §13
      invariant forces ``n_stages = 1``. We re-enforce that here so the
      backbone is robust to caller mutation of the cfg (tests do this).
    - ``Upsampler.set_lengths`` is called lazily on the first forward (or any
      forward whose ``U`` differs from the cached one). This lets the same
      backbone instance handle multiple sequence lengths without explicit
      reconfiguration.
    - n_stages == 1 (no compression): the upsampler's identity path returns
      its 2nd argument (``h_fine``). To get the post-stage hidden (which is
      what we want), we pass ``(h_post, h_post)``. For ``n_stages >= 2`` we
      pass ``(h_post, h_0)`` per the SPEC §5.3 fine residual.
"""

from __future__ import annotations

import torch
from torch import nn

from ingot.models.compress import Compressor
from ingot.models.embedder import ElementEmbedder
from ingot.models.fractal_cell import FractalCell, WindowedFractalApply
from ingot.models.head import PresentHead
from ingot.models.stage_op import FullAttnBlock
from ingot.models.upsampler import Upsampler
from ingot.utils.config import RunConfig

# Vocabulary size (SPEC §6.1: 256 bytes + bos/eos/pad).
_VOCAB_SIZE: int = 259


class IngotBackbone(nn.Module):
    """Composed byte-level backbone (SPEC §5).

    Args:
        cfg: Fully-resolved ``RunConfig`` (post ``validate``). The backbone
            re-derives the compression-gated effective ``n_stages`` so that
            mutating ``cfg.compress.n_stages`` post-validate without flipping
            ``compress.enabled`` is safe.

    Forward:
        ``forward(u: (B, U) long) -> logits: (B, U, V)`` where ``V = 259``.
    """

    def __init__(self, cfg: RunConfig) -> None:
        super().__init__()
        self.cfg = cfg

        d_model = cfg.backbone.d_model
        n_layers = cfg.backbone.n_layers
        # Re-enforce the SPEC §13 invariant (compress.enabled=False ⇒ n_stages=1)
        # locally; do not re-validate (avoids spurious UserWarnings on test mutation).
        n_stages: int = cfg.compress.n_stages if cfg.compress.enabled else 1
        self.n_stages = n_stages
        self.n_layers = n_layers
        self._vocab_size = _VOCAB_SIZE

        # ---- Embedder E (always built) -------------------------------------
        self.embedder = ElementEmbedder(cfg.embed, d_model=d_model, vocab_size=_VOCAB_SIZE)

        # ---- Stage ops (F axis dispatch) -----------------------------------
        layer_op = cfg.backbone.layer_op
        self._layer_op = layer_op
        if layer_op == "full_attn":
            # n_stages × n_layers distinct blocks.
            self.stage_ops = nn.ModuleList(
                [
                    FullAttnBlock(
                        d_model=d_model,
                        n_heads=cfg.backbone.n_heads,
                        mlp_ratio=cfg.backbone.mlp_ratio,
                        dropout=cfg.backbone.dropout,
                    )
                    for _ in range(n_stages * n_layers)
                ]
            )
            self.fractal_apply = None
        elif layer_op == "fractal_cell":
            # Exactly ONE shared cell + ONE wrapper that holds the γ table.
            cell = FractalCell(
                d_model=d_model,
                n_heads=cfg.backbone.n_heads,
                mlp_ratio=cfg.backbone.mlp_ratio,
                d_cell_stack=cfg.fractal.d_cell_stack,
                M=cfg.fractal.cell_M,
                dropout=cfg.backbone.dropout,
            )
            self.fractal_apply = WindowedFractalApply(
                cell,
                M=cfg.fractal.cell_M,
                S_stride=cfg.fractal.cell_stride,
                n_layers=n_layers,
                n_stages=n_stages,
                depth_cond=cfg.fractal.depth_cond,
                pad_last=cfg.fractal.pad_last,
            )
            # Empty stage_ops — single cell lives inside fractal_apply.
            self.stage_ops = nn.ModuleList()
        else:
            raise ValueError(f"unknown backbone.layer_op: {layer_op!r}")

        # ---- Compressors (C axis) ------------------------------------------
        if n_stages > 1:
            self.compressors = nn.ModuleList(
                [
                    Compressor.from_config(cfg.compress, d_model=d_model)
                    for _ in range(n_stages - 1)
                ]
            )
        else:
            self.compressors = nn.ModuleList()

        # ---- Upsampler -----------------------------------------------------
        # Upsampler reads compressors' receptive_field_map; we hand them in
        # as a plain Python list (Upsampler stores them as a non-registered
        # list to avoid double parameter ownership; their nn.Module home is
        # the backbone's ModuleList above).
        self.upsampler = Upsampler(
            cfg.upsample,
            cfg.embed,
            d_model=d_model,
            compressors=list(self.compressors),
            n_stages=n_stages,
        )

        # ---- Head (D → vocab; optional weight tying) -----------------------
        self.head = PresentHead(
            cfg.head,
            d_model=d_model,
            vocab_size=_VOCAB_SIZE,
            embedder=self.embedder if cfg.head.tie_weights else None,
            upsample_mode=cfg.upsample.mode,
            embed_kind=cfg.embed.kind,
        )

        # Lazy upsampler set_lengths cache: (T_0, T_coarse) — keyed on T_0
        # because T_coarse is a deterministic function of T_0 + the compressors.
        self._cached_lengths_T0: int | None = None

    # ------------------------------------------------------------------
    # Public properties.
    # ------------------------------------------------------------------

    @property
    def vocab_size(self) -> int:
        """Byte-level vocab size (256 + bos/eos/pad = 259)."""
        return self._vocab_size

    def num_parameters(self) -> int:
        """Total trainable parameter count (excludes frozen / requires_grad=False)."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    # ------------------------------------------------------------------
    # Internal helpers.
    # ------------------------------------------------------------------

    def _ensure_upsampler_lengths(self, T_0: int) -> None:
        """Lazily call ``upsampler.set_lengths(T_0, T_coarse)`` once per ``T_0``.

        ``T_coarse`` is derived by walking the compressor chain via each
        compressor's ``receptive_field_map``. For ``n_stages == 1`` this is
        ``T_coarse = T_0`` and the upsampler is an identity pass-through.
        """
        if self._cached_lengths_T0 == T_0:
            return

        if self.n_stages == 1:
            self.upsampler.set_lengths(T_0=T_0, T_coarse=T_0)
            self._cached_lengths_T0 = T_0
            return

        # Walk compressor chain to derive T_coarse.
        T_per_stage: list[int] = [T_0]
        for c in self.compressors:
            T_per_stage.append(len(c.receptive_field_map(T_per_stage[-1])))
        T_coarse = T_per_stage[-1]
        self.upsampler.set_lengths(T_0=T_0, T_coarse=T_coarse)
        self._cached_lengths_T0 = T_0

    def _apply_stage(self, h: torch.Tensor, stage_idx: int) -> torch.Tensor:
        """Apply ``n_layers`` stage ops at ``stage_idx`` over ``h``.

        Dispatches on ``self._layer_op``: distinct full-attn blocks per layer,
        or repeated applications of the shared fractal-cell wrapper with
        ``(stage_idx, layer_idx)`` selecting the correct γ.
        """
        if self._layer_op == "full_attn":
            base = stage_idx * self.n_layers
            for layer_idx in range(self.n_layers):
                h = self.stage_ops[base + layer_idx](h)
            return h
        # fractal_cell
        assert self.fractal_apply is not None
        for layer_idx in range(self.n_layers):
            h = self.fractal_apply(h, stage_idx=stage_idx, layer_idx=layer_idx)
        return h

    # ------------------------------------------------------------------
    # Forward.
    # ------------------------------------------------------------------

    def forward(self, u: torch.LongTensor) -> torch.Tensor:
        """Map byte ids ``u: (B, U)`` to logits ``(B, U, V)`` (SPEC §5.1).

        Args:
            u: ``(B, U)`` long tensor of byte ids in ``[0, vocab_size)``.

        Returns:
            ``(B, U, vocab_size)`` float tensor of byte logits.
        """
        if u.dim() != 2:
            raise ValueError(f"expected (B, U) input; got shape {tuple(u.shape)}")
        T_0 = u.shape[1]

        # 1. Embed: u -> h_0 ∈ (B, T_0, D). Cache h_0 for the upsampler residual.
        h_0 = self.embedder(u)

        # 2. Lazy upsampler shape config (single call per distinct T_0).
        self._ensure_upsampler_lengths(T_0)

        # 3. Stage stack with inter-stage compression.
        h = h_0
        for s in range(self.n_stages):
            h = self._apply_stage(h, stage_idx=s)
            if s < self.n_stages - 1:
                h = self.compressors[s](h)

        # 4. Upsample. n_stages == 1: pass (h_post, h_post) so the upsampler's
        # identity path returns the post-stage hidden (NOT the raw E output).
        # n_stages >= 2: standard SPEC §5.3 (coarse, fine residual) signature.
        g = self.upsampler(h, h) if self.n_stages == 1 else self.upsampler(h, h_0)

        # 5. Project to byte logits.
        return self.head(g)
