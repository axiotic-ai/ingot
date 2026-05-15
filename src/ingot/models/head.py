"""PresentHead: per-byte hidden states -> byte logits (SPEC §3.5).

`PresentHead : (B, T_0, D) -> (B, T_0, V)` is a linear `D -> |V_byte|`. Two modes:

    * Default (`head_cfg.tie_weights = False`): standard `nn.Linear(D, V, bias=False)`.
    * Tied (`head_cfg.tie_weights = True`): the head's projection weight is the *same*
      `nn.Parameter` as the per-byte embedder's lookup table (an `nn.Embedding(V, D)`
      whose `.weight` has shape `(V, D)` — exactly what the LM head needs). Sharing
      the weight halves the parameter count of the byte input/output and ties the
      input/output token geometries.

The compatibility constraints for tying (asserted in `__init__`) match SPEC §3.5:

    * `embed_kind == "per_byte"` — only this case keeps an `nn.Embedding(V, D)`
      whose weight matrix is shape-compatible with the LM head's projection.
    * `upsample_mode == "broadcast_linear"` — the only upsampler that keeps `g`
      in the embedder's geometry. The MLP upsampler post-processes `g` and breaks
      the tying symmetry, so SPEC §3.5 forbids it.
    * `embedder is not None` — there must be a table to share.

Embedder discovery: the embedder module's per-byte lookup attribute is not
contractually named (the spec says `byte_table`, but `ElementEmbedder` happens to
call it `byte_emb`). Rather than depend on the attribute name, we walk
`embedder.modules()` and pick the first `nn.Embedding` whose `num_embeddings`
matches `vocab_size` and whose `embedding_dim` matches `d_model`. This makes the
head robust to naming choices in the embedder file (which we are not allowed to
modify).
"""

from __future__ import annotations

import torch
from torch import nn

from ingot.models.embedder import ElementEmbedder
from ingot.utils.config import HeadConfig


class PresentHead(nn.Module):
    """Maps per-byte hidden states to byte logits.

    Output logits shape: ``(B, T_0, vocab_size)``.

    Args:
        head_cfg: Head configuration; `tie_weights` selects untied vs. tied mode.
        d_model: Backbone hidden width `D`.
        vocab_size: Byte-level vocabulary size (256 + specials). Default 259.
        embedder: The model's `ElementEmbedder`. Required iff `tie_weights=True`;
            its per-byte lookup table is shared with the head.
        upsample_mode: One of `{"broadcast_linear", "mlp", "broadcast_only"}`.
            Tying is only valid with `"broadcast_linear"`.
        embed_kind: One of `{"per_byte", "element_txf", "element_txf_window"}`.
            Tying is only valid with `"per_byte"`.

    Raises:
        ValueError: If `tie_weights=True` and any of the three compatibility
            assertions fail (wrong `embed_kind`, wrong `upsample_mode`, missing
            embedder, or no shape-compatible `nn.Embedding` discovered).
    """

    def __init__(
        self,
        head_cfg: HeadConfig,
        *,
        d_model: int,
        vocab_size: int = 259,
        embedder: ElementEmbedder | None = None,
        upsample_mode: str = "broadcast_linear",
        embed_kind: str = "per_byte",
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.tie_weights = head_cfg.tie_weights

        if not self.tie_weights:
            # Untied path: standard LM head.
            self.proj = nn.Linear(d_model, vocab_size, bias=False)
            return

        # Tied path: assert compatibility (SPEC §3.5) ------------------------
        if embed_kind != "per_byte":
            raise ValueError(
                "head.tie_weights=True requires embed.kind='per_byte' "
                f"(SPEC §3.5); got embed_kind={embed_kind!r}."
            )
        if upsample_mode != "broadcast_linear":
            raise ValueError(
                "head.tie_weights=True requires upsample.mode='broadcast_linear' "
                f"(SPEC §3.5); got upsample_mode={upsample_mode!r}."
            )
        if embedder is None:
            raise ValueError(
                "head.tie_weights=True requires a non-None embedder to share "
                "weights with."
            )

        # Discover the per-byte lookup table inside `embedder`. We don't rely
        # on the attribute name (the spec calls it `byte_table`; the current
        # `ElementEmbedder` calls it `byte_emb`). Instead, scan submodules for
        # the unique `nn.Embedding` whose shape matches `(vocab_size, d_model)`.
        byte_table: nn.Embedding | None = None
        for module in embedder.modules():
            if (
                isinstance(module, nn.Embedding)
                and module.num_embeddings == vocab_size
                and module.embedding_dim == d_model
            ):
                byte_table = module
                break
        if byte_table is None:
            raise ValueError(
                "head.tie_weights=True: could not locate an nn.Embedding with "
                f"num_embeddings={vocab_size} and embedding_dim={d_model} inside "
                f"the supplied embedder ({type(embedder).__name__}). The "
                "per_byte embedder is expected to expose such a table."
            )

        # Share the *parameter*: the head's `weight` IS the embedder's lookup
        # weight. Pointer equality (`self.weight is byte_table.weight`) is
        # required by the spec; using `nn.functional.linear(g, self.weight)`
        # in `forward` then performs the LM projection.
        self._tied_table: nn.Embedding = byte_table  # kept for traceability only
        self.weight: nn.Parameter = byte_table.weight

    def forward(self, g: torch.Tensor) -> torch.Tensor:
        """Project fine hidden states to byte logits.

        Args:
            g: Tensor of shape `(B, T_0, D)`.

        Returns:
            Tensor of shape `(B, T_0, V)` with byte logits.
        """
        if self.tie_weights:
            # `self.weight` has shape (V, D); functional.linear computes
            # `g @ weight.T` which yields (..., V). No bias (consistent with
            # the untied path).
            return torch.nn.functional.linear(g, self.weight)
        return self.proj(g)
