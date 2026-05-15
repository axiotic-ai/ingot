"""TinyStories — byte-level loader, packer, cache, DataLoader builder.

Mirrors the structure of ``chronos.data.text.tinystories``, but tokenises at
the byte level instead of GPT-2 BPE. Each raw UTF-8 byte maps to its own
vocab id; three specials extend the table:

- ``bos = 256``
- ``eos = 257``
- ``pad = 258``
- ``vocab_size = 259``

The on-disk dtype is ``uint16`` (the smallest unsigned integer dtype that
fits all 259 ids). Per-item ``__getitem__`` widens to ``int64`` LongTensor.

Stories are concatenated with ``<eos>`` between them, optionally prefixed with
a single ``<bos>`` at the start of the packed sequence, then sliced into
non-overlapping ``seq_len_bytes``-length blocks. The partial trailing block is
dropped (so packed blocks never contain ``<pad>``).

Splits are deterministic by md5 of the story text:
``int(md5(text).hexdigest(), 16) % 100 < int(val_frac * 100)`` → val.

Cached arrays live under ``<cache_dir>`` keyed by a short hash of
``(seq_len_bytes, val_frac, add_bos)``; a marker file gates re-runs.

See ``ingot/SPEC.md`` §6.1 for the dataset contract.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Vocab constants (SPEC §6.1)
# ---------------------------------------------------------------------------

BOS_ID: int = 256
EOS_ID: int = 257
PAD_ID: int = 258
VOCAB_SIZE: int = 259


# ---------------------------------------------------------------------------
# Spec dataclass
# ---------------------------------------------------------------------------


@dataclass
class TinyStoriesByteSpec:
    """Configuration for the byte-level TinyStories pipeline.

    Attributes:
        seq_len_bytes: Length of each packed block, in bytes.
        cache_dir: Directory holding the prepared ``.npy`` shards and marker.
        val_frac: Fraction of stories routed to the validation split via the
            md5-row-hash modulo-100 rule (``val_frac=0.01`` → ~1%).
        add_bos: If True, prepend a single ``bos=256`` byte to the packed
            sequence (not per story).
    """

    seq_len_bytes: int = 2048
    cache_dir: str = "experiments/data_cache/tinystories_bytes"
    val_frac: float = 0.01
    add_bos: bool = True


# ---------------------------------------------------------------------------
# Hashing / caching helpers
# ---------------------------------------------------------------------------


def _hash_spec(spec: TinyStoriesByteSpec) -> str:
    """Return a short stable hash over the preprocessing-relevant spec fields.

    ``cache_dir`` is excluded; only fields that influence the packed bytes
    (seq_len_bytes, val_frac, add_bos) participate.
    """
    payload = {
        "seq_len_bytes": spec.seq_len_bytes,
        "val_frac": spec.val_frac,
        "add_bos": spec.add_bos,
    }
    blob = repr(sorted(payload.items())).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:8]


def _cache_paths(spec: TinyStoriesByteSpec) -> dict[str, Path]:
    """Resolve and create the cache directory; return train/val/marker paths."""
    base = Path(spec.cache_dir)
    base.mkdir(parents=True, exist_ok=True)
    h = _hash_spec(spec)
    return {
        "train": base / f"train_T{spec.seq_len_bytes}_{h}.npy",
        "val": base / f"val_T{spec.seq_len_bytes}_{h}.npy",
        "marker": base / f"PREPARED_T{spec.seq_len_bytes}_{h}",
    }


def _split_decision(text: str, val_frac: float) -> bool:
    """Return True if ``text`` should land in the val split.

    Deterministic across machines / Python versions: hashes the UTF-8 bytes
    with md5 and tests ``hexdigest_int % 100 < val_frac * 100``.
    """
    digest = hashlib.md5(text.encode("utf-8")).hexdigest()
    return (int(digest, 16) % 100) < int(val_frac * 100)


# ---------------------------------------------------------------------------
# Packing
# ---------------------------------------------------------------------------


def _pack(buf: list[int] | np.ndarray, seq_len_bytes: int) -> np.ndarray:
    """Slice a flat byte buffer into non-overlapping seq_len blocks.

    The trailing partial block (if any) is dropped, so the output never
    contains ``<pad>``.

    Args:
        buf: Flat sequence of integer byte ids in ``[0, 259)``.
        seq_len_bytes: Block length.

    Returns:
        A ``uint16`` array of shape ``(n_blocks, seq_len_bytes)``. ``uint16``
        is the smallest unsigned dtype that fits all 259 ids (raw bytes plus
        bos/eos/pad).
    """
    arr = np.asarray(buf, dtype=np.uint16)
    n_blocks = arr.shape[0] // seq_len_bytes
    if n_blocks == 0:
        return np.zeros((0, seq_len_bytes), dtype=np.uint16)
    return arr[: n_blocks * seq_len_bytes].reshape(n_blocks, seq_len_bytes)


def _encode_buffer(
    stories: list[str] | None,
    *,
    add_bos: bool,
    iterator=None,
    total: int | None = None,
    desc: str = "encoding",
) -> np.ndarray:
    """Encode an iterable of stories into a flat uint8 byte buffer.

    Stories are joined with ``<eos>`` between each, with an optional ``<bos>``
    prepended to the start of the whole packed sequence (not per story).
    """
    chunks: list[np.ndarray] = []
    if add_bos:
        chunks.append(np.array([BOS_ID], dtype=np.uint16))

    src = iterator if iterator is not None else stories
    if src is None:
        raise ValueError("either stories or iterator must be provided")

    pbar = tqdm(src, total=total, desc=desc)
    for text in pbar:
        encoded = np.frombuffer(text.encode("utf-8"), dtype=np.uint8).astype(np.uint16)
        chunks.append(encoded)
        chunks.append(np.array([EOS_ID], dtype=np.uint16))

    if not chunks:
        return np.zeros((0,), dtype=np.uint16)
    return np.concatenate(chunks)


# ---------------------------------------------------------------------------
# Prepare (idempotent download + pack + cache)
# ---------------------------------------------------------------------------


def prepare_byte_arrays(spec: TinyStoriesByteSpec) -> dict[str, Path]:
    """Idempotently produce the cached byte-block shards for TinyStories.

    Pipeline:
        1. Download HF dataset ``roneneldan/TinyStories`` (split=train).
        2. Route each story to train/val by md5-row-hash mod 100.
        3. Encode each side as raw UTF-8 bytes joined by ``<eos>``;
           optionally prepend ``<bos>`` to each packed sequence.
        4. Slice into ``seq_len_bytes`` non-overlapping blocks (drop tail).
        5. Save ``uint8`` ``.npy`` shards plus a marker file.

    The cache is keyed by a short hash of
    ``(seq_len_bytes, val_frac, add_bos)``; if the marker file matches the
    current spec, cached results are reused.

    Returns:
        Mapping with keys ``train``, ``val``, ``marker`` to absolute paths.
    """
    paths = _cache_paths(spec)
    if paths["marker"].exists() and paths["train"].exists() and paths["val"].exists():
        return paths

    print(
        f"[ingot.data.bytes] preparing TinyStories @ "
        f"seq_len_bytes={spec.seq_len_bytes} → {spec.cache_dir}"
    )
    ds = load_dataset("roneneldan/TinyStories", split="train")

    train_texts: list[str] = []
    val_texts: list[str] = []

    total = len(ds) if hasattr(ds, "__len__") else None
    for row in tqdm(ds, total=total, desc="splitting"):
        text = row.get("text") if isinstance(row, dict) else row["text"]
        if not text:
            continue
        if _split_decision(text, spec.val_frac):
            val_texts.append(text)
        else:
            train_texts.append(text)

    train_buf = _encode_buffer(train_texts, add_bos=spec.add_bos, desc="encoding train")
    val_buf = _encode_buffer(val_texts, add_bos=spec.add_bos, desc="encoding val")

    train_blocks = _pack(train_buf, spec.seq_len_bytes)
    val_blocks = _pack(val_buf, spec.seq_len_bytes)

    np.save(paths["train"], train_blocks)
    np.save(paths["val"], val_blocks)
    paths["marker"].write_text(
        f"vocab_size={VOCAB_SIZE}\n"
        f"seq_len_bytes={spec.seq_len_bytes}\n"
        f"val_frac={spec.val_frac}\n"
        f"add_bos={spec.add_bos}\n"
        f"train_blocks={train_blocks.shape[0]}\n"
        f"val_blocks={val_blocks.shape[0]}\n"
        f"spec={asdict(spec)}\n"
    )
    print(
        f"[ingot.data.bytes] cached train={train_blocks.shape[0]:_} "
        f"val={val_blocks.shape[0]:_} blocks at T={spec.seq_len_bytes}"
    )
    return paths


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


class _ByteBlocksDataset(Dataset):
    """Wraps a ``(n_blocks, seq_len)`` integer array; yields LongTensor blocks."""

    def __init__(self, blocks: np.ndarray) -> None:
        if blocks.ndim != 2:
            raise ValueError(
                f"expected 2D array (n_blocks, seq_len), got shape {blocks.shape}"
            )
        self.blocks = blocks

    def __len__(self) -> int:
        return int(self.blocks.shape[0])

    def __getitem__(self, idx: int) -> torch.Tensor:
        block = np.asarray(self.blocks[idx], dtype=np.int64)
        return torch.from_numpy(block)


# ---------------------------------------------------------------------------
# DataLoader factory
# ---------------------------------------------------------------------------


def make_dataloaders(
    spec: TinyStoriesByteSpec,
    *,
    batch_size: int,
    num_workers: int = 0,
    seed: int = 0,
) -> tuple[DataLoader, DataLoader]:
    """Build (train_dl, val_dl) over the cached byte blocks.

    Train: shuffle=True, drop_last=True, generator-seeded for reproducibility.
    Val: shuffle=False, drop_last=False.

    Args:
        spec: Pipeline configuration. ``prepare_byte_arrays`` is called first
            to ensure the cache exists.
        batch_size: Per-step batch size.
        num_workers: Worker processes; ``0`` is the safe default (tests).
        seed: Seed for the train DataLoader's generator.

    Returns:
        ``(train_dl, val_dl)`` each yielding LongTensors of shape ``(B, T)``.
    """
    paths = prepare_byte_arrays(spec)
    train_blocks = np.load(paths["train"], mmap_mode="r")
    val_blocks = np.load(paths["val"], mmap_mode="r")

    train_ds = _ByteBlocksDataset(train_blocks)
    val_ds = _ByteBlocksDataset(val_blocks)

    g = torch.Generator()
    g.manual_seed(seed)

    train_dl = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=True,
        generator=g,
        persistent_workers=num_workers > 0,
    )
    val_dl = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
        persistent_workers=num_workers > 0,
    )
    return train_dl, val_dl
