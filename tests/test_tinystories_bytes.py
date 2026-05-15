"""Tests for the byte-level TinyStories loader (``ingot.data.bytes.tinystories``).

Two tiers:

- Fast tests (default): pure-logic + a mocked-HF integration test that does
  not hit the network.
- Slow tests (``-m slow``): exercise the real HF download / cache pipeline.
"""

from __future__ import annotations

import time

import numpy as np
import pytest
import torch

from ingot.data.bytes.tinystories import (
    BOS_ID,
    EOS_ID,
    PAD_ID,
    VOCAB_SIZE,
    TinyStoriesByteSpec,
    _ByteBlocksDataset,
    _hash_spec,
    _pack,
    _split_decision,
    make_dataloaders,
    prepare_byte_arrays,
)

# ---------------------------------------------------------------------------
# 1. Pure-logic / unit tests (fast, no HF download)
# ---------------------------------------------------------------------------


def test_special_token_constants() -> None:
    """Vocab constants follow SPEC §6.1."""
    assert BOS_ID == 256
    assert EOS_ID == 257
    assert PAD_ID == 258
    assert VOCAB_SIZE == 259


def test_pack_basic_drops_partial_trailing_block() -> None:
    """``_pack`` slices into non-overlapping blocks and drops the tail."""
    buf = list(range(10))  # 10 bytes, seq_len=4 → 2 full blocks (8), drop 2
    arr = _pack(buf, seq_len_bytes=4)
    assert arr.shape == (2, 4)
    assert arr.dtype == np.uint16
    np.testing.assert_array_equal(arr[0], np.array([0, 1, 2, 3], dtype=np.uint16))
    np.testing.assert_array_equal(arr[1], np.array([4, 5, 6, 7], dtype=np.uint16))


def test_pack_empty_returns_zero_blocks() -> None:
    """An empty buffer yields a (0, T) array."""
    arr = _pack([], seq_len_bytes=8)
    assert arr.shape == (0, 8)
    assert arr.dtype == np.uint16


def test_pack_buffer_shorter_than_seq_len() -> None:
    """A buffer shorter than ``seq_len_bytes`` yields zero blocks."""
    arr = _pack([1, 2, 3], seq_len_bytes=4)
    assert arr.shape == (0, 4)


def test_pack_preserves_specials() -> None:
    """Bos/eos ids (>255) round-trip through pack without uint8 truncation."""
    buf = [BOS_ID, 1, 2, EOS_ID, 3, 4, BOS_ID, EOS_ID]
    arr = _pack(buf, seq_len_bytes=4)
    assert arr.shape == (2, 4)
    assert int(arr[0, 0]) == BOS_ID
    assert int(arr[0, 3]) == EOS_ID
    assert int(arr[1, 2]) == BOS_ID
    assert int(arr[1, 3]) == EOS_ID


def test_packing_math_with_synthetic_buffer() -> None:
    """Manual sanity: 100 bytes packed into seq_len=16 yields 6 blocks (96 bytes)."""
    buf = np.arange(100, dtype=np.uint16).tolist()
    arr = _pack(buf, seq_len_bytes=16)
    assert arr.shape == (6, 16)
    # first block must be 0..15
    np.testing.assert_array_equal(arr[0], np.arange(16, dtype=np.uint16))
    # last full block is bytes 80..95
    np.testing.assert_array_equal(arr[-1], np.arange(80, 96, dtype=np.uint16))


def test_blocks_dataset_indexing() -> None:
    """``_ByteBlocksDataset`` returns LongTensors at int-block resolution."""
    blocks = np.array([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]], dtype=np.uint16)
    ds = _ByteBlocksDataset(blocks)
    assert len(ds) == 3
    assert ds[0].dtype == torch.long
    torch.testing.assert_close(ds[0], torch.tensor([1, 2, 3, 4], dtype=torch.long))
    torch.testing.assert_close(ds[2], torch.tensor([9, 10, 11, 12], dtype=torch.long))


def test_blocks_dataset_rejects_non_2d() -> None:
    """Non-2D inputs are rejected loudly."""
    with pytest.raises(ValueError):
        _ByteBlocksDataset(np.zeros((5,), dtype=np.uint16))


def test_deterministic_split() -> None:
    """``_split_decision`` is deterministic and respects the val_frac threshold."""
    # Same text → same routing on every call.
    for text in ["alpha", "beta", "gamma", "Once upon a time"]:
        assert _split_decision(text, 0.01) == _split_decision(text, 0.01)

    # val_frac=0.0 → nothing in val.
    assert _split_decision("abc", 0.0) is False
    # val_frac=1.0 → everything in val (mod-100 < 100 always true).
    assert _split_decision("abc", 1.0) is True

    # Across many synthetic texts, ~val_frac of them go to val.
    rng = np.random.default_rng(0)
    n = 5000
    texts = [bytes(rng.integers(0, 256, size=32, dtype=np.uint8)).hex() for _ in range(n)]
    routed = sum(_split_decision(t, 0.01) for t in texts)
    # Expect ~50; allow generous tolerance for finite-sample noise.
    assert 10 < routed < 200


def test_hash_spec_changes_with_relevant_fields(tmp_path) -> None:
    """``_hash_spec`` depends on packing-relevant fields, not on cache_dir."""
    a = TinyStoriesByteSpec(seq_len_bytes=128, val_frac=0.01, add_bos=True)
    b = TinyStoriesByteSpec(seq_len_bytes=128, val_frac=0.01, add_bos=True)
    assert _hash_spec(a) == _hash_spec(b)

    # cache_dir does NOT influence the hash
    c = TinyStoriesByteSpec(
        seq_len_bytes=128, val_frac=0.01, add_bos=True, cache_dir=str(tmp_path)
    )
    assert _hash_spec(a) == _hash_spec(c)

    # but packing-relevant fields do
    assert _hash_spec(TinyStoriesByteSpec(seq_len_bytes=64)) != _hash_spec(
        TinyStoriesByteSpec(seq_len_bytes=128)
    )
    assert _hash_spec(TinyStoriesByteSpec(add_bos=True)) != _hash_spec(
        TinyStoriesByteSpec(add_bos=False)
    )


# ---------------------------------------------------------------------------
# 2. Mocked-HF integration test (fast, no network)
# ---------------------------------------------------------------------------


def _make_fake_dataset(stories: list[dict]):
    """Mimic the subset of the HF Dataset interface our pipeline relies on."""

    class FakeDataset:
        def __iter__(self):
            return iter(stories)

        def __len__(self):
            return len(stories)

    return FakeDataset()


def test_packing_with_mocked_load_dataset(monkeypatch, tmp_path) -> None:
    """Build a fake HF dataset object and verify packing produces the right shape."""
    fake_stories = [{"text": "Once upon a time there was a cat."} for _ in range(50)]

    def fake_load_dataset(*args, **kwargs):
        return _make_fake_dataset(fake_stories)

    import ingot.data.bytes.tinystories as mod

    monkeypatch.setattr(mod, "load_dataset", fake_load_dataset)

    spec = TinyStoriesByteSpec(
        seq_len_bytes=64,
        cache_dir=str(tmp_path / "cache"),
        val_frac=0.1,
    )
    paths = prepare_byte_arrays(spec)
    assert paths["train"].exists()
    assert paths["val"].exists()
    assert paths["marker"].exists()

    train = np.load(paths["train"])
    assert train.shape[1] == 64
    assert train.shape[0] > 0
    assert (train < VOCAB_SIZE).all()
    assert (train >= 0).all()


def test_mocked_pipeline_no_pad_and_specials_present(monkeypatch, tmp_path) -> None:
    """Packed blocks contain bos/eos but never pad."""
    fake_stories = [{"text": f"Story number {i}: a tiny tale."} for i in range(80)]

    def fake_load_dataset(*args, **kwargs):
        return _make_fake_dataset(fake_stories)

    import ingot.data.bytes.tinystories as mod

    monkeypatch.setattr(mod, "load_dataset", fake_load_dataset)

    spec = TinyStoriesByteSpec(
        seq_len_bytes=32,
        cache_dir=str(tmp_path / "cache"),
        val_frac=0.1,
        add_bos=True,
    )
    paths = prepare_byte_arrays(spec)
    train = np.load(paths["train"])
    val = np.load(paths["val"])

    # No pad bytes anywhere (drop-last guarantees this).
    assert (train != PAD_ID).all()
    assert (val != PAD_ID).all()

    # eos appears between stories, so at least one block should contain it.
    assert (train == EOS_ID).any() or (val == EOS_ID).any()


def test_mocked_pipeline_cache_reuse(monkeypatch, tmp_path) -> None:
    """Second prepare_byte_arrays call reuses cache and skips load_dataset."""
    fake_stories = [{"text": f"a story {i}"} for i in range(40)]

    call_count = {"n": 0}

    def fake_load_dataset(*args, **kwargs):
        call_count["n"] += 1
        return _make_fake_dataset(fake_stories)

    import ingot.data.bytes.tinystories as mod

    monkeypatch.setattr(mod, "load_dataset", fake_load_dataset)

    spec = TinyStoriesByteSpec(
        seq_len_bytes=32, cache_dir=str(tmp_path / "cache"), val_frac=0.1
    )
    paths1 = prepare_byte_arrays(spec)
    paths2 = prepare_byte_arrays(spec)
    assert paths1 == paths2
    # First call hits load_dataset; second one short-circuits via the marker.
    assert call_count["n"] == 1


def test_mocked_pipeline_dataloaders(monkeypatch, tmp_path) -> None:
    """make_dataloaders yields LongTensor batches of the expected shape."""
    fake_stories = [{"text": "Once upon a time there was a cat." * 4} for _ in range(80)]

    def fake_load_dataset(*args, **kwargs):
        return _make_fake_dataset(fake_stories)

    import ingot.data.bytes.tinystories as mod

    monkeypatch.setattr(mod, "load_dataset", fake_load_dataset)

    spec = TinyStoriesByteSpec(
        seq_len_bytes=32, cache_dir=str(tmp_path / "cache"), val_frac=0.1
    )
    train_dl, val_dl = make_dataloaders(spec, batch_size=2, num_workers=0)
    batch = next(iter(train_dl))
    assert batch.shape == (2, 32)
    assert batch.dtype == torch.long
    assert int(batch.min()) >= 0
    assert int(batch.max()) < VOCAB_SIZE


def test_mocked_pipeline_deterministic_split(monkeypatch, tmp_path) -> None:
    """Two prepares with identical spec produce identical block counts."""
    fake_stories = [{"text": f"hello world {i} " * 3} for i in range(200)]

    def fake_load_dataset(*args, **kwargs):
        return _make_fake_dataset(fake_stories)

    import ingot.data.bytes.tinystories as mod

    monkeypatch.setattr(mod, "load_dataset", fake_load_dataset)

    spec_a = TinyStoriesByteSpec(
        seq_len_bytes=32, cache_dir=str(tmp_path / "cache_a"), val_frac=0.1
    )
    spec_b = TinyStoriesByteSpec(
        seq_len_bytes=32, cache_dir=str(tmp_path / "cache_b"), val_frac=0.1
    )
    paths_a = prepare_byte_arrays(spec_a)
    paths_b = prepare_byte_arrays(spec_b)
    train_a = np.load(paths_a["train"])
    train_b = np.load(paths_b["train"])
    val_a = np.load(paths_a["val"])
    val_b = np.load(paths_b["val"])
    assert train_a.shape == train_b.shape
    assert val_a.shape == val_b.shape
    np.testing.assert_array_equal(train_a, train_b)
    np.testing.assert_array_equal(val_a, val_b)


def test_mocked_pipeline_add_bos_changes_first_byte(monkeypatch, tmp_path) -> None:
    """When add_bos=True the packed sequence starts with bos=256."""
    fake_stories = [{"text": "hello"} for _ in range(200)]

    def fake_load_dataset(*args, **kwargs):
        return _make_fake_dataset(fake_stories)

    import ingot.data.bytes.tinystories as mod

    monkeypatch.setattr(mod, "load_dataset", fake_load_dataset)

    spec_bos = TinyStoriesByteSpec(
        seq_len_bytes=8, cache_dir=str(tmp_path / "cache_bos"), val_frac=0.0, add_bos=True
    )
    paths_bos = prepare_byte_arrays(spec_bos)
    train_bos = np.load(paths_bos["train"])
    assert train_bos.shape[0] > 0
    assert int(train_bos[0, 0]) == BOS_ID

    spec_nobos = TinyStoriesByteSpec(
        seq_len_bytes=8,
        cache_dir=str(tmp_path / "cache_nobos"),
        val_frac=0.0,
        add_bos=False,
    )
    paths_nobos = prepare_byte_arrays(spec_nobos)
    train_nobos = np.load(paths_nobos["train"])
    assert train_nobos.shape[0] > 0
    assert int(train_nobos[0, 0]) != BOS_ID


# ---------------------------------------------------------------------------
# 3. Slow integration tests (require HF + network)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def _slow_cache_dir(tmp_path_factory) -> str:
    """A single shared cache_dir for the slow integration tests.

    The TinyStories dataset packs to ~1.9 GB per shard at seq_len_bytes=512;
    using a fresh ``tmp_path`` per test would exhaust local disk. Sharing the
    cache also lets ``test_cache_reuse`` exercise the real cache-hit path.
    """
    return str(tmp_path_factory.mktemp("tinystories_bytes_slow_cache"))


@pytest.mark.slow
def test_prepare_creates_cache(_slow_cache_dir) -> None:
    """End-to-end: prepare → train.npy + val.npy + marker exist."""
    spec = TinyStoriesByteSpec(
        seq_len_bytes=512,
        cache_dir=_slow_cache_dir,
        val_frac=0.01,
    )
    paths = prepare_byte_arrays(spec)
    assert paths["train"].exists()
    assert paths["val"].exists()
    assert paths["marker"].exists()
    train_blocks = np.load(paths["train"])
    val_blocks = np.load(paths["val"])
    # uint8 cannot hold the special ids (256/257/258); we use uint16 on disk.
    assert train_blocks.dtype == np.uint16
    assert val_blocks.dtype == np.uint16
    assert train_blocks.shape[1] == 512
    assert val_blocks.shape[1] == 512
    assert train_blocks.shape[0] > val_blocks.shape[0] * 50  # ~99/1 ratio


@pytest.mark.slow
def test_cache_reuse(_slow_cache_dir) -> None:
    """Second call reuses cache (no re-download / re-pack).

    Relies on the module-scoped cache having been populated already; the
    second call must short-circuit at the marker-check.
    """
    spec = TinyStoriesByteSpec(seq_len_bytes=512, cache_dir=_slow_cache_dir)
    t0 = time.time()
    paths1 = prepare_byte_arrays(spec)
    t1 = time.time()
    paths2 = prepare_byte_arrays(spec)
    t2 = time.time()
    # Both calls hit a warm cache (this test runs after test_prepare_creates_cache);
    # we only assert idempotence + that the second call is no slower than the first.
    assert paths1 == paths2
    assert (t2 - t1) <= max(t1 - t0, 0.5)


@pytest.mark.slow
def test_dataloader_batches(_slow_cache_dir) -> None:
    """make_dataloaders yields the right shape on the real cache."""
    spec = TinyStoriesByteSpec(seq_len_bytes=512, cache_dir=_slow_cache_dir)
    train_dl, val_dl = make_dataloaders(spec, batch_size=4, num_workers=0)
    batch = next(iter(train_dl))
    assert batch.shape == (4, 512)
    assert batch.dtype == torch.long
    assert int(batch.min()) >= 0
    assert int(batch.max()) < VOCAB_SIZE


@pytest.mark.slow
def test_no_pad_in_packed_blocks(_slow_cache_dir) -> None:
    """Packed blocks never contain pad_id (we drop the partial trailing block)."""
    spec = TinyStoriesByteSpec(seq_len_bytes=512, cache_dir=_slow_cache_dir)
    paths = prepare_byte_arrays(spec)
    train = np.load(paths["train"])
    val = np.load(paths["val"])
    assert (train != PAD_ID).all()
    assert (val != PAD_ID).all()
