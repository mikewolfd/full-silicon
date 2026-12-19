"""Pure-CPU tests for Part B of `fs-l9sl`:
- 16 KiB-aligned `QW4HOT03` hot PLE boot sidecar format (`<= 22.02 MB` strict)
- Portable cryptographic PLE content fingerprint (`compute_portable_ple_content_fingerprint`)
  & Model-A-on-Model-B attack defense
- Fail-closed security & corruption guards (symlink `O_NOFOLLOW`, FIFO/dir `S_ISREG`, truncation,
  header/block/payload SHA-256 tamper, `0xFFFFFFFF` & out-of-range `row_id`, `K >= 8` canary
  mismatch, auto-discover warn-and-drop vs explicit `ValueError`)
- 8 GB `32 MiB` tail-seek cap (`<= 35%` occupancy, `< 12 MB` I/O, per-block SHA-256 on tail)
- `DeviceResidentShardedPLE` & `ple_cache_bytes == 0` auto-skip
- Async boot-overlap & cancellation (`_checkpoint.py`), single-ref adoption (`engine.py`),
  `ZipfianPackedPLECache.clear()` & `_on_memory_shed()` / `rolling.py` cleanup
- `build-ple-hot-seed` CLI helper & `--ple-hot-seed` forwarding.
"""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import threading
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import mlx.core as mx
from mlx.utils import tree_flatten
import numpy as np
import pytest

from fast_qwen4 import cli as cli_module
from fast_qwen4 import ple as ple_mod
from fast_qwen4._checkpoint import load_qwen4_model
from fast_qwen4.engine import FastQwen4Engine
from fast_qwen4.model import Qwen4Config, Qwen4LanguageModel
from fast_qwen4.pack_invariants import verify_qwen4_pack_invariants
from fast_qwen4.ple import (
    DEFAULT_PLE_HOT_SEED_CANARY_ROWS,
    DEFAULT_PLE_HOT_SEED_MAX_OCCUPANCY,
    PLE_HOT_SEED_DEFAULT_BLOCK_ROWS,
    PLE_HOT_SEED_DEFAULT_MAX_ROWS,
    PLE_HOT_SEED_HEADER_BYTES,
    PLE_HOT_SEED_MAGIC,
    PLE_HOT_SEED_MAX_FILE_BYTES,
    PLE_HOT_SEED_VERSION,
    DeviceResidentShardedPLE,
    DiskBackedShardedEmbedding,
    NGramHasher,
    ZipfianPackedPLECache,
    _EMPTY_TAG,
    _HOT_SEED_BLOCK_HASHES_OFFSET,
    _HOT_SEED_HEADER_SHA256_OFFSET,
    _HOT_SEED_HEADER_STRUCT,
    _ZERO_SHA256,
    build_ple_hot_seed_sidecar,
    compute_ple_hasher_fingerprint,
    compute_portable_ple_content_fingerprint,
    load_ple_hot_seed_into_cache,
    load_preseeded_ple_cache,
    ple_hot_seed_filename,
    recommended_ple_cache_bytes,
)
from fast_qwen4.rolling import FastQwen4RollingEngine


@pytest.fixture(autouse=True)
def _force_cpu_device():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    mx.random.seed(2026)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(prev)


def _make_q4_ple_shards(
    root: Path,
    hasher: NGramHasher,
    *,
    row_width: int = 64,
    num_shards: int = 3,
    seed: int = 41,
    weight_scale: float | None = None,
    layer_idx: int = 1,
) -> tuple[Path, str]:
    """Create uneven multi-shard affine Q4_g32 PLE safetensors files."""
    root.mkdir(parents=True, exist_ok=True)
    mx.random.seed(seed)
    total = hasher.row_count
    w = (mx.random.normal((total, row_width)) * 0.25).astype(mx.bfloat16)
    wq, sc, bi = mx.quantize(w, group_size=32, bits=4)
    mx.eval(wq, sc, bi)  # guard: allow-eval

    base, rem = divmod(total, num_shards)
    counts = [base + (1 if i < rem else 0) for i in range(num_shards)]
    prefix = f"layers.{layer_idx}.ple.ple_embedding.ngram_embedding"
    cur = 0
    for idx, cnt in enumerate(counts):
        tensors: dict[str, mx.array] = {
            f"{prefix}.shards.{idx}.weight": wq[cur : cur + cnt],
            f"{prefix}.shards.{idx}.scales": sc[cur : cur + cnt],
            f"{prefix}.shards.{idx}.biases": bi[cur : cur + cnt],
        }
        if idx == 0 and weight_scale is not None:
            tensors[f"{prefix}.weight_scale"] = mx.array(
                [weight_scale], dtype=mx.float32  # guard: allow-fp32
            )
        mx.save_safetensors(str(root / f"ple-shard-{idx:02d}.safetensors"), tensors)
        cur += cnt
    return root, prefix


def _make_tiny_qwen4_checkpoint(
    ckpt_dir: Path,
    *,
    vocab_size_base: int = 101,
    vocab_divisor: int = 16,
    ple_embed_dim: int = 128,
    heads_per_ngram: int = 1,
    num_ple_shards: int = 2,
    ple_bf16_only: bool = False,
    seed: int = 73,
) -> tuple[Path, Qwen4Config, NGramHasher]:
    """Build a tiny, complete, loadable Qwen4 checkpoint with a real PLE layer on disk."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    mx.random.seed(seed)
    cfg = Qwen4Config(
        hidden_size=32,
        vocab_size=64,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        hc_count=2,
        hc_lowrank=16,
        ple_layer_ids=[2],
        ple_embed_dim=ple_embed_dim,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=heads_per_ngram,
        ngram_vocab_size_base=vocab_size_base,
        make_ngram_vocab_size_divisible_by=vocab_divisor,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        indexer_head_dim=16,
        indexer_n_heads=2,
        indexer_budget=8,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        eos_token_id=0,
        bos_token_id=0,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
    )
    model = Qwen4LanguageModel(cfg, load_mtp=False)
    model.apply(lambda w: w.astype(mx.bfloat16))
    data = asdict(cfg)
    (ckpt_dir / "config.json").write_text(json.dumps({"text_config": data}), encoding="utf-8")

    params = dict(tree_flatten(model.parameters()))
    params["layers.0.linear_attn.conv1d.weight"] = params[
        "layers.0.linear_attn.conv1d.weight"
    ].swapaxes(1, 2)
    parts: tuple[dict[str, mx.array], dict[str, mx.array]] = ({}, {})
    index: dict[str, str] = {}
    for i, (key, arr) in enumerate(sorted(params.items())):
        root = "model.language_model." if key.startswith("lm_head.") else "language_model.model."
        parts[i % 2][root + key] = arr
    for i, tensors in enumerate(parts):
        name = f"text-{i}.safetensors"
        mx.save_safetensors(str(ckpt_dir / name), tensors)
        index.update(dict.fromkeys(tensors, name))

    hasher = NGramHasher(
        vocab_size=cfg.vocab_size,
        ngram_size=cfg.ngram_size,
        heads_per_ngram=cfg.heads_per_ngram,
        vocab_size_base=cfg.ngram_vocab_size_base,
        ple_layer_index=0,
        eos_token_id=cfg.eos_id,
        vocab_divisor=cfg.make_ngram_vocab_size_divisible_by,
    )
    row_width = cfg.ple_embed_dim // hasher.ngram_heads
    total = hasher.row_count
    w = (mx.random.normal((total, row_width)) * 0.25).astype(mx.bfloat16)
    prefix = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding"
    if ple_bf16_only:
        mx.eval(w)  # guard: allow-eval
        ple_name = "ple-bf16.safetensors"
        ple_tensors = {f"{prefix}.shards.0.weight": w}
        mx.save_safetensors(str(ckpt_dir / ple_name), ple_tensors)
        index.update(dict.fromkeys(ple_tensors, ple_name))
    else:
        wq, sc, bi = mx.quantize(w, group_size=32, bits=4)
        mx.eval(wq, sc, bi)  # guard: allow-eval
        base, rem = divmod(total, num_ple_shards)
        cur = 0
        for s_idx in range(num_ple_shards):
            cnt = base + (1 if s_idx < rem else 0)
            ple_name = f"ple-{s_idx:02d}.safetensors"
            ple_tensors = {
                f"{prefix}.shards.{s_idx}.weight": wq[cur : cur + cnt],
                f"{prefix}.shards.{s_idx}.scales": sc[cur : cur + cnt],
                f"{prefix}.shards.{s_idx}.biases": bi[cur : cur + cnt],
            }
            mx.save_safetensors(str(ckpt_dir / ple_name), ple_tensors)
            index.update(dict.fromkeys(ple_tensors, ple_name))
            cur += cnt

    (ckpt_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": index}), encoding="utf-8"
    )
    return ckpt_dir, cfg, hasher


def _recompute_qw4hot03_checksums(data: bytearray) -> bytearray:
    """Recompute per-block SHA-256, payload SHA-256, and header SHA-256 for crafted test files."""
    (
        magic,
        version,
        header_bytes,
        block_rows,
        num_blocks,
        num_rows,
        table_row_count,
        row_width,
        row_stride,
        layer_idx,
        scale_quantized,
        has_scale,
        scale_bits,
        ple_fp,
        hasher_fp,
        _old_payload_sha,
        block_hashes_offset,
        block_hashes_count,
    ) = _HOT_SEED_HEADER_STRUCT.unpack_from(data, 0)
    record_bytes = 4 + row_stride
    payload = memoryview(data)[header_bytes:]
    payload_sha = hashlib.sha256(payload).digest()
    for b in range(num_blocks):
        b_start = b * block_rows
        b_cnt = min(block_rows, num_rows - b_start)
        off = b_start * record_bytes
        bh = hashlib.sha256(payload[off : off + b_cnt * record_bytes]).digest()
        h_off = block_hashes_offset + b * 32
        data[h_off : h_off + 32] = bh
    payload.release()
    _HOT_SEED_HEADER_STRUCT.pack_into(
        data,
        0,
        magic,
        version,
        header_bytes,
        block_rows,
        num_blocks,
        num_rows,
        table_row_count,
        row_width,
        row_stride,
        layer_idx,
        scale_quantized,
        has_scale,
        scale_bits,
        ple_fp,
        hasher_fp,
        payload_sha,
        block_hashes_offset,
        block_hashes_count,
    )
    data[_HOT_SEED_HEADER_SHA256_OFFSET : _HOT_SEED_HEADER_SHA256_OFFSET + 32] = _ZERO_SHA256
    hdr_sha = hashlib.sha256(data[:header_bytes]).digest()
    data[_HOT_SEED_HEADER_SHA256_OFFSET : _HOT_SEED_HEADER_SHA256_OFFSET + 32] = hdr_sha
    return data


# ---------------------------------------------------------------------------
# 1. End-to-end QW4HOT03 build + load, <= 22.02 MB math, 0.0 ULP parity
# ---------------------------------------------------------------------------


def test_qw4hot03_end_to_end_build_load_parity_and_budget_math(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Exact <= 22.02 MB budget and 16 KiB block alignment invariant for Qwen4-35B-A3B (row_stride=80).
    qwen4_record = 4 + 80
    qwen4_max_bytes = PLE_HOT_SEED_HEADER_BYTES + PLE_HOT_SEED_DEFAULT_MAX_ROWS * qwen4_record
    assert PLE_HOT_SEED_HEADER_BYTES == 16384
    assert qwen4_max_bytes == 22_019_932 <= PLE_HOT_SEED_MAX_FILE_BYTES == 22_020_000
    assert (PLE_HOT_SEED_DEFAULT_BLOCK_ROWS * qwen4_record) % PLE_HOT_SEED_HEADER_BYTES == 0
    assert PLE_HOT_SEED_DEFAULT_BLOCK_ROWS * qwen4_record == 688_128 < (1 << 20)

    hasher = NGramHasher(
        vocab_size=64, ngram_size=3, heads_per_ngram=2, vocab_size_base=199, vocab_divisor=16
    )
    ple_dir, prefix = _make_q4_ple_shards(
        tmp_path / "ple_a", hasher, row_width=64, num_shards=3, seed=101, weight_scale=0.375
    )

    with DiskBackedShardedEmbedding(
        ple_dir,
        prefix=prefix,
        hasher=hasher,
        use_mmap=True,
        nocache=True,
        row_width=64,
        scale_quantized=True,
        max_entries=0,
    ) as tbl:
        # Include duplicates so we verify deduplication preserves hottest (last) position + max_rows tail cap.
        raw_hot = np.array([15, 2, 15, 7, 100, 7, 250, 300, 12, 42, 99, 5, 18, 22, 33, 44], dtype=np.int64)
        seed_path = tmp_path / ple_hot_seed_filename(1)
        written = build_ple_hot_seed_sidecar(
            tbl,
            raw_hot,
            seed_path,
            layer_idx=1,
            block_rows=4096,
            max_rows=12,  # Keeps the 12 hottest unique rows in coldest->hottest order.
        )
        assert written == seed_path
        expected_unique_hottest_12 = np.array([2, 15, 100, 7, 250, 300, 12, 42, 99, 5, 18, 22, 33, 44])[-12:]
        st_size = seed_path.stat().st_size
        assert st_size == PLE_HOT_SEED_HEADER_BYTES + 12 * (4 + tbl.row_stride)
        assert st_size <= PLE_HOT_SEED_MAX_FILE_BYTES

        # Inspect header fields directly.
        hdr = seed_path.read_bytes()[:PLE_HOT_SEED_HEADER_BYTES]
        fields = _HOT_SEED_HEADER_STRUCT.unpack_from(hdr, 0)
        assert fields[0] == PLE_HOT_SEED_MAGIC
        assert fields[1] == PLE_HOT_SEED_VERSION
        assert fields[2] == 16384
        assert fields[3] == 4096
        assert fields[4] == 1
        assert fields[5] == 12
        assert fields[6] == tbl.row_count
        assert fields[7] == tbl.row_width
        assert fields[8] == tbl.row_stride
        assert fields[9] == 1
        assert fields[13] == compute_portable_ple_content_fingerprint(tbl)
        assert fields[14] == compute_ple_hasher_fingerprint(hasher)

        # Verify payload row_ids match deduplicated hottest-12 in exact coldest->hottest order.
        stored_ids = np.frombuffer(
            seed_path.read_bytes()[PLE_HOT_SEED_HEADER_BYTES : PLE_HOT_SEED_HEADER_BYTES + 12 * 4],
            dtype="<u4",
        )
        np.testing.assert_array_equal(stored_ids, expected_unique_hottest_12.astype(np.uint32))

        # Spy on insert_many(..., bypass_doorkeeper=True).
        cache = ZipfianPackedPLECache.for_table(tbl, budget_bytes=256 * 1024)
        assert cache is not None
        bypass_flags: list[bool] = []
        orig_insert = cache.insert_many

        def _spy_insert(rids, rraw, *, bypass_doorkeeper: bool = False) -> None:
            bypass_flags.append(bool(bypass_doorkeeper))
            orig_insert(rids, rraw, bypass_doorkeeper=bypass_doorkeeper)

        monkeypatch.setattr(cache, "insert_many", _spy_insert)
        info = load_ple_hot_seed_into_cache(tbl, cache, seed_path, layer_idx=1)
        assert info is not None
        assert info["seeded_rows"] == 12
        assert info["canaries_verified"] == 8
        assert info["payload_sha256_verified"] is True
        assert info["tail_seek"] is False
        assert bypass_flags == [True]

        # 0.0 ULP bit-exact lookup parity vs unseeded cold table + 100% cache hits on seeded rows!
        ref_bits = tbl.lookup_rows_cpu(expected_unique_hottest_12, packed_cache=None)
        cache.hits = cache.misses = 0
        got_bits = tbl.lookup_rows_cpu(expected_unique_hottest_12, packed_cache=cache)
        np.testing.assert_array_equal(got_bits, ref_bits)
        assert cache.hits == 12 and cache.misses == 0

        # Prefetch path with mix of seeded + unseeded tokens also stays 0.0 ULP bit-exact.
        toks = np.array([[1, 5, 9, 17, 3, 2, 11, 29]], dtype=np.int64)
        ref_pref, ref_hist = tbl.prefetch_cpu(toks, packed_cache=None)
        got_pref, got_hist = tbl.prefetch_cpu(toks, packed_cache=cache)
        np.testing.assert_array_equal(got_pref, ref_pref)
        np.testing.assert_array_equal(got_hist, ref_hist)

        # Standalone bypass_doorkeeper=False & True both accepted.
        raw_one = np.frombuffer(tbl._read_row(0), dtype=np.uint8).reshape(1, tbl.row_stride)
        cache.insert_many(np.array([0], dtype=np.int64), raw_one, bypass_doorkeeper=False)
        cache.insert_many(np.array([0], dtype=np.int64), raw_one, bypass_doorkeeper=True)


# ---------------------------------------------------------------------------
# 2. Portability + Model-A-on-Model-B attack (P0-1)
# ---------------------------------------------------------------------------


def test_portable_fingerprint_cross_copy_passes_and_1byte_model_b_fails_closed(
    tmp_path: Path,
) -> None:
    hasher = NGramHasher(
        vocab_size=64, ngram_size=3, heads_per_ngram=2, vocab_size_base=311, vocab_divisor=16
    )
    dir_a, prefix = _make_q4_ple_shards(tmp_path / "model_a", hasher, row_width=64, num_shards=3, seed=11)
    seed_a = tmp_path / "model_a" / ple_hot_seed_filename(1)

    with DiskBackedShardedEmbedding(dir_a, prefix=prefix, hasher=hasher, use_mmap=True, max_entries=0) as tbl_a:
        fp_a = compute_portable_ple_content_fingerprint(tbl_a)
        hot_ids = np.arange(0, 64, dtype=np.int64)
        build_ple_hot_seed_sidecar(tbl_a, hot_ids, seed_a, layer_idx=1, block_rows=4096)

    # Copy Model A + sidecar to a brand-new directory with brand-new inodes & shifted mtime/atime!
    dir_copy = tmp_path / "other_mac_copy"
    dir_copy.mkdir()
    for p in sorted(dir_a.glob("*.safetensors")):
        dst = dir_copy / p.name
        shutil.copyfile(p, dst)  # Fresh inode + current timestamp
        os.utime(dst, (1_700_000_123, 1_700_000_456))
    seed_copy = dir_copy / "copied.qw4hot"
    shutil.copyfile(seed_a, seed_copy)
    os.utime(seed_copy, (1_700_001_000, 1_700_002_000))

    # Confirm inodes & mtime actually differ so `table.fingerprint` changed while portable fingerprint stayed identical.
    with DiskBackedShardedEmbedding(dir_a, prefix=prefix, hasher=hasher, use_mmap=True, max_entries=0) as tbl_a, \
         DiskBackedShardedEmbedding(dir_copy, prefix=prefix, hasher=hasher, use_mmap=True, max_entries=0) as tbl_copy:
        assert tbl_a.fingerprint != tbl_copy.fingerprint
        assert compute_portable_ple_content_fingerprint(tbl_copy) == fp_a
        c_copy = ZipfianPackedPLECache.for_table(tbl_copy, budget_bytes=256 * 1024)
        assert c_copy is not None
        info = load_ple_hot_seed_into_cache(tbl_copy, c_copy, seed_copy, layer_idx=1)
        assert info is not None and info["seeded_rows"] == 64

    # Model-A-on-Model-B attack: modify 1 byte inside Model B's PLE shard weights while keeping
    # the EXACT SAME safetensors JSON header and file size!
    dir_b = tmp_path / "model_b"
    dir_b.mkdir()
    for p in sorted(dir_a.glob("*.safetensors")):
        shutil.copyfile(p, dir_b / p.name)
    shard1 = dir_b / "ple-shard-01.safetensors"
    raw_bytes = bytearray(shard1.read_bytes())
    (hdr_len,) = struct.unpack_from("<Q", raw_bytes, 0)
    data_start = 8 + hdr_len
    # Flip 1 byte in the weight payload after the unchanged JSON header.
    raw_bytes[data_start + 17] ^= 0x01
    shard1.write_bytes(raw_bytes)
    assert shard1.stat().st_size == (dir_a / "ple-shard-01.safetensors").stat().st_size

    with DiskBackedShardedEmbedding(dir_b, prefix=prefix, hasher=hasher, use_mmap=True, max_entries=0) as tbl_b:
        assert compute_portable_ple_content_fingerprint(tbl_b) != fp_a
        c_b = ZipfianPackedPLECache.for_table(tbl_b, budget_bytes=256 * 1024)
        assert c_b is not None
        with pytest.raises(ValueError, match="portable content fingerprint mismatch"):
            load_ple_hot_seed_into_cache(tbl_b, c_b, seed_a, layer_idx=1)
        # Cache remains completely clean (all kEmpty).
        assert bool(np.all(c_b.tags == _EMPTY_TAG))


# ---------------------------------------------------------------------------
# 3. Security & Corruption Fail-Closed Tests (P0-1)
# ---------------------------------------------------------------------------


def test_security_and_corruption_fail_closed_exhaustive(tmp_path: Path) -> None:
    hasher = NGramHasher(
        vocab_size=64, ngram_size=3, heads_per_ngram=2, vocab_size_base=311, vocab_divisor=16
    )
    ple_dir, prefix = _make_q4_ple_shards(tmp_path / "ple_sec", hasher, row_width=64, num_shards=2, seed=55)

    with DiskBackedShardedEmbedding(ple_dir, prefix=prefix, hasher=hasher, use_mmap=True, max_entries=0) as tbl:
        hot_ids = np.arange(0, 64, dtype=np.int64)
        valid_seed = tmp_path / "valid.qw4hot"
        build_ple_hot_seed_sidecar(tbl, hot_ids, valid_seed, layer_idx=1, block_rows=4096)
        valid_bytes = valid_seed.read_bytes()

        def _fresh_cache() -> ZipfianPackedPLECache:
            c = ZipfianPackedPLECache.for_table(tbl, budget_bytes=256 * 1024)
            assert c is not None
            return c

        # 3a. Builder rejects invalid row_ids (0xFFFFFFFF, >= row_count, negative) and misaligned block_rows.
        with pytest.raises(ValueError, match="invalid row ID"):
            build_ple_hot_seed_sidecar(tbl, np.array([0, 0xFFFFFFFF]), tmp_path / "bad1.qw4hot", layer_idx=1, block_rows=4096)
        with pytest.raises(ValueError, match="invalid row ID"):
            build_ple_hot_seed_sidecar(tbl, np.array([0, tbl.row_count]), tmp_path / "bad2.qw4hot", layer_idx=1, block_rows=4096)
        with pytest.raises(ValueError, match="invalid row ID"):
            build_ple_hot_seed_sidecar(tbl, np.array([-1, 0]), tmp_path / "bad3.qw4hot", layer_idx=1, block_rows=4096)
        with pytest.raises(ValueError, match="16 KiB alignment"):
            build_ple_hot_seed_sidecar(tbl, hot_ids, tmp_path / "bad4.qw4hot", layer_idx=1, block_rows=100)

        # 3b. Symlink rejection via O_NOFOLLOW.
        sym = tmp_path / "sym.qw4hot"
        sym.symlink_to(valid_seed)
        c = _fresh_cache()
        with pytest.raises(ValueError, match="symlink rejected"):
            load_ple_hot_seed_into_cache(tbl, c, sym, layer_idx=1)
        assert bool(np.all(c.tags == _EMPTY_TAG))

        # 3c. Directory & FIFO rejection via S_ISREG + O_NONBLOCK.
        dir_as_file = tmp_path / "dir_not_file.qw4hot"
        dir_as_file.mkdir()
        with pytest.raises(ValueError, match="regular file"):
            load_ple_hot_seed_into_cache(tbl, _fresh_cache(), dir_as_file, layer_idx=1)
        fifo_path = tmp_path / "pipe.qw4hot"
        os.mkfifo(fifo_path)
        with pytest.raises(ValueError, match="regular file"):
            load_ple_hot_seed_into_cache(tbl, _fresh_cache(), fifo_path, layer_idx=1)

        # 3d. Truncated file (< 16 KiB and partial payload).
        trunc_hdr = tmp_path / "trunc_hdr.qw4hot"
        trunc_hdr.write_bytes(valid_bytes[:4096])
        with pytest.raises(ValueError, match="truncated"):
            load_ple_hot_seed_into_cache(tbl, _fresh_cache(), trunc_hdr, layer_idx=1)
        trunc_pay = tmp_path / "trunc_pay.qw4hot"
        trunc_pay.write_bytes(valid_bytes[:-1])
        with pytest.raises(ValueError, match="file size mismatch"):
            load_ple_hot_seed_into_cache(tbl, _fresh_cache(), trunc_pay, layer_idx=1)

        # 3e. Layer index mismatch & hasher fingerprint mismatch.
        with pytest.raises(ValueError, match="layer_idx mismatch"):
            load_ple_hot_seed_into_cache(tbl, _fresh_cache(), valid_seed, layer_idx=2)
        with pytest.raises(ValueError, match="hasher_fingerprint mismatch"):
            load_ple_hot_seed_into_cache(
                tbl, _fresh_cache(), valid_seed, layer_idx=1, hasher_fingerprint=b"\xAB" * 32
            )

        # 3f. 1-byte header tamper fails header SHA-256.
        hdr_tamper = tmp_path / "hdr_tamper.qw4hot"
        bad = bytearray(valid_bytes)
        bad[200] ^= 0x80
        hdr_tamper.write_bytes(bad)
        with pytest.raises(ValueError, match="header SHA-256 mismatch"):
            load_ple_hot_seed_into_cache(tbl, _fresh_cache(), hdr_tamper, layer_idx=1)

        # 3g. 1-byte payload tamper fails per-block SHA-256 (and clears cache).
        pay_tamper = tmp_path / "pay_tamper.qw4hot"
        bad = bytearray(valid_bytes)
        bad[PLE_HOT_SEED_HEADER_BYTES + 64 * 4 + 3] ^= 0x01
        pay_tamper.write_bytes(bad)
        c = _fresh_cache()
        with pytest.raises(ValueError, match="block 0 SHA-256 mismatch"):
            load_ple_hot_seed_into_cache(tbl, c, pay_tamper, layer_idx=1)
        assert bool(np.all(c.tags == _EMPTY_TAG))

        # 3h. Tampered payload_sha256 with valid block & header SHA-256 fails payload SHA-256 check!
        bad_psha = tmp_path / "bad_payload_sha.qw4hot"
        bad = bytearray(valid_bytes)
        # payload_sha256 is at offset 128..160 in _HOT_SEED_HEADER_STRUCT.
        bad[128] ^= 0xFF
        bad[_HOT_SEED_HEADER_SHA256_OFFSET : _HOT_SEED_HEADER_SHA256_OFFSET + 32] = _ZERO_SHA256
        bad[_HOT_SEED_HEADER_SHA256_OFFSET : _HOT_SEED_HEADER_SHA256_OFFSET + 32] = hashlib.sha256(
            bad[:PLE_HOT_SEED_HEADER_BYTES]
        ).digest()
        bad_psha.write_bytes(bad)
        c = _fresh_cache()
        with pytest.raises(ValueError, match="payload SHA-256 mismatch"):
            load_ple_hot_seed_into_cache(tbl, c, bad_psha, layer_idx=1)
        assert bool(np.all(c.tags == _EMPTY_TAG))

        # 3i. Crafted validly-checksummed file with row_id == 0xFFFFFFFF (kEmpty sentinel) fails closed.
        bad_sentinel = tmp_path / "bad_sentinel.qw4hot"
        bad = bytearray(valid_bytes)
        struct.pack_into("<I", bad, PLE_HOT_SEED_HEADER_BYTES + 4 * 5, 0xFFFFFFFF)
        _recompute_qw4hot03_checksums(bad)
        bad_sentinel.write_bytes(bad)
        c = _fresh_cache()
        with pytest.raises(ValueError, match="out-of-range or 0xFFFFFFFF sentinel row_id"):
            load_ple_hot_seed_into_cache(tbl, c, bad_sentinel, layer_idx=1)
        assert bool(np.all(c.tags == _EMPTY_TAG))

        # 3j. Crafted validly-checksummed file with row_id == row_count (out of range) fails closed.
        bad_oob = tmp_path / "bad_oob.qw4hot"
        bad = bytearray(valid_bytes)
        struct.pack_into("<I", bad, PLE_HOT_SEED_HEADER_BYTES + 4 * 3, tbl.row_count)
        _recompute_qw4hot03_checksums(bad)
        bad_oob.write_bytes(bad)
        c = _fresh_cache()
        with pytest.raises(ValueError, match="out-of-range or 0xFFFFFFFF sentinel row_id"):
            load_ple_hot_seed_into_cache(tbl, c, bad_oob, layer_idx=1)
        assert bool(np.all(c.tags == _EMPTY_TAG))

        # 3k. Crafted validly-checksummed file where canary row 0 payload differs from live table
        #     (passes header SHA, block SHA, payload SHA, portable fingerprint, AND row_id bounds!)
        #     -> caught independently by K >= 8 canary spot-check and clears cache cleanly!
        bad_canary = tmp_path / "bad_canary.qw4hot"
        bad = bytearray(valid_bytes)
        bad[PLE_HOT_SEED_HEADER_BYTES + 64 * 4] ^= 0x55  # Row 0 is always a canary!
        _recompute_qw4hot03_checksums(bad)
        bad_canary.write_bytes(bad)
        c = _fresh_cache()
        with pytest.raises(ValueError, match="canary row 0 payload mismatch"):
            load_ple_hot_seed_into_cache(tbl, c, bad_canary, layer_idx=1)
        assert bool(np.all(c.tags == _EMPTY_TAG))

        # 3l. Auto-discover wrapper logs warning and returns None, whereas explicit raises ValueError.
        warn_list: list[str] = []
        assert (
            load_preseeded_ple_cache(
                tbl,
                budget_bytes=256 * 1024,
                hot_seed_path=bad_canary,
                layer_idx=1,
                explicit=False,
                warn_out=warn_list,
            )
            is None
        )
        assert len(warn_list) == 1 and "canary row" in warn_list[0]
        with pytest.raises(ValueError, match="canary row"):
            load_preseeded_ple_cache(
                tbl,
                budget_bytes=256 * 1024,
                hot_seed_path=bad_canary,
                layer_idx=1,
                explicit=True,
            )


# ---------------------------------------------------------------------------
# 4. 8 GB 32 MiB Tail-Seek Cap (P1-2)
# ---------------------------------------------------------------------------


def test_small_cache_tail_seek_35pct_cap_and_per_block_sha256(tmp_path: Path) -> None:
    # 3 blocks of 4096 rows = 12,000 rows (`row_width=64` -> `row_stride=40`, `4096 * 44 = 180,224 = 11 * 16384`).
    hasher = NGramHasher(
        vocab_size=64, ngram_size=3, heads_per_ngram=2, vocab_size_base=3200, vocab_divisor=16
    )
    assert hasher.row_count >= 12_500
    ple_dir, prefix = _make_q4_ple_shards(tmp_path / "ple_tail", hasher, row_width=64, num_shards=3, seed=88)

    with DiskBackedShardedEmbedding(ple_dir, prefix=prefix, hasher=hasher, use_mmap=True, max_entries=0) as tbl:
        # 12,000 distinct rows ordered coldest (0) -> hottest (11,999).
        hot_ids = np.arange(0, 12_000, dtype=np.int64)
        seed_path = tmp_path / "tail_seed.qw4hot"
        build_ple_hot_seed_sidecar(tbl, hot_ids, seed_path, layer_idx=1, block_rows=4096)

        # Size cache to ~10,000 capacity_rows -> int(0.35 * capacity_rows) = 3,500 rows (< 3,808 in block 2!).
        # That forces `start_row = 12000 - 3500 = 8500`, `first_block = 8500 // 4096 = 2` (skips blocks 0 and 1!).
        target_sets = 2500  # 10,000 capacity_rows -> 3,500 max_seed_rows
        small_budget = 4096 + target_sets * 4 * (tbl.row_stride + 5)
        small_cache = ZipfianPackedPLECache.for_table(tbl, budget_bytes=small_budget)
        assert small_cache is not None
        assert small_cache.capacity_rows == 10_000

        info = load_ple_hot_seed_into_cache(tbl, small_cache, seed_path, layer_idx=1)
        assert info is not None
        assert info["blocks_total"] == 3
        assert info["first_block"] == 2
        assert info["blocks_read"] == 1
        assert info["tail_seek"] is True
        assert info["seeded_rows"] == int(DEFAULT_PLE_HOT_SEED_MAX_OCCUPANCY * small_cache.capacity_rows) == 3500
        assert info["bytes_read"] < info["file_bytes"] // 2
        assert info["canaries_verified"] == DEFAULT_PLE_HOT_SEED_CANARY_ROWS

        # Verify hottest rows [8500..11999] are present with 0.0 ULP parity, while cold rows [0..100] miss!
        hottest_probe = np.arange(11_900, 12_000, dtype=np.int64)
        cold_probe = np.arange(0, 100, dtype=np.int64)
        out_raw = np.empty((hottest_probe.size, tbl.row_stride), dtype=np.uint8)
        miss_hot = small_cache.probe_into(hottest_probe, out_raw)
        assert miss_hot.size == 0
        miss_cold = small_cache.probe_into(cold_probe, out_raw)
        assert miss_cold.size == cold_probe.size

        # 0.0 ULP bit-exact check on hottest tail rows.
        ref_hot = tbl.lookup_rows_cpu(hottest_probe, packed_cache=None)
        got_hot = tbl.lookup_rows_cpu(hottest_probe, packed_cache=small_cache)
        np.testing.assert_array_equal(got_hot, ref_hot)

        # Tampering 1 byte in block 2 (hottest tail) MUST still fail closed via per-block SHA-256
        # even though skipped blocks 0 and 1 are never read!
        tail_tamper = tmp_path / "tail_tamper.qw4hot"
        bad = bytearray(seed_path.read_bytes())
        bad[-1] ^= 0x01
        tail_tamper.write_bytes(bad)
        c2 = ZipfianPackedPLECache.for_table(tbl, budget_bytes=small_budget)
        assert c2 is not None
        with pytest.raises(ValueError, match="block 2 SHA-256 mismatch"):
            load_ple_hot_seed_into_cache(tbl, c2, tail_tamper, layer_idx=1)
        assert bool(np.all(c2.tags == _EMPTY_TAG))

    # Verify exact 8 GB 32 MiB Mac geometry math on Qwen4-35B-A3B (`row_stride = 80`, `261,947` rows).
    q4_32m_sets = ((32 << 20) - 4096) // (4 * (80 + 5))
    q4_32m_cap = q4_32m_sets * 4
    q4_32m_seed = min(PLE_HOT_SEED_DEFAULT_MAX_ROWS, int(0.35 * q4_32m_cap))
    q4_first_blk = (PLE_HOT_SEED_DEFAULT_MAX_ROWS - q4_32m_seed) // PLE_HOT_SEED_DEFAULT_BLOCK_ROWS
    q4_tail_bytes = PLE_HOT_SEED_HEADER_BYTES + (
        PLE_HOT_SEED_DEFAULT_MAX_ROWS - q4_first_blk * PLE_HOT_SEED_DEFAULT_BLOCK_ROWS
    ) * 84
    assert 135_000 <= q4_32m_seed <= int(0.35 * q4_32m_cap)
    assert q4_first_blk >= 15
    assert q4_tail_bytes < 12_000_000  # Strictly < 12 MB I/O on 8 GB Mac!


# ---------------------------------------------------------------------------
# 5. Auto-skip (`DeviceResidentShardedPLE`, `ple_cache_bytes=0`, non-Q4)
#    + Auto-discover warn-and-drop vs explicit `ValueError`
# ---------------------------------------------------------------------------


def test_load_qwen4_model_autoskip_and_autodiscover_vs_explicit(tmp_path: Path) -> None:
    ckpt_dir, _cfg, hasher = _make_tiny_qwen4_checkpoint(tmp_path / "ckpt_q4", seed=123)
    # Build valid auto-discovered sidecar inside ckpt_dir.
    with DiskBackedShardedEmbedding(
        sorted(ckpt_dir.glob("ple-*.safetensors")),
        prefix="language_model.model.layers.1.ple.ple_embedding.ngram_embedding",
        hasher=hasher,
        use_mmap=True,
        row_width=64,
        scale_quantized=False,
        max_entries=0,
    ) as tbl:
        hot_ids = np.arange(0, 64, dtype=np.int64)
        auto_seed = ckpt_dir / ple_hot_seed_filename(1)
        build_ple_hot_seed_sidecar(tbl, hot_ids, auto_seed, layer_idx=1, block_rows=4096)

    # 5a. Auto-skip when DeviceResidentShardedPLE is active (`ple_mmap="off"`).
    m_res = load_qwen4_model(ckpt_dir, ple_mmap="off")
    try:
        assert isinstance(m_res.ple_embeddings[1], DeviceResidentShardedPLE)
        assert m_res._preseeded_ple_caches == {}
    finally:
        m_res.close()

    # 5b. Auto-skip when `ple_cache_bytes == 0`.
    m_zero = load_qwen4_model(ckpt_dir, ple_mmap="on", ple_cache_bytes=0)
    try:
        assert isinstance(m_zero.ple_embeddings[1], DiskBackedShardedEmbedding)
        assert m_zero._preseeded_ple_caches == {}
        tok = SimpleNamespace(eos_token_id=0, endoftext_id=0, vocab_size=64)
        with FastQwen4Engine(model=m_zero, tokenizer=tok, prefix_cache_mb=0) as eng_zero:
            assert eng_zero._get_ple_packed_caches() == {}
            roll_zero = FastQwen4RollingEngine(eng_zero, b_slots=1, prefix_budget_bytes=0)
            assert roll_zero.ple_packed_caches == {}
    finally:
        m_zero.close()

    # 5c. Auto-skip on non-Q4 (BF16) PLE checkpoint even if a sidecar file sits in model dir.
    ckpt_bf16, _, _ = _make_tiny_qwen4_checkpoint(
        tmp_path / "ckpt_bf16", ple_bf16_only=True, seed=124
    )
    (ckpt_bf16 / ple_hot_seed_filename(1)).write_bytes(b"corrupt")
    m_bf16 = load_qwen4_model(ckpt_bf16, ple_mmap="on")
    try:
        assert not m_bf16.ple_embeddings[1]._all_q4
        assert m_bf16._preseeded_ple_caches == {}
    finally:
        m_bf16.close()

    # 5d. Auto-discovered corrupt sidecar logs warning + returns clean model without preseeded cache.
    corrupt_bytes = bytearray(auto_seed.read_bytes())
    corrupt_bytes[-1] ^= 0xFF
    bad_explicit = tmp_path / "bad_explicit.qw4hot"
    bad_explicit.write_bytes(corrupt_bytes)
    auto_seed.write_bytes(corrupt_bytes)

    with pytest.warns(UserWarning, match="Ignoring invalid PLE hot-seed sidecar"):
        m_warn = load_qwen4_model(ckpt_dir, ple_mmap="on", ple_cache_bytes=256 * 1024)
    try:
        assert m_warn._preseeded_ple_caches == {}
    finally:
        m_warn.close()

    # 5e. Explicit corrupt `ple_hot_seed_path` fails closed with ValueError (and leaves zero dangling threads).
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_qwen4_model(
            ckpt_dir,
            ple_mmap="on",
            ple_cache_bytes=256 * 1024,
            ple_hot_seed_path=bad_explicit,
        )
    assert not any(t.name == "fast-qwen4-ple-hot-seed" for t in threading.enumerate())


# ---------------------------------------------------------------------------
# 6. Async Boot-Overlap, Cancellation, Single-Ref Adoption, & Shed Cleanup (P0-3)
# ---------------------------------------------------------------------------


def test_async_boot_overlap_single_ref_adoption_and_memory_shed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt_dir, _cfg, hasher = _make_tiny_qwen4_checkpoint(tmp_path / "ckpt_async", seed=303)
    with DiskBackedShardedEmbedding(
        sorted(ckpt_dir.glob("ple-*.safetensors")),
        prefix="language_model.model.layers.1.ple.ple_embedding.ngram_embedding",
        hasher=hasher,
        use_mmap=True,
        row_width=64,
        scale_quantized=False,
        max_entries=0,
    ) as tbl:
        hot_ids = np.arange(0, 80, dtype=np.int64)
        seed_path = ckpt_dir / ple_hot_seed_filename(1)
        build_ple_hot_seed_sidecar(tbl, hot_ids, seed_path, layer_idx=1, block_rows=4096)

    # Instrument to verify seeding runs on a background thread concurrently with `mx.load`
    # and joins BEFORE `load_qwen4_model` returns.
    seed_started = threading.Event()
    allow_seed_finish = threading.Event()
    seed_thread_ids: list[int] = []
    main_tid = threading.get_ident()
    overlapped_during_mx_load = False

    real_load_into = ple_mod.load_ple_hot_seed_into_cache
    real_mx_load = mx.load

    def _spy_load_into(*args: Any, **kwargs: Any) -> Any:
        seed_thread_ids.append(threading.get_ident())
        seed_started.set()
        assert allow_seed_finish.wait(timeout=5.0)
        return real_load_into(*args, **kwargs)

    def _spy_mx_load(path: str) -> Any:
        nonlocal overlapped_during_mx_load
        if seed_started.wait(timeout=5.0):
            overlapped_during_mx_load = True
            allow_seed_finish.set()
        return real_mx_load(path)

    with monkeypatch.context() as mp:
        mp.setattr(ple_mod, "load_ple_hot_seed_into_cache", _spy_load_into)
        mp.setattr(mx, "load", _spy_mx_load)
        model = load_qwen4_model(ckpt_dir, ple_mmap="on", ple_cache_bytes=256 * 1024)

    try:
        assert overlapped_during_mx_load is True
        assert len(seed_thread_ids) == 1 and seed_thread_ids[0] != main_tid
        assert not any(t.name == "fast-qwen4-ple-hot-seed" for t in threading.enumerate())
        assert 1 in model._preseeded_ple_caches
        preseeded = model._preseeded_ple_caches[1]
        assert isinstance(preseeded, ZipfianPackedPLECache)
        assert int(np.count_nonzero(preseeded.tags != _EMPTY_TAG)) == 80

        # Single-reference adoption in FastQwen4Engine._get_ple_packed_caches()!
        tok = SimpleNamespace(eos_token_id=0, endoftext_id=0, vocab_size=64)
        eng = FastQwen4Engine(model=model, tokenizer=tok, prefix_cache_mb=0)
        try:
            adopted = eng._get_ple_packed_caches()
            assert adopted[1] is preseeded
            # Popped from model so ONLY engine holds the reference (zero duplicate 64 MiB)!
            assert model._preseeded_ple_caches == {}
            assert eng._get_ple_packed_caches()[1] is preseeded

            # FastQwen4RollingEngine shares the exact same cache object (`is` identity).
            rolling = FastQwen4RollingEngine(eng, b_slots=2, prefix_budget_bytes=0)
            assert rolling.ple_packed_caches[1] is preseeded
            eng._rolling_cache[(2, "fp32")] = rolling

            # Probe verifies seeded rows hit immediately with 0 misses.
            probe_out = np.empty((80, model.ple_embeddings[1].row_stride), dtype=np.uint8)
            preseeded.hits = preseeded.misses = 0
            misses = preseeded.probe_into(np.arange(0, 80, dtype=np.int64), probe_out)
            assert misses.size == 0 and preseeded.hits == 80

            # Memory shed clears `preseeded` tags to kEmpty AND drops refs in engine & rolling!
            eng._on_memory_shed()
            assert eng._ple_packed_caches is None
            assert rolling.ple_packed_caches == {}
            assert bool(np.all(preseeded.tags == _EMPTY_TAG))
            assert preseeded.hits == 0 and preseeded.misses == 0 and preseeded.inserts == 0

            # Rolling cleanly re-adopts fresh shared cache on demand after memory shed.
            re_adopted = rolling._active_ple_packed_caches()
            assert 1 in re_adopted and re_adopted[1] is eng._get_ple_packed_caches()[1]
            assert re_adopted[1] is not preseeded
        finally:
            eng.close()
            assert eng._ple_packed_caches is None
    finally:
        model.close()


def test_async_boot_overlap_cancels_and_joins_before_model_close_on_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt_dir, _cfg, hasher = _make_tiny_qwen4_checkpoint(tmp_path / "ckpt_cancel", seed=404)
    with DiskBackedShardedEmbedding(
        sorted(ckpt_dir.glob("ple-*.safetensors")),
        prefix="language_model.model.layers.1.ple.ple_embedding.ngram_embedding",
        hasher=hasher,
        use_mmap=True,
        row_width=64,
        scale_quantized=False,
        max_entries=0,
    ) as tbl:
        build_ple_hot_seed_sidecar(
            tbl,
            np.arange(0, 64, dtype=np.int64),
            ckpt_dir / ple_hot_seed_filename(1),
            layer_idx=1,
            block_rows=4096,
        )

    events: list[str] = []
    seed_entered = threading.Event()
    saw_cancel = False
    real_load_into = ple_mod.load_ple_hot_seed_into_cache
    real_close = Qwen4LanguageModel.close

    def _blocking_load_into(*args: Any, **kwargs: Any) -> Any:
        nonlocal saw_cancel
        cancel_ev = kwargs.get("cancel_event")
        assert cancel_ev is not None
        seed_entered.set()
        # Wait until main thread fails and signals cancellation before proceeding.
        saw_cancel = cancel_ev.wait(timeout=5.0)
        events.append("seed_exiting_on_cancel")
        return real_load_into(*args, **kwargs)

    def _failing_mx_load(_path: str) -> Any:
        assert seed_entered.wait(timeout=5.0)
        events.append("mx_load_boom")
        raise RuntimeError("injected shard load failure")

    def _spy_close(self: Qwen4LanguageModel) -> None:
        events.append("model_close")
        return real_close(self)

    with monkeypatch.context() as mp:
        mp.setattr(ple_mod, "load_ple_hot_seed_into_cache", _blocking_load_into)
        mp.setattr(mx, "load", _failing_mx_load)
        mp.setattr(Qwen4LanguageModel, "close", _spy_close)
        with pytest.raises(RuntimeError, match="injected shard load failure"):
            load_qwen4_model(ckpt_dir, ple_mmap="on", ple_cache_bytes=256 * 1024)

    assert saw_cancel is True
    # Background thread MUST finish and join BEFORE `model.close()` closes PLE file descriptors!
    assert events == ["mx_load_boom", "seed_exiting_on_cancel", "model_close"]
    assert not any(t.name == "fast-qwen4-ple-hot-seed" for t in threading.enumerate())


def test_model_close_clears_unadopted_preseeded_ple_caches(tmp_path: Path) -> None:
    ckpt_dir, _cfg, hasher = _make_tiny_qwen4_checkpoint(tmp_path / "ckpt_close", seed=505)
    with DiskBackedShardedEmbedding(
        sorted(ckpt_dir.glob("ple-*.safetensors")),
        prefix="language_model.model.layers.1.ple.ple_embedding.ngram_embedding",
        hasher=hasher,
        use_mmap=True,
        row_width=64,
        scale_quantized=False,
        max_entries=0,
    ) as tbl:
        build_ple_hot_seed_sidecar(
            tbl,
            np.arange(0, 48, dtype=np.int64),
            ckpt_dir / ple_hot_seed_filename(1),
            layer_idx=1,
            block_rows=4096,
        )

    model = load_qwen4_model(ckpt_dir, ple_mmap="on", ple_cache_bytes=256 * 1024)
    pc = model._preseeded_ple_caches[1]
    assert int(np.count_nonzero(pc.tags != _EMPTY_TAG)) == 48
    model.close()
    assert model._preseeded_ple_caches == {}
    assert bool(np.all(pc.tags == _EMPTY_TAG))


# ---------------------------------------------------------------------------
# 7. CLI `build-ple-hot-seed` helper & `--ple-hot-seed` forwarding
# ---------------------------------------------------------------------------


def test_cli_build_ple_hot_seed_and_flag_forwarding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ckpt_dir, _cfg, _hasher = _make_tiny_qwen4_checkpoint(tmp_path / "ckpt_cli", seed=606)
    ids_path = tmp_path / "hot_ids.npy"
    np.save(ids_path, np.arange(0, 40, dtype=np.int64))
    out_seed = tmp_path / "custom_cli.qw4hot"

    rc = cli_module.main(
        [
            "build-ple-hot-seed",
            "--model",
            str(ckpt_dir),
            "--hot-ids",
            str(ids_path),
            "--output",
            str(out_seed),
            "--block-rows",
            "4096",
        ]
    )
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert Path(report["output"]) == out_seed
    assert report["layer_idx"] == 1
    assert report["num_rows"] == 40
    assert report["header_bytes"] == 16384
    assert report["strictly_le_22_02_mb"] is True
    assert out_seed.is_file()

    # Load model with the CLI-built sidecar directly!
    model = load_qwen4_model(
        ckpt_dir, ple_mmap="on", ple_cache_bytes=256 * 1024, ple_hot_seed_path=out_seed
    )
    try:
        assert 1 in model._preseeded_ple_caches
        assert int(np.count_nonzero(model._preseeded_ple_caches[1].tags != _EMPTY_TAG)) == 40
    finally:
        model.close()

    # Verify `--ple-hot-seed` forwards to FastQwen4Engine without breaking default kwargs.
    import fast_qwen4.engine as eng_mod

    seen: list[dict[str, Any]] = []

    class _SpyEng:
        def __init__(self, **kwargs: Any) -> None:
            seen.append(kwargs)

        def generate(self, prompt: str, **_kw: Any) -> SimpleNamespace:
            return SimpleNamespace(text=f"ok:{prompt}", finish_reason="stop")

        def close(self) -> None:
            pass

    monkeypatch.setattr(eng_mod, "FastQwen4Engine", _SpyEng)
    assert cli_module.main(["generate", "hi", "--ple-hot-seed", str(out_seed)]) == 0
    assert seen[-1]["ple_hot_seed_path"] == str(out_seed)


# ---------------------------------------------------------------------------
# 8. Blind-Review Regression Guards (P1-1, P1-2, P2-3, P2-4, NIT-5)
# ---------------------------------------------------------------------------


def test_p1_block_rows_dos_ceiling_zero_oom_and_noncanonical_flags(tmp_path: Path) -> None:
    """[P1-1 + NIT-5] Crafted 17 KiB QW4HOT03 with block_rows=0xFFFF0000 (>12 MiB) & non-canonical flags fail closed."""
    hasher = NGramHasher(
        vocab_size=64, ngram_size=3, heads_per_ngram=2, vocab_size_base=311, vocab_divisor=16
    )
    ple_dir, prefix = _make_q4_ple_shards(tmp_path / "ple_dos", hasher, row_width=64, num_shards=2, seed=707)

    with DiskBackedShardedEmbedding(ple_dir, prefix=prefix, hasher=hasher, use_mmap=True, max_entries=0) as tbl:
        base_seed = tmp_path / "base.qw4hot"
        build_ple_hot_seed_sidecar(tbl, np.arange(0, 10, dtype=np.int64), base_seed, layer_idx=1, block_rows=4096)
        raw = base_seed.read_bytes()
        assert len(raw) == 16384 + 10 * (4 + tbl.row_stride) < 17 * 1024

        # Craft validly-checksummed 17 KiB file with block_rows = 0xFFFF0000 (divisible by 16384, ~189 GB stride!).
        dos_bytes = bytearray(raw)
        struct.pack_into("<I", dos_bytes, 16, 0xFFFF0000)  # block_rows field at byte offset 16
        _recompute_qw4hot03_checksums(dos_bytes)
        dos_seed = tmp_path / "dos_block_rows.qw4hot"
        dos_seed.write_bytes(dos_bytes)

        c = ZipfianPackedPLECache.for_table(tbl, budget_bytes=256 * 1024)
        assert c is not None
        with pytest.raises(ValueError, match="exceeds 12 MiB aligned DMA ceiling"):
            load_ple_hot_seed_into_cache(tbl, c, dos_seed, layer_idx=1)
        assert bool(np.all(c.tags == _EMPTY_TAG))

        # Auto-discover (explicit=False) warns and drops cleanly with zero OOM!
        warns: list[str] = []
        assert (
            load_preseeded_ple_cache(
                tbl,
                budget_bytes=256 * 1024,
                hot_seed_path=dos_seed,
                layer_idx=1,
                explicit=False,
                warn_out=warns,
            )
            is None
        )
        assert len(warns) == 1 and "12 MiB" in warns[0]

        # Explicit wrapper raises ValueError.
        with pytest.raises(ValueError, match="12 MiB"):
            load_preseeded_ple_cache(
                tbl,
                budget_bytes=256 * 1024,
                hot_seed_path=dos_seed,
                layer_idx=1,
                explicit=True,
            )

        # [NIT-5] Non-canonical uint32 boolean flags (value 2) rejected fail-closed!
        bad_flags = bytearray(raw)
        struct.pack_into("<I", bad_flags, 52, 2)  # scale_quantized field at offset 52
        _recompute_qw4hot03_checksums(bad_flags)
        bad_flags_path = tmp_path / "bad_flags.qw4hot"
        bad_flags_path.write_bytes(bad_flags)
        with pytest.raises(ValueError, match="non-canonical boolean flags"):
            load_ple_hot_seed_into_cache(tbl, c, bad_flags_path, layer_idx=1)


def test_p1_zeroed_hdr_hasher_fp_fails_closed_against_explicit_and_live_hasher(
    tmp_path: Path,
) -> None:
    """[P1-2] Zeroed hdr_hasher_fp (0x00*32) fails closed unless BOTH explicit_hasher_fp and table.hasher are None."""
    hasher = NGramHasher(
        vocab_size=64, ngram_size=3, heads_per_ngram=2, vocab_size_base=311, vocab_divisor=16
    )
    ple_dir, prefix = _make_q4_ple_shards(tmp_path / "ple_zfp", hasher, row_width=64, num_shards=2, seed=708)

    with DiskBackedShardedEmbedding(ple_dir, prefix=prefix, hasher=hasher, use_mmap=True, max_entries=0) as tbl_h, \
         DiskBackedShardedEmbedding(ple_dir, prefix=prefix, hasher=None, use_mmap=True, max_entries=0) as tbl_noh:
        zero_seed = tmp_path / "zero_hasher_fp.qw4hot"
        # Build explicitly with 32 zero bytes in hasher_fingerprint.
        build_ple_hot_seed_sidecar(
            tbl_noh,
            np.arange(0, 32, dtype=np.int64),
            zero_seed,
            layer_idx=1,
            block_rows=4096,
            hasher_fingerprint=_ZERO_SHA256,
        )

        # 1. Fails closed against live table.hasher (even when explicit hasher_fingerprint=None)!
        c_h = ZipfianPackedPLECache.for_table(tbl_h, budget_bytes=256 * 1024)
        assert c_h is not None
        with pytest.raises(ValueError, match="hasher_fingerprint mismatch against live table hasher"):
            load_ple_hot_seed_into_cache(tbl_h, c_h, zero_seed, layer_idx=1)
        assert bool(np.all(c_h.tags == _EMPTY_TAG))

        # 2. Fails closed against explicit hasher_fingerprint (even when table.hasher is None)!
        c_noh = ZipfianPackedPLECache.for_table(tbl_noh, budget_bytes=256 * 1024)
        assert c_noh is not None
        with pytest.raises(ValueError, match="hasher_fingerprint mismatch"):
            load_ple_hot_seed_into_cache(
                tbl_noh,
                c_noh,
                zero_seed,
                layer_idx=1,
                hasher_fingerprint=b"\x11" * 32,
            )
        assert bool(np.all(c_noh.tags == _EMPTY_TAG))

        # 3. Succeeds ONLY when BOTH explicit_hasher_fp is None AND table.hasher is None.
        info = load_ple_hot_seed_into_cache(tbl_noh, c_noh, zero_seed, layer_idx=1)
        assert info is not None and info["seeded_rows"] == 32


@pytest.mark.parametrize("n_rows", [1, 3])
def test_tiny_num_rows_canary_selection_and_tamper_guard(tmp_path: Path, n_rows: int) -> None:
    """Tiny num_rows in {1, 3} (< 8) verifies all n_rows canaries cleanly and rejects tamper."""
    hasher = NGramHasher(
        vocab_size=64, ngram_size=3, heads_per_ngram=2, vocab_size_base=199, vocab_divisor=16
    )
    ple_dir, prefix = _make_q4_ple_shards(
        tmp_path / f"ple_tiny_{n_rows}", hasher, row_width=64, num_shards=2, seed=709 + n_rows
    )
    with DiskBackedShardedEmbedding(ple_dir, prefix=prefix, hasher=hasher, use_mmap=True, max_entries=0) as tbl:
        hot_ids = np.arange(5, 5 + n_rows, dtype=np.int64)
        seed_path = tmp_path / f"tiny_{n_rows}.qw4hot"
        build_ple_hot_seed_sidecar(tbl, hot_ids, seed_path, layer_idx=1, block_rows=4096)

        c = ZipfianPackedPLECache.for_table(tbl, budget_bytes=64 * 1024)
        assert c is not None
        info = load_ple_hot_seed_into_cache(tbl, c, seed_path, layer_idx=1)
        assert info is not None
        assert info["seeded_rows"] == n_rows
        assert info["canaries_verified"] == n_rows
        assert info["payload_sha256_verified"] is True

        ref = tbl.lookup_rows_cpu(hot_ids, packed_cache=None)
        c.hits = c.misses = 0
        got = tbl.lookup_rows_cpu(hot_ids, packed_cache=c)
        np.testing.assert_array_equal(got, ref)
        assert c.hits == n_rows and c.misses == 0

        # Tampering row 0 payload (with recomputed checksums) still fails canary spot-check.
        bad = bytearray(seed_path.read_bytes())
        bad[PLE_HOT_SEED_HEADER_BYTES + n_rows * 4] ^= 0x3C
        _recompute_qw4hot03_checksums(bad)
        bad_path = tmp_path / f"tiny_bad_{n_rows}.qw4hot"
        bad_path.write_bytes(bad)
        c2 = ZipfianPackedPLECache.for_table(tbl, budget_bytes=64 * 1024)
        assert c2 is not None
        with pytest.raises(ValueError, match="canary row"):
            load_ple_hot_seed_into_cache(tbl, c2, bad_path, layer_idx=1)
        assert bool(np.all(c2.tags == _EMPTY_TAG))


def test_multiblock_tail_seek_crossing_boundary_and_block0_local_skip(tmp_path: Path) -> None:
    """Verify multi-block tail-seek across blocks 1..2 (`first_block=1`) AND `first_block=0` with `local_skip > 0`."""
    hasher = NGramHasher(
        vocab_size=64, ngram_size=3, heads_per_ngram=2, vocab_size_base=3200, vocab_divisor=16
    )
    ple_dir, prefix = _make_q4_ple_shards(tmp_path / "ple_mb", hasher, row_width=64, num_shards=3, seed=711)

    with DiskBackedShardedEmbedding(ple_dir, prefix=prefix, hasher=hasher, use_mmap=True, max_entries=0) as tbl:
        hot_ids = np.arange(0, 12_000, dtype=np.int64)
        seed_path = tmp_path / "mb.qw4hot"
        build_ple_hot_seed_sidecar(tbl, hot_ids, seed_path, layer_idx=1, block_rows=4096)

        # Case A: `first_block = 1` of 3 blocks (crosses block 1 -> block 2 boundary!).
        # Target capacity_rows = 17_200 -> int(0.35 * 17_200) = 6_020 -> start_row = 5_980 -> first_block = 1, local_skip = 1884.
        sets_a = 4300  # 17_200 capacity_rows
        budget_a = 4096 + sets_a * 4 * (tbl.row_stride + 5)
        c_a = ZipfianPackedPLECache.for_table(tbl, budget_bytes=budget_a)
        assert c_a is not None
        info_a = load_ple_hot_seed_into_cache(tbl, c_a, seed_path, layer_idx=1)
        assert info_a is not None
        assert info_a["blocks_total"] == 3
        assert info_a["first_block"] == 1
        assert info_a["blocks_read"] == 2
        assert info_a["tail_seek"] is True
        assert info_a["payload_sha256_verified"] is False
        assert info_a["seeded_rows"] == 6020
        assert info_a["canaries_verified"] == DEFAULT_PLE_HOT_SEED_CANARY_ROWS

        out_buf = np.empty((64, tbl.row_stride), dtype=np.uint8)
        # Rows inside block 1 BEFORE local_skip (`[4096..4160)`) were NEVER inserted -> 100% miss;
        # rows right after local_skip (`[5980..6044)`) were inserted (`>= 85%` survive 4-way set collisions),
        # and hottest tail rows in block 2 (`[11936..12000)`) were inserted last -> 100% hit!
        assert c_a.inserts == 6020
        assert c_a.probe_into(np.arange(4096, 4160, dtype=np.int64), out_buf).size == 64
        assert c_a.probe_into(np.arange(5980, 6044, dtype=np.int64), out_buf).size <= 8
        assert c_a.probe_into(np.arange(11_936, 12_000, dtype=np.int64), out_buf).size == 0

        # Tampering 1 byte in block 1 (before local_skip!) STILL fails block 1 SHA-256!
        bad_blk1 = bytearray(seed_path.read_bytes())
        bad_blk1[PLE_HOT_SEED_HEADER_BYTES + 4096 * (4 + tbl.row_stride) + 12] ^= 0x01
        bad_blk1_path = tmp_path / "bad_blk1.qw4hot"
        bad_blk1_path.write_bytes(bad_blk1)
        c_a2 = ZipfianPackedPLECache.for_table(tbl, budget_bytes=budget_a)
        assert c_a2 is not None
        with pytest.raises(ValueError, match="block 1 SHA-256 mismatch"):
            load_ple_hot_seed_into_cache(tbl, c_a2, bad_blk1_path, layer_idx=1)
        assert bool(np.all(c_a2.tags == _EMPTY_TAG))

        # Case B: `first_block == 0` with `local_skip > 0`!
        # Target capacity_rows = 28_600 -> int(0.35 * 28_600) = 10_010 -> start_row = 1_990 -> first_block = 0, local_skip = 1990.
        sets_b = 7150  # 28_600 capacity_rows
        budget_b = 4096 + sets_b * 4 * (tbl.row_stride + 5)
        c_b = ZipfianPackedPLECache.for_table(tbl, budget_bytes=budget_b)
        assert c_b is not None
        info_b = load_ple_hot_seed_into_cache(tbl, c_b, seed_path, layer_idx=1)
        assert info_b is not None
        assert info_b["first_block"] == 0
        assert info_b["blocks_read"] == 3
        assert info_b["tail_seek"] is False
        assert info_b["payload_sha256_verified"] is True
        assert info_b["seeded_rows"] == 10_010
        assert c_b.inserts == 10_010
        assert c_b.probe_into(np.arange(0, 64, dtype=np.int64), out_buf).size == 64
        assert c_b.probe_into(np.arange(1990, 2054, dtype=np.int64), out_buf).size <= 8
        assert c_b.probe_into(np.arange(11_936, 12_000, dtype=np.int64), out_buf).size == 0


def test_p2_explicit_hot_seed_error_aborts_shard_loading_fail_fast_and_negative_key_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """[P2-4 + NIT-5] Explicit hot-seed failure aborts before loading remaining shards; negative mapping key rejected."""
    ckpt_dir, _cfg, _hasher = _make_tiny_qwen4_checkpoint(tmp_path / "ckpt_ff", seed=712)

    # [NIT-5] Negative layer key in ple_hot_seed_path mapping fails eagerly with ValueError.
    with pytest.raises(ValueError, match="non-negative ints"):
        load_qwen4_model(
            ckpt_dir,
            ple_mmap="on",
            ple_hot_seed_path={-1: tmp_path / "nope.qw4hot"},
        )

    # [P2-4] Explicit missing/corrupt hot-seed path aborts BEFORE loading second shard!
    bad_seed = tmp_path / "corrupt_ff.qw4hot"
    bad_seed.write_bytes(b"short-corrupt")

    worker_failed = threading.Event()
    loaded_shards: list[str] = []
    real_load_preseeded = ple_mod.load_preseeded_ple_cache
    real_mx_load = mx.load

    def _spy_preseeded(*args: Any, **kwargs: Any) -> Any:
        try:
            return real_load_preseeded(*args, **kwargs)
        finally:
            worker_failed.set()

    def _spy_mx_load(path: str) -> Any:
        # Wait until background worker has finished failing before letting shard 0 finish
        # so the very next shard iteration (or shard 0 itself) observes `ple_seed_error`.
        assert worker_failed.wait(timeout=5.0)
        loaded_shards.append(Path(path).name)
        return real_mx_load(path)

    import fast_qwen4._checkpoint as ckpt_mod

    with monkeypatch.context() as mp:
        mp.setattr(ckpt_mod, "load_preseeded_ple_cache", _spy_preseeded)
        mp.setattr(mx, "load", _spy_mx_load)
        with pytest.raises(ValueError, match="truncated"):
            load_qwen4_model(
                ckpt_dir,
                ple_mmap="on",
                ple_cache_bytes=256 * 1024,
                ple_hot_seed_path=bad_seed,
            )

    # Checkpoint has 2 shards (`text-0.safetensors`, `text-1.safetensors`); abort happened before loading shard 1!
    assert len(loaded_shards) < 2
    assert "text-1.safetensors" not in loaded_shards
    assert not any(t.name == "fast-qwen4-ple-hot-seed" for t in threading.enumerate())


def test_p2_magicmock_ple_cache_bytes_budget_adoption_guard_and_explicit_rolling_share(
    tmp_path: Path,
) -> None:
    """[P2-3] MagicMock `_ple_cache_bytes` falls back cleanly, oversized preseeded cache is rejected, and matching explicit rolling budget shares."""
    ckpt_dir, _cfg, hasher = _make_tiny_qwen4_checkpoint(tmp_path / "ckpt_p23", seed=713)
    with DiskBackedShardedEmbedding(
        sorted(ckpt_dir.glob("ple-*.safetensors")),
        prefix="language_model.model.layers.1.ple.ple_embedding.ngram_embedding",
        hasher=hasher,
        use_mmap=True,
        row_width=64,
        scale_quantized=False,
        max_entries=0,
    ) as tbl:
        seed_path = ckpt_dir / ple_hot_seed_filename(1)
        build_ple_hot_seed_sidecar(tbl, np.arange(0, 48, dtype=np.int64), seed_path, layer_idx=1, block_rows=4096)

    tok = SimpleNamespace(eos_token_id=0, endoftext_id=0, vocab_size=64)

    # 1. MagicMock `_ple_cache_bytes` does NOT coerce via int() to 1 in engine or rolling!
    model = load_qwen4_model(ckpt_dir, ple_mmap="on", ple_cache_bytes=256 * 1024)
    try:
        mock_model = SimpleNamespace(
            ple_embeddings=model.ple_embeddings,
            config=model.config,
            sample_indices=None,
            active_vocab_size=model.active_vocab_size,
            _ple_cache_bytes=MagicMock(),
            _preseeded_ple_caches={},
            close=lambda: None,
        )
        eng_mock = FastQwen4Engine(model=mock_model, tokenizer=tok, prefix_cache_mb=0)
        try:
            caches = eng_mock._get_ple_packed_caches()
            assert 1 in caches
            assert caches[1].budget_bytes == recommended_ple_cache_bytes()
            roll_mock = FastQwen4RollingEngine(eng_mock, b_slots=1, prefix_budget_bytes=0)
            assert roll_mock.ple_cache_bytes == recommended_ple_cache_bytes()
            assert roll_mock.ple_packed_caches[1] is caches[1]
        finally:
            eng_mock.close()

        # 2. Oversized preseeded cache (`cand.budget_bytes > per_table`) is rejected, cleared, and replaced!
        oversized = ZipfianPackedPLECache.for_table(model.ple_embeddings[1], budget_bytes=512 * 1024)
        assert oversized is not None
        load_ple_hot_seed_into_cache(model.ple_embeddings[1], oversized, seed_path, layer_idx=1)
        assert int(np.count_nonzero(oversized.tags != _EMPTY_TAG)) == 48
        model._preseeded_ple_caches = {1: oversized}
        model._ple_cache_bytes = 128 * 1024  # Smaller than oversized's 512 KiB!
        eng_guard = FastQwen4Engine(model=model, tokenizer=tok, prefix_cache_mb=0)
        try:
            adopted = eng_guard._get_ple_packed_caches()
            assert 1 in adopted
            assert adopted[1] is not oversized
            assert adopted[1].budget_bytes == 128 * 1024
            # Rejected oversized cache was cleared cleanly.
            assert bool(np.all(oversized.tags == _EMPTY_TAG))
        finally:
            eng_guard.close()
    finally:
        model.close()

    # 3. Explicit matching `ple_cache_bytes` in FastQwen4RollingEngine shares the engine's adopted
    #    pre-seeded cache (zero duplicate unseeded allocation!), while a mismatched explicit budget
    #    does NOT trigger lazy engine allocation.
    m_share = load_qwen4_model(ckpt_dir, ple_mmap="on", ple_cache_bytes=256 * 1024)
    try:
        preseeded = m_share._preseeded_ple_caches[1]
        eng_share = FastQwen4Engine(model=m_share, tokenizer=tok, prefix_cache_mb=0)
        try:
            roll_mismatch = FastQwen4RollingEngine(
                eng_share, b_slots=1, prefix_budget_bytes=0, ple_cache_bytes=64 * 1024
            )
            assert eng_share._ple_packed_caches is None
            assert roll_mismatch.ple_packed_caches[1] is not preseeded
            assert roll_mismatch.ple_packed_caches[1].budget_bytes == 64 * 1024

            roll_match = FastQwen4RollingEngine(
                eng_share, b_slots=1, prefix_budget_bytes=0, ple_cache_bytes=256 * 1024
            )
            assert roll_match.ple_packed_caches[1] is preseeded
            assert eng_share._get_ple_packed_caches()[1] is preseeded
            assert int(np.count_nonzero(roll_match.ple_packed_caches[1].tags != _EMPTY_TAG)) == 48
        finally:
            eng_share.close()
    finally:
        m_share.close()


def test_real_engine_forwarding_cli_hottest_first_error_handling_and_pack_invariants_coexistence(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Non-mocked FastQwen4Engine forwarding + --hottest-first + CLI non-int/.npz guards + pack_invariants coexistence."""
    ckpt_dir, _cfg, _hasher = _make_tiny_qwen4_checkpoint(tmp_path / "ckpt_e2e", seed=714)
    # Write minimal tokenizer marker files so `resolve_paths().resolve_model_dir` sees a complete snapshot.
    (ckpt_dir / "tiktoken.model").write_text("", encoding="utf-8")
    (ckpt_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")

    # 1. `--hottest-first` reverses input so element 0 (row 99) lands LAST (hottest) in payload.
    hottest_first_ids = np.array([99, 88, 77, 66, 55, 44, 33, 22, 11, 1], dtype=np.int64)
    hf_ids_path = tmp_path / "hottest_first.npy"
    np.save(hf_ids_path, hottest_first_ids)
    auto_out = ckpt_dir / ple_hot_seed_filename(1)

    rc = cli_module.main(
        [
            "build-ple-hot-seed",
            "--model",
            str(ckpt_dir),
            "--hot-ids",
            str(hf_ids_path),
            "--hottest-first",
            "--block-rows",
            "4096",
        ]
    )
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert Path(report["output"]) == auto_out and auto_out.is_file()
    stored_ids = np.frombuffer(
        auto_out.read_bytes()[PLE_HOT_SEED_HEADER_BYTES : PLE_HOT_SEED_HEADER_BYTES + 10 * 4],
        dtype="<u4",
    )
    np.testing.assert_array_equal(stored_ids, hottest_first_ids[::-1].astype(np.uint32))

    # 2. Non-int `.npy` and `.npz` archive fail cleanly via argparse exit code 2 (closing NpzFile).
    float_ids_path = tmp_path / "float_ids.npy"
    np.save(float_ids_path, np.array([1.5, 2.5], dtype=np.float32))
    with pytest.raises(SystemExit) as exc_float:
        cli_module.main(
            [
                "build-ple-hot-seed",
                "--model",
                str(ckpt_dir),
                "--hot-ids",
                str(float_ids_path),
                "--block-rows",
                "4096",
            ]
        )
    assert exc_float.value.code == 2

    npz_path = tmp_path / "archive.npz"
    np.savez(npz_path, ids=np.arange(0, 10, dtype=np.int64))
    with pytest.raises(SystemExit) as exc_npz:
        cli_module.main(
            [
                "build-ple-hot-seed",
                "--model",
                str(ckpt_dir),
                "--hot-ids",
                str(npz_path),
                "--block-rows",
                "4096",
            ]
        )
    assert exc_npz.value.code == 2

    # 3. `verify_qwen4_pack_invariants` passes cleanly while `ple_hot_seed_l1.qw4hot` sits inside `ckpt_dir`!
    inv_report = verify_qwen4_pack_invariants(ckpt_dir)
    assert inv_report.passed is True
    assert inv_report.violations == []

    # 4. Real (non-mocked) `FastQwen4Engine` forwards `ple_hot_seed_path` + `ple_cache_bytes` end-to-end!
    toy_tok = SimpleNamespace(
        eos_token_id=0,
        endoftext_id=0,
        vocab_size=64,
        mapped_vocab_size=64,
    )
    with FastQwen4Engine(
        model_dir=ckpt_dir,
        tokenizer=toy_tok,
        ple_mmap="on",
        ple_cache_bytes=256 * 1024,
        ple_hot_seed_path=auto_out,
        prefix_cache_mb=0,
        load_mtp=False,
    ) as eng:
        assert 1 in eng.model._preseeded_ple_caches
        preseeded = eng.model._preseeded_ple_caches[1]
        caches = eng._get_ple_packed_caches()
        assert caches[1] is preseeded
        assert eng.model._preseeded_ple_caches == {}
        out_raw = np.empty((10, eng.model.ple_embeddings[1].row_stride), dtype=np.uint8)
        assert caches[1].probe_into(hottest_first_ids, out_raw).size == 0


# ---------------------------------------------------------------------------
# 9. [J1-1 / fs-lsdq] Corpus-to-Hot-IDs Calibration Builder + CLI Round-Trip
# ---------------------------------------------------------------------------


def _write_minimal_qwen4_tokenizer_assets(ckpt_dir: Path) -> None:
    """Write valid, minimal `tiktoken.model` + `tokenizer_config.json` loadable by `Qwen4Tokenizer`."""
    import base64

    lines = [f"{base64.b64encode(bytes([b])).decode('ascii')} {b}" for b in range(256)]
    (ckpt_dir / "tiktoken.model").write_text("\n".join(lines) + "\n", encoding="utf-8")
    specials = [
        ("<|endoftext|>", True),
        ("<|im_start|>", True),
        ("<|im_end|>", True),
        ("<think>", False),
        ("</think>", False),
        ("<tool_call>", False),
        ("</tool_call>", False),
    ]
    added = {
        str(256 + i): {
            "content": content,
            "lstrip": False,
            "normalized": False,
            "rstrip": False,
            "single_word": False,
            "special": is_special,
        }
        for i, (content, is_special) in enumerate(specials)
    }
    (ckpt_dir / "tokenizer_config.json").write_text(
        json.dumps({"added_tokens_decoder": added}, indent=2) + "\n",
        encoding="utf-8",
    )


def test_j1_1_collect_hot_ple_row_ids_streaming_balancing_bfcl_and_chat_templates(
    tmp_path: Path,
) -> None:
    """[fs-lsdq] Verify rglob streaming, <=2.5x domain cap, BFCL wrapper stripping, chat templates, and coldest-first order."""
    from fast_qwen4 import collect_hot_ple_row_ids
    from fast_qwen4.ple import DEFAULT_PLE_HOT_SEED_MAX_ROWS, PLE_HOT_SEED_DEFAULT_MAX_ROWS

    assert DEFAULT_PLE_HOT_SEED_MAX_ROWS == PLE_HOT_SEED_DEFAULT_MAX_ROWS == 261_947

    # Deterministic toy tokenizer that handles special tags when allow_special=True.
    special_map = {
        "<|im_start|>": 500,
        "<|im_end|>": 501,
        "<think>": 502,
        "</think>": 503,
        "<tool_call>": 504,
        "</tool_call>": 505,
    }

    class _ToyTokenizer:
        def encode(self, text: str, *, allow_special: bool = False) -> list[int]:
            out: list[int] = []
            i = 0
            n = len(text)
            while i < n:
                if allow_special:
                    matched = False
                    for tag, tid in special_map.items():
                        if text.startswith(tag, i):
                            out.append(tid)
                            i += len(tag)
                            matched = True
                            break
                    if matched:
                        continue
                # Split ASCII word/symbol runs cleanly into stable token IDs in [1..499].
                ch = text[i]
                if ch.isalnum() or ch == "_":
                    j = i + 1
                    while j < n and (text[j].isalnum() or text[j] == "_"):
                        j += 1
                    tok = text[i:j]
                    # Deterministic hash into [1..499]
                    h = int(hashlib.sha256(tok.encode("utf-8")).hexdigest()[:8], 16)
                    out.append(1 + (h % 499))
                    i = j
                else:
                    out.append(1 + (ord(ch) % 60))
                    i += 1
            return out

    tok = _ToyTokenizer()
    hasher = NGramHasher(
        vocab_size=600,
        ngram_size=3,
        heads_per_ngram=2,
        vocab_size_base=50_009,
        eos_token_id=0,
        vocab_divisor=16,
    )

    # 1. Streaming rglob across .txt, .py, .jsonl + domain balancing cap (<= 2.5x):
    #    - big_domain has ~2,000 tokens where `BIG_MED` repeats 4 times (score = 4 * 1.0 = 4.0)
    #      and `BIG_HOT` repeats 40 times (score = 40.0).
    #    - small_domain has ~25 tokens (~80x smaller!) where `TINY_NOISE` appears ONCE
    #      (score = 1 * 2.5 = 2.5 < 4.0 -> MUST NOT beat BIG_MED despite 80x size skew!),
    #      and `TINY_HOT` repeats 6 times (score = 6 * 2.5 = 15.0 > 4.0 -> MUST beat BIG_MED!).
    bal_dir = tmp_path / "balanced_corpus"
    (bal_dir / "big_domain").mkdir(parents=True)
    (bal_dir / "small_domain").mkdir(parents=True)
    filler_lines = [f"filler_word_{k} extra_tok_{k} pad_{k}\n" for k in range(600)]
    big_text = (
        ("BIG_HOT_A BIG_HOT_B BIG_HOT_C\n" * 40)
        + ("BIG_MED_A BIG_MED_B BIG_MED_C\n" * 4)
        + "".join(filler_lines)
    )
    (bal_dir / "big_domain" / "corpus.txt").write_text(big_text, encoding="utf-8")
    small_text = (
        "TINY_NOISE_X TINY_NOISE_Y TINY_NOISE_Z\n"
        + ("TINY_HOT_A TINY_HOT_B TINY_HOT_C\n" * 6)
    )
    (bal_dir / "small_domain" / "snippet.py").write_text(small_text, encoding="utf-8")

    ids_coldest = collect_hot_ple_row_ids(
        bal_dir,
        tok,
        hasher,
        max_rows=hasher.row_count,
        include_chat_templates=False,
        return_coldest_first=True,
    )
    assert ids_coldest.dtype == np.uint32
    assert ids_coldest.ndim == 1
    assert ids_coldest.size == np.unique(ids_coldest).size
    assert bool(np.all(ids_coldest < hasher.row_count))
    assert bool(np.all(ids_coldest != _EMPTY_TAG))

    # Compare hottest-first reversal exact equality and max_rows top-k tail slicing.
    ids_hottest = collect_hot_ple_row_ids(
        bal_dir,
        tok,
        hasher,
        max_rows=hasher.row_count,
        include_chat_templates=False,
        return_coldest_first=False,
    )
    np.testing.assert_array_equal(ids_hottest, ids_coldest[::-1])
    ids_top32 = collect_hot_ple_row_ids(
        bal_dir,
        tok,
        hasher,
        max_rows=32,
        include_chat_templates=False,
        return_coldest_first=True,
    )
    assert ids_top32.size == 32
    np.testing.assert_array_equal(ids_top32, ids_coldest[-32:])

    # Compute context-independent interior row IDs (positions >= context_len=2) via runtime hasher.hash.
    def _phrase_rows(phrase: str) -> set[int]:
        t = np.asarray(tok.encode(phrase), dtype=np.int64)
        assert t.size >= 3
        r, _ = hasher.hash(t[None, :])
        return {int(x) for x in r[:, 2:, :].reshape(-1)}

    rank_pos = {int(rid): idx for idx, rid in enumerate(ids_coldest.tolist())}
    r_big_hot = _phrase_rows("BIG_HOT_A BIG_HOT_B BIG_HOT_C")
    r_tiny_hot = _phrase_rows("TINY_HOT_A TINY_HOT_B TINY_HOT_C")
    r_big_med = _phrase_rows("BIG_MED_A BIG_MED_B BIG_MED_C")
    r_tiny_noise = _phrase_rows("TINY_NOISE_X TINY_NOISE_Y TINY_NOISE_Z")
    filler_toks = np.asarray(tok.encode("".join(filler_lines)), dtype=np.int64)
    r_filler_arr, _ = hasher.hash(filler_toks[None, :])
    r_filler = {int(x) for x in r_filler_arr.reshape(-1)}
    # Exclusive rows (disjoint across phrases and filler) verify exact relative ranking!
    ex_big_hot = r_big_hot - r_tiny_hot - r_big_med - r_tiny_noise - r_filler
    ex_tiny_hot = r_tiny_hot - r_big_hot - r_big_med - r_tiny_noise - r_filler
    ex_big_med = r_big_med - r_big_hot - r_tiny_hot - r_tiny_noise - r_filler
    ex_tiny_noise = r_tiny_noise - r_big_hot - r_tiny_hot - r_big_med - r_filler
    assert ex_big_hot and ex_tiny_hot and ex_big_med and ex_tiny_noise
    # Coldest-first -> larger index means hotter:
    # BIG_HOT (40*1.0=40) > TINY_HOT (6*2.5=15) > BIG_MED (4*1.0=4) > TINY_NOISE (1*2.5=2.5)!
    assert min(rank_pos[r] for r in ex_big_hot) > max(rank_pos[r] for r in ex_tiny_hot)
    assert min(rank_pos[r] for r in ex_tiny_hot) > max(rank_pos[r] for r in ex_big_med)
    assert min(rank_pos[r] for r in ex_big_med) > max(rank_pos[r] for r in ex_tiny_noise)

    # 2. BFCL harness wrapper stripping + negative control!
    bfcl_dir = tmp_path / "bfcl_corpus"
    bfcl_dir.mkdir()
    bfcl_rec = {
        "id": "bfcl_harness_only_id_777",
        "question": [
            [{"role": "user", "content": "real_user_prompt_alpha real_user_prompt_beta"}]
        ],
        "function": [
            {
                "name": "compute_real_metric_gamma",
                "description": "Compute real metric",
                "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}},
            }
        ],
    }
    (bfcl_dir / "tasks.jsonl").write_text(json.dumps(bfcl_rec) + "\n", encoding="utf-8")

    ids_stripped = set(
        collect_hot_ple_row_ids(
            bfcl_dir,
            tok,
            hasher,
            max_rows=5000,
            include_chat_templates=False,
            strip_bfcl_wrappers=True,
        ).tolist()
    )
    ids_unstripped = set(
        collect_hot_ple_row_ids(
            bfcl_dir,
            tok,
            hasher,
            max_rows=5000,
            include_chat_templates=False,
            strip_bfcl_wrappers=False,
        ).tolist()
    )
    wrapper_rows = _phrase_rows('"id": "bfcl_harness_only_id_777", "question":')
    content_rows = _phrase_rows("real_user_prompt_alpha real_user_prompt_beta")
    fn_rows = _phrase_rows('"name": "compute_real_metric_gamma"')
    # Real content & function schema rows are present when stripped; wrapper-exclusive rows are absent!
    assert content_rows <= ids_stripped
    assert fn_rows <= ids_stripped
    assert wrapper_rows <= ids_unstripped
    wrapper_only = wrapper_rows - content_rows - fn_rows
    assert wrapper_only  # Negative control: unstripped DOES capture wrapper rows!
    assert len(wrapper_only & ids_stripped) < len(wrapper_only)

    # 3. Chat template seed slice inclusion (`include_chat_templates=True` vs `False`)
    prose_only = tmp_path / "prose_only"
    prose_only.mkdir()
    (prose_only / "doc.md").write_text("plain markdown document about apple silicon\n", encoding="utf-8")
    ids_no_chat = set(
        collect_hot_ple_row_ids(
            prose_only, tok, hasher, max_rows=5000, include_chat_templates=False
        ).tolist()
    )
    ids_with_chat = set(
        collect_hot_ple_row_ids(
            prose_only, tok, hasher, max_rows=5000, include_chat_templates=True
        ).tolist()
    )
    # Exact runtime row IDs of `<|im_start|>assistant\n<think>` with allow_special=True!
    chat_toks = np.asarray(
        tok.encode("<|im_start|>assistant\n<think></think><tool_call></tool_call><|im_end|>", allow_special=True),
        dtype=np.int64,
    )
    chat_rows_arr, _ = hasher.hash(chat_toks[None, :])
    chat_rows_set = {int(x) for x in chat_rows_arr.reshape(-1)}
    assert len(chat_rows_set & ids_with_chat) > len(chat_rows_set & ids_no_chat)
    assert len(chat_rows_set - ids_with_chat) < len(chat_rows_set - ids_no_chat)

    # 4. Optional .parquet streaming when pyarrow is installed.
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError:
        pa = pq = None
    if pa is not None and pq is not None:
        pq_dir = tmp_path / "pq_corpus"
        pq_dir.mkdir()
        tbl_pq = pa.table({"text": ["parquet_stream_alpha parquet_stream_beta"] * 5})
        pq.write_table(tbl_pq, pq_dir / "sample.parquet")
        pq_ids = collect_hot_ple_row_ids(
            pq_dir, tok, hasher, max_rows=200, include_chat_templates=False
        )
        assert pq_ids.dtype == np.uint32 and pq_ids.size > 0
        assert _phrase_rows("parquet_stream_alpha parquet_stream_beta") <= set(pq_ids.tolist())


def test_j1_1_cli_build_ple_hot_seed_corpus_dir_roundtrip_0ulp_and_zero_mlx_help(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """[fs-lsdq] End-to-end CLI `--corpus-dir` -> QW4HOT03 -> `load_ple_hot_seed_into_cache` (0.0 ULP) + zero-MLX `--help`."""
    import subprocess
    import sys

    # 1. Zero-MLX check for `build-ple-hot-seed --help` and lazy export in `fast_qwen4`.
    repo_root = Path(__file__).resolve().parents[3]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [
            str(repo_root / "packages/fast-qwen4/src"),
            str(repo_root / "packages/fast-shared/src"),
        ]
    )
    zero_mlx_code = (
        "import sys, fast_qwen4, fast_qwen4.cli as c\n"
        "assert 'collect_hot_ple_row_ids' in fast_qwen4.__all__\n"
        "p = c.build_parser()\n"
        "try:\n"
        "    p.parse_args(['build-ple-hot-seed', '--help'])\n"
        "except SystemExit as e:\n"
        "    assert e.code == 0\n"
        "assert 'mlx' not in sys.modules, f'mlx imported: {[k for k in sys.modules if k.startswith(\"mlx\")]}'\n"
        "print('ZERO_MLX_BHS_HELP_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", zero_mlx_code],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert "ZERO_MLX_BHS_HELP_OK" in proc.stdout
    assert "--corpus-dir" in proc.stdout
    assert "--max-tokens-per-domain" in proc.stdout
    assert "--no-chat-templates" in proc.stdout
    assert "--no-strip-bfcl-wrappers" in proc.stdout

    # 2. Build tiny checkpoint with REAL Qwen4Tokenizer assets (`tiktoken.model` + `tokenizer_config.json`).
    ckpt_dir, _cfg, hasher = _make_tiny_qwen4_checkpoint(tmp_path / "ckpt_corpus_cli", seed=818)
    _write_minimal_qwen4_tokenizer_assets(ckpt_dir)

    corpus_a = tmp_path / "corpus_a"
    corpus_b = tmp_path / "corpus_b"
    corpus_a.mkdir()
    corpus_b.mkdir()
    (corpus_a / "code.py").write_text("def add(a, b):\n    return a + b\n" * 8, encoding="utf-8")
    (corpus_b / "notes.txt").write_text("Apple Silicon unified memory PLE cache.\n" * 6, encoding="utf-8")
    (corpus_b / "bfcl.jsonl").write_text(
        json.dumps(
            {
                "id": "simple_0",
                "question": [[{"role": "user", "content": "Compute sum of 3 and 4."}]],
                "function": [{"name": "sum_two", "parameters": {"type": "object"}}],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    out_seed = tmp_path / "corpus_calibrated.qw4hot"
    rc = cli_module.main(
        [
            "build-ple-hot-seed",
            "--model",
            str(ckpt_dir),
            "--corpus-dir",
            str(corpus_a),
            "--corpus-dir",
            str(corpus_b),
            "--max-tokens-per-domain",
            "512",
            "--max-rows",
            "64",
            "--block-rows",
            "4096",
            "--output",
            str(out_seed),
        ]
    )
    assert rc == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["source"] == "corpus_dir"
    assert Path(rep["output"]) == out_seed and out_seed.is_file()
    assert 1 <= rep["num_rows"] <= 64
    assert rep["strictly_le_22_02_mb"] is True

    # 3. Load via `load_ple_hot_seed_into_cache` (verifying automatic hasher_fingerprint + portable fp + canaries)
    #    and assert 0.0 ULP bit-exact parity!
    with DiskBackedShardedEmbedding(
        sorted(ckpt_dir.glob("ple-*.safetensors")),
        prefix="language_model.model.layers.1.ple.ple_embedding.ngram_embedding",
        hasher=hasher,
        use_mmap=True,
        row_width=64,
        scale_quantized=False,
        max_entries=0,
    ) as tbl:
        cache = ZipfianPackedPLECache.for_table(tbl, budget_bytes=256 * 1024)
        assert cache is not None
        info = load_ple_hot_seed_into_cache(tbl, cache, out_seed, layer_idx=1)
        assert info is not None
        assert info["seeded_rows"] == rep["num_rows"]
        assert info["payload_sha256_verified"] is True

        stored_ids = np.frombuffer(
            out_seed.read_bytes()[
                PLE_HOT_SEED_HEADER_BYTES : PLE_HOT_SEED_HEADER_BYTES + rep["num_rows"] * 4
            ],
            dtype="<u4",
        ).astype(np.int64)
        ref_bits = tbl.lookup_rows_cpu(stored_ids, packed_cache=None)
        cache.hits = cache.misses = 0
        got_bits = tbl.lookup_rows_cpu(stored_ids, packed_cache=cache)
        np.testing.assert_array_equal(got_bits, ref_bits)
        assert cache.hits == rep["num_rows"] and cache.misses == 0

    # 4. Mutual exclusion & incompatible flag checks fail cleanly with argparse exit code 2.
    dummy_ids = tmp_path / "dummy.npy"
    np.save(dummy_ids, np.array([1, 2], dtype=np.int64))
    for bad_argv in (
        ["build-ple-hot-seed", "--model", str(ckpt_dir)],
        [
            "build-ple-hot-seed",
            "--model",
            str(ckpt_dir),
            "--hot-ids",
            str(dummy_ids),
            "--corpus-dir",
            str(corpus_a),
        ],
        [
            "build-ple-hot-seed",
            "--model",
            str(ckpt_dir),
            "--corpus-dir",
            str(corpus_a),
            "--hottest-first",
        ],
        [
            "build-ple-hot-seed",
            "--model",
            str(ckpt_dir),
            "--hot-ids",
            str(dummy_ids),
            "--no-chat-templates",
        ],
    ):
        with pytest.raises(SystemExit) as exc_bad:
            cli_module.main(bad_argv)
        assert exc_bad.value.code == 2
        capsys.readouterr()


def test_j1_1_collect_hot_ple_row_ids_blind_review_hardening(tmp_path: Path) -> None:
    """Blind-review hardening for `collect_hot_ple_row_ids` (P1-1..P1-3, P2-8..P2-11, Nit-2)."""
    from fast_qwen4 import collect_hot_ple_row_ids

    class _WordTokenizer:
        def __init__(self) -> None:
            self._vocab: dict[str, int] = {}

        def _tid(self, tok: str) -> int:
            if tok not in self._vocab:
                self._vocab[tok] = len(self._vocab) + 1
            return self._vocab[tok]

        def encode(self, text: str, *, allow_special: bool = False) -> list[int]:
            # Emit tokens even for whitespace-only inputs if called directly (simulates BPE!)
            if not text:
                return []
            parts = text.split()
            if not parts:
                return [self._tid("<ws>")]
            return [self._tid(p) for p in parts]

    tok = _WordTokenizer()
    hasher = NGramHasher(
        vocab_size=2000,
        ngram_size=3,
        heads_per_ngram=2,
        vocab_size_base=50_009,
        eos_token_id=0,
        vocab_divisor=16,
    )

    def _phrase_rows(phrase: str) -> set[int]:
        t = np.asarray(tok.encode(phrase), dtype=np.int64)
        assert t.size >= 3
        r, _ = hasher.hash(t[None, :])
        return {int(x) for x in r[:, 2:, :].reshape(-1)}

    # [P1-1a] Empty / whitespace-only corpus raises ValueError EVEN with include_chat_templates=True!
    empty_dir = tmp_path / "only_empty_files"
    empty_dir.mkdir()
    (empty_dir / "zero.txt").write_text("", encoding="utf-8")
    (empty_dir / "spaces.md").write_text("   \n\t  \n", encoding="utf-8")
    with pytest.raises(ValueError, match="No tokens collected from corpus_paths"):
        collect_hot_ple_row_ids(empty_dir, tok, hasher, include_chat_templates=True)

    # [P1-1b] Collision-free chat_dom when corpus has chat_templates/, _chat_templates_/, __chat_templates__/
    coll_dir = tmp_path / "chat_collision_corpus"
    for sub, phrase in (
        ("chat_templates", "USER_CHAT_SUB_A USER_CHAT_SUB_B USER_CHAT_SUB_C\n"),
        ("_chat_templates_", "USER_UND1_SUB_A USER_UND1_SUB_B USER_UND1_SUB_C\n"),
        ("__chat_templates__", "USER_UND2_SUB_A USER_UND2_SUB_B USER_UND2_SUB_C\n"),
    ):
        (coll_dir / sub).mkdir(parents=True)
        (coll_dir / sub / "doc.txt").write_text(phrase * 4, encoding="utf-8")
    ids_coll = set(
        collect_hot_ple_row_ids(
            coll_dir, tok, hasher, max_rows=5000, include_chat_templates=True
        ).tolist()
    )
    assert _phrase_rows("USER_CHAT_SUB_A USER_CHAT_SUB_B USER_CHAT_SUB_C") <= ids_coll
    assert _phrase_rows("USER_UND1_SUB_A USER_UND1_SUB_B USER_UND1_SUB_C") <= ids_coll
    assert _phrase_rows("USER_UND2_SUB_A USER_UND2_SUB_B USER_UND2_SUB_C") <= ids_coll
    assert _phrase_rows("<|im_start|>system Reasoning effort is set to high.<|im_end|>") <= ids_coll

    # [P1-2] Empty or whitespace-only corpus path fails closed (never silently scans CWD!).
    for bad_path in ("", "   ", ["   "]):
        with pytest.raises(ValueError, match="Corpus path must be non-empty"):
            collect_hot_ple_row_ids(bad_path, tok, hasher, include_chat_templates=False)

    # [P1-3] Non-BFCL QA/code/tool-schema JSONL preserves extra fields ("context", "answer") under
    #        strip_bfcl_wrappers=True, and deeply nested lists do NOT raise RecursionError!
    non_bfcl_dir = tmp_path / "non_bfcl_corpus"
    non_bfcl_dir.mkdir()
    qa_no_fn = {
        "id": "qa_01",
        "question": [[{"role": "user", "content": "lead qa_prompt_one qa_prompt_two qa_prompt_three trail"}]],
        "context": "lead rag_context_alpha rag_context_beta rag_context_gamma trail",
        "answer": "lead rag_answer_delta rag_answer_epsilon rag_answer_zeta trail",
    }
    qa_with_fn_and_extra = {
        "id": "qa_02",
        "question": [[{"role": "user", "content": "lead tool_prompt_one tool_prompt_two tool_prompt_three trail"}]],
        "function": [{"name": "helper_tool"}],
        "context": "lead extra_ctx_one extra_ctx_two extra_ctx_three trail",
        "answer": "lead extra_ans_four extra_ans_five extra_ans_six trail",
    }
    deep_q: Any = {"role": "user", "content": "lead deep_leaf_one deep_leaf_two deep_leaf_three trail"}
    for _ in range(150):
        deep_q = [deep_q]
    deep_rec = {
        "id": "deep_03",
        "question": deep_q,
        "function": [{"name": "deep_fn"}],
    }
    (non_bfcl_dir / "records.jsonl").write_text(
        "\n".join(json.dumps(r) for r in (qa_no_fn, qa_with_fn_and_extra, deep_rec)) + "\n",
        encoding="utf-8",
    )
    # Also exercise .json list BFCL + non-BFCL mixed lazy streaming (P2-11).
    mixed_json_list = [
        {
            "id": "lead bfcl_json_wrap_x bfcl_json_wrap_y bfcl_json_wrap_z trail",
            "question": [[{"role": "user", "content": "lead json_bfcl_q1 json_bfcl_q2 json_bfcl_q3 trail"}]],
            "function": [{"name": "json_bfcl_fn_alpha"}],
        },
        qa_no_fn,
    ]
    (non_bfcl_dir / "mixed.json").write_text(json.dumps(mixed_json_list), encoding="utf-8")

    ids_non_bfcl = set(
        collect_hot_ple_row_ids(
            non_bfcl_dir,
            tok,
            hasher,
            max_rows=5000,
            include_chat_templates=False,
            strip_bfcl_wrappers=True,
        ).tolist()
    )
    assert _phrase_rows("rag_context_alpha rag_context_beta rag_context_gamma") <= ids_non_bfcl
    assert _phrase_rows("rag_answer_delta rag_answer_epsilon rag_answer_zeta") <= ids_non_bfcl
    assert _phrase_rows("extra_ctx_one extra_ctx_two extra_ctx_three") <= ids_non_bfcl
    assert _phrase_rows("extra_ans_four extra_ans_five extra_ans_six") <= ids_non_bfcl
    assert _phrase_rows("json_bfcl_q1 json_bfcl_q2 json_bfcl_q3") <= ids_non_bfcl
    assert _phrase_rows("deep_leaf_one deep_leaf_two deep_leaf_three") <= ids_non_bfcl
    assert not (_phrase_rows("bfcl_json_wrap_x bfcl_json_wrap_y bfcl_json_wrap_z") <= ids_non_bfcl)

    # [P2-8] File symlinks pointing outside corpus root, symlinked dirs, and hidden .git/ dirs are skipped!
    outside_dir = tmp_path / "outside_secret"
    outside_dir.mkdir()
    outside_file = outside_dir / "secret.txt"
    outside_file.write_text("OUTSIDE_SECRET_A OUTSIDE_SECRET_B OUTSIDE_SECRET_C\n" * 5, encoding="utf-8")
    outside_subdir = outside_dir / "sub_secret"
    outside_subdir.mkdir()
    (outside_subdir / "leak.txt").write_text(
        "OUTSIDE_DIR_A OUTSIDE_DIR_B OUTSIDE_DIR_C\n" * 5, encoding="utf-8"
    )

    walk_dir = tmp_path / "walk_safe_corpus"
    (walk_dir / ".git").mkdir(parents=True)
    (walk_dir / ".git" / "packed.txt").write_text(
        "HIDDEN_GIT_A HIDDEN_GIT_B HIDDEN_GIT_C\n" * 5, encoding="utf-8"
    )
    (walk_dir / ".hidden_file.txt").write_text(
        "HIDDEN_FILE_A HIDDEN_FILE_B HIDDEN_FILE_C\n" * 5, encoding="utf-8"
    )
    (walk_dir / "escape_file.txt").symlink_to(outside_file)
    (walk_dir / "escape_dir").symlink_to(outside_subdir)
    (walk_dir / "legit.txt").write_text("LEGIT_CORPUS_A LEGIT_CORPUS_B LEGIT_CORPUS_C\n" * 5, encoding="utf-8")

    ids_walk = set(
        collect_hot_ple_row_ids(
            walk_dir, tok, hasher, max_rows=5000, include_chat_templates=False
        ).tolist()
    )
    legit_rows = _phrase_rows("LEGIT_CORPUS_A LEGIT_CORPUS_B LEGIT_CORPUS_C")
    assert legit_rows <= ids_walk
    for forbidden_phrase in (
        "OUTSIDE_SECRET_A OUTSIDE_SECRET_B OUTSIDE_SECRET_C",
        "OUTSIDE_DIR_A OUTSIDE_DIR_B OUTSIDE_DIR_C",
        "HIDDEN_GIT_A HIDDEN_GIT_B HIDDEN_GIT_C",
        "HIDDEN_FILE_A HIDDEN_FILE_B HIDDEN_FILE_C",
    ):
        forb_exclusive = _phrase_rows(forbidden_phrase) - legit_rows
        assert forb_exclusive
        assert not (forb_exclusive & ids_walk), f"Unexpectedly walked {forbidden_phrase!r}"

    # [P2-9] Duplicate directory basenames (`/a/train` + `/b/train`) are distinct domains,
    #        so `max_tokens_per_domain` caps each independently instead of starving `/b/train`!
    dup_a = tmp_path / "a" / "train"
    dup_b = tmp_path / "b" / "train"
    dup_a.mkdir(parents=True)
    dup_b.mkdir(parents=True)
    (dup_a / "doc.txt").write_text("DUP_A_TOK1 DUP_A_TOK2 DUP_A_TOK3\n" * 20, encoding="utf-8")
    (dup_b / "doc.txt").write_text("DUP_B_TOK1 DUP_B_TOK2 DUP_B_TOK3\n" * 20, encoding="utf-8")

    ids_dup = set(
        collect_hot_ple_row_ids(
            [dup_a, dup_b],
            tok,
            hasher,
            max_rows=5000,
            max_tokens_per_domain=15,
            include_chat_templates=False,
        ).tolist()
    )
    assert _phrase_rows("DUP_A_TOK1 DUP_A_TOK2 DUP_A_TOK3") <= ids_dup
    assert _phrase_rows("DUP_B_TOK1 DUP_B_TOK2 DUP_B_TOK3") <= ids_dup

    # [P2-10] Dead `layer_idx` kwarg has been removed.
    with pytest.raises(TypeError, match="layer_idx"):
        collect_hot_ple_row_ids(
            walk_dir, tok, hasher, layer_idx=1, include_chat_templates=False  # type: ignore[call-arg]
        )

    # [Nit-2] Custom hasher returning floats fails loudly via `_host_ints` instead of truncating!
    class _FloatHasher:
        row_count = 1000

        def hash_tokens(self, token_ids: np.ndarray, *, prev_tokens=None):
            return np.full((token_ids.size, 2), 1.75, dtype=np.float32), None

    with pytest.raises(TypeError, match="must be integers"):
        collect_hot_ple_row_ids(
            walk_dir, tok, _FloatHasher(), include_chat_templates=False  # type: ignore[arg-type]
        )


def test_fs_w336_chat_template_direct_pinning_under_heavy_corpus(tmp_path: Path) -> None:
    """[fs-w336 Part C] Direct chat-template pinning survives 1000x corpus crowding, respects exact max_rows & MRU order."""
    from fast_qwen4 import Qwen4Tokenizer, collect_hot_ple_row_ids
    from fast_qwen4.ple import _QWEN4_CHAT_TEMPLATE_SEEDS

    tok_dir = tmp_path / "tok_w336"
    tok_dir.mkdir()
    _write_minimal_qwen4_tokenizer_assets(tok_dir)
    tok = Qwen4Tokenizer(tok_dir)
    hasher = NGramHasher(
        vocab_size=tok.vocab_size,
        ngram_size=3,
        heads_per_ngram=2,
        vocab_size_base=100_003,
        eos_token_id=tok.eos_token_id,
        vocab_divisor=16,
    )

    # Compute ground-truth unique chat-template row IDs and exact template frequencies.
    tmpl_counts: dict[int, int] = {}
    for tmpl in _QWEN4_CHAT_TEMPLATE_SEEDS:
        t_arr = np.asarray(tok.encode(tmpl, allow_special=True), dtype=np.int64)
        r_arr, _ = hasher.hash_tokens(t_arr)
        for rid in r_arr.reshape(-1).tolist():
            tmpl_counts[int(rid)] = tmpl_counts.get(int(rid), 0) + 1
    all_tmpl_rows = set(tmpl_counts)
    assert len(all_tmpl_rows) >= 20

    # Build a heavy corpus with thousands of unique 3-gram rows (>> tight_cap) repeated 1000x so every
    # corpus row vastly outscores chat-template frequencies (which would crowd templates out under <=2.5x!).
    heavy_dir = tmp_path / "heavy_corpus"
    heavy_dir.mkdir()
    alpha = "abcdefghijklmnopqrstuvwxyz"
    heavy_lines = []
    for i in range(600):
        a = alpha[i % 26]
        b = alpha[(i // 26) % 26]
        c = alpha[(i * 7 + 3) % 26]
        d = alpha[(i * 11 + 5) % 26]
        e = alpha[(i * 13 + 7) % 26]
        heavy_lines.append(f"{a}{b}{c}{d}{e} {e}{c}{a}{d}{b}\n")
    (heavy_dir / "massive.txt").write_text("".join(heavy_lines) * 1000, encoding="utf-8")

    # Pick a tight `max_rows` strictly larger than `len(all_tmpl_rows)` but far smaller than total corpus rows.
    tight_cap = len(all_tmpl_rows) + 40
    ids_with_cold = collect_hot_ple_row_ids(
        heavy_dir,
        tok,
        hasher,
        max_rows=tight_cap,
        include_chat_templates=True,
        return_coldest_first=True,
    )
    ids_with_hot = collect_hot_ple_row_ids(
        heavy_dir,
        tok,
        hasher,
        max_rows=tight_cap,
        include_chat_templates=True,
        return_coldest_first=False,
    )
    ids_without = collect_hot_ple_row_ids(
        heavy_dir,
        tok,
        hasher,
        max_rows=tight_cap,
        include_chat_templates=False,
        return_coldest_first=True,
    )

    assert ids_with_cold.dtype == np.uint32
    assert ids_with_cold.size == tight_cap
    assert np.unique(ids_with_cold).size == tight_cap
    np.testing.assert_array_equal(ids_with_hot, ids_with_cold[::-1])

    # Every chat-template row ID is pinned inside `ids_with_cold`, specifically at the hottest tail
    # (so sequential load / 8 GB tail-seek keeps protocol delimiters at MRU age=0!).
    assert all_tmpl_rows <= set(ids_with_cold.tolist())
    pinned_tail = ids_with_cold[-len(all_tmpl_rows) :]
    assert set(pinned_tail.tolist()) == all_tmpl_rows
    # Verify non-decreasing template frequency across the hottest tail (coldest->hottest).
    tail_freqs = [tmpl_counts[int(rid)] for rid in pinned_tail.tolist()]
    assert tail_freqs == sorted(tail_freqs)
    # Non-pinned slots are filled with top corpus rows (disjoint from pinned).
    corpus_head = ids_with_cold[: -len(all_tmpl_rows)]
    assert corpus_head.size == 40
    assert not (set(corpus_head.tolist()) & all_tmpl_rows)

    # Negative control: `include_chat_templates=False` excludes template-only protocol rows under crowding.
    ids_without_set = set(ids_without.tolist())
    assert ids_without.size == tight_cap
    assert len(all_tmpl_rows - ids_without_set) > 0
    # Specific special-token `<|im_start|>assistant\n<think>` / `<tool_call>` protocol delimiters from the
    # Qwen4 chat template are 100% pinned when True, and crowded out / excluded when False.
    proto_toks = np.asarray(
        tok.encode(
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
            "<|im_start|>user\nQuery<|im_end|>\n"
            "<|im_start|>assistant\n<think>Plan</think><tool_call>\n<function=run>\n",
            allow_special=True,
        ),
        dtype=np.int64,
    )
    proto_r, _ = hasher.hash_tokens(proto_toks)
    proto_rows = {int(x) for x in proto_r.reshape(-1)}
    assert proto_rows <= set(ids_with_cold.tolist())
    assert len(proto_rows - ids_without_set) > 0

    # `max_rows < len(pinned)`: keeps exact `max_rows` highest-frequency template rows in coldest->hottest order.
    tiny_cap = 12
    ids_tiny = collect_hot_ple_row_ids(
        heavy_dir,
        tok,
        hasher,
        max_rows=tiny_cap,
        include_chat_templates=True,
        return_coldest_first=True,
    )
    assert ids_tiny.dtype == np.uint32
    assert ids_tiny.size == tiny_cap
    assert np.unique(ids_tiny).size == tiny_cap
    np.testing.assert_array_equal(ids_tiny, pinned_tail[-tiny_cap:])

    # Tight `max_tokens_per_domain` caps corpus scanning without truncating pinned chat-template seeds.
    ids_tight_tok = collect_hot_ple_row_ids(
        heavy_dir,
        tok,
        hasher,
        max_rows=tight_cap,
        max_tokens_per_domain=24,
        include_chat_templates=True,
        return_coldest_first=True,
    )
    assert all_tmpl_rows <= set(ids_tight_tok.tolist())
    assert ids_tight_tok.size <= tight_cap

    # `max_rows == len(pinned)`: exact pinned tail with zero duplicates.
    ids_exact = collect_hot_ple_row_ids(
        heavy_dir,
        tok,
        hasher,
        max_rows=len(all_tmpl_rows),
        include_chat_templates=True,
        return_coldest_first=True,
    )
    assert ids_exact.size == len(all_tmpl_rows)
    assert np.unique(ids_exact).size == len(all_tmpl_rows)
    np.testing.assert_array_equal(ids_exact, pinned_tail)

    # Corpus whose row IDs are a pure subset of pinned template rows (`corpus_ids.size == 0` after exclusion).
    class _ConstRowHasher:
        row_count = 100

        def hash_tokens(self, tokens, *, prev_tokens=None):
            arr = np.asarray(tokens, dtype=np.int64).reshape(-1)
            return np.full((arr.size, 1), 7, dtype=np.int64), prev_tokens

    subset_dir = tmp_path / "subset_only_tmpl_w336"
    subset_dir.mkdir()
    (subset_dir / "only_tmpl.txt").write_text("Reasoning effort is set to high.", encoding="utf-8")
    ids_subset = collect_hot_ple_row_ids(
        subset_dir,
        tok,
        _ConstRowHasher(),
        max_rows=10,
        include_chat_templates=True,
        return_coldest_first=True,
    )
    assert ids_subset.tolist() == [7]
    assert np.unique(ids_subset).size == 1

    # Empty corpus guard still fails closed even with `include_chat_templates=True`.
    empty_dir = tmp_path / "empty_w336"
    empty_dir.mkdir()
    (empty_dir / "blank.txt").write_text("   \n", encoding="utf-8")
    with pytest.raises(ValueError, match="No tokens collected from corpus_paths"):
        collect_hot_ple_row_ids(empty_dir, tok, hasher, max_rows=32, include_chat_templates=True)


def test_fs_w336_part_c_non_sidecar_ple_peak_heap_and_zerocopy_hot_seed_build(
    tmp_path: Path,
) -> None:
    """[fs-w336 Part C] Deterministic tracemalloc receipts: `_read_q4_shard_run` & `_read_hot_rows_packed` < 1.5x and multi-block hot-seed zero-copy."""
    import gc
    import tracemalloc
    from fast_qwen4.ple import _read_hot_rows_packed

    # 32,768 affine Q4_g32 rows x row_width=256 => row_stride=160 B => exact 5.00 MiB raw payload.
    n_rows = 32_768
    row_width = 256
    prefix = "layers.1.ple.ple_embedding.ngram_embedding"
    rng = np.random.default_rng(20261218)
    w_np = rng.integers(0, 1 << 32, size=(n_rows, row_width // 8), dtype=np.uint32)
    s_np = rng.integers(0, 1 << 16, size=(n_rows, row_width // 32), dtype=np.uint16)
    b_np = rng.integers(0, 1 << 16, size=(n_rows, row_width // 32), dtype=np.uint16)

    shard_path = tmp_path / "ple_5mb_part_c.safetensors"
    mx.save_safetensors(
        str(shard_path),
        {
            f"{prefix}.shards.0.weight": mx.array(w_np, dtype=mx.uint32),
            f"{prefix}.shards.0.scales": mx.array(s_np, dtype=mx.uint16).view(mx.bfloat16),
            f"{prefix}.shards.0.biases": mx.array(b_np, dtype=mx.uint16).view(mx.bfloat16),
        },
    )
    expected_packed = np.concatenate(
        [
            w_np.view(np.uint8).reshape(n_rows, row_width // 2),
            s_np.view(np.uint8).reshape(n_rows, row_width // 16),
            b_np.view(np.uint8).reshape(n_rows, row_width // 16),
        ],
        axis=1,
    )
    raw_bytes = int(expected_packed.nbytes)
    assert raw_bytes == 5 * 1024 * 1024

    hot_ids = np.arange(n_rows - 1, -1, -1, dtype=np.int64)
    for nocache in (True, False):
        with DiskBackedShardedEmbedding(
            shard_path,
            prefix=prefix,
            use_mmap=True,
            nocache=nocache,
            row_width=row_width,
            scale_quantized=False,
        ) as tbl:
            # 1) `_read_q4_shard_run`: byte-exact & well below 2x (<= 1.5x) peak heap ratio.
            gc.collect()
            tracemalloc.start()
            try:
                got_run = tbl._read_q4_shard_run(0, 0, n_rows)
                _, peak_run = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            np.testing.assert_array_equal(got_run, expected_packed)
            ratio_run = peak_run / float(raw_bytes)
            assert ratio_run <= 1.5, f"nocache={nocache}: _read_q4_shard_run ratio {ratio_run:.3f}x > 1.5x"
            del got_run

            # 2) `_read_hot_rows_packed`: byte-exact & well below 2x (<= 1.5x) peak heap ratio.
            gc.collect()
            tracemalloc.start()
            try:
                got_hot = _read_hot_rows_packed(tbl, hot_ids)
                _, peak_hot = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            np.testing.assert_array_equal(got_hot, expected_packed[::-1])
            ratio_hot = peak_hot / float(raw_bytes)
            assert ratio_hot <= 1.5, f"nocache={nocache}: _read_hot_rows_packed ratio {ratio_hot:.3f}x > 1.5x"
            del got_hot

            # 3) Multi-block `build_ple_hot_seed_sidecar` (8 blocks x 4,096 rows) hashes/writes via zero-copy memoryviews.
            if nocache:
                seed_path = tmp_path / "ple_hot_seed_l1_multi.qw4hot"
                gc.collect()
                tracemalloc.start()
                try:
                    out_seed = build_ple_hot_seed_sidecar(
                        tbl,
                        hot_ids,
                        seed_path,
                        layer_idx=1,
                        block_rows=4096,
                    )
                    _, peak_build = tracemalloc.get_traced_memory()
                finally:
                    tracemalloc.stop()
                assert out_seed == seed_path and seed_path.is_file()
                ratio_build = peak_build / float(raw_bytes)
                assert ratio_build <= 1.9, f"build_ple_hot_seed_sidecar ratio {ratio_build:.3f}x > 1.9x"
                # Verify loaded hot-seed sidecar matches ground-truth packed rows byte-for-byte.
                loaded = load_preseeded_ple_cache(
                    tbl,
                    budget_bytes=16 << 20,
                    hot_seed_path=seed_path,
                    layer_idx=1,
                    explicit=True,
                )
                assert loaded is not None and loaded.inserts == n_rows
                probe_ids = np.array([0, 1, 4095, 4096, 16384, n_rows - 1], dtype=np.int64)
                probe_out = np.empty((probe_ids.size, tbl.row_stride), dtype=np.uint8)
                misses = loaded.probe_into(probe_ids, probe_out)
                assert misses.size == 0
                np.testing.assert_array_equal(probe_out, expected_packed[probe_ids])
                loaded.clear()
