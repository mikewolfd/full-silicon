"""Pure-CPU tests for Lane AC (`fs-k096` Part A):
- Two-Cap `can_fit_resident_ple` / `ple_two_cap_bytes` / `should_use_ple_mmap` across 8..64 GiB
- `DeviceResidentShardedPLE` (`<= 4` chunks, INT32/UINT32 guards, streaming load, 0.0 ULP parity,
  zero-host-sync `lookup_device`, native `Q4_g32` enforcement, `close()`)
- `Qwen4LanguageModel` `lookup_device` wiring + single-submission MTP unlock + `close()` MPP cleanup
- `cli.py` `--ple-mmap off` with `--ple-path` / `FAST_QWEN4_PLE_PATH` + Two-Cap fail-closed guard.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import struct
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from fast_qwen4 import cli as cli_module
from fast_qwen4.engine import FastQwen4Engine
from fast_qwen4.hc import MppPackState
from fast_qwen4.model import Qwen4Config, Qwen4LanguageModel
from fast_qwen4.mtp import (
    DECIMAL_MEMORY_BUCKETS_GB,
    _MtpDraftTracker,
    can_use_single_submission_mtp,
    run_decode_mtp,
    two_cap_bucket_bytes,
)
from fast_qwen4.ple import (
    DEFAULT_PLE_RESIDENT_RESERVE_BYTES,
    PLE_CHUNK_MAX_BYTES,
    PLE_CHUNK_MAX_ELEMENTS,
    PLE_RESIDENT_MAX_SHARDS,
    DeviceResidentShardedPLE,
    DiskBackedShardedEmbedding,
    NGramHasher,
    PLEState,
    PrefillPLEPrefetcher,
    build_ple_sidecar,
    can_fit_resident_ple,
    ple_two_cap_bytes,
    should_use_ple_mmap,
    validate_ple_chunk_bounds,
)
from fast_qwen4.rolling import Qwen4B1State, _estimate_resident_weight_gib
from fast_shared.cold_head import HeadRows, SafeTensorMMap


@pytest.fixture(autouse=True)
def _force_cpu_device():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _bf16_u16(arr: mx.array) -> np.ndarray:
    c = mx.contiguous(arr.astype(mx.bfloat16))
    mx.eval(c)  # guard: allow-eval
    return np.asarray(c.view(mx.uint16))


def _make_multishard_q4_ple(
    root: Path,
    hasher: NGramHasher,
    *,
    row_width: int = 64,
    shard_splits: tuple[int, ...] = (5,),
    seed: int = 17,
    weight_scale: float | None = None,
    group_size: int = 32,
) -> Path:
    """Create a multi-shard Q4 PLE safetensors directory with uneven shard boundaries."""
    root.mkdir(parents=True, exist_ok=True)
    mx.random.seed(seed)
    total = hasher.row_count
    w = (mx.random.normal((total, row_width)) * 0.25).astype(mx.bfloat16)
    wq, sc, bi = mx.quantize(w, group_size=group_size, bits=4)
    mx.eval(wq, sc, bi)  # guard: allow-eval

    if len(shard_splits) == 1:
        n_src = shard_splits[0]
        base, rem = divmod(total, n_src)
        counts = [base + (1 if i < rem else 0) for i in range(n_src)]
    else:
        counts = list(shard_splits)
        assert sum(counts) == total

    prefix = "layers.1.ple.ple_embedding.ngram_embedding"
    cur = 0
    for idx, cnt in enumerate(counts):
        tensors: dict[str, mx.array] = {
            f"{prefix}.shards.{idx}.weight": wq[cur : cur + cnt],
            f"{prefix}.shards.{idx}.scales": sc[cur : cur + cnt],
            f"{prefix}.shards.{idx}.biases": bi[cur : cur + cnt],
        }
        if idx == 0 and weight_scale is not None:
            tensors[f"{prefix}.weight_scale"] = mx.array([weight_scale], dtype=mx.float32)  # guard: allow-fp32
        mx.save_safetensors(str(root / f"ple-shard-{idx:02d}.safetensors"), tensors)
        cur += cnt
    return root


# ---------------------------------------------------------------------------
# 1. Two-Cap `can_fit_resident_ple` & `should_use_ple_mmap` across 8..64 GiB
# ---------------------------------------------------------------------------


def test_can_fit_resident_ple_two_cap_all_buckets_and_should_use_ple_mmap() -> None:
    expected_78 = {
        8: (6_184_752_906, "wired_policy", 6_184_752_906, 6_240_000_000),
        16: (12_369_505_812, "wired_policy", 12_369_505_812, 12_480_000_000),
        24: (18_554_258_718, "wired_policy", 18_554_258_718, 18_720_000_000),
        36: (28_080_000_000, "decimal_bucket", 28_411_208_663, 28_080_000_000),
        48: (37_440_000_000, "decimal_bucket", 38_654_705_664, 37_440_000_000),
        64: (49_920_000_000, "decimal_bucket", 51_539_607_552, 49_920_000_000),
    }
    for gb, exp in expected_78.items():
        assert ple_two_cap_bytes(gb, max_uma_fraction=0.78) == exp
        if gb in DECIMAL_MEMORY_BUCKETS_GB:
            assert ple_two_cap_bytes(gb, max_uma_fraction=0.78) == two_cap_bucket_bytes(
                gb, policy_fraction=0.78
            )

    # 80% crossover matches profiling.md & mtp.two_cap_bucket_bytes.
    assert ple_two_cap_bytes(36, max_uma_fraction=0.80)[:2] == (28_411_208_663, "wired_policy")
    assert ple_two_cap_bytes(48, max_uma_fraction=0.80)[:2] == (38_400_000_000, "decimal_bucket")

    # Concrete Qwen4-35B-A3B sizing checks (PLE = 12.800 GB, MTP = 0.510 GB).
    ple_b = 12_800_000_000
    mtp_b = 510_000_000
    modea_48h_w = 13_650_000_000   # + MTP + PLE = 26.96 GB
    modea_112h_w = 15_920_000_000  # + MTP + PLE = 29.23 GB
    xort3_w = 15_980_000_000       # + MTP + PLE = 29.29 GB
    oq4e_w = 21_010_000_000        # + MTP + PLE = 34.32 GB

    # 8 / 16 / 24 GiB: neither fits.
    for ram in (8, 16, 24):
        assert can_fit_resident_ple(modea_48h_w, ple_b, host_ram_gib=ram, mtp_bytes=mtp_b) is False
        assert can_fit_resident_ple(xort3_w, ple_b, host_ram_gib=ram, mtp_bytes=mtp_b) is False

    # 36 GiB (cap = 28.080 GB; default 4.0 GB swap-safe reserve -> 24.080 GB usable):
    # modea_48h + MTP + PLE = 26.96 GB requires an explicit tight B=1 reserve (1.0 GB -> 27.080 GB);
    # modea_112h = 29.23 GB FAILS 28.080 GB even at reserve=0!
    assert can_fit_resident_ple(modea_48h_w, ple_b, host_ram_gib=36, mtp_bytes=mtp_b) is False
    assert (
        can_fit_resident_ple(
            modea_48h_w, ple_b, host_ram_gib=36, mtp_bytes=mtp_b, reserve_bytes=1_000_000_000
        )
        is True
    )
    assert can_fit_resident_ple(modea_112h_w, ple_b, host_ram_gib=36, mtp_bytes=mtp_b) is False
    assert (
        can_fit_resident_ple(
            modea_112h_w, ple_b, host_ram_gib=36, mtp_bytes=mtp_b, reserve_bytes=0
        )
        is False
    )

    # 48 GiB (cap = 37.440 GB, default 4.0 GB swap-safe reserve -> 33.440 GB usable;
    # NEVER binary 0.78 * 48 GiB = 40.201 GB!):
    binary_48_trap = int(0.78 * (48 << 30))
    assert binary_48_trap == 40_200_893_890 > 38_400_000_000 > 37_440_000_000
    assert DEFAULT_PLE_RESIDENT_RESERVE_BYTES == 4_000_000_000
    assert can_fit_resident_ple(xort3_w, ple_b, host_ram_gib=48, mtp_bytes=mtp_b) is True
    assert can_fit_resident_ple(modea_112h_w, ple_b, host_ram_gib=48, mtp_bytes=mtp_b) is True
    # E11 swap guard: oQ4e-mtp (33.81 / 34.32 GB + 4.0 GB reserve > 37.44 GB) must NOT auto-promote!
    assert can_fit_resident_ple(oq4e_w, ple_b, host_ram_gib=48, mtp_bytes=mtp_b) is False
    assert (
        can_fit_resident_ple(
            oq4e_w, ple_b, host_ram_gib=48, mtp_bytes=mtp_b, reserve_bytes=1_000_000_000
        )
        is True
    )
    # Exact-at-cap fits; +1 byte fails; binary trap (38.0 GB < 40.20 GB) FAILS!
    assert can_fit_resident_ple(37_440_000_000 - ple_b, ple_b, host_ram_gib=48, reserve_bytes=0) is True
    assert can_fit_resident_ple(37_440_000_000 - ple_b + 1, ple_b, host_ram_gib=48, reserve_bytes=0) is False
    assert can_fit_resident_ple(25_200_000_000, ple_b, host_ram_gib=48, reserve_bytes=0) is False
    # Tight B>=4 dynamic reserve (3.5 GB): oQ4e-mtp (34.32 > 33.94) fails while Uniform xort3 (29.29) fits.
    assert (
        can_fit_resident_ple(
            oq4e_w, ple_b, host_ram_gib=48, mtp_bytes=mtp_b, reserve_bytes=3_500_000_000
        )
        is False
    )
    assert (
        can_fit_resident_ple(
            xort3_w, ple_b, host_ram_gib=48, mtp_bytes=mtp_b, reserve_bytes=3_500_000_000
        )
        is True
    )

    # 64 GiB (cap = 49.920 GB decimal < 51.540 GB wired):
    assert can_fit_resident_ple(oq4e_w, ple_b, host_ram_gib=64, mtp_bytes=mtp_b) is True
    assert can_fit_resident_ple(37_200_000_000, ple_b, host_ram_gib=64, reserve_bytes=0) is False

    # wired_limit_bytes clamp overrides higher cap cleanly.
    assert (
        can_fit_resident_ple(
            xort3_w, ple_b, host_ram_gib=48, mtp_bytes=mtp_b, wired_limit_bytes=28_000_000_000
        )
        is False
    )

    # `should_use_ple_mmap`:
    # 1) Backward compatibility when `weights_bytes is None`
    for ram in (16, 24, 36, 48, 64, 128):
        for prof in ("batch", "interactive"):
            assert should_use_ple_mmap("auto", prof, ram) == (prof == "interactive" or ram < 64)
            assert should_use_ple_mmap("off", prof, ram) is False
            assert should_use_ple_mmap(False, prof, ram) is False
            assert should_use_ple_mmap("on", prof, ram) is True
            assert should_use_ple_mmap(True, prof, ram) is True

    # 2) Two-Cap aware `auto` mode: stays True on <48 GiB; returns False on >=48 GiB (including interactive!) when it fits
    assert (
        should_use_ple_mmap(
            "auto", "interactive", 36, weights_bytes=modea_48h_w, ple_bytes=ple_b, mtp_bytes=mtp_b
        )
        is True
    )
    assert (
        should_use_ple_mmap(
            "auto", "interactive", 48, weights_bytes=xort3_w, ple_bytes=ple_b, mtp_bytes=mtp_b
        )
        is False
    )
    assert (
        should_use_ple_mmap(
            "auto", "interactive", 48, weights_bytes=oq4e_w, ple_bytes=ple_b, mtp_bytes=mtp_b
        )
        is True
    )
    assert (
        should_use_ple_mmap(
            "auto",
            "interactive",
            48,
            weights_bytes=oq4e_w,
            ple_bytes=ple_b,
            mtp_bytes=mtp_b,
            reserve_bytes=1_000_000_000,
        )
        is False
    )
    assert (
        should_use_ple_mmap(
            "auto", "batch", 48, weights_bytes=24_500_000_000, ple_bytes=ple_b, mtp_bytes=mtp_b
        )
        is True
    )
    # Explicit opt-in `off` always returns False (even on interactive / 36 GiB).
    assert (
        should_use_ple_mmap(
            "off", "interactive", 36, weights_bytes=modea_48h_w, ple_bytes=ple_b, mtp_bytes=mtp_b
        )
        is False
    )

    # Input validation guards.
    with pytest.raises(ValueError):
        can_fit_resident_ple(True, ple_b, host_ram_gib=48)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        can_fit_resident_ple(-1, ple_b, host_ram_gib=48)
    with pytest.raises(ValueError):
        ple_two_cap_bytes(48, max_uma_fraction=1.5)
    with pytest.raises(ValueError):
        ple_two_cap_bytes(0)


# ---------------------------------------------------------------------------
# 2. Chunk bounds (`<= 4` shards, `INT32_MAX` elems, `UINT32_MAX` bytes)
# ---------------------------------------------------------------------------


def test_validate_ple_chunk_bounds_int32_and_uint32_guards() -> None:
    # Real Qwen4-35B-A3B Q4_g32 PLE dimensions: ~160,000,512 rows x width 128 (12.800 GB total).
    qwen4_rows = 160_000_512
    qwen4_width = 128

    # 1 chunk -> 2.56B uint32 elems (> INT32_MAX) & 10.24 GB (> UINT32_MAX): must fail!
    with pytest.raises(ValueError, match="INT32_MAX|UINT32_MAX"):
        validate_ple_chunk_bounds(qwen4_rows, qwen4_width, num_shards=1)
    # 2 chunks -> 5.12 GB weight bytes (> UINT32_MAX): must fail!
    with pytest.raises(ValueError, match="UINT32_MAX"):
        validate_ple_chunk_bounds(qwen4_rows, qwen4_width, num_shards=2)
    # 3 chunks -> ~3.41 GB each: fits.
    starts3, ends3 = validate_ple_chunk_bounds(qwen4_rows, qwen4_width, num_shards=3)
    assert len(starts3) == 3 and starts3[0] == 0 and ends3[-1] == qwen4_rows
    # 4 chunks -> 4 x ~2.56 GB weights (12 <= 31 Metal buffers/stage): canonical layout.
    starts4, ends4 = validate_ple_chunk_bounds(qwen4_rows, qwen4_width, num_shards=4)
    assert len(starts4) == 4 and starts4[0] == 0 and ends4[-1] == qwen4_rows
    for lo, hi in zip(starts4, ends4):
        chunk_rows = hi - lo
        w_elems = chunk_rows * (qwen4_width // 8)
        w_bytes = w_elems * 4
        assert w_elems <= PLE_CHUNK_MAX_ELEMENTS
        assert w_bytes <= PLE_CHUNK_MAX_BYTES
        assert w_bytes <= 2_561_000_000

    # > 4 shards (would exceed 12-buffer budget / policy) or < 1 shard rejected.
    with pytest.raises(ValueError, match="num_shards"):
        validate_ple_chunk_bounds(qwen4_rows, qwen4_width, num_shards=PLE_RESIDENT_MAX_SHARDS + 1)
    with pytest.raises(ValueError, match="num_shards"):
        validate_ple_chunk_bounds(qwen4_rows, qwen4_width, num_shards=0)
    with pytest.raises(ValueError, match="divisible by 32"):
        validate_ple_chunk_bounds(1024, 16, num_shards=1)


# ---------------------------------------------------------------------------
# 3. `DeviceResidentShardedPLE` 0.0 ULP exact parity across shards/batches/boundaries
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_shards", [1, 2, 3, 4])
@pytest.mark.parametrize("source_kind", ["safetensors", "sidecar"])
def test_device_resident_sharded_ple_0ulp_parity_and_boundaries(
    tmp_path: Path, num_shards: int, source_kind: str
) -> None:
    vocab_size = 256
    eos_id = 250
    hasher = NGramHasher(
        vocab_size=vocab_size,
        ngram_size=3,
        heads_per_ngram=4,
        vocab_size_base=61,
        vocab_divisor=16,
        eos_token_id=eos_id,
    )
    row_width = 64
    # 5 uneven source safetensors shards so chunk boundaries straddle source shards!
    total = hasher.row_count
    s0 = total // 7
    s1 = total // 5
    s2 = total // 4
    s3 = total // 6
    s4 = total - (s0 + s1 + s2 + s3)
    src_dir = _make_multishard_q4_ple(
        tmp_path / f"ple_{num_shards}_{source_kind}",
        hasher,
        row_width=row_width,
        shard_splits=(s0, s1, s2, s3, s4),
        seed=100 + num_shards,
        weight_scale=(0.375 if (num_shards == 4 and source_kind == "safetensors") else None),
    )
    sidecar_path = None
    if source_kind == "sidecar":
        sidecar_path = tmp_path / f"ple_{num_shards}.sidecar"
        with DiskBackedShardedEmbedding(src_dir, hasher=hasher, use_mmap=True) as tmp_tbl:
            build_ple_sidecar(tmp_tbl, sidecar_path, chunk_rows=37)

    with (
        DiskBackedShardedEmbedding(
            src_dir, hasher=hasher, use_mmap=True, sidecar=sidecar_path
        ) as mmap_tbl,
        DiskBackedShardedEmbedding(
            src_dir, hasher=hasher, use_mmap=False, sidecar=sidecar_path
        ) as res_cpu_tbl,
        DeviceResidentShardedPLE(
            src_dir,
            hasher=hasher,
            sidecar=sidecar_path,
            num_shards=num_shards,
        ) as dev_tbl,
    ):
        assert dev_tbl.is_device_readable is True
        assert dev_tbl.use_mmap is False
        assert dev_tbl.num_shards == num_shards
        assert dev_tbl.metal_buffer_count == 3 * num_shards <= 12 <= 31
        assert dev_tbl.row_count == mmap_tbl.row_count
        assert dev_tbl.row_width == row_width
        assert dev_tbl.nbytes == mmap_tbl.row_count * mmap_tbl.row_stride
        assert sum(dev_tbl.chunk_row_counts) == mmap_tbl.row_count
        assert dev_tbl.fingerprint == mmap_tbl.fingerprint

        # A. Direct row-ID parity across 0, every chunk boundary (-1, 0, +1), out-of-order, and row_count - 1.
        boundary_rows: list[int] = [0, 1, mmap_tbl.row_count - 2, mmap_tbl.row_count - 1]
        for start, end in zip(dev_tbl.chunk_starts, dev_tbl.chunk_ends):
            for candidate in (start - 1, start, start + 1, end - 1, end):
                if 0 <= candidate < mmap_tbl.row_count:
                    boundary_rows.append(candidate)
        # Include out-of-order + duplicated IDs.
        rng = np.random.default_rng(42 + num_shards)
        rand_rows = rng.integers(0, mmap_tbl.row_count, size=64, dtype=np.int64).tolist()
        test_rows = np.array(list(reversed(boundary_rows)) + rand_rows + boundary_rows, dtype=np.int64)

        ref_mmap_bits = mmap_tbl.lookup_rows_cpu(test_rows)
        ref_res_bits = res_cpu_tbl.lookup_rows_cpu(test_rows)
        got_cpu_bits = dev_tbl.lookup_rows_cpu(test_rows)
        got_dev_bits = _bf16_u16(dev_tbl.lookup_rows_device(mx.array(test_rows, dtype=mx.int64)))
        np.testing.assert_array_equal(ref_mmap_bits, ref_res_bits)
        np.testing.assert_array_equal(got_cpu_bits, ref_mmap_bits)
        np.testing.assert_array_equal(got_dev_bits, ref_mmap_bits)

        # B. Token-ID N-gram parity across B=1, B=4, B=8 and T=1, 2, 5, 16,
        #    covering token 0, V_act - 1, EOS resets, and custom prev_host!
        v_last = vocab_size - 1
        for b in (1, 4, 8):
            for t in (1, 2, 5, 16):
                toks = rng.integers(0, vocab_size, size=(b, t), dtype=np.int64)
                toks[0, 0] = 0
                toks[-1, -1] = v_last
                if t >= 3:
                    toks[0, t // 2] = eos_id
                prev = rng.integers(0, vocab_size, size=(b, hasher.context_len), dtype=np.int64)
                prev[0, -1] = eos_id
                toks_mx = mx.array(toks, dtype=mx.int32)

                for eff_prev in (None, prev):
                    ref_mmap, ref_hist = mmap_tbl.lookup_cpu(toks, eff_prev)
                    ref_res, _ = res_cpu_tbl.lookup_cpu(toks, eff_prev)
                    got_cpu, got_hist = dev_tbl.lookup_cpu(toks, eff_prev)
                    got_dev = dev_tbl.lookup_device(toks_mx, eff_prev)
                    got_lookup_host = dev_tbl.lookup(toks, eff_prev)
                    got_lookup_dev = dev_tbl.lookup(toks_mx, eff_prev)

                    ref_u16 = _bf16_u16(ref_mmap)
                    np.testing.assert_array_equal(_bf16_u16(ref_res), ref_u16)
                    np.testing.assert_array_equal(_bf16_u16(got_cpu), ref_u16)
                    np.testing.assert_array_equal(_bf16_u16(got_dev), ref_u16)
                    np.testing.assert_array_equal(_bf16_u16(got_lookup_host), ref_u16)
                    np.testing.assert_array_equal(_bf16_u16(got_lookup_dev), ref_u16)
                    np.testing.assert_array_equal(got_hist, ref_hist)

        # C. PrefillPLEPrefetcher parity (background thread CPU reads without touching MLX).
        seq = rng.integers(0, vocab_size, size=(2, 13), dtype=np.int64)
        with PrefillPLEPrefetcher(mmap_tbl, seq, chunk_size=5) as pf_ref, PrefillPLEPrefetcher(
            dev_tbl, seq, chunk_size=5
        ) as pf_dev:
            for (sl_r, arr_r, h_r), (sl_d, arr_d, h_d) in zip(pf_ref, pf_dev):
                assert sl_r == sl_d
                np.testing.assert_array_equal(_bf16_u16(arr_d), _bf16_u16(arr_r))
                np.testing.assert_array_equal(h_d, h_r)

        # D. `from_disk_embedding` helper matches bit-for-bit.
        with DeviceResidentShardedPLE.from_disk_embedding(mmap_tbl, num_shards=num_shards) as via_disk:
            sample = mx.array([[0, v_last, eos_id, 17]], dtype=mx.int32)
            np.testing.assert_array_equal(
                _bf16_u16(via_disk.lookup_device(sample, None)),
                _bf16_u16(dev_tbl.lookup_device(sample, None)),
            )

        # E. Rolling resident weight accounting sees DeviceResidentShardedPLE._resident bytes (+ tiny metadata arrays).
        fake_model = SimpleNamespace(ple_embeddings={1: dev_tbl}, _cold_lm_head=None)
        est_gib = _estimate_resident_weight_gib(fake_model)
        assert est_gib is not None
        extra_meta = int(dev_tbl._chunk_ends_mx.nbytes) + (
            int(dev_tbl._scale_mx.nbytes) if dev_tbl._scale_mx is not None else 0
        )
        assert abs(est_gib * (1 << 30) - (dev_tbl.nbytes + extra_meta)) < 1.0


def test_device_resident_sharded_ple_zero_sync_streaming_g32_guard_and_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hasher = NGramHasher(
        vocab_size=128,
        ngram_size=3,
        heads_per_ngram=4,
        vocab_size_base=41,
        vocab_divisor=16,
    )
    src_dir = _make_multishard_q4_ple(
        tmp_path / "stream_ple", hasher, row_width=64, shard_splits=(4,), seed=77
    )

    # 1. Verify streaming load uses bounded `read_into` (never bulk full-table `SafeTensorMMap.read`).
    read_into_sizes: list[int] = []
    bulk_read_sizes: list[int] = []
    orig_read_into = SafeTensorMMap.read_into
    orig_read = SafeTensorMMap.read

    def _spy_read_into(self, offset: int, size: int, dst_mv: memoryview) -> None:
        read_into_sizes.append(int(size))
        return orig_read_into(self, offset, size, dst_mv)

    def _spy_read(self, offset: int, size: int) -> bytes:
        # Ignore safetensors 8-byte / header reads (offset == 0 or 8)
        if offset > 8:
            bulk_read_sizes.append(int(size))
        return orig_read(self, offset, size)

    with monkeypatch.context() as mp:
        mp.setattr(SafeTensorMMap, "read_into", _spy_read_into)
        mp.setattr(SafeTensorMMap, "read", _spy_read)
        dev_tbl = DeviceResidentShardedPLE(src_dir, hasher=hasher, num_shards=4)

    try:
        assert read_into_sizes, "Expected streaming SafeTensorMMap.read_into calls"
        assert max(read_into_sizes) <= (8 << 20)
        assert bulk_read_sizes == [], f"Unexpected bulk SafeTensorMMap.read calls: {bulk_read_sizes}"

        # 2. Verify ZERO host sync during `lookup_device(inputs, prev_host)`!
        lazy_inputs = mx.array([[0, 7, 127, 42]], dtype=mx.int32) + mx.array(0, dtype=mx.int32)
        prev_host = np.array([[hasher.eos_token_id, 5]], dtype=np.int64)
        real_eval = mx.eval

        def _forbid_eval(*_a: Any, **_kw: Any) -> None:
            raise AssertionError("lookup_device must not invoke mx.eval / host sync")

        with monkeypatch.context() as mp:
            mp.setattr(mx, "eval", _forbid_eval)
            out_lazy = dev_tbl.lookup_device(lazy_inputs, prev_host)
            assert isinstance(out_lazy, mx.array)
            assert tuple(int(d) for d in out_lazy.shape) == (1, 4, hasher.ngram_heads * 64)
            assert out_lazy.dtype == mx.bfloat16

        # Materialize after restoring `mx.eval` and verify bit-exact parity.
        real_eval(out_lazy)
        with DiskBackedShardedEmbedding(src_dir, hasher=hasher, use_mmap=True) as ref_tbl:
            ref_out, _ = ref_tbl.lookup_cpu(np.array([[0, 7, 127, 42]], dtype=np.int64), prev_host)
            np.testing.assert_array_equal(_bf16_u16(out_lazy), _bf16_u16(ref_out))
    finally:
        # 3. Verify `close()` releases all chunk references cleanly & is idempotent.
        assert dev_tbl.nbytes > 0
        dev_tbl.close()
        assert dev_tbl.nbytes == 0
        assert dev_tbl.metal_buffer_count == 0
        assert dev_tbl._w_chunks == ()
        assert dev_tbl._s_chunks == ()
        assert dev_tbl._b_chunks == ()
        assert dev_tbl._resident == ()
        # Second close is a safe no-op.
        dev_tbl.close()
        with pytest.raises(RuntimeError, match="closed"):
            dev_tbl.lookup_device(mx.array([[1, 2]], dtype=mx.int32), None)
        with pytest.raises(RuntimeError, match="closed"):
            dev_tbl.lookup_rows_cpu(np.array([0], dtype=np.int64))
        with pytest.raises(RuntimeError, match="closed"):
            dev_tbl.lookup(np.array([[1]], dtype=np.int64))

    # 4. Enforce native Q4_g32 (reject row-wide Q4_g128 and dense BF16).
    g128_dir = _make_multishard_q4_ple(
        tmp_path / "ple_g128", hasher, row_width=128, shard_splits=(2,), seed=99, group_size=128
    )
    with pytest.raises(ValueError, match="Q4_g32"):
        DeviceResidentShardedPLE(g128_dir, hasher=hasher, row_width=128, num_shards=2)


# ---------------------------------------------------------------------------
# 4. Model wiring (`lookup_device`, single-submission MTP, `close()` MPP cleanup)
# ---------------------------------------------------------------------------


def _tiny_ple_model(
    tmp_path: Path,
    *,
    device_ple: bool,
    load_mtp: bool = False,
    seed: int = 123,
) -> Qwen4LanguageModel:
    mx.random.seed(seed)
    cfg = Qwen4Config(
        hidden_size=32,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        hc_count=2,
        hc_lowrank=8,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        ple_layer_ids=[2],
        ple_embed_dim=128,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=31,
        make_ngram_vocab_size_divisible_by=16,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=8,
        indexer_compress_ratio=4,
        vocab_size=64,
        eos_token_id=60,
    )
    model = Qwen4LanguageModel(cfg, load_mtp=load_mtp)
    model.apply(
        lambda w: (mx.random.normal(w.shape) * 0.05).astype(mx.bfloat16)
        if w.dtype == mx.float32  # guard: allow-fp32
        else w
    )
    lm_w = (mx.random.normal((cfg.vocab_size, cfg.hidden_size)) * 0.05).astype(mx.bfloat16)
    qw, qsc, qb = mx.quantize(lm_w, group_size=32, bits=6)
    model.lm_head = HeadRows(qw, qsc, qb, spec={"group_size": 32, "bits": 6, "mode": "affine"})
    model.active_vocab_size = cfg.vocab_size

    hasher = NGramHasher(
        vocab_size=cfg.vocab_size,
        ngram_size=cfg.ngram_size,
        heads_per_ngram=cfg.heads_per_ngram,
        vocab_size_base=cfg.ngram_vocab_size_base,
        vocab_divisor=cfg.make_ngram_vocab_size_divisible_by,
        eos_token_id=cfg.eos_id,
    )
    row_width = cfg.ple_embed_dim // hasher.ngram_heads
    ple_dir = tmp_path / f"model_ple_{seed}"
    if not ple_dir.exists():
        _make_multishard_q4_ple(ple_dir, hasher, row_width=row_width, shard_splits=(3,), seed=seed + 50)
    if device_ple:
        model.ple_embeddings[1] = DeviceResidentShardedPLE(
            ple_dir, hasher=hasher, row_width=row_width, num_shards=4
        )
    else:
        model.ple_embeddings[1] = DiskBackedShardedEmbedding(
            ple_dir, hasher=hasher, row_width=row_width, use_mmap=True
        )
    model.pack()
    if model.mtp is not None:
        model.mtp.pack()
    return model


def test_model_lookup_device_wiring_and_single_submission_mtp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ref_model = _tiny_ple_model(tmp_path, device_ple=False, load_mtp=True, seed=314)
    dev_model = _tiny_ple_model(tmp_path, device_ple=True, load_mtp=True, seed=314)
    try:
        assert can_use_single_submission_mtp(ref_model) is False
        assert can_use_single_submission_mtp(dev_model) is True

        # Spy on lookup_device vs lookup_cpu on `dev_model`.
        dev_tbl = dev_model.ple_embeddings[1]
        dev_calls = 0
        cpu_calls = 0
        orig_dev = dev_tbl.lookup_device
        orig_cpu = dev_tbl.lookup_cpu

        def _spy_dev(inp: mx.array, prev_host: Any = None) -> mx.array:
            nonlocal dev_calls
            dev_calls += 1
            return orig_dev(inp, prev_host)

        def _spy_cpu(*a: Any, **kw: Any) -> Any:
            nonlocal cpu_calls
            cpu_calls += 1
            return orig_cpu(*a, **kw)

        monkeypatch.setattr(dev_tbl, "lookup_device", _spy_dev)
        monkeypatch.setattr(dev_tbl, "lookup_cpu", _spy_cpu)

        # 1. `forward_streams` B=4 (stateless, stateful, and ragged) -> exact parity & uses `lookup_device`.
        toks_np = np.array(
            [[0, 5, 11, 63], [3, 60, 9, 2], [1, 2, 3, 4], [63, 0, 7, 8]], dtype=np.int32
        )
        toks_mx = mx.array(toks_np, dtype=mx.int32)

        ref_stateless = ref_model.forward_streams(toks_mx, host_token_ids=toks_np)
        dev_stateless = dev_model.forward_streams(toks_mx, host_token_ids=None)
        np.testing.assert_array_equal(_bf16_u16(dev_stateless), _bf16_u16(ref_stateless))
        assert dev_calls == 1 and cpu_calls == 0

        c_ref = ref_model.make_rolling_cache(16, b_slots=4)
        c_dev = dev_model.make_rolling_cache(16, b_slots=4)
        ref_ragged = ref_model.forward_streams(
            toks_mx, c_ref, host_token_ids=toks_np, valid_lengths=(4, 2, 3, 1)
        )
        dev_ragged = dev_model.forward_streams(
            toks_mx, c_dev, host_token_ids=toks_np, valid_lengths=(4, 2, 3, 1)
        )
        np.testing.assert_array_equal(_bf16_u16(dev_ragged), _bf16_u16(ref_ragged))
        np.testing.assert_array_equal(c_dev.ple_states[1].prev_tokens, c_ref.ple_states[1].prev_tokens)
        assert dev_calls == 2 and cpu_calls == 0

        # 1b. `finish_decode_b1` dispatches through `lookup_device` with 0.0 ULP PLE parity
        #     (stub `_decode_b1_layer`/`b1.hc_norm`/`_mix_hc_b1` since fast-b1 Metal kernels require 2048x4).
        import fast_qwen4.model as model_mod

        b1_ref_c = ref_model.make_cache(16, batch_size=1)
        b1_dev_c = dev_model.make_cache(16, batch_size=1)
        b1_tok_np = np.array([[19]], dtype=np.int32)
        seen_ref_ple: list[mx.array] = []
        seen_dev_ple: list[mx.array] = []
        with monkeypatch.context() as mp:
            mp.setattr(
                ref_model,
                "_decode_b1_layer",
                lambda i, h, normed, cache, ple_embeds=None: (
                    seen_ref_ple.append(ple_embeds) if ple_embeds is not None else None,
                    (h, h),
                )[1],
            )
            mp.setattr(
                dev_model,
                "_decode_b1_layer",
                lambda i, h, normed, cache, ple_embeds=None: (
                    seen_dev_ple.append(ple_embeds) if ple_embeds is not None else None,
                    (h, h),
                )[1],
            )
            mp.setattr(model_mod.b1, "hc_norm", lambda h, _norm: h)
            mp.setattr(model_mod, "_mix_hc_b1", lambda mixer, normed, use_fast=None: normed)
            seed_h = mx.zeros((1, 1, ref_model.config.hidden_size * ref_model.config.hc_count), dtype=mx.bfloat16)
            ref_model.finish_decode_b1((seed_h, seed_h), b1_ref_c, b1_tok_np)
            dev_model.finish_decode_b1((seed_h, seed_h), b1_dev_c, b1_tok_np)
        assert len(seen_ref_ple) == 1 and len(seen_dev_ple) == 1
        np.testing.assert_array_equal(_bf16_u16(seen_dev_ple[0]), _bf16_u16(seen_ref_ple[0]))
        np.testing.assert_array_equal(
            b1_dev_c.ple_states[1].prev_tokens, b1_ref_c.ple_states[1].prev_tokens
        )
        assert dev_calls == 3 and cpu_calls == 0

        # 2. `forward_verify_mtp(..., host_token_ids=None)` single-submission parity.
        v_ref_c = ref_model.make_cache(16, batch_size=1)
        v_dev_c = dev_model.make_cache(16, batch_size=1)
        v_toks_np = np.array([[0, 12, 60, 63]], dtype=np.int32)
        v_toks_mx = mx.array(v_toks_np, dtype=mx.int32)
        (ref_mix, _), ref_am, tx_r = ref_model.forward_verify_mtp(
            v_toks_mx, v_ref_c, host_token_ids=v_toks_np
        )
        (dev_mix, _), dev_am, tx_d = dev_model.forward_verify_mtp(
            v_toks_mx, v_dev_c, host_token_ids=None
        )
        np.testing.assert_array_equal(_bf16_u16(dev_mix), _bf16_u16(ref_mix))
        mx.eval(ref_am, dev_am)  # guard: allow-eval
        np.testing.assert_array_equal(np.asarray(dev_am), np.asarray(ref_am))
        tx_r.commit(3, v_toks_np[0, :3])
        tx_d.commit(3, v_toks_np[0, :3])
        np.testing.assert_array_equal(
            v_dev_c.ple_states[1].prev_tokens, v_ref_c.ple_states[1].prev_tokens
        )
        assert dev_calls == 4 and cpu_calls == 0

        # 3. End-to-end `run_decode_mtp(..., require_single_submission=True)` with DeviceResidentShardedPLE!
        class _ToyTok:
            eos_token_id = 999
            endoftext_id = 999
            vocab_size = 64

            def encode(self, text: str) -> list[int]:
                return [1 + (ord(c) % 50) for c in text]

            def decode(self, ids: list[int], **_kw: Any) -> str:
                return ",".join(str(i) for i in ids)

        tok = _ToyTok()
        with FastQwen4Engine(model=dev_model, tokenizer=tok, prefix_cache_mb=0) as eng:
            # Verify no ZipfianPackedPLECache allocated for `use_mmap=False` resident PLE!
            assert eng._get_ple_packed_caches() == {}
            baseline = eng.generate("hello", max_tokens=6, speculative=False)

            prompt_ids = tok.encode("hello")
            cache = dev_model.make_cache(len(prompt_ids) + 12)
            tracker = _MtpDraftTracker(dev_model, len(prompt_ids) + 16)
            last_s = eng._prefill_with_streams(prompt_ids, cache, tracker)
            dev_calls = 0
            cpu_calls = 0
            eval_calls: list[int] = []
            real_eval = mx.eval

            def _spy_eval(*args: Any, **kw: Any) -> Any:
                eval_calls.append(len(args))
                return real_eval(*args, **kw)

            b1_state = Qwen4B1State(
                doc_index=0,
                phase="answer",
                cache=cache,
                next_position=len(prompt_ids),
                last_streams=last_s,
                context_ids=tuple(prompt_ids),
                output_ids=(),
                remaining_tokens=6,
                grammar=None,
                matcher=None,
                rng=np.random.default_rng(0),
                temperature=0.0,
                top_p=1.0,
                stop_ids=eng.stop_ids,
                loop_abort=True,
                telemetry=None,
            )
            with monkeypatch.context() as mp:
                mp.setattr(mx, "eval", _spy_eval)
                got = run_decode_mtp(
                    eng,
                    b1_state,
                    draft_k=3,
                    mtp_tracker=tracker,
                    require_single_submission=True,
                )
            stats = dict(eng.last_mtp_stats)
            assert got.token_ids == baseline.token_ids
            assert stats["mode"] == "single_submission"
            assert stats["single_submission"] is True
            assert stats["rounds"] >= 1
            assert len(eval_calls) == stats["rounds"] + stats["ordinary_steps"]
            assert dev_calls >= stats["rounds"]
            assert cpu_calls == 0
    finally:
        ref_model.close()
        dev_model.close()


def test_qwen4_language_model_close_clears_mpp_pack_states_idempotently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _tiny_ple_model(tmp_path, device_ple=True, load_mtp=False, seed=2026)

    # Attach real `MppPackState`s holding synthetic `w_meta` entries on model & a packed bucket.
    state_model = MppPackState(enabled=True, apple10_nax=True)
    state_model.packed_weights[101] = ("w_meta_model",)
    state_bucket = MppPackState(enabled=True, apple10_nax=True)
    state_bucket.packed_weights[202] = ("w_meta_bucket",)
    model._mpp_state = state_model  # type: ignore[attr-defined]
    model.layers[0].linear_attn._packed = (  # type: ignore[attr-defined]
        SimpleNamespace(buckets=(SimpleNamespace(_mpp_state=state_bucket),)),
    )

    import fast_qwen4.model as model_mod

    clear_calls: list[int] = []
    real_clear = model_mod.clear_qwen4_mpp_pack_states

    def _spy_clear(target: Any, **kw: Any) -> int:
        cleared = real_clear(target, **kw)
        clear_calls.append(cleared)
        return cleared

    monkeypatch.setattr(model_mod, "clear_qwen4_mpp_pack_states", _spy_clear)

    # First close clears both states and releases PLE chunks.
    model.close()
    assert clear_calls == [2]
    assert state_model.packed_weights == {}
    assert state_bucket.packed_weights == {}
    assert model.ple_embeddings[1].nbytes == 0

    # Second close is completely idempotent and does not raise.
    model.close()
    assert len(clear_calls) == 2

    # Exception safety: even if `clear_qwen4_mpp_pack_states` raises, `model.close()` stays clean.
    monkeypatch.setattr(
        model_mod,
        "clear_qwen4_mpp_pack_states",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("boom-mpp-clear")),
    )
    model.close()


# ---------------------------------------------------------------------------
# 5. CLI `--ple-mmap off` with `--ple-path` / `FAST_QWEN4_PLE_PATH` & Two-Cap guard
# ---------------------------------------------------------------------------


def test_cli_ple_mmap_off_with_override_and_two_cap_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import fast_qwen4.engine as eng_mod
    import fast_shared.hw_check as hw_check_mod

    seen_kwargs: list[dict[str, Any]] = []

    class _SpyEngine:
        def __init__(self, **kwargs: Any) -> None:
            seen_kwargs.append(kwargs)

        def generate(self, prompt: str, **_kw: Any) -> SimpleNamespace:
            return SimpleNamespace(text=f"ok:{prompt}", finish_reason="stop")

        def close(self) -> None:
            pass

    monkeypatch.setattr(eng_mod, "FastQwen4Engine", _SpyEngine)
    monkeypatch.delenv("FAST_QWEN4_PLE_PATH", raising=False)
    monkeypatch.delenv("FAST_QWEN4_FORCE_PLE_RESIDENT", raising=False)

    # Pure-Python CLI Two-Cap helper matches ple.ple_two_cap_bytes across all buckets.
    for gb in (8, 16, 24, 36, 48, 64):
        assert cli_module._cli_two_cap_bytes(gb) == ple_two_cap_bytes(gb)[0]

    # Small real PLE file in tmp_path.
    small_ple = tmp_path / "small.ple"
    small_ple.write_bytes(b"\x00" * 4096)

    # 1. 48 GiB host: `--ple-mmap off --ple-path ...` and `FAST_QWEN4_PLE_PATH` both succeed!
    with monkeypatch.context() as mp:
        mp.setattr(hw_check_mod, "host_phys_memory_gib", lambda default=48.0: 48.0)
        rc1 = cli_module.main(
            ["generate", "hello", "--ple-mmap", "off", "--ple-path", str(small_ple)]
        )
        assert rc1 == 0
        assert seen_kwargs[-1]["ple_mmap"] == "off"
        assert seen_kwargs[-1]["ple_path"] == str(small_ple)

        mp.setenv("FAST_QWEN4_PLE_PATH", str(small_ple))
        rc2 = cli_module.main(["generate", "hello", "--ple-mmap", "off"])
        assert rc2 == 0
        assert seen_kwargs[-1]["ple_mmap"] == "off"

    # 2. Oversized 38 GB sparse PLE file on 48 GiB (< 40.20 GB binary trap, > 36.44 GB usable Two-Cap)
    #    MUST fail closed unless FAST_QWEN4_FORCE_PLE_RESIDENT=1!
    oversized_ple = tmp_path / "oversized_38gb.ple"
    with open(oversized_ple, "wb") as fp:
        fp.truncate(38_000_000_000)

    seen_kwargs.clear()
    with monkeypatch.context() as mp:
        mp.setattr(hw_check_mod, "host_phys_memory_gib", lambda default=48.0: 48.0)
        with pytest.raises(SystemExit) as excinfo:
            cli_module.main(
                ["generate", "hello", "--ple-mmap", "off", "--ple-path", str(oversized_ple)]
            )
        assert excinfo.value.code == 2
        assert seen_kwargs == []

        mp.setenv("FAST_QWEN4_FORCE_PLE_RESIDENT", "1")
        rc_force = cli_module.main(
            ["generate", "hello", "--ple-mmap", "off", "--ple-path", str(oversized_ple)]
        )
        assert rc_force == 0
        assert len(seen_kwargs) == 1

    # 3. Direct budget helper check: 36 GiB modea_48h fits, modea_112h fails closed unless forced.
    cli_module._validate_ple_mmap_off_budget(
        None,
        host_ram_gib=36.0,
        weights_bytes=13_650_000_000,
        mtp_bytes=510_000_000,
        ple_bytes=12_800_000_000,
    )
    with pytest.raises(ValueError, match="Two-Cap"):
        cli_module._validate_ple_mmap_off_budget(
            None,
            host_ram_gib=36.0,
            weights_bytes=15_920_000_000,
            mtp_bytes=510_000_000,
            ple_bytes=12_800_000_000,
        )
    cli_module._validate_ple_mmap_off_budget(
        None,
        host_ram_gib=36.0,
        weights_bytes=15_920_000_000,
        mtp_bytes=510_000_000,
        ple_bytes=12_800_000_000,
        force=True,
    )

    # 4. WARNING 2 regression: multi-shard checkpoint directory with HUGE non-PLE tensors
    #    (50 GB header-declared weights across sparse safetensors shards) + small `.ngram_embedding.`
    #    tensors (1 MB) MUST measure ONLY `.ngram_embedding.` bytes and PASS Two-Cap on 48 GiB!
    def _write_sparse_safetensors_header(path: Path, header_dict: dict[str, Any], total_data_bytes: int) -> None:
        hdr_bytes = json.dumps(header_dict, separators=(",", ":")).encode("utf-8")
        with open(path, "wb") as fp:
            fp.write(struct.pack("<Q", len(hdr_bytes)))
            fp.write(hdr_bytes)
            fp.truncate(8 + len(hdr_bytes) + total_data_bytes)

    ckpt_dir = tmp_path / "base_checkpoint_dir"
    ckpt_dir.mkdir()
    _write_sparse_safetensors_header(
        ckpt_dir / "model-00001-of-00002.safetensors",
        {
            "model.layers.0.mlp.experts.weight": {
                "dtype": "U32",
                "shape": [1024, 1024],
                "data_offsets": [0, 30_000_000_000],
            },
        },
        30_000_000_000,
    )
    _write_sparse_safetensors_header(
        ckpt_dir / "model-00002-of-00002.safetensors",
        {
            "model.layers.1.mlp.experts.weight": {
                "dtype": "U32",
                "shape": [1024, 1024],
                "data_offsets": [0, 20_000_000_000],
            },
            "model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.weight": {
                "dtype": "U32",
                "shape": [16384, 16],
                "data_offsets": [20_000_000_000, 20_001_048_576],
            },
            "model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.scales": {
                "dtype": "BF16",
                "shape": [16384, 4],
                "data_offsets": [20_001_048_576, 20_001_179_648],
            },
            "model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.biases": {
                "dtype": "BF16",
                "shape": [16384, 4],
                "data_offsets": [20_001_179_648, 20_001_310_720],
            },
        },
        20_001_310_720,
    )
    # Without index json: scans shard headers, counts strictly 1,310,720 PLE bytes (NOT 50 GB!).
    assert cli_module._measure_ple_override_bytes(str(ckpt_dir)) == 1_310_720
    seen_kwargs.clear()
    with monkeypatch.context() as mp:
        mp.setattr(hw_check_mod, "host_phys_memory_gib", lambda default=48.0: 48.0)
        rc_dir = cli_module.main(
            ["generate", "hello", "--ple-mmap", "off", "--ple-path", str(ckpt_dir)]
        )
        assert rc_dir == 0
        assert len(seen_kwargs) == 1

    # With model.safetensors.index.json: inspects only matching shard and returns exact 1,310,720 bytes.
    (ckpt_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "model.layers.0.mlp.experts.weight": "model-00001-of-00002.safetensors",
                    "model.layers.1.mlp.experts.weight": "model-00002-of-00002.safetensors",
                    "model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.weight": "model-00002-of-00002.safetensors",
                    "model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.scales": "model-00002-of-00002.safetensors",
                    "model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.biases": "model-00002-of-00002.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )
    assert cli_module._measure_ple_override_bytes(str(ckpt_dir)) == 1_310_720

    # Single monolithic safetensors file with 50 GB non-PLE + 1.3 MB PLE also counts strictly PLE bytes.
    assert (
        cli_module._measure_ple_override_bytes(str(ckpt_dir / "model-00002-of-00002.safetensors"))
        == 1_310_720
    )

    # 5. WARNING 3 regression: `--ple-mmap off` WITHOUT `--ple-path` fails closed on 16 GiB host unless forced.
    seen_kwargs.clear()
    with monkeypatch.context() as mp:
        mp.setattr(hw_check_mod, "host_phys_memory_gib", lambda default=48.0: 16.0)
        mp.delenv("FAST_QWEN4_PLE_PATH", raising=False)
        mp.delenv("FAST_QWEN4_FORCE_PLE_RESIDENT", raising=False)
        with pytest.raises(SystemExit) as excinfo:
            cli_module.main(["generate", "hello", "--ple-mmap", "off"])
        assert excinfo.value.code == 2
        assert seen_kwargs == []

        mp.setenv("FAST_QWEN4_FORCE_PLE_RESIDENT", "1")
        rc_forced_no_path = cli_module.main(["generate", "hello", "--ple-mmap", "off"])
        assert rc_forced_no_path == 0
        assert len(seen_kwargs) == 1

    # 6. NIT 7c regression: `_cli_two_cap_bytes` validates `max_uma_fraction` strictly in (0, 1].
    for bad_frac in (0.0, -0.5, 1.01, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="max_uma_fraction"):
            cli_module._cli_two_cap_bytes(48.0, max_uma_fraction=bad_frac)  # type: ignore[arg-type]


def test_ple_state_advance_history_atomic_valid_lengths_validation() -> None:
    """WARNING 6 regression: invalid `valid_lengths` in slot 1 MUST NOT partially mutate slot 0."""
    state = PLEState(b_slots=2, channels=16, state_len=3, context_len=2, eos_token_id=99)
    state.prev_tokens[:] = np.array([[10, 11], [20, 21]], dtype=np.int64)
    before = state.prev_tokens.copy()
    toks = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int64)

    for bad_lens in ((2, -1), (2, 4), (2, True), (2, np.bool_(True))):
        with pytest.raises(ValueError, match="valid_lengths"):
            state.advance_history(toks, valid_lengths=bad_lens)
        np.testing.assert_array_equal(state.prev_tokens, before)

    # Even when T == 0, invalid `valid_lengths` must still raise cleanly.
    empty_toks = np.empty((2, 0), dtype=np.int64)
    with pytest.raises(ValueError, match="valid_lengths"):
        state.advance_history(empty_toks, valid_lengths=(0, -1))
    np.testing.assert_array_equal(state.prev_tokens, before)

    # Valid call updates both slots cleanly.
    state.advance_history(toks, valid_lengths=(2, 1))
    np.testing.assert_array_equal(
        state.prev_tokens, np.array([[1, 2], [21, 4]], dtype=np.int64)
    )
