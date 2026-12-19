"""Pure-CPU unit tests for `fs-sjvp` Part A `MMapEmbeddingTable` fixes:
1. MRU-preserving LRU eviction order (`n_miss < cap`, `== cap`, `> cap`, `cap == 2048`, duplicates, edge caps).
2. Coalesced miss span reads via `_coalesce_row_spans` and bounded transient gap-fill scratch.
3. Bit-exact pure-NumPy GPU-FMA single-rounded affine (`q4`/`q6`/`q8`) and dense cross-dtype miss decode (zero `mx.eval` / `mx.dequantize`).
4. Optional `host_token_ids` kwarg on `lookup()` / `__call__()`.
"""

from __future__ import annotations

from collections import OrderedDict
import ctypes
from fractions import Fraction
import json
import math
from pathlib import Path
import struct
import sys
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from fast_shared import cold_head as cold_head_mod
from fast_shared.cold_head import MMapEmbeddingTable, SafeTensorMMap


@pytest.fixture(autouse=True)
def _force_cpu_device():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, tuple[int, ...], bytes]]) -> Path:
    header: dict[str, Any] = {}
    offset = 0
    payloads: list[bytes] = []
    for key, (dt, shape, raw) in tensors.items():
        header[key] = {"dtype": dt, "shape": list(shape), "data_offsets": [offset, offset + len(raw)]}
        offset += len(raw)
        payloads.append(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as fp:
        fp.write(struct.pack("<Q", len(hdr_bytes)))
        fp.write(hdr_bytes)
        for payload in payloads:
            fp.write(payload)
    return path


def _make_dense_bf16_id_table(path: Path, vocab: int, hidden: int = 16) -> Path:
    """Create a BF16 embedding table where row `i` encodes `i` uniquely in cols 0..1 (`uint16` raw bits)."""
    raw = np.zeros((vocab, hidden), dtype=np.dtype("<u2"))
    ids = np.arange(vocab, dtype=np.uint32)
    raw[:, 0] = (ids & np.uint32(0xFFFF)).astype(np.dtype("<u2"))
    raw[:, 1] = ((ids >> np.uint32(16)) & np.uint32(0xFFFF)).astype(np.dtype("<u2"))
    raw[:, 2] = ((ids * np.uint32(2654435761)) >> np.uint32(16)).astype(np.dtype("<u2"))
    return _write_safetensors(path, {"model.embed_tokens.weight": ("BF16", (vocab, hidden), raw.tobytes("C"))})


def _raw_bits(arr: mx.array) -> np.ndarray:
    c = mx.contiguous(arr)
    mx.eval(c)
    raw_dt = np.dtype("<u2") if c.dtype in (mx.bfloat16, mx.float16) else np.dtype("<u4")
    return np.frombuffer(memoryview(c), dtype=raw_dt).reshape(tuple(int(d) for d in c.shape)).copy()


def _mx_dtype_for(kind: str) -> mx.Dtype:
    if kind == "BF16":
        return mx.bfloat16
    if kind == "F16":
        return mx.float16
    return mx.float32  # guard: allow-fp32


def _bf16_u16_to_f32_ref(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.dtype("<u4")) << np.uint32(16)).view(np.dtype("<f4"))


def _f32_to_bf16_u16_ref(a_f32: np.ndarray) -> np.ndarray:
    buf = np.array(a_f32, dtype=np.dtype("<f4"), copy=True, order="C")
    u = buf.view(np.dtype("<u4"))
    is_nan = (u & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    with np.errstate(over="ignore"):
        u += np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    u &= np.uint32(0xFFFF0000)
    np.copyto(u, np.uint32(0x7FC00000), where=is_nan)
    return (u >> np.uint32(16)).astype(np.dtype("<u2"))


def _unpack_affine_q_ref(w_u32: np.ndarray, *, bits: int, hidden: int) -> np.ndarray:
    n_rows = int(w_u32.shape[0])
    wb = np.ascontiguousarray(w_u32, dtype=np.dtype("<u4")).view(np.uint8)
    if bits == 8:
        return wb.reshape(n_rows, hidden)
    if bits == 4:
        q = np.empty((n_rows, hidden), dtype=np.uint8)
        q[:, 0::2] = wb & np.uint8(0x0F)
        q[:, 1::2] = wb >> np.uint8(4)
        return q
    if bits == 6:
        w3 = wb.reshape(n_rows, -1, 3)
        q = np.empty((n_rows, w3.shape[1], 4), dtype=np.uint8)
        b0, b1, b2 = w3[..., 0], w3[..., 1], w3[..., 2]
        q[..., 0] = b0 & np.uint8(0x3F)
        q[..., 1] = (b0 >> np.uint8(6)) | ((b1 & np.uint8(0x0F)) << np.uint8(2))
        q[..., 2] = (b1 >> np.uint8(4)) | ((b2 & np.uint8(0x03)) << np.uint8(4))
        q[..., 3] = b2 >> np.uint8(2)
        return q.reshape(n_rows, hidden)
    raise ValueError(f"Unsupported bits={bits}")


def _ref_affine_gpu_fma_bits(
    w_u32: np.ndarray,
    s_raw: np.ndarray,
    b_raw: np.ndarray,
    *,
    sb_kind: str,
    bits: int,
    gs: int,
    out_kind: str,
) -> np.ndarray:
    """Single-rounded MLX Metal GPU-FMA affine reference (`fma(s, q, b)` in `sb_kind`, then cast)."""
    vocab, s_cols = int(s_raw.shape[0]), int(s_raw.shape[1])
    hidden = s_cols * gs
    q_u8 = _unpack_affine_q_ref(w_u32, bits=bits, hidden=hidden).reshape(vocab, s_cols, gs)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        if sb_kind == "BF16":
            s_d = _bf16_u16_to_f32_ref(s_raw).astype(np.float64)
            b_d = _bf16_u16_to_f32_ref(b_raw).astype(np.float64)
            val_f32 = (q_u8.astype(np.float64) * s_d[:, :, None] + b_d[:, :, None]).astype(np.dtype("<f4"))
            sb_bf = _f32_to_bf16_u16_ref(val_f32).reshape(vocab, hidden)
            if out_kind == "BF16":
                return sb_bf
            sb_f32 = _bf16_u16_to_f32_ref(sb_bf)
            if out_kind == "F32":
                return sb_f32.view(np.dtype("<u4"))
            return sb_f32.astype(np.dtype("<f2")).view(np.dtype("<u2"))
        if sb_kind == "F16":
            s_d = s_raw.astype(np.float64)
            b_d = b_raw.astype(np.float64)
            sb_h = (q_u8.astype(np.float64) * s_d[:, :, None] + b_d[:, :, None]).astype(np.dtype("<f2")).reshape(vocab, hidden)
            u_h = sb_h.view(np.dtype("<u2")).copy()
            u_h[(u_h & np.uint16(0x7FFF)) > np.uint16(0x7C00)] = np.uint16(0x7E00)
            if out_kind == "F16":
                return u_h
            sb_f32 = u_h.view(np.dtype("<f2")).astype(np.dtype("<f4"))
            if out_kind == "F32":
                return sb_f32.view(np.dtype("<u4"))
            return _f32_to_bf16_u16_ref(sb_f32)
        s_d = s_raw.astype(np.float64)
        b_d = b_raw.astype(np.float64)
        p_d = q_u8.astype(np.float64) * s_d[:, :, None]
        b_exp = b_d[:, :, None]
        s_sum = p_d + b_exp
        v_sum = s_sum - p_d
        e_sum = (p_d - (s_sum - v_sum)) + (b_exp - v_sum)
        u_sum = s_sum.view(np.dtype("<u8"))
        adj = (
            np.isfinite(s_sum)
            & np.isfinite(e_sum)
            & (e_sum != 0.0)
            & ((u_sum & np.uint64(1)) == np.uint64(0))
        )
        if np.any(adj):
            same_sign = ((u_sum ^ e_sum.view(np.dtype("<u8"))) & np.uint64(1 << 63)) == np.uint64(0)
            u_sum[adj & same_sign] += np.uint64(1)
            u_sum[adj & ~same_sign] -= np.uint64(1)
        sb_f32 = s_sum.astype(np.dtype("<f4")).reshape(vocab, hidden)
        u_f = sb_f32.view(np.dtype("<u4")).copy()
        u_f[(u_f & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)] = np.uint32(0x7FC00000)
        if out_kind == "F32":
            return u_f
        sb_f32_clean = u_f.view(np.dtype("<f4"))
        if out_kind == "F16":
            return sb_f32_clean.astype(np.dtype("<f2")).view(np.dtype("<u2"))
        return _f32_to_bf16_u16_ref(sb_f32_clean)


def _round_fraction_to_f32_u32(val: Fraction) -> int:
    """Round an exact `Fraction` directly to IEEE-754 binary32 bits (RN-even, zero FP64 intermediate)."""
    if val == 0:
        return 0
    sign = 1 if val < 0 else 0
    a = -val if sign else val
    num, den = a.numerator, a.denominator
    e = num.bit_length() - den.bit_length()
    if (num << max(0, -e)) < (den << max(0, e)):
        e -= 1
    q_exp = max(e - 23, -149)
    s_num = num << (-q_exp) if q_exp < 0 else num
    s_den = den << q_exp if q_exp > 0 else den
    q, rem = divmod(s_num, s_den)
    twice_rem = rem << 1
    if twice_rem > s_den or (twice_rem == s_den and (q & 1)):
        q += 1
    if q_exp == -149:
        if q == 0:
            return sign << 31
        if q >= (1 << 23):
            return (sign << 31) | (1 << 23) | (q - (1 << 23))
        return (sign << 31) | q
    if q == (1 << 24):
        q >>= 1
        e += 1
    if e > 127:
        return (sign << 31) | 0x7F800000
    return (sign << 31) | ((e + 127) << 23) | (q & 0x7FFFFF)


def _exact_rational_fma_f32_u32(s: float, q: int, b: float) -> int:
    """Exact infinite-precision single-rounded `fmaf(s, q, b)` bit pattern (zero FP64 rounding)."""
    return _round_fraction_to_f32_u32(Fraction(s) * q + Fraction(b))


def _load_libm_fmaf():
    lib_name = "libSystem.B.dylib" if sys.platform == "darwin" else "libm.so.6"
    try:
        libm = ctypes.CDLL(lib_name)
        fn = libm.fmaf
        fn.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_float]
        fn.restype = ctypes.c_float
        return fn
    except OSError:
        return None


def _decode_row_ids(arr: mx.array) -> np.ndarray:
    bits = _raw_bits(arr)
    return bits[..., 0].astype(np.int64) | (bits[..., 1].astype(np.int64) << 16)


def _oracle_lru_step(oracle: OrderedDict[int, None], ids: list[int], cap: int) -> None:
    if cap <= 0:
        return
    for tid in ids:
        if tid in oracle:
            oracle.move_to_end(tid)
        else:
            if len(oracle) >= cap:
                oracle.popitem(last=False)
            oracle[tid] = None


# ---------------------------------------------------------------------------
# 1. LRU Eviction Order & Edge Cases
# ---------------------------------------------------------------------------


def test_lru_eviction_order_under_below_equal_and_above_cap(tmp_path: Path) -> None:
    vocab, hidden = 1024, 16
    row_bytes = hidden * 2
    st_path = _make_dense_bf16_id_table(tmp_path / "emb.safetensors", vocab, hidden)

    with MMapEmbeddingTable(st_path, cache_max_bytes=4 * row_bytes, out_dtype=mx.bfloat16) as emb:
        assert emb._max_cache_rows == 4

        # n_miss < cap: descending IDs must keep last-seen low ID as MRU (not sorted highest ID).
        out = emb([500, 1])
        np.testing.assert_array_equal(_decode_row_ids(out), [500, 1])
        assert list(emb._lru.keys()) == [500, 1]

        # n_miss == 0 (all hits) in reverse order refreshes recency without reading disk.
        misses_before = emb.cache_misses
        _ = emb([500])
        assert emb.cache_misses == misses_before
        assert list(emb._lru.keys()) == [1, 500]
        _ = emb([500, 1])
        assert emb.cache_misses == misses_before
        assert list(emb._lru.keys()) == [500, 1]

        # n_miss < cap with interleaved hits & misses, n_uniq < cap.
        _ = emb([200, 500, 2])
        assert list(emb._lru.keys()) == [1, 200, 500, 2]

        # n_miss < cap (3 misses) with n_uniq >= cap (5 unique): hits stay hits and preserve exact MRU order.
        row_2_ref = emb._lru[2]
        hits_before = emb.cache_hits
        misses_before = emb.cache_misses
        out = emb([1, 900, 2, 901, 902])
        np.testing.assert_array_equal(_decode_row_ids(out), [1, 900, 2, 901, 902])
        assert emb.cache_hits == hits_before + 2
        assert emb.cache_misses == misses_before + 3
        assert list(emb._lru.keys()) == [900, 2, 901, 902]
        assert emb._lru[2] is row_2_ref

        # n_miss == cap (4 misses) with hot low-ID token at end of high-ID burst: previously wiped!
        _ = emb([1, 2, 3, 4])
        assert list(emb._lru.keys()) == [1, 2, 3, 4]
        row_1_ref = emb._lru[1]
        row_2_ref = emb._lru[2]
        hits_before = emb.cache_hits
        misses_before = emb.cache_misses
        out = emb([800, 801, 802, 803, 1, 2])
        np.testing.assert_array_equal(_decode_row_ids(out), [800, 801, 802, 803, 1, 2])
        assert emb.cache_hits == hits_before + 2
        assert emb.cache_misses == misses_before + 4
        assert list(emb._lru.keys()) == [802, 803, 1, 2]
        assert emb._lru[1] is row_1_ref and emb._lru[2] is row_2_ref

        # Follow-up lookup of surviving low-ID tokens MUST hit cache.
        misses_before = emb.cache_misses
        _ = emb(1)
        _ = emb(2)
        assert emb.cache_misses == misses_before

        # n_miss > cap (6 misses) with alternating high/low IDs retains exact 4 MRU, not highest 4 IDs.
        out = emb([990, 5, 991, 6, 992, 7])
        np.testing.assert_array_equal(_decode_row_ids(out), [990, 5, 991, 6, 992, 7])
        assert list(emb._lru.keys()) == [991, 6, 992, 7]

        # Duplicate IDs in a single batch move the duplicate to its LAST occurrence (MRU).
        out = emb([3, 700, 701, 702, 703, 3])
        np.testing.assert_array_equal(_decode_row_ids(out), [3, 700, 701, 702, 703, 3])
        assert list(emb._lru.keys()) == [701, 702, 703, 3]
        assert emb.cache_rows == 4
        assert emb.cache_bytes == 4 * row_bytes

        # Single repeated ID across a multi-token batch counts as 1 miss and 1 LRU entry.
        misses_before = emb.cache_misses
        out = emb([42, 42, 42, 42])
        np.testing.assert_array_equal(_decode_row_ids(out), [42, 42, 42, 42])
        assert emb.cache_misses == misses_before + 1
        assert list(emb._lru.keys()) == [702, 703, 3, 42]


def test_lru_retains_mru_when_n_miss_exceeds_2048(tmp_path: Path) -> None:
    vocab, hidden = 4096, 64
    row_bytes = hidden * 2
    cap = 2048
    st_path = _make_dense_bf16_id_table(tmp_path / "emb_2048.safetensors", vocab, hidden)

    with MMapEmbeddingTable(st_path, cache_max_bytes=cap * row_bytes, out_dtype=mx.bfloat16) as emb:
        assert emb._max_cache_rows == cap
        # Warm low-ID tokens 0..63 first.
        hot_low = list(range(64))
        _ = emb(hot_low)
        assert list(emb._lru.keys()) == hot_low

        # High-ID burst of 2,500 misses followed by repeated hot low-ID tokens 0..63.
        burst_high = list(range(1000, 3500))
        batch = burst_high + hot_low
        hits_before = emb.cache_hits
        misses_before = emb.cache_misses
        out = emb(batch)
        np.testing.assert_array_equal(_decode_row_ids(out), batch)
        assert emb.cache_hits == hits_before + 64
        assert emb.cache_misses == misses_before + 2500
        assert emb.cache_rows == cap
        assert emb.cache_bytes == cap * row_bytes

        expected_lru = burst_high[-(cap - 64) :] + hot_low
        assert list(emb._lru.keys()) == expected_lru
        assert all(tid in emb._lru for tid in hot_low)


@pytest.mark.parametrize("cap", [0, 1, 2, 7, 16])
def test_lru_matches_sequential_oracle_on_random_batches(tmp_path: Path, cap: int) -> None:
    vocab, hidden = 64, 16
    row_bytes = hidden * 2
    st_path = _make_dense_bf16_id_table(tmp_path / f"emb_cap_{cap}.safetensors", vocab, hidden)
    rng = np.random.default_rng(31415 + cap)
    oracle: OrderedDict[int, None] = OrderedDict()

    with MMapEmbeddingTable(st_path, cache_max_bytes=cap * row_bytes, out_dtype=mx.bfloat16) as emb:
        assert emb._max_cache_rows == cap
        for _ in range(150):
            length = int(rng.choice([0, 1, 1, 2, 3, 5, 8, 16, 25, 40]))
            batch = rng.integers(0, vocab, size=(length,), dtype=np.int64).tolist()
            out = emb(batch)
            if length == 0:
                assert tuple(out.shape) == (0, hidden)
            else:
                np.testing.assert_array_equal(_decode_row_ids(out), batch)
            _oracle_lru_step(oracle, batch, cap)
            assert len(emb._lru) <= cap
            assert emb.cache_bytes <= cap * row_bytes
            assert list(emb._lru.keys()) == list(oracle.keys())


def test_lru_empty_batch_subrow_cap_and_oob_no_mutation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vocab, hidden = 32, 16
    row_bytes = hidden * 2
    st_path = _make_dense_bf16_id_table(tmp_path / "emb_edge.safetensors", vocab, hidden)

    with pytest.raises(ValueError, match="cache_max_bytes"):
        MMapEmbeddingTable(st_path, cache_max_bytes=-1)

    # Sub-row cache_max_bytes behaves identically to cap == 0.
    with MMapEmbeddingTable(st_path, cache_max_bytes=row_bytes - 1, out_dtype=mx.bfloat16) as emb0:
        assert emb0._max_cache_rows == 0
        _ = emb0(3)
        _ = emb0([0, 1, 2, 3])
        assert emb0.cache_rows == 0
        assert emb0.cache_bytes == 0

    # Between 1 and 2 rows floors cleanly to cap == 1.
    with MMapEmbeddingTable(st_path, cache_max_bytes=row_bytes + 7, out_dtype=mx.bfloat16) as emb1:
        assert emb1._max_cache_rows == 1
        _ = emb1([10, 2, 10])
        assert list(emb1._lru.keys()) == [10]

        reads = {"n": 0}
        orig_read = SafeTensorMMap.read_into

        def _spy_read(self_mm: SafeTensorMMap, off: int, size: int, dst: memoryview) -> None:
            reads["n"] += 1
            orig_read(self_mm, off, size, dst)

        monkeypatch.setattr(SafeTensorMMap, "read_into", _spy_read)

        snap_keys = list(emb1._lru.keys())
        hits0, misses0 = emb1.cache_hits, emb1.cache_misses
        for empty_shape in ((0,), (2, 0), (0, 3)):
            out = emb1(np.empty(empty_shape, dtype=np.int32))
            assert tuple(out.shape) == (*empty_shape, hidden)
            assert out.dtype == mx.bfloat16
        assert reads["n"] == 0
        assert list(emb1._lru.keys()) == snap_keys
        assert (emb1.cache_hits, emb1.cache_misses) == (hits0, misses0)

        for bad in (-1, vocab, [10, -1], [0, vocab]):
            with pytest.raises(IndexError):
                _ = emb1(bad)
            assert list(emb1._lru.keys()) == snap_keys
            assert (emb1.cache_hits, emb1.cache_misses) == (hits0, misses0)


# ---------------------------------------------------------------------------
# 2. Coalesced Span Reads & Bounded Gap-Fill Scratch
# ---------------------------------------------------------------------------


def test_coalesced_reads_reduce_read_count_and_respect_gap_chunk_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vocab, hidden, gs = 256, 2048, 64  # Q8: weight=2048 B/row, scales=biases=64 B/row
    rng = np.random.default_rng(2026)
    w_u32 = rng.integers(0, 1 << 32, size=(vocab, hidden // 4), dtype=np.uint32).astype("<u4")
    s_u16 = rng.integers(0x3B00, 0x4000, size=(vocab, hidden // gs), dtype=np.uint16).astype("<u2")
    b_u16 = rng.integers(0xBB00, 0xC000, size=(vocab, hidden // gs), dtype=np.uint16).astype("<u2")
    st_path = _write_safetensors(
        tmp_path / "emb_q8_coal.safetensors",
        {
            "model.embed_tokens.weight": ("U32", tuple(w_u32.shape), w_u32.tobytes("C")),
            "model.embed_tokens.scales": ("BF16", tuple(s_u16.shape), s_u16.tobytes("C")),
            "model.embed_tokens.biases": ("BF16", tuple(b_u16.shape), b_u16.tobytes("C")),
        },
    )
    ref_bits = _ref_affine_gpu_fma_bits(
        w_u32, s_u16, b_u16, sb_kind="BF16", bits=8, gs=gs, out_kind="BF16"
    )

    coalesce_calls: list[int] = []
    orig_coalesce = cold_head_mod._coalesce_row_spans

    def _spy_coalesce(sorted_ids: np.ndarray, *, row_bytes: int, gap_bytes: int = cold_head_mod._BITWOVEN_SPARSE_GAP_BYTES):
        coalesce_calls.append(int(row_bytes))
        return orig_coalesce(sorted_ids, row_bytes=row_bytes, gap_bytes=gap_bytes)

    read_sizes: list[int] = []
    orig_read_into = SafeTensorMMap.read_into

    def _spy_read_into(self_mm: SafeTensorMMap, off: int, size: int, dst: memoryview) -> None:
        read_sizes.append(int(size))
        orig_read_into(self_mm, off, size, dst)

    monkeypatch.setattr(cold_head_mod, "_coalesce_row_spans", _spy_coalesce)
    monkeypatch.setattr(SafeTensorMMap, "read_into", _spy_read_into)

    with MMapEmbeddingTable(st_path, cache_max_bytes=0, nocache=True, group_size=gs, bits=8) as emb:
        # 6 disjoint misses with 1-row gaps (4 KiB stride, total span 11 * 2048 B = 22 KiB):
        # previously 6 * 3 = 18 read_into calls; now coalesced to 1 per tensor = 3 calls!
        near_ids = [10, 0, 8, 2, 6, 4]
        got = emb(near_ids)
        np.testing.assert_array_equal(_raw_bits(got), ref_bits[near_ids])
        assert coalesce_calls == [2048, 64]  # scales & biases share one _coalesce_row_spans call
        assert len(read_sizes) == 3
        assert read_sizes == [11 * 2048, 11 * 64, 11 * 64]

        # Far-apart misses: weight (200 * 2048 B = 400 KiB > 32 KiB) splits into 2 reads,
        # while scales/biases (200 * 64 B = 12.8 KiB <= 32 KiB) each coalesce into 1 read -> 4 reads total.
        coalesce_calls.clear()
        read_sizes.clear()
        far_ids = [200, 0]
        got_far = emb(far_ids)
        np.testing.assert_array_equal(_raw_bits(got_far), ref_bits[far_ids])
        assert len(read_sizes) == 4
        assert read_sizes == [2048, 2048, 201 * 64, 201 * 64]

        # Tiny gap-span cap splits oversized gapped spans (covering both gapped and contiguous sub-chunks)
        # while preserving exact output.
        monkeypatch.setattr(MMapEmbeddingTable, "_GAP_SPAN_MAX_BYTES", 4 * 2048)
        read_sizes.clear()
        gapped_ids = [0, 2, 4, 5, 6, 7, 9, 11]
        got_chunked = emb(gapped_ids)
        np.testing.assert_array_equal(_raw_bits(got_chunked), ref_bits[gapped_ids])
        assert max(read_sizes) <= 4 * 2048
        assert len(read_sizes) > 3

    # Also verify `use_mmap=True` path handles gapped coalesced spans cleanly and closes without BufferError.
    with MMapEmbeddingTable(st_path, cache_max_bytes=0, nocache=False, use_mmap=True, group_size=gs, bits=8) as emb_mm:
        got_mm = emb_mm([12, 0, 5, 199])
        np.testing.assert_array_equal(_raw_bits(got_mm), ref_bits[[12, 0, 5, 199]])


# ---------------------------------------------------------------------------
# 3. Pure-NumPy Decode Bit-Exact Parity & Zero `mx.eval` / `mx.dequantize`
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bits", [4, 6, 8])
@pytest.mark.parametrize("gs", [32, 64, 128])
@pytest.mark.parametrize("sb_kind", ["BF16", "F16", "F32"])
@pytest.mark.parametrize("out_kind", ["BF16", "F16", "F32"])
def test_numpy_affine_decode_bit_exact_vs_mlx_zero_eval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    bits: int,
    gs: int,
    sb_kind: str,
    out_kind: str,
) -> None:
    kind_idx = {"BF16": 0, "F16": 1, "F32": 2}
    rng = np.random.default_rng(10000 + bits * 100 + gs + kind_idx[sb_kind] * 10 + kind_idx[out_kind])
    vocab = 96
    hidden = gs * 4
    w_cols = hidden * bits // 32
    s_cols = hidden // gs
    w_u32 = rng.integers(0, 1 << 32, size=(vocab, w_cols), dtype=np.uint32).astype("<u4")
    # Put all 256 byte values into row 0 when Q8.
    if bits == 8 and hidden >= 256:
        w_u32[0] = np.arange(hidden, dtype=np.uint8).view("<u4")

    if sb_kind == "BF16":
        special = np.array(
            [0x0000, 0x8000, 0x0001, 0x8001, 0x007F, 0x3F80, 0x3F81, 0xBF80, 0x7F7F, 0xFF7F, 0x7F80, 0xFF80, 0x7FC0, 0x7F81, 0xFFFF],
            dtype=np.dtype("<u2"),
        )
        s_raw = rng.integers(0, 65536, size=(vocab, s_cols), dtype=np.uint16).astype("<u2")
        b_raw = rng.integers(0, 65536, size=(vocab, s_cols), dtype=np.uint16).astype("<u2")
        s_raw[: len(special), 0] = special
        b_raw[: len(special), 0] = special[::-1]
        s_raw[0, 1], b_raw[0, 1] = np.uint16(0x7B87), np.uint16(0xFE30)  # FP32 overflow cancellation
    elif sb_kind == "F16":
        special_u = np.array(
            [0x0000, 0x8000, 0x0001, 0x8001, 0x03FF, 0x3C00, 0x3C01, 0xBC00, 0x7BFF, 0xFBFF, 0x7C00, 0xFC00, 0x7E00, 0x7C01, 0xFFFF],
            dtype=np.dtype("<u2"),
        )
        s_u = rng.integers(0, 65536, size=(vocab, s_cols), dtype=np.uint16).astype("<u2")
        b_u = rng.integers(0, 65536, size=(vocab, s_cols), dtype=np.uint16).astype("<u2")
        s_u[: len(special_u), 0] = special_u
        b_u[: len(special_u), 0] = special_u[::-1]
        s_u[0, 1], b_u[0, 1] = np.uint16(0x3C01), np.uint16(0x0001)  # midpoint + subnormal
        s_raw = s_u.view(np.dtype("<f2"))
        b_raw = b_u.view(np.dtype("<f2"))
    else:
        special_u32 = np.array(
            [0x00000000, 0x80000000, 0x00000001, 0x3F808000, 0x3F818000, 0x7F7F8000, 0x7F7FFFFF, 0xFF7FFFFF, 0x7F800000, 0xFF800000, 0x7FC00001, 0x7F800001, 0xFFFFFFFF],
            dtype=np.dtype("<u4"),
        )
        s_u32 = rng.integers(0, 1 << 32, size=(vocab, s_cols), dtype=np.uint32).astype("<u4")
        b_u32 = rng.integers(0, 1 << 32, size=(vocab, s_cols), dtype=np.uint32).astype("<u4")
        s_u32[: len(special_u32), 0] = special_u32
        b_u32[: len(special_u32), 0] = special_u32[::-1]
        s_raw = s_u32.view(np.dtype("<f4"))
        b_raw = b_u32.view(np.dtype("<f4"))

    out_dtype = _mx_dtype_for(out_kind)
    ref_bits = _ref_affine_gpu_fma_bits(
        w_u32, s_raw, b_raw, sb_kind=sb_kind, bits=bits, gs=gs, out_kind=out_kind
    )

    st_path = _write_safetensors(
        tmp_path / f"q{bits}_g{gs}_{sb_kind}_{out_kind}.safetensors",
        {
            "model.embed_tokens.weight": ("U32", tuple(w_u32.shape), w_u32.tobytes("C")),
            "model.embed_tokens.scales": (sb_kind, tuple(s_raw.shape), s_raw.tobytes("C")),
            "model.embed_tokens.biases": (sb_kind, tuple(b_raw.shape), b_raw.tobytes("C")),
        },
    )

    with MMapEmbeddingTable(st_path, group_size=gs, bits=bits, out_dtype=out_dtype, cache_max_bytes=16 * hidden * 4) as emb:
        def _forbid_eval(*args: Any, **kwargs: Any) -> None:
            pytest.fail(f"Unexpected mx.eval during miss decode (b={bits}, gs={gs}, {sb_kind}->{out_kind})")

        def _forbid_deq(*args: Any, **kwargs: Any) -> None:
            pytest.fail(f"Unexpected mx.dequantize during miss decode (b={bits}, gs={gs}, {sb_kind}->{out_kind})")

        orig_eval = mx.eval
        orig_deq = mx.dequantize
        monkeypatch.setattr(mx, "eval", _forbid_eval)
        monkeypatch.setattr(mx, "dequantize", _forbid_deq)
        try:
            got_one = emb(0)  # B=1 miss
            got_one_hit = emb(0)  # B=1 hit
            batch_ids = np.arange(vocab - 1, -1, -1, dtype=np.int64)
            got_all = emb(batch_ids)  # multi-token miss + hit
        finally:
            monkeypatch.setattr(mx, "eval", orig_eval)
            monkeypatch.setattr(mx, "dequantize", orig_deq)

        np.testing.assert_array_equal(_raw_bits(got_one), ref_bits[0])
        np.testing.assert_array_equal(_raw_bits(got_one_hit), ref_bits[0])
        np.testing.assert_array_equal(_raw_bits(got_all), ref_bits[batch_ids])


@pytest.mark.parametrize("sb_kind", ["BF16", "F16", "F32"])
def test_numpy_affine_decode_multi_chunk_and_mixed_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sb_kind: str
) -> None:
    kind_idx = {"BF16": 0, "F16": 1, "F32": 2}
    rng = np.random.default_rng(77 + kind_idx[sb_kind] * 10)
    vocab, hidden, gs = 17, 128, 64
    w_u32 = rng.integers(0, 1 << 32, size=(vocab, hidden // 4), dtype=np.uint32).astype("<u4")
    if sb_kind == "BF16":
        s_raw = rng.integers(0, 65536, size=(vocab, 2), dtype=np.uint16).astype("<u2")
        b_raw = rng.integers(0, 65536, size=(vocab, 2), dtype=np.uint16).astype("<u2")
    elif sb_kind == "F16":
        s_raw = rng.integers(0, 65536, size=(vocab, 2), dtype=np.uint16).view(np.dtype("<f2"))
        b_raw = rng.integers(0, 65536, size=(vocab, 2), dtype=np.uint16).view(np.dtype("<f2"))
    else:
        s_raw = (rng.standard_normal((vocab, 2)) * 2.0).astype("<f4")
        b_raw = (rng.standard_normal((vocab, 2)) * 2.0).astype("<f4")

    ref_bits = _ref_affine_gpu_fma_bits(
        w_u32, s_raw, b_raw, sb_kind=sb_kind, bits=8, gs=gs, out_kind="BF16"
    )
    st_path = _write_safetensors(
        tmp_path / f"chunk_{sb_kind}.safetensors",
        {
            "model.embed_tokens.weight": ("U32", tuple(w_u32.shape), w_u32.tobytes("C")),
            "model.embed_tokens.scales": (sb_kind, tuple(s_raw.shape), s_raw.tobytes("C")),
            "model.embed_tokens.biases": (sb_kind, tuple(b_raw.shape), b_raw.tobytes("C")),
        },
    )
    monkeypatch.setattr(MMapEmbeddingTable, "_DECODE_CHUNK_ELEMS", 3 * hidden)
    with MMapEmbeddingTable(st_path, group_size=gs, bits=8, out_dtype=mx.bfloat16, cache_max_bytes=0) as emb:
        got = emb(list(range(vocab)))
        np.testing.assert_array_equal(_raw_bits(got), ref_bits)


def test_numpy_affine_gpu_fma_cancellation_overflow_and_q6_autoinfer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify exact single-rounded GPU-FMA behavior (not CPU double-rounded) and unambiguous Q6 inference."""
    # 1. BF16 zero-mean cancellation from fs-sjvp GPU probe:
    #    s=0x3ebd (0.369140625), b=0xc294 (-74.0), q=194 -> single-rounded -2.390625 (0xc019),
    #    NOT double-rounded -2.5 (0xc020)!
    #    Also BF16 FP32-overflow cancellation: s=0x7b87, b=0xfe30, q=251 -> 0x7f5d (NOT 0x7f80 +Inf!).
    gs = 64
    hidden = 128
    w_q8 = np.zeros((1, hidden // 4), dtype=np.dtype("<u4"))
    q_bytes = np.zeros((1, hidden), dtype=np.uint8)
    q_bytes[0, 0] = 194
    q_bytes[0, gs] = 251
    w_q8[:] = q_bytes.view(np.dtype("<u4"))
    s_bf = np.array([[0x3EBD, 0x7B87]], dtype=np.dtype("<u2"))
    b_bf = np.array([[0xC294, 0xFE30]], dtype=np.dtype("<u2"))
    st_bf = _write_safetensors(
        tmp_path / "bf16_fma_edge.safetensors",
        {
            "model.embed_tokens.weight": ("U32", tuple(w_q8.shape), w_q8.tobytes("C")),
            "model.embed_tokens.scales": ("BF16", tuple(s_bf.shape), s_bf.tobytes("C")),
            "model.embed_tokens.biases": ("BF16", tuple(b_bf.shape), b_bf.tobytes("C")),
        },
    )
    with MMapEmbeddingTable(st_bf, group_size=gs, bits=8, out_dtype=mx.bfloat16, cache_max_bytes=0) as emb:
        got_u16 = _raw_bits(emb(0))
        expected_0 = _f32_to_bf16_u16_ref(
            np.array([_exact_rational_fma_f32_u32(0.369140625, 194, -74.0)], dtype=np.dtype("<u4")).view(np.dtype("<f4"))
        )[0]
        assert int(expected_0) == 0xC019
        assert int(got_u16[0]) == 0xC019  # -2.390625 (single-rounded GPU-FMA; CPU double-rounded is 0xC020 = -2.5)
        assert int(got_u16[gs]) == 0x7F5D  # finite FMA cancellation (unfused FP32 overflows to 0x7F80)

    # 2. F16 midpoint + subnormal (0x3c01 * 3 + 0x0001) and F16 overflow cancellation (1000 * 100 - 60000 = 40000)
    q_f16 = np.zeros((1, hidden), dtype=np.uint8)
    q_f16[0, 0] = 3
    q_f16[0, gs] = 100
    w_f16 = q_f16.view(np.dtype("<u4"))
    s_h = np.array([[np.uint16(0x3C01).view(np.dtype("<f2")), np.float16(1000.0)]], dtype=np.dtype("<f2"))
    b_h = np.array([[np.uint16(0x0001).view(np.dtype("<f2")), np.float16(-60000.0)]], dtype=np.dtype("<f2"))
    st_h = _write_safetensors(
        tmp_path / "f16_fma_edge.safetensors",
        {
            "model.embed_tokens.weight": ("U32", tuple(w_f16.shape), w_f16.tobytes("C")),
            "model.embed_tokens.scales": ("F16", tuple(s_h.shape), s_h.tobytes("C")),
            "model.embed_tokens.biases": ("F16", tuple(b_h.shape), b_h.tobytes("C")),
        },
    )
    with MMapEmbeddingTable(st_h, group_size=gs, bits=8, out_dtype=mx.float16, cache_max_bytes=0) as emb_h:
        got_h = _raw_bits(emb_h(0))
        exact_mid = Fraction(float(s_h[0, 0])) * 3 + Fraction(float(b_h[0, 0]))
        assert int(got_h[0]) == int(np.float16(float(exact_mid)).view(np.uint16))
        assert float(got_h[gs].view(np.dtype("<f2"))) == 40000.0

    # 3. F32 single-rounded FMA matches exact rational binary32 + libm.fmaf, including
    #    both concrete FP64->FP32 double-rounding counterexamples (q8 and q6) and negative variants!
    fmaf_fn = _load_libm_fmaf()
    q_f32_8 = np.zeros((2, hidden), dtype=np.uint8)
    q_f32_8[0, 0] = 194
    q_f32_8[0, gs] = 151  # exact q8 double-rounding counterexample
    q_f32_8[1, gs] = 151  # negative-sign counterpart
    w_f32_8 = q_f32_8.view(np.dtype("<u4"))
    s_ce8 = np.uint32(0x2FD901B2).view(np.dtype("<f4"))
    b_ce8 = np.uint32(0x3F800001).view(np.dtype("<f4"))
    s_32 = np.array([[np.float32(0.1), s_ce8], [np.float32(-0.1), -s_ce8]], dtype=np.dtype("<f4"))
    b_32 = np.array([[np.float32(-19.4), b_ce8], [np.float32(19.4), -b_ce8]], dtype=np.dtype("<f4"))
    st_32 = _write_safetensors(
        tmp_path / "f32_fma_edge.safetensors",
        {
            "model.embed_tokens.weight": ("U32", tuple(w_f32_8.shape), w_f32_8.tobytes("C")),
            "model.embed_tokens.scales": ("F32", tuple(s_32.shape), s_32.tobytes("C")),
            "model.embed_tokens.biases": ("F32", tuple(b_32.shape), b_32.tobytes("C")),
        },
    )
    with MMapEmbeddingTable(st_32, group_size=gs, bits=8, out_dtype=mx.float32, cache_max_bytes=0) as emb_32:
        got_32 = _raw_bits(emb_32([0, 1]))
        exp_32_0 = _exact_rational_fma_f32_u32(float(s_32[0, 0]), 194, float(b_32[0, 0]))
        unfused_32_0 = int(np.float32(np.float32(s_32[0, 0] * np.float32(194)) + b_32[0, 0]).view(np.uint32))
        assert exp_32_0 != unfused_32_0  # confirms test catches unfused FP32 regression
        assert int(got_32[0, 0]) == exp_32_0

        # Concrete q8 FP64->FP32 double-rounding counterexample: naive FP64 rounds to 0x3f800002; true fmaf is 0x3f800001!
        naive_ce8 = int(np.float32(np.float64(s_ce8) * 151.0 + np.float64(b_ce8)).view(np.uint32))
        exp_ce8 = _exact_rational_fma_f32_u32(float(s_ce8), 151, float(b_ce8))
        assert naive_ce8 == 0x3F800002
        assert exp_ce8 == 0x3F800001
        assert int(got_32[0, gs]) == 0x3F800001
        exp_ce8_neg = _exact_rational_fma_f32_u32(float(-s_ce8), 151, float(-b_ce8))
        assert exp_ce8_neg == 0xBF800001
        assert int(got_32[1, gs]) == 0xBF800001
        if fmaf_fn is not None:
            assert int(np.float32(fmaf_fn(float(s_ce8), 151.0, float(b_ce8))).view(np.uint32)) == 0x3F800001
            assert int(np.float32(fmaf_fn(float(-s_ce8), 151.0, float(-b_ce8))).view(np.uint32)) == 0xBF800001

    # Concrete q6 FP64->FP32 double-rounding counterexample: q=59, s=9099507*2^-53, b=1.0 -> 0x3f800001 (naive FP64 is 0x3f800000)!
    gs6_ce = 64
    q6_vals = np.zeros((2, gs6_ce), dtype=np.uint8)
    q6_vals[0, 0] = 59
    q6_vals[1, 0] = 59
    q6_g = q6_vals.reshape(2, gs6_ce // 4, 4)
    w6_bytes = np.empty((2, gs6_ce // 4, 3), dtype=np.uint8)
    w6_bytes[..., 0] = q6_g[..., 0] | ((q6_g[..., 1] & np.uint8(0x03)) << np.uint8(6))
    w6_bytes[..., 1] = (q6_g[..., 1] >> np.uint8(2)) | ((q6_g[..., 2] & np.uint8(0x0F)) << np.uint8(4))
    w6_bytes[..., 2] = (q6_g[..., 2] >> np.uint8(4)) | (q6_g[..., 3] << np.uint8(2))
    w6_ce = np.ascontiguousarray(w6_bytes.reshape(2, -1)).view(np.dtype("<u4"))
    s_ce6 = np.float32(9099507 * (2.0**-53))
    b_ce6 = np.float32(1.0)
    s6_ce_arr = np.array([[s_ce6], [-s_ce6]], dtype=np.dtype("<f4"))
    b6_ce_arr = np.array([[b_ce6], [-b_ce6]], dtype=np.dtype("<f4"))
    st_32_q6 = _write_safetensors(
        tmp_path / "f32_q6_fma_edge.safetensors",
        {
            "model.embed_tokens.weight": ("U32", tuple(w6_ce.shape), w6_ce.tobytes("C")),
            "model.embed_tokens.scales": ("F32", tuple(s6_ce_arr.shape), s6_ce_arr.tobytes("C")),
            "model.embed_tokens.biases": ("F32", tuple(b6_ce_arr.shape), b6_ce_arr.tobytes("C")),
        },
    )
    with MMapEmbeddingTable(st_32_q6, group_size=gs6_ce, bits=6, out_dtype=mx.float32, cache_max_bytes=0) as emb_32_q6:
        got_32_q6 = _raw_bits(emb_32_q6([0, 1]))
        naive_ce6 = int(np.float32(np.float64(s_ce6) * 59.0 + np.float64(b_ce6)).view(np.uint32))
        exp_ce6 = _exact_rational_fma_f32_u32(float(s_ce6), 59, float(b_ce6))
        assert naive_ce6 == 0x3F800000
        assert exp_ce6 == 0x3F800001
        assert int(got_32_q6[0, 0]) == 0x3F800001
        assert int(got_32_q6[1, 0]) == 0xBF800001
        if fmaf_fn is not None:
            assert int(np.float32(fmaf_fn(float(s_ce6), 59.0, float(b_ce6))).view(np.uint32)) == 0x3F800001
            assert int(np.float32(fmaf_fn(float(-s_ce6), 59.0, float(-b_ce6))).view(np.uint32)) == 0xBF800001

    # 4. Q6 auto-inference is unambiguous for gs in (32, 64, 128) and runs pure NumPy (zero mx.eval / mx.dequantize)
    rng = np.random.default_rng(606)
    for gs6 in (32, 64, 128):
        h6 = gs6 * 2
        w6 = rng.integers(0, 1 << 32, size=(4, h6 * 6 // 32), dtype=np.uint32).astype("<u4")
        s6 = rng.integers(0x3B00, 0x4000, size=(4, 2), dtype=np.uint16).astype("<u2")
        b6 = rng.integers(0xBB00, 0xC000, size=(4, 2), dtype=np.uint16).astype("<u2")
        p6 = _write_safetensors(
            tmp_path / f"q6_auto_g{gs6}.safetensors",
            {
                "model.embed_tokens.weight": ("U32", tuple(w6.shape), w6.tobytes("C")),
                "model.embed_tokens.scales": ("BF16", tuple(s6.shape), s6.tobytes("C")),
                "model.embed_tokens.biases": ("BF16", tuple(b6.shape), b6.tobytes("C")),
            },
        )
        with MMapEmbeddingTable(p6, out_dtype=mx.bfloat16, cache_max_bytes=0) as emb6:
            assert (emb6.bits, emb6.group_size, emb6.hidden_size) == (6, gs6, h6)
            orig_eval, orig_deq = mx.eval, mx.dequantize
            monkeypatch.setattr(mx, "eval", lambda *a, **kw: pytest.fail("Unexpected mx.eval on Q6"))
            monkeypatch.setattr(mx, "dequantize", lambda *a, **kw: pytest.fail("Unexpected mx.dequantize on Q6"))
            try:
                got6 = emb6([0, 3])
            finally:
                monkeypatch.setattr(mx, "eval", orig_eval)
                monkeypatch.setattr(mx, "dequantize", orig_deq)
            ref6 = _ref_affine_gpu_fma_bits(w6, s6, b6, sb_kind="BF16", bits=6, gs=gs6, out_kind="BF16")
            np.testing.assert_array_equal(_raw_bits(got6), ref6[[0, 3]])


@pytest.mark.parametrize("b_kind", ["F16", "F32"])
def test_mixed_scale_bias_dtype_fallback_matches_mlx(tmp_path: Path, b_kind: str) -> None:
    rng = np.random.default_rng(5150 + (0 if b_kind == "F16" else 1))
    vocab, hidden, gs = 8, 128, 64
    w_u32 = rng.integers(0, 1 << 32, size=(vocab, hidden // 4), dtype=np.uint32).astype("<u4")
    s_raw = rng.integers(0x3B00, 0x4000, size=(vocab, 2), dtype=np.uint16).astype("<u2")
    b_raw = (rng.standard_normal((vocab, 2)) * 0.25).astype("<f2" if b_kind == "F16" else "<f4")
    ref_bits = _raw_bits(
        mx.dequantize(
            mx.array(w_u32),
            mx.array(s_raw).view(mx.bfloat16),
            mx.array(b_raw),
            group_size=gs,
            bits=8,
            mode="affine",
            dtype=mx.bfloat16,
        )
    )
    st_path = _write_safetensors(
        tmp_path / f"mixed_sb_{b_kind}.safetensors",
        {
            "model.embed_tokens.weight": ("U32", tuple(w_u32.shape), w_u32.tobytes("C")),
            "model.embed_tokens.scales": ("BF16", tuple(s_raw.shape), s_raw.tobytes("C")),
            "model.embed_tokens.biases": (b_kind, tuple(b_raw.shape), b_raw.tobytes("C")),
        },
    )
    with MMapEmbeddingTable(st_path, group_size=gs, bits=8, out_dtype=mx.bfloat16, cache_max_bytes=0) as emb:
        np.testing.assert_array_equal(_raw_bits(emb(list(range(vocab)))), ref_bits)


@pytest.mark.parametrize("src_kind", ["BF16", "F16", "F32"])
@pytest.mark.parametrize("out_kind", ["BF16", "F16", "F32"])
def test_dense_cross_dtype_cast_bit_exact_zero_eval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, src_kind: str, out_kind: str
) -> None:
    kind_idx = {"BF16": 0, "F16": 1, "F32": 2}
    rng = np.random.default_rng(900 + kind_idx[src_kind] * 10 + kind_idx[out_kind])
    vocab, hidden = 12, 64
    if src_kind == "BF16":
        raw = rng.integers(0, 65536, size=(vocab, hidden), dtype=np.uint16).astype("<u2")
        src_mx = mx.array(raw).view(mx.bfloat16)
    elif src_kind == "F16":
        raw = rng.integers(0, 65536, size=(vocab, hidden), dtype=np.uint16).view(np.dtype("<f2"))
        src_mx = mx.array(raw)
    else:
        u = rng.integers(0, 1 << 32, size=(vocab, hidden), dtype=np.uint32).astype("<u4")
        u[0] = (u[0] & np.uint32(0xFFFF0000)) | np.uint32(0x8000)  # exact BF16 midpoints
        raw = u.view(np.dtype("<f4"))
        src_mx = mx.array(raw)

    out_dtype = _mx_dtype_for(out_kind)
    ref_bits = _raw_bits(src_mx.astype(out_dtype))
    st_path = _write_safetensors(
        tmp_path / f"dense_{src_kind}_{out_kind}.safetensors",
        {"model.embed_tokens.weight": (src_kind, (vocab, hidden), raw.tobytes("C"))},
    )
    monkeypatch.setattr(MMapEmbeddingTable, "_DECODE_CHUNK_ELEMS", 4 * hidden)
    with MMapEmbeddingTable(st_path, out_dtype=out_dtype, cache_max_bytes=0) as emb:
        orig_eval = mx.eval
        monkeypatch.setattr(mx, "eval", lambda *a, **kw: pytest.fail("Unexpected mx.eval in dense miss decode"))
        try:
            got = emb(list(range(vocab)))
        finally:
            monkeypatch.setattr(mx, "eval", orig_eval)
        np.testing.assert_array_equal(_raw_bits(got), ref_bits)


# ---------------------------------------------------------------------------
# 4. Optional `host_token_ids` Keyword Argument
# ---------------------------------------------------------------------------


def test_host_token_ids_bypasses_mx_array_sync_and_validates_shape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vocab, hidden = 64, 16
    st_path = _make_dense_bf16_id_table(tmp_path / "emb_host.safetensors", vocab, hidden)

    with MMapEmbeddingTable(st_path, out_dtype=mx.bfloat16, cache_max_bytes=16 * hidden * 2) as emb:
        assert emb.wired_bytes == 0
        # Placeholder `mx.array` holds out-of-range/different values; `host_token_ids` must be used
        # without reading or evaluating `tokens`, while keeping `tokens.shape`.
        orig_eval = mx.eval
        monkeypatch.setattr(mx, "eval", lambda *a, **kw: pytest.fail("Unexpected mx.eval with host_token_ids"))
        try:
            tok_b1 = mx.array([[999999]], dtype=mx.int32)
            out_b1 = emb(tok_b1, host_token_ids=np.array([[7]], dtype=np.int32))
            assert tuple(out_b1.shape) == (1, 1, hidden)

            # Scalar host_token_ids with (1, 1) and 0-D mx.array tokens.
            out_b1_sc = emb(tok_b1, host_token_ids=7)
            assert tuple(out_b1_sc.shape) == (1, 1, hidden)
            out_0d = emb(mx.array(999999, dtype=mx.int32), host_token_ids=11)
            assert tuple(out_0d.shape) == (hidden,)

            # 2-D batch + flat 1-D host_token_ids keeps (2, 3) leading shape.
            tok_2d = mx.zeros((2, 3), dtype=mx.int32) + mx.array(999999, dtype=mx.int32)
            out_2d = emb(tok_2d, host_token_ids=[5, 4, 3, 2, 1, 0])
            assert tuple(out_2d.shape) == (2, 3, hidden)

            # Empty batch.
            out_empty = emb(mx.zeros((0, 2), dtype=mx.int32), host_token_ids=[])
            assert tuple(out_empty.shape) == (0, 2, hidden)
        finally:
            monkeypatch.setattr(mx, "eval", orig_eval)

        np.testing.assert_array_equal(_decode_row_ids(out_b1), [[7]])
        np.testing.assert_array_equal(_decode_row_ids(out_b1_sc), [[7]])
        assert int(_decode_row_ids(out_0d)) == 11
        np.testing.assert_array_equal(_decode_row_ids(out_2d), [[5, 4, 3], [2, 1, 0]])

        # Mismatched size or transposed 2-D shape must fail closed.
        with pytest.raises(ValueError, match="host_token_ids"):
            _ = emb(mx.zeros((2, 3), dtype=mx.int32), host_token_ids=[1, 2])
        with pytest.raises(ValueError, match="host_token_ids"):
            _ = emb(mx.zeros((2, 3), dtype=mx.int32), host_token_ids=np.zeros((3, 2), dtype=np.int32))

        # Sequence `tokens` preserves shape and fails closed on mismatch or invalid type.
        out_seq = emb([[0, 0, 0], [0, 0, 0]], host_token_ids=[1, 2, 3, 4, 5, 6])
        assert tuple(out_seq.shape) == (2, 3, hidden)
        np.testing.assert_array_equal(_decode_row_ids(out_seq), [[1, 2, 3], [4, 5, 6]])
        for bad_tok, bad_host, exc in [
            ([[0, 0, 0], [0, 0, 0]], [1, 2], ValueError),
            ((0, 0, 0), [], ValueError),
            (None, [1, 2], TypeError),
            ("ab", [1, 2], TypeError),
            (True, 1, TypeError),
            (mx.array([[0]]), True, TypeError),
            (mx.array([0, 0]), np.array([True, False]), TypeError),
            (mx.array([0]), [1.9], TypeError),
            (mx.array([0]), mx.array([3], dtype=mx.int32), TypeError),
            (mx.array([0]), "3", TypeError),
        ]:
            with pytest.raises(exc):
                _ = emb(bad_tok, host_token_ids=bad_host)  # type: ignore[arg-type]
