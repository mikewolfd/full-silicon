"""Pure-CPU tests for `fs-i8cr` Part B: `GrowingKVCache.append_chunk_payloads` mixed-precision grouping.

Verifies:
1. All 5+ mixed-precision chains (`bf16` 2-tuples, `kv_win_v1` 3-tuples, legacy `i8` 4-tuples,
   `q8` & `q4_quarot` 7-tuples) across BOTH dense and placement-sparse `GrowingKVCache` at
   0.0 ULP exact bit-for-bit parity against sequential per-chunk append and dense reference.
2. End-to-end multi-turn `kv_i8="auto"` short-to-long cutoff-crossing simulation (Turn 1 BF16 ->
   Turn 2 `q4_quarot`/`q8` -> Turn 3 mixed restore) at 0.0 ULP parity.
3. Zero-extra-copy fast path on uniform chains (`0` `mx.concatenate` for single-chunk runs,
   single contiguous call per run, direct sequence passthrough for uniform `kv_win_v1`).
4. `kv_sketch_k` offset synchronization across mixed runs (no double-append on `kv_win_v1`).
5. Fail-closed atomic rejection on malformed/mismatched payloads and OOM rollback on both
   empty and non-empty placement-sparse caches (`0` leaked sparse pages, `0.0 ULP` intact state).
6. `restore_hybrid_cache` cross-mode parity and fail-closed validation on corrupted snapshots.
"""

from __future__ import annotations

import os
from typing import Any

os.environ.setdefault("FAST_SILICON_CPU_ONLY", "1")

import mlx.core as mx
import numpy as np
import pytest

import fast_shared.sparse_kv as skv
from fast_qwen3.model import (
    GrowingKVCache,
    HybridPrefixSnapshot,
    close_hybrid_cache,
    restore_hybrid_cache,
    snapshot_hybrid_cache,
)

from test_fs_mykb_qwen3_sparse_qcache_cpu import _make_pool


@pytest.fixture(autouse=True)
def _cpu_device():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    skv.reset_sparse_kv_probe_cache()
    mx.random.seed(20261216)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(previous)
        skv.reset_sparse_kv_probe_cache()


def _raw_bf16_u16(arr: mx.array) -> np.ndarray:
    a = arr if arr.dtype == mx.bfloat16 else arr.astype(mx.bfloat16)
    mx.eval(a)
    return np.asarray(a.view(mx.uint16))


def _fetch_kv(cache: GrowingKVCache) -> tuple[mx.array, mx.array]:
    if cache._qcache is not None:
        k, v = cache._qcache.fetch_dequantized(out_dtype=mx.bfloat16)
    else:
        assert cache.keys is not None and cache.values is not None
        off = cache._offset
        k_loc = cache.keys[:, :, :off, :]
        v_loc = cache.values[:, :, :off, :]
        if cache._shared_prefix_bf16 is not None:
            kp, vp = cache._shared_prefix_bf16
            k = mx.concatenate([kp, k_loc], axis=2) if off > 0 else kp
            v = mx.concatenate([vp, v_loc], axis=2) if off > 0 else vp
        else:
            k, v = k_loc, v_loc
    mx.eval(k, v)
    return k, v


def _assert_zero_ulp_kv(a: GrowingKVCache, b: GrowingKVCache) -> None:
    assert a.offset == b.offset
    if a._qcache is not None and b._qcache is not None:
        assert a._qcache.sink_len == b._qcache.sink_len
        assert a._qcache.n_sealed == b._qcache.n_sealed
        assert a._qcache.hot_len == b._qcache.hot_len
    if a.offset == 0:
        return
    ka, va = _fetch_kv(a)
    kb, vb = _fetch_kv(b)
    assert ka.shape == kb.shape
    assert va.shape == vb.shape
    assert np.array_equal(_raw_bf16_u16(ka), _raw_bf16_u16(kb))
    assert np.array_equal(_raw_bf16_u16(va), _raw_bf16_u16(vb))


def _make_bf16_chunk(
    n_tok: int, *, b: int = 1, h_kv: int = 2, d: int = 128, seed: int = 1
) -> tuple[mx.array, mx.array]:
    mx.random.seed(seed)
    k = (mx.random.normal((b, h_kv, n_tok, d)) * 0.35).astype(mx.bfloat16)
    v = (mx.random.normal((b, h_kv, n_tok, d)) * 0.35).astype(mx.bfloat16)
    mx.eval(k, v)
    return (k, v)


def _make_q8_7tuple_chunk(
    n_tok: int, *, b: int = 1, h_kv: int = 2, d: int = 128, seed: int = 2
) -> tuple[Any, ...]:
    k, v = _make_bf16_chunk(n_tok, b=b, h_kv=h_kv, d=d, seed=seed)
    src = GrowingKVCache(step=max(64, n_tok), kv_i8="q8")
    src.append_cached_bf16(k, v, src_quarot=False)
    ch = src.extract_chunk_payload(0, n_tok)
    assert len(ch) == 7 and ch[0] == b"q8"
    return ch


def _make_q4_7tuple_chunk(
    n_tok: int, *, b: int = 1, h_kv: int = 2, d: int = 128, seed: int = 3
) -> tuple[Any, ...]:
    k, v = _make_bf16_chunk(n_tok, b=b, h_kv=h_kv, d=d, seed=seed)
    src = GrowingKVCache(step=max(64, n_tok), kv_i8="q4_quarot", kv_bf16_window=False)
    src.append_cached_bf16(k, v, src_quarot=False)
    ch = src.extract_chunk_payload(0, n_tok)
    assert len(ch) == 7 and ch[0] == b"q4_quarot"
    return ch


def _make_kv_win_v1_chunk(
    n_tok: int,
    *,
    mode: str = "q4_quarot",
    prefix_pad: int = 48,
    b: int = 1,
    h_kv: int = 2,
    d: int = 128,
    seed: int = 4,
) -> tuple[Any, ...]:
    """Build a realistic `kv_win_v1` chunk containing both sealed `b'quant'` and hot `b'bf16'` segments."""
    k_all, v_all = _make_bf16_chunk(prefix_pad + n_tok, b=b, h_kv=h_kv, d=d, seed=seed)
    src = GrowingKVCache(step=max(64, prefix_pad + n_tok), kv_i8=mode, kv_bf16_window=True)
    src.append_cached_bf16(k_all, v_all, src_quarot=False)
    ch = src.extract_chunk_payload(prefix_pad, prefix_pad + n_tok)
    assert len(ch) == 3 and ch[0] == b"kv_win_v1"
    return ch


def _make_i8_4tuple_chunk(
    n_tok: int, *, b: int = 1, h_kv: int = 2, d: int = 128, seed: int = 5
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    k, v = _make_bf16_chunk(n_tok, b=b, h_kv=h_kv, d=d, seed=seed)
    ks = (mx.max(mx.abs(k), axis=-1, keepdims=True) / 127.0 + mx.array(1e-4, dtype=mx.bfloat16)).astype(mx.bfloat16)
    vs = (mx.max(mx.abs(v), axis=-1, keepdims=True) / 127.0 + mx.array(1e-4, dtype=mx.bfloat16)).astype(mx.bfloat16)
    kq = mx.clip(mx.round(k / ks), -127, 127).astype(mx.int8)
    vq = mx.clip(mx.round(v / vs), -127, 127).astype(mx.int8)
    mx.eval(kq, ks, vq, vs)
    return (kq, ks, vq, vs)


def _build_mixed_sequence(seq_name: str, *, d: int = 128) -> tuple[list[tuple[Any, ...]], int]:
    if seq_name == "bf16_to_kv_win_v1_q4":
        chunks = [
            _make_bf16_chunk(32, d=d, seed=11),
            _make_bf16_chunk(32, d=d, seed=12),
            _make_kv_win_v1_chunk(48, mode="q4_quarot", prefix_pad=48, d=d, seed=13),
            _make_kv_win_v1_chunk(40, mode="q4_quarot", prefix_pad=48, d=d, seed=14),
        ]
        return chunks, 152
    if seq_name == "bf16_to_q4_7tuple":
        chunks = [
            _make_bf16_chunk(32, d=d, seed=21),
            _make_bf16_chunk(32, d=d, seed=22),
            _make_q4_7tuple_chunk(48, d=d, seed=23),
            _make_q4_7tuple_chunk(32, d=d, seed=24),
        ]
        return chunks, 144
    if seq_name == "bf16_to_q8_7tuple":
        chunks = [
            _make_bf16_chunk(32, d=d, seed=31),
            _make_bf16_chunk(24, d=d, seed=32),
            _make_q8_7tuple_chunk(40, d=d, seed=33),
            _make_q8_7tuple_chunk(32, d=d, seed=34),
        ]
        return chunks, 128
    if seq_name == "q8_to_q4_7tuple":
        chunks = [
            _make_q8_7tuple_chunk(32, d=d, seed=41),
            _make_q8_7tuple_chunk(32, d=d, seed=42),
            _make_q4_7tuple_chunk(32, d=d, seed=43),
            _make_q4_7tuple_chunk(32, d=d, seed=44),
        ]
        return chunks, 128
    if seq_name == "kv_win_v1_to_bf16":
        chunks = [
            _make_kv_win_v1_chunk(64, mode="q4_quarot", prefix_pad=0, d=d, seed=51),
            _make_bf16_chunk(32, d=d, seed=52),
            _make_bf16_chunk(24, d=d, seed=53),
        ]
        return chunks, 120
    if seq_name == "kv_win_v1_q8_and_q4_mix":
        chunks = [
            _make_kv_win_v1_chunk(48, mode="q8", prefix_pad=0, d=d, seed=61),
            _make_bf16_chunk(24, d=d, seed=62),
            _make_kv_win_v1_chunk(56, mode="q4_quarot", prefix_pad=48, d=d, seed=63),
            _make_q8_7tuple_chunk(32, d=d, seed=64),
        ]
        return chunks, 160
    if seq_name == "all_five_formats_interleaved":
        chunks = [
            _make_bf16_chunk(24, d=d, seed=71),
            _make_i8_4tuple_chunk(20, d=d, seed=72),
            _make_q8_7tuple_chunk(32, d=d, seed=73),
            _make_q4_7tuple_chunk(32, d=d, seed=74),
            _make_kv_win_v1_chunk(48, mode="q4_quarot", prefix_pad=48, d=d, seed=75),
            _make_bf16_chunk(28, d=d, seed=76),
            _make_q8_7tuple_chunk(16, d=d, seed=77),
        ]
        return chunks, 200
    raise AssertionError(f"Unknown sequence {seq_name!r}")


@pytest.mark.parametrize(
    "seq_name",
    [
        "bf16_to_kv_win_v1_q4",
        "bf16_to_q4_7tuple",
        "bf16_to_q8_7tuple",
        "q8_to_q4_7tuple",
        "kv_win_v1_to_bf16",
        "kv_win_v1_q8_and_q4_mix",
        "all_five_formats_interleaved",
    ],
)
@pytest.mark.parametrize(
    ("target_mode", "target_win", "is_sparse"),
    [
        ("bf16", False, False),
        ("q8", False, False),
        ("q8", False, True),
        ("q4_quarot", True, False),
        ("q4_quarot", True, True),
        ("q4_quarot", False, False),
        ("q4_quarot", False, True),
    ],
)
def test_mixed_precision_sequences_dense_and_sparse_zero_ulp_cpu(
    seq_name: str, target_mode: str, target_win: bool, is_sparse: bool
) -> None:
    """All 7 mixed-precision chains achieve 0.0 ULP exact parity in dense & placement-sparse caches."""
    chunks, expected_tokens = _build_mixed_sequence(seq_name, d=128)
    dense_batched = GrowingKVCache(step=64, kv_i8=target_mode, kv_bf16_window=target_win)
    dense_seq = GrowingKVCache(step=64, kv_i8=target_mode, kv_bf16_window=target_win)

    dense_batched.append_chunk_payloads(chunks)
    for ch in chunks:
        dense_seq.append_chunk_payloads([ch])

    assert dense_batched.offset == expected_tokens
    _assert_zero_ulp_kv(dense_batched, dense_seq)

    if is_sparse:
        _, pool = _make_pool(max_phys_pages=512, page_size_bytes=4096)
        try:
            sparse_batched = GrowingKVCache(
                step=64,
                kv_i8=target_mode,
                kv_bf16_window=target_win,
                sparse_pool=pool,
                sparse_capacity=512,
            )
            sparse_seq = GrowingKVCache(
                step=64,
                kv_i8=target_mode,
                kv_bf16_window=target_win,
                sparse_pool=pool,
                sparse_capacity=512,
            )
            try:
                sparse_batched.append_chunk_payloads(chunks)
                for ch in chunks:
                    sparse_seq.append_chunk_payloads([ch])
                assert sparse_batched.offset == expected_tokens
                _assert_zero_ulp_kv(sparse_batched, dense_batched)
                _assert_zero_ulp_kv(sparse_batched, sparse_seq)
                assert sparse_batched._qcache is not None
                if sparse_batched._qcache.n_sealed > 0:
                    assert pool.allocated_phys_pages > 0
            finally:
                sparse_batched.close()
                sparse_seq.close()
            assert pool.allocated_phys_pages == 0
        finally:
            pool.close()


@pytest.mark.parametrize(
    ("long_mode", "long_win"),
    [
        ("q4_quarot", True),
        ("q4_quarot", False),
        ("q8", False),
    ],
)
def test_auto_cutoff_multiturn_workflow_dense_and_sparse_zero_ulp_cpu(
    long_mode: str, long_win: bool
) -> None:
    """Turn 1 BF16 -> Turn 2 quantized cutoff crossing -> Turn 3 mixed restore matches Turn 2 at 0.0 ULP."""
    k_all, v_all = _make_bf16_chunk(256, d=128, seed=901)

    # Turn 1 (short < cutoff): BF16 cache populates first two 64-token PrefixTree chunks.
    turn1 = GrowingKVCache(step=64, kv_i8="bf16")
    turn1.append_cached_bf16(k_all[:, :, :128, :], v_all[:, :, :128, :], src_quarot=False)
    ch0 = turn1.extract_chunk_payload(0, 64)
    ch1 = turn1.extract_chunk_payload(64, 128)
    assert len(ch0) == 2 and len(ch1) == 2

    # Turn 2 (long >= cutoff): restores BF16 parent chunks into quantized cache, prefills [128:256].
    turn2 = GrowingKVCache(step=64, kv_i8=long_mode, kv_bf16_window=long_win)
    turn2.append_chunk_payloads([ch0, ch1])
    turn2.append_cached_bf16(k_all[:, :, 128:256, :], v_all[:, :, 128:256, :], src_quarot=False)
    ch2 = turn2.extract_chunk_payload(128, 192)
    ch3 = turn2.extract_chunk_payload(192, 256)
    if long_win:
        assert len(ch2) == 3 and ch2[0] == b"kv_win_v1"
        assert len(ch3) == 3 and ch3[0] == b"kv_win_v1"
    else:
        assert len(ch2) == 7 and ch2[0] == long_mode.encode("ascii")
        assert len(ch3) == 7 and ch3[0] == long_mode.encode("ascii")

    # Turn 3: restores full mixed chain [ch0(bf16), ch1(bf16), ch2(quant), ch3(quant)] in dense & sparse.
    turn3_dense = GrowingKVCache(step=64, kv_i8=long_mode, kv_bf16_window=long_win)
    turn3_dense.append_chunk_payloads([ch0, ch1, ch2, ch3])
    _assert_zero_ulp_kv(turn3_dense, turn2)

    _, pool = _make_pool(max_phys_pages=512, page_size_bytes=4096)
    try:
        turn3_sparse = GrowingKVCache(
            step=64,
            kv_i8=long_mode,
            kv_bf16_window=long_win,
            sparse_pool=pool,
            sparse_capacity=512,
        )
        try:
            turn3_sparse.append_chunk_payloads([ch0, ch1, ch2, ch3])
            _assert_zero_ulp_kv(turn3_sparse, turn2)
        finally:
            turn3_sparse.close()
        assert pool.allocated_phys_pages == 0
    finally:
        pool.close()


def test_uniform_chain_zero_extra_copy_and_coalesced_run_fast_path_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Uniform chains avoid redundant copies/concatenations; mixed chains coalesce contiguous runs."""
    orig_concat = mx.concatenate
    concat_calls: list[int] = []

    def _counting_concat(arrays: Any, axis: int = 0) -> mx.array:
        concat_calls.append(int(axis))
        return orig_concat(arrays, axis=axis)

    monkeypatch.setattr(mx, "concatenate", _counting_concat)

    # 1. Single-chunk runs across all 5 payload types MUST perform 0 mx.concatenate calls!
    bf16_1 = _make_bf16_chunk(32, d=128, seed=101)
    q8_1 = _make_q8_7tuple_chunk(32, d=128, seed=102)
    q4_1 = _make_q4_7tuple_chunk(32, d=128, seed=103)
    i8_1 = _make_i8_4tuple_chunk(32, d=128, seed=104)
    win_1 = _make_kv_win_v1_chunk(64, mode="q4_quarot", prefix_pad=0, d=128, seed=105)

    for target_mode, target_win, ch in [
        ("bf16", False, bf16_1),
        ("q8", False, q8_1),
        ("q4_quarot", False, q4_1),
        ("bf16", False, i8_1),
        ("q4_quarot", True, win_1),
    ]:
        c = GrowingKVCache(step=64, kv_i8=target_mode, kv_bf16_window=target_win)
        concat_calls.clear()
        c.append_chunk_payloads([ch])
        assert concat_calls == [], f"Unexpected mx.concatenate on single-chunk {target_mode}: {concat_calls}"

    # 2. Uniform multi-chunk kv_win_v1 passes the caller's exact list object once to append_window_payloads.
    win_chain = [
        _make_kv_win_v1_chunk(40, mode="q4_quarot", prefix_pad=0, d=128, seed=111),
        _make_kv_win_v1_chunk(40, mode="q4_quarot", prefix_pad=48, d=128, seed=112),
        _make_kv_win_v1_chunk(40, mode="q4_quarot", prefix_pad=48, d=128, seed=113),
    ]
    c_win = GrowingKVCache(step=64, kv_i8="q4_quarot", kv_bf16_window=True)
    assert c_win._qcache is not None
    orig_awp = c_win._qcache.append_window_payloads
    seen_win_args: list[Any] = []

    def _spy_awp(payloads: Any, *, repeat_batch: int = 1) -> None:
        seen_win_args.append(payloads)
        orig_awp(payloads, repeat_batch=repeat_batch)

    monkeypatch.setattr(c_win._qcache, "append_window_payloads", _spy_awp)
    c_win.append_chunk_payloads(win_chain)
    assert len(seen_win_args) == 1
    assert seen_win_args[0] is win_chain

    # 3. Uniform multi-chunk q8 7-tuple invokes append_cached_quantized once with 0 double-quantization!
    q8_chain = [_make_q8_7tuple_chunk(32, d=128, seed=120 + i) for i in range(4)]
    c_q8 = GrowingKVCache(step=128, kv_i8="q8")
    assert c_q8._qcache is not None
    orig_acq = c_q8._qcache.append_cached_quantized
    acq_calls = 0

    def _spy_acq(*args: Any, **kwargs: Any) -> None:
        nonlocal acq_calls
        acq_calls += 1
        orig_acq(*args, **kwargs)

    monkeypatch.setattr(c_q8._qcache, "append_cached_quantized", _spy_acq)
    c_q8.append_chunk_payloads(q8_chain)
    assert acq_calls == 1
    assert c_q8.offset == 128
    # Verify exact raw packed uint32 words preserved (0 re-quantization).
    expected_kw = orig_concat([ch[1] for ch in q8_chain], axis=2)
    mx.eval(expected_kw, c_q8._qcache.k_w)
    assert np.array_equal(
        np.asarray(c_q8._qcache.k_w[:, :, :128, :]),  # type: ignore[index]
        np.asarray(expected_kw),
    )

    # 4. Mixed [bf16, bf16, q8, q8] coalesces into exactly 2 runs (1 bf16 + 1 q8).
    mixed_runs = [
        _make_bf16_chunk(24, d=128, seed=131),
        _make_bf16_chunk(24, d=128, seed=132),
        _make_q8_7tuple_chunk(24, d=128, seed=133),
        _make_q8_7tuple_chunk(24, d=128, seed=134),
    ]
    c_mix = GrowingKVCache(step=128, kv_i8="q8")
    assert c_mix._qcache is not None
    bf16_calls = 0
    q8_calls = 0
    orig_ab = c_mix.append_cached_bf16
    orig_acq2 = c_mix._qcache.append_cached_quantized

    def _spy_ab(k: mx.array, v: mx.array, *, src_quarot: bool = False) -> None:
        nonlocal bf16_calls
        bf16_calls += 1
        orig_ab(k, v, src_quarot=src_quarot)

    def _spy_acq2(*args: Any, **kwargs: Any) -> None:
        nonlocal q8_calls
        q8_calls += 1
        orig_acq2(*args, **kwargs)

    monkeypatch.setattr(c_mix, "append_cached_bf16", _spy_ab)
    monkeypatch.setattr(c_mix._qcache, "append_cached_quantized", _spy_acq2)
    c_mix.append_chunk_payloads(mixed_runs)
    assert bf16_calls == 1
    assert q8_calls == 1
    assert c_mix.offset == 96


@pytest.mark.parametrize("target_mode", ["q4_quarot", "q8"])
def test_mixed_chain_with_kv_sketch_exact_offset_and_zero_ulp_cpu(target_mode: str) -> None:
    """`kv_sketch_k` stays exactly synchronized across mixed runs (no double-append on `kv_win_v1`)."""
    chunks = [
        _make_bf16_chunk(48, d=256, seed=201),
        _make_kv_win_v1_chunk(48, mode="q4_quarot", prefix_pad=48, d=256, seed=202),
        _make_q4_7tuple_chunk(48, d=256, seed=203),
        _make_q8_7tuple_chunk(48, d=256, seed=204),
    ]
    c_batched = GrowingKVCache(step=64, kv_i8=target_mode, kv_sketch_k=256)
    c_seq = GrowingKVCache(step=64, kv_i8=target_mode, kv_sketch_k=256)

    c_batched.append_chunk_payloads(chunks)
    for ch in chunks:
        c_seq.append_chunk_payloads([ch])

    assert c_batched.offset == 192
    assert c_batched._sketch is not None
    assert c_seq._sketch is not None
    assert c_batched._sketch.offset == 192
    assert c_seq._sketch.offset == 192
    _assert_zero_ulp_kv(c_batched, c_seq)

    # Empty kv_win_v1 on an empty kv_sketch_k cache must be a clean no-op (no fetch_dequantized crash).
    c_empty = GrowingKVCache(step=64, kv_i8=target_mode, kv_sketch_k=256)
    empty_win = (b"kv_win_v1", b"q4_quarot:4:64:8:32:32:1", ())
    c_empty.append_chunk_payloads([empty_win])
    assert c_empty.offset == 0
    assert c_empty._sketch is None


def test_short_sink_boundary_empty_chunks_and_tag_variants_cpu() -> None:
    """Sink-straddling switches, 0-token chunks, generators, and `bytearray`/`str` tags work at 0.0 ULP."""
    # Short BF16 prefix (< n_sinks=8) followed by kv_win_v1 and q4_7tuple
    short_bf16 = _make_bf16_chunk(4, d=128, seed=301)
    win_q4 = _make_kv_win_v1_chunk(64, mode="q4_quarot", prefix_pad=48, d=128, seed=302)
    q4_7t = _make_q4_7tuple_chunk(32, d=128, seed=303)
    q8_7t = _make_q8_7tuple_chunk(24, d=128, seed=304)

    # bytearray & str tag variants
    win_ba = (
        bytearray(b"kv_win_v1"),
        bytearray(win_q4[1]),
        tuple((bytearray(seg[0]), *seg[1:]) for seg in win_q4[2]),
    )
    q4_str = ("q4_quarot", *q4_7t[1:])
    q8_ba = (bytearray(b"q8"), *q8_7t[1:])

    # 0-token chunks across all formats
    bf16_zero = (mx.zeros((1, 2, 0, 128), dtype=mx.bfloat16), mx.zeros((1, 2, 0, 128), dtype=mx.bfloat16))
    win_empty = (b"kv_win_v1", b"q4_quarot:4:64:8:32:32:1", ())
    win_zero_seg = (
        b"kv_win_v1",
        b"q4_quarot:4:64:8:32:32:1",
        ((b"bf16", bf16_zero[0], bf16_zero[1]),),
    )
    q8_zero = (
        b"q8",
        mx.zeros((1, 2, 0, 32), dtype=mx.uint32),
        mx.zeros((1, 2, 0, 2), dtype=mx.bfloat16),
        mx.zeros((1, 2, 0, 2), dtype=mx.bfloat16),
        mx.zeros((1, 2, 0, 32), dtype=mx.uint32),
        mx.zeros((1, 2, 0, 2), dtype=mx.bfloat16),
        mx.zeros((1, 2, 0, 2), dtype=mx.bfloat16),
    )
    i8_zero = (
        mx.zeros((1, 2, 0, 128), dtype=mx.int8),
        mx.zeros((1, 2, 0, 1), dtype=mx.bfloat16),
        mx.zeros((1, 2, 0, 128), dtype=mx.int8),
        mx.zeros((1, 2, 0, 1), dtype=mx.bfloat16),
    )

    ref = GrowingKVCache(step=64, kv_i8="q4_quarot", kv_bf16_window=True)
    ref.append_chunk_payloads([short_bf16, win_q4, q4_7t, q8_7t])

    _, pool = _make_pool(max_phys_pages=512, page_size_bytes=4096)
    try:
        sp = GrowingKVCache(
            step=64, kv_i8="q4_quarot", kv_bf16_window=True, sparse_pool=pool, sparse_capacity=512
        )
        try:
            # Empty sequences / generators allocate 0 sparse pages
            sp.append_chunk_payloads([])
            sp.append_chunk_payloads(())
            sp.append_chunk_payloads(x for x in ())  # type: ignore[arg-type]
            sp.append_chunk_payloads([win_empty, win_zero_seg, bf16_zero, q8_zero, i8_zero])
            assert sp.offset == 0
            assert pool.allocated_phys_pages == 0

            # Full chain with tag variants & interleaved 0-token chunks
            sp.append_chunk_payloads(
                [win_empty, short_bf16, bf16_zero, win_ba, win_zero_seg, q4_str, q8_zero, q8_ba, i8_zero]
            )
            assert sp.offset == 124
            _assert_zero_ulp_kv(sp, ref)
        finally:
            sp.close()
        assert pool.allocated_phys_pages == 0
    finally:
        pool.close()


def test_malformed_chunk_payloads_fail_closed_atomically_cpu() -> None:
    """Malformed/mismatched payloads fail closed with `ValueError` and 0 partial mutation or sparse leaks."""
    valid_bf16 = _make_bf16_chunk(48, d=128, seed=401)
    valid_q8 = _make_q8_7tuple_chunk(32, d=128, seed=402)
    valid_q4 = _make_q4_7tuple_chunk(32, d=128, seed=403)
    valid_win = _make_kv_win_v1_chunk(48, mode="q4_quarot", prefix_pad=48, d=128, seed=404)
    k0, v0 = valid_bf16

    bad_chunks: list[Any] = [
        None,
        "not_a_tuple",
        [k0, v0],  # list instead of tuple
        (),
        (k0,),
        (k0, v0, k0),  # len 3 without b"kv_win_v1"
        (k0, v0, k0, v0, k0),  # len 5
        (k0, v0, k0, v0, k0, v0),  # len 6
        (*valid_q8, k0),  # len 8
        # Bad bf16 2-tuples
        ("not_arr", v0),
        (k0[0], v0[0]),  # 3D
        (k0, v0[:, :, :16, :]),  # shape mismatch
        (mx.zeros((1, 2, 8, 128), dtype=mx.int32), mx.zeros((1, 2, 8, 128), dtype=mx.int32)),
        (k0, v0.astype(mx.float16)),  # dtype mismatch
        # Bad i8 4-tuples
        (k0, v0, k0, "bad"),
        (k0[0], k0[0], v0[0], v0[0]),  # 3D
        (
            mx.zeros((1, 2, 8, 128), dtype=mx.bool_),
            mx.zeros((1, 2, 8, 1), dtype=mx.bfloat16),
            mx.zeros((1, 2, 8, 128), dtype=mx.bool_),
            mx.zeros((1, 2, 8, 1), dtype=mx.bfloat16),
        ),  # bool codes
        (
            mx.zeros((1, 2, 8, 128), dtype=mx.int32),
            mx.zeros((1, 2, 8, 1), dtype=mx.bfloat16),
            mx.zeros((1, 2, 8, 128), dtype=mx.int32),
            mx.zeros((1, 2, 8, 1), dtype=mx.bfloat16),
        ),  # int32 codes
        (
            mx.zeros((1, 2, 8, 128), dtype=mx.int8),
            mx.zeros((1, 2, 8, 1), dtype=mx.int32),
            mx.zeros((1, 2, 8, 128), dtype=mx.int8),
            mx.zeros((1, 2, 8, 1), dtype=mx.int32),
        ),  # non-float scales
        (
            mx.zeros((1, 2, 8, 128), dtype=mx.int8),
            mx.zeros((1, 2, 8, 1), dtype=mx.bfloat16),
            mx.zeros((1, 2, 8, 128), dtype=mx.int8),
            mx.zeros((1, 2, 8, 1), dtype=mx.float16),
        ),  # mismatched scale dtypes
        (
            mx.zeros((1, 2, 8, 128), dtype=mx.int8),
            mx.zeros((1, 2, 8, 7), dtype=mx.bfloat16),  # bad scale dim 7
            mx.zeros((1, 2, 8, 128), dtype=mx.int8),
            mx.zeros((1, 2, 8, 7), dtype=mx.bfloat16),
        ),
        # Bad quant7 7-tuples
        (b"q2_future", *valid_q8[1:]),
        ("bf16", *valid_q8[1:]),
        (b"\xff\xfe", *valid_q8[1:]),
        (b"q4_quarot", *valid_q8[1:]),  # swapped tag: pack_d=32 doesn't match q4 scale groups
        (b"q8", *valid_q4[1:]),  # swapped tag: pack_d=16 doesn't match q8 scale groups
        (b"q8", valid_q8[1].astype(mx.int32), *valid_q8[2:]),  # non-uint32 packed weight
        (b"q8", valid_q8[1], valid_q8[2].astype(mx.float16), *valid_q8[3:]),  # mismatched scale dtype
        (b"q8", valid_q8[1], valid_q8[2], valid_q8[3], valid_q8[4][:, :, :8, :], valid_q8[5], valid_q8[6]),
        # Bad kv_win_v1 3-tuples
        (b"kv_win_v1", "not_bytes", valid_win[2]),
        (b"kv_win_v1", b"\xff:4:64:8:32:32:1", valid_win[2]),
        (b"kv_win_v1", b"q4_quarot:4:64:8:32:32", valid_win[2]),  # only 6 fields
        (b"kv_win_v1", b"q2_future:4:64:8:32:32:1", valid_win[2]),  # unknown mode
        (b"kv_win_v1", b"q8:3:64:8:32:32:0", valid_win[2]),  # invalid bits
        (b"kv_win_v1", b"q8:8:16:8:32:32:0", valid_win[2]),  # invalid group_size
        (b"kv_win_v1", b"q4_quarot:4:64:8:32:32:2", valid_win[2]),  # invalid quarot flag
        (b"kv_win_v1", b"q4_quarot:8:64:8:32:32:0", valid_win[2]),  # inconsistent mode/bits
        (b"kv_win_v1", b"q8:4:64:8:32:32:1", valid_win[2]),  # inconsistent mode/quarot
        (b"kv_win_v1", b"q4_quarot:4:64:-1:32:32:1", valid_win[2]),  # negative n_sinks
        (b"kv_win_v1", b"q4_quarot:4:64:8:32:0:1", valid_win[2]),  # 0 page_size
        (b"kv_win_v1", valid_win[1], "not_segments"),
        (b"kv_win_v1", valid_win[1], ((b"unknown_seg", k0, v0),)),
        (b"kv_win_v1", valid_win[1], ((b"bf16", k0),)),  # truncated bf16 seg
        (b"kv_win_v1", valid_win[1], ((b"quant", *valid_q4[1:5]),)),  # truncated quant seg
        (
            b"kv_win_v1",
            b"q4_quarot:4:64:8:32:32:1",
            ((b"bf16", mx.zeros((1, 2, 4, 32), dtype=mx.bfloat16), mx.zeros((1, 2, 4, 32), dtype=mx.bfloat16)),),
        ),  # head_dim 32 not divisible by 64 for quarot
        # Cross-chunk dimension mismatches against valid_bf16 (B=1, H=2, D=128)
        _make_bf16_chunk(16, b=2, h_kv=2, d=128, seed=410),
        _make_bf16_chunk(16, b=1, h_kv=4, d=128, seed=411),
        _make_bf16_chunk(16, b=1, h_kv=2, d=256, seed=412),
    ]

    # Top-level invalid `chunks` container values
    c_top = GrowingKVCache(step=64, kv_i8="bf16")
    for bad_container in (None, 42, "bad", b"bad", bytearray(b"bad"), valid_bf16):
        with pytest.raises(ValueError):
            c_top.append_chunk_payloads(bad_container)  # type: ignore[arg-type]
    assert c_top.offset == 0

    _, pool = _make_pool(max_phys_pages=128, page_size_bytes=4096)
    try:
        for target_mode, use_sparse in [("bf16", False), ("q4_quarot", False), ("q4_quarot", True)]:
            cache = GrowingKVCache(
                step=64,
                kv_i8=target_mode,
                sparse_pool=(pool if use_sparse else None),
                sparse_capacity=(256 if use_sparse else None),
            )
            try:
                for bad in bad_chunks:
                    with pytest.raises(ValueError):
                        cache.append_chunk_payloads([valid_bf16, bad])
                    assert cache.offset == 0
                    if use_sparse:
                        assert pool.allocated_phys_pages == 0
            finally:
                cache.close()
        assert pool.allocated_phys_pages == 0
    finally:
        pool.close()


def test_sparse_mixed_chain_oom_rollback_empty_and_nonempty_zero_leak_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mid-chain Run-2 OOM on placement-sparse `GrowingKVCache` rolls back pages, hot/sink, & sketch at 0.0 ULP."""

    def _spy_runs(cache: GrowingKVCache, *, run2_attr: str = "append_window_payloads") -> dict[str, int]:
        counts = {"run1_completed": 0, "run2_entered": 0}
        orig_bf16 = cache.append_cached_bf16
        assert cache._qcache is not None
        orig_r2 = getattr(cache._qcache, run2_attr)

        def _wrap_bf16(*args: Any, **kwargs: Any) -> None:
            orig_bf16(*args, **kwargs)
            counts["run1_completed"] += 1

        def _wrap_r2(*args: Any, **kwargs: Any) -> Any:
            counts["run2_entered"] += 1
            return orig_r2(*args, **kwargs)

        monkeypatch.setattr(cache, "append_cached_bf16", _wrap_bf16)
        monkeypatch.setattr(cache._qcache, run2_attr, _wrap_r2)
        return counts

    # Case 1: Empty sparse cache; Run 1 (bf16, 96 tok -> maps K+V across 3 planes = 6 map_pages calls),
    # Run 2 (kv_win_v1, 128 tok -> crosses page 1 on map_pages call #7 -> OOM!).
    bf16_c = _make_bf16_chunk(96, d=128, seed=501)
    win_c = _make_kv_win_v1_chunk(128, mode="q4_quarot", prefix_pad=48, d=128, seed=502)

    backend, pool = _make_pool(max_phys_pages=64, page_size_bytes=4096)
    try:
        c = GrowingKVCache(step=64, kv_i8="q4_quarot", sparse_pool=pool, sparse_capacity=512)
        try:
            spy1 = _spy_runs(c)
            backend.fail_map_call = 7
            backend.fail_map_exc_cls = MemoryError
            with pytest.raises(MemoryError, match="Injected map_pages failure"):
                c.append_chunk_payloads([bf16_c, win_c])
            assert spy1["run1_completed"] == 1
            assert spy1["run2_entered"] == 1
            assert backend.map_calls == 7
            assert c.offset == 0
            assert c._qcache is not None and c._qcache._sparse is None
            assert c._qcache.sink_len == 0 and c._qcache.n_sealed == 0 and c._qcache.hot_len == 0
            assert pool.allocated_phys_pages == 0

            # Cache remains 100% healthy and reusable after rollback!
            backend.fail_map_call = None
            c.append_chunk_payloads([bf16_c, win_c])
            assert c.offset == 224
            dense_ref = GrowingKVCache(step=64, kv_i8="q4_quarot")
            dense_ref.append_chunk_payloads([bf16_c, win_c])
            _assert_zero_ulp_kv(c, dense_ref)
        finally:
            c.close()
        assert pool.allocated_phys_pages == 0
    finally:
        pool.close()

    # Case 2: Non-empty sparse cache with live sealed pages (sink=8, sealed=32, hot=48, offset=88);
    # Run 1 maps K+V page 1 on w plane (+2 map_pages calls) + seals/overwrites k_hot, then Run 2 hits OOM (+3)!
    pre_bf16 = _make_bf16_chunk(88, d=128, seed=510)
    run1_bf16 = _make_bf16_chunk(64, d=128, seed=511)
    run2_win = _make_kv_win_v1_chunk(256, mode="q4_quarot", prefix_pad=48, d=128, seed=512)

    backend2, pool2 = _make_pool(max_phys_pages=64, page_size_bytes=4096)
    try:
        c2 = GrowingKVCache(step=64, kv_i8="q4_quarot", sparse_pool=pool2, sparse_capacity=1024)
        try:
            c2.append_chunk_payloads([pre_bf16])
            assert c2.offset == 88
            assert c2._qcache is not None
            assert (c2._qcache.sink_len, c2._qcache.n_sealed, c2._qcache.hot_len) == (8, 32, 48)
            pre_pages = pool2.allocated_phys_pages
            pre_maps = backend2.map_calls
            assert pre_pages > 0 and pre_maps == 6
            pre_k, pre_v = _fetch_kv(c2)
            pre_k_u16 = _raw_bf16_u16(pre_k).copy()
            pre_v_u16 = _raw_bf16_u16(pre_v).copy()

            spy2 = _spy_runs(c2)
            backend2.fail_map_call = pre_maps + 3
            backend2.fail_map_exc_cls = MemoryError
            with pytest.raises(MemoryError, match="Injected map_pages failure"):
                c2.append_chunk_payloads([run1_bf16, run2_win])

            assert spy2["run1_completed"] == 1
            assert spy2["run2_entered"] == 1
            assert backend2.map_calls == pre_maps + 3
            assert c2.offset == 88
            assert (c2._qcache.sink_len, c2._qcache.n_sealed, c2._qcache.hot_len) == (8, 32, 48)
            assert pool2.allocated_phys_pages == pre_pages
            post_k, post_v = _fetch_kv(c2)
            assert np.array_equal(_raw_bf16_u16(post_k), pre_k_u16)
            assert np.array_equal(_raw_bf16_u16(post_v), pre_v_u16)
        finally:
            c2.close()
        assert pool2.allocated_phys_pages == 0
    finally:
        pool2.close()

    # Case 3: Non-empty sparse cache with ONLY sink+hot (sink=8, sealed=0, hot=48, _sparse=None);
    # Run 1 allocates _sparse (6 map_pages calls) + overwrites k_hot, then Run 2 hits OOM on call #7!
    pre_unsealed = _make_bf16_chunk(56, d=128, seed=520)
    backend3, pool3 = _make_pool(max_phys_pages=64, page_size_bytes=4096)
    try:
        c3 = GrowingKVCache(step=64, kv_i8="q4_quarot", sparse_pool=pool3, sparse_capacity=1024)
        try:
            c3.append_chunk_payloads([pre_unsealed])
            assert c3.offset == 56
            assert c3._qcache is not None and c3._qcache._sparse is None
            assert (c3._qcache.sink_len, c3._qcache.n_sealed, c3._qcache.hot_len) == (8, 0, 48)
            pre_k3, pre_v3 = _fetch_kv(c3)
            pre_k3_u16 = _raw_bf16_u16(pre_k3).copy()
            pre_v3_u16 = _raw_bf16_u16(pre_v3).copy()

            spy3 = _spy_runs(c3)
            backend3.fail_map_call = 7
            backend3.fail_map_exc_cls = MemoryError
            with pytest.raises(MemoryError, match="Injected map_pages failure"):
                c3.append_chunk_payloads([run1_bf16, run2_win])

            assert spy3["run1_completed"] == 1
            assert spy3["run2_entered"] == 1
            assert backend3.map_calls == 7
            assert c3.offset == 56
            assert c3._qcache._sparse is None
            assert (c3._qcache.sink_len, c3._qcache.n_sealed, c3._qcache.hot_len) == (8, 0, 48)
            assert pool3.allocated_phys_pages == 0
            post_k3, post_v3 = _fetch_kv(c3)
            assert np.array_equal(_raw_bf16_u16(post_k3), pre_k3_u16)
            assert np.array_equal(_raw_bf16_u16(post_v3), pre_v3_u16)
        finally:
            c3.close()
        assert pool3.allocated_phys_pages == 0
    finally:
        pool3.close()

    # Case 4: Partial-sink sparse cache (0 < sink_len=4 < eff_sinks=8, sealed=0, hot=0, _sparse=None);
    # Run 1 fills remaining 4 sink tokens + allocates _sparse (6 map_pages calls), then Run 2 hits OOM on call #7!
    pre_partial_sink = _make_bf16_chunk(4, d=128, seed=530)
    run1_sink_fill = _make_bf16_chunk(96, d=128, seed=531)
    backend4, pool4 = _make_pool(max_phys_pages=64, page_size_bytes=4096)
    try:
        c4 = GrowingKVCache(step=64, kv_i8="q4_quarot", sparse_pool=pool4, sparse_capacity=1024)
        try:
            c4.append_chunk_payloads([pre_partial_sink])
            assert c4.offset == 4
            assert c4._qcache is not None and c4._qcache._sparse is None
            assert (c4._qcache.sink_len, c4._qcache.n_sealed, c4._qcache.hot_len) == (4, 0, 0)
            pre_k4, pre_v4 = _fetch_kv(c4)
            pre_k4_u16 = _raw_bf16_u16(pre_k4).copy()
            pre_v4_u16 = _raw_bf16_u16(pre_v4).copy()

            spy4 = _spy_runs(c4)
            backend4.fail_map_call = 7
            backend4.fail_map_exc_cls = MemoryError
            with pytest.raises(MemoryError, match="Injected map_pages failure"):
                c4.append_chunk_payloads([run1_sink_fill, run2_win])

            assert spy4["run1_completed"] == 1
            assert spy4["run2_entered"] == 1
            assert backend4.map_calls == 7
            assert c4.offset == 4
            assert c4._qcache._sparse is None
            assert (c4._qcache.sink_len, c4._qcache.n_sealed, c4._qcache.hot_len) == (4, 0, 0)
            assert pool4.allocated_phys_pages == 0
            post_k4, post_v4 = _fetch_kv(c4)
            assert np.array_equal(_raw_bf16_u16(post_k4), pre_k4_u16)
            assert np.array_equal(_raw_bf16_u16(post_v4), pre_v4_u16)

            # Retry succeeds and matches dense reference at 0.0 ULP
            backend4.fail_map_call = None
            c4.append_chunk_payloads([run1_sink_fill, run2_win])
            dense4 = GrowingKVCache(step=64, kv_i8="q4_quarot")
            dense4.append_chunk_payloads([pre_partial_sink, run1_sink_fill, run2_win])
            _assert_zero_ulp_kv(c4, dense4)
        finally:
            c4.close()
        assert pool4.allocated_phys_pages == 0
    finally:
        pool4.close()

    # Case 5: Empty sparse cache with `kv_sketch_k=256` (`d=256`);
    # Run 1 lazily creates `self._sketch` + maps 6 pages, then Run 2 hits OOM on call #7 ->
    # `self._sketch` MUST reset to `None`, and subsequent retry succeeds with `offset == _sketch.offset`!
    run1_sk = _make_bf16_chunk(32, d=256, seed=540)
    run2_sk = _make_q4_7tuple_chunk(64, d=256, seed=541)
    backend5, pool5 = _make_pool(max_phys_pages=64, page_size_bytes=4096)
    try:
        c5 = GrowingKVCache(
            step=64, kv_i8="q4_quarot", kv_sketch_k=256, sparse_pool=pool5, sparse_capacity=1024
        )
        try:
            assert c5._sketch is None
            spy5 = _spy_runs(c5, run2_attr="append_cached_quantized")
            backend5.fail_map_call = 7
            backend5.fail_map_exc_cls = MemoryError
            with pytest.raises(MemoryError, match="Injected map_pages failure"):
                c5.append_chunk_payloads([run1_sk, run2_sk])

            assert spy5["run1_completed"] == 1
            assert spy5["run2_entered"] == 1
            assert backend5.map_calls == 7
            assert c5.offset == 0
            assert c5._sketch is None
            assert c5._qcache is not None and c5._qcache._sparse is None
            assert pool5.allocated_phys_pages == 0

            # Retry after clearing failure succeeds with synchronized offset & sketch offset!
            backend5.fail_map_call = None
            c5.append_chunk_payloads([run1_sk, run2_sk])
            assert c5.offset == 96
            assert c5._sketch is not None
            assert c5._sketch.offset == 96 == c5.offset
            dense5 = GrowingKVCache(step=64, kv_i8="q4_quarot", kv_sketch_k=256)
            dense5.append_chunk_payloads([run1_sk, run2_sk])
            _assert_zero_ulp_kv(c5, dense5)
            assert dense5._sketch is not None and dense5._sketch.offset == 96
        finally:
            c5.close()
        assert pool5.allocated_phys_pages == 0
    finally:
        pool5.close()


def _make_i8_4tuple_with_scale_dim(
    n_tok: int, *, scale_dim: int, scale_dtype: mx.Dtype = mx.bfloat16, d: int = 128, seed: int = 701
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    k, v = _make_bf16_chunk(n_tok, d=d, seed=seed)
    if scale_dim == 1:
        ks = (mx.max(mx.abs(k), axis=-1, keepdims=True) / 127.0 + mx.array(1e-4, dtype=mx.bfloat16)).astype(scale_dtype)
        vs = (mx.max(mx.abs(v), axis=-1, keepdims=True) / 127.0 + mx.array(1e-4, dtype=mx.bfloat16)).astype(scale_dtype)
    else:
        assert scale_dim == d
        ks = (mx.abs(k) / 127.0 + mx.array(1e-4, dtype=mx.bfloat16)).astype(scale_dtype)
        vs = (mx.abs(v) / 127.0 + mx.array(1e-4, dtype=mx.bfloat16)).astype(scale_dtype)
    kq = mx.clip(mx.round(k / ks.astype(mx.bfloat16)), -127, 127).astype(mx.int8)
    vq = mx.clip(mx.round(v / vs.astype(mx.bfloat16)), -127, 127).astype(mx.int8)
    mx.eval(kq, ks, vq, vs)
    return (kq, ks, vq, vs)


def test_mixed_i8_scale_dims_and_dtypes_zero_ulp_cpu() -> None:
    """Consecutive legacy `i8` chunks mixing per-token (`1`) and per-channel (`head_dim`) scales split cleanly."""
    i8_s1_a = _make_i8_4tuple_with_scale_dim(20, scale_dim=1, scale_dtype=mx.bfloat16, d=128, seed=711)
    i8_sd_a = _make_i8_4tuple_with_scale_dim(24, scale_dim=128, scale_dtype=mx.bfloat16, d=128, seed=712)
    i8_s1_b = _make_i8_4tuple_with_scale_dim(16, scale_dim=1, scale_dtype=mx.float16, d=128, seed=713)
    i8_sd_b = _make_i8_4tuple_with_scale_dim(20, scale_dim=128, scale_dtype=mx.float16, d=128, seed=714)
    chunks = [i8_s1_a, i8_sd_a, i8_s1_b, i8_sd_b]

    for target_mode, use_sparse in [("bf16", False), ("q8", False), ("q8", True), ("q4_quarot", False), ("q4_quarot", True)]:
        dense_batched = GrowingKVCache(step=64, kv_i8=target_mode)
        dense_seq = GrowingKVCache(step=64, kv_i8=target_mode)
        dense_batched.append_chunk_payloads(chunks)
        for ch in chunks:
            dense_seq.append_chunk_payloads([ch])
        assert dense_batched.offset == 80
        _assert_zero_ulp_kv(dense_batched, dense_seq)

        if use_sparse:
            _, pool = _make_pool(max_phys_pages=256, page_size_bytes=4096)
            try:
                sp = GrowingKVCache(step=64, kv_i8=target_mode, sparse_pool=pool, sparse_capacity=256)
                try:
                    sp.append_chunk_payloads(chunks)
                    _assert_zero_ulp_kv(sp, dense_batched)
                finally:
                    sp.close()
                assert pool.allocated_phys_pages == 0
            finally:
                pool.close()


def _make_typed_bf16_chunk(
    n_tok: int, *, dtype: mx.Dtype, d: int = 128, seed: int
) -> tuple[mx.array, mx.array]:
    k, v = _make_bf16_chunk(n_tok, d=d, seed=seed)
    kt = k.astype(dtype)
    vt = v.astype(dtype)
    mx.eval(kt, vt)
    return (kt, vt)


def _make_typed_quant7_chunk(
    n_tok: int, *, mode: str, scale_dtype: mx.Dtype, d: int = 128, seed: int
) -> tuple[Any, ...]:
    k, v = _make_typed_bf16_chunk(n_tok, dtype=scale_dtype, d=d, seed=seed)
    src = GrowingKVCache(step=max(64, n_tok), kv_i8=mode, kv_bf16_window=False)
    src.append_cached_bf16(k, v, src_quarot=False)
    ch = src.extract_chunk_payload(0, n_tok)
    assert len(ch) == 7 and ch[2].dtype == scale_dtype
    return ch


@pytest.mark.parametrize("first_dtype,second_dtype", [(mx.bfloat16, mx.float16), (mx.float16, mx.bfloat16)])
def test_mixed_bf16_fp16_2tuples_and_7tuples_dense_and_sparse_cpu(
    first_dtype: mx.Dtype, second_dtype: mx.Dtype
) -> None:
    """Consecutive `bf16` + `fp16` 2-tuples and 7-tuples never promote to `float32` and match at 0.0 ULP."""
    two_tuple_mix = [
        _make_typed_bf16_chunk(40, dtype=first_dtype, d=128, seed=801),
        _make_typed_bf16_chunk(48, dtype=second_dtype, d=128, seed=802),
        _make_typed_bf16_chunk(32, dtype=first_dtype, d=128, seed=803),
    ]
    q8_7tuple_mix = [
        _make_typed_quant7_chunk(40, mode="q8", scale_dtype=first_dtype, d=128, seed=811),
        _make_typed_quant7_chunk(48, mode="q8", scale_dtype=second_dtype, d=128, seed=812),
        _make_typed_quant7_chunk(32, mode="q8", scale_dtype=first_dtype, d=128, seed=813),
    ]
    q4_7tuple_mix = [
        _make_typed_quant7_chunk(40, mode="q4_quarot", scale_dtype=first_dtype, d=128, seed=821),
        _make_typed_quant7_chunk(48, mode="q4_quarot", scale_dtype=second_dtype, d=128, seed=822),
        _make_typed_quant7_chunk(32, mode="q4_quarot", scale_dtype=first_dtype, d=128, seed=823),
    ]

    for chunks in (two_tuple_mix, q8_7tuple_mix, q4_7tuple_mix):
        # 1. Dense BF16 target preserves first_dtype (never silently promotes to float32!)
        c_bf_b = GrowingKVCache(step=64, kv_i8="bf16")
        c_bf_s = GrowingKVCache(step=64, kv_i8="bf16")
        c_bf_b.append_chunk_payloads(chunks)
        for ch in chunks:
            c_bf_s.append_chunk_payloads([ch])
        assert c_bf_b.offset == 120
        assert c_bf_b.keys is not None and c_bf_s.keys is not None
        assert c_bf_b.keys.dtype == first_dtype
        assert c_bf_b.keys.dtype == c_bf_s.keys.dtype
        assert np.array_equal(
            np.asarray(c_bf_b.keys[:, :, :120, :].view(mx.uint16)),
            np.asarray(c_bf_s.keys[:, :, :120, :].view(mx.uint16)),
        )
        assert np.array_equal(
            np.asarray(c_bf_b.values[:, :, :120, :].view(mx.uint16)),  # type: ignore[index]
            np.asarray(c_bf_s.values[:, :, :120, :].view(mx.uint16)),  # type: ignore[index]
        )

        # 2. Dense AND placement-sparse q8 & q4_quarot targets preserve first_dtype with 0.0 ULP parity!
        for target_mode, target_win in [("q8", False), ("q4_quarot", True), ("q4_quarot", False)]:
            d_bat = GrowingKVCache(step=64, kv_i8=target_mode, kv_bf16_window=target_win)
            d_seq = GrowingKVCache(step=64, kv_i8=target_mode, kv_bf16_window=target_win)
            d_bat.append_chunk_payloads(chunks)
            for ch in chunks:
                d_seq.append_chunk_payloads([ch])
            assert d_bat.offset == 120
            assert d_bat._qcache is not None and d_bat._qcache.k_s is not None
            assert d_bat._qcache.k_s.dtype == first_dtype
            _assert_zero_ulp_kv(d_bat, d_seq)

            _, pool = _make_pool(max_phys_pages=512, page_size_bytes=4096)
            try:
                sp = GrowingKVCache(
                    step=64,
                    kv_i8=target_mode,
                    kv_bf16_window=target_win,
                    sparse_pool=pool,
                    sparse_capacity=512,
                )
                try:
                    sp.append_chunk_payloads(chunks)
                    assert sp._qcache is not None and sp._qcache._sparse is not None
                    assert sp._qcache._sparse.dtype == first_dtype
                    _assert_zero_ulp_kv(sp, d_bat)
                finally:
                    sp.close()
                assert pool.allocated_phys_pages == 0
            finally:
                pool.close()


def test_kv_sketch_skips_ineligible_dequant_and_defer_seal_guarded_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`kv_win_v1` skips `fetch_dequantized` when sketch is ineligible (`d != 256` or `b != 1`), and `_defer_seal` seals cleanly."""
    win_d128 = _make_kv_win_v1_chunk(48, mode="q4_quarot", prefix_pad=0, d=128, seed=901)
    c_inelig = GrowingKVCache(step=64, kv_i8="q4_quarot", kv_sketch_k=256)
    assert c_inelig._qcache is not None

    def _boom_fetch(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("fetch_dequantized must not be called when head_dim != 256")

    monkeypatch.setattr(c_inelig._qcache, "fetch_dequantized", _boom_fetch)
    c_inelig.append_chunk_payloads([win_d128])
    assert c_inelig.offset == 48
    assert c_inelig._sketch is None

    # Deferred-seal active on sparse cache: append_chunk_payloads seals staged tokens first,
    # and rolls back cleanly if append subsequently fails with OOM.
    pre_k, pre_v = _make_bf16_chunk(48, d=128, seed=910)
    add_bf16 = _make_bf16_chunk(64, d=128, seed=911)
    add_win = _make_kv_win_v1_chunk(96, mode="q4_quarot", prefix_pad=48, d=128, seed=912)

    _, pool = _make_pool(max_phys_pages=512, page_size_bytes=4096)
    try:
        sp = GrowingKVCache(step=64, kv_i8="q4_quarot", sparse_pool=pool, sparse_capacity=512)
        dn = GrowingKVCache(step=64, kv_i8="q4_quarot")
        try:
            assert sp._qcache is not None and sp._qcache.begin_deferred_prefill(expected_total_tokens=256)
            sp._write_bf16(pre_k, pre_v)
            assert sp._qcache.defer_seal_active
            dn._write_bf16(pre_k, pre_v)

            sp.append_chunk_payloads([add_bf16, add_win])
            assert not sp._qcache.defer_seal_active
            dn.append_chunk_payloads([add_bf16, add_win])
            _assert_zero_ulp_kv(sp, dn)
        finally:
            sp.close()
        assert pool.allocated_phys_pages == 0
    finally:
        pool.close()


def test_restore_hybrid_cache_cross_mode_parity_and_malformed_fail_closed_cpu() -> None:
    """`restore_hybrid_cache` delegates cleanly for `kv_qwin`/`kv_q`, matches at 0.0 ULP, and fails closed."""
    k_in, v_in = _make_bf16_chunk(80, d=128, seed=601)

    for src_mode, src_win in [("q4_quarot", True), ("q4_quarot", False), ("q8", False)]:
        src = GrowingKVCache(step=64, kv_i8=src_mode, kv_bf16_window=src_win)
        src.append_cached_bf16(k_in, v_in, src_quarot=False)
        snap = snapshot_hybrid_cache(list(range(80)), [src])

        for dst_mode in ("bf16", "q8", "q4_quarot"):
            for bs in (1, 2):
                restored_d = restore_hybrid_cache(snap, batch_size=bs, kv_step=64, kv_i8=dst_mode)
                try:
                    assert isinstance(restored_d[0], GrowingKVCache)
                    assert restored_d[0].offset == 80
                    if dst_mode != "bf16" and bs == 1:
                        _, pool = _make_pool(max_phys_pages=256, page_size_bytes=4096)
                        try:
                            restored_s = restore_hybrid_cache(
                                snap,
                                batch_size=1,
                                kv_step=64,
                                kv_i8=dst_mode,
                                sparse_pool=pool,
                                sparse_capacity=256,
                            )
                            try:
                                assert isinstance(restored_s[0], GrowingKVCache)
                                _assert_zero_ulp_kv(restored_s[0], restored_d[0])
                            finally:
                                close_hybrid_cache(restored_s)
                            assert pool.allocated_phys_pages == 0
                        finally:
                            pool.close()
                finally:
                    close_hybrid_cache(restored_d)

    # Corrupted kv_qwin (unknown segment kind) and kv_q (unknown src_mode) must fail closed with 0 leaks.
    bad_win_snap = HybridPrefixSnapshot(
        prefix_tokens=(1, 2, 3, 4),
        layer_states=(
            ("kv_qwin", "q4_quarot", 4, (b"kv_win_v1", b"q4_quarot:4:64:8:32:32:1", ((b"bad_seg", k_in, v_in),))),
        ),
    )
    q8_chunk = _make_q8_7tuple_chunk(16, d=128, seed=602)
    bad_q_snap = HybridPrefixSnapshot(
        prefix_tokens=tuple(range(16)),
        layer_states=(("kv_q", "q2_future", 16, *q8_chunk[1:]),),
    )
    _, pool = _make_pool(max_phys_pages=128, page_size_bytes=4096)
    try:
        for bad_snap in (bad_win_snap, bad_q_snap):
            for dst_mode, use_sp in [("bf16", False), ("q4_quarot", True)]:
                with pytest.raises(ValueError):
                    restore_hybrid_cache(
                        bad_snap,
                        batch_size=1,
                        kv_step=64,
                        kv_i8=dst_mode,
                        sparse_pool=(pool if use_sp else None),
                        sparse_capacity=(128 if use_sp else None),
                    )
                assert pool.allocated_phys_pages == 0
    finally:
        pool.close()
