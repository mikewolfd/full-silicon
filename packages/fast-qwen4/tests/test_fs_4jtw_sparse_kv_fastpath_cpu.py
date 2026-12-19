"""Pure-CPU regression, spy, micro-timing, and OOM-rollback tests for `fs-4jtw` (Parts A & C).

Verifies:
  1. `BatchQSAKVCache` (10 QSA layers, `B in {1, 4, 8, 16}`, `q4_quarot` & `bf16`) hits the
     lock-free `O(1)` writable-window fast path on `10/10` layers with `0` `pool._lock` calls
     and `0` slow-path plane calls on warm decode steps (plus scalar `int` span passing across
     `append`, `append_b1`, `_flush_hot_to_quant`, `restore_slot`, and `ensure_qwen4_sparse_pages`).
  2. Clean relative micro-timing speedup of scalar-`int` fast path and wave-hoisted
     `already_mapped=True` over forced slow-path list mapping (without brittle wall-clock thresholds).
  3. `already_mapped=True` vs `already_mapped=False` exact `0.0 ULP` parity across prefill, decode,
     `append_b1` + hot-ring flush, `restore_slot`, and `Qwen4SparseAttention`, plus fail-closed safety
     and non-uniform `list` spans.
  4. `_SparseQuantizedStorage` & `QuantizedKVCache` (`fast_shared/kv_quant.py`): scalar-`int` O(1)
     fast path (`0` `pool._lock` and `0` slow-path calls on warm step) AND page-precise mid-plane
     OOM rollback leaving `0` leaked pages when plane 2 (scales) or plane 3 (biases) raises
     `MemoryError` / OOM (including deferred-unmap reactivation restoration and post-OOM recovery).
"""

from __future__ import annotations

import os
import time
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any

os.environ.setdefault("FAST_SILICON_CPU_ONLY", "1")

import mlx.core as mx
import numpy as np
import pytest

import fast_shared.kv_quant as kvq
import fast_shared.sparse_kv as skv
from fast_shared.kv_quant import QuantizedKVCache, _SparseQuantizedStorage
from fast_shared.sparse_kv import (
    SPARSE_PAGE_SIZE_BYTES,
    SparseKvPagePool,
    SparseKvSlotBuffer,
)
import fast_qwen4.qsa as qsa_mod
from fast_qwen4.qsa import (
    BatchQSAKVCache,
    QSAKVCache,
    Qwen4QSAIndexer,
    Qwen4SparseAttention,
    _SparseQSAKVStorage,
    _groups_all_hit_hoisted_window,
    _planes_all_hit_writable_window,
    close_qwen4_sparse_cache,
    ensure_qwen4_sparse_pages,
)

from test_fs_kbvx_qsa_sparse_kv_cpu import (
    _MlxPhysicalPageMockBackend,
    _NP_RAW_DTYPES,
    _arr_to_raw_bytes,
    _assert_zero_ulp,
)


@pytest.fixture(autouse=True)
def _cpu_device():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    skv.reset_sparse_kv_probe_cache()
    mx.random.seed(47)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(previous)
        skv.reset_sparse_kv_probe_cache()


class _CountingLock:
    """Transparent `RLock` proxy separating mapping `pool._lock` calls from scatter dispatches."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.acquire_count: int = 0
        self.mapping_acquire_count: int = 0
        self.scatter_acquire_count: int = 0
        self._in_scatter: int = 0

    def reset(self) -> None:
        self.acquire_count = 0
        self.mapping_acquire_count = 0
        self.scatter_acquire_count = 0

    def _record(self) -> None:
        self.acquire_count += 1
        if self._in_scatter > 0:
            self.scatter_acquire_count += 1
        else:
            self.mapping_acquire_count += 1

    def __enter__(self) -> bool:
        self._record()
        return self._inner.__enter__()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Any:
        return self._inner.__exit__(exc_type, exc, tb)

    def acquire(self, *args: Any, **kwargs: Any) -> bool:
        self._record()
        return self._inner.acquire(*args, **kwargs)

    def release(self) -> None:
        return self._inner.release()


class _DualLayoutPhysicalPageMockBackend(_MlxPhysicalPageMockBackend):
    """Physical-page-accurate CPU mock supporting both `b_t_h_d` (QSA) and `b_h_t_d` (`kv_quant`)."""

    def _scatter_into_buf(
        self,
        dst_arr: mx.array,
        src_arr: mx.array,
        slot_ids: Sequence[int],
        pos_ids: Sequence[int],
        valid_lens: Sequence[int] | None,
        *,
        src_is_bthd: bool,
        dst_is_bhtd: bool,
    ) -> mx.array:
        if not dst_is_bhtd:
            return super()._scatter_into_buf(
                dst_arr,
                src_arr,
                slot_ids,
                pos_ids,
                valid_lens,
                src_is_bthd=src_is_bthd,
                dst_is_bhtd=False,
            )
        ctx_ptr, buf_id = self._arr_to_buf[id(dst_arr)]
        c = self._ctxs[ctx_ptr]
        vb = c["vbufs"][buf_id]
        shape = vb["shape"]
        dtype_name = vb["dtype_name"]
        b_slots, n_kv, cap_aligned, d_plane = shape
        itemsize = np.dtype(_NP_RAW_DTYPES[dtype_name]).itemsize
        tok_bytes = d_plane * itemsize
        assert self._page_size_bytes % tok_bytes == 0
        tpp = self._page_size_bytes // tok_bytes
        groups_per_slot = cap_aligned // tpp
        pages_per_slot = n_kv * groups_per_slot

        src_bhtd = src_arr.transpose(0, 2, 1, 3) if src_is_bthd else src_arr
        s_len = int(src_bhtd.shape[2])
        src_bytes = np.frombuffer(
            _arr_to_raw_bytes(src_bhtd, dtype_name), dtype=np.uint8
        ).reshape(int(src_bhtd.shape[0]), n_kv, s_len, tok_bytes)

        for r, (sid, p0) in enumerate(zip(slot_ids, pos_ids)):
            vi = s_len if valid_lens is None else int(valid_lens[r])
            assert 0 <= sid < b_slots
            for t in range(vi):
                pos = int(p0) + t
                assert 0 <= pos < cap_aligned
                group, off_in_page = divmod(pos, tpp)
                b0 = off_in_page * tok_bytes
                for head in range(n_kv):
                    lp = head * groups_per_slot + group
                    vp = sid * pages_per_slot + lp
                    assert vp in vb["v2p"], (
                        f"Sparse write fault (b_h_t_d): buf={buf_id} slot={sid} "
                        f"head={head} pos={pos} vpage={vp} is UNMAPPED!"
                    )
                    pp = vb["v2p"][vp]
                    c["phys_mem"][pp, b0 : b0 + tok_bytes] = src_bytes[r, head, t]

        return self._materialize_vbuf(ctx_ptr, buf_id)


def _make_pool(
    *,
    max_phys_pages: int = 2048,
    page_size_bytes: int = SPARSE_PAGE_SIZE_BYTES,
    deferred_unmap_low_watermark: int | None = None,
) -> tuple[SparseKvPagePool, _DualLayoutPhysicalPageMockBackend, _CountingLock]:
    backend = _DualLayoutPhysicalPageMockBackend(page_size_bytes=page_size_bytes)
    pool = SparseKvPagePool(
        max_phys_pages=max_phys_pages,
        slab_pages=min(64, max(1, max_phys_pages)),
        page_size_bytes=page_size_bytes,
        deferred_unmap_low_watermark=deferred_unmap_low_watermark,
        backend=backend,
    )
    lock_spy = _CountingLock(pool._lock)
    pool._lock = lock_spy  # type: ignore[assignment]
    orig_scatter_prefill = pool.scatter_prefill
    orig_scatter_decode = pool.scatter_decode

    def _wrapped_scatter_prefill(*args: Any, **kwargs: Any) -> tuple[Any, Any]:
        lock_spy._in_scatter += 1
        try:
            return orig_scatter_prefill(*args, **kwargs)
        finally:
            lock_spy._in_scatter -= 1

    def _wrapped_scatter_decode(*args: Any, **kwargs: Any) -> tuple[Any, Any]:
        lock_spy._in_scatter += 1
        try:
            return orig_scatter_decode(*args, **kwargs)
        finally:
            lock_spy._in_scatter -= 1

    pool.scatter_prefill = _wrapped_scatter_prefill  # type: ignore[method-assign]
    pool.scatter_decode = _wrapped_scatter_decode  # type: ignore[method-assign]
    return pool, backend, lock_spy


# ---------------------------------------------------------------------------
# Part A: BatchQSAKVCache 10-layer O(1) writable-window fast-path spies
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kv_mode", ["bf16", "q4_quarot"])
@pytest.mark.parametrize("b_slots", [1, 4, 8, 16])
def test_qsa_10_layer_warm_decode_hits_10_of_10_o1_fastpath_zero_locks_cpu(
    kv_mode: str,
    b_slots: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mandatory spy: 10 QSA layers at B=1,4,8,16 hit 10/10 O(1) fast path with 0 `pool._lock` calls."""
    pool, _, lock_spy = _make_pool(
        max_phys_pages=8192,
        page_size_bytes=SPARSE_PAGE_SIZE_BYTES,
    )
    with pool:
        caches = [
            BatchQSAKVCache(
                b_slots,
                1024,
                2,
                256,
                32,
                compress_ratio=4,
                dtype=mx.bfloat16,
                kv_mode=kv_mode,
                group_size=64,
                bf16_window=(kv_mode != "bf16"),
                n_sinks=4,
                n_hot=8,
                indexer_mode="bf16",
                sparse_pool=pool,
            )
            for _ in range(10)
        ]
        fake_cache = SimpleNamespace(layers=caches)
        slots = tuple(range(b_slots))

        # Cold prefill of 16 tokens maps the first writable page across all 10 layers
        # (bf16 tpp=16 -> pre-map 32 tokens so tokens [16, 17, 18] sit inside warm window;
        #  q4_quarot w tpp=64, s/b tpp=1024 -> tokens [16, 17, 18] sit inside warm page 0).
        ensure_qwen4_sparse_pages(fake_cache, slots, [0] * b_slots, 32)
        k_pre = (mx.random.normal((b_slots, 16, 2, 256)) * 0.25).astype(mx.bfloat16)
        v_pre = (mx.random.normal((b_slots, 16, 2, 256)) * 0.25).astype(mx.bfloat16)
        ik_pre = (mx.random.normal((b_slots, 16, 32)) * 0.25).astype(mx.bfloat16)
        for c in caches:
            c.append(k_pre, v_pre, ik_pre, slot_ids=slots)

        # Spy on `_planes_all_hit_writable_window`, `_SparseQSAKVStorage.ensure_mapped` span types,
        # and `SparseKvSlotBuffer.ensure_mapped_batch_for_write` slow-path entry.
        fast_hits = 0
        span_types: list[type] = []
        slow_plane_calls = 0

        orig_planes_hit = qsa_mod._planes_all_hit_writable_window
        orig_storage_ensure = _SparseQSAKVStorage.ensure_mapped
        orig_plane_ensure = SparseKvSlotBuffer.ensure_mapped_batch_for_write

        def _spy_planes_hit(planes, sids, starts, sl):
            nonlocal fast_hits
            hit = orig_planes_hit(planes, sids, starts, sl)
            if hit:
                fast_hits += 1
            return hit

        def _spy_storage_ensure(self_st, sids, starts, spans, **kw):
            span_types.append(type(spans))
            return orig_storage_ensure(self_st, sids, starts, spans, **kw)

        def _spy_plane_ensure(self_sb, sids, starts, sl, **kw):
            nonlocal slow_plane_calls
            slow_plane_calls += 1
            return orig_plane_ensure(self_sb, sids, starts, sl, **kw)

        monkeypatch.setattr(qsa_mod, "_planes_all_hit_writable_window", _spy_planes_hit)
        monkeypatch.setattr(_SparseQSAKVStorage, "ensure_mapped", _spy_storage_ensure)
        monkeypatch.setattr(
            SparseKvSlotBuffer, "ensure_mapped_batch_for_write", _spy_plane_ensure
        )

        # Warm decode step #1 (`already_mapped=False`, default production BatchQSAKVCache.append):
        k_dec = (mx.random.normal((b_slots, 1, 2, 256)) * 0.25).astype(mx.bfloat16)
        v_dec = (mx.random.normal((b_slots, 1, 2, 256)) * 0.25).astype(mx.bfloat16)
        ik_dec = (mx.random.normal((b_slots, 1, 32)) * 0.25).astype(mx.bfloat16)

        lock_spy.reset()
        for c in caches:
            c.append(k_dec, v_dec, ik_dec, slot_ids=slots)

        assert len(span_types) == 10
        assert all(t is int for t in span_types), f"Expected scalar int spans, got {span_types}"
        assert fast_hits == 10, f"Expected 10/10 O(1) fast-path hits, got {fast_hits}/10"
        assert slow_plane_calls == 0, f"Expected 0 slow-path plane calls, got {slow_plane_calls}"
        assert lock_spy.mapping_acquire_count == 0, (
            f"Expected 0 mapping pool._lock calls on warm decode step, got {lock_spy.mapping_acquire_count}"
        )

        # Warm decode step #2: wave-level `ensure_qwen4_sparse_pages` + `already_mapped=True`.
        hoisted_hits = 0
        orig_groups_hit = qsa_mod._groups_all_hit_hoisted_window

        def _spy_groups_hit(groups, sids, starts, sl):
            nonlocal hoisted_hits
            hit = orig_groups_hit(groups, sids, starts, sl)
            if hit:
                hoisted_hits += 1
            return hit

        monkeypatch.setattr(qsa_mod, "_groups_all_hit_hoisted_window", _spy_groups_hit)

        fast_hits = 0
        span_types.clear()
        slow_plane_calls = 0
        lock_spy.reset()

        starts = [caches[0].offsets[s] for s in slots]
        # Pass uniform list `[1] * b_slots` as rolling.py does on variable-width waves to verify
        # `ensure_qwen4_sparse_pages` collapses uniform spans to scalar `int` cleanly too.
        new_pages = ensure_qwen4_sparse_pages(fake_cache, slots, starts, [1] * b_slots)
        assert new_pages == 0
        assert lock_spy.acquire_count == 0, (
            f"Expected 0 total pool._lock calls in warm ensure_qwen4_sparse_pages, got {lock_spy.acquire_count}"
        )
        for c in caches:
            c.append(k_dec, v_dec, ik_dec, slot_ids=slots, already_mapped=True)

        assert hoisted_hits == 1
        assert len(span_types) == 0, "already_mapped=True should skip per-layer ensure_mapped"
        assert fast_hits == 0
        assert slow_plane_calls == 0
        assert lock_spy.mapping_acquire_count == 0

        close_qwen4_sparse_cache(fake_cache)
        assert pool.allocated_phys_pages == 0


def test_qsa_all_other_callsites_scalar_int_fastpath_and_page_boundary_planes_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `append_b1`, `_flush_hot_to_quant`, `restore_slot`, and q4 page-boundary planes hit scalar int fast path."""
    pool, _, lock_spy = _make_pool(
        max_phys_pages=1024,
        page_size_bytes=SPARSE_PAGE_SIZE_BYTES,
    )
    with pool:
        idx = Qwen4QSAIndexer(64, head_dim=32, compress_ratio=4, block_topk=2)
        c_bf = QSAKVCache(
            256, 2, 256, 32, compress_ratio=4, dtype=mx.bfloat16, kv_mode="bf16", sparse_pool=pool
        )
        c_q4 = QSAKVCache(
            256,
            2,
            256,
            32,
            compress_ratio=4,
            dtype=mx.bfloat16,
            kv_mode="q4_quarot",
            group_size=64,
            bf16_window=True,
            n_sinks=4,
            n_hot=8,
            sparse_pool=pool,
        )
        c_restore = BatchQSAKVCache(
            2,
            256,
            2,
            256,
            32,
            compress_ratio=4,
            dtype=mx.bfloat16,
            kv_mode="q4_quarot",
            group_size=64,
            bf16_window=True,
            n_sinks=4,
            n_hot=8,
            sparse_pool=pool,
        )
        assert c_bf._sparse is not None and c_q4._sparse is not None and c_restore._sparse is not None

        # Pre-map warm windows on all three caches.
        c_bf._sparse.ensure_mapped((0,), (0,), 64)
        c_q4._sparse.ensure_mapped((0,), (0,), 64)
        c_restore._sparse.ensure_mapped((0, 1), (0, 0), 64)

        seen_spans: list[tuple[str, type]] = []
        orig_ensure = _SparseQSAKVStorage.ensure_mapped

        def _spy_ensure(self_st, sids, starts, spans, **kw):
            seen_spans.append((self_st.kv_mode, type(spans)))
            return orig_ensure(self_st, sids, starts, spans, **kw)

        monkeypatch.setattr(_SparseQSAKVStorage, "ensure_mapped", _spy_ensure)

        k1 = (mx.random.normal((1, 1, 2, 256)) * 0.25).astype(mx.bfloat16)
        v1 = (mx.random.normal((1, 1, 2, 256)) * 0.25).astype(mx.bfloat16)
        ik1 = (mx.random.normal((1, 1, 32)) * 0.25).astype(mx.bfloat16)

        # 1. `append_b1` on warm BF16 cache: 0 mapping pool._lock acquisitions, scalar int spans.
        lock_spy.reset()
        seen_spans.clear()
        for _ in range(16):
            c_bf.append_b1(k1, v1, ik1, idx)
        assert len(seen_spans) == 16 and all(t is int for _, t in seen_spans)
        assert lock_spy.mapping_acquire_count == 0

        # 2. `append_b1` on warm q4_quarot with BF16 window: sinks [0..4) write directly,
        #    [4..12) defer in hot ring, step 12 triggers `_flush_hot_to_quant` -> scalar int, 0 mapping locks!
        lock_spy.reset()
        seen_spans.clear()
        for _ in range(14):
            c_q4.append_b1(k1, v1, ik1, idx)
        assert len(seen_spans) >= 5 and all(t is int for _, t in seen_spans)
        assert lock_spy.mapping_acquire_count == 0

        # 3. Direct `_flush_hot_to_quant` on remaining unsealed hot-ring tokens: scalar int, 0 mapping locks!
        assert c_q4._hot_sealed_end[0] < c_q4.offsets[0]
        lock_spy.reset()
        seen_spans.clear()
        c_q4._flush_hot_to_quant(0)
        assert len(seen_spans) == 1 and seen_spans[0][1] is int
        assert lock_spy.mapping_acquire_count == 0

        # 4. `restore_slot` onto already-mapped slot: scalar int, 0 mapping locks!
        snap = c_q4.snapshot_slot(0, materialize=True)
        lock_spy.reset()
        seen_spans.clear()
        c_restore.restore_slot(0, snap, indexer=idx)
        assert len(seen_spans) == 1 and seen_spans[0][1] is int
        assert lock_spy.mapping_acquire_count == 0

        # 5. On a q4_quarot word-plane page boundary (pos=64: w tpp=64 misses, s/b tpp=1024 hit!),
        #    ensure_mapped passes scalar int `1` so planes 1 & 2 STILL take SparseKvSlotBuffer's
        #    lock-free fast path (only plane 0 acquires pool._lock inside ensure_mapped_batch_for_write).
        c_pb = BatchQSAKVCache(
            1, 256, 2, 256, 32, compress_ratio=4, dtype=mx.bfloat16, kv_mode="q4_quarot",
            group_size=64, bf16_window=False, sparse_pool=pool,
        )
        assert c_pb._sparse is not None
        assert c_pb._sparse.plane_toks_per_page == (64, 1024, 1024)
        c_pb._sparse.ensure_mapped((0,), (0,), 64)
        plane_locks: list[int] = []
        orig_sb_ensure = SparseKvSlotBuffer.ensure_mapped_batch_for_write

        def _count_per_plane(self_sb, sids, starts, sl, **kw):
            before = lock_spy.acquire_count
            res = orig_sb_ensure(self_sb, sids, starts, sl, **kw)
            plane_locks.append(lock_spy.acquire_count - before)
            return res

        monkeypatch.setattr(SparseKvSlotBuffer, "ensure_mapped_batch_for_write", _count_per_plane)
        c_pb._sparse.ensure_mapped((0,), (64,), 1)
        assert len(plane_locks) == 3
        assert plane_locks[0] > 0, "Word plane (tpp=64) must map page 1 under pool._lock"
        assert plane_locks[1] == 0, "Scale plane (tpp=1024) must hit lock-free O(1) fast path"
        assert plane_locks[2] == 0, "Bias plane (tpp=1024) must hit lock-free O(1) fast path"

        c_bf.close()
        c_q4.close()
        c_restore.close()
        c_pb.close()
        assert pool.allocated_phys_pages == 0


def test_qsa_fastpath_and_wave_hoisted_microtiming_speedup_cpu() -> None:
    """Interleaved ABBA micro-timing: assert clean relative latency cut without brittle wall-clock limits."""
    b_slots = 16
    pool, _, _ = _make_pool(
        max_phys_pages=8192,
        page_size_bytes=SPARSE_PAGE_SIZE_BYTES,
    )
    with pool:
        caches = [
            BatchQSAKVCache(
                b_slots,
                1024,
                2,
                256,
                32,
                compress_ratio=4,
                dtype=mx.bfloat16,
                kv_mode="q4_quarot",
                group_size=64,
                bf16_window=False,
                indexer_mode="bf16",
                sparse_pool=pool,
            )
            for _ in range(10)
        ]
        fake_cache = SimpleNamespace(layers=caches)
        slots = tuple(range(b_slots))
        starts = [32] * b_slots
        ensure_qwen4_sparse_pages(fake_cache, slots, [0] * b_slots, 64)

        # Simulate pre-fix slow path (list spans forced straight to per-plane `ensure_mapped_batch_for_write`
        # + `_snapshot_sparse_targets`, bypassing the O(1) window check).
        list_spans = [1] * b_slots
        n_iters = 60

        def _run_slow() -> float:
            t0 = time.perf_counter()
            for _ in range(n_iters):
                ensure_qwen4_sparse_pages(fake_cache, slots, starts, 1)
                for c in caches:
                    sp = c._sparse
                    assert sp is not None
                    qsa_mod._snapshot_sparse_targets(sp.planes, slots, starts, list_spans)
                    for plane in sp.planes:
                        plane.ensure_mapped_batch_for_write(
                            slots, starts, list_spans, deferred_fence=True
                        )
            return (time.perf_counter() - t0) * 1e6 / n_iters

        def _run_int_fast() -> float:
            t0 = time.perf_counter()
            for _ in range(n_iters):
                ensure_qwen4_sparse_pages(fake_cache, slots, starts, 1)
                for c in caches:
                    assert c._sparse is not None
                    c._sparse.ensure_mapped(slots, starts, 1, deferred_fence=False)
            return (time.perf_counter() - t0) * 1e6 / n_iters

        def _run_wave_hoisted() -> float:
            t0 = time.perf_counter()
            for _ in range(n_iters):
                ensure_qwen4_sparse_pages(fake_cache, slots, starts, 1)
            return (time.perf_counter() - t0) * 1e6 / n_iters

        # Warm up caches/bytecode, then measure paired ABBA rounds and take medians.
        _run_slow()
        _run_int_fast()
        _run_wave_hoisted()

        slow_samples = []
        int_samples = []
        wave_samples = []
        for _ in range(3):
            slow_samples.append(_run_slow())
            int_samples.append(_run_int_fast())
            wave_samples.append(_run_wave_hoisted())
            wave_samples.append(_run_wave_hoisted())
            int_samples.append(_run_int_fast())
            slow_samples.append(_run_slow())

        med_slow = float(np.median(slow_samples))
        med_int = float(np.median(int_samples))
        med_wave = float(np.median(wave_samples))

        speedup_int = med_slow / max(med_int, 1e-6)
        speedup_wave = med_slow / max(med_wave, 1e-6)
        print(
            f"\n[fs-4jtw B=16 10L q4_quarot] slow={med_slow:.1f} us/step, "
            f"int_fast={med_int:.1f} us/step ({speedup_int:.2f}x), "
            f"wave_hoisted={med_wave:.1f} us/step ({speedup_wave:.2f}x)"
        )

        # Conservative relative speedup gates (observed ~7.7x and ~42x) — resilient under CI load.
        assert speedup_int >= 2.5, (
            f"Expected >=2.5x speedup from scalar int fast path; got {speedup_int:.2f}x "
            f"({med_slow:.1f} -> {med_int:.1f} us)"
        )
        assert speedup_wave >= 8.0, (
            f"Expected >=8.0x speedup from wave-hoisted path; got {speedup_wave:.2f}x "
            f"({med_slow:.1f} -> {med_wave:.1f} us)"
        )
        assert med_wave < med_int

        close_qwen4_sparse_cache(fake_cache)
        assert pool.allocated_phys_pages == 0


# ---------------------------------------------------------------------------
# Part A: `already_mapped` 0.0 ULP parity, fail-closed safety & ragged spans
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kv_mode,bf16_window",
    [("bf16", False), ("q8", False), ("q4_quarot", False), ("q4_quarot", True)],
)
def test_qsa_already_mapped_zero_ulp_parity_and_ragged_spans_cpu(
    kv_mode: str,
    bf16_window: bool,
) -> None:
    """Verify `already_mapped=True` vs `False` exact 0.0 ULP parity + non-uniform ragged list spans."""
    pool_a, _, lock_a = _make_pool(max_phys_pages=4096, page_size_bytes=4096)
    pool_b, _, lock_b = _make_pool(max_phys_pages=4096, page_size_bytes=4096)
    with pool_a, pool_b:
        idx = Qwen4QSAIndexer(64, head_dim=32, compress_ratio=4, block_topk=2)
        kw = dict(
            compress_ratio=4,
            dtype=mx.bfloat16,
            kv_mode=kv_mode,
            group_size=64,
            bf16_window=bf16_window,
            n_sinks=4,
            n_hot=8,
            indexer_mode="bf16",
        )
        c_auto = BatchQSAKVCache(4, 128, 2, 64, 32, sparse_pool=pool_a, **kw)
        c_wave = BatchQSAKVCache(4, 128, 2, 64, 32, sparse_pool=pool_b, **kw)
        dense = BatchQSAKVCache(4, 128, 2, 64, 32, sparse_pool=None, **kw)

        # 1. Ragged non-uniform prefill crossing different page counts per slot!
        ragged_lens = [3, 19, 7, 13]
        k_rag = (mx.random.normal((4, 19, 2, 64)) * 0.3).astype(mx.bfloat16)
        v_rag = (mx.random.normal((4, 19, 2, 64)) * 0.3).astype(mx.bfloat16)
        ik_rag = (mx.random.normal((4, 19, 32)) * 0.3).astype(mx.bfloat16)

        dense.append(k_rag, v_rag, ik_rag, indexer=idx, valid_lengths=ragged_lens)
        c_auto.append(
            k_rag, v_rag, ik_rag, indexer=idx, valid_lengths=ragged_lens, already_mapped=False
        )
        ensure_qwen4_sparse_pages(c_wave, (0, 1, 2, 3), [0, 0, 0, 0], ragged_lens)
        c_wave.append(
            k_rag, v_rag, ik_rag, indexer=idx, valid_lengths=ragged_lens, already_mapped=True
        )

        # Verify slot 0 (3 tokens) did not over-map pages needed only by slot 1 (19 tokens).
        assert c_auto._sparse is not None and c_wave._sparse is not None
        assert c_auto._sparse.slot_mapped_pages(0) == c_wave._sparse.slot_mapped_pages(0)
        assert c_auto._sparse.slot_mapped_pages(1) == c_wave._sparse.slot_mapped_pages(1)
        if kv_mode == "bf16":
            # 2 * 64 * 2 = 256 B/tok -> tpp=16 on 4096 B page: slot 0 needs 1 page, slot 1 needs 2!
            assert c_auto._sparse.slot_mapped_pages(0) == (1, 1)
            assert c_auto._sparse.slot_mapped_pages(1) == (2, 2)

        # 2. Uniform decode steps (`k=1`) across all 4 slots.
        for _ in range(6):
            k_d = (mx.random.normal((4, 1, 2, 64)) * 0.3).astype(mx.bfloat16)
            v_d = (mx.random.normal((4, 1, 2, 64)) * 0.3).astype(mx.bfloat16)
            ik_d = (mx.random.normal((4, 1, 32)) * 0.3).astype(mx.bfloat16)
            dense.append(k_d, v_d, ik_d, indexer=idx)
            c_auto.append(k_d, v_d, ik_d, indexer=idx, already_mapped=False)
            starts_w = [c_wave.offsets[s] for s in range(4)]
            ensure_qwen4_sparse_pages(c_wave, (0, 1, 2, 3), starts_w, 1)
            c_wave.append(k_d, v_d, ik_d, indexer=idx, already_mapped=True)

        # 3. Non-uniform ragged append inside already-mapped warm windows: 0 pool._lock calls!
        # Pre-map extra headroom so ragged [1, 3, 2, 1] fits inside every slot's writable window.
        for c_t in (c_auto, c_wave):
            ensure_qwen4_sparse_pages(c_t, (0, 1, 2, 3), [c_t.offsets[s] for s in range(4)], 8)
        k_r2 = (mx.random.normal((4, 3, 2, 64)) * 0.3).astype(mx.bfloat16)
        v_r2 = (mx.random.normal((4, 3, 2, 64)) * 0.3).astype(mx.bfloat16)
        ik_r2 = (mx.random.normal((4, 3, 32)) * 0.3).astype(mx.bfloat16)
        warm_rag = [1, 3, 2, 1]

        lock_a.reset()
        lock_b.reset()
        dense.append(k_r2, v_r2, ik_r2, indexer=idx, valid_lengths=warm_rag)
        c_auto.append(
            k_r2, v_r2, ik_r2, indexer=idx, valid_lengths=warm_rag, already_mapped=False
        )
        ensure_qwen4_sparse_pages(
            c_wave, (0, 1, 2, 3), [c_wave.offsets[s] for s in range(4)], warm_rag
        )
        c_wave.append(
            k_r2, v_r2, ik_r2, indexer=idx, valid_lengths=warm_rag, already_mapped=True
        )
        assert lock_a.mapping_acquire_count == 0
        assert lock_b.mapping_acquire_count == 0

        # 4. Exact 0.0 ULP parity across all slots against both `already_mapped=False` and dense!
        assert c_auto.offsets == c_wave.offsets == dense.offsets
        for s in range(4):
            end_s = dense.offsets[s]
            kd, vd = dense.dequantize_slot_kv((s,), end_s)
            ka, va = c_auto.dequantize_slot_kv((s,), end_s)
            kw_arr, vw_arr = c_wave.dequantize_slot_kv((s,), end_s)
            _assert_zero_ulp(kd, ka)
            _assert_zero_ulp(vd, va)
            _assert_zero_ulp(ka, kw_arr)
            _assert_zero_ulp(va, vw_arr)

        # 5. `restore_slot(..., already_mapped=True)` vs `False` exact 0.0 ULP parity.
        snap0 = c_auto.snapshot_slot(1, materialize=True)
        c_r_auto = BatchQSAKVCache(1, 128, 2, 64, 32, sparse_pool=pool_a, **kw)
        c_r_wave = BatchQSAKVCache(1, 128, 2, 64, 32, sparse_pool=pool_b, **kw)
        c_r_auto.restore_slot(0, snap0, indexer=idx, already_mapped=False)
        ensure_qwen4_sparse_pages(c_r_wave, (0,), (0,), int(snap0.positions.shape[1]))
        c_r_wave.restore_slot(0, snap0, indexer=idx, already_mapped=True)
        kra, vra = c_r_auto.dequantize_slot_kv((0,), c_r_auto.offsets[0])
        krw, vrw = c_r_wave.dequantize_slot_kv((0,), c_r_wave.offsets[0])
        _assert_zero_ulp(kra, krw)
        _assert_zero_ulp(vra, vrw)

        c_auto.close()
        c_wave.close()
        c_r_auto.close()
        c_r_wave.close()
        assert pool_a.allocated_phys_pages == 0
        assert pool_b.allocated_phys_pages == 0


def test_qsa_already_mapped_fail_closed_and_deferred_hot_flush_safety_cpu() -> None:
    """Verify fail-closed behavior and safe deferred hot-ring flush even under `already_mapped=True`."""
    pool, _, _ = _make_pool(max_phys_pages=1024, page_size_bytes=4096)
    with pool:
        idx = Qwen4QSAIndexer(64, head_dim=32, compress_ratio=4, block_topk=2)

        # 1. Fail-closed check: `already_mapped=True` on an UNMAPPED slot genuinely skips ensure_mapped
        #    (and hits the mock's unmapped write assertion), whereas `already_mapped=False` maps safely.
        c_cold = BatchQSAKVCache(
            2, 128, 2, 64, 32, compress_ratio=4, dtype=mx.bfloat16, kv_mode="bf16", sparse_pool=pool
        )
        k1 = (mx.random.normal((1, 1, 2, 64)) * 0.25).astype(mx.bfloat16)
        v1 = (mx.random.normal((1, 1, 2, 64)) * 0.25).astype(mx.bfloat16)
        ik1 = (mx.random.normal((1, 1, 32)) * 0.25).astype(mx.bfloat16)
        with pytest.raises(AssertionError, match="UNMAPPED"):
            c_cold.append(k1, v1, ik1, indexer=idx, slot_ids=(0,), already_mapped=True)
        # Default `already_mapped=False` succeeds cleanly on the same cold cache.
        c_cold.append(k1, v1, ik1, indexer=idx, slot_ids=(0,), already_mapped=False)
        assert c_cold.offsets[0] == 1
        c_cold.close()

        # 2. Deferred `append_b1` hot-ring tail + subsequent `append(..., already_mapped=True)`:
        #    `append_b1` defers tokens [4..17) in `k_hot_bf16` (n_hot=16). Here n_kv=4, hd=128,
        #    q8, group_size=32, 4096 B page -> w plane tpp = 8!
        #    Sinks [0..4) map page 0 ([0..8)). Tokens [4..17) defer in hot ring, leaving page 1
        #    ([8..16)) COMPLETELY UNMAPPED! Wave pre-maps ONLY `[17, 18)` (page 2).
        #    `append(..., already_mapped=True)` MUST still detect the pending hot flush and map
        #    intermediate page 1 `[8..16)` before `_flush_hot_to_quant`, with 0.0 ULP parity!
        c_hot_wave = QSAKVCache(
            128, 4, 128, 32, compress_ratio=4, dtype=mx.bfloat16, kv_mode="q8",
            group_size=32, bf16_window=True, n_sinks=4, n_hot=16, sparse_pool=pool,
        )
        c_hot_ref = QSAKVCache(
            128, 4, 128, 32, compress_ratio=4, dtype=mx.bfloat16, kv_mode="q8",
            group_size=32, bf16_window=True, n_sinks=4, n_hot=16, sparse_pool=None,
        )
        assert c_hot_wave._sparse is not None
        assert c_hot_wave._sparse.plane_toks_per_page[0] == 8

        for _ in range(17):
            kb = (mx.random.normal((1, 1, 4, 128)) * 0.25).astype(mx.bfloat16)
            vb = (mx.random.normal((1, 1, 4, 128)) * 0.25).astype(mx.bfloat16)
            ikb = (mx.random.normal((1, 1, 32)) * 0.25).astype(mx.bfloat16)
            c_hot_wave.append_b1(kb, vb, ikb, idx)
            c_hot_ref.append_b1(kb, vb, ikb, idx)

        assert c_hot_wave.offsets[0] == 17
        assert c_hot_wave._hot_sealed_end[0] == 4
        # Word plane has ONLY page 0 mapped; page 1 ([8..16)) is UNMAPPED!
        assert c_hot_wave._sparse.planes[0].slot_mapped_pages(0) == (1, 1)
        assert c_hot_wave._sparse.planes[0]._slot_k_pages[0][1] is None

        # Wave pre-maps ONLY `[17, 18)` (page 2), leaving page 1 STILL unmapped!
        ensure_qwen4_sparse_pages(c_hot_wave, (0,), (17,), 1)
        assert c_hot_wave._sparse.planes[0]._slot_k_pages[0][1] is None
        assert c_hot_wave._sparse.planes[0]._slot_k_pages[0][2] is not None

        k_next = (mx.random.normal((1, 1, 4, 128)) * 0.25).astype(mx.bfloat16)
        v_next = (mx.random.normal((1, 1, 4, 128)) * 0.25).astype(mx.bfloat16)
        ik_next = (mx.random.normal((1, 1, 32)) * 0.25).astype(mx.bfloat16)
        c_hot_wave.append(k_next, v_next, ik_next, indexer=idx, slot_ids=(0,), already_mapped=True)
        c_hot_ref.append(k_next, v_next, ik_next, indexer=idx, slot_ids=(0,))
        assert c_hot_wave._hot_sealed_end[0] == 18
        assert c_hot_wave._sparse.planes[0]._slot_k_pages[0][1] is not None
        kw_h, vw_h = c_hot_wave.dequantize_slot_kv((0,), 18)
        kr_h, vr_h = c_hot_ref.dequantize_slot_kv((0,), 18)
        _assert_zero_ulp(kw_h, kr_h)
        _assert_zero_ulp(vw_h, vr_h)

        # 3. Also test `Qwen4SparseAttention.__call__(..., already_mapped=True)` vs `False` parity.
        attn = Qwen4SparseAttention(
            hidden_size=64,
            n_heads=4,
            n_kv_heads=2,
            head_dim=64,
            index_heads=2,
            index_head_dim=16,
            compress_ratio=4,
            block_topk=2,
            reference_bf16=True,
        )
        c_at_false = BatchQSAKVCache(
            2, 64, 2, 64, 16, compress_ratio=4, dtype=mx.bfloat16, kv_mode="q4_quarot",
            group_size=64, bf16_window=True, n_sinks=4, n_hot=8, sparse_pool=pool,
        )
        c_at_true = BatchQSAKVCache(
            2, 64, 2, 64, 16, compress_ratio=4, dtype=mx.bfloat16, kv_mode="q4_quarot",
            group_size=64, bf16_window=True, n_sinks=4, n_hot=8, sparse_pool=pool,
        )
        x_pre = (mx.random.normal((2, 8, 64)) * 0.1).astype(mx.bfloat16)
        y_pre_f = attn(x_pre, cache=c_at_false, slot_ids=(0, 1), already_mapped=False)
        ensure_qwen4_sparse_pages(c_at_true, (0, 1), [0, 0], 8)
        y_pre_t = attn(x_pre, cache=c_at_true, slot_ids=(0, 1), already_mapped=True)
        _assert_zero_ulp(y_pre_f, y_pre_t)

        x_dec = (mx.random.normal((2, 1, 64)) * 0.1).astype(mx.bfloat16)
        y_dec_f = attn(x_dec, cache=c_at_false, slot_ids=(0, 1), already_mapped=False)
        ensure_qwen4_sparse_pages(c_at_true, (0, 1), [8, 8], 1)
        y_dec_t = attn(x_dec, cache=c_at_true, slot_ids=(0, 1), already_mapped=True)
        _assert_zero_ulp(y_dec_f, y_dec_t)

        # 4. Non-exact int types (`np.int32`, `bool`) fall back cleanly to slow path.
        assert not _planes_all_hit_writable_window(
            c_at_false._sparse.planes, (0, 1), [0, 0], np.int32(1)  # type: ignore[union-attr]
        )
        assert not _planes_all_hit_writable_window(
            c_at_false._sparse.planes, (0, 1), [0, 0], True  # type: ignore[union-attr]
        )
        assert not _groups_all_hit_hoisted_window((), (0,), (0,), 1)

        c_hot_wave.close()
        c_at_false.close()
        c_at_true.close()
        assert pool.allocated_phys_pages == 0


# ---------------------------------------------------------------------------
# Part C (`kv_quant.py`): `_SparseQuantizedStorage` fast path + OOM rollback
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("b_slots", [1, 4, 8, 16])
def test_sparse_quantized_storage_scalar_int_fastpath_zero_slow_calls_cpu(
    bits: int,
    b_slots: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `_SparseQuantizedStorage` & `QuantizedKVCache` hit scalar-int fast path with 0 slow/lock calls."""
    pool, _, lock_spy = _make_pool(max_phys_pages=4096, page_size_bytes=4096)
    with pool:
        cache = QuantizedKVCache(
            bits=bits,
            group_size=64,
            bf16_window=False,
            sparse_pool=pool,
            sparse_capacity=64,
        )
        # Warm initial page for all `b_slots` via `write_ragged`.
        k0 = (mx.random.normal((b_slots, 2, 4, 128)) * 0.25).astype(mx.bfloat16)
        v0 = (mx.random.normal((b_slots, 2, 4, 128)) * 0.25).astype(mx.bfloat16)
        cache.write_ragged(k0, v0, seq_lens=[4] * b_slots)
        assert cache._sparse is not None

        slow_plane_calls = 0
        orig_plane_ensure = SparseKvSlotBuffer.ensure_mapped_batch_for_write

        def _spy_plane_ensure(self_sb, sids, starts, sl, **kw):
            nonlocal slow_plane_calls
            slow_plane_calls += 1
            return orig_plane_ensure(self_sb, sids, starts, sl, **kw)

        monkeypatch.setattr(
            SparseKvSlotBuffer, "ensure_mapped_batch_for_write", _spy_plane_ensure
        )

        slots = list(range(b_slots))
        starts = [4] * b_slots

        # 1. Direct `_SparseQuantizedStorage.ensure_mapped` with scalar int AND uniform list:
        lock_spy.reset()
        slow_plane_calls = 0
        cache._sparse.ensure_mapped(slots, starts, 1)
        cache._sparse.ensure_mapped(slots, starts, [1] * b_slots)
        assert slow_plane_calls == 0
        assert lock_spy.acquire_count == 0

        # 2. Real `QuantizedKVCache.append_ragged` warm uniform decode step:
        k1 = (mx.random.normal((b_slots, 2, 1, 128)) * 0.25).astype(mx.bfloat16)
        v1 = (mx.random.normal((b_slots, 2, 1, 128)) * 0.25).astype(mx.bfloat16)
        lock_spy.reset()
        slow_plane_calls = 0
        cache.append_ragged(k1, v1, valid_lengths=[1] * b_slots)
        assert slow_plane_calls == 0
        assert lock_spy.mapping_acquire_count == 0

        # 3. Non-uniform ragged warm step inside mapped pages: still 0 mapping locks!
        if b_slots >= 4:
            k2 = (mx.random.normal((b_slots, 2, 3, 128)) * 0.25).astype(mx.bfloat16)
            v2 = (mx.random.normal((b_slots, 2, 3, 128)) * 0.25).astype(mx.bfloat16)
            ragged_vl = [(i % 3) + 1 for i in range(b_slots)]
            lock_spy.reset()
            slow_plane_calls = 0
            cache.append_ragged(k2, v2, valid_lengths=ragged_vl)
            assert slow_plane_calls == 0
            assert lock_spy.mapping_acquire_count == 0

        # 4. Capacity boundary still fails closed even when `capacity < plane.cap_aligned`!
        assert cache._sparse.capacity == 64
        assert cache._sparse.planes[0].cap_aligned >= 64
        with pytest.raises(ValueError, match="exceeds sparse capacity"):
            cache._sparse.ensure_mapped([0], [64], 1)
        with pytest.raises(ValueError, match="exceeds sparse capacity"):
            cache._sparse.ensure_mapped([0], [63], [2])

        cache.close()
        assert pool.allocated_phys_pages == 0


@pytest.mark.parametrize("fail_plane_idx", [1, 2])
def test_sparse_quantized_storage_mid_plane_oom_rollback_zero_leaked_pages_cpu(
    fail_plane_idx: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Inject OOM (`MemoryError`) on plane 2 (`s`) or plane 3 (`b`) -> assert 0 leaked pages!"""
    # Geometry: batch=2, heads=2, head_dim=128, bits=8, group_size=64, page_size=4096:
    #   words=32 (uint32, 128 B/tok/head -> tpp=32, ppg=2 heads -> 4 phys K+V pages per group)
    #   scales=2 (bf16, 4 B/tok/head -> tpp=1024, ppg=2 heads -> 4 phys K+V pages per group)
    #   biases=2 (bf16, 4 B/tok/head -> tpp=1024, ppg=2 heads -> 4 phys K+V pages per group)
    # Each newly mapped slot group across all 3 planes = 4 + 4 + 4 = 12 phys pages.
    pool, _, _ = _make_pool(max_phys_pages=64, page_size_bytes=4096)
    with pool:
        cache = QuantizedKVCache(
            bits=8,
            group_size=64,
            bf16_window=False,
            sparse_pool=pool,
            sparse_capacity=64,
        )
        k_init = (mx.random.normal((2, 2, 4, 128)) * 0.25).astype(mx.bfloat16)
        v_init = (mx.random.normal((2, 2, 4, 128)) * 0.25).astype(mx.bfloat16)
        cache.write_ragged(k_init, v_init, seq_lens=[4, 0])
        assert cache._sparse is not None
        assert cache.row_ends == [4, 0] and cache.n_sealed == 4

        alloc_before = pool.allocated_phys_pages
        assert alloc_before == 12
        mapped_before = [p.slot_mapped_pages(0) for p in cache._sparse.planes]
        mapped_slot1_before = [p.slot_mapped_pages(1) for p in cache._sparse.planes]
        assert mapped_before == [(2, 2), (2, 2), (2, 2)]
        assert mapped_slot1_before == [(0, 0), (0, 0), (0, 0)]
        k0_before, v0_before = cache.fetch_dequantized_row(0)

        target_plane = cache._sparse.planes[fail_plane_idx]
        orig_ensure = target_plane.ensure_mapped_batch_for_write

        def _inject_oom(*args: Any, **kwargs: Any) -> int:
            raise MemoryError(f"Injected mid-plane OOM on plane {fail_plane_idx}")

        monkeypatch.setattr(target_plane, "ensure_mapped_batch_for_write", _inject_oom)

        # Trigger mapping slot 1 across planes 0..fail_plane_idx: earlier plane(s) allocate & map
        # 4 (or 8) real physical pages before `target_plane` raises MemoryError!
        k_grow = (mx.random.normal((2, 2, 2, 128)) * 0.5).astype(mx.bfloat16)
        v_grow = (mx.random.normal((2, 2, 2, 128)) * 0.5).astype(mx.bfloat16)
        with pytest.raises(MemoryError, match=f"plane {fail_plane_idx}"):
            cache.append_ragged(k_grow, v_grow, valid_lengths=[2, 2])

        # ZERO leaked pages in pool, ZERO lingering mappings on slot 1, NO stranded fence!
        assert pool.allocated_phys_pages == alloc_before
        assert not pool.has_uncommitted_fence
        assert [p.slot_mapped_pages(0) for p in cache._sparse.planes] == mapped_before
        assert [p.slot_mapped_pages(1) for p in cache._sparse.planes] == mapped_slot1_before
        assert cache.row_ends == [4, 0] and cache.n_sealed == 4
        # Writable window for slot 1 must be empty (invalidated during rollback)!
        for p in cache._sparse.planes:
            assert p._slot_writable_page_lo[1] == 0 and p._slot_mapped_page_hi[1] == 0

        # Previously committed slot 0 data is 100% bit-exact intact!
        k0_after, v0_after = cache.fetch_dequantized_row(0)
        _assert_zero_ulp(k0_before, k0_after)
        _assert_zero_ulp(v0_before, v0_after)

        # Restore target plane and verify slot 1 can now be written cleanly with no corruption!
        monkeypatch.setattr(target_plane, "ensure_mapped_batch_for_write", orig_ensure)
        cache.append_ragged(k_grow, v_grow, valid_lengths=[2, 2])
        assert cache.row_ends == [6, 2]
        assert pool.allocated_phys_pages == 24
        cache.close()
        assert pool.allocated_phys_pages == 0


def test_sparse_quantized_storage_real_pool_exhaustion_plane2_and_plane3_plus_deferred_cpu() -> None:
    """Real `SparseKvPoolExhaustedError` on plane 2 (`s`) and plane 3 (`b`) + deferred-page rollback."""
    # Geometry: batch=2, heads=1, head_dim=64, bits=8, group_size=64, page_size=4096:
    #   Each plane needs 2 phys K+V pages per slot group -> 6 phys pages per slot across 3 planes.
    # 1. Plane 2 (`s`) real pool exhaustion: budget = 8 fits slot 0 (6 pages) + plane 0 of slot 1
    #    (+2 pages -> 8/8 full!), then plane 1 (`s`) exhausts pool -> rolls back plane 0's +2 pages!
    pool_p2, _, _ = _make_pool(max_phys_pages=8, page_size_bytes=4096)
    with pool_p2:
        cache = QuantizedKVCache(
            bits=8, group_size=64, bf16_window=False, sparse_pool=pool_p2, sparse_capacity=16
        )
        k0 = (mx.random.normal((2, 1, 2, 64)) * 0.25).astype(mx.bfloat16)
        v0 = (mx.random.normal((2, 1, 2, 64)) * 0.25).astype(mx.bfloat16)
        cache.write_ragged(k0, v0, seq_lens=[2, 0])
        assert pool_p2.allocated_phys_pages == 6
        k_ref, v_ref = cache.fetch_dequantized_row(0)

        with pytest.raises(MemoryError, match="SparseKvPagePool OOM"):
            cache.append_ragged(k0 * 2.0, v0 * 2.0, valid_lengths=[2, 2])
        assert pool_p2.allocated_phys_pages == 6
        assert cache._sparse is not None
        assert [p.slot_mapped_pages(1) for p in cache._sparse.planes] == [(0, 0), (0, 0), (0, 0)]
        k_chk, v_chk = cache.fetch_dequantized_row(0)
        _assert_zero_ulp(k_ref, k_chk)
        _assert_zero_ulp(v_ref, v_chk)
        cache.close()
        assert pool_p2.allocated_phys_pages == 0

    # 2. Plane 3 (`b`) real pool exhaustion: budget = 10 fits slot 0 (6 pages) + plane 0 (+2) +
    #    plane 1 (+2 -> 10/10 full!), then plane 2 (`b`) exhausts pool -> rolls back +4 pages!
    pool_p3, _, _ = _make_pool(max_phys_pages=10, page_size_bytes=4096)
    with pool_p3:
        cache = QuantizedKVCache(
            bits=8, group_size=64, bf16_window=False, sparse_pool=pool_p3, sparse_capacity=16
        )
        k0 = (mx.random.normal((2, 1, 2, 64)) * 0.25).astype(mx.bfloat16)
        v0 = (mx.random.normal((2, 1, 2, 64)) * 0.25).astype(mx.bfloat16)
        cache.write_ragged(k0, v0, seq_lens=[2, 0])
        assert pool_p3.allocated_phys_pages == 6

        # Also test direct `_SparseQuantizedStorage.write` path (non-ragged caller)!
        kw, ks, kb = mx.quantize(k0[1:2], group_size=64, bits=8)
        vw, vs, vb = mx.quantize(v0[1:2], group_size=64, bits=8)
        assert cache._sparse is not None
        with pytest.raises(MemoryError, match="SparseKvPagePool OOM"):
            cache._sparse.write(0, (kw, ks, kb, vw, vs, vb), row=1, valid_lens=None)
        assert pool_p3.allocated_phys_pages == 6
        assert [p.slot_mapped_pages(1) for p in cache._sparse.planes] == [(0, 0), (0, 0), (0, 0)]
        assert not pool_p3.has_uncommitted_fence
        cache.close()
        assert pool_p3.allocated_phys_pages == 0

    # 3. Deferred-unmap reactivation rollback: slot 1 has deferred pages on plane 0 & 1,
    #    plane 2 is unmapped and OOMs -> deferred pages on plane 0 & 1 are restored to deferred!
    pool_def, _, _ = _make_pool(
        max_phys_pages=10, page_size_bytes=4096, deferred_unmap_low_watermark=0
    )
    with pool_def:
        st = _SparseQuantizedStorage(
            pool_def, capacity=16, batch=2, heads=1, words=16, groups=1, dtype=mx.bfloat16
        )
        # Map slot 0 across all 3 planes (6 phys pages) and slot 1 on plane 0 & 1 only (4 phys pages),
        # then defer slot 1 on plane 0 & 1 via reset_slots. Pool is 10/10 full (4 deferred).
        st.ensure_mapped([0], [0], 2)
        st.planes[0].ensure_mapped_batch_for_write([1], [0], 2)
        st.planes[1].ensure_mapped_batch_for_write([1], [0], 2)
        st.planes[0].reset_slots([1])
        st.planes[1].reset_slots([1])
        assert pool_def.allocated_phys_pages == 10
        assert st.planes[0].slot_deferred_pages(1) == (1, 1)
        assert st.planes[1].slot_deferred_pages(1) == (1, 1)
        assert st.planes[2].slot_mapped_pages(1) == (0, 0)

        # Now `st.ensure_mapped([1], [0], 2)` reactivates plane 0 & 1 deferred pages, then plane 2
        # needs +2 fresh pages -> OOM (0 free, 0 remaining deferred to reclaim) -> rolls back!
        with pytest.raises(MemoryError, match="SparseKvPagePool OOM"):
            st.ensure_mapped([1], [0], 2)

        assert pool_def.allocated_phys_pages == 10
        assert st.planes[0].slot_deferred_pages(1) == (1, 1)
        assert st.planes[1].slot_deferred_pages(1) == (1, 1)
        assert st.planes[2].slot_mapped_pages(1) == (0, 0)
        assert st.planes[0]._slot_writable_page_lo[1] == 0
        assert st.planes[0]._slot_mapped_page_hi[1] == 0
        st.close()
        assert pool_def.allocated_phys_pages == 0



# ---------------------------------------------------------------------------
# Review Follow-Up Tests (bf16_window seal_rows, append_b1 hot flush, active_mask/_write_kv, strict types)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fail_plane_idx", [1, 2])
def test_quantized_kv_bf16_window_seal_rows_uniform_ragged_and_mid_plane_oom_cpu(
    fail_plane_idx: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `QuantizedKVCache(bf16_window=True)` uniform/non-uniform `seal_rows` + mid-plane OOM 0 leaks."""
    pool, _, lock_spy = _make_pool(max_phys_pages=64, page_size_bytes=4096)
    with pool:
        sparse = QuantizedKVCache(
            bits=8, group_size=64, bf16_window=True, n_sinks=2, n_hot=2, page_size=2,
            sparse_pool=pool, sparse_capacity=32,
        )
        dense = QuantizedKVCache(
            bits=8, group_size=64, bf16_window=True, n_sinks=2, n_hot=2, page_size=2,
            sparse_pool=None,
        )
        k_init = (mx.random.normal((2, 1, 4, 64)) * 0.25).astype(mx.bfloat16)
        v_init = (mx.random.normal((2, 1, 4, 64)) * 0.25).astype(mx.bfloat16)
        sparse.write_ragged(k_init, v_init, seq_lens=[4, 4])
        dense.write_ragged(k_init, v_init, seq_lens=[4, 4])
        assert sparse.n_sealed == 0 and sparse._sparse is None

        # 1. Cold uniform seal_rows (`n_seal_i = 2` for both rows -> allocates 12 phys pages).
        k_u1 = (mx.random.normal((2, 1, 2, 64)) * 0.25).astype(mx.bfloat16)
        v_u1 = (mx.random.normal((2, 1, 2, 64)) * 0.25).astype(mx.bfloat16)
        sparse.append_ragged(k_u1, v_u1, valid_lengths=[2, 2])
        dense.append_ragged(k_u1, v_u1, valid_lengths=[2, 2])
        assert sparse._sparse is not None
        assert sparse.n_sealed == 2 and pool.allocated_phys_pages == 12

        # 2. Warm uniform seal_rows (`n_seal_i = 2` for both rows): 0 mapping locks & 0 slow plane calls!
        slow_calls = 0
        orig_sb_ensure = SparseKvSlotBuffer.ensure_mapped_batch_for_write

        def _spy_sb(self_sb, sids, starts, sl, **kw):
            nonlocal slow_calls
            slow_calls += 1
            return orig_sb_ensure(self_sb, sids, starts, sl, **kw)

        monkeypatch.setattr(SparseKvSlotBuffer, "ensure_mapped_batch_for_write", _spy_sb)
        k_u2 = (mx.random.normal((2, 1, 2, 64)) * 0.25).astype(mx.bfloat16)
        v_u2 = (mx.random.normal((2, 1, 2, 64)) * 0.25).astype(mx.bfloat16)
        lock_spy.reset()
        slow_calls = 0
        sparse.append_ragged(k_u2, v_u2, valid_lengths=[2, 2])
        dense.append_ragged(k_u2, v_u2, valid_lengths=[2, 2])
        assert slow_calls == 0
        assert lock_spy.mapping_acquire_count == 0

        # 3. Warm non-uniform seal_rows (`valid_lengths=[4, 2]` -> row 0 seals 4, row 1 seals 2): 0 locks + 0.0 ULP!
        k_nu = (mx.random.normal((2, 1, 4, 64)) * 0.25).astype(mx.bfloat16)
        v_nu = (mx.random.normal((2, 1, 4, 64)) * 0.25).astype(mx.bfloat16)
        lock_spy.reset()
        slow_calls = 0
        sparse.append_ragged(k_nu, v_nu, valid_lengths=[4, 2])
        dense.append_ragged(k_nu, v_nu, valid_lengths=[4, 2])
        assert slow_calls == 0
        assert lock_spy.mapping_acquire_count == 0
        assert sparse.row_ends == dense.row_ends == [12, 10]
        for r in (0, 1):
            ks, vs = sparse.fetch_dequantized_row(r)
            kd, vd = dense.fetch_dequantized_row(r)
            _assert_zero_ulp(ks, kd)
            _assert_zero_ulp(vs, vd)
        monkeypatch.setattr(SparseKvSlotBuffer, "ensure_mapped_batch_for_write", orig_sb_ensure)
        sparse.close()
        assert pool.allocated_phys_pages == 0

        # 4. Mid-plane OOM on windowed `seal_rows` when `n_sealed > 0` -> 0 leaked pages & state intact!
        w_oom = QuantizedKVCache(
            bits=8, group_size=64, bf16_window=True, n_sinks=2, n_hot=2, page_size=2,
            sparse_pool=pool, sparse_capacity=32,
        )
        w_oom.write_ragged(k_init, v_init, seq_lens=[4, 4])
        # Seal row 0 only (6 phys pages mapped on slot 0, slot 1 still unmapped).
        w_oom.append_ragged(k_u1, v_u1, valid_lengths=[2, 0])
        assert w_oom._sparse is not None
        assert w_oom.n_sealed == 2 and pool.allocated_phys_pages == 6
        assert [p.slot_mapped_pages(1) for p in w_oom._sparse.planes] == [(0, 0), (0, 0), (0, 0)]
        k0_before, v0_before = w_oom.fetch_dequantized_row(0)
        k1_before, v1_before = w_oom.fetch_dequantized_row(1)

        target_plane = w_oom._sparse.planes[fail_plane_idx]

        def _inject_oom(*args: Any, **kwargs: Any) -> int:
            raise MemoryError(f"Injected windowed seal OOM on plane {fail_plane_idx}")

        monkeypatch.setattr(target_plane, "ensure_mapped_batch_for_write", _inject_oom)
        with pytest.raises(MemoryError, match=f"plane {fail_plane_idx}"):
            w_oom.append_ragged(k_nu, v_nu, valid_lengths=[4, 2])

        assert pool.allocated_phys_pages == 6
        assert not pool.has_uncommitted_fence
        assert [p.slot_mapped_pages(1) for p in w_oom._sparse.planes] == [(0, 0), (0, 0), (0, 0)]
        assert w_oom.row_ends == [6, 4] and w_oom.n_sealed == 2
        k0_after, v0_after = w_oom.fetch_dequantized_row(0)
        k1_after, v1_after = w_oom.fetch_dequantized_row(1)
        _assert_zero_ulp(k0_before, k0_after)
        _assert_zero_ulp(v0_before, v0_after)
        _assert_zero_ulp(k1_before, k1_after)
        _assert_zero_ulp(v1_before, v1_after)
        w_oom.close()
        assert pool.allocated_phys_pages == 0


def test_qsa_append_b1_already_mapped_deferred_hot_flush_unmapped_page_cpu() -> None:
    """`append_b1(..., already_mapped=True)` flushing deferred hot ring over unmapped intermediate page -> 0.0 ULP."""
    pool, _, _ = _make_pool(max_phys_pages=1024, page_size_bytes=4096)
    with pool:
        idx = Qwen4QSAIndexer(64, head_dim=32, compress_ratio=4, block_topk=2)
        c_sp = QSAKVCache(
            128, 4, 128, 32, compress_ratio=4, dtype=mx.bfloat16, kv_mode="q8",
            group_size=32, bf16_window=True, n_sinks=4, n_hot=16, sparse_pool=pool,
        )
        c_ref = QSAKVCache(
            128, 4, 128, 32, compress_ratio=4, dtype=mx.bfloat16, kv_mode="q8",
            group_size=32, bf16_window=True, n_sinks=4, n_hot=16, sparse_pool=None,
        )
        assert c_sp._sparse is not None
        assert c_sp._sparse.plane_toks_per_page[0] == 8

        # Pre-map ONLY page 0 ([0..8)) for the 4 sink tokens; leave pages 1 ([8..16)) and 2 ([16..24)) unmapped.
        c_sp._sparse.ensure_mapped((0,), (0,), 4)
        for step in range(21):
            kb = (mx.random.normal((1, 1, 4, 128)) * 0.25).astype(mx.bfloat16)
            vb = (mx.random.normal((1, 1, 4, 128)) * 0.25).astype(mx.bfloat16)
            ikb = (mx.random.normal((1, 1, 32)) * 0.25).astype(mx.bfloat16)
            if step == 20:
                # Immediately before step 20 (`pos=20`, `pos - _hot_sealed_end[0] == 16 == n_hot`),
                # page 1 ([8..16)) and page 2 ([16..24)) are STILL UNMAPPED!
                assert c_sp._hot_sealed_end[0] == 4
                assert c_sp._sparse.planes[0]._slot_k_pages[0][1] is None
                assert c_sp._sparse.planes[0]._slot_k_pages[0][2] is None
            c_sp.append_b1(kb, vb, ikb, idx, already_mapped=True)
            c_ref.append_b1(kb, vb, ikb, idx)

        assert c_sp.offsets[0] == 21
        assert c_sp._hot_sealed_end[0] == 20
        assert c_sp._sparse.planes[0]._slot_k_pages[0][1] is not None
        assert c_sp._sparse.planes[0]._slot_k_pages[0][2] is not None
        ks, vs = c_sp.dequantize_slot_kv((0,), 21)
        kr, vr = c_ref.dequantize_slot_kv((0,), 21)
        _assert_zero_ulp(ks, kr)
        _assert_zero_ulp(vs, vr)
        c_sp.close()
        assert pool.allocated_phys_pages == 0


def test_qsa_attention_active_mask_already_mapped_and_write_kv_cpu() -> None:
    """Verify `Qwen4SparseAttention(active_mask=..., already_mapped=True)` & `_write_kv(already_mapped=True)`."""
    pool, _, lock_spy = _make_pool(max_phys_pages=1024, page_size_bytes=4096)
    with pool:
        # 1. `Qwen4SparseAttention.__call__(..., active_mask=[True, False], already_mapped=True)`
        attn = Qwen4SparseAttention(
            hidden_size=64,
            n_heads=4,
            n_kv_heads=2,
            head_dim=64,
            index_heads=2,
            index_head_dim=16,
            compress_ratio=4,
            block_topk=2,
            reference_bf16=True,
        )
        c_false = BatchQSAKVCache(
            2, 64, 2, 64, 16, compress_ratio=4, dtype=mx.bfloat16, kv_mode="q4_quarot",
            group_size=64, bf16_window=True, n_sinks=4, n_hot=8, sparse_pool=pool,
        )
        c_true = BatchQSAKVCache(
            2, 64, 2, 64, 16, compress_ratio=4, dtype=mx.bfloat16, kv_mode="q4_quarot",
            group_size=64, bf16_window=True, n_sinks=4, n_hot=8, sparse_pool=pool,
        )
        # Pre-map ONLY slot 0 on `c_true` (slot 1 stays unmapped to confirm inactive row never writes).
        ensure_qwen4_sparse_pages(c_true, (0,), [0], 16)
        x_step = (mx.random.normal((2, 4, 64)) * 0.1).astype(mx.bfloat16)
        y_f = attn(
            x_step, cache=c_false, slot_ids=(0, 1), active_mask=[True, False], already_mapped=False
        )
        lock_spy.reset()
        y_t = attn(
            x_step, cache=c_true, slot_ids=(0, 1), active_mask=[True, False], already_mapped=True
        )
        assert lock_spy.mapping_acquire_count == 0
        _assert_zero_ulp(y_f, y_t)
        assert float(mx.max(mx.abs(y_t[1])).item()) == 0.0
        assert c_true._sparse is not None
        assert c_true._sparse.slot_mapped_pages(1) == (0, 0)
        c_false.close()
        c_true.close()

        # 2. `BatchQSAKVCache._write_kv(..., already_mapped=True/False)` on bf16 & q4_quarot.
        for kv_mode in ("bf16", "q4_quarot"):
            c_w_false = BatchQSAKVCache(
                2, 64, 2, 64, 16, compress_ratio=4, dtype=mx.bfloat16, kv_mode=kv_mode,
                group_size=64, bf16_window=False, sparse_pool=pool,
            )
            c_w_true = BatchQSAKVCache(
                2, 64, 2, 64, 16, compress_ratio=4, dtype=mx.bfloat16, kv_mode=kv_mode,
                group_size=64, bf16_window=False, sparse_pool=pool,
            )
            k_val = (mx.random.normal((4, 2, 64)) * 0.2).astype(mx.bfloat16)
            v_val = (mx.random.normal((4, 2, 64)) * 0.2).astype(mx.bfloat16)

            # Fail-closed check: cold unmapped `_write_kv(..., already_mapped=True)` hits unmapped fault.
            with pytest.raises(AssertionError, match="UNMAPPED"):
                c_w_true._write_kv(c_w_true.k_buf, (0, slice(0, 4)), k_val, already_mapped=True)

            # Warm mapped `_write_kv(..., already_mapped=True)`: 0 mapping locks & 0.0 ULP parity!
            assert c_w_true._sparse is not None
            c_w_true._sparse.ensure_mapped((0,), (0,), 4)
            c_w_false._write_kv(c_w_false.k_buf, (0, slice(0, 4)), k_val, already_mapped=False)
            c_w_false._write_kv(c_w_false.v_buf, (0, slice(0, 4)), v_val, already_mapped=False)
            lock_spy.reset()
            c_w_true._write_kv(c_w_true.k_buf, (0, slice(0, 4)), k_val, already_mapped=True)
            c_w_true._write_kv(c_w_true.v_buf, (0, slice(0, 4)), v_val, already_mapped=True)
            assert lock_spy.mapping_acquire_count == 0
            c_w_false.offsets[0] = 4
            c_w_true.offsets[0] = 4
            kf, vf = c_w_false.dequantize_slot_kv((0,), 4)
            kt, vt = c_w_true.dequantize_slot_kv((0,), 4)
            _assert_zero_ulp(kf, kt)
            _assert_zero_ulp(vf, vt)
            c_w_false.close()
            c_w_true.close()

        assert pool.allocated_phys_pages == 0


def test_sparse_ensure_mapped_strict_bool_nonint_rejection_and_np_integer_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject `bool`/`float`/non-int upfront with `TypeError` (0 leaks) and accept scalar `np.int32(1)`."""
    pool, _, _ = _make_pool(max_phys_pages=128, page_size_bytes=4096)
    with pool:
        # 1. `_SparseQuantizedStorage.ensure_mapped` (`kv_quant.py`)
        st_q = _SparseQuantizedStorage(
            pool, capacity=32, batch=2, heads=1, words=16, groups=1, dtype=mx.bfloat16
        )
        # Arm OOM on plane 1 (`s`) to prove invalid bool/float fails BEFORE plane 0 maps anything!
        orig_p1 = st_q.planes[1].ensure_mapped_batch_for_write
        monkeypatch.setattr(
            st_q.planes[1],
            "ensure_mapped_batch_for_write",
            lambda *a, **kw: (_ for _ in ()).throw(MemoryError("plane 1 OOM")),
        )
        bad_cases: list[tuple[Any, Any, Any]] = [
            ([0], [0], True),
            ([0], [0], False),
            ([0], [0], np.bool_(True)),
            ([0], [0], [True]),
            ([0], [0], [np.bool_(False)]),
            ([0], [0], 1.5),
            ([0], [0], [1.5]),
            ([0], [0], "1"),
            ([True], [0], 1),
            ([0.0], [0], 1),
            ([0], [True], 1),
            ([0], [0.5], 1),
        ]
        for s_arg, p_arg, sp_arg in bad_cases:
            with pytest.raises(TypeError):
                st_q.ensure_mapped(s_arg, p_arg, sp_arg)
            assert pool.allocated_phys_pages == 0

        # Restore plane 1 and verify scalar `np.int32(1)` + `np.integer` sequences work cleanly!
        monkeypatch.setattr(st_q.planes[1], "ensure_mapped_batch_for_write", orig_p1)
        st_q.ensure_mapped([0], [0], np.int32(1))  # type: ignore[arg-type]
        assert pool.allocated_phys_pages == 6
        st_q.ensure_mapped([np.int32(0)], [np.int64(1)], [np.int32(2)])  # type: ignore[list-item]
        assert pool.allocated_phys_pages == 6
        st_q.close()
        assert pool.allocated_phys_pages == 0

        # 2. `_SparseQSAKVStorage.ensure_mapped` & `ensure_qwen4_sparse_pages` (`qsa.py`)
        c_qsa = BatchQSAKVCache(
            2, 64, 2, 64, 16, compress_ratio=4, dtype=mx.bfloat16, kv_mode="q4_quarot",
            group_size=64, bf16_window=False, sparse_pool=pool,
        )
        assert c_qsa._sparse is not None
        orig_qsa_p1 = c_qsa._sparse.planes[1].ensure_mapped_batch_for_write
        monkeypatch.setattr(
            c_qsa._sparse.planes[1],
            "ensure_mapped_batch_for_write",
            lambda *a, **kw: (_ for _ in ()).throw(MemoryError("plane 1 OOM")),
        )
        for s_arg, p_arg, sp_arg in bad_cases:
            with pytest.raises(TypeError):
                c_qsa._sparse.ensure_mapped(s_arg, p_arg, sp_arg)
            assert pool.allocated_phys_pages == 0
            with pytest.raises(TypeError):
                ensure_qwen4_sparse_pages(c_qsa, s_arg, p_arg, sp_arg)
            assert pool.allocated_phys_pages == 0

        # Restore plane 1 and verify scalar `np.int32(1)` + `np.integer` sequences work cleanly!
        monkeypatch.setattr(c_qsa._sparse.planes[1], "ensure_mapped_batch_for_write", orig_qsa_p1)
        assert c_qsa._sparse.ensure_mapped([0], [0], np.int32(1)) == 3  # type: ignore[arg-type]
        assert pool.allocated_phys_pages == 6
        assert ensure_qwen4_sparse_pages(
            c_qsa, [np.int32(0)], [np.int64(1)], np.int32(1)  # type: ignore[list-item,arg-type]
        ) == 0
        assert c_qsa._sparse.ensure_mapped(
            [np.int32(0)], [np.int64(2)], [np.int32(2)]  # type: ignore[list-item]
        ) == 0
        c_qsa.close()
        assert pool.allocated_phys_pages == 0
