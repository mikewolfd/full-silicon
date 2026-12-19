"""Pure-CPU mock tests for bounded chunked sparse KV teardown (`fs-oaht` Part B).

Verifies that `SparseKvPagePool.close()`, `SparseKvSlotBuffer.close()`, and
`SparseKvPagePool.drain_slot_buffers_for_close()` drain aliased mapped pages,
deferred pages, and cross-thread retired buffers in bounded synchronized batches
before calling `destroy_ctx`, preventing Apple10 Base M5 GPU command-buffer
watchdog timeouts while keeping small/empty cache teardown overhead minimal.

Runs MLX-free and GPU-free (safe for Linux CI and `--profile cpu --pausable`).
"""

from __future__ import annotations

from collections.abc import Sequence
import sys
import threading
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from fast_shared.sparse_kv import (
    DEFAULT_CLOSE_UNMAP_CHUNK_PAGES,
    DEFAULT_SLAB_PAGES,
    SPARSE_PAGE_SIZE_BYTES,
    SparseKvPagePool,
    SparseKvSlotBuffer,
    SparsePrefixPagesChunk,
)


class _DummyArray:
    def __init__(self, buf_id: int, shape: tuple[int, ...]) -> None:
        self.buf_id = buf_id
        self.shape = shape
        self.dtype = np.uint16


class _InstrumentedCloseMockBackend:
    """Mock Metal 4 placement-sparse backend enforcing strict bounded unmap/sync teardown."""

    def __init__(self, *, page_size_bytes: int = SPARSE_PAGE_SIZE_BYTES) -> None:
        self._page_size_bytes = int(page_size_bytes)
        self._next_ctx = 1
        self._ctxs: dict[int, dict[str, Any]] = {}
        self.events: list[tuple[Any, ...]] = []
        self.sync_calls: int = 0
        self.unmap_batch_sizes: list[int] = []
        self.unmap_vpage_lists: list[list[int]] = []
        self.mapped_at_destroy: dict[int, int] = {}
        self.slabs_at_destroy: dict[int, int] = {}
        self.fail_unmap_on_call: int | None = None
        self._unmap_counter: int = 0
        self._cur_fence_unmapped: int = 0
        self.fence_batch_totals: list[int] = []
        self.sweep_return_value: int = 0
        self.zero_pages_calls: int = 0

    def create_ctx(self, max_phys_pages: int, slab_pages: int = DEFAULT_SLAB_PAGES) -> int:
        cid = self._next_ctx
        self._next_ctx += 1
        sp = max(1, min(int(slab_pages), max(1, int(max_phys_pages))))
        self._ctxs[cid] = {
            "max_phys_pages": int(max_phys_pages),
            "slab_pages": sp,
            "allocated_slabs": set(),
            "vbufs": {},
            "next_buf": 0,
            "destroyed": False,
            "destroyed_mode": None,
        }
        return cid

    def destroy_ctx(self, ctx_ptr: int) -> None:
        c = self._ctxs[ctx_ptr]
        self.mapped_at_destroy[ctx_ptr] = sum(len(vb["v2p"]) for vb in c["vbufs"].values())
        self.slabs_at_destroy[ctx_ptr] = len(c["allocated_slabs"])
        c["destroyed"] = True
        c["destroyed_mode"] = "sync"
        c["allocated_slabs"].clear()
        self.events.append(("destroy_ctx", int(ctx_ptr), self.mapped_at_destroy[ctx_ptr]))

    def destroy_ctx_nosync(self, ctx_ptr: int) -> None:
        c = self._ctxs[ctx_ptr]
        self.mapped_at_destroy[ctx_ptr] = sum(len(vb["v2p"]) for vb in c["vbufs"].values())
        self.slabs_at_destroy[ctx_ptr] = len(c["allocated_slabs"])
        c["destroyed"] = True
        c["destroyed_mode"] = "nosync"
        c["allocated_slabs"].clear()
        self.events.append(("destroy_ctx_nosync", int(ctx_ptr), self.mapped_at_destroy[ctx_ptr]))

    def supports_placement_sparse(self, ctx_ptr: int) -> bool:
        return True

    def same_as_default_device(self, ctx_ptr: int) -> bool:
        return True

    def page_size_bytes(self, ctx_ptr: int) -> int:
        return self._page_size_bytes

    def allocated_slab_count(self, ctx_ptr: int) -> int:
        return len(self._ctxs[ctx_ptr]["allocated_slabs"])

    def heap_size_bytes(self, ctx_ptr: int) -> int:
        c = self._ctxs[ctx_ptr]
        sp = c["slab_pages"]
        total_pages = sum(min(sp, max(0, c["max_phys_pages"] - s * sp)) for s in c["allocated_slabs"])
        return total_pages * self._page_size_bytes

    def release_slab(self, ctx_ptr: int, slab_id: int, sync_reclaim: bool) -> None:
        self._ctxs[ctx_ptr]["allocated_slabs"].discard(int(slab_id))
        self.events.append(("release_slab", int(slab_id), bool(sync_reclaim)))

    def sweep_reclaims(self, ctx_ptr: int, sync_wait: bool) -> int:
        self.events.append(("sweep_reclaims", bool(sync_wait)))
        return int(self.sweep_return_value)

    def synchronize_gpu(self) -> None:
        self.sync_calls += 1
        self.events.append(("synchronize_gpu",))

    def alloc_virtual_buffer(self, ctx_ptr: int, n_pages: int) -> tuple[int, int, int]:
        c = self._ctxs[ctx_ptr]
        bid = c["next_buf"]
        c["next_buf"] += 1
        c["vbufs"][bid] = {"n_pages": int(n_pages), "v2p": {}}
        return bid, 0, 0x200000 + bid * 0x1000

    def release_virtual_buffer(self, ctx_ptr: int, buf_id: int) -> None:
        self._ctxs[ctx_ptr]["vbufs"].pop(int(buf_id), None)
        self.events.append(("release_virtual_buffer", int(buf_id)))

    def map_pages(
        self, ctx_ptr: int, buf_id: int, vp: Sequence[int], pp: Sequence[int], sync_mode: int
    ) -> None:
        c = self._ctxs[ctx_ptr]
        vb = c["vbufs"][int(buf_id)]
        sp = c["slab_pages"]
        for v, p in zip(vp, pp):
            c["allocated_slabs"].add(int(p) // sp)
            vb["v2p"][int(v)] = int(p)
        self.events.append(("map_pages", int(buf_id), len(vp), int(sync_mode)))

    def commit_map_fence(self, ctx_ptr: int) -> None:
        if self._cur_fence_unmapped > 0:
            self.fence_batch_totals.append(self._cur_fence_unmapped)
            self._cur_fence_unmapped = 0
        self.events.append(("commit_map_fence",))

    def begin_unmap_fence(self, ctx_ptr: int) -> None:
        self._cur_fence_unmapped = 0
        self.events.append(("begin_unmap_fence",))

    def unmap_pages(self, ctx_ptr: int, buf_id: int, vp: Sequence[int], sync_mode: int) -> None:
        self._unmap_counter += 1
        if self.fail_unmap_on_call is not None and self._unmap_counter == self.fail_unmap_on_call:
            raise RuntimeError(f"Injected unmap failure #{self._unmap_counter}")
        vb = self._ctxs[ctx_ptr]["vbufs"][int(buf_id)]
        for v in vp:
            vb["v2p"].pop(int(v), None)
        self.unmap_batch_sizes.append(len(vp))
        self.unmap_vpage_lists.append([int(v) for v in vp])
        self._cur_fence_unmapped += len(vp)
        if sync_mode != 2:
            self.fence_batch_totals.append(self._cur_fence_unmapped)
            self._cur_fence_unmapped = 0
        self.events.append(("unmap_pages", int(buf_id), len(vp), int(sync_mode)))

    def wrap_sparse_buffer(
        self, ctx_ptr: int, buf_id: int, shape: Sequence[int], dtype_name: str
    ) -> _DummyArray:
        return _DummyArray(int(buf_id), tuple(int(d) for d in shape))

    def alias_fence(self, ctx_ptr: int, a: Any, b: Any) -> tuple[Any, Any]:
        return a, b

    def alias_fence_eager(self, ctx_ptr: int) -> None:
        pass

    def zero_pages(
        self,
        k_dst: Any,
        v_dst: Any,
        vpages: Sequence[int],
        page_size_bytes: int,
        *,
        single_buffer: bool = False,
    ) -> tuple[Any, Any]:
        self.zero_pages_calls += 1
        self.events.append(("zero_pages", len(vpages)))
        return k_dst, v_dst


def test_close_unmap_chunk_pages_default_and_validation() -> None:
    assert DEFAULT_CLOSE_UNMAP_CHUNK_PAGES == 4096
    backend = _InstrumentedCloseMockBackend()
    for bad in (0, -1, True, False, 1.5, "64"):
        with pytest.raises((ValueError, TypeError)):
            SparseKvPagePool(
                max_phys_pages=64,
                close_unmap_chunk_pages=bad,  # type: ignore[arg-type]
                backend=backend,
            )
    with SparseKvPagePool(max_phys_pages=64, close_unmap_chunk_pages=32, backend=backend) as pool:
        assert pool.close_unmap_chunk_pages == 32


def test_direct_pool_close_drains_aliased_16_slots_8_layers_in_bounded_synced_chunks() -> None:
    """Direct `pool.close()` with 16 aliased slots x 8 layers drains in bounded synced chunks before `destroy_ctx`."""
    backend = _InstrumentedCloseMockBackend()
    chunk_limit = 32
    # 8 layers x 16 slots x 8 pages/slot (64 tokens @ 8 toks/page) x 2 (K+V) = 2048 virtual mappings!
    # All 16 slots share the same 8 K + 8 V physical pages per layer (refcount = 16 -> 128 total phys pages).
    pool = SparseKvPagePool(
        max_phys_pages=512,
        slab_pages=32,
        keep_warm_slabs=0,
        close_unmap_chunk_pages=chunk_limit,
        backend=backend,
    )
    ctx_id = pool._ctx
    layers = [SparseKvSlotBuffer(pool, b_slots=16, cap=64, n_kv=4, head_dim=256) for _ in range(8)]
    for sb in layers:
        sb.ensure_mapped_for_write(0, 0, 64)
        for sid in range(1, 16):
            sb.alias_prefix_from_slot(0, sid, 64, deferred_fence=True)
    pool.commit_map_fence()
    assert pool.allocated_phys_pages == 8 * 16  # 128 unique physical pages
    assert pool.allocated_slab_count == 4

    # Reset instrumentation right before `pool.close()` directly while all 8 layers remain open!
    backend.events.clear()
    backend.unmap_batch_sizes.clear()
    backend.fence_batch_totals.clear()
    backend.sync_calls = 0

    pool.close()

    assert pool.closed is True
    assert pool.close_drain_ok is True
    assert pool.close_drain_error is None
    assert pool.close_pending_reclaims_remaining == 0
    assert pool.close_sync_calls >= len(backend.fence_batch_totals)
    assert pool.allocated_phys_pages == 0
    assert pool.free_phys_pages == 512
    assert pool.deferred_phys_pages == 0
    assert pool.allocated_slab_count == 0
    # At destroy_ctx time, ZERO virtual mappings and ZERO materialized slabs remained!
    assert backend.mapped_at_destroy[ctx_id] == 0
    assert backend.slabs_at_destroy[ctx_id] == 0
    # Every single unmap batch respected `chunk_limit` (2048 virtual pages / 32 = 64 synced batches)!
    assert sum(backend.fence_batch_totals) == 8 * 16 * 8 * 2
    assert max(backend.fence_batch_totals) <= chunk_limit
    assert len(backend.fence_batch_totals) == (8 * 16 * 8 * 2) // chunk_limit
    assert backend.sync_calls >= len(backend.fence_batch_totals)
    # Every commit_map_fence during teardown is followed by synchronize_gpu before the next begin_unmap_fence,
    # and all unmaps/syncs precede destroy_ctx.
    destroy_idx = next(i for i, ev in enumerate(backend.events) if ev[0] == "destroy_ctx")
    last_unmap_idx = max(i for i, ev in enumerate(backend.events) if ev[0] == "unmap_pages")
    last_sync_idx = max(i for i, ev in enumerate(backend.events) if ev[0] == "synchronize_gpu")
    assert last_unmap_idx < last_sync_idx < destroy_idx

    # Open slot buffers still fail closed with `SparseKvPagePool is closed` without premature `_closed = True`.
    for sb in layers:
        with pytest.raises(RuntimeError, match="SparseKvPagePool is closed"):
            sb.reset_slots([0])
        sb.close()
        assert sb._closed is True
        assert sb.physical_mapped_bytes(deduplicate_aliases=True) == 0
        assert sb.physical_mapped_bytes(deduplicate_aliases=False) == 0
        for sid in range(sb.b_slots):
            assert sb.slot_mapped_pages(sid) == (0, 0)


def test_pool_close_drains_deferred_and_cross_thread_retired_in_bounded_chunks() -> None:
    """`pool.close()` drains both deferred pages and cross-thread retired buffers in bounded chunks."""
    backend = _InstrumentedCloseMockBackend()
    chunk_limit = 8
    pool = SparseKvPagePool(
        max_phys_pages=128,
        slab_pages=16,
        keep_warm_slabs=0,
        deferred_unmap_low_watermark=0,
        close_unmap_chunk_pages=chunk_limit,
        backend=backend,
    )
    ctx_id = pool._ctx
    sb_def = SparseKvSlotBuffer(pool, b_slots=4, cap=64, n_kv=4, head_dim=256)
    sb_ret = SparseKvSlotBuffer(pool, b_slots=2, cap=64, n_kv=4, head_dim=256)
    # Map 32 tokens = 4 K + 4 V = 8 pages per slot -> 32 deferred pages on sb_def.
    for sid in range(4):
        sb_def.ensure_mapped_for_write(sid, 0, 32)
    sb_def.reset_slots([0, 1, 2, 3])
    assert pool.deferred_phys_pages == 32
    # Retain an un-released PrefixTree chunk before off-thread retire so retired stays queued until close().
    extra_pages = pool.alloc_pages(2)
    chunk = SparsePrefixPagesChunk(pool, n_tokens=8, layer_pages={0: ((extra_pages[0],), (extra_pages[1],))})
    # Map 16 pages on sb_ret and close it off-thread -> 16 retired virtual pages.
    sb_ret.ensure_mapped_for_write(0, 0, 32)
    sb_ret.ensure_mapped_for_write(1, 0, 32)
    t = threading.Thread(target=sb_ret.close)
    t.start()
    t.join(timeout=5.0)
    assert pool.pending_cross_thread_retirements == 1
    assert pool.allocated_phys_pages == 32 + 16 + 2

    backend.events.clear()
    backend.fence_batch_totals.clear()
    backend.sync_calls = 0

    pool.close()

    assert pool.closed is True
    assert pool.allocated_phys_pages == 0
    assert pool.deferred_phys_pages == 0
    assert pool.pending_cross_thread_retirements == 0
    assert pool.deferred_unmap_reclaims_total == 32
    assert backend.mapped_at_destroy[ctx_id] == 0
    assert max(backend.fence_batch_totals) <= chunk_limit
    assert sum(backend.fence_batch_totals) == 32 + 16
    assert backend.sync_calls >= (32 + 16) // chunk_limit

    # Releasing chunk & closing sb_def post-close are safe idempotent no-ops.
    assert chunk.release() == 0
    sb_def.close()


def test_slot_buffer_and_drain_helper_chunk_large_teardown_and_pack_small_teardown() -> None:
    """Large `sb.close()` chunks by `close_unmap_chunk_pages`; small multi-layer drain packs into 1 batch."""
    backend = _InstrumentedCloseMockBackend()

    # 1. Large single-buffer `sb.close()` splits 64 virtual pages across 4 bounded chunks of 16.
    with SparseKvPagePool(
        max_phys_pages=128, slab_pages=16, keep_warm_slabs=0, close_unmap_chunk_pages=16, backend=backend
    ) as pool:
        sb = SparseKvSlotBuffer(pool, b_slots=8, cap=32, n_kv=4, head_dim=256)
        for sid in range(8):
            sb.ensure_mapped_for_write(sid, 0, 32)  # 4 K + 4 V = 8 pages/slot -> 64 virtual pages
        backend.events.clear()
        backend.fence_batch_totals.clear()
        backend.sync_calls = 0

        sb.close()

        assert pool.allocated_phys_pages == 0
        assert pool.allocated_slab_count == 0
        assert backend.fence_batch_totals == [16, 16, 16, 16]
        assert backend.sync_calls == 4

    # 2. Small 8-layer cache (`128` virtual pages total <= `4096`) packs into ONE single fence batch!
    backend2 = _InstrumentedCloseMockBackend()
    pool2 = SparseKvPagePool(
        max_phys_pages=256, slab_pages=64, keep_warm_slabs=0, close_unmap_chunk_pages=4096, backend=backend2
    )
    layers2 = [SparseKvSlotBuffer(pool2, b_slots=2, cap=64, n_kv=4, head_dim=256) for _ in range(8)]
    for sb in layers2:
        sb.ensure_mapped_for_write(0, 0, 32)  # 4 K + 4 V = 8 pages
        sb.ensure_mapped_for_write(1, 0, 32)  # 4 K + 4 V = 8 pages -> 16/layer x 8 = 128 total
    backend2.events.clear()
    backend2.fence_batch_totals.clear()
    backend2.sync_calls = 0

    freed = pool2.drain_slot_buffers_for_close(layers2, sync_final=True)
    assert freed == 128
    assert pool2.allocated_phys_pages == 0
    assert backend2.fence_batch_totals == [128]
    assert backend2.sync_calls == 1
    for sb in layers2:
        sb.close()
    # Now pool2 has 0 mapped pages -> pool2.close() emits ZERO extra unmaps/fences/syncs!
    backend2.events.clear()
    backend2.sync_calls = 0
    pool2.close()
    assert backend2.sync_calls == 0
    assert [ev[0] for ev in backend2.events] == ["destroy_ctx"]


def test_empty_pool_and_fault_and_off_thread_pool_close() -> None:
    """Empty close emits zero fences/syncs; mid-drain fault & off-thread close still finish cleanly."""
    # 1. Empty pool close: zero fences, zero unmaps, zero syncs.
    b_empty = _InstrumentedCloseMockBackend()
    p_empty = SparseKvPagePool(max_phys_pages=32, backend=b_empty)
    b_empty.events.clear()
    p_empty.close()
    assert p_empty.closed is True
    assert p_empty.allocated_phys_pages == 0
    assert b_empty.sync_calls == 0
    assert [ev[0] for ev in b_empty.events] == ["destroy_ctx"]

    # 2. Injected unmap failure mid-drain still closes pool, zeroes allocated_phys_pages, and destroys ctx.
    b_fault = _InstrumentedCloseMockBackend()
    p_fault = SparseKvPagePool(max_phys_pages=64, close_unmap_chunk_pages=4, backend=b_fault)
    ctx_f = p_fault._ctx
    sb_f = SparseKvSlotBuffer(p_fault, b_slots=2, cap=32, n_kv=4, head_dim=256)
    sb_f.ensure_mapped_for_write(0, 0, 32)
    sb_f.ensure_mapped_for_write(1, 0, 32)
    b_fault.fail_unmap_on_call = 2
    p_fault.close()
    assert p_fault.closed is True
    assert p_fault.close_drain_ok is False
    assert p_fault.close_drain_error is not None and 'Injected unmap failure' in p_fault.close_drain_error
    assert p_fault.allocated_phys_pages == 0
    assert b_fault._ctxs[ctx_f]["destroyed"] is True
    assert b_fault._ctxs[ctx_f]["destroyed_mode"] == "nosync"
    # Second close is idempotent.
    p_fault.close()
    sb_f.close()

    # 3. Off-thread pool close never emits GPU fences/syncs and uses destroy_ctx_nosync.
    b_off = _InstrumentedCloseMockBackend()
    p_off = SparseKvPagePool(max_phys_pages=64, close_unmap_chunk_pages=4, backend=b_off)
    ctx_o = p_off._ctx
    sb_o = SparseKvSlotBuffer(p_off, b_slots=2, cap=32, n_kv=4, head_dim=256)
    sb_o.ensure_mapped_for_write(0, 0, 32)
    b_off.events.clear()
    b_off.sync_calls = 0

    t = threading.Thread(target=p_off.close)
    t.start()
    t.join(timeout=5.0)
    assert p_off.closed is True
    assert p_off.allocated_phys_pages == 0
    assert b_off.sync_calls == 0
    assert p_off.close_drain_ok is None
    assert b_off._ctxs[ctx_o]["destroyed_mode"] == "nosync"
    assert [ev[0] for ev in b_off.events] == ["destroy_ctx_nosync"]
    sb_o.close()


def test_sequential_slot_close_bounds_cumulative_deferred_and_mixed_syncs() -> None:
    """Sequential `sb.close()` with deferred pages <= chunk never exceeds cumulative chunk_limit without GPU sync."""
    # Eight layers with 12 deferred pages each require six waits at a limit of 16.
    backend = _InstrumentedCloseMockBackend()
    chunk_limit = 16
    pool = SparseKvPagePool(
        max_phys_pages=256,
        slab_pages=32,
        keep_warm_slabs=0,
        deferred_unmap_low_watermark=0,
        close_unmap_chunk_pages=chunk_limit,
        backend=backend,
    )
    layers = [SparseKvSlotBuffer(pool, b_slots=2, cap=64, n_kv=4, head_dim=256) for _ in range(8)]
    for sb in layers:
        # 48 tokens = 6 K + 6 V = 12 pages per layer (< chunk_limit=16).
        sb.ensure_mapped_for_write(0, 0, 48)
        sb.reset_slots([0])
    assert pool.deferred_phys_pages == 8 * 12

    backend.events.clear()
    backend.fence_batch_totals.clear()
    backend.sync_calls = 0

    for sb in layers:
        sb.close()

    # Check cumulative unsynced pages between sync_gpu calls NEVER exceeded chunk_limit=16!
    cur_unsynced = 0
    max_unsynced = 0
    for ev in backend.events:
        if ev[0] == "unmap_pages":
            cur_unsynced += ev[2]
            max_unsynced = max(max_unsynced, cur_unsynced)
        elif ev[0] == "synchronize_gpu":
            cur_unsynced = 0
    assert sum(backend.fence_batch_totals) == 96
    assert max(backend.fence_batch_totals) <= chunk_limit
    assert max_unsynced <= chunk_limit
    assert backend.sync_calls == 96 // chunk_limit
    assert pool.allocated_phys_pages == 0

    # Mixed single buffer: 12 deferred + 12 active pages (24 total > chunk_limit=16) MUST sync before >16.
    backend.events.clear()
    backend.fence_batch_totals.clear()
    backend.sync_calls = 0
    sb_mix = SparseKvSlotBuffer(pool, b_slots=2, cap=64, n_kv=4, head_dim=256)
    sb_mix.ensure_mapped_for_write(0, 0, 48)  # 12 pages -> deferred
    sb_mix.ensure_mapped_for_write(1, 0, 48)  # 12 pages -> active
    sb_mix.reset_slots([0])
    backend.events.clear()
    backend.fence_batch_totals.clear()
    backend.sync_calls = 0

    sb_mix.close()
    cur_unsynced = 0
    max_unsynced = 0
    for ev in backend.events:
        if ev[0] == "unmap_pages":
            cur_unsynced += ev[2]
            max_unsynced = max(max_unsynced, cur_unsynced)
        elif ev[0] == "synchronize_gpu":
            cur_unsynced = 0
    assert sum(backend.fence_batch_totals) == 24
    assert max_unsynced <= chunk_limit
    assert backend.sync_calls >= 1

    pool.close()
    assert pool.close_drain_ok is True
    assert pool.close_pending_reclaims_remaining == 0


def test_chunk_limit_one_splits_k_and_v() -> None:
    b1 = _InstrumentedCloseMockBackend()
    p1 = SparseKvPagePool(max_phys_pages=32, close_unmap_chunk_pages=1, backend=b1)
    sb1 = SparseKvSlotBuffer(p1, b_slots=1, cap=16, n_kv=4, head_dim=256)
    sb1.ensure_mapped_for_write(0, 0, 16)  # 2 K + 2 V = 4 virtual pages
    b1.events.clear()
    b1.fence_batch_totals.clear()
    b1.sync_calls = 0
    sb1.close()
    assert b1.fence_batch_totals == [1, 1, 1, 1]
    assert b1.sync_calls == 4
    p1.close()
    assert p1.close_drain_ok is True


def test_slot_close_flushes_pending_zeros_on_sibling_buffer() -> None:
    b2 = _InstrumentedCloseMockBackend()
    p2 = SparseKvPagePool(max_phys_pages=64, close_unmap_chunk_pages=16, backend=b2)
    sb_a = SparseKvSlotBuffer(p2, b_slots=1, cap=16, n_kv=4, head_dim=256)
    sb_b = SparseKvSlotBuffer(p2, b_slots=1, cap=16, n_kv=4, head_dim=256)
    sb_a.ensure_mapped_for_write(0, 0, 16)
    sb_b.ensure_mapped_for_write(0, 0, 16, deferred_fence=True)
    assert p2._has_uncommitted_fence is True
    assert len(p2._pending_zero_pages) > 0
    b2.zero_pages_calls = 0
    sb_a.close()
    assert p2._has_uncommitted_fence is False
    assert len(p2._pending_zero_pages) == 0
    assert b2.zero_pages_calls >= 1
    sb_b.close()
    p2.close()
    assert p2.close_drain_ok is True


def test_retired_close_sweeps_each_chunk() -> None:
    b3 = _InstrumentedCloseMockBackend()
    p3 = SparseKvPagePool(max_phys_pages=64, close_unmap_chunk_pages=4, backend=b3)
    sb_r = SparseKvSlotBuffer(p3, b_slots=2, cap=32, n_kv=4, head_dim=256)
    sb_r.ensure_mapped_for_write(0, 0, 32)  # 8 pages
    sb_r.ensure_mapped_for_write(1, 0, 32)  # 8 pages -> 16 retired pages = 4 chunks of 4
    t = threading.Thread(target=sb_r.close)
    t.start()
    t.join(timeout=5.0)
    b3.events.clear()
    p3.close()
    sweep_sync_count = sum(1 for ev in b3.events if ev == ("sweep_reclaims", True))
    assert sweep_sync_count >= 4
    previous = 0
    for idx, event in enumerate(b3.events):
        if event == ("begin_unmap_fence",):
            if previous:
                assert ("sweep_reclaims", True) in b3.events[previous:idx]
            previous = idx + 1
    assert p3.close_drain_ok is True


def test_close_reports_pending_slab_reclaims() -> None:
    b4 = _InstrumentedCloseMockBackend()
    p4 = SparseKvPagePool(max_phys_pages=32, close_unmap_chunk_pages=8, backend=b4)
    sb4 = SparseKvSlotBuffer(p4, b_slots=1, cap=16, n_kv=4, head_dim=256)
    sb4.ensure_mapped_for_write(0, 0, 16)
    b4.sweep_return_value = 2
    p4.close()
    assert p4.closed is True
    assert p4.close_drain_ok is False
    assert p4.close_pending_reclaims_remaining == 2
    assert p4.close_drain_error is not None and "pending slab reclaims" in p4.close_drain_error
    sb4.close()


def test_deferred_reclaim_unmaps_in_ascending_vpage_order_for_nsrange_coalescing() -> None:
    """Deferred page reclamation passes ascending virtual page indices for Metal 4 NSRange coalescing."""
    backend = _InstrumentedCloseMockBackend()
    pool = SparseKvPagePool(
        max_phys_pages=128,
        slab_pages=32,
        keep_warm_slabs=0,
        deferred_unmap_low_watermark=0,
        close_unmap_chunk_pages=16,
        backend=backend,
    )
    sb = SparseKvSlotBuffer(pool, b_slots=2, cap=64, n_kv=4, head_dim=256)
    sb.ensure_mapped_for_write(0, 0, 64)  # 8 K + 8 V = 16 deferred pages (fast path <= 16)
    sb.reset_slots([0])
    backend.unmap_vpage_lists.clear()
    pool.reclaim_deferred_pages()
    assert backend.unmap_vpage_lists
    for vps in backend.unmap_vpage_lists:
        assert vps == sorted(vps), f"Fast-path deferred unmap not ascending: {vps}"

    # Chunked path (> chunk_limit=16): 2 slots x 64 tokens = 32 deferred pages.
    sb.ensure_mapped_for_write(0, 0, 64)
    sb.ensure_mapped_for_write(1, 0, 64)
    sb.reset_slots([0, 1])
    backend.unmap_vpage_lists.clear()
    pool.reclaim_deferred_pages()
    assert backend.unmap_vpage_lists
    for vps in backend.unmap_vpage_lists:
        assert vps == sorted(vps), f"Chunked deferred unmap not ascending: {vps}"
    sb.close()
    pool.close()
    assert pool.close_drain_ok is True


def test_native_sync_failure_cannot_certify_close(monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed MLX wait must survive close's cleanup and idempotent retry."""
    backend = _InstrumentedCloseMockBackend()
    pool = SparseKvPagePool(max_phys_pages=32, backend=backend)
    slot = SparseKvSlotBuffer(pool, b_slots=1, cap=16, n_kv=4, head_dim=256)
    slot.ensure_mapped_for_write(0, 0, 16)
    ctx = pool._ctx

    def fail_sync(stream: object) -> None:
        raise RuntimeError("injected GPU wait failure")

    mlx = ModuleType("mlx")
    core = ModuleType("mlx.core")
    monkeypatch.setattr(mlx, "core", core, raising=False)
    monkeypatch.setattr(core, "gpu", object(), raising=False)
    monkeypatch.setattr(core, "metal", type("Metal", (), {"is_available": staticmethod(lambda: True)}), raising=False)
    monkeypatch.setattr(core, "default_stream", lambda device: device, raising=False)
    monkeypatch.setattr(core, "synchronize", fail_sync, raising=False)
    monkeypatch.setitem(sys.modules, "mlx", mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", core)
    monkeypatch.setattr(backend, "synchronize_gpu", None)
    monkeypatch.setattr(pool, "_is_native_backend", True)
    pool.close()
    pool.close()
    assert pool.close_drain_ok is False
    assert pool.close_drain_error == "RuntimeError: injected GPU wait failure"
    assert backend._ctxs[ctx]["destroyed_mode"] == "nosync"
    slot.close()
