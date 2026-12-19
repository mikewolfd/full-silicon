"""Pure-CPU unit tests for SparseKvCore v2 Part A (`fs-9ugg`).

Covers:
  1. O(1) per-slot writable-window tracking (`_slot_writable_page_lo`, `_slot_mapped_page_hi`)
     and every invalidation path (CoW, export, cross-slot alias, unattributed alias,
     cross-buffer alias, direct/cross-thread `retain_pages`, gap writes, bounds/length errors,
     mid-batch failure/rollback, reset, deferred unmap, slot close, pool close).
  2. Optional multi-layer hoisted check (`SparseKvLayerGroup`): zero-lock/zero-dispatch hit
     path, asymmetric intersection, direct per-layer mutation invalidation, mid-batch failure,
     heterogeneous fallback, and batched fence skipping on reset/reclaim.
  3. Watermark-gated deferred unmap reclamation (vAttention-style): above/at/below watermark,
     immediate unmap of `refcount > 1` (including asymmetric K/V refcounts), logical exclusion
     from export/alias, reactivation reuse, protected reactivation under pressure, rollback on
     failed reactivation, partial shrink, alloc pressure reclamation (including open deferred
     fence), `trim_empty_slabs` (sync/async/`keep_warm_slabs`/`reclaim_deferred=False`), and
     same-thread / cross-thread `close()`.
  4. Hygiene & validation: `FAST_SILICON_SPARSE_KV_CACHE_DIR` docstring fix,
     `SPARSE_SCATTER_MSL_SOURCE` export, and `skv_unmap_pages(sync_mode=0)` / Python
     `SparseKvPagePool.unmap_pages` validation before emitting `begin_unmap_fence`.
  5. Deterministic 8L B=16 decode host-check invariant (zero `RLock` acquisitions and zero
     `page_refcount()` calls on all `7/8` hit steps; no flaky timing assertions).

Runs MLX-free and GPU-free (safe for Linux x86_64/ARM64 CI and `--profile cpu --pausable`).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import threading
from typing import Any

import numpy as np
import pytest

import fast_shared.sparse_kv as skv
from fast_shared.sparse_kv import (
    DEFAULT_SLAB_PAGES,
    SPARSE_PAGE_SIZE_BYTES,
    SPARSE_SCATTER_MSL_SOURCE,
    SparseKvLayerGroup,
    SparseKvPagePool,
    SparseKvSlotBuffer,
)


class _CountingRLock:
    """Drop-in `threading.RLock` proxy counting lock acquisitions for deterministic fast-path tests."""

    def __init__(self) -> None:
        self._inner = threading.RLock()
        self.acquires = 0

    def __enter__(self) -> bool:
        self.acquires += 1
        return self._inner.__enter__()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._inner.__exit__(exc_type, exc, tb)


class _MockSparseArray:
    def __init__(self, backend: _MockSparseBackend, ctx: int, buf_id: int, shape: tuple[int, ...]) -> None:
        self.backend = backend
        self.ctx = ctx
        self.buf_id = buf_id
        self.shape = tuple(shape)
        self.dtype = np.uint16


class _MockSparseBackend:
    """Deterministic pure-CPU placement-sparse backend with fault-injection & fence/call hooks."""

    def __init__(self, *, page_size_bytes: int = SPARSE_PAGE_SIZE_BYTES) -> None:
        self._page_size_bytes = int(page_size_bytes)
        self._next_ctx = 1
        self._ctxs: dict[int, dict[str, Any]] = {}
        self.begin_unmap_fences = 0
        self.commit_map_fences = 0
        self.map_calls = 0
        self.unmap_calls = 0
        self.alias_fences = 0
        self.cow_copies = 0
        self.events: list[tuple[Any, ...]] = []
        self.fail_map_call: int | None = None
        self.fail_unmap_call: int | None = None
        self.fail_cow_call: int | None = None
        self._cow_call_count = 0

    def create_ctx(self, max_phys_pages: int, slab_pages: int = DEFAULT_SLAB_PAGES) -> int:
        cid = self._next_ctx
        self._next_ctx += 1
        sp = max(1, min(int(slab_pages), max(1, int(max_phys_pages))))
        self._ctxs[cid] = {
            "max_phys_pages": int(max_phys_pages),
            "slab_pages": sp,
            "allocated_slabs": set(),
            "phys_mem": np.zeros((max(1, int(max_phys_pages)), self._page_size_bytes // 2), dtype=np.uint16),
            "vbufs": {},
            "next_buf": 0,
            "destroyed": False,
        }
        return cid

    def destroy_ctx(self, ctx_ptr: int) -> None:
        self._ctxs[ctx_ptr]["destroyed"] = True
        self._ctxs[ctx_ptr]["allocated_slabs"].clear()

    def destroy_ctx_nosync(self, ctx_ptr: int) -> None:
        self.destroy_ctx(ctx_ptr)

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
        c = self._ctxs[ctx_ptr]
        self.events.append(("release_slab", int(slab_id), bool(sync_reclaim)))
        c["allocated_slabs"].discard(int(slab_id))

    def sweep_reclaims(self, ctx_ptr: int, sync_wait: bool) -> int:
        self.events.append(("sweep_reclaims", bool(sync_wait)))
        return 0

    def alloc_virtual_buffer(self, ctx_ptr: int, n_pages: int) -> tuple[int, int, int]:
        c = self._ctxs[ctx_ptr]
        bid = c["next_buf"]
        c["next_buf"] += 1
        c["vbufs"][bid] = {"n_pages": int(n_pages), "v2p": {}}
        return bid, 0, 0x100000 + bid * 0x1000

    def release_virtual_buffer(self, ctx_ptr: int, buf_id: int) -> None:
        self.events.append(("release_virtual_buffer", int(buf_id)))
        self._ctxs[ctx_ptr]["vbufs"].pop(int(buf_id), None)

    def map_pages(
        self, ctx_ptr: int, buf_id: int, vp: Sequence[int], pp: Sequence[int], sync_mode: int
    ) -> None:
        self.map_calls += 1
        if self.fail_map_call is not None and self.map_calls == self.fail_map_call:
            raise RuntimeError(f"Injected map_pages failure #{self.map_calls}")
        c = self._ctxs[ctx_ptr]
        vb = c["vbufs"][int(buf_id)]
        sp = c["slab_pages"]
        for v, p in zip(vp, pp):
            vi, pi = int(v), int(p)
            if vi < 0 or vi >= vb["n_pages"]:
                raise ValueError(f"virt page {vi} out of bounds")
            if pi < 0 or pi >= c["max_phys_pages"]:
                raise ValueError(f"phys page {pi} out of bounds")
            c["allocated_slabs"].add(pi // sp)
            vb["v2p"][vi] = pi
        if sync_mode != 2:
            self.commit_map_fences += 1
        self.events.append(("map_pages", int(buf_id), list(vp), list(pp), int(sync_mode)))

    def commit_map_fence(self, ctx_ptr: int) -> None:
        self.commit_map_fences += 1
        self.events.append(("commit_map_fence",))

    def begin_unmap_fence(self, ctx_ptr: int) -> None:
        self.begin_unmap_fences += 1
        self.events.append(("begin_unmap_fence",))

    def unmap_pages(self, ctx_ptr: int, buf_id: int, vp: Sequence[int], sync_mode: int) -> None:
        # Intentionally record unmap_calls & (if sync_mode==0) begin_unmap_fences upfront
        # so any missing Python-side pre-validation is immediately caught.
        self.unmap_calls += 1
        if sync_mode == 0:
            self.begin_unmap_fences += 1
        if self.fail_unmap_call is not None and self.unmap_calls == self.fail_unmap_call:
            raise RuntimeError(f"Injected unmap_pages failure #{self.unmap_calls}")
        c = self._ctxs[ctx_ptr]
        vb = c["vbufs"][int(buf_id)]
        for v in vp:
            vi = int(v)
            if vi < 0 or vi >= vb["n_pages"]:
                raise ValueError(f"virt page {vi} out of bounds")
            vb["v2p"].pop(vi, None)
        if sync_mode != 2:
            self.commit_map_fences += 1
        self.events.append(("unmap_pages", int(buf_id), list(vp), int(sync_mode)))

    def cow_copy_and_remap(
        self,
        ctx_ptr: int,
        buf_id: int,
        src_arr: _MockSparseArray,
        src_vpages: Sequence[int],
        dst_phys_pages: Sequence[int],
        old_phys_pages: Sequence[int] = (),
    ) -> None:
        self._cow_call_count += 1
        if self.fail_cow_call is not None and self._cow_call_count == self.fail_cow_call:
            raise RuntimeError(f"Injected cow_copy_and_remap failure #{self._cow_call_count}")
        c = self._ctxs[ctx_ptr]
        vb = c["vbufs"][int(buf_id)]
        sp = c["slab_pages"]
        for vp, dp in zip(src_vpages, dst_phys_pages):
            vpi, dpi = int(vp), int(dp)
            if vpi not in vb["v2p"]:
                raise RuntimeError(f"CoW fault: src virt page {vpi} unmapped")
            old_p = vb["v2p"][vpi]
            c["allocated_slabs"].add(dpi // sp)
            c["phys_mem"][dpi] = c["phys_mem"][old_p].copy()
            vb["v2p"][vpi] = dpi
            self.cow_copies += 1
        self.events.append(("cow_copy_and_remap", int(buf_id), list(src_vpages), list(dst_phys_pages)))

    def wrap_sparse_buffer(
        self, ctx_ptr: int, buf_id: int, shape: Sequence[int], dtype_name: str
    ) -> _MockSparseArray:
        return _MockSparseArray(self, ctx_ptr, buf_id, tuple(int(d) for d in shape))

    def scatter_prefill(
        self,
        k_dst: _MockSparseArray,
        v_dst: _MockSparseArray,
        k_src: np.ndarray,
        v_src: np.ndarray,
        slot_ids: Sequence[int],
        start_pos: int,
        valid_lens: Sequence[int] | None = None,
    ) -> tuple[_MockSparseArray, _MockSparseArray]:
        return k_dst, v_dst

    def scatter_decode(
        self,
        k_dst: _MockSparseArray,
        v_dst: _MockSparseArray,
        k_src: np.ndarray,
        v_src: np.ndarray,
        slot_ids: Sequence[int],
        pos_ids: Sequence[int],
    ) -> tuple[_MockSparseArray, _MockSparseArray]:
        return k_dst, v_dst

    def alias_fence(
        self, ctx_ptr: int, a: _MockSparseArray, b: _MockSparseArray
    ) -> tuple[_MockSparseArray, _MockSparseArray]:
        self.alias_fences += 1
        return a, b

    def alias_fence_eager(self, ctx_ptr: int) -> None:
        self.alias_fences += 1

    def write_tok_word(self, ctx_ptr: int, buf_id: int, vpage: int, val: int) -> None:
        c = self._ctxs[ctx_ptr]
        vb = c["vbufs"][int(buf_id)]
        assert vpage in vb["v2p"], f"write to unmapped vpage {vpage}"
        c["phys_mem"][vb["v2p"][vpage], 0] = int(val)

    def read_tok_word(self, ctx_ptr: int, buf_id: int, vpage: int) -> int:
        c = self._ctxs[ctx_ptr]
        vb = c["vbufs"][int(buf_id)]
        if vpage not in vb["v2p"]:
            return 0
        return int(c["phys_mem"][vb["v2p"][vpage], 0])


def _install_counting_lock(pool: SparseKvPagePool) -> _CountingRLock:
    lock = _CountingRLock()
    pool._lock = lock  # type: ignore[assignment]
    return lock


def _assert_window_invariant(
    backend: _MockSparseBackend,
    pool: SparseKvPagePool,
    buffers: Sequence[SparseKvSlotBuffer],
    *,
    expect_synced: bool = False,
) -> None:
    """Assert that every active writable window covers only mapped, non-deferred, refcount==1 pages."""
    total_deferred_pairs = 0
    for sb in buffers:
        assert len(sb._slot_writable_page_lo) == sb.b_slots
        assert len(sb._slot_mapped_page_hi) == sb.b_slots
        if sb._closed:
            assert all(x == 0 for x in sb._slot_writable_page_lo)
            assert all(x == 0 for x in sb._slot_mapped_page_hi)
            assert sb.deferred_page_pairs == 0
            continue
        sb_def = sum(len(s) for s in sb._slot_deferred_pages)
        assert sb.deferred_page_pairs == sb_def
        total_deferred_pairs += sb_def
        if pool.closed:
            assert sb._seen_retain_epoch != pool._retain_epoch or all(
                lo == hi for lo, hi in zip(sb._slot_writable_page_lo, sb._slot_mapped_page_hi)
            )
            continue
        vb_k = backend._ctxs[pool._ctx]["vbufs"][sb._k_buf_id]["v2p"]
        vb_v = backend._ctxs[pool._ctx]["vbufs"][sb._v_buf_id]["v2p"]
        if expect_synced:
            assert sb._seen_retain_epoch == pool._retain_epoch
        for sid in range(sb.b_slots):
            mk, mv = sb.slot_mapped_pages(sid)
            dk, dv = sb.slot_deferred_pages(sid)
            ak, av = sb.slot_active_pages(sid)
            assert dk == dv == len(sb._slot_deferred_pages[sid])
            assert ak == mk - dk and av == mv - dv
            for lp in sb._slot_deferred_pages[sid]:
                assert sb._slot_k_pages[sid][lp] is not None
                assert sb._slot_v_pages[sid][lp] is not None
            lo = sb._slot_writable_page_lo[sid]
            hi = sb._slot_mapped_page_hi[sid]
            assert 0 <= lo <= hi <= sb.pages_per_slot
            if sb._seen_retain_epoch == pool._retain_epoch:
                for lp in range(lo, hi):
                    kp = sb._slot_k_pages[sid][lp]
                    vp = sb._slot_v_pages[sid][lp]
                    assert kp is not None and vp is not None
                    assert lp not in sb._slot_deferred_pages[sid]
                    assert pool._refcounts[kp] == 1, f"stale window exposes shared K page {kp}"
                    assert pool._refcounts[vp] == 1, f"stale window exposes shared V page {vp}"
                    vpage = sb._virt_page(sid, lp)
                    assert vb_k.get(vpage) == kp
                    assert vb_v.get(vpage) == vp
    if not pool.closed:
        assert pool.deferred_phys_pages == 2 * total_deferred_pairs


def test_writable_window_o1_hit_zero_locks_and_gap_safety(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = _MockSparseBackend()
    with SparseKvPagePool(max_phys_pages=256, slab_pages=64, backend=backend) as pool:
        lock = _install_counting_lock(pool)
        sb = SparseKvSlotBuffer(pool, b_slots=4, cap=128, n_kv=4, head_dim=256)
        assert sb.toks_per_page == 8
        assert sb._slot_writable_page_lo == [0, 0, 0, 0]
        assert sb._slot_mapped_page_hi == [0, 0, 0, 0]

        orig_rc = pool.page_refcount
        rc_calls = 0

        def _counting_rc(p: int) -> int:
            nonlocal rc_calls
            rc_calls += 1
            return orig_rc(p)

        monkeypatch.setattr(pool, "page_refcount", _counting_rc)

        # Map page 0 on slots 0..3 -> windows become [0, 1).
        assert sb.ensure_mapped_batch_for_write([0, 1, 2, 3], [0, 0, 0, 0], 1) == 4
        assert sb._slot_writable_page_lo == [0, 0, 0, 0]
        assert sb._slot_mapped_page_hi == [1, 1, 1, 1]
        assert rc_calls == 0

        # Remaining 7 tokens of page 0 (s_len=1 and s_len>1) MUST take the zero-lock O(1) hit path.
        lock.acquires = 0
        for pos in range(1, 8):
            assert sb.ensure_mapped_batch_for_write([0, 1, 2, 3], [pos] * 4, 1) == 0
        assert sb.ensure_mapped_batch_for_write([0, 2], [0, 4], 4) == 0
        assert sb.ensure_mapped_batch_for_write([0], [0], 8) == 0
        assert lock.acquires == 0
        assert rc_calls == 0

        # Crossing page boundary into page 1 (pos=8) misses once and merges [0, 1) -> [0, 2).
        assert sb.ensure_mapped_batch_for_write([0], [8], 1) == 1
        assert sb._slot_writable_page_lo[0] == 0 and sb._slot_mapped_page_hi[0] == 2
        lock.acquires = 0
        assert sb.ensure_mapped_batch_for_write([0], [6], 4) == 0  # spans pages 0..1
        assert lock.acquires == 0

        # Disjoint write with an unmapped gap (page 4 on slot 0, pages 2..3 unmapped) must NOT bridge.
        assert sb.ensure_mapped_batch_for_write([0], [32], 1) == 1
        assert sb._slot_writable_page_lo[0] == 4 and sb._slot_mapped_page_hi[0] == 5
        assert sb._slot_k_pages[0][2] is None and sb._slot_k_pages[0][3] is None
        # Writing back into page 2 must miss and map page 2 (not silently hit!).
        assert sb.ensure_mapped_batch_for_write([0], [16], 1) == 1
        assert sb._slot_writable_page_lo[0] == 2 and sb._slot_mapped_page_hi[0] == 3
        assert sb._slot_k_pages[0][3] is None

        # Duplicate slot entries: contiguous merges, gapped does not bridge.
        assert sb.ensure_mapped_batch_for_write([1, 1], [8, 16], 1) == 2
        assert sb._slot_writable_page_lo[1] == 0 and sb._slot_mapped_page_hi[1] == 3
        assert sb.ensure_mapped_batch_for_write([1, 1], [0, 40], 1) == 1
        assert sb._slot_writable_page_lo[1] == 5 and sb._slot_mapped_page_hi[1] == 6
        assert sb._slot_k_pages[1][4] is None

        # Per-slot Sequence[int] s_len (with 0) maps only active spans and updates windows cleanly.
        assert sb.ensure_mapped_batch_for_write([2, 3], [8, 8], [0, 16]) == 2
        assert sb._slot_mapped_page_hi[2] == 1
        assert sb._slot_mapped_page_hi[3] == 3
        assert rc_calls == 0

        # Validation & bounds errors never wrap negative indices or hit the fast path.
        for bad_args in (
            ([-1], [0], 1),
            ([4], [0], 1),
            ([0, -1], [0, 0], 1),
            ([0], [-1], 1),
            ([0], [128], 1),
            ([0], [127], 2),
            ([0], [-2], 5),
            ([0, 1], [0], 1),
            ([0, 1], [0, 0], [1]),
        ):
            with pytest.raises(ValueError):
                sb.ensure_mapped_batch_for_write(*bad_args)

        # Empty / non-positive s_len returns 0 even with out-of-range slot_id (preserving existing contract).
        assert sb.ensure_mapped_batch_for_write([], [], 1) == 0
        assert sb.ensure_mapped_batch_for_write([-1], [0], 0) == 0
        assert sb.ensure_mapped_batch_for_write([-1], [0], -3) == 0

        _assert_window_invariant(backend, pool, [sb], expect_synced=True)
        sb.close()


def test_writable_window_invalidation_across_export_alias_retain_and_cow() -> None:
    backend = _MockSparseBackend()
    with SparseKvPagePool(max_phys_pages=512, slab_pages=128, backend=backend) as pool:
        lock = _install_counting_lock(pool)
        sb = SparseKvSlotBuffer(pool, b_slots=4, cap=128, n_kv=4, head_dim=256)
        sb2 = SparseKvSlotBuffer(pool, b_slots=2, cap=128, n_kv=4, head_dim=256)

        # Map pages 0..7 on slot 0 and pages 0..3 on slot 2.
        sb.ensure_mapped_for_write(0, 0, 64)
        sb.ensure_mapped_for_write(2, 0, 32)
        for lp in range(8):
            backend.write_tok_word(pool._ctx, sb._k_buf_id, sb._virt_page(0, lp), 100 + lp)
        assert (sb._slot_writable_page_lo[0], sb._slot_mapped_page_hi[0]) == (0, 8)

        # 1. Export prefix [0, 16) (pages 0..1) -> shrinks slot 0 to [2, 8); slot 2 & slot 0 tail stay fast-path!
        exp_k, exp_v = sb.export_prefix_pages(0, 0, 16)
        assert (sb._slot_writable_page_lo[0], sb._slot_mapped_page_hi[0]) == (2, 8)
        assert (sb._slot_writable_page_lo[2], sb._slot_mapped_page_hi[2]) == (0, 4)
        lock.acquires = 0
        assert sb.ensure_mapped_batch_for_write([0, 2], [20, 8], 1) == 0
        assert lock.acquires == 0

        # Export interior [32, 48) (pages 4..5) -> splits [2, 8), keeps higher tail [6, 8).
        exp_k2, exp_v2 = sb.export_prefix_pages(0, 32, 48)
        assert (sb._slot_writable_page_lo[0], sb._slot_mapped_page_hi[0]) == (6, 8)

        # Export suffix [56, 64) (page 7) -> trims [6, 8) to [6, 7).
        exp_k3, exp_v3 = sb.export_prefix_pages(0, 56, 64)
        assert (sb._slot_writable_page_lo[0], sb._slot_mapped_page_hi[0]) == (6, 7)

        # Writing into exported page 0 MUST trigger CoW and preserve exported physical page data.
        cow_before = pool.cow_copies_total
        sb.ensure_mapped_for_write(0, 3, 4)
        assert pool.cow_copies_total == cow_before + 2
        assert sb._slot_k_pages[0][0] != exp_k[0]
        backend.write_tok_word(pool._ctx, sb._k_buf_id, sb._virt_page(0, 0), 9999)
        assert int(backend._ctxs[pool._ctx]["phys_mem"][exp_k[0], 0]) == 100
        _assert_window_invariant(backend, pool, [sb, sb2], expect_synced=True)

        # 2. alias_prefix_from_slot invalidates both src and dst ranges; preserves unrelated slot 2 tail.
        sb.ensure_mapped_for_write(1, 0, 48)  # pages 0..5 private on slot 1
        sb.ensure_mapped_for_write(3, 0, 48)  # pages 0..5 private on slot 3
        sb.alias_prefix_from_slot(1, 3, 24)  # pages 0..2 shared
        assert (sb._slot_writable_page_lo[1], sb._slot_mapped_page_hi[1]) == (3, 6)
        assert (sb._slot_writable_page_lo[3], sb._slot_mapped_page_hi[3]) == (3, 6)
        lock.acquires = 0
        assert sb.ensure_mapped_batch_for_write([1, 2, 3], [24, 0, 24], 1) == 0
        assert lock.acquires == 0

        # CoW page 2 on slot 3 merges left into [3, 6) -> [2, 6).
        cow_before = pool.cow_copies_total
        sb.ensure_mapped_for_write(3, 23, 24)
        assert pool.cow_copies_total == cow_before + 2
        assert (sb._slot_writable_page_lo[3], sb._slot_mapped_page_hi[3]) == (2, 6)
        assert sb._slot_k_pages[3][2] != sb._slot_k_pages[1][2]

        # Writing slot 1 page 2 now sees refcount==1 (no CoW) and merges left into [2, 6).
        cow_before = pool.cow_copies_total
        sb.ensure_mapped_for_write(1, 16, 17)
        assert pool.cow_copies_total == cow_before
        assert (sb._slot_writable_page_lo[1], sb._slot_mapped_page_hi[1]) == (2, 6)

        # Self-alias invalidates [0, n_pages) conservatively while preserving tail.
        sb.alias_prefix_from_slot(2, 2, 16)
        assert (sb._slot_writable_page_lo[2], sb._slot_mapped_page_hi[2]) == (2, 4)

        # 3. map_aliased_pages with already-shared pages (refcount>=2, no epoch bump) still invalidates dst.
        epoch_before = pool._retain_epoch
        sb.map_aliased_pages(2, 16, [exp_k[1]], [exp_v[1]])  # page 2 on slot 2 -> shared
        assert pool._retain_epoch == epoch_before
        assert (sb._slot_writable_page_lo[2], sb._slot_mapped_page_hi[2]) == (3, 4)
        cow_before = pool.cow_copies_total
        sb.ensure_mapped_for_write(2, 16, 17)
        assert pool.cow_copies_total == cow_before + 2

        # 4. Unattributed map_aliased_pages aliasing a raw private page on same buffer & cross-buffer.
        sb.ensure_mapped_for_write(2, 0, 32)
        raw_k2 = sb._slot_k_pages[2][0]
        raw_v2 = sb._slot_v_pages[2][0]
        assert raw_k2 is not None and raw_v2 is not None
        sb2.map_aliased_pages(0, 0, [raw_k2], [raw_v2])  # cross-buffer raw alias -> bumps retain_epoch!
        assert sb._seen_retain_epoch != pool._retain_epoch
        cow_before = pool.cow_copies_total
        sb.ensure_mapped_for_write(2, 0, 1)
        assert pool.cow_copies_total == cow_before + 2
        assert sb._slot_k_pages[2][0] != raw_k2

        # Same-buffer unattributed raw alias invalidates all windows on `sb` immediately.
        sb.ensure_mapped_for_write(2, 0, 32)
        raw_k2b = sb._slot_k_pages[2][0]
        raw_v2b = sb._slot_v_pages[2][0]
        assert raw_k2b is not None and raw_v2b is not None
        sb.map_aliased_pages(0, 0, [raw_k2b], [raw_v2b])
        assert (sb._slot_writable_page_lo[2], sb._slot_mapped_page_hi[2]) == (0, 0)
        assert (sb._slot_writable_page_lo[0], sb._slot_mapped_page_hi[0]) == (0, 0)

        # 5. Cross-thread direct pool.retain_pages bumps epoch -> asymmetric CoW clones K only.
        sb.ensure_mapped_for_write(2, 8, 16)
        raw_k_asym = sb._slot_k_pages[2][1]
        raw_v_asym = sb._slot_v_pages[2][1]
        assert raw_k_asym is not None and raw_v_asym is not None

        t = threading.Thread(target=pool.retain_pages, args=([raw_k_asym],))
        t.start()
        t.join(timeout=5.0)
        assert sb._seen_retain_epoch != pool._retain_epoch
        cow_before = pool.cow_copies_total
        sb.ensure_mapped_for_write(2, 9, 10)
        assert pool.cow_copies_total == cow_before + 1  # K cloned, V kept!
        assert sb._slot_k_pages[2][1] != raw_k_asym
        assert sb._slot_v_pages[2][1] == raw_v_asym

        _assert_window_invariant(backend, pool, [sb, sb2], expect_synced=False)
        pool.release_pages(list(exp_k + exp_v + exp_k2 + exp_v2 + exp_k3 + exp_v3 + (raw_k_asym,)))
        sb2.close()
        sb.close()


def test_writable_window_rollback_on_mid_batch_failures_and_close() -> None:
    backend = _MockSparseBackend()
    with SparseKvPagePool(max_phys_pages=16, slab_pages=8, deferred_unmap_low_watermark=8, backend=backend) as pool:
        sb = SparseKvSlotBuffer(pool, b_slots=3, cap=64, n_kv=4, head_dim=256)
        sb.ensure_mapped_for_write(0, 0, 8)  # 2 pages allocated, free=14
        assert (sb._slot_writable_page_lo[0], sb._slot_mapped_page_hi[0]) == (0, 1)

        # 1. Fail map_pages on V -> K rolled back, window NOT widened.
        backend.fail_map_call = backend.map_calls + 2  # K succeeds (+1), V fails (+2)
        with pytest.raises(RuntimeError, match="Injected map_pages failure"):
            sb.ensure_mapped_for_write(0, 8, 16)
        backend.fail_map_call = None
        assert (sb._slot_writable_page_lo[0], sb._slot_mapped_page_hi[0]) == (0, 1)
        assert sb._slot_k_pages[0][1] is None and sb._slot_v_pages[0][1] is None
        assert pool.allocated_phys_pages == 2

        # 2. Fail map_aliased_pages on V over a deferred page -> K rolled back, deferred state intact, window cleared.
        sb.reset_slots([0])  # defers page 0 (2 pages)
        assert sb.slot_deferred_pages(0) == (1, 1)
        sb.ensure_mapped_for_write(1, 0, 8)  # 2 pages on slot 1 (alloc=4, free=12)
        ek, ev = sb.export_prefix_pages(1, 0, 8)
        backend.fail_map_call = backend.map_calls + 2
        with pytest.raises(RuntimeError, match="Injected map_pages failure"):
            sb.map_aliased_pages(0, 0, ek, ev)
        backend.fail_map_call = None
        assert sb.slot_deferred_pages(0) == (1, 1)
        assert (sb._slot_writable_page_lo[0], sb._slot_mapped_page_hi[0]) == (0, 0)
        assert pool.page_refcount(ek[0]) == 2  # slot 1 + export only

        # 3. Fail ensure_mapped_batch_for_write after detaching a deferred page (OOM on new pages) -> restores deferred!
        with pytest.raises(MemoryError, match="SparseKvPagePool OOM"):
            sb.ensure_mapped_batch_for_write([0], [0], 64)  # page 0 deferred, needs 7 new pairs (14) > 12 free
        assert sb.slot_deferred_pages(0) == (1, 1)
        assert pool.deferred_phys_pages == 2
        assert (sb._slot_writable_page_lo[0], sb._slot_mapped_page_hi[0]) == (0, 0)
        with pytest.raises(ValueError, match="unmapped"):
            sb.export_prefix_pages(0, 0, 8)

        # 4. CoW succeeds on slot 1 page 0, then OOM on slot 1 pages 1..7 -> window does NOT widen to unmapped pages.
        cow_before = pool.cow_copies_total
        with pytest.raises(MemoryError, match="SparseKvPagePool OOM"):
            sb.ensure_mapped_batch_for_write([1], [0], 64)
        assert pool.cow_copies_total == cow_before + 2
        assert (sb._slot_writable_page_lo[1], sb._slot_mapped_page_hi[1]) == (0, 0)
        assert sb._slot_k_pages[1][1] is None

        # 5. CoW failure leaves window un-widened and refcounts balanced.
        sb.map_aliased_pages(2, 0, ek, ev)  # ek/ev now refcount 2 (export + slot 2)
        alloc_before = pool.allocated_phys_pages
        backend.fail_cow_call = backend._cow_call_count + 1
        with pytest.raises(RuntimeError, match="Injected cow_copy_and_remap failure"):
            sb.ensure_mapped_for_write(2, 0, 1)
        backend.fail_cow_call = None
        assert pool.allocated_phys_pages == alloc_before
        assert (sb._slot_writable_page_lo[2], sb._slot_mapped_page_hi[2]) == (0, 0)

        pool.release_pages(list(ek + ev))
        _assert_window_invariant(backend, pool, [sb])

        # 6. Closing slot buffer invalidates windows and subsequent write fails closed.
        sb.ensure_mapped_for_write(1, 0, 8)
        assert sb._slot_mapped_page_hi[1] == 1
        sb.close()
        assert sb._slot_writable_page_lo == [0, 0, 0]
        assert sb._slot_mapped_page_hi == [0, 0, 0]
        with pytest.raises(RuntimeError, match="SparseKvSlotBuffer is closed"):
            sb.ensure_mapped_for_write(1, 0, 1)

    # 7. Closing pool directly while slot buffer is still open fails closed on next write.
    pool2 = SparseKvPagePool(max_phys_pages=16, slab_pages=8, backend=backend)
    sb_open = SparseKvSlotBuffer(pool2, b_slots=1, cap=32, n_kv=4, head_dim=256)
    sb_open.ensure_mapped_for_write(0, 0, 8)
    assert sb_open._slot_mapped_page_hi[0] == 1
    pool2.close()
    assert pool2.deferred_phys_pages == 0
    with pytest.raises(RuntimeError, match="SparseKvPagePool is closed"):
        sb_open.ensure_mapped_for_write(0, 1, 2)
    sb_open.close()


def test_layer_group_hoisted_hit_invalidation_and_heterogeneous_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = _MockSparseBackend()
    with SparseKvPagePool(
        max_phys_pages=2048, slab_pages=256, deferred_unmap_low_watermark=128, backend=backend
    ) as pool:
        lock = _install_counting_lock(pool)
        layers = [SparseKvSlotBuffer(pool, b_slots=16, cap=128, n_kv=4, head_dim=256) for _ in range(8)]
        grp = SparseKvLayerGroup(layers)
        assert grp.is_hoistable is True

        # Asymmetric pre-map: layer 0 has [0, 2) on slot 0, layers 1..7 have [0, 1) -> intersection [0, 1).
        layers[0].ensure_mapped_for_write(0, 0, 16)
        sids = list(range(16))
        added = grp.ensure_mapped_batch_for_write(sids, [0] * 16, 1)
        assert added == 8 * 16 - 1
        assert grp._slot_writable_page_lo[0] == 0 and grp._slot_mapped_page_hi[0] == 1

        # Wrap per-layer ensure_mapped_batch_for_write to prove hoisted hit does NOT enter any layer.
        per_layer_calls = 0
        for layer in layers:
            orig = layer.ensure_mapped_batch_for_write

            def _wrapped(*a: Any, _orig: Any = orig, **kw: Any) -> int:
                nonlocal per_layer_calls
                per_layer_calls += 1
                return int(_orig(*a, **kw))

            monkeypatch.setattr(layer, "ensure_mapped_batch_for_write", _wrapped)

        lock.acquires = 0
        for pos in range(1, 8):
            assert grp.ensure_mapped_batch_for_write(sids, [pos] * 16, 1) == 0
        assert grp.ensure_mapped_batch_for_write(sids, [0] * 16, 8) == 0
        assert lock.acquires == 0
        assert per_layer_calls == 0

        # Direct per-layer reset behind group's back MUST invalidate group cache.
        layers[3].reset_slots([0], force_unmap=True)
        assert grp.ensure_mapped_batch_for_write([0], [2], 1) == 1
        assert per_layer_calls == 8
        assert layers[3]._slot_k_pages[0][0] is not None

        # Direct per-layer export behind group's back MUST invalidate group cache and trigger CoW.
        ek, ev = layers[5].export_prefix_pages(1, 0, 8)
        cow_before = pool.cow_copies_total
        per_layer_calls = 0
        assert grp.ensure_mapped_batch_for_write([1], [3], 1) == 0
        assert per_layer_calls == 8
        assert pool.cow_copies_total == cow_before + 2
        pool.release_pages(list(ek + ev))

        # Direct pool.retain_pages bumps epoch -> invalidates group cache.
        kp7 = layers[7]._slot_k_pages[2][0]
        assert kp7 is not None
        pool.retain_pages([kp7])
        cow_before = pool.cow_copies_total
        assert grp.ensure_mapped_batch_for_write([2], [1], 1) == 0
        assert pool.cow_copies_total == cow_before + 1
        pool.release_pages([kp7])

        # Group reset_slots above watermark emits ZERO fences/unmaps and preserves an unrelated outer fence.
        fences_before = (backend.begin_unmap_fences, backend.commit_map_fences, backend.unmap_calls)
        pool._has_uncommitted_fence = True
        assert grp.reset_slots([0], deferred_fence=False) == 0
        assert (backend.begin_unmap_fences, backend.commit_map_fences, backend.unmap_calls) == fences_before
        assert pool.has_uncommitted_fence is True
        pool._has_uncommitted_fence = False
        assert pool.deferred_phys_pages == 18  # layer 0 had pages 0..1 (4), layers 1..7 had page 0 (14)
        for l in layers:
            assert l.slot_active_pages(0) == (0, 0)

        # Group reclaim_deferred_pages uses ONE batched begin_unmap_fence + ONE commit_map_fence.
        b_before, c_before = backend.begin_unmap_fences, backend.commit_map_fences
        freed = grp.reclaim_deferred_pages([0])
        assert freed == 18
        assert backend.begin_unmap_fences == b_before + 1
        assert backend.commit_map_fences == c_before + 1
        assert pool.deferred_phys_pages == 0

        # Group reset_slots on empty slots with force_unmap=True emits zero fences.
        b_before, c_before = backend.begin_unmap_fences, backend.commit_map_fences
        assert grp.reset_slots([0], force_unmap=True) == 0
        assert backend.begin_unmap_fences == b_before and backend.commit_map_fences == c_before

        # Direct per-layer close behind group's back fails closed and leaves group cache invalidated.
        layers[4].close()
        with pytest.raises(RuntimeError, match="SparseKvSlotBuffer is closed"):
            grp.ensure_mapped_batch_for_write([1], [0], 1)
        assert grp._cached_retain_epoch == -1

        # Mid-batch failure leaves group cache invalidated.
        grp_sub = SparseKvLayerGroup(layers[:2])
        grp_sub.ensure_mapped_batch_for_write([0], [0], 1)
        assert grp_sub._cached_retain_epoch == pool._retain_epoch
        backend.fail_map_call = backend.map_calls + 3  # layer 0 K,V succeed; layer 1 K fails
        with pytest.raises(RuntimeError, match="Injected map_pages failure"):
            grp_sub.ensure_mapped_batch_for_write([0], [16], 1)
        backend.fail_map_call = None
        assert grp_sub._cached_retain_epoch == -1

        # Heterogeneous geometry falls back safely with is_hoistable=False.
        het = SparseKvSlotBuffer(pool, b_slots=16, cap=128, n_kv=2, head_dim=256)
        grp_het = SparseKvLayerGroup([layers[0], het])
        assert grp_het.is_hoistable is False
        assert grp_het.ensure_mapped_batch_for_write([0], [0], 16) >= 1
        assert grp_het.ensure_mapped_batch_for_write([0], [1], 1) == 0
        het.close()
        for l in layers:
            l.close()


def test_watermark_deferred_unmap_reuse_shared_and_pressure_reclaim() -> None:
    backend = _MockSparseBackend()
    # Validation of watermark & target_free_pages.
    with pytest.raises(ValueError, match="non-negative"):
        SparseKvPagePool(max_phys_pages=16, deferred_unmap_low_watermark=-1, backend=backend)
    with pytest.raises(ValueError, match="must be an int"):
        SparseKvPagePool(max_phys_pages=16, deferred_unmap_low_watermark=True, backend=backend)  # type: ignore[arg-type]

    # Default None disables deferred unmap (immediate reclamation).
    with SparseKvPagePool(max_phys_pages=32, slab_pages=8, backend=backend) as pool_def:
        sb_def = SparseKvSlotBuffer(pool_def, b_slots=2, cap=64, n_kv=4, head_dim=256)
        sb_def.ensure_mapped_for_write(0, 0, 16)  # 4 pages
        assert sb_def.reset_slots([0]) == 4
        assert pool_def.deferred_phys_pages == 0
        assert pool_def.stats()["deferred_unmap_low_watermark"] == -1
        sb_def.close()

    # Exact watermark boundary & shared/private split.
    with SparseKvPagePool(
        max_phys_pages=20, slab_pages=4, keep_warm_slabs=0, deferred_unmap_low_watermark=12, backend=backend
    ) as pool:
        sb = SparseKvSlotBuffer(pool, b_slots=4, cap=64, n_kv=4, head_dim=256)
        # Map 2 pairs = 4 pages on slot 0 -> free = 16 >= 12.
        sb.ensure_mapped_for_write(0, 0, 16)
        # Map 2 pairs = 4 pages on slot 1 -> free = 12 == 12 (exact boundary!).
        sb.ensure_mapped_for_write(1, 0, 16)
        assert pool.free_phys_pages == 12
        assert sb.needs_unmap_on_reset([0]) is False

        u_before = pool.unmap_calls
        bf_before = backend.begin_unmap_fences
        cf_before = backend.commit_map_fences
        assert sb.reset_slots([0]) == 0
        assert pool.unmap_calls == u_before
        assert backend.begin_unmap_fences == bf_before
        assert backend.commit_map_fences == cf_before
        assert pool.deferred_phys_pages == 4
        assert pool.allocated_phys_pages == 8
        assert pool.deferred_unmap_skips_total == 4
        assert sb.slot_mapped_pages(0) == (2, 2)
        assert sb.slot_deferred_pages(0) == (2, 2)
        assert sb.slot_active_pages(0) == (0, 0)
        assert (sb._slot_writable_page_lo[0], sb._slot_mapped_page_hi[0]) == (0, 0)

        # Repeated reset_slots([0]) does NOT double-count deferred pages or skips.
        assert sb.reset_slots([0]) == 0
        assert pool.deferred_phys_pages == 4
        assert pool.deferred_unmap_skips_total == 4

        # Deferred pages cannot be exported or aliased.
        with pytest.raises(ValueError, match="unmapped"):
            sb.export_prefix_pages(0, 0, 8)
        with pytest.raises(ValueError, match="prefix pages mapped"):
            sb.alias_prefix_from_slot(0, 2, 8)

        # Partial reuse reactivates page 0 with zero map/unmap calls; shrink reclaims only deferred tail page 1.
        m_before = pool.map_calls
        assert sb.ensure_mapped_for_write(0, 0, 8) == 0
        assert pool.map_calls == m_before
        assert sb.slot_active_pages(0) == (1, 1)
        assert sb.slot_deferred_pages(0) == (1, 1)
        assert pool.deferred_phys_pages == 2
        assert (sb._slot_writable_page_lo[0], sb._slot_mapped_page_hi[0]) == (0, 1)
        assert sb.reclaim_deferred_pages([0]) == 2
        assert sb.slot_mapped_pages(0) == (1, 1)
        assert sb.slot_active_pages(0) == (1, 1)
        assert sb.slot_deferred_pages(0) == (0, 0)
        assert pool.deferred_phys_pages == 0

        # Shared page (refcount > 1) ALWAYS unmaps immediately while private page on same slot defers.
        ek, ev = sb.export_prefix_pages(1, 0, 8)  # page 0 shared (refcount=2), page 1 private (refcount=1)
        assert sb.needs_unmap_on_reset([1]) is True
        assert sb.reset_slots([1]) == 0  # page 0 dropped 2->1 (0 freed), page 1 deferred
        assert sb._slot_k_pages[1][0] is None and sb._slot_v_pages[1][0] is None
        assert sb._slot_k_pages[1][1] is not None and sb.slot_deferred_pages(1) == (1, 1)
        assert pool.page_refcount(ek[0]) == 1
        pool.release_pages(list(ek + ev))

        # Asymmetric refcount (K refcount=2, V refcount=1) unmaps BOTH to preserve K/V symmetry.
        sb.ensure_mapped_for_write(2, 0, 8)
        kp2 = sb._slot_k_pages[2][0]
        assert kp2 is not None
        pool.retain_pages([kp2])
        assert sb.reset_slots([2]) == 1  # V freed (1->0), K dropped (2->1)
        assert sb._slot_k_pages[2][0] is None and sb._slot_v_pages[2][0] is None
        pool.release_pages([kp2])

        # Externally retaining a previously-deferred page: second reset unmaps it immediately;
        # CoW protects it on reactivation; reclaim_deferred_pages still satisfies target_free_pages.
        sb.ensure_mapped_for_write(2, 0, 8)
        kp_d = sb._slot_k_pages[2][0]
        assert kp_d is not None
        sb.reset_slots([2])  # deferred
        pool.retain_pages([kp_d])
        assert sb.reset_slots([2]) == 1  # unmaps immediately because kp_d refcount==2
        assert sb._slot_k_pages[2][0] is None
        pool.release_pages([kp_d])

        sb.ensure_mapped_for_write(2, 0, 8)
        kp_d_cow = sb._slot_k_pages[2][0]
        assert kp_d_cow is not None
        backend.write_tok_word(pool._ctx, sb._k_buf_id, sb._virt_page(2, 0), 777)
        sb.reset_slots([2])  # deferred
        pool.retain_pages([kp_d_cow])
        cow_before = pool.cow_copies_total
        sb.ensure_mapped_for_write(2, 0, 1)  # reactivate -> must CoW-clone kp_d_cow instead of mutating!
        assert pool.cow_copies_total == cow_before + 1
        assert sb._slot_k_pages[2][0] != kp_d_cow
        assert sb.slot_deferred_pages(2) == (0, 0)
        backend.write_tok_word(pool._ctx, sb._k_buf_id, sb._virt_page(2, 0), 888)
        assert int(backend._ctxs[pool._ctx]["phys_mem"][kp_d_cow, 0]) == 777
        sb.reset_slots([2], force_unmap=True)
        pool.release_pages([kp_d_cow])

        sb.ensure_mapped_for_write(2, 0, 16)  # pages 0, 1 deferred
        kp_d1 = sb._slot_k_pages[2][1]
        assert kp_d1 is not None
        sb.reset_slots([2])
        pool.retain_pages([kp_d1])  # tail page 1 has K refcount=2, V refcount=1 (only 1 freeable)
        free_before = pool.free_phys_pages
        freed_t = pool.reclaim_deferred_pages(target_free_pages=free_before + 2)
        assert freed_t >= 2
        assert pool.free_phys_pages >= free_before + 2
        pool.release_pages([kp_d1])

        # Below watermark: reset_slots unmaps immediately (both active and previously deferred).
        pool.reclaim_deferred_pages()
        sb.reset_slots([0, 1, 2, 3], force_unmap=True)
        sb.ensure_mapped_for_write(0, 0, 24)  # 6 pages, free=14 >= 12
        sb.reset_slots([0])  # 6 deferred
        sb.ensure_mapped_for_write(1, 0, 8)  # alloc 2 -> 8 total, free=12 >= 12
        assert pool.deferred_phys_pages == 6
        # Lower free below watermark via runtime setter -> reset_slots([0]) now unmaps its 6 deferred pages!
        pool.deferred_unmap_low_watermark = 16
        assert sb.needs_unmap_on_reset([0]) is True
        assert sb.reset_slots([0]) == 6
        assert pool.deferred_phys_pages == 0

        # force_unmap=True bypasses deferral even when free >= low_watermark.
        pool.deferred_unmap_low_watermark = 0
        sb.ensure_mapped_for_write(0, 0, 8)
        assert sb.reset_slots([0], force_unmap=True) == 2
        assert pool.deferred_phys_pages == 0

        with pytest.raises(ValueError, match="non-negative"):
            pool.reclaim_deferred_pages(target_free_pages=-1)
        _assert_window_invariant(backend, pool, [sb])
        sb.close()


def test_deferred_unmap_protected_reactivation_trim_slabs_and_threads() -> None:
    backend = _MockSparseBackend()
    # 1. Protected reactivation under zero headroom + tail-first pressure reclaim.
    with SparseKvPagePool(
        max_phys_pages=4, slab_pages=4, keep_warm_slabs=0, deferred_unmap_low_watermark=0, backend=backend
    ) as pool:
        sb = SparseKvSlotBuffer(pool, b_slots=2, cap=32, n_kv=4, head_dim=256)
        sb.ensure_mapped_for_write(0, 0, 16)  # pages 0 & 1 = 4 phys pages (full!)
        sb.reset_slots([0])  # both deferred, free=0
        assert pool.free_phys_pages == 0 and pool.deferred_phys_pages == 4
        # Slot 0 reuses page 0 (reactivated) while slot 1 needs page 0 (must reclaim slot 0's page 1, NOT page 0!).
        kp0_orig = sb._slot_k_pages[0][0]
        assert sb.ensure_mapped_batch_for_write([0, 1], [0, 0], 1) == 1
        assert sb._slot_k_pages[0][0] == kp0_orig
        assert sb._slot_k_pages[0][1] is None
        assert sb._slot_k_pages[1][0] is not None
        assert pool.deferred_phys_pages == 0
        assert pool.allocated_phys_pages == 4
        _assert_window_invariant(backend, pool, [sb], expect_synced=True)
        sb.close()

    # 2. Pressure reclaim inside an open deferred_fence keeps empty slabs pending until commit_map_fence.
    with SparseKvPagePool(
        max_phys_pages=8, slab_pages=4, keep_warm_slabs=0, deferred_unmap_low_watermark=0, backend=backend
    ) as pool:
        sb = SparseKvSlotBuffer(pool, b_slots=2, cap=32, n_kv=4, head_dim=256)
        sb.ensure_mapped_for_write(0, 0, 16)  # 4 pages (slab 0)
        sb.reset_slots([0])  # deferred
        sb.ensure_mapped_for_write(1, 0, 16, deferred_fence=True)  # 4 pages (slab 1), uncommitted fence open
        assert pool.has_uncommitted_fence is True
        # Now pool is full (free=0); alloc_pages(4) reclaims slot 0's 4 deferred pages with deferred_fence=True!
        backend.events.clear()
        fresh = pool.alloc_pages(4)
        assert len(fresh) == 4
        assert pool.deferred_phys_pages == 0
        assert pool.has_uncommitted_fence is True
        assert not any(ev[0] == "release_slab" for ev in backend.events)
        pool.commit_map_fence()
        assert pool.has_uncommitted_fence is False
        pool.release_pages(fresh)
        sb.close()

    # 3. trim_empty_slabs with sync/async/keep_warm_slabs/reclaim_deferred.
    with SparseKvPagePool(
        max_phys_pages=16, slab_pages=4, keep_warm_slabs=1, deferred_unmap_low_watermark=0, backend=backend
    ) as pool:
        sb = SparseKvSlotBuffer(pool, b_slots=2, cap=64, n_kv=4, head_dim=256)
        sb.ensure_mapped_for_write(0, 0, 32)  # 8 pages = 2 full slabs
        sb.reset_slots([0])  # all 8 deferred
        assert pool.allocated_slab_count == 2
        assert pool.trim_empty_slabs(sync=True, reclaim_deferred=False) == 0
        assert pool.allocated_slab_count == 2 and pool.deferred_phys_pages == 8

        # Async trim reclaims deferred pages and drops 1 slab (keeping keep_warm_slabs=1).
        assert pool.trim_empty_slabs(sync=False, reclaim_deferred=True) == 1
        assert pool.deferred_phys_pages == 0
        assert pool.allocated_slab_count == 1
        # Sync trim drops the remaining warm slab -> 0 slabs, 0 B heap!
        assert pool.trim_empty_slabs(sync=True) == 1
        assert pool.allocated_slab_count == 0 and pool.allocated_heap_bytes == 0

        # Same-thread close forces unmap of deferred pages.
        sb.ensure_mapped_for_write(0, 0, 16)
        sb.reset_slots([0])
        assert pool.deferred_phys_pages == 4
        sb.close()
        assert pool.deferred_phys_pages == 0 and pool.allocated_phys_pages == 0

    # 4. Cross-thread reclaim_deferred_pages fails closed; cross-thread close retires deferred + active pages.
    with SparseKvPagePool(
        max_phys_pages=8, slab_pages=4, keep_warm_slabs=0, deferred_unmap_low_watermark=0, backend=backend
    ) as pool:
        sb = SparseKvSlotBuffer(pool, b_slots=2, cap=32, n_kv=4, head_dim=256)
        sb.ensure_mapped_for_write(0, 0, 16)  # 4 pages -> deferred
        sb.reset_slots([0])
        sb.ensure_mapped_for_write(1, 0, 8)  # 2 pages -> active
        assert pool.deferred_phys_pages == 4 and pool.allocated_phys_pages == 6

        errs: list[BaseException] = []

        def _off_thread() -> None:
            try:
                with pytest.raises(RuntimeError, match="bound to MLX GPU thread"):
                    pool.reclaim_deferred_pages()
                # Off-thread alloc cannot reclaim GPU-thread deferred pages; raises OOM with hint.
                with pytest.raises(MemoryError, match="deferred pages await GPU-thread reclaim"):
                    pool.alloc_pages(4)
                sb.close()
            except BaseException as exc:
                errs.append(exc)

        backend.events.clear()
        t = threading.Thread(target=_off_thread)
        t.start()
        t.join(timeout=5.0)
        assert not errs
        assert backend.events == []
        assert pool.deferred_phys_pages == 0
        assert pool.pending_cross_thread_retirements == 1
        assert pool.allocated_phys_pages == 6
        assert pool.drain_retired_cross_thread() == 6
        assert pool.allocated_phys_pages == 0 and pool.allocated_slab_count == 0


def test_seeded_state_machine_writable_window_and_deferred_invariants() -> None:
    """Randomized state-machine check confirming no write ever touches a shared or unmapped page."""
    rng = random.Random(20260415)
    backend = _MockSparseBackend()
    with SparseKvPagePool(
        max_phys_pages=128, slab_pages=16, keep_warm_slabs=0, deferred_unmap_low_watermark=32, backend=backend
    ) as pool:
        sb_a = SparseKvSlotBuffer(pool, b_slots=4, cap=64, n_kv=4, head_dim=256)
        sb_b = SparseKvSlotBuffer(pool, b_slots=2, cap=64, n_kv=4, head_dim=256)
        buffers = [sb_a, sb_b]
        held_refs: list[list[int]] = []

        for _ in range(600):
            op = rng.randrange(9)
            sb = rng.choice(buffers)
            if op in (0, 1, 2):
                k = rng.randint(1, min(3, sb.b_slots))
                sids = [rng.randrange(sb.b_slots) for _ in range(k)]
                pos = [rng.randrange(sb.cap_aligned) for _ in range(k)]
                s_len = rng.randint(1, min(16, sb.cap_aligned - max(pos)))
                try:
                    sb.ensure_mapped_batch_for_write(sids, pos, s_len)
                except MemoryError:
                    pass
                else:
                    # Verify every target page is now mapped, active, and strictly refcount == 1.
                    for sid, p in zip(sids, pos):
                        for lp in range(p // sb.toks_per_page, (p + s_len - 1) // sb.toks_per_page + 1):
                            kp = sb._slot_k_pages[sid][lp]
                            vp = sb._slot_v_pages[sid][lp]
                            assert kp is not None and vp is not None
                            assert lp not in sb._slot_deferred_pages[sid]
                            assert pool._refcounts[kp] == 1
                            assert pool._refcounts[vp] == 1
            elif op == 3 and sb.b_slots >= 2:
                src, dst = rng.randrange(sb.b_slots), rng.randrange(sb.b_slots)
                n_pages = rng.randint(1, 3)
                try:
                    sb.alias_prefix_from_slot(src, dst, n_pages * sb.toks_per_page)
                except ValueError:
                    pass
            elif op == 4:
                sid = rng.randrange(sb.b_slots)
                p0 = rng.randrange(sb.pages_per_slot)
                p1 = rng.randint(p0 + 1, min(sb.pages_per_slot, p0 + 2))
                try:
                    ek, ev = sb.export_prefix_pages(sid, p0 * sb.toks_per_page, p1 * sb.toks_per_page)
                    held_refs.append(list(ek + ev))
                except ValueError:
                    pass
            elif op == 5:
                if held_refs:
                    pages = held_refs.pop(rng.randrange(len(held_refs)))
                    if len(pages) >= 2 and (len(pages) % 2) == 0 and rng.random() < 0.5:
                        half = len(pages) // 2
                        sid = rng.randrange(sb.b_slots)
                        p0 = rng.randint(0, sb.pages_per_slot - half)
                        sb.map_aliased_pages(sid, p0 * sb.toks_per_page, pages[:half], pages[half:])
                    pool.release_pages(pages)
            elif op == 6:
                sid = rng.randrange(sb.b_slots)
                sb.reset_slots([sid], force_unmap=(rng.random() < 0.2))
            elif op == 7:
                if rng.random() < 0.5:
                    pool.reclaim_deferred_pages(target_free_pages=rng.choice([None, 48, 96]))
                else:
                    pool.trim_empty_slabs(sync=(rng.random() < 0.5))
            else:
                live_pages = [p for p in range(pool.max_phys_pages) if pool._refcounts[p] > 0]
                if live_pages:
                    pick = [rng.choice(live_pages)]
                    pool.retain_pages(pick)
                    held_refs.append(pick)
            _assert_window_invariant(backend, pool, buffers)

        for pages in held_refs:
            pool.release_pages(pages)
        sb_a.close()
        sb_b.close()
        assert pool.allocated_phys_pages == 0
        assert pool.deferred_phys_pages == 0


def test_doc_typo_msl_export_and_unmap_validation_before_fence() -> None:
    # 1. Docstring typo fixed & SPARSE_SCATTER_MSL_SOURCE cleanly exported.
    src_text = Path(skv.__file__).read_text(encoding="utf-8")
    assert "FAST_SILICON_CACHE_DIR" not in src_text
    assert skv.__doc__ is not None and "FAST_SILICON_SPARSE_KV_CACHE_DIR" in skv.__doc__
    assert "SPARSE_SCATTER_MSL_SOURCE" in skv.__all__
    for fn_name in (
        "skv_ext_scatter_prefill_u16_v4",
        "skv_ext_scatter_decode_u16_v4",
        "skv_ext_copy_pages_u64",
    ):
        assert f"kernel void {fn_name}(" in SPARSE_SCATTER_MSL_SOURCE

    # 2. ObjC++ `skv_unmap_pages` validates `buf_id` and `virt_pages` strictly BEFORE `begin_unmap_fence_locked`.
    mm = skv._SPARSE_KV_BRIDGE_MM
    start = mm.index("int32_t skv_unmap_pages(")
    end = mm.index("int32_t skv_cow_map_staging(", start)
    unmap_body = mm[start:end]
    assert "skv_begin_unmap_fence(" not in unmap_body
    fence_pos = unmap_body.index("begin_unmap_fence_locked(ctx)")
    sm_pos = unmap_body.index("sync_mode != 0 && sync_mode != 1 && sync_mode != 2")
    assert sm_pos < unmap_body.index("buf_id < 0") < fence_pos
    assert "if (sync_mode != 0 && sync_mode != 1 && sync_mode != 2) return -1;" in unmap_body
    assert unmap_body.rindex("static_cast<size_t>(buf_id) >= ctx->vbufs.size()") < fence_pos
    assert unmap_body.rindex("virt_pages[i] >= vpages_limit") < fence_pos
    assert unmap_body.index("!ctx->ev_use") < fence_pos
    assert unmap_body.rindex("!ctx->ev_map") < fence_pos
    assert fence_pos < unmap_body.index("updateBufferMappings:buf")

    # 3. Pure-CPU ObjC++ syntax check on macOS (skipped on Linux or when clang++ is absent).
    if sys.platform == "darwin" and shutil.which("clang++") is not None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "mlx_stream_shim.h").write_text(skv._MLX_STREAM_SHIM_H, encoding="utf-8")
            (p / "sparse_kv_bridge.mm").write_text(mm, encoding="utf-8")
            proc = subprocess.run(
                [
                    "clang++",
                    "-std=c++20",
                    "-O2",
                    "-fPIC",
                    "-fobjc-arc",
                    "-ObjC++",
                    "-Wall",
                    "-Wextra",
                    "-fsyntax-only",
                    str(p / "sparse_kv_bridge.mm"),
                    f"-I{p}",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, proc.stderr or proc.stdout

    # 4. Python `SparseKvPagePool.unmap_pages` validates buf_id & virt_pages BEFORE calling backend/fence.
    backend = _MockSparseBackend()
    with SparseKvPagePool(max_phys_pages=16, slab_pages=8, backend=backend) as pool:
        bid, _, _ = pool.alloc_virtual_buffer(4)
        for deferred in (False, True):
            for bad_bid, bad_vp in (
                (-1, [0]),
                (999, [0]),
                (True, [0]),
                (bid, [-1]),
                (bid, [4]),
                (bid, [0, 4]),
                (bid, [0, 999]),
                (bid, [False]),
            ):
                with pytest.raises(ValueError, match="unmap_pages"):
                    pool.unmap_pages(bad_bid, bad_vp, deferred_fence=deferred)  # type: ignore[arg-type]
        assert backend.unmap_calls == 0
        assert backend.begin_unmap_fences == 0
        assert pool.unmap_calls == 0
        assert pool.has_uncommitted_fence is False

        # Empty virt_pages is a no-op with zero fence/backend call.
        pool.unmap_pages(bid, [], deferred_fence=False)
        assert backend.unmap_calls == 0 and backend.begin_unmap_fences == 0

        # Valid unmap succeeds; subsequent unmap of released buf_id fails before fence.
        pool.unmap_pages(bid, [0, 3], deferred_fence=False)
        assert backend.unmap_calls == 1 and backend.begin_unmap_fences == 1
        pool.release_virtual_buffer(bid)
        with pytest.raises(ValueError, match="invalid or released virtual buffer"):
            pool.unmap_pages(bid, [0], deferred_fence=False)
        assert backend.unmap_calls == 1 and backend.begin_unmap_fences == 1


def test_8l_b16_decode_deterministic_host_check_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    """Deterministic 8L B=16 micro-check: 7/8 hit steps incur 0 RLock acquires and 0 page_refcount calls."""
    backend = _MockSparseBackend()
    with SparseKvPagePool(max_phys_pages=16384, slab_pages=1024, backend=backend) as pool:
        lock = _install_counting_lock(pool)
        layers = [SparseKvSlotBuffer(pool, b_slots=16, cap=512, n_kv=4, head_dim=256) for _ in range(8)]
        grp = SparseKvLayerGroup(layers)
        sids = list(range(16))

        def _forbid_refcount(_p: int) -> int:
            raise AssertionError("page_refcount() must never be called on decode hot path")

        monkeypatch.setattr(pool, "page_refcount", _forbid_refcount)

        hit_steps = 0
        miss_steps = 0
        for step in range(64):  # 8 full pages (toks_per_page=8): 8 miss steps, 56 hit steps
            lock.acquires = 0
            pos = [step] * 16
            added = 0
            for layer in layers:
                added += layer.ensure_mapped_batch_for_write(sids, pos, 1, deferred_fence=True)
            if added > 0:
                pool.commit_map_fence()
                miss_steps += 1
                assert added == 8 * 16
            else:
                hit_steps += 1
                assert lock.acquires == 0
        assert miss_steps == 8 and hit_steps == 56

        # Hoisted 8L group over next 64 steps: 0 locks on all 56 hit steps, 1 commit per miss step.
        commits_before = backend.commit_map_fences
        grp_hits = 0
        grp_misses = 0
        for step in range(64, 128):
            lock.acquires = 0
            added = grp.ensure_mapped_batch_for_write(sids, [step] * 16, 1, deferred_fence=False)
            if added > 0:
                grp_misses += 1
                assert added == 8 * 16
            else:
                grp_hits += 1
                assert lock.acquires == 0
        assert grp_misses == 8 and grp_hits == 56
        assert backend.commit_map_fences - commits_before == 8

        for layer in layers:
            layer.close()


def test_fast_path_rejects_non_int_and_numpy_fixed_width_overflow() -> None:
    """NumPy NEP 50 fixed-width overflow (`int8`/`int32`/`uint8`), `int64`, `bool`, and `float` fall back safely."""
    backend = _MockSparseBackend()
    with SparseKvPagePool(max_phys_pages=512, slab_pages=128, backend=backend) as pool:
        lock = _install_counting_lock(pool)
        sb = SparseKvSlotBuffer(pool, b_slots=2, cap=256, n_kv=4, head_dim=256)
        grp = SparseKvLayerGroup([sb])

        # Slot 0: map pages 0..1 (16 tokens), then export page 1 [8, 16) so page 0 is private, page 1 is shared.
        sb.ensure_mapped_for_write(0, 0, 16)
        ek, ev = sb.export_prefix_pages(0, 8, 16)
        backend.write_tok_word(pool._ctx, sb._k_buf_id, sb._virt_page(0, 1), 4242)
        assert (sb._slot_writable_page_lo[0], sb._slot_mapped_page_hi[0]) == (0, 1)

        # Warm the group's intersected window [0, 1) on slot 0.
        assert grp.ensure_mapped_batch_for_write([0], [0], 1) == 0

        # `np.int8(5) + 124` wraps to `np.int8(-127)` under NumPy 2.x NEP 50; must fall back to slow path,
        # CoW-clone shared page 1, and map pages 2..16 (15 new page pairs) instead of returning 0!
        cow_before = pool.cow_copies_total
        lock.acquires = 0
        added = sb.ensure_mapped_batch_for_write([0], [np.int8(5)], 125)  # type: ignore[list-item]
        assert lock.acquires > 0
        assert added == 15
        assert pool.cow_copies_total == cow_before + 2
        assert sb._slot_k_pages[0][1] != ek[0]
        assert int(backend._ctxs[pool._ctx]["phys_mem"][ek[0], 0]) == 4242
        pool.release_pages(list(ek + ev))

        # Repeat `np.int8(5), s_len=125` on slot 1 through `SparseKvLayerGroup` (shared page 1 CoW trigger).
        sb.ensure_mapped_for_write(1, 0, 16)
        ek1, ev1 = sb.export_prefix_pages(1, 8, 16)
        assert grp.ensure_mapped_batch_for_write([1], [0], 1) == 0
        cow_before = pool.cow_copies_total
        lock.acquires = 0
        added_g = grp.ensure_mapped_batch_for_write([1], [np.int8(5)], 125)  # type: ignore[list-item]
        assert lock.acquires > 0
        assert added_g == 15
        assert pool.cow_copies_total == cow_before + 2
        assert sb._slot_k_pages[1][1] != ek1[0]
        pool.release_pages(list(ek1 + ev1))

        # `uint8` / `int32` overflow attempts must raise OOB `ValueError` instead of wrapping to valid pages.
        for target in (sb, grp):
            for bad_pos, sl in (
                (np.uint8(250), 10),
                (np.int32(2_147_483_645), 8),
                (np.int8(120), 200),
            ):
                lock.acquires = 0
                with pytest.raises(ValueError, match="out of bounds"):
                    target.ensure_mapped_batch_for_write([0], [bad_pos], sl)  # type: ignore[list-item]
                assert lock.acquires > 0

        # Non-exact-`int` integer types (`np.int64`, `np.int8`, `np.ndarray`, `_SubInt`) bypass fast path;
        # `bool` and `float` fail closed upfront with `TypeError` (`fs-yiw7`).
        assert grp.ensure_mapped_batch_for_write([0], [0], 1) == 0
        class _SubInt(int):
            pass

        for target in (sb, grp):
            for sids_arg, pos_arg, sl in (
                ([0], [np.int64(0)], 1),
                ([np.int64(0)], [0], 1),
                ([0], [np.int8(2)], 1),
                ([np.int8(0)], [2], 2),
                ([0], [np.uint8(1)], 1),
                ([0], [_SubInt(1)], 1),
                ([_SubInt(0)], [1], 1),
                (np.array([0], dtype=np.int8), np.array([0], dtype=np.int8), 1),
            ):
                lock.acquires = 0
                assert target.ensure_mapped_batch_for_write(sids_arg, pos_arg, sl) == 0  # type: ignore[arg-type]
                assert lock.acquires > 0

            for bad_sids, bad_pos, bad_sl in (
                ([True], [0], 1),
                ([0], [False], 1),
                ([0], [1.0], 1),
            ):
                lock.acquires = 0
                with pytest.raises(TypeError):
                    target.ensure_mapped_batch_for_write(bad_sids, bad_pos, bad_sl)  # type: ignore[arg-type]
                assert lock.acquires == 0

            # `s_len <= 0` still returns 0 early even with non-int elements when lengths match.
            assert target.ensure_mapped_batch_for_write([np.int8(0)], [np.int8(5)], 0) == 0  # type: ignore[list-item]
            assert target.ensure_mapped_batch_for_write([-1], [0], -2) == 0

            # Exact Python `int` still takes the zero-lock fast path for both `s_len=1` and `s_len>1`.
            assert target.ensure_mapped_batch_for_write([0], [0], 1) == 0
            lock.acquires = 0
            assert target.ensure_mapped_batch_for_write([0, 1], [3, 4], 1) == 0
            assert target.ensure_mapped_batch_for_write([0, 1], [0, 8], 8) == 0
            assert lock.acquires == 0

        _assert_window_invariant(backend, pool, [sb], expect_synced=True)
        sb.close()


def test_reclaim_deferred_v_unmap_failure_retry_reset_and_close() -> None:
    """V `unmap_pages` failure during deferred reclaim keeps V tracked for clean retry, reset, and close."""
    backend = _MockSparseBackend()
    with SparseKvPagePool(
        max_phys_pages=16, slab_pages=8, keep_warm_slabs=0, deferred_unmap_low_watermark=0, backend=backend
    ) as pool:
        sb = SparseKvSlotBuffer(pool, b_slots=2, cap=32, n_kv=4, head_dim=256)
        sb_other = SparseKvSlotBuffer(pool, b_slots=1, cap=32, n_kv=4, head_dim=256)

        # 1. Fail V unmap (+2), leaving K unmapped and V stranded -> retry unmaps V only (1 backend unmap call).
        sb.ensure_mapped_for_write(0, 0, 8)  # 2 phys pages
        sb.reset_slots([0])
        assert pool.deferred_phys_pages == 2 and sb.deferred_phys_pages == 2
        backend.fail_unmap_call = backend.unmap_calls + 2  # K succeeds (+1), V fails (+2)
        with pytest.raises(RuntimeError, match="Injected unmap_pages failure"):
            pool.reclaim_deferred_pages()
        backend.fail_unmap_call = None

        assert sb._slot_k_pages[0][0] is None and sb._slot_v_pages[0][0] is not None
        assert sb.slot_deferred_pages(0) == (0, 1)
        assert sb.slot_mapped_pages(0) == (0, 1)
        assert sb.slot_active_pages(0) == (0, 0)
        assert sb.deferred_page_pairs == 1
        assert sb.deferred_phys_pages == 1
        assert pool.deferred_phys_pages == 1
        assert pool.allocated_phys_pages == 1

        u_before = backend.unmap_calls
        assert pool.reclaim_deferred_pages() == 1
        assert backend.unmap_calls == u_before + 1  # K skipped (already None), V unmapped!
        assert sb._slot_v_pages[0][0] is None
        assert sb.slot_deferred_pages(0) == (0, 0)
        assert sb.deferred_page_pairs == 0
        assert sb.deferred_phys_pages == 0
        assert pool.deferred_phys_pages == 0
        assert pool.allocated_phys_pages == 0

        # 2. After V failure on slot 0, `reset_slots([0])` unmaps V and subtracts 1 (not 2), keeping slot 1's 2 intact.
        sb.ensure_mapped_for_write(0, 0, 8)
        sb.ensure_mapped_for_write(1, 0, 8)
        sb.reset_slots([0, 1])
        assert pool.deferred_phys_pages == 4
        backend.fail_unmap_call = backend.unmap_calls + 2
        with pytest.raises(RuntimeError, match="Injected unmap_pages failure"):
            sb.reclaim_deferred_pages([0])
        backend.fail_unmap_call = None
        assert pool.deferred_phys_pages == 3 and sb.deferred_phys_pages == 3

        assert sb.reset_slots([0]) == 1
        assert sb._slot_v_pages[0][0] is None
        assert sb.deferred_page_pairs == 1
        assert sb.deferred_phys_pages == 2
        assert pool.deferred_phys_pages == 2
        assert sb.slot_deferred_pages(1) == (1, 1)

        # 3. Cross-thread `close()` with stranded V subtracts 1 (not 2), preserving `sb_other`'s 2 deferred pages.
        sb_other.ensure_mapped_for_write(0, 0, 8)
        sb_other.reset_slots([0])
        assert pool.deferred_phys_pages == 4
        backend.fail_unmap_call = backend.unmap_calls + 2
        with pytest.raises(RuntimeError, match="Injected unmap_pages failure"):
            sb.reclaim_deferred_pages([1])
        backend.fail_unmap_call = None
        assert pool.deferred_phys_pages == 3  # 1 stranded V on sb + 2 on sb_other

        t = threading.Thread(target=sb.close)
        t.start()
        t.join(timeout=5.0)
        assert pool.deferred_phys_pages == 2
        assert pool.drain_retired_cross_thread() == 1
        assert pool.allocated_phys_pages == 2
        sb_other.close()
        assert pool.deferred_phys_pages == 0 and pool.allocated_phys_pages == 0


def test_strict_stdlib_int_validation_rejects_np_bool_float_str_and_accepts_np_int64() -> None:
    backend = _MockSparseBackend()
    for bad in (True, False, np.bool_(True), np.bool_(False), 1.5, 2.0, "4", "abc"):
        with pytest.raises(ValueError, match="must be an int"):
            SparseKvPagePool(max_phys_pages=16, deferred_unmap_low_watermark=bad, backend=backend)  # type: ignore[arg-type]

    with SparseKvPagePool(
        max_phys_pages=16, deferred_unmap_low_watermark=np.int64(4), backend=backend  # type: ignore[arg-type]
    ) as pool:
        assert pool.deferred_unmap_low_watermark == 4
        assert type(pool.deferred_unmap_low_watermark) is int
        for bad in (True, np.bool_(True), 1.5, "4"):
            with pytest.raises(ValueError, match="must be an int"):
                pool.deferred_unmap_low_watermark = bad  # type: ignore[assignment]
            with pytest.raises(ValueError, match="must be an int"):
                pool.reclaim_deferred_pages(target_free_pages=bad)  # type: ignore[arg-type]
        pool.deferred_unmap_low_watermark = np.int64(2)  # type: ignore[assignment]
        assert pool.deferred_unmap_low_watermark == 2 and type(pool.deferred_unmap_low_watermark) is int
        assert pool.reclaim_deferred_pages(target_free_pages=np.int64(8)) == 0  # type: ignore[arg-type]

        bid, _, _ = pool.alloc_virtual_buffer(4)
        for bad in (True, np.bool_(True), np.bool_(False), 1.5, "0"):
            with pytest.raises(ValueError, match="unmap_pages"):
                pool.unmap_pages(bad, [0])  # type: ignore[arg-type]
            with pytest.raises(ValueError, match="unmap_pages"):
                pool.unmap_pages(bid, [bad])  # type: ignore[list-item]
        assert backend.unmap_calls == 0 and backend.begin_unmap_fences == 0

        pool.unmap_pages(np.int64(bid), [np.int64(0), np.int64(3)])  # type: ignore[arg-type,list-item]
        assert backend.unmap_calls == 1 and backend.begin_unmap_fences == 1


def test_layer_group_empty_duplicate_and_heterogeneous_reset_atomicity() -> None:
    backend = _MockSparseBackend()
    empty_grp = SparseKvLayerGroup([])
    assert empty_grp.is_hoistable is False
    assert empty_grp.ensure_mapped_batch_for_write([0], [0], 1) == 0
    assert empty_grp.reset_slots([0]) == 0
    assert empty_grp.reclaim_deferred_pages() == 0

    with SparseKvPagePool(
        max_phys_pages=32, slab_pages=8, deferred_unmap_low_watermark=0, backend=backend
    ) as pool, SparseKvPagePool(
        max_phys_pages=32, slab_pages=8, deferred_unmap_low_watermark=0, backend=backend
    ) as pool_b:
        sb4 = SparseKvSlotBuffer(pool, b_slots=4, cap=32, n_kv=4, head_dim=256)
        sb2 = SparseKvSlotBuffer(pool, b_slots=2, cap=32, n_kv=4, head_dim=256)
        sb2_other = SparseKvSlotBuffer(pool_b, b_slots=2, cap=32, n_kv=4, head_dim=256)

        # Duplicate layers in group: reclaim_deferred_pages emits exact 1 K + 1 V unmap call (2 total, not 4).
        sb4.ensure_mapped_for_write(0, 0, 8)
        sb4.reset_slots([0])
        dup_grp = SparseKvLayerGroup([sb4, sb4])
        u_before = backend.unmap_calls
        bf_before = backend.begin_unmap_fences
        assert dup_grp.reclaim_deferred_pages() == 2
        assert backend.unmap_calls == u_before + 2
        assert backend.begin_unmap_fences == bf_before + 1
        assert pool.deferred_phys_pages == 0

        # Direct pool helper deduplicates `(id(sb), sid, lp)` even across duplicate targets and slot_ids.
        sb4.ensure_mapped_for_write(0, 0, 8)
        sb4.reset_slots([0])
        u_before = backend.unmap_calls
        with pool._lock:
            freed = pool._reclaim_deferred_from_buffers_locked(
                [(sb4, [0, 0]), (sb4, [0])], target_free_pages=None, deferred_fence=False
            )
        assert freed == 2 and backend.unmap_calls == u_before + 2

        # Heterogeneous group reset_slots with OOB sid on layer 1 MUST NOT partially mutate layer 0.
        sb4.ensure_mapped_for_write(3, 0, 8)
        sb2.ensure_mapped_for_write(0, 0, 8)
        sb2_other.ensure_mapped_for_write(0, 0, 8)
        for het_grp in (SparseKvLayerGroup([sb4, sb2]), SparseKvLayerGroup([sb4, sb2_other])):
            assert het_grp.is_hoistable is False
            u_before = backend.unmap_calls
            bf_before = backend.begin_unmap_fences
            with pytest.raises(ValueError, match="out of bounds"):
                het_grp.reset_slots([3], force_unmap=True)
            assert sb4.slot_mapped_pages(3) == (1, 1)
            assert sb4.slot_deferred_pages(3) == (0, 0)
            assert (sb4._slot_writable_page_lo[3], sb4._slot_mapped_page_hi[3]) == (0, 1)
            assert backend.unmap_calls == u_before and backend.begin_unmap_fences == bf_before

        sb4.close()
        sb2.close()
        sb2_other.close()


def test_reset_slots_after_pool_close_fails_closed_without_mutation() -> None:
    backend = _MockSparseBackend()
    pool = SparseKvPagePool(max_phys_pages=16, slab_pages=8, deferred_unmap_low_watermark=0, backend=backend)
    sb = SparseKvSlotBuffer(pool, b_slots=2, cap=32, n_kv=4, head_dim=256)
    sb.ensure_mapped_for_write(0, 0, 8)
    kp0 = sb._slot_k_pages[0][0]
    pool.close()
    assert pool.deferred_phys_pages == 0
    assert sb.needs_unmap_on_reset([0]) is False
    with pytest.raises(RuntimeError, match="SparseKvPagePool is closed"):
        sb.reset_slots([0])
    assert pool.deferred_phys_pages == 0
    assert sb._slot_k_pages[0][0] == kp0
    sb.close()
    assert sb.reset_slots([0]) == 0


def test_alloc_pressure_reclaim_reuses_emptied_slab_without_churn() -> None:
    backend = _MockSparseBackend()
    # 1. Single slab emptied by pressure reclaim is immediately reused (zero `release_slab` churn).
    with SparseKvPagePool(
        max_phys_pages=4, slab_pages=4, keep_warm_slabs=0, deferred_unmap_low_watermark=0, backend=backend
    ) as pool:
        sb = SparseKvSlotBuffer(pool, b_slots=1, cap=32, n_kv=4, head_dim=256)
        sb.ensure_mapped_for_write(0, 0, 16)  # 4 pages -> fills slab 0
        sb.reset_slots([0])  # deferred
        assert pool.has_uncommitted_fence is False
        assert pool.allocated_slab_count == 1
        backend.events.clear()
        fresh = pool.alloc_pages(4)
        assert len(fresh) == 4
        assert not any(ev[0] == "release_slab" for ev in backend.events)
        assert pool.slabs_reclaimed_total == 0
        assert pool.allocated_slab_count == 1
        assert pool.deferred_phys_pages == 0
        pool.release_pages(fresh)
        sb.close()

    # 2. Two slabs emptied by pressure reclaim for 1 K/V pair: slab 0 reused, only slab 1 released.
    with SparseKvPagePool(
        max_phys_pages=8, slab_pages=4, keep_warm_slabs=0, deferred_unmap_low_watermark=6, backend=backend
    ) as pool:
        sb = SparseKvSlotBuffer(pool, b_slots=1, cap=64, n_kv=4, head_dim=256)
        sb.ensure_mapped_for_write(0, 0, 32)  # 8 pages -> fills slabs 0 & 1
        sb.reset_slots([0], force_unmap=False)  # free=0 < 6 -> unmaps immediately, so temporarily lower wm
        pool.deferred_unmap_low_watermark = 0
        sb.ensure_mapped_for_write(0, 0, 32)  # 8 pages -> slabs 0 & 1
        sb.reset_slots([0])  # all 8 deferred
        pool.deferred_unmap_low_watermark = 6
        backend.events.clear()
        rel_before = pool.slabs_reclaimed_total
        kp, vp = pool.alloc_kv_pages(1)  # target = 2 + 6 = 8 -> reclaims both slabs, reuses slab 0
        assert len(kp) == 1 and len(vp) == 1
        assert pool.slabs_reclaimed_total == rel_before + 1
        assert pool.allocated_slab_count == 1
        released_ids = [ev[1] for ev in backend.events if ev[0] == "release_slab"]
        assert released_ids == [1]
        pool.release_pages(kp + vp)
        sb.close()

    # 3. OOM after reclaiming deferred pages still flushes empty slabs before raising `MemoryError`.
    with SparseKvPagePool(
        max_phys_pages=8, slab_pages=4, keep_warm_slabs=0, deferred_unmap_low_watermark=0, backend=backend
    ) as pool:
        sb = SparseKvSlotBuffer(pool, b_slots=1, cap=32, n_kv=4, head_dim=256)
        sb.ensure_mapped_for_write(0, 0, 16)  # 4 pages -> slab 0
        sb.reset_slots([0])  # deferred
        with pytest.raises(MemoryError, match="SparseKvPagePool OOM"):
            pool.alloc_pages(10)
        assert pool.allocated_slab_count == 0
        assert pool.slabs_reclaimed_total == 1
        sb.close()


@pytest.mark.parametrize("dtype_name", sorted(skv.VALID_SPARSE_KV_DTYPES))
@pytest.mark.parametrize("single", [True, False])
def test_head_major_page_groups_and_reuse(dtype_name: str, single: bool) -> None:
    backend = _MockSparseBackend()
    with SparseKvPagePool(max_phys_pages=32, backend=backend, deferred_unmap_low_watermark=0) as pool:
        step = SPARSE_PAGE_SIZE_BYTES // (128 * skv.SPARSE_KV_DTYPE_BYTES[dtype_name])
        slot = SparseKvSlotBuffer(
            pool, b_slots=3, cap=2 * step, n_kv=2, head_dim=128,
            dtype_name=dtype_name, layout="b_h_t_d", single_buffer=single,
        )
        count = 1 if single else 2
        assert slot.toks_per_page == step
        assert slot.k_buf.shape == (3, 2, 2 * step, 128)
        assert (slot.v_buf is None) == single
        assert len(pool._vbuf_pages) == count
        assert slot.virtual_reserved_bytes == 12 * count * SPARSE_PAGE_SIZE_BYTES
        assert slot.ensure_mapped_for_write(0, 0, 1) == 2
        table = backend._ctxs[pool._ctx]["vbufs"][slot._k_buf_id]["v2p"]
        assert set(table) == {0, 2}
        assert slot.ensure_mapped_for_write(0, step - 1, step) == 0
        assert slot.alias_prefix_from_slot(0, 1, step) == step
        assert table[0] == table[4] and table[2] == table[6]
        slot.ensure_mapped_for_write(1, step - 1, step + 1)
        assert table[0] != table[4] and table[2] != table[6]
        assert pool.allocated_phys_pages == 6 * count
        k, v = slot.export_prefix_pages(1, step, 2 * step)
        assert len(k) == 2 and len(v) == (0 if single else 2)
        assert slot.map_aliased_pages(2, 0, k, v) == step
        pool.release_pages(k + v)
        assert table[8] == table[5] and table[10] == table[7]
        slot.reset_slots([1, 2])
        assert slot.deferred_phys_pages == pool.deferred_phys_pages
        slot.reset_slots([0])
        assert not slot.needs_unmap_on_reset([0])
        slot.ensure_mapped_for_write(0, 0, 1)
        pool.reclaim_deferred_pages()
        assert slot.deferred_phys_pages == pool.deferred_phys_pages == 0
        assert slot.slot_mapped_pages(0) == (2, 0 if single else 2)
        assert slot.physical_mapped_bytes() == count * 2 * SPARSE_PAGE_SIZE_BYTES
        slot.close()
        assert not pool._vbuf_pages and pool.allocated_phys_pages == 0


def test_head_major_invalid_alias_and_oom_are_atomic() -> None:
    with SparseKvPagePool(max_phys_pages=1, backend=_MockSparseBackend()) as pool:
        slot = SparseKvSlotBuffer(pool, b_slots=1, cap=128, n_kv=2, head_dim=128,
                                  layout="b_h_t_d", single_buffer=True)
        with pytest.raises(ValueError, match="groups"):
            slot.map_aliased_pages(0, 0, [0], [])
        with pytest.raises(ValueError, match="length mismatch"):
            slot.map_aliased_pages(0, 0, [0, 1], [0, 1])
        with pytest.raises(MemoryError):
            slot.ensure_mapped_for_write(0, 0, 1)
        assert not pool.allocated_phys_pages and not slot.physical_mapped_bytes()
        slot.close()


def test_sparse_quantized_append_ragged_oom_preserves_state() -> None:
    mx = pytest.importorskip("mlx.core")
    from fast_shared.kv_quant import QuantizedKVCache

    dtype_map = {
        "uint32": mx.uint32,
        "bfloat16": mx.bfloat16,
        "float16": mx.float16,
    }

    class _MlxMockSparseBackend(_MockSparseBackend):
        def wrap_sparse_buffer(
            self, ctx_ptr: int, buf_id: int, shape: Sequence[int], dtype_name: str
        ) -> Any:
            return mx.zeros(tuple(int(d) for d in shape), dtype=dtype_map[dtype_name])

        def scatter_prefill(
            self,
            k_dst: Any,
            v_dst: Any,
            k_src: Any,
            v_src: Any,
            slot_ids: Any,
            start_pos: int,
            valid_lens: Any = None,
            **_kwargs: Any,
        ) -> tuple[Any, Any]:
            k_out = mx.array(k_dst)
            v_out = mx.array(v_dst)
            sids = slot_ids.tolist() if hasattr(slot_ids, "tolist") else list(slot_ids)
            vlens = None if valid_lens is None else (valid_lens.tolist() if hasattr(valid_lens, "tolist") else list(valid_lens))
            n = int(k_src.shape[2])
            for idx, sid in enumerate(sids):
                vi = n if vlens is None else int(vlens[idx])
                if vi > 0:
                    k_out[sid : sid + 1, :, start_pos : start_pos + vi, :] = k_src[idx : idx + 1, :, :vi, :]
                    v_out[sid : sid + 1, :, start_pos : start_pos + vi, :] = v_src[idx : idx + 1, :, :vi, :]
            return k_out, v_out

    # 1 head, 3 planes (uint32 words + bfloat16 scales + bfloat16 biases), K+V = 6 pages per slot.
    # Budget of 8 pages fits 1 slot (6 pages) but OOMs on 2 slots (12 pages).
    backend = _MlxMockSparseBackend()
    k0 = mx.ones((2, 1, 2, 64), dtype=mx.bfloat16)
    v0 = mx.full((2, 1, 2, 64), 2.0, dtype=mx.bfloat16)

    with SparseKvPagePool(
        max_phys_pages=8, backend=backend, deferred_unmap_low_watermark=0
    ) as pool:
        # 1. Empty ragged cache (bf16_window=False): OOM must roll back cleanly without mutating row_ends.
        cache = QuantizedKVCache(
            bits=8, group_size=64, bf16_window=False, sparse_pool=pool, sparse_capacity=16,
        )
        cache.write_ragged(k0, v0, seq_lens=[0, 0])
        with pytest.raises(MemoryError):
            cache.append_ragged(k0, v0, valid_lengths=[2, 2])
        assert cache.row_ends == [0, 0]
        assert cache.n_sealed == 0 and cache.offset == 0
        assert cache._sparse is None and cache.k_w is None
        assert pool.allocated_phys_pages == 0

        # 2. Retry with 1 active row succeeds at p0=0, then a later 2-row OOM preserves committed row 0 intact.
        cache.append_ragged(k0, v0, valid_lengths=[2, 0])
        assert cache.row_ends == [2, 0] and cache.n_sealed == 2
        k_before, v_before = cache.fetch_dequantized_row(0)
        mx.eval(k_before, v_before)
        assert k_before.shape == (1, 1, 2, 64)
        assert float(mx.max(mx.abs(k_before.astype(mx.float32) - 1.0)).item()) < 0.05
        assert float(mx.max(mx.abs(v_before.astype(mx.float32) - 2.0)).item()) < 0.05

        with pytest.raises(MemoryError):
            cache.append_ragged(k0 * 3.0, v0 * 3.0, valid_lengths=[2, 2])
        assert cache.row_ends == [2, 0] and cache.n_sealed == 2
        assert cache._sparse is not None
        k_after, v_after = cache.fetch_dequantized_row(0)
        mx.eval(k_after, v_after)
        assert np.array_equal(np.asarray(k_before.astype(mx.float32)), np.asarray(k_after.astype(mx.float32)))
        assert np.array_equal(np.asarray(v_before.astype(mx.float32)), np.asarray(v_after.astype(mx.float32)))
        cache.close()
        assert pool.allocated_phys_pages == 0

        # 3. Windowed ragged cache (bf16_window=True): OOM during multi-row seal leaves state untouched.
        wcache = QuantizedKVCache(
            bits=8, group_size=64, bf16_window=True, n_sinks=2, n_hot=2, page_size=2,
            sparse_pool=pool, sparse_capacity=16,
        )
        k_init = mx.ones((2, 1, 4, 64), dtype=mx.bfloat16)
        v_init = mx.full((2, 1, 4, 64), 2.0, dtype=mx.bfloat16)
        wcache.write_ragged(k_init, v_init, seq_lens=[4, 4])
        assert wcache.row_ends == [4, 4] and wcache.row_hot_lens == [2, 2] and wcache.n_sealed == 0
        with pytest.raises(MemoryError):
            wcache.append_ragged(k0 * 5.0, v0 * 5.0, valid_lengths=[2, 2])
        assert wcache.row_ends == [4, 4] and wcache.row_hot_lens == [2, 2] and wcache.n_sealed == 0
        assert wcache._sparse is None and pool.allocated_phys_pages == 0
        wk0, _ = wcache.fetch_dequantized_row(0)
        mx.eval(wk0)
        assert wk0.shape == (1, 1, 4, 64)
        assert float(mx.max(mx.abs(wk0.astype(mx.float32) - 1.0)).item()) == 0.0
        wcache.close()
