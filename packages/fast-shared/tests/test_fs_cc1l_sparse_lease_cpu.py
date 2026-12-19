"""MLX-free pure-CPU tests for `SparseKvSlotBuffer._mapping_version` & `common_aliased_prefix_tokens` (`fs-cc1l`)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

import pytest

from fast_shared.sparse_kv import (
    DEFAULT_SLAB_PAGES,
    SPARSE_PAGE_SIZE_BYTES,
    SparseKvPagePool,
    SparseKvSlotBuffer,
    defer_pending_zero_flushes,
    restore_sparse_slot_ranges_locked,
    rollback_sparse_targets,
    unmap_sparse_trailing_pages,
)


class _DummyArray:
    def __init__(self, buf_id: int, shape: tuple[int, ...]) -> None:
        self.buf_id = buf_id
        self.shape = shape
        self.dtype = np.uint16


class _LeaseMockBackend:
    """Minimal MLX-free placement-sparse mock backend for CoW lease & mapping_version tests."""

    def __init__(self, *, page_size_bytes: int = SPARSE_PAGE_SIZE_BYTES) -> None:
        self._page_size_bytes = int(page_size_bytes)
        self._next_ctx = 1
        self._ctxs: dict[int, dict[str, Any]] = {}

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
        }
        return cid

    def destroy_ctx(self, ctx_ptr: int) -> None:
        self._ctxs.pop(ctx_ptr, None)

    def destroy_ctx_nosync(self, ctx_ptr: int) -> None:
        self._ctxs.pop(ctx_ptr, None)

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
        return len(c["allocated_slabs"]) * c["slab_pages"] * self._page_size_bytes

    def release_slab(self, ctx_ptr: int, slab_id: int, sync_reclaim: bool) -> None:
        self._ctxs[ctx_ptr]["allocated_slabs"].discard(int(slab_id))

    def sweep_reclaims(self, ctx_ptr: int, sync_wait: bool) -> int:
        return 0

    def synchronize_gpu(self) -> None:
        pass

    def alloc_virtual_buffer(self, ctx_ptr: int, n_pages: int) -> tuple[int, int, int]:
        c = self._ctxs[ctx_ptr]
        bid = c["next_buf"]
        c["next_buf"] += 1
        c["vbufs"][bid] = {"n_pages": int(n_pages), "v2p": {}}
        return bid, 0, 0x100000 + bid * 0x1000

    def release_virtual_buffer(self, ctx_ptr: int, buf_id: int) -> None:
        self._ctxs[ctx_ptr]["vbufs"].pop(int(buf_id), None)

    def map_pages(self, ctx_ptr: int, buf_id: int, vp: Sequence[int], pp: Sequence[int], sync_mode: int) -> None:
        c = self._ctxs[ctx_ptr]
        vb = c["vbufs"][int(buf_id)]
        sp = c["slab_pages"]
        for v, p in zip(vp, pp):
            c["allocated_slabs"].add(int(p) // sp)
            vb["v2p"][int(v)] = int(p)

    def commit_map_fence(self, ctx_ptr: int) -> None:
        pass

    def begin_unmap_fence(self, ctx_ptr: int) -> None:
        pass

    def unmap_pages(self, ctx_ptr: int, buf_id: int, vp: Sequence[int], sync_mode: int) -> None:
        vb = self._ctxs[ctx_ptr]["vbufs"][int(buf_id)]
        for v in vp:
            vb["v2p"].pop(int(v), None)

    def cow_copy_and_remap(
        self, ctx_ptr: int, buf_id: int, arr: Any, vp: Sequence[int], dst_pp: Sequence[int], old_phys_pages: Sequence[int] = ()
    ) -> None:
        c = self._ctxs[ctx_ptr]
        vb = c["vbufs"][int(buf_id)]
        sp = c["slab_pages"]
        for v, p in zip(vp, dst_pp):
            c["allocated_slabs"].add(int(p) // sp)
            vb["v2p"][int(v)] = int(p)

    def wrap_sparse_buffer(self, ctx_ptr: int, buf_id: int, shape: Sequence[int], dtype_name: str) -> _DummyArray:
        return _DummyArray(int(buf_id), tuple(int(d) for d in shape))

    def alias_fence(self, ctx_ptr: int, a: Any, b: Any) -> tuple[Any, Any]:
        return a, b

    def alias_fence_eager(self, ctx_ptr: int) -> None:
        pass

    def zero_pages(
        self, k_dst: Any, v_dst: Any, vpages: Sequence[int], page_size_bytes: int, *, single_buffer: bool = False
    ) -> tuple[Any, Any]:
        return k_dst, v_dst


def test_mapping_version_and_common_aliased_prefix_cow_invalidation() -> None:
    """Every page-table mutation bumps `_mapping_version` and invalidates cached dynamic aliased leases."""
    backend = _LeaseMockBackend()
    pool = SparseKvPagePool(
        max_phys_pages=512,
        slab_pages=64,
        keep_warm_slabs=0,
        deferred_unmap_low_watermark=0,
        backend=backend,
    )
    try:
        # n_kv=4, head_dim=256, bfloat16 => 8 tokens per 16 KiB page (1 page/group).
        sb = SparseKvSlotBuffer(pool, b_slots=6, cap=128, n_kv=4, head_dim=256)
        assert sb.toks_per_page == 8
        assert sb.mapping_version == 0
        assert sb.common_aliased_prefix_tokens([0, 1]) == 0

        # 1. Fresh write into slot 0 [0, 64) bumps mapping_version; unaliased => 0 common aliased tokens.
        v0 = sb.mapping_version
        sb.ensure_mapped_for_write(0, 0, 64)
        assert sb.mapping_version > v0
        assert sb.common_aliased_prefix_tokens([0, 1]) == 0
        assert sb.common_aliased_prefix_tokens([0]) == 0  # B=1 always 0

        # 2. Alias [0, 64) onto slots 1..3 with deferred_fence=True: uncommitted fence MUST return 0!
        v1 = sb.mapping_version
        for sid in (1, 2, 3):
            assert sb.alias_prefix_from_slot(0, sid, 64, deferred_fence=True) == 64
        assert sb.mapping_version > v1
        assert pool.has_uncommitted_fence is True
        assert sb.common_aliased_prefix_tokens([0, 1, 2, 3]) == 0

        # After commit_map_fence(), `_needs_alias_fence` is STILL True so common_aliased_prefix_tokens MUST fail closed!
        pool.commit_map_fence()
        assert pool.has_uncommitted_fence is False
        assert sb._needs_alias_fence is True
        assert sb.common_aliased_prefix_tokens([0, 1, 2, 3]) == 0

        # Only after apply_alias_fence_if_needed() (Metal 4 Invariant #3) does it report 64 aliased tokens & cache hit.
        assert sb.apply_alias_fence_if_needed() is True
        assert sb._needs_alias_fence is False
        assert sb.common_aliased_prefix_tokens([0, 1, 2, 3]) == 64
        assert sb.common_aliased_prefix_tokens([3, 1, 0, 2]) == 64
        assert sb._aliased_prefix_cache is not None
        assert sb._aliased_prefix_cache[0] == sb.mapping_version
        # Duplicate, bool, np.bool_, float, or out-of-bounds slots fail closed to 0.
        assert sb.common_aliased_prefix_tokens([0, 0, 1]) == 0
        assert sb.common_aliased_prefix_tokens([False, True]) == 0
        assert sb.common_aliased_prefix_tokens([np.bool_(False), np.bool_(True)]) == 0
        assert sb.common_aliased_prefix_tokens([0.0, 1.0]) == 0  # type: ignore[list-item]
        assert sb.common_aliased_prefix_tokens([0, 99]) == 0
        # Unaliased slot 4 breaks common prefix -> 0.
        assert sb.common_aliased_prefix_tokens([0, 1, 4]) == 0

        # 3. Private suffix write beyond 64 on all 4 slots keeps [0, 64) aliased!
        v2 = sb.mapping_version
        sb.ensure_mapped_batch_for_write([0, 1, 2, 3], [64, 64, 64, 64], 8)
        assert sb.mapping_version > v2
        assert sb.common_aliased_prefix_tokens([0, 1, 2, 3]) == 64

        # 4. Mid-wave CoW clone at token 24 (page 3) on slot 2 MUST bump mapping_version & shrink lease to 24!
        v3 = sb.mapping_version
        sb.ensure_mapped_for_write(2, 24, 32)
        assert sb.mapping_version > v3
        assert sb.common_aliased_prefix_tokens([0, 1, 2, 3]) == 24
        # Sibling subset excluding slot 2 still shares all 64 tokens.
        assert sb.common_aliased_prefix_tokens([0, 1, 3]) == 64

        # 5. CoW clone at page 0 on slot 0 drops lease for [0, 1, 3] to 0 immediately.
        v4 = sb.mapping_version
        sb.ensure_mapped_for_write(0, 0, 8)
        assert sb.mapping_version > v4
        assert sb.common_aliased_prefix_tokens([0, 1, 3]) == 0
        assert sb.common_aliased_prefix_tokens([1, 3]) == 64

        # 6. Resetting slot 1 bumps mapping_version and drops [1, 3] to 0.
        v5 = sb.mapping_version
        sb.reset_slots([1])
        assert sb.mapping_version > v5
        assert sb.common_aliased_prefix_tokens([1, 3]) == 0

        # 7. Reclaiming deferred pages on slot 4 bumps mapping_version.
        sb.ensure_mapped_for_write(4, 0, 32)
        sb.reset_slots([4])  # deferred
        v6 = sb.mapping_version
        pool.reclaim_deferred_pages()
        assert sb.mapping_version > v6

        # 8. Closing slot buffer bumps mapping_version and returns 0.
        v7 = sb.mapping_version
        sb.close()
        assert sb.mapping_version > v7
        assert sb.common_aliased_prefix_tokens([1, 3]) == 0
    finally:
        pool.close()


def test_external_rollback_restore_unmap_and_cow_error_bump_mapping_version() -> None:
    """Verify all external & exception-rollback page-table mutations bump mapping_version & invalidate leases."""
    backend = _LeaseMockBackend()
    pool = SparseKvPagePool(
        max_phys_pages=512,
        slab_pages=64,
        keep_warm_slabs=0,
        deferred_unmap_low_watermark=0,
        backend=backend,
    )
    try:
        sb = SparseKvSlotBuffer(pool, b_slots=4, cap=128, n_kv=4, head_dim=256)
        sb.ensure_mapped_for_write(0, 0, 64)
        sb.alias_prefix_from_slot(0, 1, 64)
        assert sb.common_aliased_prefix_tokens([0, 1]) == 64

        # A. unmap_sparse_trailing_pages truncates [32, 64) -> bumps mapping_version & shrinks lease to 32.
        v_a = sb.mapping_version
        unmap_sparse_trailing_pages([sb], keep_tokens=32)
        assert sb.mapping_version > v_a
        assert sb.common_aliased_prefix_tokens([0, 1]) == 32

        # B. rollback_sparse_targets (unmap path on slot 1 page 2 -> shrinks lease to 16).
        v_b = sb.mapping_version
        rollback_sparse_targets([(sb, [(1, 2)])], [])
        assert sb.mapping_version > v_b
        assert sb.common_aliased_prefix_tokens([0, 1]) == 16

        # C. restore_sparse_slot_ranges_locked restores prior mapping on slot 1 page 1 -> bumps mapping_version.
        v_c = sb.mapping_version
        with pool._lock:
            restore_sparse_slot_ranges_locked(pool, 1, [(sb, 1, 2, [None], [None], set())])
        assert sb.mapping_version > v_c
        assert sb.common_aliased_prefix_tokens([0, 1]) == 8

        # D. ensure_mapped_batch_for_write CoW rollback on mid-batch exception bumps mapping_version.
        sb.reset_slots([0, 1])
        pool.reclaim_deferred_pages()
        sb.ensure_mapped_for_write(0, 0, 32)
        sb.alias_prefix_from_slot(0, 1, 32)
        assert sb.common_aliased_prefix_tokens([0, 1]) == 32
        orig_map = backend.map_pages

        def _fail_new_map(ctx_ptr: int, buf_id: int, vp: Sequence[int], pp: Sequence[int], sync_mode: int) -> None:
            # Fail on the fresh allocation map for slot 2 (which happens after slot 1's CoW clone).
            if any(int(v) >= 2 * sb.pages_per_slot for v in vp):
                raise RuntimeError("injected map failure after CoW")
            orig_map(ctx_ptr, buf_id, vp, pp, sync_mode)

        backend.map_pages = _fail_new_map  # type: ignore[method-assign]
        v_d = sb.mapping_version
        try:
            with pytest.raises(RuntimeError, match="injected map failure"):
                sb.ensure_mapped_batch_for_write([1, 2], [0, 0], 8)
        finally:
            backend.map_pages = orig_map  # type: ignore[method-assign]
        # Version must have bumped both on CoW and on rollback (at least +2); rollback sets _needs_alias_fence=True,
        # so lease fails closed to 0 until apply_alias_fence_if_needed(), then restores 32-tok alias cleanly.
        assert sb.mapping_version >= v_d + 2
        assert sb._needs_alias_fence is True
        assert sb.common_aliased_prefix_tokens([0, 1]) == 0
        assert sb.apply_alias_fence_if_needed() is True
        assert sb.common_aliased_prefix_tokens([0, 1]) == 32

        # E. Partial V-unmap failure inside reclaim_deferred_pages MUST still bump mapping_version & clear cache!
        sb.ensure_mapped_for_write(2, 0, 16)
        sb.reset_slots([2])  # deferred (refcount==1, low_watermark=0)
        assert sb.common_aliased_prefix_tokens([0, 1]) == 32  # warm _aliased_prefix_cache
        assert sb._aliased_prefix_cache is not None
        orig_unmap = backend.unmap_pages

        def _fail_v_unmap(ctx_ptr: int, buf_id: int, vp: Sequence[int], sync_mode: int) -> None:
            if int(buf_id) == sb._v_buf_id:
                raise RuntimeError("injected V unmap failure during deferred reclaim")
            orig_unmap(ctx_ptr, buf_id, vp, sync_mode)

        backend.unmap_pages = _fail_v_unmap  # type: ignore[method-assign]
        v_e = sb.mapping_version
        try:
            with pytest.raises(RuntimeError, match="injected V unmap failure"):
                pool.reclaim_deferred_pages()
        finally:
            backend.unmap_pages = orig_unmap  # type: ignore[method-assign]
        assert sb.mapping_version > v_e
        assert sb._aliased_prefix_cache is None

        # F. Pool close bumps open slot buffer mapping_version, clears cache, and returns 0.
        assert sb.common_aliased_prefix_tokens([0, 1]) == 32
        v_f = sb.mapping_version
        pool.close()
        assert sb.mapping_version > v_f
        assert sb._aliased_prefix_cache is None
        assert sb.common_aliased_prefix_tokens([0, 1]) == 0
    finally:
        pool.close()


def test_common_aliased_prefix_head_major_single_buffer_pending_zero_and_tail_deferred() -> None:
    """Verify `b_h_t_d` head-major, `single_buffer=True`, pending zero pages, and tail deferred capping."""
    backend = _LeaseMockBackend()
    pool = SparseKvPagePool(
        max_phys_pages=1024,
        slab_pages=64,
        keep_warm_slabs=0,
        deferred_unmap_low_watermark=0,
        backend=backend,
    )
    try:
        # 1. Head-major (`layout="b_h_t_d"`, `_pages_per_group == n_kv == 4`) aliasing & CoW shrink.
        sb_hm = SparseKvSlotBuffer(pool, b_slots=4, cap=128, n_kv=4, head_dim=256, layout="b_h_t_d")
        tpp = sb_hm.toks_per_page
        sb_hm.ensure_mapped_for_write(0, 0, 2 * tpp)
        sb_hm.alias_prefix_from_slot(0, 1, 2 * tpp)
        assert sb_hm.common_aliased_prefix_tokens([0, 1]) == 2 * tpp
        # CoW on group 1 shrinks aliased prefix cleanly to group 0 (1 * tpp).
        sb_hm.ensure_mapped_for_write(1, tpp, tpp + 1)
        assert sb_hm.common_aliased_prefix_tokens([0, 1]) == tpp
        sb_hm.close()

        # 2. single_buffer=True always returns 0.
        sb_1b = SparseKvSlotBuffer(pool, b_slots=4, cap=128, n_kv=4, head_dim=256, single_buffer=True)
        sb_1b.ensure_mapped_for_write(0, 0, 32)
        sb_1b.alias_prefix_from_slot(0, 1, 32)
        assert sb_1b.common_aliased_prefix_tokens([0, 1]) == 0
        sb_1b.close()

        # 3. Pending zero pages under defer_pending_zero_flushes fail closed to 0 even after commit_map_fence().
        sb = SparseKvSlotBuffer(pool, b_slots=4, cap=128, n_kv=4, head_dim=256)
        sb.ensure_mapped_for_write(0, 0, 64)
        sb.alias_prefix_from_slot(0, 1, 64)
        assert sb.common_aliased_prefix_tokens([0, 1]) == 64
        with defer_pending_zero_flushes([pool]):
            sb.ensure_mapped_for_write(2, 0, 16, deferred_fence=True)
            pool.commit_map_fence()
            assert pool._has_uncommitted_fence is False
            assert bool(pool._pending_zero_pages) is True
            assert sb.common_aliased_prefix_tokens([0, 1]) == 0
        pool.commit_map_fence()
        assert sb.common_aliased_prefix_tokens([0, 1]) == 64

        # 4. Tail deferred page caps aliased prefix at earliest deferred group via hi_groups (64 -> 24).
        with pool._lock:
            sb._slot_deferred_pages[1].add(3)  # page 3 => token offset 24
            sb._deferred_page_pairs += 1
            sb._bump_mapping_version()
        assert sb.common_aliased_prefix_tokens([0, 1]) == 24
        with pool._lock:
            sb._slot_deferred_pages[1].discard(3)
            sb._deferred_page_pairs = max(0, sb._deferred_page_pairs - 1)
            sb._bump_mapping_version()
        assert sb.common_aliased_prefix_tokens([0, 1]) == 64
        sb.close()
    finally:
        pool.close()
