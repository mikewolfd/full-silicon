"""Pure-CPU unit tests for Metal 4 Placement Sparse KV page pool, slabs, CoW, aliasing, PrefixTree, and UMA planning.

Runs MLX-free and GPU-free (safe for Linux x86_64/ARM64 CI and `--profile cpu --pausable`).
"""

from __future__ import annotations

from collections.abc import Sequence
import platform
import sys
import threading
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from fast_shared.prefix_tree import PrefixTree, payload_nbytes
from fast_shared.sparse_kv import (
    DEFAULT_SLAB_PAGES,
    SPARSE_PAGE_SIZE_BYTES,
    SPARSE_SCATTER_MSL_SOURCE,
    SparseKvCapabilities,
    SparseKvPagePool,
    SparseKvSlotBuffer,
    SparsePrefixPagesChunk,
    compute_sparse_kv_geometry,
    estimate_sparse_kv_uma_bucket_fit,
    recommended_sparse_kv_budget_bytes,
    validate_use_placement_sparse,
)


class _MockSparseArray:
    """In-memory virtual sparse array backed by `_MockSparseBackend`'s simulated page tables."""

    def __init__(self, backend: _MockSparseBackend, ctx: int, buf_id: int, shape: tuple[int, ...]) -> None:
        self.backend = backend
        self.ctx = ctx
        self.buf_id = buf_id
        self.shape = tuple(shape)
        self.dtype = np.uint16


class _MockSparseBackend:
    """Deterministic pure-CPU Metal 4 placement-sparse simulator enforcing growable slabs, CoW, & fences."""

    def __init__(self, *, page_size_bytes: int = SPARSE_PAGE_SIZE_BYTES, supported: bool = True) -> None:
        self._page_size_bytes = int(page_size_bytes)
        self.supported = bool(supported)
        self._next_ctx = 1
        self._ctxs: dict[int, dict[str, Any]] = {}
        self.begin_unmap_fences = 0
        self.commit_map_fences = 0
        self.alias_fences = 0
        self.alias_fences_eager = 0
        self.cow_copies = 0
        self.events: list[tuple[Any, ...]] = []
        self.fail_cow_chunk: int | None = None
        self.fail_wrap_call: int | None = None
        self._wrap_calls = 0

    def create_ctx(self, max_phys_pages: int, slab_pages: int = DEFAULT_SLAB_PAGES) -> int:
        cid = self._next_ctx
        self._next_ctx += 1
        sp = max(1, min(int(slab_pages), max(1, int(max_phys_pages))))
        self._ctxs[cid] = {
            "max_phys_pages": int(max_phys_pages),
            "slab_pages": sp,
            "allocated_slabs": set(),
            "phys_mem": np.zeros((max(1, int(max_phys_pages)), self._page_size_bytes // 2), dtype=np.uint16),
            "vbufs": {},  # buf_id -> {"n_pages": int, "v2p": dict[int, int]}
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
        return self.supported

    def same_as_default_device(self, ctx_ptr: int) -> bool:
        return True

    def page_size_bytes(self, ctx_ptr: int) -> int:
        return self._page_size_bytes

    def allocated_slab_count(self, ctx_ptr: int) -> int:
        return len(self._ctxs[ctx_ptr]["allocated_slabs"])

    def heap_size_bytes(self, ctx_ptr: int) -> int:
        c = self._ctxs[ctx_ptr]
        sp = c["slab_pages"]
        total_pages = 0
        for s in c["allocated_slabs"]:
            rem = c["max_phys_pages"] - s * sp
            total_pages += min(sp, max(0, rem))
        return total_pages * self._page_size_bytes

    def release_slab(self, ctx_ptr: int, slab_id: int, wait_now: bool) -> int:
        c = self._ctxs[ctx_ptr]
        self.events.append(("release_slab", int(slab_id), bool(wait_now)))
        if int(slab_id) in c["allocated_slabs"]:
            c["allocated_slabs"].discard(int(slab_id))
            return 1
        return 0

    def sweep_reclaims(self, ctx_ptr: int, wait_all: bool) -> int:
        return 0

    def alloc_virtual_buffer(self, ctx_ptr: int, n_pages: int) -> tuple[int, int, int]:
        c = self._ctxs[ctx_ptr]
        bid = c["next_buf"]
        c["next_buf"] += 1
        c["vbufs"][bid] = {"n_pages": int(n_pages), "v2p": {}}
        return bid, 0, 0x100000 + bid * 0x1000

    def release_virtual_buffer(self, ctx_ptr: int, buf_id: int) -> None:
        self.events.append(("release_virtual_buffer", int(buf_id)))
        self._ctxs[ctx_ptr]["vbufs"].pop(buf_id, None)

    def map_pages(
        self, ctx_ptr: int, buf_id: int, vp: Sequence[int], pp: Sequence[int], sync_mode: int
    ) -> None:
        c = self._ctxs[ctx_ptr]
        vb = c["vbufs"][buf_id]
        sp = c["slab_pages"]
        for v, p in zip(vp, pp):
            if v < 0 or v >= vb["n_pages"]:
                raise ValueError(f"virt page {v} out of bounds")
            if p < 0 or p >= c["max_phys_pages"]:
                raise ValueError(f"phys page {p} out of bounds")
            c["allocated_slabs"].add(int(p) // sp)
            vb["v2p"][int(v)] = int(p)
        if sync_mode != 2:
            self.commit_map_fences += 1
        self.events.append(("map_pages", int(buf_id), len(vp), int(sync_mode)))

    def commit_map_fence(self, ctx_ptr: int) -> None:
        self.commit_map_fences += 1
        self.events.append(("commit_map_fence",))

    def begin_unmap_fence(self, ctx_ptr: int) -> None:
        self.begin_unmap_fences += 1
        self.events.append(("begin_unmap_fence",))

    def unmap_pages(self, ctx_ptr: int, buf_id: int, vp: Sequence[int], sync_mode: int) -> None:
        c = self._ctxs[ctx_ptr]
        vb = c["vbufs"][buf_id]
        if sync_mode == 0:
            self.begin_unmap_fences += 1
        for v in vp:
            vb["v2p"].pop(int(v), None)
        if sync_mode != 2:
            self.commit_map_fences += 1
        self.events.append(("unmap_pages", int(buf_id), len(vp), int(sync_mode)))

    def cow_copy_and_remap(
        self,
        ctx_ptr: int,
        buf_id: int,
        src_arr: _MockSparseArray,
        src_vpages: Sequence[int],
        dst_phys_pages: Sequence[int],
        old_phys_pages: Sequence[int] = (),
    ) -> None:
        c = self._ctxs[ctx_ptr]
        vb = c["vbufs"][buf_id]
        sp = c["slab_pages"]
        self.events.append(
            ("cow_copy_and_remap", int(buf_id), list(src_vpages), list(dst_phys_pages), list(old_phys_pages))
        )
        chunk_sz = 64
        remapped = 0
        try:
            for ci, off in enumerate(range(0, len(src_vpages), chunk_sz)):
                if self.fail_cow_chunk is not None and ci == self.fail_cow_chunk:
                    raise RuntimeError(f"Injected CoW failure on chunk {ci}")
                for vp, dp in zip(src_vpages[off : off + chunk_sz], dst_phys_pages[off : off + chunk_sz]):
                    vpi = int(vp)
                    dpi = int(dp)
                    if vpi not in vb["v2p"]:
                        raise RuntimeError(f"Mock CoW fault: src virt page {vpi} unmapped")
                    old_p = vb["v2p"][vpi]
                    c["allocated_slabs"].add(dpi // sp)
                    c["phys_mem"][dpi] = c["phys_mem"][old_p].copy()
                    vb["v2p"][vpi] = dpi
                    self.cow_copies += 1
                    remapped += 1
        except Exception:
            if remapped > 0 and old_phys_pages:
                for vp, op in zip(src_vpages[:remapped], old_phys_pages[:remapped]):
                    vb["v2p"][int(vp)] = int(op)
            raise
        self.begin_unmap_fences += 1
        self.commit_map_fences += 1

    def wrap_sparse_buffer(
        self, ctx_ptr: int, buf_id: int, shape: Sequence[int], dtype_name: str
    ) -> _MockSparseArray:
        self._wrap_calls += 1
        if self.fail_wrap_call is not None and self._wrap_calls == self.fail_wrap_call:
            raise RuntimeError("Injected wrap_sparse_buffer failure")
        return _MockSparseArray(self, ctx_ptr, buf_id, tuple(int(d) for d in shape))

    def _write_slot_tok(
        self, arr: _MockSparseArray, slot: int, pos: int, data_h_d: np.ndarray
    ) -> None:
        c = self._ctxs[arr.ctx]
        vb = c["vbufs"][arr.buf_id]
        _, cap, n_kv, hd = arr.shape
        tok_elems = n_kv * hd
        page_elems = self._page_size_bytes // 2
        toks_per_page = page_elems // tok_elems
        pages_per_slot = cap // toks_per_page
        vpage = slot * pages_per_slot + (pos // toks_per_page)
        if vpage not in vb["v2p"]:
            raise RuntimeError(f"Mock GPU fault: write to unmapped virt page {vpage}")
        ppage = vb["v2p"][vpage]
        off = (pos % toks_per_page) * tok_elems
        c["phys_mem"][ppage, off : off + tok_elems] = data_h_d.reshape(-1).astype(np.uint16)

    def read_slot_slice(self, arr: _MockSparseArray, slot: int, end_tok: int) -> np.ndarray:
        c = self._ctxs[arr.ctx]
        vb = c["vbufs"][arr.buf_id]
        _, cap, n_kv, hd = arr.shape
        tok_elems = n_kv * hd
        page_elems = self._page_size_bytes // 2
        toks_per_page = page_elems // tok_elems
        pages_per_slot = cap // toks_per_page
        out = np.zeros((end_tok, n_kv, hd), dtype=np.uint16)
        for pos in range(end_tok):
            vpage = slot * pages_per_slot + (pos // toks_per_page)
            if vpage in vb["v2p"]:
                ppage = vb["v2p"][vpage]
                off = (pos % toks_per_page) * tok_elems
                out[pos] = c["phys_mem"][ppage, off : off + tok_elems].reshape(n_kv, hd)
        return out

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
        b_act, _, s_len, _ = k_src.shape
        for b in range(b_act):
            sid = int(slot_ids[b])
            lim = s_len if valid_lens is None else min(s_len, int(valid_lens[b]))
            for t in range(lim):
                self._write_slot_tok(k_dst, sid, start_pos + t, k_src[b, :, t, :])
                self._write_slot_tok(v_dst, sid, start_pos + t, v_src[b, :, t, :])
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
        b_act, _, s_len, _ = k_src.shape
        for b in range(b_act):
            sid = int(slot_ids[b])
            p0 = int(pos_ids[b])
            for t in range(s_len):
                self._write_slot_tok(k_dst, sid, p0 + t, k_src[b, :, t, :])
                self._write_slot_tok(v_dst, sid, p0 + t, v_src[b, :, t, :])
        return k_dst, v_dst

    def alias_fence(
        self, ctx_ptr: int, a: _MockSparseArray, b: _MockSparseArray
    ) -> tuple[_MockSparseArray, _MockSparseArray]:
        self.alias_fences += 1
        return a, b

    def alias_fence_eager(self, ctx_ptr: int) -> None:
        self.alias_fences_eager += 1


def test_sparse_kv_geometry_and_alignment() -> None:
    tok_b, tpp, cap_al, pps = compute_sparse_kv_geometry(cap=16384, n_kv=4, head_dim=256, dtype_bytes=2)
    assert tok_b == 2048
    assert tpp == 8
    assert cap_al == 16384
    assert pps == 2048

    tok_b2, tpp2, cap_al2, pps2 = compute_sparse_kv_geometry(cap=100, n_kv=2, head_dim=256, dtype_bytes=2)
    assert tok_b2 == 1024
    assert tpp2 == 16
    assert cap_al2 == 112
    assert pps2 == 7

    with pytest.raises(ValueError, match="must evenly divide"):
        compute_sparse_kv_geometry(cap=64, n_kv=3, head_dim=256, dtype_bytes=2)


def test_page_pool_refcounting_aliasing_and_atomic_oom() -> None:
    backend = _MockSparseBackend()
    with SparseKvPagePool(max_phys_pages=16, slab_pages=8, backend=backend) as pool:
        assert pool.allocated_slab_count == 0
        assert pool.allocated_heap_bytes == 0

        p_a = pool.alloc_pages(6)
        assert p_a == [0, 1, 2, 3, 4, 5]
        assert pool.allocated_phys_pages == 6
        assert pool.free_phys_pages == 10

        pool.retain_pages(p_a[:4])
        assert pool.stats()["aliased_phys_pages"] == 4
        assert pool.page_refcount(0) == 2
        assert pool.page_refcount(5) == 1

        # Atomic OOM: requesting more than 10 free pages must fail without leaking.
        with pytest.raises(MemoryError, match="SparseKvPagePool OOM"):
            pool.alloc_pages(11)
        assert pool.free_phys_pages == 10
        assert pool.stats()["oom_rejections"] == 1

        # Release original owner of p_a: aliased pages drop to refcount 1, non-aliased freed.
        freed1 = pool.release_pages(p_a)
        assert freed1 == 2
        assert pool.allocated_phys_pages == 4
        assert pool.stats()["aliased_phys_pages"] == 0
        assert pool.page_refcount(0) == 1

        # Release second owner -> all pages reclaimed.
        freed2 = pool.release_pages(p_a[:4])
        assert freed2 == 4
        assert pool.allocated_phys_pages == 0
        assert pool.free_phys_pages == 16
    assert pool.closed


def test_growable_slabs_lazy_alloc_and_reclaim_cpu() -> None:
    backend = _MockSparseBackend()
    with SparseKvPagePool(max_phys_pages=32, slab_pages=8, keep_warm_slabs=0, backend=backend) as pool:
        sb = SparseKvSlotBuffer(pool, b_slots=2, cap=128, n_kv=4, head_dim=256)
        # Zero physical slabs allocated at pool & slot-buffer creation!
        assert pool.allocated_slab_count == 0
        assert pool.allocated_heap_bytes == 0

        # Map 3 K/V page pairs = 6 pages -> fits inside slab 0 (8 pages).
        sb.ensure_mapped_for_write(0, 0, 24)
        assert pool.allocated_phys_pages == 6
        assert pool.allocated_slab_count == 1
        assert pool.allocated_heap_bytes == 8 * SPARSE_PAGE_SIZE_BYTES

        # Map 3 more K/V page pairs = 6 pages -> spills into slab 1 (total 12 pages, 2 slabs).
        sb.ensure_mapped_for_write(1, 0, 24)
        assert pool.allocated_phys_pages == 12
        assert pool.allocated_slab_count == 2
        assert pool.allocated_heap_bytes == 16 * SPARSE_PAGE_SIZE_BYTES

        # Reset slot 1 -> releases its 6 pages (4 in slab 1, 2 in slab 0) -> slab 1 becomes empty and reclaims!
        sb.reset_slots([1])
        assert pool.allocated_phys_pages == 6
        assert pool.allocated_slab_count == 1

        # Reset slot 0 + explicit trim -> drops cleanly to 0 slabs / 0 B heap!
        sb.reset_slots([0])
        pool.trim_empty_slabs(sync=True)
        assert pool.allocated_phys_pages == 0
        assert pool.allocated_slab_count == 0
        assert pool.allocated_heap_bytes == 0
        sb.close()


def test_slot_buffer_aliasing_true_cow_and_reset_reclamation() -> None:
    backend = _MockSparseBackend()
    # n_kv=4, hd=256 -> 8 toks/page; cap=512 -> 64 pages/slot; b_slots=4 -> 256 virt pages/buf
    with SparseKvPagePool(max_phys_pages=256, slab_pages=64, backend=backend) as pool:
        sb = SparseKvSlotBuffer(pool, b_slots=4, cap=512, n_kv=4, head_dim=256)
        assert sb.toks_per_page == 8
        assert sb.virtual_allocated_bytes == 0
        assert sb.physical_mapped_bytes() == 0

        # Prefill 256-token shared prefix on slot 0 (32 K pages + 32 V pages = 64 phys pages = 1 MiB)
        rng = np.random.default_rng(7)
        k_pfx = rng.integers(1, 65000, size=(1, 4, 256, 256), dtype=np.uint16)
        v_pfx = rng.integers(1, 65000, size=(1, 4, 256, 256), dtype=np.uint16)
        sb.scatter_prefill([0], k_pfx, v_pfx, start_pos=0, slot_ids_arr=[0])
        assert pool.allocated_phys_pages == 64
        assert sb.physical_mapped_bytes() == 64 * SPARSE_PAGE_SIZE_BYTES

        # Alias 256-token prefix from slot 0 onto slot 1 and slot 2 -> ZERO new physical pages!
        n1 = sb.alias_prefix_from_slot(0, 1, 256)
        n2 = sb.alias_prefix_from_slot(0, 2, 256)
        assert n1 == 256 and n2 == 256
        assert pool.allocated_phys_pages == 64
        assert backend.alias_fences == 2
        assert sb.physical_mapped_bytes(deduplicate_aliases=True) == 64 * SPARSE_PAGE_SIZE_BYTES
        assert sb.physical_mapped_bytes(deduplicate_aliases=False) == 3 * 64 * SPARSE_PAGE_SIZE_BYTES

        # Readback parity: slot 1 & slot 2 see bit-exact slot 0 prefix.
        assert np.array_equal(backend.read_slot_slice(sb.k_buf, 1, 256), k_pfx[0].transpose(1, 0, 2))
        assert np.array_equal(backend.read_slot_slice(sb.v_buf, 2, 256), v_pfx[0].transpose(1, 0, 2))

        # True Copy-on-Write (`[MAJOR] #4`):
        # (a) Exact-length prefix hit writes token 255 (inside last shared page [248..256)) on slot 1!
        k_tail = rng.integers(1, 65000, size=(1, 4, 1, 256), dtype=np.uint16)
        v_tail = rng.integers(1, 65000, size=(1, 4, 1, 256), dtype=np.uint16)
        sb.scatter_prefill([1], k_tail, v_tail, start_pos=255, slot_ids_arr=[1])
        assert pool.cow_copies_total == 2  # 1 K page + 1 V page cloned!
        assert pool.allocated_phys_pages == 66  # +2 private pages for slot 1's page 31

        # Untouched tokens [0..255) on slot 1 stay bit-exact; token 255 has new value!
        k1_after = backend.read_slot_slice(sb.k_buf, 1, 256)
        assert np.array_equal(k1_after[:255], k_pfx[0].transpose(1, 0, 2)[:255])
        assert np.array_equal(k1_after[255:256], k_tail[0].transpose(1, 0, 2))
        # Sibling slots 0 & 2 MUST remain 100% untouched!
        assert np.array_equal(backend.read_slot_slice(sb.k_buf, 0, 256), k_pfx[0].transpose(1, 0, 2))
        assert np.array_equal(backend.read_slot_slice(sb.k_buf, 2, 256), k_pfx[0].transpose(1, 0, 2))

        # (b) Mid-page non-aligned write at start_pos=13 (spans page 1 [8..16) and page 2 [16..24)) on slot 1!
        k_mid = rng.integers(1, 65000, size=(1, 4, 5, 256), dtype=np.uint16)
        v_mid = rng.integers(1, 65000, size=(1, 4, 5, 256), dtype=np.uint16)
        sb.scatter_prefill([1], k_mid, v_mid, start_pos=13, slot_ids_arr=[1])
        assert pool.cow_copies_total == 6  # +2 K pages + 2 V pages cloned
        assert pool.allocated_phys_pages == 70
        k1_mid = backend.read_slot_slice(sb.k_buf, 1, 32)
        assert np.array_equal(k1_mid[:13], k_pfx[0].transpose(1, 0, 2)[:13])
        assert np.array_equal(k1_mid[13:18], k_mid[0].transpose(1, 0, 2))
        assert np.array_equal(k1_mid[18:32], k_pfx[0].transpose(1, 0, 2)[18:32])
        assert np.array_equal(backend.read_slot_slice(sb.k_buf, 2, 256), k_pfx[0].transpose(1, 0, 2))

        # Divergent suffix writes at [256..264) allocate private pages for each slot cleanly.
        k_s1 = rng.integers(1, 65000, size=(1, 4, 8, 256), dtype=np.uint16)
        v_s1 = rng.integers(1, 65000, size=(1, 4, 8, 256), dtype=np.uint16)
        k_s2 = rng.integers(1, 65000, size=(1, 4, 8, 256), dtype=np.uint16)
        v_s2 = rng.integers(1, 65000, size=(1, 4, 8, 256), dtype=np.uint16)
        sb.scatter_decode([1], [256], k_s1, v_s1, slot_ids_arr=[1], pos_ids_arr=[256])
        sb.scatter_decode([2], [256], k_s2, v_s2, slot_ids_arr=[2], pos_ids_arr=[256])
        assert pool.allocated_phys_pages == 70 + 4

        # Reset slot 0 & slot 1 -> slot 1's private CoW + tail pages freed; shared prefix alive for slot 2.
        freed_01 = sb.reset_slots([0, 1])
        assert freed_01 == 8  # 6 CoW pages + 2 suffix pages
        assert pool.allocated_phys_pages == 64 + 2
        assert np.array_equal(backend.read_slot_slice(sb.k_buf, 2, 256), k_pfx[0].transpose(1, 0, 2))
        assert np.array_equal(backend.read_slot_slice(sb.k_buf, 2, 264)[256:], k_s2[0].transpose(1, 0, 2))

        # Reset slot 2 -> ALL physical pages freed back to pool.
        freed_2 = sb.reset_slots([2])
        assert freed_2 == 66
        assert pool.allocated_phys_pages == 0
        assert pool.free_phys_pages == 256
        sb.close()


def test_padded_cohort_valid_lens_no_overalloc_cpu() -> None:
    """Padded prefill batches must map and scatter only per-slot active lengths (`[MEDIUM] #10`)."""
    backend = _MockSparseBackend()
    with SparseKvPagePool(max_phys_pages=128, slab_pages=32, backend=backend) as pool:
        sb = SparseKvSlotBuffer(pool, b_slots=2, cap=128, n_kv=4, head_dim=256)
        rng = np.random.default_rng(31)
        k_pad = rng.integers(1, 65000, size=(2, 4, 32, 256), dtype=np.uint16)
        v_pad = rng.integers(1, 65000, size=(2, 4, 32, 256), dtype=np.uint16)
        # Slot 0 has only 8 active tokens (1 page pair), slot 1 has 32 active tokens (4 page pairs).
        sb.ensure_mapped_batch_for_write([0, 1], [0, 0], [8, 32])
        assert sb.slot_mapped_pages(0) == (1, 1)
        assert sb.slot_mapped_pages(1) == (4, 4)
        assert pool.allocated_phys_pages == 10  # 2 + 8, NOT 16!

        sb.scatter_prefill(
            [0, 1],
            k_pad,
            v_pad,
            start_pos=0,
            slot_ids_arr=[0, 1],
            already_mapped=True,
            valid_lens_arr=[8, 32],
        )
        assert np.array_equal(backend.read_slot_slice(sb.k_buf, 0, 8), k_pad[0, :, :8, :].transpose(1, 0, 2))
        assert np.array_equal(backend.read_slot_slice(sb.k_buf, 1, 32), k_pad[1].transpose(1, 0, 2))
        sb.close()


def test_prefix_tree_eviction_duplicate_insert_and_ephemeral_spill_skip() -> None:
    backend = _MockSparseBackend()
    with SparseKvPagePool(max_phys_pages=512, backend=backend) as pool:
        sb = SparseKvSlotBuffer(pool, b_slots=4, cap=512, n_kv=4, head_dim=256)
        rng = np.random.default_rng(19)
        k_a = rng.integers(1, 65000, size=(1, 4, 256, 256), dtype=np.uint16)
        v_a = rng.integers(1, 65000, size=(1, 4, 256, 256), dtype=np.uint16)
        sb.scatter_prefill([0], k_a, v_a, start_pos=0, slot_ids_arr=[0])
        kp_a, vp_a = sb.export_prefix_pages(0, 0, 256)
        chunk_a = SparsePrefixPagesChunk(pool, n_tokens=256, layer_pages={0: (kp_a, vp_a)})
        assert payload_nbytes(chunk_a) == 64 * SPARSE_PAGE_SIZE_BYTES  # 1 MiB
        assert chunk_a._is_ephemeral_gpu_pages is True

        # Attach a mock disk store to verify ephemeral GPU chunks NEVER attempt disk spill!
        disk_puts: list[Any] = []

        class _MockDiskStore:
            entry_count = 0

            def observe(self, *_a: Any, **_kw: Any) -> None:
                pass

            def contains(self, *_a: Any) -> bool:
                return False

            def peek(self, *_a: Any) -> None:
                return None

            def put(self, **kw: Any) -> bool:
                disk_puts.append(kw)
                return True

            def release_session(self, *_a: Any, **_kw: Any) -> int:
                return 0

            def clear(self) -> None:
                pass

            def stats(self) -> dict[str, int]:
                return {
                    "disk_entries": 0,
                    "disk_bytes_held": 0,
                    "disk_byte_budget": 1024,
                    "disk_hits": 0,
                    "disk_misses": 0,
                    "disk_evictions": 0,
                    "disk_corruptions": 0,
                    "disk_writes": 0,
                    "disk_admission_rejects": 0,
                    "written_bytes": 0,
                    "read_bytes": 0,
                }

        # PrefixTree budget holds ONLY 1 chunk (1 MiB) so inserting chunk_b MUST evict chunk_a.
        tree = PrefixTree(chunk_tokens=256, byte_budget=chunk_a.nbytes, disk_store=_MockDiskStore())
        toks_a = list(range(100, 356))
        key_a = tree.insert(parent=None, tokens=toks_a, depth=1, chunk=chunk_a, session_id="sess-a")
        assert key_a is not None
        assert tree.bytes_held == chunk_a.nbytes

        # Duplicate eager insert with identical tokens MUST release the discarded duplicate chunk (`[MEDIUM] #10`)!
        kp_dup, vp_dup = sb.export_prefix_pages(0, 0, 256)
        chunk_dup = SparsePrefixPagesChunk(pool, n_tokens=256, layer_pages={0: (kp_dup, vp_dup)})
        assert pool.page_refcount(kp_a[0]) == 3  # slot 0 + chunk_a + chunk_dup
        key_dup = tree.insert(parent=None, tokens=toks_a, depth=1, chunk=chunk_dup, session_id="sess-a")
        assert key_dup == key_a
        assert chunk_dup.released is True
        assert pool.page_refcount(kp_a[0]) == 2  # slot 0 + chunk_a ONLY!

        # flush_to_disk MUST skip ephemeral SparsePrefixPagesChunk without calling disk_store.put!
        assert tree.flush_to_disk() == 0
        assert disk_puts == []

        # Reset slot 0 -> pages stay pinned (refcount == 1) solely by PrefixTree!
        assert sb.reset_slots([0]) == 0
        assert pool.allocated_phys_pages == 64

        # Restore chunk_a zero-copy into slot 1 via PrefixTree match.
        m = tree.match(toks_a, needs_snapshot=False)
        assert not m.is_empty and m.reused_tokens == 256
        restored_ch: SparsePrefixPagesChunk = m.chunks[0]
        sb.map_aliased_pages(1, 0, restored_ch.layer_pages[0][0], restored_ch.layer_pages[0][1])
        assert pool.allocated_phys_pages == 64
        assert np.array_equal(backend.read_slot_slice(sb.k_buf, 1, 256), k_a[0].transpose(1, 0, 2))

        # Insert chunk_b from slot 2 -> evicts chunk_a (skipping disk spill!) and auto-calls chunk_a.release()!
        k_b = rng.integers(1, 65000, size=(1, 4, 256, 256), dtype=np.uint16)
        v_b = rng.integers(1, 65000, size=(1, 4, 256, 256), dtype=np.uint16)
        sb.scatter_prefill([2], k_b, v_b, start_pos=0, slot_ids_arr=[2])
        kp_b, vp_b = sb.export_prefix_pages(2, 0, 256)
        chunk_b = SparsePrefixPagesChunk(pool, n_tokens=256, layer_pages={0: (kp_b, vp_b)})
        toks_b = list(range(500, 756))
        key_b = tree.insert(parent=None, tokens=toks_b, depth=1, chunk=chunk_b, session_id="sess-b")
        assert key_b is not None
        assert disk_puts == []
        assert chunk_a.released is True
        assert chunk_b.released is False

        # Slot 1 STILL holds chunk_a's physical pages (refcount dropped 2 -> 1, not freed yet!).
        assert pool.allocated_phys_pages == 128
        assert sb.reset_slots([1]) == 64
        assert pool.allocated_phys_pages == 64

        # release_session(evict=True) on sess-b releases chunk_b immediately.
        sb.reset_slots([2])
        assert pool.allocated_phys_pages == 64
        reclaimed = tree.release_session("sess-b", evict=True)
        assert reclaimed == 1
        assert chunk_b.released is True
        assert pool.allocated_phys_pages == 0

        # Verify rollback_keys and clear() also release chunks cleanly.
        sb.scatter_prefill([0], k_a, v_a, start_pos=0, slot_ids_arr=[0])
        kp_c, vp_c = sb.export_prefix_pages(0, 0, 256)
        chunk_c = SparsePrefixPagesChunk(pool, n_tokens=256, layer_pages={0: (kp_c, vp_c)})
        key_c = tree.insert(parent=None, tokens=toks_a, depth=1, chunk=chunk_c)
        assert key_c is not None
        sb.reset_slots([0])
        assert tree.rollback_keys([key_c]) == 1
        assert chunk_c.released is True
        assert pool.allocated_phys_pages == 0

        # Header cache eviction & clear()
        sb.scatter_prefill([0], k_a, v_a, start_pos=0, slot_ids_arr=[0])
        kp_h, vp_h = sb.export_prefix_pages(0, 0, 256)
        chunk_h = SparsePrefixPagesChunk(pool, n_tokens=256, layer_pages={0: (kp_h, vp_h)})
        assert tree.put_header(list(range(16)), chunk_h) is True
        sb.reset_slots([0])
        assert pool.allocated_phys_pages == 64
        tree.clear()
        assert chunk_h.released is True
        assert pool.allocated_phys_pages == 0
        sb.close()


def test_thread_affinity_and_dispatcher_worker_thread_reset_cpu() -> None:
    """GPU stream ops enforce thread affinity while page release is thread-safe; dispatcher resets on worker thread (`[MAJOR] #5`)."""
    backend = _MockSparseBackend()
    with SparseKvPagePool(max_phys_pages=64, backend=backend) as pool:
        sb = SparseKvSlotBuffer(pool, b_slots=2, cap=64, n_kv=4, head_dim=256)
        sb.ensure_mapped_for_write(0, 0, 8)
        assert pool.gpu_thread_id == threading.get_ident()
        kp, vp = sb.export_prefix_pages(0, 0, 8)
        ch = SparsePrefixPagesChunk(pool, n_tokens=8, layer_pages={0: (kp, vp)})

        # Cross-thread GPU op MUST fail closed, while cross-thread chunk.release() succeeds safely!
        cross_err: list[Exception] = []

        def _worker() -> None:
            ch.release()
            try:
                pool.commit_map_fence()
            except Exception as exc:
                cross_err.append(exc)

        t = threading.Thread(target=_worker)
        t.start()
        t.join(timeout=5.0)
        assert ch.released is True
        assert len(cross_err) == 1 and isinstance(cross_err[0], RuntimeError)
        assert "thread-local" in str(cross_err[0])
        sb.close()

    # Verify ContinuousStreamingDispatcher routes reset_backend_cache() & close() onto worker thread!
    from fast_shared.rolling_server import ContinuousStreamingDispatcher, PreparedStreamRequest, SlotStepOutput

    reset_threads: list[int] = []
    step_threads: list[int] = []

    class _ThreadRecordingBackend:
        def prepare_request(self, messages: Any, **kw: Any) -> PreparedStreamRequest:
            return PreparedStreamRequest(prompt_ids=[1, 2], max_tokens=1, temperature=0.0, top_p=1.0, seed=1, prompt_tokens=2)

        def prefill_slots(self, slot_requests: Any) -> dict[int, SlotStepOutput]:
            step_threads.append(threading.get_ident())
            return {
                sid: SlotStepOutput(delta_text="ok", token_ids=(3,), done=True, finish_reason="stop", prompt_tokens=2, completion_tokens=1)
                for sid, _ in slot_requests
            }

        def decode_step_slots(self, active_slot_ids: Any) -> dict[int, SlotStepOutput]:
            return {}

        def release_slot(self, slot_id: int) -> None:
            pass

        def reset_cache(self) -> None:
            reset_threads.append(threading.get_ident())

    disp = ContinuousStreamingDispatcher(backend=_ThreadRecordingBackend(), max_concurrent_streams=2)
    caller_tid = threading.get_ident()
    worker_tid = disp._worker.ident
    assert worker_tid is not None and worker_tid != caller_tid
    events = list(disp.stream_chat("hi", max_tokens=1))
    assert any(ev.get("content") == "ok" for ev in events)
    disp.reset_backend_cache()
    disp.close()
    assert step_threads == [worker_tid]
    assert len(reset_threads) >= 2
    assert all(tid == worker_tid for tid in reset_threads)


def test_validate_use_placement_sparse_and_fail_closed_backends_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fast_shared.rolling_server import (
        ContinuousStreamingDispatcher,
        Qwen3RollingSlotBackend,
        Qwen4RollingSlotBackend,
        build_rolling_slot_backend,
    )

    assert validate_use_placement_sparse(False) is False
    assert validate_use_placement_sparse(True) is True
    assert validate_use_placement_sparse("auto") == "auto"
    assert validate_use_placement_sparse(" AUTO ") == "auto"
    for bad in ("yes", "true", "false", "", 1, 0, None):
        with pytest.raises(ValueError, match="use_placement_sparse"):
            validate_use_placement_sparse(bad)

    # Unsupported backends MUST fail closed when use_placement_sparse=True (`[MEDIUM] #8`).
    gemma_eng = SimpleNamespace(
        model=SimpleNamespace(
            make_slot_cache=lambda *a, **k: None,
            prefill_slots_lazy_lg=lambda *a, **k: None,
            forward_decode_step_slot=lambda *a, **k: None,
        )
    )
    with pytest.raises(RuntimeError, match="Gemma4RollingSlotBackend"):
        build_rolling_slot_backend(gemma_eng, max_slots=2, use_placement_sparse=True)

    # Qwen4RollingSlotBackend supports placement-sparse (`fs-kbvx`), so it fails closed
    # when Metal 4 Placement Sparse is unavailable and constructs cleanly when available.
    qwen4_eng = SimpleNamespace(
        model=SimpleNamespace(make_rolling_cache=lambda *a, **k: None, forward_streams=lambda *a, **k: None)
    )
    unavail_caps = SparseKvCapabilities(
        available=False,
        platform="darwin/arm64",
        supports_placement_sparse=False,
        same_as_default_device=False,
        page_size_bytes=SPARSE_PAGE_SIZE_BYTES,
        mlx_version=None,
        reason="test_unavailable",
    )
    avail_caps = SparseKvCapabilities(
        available=True,
        platform="darwin/arm64",
        supports_placement_sparse=True,
        same_as_default_device=True,
        page_size_bytes=SPARSE_PAGE_SIZE_BYTES,
        mlx_version="0.31.1",
        reason="ok",
    )
    monkeypatch.setattr("fast_shared.rolling_server.probe_sparse_kv_capabilities", lambda: unavail_caps)
    with pytest.raises(RuntimeError, match="Qwen4RollingSlotBackend"):
        build_rolling_slot_backend(qwen4_eng, max_slots=2, use_placement_sparse=True)

    monkeypatch.setattr("fast_shared.rolling_server.probe_sparse_kv_capabilities", lambda: avail_caps)
    q4_be = build_rolling_slot_backend(qwen4_eng, max_slots=2, use_placement_sparse=True)
    assert isinstance(q4_be, Qwen4RollingSlotBackend)
    assert q4_be._use_placement_sparse is True

    gpt_eng = SimpleNamespace(
        model=SimpleNamespace(make_b1_cache=lambda *a, **k: None, forward_b1=lambda *a, **k: None)
    )
    with pytest.raises(RuntimeError, match="GptOssRollingSlotBackend"):
        build_rolling_slot_backend(gpt_eng, max_slots=2, use_placement_sparse=True)

    gen_eng = SimpleNamespace(model=None, generate_chat_stream=lambda *a, **k: iter(()))
    with pytest.raises(RuntimeError, match="StreamingGeneratorSlotBackend"):
        build_rolling_slot_backend(gen_eng, max_slots=2, use_placement_sparse=True)

    with pytest.raises(ValueError, match="use_placement_sparse"):
        ContinuousStreamingDispatcher(engine=gen_eng, max_concurrent_streams=1, use_placement_sparse="yes")  # type: ignore[arg-type]

    # Qwen3 legacy hook missing sparse kwargs MUST fail closed when use_placement_sparse=True.
    legacy_qwen3 = SimpleNamespace(
        model=SimpleNamespace(make_rolling_hybrid_cache=lambda *, b_slots, cap, state_mode: SimpleNamespace(cap=cap)),
        tokenizer=None,
        prefix_tree=None,
    )
    qb = Qwen3RollingSlotBackend(legacy_qwen3, max_slots=2, doc_cap_full=256, use_placement_sparse=True)
    with pytest.raises(RuntimeError, match="does not accept placement-sparse kwargs"):
        qb._ensure_cache(256)


def test_uma_bucket_fit_estimator_and_budget_recommendation() -> None:
    # Exact decimal GB caps + requested `cap` for contiguous KV bytes (`[MAJOR] #3` + `[MINOR]`).
    fit = estimate_sparse_kv_uma_bucket_fit(
        n_full_layers=8,
        b_slots=16,
        cap=16384,
        avg_seq_len=2048,
        shared_prefix_len=1024,
        n_kv=4,
        head_dim=256,
        model_weight_bytes=int(4.5 * (1 << 30)),
        runtime_overhead_bytes=1 << 30,
    )
    assert fit["toks_per_page"] == 8
    assert fit["contiguous_kv_bytes"] == 8 * (1 << 30)  # 8 GiB contiguous
    assert fit["sparse_kv_bytes"] == 1 << 30  # 1 GiB variable-length (-87.5%)
    assert fit["sparse_kv_reduction_pct"] == 87.5
    assert fit["sparse_aliased_kv_reduction_pct"] > 90.0

    by_gb = {row["bucket_gb"]: row for row in fit["buckets"]}
    assert set(by_gb) == {8, 16, 24, 36, 48}
    assert by_gb[16]["policy_cap_bytes"] == 16 * 1_000_000_000 * 78 // 100
    assert by_gb[16]["contiguous_fits"] is False
    assert by_gb[16]["sparse_fits"] is True
    assert by_gb[16]["sparse_aliased_fits"] is True

    # Non-aligned cap uses exact requested cap for contiguous KV bytes.
    fit_unaligned = estimate_sparse_kv_uma_bucket_fit(
        n_full_layers=1, b_slots=1, cap=100, avg_seq_len=50, n_kv=4, head_dim=256
    )
    assert fit_unaligned["contiguous_kv_bytes"] == 2 * 100 * 4 * 256 * 2

    rec = recommended_sparse_kv_budget_bytes(
        n_full_layers=8,
        b_slots=16,
        cap=16384,
        n_kv=4,
        head_dim=256,
        host_ram_bytes=24 * (1 << 30),
        model_and_runtime_bytes=6 * (1 << 30),
    )
    assert rec % SPARSE_PAGE_SIZE_BYTES == 0
    assert rec <= 8 * (1 << 30)

    # Tight UMA headroom MUST NOT be overridden by any artificial floor (`[MAJOR] #3`, `fs-mqw5` Two-Cap).
    uma_16_cap = 16 * 1_000_000_000 * 78 // 100
    wired_16_cap = ((16 << 30) * 72) // 100
    two_cap_16 = min(uma_16_cap, wired_16_cap)
    rec_tight = recommended_sparse_kv_budget_bytes(
        n_full_layers=8,
        b_slots=16,
        cap=16384,
        n_kv=4,
        head_dim=256,
        host_ram_bytes=16 * (1 << 30),
        model_and_runtime_bytes=two_cap_16 - 64 * 1024 * 1024,
    )
    assert rec_tight <= 64 * 1024 * 1024

    # Resident footprint above `wiredPolicyBytes` (even below decimal 78% cap) MUST fail closed.
    with pytest.raises(MemoryError, match="Insufficient UMA headroom"):
        recommended_sparse_kv_budget_bytes(
            n_full_layers=8,
            b_slots=16,
            cap=16384,
            n_kv=4,
            head_dim=256,
            host_ram_bytes=16 * (1 << 30),
            model_and_runtime_bytes=uma_16_cap - 64 * 1024 * 1024,
        )

    with pytest.raises(MemoryError, match="Insufficient UMA headroom"):
        recommended_sparse_kv_budget_bytes(
            n_full_layers=8,
            b_slots=16,
            cap=16384,
            n_kv=4,
            head_dim=256,
            host_ram_bytes=16 * (1 << 30),
            model_and_runtime_bytes=uma_16_cap,
        )


def test_sparse_scatter_and_cow_msl_zero_spill_on_macos() -> None:
    if sys.platform != "darwin" or platform.machine() != "arm64":
        pytest.skip("AGX Metal spill inspection requires macOS Apple Silicon")
    from fast_shared.spill_guard import compile_and_inspect_msl

    for fn_name in (
        "skv_ext_scatter_prefill_u16_v4",
        "skv_ext_scatter_decode_u16_v4",
        "skv_ext_copy_pages_u64",
    ):
        res = compile_and_inspect_msl(SPARSE_SCATTER_MSL_SOURCE, fn_name)
        assert res.compile_ok is True, res.error
        assert res.spill_bytes == 0, f"{fn_name} spilled {res.spill_bytes} B"
        assert res.tg_sram_bytes == 0
        assert res.const_device_violation is False


def test_qwen3_rolling_slot_backend_sparse_forwarding_cpu() -> None:
    from fast_shared.rolling_server import Qwen3RollingSlotBackend

    closed_caches: list[bool] = []
    created_kwargs: list[dict[str, Any]] = []

    class _FakeHybridCache:
        def __init__(self, cap: int, sparse_enabled: bool) -> None:
            self.cap = cap
            self._sparse_enabled = sparse_enabled

        def sparse_kv_stats(self) -> dict[str, Any]:
            return {
                "enabled": self._sparse_enabled,
                "physical_mapped_bytes": 1024 * 1024,
                "virtual_reserved_bytes": 16 * 1024 * 1024,
                "ram_reduction_pct": 93.75,
            }

        def close(self) -> None:
            closed_caches.append(True)

    class _FakeModel:
        def make_rolling_hybrid_cache(self, **kw: Any) -> _FakeHybridCache:
            created_kwargs.append(dict(kw))
            return _FakeHybridCache(cap=int(kw["cap"]), sparse_enabled=bool(kw.get("use_placement_sparse")))

    eng = SimpleNamespace(model=_FakeModel(), tokenizer=None, prefix_tree=None)
    backend = Qwen3RollingSlotBackend(
        eng,
        max_slots=4,
        doc_cap_full=512,
        use_placement_sparse=True,
        sparse_kv_budget_bytes=64 * 1024 * 1024,
    )
    backend._ensure_cache(512)
    assert len(created_kwargs) == 1
    assert created_kwargs[0]["use_placement_sparse"] is True
    assert created_kwargs[0]["sparse_kv_budget_bytes"] == 64 * 1024 * 1024

    st = backend.stats()
    assert st["use_placement_sparse"] is True
    assert st["sparse_kv"]["enabled"] is True
    assert st["sparse_kv"]["ram_reduction_pct"] == 93.75

    backend.reset_cache()
    assert closed_caches == [True]


def test_qwen4_rolling_engine_sparse_plan_and_fail_closed_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    try:
        from fast_qwen4.rolling import FastQwen4RollingEngine
    except Exception as exc:
        pytest.skip(f"fast_qwen4 unavailable in MLX-free env: {exc}")

    fake_layers = [
        SimpleNamespace(is_linear=(i % 4 != 3), self_attn=SimpleNamespace(n_kv_heads=4, head_dim=256))
        for i in range(32)
    ]
    fake_model = SimpleNamespace(
        layers=fake_layers,
        ple_embeddings={},
        _fp32_router=False,
        config=SimpleNamespace(num_key_value_heads=2, head_dim=256),
    )
    fake_engine = SimpleNamespace(model=fake_model, tokenizer=None, prefix_disk_store=None)

    with pytest.raises(ValueError, match="use_placement_sparse"):
        FastQwen4RollingEngine(fake_engine, b_slots=4, use_placement_sparse="yes", resident_weight_gib=4.0)  # type: ignore[arg-type]

    unavail_caps = SparseKvCapabilities(
        available=False,
        platform="darwin/arm64",
        supports_placement_sparse=False,
        same_as_default_device=False,
        page_size_bytes=SPARSE_PAGE_SIZE_BYTES,
        mlx_version=None,
        reason="test_unavailable",
    )
    avail_caps = SparseKvCapabilities(
        available=True,
        platform="darwin/arm64",
        supports_placement_sparse=True,
        same_as_default_device=True,
        page_size_bytes=SPARSE_PAGE_SIZE_BYTES,
        mlx_version="0.31.1",
        reason="ok",
    )

    # Unavailable hardware MUST fail closed when use_placement_sparse=True and report inactive under "auto".
    monkeypatch.setattr("fast_qwen4.rolling.probe_sparse_kv_capabilities", lambda: unavail_caps)
    with pytest.raises(RuntimeError, match="BatchQSAKVCache"):
        FastQwen4RollingEngine(fake_engine, b_slots=4, use_placement_sparse=True, resident_weight_gib=4.0)

    re = FastQwen4RollingEngine(
        fake_engine, b_slots=4, capacity=8192, use_placement_sparse="auto", resident_weight_gib=4.0
    )
    plan = re.sparse_kv_uma_plan(avg_seq_len=1024, shared_prefix_len=512)
    assert plan["active"] is False
    assert plan["hardware_available"] is False
    assert plan["scope"] == "qsa_kv_banks"
    assert plan["uma_fit"]["scope"] == "bf16_kv_banks_only"
    assert plan["n_full_layers"] == 8
    assert plan["n_kv_heads"] == 4
    assert plan["uma_fit"]["sparse_kv_reduction_pct"] == 87.5
    assert plan["uma_fit"]["sparse_aliased_kv_reduction_pct"] > 90.0

    # Available hardware activates QSA placement-sparse cleanly when explicitly requested or under "auto".
    monkeypatch.setattr("fast_qwen4.rolling.probe_sparse_kv_capabilities", lambda: avail_caps)
    re_on = FastQwen4RollingEngine(
        fake_engine, b_slots=4, capacity=8192, use_placement_sparse=True, resident_weight_gib=4.0
    )
    plan_on = re_on.sparse_kv_uma_plan(avg_seq_len=1024, shared_prefix_len=512)
    assert plan_on["active"] is True
    assert plan_on["hardware_available"] is True
    assert plan_on["scope"] == "qsa_kv_banks"
    assert plan_on["uma_fit"]["scope"] == "bf16_kv_banks_only"

    # Zero full-attention layers must report truthful 0 KV bytes rather than clamping to 1 layer.
    linear_only_model = SimpleNamespace(
        layers=[SimpleNamespace(is_linear=True) for _ in range(8)],
        ple_embeddings={},
        _fp32_router=False,
        config=SimpleNamespace(num_key_value_heads=2, head_dim=256),
    )
    re0 = FastQwen4RollingEngine(
        SimpleNamespace(model=linear_only_model, tokenizer=None, prefix_disk_store=None),
        b_slots=2,
        use_placement_sparse="auto",
        resident_weight_gib=1.0,
    )
    plan0 = re0.sparse_kv_uma_plan()
    assert plan0["n_full_layers"] == 0
    assert plan0["uma_fit"]["contiguous_kv_bytes"] == 0
    assert plan0["uma_fit"]["sparse_kv_bytes"] == 0
    assert plan0["uma_fit"]["sparse_kv_reduction_pct"] == 0.0
    assert plan0["uma_fit"]["sparse_aliased_kv_reduction_pct"] == 0.0
    assert plan0["uma_fit"]["buckets"] == []


def test_deferred_fence_never_releases_slab_before_commit_cpu() -> None:
    """`release_slab` MUST never precede `commit_map_fence` when `deferred_fence=True` (`[MAJOR] #1`)."""
    backend = _MockSparseBackend()
    with SparseKvPagePool(max_phys_pages=16, slab_pages=4, keep_warm_slabs=0, backend=backend) as pool:
        slot = SparseKvSlotBuffer(pool, b_slots=2, cap=64, n_kv=4, head_dim=256)
        # 16 tokens -> 2 K + 2 V = 4 pages (fills slab 0 completely).
        slot.ensure_mapped_for_write(0, 0, 16, deferred_fence=False)
        assert pool.allocated_slab_count == 1
        assert pool.has_uncommitted_fence is False

        backend.events.clear()
        pool.begin_unmap_fence()
        assert pool.has_uncommitted_fence is True
        slot.reset_slots([0], deferred_fence=True)
        # Slab is empty logically, but deferred fence is still uncommitted -> MUST NOT release slab yet!
        assert pool.has_uncommitted_fence is True
        assert pool.allocated_slab_count == 1
        assert not any(ev[0] == "release_slab" for ev in backend.events)

        pool.commit_map_fence()
        assert pool.has_uncommitted_fence is False
        assert pool.allocated_slab_count == 0
        commit_idx = next(i for i, ev in enumerate(backend.events) if ev[0] == "commit_map_fence")
        rel_idx = next(i for i, ev in enumerate(backend.events) if ev[0] == "release_slab")
        assert commit_idx < rel_idx
        slot.close()


def test_cross_thread_slot_close_defers_retirement_until_gpu_drain_cpu() -> None:
    """Off-thread `SparseKvSlotBuffer.close()` queues retirement until drained on the GPU thread (`[MAJOR] #2`)."""
    backend = _MockSparseBackend()
    with SparseKvPagePool(max_phys_pages=16, slab_pages=4, keep_warm_slabs=0, backend=backend) as pool:
        slot = SparseKvSlotBuffer(pool, b_slots=2, cap=64, n_kv=4, head_dim=256)
        slot.ensure_mapped_for_write(0, 0, 16, deferred_fence=False)
        assert pool.allocated_phys_pages == 4
        assert pool.allocated_slab_count == 1
        backend.events.clear()

        # Close from a different thread: must NOT emit fence, release pages, release slabs, or free vbufs.
        errs: list[BaseException] = []

        def _off_thread() -> None:
            try:
                slot.close()
                with pytest.raises(RuntimeError, match="bound to MLX GPU thread"):
                    pool.drain_retired_cross_thread()
            except BaseException as exc:
                errs.append(exc)

        t = threading.Thread(target=_off_thread)
        t.start()
        t.join(timeout=5.0)
        assert not errs
        assert pool.pending_cross_thread_retirements == 1
        assert pool.allocated_phys_pages == 4
        assert pool.allocated_slab_count == 1
        assert backend.events == []

        # Drain on owning GPU thread: emits begin_unmap_fence -> unmap -> commit -> release_slab -> vbuf release.
        freed = pool.drain_retired_cross_thread()
        assert freed == 4
        assert pool.pending_cross_thread_retirements == 0
        assert pool.allocated_phys_pages == 0
        assert pool.allocated_slab_count == 0
        kinds = [ev[0] for ev in backend.events]
        assert kinds.index("begin_unmap_fence") < kinds.index("unmap_pages")
        assert kinds.index("unmap_pages") < kinds.index("commit_map_fence")
        assert kinds.index("commit_map_fence") < kinds.index("release_slab")
        assert kinds.count("release_virtual_buffer") == 2


def test_cow_multichunk_partial_failure_rollback_cpu() -> None:
    """Multi-chunk (`>64` pages) CoW failure restores chunk 0 mappings and releases fresh pages (`[MEDIUM] #4`)."""
    backend = _MockSparseBackend()
    with SparseKvPagePool(max_phys_pages=512, slab_pages=256, backend=backend) as pool:
        slot = SparseKvSlotBuffer(pool, b_slots=2, cap=640, n_kv=4, head_dim=256)
        # 70 pages = 560 tokens (exceeds 64-page CoW staging chunk size).
        slot.ensure_mapped_for_write(0, 0, 560, deferred_fence=False)
        slot.alias_prefix_from_slot(0, 1, 560, deferred_fence=False)
        k_old_before = list(slot._slot_k_pages[1][:70])
        v_old_before = list(slot._slot_v_pages[1][:70])
        alloc_before = pool.allocated_phys_pages
        vb_k = backend._ctxs[pool._ctx]["vbufs"][slot._k_buf_id]["v2p"]
        vb_v = backend._ctxs[pool._ctx]["vbufs"][slot._v_buf_id]["v2p"]

        # Fail on chunk 1 (pages 64..69) -> chunk 0..63 must roll back to old_phys_pages!
        backend.fail_cow_chunk = 1
        with pytest.raises(RuntimeError, match="Injected CoW failure on chunk 1"):
            slot.ensure_mapped_for_write(1, 0, 560, deferred_fence=False)
        backend.fail_cow_chunk = None

        assert pool.allocated_phys_pages == alloc_before
        assert list(slot._slot_k_pages[1][:70]) == k_old_before
        assert list(slot._slot_v_pages[1][:70]) == v_old_before
        for lp in range(70):
            assert vb_k[slot._virt_page(1, lp)] == k_old_before[lp]
            assert vb_v[slot._virt_page(1, lp)] == v_old_before[lp]
        slot.close()


def test_release_pages_duplicate_counter_validation_cpu() -> None:
    """`release_pages` aggregates duplicates via `Counter` before mutating refcounts (`[MINOR] #8`)."""
    backend = _MockSparseBackend()
    with SparseKvPagePool(max_phys_pages=8, slab_pages=4, backend=backend) as pool:
        (p,) = pool.alloc_pages(1)
        with pytest.raises(ValueError, match="Cannot release physical page"):
            pool.release_pages([p, p])
        assert pool.page_refcount(p) == 1
        assert pool.allocated_phys_pages == 1

        pool.retain_pages([p])
        assert pool.stats()["aliased_phys_pages"] == 1
        assert pool.release_pages([p, p]) == 1
        assert pool.page_refcount(p) == 0
        assert pool.allocated_phys_pages == 0
        assert pool.stats()["aliased_phys_pages"] == 0


def test_slot_buffer_init_wrap_failure_releases_vbufs_cpu() -> None:
    """Throwing inside `wrap_virtual_buffer` releases both allocated virtual buffers (`[MINOR] #12`)."""
    backend = _MockSparseBackend()
    with SparseKvPagePool(max_phys_pages=16, slab_pages=4, backend=backend) as pool:
        backend.fail_wrap_call = 2
        with pytest.raises(RuntimeError, match="Injected wrap_sparse_buffer failure"):
            SparseKvSlotBuffer(pool, b_slots=1, cap=32, n_kv=4, head_dim=256)
        assert backend._ctxs[pool._ctx]["vbufs"] == {}


def test_ensure_cache_clears_stale_cache_on_grow_failure_cpu() -> None:
    """`_ensure_cache` clears `self._cache` before closing/growing so failed grow leaves `None` (`[MEDIUM] #6`)."""
    from fast_shared.rolling_server import Qwen3RollingSlotBackend

    closed: list[int] = []
    calls = 0

    class _FakeCache:
        def __init__(self, cap: int) -> None:
            self.cap = cap

        def close(self) -> None:
            closed.append(self.cap)

    def _make_cache(**kw: Any) -> _FakeCache:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise MemoryError("grow OOM")
        return _FakeCache(int(kw["cap"]))

    eng = SimpleNamespace(model=SimpleNamespace(make_rolling_hybrid_cache=_make_cache), tokenizer=None, prefix_tree=None)
    qb = Qwen3RollingSlotBackend(eng, max_slots=2, doc_cap_full=256, use_placement_sparse=False)
    qb._ensure_cache(256)
    assert qb._cache is not None
    with pytest.raises(MemoryError, match="grow OOM"):
        qb._ensure_cache(1024)
    assert closed == [256]
    assert qb._cache is None


def test_dispatcher_rejects_sparse_with_explicit_backend_and_closed_reset_cpu() -> None:
    """Reject `use_placement_sparse=True` with explicit `backend=` and keep closed reset non-blocking (`[MINOR] #11`)."""
    from fast_shared.rolling_server import ContinuousStreamingDispatcher, PreparedStreamRequest, SlotStepOutput

    resets = 0

    class _DummyBackend:
        def prepare_request(self, messages: Any, **kw: Any) -> PreparedStreamRequest:
            return PreparedStreamRequest(prompt_ids=[1], max_tokens=1, temperature=0.0, top_p=1.0, seed=0, prompt_tokens=1)

        def prefill_slots(self, slot_requests: Any) -> dict[int, SlotStepOutput]:
            return {}

        def decode_step_slots(self, active_slot_ids: Any) -> dict[int, SlotStepOutput]:
            return {}

        def release_slot(self, slot_id: int) -> None:
            pass

        def reset_cache(self) -> None:
            nonlocal resets
            resets += 1

    with pytest.raises(ValueError, match="explicit `backend=`"):
        ContinuousStreamingDispatcher(backend=_DummyBackend(), max_concurrent_streams=1, use_placement_sparse=True)

    disp = ContinuousStreamingDispatcher(backend=_DummyBackend(), max_concurrent_streams=1)
    disp.close(timeout=5.0)
    # Calling reset_backend_cache after close must return promptly without blocking on _reset_done_ev.
    disp.reset_backend_cache(timeout=1.0)
    assert resets >= 1
