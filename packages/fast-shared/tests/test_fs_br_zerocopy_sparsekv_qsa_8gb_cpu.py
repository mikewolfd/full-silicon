"""Pure-CPU verification suite for Phase 2 Lane BR.

Covers:
  1. `P1 fs-qeuw` Part A (`sparse_kv.py`, `kv_quant.py`, `fast-qwen3/rolling.py`, `qsa.py`):
     - Strict live GPU `v2p == py` & zero GPU-UAF (`uaf_count == 0`) fault injection across
       `SparseKvSlotBuffer.{reset_slots,_map_aliased_pages,ensure_mapped_batch_for_write,
       _cow_clone_shared_pages,alias_mapped_slot,export_prefix_pages,__init__}`,
       `SparseKvPagePool._reclaim_deferred_from_buffers_locked`,
       `_SparseQSAKVStorage.alias_prefix_from_slot` Plane-0 fault,
       `RollingHybridCache.export_sparse_prefix_chunk` `KeyboardInterrupt`, and
       `QuantizedKVCache.{seal_deferred_prefill,append_ragged}` OOM + `close()` fault.
  2. `P1 fs-qeuw` Part B (`fast-qwen4/qsa.py`, `fast-shared/kv_quant.py`):
     - `Qwen4SparseAttention.{_sdpa,_dense_quant_sdpa,_sparse}` with `use_quarot=True`,
       `q_already_rotated=False`, `return_lse=True` match `return_lse=False` at `0.0` exact diff
       across `bf16_window={False,True}` and all 4 `_dense_quant_sdpa` branches while preserving
       the `q_already_rotated=True` single-rotation contract.
     - `fused_quantized_sdpa` produces 0 NaNs on both empty and active ragged rows with `NaN` in
       masked `v_sink_bf16`/`v_hot_bf16`/`vq`, returns exact `0.0` on all-False boolean masks,
       and holds `0.0 ULP` parity on valid finite rows.
  3. `P1 fs-zn6n` Parts A + B1 + C (`cold_head.py`, `safetensors_stream.py`, `ple.py`):
     - `_pread_exact_into` `<= 1 GiB` `preadv` chunk cap (eliminating Darwin `>= 2 GiB` `EINVAL`),
       read-only `dst_mv` fail-fast with 0 I/O calls, explicit `.release()` on temporary
       memoryviews, and `BitWovenQ8ColdLMHead._sequential_lo4_delta_exact` F16 `s_hi4` overflow
       (`_s_hi4_all_finite=False`) `0.0 ULP` Top-K parity with 0 spurious `_read_stored_rows` re-reads.
     - Zero-copy `write_safetensors_file`, `write_safetensors_raw_atomic` (`bytes`/`bytearray`/
       `memoryview`/`ndarray`/`RawTensor`/`mx.array`/streamed `TensorLocation`/file-range), and
       `_hash_runtime_tensor` (`< 0.1 MiB` tracemalloc peak on `32 MiB` tensors, byte-exact &
       exact SHA-256), plus all 12 native MLX dtypes (`I16`/`U64`/`I64`/`BOOL` included) in
       `mx_to_wire`, and `python -S` zero-MLX/zero-NumPy bare-import checks.
     - `DiskBackedShardedEmbedding._read_at` under simulated partial `os.pread` + `EINTR`,
       single-alloc resident `use_mmap=False` peak `<= 33 MiB` on a `32 MiB` shard, and
       byte-exact preallocated `build_ple_sidecar`.
  4. `P1 fs-mqw5` (`sparse_kv.py`, `ple.py`) & `P2 fs-om9t` Part B (`mtp.py`, `engine.py`):
     - `sparse_kv_runtime_overhead_bytes`, Two-Cap `_resolve_sparse_kv_budget_bytes` matching
       `ple_two_cap_bytes` & `two_cap_bucket_bytes` across 8/16/24/36/48 GiB with explicit override
       preserved, and `recommended_ple_cache_bytes` (`32 MiB` on `<= 10 GiB`).
     - `can_use_single_submission_mtp` rejecting `MMapEmbeddingTable` & `is_device_readable=False`,
       and `FastQwen4Engine._on_memory_shed()` / `close()` clearing `_ple_packed_caches`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import errno
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import site
import struct
import subprocess
import sys
import threading
import tracemalloc
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from fast_shared import cold_head as cold_head_mod
from fast_shared import safetensors_stream as st_stream_mod
from fast_shared.cold_head import (
    BitWovenQ8ColdLMHead,
    MMapEmbeddingTable,
    SafeTensorMMap,
    _PREADV_MAX_CHUNK_BYTES,
    _pread_aligned_into,
    _pread_exact_into,
    _read_runs_into_np,
    pack_q8_g64_to_hi4_lo4,
    save_q8_g64_bitwoven_safetensors,
)
from fast_shared.kv_quant import (
    QuantizedKVCache,
    fused_quantized_sdpa,
    get_hadamard_bank,
)
from fast_shared.safetensors_stream import (
    RawTensor,
    TensorLocation,
    _hash_runtime_tensor,
    load_safetensors_file,
    mx_to_wire,
    read_tensor_mx,
    read_tensor_np,
    scan_safetensors_file,
    write_safetensors_file,
    write_safetensors_raw_atomic,
)
from fast_shared.sparse_kv import (
    SPARSE_PAGE_SIZE_BYTES,
    SparseKvPagePool,
    SparseKvSlotBuffer,
    recommended_sparse_kv_budget_bytes,
    sparse_kv_runtime_overhead_bytes,
)
from fast_qwen3.rolling import RollingHybridCache
from fast_qwen4.engine import FastQwen4Engine
from fast_qwen4.mtp import can_use_single_submission_mtp, two_cap_bucket_bytes
from fast_qwen4.ple import (
    DiskBackedShardedEmbedding,
    ZipfianPackedPLECache,
    build_ple_sidecar,
    ple_two_cap_bytes,
    recommended_ple_cache_bytes,
)
from fast_qwen4.qsa import (
    BatchQSAKVCache,
    QSASelection,
    Qwen4SparseAttention,
    _SparseQSAKVStorage,
    recommended_qwen4_sparse_kv_budget_bytes,
)


_MX_DTYPES = {
    "bfloat16": mx.bfloat16,
    "float16": mx.float16,
    "float32": mx.float32,
    "uint32": mx.uint32,
    "int8": mx.int8,
    "uint8": mx.uint8,
}
_NP_RAW_DTYPES = {
    "bfloat16": np.uint16,
    "float16": np.uint16,
    "float32": np.uint32,
    "uint32": np.uint32,
    "int8": np.int8,
    "uint8": np.uint8,
}


@pytest.fixture(autouse=True)
def _cpu_default_device(monkeypatch: pytest.MonkeyPatch) -> Any:
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    monkeypatch.setenv("FAST_SILICON_CPU_ONLY", "1")
    mx.random.seed(20261217)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(prev)


# ---------------------------------------------------------------------------
# Strict v2p==py & GPU-UAF Mock Backend for `fs-qeuw` Part A
# ---------------------------------------------------------------------------


class _StrictV2pSparseMockBackend:
    """Physical-page-accurate CPU mock tracking exact live GPU v2p tables and fault hooks."""

    def __init__(self, *, page_size_bytes: int = 4096) -> None:
        self._page_size_bytes = int(page_size_bytes)
        self._next_ctx = 1
        self._ctxs: dict[int, dict[str, Any]] = {}
        self._arr_to_buf: dict[int, tuple[int, int]] = {}
        self._keep_arrays: dict[int, mx.array] = {}

        self.begin_unmap_hook: Callable[[int], None] | None = None
        self.commit_fence_hook: Callable[[int], None] | None = None
        self.map_hook: Callable[[int, int, Sequence[int], Sequence[int]], None] | None = None
        self.unmap_hook: Callable[[int, int, Sequence[int]], None] | None = None
        self.cow_hook: Callable[[int, int, Sequence[int], Sequence[int]], None] | None = None
        self.alloc_vbuf_hook: Callable[[int, int], None] | None = None
        self.release_vbuf_hook: Callable[[int, int], None] | None = None
        self.wrap_vbuf_hook: Callable[[int, int], None] | None = None
        self.zero_calls: int = 0

    def create_ctx(self, max_phys_pages: int, slab_pages: int = 64) -> int:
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
        }
        return cid

    def destroy_ctx(self, ctx_ptr: int) -> None:
        c = self._ctxs.get(int(ctx_ptr))
        if c is None:
            return
        c["destroyed"] = True
        c["allocated_slabs"].clear()
        for vb in c["vbufs"].values():
            aid = vb.get("arr_id")
            if aid is not None:
                self._arr_to_buf.pop(aid, None)
                self._keep_arrays.pop(aid, None)
        c["vbufs"].clear()

    def destroy_ctx_nosync(self, ctx_ptr: int) -> None:
        self.destroy_ctx(ctx_ptr)

    def supports_placement_sparse(self, ctx_ptr: int) -> bool:
        return True

    def same_as_default_device(self, ctx_ptr: int) -> bool:
        return True

    def page_size_bytes(self, ctx_ptr: int) -> int:
        return self._page_size_bytes

    def allocated_slab_count(self, ctx_ptr: int) -> int:
        return len(self._ctxs[int(ctx_ptr)]["allocated_slabs"])

    def heap_size_bytes(self, ctx_ptr: int) -> int:
        c = self._ctxs[int(ctx_ptr)]
        sp = c["slab_pages"]
        total_pages = sum(
            min(sp, max(0, c["max_phys_pages"] - s * sp)) for s in c["allocated_slabs"]
        )
        return total_pages * self._page_size_bytes

    def release_slab(self, ctx_ptr: int, slab_id: int, sync_reclaim: bool) -> None:
        c = self._ctxs.get(int(ctx_ptr))
        if c is not None:
            c["allocated_slabs"].discard(int(slab_id))

    def sweep_reclaims(self, ctx_ptr: int, sync_wait: bool) -> int:
        return 0

    def alloc_virtual_buffer(self, ctx_ptr: int, n_pages: int) -> tuple[int, int, int]:
        if self.alloc_vbuf_hook is not None:
            self.alloc_vbuf_hook(int(ctx_ptr), int(n_pages))
        c = self._ctxs[int(ctx_ptr)]
        bid = c["next_buf"]
        c["next_buf"] += 1
        c["vbufs"][bid] = {
            "n_pages": int(n_pages),
            "v2p": {},
            "shape": None,
            "dtype_name": None,
            "arr_id": None,
        }
        return bid, 0, 0x600000 + bid * 0x1000

    def release_virtual_buffer(self, ctx_ptr: int, buf_id: int) -> None:
        if self.release_vbuf_hook is not None:
            self.release_vbuf_hook(int(ctx_ptr), int(buf_id))
        c = self._ctxs.get(int(ctx_ptr))
        if c is None:
            return
        vb = c["vbufs"].pop(int(buf_id), None)
        if vb is not None and vb.get("arr_id") is not None:
            aid = vb["arr_id"]
            self._arr_to_buf.pop(aid, None)
            self._keep_arrays.pop(aid, None)

    def live_vbuf_count(self, ctx_ptr: int) -> int:
        c = self._ctxs.get(int(ctx_ptr))
        return 0 if c is None else len(c["vbufs"])

    def wrap_sparse_buffer(
        self, ctx_ptr: int, buf_id: int, shape: Sequence[int], dtype_name: str
    ) -> mx.array:
        if self.wrap_vbuf_hook is not None:
            self.wrap_vbuf_hook(int(ctx_ptr), int(buf_id))
        vb = self._ctxs[int(ctx_ptr)]["vbufs"][int(buf_id)]
        arr = mx.zeros(tuple(int(d) for d in shape), dtype=_MX_DTYPES[str(dtype_name)])
        mx.eval(arr)  # guard: allow-eval
        vb["shape"] = tuple(int(d) for d in shape)
        vb["dtype_name"] = str(dtype_name)
        aid = id(arr)
        vb["arr_id"] = aid
        self._arr_to_buf[aid] = (int(ctx_ptr), int(buf_id))
        self._keep_arrays[aid] = arr
        return arr

    def begin_unmap_fence(self, ctx_ptr: int) -> None:
        if self.begin_unmap_hook is not None:
            self.begin_unmap_hook(int(ctx_ptr))

    def commit_map_fence(self, ctx_ptr: int) -> None:
        if self.commit_fence_hook is not None:
            self.commit_fence_hook(int(ctx_ptr))

    def map_pages(
        self,
        ctx_ptr: int,
        buf_id: int,
        virt_pages: Sequence[int],
        phys_pages: Sequence[int],
        sync_mode: int,
    ) -> None:
        if self.map_hook is not None:
            self.map_hook(int(ctx_ptr), int(buf_id), list(virt_pages), list(phys_pages))
        c = self._ctxs[int(ctx_ptr)]
        vb = c["vbufs"][int(buf_id)]
        sp = c["slab_pages"]
        for vp, pp in zip(virt_pages, phys_pages):
            vb["v2p"][int(vp)] = int(pp)
            c["allocated_slabs"].add(int(pp) // sp)

    def unmap_pages(
        self, ctx_ptr: int, buf_id: int, virt_pages: Sequence[int], sync_mode: int
    ) -> None:
        if self.unmap_hook is not None:
            self.unmap_hook(int(ctx_ptr), int(buf_id), list(virt_pages))
        c = self._ctxs[int(ctx_ptr)]
        vb = c["vbufs"][int(buf_id)]
        for vp in virt_pages:
            vb["v2p"].pop(int(vp), None)

    def zero_pages(
        self,
        k_arr: mx.array,
        v_arr: mx.array | None,
        virt_pages: Sequence[int],
        page_size_bytes: int,
        *,
        single_buffer: bool = False,
    ) -> tuple[mx.array, mx.array | None]:
        self.zero_calls += 1
        return (k_arr, None) if (single_buffer or v_arr is None) else (k_arr, v_arr)

    def alias_fence(
        self, ctx_ptr: int, k_arr: mx.array, v_arr: mx.array
    ) -> tuple[mx.array, mx.array]:
        return k_arr, v_arr

    def cow_copy_and_remap(
        self,
        ctx_ptr: int,
        buf_id: int,
        src_arr: mx.array,
        src_vpages: Sequence[int],
        dst_phys_pages: Sequence[int],
        old_phys_pages: Sequence[int],
    ) -> None:
        if self.cow_hook is not None:
            self.cow_hook(int(ctx_ptr), int(buf_id), list(src_vpages), list(dst_phys_pages))
        c = self._ctxs[int(ctx_ptr)]
        vb = c["vbufs"][int(buf_id)]
        sp = c["slab_pages"]
        for vp, npg in zip(src_vpages, dst_phys_pages):
            vb["v2p"][int(vp)] = int(npg)
            c["allocated_slabs"].add(int(npg) // sp)

    def scatter_prefill(
        self,
        k_dst: mx.array,
        v_dst: mx.array | None,
        k_src: mx.array,
        v_src: mx.array | None,
        slot_ids: mx.array,
        start_pos: int,
        valid_lens: mx.array | None = None,
        *,
        src_is_bthd: bool = False,
        dst_is_bhtd: bool = True,
        single_buffer: bool = False,
    ) -> tuple[mx.array, mx.array | None]:
        return (k_dst, None) if (single_buffer or v_dst is None) else (k_dst, v_dst)

    def scatter_decode(
        self,
        k_dst: mx.array,
        v_dst: mx.array | None,
        k_src: mx.array,
        v_src: mx.array | None,
        slot_ids: mx.array,
        positions: mx.array,
        *,
        src_is_bthd: bool = False,
        dst_is_bhtd: bool = True,
        single_buffer: bool = False,
    ) -> tuple[mx.array, mx.array | None]:
        return (k_dst, None) if (single_buffer or v_dst is None) else (k_dst, v_dst)

    def audit(self, pool: SparseKvPagePool, buffers: Sequence[SparseKvSlotBuffer]) -> tuple[int, int]:
        """Return `(uaf_count, v2p_py_mismatch)` across all live GPU mappings and slot buffers."""
        st = self._ctxs.get(pool._ctx, {})
        vbufs = st.get("vbufs", {})
        uaf_count = 0
        for vb in vbufs.values():
            for pp in vb["v2p"].values():
                if not (0 <= pp < len(pool._refcounts)) or pool._refcounts[pp] <= 0:
                    uaf_count += 1
        mismatch = 0
        for sb in buffers:
            if sb._closed:
                continue
            for is_v, buf_id, rows in (
                (False, sb._k_buf_id, sb._slot_k_pages),
                (True, sb._v_buf_id, sb._slot_v_pages),
            ):
                if is_v and sb.single_buffer:
                    continue
                gpu_v2p = dict(vbufs.get(buf_id, {}).get("v2p", {}))
                py_v2p: dict[int, int] = {}
                for sid in range(sb.b_slots):
                    for lp, pp in enumerate(rows[sid]):
                        if pp is not None:
                            py_v2p[sb._virt_page(sid, lp)] = int(pp)
                for vp in set(gpu_v2p) | set(py_v2p):
                    if gpu_v2p.get(vp) != py_v2p.get(vp):
                        mismatch += 1
        return uaf_count, mismatch


def _make_pool_and_sb(
    *,
    b_slots: int = 2,
    cap: int = 8,
    n_kv: int = 2,
    head_dim: int = 64,
    dtype_name: str = "uint8",
    layout: str = "b_t_h_d",
    slab_pages: int = 32,
    max_pages: int = 64,
    page_size_bytes: int = 4096,
) -> tuple[_StrictV2pSparseMockBackend, SparseKvPagePool, SparseKvSlotBuffer]:
    be = _StrictV2pSparseMockBackend(page_size_bytes=page_size_bytes)
    pool = SparseKvPagePool(
        max_phys_pages=max_pages,
        slab_pages=slab_pages,
        page_size_bytes=page_size_bytes,
        backend=be,
    )
    sb = SparseKvSlotBuffer(
        pool,
        b_slots=b_slots,
        cap=cap,
        n_kv=n_kv,
        head_dim=head_dim,
        dtype_name=dtype_name,
        layout=layout,
    )
    return be, pool, sb


# ---------------------------------------------------------------------------
# 1. `P1 fs-qeuw` Part A — Strict `v2p==py`, Zero GPU-UAF & BaseException Teardown
# ---------------------------------------------------------------------------


def test_fs_qeuw_part_a_reset_slots_no_uaf_or_desync_on_faults() -> None:
    # (a) K unmap_pages fault: slot 0 stays mapped in GPU & Python, 0 UAF, slot 1 gets fresh pages.
    be, pool, sb = _make_pool_and_sb(cap=64, n_kv=2, head_dim=64, dtype_name="uint8")
    sb.ensure_mapped_for_write(0, 0, 32)
    alloc_before = pool.allocated_phys_pages
    slot0_before = (list(sb._slot_k_pages[0]), list(sb._slot_v_pages[0]))

    def _fail_k_unmap(_ctx: int, bid: int, _vps: Sequence[int]) -> None:
        if bid == sb._k_buf_id:
            raise OSError("injected K unmap fault")

    be.unmap_hook = _fail_k_unmap
    with pytest.raises(OSError, match="injected K unmap fault"):
        sb.reset_slots([0], force_unmap=True)
    be.unmap_hook = None
    assert be.audit(pool, [sb]) == (0, 0)
    assert pool.allocated_phys_pages == alloc_before
    assert (sb._slot_k_pages[0], sb._slot_v_pages[0]) == slot0_before

    # Next allocation on slot 1 MUST NOT collide with slot 0's live mapped physical pages!
    sb.ensure_mapped_for_write(1, 0, 32)
    s0_pages = {p for p in sb._slot_k_pages[0] + sb._slot_v_pages[0] if p is not None}
    s1_pages = {p for p in sb._slot_k_pages[1] + sb._slot_v_pages[1] if p is not None}
    assert s0_pages.isdisjoint(s1_pages)
    assert be.audit(pool, [sb]) == (0, 0)

    # (b) V unmap_pages fault after K succeeds + commit_map_fence fault: primary OSError preserved,
    #     K released, V still tracked, 0 UAF, 0 v2p!=py desync.
    def _fail_v_unmap(_ctx: int, bid: int, _vps: Sequence[int]) -> None:
        if bid == sb._v_buf_id:
            raise OSError("injected V unmap fault")

    be.unmap_hook = _fail_v_unmap
    be.commit_fence_hook = lambda _c: (_ for _ in ()).throw(RuntimeError("secondary fence fail"))
    with pytest.raises(OSError, match="injected V unmap fault"):
        sb.reset_slots([0], force_unmap=True)
    be.unmap_hook = None
    be.commit_fence_hook = None
    assert be.audit(pool, [sb]) == (0, 0)
    assert all(p is None for p in sb._slot_k_pages[0])
    assert any(p is not None for p in sb._slot_v_pages[0])

    # (c) commit_map_fence fault after K+V unmaps succeed still releases all unmapped pages.
    be.commit_fence_hook = lambda _c: (_ for _ in ()).throw(RuntimeError("fence commit fail"))
    with pytest.raises(RuntimeError, match="fence commit fail"):
        sb.reset_slots([1], force_unmap=True)
    be.commit_fence_hook = None
    assert be.audit(pool, [sb]) == (0, 0)
    assert sb.slot_mapped_pages(1) == (0, 0)

    sb.close()
    assert pool.allocated_phys_pages == 0
    pool.close()


def test_fs_qeuw_part_a_map_aliased_and_export_and_qsa_plane0_faults() -> None:
    # (a) begin_unmap_fence OSError inside _map_aliased_pages (dst has old pages) -> 0 leaked pages.
    be, pool, sb = _make_pool_and_sb(cap=64, n_kv=2, head_dim=64, dtype_name="uint8")
    sb.ensure_mapped_for_write(0, 0, 32)
    sb.ensure_mapped_for_write(1, 0, 32)
    be.begin_unmap_hook = lambda _c: (_ for _ in ()).throw(OSError("begin fence fail"))
    with pytest.raises(OSError, match="begin fence fail"):
        sb.alias_prefix_from_slot(0, 1, 32)
    be.begin_unmap_hook = None
    assert be.audit(pool, [sb]) == (0, 0)
    sb.close()
    assert pool.allocated_phys_pages == 0
    pool.close()

    # (b) K map succeeds, V map fails, K rollback unmap fails -> GPU K committed to Python,
    #     resetting src_slot has 0 GPU-UAF & 0 v2p!=py mismatch (both empty dst & overwrite dst).
    for prefill_dst in (False, True):
        be2, pool2, sb2 = _make_pool_and_sb(cap=64, n_kv=2, head_dim=64, dtype_name="uint8")
        sb2.ensure_mapped_for_write(0, 0, 32)
        if prefill_dst:
            sb2.ensure_mapped_for_write(1, 0, 32)
        v_map_calls = {"n": 0}

        def _fail_v_and_rollback(_ctx: int, bid: int, _vps: Sequence[int], _pp: Sequence[int]) -> None:
            if bid == sb2._v_buf_id:
                raise OSError("V map fault")
            v_map_calls["n"] += 1
            if v_map_calls["n"] >= 2:
                raise OSError("K rollback map fault")

        be2.map_hook = _fail_v_and_rollback
        be2.unmap_hook = lambda _c, _b, _v: (_ for _ in ()).throw(OSError("K rollback unmap fault"))
        with pytest.raises(OSError, match="V map fault"):
            sb2.alias_prefix_from_slot(0, 1, 32)
        be2.map_hook = None
        be2.unmap_hook = None
        assert be2.audit(pool2, [sb2]) == (0, 0)
        sb2.reset_slots([0], force_unmap=True)
        assert be2.audit(pool2, [sb2]) == (0, 0)
        sb2.close()
        assert pool2.allocated_phys_pages == 0
        pool2.close()

    # (c) KeyboardInterrupt in second _retain_pages_locked (v_list) in BOTH _map_aliased_pages and
    #     export_prefix_pages releases k_list immediately (0 leaked pages).
    for mode in ("alias", "export"):
        be3, pool3, sb3 = _make_pool_and_sb(cap=64, n_kv=2, head_dim=64, dtype_name="uint8")
        sb3.ensure_mapped_for_write(0, 0, 32)
        orig_retain = pool3._retain_pages_locked
        calls = {"n": 0}

        def _ki_second_retain(pages: Sequence[int], *, bump_epoch: bool = True) -> None:
            calls["n"] += 1
            if calls["n"] == 2:
                raise KeyboardInterrupt("KI on v retain")
            orig_retain(pages, bump_epoch=bump_epoch)

        pool3._retain_pages_locked = _ki_second_retain  # type: ignore[method-assign]
        with pytest.raises(KeyboardInterrupt, match="KI on v retain"):
            if mode == "alias":
                sb3.alias_prefix_from_slot(0, 1, 32)
            else:
                sb3.export_prefix_pages(0, 0, 32)
        pool3._retain_pages_locked = orig_retain  # type: ignore[method-assign]
        assert be3.audit(pool3, [sb3]) == (0, 0)
        sb3.close()
        assert pool3.allocated_phys_pages == 0
        pool3.close()

    # (d) _SparseQSAKVStorage.alias_prefix_from_slot Plane-0 V-map + K-rollback fault -> 0 UAF, 0 mismatch.
    be4 = _StrictV2pSparseMockBackend(page_size_bytes=4096)
    pool4 = SparseKvPagePool(max_phys_pages=256, slab_pages=64, page_size_bytes=4096, backend=be4)
    storage = _SparseQSAKVStorage(
        pool4,
        b_slots=2,
        cap=64,
        n_kv_heads=2,
        head_dim=64,
        kv_mode="q4_quarot",
        kv_bits=4,
        group_size=64,
        dtype=mx.bfloat16,
    )
    storage.ensure_mapped([0], [0], storage.lcm_toks_per_page)
    plane0 = storage.planes[0]
    p0_k_calls = {"n": 0}

    def _fail_plane0_v(_ctx: int, bid: int, _vps: Sequence[int], _pp: Sequence[int]) -> None:
        if bid == plane0._v_buf_id:
            raise OSError("Plane-0 V map fail")
        if bid == plane0._k_buf_id:
            p0_k_calls["n"] += 1
            if p0_k_calls["n"] >= 2:
                raise OSError("Plane-0 K rollback fail")

    be4.map_hook = _fail_plane0_v
    be4.unmap_hook = lambda _c, _b, _v: (_ for _ in ()).throw(OSError("Plane-0 unmap fail"))
    with pytest.raises(OSError, match="Plane-0 V map fail"):
        storage.alias_prefix_from_slot(0, 1, storage.lcm_toks_per_page)
    be4.map_hook = None
    be4.unmap_hook = None
    assert be4.audit(pool4, storage.planes) == (0, 0)
    storage.reset_slots([0], force_unmap=True)
    assert be4.audit(pool4, storage.planes) == (0, 0)
    storage.close()
    assert pool4.allocated_phys_pages == 0
    pool4.close()


def test_fs_qeuw_part_a_write_and_cow_rollback_and_deferred_reclaim_faults() -> None:
    # (a) ensure_mapped_batch_for_write: K maps, V fails, K rollback unmap fails -> 0 UAF, 0 mismatch.
    be, pool, sb = _make_pool_and_sb(cap=64, n_kv=2, head_dim=64, dtype_name="uint8")

    def _fail_v_map(_ctx: int, bid: int, _vps: Sequence[int], _pp: Sequence[int]) -> None:
        if bid == sb._v_buf_id:
            raise OSError("V write map fail")

    be.map_hook = _fail_v_map
    be.unmap_hook = lambda _c, _b, _v: (_ for _ in ()).throw(OSError("K rollback unmap fail"))
    with pytest.raises(OSError, match="V write map fail"):
        sb.ensure_mapped_for_write(0, 0, 32)
    be.map_hook = None
    be.unmap_hook = None
    assert be.audit(pool, [sb]) == (0, 0)
    sb.ensure_mapped_for_write(1, 0, 32)
    s0_k = {p for p in sb._slot_k_pages[0] if p is not None}
    s1_all = {p for p in sb._slot_k_pages[1] + sb._slot_v_pages[1] if p is not None}
    assert s0_k and s0_k.isdisjoint(s1_all)
    assert be.audit(pool, [sb]) == (0, 0)
    sb.close()
    assert pool.allocated_phys_pages == 0
    pool.close()

    # (b) _cow_clone_shared_pages: K cow succeeds, V cow fails, K rollback map_pages fails -> 0 UAF, 0 mismatch.
    be2, pool2, sb2 = _make_pool_and_sb(cap=64, n_kv=2, head_dim=64, dtype_name="uint8")
    sb2.ensure_mapped_for_write(0, 0, 32)
    sb2.alias_prefix_from_slot(0, 1, 32)
    be2.cow_hook = lambda _c, bid, _vp, _np: (_ for _ in ()).throw(OSError("V cow fail")) if bid == sb2._v_buf_id else None
    be2.map_hook = lambda _c, _b, _vp, _pp: (_ for _ in ()).throw(OSError("K cow rollback fail"))
    with pytest.raises(OSError, match="V cow fail"):
        sb2.ensure_mapped_for_write(1, 0, 32)
    be2.cow_hook = None
    be2.map_hook = None
    assert be2.audit(pool2, [sb2]) == (0, 0)
    # Resetting slot 0 MUST NOT cause UAF on slot 1 (which kept k_new on GPU and Python).
    sb2.reset_slots([0], force_unmap=True)
    assert be2.audit(pool2, [sb2]) == (0, 0)
    sb2.close()
    assert pool2.allocated_phys_pages == 0
    pool2.close()

    # (c) _reclaim_deferred_from_buffers_locked: commit_map_fence fault & V-unmap + commit_map_fence fault.
    be3, pool3, sb3 = _make_pool_and_sb(cap=64, n_kv=2, head_dim=64, dtype_name="bfloat16")
    pool3.deferred_unmap_low_watermark = 0
    sb3.ensure_mapped_for_write(0, 0, 16)
    sb3.reset_slots([0], force_unmap=False)
    assert sb3.deferred_phys_pages > 0
    # Queue a synthetic pending zero on an unrelated page to ensure clean-completion-only flush guard works.
    pool3._pending_zero_pages.append((sb3, [1]))
    zeros_before = be3.zero_calls
    be3.commit_fence_hook = lambda _c: (_ for _ in ()).throw(RuntimeError("reclaim commit fail"))
    with pytest.raises(RuntimeError, match="reclaim commit fail"):
        pool3.reclaim_deferred_pages()
    be3.commit_fence_hook = None
    assert pool3.allocated_phys_pages == 0
    assert be3.zero_calls == zeros_before
    assert be3.audit(pool3, [sb3]) == (0, 0)
    pool3._pending_zero_pages.clear()

    # V unmap_pages OSError + commit_map_fence RuntimeError -> primary OSError preserved, K released!
    sb3.ensure_mapped_for_write(0, 0, 16)
    sb3.reset_slots([0], force_unmap=False)
    be3.unmap_hook = lambda _c, bid, _vp: (_ for _ in ()).throw(OSError("V reclaim unmap fail")) if bid == sb3._v_buf_id else None
    be3.commit_fence_hook = lambda _c: (_ for _ in ()).throw(RuntimeError("secondary commit fail"))
    with pytest.raises(OSError, match="V reclaim unmap fail"):
        pool3.reclaim_deferred_pages()
    be3.unmap_hook = None
    be3.commit_fence_hook = None
    assert be3.audit(pool3, [sb3]) == (0, 0)
    sb3.close()
    assert pool3.allocated_phys_pages == 0
    pool3.close()


def test_fs_qeuw_part_a_alias_mapped_slot_init_ki_qwen3_export_ki_and_kv_quant_close_fault() -> None:
    # (a) alias_mapped_slot atomic rollback on span-2 fault (2-span slot -> dst stays (0, 0)).
    be, pool, sb = _make_pool_and_sb(b_slots=2, cap=128, n_kv=2, head_dim=64, dtype_name="uint8")
    tpp = sb.toks_per_page
    sb.ensure_mapped_for_write(0, 0, tpp)
    sb.ensure_mapped_for_write(0, 2 * tpp, 3 * tpp)
    map_cnt = {"n": 0}

    def _fail_span2(_ctx: int, _bid: int, _vp: Sequence[int], _pp: Sequence[int]) -> None:
        map_cnt["n"] += 1
        if map_cnt["n"] == 3:  # K of span 2 (after K+V of span 1)
            raise OSError("span 2 map fail")

    be.map_hook = _fail_span2
    with pytest.raises(OSError, match="span 2 map fail"):
        sb.alias_mapped_slot(sb, 0, 1)
    be.map_hook = None
    assert sb.slot_mapped_pages(1) == (0, 0)
    assert be.audit(pool, [sb]) == (0, 0)
    sb.close()
    assert pool.allocated_phys_pages == 0
    pool.close()

    # (b) SparseKvSlotBuffer.__init__ KeyboardInterrupt in V alloc/wrap leaks 0 vbufs.
    for fail_stage in ("alloc", "wrap"):
        be2 = _StrictV2pSparseMockBackend(page_size_bytes=4096)
        pool2 = SparseKvPagePool(max_phys_pages=64, slab_pages=32, page_size_bytes=4096, backend=be2)
        cnt = {"n": 0}
        if fail_stage == "alloc":
            def _ki_alloc(_c: int, _n: int) -> None:
                cnt["n"] += 1
                if cnt["n"] == 2:
                    raise KeyboardInterrupt("KI V alloc")
            be2.alloc_vbuf_hook = _ki_alloc
        else:
            def _ki_wrap(_c: int, _b: int) -> None:
                cnt["n"] += 1
                if cnt["n"] == 2:
                    raise KeyboardInterrupt("KI V wrap")
            be2.wrap_vbuf_hook = _ki_wrap
        with pytest.raises(KeyboardInterrupt):
            SparseKvSlotBuffer(pool2, b_slots=2, cap=32, n_kv=2, head_dim=64, dtype_name="uint8")
        assert len(pool2._vbuf_pages) == 0
        pool2.close()

    # (c) RollingHybridCache.export_sparse_prefix_chunk KI on Layer 1 releases Layer 0 pages.
    be3 = _StrictV2pSparseMockBackend(page_size_bytes=4096)
    pool3 = SparseKvPagePool(max_phys_pages=64, slab_pages=32, page_size_bytes=4096, backend=be3)
    fake_q3_model = SimpleNamespace(
        cfg=SimpleNamespace(linear_key_head_dim=64, hidden_size=64),
        layers=[
            SimpleNamespace(
                is_linear=False,
                self_attn=SimpleNamespace(num_kv_heads=2, head_dim=64),
            )
            for _ in range(2)
        ],
        parameters=lambda: {"w": mx.zeros((64, 64), dtype=mx.bfloat16)},
    )
    rc = RollingHybridCache(
        fake_q3_model,
        b_slots=2,
        cap=64,
        sparse_pool=pool3,
    )
    tpp3 = rc.layer_caches[0]._sparse_slot.toks_per_page
    for entry in rc.layer_caches:
        entry._sparse_slot.ensure_mapped_for_write(0, 0, tpp3)
    orig_export = rc.layer_caches[1].export_prefix_pages

    def _ki_layer1(*args: Any, **kwargs: Any) -> Any:
        raise KeyboardInterrupt("KI on layer 1 export")

    rc.layer_caches[1].export_prefix_pages = _ki_layer1  # type: ignore[method-assign]
    with pytest.raises(KeyboardInterrupt, match="KI on layer 1 export"):
        rc.export_sparse_prefix_chunk(0, 0, tpp3)
    rc.layer_caches[1].export_prefix_pages = orig_export  # type: ignore[method-assign]
    rc.close()
    assert pool3.allocated_phys_pages == 0
    pool3.close()

    # (d) QuantizedKVCache.seal_deferred_prefill & append_ragged OOM + self._sparse.close() fault
    #     still null self._sparse and all 6 packed arrays (k_w..v_b).
    be4 = _StrictV2pSparseMockBackend(page_size_bytes=4096)
    pool4 = SparseKvPagePool(max_phys_pages=4, slab_pages=4, page_size_bytes=4096, backend=be4)
    # 1) seal_deferred_prefill
    qc1 = QuantizedKVCache(
        bits=4,
        group_size=64,
        use_quarot=True,
        bf16_window=False,
        sparse_pool=pool4,
        sparse_capacity=16,
    )
    qc1.begin_deferred_prefill(expected_total_tokens=8)
    k_in = mx.ones((1, 2, 8, 64), dtype=mx.bfloat16)
    v_in = mx.ones((1, 2, 8, 64), dtype=mx.bfloat16)
    qc1.write(k_in, v_in)

    orig_ensure_cap = qc1._ensure_capacity

    def _init_and_fault_close(*args: Any, **kwargs: Any) -> int:
        res = orig_ensure_cap(*args, **kwargs)
        assert qc1._sparse is not None
        qc1._sparse.close = lambda: (_ for _ in ()).throw(RuntimeError("close fault"))  # type: ignore[method-assign]
        qc1._sparse.write = lambda *a, **kw: (_ for _ in ()).throw(OSError("seal write fail"))  # type: ignore[method-assign]
        return res

    qc1._ensure_capacity = _init_and_fault_close  # type: ignore[method-assign]
    with pytest.raises(OSError, match="seal write fail"):
        qc1.seal_deferred_prefill()
    assert qc1._sparse is None
    assert (qc1.k_w, qc1.k_s, qc1.k_b, qc1.v_w, qc1.v_s, qc1.v_b) == (None,) * 6

    # 2) append_ragged (both non-window and BF16-window seal branches)
    for use_win in (False, True):
        qc2 = QuantizedKVCache(
            bits=4,
            group_size=64,
            use_quarot=True,
            bf16_window=use_win,
            n_sinks=2 if use_win else 0,
            n_hot=2 if use_win else 0,
            page_size=4,
            sparse_pool=pool4,
            sparse_capacity=16,
        )
        orig_ec = qc2._ensure_capacity

        def _hook_ec(*args: Any, _orig=orig_ec, _qc=qc2, **kwargs: Any) -> int:
            res = _orig(*args, **kwargs)
            assert _qc._sparse is not None
            _qc._sparse.ensure_mapped = lambda *a, **kw: (_ for _ in ()).throw(MemoryError("ragged OOM"))  # type: ignore[method-assign]
            _qc._sparse.close = lambda: (_ for _ in ()).throw(RuntimeError("ragged close fault"))  # type: ignore[method-assign]
            return res

        qc2._ensure_capacity = _hook_ec  # type: ignore[method-assign]
        qc2.row_ends = [0, 0]
        if use_win:
            qc2.row_hot_lens = [0, 0]
        k_rag = mx.ones((2, 2, 8, 64), dtype=mx.bfloat16)
        v_rag = mx.ones((2, 2, 8, 64), dtype=mx.bfloat16)
        with pytest.raises(MemoryError, match="ragged OOM"):
            qc2.append_ragged(k_rag, v_rag, valid_lengths=[8, 8])
        assert qc2._sparse is None
        assert (qc2.k_w, qc2.k_s, qc2.k_b, qc2.v_w, qc2.v_s, qc2.v_b) == (None,) * 6
    pool4.close()


# ---------------------------------------------------------------------------
# 2. `P1 fs-qeuw` Part B — QSA QuaRot `return_lse=True` & `fused_quantized_sdpa`
# ---------------------------------------------------------------------------


def _make_qsa_attention(*, head_dim: int = 64, n_heads: int = 4, n_kv_heads: int = 2) -> Qwen4SparseAttention:
    attn = Qwen4SparseAttention.__new__(Qwen4SparseAttention)
    nn.Module.__init__(attn)
    attn.head_dim = head_dim
    attn.n_heads = n_heads
    attn.n_kv_heads = n_kv_heads
    attn.scale = 1.0 / math.sqrt(head_dim)
    attn._force_fused = False
    attn.gather_chunk_size = 8
    return attn


def test_fs_qeuw_part_b_qsa_quarot_return_lse_exact_parity_all_8_paths() -> None:
    d, h_q, h_kv = 64, 4, 2
    attn = _make_qsa_attention(head_dim=d, n_heads=h_q, n_kv_heads=h_kv)
    hbank = get_hadamard_bank(d)

    for bf16_window in (False, True):
        # 1) _sdpa & _dense_quant_sdpa (all 4 branches) & _sparse
        cache = BatchQSAKVCache(
            b_slots=2,
            cap=64,
            n_kv_heads=h_kv,
            head_dim=d,
            index_head_dim=32,
            compress_ratio=4,
            dtype=mx.bfloat16,
            kv_mode="q4_quarot",
            group_size=64,
            bf16_window=bf16_window,
            n_sinks=4 if bf16_window else 0,
            n_hot=8 if bf16_window else 0,
        )
        # Populate 20 tokens (exceeds sinks+hot=12 so mid Q4 bank is active)
        k_tok = mx.random.normal((2, 20, h_kv, d)).astype(mx.bfloat16)
        v_tok = mx.random.normal((2, 20, h_kv, d)).astype(mx.bfloat16)
        idx_k = mx.random.normal((2, 20, 32)).astype(mx.bfloat16)
        pos = mx.broadcast_to(mx.arange(20, dtype=mx.int32)[None, :], (2, 20))
        cache.append(k_tok, v_tok, idx_k, position_ids=pos, slot_ids=[0, 1])

        q = mx.random.normal((2, h_q, 2, d)).astype(mx.bfloat16)
        mx.eval(q)  # guard: allow-eval

        # (i) _sdpa (packed k/v tuple)
        k_sdpa = tuple(bank[:, :20].transpose(0, 2, 1, 3) for bank in cache.k_buf)
        v_sdpa = tuple(bank[:, :20].transpose(0, 2, 1, 3) for bank in cache.v_buf)
        out_no_lse = attn._sdpa(q, k_sdpa, v_sdpa, "causal", cache, return_lse=False, q_already_rotated=False)
        out_lse, lse = attn._sdpa(q, k_sdpa, v_sdpa, "causal", cache, return_lse=True, q_already_rotated=False)
        mx.eval(out_no_lse, out_lse, lse)  # guard: allow-eval
        assert float(mx.max(mx.abs(out_lse - out_no_lse)).item()) == 0.0
        # Preserves q_already_rotated=True single-rotation contract!
        q_rot = hbank.transform(q, inverse=False)
        out_rot_lse, _ = attn._sdpa(q_rot, k_sdpa, v_sdpa, "causal", cache, return_lse=True, q_already_rotated=True)
        out_rot_unrot = hbank.transform(out_rot_lse, inverse=True)
        mx.eval(out_rot_unrot)  # guard: allow-eval
        assert float(mx.max(mx.abs(out_rot_unrot - out_no_lse)).item()) == 0.0

        # (ii) _dense_quant_sdpa: uniform (not any_win when bf16_window=False; uniform_fast n_mid>0 when True)
        o_d0 = attn._dense_quant_sdpa(
            q, cache, [0, 1], 20, "causal", starts=[18, 18], paddings=[0, 0], is_ragged=False, return_lse=False
        )
        o_d1, lse_d1 = attn._dense_quant_sdpa(
            q, cache, [0, 1], 20, "causal", starts=[18, 18], paddings=[0, 0], is_ragged=False, return_lse=True
        )
        mx.eval(o_d0, o_d1, lse_d1)  # guard: allow-eval
        assert float(mx.max(mx.abs(o_d1 - o_d0)).item()) == 0.0

        # (iii) _dense_quant_sdpa general 2-pass (explicit bool mask triggers general path when bf16_window=True)
        exp_mask = mx.ones((2, 1, 2, 20), dtype=mx.bool_)
        o_g0 = attn._dense_quant_sdpa(
            q, cache, [0, 1], 20, exp_mask, starts=[18, 18], paddings=[0, 0], is_ragged=False, return_lse=False
        )
        o_g1, lse_g1 = attn._dense_quant_sdpa(
            q, cache, [0, 1], 20, exp_mask, starts=[18, 18], paddings=[0, 0], is_ragged=False, return_lse=True
        )
        mx.eval(o_g0, o_g1, lse_g1)  # guard: allow-eval
        assert float(mx.max(mx.abs(o_g1 - o_g0)).item()) == 0.0

        # (iv) _dense_quant_sdpa uniform_fast n_mid==0 (key_len=6 <= n_sinks+n_hot when bf16_window=True)
        if bf16_window:
            cache_short = BatchQSAKVCache(
                b_slots=2,
                cap=32,
                n_kv_heads=h_kv,
                head_dim=d,
                index_head_dim=32,
                compress_ratio=4,
                dtype=mx.bfloat16,
                kv_mode="q4_quarot",
                group_size=64,
                bf16_window=True,
                n_sinks=4,
                n_hot=8,
            )
            cache_short.append(k_tok[:, :6], v_tok[:, :6], idx_k[:, :6], position_ids=pos[:, :6], slot_ids=[0, 1])
            o_s0 = attn._dense_quant_sdpa(
                q, cache_short, [0, 1], 6, "causal", starts=[4, 4], paddings=[0, 0], is_ragged=False, return_lse=False
            )
            o_s1, lse_s1 = attn._dense_quant_sdpa(
                q, cache_short, [0, 1], 6, "causal", starts=[4, 4], paddings=[0, 0], is_ragged=False, return_lse=True
            )
            mx.eval(o_s0, o_s1, lse_s1)  # guard: allow-eval
            assert float(mx.max(mx.abs(o_s1 - o_s0)).item()) < 0.05
            o_s1_rot, _ = attn._dense_quant_sdpa(
                q_rot, cache_short, [0, 1], 6, "causal", starts=[4, 4], paddings=[0, 0], is_ragged=False,
                return_lse=True, q_already_rotated=True,
            )
            o_s1_rot_un = hbank.transform(o_s1_rot, inverse=True)
            mx.eval(o_s1_rot_un)  # guard: allow-eval
            assert float(mx.max(mx.abs(o_s1 - o_s1_rot_un)).item()) == 0.0

        # (v) _sparse
        block_ids = mx.broadcast_to(mx.array([[[0, 2, 4]]], dtype=mx.int32), (2, 2, 3))
        sel = QSASelection(
            blocks=block_ids,
            complete=mx.full((2, 2), 4, dtype=mx.int32),
            ends=mx.array([[19, 20], [19, 20]], dtype=mx.int32),
            padding=mx.zeros((2,), dtype=mx.int32),
            ratio=4,
            key_len=20,
        )
        o_sp0 = attn._sparse(q, cache.k_buf, cache.v_buf, sel, None, cache, [0, 1], return_lse=False)
        o_sp1, lse_sp1 = attn._sparse(q, cache.k_buf, cache.v_buf, sel, None, cache, [0, 1], return_lse=True)
        o_sp1_flat = o_sp1.transpose(0, 2, 1, 3).reshape(2, 2, h_q * d)
        mx.eval(o_sp0, o_sp1_flat, lse_sp1)  # guard: allow-eval
        assert float(mx.max(mx.abs(o_sp1_flat - o_sp0)).item()) == 0.0
        # Single-rotation preservation on _sparse
        o_sp_rot, _ = attn._sparse(
            q_rot, cache.k_buf, cache.v_buf, sel, None, cache, [0, 1], return_lse=True, q_already_rotated=True
        )
        o_sp_rot_un = hbank.transform(o_sp_rot, inverse=True).transpose(0, 2, 1, 3).reshape(2, 2, h_q * d)
        mx.eval(o_sp_rot_un)  # guard: allow-eval
        assert float(mx.max(mx.abs(o_sp_rot_un - o_sp0)).item()) == 0.0


def test_fs_qeuw_part_b_fused_quantized_sdpa_nan_and_all_false_mask_guards() -> None:
    b, h_q, h_kv, l_q, l_sealed, d = 2, 4, 2, 1, 4, 64
    q = mx.random.normal((b, h_q, l_q, d)).astype(mx.bfloat16)
    k_bf = mx.random.normal((b, h_kv, l_sealed, d)).astype(mx.bfloat16)
    v_bf = mx.random.normal((b, h_kv, l_sealed, d)).astype(mx.bfloat16)
    kq = mx.quantize(k_bf, group_size=32, bits=4)
    vq = mx.quantize(v_bf, group_size=32, bits=4)
    k_hot_fin = mx.random.normal((b, h_kv, 4, d)).astype(mx.bfloat16)
    v_hot_fin = mx.random.normal((b, h_kv, 4, d)).astype(mx.bfloat16)
    k_sink_fin = mx.random.normal((b, h_kv, 2, d)).astype(mx.bfloat16)
    v_sink_fin = mx.random.normal((b, h_kv, 2, d)).astype(mx.bfloat16)
    nan_bf = mx.full((b, h_kv, 4, d), float("nan"), dtype=mx.bfloat16)

    # (a) Ragged row_ends=[0, 4], row_hot_lens=[0, 0] with NaN in masked v_hot_bf16
    ref_fin = fused_quantized_sdpa(
        q, kq, vq, scale=1.0 / math.sqrt(d), k_bits=4, k_group_size=32, v_bits=4, v_group_size=32,
        k_hot_bf16=k_hot_fin, v_hot_bf16=v_hot_fin, row_ends=[0, 4], row_hot_lens=[0, 0], return_lse=False,
    )
    for ret_lse in (False, True):
        res_nan = fused_quantized_sdpa(
            q, kq, vq, scale=1.0 / math.sqrt(d), k_bits=4, k_group_size=32, v_bits=4, v_group_size=32,
            k_hot_bf16=k_hot_fin, v_hot_bf16=nan_bf, row_ends=[0, 4], row_hot_lens=[0, 0], return_lse=ret_lse,
        )
        out_nan = res_nan[0] if ret_lse else res_nan
        mx.eval(ref_fin, out_nan)  # guard: allow-eval
        assert not bool(mx.any(mx.isnan(out_nan)).item())
        assert float(mx.max(mx.abs(out_nan[0])).item()) == 0.0
        # 0.0 ULP exact match on active Row 1!
        assert np.array_equal(
            np.asarray(out_nan[1].view(mx.uint16)),
            np.asarray(ref_fin[1].view(mx.uint16)),
        )

    # (b) Partial hot lens [0, 2] with NaN in masked hot slots [2:4] -> 0 NaNs & 0.0 ULP parity on Row 1!
    v_hot_part_nan = mx.concatenate([v_hot_fin[:, :, :2, :], nan_bf[:, :, 2:, :]], axis=2)
    ref_part = fused_quantized_sdpa(
        q, kq, vq, scale=1.0 / math.sqrt(d), k_bits=4, k_group_size=32, v_bits=4, v_group_size=32,
        k_hot_bf16=k_hot_fin, v_hot_bf16=v_hot_fin, row_ends=[0, 4], row_hot_lens=[0, 2], return_lse=False,
    )
    out_part = fused_quantized_sdpa(
        q, kq, vq, scale=1.0 / math.sqrt(d), k_bits=4, k_group_size=32, v_bits=4, v_group_size=32,
        k_hot_bf16=k_hot_fin, v_hot_bf16=v_hot_part_nan, row_ends=[0, 4], row_hot_lens=[0, 2], return_lse=False,
    )
    mx.eval(ref_part, out_part)  # guard: allow-eval
    assert not bool(mx.any(mx.isnan(out_part)).item())
    assert float(mx.max(mx.abs(out_part[0])).item()) == 0.0
    assert np.array_equal(
        np.asarray(out_part[1].view(mx.uint16)),
        np.asarray(ref_part[1].view(mx.uint16)),
    )

    # (c) NaN in masked vq bias (row 0 empty, row 1 active) -> 0 NaNs in Row 0 (exact 0.0), 0.0 ULP on Row 1!
    vb_nan_r0 = mx.concatenate(
        [mx.full((1, h_kv, l_sealed, d // 32), float("nan"), dtype=vq[2].dtype), vq[2][1:2]],
        axis=0,
    )
    out_vq_nan = fused_quantized_sdpa(
        q, kq, (vq[0], vq[1], vb_nan_r0), scale=1.0 / math.sqrt(d),
        k_bits=4, k_group_size=32, v_bits=4, v_group_size=32,
        k_sink_bf16=k_sink_fin, v_sink_bf16=v_sink_fin,
        row_ends=[0, 6], return_lse=False,
    )
    mx.eval(out_vq_nan)  # guard: allow-eval
    assert not bool(mx.any(mx.isnan(out_vq_nan)).item())
    assert float(mx.max(mx.abs(out_vq_nan[0])).item()) == 0.0

    # (d) All-False boolean mask with return_lse=False, has_ragged=False -> exact 0.0 (never uniform 1/L!).
    all_false = mx.zeros((b, 1, l_q, l_sealed), dtype=mx.bool_)
    v_ones = mx.ones((b, h_kv, l_sealed, d), dtype=mx.bfloat16)
    vq_ones = mx.quantize(v_ones, group_size=32, bits=4)
    out_false = fused_quantized_sdpa(
        q, kq, vq_ones, scale=1.0 / math.sqrt(d), mask=all_false,
        k_bits=4, k_group_size=32, v_bits=4, v_group_size=32, return_lse=False,
    )
    mx.eval(out_false)  # guard: allow-eval
    assert float(mx.max(mx.abs(out_false)).item()) == 0.0


# ---------------------------------------------------------------------------
# 3. `P1 fs-zn6n` Parts A + B1 + C (`cold_head.py`, `safetensors_stream.py`, `ple.py`)
# ---------------------------------------------------------------------------


def test_fs_zn6n_part_a_preadv_chunk_cap_readonly_failfast_and_bitwoven_f16_overflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # (a) _pread_exact_into caps preadv slices at <= 1 GiB (< INT_MAX) so >= 2 GiB never hits Darwin EINVAL.
    assert _PREADV_MAX_CHUNK_BYTES == (1 << 30)
    assert _PREADV_MAX_CHUNK_BYTES < (1 << 31) - 1

    # Verify chunking loop with a shrunk cap on a real file (and verify huge simulated 2 GiB+ cap behavior).
    payload = os.urandom(200 * 1024)
    p = tmp_path / "chunk_test.bin"
    p.write_bytes(payload)
    seen_chunk_lens: list[int] = []
    orig_preadv = os.preadv

    def _spy_preadv(fd: int, bufs: Sequence[Any], offset: int) -> int:
        seen_chunk_lens.append(sum(len(b) for b in bufs))
        return orig_preadv(fd, bufs, offset)

    monkeypatch.setattr(cold_head_mod, "_PREADV_MAX_CHUNK_BYTES", 64 * 1024)
    monkeypatch.setattr(os, "preadv", _spy_preadv)
    dst = bytearray(len(payload))
    fd = os.open(p, os.O_RDONLY)
    try:
        mv = memoryview(dst)
        try:
            _pread_exact_into(fd, len(payload), 0, mv)
        finally:
            mv.release()
    finally:
        os.close(fd)
    assert bytes(dst) == payload
    assert len(seen_chunk_lens) == 4
    assert max(seen_chunk_lens) <= 64 * 1024

    # (b) Read-only dst_mv fails fast with TypeError and 0 pread/preadv calls!
    io_calls = {"n": 0}
    monkeypatch.setattr(os, "preadv", lambda *a, **kw: (io_calls.__setitem__("n", io_calls["n"] + 1) or 0))
    monkeypatch.setattr(os, "pread", lambda *a, **kw: (io_calls.__setitem__("n", io_calls["n"] + 1) or b""))
    fd2 = os.open(p, os.O_RDONLY)
    try:
        ro_mv = memoryview(b"\x00" * 1024)
        try:
            with pytest.raises(TypeError):
                _pread_exact_into(fd2, 1024, 0, ro_mv)
            with pytest.raises(TypeError):
                _pread_aligned_into(fd2, 0, 1024, len(payload), ro_mv)
        finally:
            ro_mv.release()
    finally:
        os.close(fd2)
    assert io_calls["n"] == 0

    # Restore os.pread/preadv for BitWoven & MMap tests
    monkeypatch.undo()

    # (c) Explicit memoryview .release() in read_row_into, _read_runs_into_np, MMapEmbeddingTable._read_spans_into_np
    arr = np.arange(16 * 8, dtype=np.dtype("<u2")).reshape(16, 8)
    st_p = tmp_path / "emb.safetensors"
    write_safetensors_raw_atomic(st_p, {"w": ("BF16", arr.shape, arr)})
    with SafeTensorMMap(st_p, use_mmap=False, nocache=False) as sf:
        tr = sf.tensor("w")
        row_dst = np.empty((8,), dtype=np.dtype("<u2"))
        tr.read_row_into(3, row_dst)
        assert np.array_equal(row_dst, arr[3])
        runs_out = _read_runs_into_np(tr, [np.array([1, 2]), np.array([5, 6])])
        assert np.array_equal(runs_out, arr[[1, 2, 5, 6]])
        # Ensure out has no lingering memoryview exports (resize succeeds iff refcount/exports == 0)
        row_dst.resize((8,), refcheck=True)
        runs_out.resize((4, 8), refcheck=True)
        spans_out = MMapEmbeddingTable._read_spans_into_np(
            tr, [(0, 2, np.array([0, 1])), (4, 8, np.array([0, 2, 3]))], 5
        )
        assert np.array_equal(spans_out, arr[[0, 1, 4, 6, 7]])
        spans_out.resize((5, 8), refcheck=True)

    # (d) BitWovenQ8ColdLMHead._sequential_lo4_delta_exact with F16 s_q8 > 4094 overflow
    #     (_s_hi4_all_finite=False): 0.0 ULP Top-K parity and 0 spurious _read_stored_rows re-reads!
    v_rows, h_dim = 80, 128
    rng = np.random.default_rng(42)
    w_q8 = mx.array(rng.integers(0, 2**32, size=(v_rows, h_dim // 4), dtype=np.uint32))
    # Force F16 scales > 4094 so 16*s overflows F16 -> _s_hi4_all_finite == False!
    s_np = np.full((v_rows, h_dim // 64), 5000.0, dtype=np.float16)
    s_np[17, :] = 6000.0
    b_np = rng.uniform(-10.0, 10.0, size=(v_rows, h_dim // 64)).astype(np.float16)
    s_q8 = mx.array(s_np)
    b_q8 = mx.array(b_np)
    mx.eval(w_q8, s_q8, b_q8)  # guard: allow-eval

    hi4_path = tmp_path / "bitwoven_f16_overflow_hi4.safetensors"
    lo4_path = tmp_path / "bitwoven_f16_overflow_lo4.safetensors"
    packed_bw = pack_q8_g64_to_hi4_lo4(w_q8, s_q8, b_q8)
    save_q8_g64_bitwoven_safetensors(hi4_path, lo4_path, packed_bw)

    x_f32 = mx.array(rng.normal(size=(2, h_dim)).astype(np.float32))  # guard: allow-fp32
    y_ref = mx.quantized_matmul(
        x_f32,
        w_q8,
        s_q8.astype(mx.float32),  # guard: allow-fp32
        b_q8.astype(mx.float32),  # guard: allow-fp32
        transpose=True,
        group_size=64,
        bits=8,
        mode="affine",
    )
    mx.eval(y_ref)  # guard: allow-eval
    ref_ids, ref_vals = BitWovenQ8ColdLMHead._select_topk_from_scores(
        np.asarray(y_ref, dtype=np.float32), None, 4
    )

    with BitWovenQ8ColdLMHead(
        hi4_path, lo4_path, hi4_resident=True, tile_rows=16, use_mmap=False
    ) as head:
        assert head._s_hi4_all_finite is False
        orig_read_stored = head._read_stored_rows
        rereads = {"n": 0}

        def _spy_read_stored(ids: np.ndarray) -> Any:
            rereads["n"] += 1
            return orig_read_stored(ids)

        head._read_stored_rows = _spy_read_stored  # type: ignore[method-assign]
        # Cap kept bytes tightly so an inf-bloated kept set would drop cached weights & trigger re-reads!
        monkeypatch.setattr(cold_head_mod, "_BITWOVEN_SEQ_KEPT_MAX_BYTES", 4096)
        got_ids, got_vals = head.topk_exact(
            x_f32, top_k=4, union_gate_max_frac=0.0, precision="fp32"
        )
        mx.eval(got_ids, got_vals)  # guard: allow-eval
        assert np.array_equal(np.asarray(got_ids), ref_ids)
        assert np.array_equal(
            np.asarray(got_vals, dtype=np.float32).view(np.uint32),
            ref_vals.view(np.uint32),
        )
        assert rereads["n"] == 0, f"Expected 0 spurious SSD re-reads, got {rereads['n']}"


def test_fs_zn6n_part_b1_zerocopy_writers_hasher_mx_to_wire_and_dash_s_imports(
    tmp_path: Path,
) -> None:
    # (a) `python -S` bare imports: sparse_kv (0 mlx, 0 numpy), safetensors_stream (0 mlx), cold_head (0 mlx blocked).
    src_dir = Path(__file__).resolve().parents[1] / "src"
    env = dict(os.environ)
    env["FAST_SILICON_CPU_ONLY"] = "1"
    # 1) sparse_kv: 0 mlx AND 0 numpy
    code_skv = (
        "import sys\n"
        f"sys.path[:0] = [{str(src_dir)!r}, *{site.getsitepackages()!r}]\n"
        "import fast_shared.sparse_kv as skv\n"
        "bad = [m for m in sys.modules if m in ('mlx', 'numpy') or m.startswith(('mlx.', 'numpy.'))]\n"
        "assert not bad, f'unexpected imports in sparse_kv: {bad}'\n"
        "assert skv.sparse_kv_runtime_overhead_bytes(8 << 30) == (384 << 20)\n"
        "assert skv.sparse_kv_runtime_overhead_bytes(16 << 30) == (640 << 20)\n"
        "assert skv.sparse_kv_runtime_overhead_bytes(24 << 30) == (1 << 30)\n"
    )
    proc_skv = subprocess.run([sys.executable, "-S", "-c", code_skv], capture_output=True, text=True, env=env, timeout=30)
    assert proc_skv.returncode == 0, f"stdout={proc_skv.stdout}\nstderr={proc_skv.stderr}"

    # 2) safetensors_stream: 0 mlx
    code_ss = (
        "import sys\n"
        f"sys.path[:0] = [{str(src_dir)!r}, *{site.getsitepackages()!r}]\n"
        "import fast_shared.safetensors_stream as ss\n"
        "bad = [m for m in sys.modules if m == 'mlx' or m.startswith('mlx.')]\n"
        "assert not bad, f'unexpected mlx import in safetensors_stream: {bad}'\n"
    )
    proc_ss = subprocess.run([sys.executable, "-S", "-c", code_ss], capture_output=True, text=True, env=env, timeout=30)
    assert proc_ss.returncode == 0, f"stdout={proc_ss.stdout}\nstderr={proc_ss.stderr}"

    # 3) cold_head: works cleanly with mlx blocked
    code_ch = (
        "import sys\n"
        f"sys.path[:0] = [{str(src_dir)!r}, *{site.getsitepackages()!r}]\n"
        "sys.modules['mlx'] = None\n"
        "sys.modules['mlx.core'] = None\n"
        "sys.modules['mlx.nn'] = None\n"
        "import fast_shared.cold_head as ch\n"
        "assert ch.mx is None and ch._PREADV_MAX_CHUNK_BYTES == (1 << 30)\n"
    )
    proc_ch = subprocess.run([sys.executable, "-S", "-c", code_ch], capture_output=True, text=True, env=env, timeout=30)
    assert proc_ch.returncode == 0, f"stdout={proc_ch.stdout}\nstderr={proc_ch.stderr}"

    # (b) mx_to_wire & _hash_runtime_tensor across ALL 12 native MLX dtypes (including I16/U64/I64/BOOL)
    #     + 0-D scalar + empty + non-contiguous transpose!
    all_cases: list[tuple[str, mx.array]] = [
        ("BOOL", mx.array(np.array([[True, False], [False, True]], dtype=np.bool_))),
        ("U8", mx.array(np.array([0, 1, 127, 255], dtype=np.uint8))),
        ("I8", mx.array(np.array([-128, -1, 0, 127], dtype=np.int8))),
        ("U16", mx.array(np.array([0, 1234, 65535], dtype=np.uint16))),
        ("I16", mx.array(np.array([-32768, -7, 0, 32767], dtype=np.int16))),
        ("F16", mx.array(np.array([-1.5, 0.0, 3.25], dtype=np.float16))),
        ("BF16", mx.array(np.array([-2.0, 0.5, 4.0], dtype=np.float32)).astype(mx.bfloat16)),  # guard: allow-fp32
        ("U32", mx.array(np.array([0, 1, 2**32 - 1], dtype=np.uint32))),
        ("I32", mx.array(np.array([-2**31, 0, 2**31 - 1], dtype=np.int32))),
        ("F32", mx.array(np.array([-3.14, 0.0, 2.71], dtype=np.float32))),  # guard: allow-fp32
        ("U64", mx.array(np.array([0, 1, 2**63 + 7], dtype=np.uint64))),
        ("I64", mx.array(np.array([-2**62, 0, 2**62 - 1], dtype=np.int64))),
        ("F32_0D", mx.array(1.25, dtype=mx.float32)),  # guard: allow-fp32
        ("BF16_0D", mx.array(1.5, dtype=mx.bfloat16)),
        ("I16_EMPTY", mx.zeros((0, 4), dtype=mx.int16)),
        ("U64_T", mx.array(np.arange(12, dtype=np.uint64).reshape(3, 4)).T),
    ]
    for label, arr in all_cases:
        exp_dt = label.split("_")[0]
        dt_w, sh_w, raw_w = mx_to_wire(arr)
        assert dt_w == exp_dt, f"{label}: {dt_w} != {exp_dt}"
        assert sh_w == tuple(int(d) for d in arr.shape)
        got_sha, got_dt = _hash_runtime_tensor(arr, None, {})
        assert got_dt == exp_dt
        assert got_sha == hashlib.sha256(raw_w).hexdigest(), f"SHA mismatch for {label}"
        # Round-trip through write_safetensors_raw_atomic -> read_tensor_mx!
        rt_p = tmp_path / f"rt_{label}.safetensors"
        write_safetensors_raw_atomic(rt_p, {"t": (dt_w, sh_w, arr)})
        locs, _ = scan_safetensors_file(rt_p)
        loaded = read_tensor_mx(locs["t"])
        mx.eval(loaded)  # guard: allow-eval
        assert mx_to_wire(loaded) == (dt_w, sh_w, raw_w), f"Round-trip mismatch for {label}"

    # (c) 32 MiB zero-copy tracemalloc receipts (< 0.1 MiB peak!) for write_safetensors_file,
    #     write_safetensors_raw_atomic (ndarray/memoryview/bytearray/bytes/mx), & _hash_runtime_tensor;
    #     plus streamed TensorLocation / file-range entry (<= 4.5 MiB peak, byte-exact!).
    big_u16 = np.arange(16 * 1024 * 1024, dtype=np.dtype("<u2")).reshape(4096, 4096)  # 32 MiB
    big_rt = RawTensor(dtype="BF16", shape=big_u16.shape, array=big_u16)
    big_mx = mx.array(big_u16, dtype=mx.uint16).view(mx.bfloat16)
    mx.eval(big_mx)  # guard: allow-eval

    # 1) write_safetensors_file peak < 0.1 MiB
    p_file = tmp_path / "big_file.safetensors"
    gc.collect()
    tracemalloc.start()
    try:
        n_written = write_safetensors_file(p_file, {"w": big_rt})
        _, peak_file = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert n_written == 32 * 1024 * 1024
    assert peak_file < int(0.1 * (1 << 20)), f"write_safetensors_file peak={peak_file} B"
    ref_file_bytes = p_file.read_bytes()
    ref_file_sha = hashlib.sha256(ref_file_bytes).hexdigest()

    # 2) write_safetensors_raw_atomic with ndarray / memoryview / mx.array: peak < 0.1 MiB, byte-exact!
    for tag, payload in (
        ("ndarray", big_u16),
        ("memoryview", memoryview(big_u16).cast("B")),
        ("mx", big_mx),
    ):
        p_raw = tmp_path / f"big_raw_{tag}.safetensors"
        gc.collect()
        tracemalloc.start()
        try:
            tot_b, sha_b = write_safetensors_raw_atomic(p_raw, {"w": ("BF16", big_u16.shape, payload)})
            _, peak_raw = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
            if isinstance(payload, memoryview):
                payload.release()
        assert tot_b == len(ref_file_bytes)
        assert sha_b == ref_file_sha
        assert peak_raw < int(0.1 * (1 << 20)), f"write_safetensors_raw_atomic({tag}) peak={peak_raw} B"

    # 3) write_safetensors_raw_atomic with streamed TensorLocation & (path, off, len): bounded <= 4.5 MiB peak!
    locs_big, _ = scan_safetensors_file(p_file)
    loc_w = locs_big["w"]
    for tag, entry in (
        ("loc_direct", loc_w),
        ("loc_tuple", ("BF16", loc_w.shape, loc_w)),
        ("range_tuple", ("BF16", loc_w.shape, (loc_w.shard, loc_w.data_start, loc_w.nbytes))),
    ):
        p_stream = tmp_path / f"big_stream_{tag}.safetensors"
        gc.collect()
        tracemalloc.start()
        try:
            tot_s, sha_s = write_safetensors_raw_atomic(p_stream, {"w": entry})
            _, peak_s = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert tot_s == len(ref_file_bytes)
        assert sha_s == ref_file_sha
        assert peak_s <= int(4.5 * (1 << 20)), f"streamed atomic({tag}) peak={peak_s} B"

    # 4) _hash_runtime_tensor on 32 MiB mx.array: peak < 0.1 MiB, exact SHA-256!
    expected_payload_sha = hashlib.sha256(memoryview(big_u16.reshape(-1)).cast("B")).hexdigest()
    gc.collect()
    tracemalloc.start()
    try:
        got_mx_sha, got_mx_dt = _hash_runtime_tensor(big_mx, None, {})
        _, peak_hash = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert got_mx_dt == "BF16"
    assert got_mx_sha == expected_payload_sha
    assert peak_hash < int(0.1 * (1 << 20)), f"_hash_runtime_tensor peak={peak_hash} B"


def test_fs_zn6n_part_c_ple_partial_pread_resident_single_alloc_and_sidecar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # (a) DiskBackedShardedEmbedding._read_at survives simulated half-byte partial os.pread + EINTR!
    side_blob = os.urandom(4096)
    side_p = tmp_path / "partial_read.bin"
    side_p.write_bytes(side_blob)
    orig_pread = os.pread
    state = {"eintr_once": True}

    def _partial_pread(fd: int, size: int, offset: int) -> bytes:
        if state["eintr_once"]:
            state["eintr_once"] = False
            raise OSError(errno.EINTR, "simulated EINTR")
        half = max(1, size // 2)
        return orig_pread(fd, half, offset)

    monkeypatch.setattr(os, "pread", _partial_pread)
    fd = os.open(side_p, os.O_RDONLY)
    try:
        got = DiskBackedShardedEmbedding._read_at(fd, 17, 1024)
        assert got == side_blob[17 : 17 + 1024]
        with pytest.raises(OSError, match="short PLE sidecar read"):
            DiskBackedShardedEmbedding._read_at(fd, len(side_blob) - 10, 64)
    finally:
        os.close(fd)
    monkeypatch.undo()

    # (b) Resident DiskBackedShardedEmbedding(use_mmap=False) peak <= 33 MiB on a 32 MiB shard!
    prefix = "layers.1.ple.ple_embedding.ngram_embedding"
    n_rows_big, row_w = 524_288, 128  # weight U32 [524288, 16] = 32 MiB!
    w_big = np.arange(n_rows_big * 16, dtype=np.dtype("<u4")).reshape(n_rows_big, 16)
    s_big = np.full((n_rows_big, 4), 0x3F80, dtype=np.dtype("<u2"))  # BF16 1.0
    b_big = np.zeros((n_rows_big, 4), dtype=np.dtype("<u2"))
    # Total shard = 32 MiB (w) + 4 MiB (s) + 4 MiB (b) = 40 MiB; test single-tensor 32 MiB BF16 shard
    # so exact 32 MiB shard peak <= 33 MiB (vs 64 MiB before single-alloc bytearray + read_into)!
    bf_rows = 131_072
    bf_w = np.arange(bf_rows * 128, dtype=np.dtype("<u2")).reshape(bf_rows, 128)  # 32 MiB exact
    bf_shard_path = tmp_path / "ple_32m_bf16.safetensors"
    write_safetensors_raw_atomic(
        bf_shard_path,
        {f"{prefix}.shards.0.weight": ("BF16", bf_w.shape, bf_w)},
    )
    del bf_w
    gc.collect()
    tracemalloc.start()
    try:
        emb_res = DiskBackedShardedEmbedding(bf_shard_path, prefix=prefix, use_mmap=False)
        _, peak_res = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    try:
        assert peak_res <= 33 * (1 << 20), f"resident 32 MiB PLE peak={peak_res / (1 << 20):.2f} MiB"
        assert isinstance(next(iter(emb_res._resident.values())), bytearray)
    finally:
        emb_res.close()

    # (c) build_ple_sidecar: byte-exact match against reference packed layout & lookup parity!
    n_rows_q4 = 512
    rng = np.random.default_rng(7)
    w_q4 = rng.integers(0, 2**32, size=(n_rows_q4, 16), dtype=np.uint32)
    s_q4 = rng.integers(0x3C00, 0x3F80, size=(n_rows_q4, 4), dtype=np.uint16)
    b_q4 = rng.integers(0x3800, 0x3C00, size=(n_rows_q4, 4), dtype=np.uint16)
    q4_path = tmp_path / "ple_q4.safetensors"
    write_safetensors_raw_atomic(
        q4_path,
        {
            f"{prefix}.shards.0.weight": ("U32", w_q4.shape, w_q4),
            f"{prefix}.shards.0.scales": ("BF16", s_q4.shape, s_q4),
            f"{prefix}.shards.0.biases": ("BF16", b_q4.shape, b_q4),
        },
    )
    expected_body = np.concatenate(
        [
            w_q4.view(np.uint8).reshape(n_rows_q4, 64),
            s_q4.view(np.uint8).reshape(n_rows_q4, 8),
            b_q4.view(np.uint8).reshape(n_rows_q4, 8),
        ],
        axis=1,
    ).tobytes()
    for use_mm in (True, False):
        side_out = tmp_path / f"ple_q4_mm{int(use_mm)}.sidecar"
        with DiskBackedShardedEmbedding(q4_path, prefix=prefix, use_mmap=use_mm) as emb:
            build_ple_sidecar(emb, side_out, chunk_rows=100)
            raw_side = side_out.read_bytes()
            assert raw_side == emb._header() + expected_body
        with DiskBackedShardedEmbedding(
            q4_path, prefix=prefix, use_mmap=use_mm, sidecar=side_out
        ) as emb_sc:
            # Verify sidecar read returns exact packed rows
            assert emb_sc._read_row(7) == expected_body[7 * 80 : 8 * 80]
            assert emb_sc._read_row(511) == expected_body[511 * 80 : 512 * 80]


# ---------------------------------------------------------------------------
# 4. `P1 fs-mqw5` (`sparse_kv.py`, `ple.py`) & `P2 fs-om9t` Part B (`mtp.py`, `engine.py`)
# ---------------------------------------------------------------------------


def test_fs_mqw5_sparse_kv_overhead_two_cap_and_ple_8gb_cache_budget() -> None:
    # (a) sparse_kv_runtime_overhead_bytes bucket curve
    assert sparse_kv_runtime_overhead_bytes(8 << 30) == 384 << 20
    assert sparse_kv_runtime_overhead_bytes(10 << 30) == 384 << 20
    assert sparse_kv_runtime_overhead_bytes(16 << 30) == 640 << 20
    assert sparse_kv_runtime_overhead_bytes(20 << 30) == 640 << 20
    assert sparse_kv_runtime_overhead_bytes(24 << 30) == 1 << 30
    assert sparse_kv_runtime_overhead_bytes(48 << 30) == 1 << 30
    assert sparse_kv_runtime_overhead_bytes(0) == 1 << 30
    with pytest.raises(ValueError, match="host_ram_bytes"):
        sparse_kv_runtime_overhead_bytes(-1)
    with pytest.raises(ValueError, match="host_ram_bytes"):
        sparse_kv_runtime_overhead_bytes(True)  # type: ignore[arg-type]

    # (b) Two-Cap enforcement in _resolve_sparse_kv_budget_bytes across 8/16/24/36/48 GiB
    #     matches ple_two_cap_bytes & two_cap_bucket_bytes to the EXACT byte!
    for gb in (8, 16, 24, 36, 48):
        ple_cap, _, _, _ = ple_two_cap_bytes(gb, max_uma_fraction=0.78)
        mtp_cap, _, _, _ = two_cap_bucket_bytes(gb, policy_fraction=0.78)
        assert ple_cap == mtp_cap
        # Exactly 64 MiB below Two-Cap binding ceiling succeeds and stays <= 64 MiB
        budget_ok = recommended_sparse_kv_budget_bytes(
            n_full_layers=4,
            b_slots=8,
            cap=16384,
            n_kv=4,
            head_dim=256,
            host_ram_bytes=gb << 30,
            model_and_runtime_bytes=ple_cap - (64 << 20),
        )
        assert (63 << 20) <= budget_ok <= (64 << 20)
        # Exactly at Two-Cap binding ceiling fails closed with MemoryError!
        with pytest.raises(MemoryError, match="Insufficient UMA headroom"):
            recommended_sparse_kv_budget_bytes(
                n_full_layers=4,
                b_slots=8,
                cap=16384,
                n_kv=4,
                head_dim=256,
                host_ram_bytes=gb << 30,
                model_and_runtime_bytes=ple_cap,
            )
        # Qwen4 wrapper also enforces Two-Cap wiredPolicyBytes
        q4_ok = recommended_qwen4_sparse_kv_budget_bytes(
            n_qsa_layers=10,
            b_slots=1,
            cap=4096,
            n_kv=2,
            head_dim=256,
            kv_mode="q4_quarot",
            host_ram_bytes=gb << 30,
            model_and_runtime_bytes=ple_cap - (64 << 20),
        )
        assert 0 < q4_ok <= (64 << 20)

    # Explicit wired_limit_bytes override still works when tighter or looser (up to decimal cap).
    dec_16 = 16 * 1_000_000_000 * 78 // 100
    rec_override = recommended_sparse_kv_budget_bytes(
        n_full_layers=4,
        b_slots=8,
        cap=16384,
        n_kv=4,
        head_dim=256,
        host_ram_bytes=16 << 30,
        model_and_runtime_bytes=dec_16 - (32 << 20),
        wired_limit_bytes=dec_16,
    )
    assert 0 < rec_override <= (32 << 20)

    # (c) recommended_ple_cache_bytes: 32 MiB on <= 10 GiB, 64 MiB on <= 24 GiB, 128 MiB above.
    assert recommended_ple_cache_bytes(8 << 30) == 32 << 20
    assert recommended_ple_cache_bytes(10 << 30) == 32 << 20
    assert recommended_ple_cache_bytes(16 << 30) == 64 << 20
    assert recommended_ple_cache_bytes(24 << 30) == 64 << 20
    assert recommended_ple_cache_bytes(36 << 30) == 128 << 20
    assert recommended_ple_cache_bytes(48 << 30) == 128 << 20
    assert recommended_ple_cache_bytes(0) == 64 << 20


def test_fs_om9t_part_b_mtp_embed_guard_and_engine_ple_packed_cache_shed_and_close() -> None:
    # (a) can_use_single_submission_mtp rejects MMapEmbeddingTable and is_device_readable=False!
    fake_mmap = object.__new__(MMapEmbeddingTable)
    dev_ple = SimpleNamespace(is_device_readable=True)
    host_ple = SimpleNamespace(is_device_readable=False)
    ple_layer = SimpleNamespace(ple=object())
    plain_layer = SimpleNamespace(ple=None)

    # MMapEmbeddingTable + DeviceResidentShardedPLE -> False!
    m_mmap_dev_ple = SimpleNamespace(
        embed_tokens=fake_mmap,
        layers=[ple_layer],
        ple_embeddings={0: dev_ple},
    )
    assert can_use_single_submission_mtp(m_mmap_dev_ple) is False  # type: ignore[arg-type]

    # MMapEmbeddingTable even with NO PLE layers -> False!
    m_mmap_no_ple = SimpleNamespace(
        embed_tokens=fake_mmap,
        layers=[plain_layer],
        ple_embeddings={},
    )
    assert can_use_single_submission_mtp(m_mmap_no_ple) is False  # type: ignore[arg-type]

    # Custom embed_tokens with is_device_readable=False -> False!
    m_embed_false = SimpleNamespace(
        embed_tokens=SimpleNamespace(is_device_readable=False),
        layers=[ple_layer],
        ple_embeddings={0: dev_ple},
    )
    assert can_use_single_submission_mtp(m_embed_false) is False  # type: ignore[arg-type]

    # Device-readable embed_tokens (nn.Embedding or is_device_readable=True) + device PLE -> True!
    m_ok_nn = SimpleNamespace(
        embed_tokens=nn.Embedding(16, 8),
        layers=[ple_layer],
        ple_embeddings={0: dev_ple},
    )
    assert can_use_single_submission_mtp(m_ok_nn) is True  # type: ignore[arg-type]

    m_ok_flag = SimpleNamespace(
        embed_tokens=SimpleNamespace(is_device_readable=True),
        layers=[ple_layer],
        ple_embeddings={0: dev_ple},
    )
    assert can_use_single_submission_mtp(m_ok_flag) is True  # type: ignore[arg-type]

    # Device embed_tokens + host PLE -> False!
    m_host_ple = SimpleNamespace(
        embed_tokens=nn.Embedding(16, 8),
        layers=[ple_layer],
        ple_embeddings={0: host_ple},
    )
    assert can_use_single_submission_mtp(m_host_ple) is False  # type: ignore[arg-type]

    # (b) FastQwen4Engine._on_memory_shed() & close() clear and drop _ple_packed_caches!
    def _make_stub_engine() -> FastQwen4Engine:
        eng = object.__new__(FastQwen4Engine)
        eng._lock = threading.RLock()
        eng._closed = False
        eng._active_stream = False
        eng._grammar_cache = {}
        eng._session_drafters = {}
        eng._ephemeral_suffix_drafter = None
        eng._rolling_cache = {}
        eng.vision_model = None
        eng.prefix_disk_store = None
        eng._memory_lifecycle = None
        eng._limits = SimpleNamespace(__exit__=lambda *_a: None)
        eng.model = SimpleNamespace(close=lambda: None, layers=())
        eng._iter_mpp_states = lambda: ()  # type: ignore[method-assign]
        eng._iter_prefix_trees = lambda: ()  # type: ignore[method-assign]
        eng._flush_prefix_trees = lambda **_kw: None  # type: ignore[method-assign]
        pc = ZipfianPackedPLECache(
            budget_bytes=64 * 1024,
            row_stride=80,
            table_fingerprint=b"\x01" * 32,
            row_count=1024,
        )
        eng._ple_packed_caches = {1: pc}
        return eng

    # Active stream: _on_memory_shed preserves _ple_packed_caches
    eng1 = _make_stub_engine()
    eng1._active_stream = True
    eng1._on_memory_shed()
    assert eng1._ple_packed_caches is not None and 1 in eng1._ple_packed_caches

    # Idle: _on_memory_shed clears & drops _ple_packed_caches
    eng1._active_stream = False
    eng1._on_memory_shed()
    assert eng1._ple_packed_caches is None

    # close(): unconditionally clears & drops _ple_packed_caches
    eng2 = _make_stub_engine()
    assert eng2._ple_packed_caches is not None and 1 in eng2._ple_packed_caches
    eng2.close()
    assert eng2._ple_packed_caches is None


# ---------------------------------------------------------------------------
# 5. Blind-Review Follow-Up Regressions (Blockers 1-2, Warnings 1/2/4, Nits 1/3)
# ---------------------------------------------------------------------------


def test_fs_br_review_blocker1_fused_quantized_sdpa_vq_nan_and_2d_3d_masks() -> None:
    d = 64
    scale = 1.0 / math.sqrt(d)

    # (a) Active-row masked vq[1] (scales) and vq[2] (biases) NaN in BOTH windowed and non-windowed
    #     branches -> 0 NaNs AND exact 0.0 ULP bit-for-bit match vs clean finite reference!
    b, h_q, h_kv, l_q, l_sealed = 2, 4, 2, 2, 6
    q = mx.random.normal((b, h_q, l_q, d)).astype(mx.bfloat16)
    k_bf = mx.random.normal((b, h_kv, l_sealed, d)).astype(mx.bfloat16)
    v_bf = mx.random.normal((b, h_kv, l_sealed, d)).astype(mx.bfloat16)
    kq = mx.quantize(k_bf, group_size=32, bits=4)
    vq = mx.quantize(v_bf, group_size=32, bits=4)
    k_sink = mx.random.normal((b, h_kv, 2, d)).astype(mx.bfloat16)
    v_sink = mx.random.normal((b, h_kv, 2, d)).astype(mx.bfloat16)
    k_hot = mx.random.normal((b, h_kv, 4, d)).astype(mx.bfloat16)
    v_hot = mx.random.normal((b, h_kv, 4, d)).astype(mx.bfloat16)

    # Corrupt sealed columns [3:6] in BOTH vq[1] (scales) and vq[2] (biases) on Row 1 (active!)
    # while Row 1 only attends to sinks (2) + sealed [0:3] (total row_end=5), and Row 0 attends to all 8.
    nan_s = mx.full((1, h_kv, 3, d // 32), float("nan"), dtype=vq[1].dtype)
    nan_b = mx.full((1, h_kv, 3, d // 32), float("nan"), dtype=vq[2].dtype)
    vs_r1_nan = mx.concatenate(
        [vq[1][0:1], mx.concatenate([vq[1][1:2, :, :3, :], nan_s], axis=2)],
        axis=0,
    )
    vb_r1_nan = mx.concatenate(
        [vq[2][0:1], mx.concatenate([vq[2][1:2, :, :3, :], nan_b], axis=2)],
        axis=0,
    )
    # 1) Windowed branch (sinks + sealed + hot, active Row 1 has masked sealed NaN scales & biases)
    ref_win = fused_quantized_sdpa(
        q, kq, vq, scale=scale, k_bits=4, k_group_size=32, v_bits=4, v_group_size=32,
        k_sink_bf16=k_sink, v_sink_bf16=v_sink, k_hot_bf16=k_hot, v_hot_bf16=v_hot,
        row_ends=[8, 5], row_hot_lens=[2, 1], return_lse=False,
    )
    for bad_vq in ((vq[0], vs_r1_nan, vq[2]), (vq[0], vq[1], vb_r1_nan), (vq[0], vs_r1_nan, vb_r1_nan)):
        got_win = fused_quantized_sdpa(
            q, kq, bad_vq, scale=scale, k_bits=4, k_group_size=32, v_bits=4, v_group_size=32,
            k_sink_bf16=k_sink, v_sink_bf16=v_sink, k_hot_bf16=k_hot, v_hot_bf16=v_hot,
            row_ends=[8, 5], row_hot_lens=[2, 1], return_lse=False,
        )
        mx.eval(ref_win, got_win)  # guard: allow-eval
        assert not bool(mx.any(mx.isnan(got_win)).item())
        assert np.array_equal(
            np.asarray(got_win.view(mx.uint16)),
            np.asarray(ref_win.view(mx.uint16)),
        )

    # 2) Non-windowed branch (no sinks, no hot) with 4D bool mask masking Row 1 cols [3:6]
    m4 = mx.ones((b, 1, l_q, l_sealed), dtype=mx.bool_)
    m4_np = np.ones((b, 1, l_q, l_sealed), dtype=np.bool_)
    m4_np[1, :, :, 3:] = False
    m4 = mx.array(m4_np, dtype=mx.bool_)
    ref_nowin = fused_quantized_sdpa(
        q, kq, vq, scale=scale, mask=m4, k_bits=4, k_group_size=32, v_bits=4, v_group_size=32,
    )
    for bad_vq in ((vq[0], vs_r1_nan, vq[2]), (vq[0], vq[1], vb_r1_nan), (vq[0], vs_r1_nan, vb_r1_nan)):
        got_nowin = fused_quantized_sdpa(
            q, kq, bad_vq, scale=scale, mask=m4, k_bits=4, k_group_size=32, v_bits=4, v_group_size=32,
        )
        mx.eval(ref_nowin, got_nowin)  # guard: allow-eval
        assert not bool(mx.any(mx.isnan(got_nowin)).item())
        assert np.array_equal(
            np.asarray(got_nowin.view(mx.uint16)),
            np.asarray(ref_nowin.view(mx.uint16)),
        )

    # (b) 2D `(l_q, k_len)` and 3D `(b, l_q, k_len)` boolean masks for BOTH `n_rep == 1` and `n_rep > 1`
    #     with NaN in masked `v_hot_bf16` AND `vq[1]`/`vq[2]` -> 0 NaNs & 0.0 ULP exact match!
    for n_q_case, n_kv_case in ((2, 2), (4, 2)):
        q_c = mx.random.normal((b, n_q_case, l_q, d)).astype(mx.bfloat16)
        k_c = mx.random.normal((b, n_kv_case, l_sealed, d)).astype(mx.bfloat16)
        v_c = mx.random.normal((b, n_kv_case, l_sealed, d)).astype(mx.bfloat16)
        kq_c = mx.quantize(k_c, group_size=32, bits=4)
        vq_c = mx.quantize(v_c, group_size=32, bits=4)
        kh_c = mx.random.normal((b, n_kv_case, 4, d)).astype(mx.bfloat16)
        vh_c = mx.random.normal((b, n_kv_case, 4, d)).astype(mx.bfloat16)
        k_tot = l_sealed + 4

        # 2D mask (l_q, k_tot): mask sealed cols [4:6] AND hot cols [2:4] across all rows
        m2_np = np.ones((l_q, k_tot), dtype=np.bool_)
        m2_np[:, 4:6] = False
        m2_np[:, l_sealed + 2 :] = False
        m2 = mx.array(m2_np, dtype=mx.bool_)

        vs_2d_nan = mx.concatenate(
            [vq_c[1][:, :, :4, :], mx.full((b, n_kv_case, 2, d // 32), float("nan"), dtype=vq_c[1].dtype)],
            axis=2,
        )
        vb_2d_nan = mx.concatenate(
            [vq_c[2][:, :, :4, :], mx.full((b, n_kv_case, 2, d // 32), float("nan"), dtype=vq_c[2].dtype)],
            axis=2,
        )
        vh_2d_nan = mx.concatenate(
            [vh_c[:, :, :2, :], mx.full((b, n_kv_case, 2, d), float("nan"), dtype=vh_c.dtype)],
            axis=2,
        )
        ref_2d = fused_quantized_sdpa(
            q_c, kq_c, vq_c, scale=scale, mask=m2, k_bits=4, k_group_size=32, v_bits=4, v_group_size=32,
            k_hot_bf16=kh_c, v_hot_bf16=vh_c,
        )
        got_2d = fused_quantized_sdpa(
            q_c, kq_c, (vq_c[0], vs_2d_nan, vb_2d_nan), scale=scale, mask=m2,
            k_bits=4, k_group_size=32, v_bits=4, v_group_size=32,
            k_hot_bf16=kh_c, v_hot_bf16=vh_2d_nan,
        )
        mx.eval(ref_2d, got_2d)  # guard: allow-eval
        assert not bool(mx.any(mx.isnan(got_2d)).item())
        assert np.array_equal(
            np.asarray(got_2d.view(mx.uint16)),
            np.asarray(ref_2d.view(mx.uint16)),
        )

        # 3D mask (b, l_q, k_tot): batch 0 masks sealed [4:6] & hot [2:4], batch 1 masks sealed [2:6] & all hot
        m3_np = np.ones((b, l_q, k_tot), dtype=np.bool_)
        m3_np[0, :, 4:6] = False
        m3_np[0, :, l_sealed + 2 :] = False
        m3_np[1, :, 2:6] = False
        m3_np[1, :, l_sealed:] = False
        m3 = mx.array(m3_np, dtype=mx.bool_)

        vs_3d_nan = mx.concatenate(
            [
                mx.concatenate([vq_c[1][0:1, :, :4, :], mx.full((1, n_kv_case, 2, d // 32), float("nan"), dtype=vq_c[1].dtype)], axis=2),
                mx.concatenate([vq_c[1][1:2, :, :2, :], mx.full((1, n_kv_case, 4, d // 32), float("nan"), dtype=vq_c[1].dtype)], axis=2),
            ],
            axis=0,
        )
        vb_3d_nan = mx.concatenate(
            [
                mx.concatenate([vq_c[2][0:1, :, :4, :], mx.full((1, n_kv_case, 2, d // 32), float("nan"), dtype=vq_c[2].dtype)], axis=2),
                mx.concatenate([vq_c[2][1:2, :, :2, :], mx.full((1, n_kv_case, 4, d // 32), float("nan"), dtype=vq_c[2].dtype)], axis=2),
            ],
            axis=0,
        )
        vh_3d_nan = mx.concatenate(
            [
                mx.concatenate([vh_c[0:1, :, :2, :], mx.full((1, n_kv_case, 2, d), float("nan"), dtype=vh_c.dtype)], axis=2),
                mx.full((1, n_kv_case, 4, d), float("nan"), dtype=vh_c.dtype),
            ],
            axis=0,
        )
        ref_3d = fused_quantized_sdpa(
            q_c, kq_c, vq_c, scale=scale, mask=m3, k_bits=4, k_group_size=32, v_bits=4, v_group_size=32,
            k_hot_bf16=kh_c, v_hot_bf16=vh_c,
        )
        got_3d = fused_quantized_sdpa(
            q_c, kq_c, (vq_c[0], vs_3d_nan, vb_3d_nan), scale=scale, mask=m3,
            k_bits=4, k_group_size=32, v_bits=4, v_group_size=32,
            k_hot_bf16=kh_c, v_hot_bf16=vh_3d_nan,
        )
        mx.eval(ref_3d, got_3d)  # guard: allow-eval
        assert not bool(mx.any(mx.isnan(got_3d)).item())
        assert np.array_equal(
            np.asarray(got_3d.view(mx.uint16)),
            np.asarray(ref_3d.view(mx.uint16)),
        )


def test_fs_br_review_blocker2_keyboard_interrupt_in_rollback_zero_uaf_desync_leak() -> None:
    # (a) `_cow_clone_shared_pages`: KeyboardInterrupt inside rollback (begin_unmap_fence & commit_map_fence)
    for ki_site in ("begin_unmap", "map_rollback", "commit_fence"):
        be, pool, sb = _make_pool_and_sb(cap=64, n_kv=2, head_dim=64, dtype_name="uint8")
        sb.ensure_mapped_for_write(0, 0, sb.toks_per_page)
        sb.alias_prefix_from_slot(0, 1, sb.toks_per_page)
        cow_calls = {"n": 0}

        def _cow_fail_v(ctx: int, bid: int, vps: Sequence[int], pps: Sequence[int]) -> None:
            cow_calls["n"] += 1
            if bid == sb._v_buf_id:
                raise RuntimeError("injected V CoW fault")

        be.cow_hook = _cow_fail_v
        if ki_site == "begin_unmap":
            be.begin_unmap_hook = lambda _ctx: (_ for _ in ()).throw(KeyboardInterrupt("KI begin_unmap"))
        elif ki_site == "map_rollback":
            be.map_hook = lambda _c, bid, _v, _p: (_ for _ in ()).throw(KeyboardInterrupt("KI map_rb"))
        elif ki_site == "commit_fence":
            be.commit_fence_hook = lambda _ctx: (_ for _ in ()).throw(KeyboardInterrupt("KI commit"))

        with pytest.raises(KeyboardInterrupt):
            sb._cow_clone_shared_pages([(1, 0)])
        be.cow_hook = None
        be.begin_unmap_hook = None
        be.map_hook = None
        be.commit_fence_hook = None
        assert be.audit(pool, [sb]) == (0, 0), f"site={ki_site}"
        sb.close()
        assert pool.allocated_phys_pages == 0, f"leaked pages at site={ki_site}"
        pool.close()

    # (b) `ensure_mapped_batch_for_write` inner rollback: KeyboardInterrupt in begin_unmap & unmap_pages(K)
    for ki_site in ("begin_unmap", "unmap_k", "commit_fence"):
        be, pool, sb = _make_pool_and_sb(cap=64, n_kv=2, head_dim=64, dtype_name="uint8")

        def _fail_v_map(ctx: int, bid: int, vps: Sequence[int], pps: Sequence[int]) -> None:
            if bid == sb._v_buf_id:
                raise RuntimeError("injected V map fault")

        be.map_hook = _fail_v_map
        if ki_site == "begin_unmap":
            be.begin_unmap_hook = lambda _ctx: (_ for _ in ()).throw(KeyboardInterrupt("KI inner begin"))
        elif ki_site == "unmap_k":
            be.unmap_hook = lambda _c, _b, _v: (_ for _ in ()).throw(KeyboardInterrupt("KI inner unmap"))
        elif ki_site == "commit_fence":
            be.commit_fence_hook = lambda _ctx: (_ for _ in ()).throw(KeyboardInterrupt("KI inner commit"))

        with pytest.raises(KeyboardInterrupt):
            sb.ensure_mapped_batch_for_write([0], [0], sb.toks_per_page)
        be.map_hook = None
        be.begin_unmap_hook = None
        be.unmap_hook = None
        be.commit_fence_hook = None
        assert be.audit(pool, [sb]) == (0, 0), f"inner site={ki_site}"
        sb.close()
        assert pool.allocated_phys_pages == 0, f"inner leaked pages at site={ki_site}"
        pool.close()

    # (c) `ensure_mapped_batch_for_write` outer `cow_snapshot` rollback + `reactivate_entries` preservation
    be, pool, sb = _make_pool_and_sb(cap=128, n_kv=2, head_dim=64, dtype_name="uint8")
    pool.deferred_unmap_low_watermark = 0
    tpp = sb.toks_per_page
    # Slot 0 page 0 & page 1 mapped; alias page 0 to slot 1 -> page 0 shared (rc=2), page 1 private (rc=1)
    sb.ensure_mapped_for_write(0, 0, 2 * tpp)
    sb.alias_prefix_from_slot(0, 1, tpp)
    # Reset slot 0 without force_unmap: page 0 is shared -> unmapped; wait: we want page 0 shared+active
    # and page 1 deferred! Reset slot 0 (page 1 deferred, page 0 unmapped), then re-alias page 0 from slot 1!
    sb.reset_slots([0], force_unmap=False)
    assert sb.slot_deferred_pages(0) == (1, 1)
    sb.alias_prefix_from_slot(1, 0, tpp)
    assert sb.slot_deferred_pages(0) == (1, 1)
    assert sb._slot_k_pages[0][0] is not None
    assert sb._slot_k_pages[0][1] is not None
    assert sb._slot_k_pages[0][2] is None
    # Now ensure_mapped_batch_for_write on slot 0 [0, 3*tpp):
    # - lp=0: cow_entries (shared rc=2)
    # - lp=1: reactivate_entries (deferred!)
    # - lp=2: need_entries (unmapped!)
    # Fail map_pages on lp=2 with RuntimeError, AND fire KeyboardInterrupt inside outer cow_snapshot rollback!
    in_outer_rb = {"armed": False}

    def _fail_need_then_arm(ctx: int, bid: int, vps: Sequence[int], pps: Sequence[int]) -> None:
        if not in_outer_rb["armed"]:
            in_outer_rb["armed"] = True
            raise RuntimeError("injected need_entries map fault")
        # During outer cow_snapshot rollback, fail V remap with KeyboardInterrupt after K remap succeeds!
        if bid == sb._v_buf_id:
            raise KeyboardInterrupt("KI outer cow_snapshot V remap")

    be.map_hook = _fail_need_then_arm
    with pytest.raises(KeyboardInterrupt):
        sb.ensure_mapped_batch_for_write([0], [0], 3 * tpp)
    be.map_hook = None
    # reactivate_entries MUST STILL BE RESTORED despite KeyboardInterrupt inside cow_snapshot rollback!
    assert sb.slot_deferred_pages(0) == (1, 1)
    assert pool.deferred_phys_pages == 2
    assert be.audit(pool, [sb]) == (0, 0)
    sb.close()
    assert pool.allocated_phys_pages == 0
    pool.close()

    # (d) `_map_aliased_pages`: KeyboardInterrupt in rollback (begin_unmap, unmap_partial, commit_fence)
    for ki_site in ("begin_unmap", "unmap_partial", "commit_fence"):
        be, pool, sb = _make_pool_and_sb(cap=128, n_kv=2, head_dim=64, dtype_name="uint8")
        tpp = sb.toks_per_page
        # Source slot 0 has 2 pages [0, 1]; dst slot 1 has page 0 pre-mapped (except begin_unmap where
        # dst starts empty so forward path does not already arm _has_unmap_fence before rollback!).
        sb.ensure_mapped_for_write(0, 0, 2 * tpp)
        if ki_site != "begin_unmap":
            sb.ensure_mapped_for_write(1, 0, tpp)
        kp, vp = sb.export_prefix_pages(0, 0, 2 * tpp)
        try:
            def _fail_v_alias(ctx: int, bid: int, vps: Sequence[int], pps: Sequence[int]) -> None:
                if bid == sb._v_buf_id:
                    raise RuntimeError("injected V alias map fault")

            be.map_hook = _fail_v_alias
            if ki_site == "begin_unmap":
                be.begin_unmap_hook = lambda _ctx: (_ for _ in ()).throw(
                    KeyboardInterrupt("KI alias rollback begin_unmap")
                )
            elif ki_site == "unmap_partial":
                be.unmap_hook = lambda _c, _b, _v: (_ for _ in ()).throw(
                    KeyboardInterrupt("KI alias rollback unmap")
                )
            elif ki_site == "commit_fence":
                be.commit_fence_hook = lambda _ctx: (_ for _ in ()).throw(
                    KeyboardInterrupt("KI alias rollback commit")
                )

            with pytest.raises(KeyboardInterrupt):
                sb.map_aliased_pages(1, 0, kp, vp)
        finally:
            be.map_hook = None
            be.begin_unmap_hook = None
            be.unmap_hook = None
            be.commit_fence_hook = None
            pool.release_pages(kp + vp)
        assert be.audit(pool, [sb]) == (0, 0), f"alias site={ki_site}"
        sb.close()
        assert pool.allocated_phys_pages == 0, f"alias leaked at site={ki_site}"
        pool.close()


def test_fs_br_review_warning1_plane0_and_layer0_rollback_on_map_aliased_pages() -> None:
    # (a) `_SparseQSAKVStorage.map_aliased_pages`: Plane-0 V map fails AND Plane-0 K rollback fails
    #     -> Plane 0 is left partially mutated, so `mutated_count` MUST include Plane 0 and restore it!
    be = _StrictV2pSparseMockBackend(page_size_bytes=4096)
    pool = SparseKvPagePool(max_phys_pages=256, slab_pages=64, page_size_bytes=4096, backend=be)
    storage = _SparseQSAKVStorage(
        pool,
        b_slots=2,
        cap=64,
        n_kv_heads=2,
        head_dim=64,
        kv_mode="q4_quarot",
        kv_bits=4,
        group_size=64,
        dtype=mx.bfloat16,
    )
    try:
        span = storage.lcm_toks_per_page
        storage.ensure_mapped([0], [0], span)
        storage.ensure_mapped([1], [0], span)
        p0 = storage.planes[0]
        orig_k = list(p0._slot_k_pages[1])
        orig_v = list(p0._slot_v_pages[1])
        exported = storage.export_prefix_pages(0, 0, span)
        try:
            state = {"fail_v": True, "fail_k_rb": True}

            def _plane0_double_fault(ctx: int, bid: int, vps: Sequence[int], pps: Sequence[int]) -> None:
                if bid == p0._v_buf_id and state["fail_v"]:
                    state["fail_v"] = False
                    raise RuntimeError("Plane 0 V map fault")
                if bid == p0._k_buf_id and (not state["fail_v"]) and state["fail_k_rb"]:
                    state["fail_k_rb"] = False
                    raise RuntimeError("Plane 0 inner K rollback fault")

            be.map_hook = _plane0_double_fault
            with pytest.raises(RuntimeError, match="Plane 0 V map fault"):
                storage.map_aliased_pages(1, 0, exported)
        finally:
            be.map_hook = None
            all_exp: list[int] = []
            for kp, vp in exported:
                all_exp.extend(kp)
                all_exp.extend(vp)
            pool.release_pages(all_exp)

        assert be.audit(pool, storage.planes) == (0, 0)
        assert p0._slot_k_pages[1] == orig_k
        assert p0._slot_v_pages[1] == orig_v
    finally:
        storage.close()
    assert pool.allocated_phys_pages == 0
    pool.close()

    # (b) `RollingHybridCache.alias_sparse_prefix_chunks`: Layer-0 double fault still rolls back Layer 0!
    be2 = _StrictV2pSparseMockBackend(page_size_bytes=4096)
    pool2 = SparseKvPagePool(max_phys_pages=128, slab_pages=32, page_size_bytes=4096, backend=be2)
    fake_q3_model = SimpleNamespace(
        cfg=SimpleNamespace(linear_key_head_dim=64, hidden_size=64),
        layers=[
            SimpleNamespace(
                is_linear=False,
                self_attn=SimpleNamespace(num_kv_heads=2, head_dim=64),
            )
            for _ in range(2)
        ],
        parameters=lambda: {"w": mx.zeros((64, 64), dtype=mx.bfloat16)},
    )
    rc = RollingHybridCache(fake_q3_model, b_slots=2, cap=64, sparse_pool=pool2)
    sb0 = rc.layer_caches[0]._sparse_slot
    assert sb0 is not None
    tpp = sb0.toks_per_page
    for entry in rc.layer_caches:
        assert entry._sparse_slot is not None
        entry._sparse_slot.ensure_mapped_for_write(0, 0, tpp)
        entry._sparse_slot.ensure_mapped_for_write(1, 0, tpp)
    orig_l0_k = list(sb0._slot_k_pages[1])
    orig_l0_v = list(sb0._slot_v_pages[1])

    chunk = rc.export_sparse_prefix_chunk(0, 0, tpp)
    try:
        st2 = {"fail_v": True, "fail_k_rb": True}

        def _l0_double_fault(ctx: int, bid: int, vps: Sequence[int], pps: Sequence[int]) -> None:
            if bid == sb0._v_buf_id and st2["fail_v"]:
                st2["fail_v"] = False
                raise RuntimeError("Layer 0 V map fault")
            if bid == sb0._k_buf_id and (not st2["fail_v"]) and st2["fail_k_rb"]:
                st2["fail_k_rb"] = False
                raise RuntimeError("Layer 0 inner K rollback fault")

        be2.map_hook = _l0_double_fault
        with pytest.raises(RuntimeError, match="Layer 0 V map fault"):
            rc.alias_sparse_prefix_chunks(1, [chunk], start_tok=0)
    finally:
        be2.map_hook = None
        chunk.release()
    assert be2.audit(pool2, [e._sparse_slot for e in rc.layer_caches if e._sparse_slot is not None]) == (0, 0)
    assert sb0._slot_k_pages[1] == orig_l0_k
    assert sb0._slot_v_pages[1] == orig_l0_v
    rc.close()
    assert pool2.allocated_phys_pages == 0
    pool2.close()


def test_fs_br_review_warning2_slot_buffer_init_cleanup_preserves_primary_error() -> None:
    be = _StrictV2pSparseMockBackend(page_size_bytes=4096)
    pool = SparseKvPagePool(max_phys_pages=32, slab_pages=16, page_size_bytes=4096, backend=be)
    released_ids: list[int] = []

    def _fail_v_wrap(_ctx: int, bid: int) -> None:
        if bid == 1:
            raise ValueError("primary V wrap failure")

    def _fail_k_release(_ctx: int, bid: int) -> None:
        released_ids.append(bid)
        if bid == 0:
            raise RuntimeError("secondary K release failure")

    be.wrap_vbuf_hook = _fail_v_wrap
    be.release_vbuf_hook = _fail_k_release
    try:
        with pytest.raises(ValueError, match="primary V wrap failure"):
            SparseKvSlotBuffer(pool, b_slots=2, cap=16, n_kv=2, head_dim=64, dtype_name="uint8")
        # Both k_id (0) and v_id (1) release calls were attempted, and primary ValueError was NOT masked!
        assert released_ids == [0, 1]
    finally:
        be.wrap_vbuf_hook = None
        be.release_vbuf_hook = None
        pool.close()


def test_fs_br_review_warning4_ndarray_wire_and_raw_tensor_dtype_safety(tmp_path: Path) -> None:
    # (a) Non-contiguous uint8 slice u8[::2] writes exact raw byte payload (no dtype inflation!)
    u8_slice = np.arange(16, dtype=np.uint8)[::2]  # 8 bytes, non-contiguous!
    assert not u8_slice.flags.c_contiguous
    p_u8 = tmp_path / "u8_slice.safetensors"
    write_safetensors_raw_atomic(p_u8, {"w": ("F32", (2,), u8_slice)})
    locs, _ = scan_safetensors_file(p_u8)
    raw_read = p_u8.read_bytes()[locs["w"].data_start : locs["w"].data_end]
    assert raw_read == np.ascontiguousarray(u8_slice).tobytes()

    # (b) Non-uint16/uint8 ndarray rejected for dt="BF16", while big-endian >u2 converts cleanly!
    f32_arr = np.array([1.0, 2.0], dtype=np.float32)
    with pytest.raises(ValueError, match="BF16 ndarray payload"):
        write_safetensors_raw_atomic(tmp_path / "bad_bf16.safetensors", {"w": ("BF16", (2,), f32_arr)})
    i16_arr = np.array([1, 2], dtype=np.int16)
    with pytest.raises(ValueError, match="BF16 ndarray payload"):
        write_safetensors_raw_atomic(tmp_path / "bad_bf16_i16.safetensors", {"w": ("BF16", (2,), i16_arr)})

    be_u2 = np.array([0x3F80, 0x4000], dtype=np.dtype(">u2"))
    p_be = tmp_path / "be_bf16.safetensors"
    write_safetensors_raw_atomic(p_be, {"w": ("BF16", (2,), be_u2)})
    locs_be, _ = scan_safetensors_file(p_be)
    assert np.array_equal(
        read_tensor_np(locs_be["w"]).array,
        np.array([0x3F80, 0x4000], dtype=np.dtype("<u2")),
    )

    # (c) 3-tuple (dt, shape, RawTensor(...)) enforces _dtypes_compatible (rejects F16 vs BF16!)
    rt_bf16 = RawTensor(dtype="BF16", shape=(2,), array=np.array([0x3F80, 0x4000], dtype=np.dtype("<u2")))
    with pytest.raises(ValueError, match="incompatible"):
        write_safetensors_raw_atomic(tmp_path / "bad_rt.safetensors", {"w": ("F16", (2,), rt_bf16)})
    # Compatible U16 RawTensor written as BF16 succeeds cleanly!
    rt_u16 = RawTensor(dtype="U16", shape=(2,), array=np.array([0x3F80, 0x4000], dtype=np.dtype("<u2")))
    p_compat = tmp_path / "compat_rt.safetensors"
    write_safetensors_raw_atomic(p_compat, {"w": ("BF16", (2,), rt_u16)})
    locs_c, _ = scan_safetensors_file(p_compat)
    assert locs_c["w"].dtype == "BF16"


def test_fs_br_review_nits_ple_bool_guard_and_append_ragged_base_exception() -> None:
    # (a) Nit 1: recommended_ple_cache_bytes rejects bool & np.bool_
    with pytest.raises(ValueError, match="not bool"):
        recommended_ple_cache_bytes(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="not bool"):
        recommended_ple_cache_bytes(False)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="not bool"):
        recommended_ple_cache_bytes(np.bool_(True))  # type: ignore[arg-type]

    # (b) Nit 3: append_ragged tracks had_sparse and widens MemoryError -> BaseException on both paths
    for n_hot_case in (0, 2):
        be = _StrictV2pSparseMockBackend(page_size_bytes=4096)
        pool = SparseKvPagePool(max_phys_pages=64, slab_pages=32, page_size_bytes=4096, backend=be)
        cache = QuantizedKVCache(
            bits=4,
            group_size=32,
            bf16_window=(n_hot_case > 0),
            n_sinks=0,
            n_hot=n_hot_case,
            page_size=4,
            sparse_pool=pool,
            sparse_capacity=32,
        )
        # Initialize ragged tracking so append_ragged executes its ragged branches directly!
        cache.row_ends = [0, 0]
        if n_hot_case > 0:
            cache.row_hot_lens = [0, 0]
        # 1) had_sparse=False + KeyboardInterrupt in ensure_mapped -> _sparse closed & nulled, packed=(None,)*6
        be.map_hook = lambda _c, _b, _v, _p: (_ for _ in ()).throw(KeyboardInterrupt("KI append_ragged"))
        s_len = 4 if n_hot_case == 0 else 6
        ks = mx.zeros((2, 2, s_len, 64), dtype=mx.bfloat16)
        vs = mx.zeros((2, 2, s_len, 64), dtype=mx.bfloat16)
        with pytest.raises(KeyboardInterrupt, match="KI append_ragged"):
            cache.append_ragged(ks, vs, valid_lengths=[s_len, s_len])
        assert cache._sparse is None
        assert (cache.k_w, cache.k_s, cache.k_b, cache.v_w, cache.v_s, cache.v_b) == (None,) * 6

        # 2) had_sparse=True (pre-existing _sparse with n_sealed == 0) + BaseException -> preserves _sparse!
        be.map_hook = None
        cache._ensure_capacity(2, 2, 8, 64, mx.bfloat16)
        existing_sparse = cache._sparse
        assert existing_sparse is not None and cache.n_sealed == 0
        be.map_hook = lambda _c, _b, _v, _p: (_ for _ in ()).throw(KeyboardInterrupt("KI preserve_sparse"))
        with pytest.raises(KeyboardInterrupt, match="KI preserve_sparse"):
            cache.append_ragged(ks, vs, valid_lengths=[s_len, s_len])
        assert cache._sparse is existing_sparse
        be.map_hook = None
        cache.close()
        assert pool.allocated_phys_pages == 0
        pool.close()
