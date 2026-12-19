"""Pure-CPU comprehensive regression suite for Lane BE Sparse-KV Bundle.

Covers:
  1. `fs-u9z7` Part A:
     - Pinned CoW OOM rollback (`SparseKvSlotBuffer`, 8L `SparseKvLayerGroup`, dual-slot `[0, 1]`,
       10L Qwen4 3-plane `q4_quarot` & 1-plane `bf16`, and hetero `RollingHybridCache`).
     - Full Qwen4 zero-new-page CoW bank sync across `ensure_qwen4_sparse_pages` (`len(groups) == 1`
       and `len(groups) > 1`) AND all 7 direct `BatchQSAKVCache` `ensure_mapped` call sites.
     - Atomic `RollingHybridCache.alias_prefix_from_slot` & `alias_sparse_prefix_chunks` (upfront
       validation, pinned Layer-4 rollback, locked fences, fail-closed closed-pool/0/empty checks),
       locked `reset_slots`, 0-lock hetero `ensure_sparse_pages_for_step`, and `wired_limit_bytes`
       forwarding.
  2. `fs-yiw7` Part A2:
     - `kv_quant.py` sparse helper deduplication onto `fast_shared.sparse_kv`, fail-closed
       `n_slots == 0` closed-pool check, locked/nested `commit_map_fence`, prune-before-fence on
       failure, and rollback guard when `commit_map_fence()` itself raises.
  3. `fs-v5eh` Parts A & B:
     - Separate `_has_unmap_fence` tracking vs map-only `_has_uncommitted_fence`, `ev_use`
       `begin_unmap_fence()` on deferred unmap with unscheduled lazy zeros (QSA alias trailing unmap
       & `ensure_mapped_batch_for_write` rollback).
     - Cross-buffer `alias_mapped_slot` & `export_prefix_pages` scheduling `src` lazy zeros (0 NaN).
     - Direct `pool.map_pages` scheduling `_has_unscheduled_zero` before remap (`0x40e0` preserved).
     - Zero spurious `zero_pages` on Layer-0 during Layer-1 V-map failure or Layer-1 CoW+alloc OOM.
     - `BaseException` (`KeyboardInterrupt`) rollback in `ensure_mapped_batch_for_write` and
       `try/finally` teardown in `SparseKvSlotBuffer.close()` (0 leaked pages & 0 leaked vbufs).
     - `_merge_lse_log2` (`kv_quant.py`) & `merge_attention_lse_log2` (`_kv_decode_metal.py`):
       0 NaN across all `+inf`/`-inf`/`-1e38`/finite pairs, empty-branch NaN recovery, and `0.0 ULP`
       parity on finite inputs.
  4. `fs-r585` Parts A2 & B + Lane AT Qwen3 Two-Cap Fix:
     - Standalone `QuantizedKVCache.seal_deferred_prefill()` Stripe-1 OOM cleanup (fresh &
       pre-populated sparse caches, 0 leaked pages).
     - `GrowingKVCache.ensure_mapped()` Plane-2 OOM prune-before-fence (0 wasted zero-fills).
     - Resident `nn.Module` `_cold_lm_head` weight counting (deduped, 0 double-counting) in both
       `fast_qwen3.engine.estimate_qwen3_resident_model_and_runtime_bytes` and
       `fast_qwen3.rolling._estimate_qwen3_model_and_runtime_bytes`.
     - `recommended_qwen3_quant_sparse_kv_budget_bytes` fail-closed on `host_ram_bytes <= 0` and
       honoring `FAST_WORKER_SAFE_WIRED_LIMIT_BYTES` when `wired_limit_bytes is None`.
  5. Pure-stdlib bare import (`python -S`) of `fast_shared.sparse_kv` loads 0 `mlx` / 0 `numpy`.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
import subprocess
import sys
import threading
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

import fast_shared.kv_quant as kv_quant_mod
import fast_shared.sparse_kv as skv
from fast_shared._kv_decode_metal import merge_attention_lse_log2
from fast_shared.kv_quant import QuantizedKVCache, _merge_lse_log2
from fast_shared.sparse_kv import (
    DEFAULT_SLAB_PAGES,
    SPARSE_PAGE_SIZE_BYTES,
    SparseKvCapabilities,
    SparseKvLayerGroup,
    SparseKvPagePool,
    SparseKvSlotBuffer,
    release_sparse_shared_pins,
    rollback_sparse_targets,
    snapshot_sparse_targets,
)
from fast_qwen3.engine import (
    estimate_qwen3_resident_model_and_runtime_bytes,
    recommended_qwen3_quant_sparse_kv_budget_bytes,
)
from fast_qwen3.model import GrowingKVCache
from fast_qwen3.rolling import (
    RollingHybridCache,
    RollingKVCache,
    _estimate_qwen3_model_and_runtime_bytes,
)
from fast_qwen4.qsa import (
    BatchQSAKVCache,
    ensure_qwen4_sparse_pages,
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
def _cpu_default_device() -> Any:
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(prev)


def _arr_to_raw_u8(arr: mx.array, dtype_name: str) -> np.ndarray:
    if dtype_name in ("bfloat16", "float16"):
        raw = np.ascontiguousarray(np.asarray(arr.view(mx.uint16)))
    elif dtype_name == "float32":
        raw = np.ascontiguousarray(np.asarray(arr.view(mx.uint32)))
    else:
        raw = np.ascontiguousarray(np.asarray(arr))
    return raw.view(np.uint8).reshape(-1)


def _raw_u8_to_arr(raw: np.ndarray, shape: tuple[int, ...], dtype_name: str) -> mx.array:
    np_dt = _NP_RAW_DTYPES[dtype_name]
    arr_np = np.frombuffer(raw.tobytes(), dtype=np_dt).reshape(shape).copy()
    if dtype_name == "bfloat16":
        return mx.array(arr_np, dtype=mx.uint16).view(mx.bfloat16)
    if dtype_name == "float16":
        return mx.array(arr_np, dtype=mx.uint16).view(mx.float16)
    if dtype_name == "float32":
        return mx.array(arr_np, dtype=mx.uint32).view(mx.float32)
    return mx.array(arr_np, dtype=_MX_DTYPES[dtype_name])


class _CountingRLock:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.acquires: int = 0

    def __enter__(self) -> bool:
        self.acquires += 1
        return self._lock.__enter__()

    def __exit__(self, *args: Any) -> Any:
        return self._lock.__exit__(*args)


class _BundleSparseMockBackend:
    """Physical-page-accurate CPU mock with lazy zero-fill timeline, fault injection, and refcount checks."""

    def __init__(
        self,
        *,
        page_size_bytes: int = 4096,
        poison_u16: int = 0x7FC0,
        lazy_zero: bool = False,
    ) -> None:
        self._page_size_bytes = int(page_size_bytes)
        self._poison_u16 = int(poison_u16)
        self._lazy_zero = bool(lazy_zero)
        self._next_ctx = 1
        self._ctxs: dict[int, dict[str, Any]] = {}
        self._arr_to_buf: dict[int, tuple[int, int]] = {}
        self._keep_arrays: dict[int, mx.array] = {}
        self._lazy_ops: dict[int, list[tuple[int, int, list[int]]]] = {}
        self._pool_ref: SparseKvPagePool | None = None

        self.begin_unmap_fences: int = 0
        self.commit_map_fences: int = 0
        self.map_calls: int = 0
        self.unmap_calls: int = 0
        self.cow_calls: int = 0
        self.alias_fence_calls: int = 0
        self.zero_calls: int = 0
        self.zeroed_phys_pages: int = 0
        self.timeline: list[tuple[Any, ...]] = []

        # Optional fault injection hooks
        self.fail_map_on_call: int | None = None
        self.fail_map_exc: BaseException | None = None
        self.fail_zero_on_call: int | None = None
        self.fail_zero_exc: BaseException | None = None
        self.fail_commit_on_call: int | None = None
        self.fail_commit_exc: BaseException | None = None

    def create_ctx(self, max_phys_pages: int, slab_pages: int = DEFAULT_SLAB_PAGES) -> int:
        cid = self._next_ctx
        self._next_ctx += 1
        sp = max(1, min(int(slab_pages), max(1, int(max_phys_pages))))
        phys = np.empty((max(1, int(max_phys_pages)), self._page_size_bytes), dtype=np.uint8)
        if self._poison_u16 != 0:
            fill = np.full(phys.size // 2, self._poison_u16, dtype=np.uint16)
            phys[:] = fill.view(np.uint8).reshape(phys.shape)
        else:
            phys.fill(0)
        self._ctxs[cid] = {
            "max_phys_pages": int(max_phys_pages),
            "slab_pages": sp,
            "allocated_slabs": set(),
            "phys_mem": phys,
            "vbufs": {},
            "next_buf": 0,
            "destroyed": False,
        }
        return cid

    def destroy_ctx(self, ctx_ptr: int) -> None:
        c = self._ctxs[ctx_ptr]
        c["destroyed"] = True
        c["allocated_slabs"].clear()
        for vb in c["vbufs"].values():
            arr_id = vb.get("arr_id")
            if arr_id is not None:
                self._arr_to_buf.pop(arr_id, None)
                self._keep_arrays.pop(arr_id, None)
                self._lazy_ops.pop(arr_id, None)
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
        return len(self._ctxs[ctx_ptr]["allocated_slabs"])

    def heap_size_bytes(self, ctx_ptr: int) -> int:
        c = self._ctxs[ctx_ptr]
        sp = c["slab_pages"]
        total_pages = sum(
            min(sp, max(0, c["max_phys_pages"] - s * sp)) for s in c["allocated_slabs"]
        )
        return total_pages * self._page_size_bytes

    def release_slab(self, ctx_ptr: int, slab_id: int, sync_reclaim: bool) -> None:
        self._ctxs[ctx_ptr]["allocated_slabs"].discard(int(slab_id))

    def sweep_reclaims(self, ctx_ptr: int, sync_wait: bool) -> int:
        return 0

    def alloc_virtual_buffer(self, ctx_ptr: int, n_pages: int) -> tuple[int, int, int]:
        c = self._ctxs[ctx_ptr]
        bid = c["next_buf"]
        c["next_buf"] += 1
        c["vbufs"][bid] = {
            "n_pages": int(n_pages),
            "v2p": {},
            "shape": None,
            "dtype_name": None,
            "arr_id": None,
        }
        return bid, 0, 0x500000 + bid * 0x1000

    def release_virtual_buffer(self, ctx_ptr: int, buf_id: int) -> None:
        vb = self._ctxs[ctx_ptr]["vbufs"].pop(int(buf_id), None)
        if vb is not None and vb.get("arr_id") is not None:
            aid = vb["arr_id"]
            self._arr_to_buf.pop(aid, None)
            self._keep_arrays.pop(aid, None)
            self._lazy_ops.pop(aid, None)

    def _materialize_vbuf(self, ctx_ptr: int, buf_id: int) -> mx.array:
        c = self._ctxs[ctx_ptr]
        vb = c["vbufs"][int(buf_id)]
        n_pages = vb["n_pages"]
        raw = np.zeros((n_pages, self._page_size_bytes), dtype=np.uint8)
        for vp, pp in vb["v2p"].items():
            raw[vp] = c["phys_mem"][pp]
        shape = vb["shape"]
        dtype_name = vb["dtype_name"]
        elem_size = np.dtype(_NP_RAW_DTYPES[dtype_name]).itemsize
        n_bytes = int(np.prod(shape)) * elem_size
        arr = _raw_u8_to_arr(raw.reshape(-1)[:n_bytes], shape, dtype_name)
        old_id = vb.get("arr_id")
        if old_id is not None:
            self._arr_to_buf.pop(old_id, None)
            self._keep_arrays.pop(old_id, None)
        new_id = id(arr)
        vb["arr_id"] = new_id
        self._arr_to_buf[new_id] = (ctx_ptr, int(buf_id))
        self._keep_arrays[new_id] = arr
        return arr

    def _clone_fresh_arr(self, ctx_ptr: int, buf_id: int) -> mx.array:
        c = self._ctxs[ctx_ptr]
        vb = c["vbufs"][int(buf_id)]
        n_pages = vb["n_pages"]
        raw = np.zeros((n_pages, self._page_size_bytes), dtype=np.uint8)
        for vp, pp in vb["v2p"].items():
            raw[vp] = c["phys_mem"][pp]
        shape = vb["shape"]
        dtype_name = vb["dtype_name"]
        elem_size = np.dtype(_NP_RAW_DTYPES[dtype_name]).itemsize
        n_bytes = int(np.prod(shape)) * elem_size
        arr = _raw_u8_to_arr(raw.reshape(-1)[:n_bytes], shape, dtype_name)
        new_id = id(arr)
        vb["arr_id"] = new_id
        self._arr_to_buf[new_id] = (ctx_ptr, int(buf_id))
        self._keep_arrays[new_id] = arr
        return arr

    def wrap_sparse_buffer(
        self, ctx_ptr: int, buf_id: int, shape: Sequence[int], dtype_name: str
    ) -> mx.array:
        vb = self._ctxs[ctx_ptr]["vbufs"][int(buf_id)]
        vb["shape"] = tuple(int(d) for d in shape)
        vb["dtype_name"] = str(dtype_name)
        return self._materialize_vbuf(ctx_ptr, int(buf_id))

    def map_pages(
        self,
        ctx_ptr: int,
        buf_id: int,
        virt_pages: Sequence[int],
        phys_pages: Sequence[int],
        sync_mode: int,
    ) -> None:
        self.map_calls += 1
        if self.fail_map_on_call is not None and self.map_calls == self.fail_map_on_call:
            exc = self.fail_map_exc or RuntimeError(f"injected map_pages failure #{self.map_calls}")
            raise exc
        c = self._ctxs[ctx_ptr]
        vb = c["vbufs"][int(buf_id)]
        sp = c["slab_pages"]
        for vp, pp in zip(virt_pages, phys_pages):
            vb["v2p"][int(vp)] = int(pp)
            c["allocated_slabs"].add(int(pp) // sp)
        self.timeline.append(("map", int(buf_id), tuple(int(v) for v in virt_pages), tuple(int(p) for p in phys_pages), int(sync_mode)))

    def commit_map_fence(self, ctx_ptr: int) -> None:
        self.commit_map_fences += 1
        self.timeline.append(("commit_map_fence",))
        if self.fail_commit_on_call is not None and self.commit_map_fences == self.fail_commit_on_call:
            exc = self.fail_commit_exc or RuntimeError(
                f"injected commit_map_fence failure #{self.commit_map_fences}"
            )
            raise exc

    def begin_unmap_fence(self, ctx_ptr: int) -> None:
        self.begin_unmap_fences += 1
        self.timeline.append(("begin_unmap_fence",))

    def unmap_pages(
        self, ctx_ptr: int, buf_id: int, virt_pages: Sequence[int], sync_mode: int
    ) -> None:
        self.unmap_calls += 1
        if int(sync_mode) == 0:
            self.begin_unmap_fences += 1
            self.timeline.append(("begin_unmap_fence",))
        vb = self._ctxs[ctx_ptr]["vbufs"][int(buf_id)]
        for vp in virt_pages:
            vb["v2p"].pop(int(vp), None)
        self.timeline.append(("unmap", int(buf_id), tuple(int(v) for v in virt_pages), int(sync_mode)))

    def cow_copy_and_remap(
        self,
        ctx_ptr: int,
        buf_id: int,
        src_arr: Any,
        src_vpages: Sequence[int],
        dst_phys_pages: Sequence[int],
        old_phys_pages: Sequence[int] = (),
    ) -> None:
        self.cow_calls += 1
        c = self._ctxs[ctx_ptr]
        vb = c["vbufs"][int(buf_id)]
        sp = c["slab_pages"]
        for vp, dp in zip(src_vpages, dst_phys_pages):
            src_pp = vb["v2p"][int(vp)]
            c["phys_mem"][int(dp)] = c["phys_mem"][src_pp]
            vb["v2p"][int(vp)] = int(dp)
            c["allocated_slabs"].add(int(dp) // sp)
        self.timeline.append(("cow", int(buf_id), tuple(int(v) for v in src_vpages), tuple(int(p) for p in dst_phys_pages)))

    def alias_fence(self, ctx_ptr: int, k_buf: mx.array, v_buf: mx.array) -> tuple[mx.array, mx.array]:
        self.alias_fence_calls += 1
        self.timeline.append(("alias_fence",))
        c = self._ctxs[ctx_ptr]
        k_out = k_buf
        v_out = v_buf
        if id(k_buf) in self._arr_to_buf:
            _, k_bid = self._arr_to_buf[id(k_buf)]
            k_out = self._materialize_vbuf(ctx_ptr, k_bid)
        if id(v_buf) in self._arr_to_buf:
            _, v_bid = self._arr_to_buf[id(v_buf)]
            v_out = k_out if (id(v_buf) == id(k_buf)) else self._materialize_vbuf(ctx_ptr, v_bid)
        return k_out, v_out

    def alias_fence_eager(self, ctx_ptr: int) -> None:
        self.alias_fence_calls += 1
        self.timeline.append(("alias_fence_eager",))

    def _exec_zero_on_buf(self, ctx_ptr: int, bid: int, vpages: Sequence[int]) -> None:
        c = self._ctxs[ctx_ptr]
        vb = c["vbufs"].get(bid)
        if vb is None:
            return
        for vp in vpages:
            pp = vb["v2p"].get(int(vp))
            if pp is not None:
                c["phys_mem"][pp].fill(0)
                self.zeroed_phys_pages += 1
        self.timeline.append(("zero_exec", int(bid), tuple(int(v) for v in vpages)))

    def flush_lazy_zeros(self, *arrays: Any) -> None:
        for arr in arrays:
            ops = self._lazy_ops.pop(id(arr), None)
            if not ops:
                continue
            for ctx_ptr, bid, vpages in ops:
                self._exec_zero_on_buf(ctx_ptr, bid, vpages)

    def zero_pages(
        self,
        k_buf: mx.array,
        v_buf: mx.array | None,
        virt_pages: Sequence[int],
        page_size_bytes: int,
        *,
        single_buffer: bool = False,
    ) -> tuple[mx.array, mx.array | None]:
        self.zero_calls += 1
        if self.fail_zero_on_call is not None and self.zero_calls == self.fail_zero_on_call:
            exc = self.fail_zero_exc or RuntimeError(f"injected zero_pages failure #{self.zero_calls}")
            raise exc
        v_list = [int(v) for v in virt_pages]
        k_ctx, k_bid = self._arr_to_buf[id(k_buf)]
        if self._lazy_zero:
            k_out = self._clone_fresh_arr(k_ctx, k_bid)
            prev_k = list(self._lazy_ops.get(id(k_buf), ()))
            self._lazy_ops[id(k_out)] = prev_k + [(k_ctx, k_bid, v_list)]
            self.timeline.append(("zero_attach", k_bid, tuple(v_list)))
            if single_buffer or v_buf is None:
                return k_out, None
            v_ctx, v_bid = self._arr_to_buf[id(v_buf)]
            v_out = self._clone_fresh_arr(v_ctx, v_bid)
            prev_v = list(self._lazy_ops.get(id(v_buf), ()))
            self._lazy_ops[id(v_out)] = prev_v + [(v_ctx, v_bid, v_list)]
            self.timeline.append(("zero_attach", v_bid, tuple(v_list)))
            return k_out, v_out
        self._exec_zero_on_buf(k_ctx, k_bid, v_list)
        k_out = self._materialize_vbuf(k_ctx, k_bid)
        if single_buffer or v_buf is None:
            return k_out, None
        v_ctx, v_bid = self._arr_to_buf[id(v_buf)]
        self._exec_zero_on_buf(v_ctx, v_bid, v_list)
        v_out = self._materialize_vbuf(v_ctx, v_bid)
        return k_out, v_out

    def _write_bytes_to_vbuf(self, ctx_ptr: int, buf_id: int, byte_off: int, data: np.ndarray) -> None:
        c = self._ctxs[ctx_ptr]
        vb = c["vbufs"][int(buf_id)]
        ps = self._page_size_bytes
        rem = int(data.size)
        pos = 0
        cur = int(byte_off)
        while rem > 0:
            vp = cur // ps
            in_p = cur % ps
            take = min(rem, ps - in_p)
            pp = vb["v2p"][vp]
            c["phys_mem"][pp, in_p : in_p + take] = data[pos : pos + take]
            pos += take
            cur += take
            rem -= take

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
        dst_is_bhtd: bool = False,
        single_buffer: bool = False,
    ) -> tuple[mx.array, mx.array | None]:
        sids = [int(x) for x in np.asarray(slot_ids).tolist()]
        vlens = None if valid_lens is None else [int(x) for x in np.asarray(valid_lens).tolist()]

        def _scatter_one(dst: mx.array, src: mx.array) -> mx.array:
            ctx_ptr, bid = self._arr_to_buf[id(dst)]
            vb = self._ctxs[ctx_ptr]["vbufs"][bid]
            dname = str(vb["dtype_name"])
            elem_sz = np.dtype(_NP_RAW_DTYPES[dname]).itemsize
            src_arr = src
            if src_is_bthd and dst_is_bhtd:
                src_arr = mx.transpose(src_arr, (0, 2, 1, 3))
            elif (not src_is_bthd) and (not dst_is_bhtd):
                src_arr = mx.transpose(src_arr, (0, 2, 1, 3))
            b_sz, d1, d2, d3 = map(int, vb["shape"])
            _ = b_sz
            for idx_i, sid in enumerate(sids):
                if dst_is_bhtd:
                    h_kv, cap, hd = d1, d2, d3
                    s_len = int(src_arr.shape[2])
                    eff = s_len if vlens is None else min(s_len, vlens[idx_i])
                    if eff <= 0:
                        continue
                    for h in range(h_kv):
                        sl = src_arr[idx_i, h, :eff, :]
                        raw = _arr_to_raw_u8(sl, dname)
                        off = ((sid * h_kv + h) * cap + int(start_pos)) * hd * elem_sz
                        self._write_bytes_to_vbuf(ctx_ptr, bid, off, raw)
                else:
                    cap, h_kv, hd = d1, d2, d3
                    s_len = int(src_arr.shape[1])
                    eff = s_len if vlens is None else min(s_len, vlens[idx_i])
                    if eff <= 0:
                        continue
                    sl = src_arr[idx_i, :eff, :, :]
                    raw = _arr_to_raw_u8(sl, dname)
                    off = (sid * cap + int(start_pos)) * h_kv * hd * elem_sz
                    self._write_bytes_to_vbuf(ctx_ptr, bid, off, raw)
            return self._materialize_vbuf(ctx_ptr, bid)

        k_out = _scatter_one(k_dst, k_src)
        if single_buffer or v_dst is None or v_src is None:
            return k_out, None
        v_out = _scatter_one(v_dst, v_src)
        return k_out, v_out

    def scatter_decode(
        self,
        k_dst: mx.array,
        v_dst: mx.array | None,
        k_src: mx.array,
        v_src: mx.array | None,
        slot_ids: mx.array,
        pos_ids: mx.array,
        *,
        src_is_bthd: bool = False,
        dst_is_bhtd: bool = False,
        single_buffer: bool = False,
    ) -> tuple[mx.array, mx.array | None]:
        sids = [int(x) for x in np.asarray(slot_ids).tolist()]
        pids = [int(x) for x in np.asarray(pos_ids).tolist()]
        k_cur, v_cur = k_dst, v_dst
        for i, (sid, pid) in enumerate(zip(sids, pids)):
            k_cur, v_cur = self.scatter_prefill(
                k_cur,
                v_cur,
                k_src[i : i + 1],
                None if v_src is None else v_src[i : i + 1],
                mx.array([sid], dtype=mx.int32),
                pid,
                src_is_bthd=src_is_bthd,
                dst_is_bhtd=dst_is_bhtd,
                single_buffer=single_buffer,
            )
        return k_cur, v_cur

    def fill_phys_page_u16(self, ctx_ptr: int, phys_page: int, val_u16: int) -> None:
        row = np.full(self._page_size_bytes // 2, int(val_u16), dtype=np.uint16).view(np.uint8)
        self._ctxs[ctx_ptr]["phys_mem"][int(phys_page)] = row

    def read_phys_page_u16(self, ctx_ptr: int, phys_page: int) -> np.ndarray:
        return self._ctxs[ctx_ptr]["phys_mem"][int(phys_page)].view(np.uint16).copy()

    def read_vpage_u16(self, ctx_ptr: int, buf_id: int, vpage: int) -> np.ndarray:
        c = self._ctxs[ctx_ptr]
        pp = c["vbufs"][int(buf_id)]["v2p"][int(vpage)]
        return c["phys_mem"][pp].view(np.uint16).copy()


def _install_lazy_eval_hooks(monkeypatch: pytest.MonkeyPatch, be: _BundleSparseMockBackend) -> None:
    orig_async_eval = mx.async_eval
    orig_eval = mx.eval

    def _wrapped_async_eval(*args: Any) -> Any:
        be.flush_lazy_zeros(*args)
        return orig_async_eval(*args)

    def _wrapped_eval(*args: Any) -> Any:
        be.flush_lazy_zeros(*args)
        return orig_eval(*args)

    monkeypatch.setattr(mx, "async_eval", _wrapped_async_eval)
    monkeypatch.setattr(mx, "eval", _wrapped_eval)


def _make_fake_qwen3_model(n_full_layers: int = 8, *, n_kv: int = 2, head_dim: int = 64) -> Any:
    layers = [
        SimpleNamespace(
            is_linear=False,
            self_attn=SimpleNamespace(num_kv_heads=n_kv, head_dim=head_dim),
        )
        for _ in range(n_full_layers)
    ]
    return SimpleNamespace(
        cfg=SimpleNamespace(linear_key_head_dim=64, hidden_size=64),
        layers=layers,
        parameters=lambda: {"w": mx.zeros((1024, 1024), dtype=mx.bfloat16)},
    )


# ---------------------------------------------------------------------------
# 1. fs-u9z7 Part A: Pinned CoW OOM Rollback, Qwen4 CoW Bank Sync, RollingHybridCache
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("single_buffer", [False, True])
def test_u9z7_single_buffer_dual_slot_cow_plus_unmapped_oom_rollback_cpu(
    single_buffer: bool,
) -> None:
    """Dual-slot `[0, 1]` CoW + unmapped OOM pins shared pages (`refcount` never drops `2 -> 0`),
    restores old `(kp, vp)`, sets `_needs_alias_fence=True`, and leaks 0 physical pages.
    """
    be = _BundleSparseMockBackend(page_size_bytes=4096)
    # 1 pair (2 pages dual, 1 page single) for shared page 0 + enough for CoW of [0, 1]
    # (4 pages dual / 2 pages single), but NOT enough for 2 new pages on page 1!
    max_pages = 3 if single_buffer else 6
    with SparseKvPagePool(max_phys_pages=max_pages, page_size_bytes=4096, backend=be) as pool:
        sb = SparseKvSlotBuffer(
            pool,
            b_slots=2,
            cap=64,
            n_kv=2,
            head_dim=64,
            dtype_name="bfloat16",
            single_buffer=single_buffer,
        )
        try:
            tpp = sb.toks_per_page
            sb.ensure_mapped_for_write(0, 0, tpp, deferred_fence=False)
            orig_kp = sb._slot_k_pages[0][0]
            orig_vp = None if single_buffer else sb._slot_v_pages[0][0]
            assert orig_kp is not None
            be.fill_phys_page_u16(pool._ctx, orig_kp, 0x4120)
            if orig_vp is not None:
                be.fill_phys_page_u16(pool._ctx, orig_vp, 0x4140)
            sb.alias_prefix_from_slot(0, 1, tpp, deferred_fence=False)
            assert pool.page_refcount(orig_kp) == 2
            if orig_vp is not None:
                assert pool.page_refcount(orig_vp) == 2
            alloc_before = pool.allocated_phys_pages
            aliased_before = pool._aliased_pages
            sb._needs_alias_fence = False

            # Write spans [0, 2*tpp) on BOTH slots [0, 1]: CoW page 0 succeeds, page 1 OOMs!
            with pytest.raises(MemoryError):
                sb.ensure_mapped_batch_for_write([0, 1], [0, 0], 2 * tpp, deferred_fence=False)

            assert pool.allocated_phys_pages == alloc_before
            assert pool._aliased_pages == aliased_before
            assert sb._slot_k_pages[0][0] == orig_kp
            assert sb._slot_k_pages[1][0] == orig_kp
            assert sb._slot_k_pages[0][1] is None and sb._slot_k_pages[1][1] is None
            assert pool.page_refcount(orig_kp) == 2
            assert int(be.read_phys_page_u16(pool._ctx, orig_kp)[0]) == 0x4120
            if orig_vp is not None:
                assert sb._slot_v_pages[0][0] == orig_vp
                assert sb._slot_v_pages[1][0] == orig_vp
                assert pool.page_refcount(orig_vp) == 2
                assert int(be.read_phys_page_u16(pool._ctx, orig_vp)[0]) == 0x4140
            assert sb._needs_alias_fence is True
            assert not pool.has_uncommitted_fence
        finally:
            sb.close()
        assert pool.allocated_phys_pages == 0


def test_u9z7_8l_layergroup_dual_slot_cow_oom_rollback_cpu() -> None:
    """8-layer `SparseKvLayerGroup` dual-slot `[0, 1]` CoW OOM on Layer 4 leaks 0 pages,
    causes 0 split-brain, and restores all 8 layers' shared refcounts back to 2.
    """
    be = _BundleSparseMockBackend(page_size_bytes=4096)
    # 8 layers * 2 pages (K+V) = 16 initial shared pages.
    # Allow 4 layers of dual-slot CoW (4 * 4 = 16 pages) -> total 32 pages; Layer 4 OOMs!
    with SparseKvPagePool(max_phys_pages=32, page_size_bytes=4096, backend=be) as pool:
        layers = [
            SparseKvSlotBuffer(pool, b_slots=2, cap=64, n_kv=2, head_dim=64, dtype_name="bfloat16")
            for _ in range(8)
        ]
        grp = SparseKvLayerGroup(layers)
        try:
            tpp = layers[0].toks_per_page
            grp.ensure_mapped_batch_for_write([0], [0], tpp, deferred_fence=False)
            orig_pages = []
            for ly in layers:
                ly.alias_prefix_from_slot(0, 1, tpp, deferred_fence=False)
                kp, vp = ly._slot_k_pages[0][0], ly._slot_v_pages[0][0]
                assert kp is not None and vp is not None
                orig_pages.append((kp, vp))
            assert pool.allocated_phys_pages == 16
            assert pool._aliased_pages == 16

            with pytest.raises(MemoryError):
                grp.ensure_mapped_batch_for_write([0, 1], [0, 0], tpp, deferred_fence=False)

            assert pool.allocated_phys_pages == 16
            assert pool._aliased_pages == 16
            assert not pool.has_uncommitted_fence
            for li, (ly, (kp, vp)) in enumerate(zip(layers, orig_pages)):
                assert ly._slot_k_pages[0][0] == kp and ly._slot_k_pages[1][0] == kp, f"L{li} K"
                assert ly._slot_v_pages[0][0] == vp and ly._slot_v_pages[1][0] == vp, f"L{li} V"
                assert pool.page_refcount(kp) == 2
                assert pool.page_refcount(vp) == 2
                if li < 4:
                    assert ly._needs_alias_fence is True
        finally:
            for ly in layers:
                ly.close()
        assert pool.allocated_phys_pages == 0


def test_u9z7_qwen4_cow_bank_sync_and_10l_3plane_cow_oom_rollback_cpu() -> None:
    """Verify Qwen4 CoW bank sync across `len(groups)==1`, `len(groups)>1` (`q4_quarot`),
    and all 7 direct `_sparse.ensure_mapped` sites, plus 10L 3-plane CoW OOM 0-leak rollback.
    """
    be = _BundleSparseMockBackend(page_size_bytes=4096)
    # 1) 10L Qwen4 `q4_quarot` (3 planes -> `len(groups) == 3`) zero-new-page CoW bank sync + OOM rollback
    with SparseKvPagePool(max_phys_pages=1024, page_size_bytes=4096, backend=be) as pool:
        caches = [
            BatchQSAKVCache(
                b_slots=2,
                cap=2048,
                n_kv_heads=2,
                head_dim=64,
                index_head_dim=32,
                kv_mode="q4_quarot",
                group_size=64,
                bf16_window=False,
                sparse_pool=pool,
                layer_idx=li,
            )
            for li in range(10)
        ]
        try:
            gran = caches[0]._sparse.lcm_toks_per_page  # type: ignore[union-attr]
            ensure_qwen4_sparse_pages(caches, [0], [0], gran)
            for c in caches:
                assert c._sparse is not None
                c._sparse.alias_prefix_from_slot(0, 1, gran, deferred_fence=False)
                # Force `_needs_alias_fence = True` so CoW replaces plane `k_buf`/`v_buf` objects!
                for p in c._sparse.planes:
                    p._needs_alias_fence = True
                c._sync_sparse_banks()

            # Zero-new-page CoW across all 10L x 3 planes (`len(groups) == 3`):
            cow_before = pool.cow_copies_total
            new_pages = ensure_qwen4_sparse_pages(caches, [1], [0], 1)
            assert new_pages == 0
            assert pool.cow_copies_total > cow_before
            for li, c in enumerate(caches):
                assert c._sparse is not None
                assert all(a is b for a, b in zip(c.k_buf, c._sparse.k_bank())), f"L{li} stale k_buf"
                assert all(a is b for a, b in zip(c.v_buf, c._sparse.v_bank())), f"L{li} stale v_buf"
        finally:
            for c in caches:
                c.close()
        assert pool.allocated_phys_pages == 0

    # 1b) 4L Qwen4 `bf16` (1 plane -> `len(groups) == 1`) zero-new-page CoW bank sync
    with SparseKvPagePool(max_phys_pages=128, page_size_bytes=4096, backend=be) as pool_bf16:
        bf16_caches = [
            BatchQSAKVCache(
                b_slots=2,
                cap=512,
                n_kv_heads=2,
                head_dim=64,
                index_head_dim=32,
                kv_mode="bf16",
                bf16_window=False,
                sparse_pool=pool_bf16,
                layer_idx=li,
            )
            for li in range(4)
        ]
        try:
            gran_bf = bf16_caches[0]._sparse.lcm_toks_per_page  # type: ignore[union-attr]
            ensure_qwen4_sparse_pages(bf16_caches, [0], [0], gran_bf)
            for c in bf16_caches:
                assert c._sparse is not None
                c._sparse.alias_prefix_from_slot(0, 1, gran_bf, deferred_fence=False)
                for p in c._sparse.planes:
                    p._needs_alias_fence = True
                c._sync_sparse_banks()
            cow_bf_before = pool_bf16.cow_copies_total
            new_bf = ensure_qwen4_sparse_pages(bf16_caches, [1], [0], 1)
            assert new_bf == 0
            assert pool_bf16.cow_copies_total > cow_bf_before
            for li, c in enumerate(bf16_caches):
                assert c._sparse is not None
                assert c.k_buf is c._sparse.k_bank(), f"L{li} bf16 stale k_buf"
                assert c.v_buf is c._sparse.v_bank(), f"L{li} bf16 stale v_buf"
        finally:
            for c in bf16_caches:
                c.close()
        assert pool_bf16.allocated_phys_pages == 0

    # 2) Direct `_ensure_sparse_mapped_and_sync` (covers all 7 BatchQSAKVCache direct sites)
    with SparseKvPagePool(max_phys_pages=128, page_size_bytes=4096, backend=be) as pool:
        c_q4 = BatchQSAKVCache(
            b_slots=2,
            cap=512,
            n_kv_heads=2,
            head_dim=64,
            index_head_dim=32,
            kv_mode="q4_quarot",
            group_size=64,
            bf16_window=True,
            n_sinks=4,
            n_hot=8,
            sparse_pool=pool,
            layer_idx=0,
        )
        try:
            assert c_q4._sparse is not None
            gran = c_q4._sparse.lcm_toks_per_page
            c_q4._ensure_sparse_mapped_and_sync((0,), (0,), gran)
            c_q4._sparse.alias_prefix_from_slot(0, 1, gran, deferred_fence=False)
            for p in c_q4._sparse.planes:
                p._needs_alias_fence = True
            c_q4._sync_sparse_banks()
            old_k_ids = [id(x) for x in c_q4.k_buf]
            added = c_q4._ensure_sparse_mapped_and_sync((1,), (0,), 1)
            assert added == 0
            assert [id(x) for x in c_q4.k_buf] != old_k_ids
            assert all(a is b for a, b in zip(c_q4.k_buf, c_q4._sparse.k_bank()))
            assert all(a is b for a, b in zip(c_q4.v_buf, c_q4._sparse.v_bank()))
        finally:
            c_q4.close()
        assert pool.allocated_phys_pages == 0

    # 3) 10L Qwen4 3-plane CoW OOM rollback -> 0 leaked pages, 0 split-brain, refcounts == 2
    # Each layer has 16 K + 16 V words pages + 2 scales + 2 biases = 36 pages per `gran` -> 360 pages across 10L.
    # Budget 420 pages leaves 60 free pages so Group 0 (words plane) CoWs Layers 0..1 then OOMs on Layer 2!
    with SparseKvPagePool(max_phys_pages=420, page_size_bytes=4096, backend=be) as pool:
        caches10 = [
            BatchQSAKVCache(
                b_slots=2,
                cap=2048,
                n_kv_heads=2,
                head_dim=64,
                index_head_dim=32,
                kv_mode="q4_quarot",
                group_size=64,
                bf16_window=False,
                sparse_pool=pool,
                layer_idx=li,
            )
            for li in range(10)
        ]
        try:
            gran = caches10[0]._sparse.lcm_toks_per_page  # type: ignore[union-attr]
            ensure_qwen4_sparse_pages(caches10, [0], [0], gran)
            orig_map = []
            for c in caches10:
                assert c._sparse is not None
                c._sparse.alias_prefix_from_slot(0, 1, gran, deferred_fence=False)
                orig_map.append([(p._slot_k_pages[0][0], p._slot_v_pages[0][0]) for p in c._sparse.planes])
            alloc_before = pool.allocated_phys_pages
            assert alloc_before == 360
            with pytest.raises(MemoryError):
                ensure_qwen4_sparse_pages(caches10, [0, 1], [0, 0], gran)
            assert pool.allocated_phys_pages == alloc_before
            assert not pool.has_uncommitted_fence
            for c, orig_planes in zip(caches10, orig_map):
                assert c._sparse is not None
                for p, (kp, vp) in zip(c._sparse.planes, orig_planes):
                    assert kp is not None and vp is not None
                    assert p._slot_k_pages[0][0] == kp and p._slot_k_pages[1][0] == kp
                    assert p._slot_v_pages[0][0] == vp and p._slot_v_pages[1][0] == vp
                    assert pool.page_refcount(kp) == 2 and pool.page_refcount(vp) == 2
        finally:
            for c in caches10:
                c.close()
        assert pool.allocated_phys_pages == 0


def test_u9z7_rolling_hybrid_cache_atomic_alias_locked_reset_hetero_fastpath_and_wired_limit_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify RollingHybridCache atomic aliasing (Layer-4 fault rollback + fail-closed 0/empty),
    locked reset_slots, 0-lock hetero warm check, hetero CoW OOM rollback, and wired_limit forwarding.
    """
    be = _BundleSparseMockBackend(page_size_bytes=4096)
    model = _make_fake_qwen3_model(n_full_layers=8, n_kv=2, head_dim=64)

    with SparseKvPagePool(max_phys_pages=128, page_size_bytes=4096, backend=be) as pool:
        rc = RollingHybridCache(model, b_slots=3, cap=64, sparse_pool=pool)
        try:
            tpp = rc.layer_caches[0]._sparse_slot.toks_per_page  # type: ignore[union-attr]
            rc.ensure_sparse_pages_for_step([0, 1], [0, 0], tpp)
            rc.slot_pos[0] = tpp
            rc.slot_valid_len[0] = tpp
            rc.slot_pos[1] = tpp
            rc.slot_valid_len[1] = tpp

            # Snapshot pre-existing slot 1 pages across all 8 layers
            orig_slot1 = [
                (
                    ly._sparse_slot._slot_k_pages[1][0],  # type: ignore[union-attr]
                    ly._sparse_slot._slot_v_pages[1][0],  # type: ignore[union-attr]
                )
                for ly in rc.layer_caches
            ]
            alloc_before = pool.allocated_phys_pages

            # 1) Inject map_pages failure on Layer 4 during `alias_prefix_from_slot(0 -> 1)`!
            be.fail_map_on_call = be.map_calls + 9  # 4 layers * 2 (K+V) + 1 => Layer 4 K-map fails
            be.fail_map_exc = RuntimeError("injected L4 alias fault")
            with pytest.raises(RuntimeError, match="injected L4 alias fault"):
                rc.alias_prefix_from_slot(0, 1, tpp)
            be.fail_map_on_call = None
            be.fail_map_exc = None

            # Verify 0 leaked pages, exact restoration of slot 1 across all 8 layers, and clean fence!
            assert pool.allocated_phys_pages == alloc_before
            assert not pool.has_uncommitted_fence
            for ly, (okp, ovp) in zip(rc.layer_caches, orig_slot1):
                sb = ly._sparse_slot  # type: ignore[union-attr]
                assert okp is not None and ovp is not None
                assert sb._slot_k_pages[1][0] == okp
                assert sb._slot_v_pages[1][0] == ovp
                assert pool.page_refcount(okp) == 1 and pool.page_refcount(ovp) == 1

            # 2) Same Layer-4 fault during `alias_sparse_prefix_chunks(slot=1, [chunk])`!
            chunk = rc.export_sparse_prefix_chunk(0, 0, tpp)
            try:
                be.fail_map_on_call = be.map_calls + 9
                be.fail_map_exc = RuntimeError("injected L4 chunk fault")
                with pytest.raises(RuntimeError, match="injected L4 chunk fault"):
                    rc.alias_sparse_prefix_chunks(1, [chunk], start_tok=0)
                be.fail_map_on_call = None
                be.fail_map_exc = None
                assert pool.allocated_phys_pages == alloc_before
                assert not pool.has_uncommitted_fence
                for ly, (okp, ovp) in zip(rc.layer_caches, orig_slot1):
                    sb = ly._sparse_slot  # type: ignore[union-attr]
                    assert okp is not None and ovp is not None
                    assert sb._slot_k_pages[1][0] == okp
                    assert sb._slot_v_pages[1][0] == ovp
                    assert pool.page_refcount(okp) == 1 and pool.page_refcount(ovp) == 1
            finally:
                chunk.release()

            # 3) Upfront validation rejects Layer-4 unmapped src BEFORE mutating Layers 0..3
            rc.layer_caches[4]._sparse_slot.reset_slots([0], force_unmap=True)  # type: ignore[union-attr]
            maps_before = be.map_calls
            with pytest.raises(ValueError, match="prefix pages mapped"):
                rc.alias_prefix_from_slot(0, 2, tpp)
            assert be.map_calls == maps_before
            assert rc.layer_caches[0]._sparse_slot.slot_mapped_pages(2) == (0, 0)  # type: ignore[union-attr]

            # Re-map slot 0 layer 4 cleanly and test 0-lock hetero `ensure_sparse_pages_for_step`
            rc.ensure_sparse_pages_for_step([0], [0], tpp)
            # Make shared_prefix_len heterogeneous across layers (`0` vs `4`)
            for li, ly in enumerate(rc.layer_caches):
                assert isinstance(ly, RollingKVCache)
                ly._shared_len = 4 if (li % 2 == 1) else 0
            rc._invalidate_sparse_layer_group_cache()
            # Warm step 1 populates windows on hetero path
            rc.ensure_sparse_pages_for_step([0], [4], 1)
            # Install counting lock and verify warm hetero step hits 0 locks!
            clock = _CountingRLock()
            pool._lock = clock  # type: ignore[assignment]
            assert rc.ensure_sparse_pages_for_step([0], [5], 1) == 0
            assert clock.acquires == 0

            # 4) Locked `reset_slots` acquires `pool._lock`
            rc.reset_slots([0])
            assert clock.acquires > 0
            assert not pool.has_uncommitted_fence
        finally:
            rc.close()
        assert pool.allocated_phys_pages == 0

    # 4b) Hetero `RollingHybridCache` CoW OOM rollback -> 0 leaked pages & refcounts restored to 2
    with SparseKvPagePool(max_phys_pages=24, page_size_bytes=4096, backend=be) as pool_het:
        rc_het = RollingHybridCache(model, b_slots=2, cap=64, sparse_pool=pool_het)
        try:
            tpp = rc_het.layer_caches[0]._sparse_slot.toks_per_page  # type: ignore[union-attr]
            # 8 layers * 2 pages = 16 initial pages shared between slot 0 and slot 1; 8 pages free -> Layer 4 OOM!
            rc_het.ensure_sparse_pages_for_step([0], [0], tpp)
            rc_het.alias_prefix_from_slot(0, 1, tpp)
            orig_het = [
                (
                    ly._sparse_slot._slot_k_pages[0][0],  # type: ignore[union-attr]
                    ly._sparse_slot._slot_v_pages[0][0],  # type: ignore[union-attr]
                )
                for ly in rc_het.layer_caches
            ]
            for li, ly in enumerate(rc_het.layer_caches):
                assert isinstance(ly, RollingKVCache)
                ly._shared_len = 4 if (li % 2 == 1) else 0
            rc_het._invalidate_sparse_layer_group_cache()
            with pytest.raises(MemoryError):
                rc_het.ensure_sparse_pages_for_step([0, 1], [4, 4], 1)
            assert pool_het.allocated_phys_pages == 16
            assert not pool_het.has_uncommitted_fence
            for ly, (okp, ovp) in zip(rc_het.layer_caches, orig_het):
                sb = ly._sparse_slot  # type: ignore[union-attr]
                assert okp is not None and ovp is not None
                assert sb._slot_k_pages[0][0] == okp and sb._slot_k_pages[1][0] == okp
                assert sb._slot_v_pages[0][0] == ovp and sb._slot_v_pages[1][0] == ovp
                assert pool_het.page_refcount(okp) == 2 and pool_het.page_refcount(ovp) == 2
        finally:
            rc_het.close()
        assert pool_het.allocated_phys_pages == 0

    # 5) Fail-closed closed-pool checks on 0/empty `alias_prefix_from_slot` & `alias_sparse_prefix_chunks`
    pool_closed = SparseKvPagePool(max_phys_pages=32, page_size_bytes=4096, backend=be)
    rc_closed = RollingHybridCache(model, b_slots=2, cap=64, sparse_pool=pool_closed)
    pool_closed.close()
    try:
        with pytest.raises(RuntimeError, match="closed"):
            rc_closed.alias_prefix_from_slot(0, 1, 0)
        with pytest.raises(RuntimeError, match="closed"):
            rc_closed.alias_sparse_prefix_chunks(0, [])
    finally:
        rc_closed.close()

    # 6) `RollingHybridCache` reads `model._applied_wired_limit` & `wired_limit_bytes`
    captured: list[int] = []
    avail_caps = SparseKvCapabilities(
        available=True,
        platform="darwin/arm64",
        supports_placement_sparse=True,
        same_as_default_device=True,
        page_size_bytes=SPARSE_PAGE_SIZE_BYTES,
        mlx_version="0.32.5",
        reason="ok",
    )

    class _SpyPool(SparseKvPagePool):
        def __init__(self, *, budget_bytes: int) -> None:
            captured.append(int(budget_bytes))
            super().__init__(
                max_phys_pages=max(1, int(budget_bytes) // SPARSE_PAGE_SIZE_BYTES),
                page_size_bytes=SPARSE_PAGE_SIZE_BYTES,
                backend=be,
            )

    monkeypatch.setattr("fast_qwen3.rolling.probe_sparse_kv_capabilities", lambda: avail_caps)
    monkeypatch.setattr("fast_qwen3.rolling.SparseKvPagePool", _SpyPool)
    model_wired = _make_fake_qwen3_model(n_full_layers=2)
    model_wired._applied_wired_limit = 512 << 20
    rc_w = RollingHybridCache(model_wired, b_slots=2, cap=16384, use_placement_sparse=True)
    try:
        assert len(captured) == 1
        assert captured[0] <= (512 << 20)
    finally:
        rc_w.close()


# ---------------------------------------------------------------------------
# 2. fs-yiw7 Part A2: kv_quant.py Dedup, n_slots==0 Closed-Pool, & Nested commit_map_fence
# ---------------------------------------------------------------------------


def test_yiw7_kv_quant_dedup_n_slots_zero_closed_and_nested_commit_fence_cpu() -> None:
    """Verify duplicated sparse helpers removed from `kv_quant.py`, `n_slots==0` raises `RuntimeError`
    on closed pool, Plane-2 OOM triggers 0 wasted zero-fills, and `commit_map_fence()` failure rolls back.
    """
    assert not hasattr(kv_quant_mod, "_snapshot_sparse_quant_targets")
    assert not hasattr(kv_quant_mod, "_rollback_sparse_quant_targets")
    assert not hasattr(kv_quant_mod, "_require_int_scalar")

    be = _BundleSparseMockBackend(page_size_bytes=4096)
    # 1) `n_slots == 0` on closed pool MUST raise fail-closed RuntimeError
    pool_c = SparseKvPagePool(max_phys_pages=32, page_size_bytes=4096, backend=be)
    qc_c = QuantizedKVCache(bits=4, group_size=64, use_quarot=True, sparse_pool=pool_c, sparse_capacity=512)
    qc_c._ensure_capacity(1, 2, 32, 64, mx.bfloat16)
    assert qc_c._sparse is not None
    pool_c.close()
    with pytest.raises(RuntimeError, match="closed"):
        qc_c._sparse.ensure_mapped([], [], 4)
    with pytest.raises(RuntimeError, match="closed"):
        qc_c._sparse.ensure_mapped([], [], [])
    qc_c.close()

    # 2) Plane-2 OOM prunes Plane-1 pending zeros BEFORE commit_map_fence -> 0 wasted zero_pages calls!
    # 3 planes x 2 heads x 2 (K+V) = 12 pages needed; budget 8 pages -> Plane 0 (4p) + Plane 1 (4p) ok, Plane 2 OOM!
    with SparseKvPagePool(max_phys_pages=8, page_size_bytes=4096, backend=be) as pool_oom:
        qc = QuantizedKVCache(
            bits=4, group_size=64, use_quarot=True, sparse_pool=pool_oom, sparse_capacity=512
        )
        qc._ensure_capacity(1, 2, 64, 64, mx.bfloat16)
        assert qc._sparse is not None
        z_before = be.zero_calls
        with pytest.raises(MemoryError):
            qc._sparse.ensure_mapped([0], [0], 16)
        assert be.zero_calls == z_before, "Plane-2 OOM must prune Plane-1 pending zeros before commit_map_fence"
        assert pool_oom.allocated_phys_pages == 0
        assert not pool_oom.has_uncommitted_fence
        qc.close()

    # 3) If `commit_map_fence()` raises while `failed == False`, rollback MUST still unmap all pages (0 leaks)!
    with SparseKvPagePool(max_phys_pages=32, page_size_bytes=4096, backend=be) as pool_cf:
        qc2 = QuantizedKVCache(
            bits=4, group_size=64, use_quarot=True, sparse_pool=pool_cf, sparse_capacity=512
        )
        qc2._ensure_capacity(1, 2, 64, 64, mx.bfloat16)
        assert qc2._sparse is not None
        be.fail_commit_on_call = be.commit_map_fences + 1
        be.fail_commit_exc = RuntimeError("injected commit_map_fence fault")
        with pytest.raises(RuntimeError, match="injected commit_map_fence fault"):
            qc2._sparse.ensure_mapped([0], [0], 16)
        be.fail_commit_on_call = None
        be.fail_commit_exc = None
        assert pool_cf.allocated_phys_pages == 0
        assert not pool_cf.has_uncommitted_fence
        qc2.close()


# ---------------------------------------------------------------------------
# 3. fs-v5eh Parts A & B: Lazy-Zero Fences, Cross-Buffer Alias, Direct Remap,
#    Premature Sibling Flush, BaseException/Close Leaks, & LSE NaN
# ---------------------------------------------------------------------------


def test_v5eh_two_timeline_unmap_fences_cross_buffer_alias_and_direct_remap_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `_has_unmap_fence` separation, QSA deferred alias trailing unmap fence,
    cross-buffer `alias_mapped_slot`/`export_prefix_pages` zero scheduling, and direct `pool.map_pages`.
    """
    be = _BundleSparseMockBackend(page_size_bytes=4096, poison_u16=0x7FC0, lazy_zero=True)
    _install_lazy_eval_hooks(monkeypatch, be)

    with SparseKvPagePool(max_phys_pages=128, page_size_bytes=4096, backend=be) as pool:
        # 1) `_has_unmap_fence` stays False after map-only `map_pages(deferred_fence=True)`
        sb_f = SparseKvSlotBuffer(pool, b_slots=2, cap=64, n_kv=2, head_dim=64, dtype_name="bfloat16")
        try:
            tpp = sb_f.toks_per_page
            sb_f.ensure_mapped_for_write(0, 0, tpp, deferred_fence=True)
            assert pool.has_uncommitted_fence is True
            assert pool.has_unmap_fence is False
            pool.commit_map_fence()
            assert pool.has_uncommitted_fence is False
            assert pool.has_unmap_fence is False
            assert sb_f._has_unscheduled_zero is True

            # 2) Direct `pool.map_pages` onto buf with `_has_unscheduled_zero=True` schedules zero + emits ev_use!
            live_pp = pool.alloc_pages(1)[0]
            try:
                be.fill_phys_page_u16(pool._ctx, live_pp, 0x40E0)
                be.timeline.clear()
                bf0 = be.begin_unmap_fences
                pool.map_pages(sb_f._k_buf_id, [sb_f._virt_page(0, 0)], [live_pp], deferred_fence=False)
                assert be.begin_unmap_fences >= bf0 + 1
                assert sb_f._has_unscheduled_zero is False
                exec_i = next(i for i, e in enumerate(be.timeline) if e[0] == "zero_exec")
                fence_i = next(i for i, e in enumerate(be.timeline) if e[0] == "begin_unmap_fence")
                map_i = next(i for i, e in enumerate(be.timeline) if e[0] == "map")
                assert exec_i < fence_i < map_i
                mx.eval(sb_f.k_buf, sb_f.v_buf)
                # Live remapped physical page `0x40E0` MUST remain 100% intact!
                assert bool(np.all(be.read_phys_page_u16(pool._ctx, live_pp) == 0x40E0))
            finally:
                # Restore original mapping cleanly before close
                orig_k = sb_f._slot_k_pages[0][0]
                assert orig_k is not None
                pool.map_pages(sb_f._k_buf_id, [sb_f._virt_page(0, 0)], [orig_k], deferred_fence=False)
                pool.release_pages([live_pp])

            # 3) Cross-buffer `alias_mapped_slot` & `export_prefix_pages` schedule `src` lazy zeros (0 NaN!)
            sb_src = SparseKvSlotBuffer(pool, b_slots=2, cap=64, n_kv=2, head_dim=64, dtype_name="bfloat16")
            sb_dst1 = SparseKvSlotBuffer(pool, b_slots=2, cap=64, n_kv=2, head_dim=64, dtype_name="bfloat16")
            sb_dst2 = SparseKvSlotBuffer(pool, b_slots=2, cap=64, n_kv=2, head_dim=64, dtype_name="bfloat16")
            try:
                sb_src.ensure_mapped_for_write(0, 0, tpp, deferred_fence=False)
                assert sb_src._has_unscheduled_zero is True
                sb_dst1.alias_mapped_slot(sb_src, 0, 0)
                assert sb_src._has_unscheduled_zero is False
                raw_dst1 = be.read_vpage_u16(pool._ctx, sb_dst1._k_buf_id, sb_dst1._virt_page(0, 0))
                assert int(np.sum(raw_dst1 == 0x7FC0)) == 0
                assert bool(np.all(raw_dst1 == 0))

                # Also test direct `export_prefix_pages` from a fresh unevaluated slot 1
                sb_src.ensure_mapped_for_write(1, 0, tpp, deferred_fence=False)
                assert sb_src._has_unscheduled_zero is True
                kp_ex, vp_ex = sb_src.export_prefix_pages(1, 0, tpp)
                try:
                    assert sb_src._has_unscheduled_zero is False
                    sb_dst2.map_aliased_pages(0, 0, kp_ex, vp_ex, deferred_fence=False)
                    raw_dst2 = be.read_vpage_u16(pool._ctx, sb_dst2._k_buf_id, sb_dst2._virt_page(0, 0))
                    assert int(np.sum(raw_dst2 == 0x7FC0)) == 0
                finally:
                    pool.release_pages(list(kp_ex) + list(vp_ex))
            finally:
                sb_dst2.close()
                sb_dst1.close()
                sb_src.close()

            # 4b) Direct `pool.unmap_pages(..., deferred_fence=True)` with unscheduled lazy zero emits ev_use!
            sb_u = SparseKvSlotBuffer(pool, b_slots=2, cap=64, n_kv=2, head_dim=64, dtype_name="bfloat16")
            try:
                sb_u.ensure_mapped_for_write(0, 0, tpp, deferred_fence=False)
                assert sb_u._has_unscheduled_zero is True
                be.timeline.clear()
                bf0 = be.begin_unmap_fences
                pool.unmap_pages(sb_u._k_buf_id, [sb_u._virt_page(0, 0)], deferred_fence=True)
                pool.commit_map_fence()
                assert be.begin_unmap_fences >= bf0 + 1
                assert sb_u._has_unscheduled_zero is False
                exec_i = next(i for i, e in enumerate(be.timeline) if e[0] == "zero_exec")
                fence_i = next(i for i, e in enumerate(be.timeline) if e[0] == "begin_unmap_fence")
                unmap_i = next(i for i, e in enumerate(be.timeline) if e[0] == "unmap")
                assert exec_i < fence_i < unmap_i
                # Remap original page before clean close
                orig_ku = sb_u._slot_k_pages[0][0]
                assert orig_ku is not None
                pool.map_pages(sb_u._k_buf_id, [sb_u._virt_page(0, 0)], [orig_ku], deferred_fence=False)
            finally:
                sb_u.close()

            # 4) `ensure_mapped_batch_for_write` rollback emits `ev_use` `begin_unmap_fence` (not conflated with map fence!)
            sb_rb = SparseKvSlotBuffer(pool, b_slots=2, cap=64, n_kv=2, head_dim=64, dtype_name="bfloat16")
            try:
                bf0 = be.begin_unmap_fences
                be.fail_zero_on_call = be.zero_calls + 1
                be.fail_zero_exc = RuntimeError("injected zero fail for ev_use check")
                with pytest.raises(RuntimeError, match="injected zero fail"):
                    sb_rb.ensure_mapped_batch_for_write([0], [0], tpp, deferred_fence=False)
                be.fail_zero_on_call = None
                be.fail_zero_exc = None
                assert be.begin_unmap_fences >= bf0 + 1
                assert sb_rb.slot_mapped_pages(0) == (0, 0)
            finally:
                sb_rb.close()
        finally:
            sb_f.close()

        # 5) QSA `_SparseQSAKVStorage.alias_prefix_from_slot(..., deferred_fence=True)` with
        #    empty prefix + mapped trailing page emits `ev_use` `begin_unmap_fence` before `q4` unmap!
        c_qsa = BatchQSAKVCache(
            b_slots=2,
            cap=2048,
            n_kv_heads=2,
            head_dim=64,
            index_head_dim=32,
            kv_mode="q4_quarot",
            group_size=64,
            bf16_window=False,
            sparse_pool=pool,
            layer_idx=0,
        )
        try:
            assert c_qsa._sparse is not None
            gran = c_qsa._sparse.lcm_toks_per_page
            # Map src slot 0 at [0, gran) and dst slot 1 ONLY at trailing [gran, 2*gran) (prefix empty on dst!)
            c_qsa._sparse.ensure_mapped([0], [0], gran, deferred_fence=False)
            c_qsa._sparse.ensure_mapped([1], [gran], gran, deferred_fence=False)
            assert any(p._has_unscheduled_zero for p in c_qsa._sparse.planes)
            be.timeline.clear()
            bf0 = be.begin_unmap_fences
            c_qsa._sparse.alias_prefix_from_slot(0, 1, gran, deferred_fence=True)
            pool.commit_map_fence()
            assert be.begin_unmap_fences >= bf0 + 1
            exec_i = next(i for i, e in enumerate(be.timeline) if e[0] == "zero_exec")
            fence_i = next(i for i, e in enumerate(be.timeline) if e[0] == "begin_unmap_fence")
            unmap_i = next(i for i, e in enumerate(be.timeline) if e[0] == "unmap")
            assert exec_i < fence_i < unmap_i
        finally:
            c_qsa.close()
        assert pool.allocated_phys_pages == 0


def test_v5eh_zero_spurious_layer0_zero_pages_and_base_exception_close_leaks_cpu() -> None:
    """Verify Layer-1 V-map failure & Layer-1 CoW+OOM under `deferred_fence=True` emit 0 spurious
    `zero_pages` on rolled-back Layer 0, and `BaseException`/`close()` errors leak 0 pages & 0 vbufs.
    """
    be = _BundleSparseMockBackend(page_size_bytes=4096)

    # 1) Layer-1 V-map failure under `SparseKvLayerGroup` -> 0 spurious `zero_pages` on Layer 0!
    with SparseKvPagePool(max_phys_pages=32, page_size_bytes=4096, backend=be) as pool:
        sb0 = SparseKvSlotBuffer(pool, b_slots=2, cap=64, n_kv=2, head_dim=64, dtype_name="bfloat16")
        sb1 = SparseKvSlotBuffer(pool, b_slots=2, cap=64, n_kv=2, head_dim=64, dtype_name="bfloat16")
        grp = SparseKvLayerGroup((sb0, sb1))
        try:
            tpp = sb0.toks_per_page
            z_before = be.zero_calls
            # Layer 0 maps K (call+1), V (call+2); Layer 1 maps K (call+3), V fails (call+4)!
            be.fail_map_on_call = be.map_calls + 4
            be.fail_map_exc = RuntimeError("injected L1 V-map fail")
            with pytest.raises(RuntimeError, match="injected L1 V-map fail"):
                grp.ensure_mapped_batch_for_write([0], [0], tpp, deferred_fence=False)
            be.fail_map_on_call = None
            be.fail_map_exc = None
            assert be.zero_calls == z_before, "Layer-1 V-map rollback must NOT flush Layer-0 pending zeros!"
            assert pool.allocated_phys_pages == 0
            assert sb0.slot_mapped_pages(0) == (0, 0)
            assert sb1.slot_mapped_pages(0) == (0, 0)
        finally:
            sb0.close()
            sb1.close()
        assert pool.allocated_phys_pages == 0

    # 2) Layer-1 CoW + alloc OOM under `SparseKvLayerGroup` -> 0 spurious `zero_pages` on Layer 0!
    # Initial: Layer 1 slot 0 & slot 1 share page 0 (2 pages allocated).
    # Write slot 1 range [0, 2*tpp):
    # - Layer 0 needs 2 pairs = 4 pages (allocated=6, pending zero queued!).
    # - Layer 1 needs CoW on page 0 (2 pages -> allocated=8) + fresh page 1 (2 pages -> needs 10 > 8 -> OOM!).
    with SparseKvPagePool(max_phys_pages=8, page_size_bytes=4096, backend=be) as pool2:
        sb0 = SparseKvSlotBuffer(pool2, b_slots=2, cap=64, n_kv=2, head_dim=64, dtype_name="bfloat16")
        sb1 = SparseKvSlotBuffer(pool2, b_slots=2, cap=64, n_kv=2, head_dim=64, dtype_name="bfloat16")
        grp2 = SparseKvLayerGroup((sb0, sb1))
        try:
            tpp = sb0.toks_per_page
            sb1.ensure_mapped_for_write(0, 0, tpp, deferred_fence=False)
            sb1.alias_prefix_from_slot(0, 1, tpp, deferred_fence=False)
            orig_k1, orig_v1 = sb1._slot_k_pages[0][0], sb1._slot_v_pages[0][0]
            assert orig_k1 is not None and orig_v1 is not None
            z_before = be.zero_calls
            with pytest.raises(MemoryError):
                grp2.ensure_mapped_batch_for_write([1], [0], 2 * tpp, deferred_fence=False)
            assert be.zero_calls == z_before, "Layer-1 CoW+OOM must NOT flush Layer-0 pending zeros!"
            assert pool2.allocated_phys_pages == 2
            assert sb0.slot_mapped_pages(1) == (0, 0)
            assert sb1._slot_k_pages[1][0] == orig_k1 and sb1._slot_v_pages[1][0] == orig_v1
            assert pool2.page_refcount(orig_k1) == 2 and pool2.page_refcount(orig_v1) == 2
        finally:
            sb0.close()
            sb1.close()
        assert pool2.allocated_phys_pages == 0

    # 3) `KeyboardInterrupt` (BaseException) during V-map or zero_pages leaks 0 pages!
    with SparseKvPagePool(max_phys_pages=32, page_size_bytes=4096, backend=be) as pool3:
        sb = SparseKvSlotBuffer(pool3, b_slots=2, cap=64, n_kv=2, head_dim=64, dtype_name="bfloat16")
        try:
            tpp = sb.toks_per_page
            be.fail_map_on_call = be.map_calls + 2  # K succeeds, V raises KeyboardInterrupt
            be.fail_map_exc = KeyboardInterrupt("simulated ctrl-c")
            with pytest.raises(KeyboardInterrupt):
                sb.ensure_mapped_batch_for_write([0], [0], tpp, deferred_fence=False)
            be.fail_map_on_call = None
            be.fail_map_exc = None
            assert pool3.allocated_phys_pages == 0
            assert sb._slot_k_pages[0][0] is None and sb._slot_v_pages[0][0] is None
            assert not pool3.has_uncommitted_fence

            # KeyboardInterrupt during zero_pages
            be.fail_zero_on_call = be.zero_calls + 1
            be.fail_zero_exc = KeyboardInterrupt("simulated zero ctrl-c")
            with pytest.raises(KeyboardInterrupt):
                sb.ensure_mapped_batch_for_write([0], [0], tpp, deferred_fence=False)
            be.fail_zero_on_call = None
            be.fail_zero_exc = None
            assert pool3.allocated_phys_pages == 0
            assert sb._slot_k_pages[0][0] is None and sb._slot_v_pages[0][0] is None
            assert not pool3.has_uncommitted_fence
        finally:
            sb.close()
        assert pool3.allocated_phys_pages == 0

    # 4) Error in `_schedule_unscheduled_zeros_locked` during `close()` leaks 0 physical pages & 0 vbufs!
    with SparseKvPagePool(max_phys_pages=32, page_size_bytes=4096, backend=be) as pool4:
        sb = SparseKvSlotBuffer(pool4, b_slots=2, cap=64, n_kv=2, head_dim=64, dtype_name="bfloat16")
        sb.ensure_mapped_for_write(0, 0, sb.toks_per_page, deferred_fence=False)
        assert sb._has_unscheduled_zero is True
        assert pool4.allocated_phys_pages == 2
        assert len(pool4._vbuf_pages) == 2

        orig_sched = pool4._schedule_unscheduled_zeros_locked

        def _boom_sched(*args: Any, **kwargs: Any) -> int:
            raise RuntimeError("injected schedule_zeros failure in close")

        pool4._schedule_unscheduled_zeros_locked = _boom_sched  # type: ignore[method-assign]
        try:
            with pytest.raises(RuntimeError, match="injected schedule_zeros failure in close"):
                sb.close()
        finally:
            pool4._schedule_unscheduled_zeros_locked = orig_sched  # type: ignore[method-assign]
        assert sb._closed is True
        assert pool4.allocated_phys_pages == 0
        assert len(pool4._vbuf_pages) == 0


def test_v5eh_lse_log2_merge_inf_empty_nan_and_finite_parity_cpu() -> None:
    """Verify `_merge_lse_log2` & `merge_attention_lse_log2` return 0 NaN across all
    (finite/-1e38/-inf/+inf) pairs, recover exact valid output on empty-branch NaN,
    and preserve 0.0 ULP finite parity.
    """
    vals = [5.0, 3.0, -1e38, float("-inf"), float("+inf")]
    for a in vals:
        for b in vals:
            l1 = mx.array([[[[a]]]], dtype=mx.float32)
            l2 = mx.array([[[[b]]]], dtype=mx.float32)
            m_lse = _merge_lse_log2(l1, l2)
            mx.eval(m_lse)
            v_lse = float(np.asarray(m_lse).item())
            assert not np.isnan(v_lse), f"_merge_lse_log2({a}, {b}) returned NaN"

            o1 = mx.array([[[[3.0, -2.0]]]], dtype=mx.float32)
            o2 = mx.array([[[[1.5, 4.0]]]], dtype=mx.float32)
            merged = merge_attention_lse_log2(o1, l1, o2, l2, out_dtype=mx.float32)
            mx.eval(merged)
            arr = np.asarray(merged)
            assert not np.any(np.isnan(arr)), f"merge_attention_lse_log2({a}, {b}) returned NaN: {arr}"

    # Empty-branch NaN poisoning recovery (both branch 2 empty and branch 1 empty and both empty)
    valid_out = mx.array([[[[3.0, -2.0]]]], dtype=mx.float32)
    nan_out = mx.array([[[[float("nan"), float("nan")]]]], dtype=mx.float32)
    l_valid = mx.array([[[[5.0]]]], dtype=mx.float32)
    l_empty = mx.array([[[[-1e38]]]], dtype=mx.float32)

    r1 = merge_attention_lse_log2(valid_out, l_valid, nan_out, l_empty, out_dtype=mx.float32)
    r2 = merge_attention_lse_log2(nan_out, l_empty, valid_out, l_valid, out_dtype=mx.float32)
    r3 = merge_attention_lse_log2(nan_out, l_empty, nan_out, l_empty, out_dtype=mx.float32)
    mx.eval(r1, r2, r3)
    assert np.array_equal(np.asarray(r1).reshape(-1), np.array([3.0, -2.0], dtype=np.float32))
    assert np.array_equal(np.asarray(r2).reshape(-1), np.array([3.0, -2.0], dtype=np.float32))
    assert np.array_equal(np.asarray(r3).reshape(-1), np.array([0.0, 0.0], dtype=np.float32))

    # Exact 0.0 ULP parity on finite inputs vs direct formula
    rng = np.random.default_rng(2026)
    o1_np = rng.normal(size=(2, 4, 3, 16)).astype(np.float32)
    o2_np = rng.normal(size=(2, 4, 3, 16)).astype(np.float32)
    l1_np = rng.uniform(-10.0, 10.0, size=(2, 4, 3, 1)).astype(np.float32)
    l2_np = rng.uniform(-10.0, 10.0, size=(2, 4, 3, 1)).astype(np.float32)
    o1_mx, o2_mx = mx.array(o1_np), mx.array(o2_np)
    l1_mx, l2_mx = mx.array(l1_np), mx.array(l2_np)
    got_out = merge_attention_lse_log2(o1_mx, l1_mx, o2_mx, l2_mx, out_dtype=mx.float32)
    got_lse = _merge_lse_log2(l1_mx, l2_mx)
    mx.eval(got_out, got_lse)

    # Compute exact FP32 reference with standard finite subtraction (l1 - m, l2 - m)
    m_ref = mx.maximum(l1_mx, l2_mx)
    ln2 = mx.array(float(np.log(2.0)), dtype=mx.float32)
    w1_ref = mx.exp((l1_mx - m_ref) * ln2)
    w2_ref = mx.exp((l2_mx - m_ref) * ln2)
    out_ref = (o1_mx * w1_ref + o2_mx * w2_ref) * (1.0 / (w1_ref + w2_ref))
    lse_ref = m_ref + mx.log(w1_ref + w2_ref) * mx.array(float(1.0 / np.log(2.0)), dtype=mx.float32)
    mx.eval(out_ref, lse_ref)
    assert np.array_equal(np.asarray(got_out).view(np.uint32), np.asarray(out_ref).view(np.uint32))
    assert np.array_equal(np.asarray(got_lse).view(np.uint32), np.asarray(lse_ref).view(np.uint32))


# ---------------------------------------------------------------------------
# 4. fs-r585 Parts A2 & B + Lane AT Qwen3 Two-Cap Fix
# ---------------------------------------------------------------------------


def test_r585_standalone_quantized_kv_cache_defer_seal_oom_zero_leaks_cpu() -> None:
    """Standalone `QuantizedKVCache.seal_deferred_prefill()` Stripe-1 OOM leaks 0 physical pages
    on both fresh (`orig_n_sealed==0`) and pre-populated (`orig_n_sealed>0`) sparse caches.
    """
    be = _BundleSparseMockBackend(page_size_bytes=4096)
    rng = np.random.default_rng(77)

    # 1) Fresh sparse cache: Stripe-0 maps 12 pages (3 planes x 2 heads x 2 K/V); Stripe-1 needs next page -> OOM!
    # With head_dim=64, bits=4, group_size=64 -> words=8 uint32 (32B/tok => 128 toks/page),
    # scales/biases=1 bf16 (2B/tok => 2048 toks/page).
    # So 128 tokens fit in 1 page per plane (12 pages total); 256 tokens need 2nd words page (+4 pages = 16).
    with SparseKvPagePool(max_phys_pages=12, page_size_bytes=4096, backend=be) as pool_fresh:
        qc = QuantizedKVCache(
            bits=4,
            group_size=64,
            use_quarot=True,
            bf16_window=False,
            sparse_pool=pool_fresh,
            sparse_capacity=512,
        )
        k_in = mx.array(rng.normal(scale=0.25, size=(1, 2, 256, 64)).astype(np.float32), dtype=mx.bfloat16)
        v_in = mx.array(rng.normal(scale=0.25, size=(1, 2, 256, 64)).astype(np.float32), dtype=mx.bfloat16)
        qc.begin_deferred_prefill(expected_total_tokens=256)
        qc.write(k_in, v_in)
        with pytest.raises(MemoryError):
            qc.seal_deferred_prefill(eval_on_seal=False, seal_stripe=128)
        assert qc._sparse is None
        assert qc.n_sealed == 0
        assert qc.offset == 0
        assert pool_fresh.allocated_phys_pages == 0
        qc.close()

    # 2) Pre-populated sparse cache (`orig_n_sealed == 128`, 12 pages):
    #    Seal 256 more tokens (2 stripes of 128): Stripe-0 maps +4 pages (16 total), Stripe-1 OOMs!
    with SparseKvPagePool(max_phys_pages=16, page_size_bytes=4096, backend=be) as pool_pre:
        qc2 = QuantizedKVCache(
            bits=4,
            group_size=64,
            use_quarot=True,
            bf16_window=False,
            sparse_pool=pool_pre,
            sparse_capacity=512,
        )
        k0 = mx.array(rng.normal(scale=0.25, size=(1, 2, 128, 64)).astype(np.float32), dtype=mx.bfloat16)
        v0 = mx.array(rng.normal(scale=0.25, size=(1, 2, 128, 64)).astype(np.float32), dtype=mx.bfloat16)
        qc2.write(k0, v0)
        assert qc2.n_sealed == 128
        pre_pages = pool_pre.allocated_phys_pages
        assert pre_pages == 12
        k_ref, v_ref = qc2.fetch_dequantized(out_dtype=mx.bfloat16)
        mx.eval(k_ref, v_ref)

        k_more = mx.array(rng.normal(scale=0.25, size=(1, 2, 256, 64)).astype(np.float32), dtype=mx.bfloat16)
        v_more = mx.array(rng.normal(scale=0.25, size=(1, 2, 256, 64)).astype(np.float32), dtype=mx.bfloat16)
        qc2.begin_deferred_prefill(expected_total_tokens=384)
        qc2.write(k_more, v_more)
        with pytest.raises(MemoryError):
            qc2.seal_deferred_prefill(eval_on_seal=False, seal_stripe=128)
        assert qc2._sparse is not None
        assert qc2.n_sealed == 128
        assert qc2.offset == 128
        assert pool_pre.allocated_phys_pages == pre_pages
        k_after, v_after = qc2.fetch_dequantized(out_dtype=mx.bfloat16)
        mx.eval(k_after, v_after)
        assert np.array_equal(np.asarray(k_after.astype(mx.float32)), np.asarray(k_ref.astype(mx.float32)))
        assert np.array_equal(np.asarray(v_after.astype(mx.float32)), np.asarray(v_ref.astype(mx.float32)))
        qc2.close()
        assert pool_pre.allocated_phys_pages == 0

    # 3) BF16-window (`Sink8+Hot32`) fresh + pre-populated Stripe-1 OOM -> 0 leaked pages!
    with SparseKvPagePool(max_phys_pages=12, page_size_bytes=4096, backend=be) as pool_win:
        qc_w = QuantizedKVCache(
            bits=4,
            group_size=64,
            use_quarot=True,
            bf16_window=True,
            n_sinks=8,
            n_hot=32,
            page_size=32,
            sparse_pool=pool_win,
            sparse_capacity=512,
        )
        # 8 sinks + 256 sealed + 32 hot = 296 tokens; stripe=168 seals 128 on Stripe 0 (12 pages), then Stripe 1 OOMs!
        k_w = mx.array(rng.normal(scale=0.25, size=(1, 2, 296, 64)).astype(np.float32), dtype=mx.bfloat16)
        v_w = mx.array(rng.normal(scale=0.25, size=(1, 2, 296, 64)).astype(np.float32), dtype=mx.bfloat16)
        qc_w.begin_deferred_prefill(expected_total_tokens=296)
        qc_w.write(k_w, v_w)
        with pytest.raises(MemoryError):
            qc_w.seal_deferred_prefill(eval_on_seal=False, seal_stripe=168)
        assert qc_w._sparse is None
        assert qc_w.sink_len == 0 and qc_w.n_sealed == 0 and qc_w.hot_len == 0 and qc_w.offset == 0
        assert pool_win.allocated_phys_pages == 0
        qc_w.close()


def test_r585_qwen3_growing_kv_cache_plane2_oom_zero_wasted_zero_fills_cpu() -> None:
    """`GrowingKVCache.ensure_mapped()` Plane-2 OOM prunes Plane-1 pending zeros BEFORE
    `commit_map_fence()`, causing 0 wasted zero-fill calls / 0 pages zeroed and 0 leaked pages.
    """
    be = _BundleSparseMockBackend(page_size_bytes=4096)
    # 3 planes x 2 heads x 2 (K+V) = 12 pages; budget 8 pages -> Plane 0 (uint32) + Plane 1 (bf16 s) succeed, Plane 2 OOM!
    with SparseKvPagePool(max_phys_pages=8, page_size_bytes=4096, backend=be) as pool:
        gkv = GrowingKVCache(
            kv_i8="q4_quarot",
            kv_bf16_window=False,
            sparse_pool=pool,
            sparse_capacity=512,
        )
        assert gkv._qcache is not None
        gkv._qcache._ensure_capacity(1, 2, 64, 64, mx.bfloat16)
        z_before = be.zero_calls
        z_pages_before = be.zeroed_phys_pages
        with pytest.raises(MemoryError):
            gkv.ensure_mapped([0], 16, slot_ids=[0])
        assert be.zero_calls == z_before
        assert be.zeroed_phys_pages == z_pages_before
        assert pool.allocated_phys_pages == 0
        assert not pool.has_uncommitted_fence
        gkv.close()


def test_r585_qwen3_resident_cold_lm_head_weight_counting_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Resident `nn.Module` (`nn.Linear`/`nn.QuantizedLinear`) stored on `_cold_lm_head` is counted
    accurately without double-counting in both `engine.py` and `rolling.py`.
    """
    monkeypatch.setattr(mx, "get_active_memory", lambda: 0, raising=False)

    class _DummyModel(nn.Module):
        def __init__(self, *, tie_cold: bool = False) -> None:
            super().__init__()
            self.trunk = nn.Linear(64, 64, bias=False)
            self.layers: list[Any] = []
            self.cfg = None
            cold = nn.Linear(64, 256, bias=False)
            if tie_cold:
                # Tied weight already present in `self.parameters()` -> MUST NOT double-count!
                cold.weight = self.trunk.weight
            self._cold_lm_head = cold

    m_sep = _DummyModel(tie_cold=False)
    assert "_cold_lm_head" not in m_sep.parameters()
    trunk_bytes = int(m_sep.trunk.weight.nbytes)
    cold_bytes = int(m_sep._cold_lm_head.weight.nbytes)
    expected_total = trunk_bytes + cold_bytes + (64 << 20)

    est_eng = estimate_qwen3_resident_model_and_runtime_bytes(m_sep, b_slots=1)
    est_roll = _estimate_qwen3_model_and_runtime_bytes(m_sep, b_slots=1, gdn_state_mode="fp32")
    assert est_eng == expected_total
    assert est_roll == expected_total

    # Tied weight shared with `model.parameters()` must NOT be double-counted!
    m_tied = _DummyModel(tie_cold=True)
    expected_tied = trunk_bytes + (64 << 20)
    assert estimate_qwen3_resident_model_and_runtime_bytes(m_tied, b_slots=1) == expected_tied
    assert _estimate_qwen3_model_and_runtime_bytes(m_tied, b_slots=1, gdn_state_mode="fp32") == expected_tied

    # QuantizedLinear resident `_cold_lm_head` counts weight + scales + biases!
    q_cold = nn.QuantizedLinear(64, 256, bias=False, group_size=64, bits=4)
    m_q = _DummyModel(tie_cold=False)
    m_q._cold_lm_head = q_cold
    q_cold_bytes = sum(int(a.nbytes) for a in q_cold.parameters().values() if isinstance(a, mx.array))
    assert q_cold_bytes > 0
    expected_q = trunk_bytes + q_cold_bytes + (64 << 20)
    assert estimate_qwen3_resident_model_and_runtime_bytes(m_q, b_slots=1) == expected_q
    assert _estimate_qwen3_model_and_runtime_bytes(m_q, b_slots=1, gdn_state_mode="fp32") == expected_q

    # Non-`nn.Module` cold LM head with `wired_bytes=0` (e.g. cold/unwired stub) adds 0 bytes cleanly
    m_nonmod = _DummyModel(tie_cold=False)
    m_nonmod._cold_lm_head = SimpleNamespace(wired_bytes=0)  # type: ignore[assignment]
    expected_nonmod = trunk_bytes + (64 << 20)
    assert estimate_qwen3_resident_model_and_runtime_bytes(m_nonmod, b_slots=1) == expected_nonmod
    assert _estimate_qwen3_model_and_runtime_bytes(m_nonmod, b_slots=1, gdn_state_mode="fp32") == expected_nonmod


def test_lane_at_qwen3_quant_sparse_budget_fail_closed_and_env_wired_limit_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`recommended_qwen3_quant_sparse_kv_budget_bytes` fails closed (`MemoryError`) on
    `host_ram_bytes <= 0` and honors `FAST_WORKER_SAFE_WIRED_LIMIT_BYTES` when `wired_limit_bytes is None`.
    """
    monkeypatch.delenv("FAST_WORKER_SAFE_WIRED_LIMIT_BYTES", raising=False)

    # 1) `host_ram_bytes <= 0` with no wired limit fails closed with MemoryError
    for bad_host in (0, -1):
        with pytest.raises(MemoryError, match="Two-Cap"):
            recommended_qwen3_quant_sparse_kv_budget_bytes(
                n_full_layers=4,
                b_slots=2,
                cap=4096,
                n_kv=2,
                head_dim=128,
                kv_mode="q4_quarot",
                host_ram_bytes=bad_host,
                model_and_runtime_bytes=1 << 30,
            )

    # Live host probe returning 0 with env unset also fails closed
    monkeypatch.setattr("fast_qwen3.engine.host_phys_memory_bytes", lambda **_: 0)
    with pytest.raises(MemoryError, match="Two-Cap"):
        recommended_qwen3_quant_sparse_kv_budget_bytes(
            n_full_layers=4,
            b_slots=2,
            cap=4096,
            n_kv=2,
            head_dim=128,
            kv_mode="q4_quarot",
            host_ram_bytes=None,
            model_and_runtime_bytes=1 << 30,
        )

    # 2) Live-host path (`host_ram_bytes=None`) honors `FAST_WORKER_SAFE_WIRED_LIMIT_BYTES`
    monkeypatch.setattr("fast_qwen3.engine.host_phys_memory_bytes", lambda **_: 24 << 30)
    monkeypatch.setenv("FAST_WORKER_SAFE_WIRED_LIMIT_BYTES", str(3 << 30))
    budget_env = recommended_qwen3_quant_sparse_kv_budget_bytes(
        n_full_layers=8,
        b_slots=8,
        cap=65536,
        n_kv=4,
        head_dim=256,
        kv_mode="q4_quarot",
        host_ram_bytes=None,
        wired_limit_bytes=None,
        model_and_runtime_bytes=2 << 30,
    )
    assert 0 < budget_env <= (1 << 30)
    with pytest.raises(MemoryError, match="Two-Cap"):
        recommended_qwen3_quant_sparse_kv_budget_bytes(
            n_full_layers=8,
            b_slots=8,
            cap=65536,
            n_kv=4,
            head_dim=256,
            kv_mode="q4_quarot",
            host_ram_bytes=None,
            wired_limit_bytes=None,
            model_and_runtime_bytes=3 << 30,
        )

    # 3) Explicit non-positive / bool `wired_limit_bytes` fails with ValueError
    for bad_w in (0, -1, True):
        with pytest.raises(ValueError, match="wired_limit_bytes"):
            recommended_qwen3_quant_sparse_kv_budget_bytes(
                n_full_layers=2,
                b_slots=2,
                cap=1024,
                n_kv=2,
                head_dim=128,
                kv_mode="q4_quarot",
                host_ram_bytes=16 << 30,
                wired_limit_bytes=bad_w,  # type: ignore[arg-type]
                model_and_runtime_bytes=1 << 30,
            )


# ---------------------------------------------------------------------------
# 5. Blind-Review Regressions (Findings 1-4)
# ---------------------------------------------------------------------------


def test_review_f1_export_prefix_pages_unfenced_zero_requires_ev_use_fence_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After `export_prefix_pages` calls `mx.async_eval` without `ev_use`, overlapping
    sibling `pool.map_pages`, `pool.unmap_pages(deferred_fence=True)`, `alias_prefix_from_slot(deferred_fence=True)`,
    and QSA `alias_prefix_from_slot(deferred_fence=True)` MUST emit `begin_unmap_fence()`, while
    disjoint virtual pages emit 0 spurious fences.
    """
    be = _BundleSparseMockBackend(page_size_bytes=4096, poison_u16=0x7FC0, lazy_zero=True)
    _install_lazy_eval_hooks(monkeypatch, be)
    with SparseKvPagePool(max_phys_pages=64, page_size_bytes=4096, backend=be) as pool:
        sb = SparseKvSlotBuffer(
            pool,
            b_slots=3,
            cap=64,
            n_kv=2,
            head_dim=64,
            dtype_name="bfloat16",
            single_buffer=False,
        )
        try:
            tpp = sb.toks_per_page
            vp0 = sb._virt_page(0, 0)
            vp1 = sb._virt_page(1, 0)
            vp2 = sb._virt_page(2, 0)

            # (a) export_prefix_pages(0) schedules lazy zeros on {vp0, vp1} -> _unfenced_zero_vpages;
            # disjoint vp2 map_pages emits 0 fences; overlapping vp1 map_pages emits ev_use BEFORE map_pages!
            sb.ensure_mapped_batch_for_write([0, 1], [0, 0], tpp, deferred_fence=False)
            assert sb._has_unscheduled_zero is True
            assert {vp0, vp1}.issubset(sb._unscheduled_zero_vpages)
            ek, ev = sb.export_prefix_pages(0, 0, tpp)
            try:
                assert sb._has_unscheduled_zero is False
                assert sb._has_unfenced_zero is True
                assert vp1 in sb._unfenced_zero_vpages
                assert vp2 not in sb._unfenced_zero_vpages

                fresh_disjoint = pool.alloc_pages(1)[0]
                live_kp = pool.alloc_pages(1)[0]
                try:
                    be.fill_phys_page_u16(pool._ctx, live_kp, 0x4120)
                    fences_before = be.begin_unmap_fences
                    pool.map_pages(sb._k_buf_id, [vp2], [fresh_disjoint], deferred_fence=True)
                    assert be.begin_unmap_fences == fences_before, (
                        "Disjoint virtual page should not trigger spurious begin_unmap_fence"
                    )
                    pool.commit_map_fence()
                    assert sb._has_unfenced_zero is True

                    tl_before = len(be.timeline)
                    fences_before = be.begin_unmap_fences
                    pool.map_pages(sb._k_buf_id, [vp1], [live_kp], deferred_fence=False)
                    assert be.begin_unmap_fences == fences_before + 1
                    new_events = [e[0] for e in be.timeline[tl_before:]]
                    assert new_events.index("begin_unmap_fence") < new_events.index("map")
                    assert sb._has_unfenced_zero is False
                    assert not sb._unfenced_zero_vpages
                    assert int(be.read_phys_page_u16(pool._ctx, live_kp)[0]) == 0x4120
                finally:
                    pool.unmap_pages(sb._k_buf_id, [vp2], deferred_fence=False)
                    pool.release_pages([fresh_disjoint, live_kp])
            finally:
                pool.release_pages(list(ek) + list(ev))

            # (b) export_prefix_pages -> overlapping unmap_pages(deferred_fence=True) emits ev_use BEFORE unmap_pages
            sb.reset_slots([0, 1], deferred_fence=False, force_unmap=True)
            sb.ensure_mapped_batch_for_write([0, 1], [0, 0], tpp, deferred_fence=False)
            ek2, ev2 = sb.export_prefix_pages(0, 0, tpp)
            try:
                assert sb._has_unfenced_zero is True and vp1 in sb._unfenced_zero_vpages
                tl_before = len(be.timeline)
                fences_before = be.begin_unmap_fences
                pool.unmap_pages(sb._k_buf_id, [vp1], deferred_fence=True)
                pool.commit_map_fence()
                assert be.begin_unmap_fences == fences_before + 1
                new_events = [e[0] for e in be.timeline[tl_before:]]
                assert new_events.index("begin_unmap_fence") < new_events.index("unmap")
                assert sb._has_unfenced_zero is False
            finally:
                pool.release_pages(list(ek2) + list(ev2))

            # (c) export_prefix_pages -> overlapping alias_prefix_from_slot(0, 1, deferred_fence=True) emits ev_use
            sb.reset_slots([0, 1], deferred_fence=False, force_unmap=True)
            sb.ensure_mapped_batch_for_write([0, 1], [0, 0], tpp, deferred_fence=False)
            ek3, ev3 = sb.export_prefix_pages(0, 0, tpp)
            try:
                assert sb._has_unfenced_zero is True and vp1 in sb._unfenced_zero_vpages
                tl_before = len(be.timeline)
                fences_before = be.begin_unmap_fences
                sb.alias_prefix_from_slot(0, 1, tpp, deferred_fence=True)
                pool.commit_map_fence()
                assert be.begin_unmap_fences == fences_before + 1
                new_events = [e[0] for e in be.timeline[tl_before:]]
                assert new_events.index("begin_unmap_fence") < new_events.index("map")
            finally:
                pool.release_pages(list(ek3) + list(ev3))
        finally:
            sb.close()

        # (d) QSA `_SparseQSAKVStorage`: export_prefix_pages -> alias_prefix_from_slot(deferred_fence=True) emits ev_use
        qsa_cache = BatchQSAKVCache(
            b_slots=2,
            cap=512,
            n_kv_heads=2,
            head_dim=64,
            index_head_dim=32,
            kv_mode="bf16",
            bf16_window=False,
            sparse_pool=pool,
        )
        try:
            assert qsa_cache._sparse is not None
            gran = qsa_cache._sparse.lcm_toks_per_page
            qsa_cache._sparse.ensure_mapped([0, 1], [0, 0], gran)
            exported_q = qsa_cache._sparse.export_prefix_pages(0, 0, gran)
            try:
                assert any(p._has_unfenced_zero for p in qsa_cache._sparse.planes)
                tl_before = len(be.timeline)
                fences_before = be.begin_unmap_fences
                qsa_cache._sparse.alias_prefix_from_slot(0, 1, gran, deferred_fence=True)
                pool.commit_map_fence()
                assert be.begin_unmap_fences == fences_before + 1
                new_events = [e[0] for e in be.timeline[tl_before:]]
                assert new_events.index("begin_unmap_fence") < new_events.index("map")
            finally:
                for kp_q, vp_q in exported_q:
                    pool.release_pages(list(kp_q) + list(vp_q))
        finally:
            qsa_cache.close()
        assert pool.allocated_phys_pages == 0


def test_review_f2_close_deferred_pages_and_reset_slots_fault_zero_leaks_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When `reset_slots` raises at `begin_unmap_fence()` OR `unmap_pages()` during `close()`
    while deferred pages are active, `pool._deferred_pages`, `allocated_phys_pages`, and
    `_vbuf_pages` MUST all drop to 0 cleanly.
    """
    for fail_point in ("begin_unmap_fence", "unmap_pages"):
        be = _BundleSparseMockBackend(page_size_bytes=4096)
        with SparseKvPagePool(
            max_phys_pages=16,
            page_size_bytes=4096,
            deferred_unmap_low_watermark=0,
            backend=be,
        ) as pool:
            sb = SparseKvSlotBuffer(
                pool,
                b_slots=2,
                cap=64,
                n_kv=2,
                head_dim=64,
                dtype_name="bfloat16",
            )
            tpp = sb.toks_per_page
            sb.ensure_mapped_for_write(0, 0, tpp, deferred_fence=False)
            assert pool.allocated_phys_pages == 2
            sb.reset_slots([0], deferred_fence=False, force_unmap=False)
            assert sb._deferred_page_pairs == 1
            assert pool._deferred_pages == 2

            orig_fn = getattr(be, fail_point)

            def _boom(*args: Any, **kwargs: Any) -> Any:
                raise RuntimeError(f"injected {fail_point} failure")

            monkeypatch.setattr(be, fail_point, _boom)
            try:
                with pytest.raises(RuntimeError, match=f"injected {fail_point} failure"):
                    sb.close()
            finally:
                monkeypatch.setattr(be, fail_point, orig_fn)

            assert sb._closed is True
            assert sb._deferred_page_pairs == 0
            assert pool._deferred_pages == 0, f"{fail_point}: _deferred_pages leaked"
            assert pool.allocated_phys_pages == 0, f"{fail_point}: phys pages leaked"
            assert len(pool._vbuf_pages) == 0, f"{fail_point}: vbufs leaked"


def test_review_f3_multilayer_cow_plus_deferred_reclaim_and_retired_oom_no_spurious_zeros_cpu() -> None:
    """Multi-layer `SparseKvLayerGroup` with Layer-0 fresh float map -> Layer-1 CoW (clearing
    `_has_uncommitted_fence`) -> Layer-2 `_reclaim_deferred_for_alloc_locked` + retired buffer ->
    Layer-2 OOM MUST emit 0 spurious `zero_pages` calls on rolled-back Layer 0 and leak 0 pages.
    """
    be = _BundleSparseMockBackend(page_size_bytes=4096)
    # Initial:
    # - l1 shared page 0 on slots [0, 1] -> 2 pages (refcount=2)
    # - l2 deferred page 0 on slot 1 -> 2 pages (deferred, reclaimable!)
    # - retired cross-thread stub -> 2 pages (held in _retired_cross_thread)
    # Total initially allocated = 6 pages out of max_phys_pages = 10 (4 free).
    # In transaction writing slot 0 across [0, 2*tpp) on [l0, l1, l2]:
    # - l0 maps 1 page pair? Let's write [0, tpp) on l0 (2 pages -> 8 alloc, 2 free),
    #   l1 CoWs page 0 (2 pages -> 10 alloc, 0 free, clears _has_uncommitted_fence!),
    #   l2 needs 4 pages? Let's make l0/l1/l2 write [0, 2*tpp) with l0 already having page 1,
    #   OR simply make max_phys_pages=10, l0 writes 2 pages (0..tpp) + l1 CoW 2 pages + l2 needs 4 pages (2 heads*2)!
    # Even simpler: give l0 & l1 `n_kv=2, head_dim=64` (2 pages/pair) and l2 `n_kv=2, head_dim=64`:
    # max_phys_pages=12, initially:
    #   l1 slot 0+1 shared page 0 & page 1 = 4 pages (or just page 0 = 2 pages, page 1 = 2 pages on l0/l1!)
    #   Wait: SparseKvLayerGroup requires identical geometry, so let's write `[0, 2*tpp)`!
    #   Pre-map:
    #   - l0 slot 0 has page 1 mapped (2 pages), page 0 unmapped -> needs 2 fresh pages (queues pending zero!)
    #   - l1 slot 0 has page 0 shared with slot 1 (2 pages, refcount=2) AND page 1 private (2 pages) -> CoW 2 pages, 0 new!
    #   - l2 slot 0 has page 0 & page 1 UNMAPPED (needs 4 fresh pages), and slot 1 has 1 deferred page pair (2 pages)!
    #   - Cross-thread retired buffer holds 2 pages in `_retired_cross_thread`!
    #   Initial allocated = 2 (l0 p1) + 4 (l1) + 2 (l2 deferred) + 2 (retired) = 10 pages.
    #   Set max_phys_pages = 14 (4 free initially):
    #   - l0 allocates 2 pages (alloc=12, free=2) -> queues pending zero for l0 page 0!
    #   - l1 CoWs 2 pages (alloc=14, free=0) -> cow_copy_and_remap clears _has_uncommitted_fence!
    #   - l2 tries to alloc 4 pages (free=0 < 4):
    #       `_drain_retired_if_safe_locked()` MUST skip (depth > 0)!
    #       `_reclaim_deferred_for_alloc_locked(4)` reclaims l2's 2 deferred pages (alloc=12, free=2),
    #       keeping deferred_fence=True and NOT flushing l0's pending zero!
    #       free=2 < 4 -> raises MemoryError!
    with SparseKvPagePool(
        max_phys_pages=14,
        page_size_bytes=4096,
        deferred_unmap_low_watermark=0,
        backend=be,
    ) as pool:
        layers = [
            SparseKvSlotBuffer(pool, b_slots=2, cap=64, n_kv=2, head_dim=64, dtype_name="bfloat16")
            for _ in range(3)
        ]
        l0, l1, l2 = layers
        grp = SparseKvLayerGroup(layers)
        try:
            tpp = l0.toks_per_page
            # Pre-map l0 slot 0 page 1 (2 pages)
            l0.ensure_mapped_for_write(0, tpp, 2 * tpp, deferred_fence=False)
            # Pre-map l1 slot 0 page 0 (shared with slot 1) + page 1 private (4 pages total)
            l1.ensure_mapped_for_write(0, 0, 2 * tpp, deferred_fence=False)
            l1.alias_prefix_from_slot(0, 1, tpp, deferred_fence=False)
            orig_l1_k0 = l1._slot_k_pages[0][0]
            orig_l1_v0 = l1._slot_v_pages[0][0]
            assert orig_l1_k0 is not None and orig_l1_v0 is not None
            # Pre-map l2 slot 1 page 0 and reset to deferred (2 deferred pages)
            l2.ensure_mapped_for_write(1, 0, tpp, deferred_fence=False)
            l2.reset_slots([1], deferred_fence=False, force_unmap=False)
            assert l2._deferred_page_pairs == 1 and pool._deferred_pages == 2
            # Enqueue a cross-thread retired buffer holding 2 pages
            ret_sb = SparseKvSlotBuffer(
                pool, b_slots=1, cap=64, n_kv=2, head_dim=64, dtype_name="bfloat16"
            )
            ret_sb.ensure_mapped_for_write(0, 0, tpp, deferred_fence=False)
            ret_t = threading.Thread(target=ret_sb.close)
            ret_t.start()
            ret_t.join()
            assert len(pool._retired_cross_thread) == 1
            assert pool.allocated_phys_pages == 10

            z_before = be.zero_calls
            reclaims_before = pool.deferred_unmap_reclaims_total
            drain_depths: list[int] = []
            orig_drain = pool._drain_retired_locked

            def _spy_drain() -> int:
                drain_depths.append(pool._defer_pending_zero_flush_depth)
                return orig_drain()

            pool._drain_retired_locked = _spy_drain  # type: ignore[method-assign]
            try:
                with pytest.raises(MemoryError):
                    grp.ensure_mapped_batch_for_write([0], [0], 2 * tpp, deferred_fence=False)
            finally:
                pool._drain_retired_locked = orig_drain  # type: ignore[method-assign]

            assert pool.deferred_unmap_reclaims_total > reclaims_before, (
                "Test must exercise _reclaim_deferred_for_alloc_locked inside the multi-layer txn"
            )
            assert be.zero_calls == z_before, (
                "Layer-0 pending zero must NOT flush mid-transaction after Layer-1 CoW + Layer-2 reclaim"
            )
            assert all(d == 0 for d in drain_depths), (
                f"_drain_retired_locked ran while _defer_pending_zero_flush_depth > 0: {drain_depths}"
            )
            assert l0._slot_k_pages[0][0] is None and l0._slot_v_pages[0][0] is None
            assert l0._slot_k_pages[0][1] is not None
            assert l1._slot_k_pages[0][0] == orig_l1_k0 and l1._slot_v_pages[0][0] == orig_l1_v0
            assert pool.page_refcount(orig_l1_k0) == 2 and pool.page_refcount(orig_l1_v0) == 2
            assert not pool.has_uncommitted_fence
            assert pool._defer_pending_zero_flush_depth == 0

            # Drain any remaining retired buffers cleanly after transaction finishes
            pool.drain_retired_cross_thread()
            assert len(pool._retired_cross_thread) == 0
        finally:
            for ly in layers:
                ly.close()
        assert pool.allocated_phys_pages == 0


def test_review_f4_rolling_hybrid_hetero_numpy_slot_ids_cpu() -> None:
    """Heterogeneous `RollingHybridCache.ensure_sparse_pages_for_step` handles multi-element
    `np.ndarray` `slot_ids_host` and `start_positions_host` without raising `ValueError`.
    """
    be = _BundleSparseMockBackend(page_size_bytes=4096)
    with SparseKvPagePool(max_phys_pages=128, page_size_bytes=4096, backend=be) as pool:
        model = _make_fake_qwen3_model(n_full_layers=2)
        hc = RollingHybridCache(model, b_slots=2, cap=128, sparse_pool=pool)
        try:
            k_pfx = mx.zeros((1, 2, 16, 64), dtype=mx.bfloat16)
            v_pfx = mx.zeros((1, 2, 16, 64), dtype=mx.bfloat16)
            rk0 = hc.layer_caches[0]
            assert isinstance(rk0, RollingKVCache)
            rk0.attach_shared_prefix(k_pfx, v_pfx)
            hc._invalidate_sparse_layer_group_cache()

            assert hc.ensure_sparse_pages_for_step([0, 1], [16, 16], 1) > 0
            # Multi-element numpy arrays for slot_ids_host and/or start_positions_host must not fail!
            assert hc.ensure_sparse_pages_for_step(
                np.array([0, 1], dtype=np.int32),
                np.array([16, 16], dtype=np.int32),
                1,
            ) == 0
            assert hc.ensure_sparse_pages_for_step(
                np.array([0, 1], dtype=np.int32),
                [16, 16],
                1,
            ) == 0
            assert hc.ensure_sparse_pages_for_step(
                [0, 1],
                np.array([16, 16], dtype=np.int32),
                1,
            ) == 0
        finally:
            hc.close()
        assert pool.allocated_phys_pages == 0


# ---------------------------------------------------------------------------
# 6. Bare Import Hygiene (`python -S`)
# ---------------------------------------------------------------------------


def test_sparse_kv_bare_import_zero_mlx_zero_numpy_cpu() -> None:
    """`python -S` bare import of `fast_shared.sparse_kv` loads 0 `mlx` and 0 `numpy` modules."""
    pkg_src = str(Path(skv.__file__).resolve().parent.parent)
    code = (
        f"import sys; sys.path.insert(0, {pkg_src!r}); "
        "import fast_shared.sparse_kv as skv; "
        "bad = [m for m in sys.modules if m == 'mlx' or m.startswith('mlx.') "
        "or m == 'numpy' or m.startswith('numpy.')]; "
        "assert not bad, f'Unexpected MLX/numpy imports: {bad}'; "
        "assert callable(skv.release_sparse_shared_pins); "
        "assert callable(skv.defer_pending_zero_flushes); "
        "assert callable(skv.restore_sparse_slot_ranges_locked); "
        "assert callable(skv.unmap_sparse_trailing_pages); "
        "print('PYTHON_S_ZERO_MLX_NUMPY_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-S", "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    assert "PYTHON_S_ZERO_MLX_NUMPY_OK" in proc.stdout
