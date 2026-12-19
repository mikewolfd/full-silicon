"""Pure-CPU regression suite for `fs-cd6f` Parts A & B.

Covers:
  Part A — Sparse-KV Permanent Page/Vbuf Leaks, Multi-Pool Fix, QSA Alias Atomicity,
  and BaseException-safe close():
    1. `unmap_sparse_trailing_pages` (single-pool & multi-pool):
       - `begin_unmap_fence` fault leaves rows/counts untouched (0 leaked pages on close).
       - `unmap_pages` + `commit_map_fence` faults release all pages & never mask primary error.
       - `commit_map_fence` fault alone still releases all pages.
       - Multi-pool `(sb1_pool1, sb2_pool2)` routes unmaps/releases to each plane's own pool
         with 0 leaks on happy path and injected pool1/pool2 faults.
       - `slot_ids=(sid,)` scoped unmap leaves other slots intact.
    2. `rollback_sparse_targets`:
       - `begin_unmap_fence`, `unmap_pages`, `map_pages`, and `commit_map_fence` faults leave
         0 leaked physical pages after `sb.close()`.
    3. `restore_sparse_slot_ranges_locked`:
       - `begin_unmap_fence`, `map_pages`, `unmap_pages`, and `commit_map_fence` faults leave
         0 leaked physical pages and preserve primary exceptions.
    4. `SparseKvSlotBuffer.ensure_mapped_batch_for_write` CoW rollback:
       - `map_pages`, `begin_unmap_fence`, and `commit_map_fence` faults during CoW rollback
         never leak `cow_rel` physical pages and preserve the primary write error.
    5. `SparseKvPagePool._drain_retired_locked`:
       - Never drops `_retired_cross_thread` entries before `unmap_pages` succeeds.
       - `begin_unmap_fence`, `unmap_pages` (K fault, V-after-K fault, multi-item partial fault),
         and `commit_map_fence` faults preserve primary errors and leave 0 leaked pages & vbufs.
    6. `_SparseQSAKVStorage`:
       - `unmap_trailing_pages`: 0 leaked pages on `begin_unmap_fence` / `unmap_pages` /
         `commit_map_fence` faults, primary exception preserved.
       - `alias_prefix_from_slot`: atomic 3-plane (`q4`/`scales`/`biases`) rollback on Plane-1
         `map_pages` fault, trailing-page `unmap_pages` fault, `commit_map_fence` fault,
         `begin_unmap_fence` fault, and `KeyboardInterrupt` (0 split-brain, 0 leaked pages).
    7. `reset_slots` (`SparseKvLayerGroup`, `_SparseQSAKVStorage`, `RollingHybridCache`):
       - `not pool.closed` guard and no exception masking when `commit_map_fence` fails.
    8. `BaseException`-safe `close()` (`_SparseQuantizedStorage`, `QuantizedKVCache`,
       `RollingHybridCache`):
       - Plane/layer `OSError` and `KeyboardInterrupt` faults still close every remaining
         plane/layer and owned pool with 0 leaked pages, 0 leaked vbufs, and primary error raised.
    9. Pure-stdlib `python -S` bare import of `fast_shared.sparse_kv` loads 0 `mlx` / 0 `numpy`.

  Part B — QuaRot `return_lse=True` Corruption & LSE/Sink Empty-Row `0.0 * NaN` / `+inf` Fixes:
    10. `sparse_gather_sdpa_4d_th_qsa_blocks_batched_metal` (`kv_sketch.py`):
        - `use_quarot=True, q_already_rotated=False, return_lse=True` matches plain un-rotated
          `V` (`<= 0.01` BF16 rounding; `0.0` vs `return_lse=False`) on BOTH `use_win=False` and
          `use_win=True`.
        - Preserves `q_already_rotated=True` single-rotation contract (`fs-kv80`).
        - Python Split-K LSE merge preserves `[+inf, 5.0] -> +inf`, `[-1e35, 0.0] -> ~-1e35*log2(e)`,
          all-inactive `-> -1e38`, and `[-inf, -inf] -> -1e38` with 0 NaNs.
    11. `_apply_learned_sinks_log2` (`kv_quant.py`):
        - 0 NaNs on empty rows (`lse_log2 <= -1e30`) with `NaN`/`inf` `out`, and `0.0 ULP`
          parity on finite rows.
    12. `_scores_softmax_and_lse` & `_bf16_sdpa_with_lse` (`kv_quant.py`):
        - Preserves `+inf` rows without collapsing to `-1e38`, handles `[-inf, -inf]` safely,
          and produces 0 NaNs on completely masked rows with `NaN`/`inf` in masked `V`.
    13. `_combine_lse_log2` (`qsa.py`):
        - Uses `-1e30` empty threshold matching `_merge_lse_log2` / `_apply_learned_sinks_log2`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import math
from pathlib import Path
import subprocess
import sys
import threading
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from fast_shared import kv_sketch as ks
from fast_shared.kv_quant import (
    QuantizedKVCache,
    _apply_learned_sinks_log2,
    _bf16_sdpa_with_lse,
    _scores_softmax_and_lse,
    get_hadamard_bank,
)
from fast_shared.sparse_kv import (
    DEFAULT_SLAB_PAGES,
    SparseKvLayerGroup,
    SparseKvPagePool,
    SparseKvSlotBuffer,
    release_sparse_shared_pins,
    restore_sparse_slot_ranges_locked,
    rollback_sparse_targets,
    snapshot_sparse_targets,
    unmap_sparse_trailing_pages,
)
from fast_qwen3.rolling import RollingHybridCache
from fast_qwen4.qsa import (
    _SparseQSAKVStorage,
    _combine_lse_log2,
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
        return mx.array(arr_np, dtype=mx.uint32).view(mx.float32)  # guard: allow-fp32
    return mx.array(arr_np, dtype=_MX_DTYPES[dtype_name])


class _FaultSparseMockBackend:
    """Physical-page-accurate CPU mock backend with per-call fault hooks for all sparse ops."""

    def __init__(self, *, page_size_bytes: int = 4096) -> None:
        self._page_size_bytes = int(page_size_bytes)
        self._next_ctx = 1
        self._ctxs: dict[int, dict[str, Any]] = {}
        self._arr_to_buf: dict[int, tuple[int, int]] = {}
        self._keep_arrays: dict[int, mx.array] = {}

        self.begin_unmap_fences: int = 0
        self.commit_map_fences: int = 0
        self.map_calls: int = 0
        self.unmap_calls: int = 0
        self.cow_calls: int = 0
        self.alias_fence_calls: int = 0
        self.zero_calls: int = 0
        self.release_vbuf_calls: int = 0

        # Optional per-op fault callbacks: hook(call_num, ...) -> raise if desired
        self.on_begin_unmap_fence: Callable[[int], None] | None = None
        self.on_commit_map_fence: Callable[[int], None] | None = None
        self.on_map_pages: Callable[[int, int, Sequence[int], Sequence[int]], None] | None = None
        self.on_unmap_pages: Callable[[int, int, Sequence[int]], None] | None = None

    def create_ctx(self, max_phys_pages: int, slab_pages: int = DEFAULT_SLAB_PAGES) -> int:
        cid = self._next_ctx
        self._next_ctx += 1
        sp = max(1, min(int(slab_pages), max(1, int(max_phys_pages))))
        phys = np.zeros((max(1, int(max_phys_pages)), self._page_size_bytes), dtype=np.uint8)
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
        return bid, 0, 0x600000 + bid * 0x1000

    def release_virtual_buffer(self, ctx_ptr: int, buf_id: int) -> None:
        self.release_vbuf_calls += 1
        vb = self._ctxs[ctx_ptr]["vbufs"].pop(int(buf_id), None)
        if vb is not None and vb.get("arr_id") is not None:
            aid = vb["arr_id"]
            self._arr_to_buf.pop(aid, None)
            self._keep_arrays.pop(aid, None)

    def live_vbuf_count(self, ctx_ptr: int) -> int:
        return len(self._ctxs[ctx_ptr]["vbufs"])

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
        if self.on_map_pages is not None:
            self.on_map_pages(self.map_calls, int(buf_id), virt_pages, phys_pages)
        c = self._ctxs[ctx_ptr]
        vb = c["vbufs"][int(buf_id)]
        sp = c["slab_pages"]
        for vp, pp in zip(virt_pages, phys_pages):
            vb["v2p"][int(vp)] = int(pp)
            c["allocated_slabs"].add(int(pp) // sp)

    def unmap_pages(
        self,
        ctx_ptr: int,
        buf_id: int,
        virt_pages: Sequence[int],
        sync_mode: int,
    ) -> None:
        self.unmap_calls += 1
        if self.on_unmap_pages is not None:
            self.on_unmap_pages(self.unmap_calls, int(buf_id), virt_pages)
        c = self._ctxs[ctx_ptr]
        vb = c["vbufs"][int(buf_id)]
        for vp in virt_pages:
            vb["v2p"].pop(int(vp), None)

    def begin_unmap_fence(self, ctx_ptr: int) -> None:
        self.begin_unmap_fences += 1
        if self.on_begin_unmap_fence is not None:
            self.on_begin_unmap_fence(self.begin_unmap_fences)

    def commit_map_fence(self, ctx_ptr: int) -> None:
        self.commit_map_fences += 1
        if self.on_commit_map_fence is not None:
            self.on_commit_map_fence(self.commit_map_fences)

    def cow_copy_and_remap(
        self,
        ctx_ptr: int,
        buf_id: int,
        src_arr: mx.array,
        src_vpages: Sequence[int],
        dst_phys_pages: Sequence[int],
        old_phys_pages: Sequence[int],
    ) -> None:
        self.cow_calls += 1
        c = self._ctxs[ctx_ptr]
        vb = c["vbufs"][int(buf_id)]
        sp = c["slab_pages"]
        for vp, dst_pp, old_pp in zip(src_vpages, dst_phys_pages, old_phys_pages):
            c["phys_mem"][int(dst_pp)] = c["phys_mem"][int(old_pp)]
            vb["v2p"][int(vp)] = int(dst_pp)
            c["allocated_slabs"].add(int(dst_pp) // sp)

    def alias_fence(self, ctx_ptr: int, k_arr: mx.array, v_arr: mx.array) -> tuple[mx.array, mx.array]:
        self.alias_fence_calls += 1
        k_out = self._materialize_vbuf(*self._arr_to_buf[id(k_arr)]) if id(k_arr) in self._arr_to_buf else k_arr
        v_out = self._materialize_vbuf(*self._arr_to_buf[id(v_arr)]) if id(v_arr) in self._arr_to_buf else v_arr
        return k_out, v_out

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
        targets = [(k_arr, False)] if single_buffer or v_arr is None else [(k_arr, False), (v_arr, True)]
        outs: list[mx.array] = []
        for arr, _ in targets:
            if id(arr) in self._arr_to_buf:
                cid, bid = self._arr_to_buf[id(arr)]
                c = self._ctxs[cid]
                vb = c["vbufs"][bid]
                for vp in virt_pages:
                    pp = vb["v2p"].get(int(vp))
                    if pp is not None:
                        c["phys_mem"][pp].fill(0)
                outs.append(self._materialize_vbuf(cid, bid))
            else:
                outs.append(arr)
        return (outs[0], None) if (single_buffer or v_arr is None) else (outs[0], outs[1])

    def _scatter_to_vbuf(
        self,
        dst_arr: mx.array,
        src_arr: mx.array,
        slot_ids: mx.array,
        positions: Any,
        *,
        is_prefill: bool,
        valid_lens: mx.array | None,
        src_is_bthd: bool,
        dst_is_bhtd: bool,
    ) -> mx.array:
        if id(dst_arr) not in self._arr_to_buf:
            return dst_arr
        cid, bid = self._arr_to_buf[id(dst_arr)]
        c = self._ctxs[cid]
        vb = c["vbufs"][bid]
        shape = vb["shape"]
        dtype_name = vb["dtype_name"]
        mat = self._materialize_vbuf(cid, bid)
        if dtype_name in ("bfloat16", "float16"):
            arr_np = np.asarray(mat.view(mx.uint16)).copy()
            src_np = np.asarray(src_arr.view(mx.uint16))
        else:
            arr_np = np.asarray(mat).copy()
            src_np = np.asarray(src_arr)
        sids = [int(x) for x in np.asarray(slot_ids).tolist()]
        vls = None if valid_lens is None else [int(x) for x in np.asarray(valid_lens).tolist()]
        for bi, sid in enumerate(sids):
            sl_src = src_np[bi]
            if src_is_bthd and dst_is_bhtd:
                sl_src = np.transpose(sl_src, (1, 0, 2))
            elif (not src_is_bthd) and (not dst_is_bhtd):
                sl_src = np.transpose(sl_src, (1, 0, 2))
            t_len = sl_src.shape[1] if dst_is_bhtd else sl_src.shape[0]
            if vls is not None:
                t_len = min(t_len, vls[bi])
            if t_len <= 0:
                continue
            p0 = int(positions) if is_prefill else int(np.asarray(positions).tolist()[bi])
            if dst_is_bhtd:
                arr_np[sid, :, p0 : p0 + t_len, :] = sl_src[:, :t_len, :]
            else:
                arr_np[sid, p0 : p0 + t_len, :, :] = sl_src[:t_len, :, :]
        raw = np.ascontiguousarray(arr_np).view(np.uint8).reshape(-1)
        n_pages = vb["n_pages"]
        padded = np.zeros(n_pages * self._page_size_bytes, dtype=np.uint8)
        padded[: raw.size] = raw
        pages_view = padded.reshape(n_pages, self._page_size_bytes)
        for vp, pp in vb["v2p"].items():
            c["phys_mem"][pp] = pages_view[vp]
        return self._materialize_vbuf(cid, bid)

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
        k_out = self._scatter_to_vbuf(
            k_dst,
            k_src,
            slot_ids,
            start_pos,
            is_prefill=True,
            valid_lens=valid_lens,
            src_is_bthd=src_is_bthd,
            dst_is_bhtd=dst_is_bhtd,
        )
        if single_buffer or v_dst is None or v_src is None:
            return k_out, None
        v_out = self._scatter_to_vbuf(
            v_dst,
            v_src,
            slot_ids,
            start_pos,
            is_prefill=True,
            valid_lens=valid_lens,
            src_is_bthd=src_is_bthd,
            dst_is_bhtd=dst_is_bhtd,
        )
        return k_out, v_out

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
        k_out = self._scatter_to_vbuf(
            k_dst,
            k_src,
            slot_ids,
            positions,
            is_prefill=False,
            valid_lens=None,
            src_is_bthd=src_is_bthd,
            dst_is_bhtd=dst_is_bhtd,
        )
        if single_buffer or v_dst is None or v_src is None:
            return k_out, None
        v_out = self._scatter_to_vbuf(
            v_dst,
            v_src,
            slot_ids,
            positions,
            is_prefill=False,
            valid_lens=None,
            src_is_bthd=src_is_bthd,
            dst_is_bhtd=dst_is_bhtd,
        )
        return k_out, v_out


def _make_pool(
    max_pages: int = 128,
    *,
    page_size_bytes: int = 4096,
    slab_pages: int = 16,
    deferred_unmap_low_watermark: int | None = None,
) -> tuple[_FaultSparseMockBackend, SparseKvPagePool]:
    be = _FaultSparseMockBackend(page_size_bytes=page_size_bytes)
    pool = SparseKvPagePool(
        max_phys_pages=max_pages,
        slab_pages=slab_pages,
        deferred_unmap_low_watermark=deferred_unmap_low_watermark,
        backend=be,
    )
    return be, pool


def _make_sb(
    pool: SparseKvPagePool,
    *,
    b_slots: int = 2,
    n_kv: int = 2,
    cap_tokens: int = 64,
    head_dim: int = 64,
    dtype_name: str = "bfloat16",
    layout: str = "b_t_h_d",
) -> SparseKvSlotBuffer:
    return SparseKvSlotBuffer(
        pool,
        b_slots=b_slots,
        cap=cap_tokens,
        n_kv=n_kv,
        head_dim=head_dim,
        dtype_name=dtype_name,
        layout=layout,  # type: ignore[arg-type]
    )


def _make_fake_qwen3_model(n_full_layers: int = 3, *, n_kv: int = 2, head_dim: int = 64) -> Any:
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
        parameters=lambda: {"w": mx.zeros((256, 256), dtype=mx.bfloat16)},
    )


def _assert_pool_clean(be: _FaultSparseMockBackend, pool: SparseKvPagePool) -> None:
    assert pool.allocated_phys_pages == 0, f"Leaked {pool.allocated_phys_pages} physical pages"
    assert pool.pending_cross_thread_retirements == 0
    assert len(pool._vbuf_pages) == 0, f"Leaked {len(pool._vbuf_pages)} tracked vbufs"
    assert be.live_vbuf_count(pool._ctx) == 0, f"Leaked {be.live_vbuf_count(pool._ctx)} backend vbufs"


def _assert_live_v2p_and_refcounts_consistent(
    be: _FaultSparseMockBackend,
    pool: SparseKvPagePool,
    buffers: Sequence[SparseKvSlotBuffer],
    *,
    exact_refcounts: bool = True,
) -> None:
    """Verify 0 live GPU Use-After-Free & exact Python-row == GPU-v2p parity BEFORE close()."""
    ctx = be._ctxs[pool._ctx]
    live_v2p_counts: dict[int, int] = {}
    total_def_phys = 0
    for sb in buffers:
        if sb._closed:
            continue
        k_v2p = ctx["vbufs"][sb._k_buf_id]["v2p"]
        py_k_v2p: dict[int, int] = {}
        for sid in range(sb.b_slots):
            for lp, pp in enumerate(sb._slot_k_pages[sid]):
                if pp is not None:
                    vp = sb._virt_page(sid, lp)
                    py_k_v2p[vp] = pp
                    live_v2p_counts[pp] = live_v2p_counts.get(pp, 0) + 1
        assert k_v2p == py_k_v2p, f"K GPU v2p desync: gpu={k_v2p} py={py_k_v2p}"
        assert sb._mapped_k_count == len(py_k_v2p)
        if not sb.single_buffer:
            v_v2p = ctx["vbufs"][sb._v_buf_id]["v2p"]
            py_v_v2p: dict[int, int] = {}
            for sid in range(sb.b_slots):
                for lp, pp in enumerate(sb._slot_v_pages[sid]):
                    if pp is not None:
                        vp = sb._virt_page(sid, lp)
                        py_v_v2p[vp] = pp
                        live_v2p_counts[pp] = live_v2p_counts.get(pp, 0) + 1
            assert v_v2p == py_v_v2p, f"V GPU v2p desync: gpu={v_v2p} py={py_v_v2p}"
            assert sb._mapped_v_count == len(py_v_v2p)
        assert sb._deferred_page_pairs == sum(len(d) for d in sb._slot_deferred_pages)
        total_def_phys += sb._count_deferred_phys_pages()
    assert pool.deferred_phys_pages == total_def_phys
    for pp, cnt in live_v2p_counts.items():
        rc = pool.page_refcount(pp)
        assert rc >= cnt >= 1, f"LIVE GPU UAF on phys page {pp}: refcount={rc} < live_v2p={cnt}"
        if exact_refcounts:
            assert rc == cnt, f"Refcount drift on phys page {pp}: refcount={rc} != live_v2p={cnt}"
    if exact_refcounts:
        assert pool.allocated_phys_pages == len(live_v2p_counts)


# ===========================================================================
# Part A.1 — `unmap_sparse_trailing_pages` (single-pool & multi-pool)
# ===========================================================================


def test_unmap_sparse_trailing_pages_begin_fence_and_unmap_commit_faults_cpu() -> None:
    """`unmap_sparse_trailing_pages` must never UAF live GPU mappings, must preserve Python==GPU
    v2p parity before close(), must release actually-unmapped pages in finally, and must not mask primary errors."""
    # Case 1: begin_unmap_fence fault -> rows/counts untouched, 0 UAF before close, 0 leaks on close().
    be, pool = _make_pool(64)
    sb = _make_sb(pool, b_slots=2, cap_tokens=64)
    tpp = sb.toks_per_page
    sb.ensure_mapped_for_write(0, 0, 2 * tpp)
    assert sb.slot_mapped_pages(0) == (2, 2)
    assert pool.allocated_phys_pages == 4

    def _fail_begin(n: int) -> None:
        raise OSError("begin_unmap_fence boom")

    be.on_begin_unmap_fence = _fail_begin
    with pytest.raises(OSError, match="begin_unmap_fence boom"):
        unmap_sparse_trailing_pages([sb], 0)
    # Bookkeeping was NOT wiped before begin_unmap_fence succeeded!
    assert sb.slot_mapped_pages(0) == (2, 2)
    assert pool.allocated_phys_pages == 4
    _assert_live_v2p_and_refcounts_consistent(be, pool, [sb])
    be.on_begin_unmap_fence = None
    sb.close()
    _assert_pool_clean(be, pool)
    pool.close()

    # Case 2: K unmap_pages OSError + commit_map_fence RuntimeError -> K & V stay live (0 UAF!), OSError preserved!
    be2, pool2 = _make_pool(64)
    sb2 = _make_sb(pool2, b_slots=2, cap_tokens=64)
    tpp2 = sb2.toks_per_page
    sb2.ensure_mapped_for_write(0, 0, 2 * tpp2)
    assert pool2.allocated_phys_pages == 4

    be2.on_unmap_pages = lambda n, bid, vps: (_ for _ in ()).throw(OSError("unmap primary"))
    be2.on_commit_map_fence = lambda n: (_ for _ in ()).throw(RuntimeError("commit secondary"))
    with pytest.raises(OSError, match="unmap primary"):
        unmap_sparse_trailing_pages([sb2], 0)
    # K unmap failed before unmapping anything -> BOTH K and V remain mapped on GPU & Python with rc=1 (0 UAF!).
    assert sb2.slot_mapped_pages(0) == (2, 2)
    assert pool2.allocated_phys_pages == 4
    _assert_live_v2p_and_refcounts_consistent(be2, pool2, [sb2])
    be2.on_unmap_pages = None
    be2.on_commit_map_fence = None
    sb2.close()
    _assert_pool_clean(be2, pool2)
    pool2.close()

    # Case 3: unmap_pages succeeds, commit_map_fence fails -> actually unmapped pages released, 0 UAF, RuntimeError raised!
    be3, pool3 = _make_pool(64)
    sb3 = _make_sb(pool3, b_slots=2, cap_tokens=64)
    tpp3 = sb3.toks_per_page
    sb3.ensure_mapped_for_write(0, 0, 2 * tpp3)
    be3.on_commit_map_fence = lambda n: (_ for _ in ()).throw(RuntimeError("commit only fault"))
    with pytest.raises(RuntimeError, match="commit only fault"):
        unmap_sparse_trailing_pages([sb3], tpp3)
    assert sb3.slot_mapped_pages(0) == (1, 1)
    assert pool3.allocated_phys_pages == 2
    _assert_live_v2p_and_refcounts_consistent(be3, pool3, [sb3])
    be3.on_commit_map_fence = None
    sb3.close()
    _assert_pool_clean(be3, pool3)
    pool3.close()


def test_unmap_sparse_trailing_pages_partial_multi_plane_fault_zero_uaf_cpu() -> None:
    """Partial multi-plane & K-ok/V-fail unmap faults must never UAF un-unmapped planes/sides:
    Plane 0 is released, Plane 1 stays live & consistent with rc>=1 before close(), and close() leaks 0."""
    # Subcase A: Plane 0 (K+V) ok -> Plane 1 K fails -> Plane 0 freed, Plane 1 live (0 UAF, 0 desync).
    be, pool = _make_pool(64)
    sb0 = _make_sb(pool, b_slots=2, cap_tokens=64)
    sb1 = _make_sb(pool, b_slots=2, cap_tokens=64)
    tpp = sb0.toks_per_page
    sb0.ensure_mapped_for_write(0, 0, 2 * tpp)
    sb1.ensure_mapped_for_write(0, 0, 2 * tpp)
    assert pool.allocated_phys_pages == 8

    # Call 1 = sb0 K (ok), Call 2 = sb0 V (ok), Call 3 = sb1 K (FAIL!)
    be.on_unmap_pages = lambda n, bid, vps: (
        (_ for _ in ()).throw(OSError("plane1 K unmap fail")) if n == 3 else None
    )
    with pytest.raises(OSError, match="plane1 K unmap fail"):
        unmap_sparse_trailing_pages([sb0, sb1], 0)
    assert sb0.slot_mapped_pages(0) == (0, 0)
    assert sb1.slot_mapped_pages(0) == (2, 2)
    assert pool.allocated_phys_pages == 4
    _assert_live_v2p_and_refcounts_consistent(be, pool, [sb0, sb1])
    be.on_unmap_pages = None
    sb0.close()
    sb1.close()
    _assert_pool_clean(be, pool)
    pool.close()

    # Subcase B: Deferred pages + K-ok / V-fail on single plane -> K freed, V stays deferred & live (0 UAF!).
    be2, pool2 = _make_pool(64, deferred_unmap_low_watermark=0)
    sb_def = _make_sb(pool2, b_slots=2, cap_tokens=64)
    tpp2 = sb_def.toks_per_page
    sb_def.ensure_mapped_for_write(0, 0, 2 * tpp2)
    sb_def.reset_slots([0], force_unmap=False)  # Marks both page pairs deferred!
    assert sb_def.deferred_page_pairs == 2
    assert pool2.deferred_phys_pages == 4

    be2.on_unmap_pages = lambda n, bid, vps: (
        (_ for _ in ()).throw(OSError("V side unmap fail")) if n == 2 else None
    )
    with pytest.raises(OSError, match="V side unmap fail"):
        unmap_sparse_trailing_pages([sb_def], 0)
    assert sb_def.slot_mapped_pages(0) == (0, 2)
    assert pool2.allocated_phys_pages == 2
    assert pool2.deferred_phys_pages == 2
    _assert_live_v2p_and_refcounts_consistent(be2, pool2, [sb_def])
    be2.on_unmap_pages = None
    sb_def.close()
    _assert_pool_clean(be2, pool2)
    pool2.close()


def test_unmap_sparse_trailing_pages_multi_pool_and_slot_scope_cpu() -> None:
    """Multi-pool `(sb1_pool1, sb2_pool2)` validates slots up front, routes unmap/release to each
    plane's own pool, and preserves live GPU/Python consistency on Pool-2 faults."""
    be1, pool1 = _make_pool(64)
    be2, pool2 = _make_pool(64)
    sb1 = _make_sb(pool1, b_slots=3, cap_tokens=64)
    sb2 = _make_sb(pool2, b_slots=2, cap_tokens=64)
    tpp = sb1.toks_per_page
    sb1.ensure_mapped_for_write(0, 0, 2 * tpp)
    sb1.ensure_mapped_for_write(1, 0, 2 * tpp)
    sb2.ensure_mapped_for_write(0, 0, 2 * tpp)

    # Upfront slot validation across ALL pools: slot_id=2 is valid on sb1 (b_slots=3) but OOB on sb2 (b_slots=2).
    # Must raise BEFORE touching pool1!
    with pytest.raises((IndexError, ValueError)):
        unmap_sparse_trailing_pages([sb1, sb2], 0, slot_ids=(0, 2))
    assert be1.unmap_calls == 0
    assert be2.unmap_calls == 0
    _assert_live_v2p_and_refcounts_consistent(be1, pool1, [sb1])
    _assert_live_v2p_and_refcounts_consistent(be2, pool2, [sb2])

    # Scoped slot_ids=(0,) unmaps only slot 0 on both pools (slot 1 on sb1 stays untouched).
    freed = unmap_sparse_trailing_pages([sb1, sb2, sb1], tpp, slot_ids=(0,))
    assert freed == 4
    assert be1.unmap_calls == 2
    assert be2.unmap_calls == 2
    assert sb1.slot_mapped_pages(0) == (1, 1)
    assert sb1.slot_mapped_pages(1) == (2, 2)
    assert sb2.slot_mapped_pages(0) == (1, 1)
    _assert_live_v2p_and_refcounts_consistent(be1, pool1, [sb1])
    _assert_live_v2p_and_refcounts_consistent(be2, pool2, [sb2])

    # Injected fault on pool2 unmap_pages after pool1 succeeds -> pool1 freed, pool2 stays live (0 UAF!),
    # and close() frees 0-leak on BOTH pools!
    be2.on_unmap_pages = lambda n, bid, vps: (_ for _ in ()).throw(OSError("pool2 unmap fault"))
    with pytest.raises(OSError, match="pool2 unmap fault"):
        unmap_sparse_trailing_pages([sb1, sb2], 0)
    assert pool1.allocated_phys_pages == 0
    assert pool2.allocated_phys_pages == 2  # Still live on GPU & Python (0 UAF!)
    _assert_live_v2p_and_refcounts_consistent(be1, pool1, [sb1])
    _assert_live_v2p_and_refcounts_consistent(be2, pool2, [sb2])
    be2.on_unmap_pages = None
    sb1.close()
    sb2.close()
    _assert_pool_clean(be1, pool1)
    _assert_pool_clean(be2, pool2)
    pool1.close()
    pool2.close()


# ===========================================================================
# Part A.2 — `rollback_sparse_targets`, `restore_sparse_slot_ranges_locked`,
#            CoW rollback, `_drain_retired_locked`, and `reset_slots`
# ===========================================================================


@pytest.mark.parametrize(
    "fault_op",
    ["begin_unmap_fence", "unmap_pages", "unmap_v_after_k", "map_pages", "map_v_after_k", "commit_map_fence"],
)
def test_rollback_sparse_targets_fault_zero_leaks_cpu(fault_op: str) -> None:
    """Faults during `rollback_sparse_targets` must preserve live GPU/Python parity (0 UAF),
    still restore `pre_deferred` pages, and leak 0 pages on close()."""
    be, pool = _make_pool(64, deferred_unmap_low_watermark=0)
    sb = _make_sb(pool, b_slots=3, cap_tokens=64)
    tpp = sb.toks_per_page
    # Slot 0: p0 aliased to slot 1 (CoW target), p1 unmapped (new-alloc target).
    # Slot 2: p0 deferred (reactivated then rolled back via pre_deferred).
    sb.ensure_mapped_for_write(1, 0, tpp)
    sb.alias_prefix_from_slot(1, 0, tpp)
    sb.ensure_mapped_for_write(2, 0, tpp)
    sb.reset_slots([2], force_unmap=False)
    assert 0 in sb._slot_deferred_pages[2]

    pre_u, pre_d, pre_s = snapshot_sparse_targets([sb], [0, 2], [0, 0], [2 * tpp, tpp], pin_shared=True)
    # Trigger CoW clone on slot 0 p0, new alloc on slot 0 p1, and deferred reactivation on slot 2 p0.
    sb.ensure_mapped_batch_for_write([0, 2], [0, 0], [2 * tpp, tpp])
    assert 0 not in sb._slot_deferred_pages[2]
    assert pool.allocated_phys_pages == 8

    unmap_n = {"k": 0}
    map_n = {"k": 0}
    if fault_op == "begin_unmap_fence":
        be.on_begin_unmap_fence = lambda n: (_ for _ in ()).throw(OSError("rb begin"))
    elif fault_op == "unmap_pages":
        be.on_unmap_pages = lambda n, bid, vps: (_ for _ in ()).throw(OSError("rb unmap"))
    elif fault_op == "unmap_v_after_k":
        def _fail_v_unmap(n: int, bid: int, vps: Sequence[int]) -> None:
            unmap_n["k"] += 1
            if unmap_n["k"] == 2:
                raise OSError("rb unmap V")
        be.on_unmap_pages = _fail_v_unmap
    elif fault_op == "map_pages":
        be.on_map_pages = lambda n, bid, vps, pps: (_ for _ in ()).throw(OSError("rb map"))
    elif fault_op == "map_v_after_k":
        def _fail_v_map(n: int, bid: int, vps: Sequence[int], pps: Sequence[int]) -> None:
            map_n["k"] += 1
            if map_n["k"] == 2:
                raise OSError("rb map V")
        be.on_map_pages = _fail_v_map
    elif fault_op == "commit_map_fence":
        be.on_commit_map_fence = lambda n: (_ for _ in ()).throw(RuntimeError("rb commit"))

    rollback_sparse_targets(pre_u, pre_d, pre_shared=pre_s)
    release_sparse_shared_pins(pre_s)

    # Deferred restoration MUST still run even when unmap/map/begin/commit failed!
    assert 0 in sb._slot_deferred_pages[2]
    # Live GPU v2p == Python rows & 0 UAF BEFORE close()!
    _assert_live_v2p_and_refcounts_consistent(be, pool, [sb])

    be.on_begin_unmap_fence = None
    be.on_unmap_pages = None
    be.on_map_pages = None
    be.on_commit_map_fence = None
    sb.close()
    _assert_pool_clean(be, pool)
    pool.close()


@pytest.mark.parametrize(
    "fault_op",
    ["begin_unmap_fence", "map_pages", "plane1_map_after_plane0", "unmap_pages", "commit_map_fence"],
)
def test_restore_sparse_slot_ranges_locked_fault_zero_leaks_cpu(fault_op: str) -> None:
    """`restore_sparse_slot_ranges_locked` preserves live GPU/Python parity (0 UAF), releases
    only actually-replaced pages in finally, and preserves primary error."""
    be, pool = _make_pool(64)
    sb0 = _make_sb(pool, b_slots=2, cap_tokens=64)
    sb1 = _make_sb(pool, b_slots=2, cap_tokens=64)
    tpp = sb0.toks_per_page
    sb0.ensure_mapped_for_write(0, 0, tpp)
    sb0.ensure_mapped_for_write(1, 0, tpp)
    sb1.ensure_mapped_for_write(0, 0, 2 * tpp)
    sb1.ensure_mapped_for_write(1, 0, tpp)

    # Snapshot slot 0 on sb0 (p0 mapped, p1 None) and sb1 (p0 & p1 mapped), pinning prior pages.
    prior_state: list[Any] = []
    old_hold: list[int] = []
    for sb in (sb0, sb1):
        ok = list(sb._slot_k_pages[0][:2])
        ov = list(sb._slot_v_pages[0][:2])
        od = set(sb._slot_deferred_pages[0])
        old_hold.extend(p for p in ok if p is not None)
        old_hold.extend(p for p in ov if p is not None)
        prior_state.append((sb, 0, 2, ok, ov, od))
    with pool._lock:
        pool._retain_pages_locked(old_hold, bump_epoch=False)

    # Mutate slot 0: alias p0 from slot 1 on both planes AND map p1 on sb0 (so restore must BOTH remap & unmap).
    sb0.alias_prefix_from_slot(1, 0, tpp)
    sb0.ensure_mapped_for_write(0, tpp, 2 * tpp)
    sb1.alias_prefix_from_slot(1, 0, tpp)

    if fault_op == "begin_unmap_fence":
        be.on_begin_unmap_fence = lambda n: (_ for _ in ()).throw(OSError("restore begin"))
    elif fault_op == "map_pages":
        be.on_map_pages = lambda n, bid, vps, pps: (_ for _ in ()).throw(OSError("restore map"))
        be.on_commit_map_fence = lambda n: (_ for _ in ()).throw(RuntimeError("secondary commit"))
    elif fault_op == "plane1_map_after_plane0":
        p1_k_bid = sb1._k_buf_id
        be.on_map_pages = lambda n, bid, vps, pps: (
            (_ for _ in ()).throw(OSError("restore plane1 map")) if bid == p1_k_bid else None
        )
        be.on_commit_map_fence = lambda n: (_ for _ in ()).throw(RuntimeError("secondary commit"))
    elif fault_op == "unmap_pages":
        be.on_unmap_pages = lambda n, bid, vps: (_ for _ in ()).throw(OSError("restore unmap"))
        be.on_commit_map_fence = lambda n: (_ for _ in ()).throw(RuntimeError("secondary commit"))
    elif fault_op == "commit_map_fence":
        be.on_commit_map_fence = lambda n: (_ for _ in ()).throw(RuntimeError("restore commit"))

    expected_exc = RuntimeError if fault_op == "commit_map_fence" else OSError
    with pool._lock:
        with pytest.raises(expected_exc):
            restore_sparse_slot_ranges_locked(pool, 0, prior_state)
        pool._release_pages_locked(old_hold, flush_slabs=True)

    # Verify 0 GPU UAF and exact Python==GPU v2p parity BEFORE close()!
    _assert_live_v2p_and_refcounts_consistent(be, pool, [sb0, sb1])

    be.on_begin_unmap_fence = None
    be.on_map_pages = None
    be.on_unmap_pages = None
    be.on_commit_map_fence = None
    sb0.close()
    sb1.close()
    _assert_pool_clean(be, pool)
    pool.close()


@pytest.mark.parametrize("rb_fault", ["map_k", "map_v_after_k", "begin_unmap_fence", "commit_map_fence"])
def test_cow_rollback_fault_zero_cow_rel_leak_cpu(rb_fault: str) -> None:
    """`ensure_mapped_batch_for_write` CoW rollback preserves live GPU/Python parity (0 UAF)
    and never leaks `cow_rel` on K-fail, K-ok/V-fail, begin, or commit rollback faults."""
    be, pool = _make_pool(64)
    sb = _make_sb(pool, b_slots=2, cap_tokens=64)
    tpp = sb.toks_per_page
    sb.ensure_mapped_for_write(1, 0, tpp)
    sb.alias_prefix_from_slot(1, 0, tpp)
    assert pool.allocated_phys_pages == 2

    # First map_pages fails new-page mapping for page 1 (triggering CoW rollback for page 0),
    # AND then rollback itself hits an injected fault.
    map_seen = {"n": 0}

    def _on_map(call_n: int, bid: int, vps: Sequence[int], pps: Sequence[int]) -> None:
        map_seen["n"] += 1
        if map_seen["n"] == 1:
            raise OSError("new-page map primary fault")
        if rb_fault == "map_k":
            raise RuntimeError("cow rollback K map fault")
        if rb_fault == "map_v_after_k" and map_seen["n"] == 3:
            raise RuntimeError("cow rollback V map fault")

    be.on_map_pages = _on_map
    if rb_fault == "begin_unmap_fence":
        be.on_begin_unmap_fence = lambda n: (_ for _ in ()).throw(RuntimeError("cow rb begin fault"))
    elif rb_fault == "commit_map_fence":
        be.on_commit_map_fence = lambda n: (_ for _ in ()).throw(RuntimeError("cow rb commit fault"))

    with pytest.raises(OSError, match="new-page map primary fault"):
        sb.ensure_mapped_for_write(0, 0, 2 * tpp)

    # Verify 0 GPU UAF and exact Python==GPU v2p parity BEFORE close()!
    _assert_live_v2p_and_refcounts_consistent(be, pool, [sb])

    be.on_map_pages = None
    be.on_begin_unmap_fence = None
    be.on_commit_map_fence = None
    sb.close()
    _assert_pool_clean(be, pool)
    pool.close()


def test_drain_retired_locked_faults_preserve_entries_and_zero_leaks_cpu() -> None:
    """`_drain_retired_locked` never drops un-drained `_retired_cross_thread` entries on fault,
    never masks primary unmap errors, and leaks 0 physical pages & 0 vbufs."""
    # Case 1: begin_unmap_fence fault keeps pending_cross_thread_retirements intact; retry frees all.
    be, pool = _make_pool(64)
    sb = _make_sb(pool, b_slots=1, cap_tokens=64)
    tpp = sb.toks_per_page
    sb.ensure_mapped_for_write(0, 0, tpp)
    t = threading.Thread(target=sb.close)
    t.start()
    t.join()
    assert pool.pending_cross_thread_retirements == 1
    assert pool.allocated_phys_pages == 2

    be.on_begin_unmap_fence = lambda n: (_ for _ in ()).throw(OSError("drain begin fault"))
    with pytest.raises(OSError, match="drain begin fault"):
        pool.drain_retired_cross_thread()
    assert pool.pending_cross_thread_retirements == 1
    assert pool.allocated_phys_pages == 2
    be.on_begin_unmap_fence = None
    assert pool.drain_retired_cross_thread() == 2
    _assert_pool_clean(be, pool)
    pool.close()

    # Case 2: 2 retired buffers; item 0 succeeds, item 1 K-unmap raises OSError + commit raises RuntimeError.
    # Item 0 pages/vbufs must be released immediately; item 1 stays queued; retry frees item 1 cleanly!
    be2, pool2 = _make_pool(64)
    sb_a = _make_sb(pool2, b_slots=1, cap_tokens=64)
    sb_b = _make_sb(pool2, b_slots=1, cap_tokens=64)
    tpp2 = sb_a.toks_per_page
    sb_a.ensure_mapped_for_write(0, 0, tpp2)
    sb_b.ensure_mapped_for_write(0, 0, tpp2)
    for buf in (sb_a, sb_b):
        th = threading.Thread(target=buf.close)
        th.start()
        th.join()
    assert pool2.pending_cross_thread_retirements == 2
    assert pool2.allocated_phys_pages == 4
    assert len(pool2._vbuf_pages) == 4

    # Item 0 uses unmap calls 1 (K) & 2 (V); item 1 K uses call 3 -> fail on call 3 + fail commit!
    be2.on_unmap_pages = lambda n, bid, vps: (
        (_ for _ in ()).throw(OSError("item1 K unmap boom")) if n == 3 else None
    )
    be2.on_commit_map_fence = lambda n: (_ for _ in ()).throw(RuntimeError("secondary drain commit"))
    with pytest.raises(OSError, match="item1 K unmap boom"):
        pool2.drain_retired_cross_thread()
    # Item 0 was released (2 pages, 2 vbufs); item 1 remains queued (2 pages, 2 vbufs)!
    assert pool2.pending_cross_thread_retirements == 1
    assert pool2.allocated_phys_pages == 2
    assert len(pool2._vbuf_pages) == 2

    # Next fail item 1 V-unmap (after item 1 K-unmap succeeds) -> K must NOT be double-unmapped on retry!
    be2.on_commit_map_fence = None
    k_bid_1 = pool2._retired_cross_thread[0][0]
    unmap_bids_seen: list[int] = []

    def _fail_v_once(n: int, bid: int, vps: Sequence[int]) -> None:
        unmap_bids_seen.append(bid)
        if len(unmap_bids_seen) == 2:
            raise OSError("item1 V unmap boom")

    be2.on_unmap_pages = _fail_v_once
    with pytest.raises(OSError, match="item1 V unmap boom"):
        pool2.drain_retired_cross_thread()
    assert pool2.pending_cross_thread_retirements == 1
    assert pool2._retired_cross_thread[0][2] == []  # K already unmapped & cleared!
    assert len(pool2._retired_cross_thread[0][3]) > 0  # V still pending!

    retry_bids: list[int] = []
    be2.on_unmap_pages = lambda n, bid, vps: retry_bids.append(bid)
    assert pool2.drain_retired_cross_thread() == 2
    assert k_bid_1 not in retry_bids  # Never double-unmapped K!
    _assert_pool_clean(be2, pool2)
    pool2.close()

    # Case 3: All unmap_pages succeed, commit_map_fence fails -> 0 leaked pages & 0 leaked vbufs!
    be3, pool3 = _make_pool(64)
    sb3 = _make_sb(pool3, b_slots=1, cap_tokens=64)
    sb3.ensure_mapped_for_write(0, 0, sb3.toks_per_page)
    th3 = threading.Thread(target=sb3.close)
    th3.start()
    th3.join()
    be3.on_commit_map_fence = lambda n: (_ for _ in ()).throw(RuntimeError("drain commit only fault"))
    with pytest.raises(RuntimeError, match="drain commit only fault"):
        pool3.drain_retired_cross_thread()
    _assert_pool_clean(be3, pool3)
    pool3.close()

    # Case 4: Re-entrant pool.close() inside unmap_pages must NOT leave _retired_cross_thread populated!
    be4, pool4 = _make_pool(64)
    sb4 = _make_sb(pool4, b_slots=1, cap_tokens=64)
    sb4.ensure_mapped_for_write(0, 0, sb4.toks_per_page)
    th4 = threading.Thread(target=sb4.close)
    th4.start()
    th4.join()
    assert pool4.pending_cross_thread_retirements == 1

    def _close_reentrant(n: int, bid: int, vps: Sequence[int]) -> None:
        pool4.close()
        raise OSError("closed during drain")

    be4.on_unmap_pages = _close_reentrant
    with pytest.raises(OSError, match="closed during drain"):
        pool4.drain_retired_cross_thread()
    assert pool4.closed is True
    assert pool4.pending_cross_thread_retirements == 0
    assert pool4._retired_cross_thread == []


# ===========================================================================
# Part A.3 — `_SparseQSAKVStorage` trailing-unmap & atomic 3-plane alias
# ===========================================================================


def _make_qsa_storage(
    pool: SparseKvPagePool,
    *,
    b_slots: int = 2,
    cap: int = 256,
    kv_mode: str = "q4_quarot",
) -> _SparseQSAKVStorage:
    return _SparseQSAKVStorage(
        pool,
        b_slots=b_slots,
        cap=cap,
        n_kv_heads=2,
        head_dim=256,
        kv_mode=kv_mode,
        kv_bits=4 if kv_mode == "q4_quarot" else (8 if kv_mode == "q8" else 16),
        group_size=64,
        dtype=mx.bfloat16,
    )


def test_qsa_sparse_unmap_trailing_pages_faults_zero_leaks_cpu() -> None:
    """`_SparseQSAKVStorage.unmap_trailing_pages` leaks 0 pages on begin/unmap/commit faults."""
    # Case 1: begin_unmap_fence fault -> rows intact, close() frees all pages.
    be, pool = _make_pool(256)
    st = _make_qsa_storage(pool, b_slots=2, cap=512)
    g = st.lcm_toks_per_page
    st.ensure_mapped([0], [0], 2 * g)
    before_pages = pool.allocated_phys_pages
    assert before_pages > 0

    be.on_begin_unmap_fence = lambda n: (_ for _ in ()).throw(OSError("qsa begin fault"))
    with pytest.raises(OSError, match="qsa begin fault"):
        st.unmap_trailing_pages(0, g)
    assert pool.allocated_phys_pages == before_pages
    _assert_live_v2p_and_refcounts_consistent(be, pool, st.planes)
    be.on_begin_unmap_fence = None
    st.close()
    _assert_pool_clean(be, pool)
    pool.close()

    # Case 2: Plane-1 unmap_pages OSError + commit_map_fence RuntimeError -> Plane 0 released,
    # Planes 1-2 stay live with rc>=1 (0 UAF!), OSError preserved, close() leaks 0!
    be2, pool2 = _make_pool(256)
    st2 = _make_qsa_storage(pool2, b_slots=2, cap=512)
    g2 = st2.lcm_toks_per_page
    st2.ensure_mapped([0], [0], 2 * g2)
    p0_pages = sum(st2.planes[0].slot_mapped_pages(0))
    total_pages = pool2.allocated_phys_pages
    p1_k_bid = st2.planes[1]._k_buf_id
    be2.on_unmap_pages = lambda n, bid, vps: (
        (_ for _ in ()).throw(OSError("qsa unmap fault")) if bid == p1_k_bid else None
    )
    be2.on_commit_map_fence = lambda n: (_ for _ in ()).throw(RuntimeError("qsa commit mask"))
    with pytest.raises(OSError, match="qsa unmap fault"):
        st2.unmap_trailing_pages(0, 0)
    assert st2.planes[0].slot_mapped_pages(0) == (0, 0)
    assert pool2.allocated_phys_pages == total_pages - p0_pages
    _assert_live_v2p_and_refcounts_consistent(be2, pool2, st2.planes)
    be2.on_unmap_pages = None
    be2.on_commit_map_fence = None
    st2.close()
    _assert_pool_clean(be2, pool2)
    pool2.close()


@pytest.mark.parametrize(
    "scenario",
    [
        "plane1_map_nonempty_dst",
        "plane1_map_empty_dst",
        "plane1_keyboard_interrupt",
        "trailing_unmap_fault",
        "commit_fence_fault",
        "begin_fence_fault",
    ],
)
def test_qsa_alias_prefix_from_slot_atomic_3plane_rollback_cpu(scenario: str) -> None:
    """`_SparseQSAKVStorage.alias_prefix_from_slot` rolls back ALL 3 planes atomically
    (0 cross-plane split-brain, 0 leaked pages) across all fault classes including BaseException."""
    be, pool = _make_pool(512)
    st = _make_qsa_storage(pool, b_slots=2, cap=512)
    assert len(st.planes) == 3  # q4 words, scales, biases
    g = st.lcm_toks_per_page
    st.ensure_mapped([0], [0], g)
    if scenario != "plane1_map_empty_dst":
        # Give dst=1 BOTH prefix [0, g) AND trailing [g, 2*g) pages!
        st.ensure_mapped([1], [0], 2 * g)

    orig_dst_k = [list(p._slot_k_pages[1]) for p in st.planes]
    orig_dst_v = [list(p._slot_v_pages[1]) for p in st.planes]
    orig_src_k = [list(p._slot_k_pages[0]) for p in st.planes]
    orig_src_v = [list(p._slot_v_pages[0]) for p in st.planes]
    orig_alloc = pool.allocated_phys_pages

    plane1_k_bid = st.planes[1]._k_buf_id
    fault_fired = {"done": False}
    expected_exc: type[BaseException] = OSError

    if scenario in ("plane1_map_nonempty_dst", "plane1_map_empty_dst"):
        def _fail_p1_map(n: int, bid: int, vps: Sequence[int], pps: Sequence[int]) -> None:
            if not fault_fired["done"] and bid == plane1_k_bid:
                fault_fired["done"] = True
                raise OSError("plane1 map fault")

        be.on_map_pages = _fail_p1_map
    elif scenario == "plane1_keyboard_interrupt":
        expected_exc = KeyboardInterrupt

        def _fail_p1_ki(n: int, bid: int, vps: Sequence[int], pps: Sequence[int]) -> None:
            if not fault_fired["done"] and bid == plane1_k_bid:
                fault_fired["done"] = True
                raise KeyboardInterrupt("plane1 KI")

        be.on_map_pages = _fail_p1_ki
    elif scenario == "trailing_unmap_fault":
        def _fail_trailing_unmap(n: int, bid: int, vps: Sequence[int]) -> None:
            if not fault_fired["done"] and bid == plane1_k_bid:
                fault_fired["done"] = True
                raise OSError("plane1 trailing unmap fault")

        be.on_unmap_pages = _fail_trailing_unmap
    elif scenario == "commit_fence_fault":
        expected_exc = RuntimeError

        def _fail_commit_once(n: int) -> None:
            if not fault_fired["done"]:
                fault_fired["done"] = True
                raise RuntimeError("alias commit fault")

        be.on_commit_map_fence = _fail_commit_once
    elif scenario == "begin_fence_fault":
        def _fail_begin_once(n: int) -> None:
            if not fault_fired["done"]:
                fault_fired["done"] = True
                raise OSError("alias begin fault")

        be.on_begin_unmap_fence = _fail_begin_once

    with pytest.raises(expected_exc):
        st.alias_prefix_from_slot(0, 1, g)

    # Clear fault hooks and verify ZERO cross-plane split-brain and exact prior mappings!
    be.on_map_pages = None
    be.on_unmap_pages = None
    be.on_commit_map_fence = None
    be.on_begin_unmap_fence = None

    assert [list(p._slot_k_pages[1]) for p in st.planes] == orig_dst_k
    assert [list(p._slot_v_pages[1]) for p in st.planes] == orig_dst_v
    assert [list(p._slot_k_pages[0]) for p in st.planes] == orig_src_k
    assert [list(p._slot_v_pages[0]) for p in st.planes] == orig_src_v
    assert pool.allocated_phys_pages == orig_alloc
    _assert_live_v2p_and_refcounts_consistent(be, pool, st.planes)

    st.close()
    _assert_pool_clean(be, pool)
    pool.close()


def test_qsa_alias_self_slot_and_map_aliased_commit_fault_cpu() -> None:
    """Verify `_SparseQSAKVStorage.alias_prefix_from_slot(0, 0, g)` self-aliasing (fault rollback &
    success) and `_SparseQSAKVStorage.map_aliased_pages` commit-fence rollback with 0 UAF / 0 leaks."""
    # 1. Self-aliasing dst_slot == src_slot: trailing unmap fault rolls back ALL 3 planes atomically!
    be, pool = _make_pool(512)
    st = _make_qsa_storage(pool, b_slots=2, cap=512)
    g = st.lcm_toks_per_page
    st.ensure_mapped([0], [0], 2 * g)
    orig_k = [list(p._slot_k_pages[0]) for p in st.planes]
    orig_v = [list(p._slot_v_pages[0]) for p in st.planes]
    orig_alloc = pool.allocated_phys_pages
    p1_k_bid = st.planes[1]._k_buf_id
    fired = {"done": False}

    def _fail_self_trailing(n: int, bid: int, vps: Sequence[int]) -> None:
        if not fired["done"] and bid == p1_k_bid:
            fired["done"] = True
            raise OSError("self-alias trailing unmap fault")

    be.on_unmap_pages = _fail_self_trailing
    with pytest.raises(OSError, match="self-alias trailing unmap fault"):
        st.alias_prefix_from_slot(0, 0, g)
    be.on_unmap_pages = None
    assert [list(p._slot_k_pages[0]) for p in st.planes] == orig_k
    assert [list(p._slot_v_pages[0]) for p in st.planes] == orig_v
    assert pool.allocated_phys_pages == orig_alloc
    _assert_live_v2p_and_refcounts_consistent(be, pool, st.planes)

    # Happy-path self-alias trims trailing pages cleanly with 0 UAF / 0 leaks.
    assert st.alias_prefix_from_slot(0, 0, g) == g
    _assert_live_v2p_and_refcounts_consistent(be, pool, st.planes)
    assert pool.allocated_phys_pages < orig_alloc
    st.close()
    _assert_pool_clean(be, pool)
    pool.close()

    # 2. _SparseQSAKVStorage.map_aliased_pages commit_map_fence fault rolls back & releases old_hold!
    be2, pool2 = _make_pool(512)
    st2 = _make_qsa_storage(pool2, b_slots=2, cap=512)
    g2 = st2.lcm_toks_per_page
    st2.ensure_mapped([0], [0], g2)
    st2.ensure_mapped([1], [0], g2)
    exported = st2.export_prefix_pages(0, 0, g2)
    orig_dst_k2 = [list(p._slot_k_pages[1]) for p in st2.planes]
    orig_dst_v2 = [list(p._slot_v_pages[1]) for p in st2.planes]
    commit_fired = {"done": False}

    def _fail_map_alias_commit(n: int) -> None:
        if not commit_fired["done"]:
            commit_fired["done"] = True
            raise RuntimeError("map_aliased commit fault")

    be2.on_commit_map_fence = _fail_map_alias_commit
    with pytest.raises(RuntimeError, match="map_aliased commit fault"):
        st2.map_aliased_pages(1, 0, exported)
    be2.on_commit_map_fence = None
    for kp, vp in exported:
        pool2.release_pages(list(kp) + list(vp))
    assert [list(p._slot_k_pages[1]) for p in st2.planes] == orig_dst_k2
    assert [list(p._slot_v_pages[1]) for p in st2.planes] == orig_dst_v2
    _assert_live_v2p_and_refcounts_consistent(be2, pool2, st2.planes)
    st2.close()
    _assert_pool_clean(be2, pool2)
    pool2.close()


# ===========================================================================
# Part A.4 — `reset_slots` & `BaseException`-safe `close()`
# ===========================================================================


def test_reset_slots_guards_no_exception_masking_and_closed_pool_cpu() -> None:
    """`SparseKvLayerGroup`, `_SparseQSAKVStorage`, and `RollingHybridCache` `reset_slots` must
    never mask primary unmap faults with secondary `commit_map_fence` faults or commit on closed pool."""
    # 1. SparseKvLayerGroup.reset_slots
    be, pool = _make_pool(64)
    l0 = _make_sb(pool, b_slots=2, cap_tokens=64)
    l1 = _make_sb(pool, b_slots=2, cap_tokens=64)
    grp = SparseKvLayerGroup([l0, l1])
    l0.ensure_mapped_for_write(0, 0, l0.toks_per_page)
    l1.ensure_mapped_for_write(0, 0, l1.toks_per_page)
    be.on_unmap_pages = lambda n, bid, vps: (_ for _ in ()).throw(OSError("group reset primary"))
    be.on_commit_map_fence = lambda n: (_ for _ in ()).throw(RuntimeError("group commit secondary"))
    with pytest.raises(OSError, match="group reset primary"):
        grp.reset_slots([0], force_unmap=True)
    be.on_unmap_pages = None
    be.on_commit_map_fence = None
    l0.close()
    l1.close()
    _assert_pool_clean(be, pool)
    pool.close()

    # 2. _SparseQSAKVStorage.reset_slots
    be2, pool2 = _make_pool(256)
    st = _make_qsa_storage(pool2, b_slots=2, cap=256)
    st.ensure_mapped([0], [0], st.lcm_toks_per_page)
    be2.on_unmap_pages = lambda n, bid, vps: (_ for _ in ()).throw(OSError("qsa reset primary"))
    be2.on_commit_map_fence = lambda n: (_ for _ in ()).throw(RuntimeError("qsa commit secondary"))
    with pytest.raises(OSError, match="qsa reset primary"):
        st.reset_slots([0], force_unmap=True)
    be2.on_unmap_pages = None
    be2.on_commit_map_fence = None
    st.close()
    _assert_pool_clean(be2, pool2)
    pool2.close()

    # 3. RollingHybridCache.reset_slots
    be3, pool3 = _make_pool(128)
    rhc = RollingHybridCache(
        _make_fake_qwen3_model(n_full_layers=2, n_kv=2, head_dim=64),
        b_slots=2,
        cap=64,
        sparse_pool=pool3,
    )
    for lc in rhc.layer_caches:
        lc._sparse_slot.ensure_mapped_for_write(0, 0, lc._sparse_slot.toks_per_page)
    be3.on_unmap_pages = lambda n, bid, vps: (_ for _ in ()).throw(OSError("rolling reset primary"))
    be3.on_commit_map_fence = lambda n: (_ for _ in ()).throw(RuntimeError("rolling commit secondary"))
    with pytest.raises(OSError, match="rolling reset primary"):
        rhc.reset_slots([0])
    be3.on_unmap_pages = None
    be3.on_commit_map_fence = None
    rhc.close()
    _assert_pool_clean(be3, pool3)
    pool3.close()

    # 4. Explicit `not pool.closed` guard in finally: closing pool mid-reset must NOT call commit_map_fence.
    for kind in ("group", "qsa", "rolling"):
        be_c, pool_c = _make_pool(256)
        commit_after_close = {"called": False}
        orig_commit = pool_c.commit_map_fence

        def _watch_commit(_orig: Any = orig_commit, _p: SparseKvPagePool = pool_c, _flag: dict[str, bool] = commit_after_close) -> None:
            if _p.closed:
                _flag["called"] = True
            _orig()

        pool_c.commit_map_fence = _watch_commit  # type: ignore[method-assign]
        if kind == "group":
            sb_c = _make_sb(pool_c, b_slots=2, cap_tokens=64)
            sb_c.ensure_mapped_for_write(0, 0, sb_c.toks_per_page)
            grp_c = SparseKvLayerGroup([sb_c])
            be_c.on_unmap_pages = lambda n, bid, vps, _p=pool_c: (_p.close(), (_ for _ in ()).throw(OSError("closed mid-reset")))[1]
            with pytest.raises(OSError, match="closed mid-reset"):
                grp_c.reset_slots([0], force_unmap=True)
        elif kind == "qsa":
            st_c = _make_qsa_storage(pool_c, b_slots=2, cap=256)
            st_c.ensure_mapped([0], [0], st_c.lcm_toks_per_page)
            be_c.on_unmap_pages = lambda n, bid, vps, _p=pool_c: (_p.close(), (_ for _ in ()).throw(OSError("closed mid-reset")))[1]
            with pytest.raises(OSError, match="closed mid-reset"):
                st_c.reset_slots([0], force_unmap=True)
        else:
            rhc_c = RollingHybridCache(
                _make_fake_qwen3_model(n_full_layers=1, n_kv=2, head_dim=64),
                b_slots=2,
                cap=64,
                sparse_pool=pool_c,
            )
            rhc_c.layer_caches[0]._sparse_slot.ensure_mapped_for_write(
                0, 0, rhc_c.layer_caches[0]._sparse_slot.toks_per_page
            )
            be_c.on_unmap_pages = lambda n, bid, vps, _p=pool_c: (_p.close(), (_ for _ in ()).throw(OSError("closed mid-reset")))[1]
            with pytest.raises(OSError, match="closed mid-reset"):
                rhc_c.reset_slots([0])
        assert commit_after_close["called"] is False
        assert pool_c.closed is True


@pytest.mark.parametrize("exc_cls", [OSError, KeyboardInterrupt])
def test_quantized_kv_cache_and_sparse_storage_base_exception_safe_close_cpu(
    exc_cls: type[BaseException],
) -> None:
    """`_SparseQuantizedStorage.close()` and `QuantizedKVCache.close()` close EVERY remaining
    plane, clear `qc._sparse`, leak 0 pages/vbufs, and re-raise the primary fault."""
    be, pool = _make_pool(256)
    qc = QuantizedKVCache(
        bits=4,
        group_size=64,
        bf16_window=False,
        sparse_pool=pool,
        sparse_capacity=256,
    )
    k = mx.ones((1, 2, 32, 64), dtype=mx.bfloat16)
    v = mx.ones((1, 2, 32, 64), dtype=mx.bfloat16)
    qc.write(k, v)
    assert qc._sparse is not None
    assert len(qc._sparse.planes) == 3
    planes = list(qc._sparse.planes)
    assert pool.allocated_phys_pages > 0

    orig_close_1 = planes[1].close

    def _faulty_plane1_close() -> None:
        orig_close_1()
        raise exc_cls("plane 1 close fault")

    planes[1].close = _faulty_plane1_close  # type: ignore[method-assign]

    with pytest.raises(exc_cls, match="plane 1 close fault"):
        qc.close()

    assert qc._sparse is None
    assert qc.k_w is None and qc.v_w is None
    assert all(p._closed for p in planes)
    _assert_pool_clean(be, pool)
    pool.close()


@pytest.mark.parametrize("exc_cls", [OSError, KeyboardInterrupt])
def test_rolling_hybrid_cache_base_exception_safe_close_cpu(
    exc_cls: type[BaseException],
) -> None:
    """`RollingHybridCache.close()` closes EVERY remaining layer and any owned pool even on
    Layer-0 `OSError` or `KeyboardInterrupt`, leaking 0 pages and 0 vbufs."""
    be, pool = _make_pool(128)
    rhc = RollingHybridCache(
        _make_fake_qwen3_model(n_full_layers=3, n_kv=2, head_dim=64),
        b_slots=2,
        cap=64,
        sparse_pool=pool,
    )
    rhc._owns_sparse_pool = True
    slots = []
    for lc in rhc.layer_caches:
        slot = lc._sparse_slot
        assert slot is not None
        slot.ensure_mapped_for_write(0, 0, slot.toks_per_page)
        slots.append(slot)
    assert pool.allocated_phys_pages == 6
    assert len(pool._vbuf_pages) == 6

    orig_close_0 = rhc.layer_caches[0].close

    def _faulty_layer0_close() -> None:
        orig_close_0()
        raise exc_cls("layer 0 close fault")

    rhc.layer_caches[0].close = _faulty_layer0_close  # type: ignore[method-assign]

    with pytest.raises(exc_cls, match="layer 0 close fault"):
        rhc.close()
    rhc.layer_caches[0].close = orig_close_0  # type: ignore[method-assign]

    assert all(s._closed for s in slots)
    assert pool.closed is True
    assert pool.allocated_phys_pages == 0
    assert be.live_vbuf_count(1) == 0


def test_sparse_kv_bare_python_s_import_zero_mlx_numpy_cpu() -> None:
    """`python -S` bare import of `fast_shared.sparse_kv` must load 0 `mlx` and 0 `numpy`."""
    src_root = Path(__file__).resolve().parents[1] / "src"
    code = (
        f"import sys; sys.path.insert(0, {str(src_root)!r}); "
        "import fast_shared.sparse_kv as skv; "
        "bad = [m for m in sys.modules if m == 'mlx' or m.startswith('mlx.') or m == 'numpy' or m.startswith('numpy.')]; "
        "assert not bad, f'Unexpected heavy imports: {bad}'; "
        "assert callable(skv.unmap_sparse_trailing_pages); "
        "assert callable(skv.restore_sparse_slot_ranges_locked); "
        "assert callable(skv.rollback_sparse_targets)"
    )
    res = subprocess.run(
        [sys.executable, "-S", "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"Bare import failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"


# ===========================================================================
# Part B — QuaRot `return_lse=True`, Split-K LSE, Sinks, Softmax/SDPA, Combine
# ===========================================================================


@pytest.mark.parametrize("use_win", [False, True])
def test_kv_sketch_quarot_return_lse_and_already_rotated_contract_cpu(
    monkeypatch: pytest.MonkeyPatch,
    use_win: bool,
) -> None:
    """`sparse_gather_sdpa_4d_th_qsa_blocks_batched_metal` must apply inverse QuaRot Hadamard
    when `use_quarot=True, q_already_rotated=False, return_lse=True` on BOTH `use_win=False`
    and `use_win=True`, while preserving `q_already_rotated=True` single-rotation semantics."""
    rng = np.random.default_rng(2026)
    b_act, h_q, h_kv, d = 2, 4, 2, 256
    t_len = 8
    num_splits = 2
    bank = get_hadamard_bank(256)

    q_plain = mx.array(rng.standard_normal((b_act, h_q, d)).astype(np.float32), dtype=mx.bfloat16)
    k_plain = mx.array(rng.standard_normal((b_act, t_len, h_kv, d)).astype(np.float32), dtype=mx.bfloat16)
    # Strongly asymmetric plain V so rotated V@H has large (~4.0+) max_abs_diff vs plain V!
    v_np = rng.standard_normal((b_act, t_len, h_kv, d)).astype(np.float32) * 0.5
    v_np[:, :, :, 0] += 6.0
    v_np[:, :, :, 1] -= 4.0
    v_plain = mx.array(v_np, dtype=mx.bfloat16)

    k_rot = bank.transform(k_plain, inverse=False)
    v_rot = bank.transform(v_plain, inverse=False)
    # Quantized-like tuple placeholder (3 tensors per bank); fake kernel reads rotated K/V directly.
    k_bank = (mx.zeros((b_act, t_len, h_kv, 32), dtype=mx.uint32), mx.ones((b_act, t_len, h_kv, 4), dtype=mx.bfloat16), mx.zeros((b_act, t_len, h_kv, 4), dtype=mx.bfloat16))
    v_bank = (mx.zeros((b_act, t_len, h_kv, 32), dtype=mx.uint32), mx.ones((b_act, t_len, h_kv, 4), dtype=mx.bfloat16), mx.zeros((b_act, t_len, h_kv, 4), dtype=mx.bfloat16))
    k_rot_f32 = np.asarray(k_rot.astype(mx.float32))  # guard: allow-fp32
    v_rot_f32 = np.asarray(v_rot.astype(mx.float32))  # guard: allow-fp32
    scale = 1.0 / math.sqrt(d)

    def _fake_stage1(gqa: int, **kwargs: Any) -> Callable[..., tuple[mx.array, mx.array, mx.array]]:
        def _run(inputs: list[mx.array], **kw: Any) -> tuple[mx.array, mx.array, mx.array]:
            q_in = np.asarray(inputs[0].astype(mx.float32))  # guard: allow-fp32
            bh = b_act * h_q
            o_p = np.zeros((bh, num_splits, d), dtype=np.float32)
            m_p = np.full((bh, num_splits), -1e30, dtype=np.float32)
            l_p = np.zeros((bh, num_splits), dtype=np.float32)
            half = t_len // 2
            for bi in range(b_act):
                for qh in range(h_q):
                    kvh = qh // gqa
                    idx = bi * h_q + qh
                    for sp, (t0, t1) in enumerate(((0, half), (half, t_len))):
                        logits = (k_rot_f32[bi, t0:t1, kvh, :] @ q_in[bi, qh, :]) * scale
                        m_s = float(np.max(logits))
                        w = np.exp(logits - m_s)
                        m_p[idx, sp] = m_s
                        l_p[idx, sp] = float(np.sum(w))
                        o_p[idx, sp] = w @ v_rot_f32[bi, t0:t1, kvh, :]
            return (
                mx.array(o_p, dtype=mx.float32),  # guard: allow-fp32
                mx.array(m_p, dtype=mx.float32),  # guard: allow-fp32
                mx.array(l_p, dtype=mx.float32),  # guard: allow-fp32
            )

        return _run

    def _cpu_reduce(o_part: mx.array, m_part: mx.array, l_part: mx.array) -> tuple[mx.array, mx.array]:
        o_np = np.asarray(o_part, dtype=np.float64)
        m_np = np.asarray(m_part, dtype=np.float64)
        l_np = np.asarray(l_part, dtype=np.float64)
        m_all = np.max(np.where(l_np > 0, m_np, -np.inf), axis=-1, keepdims=True)
        w = np.where(l_np > 0, np.exp(m_np - m_all), 0.0)
        l_all = np.sum(l_np * w, axis=-1, keepdims=True)
        out = np.sum(o_np * w[:, :, None], axis=1) / np.maximum(l_all, 1e-38)
        lse_log2 = (m_all[:, 0] + np.log(np.maximum(l_all[:, 0], 1e-38))) / math.log(2.0)
        return mx.array(out, dtype=mx.bfloat16), mx.array(lse_log2, dtype=mx.float32)  # guard: allow-fp32

    def _fake_splitk_reduce(o_part: mx.array, m_part: mx.array, l_part: mx.array, **kw: Any) -> mx.array:
        out, _ = _cpu_reduce(o_part, m_part, l_part)
        return out

    def _fake_win_reduce(gqa: int, **kwargs: Any) -> Callable[..., list[mx.array]]:
        ret_lse = bool(kwargs.get("return_lse", False))

        def _run(inputs: list[mx.array], **kw: Any) -> list[mx.array]:
            out, lse = _cpu_reduce(inputs[0], inputs[1], inputs[2])
            return [out, lse] if ret_lse else [out]

        return _run

    monkeypatch.setattr(ks, "_build_sparse_gather_sdpa_4d_th_qsa_blocks_batched_kernel", _fake_stage1)
    monkeypatch.setattr(ks, "splitk_reduce_metal", _fake_splitk_reduce)
    monkeypatch.setattr(ks, "_build_splitk_reduce_qsa_bf16_win_kernel", _fake_win_reduce)

    # Compute exact plain-space reference SDPA output & LSE.
    q_f32 = np.asarray(q_plain.astype(mx.float32))  # guard: allow-fp32
    k_f32 = np.asarray(k_plain.astype(mx.float32))  # guard: allow-fp32
    v_f32 = np.asarray(v_plain.astype(mx.float32))  # guard: allow-fp32
    ref_out = np.zeros((b_act, h_q, d), dtype=np.float32)
    ref_lse = np.zeros((b_act, h_q, 1, 1), dtype=np.float32)
    for bi in range(b_act):
        for qh in range(h_q):
            kvh = qh // (h_q // h_kv)
            logits = (k_f32[bi, :, kvh, :] @ q_f32[bi, qh, :]) * scale
            m_s = float(np.max(logits))
            w = np.exp(logits - m_s)
            ref_out[bi, qh] = (w / np.sum(w)) @ v_f32[bi, :, kvh, :]
            ref_lse[bi, qh, 0, 0] = (m_s + math.log(float(np.sum(w)))) / math.log(2.0)

    win_kwargs: dict[str, Any] = {}
    if use_win:
        win_kwargs = {
            "k_sink_bf16": mx.zeros((b_act, 1, h_kv, d), dtype=mx.bfloat16),
            "v_sink_bf16": mx.zeros((b_act, 1, h_kv, d), dtype=mx.bfloat16),
            "sink_lens": mx.zeros((b_act,), dtype=mx.uint32),
        }

    common = dict(
        k_bank=k_bank,
        v_bank=v_bank,
        blocks_b_nb=mx.zeros((b_act, 2), dtype=mx.int32),
        slot_ids=mx.arange(b_act, dtype=mx.int32),
        pad_offs=mx.zeros((b_act,), dtype=mx.int32),
        tail_starts=mx.zeros((b_act,), dtype=mx.int32),
        key_lens=mx.full((b_act,), t_len, dtype=mx.int32),
        bits=4,
        num_splits=num_splits,
        use_quarot=True,
        **win_kwargs,
    )

    out_no_lse = ks.sparse_gather_sdpa_4d_th_qsa_blocks_batched_metal(
        q_plain, return_lse=False, q_already_rotated=False, **common
    )
    out_with_lse, lse_log2 = ks.sparse_gather_sdpa_4d_th_qsa_blocks_batched_metal(
        q_plain, return_lse=True, q_already_rotated=False, **common
    )
    mx.eval(out_no_lse, out_with_lse, lse_log2)

    out_no_lse_np = np.asarray(out_no_lse.astype(mx.float32))  # guard: allow-fp32
    out_with_lse_np = np.asarray(out_with_lse.astype(mx.float32))  # guard: allow-fp32
    lse_np = np.asarray(lse_log2)
    assert float(np.max(np.abs(out_with_lse_np - out_no_lse_np))) == 0.0
    assert float(np.max(np.abs(out_with_lse_np - ref_out))) <= 0.05
    assert float(np.max(np.abs(lse_np - ref_lse))) <= 1e-2

    # Verify rotated space differs massively (> 2.0) so test genuinely catches missing inverse Hadamard!
    ref_rot_np = np.asarray(bank.transform(mx.array(ref_out, dtype=mx.bfloat16), inverse=False).astype(mx.float32))  # guard: allow-fp32
    assert float(np.max(np.abs(ref_rot_np - ref_out))) > 2.0

    # Verify q_already_rotated=True single-rotation contract (fs-kv80): stays in rotated space!
    q_rot = bank.transform(q_plain, inverse=False)
    out_rot, lse_rot = ks.sparse_gather_sdpa_4d_th_qsa_blocks_batched_metal(
        q_rot, return_lse=True, q_already_rotated=True, **common
    )
    out_unrot_after = bank.transform(out_rot, inverse=True)
    mx.eval(out_rot, out_unrot_after, lse_rot)
    assert float(np.max(np.abs(np.asarray(out_rot.astype(mx.float32)) - ref_rot_np))) <= 0.05  # guard: allow-fp32
    assert float(np.max(np.abs(np.asarray(out_unrot_after.astype(mx.float32)) - ref_out))) <= 0.05  # guard: allow-fp32


def test_kv_sketch_splitk_python_lse_pos_inf_neg_1e35_and_empty_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Python Split-K LSE merge (`use_win=False, return_lse=True`) preserves `+inf` and `-1e35`
    splits and handles empty / `-inf` splits with 0 NaNs."""
    b_act, h_q, h_kv, d, num_splits = 1, 5, 1, 256, 2
    m_vals = np.array(
        [
            [np.inf, 5.0],       # head 0: +inf active -> +inf (NOT -1e38!)
            [-1e35, 0.0],        # head 1: -1e35 active, split 1 inactive -> ~-1e35*log2(e)
            [0.0, 0.0],          # head 2: both inactive -> -1e38
            [-np.inf, -np.inf],  # head 3: both -inf -> -1e38 (0 NaN)
            [2.0, 4.0],          # head 4: normal finite -> exact log-sum-exp
        ],
        dtype=np.float32,
    )
    l_vals = np.array(
        [
            [1.0, 1.0],
            [1.0, 0.0],
            [0.0, 0.0],
            [1.0, 1.0],
            [1.5, 2.5],
        ],
        dtype=np.float32,
    )

    def _fake_stage1(gqa: int, **kwargs: Any) -> Callable[..., tuple[mx.array, mx.array, mx.array]]:
        def _run(inputs: list[mx.array], **kw: Any) -> tuple[mx.array, mx.array, mx.array]:
            return (
                mx.zeros((b_act * h_q, num_splits, d), dtype=mx.float32),  # guard: allow-fp32
                mx.array(m_vals, dtype=mx.float32),  # guard: allow-fp32
                mx.array(l_vals, dtype=mx.float32),  # guard: allow-fp32
            )

        return _run

    monkeypatch.setattr(ks, "_build_sparse_gather_sdpa_4d_th_qsa_blocks_batched_kernel", _fake_stage1)
    monkeypatch.setattr(
        ks,
        "splitk_reduce_metal",
        lambda o, m, l, **kw: mx.zeros((b_act * h_q, d), dtype=mx.bfloat16),
    )

    q = mx.zeros((b_act, h_q, d), dtype=mx.bfloat16)
    k = mx.zeros((b_act, 4, h_kv, d), dtype=mx.bfloat16)
    v = mx.zeros((b_act, 4, h_kv, d), dtype=mx.bfloat16)
    _, lse_log2 = ks.sparse_gather_sdpa_4d_th_qsa_blocks_batched_metal(
        q,
        k,
        v,
        mx.zeros((b_act, 1), dtype=mx.int32),
        mx.zeros((b_act,), dtype=mx.int32),
        mx.zeros((b_act,), dtype=mx.int32),
        mx.zeros((b_act,), dtype=mx.int32),
        mx.full((b_act,), 4, dtype=mx.int32),
        num_splits=num_splits,
        return_lse=True,
    )
    mx.eval(lse_log2)
    got = np.asarray(lse_log2).reshape(-1)
    assert not np.any(np.isnan(got)), f"Unexpected NaNs in Split-K LSE: {got}"
    assert np.isposinf(got[0]), f"Expected +inf for [+inf, 5.0], got {got[0]}"
    np.testing.assert_allclose(got[1], -1e35 / math.log(2.0), rtol=1e-5)
    assert got[2] == -1e38
    assert got[3] == -1e38
    exp4 = (4.0 + math.log(2.5 + 1.5 * math.exp(-2.0))) / math.log(2.0)
    np.testing.assert_allclose(got[4], exp4, rtol=1e-6, atol=1e-6)


def test_apply_learned_sinks_log2_empty_row_nan_inf_and_finite_ulp_cpu() -> None:
    """`_apply_learned_sinks_log2` yields 0 NaNs on empty rows with NaN/inf out and 0.0 ULP on finite."""
    out = mx.array(
        [[[[math.nan, math.inf, 3.0, -2.0], [1.25, -0.5, 2.0, 0.75]]]],
        dtype=mx.float32,  # guard: allow-fp32
    )
    lse = mx.array([[[[-1e38], [3.5]]]], dtype=mx.float32)  # guard: allow-fp32
    sinks = mx.array([1.25], dtype=mx.float32)  # guard: allow-fp32

    res = _apply_learned_sinks_log2(out, lse, sinks)
    mx.eval(res)
    got = np.asarray(res)
    # Row 0 (empty): 0 NaNs, exact zeros!
    assert not np.any(np.isnan(got[0, 0, 0]))
    np.testing.assert_array_equal(got[0, 0, 0], np.zeros(4, dtype=np.float32))
    # Row 1 (finite): 0.0 ULP exact match vs MLX FP32 sigmoid formula!
    lse_r1 = mx.array([[[[3.5]]]], dtype=mx.float32)  # guard: allow-fp32
    gate_ref_mx = mx.sigmoid(lse_r1 * mx.array(math.log(2.0), dtype=mx.float32) - sinks.reshape(1, -1, 1, 1))  # guard: allow-fp32
    ref_row1_mx = out[:, :, 1:2, :] * gate_ref_mx
    mx.eval(ref_row1_mx)
    assert float(np.max(np.abs(got[0, 0, 1] - np.asarray(ref_row1_mx)[0, 0, 0]))) == 0.0

    # Also test BF16 dtype + -inf empty sentinel!
    out_bf = out.astype(mx.bfloat16)
    lse_inf = mx.array([[[[-math.inf], [3.5]]]], dtype=mx.float32)  # guard: allow-fp32
    res_bf = _apply_learned_sinks_log2(out_bf, lse_inf, sinks)
    ref_bf_r1 = (out_bf[:, :, 1:2, :].astype(mx.float32) * gate_ref_mx).astype(mx.bfloat16)  # guard: allow-fp32
    mx.eval(res_bf, ref_bf_r1)
    got_bf = np.asarray(res_bf.astype(mx.float32))  # guard: allow-fp32
    assert res_bf.dtype == mx.bfloat16
    assert not np.any(np.isnan(got_bf))
    np.testing.assert_array_equal(got_bf[0, 0, 0], np.zeros(4, dtype=np.float32))
    assert float(np.max(np.abs(got_bf[0, 0, 1] - np.asarray(ref_bf_r1.astype(mx.float32))[0, 0, 0]))) == 0.0  # guard: allow-fp32


def test_scores_softmax_and_lse_pos_inf_neg_inf_and_bf16_sdpa_masked_nan_v_cpu() -> None:
    """`_scores_softmax_and_lse` preserves +inf rows & handles -inf rows safely;
    `_bf16_sdpa_with_lse` emits 0 NaNs on completely masked rows even when masked V has NaN/inf."""
    scores = mx.array(
        [
            [math.inf, 2.0, -1.0],
            [math.inf, math.inf, 2.0],
            [-math.inf, -math.inf, -math.inf],
            [1.0, 3.0, 2.0],
        ],
        dtype=mx.float32,  # guard: allow-fp32
    )
    probs, lse = _scores_softmax_and_lse(scores, valid_bool=None, out_dtype=mx.float32)  # guard: allow-fp32
    mx.eval(probs, lse)
    p_np = np.asarray(probs)
    l_np = np.asarray(lse).reshape(-1)
    assert not np.any(np.isnan(p_np))
    assert not np.any(np.isnan(l_np))
    np.testing.assert_allclose(p_np[0], [1.0, 0.0, 0.0], atol=0.0)
    assert np.isposinf(l_np[0])
    np.testing.assert_allclose(p_np[1], [0.5, 0.5, 0.0], atol=0.0)
    assert np.isposinf(l_np[1])
    np.testing.assert_allclose(p_np[2], [0.0, 0.0, 0.0], atol=0.0)
    assert l_np[2] == -1e38
    exp3 = np.exp(np.array([1.0, 3.0, 2.0]) - 3.0)
    np.testing.assert_allclose(p_np[3], exp3 / np.sum(exp3), rtol=1e-6, atol=1e-6)

    # `_bf16_sdpa_with_lse`: row 0 completely masked (row_ends=0), row 1 active; V[0] is NaN/inf!
    q = mx.ones((2, 4, 2, 8), dtype=mx.bfloat16)
    k = mx.ones((2, 2, 4, 8), dtype=mx.bfloat16)
    v_np = np.ones((2, 2, 4, 8), dtype=np.float32)
    v_np[0, :, :, 0] = np.nan
    v_np[0, :, :, 1] = np.inf
    v = mx.array(v_np, dtype=mx.bfloat16)

    out_rag, lse_rag = _bf16_sdpa_with_lse(q, k, v, scale=0.25, row_ends=[0, 4])
    mx.eval(out_rag, lse_rag)
    out_rag_np = np.asarray(out_rag.astype(mx.float32))  # guard: allow-fp32
    lse_rag_np = np.asarray(lse_rag)
    assert not np.any(np.isnan(out_rag_np)), f"NaN leaked into masked row: {out_rag_np[0]}"
    np.testing.assert_array_equal(out_rag_np[0], np.zeros_like(out_rag_np[0]))
    assert np.all(lse_rag_np[0] <= -1e30)
    np.testing.assert_allclose(out_rag_np[1], np.ones_like(out_rag_np[1]), atol=1e-2)

    # Also test additive -inf mask on completely masked row with NaN V!
    add_mask = mx.full((2, 1, 2, 4), -math.inf, dtype=mx.float32)  # guard: allow-fp32
    out_add, lse_add = _bf16_sdpa_with_lse(q, k, v, scale=0.25, mask=add_mask)
    mx.eval(out_add, lse_add)
    out_add_np = np.asarray(out_add.astype(mx.float32))  # guard: allow-fp32
    assert not np.any(np.isnan(out_add_np))
    np.testing.assert_array_equal(out_add_np, np.zeros_like(out_add_np))
    assert np.all(np.asarray(lse_add) <= -1e30)
    # Also test bool mask on completely masked row with NaN V!
    bool_mask = mx.zeros((2, 1, 2, 4), dtype=mx.bool_)
    out_bm, lse_bm = _bf16_sdpa_with_lse(q, k, v, scale=0.25, mask=bool_mask)
    mx.eval(out_bm, lse_bm)
    out_bm_np = np.asarray(out_bm.astype(mx.float32))  # guard: allow-fp32
    assert not np.any(np.isnan(out_bm_np))
    np.testing.assert_array_equal(out_bm_np, np.zeros_like(out_bm_np))
    assert np.all(np.asarray(lse_bm) <= -1e30)


def test_qsa_combine_lse_log2_empty_threshold_aligned_to_neg_1e30_cpu() -> None:
    """`_combine_lse_log2` uses unified `-1e37` empty threshold (`fs-m2pm`) matching `_merge_lse_log2` / sinks."""
    l1 = mx.array([-1e37, -1e38, -1e35, -1e29, 2.0, math.inf], dtype=mx.float32)  # guard: allow-fp32
    l2 = mx.array([5.0, -1e38, -1e38, -1e38, -1e38, 5.0], dtype=mx.float32)  # guard: allow-fp32
    got = _combine_lse_log2(l1, l2)
    mx.eval(got)
    arr = np.asarray(got)
    assert not np.any(np.isnan(arr))
    # -1e37 is empty (<= -1e37) -> select l2=5.0
    assert arr[0] == 5.0
    # -1e38 + -1e38: BOTH <= -1e37 -> empty sentinel -1e38
    assert arr[1] == np.float32(-1e38)
    # Valid FP32 -1e35 (> -1e37) + empty -1e38 -> preserves -1e35 (`fs-m2pm` fixes out/LSE split-brain!)
    assert arr[2] == np.float32(-1e35)
    # -1e29 > -1e37 is active + -1e38 empty -> preserves -1e29!
    assert arr[3] == np.float32(-1e29)
    # 2.0 active + -1e38 empty -> 2.0
    assert arr[4] == 2.0
    # +inf + 5.0 -> +inf
    assert np.isposinf(arr[5])
