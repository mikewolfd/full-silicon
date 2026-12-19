"""Pure-CPU regression suite for `fs-h2sd` (Part A float-page zero-fill + Part B LSE & Two-Cap).

Covers:
  Part A (`fast_shared.sparse_kv` async float-page zero-fill):
    1. Zero-synthetic real-data `uint32 -> bfloat16` physical-page recycling proof (starting
       from an all-zero heap, normal N(0, 0.25) `q4_quarot` packed words generate real IEEE-754
       bfloat16 NaN/Inf halfwords that poison recycled scale/bias pages without zero-fill, and
       yield 0 NaN + 0.0 ULP exact parity with `zero_pages` active).
    2. Full `0x7FC0`/`0x7E00` poisoned-heap parity matrix across:
       - `BatchQSAKVCache` / `QSAKVCache` / `Qwen4SparseAttention` (`q4_quarot` win=T/F, `q8`,
         `bf16`; dense + sparse; `B=1 append_b1 defer_quant`; `reset_slots` with `defwm=None/0`;
         `left_padding` incl. non-page-multiple bf16; `shared_prefix` + ragged suffix).
       - `QuantizedKVCache` direct callers (`q4_quarot` win=T/F, `q8` bf16 + `float16 0x7E00`;
         `compact_rows` alias safety incl. recycled free pages; `scatter_slot_from`).
       - `RollingKVCache` BF16 placement-sparse (`attend_rolling_decode` s_q=1 & s_q=10, empty
         slot with `defwm`, `shared_prefix` LSE path, `attend_prefill_batch` ragged cohort).
    3. Strict invariants:
       - Integer (`uint32`/`int8`/`uint8`) planes are NEVER zeroed (`0x7FC0` preserved).
       - Aliased (`refcount > 1`) pages (`map_aliased_pages`, `alias_prefix_from_slot`,
         `alias_mapped_slot` / `compact_rows`) are NEVER zeroed.
       - Both `deferred_fence=False` (inline) and `deferred_fence=True` (flushed on
         `commit_map_fence()`, plus CoW mid-fence flush) work for dual & `single_buffer=True`.
       - Atomic 0-leak rollback on `zero_pages` failure (inline, `SparseKvLayerGroup`,
         `_SparseQSAPlanes`, `ensure_qwen4_sparse_pages`).
       - `skv_ext_zero_pages_u64` MSL zero-spill check on macOS arm64.
       - `python -S` zero eager `mlx`/`numpy` imports in `fast_shared.sparse_kv`.
  Part B:
    1. `fast_qwen4.qsa._combine_lse_log2` fix (`mx.exp(-diff * math.log(2.0))`, no `mx.exp2`)
       + direct math verification across normal, extreme, `-1e38`, and `-inf` inputs +
       `shared_prefix` ragged `q4_quarot(bf16_window=True)` dense & sparse regression.
    2. Two-Cap `wired_limit_bytes` + fail-closed `model_and_runtime_bytes` hardening across
       `recommended_sparse_kv_budget_bytes`, `recommended_qwen4_sparse_kv_budget_bytes`, and
       `fast_qwen3.rolling` (`_estimate_qwen3_model_and_runtime_bytes` & `RollingHybridCache`).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
import platform
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

import fast_shared.sparse_kv as skv
from fast_shared.kv_quant import QuantizedKVCache
from fast_shared.sparse_kv import (
    DEFAULT_SLAB_PAGES,
    SPARSE_PAGE_SIZE_BYTES,
    SPARSE_SCATTER_MSL_SOURCE,
    SparseKvLayerGroup,
    SparseKvPagePool,
    SparseKvSlotBuffer,
    recommended_sparse_kv_budget_bytes,
)
from fast_qwen3.rolling import (
    RollingHybridCache,
    RollingKVCache,
    _estimate_qwen3_model_and_runtime_bytes,
)
from fast_qwen4.qsa import (
    BatchQSAKVCache,
    QSAKVCache,
    Qwen4SparseAttention,
    _combine_lse_log2,
    ensure_qwen4_sparse_pages,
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


class _UnifiedPhysicalPageZeroMockBackend:
    """Physical-page-accurate CPU mock supporting `b_t_h_d`, `b_h_t_d`, and `zero_pages`.

    Crucially, `map_pages` NEVER zeroes physical memory — fresh physical pages remain
    poisoned at `poison_u16` (or retain prior recycled bytes) until `SparseKvPagePool`
    explicitly invokes `zero_pages(...)`!
    """

    def __init__(
        self,
        *,
        page_size_bytes: int = 4096,
        poison_u16: int = 0x7FC0,
        fail_zero_on_call: int | None = None,
    ) -> None:
        self._page_size_bytes = int(page_size_bytes)
        self._poison_u16 = int(poison_u16)
        self._fail_zero_on_call = fail_zero_on_call
        self._next_ctx = 1
        self._ctxs: dict[int, dict[str, Any]] = {}
        self._arr_to_buf: dict[int, tuple[int, int]] = {}
        self._keep_arrays: dict[int, mx.array] = {}
        self._pool_ref: SparseKvPagePool | None = None

        self.zero_calls: int = 0
        self.zeroed_phys_pages: int = 0
        self.zeroed_dtypes: list[str] = []
        self.zero_attempted_calls: int = 0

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

    def poison_pages(self, ctx_ptr: int, phys_pages: Sequence[int], u16_val: int) -> None:
        c = self._ctxs[ctx_ptr]
        row = np.full(self._page_size_bytes // 2, int(u16_val), dtype=np.uint16).view(np.uint8)
        for pp in phys_pages:
            c["phys_mem"][int(pp)] = row

    def destroy_ctx(self, ctx_ptr: int) -> None:
        c = self._ctxs[ctx_ptr]
        c["destroyed"] = True
        c["allocated_slabs"].clear()
        for vb in c["vbufs"].values():
            arr_id = vb.get("arr_id")
            if arr_id is not None:
                self._arr_to_buf.pop(arr_id, None)
                self._keep_arrays.pop(arr_id, None)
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
        return bid, 0, 0x400000 + bid * 0x1000

    def release_virtual_buffer(self, ctx_ptr: int, buf_id: int) -> None:
        vb = self._ctxs[ctx_ptr]["vbufs"].pop(int(buf_id), None)
        if vb is not None and vb.get("arr_id") is not None:
            self._arr_to_buf.pop(vb["arr_id"], None)
            self._keep_arrays.pop(vb["arr_id"], None)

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

    def map_pages(
        self, ctx_ptr: int, buf_id: int, vp: Sequence[int], pp: Sequence[int], sync_mode: int
    ) -> None:
        c = self._ctxs[ctx_ptr]
        vb = c["vbufs"][int(buf_id)]
        sp = c["slab_pages"]
        for v, p in zip(vp, pp):
            vi, pi = int(v), int(p)
            assert 0 <= vi < vb["n_pages"]
            assert 0 <= pi < c["max_phys_pages"]
            vb["v2p"][vi] = pi
            c["allocated_slabs"].add(pi // sp)

    def unmap_pages(
        self, ctx_ptr: int, buf_id: int, vp: Sequence[int], sync_mode: int
    ) -> None:
        vb = self._ctxs[ctx_ptr]["vbufs"][int(buf_id)]
        for v in vp:
            vb["v2p"].pop(int(v), None)

    def begin_unmap_fence(self, ctx_ptr: int) -> None:
        pass

    def commit_map_fence(self, ctx_ptr: int) -> None:
        pass

    def wrap_sparse_buffer(
        self, ctx_ptr: int, buf_id: int, shape: Sequence[int], dtype_name: str
    ) -> mx.array:
        vb = self._ctxs[ctx_ptr]["vbufs"][int(buf_id)]
        vb["shape"] = tuple(int(x) for x in shape)
        vb["dtype_name"] = str(dtype_name)
        return self._materialize_vbuf(ctx_ptr, int(buf_id))

    def _zero_one_buf(self, buf: mx.array, vpages: Sequence[int], page_size_bytes: int) -> mx.array:
        assert int(page_size_bytes) == self._page_size_bytes
        ctx_ptr, bid = self._arr_to_buf[id(buf)]
        c = self._ctxs[ctx_ptr]
        vb = c["vbufs"][bid]
        dname = str(vb["dtype_name"])
        assert dname in ("bfloat16", "float16", "float32"), f"zero_pages called on non-float plane {dname!r}"
        rcs = self._pool_ref._refcounts if self._pool_ref is not None else None
        for vp in vpages:
            vpi = int(vp)
            if vpi not in vb["v2p"]:
                raise RuntimeError(f"zero_pages called on unmapped vpage {vpi} of buf {bid}")
            pp = vb["v2p"][vpi]
            if rcs is not None:
                assert rcs[pp] == 1, f"zero_pages called on aliased phys page {pp} (refcount={rcs[pp]})"
            c["phys_mem"][pp].fill(0)
            self.zeroed_phys_pages += 1
        self.zeroed_dtypes.append(dname)
        return self._materialize_vbuf(ctx_ptr, bid)

    def zero_pages(
        self,
        k_dst: mx.array,
        v_dst: mx.array | None,
        vpages: Sequence[int],
        page_size_bytes: int,
        *,
        single_buffer: bool = False,
    ) -> tuple[mx.array, mx.array | None]:
        self.zero_attempted_calls += 1
        if (
            self._fail_zero_on_call is not None
            and self.zero_attempted_calls == self._fail_zero_on_call
        ):
            raise RuntimeError("injected zero_pages failure")
        if not vpages:
            return k_dst, None if single_buffer else v_dst
        k_out = self._zero_one_buf(k_dst, vpages, page_size_bytes)
        if single_buffer or v_dst is None:
            self.zero_calls += 1
            return k_out, None
        v_out = self._zero_one_buf(v_dst, vpages, page_size_bytes)
        self.zero_calls += 1
        return k_out, v_out

    def _write_bytes_to_vbuf(
        self, ctx_ptr: int, buf_id: int, byte_off: int, data: np.ndarray
    ) -> None:
        c = self._ctxs[ctx_ptr]
        vb = c["vbufs"][int(buf_id)]
        ps = self._page_size_bytes
        pos = 0
        rem = data.size
        cur = byte_off
        while rem > 0:
            vp = cur // ps
            in_p = cur % ps
            take = min(rem, ps - in_p)
            if vp not in vb["v2p"]:
                raise RuntimeError(f"Write to unmapped virtual page {vp} on buf {buf_id}")
            pp = vb["v2p"][vp]
            c["phys_mem"][pp, in_p : in_p + take] = data[pos : pos + take]
            pos += take
            cur += take
            rem -= take

    def cow_copy_and_remap(
        self,
        ctx_ptr: int,
        buf_id: int,
        src_arr: Any,
        src_vpages: Sequence[int],
        dst_phys_pages: Sequence[int],
        old_phys_pages: Sequence[int] = (),
    ) -> None:
        c = self._ctxs[ctx_ptr]
        vb = c["vbufs"][int(buf_id)]
        sp = c["slab_pages"]
        for vp, dp in zip(src_vpages, dst_phys_pages):
            vpi, dpi = int(vp), int(dp)
            assert vpi in vb["v2p"], f"CoW fault on unmapped vpage {vpi}"
            old_p = vb["v2p"][vpi]
            c["allocated_slabs"].add(dpi // sp)
            c["phys_mem"][dpi] = c["phys_mem"][old_p].copy()
            vb["v2p"][vpi] = dpi

    def alias_fence(
        self, ctx_ptr: int, k_buf: mx.array, v_buf: mx.array | None = None
    ) -> tuple[mx.array, mx.array | None]:
        k_ctx, k_bid = self._arr_to_buf[id(k_buf)]
        k_out = self._materialize_vbuf(k_ctx, k_bid)
        if v_buf is None:
            return k_out, None
        if v_buf is k_buf:
            return k_out, k_out
        v_ctx, v_bid = self._arr_to_buf[id(v_buf)]
        return k_out, self._materialize_vbuf(v_ctx, v_bid)

    def alias_fence_eager(self, ctx_ptr: int) -> None:
        pass

    def _scatter_one_buf(
        self,
        buf: mx.array,
        src: mx.array,
        slot_ids: Sequence[int],
        positions: Sequence[int],
        valid_lens: Sequence[int] | None,
        *,
        src_is_bthd: bool,
        dst_is_bhtd: bool,
    ) -> mx.array:
        ctx_ptr, bid = self._arr_to_buf[id(buf)]
        vb = self._ctxs[ctx_ptr]["vbufs"][bid]
        dtype_name = vb["dtype_name"]
        elem_size = np.dtype(_NP_RAW_DTYPES[dtype_name]).itemsize
        src_u8 = _arr_to_raw_u8(src, dtype_name)

        if dst_is_bhtd:
            _, h_kv, cap, d = vb["shape"]
            if src_is_bthd:
                b_act, s_len, sh, sd = map(int, src.shape)
                assert sh == h_kv and sd == d
                src_4d = src_u8.reshape(b_act, s_len, h_kv, d * elem_size).transpose(0, 2, 1, 3)
            else:
                b_act, sh, s_len, sd = map(int, src.shape)
                assert sh == h_kv and sd == d
                src_4d = src_u8.reshape(b_act, h_kv, s_len, d * elem_size)
            row_bytes = d * elem_size
            head_bytes = cap * row_bytes
            slot_bytes = h_kv * head_bytes
            for r, (sid, p0) in enumerate(zip(slot_ids, positions)):
                vl = s_len if valid_lens is None else min(s_len, max(0, int(valid_lens[r])))
                if vl <= 0:
                    continue
                for h in range(h_kv):
                    byte_off = int(sid) * slot_bytes + h * head_bytes + int(p0) * row_bytes
                    chunk = np.ascontiguousarray(src_4d[r, h, :vl, :]).reshape(-1)
                    self._write_bytes_to_vbuf(ctx_ptr, bid, byte_off, chunk)
        else:
            _, cap, h_kv, d = vb["shape"]
            if src_is_bthd:
                b_act, s_len, sh, sd = map(int, src.shape)
                assert sh == h_kv and sd == d
                src_3d = src_u8.reshape(b_act, s_len, h_kv * d * elem_size)
            else:
                b_act, sh, s_len, sd = map(int, src.shape)
                assert sh == h_kv and sd == d
                src_3d = (
                    src_u8.reshape(b_act, h_kv, s_len, d * elem_size)
                    .transpose(0, 2, 1, 3)
                    .reshape(b_act, s_len, h_kv * d * elem_size)
                )
            tok_bytes = h_kv * d * elem_size
            slot_bytes = cap * tok_bytes
            for r, (sid, p0) in enumerate(zip(slot_ids, positions)):
                vl = s_len if valid_lens is None else min(s_len, max(0, int(valid_lens[r])))
                if vl <= 0:
                    continue
                byte_off = int(sid) * slot_bytes + int(p0) * tok_bytes
                chunk = np.ascontiguousarray(src_3d[r, :vl, :]).reshape(-1)
                self._write_bytes_to_vbuf(ctx_ptr, bid, byte_off, chunk)
        return self._materialize_vbuf(ctx_ptr, bid)

    def scatter_prefill(
        self,
        k_buf: mx.array,
        v_buf: mx.array | None,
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
        vl = None if valid_lens is None else [int(x) for x in np.asarray(valid_lens).tolist()]
        positions = [int(start_pos)] * len(sids)
        k_out = self._scatter_one_buf(
            k_buf, k_src, sids, positions, vl, src_is_bthd=src_is_bthd, dst_is_bhtd=dst_is_bhtd
        )
        if single_buffer or v_buf is None or v_src is None:
            return k_out, None
        v_out = self._scatter_one_buf(
            v_buf, v_src, sids, positions, vl, src_is_bthd=src_is_bthd, dst_is_bhtd=dst_is_bhtd
        )
        return k_out, v_out

    def scatter_decode(
        self,
        k_buf: mx.array,
        v_buf: mx.array | None,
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
        k_out = self._scatter_one_buf(
            k_buf, k_src, sids, pids, None, src_is_bthd=src_is_bthd, dst_is_bhtd=dst_is_bhtd
        )
        if single_buffer or v_buf is None or v_src is None:
            return k_out, None
        v_out = self._scatter_one_buf(
            v_buf, v_src, sids, pids, None, src_is_bthd=src_is_bthd, dst_is_bhtd=dst_is_bhtd
        )
        return k_out, v_out


class _NoZeroMockBackend(_UnifiedPhysicalPageZeroMockBackend):
    """Negative-control mock backend without `zero_pages` (models legacy unzeroed heap)."""

    zero_pages = None  # type: ignore[assignment]


def _make_pool(
    *,
    max_phys_pages: int = 1024,
    page_size_bytes: int = 4096,
    poison_u16: int = 0x7FC0,
    deferred_unmap_low_watermark: int | None = None,
    fail_zero_on_call: int | None = None,
    enable_zero: bool = True,
) -> tuple[_UnifiedPhysicalPageZeroMockBackend, SparseKvPagePool]:
    cls = _UnifiedPhysicalPageZeroMockBackend if enable_zero else _NoZeroMockBackend
    be = cls(
        page_size_bytes=page_size_bytes,
        poison_u16=poison_u16,
        fail_zero_on_call=fail_zero_on_call,
    )
    pool = SparseKvPagePool(
        max_phys_pages=max_phys_pages,
        backend=be,
        deferred_unmap_low_watermark=deferred_unmap_low_watermark,
    )
    be._pool_ref = pool
    return be, pool


def _assert_zero_nan_exact(actual: mx.array, ref: mx.array, label: str = "") -> None:
    mx.eval(actual, ref)
    a = np.asarray(actual.astype(mx.float32))
    r = np.asarray(ref.astype(mx.float32))
    assert int(np.isnan(a).sum()) == 0, f"{label}: found NaN in actual"
    assert int(np.isinf(a).sum()) == 0, f"{label}: found Inf in actual"
    assert int(np.isnan(r).sum()) == 0, f"{label}: found NaN in ref"
    assert np.array_equal(a, r), (
        f"{label}: ULP mismatch (max_abs_diff={float(np.max(np.abs(a - r))) if a.size else 0.0})"
    )


def _make_qsa_attn(
    *,
    hidden: int = 128,
    n_heads: int = 4,
    n_kv_heads: int = 2,
    head_dim: int = 128,
    index_head_dim: int = 32,
    compress_ratio: int = 4,
    block_topk: int = 64,
    seed: int = 17,
) -> Qwen4SparseAttention:
    mx.random.seed(seed)
    attn = Qwen4SparseAttention(
        hidden_size=hidden,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        index_head_dim=index_head_dim,
        compress_ratio=compress_ratio,
        block_topk=block_topk,
        partial_rotary_factor=0.25,
        rope_theta=10000.0,
    )
    mx.eval(attn.parameters())
    return attn


# ---------------------------------------------------------------------------
# 1. Zero-Synthetic Real `uint32 -> bfloat16` Page Recycling Proof
# ---------------------------------------------------------------------------


def test_real_uint32_to_bf16_page_recycling_zero_synthetic_poison_cpu() -> None:
    """Starting from an ALL-ZERO heap, recycling real `uint32` Q4 word pages into `bfloat16`
    scales/biases produces live NaNs without `zero_pages` and 0 NaN + 0.0 ULP with it.
    """
    for enable_zero in (False, True):
        mx.random.seed(999)
        be, pool = _make_pool(
            max_phys_pages=512,
            page_size_bytes=4096,
            poison_u16=0,  # 100% all-zero initial heap (ZERO synthetic poison!)
            enable_zero=enable_zero,
        )
        try:
            c1 = QuantizedKVCache(
                step=64,
                bits=4,
                group_size=64,
                use_quarot=True,
                bf16_window=False,
                sparse_pool=pool,
                sparse_capacity=512,
            )
            k_norm = (mx.random.normal((2, 2, 256, 128)) * 0.25).astype(mx.bfloat16)
            v_norm = (mx.random.normal((2, 2, 256, 128)) * 0.25).astype(mx.bfloat16)
            c1.write(k_norm, v_norm)

            assert c1._sparse is not None
            word_plane = c1._sparse.planes[0]
            word_ppages = sorted(
                {
                    p
                    for row in (word_plane._slot_k_pages + word_plane._slot_v_pages)
                    for p in row
                    if p is not None
                }
            )
            phys_mem = be._ctxs[pool._ctx]["phys_mem"]
            real_nan_inf = 0
            for pp in word_ppages:
                u16 = phys_mem[pp].view(np.uint16)
                real_nan_inf += int((((u16 >> 7) & 0xFF) == 0xFF).sum())
            assert real_nan_inf > 50, "Real N(0,0.25) Q4 words must contain real bf16 NaN/Inf halfwords"
            c1.close()

            v_lens = [32, 224, 64, 240]
            b, h_q, h_kv, d_head = 4, 4, 2, 128
            scale = 1.0 / (d_head**0.5)
            q2 = (mx.random.normal((b, h_q, max(v_lens), d_head)) * 0.25).astype(mx.bfloat16)
            k2 = (mx.random.normal((b, h_kv, max(v_lens), d_head)) * 0.25).astype(mx.bfloat16)
            v2 = (mx.random.normal((b, h_kv, max(v_lens), d_head)) * 0.25).astype(mx.bfloat16)
            c2_dense = QuantizedKVCache(step=64, bits=4, group_size=64, use_quarot=True, bf16_window=False)
            c2_sparse = QuantizedKVCache(
                step=64,
                bits=4,
                group_size=64,
                use_quarot=True,
                bf16_window=False,
                sparse_pool=pool,
                sparse_capacity=512,
            )
            od = c2_dense.attend(q2, k2, v2, scale=scale, mask="causal", valid_lengths=v_lens)
            os_ = c2_sparse.attend(q2, k2, v2, scale=scale, mask="causal", valid_lengths=v_lens)
            mx.eval(od, os_)
            if not enable_zero:
                pf_nans = sum(
                    int(np.isnan(np.asarray(os_[r, :, :ln, :].astype(mx.float32))).sum())
                    for r, ln in enumerate(v_lens)
                )
                assert pf_nans > 0, "Negative control without zero_pages must reproduce live NaNs"
            else:
                for r, ln in enumerate(v_lens):
                    _assert_zero_nan_exact(os_[r, :, :ln, :], od[r, :, :ln, :], f"real_recycle_pf_r{r}")
                q_dec = (mx.random.normal((b, h_q, 1, d_head)) * 0.25).astype(mx.bfloat16)
                k_dec = (mx.random.normal((b, h_kv, 1, d_head)) * 0.25).astype(mx.bfloat16)
                v_dec = (mx.random.normal((b, h_kv, 1, d_head)) * 0.25).astype(mx.bfloat16)
                od1 = c2_dense.attend(q_dec, k_dec, v_dec, scale=scale, mask="causal")
                os1 = c2_sparse.attend(q_dec, k_dec, v_dec, scale=scale, mask="causal")
                _assert_zero_nan_exact(os1, od1, "real_recycle_decode")
                assert be.zero_calls > 0
                assert all(dt == "bfloat16" for dt in be.zeroed_dtypes)
            c2_sparse.close()
            assert pool.allocated_phys_pages == 0
        finally:
            pool.close()


# ---------------------------------------------------------------------------
# 2. Suite A: BatchQSAKVCache / QSAKVCache (`0x7FC0` Poison Matrix)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kv_mode", "bf16_win", "regime", "block_topk", "v_lens"),
    [
        ("q4_quarot", True, "dense", 64, [80, 144, 112, 200]),
        ("q4_quarot", True, "sparse", 8, [80, 144, 112, 200]),
        ("q4_quarot", False, "dense", 64, [80, 144, 112, 200]),
        ("q4_quarot", False, "sparse", 8, [80, 144, 112, 200]),
        ("q8", False, "dense", 64, [80, 144, 112, 200]),
        ("q8", False, "sparse", 8, [80, 144, 112, 200]),
        ("bf16", False, "dense", 64, [5, 11, 7, 15]),
        ("bf16", False, "sparse", 8, [83, 147, 115, 203]),
    ],
)
def test_suite_a1_qsa_ragged_prefill_decode_and_unzeroed_int_planes_cpu(
    kv_mode: str, bf16_win: bool, regime: str, block_topk: int, v_lens: list[int]
) -> None:
    mx.random.seed(101)
    attn = _make_qsa_attn(head_dim=128, n_heads=4, n_kv_heads=2, block_topk=block_topk, seed=101)
    b = len(v_lens)
    x = (mx.random.normal((b, max(v_lens), 128)) * 0.25).astype(mx.bfloat16)
    mx.eval(x)

    c_dense = BatchQSAKVCache(
        b, 512, 2, 128, 32, compress_ratio=4, dtype=mx.bfloat16, kv_mode=kv_mode, bf16_window=bf16_win
    )
    be, pool = _make_pool(max_phys_pages=1024, page_size_bytes=4096, poison_u16=0x7FC0)
    c_sparse = BatchQSAKVCache(
        b,
        512,
        2,
        128,
        32,
        compress_ratio=4,
        dtype=mx.bfloat16,
        kv_mode=kv_mode,
        bf16_window=bf16_win,
        sparse_pool=pool,
    )
    try:
        out_d = attn(x, cache=c_dense, valid_lengths=v_lens)
        out_s = attn(x, cache=c_sparse, valid_lengths=v_lens)
        for r, ln in enumerate(v_lens):
            _assert_zero_nan_exact(out_s[r, :ln, :], out_d[r, :ln, :], f"A1_{kv_mode}_{regime}_r{r}")

        x1 = (mx.random.normal((b, 1, 128)) * 0.25).astype(mx.bfloat16)
        act = [True, False, True, True]
        od1 = attn(x1, cache=c_dense, active_mask=act)
        os1 = attn(x1, cache=c_sparse, active_mask=act)
        for r, a_flag in enumerate(act):
            if a_flag:
                _assert_zero_nan_exact(os1[r], od1[r], f"A1_{kv_mode}_{regime}_dec_r{r}")

        # Verify dequantize_slot_kv has 0 NaNs even across padded tail [offsets[0]:max_end].
        max_end = max(c_sparse.offsets)
        ks_dq, vs_dq = c_sparse.dequantize_slot_kv(tuple(range(b)), max_end)
        mx.eval(ks_dq, vs_dq)
        assert int(np.isnan(np.asarray(ks_dq.astype(mx.float32))).sum()) == 0
        assert int(np.isnan(np.asarray(vs_dq.astype(mx.float32))).sum()) == 0

        # CRITICAL INVARIANT: uint32 word planes stay 100% unzeroed (still contain 0x7FC0 in unwritten tail)!
        assert be.zero_calls > 0
        assert all(dt == "bfloat16" for dt in be.zeroed_dtypes)
        if kv_mode != "bf16":
            assert c_sparse._sparse is not None
            word_plane = c_sparse._sparse.planes[0]
            assert word_plane.dtype_name == "uint32"
            # Row 0 has unwritten tail tokens inside its last mapped uint32 page -> must retain 0x7FC0!
            row0_k_pp = [p for p in word_plane._slot_k_pages[0] if p is not None][-1]
            tail_u16 = be._ctxs[pool._ctx]["phys_mem"][row0_k_pp].view(np.uint16)
            assert int((tail_u16 == 0x7FC0).sum()) > 0, "uint32 word page must remain unzeroed at 0x7FC0"
    finally:
        c_sparse.close()
        assert pool.allocated_phys_pages == 0
        pool.close()


@pytest.mark.parametrize(("regime", "block_topk"), [("dense_masked", 64), ("sparse_b1", 8)])
def test_suite_a2_b1_append_b1_defer_quant_zero_nan_cpu(regime: str, block_topk: int) -> None:
    """Single-request B=1 `append_b1` `defer_quant` (Hot32 unsealed) must produce 0 NaN & 0.0 ULP."""
    mx.random.seed(202)
    attn = _make_qsa_attn(head_dim=128, n_heads=4, n_kv_heads=2, block_topk=block_topk, seed=202)
    c_dense = QSAKVCache(
        512, 2, 128, 32, compress_ratio=4, dtype=mx.bfloat16, kv_mode="q4_quarot", bf16_window=True
    )
    be, pool = _make_pool(max_phys_pages=1024, page_size_bytes=4096, poison_u16=0x7FC0)
    c_sparse = QSAKVCache(
        512,
        2,
        128,
        32,
        compress_ratio=4,
        dtype=mx.bfloat16,
        kv_mode="q4_quarot",
        bf16_window=True,
        sparse_pool=pool,
    )
    try:
        n_prefill = 48
        xp = (mx.random.normal((1, n_prefill, 128)) * 0.25).astype(mx.bfloat16)
        _ = attn(xp, cache=c_dense)
        _ = attn(xp, cache=c_sparse)
        for step in range(8):
            x1 = (mx.random.normal((1, 1, 128)) * 0.25).astype(mx.bfloat16)
            m = (
                mx.ones((1, 1, 1, n_prefill + step + 1), dtype=mx.bool_)
                if regime == "dense_masked"
                else None
            )
            od = attn(x1, mask=m, cache=c_dense, fast_b1=(m is None))
            os_ = attn(x1, mask=m, cache=c_sparse, fast_b1=(m is None))
            _assert_zero_nan_exact(os_, od, f"A2_b1_{regime}_step{step}")
        assert all(dt == "bfloat16" for dt in be.zeroed_dtypes)
    finally:
        c_sparse.close()
        assert pool.allocated_phys_pages == 0
        pool.close()


@pytest.mark.parametrize(
    ("kv_mode", "bf16_win", "def_wm"),
    [
        ("q4_quarot", True, None),
        ("q4_quarot", True, 0),
        ("q8", False, None),
        ("q8", False, 0),
        ("bf16", False, None),
        ("bf16", False, 0),
    ],
)
def test_suite_a3_reset_slots_reuse_zero_nan_cpu(
    kv_mode: str, bf16_win: bool, def_wm: int | None
) -> None:
    mx.random.seed(303)
    attn = _make_qsa_attn(head_dim=128, n_heads=4, n_kv_heads=2, block_topk=64, seed=303)
    c_dense = BatchQSAKVCache(
        2, 512, 2, 128, 32, compress_ratio=4, dtype=mx.bfloat16, kv_mode=kv_mode, bf16_window=bf16_win
    )
    be, pool = _make_pool(
        max_phys_pages=1024,
        page_size_bytes=4096,
        poison_u16=0x7FC0,
        deferred_unmap_low_watermark=def_wm,
    )
    c_sparse = BatchQSAKVCache(
        2,
        512,
        2,
        128,
        32,
        compress_ratio=4,
        dtype=mx.bfloat16,
        kv_mode=kv_mode,
        bf16_window=bf16_win,
        sparse_pool=pool,
    )
    try:
        l0 = 15 if kv_mode == "bf16" else 100
        x0 = (mx.random.normal((2, l0, 128)) * 0.25).astype(mx.bfloat16)
        _ = attn(x0, cache=c_dense)
        _ = attn(x0, cache=c_sparse)
        c_dense.reset_slots([0])
        c_sparse.reset_slots([0])
        if def_wm is None:
            free_pages = [p for p, rc in enumerate(pool._refcounts) if rc == 0]
            be.poison_pages(pool._ctx, free_pages, 0x7FC0)
        l_short = 5 if kv_mode == "bf16" else 40
        xs = (mx.random.normal((1, l_short, 128)) * 0.25).astype(mx.bfloat16)
        _ = attn(xs, cache=c_dense, slot_ids=(0,))
        _ = attn(xs, cache=c_sparse, slot_ids=(0,))
        x1 = (mx.random.normal((2, 1, 128)) * 0.25).astype(mx.bfloat16)
        od = attn(x1, cache=c_dense, slot_ids=(0, 1))
        os_ = attn(x1, cache=c_sparse, slot_ids=(0, 1))
        _assert_zero_nan_exact(os_[0], od[0], f"A3_{kv_mode}_defwm{def_wm}_s0")
        _assert_zero_nan_exact(os_[1], od[1], f"A3_{kv_mode}_defwm{def_wm}_s1")
    finally:
        c_sparse.close()
        assert pool.allocated_phys_pages == 0
        pool.close()


@pytest.mark.parametrize(
    ("kv_mode", "bf16_win", "lp", "lens", "true_lp"),
    [
        ("q4_quarot", True, [40, 0], [60, 100], False),
        ("q8", False, [40, 0], [60, 100], False),
        ("bf16", False, [3, 0], [10, 13], False),
        ("q4_quarot", True, [40, 0], [60, 100], True),
        ("q8", False, [40, 0], [60, 100], True),
        ("bf16", False, [43, 0], [60, 103], True),
    ],
)
@pytest.mark.parametrize(("regime", "block_topk"), [("dense", 64), ("sparse", 4)])
def test_suite_a4_left_padding_zero_nan_cpu(
    kv_mode: str,
    bf16_win: bool,
    lp: list[int],
    lens: list[int],
    true_lp: bool,
    regime: str,
    block_topk: int,
) -> None:
    mx.random.seed(404)
    attn = _make_qsa_attn(head_dim=128, n_heads=4, n_kv_heads=2, block_topk=block_topk, seed=404)
    c_dense = BatchQSAKVCache(
        2,
        512,
        2,
        128,
        32,
        compress_ratio=4,
        dtype=mx.bfloat16,
        kv_mode=kv_mode,
        bf16_window=bf16_win,
        left_padding=lp,
    )
    _, pool = _make_pool(max_phys_pages=1024, page_size_bytes=4096, poison_u16=0x7FC0)
    c_sparse = BatchQSAKVCache(
        2,
        512,
        2,
        128,
        32,
        compress_ratio=4,
        dtype=mx.bfloat16,
        kv_mode=kv_mode,
        bf16_window=bf16_win,
        left_padding=lp,
        sparse_pool=pool,
    )
    if true_lp:
        c_dense.offsets = list(lp)
        c_sparse.offsets = list(lp)
    try:
        for s_i, ln_i in enumerate(lens):
            xs = (mx.random.normal((1, ln_i, 128)) * 0.25).astype(mx.bfloat16)
            _ = attn(xs, cache=c_dense, slot_ids=(s_i,))
            _ = attn(xs, cache=c_sparse, slot_ids=(s_i,))
        x1 = (mx.random.normal((2, 1, 128)) * 0.25).astype(mx.bfloat16)
        od = attn(x1, cache=c_dense, slot_ids=(0, 1))
        os_ = attn(x1, cache=c_sparse, slot_ids=(0, 1))
        _assert_zero_nan_exact(os_[0], od[0], f"A4_{kv_mode}_{regime}_tlp{int(true_lp)}_s0")
        _assert_zero_nan_exact(os_[1], od[1], f"A4_{kv_mode}_{regime}_tlp{int(true_lp)}_s1")
    finally:
        c_sparse.close()
        assert pool.allocated_phys_pages == 0
        pool.close()


@pytest.mark.parametrize(
    ("kv_mode", "bf16_win"),
    [("bf16", False), ("q4_quarot", True), ("q8", False)],
)
def test_suite_a5_shared_prefix_ragged_and_lse_regression_cpu(
    kv_mode: str, bf16_win: bool
) -> None:
    """Regresses BOTH `qsa.py` `_combine_lse_log2` `mx.exp2` crash (dense & sparse
    `q4_quarot(bf16_window=True)`) AND `0x7FC0` sparse NaN poisoning across shared prefix!
    """
    mx.random.seed(505)
    attn = _make_qsa_attn(head_dim=128, n_heads=4, n_kv_heads=2, block_topk=64, seed=505)
    c_pre = QSAKVCache(
        64, 2, 128, 32, compress_ratio=4, dtype=mx.bfloat16, kv_mode=kv_mode, bf16_window=bf16_win
    )
    x_pre = (mx.random.normal((1, 16, 128)) * 0.25).astype(mx.bfloat16)
    _ = attn(x_pre, cache=c_pre)
    snap = c_pre.snapshot_slot(0)

    c_dense = BatchQSAKVCache(
        2, 256, 2, 128, 32, compress_ratio=4, dtype=mx.bfloat16, kv_mode=kv_mode, bf16_window=bf16_win
    )
    c_dense.attach_shared_prefix(snap)
    _, pool = _make_pool(max_phys_pages=1024, page_size_bytes=4096, poison_u16=0x7FC0)
    c_sparse = BatchQSAKVCache(
        2,
        256,
        2,
        128,
        32,
        compress_ratio=4,
        dtype=mx.bfloat16,
        kv_mode=kv_mode,
        bf16_window=bf16_win,
        sparse_pool=pool,
    )
    c_sparse.attach_shared_prefix(snap)
    try:
        v_lens = [5, 13] if kv_mode == "bf16" else [48, 96]
        xs = (mx.random.normal((2, max(v_lens), 128)) * 0.25).astype(mx.bfloat16)
        od = attn(xs, cache=c_dense, valid_lengths=v_lens)
        os_ = attn(xs, cache=c_sparse, valid_lengths=v_lens)
        _assert_zero_nan_exact(os_[0, : v_lens[0]], od[0, : v_lens[0]], f"A5_{kv_mode}_pf_r0")
        _assert_zero_nan_exact(os_[1, : v_lens[1]], od[1, : v_lens[1]], f"A5_{kv_mode}_pf_r1")
        x1 = (mx.random.normal((2, 1, 128)) * 0.25).astype(mx.bfloat16)
        od1 = attn(x1, cache=c_dense)
        os1 = attn(x1, cache=c_sparse)
        _assert_zero_nan_exact(os1[0], od1[0], f"A5_{kv_mode}_dec_r0")
        _assert_zero_nan_exact(os1[1], od1[1], f"A5_{kv_mode}_dec_r1")
    finally:
        c_sparse.close()
        assert pool.allocated_phys_pages == 0
        pool.close()


# ---------------------------------------------------------------------------
# 3. Suite B: Direct `QuantizedKVCache` (`0x7FC0`/`0x7E00` + `compact_rows` alias safety)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("bits", "quarot", "win", "dtype", "poison"),
    [
        (4, True, True, mx.bfloat16, 0x7FC0),
        (4, True, False, mx.bfloat16, 0x7FC0),
        (8, False, False, mx.bfloat16, 0x7FC0),
        (8, False, False, mx.float16, 0x7E00),
    ],
)
def test_suite_b1_quantized_kv_cache_direct_zero_nan_and_unzeroed_words_cpu(
    bits: int, quarot: bool, win: bool, dtype: mx.Dtype, poison: int
) -> None:
    mx.random.seed(601)
    h_q, h_kv, d_head = 4, 2, 128
    scale = 1.0 / (d_head**0.5)
    v_lens = [80, 144, 112, 200] if win else [27, 54, 40, 88]
    b = len(v_lens)
    q_pf = (mx.random.normal((b, h_q, max(v_lens), d_head)) * 0.2).astype(dtype)
    k_pf = (mx.random.normal((b, h_kv, max(v_lens), d_head)) * 0.2).astype(dtype)
    v_pf = (mx.random.normal((b, h_kv, max(v_lens), d_head)) * 0.2).astype(dtype)

    c_dense = QuantizedKVCache(step=64, bits=bits, group_size=64, use_quarot=quarot, bf16_window=win)
    be, pool = _make_pool(max_phys_pages=1024, page_size_bytes=4096, poison_u16=poison)
    c_sparse = QuantizedKVCache(
        step=64,
        bits=bits,
        group_size=64,
        use_quarot=quarot,
        bf16_window=win,
        sparse_pool=pool,
        sparse_capacity=512,
    )
    try:
        od_pf = c_dense.attend(q_pf, k_pf, v_pf, scale=scale, mask="causal", valid_lengths=v_lens)
        os_pf = c_sparse.attend(q_pf, k_pf, v_pf, scale=scale, mask="causal", valid_lengths=v_lens)
        for r, ln in enumerate(v_lens):
            _assert_zero_nan_exact(os_pf[r, :, :ln, :], od_pf[r, :, :ln, :], f"B1_b{bits}_r{r}")

        q1 = (mx.random.normal((b, h_q, 1, d_head)) * 0.2).astype(dtype)
        k1 = (mx.random.normal((b, h_kv, 1, d_head)) * 0.2).astype(dtype)
        v1 = (mx.random.normal((b, h_kv, 1, d_head)) * 0.2).astype(dtype)
        od_d1 = c_dense.attend(q1, k1, v1, scale=scale, mask="causal")
        os_d1 = c_sparse.attend(q1, k1, v1, scale=scale, mask="causal")
        _assert_zero_nan_exact(os_d1, od_d1, f"B1_b{bits}_dec")

        kdq, vdq = c_sparse.fetch_dequantized(out_dtype=dtype)
        mx.eval(kdq, vdq)
        assert int(np.isnan(np.asarray(kdq.astype(mx.float32))).sum()) == 0
        assert int(np.isnan(np.asarray(vdq.astype(mx.float32))).sum()) == 0

        # Confirm integer uint32 word plane was NEVER zeroed (unwritten tail retains poison bits).
        expected_float_name = "float16" if dtype == mx.float16 else "bfloat16"
        assert be.zero_calls > 0
        assert all(dt == expected_float_name for dt in be.zeroed_dtypes)
        assert c_sparse._sparse is not None
        word_plane = c_sparse._sparse.planes[0]
        row0_k_pp = [p for p in word_plane._slot_k_pages[0] if p is not None][-1]
        tail_u16 = be._ctxs[pool._ctx]["phys_mem"][row0_k_pp].view(np.uint16)
        assert int((tail_u16 == poison).sum()) > 0
    finally:
        c_sparse.close()
        assert pool.allocated_phys_pages == 0
        pool.close()


@pytest.mark.parametrize(
    ("bits", "quarot", "win", "v_lens", "keep", "post_chunk", "cap", "repoison_free"),
    [
        (8, False, False, [0, 40, 72], [0, 1], 24, 256, False),
        (4, True, True, [50, 104], [0], 22, 256, False),
        (8, False, False, [500, 620], [0], 20, 1024, False),
        (4, True, True, [50, 104], [0], 22, 256, True),
        (8, False, False, [500, 620], [0], 20, 1024, True),
    ],
)
def test_suite_b2_compact_rows_alias_safety_cpu(
    bits: int,
    quarot: bool,
    win: bool,
    v_lens: list[int],
    keep: list[int],
    post_chunk: int,
    cap: int,
    repoison_free: bool,
) -> None:
    """`compact_rows` -> `alias_mapped_slot` -> `map_aliased_pages` must NEVER zero aliased pages."""
    mx.random.seed(615)
    d_c = 256
    sc = 1.0 / (d_c**0.5)
    b0 = len(v_lens)
    q0 = (mx.random.normal((b0, 2, max(v_lens), d_c)) * 0.2).astype(mx.bfloat16)
    k0 = (mx.random.normal((b0, 1, max(v_lens), d_c)) * 0.2).astype(mx.bfloat16)
    v0 = (mx.random.normal((b0, 1, max(v_lens), d_c)) * 0.2).astype(mx.bfloat16)

    c_dense = QuantizedKVCache(step=64, bits=bits, group_size=64, use_quarot=quarot, bf16_window=win)
    be, pool = _make_pool(max_phys_pages=1024, page_size_bytes=4096, poison_u16=0x7FC0)
    c_sparse = QuantizedKVCache(
        step=64,
        bits=bits,
        group_size=64,
        use_quarot=quarot,
        bf16_window=win,
        sparse_pool=pool,
        sparse_capacity=cap,
    )
    try:
        _ = c_dense.attend(q0, k0, v0, scale=sc, mask="causal", valid_lengths=v_lens)
        _ = c_sparse.attend(q0, k0, v0, scale=sc, mask="causal", valid_lengths=v_lens)
        zero_calls_before_compact = be.zero_calls
        idx_mx = mx.array(keep, dtype=mx.int32)
        c_dense.compact_rows(idx_mx)
        c_sparse.compact_rows(idx_mx)
        # Aliasing during compact_rows MUST trigger 0 zero_pages calls!
        assert be.zero_calls == zero_calls_before_compact
        if repoison_free:
            be.poison_pages(pool._ctx, [pp for pp, rc in enumerate(pool._refcounts) if rc == 0], 0x7FC0)
        bk = len(keep)
        qc = (mx.random.normal((bk, 2, post_chunk, d_c)) * 0.2).astype(mx.bfloat16)
        kc = (mx.random.normal((bk, 1, post_chunk, d_c)) * 0.2).astype(mx.bfloat16)
        vc = (mx.random.normal((bk, 1, post_chunk, d_c)) * 0.2).astype(mx.bfloat16)
        od_c = c_dense.attend(qc, kc, vc, scale=sc, mask="causal")
        os_c = c_sparse.attend(qc, kc, vc, scale=sc, mask="causal")
        _assert_zero_nan_exact(os_c, od_c, "B2_post_chunk")

        q1 = (mx.random.normal((bk, 2, 1, d_c)) * 0.2).astype(mx.bfloat16)
        k1 = (mx.random.normal((bk, 1, 1, d_c)) * 0.2).astype(mx.bfloat16)
        v1 = (mx.random.normal((bk, 1, 1, d_c)) * 0.2).astype(mx.bfloat16)
        od_1 = c_dense.attend(q1, k1, v1, scale=sc, mask="causal")
        os_1 = c_sparse.attend(q1, k1, v1, scale=sc, mask="causal")
        _assert_zero_nan_exact(os_1, od_1, "B2_post_decode")
    finally:
        c_sparse.close()
        assert pool.allocated_phys_pages == 0
        pool.close()


def test_suite_b3_scatter_slot_from_short_slot_cpu() -> None:
    mx.random.seed(630)
    scale = 1.0 / (128**0.5)
    src = QuantizedKVCache(step=64, bits=8, group_size=64, use_quarot=False, bf16_window=False)
    src.write(
        (mx.random.normal((1, 2, 24, 128)) * 0.2).astype(mx.bfloat16),
        (mx.random.normal((1, 2, 24, 128)) * 0.2).astype(mx.bfloat16),
    )
    src_long = QuantizedKVCache(step=64, bits=8, group_size=64, use_quarot=False, bf16_window=False)
    src_long.write(
        (mx.random.normal((1, 2, 80, 128)) * 0.2).astype(mx.bfloat16),
        (mx.random.normal((1, 2, 80, 128)) * 0.2).astype(mx.bfloat16),
    )
    dst_dense = QuantizedKVCache(step=64, bits=8, group_size=64, use_quarot=False, bf16_window=False)
    _, pool = _make_pool(max_phys_pages=512, page_size_bytes=4096, poison_u16=0x7FC0)
    dst_sparse = QuantizedKVCache(
        step=64,
        bits=8,
        group_size=64,
        use_quarot=False,
        bf16_window=False,
        sparse_pool=pool,
        sparse_capacity=256,
    )
    try:
        dst_dense.scatter_slot_from(src_long, slot_r=1, b_slots=2, new_len=80, new_max_kv=80)
        dst_dense.scatter_slot_from(src, slot_r=0, b_slots=2, new_len=24, new_max_kv=80)
        dst_sparse.scatter_slot_from(src_long, slot_r=1, b_slots=2, new_len=80, new_max_kv=80)
        dst_sparse.scatter_slot_from(src, slot_r=0, b_slots=2, new_len=24, new_max_kv=80)
        q1 = (mx.random.normal((2, 4, 1, 128)) * 0.2).astype(mx.bfloat16)
        k1 = (mx.random.normal((2, 2, 1, 128)) * 0.2).astype(mx.bfloat16)
        v1 = (mx.random.normal((2, 2, 1, 128)) * 0.2).astype(mx.bfloat16)
        od = dst_dense.attend(q1, k1, v1, scale=scale, mask="causal", seq_lens=[24, 80])
        os_ = dst_sparse.attend(q1, k1, v1, scale=scale, mask="causal", seq_lens=[24, 80])
        _assert_zero_nan_exact(os_, od, "B3_scatter_slot_from")
    finally:
        dst_sparse.close()
        assert pool.allocated_phys_pages == 0
        pool.close()


# ---------------------------------------------------------------------------
# 4. Suite C: `RollingKVCache` BF16 Placement-Sparse Matrix
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("case_name", "s_q", "v_lens"),
    [
        ("ragged_sq1_no_shared", 1, [5, 11, 7, 15]),
        ("ragged_sq10_gt8_gpu_fallback", 10, [12, 20, 14, 22]),
        ("empty_slot0_valid0_with_defwm", 1, [0, 15]),
    ],
)
def test_suite_c1_rolling_kv_decode_zero_nan_cpu(
    case_name: str, s_q: int, v_lens: list[int]
) -> None:
    mx.random.seed(701)
    n_q, n_kv, hd = 4, 2, 128
    scale = 1.0 / (hd**0.5)
    b = len(v_lens)
    def_wm = 0 if "defwm" in case_name else None
    c_dense = RollingKVCache(b, 64, n_kv, hd, sparse_pool=None)
    _, pool = _make_pool(
        max_phys_pages=512,
        page_size_bytes=4096,
        poison_u16=0x7FC0,
        deferred_unmap_low_watermark=def_wm,
    )
    c_sparse = RollingKVCache(b, 64, n_kv, hd, sparse_pool=pool)
    try:
        if "defwm" in case_name:
            k_tmp = (mx.random.normal((1, n_kv, 4, hd)) * 0.2).astype(mx.bfloat16)
            v_tmp = (mx.random.normal((1, n_kv, 4, hd)) * 0.2).astype(mx.bfloat16)
            c_sparse.scatter_prefill(0, k_tmp, v_tmp, start_pos=0)
            c_sparse.reset_slots([0])
        for s_i, ln in enumerate(v_lens):
            if ln > 0:
                ki = (mx.random.normal((1, n_kv, ln, hd)) * 0.2).astype(mx.bfloat16)
                vi = (mx.random.normal((1, n_kv, ln, hd)) * 0.2).astype(mx.bfloat16)
                c_dense.scatter_prefill(s_i, ki, vi, start_pos=0)
                c_sparse.scatter_prefill(s_i, ki, vi, start_pos=0)
        q = (mx.random.normal((b, n_q, s_q, hd)) * 0.2).astype(mx.bfloat16)
        od = c_dense.attend_rolling_decode(q, list(range(b)), v_lens, scale)
        os_ = c_sparse.attend_rolling_decode(q, list(range(b)), v_lens, scale)
        _assert_zero_nan_exact(os_, od, f"C1_{case_name}")
    finally:
        c_sparse.close()
        assert pool.allocated_phys_pages == 0
        pool.close()


def test_suite_c2_rolling_shared_prefix_decode_zero_nan_cpu() -> None:
    mx.random.seed(710)
    n_q, n_kv, hd = 4, 2, 128
    scale = 1.0 / (hd**0.5)
    b = 4
    shared_len = 16
    loc_lens = [5, 11, 7, 15]
    tot_lens = [shared_len + x for x in loc_lens]
    k_pre = (mx.random.normal((1, n_kv, shared_len, hd)) * 0.2).astype(mx.bfloat16)
    v_pre = (mx.random.normal((1, n_kv, shared_len, hd)) * 0.2).astype(mx.bfloat16)
    c_dense = RollingKVCache(b, 64, n_kv, hd, sparse_pool=None)
    c_dense.attach_shared_prefix(k_pre, v_pre)
    _, pool = _make_pool(max_phys_pages=512, page_size_bytes=4096, poison_u16=0x7FC0)
    c_sparse = RollingKVCache(b, 64, n_kv, hd, sparse_pool=pool)
    c_sparse.attach_shared_prefix(k_pre, v_pre)
    try:
        for s_i, ln in enumerate(loc_lens):
            ki = (mx.random.normal((1, n_kv, ln, hd)) * 0.2).astype(mx.bfloat16)
            vi = (mx.random.normal((1, n_kv, ln, hd)) * 0.2).astype(mx.bfloat16)
            c_dense.scatter_prefill(s_i, ki, vi, start_pos=shared_len)
            c_sparse.scatter_prefill(s_i, ki, vi, start_pos=shared_len)
        q1 = (mx.random.normal((b, n_q, 1, hd)) * 0.2).astype(mx.bfloat16)
        od = c_dense.attend_rolling_decode(q1, list(range(b)), tot_lens, scale)
        os_ = c_sparse.attend_rolling_decode(q1, list(range(b)), tot_lens, scale)
        _assert_zero_nan_exact(os_, od, "C2_rolling_shared_prefix")
    finally:
        c_sparse.close()
        assert pool.allocated_phys_pages == 0
        pool.close()


@pytest.mark.parametrize("with_shared", [False, True])
def test_suite_c3_rolling_cohort_prefill_zero_nan_cpu(with_shared: bool) -> None:
    mx.random.seed(720)
    n_q, n_kv, hd = 4, 2, 128
    scale = 1.0 / (hd**0.5)
    b = 2
    shared_len = 16 if with_shared else 0
    rem_lens = [5, 13]
    s_c = max(rem_lens)
    c_dense = RollingKVCache(b, 64, n_kv, hd, sparse_pool=None)
    _, pool = _make_pool(max_phys_pages=512, page_size_bytes=4096, poison_u16=0x7FC0)
    c_sparse = RollingKVCache(b, 64, n_kv, hd, sparse_pool=pool)
    if with_shared:
        k_pre = (mx.random.normal((1, n_kv, shared_len, hd)) * 0.2).astype(mx.bfloat16)
        v_pre = (mx.random.normal((1, n_kv, shared_len, hd)) * 0.2).astype(mx.bfloat16)
        c_dense.attach_shared_prefix(k_pre, v_pre)
        c_sparse.attach_shared_prefix(k_pre, v_pre)
    try:
        k_b = (mx.random.normal((b, n_kv, s_c, hd)) * 0.2).astype(mx.bfloat16)
        v_b = (mx.random.normal((b, n_kv, s_c, hd)) * 0.2).astype(mx.bfloat16)
        q_b = (mx.random.normal((b, n_q, s_c, hd)) * 0.2).astype(mx.bfloat16)
        vl_arr = mx.array(rem_lens, dtype=mx.int32)
        c_dense.scatter_prefill_batch([0, 1], k_b, v_b, start_pos=shared_len, valid_lens_arr=vl_arr)
        assert c_sparse._sparse_slot is not None
        c_sparse._sparse_slot.ensure_mapped_batch_for_write([0, 1], [0, 0], rem_lens)
        c_sparse.scatter_prefill_batch(
            [0, 1], k_b, v_b, start_pos=shared_len, already_mapped=True, valid_lens_arr=vl_arr
        )
        od = c_dense.attend_prefill_batch([0, 1], q_b, shared_len + s_c, scale)
        os_ = c_sparse.attend_prefill_batch([0, 1], q_b, shared_len + s_c, scale)
        _assert_zero_nan_exact(
            os_[0, :, : rem_lens[0], :], od[0, :, : rem_lens[0], :], f"C3_shared{int(with_shared)}_r0"
        )
        _assert_zero_nan_exact(os_[1], od[1], f"C3_shared{int(with_shared)}_r1")
    finally:
        c_sparse.close()
        assert pool.allocated_phys_pages == 0
        pool.close()


# ---------------------------------------------------------------------------
# 5. Core `sparse_kv.py` Zero-Fill Semantics, Deferred Fence, Rollback, MSL, & Import Hygiene
# ---------------------------------------------------------------------------


def test_sparse_kv_float_vs_int_planes_inline_deferred_single_buffer_and_cow_flush_cpu() -> None:
    """Verify inline & deferred zero-fill on float planes (dual & single_buffer), zero-skip on
    int planes (`uint32`/`int8`/`uint8`), alias non-zeroing, and CoW mid-fence pending flush.
    """
    be, pool = _make_pool(max_phys_pages=128, page_size_bytes=4096, poison_u16=0x7FC0)
    try:
        # 1. Integer planes (`uint32`, `int8`, `uint8`) MUST NEVER invoke zero_pages.
        for dname, hd in (("uint32", 32), ("int8", 128), ("uint8", 128)):
            sb_int = SparseKvSlotBuffer(
                pool, b_slots=2, cap=32, n_kv=2, head_dim=hd, dtype_name=dname
            )
            try:
                sb_int.ensure_mapped_batch_for_write([0], [0], 4, deferred_fence=False)
                assert be.zero_calls == 0
                assert pool.zero_pages_calls == 0
                kp0 = sb_int._slot_k_pages[0][0]
                assert kp0 is not None
                raw_u16 = be._ctxs[pool._ctx]["phys_mem"][kp0].view(np.uint16)
                assert bool(np.all(raw_u16 == 0x7FC0))
            finally:
                sb_int.close()

        # 2. Float planes (`bfloat16`, `float16`), dual & single_buffer, inline & deferred.
        for dname, single_buf, def_fence in (
            ("bfloat16", False, False),
            ("float16", False, True),
            ("bfloat16", True, True),
            ("float16", True, False),
        ):
            sb_f = SparseKvSlotBuffer(
                pool,
                b_slots=2,
                cap=32,
                n_kv=2,
                head_dim=64,
                dtype_name=dname,
                single_buffer=single_buf,
            )
            try:
                calls_before = be.zero_calls
                sb_f.ensure_mapped_batch_for_write([0], [0], 4, deferred_fence=def_fence)
                if def_fence:
                    assert be.zero_calls == calls_before, "deferred_fence=True must queue until commit"
                    assert pool.has_uncommitted_fence is True
                    pool.commit_map_fence()
                assert be.zero_calls == calls_before + 1
                assert pool.has_uncommitted_fence is False
                kp0 = sb_f._slot_k_pages[0][0]
                assert kp0 is not None
                assert bool(np.all(be._ctxs[pool._ctx]["phys_mem"][kp0] == 0))
                if not single_buf:
                    vp0 = sb_f._slot_v_pages[0][0]
                    assert vp0 is not None
                    assert bool(np.all(be._ctxs[pool._ctx]["phys_mem"][vp0] == 0))

                # Write non-zero data into slot 0, then alias to slot 1: alias MUST NOT zero!
                k_val = mx.full((1, 2, 4, 64), 1.5, dtype=_MX_DTYPES[dname])
                v_val = None if single_buf else mx.full((1, 2, 4, 64), -2.0, dtype=_MX_DTYPES[dname])
                sb_f.scatter_prefill(
                    [0],
                    k_val,
                    v_val,
                    start_pos=0,
                    slot_ids_arr=mx.array([0], dtype=mx.int32),
                    already_mapped=True,
                )
                calls_pre_alias = be.zero_calls
                sb_f.alias_prefix_from_slot(0, 1, sb_f.toks_per_page)
                assert be.zero_calls == calls_pre_alias
                k_s1 = np.asarray(sb_f.k_buf[1, :4].astype(mx.float32))
                assert np.allclose(k_s1, 1.5), "alias_prefix_from_slot must preserve live slot 0 data"
            finally:
                sb_f.close()

        # 3. Deferred float zero-fill queued on Layer 0 followed by CoW on Layer 1 flushes cleanly!
        sb0 = SparseKvSlotBuffer(pool, b_slots=2, cap=32, n_kv=2, head_dim=64, dtype_name="bfloat16")
        sb1 = SparseKvSlotBuffer(pool, b_slots=2, cap=32, n_kv=2, head_dim=64, dtype_name="bfloat16")
        try:
            sb1.ensure_mapped_batch_for_write([0], [0], 4, deferred_fence=False)
            sb1.alias_prefix_from_slot(0, 1, sb1.toks_per_page)
            calls_before = be.zero_calls
            sb0.ensure_mapped_batch_for_write([0], [0], 4, deferred_fence=True)
            assert be.zero_calls == calls_before
            # Trigger CoW on sb1 slot 1 while sb0 has pending zero-fill.
            sb1.ensure_mapped_batch_for_write([1], [0], 4, deferred_fence=True)
            # CoW committed ev_map and must have flushed sb0's pending zero-fill!
            assert be.zero_calls == calls_before + 1
            kp_sb0 = sb0._slot_k_pages[0][0]
            assert kp_sb0 is not None
            assert bool(np.all(be._ctxs[pool._ctx]["phys_mem"][kp_sb0] == 0))
            assert pool.stats()["zero_pages_calls"] == be.zero_calls
            assert pool.stats()["pages_zeroed_total"] == be.zeroed_phys_pages
        finally:
            sb0.close()
            sb1.close()
        assert pool.allocated_phys_pages == 0
    finally:
        pool.close()


def test_sparse_kv_atomic_zero_leak_rollback_on_zero_pages_failure_cpu() -> None:
    """Injected `zero_pages` failure leaves 0 leaked pages across inline, LayerGroup, and QSA."""
    # 1. Inline ensure_mapped_batch_for_write failure on first zero_pages call.
    _, pool1 = _make_pool(max_phys_pages=64, page_size_bytes=4096, fail_zero_on_call=1)
    try:
        sb = SparseKvSlotBuffer(pool1, b_slots=2, cap=32, n_kv=2, head_dim=64, dtype_name="bfloat16")
        try:
            with pytest.raises(RuntimeError, match="injected zero_pages failure"):
                sb.ensure_mapped_batch_for_write([0], [0], 4, deferred_fence=False)
            assert pool1.allocated_phys_pages == 0
            assert sb.slot_mapped_pages(0) == (0, 0)
            assert pool1.has_uncommitted_fence is False
        finally:
            sb.close()
    finally:
        pool1.close()

    # 2. SparseKvLayerGroup failure inside commit_map_fence() rolls back ALL layers (0 leaked pages!).
    _, pool2 = _make_pool(max_phys_pages=64, page_size_bytes=4096, fail_zero_on_call=2)
    try:
        sb_a = SparseKvSlotBuffer(pool2, b_slots=2, cap=32, n_kv=2, head_dim=64, dtype_name="bfloat16")
        sb_b = SparseKvSlotBuffer(pool2, b_slots=2, cap=32, n_kv=2, head_dim=64, dtype_name="bfloat16")
        grp = SparseKvLayerGroup((sb_a, sb_b))
        try:
            with pytest.raises(RuntimeError, match="injected zero_pages failure"):
                grp.ensure_mapped_batch_for_write([0], [0], 4, deferred_fence=False)
            assert pool2.allocated_phys_pages == 0
            assert sb_a.slot_mapped_pages(0) == (0, 0)
            assert sb_b.slot_mapped_pages(0) == (0, 0)
            assert pool2.has_uncommitted_fence is False
        finally:
            sb_a.close()
            sb_b.close()
    finally:
        pool2.close()

    # 3. Multi-plane QSA (`ensure_qwen4_sparse_pages`) failure inside commit_map_fence() -> 0 leaks!
    _, pool3 = _make_pool(max_phys_pages=128, page_size_bytes=4096, fail_zero_on_call=2)
    try:
        c0 = BatchQSAKVCache(
            2, 256, 2, 128, 32, compress_ratio=4, dtype=mx.bfloat16, kv_mode="q4_quarot", sparse_pool=pool3
        )
        c1 = BatchQSAKVCache(
            2, 256, 2, 128, 32, compress_ratio=4, dtype=mx.bfloat16, kv_mode="q4_quarot", sparse_pool=pool3
        )
        try:
            with pytest.raises(RuntimeError, match="injected zero_pages failure"):
                ensure_qwen4_sparse_pages([c0, c1], [0], [0], 32)
            assert pool3.allocated_phys_pages == 0
            assert pool3.has_uncommitted_fence is False
        finally:
            c0.close()
            c1.close()
    finally:
        pool3.close()


def test_sparse_zero_pages_msl_zero_spill_and_python_s_zero_eager_imports_cpu() -> None:
    """Verify `skv_ext_zero_pages_u64` exists with 0 B spill AND `sparse_kv` imports MLX/numpy-free."""
    assert "kernel void skv_ext_zero_pages_u64(" in SPARSE_SCATTER_MSL_SOURCE
    if sys.platform == "darwin" and platform.machine() == "arm64":
        from fast_shared.spill_guard import compile_and_inspect_msl

        res = compile_and_inspect_msl(SPARSE_SCATTER_MSL_SOURCE, "skv_ext_zero_pages_u64")
        assert res.compile_ok is True, res.error
        assert res.spill_bytes == 0, f"skv_ext_zero_pages_u64 spilled {res.spill_bytes} B"
        assert res.tg_sram_bytes == 0
        assert res.const_device_violation is False

    # Verify `python -S` import of `fast_shared.sparse_kv` loads zero `mlx` and zero `numpy`.
    src_dir = str(Path(skv.__file__).resolve().parents[1])
    code = (
        f"import sys; sys.path.insert(0, {src_dir!r}); "
        "import fast_shared.sparse_kv as s; "
        "bad = [m for m in sys.modules if m == 'mlx' or m.startswith('mlx.') or m == 'numpy' or m.startswith('numpy.')]; "
        "assert not bad, f'Unexpected eager imports: {bad}'; "
        "print('OK')"
    )
    proc = subprocess.run([sys.executable, "-S", "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"python -S import check failed: {proc.stderr or proc.stdout}"
    assert proc.stdout.strip() == "OK"


# ---------------------------------------------------------------------------
# 6. Part B: `_combine_lse_log2` Math & Two-Cap `wired_limit_bytes` Hardening
# ---------------------------------------------------------------------------


def test_combine_lse_log2_fp32_bf16_and_extreme_values_cpu() -> None:
    """Direct regression for `qsa.py` `_combine_lse_log2` (replaces non-existent `mx.exp2`)."""
    a_np = np.array([10.0, 10.0, 1e6, -1e6, -1e38, 5.0, -1e38, -np.inf, 3.0, -np.inf], dtype=np.float32)
    b_np = np.array([10.0, 12.0, -1e6, 1e6, 5.0, -1e38, -1e38, 3.0, -np.inf, -np.inf], dtype=np.float32)
    expected = np.array(
        [
            11.0,
            12.0 + np.log2(1.0 + 2.0 ** (-2.0)),
            1e6,
            1e6,
            5.0,
            5.0,
            -1e38,
            3.0,
            3.0,
            -1e38,
        ],
        dtype=np.float32,
    )
    out_f32 = _combine_lse_log2(mx.array(a_np, dtype=mx.float32), mx.array(b_np, dtype=mx.float32))
    mx.eval(out_f32)
    got_f32 = np.asarray(out_f32)
    assert out_f32.dtype == mx.float32
    assert not np.any(np.isnan(got_f32))
    assert not np.any(np.isinf(got_f32))
    np.testing.assert_allclose(got_f32, expected, rtol=1e-5, atol=1e-5)

    # Also verify bfloat16 inputs promote cleanly to FP32 with zero NaN/Inf.
    a_bf = mx.array([2.5, -4.0, 0.0], dtype=mx.bfloat16)
    b_bf = mx.array([2.5, -2.0, 8.0], dtype=mx.bfloat16)
    out_bf = _combine_lse_log2(a_bf, b_bf)
    mx.eval(out_bf)
    got_bf = np.asarray(out_bf)
    exp_bf = np.log2(
        np.exp2(np.asarray(a_bf.astype(mx.float32))) + np.exp2(np.asarray(b_bf.astype(mx.float32)))
    )
    assert out_bf.dtype == mx.float32
    assert not np.any(np.isnan(got_bf))
    np.testing.assert_allclose(got_bf, exp_bf, rtol=1e-5, atol=1e-5)


def test_two_cap_wired_limit_and_fail_closed_model_runtime_bytes_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Two-Cap `wired_limit_bytes` + fail-closed `model_and_runtime_bytes` across
    `sparse_kv.py`, `qsa.py`, and `fast_qwen3/rolling.py`.
    """
    monkeypatch.delenv("FAST_WORKER_SAFE_WIRED_LIMIT_BYTES", raising=False)

    # 1. `recommended_sparse_kv_budget_bytes`: Two-Cap `wired_limit_bytes` < `uma_cap` clamps tightly.
    wired_6g = 6 << 30
    rec_wired = recommended_sparse_kv_budget_bytes(
        n_full_layers=8,
        b_slots=16,
        cap=16384,
        n_kv=4,
        head_dim=256,
        host_ram_bytes=24 << 30,
        model_and_runtime_bytes=4 << 30,
        wired_limit_bytes=wired_6g,
    )
    assert rec_wired % SPARSE_PAGE_SIZE_BYTES == 0
    assert rec_wired <= 2 << 30

    # Tight `wired_limit_bytes` raises `MemoryError("Insufficient UMA headroom")`.
    with pytest.raises(MemoryError, match="Insufficient UMA headroom"):
        recommended_sparse_kv_budget_bytes(
            n_full_layers=8,
            b_slots=16,
            cap=16384,
            n_kv=4,
            head_dim=256,
            host_ram_bytes=24 << 30,
            model_and_runtime_bytes=6 << 30,
            wired_limit_bytes=6 << 30,
        )

    # 2. Fail-closed `model_and_runtime_bytes=None` (NEVER silently coerces unknown footprint to 0!).
    uma_16_cap = 16 * 1_000_000_000 * 78 // 100
    rec_unknown_rt = recommended_sparse_kv_budget_bytes(
        n_full_layers=8,
        b_slots=16,
        cap=16384,
        n_kv=4,
        head_dim=256,
        host_ram_bytes=16 << 30,
    )
    rec_zero_rt = recommended_sparse_kv_budget_bytes(
        n_full_layers=8,
        b_slots=16,
        cap=16384,
        n_kv=4,
        head_dim=256,
        host_ram_bytes=16 << 30,
        model_and_runtime_bytes=0,
    )
    assert rec_unknown_rt <= uma_16_cap // 2
    assert rec_unknown_rt < rec_zero_rt

    # 3. Unknown host RAM + unknown wired limit FAILS CLOSED (never unbounded `full_virtual_bytes`).
    with pytest.raises(MemoryError, match="Insufficient UMA headroom"):
        recommended_sparse_kv_budget_bytes(
            n_full_layers=4,
            b_slots=4,
            cap=1024,
            n_kv=2,
            head_dim=128,
            host_ram_bytes=0,
            wired_limit_bytes=None,
        )
    # Unknown host RAM WITH explicit positive `wired_limit_bytes` succeeds bounded by wired limit.
    rec_wired_only = recommended_sparse_kv_budget_bytes(
        n_full_layers=8,
        b_slots=16,
        cap=16384,
        n_kv=4,
        head_dim=256,
        host_ram_bytes=0,
        model_and_runtime_bytes=2 << 30,
        wired_limit_bytes=4 << 30,
    )
    assert rec_wired_only <= 2 << 30

    # 4. Live-host path (`host_ram_bytes=None`) honors `FAST_WORKER_SAFE_WIRED_LIMIT_BYTES`.
    monkeypatch.setenv("FAST_WORKER_SAFE_WIRED_LIMIT_BYTES", str(3 << 30))
    rec_env = recommended_sparse_kv_budget_bytes(
        n_full_layers=8,
        b_slots=16,
        cap=16384,
        n_kv=4,
        head_dim=256,
        host_ram_bytes=None,
        model_and_runtime_bytes=2 << 30,
    )
    assert rec_env <= 1 << 30
    with pytest.raises(MemoryError, match="Insufficient UMA headroom"):
        recommended_sparse_kv_budget_bytes(
            n_full_layers=8,
            b_slots=16,
            cap=16384,
            n_kv=4,
            head_dim=256,
            host_ram_bytes=None,
            model_and_runtime_bytes=3 << 30,
        )
    monkeypatch.delenv("FAST_WORKER_SAFE_WIRED_LIMIT_BYTES", raising=False)

    # 5. Strict validation rejects non-positive / bool `wired_limit_bytes` and negative / bool `model_and_runtime_bytes`.
    for bad_w in (0, -1, True):
        with pytest.raises(ValueError, match="wired_limit_bytes"):
            recommended_sparse_kv_budget_bytes(
                n_full_layers=2,
                b_slots=2,
                cap=256,
                n_kv=2,
                head_dim=128,
                host_ram_bytes=16 << 30,
                wired_limit_bytes=bad_w,  # type: ignore[arg-type]
            )
    for bad_rt in (-1, True):
        with pytest.raises(ValueError, match="model_and_runtime_bytes"):
            recommended_sparse_kv_budget_bytes(
                n_full_layers=2,
                b_slots=2,
                cap=256,
                n_kv=2,
                head_dim=128,
                host_ram_bytes=16 << 30,
                model_and_runtime_bytes=bad_rt,  # type: ignore[arg-type]
            )

    # 6. `recommended_qwen4_sparse_kv_budget_bytes` honors Two-Cap `wired_limit_bytes` & fail-closed None reserve.
    q4_wired = recommended_qwen4_sparse_kv_budget_bytes(
        n_qsa_layers=10,
        b_slots=16,
        cap=16384,
        n_kv=4,
        head_dim=256,
        kv_mode="bf16",
        host_ram_bytes=48 << 30,
        model_and_runtime_bytes=4 << 30,
        wired_limit_bytes=5 << 30,
    )
    assert q4_wired <= 1 << 30
    with pytest.raises(MemoryError, match="Insufficient UMA headroom"):
        recommended_qwen4_sparse_kv_budget_bytes(
            n_qsa_layers=10,
            b_slots=16,
            cap=16384,
            n_kv=4,
            head_dim=256,
            kv_mode="q4_quarot",
            host_ram_bytes=48 << 30,
            model_and_runtime_bytes=5 << 30,
            wired_limit_bytes=5 << 30,
        )
    q4_unknown_rt = recommended_qwen4_sparse_kv_budget_bytes(
        n_qsa_layers=10,
        b_slots=16,
        cap=16384,
        n_kv=4,
        head_dim=256,
        kv_mode="bf16",
        host_ram_bytes=16 << 30,
    )
    assert q4_unknown_rt <= uma_16_cap // 2

    # 7. `fast_qwen3.rolling._estimate_qwen3_model_and_runtime_bytes` fails closed to `None` when
    # `model.parameters()` is missing, empty, or raises — NEVER coercing to `0` + 64 MiB!
    assert _estimate_qwen3_model_and_runtime_bytes(
        SimpleNamespace(layers=[]), b_slots=4, gdn_state_mode="fp32"
    ) is None
    assert _estimate_qwen3_model_and_runtime_bytes(
        SimpleNamespace(parameters=lambda: {}, layers=[]), b_slots=4, gdn_state_mode="fp32"
    ) is None

    def _boom() -> dict[str, Any]:
        raise RuntimeError("boom")

    assert _estimate_qwen3_model_and_runtime_bytes(
        SimpleNamespace(parameters=_boom, layers=[]), b_slots=4, gdn_state_mode="fp32"
    ) is None
    measured = _estimate_qwen3_model_and_runtime_bytes(
        SimpleNamespace(parameters=lambda: {"w": mx.zeros((1024, 1024), dtype=mx.bfloat16)}, layers=[]),
        b_slots=4,
        gdn_state_mode="fp32",
    )
    assert measured is not None and measured > (64 << 20)

    # Deduplicated `_cold_lm_head.wired_bytes` (e.g. `BitWovenQ8ColdLMHead`, 340-540 MiB) is counted ONCE.
    cold_stub = SimpleNamespace(wired_bytes=400 << 20)
    measured_cold = _estimate_qwen3_model_and_runtime_bytes(
        SimpleNamespace(
            parameters=lambda: {"w": mx.zeros((1024, 1024), dtype=mx.bfloat16)},
            layers=[],
            _cold_lm_head=cold_stub,
            lm_head=cold_stub,  # same object referenced twice -> must NOT double-count!
        ),
        b_slots=4,
        gdn_state_mode="fp32",
    )
    assert measured_cold is not None
    # Trunk (2 MiB) + 400 MiB cold head >= 256 MiB -> also upgrades runtime headroom 64 MiB -> 512 MiB!
    assert measured_cold == (2 << 20) + (400 << 20) + (512 << 20)

    # 8. `RollingHybridCache` forwards `wired_limit_bytes`, falls back to dense on `auto` `MemoryError`,
    # and strictly raises `MemoryError` when `use_placement_sparse=True`.
    captured_budgets: list[int] = []
    avail_caps = skv.SparseKvCapabilities(
        available=True,
        platform="darwin/arm64",
        supports_placement_sparse=True,
        same_as_default_device=True,
        page_size_bytes=SPARSE_PAGE_SIZE_BYTES,
        mlx_version="0.32.5",
        reason="ok",
    )
    fake_layer = SimpleNamespace(
        is_linear=False,
        self_attn=SimpleNamespace(num_kv_heads=4, head_dim=256),
    )
    fake_model = SimpleNamespace(
        cfg=SimpleNamespace(linear_key_head_dim=128, hidden_size=128),
        layers=[fake_layer] * 8,
        parameters=lambda: {},  # empty -> `_estimate_qwen3_model_and_runtime_bytes` returns None!
    )
    be_fake, _ = _make_pool(max_phys_pages=16, page_size_bytes=SPARSE_PAGE_SIZE_BYTES)

    class _SpyPool(SparseKvPagePool):
        def __init__(self, *, budget_bytes: int) -> None:
            captured_budgets.append(int(budget_bytes))
            super().__init__(
                max_phys_pages=max(1, int(budget_bytes) // SPARSE_PAGE_SIZE_BYTES),
                page_size_bytes=SPARSE_PAGE_SIZE_BYTES,
                backend=be_fake,
            )

    monkeypatch.setattr("fast_qwen3.rolling.probe_sparse_kv_capabilities", lambda: avail_caps)
    monkeypatch.setattr("fast_qwen3.rolling.SparseKvPagePool", _SpyPool)
    rc = RollingHybridCache(
        fake_model,  # type: ignore[arg-type]
        b_slots=16,
        cap=16384,
        use_placement_sparse=True,
        wired_limit_bytes=2 << 30,
    )
    try:
        # Empty `parameters()` -> fail-closed 50% reserve of 2 GiB wired cap -> <= 1 GiB!
        assert len(captured_budgets) == 1
        assert captured_budgets[0] <= 1 << 30
        assert rc.sparse_fallback_reason is None
    finally:
        rc.close()

    # Tight wired limit: `use_placement_sparse=True` raises `MemoryError`, while `"auto"` falls back cleanly to dense!
    heavy_model = SimpleNamespace(
        cfg=SimpleNamespace(linear_key_head_dim=128, hidden_size=128),
        layers=[fake_layer] * 8,
        parameters=lambda: {"w": mx.zeros((1024, 1024), dtype=mx.bfloat16)},
        _cold_lm_head=SimpleNamespace(wired_bytes=400 << 20),
    )
    with pytest.raises(MemoryError, match="Insufficient UMA headroom"):
        RollingHybridCache(
            heavy_model,  # type: ignore[arg-type]
            b_slots=2,
            cap=64,
            use_placement_sparse=True,
            wired_limit_bytes=256 << 20,
        )
    rc_auto = RollingHybridCache(
        heavy_model,  # type: ignore[arg-type]
        b_slots=2,
        cap=64,
        use_placement_sparse="auto",
        wired_limit_bytes=256 << 20,
    )
    try:
        assert rc_auto.sparse_pool is None
        assert rc_auto.sparse_fallback_reason is not None
        assert "Insufficient UMA headroom" in rc_auto.sparse_fallback_reason
    finally:
        rc_auto.close()


class _LazyDeferredZeroMockBackend(_UnifiedPhysicalPageZeroMockBackend):
    """Mock simulating Metal 4's async `q4` vs lazy MLX `SparseKvZeroPagesPrimitive` DAG.

    `zero_pages` does NOT zero `phys_mem` eagerly; it attaches a deferred thunk onto the
    returned MLX array(s) that runs ONLY when `flush_lazy_zeros` (hooked into `mx.async_eval` /
    `mx.eval`) executes, resolving `vb["v2p"][vp]` at eval time. If `q4` remapped `vp` to a
    shared physical page (`refcount > 1`) before `mx.async_eval` ran, this mock reproduces
    the exact silent aliased-page wipe (`7.0 -> 0.0` / `5.0 -> 0.0`) in pure CPU.
    """

    def __init__(self, *, page_size_bytes: int = 4096, poison_u16: int = 0x7FC0) -> None:
        super().__init__(page_size_bytes=page_size_bytes, poison_u16=poison_u16)
        # arr_id -> list of (ctx_ptr, buf_id, [vpages]) pending lazy zero ops
        self._lazy_ops: dict[int, list[tuple[int, int, list[int]]]] = {}
        self.timeline: list[tuple[Any, ...]] = []
        self.wiped_aliased_pages: list[tuple[int, int, int, int]] = []

    def _clone_fresh_arr(self, ctx_ptr: int, bid: int) -> mx.array:
        c = self._ctxs[ctx_ptr]
        vb = c["vbufs"][bid]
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
        self._arr_to_buf[new_id] = (ctx_ptr, bid)
        self._keep_arrays[new_id] = arr
        return arr

    def _attach_lazy_zero(self, buf: mx.array, vpages: Sequence[int]) -> mx.array:
        ctx_ptr, bid = self._arr_to_buf[id(buf)]
        vb = self._ctxs[ctx_ptr]["vbufs"][bid]
        dname = str(vb["dtype_name"])
        assert dname in ("bfloat16", "float16", "float32"), f"zero_pages on non-float {dname!r}"
        prev_ops = list(self._lazy_ops.get(id(buf), ()))
        v_list = [int(v) for v in vpages]
        out = self._clone_fresh_arr(ctx_ptr, bid)
        self._lazy_ops[id(out)] = prev_ops + [(ctx_ptr, bid, v_list)]
        self.timeline.append(("zero_attach", bid, tuple(v_list)))
        self.zeroed_dtypes.append(dname)
        return out

    def zero_pages(
        self,
        k_dst: mx.array,
        v_dst: mx.array | None,
        vpages: Sequence[int],
        page_size_bytes: int,
        *,
        single_buffer: bool = False,
    ) -> tuple[mx.array, mx.array | None]:
        self.zero_attempted_calls += 1
        assert int(page_size_bytes) == self._page_size_bytes
        if not vpages:
            return k_dst, None if single_buffer else v_dst
        k_out = self._attach_lazy_zero(k_dst, vpages)
        if single_buffer or v_dst is None:
            self.zero_calls += 1
            return k_out, None
        v_out = self._attach_lazy_zero(v_dst, vpages)
        self.zero_calls += 1
        return k_out, v_out

    def alias_fence(
        self, ctx_ptr: int, k_buf: mx.array, v_buf: mx.array | None = None
    ) -> tuple[mx.array, mx.array | None]:
        k_ops = list(self._lazy_ops.get(id(k_buf), ()))
        v_ops = [] if (v_buf is None or v_buf is k_buf) else list(self._lazy_ops.get(id(v_buf), ()))
        k_out, v_out = super().alias_fence(ctx_ptr, k_buf, v_buf)
        if k_ops:
            self._lazy_ops[id(k_out)] = k_ops
        if v_out is not None and v_out is not k_out and v_ops:
            self._lazy_ops[id(v_out)] = v_ops
        return k_out, v_out

    def begin_unmap_fence(self, ctx_ptr: int) -> None:
        self.timeline.append(("begin_unmap_fence",))

    def map_pages(
        self, ctx_ptr: int, buf_id: int, vp: Sequence[int], pp: Sequence[int], sync_mode: int
    ) -> None:
        self.timeline.append(("map", int(buf_id), tuple(int(v) for v in vp), tuple(int(p) for p in pp)))
        super().map_pages(ctx_ptr, buf_id, vp, pp, sync_mode)

    def unmap_pages(
        self, ctx_ptr: int, buf_id: int, vp: Sequence[int], sync_mode: int
    ) -> None:
        self.timeline.append(("unmap", int(buf_id), tuple(int(v) for v in vp)))
        super().unmap_pages(ctx_ptr, buf_id, vp, sync_mode)

    def flush_lazy_zeros(self, arrays: Sequence[Any]) -> None:
        rcs = self._pool_ref._refcounts if self._pool_ref is not None else None
        for arr in arrays:
            ops = self._lazy_ops.pop(id(arr), None)
            if not ops:
                continue
            for ctx_ptr, bid, vpages in ops:
                c = self._ctxs[ctx_ptr]
                vb = c["vbufs"].get(bid)
                if vb is None:
                    raise RuntimeError(f"Lazy zero_pages executed after virtual buffer {bid} released")
                for vp in vpages:
                    if vp not in vb["v2p"]:
                        raise RuntimeError(f"Lazy zero_pages executed on unmapped vpage {vp} of buf {bid}")
                    pp = vb["v2p"][vp]
                    self.timeline.append(("zero_exec", bid, vp, pp))
                    if rcs is not None and rcs[pp] > 1:
                        self.wiped_aliased_pages.append((bid, vp, pp, int(rcs[pp])))
                    c["phys_mem"][pp].fill(0)
                    self.zeroed_phys_pages += 1

    def read_slot_k_f32(self, sb: SparseKvSlotBuffer, slot_id: int) -> np.ndarray:
        c = self._ctxs[self._pool_ref._ctx]  # type: ignore[union-attr]
        vb = c["vbufs"][int(sb._k_buf_id)]
        n_pages = vb["n_pages"]
        raw = np.zeros((n_pages, self._page_size_bytes), dtype=np.uint8)
        for vp, pp in vb["v2p"].items():
            raw[vp] = c["phys_mem"][pp]
        shape = vb["shape"]
        dtype_name = vb["dtype_name"]
        elem_size = np.dtype(_NP_RAW_DTYPES[dtype_name]).itemsize
        n_bytes = int(np.prod(shape)) * elem_size
        arr = _raw_u8_to_arr(raw.reshape(-1)[:n_bytes], shape, dtype_name)
        return np.asarray(arr[slot_id, : sb.toks_per_page].astype(mx.float32))


def test_fs_h2sd_blocker1_lazy_zero_oom_rollback_and_inline_alias_safety(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """BLOCKER 1 regression: lazy `zero_pages` must NEVER outlive OOM rollback or eager unmap/alias."""
    be = _LazyDeferredZeroMockBackend(page_size_bytes=4096, poison_u16=0x7FC0)
    orig_async_eval = mx.async_eval
    orig_eval = mx.eval

    def _hook_async_eval(*args: Any, **kwargs: Any) -> Any:
        be.flush_lazy_zeros(args)
        return orig_async_eval(*args, **kwargs)

    def _hook_eval(*args: Any, **kwargs: Any) -> Any:
        be.flush_lazy_zeros(args)
        return orig_eval(*args, **kwargs)

    monkeypatch.setattr(mx, "async_eval", _hook_async_eval)
    monkeypatch.setattr(mx, "eval", _hook_eval)

    # Path #1 (OOM rollback -> alias): 2 layers on tight 6-page pool.
    # Slot 1 uses 4 pages (2 per layer), leaving 2 pages -> Layer 0 Slot 0 maps deferred,
    # Layer 1 Slot 0 OOMs -> rollback MUST prune pending zeros BEFORE `commit_map_fence()`,
    # then aliasing Slot 1 (7.0) onto Slot 0 MUST preserve 7.0 after `mx.eval`.
    with SparseKvPagePool(max_phys_pages=6, page_size_bytes=4096, backend=be) as pool:
        be._pool_ref = pool
        sb0 = SparseKvSlotBuffer(pool, b_slots=2, cap=64, n_kv=2, head_dim=32, dtype_name="bfloat16")
        sb1 = SparseKvSlotBuffer(pool, b_slots=2, cap=64, n_kv=2, head_dim=32, dtype_name="bfloat16")
        try:
            group = SparseKvLayerGroup([sb0, sb1])
            tpp = sb0.toks_per_page
            # Populate Slot 1 across both layers with 7.0.
            group.ensure_mapped_batch_for_write([1], [0], tpp, deferred_fence=False)
            mx.eval(sb0.k_buf, sb0.v_buf, sb1.k_buf, sb1.v_buf)
            fill7 = mx.full((1, 2, tpp, 32), 7.0, dtype=mx.bfloat16)
            for sb in (sb0, sb1):
                sb.scatter_prefill([1], fill7, fill7, start_pos=0, slot_ids_arr=mx.array([1], dtype=mx.int32), already_mapped=True)
            assert np.allclose(be.read_slot_k_f32(sb0, 1), 7.0)
            calls_before_oom = be.zero_calls
            assert pool.free_phys_pages == 2

            # Trigger OOM on Layer 1 after Layer 0 mapped Slot 0 deferred.
            with pytest.raises(MemoryError):
                group.ensure_mapped_batch_for_write([0], [0], tpp, deferred_fence=False)
            # Pending zeros for rolled-back Layer 0 Slot 0 were pruned BEFORE commit_map_fence!
            assert be.zero_calls == calls_before_oom
            assert not pool.has_uncommitted_fence
            assert pool.free_phys_pages == 2
            assert sb0.slot_mapped_pages(0) == (0, 0)

            # Now alias Slot 1's live page (7.0, refcount -> 2) onto Slot 0 vp0 and evaluate!
            sb0.alias_prefix_from_slot(1, 0, tpp, deferred_fence=False)
            mx.eval(sb0.k_buf, sb0.v_buf)
            assert be.wiped_aliased_pages == []
            assert np.allclose(be.read_slot_k_f32(sb0, 1), 7.0)
            assert np.allclose(be.read_slot_k_f32(sb0, 0), 7.0)
        finally:
            sb1.close()
            sb0.close()

    # Path #2 (inline `ensure_mapped` -> alias WITHOUT prior `mx.eval`, both deferred=False & True):
    with SparseKvPagePool(max_phys_pages=16, page_size_bytes=4096, backend=be) as pool:
        be._pool_ref = pool
        sb = SparseKvSlotBuffer(pool, b_slots=2, cap=64, n_kv=2, head_dim=32, dtype_name="bfloat16")
        try:
            tpp = sb.toks_per_page
            sb.ensure_mapped_for_write(1, 0, tpp, deferred_fence=False)
            mx.eval(sb.k_buf, sb.v_buf)
            fill5 = mx.full((1, 2, tpp, 32), 5.0, dtype=mx.bfloat16)
            sb.scatter_prefill([1], fill5, fill5, start_pos=0, slot_ids_arr=mx.array([1], dtype=mx.int32), already_mapped=True)
            assert np.allclose(be.read_slot_k_f32(sb, 1), 5.0)

            for alias_deferred in (False, True):
                be.timeline.clear()
                be.wiped_aliased_pages.clear()
                # Reset slot 0 cleanly first on second iteration so slot 0 gets a fresh private page.
                if any(sb.slot_mapped_pages(0)):
                    sb.reset_slots([0], deferred_fence=False, force_unmap=True)
                    be.timeline.clear()
                sb.ensure_mapped_for_write(0, 0, tpp, deferred_fence=False)
                assert sb._has_unscheduled_zero is True
                # Immediately alias Slot 1 (5.0) onto Slot 0 WITHOUT calling `mx.eval` first!
                sb.alias_prefix_from_slot(1, 0, tpp, deferred_fence=alias_deferred)
                if alias_deferred:
                    pool.commit_map_fence()
                assert sb._has_unscheduled_zero is False
                # Verify lazy zero executed BEFORE `begin_unmap_fence` and BEFORE `map` of aliased page!
                exec_idx = next(i for i, e in enumerate(be.timeline) if e[0] == "zero_exec")
                fence_idx = next(i for i, e in enumerate(be.timeline) if e[0] == "begin_unmap_fence")
                assert exec_idx < fence_idx, f"zero_exec ({exec_idx}) must precede begin_unmap_fence ({fence_idx})"
                # Subsequent `mx.eval` must NOT wipe Slot 1's aliased page!
                mx.eval(sb.k_buf, sb.v_buf)
                assert be.wiped_aliased_pages == []
                assert np.allclose(be.read_slot_k_f32(sb, 1), 5.0)
                assert np.allclose(be.read_slot_k_f32(sb, 0), 5.0)

            # Same-thread `close()` with `_has_unscheduled_zero=True` also schedules zero before unmap.
            sb.reset_slots([0], deferred_fence=False, force_unmap=True)
            be.timeline.clear()
            sb.ensure_mapped_for_write(0, 0, tpp, deferred_fence=False)
            assert sb._has_unscheduled_zero is True
            sb.close()
            exec_idx = next(i for i, e in enumerate(be.timeline) if e[0] == "zero_exec")
            unmap_idx = next(i for i, e in enumerate(be.timeline) if e[0] == "unmap")
            assert exec_idx < unmap_idx
            assert pool.allocated_phys_pages == 0
        finally:
            sb.close()


def test_fs_h2sd_blocker2_deferred_map_then_alias_prunes_pending_zero() -> None:
    """BLOCKER 2 regression: `map_pages` overwriting a pending-zero vpage must prune it before flush."""
    be, pool = _make_pool(max_phys_pages=16, page_size_bytes=4096, poison_u16=0x7FC0)
    with pool:
        sb = SparseKvSlotBuffer(pool, b_slots=2, cap=64, n_kv=2, head_dim=32, dtype_name="bfloat16")
        try:
            tpp = sb.toks_per_page
            sb.ensure_mapped_for_write(1, 0, tpp, deferred_fence=False)
            fill6 = mx.full((1, 2, tpp, 32), 6.0, dtype=mx.bfloat16)
            sb.scatter_prefill([1], fill6, fill6, start_pos=0, slot_ids_arr=mx.array([1], dtype=mx.int32), already_mapped=True)
            calls_after_s1 = be.zero_calls

            # Deferred map on Slot 0 queues (sb, [vp0]) in `_pending_zero_pages`.
            sb.ensure_mapped_for_write(0, 0, tpp, deferred_fence=True)
            assert pool._pending_zero_pages
            assert be.zero_calls == calls_after_s1

            # Alias Slot 1 (6.0) onto Slot 0 BEFORE `commit_map_fence()` -> must prune vp0, NOT zero P_shared!
            sb.alias_prefix_from_slot(1, 0, tpp, deferred_fence=False)
            assert not pool._pending_zero_pages
            assert be.zero_calls == calls_after_s1
            assert np.allclose(np.asarray(sb.k_buf[1, :tpp].astype(mx.float32)), 6.0)
            assert np.allclose(np.asarray(sb.k_buf[0, :tpp].astype(mx.float32)), 6.0)
        finally:
            sb.close()


def test_fs_h2sd_blocker3_deferred_map_then_deferred_reset_then_reclaim() -> None:
    """BLOCKER 3 regression: `_reclaim_deferred_from_buffers_locked` must prune pending zeros before unmap."""
    be, pool = _make_pool(
        max_phys_pages=16, page_size_bytes=4096, poison_u16=0x7FC0, deferred_unmap_low_watermark=0
    )
    with pool:
        sb = SparseKvSlotBuffer(pool, b_slots=2, cap=64, n_kv=2, head_dim=32, dtype_name="bfloat16")
        sb_other = SparseKvSlotBuffer(pool, b_slots=1, cap=64, n_kv=2, head_dim=32, dtype_name="bfloat16")
        try:
            tpp = sb.toks_per_page
            sb.ensure_mapped_for_write(0, 0, tpp, deferred_fence=True)
            sb_other.ensure_mapped_for_write(0, 0, tpp, deferred_fence=True)
            assert len(pool._pending_zero_pages) == 2

            # Deferred reset marks sb's page deferred without unmapping it.
            sb.reset_slots([0], deferred_fence=True, force_unmap=False)
            assert pool.deferred_phys_pages == 2
            # Reclaim deferred pages inline: must prune sb's unmapped vpage (no RuntimeError!)
            # and still cleanly flush sb_other's still-mapped pending zero!
            freed = pool.reclaim_deferred_pages(deferred_fence=False)
            assert freed == 2
            assert sb.slot_mapped_pages(0) == (0, 0)
            assert not pool._pending_zero_pages
            assert be.zero_calls == 1
            assert np.all(np.asarray(sb_other.k_buf[0, :tpp].astype(mx.float32)) == 0.0)
        finally:
            sb_other.close()
            sb.close()
        assert pool.allocated_phys_pages == 0

    # Even if flushing an unrelated buffer's pending zero fails during reclaim, reclaimed pages are NOT leaked!
    be_err, pool_err = _make_pool(
        max_phys_pages=16,
        page_size_bytes=4096,
        poison_u16=0x7FC0,
        deferred_unmap_low_watermark=0,
        fail_zero_on_call=1,
    )
    with pool_err:
        sb = SparseKvSlotBuffer(pool_err, b_slots=1, cap=64, n_kv=2, head_dim=32, dtype_name="bfloat16")
        sb_other = SparseKvSlotBuffer(pool_err, b_slots=1, cap=64, n_kv=2, head_dim=32, dtype_name="bfloat16")
        try:
            tpp = sb.toks_per_page
            sb.ensure_mapped_for_write(0, 0, tpp, deferred_fence=True)
            sb_other.ensure_mapped_for_write(0, 0, tpp, deferred_fence=True)
            sb.reset_slots([0], deferred_fence=True, force_unmap=False)
            with pytest.raises(RuntimeError, match="injected zero_pages failure"):
                pool_err.reclaim_deferred_pages(deferred_fence=False)
            # sb's 2 pages were released (only sb_other's 2 pages remain allocated), and sb_other's zero is preserved!
            assert pool_err.allocated_phys_pages == 2
            assert pool_err.has_uncommitted_fence is True
            pool_err.commit_map_fence()
            assert pool_err.has_uncommitted_fence is False
            assert np.all(np.asarray(sb_other.k_buf[0, :tpp].astype(mx.float32)) == 0.0)
        finally:
            sb_other.close()
            sb.close()
        assert pool_err.allocated_phys_pages == 0


def test_fs_h2sd_warning4_mid_flush_failure_preserves_remaining_pending_zeros() -> None:
    """WARNING 4 regression: mid-loop failure in `_flush_pending_zero_pages_locked` preserves `sb_{idx..N}`."""
    for fail_on in (1, 2):
        be, pool = _make_pool(
            max_phys_pages=16, page_size_bytes=4096, poison_u16=0x7FC0, fail_zero_on_call=fail_on
        )
        with pool:
            sb0 = SparseKvSlotBuffer(pool, b_slots=1, cap=64, n_kv=2, head_dim=32, dtype_name="bfloat16")
            sb1 = SparseKvSlotBuffer(pool, b_slots=1, cap=64, n_kv=2, head_dim=32, dtype_name="bfloat16")
            try:
                tpp = sb0.toks_per_page
                sb0.ensure_mapped_for_write(0, 0, tpp, deferred_fence=True)
                sb1.ensure_mapped_for_write(0, 0, tpp, deferred_fence=True)
                with pytest.raises(RuntimeError, match="injected zero_pages failure"):
                    pool.commit_map_fence()
                assert pool.has_uncommitted_fence is True
                expected_rem = 2 if fail_on == 1 else 1
                assert len(pool._pending_zero_pages) == expected_rem
                if fail_on == 2:
                    assert pool._pending_zero_pages[0][0] is sb1
                    assert np.all(np.asarray(sb0.k_buf[0, :tpp].astype(mx.float32)) == 0.0)
                # Retrying `commit_map_fence()` flushes all preserved remaining entries cleanly!
                pool.commit_map_fence()
                assert pool.has_uncommitted_fence is False
                assert not pool._pending_zero_pages
                assert np.all(np.asarray(sb0.k_buf[0, :tpp].astype(mx.float32)) == 0.0)
                assert np.all(np.asarray(sb1.k_buf[0, :tpp].astype(mx.float32)) == 0.0)
            finally:
                sb1.close()
                sb0.close()


def test_fs_h2sd_warning5_cold_lm_head_dedup_and_np_int_wired_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """WARNING 5 regression: non-Module & partial-overlap `_cold_lm_head` dedup + `np.integer` wired limit."""
    shared_w = mx.zeros((1024, 1024), dtype=mx.bfloat16)  # 2 MiB

    # 1. Non-nn.Module cold head with cyclic container and FULL overlap with `model.parameters()`.
    cyclic_list: list[Any] = [shared_w]
    cyclic_list.append(cyclic_list)
    cold_full = SimpleNamespace(wired_bytes=2 << 20, weights=cyclic_list)
    est_full = _estimate_qwen3_model_and_runtime_bytes(
        SimpleNamespace(parameters=lambda: {"w": shared_w}, layers=[], _cold_lm_head=cold_full),
        b_slots=4,
        gdn_state_mode="fp32",
    )
    assert est_full == (2 << 20) + (64 << 20)  # 0 extra added for already-counted 2 MiB

    # 2. Partial overlap: `wired_bytes = 10 MiB`, shared tensor = `2 MiB` -> adds exact `8 MiB`!
    cold_partial = SimpleNamespace(wired_bytes=10 << 20, shared_ref={"k": shared_w})
    est_partial = _estimate_qwen3_model_and_runtime_bytes(
        SimpleNamespace(parameters=lambda: {"w": shared_w}, layers=[], _cold_lm_head=cold_partial),
        b_slots=4,
        gdn_state_mode="fp32",
    )
    assert est_partial == (2 << 20) + (8 << 20) + (64 << 20)

    # 3. `RollingHybridCache` honors `np.int64` wired limit attribute and ignores `np.bool_(True)`.
    avail_caps = skv.SparseKvCapabilities(
        available=True,
        platform="darwin/arm64",
        supports_placement_sparse=True,
        same_as_default_device=True,
        page_size_bytes=SPARSE_PAGE_SIZE_BYTES,
        mlx_version="0.32.5",
        reason="ok",
    )
    fake_layer = SimpleNamespace(
        is_linear=False,
        self_attn=SimpleNamespace(num_kv_heads=4, head_dim=256),
    )
    be_fake, _ = _make_pool(max_phys_pages=16, page_size_bytes=SPARSE_PAGE_SIZE_BYTES)
    captured_budgets: list[int] = []

    class _SpyPool(SparseKvPagePool):
        def __init__(self, *, budget_bytes: int) -> None:
            captured_budgets.append(int(budget_bytes))
            super().__init__(
                max_phys_pages=max(1, int(budget_bytes) // SPARSE_PAGE_SIZE_BYTES),
                page_size_bytes=SPARSE_PAGE_SIZE_BYTES,
                backend=be_fake,
            )

    monkeypatch.setattr("fast_qwen3.rolling.probe_sparse_kv_capabilities", lambda: avail_caps)
    monkeypatch.setattr("fast_qwen3.rolling.SparseKvPagePool", _SpyPool)

    model_np_int = SimpleNamespace(
        cfg=SimpleNamespace(linear_key_head_dim=128, hidden_size=128),
        layers=[fake_layer] * 8,
        parameters=lambda: {},
        effective_wired_limit_bytes=np.int64(2 << 30),
    )
    rc1 = RollingHybridCache(model_np_int, b_slots=16, cap=16384, use_placement_sparse=True)  # type: ignore[arg-type]
    try:
        assert len(captured_budgets) == 1 and captured_budgets[0] <= (1 << 30)
    finally:
        rc1.close()

    # `np.bool_(True)` MUST be rejected (not coerced to 1 byte triggering bogus MemoryError!).
    model_np_bool = SimpleNamespace(
        cfg=SimpleNamespace(linear_key_head_dim=128, hidden_size=128),
        layers=[fake_layer] * 8,
        parameters=lambda: {},
        effective_wired_limit_bytes=np.bool_(True),
        wired_limit_bytes=np.int64(2 << 30),
    )
    rc2 = RollingHybridCache(model_np_bool, b_slots=16, cap=16384, use_placement_sparse=True)  # type: ignore[arg-type]
    try:
        assert len(captured_budgets) == 2 and captured_budgets[1] <= (1 << 30)
    finally:
        rc2.close()


def test_fs_h2sd_warning6_combine_lse_log2_pos_inf() -> None:
    """WARNING 6 regression: `_combine_lse_log2(+inf, +inf)` must return `+inf`, NOT `NaN`."""
    pos_inf = mx.array([float("inf")], dtype=mx.float32)
    neg_inf = mx.array([float("-inf")], dtype=mx.float32)
    five = mx.array([5.0], dtype=mx.float32)

    out_pp = _combine_lse_log2(pos_inf, pos_inf)
    out_pf = _combine_lse_log2(pos_inf, five)
    out_fp = _combine_lse_log2(five, pos_inf)
    out_pn = _combine_lse_log2(pos_inf, neg_inf)
    out_nn = _combine_lse_log2(neg_inf, neg_inf)
    mx.eval(out_pp, out_pf, out_fp, out_pn, out_nn)

    for label, arr in (("pp", out_pp), ("pf", out_pf), ("fp", out_fp), ("pn", out_pn)):
        v = float(np.asarray(arr)[0])
        assert not np.isnan(v) and np.isposinf(v), f"{label}: expected +inf, got {v}"
    assert float(np.asarray(out_nn)[0]) == pytest.approx(-1e38)


def test_fs_h2sd_nit73_single_group_qsa_cow_syncs_sparse_banks() -> None:
    """NIT 7.3 regression: single-group `ensure_qwen4_sparse_pages` syncs sparse banks on CoW."""
    be, pool = _make_pool(max_phys_pages=64, page_size_bytes=4096, poison_u16=0x7FC0)
    with pool:
        cache = BatchQSAKVCache(
            b_slots=2,
            cap=128,
            n_kv_heads=2,
            head_dim=64,
            index_head_dim=16,
            compress_ratio=4,
            dtype=mx.bfloat16,
            kv_mode="bf16",
            sparse_pool=pool,
        )
        try:
            assert cache._sparse is not None and len(cache._sparse.planes) == 1
            plane = cache._sparse.planes[0]
            tpp = plane.toks_per_page
            # Map Slot 0 and alias Slot 0 -> Slot 1 (shared pages, refcount=2).
            ensure_qwen4_sparse_pages([cache], [0], [0], tpp)
            plane.alias_prefix_from_slot(0, 1, tpp)
            # Clear cached refs so we directly observe `_sync_sparse_banks()` running on CoW (`total_new == 0`)!
            cache.k_buf = None
            cache.v_buf = None
            cow_before = pool.cow_copies_total
            n_new = ensure_qwen4_sparse_pages([cache], [1], [0], 1)
            assert n_new == 0
            assert pool.cow_copies_total > cow_before
            assert cache.k_buf is plane.k_buf
            assert cache.v_buf is plane.v_buf
        finally:
            cache.close()
