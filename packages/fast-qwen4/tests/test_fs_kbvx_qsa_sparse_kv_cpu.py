"""Pure-CPU unit, parity, atomicity, and lifecycle tests for Qwen4 QSA placement-sparse KV (`fs-kbvx`).

Runs under `FAST_SILICON_CPU_ONLY=1` with `mx.set_default_device(mx.cpu)` and a physical-page-accurate
`_MlxPhysicalPageMockBackend` that enforces mapped-page writes, true shared physical-page aliasing,
CoW cloning, unmap fault hygiene, and new-array returns on scatter/alias fences.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

os.environ.setdefault("FAST_SILICON_CPU_ONLY", "1")

import mlx.core as mx
import numpy as np
import pytest

import fast_shared.sparse_kv as skv
from fast_shared.prefix_disk import PrefixDiskStore
from fast_shared.prefix_tree import PrefixTree
from fast_shared.rolling_server import (
    PreparedStreamRequest,
    Qwen4RollingSlotBackend,
    build_rolling_slot_backend,
)
from fast_shared.sparse_kv import (
    DEFAULT_SLAB_PAGES,
    SPARSE_PAGE_SIZE_BYTES,
    SparseKvCapabilities,
    SparseKvPagePool,
    SparsePrefixPagesChunk,
)
from fast_qwen4 import (
    FastQwen4Engine,
    FastQwen4RollingEngine,
    Qwen4Config,
    Qwen4LanguageModel,
    Qwen4Tokenizer,
)
from fast_qwen4.chat import THINK_C, THINK_O
from fast_qwen4.qsa import (
    BatchQSAKVCache,
    QSAKVCache,
    Qwen4QSAIndexer,
    Qwen4SparseAttention,
    close_qwen4_sparse_cache,
    collect_qwen4_sparse_kv_stats,
    ensure_qwen4_sparse_pages,
    iter_qwen4_sparse_caches,
    recommended_qwen4_sparse_kv_budget_bytes,
    reset_qwen4_sparse_slots,
    scoped_qsa_sparse_pool,
)

from test_fast_qwen4_tokenizer_cpu import toy_dir  # noqa: F401


@pytest.fixture(autouse=True)
def _cpu_device():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    skv.reset_sparse_kv_probe_cache()
    mx.random.seed(41)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(previous)
        skv.reset_sparse_kv_probe_cache()


_MX_DTYPES = {
    "bfloat16": mx.bfloat16,
    "float16": mx.float16,
    "uint32": mx.uint32,
    "int8": mx.int8,
    "uint8": mx.uint8,
}
_NP_RAW_DTYPES = {
    "bfloat16": np.uint16,
    "float16": np.uint16,
    "uint32": np.uint32,
    "int8": np.int8,
    "uint8": np.uint8,
}


def _arr_to_raw_bytes(arr: mx.array, dtype_name: str) -> bytes:
    if dtype_name == "bfloat16":
        u16 = np.asarray(arr.view(mx.uint16))
        return np.ascontiguousarray(u16).tobytes()
    if dtype_name == "float16":
        u16 = np.asarray(arr.view(mx.uint16))
        return np.ascontiguousarray(u16).tobytes()
    return np.ascontiguousarray(np.asarray(arr)).tobytes()


def _raw_bytes_to_arr(raw: bytes, shape: tuple[int, ...], dtype_name: str) -> mx.array:
    np_dt = _NP_RAW_DTYPES[dtype_name]
    arr_np = np.frombuffer(raw, dtype=np_dt).reshape(shape).copy()
    if dtype_name == "bfloat16":
        return mx.array(arr_np, dtype=mx.uint16).view(mx.bfloat16)
    if dtype_name == "float16":
        return mx.array(arr_np, dtype=mx.uint16).view(mx.float16)
    return mx.array(arr_np, dtype=_MX_DTYPES[dtype_name])


class _MlxPhysicalPageMockBackend:
    """Physical-page-accurate CPU mock of `_fast_sparse_kv_ext` for `BatchQSAKVCache` tests.

    Simulates real physical pages (`phys_mem[phys_page]`), page-table indirection (`v2p`),
    strict unmapped-write checks, true aliasing (shared physical pages reflect writes to all
    aliases until CoW), and fresh `mx.array` outputs on scatter/alias_fence so missing bank
    syncs fail immediately.
    """

    def __init__(self, *, page_size_bytes: int = 4096) -> None:
        self._page_size_bytes = int(page_size_bytes)
        self._next_ctx = 1
        self._ctxs: dict[int, dict[str, Any]] = {}
        self._arr_to_buf: dict[int, tuple[int, int]] = {}
        self._keep_arrays: dict[int, mx.array] = {}
        self.begin_unmap_fences = 0
        self.commit_map_fences = 0
        self.map_calls = 0
        self.unmap_calls = 0
        self.alias_fences = 0
        self.cow_copies = 0
        self.scatter_prefill_calls = 0
        self.scatter_decode_calls = 0
        self.fail_map_call: int | None = None

    def create_ctx(self, max_phys_pages: int, slab_pages: int = DEFAULT_SLAB_PAGES) -> int:
        cid = self._next_ctx
        self._next_ctx += 1
        sp = max(1, min(int(slab_pages), max(1, int(max_phys_pages))))
        self._ctxs[cid] = {
            "max_phys_pages": int(max_phys_pages),
            "slab_pages": sp,
            "allocated_slabs": set(),
            "phys_mem": np.zeros(
                (max(1, int(max_phys_pages)), self._page_size_bytes), dtype=np.uint8
            ),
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
        return bid, 0, 0x200000 + bid * 0x1000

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
        n_bytes = int(np.prod(shape)) * np.dtype(_NP_RAW_DTYPES[dtype_name]).itemsize
        arr = _raw_bytes_to_arr(raw.reshape(-1)[:n_bytes].tobytes(), shape, dtype_name)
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
        self,
        ctx_ptr: int,
        buf_id: int,
        vp: Sequence[int],
        pp: Sequence[int],
        sync_mode: int,
    ) -> None:
        self.map_calls += 1
        if self.fail_map_call is not None and self.map_calls == self.fail_map_call:
            raise RuntimeError(f"Injected map_pages failure #{self.map_calls}")
        c = self._ctxs[ctx_ptr]
        vb = c["vbufs"][int(buf_id)]
        sp = c["slab_pages"]
        for v, p in zip(vp, pp):
            vi, pi = int(v), int(p)
            assert 0 <= vi < vb["n_pages"]
            assert 0 <= pi < c["max_phys_pages"]
            c["allocated_slabs"].add(pi // sp)
            vb["v2p"][vi] = pi
        if sync_mode != 2:
            self.commit_map_fences += 1

    def commit_map_fence(self, ctx_ptr: int) -> None:
        self.commit_map_fences += 1

    def begin_unmap_fence(self, ctx_ptr: int) -> None:
        self.begin_unmap_fences += 1

    def unmap_pages(
        self, ctx_ptr: int, buf_id: int, vp: Sequence[int], sync_mode: int
    ) -> None:
        self.unmap_calls += 1
        if sync_mode == 0:
            self.begin_unmap_fences += 1
        vb = self._ctxs[ctx_ptr]["vbufs"][int(buf_id)]
        for v in vp:
            vb["v2p"].pop(int(v), None)
        if sync_mode != 2:
            self.commit_map_fences += 1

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
            self.cow_copies += 1

    def wrap_sparse_buffer(
        self, ctx_ptr: int, buf_id: int, shape: Sequence[int], dtype_name: str
    ) -> mx.array:
        vb = self._ctxs[ctx_ptr]["vbufs"][int(buf_id)]
        vb["shape"] = tuple(int(d) for d in shape)
        vb["dtype_name"] = str(dtype_name)
        return self._materialize_vbuf(ctx_ptr, int(buf_id))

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
        assert not dst_is_bhtd, "QSA tests use b_t_h_d destination layout"
        ctx_ptr, buf_id = self._arr_to_buf[id(dst_arr)]
        c = self._ctxs[ctx_ptr]
        vb = c["vbufs"][buf_id]
        shape = vb["shape"]
        dtype_name = vb["dtype_name"]
        b_slots, cap_aligned, n_kv, d_plane = shape
        itemsize = np.dtype(_NP_RAW_DTYPES[dtype_name]).itemsize
        tok_bytes = n_kv * d_plane * itemsize
        assert self._page_size_bytes % tok_bytes == 0
        tpp = self._page_size_bytes // tok_bytes
        pages_per_slot = cap_aligned // tpp

        src_bthd = src_arr if src_is_bthd else src_arr.transpose(0, 2, 1, 3)
        s_len = int(src_bthd.shape[1])
        src_bytes = np.frombuffer(
            _arr_to_raw_bytes(src_bthd, dtype_name), dtype=np.uint8
        ).reshape(int(src_bthd.shape[0]), s_len, tok_bytes)

        for r, (sid, p0) in enumerate(zip(slot_ids, pos_ids)):
            vi = s_len if valid_lens is None else int(valid_lens[r])
            assert 0 <= sid < b_slots
            for t in range(vi):
                pos = int(p0) + t
                assert 0 <= pos < cap_aligned
                lp, off_in_page = divmod(pos, tpp)
                vp = sid * pages_per_slot + lp
                assert vp in vb["v2p"], (
                    f"Sparse write fault: buf={buf_id} slot={sid} pos={pos} vpage={vp} is UNMAPPED!"
                )
                pp = vb["v2p"][vp]
                b0 = off_in_page * tok_bytes
                c["phys_mem"][pp, b0 : b0 + tok_bytes] = src_bytes[r, t]

        return self._materialize_vbuf(ctx_ptr, buf_id)

    def scatter_prefill(
        self,
        k_dst: Any,
        v_dst: Any,
        k_src: Any,
        v_src: Any,
        slot_ids: Any,
        start_pos: int,
        valid_lens: Any | None = None,
        *,
        src_is_bthd: bool = False,
        dst_is_bhtd: bool = False,
        single_buffer: bool = False,
    ) -> tuple[Any, Any]:
        self.scatter_prefill_calls += 1
        s_len = int(k_src.shape[1 if src_is_bthd else 2])
        cap = int(k_dst.shape[2 if dst_is_bhtd else 1])
        # Match C++ scatter_prefill strict bounds check (sparse_kv.py:1881).
        if int(start_pos) + s_len > cap:
            raise ValueError("scatter_prefill start_pos + s_len exceeds dst cap")
        sids = [int(x) for x in (slot_ids.tolist() if hasattr(slot_ids, "tolist") else list(slot_ids))]
        vlens = (
            None
            if valid_lens is None
            else [int(x) for x in (valid_lens.tolist() if hasattr(valid_lens, "tolist") else list(valid_lens))]
        )
        pos_ids = [int(start_pos)] * len(sids)
        k_out = self._scatter_into_buf(
            k_dst, k_src, sids, pos_ids, vlens, src_is_bthd=src_is_bthd, dst_is_bhtd=dst_is_bhtd
        )
        if single_buffer:
            return k_out, None
        v_out = self._scatter_into_buf(
            v_dst, v_src, sids, pos_ids, vlens, src_is_bthd=src_is_bthd, dst_is_bhtd=dst_is_bhtd
        )
        return k_out, v_out

    def scatter_decode(
        self,
        k_dst: Any,
        v_dst: Any,
        k_src: Any,
        v_src: Any,
        slot_ids: Any,
        pos_ids: Any,
        *,
        src_is_bthd: bool = False,
        dst_is_bhtd: bool = False,
        single_buffer: bool = False,
    ) -> tuple[Any, Any]:
        self.scatter_decode_calls += 1
        sids = [int(x) for x in (slot_ids.tolist() if hasattr(slot_ids, "tolist") else list(slot_ids))]
        pids = [int(x) for x in (pos_ids.tolist() if hasattr(pos_ids, "tolist") else list(pos_ids))]
        k_out = self._scatter_into_buf(
            k_dst, k_src, sids, pids, None, src_is_bthd=src_is_bthd, dst_is_bhtd=dst_is_bhtd
        )
        if single_buffer:
            return k_out, None
        v_out = self._scatter_into_buf(
            v_dst, v_src, sids, pids, None, src_is_bthd=src_is_bthd, dst_is_bhtd=dst_is_bhtd
        )
        return k_out, v_out

    def alias_fence(self, ctx_ptr: int, a: Any, b: Any) -> tuple[Any, Any]:
        self.alias_fences += 1
        _, bid_a = self._arr_to_buf[id(a)]
        a_out = self._materialize_vbuf(ctx_ptr, bid_a)
        if a is b:
            return a_out, a_out
        _, bid_b = self._arr_to_buf[id(b)]
        b_out = self._materialize_vbuf(ctx_ptr, bid_b)
        return a_out, b_out

    def alias_fence_eager(self, ctx_ptr: int) -> None:
        self.alias_fences += 1


def _assert_zero_ulp(a: mx.array, b: mx.array) -> None:
    mx.eval(a, b)
    assert a.shape == b.shape and a.dtype == b.dtype
    if a.dtype in (mx.bfloat16, mx.float16):
        assert np.array_equal(
            np.asarray(a.view(mx.uint16)), np.asarray(b.view(mx.uint16))
        )
    else:
        assert np.array_equal(np.asarray(a), np.asarray(b))


def _make_pool(
    *,
    max_phys_pages: int = 512,
    page_size_bytes: int = 4096,
    deferred_unmap_low_watermark: int | None = None,
) -> tuple[SparseKvPagePool, _MlxPhysicalPageMockBackend]:
    backend = _MlxPhysicalPageMockBackend(page_size_bytes=page_size_bytes)
    pool = SparseKvPagePool(
        max_phys_pages=max_phys_pages,
        slab_pages=min(64, max_phys_pages),
        page_size_bytes=page_size_bytes,
        deferred_unmap_low_watermark=deferred_unmap_low_watermark,
        backend=backend,
    )
    return pool, backend


# ---------------------------------------------------------------------------
# 1. BatchQSAKVCache Core Tests (bf16, q8, q4_quarot, bf16_window, Ragged, B1)
# ---------------------------------------------------------------------------


def test_default_batch_qsa_cache_stays_dense() -> None:
    cache = BatchQSAKVCache(4, 128, 2, 64, 16, kv_mode="bf16")
    assert not cache.is_placement_sparse
    assert cache.sparse_pool is None
    assert cache.sparse_planes == ()
    assert cache.sparse_page_token_granularity == 0
    assert cache.k_buf.shape == (4, 128, 2, 64)
    assert cache.allocated_kv_nbytes() == cache.virtual_kv_nbytes
    with pytest.raises(RuntimeError, match="placement-sparse"):
        cache.alias_prefix_from_slot(0, 1, 16)
    with pytest.raises(RuntimeError, match="placement-sparse"):
        cache.export_prefix_pages(0, 0, 16)


@pytest.mark.parametrize(
    ("kv_mode", "bf16_window"),
    [
        ("bf16", False),
        ("q8", False),
        ("q8", True),
        ("q4_quarot", False),
        ("q4_quarot", True),
    ],
)
def test_batch_qsa_sparse_zero_ulp_parity_all_write_paths(
    kv_mode: str, bf16_window: bool
) -> None:
    pool, backend = _make_pool(max_phys_pages=512, page_size_bytes=4096)
    with pool:
        b_slots, cap, n_kv, hd, idx_d = 4, 96, 2, 64, 16
        dense = BatchQSAKVCache(
            b_slots,
            cap,
            n_kv,
            hd,
            idx_d,
            kv_mode=kv_mode,
            group_size=64,
            bf16_window=bf16_window,
            n_sinks=4,
            n_hot=8,
        )
        sparse = BatchQSAKVCache(
            b_slots,
            cap,
            n_kv,
            hd,
            idx_d,
            kv_mode=kv_mode,
            group_size=64,
            bf16_window=bf16_window,
            n_sinks=4,
            n_hot=8,
            sparse_pool=pool,
        )
        assert sparse.is_placement_sparse
        assert sparse.allocated_kv_nbytes() < dense.allocated_kv_nbytes()
        assert pool.allocated_phys_pages == 0
        # All planes must share identical aligned time axis for QSA kernels.
        if kv_mode != "bf16":
            t_dims = {int(a.shape[1]) for a in sparse.k_buf}
            assert len(t_dims) == 1 and next(iter(t_dims)) >= cap

        rng = np.random.default_rng(101)
        # 1) Ragged same-start prefill across slots (0, 2)
        k1 = mx.array(rng.standard_normal((2, 20, n_kv, hd)).astype(np.float32), dtype=mx.bfloat16)
        v1 = mx.array(rng.standard_normal((2, 20, n_kv, hd)).astype(np.float32), dtype=mx.bfloat16)
        ik1 = mx.array(rng.standard_normal((2, 20, idx_d)).astype(np.float32), dtype=mx.bfloat16)
        dense.append(k1, v1, ik1, slot_ids=(0, 2), valid_lengths=(18, 11))
        sparse.append(k1, v1, ik1, slot_ids=(0, 2), valid_lengths=(18, 11))
        assert pool.allocated_phys_pages > 0
        # Slots 1 and 3 remain completely unmapped (0 physical pages!).
        assert sparse._sparse is not None
        assert sparse._sparse.slot_mapped_pages(1) == (0, 0)
        assert sparse._sparse.slot_mapped_pages(3) == (0, 0)

        # 2) Uniform T>1 append with DIFFERENT starts (slot 0 at 18, slot 2 at 11)
        k2 = mx.array(rng.standard_normal((2, 7, n_kv, hd)).astype(np.float32), dtype=mx.bfloat16)
        v2 = mx.array(rng.standard_normal((2, 7, n_kv, hd)).astype(np.float32), dtype=mx.bfloat16)
        ik2 = mx.array(rng.standard_normal((2, 7, idx_d)).astype(np.float32), dtype=mx.bfloat16)
        dense.append(k2, v2, ik2, slot_ids=(0, 2))
        sparse.append(k2, v2, ik2, slot_ids=(0, 2))

        # 3) T=1 decode append across differing starts
        for _ in range(5):
            kd = mx.array(rng.standard_normal((2, 1, n_kv, hd)).astype(np.float32), dtype=mx.bfloat16)
            vd = mx.array(rng.standard_normal((2, 1, n_kv, hd)).astype(np.float32), dtype=mx.bfloat16)
            ikd = mx.array(rng.standard_normal((2, 1, idx_d)).astype(np.float32), dtype=mx.bfloat16)
            dense.append(kd, vd, ikd, slot_ids=(0, 2))
            sparse.append(kd, vd, ikd, slot_ids=(0, 2))

        # 4) Ragged diff-start append
        k3 = mx.array(rng.standard_normal((2, 6, n_kv, hd)).astype(np.float32), dtype=mx.bfloat16)
        v3 = mx.array(rng.standard_normal((2, 6, n_kv, hd)).astype(np.float32), dtype=mx.bfloat16)
        ik3 = mx.array(rng.standard_normal((2, 6, idx_d)).astype(np.float32), dtype=mx.bfloat16)
        dense.append(k3, v3, ik3, slot_ids=(0, 2), valid_lengths=(5, 3))
        sparse.append(k3, v3, ik3, slot_ids=(0, 2), valid_lengths=(5, 3))

        # Compare dequantized K/V 0.0 ULP on both slots
        for s in (0, 2):
            dk, dv = dense.dequantize_slot_kv((s,), dense.offsets[s])
            sk, sv = sparse.dequantize_slot_kv((s,), sparse.offsets[s])
            _assert_zero_ulp(dk, sk)
            _assert_zero_ulp(dv, sv)

        # 5) Snapshot (including borrow=True!) -> reset -> restore into slot 1 -> 0.0 ULP parity
        snap_dense = dense.snapshot_slot(0)
        snap_sparse_borrow = sparse._snapshot_slot(0, stop=None, materialize=True, borrow=True)
        # Mutate & reset slot 0 after borrow=True snapshot: snap_sparse_borrow MUST remain intact!
        sparse.reset_slots((0,))
        assert sparse._sparse.slot_mapped_pages(0) == (0, 0)
        dense.restore_slot(1, snap_dense)
        sparse.restore_slot(1, snap_sparse_borrow)
        dk1, dv1 = dense.dequantize_slot_kv((1,), dense.offsets[1])
        sk1, sv1 = sparse.dequantize_slot_kv((1,), sparse.offsets[1])
        _assert_zero_ulp(dk1, sk1)
        _assert_zero_ulp(dv1, sv1)

        # 6) Direct single-side _write_kv compatibility
        k_ov = mx.array(rng.standard_normal((4, n_kv, hd)).astype(np.float32), dtype=mx.bfloat16)
        dense._write_kv(dense.k_buf, (1, slice(0, 4)), k_ov)
        sparse._write_kv(sparse.k_buf, (1, slice(0, 4)), k_ov)
        dk_ov, dv_ov = dense.dequantize_slot_kv((1,), dense.offsets[1])
        sk_ov, sv_ov = sparse.dequantize_slot_kv((1,), sparse.offsets[1])
        _assert_zero_ulp(dk_ov, sk_ov)
        _assert_zero_ulp(dv_ov, sv_ov)

        # 7) Trim partial vs trim-to-empty page release
        sparse.trim(3, slot_ids=(2,))
        assert sparse.offsets[2] > 0
        assert sum(sparse._sparse.slot_mapped_pages(2)) > 0
        sparse.trim(sparse.offsets[2], slot_ids=(2,))
        assert sparse.offsets[2] == 0
        assert sparse._sparse.slot_mapped_pages(2) == (0, 0)

        # 8) extract_b1_cache stays dense even inside scoped_qsa_sparse_pool
        with scoped_qsa_sparse_pool(pool):
            b1_c = sparse.extract_b1_cache(1, 64)
        assert not b1_c.is_placement_sparse
        bk, bv = b1_c.dequantize_slot_kv((0,), b1_c.offsets[0])
        _assert_zero_ulp(bk, sk_ov)
        _assert_zero_ulp(bv, sv_ov)

        sparse.close()
        assert sparse._closed
        assert sparse.k_buf is None and sparse.v_buf is None
        assert pool.allocated_phys_pages == 0
        assert backend.scatter_prefill_calls > 0


@pytest.mark.parametrize("kv_mode", ["bf16", "q8", "q4_quarot"])
def test_qsa_append_b1_and_hot_ring_flush_parity(kv_mode: str) -> None:
    pool, _ = _make_pool(max_phys_pages=256, page_size_bytes=4096)
    with pool:
        n_kv, hd, idx_d = 2, 64, 16
        indexer = Qwen4QSAIndexer(
            hidden_size=64,
            n_heads=2,
            head_dim=idx_d,
            block_topk=2,
            compress_ratio=4,
        )
        dense = QSAKVCache(
            64, n_kv, hd, idx_d, kv_mode=kv_mode, group_size=64, bf16_window=(kv_mode != "bf16"), n_sinks=4, n_hot=8
        )
        sparse = QSAKVCache(
            64,
            n_kv,
            hd,
            idx_d,
            kv_mode=kv_mode,
            group_size=64,
            bf16_window=(kv_mode != "bf16"),
            n_sinks=4,
            n_hot=8,
            sparse_pool=pool,
        )
        rng = np.random.default_rng(7)
        # 26 sequential B=1 tokens triggers sink fill, deferred hot ring fill, AND multiple hot flushes!
        for _ in range(26):
            k = mx.array(rng.standard_normal((1, 1, n_kv, hd)).astype(np.float32), dtype=mx.bfloat16)
            v = mx.array(rng.standard_normal((1, 1, n_kv, hd)).astype(np.float32), dtype=mx.bfloat16)
            ik = mx.array(rng.standard_normal((1, 1, idx_d)).astype(np.float32), dtype=mx.bfloat16)
            dense.append_b1(k, v, ik, indexer)
            sparse.append_b1(k, v, ik, indexer)
        dk, dv = dense.dequantize_slot_kv((0,), dense.offset)
        sk, sv = sparse.dequantize_slot_kv((0,), sparse.offset)
        _assert_zero_ulp(dk, sk)
        _assert_zero_ulp(dv, sv)
        sparse.close()
        assert pool.allocated_phys_pages == 0


# ---------------------------------------------------------------------------
# 2. Aliasing, GPU CoW Isolation, Ephemeral PrefixChunk & PrefixDiskStore Guard
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kv_mode", ["bf16", "q8", "q4_quarot"])
def test_qsa_sparse_alias_cow_and_disk_guard(kv_mode: str, tmp_path: Path) -> None:
    # Choose page_size=4096, n_kv=2, hd=64 -> bf16 tpp=16; q8/q4 w tpp=32/64, s/b tpp=1024.
    # For quantized modes with n_kv=2, hd=64, gs=64 -> n_groups=1 -> tok_bytes(s/b)=4 B -> tpp=1024!
    # Wait: use hd=256, n_kv=2, gs=64, page_size=16384 for exact production Qwen4 geometry:
    #   bf16 tpp=16; q8 w tpp=32, s/b tpp=1024; q4 w tpp=64, s/b tpp=1024!
    # Even faster for unit test: n_kv=2, hd=256, page_size=4096 ->
    #   bf16 tok_bytes=1024 -> tpp=4;
    #   q8 w=512 -> tpp=8, s/b=16 -> tpp=256 (lcm=256);
    #   q4 w=256 -> tpp=16, s/b=16 -> tpp=256 (lcm=256).
    # Let's use n_kv=4, hd=256, gs=32 (for q8) or gs=64 with page_size=4096:
    # Actually 256 tokens is super fast on CPU (~1 ms)!
    pool, backend = _make_pool(max_phys_pages=512, page_size_bytes=4096)
    with pool:
        n_kv, hd, idx_d = 2, 256, 16
        cap = 320
        cache = BatchQSAKVCache(
            3, cap, n_kv, hd, idx_d, kv_mode=kv_mode, group_size=64, bf16_window=(kv_mode == "q4_quarot"), n_sinks=4, n_hot=8, sparse_pool=pool
        )
        gran = cache.sparse_page_token_granularity
        prefix_len = max(8, gran)  # 8 for bf16 (2 pages), 256 for q8/q4_quarot
        rng = np.random.default_rng(13)
        k_pre = mx.array(rng.standard_normal((1, prefix_len, n_kv, hd)).astype(np.float32), dtype=mx.bfloat16)
        v_pre = mx.array(rng.standard_normal((1, prefix_len, n_kv, hd)).astype(np.float32), dtype=mx.bfloat16)
        ik_pre = mx.array(rng.standard_normal((1, prefix_len, idx_d)).astype(np.float32), dtype=mx.bfloat16)
        cache.append(k_pre, v_pre, ik_pre, slot_ids=(0,))

        pages_before = pool.allocated_phys_pages
        k0_orig, v0_orig = cache.dequantize_slot_kv((0,), prefix_len)
        mx.eval(k0_orig, v0_orig)

        # Zero-copy alias slot 0 -> slot 1: 0 new physical pages!
        fences_before = backend.alias_fences
        aliased = cache.alias_prefix_from_slot(0, 1, prefix_len)
        assert aliased == prefix_len
        assert pool.allocated_phys_pages == pages_before
        assert backend.alias_fences > fences_before

        k1_aliased, v1_aliased = cache.dequantize_slot_kv((1,), prefix_len)
        _assert_zero_ulp(k0_orig, k1_aliased)
        _assert_zero_ulp(v0_orig, v1_aliased)

        # Partial trim by 2 tokens into shared page on slot 1, then divergent append -> triggers GPU CoW!
        cows_before = backend.cow_copies
        cache.trim(2, slot_ids=(1,))
        k_div = mx.array(rng.standard_normal((1, 8, n_kv, hd)).astype(np.float32), dtype=mx.bfloat16)
        v_div = mx.array(rng.standard_normal((1, 8, n_kv, hd)).astype(np.float32), dtype=mx.bfloat16)
        ik_div = mx.array(rng.standard_normal((1, 8, idx_d)).astype(np.float32), dtype=mx.bfloat16)
        cache.append(k_div, v_div, ik_div, slot_ids=(1,))
        assert backend.cow_copies > cows_before

        # Slot 0 MUST remain 0.0 ULP identical after slot 1's CoW overwrite!
        k0_after, v0_after = cache.dequantize_slot_kv((0,), prefix_len)
        _assert_zero_ulp(k0_orig, k0_after)
        _assert_zero_ulp(v0_orig, v0_after)

        # Export SparsePrefixPagesChunk -> verify _is_ephemeral_gpu_pages blocks PrefixDiskStore demotion
        chunk = cache.export_prefix_pages(0, 0, prefix_len)
        assert isinstance(chunk, SparsePrefixPagesChunk)
        assert chunk._is_ephemeral_gpu_pages is True
        disk = PrefixDiskStore(
            tmp_path / "disk", disk_byte_budget=64 << 20, min_disk_tokens=1024, pin_session=True
        )
        tree = PrefixTree(
            chunk_tokens=1024, byte_budget=max(chunk.nbytes * 2, 1 << 20), admission_min_hits=1, disk_store=disk
        )
        tree.insert(parent=None, tokens=list(range(1024)), depth=1, chunk=chunk)
        assert tree.flush_to_disk() == 0
        assert disk.entry_count == 0
        tree.clear()
        assert chunk.released
        assert disk.entry_count == 0

        # Re-export and attach into slot 2 cleanly, then release chunk & close cache -> 0 leaks
        chunk2 = cache.export_prefix_pages(0, 0, prefix_len)
        mapped = cache.attach_aliased_prefix_pages(2, chunk2, start_tok=0)
        assert mapped == prefix_len
        cache.offsets[2] = prefix_len
        cache._hot_sealed_end[2] = prefix_len
        # Packed KV planes match 0.0 ULP across the full [0, prefix_len) range!
        k_planes = cache.k_buf if isinstance(cache.k_buf, tuple) else (cache.k_buf,)
        v_planes = cache.v_buf if isinstance(cache.v_buf, tuple) else (cache.v_buf,)
        for kp, vp in zip(k_planes, v_planes):
            _assert_zero_ulp(kp[0, :prefix_len], kp[2, :prefix_len])
            _assert_zero_ulp(vp[0, :prefix_len], vp[2, :prefix_len])
        if not cache.has_bf16_window:
            k2_att, v2_att = cache.dequantize_slot_kv((2,), prefix_len)
            _assert_zero_ulp(k0_orig, k2_att)
            _assert_zero_ulp(v0_orig, v2_att)
        chunk2.release()
        cache.close()
        assert pool.allocated_phys_pages == 0


# ---------------------------------------------------------------------------
# 3. OOM Atomicity (`0dbf575d`), Watermark Deferred Unmap, & Multi-Layer Helpers
# ---------------------------------------------------------------------------


def test_qsa_sparse_oom_atomicity_preserves_state_and_rolls_back() -> None:
    # q8 with 3 planes (w, s, b), K+V = 6 pages per slot minimum.
    # Budget of 8 pages fits 1 slot (6 pages) but OOMs on 2 slots (12 pages)!
    pool, _ = _make_pool(max_phys_pages=8, page_size_bytes=4096)
    with pool:
        n_kv, hd, idx_d = 2, 64, 16
        cache = BatchQSAKVCache(
            2, 64, n_kv, hd, idx_d, kv_mode="q8", group_size=64, bf16_window=True, n_sinks=2, n_hot=4, sparse_pool=pool
        )
        rng = np.random.default_rng(55)
        k2 = mx.array(rng.standard_normal((2, 4, n_kv, hd)).astype(np.float32), dtype=mx.bfloat16)
        v2 = mx.array(rng.standard_normal((2, 4, n_kv, hd)).astype(np.float32), dtype=mx.bfloat16)
        ik2 = mx.array(rng.standard_normal((2, 4, idx_d)).astype(np.float32), dtype=mx.bfloat16)

        # 1) Empty 2-slot append OOMs -> 0 pages leaked, offsets untouched!
        with pytest.raises(MemoryError):
            cache.append(k2, v2, ik2, slot_ids=(0, 1))
        assert cache.offsets == [0, 0]
        assert cache._hot_sealed_end == [0, 0]
        assert pool.allocated_phys_pages == 0

        # 2) Single-slot append into slot 0 succeeds (uses 6 of 8 pages)
        cache.append(k2[:1], v2[:1], ik2[:1], slot_ids=(0,))
        assert cache.offsets == [4, 0]
        assert pool.allocated_phys_pages == 6
        k0_before, v0_before = cache.dequantize_slot_kv((0,), 4)
        mx.eval(k0_before, v0_before)

        # 3) Snapshot slot 0, try restoring into slot 1 -> OOMs (needs 6 more pages, only 2 free)!
        snap0 = cache.snapshot_slot(0)
        with pytest.raises(MemoryError):
            cache.restore_slot(1, snap0)
        assert cache.offsets == [4, 0]
        assert pool.allocated_phys_pages == 6  # untouched slot 1 rolled back cleanly!
        k0_after, v0_after = cache.dequantize_slot_kv((0,), 4)
        _assert_zero_ulp(k0_before, k0_after)
        _assert_zero_ulp(v0_before, v0_after)

        # 4) append_b1 deferred hot flush OOM atomicity on fresh QSAKVCache (budget 4 < 6 pages)
        pool_tiny, _ = _make_pool(max_phys_pages=4, page_size_bytes=4096)
        with pool_tiny:
            b1_c = QSAKVCache(
                64, n_kv, hd, idx_d, kv_mode="q8", group_size=64, bf16_window=True, n_sinks=0, n_hot=2, sparse_pool=pool_tiny
            )
            # First 2 tokens go into deferred hot ring (0 sparse pages mapped)
            for _ in range(2):
                b1_c.append_b1(k2[:1, :1], v2[:1, :1], ik2[:1, :1], None)
            assert b1_c.offset == 2 and b1_c._hot_sealed_end[0] == 0
            assert pool_tiny.allocated_phys_pages == 0
            # 3rd token triggers _flush_hot_to_quant -> OOMs BEFORE mutating offset or _hot_sealed_end!
            with pytest.raises(MemoryError):
                b1_c.append_b1(k2[:1, :1], v2[:1, :1], ik2[:1, :1], None)
            assert b1_c.offset == 2 and b1_c._hot_sealed_end[0] == 0
            assert pool_tiny.allocated_phys_pages == 0
            b1_c.close()

        cache.close()
        assert pool.allocated_phys_pages == 0


def test_qsa_sparse_watermark_deferred_unmap_and_multilayer_helpers() -> None:
    pool, backend = _make_pool(
        max_phys_pages=256, page_size_bytes=4096, deferred_unmap_low_watermark=100
    )
    with pool:
        layers = [
            BatchQSAKVCache(4, 64, 2, 64, 16, kv_mode="q4_quarot", group_size=64, sparse_pool=pool)
            for _ in range(4)
        ]
        cache = SimpleNamespace(layers=layers)
        assert len(iter_qwen4_sparse_caches(cache)) == 4

        # Single batched map fence across all 4 layers × 3 planes
        fences0 = backend.commit_map_fences
        mapped = ensure_qwen4_sparse_pages(cache, (0, 1), (0, 0), (4, 4))
        assert mapped > 0
        assert backend.commit_map_fences - fences0 == 1

        # Steady-state hit within mapped pages: 0 fences, 0 new pages!
        fences1 = backend.commit_map_fences
        mapped_hit = ensure_qwen4_sparse_pages(cache, (0, 1), (4, 4), 1)
        assert mapped_hit == 0
        assert backend.commit_map_fences == fences1

        # Watermark deferred unmap on reset_qwen4_sparse_slots (free > 100 -> 0 unmap fences!)
        unmaps0 = backend.begin_unmap_fences
        reset_qwen4_sparse_slots(cache, (0,))
        assert backend.begin_unmap_fences == unmaps0
        assert pool.stats()["deferred_phys_pages"] > 0

        # Force unmap releases immediately in ONE batched fence
        reset_qwen4_sparse_slots(cache, (0,), force_unmap=True)
        assert backend.begin_unmap_fences == unmaps0 + 1

        st = collect_qwen4_sparse_kv_stats(cache, pool, mode=True)
        assert st["active"] is True and st["enabled"] is True
        assert st["qsa_layers"] == 4
        assert st["peak_physical_mapped_bytes"] > 0

        close_qwen4_sparse_cache(cache)
        assert pool.allocated_phys_pages == 0


def test_recommended_qwen4_sparse_budget_modes_and_oom_guard() -> None:
    b_bf16 = recommended_qwen4_sparse_kv_budget_bytes(
        n_qsa_layers=10, b_slots=8, cap=4096, n_kv=2, head_dim=256, kv_mode="bf16", host_ram_bytes=24 << 30
    )
    b_q8 = recommended_qwen4_sparse_kv_budget_bytes(
        n_qsa_layers=10, b_slots=8, cap=4096, n_kv=2, head_dim=256, kv_mode="q8", host_ram_bytes=24 << 30
    )
    b_q4 = recommended_qwen4_sparse_kv_budget_bytes(
        n_qsa_layers=10, b_slots=8, cap=4096, n_kv=2, head_dim=256, kv_mode="q4_quarot", host_ram_bytes=24 << 30
    )
    assert b_bf16 > b_q8 > b_q4 > 0
    assert b_bf16 % SPARSE_PAGE_SIZE_BYTES == 0
    with pytest.raises(MemoryError, match="Insufficient UMA headroom"):
        recommended_qwen4_sparse_kv_budget_bytes(
            n_qsa_layers=10,
            b_slots=8,
            cap=4096,
            n_kv=2,
            head_dim=256,
            kv_mode="bf16",
            host_ram_bytes=8 << 30,
            model_and_runtime_bytes=8 << 30,
        )


# ---------------------------------------------------------------------------
# 4. Qwen4SparseAttention CPU Forward Parity (Dense vs Sparse)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kv_mode", "bf16_window"),
    [("bf16", False), ("q8", False), ("q4_quarot", True)],
)
def test_qwen4_sparse_attention_cpu_parity_dense_vs_sparse(
    kv_mode: str, bf16_window: bool
) -> None:
    pool, _ = _make_pool(max_phys_pages=512, page_size_bytes=4096)
    with pool:
        attn = Qwen4SparseAttention(
            hidden_size=64,
            n_heads=4,
            n_kv_heads=2,
            head_dim=64,
            index_heads=2,
            index_head_dim=16,
            block_topk=2,
            compress_ratio=4,
        )
        dense = BatchQSAKVCache(
            3, 64, 2, 64, 16, kv_mode=kv_mode, group_size=64, bf16_window=bf16_window, n_sinks=4, n_hot=8
        )
        sparse = BatchQSAKVCache(
            3,
            64,
            2,
            64,
            16,
            kv_mode=kv_mode,
            group_size=64,
            bf16_window=bf16_window,
            n_sinks=4,
            n_hot=8,
            sparse_pool=pool,
        )
        rng = np.random.default_rng(99)
        # Ragged prefill exceeding block_topk (20 > 8 -> exercises sparse QSA path too!)
        x_pf = mx.array(rng.standard_normal((2, 20, 64)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        y_d_pf = attn(x_pf, cache=dense, slot_ids=(0, 2), valid_lengths=(20, 14))
        y_s_pf = attn(x_pf, cache=sparse, slot_ids=(0, 2), valid_lengths=(20, 14))
        _assert_zero_ulp(y_d_pf, y_s_pf)

        # Decode steps across skewed slots
        for _ in range(4):
            x_dec = mx.array(rng.standard_normal((2, 1, 64)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
            y_d = attn(x_dec, cache=dense, slot_ids=(0, 2))
            y_s = attn(x_dec, cache=sparse, slot_ids=(0, 2))
            _assert_zero_ulp(y_d, y_s)

        sparse.close()
        assert pool.allocated_phys_pages == 0


# ---------------------------------------------------------------------------
# 5. FastQwen4RollingEngine, FastQwen4Engine & Qwen4RollingSlotBackend Integration
# ---------------------------------------------------------------------------


def _build_toy_qwen4_engine(toy_dir: Path, *, kv_mode: str = "bf16") -> FastQwen4Engine:
    tok = Qwen4Tokenizer(toy_dir)
    cfg = Qwen4Config(
        hidden_size=64,
        vocab_size=tok.vocab_size,
        num_hidden_layers=4,
        layer_types=["linear_attention", "full_attention", "linear_attention", "full_attention"],
        hc_lowrank=32,
        ple_layer_ids=[],
        ple_embed_dim=64,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=1,
        ngram_vocab_size_base=31,
        make_ngram_vocab_size_divisible_by=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        indexer_head_dim=16,
        indexer_n_heads=2,
        indexer_budget=8,
        indexer_compress_ratio=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        eos_token_id=tok.eos_token_id,
        bos_token_id=tok.eos_token_id,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
    )
    model = Qwen4LanguageModel(cfg)
    model.apply(lambda w: w.astype(mx.bfloat16))
    mx.eval(model.parameters())
    return FastQwen4Engine(
        model=model,
        tokenizer=tok,
        kv_mode=kv_mode,
        indexer_mode="bf16",
        gdn_state_mode="fp32",
        load_mtp=False,
        prefix_cache_mb=0,
    )


@pytest.mark.parametrize("kv_mode", ["bf16", "q4_quarot"])
def test_fast_qwen4_rolling_engine_sparse_parity_nonthinking_and_thinking(
    toy_dir: Path, kv_mode: str
) -> None:
    eng = _build_toy_qwen4_engine(toy_dir, kv_mode=kv_mode)
    pool, _ = _make_pool(max_phys_pages=512, page_size_bytes=4096)
    with pool:
        # 1) Fail-closed on CPU without injected sparse_pool
        with pytest.raises(RuntimeError, match="BatchQSAKVCache"):
            FastQwen4RollingEngine(eng, b_slots=2, use_placement_sparse=True)

        # 2) Non-thinking parity + telemetry (fixes unreachable sparse_kv telemetry bug!)
        dense_roll = FastQwen4RollingEngine(
            eng, b_slots=2, gdn_state_mode="fp32", prefix_budget_bytes=0, speculative=False
        )
        sparse_roll = FastQwen4RollingEngine(
            eng,
            b_slots=2,
            gdn_state_mode="fp32",
            prefix_budget_bytes=0,
            speculative=False,
            use_placement_sparse=True,
            sparse_pool=pool,
        )
        plan_dense = dense_roll.sparse_kv_uma_plan(avg_seq_len=32, capacity=128)
        plan_sparse = sparse_roll.sparse_kv_uma_plan(avg_seq_len=32, capacity=128)
        assert plan_dense["active"] is False
        assert plan_sparse["active"] is True

        prompts = ["hello world", "hello world again and again"]
        res_d = dense_roll.generate_batch(prompts, max_tokens=6, temperature=0.0, enable_thinking=False)
        res_s = sparse_roll.generate_batch(prompts, max_tokens=6, temperature=0.0, enable_thinking=False)
        assert [it.token_ids for it in res_s.items] == [it.token_ids for it in res_d.items]
        assert "sparse_kv" not in res_d.stats
        assert "sparse_kv" in res_s.stats
        assert res_s.stats["sparse_kv"]["active"] is True
        assert res_s.stats["sparse_kv"]["qsa_layers"] == 2
        assert res_s.stats["sparse_kv"]["peak_physical_mapped_bytes"] > 0
        # Zero leaks after pass teardown!
        assert pool.allocated_phys_pages == 0

        # 3) Two-pass thinking parity + multi-pass sparse_kv telemetry
        res_td = dense_roll.generate_batch(
            prompts,
            max_tokens=8,
            thinking_budget_tokens=3,
            answer_max_tokens=4,
            temperature=0.0,
            enable_thinking=True,
        )
        res_ts = sparse_roll.generate_batch(
            prompts,
            max_tokens=8,
            thinking_budget_tokens=3,
            answer_max_tokens=4,
            temperature=0.0,
            enable_thinking=True,
        )
        assert [it.token_ids for it in res_ts.items] == [it.token_ids for it in res_td.items]
        assert [it.thinking_tokens for it in res_ts.items] == [it.thinking_tokens for it in res_td.items]
        assert "sparse_kv" in res_ts.stats
        assert res_ts.stats["sparse_kv"]["active"] is True
        assert res_ts.stats["sparse_kv"]["passes"] == 2
        assert pool.allocated_phys_pages == 0

        # 4) use_placement_sparse='auto' on CPU (unavailable) records inactive telemetry on BOTH paths
        auto_roll = FastQwen4RollingEngine(
            eng,
            b_slots=2,
            gdn_state_mode="fp32",
            prefix_budget_bytes=0,
            speculative=False,
            use_placement_sparse="auto",
        )
        res_auto_nt = auto_roll.generate_batch(prompts, max_tokens=3, temperature=0.0, enable_thinking=False)
        assert "sparse_kv" in res_auto_nt.stats
        assert res_auto_nt.stats["sparse_kv"]["active"] is False
        assert res_auto_nt.stats["sparse_kv"]["requested"] == "auto"

        res_auto_th = auto_roll.generate_batch(
            prompts,
            max_tokens=6,
            thinking_budget_tokens=2,
            answer_max_tokens=2,
            temperature=0.0,
            enable_thinking=True,
        )
        assert "sparse_kv" in res_auto_th.stats
        assert res_auto_th.stats["sparse_kv"]["active"] is False


def test_fast_qwen4_engine_sparse_forwarding_and_rolling_cache_keys(toy_dir: Path) -> None:
    eng = _build_toy_qwen4_engine(toy_dir)
    assert eng.use_placement_sparse is False
    assert eng.sparse_kv_budget_bytes is None

    # Default generate_batch keeps legacy (eff_b_slots, gdn_state_mode) cache key
    res_def = eng.generate_batch(["hello"], max_tokens=2, temperature=0.0, enable_thinking=False)
    assert (1, "fp32") in eng._rolling_cache
    assert "sparse_kv" not in res_def.stats

    # Explicit 'auto' override gets a distinct rolling cache key and records sparse_kv telemetry
    res_auto = eng.generate_batch(
        ["hello"],
        max_tokens=2,
        temperature=0.0,
        enable_thinking=False,
        use_placement_sparse="auto",
        sparse_kv_budget_bytes=64 << 20,
    )
    assert (1, "fp32", "auto", 64 << 20) in eng._rolling_cache
    assert res_auto.stats["sparse_kv"]["active"] is False
    assert res_auto.stats["sparse_kv"]["requested"] == "auto"

    # Explicit True fails closed on CPU
    with pytest.raises(RuntimeError, match="BatchQSAKVCache"):
        eng.generate_batch(
            ["hello"], max_tokens=2, temperature=0.0, enable_thinking=False, use_placement_sparse=True
        )

    # Validation checks on FastQwen4Engine.__init__
    with pytest.raises(ValueError, match="use_placement_sparse"):
        FastQwen4Engine(model=eng.model, tokenizer=eng.tokenizer, use_placement_sparse="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="sparse_kv_budget_bytes"):
        FastQwen4Engine(model=eng.model, tokenizer=eng.tokenizer, sparse_kv_budget_bytes=0)


def test_qwen4_rolling_slot_backend_sparse_lifecycle_grow_and_fail_closed(
    toy_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    eng = _build_toy_qwen4_engine(toy_dir)

    # 1) On CPU without sparse_pool, build_rolling_slot_backend(..., use_placement_sparse=True) fails closed
    with pytest.raises(RuntimeError, match="Qwen4RollingSlotBackend"):
        build_rolling_slot_backend(eng, max_slots=2, use_placement_sparse=True)

    # 2) When hardware probe reports available (mocked), build_rolling_slot_backend forwards cleanly
    fake_caps = SparseKvCapabilities(
        available=True,
        platform="test",
        supports_placement_sparse=True,
        same_as_default_device=True,
        page_size_bytes=SPARSE_PAGE_SIZE_BYTES,
        mlx_version="test",
        reason="ok",
    )
    monkeypatch.setattr("fast_shared.rolling_server.probe_sparse_kv_capabilities", lambda: fake_caps)
    built = build_rolling_slot_backend(
        eng, max_slots=2, doc_cap_full=256, use_placement_sparse=True, sparse_kv_budget_bytes=32 << 20
    )
    assert isinstance(built, Qwen4RollingSlotBackend)
    assert built._use_placement_sparse is True
    assert built._sparse_kv_budget_bytes == (32 << 20)
    monkeypatch.undo()

    # 3) Full lifecycle with injected CPU mock pool: prefill -> decode -> grow -> release -> reset
    pool, _ = _make_pool(max_phys_pages=512, page_size_bytes=4096)
    with pool:
        backend_dense = Qwen4RollingSlotBackend(
            eng, max_slots=2, doc_cap_full=256, gdn_state_mode="fp32", kv_mode="bf16"
        )
        backend_sparse = Qwen4RollingSlotBackend(
            eng,
            max_slots=2,
            doc_cap_full=256,
            gdn_state_mode="fp32",
            kv_mode="bf16",
            use_placement_sparse=True,
            sparse_pool=pool,
        )
        req0 = PreparedStreamRequest(
            prompt_ids=[1, 2, 3, 4, 5], max_tokens=4, temperature=0.0, top_p=1.0, seed=1, prompt_tokens=5
        )
        req1 = PreparedStreamRequest(
            prompt_ids=[1, 2, 3, 6], max_tokens=4, temperature=0.0, top_p=1.0, seed=2, prompt_tokens=4
        )
        out_d0 = backend_dense.prefill_slots([(0, req0), (1, req1)])
        out_s0 = backend_sparse.prefill_slots([(0, req0), (1, req1)])
        assert out_s0[0].token_ids == out_d0[0].token_ids
        assert out_s0[1].token_ids == out_d0[1].token_ids
        assert pool.allocated_phys_pages > 0

        st = backend_sparse.stats()
        assert st["use_placement_sparse"] is True
        assert st["sparse_kv"]["active"] is True
        assert st["sparse_kv"]["qsa_layers"] == 2

        # Decode 1 step on both slots
        dec_d = backend_dense.decode_step_slots([0, 1])
        dec_s = backend_sparse.decode_step_slots([0, 1])
        assert dec_s[0].token_ids == dec_d[0].token_ids
        assert dec_s[1].token_ids == dec_d[1].token_ids

        # Trigger cache grow from 256 -> 512 while slot 0 is active (slot 1 gets a longer request)
        req1_long = PreparedStreamRequest(
            prompt_ids=[1, 2, 3, 4] * 70, max_tokens=20, temperature=0.0, top_p=1.0, seed=3, prompt_tokens=280
        )
        grow_d = backend_dense.prefill_slots([(1, req1_long)])
        grow_s = backend_sparse.prefill_slots([(1, req1_long)])
        assert grow_s[1].token_ids == grow_d[1].token_ids
        assert backend_sparse._cap >= 512

        # Slot 0 survived cache grow cleanly and matches dense on next decode step!
        dec2_d = backend_dense.decode_step_slots([0])
        dec2_s = backend_sparse.decode_step_slots([0])
        assert dec2_s[0].token_ids == dec2_d[0].token_ids

        # Releasing slot 1 immediately reduces physical mapped pages
        pages_both = pool.allocated_phys_pages
        backend_sparse.release_slot(1)
        assert pool.allocated_phys_pages < pages_both

        backend_sparse.reset_cache()
        assert pool.allocated_phys_pages == 0

    # 4) Fail-closed when a dummy model's make_rolling_cache ignores BatchQSAKVCache
    dummy_model = SimpleNamespace(
        layers=[SimpleNamespace(is_linear=False)],
        make_rolling_cache=lambda cap, b_slots, **kw: SimpleNamespace(cap=cap, layers=[]),
        forward_streams=lambda *a, **kw: None,
    )
    dummy_eng = SimpleNamespace(model=dummy_model, tokenizer=None)
    pool_dummy, _ = _make_pool(max_phys_pages=64, page_size_bytes=4096)
    with pool_dummy:
        dummy_be = Qwen4RollingSlotBackend(
            dummy_eng, max_slots=2, doc_cap_full=256, use_placement_sparse=True, sparse_pool=pool_dummy
        )
        with pytest.raises(RuntimeError, match="did not construct placement-sparse"):
            dummy_be._ensure_cache(256)
        assert pool_dummy.allocated_phys_pages == 0


def test_qwen4_rolling_slot_backend_tight_ram_headroom_and_nits_cpu(
    toy_dir: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finding 1 & 7: Qwen4RollingSlotBackend enforces host_ram_gib + resident weights and Nits."""
    avail_caps = SparseKvCapabilities(
        available=True,
        platform="darwin/arm64",
        supports_placement_sparse=True,
        same_as_default_device=True,
        page_size_bytes=SPARSE_PAGE_SIZE_BYTES,
        mlx_version="0.31.1",
        reason="ok",
    )
    monkeypatch.setattr("fast_shared.rolling_server.probe_sparse_kv_capabilities", lambda: avail_caps)

    seen_budgets: list[int] = []
    mock_backend = _MlxPhysicalPageMockBackend(page_size_bytes=SPARSE_PAGE_SIZE_BYTES)

    def _pool_factory(*, budget_bytes: int, **kw: Any) -> SparseKvPagePool:
        seen_budgets.append(int(budget_bytes))
        return SparseKvPagePool(
            budget_bytes=int(budget_bytes),
            page_size_bytes=SPARSE_PAGE_SIZE_BYTES,
            backend=mock_backend,
        )

    monkeypatch.setattr("fast_shared.rolling_server.SparseKvPagePool", _pool_factory)

    model = _build_toy_qwen4_engine(toy_dir, kv_mode="bf16").model
    # 16 GB host with 10 GiB resident weights + 1 GiB runtime leaves ~668 MB under 78% decimal cap.
    eng_16 = SimpleNamespace(model=model, tokenizer=None, _resident_weight_gib=10.0)
    be_16 = Qwen4RollingSlotBackend(
        eng_16,
        max_slots=8,
        doc_cap_full=8192,
        kv_mode="bf16",
        host_ram_gib=16.0,
        use_placement_sparse=True,
    )
    be_16._ensure_cache(8192)
    try:
        assert len(seen_budgets) == 1
        uma_16_cap = 16 * 1_000_000_000 * 78 // 100
        model_rt_16 = int(10.0 * (1 << 30)) + (1 << 30)
        assert seen_budgets[0] <= uma_16_cap - model_rt_16
    finally:
        be_16.reset_cache()

    # 8 GB host with 5.5 GiB resident weights + 1 GiB runtime exceeds 78% decimal cap (6.24 GB).
    eng_tight = SimpleNamespace(model=model, tokenizer=None, _resident_weight_gib=5.5)
    be_tight = Qwen4RollingSlotBackend(
        eng_tight,
        max_slots=2,
        doc_cap_full=4096,
        kv_mode="bf16",
        host_ram_gib=8.0,
        use_placement_sparse=True,
    )
    with pytest.raises(MemoryError, match="Insufficient UMA headroom"):
        be_tight._ensure_cache(4096)

    # Restore real SparseKvPagePool class before passing a live SparseKvPagePool instance.
    monkeypatch.setattr("fast_shared.rolling_server.SparseKvPagePool", SparseKvPagePool)

    # Finding 7a: _close_cache_obj closes sparse layers even when owned_pool is None and cache has .close().
    ext_pool, _ = _make_pool(max_phys_pages=64, page_size_bytes=4096)
    with ext_pool:
        qsa = BatchQSAKVCache(
            2, 64, 2, 64, 32, compress_ratio=4, dtype=mx.bfloat16, kv_mode="bf16", sparse_pool=ext_pool
        )
        k = mx.ones((1, 8, 2, 64), dtype=mx.bfloat16)
        v = mx.ones((1, 8, 2, 64), dtype=mx.bfloat16)
        ik = mx.ones((1, 8, 32), dtype=mx.bfloat16)
        qsa.append(k, v, ik, slot_ids=(0,))
        assert ext_pool.allocated_phys_pages > 0

        wrapper_closed = [False]

        class _ClosableCacheWrapper:
            def __init__(self, layers: list[Any]) -> None:
                self.layers = layers

            def close(self) -> None:
                wrapper_closed[0] = True

        Qwen4RollingSlotBackend._close_cache_obj(_ClosableCacheWrapper([qsa]), owned_pool=None)
        assert qsa._closed is True
        assert ext_pool.allocated_phys_pages == 0
        assert wrapper_closed[0] is True

    # Finding 7b & 7c: _reset_cache_slots passes _skip_sparse=True; decode_step_slots ensures sparse
    # on use_np=True path and leaves offset unchanged if forward_streams fails.
    pool_np, _ = _make_pool(max_phys_pages=64, page_size_bytes=4096)
    with pool_np:
        skip_flags: list[bool] = []
        ensure_calls: list[tuple[list[int], int]] = []
        qsa_np = BatchQSAKVCache(
            2, 64, 2, 64, 32, compress_ratio=4, dtype=mx.bfloat16, kv_mode="bf16", sparse_pool=pool_np
        )
        orig_reset = qsa_np.reset_slots

        def _spy_reset(slot_ids: Any, **kw: Any) -> None:
            skip_flags.append(bool(kw.get("_skip_sparse", False)))
            orig_reset(slot_ids, **kw)

        qsa_np.reset_slots = _spy_reset  # type: ignore[method-assign]
        np_cache = SimpleNamespace(cap=64, layers=[qsa_np], ple_states={}, _is_numpy_mock=True)
        fail_fwd = [False]

        def _fwd_np(toks: Any, cache: Any, *, slot_ids: Any = None, **kw: Any) -> np.ndarray:
            if fail_fwd[0]:
                raise RuntimeError("injected forward failure")
            return np.zeros((len(slot_ids), 1, 16), dtype=np.float32)

        np_model = SimpleNamespace(
            layers=[SimpleNamespace(is_linear=False, self_attn=SimpleNamespace(n_kv_heads=2, head_dim=64))],
            make_rolling_cache=lambda cap, b_slots, **kw: np_cache,
            forward_streams=_fwd_np,
            lm_head=lambda x: np.zeros((x.shape[0], 1, 8), dtype=np.float32),
        )
        np_be = Qwen4RollingSlotBackend(
            SimpleNamespace(model=np_model, tokenizer=None),
            max_slots=2,
            doc_cap_full=64,
            use_placement_sparse=True,
            sparse_pool=pool_np,
        )
        orig_ensure = np_be._ensure_sparse_wave

        def _spy_ensure(cache: Any, sids: Sequence[int], widths: Any) -> None:
            ensure_calls.append((list(sids), int(widths) if isinstance(widths, int) else -1))
            orig_ensure(cache, sids, widths)

        np_be._ensure_sparse_wave = _spy_ensure  # type: ignore[method-assign]
        req = PreparedStreamRequest(
            prompt_ids=[1, 2, 3, 4], max_tokens=4, temperature=0.0, top_p=1.0, seed=1, prompt_tokens=4
        )
        np_be.prefill_slots([(0, req)])
        assert skip_flags == [True]
        off_before = np_be._slots[0].offset
        ensure_calls.clear()
        fail_fwd[0] = True
        with pytest.raises(RuntimeError, match="injected forward failure"):
            np_be.decode_step_slots([0])
        assert ensure_calls == [([0], 1)]
        assert np_be._slots[0].offset == off_before
        fail_fwd[0] = False
        np_be.decode_step_slots([0])
        assert np_be._slots[0].offset == off_before + 1
        np_be.reset_cache()
        assert pool_np.allocated_phys_pages == 0


def test_qsa_sparse_mid_growth_oom_rollback_multiplane_and_multilayer_cpu() -> None:
    """Finding 2: Mid-growth OOM on already-touched slots leaks 0 pages and keeps committed data intact."""
    # Part A: Multi-plane q8 (w, s, b) mid-growth OOM when plane 0+1 succeed and plane 2 exhausts pool.
    # For n_kv=4, hd=128, group_size=32, page_size=4096:
    #   plane 0 (w, uint32 width=32): 512 B/tok -> tpp=8 -> 128 toks = 16 pages (32 phys K+V)
    #   plane 1 (s, bf16 width=4): 32 B/tok -> tpp=128 -> 128 toks = 1 page (2 phys K+V)
    #   plane 2 (b, bf16 width=4): 32 B/tok -> tpp=128 -> 128 toks = 1 page (2 phys K+V)
    # Total for first 128 tokens = 36 phys pages. Growing to 130 tokens needs +2 (w) +2 (s) +2 (b) = +6.
    # Budget 40 allows w (+2) and s (+2) to map before b (+2) raises SparseKvPoolExhaustedError!
    pool_mp, _ = _make_pool(max_phys_pages=40, page_size_bytes=4096)
    with pool_mp:
        cache = BatchQSAKVCache(
            2,
            256,
            4,
            128,
            32,
            compress_ratio=4,
            dtype=mx.bfloat16,
            kv_mode="q8",
            group_size=32,
            bf16_window=False,
            sparse_pool=pool_mp,
        )
        assert cache.sparse_page_token_granularity == 128
        k0 = (mx.random.normal((1, 128, 4, 128)) * 0.5).astype(mx.bfloat16)
        v0 = (mx.random.normal((1, 128, 4, 128)) * 0.5).astype(mx.bfloat16)
        ik0 = (mx.random.normal((1, 128, 32)) * 0.5).astype(mx.bfloat16)
        cache.append(k0, v0, ik0, slot_ids=(0,))
        alloc_before = pool_mp.allocated_phys_pages
        assert alloc_before == 36
        k_orig, v_orig = cache.dequantize_slot_kv((0,), 128)

        k_grow = (mx.random.normal((1, 2, 4, 128)) * 0.5).astype(mx.bfloat16)
        v_grow = (mx.random.normal((1, 2, 4, 128)) * 0.5).astype(mx.bfloat16)
        ik_grow = (mx.random.normal((1, 2, 32)) * 0.5).astype(mx.bfloat16)
        with pytest.raises(MemoryError, match="SparseKvPagePool OOM"):
            cache.append(k_grow, v_grow, ik_grow, slot_ids=(0,))

        # Zero leaked physical pages across planes 0 and 1, offsets untouched, committed data bit-exact!
        assert pool_mp.allocated_phys_pages == alloc_before
        assert cache.offsets[0] == 128
        assert cache._hot_sealed_end[0] == 128
        assert cache._sparse is not None
        assert cache._sparse.planes[0].slot_mapped_pages(0) == (16, 16)
        assert cache._sparse.planes[1].slot_mapped_pages(0) == (1, 1)
        assert cache._sparse.planes[2].slot_mapped_pages(0) == (1, 1)
        k_after, v_after = cache.dequantize_slot_kv((0,), 128)
        _assert_zero_ulp(k_orig, k_after)
        _assert_zero_ulp(v_orig, v_after)
        cache.close()
        assert pool_mp.allocated_phys_pages == 0

    # Part B: Multi-layer ensure_qwen4_sparse_pages mid-growth OOM across 4 bf16 layers.
    # 4 layers * 2 phys pages (page 0) = 8 phys pages committed; budget 12 lets layers 0..1 map
    # page 1 (+4) before layer 2 exhausts the pool.
    pool_ml, _ = _make_pool(max_phys_pages=12, page_size_bytes=4096)
    with pool_ml:
        layers = [
            BatchQSAKVCache(
                2, 64, 2, 64, 32, compress_ratio=4, dtype=mx.bfloat16, kv_mode="bf16", sparse_pool=pool_ml
            )
            for _ in range(4)
        ]
        tpp = layers[0].sparse_page_token_granularity
        fake_cache = SimpleNamespace(layers=layers)
        k_init = (mx.random.normal((1, tpp, 2, 64)) * 0.5).astype(mx.bfloat16)
        v_init = (mx.random.normal((1, tpp, 2, 64)) * 0.5).astype(mx.bfloat16)
        ik_init = (mx.random.normal((1, tpp, 32)) * 0.5).astype(mx.bfloat16)
        orig_kv = []
        for ly in layers:
            ly.append(k_init, v_init, ik_init, slot_ids=(0,))
            orig_kv.append(ly.dequantize_slot_kv((0,), tpp))
        alloc_before_ml = pool_ml.allocated_phys_pages
        assert alloc_before_ml == 8

        with pytest.raises(MemoryError, match="SparseKvPagePool OOM"):
            ensure_qwen4_sparse_pages(fake_cache, [0], [tpp], tpp)

        assert pool_ml.allocated_phys_pages == alloc_before_ml
        for ly, (ko, vo) in zip(layers, orig_kv):
            assert ly._sparse is not None
            assert ly._sparse.slot_mapped_pages(0) == (1, 1)
            ka, va = ly.dequantize_slot_kv((0,), tpp)
            _assert_zero_ulp(ko, ka)
            _assert_zero_ulp(vo, va)
        close_qwen4_sparse_cache(fake_cache)
        assert pool_ml.allocated_phys_pages == 0


def test_qsa_sparse_alias_bounds_trailing_cleanup_self_alias_and_multiplane_rollback_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finding 4: multi-plane alias validation/rollback, trailing-page cleanup, self-alias, bounds."""
    # 1) Multi-plane q8 upfront validation + mid-plane failure rollback
    pool_q8, _ = _make_pool(max_phys_pages=512, page_size_bytes=4096)
    with pool_q8:
        cache_q8 = BatchQSAKVCache(
            3,
            384,
            4,
            128,
            32,
            compress_ratio=4,
            dtype=mx.bfloat16,
            kv_mode="q8",
            group_size=32,
            bf16_window=False,
            sparse_pool=pool_q8,
        )
        gran = cache_q8.sparse_page_token_granularity
        k0 = (mx.random.normal((1, gran, 4, 128)) * 0.5).astype(mx.bfloat16)
        v0 = (mx.random.normal((1, gran, 4, 128)) * 0.5).astype(mx.bfloat16)
        ik0 = (mx.random.normal((1, gran, 32)) * 0.5).astype(mx.bfloat16)
        cache_q8.append(k0, v0, ik0, slot_ids=(0,))
        k1 = (mx.random.normal((1, gran, 4, 128)) * 0.5).astype(mx.bfloat16)
        v1 = (mx.random.normal((1, gran, 4, 128)) * 0.5).astype(mx.bfloat16)
        ik1 = (mx.random.normal((1, gran, 32)) * 0.5).astype(mx.bfloat16)
        cache_q8.append(k1, v1, ik1, slot_ids=(1,))
        k1_orig, v1_orig = cache_q8.dequantize_slot_kv((1,), gran)

        chunk = cache_q8.export_prefix_pages(0, 0, gran)
        assert cache_q8._sparse is not None
        alloc_snap = pool_q8.allocated_phys_pages

        # Mismatched span on plane 1 rejects upfront BEFORE mutating plane 0.
        bad_span = [
            chunk.layer_pages[0],
            (chunk.layer_pages[1][0] * 2, chunk.layer_pages[1][1] * 2),
            chunk.layer_pages[2],
        ]
        with pytest.raises(ValueError, match="token span"):
            cache_q8._sparse.map_aliased_pages(2, 0, bad_span)
        assert cache_q8._sparse.slot_mapped_pages(2) == (0, 0)
        assert pool_q8.allocated_phys_pages == alloc_snap

        # Unallocated physical page ID on plane 2 rejects upfront BEFORE mutating planes 0..1.
        bad_pid = [
            chunk.layer_pages[0],
            chunk.layer_pages[1],
            ((999999,), (999999,)),
        ]
        with pytest.raises(ValueError, match="unallocated physical page"):
            cache_q8._sparse.map_aliased_pages(2, 0, bad_pid)
        assert cache_q8._sparse.slot_mapped_pages(2) == (0, 0)
        assert pool_q8.allocated_phys_pages == alloc_snap

        # Simulated mid-plane runtime failure on plane 1 rolls back plane 0 on both empty slot 2 & populated slot 1!
        orig_map_p1 = cache_q8._sparse.planes[1].map_aliased_pages

        def _boom(*a: Any, **kw: Any) -> int:
            raise RuntimeError("injected plane 1 map failure")

        monkeypatch.setattr(cache_q8._sparse.planes[1], "map_aliased_pages", _boom)
        with pytest.raises(RuntimeError, match="injected plane 1 map failure"):
            cache_q8.attach_aliased_prefix_pages(2, chunk, start_tok=0)
        assert cache_q8._sparse.slot_mapped_pages(2) == (0, 0)
        assert pool_q8.allocated_phys_pages == alloc_snap

        with pytest.raises(RuntimeError, match="injected plane 1 map failure"):
            cache_q8.attach_aliased_prefix_pages(1, chunk, start_tok=0)
        assert pool_q8.allocated_phys_pages == alloc_snap
        k1_after, v1_after = cache_q8.dequantize_slot_kv((1,), gran)
        _assert_zero_ulp(k1_orig, k1_after)
        _assert_zero_ulp(v1_orig, v1_after)
        monkeypatch.setattr(cache_q8._sparse.planes[1], "map_aliased_pages", orig_map_p1)

        # Attach out-of-bounds beyond self.cap rejected cleanly.
        with pytest.raises(ValueError, match="exceeds cache capacity"):
            cache_q8.attach_aliased_prefix_pages(2, chunk, start_tok=384)
        chunk.release()
        cache_q8.close()
        assert pool_q8.allocated_phys_pages == 0

    # 2) Trailing-page cleanup, self-alias, and export_prefix_pages partial-tail / left-padding bounds
    pool_bf, _ = _make_pool(max_phys_pages=64, page_size_bytes=4096)
    with pool_bf:
        cache = BatchQSAKVCache(
            3, 64, 2, 64, 32, compress_ratio=4, dtype=mx.bfloat16, kv_mode="bf16", sparse_pool=pool_bf
        )
        g = cache.sparse_page_token_granularity  # 16 tokens/page (2 heads * 64 dim * 2 B = 256 B/tok)
        assert g == 16
        # Slot 0: 3*g tokens (3 pages); Slot 1: 3*g tokens (3 pages)
        k_s0 = (mx.random.normal((1, 3 * g, 2, 64)) * 0.5).astype(mx.bfloat16)
        v_s0 = (mx.random.normal((1, 3 * g, 2, 64)) * 0.5).astype(mx.bfloat16)
        ik_s0 = (mx.random.normal((1, 3 * g, 32)) * 0.5).astype(mx.bfloat16)
        cache.append(k_s0, v_s0, ik_s0, slot_ids=(0,))

        k_s1 = (mx.random.normal((1, 3 * g, 2, 64)) * 0.5).astype(mx.bfloat16)
        v_s1 = (mx.random.normal((1, 3 * g, 2, 64)) * 0.5).astype(mx.bfloat16)
        ik_s1 = (mx.random.normal((1, 3 * g, 32)) * 0.5).astype(mx.bfloat16)
        cache.append(k_s1, v_s1, ik_s1, slot_ids=(1,))
        assert pool_bf.allocated_phys_pages == 12  # 3 pages * 2 (K+V) * 2 slots

        # Aliasing shorter prefix (1 page = g tokens) from slot 0 onto longer slot 1 MUST unmap
        # slot 1's trailing pages [1, 3) so pool drops from 12 -> 6 physical pages!
        assert cache.alias_prefix_from_slot(0, 1, g) == g
        assert cache._sparse is not None
        assert cache._sparse.slot_mapped_pages(1) == (1, 1)
        assert pool_bf.allocated_phys_pages == 6
        k0_g, v0_g = cache.dequantize_slot_kv((0,), g)
        k1_g, v1_g = cache.dequantize_slot_kv((1,), g)
        _assert_zero_ulp(k0_g, k1_g)
        _assert_zero_ulp(v0_g, v1_g)

        # Self-alias (s_src == s_dst): full-length is a safe no-op; shorter truncates & frees tail pages!
        assert cache.alias_prefix_from_slot(0, 0, 3 * g) == 3 * g
        assert cache.offsets[0] == 3 * g
        assert cache._sparse.slot_mapped_pages(0) == (3, 3)
        assert cache.alias_prefix_from_slot(0, 0, g) == g
        assert cache.offsets[0] == g
        assert cache._hot_sealed_end[0] == g
        assert cache._pos_buf.slot_valid_end[0] == g
        assert cache._sparse.slot_mapped_pages(0) == (1, 1)
        assert pool_bf.allocated_phys_pages == 2  # only the 1 shared page (K+V) remains!
        k0_self, v0_self = cache.dequantize_slot_kv((0,), g)
        _assert_zero_ulp(k0_g, k0_self)
        _assert_zero_ulp(v0_g, v0_self)

        # Export bounds: partially filled page cannot export uninitialized tail tokens; left_padding enforced.
        k_part = (mx.random.normal((1, g + 2, 2, 64)) * 0.5).astype(mx.bfloat16)
        v_part = (mx.random.normal((1, g + 2, 2, 64)) * 0.5).astype(mx.bfloat16)
        ik_part = (mx.random.normal((1, g + 2, 32)) * 0.5).astype(mx.bfloat16)
        cache.append(k_part, v_part, ik_part, slot_ids=(2,))
        with pytest.raises(ValueError, match="outside live slot"):
            cache.export_prefix_pages(2, 0, 2 * g)

        cache.reset_slots((2,), left_padding=g)
        cache.append(k_part[:, :g], v_part[:, :g], ik_part[:, :g], slot_ids=(2,))
        with pytest.raises(ValueError, match="outside live slot"):
            cache.export_prefix_pages(2, 0, g)
        valid_chunk = cache.export_prefix_pages(2, g, 2 * g)
        valid_chunk.release()

        cache.close()
        assert pool_bf.allocated_phys_pages == 0


def test_qsa_closed_cache_guards_plane_group_cache_and_close_resilience_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Findings 5, 6, 7: closed guards on all 5 methods, plane-ID group cache, validation, resilient close."""
    from fast_qwen4.qsa import _get_qwen4_sparse_plane_groups

    # Finding 7: recommended_qwen4_sparse_kv_budget_bytes validates kv_mode and dtype_bytes explicitly.
    with pytest.raises(ValueError, match="Unsupported QSA kv_mode"):
        recommended_qwen4_sparse_kv_budget_bytes(
            n_qsa_layers=2, b_slots=2, cap=256, n_kv=2, head_dim=64, kv_mode="fp8"
        )
    for bad_db in (1, 4, True):
        with pytest.raises(ValueError, match="2-byte"):
            recommended_qwen4_sparse_kv_budget_bytes(
                n_qsa_layers=2, b_slots=2, cap=256, n_kv=2, head_dim=64, dtype_bytes=bad_db  # type: ignore[arg-type]
            )

    # Finding 5: all 5 methods raise RuntimeError("BatchQSAKVCache is closed") immediately after close().
    pool, _ = _make_pool(max_phys_pages=128, page_size_bytes=4096)
    with pool:
        idx = Qwen4QSAIndexer(hidden_size=64, n_heads=2, head_dim=32, block_topk=2, compress_ratio=4)
        cache = BatchQSAKVCache(
            1,
            64,
            2,
            64,
            32,
            compress_ratio=4,
            dtype=mx.bfloat16,
            kv_mode="q4_quarot",
            group_size=64,
            bf16_window=True,
            n_sinks=2,
            n_hot=8,
            sparse_pool=pool,
        )
        k4 = (mx.random.normal((1, 4, 2, 64)) * 0.5).astype(mx.bfloat16)
        v4 = (mx.random.normal((1, 4, 2, 64)) * 0.5).astype(mx.bfloat16)
        ik4 = (mx.random.normal((1, 4, 32)) * 0.5).astype(mx.bfloat16)
        cache.append(k4, v4, ik4, indexer=idx, slot_ids=(0,))
        snap = cache.snapshot_slot(0)
        # Put offset past sinks so append_b1 would enter defer_quant=True if not guarded at entry!
        assert cache.offsets[0] == 4 >= cache.n_sinks
        cache.close()

        k1 = k4[:, :1]
        v1 = v4[:, :1]
        ik1 = ik4[:, :1]
        with pytest.raises(RuntimeError, match="BatchQSAKVCache is closed"):
            cache.append(k1, v1, ik1, indexer=idx, slot_ids=(0,))
        with pytest.raises(RuntimeError, match="BatchQSAKVCache is closed"):
            cache.append_b1(k1, v1, ik1, idx)
        with pytest.raises(RuntimeError, match="BatchQSAKVCache is closed"):
            cache.restore_slot(0, snap, indexer=idx)
        with pytest.raises(RuntimeError, match="BatchQSAKVCache is closed"):
            cache.snapshot_slot(0)
        with pytest.raises(RuntimeError, match="BatchQSAKVCache is closed"):
            cache.dequantize_slot_kv((0,), 4)

        # Finding 6: _get_qwen4_sparse_plane_groups keys on plane IDs and rejects closed cached planes.
        c_a = BatchQSAKVCache(
            2, 64, 2, 64, 32, compress_ratio=4, dtype=mx.bfloat16, kv_mode="bf16", sparse_pool=pool
        )
        c_b = BatchQSAKVCache(
            2, 64, 2, 64, 32, compress_ratio=4, dtype=mx.bfloat16, kv_mode="bf16", sparse_pool=pool
        )
        holder = SimpleNamespace(layers=[c_a, c_b])
        g1 = _get_qwen4_sparse_plane_groups(holder, [c_a, c_b])
        g2 = _get_qwen4_sparse_plane_groups(holder, [c_a, c_b])
        assert g1 is g2
        assert holder._qwen4_sparse_plane_groups[0] == (
            id(c_a._sparse.planes[0]),
            id(c_b._sparse.planes[0]),
        )
        # Closing a plane directly forces cache miss instead of returning stale closed group.
        c_a._sparse.planes[0].close()
        g3 = _get_qwen4_sparse_plane_groups(holder, [c_a, c_b])
        assert g3 is not g1
        c_a.close()
        c_b.close()

    # Finding 7: _SparseQSAKVStorage.close() and close_qwen4_sparse_cache close remaining planes/layers + owned_pool on error.
    owned_pool, _ = _make_pool(max_phys_pages=128, page_size_bytes=4096)
    l0 = BatchQSAKVCache(
        2, 64, 2, 64, 32, compress_ratio=4, dtype=mx.bfloat16, kv_mode="q8", bf16_window=False, sparse_pool=owned_pool
    )
    l1 = BatchQSAKVCache(
        2, 64, 2, 64, 32, compress_ratio=4, dtype=mx.bfloat16, kv_mode="q8", bf16_window=False, sparse_pool=owned_pool
    )
    assert l0._sparse is not None and l1._sparse is not None
    p0_ref, p1_ref, p2_ref = l0._sparse.planes
    orig_p0_close = p0_ref.close

    def _failing_plane_close() -> None:
        orig_p0_close()
        raise RuntimeError("injected plane 0 close error")

    monkeypatch.setattr(p0_ref, "close", _failing_plane_close)
    with pytest.raises(RuntimeError, match="injected plane 0 close error"):
        close_qwen4_sparse_cache(SimpleNamespace(layers=[l0, l1]), owned_pool=owned_pool)
    assert p1_ref._closed is True
    assert p2_ref._closed is True
    assert l0._closed is True
    assert l1._closed is True
    assert owned_pool.closed is True


def test_fs_2uef_prefix_tree_disk_shared_and_b1_handoff_with_sparse_qsa_cpu(
    tmp_path: Path,
    toy_dir: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Audit fs-2uef x fs-kbvx: PrefixTree/PrefixDiskStore, RestoreTracker, shared prefix, B=1 handoff, all sparse modes."""
    from fast_qwen4.rolling import continue_b1_state
    from fast_shared.batch_cache import RestoreTracker

    tok = Qwen4Tokenizer(toy_dir)
    avail_caps = SparseKvCapabilities(
        available=True,
        platform="darwin/arm64",
        supports_placement_sparse=True,
        same_as_default_device=True,
        page_size_bytes=4096,
        mlx_version="0.31.1",
        reason="ok",
    )
    monkeypatch.setattr("fast_qwen4.rolling.probe_sparse_kv_capabilities", lambda: avail_caps)

    created_pools: list[SparseKvPagePool] = []

    def _pool_factory(*, budget_bytes: int, **kw: Any) -> SparseKvPagePool:
        backend = _MlxPhysicalPageMockBackend(page_size_bytes=4096)
        pool = SparseKvPagePool(
            budget_bytes=int(budget_bytes),
            page_size_bytes=4096,
            slab_pages=64,
            backend=backend,
        )
        created_pools.append(pool)
        return pool

    monkeypatch.setattr("fast_qwen4.rolling.SparseKvPagePool", _pool_factory)

    def _fresh_model() -> Qwen4LanguageModel:
        mx.random.seed(127)
        cfg = Qwen4Config(
            hidden_size=64,
            vocab_size=tok.vocab_size,
            num_hidden_layers=2,
            layer_types=["linear_attention", "full_attention"],
            hc_lowrank=32,
            ple_layer_ids=[],
            ple_embed_dim=64,
            ple_conv_kernel_size=4,
            ngram_size=3,
            heads_per_ngram=1,
            ngram_vocab_size_base=31,
            make_ngram_vocab_size_divisible_by=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=64,
            indexer_head_dim=16,
            indexer_n_heads=2,
            indexer_budget=8,
            indexer_compress_ratio=4,
            linear_key_head_dim=32,
            linear_value_head_dim=32,
            linear_num_key_heads=2,
            linear_num_value_heads=2,
            eos_token_id=tok.eos_token_id,
            bos_token_id=tok.eos_token_id,
            num_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=32,
            shared_expert_intermediate_size=32,
        )
        m = Qwen4LanguageModel(cfg)
        m.apply(lambda w: w.astype(mx.bfloat16))
        mx.eval(m.parameters())
        return m

    vocab_span = max(8, tok.vocab_size - 4)
    base_1024 = [((i * 19 + 7) % vocab_span) + 2 for i in range(1024)]
    tail_a = [((i * 23 + 11) % vocab_span) + 2 for i in range(264)]
    tail_b = [((i * 29 + 13) % vocab_span) + 2 for i in range(264)]
    tail_short_a = [((i * 31 + 5) % vocab_span) + 2 for i in range(24)]
    tail_short_b = [((i * 37 + 3) % vocab_span) + 2 for i in range(24)]
    p_base = base_1024 + tail_a  # 1288 tokens -> chunks at 1024 & 1280
    p_edited = base_1024 + tail_b  # shares 1024-tok strided checkpoint with p_base
    p_shared_a = base_1024 + tail_short_a
    p_shared_b = base_1024 + tail_short_b
    disk_dir = tmp_path / "q4_fs_2uef_kbvx_disk"

    # Cold dense baseline (prefix_cache_mb=0) for exact greedy token parity across all prompts.
    with FastQwen4Engine(
        model=_fresh_model(),
        tokenizer=tok,
        kv_mode="bf16",
        indexer_mode="bf16",
        prefill_chunk_size=512,
        gdn_state_mode="int8_ef4",
        load_mtp=False,
        prefix_cache_mb=0,
    ) as ref_eng:
        cold_base = ref_eng.generate_batch([p_base], max_tokens=6, use_chat_template=False, loop_abort=False)
        cold_edited = ref_eng.generate_batch([p_edited], max_tokens=6, use_chat_template=False, loop_abort=False)
        cold_sh_a = ref_eng.generate_batch([p_shared_a], max_tokens=6, use_chat_template=False, loop_abort=False)
        cold_sh_b = ref_eng.generate_batch([p_shared_b], max_tokens=6, use_chat_template=False, loop_abort=False)

    # Job 1: populate PrefixTree + PrefixDiskStore from a placement-sparse QSA run (use_placement_sparse=True).
    eng1 = FastQwen4Engine(
        model=_fresh_model(),
        tokenizer=tok,
        kv_mode="bf16",
        indexer_mode="bf16",
        prefill_chunk_size=512,
        gdn_state_mode="int8_ef4",
        load_mtp=False,
        prefix_disk_dir=disk_dir,
        prefix_disk_budget_mb=64,
        prefix_disk_min_tokens=1024,
        prefix_disk_admission_min_hits=2,
        prefix_disk_pin_sessions=True,
        use_placement_sparse=True,
    )
    try:
        assert eng1.prefix_tree is not None
        tr1 = RestoreTracker(eng1)
        assert eng1.prefix_tree.disk_checkpoint_chunks == 4
        r1 = eng1.generate_batch(
            [p_base],
            max_tokens=6,
            use_chat_template=False,
            loop_abort=False,
            resident_weight_gib=1.0,
        )
        assert tr1.take() == 0
        assert r1.items[0].cache_read_input_tokens == 0
        assert r1.stats["prefix_reused_tokens"] == 0
        assert r1.stats["prefix_cache_hit"] is False
        assert r1.stats["sparse_kv"]["active"] is True
        assert r1.items[0].token_ids == cold_base.items[0].token_ids
        assert all(p.closed for p in created_pools)
        # Verify eager engine.prefix_tree is shared with the sparse rolling cache.
        for r_obj in eng1._rolling_cache.values():
            assert r_obj.prefix_tree is eng1.prefix_tree
    finally:
        eng1.close()

    # Job 2: fresh engine restores sparse-captured disk snapshots across True, "auto", and False modes,
    # AND exercises shared_qsa_snaps + sparse suffix + B=1 handoff preserving cache_read_input_tokens.
    with FastQwen4Engine(
        model=_fresh_model(),
        tokenizer=tok,
        kv_mode="bf16",
        indexer_mode="bf16",
        prefill_chunk_size=512,
        gdn_state_mode="int8_ef4",
        load_mtp=False,
        prefix_disk_dir=disk_dir,
        prefix_disk_budget_mb=64,
        prefix_disk_min_tokens=1024,
        prefix_disk_admission_min_hits=2,
        prefix_disk_pin_sessions=True,
    ) as eng2:
        assert eng2.prefix_tree is not None
        # 2a) Sparse B=2 disk restore: p_base hits d=5 (1280), p_edited hits strided d=4 (1024).
        tr2 = RestoreTracker(eng2)
        r2 = eng2.generate_batch(
            [p_base, p_edited],
            batch_size=2,
            max_tokens=6,
            use_chat_template=False,
            loop_abort=False,
            resident_weight_gib=1.0,
            use_placement_sparse=True,
        )
        assert r2.items[0].token_ids == cold_base.items[0].token_ids
        assert r2.items[1].token_ids == cold_edited.items[0].token_ids
        assert r2.items[0].cache_read_input_tokens == 1280
        assert r2.items[1].cache_read_input_tokens == 1024
        assert r2.stats["prefix_reused_tokens"] == 2304
        assert r2.stats["prefix_cache_hit"] is True
        assert r2.stats["sparse_kv"]["active"] is True
        assert tr2.take() == 2304

        # 2b) Same engine shares prefix_tree across "auto" and False modes cleanly.
        r_auto = eng2.generate_batch(
            [p_base],
            max_tokens=6,
            use_chat_template=False,
            loop_abort=False,
            resident_weight_gib=1.0,
            use_placement_sparse="auto",
        )
        assert r_auto.items[0].token_ids == cold_base.items[0].token_ids
        assert r_auto.items[0].cache_read_input_tokens == 1280
        assert r_auto.stats["prefix_cache_hit"] is True
        assert r_auto.stats["sparse_kv"]["active"] is True

        r_dense = eng2.generate_batch(
            [p_base],
            max_tokens=6,
            use_chat_template=False,
            loop_abort=False,
            resident_weight_gib=1.0,
            use_placement_sparse=False,
        )
        assert r_dense.items[0].token_ids == cold_base.items[0].token_ids
        assert r_dense.items[0].cache_read_input_tokens == 1280
        assert r_dense.stats["prefix_cache_hit"] is True
        assert "sparse_kv" not in r_dense.stats

        # All 3 rolling caches share the exact same eager engine.prefix_tree!
        assert len(eng2._rolling_cache) >= 3
        for r_obj in eng2._rolling_cache.values():
            assert r_obj.prefix_tree is eng2.prefix_tree

    # 2c) Fresh engine reading the same sparse-captured disk checkpoints exercises B=2 shared-prefix
    # restore + sparse suffix AND B=1 handoff (`extract_b1_state` -> `continue_b1_state`).
    with FastQwen4Engine(
        model=_fresh_model(),
        tokenizer=tok,
        kv_mode="bf16",
        indexer_mode="bf16",
        prefill_chunk_size=512,
        gdn_state_mode="int8_ef4",
        load_mtp=False,
        prefix_disk_dir=disk_dir,
        prefix_disk_budget_mb=64,
        prefix_disk_min_tokens=1024,
        prefix_disk_admission_min_hits=2,
        prefix_disk_pin_sessions=True,
    ) as eng3:
        rolling_sh = FastQwen4RollingEngine(
            eng3,
            b_slots=2,
            gdn_state_mode="int8_ef4",
            prefix_tree=eng3.prefix_tree,
            prefix_disk_store=eng3.prefix_disk_store,
            resident_weight_gib=1.0,
            use_placement_sparse=True,
        )
        r_sh = rolling_sh.generate_batch(
            [p_shared_a, p_shared_b],
            max_tokens=6,
            use_chat_template=False,
            loop_abort=False,
        )
        assert r_sh.stats["sparse_kv"]["active"] is True
        assert r_sh.items[0].token_ids == cold_sh_a.items[0].token_ids
        assert r_sh.items[1].token_ids == cold_sh_b.items[0].token_ids
        assert r_sh.items[0].cache_read_input_tokens == 1024
        assert r_sh.items[1].cache_read_input_tokens == 1024
        assert r_sh.stats["prefix_reused_tokens"] == 2048
        assert r_sh.stats["prefix_cache_hit"] is True

        handoff_slots: list[int] = []

        def _handoff(re_obj: FastQwen4RollingEngine, sid: int) -> Any:
            handoff_slots.append(sid)
            b1_st = re_obj.extract_b1_state(sid)
            assert b1_st.prefix_reused_tokens == 1024
            return continue_b1_state(re_obj.engine, b1_st)

        rolling_sh._b1_handoff_fn = _handoff
        r_ho = rolling_sh.generate_batch(
            [p_shared_b],
            max_tokens=6,
            use_chat_template=False,
            loop_abort=False,
        )
        assert len(handoff_slots) == 1
        assert r_ho.stats["b1_handoffs"] == 1
        assert r_ho.stats["sparse_kv"]["active"] is True
        assert r_ho.items[0].token_ids == cold_sh_b.items[0].token_ids
        assert r_ho.items[0].cache_read_input_tokens == 1024
        assert r_ho.stats["prefix_reused_tokens"] == 1024
        assert r_ho.stats["prefix_cache_hit"] is True

    # 2d) Direct shared_qsa_snaps zero-copy attachment onto sparse BatchQSAKVCache + extract_b1_cache parity.
    pool_sp, _ = _make_pool(max_phys_pages=64, page_size_bytes=4096)
    with pool_sp:
        idx_sp = Qwen4QSAIndexer(hidden_size=64, n_heads=2, head_dim=16, block_topk=2, compress_ratio=4)
        src_qsa = BatchQSAKVCache(
            1, 64, 2, 64, 16, compress_ratio=4, dtype=mx.bfloat16, kv_mode="bf16", sparse_pool=pool_sp
        )
        k_pre = (mx.random.normal((1, 16, 2, 64)) * 0.5).astype(mx.bfloat16)
        v_pre = (mx.random.normal((1, 16, 2, 64)) * 0.5).astype(mx.bfloat16)
        ik_pre = (mx.random.normal((1, 16, 16)) * 0.5).astype(mx.bfloat16)
        src_qsa.append(k_pre, v_pre, ik_pre, indexer=idx_sp, slot_ids=(0,))
        shared_snap = src_qsa.snapshot_slot(0)
        src_qsa.close()

        dst_qsa = BatchQSAKVCache(
            2, 32, 2, 64, 16, compress_ratio=4, dtype=mx.bfloat16, kv_mode="bf16", sparse_pool=pool_sp
        )
        assert dst_qsa.attach_shared_prefix(shared_snap) == 16
        assert pool_sp.allocated_phys_pages == 0  # Shared prefix consumes 0 sparse physical pages!
        k_suf = (mx.random.normal((1, 8, 2, 64)) * 0.5).astype(mx.bfloat16)
        v_suf = (mx.random.normal((1, 8, 2, 64)) * 0.5).astype(mx.bfloat16)
        ik_suf = (mx.random.normal((1, 8, 16)) * 0.5).astype(mx.bfloat16)
        dst_qsa.append(k_suf, v_suf, ik_suf, indexer=idx_sp, slot_ids=(1,))
        assert pool_sp.allocated_phys_pages == 2  # Only 1 K+V page mapped for suffix!
        b1_out = dst_qsa.extract_b1_cache(1, 32, indexer=idx_sp)
        assert b1_out.is_placement_sparse is False
        assert b1_out.offsets[0] == 24
        k_b1, v_b1 = b1_out.dequantize_slot_kv((0,), 24)
        _assert_zero_ulp(k_b1, mx.concatenate([k_pre, k_suf], axis=1))
        _assert_zero_ulp(v_b1, mx.concatenate([v_pre, v_suf], axis=1))
        dst_qsa.close()
        assert pool_sp.allocated_phys_pages == 0

    assert created_pools and all(p.closed for p in created_pools)
