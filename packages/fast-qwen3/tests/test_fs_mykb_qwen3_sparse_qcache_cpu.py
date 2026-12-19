"""Pure-CPU unit, 0.0-ULP parity, borrow-for-disk, OOM-rollback, and engine lifecycle tests for `fs-mykb` Part A.

Tests placement-sparse `QuantizedKVCache` (`q4_quarot` & `q8`) wired into `fast-qwen3`
`GrowingKVCache` (`model.py`) and `FastQwen3Engine` (`engine.py`) under `FAST_SILICON_CPU_ONLY=1`
with a physical-page-accurate `b_h_t_d` CPU mock backend.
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
from fast_shared.sparse_kv import (
    DEFAULT_SLAB_PAGES,
    SPARSE_PAGE_SIZE_BYTES,
    SparseKvCapabilities,
    SparseKvPagePool,
)
import fast_qwen3.engine as q3_engine_mod
from fast_qwen3.engine import (
    FastQwen3Engine,
    estimate_qwen3_resident_model_and_runtime_bytes,
    recommended_qwen3_quant_sparse_kv_budget_bytes,
)
from fast_qwen3.model import (
    FastQwen3Model,
    GrowingKVCache,
    close_hybrid_cache,
    compact_hybrid_cache,
    iter_qwen3_sparse_caches,
    restore_hybrid_cache,
    snapshot_hybrid_cache,
)

from test_fast_qwen3_cpu import (
    _make_synthetic_qwen3_weights,
    _make_tiny_byte_tokenizer,
    _small_dense_cfg,
)


@pytest.fixture(autouse=True)
def _cpu_device():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    skv.reset_sparse_kv_probe_cache()
    mx.random.seed(73)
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


def _arr_to_raw_u8(arr: mx.array, dtype_name: str) -> np.ndarray:
    if dtype_name in ("bfloat16", "float16"):
        raw = np.ascontiguousarray(np.asarray(arr.view(mx.uint16)))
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
    return mx.array(arr_np, dtype=_MX_DTYPES[dtype_name])


class _CountingLock:
    """Wrapper around a real RLock that counts lock acquisitions (for O(1) fast-path verification)."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.acquire_count: int = 0

    def __enter__(self) -> Any:
        self.acquire_count += 1
        return self._inner.__enter__()

    def __exit__(self, *args: Any) -> Any:
        return self._inner.__exit__(*args)


class _MlxPhysicalPageBHTDMockBackend:
    """Physical-page-accurate CPU mock of `_fast_sparse_kv_ext` supporting `b_h_t_d` layout.

    Enforces mapped-page writes, true physical-page indirection (`v2p`), aliasing + CoW,
    fresh `mx.array` outputs on scatter/alias_fence, and optional injected `map_pages` failure.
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
        self.fail_map_exc_cls: type[BaseException] = RuntimeError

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
        return bid, 0, 0x300000 + bid * 0x1000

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
        self,
        ctx_ptr: int,
        buf_id: int,
        vp: Sequence[int],
        pp: Sequence[int],
        sync_mode: int,
    ) -> None:
        self.map_calls += 1
        if self.fail_map_call is not None and self.map_calls == self.fail_map_call:
            raise self.fail_map_exc_cls(f"Injected map_pages failure #{self.map_calls}")
        c = self._ctxs[ctx_ptr]
        vb = c["vbufs"][int(buf_id)]
        sp = c["slab_pages"]
        for v, p in zip(vp, pp):
            vi, pi = int(v), int(p)
            assert 0 <= vi < vb["n_pages"], f"vpage {vi} out of range {vb['n_pages']}"
            assert 0 <= pi < c["max_phys_pages"], f"ppage {pi} out of range {c['max_phys_pages']}"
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

    def alias_fence(
        self, ctx_ptr: int, k_buf: mx.array, v_buf: mx.array
    ) -> tuple[mx.array, mx.array]:
        self.alias_fences += 1
        k_ctx, k_bid = self._arr_to_buf[id(k_buf)]
        v_ctx, v_bid = self._arr_to_buf[id(v_buf)]
        return self._materialize_vbuf(k_ctx, k_bid), self._materialize_vbuf(v_ctx, v_bid)

    def alias_fence_eager(self, ctx_ptr: int) -> None:
        self.alias_fences += 1

    def _write_bytes_to_vbuf(
        self, ctx_ptr: int, buf_id: int, byte_offset: int, payload: np.ndarray
    ) -> None:
        c = self._ctxs[ctx_ptr]
        vb = c["vbufs"][buf_id]
        pg = self._page_size_bytes
        pos = int(byte_offset)
        cur = 0
        total = int(payload.size)
        while cur < total:
            vp = pos // pg
            off = pos % pg
            take = min(total - cur, pg - off)
            assert vp in vb["v2p"], f"Write fault to unmapped virtual page {vp} on buf {buf_id}"
            pp = vb["v2p"][vp]
            c["phys_mem"][pp, off : off + take] = payload[cur : cur + take]
            pos += take
            cur += take

    def _scatter_into_bhtd(
        self,
        dst_arr: mx.array,
        src_arr: mx.array,
        slot_ids: Sequence[int],
        start_pos: int,
        valid_lens: Sequence[int] | None,
    ) -> mx.array:
        ctx_ptr, buf_id = self._arr_to_buf[id(dst_arr)]
        vb = self._ctxs[ctx_ptr]["vbufs"][buf_id]
        b_slots, n_kv, cap_aligned, width = vb["shape"]
        dtype_name = vb["dtype_name"]
        elem_size = np.dtype(_NP_RAW_DTYPES[dtype_name]).itemsize
        tok_bytes = width * elem_size
        head_bytes = cap_aligned * tok_bytes
        slot_bytes = n_kv * head_bytes

        src_u8 = _arr_to_raw_u8(src_arr, dtype_name).reshape(
            len(slot_ids), n_kv, int(src_arr.shape[2]), tok_bytes
        )
        s_len = int(src_arr.shape[2])
        for row_i, sid in enumerate(slot_ids):
            assert 0 <= sid < b_slots
            vi = s_len if valid_lens is None else int(valid_lens[row_i])
            if vi <= 0:
                continue
            for h in range(n_kv):
                base_off = sid * slot_bytes + h * head_bytes + int(start_pos) * tok_bytes
                seg = src_u8[row_i, h, :vi, :].reshape(-1)
                self._write_bytes_to_vbuf(ctx_ptr, buf_id, base_off, seg)
        return self._materialize_vbuf(ctx_ptr, buf_id)

    def scatter_prefill(
        self,
        k_dst: mx.array,
        v_dst: mx.array,
        k_src: mx.array,
        v_src: mx.array | None,
        slot_ids: Any,
        start_pos: int,
        valid_lens: Any = None,
        src_is_bthd: bool = False,
        dst_is_bhtd: bool = True,
        single_buffer: bool = False,
    ) -> tuple[mx.array, mx.array | None]:
        assert dst_is_bhtd and not src_is_bthd and not single_buffer
        self.scatter_prefill_calls += 1
        sids = [int(x) for x in (slot_ids.tolist() if hasattr(slot_ids, "tolist") else slot_ids)]
        vlens = (
            None
            if valid_lens is None
            else [int(x) for x in (valid_lens.tolist() if hasattr(valid_lens, "tolist") else valid_lens)]
        )
        k_out = self._scatter_into_bhtd(k_dst, k_src, sids, int(start_pos), vlens)
        assert v_src is not None
        v_out = self._scatter_into_bhtd(v_dst, v_src, sids, int(start_pos), vlens)
        return k_out, v_out


def _make_pool(
    *,
    max_phys_pages: int = 256,
    page_size_bytes: int = 4096,
    deferred_unmap_low_watermark: int = 0,
) -> tuple[_MlxPhysicalPageBHTDMockBackend, SparseKvPagePool]:
    backend = _MlxPhysicalPageBHTDMockBackend(page_size_bytes=page_size_bytes)
    pool = SparseKvPagePool(
        max_phys_pages=max_phys_pages,
        backend=backend,
        deferred_unmap_low_watermark=deferred_unmap_low_watermark,
    )
    return backend, pool


def _tiny_qwen3_engine_fixture(tmp_path: Path, *, seed: int = 73) -> tuple[FastQwen3Model, Any]:
    tok = _make_tiny_byte_tokenizer(tmp_path)
    cfg = _small_dense_cfg(vocab_size=tok.vocab_size, tie=True)
    w = _make_synthetic_qwen3_weights(cfg, seed=seed, include_mtp=False)
    model = FastQwen3Model(cfg, w)
    return model, tok


def test_growing_kv_cache_default_off_and_validation_cpu() -> None:
    """Default `sparse_pool=None` keeps dense behavior; mismatched/invalid sparse args fail closed."""
    backend, pool = _make_pool(max_phys_pages=64)
    try:
        for mode in ("bf16", "q8", "q4_quarot"):
            c = GrowingKVCache(step=64, kv_i8=mode)
            assert not c.is_placement_sparse
            assert c.sparse_pool is None
            assert c.sparse_capacity is None
            assert not c.closed
            c.close()
            assert c.closed
            c.close()  # idempotent

        with pytest.raises(ValueError, match="together"):
            GrowingKVCache(kv_i8="q8", sparse_pool=pool)
        with pytest.raises(ValueError, match="together"):
            GrowingKVCache(kv_i8="q8", sparse_capacity=128)
        with pytest.raises(TypeError, match="SparseKvPagePool"):
            GrowingKVCache(kv_i8="q8", sparse_pool="not_a_pool", sparse_capacity=128)  # type: ignore[arg-type]
        for bad_cap in (0, -8, True, 12.5):
            with pytest.raises(ValueError, match="positive integer"):
                GrowingKVCache(kv_i8="q8", sparse_pool=pool, sparse_capacity=bad_cap)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="requires quantized"):
            GrowingKVCache(kv_i8="bf16", sparse_pool=pool, sparse_capacity=128)

        c_sp = GrowingKVCache(kv_i8="q4_quarot", sparse_pool=pool, sparse_capacity=256)
        assert c_sp.is_placement_sparse
        assert c_sp.sparse_pool is pool
        assert c_sp.sparse_capacity == 256
        c_sp.close()
        assert c_sp.closed
        with pytest.raises(RuntimeError, match="closed"):
            c_sp.ensure_mapped(0, 1)
        with pytest.raises(RuntimeError, match="closed"):
            c_sp.reset()
        with pytest.raises(RuntimeError, match="closed"):
            c_sp.extract_chunk_payload(0, 1)
    finally:
        pool.close()
        assert backend.scatter_prefill_calls == 0


@pytest.mark.parametrize("kv_mode,kv_bf16_window", [("q4_quarot", True), ("q4_quarot", False), ("q8", False)])
@pytest.mark.parametrize("batch_size", [1, 4])
def test_growing_kv_cache_sparse_vs_dense_zero_ulp_parity_cpu(
    kv_mode: str,
    kv_bf16_window: bool,
    batch_size: int,
) -> None:
    """0.0 ULP exact bit-for-bit parity between dense and placement-sparse `GrowingKVCache` across prefill + decode."""
    mx.random.seed(101 + batch_size * 17 + (0 if kv_mode == "q4_quarot" else 3))
    h_q = 4
    h_kv = 2
    d_head = 128
    scale = 1.0 / (d_head**0.5)
    prefill_len = 80
    decode_steps = 44
    sparse_cap = 512

    backend, pool = _make_pool(max_phys_pages=512, page_size_bytes=4096)
    try:
        dense = GrowingKVCache(step=64, kv_i8=kv_mode, kv_bf16_window=kv_bf16_window)
        sparse = GrowingKVCache(
            step=64,
            kv_i8=kv_mode,
            kv_bf16_window=kv_bf16_window,
            sparse_pool=pool,
            sparse_capacity=sparse_cap,
        )
        try:
            q_pf = (mx.random.normal((batch_size, h_q, prefill_len, d_head)) * 0.25).astype(mx.bfloat16)
            k_pf = (mx.random.normal((batch_size, h_kv, prefill_len, d_head)) * 0.25).astype(mx.bfloat16)
            v_pf = (mx.random.normal((batch_size, h_kv, prefill_len, d_head)) * 0.25).astype(mx.bfloat16)

            out_d_pf = dense.attend(q_pf, k_pf, v_pf, scale=scale, mask="causal")
            out_s_pf = sparse.attend(q_pf, k_pf, v_pf, scale=scale, mask="causal")
            mx.eval(out_d_pf, out_s_pf)
            assert np.array_equal(
                np.asarray(out_d_pf.astype(mx.float32)),
                np.asarray(out_s_pf.astype(mx.float32)),
            )
            assert sparse.offset == dense.offset == prefill_len
            assert pool.allocated_phys_pages > 0
            assert backend.scatter_prefill_calls > 0

            for _step in range(decode_steps):
                q_s = (mx.random.normal((batch_size, h_q, 1, d_head)) * 0.25).astype(mx.bfloat16)
                k_s = (mx.random.normal((batch_size, h_kv, 1, d_head)) * 0.25).astype(mx.bfloat16)
                v_s = (mx.random.normal((batch_size, h_kv, 1, d_head)) * 0.25).astype(mx.bfloat16)
                od = dense.attend(q_s, k_s, v_s, scale=scale, mask="causal")
                os_ = sparse.attend(q_s, k_s, v_s, scale=scale, mask="causal")
                mx.eval(od, os_)
                assert np.array_equal(
                    np.asarray(od.astype(mx.float32)),
                    np.asarray(os_.astype(mx.float32)),
                )

            assert sparse.offset == dense.offset == prefill_len + decode_steps
            assert sparse.allocated_nbytes() > 0
            # Verify sparse physical mapping is strictly smaller than full virtual reservation for 512 cap.
            assert sparse._qcache is not None and sparse._qcache._sparse is not None
            virt_total = sum(p.virtual_reserved_bytes for p in sparse._qcache._sparse.planes)
            phys_total = sum(p.physical_mapped_bytes() for p in sparse._qcache._sparse.planes)
            assert 0 < phys_total < virt_total
        finally:
            sparse.close()
            dense.close()
        assert pool.allocated_phys_pages == 0
    finally:
        pool.close()


def test_growing_kv_cache_ensure_mapped_scalar_int_fast_path_zero_locks_cpu() -> None:
    """`ensure_mapped` collapses uniform `list`/`tuple` spans to scalar `int` -> 0 `pool._lock` hits on warm steps."""
    mx.random.seed(211)
    b = 4
    h_q = 4
    h_kv = 2
    d_head = 128
    scale = 1.0 / (d_head**0.5)

    _, pool = _make_pool(max_phys_pages=256, page_size_bytes=4096)
    counting_lock = _CountingLock(pool._lock)
    pool._lock = counting_lock  # type: ignore[assignment]
    try:
        cache = GrowingKVCache(step=64, kv_i8="q8", sparse_pool=pool, sparse_capacity=512)
        try:
            k0 = (mx.random.normal((b, h_kv, 8, d_head)) * 0.2).astype(mx.bfloat16)
            v0 = (mx.random.normal((b, h_kv, 8, d_head)) * 0.2).astype(mx.bfloat16)
            cache._write_bf16(k0, v0)
            assert cache.offset == 8

            # Warm checks inside the already-mapped page (tpp=32 for q8 d=128 at 4096B pages):
            # scalar int, list of uniform ints, and tuple of uniform ints MUST all hit O(1) with 0 lock acquisitions!
            locks_before = counting_lock.acquire_count
            assert cache.ensure_mapped(8, 1) == 0
            assert cache.ensure_mapped([8, 8, 8, 8], [1, 1, 1, 1]) == 0
            assert cache.ensure_mapped((8, 8, 8, 8), (4, 4, 4, 4), slot_ids=(0, 1, 2, 3)) == 0
            assert counting_lock.acquire_count == locks_before

            # Warm decode steps inside the same page MUST hit O(1) writable window with 0 ensure_mapped slow-path locks!
            # (Only scatter_prefill's 3 pool._lock + 1 has_uncommitted_fence check = 4 locks/step occur; 0 map-lock calls!)
            assert cache._qcache is not None and cache._qcache._sparse is not None
            map_slow_locks = [0]
            orig_ensure_fns = []
            for plane in cache._qcache._sparse.planes:
                orig_fn = plane.ensure_mapped_batch_for_write
                orig_ensure_fns.append((plane, orig_fn))

                def _wrapped(
                    slot_ids: Any,
                    start_positions: Any,
                    s_len: Any,
                    *,
                    deferred_fence: bool = False,
                    _orig: Any = orig_fn,
                ) -> int:
                    before = counting_lock.acquire_count
                    res = _orig(slot_ids, start_positions, s_len, deferred_fence=deferred_fence)
                    map_slow_locks[0] += counting_lock.acquire_count - before
                    return res

                plane.ensure_mapped_batch_for_write = _wrapped  # type: ignore[method-assign]

            try:
                for _ in range(10):
                    q_s = (mx.random.normal((b, h_q, 1, d_head)) * 0.2).astype(mx.bfloat16)
                    k_s = (mx.random.normal((b, h_kv, 1, d_head)) * 0.2).astype(mx.bfloat16)
                    v_s = (mx.random.normal((b, h_kv, 1, d_head)) * 0.2).astype(mx.bfloat16)
                    out = cache.attend(q_s, k_s, v_s, scale=scale, mask="causal")
                    mx.eval(out)
                assert map_slow_locks[0] == 0
            finally:
                for plane, orig_fn in orig_ensure_fns:
                    plane.ensure_mapped_batch_for_write = orig_fn  # type: ignore[method-assign]

            # Out-of-bounds span raises ValueError without mutating mappings.
            with pytest.raises(ValueError, match="exceeds sparse capacity"):
                cache.ensure_mapped(500, 32)
        finally:
            cache.close()
        assert pool.allocated_phys_pages == 0
    finally:
        pool.close()


@pytest.mark.parametrize("kv_mode", ["q4_quarot", "q8"])
def test_growing_kv_cache_borrow_for_disk_always_detach_copies_cpu(kv_mode: str) -> None:
    """`extract_chunk_payload(..., borrow_for_disk=True)` and `snapshot_hybrid_cache(..., borrow_for_disk=True)` ALWAYS detach-copy."""
    mx.random.seed(307)
    h_kv = 2
    d_head = 128
    n_tok = 96

    backend, pool = _make_pool(max_phys_pages=256, page_size_bytes=4096)
    try:
        dense = GrowingKVCache(step=64, kv_i8=kv_mode)
        sparse = GrowingKVCache(step=64, kv_i8=kv_mode, sparse_pool=pool, sparse_capacity=512)
        k_in = (mx.random.normal((1, h_kv, n_tok, d_head)) * 0.25).astype(mx.bfloat16)
        v_in = (mx.random.normal((1, h_kv, n_tok, d_head)) * 0.25).astype(mx.bfloat16)
        dense._write_bf16(k_in, v_in)
        sparse._write_bf16(k_in, v_in)

        dense_chunk = dense.extract_chunk_payload(0, n_tok, borrow_for_disk=True)
        sparse_chunk = sparse.extract_chunk_payload(0, n_tok, borrow_for_disk=True)
        dense_snap = snapshot_hybrid_cache([1, 2, 3], [dense], borrow_for_disk=True)
        sparse_snap = snapshot_hybrid_cache([1, 2, 3], [sparse], borrow_for_disk=True)

        # Verify ZERO sparse buffer arrays escaped into extracted chunk or HybridPrefixSnapshot.
        def _collect_arrays(obj: Any, out: list[mx.array]) -> None:
            if isinstance(obj, mx.array):
                out.append(obj)
            elif isinstance(obj, (tuple, list)):
                for x in obj:
                    _collect_arrays(x, out)

        extracted_arrs: list[mx.array] = []
        _collect_arrays(sparse_chunk, extracted_arrs)
        _collect_arrays(sparse_snap.layer_states, extracted_arrs)
        assert len(extracted_arrs) >= 6
        assert sparse._qcache is not None and sparse._qcache._sparse is not None
        sparse_arr_ids = {id(a) for a in sparse._qcache._sparse.arrays()} | set(backend._arr_to_buf.keys())
        for arr in extracted_arrs:
            assert id(arr) not in sparse_arr_ids

        # Now mutate, reset, close sparse cache AND destroy the entire sparse pool!
        sparse.reset()
        assert pool.allocated_phys_pages == 0
        sparse.close()
        pool.close()

        # Detached payloads and snapshots MUST remain 100% readable & bit-for-bit identical to dense!
        restored_d = GrowingKVCache(step=64, kv_i8=kv_mode)
        restored_s = GrowingKVCache(step=64, kv_i8=kv_mode)
        restored_d.append_chunk_payloads([dense_chunk])
        restored_s.append_chunk_payloads([sparse_chunk])
        kd, vd = restored_d._qcache.fetch_dequantized(out_dtype=mx.bfloat16)  # type: ignore[union-attr]
        ks, vs = restored_s._qcache.fetch_dequantized(out_dtype=mx.bfloat16)  # type: ignore[union-attr]
        mx.eval(kd, vd, ks, vs)
        assert np.array_equal(np.asarray(kd.astype(mx.float32)), np.asarray(ks.astype(mx.float32)))
        assert np.array_equal(np.asarray(vd.astype(mx.float32)), np.asarray(vs.astype(mx.float32)))

        # Also verify restore_hybrid_cache from detached snapshot into a brand-new sparse pool!
        _, pool2 = _make_pool(max_phys_pages=256, page_size_bytes=4096)
        try:
            r_list_d = restore_hybrid_cache(dense_snap, batch_size=1, kv_step=64, kv_i8=kv_mode)
            r_list_s = restore_hybrid_cache(
                sparse_snap, batch_size=1, kv_step=64, kv_i8=kv_mode, sparse_pool=pool2, sparse_capacity=512
            )
            try:
                assert isinstance(r_list_s[0], GrowingKVCache) and r_list_s[0].is_placement_sparse
                kd2, vd2 = r_list_d[0]._qcache.fetch_dequantized(out_dtype=mx.bfloat16)  # type: ignore[union-attr]
                ks2, vs2 = r_list_s[0]._qcache.fetch_dequantized(out_dtype=mx.bfloat16)  # type: ignore[union-attr]
                mx.eval(kd2, vd2, ks2, vs2)
                assert np.array_equal(np.asarray(kd2.astype(mx.float32)), np.asarray(ks2.astype(mx.float32)))
                assert np.array_equal(np.asarray(vd2.astype(mx.float32)), np.asarray(vs2.astype(mx.float32)))
            finally:
                close_hybrid_cache(r_list_s)
                close_hybrid_cache(r_list_d)
            assert pool2.allocated_phys_pages == 0
        finally:
            pool2.close()
        dense.close()
    finally:
        if not pool.closed:
            pool.close()


def test_growing_kv_cache_trim_rewind_reset_and_compact_lifecycle_cpu() -> None:
    """`trim`, `rewind_to`, `reset`, and `compact_hybrid_cache` reclaim sparse pages cleanly with 0.0 ULP parity."""
    mx.random.seed(401)
    h_q = 4
    h_kv = 2
    d_head = 128
    scale = 1.0 / (d_head**0.5)

    backend, pool = _make_pool(max_phys_pages=512, page_size_bytes=4096)
    try:
        # 1) Multi-page write, intra-page trim (0 unmap), deep rewind (reclaims trailing pages), full rewind (0 pages)
        cache = GrowingKVCache(step=64, kv_i8="q8", sparse_pool=pool, sparse_capacity=512)
        k_in = (mx.random.normal((1, h_kv, 96, d_head)) * 0.25).astype(mx.bfloat16)
        v_in = (mx.random.normal((1, h_kv, 96, d_head)) * 0.25).astype(mx.bfloat16)
        cache._write_bf16(k_in, v_in)
        pages_at_96 = pool.allocated_phys_pages
        assert pages_at_96 > 0

        # Small intra-page trim (96 -> 92 still inside page 2 [64, 96) for q8 d=128 tpp=32) => 0 unmaps!
        unmaps_before = backend.unmap_calls
        assert cache.trim(4) == 4
        assert cache.offset == 92
        assert backend.unmap_calls == unmaps_before
        assert pool.allocated_phys_pages == pages_at_96

        # Deep rewind (92 -> 20 crosses page boundaries 64 and 32) => unmaps trailing word pages!
        cache.rewind_to(20)
        assert cache.offset == 20
        assert pool.allocated_phys_pages < pages_at_96
        assert pool.allocated_phys_pages > 0

        # Full rewind via offset setter (20 -> 0) => all pages unmapped!
        cache.offset = 0
        assert cache.offset == 0
        assert pool.allocated_phys_pages == 0

        # 2) reset() keeps cache reusable even across batch size change (B=1 -> B=4), 0.0 ULP vs dense!
        cache.reset()
        assert not cache.closed
        dense_b4 = GrowingKVCache(step=64, kv_i8="q8")
        q_b4 = (mx.random.normal((4, h_q, 40, d_head)) * 0.2).astype(mx.bfloat16)
        k_b4 = (mx.random.normal((4, h_kv, 40, d_head)) * 0.2).astype(mx.bfloat16)
        v_b4 = (mx.random.normal((4, h_kv, 40, d_head)) * 0.2).astype(mx.bfloat16)
        od_b4 = dense_b4.attend(q_b4, k_b4, v_b4, scale=scale, mask="causal")
        os_b4 = cache.attend(q_b4, k_b4, v_b4, scale=scale, mask="causal")
        mx.eval(od_b4, os_b4)
        assert np.array_equal(np.asarray(od_b4.astype(mx.float32)), np.asarray(os_b4.astype(mx.float32)))
        pages_b4 = pool.allocated_phys_pages

        # 3) Active-row compaction B=4 -> B=2 keeps [0, 2] bit-for-bit identical and frees 50% of pages!
        compact_hybrid_cache([dense_b4], [0, 2])
        compact_hybrid_cache([cache], [0, 2])
        assert pool.allocated_phys_pages == pages_b4 // 2

        q_b2 = (mx.random.normal((2, h_q, 1, d_head)) * 0.2).astype(mx.bfloat16)
        k_b2 = (mx.random.normal((2, h_kv, 1, d_head)) * 0.2).astype(mx.bfloat16)
        v_b2 = (mx.random.normal((2, h_kv, 1, d_head)) * 0.2).astype(mx.bfloat16)
        od_b2 = dense_b4.attend(q_b2, k_b2, v_b2, scale=scale, mask="causal")
        os_b2 = cache.attend(q_b2, k_b2, v_b2, scale=scale, mask="causal")
        mx.eval(od_b2, os_b2)
        assert np.array_equal(np.asarray(od_b2.astype(mx.float32)), np.asarray(os_b2.astype(mx.float32)))

        close_hybrid_cache([cache])
        dense_b4.close()
        assert pool.allocated_phys_pages == 0
    finally:
        pool.close()


def test_growing_kv_cache_oom_and_exception_cleanup_cpu() -> None:
    """Mid-plane OOM on initial write, subsequent page growth, ragged write, and restore_hybrid_cache leaks 0 pages."""
    mx.random.seed(509)
    h_q = 2
    h_kv = 1
    d_head = 64
    scale = 1.0 / (d_head**0.5)

    # 1) Initial write OOM: 1 head, 3 planes, K+V = 6 pages for 1 slot; max_phys_pages=4 OOMs mid-plane!
    _, pool_tiny = _make_pool(max_phys_pages=4, page_size_bytes=4096)
    try:
        for mode in ("q8", "q4_quarot"):
            c = GrowingKVCache(step=64, kv_i8=mode, sparse_pool=pool_tiny, sparse_capacity=256)
            k_big = (mx.random.normal((1, h_kv, 72, d_head)) * 0.2).astype(mx.bfloat16)
            v_big = (mx.random.normal((1, h_kv, 72, d_head)) * 0.2).astype(mx.bfloat16)
            with pytest.raises(MemoryError):
                c._write_bf16(k_big, v_big)
            assert c.offset == 0
            assert c._qcache is not None
            assert c._qcache.n_sealed == 0 and c._qcache.sink_len == 0 and c._qcache.hot_len == 0
            assert c._qcache._sparse is None
            assert pool_tiny.allocated_phys_pages == 0
            c.close()
    finally:
        pool_tiny.close()

    # 2) Subsequent page-crossing mid-plane OOM: budget fits 1st write (6 pages for B=1, h_kv=1),
    #    but NOT 2nd word page (would need 8 pages; max_phys_pages=7 lets K map or fails on V/plane1 -> rolls back!).
    #    For q8 d=64 at 4096B page: words=16 uint32=64B/tok -> words_tpp=64; meta=1 bf16=2B/tok -> meta_tpp=2048.
    backend_grow, pool_grow = _make_pool(max_phys_pages=7, page_size_bytes=4096)
    try:
        c = GrowingKVCache(step=64, kv_i8="q8", sparse_pool=pool_grow, sparse_capacity=256)
        k1 = (mx.random.normal((1, h_kv, 40, d_head)) * 0.2).astype(mx.bfloat16)
        v1 = (mx.random.normal((1, h_kv, 40, d_head)) * 0.2).astype(mx.bfloat16)
        c._write_bf16(k1, v1)
        assert c.offset == 40
        live_before = pool_grow.allocated_phys_pages
        assert live_before == 6
        k_before, v_before = c._qcache.fetch_dequantized(out_dtype=mx.bfloat16)  # type: ignore[union-attr]
        mx.eval(k_before, v_before)

        # Crossing token 64 requires 2 more pages on words plane (total 8 > 7) -> MemoryError!
        q2 = (mx.random.normal((1, h_q, 32, d_head)) * 0.2).astype(mx.bfloat16)
        k2 = (mx.random.normal((1, h_kv, 32, d_head)) * 0.2).astype(mx.bfloat16)
        v2 = (mx.random.normal((1, h_kv, 32, d_head)) * 0.2).astype(mx.bfloat16)
        with pytest.raises(MemoryError):
            c.attend(q2, k2, v2, scale=scale, mask="causal")
        assert c.offset == 40
        assert pool_grow.allocated_phys_pages == live_before
        k_after, v_after = c._qcache.fetch_dequantized(out_dtype=mx.bfloat16)  # type: ignore[union-attr]
        mx.eval(k_after, v_after)
        assert np.array_equal(np.asarray(k_before.astype(mx.float32)), np.asarray(k_after.astype(mx.float32)))
        assert np.array_equal(np.asarray(v_before.astype(mx.float32)), np.asarray(v_after.astype(mx.float32)))

        c.close()
        assert pool_grow.allocated_phys_pages == 0
    finally:
        pool_grow.close()

    # 2b) Injected mid-plane RuntimeError during ensure_mapped (plane 0 maps, plane 1 fails -> rolls back plane 0!).
    backend_mid, pool_mid = _make_pool(max_phys_pages=32, page_size_bytes=4096)
    try:
        c_m = GrowingKVCache(step=64, kv_i8="q8", sparse_pool=pool_mid, sparse_capacity=256)
        k1 = (mx.random.normal((1, h_kv, 40, d_head)) * 0.2).astype(mx.bfloat16)
        v1 = (mx.random.normal((1, h_kv, 40, d_head)) * 0.2).astype(mx.bfloat16)
        c_m._write_bf16(k1, v1)
        live_m0 = pool_mid.allocated_phys_pages
        assert live_m0 == 6
        # Crossing token 64 maps plane 0 (K + V = 2 map_pages calls); fail on the 2nd map_pages call!
        backend_mid.fail_map_call = backend_mid.map_calls + 2
        with pytest.raises(RuntimeError, match="Injected map_pages failure"):
            c_m.ensure_mapped(64, 8)
        assert pool_mid.allocated_phys_pages == live_m0
        backend_mid.fail_map_call = None
        c_m.close()
        assert pool_mid.allocated_phys_pages == 0
    finally:
        pool_mid.close()

    # 3) Ragged valid_lengths OOM on B=2 (fits 1 slot = 6 pages, OOMs on 2 slots = 12 pages)
    _, pool_rag = _make_pool(max_phys_pages=8, page_size_bytes=4096)
    try:
        c_r = GrowingKVCache(step=64, kv_i8="q8", sparse_pool=pool_rag, sparse_capacity=128)
        q_r = (mx.random.normal((2, h_q, 4, d_head)) * 0.2).astype(mx.bfloat16)
        k_r = (mx.random.normal((2, h_kv, 4, d_head)) * 0.2).astype(mx.bfloat16)
        v_r = (mx.random.normal((2, h_kv, 4, d_head)) * 0.2).astype(mx.bfloat16)
        out_r = c_r.attend(q_r, k_r, v_r, scale=scale, mask="causal", valid_lengths=[4, 0])
        mx.eval(out_r)
        assert pool_rag.allocated_phys_pages == 6
        with pytest.raises(MemoryError):
            c_r.attend(q_r, k_r, v_r, scale=scale, mask="causal", valid_lengths=[4, 4])
        assert pool_rag.allocated_phys_pages == 6
        c_r.close()
        assert pool_rag.allocated_phys_pages == 0
    finally:
        pool_rag.close()

    # 4) restore_hybrid_cache mid-layer OOM closes already-restored layers (live_after == 0)!
    _, pool_rest = _make_pool(max_phys_pages=8, page_size_bytes=4096)
    try:
        d0 = GrowingKVCache(step=64, kv_i8="q8")
        d1 = GrowingKVCache(step=64, kv_i8="q8")
        kx = (mx.random.normal((1, h_kv, 16, d_head)) * 0.2).astype(mx.bfloat16)
        vx = (mx.random.normal((1, h_kv, 16, d_head)) * 0.2).astype(mx.bfloat16)
        d0._write_bf16(kx, vx)
        d1._write_bf16(kx, vx)
        snap = snapshot_hybrid_cache([1, 2], [d0, d1])
        # Layer 0 needs 6 pages (succeeds), layer 1 needs 6 more (12 > 8 -> MemoryError!)
        with pytest.raises(MemoryError):
            restore_hybrid_cache(
                snap, batch_size=1, kv_step=64, kv_i8="q8", sparse_pool=pool_rest, sparse_capacity=128
            )
        assert pool_rest.allocated_phys_pages == 0
    finally:
        pool_rest.close()


def test_two_cap_and_resident_weight_fail_closed_budget_sizing_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two-Cap resident-weight budget sizing NEVER coerces `None -> 0.0` and fails closed under offload/tight UMA."""
    # 1) Unmeasurable model MUST return None, NEVER 0.
    monkeypatch.setattr(mx, "get_active_memory", lambda: 0, raising=False)
    assert estimate_qwen3_resident_model_and_runtime_bytes(None) is None
    empty_model = SimpleNamespace(parameters=lambda: {}, cfg=None, layers=())
    assert estimate_qwen3_resident_model_and_runtime_bytes(empty_model) is None

    # 2) Passing model_and_runtime_bytes=None MUST fail closed with MemoryError (never 0.0 overshoot!).
    with pytest.raises(MemoryError, match="fail-closed"):
        recommended_qwen3_quant_sparse_kv_budget_bytes(
            n_full_layers=8,
            b_slots=4,
            cap=32768,
            n_kv=4,
            head_dim=256,
            kv_mode="q4_quarot",
            host_ram_bytes=16 * (1 << 30),
            model_and_runtime_bytes=None,
        )

    # 3) Cold-expert offload with empty parameters() still uses conservative cfg floor (never 0!).
    offload_cfg = SimpleNamespace(
        hidden_size=2048,
        num_hidden_layers=40,
        vocab_size=248320,
        intermediate_size=512,
        num_experts=256,
        moe_intermediate_size=512,
        shared_expert_intermediate_size=512,
        tie_word_embeddings=False,
    )
    offload_model = SimpleNamespace(
        parameters=lambda: {},
        cfg=offload_cfg,
        layers=(),
        _cold_expert_offload_ratio=0.5,
    )
    est_offload = estimate_qwen3_resident_model_and_runtime_bytes(offload_model, b_slots=4)
    assert est_offload is not None and est_offload > (4 << 30)

    # 4) Two-Cap binding ceiling on 16 GB: wired_cap = int(0.72 * 16 GiB) < decimal_cap (0.78 * 16 GB).
    host_16g = 16 * (1 << 30)
    wired_16g = int(0.72 * host_16g)
    model_10g = 10 * (1 << 30)
    budget_16g = recommended_qwen3_quant_sparse_kv_budget_bytes(
        n_full_layers=8,
        b_slots=8,
        cap=65536,
        n_kv=4,
        head_dim=256,
        kv_mode="q4_quarot",
        host_ram_bytes=host_16g,
        model_and_runtime_bytes=model_10g,
    )
    assert 0 < budget_16g <= (wired_16g - model_10g)
    assert budget_16g % SPARSE_PAGE_SIZE_BYTES == 0

    # Tight wired_limit_bytes binds over decimal cap and fails closed when headroom < min_pages.
    with pytest.raises(MemoryError, match="Two-Cap"):
        recommended_qwen3_quant_sparse_kv_budget_bytes(
            n_full_layers=8,
            b_slots=4,
            cap=32768,
            n_kv=4,
            head_dim=256,
            kv_mode="q4_quarot",
            host_ram_bytes=host_16g,
            wired_limit_bytes=model_10g + SPARSE_PAGE_SIZE_BYTES,
            model_and_runtime_bytes=model_10g,
        )


def test_fast_qwen3_engine_default_off_opt_in_and_owned_pool_lifecycle_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify `FastQwen3Engine` default-OFF, fail-closed `True`, graceful `auto`, and owned-pool `try...finally` teardown."""
    model, tok = _tiny_qwen3_engine_fixture(tmp_path, seed=61)

    # 1) Default-OFF (use_placement_sparse=False)
    eng_default = FastQwen3Engine(
        model=model, tokenizer=tok, warmup=False, prefix_cache_mb=0, kv_i8="q4_quarot", mlx_cache_limit_mb=64
    )
    try:
        assert eng_default.use_placement_sparse is False
        assert eng_default.sparse_kv_budget_bytes is None
        c_def = eng_default._make_model_cache(kv_step=128, kv_i8="q4_quarot")
        assert iter_qwen3_sparse_caches(c_def) == []
    finally:
        eng_default.close()

    # 2) Invalid arguments fail closed
    with pytest.raises(ValueError, match="use_placement_sparse"):
        FastQwen3Engine(model=model, tokenizer=tok, warmup=False, use_placement_sparse="yes")  # type: ignore[arg-type]
    for bad_b in (0, -1024, True):
        with pytest.raises(ValueError, match="sparse_kv_budget_bytes"):
            FastQwen3Engine(
                model=model, tokenizer=tok, warmup=False, sparse_kv_budget_bytes=bad_b  # type: ignore[arg-type]
            )

    # 3) On CPU without injected sparse_pool: True fails closed, "auto" falls back gracefully to dense.
    with pytest.raises(RuntimeError, match="Placement Sparse is unavailable"):
        FastQwen3Engine(model=model, tokenizer=tok, warmup=False, use_placement_sparse=True)

    eng_auto = FastQwen3Engine(
        model=model,
        tokenizer=tok,
        warmup=False,
        prefix_cache_mb=0,
        kv_i8="q4_quarot",
        use_placement_sparse="auto",
        mlx_cache_limit_mb=64,
    )
    try:
        out_auto = eng_auto.generate("Hello auto sparse fallback", max_tokens=6, temperature=0.0, speculative=False)
        assert len(out_auto.token_ids) > 0
        assert len(eng_auto._active_sparse_pools) == 0
    finally:
        eng_auto.close()

    # 4) Engine-owned pool lifecycle via monkeypatched probe + SparseKvPagePool (verifying creation + teardown on normal & error!)
    created_pools: list[SparseKvPagePool] = []
    backend = _MlxPhysicalPageBHTDMockBackend(page_size_bytes=4096)

    def _fake_pool(*, budget_bytes: int | None = None, **kwargs: Any) -> SparseKvPagePool:
        p = SparseKvPagePool(
            max_phys_pages=512,
            backend=backend,
            deferred_unmap_low_watermark=0,
        )
        created_pools.append(p)
        return p

    monkeypatch.setattr(
        q3_engine_mod,
        "probe_sparse_kv_capabilities",
        lambda: SparseKvCapabilities(
            available=True,
            reason="cpu_mock",
            platform="darwin",
            supports_placement_sparse=True,
            same_as_default_device=True,
            page_size_bytes=4096,
            mlx_version="cpu_mock",
        ),
    )
    monkeypatch.setattr(q3_engine_mod, "SparseKvPagePool", _fake_pool)

    eng_owned = FastQwen3Engine(
        model=model,
        tokenizer=tok,
        warmup=False,
        prefix_cache_mb=0,
        max_prefix_cache_entries=0,
        kv_i8="q8",
        use_placement_sparse=True,
        sparse_kv_budget_bytes=2 * 1024 * 1024,
        mlx_cache_limit_mb=64,
    )
    try:
        # Normal generate creates an owned pool and closes it cleanly on exit!
        item = eng_owned.generate("Owned pool lifecycle check.", max_tokens=6, temperature=0.0, speculative=False)
        assert len(item.token_ids) > 0
        assert len(created_pools) == 1
        assert created_pools[0].closed
        assert created_pools[0].allocated_phys_pages == 0
        assert len(eng_owned._active_sparse_pools) == 0

        # Early break from generate_stream MUST close cache + owned pool in finally!
        gen = eng_owned.generate_stream("Stream early abort check.", max_tokens=16, temperature=0.0, speculative=False)
        first_chunk = next(gen)
        assert first_chunk is not None
        gen.close()
        assert len(created_pools) == 2
        assert created_pools[1].closed
        assert created_pools[1].allocated_phys_pages == 0
        assert len(eng_owned._active_sparse_pools) == 0

        # Mid-decode exception MUST close cache + owned pool cleanly!
        orig_fwd = model.forward_hidden
        call_n = [0]

        def _boom_on_step2(*args: Any, **kwargs: Any) -> mx.array:
            call_n[0] += 1
            if call_n[0] == 2:
                raise RuntimeError("injected decode boom")
            return orig_fwd(*args, **kwargs)

        monkeypatch.setattr(model, "forward_hidden", _boom_on_step2)
        with pytest.raises(RuntimeError, match="injected decode boom"):
            eng_owned.generate("Exception cleanup test.", max_tokens=8, temperature=0.0, speculative=False)
        assert len(created_pools) == 3
        assert created_pools[2].closed
        assert created_pools[2].allocated_phys_pages == 0
        assert len(eng_owned._active_sparse_pools) == 0
    finally:
        eng_owned.close()


@pytest.mark.parametrize("kv_mode", ["q4_quarot", "q8"])
def test_fast_qwen3_engine_e2e_parity_b1_b4_thinking_logits_and_prefix_disk_cpu(
    tmp_path: Path, kv_mode: str
) -> None:
    """End-to-end `FastQwen3Engine` dense vs placement-sparse parity across B=1, B=4, thinking, first_token_logits, & PrefixDiskStore."""
    model, tok = _tiny_qwen3_engine_fixture(tmp_path, seed=83)
    backend, pool = _make_pool(max_phys_pages=1024, page_size_bytes=4096)

    eng_dense = FastQwen3Engine(
        model=model,
        tokenizer=tok,
        warmup=False,
        prefix_cache_mb=32,
        prefix_disk_dir=tmp_path / f"disk_dense_{kv_mode}",
        prefix_disk_budget_mb=64,
        prefix_disk_min_tokens=1024,
        prefix_disk_admission_min_hits=2,
        prefix_disk_pin_sessions=True,
        max_prefix_cache_entries=4,
        kv_i8=kv_mode,
        mlx_cache_limit_mb=64,
    )
    eng_sparse = FastQwen3Engine(
        model=model,
        tokenizer=tok,
        warmup=False,
        prefix_cache_mb=32,
        prefix_disk_dir=tmp_path / f"disk_sparse_{kv_mode}",
        prefix_disk_budget_mb=64,
        prefix_disk_min_tokens=1024,
        prefix_disk_admission_min_hits=2,
        prefix_disk_pin_sessions=True,
        max_prefix_cache_entries=4,
        kv_i8=kv_mode,
        use_placement_sparse=True,
        sparse_pool=pool,
        mlx_cache_limit_mb=64,
    )

    try:
        # 1) B=1 with enable_thinking=False and enable_thinking=True
        p_b1 = "Regulatory verification clause alpha beta gamma. " * 6
        for think_flag in (False, True):
            r_d = eng_dense.generate(
                p_b1,
                max_tokens=10,
                temperature=0.0,
                speculative=False,
                enable_thinking=think_flag,
                thinking_budget_tokens=0,
            )
            r_s = eng_sparse.generate(
                p_b1,
                max_tokens=10,
                temperature=0.0,
                speculative=False,
                enable_thinking=think_flag,
                thinking_budget_tokens=0,
            )
            assert r_s.token_ids == r_d.token_ids
            assert pool.allocated_phys_pages == 0

        # 2) B=4 batched wave with shared LCP prefix + ragged suffixes (rolling=False exercises _decode_wave_batched!)
        shared_sys = "Shared compliance context block delta epsilon zeta. " * 4
        b4_prompts = [
            shared_sys + "Doc 0 short.",
            shared_sys + "Doc 1 slightly longer suffix text here.",
            shared_sys + "Doc 2 medium suffix text.",
            shared_sys + "Doc 3 longest suffix text in this ragged wave check!",
        ]
        res_d_b4 = eng_dense.generate_batch(
            b4_prompts, max_tokens=10, temperature=0.0, batch_size=4, rolling=False, speculative=False
        )
        res_s_b4 = eng_sparse.generate_batch(
            b4_prompts, max_tokens=10, temperature=0.0, batch_size=4, rolling=False, speculative=False
        )
        assert [it.token_ids for it in res_s_b4.items] == [it.token_ids for it in res_d_b4.items]
        assert pool.allocated_phys_pages == 0
        assert backend.scatter_prefill_calls > 0

        # 3) first_token_logits exact parity + zero leaked pages
        lg_d = eng_dense.first_token_logits(b4_prompts[:2], batch_size=2)
        lg_s = eng_sparse.first_token_logits(b4_prompts[:2], batch_size=2)
        assert np.array_equal(lg_d, lg_s)
        assert pool.allocated_phys_pages == 0

        # 4) PrefixTree + PrefixDiskStore cold SSD spill/reload parity with placement-sparse GrowingKVCache!
        p_long = "Long statutory prefix record for disk spill verification. " * 27  # > 1560 bytes -> 6 full 256-tok chunks >= 1024
        p_t1 = p_long + "Question turn 1."
        p_t2 = p_long + "Question turn 2."
        _ = eng_dense.generate(p_t1, max_tokens=6, temperature=0.0, speculative=False)
        dense_t2 = eng_dense.generate(p_t2, max_tokens=10, temperature=0.0, speculative=False)

        _ = eng_sparse.generate(p_t1, max_tokens=6, temperature=0.0, speculative=False)
        assert pool.allocated_phys_pages == 0
        assert eng_sparse.prefix_tree is not None and eng_sparse.prefix_disk_store is not None
        assert eng_sparse.prefix_tree.flush_to_disk() >= 1
        assert eng_sparse.prefix_disk_store.written_bytes > 0
        eng_sparse.prefix_tree.clear()

        sparse_t2 = eng_sparse.generate(p_t2, max_tokens=10, temperature=0.0, speculative=False)
        assert sparse_t2.token_ids == dense_t2.token_ids
        assert eng_sparse.prefix_disk_store.disk_hits >= 1
        assert pool.allocated_phys_pages == 0
    finally:
        eng_dense.close()
        eng_sparse.close()
        # Caller-owned pool MUST remain open after engine.close() with 0 leaked pages!
        assert not pool.closed
        assert pool.allocated_phys_pages == 0
        pool.close()


def _poison_pool_nan(backend: _MlxPhysicalPageBHTDMockBackend, pool: SparseKvPagePool) -> None:
    """Fill ALL physical heap pages in `pool` with repeating `0x7FC0` (`bfloat16 NaN`)."""
    c_state = backend._ctxs[pool._ctx]
    nan_u16 = np.full(c_state["phys_mem"].size // 2, 0x7FC0, dtype=np.uint16)
    c_state["phys_mem"][:] = nan_u16.view(np.uint8).reshape(c_state["phys_mem"].shape)


@pytest.mark.parametrize("kv_mode,kv_bf16_window", [("q8", False), ("q4_quarot", True), ("q4_quarot", False)])
def test_growing_kv_cache_ragged_reused_nan_heap_pages_zero_ulp_cpu(
    kv_mode: str, kv_bf16_window: bool
) -> None:
    """Reused unzeroed `MTLHeap` pages filled with `bfloat16 NaN` bytes must not poison ragged prefill/decode."""
    mx.random.seed(613)
    b = 4
    h_q = 4
    h_kv = 2
    d_head = 64
    scale = 1.0 / (d_head**0.5)
    backend, pool = _make_pool(max_phys_pages=512, page_size_bytes=4096)
    try:
        _poison_pool_nan(backend, pool)

        dense = GrowingKVCache(step=64, kv_i8=kv_mode, kv_bf16_window=kv_bf16_window)
        sparse = GrowingKVCache(
            step=64, kv_i8=kv_mode, kv_bf16_window=kv_bf16_window, sparse_pool=pool, sparse_capacity=512
        )
        try:
            # For q4_quarot windowed (Sink8+Hot32, page_size=32), lengths [80, 144, 112, 200] seal
            # q_lens=[32, 96, 64, 160], ensuring multiple rows satisfy 0 < q_i < eff_max_q!
            v_lens = [80, 144, 112, 200] if kv_bf16_window else [27, 54, 40, 88]
            l_pad = max(v_lens)
            q_pf = (mx.random.normal((b, h_q, l_pad, d_head)) * 0.2).astype(mx.bfloat16)
            k_pf = (mx.random.normal((b, h_kv, l_pad, d_head)) * 0.2).astype(mx.bfloat16)
            v_pf = (mx.random.normal((b, h_kv, l_pad, d_head)) * 0.2).astype(mx.bfloat16)
            od = dense.attend(q_pf, k_pf, v_pf, scale=scale, mask="causal", valid_lengths=mx.array(v_lens, dtype=mx.int32))
            os_ = sparse.attend(q_pf, k_pf, v_pf, scale=scale, mask="causal", valid_lengths=mx.array(v_lens, dtype=mx.int32))
            mx.eval(od, os_)
            for r, ln in enumerate(v_lens):
                assert bool(mx.all(mx.isfinite(os_[r, :, :ln, :])).item())
                assert np.array_equal(
                    np.asarray(od[r, :, :ln, :].astype(mx.float32)),
                    np.asarray(os_[r, :, :ln, :].astype(mx.float32)),
                )

            # Follow with 16 ragged decode steps (including one finished row with valid_length=0 and new page seals)!
            for step in range(16):
                step_vl = [0 if (r == 0 and step >= 3) else 1 for r in range(b)]
                qs = (mx.random.normal((b, h_q, 1, d_head)) * 0.2).astype(mx.bfloat16)
                ks = (mx.random.normal((b, h_kv, 1, d_head)) * 0.2).astype(mx.bfloat16)
                vs = (mx.random.normal((b, h_kv, 1, d_head)) * 0.2).astype(mx.bfloat16)
                od_s = dense.attend(qs, ks, vs, scale=scale, mask="causal", valid_lengths=mx.array(step_vl, dtype=mx.int32))
                os_s = sparse.attend(qs, ks, vs, scale=scale, mask="causal", valid_lengths=mx.array(step_vl, dtype=mx.int32))
                mx.eval(od_s, os_s)
                for r, vi in enumerate(step_vl):
                    if vi > 0:
                        assert bool(mx.all(mx.isfinite(os_s[r])).item())
                        assert np.array_equal(
                            np.asarray(od_s[r].astype(mx.float32)),
                            np.asarray(os_s[r].astype(mx.float32)),
                        )
        finally:
            sparse.close()
            dense.close()
        assert pool.allocated_phys_pages == 0
    finally:
        pool.close()


@pytest.mark.parametrize("kv_mode,kv_bf16_window", [("q8", False), ("q4_quarot", True)])
@pytest.mark.parametrize("scenario", ["page0_b3_to_2", "page0_b2_to_1", "multipage_b3_to_2", "multipage_b2_to_1"])
def test_growing_kv_cache_post_compaction_nan_heap_page0_and_multipage_cpu(
    kv_mode: str,
    kv_bf16_window: bool,
    scenario: str,
) -> None:
    """Finding 1 regression: post-compaction dropping the longest row must zero reused 0x7FC0 pages for B=3->2 and B=2->1.

    Covers BOTH Page-0 (72-tok first seal / first write while `qc.n_sealed` exceeds remaining rows)
    AND multi-page `meta_tpp` crossings (`d_head=256, gs=64 -> meta_tpp=512` at 4KB page size).
    """
    mx.random.seed(701 + hash((kv_mode, scenario)) % 997)
    h_q = 2
    h_kv = 1
    d_head = 256  # groups=4 -> meta_tpp=4096/(4*2)=512 tokens/page at 4096B pages
    scale = 1.0 / (d_head**0.5)
    backend, pool = _make_pool(max_phys_pages=1024, page_size_bytes=4096)
    try:
        _poison_pool_nan(backend, pool)

        if scenario.startswith("page0"):
            if kv_bf16_window:
                # Sink8+Hot32, page_size=32: ln=50 -> q=0 (0 pages!), ln=80 -> q=32, ln=104 -> q=64 (qc.n_sealed=64)
                if scenario == "page0_b3_to_2":
                    v_lens = [50, 80, 104]
                    keep_rows = [0, 1]
                else:
                    v_lens = [50, 104]
                    keep_rows = [0]
                post_chunk = 22  # row 0 advances 50 -> 72 -> first Page-0 seal q_0: 0 -> 32 while qc.n_sealed=64!
                post_steps = 4
            else:
                # q8: row 0 starts at 0 (0 pages mapped!), longest row at 72 (qc.n_sealed=72)
                if scenario == "page0_b3_to_2":
                    v_lens = [0, 40, 72]
                    keep_rows = [0, 1]
                else:
                    v_lens = [0, 72]
                    keep_rows = [0]
                post_chunk = 24  # row 0 maps Page 0 [0, 512) with 24 tokens while qc.n_sealed=72!
                post_steps = 4
            sparse_cap = 256
        else:
            if kv_bf16_window:
                # Sink8+Hot32: ln=552 -> q=512 (exact end of meta Page 0!), ln=584 -> q=544, ln=680 -> q=640 (qc.n_sealed=640)
                if scenario == "multipage_b3_to_2":
                    v_lens = [552, 584, 680]
                    keep_rows = [0, 1]
                else:
                    v_lens = [552, 680]
                    keep_rows = [0]
                post_chunk = 32  # row 0 crosses meta_tpp=512 onto Page 1 (q_0: 512 -> 544) while qc.n_sealed=640!
                post_steps = 4
            else:
                # q8: meta_tpp=512; row 0 at 500 (Page 0 only), longest row at 620 (qc.n_sealed=620)
                if scenario == "multipage_b3_to_2":
                    v_lens = [500, 540, 620]
                    keep_rows = [0, 1]
                else:
                    v_lens = [500, 620]
                    keep_rows = [0]
                post_chunk = 20  # row 0 crosses meta_tpp=512 onto Page 1 (500 -> 520) while qc.n_sealed=620!
                post_steps = 4
            sparse_cap = 1024

        b_init = len(v_lens)
        l_pad = max(v_lens)
        dense = GrowingKVCache(step=64, kv_i8=kv_mode, kv_bf16_window=kv_bf16_window)
        sparse = GrowingKVCache(
            step=64,
            kv_i8=kv_mode,
            kv_bf16_window=kv_bf16_window,
            sparse_pool=pool,
            sparse_capacity=sparse_cap,
        )
        try:
            q_pf = (mx.random.normal((b_init, h_q, l_pad, d_head)) * 0.2).astype(mx.bfloat16)
            k_pf = (mx.random.normal((b_init, h_kv, l_pad, d_head)) * 0.2).astype(mx.bfloat16)
            v_pf = (mx.random.normal((b_init, h_kv, l_pad, d_head)) * 0.2).astype(mx.bfloat16)
            od_pf = dense.attend(q_pf, k_pf, v_pf, scale=scale, mask="causal", valid_lengths=v_lens)
            os_pf = sparse.attend(q_pf, k_pf, v_pf, scale=scale, mask="causal", valid_lengths=v_lens)
            mx.eval(od_pf, os_pf)
            for r, ln in enumerate(v_lens):
                if ln > 0:
                    assert bool(mx.all(mx.isfinite(os_pf[r, :, :ln, :])).item())
                    assert np.array_equal(
                        np.asarray(od_pf[r, :, :ln, :].astype(mx.float32)),
                        np.asarray(os_pf[r, :, :ln, :].astype(mx.float32)),
                    )

            # Drop the longest row! `qc.n_sealed` stays at the dropped longest row's sealed length.
            compact_hybrid_cache([dense], keep_rows)
            compact_hybrid_cache([sparse], keep_rows)
            b_kept = len(keep_rows)
            assert sparse._qcache is not None and sparse._qcache.row_ends is not None
            assert len(sparse._qcache.row_ends) == b_kept

            # Advance across Page-0 / multi-page `meta_tpp` boundary on poisoned heap pages!
            q_ch = (mx.random.normal((b_kept, h_q, post_chunk, d_head)) * 0.2).astype(mx.bfloat16)
            k_ch = (mx.random.normal((b_kept, h_kv, post_chunk, d_head)) * 0.2).astype(mx.bfloat16)
            v_ch = (mx.random.normal((b_kept, h_kv, post_chunk, d_head)) * 0.2).astype(mx.bfloat16)
            od_ch = dense.attend(q_ch, k_ch, v_ch, scale=scale, mask="causal")
            os_ch = sparse.attend(q_ch, k_ch, v_ch, scale=scale, mask="causal")
            mx.eval(od_ch, os_ch)
            assert bool(mx.all(mx.isfinite(os_ch)).item())
            assert np.array_equal(
                np.asarray(od_ch.astype(mx.float32)),
                np.asarray(os_ch.astype(mx.float32)),
            )

            # Follow with single-token decode steps (valid_lengths=None with row_ends still active!)
            for _ in range(post_steps):
                qs = (mx.random.normal((b_kept, h_q, 1, d_head)) * 0.2).astype(mx.bfloat16)
                ks = (mx.random.normal((b_kept, h_kv, 1, d_head)) * 0.2).astype(mx.bfloat16)
                vs = (mx.random.normal((b_kept, h_kv, 1, d_head)) * 0.2).astype(mx.bfloat16)
                od_s = dense.attend(qs, ks, vs, scale=scale, mask="causal")
                os_s = sparse.attend(qs, ks, vs, scale=scale, mask="causal")
                mx.eval(od_s, os_s)
                assert bool(mx.all(mx.isfinite(os_s)).item())
                assert np.array_equal(
                    np.asarray(od_s.astype(mx.float32)),
                    np.asarray(os_s.astype(mx.float32)),
                )
        finally:
            sparse.close()
            dense.close()
        assert pool.allocated_phys_pages == 0
    finally:
        pool.close()


def test_fast_qwen3_engine_prefill_single_no_double_acquire_or_pool_leak_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Finding 2 regression: `_prefill_single_with_caches` never double-acquires on `auto` fallback or leaks owned pools."""
    model, tok = _tiny_qwen3_engine_fixture(tmp_path, seed=97)

    # 1) "auto" fallback: `_iter_decode_single_impl` calls `_acquire_growing_sparse_pool` ONCE -> returns None;
    #    `_prefill_single_with_caches` MUST NOT call `_acquire_growing_sparse_pool` a second time!
    eng_auto = FastQwen3Engine(
        model=model,
        tokenizer=tok,
        warmup=False,
        prefix_cache_mb=0,
        max_prefix_cache_entries=0,
        kv_i8="q8",
        use_placement_sparse="auto",
        mlx_cache_limit_mb=64,
    )
    try:
        orig_acq = eng_auto._acquire_growing_sparse_pool
        acq_calls = [0]

        def _counting_acq(*args: Any, **kwargs: Any) -> Any:
            acq_calls[0] += 1
            return orig_acq(*args, **kwargs)

        monkeypatch.setattr(eng_auto, "_acquire_growing_sparse_pool", _counting_acq)
        res = eng_auto.generate("Single acquire check on auto fallback.", max_tokens=4, temperature=0.0, speculative=False)
        assert len(res.token_ids) > 0
        assert acq_calls[0] == 1
        assert len(eng_auto._active_sparse_pools) == 0
    finally:
        eng_auto.close()

    # 2) Direct `_prefill_single_with_caches` with engine-owned `use_placement_sparse=True` MUST NOT mint an unreturned pool!
    created_pools: list[SparseKvPagePool] = []
    backend = _MlxPhysicalPageBHTDMockBackend(page_size_bytes=4096)

    def _fake_pool(*, budget_bytes: int | None = None, **kwargs: Any) -> SparseKvPagePool:
        p = SparseKvPagePool(max_phys_pages=256, backend=backend, deferred_unmap_low_watermark=0)
        created_pools.append(p)
        return p

    with monkeypatch.context() as mp:
        mp.setattr(
            q3_engine_mod,
            "probe_sparse_kv_capabilities",
            lambda: SparseKvCapabilities(
                available=True,
                reason="cpu_mock",
                platform="darwin",
                supports_placement_sparse=True,
                same_as_default_device=True,
                page_size_bytes=4096,
                mlx_version="cpu_mock",
            ),
        )
        mp.setattr(q3_engine_mod, "SparseKvPagePool", _fake_pool)

        eng_direct = FastQwen3Engine(
            model=model,
            tokenizer=tok,
            warmup=False,
            prefix_cache_mb=0,
            max_prefix_cache_entries=0,
            kv_i8="q8",
            use_placement_sparse=True,
            sparse_kv_budget_bytes=2 * 1024 * 1024,
            mlx_cache_limit_mb=64,
        )
        try:
            pids = tok.encode("Direct prefill without explicit sparse_pool.")
            c_dir, h_dir, _ = eng_direct._prefill_single_with_caches(
                pids, prefix_snap=None, suffix_ids=pids, max_tokens=4
            )
            mx.eval(h_dir)
            assert len(created_pools) == 0
            assert len(eng_direct._active_sparse_pools) == 0
            assert iter_qwen3_sparse_caches(c_dir) == []
            close_hybrid_cache(c_dir)
        finally:
            eng_direct.close()

    # 3) Direct `_prefill_single_with_caches` with an injected external pool reuses external pool cleanly with 0 owned leaks.
    _, ext_pool = _make_pool(max_phys_pages=512, page_size_bytes=4096)
    eng_ext = FastQwen3Engine(
        model=model,
        tokenizer=tok,
        warmup=False,
        prefix_cache_mb=0,
        max_prefix_cache_entries=0,
        kv_i8="q8",
        use_placement_sparse=True,
        sparse_pool=ext_pool,
        mlx_cache_limit_mb=64,
    )
    try:
        pids = tok.encode("Direct prefill with external sparse pool.")
        c_ext, h_ext, _ = eng_ext._prefill_single_with_caches(
            pids, prefix_snap=None, suffix_ids=pids, max_tokens=4
        )
        mx.eval(h_ext)
        assert len(eng_ext._active_sparse_pools) == 0
        assert len(iter_qwen3_sparse_caches(c_ext)) > 0
        assert ext_pool.allocated_phys_pages > 0
        close_hybrid_cache(c_ext)
        assert ext_pool.allocated_phys_pages == 0
    finally:
        eng_ext.close()
        ext_pool.close()


def test_growing_kv_cache_ragged_attend_error_rollback_shorter_slot_zero_leak_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finding 3 regression: invalid `valid_lengths` maps 0 pages; ragged error on a shorter slot rolls back < `prev_sealed` pages."""
    mx.random.seed(811)
    h_q = 4
    h_kv = 2
    d_head = 128  # q8 at 4096B -> words_tpp = 4096 / (32*4) = 32 tokens/page
    scale = 1.0 / (d_head**0.5)
    backend, pool = _make_pool(max_phys_pages=512, page_size_bytes=4096)
    try:
        cache = GrowingKVCache(step=64, kv_i8="q8", sparse_pool=pool, sparse_capacity=256)
        try:
            # Prefill B=2: row 0 has 80 tokens (3 word pages, prev_sealed=80), row 1 has 28 tokens (1 word page).
            q0 = (mx.random.normal((2, h_q, 80, d_head)) * 0.2).astype(mx.bfloat16)
            k0 = (mx.random.normal((2, h_kv, 80, d_head)) * 0.2).astype(mx.bfloat16)
            v0 = (mx.random.normal((2, h_kv, 80, d_head)) * 0.2).astype(mx.bfloat16)
            out0 = cache.attend(q0, k0, v0, scale=scale, mask="causal", valid_lengths=[80, 28])
            mx.eval(out0)
            live_before = pool.allocated_phys_pages
            map_calls_before = backend.map_calls
            assert live_before > 0
            assert cache._qcache is not None and cache._qcache.n_sealed == 80

            # 1) Invalid valid_lengths=[4, 5] for s_len=4 (and negative/bool/wrong-len) MUST fail BEFORE pre-mapping!
            q_bad = (mx.random.normal((2, h_q, 4, d_head)) * 0.2).astype(mx.bfloat16)
            k_bad = (mx.random.normal((2, h_kv, 4, d_head)) * 0.2).astype(mx.bfloat16)
            v_bad = (mx.random.normal((2, h_kv, 4, d_head)) * 0.2).astype(mx.bfloat16)
            for bad_vl in ([4, 5], [-1, 2], [True, 2], [4]):
                with pytest.raises(ValueError):
                    cache.attend(q_bad, k_bad, v_bad, scale=scale, mask="causal", valid_lengths=bad_vl)  # type: ignore[arg-type]
                assert pool.allocated_phys_pages == live_before
                assert backend.map_calls == map_calls_before

            # 2) Error AFTER pre-mapping a new page on shorter slot 1 (28 -> 36 crosses words_tpp=32, strictly < prev_sealed=80!)
            def _boom_attend(*args: Any, **kwargs: Any) -> mx.array:
                raise RuntimeError("injected ragged attend failure")

            monkeypatch.setattr(cache._qcache, "attend", _boom_attend)
            q_step = (mx.random.normal((2, h_q, 8, d_head)) * 0.2).astype(mx.bfloat16)
            k_step = (mx.random.normal((2, h_kv, 8, d_head)) * 0.2).astype(mx.bfloat16)
            v_step = (mx.random.normal((2, h_kv, 8, d_head)) * 0.2).astype(mx.bfloat16)
            with pytest.raises(RuntimeError, match="injected ragged attend failure"):
                cache.attend(q_step, k_step, v_step, scale=scale, mask="causal", valid_lengths=[0, 8])
            # Pre-mapping did map row 1's page 1, and error rollback MUST have unmapped it completely!
            assert backend.map_calls > map_calls_before
            assert pool.allocated_phys_pages == live_before
            assert cache._qcache.row_ends == [80, 28]
            assert cache._qcache.n_sealed == 80
        finally:
            cache.close()
        assert pool.allocated_phys_pages == 0
    finally:
        pool.close()


@pytest.mark.parametrize("kv_mode,kv_bf16_window", [("q8", False), ("q4_quarot", True)])
def test_growing_kv_cache_deferred_prefill_then_ragged_attend_nan_heap_zero_ulp_cpu(
    kv_mode: str, kv_bf16_window: bool
) -> None:
    """Finding 4 regression: `defer_seal_active` + `valid_lengths` seals deferred prefill before meta-zeroing (0 NaN, 0.0 ULP)."""
    mx.random.seed(827)
    b = 2
    h_q = 4
    h_kv = 2
    d_head = 128
    scale = 1.0 / (d_head**0.5)
    backend, pool = _make_pool(max_phys_pages=512, page_size_bytes=4096)
    try:
        _poison_pool_nan(backend, pool)
        dense = GrowingKVCache(step=64, kv_i8=kv_mode, kv_bf16_window=kv_bf16_window)
        sparse = GrowingKVCache(
            step=64,
            kv_i8=kv_mode,
            kv_bf16_window=kv_bf16_window,
            sparse_pool=pool,
            sparse_capacity=512,
        )
        try:
            assert dense._qcache is not None and sparse._qcache is not None
            dense._qcache.begin_deferred_prefill()
            sparse._qcache.begin_deferred_prefill()

            pf_len = 80 if kv_bf16_window else 40
            q_pf = (mx.random.normal((b, h_q, pf_len, d_head)) * 0.2).astype(mx.bfloat16)
            k_pf = (mx.random.normal((b, h_kv, pf_len, d_head)) * 0.2).astype(mx.bfloat16)
            v_pf = (mx.random.normal((b, h_kv, pf_len, d_head)) * 0.2).astype(mx.bfloat16)
            od0 = dense.attend(q_pf, k_pf, v_pf, scale=scale, mask="causal")
            os0 = sparse.attend(q_pf, k_pf, v_pf, scale=scale, mask="causal")
            mx.eval(od0, os0)
            assert sparse._qcache.defer_seal_active

            # Ragged attend directly while defer_seal_active is True!
            # For q4_quarot windowed: row 0 stays at q=32, row 1 seals up to q=96 -> 0 < q_0 < q_1!
            vl = [12, 72] if kv_bf16_window else [12, 48]
            l_step = max(vl)
            q_rag = (mx.random.normal((b, h_q, l_step, d_head)) * 0.2).astype(mx.bfloat16)
            k_rag = (mx.random.normal((b, h_kv, l_step, d_head)) * 0.2).astype(mx.bfloat16)
            v_rag = (mx.random.normal((b, h_kv, l_step, d_head)) * 0.2).astype(mx.bfloat16)
            od1 = dense.attend(q_rag, k_rag, v_rag, scale=scale, mask="causal", valid_lengths=vl)
            os1 = sparse.attend(q_rag, k_rag, v_rag, scale=scale, mask="causal", valid_lengths=vl)
            mx.eval(od1, os1)
            assert not sparse._qcache.defer_seal_active
            for r, ln in enumerate(vl):
                assert bool(mx.all(mx.isfinite(os1[r, :, :ln, :])).item())
                assert np.array_equal(
                    np.asarray(od1[r, :, :ln, :].astype(mx.float32)),
                    np.asarray(os1[r, :, :ln, :].astype(mx.float32)),
                )
        finally:
            sparse.close()
            dense.close()
        assert pool.allocated_phys_pages == 0
    finally:
        pool.close()


def test_growing_kv_cache_ensure_mapped_validation_and_closed_mutators_cpu() -> None:
    """Finding 5 regression: upfront validation in `ensure_mapped` (pre-init, empty slots, zero spans) & closed mutators."""
    _, pool = _make_pool(max_phys_pages=128, page_size_bytes=4096)
    try:
        cache = GrowingKVCache(step=64, kv_i8="q8", sparse_pool=pool, sparse_capacity=128)
        prefix = GrowingKVCache(step=64, kv_i8="q8")
        try:
            # 1) Pre-init (`qc._sparse is None`) MUST still reject bool/float/non-int/negative/OOB inputs!
            for bad_pos in (True, np.bool_(False), 1.5, "0", -1, 129):
                with pytest.raises(ValueError):
                    cache.ensure_mapped(bad_pos, 0)  # type: ignore[arg-type]
            for bad_span in (True, np.bool_(True), 2.5, "1", -1):
                with pytest.raises(ValueError):
                    cache.ensure_mapped(0, bad_span)  # type: ignore[arg-type]
            with pytest.raises(ValueError):
                cache.ensure_mapped(-1, 0, slot_ids=[])
            with pytest.raises(ValueError):
                cache.ensure_mapped(0, -1, slot_ids=[])
            with pytest.raises(ValueError):
                cache.ensure_mapped(0, True, slot_ids=[])  # type: ignore[arg-type]
            with pytest.raises(ValueError):
                cache.ensure_mapped(0, 0, slot_ids=[-1])

            # 2) Post-init (`B=2, capacity=128`): validate slot_ids and capacity bounds BEFORE s_val==0 / all-zero early returns!
            k_in = (mx.random.normal((2, 1, 8, 64)) * 0.2).astype(mx.bfloat16)
            v_in = (mx.random.normal((2, 1, 8, 64)) * 0.2).astype(mx.bfloat16)
            cache._write_bf16(k_in, v_in)

            with pytest.raises(ValueError, match="out of range"):
                cache.ensure_mapped(0, 0, slot_ids=[2])
            with pytest.raises(ValueError, match="out of range"):
                cache.ensure_mapped([0, 0], [0, 0], slot_ids=[0, 2])
            with pytest.raises(ValueError, match="exceeds sparse capacity"):
                cache.ensure_mapped(129, 0)
            with pytest.raises(ValueError, match="exceeds sparse capacity"):
                cache.ensure_mapped([0, 129], [0, 0], slot_ids=[0, 1])
            with pytest.raises(ValueError):
                cache.ensure_mapped(1.5, 0)  # type: ignore[arg-type]
            with pytest.raises(ValueError):
                cache.ensure_mapped(0, np.bool_(False))  # type: ignore[arg-type]
            with pytest.raises(ValueError):
                cache.ensure_mapped(-1, 0, slot_ids=[])
            # Valid exact-capacity zero-span boundary succeeds cleanly with 0 mapped pages.
            assert cache.ensure_mapped(128, 0) == 0
            assert cache.ensure_mapped([128, 128], [0, 0], slot_ids=[0, 1]) == 0
        finally:
            cache.close()

        # 3) Closed mutators MUST raise RuntimeError!
        with pytest.raises(RuntimeError, match="closed"):
            cache.offset = 0
        with pytest.raises(RuntimeError, match="closed"):
            cache.rewind_to(0)
        with pytest.raises(RuntimeError, match="closed"):
            cache.trim(0)
        with pytest.raises(RuntimeError, match="closed"):
            cache.attach_shared_prefix(prefix)
        prefix.close()
        assert pool.allocated_phys_pages == 0
    finally:
        pool.close()


def test_fast_qwen3_engine_forwards_applied_wired_limit_to_sparse_budget_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Finding 6 regression: `FastQwen3Engine` stores `_applied_wired_limit` and forwards `wired_limit_bytes` to Two-Cap sizing."""
    model, tok = _tiny_qwen3_engine_fixture(tmp_path, seed=103)
    fake_applied_wl = 11 * (1 << 30)
    monkeypatch.setattr(q3_engine_mod, "apply_safe_wired_limit", lambda *, mx_mod=None: (fake_applied_wl, None))
    monkeypatch.setattr(
        q3_engine_mod,
        "probe_sparse_kv_capabilities",
        lambda: SparseKvCapabilities(
            available=True,
            reason="cpu_mock",
            platform="darwin",
            supports_placement_sparse=True,
            same_as_default_device=True,
            page_size_bytes=4096,
            mlx_version="cpu_mock",
        ),
    )
    captured_budget_kw: dict[str, Any] = {}
    orig_rec = q3_engine_mod.recommended_qwen3_quant_sparse_kv_budget_bytes

    def _spy_budget(**kwargs: Any) -> int:
        captured_budget_kw.update(kwargs)
        return orig_rec(**kwargs)

    backend = _MlxPhysicalPageBHTDMockBackend(page_size_bytes=4096)
    monkeypatch.setattr(q3_engine_mod, "recommended_qwen3_quant_sparse_kv_budget_bytes", _spy_budget)
    monkeypatch.setattr(
        q3_engine_mod,
        "SparseKvPagePool",
        lambda *, budget_bytes=None, **kw: SparseKvPagePool(max_phys_pages=128, backend=backend),
    )

    eng = FastQwen3Engine(
        model=model,
        tokenizer=tok,
        warmup=False,
        prefix_cache_mb=0,
        kv_i8="q4_quarot",
        use_placement_sparse=True,
        mlx_cache_limit_mb=64,
    )
    try:
        assert eng._applied_wired_limit == fake_applied_wl
        sp_pool, _, owned = eng._acquire_growing_sparse_pool(kv_mode="q4_quarot", batch_size=1, capacity=256)
        assert sp_pool is not None and owned is sp_pool
        assert captured_budget_kw.get("wired_limit_bytes") == fake_applied_wl
        eng._release_growing_sparse_cache(None, owned)
    finally:
        eng.close()
