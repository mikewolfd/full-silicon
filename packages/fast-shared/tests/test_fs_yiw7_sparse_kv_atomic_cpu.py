"""Pure-CPU regression tests for `fs-yiw7` (Parts A1 & B).

Verifies:
  1. Fresh-subprocess import invariant: `import fast_shared.sparse_kv` (and running all shared
     validation/fast-path/snapshot/rollback helpers) imports NEITHER `mlx` NOR `numpy`.
  2. Atomic 0-leak multi-layer OOM rollback in 8-layer `SparseKvLayerGroup` (layer 6/8 real
     pool exhaustion, injected mid-layer `MemoryError`, deferred-page reactivation restoration,
     and heterogeneous multi-pool rollback), with 0 leaked pages and intact committed slot data.
  3. Strict validation across `SparseKvSlotBuffer`, `SparseKvLayerGroup`, and
     `ensure_qwen4_sparse_pages`: `bool` (`True`/`False`), `np.bool_`, `float` (`1.9`), and
     `str` (`"2"`) raise `TypeError` with 0 pages mapped; closed buf/group/pool/cache with
     `s_len=0` (and `[0]`) raise `RuntimeError`; valid `np.int32`/`np.int64` scalars & sequences
     are accepted safely without NEP 50 wrap.
  4. Uniform `[1]*16` and ragged sequence spans on 8L `SparseKvLayerGroup` (and
     `SparseKvSlotBuffer`): 0 warm `pool._lock` acquisitions, 0 per-layer slow dispatches, and
     clean ABBA micro-timing close to scalar `int` (dramatically faster than forced slow locking).
  5. `fast-qwen3` `RollingHybridCache.ensure_sparse_pages_for_step`: cached `SparseKvLayerGroup`
     hit (`0` warm locks on scalar `int`, uniform list, and padded cohort prefill ragged
     `rem_lens`), clean invalidation/rebuild on mutation/reset/close, `0`-leak mid-layer OOM
     rollback across 8 full-attention layers, `s_len=False` `TypeError`, closed pool/cache
     `RuntimeError`, and exact `0.0 ULP` parity against dense `RollingHybridCache`.
"""

from __future__ import annotations

from collections.abc import Sequence
import os
from pathlib import Path
import subprocess
import sys
import time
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
    SparseKvLayerGroup,
    SparseKvPagePool,
    SparseKvSlotBuffer,
    collapse_uniform_positive_span,
    groups_all_hit_hoisted_window,
    planes_all_hit_writable_window,
    require_strict_int,
    rollback_sparse_targets,
    snapshot_sparse_targets,
    validate_and_normalize_sparse_args,
)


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
    if dtype_name in ("bfloat16", "float16"):
        return np.ascontiguousarray(np.asarray(arr.view(mx.uint16))).tobytes()
    return np.ascontiguousarray(np.asarray(arr)).tobytes()


def _raw_bytes_to_arr(raw: bytes, shape: tuple[int, ...], dtype_name: str) -> mx.array:
    np_dt = _NP_RAW_DTYPES[dtype_name]
    arr_np = np.frombuffer(raw, dtype=np_dt).reshape(shape).copy()
    if dtype_name in ("bfloat16", "float16"):
        return mx.array(arr_np, dtype=mx.uint16).view(_MX_DTYPES[dtype_name])
    return mx.array(arr_np, dtype=_MX_DTYPES[dtype_name])


def _assert_zero_ulp(a: mx.array, b: mx.array) -> None:
    mx.eval(a, b)
    assert a.shape == b.shape, f"Shape mismatch: {a.shape} vs {b.shape}"
    assert a.dtype == b.dtype, f"Dtype mismatch: {a.dtype} vs {b.dtype}"
    if a.dtype in (mx.bfloat16, mx.float16):
        ua = np.asarray(a.view(mx.uint16))
        ub = np.asarray(b.view(mx.uint16))
        assert np.array_equal(ua, ub), f"Non-zero ULP diff: max_abs={float(mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))).item())}"
    else:
        assert np.array_equal(np.asarray(a), np.asarray(b))


class _CountingLock:
    """Transparent `RLock` proxy separating mapping `pool._lock` calls from scatter dispatches."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.acquire_count: int = 0
        self.mapping_acquire_count: int = 0
        self.scatter_acquire_count: int = 0
        self._in_scatter: int = 0

    def reset(self) -> None:
        self.acquire_count = 0
        self.mapping_acquire_count = 0
        self.scatter_acquire_count = 0

    def _record(self) -> None:
        self.acquire_count += 1
        if self._in_scatter > 0:
            self.scatter_acquire_count += 1
        else:
            self.mapping_acquire_count += 1

    def __enter__(self) -> bool:
        self._record()
        return self._inner.__enter__()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Any:
        return self._inner.__exit__(exc_type, exc, tb)

    def acquire(self, *args: Any, **kwargs: Any) -> bool:
        self._record()
        return self._inner.acquire(*args, **kwargs)

    def release(self) -> None:
        return self._inner.release()


class _PhysicalPageMockBackend:
    """Self-contained physical-page-accurate pure-CPU mock backend (`b_t_h_d`)."""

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

    def write_page_marker(self, ctx_ptr: int, buf_id: int, vpage: int, marker: int) -> None:
        c = self._ctxs[ctx_ptr]
        pp = c["vbufs"][int(buf_id)]["v2p"][int(vpage)]
        c["phys_mem"][pp, :4] = np.frombuffer(np.uint32(marker).tobytes(), dtype=np.uint8)

    def read_page_marker(self, ctx_ptr: int, buf_id: int, vpage: int) -> int:
        c = self._ctxs[ctx_ptr]
        pp = c["vbufs"][int(buf_id)]["v2p"][int(vpage)]
        return int(np.frombuffer(c["phys_mem"][pp, :4].tobytes(), dtype=np.uint32)[0])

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
    ) -> mx.array:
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
        assert not dst_is_bhtd
        s_len = int(k_src.shape[1 if src_is_bthd else 2])
        cap = int(k_dst.shape[1])
        if int(start_pos) + s_len > cap:
            raise ValueError("scatter_prefill start_pos + s_len exceeds dst cap")
        sids = [int(x) for x in (slot_ids.tolist() if hasattr(slot_ids, "tolist") else list(slot_ids))]
        vlens = (
            None
            if valid_lens is None
            else [int(x) for x in (valid_lens.tolist() if hasattr(valid_lens, "tolist") else list(valid_lens))]
        )
        pos_ids = [int(start_pos)] * len(sids)
        k_out = self._scatter_into_buf(k_dst, k_src, sids, pos_ids, vlens, src_is_bthd=src_is_bthd)
        if single_buffer:
            return k_out, None
        v_out = self._scatter_into_buf(v_dst, v_src, sids, pos_ids, vlens, src_is_bthd=src_is_bthd)
        return k_out, v_out

    def scatter_decode(
        self,
        k_dst: Any,
        v_dst: Any,
        k_src: Any,
        v_src: Any,
        slot_ids: Any,
        positions: Any,
        *,
        src_is_bthd: bool = False,
        dst_is_bhtd: bool = False,
        single_buffer: bool = False,
    ) -> tuple[Any, Any]:
        assert not dst_is_bhtd
        sids = [int(x) for x in (slot_ids.tolist() if hasattr(slot_ids, "tolist") else list(slot_ids))]
        pids = [int(x) for x in (positions.tolist() if hasattr(positions, "tolist") else list(positions))]
        k_out = self._scatter_into_buf(k_dst, k_src, sids, pids, None, src_is_bthd=src_is_bthd)
        if single_buffer:
            return k_out, None
        v_out = self._scatter_into_buf(v_dst, v_src, sids, pids, None, src_is_bthd=src_is_bthd)
        return k_out, v_out

    def alias_fence(self, ctx_ptr: int, k_arr: Any, v_arr: Any) -> tuple[Any, Any]:
        self.alias_fences += 1
        k_ctx, k_bid = self._arr_to_buf[id(k_arr)]
        k_out = self._materialize_vbuf(k_ctx, k_bid)
        if v_arr is k_arr:
            return k_out, k_out
        v_ctx, v_bid = self._arr_to_buf[id(v_arr)]
        v_out = self._materialize_vbuf(v_ctx, v_bid)
        return k_out, v_out


def _make_pool(
    *,
    max_phys_pages: int = 2048,
    page_size_bytes: int = 4096,
    deferred_unmap_low_watermark: int | None = None,
) -> tuple[SparseKvPagePool, _PhysicalPageMockBackend, _CountingLock]:
    backend = _PhysicalPageMockBackend(page_size_bytes=page_size_bytes)
    pool = SparseKvPagePool(
        max_phys_pages=max_phys_pages,
        slab_pages=min(64, max(1, max_phys_pages)),
        page_size_bytes=page_size_bytes,
        deferred_unmap_low_watermark=deferred_unmap_low_watermark,
        backend=backend,
    )
    lock_spy = _CountingLock(pool._lock)
    pool._lock = lock_spy  # type: ignore[assignment]
    orig_scatter_prefill = pool.scatter_prefill
    orig_scatter_decode = pool.scatter_decode

    def _wrapped_scatter_prefill(*args: Any, **kwargs: Any) -> tuple[Any, Any]:
        lock_spy._in_scatter += 1
        try:
            return orig_scatter_prefill(*args, **kwargs)
        finally:
            lock_spy._in_scatter -= 1

    def _wrapped_scatter_decode(*args: Any, **kwargs: Any) -> tuple[Any, Any]:
        lock_spy._in_scatter += 1
        try:
            return orig_scatter_decode(*args, **kwargs)
        finally:
            lock_spy._in_scatter -= 1

    pool.scatter_prefill = _wrapped_scatter_prefill  # type: ignore[method-assign]
    pool.scatter_decode = _wrapped_scatter_decode  # type: ignore[method-assign]
    return pool, backend, lock_spy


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


# ---------------------------------------------------------------------------
# 1. Fresh-subprocess import invariant (MLX-free AND numpy-free)
# ---------------------------------------------------------------------------


def test_sparse_kv_import_is_mlx_free_and_numpy_free_subprocess() -> None:
    """Fresh Python subprocess importing `fast_shared.sparse_kv` MUST import neither `mlx` nor `numpy`."""
    shared_src = str(Path(skv.__file__).resolve().parents[1])
    code = (
        "import sys\n"
        f"sys.path.insert(0, {shared_src!r})\n"
        "import fast_shared.sparse_kv as skv\n"
        "assert skv.require_strict_int(7, 'x') == 7\n"
        "assert skv.collapse_uniform_positive_span([2, 2, 2], 3) == 2\n"
        "assert skv.validate_and_normalize_sparse_args([0, 1], [4, 8], [1, 1]) == ([0, 1], [4, 8], 1)\n"
        "try:\n"
        "    skv.require_strict_int(True, 'b')\n"
        "    raise AssertionError('bool must fail')\n"
        "except TypeError:\n"
        "    pass\n"
        "loaded = sorted(m for m in sys.modules if m == 'mlx' or m.startswith('mlx.') or m == 'numpy' or m.startswith('numpy.'))\n"
        "assert not loaded, f'Unexpected mlx/numpy imports: {loaded}'\n"
        "print('CLEAN_IMPORT_OK')\n"
    )
    env = dict(os.environ)
    env["FAST_SILICON_CPU_ONLY"] = "1"
    proc = subprocess.run(
        [sys.executable, "-S", "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
    assert "CLEAN_IMPORT_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 2. 8-layer SparseKvLayerGroup mid-layer OOM at layer 6/8 (0 leaked pages)
# ---------------------------------------------------------------------------


def test_8l_layer_group_mid_layer_oom_at_layer_6_leaks_zero_pages_and_preserves_data() -> None:
    """8L `SparseKvLayerGroup` exhausting pool at layer 6/8 leaks 0 physical pages & keeps prior data intact."""
    # Geometry: n_kv=2, head_dim=64, bf16 (2 B) -> 256 B/tok -> page_size=4096 => tpp=16.
    # Each layer maps 2 phys pages (K+V) per slot page -> 8 layers = 16 phys pages per slot page.
    # Budget = 26 phys pages:
    #   - Slot 0 page 0 across 8 layers = 16 phys pages (committed).
    #   - Remaining free = 10 phys pages -> mapping slot 0 page 1 succeeds on layers 0..4 (+10 -> 26/26)
    #     and exhausts the pool on layer 5 (layer 6 of 8)!
    pool, backend, _ = _make_pool(max_phys_pages=26, page_size_bytes=4096)
    with pool:
        layers = [
            SparseKvSlotBuffer(pool, b_slots=4, cap=64, n_kv=2, head_dim=64) for _ in range(8)
        ]
        grp = SparseKvLayerGroup(layers)
        assert grp.is_hoistable is True

        # Pre-commit slot 0 page 0 ([0..16)) across all 8 layers and stamp unique markers.
        assert grp.ensure_mapped_batch_for_write([0], [0], 16) == 8
        live_before = pool.allocated_phys_pages
        assert live_before == 16
        prior_pages: list[tuple[int, int]] = []
        for li, ly in enumerate(layers):
            kp = ly._slot_k_pages[0][0]
            vp = ly._slot_v_pages[0][0]
            assert kp is not None and vp is not None
            prior_pages.append((kp, vp))
            backend.write_page_marker(pool._ctx, ly._k_buf_id, ly._virt_page(0, 0), 1000 + li)
            backend.write_page_marker(pool._ctx, ly._v_buf_id, ly._virt_page(0, 0), 2000 + li)

        # Attempt to map page 1 ([16..32)) across all 8 layers -> OOM at layer 6/8!
        with pytest.raises(MemoryError, match="SparseKvPagePool OOM"):
            grp.ensure_mapped_batch_for_write([0], [16], 16)

        # ZERO leaked physical pages, NO stranded fence, group cache invalidated!
        assert pool.allocated_phys_pages == live_before
        assert not pool.has_uncommitted_fence
        assert grp._cached_retain_epoch == -1

        # Every layer has ONLY page 0 mapped (page 1 rolled back across layers 0..4), and all
        # committed physical page IDs + contents on page 0 are 100% intact!
        for li, (ly, (exp_kp, exp_vp)) in enumerate(zip(layers, prior_pages)):
            assert ly.slot_mapped_pages(0) == (1, 1)
            assert ly._slot_k_pages[0][0] == exp_kp
            assert ly._slot_v_pages[0][0] == exp_vp
            assert ly._slot_k_pages[0][1] is None
            assert ly._slot_v_pages[0][1] is None
            assert backend.read_page_marker(pool._ctx, ly._k_buf_id, ly._virt_page(0, 0)) == 1000 + li
            assert backend.read_page_marker(pool._ctx, ly._v_buf_id, ly._virt_page(0, 0)) == 2000 + li

        # Also test deferred-unmap reactivation rollback across 8 layers:
        # Defer slot 0 page 0 on layers 0..4, release slot 0 page 0 on layers 5..7 -> budget tight so
        # layers 5..7 need +6 pages, plus mapping slot 1 page 0 across all 8 needs +16 -> OOM!
        for ly in layers:
            ly.close()
        assert pool.allocated_phys_pages == 0

    # Deferred-unmap reactivation rollback across 8L group:
    # Budget = 10 phys pages, watermark = 0:
    #   Layers 0..4 map slot 0 page 0 (10 phys pages -> 10/10 full), then reset_slots([0]) defers them.
    #   `grp.ensure_mapped_batch_for_write([0], [0], 1)` reactivates layers 0..4, then layer 5 (6/8)
    #   needs +2 new pages -> OOM -> layers 0..4 MUST be restored back to deferred with 0 leaks!
    pool_def, _, _ = _make_pool(
        max_phys_pages=10, page_size_bytes=4096, deferred_unmap_low_watermark=0
    )
    with pool_def:
        layers_def = [
            SparseKvSlotBuffer(pool_def, b_slots=2, cap=64, n_kv=2, head_dim=64) for _ in range(8)
        ]
        grp_def = SparseKvLayerGroup(layers_def)
        for ly in layers_def[:5]:
            ly.ensure_mapped_for_write(0, 0, 16)
            ly.reset_slots([0])
            assert ly.slot_deferred_pages(0) == (1, 1)
        assert pool_def.allocated_phys_pages == 10
        assert pool_def.deferred_phys_pages == 10

        with pytest.raises(MemoryError, match="SparseKvPagePool OOM"):
            grp_def.ensure_mapped_batch_for_write([0], [0], 1)

        assert pool_def.allocated_phys_pages == 10
        assert pool_def.deferred_phys_pages == 10
        assert not pool_def.has_uncommitted_fence
        for ly in layers_def[:5]:
            assert ly.slot_deferred_pages(0) == (1, 1)
            assert ly._slot_writable_page_lo[0] == 0 and ly._slot_mapped_page_hi[0] == 0
        for ly in layers_def[5:]:
            assert ly.slot_mapped_pages(0) == (0, 0)
        for ly in layers_def:
            ly.close()
        assert pool_def.allocated_phys_pages == 0


def test_heterogeneous_multi_pool_layer_group_oom_rollback_zero_leaks() -> None:
    """Multi-pool heterogeneous `SparseKvLayerGroup` rolls back pool A when pool B OOMs (0 leaks)."""
    pool_a, _, _ = _make_pool(max_phys_pages=16, page_size_bytes=4096)
    pool_b, _, _ = _make_pool(max_phys_pages=2, page_size_bytes=4096)
    with pool_a, pool_b:
        la = SparseKvSlotBuffer(pool_a, b_slots=2, cap=64, n_kv=2, head_dim=64)
        lb = SparseKvSlotBuffer(pool_b, b_slots=2, cap=64, n_kv=2, head_dim=64)
        grp = SparseKvLayerGroup([la, lb])
        assert grp.is_hoistable is False
        # Fill pool_b (2/2 phys pages) on slot 0 page 0.
        assert grp.ensure_mapped_batch_for_write([0], [0], 16) == 2
        assert pool_a.allocated_phys_pages == 2 and pool_b.allocated_phys_pages == 2

        # Slot 1 page 0 maps on pool_a (+2), then pool_b OOMs -> pool_a rolls back to 2!
        with pytest.raises(MemoryError, match="SparseKvPagePool OOM"):
            grp.ensure_mapped_batch_for_write([1], [0], 16)
        assert pool_a.allocated_phys_pages == 2
        assert pool_b.allocated_phys_pages == 2
        assert la.slot_mapped_pages(1) == (0, 0)
        assert lb.slot_mapped_pages(1) == (0, 0)
        assert not pool_a.has_uncommitted_fence and not pool_b.has_uncommitted_fence
        la.close()
        lb.close()
        assert pool_a.allocated_phys_pages == 0 and pool_b.allocated_phys_pages == 0


# ---------------------------------------------------------------------------
# 3. Strict validation (bool/np.bool_/float/str, closed + s_len=0, np.integer)
# ---------------------------------------------------------------------------


def test_strict_validation_closed_zero_guards_and_np_integer_acceptance() -> None:
    """Reject bool/np.bool_/float/str with `TypeError` (0 pages), closed+0 with `RuntimeError`, accept `np.integer`."""
    from fast_qwen4.qsa import BatchQSAKVCache, ensure_qwen4_sparse_pages

    pool, _, lock_spy = _make_pool(max_phys_pages=128, page_size_bytes=4096)
    with pool:
        sb0 = SparseKvSlotBuffer(pool, b_slots=4, cap=64, n_kv=2, head_dim=64)
        sb1 = SparseKvSlotBuffer(pool, b_slots=4, cap=64, n_kv=2, head_dim=64)
        grp = SparseKvLayerGroup([sb0, sb1])

        bad_cases: list[tuple[Any, Any, Any]] = [
            ([0], [0], True),
            ([0], [0], False),
            ([0], [0], np.bool_(True)),
            ([0], [0], np.bool_(False)),
            ([0], [0], 1.9),
            ([0], [0], "2"),
            ([0], [0], [True]),
            ([0], [0], [False]),
            ([0], [0], [np.bool_(True)]),
            ([0], [0], [1.9]),
            ([0], [0], ["2"]),
            ([True], [0], 1),
            ([np.bool_(False)], [0], 1),
            ([0.0], [0], 1),
            (["0"], [0], 1),
            ([0], [True], 1),
            ([0], [np.bool_(True)], 1),
            ([0], [1.9], 1),
            ([0], ["0"], 1),
            ([True], [0], 0),
            ([0], [1.9], 0),
            ("0", [0], 1),
            ([0], "0", 1),
        ]
        for target in (sb0, grp):
            lock_spy.reset()
            for s_arg, p_arg, sp_arg in bad_cases:
                with pytest.raises(TypeError):
                    target.ensure_mapped_batch_for_write(s_arg, p_arg, sp_arg)
                assert pool._allocated_pages == 0
            assert lock_spy.acquire_count == 0
            assert pool.allocated_phys_pages == 0

        # Also validate `ensure_mapped_for_write` rejects bool/np.bool_/float/str with TypeError.
        for bad_val in (True, False, np.bool_(True), 1.9, "2"):
            with pytest.raises(TypeError):
                sb0.ensure_mapped_for_write(bad_val, 0, 1)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                sb0.ensure_mapped_for_write(0, bad_val, 1)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                sb0.ensure_mapped_for_write(0, 0, bad_val)  # type: ignore[arg-type]
        assert pool.allocated_phys_pages == 0

        # Valid `np.int32`/`np.int64` scalars and sequences are accepted cleanly!
        assert sb0.ensure_mapped_batch_for_write([np.int32(0)], [np.int64(0)], np.int32(1)) == 1
        assert sb0.ensure_mapped_batch_for_write(
            [np.int64(0), np.int32(1)], [np.int32(1), np.int64(0)], [np.int32(2), np.int64(3)]
        ) == 1
        assert grp.ensure_mapped_batch_for_write(
            [np.int32(0), np.int64(1)], [np.int32(0), np.int64(0)], np.int64(2)
        ) == 2
        assert grp.ensure_mapped_batch_for_write(
            [np.int32(0), np.int64(1)], [np.int32(2), np.int64(2)], [np.int32(1), np.int64(2)]
        ) == 0
        assert sb0.ensure_mapped_for_write(np.int32(2), np.int64(0), np.int32(4)) == 1  # type: ignore[arg-type]

        # Closed buffer & closed layer inside group with `s_len=0`, `[0]`, `-1` raise `RuntimeError`!
        sb1.close()
        for zero_span in (0, -1, [0], [0, 0]):
            slots_z = [0] if not isinstance(zero_span, list) or len(zero_span) == 1 else [0, 1]
            pos_z = [0] * len(slots_z)
            with pytest.raises(RuntimeError, match="SparseKvSlotBuffer is closed"):
                sb1.ensure_mapped_batch_for_write(slots_z, pos_z, zero_span)
            with pytest.raises(RuntimeError, match="SparseKvSlotBuffer is closed"):
                grp.ensure_mapped_batch_for_write(slots_z, pos_z, zero_span)
        with pytest.raises(RuntimeError, match="SparseKvSlotBuffer is closed"):
            sb1.ensure_mapped_for_write(0, 0, 0)
        sb0.close()
        assert pool.allocated_phys_pages == 0

    # Closed pool with open `SparseKvSlotBuffer`, `SparseKvLayerGroup`, and `ensure_qwen4_sparse_pages(..., 0)`!
    pool_c, _, _ = _make_pool(max_phys_pages=128, page_size_bytes=4096)
    sb_open = SparseKvSlotBuffer(pool_c, b_slots=2, cap=64, n_kv=2, head_dim=64)
    grp_open = SparseKvLayerGroup([sb_open])
    qsa_open = BatchQSAKVCache(
        2, 64, 2, 64, 16, compress_ratio=4, dtype=mx.bfloat16, kv_mode="bf16", sparse_pool=pool_c
    )
    qsa_q4 = BatchQSAKVCache(
        2, 64, 2, 64, 16, compress_ratio=4, dtype=mx.bfloat16, kv_mode="q4_quarot",
        group_size=64, bf16_window=False, sparse_pool=pool_c,
    )
    sb_open.ensure_mapped_for_write(0, 0, 16)
    grp_open.ensure_mapped_batch_for_write([0], [0], 1)
    ensure_qwen4_sparse_pages(qsa_open, [0], [0], 16)
    ensure_qwen4_sparse_pages(qsa_q4, [0], [0], 16)

    # Close `qsa_open` directly first -> `ensure_qwen4_sparse_pages(qsa_open, ..., 0)` raises RuntimeError!
    qsa_open.close()
    for zero_span in (0, [0]):
        with pytest.raises(RuntimeError, match="closed"):
            ensure_qwen4_sparse_pages(qsa_open, [0], [0], zero_span)

    # Close underlying pool while `sb_open`, `grp_open`, and `qsa_q4` are still open -> all raise RuntimeError!
    pool_c.close()
    for zero_span in (0, -1, [0]):
        with pytest.raises(RuntimeError, match="SparseKvPagePool is closed"):
            sb_open.ensure_mapped_batch_for_write([0], [0], zero_span)
        with pytest.raises(RuntimeError, match="SparseKvPagePool is closed"):
            grp_open.ensure_mapped_batch_for_write([0], [0], zero_span)
        with pytest.raises(RuntimeError, match="SparseKvPagePool is closed"):
            ensure_qwen4_sparse_pages(qsa_q4, [0], [0], zero_span)
    with pytest.raises(RuntimeError, match="SparseKvPagePool is closed"):
        sb_open.ensure_mapped_for_write(0, 0, 0)
    sb_open.close()
    qsa_q4.close()


# ---------------------------------------------------------------------------
# 4. Uniform `[1]*16` & ragged sequence spans: 0 warm locks & fast-path timing
# ---------------------------------------------------------------------------


def test_8l_layer_group_sequence_spans_zero_warm_locks_and_fastpath_timing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Uniform `[1]*16` and ragged lists hit 0 locks/0 layer calls on 8L `SparseKvLayerGroup`."""
    b_slots = 16
    pool, _, lock_spy = _make_pool(max_phys_pages=4096, page_size_bytes=4096)
    with pool:
        layers = [
            SparseKvSlotBuffer(pool, b_slots=b_slots, cap=128, n_kv=2, head_dim=64)
            for _ in range(8)
        ]
        grp = SparseKvLayerGroup(layers)
        sids = list(range(b_slots))
        # Pre-map pages 0..1 (32 tokens) on all 16 slots across all 8 layers.
        assert grp.ensure_mapped_batch_for_write(sids, [0] * b_slots, 32) == 8 * b_slots * 2

        per_layer_calls = 0
        for ly in layers:
            orig = ly.ensure_mapped_batch_for_write

            def _spy(*a: Any, _orig: Any = orig, **kw: Any) -> int:
                nonlocal per_layer_calls
                per_layer_calls += 1
                return int(_orig(*a, **kw))

            monkeypatch.setattr(ly, "ensure_mapped_batch_for_write", _spy)

        starts = [8] * b_slots
        uniform_list = [1] * b_slots
        uniform_tuple = (1,) * b_slots
        ragged_pos = [(i % 5) + 1 for i in range(b_slots)]
        ragged_with_zero = [0 if (i % 4 == 0) else ((i % 3) + 1) for i in range(b_slots)]

        # 1. All 4 sequence span forms + scalar hit 0 locks and 0 per-layer dispatches on `SparseKvLayerGroup`.
        lock_spy.reset()
        per_layer_calls = 0
        assert grp.ensure_mapped_batch_for_write(sids, starts, 1) == 0
        assert grp.ensure_mapped_batch_for_write(sids, starts, uniform_list) == 0
        assert grp.ensure_mapped_batch_for_write(sids, starts, uniform_tuple) == 0
        assert grp.ensure_mapped_batch_for_write(sids, starts, ragged_pos) == 0
        assert grp.ensure_mapped_batch_for_write(sids, starts, ragged_with_zero) == 0
        assert lock_spy.acquire_count == 0
        assert per_layer_calls == 0

        # 2. Direct `SparseKvSlotBuffer` ALSO hits 0 locks for uniform `[1]*16` and ragged sequences.
        lock_spy.reset()
        assert layers[0].ensure_mapped_batch_for_write(sids, starts, uniform_list) == 0
        assert layers[0].ensure_mapped_batch_for_write(sids, starts, ragged_pos) == 0
        assert layers[0].ensure_mapped_batch_for_write(sids, starts, ragged_with_zero) == 0
        assert lock_spy.acquire_count == 0

        # 3. Clean paired ABBA micro-timing: uniform `[1]*16` and ragged lists stay near scalar `int`
        #    and far faster than forced slow-path locking (`np.int64` slot_ids bypass fast path).
        monkeypatch.undo()
        n_iters = 200
        slow_sids = [np.int64(s) for s in sids]

        def _time_call(s_arg: Any, sp_arg: Any) -> float:
            t0 = time.perf_counter()
            for _ in range(n_iters):
                grp.ensure_mapped_batch_for_write(s_arg, starts, sp_arg)
            return (time.perf_counter() - t0) * 1e6 / n_iters

        # Warm up bytecode/caches.
        _time_call(sids, 1)
        _time_call(sids, uniform_list)
        _time_call(sids, ragged_pos)
        _time_call(slow_sids, uniform_list)

        t_scalar, t_unif, t_rag, t_slow = [], [], [], []
        for _ in range(3):
            t_slow.append(_time_call(slow_sids, uniform_list))
            t_scalar.append(_time_call(sids, 1))
            t_unif.append(_time_call(sids, uniform_list))
            t_rag.append(_time_call(sids, ragged_pos))
            t_rag.append(_time_call(sids, ragged_pos))
            t_unif.append(_time_call(sids, uniform_list))
            t_scalar.append(_time_call(sids, 1))
            t_slow.append(_time_call(slow_sids, uniform_list))

        med_scalar = float(np.median(t_scalar))
        med_unif = float(np.median(t_unif))
        med_rag = float(np.median(t_rag))
        med_slow = float(np.median(t_slow))

        assert med_slow / max(med_unif, 1e-6) >= 8.0, (
            f"Expected >=8x speedup for [1]*16 fast path vs slow locking: "
            f"unif={med_unif:.2f} us vs slow={med_slow:.2f} us"
        )
        assert med_slow / max(med_rag, 1e-6) >= 8.0, (
            f"Expected >=8x speedup for ragged fast path vs slow locking: "
            f"rag={med_rag:.2f} us vs slow={med_slow:.2f} us"
        )
        # Sequence-span fast path should remain within a small factor of scalar `int`.
        assert med_unif <= max(med_scalar * 4.0, med_scalar + 6.0)
        assert med_rag <= max(med_scalar * 4.0, med_scalar + 6.0)

        for ly in layers:
            ly.close()
        assert pool.allocated_phys_pages == 0


# ---------------------------------------------------------------------------
# 5. fast-qwen3 RollingHybridCache: cached atomic SparseKvLayerGroup & 0.0 ULP
# ---------------------------------------------------------------------------


def _make_tiny_qwen3_model(*, n_full_layers: int = 8, seed: int = 19) -> Any:
    from fast_qwen3 import FastQwen3Model, Qwen3Config

    # `full_attention_interval=1` gives `n_full_layers` pure full-attention layers for fast CPU tests,
    # or `full_attention_interval=2` gives hybrid linear + full-attention layers.
    cfg = Qwen3Config(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=n_full_layers * 2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=64,
        vocab_size=128,
        tie_word_embeddings=True,
        full_attention_interval=2,
        linear_num_value_heads=2,
        linear_num_key_heads=2,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        mtp_num_hidden_layers=0,
    )
    mx.random.seed(seed)
    h = cfg.hidden_size
    v = cfg.vocab_size
    inter = cfg.intermediate_size
    q_dim = cfg.num_attention_heads * cfg.head_dim
    kv_dim = cfg.num_key_value_heads * cfg.head_dim
    k_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim
    v_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim
    conv_dim = 2 * k_dim + v_dim

    def r_w(out_d: int, in_d: int) -> mx.array:
        return (mx.random.normal((out_d, in_d)) * 0.04).astype(mx.bfloat16)

    def r_n(dim: int) -> mx.array:
        return (mx.full((dim,), 1.0, dtype=mx.float32) + mx.random.normal((dim,)) * 0.02).astype(
            mx.bfloat16
        )

    w: dict[str, mx.array] = {
        "model.embed_tokens.weight": r_w(v, h),
        "model.norm.weight": r_n(h),
    }
    for i in range(cfg.num_hidden_layers):
        px = f"model.layers.{i}"
        w[f"{px}.input_layernorm.weight"] = r_n(h)
        w[f"{px}.post_attention_layernorm.weight"] = r_n(h)
        if cfg.layer_types[i] == "linear_attention":
            gpx = f"{px}.linear_attn"
            w[f"{gpx}.in_proj_qkv.weight"] = r_w(conv_dim, h)
            w[f"{gpx}.in_proj_z.weight"] = r_w(v_dim, h)
            w[f"{gpx}.in_proj_b.weight"] = r_w(cfg.linear_num_value_heads, h)
            w[f"{gpx}.in_proj_a.weight"] = r_w(cfg.linear_num_value_heads, h)
            w[f"{gpx}.out_proj.weight"] = r_w(h, v_dim)
            w[f"{gpx}.conv1d.weight"] = (
                mx.random.normal((conv_dim, 1, cfg.linear_conv_kernel_dim)) * 0.05
            ).astype(mx.bfloat16)
            w[f"{gpx}.dt_bias"] = mx.ones((cfg.linear_num_value_heads,), dtype=mx.bfloat16) * 0.5
            w[f"{gpx}.A_log"] = mx.zeros((cfg.linear_num_value_heads,), dtype=mx.bfloat16)
            w[f"{gpx}.norm.weight"] = mx.ones((cfg.linear_value_head_dim,), dtype=mx.bfloat16)
        else:
            apx = f"{px}.self_attn"
            w[f"{apx}.q_proj.weight"] = r_w(2 * q_dim, h)
            w[f"{apx}.k_proj.weight"] = r_w(kv_dim, h)
            w[f"{apx}.v_proj.weight"] = r_w(kv_dim, h)
            w[f"{apx}.o_proj.weight"] = r_w(h, q_dim)
            w[f"{apx}.q_norm.weight"] = r_n(cfg.head_dim)
            w[f"{apx}.k_norm.weight"] = r_n(cfg.head_dim)
        mpx = f"{px}.mlp"
        w[f"{mpx}.gate_proj.weight"] = r_w(inter, h)
        w[f"{mpx}.up_proj.weight"] = r_w(inter, h)
        w[f"{mpx}.down_proj.weight"] = r_w(h, inter)

    mx.eval(*w.values())
    return FastQwen3Model(cfg, w, enable_fusion=False)


def test_qwen3_rolling_hybrid_cache_atomic_group_zero_locks_oom_and_zero_ulp_cpu() -> None:
    """`RollingHybridCache.ensure_sparse_pages_for_step`: cached group 0-lock hits, OOM 0 leaks, strict guards, 0.0 ULP."""
    from fast_qwen3.rolling import RollingHybridCache, RollingKVCache, forward_hidden_rolling

    model = _make_tiny_qwen3_model(n_full_layers=8, seed=23)

    # 1. Cached `SparseKvLayerGroup` hit (0 warm locks on scalar & ragged `rem_lens`),
    #    strict `s_len=False` TypeError, closed-pool RuntimeError, and exact 0.0 ULP parity!
    pool, _, lock_spy = _make_pool(max_phys_pages=4096, page_size_bytes=4096)
    with pool:
        rc_sparse = RollingHybridCache(model, b_slots=4, cap=64, sparse_pool=pool)
        rc_dense = RollingHybridCache(model, b_slots=4, cap=64, sparse_pool=None)
        kv_layers = [e for e in rc_sparse.layer_caches if isinstance(e, RollingKVCache)]
        assert len(kv_layers) == 8

        # Strict validation: `s_len=False` / `True` / `1.9` / `"2"` / `[True]` raise TypeError with 0 pages mapped!
        for bad_slen in (False, True, np.bool_(False), 1.9, "2", [True], [1.9], ["2"]):
            with pytest.raises(TypeError):
                rc_sparse.ensure_sparse_pages_for_step([0], [0], bad_slen)  # type: ignore[arg-type]
        assert pool.allocated_phys_pages == 0

        # Warm cached group: pre-map 32 tokens on slots 0..3.
        assert rc_sparse.ensure_sparse_pages_for_step([0, 1, 2, 3], [0, 0, 0, 0], 32) == 8 * 4 * 2
        cached_1 = rc_sparse._sparse_group_cache
        assert cached_1 is not None and cached_1[3] is not None
        assert cached_1[3].is_hoistable is True

        # Warm scalar `s_len=1`, uniform `[1]*4`, and ragged `rem_lens=[12, 8, 5, 16]`: 0 mapping locks & same cached group!
        lock_spy.reset()
        assert rc_sparse.ensure_sparse_pages_for_step([0, 1, 2, 3], [4, 4, 4, 4], 1) == 0
        assert rc_sparse.ensure_sparse_pages_for_step([0, 1, 2, 3], [4, 4, 4, 4], [1, 1, 1, 1]) == 0
        assert rc_sparse.ensure_sparse_pages_for_step([0, 1, 2, 3], [0, 0, 0, 0], [12, 8, 5, 16]) == 0
        assert lock_spy.mapping_acquire_count == 0
        assert rc_sparse._sparse_group_cache is cached_1

        # End-to-end padded cohort prefill (hits `L1919` with ragged `rem_lens`) + rolling decode steps:
        # verify 0 warm mapping locks AND exact 0.0 ULP parity vs dense `RollingHybridCache`!
        prompts_p1 = [
            [5, 6, 7, 8],
            [11, 12, 13, 14],
            [23, 24, 25, 26],
            [32, 33, 34, 35],
        ]
        # Stage 1: uniform prefix [0..4) establishes warm pages [0..16) on all 4 slots.
        h_s1_sp = rc_sparse.prefill_slots([0, 1, 2, 3], prompts_p1, prefill_chunk_size=4)
        h_s1_dn = rc_dense.prefill_slots([0, 1, 2, 3], prompts_p1, prefill_chunk_size=4)
        _assert_zero_ulp(h_s1_sp, h_s1_dn)

        # Stage 2: warm padded cohort continuation (`start_positions=[4, 4, 4, 4]` -> `L1919` ragged
        # `rem_lens=[2, 8, 5, 11]` strictly inside warm page 0 `[0..16)`): MUST hit 0 mapping locks!
        prompts_p2 = [
            prompts_p1[0] + [9, 10],
            prompts_p1[1] + [15, 16, 17, 18, 19, 20, 21, 22],
            prompts_p1[2] + [27, 28, 29, 30, 31],
            prompts_p1[3] + [36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46],
        ]
        lock_spy.reset()
        h_pre_sp = rc_sparse.prefill_slots(
            [0, 1, 2, 3],
            prompts_p2,
            start_positions=[4, 4, 4, 4],
            prefill_chunk_size=12,
        )
        assert lock_spy.mapping_acquire_count == 0, (
            f"Expected 0 warm mapping locks on padded cohort prefill rem_lens (L1919), "
            f"got {lock_spy.mapping_acquire_count}"
        )
        h_pre_dn = rc_dense.prefill_slots(
            [0, 1, 2, 3],
            prompts_p2,
            start_positions=[4, 4, 4, 4],
            prefill_chunk_size=12,
        )
        _assert_zero_ulp(h_pre_sp, h_pre_dn)

        # Pre-map extra headroom so next 4 decode steps are strictly inside warm writable windows.
        cur_pos = [rc_sparse.slot_pos[s] for s in range(4)]
        rc_sparse.ensure_sparse_pages_for_step([0, 1, 2, 3], cur_pos, 8)

        for step in range(4):
            toks = mx.array([[50 + step], [60 + step], [70 + step], [80 + step]], dtype=mx.int32)
            pos = [rc_sparse.slot_pos[s] for s in range(4)]
            vlens = [p + 1 for p in pos]
            lock_spy.reset()
            h_sp = forward_hidden_rolling(model, rc_sparse, toks, [0, 1, 2, 3], pos, vlens)
            assert lock_spy.mapping_acquire_count == 0, (
                f"Expected 0 warm mapping locks on Qwen3 decode step {step}, got {lock_spy.mapping_acquire_count}"
            )
            h_dn = forward_hidden_rolling(model, rc_dense, toks, [0, 1, 2, 3], pos, vlens)
            _assert_zero_ulp(h_sp, h_dn)
            for s in range(4):
                rc_sparse.slot_pos[s] += 1
                rc_sparse.slot_valid_len[s] += 1
                rc_dense.slot_pos[s] += 1
                rc_dense.slot_valid_len[s] += 1

        # Verify cache invalidation/rebuild if a layer's `_sparse_slot` is replaced cleanly.
        orig_grp = rc_sparse._sparse_group_cache[3]
        kv_layers[0]._shared_len = 0
        rc_sparse.reset_slots([0])
        assert orig_grp._cached_retain_epoch == -1
        # Next call remaps slot 0 cleanly and refreshes group cache.
        assert rc_sparse.ensure_sparse_pages_for_step([0], [0], 1) == 8
        assert rc_sparse._sparse_group_cache[3]._cached_retain_epoch == pool._retain_epoch

        # Close `rc_sparse` (external pool still open) -> subsequent call fails closed!
        rc_sparse.close()
        assert rc_sparse._sparse_group_cache is None
        with pytest.raises(RuntimeError, match="RollingHybridCache is closed"):
            rc_sparse.ensure_sparse_pages_for_step([0], [0], 0)
        assert pool.allocated_phys_pages == 0

    # 2. Mid-layer OOM at layer 6/8 on 8-full-attention-layer `RollingHybridCache`: 0 leaked pages!
    #    Geometry: n_kv=2, hd=64, bf16 -> tpp=16 on 4096 B page. 8 layers * 2 phys = 16 pages/slot-page.
    #    Budget = 26 -> slot 0 page 0 uses 16, leaving 10 -> slot 0 page 1 maps layers 0..4 (+10)
    #    then layer 5 (6/8) OOMs -> rolls back all +10 pages -> 0 leaks, 0.0 ULP on committed KV!
    pool_oom, _, _ = _make_pool(max_phys_pages=26, page_size_bytes=4096)
    with pool_oom:
        rc_oom = RollingHybridCache(model, b_slots=2, cap=64, sparse_pool=pool_oom)
        # Prefill 12 tokens into slot 0 (maps page 0 across all 8 full-attn layers = 16 phys pages).
        p0 = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
        rc_oom.prefill_slots([0], [p0], prefill_chunk_size=12)
        live_before = pool_oom.allocated_phys_pages
        assert live_before == 16
        kv_oom = [e for e in rc_oom.layer_caches if isinstance(e, RollingKVCache)]
        k_snap = [mx.contiguous(e.k_buf[0, :12]) for e in kv_oom]
        v_snap = [mx.contiguous(e.v_buf[0, :12]) for e in kv_oom]

        # Attempt to map page 1 ([16..32)) -> OOM at layer 6/8!
        with pytest.raises(MemoryError, match="SparseKvPagePool OOM"):
            rc_oom.ensure_sparse_pages_for_step([0], [16], 16)

        assert pool_oom.allocated_phys_pages == live_before
        assert not pool_oom.has_uncommitted_fence
        for ly, ks, vs in zip(kv_oom, k_snap, v_snap):
            assert ly._sparse_slot is not None
            assert ly._sparse_slot.slot_mapped_pages(0) == (1, 1)
            assert ly._sparse_slot._slot_k_pages[0][1] is None
            _assert_zero_ulp(ly.k_buf[0, :12], ks)
            _assert_zero_ulp(ly.v_buf[0, :12], vs)

        # Close pool directly while `rc_oom` is open -> fails closed with `RuntimeError` (no crash in finally)!
        pool_oom.close()
        for zero_span in (0, 1, [0]):
            with pytest.raises(RuntimeError, match="SparseKvPagePool is closed"):
                rc_oom.ensure_sparse_pages_for_step([0], [0], zero_span)
        rc_oom.close()


# ---------------------------------------------------------------------------
# 6. Blind-review regression tests (Findings 1-5)
# ---------------------------------------------------------------------------


def test_review_findings_1_to_5_regressions_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover blind-review Findings 1-5: NumPy 2 `_is_bool_like`, uniform_sh>0 bytes/str, fence fault isolation, QSA touched/closed/n_slots=0, and hetero->uniform re-promotion."""
    from fast_qwen3.rolling import RollingHybridCache, RollingKVCache
    from fast_qwen4.qsa import BatchQSAKVCache, ensure_qwen4_sparse_pages

    # Finding 2: NumPy 2.x `np.bool_(True)` has `__name__ == "bool"`, so `_is_bool_like` MUST return True!
    assert skv._is_bool_like(np.bool_(True)) is True
    assert skv._is_bool_like(np.bool_(False)) is True
    assert skv._is_bool_like(True) is True
    assert skv._is_bool_like(False) is True
    assert skv._is_bool_like(1) is False
    assert skv._is_bool_like(np.int32(1)) is False
    with pytest.raises(TypeError):
        require_strict_int(np.bool_(True), "x")
    with pytest.raises(ValueError, match="must be an int"):
        skv._as_strict_int(np.bool_(True), "x")

    # Finding 1 & Finding 5: `RollingHybridCache` with `uniform_sh > 0` rejects `bytes`/`bytearray`/empty-`str`,
    # and hetero -> uniform `_shared_len` re-promotes back to a hoisted `SparseKvLayerGroup` with 0 warm locks!
    model = _make_tiny_qwen3_model(n_full_layers=4, seed=31)
    pool_q3, _, lock_q3 = _make_pool(max_phys_pages=512, page_size_bytes=4096)
    with pool_q3:
        rc = RollingHybridCache(model, b_slots=2, cap=64, sparse_pool=pool_q3)
        kv_layers = [e for e in rc.layer_caches if isinstance(e, RollingKVCache)]
        assert len(kv_layers) == 4
        for ly in kv_layers:
            ly._shared_len = 8

        # Finding 1: `uniform_sh > 0` rejects `bytes`, `bytearray`, empty `str`/`bytes`/`bytearray`!
        for bad_sids, bad_pos, sl in (
            ([0], b"\x10", 1),
            ([0], bytearray(b"\x10"), 1),
            ([], "", 1),
            ([], b"", 1),
            ([], bytearray(), 1),
            ([0], "8", 1),
        ):
            with pytest.raises(TypeError):
                rc.ensure_sparse_pages_for_step(bad_sids, bad_pos, sl)  # type: ignore[arg-type]
        assert pool_q3.allocated_phys_pages == 0

        # Valid `uniform_sh > 0` mapping succeeds and warms hoisted group.
        assert rc.ensure_sparse_pages_for_step([0], [8], 1) == 4
        assert rc._sparse_group_cache is not None and rc._sparse_group_cache[3] is not None
        assert rc._sparse_group_cache[4] == 8
        lock_q3.reset()
        assert rc.ensure_sparse_pages_for_step([0], [9], 1) == 0
        assert lock_q3.mapping_acquire_count == 0

        # Finding 5: diverge one layer's `_shared_len` -> falls back to hetero (`grp is None, uniform_sh is None`),
        # then converge all layers to equal `_shared_len = 4` -> MUST re-promote back to hoisted `SparseKvLayerGroup`!
        kv_layers[0]._shared_len = 4
        assert rc.ensure_sparse_pages_for_step([0], [8], 1) == 0
        assert rc._sparse_group_cache is not None
        assert rc._sparse_group_cache[3] is None and rc._sparse_group_cache[4] is None

        for ly in kv_layers:
            ly._shared_len = 4
        assert rc.ensure_sparse_pages_for_step([0], [4], 1) == 0
        assert rc._sparse_group_cache is not None
        assert rc._sparse_group_cache[3] is not None and rc._sparse_group_cache[4] == 4
        assert rc._sparse_group_cache[3].is_hoistable is True
        lock_q3.reset()
        assert rc.ensure_sparse_pages_for_step([0], [5], 1) == 0
        assert lock_q3.mapping_acquire_count == 0
        rc.close()
        assert pool_q3.allocated_phys_pages == 0

    # Finding 3: Multi-pool `commit_map_fence()` fault during OOM MUST NOT mask `MemoryError` AND
    # MUST still roll back remaining pools cleanly (`SparseKvLayerGroup`, `rollback_sparse_targets`, & `ensure_qwen4_sparse_pages`)!
    pool_a, _, _ = _make_pool(max_phys_pages=16, page_size_bytes=4096)
    pool_b, _, _ = _make_pool(max_phys_pages=16, page_size_bytes=4096)
    pool_c, _, _ = _make_pool(max_phys_pages=2, page_size_bytes=4096)
    with pool_a, pool_b, pool_c:
        la = SparseKvSlotBuffer(pool_a, b_slots=2, cap=64, n_kv=2, head_dim=64)
        lb = SparseKvSlotBuffer(pool_b, b_slots=2, cap=64, n_kv=2, head_dim=64)
        lc = SparseKvSlotBuffer(pool_c, b_slots=2, cap=64, n_kv=2, head_dim=64)
        grp3 = SparseKvLayerGroup([la, lb, lc])
        # Fill pool_c (2/2) on slot 0.
        assert grp3.ensure_mapped_batch_for_write([0], [0], 16) == 3
        assert pool_a.allocated_phys_pages == 2
        assert pool_b.allocated_phys_pages == 2
        assert pool_c.allocated_phys_pages == 2

        # Inject permanent `commit_map_fence()` fault on `pool_a` during slot 1 OOM on `pool_c`.
        orig_commit_a = pool_a.commit_map_fence

        def _failing_commit_a() -> None:
            raise RuntimeError("injected pool_a commit_map_fence fault")

        monkeypatch.setattr(pool_a, "commit_map_fence", _failing_commit_a)
        with pytest.raises(MemoryError, match="SparseKvPagePool OOM"):
            grp3.ensure_mapped_batch_for_write([1], [0], 16)

        # `MemoryError` was NOT masked by `RuntimeError`, and `pool_b` STILL rolled back to 0 leaks!
        assert pool_b.allocated_phys_pages == 2
        assert lb.slot_mapped_pages(1) == (0, 0)
        assert not pool_b.has_uncommitted_fence

        # Restore `pool_a.commit_map_fence`, clean up `pool_a`, and also verify direct `rollback_sparse_targets`
        # isolates per-pool commit faults so pool_b rolls back cleanly.
        monkeypatch.setattr(pool_a, "commit_map_fence", orig_commit_a)
        la.close()
        lb.close()
        lc.close()

        # Direct `rollback_sparse_targets` per-pool exception isolation:
        la2 = SparseKvSlotBuffer(pool_a, b_slots=2, cap=64, n_kv=2, head_dim=64)
        lb2 = SparseKvSlotBuffer(pool_b, b_slots=2, cap=64, n_kv=2, head_dim=64)
        pre_u, pre_d = snapshot_sparse_targets([la2, lb2], [0], [0], 16)
        la2.ensure_mapped_batch_for_write([0], [0], 16, deferred_fence=True)
        lb2.ensure_mapped_batch_for_write([0], [0], 16, deferred_fence=True)
        assert pool_a.allocated_phys_pages == 2 and pool_b.allocated_phys_pages == 2
        monkeypatch.setattr(pool_a, "commit_map_fence", _failing_commit_a)
        rollback_sparse_targets(pre_u, pre_d)
        assert pool_b.allocated_phys_pages == 0
        assert lb2.slot_mapped_pages(0) == (0, 0)
        assert not pool_b.has_uncommitted_fence
        monkeypatch.setattr(pool_a, "commit_map_fence", orig_commit_a)
        la2.close()
        lb2.close()

        # Multi-group multi-pool `ensure_qwen4_sparse_pages`:
        # (a) When only pool_a maps new pages (pool_b already warm), pool_b gets 0 spurious commit_map_fence calls!
        # (b) When pool_c OOMs and pool_a's commit_map_fence raises, original MemoryError propagates & pool_b rolls back!
        q_a = BatchQSAKVCache(
            2, 64, 2, 64, 16, compress_ratio=4, dtype=mx.bfloat16, kv_mode="q4_quarot",
            group_size=64, bf16_window=False, sparse_pool=pool_a,
        )
        q_b = BatchQSAKVCache(
            2, 64, 2, 64, 16, compress_ratio=4, dtype=mx.bfloat16, kv_mode="q4_quarot",
            group_size=64, bf16_window=False, sparse_pool=pool_b,
        )
        # Pre-map slot 0 on q_b only (6 phys pages: 3 planes * 2 K/V).
        ensure_qwen4_sparse_pages(q_b, [0], [0], 16)
        commits_b_before = pool_b._backend.commit_map_fences  # type: ignore[attr-defined]
        ensure_qwen4_sparse_pages(SimpleNamespace(layers=[q_a, q_b]), [0], [0], 16)
        assert pool_b._backend.commit_map_fences == commits_b_before  # type: ignore[attr-defined]

        # Now inject OOM on q_a's 3rd plane (bias) + failing commit_map_fence on pool_a during slot 1 mapping:
        assert q_a._sparse is not None
        monkeypatch.setattr(
            q_a._sparse.planes[2],
            "ensure_mapped_batch_for_write",
            lambda *a, **kw: (_ for _ in ()).throw(MemoryError("injected qsa bias OOM")),
        )
        monkeypatch.setattr(pool_a, "commit_map_fence", _failing_commit_a)
        alloc_b_before = pool_b.allocated_phys_pages
        with pytest.raises(MemoryError, match="injected qsa bias OOM"):
            ensure_qwen4_sparse_pages(SimpleNamespace(layers=[q_a, q_b]), [1], [0], 16)
        assert pool_b.allocated_phys_pages == alloc_b_before
        assert q_b._sparse is not None and q_b._sparse.slot_mapped_pages(1) == (0, 0)
        assert not pool_b.has_uncommitted_fence
        monkeypatch.setattr(pool_a, "commit_map_fence", orig_commit_a)
        q_a.close()
        q_b.close()

    # Finding 4: QSA `mark_slots_touched` only touches positive spans (never `[-1]`/`[999]` on `s_len=0`),
    # direct `_sparse.close()` fails closed on `ensure_qwen4_sparse_pages`, and `n_slots == 0` validates args before pool open!
    pool_f4, _, _ = _make_pool(max_phys_pages=128, page_size_bytes=4096)
    with pool_f4:
        c_bf = BatchQSAKVCache(
            2, 64, 2, 64, 16, compress_ratio=4, dtype=mx.bfloat16, kv_mode="bf16", sparse_pool=pool_f4
        )
        c_q4 = BatchQSAKVCache(
            2, 64, 2, 64, 16, compress_ratio=4, dtype=mx.bfloat16, kv_mode="q4_quarot",
            group_size=64, bf16_window=False, sparse_pool=pool_f4,
        )
        assert c_bf._sparse is not None and c_q4._sparse is not None

        # `[-1]` and `[999]` with `s_len=0` must return 0 without IndexError or corrupting `_slot_touched`!
        for c_cur in (c_bf, c_q4):
            assert c_cur._sparse is not None
            assert ensure_qwen4_sparse_pages(c_cur, [-1], [0], 0) == 0
            assert ensure_qwen4_sparse_pages(c_cur, [999], [0], 0) == 0
            assert c_cur._sparse.ensure_mapped([-1], [0], 0) == 0
            assert c_cur._sparse.ensure_mapped([999], [0], 0) == 0
            assert c_cur._sparse._slot_touched == [False, False]

            # Mixed `[1, 0]` only marks slot 0 touched (never out-of-range `[999]` or 0-span slot 1!).
            assert ensure_qwen4_sparse_pages(c_cur, [0, 999], [0, 0], [1, 0]) >= 1
            assert c_cur._sparse._slot_touched == [True, False]
            # Warm fast-path hit with `[1, 0]` also leaves slot 1 untouched!
            assert ensure_qwen4_sparse_pages(c_cur, [0, 1], [0, 0], [1, 0]) == 0
            assert c_cur._sparse._slot_touched == [True, False]
            assert c_cur._sparse.ensure_mapped([0, 1], [0, 0], [1, 0]) == 0
            assert c_cur._sparse._slot_touched == [True, False]

        # Direct `c_bf._sparse.close()` (without `c_bf.close()`) fails closed on `ensure_qwen4_sparse_pages`!
        c_bf._sparse.close()
        assert c_bf._closed is False and c_bf._sparse.closed is True
        with pytest.raises(RuntimeError, match="BatchQSAKVCache is closed"):
            ensure_qwen4_sparse_pages(c_bf, [0], [0], 0)
        with pytest.raises(RuntimeError, match="BatchQSAKVCache is closed"):
            ensure_qwen4_sparse_pages(SimpleNamespace(layers=[c_bf]), [0], [0], 0)

        # `n_slots == 0` validates invalid args BEFORE `pool._require_open()` (consistency with `n_slots > 0`).
        pool_f4.close()
        with pytest.raises(TypeError):
            c_q4._sparse.ensure_mapped([], [], True)
        with pytest.raises(RuntimeError, match="SparseKvPagePool is closed"):
            c_q4._sparse.ensure_mapped([], [], 0)
        c_bf.close()
        c_q4.close()
