"""Pure-CPU verification suite for Lane BU1 (`fs-r57l`, `fs-d10e`, `fs-jh2y`, `fs-dosf` Part B).

Covers all 4 tickets under `FAST_SILICON_CPU_ONLY=1` with 0 GPU locks:
  1. `fs-r57l`: `_bf16_sdpa_with_lse` 2D/3D/4D GQA masks & masked K/V NaN/zero-collapse guards,
     `fused_quantized_sdpa` additive `-inf` masked K/V NaN & all-`-inf` empty-row guards,
     and `Qwen4SparseAttention._sparse(use_win=True)` `vq_e[1]/vq_e[2]` & `v_win_bw` NaN guards.
  2. `fs-d10e`: `SparseKvSlotBuffer.close()` zero-UAF teardown order, `rollback_sparse_targets`
     `KeyboardInterrupt` zero-leak fence, `QuantizedKVCache.append_ragged` OOM zero-leak &
     non-window split-brain fix, Qwen3 `RollingHybridCache.alias_prefix_from_slot` Layer-0 restore,
     and all 4 outer `except BaseException:` `commit_map_fence()` KI restore guards.
  3. `fs-jh2y`: `cold_head._darwin_pread_into_addr` & `_pread_exact` 1 GiB chunk cap + `EINTR`,
     all 3 remaining `BitWovenQ8ColdLMHead` F16 `s_q8 > 4094` overflow paths (0 spurious SSD/Q8
     re-work at 0.0 ULP parity), `safetensors_stream` 3-tuple `TensorLocation` dtype guard, and
     zero-copy `StreamingSafetensorsWriter` & `run_reversible_zero_probe` (`< 0.1 MiB` on 32 MiB).
  4. `fs-dosf` Part B: `DiskBackedShardedEmbedding._read_sidecar_run` (`<= 1.1x` peak on `>= 15 MiB`)
     and `DeviceResidentShardedPLE._stream_load_from_disk` via `_read_at_into` (0 double-copies).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import ctypes
import errno
import hashlib
import math
import os
from pathlib import Path
import site
import subprocess
import sys
import tracemalloc
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from fast_shared import cold_head as cold_head_mod
from fast_shared.cold_head import (
    BitWovenQ8ColdLMHead,
    _PREADV_MAX_CHUNK_BYTES,
    _darwin_pread_into_addr,
    _pread_exact,
    pack_q8_g64_to_hi4_lo4,
    save_q8_g64_bitwoven_safetensors,
)
from fast_shared.kv_quant import (
    QuantizedKVCache,
    _bf16_sdpa_with_lse,
    fused_quantized_sdpa,
)
from fast_shared.safetensors_stream import (
    RawTensor,
    StreamingSafetensorsWriter,
    TensorLocation,
    load_safetensors_dir,
    run_reversible_zero_probe,
    scan_safetensors_file,
    write_safetensors_file,
    write_safetensors_raw_atomic,
)
from fast_shared.sparse_kv import (
    SparseKvPagePool,
    SparseKvSlotBuffer,
    rollback_sparse_targets,
)
from fast_qwen3.rolling import RollingHybridCache
from fast_qwen4.ple import (
    DeviceResidentShardedPLE,
    DiskBackedShardedEmbedding,
    build_ple_sidecar,
)
from fast_qwen4.qsa import (
    BatchQSAKVCache,
    QSASelection,
    Qwen4SparseAttention,
    _SparseQSAKVStorage,
)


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
# Strict v2p==py & GPU-UAF Mock Backend for `fs-d10e`
# ---------------------------------------------------------------------------


class _StrictV2pBackend:
    """Physical-page-accurate CPU mock tracking live GPU v2p mappings and UAF checks."""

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
        self.release_vbuf_hook: Callable[[int, int], None] | None = None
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
        del ctx_ptr
        return True

    def same_as_default_device(self, ctx_ptr: int) -> bool:
        del ctx_ptr
        return True

    def page_size_bytes(self, ctx_ptr: int) -> int:
        del ctx_ptr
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
        del sync_reclaim
        c = self._ctxs.get(int(ctx_ptr))
        if c is not None:
            c["allocated_slabs"].discard(int(slab_id))

    def sweep_reclaims(self, ctx_ptr: int, sync_wait: bool) -> int:
        del ctx_ptr, sync_wait
        return 0

    def alloc_virtual_buffer(self, ctx_ptr: int, n_pages: int) -> tuple[int, int, int]:
        c = self._ctxs[int(ctx_ptr)]
        bid = c["next_buf"]
        c["next_buf"] += 1
        c["vbufs"][bid] = {
            "n_pages": int(n_pages),
            "v2p": {},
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
        c = self._ctxs[int(ctx_ptr)]
        vb = c["vbufs"][int(buf_id)]
        dt_map = {
            "bfloat16": mx.bfloat16,
            "float16": mx.float16,
            "float32": mx.float32,  # guard: allow-fp32
            "uint32": mx.uint32,
            "int8": mx.int8,
            "uint8": mx.uint8,
        }
        arr = mx.zeros(tuple(int(d) for d in shape), dtype=dt_map[str(dtype_name)])
        mx.eval(arr)  # guard: allow-eval
        vb["arr_id"] = id(arr)
        self._arr_to_buf[id(arr)] = (int(ctx_ptr), int(buf_id))
        self._keep_arrays[id(arr)] = arr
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
        del sync_mode
        if self.map_hook is not None:
            self.map_hook(int(ctx_ptr), int(buf_id), list(virt_pages), list(phys_pages))
        c = self._ctxs[int(ctx_ptr)]
        vb = c["vbufs"][int(buf_id)]
        sp = c["slab_pages"]
        for vp, pp in zip(virt_pages, phys_pages, strict=True):
            vb["v2p"][int(vp)] = int(pp)
            c["allocated_slabs"].add(int(pp) // sp)

    def unmap_pages(
        self, ctx_ptr: int, buf_id: int, virt_pages: Sequence[int], sync_mode: int
    ) -> None:
        del sync_mode
        if self.unmap_hook is not None:
            self.unmap_hook(int(ctx_ptr), int(buf_id), list(virt_pages))
        vb = self._ctxs[int(ctx_ptr)]["vbufs"][int(buf_id)]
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
        del virt_pages, page_size_bytes
        self.zero_calls += 1
        return (k_arr, None) if (single_buffer or v_arr is None) else (k_arr, v_arr)

    def alias_fence(
        self, ctx_ptr: int, k_arr: mx.array, v_arr: mx.array
    ) -> tuple[mx.array, mx.array]:
        del ctx_ptr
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
        del src_arr, old_phys_pages
        if self.cow_hook is not None:
            self.cow_hook(int(ctx_ptr), int(buf_id), list(src_vpages), list(dst_phys_pages))
        c = self._ctxs[int(ctx_ptr)]
        vb = c["vbufs"][int(buf_id)]
        sp = c["slab_pages"]
        for vp, npg in zip(src_vpages, dst_phys_pages, strict=True):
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
        del k_src, v_src, slot_ids, start_pos, valid_lens, src_is_bthd, dst_is_bhtd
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
        del k_src, v_src, slot_ids, positions, src_is_bthd, dst_is_bhtd
        return (k_dst, None) if (single_buffer or v_dst is None) else (k_dst, v_dst)

    def uaf_count(self, pool: SparseKvPagePool) -> int:
        c = self._ctxs.get(int(pool._ctx))
        if c is None:
            return 0
        uaf = 0
        for vb in c["vbufs"].values():
            for pp in vb["v2p"].values():
                if pp < 0 or pp >= pool.max_phys_pages or pool._refcounts[pp] <= 0:
                    uaf += 1
        return uaf

    def audit(
        self, pool: SparseKvPagePool, slot_bufs: Sequence[SparseKvSlotBuffer]
    ) -> tuple[int, int]:
        c = self._ctxs.get(int(pool._ctx))
        if c is None:
            return (0, 0)
        uaf = self.uaf_count(pool)
        desync = 0
        for sb in slot_bufs:
            if sb._closed:
                continue
            for is_v, bid, table in (
                (False, sb._k_buf_id, sb._slot_k_pages),
                (True, sb._v_buf_id, sb._slot_v_pages),
            ):
                if is_v and sb.single_buffer:
                    continue
                if bid < 0:
                    continue
                vb = c["vbufs"].get(bid)
                if vb is None:
                    desync += 1
                    continue
                expected: dict[int, int] = {}
                for sid in range(sb.b_slots):
                    for lp in range(sb.pages_per_slot):
                        pp = table[sid][lp]
                        if pp is not None:
                            expected[sb._virt_page(sid, lp)] = pp
                if vb["v2p"] != expected:
                    desync += 1
        return (uaf, desync)


def _make_pool_and_sb(
    *,
    b_slots: int = 2,
    cap: int = 64,
    n_kv: int = 2,
    head_dim: int = 64,
    dtype_name: str = "uint8",
    max_phys_pages: int = 64,
    page_size_bytes: int = 4096,
) -> tuple[_StrictV2pBackend, SparseKvPagePool, SparseKvSlotBuffer]:
    be = _StrictV2pBackend(page_size_bytes=page_size_bytes)
    pool = SparseKvPagePool(
        max_phys_pages=max_phys_pages,
        page_size_bytes=page_size_bytes,
        slab_pages=16,
        backend=be,
    )
    sb = SparseKvSlotBuffer(
        pool,
        b_slots=b_slots,
        cap=cap,
        n_kv=n_kv,
        head_dim=head_dim,
        dtype_name=dtype_name,
    )
    return be, pool, sb


def _dense_bf16_sdpa_ref(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    *,
    scale: float,
    mask: mx.array | None,
) -> tuple[mx.array, mx.array]:
    b, n_q, l_q, d = map(int, q.shape)
    n_kv = int(k.shape[1])
    n_rep = n_q // n_kv
    k_rep = mx.repeat(k, n_rep, axis=1) if n_rep > 1 else k
    v_rep = mx.repeat(v, n_rep, axis=1) if n_rep > 1 else v
    q_s = q * mx.array(scale, dtype=q.dtype)
    scores = mx.matmul(q_s, k_rep.swapaxes(-1, -2)).astype(mx.float32)  # guard: allow-fp32
    if mask is not None:
        m = mask
        if m.ndim == 2:
            m = m[None, None, :, :]
        elif m.ndim == 3:
            m = m[:, None, :, :]
        elif m.ndim == 4 and int(m.shape[1]) == n_kv and n_rep > 1:
            m = mx.repeat(m, n_rep, axis=1)
        if m.dtype == mx.bool_:
            valid = m
            scores = mx.where(valid, scores, mx.array(-1e38, dtype=mx.float32))  # guard: allow-fp32
        else:
            m_cast = m.astype(q.dtype)
            valid = m_cast > mx.array(-math.inf, dtype=q.dtype)
            safe_m = mx.where(valid, m_cast, mx.array(0.0, dtype=q.dtype))
            scores = (mx.matmul(q_s, k_rep.swapaxes(-1, -2)) + safe_m).astype(mx.float32)  # guard: allow-fp32
            scores = mx.where(valid, scores, mx.array(-1e38, dtype=mx.float32))  # guard: allow-fp32
    else:
        valid = mx.ones(scores.shape, dtype=mx.bool_)
    any_v = mx.any(valid, axis=-1, keepdims=True)
    m_f32 = mx.max(scores, axis=-1, keepdims=True)
    shifted = mx.where(scores == m_f32, mx.array(0.0, dtype=mx.float32), scores - m_f32)  # guard: allow-fp32
    exp_s = mx.where(valid, mx.exp(shifted), mx.array(0.0, dtype=mx.float32))  # guard: allow-fp32
    l_f32 = mx.sum(exp_s, axis=-1, keepdims=True)
    has_mass = any_v & (l_f32 > mx.array(0.0, dtype=mx.float32))  # guard: allow-fp32
    eps = mx.array(1e-38, dtype=mx.float32)  # guard: allow-fp32
    probs = mx.where(has_mass, exp_s / mx.maximum(l_f32, eps), mx.array(0.0, dtype=mx.float32)).astype(q.dtype)  # guard: allow-fp32
    lse = mx.where(
        has_mass,
        (m_f32 + mx.log(mx.maximum(l_f32, eps))) * (1.0 / math.log(2.0)),
        mx.array(-1e38, dtype=mx.float32),  # guard: allow-fp32
    )
    out = mx.matmul(probs, v_rep)
    out = mx.where(lse > mx.array(-1e30, dtype=mx.float32), out, mx.array(0.0, dtype=out.dtype))  # guard: allow-fp32
    mx.eval(out, lse)  # guard: allow-eval
    return out, lse


# ---------------------------------------------------------------------------
# 1. P1 fs-r57l (Parts A & B)
# ---------------------------------------------------------------------------


def test_fs_r57l_part_a_bf16_sdpa_gqa_masks_and_nan_guards_cpu() -> None:
    rng = np.random.default_rng(101)
    n_kv, n_rep, l_q, l_k, d = 2, 2, 2, 6, 16
    n_q = n_kv * n_rep
    scale = 1.0 / math.sqrt(d)

    # 2D, 3D (B==n_rep=2 AND B!=n_rep=3), and 4D (B, 1|n_kv|n_q, l_q, l_k) masks
    for b in (2, 3):
        q = mx.array(rng.normal(size=(b, n_q, l_q, d)).astype(np.float32)).astype(mx.bfloat16)  # guard: allow-fp32
        k = mx.array(rng.normal(size=(b, n_kv, l_k, d)).astype(np.float32)).astype(mx.bfloat16)  # guard: allow-fp32
        v = mx.array(rng.normal(size=(b, n_kv, l_k, d)).astype(np.float32)).astype(mx.bfloat16)  # guard: allow-fp32
        mx.eval(q, k, v)  # guard: allow-eval

        masks_bool: list[tuple[str, mx.array]] = [
            ("2d", mx.array([[True, True, True, False, False, False], [True, True, True, True, False, False]])),
            (
                f"3d_b{b}",
                mx.array(
                    [
                        [
                            [j <= (i + 1 + bi) for j in range(l_k)]
                            for i in range(l_q)
                        ]
                        for bi in range(b)
                    ],
                    dtype=mx.bool_,
                ),
            ),
            (
                f"4d_1_b{b}",
                mx.array(
                    [[[[j <= (i + bi) for j in range(l_k)] for i in range(l_q)]] for bi in range(b)],
                    dtype=mx.bool_,
                ),
            ),
            (
                f"4d_nkv_b{b}",
                mx.array(
                    [
                        [[[j <= (i + bi + kv) for j in range(l_k)] for i in range(l_q)] for kv in range(n_kv)]
                        for bi in range(b)
                    ],
                    dtype=mx.bool_,
                ),
            ),
            (
                f"4d_nq_b{b}",
                mx.array(
                    [
                        [[[j <= ((i + bi + h) % (l_k - 1)) for j in range(l_k)] for i in range(l_q)] for h in range(n_q)]
                        for bi in range(b)
                    ],
                    dtype=mx.bool_,
                ),
            ),
        ]

        for label, mb in masks_bool:
            # Boolean mask: 0.0 ULP exact parity
            got_o, got_lse = _bf16_sdpa_with_lse(q, k, v, scale=scale, mask=mb)
            ref_o, ref_lse = _dense_bf16_sdpa_ref(q, k, v, scale=scale, mask=mb)
            mx.eval(got_o, got_lse)  # guard: allow-eval
            assert np.array_equal(
                np.asarray(got_o.view(mx.uint16)), np.asarray(ref_o.view(mx.uint16))
            ), f"bool output mismatch for {label}"
            assert np.array_equal(
                np.asarray(got_lse, dtype=np.float32).view(np.uint32),
                np.asarray(ref_lse, dtype=np.float32).view(np.uint32),
            ), f"bool lse mismatch for {label}"

            # Additive float mask (with finite biases + -inf): 0.0 ULP exact parity
            bias = mx.array(rng.uniform(-0.5, 0.5, size=mb.shape).astype(np.float32)).astype(mx.bfloat16)  # guard: allow-fp32
            mf = mx.where(mb, bias, mx.array(-math.inf, dtype=mx.bfloat16))
            got_of, got_lsef = _bf16_sdpa_with_lse(q, k, v, scale=scale, mask=mf)
            ref_of, ref_lsef = _dense_bf16_sdpa_ref(q, k, v, scale=scale, mask=mf)
            mx.eval(got_of, got_lsef)  # guard: allow-eval
            assert np.array_equal(
                np.asarray(got_of.view(mx.uint16)), np.asarray(ref_of.view(mx.uint16))
            ), f"float output mismatch for {label}"
            assert np.array_equal(
                np.asarray(got_lsef, dtype=np.float32).view(np.uint32),
                np.asarray(ref_lsef, dtype=np.float32).view(np.uint32),
            ), f"float lse mismatch for {label}"

    # Masked v_bf16 NaN (bool & additive -inf) and masked k_bf16 NaN (additive -inf, no zero-collapse!)
    b = 2
    q = mx.array(rng.normal(size=(b, n_q, l_q, d)).astype(np.float32)).astype(mx.bfloat16)  # guard: allow-fp32
    k_clean = mx.array(rng.normal(size=(b, n_kv, l_k, d)).astype(np.float32)).astype(mx.bfloat16)  # guard: allow-fp32
    v_clean = mx.array(rng.normal(size=(b, n_kv, l_k, d)).astype(np.float32)).astype(mx.bfloat16)  # guard: allow-fp32
    k_nan_np = np.asarray(k_clean.astype(mx.float32), dtype=np.float32).copy()  # guard: allow-fp32
    v_nan_np = np.asarray(v_clean.astype(mx.float32), dtype=np.float32).copy()  # guard: allow-fp32
    k_nan_np[:, :, 4:, :] = np.nan
    v_nan_np[:, :, 4:, :] = np.nan
    k_nan = mx.array(k_nan_np).astype(mx.bfloat16)
    v_nan = mx.array(v_nan_np).astype(mx.bfloat16)

    m_bool = mx.array([[[[True, True, True, True, False, False], [False, False, False, False, False, False]]]])
    m_add = mx.where(m_bool, mx.array(0.0, dtype=mx.bfloat16), mx.array(-math.inf, dtype=mx.bfloat16))

    ref_o, ref_lse = _bf16_sdpa_with_lse(q, k_clean, v_clean, scale=scale, mask=m_bool)
    got_b, got_lse_b = _bf16_sdpa_with_lse(q, k_nan, v_nan, scale=scale, mask=m_bool)
    got_f, got_lse_f = _bf16_sdpa_with_lse(q, k_nan, v_nan, scale=scale, mask=m_add)
    mx.eval(ref_o, ref_lse, got_b, got_lse_b, got_f, got_lse_f)  # guard: allow-eval

    for tag, go, gl in (("bool", got_b, got_lse_b), ("add_inf", got_f, got_lse_f)):
        go_f = np.asarray(go.astype(mx.float32))  # guard: allow-fp32
        gl_f = np.asarray(gl, dtype=np.float32)
        assert not np.isnan(go_f).any(), f"{tag}: NaNs leaked into _bf16_sdpa_with_lse output"
        assert np.array_equal(
            np.asarray(go.view(mx.uint16)), np.asarray(ref_o.view(mx.uint16))
        ), f"{tag}: output diff / zero-collapse"
        assert np.array_equal(
            gl_f.view(np.uint32), np.asarray(ref_lse, dtype=np.float32).view(np.uint32)
        ), f"{tag}: LSE diff / zero-collapse"
        # Row 1 is all-masked -> exact 0.0 and lse == -1e38
        assert np.all(go_f[:, :, 1, :] == 0.0)
        assert np.all(gl_f[:, :, 1, :] == np.float32(-1e38))


def test_fs_r57l_part_a_fused_quantized_sdpa_additive_inf_and_empty_rows_cpu() -> None:
    rng = np.random.default_rng(202)
    b, n_kv, n_rep, l_q, d = 2, 2, 2, 2, 64
    n_q = n_kv * n_rep
    n_sinks, l_sealed, n_hot = 2, 4, 2
    total_k = n_sinks + l_sealed + n_hot
    scale = 1.0 / math.sqrt(d)

    q = mx.array(rng.normal(size=(b, n_q, l_q, d)).astype(np.float32)).astype(mx.bfloat16)  # guard: allow-fp32
    k_q_f = mx.array(rng.normal(size=(b, n_kv, l_sealed, d)).astype(np.float32)).astype(mx.bfloat16)  # guard: allow-fp32
    v_q_f = mx.array(rng.normal(size=(b, n_kv, l_sealed, d)).astype(np.float32)).astype(mx.bfloat16)  # guard: allow-fp32
    qk_clean = mx.quantize(k_q_f, group_size=64, bits=8)
    qv_clean = mx.quantize(v_q_f, group_size=64, bits=8)
    ks_clean = mx.array(rng.normal(size=(b, n_kv, n_sinks, d)).astype(np.float32)).astype(mx.bfloat16)  # guard: allow-fp32
    vs_clean = mx.array(rng.normal(size=(b, n_kv, n_sinks, d)).astype(np.float32)).astype(mx.bfloat16)  # guard: allow-fp32
    kh_clean = mx.array(rng.normal(size=(b, n_kv, n_hot, d)).astype(np.float32)).astype(mx.bfloat16)  # guard: allow-fp32
    vh_clean = mx.array(rng.normal(size=(b, n_kv, n_hot, d)).astype(np.float32)).astype(mx.bfloat16)  # guard: allow-fp32
    mx.eval(q, *qk_clean, *qv_clean, ks_clean, vs_clean, kh_clean, vh_clean)  # guard: allow-eval

    # Active query 0 attends to sink[0], sealed[0:2], hot[0]; masked slots are sink[1], sealed[2:4], hot[1].
    # Query 1 is ALL-`-inf` empty!
    valid_row0 = [True, False, True, True, False, False, True, False]
    valid_row1 = [False] * total_k
    mask_bool = mx.array([[valid_row0, valid_row1]], dtype=mx.bool_)  # [1, 2, 8] -> 3D mask!
    mask_add = mx.where(mask_bool, mx.array(0.0, dtype=mx.bfloat16), mx.array(-math.inf, dtype=mx.bfloat16))

    # Poison ALL masked columns in kq[1], kq[2], vq[1], vq[2], k_sink, v_sink, k_hot, v_hot with NaN!
    def _poison_col(arr: mx.array, col_slice: slice) -> mx.array:
        np_a = np.asarray(arr.astype(mx.float32), dtype=np.float32).copy()  # guard: allow-fp32
        np_a[:, :, col_slice, :] = np.nan
        return mx.array(np_a).astype(arr.dtype)

    qk_nan = (qk_clean[0], _poison_col(qk_clean[1], slice(2, 4)), _poison_col(qk_clean[2], slice(2, 4)))
    qv_nan = (qv_clean[0], _poison_col(qv_clean[1], slice(2, 4)), _poison_col(qv_clean[2], slice(2, 4)))
    ks_nan = _poison_col(ks_clean, slice(1, 2))
    vs_nan = _poison_col(vs_clean, slice(1, 2))
    kh_nan = _poison_col(kh_clean, slice(1, 2))
    vh_nan = _poison_col(vh_clean, slice(1, 2))

    # (a) Sealed-only path (no sinks/hot): all--inf empty row + masked kq/vq NaNs for return_lse=False & True
    m_q_bool = mask_bool[:, :, n_sinks : n_sinks + l_sealed]
    m_q_add = mask_add[:, :, n_sinks : n_sinks + l_sealed]
    for ret_lse in (False, True):
        ref = fused_quantized_sdpa(
            q, qk_clean, qv_clean, scale=scale, mask=m_q_bool, return_lse=ret_lse
        )
        got = fused_quantized_sdpa(
            q, qk_nan, qv_nan, scale=scale, mask=m_q_add, return_lse=ret_lse
        )
        if ret_lse:
            assert isinstance(ref, tuple) and isinstance(got, tuple)
            mx.eval(ref[0], ref[1], got[0], got[1])  # guard: allow-eval
            go_f = np.asarray(got[0].astype(mx.float32))  # guard: allow-fp32
            assert not np.isnan(go_f).any()
            assert np.all(go_f[:, :, 1, :] == 0.0)
            assert np.array_equal(
                np.asarray(got[0].view(mx.uint16)), np.asarray(ref[0].view(mx.uint16))
            )
            assert np.array_equal(
                np.asarray(got[1], dtype=np.float32).view(np.uint32),
                np.asarray(ref[1], dtype=np.float32).view(np.uint32),
            )
        else:
            assert isinstance(ref, mx.array) and isinstance(got, mx.array)
            mx.eval(ref, got)  # guard: allow-eval
            go_f = np.asarray(got.astype(mx.float32))  # guard: allow-fp32
            assert not np.isnan(go_f).any()
            assert np.all(go_f[:, :, 1, :] == 0.0)
            assert np.array_equal(
                np.asarray(got.view(mx.uint16)), np.asarray(ref.view(mx.uint16))
            )

    # (b) Full Sink + Sealed + Hot path: masked vq/v_sink/v_hot/kq/k_sink/k_hot NaNs under additive -inf
    for ret_lse in (False, True):
        ref = fused_quantized_sdpa(
            q,
            qk_clean,
            qv_clean,
            scale=scale,
            mask=mask_bool,
            k_sink_bf16=ks_clean,
            v_sink_bf16=vs_clean,
            k_hot_bf16=kh_clean,
            v_hot_bf16=vh_clean,
            return_lse=ret_lse,
        )
        got = fused_quantized_sdpa(
            q,
            qk_nan,
            qv_nan,
            scale=scale,
            mask=mask_add,
            k_sink_bf16=ks_nan,
            v_sink_bf16=vs_nan,
            k_hot_bf16=kh_nan,
            v_hot_bf16=vh_nan,
            return_lse=ret_lse,
        )
        if ret_lse:
            assert isinstance(ref, tuple) and isinstance(got, tuple)
            mx.eval(ref[0], ref[1], got[0], got[1])  # guard: allow-eval
            assert not np.isnan(np.asarray(got[0].astype(mx.float32))).any()  # guard: allow-fp32
            assert np.all(np.asarray(got[0].astype(mx.float32))[:, :, 1, :] == 0.0)  # guard: allow-fp32
            assert np.array_equal(
                np.asarray(got[0].view(mx.uint16)), np.asarray(ref[0].view(mx.uint16))
            )
            assert np.array_equal(
                np.asarray(got[1], dtype=np.float32).view(np.uint32),
                np.asarray(ref[1], dtype=np.float32).view(np.uint32),
            )
        else:
            assert isinstance(ref, mx.array) and isinstance(got, mx.array)
            mx.eval(ref, got)  # guard: allow-eval
            assert not np.isnan(np.asarray(got.astype(mx.float32))).any()  # guard: allow-fp32
            assert np.all(np.asarray(got.astype(mx.float32))[:, :, 1, :] == 0.0)  # guard: allow-fp32
            assert np.array_equal(
                np.asarray(got.view(mx.uint16)), np.asarray(ref.view(mx.uint16))
            )


def test_fs_r57l_part_b_qsa_sparse_use_win_vq_and_vwin_nan_guards_cpu() -> None:
    rng = np.random.default_rng(303)
    for n_heads, n_kv_heads in ((4, 2), (2, 2)):
        head_dim = 64
        b, t_kv, t_q = 2, 20, 2
        attn = Qwen4SparseAttention(
            hidden_size=n_heads * head_dim,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            index_heads=2,
            index_head_dim=32,
            compress_ratio=4,
            block_topk=3,
            gather_chunk_size=2,
        )
        cache = BatchQSAKVCache(
            b_slots=b,
            cap=64,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            index_head_dim=32,
            compress_ratio=4,
            dtype=mx.bfloat16,
            kv_mode="q4_quarot",
            group_size=64,
            bf16_window=True,
            n_sinks=4,
            n_hot=8,
        )
        k_in = mx.array(rng.normal(size=(b, t_kv, n_kv_heads, head_dim)).astype(np.float32)).astype(mx.bfloat16)  # guard: allow-fp32
        v_in = mx.array(rng.normal(size=(b, t_kv, n_kv_heads, head_dim)).astype(np.float32)).astype(mx.bfloat16)  # guard: allow-fp32
        idx_k = mx.array(rng.normal(size=(b, t_kv, 32)).astype(np.float32)).astype(mx.bfloat16)  # guard: allow-fp32
        pos = mx.broadcast_to(mx.arange(t_kv, dtype=mx.int32)[None, :], (b, t_kv))
        # Slot 0 has only 2 tokens (unused sink slots 2..3 and all hot slots unused); slot 1 has 20 tokens!
        cache.append(k_in[:, :2], v_in[:, :2], idx_k[:, :2], position_ids=pos[:, :2], slot_ids=[0, 1])
        cache.append(k_in[1:2, 2:], v_in[1:2, 2:], idx_k[1:2, 2:], position_ids=pos[1:2, 2:], slot_ids=[1])
        mx.eval(  # guard: allow-eval
            *cache.k_buf,
            *cache.v_buf,
            cache.k_sink_bf16,
            cache.v_sink_bf16,
            cache.k_hot_bf16,
            cache.v_hot_bf16,
        )

        # Slot 0 has complete=0 (ends=2, only sink tokens 0..1 are active -> blocks=[-1,-1,-1]);
        # Slot 1 has complete=4 (ends=[19,20], blocks=[0,2,4]: sinks 0..3, quant 8..11, hot 16..19).
        block_ids = mx.array(
            [
                [[-1, -1, -1], [-1, -1, -1]],
                [[0, 2, 4], [0, 2, 4]],
            ],
            dtype=mx.int32,
        )
        selection = QSASelection(
            blocks=block_ids,
            complete=mx.array([[0, 0], [4, 4]], dtype=mx.int32),
            ends=mx.array([[2, 2], [19, 20]], dtype=mx.int32),
            padding=mx.zeros((b,), dtype=mx.int32),
            ratio=4,
            key_len=t_kv,
        )
        q = mx.array(rng.normal(size=(b, n_heads, t_q, head_dim)).astype(np.float32)).astype(mx.bfloat16)  # guard: allow-fp32
        mx.eval(q)  # guard: allow-eval

        # Clean reference
        ref_out = attn._sparse(q, cache.k_buf, cache.v_buf, selection, None, cache, [0, 1], return_lse=False)
        ref_o_lse, ref_lse = attn._sparse(q, cache.k_buf, cache.v_buf, selection, None, cache, [0, 1], return_lse=True)
        mx.eval(ref_out, ref_o_lse, ref_lse)  # guard: allow-eval

        # Poison BOTH:
        # 1) BF16-window-covered quantized v_buf scales/biases (slot 0: 0..2, slot 1: 0..4 and 12..20) with NaN!
        # 2) Unused v_sink_bf16 slots (slot 0 positions 2..3) and unused v_hot_bf16 slots (slot 0 all; slot 1 ring slots 4..7)!
        assert isinstance(cache.v_buf, tuple)
        vs_np = np.asarray(cache.v_buf[1].astype(mx.float32), dtype=np.float32).copy()  # guard: allow-fp32
        vb_np = np.asarray(cache.v_buf[2].astype(mx.float32), dtype=np.float32).copy()  # guard: allow-fp32
        vs_np[0, 0:2, :, :] = np.nan
        vb_np[0, 0:2, :, :] = np.nan
        vs_np[1, 0:4, :, :] = np.nan
        vb_np[1, 0:4, :, :] = np.nan
        vs_np[1, 12:20, :, :] = np.nan
        vb_np[1, 12:20, :, :] = np.nan
        cache.v_buf = (
            cache.v_buf[0],
            mx.array(vs_np).astype(cache.v_buf[1].dtype),
            mx.array(vb_np).astype(cache.v_buf[2].dtype),
        )
        assert cache.v_sink_bf16 is not None and cache.v_hot_bf16 is not None
        vsink_np = np.asarray(cache.v_sink_bf16.astype(mx.float32), dtype=np.float32).copy()  # guard: allow-fp32
        vsink_np[0, 2:4, :, :] = np.nan
        cache.v_sink_bf16 = mx.array(vsink_np).astype(cache.v_sink_bf16.dtype)
        vhot_np = np.asarray(cache.v_hot_bf16.astype(mx.float32), dtype=np.float32).copy()  # guard: allow-fp32
        vhot_np[0, :, :, :] = np.nan
        # For slot 1, hot ring holds positions 12..19 -> pos%8: 12..15 -> slots 4..7 (not selected in block 4 = 16..19 -> slots 0..3!)
        vhot_np[1, 4:8, :, :] = np.nan
        cache.v_hot_bf16 = mx.array(vhot_np).astype(cache.v_hot_bf16.dtype)

        got_out = attn._sparse(q, cache.k_buf, cache.v_buf, selection, None, cache, [0, 1], return_lse=False)
        got_o_lse, got_lse = attn._sparse(q, cache.k_buf, cache.v_buf, selection, None, cache, [0, 1], return_lse=True)
        mx.eval(got_out, got_o_lse, got_lse)  # guard: allow-eval

        got_np = np.asarray(got_out.astype(mx.float32))  # guard: allow-fp32
        ref_np = np.asarray(ref_out.astype(mx.float32))  # guard: allow-fp32
        assert not np.isnan(got_np).any(), f"NaNs leaked in QSA _sparse(use_win=True) for H={n_heads}, KV={n_kv_heads}"
        assert float(np.max(np.abs(got_np - ref_np))) == 0.0
        assert np.array_equal(
            np.asarray(got_o_lse.view(mx.uint16)), np.asarray(ref_o_lse.view(mx.uint16))
        )
        assert np.array_equal(
            np.asarray(got_lse, dtype=np.float32).view(np.uint32),
            np.asarray(ref_lse, dtype=np.float32).view(np.uint32),
        )

        # Also verify 4D per-head additive -inf float mask (B, H, t_q, key_len) on poisoned v_buf + v_win!
        add_4d = mx.zeros((b, n_heads, t_q, t_kv), dtype=mx.bfloat16)
        add_4d_np = np.zeros((b, n_heads, t_q, t_kv), dtype=np.float32)
        add_4d_np[:, :, :, 10] = -np.inf  # mask one quantized position across all heads
        add_4d = mx.array(add_4d_np).astype(mx.bfloat16)
        got_add4d = attn._sparse(q, cache.k_buf, cache.v_buf, selection, add_4d, cache, [0, 1], return_lse=False)
        mx.eval(got_add4d)  # guard: allow-eval
        assert not np.isnan(np.asarray(got_add4d.astype(mx.float32))).any()  # guard: allow-fp32
        cache.close()


# ---------------------------------------------------------------------------
# 2. P1 fs-d10e (Parts A & B)
# ---------------------------------------------------------------------------


def test_fs_d10e_part_a1_slot_buffer_close_zero_uaf_window_cpu() -> None:
    # Case 1: unmap_pages raises during close(), release_virtual_buffer succeeds -> uaf==0 BEFORE, DURING, AFTER!
    be, pool, sb = _make_pool_and_sb()
    sb.ensure_mapped_for_write(0, 0, sb.toks_per_page)
    assert pool.allocated_phys_pages == 2

    uaf_during_vbuf_release: list[int] = []
    alloc_during_vbuf_release: list[int] = []

    def _fail_unmap(_ctx: int, _bid: int, _vps: Sequence[int]) -> None:
        raise RuntimeError("injected unmap_pages failure")

    def _audit_before_vbuf_release(_ctx: int, _bid: int) -> None:
        uaf_during_vbuf_release.append(be.uaf_count(pool))
        alloc_during_vbuf_release.append(pool.allocated_phys_pages)

    be.unmap_hook = _fail_unmap
    be.release_vbuf_hook = _audit_before_vbuf_release
    with pytest.raises(RuntimeError, match="injected unmap_pages failure"):
        sb.close()
    assert uaf_during_vbuf_release == [0, 0], f"UAF window before vbuf release: {uaf_during_vbuf_release}"
    assert alloc_during_vbuf_release == [2, 2], "physical pages released before virtual buffers!"
    assert be.uaf_count(pool) == 0
    assert pool.allocated_phys_pages == 0
    pool.close()

    # Case 2: unmap_pages raises AND release_virtual_buffer raises on K only (succeeds on V) -> uaf==0!
    be2, pool2, sb2 = _make_pool_and_sb()
    sb2.ensure_mapped_for_write(0, 0, sb2.toks_per_page)
    k_bid = sb2._k_buf_id
    be2.unmap_hook = _fail_unmap

    def _fail_release_k(_ctx: int, bid: int) -> None:
        assert be2.uaf_count(pool2) == 0
        if bid == k_bid:
            raise RuntimeError("injected release_virtual_buffer K failure")

    be2.release_vbuf_hook = _fail_release_k
    with pytest.raises(RuntimeError, match="injected unmap_pages failure"):
        sb2.close()
    assert be2.uaf_count(pool2) == 0, "GPU UAF when release_virtual_buffer(K) raised!"
    # V's page was released (V vbuf released cleanly), K's page stayed pinned (K vbuf still live)
    assert pool2.allocated_phys_pages == 1
    pool2.close()

    # Case 3: unmap_pages raises AND BOTH release_virtual_buffer calls raise -> uaf==0 permanently!
    be3, pool3, sb3 = _make_pool_and_sb()
    sb3.ensure_mapped_for_write(0, 0, sb3.toks_per_page)
    be3.unmap_hook = _fail_unmap

    def _fail_release_all(_ctx: int, _bid: int) -> None:
        assert be3.uaf_count(pool3) == 0
        raise RuntimeError("injected release_virtual_buffer all failure")

    be3.release_vbuf_hook = _fail_release_all
    with pytest.raises(RuntimeError, match="injected unmap_pages failure"):
        sb3.close()
    assert be3.uaf_count(pool3) == 0
    assert pool3.allocated_phys_pages == 2
    pool3.close()


def test_fs_d10e_part_a2_rollback_sparse_targets_ki_zero_page_leak_cpu() -> None:
    be, pool, sb = _make_pool_and_sb()
    sb.ensure_mapped_for_write(0, 0, sb.toks_per_page)
    assert pool.allocated_phys_pages == 2

    be.commit_fence_hook = lambda _ctx: (_ for _ in ()).throw(
        KeyboardInterrupt("KI inside rollback_sparse_targets commit_map_fence")
    )
    with pytest.raises(KeyboardInterrupt):
        rollback_sparse_targets([(sb, [(0, 0)])], [])
    be.commit_fence_hook = None
    assert be.audit(pool, [sb]) == (0, 0)
    sb.close()
    assert pool.allocated_phys_pages == 0, f"leaked {pool.allocated_phys_pages} physical pages"
    pool.close()


def test_fs_d10e_part_a3_quantized_kv_cache_append_ragged_oom_and_split_brain_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # (a) has_bf16_window=True: _ensure_hot_capacity MemoryError leaks 0 sparse pages (fresh & existing!)
    for seed_existing_sparse in (False, True):
        be = _StrictV2pBackend(page_size_bytes=4096)
        pool = SparseKvPagePool(max_phys_pages=256, page_size_bytes=4096, slab_pages=32, backend=be)
        cache = QuantizedKVCache(
            bits=4,
            group_size=64,
            bf16_window=True,
            n_sinks=0,
            n_hot=4,
            page_size=8,
            sparse_pool=pool,
            sparse_capacity=128,
        )
        b, h_kv, d = 2, 2, 64
        if seed_existing_sparse:
            # write_ragged 12 tokens per row -> seals 8 tokens (existing _sparse) + 4 hot
            k0 = mx.zeros((b, h_kv, 12, d), dtype=mx.bfloat16)
            v0 = mx.zeros((b, h_kv, 12, d), dtype=mx.bfloat16)
            cache.write_ragged(k0, v0, [12, 12])
            assert cache._sparse is not None and cache.n_sealed > 0
        else:
            # write_ragged 4 tokens per row -> all 4 in hot buffer (row_ends=[4,4], n_sealed=0, fresh _sparse is None!)
            k0 = mx.zeros((b, h_kv, 4, d), dtype=mx.bfloat16)
            v0 = mx.zeros((b, h_kv, 4, d), dtype=mx.bfloat16)
            cache.write_ragged(k0, v0, [4, 4])
            assert cache._sparse is None and cache.n_sealed == 0 and cache.row_ends == [4, 4]
        alloc_before = pool.allocated_phys_pages
        ends_before = list(cache.row_ends) if cache.row_ends is not None else None
        sealed_before = cache.n_sealed

        def _oom_hot(*_a: Any, **_kw: Any) -> None:
            raise MemoryError("injected hot capacity OOM")

        monkeypatch.setattr(cache, "_ensure_hot_capacity", _oom_hot)
        k1 = mx.zeros((b, h_kv, 16, d), dtype=mx.bfloat16)
        v1 = mx.zeros((b, h_kv, 16, d), dtype=mx.bfloat16)
        with pytest.raises(MemoryError, match="injected hot capacity OOM"):
            cache.append_ragged(k1, v1, valid_lengths=[16, 16])
        assert pool.allocated_phys_pages == alloc_before, (
            f"seed_existing={seed_existing_sparse}: leaked {pool.allocated_phys_pages - alloc_before} pages!"
        )
        assert cache.n_sealed == sealed_before
        assert cache.row_ends == ends_before
        if not seed_existing_sparse:
            assert cache._sparse is None
        cache.close()
        assert pool.allocated_phys_pages == 0
        pool.close()

    # (a2) NIT 5: has_bf16_window=True _ensure_sink_buffer OOM leaks 0 sparse pages when row 0 needs sinks & row 1 seals!
    be_s = _StrictV2pBackend(page_size_bytes=4096)
    pool_s = SparseKvPagePool(max_phys_pages=256, page_size_bytes=4096, slab_pages=32, backend=be_s)
    cache_s = QuantizedKVCache(
        bits=4,
        group_size=64,
        bf16_window=True,
        n_sinks=4,
        n_hot=4,
        page_size=8,
        sparse_pool=pool_s,
        sparse_capacity=128,
    )
    b, h_kv, d = 2, 2, 64
    # Start empty ragged ([0, 0]) so neither sink nor sparse buffers exist yet; row 0 gets 2 tokens (needs sink),
    # row 1 gets 20 tokens (4 sinks + 8 sealed + 8 hot -> triggers seal_rows!).
    k_empty = mx.zeros((b, h_kv, 0, d), dtype=mx.bfloat16)
    v_empty = mx.zeros((b, h_kv, 0, d), dtype=mx.bfloat16)
    cache_s.write_ragged(k_empty, v_empty, [0, 0])
    assert cache_s._sparse is None and cache_s.k_sink is None

    def _oom_sink(*_a: Any, **_kw: Any) -> None:
        raise MemoryError("injected sink buffer OOM")

    monkeypatch.setattr(cache_s, "_ensure_sink_buffer", _oom_sink)
    k_s1 = mx.zeros((b, h_kv, 20, d), dtype=mx.bfloat16)
    v_s1 = mx.zeros((b, h_kv, 20, d), dtype=mx.bfloat16)
    with pytest.raises(MemoryError, match="injected sink buffer OOM"):
        cache_s.append_ragged(k_s1, v_s1, valid_lengths=[2, 20])
    assert pool_s.allocated_phys_pages == 0, (
        f"_ensure_sink_buffer OOM leaked {pool_s.allocated_phys_pages} sparse pages!"
    )
    assert cache_s._sparse is None and cache_s.row_ends == [0, 0]
    cache_s.close()
    pool_s.close()

    # (b) has_bf16_window=False: row 1 _store_packed failure leaves 0 split-brain and closes fresh sparse!
    for use_sparse, prefill_first in ((True, False), (True, True), (False, True)):
        be = _StrictV2pBackend(page_size_bytes=4096) if use_sparse else None
        pool = (
            SparseKvPagePool(max_phys_pages=256, page_size_bytes=4096, slab_pages=32, backend=be)
            if use_sparse
            else None
        )
        cache = QuantizedKVCache(
            bits=4,
            group_size=64,
            bf16_window=False,
            sparse_pool=pool,
            sparse_capacity=128 if pool is not None else None,
        )
        b, h_kv, d = 2, 2, 64
        if prefill_first:
            k0 = mx.zeros((b, h_kv, 16, d), dtype=mx.bfloat16)
            v0 = mx.zeros((b, h_kv, 16, d), dtype=mx.bfloat16)
            cache.write_ragged(k0, v0, [16, 16])
        else:
            k0 = mx.zeros((b, h_kv, 0, d), dtype=mx.bfloat16)
            v0 = mx.zeros((b, h_kv, 0, d), dtype=mx.bfloat16)
            cache.write_ragged(k0, v0, [0, 0])
            assert cache._sparse is None and cache.n_sealed == 0 and cache.row_ends == [0, 0]
        ends_before = list(cache.row_ends) if cache.row_ends is not None else [0, 0]
        sealed_before = cache.n_sealed
        offset_before = cache.offset

        orig_store = cache._store_packed
        calls = {"n": 0}

        def _fail_row1(*args: Any, **kwargs: Any) -> Any:
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("injected row 1 _store_packed fault")
            return orig_store(*args, **kwargs)

        monkeypatch.setattr(cache, "_store_packed", _fail_row1)
        k1 = mx.zeros((b, h_kv, 32, d), dtype=mx.bfloat16)
        v1 = mx.zeros((b, h_kv, 32, d), dtype=mx.bfloat16)
        with pytest.raises(RuntimeError, match="injected row 1 _store_packed fault"):
            cache.append_ragged(k1, v1, valid_lengths=[32, 32])
        assert cache.row_ends == ends_before, f"split-brain row_ends: {cache.row_ends} != {ends_before}"
        assert cache.n_sealed == sealed_before, f"split-brain n_sealed: {cache.n_sealed} != {sealed_before}"
        assert cache.offset == offset_before, f"split-brain offset: {cache.offset} != {offset_before}"
        if use_sparse and not prefill_first:
            assert cache._sparse is None
            assert pool is not None and pool.allocated_phys_pages == 0
        cache.close()
        if pool is not None:
            assert pool.allocated_phys_pages == 0
            pool.close()


def _make_fake_q3_model() -> Any:
    return SimpleNamespace(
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


def test_fs_d10e_part_b_qwen3_layer0_restore_and_all_4_outer_except_ki_cpu() -> None:
    # (B1) RollingHybridCache.alias_prefix_from_slot restores Layer-0 on Layer-0 V-map + K-rollback fault!
    be = _StrictV2pBackend(page_size_bytes=4096)
    pool = SparseKvPagePool(max_phys_pages=128, page_size_bytes=4096, slab_pages=32, backend=be)
    hc = RollingHybridCache(_make_fake_q3_model(), b_slots=2, cap=64, sparse_pool=pool)
    l0 = hc.layer_caches[0]._sparse_slot
    l1 = hc.layer_caches[1]._sparse_slot
    assert l0 is not None and l1 is not None
    tpp = l0.toks_per_page
    for sb in (l0, l1):
        sb.ensure_mapped_for_write(0, 0, tpp)
        sb.ensure_mapped_for_write(1, 0, tpp)
    l0_orig_k = list(l0._slot_k_pages[1])
    l0_orig_v = list(l0._slot_v_pages[1])
    l1_orig_k = list(l1._slot_k_pages[1])
    l1_orig_v = list(l1._slot_v_pages[1])

    # Fail Layer-0 V map, AND fail Layer-0 inner K rollback map so Layer-0 leaves K mutated on exit
    # (which outer RollingHybridCache.alias_prefix_from_slot MUST restore via mutated.append(entry) before call!).
    fail_state = {"fail_v": True, "fail_k_rb": True}

    def _l0_double_fault(_c: int, bid: int, _vp: Sequence[int], _pp: Sequence[int]) -> None:
        if bid == l0._v_buf_id and fail_state["fail_v"]:
            fail_state["fail_v"] = False
            raise RuntimeError("injected Layer-0 V-map fault")
        if bid == l0._k_buf_id and (not fail_state["fail_v"]) and fail_state["fail_k_rb"]:
            fail_state["fail_k_rb"] = False
            raise RuntimeError("injected Layer-0 K-rollback map fault")

    be.map_hook = _l0_double_fault
    with pytest.raises(RuntimeError, match="injected Layer-0 V-map fault"):
        hc.alias_prefix_from_slot(0, 1, tpp)
    be.map_hook = None
    assert l0._slot_k_pages[1] == l0_orig_k, f"Layer-0 K not restored: {l0._slot_k_pages[1]} != {l0_orig_k}"
    assert l0._slot_v_pages[1] == l0_orig_v, f"Layer-0 V not restored: {l0._slot_v_pages[1]} != {l0_orig_v}"
    assert l1._slot_k_pages[1] == l1_orig_k
    assert l1._slot_v_pages[1] == l1_orig_v
    assert be.audit(pool, [l0, l1]) == (0, 0)
    hc.close()
    assert pool.allocated_phys_pages == 0
    pool.close()

    # (B2) All 4 outer `except BaseException:` blocks restore mutated slots despite KI in except's commit_map_fence()!
    # Sites 1 & 2: fast-qwen4 qsa._SparseQSAKVStorage.{alias_prefix_from_slot, map_aliased_pages}
    for op in ("alias", "map"):
        be_q = _StrictV2pBackend(page_size_bytes=4096)
        pool_q = SparseKvPagePool(max_phys_pages=256, page_size_bytes=4096, slab_pages=64, backend=be_q)
        stor = _SparseQSAKVStorage(
            pool_q,
            b_slots=2,
            cap=64,
            n_kv_heads=2,
            head_dim=64,
            kv_mode="q4_quarot",
            kv_bits=4,
            group_size=64,
            dtype=mx.bfloat16,
        )
        gran = stor.lcm_toks_per_page
        stor.ensure_mapped([0, 1], [0, 0], gran)
        orig_k = [list(p._slot_k_pages[1]) for p in stor.planes]
        orig_v = [list(p._slot_v_pages[1]) for p in stor.planes]
        exported = stor.export_prefix_pages(0, 0, gran) if op == "map" else None

        # Fail plane 1 map_pages -> enters outer except BaseException -> fire KI on except's FIRST commit_map_fence!
        p1_k_bid = stor.planes[1]._k_buf_id
        ki_armed = {"armed": False, "fired": False}

        def _fail_p1(_c: int, bid: int, _vp: Sequence[int], _pp: Sequence[int]) -> None:
            if bid == p1_k_bid and not ki_armed["armed"]:
                ki_armed["armed"] = True
                raise RuntimeError("injected plane-1 fault")

        def _ki_once(_c: int) -> None:
            if ki_armed["armed"] and not ki_armed["fired"]:
                ki_armed["fired"] = True
                raise KeyboardInterrupt("KI inside outer except commit_map_fence")

        be_q.map_hook = _fail_p1
        be_q.commit_fence_hook = _ki_once
        try:
            with pytest.raises(KeyboardInterrupt):
                if op == "alias":
                    stor.alias_prefix_from_slot(0, 1, gran)
                else:
                    assert exported is not None
                    stor.map_aliased_pages(1, 0, exported)
        finally:
            be_q.map_hook = None
            be_q.commit_fence_hook = None
            if exported is not None:
                for kp, vp in exported:
                    pool_q.release_pages(list(kp) + list(vp))

        assert ki_armed["fired"] is True
        assert [list(p._slot_k_pages[1]) for p in stor.planes] == orig_k, f"qsa.{op} K not restored!"
        assert [list(p._slot_v_pages[1]) for p in stor.planes] == orig_v, f"qsa.{op} V not restored!"
        assert be_q.audit(pool_q, stor.planes) == (0, 0)
        stor.close()
        assert pool_q.allocated_phys_pages == 0
        pool_q.close()

    # Sites 3 & 4: fast-qwen3 RollingHybridCache.{alias_sparse_prefix_chunks, alias_prefix_from_slot}
    for op in ("chunks", "alias"):
        be_r = _StrictV2pBackend(page_size_bytes=4096)
        pool_r = SparseKvPagePool(max_phys_pages=128, page_size_bytes=4096, slab_pages=32, backend=be_r)
        hc_r = RollingHybridCache(_make_fake_q3_model(), b_slots=2, cap=64, sparse_pool=pool_r)
        s0 = hc_r.layer_caches[0]._sparse_slot
        s1 = hc_r.layer_caches[1]._sparse_slot
        assert s0 is not None and s1 is not None
        tpp = s0.toks_per_page
        for sb in (s0, s1):
            sb.ensure_mapped_for_write(0, 0, tpp)
            sb.ensure_mapped_for_write(1, 0, tpp)
        orig_k = [list(s0._slot_k_pages[1]), list(s1._slot_k_pages[1])]
        orig_v = [list(s0._slot_v_pages[1]), list(s1._slot_v_pages[1])]

        chunk = hc_r.export_sparse_prefix_chunk(0, 0, tpp) if op == "chunks" else None
        ki_armed = {"armed": False, "fired": False}

        def _fail_l1(_c: int, bid: int, _vp: Sequence[int], _pp: Sequence[int]) -> None:
            if bid == s1._k_buf_id and not ki_armed["armed"]:
                ki_armed["armed"] = True
                raise RuntimeError("injected layer-1 fault")

        def _ki_once_r(_c: int) -> None:
            if ki_armed["armed"] and not ki_armed["fired"]:
                ki_armed["fired"] = True
                raise KeyboardInterrupt("KI inside rolling outer except commit_map_fence")

        be_r.map_hook = _fail_l1
        be_r.commit_fence_hook = _ki_once_r
        try:
            with pytest.raises(KeyboardInterrupt):
                if op == "alias":
                    hc_r.alias_prefix_from_slot(0, 1, tpp)
                else:
                    assert chunk is not None
                    hc_r.alias_sparse_prefix_chunks(1, [chunk], start_tok=0)
        finally:
            be_r.map_hook = None
            be_r.commit_fence_hook = None
            if chunk is not None:
                chunk.release()

        assert ki_armed["fired"] is True
        assert [list(s0._slot_k_pages[1]), list(s1._slot_k_pages[1])] == orig_k, f"rolling.{op} K not restored!"
        assert [list(s0._slot_v_pages[1]), list(s1._slot_v_pages[1])] == orig_v, f"rolling.{op} V not restored!"
        assert be_r.audit(pool_r, [s0, s1]) == (0, 0)
        hc_r.close()
        assert pool_r.allocated_phys_pages == 0
        pool_r.close()


# ---------------------------------------------------------------------------
# 3. P1 fs-jh2y (Parts A & B — cold_head & safetensors_stream)
# ---------------------------------------------------------------------------


def test_fs_jh2y_part_a1_cold_head_chunk_cap_and_eintr_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = os.urandom(180 * 1024)
    p = tmp_path / "chunk_eintr.bin"
    p.write_bytes(payload)

    # (a) _pread_exact caps per-call sizes at _PREADV_MAX_CHUNK_BYTES and retries EINTR!
    seen_pread: list[int] = []
    eintr_left = {"n": 3}
    orig_pread = os.pread

    def _spy_pread(fd: int, length: int, offset: int) -> bytes:
        seen_pread.append(int(length))
        if eintr_left["n"] > 0:
            eintr_left["n"] -= 1
            raise OSError(errno.EINTR, os.strerror(errno.EINTR))
        return orig_pread(fd, length, offset)

    monkeypatch.setattr(cold_head_mod, "_PREADV_MAX_CHUNK_BYTES", 64 * 1024)
    monkeypatch.setattr(os, "pread", _spy_pread)
    fd = os.open(p, os.O_RDONLY)
    try:
        got = _pread_exact(fd, len(payload), 0)
        assert got == payload
        assert _pread_exact(fd, 0, 0) == b""
        with pytest.raises(ValueError, match="negative"):
            _pread_exact(fd, -1, 0)
    finally:
        os.close(fd)
    assert max(seen_pread) <= 64 * 1024
    assert eintr_left["n"] == 0

    # Simulate >= 2 GiB Darwin EINVAL boundary check on _darwin_pread_into_addr (without allocating 2 GiB RAM!)
    monkeypatch.undo()
    seen_darwin: list[tuple[int, int]] = []
    eintr_d = {"n": 2}

    def _mock_darwin_pread(_fd: int, _buf: Any, length: int, offset: int) -> int:
        ln = int(length)
        if ln >= (1 << 31):
            ctypes.set_errno(errno.EINVAL)
            return -1
        if eintr_d["n"] > 0:
            eintr_d["n"] -= 1
            ctypes.set_errno(errno.EINTR)
            return -1
        seen_darwin.append((ln, int(offset)))
        return ln

    monkeypatch.setattr(cold_head_mod, "_DARWIN_LIBC_PREAD", _mock_darwin_pread)
    two_gib_plus = (1 << 31) + 4096
    _darwin_pread_into_addr(99, 0x1000, two_gib_plus, 0)
    assert sum(ln for ln, _ in seen_darwin) == two_gib_plus
    assert max(ln for ln, _ in seen_darwin) <= _PREADV_MAX_CHUNK_BYTES
    assert eintr_d["n"] == 0
    _darwin_pread_into_addr(99, 0x1000, 0, 0)
    with pytest.raises(ValueError, match="negative"):
        _darwin_pread_into_addr(99, 0x1000, -1, 0)

    # Live Darwin libc.pread test with shrunk cap on real file
    monkeypatch.undo()
    if sys.platform == "darwin" and cold_head_mod._DARWIN_LIBC_PREAD is not None:
        monkeypatch.setattr(cold_head_mod, "_PREADV_MAX_CHUNK_BYTES", 64 * 1024)
        dst = np.empty((len(payload),), dtype=np.uint8)
        fd2 = os.open(p, os.O_RDONLY)
        try:
            _darwin_pread_into_addr(fd2, int(dst.ctypes.data), len(payload), 0)
        finally:
            os.close(fd2)
        assert dst.tobytes() == payload


def _build_bitwoven_f16_overflow_fixture(
    tmp_path: Path,
    *,
    name: str,
    v_rows: int,
    n_overflow: int,
    h_dim: int = 128,
    seed: int = 77,
) -> tuple[Path, Path, mx.array, np.ndarray, np.ndarray, mx.array]:
    rng = np.random.default_rng(seed)
    w_q8 = mx.array(rng.integers(0, 2**32, size=(v_rows, h_dim // 4), dtype=np.uint32))
    s_np = rng.uniform(0.05, 0.25, size=(v_rows, h_dim // 64)).astype(np.float16)
    b_np = rng.uniform(-2.0, 2.0, size=(v_rows, h_dim // 64)).astype(np.float16)
    # Force n_overflow rows to have F16 s_q8 > 4094 (16*s overflows F16 -> inf), plus one b_hi4 overflow!
    s_np[:n_overflow, :] = np.float16(5000.0)
    b_np[0, :] = np.float16(40000.0)  # 40000 + 7.5*5000 > 65504 -> b_hi4 == +inf!
    s_q8 = mx.array(s_np)
    b_q8 = mx.array(b_np)
    mx.eval(w_q8, s_q8, b_q8)  # guard: allow-eval

    hi4_path = tmp_path / f"{name}_hi4.safetensors"
    lo4_path = tmp_path / f"{name}_lo4.safetensors"
    packed = pack_q8_g64_to_hi4_lo4(w_q8, s_q8, b_q8)
    save_q8_g64_bitwoven_safetensors(hi4_path, lo4_path, packed)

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
    return hi4_path, lo4_path, x_f32, ref_ids, ref_vals, w_q8


def test_fs_jh2y_part_a2_bitwoven_f16_overflow_all_3_paths_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Path (a): Pure-SSD (hi4_resident=False) _sequential_lo4_delta_exact
    hi4_a, lo4_a, x_a, ref_ids_a, ref_vals_a, _ = _build_bitwoven_f16_overflow_fixture(
        tmp_path, name="seq_ssd", v_rows=128, n_overflow=96, seed=11
    )
    with BitWovenQ8ColdLMHead(
        hi4_a, lo4_a, hi4_resident=False, tile_rows=32, use_mmap=False
    ) as head_a:
        rereads_a = {"n": 0}
        orig_read_stored = head_a._read_stored_rows

        def _spy_rs(ids: np.ndarray) -> Any:
            rereads_a["n"] += 1
            return orig_read_stored(ids)

        head_a._read_stored_rows = _spy_rs  # type: ignore[method-assign]
        whi_rows_a = {"n": 0}
        orig_spans_a = head_a._read_spans_np

        def _spy_spans_a(t: Any, spans: Any, total_rows: int) -> np.ndarray:
            if t is head_a._t_w_hi4:
                whi_rows_a["n"] += int(total_rows)
            return orig_spans_a(t, spans, total_rows)

        head_a._read_spans_np = _spy_spans_a  # type: ignore[method-assign]
        monkeypatch.setattr(cold_head_mod, "_BITWOVEN_SEQ_KEPT_MAX_BYTES", 4096)
        got_ids, got_vals = head_a.topk_exact(
            x_a, top_k=4, union_gate_max_frac=0.0, precision="fp32"
        )
        mx.eval(got_ids, got_vals)  # guard: allow-eval
        assert np.array_equal(np.asarray(got_ids), ref_ids_a)
        assert np.array_equal(
            np.asarray(got_vals, dtype=np.float32).view(np.uint32),
            ref_vals_a.view(np.uint32),
        )
        assert rereads_a["n"] == 0, f"Pure-SSD sequential had {rereads_a['n']} spurious SSD re-reads!"
        assert whi_rows_a["n"] <= 16, f"Pure-SSD sequential polished too many w_hi4 rows: {whi_rows_a['n']}"

    # Path (b): Pure-SSD (hi4_resident=False) topk_exact use_delta_path=True (union > 512)
    monkeypatch.undo()
    hi4_b, lo4_b, x_b, ref_ids_b, ref_vals_b, _ = _build_bitwoven_f16_overflow_fixture(
        tmp_path, name="delta_ssd", v_rows=700, n_overflow=560, seed=22
    )
    with BitWovenQ8ColdLMHead(
        hi4_b, lo4_b, hi4_resident=False, tile_rows=128, use_mmap=False
    ) as head_b:
        whi_rows_b = {"n": 0}
        orig_spans_b = head_b._read_spans_np

        def _spy_spans_b(t: Any, spans: Any, total_rows: int) -> np.ndarray:
            if t is head_b._t_w_hi4:
                whi_rows_b["n"] += int(total_rows)
            return orig_spans_b(t, spans, total_rows)

        head_b._read_spans_np = _spy_spans_b  # type: ignore[method-assign]
        got_ids_b, got_vals_b = head_b.topk_exact(
            x_b, top_k=4, union_gate_max_frac=0.99, precision="fp32"
        )
        mx.eval(got_ids_b, got_vals_b)  # guard: allow-eval
        assert head_b.last_stats["used_sparse_lo4"] is True
        assert head_b.last_stats["n_union"] > 512
        assert np.array_equal(np.asarray(got_ids_b), ref_ids_b)
        assert np.array_equal(
            np.asarray(got_vals_b, dtype=np.float32).view(np.uint32),
            ref_vals_b.view(np.uint32),
        )
        assert whi_rows_b["n"] <= 24, (
            f"Pure-SSD use_delta_path re-read {whi_rows_b['n']}/{head_b.last_stats['n_union']} w_hi4 rows!"
        )

    # Path (c): hi4_resident=True topk_exact use_delta_path=True (union > 4096)
    hi4_c, lo4_c, x_c, ref_ids_c, ref_vals_c, _ = _build_bitwoven_f16_overflow_fixture(
        tmp_path, name="delta_res", v_rows=4300, n_overflow=4150, seed=33
    )
    rewoven_rows_c = {"n": 0}
    orig_reweave = cold_head_mod.reweave_hi4_lo4_to_q8_np

    def _spy_reweave(w_hi: np.ndarray, w_lo: np.ndarray) -> np.ndarray:
        rewoven_rows_c["n"] += int(w_hi.shape[0])
        return orig_reweave(w_hi, w_lo)

    monkeypatch.setattr(cold_head_mod, "reweave_hi4_lo4_to_q8_np", _spy_reweave)
    with BitWovenQ8ColdLMHead(
        hi4_c, lo4_c, hi4_resident=True, tile_rows=512, use_mmap=False
    ) as head_c:
        assert head_c._s_hi4_all_finite is False
        got_ids_c, got_vals_c = head_c.topk_exact(
            x_c, top_k=4, union_gate_max_frac=0.99, precision="fp32"
        )
        mx.eval(got_ids_c, got_vals_c)  # guard: allow-eval
        assert head_c.last_stats["used_sparse_lo4"] is True
        assert head_c.last_stats["n_union"] > 4096
        assert np.array_equal(np.asarray(got_ids_c), ref_ids_c)
        assert np.array_equal(
            np.asarray(got_vals_c, dtype=np.float32).view(np.uint32),
            ref_vals_c.view(np.uint32),
        )
        assert rewoven_rows_c["n"] <= 32, (
            f"hi4_resident use_delta_path re-wove {rewoven_rows_c['n']}/{head_c.last_stats['n_union']} rows!"
        )

    # Path (d) [NIT 4]: compact precision="bf16" + b_hi4-only overflow + perm_surv + active_vocab_size < v_rows
    monkeypatch.undo()
    rng_d = np.random.default_rng(44)
    v_full_d, v_act_d, h_dim_d = 96, 80, 128
    w_q8_d = mx.array(rng_d.integers(0, 2**32, size=(v_full_d, h_dim_d // 4), dtype=np.uint32))
    # s_q8=4000.0 -> 16*s_q8 = 64000 (finite in F16!), while b_q8=40000.0 -> b_hi4 = 40000 + 30000 = +inf!
    s_np_d = rng_d.uniform(0.05, 0.2, size=(v_full_d, h_dim_d // 64)).astype(np.float16)
    b_np_d = rng_d.uniform(-1.0, 1.0, size=(v_full_d, h_dim_d // 64)).astype(np.float16)
    s_np_d[:48, :] = np.float16(4000.0)
    b_np_d[:48, :] = np.float16(40000.0)
    # Give inactive tail rows huge values so active_vocab_size masking is strictly exercised!
    s_np_d[v_act_d:, :] = np.float16(5000.0)
    b_np_d[v_act_d:, :] = np.float16(50000.0)
    s_q8_d = mx.array(s_np_d)
    b_q8_d = mx.array(b_np_d)
    mx.eval(w_q8_d, s_q8_d, b_q8_d)  # guard: allow-eval

    perm_d = rng_d.permutation(v_full_d).astype(np.int32)
    packed_d = pack_q8_g64_to_hi4_lo4(w_q8_d, s_q8_d, b_q8_d, perm_surv=perm_d)
    hi4_d = tmp_path / "bhi4_perm_hi4.safetensors"
    lo4_d = tmp_path / "bhi4_perm_lo4.safetensors"
    save_q8_g64_bitwoven_safetensors(hi4_d, lo4_d, packed_d)

    x_bf16_d = mx.array(rng_d.normal(size=(2, h_dim_d)).astype(np.float32)).astype(mx.bfloat16)  # guard: allow-fp32
    y_ref_d = mx.quantized_matmul(
        x_bf16_d,
        w_q8_d[:v_act_d],
        s_q8_d[:v_act_d],
        b_q8_d[:v_act_d],
        transpose=True,
        group_size=64,
        bits=8,
        mode="affine",
    ).astype(mx.float32)  # guard: allow-fp32
    mx.eval(y_ref_d)  # guard: allow-eval
    ref_ids_d, ref_vals_d = BitWovenQ8ColdLMHead._select_topk_from_scores(
        np.asarray(y_ref_d, dtype=np.float32), None, 4
    )

    for hi4_res in (False, True):
        with BitWovenQ8ColdLMHead(
            hi4_d,
            lo4_d,
            hi4_resident=hi4_res,
            tile_rows=24,
            use_mmap=False,
            active_vocab_size=v_act_d,
        ) as head_d:
            if hi4_res:
                assert head_d._s_hi4_all_finite is False, "b_hi4-only overflow must set _s_hi4_all_finite=False!"
            rereads_d = {"n": 0}
            orig_rs_d = head_d._read_stored_rows

            def _spy_rs_d(ids: np.ndarray) -> Any:
                rereads_d["n"] += 1
                return orig_rs_d(ids)

            head_d._read_stored_rows = _spy_rs_d  # type: ignore[method-assign]
            monkeypatch.setattr(cold_head_mod, "_BITWOVEN_SEQ_KEPT_MAX_BYTES", 4096)
            got_ids_d, got_vals_d = head_d.topk_exact(
                x_bf16_d, top_k=4, union_gate_max_frac=0.0, precision="bf16"
            )
            mx.eval(got_ids_d, got_vals_d)  # guard: allow-eval
            assert np.array_equal(np.asarray(got_ids_d), ref_ids_d)
            assert np.array_equal(
                np.asarray(got_vals_d, dtype=np.float32).view(np.uint32),
                ref_vals_d.view(np.uint32),
            )
            assert int(np.max(np.asarray(got_ids_d))) < v_act_d
            assert rereads_d["n"] == 0, f"hi4_res={hi4_res}: had {rereads_d['n']} spurious re-reads!"


def test_fs_jh2y_part_b_safetensors_dtype_guard_and_zerocopy_streaming_cpu(
    tmp_path: Path,
) -> None:
    # (B1) write_safetensors_raw_atomic & StreamingSafetensorsWriter reject 3-tuple TensorLocation dtype mismatch
    src_p = tmp_path / "src_bf16.safetensors"
    arr_u16 = np.array([0x3F80, 0x4000, 0x4040, 0x4080], dtype=np.dtype("<u2"))
    write_safetensors_file(src_p, {"w": RawTensor("BF16", (4,), arr_u16)})
    locs, _ = scan_safetensors_file(src_p)
    loc_bf16 = locs["w"]
    assert isinstance(loc_bf16, TensorLocation) and loc_bf16.dtype == "BF16"

    with pytest.raises(ValueError, match="incompatible"):
        write_safetensors_raw_atomic(tmp_path / "bad.safetensors", {"w": ("F16", (4,), loc_bf16)})

    w_bad = StreamingSafetensorsWriter(tmp_path / "bad_stream")
    with pytest.raises(ValueError, match="incompatible"):
        w_bad.add_raw("w", "F16", (4,), loc_bf16)

    # Compatible raw bit-pattern wire alias (BF16 <-> U16) still succeeds!
    ok_p = tmp_path / "ok_u16.safetensors"
    write_safetensors_raw_atomic(ok_p, {"w": ("U16", (4,), loc_bf16)})
    locs_ok, _ = scan_safetensors_file(ok_p)
    assert locs_ok["w"].dtype == "U16"

    # (B2a) StreamingSafetensorsWriter: < 0.1 MiB tracemalloc peak on 32 MiB RawTensor & mx.array!
    n_elems_32m = 8 * 1024 * 1024  # 32 MiB float32
    arr_32m = np.arange(n_elems_32m, dtype=np.float32)
    rt_32m = RawTensor("F32", (n_elems_32m,), arr_32m)
    expected_sha_32m = hashlib.sha256(memoryview(arr_32m).cast("B")).hexdigest()

    out_rt = tmp_path / "stream_rt_32m"
    tracemalloc.start()
    try:
        w_rt = StreamingSafetensorsWriter(out_rt, max_shard_bytes=64 * 1024 * 1024)
        w_rt.add_raw_tensor("w", rt_32m)
        shards_rt, _, tot_rt = w_rt.finalize()
        _, peak_rt = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert shards_rt == ["model.safetensors"] and tot_rt == 32 * 1024 * 1024
    assert peak_rt < int(0.1 * 1024 * 1024), f"StreamingSafetensorsWriter(RawTensor) peak={peak_rt} B >= 0.1 MiB"
    reloaded_rt, _, _ = load_safetensors_dir(out_rt)
    assert hashlib.sha256(memoryview(reloaded_rt["w"].array).cast("B")).hexdigest() == expected_sha_32m
    del reloaded_rt

    # TensorLocation zero-copy chunked streaming through StreamingSafetensorsWriter
    locs_32m, _ = scan_safetensors_file(out_rt / "model.safetensors")
    out_loc = tmp_path / "stream_loc_32m"
    tracemalloc.start()
    try:
        w_loc = StreamingSafetensorsWriter(out_loc, max_shard_bytes=64 * 1024 * 1024)
        w_loc.add_tensor_location("w", locs_32m["w"])
        w_loc.finalize()
        _, peak_loc = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak_loc < int(5.0 * 1024 * 1024), f"TensorLocation stream peak={peak_loc} B"
    assert (out_loc / "model.safetensors").read_bytes() == (out_rt / "model.safetensors").read_bytes()

    # mx.array 32 MiB zero-copy write via StreamingSafetensorsWriter.add_mx
    mx_32m = mx.array(arr_32m)
    mx.eval(mx_32m)  # guard: allow-eval
    out_mx = tmp_path / "stream_mx_32m"
    tracemalloc.start()
    try:
        w_mx = StreamingSafetensorsWriter(out_mx, max_shard_bytes=64 * 1024 * 1024)
        w_mx.add_mx("w", mx_32m)
        w_mx.finalize()
        _, peak_mx = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak_mx < int(0.1 * 1024 * 1024), f"StreamingSafetensorsWriter(mx.array) peak={peak_mx} B >= 0.1 MiB"
    assert (out_mx / "model.safetensors").read_bytes() == (out_rt / "model.safetensors").read_bytes()

    # (B2b) run_reversible_zero_probe: < 0.1 MiB tracemalloc peak on 32 MiB RawTensor & mx.array!
    rt_probe = RawTensor("F32", (n_elems_32m,), arr_32m)
    mods_rt: dict[str, Any] = {"rt": rt_probe}
    tracemalloc.start()
    try:
        rep_rt = run_reversible_zero_probe(
            lambda: np.array([float(mods_rt["rt"].array[1])], dtype=np.float64),
            mods_rt,
            check_swap=False,
        )
        _, peak_probe_rt = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert rep_rt["all_restored"] is True and rep_rt["all_changed"] is True
    assert rep_rt["results"][0]["sha256_before"] == expected_sha_32m
    assert rep_rt["results"][0]["sha256_after"] == expected_sha_32m
    assert peak_probe_rt < int(0.1 * 1024 * 1024), f"zero_probe(RawTensor) peak={peak_probe_rt} B >= 0.1 MiB"

    mods_mx: dict[str, Any] = {"mx_w": mx_32m}
    tracemalloc.start()
    try:
        rep_mx = run_reversible_zero_probe(
            lambda: np.array([float(mods_mx["mx_w"][1].item())], dtype=np.float64),
            mods_mx,
            check_swap=False,
        )
        _, peak_probe_mx = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert rep_mx["all_restored"] is True and rep_mx["all_changed"] is True
    assert rep_mx["results"][0]["sha256_before"] == expected_sha_32m
    assert rep_mx["results"][0]["sha256_after"] == expected_sha_32m
    assert peak_probe_mx < int(0.1 * 1024 * 1024), f"zero_probe(mx.array) peak={peak_probe_mx} B >= 0.1 MiB"

    # (B2c) Bare `python -S` import & StreamingSafetensorsWriter + zero probe stay 100% MLX-free!
    src_dir = Path(__file__).resolve().parents[1] / "src"
    path_entries = [str(src_dir), *site.getsitepackages()]
    code_dash_s = (
        "import sys, pathlib\n"
        f"sys.path[:0] = {path_entries!r}\n"
        "import numpy as np\n"
        "import fast_shared.safetensors_stream as ss\n"
        "assert not any(k == 'mlx' or k.startswith('mlx.') for k in sys.modules)\n"
        "w = ss.StreamingSafetensorsWriter(pathlib.Path(sys.argv[1]))\n"
        "rt = ss.RawTensor('F32', (4,), np.arange(4, dtype=np.float32))\n"
        "w.add_raw_tensor('x', rt)\n"
        "w.finalize()\n"
        "rep = ss.run_reversible_zero_probe(lambda: np.array([float(rt.array[1])]), {'x': rt}, check_swap=False)\n"
        "assert rep['all_restored'] and rep['all_changed']\n"
        "assert not any(k == 'mlx' or k.startswith('mlx.') for k in sys.modules)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-S", "-c", code_dash_s, str(tmp_path / "dash_s_out")],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}"


# ---------------------------------------------------------------------------
# 4. P2 fs-dosf Part B (fast-qwen4/ple.py _read_at_into)
# ---------------------------------------------------------------------------


def test_fs_dosf_part_b_ple_read_at_into_sidecar_run_and_stream_load_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Build a >= 15 MiB Q4 PLE sidecar: row_width=128 -> row_stride=80 B; 200,000 rows = 16,000,000 B (15.26 MiB)
    row_width = 128
    n_rows = 200_000
    rng = np.random.default_rng(404)
    w_q4 = rng.integers(0, 2**32, size=(n_rows, row_width // 8), dtype=np.uint32)
    s_u16 = np.full((n_rows, row_width // 32), 0x3C00, dtype=np.uint16)  # BF16 finite scale
    b_u16 = np.zeros((n_rows, row_width // 32), dtype=np.uint16)

    prefix = "layers.1.ple.ple_embedding.ngram_embedding"
    shard_path = tmp_path / "ple_shard.safetensors"
    write_safetensors_raw_atomic(
        shard_path,
        {
            f"{prefix}.shards.0.weight": ("U32", w_q4.shape, w_q4),
            f"{prefix}.shards.0.scales": ("BF16", s_u16.shape, s_u16),
            f"{prefix}.shards.0.biases": ("BF16", b_u16.shape, b_u16),
        },
    )
    sidecar_path = tmp_path / "ple.sidecar"
    with DiskBackedShardedEmbedding(shard_path, use_mmap=True, nocache=False) as base_disk:
        build_ple_sidecar(base_disk, sidecar_path, chunk_rows=16384)
        expected_stride = base_disk.row_stride
        header_len = len(base_disk._header())
    assert expected_stride == 80
    expected_nbytes = n_rows * expected_stride
    assert expected_nbytes >= 15 * 1024 * 1024

    # (a) _read_sidecar_run on >= 15 MiB run achieves <= 1.1x peak tracemalloc heap (no bytearray->bytes 2x!)
    for nocache in (False, True):
        with DiskBackedShardedEmbedding(
            shard_path, sidecar=sidecar_path, use_mmap=True, nocache=nocache
        ) as disk:
            tracemalloc.start()
            try:
                got_run = disk._read_sidecar_run(0, n_rows)
                _, peak_run = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            assert got_run.shape == (n_rows, expected_stride)
            assert got_run.dtype == np.uint8
            assert peak_run <= int(1.1 * expected_nbytes), (
                f"nocache={nocache}: _read_sidecar_run peak={peak_run} B > 1.1x ({expected_nbytes} B)"
            )
            # Byte-exact verification against raw sidecar payload on disk!
            with sidecar_path.open("rb") as fp:
                fp.seek(header_len)
                expected_sha = hashlib.sha256(fp.read(expected_nbytes)).hexdigest()
            got_sha = hashlib.sha256(memoryview(got_run.reshape(-1)).cast("B")).hexdigest()
            assert got_sha == expected_sha
            del got_run

    # (b) _read_at_into handles 2D C-contiguous memoryview, partial pread + EINTR, and read-only TypeError!
    probe_bytes = os.urandom(4096)
    probe_file = tmp_path / "read_at_into_probe.bin"
    probe_file.write_bytes(probe_bytes)
    orig_pread = os.pread
    eintr_budget = {"n": 2}

    def _partial_eintr_pread(fd: int, size: int, offset: int) -> bytes:
        if eintr_budget["n"] > 0:
            eintr_budget["n"] -= 1
            raise OSError(errno.EINTR, os.strerror(errno.EINTR))
        return orig_pread(fd, max(1, min(size, 513)), offset)

    monkeypatch.setattr(os, "pread", _partial_eintr_pread)
    fd_p = os.open(probe_file, os.O_RDONLY)
    try:
        dst_2d = np.empty((32, 80), dtype=np.uint8)
        mv_2d = memoryview(dst_2d)
        try:
            DiskBackedShardedEmbedding._read_at_into(fd_p, 128, 32 * 80, mv_2d)
        finally:
            mv_2d.release()
        assert dst_2d.tobytes() == probe_bytes[128 : 128 + 32 * 80]
        assert eintr_budget["n"] == 0
        ro_mv = memoryview(b"\x00" * 16)
        try:
            with pytest.raises(TypeError):
                DiskBackedShardedEmbedding._read_at_into(fd_p, 0, 16, ro_mv)
        finally:
            ro_mv.release()
    finally:
        os.close(fd_p)
    monkeypatch.undo()

    # (c) DeviceResidentShardedPLE._stream_load_from_disk uses _read_at_into (0 _read_at copies!) & is byte-exact!
    small_rows = 256
    small_shard = tmp_path / "ple_small.safetensors"
    write_safetensors_raw_atomic(
        small_shard,
        {
            f"{prefix}.shards.0.weight": ("U32", (small_rows, row_width // 8), w_q4[:small_rows]),
            f"{prefix}.shards.0.scales": ("BF16", (small_rows, row_width // 32), s_u16[:small_rows]),
            f"{prefix}.shards.0.biases": ("BF16", (small_rows, row_width // 32), b_u16[:small_rows]),
        },
    )
    small_sidecar = tmp_path / "ple_small.sidecar"
    with DiskBackedShardedEmbedding(small_shard, use_mmap=True, nocache=False) as d0:
        build_ple_sidecar(d0, small_sidecar, chunk_rows=64)

    with DiskBackedShardedEmbedding(
        small_shard, sidecar=small_sidecar, use_mmap=True, nocache=False
    ) as d_side:
        read_at_calls = {"n": 0}
        read_at_into_calls = {"n": 0}
        orig_read_at = DiskBackedShardedEmbedding._read_at
        orig_read_at_into = DiskBackedShardedEmbedding._read_at_into

        def _spy_read_at(*args: Any, **kwargs: Any) -> bytes:
            read_at_calls["n"] += 1
            return orig_read_at(*args, **kwargs)

        def _spy_read_at_into(*args: Any, **kwargs: Any) -> None:
            read_at_into_calls["n"] += 1
            return orig_read_at_into(*args, **kwargs)

        monkeypatch.setattr(DiskBackedShardedEmbedding, "_read_at", staticmethod(_spy_read_at))
        monkeypatch.setattr(
            DiskBackedShardedEmbedding, "_read_at_into", staticmethod(_spy_read_at_into)
        )
        res_ple = DeviceResidentShardedPLE.from_disk_embedding(d_side, num_shards=2)
        try:
            assert read_at_calls["n"] == 0, f"_stream_load_from_disk still called _read_at {read_at_calls['n']}x!"
            assert read_at_into_calls["n"] >= 2
            monkeypatch.undo()
            probe_ids = np.array([0, 7, 63, 127, 128, 255], dtype=np.int64)
            disk_bits = d_side.lookup_rows_cpu(probe_ids)
            res_mx = res_ple.lookup_rows_device(mx.array(probe_ids, dtype=mx.int64))
            mx.eval(res_mx)  # guard: allow-eval
            res_bits = np.asarray(res_mx.view(mx.uint16))
            assert np.array_equal(res_bits, disk_bits)
            assert np.array_equal(res_ple.lookup_rows_cpu(probe_ids), disk_bits)
        finally:
            res_ple.close()


# ---------------------------------------------------------------------------
# 5. Blind Review Regression Guards (Warnings 1, 2, 3)
# ---------------------------------------------------------------------------


def test_fs_bu1_review_warning1_zero_probe_c_contiguous_mmap_views_cpu() -> None:
    """WARNING 1: Demand-zeroed mmap arrays in run_reversible_zero_probe are C-contiguous & <0.1 MiB."""
    n_elems_32m = 8 * 1024 * 1024  # 32 MiB float32
    arr_rw = np.arange(n_elems_32m, dtype=np.float32)
    arr_ro = arr_rw.copy()
    arr_ro.setflags(write=False)
    rt_rw = RawTensor("F32", (n_elems_32m,), arr_rw)
    rt_ro = RawTensor("F32", (n_elems_32m,), arr_ro)
    ro_mod = SimpleNamespace(weight=arr_ro)
    # Empty (0-byte) read-only ndarray & RawTensor edge cases
    empty_ro = np.empty((0, 4), dtype=np.float32)
    empty_ro.setflags(write=False)
    empty_rt = RawTensor("F32", (0, 4), empty_ro)

    mods: dict[str, Any] = {
        "rt_rw": rt_rw,
        "rt_ro": rt_ro,
        "ro_arr": arr_ro,
        "ro_mod": ro_mod,
        "empty_ro": empty_ro,
        "empty_rt": empty_rt,
    }
    checked: list[tuple[str, bool, bool]] = []

    def _fwd_check_views() -> np.ndarray:
        vals: list[float] = []
        for k in ("rt_rw", "rt_ro", "ro_arr", "ro_mod"):
            obj = mods[k]
            a = obj.array if isinstance(obj, RawTensor) else (obj.weight if hasattr(obj, "weight") else obj)
            assert a.flags.c_contiguous, f"{k}: expected C-contiguous array during zero probe"
            u8_view = a.view(np.uint8)
            buf_view = np.frombuffer(a, dtype=np.uint8)
            mv = memoryview(a).cast("B")
            try:
                assert len(mv) == a.nbytes
                assert int(u8_view[0]) == int(buf_view[0]) == int(mv[0])
            finally:
                mv.release()
            checked.append((k, bool(a.flags.c_contiguous), bool(a.flags.writeable)))
            vals.append(float(a[1]))
        assert mods["empty_ro"].flags.c_contiguous and not mods["empty_ro"].flags.writeable
        assert mods["empty_rt"].array.flags.c_contiguous and not mods["empty_rt"].array.flags.writeable
        return np.array(vals, dtype=np.float64)

    tracemalloc.start()
    try:
        rep = run_reversible_zero_probe(_fwd_check_views, mods, check_swap=False)
        _, peak_b = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert rep["all_restored"] is True
    assert set(rep["changed_targets"]) == {"rt_rw", "rt_ro", "ro_arr", "ro_mod"}
    assert peak_b < int(0.1 * 1024 * 1024), f"demand-zero mmap zero probe peak={peak_b} B >= 0.1 MiB"
    # Verify writeable flags were preserved during zeroing (rt_rw writeable; rt_ro/ro_arr/ro_mod read-only)
    assert all(w is True for k, _, w in checked if k == "rt_rw")
    assert all(w is False for k, _, w in checked if k in ("rt_ro", "ro_arr", "ro_mod"))
    assert rt_rw.array is arr_rw and rt_ro.array is arr_ro and mods["ro_arr"] is arr_ro and ro_mod.weight is arr_ro


def test_fs_bu1_review_warning2_and_3_f16_overflow_empty_row_and_mask_nan_propagation_cpu() -> None:
    """WARNING 2 & 3: F16 MASK_NEG_VAL_FP16 overflow emits 0.0; corrupt mask NaN propagates."""
    rng = np.random.default_rng(505)
    b, n_kv, n_rep, l_q, l_k, d = 1, 2, 2, 2, 4, 64
    n_q = n_kv * n_rep
    scale = 1.0 / math.sqrt(d)

    # WARNING 2: Craft float16 q, k so row 0 has strongly negative scores (~ -64.0) that overflow
    # to -inf when added to finite float16 MASK_NEG_VAL_FP16 (-65504.0), while row 1 stays finite!
    q_np = np.zeros((b, n_q, l_q, d), dtype=np.float16)
    q_np[:, :, 0, :] = np.float16(4.0)
    q_np[:, :, 1, :] = np.float16(0.25)
    k_np = np.full((b, n_kv, l_k, d), np.float16(-2.0), dtype=np.float16)
    v_np = rng.normal(size=(b, n_kv, l_k, d)).astype(np.float16)
    q_f16 = mx.array(q_np)
    k_f16 = mx.array(k_np)
    v_f16 = mx.array(v_np)
    qk = mx.quantize(k_f16, group_size=64, bits=8)
    qv = mx.quantize(v_f16, group_size=64, bits=8)
    mx.eval(q_f16, *qk, *qv)  # guard: allow-eval

    # Row 0 gets finite float16 -65504.0 across all columns -> (-64) + (-65504) = -inf in F16!
    # Row 1 gets 0.0 across all columns -> normal finite softmax.
    m_overflow = mx.array(
        [[[-65504.0] * l_k, [0.0] * l_k]],
        dtype=mx.float16,
    )
    out_no_lse = fused_quantized_sdpa(q_f16, qk, qv, scale=scale, mask=m_overflow, return_lse=False)
    out_with_lse, lse_ov = fused_quantized_sdpa(q_f16, qk, qv, scale=scale, mask=m_overflow, return_lse=True)
    assert isinstance(out_no_lse, mx.array) and isinstance(out_with_lse, mx.array)
    mx.eval(out_no_lse, out_with_lse, lse_ov)  # guard: allow-eval
    no_lse_np = np.asarray(out_no_lse.astype(mx.float32))  # guard: allow-fp32
    with_lse_np = np.asarray(out_with_lse.astype(mx.float32))  # guard: allow-fp32
    assert not np.isnan(no_lse_np).any(), "F16 score + MASK_NEG_VAL_FP16 overflow emitted NaN!"
    assert np.all(no_lse_np[:, :, 0, :] == 0.0), "F16 all--inf overflow row must emit 0.0!"
    assert np.all(with_lse_np[:, :, 0, :] == 0.0)
    assert np.array_equal(
        np.asarray(out_no_lse.view(mx.uint16)), np.asarray(out_with_lse.view(mx.uint16))
    )

    # WARNING 3: Corrupt NaN entry inside additive float mask propagates in fused_quantized_sdpa(return_lse=False)
    # rather than being silently dropped as masked, while exact -inf still masks K/V NaNs cleanly!
    m_nan_np = np.array([[[0.0, np.nan, -np.inf, 0.0], [0.0, 0.0, -np.inf, 0.0]]], dtype=np.float16)
    m_nan = mx.array(m_nan_np)
    out_nan = fused_quantized_sdpa(q_f16, qk, qv, scale=scale, mask=m_nan, return_lse=False)
    assert isinstance(out_nan, mx.array)
    mx.eval(out_nan)  # guard: allow-eval
    out_nan_np = np.asarray(out_nan.astype(mx.float32))  # guard: allow-fp32
    assert np.isnan(out_nan_np[:, :, 0, :]).all(), "Corrupt NaN in additive mask was silently erased!"
    assert not np.isnan(out_nan_np[:, :, 1, :]).any(), "Unrelated row 1 should remain finite!"
