"""Pure-CPU verification suite for Lane BX (`fs-m2pm`, `fs-d19k`, `fs-k9n5`, `fs-k096` PLE guard, `fs-w336` Part C).

100% deterministic pure-CPU tests under `FAST_SILICON_CPU_ONLY=1` with 0 GPU locks:
  1. `fs-m2pm` Part A & B: SDPA/LSE NaN-mask propagation, FP32 `<-1e30` (`-1e35`) out/LSE exactness,
     FP16 `MASK_NEG_VAL_FP16` overflow + `V=NaN` zero-leak across `_bf16_sdpa_with_lse`,
     `fused_quantized_sdpa`, `qsa._sparse(use_win=True)`, and `qsa._dense_quant_sdpa`, plus
     `QuantizedKVCache.attend` / `fused_quantized_sdpa_shared_prefix` explicit masks & global `row_starts`.
  2. `fs-d19k` Part A & B: `QuantizedKVCache.write`, `write_ragged`, `append_ragged`, `_store_packed`,
     `seal_deferred_prefill` sparse OOM/KI zero-leak & metadata rollback, plus `BatchQSAKVCache.append_b1`
     `_hot_sealed_end` / window / sparse rollback atomicity.
  3. `fs-k9n5` Part A & B: `Qwen4Cache.restore_slot` `_shared_prefix` local-only rollback (`cap=24/64`),
     `n=0` empty-snapshot alias preservation & tight `free=0` pool safety, pre-try `q4_quarot` hot-flush OOM
     rollback, `SharedPositionsBuffer._pos_restore_gen` sync, and Qwen3 `RollingHybridCache.restore_slot_from_hybrid_cache`
     1-fence wave-hoisting + atomic Layer-2 OOM rollback.
  4. `fs-k096` E11 swap guard: `DEFAULT_PLE_RESIDENT_RESERVE_BYTES == 4.0 GB`, `FAST_WORKER_SAFE_WIRED_LIMIT_BYTES`
     honoring in `ple_two_cap_bytes`, `< 5 ms` live free-UMA gating under `ple_mmap='auto'`, `planned_kv_bytes`,
     deterministic explicit `ple_mmap='on'/'off'`, and `_checkpoint.py` wiring.
  5. `fs-w336` Part C: `DiskBackedShardedEmbedding._read_q4_shard_run` & `_read_hot_rows_packed` `<= 1.9x`
     `tracemalloc` peak ratio on `>= 5 MiB` non-sidecar Q4_g32 runs + byte-exact `build_ple_hot_seed_sidecar`.
"""

from __future__ import annotations

import math
from pathlib import Path
import time
import tracemalloc
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from fast_shared import runtime_lessons as rt_lessons_mod
from fast_shared._kv_decode_metal import merge_attention_lse_log2
from fast_shared.kv_quant import (
    QuantizedKVCache,
    _apply_learned_sinks_log2,
    _bf16_sdpa_with_lse,
    _merge_lse_log2,
    _scores_softmax_and_lse,
    fused_quantized_sdpa,
)
from fast_shared.runtime_lessons import HostMemorySnapshot, MASK_NEG_VAL_FP16
from fast_shared.sparse_kv import SparseKvPagePool
from fast_qwen3.model import DeltaSlotCache, GrowingKVCache
from fast_qwen3.rolling import RollingHybridCache
from fast_qwen4 import _checkpoint as ckpt_mod
from fast_qwen4 import ple as ple_mod
from fast_qwen4.model import Qwen4Cache, Qwen4Config
from fast_qwen4.ple import (
    DEFAULT_PLE_RESIDENT_RESERVE_BYTES,
    DeviceResidentShardedPLE,
    DiskBackedShardedEmbedding,
    NGramHasher,
    _read_hot_rows_packed,
    build_ple_hot_seed_sidecar,
    can_fit_resident_ple,
    load_preseeded_ple_cache,
    ple_two_cap_bytes,
    sample_live_free_uma_bytes,
    should_use_ple_mmap,
)
from fast_qwen4.qsa import (
    BatchQSAKVCache,
    QSASelection,
    Qwen4SparseAttention,
    SharedPositionsBuffer,
    _combine_lse_log2,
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
# Strict v2p==py, Fence-Counting & GPU-UAF Mock Backend
# ---------------------------------------------------------------------------


class _StrictV2pBackend:
    """Physical-page-accurate CPU mock tracking live v2p mappings, map fences, and UAF checks."""

    def __init__(self, *, page_size_bytes: int = 4096) -> None:
        self._page_size_bytes = int(page_size_bytes)
        self._next_ctx = 1
        self._ctxs: dict[int, dict[str, Any]] = {}
        self._arr_to_buf: dict[int, tuple[int, int]] = {}
        self._keep_arrays: dict[int, mx.array] = {}
        self.map_hook: Callable[[int, int, Sequence[int], Sequence[int]], None] | None = None
        self.unmap_hook: Callable[[int, int, Sequence[int]], None] | None = None
        self.commit_fence_hook: Callable[[int], None] | None = None
        self.zero_calls: int = 0
        self.map_calls: int = 0
        self.commit_map_fences: int = 0
        self.uaf_violations: list[str] = []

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
        c["vbufs"][bid] = {"n_pages": int(n_pages), "v2p": {}, "arr_ids": set()}
        return bid, 0, 0x600000 + bid * 0x1000

    def release_virtual_buffer(self, ctx_ptr: int, buf_id: int) -> None:
        c = self._ctxs.get(int(ctx_ptr))
        if c is None:
            return
        vb = c["vbufs"].pop(int(buf_id), None)
        if vb is not None:
            for aid in vb.get("arr_ids", ()):
                self._arr_to_buf.pop(aid, None)
                self._keep_arrays.pop(aid, None)

    def _register_updated_arr(self, old_arr: mx.array, new_arr: mx.array) -> None:
        ref = self._arr_to_buf.get(id(old_arr))
        if ref is None:
            return
        ctx_ptr, buf_id = ref
        c = self._ctxs.get(ctx_ptr)
        if c is None or buf_id not in c["vbufs"]:
            return
        c["vbufs"][buf_id]["arr_ids"].add(id(new_arr))
        self._arr_to_buf[id(new_arr)] = (ctx_ptr, buf_id)
        self._keep_arrays[id(new_arr)] = new_arr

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
        vb["arr_ids"].add(id(arr))
        self._arr_to_buf[id(arr)] = (int(ctx_ptr), int(buf_id))
        self._keep_arrays[id(arr)] = arr
        return arr

    def begin_unmap_fence(self, ctx_ptr: int) -> None:
        del ctx_ptr

    def commit_map_fence(self, ctx_ptr: int) -> None:
        self.commit_map_fences += 1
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
        self.map_calls += 1
        if sync_mode == 0:
            self.commit_map_fences += 1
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
        if sync_mode == 0:
            self.commit_map_fences += 1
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
        for arr in (k_arr, v_arr):
            if arr is not None and id(arr) not in self._arr_to_buf:
                self.uaf_violations.append("zero_pages_uaf")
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
        dst_is_bhtd: bool = False,
        single_buffer: bool = False,
    ) -> tuple[mx.array, mx.array | None]:
        for arr in (k_dst, v_dst):
            if arr is not None and id(arr) not in self._arr_to_buf:
                self.uaf_violations.append("scatter_prefill_uaf")
        orig_k, orig_v = k_dst, v_dst
        s_list = [int(x) for x in np.array(slot_ids).reshape(-1).tolist()]
        vl_list = (
            None
            if valid_lens is None
            else [int(x) for x in np.array(valid_lens).reshape(-1).tolist()]
        )
        t_len = int(k_src.shape[1] if src_is_bthd else k_src.shape[2])
        s0 = int(start_pos)
        for r, sid in enumerate(s_list):
            vl = t_len if vl_list is None else min(t_len, max(0, vl_list[r]))
            if vl <= 0:
                continue
            ks_r = k_src[r, :vl] if src_is_bthd else k_src[r, :, :vl]
            if src_is_bthd == dst_is_bhtd:
                ks_r = ks_r.swapaxes(0, 1)
            if dst_is_bhtd:
                k_dst[sid, :, s0 : s0 + vl] = ks_r.astype(k_dst.dtype)
            else:
                k_dst[sid, s0 : s0 + vl] = ks_r.astype(k_dst.dtype)
            if not single_buffer and v_dst is not None and v_src is not None:
                vs_r = v_src[r, :vl] if src_is_bthd else v_src[r, :, :vl]
                if src_is_bthd == dst_is_bhtd:
                    vs_r = vs_r.swapaxes(0, 1)
                if dst_is_bhtd:
                    v_dst[sid, :, s0 : s0 + vl] = vs_r.astype(v_dst.dtype)
                else:
                    v_dst[sid, s0 : s0 + vl] = vs_r.astype(v_dst.dtype)
        self._register_updated_arr(orig_k, k_dst)
        if not single_buffer and orig_v is not None and v_dst is not None:
            self._register_updated_arr(orig_v, v_dst)
            return k_dst, v_dst
        return k_dst, None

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
        dst_is_bhtd: bool = False,
        single_buffer: bool = False,
    ) -> tuple[mx.array, mx.array | None]:
        del k_src, v_src, slot_ids, positions, src_is_bthd, dst_is_bhtd
        for arr in (k_dst, v_dst):
            if arr is not None and id(arr) not in self._arr_to_buf:
                self.uaf_violations.append("scatter_decode_uaf")
        return (k_dst, None) if (single_buffer or v_dst is None) else (k_dst, v_dst)


def _make_pool(max_pages: int, *, page_size_bytes: int = 4096) -> tuple[_StrictV2pBackend, SparseKvPagePool]:
    be = _StrictV2pBackend(page_size_bytes=page_size_bytes)
    pool = SparseKvPagePool(
        budget_bytes=max_pages * page_size_bytes,
        page_size_bytes=page_size_bytes,
        backend=be,
    )
    return be, pool


# ===========================================================================
# 1. `fs-m2pm` Part A & Part B
# ===========================================================================


def test_fs_m2pm_part_a_nan_propagation_and_extreme_neg_fp32_scores_cpu() -> None:
    """`fs-m2pm` Part A.1: NaN mask/LSE propagation, masked-KV zero-leak, and FP32 `-1e35` exactness."""
    # (1) _scores_softmax_and_lse on [NaN, 1.0], [NaN, -inf], masked [NaN, 1.0], and valid [-1e35].
    for row_vals, vb_vals in (
        ([math.nan, 1.0], None),
        ([math.nan, 1.0], [True, True]),
        ([math.nan, -math.inf], [True, False]),
    ):
        sc = mx.array([[[row_vals]]], dtype=mx.float32)  # guard: allow-fp32
        vb = None if vb_vals is None else mx.array([[[vb_vals]]], dtype=mx.bool_)
        probs, lse = _scores_softmax_and_lse(sc, valid_bool=vb, out_dtype=mx.float32)  # guard: allow-fp32
        mx.eval(probs, lse)  # guard: allow-eval
        assert bool(np.all(np.isnan(np.array(probs))))
        assert bool(np.all(np.isnan(np.array(lse))))

    # Masked NaN (valid=[False, True]) must NOT leak NaN.
    sc_masked = mx.array([[[[math.nan, 1.0]]]], dtype=mx.float32)  # guard: allow-fp32
    vb_masked = mx.array([[[[False, True]]]], dtype=mx.bool_)
    p_m, lse_m = _scores_softmax_and_lse(sc_masked, valid_bool=vb_masked, out_dtype=mx.float32)  # guard: allow-fp32
    mx.eval(p_m, lse_m)  # guard: allow-eval
    np.testing.assert_allclose(np.array(p_m), [[[[0.0, 1.0]]]], atol=1e-6)
    assert math.isfinite(float(np.array(lse_m).item()))

    # (2) _bf16_sdpa_with_lse: NaN additive mask propagates NaN; valid FP32 score=-1e35 returns exact out=3.0.
    q = mx.ones((1, 2, 1, 64), dtype=mx.float32)  # guard: allow-fp32
    k = mx.ones((1, 1, 2, 64), dtype=mx.float32)  # guard: allow-fp32
    v = mx.full((1, 1, 2, 64), 3.0, dtype=mx.float32)  # guard: allow-fp32
    for m_vals in ([math.nan, 0.0], [math.nan, -math.inf]):
        mask = mx.array([[[m_vals]]], dtype=mx.float32)  # guard: allow-fp32
        out, lse = _bf16_sdpa_with_lse(q, k, v, scale=1.0, mask=mask)
        mx.eval(out, lse)  # guard: allow-eval
        assert bool(np.all(np.isnan(np.array(out))))
        assert bool(np.all(np.isnan(np.array(lse))))

    k_neg = mx.full((1, 1, 1, 64), -1e35 / 64.0, dtype=mx.float32)  # guard: allow-fp32
    v_neg = mx.full((1, 1, 1, 64), 3.0, dtype=mx.float32)  # guard: allow-fp32
    out_neg, lse_neg = _bf16_sdpa_with_lse(q, k_neg, v_neg, scale=1.0)
    mx.eval(out_neg, lse_neg)  # guard: allow-eval
    np.testing.assert_allclose(np.array(out_neg), 3.0, rtol=1e-5, atol=1e-5)
    assert float(np.array(lse_neg)[0, 0, 0, 0]) < -1e34

    # (3) fused_quantized_sdpa across return_lse, seq_lens, sinks, k_sink_bf16/k_hot_bf16.
    k_q_src = mx.ones((1, 1, 2, 64), dtype=mx.float32)  # guard: allow-fp32
    v_q_src = mx.full((1, 1, 2, 64), 2.0, dtype=mx.float32)  # guard: allow-fp32
    kq = mx.quantize(k_q_src, group_size=64, bits=8)
    vq = mx.quantize(v_q_src, group_size=64, bits=8)
    mask_nan2 = mx.array([[[[math.nan, 0.0]]]], dtype=mx.float32)  # guard: allow-fp32
    mask_nan_inf = mx.array([[[[math.nan, -math.inf]]]], dtype=mx.float32)  # guard: allow-fp32
    sinks = mx.array([0.0, 0.0], dtype=mx.float32)  # guard: allow-fp32

    for m_in in (mask_nan2, mask_nan_inf):
        o_plain = fused_quantized_sdpa(q, kq, vq, scale=1.0, mask=m_in)
        o_lse, lse_q = fused_quantized_sdpa(q, kq, vq, scale=1.0, mask=m_in, return_lse=True)
        o_rag = fused_quantized_sdpa(q, kq, vq, scale=1.0, mask=m_in, seq_lens=[2])
        o_sinks = fused_quantized_sdpa(q, kq, vq, scale=1.0, mask=m_in, sinks=sinks)
        mx.eval(o_plain, o_lse, lse_q, o_rag, o_sinks)  # guard: allow-eval
        for arr in (o_plain, o_lse, lse_q, o_rag, o_sinks):
            assert bool(np.all(np.isnan(np.array(arr))))

    # With k_sink_bf16 and k_hot_bf16 (both return_lse=False and return_lse=True)
    k_sk = mx.ones((1, 1, 1, 64), dtype=mx.float32)  # guard: allow-fp32
    v_sk = mx.full((1, 1, 1, 64), 4.0, dtype=mx.float32)  # guard: allow-fp32
    k_ht = mx.ones((1, 1, 1, 64), dtype=mx.float32)  # guard: allow-fp32
    v_ht = mx.full((1, 1, 1, 64), 5.0, dtype=mx.float32)  # guard: allow-fp32
    mask_win_nan = mx.array([[[[math.nan, 0.0, 0.0, 0.0]]]], dtype=mx.float32)  # guard: allow-fp32
    o_win_no_lse = fused_quantized_sdpa(
        q, kq, vq, scale=1.0, mask=mask_win_nan, k_sink_bf16=k_sk, v_sink_bf16=v_sk, k_hot_bf16=k_ht, v_hot_bf16=v_ht
    )
    o_win_lse, lse_win = fused_quantized_sdpa(
        q,
        kq,
        vq,
        scale=1.0,
        mask=mask_win_nan,
        k_sink_bf16=k_sk,
        v_sink_bf16=v_sk,
        k_hot_bf16=k_ht,
        v_hot_bf16=v_ht,
        return_lse=True,
    )
    mx.eval(o_win_no_lse, o_win_lse, lse_win)  # guard: allow-eval
    assert bool(np.all(np.isnan(np.array(o_win_no_lse))))
    assert bool(np.all(np.isnan(np.array(o_win_lse))))
    assert bool(np.all(np.isnan(np.array(lse_win))))

    # (4) Downstream LSE combiners: _merge_lse_log2, merge_attention_lse_log2, _apply_learned_sinks_log2.
    l_nan = mx.full((1, 2, 1, 1), math.nan, dtype=mx.float32)  # guard: allow-fp32
    l_one = mx.full((1, 2, 1, 1), 1.0, dtype=mx.float32)  # guard: allow-fp32
    l_neg35 = mx.full((1, 2, 1, 1), -1e35, dtype=mx.float32)  # guard: allow-fp32
    l_empty = mx.full((1, 2, 1, 1), -1e38, dtype=mx.float32)  # guard: allow-fp32
    o1 = mx.full((1, 2, 1, 8), 3.0, dtype=mx.float32)  # guard: allow-fp32
    o2 = mx.full((1, 2, 1, 8), 7.0, dtype=mx.float32)  # guard: allow-fp32

    m_lse_nan = _merge_lse_log2(l_nan, l_one)
    m_lse_nan_e = _merge_lse_log2(l_nan, l_empty)
    m_lse_neg35 = _merge_lse_log2(l_neg35, l_empty)
    m_out_nan2 = merge_attention_lse_log2(o1, l_nan, o2, l_nan)
    m_out_nan1 = merge_attention_lse_log2(o1, l_nan, o2, l_one)
    m_out_neg35 = merge_attention_lse_log2(o1, l_neg35, o2, l_empty)
    s_out_nan = _apply_learned_sinks_log2(o1, l_nan, sinks)
    mx.eval(m_lse_nan, m_lse_nan_e, m_lse_neg35, m_out_nan2, m_out_nan1, m_out_neg35, s_out_nan)  # guard: allow-eval
    assert bool(np.all(np.isnan(np.array(m_lse_nan))))
    assert bool(np.all(np.isnan(np.array(m_lse_nan_e))))
    np.testing.assert_allclose(np.array(m_lse_neg35), -1e35, rtol=1e-6)
    assert bool(np.all(np.isnan(np.array(m_out_nan2))))
    assert bool(np.all(np.isnan(np.array(m_out_nan1))))
    np.testing.assert_allclose(np.array(m_out_neg35), 3.0, atol=1e-6)
    assert bool(np.all(np.isnan(np.array(s_out_nan))))


def test_fs_m2pm_part_a_fp16_mask_overflow_v_nan_zero_leak_cpu() -> None:
    """`fs-m2pm` Part A.2: FP16 score+MASK_NEG_VAL_FP16 -> -inf + V=NaN emits exact finite output."""
    q = mx.ones((1, 2, 1, 64), dtype=mx.float16)
    k = mx.concatenate(
        [
            mx.full((1, 1, 1, 64), -100.0 / 64.0, dtype=mx.float16),
            mx.zeros((1, 1, 1, 64), dtype=mx.float16),
        ],
        axis=2,
    )
    v_partial = mx.concatenate(
        [
            mx.full((1, 1, 1, 64), math.nan, dtype=mx.float16),
            mx.full((1, 1, 1, 64), 2.0, dtype=mx.float16),
        ],
        axis=2,
    )
    mask_partial = mx.array([[[[MASK_NEG_VAL_FP16, 0.0]]]], dtype=mx.float16)
    mask_all = mx.array([[[[MASK_NEG_VAL_FP16, MASK_NEG_VAL_FP16]]]], dtype=mx.float16)

    # _bf16_sdpa_with_lse partial & all-overflow
    out_bf, lse_bf = _bf16_sdpa_with_lse(q, k, v_partial, scale=1.0, mask=mask_partial)
    k_all = mx.full((1, 1, 2, 64), -100.0 / 64.0, dtype=mx.float16)
    v_all = mx.full((1, 1, 2, 64), math.nan, dtype=mx.float16)
    out_bf_all, lse_bf_all = _bf16_sdpa_with_lse(q, k_all, v_all, scale=1.0, mask=mask_all)
    mx.eval(out_bf, lse_bf, out_bf_all, lse_bf_all)  # guard: allow-eval
    np.testing.assert_allclose(np.array(out_bf).astype(np.float32), 2.0, atol=1e-3)
    np.testing.assert_allclose(np.array(out_bf_all).astype(np.float32), 0.0, atol=1e-6)
    assert float(np.array(lse_bf_all)[0, 0, 0, 0]) == float(np.float32(-1e38))

    # fused_quantized_sdpa: return_lse=False, return_lse=True, and seq_lens=[2] (has_ragged=True)
    kq = mx.quantize(k, group_size=64, bits=8)
    vq_clean = mx.quantize(mx.full((1, 1, 2, 64), 2.0, dtype=mx.float16), group_size=64, bits=8)
    # Inject NaN into quantized V scale for col 0 (simulating uninitialized/NaN masked slot)
    vs_nan = mx.concatenate(
        [mx.full((1, 1, 1, 1), math.nan, dtype=mx.float16), vq_clean[1][:, :, 1:2, :]], axis=2
    )
    vq_nan0 = (vq_clean[0], vs_nan, vq_clean[2])

    o_plain = fused_quantized_sdpa(q, kq, vq_nan0, scale=1.0, mask=mask_partial)
    o_lse, lse_q = fused_quantized_sdpa(q, kq, vq_nan0, scale=1.0, mask=mask_partial, return_lse=True)
    o_rag = fused_quantized_sdpa(q, kq, vq_nan0, scale=1.0, mask=mask_partial, seq_lens=[2])
    kq_all = mx.quantize(k_all, group_size=64, bits=8)
    vq_nan_all = (vq_clean[0], mx.full((1, 1, 2, 1), math.nan, dtype=mx.float16), vq_clean[2])
    o_lse_all, _ = fused_quantized_sdpa(q, kq_all, vq_nan_all, scale=1.0, mask=mask_all, return_lse=True)
    mx.eval(o_plain, o_lse, lse_q, o_rag, o_lse_all)  # guard: allow-eval
    for arr in (o_plain, o_lse, o_rag):
        np.testing.assert_allclose(np.array(arr).astype(np.float32), 2.0, atol=5e-2)
    np.testing.assert_allclose(np.array(o_lse_all).astype(np.float32), 0.0, atol=1e-6)


def test_fs_m2pm_part_a_shared_prefix_explicit_mask_and_row_starts_cpu() -> None:
    """`fs-m2pm` Part A.3: QuantizedKVCache.attend with _shared_prefix on explicit mask & global row_starts."""
    rng = np.random.default_rng(20261217)
    b, h_q, h_kv, d = 2, 4, 2, 64
    pre_len, suf_len = 8, 8
    scale = 1.0 / math.sqrt(d)

    k_pre = mx.array((rng.standard_normal((1, h_kv, pre_len, d)) * 0.5).astype(np.float32), dtype=mx.bfloat16)
    v_pre = mx.array((rng.standard_normal((1, h_kv, pre_len, d)) * 0.5).astype(np.float32), dtype=mx.bfloat16)
    k_suf = mx.array((rng.standard_normal((b, h_kv, suf_len, d)) * 0.5).astype(np.float32), dtype=mx.bfloat16)
    v_suf = mx.array((rng.standard_normal((b, h_kv, suf_len, d)) * 0.5).astype(np.float32), dtype=mx.bfloat16)
    q = mx.array((rng.standard_normal((b, h_q, 1, d)) * 0.5).astype(np.float32), dtype=mx.bfloat16)

    for bf16_win in (False, True):
        c_pre = QuantizedKVCache(step=16, bits=8, group_size=64, bf16_window=bf16_win, n_sinks=4, n_hot=4, page_size=4)
        c_pre.write(k_pre, v_pre)

        c = QuantizedKVCache(step=16, bits=8, group_size=64, bf16_window=bf16_win, n_sinks=4, n_hot=4, page_size=4)
        c.attach_shared_prefix(c_pre)
        c.write(k_suf[:, :, :-1, :], v_suf[:, :, :-1, :])

        # Explicit additive mask (2, 1, 1, 16) masking mixed prefix & suffix positions per batch row
        mask_np = np.zeros((b, 1, 1, pre_len + suf_len), dtype=np.float32)
        mask_np[0, 0, 0, [0, 3, 9, 14]] = -np.inf
        mask_np[1, 0, 0, :pre_len] = -np.inf  # row 1 masks entire prefix!
        mask_add = mx.array(mask_np, dtype=mx.bfloat16)

        out_add = c.attend(q, k_suf[:, :, -1:, :], v_suf[:, :, -1:, :], scale=scale, mask=mask_add)
        k_dq, v_dq = c.fetch_dequantized(out_dtype=mx.bfloat16)
        ref_add, _ = _bf16_sdpa_with_lse(q, k_dq, v_dq, scale=scale, mask=mask_add)
        mx.eval(out_add, ref_add)  # guard: allow-eval
        diff_add = float(mx.max(mx.abs(out_add.astype(mx.float32) - ref_add.astype(mx.float32))).item())  # guard: allow-fp32
        assert diff_add < 1e-2, f"explicit additive mask diff={diff_add} (bf16_win={bf16_win})"

        # Explicit boolean mask (2, 1, 1, 16)
        c_bool = QuantizedKVCache(step=16, bits=8, group_size=64, bf16_window=bf16_win, n_sinks=4, n_hot=4, page_size=4)
        c_bool.attach_shared_prefix(c_pre)
        c_bool.write(k_suf[:, :, :-1, :], v_suf[:, :, :-1, :])
        mask_bool = mx.array(mask_np == 0.0, dtype=mx.bool_)
        out_bool = c_bool.attend(q, k_suf[:, :, -1:, :], v_suf[:, :, -1:, :], scale=scale, mask=mask_bool)
        mx.eval(out_bool)  # guard: allow-eval
        diff_bool = float(mx.max(mx.abs(out_bool.astype(mx.float32) - ref_add.astype(mx.float32))).item())  # guard: allow-fp32
        assert diff_bool < 1e-2

        # Global row_starts spanning prefix and suffix: [10, 10] and [4, 10]
        for rs in ([10, 10], [4, 10]):
            c_rs = QuantizedKVCache(step=16, bits=8, group_size=64, bf16_window=bf16_win, n_sinks=4, n_hot=4, page_size=4)
            c_rs.attach_shared_prefix(c_pre)
            c_rs.write(k_suf[:, :, :-1, :], v_suf[:, :, :-1, :])
            out_rs = c_rs.attend(q, k_suf[:, :, -1:, :], v_suf[:, :, -1:, :], scale=scale, row_starts=rs)
            k_dq_rs, v_dq_rs = c_rs.fetch_dequantized(out_dtype=mx.bfloat16)
            ref_rs, _ = _bf16_sdpa_with_lse(q, k_dq_rs, v_dq_rs, scale=scale, row_starts=rs)
            mx.eval(out_rs, ref_rs)  # guard: allow-eval
            diff_rs = float(mx.max(mx.abs(out_rs.astype(mx.float32) - ref_rs.astype(mx.float32))).item())  # guard: allow-fp32
            assert diff_rs < 1e-2, f"row_starts={rs} diff={diff_rs} (bf16_win={bf16_win})"


def test_fs_m2pm_part_a_shared_prefix_causal_straddling_row_ends_cpu() -> None:
    """`fs-m2pm` WARNING 2: multi-token causal + shared prefix matches dequant ref when row_ends < pre_len + s_len."""
    rng = np.random.default_rng(20261218)
    b, h_q, h_kv, d = 2, 4, 2, 64
    pre_len, suf_len, s_len = 8, 8, 4
    scale = 1.0 / math.sqrt(d)

    k_pre = mx.array((rng.standard_normal((1, h_kv, pre_len, d)) * 0.4).astype(np.float32), dtype=mx.float32)  # guard: allow-fp32
    v_pre = mx.array((rng.standard_normal((1, h_kv, pre_len, d)) * 0.4).astype(np.float32), dtype=mx.float32)  # guard: allow-fp32
    k_suf = mx.array((rng.standard_normal((b, h_kv, suf_len, d)) * 0.4).astype(np.float32), dtype=mx.float32)  # guard: allow-fp32
    v_suf = mx.array((rng.standard_normal((b, h_kv, suf_len, d)) * 0.4).astype(np.float32), dtype=mx.float32)  # guard: allow-fp32
    q = mx.array((rng.standard_normal((b, h_q, s_len, d)) * 0.4).astype(np.float32), dtype=mx.float32)  # guard: allow-fp32

    for bf16_win in (False, True):
        c_pre = QuantizedKVCache(step=16, bits=8, group_size=64, bf16_window=bf16_win, n_sinks=4, n_hot=4, page_size=4)
        c_pre.write(k_pre, v_pre)

        for re_case in ([6, 16], [10, 16]):
            c = QuantizedKVCache(step=16, bits=8, group_size=64, bf16_window=bf16_win, n_sinks=4, n_hot=4, page_size=4)
            c.attach_shared_prefix(c_pre)
            c.write(k_suf[:, :, :-s_len, :], v_suf[:, :, :-s_len, :])
            out_c = c.attend(
                q,
                k_suf[:, :, -s_len:, :],
                v_suf[:, :, -s_len:, :],
                scale=scale,
                mask="causal",
                row_ends=re_case,
            )
            k_dq, v_dq = c.fetch_dequantized(out_dtype=mx.float32)  # guard: allow-fp32
            ref_c, _ = _bf16_sdpa_with_lse(q, k_dq, v_dq, scale=scale, mask="causal", row_ends=re_case)
            mx.eval(out_c, ref_c)  # guard: allow-eval
            diff = float(mx.max(mx.abs(out_c - ref_c)).item())
            assert diff < 1e-4, f"causal shared-prefix row_ends={re_case} bf16_win={bf16_win} diff={diff}"
            # Also verify per-row diff explicitly so neither row 0 (straddling/prefix-only) nor row 1 slips.
            for r in range(b):
                r_diff = float(mx.max(mx.abs(out_c[r] - ref_c[r])).item())
                assert r_diff < 1e-4, f"row={r} row_ends={re_case} bf16_win={bf16_win} diff={r_diff}"


def test_fs_m2pm_part_b_qsa_nan_guards_and_fp16_overflow_cpu() -> None:
    """`fs-m2pm` Part B: QSA NaN-mask propagation & FP16 MASK_NEG_VAL_FP16 overflow V-NaN guards."""
    # (1) _combine_lse_log2 NaN & <-1e30 preservation
    l_nan = mx.array([[[[math.nan]]]], dtype=mx.float32)  # guard: allow-fp32
    l_one = mx.array([[[[1.0]]]], dtype=mx.float32)  # guard: allow-fp32
    l_neg35 = mx.array([[[[-1e35]]]], dtype=mx.float32)  # guard: allow-fp32
    l_empty = mx.array([[[[-1e38]]]], dtype=mx.float32)  # guard: allow-fp32
    c_nan = _combine_lse_log2(l_nan, l_one)
    c_neg35 = _combine_lse_log2(l_neg35, l_empty)
    mx.eval(c_nan, c_neg35)  # guard: allow-eval
    assert bool(np.isnan(np.array(c_nan).item()))
    np.testing.assert_allclose(np.array(c_neg35), -1e35, rtol=1e-6)

    # Tiny Qwen4SparseAttention (h=4, kv=2, d=64, idx_d=32, compress_ratio=2, block_topk=1)
    attn = Qwen4SparseAttention(
        hidden_size=256,
        n_heads=4,
        n_kv_heads=2,
        head_dim=64,
        index_heads=2,
        index_head_dim=32,
        compress_ratio=2,
        block_topk=1,
    )
    attn.scale = 1.0

    # (2) [NaN, -inf] additive mask on _masked_dense, _sparse(bf16), _sparse(q8, use_win=False/True), _dense_quant_sdpa
    q = mx.ones((1, 4, 1, 64), dtype=mx.float16)
    k_bf = mx.ones((1, 4, 2, 64), dtype=mx.float16)
    v_bf = mx.full((1, 4, 2, 64), 2.0, dtype=mx.float16)
    sel = QSASelection(
        blocks=mx.array([[[0]]], dtype=mx.int32),
        complete=mx.array([[1]], dtype=mx.int32),
        ends=mx.array([[4]], dtype=mx.int32),
        padding=mx.array([0], dtype=mx.int32),
        ratio=2,
        key_len=4,
    )
    m_nan_inf = mx.array([[[[math.nan, -math.inf, -math.inf, -math.inf]]]], dtype=mx.float16)
    o_md = attn._masked_dense(q, k_bf, v_bf, sel, m_nan_inf, None, (0,))
    o_sp_bf = attn._sparse(q, k_bf, v_bf, sel, m_nan_inf, None, (0,))
    mx.eval(o_md, o_sp_bf)  # guard: allow-eval
    assert bool(np.all(np.isnan(np.array(o_md))))
    assert bool(np.all(np.isnan(np.array(o_sp_bf))))

    # Also cover `_run_dense` and `exact=True` sequential dense `[NaN, -inf]` propagation!
    x_dense = mx.ones((1, 2, 256), dtype=mx.float16)
    m_dense_nan = mx.array([[[[math.nan, -math.inf], [math.nan, -math.inf]]]], dtype=mx.float16)
    o_run_dense = attn(x_dense, mask=m_dense_nan, exact=False)
    c_seq = BatchQSAKVCache(1, 8, 2, 64, 32, compress_ratio=2, dtype=mx.float16)
    o_seq_dense = attn(x_dense, mask=m_dense_nan, cache=c_seq, exact=True)
    mx.eval(o_run_dense, o_seq_dense)  # guard: allow-eval
    assert bool(np.all(np.isnan(np.array(o_run_dense))))
    assert bool(np.all(np.isnan(np.array(o_seq_dense))))

    # Quantized q8 cache (use_win=False and use_win=True)
    for use_win in (False, True):
        c_q8 = BatchQSAKVCache(
            1, 8, 2, 64, 32, compress_ratio=2, dtype=mx.float16, kv_mode="q8", group_size=64, bf16_window=use_win, n_sinks=1, n_hot=1
        )
        ik = mx.zeros((1, 4, 32), dtype=mx.float16)
        c_q8.append(k_bf, v_bf, ik, position_ids=mx.arange(4, dtype=mx.int32)[None], indexer=attn.indexer)
        o_sp_q8 = attn._sparse(q, c_q8.k_buf, c_q8.v_buf, sel, m_nan_inf, c_q8, (0,))
        mx.eval(o_sp_q8)  # guard: allow-eval
        assert bool(np.all(np.isnan(np.array(o_sp_q8)))), f"_sparse(q8, use_win={use_win}) suppressed NaN"

    # _dense_quant_sdpa on [NaN, 0.0, 0.0, 0.0] (col 0 in BF16 sink window, cols 1..2 quant)
    c_dq = BatchQSAKVCache(
        1, 8, 2, 64, 32, compress_ratio=2, dtype=mx.float16, kv_mode="q8", group_size=64, bf16_window=True, n_sinks=1, n_hot=1
    )
    c_dq.append(k_bf, v_bf, mx.zeros((1, 4, 32), dtype=mx.float16), position_ids=mx.arange(4, dtype=mx.int32)[None], indexer=attn.indexer)
    m_nan_0 = mx.array([[[[math.nan, 0.0, 0.0, 0.0]]]], dtype=mx.float16)
    o_dq = attn._dense_quant_sdpa(q, c_dq, (0,), 4, m_nan_0, starts=(0,), paddings=(0,), is_ragged=False)
    mx.eval(o_dq)  # guard: allow-eval
    assert bool(np.all(np.isnan(np.array(o_dq))))

    # (3) FP16 MASK_NEG_VAL_FP16 overflow + V_sink=NaN / V_quant=NaN in _sparse(use_win=True) & _dense_quant_sdpa
    k_ov = mx.concatenate(
        [
            mx.full((1, 2, 2, 64), -100.0 / 64.0, dtype=mx.float16),  # cols 0,1 overflow FP16 with -65504
            mx.zeros((1, 2, 2, 64), dtype=mx.float16),  # cols 2,3 finite
        ],
        axis=1,
    )
    v_ov = mx.full((1, 4, 2, 64), 2.0, dtype=mx.float16)
    c_ov = BatchQSAKVCache(
        1, 8, 2, 64, 32, compress_ratio=2, dtype=mx.float16, kv_mode="q8", group_size=64, bf16_window=True, n_sinks=1, n_hot=1
    )
    c_ov.append(k_ov, v_ov, mx.zeros((1, 4, 32), dtype=mx.float16), position_ids=mx.arange(4, dtype=mx.int32)[None], indexer=attn.indexer)
    # Poison V_sink[0] and V_quant scale col 1 with NaN
    assert c_ov.v_sink_bf16 is not None
    c_ov.v_sink_bf16[0, 0] = mx.full((2, 64), math.nan, dtype=mx.float16)
    c_ov.v_buf = (
        c_ov.v_buf[0],
        mx.concatenate(
            [
                c_ov.v_buf[1][:, :1],
                mx.full((1, 1, 2, 1), math.nan, dtype=mx.float16),
                c_ov.v_buf[1][:, 2:],
            ],
            axis=1,
        ),
        c_ov.v_buf[2],
    )
    m_ov_partial = mx.array([[[[MASK_NEG_VAL_FP16, MASK_NEG_VAL_FP16, 0.0, 0.0]]]], dtype=mx.float16)
    o_sp_part = attn._sparse(q, c_ov.k_buf, c_ov.v_buf, sel, m_ov_partial, c_ov, (0,))
    o_dq_part = attn._dense_quant_sdpa(q, c_ov, (0,), 4, m_ov_partial, starts=(0,), paddings=(0,), is_ragged=False)
    mx.eval(o_sp_part, o_dq_part)  # guard: allow-eval
    assert bool(np.all(np.isfinite(np.array(o_sp_part))))
    assert bool(np.all(np.isfinite(np.array(o_dq_part))))
    np.testing.assert_allclose(np.array(o_sp_part).astype(np.float32), 2.0, atol=5e-2)
    np.testing.assert_allclose(np.array(o_dq_part).astype(np.float32), 2.0, atol=5e-2)

    # All-overflow with V_sink=NaN -> exact 0.0
    k_all_ov = mx.full((1, 4, 2, 64), -100.0 / 64.0, dtype=mx.float16)
    c_all_ov = BatchQSAKVCache(
        1, 8, 2, 64, 32, compress_ratio=2, dtype=mx.float16, kv_mode="q8", group_size=64, bf16_window=True, n_sinks=1, n_hot=1
    )
    c_all_ov.append(k_all_ov, v_ov, mx.zeros((1, 4, 32), dtype=mx.float16), position_ids=mx.arange(4, dtype=mx.int32)[None], indexer=attn.indexer)
    assert c_all_ov.v_sink_bf16 is not None
    c_all_ov.v_sink_bf16[0, 0] = mx.full((2, 64), math.nan, dtype=mx.float16)
    m_ov_all = mx.full((1, 1, 1, 4), MASK_NEG_VAL_FP16, dtype=mx.float16)
    o_sp_all = attn._sparse(q, c_all_ov.k_buf, c_all_ov.v_buf, sel, m_ov_all, c_all_ov, (0,))
    mx.eval(o_sp_all)  # guard: allow-eval
    np.testing.assert_allclose(np.array(o_sp_all).astype(np.float32), 0.0, atol=1e-6)


# ===========================================================================
# 2. `fs-d19k` Part A & Part B
# ===========================================================================


def test_fs_d19k_part_a_write_and_write_ragged_oom_zero_leak_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`fs-d19k` Part A.1 & A.2: write_ragged and write hoist hot alloc & roll back sparse OOMs cleanly."""
    be, pool = _make_pool(64)
    k = mx.ones((2, 2, 16, 64), dtype=mx.bfloat16)
    v = mx.ones((2, 2, 16, 64), dtype=mx.bfloat16)

    # (1) write_ragged: _ensure_hot_capacity OOM -> 0 leaked pages, 0 open vbufs, retry succeeds!
    c_wr = QuantizedKVCache(
        bits=8, group_size=64, bf16_window=True, n_sinks=4, n_hot=4, page_size=4, sparse_pool=pool, sparse_capacity=32
    )
    orig_ensure_hot = c_wr._ensure_hot_capacity

    def _boom_hot(*args: Any, **kwargs: Any) -> None:
        raise MemoryError("injected hot OOM")

    monkeypatch.setattr(c_wr, "_ensure_hot_capacity", _boom_hot)
    with pytest.raises(MemoryError, match="injected hot OOM"):
        c_wr.write_ragged(k, v, [16, 16])
    assert pool.allocated_phys_pages == 0
    assert be.live_vbuf_count(pool._ctx) == 0
    assert c_wr._sparse is None
    assert (c_wr.sink_len, c_wr.n_sealed, c_wr.hot_len, c_wr.offset, c_wr.row_ends) == (0, 0, 0, 0, None)
    assert not be.uaf_violations

    # Retrying write_ragged after OOM must succeed cleanly!
    monkeypatch.setattr(c_wr, "_ensure_hot_capacity", orig_ensure_hot)
    assert c_wr.write_ragged(k, v, [16, 16]) == 16
    c_wr.close()
    assert pool.allocated_phys_pages == 0

    # (2) write_ragged: tight sparse_pool OOM during _quantize_and_append_sealed -> sink_len stays 0!
    be_tight, pool_tight = _make_pool(4)
    c_wr_t = QuantizedKVCache(
        bits=8, group_size=64, bf16_window=True, n_sinks=4, n_hot=4, page_size=4, sparse_pool=pool_tight, sparse_capacity=32
    )
    with pytest.raises(MemoryError):
        c_wr_t.write_ragged(k, v, [16, 16])
    assert pool_tight.allocated_phys_pages == 0
    assert be_tight.live_vbuf_count(pool_tight._ctx) == 0
    assert c_wr_t._sparse is None
    assert (c_wr_t.sink_len, c_wr_t.n_sealed, c_wr_t.hot_len, c_wr_t.offset, c_wr_t.row_ends) == (0, 0, 0, 0, None)
    pool_tight.close()

    # (3) write(): _ensure_hot_capacity OOM & tight sparse_pool OOM -> 0 leaks, exact pre-call metadata!
    k1 = mx.ones((1, 2, 16, 64), dtype=mx.bfloat16)
    v1 = mx.ones((1, 2, 16, 64), dtype=mx.bfloat16)
    c_w = QuantizedKVCache(
        bits=8, group_size=64, bf16_window=True, n_sinks=4, n_hot=4, page_size=4, sparse_pool=pool, sparse_capacity=32
    )
    monkeypatch.setattr(c_w, "_ensure_hot_capacity", _boom_hot)
    with pytest.raises(MemoryError, match="injected hot OOM"):
        c_w.write(k1, v1)
    assert pool.allocated_phys_pages == 0
    assert be.live_vbuf_count(pool._ctx) == 0
    assert c_w._sparse is None
    assert (c_w.sink_len, c_w.n_sealed, c_w.hot_len, c_w.offset) == (0, 0, 0, 0)

    be_t2, pool_t2 = _make_pool(4)
    c_wt = QuantizedKVCache(
        bits=8, group_size=64, bf16_window=True, n_sinks=4, n_hot=4, page_size=4, sparse_pool=pool_t2, sparse_capacity=32
    )
    with pytest.raises(MemoryError):
        c_wt.write(k1, v1)
    assert pool_t2.allocated_phys_pages == 0
    assert be_t2.live_vbuf_count(pool_t2._ctx) == 0
    assert c_wt._sparse is None
    assert (c_wt.sink_len, c_wt.n_sealed, c_wt.hot_len, c_wt.offset) == (0, 0, 0, 0)
    pool_t2.close()
    pool.close()


def test_fs_d19k_part_a_append_ragged_store_packed_and_seal_deferred_ki_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`fs-d19k` Part A.3 & A.4: append_ragged, _store_packed KI, and seal_deferred_prefill nested KI."""
    be, pool = _make_pool(128)
    k2 = mx.ones((2, 2, 8, 64), dtype=mx.bfloat16)
    v2 = mx.ones((2, 2, 8, 64), dtype=mx.bfloat16)

    # (1) append_ragged bf16_window=True: row-1 _store_packed OOM -> 0 leaked pages & exact metadata
    c_ar_w = QuantizedKVCache(
        bits=8, group_size=64, bf16_window=True, n_sinks=4, n_hot=4, page_size=4, sparse_pool=pool, sparse_capacity=64
    )
    c_ar_w.write_ragged(k2, v2, [8, 8])
    assert c_ar_w._sparse is None and pool.allocated_phys_pages == 0
    orig_store = c_ar_w._store_packed

    def _boom_row1(start: int, values: Any, *, row: int | None = None, **kw: Any) -> Any:
        if row == 1:
            raise MemoryError("injected row-1 store OOM")
        return orig_store(start, values, row=row, **kw)

    monkeypatch.setattr(c_ar_w, "_store_packed", _boom_row1)
    with pytest.raises(MemoryError, match="injected row-1 store OOM"):
        c_ar_w.append_ragged(k2, v2)
    assert pool.allocated_phys_pages == 0
    assert be.live_vbuf_count(pool._ctx) == 0
    assert c_ar_w._sparse is None
    assert (c_ar_w.sink_len, c_ar_w.n_sealed, c_ar_w.offset, c_ar_w.row_ends) == (4, 0, 8, [8, 8])
    c_ar_w.close()

    # (2) append_ragged bf16_window=False with had_sparse=True crossing page boundary -> 0 leaked new pages
    c_ar_nw = QuantizedKVCache(
        bits=8, group_size=64, bf16_window=False, sparse_pool=pool, sparse_capacity=64
    )
    k_init = mx.ones((2, 2, 16, 64), dtype=mx.bfloat16)
    v_init = mx.ones((2, 2, 16, 64), dtype=mx.bfloat16)
    c_ar_nw.write_ragged(k_init, v_init, [16, 16])
    alloc_before = pool.allocated_phys_pages
    assert alloc_before > 0 and c_ar_nw._sparse is not None
    orig_store_nw = c_ar_nw._store_packed

    def _boom_row1_nw(start: int, values: Any, *, row: int | None = None, **kw: Any) -> Any:
        if row == 1:
            raise KeyboardInterrupt("injected row-1 KI")
        return orig_store_nw(start, values, row=row, **kw)

    monkeypatch.setattr(c_ar_nw, "_store_packed", _boom_row1_nw)
    k_step = mx.ones((2, 2, 32, 64), dtype=mx.bfloat16)
    v_step = mx.ones((2, 2, 32, 64), dtype=mx.bfloat16)
    with pytest.raises(KeyboardInterrupt, match="injected row-1 KI"):
        c_ar_nw.append_ragged(k_step, v_step)
    assert pool.allocated_phys_pages == alloc_before
    assert c_ar_nw.n_sealed == 16
    assert c_ar_nw.row_ends == [16, 16]
    assert c_ar_nw.offset == 16
    c_ar_nw.close()
    assert pool.allocated_phys_pages == 0

    # (3) _store_packed KeyboardInterrupt on fresh sparse cache closes _sparse (0 open vbufs)
    c_ki = QuantizedKVCache(
        bits=8, group_size=64, bf16_window=False, sparse_pool=pool, sparse_capacity=32
    )
    c_ki._ensure_capacity(1, 2, 4, 64, mx.bfloat16)
    assert c_ki._sparse is not None and be.live_vbuf_count(pool._ctx) > 0

    def _boom_sparse_write(*args: Any, **kwargs: Any) -> None:
        raise KeyboardInterrupt("injected sparse write KI")

    monkeypatch.setattr(c_ki._sparse, "write", _boom_sparse_write)
    kw, ks, kb = mx.quantize(mx.ones((1, 2, 4, 64), dtype=mx.bfloat16), group_size=64, bits=8)
    with pytest.raises(KeyboardInterrupt, match="injected sparse write KI"):
        c_ki._store_packed(0, (kw, ks, kb, kw, ks, kb))
    assert c_ki._sparse is None
    assert be.live_vbuf_count(pool._ctx) == 0
    assert pool.allocated_phys_pages == 0

    # (4) seal_deferred_prefill stripe-2 OOM + nested KeyboardInterrupt during hot-restore mx.eval
    c_def = QuantizedKVCache(
        bits=8, group_size=64, bf16_window=True, n_sinks=4, n_hot=8, page_size=8, sparse_pool=pool, sparse_capacity=64
    )
    # Seed 4 sinks + 8 hot (offset=12, n_sealed=0, hot_len=8)
    k_seed = mx.ones((1, 2, 12, 64), dtype=mx.bfloat16)
    v_seed = mx.ones((1, 2, 12, 64), dtype=mx.bfloat16)
    c_def.write(k_seed, v_seed)
    assert (c_def.sink_len, c_def.n_sealed, c_def.hot_len, c_def.offset) == (4, 0, 8, 12)
    c_def.begin_deferred_prefill(expected_total_tokens=28)
    c_def.write(mx.ones((1, 2, 16, 64), dtype=mx.bfloat16), mx.ones((1, 2, 16, 64), dtype=mx.bfloat16))

    write_calls = {"n": 0}
    orig_write = c_def.write

    def _boom_stripe2(k_in: mx.array, v_in: mx.array) -> int:
        write_calls["n"] += 1
        if write_calls["n"] == 2:
            raise MemoryError("stripe-2 OOM")
        return orig_write(k_in, v_in)

    orig_eval = mx.eval

    def _nested_ki_eval(*args: Any, **kwargs: Any) -> Any:
        if len(args) == 2 and args[0] is c_def.k_hot and args[1] is c_def.v_hot:
            raise KeyboardInterrupt("nested hot-restore KI")
        return orig_eval(*args, **kwargs)

    monkeypatch.setattr(c_def, "write", _boom_stripe2)
    monkeypatch.setattr(mx, "eval", _nested_ki_eval)
    with pytest.raises(KeyboardInterrupt, match="nested hot-restore KI"):
        c_def.seal_deferred_prefill(seal_stripe=8, eval_on_seal=False)
    assert (c_def.sink_len, c_def.n_sealed, c_def.hot_len, c_def.offset) == (4, 0, 8, 12)
    assert c_def._sparse is None
    assert pool.allocated_phys_pages == 0
    assert be.live_vbuf_count(pool._ctx) == 0
    assert not be.uaf_violations
    pool.close()


def test_fs_d19k_part_b_qsa_append_b1_oom_rollback_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`fs-d19k` Part B: BatchQSAKVCache.append_b1 OOM in indexer.pool / _indexer_32b rolls back cleanly."""
    # page_size_bytes=4096, n_kv=8, head_dim=256, bf16 (2 B/elem) => 4096 B/tok => 1 tok/page!
    # So pos=3 -> end=4 BOTH crosses a sparse page boundary AND triggers compress_ratio=4 pooling!
    be, pool = _make_pool(64, page_size_bytes=4096)
    attn = Qwen4SparseAttention(
        hidden_size=256, n_heads=8, n_kv_heads=8, head_dim=256, index_heads=2, index_head_dim=128, compress_ratio=4
    )
    c = BatchQSAKVCache(
        1,
        32,
        8,
        256,
        128,
        compress_ratio=4,
        dtype=mx.bfloat16,
        kv_mode="bf16",
        sparse_pool=pool,
        indexer_mode="rb2_112_32b",
    )
    k1 = mx.ones((1, 1, 8, 256), dtype=mx.bfloat16)
    v1 = mx.ones((1, 1, 8, 256), dtype=mx.bfloat16)
    ik1 = mx.ones((1, 1, 128), dtype=mx.bfloat16)
    for _ in range(3):
        c.append_b1(k1, v1, ik1, attn.indexer)
    alloc_before_tok3 = pool.allocated_phys_pages
    assert c.offsets[0] == 3 and c._hot_sealed_end[0] == 3

    # (1) OOM in indexer.pool at pos=3, end=4 (crossing page boundary!) -> 0 leaked page & _hot_sealed_end == 3!
    orig_pool_fn = attn.indexer.pool
    monkeypatch.setattr(
        attn.indexer,
        "pool",
        lambda *a, **kw: (_ for _ in ()).throw(MemoryError("indexer pool OOM")),
    )
    with pytest.raises(MemoryError, match="indexer pool OOM"):
        c.append_b1(k1, v1, ik1, attn.indexer)
    assert c.offsets[0] == 3
    assert c._hot_sealed_end[0] == 3
    assert c._hot_sealed_end[0] <= c.offsets[0]
    assert pool.allocated_phys_pages == alloc_before_tok3
    assert not be.uaf_violations

    # (2) OOM in _indexer_32b.append_blocks at pos=3, end=4 -> 0 leaked page & _hot_sealed_end == 3!
    monkeypatch.setattr(attn.indexer, "pool", orig_pool_fn)
    assert c._indexer_32b is not None
    monkeypatch.setattr(
        c._indexer_32b,
        "append_blocks",
        lambda *a, **kw: (_ for _ in ()).throw(MemoryError("idx32 append OOM")),
    )
    with pytest.raises(MemoryError, match="idx32 append OOM"):
        c.append_b1(k1, v1, ik1, attn.indexer)
    assert c.offsets[0] == 3
    assert c._hot_sealed_end[0] == 3
    assert pool.allocated_phys_pages == alloc_before_tok3
    assert not be.uaf_violations
    c.close()
    pool.close()


def test_fs_d19k_part_b_qsa_append_b1_ring_wrap_oom_rollback_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`fs-d19k` BLOCKER 1: `append_b1` restores `k_hot_bf16`, `v_hot_bf16`, & `index_keys` on ring-wrap OOM/KI."""
    # Geometry: page_size_bytes=4096, n_kv=4, hd=64, q4_quarot -> words 128 B/tok -> 32 toks/page.
    # Use n_sinks=0, n_hot=4, compress_ratio=4, index_tail_ring=8 to test BOTH:
    #   (A) Non-flush full hot-ring wrap OOM in indexer.pool (`pos=7 -> end=8`, `h_col=3`)
    #   (B) `defer_quant=True` flush + hot-ring wrap + `index_tail_ring` wrap + sparse page crossing OOM (`pos=35 -> end=36`)
    be, pool = _make_pool(64, page_size_bytes=4096)
    attn = Qwen4SparseAttention(
        hidden_size=256, n_heads=4, n_kv_heads=4, head_dim=64, index_heads=2, index_head_dim=32, compress_ratio=4
    )
    rng = np.random.default_rng(20261219)

    def _tok(val: float) -> tuple[mx.array, mx.array, mx.array]:
        k = mx.full((1, 1, 4, 64), val, dtype=mx.bfloat16)
        v = mx.full((1, 1, 4, 64), val + 0.5, dtype=mx.bfloat16)
        ik = mx.full((1, 1, 32), val + 1.0, dtype=mx.bfloat16)
        return k, v, ik

    # --- (A) Non-flush full hot-ring wrap OOM (`pos=7, end=8`, `orig_hot_valid_start=3, pos-3=4>=n_hot`) ---
    c_nf = BatchQSAKVCache(
        1,
        64,
        4,
        64,
        32,
        compress_ratio=4,
        dtype=mx.bfloat16,
        kv_mode="q4_quarot",
        group_size=64,
        bf16_window=True,
        n_sinks=2,
        n_hot=4,
        index_tail_ring=8,
        sparse_pool=pool,
    )
    k4 = mx.array((rng.standard_normal((1, 4, 4, 64)) * 0.5).astype(np.float32), dtype=mx.bfloat16)
    v4 = mx.array((rng.standard_normal((1, 4, 4, 64)) * 0.5).astype(np.float32), dtype=mx.bfloat16)
    ik4 = mx.array((rng.standard_normal((1, 4, 32)) * 0.5).astype(np.float32), dtype=mx.bfloat16)
    c_nf.append(k4, v4, ik4, position_ids=mx.arange(4, dtype=mx.int32)[None], indexer=attn.indexer)
    for step_v in (2.0, 3.0, 4.0):
        c_nf.append_b1(*_tok(step_v), attn.indexer)
    assert c_nf.offsets[0] == 7 and c_nf._hot_sealed_end[0] == 4
    assert c_nf._hot_valid_start[0] == 3 and c_nf._hot_valid_end[0] == 7
    assert c_nf.k_hot_bf16 is not None and c_nf.v_hot_bf16 is not None
    mx.eval(c_nf.k_hot_bf16, c_nf.v_hot_bf16, c_nf.index_keys)  # guard: allow-eval
    kh_before_nf = np.array(c_nf.k_hot_bf16.astype(mx.float32))  # guard: allow-fp32
    vh_before_nf = np.array(c_nf.v_hot_bf16.astype(mx.float32))  # guard: allow-fp32
    ik_before_nf = np.array(c_nf.index_keys.astype(mx.float32))  # guard: allow-fp32
    alloc_before_nf = pool.allocated_phys_pages

    orig_pool_fn = attn.indexer.pool
    monkeypatch.setattr(
        attn.indexer, "pool", lambda *a, **kw: (_ for _ in ()).throw(MemoryError("ring-wrap pool OOM"))
    )
    with pytest.raises(MemoryError, match="ring-wrap pool OOM"):
        c_nf.append_b1(*_tok(99.0), attn.indexer)
    mx.eval(c_nf.k_hot_bf16, c_nf.v_hot_bf16, c_nf.index_keys)  # guard: allow-eval
    assert float(np.max(np.abs(np.array(c_nf.k_hot_bf16.astype(mx.float32)) - kh_before_nf))) == 0.0  # guard: allow-fp32
    assert float(np.max(np.abs(np.array(c_nf.v_hot_bf16.astype(mx.float32)) - vh_before_nf))) == 0.0  # guard: allow-fp32
    # Live index_keys [0..7) stay exact (slot 7 is beyond offsets[0]=7 and unwrapped at pos=7 < ring=8).
    assert float(np.max(np.abs(np.array(c_nf.index_keys[0, :7].astype(mx.float32)) - ik_before_nf[0, :7]))) == 0.0  # guard: allow-fp32
    assert (c_nf.offsets[0], c_nf._hot_sealed_end[0], c_nf._hot_valid_start[0], c_nf._hot_valid_end[0]) == (7, 4, 3, 7)
    assert pool.allocated_phys_pages == alloc_before_nf
    assert not be.uaf_violations
    c_nf.close()

    # --- (B) `defer_quant=True` flush + hot-ring wrap + `index_tail_ring` wrap + sparse page crossing OOM ---
    monkeypatch.setattr(attn.indexer, "pool", orig_pool_fn)
    c_fl = BatchQSAKVCache(
        1,
        64,
        4,
        64,
        32,
        compress_ratio=4,
        dtype=mx.bfloat16,
        kv_mode="q4_quarot",
        group_size=64,
        bf16_window=True,
        n_sinks=0,
        n_hot=4,
        index_tail_ring=8,
        sparse_pool=pool,
    )
    # Prefill 31 tokens (`0..30`, sealed=31, on words page 0), then 4 deferred append_b1 (`31, 32, 33, 34` -> offsets=35).
    # At pos=35 (end=36):
    # - defer_quant flush seals [31..35) -> crosses words page boundary to page 1 (+2 sparse pages)!
    # - hot ring wraps at h_col = 35 % 4 = 3 (overwriting live hot token 31)!
    # - index_tail_ring wraps at rpos = 35 % 8 = 3 (`35 - 8 = 27 >= tail_floor=27`, overwriting live token 27)!
    # - end=36 % 4 == 0 triggers `indexer.pool` -> inject MemoryError!
    k31 = mx.array((rng.standard_normal((1, 31, 4, 64)) * 0.5).astype(np.float32), dtype=mx.bfloat16)
    v31 = mx.array((rng.standard_normal((1, 31, 4, 64)) * 0.5).astype(np.float32), dtype=mx.bfloat16)
    ik31 = mx.array((rng.standard_normal((1, 31, 32)) * 0.5).astype(np.float32), dtype=mx.bfloat16)
    c_fl.append(k31, v31, ik31, position_ids=mx.arange(31, dtype=mx.int32)[None], indexer=attn.indexer)
    for step_v in (5.0, 6.0, 7.0, 8.0):
        c_fl.append_b1(*_tok(step_v), attn.indexer)
    assert (c_fl.offsets[0], c_fl._hot_sealed_end[0], c_fl._hot_valid_start[0], c_fl._hot_valid_end[0]) == (35, 31, 31, 35)
    assert c_fl._tail_floor[0] == 27
    assert c_fl.k_hot_bf16 is not None and c_fl.v_hot_bf16 is not None
    mx.eval(c_fl.k_hot_bf16, c_fl.v_hot_bf16, c_fl.index_keys)  # guard: allow-eval
    kh_before_fl = np.array(c_fl.k_hot_bf16.astype(mx.float32))  # guard: allow-fp32
    vh_before_fl = np.array(c_fl.v_hot_bf16.astype(mx.float32))  # guard: allow-fp32
    ik_before_fl = np.array(c_fl.index_keys.astype(mx.float32))  # guard: allow-fp32
    alloc_before_fl = pool.allocated_phys_pages

    monkeypatch.setattr(
        attn.indexer, "pool", lambda *a, **kw: (_ for _ in ()).throw(MemoryError("flush+ring pool OOM"))
    )
    with pytest.raises(MemoryError, match="flush\\+ring pool OOM"):
        c_fl.append_b1(*_tok(123.0), attn.indexer)
    mx.eval(c_fl.k_hot_bf16, c_fl.v_hot_bf16, c_fl.index_keys)  # guard: allow-eval
    assert float(np.max(np.abs(np.array(c_fl.k_hot_bf16.astype(mx.float32)) - kh_before_fl))) == 0.0  # guard: allow-fp32
    assert float(np.max(np.abs(np.array(c_fl.v_hot_bf16.astype(mx.float32)) - vh_before_fl))) == 0.0  # guard: allow-fp32
    assert float(np.max(np.abs(np.array(c_fl.index_keys.astype(mx.float32)) - ik_before_fl))) == 0.0  # guard: allow-fp32
    assert (c_fl.offsets[0], c_fl._hot_sealed_end[0], c_fl._hot_valid_start[0], c_fl._hot_valid_end[0]) == (35, 31, 31, 35)
    assert c_fl._tail_floor[0] == 27
    assert pool.allocated_phys_pages == alloc_before_fl
    assert not be.uaf_violations
    c_fl.close()
    pool.close()


# ===========================================================================
# 3. `fs-k9n5` Part A & Part B
# ===========================================================================


def _close_q4_cache(q4c: Qwen4Cache) -> None:
    for ly in q4c.layers:
        close_fn = getattr(ly, "close", None)
        if callable(close_fn):
            close_fn()


def _make_qwen4_qsa_cache(
    *,
    n_layers: int,
    b_slots: int,
    cap: int,
    pool: SparseKvPagePool,
    n_kv_heads: int = 2,
    head_dim: int = 64,
    kv_mode: str = "bf16",
    bf16_window: bool = False,
    n_sinks: int = 4,
    n_hot: int = 4,
) -> tuple[Qwen4Cache, Qwen4SparseAttention]:
    attn = Qwen4SparseAttention(
        hidden_size=256,
        n_heads=max(4, n_kv_heads),
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        index_heads=2,
        index_head_dim=32,
        compress_ratio=4,
    )
    pos_buf = SharedPositionsBuffer(b_slots, cap)
    layers: list[Any] = []
    for li in range(n_layers):
        ly = BatchQSAKVCache(
            b_slots,
            cap,
            n_kv_heads,
            head_dim,
            32,
            compress_ratio=4,
            dtype=mx.bfloat16,
            kv_mode=kv_mode,
            group_size=64,
            bf16_window=bf16_window,
            n_sinks=n_sinks,
            n_hot=n_hot,
            sparse_pool=pool,
            shared_positions=pos_buf,
        )
        ly._owns_positions = li == 0
        layers.append(ly)
    return Qwen4Cache(layers=layers, ple_states={}), attn


def test_fs_k9n5_part_a_shared_prefix_rollback_cap24_and_cap64_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`fs-k9n5` Part A.1: _shared_prefix rollback at cap=24 & cap=64 preserves exact local offsets & +0 pages."""
    for cap in (24, 64):
        be, pool = _make_pool(256, page_size_bytes=4096)
        q4c, attn = _make_qwen4_qsa_cache(n_layers=2, b_slots=2, cap=cap, pool=pool)
        l_sys, l_loc, l_new = 16, 12, 8

        # Build shared prefix snapshot (16 tokens) and attach
        pfx_src = BatchQSAKVCache(1, 32, 2, 64, 32, compress_ratio=4, dtype=mx.bfloat16)
        pfx_src.append(
            mx.ones((1, l_sys, 2, 64), dtype=mx.bfloat16),
            mx.ones((1, l_sys, 2, 64), dtype=mx.bfloat16),
            mx.ones((1, l_sys, 32), dtype=mx.bfloat16),
            position_ids=mx.arange(l_sys, dtype=mx.int32)[None],
            indexer=attn.indexer,
        )
        pfx_snap = pfx_src.snapshot_slot(0, materialize=True)
        q4c.attach_shared_prefix({"qsa": {0: pfx_snap, 1: pfx_snap}}, restore_gdn_ple=False)

        # Populate 12 local tokens on slot 0 in both layers
        for ly in q4c.layers:
            assert isinstance(ly, BatchQSAKVCache)
            ly.append(
                mx.full((1, l_loc, 2, 64), 2.0, dtype=mx.bfloat16),
                mx.full((1, l_loc, 2, 64), 2.0, dtype=mx.bfloat16),
                mx.ones((1, l_loc, 32), dtype=mx.bfloat16),
                position_ids=mx.arange(l_sys, l_sys + l_loc, dtype=mx.int32)[None],
                indexer=attn.indexer,
                slot_ids=(0,),
            )

        # Target snapshot (8 local tokens)
        new_src = BatchQSAKVCache(1, 32, 2, 64, 32, compress_ratio=4, dtype=mx.bfloat16)
        new_src.append(
            mx.full((1, l_new, 2, 64), 5.0, dtype=mx.bfloat16),
            mx.full((1, l_new, 2, 64), 5.0, dtype=mx.bfloat16),
            mx.ones((1, l_new, 32), dtype=mx.bfloat16),
            position_ids=mx.arange(l_sys, l_sys + l_new, dtype=mx.int32)[None],
            indexer=attn.indexer,
        )
        new_snap = new_src.snapshot_slot(0, materialize=True)

        alloc_before = pool.allocated_phys_pages
        l1 = q4c.layers[1]
        assert isinstance(l1, BatchQSAKVCache)
        monkeypatch.setattr(
            l1, "restore_slot", lambda *a, **kw: (_ for _ in ()).throw(MemoryError("L1 restore fault"))
        )
        with pytest.raises(MemoryError, match="L1 restore fault"):
            q4c.restore_slot(0, {"qsa": {0: new_snap, 1: new_snap}})

        offsets_after = [ly.offsets[0] for ly in q4c.layers if isinstance(ly, BatchQSAKVCache)]
        shared_after = [ly.shared_prefix_len for ly in q4c.layers if isinstance(ly, BatchQSAKVCache)]
        assert offsets_after == [l_loc, l_loc], f"cap={cap} offsets={offsets_after}"
        assert shared_after == [l_sys, l_sys]
        assert pool.allocated_phys_pages == alloc_before
        assert not be.uaf_violations
        _close_q4_cache(q4c)
        pool.close()


def test_fs_k9n5_part_a_empty_snapshot_aliasing_and_tight_pool_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`fs-k9n5` Part A.2: empty-snapshot (n=0) rollback preserves zero-copy aliasing & tight free=0 data."""
    # page_size_bytes=4096, n_kv=2, hd=64, bf16 (256 B/tok) => toks_per_page=16 (1 page pair = 2 phys pages/layer).
    # (1) Spacious pool: L0 aliased with slot 1 (empty n=0 target), L1 private (faults) ->
    # L0 stays aliased with slot 1 with 0 CoW copies and 0 leaked pages!
    be_sp, pool_sp = _make_pool(64, page_size_bytes=4096)
    q4_sp, attn = _make_qwen4_qsa_cache(n_layers=2, b_slots=2, cap=64, pool=pool_sp)
    k16 = mx.ones((1, 16, 2, 64), dtype=mx.bfloat16)
    v16 = mx.ones((1, 16, 2, 64), dtype=mx.bfloat16)
    ik16 = mx.ones((1, 16, 32), dtype=mx.bfloat16)
    l0_sp = q4_sp.layers[0]
    l1_sp = q4_sp.layers[1]
    assert isinstance(l0_sp, BatchQSAKVCache) and isinstance(l1_sp, BatchQSAKVCache)
    l0_sp.append(k16, v16, ik16, position_ids=mx.arange(16, dtype=mx.int32)[None], indexer=attn.indexer, slot_ids=(1,))
    assert l0_sp._sparse is not None
    l0_sp._sparse.planes[0].alias_prefix_from_slot(1, 0, 16)
    l0_sp.offsets[0] = 16
    l0_sp._hot_sealed_end[0] = 16
    l0_sp._pos_buf.data[0, :16] = mx.arange(16, dtype=mx.int32)
    l0_sp._pos_buf.slot_valid_end[0] = 16
    # Populate L1 slot 0 privately so L1's hoisted map doesn't trigger unrelated CoW on L1.
    l1_sp.append(k16, v16, ik16, position_ids=mx.arange(16, dtype=mx.int32)[None], indexer=attn.indexer, slot_ids=(0,))

    empty_src = BatchQSAKVCache(1, 32, 2, 64, 32, compress_ratio=4, dtype=mx.bfloat16)
    empty_snap = empty_src.snapshot_slot(0, materialize=True)
    snap16_src = BatchQSAKVCache(1, 32, 2, 64, 32, compress_ratio=4, dtype=mx.bfloat16)
    snap16_src.append(k16, v16, ik16, position_ids=mx.arange(16, dtype=mx.int32)[None], indexer=attn.indexer)
    snap16 = snap16_src.snapshot_slot(0, materialize=True)

    p0_before = list(l0_sp._sparse.planes[0]._slot_k_pages[0][:1])
    alloc_before = pool_sp.allocated_phys_pages
    cow_before = pool_sp.cow_copies_total

    monkeypatch.setattr(
        l1_sp, "restore_slot", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("L1 fault"))
    )
    with pytest.raises(RuntimeError, match="L1 fault"):
        q4_sp.restore_slot(0, {"qsa": {0: empty_snap, 1: snap16}})
    assert list(l0_sp._sparse.planes[0]._slot_k_pages[0][:1]) == p0_before
    assert list(l0_sp._sparse.planes[0]._slot_k_pages[0][:1]) == list(
        l0_sp._sparse.planes[0]._slot_k_pages[1][:1]
    )
    assert pool_sp.allocated_phys_pages == alloc_before
    assert pool_sp.cow_copies_total == cow_before
    assert l0_sp.offsets[0] == 16
    _close_q4_cache(q4_sp)
    pool_sp.close()

    # (2) Tight pool (free_before == 0): 3 layers x 2 pages = 6 pages max!
    # L0 empty (n=0), L1 n=16, L2 n=32 (OOM!) -> offsets stay [16, 16, 16] and L0 pages stay intact!
    be_ti, pool_ti = _make_pool(6, page_size_bytes=4096)
    q4_ti, attn_ti = _make_qwen4_qsa_cache(n_layers=3, b_slots=2, cap=64, pool=pool_ti)
    for ly in q4_ti.layers:
        assert isinstance(ly, BatchQSAKVCache)
        ly.append(k16, v16, ik16, position_ids=mx.arange(16, dtype=mx.int32)[None], indexer=attn_ti.indexer, slot_ids=(1,))
        assert ly._sparse is not None
        ly._sparse.planes[0].alias_prefix_from_slot(1, 0, 16)
        ly.offsets[0] = 16
        ly._hot_sealed_end[0] = 16
        ly._pos_buf.data[0, :16] = mx.arange(16, dtype=mx.int32)
        ly._pos_buf.slot_valid_end[0] = 16
    assert pool_ti.free_phys_pages == 0

    snap32_src = BatchQSAKVCache(1, 64, 2, 64, 32, compress_ratio=4, dtype=mx.bfloat16)
    snap32_src.append(
        mx.ones((1, 32, 2, 64), dtype=mx.bfloat16),
        mx.ones((1, 32, 2, 64), dtype=mx.bfloat16),
        mx.ones((1, 32, 32), dtype=mx.bfloat16),
        position_ids=mx.arange(32, dtype=mx.int32)[None],
        indexer=attn_ti.indexer,
    )
    snap32 = snap32_src.snapshot_slot(0, materialize=True)
    l0_ti = q4_ti.layers[0]
    assert isinstance(l0_ti, BatchQSAKVCache) and l0_ti._sparse is not None
    l0_pages_before = list(l0_ti._sparse.planes[0]._slot_k_pages[0][:2])

    with pytest.raises(MemoryError):
        q4_ti.restore_slot(0, {"qsa": {0: empty_snap, 1: snap16, 2: snap32}})
    assert [ly.offsets[0] for ly in q4_ti.layers if isinstance(ly, BatchQSAKVCache)] == [16, 16, 16]
    assert list(l0_ti._sparse.planes[0]._slot_k_pages[0][:2]) == l0_pages_before
    assert pool_ti.free_phys_pages == 0
    assert not be_ti.uaf_violations
    _close_q4_cache(q4_ti)
    pool_ti.close()


def test_fs_k9n5_part_a_q4_quarot_hot_flush_oom_and_pos_restore_gen_sync_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`fs-k9n5` Part A.3 & A.4: q4_quarot hot-flush OOM zero-leak & _pos_restore_gen non-owner sync."""
    # (1) q4_quarot bf16_window=True: 32 sealed + 2 append_b1 unsealed tokens crossing to page 1.
    # Plane geometry with page_size_bytes=4096, n_kv=4, hd=64, q4_quarot:
    # words=uint32 (4B * 4 * 8 = 128B/tok -> 32 toks/page), scales/biases=bf16 (2B * 4 * 1 = 8B/tok -> 512 toks/page).
    # Each layer starts with 3 planes x 2 (K+V) = 6 phys pages -> 2 layers = 12 phys pages.
    # Budget = 14 pages -> free_pages = 2 -> L0 hot-flush maps page 1 words (2 pages), L1 OOMs!
    be_q4, pool_q4 = _make_pool(14, page_size_bytes=4096)
    q4_cache, attn = _make_qwen4_qsa_cache(
        n_layers=2,
        b_slots=1,
        cap=64,
        pool=pool_q4,
        n_kv_heads=4,
        head_dim=64,
        kv_mode="q4_quarot",
        bf16_window=True,
        n_sinks=4,
        n_hot=8,
    )
    k32 = mx.ones((1, 32, 4, 64), dtype=mx.bfloat16)
    v32 = mx.ones((1, 32, 4, 64), dtype=mx.bfloat16)
    ik32 = mx.ones((1, 32, 32), dtype=mx.bfloat16)
    k1 = mx.ones((1, 1, 4, 64), dtype=mx.bfloat16)
    v1 = mx.ones((1, 1, 4, 64), dtype=mx.bfloat16)
    ik1 = mx.ones((1, 1, 32), dtype=mx.bfloat16)
    for ly in q4_cache.layers:
        assert isinstance(ly, BatchQSAKVCache)
        ly.append(k32, v32, ik32, position_ids=mx.arange(32, dtype=mx.int32)[None], indexer=attn.indexer)
        ly.append_b1(k1, v1, ik1, attn.indexer)
        ly.append_b1(k1, v1, ik1, attn.indexer)
        assert ly.offsets[0] == 34 and ly._hot_sealed_end[0] == 32
    alloc_before = pool_q4.allocated_phys_pages
    assert alloc_before == 12 and pool_q4.free_phys_pages == 2

    target_src = BatchQSAKVCache(
        1,
        32,
        4,
        64,
        32,
        compress_ratio=4,
        dtype=mx.bfloat16,
        kv_mode="q4_quarot",
        group_size=64,
        bf16_window=True,
        n_sinks=4,
        n_hot=8,
    )
    target_src.append(
        mx.ones((1, 8, 4, 64), dtype=mx.bfloat16),
        mx.ones((1, 8, 4, 64), dtype=mx.bfloat16),
        mx.ones((1, 8, 32), dtype=mx.bfloat16),
        position_ids=mx.arange(8, dtype=mx.int32)[None],
        indexer=attn.indexer,
    )
    target_snap = target_src.snapshot_slot(0, materialize=True)

    with pytest.raises(MemoryError):
        q4_cache.restore_slot(0, {"qsa": {0: target_snap, 1: target_snap}})
    assert pool_q4.allocated_phys_pages == alloc_before
    assert [ly._hot_sealed_end[0] for ly in q4_cache.layers if isinstance(ly, BatchQSAKVCache)] == [32, 32]
    assert [ly.offsets[0] for ly in q4_cache.layers if isinstance(ly, BatchQSAKVCache)] == [34, 34]
    assert not be_q4.uaf_violations
    _close_q4_cache(q4_cache)
    pool_q4.close()

    # (2) SharedPositionsBuffer._pos_restore_gen sync across non-owner layers after rollback
    be_p, pool_p = _make_pool(64, page_size_bytes=4096)
    q4_p, attn_p = _make_qwen4_qsa_cache(n_layers=2, b_slots=1, cap=32, pool=pool_p)
    l0 = q4_p.layers[0]
    l1 = q4_p.layers[1]
    assert isinstance(l0, BatchQSAKVCache) and isinstance(l1, BatchQSAKVCache)
    k8 = mx.ones((1, 8, 2, 64), dtype=mx.bfloat16)
    v8 = mx.ones((1, 8, 2, 64), dtype=mx.bfloat16)
    ik8 = mx.ones((1, 8, 32), dtype=mx.bfloat16)
    for ly in (l0, l1):
        ly.append(k8, v8, ik8, position_ids=mx.arange(8, dtype=mx.int32)[None], indexer=attn_p.indexer)

    src_100 = BatchQSAKVCache(1, 32, 2, 64, 32, compress_ratio=4, dtype=mx.bfloat16)
    src_100.append(k8, v8, ik8, position_ids=mx.arange(100, 108, dtype=mx.int32)[None], indexer=attn_p.indexer)
    snap_100 = src_100.snapshot_slot(0, materialize=True)

    src_200 = BatchQSAKVCache(1, 32, 2, 64, 32, compress_ratio=4, dtype=mx.bfloat16)
    src_200.append(k8, v8, ik8, position_ids=mx.arange(200, 208, dtype=mx.int32)[None], indexer=attn_p.indexer)
    snap_200 = src_200.snapshot_slot(0, materialize=True)

    orig_l1_restore = l1.restore_slot
    monkeypatch.setattr(l1, "restore_slot", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("L1 boom")))
    with pytest.raises(RuntimeError, match="L1 boom"):
        q4_p.restore_slot(0, {"qsa": {0: snap_100, 1: snap_100}})
    assert l0._pos_restore_gen[0] == l0._pos_buf.slot_restore_gen[0]
    assert l1._pos_restore_gen[0] == l1._pos_buf.slot_restore_gen[0]

    # Standalone non-owner l1.restore_slot on same span (0, 8) MUST write [200..207] (0 silent skip!)
    monkeypatch.setattr(l1, "restore_slot", orig_l1_restore)
    l1.restore_slot(0, snap_200, indexer=attn_p.indexer)
    got_pos = np.array(l1._pos_buf.data[0, :8]).tolist()
    assert got_pos == list(range(200, 208))
    _close_q4_cache(q4_p)
    pool_p.close()


def test_fs_k9n5_part_b_qwen3_rolling_restore_hoist_and_oom_rollback_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`fs-k9n5` Part B: Qwen3 RollingHybridCache.restore_slot_from_hybrid_cache 1-fence hoist & atomic rollback."""
    fake_cfg = SimpleNamespace(linear_key_head_dim=16, hidden_size=64)
    gdn_layer = SimpleNamespace(
        is_linear=True,
        linear_attn=SimpleNamespace(conv_k=4, conv_dim=32, num_v_heads=2, head_v_dim=16, head_k_dim=16),
    )
    attn_layer = SimpleNamespace(
        is_linear=False,
        self_attn=SimpleNamespace(num_kv_heads=2, head_dim=64),
    )
    fake_model = SimpleNamespace(cfg=fake_cfg, layers=[gdn_layer, attn_layer, attn_layer])

    # (1) Happy path: 1 GDN + 2 sparse RollingKVCache -> 1 wave-hoisted commit_map_fence!
    be, pool = _make_pool(64, page_size_bytes=4096)
    rc = RollingHybridCache(fake_model, b_slots=2, cap=64, gdn_state_mode="fp32", sparse_pool=pool)

    src_gdn = DeltaSlotCache()
    src_gdn.conv_state = mx.full((1, 3, 32), 2.0, dtype=mx.bfloat16)
    src_gdn.rec_state = mx.full((1, 2, 16, 16), 3.0, dtype=mx.float32)  # guard: allow-fp32
    src_kv1 = GrowingKVCache(step=32, kv_i8="bf16")
    src_kv1._write_bf16(mx.ones((1, 2, 16, 64), dtype=mx.bfloat16), mx.ones((1, 2, 16, 64), dtype=mx.bfloat16))
    src_kv2 = GrowingKVCache(step=32, kv_i8="bf16")
    src_kv2._write_bf16(mx.ones((1, 2, 16, 64), dtype=mx.bfloat16), mx.ones((1, 2, 16, 64), dtype=mx.bfloat16))

    fences_before = be.commit_map_fences
    restored = rc.restore_slot_from_hybrid_cache(1, [src_gdn, src_kv1, src_kv2])
    assert restored == 16
    assert be.commit_map_fences - fences_before == 1  # single wave-hoisted fence across both KV layers!
    assert rc.slot_pos[1] == 16 and rc.slot_valid_len[1] == 16
    rc.close()
    pool.close()

    # (2) Layer-2 OOM during mapping (pool only has 2 pages -> KV1 maps 2, KV2 OOMs!):
    # 0 GDN mutation, 0 leaked KV pages, exact pre-call slot_pos/mappings!
    be_oom, pool_oom = _make_pool(2, page_size_bytes=4096)
    rc_oom = RollingHybridCache(fake_model, b_slots=2, cap=64, gdn_state_mode="fp32", sparse_pool=pool_oom)
    with pytest.raises(MemoryError):
        rc_oom.restore_slot_from_hybrid_cache(1, [src_gdn, src_kv1, src_kv2])
    gdn_dst = rc_oom.layer_caches[0]
    kv1_dst = rc_oom.layer_caches[1]
    kv2_dst = rc_oom.layer_caches[2]
    mx.eval(gdn_dst.conv_state)  # guard: allow-eval
    assert float(mx.sum(mx.abs(gdn_dst.conv_state[1])).item()) == 0.0
    assert pool_oom.allocated_phys_pages == 0
    assert kv1_dst._sparse_slot is not None and sum(kv1_dst._sparse_slot.slot_mapped_pages(1)) == 0
    assert kv2_dst._sparse_slot is not None and sum(kv2_dst._sparse_slot.slot_mapped_pages(1)) == 0
    assert rc_oom.slot_pos[1] == 0 and rc_oom.slot_valid_len[1] == 0
    assert not be_oom.uaf_violations
    rc_oom.close()
    pool_oom.close()

    # (3) Fault injected during KV2 scatter_prefill AFTER KV1 scattered -> full atomic rollback!
    be_sc, pool_sc = _make_pool(64, page_size_bytes=4096)
    rc_sc = RollingHybridCache(fake_model, b_slots=2, cap=64, gdn_state_mode="fp32", sparse_pool=pool_sc)
    monkeypatch.setattr(
        rc_sc.layer_caches[2],
        "scatter_prefill",
        lambda *a, **kw: (_ for _ in ()).throw(MemoryError("KV2 scatter OOM")),
    )
    with pytest.raises(MemoryError, match="KV2 scatter OOM"):
        rc_sc.restore_slot_from_hybrid_cache(1, [src_gdn, src_kv1, src_kv2])
    assert float(mx.sum(mx.abs(rc_sc.layer_caches[0].conv_state[1])).item()) == 0.0
    assert pool_sc.allocated_phys_pages == 0
    assert rc_sc.slot_pos[1] == 0 and rc_sc.slot_valid_len[1] == 0
    rc_sc.close()
    pool_sc.close()

    # (4) NIT 7: Pre-populated non-empty slot 1 on sparse `int8_ef4` RollingHybridCache ->
    # Layers [KV0, KV1, GDN2(int8_ef4), GDN3(int8_ef4)] (layer_idx >= 2 uses genuine block-32 int8_ef4!):
    # (a) KV1 scatter OOM rolls back `prev_sparse_private_kv` (exact K=7.0, V=9.0 on KV0) AND preserves `int8_ef4` GDN2!
    # (b) Fault in GDN3 AFTER KV0, KV1, and GDN2 wrote rolls back BOTH `prev_sparse_private_kv` AND `int8_ef4` GDN2!
    fake_cfg_32 = SimpleNamespace(linear_key_head_dim=32, hidden_size=64)
    gdn_layer_32 = SimpleNamespace(
        is_linear=True,
        linear_attn=SimpleNamespace(conv_k=4, conv_dim=32, num_v_heads=2, head_v_dim=32, head_k_dim=32),
    )
    fake_model_g2 = SimpleNamespace(cfg=fake_cfg_32, layers=[attn_layer, attn_layer, gdn_layer_32, gdn_layer_32])
    be_pre, pool_pre = _make_pool(64, page_size_bytes=4096)
    rc_pre = RollingHybridCache(fake_model_g2, b_slots=2, cap=64, gdn_state_mode="int8_ef4", sparse_pool=pool_pre)
    init_gdn = DeltaSlotCache()
    init_gdn.conv_state = mx.full((1, 3, 32), 4.0, dtype=mx.bfloat16)
    init_gdn.rec_state = mx.full((1, 2, 32, 32), 6.0, dtype=mx.float32)  # guard: allow-fp32
    init_kv1 = GrowingKVCache(step=32, kv_i8="bf16")
    init_kv1._write_bf16(mx.full((1, 2, 16, 64), 7.0, dtype=mx.bfloat16), mx.full((1, 2, 16, 64), 9.0, dtype=mx.bfloat16))
    init_kv2 = GrowingKVCache(step=32, kv_i8="bf16")
    init_kv2._write_bf16(mx.full((1, 2, 16, 64), 7.0, dtype=mx.bfloat16), mx.full((1, 2, 16, 64), 9.0, dtype=mx.bfloat16))
    assert rc_pre.restore_slot_from_hybrid_cache(1, [init_kv1, init_kv2, init_gdn, init_gdn]) == 16

    kv1_pre = rc_pre.layer_caches[0]
    gdn_pre = rc_pre.layer_caches[2]
    assert gdn_pre.state_mode == "int8_ef4"
    blk_before = gdn_pre._blk32_pools()
    mx.eval(gdn_pre.conv_state, *blk_before, kv1_pre.k_buf, kv1_pre.v_buf)  # guard: allow-eval
    conv_before = np.array(gdn_pre.conv_state[1].astype(mx.float32))  # guard: allow-fp32
    def _to_np_bits(arr: mx.array) -> np.ndarray:
        return np.array(arr.view(mx.uint16) if arr.dtype == mx.bfloat16 else arr)

    blk_before_np = [_to_np_bits(p[1]) for p in blk_before]
    alloc_before_pre = pool_pre.allocated_phys_pages
    assert alloc_before_pre == 4  # 2 KV layers x 2 phys pages

    new_gdn = DeltaSlotCache()
    new_gdn.conv_state = mx.full((1, 3, 32), 11.0, dtype=mx.bfloat16)
    new_gdn.rec_state = mx.full((1, 2, 32, 32), 13.0, dtype=mx.float32)  # guard: allow-fp32
    new_kv1 = GrowingKVCache(step=32, kv_i8="bf16")
    new_kv1._write_bf16(mx.full((1, 2, 16, 64), 2.0, dtype=mx.bfloat16), mx.full((1, 2, 16, 64), 3.0, dtype=mx.bfloat16))
    new_kv2 = GrowingKVCache(step=32, kv_i8="bf16")
    new_kv2._write_bf16(mx.full((1, 2, 16, 64), 2.0, dtype=mx.bfloat16), mx.full((1, 2, 16, 64), 3.0, dtype=mx.bfloat16))

    # (4a) Fault on KV1 scatter_prefill after KV0 overwrote slot 1 -> rolls back KV0 private sparse KV!
    orig_kv2_sc = rc_pre.layer_caches[1].scatter_prefill
    monkeypatch.setattr(
        rc_pre.layer_caches[1],
        "scatter_prefill",
        lambda *a, **kw: (_ for _ in ()).throw(MemoryError("KV1 overwrite OOM")),
    )
    with pytest.raises(MemoryError, match="KV1 overwrite OOM"):
        rc_pre.restore_slot_from_hybrid_cache(1, [new_kv1, new_kv2, new_gdn, new_gdn])
    blk_after_a = gdn_pre._blk32_pools()
    mx.eval(gdn_pre.conv_state, *blk_after_a, kv1_pre.k_buf, kv1_pre.v_buf)  # guard: allow-eval
    np.testing.assert_array_equal(np.array(kv1_pre.k_buf[1, :16].astype(mx.float32)), np.full((16, 2, 64), 7.0, dtype=np.float32))  # guard: allow-fp32
    np.testing.assert_array_equal(np.array(kv1_pre.v_buf[1, :16].astype(mx.float32)), np.full((16, 2, 64), 9.0, dtype=np.float32))  # guard: allow-fp32
    np.testing.assert_array_equal(np.array(gdn_pre.conv_state[1].astype(mx.float32)), conv_before)  # guard: allow-fp32
    for got_p, exp_p in zip(blk_after_a, blk_before_np, strict=True):
        np.testing.assert_array_equal(_to_np_bits(got_p[1]), exp_p)
    assert rc_pre.slot_pos[1] == 16 and rc_pre.slot_valid_len[1] == 16
    assert pool_pre.allocated_phys_pages == alloc_before_pre

    # (4b) Fault on GDN3 write_slots AFTER KV0, KV1, and GDN2 all wrote -> rolls back BOTH KV and `int8_ef4` GDN2!
    monkeypatch.setattr(rc_pre.layer_caches[1], "scatter_prefill", orig_kv2_sc)
    monkeypatch.setattr(
        rc_pre.layer_caches[3],
        "write_slots",
        lambda *a, **kw: (_ for _ in ()).throw(MemoryError("GDN3 write OOM")),
    )
    with pytest.raises(MemoryError, match="GDN3 write OOM"):
        rc_pre.restore_slot_from_hybrid_cache(1, [new_kv1, new_kv2, new_gdn, new_gdn])
    blk_after_b = gdn_pre._blk32_pools()
    mx.eval(gdn_pre.conv_state, *blk_after_b, kv1_pre.k_buf, kv1_pre.v_buf)  # guard: allow-eval
    np.testing.assert_array_equal(np.array(kv1_pre.k_buf[1, :16].astype(mx.float32)), np.full((16, 2, 64), 7.0, dtype=np.float32))  # guard: allow-fp32
    np.testing.assert_array_equal(np.array(kv1_pre.v_buf[1, :16].astype(mx.float32)), np.full((16, 2, 64), 9.0, dtype=np.float32))  # guard: allow-fp32
    np.testing.assert_array_equal(np.array(gdn_pre.conv_state[1].astype(mx.float32)), conv_before)  # guard: allow-fp32
    for got_p, exp_p in zip(blk_after_b, blk_before_np, strict=True):
        np.testing.assert_array_equal(_to_np_bits(got_p[1]), exp_p)
    assert rc_pre.slot_pos[1] == 16 and rc_pre.slot_valid_len[1] == 16
    assert pool_pre.allocated_phys_pages == alloc_before_pre
    assert not be_pre.uaf_violations
    rc_pre.close()
    pool_pre.close()


# ===========================================================================
# 4. `fs-k096` `ple_mmap='auto'` 48 GB Swap Guard (`ple.py` & `_checkpoint.py`)
# ===========================================================================


def _make_mock_host_snap(
    *,
    host_gb: int = 48,
    healthy_bytes: int,
    available_bytes: int | None = None,
    pressure_level: str = "normal",
    source: str = "mach",
) -> HostMemorySnapshot:
    avail = healthy_bytes if available_bytes is None else available_bytes
    return HostMemorySnapshot(
        platform="darwin",
        page_size_bytes=16384,
        host_mem_bytes=host_gb << 30,
        available_bytes=avail,
        healthy_bytes=healthy_bytes,
        phys_footprint_bytes=1 << 29,
        compressed_bytes=0,
        file_backed_bytes=0,
        inactive_bytes=0,
        file_cache_minimum_bytes=0,
        free_pages=0,
        speculative_pages=0,
        external_pages=0,
        purgeable_pages=0,
        internal_pages=0,
        compressor_pages=0,
        compressed_pages=0,
        compression_credit_bytes=0,
        pressure_level=pressure_level,  # type: ignore[arg-type]
        pressure_code=1 if pressure_level == "normal" else 2,
        uma_fraction=0.2,
        host_headroom_fraction=0.7,
        source=source,
    )


def test_fs_k096_ple_auto_48gb_swap_guard_env_cap_and_live_uma_cpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """`fs-k096` E11 swap guard: 4.0 GB reserve, FAST_WORKER_SAFE_WIRED_LIMIT_BYTES, & <5 ms live UMA gate."""
    assert DEFAULT_PLE_RESIDENT_RESERVE_BYTES == 4_000_000_000

    # Real sample_live_free_uma_bytes() runs in < 5 ms (no subprocesses).
    t0 = time.perf_counter()
    real_probe = sample_live_free_uma_bytes()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert dt_ms < 50.0  # generous CI ceiling; typical Darwin Mach call is < 0.5 ms
    if real_probe is not None:
        assert real_probe >= 0

    ple_b = 12_800_000_000
    mtp_b = 510_000_000
    oq4e_w = 21_010_000_000       # 33.81 GB (+0 MTP) / 34.32 GB (+MTP) -> +4.0 GB > 37.44 GB!
    modea_112h_w = 15_920_000_000  # 28.72 GB (+0 MTP) / 29.23 GB (+MTP) -> +4.0 GB <= 37.44 GB!
    xort3_w = 15_980_000_000       # 28.78 GB (+0 MTP) / 29.29 GB (+MTP) -> +4.0 GB <= 37.44 GB!

    # (1) 48 GB default reserve (4.0 GB): blocks oQ4e-mtp (both mtp=0 and mtp=0.51 GB), admits modea_112h & xort3!
    monkeypatch.delenv("FAST_WORKER_SAFE_WIRED_LIMIT_BYTES", raising=False)
    monkeypatch.setattr(ple_mod, "host_phys_memory_gib", lambda default=48.0: 48.0)
    monkeypatch.setattr(
        rt_lessons_mod,
        "sample_host_memory",
        lambda: _make_mock_host_snap(healthy_bytes=35_070_000_000),  # quiet 48 GB (m4_bench_v2 free_uma_start)
    )
    assert should_use_ple_mmap("auto", "interactive", weights_bytes=oq4e_w, ple_bytes=ple_b, mtp_bytes=0) is True
    assert should_use_ple_mmap("auto", "interactive", weights_bytes=oq4e_w, ple_bytes=ple_b, mtp_bytes=mtp_b) is True
    assert should_use_ple_mmap("auto", "interactive", weights_bytes=modea_112h_w, ple_bytes=ple_b, mtp_bytes=mtp_b) is False
    assert should_use_ple_mmap("auto", "interactive", weights_bytes=xort3_w, ple_bytes=ple_b, mtp_bytes=mtp_b) is False

    # (2) Multi-slot planned_kv_bytes pushes compact modea_112h over 35.07 GB -> blocked cleanly!
    assert (
        should_use_ple_mmap(
            "auto",
            "interactive",
            weights_bytes=modea_112h_w,
            ple_bytes=ple_b,
            mtp_bytes=mtp_b,
            planned_kv_bytes=3_000_000_000,
        )
        is True
    )

    # (3) Live free-UMA check blocks auto-promotion on busy 48 GB (30.0 GB free) & warning pressure!
    monkeypatch.setattr(
        rt_lessons_mod,
        "sample_host_memory",
        lambda: _make_mock_host_snap(healthy_bytes=30_000_000_000),
    )
    assert should_use_ple_mmap("auto", "interactive", weights_bytes=modea_112h_w, ple_bytes=ple_b, mtp_bytes=mtp_b) is True

    monkeypatch.setattr(
        rt_lessons_mod,
        "sample_host_memory",
        lambda: _make_mock_host_snap(healthy_bytes=40_000_000_000, pressure_level="warning"),
    )
    assert sample_live_free_uma_bytes() == 0
    assert should_use_ple_mmap("auto", "interactive", weights_bytes=modea_112h_w, ple_bytes=ple_b, mtp_bytes=mtp_b) is True

    # (4) FAST_WORKER_SAFE_WIRED_LIMIT_BYTES=20 GiB honored by ple_two_cap_bytes & should_use_ple_mmap('auto')!
    cap_20g = 20 << 30
    monkeypatch.setenv("FAST_WORKER_SAFE_WIRED_LIMIT_BYTES", str(cap_20g))
    monkeypatch.setattr(
        rt_lessons_mod,
        "sample_host_memory",
        lambda: _make_mock_host_snap(healthy_bytes=40_000_000_000),
    )
    assert ple_two_cap_bytes()[0] == cap_20g
    assert ple_two_cap_bytes()[1] == "wired_policy"
    assert ple_two_cap_bytes(48, respect_env=True)[0] == cap_20g
    # Synthetic explicit host_ram_gib without respect_env stays deterministic (37.44 GB)
    assert ple_two_cap_bytes(48)[0] == 37_440_000_000
    assert can_fit_resident_ple(modea_112h_w, ple_b, mtp_bytes=mtp_b) is False
    assert should_use_ple_mmap("auto", "interactive", weights_bytes=modea_112h_w, ple_bytes=ple_b, mtp_bytes=mtp_b) is True

    # (5) Explicit ple_mmap='on'/'off' stays 100% deterministic (never calls live UMA probe or env cap!)
    def _must_not_probe() -> int | None:
        raise AssertionError("live UMA probe must not run for explicit ple_mmap='on'/'off'")

    monkeypatch.setattr(ple_mod, "sample_live_free_uma_bytes", _must_not_probe)
    assert should_use_ple_mmap("off", "interactive", weights_bytes=oq4e_w, ple_bytes=ple_b, mtp_bytes=mtp_b) is False
    assert should_use_ple_mmap(False, "interactive", weights_bytes=oq4e_w, ple_bytes=ple_b, mtp_bytes=mtp_b) is False
    assert should_use_ple_mmap("on", "batch", weights_bytes=modea_112h_w, ple_bytes=ple_b, mtp_bytes=mtp_b) is True
    assert should_use_ple_mmap(True, "batch", weights_bytes=modea_112h_w, ple_bytes=ple_b, mtp_bytes=mtp_b) is True

    # (6) _checkpoint._ple_tables live wiring honors env wired cap + reserve_bytes + live free UMA!
    monkeypatch.undo()
    monkeypatch.setenv("FAST_SILICON_CPU_ONLY", "1")
    monkeypatch.setattr(ple_mod, "host_phys_memory_gib", lambda default=48.0: 48.0)

    # Create tiny valid affine Q4_g32 PLE shard matching NGramHasher row_count & width
    cfg = Qwen4Config(
        vocab_size=64,
        hidden_size=64,
        num_hidden_layers=2,
        ple_layer_ids=(2,),
        ple_embed_dim=256,
        ngram_size=2,
        heads_per_ngram=4,
        ngram_vocab_size_base=64,
        make_ngram_vocab_size_divisible_by=16,
    )
    hasher = NGramHasher(
        vocab_size=cfg.vocab_size,
        ngram_size=cfg.ngram_size,
        heads_per_ngram=cfg.heads_per_ngram,
        vocab_size_base=cfg.ngram_vocab_size_base,
        ple_layer_index=0,
        eos_token_id=cfg.eos_id,
        vocab_divisor=cfg.make_ngram_vocab_size_divisible_by,
    )
    ple_shard = tmp_path / "ple.safetensors"
    prefix = "layers.1.ple.ple_embedding.ngram_embedding"
    n_rows = hasher.row_count
    width = cfg.ple_embed_dim // hasher.ngram_heads
    q_w, q_s, q_b = mx.quantize(mx.ones((n_rows, width), dtype=mx.bfloat16), group_size=32, bits=4)
    mx.eval(q_w, q_s, q_b)  # guard: allow-eval
    mx.save_safetensors(
        str(ple_shard),
        {
            f"{prefix}.shards.0.weight": q_w,
            f"{prefix}.shards.0.scales": q_s,
            f"{prefix}.shards.0.biases": q_b,
        },
    )
    index = {
        f"{prefix}.shards.0.weight": ple_shard,
        f"{prefix}.shards.0.scales": ple_shard,
        f"{prefix}.shards.0.biases": ple_shard,
    }

    # Case A: quiet 48 GB + small weights -> auto-promotes to DeviceResidentShardedPLE
    monkeypatch.delenv("FAST_WORKER_SAFE_WIRED_LIMIT_BYTES", raising=False)
    monkeypatch.setattr(ple_mod, "sample_live_free_uma_bytes", lambda: 35_000_000_000)
    m_res = SimpleNamespace(config=cfg, ple_embeddings={})
    ckpt_mod._ple_tables(m_res, index, None, "auto", "interactive", weights_bytes=15_920_000_000, mtp_bytes=510_000_000)
    try:
        assert isinstance(m_res.ple_embeddings[1], DeviceResidentShardedPLE)
    finally:
        m_res.ple_embeddings[1].close()

    # Case B: tight live free UMA (10 GB) -> stays DiskBackedShardedEmbedding under ple_mmap='auto'!
    monkeypatch.setattr(ple_mod, "sample_live_free_uma_bytes", lambda: 10_000_000_000)
    m_mmap = SimpleNamespace(config=cfg, ple_embeddings={})
    ckpt_mod._ple_tables(m_mmap, index, None, "auto", "interactive", weights_bytes=15_920_000_000, mtp_bytes=510_000_000)
    try:
        assert isinstance(m_mmap.ple_embeddings[1], DiskBackedShardedEmbedding)
        assert m_mmap.ple_embeddings[1].use_mmap is True
    finally:
        m_mmap.ple_embeddings[1].close()

    # Case C: FAST_WORKER_SAFE_WIRED_LIMIT_BYTES=18 GiB -> blocks auto-promotion even with 40 GB free UMA!
    monkeypatch.setenv("FAST_WORKER_SAFE_WIRED_LIMIT_BYTES", str(18 << 30))
    monkeypatch.setattr(ple_mod, "sample_live_free_uma_bytes", lambda: 40_000_000_000)
    m_env = SimpleNamespace(config=cfg, ple_embeddings={})
    ckpt_mod._ple_tables(m_env, index, None, "auto", "interactive", weights_bytes=15_920_000_000, mtp_bytes=510_000_000)
    try:
        assert isinstance(m_env.ple_embeddings[1], DiskBackedShardedEmbedding)
    finally:
        m_env.ple_embeddings[1].close()

    # Case D (NIT 5): negative planned_kv_bytes fails closed on direct `_ple_tables` call!
    m_neg = SimpleNamespace(config=cfg, ple_embeddings={})
    with pytest.raises(ValueError, match="planned_kv_bytes"):
        ckpt_mod._ple_tables(
            m_neg,
            index,
            None,
            "auto",
            "interactive",
            weights_bytes=15_920_000_000,
            mtp_bytes=510_000_000,
            planned_kv_bytes=-1,
        )
    assert m_neg.ple_embeddings == {}


# ===========================================================================
# 5. `fs-w336` Part C (`ple.py` `<= 1.9x` non-sidecar heap peak & zero-copy sidecar)
# ===========================================================================


def test_fs_w336_part_c_ple_shard_run_and_hot_rows_peak_heap_and_sidecar_cpu(
    tmp_path: Path,
) -> None:
    """`fs-w336` Part C: `_read_q4_shard_run` & `_read_hot_rows_packed` drop peak ratio to <= 1.9x (byte-exact)."""
    # 32,768 affine Q4_g32 rows x row_width=256 => row_stride = 128 + 16 + 16 = 160 B => 5.00 MiB raw!
    n_rows = 32_768
    row_width = 256
    prefix = "layers.1.ple.ple_embedding.ngram_embedding"
    rng = np.random.default_rng(20261217)
    w_np = rng.integers(0, 1 << 32, size=(n_rows, row_width // 8), dtype=np.uint32)
    s_np = rng.integers(0, 1 << 16, size=(n_rows, row_width // 32), dtype=np.uint16)
    b_np = rng.integers(0, 1 << 16, size=(n_rows, row_width // 32), dtype=np.uint16)

    shard_path = tmp_path / "ple_5mb.safetensors"
    mx.save_safetensors(
        str(shard_path),
        {
            f"{prefix}.shards.0.weight": mx.array(w_np, dtype=mx.uint32),
            f"{prefix}.shards.0.scales": mx.array(s_np, dtype=mx.uint16).view(mx.bfloat16),
            f"{prefix}.shards.0.biases": mx.array(b_np, dtype=mx.uint16).view(mx.bfloat16),
        },
    )
    expected_packed = np.concatenate(
        [
            w_np.view(np.uint8).reshape(n_rows, row_width // 2),
            s_np.view(np.uint8).reshape(n_rows, row_width // 16),
            b_np.view(np.uint8).reshape(n_rows, row_width // 16),
        ],
        axis=1,
    )
    raw_bytes = int(expected_packed.nbytes)
    assert raw_bytes == 5 * 1024 * 1024

    with DiskBackedShardedEmbedding(
        shard_path,
        prefix=prefix,
        use_mmap=True,
        nocache=True,
        row_width=row_width,
        scale_quantized=False,
    ) as tbl:
        # (1) _read_q4_shard_run: byte-exact & tracemalloc peak <= 1.9x
        tracemalloc.start()
        try:
            got_run = tbl._read_q4_shard_run(0, 0, n_rows)
            _, peak_run = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        np.testing.assert_array_equal(got_run, expected_packed)
        ratio_run = peak_run / float(raw_bytes)
        assert ratio_run <= 1.9, f"_read_q4_shard_run peak ratio {ratio_run:.2f}x > 1.9x"
        del got_run

        # (2) _read_hot_rows_packed: byte-exact & tracemalloc peak <= 1.9x
        hot_ids = np.arange(n_rows - 1, -1, -1, dtype=np.int64)
        tracemalloc.start()
        try:
            got_hot = _read_hot_rows_packed(tbl, hot_ids)
            _, peak_hot = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        np.testing.assert_array_equal(got_hot, expected_packed[::-1])
        ratio_hot = peak_hot / float(raw_bytes)
        assert ratio_hot <= 1.9, f"_read_hot_rows_packed peak ratio {ratio_hot:.2f}x > 1.9x"
        del got_hot

        # (3) build_ple_hot_seed_sidecar via zero-copy memoryview slices: valid & byte-exact!
        seed_path = tmp_path / "ple_hot_seed_l1.qw4hot"
        sample_ids = np.arange(1024, dtype=np.int64)
        # row_stride=160 -> record_bytes=164 -> block_rows=4096 yields 671,744 B = 41 * 16384 B (16 KiB aligned!)
        out_seed = build_ple_hot_seed_sidecar(
            tbl,
            sample_ids,
            seed_path,
            layer_idx=1,
            block_rows=4096,
        )
        assert out_seed == seed_path and seed_path.exists()
        loaded = load_preseeded_ple_cache(
            tbl,
            budget_bytes=8 << 20,
            hot_seed_path=seed_path,
            layer_idx=1,
            explicit=True,
        )
        assert loaded is not None
        assert loaded.inserts == 1024
        # Probe all 1024 rows via ZipfianPackedPLECache.probe_into and verify byte-exact parity!
        out_raw = np.empty((1024, tbl.row_stride), dtype=np.uint8)
        miss_pos = loaded.probe_into(sample_ids, out_raw)
        assert miss_pos.size == 0
        np.testing.assert_array_equal(out_raw, expected_packed[:1024])
        loaded.clear()

        # (4) WARNING 3: `_read_hot_rows_packed` honors monkeypatched `tbl._read_tensor` on a dense shard!
        dense_ids = np.arange(n_rows, dtype=np.int64)
        hook_calls: list[tuple[int, int]] = []
        orig_read_tensor = tbl._read_tensor

        def _spy_read_tensor(tensor: Any, row: int, count: int = 1) -> Any:
            hook_calls.append((int(row), int(count)))
            return orig_read_tensor(tensor, row, count)

        tbl._read_tensor = _spy_read_tensor  # type: ignore[method-assign]
        try:
            got_hook = _read_hot_rows_packed(tbl, dense_ids)
            assert len(hook_calls) > 0
            np.testing.assert_array_equal(got_hook, expected_packed)
            # Short-read error propagation via custom `_read_tensor` on dense shard
            tbl._read_tensor = lambda *_a, **_kw: b"\x00"  # type: ignore[method-assign]
            with pytest.raises(EOFError, match="short PLE tensor read"):
                _read_hot_rows_packed(tbl, dense_ids)
        finally:
            del tbl._read_tensor
