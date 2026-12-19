"""Pure-CPU verification suite for Lane BY (`fs-92i2` A+B, `fs-v4ip` A+C, `fs-b2yn` B, `fs-o0x6` A#3).

100% deterministic pure-CPU tests under `FAST_SILICON_CPU_ONLY=1` with 0 GPU locks:
  1. `fs-92i2` Part A (Ring64 Hot32 Decoupling):
     - Physical `_hot_ring_cap == 64` on `b_slots == 1, n_hot == 32` (`+64 KiB/layer` / `+640 KiB`
       across 10 target layers / `+704 KiB` w/ MTP <= `+1 MiB` steady UMA; `0 B` at `B >= 2`;
       `0 B` snapshot growth).
     - `0.0 ULP` parity vs sequential `T=1` across `j = 0..T-1`, `T in {2..8}`, `L in {1..256}`,
       dense & sparse, `bf16`/`q8`/`q4_quarot`, Round 0 (0 `trim()` calls) & post-trim `d <= 32`.
     - O(1) `trim(d <= 32)` with `0 B` copied + explicit wrap detection for `d = 33`.
     - `0`-word diff on `append_b1` lazy sealing & Lane BX ring-wrap rollback compatibility.
  2. `fs-92i2` Part B (Dual-Sorted Batched Split-K=8 Verify):
     - Canonical ascending block order (`mx.sort`) on BOTH `decode_b1` and `verify_fused` (and
       `_run_sparse` `t == 1`), collapsing `verify_fused` into 1 batched `select`/`select_32b` +
       1 batched Split-K=8 `sparse_gather_sdpa_4d_th_qsa_blocks_batched_metal(..., b_act=T, num_splits=8)`
       across `bf16`/`q8`/`q4_quarot` (Hot32 ON/OFF), including 4-token block-boundary rounds.
     - `0.0 ULP` vs sequential `decode_b1` via faithful Split-K=8 order-sensitive emulator,
       `_MASKED_SDPA_MAX_KEYS` / `reference_bf16` alignment, clean CPU fallback, and non-32b BF16
       `select()` `T=1` vs `T=5` FP32 parity.
  3. `fs-v4ip` Parts A & C:
     - `BatchQSAKVCache.append` upfront `position_ids` validation, page-crossing `rotate_pooled` OOM,
       ring-wrap OOM (`k_hot_bf16`/`v_hot_bf16`/`index_keys` 0.0 ULP + 0 leaked pages + 0 UAF),
       and deferred hot-seal + append OOM rollback.
     - Standalone `BatchQSAKVCache.restore_slot` `_indexer_32b` OOM rollback + shorter-snapshot
       (`40 -> 4`) trailing sparse page unmap (`10 -> 2`).
     - `Qwen4Cache.restore_slot` atomic Phase-2 GDN/PLE OOM & `KeyboardInterrupt` rollback across
       QSA + GDN + PLE (0 split-brain, 0 leaked sparse pages) + shorter-snapshot trailing unmap.
     - `QuantizedKVCache.attend` uniform->ragged `append_ragged` OOM rollback.
  4. `fs-b2yn` Part B:
     - 1-col broadcast mask (`shape[-1] == 1`) in `GrowingKVCache.attend` and `Qwen4SparseAttention`
       (dense & sparse, with attached `shared_prefix`).
     - `QuantizedKVCache.attend` prefill `valid_pf` masked-out padding `NaN` isolation + active `NaN`
       propagation.
  5. `fs-o0x6` Part A #3:
     - `estimate_resident_model_bytes` Pass 3 pool-only `OmxXortColdLayerStore` accounting parity
       with `_estimate_resident_weight_gib` (`ad_cold_res >= st_cold_res`).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import math
from types import SimpleNamespace
from typing import Any
import weakref

import mlx.core as mx
import numpy as np
import pytest

from fast_shared.gdn_cache import DeltaSlotCache, RollingDeltaSlotCache
from fast_shared.kv_quant import QuantizedKVCache
from fast_shared.sparse_kv import SparseKvPagePool
from fast_qwen3.model import GrowingKVCache
from fast_qwen4 import qsa as qsa_mod
from fast_qwen4._qsa_indexer_metal import _reference_score_and_mask, fused_qsa_indexer_select_topk_metal
from fast_qwen4.model import (
    Qwen4Cache,
    estimate_resident_model_bytes,
)
from fast_qwen4.ple import PLEState
from fast_qwen4.qsa import (
    BatchQSAKVCache,
    QSAKVCache,
    Qwen4QSAIndexer,
    Qwen4SparseAttention,
    SharedPositionsBuffer,
)
from fast_qwen4.rolling import _estimate_resident_weight_gib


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
# Physical-Page-Accurate CPU Mock Backend (v2p + UAF + Fence tracking)
# ---------------------------------------------------------------------------


class _StrictV2pBackend:
    """CPU placement-sparse backend tracking exact physical pages, v2p tables, and UAF checks."""

    def __init__(self, *, page_size_bytes: int = 4096) -> None:
        self._page_size_bytes = int(page_size_bytes)
        self._next_ctx = 1
        self._ctxs: dict[int, dict[str, Any]] = {}
        self._arr_to_buf: dict[int, tuple[int, int]] = {}
        self._keep_arrays: dict[int, mx.array] = {}
        self.map_hook: Callable[[int, int, list[int], list[int]], None] | None = None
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
            for aid in vb.get("arr_ids", ()):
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
        del ctx_ptr
        self.commit_map_fences += 1

    def map_pages(
        self,
        ctx_ptr: int,
        buf_id: int,
        virt_pages: Sequence[int],
        phys_pages: Sequence[int],
        sync_mode: int,
    ) -> None:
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
        self,
        ctx_ptr: int,
        buf_id: int,
        virt_pages: Sequence[int],
        sync_mode: int,
    ) -> None:
        if sync_mode == 0:
            self.commit_map_fences += 1
        c = self._ctxs[int(ctx_ptr)]
        vb = c["vbufs"][int(buf_id)]
        for vp in virt_pages:
            vb["v2p"].pop(int(vp), None)

    def zero_pages(
        self,
        k_dst: Any,
        v_dst: Any,
        virt_pages: Sequence[int],
        page_size_bytes: int,
        *,
        single_buffer: bool = False,
    ) -> tuple[Any, Any]:
        del page_size_bytes
        targets = [k_dst] if (single_buffer or v_dst is None) else [k_dst, v_dst]
        for dst in targets:
            ref = self._arr_to_buf.get(id(dst))
            if ref is None:
                continue
            ctx_ptr, buf_id = ref
            vb = self._ctxs[ctx_ptr]["vbufs"][buf_id]
            for vp in virt_pages:
                if int(vp) not in vb["v2p"]:
                    self.uaf_violations.append(f"zero_pages on unmapped vp={vp} buf={buf_id}")
        return k_dst, v_dst

    def cow_copy_and_remap(
        self,
        ctx_ptr: int,
        buf_id: int,
        src_arr: Any,
        src_vpages: Sequence[int],
        dst_phys_pages: Sequence[int],
        old_phys_pages: Sequence[int] = (),
    ) -> None:
        del src_arr, old_phys_pages
        self.map_pages(ctx_ptr, buf_id, src_vpages, dst_phys_pages, 0)

    def alias_fence(self, ctx_ptr: int, a: Any, b: Any) -> tuple[Any, Any]:
        del ctx_ptr
        return a, b

    def alias_fence_eager(self, ctx_ptr: int) -> None:
        del ctx_ptr

    def _check_write(self, dst: mx.array, slot_ids: mx.array, pos_ids: mx.array, span: int) -> None:
        ref = self._arr_to_buf.get(id(dst))
        if ref is None:
            return
        ctx_ptr, buf_id = ref
        vb = self._ctxs[ctx_ptr]["vbufs"][buf_id]
        t_cap = int(dst.shape[1])
        elem_bytes = int(dst.dtype.size)
        tok_bytes = int(dst.shape[2]) * int(dst.shape[3]) * elem_bytes
        tpp = max(1, self._page_size_bytes // max(1, tok_bytes))
        ppg = max(1, (tok_bytes + self._page_size_bytes - 1) // self._page_size_bytes)
        pages_per_slot = ((t_cap + tpp - 1) // tpp) * ppg
        s_list = np.asarray(slot_ids).reshape(-1).tolist()
        p_list = np.asarray(pos_ids).reshape(-1).tolist()
        for s_i, p_i in zip(s_list, p_list):
            for tok in range(int(p_i), int(p_i) + int(span)):
                g = tok // tpp
                for sub in range(ppg):
                    vp = int(s_i) * pages_per_slot + g * ppg + sub
                    if vp not in vb["v2p"]:
                        self.uaf_violations.append(
                            f"write UAF buf={buf_id} slot={s_i} tok={tok} vp={vp}"
                        )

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
        dst_is_bhtd: bool = True,
        single_buffer: bool = False,
    ) -> tuple[mx.array, mx.array | None]:
        ks = k_src if src_is_bthd else k_src.transpose(0, 2, 1, 3)
        s_len = int(ks.shape[1])
        self._check_write(k_dst, slot_ids, pos_ids, s_len)
        k_out = mx.array(k_dst)
        s_list = np.asarray(slot_ids).reshape(-1).tolist()
        p_list = np.asarray(pos_ids).reshape(-1).tolist()
        for r, (s_i, p_i) in enumerate(zip(s_list, p_list)):
            if dst_is_bhtd:
                k_out[int(s_i), :, int(p_i) : int(p_i) + s_len, :] = ks[r].transpose(1, 0, 2)
            else:
                k_out[int(s_i), int(p_i) : int(p_i) + s_len, :, :] = ks[r]
        self._register_updated_arr(k_dst, k_out)
        if single_buffer or v_dst is None or v_src is None:
            return k_out, v_dst
        vs = v_src if src_is_bthd else v_src.transpose(0, 2, 1, 3)
        self._check_write(v_dst, slot_ids, pos_ids, s_len)
        v_out = mx.array(v_dst)
        for r, (s_i, p_i) in enumerate(zip(s_list, p_list)):
            if dst_is_bhtd:
                v_out[int(s_i), :, int(p_i) : int(p_i) + s_len, :] = vs[r].transpose(1, 0, 2)
            else:
                v_out[int(s_i), int(p_i) : int(p_i) + s_len, :, :] = vs[r]
        self._register_updated_arr(v_dst, v_out)
        return k_out, v_out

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
        ks = k_src if src_is_bthd else k_src.transpose(0, 2, 1, 3)
        s_len = int(ks.shape[1])
        s_list = np.asarray(slot_ids).reshape(-1).tolist()
        v_lens = (
            [s_len] * len(s_list)
            if valid_lens is None
            else [int(x) for x in np.asarray(valid_lens).reshape(-1).tolist()]
        )
        k_out = mx.array(k_dst)
        for r, (s_i, vl) in enumerate(zip(s_list, v_lens)):
            if vl <= 0:
                continue
            self._check_write(
                k_dst,
                mx.array([int(s_i)], dtype=mx.int32),
                mx.array([int(start_pos)], dtype=mx.int32),
                vl,
            )
            if dst_is_bhtd:
                k_out[int(s_i), :, int(start_pos) : int(start_pos) + vl, :] = ks[r, :vl].transpose(1, 0, 2)
            else:
                k_out[int(s_i), int(start_pos) : int(start_pos) + vl, :, :] = ks[r, :vl]
        self._register_updated_arr(k_dst, k_out)
        if single_buffer or v_dst is None or v_src is None:
            return k_out, v_dst
        vs = v_src if src_is_bthd else v_src.transpose(0, 2, 1, 3)
        v_out = mx.array(v_dst)
        for r, (s_i, vl) in enumerate(zip(s_list, v_lens)):
            if vl <= 0:
                continue
            self._check_write(
                v_dst,
                mx.array([int(s_i)], dtype=mx.int32),
                mx.array([int(start_pos)], dtype=mx.int32),
                vl,
            )
            if dst_is_bhtd:
                v_out[int(s_i), :, int(start_pos) : int(start_pos) + vl, :] = vs[r, :vl].transpose(1, 0, 2)
            else:
                v_out[int(s_i), int(start_pos) : int(start_pos) + vl, :, :] = vs[r, :vl]
        self._register_updated_arr(v_dst, v_out)
        return k_out, v_out


def _make_pool(
    *,
    max_phys_pages: int = 256,
    page_size_bytes: int = 4096,
    deferred_unmap_low_watermark: int | None = None,
) -> tuple[SparseKvPagePool, _StrictV2pBackend]:
    backend = _StrictV2pBackend(page_size_bytes=page_size_bytes)
    pool = SparseKvPagePool(
        max_phys_pages=max_phys_pages,
        slab_pages=64,
        deferred_unmap_low_watermark=deferred_unmap_low_watermark,
        page_size_bytes=page_size_bytes,
        backend=backend,
    )
    return pool, backend


def _make_small_qsa_layer(
    *,
    hidden: int = 128,
    n_heads: int = 4,
    n_kv_heads: int = 2,
    head_dim: int = 64,
    index_heads: int = 2,
    index_head_dim: int = 32,
    compress_ratio: int = 4,
    block_topk: int = 8,
    reference_bf16: bool = False,
) -> Qwen4SparseAttention:
    layer = Qwen4SparseAttention(
        hidden_size=hidden,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        index_heads=index_heads,
        index_head_dim=index_head_dim,
        compress_ratio=compress_ratio,
        block_topk=block_topk,
        reference_bf16=reference_bf16,
    )
    layer.set_dtype(mx.bfloat16)
    return layer


def _max_f32_diff(a: mx.array, b: mx.array) -> float:
    mx.eval(a, b)  # guard: allow-eval
    return float(
        mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))).item()  # guard: allow-fp32
    )


# ---------------------------------------------------------------------------
# 1. `fs-92i2` Part A: Ring64 Hot32 Decoupling (Round 0 + MTP trim + lazy seal)
# ---------------------------------------------------------------------------


def test_fs_92i2_part_a_ring64_memory_budget_b1_vs_b2_and_snapshot_zero_growth() -> None:
    """Ring64 allocates +64 KiB/layer (+640 KiB/10L, +704 KiB w/ MTP <= 1 MiB) on B=1, 0 B at B>=2, 0 B snapshot growth."""
    c_b1_32 = QSAKVCache(
        128,
        n_kv_heads=2,
        head_dim=256,
        index_head_dim=128,
        kv_mode="q4_quarot",
        group_size=64,
        bf16_window=True,
        n_sinks=8,
        n_hot=32,
    )
    assert c_b1_32.n_hot == 32
    assert c_b1_32._hot_ring_cap == 64
    assert c_b1_32.k_hot_bf16 is not None and c_b1_32.v_hot_bf16 is not None
    assert c_b1_32.k_hot_bf16.shape == (1, 64, 2, 256)
    assert c_b1_32.v_hot_bf16.shape == (1, 64, 2, 256)

    # Extra ring memory per layer: 32 extra tokens * 2 (K+V) * 2 heads * 256 dim * 2 B = 64 KiB.
    base_ring32_bytes = 2 * 32 * 2 * 256 * 2
    actual_ring64_bytes = int(c_b1_32.k_hot_bf16.nbytes + c_b1_32.v_hot_bf16.nbytes)
    delta_per_layer = actual_ring64_bytes - base_ring32_bytes
    assert delta_per_layer == 64 * 1024
    assert 10 * delta_per_layer == 640 * 1024
    assert 11 * delta_per_layer == 704 * 1024 < (1 << 20)

    # B >= 2 keeps exact physical ring cap == n_hot (0 B overhead).
    for b_slots in (2, 4):
        c_bm = BatchQSAKVCache(
            b_slots,
            128,
            n_kv_heads=2,
            head_dim=256,
            index_head_dim=128,
            kv_mode="q4_quarot",
            group_size=64,
            bf16_window=True,
            n_sinks=8,
            n_hot=32,
        )
        assert c_bm.n_hot == 32
        assert c_bm._hot_ring_cap == 32
        assert c_bm.k_hot_bf16 is not None
        assert c_bm.k_hot_bf16.shape == (b_slots, 32, 2, 256)

    # Snapshot growth is strictly 0 B (still captures <= 32 logical hot tokens).
    rng = np.random.default_rng(9201)
    k = mx.array(rng.standard_normal((1, 80, 2, 256)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    v = mx.array(rng.standard_normal((1, 80, 2, 256)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    ik = mx.array(rng.standard_normal((1, 80, 128)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    c_b1_32.append(k, v, ik)
    snap = c_b1_32.snapshot_slot(0, materialize=True)
    assert snap.k_hot_bf16 is not None and snap.v_hot_bf16 is not None
    assert snap.k_hot_bf16.shape == (1, 32, 2, 256)
    assert snap.v_hot_bf16.shape == (1, 32, 2, 256)
    assert int(snap.hot_start_rel) == 48


@pytest.mark.parametrize("kv_mode,bf16_window", [
    ("bf16", False),
    ("q8", False),
    ("q8", True),
    ("q4_quarot", False),
    ("q4_quarot", True),
])
@pytest.mark.parametrize("t_verify", [2, 3, 5, 8])
def test_fs_92i2_part_a_zero_ulp_round0_and_post_trim_dense_and_sparse(
    kv_mode: str,
    bf16_window: bool,
    t_verify: int,
) -> None:
    """0.0 ULP vs sequential T=1 across j=0..T-1, L in {1..256}, dense & sparse, Round 0 & post-trim d<=32."""
    layer = _make_small_qsa_layer(block_topk=8)  # sparse threshold = 32 tokens (8 blocks * ratio 4)
    rng = np.random.default_rng(9202 + t_verify * 17 + len(kv_mode) + int(bf16_window))

    # Cover sub-sink, pre-hot, mid-ring, ring-wrap, dense (L<=32), boundary (L=31..35), and sparse (L=48..128)
    prefill_lens = [1, 8, 16, 31, 32, 48, 63, 64, 96, 128]
    if t_verify == 5 and kv_mode == "q4_quarot" and bf16_window:
        prefill_lens.append(256)

    for pre_len in prefill_lens:
        cap = pre_len + t_verify + 48
        x_pre = mx.array(rng.standard_normal((1, pre_len, 128)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        x_ver = mx.array(rng.standard_normal((1, t_verify, 128)).astype(np.float32) * 0.2, dtype=mx.bfloat16)

        c_fused = QSAKVCache(
            cap, n_kv_heads=2, head_dim=64, index_head_dim=32, compress_ratio=4,
            kv_mode=kv_mode, group_size=64, bf16_window=bf16_window, n_sinks=8, n_hot=32,
        )
        c_seq = QSAKVCache(
            cap, n_kv_heads=2, head_dim=64, index_head_dim=32, compress_ratio=4,
            kv_mode=kv_mode, group_size=64, bf16_window=bf16_window, n_sinks=8, n_hot=32,
        )
        _ = layer(x_pre, cache=c_fused)
        _ = layer(x_pre, cache=c_seq)

        # Round 0 (ZERO trim() calls — reproduces E12 Bug #1A upfront overwrite!)
        out_fused = layer(x_ver, cache=c_fused, exact=True)
        out_seq = mx.concatenate(
            [layer(x_ver[:, j : j + 1, :], cache=c_seq, exact=True) for j in range(t_verify)],
            axis=1,
        )
        assert _max_f32_diff(out_fused, out_seq) == 0.0, (
            f"Round-0 drift kv_mode={kv_mode} win={bf16_window} L={pre_len} T={t_verify}"
        )

    # Multi-round MTP partial-accept trim(d <= 32) on L=100 (Ring64 wrapped!)
    c_mtp = QSAKVCache(
        256, n_kv_heads=2, head_dim=64, index_head_dim=32, compress_ratio=4,
        kv_mode=kv_mode, group_size=64, bf16_window=bf16_window, n_sinks=8, n_hot=32,
    )
    c_ar = QSAKVCache(
        256, n_kv_heads=2, head_dim=64, index_head_dim=32, compress_ratio=4,
        kv_mode=kv_mode, group_size=64, bf16_window=bf16_window, n_sinks=8, n_hot=32,
    )
    x_init = mx.array(rng.standard_normal((1, 100, 128)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    _ = layer(x_init, cache=c_mtp)
    _ = layer(x_init, cache=c_ar)

    # Also test deep trim d=32 (exact Ring64 boundary) when t_verify == 5
    if t_verify == 5:
        x_extra = mx.array(rng.standard_normal((1, 32, 128)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        _ = layer(x_extra, cache=c_mtp)
        k_hot_ref_id = id(c_mtp.k_hot_bf16)
        v_hot_ref_id = id(c_mtp.v_hot_bf16)
        assert c_mtp.trim(32, strict_hot_window=True) == 32
        # O(1) trim: 0 B copied (exact same hot buffer objects).
        assert id(c_mtp.k_hot_bf16) == k_hot_ref_id
        assert id(c_mtp.v_hot_bf16) == v_hot_ref_id
        assert c_mtp.hot_window_intact(0) is True

    # Simulate 3 MTP rounds accepting 1..t_verify-1 tokens and trimming the rejected tail
    for rnd in range(3):
        x_r = mx.array(rng.standard_normal((1, t_verify, 128)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        keep = min(t_verify, 1 + (rnd % t_verify))
        drop = t_verify - keep
        y_mtp = layer(x_r, cache=c_mtp, exact=True)
        if drop > 0:
            assert c_mtp.trim(drop, strict_hot_window=True) == drop
            assert c_mtp.hot_window_intact(0) is True
        y_ar = mx.concatenate(
            [layer(x_r[:, j : j + 1, :], cache=c_ar, exact=True) for j in range(keep)],
            axis=1,
        )
        assert _max_f32_diff(y_mtp[:, :keep, :], y_ar) == 0.0, (
            f"Post-trim round {rnd} drift kv_mode={kv_mode} win={bf16_window} T={t_verify}"
        )


def test_fs_92i2_part_a_explicit_wrap_detection_d33_and_safe_clamping() -> None:
    """Explicit wrap guard catches d=33 on Ring64 without mutating state; default trim(33) safely clamps."""
    rng = np.random.default_rng(9203)
    # Use index_tail_ring=None so we exercise the Ring64 BF16 hot-ring floor guard directly
    # (independent of the default index_tail_ring=32 guard, which also rejects d=33).
    c = QSAKVCache(
        256, n_kv_heads=2, head_dim=64, index_head_dim=32, compress_ratio=4,
        kv_mode="q4_quarot", group_size=64, bf16_window=True, n_sinks=8, n_hot=32,
        index_tail_ring=None,
    )
    k = mx.array(rng.standard_normal((1, 100, 2, 64)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    v = mx.array(rng.standard_normal((1, 100, 2, 64)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    ik = mx.array(rng.standard_normal((1, 100, 32)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    c.append(k, v, ik)
    assert c._hot_valid_start[0] == 36
    assert c._hot_valid_end[0] == 100
    assert c.hot_window_intact(0) is True

    # d = 33 with strict_hot_window=True raises upfront and leaves state completely untouched!
    with pytest.raises(ValueError, match="BF16 hot ring floor"):
        c.trim(33, strict_hot_window=True)
    assert c.offsets[0] == 100
    assert c._hot_valid_start[0] == 36
    assert c._hot_valid_end[0] == 100
    assert c.hot_window_intact(0) is True

    # d = 32 succeeds with full 32-token Hot32 intact!
    assert c.trim(32, strict_hot_window=True) == 32
    assert c.offsets[0] == 68
    assert c.hot_window_intact(0) is True
    _, hs, he, any_w = c._slot_bf16_window_bounds((0,))
    assert any_w and hs == [36] and he == [68]

    # One more trim (cumulative d = 33) trips strict_hot_window=True and flags wrap on default trim!
    with pytest.raises(ValueError, match="BF16 hot ring floor"):
        c.trim(1, strict_hot_window=True)
    assert c.offsets[0] == 68
    assert c.trim(1) == 1
    assert c.offsets[0] == 67
    assert c.hot_window_intact(0) is False
    _, hs2, he2, any_w2 = c._slot_bf16_window_bounds((0,))
    # Clamped to [36, 67) (width 31) so overwritten ring slot 35 (= token 99) is NEVER read!
    assert any_w2 and hs2 == [36] and he2 == [67]

    # Also verify default index_tail_ring=32 rejects d=33 cleanly without mutating state.
    c_def = QSAKVCache(
        256, n_kv_heads=2, head_dim=64, index_head_dim=32, compress_ratio=4,
        kv_mode="q4_quarot", group_size=64, bf16_window=True, n_sinks=8, n_hot=32,
    )
    c_def.append(k, v, ik)
    with pytest.raises(ValueError, match="index_tail_ring floor"):
        c_def.trim(33, strict_hot_window=True)
    assert c_def.offsets[0] == 100


def test_fs_92i2_part_a_append_b1_lazy_seal_zero_word_diff_and_ring64_rollback() -> None:
    """Ring64 preserves 0-word diff on append_b1 lazy seal AND Lane BX ring-wrap OOM rollback."""
    rng = np.random.default_rng(9204)
    indexer = Qwen4QSAIndexer(hidden_size=128, n_heads=2, head_dim=32, compress_ratio=4, block_topk=8)
    indexer.set_dtype(mx.bfloat16)

    c_lazy = QSAKVCache(
        160, n_kv_heads=2, head_dim=64, index_head_dim=32, compress_ratio=4,
        kv_mode="q4_quarot", group_size=64, bf16_window=True, n_sinks=8, n_hot=32,
    )
    c_eager = QSAKVCache(
        160, n_kv_heads=2, head_dim=64, index_head_dim=32, compress_ratio=4,
        kv_mode="q4_quarot", group_size=64, bf16_window=True, n_sinks=8, n_hot=32,
    )
    assert c_lazy._hot_ring_cap == 64

    ks = mx.array(rng.standard_normal((1, 100, 2, 64)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    vs = mx.array(rng.standard_normal((1, 100, 2, 64)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    iks = mx.array(rng.standard_normal((1, 100, 32)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    c_eager.append(ks, vs, iks, indexer=indexer)
    for t in range(100):
        c_lazy.append_b1(ks[:, t : t + 1], vs[:, t : t + 1], iks[:, t : t + 1], indexer)

    # Lazy seal triggers every 32 tokens after sinks [0..8): 8 -> 40 -> 72!
    assert c_lazy._hot_sealed_end[0] == 72
    assert isinstance(c_lazy.k_buf, tuple) and isinstance(c_eager.k_buf, tuple)
    assert isinstance(c_lazy.v_buf, tuple) and isinstance(c_eager.v_buf, tuple)
    for p_lazy, p_eager in zip(c_lazy.k_buf, c_eager.k_buf):
        mx.eval(p_lazy, p_eager)  # guard: allow-eval
        a_l = p_lazy[:, :72].view(mx.uint16) if p_lazy.dtype == mx.bfloat16 else p_lazy[:, :72]
        a_e = p_eager[:, :72].view(mx.uint16) if p_eager.dtype == mx.bfloat16 else p_eager[:, :72]
        assert np.array_equal(np.asarray(a_l), np.asarray(a_e))
    for p_lazy, p_eager in zip(c_lazy.v_buf, c_eager.v_buf):
        mx.eval(p_lazy, p_eager)  # guard: allow-eval
        a_l = p_lazy[:, :72].view(mx.uint16) if p_lazy.dtype == mx.bfloat16 else p_lazy[:, :72]
        a_e = p_eager[:, :72].view(mx.uint16) if p_eager.dtype == mx.bfloat16 else p_eager[:, :72]
        assert np.array_equal(np.asarray(a_l), np.asarray(a_e))

    kl, vl = c_lazy.dequantize_slot_kv((0,), 100)
    ke, ve = c_eager.dequantize_slot_kv((0,), 100)
    assert _max_f32_diff(kl, ke) == 0.0
    assert _max_f32_diff(vl, ve) == 0.0

    # Lane BX ring-wrap OOM rollback compatibility at Ring64 physical wrap boundary (pos == 64)
    pool, backend = _make_pool(max_phys_pages=128, page_size_bytes=4096)
    with pool:
        c_sp = QSAKVCache(
            128, n_kv_heads=2, head_dim=64, index_head_dim=32, compress_ratio=4,
            kv_mode="q4_quarot", group_size=64, bf16_window=True, n_sinks=8, n_hot=32,
            sparse_pool=pool,
        )
        assert c_sp._hot_ring_cap == 64
        # Append 67 tokens so pos=67 completes block 16 (end=68 % 4 == 0) AND wraps Ring64 slot 67 % 64 == 3!
        for t in range(67):
            c_sp.append_b1(ks[:, t : t + 1], vs[:, t : t + 1], iks[:, t : t + 1], indexer)
        assert c_sp.offsets[0] == 67
        assert c_sp._hot_valid_start[0] == 3
        assert c_sp._hot_valid_end[0] == 67
        # Inject OOM in indexer.pool on pos=67 (overwrites Ring64 slot 67 % 64 = 3, which holds live token 3!)
        orig_k_slot3 = np.asarray(c_sp.k_hot_bf16[0, 3:4].astype(mx.float32)).copy()  # guard: allow-fp32
        orig_v_slot3 = np.asarray(c_sp.v_hot_bf16[0, 3:4].astype(mx.float32)).copy()  # guard: allow-fp32
        pages_before = pool.allocated_phys_pages
        hse_before = c_sp._hot_sealed_end[0]

        orig_pool_fn = indexer.pool

        def _boom_pool(*a: Any, **kw: Any):
            raise MemoryError("synthetic append_b1 ring64 wrap OOM")

        indexer.pool = _boom_pool  # type: ignore[method-assign]
        try:
            with pytest.raises(MemoryError, match="ring64 wrap OOM"):
                c_sp.append_b1(ks[:, 67:68], vs[:, 67:68], iks[:, 67:68], indexer)
        finally:
            indexer.pool = orig_pool_fn  # type: ignore[method-assign]

        assert c_sp.offsets[0] == 67
        assert c_sp._hot_valid_start[0] == 3
        assert c_sp._hot_valid_end[0] == 67
        assert c_sp._hot_sealed_end[0] == hse_before
        assert pool.allocated_phys_pages == pages_before
        assert backend.uaf_violations == []
        mx.eval(c_sp.k_hot_bf16, c_sp.v_hot_bf16)  # guard: allow-eval
        assert np.array_equal(
            np.asarray(c_sp.k_hot_bf16[0, 3:4].astype(mx.float32)), orig_k_slot3  # guard: allow-fp32
        )
        assert np.array_equal(
            np.asarray(c_sp.v_hot_bf16[0, 3:4].astype(mx.float32)), orig_v_slot3  # guard: allow-fp32
        )
        c_sp.close()


# ---------------------------------------------------------------------------
# 2. `fs-92i2` Part B: Dual-Sorted Batched Split-K=8 Verify & Select Parity
# ---------------------------------------------------------------------------


def _emulate_splitk8_order_sensitive(
    q_b_hq_d: mx.array,
    k_bank: Any,
    v_bank: Any,
    blocks_b_nb: mx.array,
    slot_ids: mx.array,
    pad_offs: mx.array,
    tail_starts: mx.array,
    key_lens: mx.array,
    *,
    ratio: int = 4,
    num_splits: int = 8,
    use_quarot: bool = False,
    k_sink_bf16: mx.array | None = None,
    v_sink_bf16: mx.array | None = None,
    k_hot_bf16: mx.array | None = None,
    v_hot_bf16: mx.array | None = None,
    sink_lens: mx.array | None = None,
    hot_starts: mx.array | None = None,
    hot_ends: mx.array | None = None,
    bits: int = 16,
) -> mx.array:
    """Faithful CPU Split-K=8 emulator preserving exact block-permutation & split summation order."""
    from fast_shared.kv_quant import get_hadamard_bank  # noqa: PLC0415

    q_in = get_hadamard_bank(int(q_b_hq_d.shape[-1])).transform(q_b_hq_d, inverse=False) if use_quarot else q_b_hq_d
    q_np = np.asarray(q_in.astype(mx.float32))  # guard: allow-fp32
    b_act, h_q, d = q_np.shape
    is_quant = isinstance(k_bank, (tuple, list))
    if is_quant:
        k_deq = mx.dequantize(k_bank[0], k_bank[1], k_bank[2], group_size=64, bits=bits).astype(mx.float32)  # guard: allow-fp32
        v_deq = mx.dequantize(v_bank[0], v_bank[1], v_bank[2], group_size=64, bits=bits).astype(mx.float32)  # guard: allow-fp32
        k_np = np.asarray(k_deq)
        v_np = np.asarray(v_deq)
    else:
        k_np = np.asarray(k_bank.astype(mx.float32))  # guard: allow-fp32
        v_np = np.asarray(v_bank.astype(mx.float32))  # guard: allow-fp32
    h_kv = k_np.shape[2]
    gqa = h_q // h_kv
    blks_np = np.asarray(blocks_b_nb, dtype=np.int32)
    s_np = np.asarray(slot_ids, dtype=np.int32)
    p_np = np.asarray(pad_offs, dtype=np.int32)
    ts_np = np.asarray(tail_starts, dtype=np.int32)
    kl_np = np.asarray(key_lens, dtype=np.int32)
    ks_np = np.asarray(k_sink_bf16.astype(mx.float32)) if k_sink_bf16 is not None else None  # guard: allow-fp32
    vs_np = np.asarray(v_sink_bf16.astype(mx.float32)) if v_sink_bf16 is not None else None  # guard: allow-fp32
    kh_np = np.asarray(k_hot_bf16.astype(mx.float32)) if k_hot_bf16 is not None else None  # guard: allow-fp32
    vh_np = np.asarray(v_hot_bf16.astype(mx.float32)) if v_hot_bf16 is not None else None  # guard: allow-fp32
    sl_np = np.asarray(sink_lens, dtype=np.int32) if sink_lens is not None else None
    hs_np = np.asarray(hot_starts, dtype=np.int32) if hot_starts is not None else None
    he_np = np.asarray(hot_ends, dtype=np.int32) if hot_ends is not None else None
    hot_cap = kh_np.shape[1] if kh_np is not None else 0

    scale = np.float32(1.0 / math.sqrt(float(d)))
    n_blocks = blks_np.shape[1]
    chunk = (n_blocks + num_splits - 1) // num_splits
    out_np = np.zeros((b_act, h_q, d), dtype=np.float32)

    for b_idx in range(b_act):
        sid = int(s_np[b_idx])
        pad = int(p_np[b_idx])
        t_start = int(ts_np[b_idx])
        t_end = int(kl_np[b_idx])
        sk_end = pad + (int(sl_np[b_idx]) if sl_np is not None else 0)
        ht_lo = int(hs_np[b_idx]) if hs_np is not None else 0
        ht_hi = int(he_np[b_idx]) if he_np is not None else 0
        has_ht = ht_hi > ht_lo and kh_np is not None and vh_np is not None

        def _fetch_kv(tok: int, kvh: int) -> tuple[np.ndarray, np.ndarray]:
            if ks_np is not None and vs_np is not None and pad <= tok < sk_end:
                return ks_np[sid, tok - pad, kvh], vs_np[sid, tok - pad, kvh]
            if has_ht and ht_lo <= tok < ht_hi:
                assert kh_np is not None and vh_np is not None
                hc = tok % hot_cap
                return kh_np[sid, hc, kvh], vh_np[sid, hc, kvh]
            return k_np[sid, tok, kvh], v_np[sid, tok, kvh]

        for qh in range(h_q):
            kvh = qh // gqa
            qv = q_np[b_idx, qh]
            m_parts = np.full(num_splits, -1e30, dtype=np.float32)
            l_parts = np.zeros(num_splits, dtype=np.float32)
            o_parts = np.zeros((num_splits, d), dtype=np.float32)
            for sp in range(num_splits):
                b0 = sp * chunk
                b1 = min(b0 + chunk, n_blocks)
                m_v = np.float32(-1e30)
                l_v = np.float32(0.0)
                o_v = np.zeros(d, dtype=np.float32)
                toks: list[int] = []
                for bi in range(b0, b1):
                    bid = int(blks_np[b_idx, bi])
                    if bid < 0:
                        continue
                    t0 = pad + bid * ratio
                    toks.extend(range(t0, t0 + ratio))
                if sp == 0:
                    toks.extend(range(t_start, t_end))
                for tok in toks:
                    kv, vv = _fetch_kv(tok, kvh)
                    sc = np.float32(np.dot(qv, kv) * scale)
                    m_new = np.maximum(m_v, sc)
                    alpha = np.float32(np.exp(m_v - m_new)) if l_v > 0.0 else np.float32(0.0)
                    p_w = np.float32(np.exp(sc - m_new))
                    l_v = np.float32(l_v * alpha + p_w)
                    m_v = m_new
                    o_v = (o_v * alpha + p_w * vv).astype(np.float32)
                m_parts[sp] = m_v
                l_parts[sp] = l_v
                o_parts[sp] = o_v
            valid_sp = l_parts > 0.0
            m_all = np.max(m_parts[valid_sp]) if np.any(valid_sp) else np.float32(-1e30)
            w_sp = np.where(valid_sp, np.exp(m_parts - m_all), np.float32(0.0)).astype(np.float32)
            l_all = np.float32(np.sum(l_parts * w_sp))
            inv_l = np.float32(1.0 / l_all) if l_all > 0.0 else np.float32(0.0)
            acc = np.zeros(d, dtype=np.float32)
            for sp in range(num_splits):
                acc = (acc + o_parts[sp] * w_sp[sp]).astype(np.float32)
            out_np[b_idx, qh] = acc * inv_l

    out_mx = mx.array(out_np, dtype=mx.bfloat16)
    if use_quarot:
        out_mx = get_hadamard_bank(d).transform(out_mx, inverse=True)
    return out_mx


@pytest.mark.parametrize("kv_mode,bf16_window", [
    ("bf16", False),
    ("q8", False),
    ("q8", True),
    ("q4_quarot", False),
    ("q4_quarot", True),
])
def test_fs_92i2_part_b_dual_sorted_batched_splitk8_dispatch_and_zero_ulp(
    monkeypatch: pytest.MonkeyPatch,
    kv_mode: str,
    bf16_window: bool,
) -> None:
    """Verify 1 batched select + 1 dual-sorted Split-K=8 gather, 0 indexed_prefill, and 0.0 ULP vs decode_b1."""
    layer = Qwen4SparseAttention(
        hidden_size=128,
        n_heads=16,
        n_kv_heads=2,
        head_dim=256,
        index_heads=4,
        index_head_dim=128,
        compress_ratio=4,
        block_topk=8,
        reference_bf16=False,
    )
    layer.set_dtype(mx.bfloat16)
    rng = np.random.default_rng(9210 + len(kv_mode) + int(bf16_window))

    # L=46 -> comp_0 = 47 // 4 = 11 (> block_topk=8), comp_end = 51 // 4 = 12 (4-token block boundary!).
    pre_len, t_q = 46, 5
    cap = 128
    x_pre = mx.array(rng.standard_normal((1, pre_len, 128)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    x_ver = mx.array(rng.standard_normal((1, t_q, 128)).astype(np.float32) * 0.2, dtype=mx.bfloat16)

    c_batched = QSAKVCache(
        cap, n_kv_heads=2, head_dim=256, index_head_dim=128, compress_ratio=4,
        kv_mode=kv_mode, group_size=64, bf16_window=bf16_window, n_sinks=8, n_hot=32,
    )
    c_b1 = QSAKVCache(
        cap, n_kv_heads=2, head_dim=256, index_head_dim=128, compress_ratio=4,
        kv_mode=kv_mode, group_size=64, bf16_window=bf16_window, n_sinks=8, n_hot=32,
    )
    _ = layer(x_pre, cache=c_batched)
    _ = layer(x_pre, cache=c_b1)

    # Intercept Metal gather calls on CPU by mocking the gather capability guards + kernels
    # with our order-sensitive Split-K=8 emulator (proving canonical mx.sort ordering on BOTH sides!).
    b1_blocks_seen: list[np.ndarray] = []
    ver_calls: list[dict[str, Any]] = []
    ip_calls = 0

    def _forbid_ip(*a: Any, **kw: Any):
        nonlocal ip_calls
        ip_calls += 1
        raise AssertionError("indexed_prefill (NUM_SPLITS=16) must not be called on exact=True verify")

    def _stub_single(
        q_bf16: mx.array,
        k_4d: mx.array,
        v_4d: mx.array,
        blocks_1d: mx.array,
        *,
        tail_start: int,
        key_len: int,
        ratio: int = 4,
        slot_id: int = 0,
        pad_offset: int = 0,
        num_splits: int = 8,
    ) -> mx.array:
        b_np = np.asarray(blocks_1d, dtype=np.int32)
        assert np.all(np.diff(b_np) >= 0), f"decode_b1 blocks not sorted ascending: {b_np}"
        assert num_splits == 8
        b1_blocks_seen.append(b_np.copy())
        return _emulate_splitk8_order_sensitive(
            q_bf16[None],
            k_4d,
            v_4d,
            blocks_1d[None],
            mx.array([slot_id], dtype=mx.uint32),
            mx.array([pad_offset], dtype=mx.uint32),
            mx.array([tail_start], dtype=mx.uint32),
            mx.array([key_len], dtype=mx.uint32),
            ratio=ratio,
            num_splits=num_splits,
            bits=16,
        )[0]

    def _stub_batched(
        q_b_hq_256: mx.array,
        k_bank: Any,
        v_bank: Any,
        blocks_b_nb: mx.array,
        slot_ids: mx.array,
        pad_offs: mx.array,
        tail_starts: mx.array,
        key_lens: mx.array,
        *,
        bits: int | None = None,
        ratio: int = 4,
        num_splits: int = 8,
        use_quarot: bool = False,
        **win_kw: Any,
    ) -> mx.array:
        blks_np = np.asarray(blocks_b_nb, dtype=np.int32)
        for r in range(blks_np.shape[0]):
            assert np.all(np.diff(blks_np[r]) >= 0), f"row {r} blocks not sorted ascending: {blks_np[r]}"
        assert num_splits == 8
        if blks_np.shape[0] == 1:
            b1_blocks_seen.append(blks_np[0].copy())
        else:
            ver_calls.append(
                {
                    "b_act": blks_np.shape[0],
                    "blocks": blks_np.copy(),
                    "tail_starts": np.asarray(tail_starts, dtype=np.int32).tolist(),
                    "key_lens": np.asarray(key_lens, dtype=np.int32).tolist(),
                    "hot_starts": np.asarray(win_kw["hot_starts"], dtype=np.int32).tolist()
                    if "hot_starts" in win_kw
                    else None,
                    "hot_ends": np.asarray(win_kw["hot_ends"], dtype=np.int32).tolist()
                    if "hot_ends" in win_kw
                    else None,
                    "sink_lens": np.asarray(win_kw["sink_lens"], dtype=np.int32).tolist()
                    if "sink_lens" in win_kw
                    else None,
                    "bits": bits,
                    "use_quarot": use_quarot,
                }
            )
        return _emulate_splitk8_order_sensitive(
            q_b_hq_256,
            k_bank,
            v_bank,
            blocks_b_nb,
            slot_ids,
            pad_offs,
            tail_starts,
            key_lens,
            ratio=ratio,
            num_splits=num_splits,
            use_quarot=use_quarot,
            bits=int(bits) if bits is not None else 16,
            **win_kw,
        )

    # Also force an intentionally scrambled (reversed) block permutation from select() to prove
    # BOTH decode_b1 and verify_fused sort blocks canonically before Split-K=8 accumulation!
    orig_select = layer.indexer.select

    def _scrambled_select(*a: Any, **kw: Any):
        sel = orig_select(*a, **kw)
        # Scramble differently for T=1 vs T>1 (mirroring N=1023 vs N=1024 argpartition drift!)
        if int(sel.blocks.shape[1]) == 1:
            rev = sel.blocks[..., ::-1]
        else:
            k_n = int(sel.blocks.shape[-1])
            perm = mx.array([(i * 3 + 1) % k_n for i in range(k_n)], dtype=mx.int32)
            rev = mx.take(sel.blocks, perm, axis=-1)
        return qsa_mod.QSASelection(rev, sel.complete, sel.ends, sel.padding, sel.ratio, sel.key_len)

    monkeypatch.setattr(qsa_mod, "indexed_prefill", _forbid_ip)
    monkeypatch.setattr(qsa_mod, "can_use_qsa_zero_copy_block_gather", lambda *a, **kw: True)
    monkeypatch.setattr(qsa_mod, "can_use_qsa_zero_copy_block_gather_batched", lambda *a, **kw: True)
    monkeypatch.setattr(qsa_mod, "sparse_gather_sdpa_4d_th_qsa_blocks_metal", _stub_single)
    monkeypatch.setattr(qsa_mod, "sparse_gather_sdpa_4d_th_qsa_blocks_batched_metal", _stub_batched)
    monkeypatch.setattr(layer.indexer, "select", _scrambled_select)

    # Run sequential T=1 decode_b1 (via _call_fast_b1 with CPU-safe qsa_prep/gate fallback)
    monkeypatch.setattr(qsa_mod.b1, "qsa_prep_b1", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("no metal prep")))
    orig_can_b1 = layer._can_fast_b1
    monkeypatch.setattr(layer, "_can_fast_b1", lambda *a, **kw: True)
    # Bypass Metal-only qsa_prep_b1 inside _call_fast_b1 by passing projected dict via non-packed path
    # (note layer was not packed, so "q" is in projected and b1.qsa_prep_b1 would run; use fp32 check or pack=False)
    # Instead, route _call_fast_b1's non-Metal prep cleanly by monkeypatching _project to return "query"+"gate"
    orig_project = qsa_mod._project

    def _proj_split(x_in, projs, packed, exact=False):
        out_p = orig_project(x_in, projs, packed, exact=exact)
        if "q" in out_p:
            q_raw, g_raw = mx.split(
                out_p["q"].reshape(x_in.shape[0], x_in.shape[1], layer.n_heads, -1), 2, axis=-1
            )
            out_p = dict(out_p)
            out_p.pop("q")
            out_p["query"] = q_raw
            out_p["gate"] = g_raw.reshape(x_in.shape[0], x_in.shape[1], -1)
        return out_p

    monkeypatch.setattr(qsa_mod, "_project", _proj_split)
    monkeypatch.setattr(
        qsa_mod.b1,
        "qsa_gate_b1",
        lambda o, g: o.astype(g.dtype) * mx.sigmoid(g),
    )

    seq_b1_outs = [
        layer(x_ver[:, j : j + 1, :], cache=c_b1, fast_b1=True, exact=False)
        for j in range(t_q)
    ]
    out_b1 = mx.concatenate(seq_b1_outs, axis=1)

    monkeypatch.setattr(layer, "_can_fast_b1", orig_can_b1)
    layer.indexer.sparse_select_calls = 0
    out_ver = layer(x_ver, cache=c_batched, exact=True)

    assert ip_calls == 0
    assert int(layer.indexer.sparse_select_calls) == 1
    assert len(ver_calls) == 1
    vc = ver_calls[0]
    assert vc["b_act"] == t_q
    assert vc["key_lens"] == [47, 48, 49, 50, 51]
    assert vc["tail_starts"] == [44, 48, 48, 48, 48]
    if kv_mode != "bf16" and bf16_window:
        assert vc["sink_lens"] == [8, 8, 8, 8, 8]
        assert vc["hot_starts"] == [15, 16, 17, 18, 19]
        assert vc["hot_ends"] == [47, 48, 49, 50, 51]
    assert len(b1_blocks_seen) == t_q
    for j in range(t_q):
        assert np.array_equal(vc["blocks"][j], b1_blocks_seen[j])

    # 0.0 ULP exact match despite opposite pre-sort block permutations!
    assert _max_f32_diff(out_ver, out_b1) == 0.0


def test_fs_92i2_part_b_reference_bf16_masked_sdpa_alignment_and_cpu_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Align _MASKED_SDPA_MAX_KEYS fallback with decode_b1 reference_bf16 and verify clean CPU fallback."""
    rng = np.random.default_rng(9211)
    x_pre = mx.array(rng.standard_normal((1, 48, 128)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    x_ver = mx.array(rng.standard_normal((1, 4, 128)).astype(np.float32) * 0.2, dtype=mx.bfloat16)

    # 1. reference_bf16=True at L<=8192 must use _masked_dense (NOT batched Split-K=8 gather)
    layer_ref = Qwen4SparseAttention(
        hidden_size=128, n_heads=16, n_kv_heads=2, head_dim=256,
        index_heads=4, index_head_dim=128, compress_ratio=4, block_topk=8,
        reference_bf16=True,
    )
    layer_ref.set_dtype(mx.bfloat16)
    c_ref = QSAKVCache(128, n_kv_heads=2, head_dim=256, index_head_dim=128, compress_ratio=4, kv_mode="bf16")
    _ = layer_ref(x_pre, cache=c_ref)

    md_calls = 0
    gather_calls = 0
    orig_md = layer_ref._masked_dense

    def _spy_md(*a: Any, **kw: Any):
        nonlocal md_calls
        md_calls += 1
        return orig_md(*a, **kw)

    def _spy_gather(*a: Any, **kw: Any):
        nonlocal gather_calls
        gather_calls += 1
        raise AssertionError("reference_bf16=True <= 8K must stay on _masked_dense")

    monkeypatch.setattr(layer_ref, "_masked_dense", _spy_md)
    monkeypatch.setattr(qsa_mod, "can_use_qsa_zero_copy_block_gather", lambda *a, **kw: True)
    monkeypatch.setattr(qsa_mod, "can_use_qsa_zero_copy_block_gather_batched", lambda *a, **kw: True)
    monkeypatch.setattr(qsa_mod, "sparse_gather_sdpa_4d_th_qsa_blocks_metal", _spy_gather)
    monkeypatch.setattr(qsa_mod, "sparse_gather_sdpa_4d_th_qsa_blocks_batched_metal", _spy_gather)

    y_ref = layer_ref(x_ver, cache=c_ref, exact=True)
    mx.eval(y_ref)  # guard: allow-eval
    assert md_calls == 4 and gather_calls == 0

    # 2. Pure-CPU unmocked fallback (FAST_SILICON_CPU_ONLY=1): never calls Metal gather, 0.0 ULP vs T=1
    monkeypatch.undo()
    mx.set_default_device(mx.cpu)
    layer_cpu = _make_small_qsa_layer(block_topk=8)
    c_cpu_v = QSAKVCache(128, n_kv_heads=2, head_dim=64, index_head_dim=32, compress_ratio=4, kv_mode="q4_quarot")
    c_cpu_s = QSAKVCache(128, n_kv_heads=2, head_dim=64, index_head_dim=32, compress_ratio=4, kv_mode="q4_quarot")
    _ = layer_cpu(x_pre, cache=c_cpu_v)
    _ = layer_cpu(x_pre, cache=c_cpu_s)
    y_cpu_v = layer_cpu(x_ver, cache=c_cpu_v, exact=True)
    y_cpu_s = mx.concatenate([layer_cpu(x_ver[:, j : j + 1], cache=c_cpu_s, exact=True) for j in range(4)], axis=1)
    assert _max_f32_diff(y_cpu_v, y_cpu_s) == 0.0


def test_fs_92i2_part_b_non32b_bf16_select_t1_vs_t5_parity() -> None:
    """Verify non-32b BF16 select() T=1 vs T=5 FP32 score parity & 0 sorted block mismatches on block boundaries."""
    rng = np.random.default_rng(9212)
    for n_blocks, k_top in ((520, 256), (1024, 512), (2048, 512)):
        q = mx.array(rng.standard_normal((1, 4, 5, 128)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
        p = mx.array(rng.standard_normal((1, n_blocks, 128)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
        # 4-token block boundary: row 0 has N-1 valid blocks, rows 1..4 have N valid blocks.
        comp5 = mx.array([[n_blocks - 1, n_blocks, n_blocks, n_blocks, n_blocks]], dtype=mx.int32)
        sc5 = _reference_score_and_mask(q, p, comp5)
        blk5 = mx.sort(fused_qsa_indexer_select_topk_metal(q, p, comp5, k=k_top), axis=-1)
        mx.eval(sc5, blk5)  # guard: allow-eval
        for j in range(5):
            cj = int(comp5[0, j].item())
            sc1 = _reference_score_and_mask(q[:, :, j : j + 1, :], p[:, :cj, :], mx.array([[cj]], dtype=mx.int32))
            blk1 = mx.sort(
                fused_qsa_indexer_select_topk_metal(
                    q[:, :, j : j + 1, :], p[:, :cj, :], mx.array([[cj]], dtype=mx.int32), k=k_top
                ),
                axis=-1,
            )
            mx.eval(sc1, blk1)  # guard: allow-eval
            max_sc_diff = float(mx.max(mx.abs(sc5[0, j, :cj] - sc1[0, 0, :cj])).item())
            assert max_sc_diff <= 1e-6, f"N={n_blocks} j={j} FP32 score drift {max_sc_diff}"
            assert np.array_equal(np.asarray(blk5[0, j]), np.asarray(blk1[0, 0]))


# ---------------------------------------------------------------------------
# 3. `fs-v4ip` Parts A & C: Atomic Rollbacks & Shorter-Snapshot Trailing Unmap
# ---------------------------------------------------------------------------


def test_fs_v4ip_part_a_batch_qsa_append_atomic_rollbacks() -> None:
    """Verify BatchQSAKVCache.append bad position_ids, page-crossing OOM, ring-wrap OOM, and pending hot-seal OOM."""
    rng = np.random.default_rng(4001)
    indexer = Qwen4QSAIndexer(hidden_size=128, n_heads=2, head_dim=32, compress_ratio=4, block_topk=4)
    indexer.set_dtype(mx.bfloat16)

    # (a) Bad position_ids ValueError BEFORE mutating sparse planes, _slot_touched, or _indexer
    pool_a, backend_a = _make_pool(max_phys_pages=128, page_size_bytes=4096)
    with pool_a:
        c_a = BatchQSAKVCache(
            2, 64, n_kv_heads=2, head_dim=64, index_head_dim=32, compress_ratio=4,
            kv_mode="bf16", sparse_pool=pool_a,
        )
        k8 = mx.array(rng.standard_normal((1, 8, 2, 64)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        v8 = mx.array(rng.standard_normal((1, 8, 2, 64)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        ik8 = mx.array(rng.standard_normal((1, 8, 32)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        bad_pos = mx.zeros((1, 99), dtype=mx.int32)
        with pytest.raises(ValueError, match="positions must have shape"):
            c_a.append(k8, v8, ik8, position_ids=bad_pos, indexer=indexer, slot_ids=(0,))
        assert pool_a.allocated_phys_pages == 0
        assert c_a._indexer is None
        assert c_a._sparse is not None and c_a._sparse._slot_touched[0] is False
        assert c_a.offsets == [0, 0]
        assert backend_a.uaf_violations == []
        c_a.close()

    # (b) Page-crossing rotate_pooled OOM (bf16, B=2, 8 -> 24): 0 leaked pages, intact _tail_floor/offsets
    pool_b, backend_b = _make_pool(max_phys_pages=128, page_size_bytes=4096)
    with pool_b:
        c_b = BatchQSAKVCache(
            2, 64, n_kv_heads=2, head_dim=64, index_head_dim=32, compress_ratio=4,
            kv_mode="bf16", index_tail_ring=8, sparse_pool=pool_b,
        )
        k_init = mx.array(rng.standard_normal((2, 8, 2, 64)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        v_init = mx.array(rng.standard_normal((2, 8, 2, 64)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        ik_init = mx.array(rng.standard_normal((2, 8, 32)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        c_b.append(k_init, v_init, ik_init, indexer=indexer)
        pages_before = pool_b.allocated_phys_pages
        assert pages_before > 0
        tf_before = list(c_b._tail_floor)
        ik_before = np.asarray(c_b.index_keys.astype(mx.float32)).copy()  # guard: allow-fp32

        k_add = mx.array(rng.standard_normal((2, 16, 2, 64)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        v_add = mx.array(rng.standard_normal((2, 16, 2, 64)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        ik_add = mx.array(rng.standard_normal((2, 16, 32)).astype(np.float32) * 0.2, dtype=mx.bfloat16)

        orig_rot = indexer.rotate_pooled
        rot_calls = 0

        def _fail_second_rot(*a: Any, **kw: Any):
            nonlocal rot_calls
            rot_calls += 1
            if rot_calls == 2:
                raise MemoryError("synthetic page-crossing rotate_pooled OOM")
            return orig_rot(*a, **kw)

        indexer.rotate_pooled = _fail_second_rot  # type: ignore[method-assign]
        try:
            with pytest.raises(MemoryError, match="page-crossing rotate_pooled OOM"):
                c_b.append(k_add, v_add, ik_add, indexer=indexer)
        finally:
            indexer.rotate_pooled = orig_rot  # type: ignore[method-assign]

        assert pool_b.allocated_phys_pages == pages_before
        assert c_b.offsets == [8, 8]
        assert c_b._tail_floor == tf_before
        mx.eval(c_b.index_keys)  # guard: allow-eval
        assert np.array_equal(np.asarray(c_b.index_keys.astype(mx.float32)), ik_before)  # guard: allow-fp32
        assert backend_b.uaf_violations == []
        c_b.close()

    # (c) Ring-wrap rotate_pooled OOM (q4_quarot + bf16_window, B=2, 44 -> 60): 0.0 ULP rings + 0 leaks
    pool_c, backend_c = _make_pool(max_phys_pages=128, page_size_bytes=4096)
    with pool_c:
        c_c = BatchQSAKVCache(
            2, 128, n_kv_heads=2, head_dim=64, index_head_dim=32, compress_ratio=4,
            kv_mode="q4_quarot", group_size=64, bf16_window=True, n_sinks=8, n_hot=32,
            index_tail_ring=8, sparse_pool=pool_c,
        )
        k44 = mx.array(rng.standard_normal((2, 44, 2, 64)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        v44 = mx.array(rng.standard_normal((2, 44, 2, 64)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        ik44 = mx.array(rng.standard_normal((2, 44, 32)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        c_c.append(k44, v44, ik44, indexer=indexer)
        assert c_c.k_hot_bf16 is not None and c_c.v_hot_bf16 is not None
        mx.eval(c_c.k_hot_bf16, c_c.v_hot_bf16, c_c.index_keys)  # guard: allow-eval
        kh_before = np.asarray(c_c.k_hot_bf16.astype(mx.float32)).copy()  # guard: allow-fp32
        vh_before = np.asarray(c_c.v_hot_bf16.astype(mx.float32)).copy()  # guard: allow-fp32
        ik_before = np.asarray(c_c.index_keys.astype(mx.float32)).copy()  # guard: allow-fp32
        hvs_before = list(c_c._hot_valid_start)
        hve_before = list(c_c._hot_valid_end)
        hse_before = list(c_c._hot_sealed_end)
        tf_before = list(c_c._tail_floor)
        pages_before = pool_c.allocated_phys_pages

        k16 = mx.array(rng.standard_normal((2, 16, 2, 64)).astype(np.float32) * 0.5, dtype=mx.bfloat16)
        v16 = mx.array(rng.standard_normal((2, 16, 2, 64)).astype(np.float32) * 0.5, dtype=mx.bfloat16)
        ik16 = mx.array(rng.standard_normal((2, 16, 32)).astype(np.float32) * 0.5, dtype=mx.bfloat16)

        rot_calls = 0

        def _fail_ring_wrap(*a: Any, **kw: Any):
            nonlocal rot_calls
            rot_calls += 1
            if rot_calls == 2:
                raise MemoryError("synthetic ring-wrap rotate_pooled OOM")
            return orig_rot(*a, **kw)

        indexer.rotate_pooled = _fail_ring_wrap  # type: ignore[method-assign]
        try:
            with pytest.raises(MemoryError, match="ring-wrap rotate_pooled OOM"):
                c_c.append(k16, v16, ik16, indexer=indexer)
        finally:
            indexer.rotate_pooled = orig_rot  # type: ignore[method-assign]

        assert pool_c.allocated_phys_pages == pages_before
        assert c_c.offsets == [44, 44]
        assert c_c._hot_valid_start == hvs_before
        assert c_c._hot_valid_end == hve_before
        assert c_c._hot_sealed_end == hse_before
        assert c_c._tail_floor == tf_before
        mx.eval(c_c.k_hot_bf16, c_c.v_hot_bf16, c_c.index_keys)  # guard: allow-eval
        assert np.array_equal(np.asarray(c_c.k_hot_bf16.astype(mx.float32)), kh_before)  # guard: allow-fp32
        assert np.array_equal(np.asarray(c_c.v_hot_bf16.astype(mx.float32)), vh_before)  # guard: allow-fp32
        assert np.array_equal(np.asarray(c_c.index_keys.astype(mx.float32)), ik_before)  # guard: allow-fp32
        assert backend_c.uaf_violations == []
        c_c.close()

    # (d) Pending deferred hot-seal + append OOM (append_b1 leaves _hot_sealed_end < offset,
    #     then append() flushes hot->quant and OOMs in rotate_pooled) -> full rollback!
    pool_d, backend_d = _make_pool(max_phys_pages=128, page_size_bytes=4096)
    with pool_d:
        c_d = QSAKVCache(
            128, n_kv_heads=2, head_dim=64, index_head_dim=32, compress_ratio=4,
            kv_mode="q4_quarot", group_size=64, bf16_window=True, n_sinks=8, n_hot=32,
            index_tail_ring=8, sparse_pool=pool_d,
        )
        k36 = mx.array(rng.standard_normal((1, 36, 2, 64)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        v36 = mx.array(rng.standard_normal((1, 36, 2, 64)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        ik36 = mx.array(rng.standard_normal((1, 36, 32)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        for t in range(36):
            c_d.append_b1(k36[:, t : t + 1], v36[:, t : t + 1], ik36[:, t : t + 1], indexer)
        # append_b1 sealed sinks [0..8) only; tokens [8..36) are unsealed in k_hot_bf16!
        assert c_d.offsets[0] == 36
        assert c_d._hot_sealed_end[0] == 8
        pages_before_d = pool_d.allocated_phys_pages
        hse_before_d = c_d._hot_sealed_end[0]

        c_d_ref = QSAKVCache(
            128, n_kv_heads=2, head_dim=64, index_head_dim=32, compress_ratio=4,
            kv_mode="q4_quarot", group_size=64, bf16_window=True, n_sinks=8, n_hot=32,
            index_tail_ring=8,
        )
        c_d_ref.append(k36, v36, ik36, indexer=indexer)
        k36_ref, v36_ref = c_d_ref.dequantize_slot_kv((0,), 36)

        k8_d = mx.array(rng.standard_normal((1, 8, 2, 64)).astype(np.float32) * 0.4, dtype=mx.bfloat16)
        v8_d = mx.array(rng.standard_normal((1, 8, 2, 64)).astype(np.float32) * 0.4, dtype=mx.bfloat16)
        ik8_d = mx.array(rng.standard_normal((1, 8, 32)).astype(np.float32) * 0.4, dtype=mx.bfloat16)

        def _fail_d_rot(*a: Any, **kw: Any):
            raise MemoryError("synthetic deferred-seal append OOM")

        indexer.rotate_pooled = _fail_d_rot  # type: ignore[method-assign]
        try:
            with pytest.raises(MemoryError, match="deferred-seal append OOM"):
                c_d.append(k8_d, v8_d, ik8_d, indexer=indexer)
        finally:
            indexer.rotate_pooled = orig_rot  # type: ignore[method-assign]

        assert c_d.offsets[0] == 36
        assert c_d._hot_sealed_end[0] == hse_before_d
        assert pool_d.allocated_phys_pages == pages_before_d
        assert backend_d.uaf_violations == []
        k36_after, v36_after = c_d.dequantize_slot_kv((0,), 36)
        assert _max_f32_diff(k36_ref, k36_after) == 0.0
        assert _max_f32_diff(v36_ref, v36_after) == 0.0
        c_d.close()


def test_fs_v4ip_part_a_standalone_restore_slot_oom_and_shorter_snapshot_unmap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Standalone restore_slot rolls back _indexer_32b OOM with 0 leaks and frees trailing pages on 40 -> 4."""
    monkeypatch.setattr(qsa_mod, "_has_32b_metal_backend", lambda: True)
    rng = np.random.default_rng(4002)
    indexer = Qwen4QSAIndexer(hidden_size=128, n_heads=4, head_dim=128, compress_ratio=4, block_topk=4)
    indexer.set_dtype(mx.bfloat16)

    # (a) Standalone restore_slot OOM in _indexer_32b.restore_slot -> 0 leaked pages, offsets preserved
    pool, backend = _make_pool(max_phys_pages=128, page_size_bytes=4096)
    with pool:
        c = BatchQSAKVCache(
            2, 64, n_kv_heads=2, head_dim=64, index_head_dim=128, compress_ratio=4,
            kv_mode="bf16", indexer_mode="rb2_112_32b", sparse_pool=pool,
        )
        assert c._indexer_32b is not None
        k8 = mx.array(rng.standard_normal((1, 8, 2, 64)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        v8 = mx.array(rng.standard_normal((1, 8, 2, 64)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        ik8 = mx.array(rng.standard_normal((1, 8, 128)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        c.append(k8, v8, ik8, indexer=indexer, slot_ids=(0,))
        snap8 = c.snapshot_slot(0, materialize=True)
        pages_before = pool.allocated_phys_pages
        assert pages_before > 0
        assert c.offsets == [8, 0]

        orig_idx32_restore = c._indexer_32b.restore_slot

        def _oom_idx32(*a: Any, **kw: Any):
            raise MemoryError("synthetic _indexer_32b.restore_slot OOM")

        monkeypatch.setattr(c._indexer_32b, "restore_slot", _oom_idx32)
        with pytest.raises(MemoryError, match="_indexer_32b.restore_slot OOM"):
            c.restore_slot(1, snap8, indexer=indexer)

        assert pool.allocated_phys_pages == pages_before
        assert c.offsets == [8, 0]
        assert backend.uaf_violations == []

        # Also test OOM when overwriting a NON-EMPTY slot (slot 0: 8 -> 16)
        monkeypatch.setattr(c._indexer_32b, "restore_slot", orig_idx32_restore)
        c.restore_slot(1, snap8, indexer=indexer)
        c.append(k8, v8, ik8, indexer=indexer, slot_ids=(1,))
        snap16 = c.snapshot_slot(1, materialize=True)
        k0_orig, v0_orig = c.dequantize_slot_kv((0,), 8)
        pages_before_ov = pool.allocated_phys_pages

        monkeypatch.setattr(c._indexer_32b, "restore_slot", _oom_idx32)
        with pytest.raises(MemoryError, match="_indexer_32b.restore_slot OOM"):
            c.restore_slot(0, snap16, indexer=indexer)

        assert pool.allocated_phys_pages == pages_before_ov
        assert c.offsets[0] == 8
        k0_after, v0_after = c.dequantize_slot_kv((0,), 8)
        assert _max_f32_diff(k0_orig, k0_after) == 0.0
        assert _max_f32_diff(v0_orig, v0_after) == 0.0
        assert backend.uaf_violations == []
        c.close()

    # (b) Shorter-snapshot restore (40 -> 4) frees all stale trailing sparse pages (10 -> 2)!
    pool2, backend2 = _make_pool(max_phys_pages=128, page_size_bytes=4096)
    with pool2:
        # bf16, n_kv=2, hd=128 -> 512 B/tok -> 8 toks/page -> 40 toks = 5 K + 5 V = 10 pages; 4 toks = 2 pages!
        c2 = BatchQSAKVCache(
            1, 64, n_kv_heads=2, head_dim=128, index_head_dim=32, compress_ratio=4,
            kv_mode="bf16", sparse_pool=pool2,
        )
        k40 = mx.array(rng.standard_normal((1, 40, 2, 128)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        v40 = mx.array(rng.standard_normal((1, 40, 2, 128)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        ik40 = mx.array(rng.standard_normal((1, 40, 32)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        c2.append(k40, v40, ik40)
        assert pool2.allocated_phys_pages == 10
        snap4 = c2.snapshot_slot(0, stop=4, materialize=True)
        c2.restore_slot(0, snap4)
        assert c2.offsets[0] == 4
        assert pool2.allocated_phys_pages == 2
        k4_out, v4_out = c2.dequantize_slot_kv((0,), 4)
        assert _max_f32_diff(k4_out, k40[:, :4]) == 0.0
        assert _max_f32_diff(v4_out, v40[:, :4]) == 0.0
        assert backend2.uaf_violations == []
        c2.close()


def test_fs_v4ip_part_a_qwen4_cache_phase2_gdn_ple_atomic_rollback_and_shorter_unmap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Qwen4Cache.restore_slot rolls back QSA + earlier GDN/PLE layers on Phase-2 OOM/KI & frees trailing pages."""
    rng = np.random.default_rng(4003)
    pool, backend = _make_pool(max_phys_pages=128, page_size_bytes=4096)
    with pool:
        pos_buf = SharedPositionsBuffer(2, 64)
        gdn0 = RollingDeltaSlotCache(2, 3, 16, 2, 8, 8, state_mode="fp32")
        gdn1 = RollingDeltaSlotCache(2, 3, 16, 2, 8, 8, state_mode="fp32")
        qsa0 = BatchQSAKVCache(
            2, 64, n_kv_heads=2, head_dim=128, index_head_dim=32, compress_ratio=4,
            kv_mode="bf16", shared_positions=pos_buf, sparse_pool=pool,
        )
        ple0 = PLEState(2, channels=16, state_len=4, context_len=2)
        cache = Qwen4Cache(layers=[gdn0, gdn1, qsa0], ple_states={0: ple0})

        # Populate slot 0 with 40 tokens + non-zero GDN & PLE states; keep slot 1 at 0.0
        k40 = mx.array(rng.standard_normal((1, 40, 2, 128)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        v40 = mx.array(rng.standard_normal((1, 40, 2, 128)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        ik40 = mx.array(rng.standard_normal((1, 40, 32)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        qsa0.append(k40, v40, ik40, slot_ids=(0,))
        gdn0.conv_state[0] = mx.full((3, 16), 1.5, dtype=mx.bfloat16)
        assert gdn0.rec_state is not None and gdn1.rec_state is not None
        gdn0.rec_state[0] = mx.full((2, 8, 8), 2.5, dtype=mx.float32)  # guard: allow-fp32
        gdn1.conv_state[0] = mx.full((3, 16), 3.5, dtype=mx.bfloat16)
        gdn1.rec_state[0] = mx.full((2, 8, 8), 4.5, dtype=mx.float32)  # guard: allow-fp32
        ple0.conv[0] = mx.full((4, 16), 5.0, dtype=mx.bfloat16)
        ple0.prev_tokens[0] = np.array([101, 202], dtype=np.int64)
        mx.eval(gdn0.conv_state, gdn0.rec_state, gdn1.conv_state, gdn1.rec_state, ple0.conv)  # guard: allow-eval

        snap_s0 = cache.snapshot_slot(0, materialize=True)
        pages_before = pool.allocated_phys_pages
        assert pages_before == 10
        assert qsa0.offsets == [40, 0]

        # (a) Phase-2 OOM in gdn1._apply_prepared_restore (AFTER qsa0 and gdn0 already committed!)
        orig_apply = gdn1._apply_prepared_restore

        def _oom_gdn1(*a: Any, **kw: Any):
            raise MemoryError("synthetic Phase-2 GDN OOM")

        monkeypatch.setattr(gdn1, "_apply_prepared_restore", _oom_gdn1)
        with pytest.raises(MemoryError, match="Phase-2 GDN OOM"):
            cache.restore_slot(1, snap_s0)

        # QSA slot 1 AND gdn0 slot 1 MUST both be rolled back atomically (0 leaked pages, 0 split-brain!)
        assert pool.allocated_phys_pages == pages_before
        assert qsa0.offsets == [40, 0]
        mx.eval(gdn0.conv_state, gdn0.rec_state, gdn1.conv_state, gdn1.rec_state, ple0.conv)  # guard: allow-eval
        assert float(mx.max(mx.abs(gdn0.conv_state[1].astype(mx.float32))).item()) == 0.0  # guard: allow-fp32
        assert float(mx.max(mx.abs(gdn0.rec_state[1])).item()) == 0.0
        assert float(mx.max(mx.abs(gdn1.rec_state[1])).item()) == 0.0
        assert float(mx.max(mx.abs(ple0.conv[1].astype(mx.float32))).item()) == 0.0  # guard: allow-fp32
        assert backend.uaf_violations == []

        # (b) Phase-2 KeyboardInterrupt in ple0.restore (AFTER qsa0, gdn0, gdn1 committed!)
        monkeypatch.setattr(gdn1, "_apply_prepared_restore", orig_apply)
        orig_ple_restore = ple0.restore

        def _ki_ple(*a: Any, **kw: Any):
            raise KeyboardInterrupt("synthetic Phase-2 PLE KI")

        monkeypatch.setattr(ple0, "restore", _ki_ple)
        with pytest.raises(KeyboardInterrupt, match="Phase-2 PLE KI"):
            cache.restore_slot(1, snap_s0)

        assert pool.allocated_phys_pages == pages_before
        assert qsa0.offsets == [40, 0]
        mx.eval(gdn0.rec_state, gdn1.rec_state, ple0.conv)  # guard: allow-eval
        assert float(mx.max(mx.abs(gdn0.rec_state[1])).item()) == 0.0
        assert float(mx.max(mx.abs(gdn1.rec_state[1])).item()) == 0.0
        assert float(mx.max(mx.abs(ple0.conv[1].astype(mx.float32))).item()) == 0.0  # guard: allow-fp32
        assert backend.uaf_violations == []

        # (c) Restore succeeds cleanly + shorter restore (40 -> 4) on slot 0 frees stale trailing pages (10 -> 2)
        monkeypatch.setattr(ple0, "restore", orig_ple_restore)
        snap_short = {
            "gdn": snap_s0["gdn"],
            "qsa": {2: qsa0.snapshot_slot(0, stop=4, materialize=True)},
            "ple": snap_s0["ple"],
        }
        cache.restore_slot(0, snap_short)
        assert qsa0.offsets[0] == 4
        assert pool.allocated_phys_pages == 2
        assert backend.uaf_violations == []
        qsa0.close()

    # (d) DeltaSlotCache (B=1) + PLE Phase-2 OOM rolls back DeltaSlotCache + QSA atomically
    pool_b1, backend_b1 = _make_pool(max_phys_pages=128, page_size_bytes=4096)
    with pool_b1:
        d0 = DeltaSlotCache(
            state_mode="fp32",
            conv_state=mx.full((1, 3, 16), 1.0, dtype=mx.bfloat16),
            rec_state=mx.full((1, 2, 8, 8), 2.0, dtype=mx.float32),  # guard: allow-fp32
        )
        q0 = BatchQSAKVCache(
            1, 64, n_kv_heads=2, head_dim=128, index_head_dim=32, compress_ratio=4,
            kv_mode="bf16", sparse_pool=pool_b1,
        )
        p0 = PLEState(1, channels=16, state_len=4, context_len=2)
        c_b1 = Qwen4Cache(layers=[d0, q0], ple_states={0: p0})
        k16 = mx.array(rng.standard_normal((1, 16, 2, 128)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        v16 = mx.array(rng.standard_normal((1, 16, 2, 128)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        ik16 = mx.array(rng.standard_normal((1, 16, 32)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        q0.append(k16, v16, ik16)
        p0.conv[0] = mx.full((4, 16), 7.0, dtype=mx.bfloat16)
        p0.prev_tokens[0] = np.array([11, 22], dtype=np.int64)
        snap_b1 = c_b1.snapshot_slot(0, materialize=True)

        # Reset to distinct live state before failing restore
        q0.reset_slots((0,))
        d0.conv_state = mx.full((1, 3, 16), -3.0, dtype=mx.bfloat16)
        d0.rec_state = mx.full((1, 2, 8, 8), -4.0, dtype=mx.float32)  # guard: allow-fp32
        p0.conv[0] = mx.zeros((4, 16), dtype=mx.bfloat16)
        p0.prev_tokens[0] = np.array([0, 0], dtype=np.int64)
        assert pool_b1.allocated_phys_pages == 0

        monkeypatch.setattr(p0, "restore", lambda *a, **kw: (_ for _ in ()).throw(MemoryError("b1 PLE OOM")))
        with pytest.raises(MemoryError, match="b1 PLE OOM"):
            c_b1.restore_slot(0, snap_b1)
        assert pool_b1.allocated_phys_pages == 0
        assert q0.offsets[0] == 0
        assert d0.conv_state is not None and d0.rec_state is not None
        assert float(mx.max(mx.abs(d0.conv_state.astype(mx.float32) + 3.0)).item()) == 0.0  # guard: allow-fp32
        assert float(mx.max(mx.abs(d0.rec_state + 4.0)).item()) == 0.0
        assert backend_b1.uaf_violations == []
        q0.close()


def test_fs_v4ip_part_a_empty_snapshot_rollback_reactivates_deferred_pages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """n==0 restore_slot rollback with deferred_unmap_low_watermark=1 reactivates live pages (0 reclaim loss)."""
    monkeypatch.setattr(qsa_mod, "_has_32b_metal_backend", lambda: True)
    rng = np.random.default_rng(4011)
    indexer = Qwen4QSAIndexer(hidden_size=128, n_heads=4, head_dim=128, compress_ratio=4, block_topk=4)
    indexer.set_dtype(mx.bfloat16)

    # (a) Standalone BatchQSAKVCache.restore_slot(0, empty_snap) OOM in _indexer_32b.reset_slots
    pool_s, backend_s = _make_pool(
        max_phys_pages=128, page_size_bytes=4096, deferred_unmap_low_watermark=1
    )
    with pool_s:
        c_s = BatchQSAKVCache(
            2, 64, n_kv_heads=2, head_dim=128, index_head_dim=128, compress_ratio=4,
            kv_mode="bf16", indexer_mode="rb2_112_32b", sparse_pool=pool_s,
        )
        assert c_s._indexer_32b is not None and c_s._sparse is not None
        k40 = mx.array(rng.standard_normal((1, 40, 2, 128)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        v40 = mx.array(rng.standard_normal((1, 40, 2, 128)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        ik40 = mx.array(rng.standard_normal((1, 40, 128)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        c_s.append(k40, v40, ik40, indexer=indexer, slot_ids=(0,))
        empty_snap = c_s.snapshot_slot(1, materialize=True)
        assert int(empty_snap.positions.shape[1]) == 0
        pages_before = pool_s.allocated_phys_pages
        assert pages_before == 10
        k_orig, v_orig = c_s.dequantize_slot_kv((0,), 40)

        orig_restore_32b = c_s._indexer_32b.restore_slot

        def _oom_restore_32b(*a: Any, **kw: Any):
            raise MemoryError("synthetic n==0 _indexer_32b OOM")

        monkeypatch.setattr(c_s._indexer_32b, "restore_slot", _oom_restore_32b)
        with pytest.raises(MemoryError, match="n==0 _indexer_32b OOM"):
            c_s.restore_slot(0, empty_snap, indexer=indexer)
        monkeypatch.setattr(c_s._indexer_32b, "restore_slot", orig_restore_32b)

        assert c_s.offsets[0] == 40
        assert pool_s.allocated_phys_pages == pages_before
        assert pool_s._deferred_pages == 0
        for plane in c_s._sparse.planes:
            assert plane._slot_deferred_pages[0] == set()
        assert pool_s.reclaim_deferred_pages() == 0
        assert pool_s.allocated_phys_pages == pages_before
        k_after, v_after = c_s.dequantize_slot_kv((0,), 40)
        assert _max_f32_diff(k_orig, k_after) == 0.0
        assert _max_f32_diff(v_orig, v_after) == 0.0
        assert backend_s.uaf_violations == []
        c_s.close()

    # (b) Qwen4Cache.restore_slot(0, empty_snap) Phase-2 PLE OOM with deferred_unmap_low_watermark=1
    pool_q, backend_q = _make_pool(
        max_phys_pages=128, page_size_bytes=4096, deferred_unmap_low_watermark=1
    )
    with pool_q:
        gdn0 = RollingDeltaSlotCache(2, 3, 16, 2, 8, 8, state_mode="fp32")
        qsa0 = BatchQSAKVCache(
            2, 64, n_kv_heads=2, head_dim=128, index_head_dim=32, compress_ratio=4,
            kv_mode="bf16", sparse_pool=pool_q,
        )
        ple0 = PLEState(2, channels=16, state_len=4, context_len=2)
        cache = Qwen4Cache(layers=[gdn0, qsa0], ple_states={0: ple0})
        assert qsa0._sparse is not None

        k40 = mx.array(rng.standard_normal((1, 40, 2, 128)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        v40 = mx.array(rng.standard_normal((1, 40, 2, 128)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        ik40 = mx.array(rng.standard_normal((1, 40, 32)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        qsa0.append(k40, v40, ik40, slot_ids=(0,))
        gdn0.conv_state[0] = mx.full((3, 16), 2.0, dtype=mx.bfloat16)
        assert gdn0.rec_state is not None
        gdn0.rec_state[0] = mx.full((2, 8, 8), 3.0, dtype=mx.float32)  # guard: allow-fp32
        ple0.conv[0] = mx.full((4, 16), 6.0, dtype=mx.bfloat16)
        ple0.prev_tokens[0] = np.array([7, 8], dtype=np.int64)
        mx.eval(gdn0.conv_state, gdn0.rec_state, ple0.conv)  # guard: allow-eval

        empty_full_snap = cache.snapshot_slot(1, materialize=True)
        pages_before_q = pool_q.allocated_phys_pages
        assert pages_before_q == 10
        k_orig_q, v_orig_q = qsa0.dequantize_slot_kv((0,), 40)

        monkeypatch.setattr(
            ple0, "restore", lambda *a, **kw: (_ for _ in ()).throw(MemoryError("Phase-2 n==0 PLE OOM"))
        )
        with pytest.raises(MemoryError, match="Phase-2 n==0 PLE OOM"):
            cache.restore_slot(0, empty_full_snap)

        assert qsa0.offsets[0] == 40
        assert pool_q.allocated_phys_pages == pages_before_q
        assert pool_q._deferred_pages == 0
        for plane in qsa0._sparse.planes:
            assert plane._slot_deferred_pages[0] == set()
        assert pool_q.reclaim_deferred_pages() == 0
        assert pool_q.allocated_phys_pages == pages_before_q
        k_after_q, v_after_q = qsa0.dequantize_slot_kv((0,), 40)
        assert _max_f32_diff(k_orig_q, k_after_q) == 0.0
        assert _max_f32_diff(v_orig_q, v_after_q) == 0.0
        mx.eval(gdn0.rec_state, ple0.conv)  # guard: allow-eval
        assert float(mx.max(mx.abs(gdn0.rec_state[0] - 3.0)).item()) == 0.0
        assert float(mx.max(mx.abs(ple0.conv[0].astype(mx.float32) - 6.0)).item()) == 0.0  # guard: allow-fp32
        assert backend_q.uaf_violations == []
        qsa0.close()


def test_fs_v4ip_part_c_quantized_kv_cache_attend_uniform_to_ragged_oom(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """QuantizedKVCache.attend uniform->ragged OOM restores row_ends=None, row_hot_lens=None, _last_seal_backup."""
    rng = np.random.default_rng(4004)
    cache = QuantizedKVCache(bits=4, group_size=64, n_sinks=4, n_hot=8)
    k0 = mx.array(rng.standard_normal((2, 2, 16, 64)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    v0 = mx.array(rng.standard_normal((2, 2, 16, 64)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    cache.write(k0, v0)
    assert cache.suffix_offset == 16
    assert cache.row_ends is None
    assert cache.row_hot_lens is None
    sentinel_backup = ("sentinel_backup_state",)
    cache._last_seal_backup = sentinel_backup  # type: ignore[assignment]

    def _boom_append_ragged(*a: Any, **kw: Any):
        raise MemoryError("synthetic append_ragged OOM")

    monkeypatch.setattr(cache, "append_ragged", _boom_append_ragged)
    q = mx.array(rng.standard_normal((2, 4, 4, 64)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    k1 = mx.array(rng.standard_normal((2, 2, 4, 64)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    v1 = mx.array(rng.standard_normal((2, 2, 4, 64)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    with pytest.raises(MemoryError, match="append_ragged OOM"):
        cache.attend(q, k1, v1, scale=64**-0.5, valid_lengths=[4, 2])

    assert cache.row_ends is None
    assert cache.row_hot_lens is None
    assert cache._last_seal_backup is sentinel_backup


# ---------------------------------------------------------------------------
# 4. `fs-b2yn` Part B: 1-Col Broadcast Mask & QuantizedKVCache Prefill NaN Isolation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("s_len", [1, 4])
@pytest.mark.parametrize("mask_kind", ["bool", "additive"])
def test_fs_b2yn_part_b_growing_kv_cache_1col_broadcast_mask_shared_prefix(
    s_len: int,
    mask_kind: str,
) -> None:
    """GrowingKVCache.attend with attached shared_prefix handles shape[-1]==1 masks without 0-width crash."""
    rng = np.random.default_rng(2020 + s_len + len(mask_kind))
    b, h_q, h_kv, d, pre_len = 2, 4, 2, 64, 8
    kp = mx.array(rng.standard_normal((1, h_kv, pre_len, d)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    vp = mx.array(rng.standard_normal((1, h_kv, pre_len, d)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    q = mx.array(rng.standard_normal((b, h_q, s_len, d)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    k = mx.array(rng.standard_normal((b, h_kv, s_len, d)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    v = mx.array(rng.standard_normal((b, h_kv, s_len, d)).astype(np.float32) * 0.2, dtype=mx.bfloat16)

    pre_cache = GrowingKVCache()
    pre_cache.update_and_fetch(kp, vp)
    c_1col = GrowingKVCache()
    c_1col.attach_shared_prefix(pre_cache)
    c_full = GrowingKVCache()
    c_full.attach_shared_prefix(pre_cache)

    if mask_kind == "bool":
        m_1col = mx.array([[[[True]] * s_len], [[[True]] * s_len]], dtype=mx.bool_)
        m_1col = m_1col.reshape(b, 1, s_len, 1)
        m_full = mx.broadcast_to(m_1col, (b, 1, s_len, pre_len + s_len))
    else:
        m_1col = mx.zeros((b, 1, s_len, 1), dtype=mx.bfloat16)
        m_full = mx.zeros((b, 1, s_len, pre_len + s_len), dtype=mx.bfloat16)

    out_1col = c_1col.attend(q, k, v, scale=d**-0.5, mask=m_1col)
    out_full = c_full.attend(q, k, v, scale=d**-0.5, mask=m_full)
    assert not bool(mx.any(mx.isnan(out_1col)).item())
    assert _max_f32_diff(out_1col, out_full) == 0.0


@pytest.mark.parametrize("kv_mode", ["bf16", "q4_quarot"])
@pytest.mark.parametrize("regime", ["dense", "sparse"])
@pytest.mark.parametrize("mask_kind", ["bool", "additive"])
def test_fs_b2yn_part_b_qsa_slice_mask_1col_broadcast_shared_prefix(
    kv_mode: str,
    regime: str,
    mask_kind: str,
) -> None:
    """Qwen4SparseAttention._slice_mask preserves shape[-1]==1 masks with shared_prefix across dense & sparse."""
    rng = np.random.default_rng(2025 + len(kv_mode) + len(regime) + len(mask_kind))
    block_topk = 8 if regime == "dense" else 2
    layer = _make_small_qsa_layer(block_topk=block_topk)
    l_sys, l_suf = 16, 4
    x_sys = mx.array(rng.standard_normal((1, l_sys, 128)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    x_suf = mx.array(rng.standard_normal((2, l_suf, 128)).astype(np.float32) * 0.2, dtype=mx.bfloat16)

    pre = QSAKVCache(64, n_kv_heads=2, head_dim=64, index_head_dim=32, compress_ratio=4, kv_mode=kv_mode)
    _ = layer(x_sys, cache=pre)
    sp = pre.snapshot_slot(0, materialize=True)

    c_1col = BatchQSAKVCache(2, 64, n_kv_heads=2, head_dim=64, index_head_dim=32, compress_ratio=4, kv_mode=kv_mode)
    c_1col.attach_shared_prefix(sp)
    c_full = BatchQSAKVCache(2, 64, n_kv_heads=2, head_dim=64, index_head_dim=32, compress_ratio=4, kv_mode=kv_mode)
    c_full.attach_shared_prefix(sp)

    if mask_kind == "bool":
        m_1col = mx.ones((2, 1, l_suf, 1), dtype=mx.bool_)
        m_full = mx.ones((2, 1, l_suf, l_sys + l_suf), dtype=mx.bool_)
    else:
        m_1col = mx.zeros((2, 1, l_suf, 1), dtype=mx.bfloat16)
        m_full = mx.zeros((2, 1, l_suf, l_sys + l_suf), dtype=mx.bfloat16)

    y_1col = layer(x_suf, mask=m_1col, cache=c_1col)
    y_full = layer(x_suf, mask=m_full, cache=c_full)
    assert not bool(mx.any(mx.isnan(y_1col)).item())
    assert _max_f32_diff(y_1col, y_full) == 0.0


def test_fs_b2yn_part_b_quantized_kv_cache_prefill_nan_isolation_and_active_propagation() -> None:
    """QuantizedKVCache.attend prefill isolates NaN in valid_pf=False cols while preserving active-col NaN."""
    rng = np.random.default_rng(2030)
    b, h_q, h_kv, s_len, d = 2, 4, 2, 4, 64
    q = mx.array(rng.standard_normal((b, h_q, s_len, d)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    k = mx.array(rng.standard_normal((b, h_kv, s_len, d)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    v = mx.array(rng.standard_normal((b, h_kv, s_len, d)).astype(np.float32) * 0.2, dtype=mx.bfloat16)

    # Force prefill path (`s_len > max_fused_q_len`) with `row_ends = [2, 4]`
    c_nan = QuantizedKVCache(bits=8, group_size=64, max_fused_q_len=1)
    c_ref = QuantizedKVCache(bits=8, group_size=64, max_fused_q_len=1)

    m_pad_nan_np = np.zeros((b, 1, s_len, s_len), dtype=np.float32)
    m_pad_nan_np[0, :, :, 2:4] = np.nan  # NaN ONLY in masked-out padding columns [2, 3] of row 0!
    m_clean_np = np.zeros((b, 1, s_len, s_len), dtype=np.float32)

    out_nan = c_nan.attend(
        q, k, v, scale=d**-0.5, mask=mx.array(m_pad_nan_np, dtype=mx.bfloat16), row_ends=[2, 4]
    )
    out_ref = c_ref.attend(
        q, k, v, scale=d**-0.5, mask=mx.array(m_clean_np, dtype=mx.bfloat16), row_ends=[2, 4]
    )
    mx.eval(out_nan, out_ref)  # guard: allow-eval
    assert not bool(mx.any(mx.isnan(out_nan[0])).item())
    assert not bool(mx.any(mx.isnan(out_nan[1])).item())
    assert _max_f32_diff(out_nan, out_ref) == 0.0

    # Active-column NaN (col 0 of row 0 where valid_pf=True) MUST still propagate NaN!
    c_act = QuantizedKVCache(bits=8, group_size=64, max_fused_q_len=1)
    m_act_nan_np = np.zeros((b, 1, s_len, s_len), dtype=np.float32)
    m_act_nan_np[0, :, :, 0] = np.nan
    out_act = c_act.attend(
        q, k, v, scale=d**-0.5, mask=mx.array(m_act_nan_np, dtype=mx.bfloat16), row_ends=[2, 4]
    )
    mx.eval(out_act)  # guard: allow-eval
    assert bool(mx.all(mx.isnan(out_act[0])).item())
    assert not bool(mx.any(mx.isnan(out_act[1])).item())

    # All-masked row (`row_ends=[0, 4]`) with finite float mask MUST return exact 0.0 (NOT NaN!)
    # in BOTH non-chunked and batch-chunked prefill paths, while active row 1 matches reference!
    for chunk_bytes in (1 << 24, 1):
        c_zero = QuantizedKVCache(
            bits=8,
            group_size=64,
            max_fused_q_len=1,
            dequant_eval_token_threshold=1,
            dequant_batch_chunk_bytes=chunk_bytes,
        )
        c_row1 = QuantizedKVCache(bits=8, group_size=64, max_fused_q_len=1)
        m_fin = mx.zeros((b, 1, s_len, s_len), dtype=mx.bfloat16)
        out_zero = c_zero.attend(q, k, v, scale=d**-0.5, mask=m_fin, row_ends=[0, 4])
        out_r1 = c_row1.attend(
            q[1:2], k[1:2], v[1:2], scale=d**-0.5, mask=m_fin[1:2], row_ends=[4]
        )
        mx.eval(out_zero, out_r1)  # guard: allow-eval
        assert not bool(mx.any(mx.isnan(out_zero[0])).item())
        assert float(mx.max(mx.abs(out_zero[0].astype(mx.float32))).item()) == 0.0  # guard: allow-fp32
        assert _max_f32_diff(out_zero[1:2], out_r1) == 0.0

        # NaN in masked-out row 0 cols (`row_ends=[0, 4]`) is isolated -> row 0 == 0.0;
        # NaN in active row 1 col 0 still propagates -> row 1 == NaN!
        c_z_nan = QuantizedKVCache(
            bits=8,
            group_size=64,
            max_fused_q_len=1,
            dequant_eval_token_threshold=1,
            dequant_batch_chunk_bytes=chunk_bytes,
        )
        m_z_nan_np = np.zeros((b, 1, s_len, s_len), dtype=np.float32)
        m_z_nan_np[0, :, :, :] = np.nan
        m_z_nan_np[1, :, :, 0] = np.nan
        out_z_nan = c_z_nan.attend(
            q, k, v, scale=d**-0.5, mask=mx.array(m_z_nan_np, dtype=mx.bfloat16), row_ends=[0, 4]
        )
        mx.eval(out_z_nan)  # guard: allow-eval
        assert not bool(mx.any(mx.isnan(out_z_nan[0])).item())
        assert float(mx.max(mx.abs(out_z_nan[0].astype(mx.float32))).item()) == 0.0  # guard: allow-fp32
        assert bool(mx.all(mx.isnan(out_z_nan[1])).item())


# ---------------------------------------------------------------------------
# 5. `fs-o0x6` Part A #3: `estimate_resident_model_bytes` Pool-Only Store Parity
# ---------------------------------------------------------------------------


def test_fs_o0x6_part_a3_estimate_resident_model_bytes_pool_only_cold_store_parity() -> None:
    """Pass 3 accounts pool-only OmxXortColdLayerStore when adapter.resident_cold_nbytes < store.resident_cold_nbytes."""
    mib = 1 << 20
    hot_bytes = 100 * mib
    cold_bytes = 500 * mib

    class _FakeAdapter:
        is_omx_xort = True

        def __init__(self, resident_nbytes: int, resident_cold_nbytes: int) -> None:
            self.resident_nbytes = resident_nbytes
            self.resident_cold_nbytes = resident_cold_nbytes
            self._offload = None

        def parameters(self) -> dict[str, Any]:
            return {}

    class _FakeColdStore:
        def __init__(self, adapter: _FakeAdapter, resident_cold_nbytes: int) -> None:
            self._adapter_ref = weakref.ref(adapter)
            self.resident_cold_nbytes = resident_cold_nbytes

    class _FakeMoe:
        def __init__(self, adapter: _FakeAdapter) -> None:
            self.switch_mlp = adapter

        def parameters(self) -> dict[str, Any]:
            return {}

    class _FakeLayer:
        def __init__(self, adapter: _FakeAdapter) -> None:
            self.mlp = _FakeMoe(adapter)

        def parameters(self) -> dict[str, Any]:
            return {}

    class _FakeModel:
        def __init__(self, adapter: _FakeAdapter, store: _FakeColdStore) -> None:
            self.layers = [_FakeLayer(adapter)]
            self._expert_offload_pool = SimpleNamespace(layers={0: store})

        def parameters(self) -> dict[str, Any]:
            return {}

    # Case 1: Hot-only adapter (100 MiB, resident_cold_nbytes=0) + pool-only store (500 MiB) -> 600 MiB!
    ad_hot_only = _FakeAdapter(resident_nbytes=hot_bytes, resident_cold_nbytes=0)
    st_pool = _FakeColdStore(ad_hot_only, resident_cold_nbytes=cold_bytes)
    m_split = _FakeModel(ad_hot_only, st_pool)
    est_bytes = estimate_resident_model_bytes(m_split)
    roll_gib = _estimate_resident_weight_gib(m_split)
    assert est_bytes == hot_bytes + cold_bytes
    assert roll_gib is not None
    assert int(round(float(roll_gib) * float(1 << 30))) == est_bytes

    # Case 2: Adapter already includes cold bytes (600 MiB, resident_cold_nbytes=500 MiB) -> 600 MiB (no double count!)
    ad_inclusive = _FakeAdapter(resident_nbytes=hot_bytes + cold_bytes, resident_cold_nbytes=cold_bytes)
    st_linked = _FakeColdStore(ad_inclusive, resident_cold_nbytes=cold_bytes)
    m_incl = _FakeModel(ad_inclusive, st_linked)
    est_incl = estimate_resident_model_bytes(m_incl)
    roll_incl = _estimate_resident_weight_gib(m_incl)
    assert est_incl == hot_bytes + cold_bytes
    assert roll_incl is not None
    assert int(round(float(roll_incl) * float(1 << 30))) == est_incl
