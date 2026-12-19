"""Pure-CPU unit tests for `fs-oaht` Part A (FP32 Split-K `o_part`) & Part B (`RollingHybridCache.close`)."""

from __future__ import annotations

from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from fast_qwen3 import Qwen3Config
from fast_qwen3 import rolling as q3r
from fast_qwen3.rolling import RollingHybridCache, attend_rolling_flash_decode
from fast_shared.sparse_kv import (
    DEFAULT_SLAB_PAGES,
    SPARSE_PAGE_SIZE_BYTES,
    SparseKvPagePool,
)


def _bf16_round_f64(x: np.ndarray) -> np.ndarray:
    """Exact round-to-nearest-even BF16 conversion via uint32 bit manipulation."""
    f32 = np.asarray(x, dtype=np.float32)
    u32 = f32.view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = u32 + np.uint32(0x7FFF) + lsb
    return (rounded & np.uint32(0xFFFF0000)).view(np.float32).astype(np.float64)


def test_splitk_msl_and_python_o_part_fp32_contract() -> None:
    """Verify Split-K pass1 writes FP32 `o_part`, pass2 reads FP32 directly, and scratch <= 2 MiB."""
    assert "o_part[po_base + j] = 0.0f;" in q3r._FLASH_DECODE_SPLIT_P1_SRC
    assert "o_part[po_base + j] = o_acc[j] * inv_ls;" in q3r._FLASH_DECODE_SPLIT_P1_SRC
    assert "o_part[po_base + j] = T(" not in q3r._FLASH_DECODE_SPLIT_P1_SRC
    assert "o_acc[j] += o_part[s_off + j] * sw;" in q3r._FLASH_DECODE_SPLIT_P2_SRC

    # Capture exact Split-K pass1/pass2 arguments across Qwen3.5-9B B=1..8 without invoking GPU.
    captured: list[dict[str, Any]] = []

    def _fake_p1(**kw: Any) -> tuple[mx.array, mx.array]:
        captured.append({"stage": "p1", "output_dtypes": list(kw["output_dtypes"]), "output_shapes": list(kw["output_shapes"])})
        s0, s1 = kw["output_shapes"]
        d0, d1 = kw["output_dtypes"]
        return mx.zeros(s0, dtype=d0), mx.zeros(s1, dtype=d1)

    def _fake_p2(**kw: Any) -> tuple[mx.array]:
        o_part, ml_part, _ = kw["inputs"]
        captured.append(
            {
                "stage": "p2",
                "o_part_dtype": o_part.dtype,
                "o_part_nbytes": int(o_part.nbytes),
                "ml_part_dtype": ml_part.dtype,
                "output_dtypes": list(kw["output_dtypes"]),
            }
        )
        return (mx.zeros(kw["output_shapes"][0], dtype=kw["output_dtypes"][0]),)

    orig_can = q3r._can_use_flash_decode_metal
    orig_get = q3r._get_flash_decode_kernels
    try:
        q3r._can_use_flash_decode_metal = lambda dt, n_q, n_kv, hd, s_q=1: True  # type: ignore[assignment]
        q3r._get_flash_decode_kernels = lambda: {"1pass": None, "split_p1": _fake_p1, "split_p2": _fake_p2}  # type: ignore[assignment]
        n_q, n_kv, hd, cap = 16, 4, 256, 1024
        for b_act in (1, 2, 4, 8):
            captured.clear()
            q = mx.zeros((b_act, n_q, 1, hd), dtype=mx.bfloat16)
            k_buf = mx.zeros((b_act, cap, n_kv, hd), dtype=mx.bfloat16)
            v_buf = mx.zeros((b_act, cap, n_kv, hd), dtype=mx.bfloat16)
            slots = mx.arange(b_act, dtype=mx.int32)
            vlens = mx.full((b_act,), cap, dtype=mx.int32)
            out = attend_rolling_flash_decode(
                q, k_buf, v_buf, slots, vlens, scale=hd**-0.5, max_valid=cap
            )
            assert out.dtype == mx.bfloat16
            assert len(captured) == 2
            assert captured[0]["output_dtypes"] == [mx.float32, mx.float32]
            assert captured[1]["o_part_dtype"] == mx.float32
            assert captured[1]["ml_part_dtype"] == mx.float32
            assert captured[1]["output_dtypes"] == [mx.bfloat16]
            assert captured[1]["o_part_nbytes"] <= 2 * 1024 * 1024
    finally:
        q3r._can_use_flash_decode_metal = orig_can
        q3r._get_flash_decode_kernels = orig_get


def test_splitk_bf16_kappa_cliff_witness_vs_fp32_intermediate_and_fallback() -> None:
    """Reproduce `fs-a0y6` exact 0.500 BF16 `o_part` cancellation cliff vs <= 1 BF16 ULP in FP32."""
    # Exact opposite-sign split witness: split 0 mean = +257.0, split 1 mean = -251.0, equal weights 0.5.
    # True FP64 sum = 0.5*(+257.0) + 0.5*(-251.0) = +3.0 (exact in BF16; 1 BF16 ULP at 3.0 is 0.015625).
    o0 = np.array([257.0], dtype=np.float64)
    o1 = np.array([-251.0], dtype=np.float64)
    true_f64 = 0.5 * o0 + 0.5 * o1
    assert float(true_f64[0]) == 3.0

    # Buggy BF16 o_part truncates +257.0 -> +256.0 before merging -> 0.5*(256 - 251) = 2.5 -> 0.500 error!
    bf16_merge_err = abs(float(_bf16_round_f64(0.5 * _bf16_round_f64(o0) + 0.5 * _bf16_round_f64(o1))[0] - true_f64[0]))
    assert bf16_merge_err == pytest.approx(0.5, abs=0.0)

    # Fixed FP32 o_part preserves +257.0 and -251.0 exactly before merging -> 0.0 error!
    fp32_merge_err = abs(float(_bf16_round_f64(0.5 * o0.astype(np.float32) + 0.5 * o1.astype(np.float32))[0] - true_f64[0]))
    assert fp32_merge_err == 0.0

    # Verify `attend_rolling_flash_decode` on this exact opposite-sign split geometry in CPU fallback.
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        b_act, n_q, n_kv, hd, cap = 4, 4, 1, 64, 128
        # Equal dot products (k = 0 -> uniform softmax weights across all 128 tokens):
        # First 64 tokens have V = +257.0 (constructed via alternating +258.0/+256.0 exact in BF16 -> mean +257.0),
        # Last 64 tokens have V = -251.0 (alternating -252.0/-250.0 exact in BF16 -> mean -251.0).
        k_np = np.zeros((b_act, cap, n_kv, hd), dtype=np.float32)
        v_np = np.zeros((b_act, cap, n_kv, hd), dtype=np.float32)
        v_np[:, 0:64:2, :, :] = 258.0
        v_np[:, 1:64:2, :, :] = 256.0
        v_np[:, 64:128:2, :, :] = -252.0
        v_np[:, 65:128:2, :, :] = -250.0
        q = mx.zeros((b_act, n_q, 1, hd), dtype=mx.bfloat16)
        k_buf = mx.array(k_np, dtype=mx.bfloat16)
        v_buf = mx.array(v_np, dtype=mx.bfloat16)
        out = attend_rolling_flash_decode(
            q,
            k_buf,
            v_buf,
            mx.arange(b_act, dtype=mx.int32),
            mx.full((b_act,), cap, dtype=mx.int32),
            scale=hd**-0.5,
            max_valid=cap,
            force_splits=2,
            use_kernel=False,
        )
        mx.eval(out)
        err = float(np.max(np.abs(np.asarray(out.astype(mx.float32), dtype=np.float64) - 3.0)))
        assert err <= 0.0625
    finally:
        mx.set_default_device(prev)


class _MlxMockSparseBackend:
    """Mock placement-sparse backend backed by CPU MLX arrays for `RollingHybridCache.close()` testing."""

    def __init__(self, *, page_size_bytes: int = SPARSE_PAGE_SIZE_BYTES) -> None:
        self._page_size_bytes = int(page_size_bytes)
        self._next_ctx = 1
        self._ctxs: dict[int, dict[str, Any]] = {}
        self.events: list[tuple[Any, ...]] = []
        self.sync_calls = 0
        self.fence_batch_totals: list[int] = []
        self._cur_fence_unmapped = 0
        self.mapped_at_destroy: dict[int, int] = {}

    def create_ctx(self, max_phys_pages: int, slab_pages: int = DEFAULT_SLAB_PAGES) -> int:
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
        c = self._ctxs[ctx_ptr]
        self.mapped_at_destroy[ctx_ptr] = sum(len(vb["v2p"]) for vb in c["vbufs"].values())
        c["destroyed"] = True
        c["allocated_slabs"].clear()
        self.events.append(("destroy_ctx", int(ctx_ptr), self.mapped_at_destroy[ctx_ptr]))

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
        return sum(min(sp, max(0, c["max_phys_pages"] - s * sp)) for s in c["allocated_slabs"]) * self._page_size_bytes

    def release_slab(self, ctx_ptr: int, slab_id: int, sync_reclaim: bool) -> None:
        self._ctxs[ctx_ptr]["allocated_slabs"].discard(int(slab_id))

    def sweep_reclaims(self, ctx_ptr: int, sync_wait: bool) -> int:
        return 0

    def synchronize_gpu(self) -> None:
        self.sync_calls += 1
        self.events.append(("synchronize_gpu",))

    def alloc_virtual_buffer(self, ctx_ptr: int, n_pages: int) -> tuple[int, int, int]:
        c = self._ctxs[ctx_ptr]
        bid = c["next_buf"]
        c["next_buf"] += 1
        c["vbufs"][bid] = {"n_pages": int(n_pages), "v2p": {}}
        return bid, 0, 0x300000 + bid * 0x1000

    def release_virtual_buffer(self, ctx_ptr: int, buf_id: int) -> None:
        self._ctxs[ctx_ptr]["vbufs"].pop(int(buf_id), None)
        self.events.append(("release_virtual_buffer", int(buf_id)))

    def map_pages(self, ctx_ptr: int, buf_id: int, vp: Sequence[int], pp: Sequence[int], sync_mode: int) -> None:
        c = self._ctxs[ctx_ptr]
        vb = c["vbufs"][int(buf_id)]
        sp = c["slab_pages"]
        for v, p in zip(vp, pp):
            c["allocated_slabs"].add(int(p) // sp)
            vb["v2p"][int(v)] = int(p)

    def commit_map_fence(self, ctx_ptr: int) -> None:
        if self._cur_fence_unmapped > 0:
            self.fence_batch_totals.append(self._cur_fence_unmapped)
            self._cur_fence_unmapped = 0
        self.events.append(("commit_map_fence",))

    def begin_unmap_fence(self, ctx_ptr: int) -> None:
        self._cur_fence_unmapped = 0
        self.events.append(("begin_unmap_fence",))

    def unmap_pages(self, ctx_ptr: int, buf_id: int, vp: Sequence[int], sync_mode: int) -> None:
        vb = self._ctxs[ctx_ptr]["vbufs"][int(buf_id)]
        for v in vp:
            vb["v2p"].pop(int(v), None)
        self._cur_fence_unmapped += len(vp)
        if sync_mode != 2:
            self.fence_batch_totals.append(self._cur_fence_unmapped)
            self._cur_fence_unmapped = 0
        self.events.append(("unmap_pages", int(buf_id), len(vp), int(sync_mode)))

    def wrap_sparse_buffer(self, ctx_ptr: int, buf_id: int, shape: Sequence[int], dtype_name: str) -> mx.array:
        return mx.zeros(tuple(int(d) for d in shape), dtype=mx.bfloat16)

    def alias_fence(self, ctx_ptr: int, a: mx.array, b: mx.array) -> tuple[mx.array, mx.array]:
        return a, b

    def alias_fence_eager(self, ctx_ptr: int) -> None:
        pass

    def zero_pages(
        self, k_dst: mx.array, v_dst: mx.array, vpages: Sequence[int], page_size_bytes: int, *, single_buffer: bool = False
    ) -> tuple[mx.array, mx.array]:
        return k_dst, v_dst


def _fake_qwen3_model_8_full_layers() -> Any:
    cfg = Qwen3Config(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=32,
        num_attention_heads=16,
        num_key_value_heads=4,
        head_dim=256,
        vocab_size=128,
        tie_word_embeddings=True,
        full_attention_interval=4,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        mtp_num_hidden_layers=0,
    )
    conv_dim = 2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim + cfg.linear_num_value_heads * cfg.linear_value_head_dim
    layers = [
        SimpleNamespace(
            is_linear=(cfg.layer_types[i] == "linear_attention"),
            linear_attn=SimpleNamespace(
                conv_k=cfg.linear_conv_kernel_dim,
                conv_dim=conv_dim,
                num_v_heads=cfg.linear_num_value_heads,
                head_v_dim=cfg.linear_value_head_dim,
                head_k_dim=cfg.linear_key_head_dim,
            ),
            self_attn=SimpleNamespace(
                num_kv_heads=cfg.num_key_value_heads,
                head_dim=cfg.head_dim,
            ),
        )
        for i in range(cfg.num_hidden_layers)
    ]
    return SimpleNamespace(cfg=cfg, layers=layers)


def test_rolling_hybrid_cache_close_drains_owned_and_shared_pools_in_bounded_chunks() -> None:
    """`RollingHybridCache.close()` drains 8 full-attn layers x 16 aliased slots in bounded synced batches."""
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        model = _fake_qwen3_model_8_full_layers()

        # 1. Owned pool (`_owns_sparse_pool=True`) with deferred + aliased pages across 8 full-attn layers.
        backend = _MlxMockSparseBackend()
        chunk_limit = 32
        pool = SparseKvPagePool(
            max_phys_pages=512,
            slab_pages=32,
            keep_warm_slabs=0,
            deferred_unmap_low_watermark=0,
            close_unmap_chunk_pages=chunk_limit,
            backend=backend,
        )
        ctx_id = pool._ctx
        cache = RollingHybridCache(
            model,
            b_slots=16,
            cap=64,
            gdn_state_mode="fp32",
            use_placement_sparse=True,
            sparse_pool=pool,
        )
        cache._owns_sparse_pool = True

        # Map 32 tokens (4 K + 4 V = 8 pages) on slot 0, alias onto slots 1..15 across all 8 full-attn layers!
        cache.ensure_sparse_pages_for_step([0], [0], 32)
        for sid in range(1, 16):
            cache.alias_prefix_from_slot(0, sid, 32)
        # Total virtual mappings = 8 layers * 16 slots * 8 pages = 1024; unique physical = 8 * 8 = 64.
        assert pool.allocated_phys_pages == 64

        backend.events.clear()
        backend.fence_batch_totals.clear()
        backend.sync_calls = 0

        cache.close()

        assert pool.closed is True
        assert pool.close_drain_ok is True
        assert not any(event[0] == "release_virtual_buffer" for event in backend.events)
        assert pool.allocated_phys_pages == 0
        assert pool.deferred_phys_pages == 0
        assert backend.mapped_at_destroy[ctx_id] == 0
        assert sum(backend.fence_batch_totals) == 1024
        assert max(backend.fence_batch_totals) <= chunk_limit
        assert backend.sync_calls >= 1024 // chunk_limit

        # 2. Caller-owned shared pool (`_owns_sparse_pool=False`): closing cache_a preserves cache_b!
        backend2 = _MlxMockSparseBackend()
        shared_pool = SparseKvPagePool(
            max_phys_pages=512,
            slab_pages=32,
            keep_warm_slabs=0,
            close_unmap_chunk_pages=16,
            backend=backend2,
        )
        cache_a = RollingHybridCache(
            model, b_slots=4, cap=32, gdn_state_mode="fp32", use_placement_sparse=True, sparse_pool=shared_pool
        )
        cache_b = RollingHybridCache(
            model, b_slots=2, cap=32, gdn_state_mode="fp32", use_placement_sparse=True, sparse_pool=shared_pool
        )
        cache_a.ensure_sparse_pages_for_step([0, 1, 2, 3], [0, 0, 0, 0], 16)  # 8 * 4 * 4 = 128 phys pages
        cache_b.ensure_sparse_pages_for_step([0], [0], 16)  # 8 * 1 * 4 = 32 phys pages
        assert shared_pool.allocated_phys_pages == 160

        backend2.fence_batch_totals.clear()
        backend2.sync_calls = 0
        cache_a.close()
        assert shared_pool.closed is False
        assert shared_pool.allocated_phys_pages == 32
        assert sum(backend2.fence_batch_totals) == 128
        assert max(backend2.fence_batch_totals) <= 16
        assert backend2.sync_calls >= 8

        cache_b.ensure_sparse_pages_for_step([1], [0], 16)
        assert shared_pool.allocated_phys_pages == 64
        cache_b.close()
        assert shared_pool.allocated_phys_pages == 0
        shared_pool.close()
        assert shared_pool.closed is True
    finally:
        mx.set_default_device(prev)
