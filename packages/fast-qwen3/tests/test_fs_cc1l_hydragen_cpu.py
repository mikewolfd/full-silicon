"""Pure-CPU tests for `fs-cc1l` Sawtooth-Hyperbolic crossover, FP32 merge guard, and Hydragen dispatch."""

from __future__ import annotations

from typing import Any

import mlx.core as mx
import numpy as np
import pytest

import fast_shared
from fast_shared import (
    hydragen_prefix_crossover_len,
    merge_attention_lse_log2,
    should_use_hydragen_prefix_split,
)
from fast_qwen3 import rolling as q3r
from fast_qwen3.rolling import RollingKVCache, attend_hydragen_prefix_or_suffix
from fast_shared.sparse_kv import SparseKvPagePool


def test_sawtooth_hyperbolic_crossover_law_and_exports() -> None:
    """Verify `fs-a0y6` Part A2 Sawtooth-Hyperbolic law, mandatory B=1 bypass, and B=4k+1 sawtooth jumps."""
    assert hasattr(fast_shared, "hydragen_prefix_crossover_len")
    assert hasattr(fast_shared, "should_use_hydragen_prefix_split")

    # Mandatory B=1 bypass for both dense and aliased.
    assert hydragen_prefix_crossover_len(1, alpha_slc=1.0) is None
    assert hydragen_prefix_crossover_len(1, alpha_slc=1.4) is None
    assert should_use_hydragen_prefix_split(1, 16384, aliased=False) is False
    assert should_use_hydragen_prefix_split(1, 16384, aliased=True) is False
    assert should_use_hydragen_prefix_split(0, 16384, aliased=False) is False

    # Dense / static (`alpha_slc=1.0`, `c0=768`, `G_tg=4`, `min=128`):
    assert hydragen_prefix_crossover_len(2) == 768
    assert hydragen_prefix_crossover_len(3) == 384
    assert hydragen_prefix_crossover_len(4) == 256
    assert hydragen_prefix_crossover_len(5) == 256
    assert hydragen_prefix_crossover_len(8) == 128
    assert hydragen_prefix_crossover_len(16) == 128
    assert should_use_hydragen_prefix_split(4, 255, aliased=False) is False
    assert should_use_hydragen_prefix_split(4, 256, aliased=False) is True
    assert should_use_hydragen_prefix_split(16, 127, aliased=False) is False
    assert should_use_hydragen_prefix_split(16, 128, aliased=False) is True

    # Aliased inside SLC (`alpha_slc=1.4`): B=2 predicts 1792 & proved sawtooth jump at B=4k+1!
    l_b2 = hydragen_prefix_crossover_len(2, alpha_slc=1.4, min_prefix_tokens=128)
    l_b4 = hydragen_prefix_crossover_len(4, alpha_slc=1.4, min_prefix_tokens=128)
    l_b5 = hydragen_prefix_crossover_len(5, alpha_slc=1.4, min_prefix_tokens=128)
    l_b8 = hydragen_prefix_crossover_len(8, alpha_slc=1.4, min_prefix_tokens=128)
    l_b9 = hydragen_prefix_crossover_len(9, alpha_slc=1.4, min_prefix_tokens=128)
    assert l_b2 == 1792
    # Exact rational 768 / (3 / 1.5 - 1) == 768 must not overshoot to 769 via IEEE-754 noise.
    assert hydragen_prefix_crossover_len(3, alpha_slc=1.5, min_prefix_tokens=128) == 768
    assert "attend_hydragen_prefix_or_suffix" in q3r.__all__
    assert l_b4 is not None and l_b5 is not None and l_b5 > l_b4  # B=5 > B=4 sawtooth jump!
    assert l_b8 is not None and l_b9 is not None and l_b9 > l_b8  # B=9 > B=8 sawtooth jump!

    # Default aliased=True enforces >= 2048 floor on Apple Silicon SLC.
    assert should_use_hydragen_prefix_split(16, 1024, aliased=True) is False
    assert should_use_hydragen_prefix_split(16, 2048, aliased=True) is True
    assert should_use_hydragen_prefix_split(2, 2048, aliased=True) is True

    # Input validation & overflow guard (consistent across numpy ints, bools, floats, and prefix_tokens<=0).
    assert hydragen_prefix_crossover_len(np.int64(4)) == 256  # type: ignore[arg-type]
    assert should_use_hydragen_prefix_split(np.int64(4), np.int64(256), aliased=False) is True  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        hydragen_prefix_crossover_len(True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        hydragen_prefix_crossover_len(np.bool_(True))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        hydragen_prefix_crossover_len(4, group_slots=0)
    with pytest.raises(ValueError):
        hydragen_prefix_crossover_len(4, alpha_slc=0.0)
    with pytest.raises(ValueError):
        should_use_hydragen_prefix_split(4, True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        should_use_hydragen_prefix_split(4, 128.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        should_use_hydragen_prefix_split(4, 256, min_prefix_tokens=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        should_use_hydragen_prefix_split(True, 0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        should_use_hydragen_prefix_split(4, 0, alpha_slc=-1.0)
    assert hydragen_prefix_crossover_len(2, alpha_slc=1.9999999999, c0_tokens=1e308) is None


def test_negative_control_bf16_truncated_partial_out_fails_fp64_parity() -> None:
    """NC #1 (`fs-a0y6` Part A1): BF16-truncated P1/P2 out fails <= 1e-3 (>= 0.25), FP32 hits 0.0."""
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        # Opposite-sign sink cancellation witness: equal log2 LSEs (weights 0.5, 0.5),
        # O1 = +257.0, O2 = -251.0 -> exact FP64 merged = +3.0.
        lse1 = mx.zeros((1, 1, 1, 1), dtype=mx.float32)
        lse2 = mx.zeros((1, 1, 1, 1), dtype=mx.float32)
        o1_f32 = mx.array([[[[257.0]]]], dtype=mx.float32)
        o2_f32 = mx.array([[[[-251.0]]]], dtype=mx.float32)

        merged_fp32 = merge_attention_lse_log2(o1_f32, lse1, o2_f32, lse2, out_dtype=mx.bfloat16)
        mx.eval(merged_fp32)
        err_fp32 = abs(float(merged_fp32.astype(mx.float32).item()) - 3.0)
        assert err_fp32 <= 1e-3 and err_fp32 == 0.0

        # Negative control: truncating P1/P2 partial outputs to BF16 before merge causes 0.500 cliff!
        merged_bf16_bug = merge_attention_lse_log2(
            o1_f32.astype(mx.bfloat16), lse1, o2_f32.astype(mx.bfloat16), lse2, out_dtype=mx.bfloat16
        )
        mx.eval(merged_bf16_bug)
        err_bf16_bug = abs(float(merged_bf16_bug.astype(mx.float32).item()) - 3.0)
        assert err_bf16_bug >= 0.25 and err_bf16_bug == pytest.approx(0.5, abs=0.0)
    finally:
        mx.set_default_device(prev)


def test_hydragen_kernel_shape_and_n_kv_guards() -> None:
    """NC #4: `attend_hydragen_prefix_or_suffix` rejects n_kv != 4, wrong D, wrong dtype, or bad range."""
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        q = mx.zeros((4, 16, 1, 256), dtype=mx.bfloat16)
        slots = mx.arange(4, dtype=mx.int32)
        vlens = mx.full((4,), 256, dtype=mx.int32)

        # n_kv = 2 != 4 MUST raise ValueError (both planar and non-planar).
        k_bad = mx.zeros((4, 256, 2, 256), dtype=mx.bfloat16)
        v_bad = mx.zeros((4, 256, 2, 256), dtype=mx.bfloat16)
        with pytest.raises(ValueError, match="n_kv==4"):
            attend_hydragen_prefix_or_suffix(q, k_bad, v_bad, slots, vlens, 256, scale=0.0625, planar=False)

        kp_bad = mx.zeros((1, 2, 256, 256), dtype=mx.bfloat16)
        vp_bad = mx.zeros((1, 2, 256, 256), dtype=mx.bfloat16)
        with pytest.raises(ValueError, match="n_kv==4"):
            attend_hydragen_prefix_or_suffix(q, kp_bad, vp_bad, slots, vlens, 256, scale=0.0625, planar=True)

        # Wrong head_dim != 256 or dtype != bfloat16 rejected.
        k_ok = mx.zeros((4, 256, 4, 256), dtype=mx.bfloat16)
        v_ok = mx.zeros((4, 256, 4, 256), dtype=mx.bfloat16)
        with pytest.raises(ValueError, match="256"):
            attend_hydragen_prefix_or_suffix(
                mx.zeros((4, 16, 1, 128), dtype=mx.bfloat16), k_ok, v_ok, slots, vlens, 256, scale=0.0625
            )
        with pytest.raises(ValueError, match="bfloat16"):
            attend_hydragen_prefix_or_suffix(
                q.astype(mx.float16), k_ok, v_ok, slots, vlens, 256, scale=0.0625
            )
        with pytest.raises(ValueError, match="Invalid Hydragen range"):
            attend_hydragen_prefix_or_suffix(q, k_ok, v_ok, slots, vlens, 512, scale=0.0625)
        with pytest.raises(ValueError, match="matching 4D"):
            attend_hydragen_prefix_or_suffix(q, k_ok[0], v_ok, slots, vlens, 256, scale=0.0625)
        with pytest.raises(ValueError, match="head_dim==256"):
            attend_hydragen_prefix_or_suffix(
                q,
                mx.zeros((4, 256, 4, 128), dtype=mx.bfloat16),
                mx.zeros((4, 256, 4, 128), dtype=mx.bfloat16),
                slots,
                vlens,
                256,
                scale=0.0625,
            )
        with pytest.raises(ValueError, match="valid_lens"):
            attend_hydragen_prefix_or_suffix(
                q, k_ok, v_ok, slots, mx.full((2,), 256, dtype=mx.int32), 256, scale=0.0625
            )
        with pytest.raises(ValueError, match="slot_ids"):
            attend_hydragen_prefix_or_suffix(
                q, k_ok, v_ok, mx.arange(2, dtype=mx.int32), vlens, 256, scale=0.0625, planar=False
            )
        with pytest.raises(ValueError, match="shape\\[0\\]==1"):
            attend_hydragen_prefix_or_suffix(
                q,
                mx.zeros((2, 4, 256, 256), dtype=mx.bfloat16),
                mx.zeros((2, 4, 256, 256), dtype=mx.bfloat16),
                slots,
                vlens,
                256,
                scale=0.0625,
                planar=True,
            )
    finally:
        mx.set_default_device(prev)


def test_rolling_kv_cache_hydragen_dispatch_tail_groups_ragged_and_bypass(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify static/aliased Hydragen routing: B%4!=0 tail groups, B=1 bypass, n_kv!=4, ragged min_valid, override."""
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        captured: list[dict[str, Any]] = []

        def _fake_p1(**kw: Any) -> tuple[mx.array, mx.array]:
            params_vals = [int(x) for x in kw["inputs"][5].tolist()]
            captured.append(
                {
                    "stage": "p1",
                    "rows": dict(kw["template"])["ROWS"],
                    "grid": kw["grid"],
                    "params": params_vals,
                    "output_dtypes": list(kw["output_dtypes"]),
                }
            )
            s0, s1 = kw["output_shapes"]
            d0, d1 = kw["output_dtypes"]
            return mx.zeros(s0, dtype=d0), mx.zeros(s1, dtype=d1)

        def _fake_p2(**kw: Any) -> tuple[mx.array, mx.array]:
            captured.append({"stage": "p2", "output_dtypes": list(kw["output_dtypes"])})
            s0, s1 = kw["output_shapes"]
            d0, d1 = kw["output_dtypes"]
            return mx.zeros(s0, dtype=d0), mx.zeros(s1, dtype=d1)

        monkeypatch.setattr(
            q3r,
            "_can_use_hydragen_decode_metal",
            lambda dt, b_act, n_q, n_kv, hd, s_q=1: (
                dt == mx.bfloat16 and b_act >= 2 and n_q == 16 and n_kv == 4 and hd == 256 and s_q == 1
            ),
        )
        monkeypatch.setattr(q3r, "_get_hydragen_decode_kernels", lambda: {"p1": _fake_p1, "p2": _fake_p2})

        # 1. Static shared prefix (L_pre=512) with B=5 (tail group: 5 % 4 == 1 => grid_z == 2, b_act == 5).
        kv = RollingKVCache(b_slots=6, cap=64, n_kv=4, head_dim=256)
        kv.attach_shared_prefix(
            mx.zeros((1, 4, 512, 256), dtype=mx.bfloat16),
            mx.zeros((1, 4, 512, 256), dtype=mx.bfloat16),
        )
        q5 = mx.zeros((5, 16, 1, 256), dtype=mx.bfloat16)
        out5 = kv.attend_rolling_decode(q5, [0, 1, 2, 3, 4], [520, 524, 512, 530, 516], scale=0.0625, max_valid=530)
        mx.eval(out5)
        assert out5.shape == q5.shape and out5.dtype == mx.bfloat16
        assert kv._hydragen_decode_calls == 1
        p1_prefix = captured[0]
        assert p1_prefix["stage"] == "p1" and p1_prefix["rows"] == 4
        assert p1_prefix["grid"][2] == 2  # ceil(5 / 4) == 2
        assert p1_prefix["params"][4] == 1  # planar=True
        assert p1_prefix["params"][5] == 5  # b_act=5
        assert p1_prefix["output_dtypes"] == [mx.float32, mx.float32]
        assert any(c["stage"] == "p2" and c["output_dtypes"] == [mx.float32, mx.float32] for c in captured)

        # 2. B=1 MUST bypass Hydragen completely.
        captured.clear()
        q1 = mx.zeros((1, 16, 1, 256), dtype=mx.bfloat16)
        kv.attend_rolling_decode(q1, [0], [520], scale=0.0625, max_valid=520)
        assert captured == [] and kv._hydragen_decode_calls == 1

        # 3. Ragged batch with min(valid_lens) < shared_prefix_len MUST bypass Hydragen (never read past valid_len).
        captured.clear()
        kv.attend_rolling_decode(q5, [0, 1, 2, 3, 4], [520, 200, 520, 520, 520], scale=0.0625, max_valid=520)
        assert captured == [] and kv._hydragen_decode_calls == 1

        # 4. use_hydragen=False and FAST_QWEN3_HYDRAGEN=0 overrides disable Hydragen cleanly.
        captured.clear()
        kv.attend_rolling_decode(
            q5, [0, 1, 2, 3, 4], [520] * 5, scale=0.0625, max_valid=520, use_hydragen=False
        )
        assert captured == [] and kv._hydragen_decode_calls == 1
        monkeypatch.setenv("FAST_QWEN3_HYDRAGEN", "0")
        kv.attend_rolling_decode(q5, [0, 1, 2, 3, 4], [520] * 5, scale=0.0625, max_valid=520)
        assert captured == [] and kv._hydragen_decode_calls == 1
        monkeypatch.delenv("FAST_QWEN3_HYDRAGEN", raising=False)

        # 4b. Overestimated stale min_valid with host valid_lens list is clamped to min(valid_lens) and bypasses Hydragen!
        kv.attend_rolling_decode(
            q5, [0, 1, 2, 3, 4], [520, 200, 520, 520, 520], scale=0.0625, max_valid=520, min_valid=520
        )
        assert captured == [] and kv._hydragen_decode_calls == 1

        # 4c. Large span_override >= 2**31 is clamped cleanly without signed int32 overflow.
        attend_hydragen_prefix_or_suffix(
            q5,
            kv._shared_k,
            kv._shared_v,
            mx.arange(5, dtype=mx.int32),
            mx.full((5,), 512, dtype=mx.int32),
            512,
            scale=0.0625,
            start=0,
            rows=4,
            planar=True,
            span_override=1 << 31,
        )
        assert captured[-1]["params"][2] == 512  # clamped to eff_max, never >= 2**31!
        captured.clear()

        # 5. n_kv != 4 cleanly falls back without invoking Hydragen.
        kv2 = RollingKVCache(b_slots=4, cap=64, n_kv=2, head_dim=256)
        kv2.attach_shared_prefix(
            mx.zeros((1, 2, 512, 256), dtype=mx.bfloat16),
            mx.zeros((1, 2, 512, 256), dtype=mx.bfloat16),
        )
        captured.clear()
        kv2.attend_rolling_decode(mx.zeros((4, 16, 1, 256), dtype=mx.bfloat16), [0, 1, 2, 3], [520] * 4, scale=0.0625, max_valid=520)
        assert captured == [] and kv2._hydragen_decode_calls == 0

        # 6. Dynamic aliased path clamps n_pre = min(n_aliased, min_valid) and bypasses below 2048 floor.
        class _CowMlxMockBackend:
            def __init__(self) -> None:
                self._next = 1
                self._ctxs: dict[int, dict[str, Any]] = {}

            def create_ctx(self, max_phys_pages: int, slab_pages: int = 1024) -> int:
                cid = self._next
                self._next += 1
                self._ctxs[cid] = {"slabs": set(), "sp": max(1, slab_pages), "vbufs": {}, "nb": 0}
                return cid

            def destroy_ctx(self, ctx_ptr: int) -> None:
                self._ctxs.pop(ctx_ptr, None)

            def destroy_ctx_nosync(self, ctx_ptr: int) -> None:
                self._ctxs.pop(ctx_ptr, None)

            def supports_placement_sparse(self, ctx_ptr: int) -> bool:
                return True

            def same_as_default_device(self, ctx_ptr: int) -> bool:
                return True

            def page_size_bytes(self, ctx_ptr: int) -> int:
                return 16384

            def allocated_slab_count(self, ctx_ptr: int) -> int:
                return len(self._ctxs[ctx_ptr]["slabs"])

            def heap_size_bytes(self, ctx_ptr: int) -> int:
                c = self._ctxs[ctx_ptr]
                return len(c["slabs"]) * c["sp"] * 16384

            def release_slab(self, ctx_ptr: int, slab_id: int, sync_reclaim: bool) -> None:
                self._ctxs[ctx_ptr]["slabs"].discard(int(slab_id))

            def sweep_reclaims(self, ctx_ptr: int, sync_wait: bool) -> int:
                return 0

            def synchronize_gpu(self) -> None:
                pass

            def alloc_virtual_buffer(self, ctx_ptr: int, n_pages: int) -> tuple[int, int, int]:
                c = self._ctxs[ctx_ptr]
                bid = c["nb"]
                c["nb"] += 1
                c["vbufs"][bid] = {}
                return bid, 0, 0x300000 + bid * 0x1000

            def release_virtual_buffer(self, ctx_ptr: int, buf_id: int) -> None:
                self._ctxs[ctx_ptr]["vbufs"].pop(int(buf_id), None)

            def map_pages(self, ctx_ptr: int, buf_id: int, vp: Any, pp: Any, sync_mode: int) -> None:
                c = self._ctxs[ctx_ptr]
                vb = c["vbufs"][int(buf_id)]
                for v, p in zip(vp, pp):
                    c["slabs"].add(int(p) // c["sp"])
                    vb[int(v)] = int(p)

            def commit_map_fence(self, ctx_ptr: int) -> None:
                pass

            def begin_unmap_fence(self, ctx_ptr: int) -> None:
                pass

            def unmap_pages(self, ctx_ptr: int, buf_id: int, vp: Any, sync_mode: int) -> None:
                vb = self._ctxs[ctx_ptr]["vbufs"][int(buf_id)]
                for v in vp:
                    vb.pop(int(v), None)

            def cow_copy_and_remap(self, ctx_ptr: int, buf_id: int, arr: Any, vp: Any, dst_pp: Any, old_pp: Any = ()) -> None:
                self.map_pages(ctx_ptr, buf_id, vp, dst_pp, 0)

            def wrap_sparse_buffer(self, ctx_ptr: int, buf_id: int, shape: Any, dtype_name: str) -> mx.array:
                return mx.zeros(tuple(int(d) for d in shape), dtype=mx.bfloat16)

            def alias_fence(self, ctx_ptr: int, a: mx.array, b: mx.array) -> tuple[mx.array, mx.array]:
                return a, b

            def alias_fence_eager(self, ctx_ptr: int) -> None:
                pass

            def zero_pages(self, k_dst: mx.array, v_dst: mx.array, vpages: Any, page_size_bytes: int, *, single_buffer: bool = False) -> tuple[mx.array, mx.array]:
                return k_dst, v_dst

        sp_pool = SparseKvPagePool(max_phys_pages=4096, slab_pages=256, backend=_CowMlxMockBackend())
        try:
            kv_sp = RollingKVCache(b_slots=5, cap=2176, n_kv=4, head_dim=256, sparse_pool=sp_pool)
            kv_sp._sparse_slot.ensure_mapped_for_write(0, 0, 2048)
            for sid in range(1, 5):
                kv_sp.alias_prefix_from_slot(0, sid, 2048)
            # All 5 slots aliased up to 2048, valid_lens >= 2048 => Hydragen fires with grid_z=2, planar=0!
            captured.clear()
            kv_sp.attend_rolling_decode(
                q5,
                mx.arange(5, dtype=mx.int32),
                mx.full((5,), 2064, dtype=mx.int32),
                scale=0.0625,
                max_valid=2064,
                slot_ids_host=[0, 1, 2, 3, 4],
                min_valid=2064,
            )
            assert kv_sp._hydragen_decode_calls == 1
            assert captured[0]["params"][4] == 0  # planar=False (aliased)
            assert captured[0]["params"][5] == 5  # b_act=5 (tail group)
            assert captured[0]["grid"][2] == 2  # ceil(5/4)

            # Ragged min_valid=1024 < 2048 clamps n_pre to 1024 < aliased floor 2048 => bypasses Hydragen!
            captured.clear()
            kv_sp.attend_rolling_decode(
                q5,
                [0, 1, 2, 3, 4],
                [2064, 1024, 2064, 2064, 2064],
                scale=0.0625,
                max_valid=2064,
                slot_ids_host=[0, 1, 2, 3, 4],
                min_valid=1024,
            )
            assert captured == [] and kv_sp._hydragen_decode_calls == 1

            # Mid-wave CoW clone on slot 2 at page 0 invalidates aliased lease immediately!
            kv_sp._sparse_slot.ensure_mapped_for_write(2, 0, 8)
            assert kv_sp._sparse_slot.common_aliased_prefix_tokens([0, 1, 2, 3, 4]) == 0
            # Simulate direct _sparse_slot handle replacement (e.g. pending zero flush) with _needs_alias_fence == False.
            fresh_k = mx.zeros_like(kv_sp.k_buf)
            fresh_v = mx.zeros_like(kv_sp.v_buf)
            kv_sp._sparse_slot.k_buf = fresh_k
            kv_sp._sparse_slot.v_buf = fresh_v
            kv_sp._sparse_slot._needs_alias_fence = False
            captured.clear()
            kv_sp.attend_rolling_decode(
                q5,
                [0, 1, 2, 3, 4],
                [2064] * 5,
                scale=0.0625,
                max_valid=2064,
                slot_ids_host=[0, 1, 2, 3, 4],
                min_valid=2064,
            )
            assert captured == [] and kv_sp._hydragen_decode_calls == 1
            assert kv_sp.k_buf is fresh_k and kv_sp.v_buf is fresh_v
            kv_sp.close()
        finally:
            sp_pool.close()
    finally:
        mx.set_default_device(prev)


def test_shared_prefix_pre_mask_mx_array_valid_lens_chunked_and_sq_gt1() -> None:
    """Verify `pre_mask` guards mx.array `valid_lens` (eff_min=None), chunked `b_q*loc_max>=8192`, `loc_max==0`, and `s_q>1`."""
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        rng = np.random.default_rng(1234)
        n_pre = 16
        cap = 16
        n_q = 4
        n_kv = 2
        hd = 16
        scale = hd ** -0.5

        kv = RollingKVCache(b_slots=2, cap=cap, n_kv=n_kv, head_dim=hd)
        k_pre = mx.array(rng.standard_normal((1, n_kv, n_pre, hd)).astype(np.float32)).astype(mx.bfloat16)
        v_pre = mx.array(rng.standard_normal((1, n_kv, n_pre, hd)).astype(np.float32)).astype(mx.bfloat16)
        # Put large sentinel values in the tail of the shared prefix to expose any mask leak!
        v_pre_np = np.asarray(v_pre.astype(mx.float32))
        v_pre_np[:, :, 8:, :] = 50.0
        v_pre = mx.array(v_pre_np).astype(mx.bfloat16)
        kv.attach_shared_prefix(k_pre, v_pre)

        k_loc = mx.array(rng.standard_normal((2, n_kv, 6, hd)).astype(np.float32)).astype(mx.bfloat16)
        v_loc = mx.array(rng.standard_normal((2, n_kv, 6, hd)).astype(np.float32)).astype(mx.bfloat16)
        kv.scatter_prefill_batch([0, 1], k_loc, v_loc, start_pos=n_pre)

        # Reference helper using full concatenated KV without shared split.
        def _ref_attend(q_in: mx.array, vlens: list[int]) -> mx.array:
            b = int(q_in.shape[0])
            s_q = int(q_in.shape[2])
            k_full = mx.concatenate(
                [mx.broadcast_to(k_pre, (b, n_kv, n_pre, hd)), kv.k_buf[:b, :6, :, :].transpose(0, 2, 1, 3)],
                axis=2,
            )
            v_full = mx.concatenate(
                [mx.broadcast_to(v_pre, (b, n_kv, n_pre, hd)), kv.v_buf[:b, :6, :, :].transpose(0, 2, 1, 3)],
                axis=2,
            )
            ref_kv = RollingKVCache(b_slots=b, cap=n_pre + 6, n_kv=n_kv, head_dim=hd)
            ref_kv.scatter_prefill_batch(list(range(b)), k_full, v_full, start_pos=0)
            return ref_kv.attend_rolling_decode(q_in, list(range(b)), vlens, scale=scale, max_valid=max(vlens))

        # 1. mx.array valid_lens with min_valid=None (eff_min is None!) and row 1 < n_pre (loc_max > 0).
        q1 = mx.array(rng.standard_normal((2, n_q, 1, hd)).astype(np.float32)).astype(mx.bfloat16)
        vl_arr = mx.array([20, 6], dtype=mx.int32)
        out_arr = kv.attend_rolling_decode(q1, mx.array([0, 1], dtype=mx.int32), vl_arr, scale=scale, max_valid=20)
        ref1 = _ref_attend(q1, [20, 6])
        mx.eval(out_arr, ref1)
        # Row 1 (valid_len=6 < 8) sees only O(1) prefix tokens; any leak from v=50.0 tail would cause >> 1.0 error.
        row1_diff = float(mx.max(mx.abs(out_arr[1].astype(mx.float32) - ref1[1].astype(mx.float32))).item())
        assert row1_diff < 0.03, f"mx.array valid_lens (eff_min=None) leaked prefix tail on row 1: max_diff={row1_diff}"
        # Row 0 sees v=50.0 (BF16 1 ULP = 0.25 at magnitude 32..64), so check tight relative tolerance.
        row0_diff = float(mx.max(mx.abs(out_arr[0].astype(mx.float32) - ref1[0].astype(mx.float32))).item())
        assert row0_diff <= 0.25, f"Row 0 mismatch beyond 1 BF16 ULP: max_diff={row0_diff}"

        # 2. mx.array valid_lens with loc_max == 0 and row 1 < n_pre.
        vl_arr0 = mx.array([12, 5], dtype=mx.int32)
        out_arr0 = kv.attend_rolling_decode(q1, mx.array([0, 1], dtype=mx.int32), vl_arr0, scale=scale, max_valid=12)
        ref0 = _ref_attend(q1, [12, 5])
        mx.eval(out_arr0, ref0)
        row1_diff0 = float(mx.max(mx.abs(out_arr0[1].astype(mx.float32) - ref0[1].astype(mx.float32))).item())
        assert row1_diff0 < 0.03, f"loc_max==0 mx.array valid_lens leaked prefix tail on row 1: max_diff={row1_diff0}"
        row0_diff0 = float(mx.max(mx.abs(out_arr0[0].astype(mx.float32) - ref0[0].astype(mx.float32))).item())
        assert row0_diff0 <= 0.25, f"loc_max==0 row 0 mismatch beyond 1 BF16 ULP: max_diff={row0_diff0}"

        # 3. s_q > 1 with eff_min == n_pre + 1 (n_pre <= eff_min < n_pre + s_q - 1) and loc_max == 0 (eff_min == n_pre).
        # Put large sentinel strictly at the last prefix token (pos 15) so query 0..2 at pos 13..15 test causal masking!
        v_pre_sq = np.asarray(rng.standard_normal((1, n_kv, n_pre, hd)).astype(np.float32))
        v_pre_sq[:, :, 14:, :] = 50.0
        kv_sq = RollingKVCache(b_slots=2, cap=cap, n_kv=n_kv, head_dim=hd)
        kv_sq.attach_shared_prefix(k_pre, mx.array(v_pre_sq).astype(mx.bfloat16))
        kv_sq.scatter_prefill_batch([0, 1], k_loc, v_loc, start_pos=n_pre)

        def _ref_attend_sq(q_in: mx.array, vlens: list[int]) -> mx.array:
            b = int(q_in.shape[0])
            k_full = mx.concatenate(
                [mx.broadcast_to(k_pre, (b, n_kv, n_pre, hd)), kv_sq.k_buf[:b, :6, :, :].transpose(0, 2, 1, 3)],
                axis=2,
            )
            v_full = mx.concatenate(
                [
                    mx.broadcast_to(mx.array(v_pre_sq).astype(mx.bfloat16), (b, n_kv, n_pre, hd)),
                    kv_sq.v_buf[:b, :6, :, :].transpose(0, 2, 1, 3),
                ],
                axis=2,
            )
            ref_kv = RollingKVCache(b_slots=b, cap=n_pre + 6, n_kv=n_kv, head_dim=hd)
            ref_kv.scatter_prefill_batch(list(range(b)), k_full, v_full, start_pos=0)
            return ref_kv.attend_rolling_decode(q_in, list(range(b)), vlens, scale=scale, max_valid=max(vlens))

        q4 = mx.array(rng.standard_normal((2, n_q, 4, hd)).astype(np.float32)).astype(mx.bfloat16)
        out_sq_mix = kv_sq.attend_rolling_decode(q4, [0, 1], [17, 20], scale=scale, max_valid=20)
        ref_sq_mix = _ref_attend_sq(q4, [17, 20])
        mx.eval(out_sq_mix, ref_sq_mix)
        # Row 0 query 0 is at pos 13 (< 14): MUST NOT see v=50.0 at pos 14..15!
        q0_diff = float(mx.max(mx.abs(out_sq_mix[0, :, 0, :].astype(mx.float32) - ref_sq_mix[0, :, 0, :].astype(mx.float32))).item())
        assert q0_diff < 0.03, f"s_q=4 crossing prefix boundary leaked future prefix tokens into query 0: {q0_diff}"
        diff_sq_mix = float(mx.max(mx.abs(out_sq_mix.astype(mx.float32) - ref_sq_mix.astype(mx.float32))).item())
        assert diff_sq_mix <= 0.25, f"s_q=4 crossing prefix boundary mismatch: {diff_sq_mix}"

        out_sq_zero = kv_sq.attend_rolling_decode(q4, [0, 1], [16, 16], scale=scale, max_valid=16)
        ref_sq_zero = _ref_attend_sq(q4, [16, 16])
        mx.eval(out_sq_zero, ref_sq_zero)
        # Queries 0 and 1 are at pos 12, 13 (< 14): MUST NOT see v=50.0 at pos 14..15!
        q01_diff = float(mx.max(mx.abs(out_sq_zero[:, :, :2, :].astype(mx.float32) - ref_sq_zero[:, :, :2, :].astype(mx.float32))).item())
        assert q01_diff < 0.03, f"s_q=4 loc_max==0 leaked non-causal prefix tokens into queries 0..1: {q01_diff}"
        diff_sq_zero = float(mx.max(mx.abs(out_sq_zero.astype(mx.float32) - ref_sq_zero.astype(mx.float32))).item())
        assert diff_sq_zero <= 0.25, f"s_q=4 loc_max==0 mismatch: {diff_sq_zero}"

        # 4. Chunked b_q * loc_max >= 8192 (with b_chunk < b_q) AND row 2 < n_pre: sub_pre_mask must mask chunk 2!
        # n_kv=4, hd=256, loc_max=4096 => row_bytes = 16 MiB, b_chunk = 2 < b_q = 3.
        kv_ch = RollingKVCache(b_slots=3, cap=4096, n_kv=4, head_dim=256)
        k_pre_ch = mx.zeros((1, 4, n_pre, 256), dtype=mx.bfloat16)
        v_pre_ch_np = np.zeros((1, 4, n_pre, 256), dtype=np.float32)
        v_pre_ch_np[:, :, :5, :] = 1.0
        v_pre_ch_np[:, :, 5:, :] = 100.0  # poison tail of shared prefix
        kv_ch.attach_shared_prefix(k_pre_ch, mx.array(v_pre_ch_np).astype(mx.bfloat16))
        q_ch = mx.zeros((3, 4, 1, 256), dtype=mx.bfloat16)
        out_ch = kv_ch.attend_rolling_decode(
            q_ch,
            mx.array([0, 1, 2], dtype=mx.int32),
            mx.array([n_pre + 4096, n_pre + 4096, 5], dtype=mx.int32),
            scale=256 ** -0.5,
            max_valid=n_pre + 4096,
            use_hydragen=False,
        )
        mx.eval(out_ch)
        # Row 2 (in chunk [2:3]) has valid_len=5 < n_pre=16: must see ONLY [0..4] (value == 1.0, never 100.0!).
        row2_max_err = float(mx.max(mx.abs(out_ch[2].astype(mx.float32) - 1.0)).item())
        assert row2_max_err < 1e-2, f"Chunked b_q*loc_max>=8192 path leaked prefix tail on row 2: err={row2_max_err}"

        # 5. Unsigned uint32 valid_lens with explicit max_valid must not underflow valid_arr - n_pre!
        out_u32 = kv.attend_rolling_decode(
            q1,
            mx.array([0, 1], dtype=mx.int32),
            mx.array([20, 6], dtype=mx.uint32),
            scale=scale,
            max_valid=20,
        )
        mx.eval(out_u32)
        u32_diff1 = float(mx.max(mx.abs(out_u32[1].astype(mx.float32) - ref1[1].astype(mx.float32))).item())
        assert u32_diff1 < 0.03, f"uint32 valid_lens underflowed on row 1: max_diff={u32_diff1}"

        # 6. Stale overestimated min_valid with host valid_lens list MUST still clamp to host_min and mask row 1!
        out_stale_min = kv.attend_rolling_decode(q1, [0, 1], [20, 6], scale=scale, max_valid=20, min_valid=20)
        mx.eval(out_stale_min)
        stale_diff1 = float(mx.max(mx.abs(out_stale_min[1].astype(mx.float32) - ref1[1].astype(mx.float32))).item())
        assert stale_diff1 < 0.03, f"Stale min_valid bypassed pre_mask on row 1: max_diff={stale_diff1}"
    finally:
        mx.set_default_device(prev)
