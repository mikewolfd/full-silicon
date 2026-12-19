"""Live Apple Silicon GPU hardware parity tests for `fs-cc1l` D=256 GQA=4 Hydragen P1-with-LSE & sparse leases."""

from __future__ import annotations

import math
import numpy as np
import mlx.core as mx
import pytest

from fast_qwen3.rolling import RollingKVCache, attend_hydragen_prefix_or_suffix
from fast_shared._kv_decode_metal import merge_attention_lse_log2
from fast_shared.sparse_kv import SparseKvPagePool, probe_sparse_kv_capabilities

pytestmark = pytest.mark.gpu_ane


def _require_gpu() -> None:
    if not (mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu):
        pytest.skip("Metal GPU required for Hydragen hardware tests")


def _fp64_reference_attention(
    q_bf16: mx.array,
    k_bf16: mx.array,
    v_bf16: mx.array,
    valid_lens: list[int],
    *,
    scale: float,
) -> np.ndarray:
    """Exact FP64 reference SDPA for `(B, 16, 1, 256)` Q against `(B, 4, L, 256)` K/V."""
    q_np = np.asarray(q_bf16.astype(mx.float32), dtype=np.float64)
    k_np = np.asarray(k_bf16.astype(mx.float32), dtype=np.float64)
    v_np = np.asarray(v_bf16.astype(mx.float32), dtype=np.float64)
    b, n_q, _, hd = q_np.shape
    n_kv = k_np.shape[1]
    gqa = n_q // n_kv
    out = np.zeros((b, n_q, 1, hd), dtype=np.float64)
    for bi in range(b):
        vlen = int(valid_lens[bi])
        if vlen <= 0:
            continue
        for h_kv in range(n_kv):
            kk = k_np[bi, h_kv, :vlen, :]
            vv = v_np[bi, h_kv, :vlen, :]
            for g in range(gqa):
                hq = h_kv * gqa + g
                qq = q_np[bi, hq, 0, :]
                scores = (kk @ qq) * float(scale)
                m = float(np.max(scores))
                w = np.exp(scores - m)
                out[bi, hq, 0, :] = (w @ vv) / float(np.sum(w))
    return out


@pytest.mark.parametrize(
    "b_act,n_pre,vlens",
    [
        (2, 768, [768, 768]),
        (3, 384, [384, 400, 385]),
        (4, 256, [256, 273, 856, 257]),
        (5, 257, [257, 258, 274, 257, 857]),
        (8, 256, [256, 257, 273, 520, 256, 856, 300, 260]),
    ],
)
def test_hydragen_static_planar_prefix_parity_gpu(
    b_act: int, n_pre: int, vlens: list[int]
) -> None:
    """Verify static planar Hydragen matches both `use_hydragen=False` and exact FP64 across tail/split/ragged shapes."""
    _require_gpu()
    rng = np.random.default_rng(1000 + b_act * 31 + n_pre)
    scale = 256 ** -0.5
    loc_max = max(0, max(vlens) - n_pre)
    kv = RollingKVCache(b_slots=b_act + 1, cap=max(64, loc_max + 16), n_kv=4, head_dim=256)
    kp = mx.array(rng.standard_normal((1, 4, n_pre, 256)).astype(np.float32)).astype(mx.bfloat16)
    vp = mx.array(rng.standard_normal((1, 4, n_pre, 256)).astype(np.float32)).astype(mx.bfloat16)
    kv.attach_shared_prefix(kp, vp)

    if loc_max > 0:
        kl = mx.array(rng.standard_normal((b_act, 4, loc_max, 256)).astype(np.float32)).astype(mx.bfloat16)
        vl = mx.array(rng.standard_normal((b_act, 4, loc_max, 256)).astype(np.float32)).astype(mx.bfloat16)
        kv.scatter_prefill_batch(list(range(b_act)), kl, vl, start_pos=n_pre)
        k_full = mx.concatenate([mx.broadcast_to(kp, (b_act, 4, n_pre, 256)), kl], axis=2)
        v_full = mx.concatenate([mx.broadcast_to(vp, (b_act, 4, n_pre, 256)), vl], axis=2)
    else:
        k_full = mx.broadcast_to(kp, (b_act, 4, n_pre, 256))
        v_full = mx.broadcast_to(vp, (b_act, 4, n_pre, 256))

    q = mx.array(rng.standard_normal((b_act, 16, 1, 256)).astype(np.float32)).astype(mx.bfloat16)
    out_hyd = kv.attend_rolling_decode(
        q, list(range(b_act)), vlens, scale=scale, max_valid=max(vlens), use_hydragen=True
    )
    out_ref = kv.attend_rolling_decode(
        q, list(range(b_act)), vlens, scale=scale, max_valid=max(vlens), use_hydragen=False
    )
    mx.eval(out_hyd, out_ref)

    assert kv._hydragen_decode_calls == 1
    diff_mlx = float(mx.max(mx.abs(out_hyd.astype(mx.float32) - out_ref.astype(mx.float32))).item())
    assert diff_mlx <= 0.02, f"Hydragen vs MLX fallback diff={diff_mlx}"

    ref_fp64 = _fp64_reference_attention(q, k_full, v_full, vlens, scale=scale)
    diff_fp64 = float(np.max(np.abs(np.asarray(out_hyd.astype(mx.float32), dtype=np.float64) - ref_fp64)))
    assert diff_fp64 <= 0.02, f"Hydragen vs FP64 diff={diff_fp64}"


def test_hydragen_direct_rows4_ragged_bounds_and_nan_propagation_gpu() -> None:
    """Verify `rows=4` per-row valid_lens & slot_ids guarding, OOB clamp, and NaN propagation across P1/P2/merge."""
    _require_gpu()
    rng = np.random.default_rng(2026)
    scale = 256 ** -0.5

    # 1. Direct rows=4 planar with mixed empty (0) and ragged lengths inside the same 4-slot TG.
    n_pre = 512
    kp = mx.array(rng.standard_normal((1, 4, n_pre, 256)).astype(np.float32)).astype(mx.bfloat16)
    vp = mx.array(rng.standard_normal((1, 4, n_pre, 256)).astype(np.float32)).astype(mx.bfloat16)
    q5 = mx.array(rng.standard_normal((5, 16, 1, 256)).astype(np.float32)).astype(mx.bfloat16)
    vlens = [0, 512, 128, 257, 300]
    out4, lse4 = attend_hydragen_prefix_or_suffix(
        q5,
        kp,
        vp,
        mx.arange(5, dtype=mx.int32),
        mx.array(vlens, dtype=mx.int32),
        n_pre,
        scale=scale,
        start=0,
        rows=4,
        planar=True,
        return_lse=True,
    )
    mx.eval(out4, lse4)
    assert float(mx.max(mx.abs(out4[0])).item()) == 0.0
    assert float(mx.max(lse4[0]).item()) <= -1e37
    ref = _fp64_reference_attention(
        q5, mx.broadcast_to(kp, (5, 4, n_pre, 256)), mx.broadcast_to(vp, (5, 4, n_pre, 256)), vlens, scale=scale
    )
    diff = float(np.max(np.abs(np.asarray(out4, dtype=np.float64) - ref)))
    assert diff <= 0.01, f"Direct rows=4 ragged valid_lens mismatch: diff={diff}"

    # 2. Direct rows=4 non-planar with invalid slot_ids (-1, 99) mixed with valid aliased slots.
    k_slot = mx.broadcast_to(kp.transpose(0, 2, 1, 3), (2, n_pre, 4, 256))
    v_slot = mx.broadcast_to(vp.transpose(0, 2, 1, 3), (2, n_pre, 4, 256))
    k_slot = mx.contiguous(k_slot)
    v_slot = mx.contiguous(v_slot)
    out_s, lse_s = attend_hydragen_prefix_or_suffix(
        q5[:4],
        k_slot,
        v_slot,
        mx.array([-1, 0, 99, 1], dtype=mx.int32),
        mx.array([999, 256, 999, 128], dtype=mx.int32),
        256,
        scale=scale,
        start=0,
        rows=4,
        planar=False,
        return_lse=True,
    )
    mx.eval(out_s, lse_s)
    # Invalid slots 0 (-1) and 2 (99) fail closed to 0.0 and -1e38f; valid slots 1 and 3 match reference!
    assert float(mx.max(mx.abs(out_s[0])).item()) == 0.0 and float(mx.max(lse_s[0]).item()) <= -1e37
    assert float(mx.max(mx.abs(out_s[2])).item()) == 0.0 and float(mx.max(lse_s[2]).item()) <= -1e37
    ref_s = _fp64_reference_attention(
        q5[:4],
        mx.broadcast_to(kp[:, :, :256, :], (4, 4, 256, 256)),
        mx.broadcast_to(vp[:, :, :256, :], (4, 4, 256, 256)),
        [0, 256, 0, 128],
        scale=scale,
    )
    diff_s = float(np.max(np.abs(np.asarray(out_s, dtype=np.float64) - ref_s)))
    assert diff_s <= 0.01, f"Direct rows=4 mixed invalid/valid slot_ids mismatch: diff={diff_s}"

    # 3. NaN propagation through BOTH n_splits == 1 (P1 only) AND n_splits > 1 (P1 + P2) AND merge_attention_lse_log2.
    for span_ov in (512, 128):  # n_splits == 1 vs n_splits == 4
        q_nan_np = np.asarray(q5[:2].astype(mx.float32), dtype=np.float32).copy()
        q_nan_np[1, 0, 0, 0] = math.nan
        q_nan = mx.array(q_nan_np).astype(mx.bfloat16)
        o_n, l_n = attend_hydragen_prefix_or_suffix(
            q_nan,
            kp,
            vp,
            mx.arange(2, dtype=mx.int32),
            mx.full((2,), n_pre, dtype=mx.int32),
            n_pre,
            scale=scale,
            start=0,
            rows=4,
            planar=True,
            return_lse=True,
            span_override=span_ov,
        )
        # Merge corrupted output with a clean sibling split: NaN MUST propagate, never silently drop!
        o_clean = mx.zeros_like(o_n)
        l_clean = mx.zeros_like(l_n)
        merged = merge_attention_lse_log2(o_clean, l_clean, o_n, l_n, out_dtype=mx.bfloat16)
        mx.eval(o_n, l_n, merged)
        assert np.isnan(float(l_n[1, 0, 0, 0].item())), f"LSE swallowed NaN at span={span_ov}"
        assert np.all(np.isnan(np.asarray(o_n[1, 0, 0, :]))), f"Output swallowed NaN at span={span_ov}"
        assert np.all(np.isnan(np.asarray(merged[1, 0, 0, :].astype(mx.float32)))), (
            f"merge_attention_lse_log2 dropped NaN at span={span_ov}"
        )
        # Clean row 0 stays strictly finite.
        assert np.all(np.isfinite(np.asarray(o_n[0]))), f"Clean row 0 corrupted at span={span_ov}"

        # 3b. Single-token k_buf NaN followed by finite tokens MUST propagate NaN (never lost to NaN*0+1 fast-math).
        kp_nan_np = np.asarray(kp.astype(mx.float32), dtype=np.float32).copy()
        kp_nan_np[0, 0, 0, 0] = math.nan
        ok_n, lk_n = attend_hydragen_prefix_or_suffix(
            q5[:2],
            mx.array(kp_nan_np).astype(mx.bfloat16),
            vp,
            mx.arange(2, dtype=mx.int32),
            mx.full((2,), n_pre, dtype=mx.int32),
            n_pre,
            scale=scale,
            start=0,
            rows=4,
            planar=True,
            return_lse=True,
            span_override=span_ov,
        )
        mx.eval(ok_n, lk_n)
        assert np.isnan(float(lk_n[0, 0, 0, 0].item())), f"k_buf NaN swallowed in LSE at span={span_ov}"
        assert np.all(np.isnan(np.asarray(ok_n[0, 0, 0, :]))), f"k_buf NaN swallowed in out at span={span_ov}"
        # Head group 1..3 (kv_head >= 1) had no NaN and stays strictly finite.
        assert np.all(np.isfinite(np.asarray(ok_n[:, 4:, :, :]))), f"Clean KV heads corrupted at span={span_ov}"

    # 4. v_buf NaN: unmasked propagates NaN, masked beyond row valid_len stays strictly finite!
    vp_nan_np = np.asarray(vp.astype(mx.float32), dtype=np.float32).copy()
    vp_nan_np[0, :, 200, :] = math.nan
    ov_n, lv_n = attend_hydragen_prefix_or_suffix(
        q5[:2],
        kp,
        mx.array(vp_nan_np).astype(mx.bfloat16),
        mx.arange(2, dtype=mx.int32),
        mx.array([128, 256], dtype=mx.int32),
        n_pre,
        scale=scale,
        start=0,
        rows=4,
        planar=True,
        return_lse=True,
    )
    mx.eval(ov_n, lv_n)
    assert np.all(np.isfinite(np.asarray(ov_n[0]))), "Masked v_buf NaN beyond valid_len leaked into row 0!"
    assert np.all(np.isnan(np.asarray(ov_n[1]))), "Unmasked v_buf NaN failed to propagate on row 1!"

    # 5. Direct rows=4 non-planar with empty slot 0 (valid_len=0, poisoned KV) alongside valid aliased slots 1..3:
    # load_slot MUST skip empty slot 0 and load from a valid positive-length slot!
    k_empty0 = np.asarray(k_slot.astype(mx.float32), dtype=np.float32).copy()
    v_empty0 = np.asarray(v_slot.astype(mx.float32), dtype=np.float32).copy()
    k_empty0[0] = math.nan
    v_empty0[0] = math.nan
    o_e0, l_e0 = attend_hydragen_prefix_or_suffix(
        q5[:4],
        mx.array(k_empty0).astype(mx.bfloat16),
        mx.array(v_empty0).astype(mx.bfloat16),
        mx.array([0, 1, 1, 1], dtype=mx.int32),
        mx.array([0, 256, 128, 256], dtype=mx.int32),
        256,
        scale=scale,
        start=0,
        rows=4,
        planar=False,
        return_lse=True,
    )
    mx.eval(o_e0, l_e0)
    assert float(mx.max(mx.abs(o_e0[0])).item()) == 0.0 and float(mx.max(l_e0[0]).item()) <= -1e37
    assert np.all(np.isfinite(np.asarray(o_e0[1:]))), "load_slot read poisoned empty slot 0!"
    ref_e0 = _fp64_reference_attention(
        q5[:4],
        mx.broadcast_to(kp[:, :, :256, :], (4, 4, 256, 256)),
        mx.broadcast_to(vp[:, :, :256, :], (4, 4, 256, 256)),
        [0, 256, 128, 256],
        scale=scale,
    )
    diff_e0 = float(np.max(np.abs(np.asarray(o_e0, dtype=np.float64) - ref_e0)))
    assert diff_e0 <= 0.01, f"Direct rows=4 empty-slot-0 load_slot mismatch: diff={diff_e0}"


@pytest.mark.parametrize("b_act", [2, 5, 8])
def test_hydragen_dynamic_aliased_sparse_prefix_and_cow_invalidation_gpu(b_act: int) -> None:
    """Verify dynamic aliased placement-sparse Hydragen (`n_pre=2048`, `start=2048` suffix) + mid-wave CoW invalidation."""
    _require_gpu()
    caps = probe_sparse_kv_capabilities()
    if not caps.available:
        pytest.skip(f"Metal 4 placement sparse unavailable: {caps.reason}")

    rng = np.random.default_rng(7700 + b_act)
    scale = 256 ** -0.5
    n_pre = 2048
    max_suf = 64
    pool = SparseKvPagePool(max_phys_pages=4096, slab_pages=512)
    try:
        kv = RollingKVCache(b_slots=b_act, cap=n_pre + max_suf + 64, n_kv=4, head_dim=256, sparse_pool=pool)
        kp = mx.array(rng.standard_normal((1, 4, n_pre, 256)).astype(np.float32)).astype(mx.bfloat16)
        vp = mx.array(rng.standard_normal((1, 4, n_pre, 256)).astype(np.float32)).astype(mx.bfloat16)
        kv.scatter_prefill(0, kp, vp, start_pos=0)
        for sid in range(1, b_act):
            assert kv.alias_prefix_from_slot(0, sid, n_pre) == n_pre

        vlens = [n_pre + ((i * 17) % (max_suf + 1)) for i in range(b_act)]
        vlens[0] = n_pre  # include an exact zero-suffix slot
        kl = mx.array(rng.standard_normal((b_act, 4, max_suf, 256)).astype(np.float32)).astype(mx.bfloat16)
        vl = mx.array(rng.standard_normal((b_act, 4, max_suf, 256)).astype(np.float32)).astype(mx.bfloat16)
        kv.scatter_prefill_batch(list(range(b_act)), kl, vl, start_pos=n_pre)

        q = mx.array(rng.standard_normal((b_act, 16, 1, 256)).astype(np.float32)).astype(mx.bfloat16)
        o_hyd = kv.attend_rolling_decode(
            q, list(range(b_act)), vlens, scale=scale, max_valid=max(vlens), use_hydragen=True
        )
        o_ref = kv.attend_rolling_decode(
            q, list(range(b_act)), vlens, scale=scale, max_valid=max(vlens), use_hydragen=False
        )
        mx.eval(o_hyd, o_ref)
        assert kv._hydragen_decode_calls == 1
        diff = float(mx.max(mx.abs(o_hyd.astype(mx.float32) - o_ref.astype(mx.float32))).item())
        assert diff <= 0.02, f"Sparse aliased Hydragen B={b_act} mismatch: diff={diff}"

        # Mid-wave CoW write into page 0 of slot 1 MUST break the aliased lease and preserve exact parity!
        k_cow = mx.array(rng.standard_normal((1, 4, 1, 256)).astype(np.float32)).astype(mx.bfloat16)
        v_cow = mx.array(rng.standard_normal((1, 4, 1, 256)).astype(np.float32)).astype(mx.bfloat16)
        kv.scatter_prefill(1, k_cow, v_cow, start_pos=0)
        assert kv._sparse_slot is not None
        assert kv._sparse_slot.common_aliased_prefix_tokens(list(range(b_act))) == 0

        o_post_hyd = kv.attend_rolling_decode(
            q, list(range(b_act)), vlens, scale=scale, max_valid=max(vlens), use_hydragen=True
        )
        o_post_ref = kv.attend_rolling_decode(
            q, list(range(b_act)), vlens, scale=scale, max_valid=max(vlens), use_hydragen=False
        )
        mx.eval(o_post_hyd, o_post_ref)
        assert kv._hydragen_decode_calls == 1  # did NOT fire stale aliased Hydragen!
        diff_post = float(mx.max(mx.abs(o_post_hyd.astype(mx.float32) - o_post_ref.astype(mx.float32))).item())
        assert diff_post == 0.0, f"Post-CoW fallback mismatch: diff={diff_post}"
        kv.close()
    finally:
        pool.close()
