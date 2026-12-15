"""CPU + Apple Silicon Metal tests for `fast_shared.moe_xort_mixed_metal` (`oMX-XORT` MoE)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from fast_shared import moe_xort_mixed_metal as omx
from fast_shared.xor_trellis_metal import (
    XORT_G128_PACKED_WORDS,
    XORT_GROUP_SIZE,
    dequantize_xor_trellis_np,
    pack_xort_g128_np,
)


def _gpu_available() -> bool:
    if os.environ.get("FAST_SILICON_CPU_ONLY", "").strip().lower() in ("1", "true", "yes", "on"):
        return False
    try:
        import mlx.core as mx

        return bool(mx.metal.is_available() and mx.default_device() == mx.gpu)
    except Exception:
        return False


def _make_random_xort_tensors(
    rng: np.random.Generator,
    e_cold: int,
    n_dim: int,
    k_dim: int,
    *,
    L: int = 12,
    scale_std: float = 0.015,
) -> tuple[np.ndarray, np.ndarray]:
    n_g128 = (k_dim + XORT_GROUP_SIZE - 1) // XORT_GROUP_SIZE
    codes = rng.integers(0, 4, size=(e_cold, n_dim, n_g128, XORT_GROUP_SIZE), dtype=np.uint8)
    bnd = rng.integers(0, 1 << (L - 2), size=(e_cold, n_dim, n_g128), dtype=np.uint32)
    scales = (rng.uniform(0.5, 1.5, size=(e_cold, n_dim, n_g128)) * scale_std).astype(np.float16)
    return pack_xort_g128_np(codes, bnd, scales, L=L)


def _make_random_hot_mxfp4(
    rng: np.random.Generator,
    n_hot: int,
    n_dim: int,
    k_dim: int,
    *,
    scale_std: float = 0.03,
) -> tuple[Any, Any, np.ndarray, np.ndarray]:
    import mlx.core as mx

    w_f32 = (rng.standard_normal((n_hot, n_dim, k_dim)) * scale_std).astype(np.float32)
    wq, sq = mx.quantize(mx.array(w_f32, dtype=mx.bfloat16), group_size=32, bits=4, mode="mxfp4")
    mx.eval(wq, sq)  # guard: allow-eval
    return wq, sq, np.asarray(wq, dtype=np.uint32), np.asarray(sq, dtype=np.uint8)


def _make_random_hot_affine_q4(
    rng: np.random.Generator,
    n_hot: int,
    n_dim: int,
    k_dim: int,
    *,
    scale_std: float = 0.03,
    scale_dtype: Any | None = None,
) -> tuple[Any, Any, Any, np.ndarray, np.ndarray, np.ndarray]:
    import mlx.core as mx

    dt = mx.bfloat16 if scale_dtype is None else scale_dtype
    w_f32 = (rng.standard_normal((n_hot, n_dim, k_dim)) * scale_std).astype(np.float32)
    wq, sq, bq = mx.quantize(mx.array(w_f32, dtype=dt), group_size=64, bits=4, mode="affine")
    mx.eval(wq, sq, bq)  # guard: allow-eval
    return (
        wq,
        sq,
        bq,
        np.asarray(wq, dtype=np.uint32),
        np.asarray(sq.astype(mx.float32), dtype=np.float32),  # guard: allow-fp32
        np.asarray(bq.astype(mx.float32), dtype=np.float32),  # guard: allow-fp32
    )


def _make_random_xort3_tensors(
    rng: np.random.Generator,
    n_hot: int,
    n_dim: int,
    k_dim: int,
    *,
    scale_std: float = 0.02,
) -> tuple[Any, Any, np.ndarray, np.ndarray]:
    import mlx.core as mx
    from fast_shared.xort3_metal import pack_xort3_g128_np

    n_g128 = (k_dim + XORT_GROUP_SIZE - 1) // XORT_GROUP_SIZE
    codes = rng.integers(0, 8, size=(n_hot, n_dim, n_g128, XORT_GROUP_SIZE), dtype=np.uint8)
    bnd = rng.integers(0, 1 << 10, size=(n_hot, n_dim, n_g128), dtype=np.uint32)
    scales = (rng.uniform(0.5, 1.5, size=(n_hot, n_dim, n_g128)) * scale_std).astype(np.float16)
    p_np, m_np = pack_xort3_g128_np(codes, bnd, scales)
    return mx.array(p_np, dtype=mx.uint32), mx.array(m_np, dtype=mx.uint32), p_np, m_np


# ---------------------------------------------------------------------------
# Pure-CPU Validation, Reference Oracle & CPU Fallback Tests
# ---------------------------------------------------------------------------


def test_omx_xort_validation_and_normalization_cpu() -> None:
    assert omx.normalize_hot_format(None) == "none"
    assert omx.normalize_hot_format("uniform-xort".replace("-", "_")) == "none"
    assert omx.normalize_hot_format("mxfp4") == "mxfp4"
    assert omx.normalize_hot_format("affine_q4_g64") == "affine_q4_g64"
    with pytest.raises(ValueError, match="Unsupported hot_format"):
        omx.normalize_hot_format("fp8")


def test_supports_windowed_xort_prefill_gating_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeMx:
        def __init__(self, device_name: str | None) -> None:
            self._info = {} if device_name is None else {"device_name": device_name}

        def device_info(self) -> dict[str, Any]:
            return dict(self._info)

    monkeypatch.setattr(omx, "_metal_active", lambda _mx: False)
    assert omx.supports_windowed_xort_prefill(_FakeMx("Apple M4 Pro")) is False

    monkeypatch.setattr(omx, "_metal_active", lambda _mx: True)
    assert omx.supports_windowed_xort_prefill(_FakeMx("Apple M4 Pro")) is True
    assert omx.supports_windowed_xort_prefill(_FakeMx("Apple M5")) is False
    assert omx.supports_windowed_xort_prefill(_FakeMx("Apple M4 Max")) is False
    assert omx.supports_windowed_xort_prefill(_FakeMx(None)) is False


def test_xort_48196f48_kernels_enforce_row_contiguous_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, dict[str, Any]] = {}

    class _FakeFast:
        @staticmethod
        def metal_kernel(**kwargs: Any) -> dict[str, Any]:
            captured[str(kwargs["name"])] = kwargs
            return kwargs

    class _FakeMx:
        fast = _FakeFast()

    monkeypatch.setattr(omx, "_OMX_QMV_KERNELS", {})
    omx._get_decode_routes_kernel(_FakeMx())
    omx._get_four_token_prefill_kernel(_FakeMx())
    omx._get_grouped_decode_qmv_kernel(_FakeMx(), has_bias=False, fused=True)

    assert captured["omx_xort_decode_routes"].get("ensure_row_contiguous") is True
    assert captured["omx_xort_prefill_4x4"].get("ensure_row_contiguous") is True
    assert captured["omx_xort_grouped_decode_bias0_act1"].get("ensure_row_contiguous") is True


def test_four_token_prefill_partial_group_tile_math_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    call_log: dict[str, Any] = {}

    class _FakeArray:
        def __init__(self, arr: np.ndarray, dtype: Any = None) -> None:
            self.arr = np.asarray(arr)
            self.dtype = dtype
            self.shape = self.arr.shape
            self.size = int(self.arr.size)

    class _FakeMx:
        uint32 = np.uint32
        float16 = np.float16

        @staticmethod
        def array(data: Any, dtype: Any = None) -> _FakeArray:
            return _FakeArray(np.asarray(data, dtype=dtype), dtype=dtype)

    def _fake_kernel(**kwargs: Any) -> list[str]:
        call_log.update(kwargs)
        return ["ok"]

    monkeypatch.setattr(omx, "_get_four_token_prefill_kernel", lambda _mx: _fake_kernel)
    monkeypatch.setattr(omx, "_get_u32_params", lambda _mx, *vals: tuple(vals))

    counts = np.array([0, 1, 4, 5, 9], dtype=np.int64)
    w = _FakeArray(np.empty((5, 2880, 2880), dtype=np.float16), dtype=np.float16)
    lhs = _FakeArray(np.arange(int(counts.sum()), dtype=np.uint32), dtype=np.uint32)
    x = _FakeArray(np.empty((4, 2880), dtype=np.float16), dtype=np.float16)

    out = omx._four_token_prefill(_FakeMx(), x, w, lhs, counts)
    assert out == "ok"
    groups_np = call_log["inputs"][3].arr
    expected_groups = np.array(
        [
            [0, 1, 1],
            [1, 5, 2],
            [5, 10, 3],
            [9, 10, 3],
            [10, 19, 4],
            [14, 19, 4],
            [18, 19, 4],
        ],
        dtype=np.uint32,
    )
    np.testing.assert_array_equal(groups_np, expected_groups)
    assert call_log["grid"] == (2880 // 4 * 32, 7, 1)
    assert call_log["threadgroup"] == (128, 1, 1)
    assert call_log["output_shapes"] == [(19, 2880)]
    assert call_log["output_dtypes"] == [np.float16]


def test_prefill_routing_window_validation_and_cpu_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    import mlx.core as mx

    monkeypatch.setattr(omx, "_metal_active", lambda _mx=None: False)
    rng = np.random.default_rng(224)
    width = 128
    gu_p, gu_m = _make_random_xort_tensors(rng, 4, 2 * width, width, L=12)
    dn_p, dn_m = _make_random_xort_tensors(rng, 4, width, width, L=12)
    x = mx.array(rng.standard_normal((12, width)), dtype=mx.float16)
    experts = mx.array([[0, 1]] * 6 + [[2, 3]] * 6, dtype=mx.uint32)
    weights = {
        "k_dim": width,
        "interm_dim": width,
        "L": 12,
        "gu_xort_packed": mx.array(gu_p),
        "gu_xort_meta": mx.array(gu_m),
        "dn_xort_packed": mx.array(dn_p),
        "dn_xort_meta": mx.array(dn_m),
        "prefill_dequant_min_m": 4,
    }

    for bad_window in (0, -1, -32):
        with pytest.raises(ValueError, match="prefill_routing_window must be positive"):
            omx.moe_xort_mixed_switch_glu(x, experts, prefill_routing_window=bad_window, **weights)

    ref = omx.moe_xort_mixed_switch_glu(x, experts, prefill_routing_window=None, **weights)
    win = omx.moe_xort_mixed_switch_glu(x, experts, prefill_routing_window=4, **weights)
    mx.eval(ref, win)
    np.testing.assert_array_equal(np.asarray(win), np.asarray(ref))


@pytest.mark.parametrize(
    ("m_tokens", "e_cold", "n_hot", "hot_format", "group_decode_tasks", "expect_grouped"),
    [
        (4, 32, 0, "none", True, True),
        (2, 32, 0, "none", True, True),
        (8, 32, 0, "none", True, True),
        (16, 32, 0, "none", True, True),
        (4, 128, 0, "none", True, True),
        (4, 248, 8, "xort3_g128", True, True),
        (4, 248, 8, "affine_q4_g64", True, True),
        (4, 0, 16, "xort3_g128", True, True),
        (1, 32, 0, "none", True, False),
        (17, 32, 0, "none", True, True),
        (64, 32, 0, "none", True, True),
        (65, 32, 0, "none", True, False),
        (4, 32, 0, "none", False, False),
    ],
)
def test_grouped_decode_dispatch_gating_cpu(
    monkeypatch: pytest.MonkeyPatch,
    m_tokens: int,
    e_cold: int,
    n_hot: int,
    hot_format: str,
    group_decode_tasks: bool,
    expect_grouped: bool,
) -> None:
    import mlx.core as mx

    dim = 2880
    top_k = 4
    calls: dict[str, int] = {
        "routes": 0,
        "routes_wide": 0,
        "grouped_gu": 0,
        "fused_gu": 0,
        "qmv_dn_routes": 0,
    }

    def _fake_validate(packed: Any, meta: Any, *, K: int, L: int = 12) -> tuple[int, int, int, bool]:
        return (int(packed.shape[0]), int(packed.shape[1]), (K + 127) // 128, False)

    def _fake_routes_kern(_mx: Any, *, wide: bool = False) -> Any:
        def _run(**kwargs: Any) -> list[Any]:
            calls["routes"] += 1
            if wide:
                calls["routes_wide"] += 1
            return [mx.zeros(kwargs["output_shapes"][0], dtype=mx.uint32)]

        return _run

    def _fake_grouped_decode(*args: Any, **kwargs: Any) -> Any:
        calls["grouped_gu"] += 1
        return mx.zeros((m_tokens * top_k, dim), dtype=mx.float16)

    def _fake_fused_gu(*args: Any, **kwargs: Any) -> Any:
        calls["fused_gu"] += 1
        return mx.zeros((m_tokens * top_k, dim), dtype=mx.float16)

    def _fake_qmv(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("decode_routes") is not None:
            calls["qmv_dn_routes"] += 1
        return mx.zeros((m_tokens * top_k, int(kwargs["n_dim"])), dtype=mx.float16)

    monkeypatch.setattr(omx, "_metal_active", lambda _mx=None: True)
    monkeypatch.setattr(omx, "validate_xort_g128_tensors", _fake_validate)
    monkeypatch.setattr(omx, "_get_decode_routes_kernel", _fake_routes_kern)
    monkeypatch.setattr(omx, "_launch_grouped_decode", _fake_grouped_decode)
    monkeypatch.setattr(omx, "_launch_omx_fused_gu_act_metal", _fake_fused_gu)
    monkeypatch.setattr(omx, "_launch_omx_qmv_metal", _fake_qmv)

    # Lightweight stub tensors (shapes only, never read by the stubbed kernels)
    x = mx.zeros((m_tokens, dim), dtype=mx.float16)
    experts = mx.zeros((m_tokens, top_k), dtype=mx.uint32)
    z_u32 = mx.zeros((1, 1, 1), dtype=mx.uint32)
    z_bf16 = mx.zeros((1, 1, 1), dtype=mx.bfloat16)
    gu_p = mx.broadcast_to(z_u32, (e_cold, 2 * dim, 1)) if e_cold > 0 else None
    gu_m = mx.broadcast_to(z_u32, (e_cold, 2 * dim, 1)) if e_cold > 0 else None
    dn_p = mx.broadcast_to(z_u32, (e_cold, dim, 1)) if e_cold > 0 else None
    dn_m = mx.broadcast_to(z_u32, (e_cold, dim, 1)) if e_cold > 0 else None
    gu_wh = gu_sh = gu_bh = dn_wh = dn_sh = dn_bh = None
    if hot_format == "xort3_g128" and n_hot > 0:
        n_g128 = (dim + 127) // 128
        gu_wh = mx.broadcast_to(z_u32, (n_hot, 2 * dim, n_g128 * 12))
        gu_sh = mx.broadcast_to(z_u32, (n_hot, 2 * dim, n_g128))
        dn_wh = mx.broadcast_to(z_u32, (n_hot, dim, n_g128 * 12))
        dn_sh = mx.broadcast_to(z_u32, (n_hot, dim, n_g128))
    elif hot_format == "affine_q4_g64" and n_hot > 0:
        gu_wh = mx.broadcast_to(z_u32, (n_hot, 2 * dim, dim // 8))
        gu_sh = mx.broadcast_to(z_bf16, (n_hot, 2 * dim, dim // 64))
        gu_bh = mx.broadcast_to(z_bf16, (n_hot, 2 * dim, dim // 64))
        dn_wh = mx.broadcast_to(z_u32, (n_hot, dim, dim // 8))
        dn_sh = mx.broadcast_to(z_bf16, (n_hot, dim, dim // 64))
        dn_bh = mx.broadcast_to(z_bf16, (n_hot, dim, dim // 64))

    out = omx.moe_xort_mixed_switch_glu(
        x,
        experts,
        k_dim=dim,
        interm_dim=dim,
        n_hot=n_hot,
        hot_format=hot_format,
        L=12,
        gu_w_hot=gu_wh,
        gu_s_hot=gu_sh,
        gu_b_hot=gu_bh,
        gu_xort_packed=gu_p,
        gu_xort_meta=gu_m,
        dn_w_hot=dn_wh,
        dn_s_hot=dn_sh,
        dn_b_hot=dn_bh,
        dn_xort_packed=dn_p,
        dn_xort_meta=dn_m,
        prefill_dequant_min_m=max(64, m_tokens + 1),
        fused_gu_max_m=max(128, m_tokens * top_k),
        group_decode_tasks=group_decode_tasks,
    )
    assert out.shape == (m_tokens, top_k, dim)
    if expect_grouped:
        expect_wide = int(m_tokens * top_k > 64)
        assert calls == {
            "routes": 1,
            "routes_wide": expect_wide,
            "grouped_gu": 1,
            "fused_gu": 0,
            "qmv_dn_routes": 1,
        }
    else:
        assert calls == {
            "routes": 0,
            "routes_wide": 0,
            "grouped_gu": 0,
            "fused_gu": 1,
            "qmv_dn_routes": 0,
        }

    assert omx.normalize_moe_act("clamped_swiglu") == "clamped_swiglu"
    assert omx.normalize_moe_act("silu") == "swiglu"
    assert omx.normalize_moe_act("gelu_approx") == "geglu"
    with pytest.raises(ValueError, match="Unsupported act"):
        omx.normalize_moe_act("relu2")

    assert omx.normalize_gu_layout("split") == "split"
    assert omx.normalize_gu_layout("interleaved") == "interleaved"
    with pytest.raises(ValueError, match="Unsupported gu_layout"):
        omx.normalize_gu_layout("chunked")

    with pytest.raises(ValueError, match="exceeds hard ceiling"):
        omx._validate_max_dequant_bytes(omx.HARD_MAX_PREFILL_DEQUANT_BYTES + 1)

    with pytest.raises(ValueError, match="requires n_hot == 0"):
        omx.moe_xort_mixed_switch_glu(
            np.zeros((1, 128), dtype=np.float32),
            np.zeros((1, 2), dtype=np.int32),
            k_dim=128,
            interm_dim=64,
            n_hot=2,
            hot_format="none",
        )


def test_omx_xort_numpy_dequant_and_act_reference_cpu() -> None:
    import mlx.core as mx

    rng = np.random.default_rng(101)
    wq_mx, sq_mx, wq_np, sq_np = _make_random_hot_mxfp4(rng, 2, 16, 128)
    ref_mx = mx.dequantize(wq_mx, sq_mx, group_size=32, bits=4, mode="mxfp4", dtype=mx.float32)  # guard: allow-fp32
    mx.eval(ref_mx)  # guard: allow-eval
    got_np = omx.dequantize_mxfp4_np(wq_np, sq_np)
    assert float(np.max(np.abs(got_np - np.asarray(ref_mx)))) == 0.0

    wa_mx, sa_mx, ba_mx, wa_np, sa_np, ba_np = _make_random_hot_affine_q4(
        rng, 2, 16, 128, scale_dtype=mx.float32  # guard: allow-fp32
    )
    ref_a = mx.dequantize(wa_mx, sa_mx, ba_mx, group_size=64, bits=4, mode="affine", dtype=mx.float32)  # guard: allow-fp32
    mx.eval(ref_a)  # guard: allow-eval
    got_a = omx.dequantize_affine_q4_g64_np(wa_np, sa_np, ba_np)
    assert float(np.max(np.abs(got_a - np.asarray(ref_a)))) < 1e-6

    # Also verify BF16-scale affine_q4_g64 matches MLX dequantize within 1 BF16 ULP
    wa_b, sa_b, ba_b, wa_bnp, sa_bnp, ba_bnp = _make_random_hot_affine_q4(
        rng, 2, 16, 128, scale_dtype=mx.bfloat16
    )
    ref_ab = mx.dequantize(wa_b, sa_b, ba_b, group_size=64, bits=4, mode="affine", dtype=mx.bfloat16)
    mx.eval(ref_ab)  # guard: allow-eval
    got_ab = omx.dequantize_affine_q4_g64_np(wa_bnp, sa_bnp, ba_bnp)
    assert float(np.max(np.abs(got_ab - np.asarray(ref_ab.astype(mx.float32))))) <= 5e-4  # guard: allow-fp32

    # Verify split vs interleaved equivalence
    g = rng.standard_normal((4, 16)).astype(np.float32) * 3.0
    u = rng.standard_normal((4, 16)).astype(np.float32) * 3.0
    gu_split = np.concatenate([g, u], axis=-1)
    gu_inter = np.stack([g, u], axis=-1).reshape(4, 32)
    for act in ("clamped_swiglu", "swiglu", "geglu"):
        y_s = omx.apply_moe_act_np(gu_split, act=act, gu_layout="split")
        y_i = omx.apply_moe_act_np(gu_inter, act=act, gu_layout="interleaved")
        assert float(np.max(np.abs(y_s - y_i))) == 0.0


def test_omx_xort_cpu_fallback_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    import mlx.core as mx

    monkeypatch.setenv("FAST_SILICON_CPU_ONLY", "1")
    rng = np.random.default_rng(202)
    e_total, n_hot, k_dim, i_dim = 8, 2, 128, 64
    e_cold = e_total - n_hot
    gu_wh, gu_sh, gu_wh_np, gu_sh_np = _make_random_hot_mxfp4(rng, n_hot, 2 * i_dim, k_dim)
    dn_wh, dn_sh, dn_wh_np, dn_sh_np = _make_random_hot_mxfp4(rng, n_hot, k_dim, i_dim)
    gu_xp, gu_xm = _make_random_xort_tensors(rng, e_cold, 2 * i_dim, k_dim, L=12)
    dn_xp, dn_xm = _make_random_xort_tensors(rng, e_cold, k_dim, i_dim, L=12)
    gu_b = (rng.standard_normal((e_total, 2 * i_dim)) * 0.01).astype(np.float16)
    dn_b = (rng.standard_normal((e_total, k_dim)) * 0.01).astype(np.float16)

    x_np = (rng.standard_normal((3, k_dim)) * 0.2).astype(np.float32)
    x_bf = mx.array(x_np, dtype=mx.bfloat16)
    mx.eval(x_bf)  # guard: allow-eval
    x_ref_np = np.asarray(x_bf.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
    eids = np.array([[0, 3], [1, 5], [2, 7]], dtype=np.int32)
    scores = np.array([[0.6, 0.4], [0.7, 0.3], [0.55, 0.45]], dtype=np.float32)
    resid = mx.array((rng.standard_normal((3, k_dim)) * 0.04).astype(np.float32), dtype=mx.bfloat16)
    mx.eval(resid)  # guard: allow-eval
    resid_ref = np.asarray(resid.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32

    out = omx.moe_xort_mixed_switch_glu(
        x_bf,
        mx.array(eids, dtype=mx.uint32),
        k_dim=k_dim,
        interm_dim=i_dim,
        n_hot=n_hot,
        hot_format="mxfp4",
        L=12,
        act="clamped_swiglu",
        gu_w_hot=gu_wh,
        gu_s_hot=gu_sh,
        gu_xort_packed=mx.array(gu_xp, dtype=mx.uint32),
        gu_xort_meta=mx.array(gu_xm, dtype=mx.uint32),
        dn_w_hot=dn_wh,
        dn_s_hot=dn_sh,
        dn_xort_packed=mx.array(dn_xp, dtype=mx.uint32),
        dn_xort_meta=mx.array(dn_xm, dtype=mx.uint32),
        gu_bias=mx.array(gu_b, dtype=mx.float16),
        dn_bias=mx.array(dn_b, dtype=mx.float16),
        scores=mx.array(scores, dtype=mx.float32),  # guard: allow-fp32
        residual=resid,
    )
    mx.eval(out)  # guard: allow-eval
    assert out.dtype == mx.bfloat16

    ref = omx.reference_omx_xort_moe_np(
        x_ref_np,
        eids,
        k_dim=k_dim,
        interm_dim=i_dim,
        n_hot=n_hot,
        hot_format="mxfp4",
        L=12,
        act="clamped_swiglu",
        gu_w_hot=gu_wh_np,
        gu_s_hot=gu_sh_np,
        gu_xort_packed=gu_xp,
        gu_xort_meta=gu_xm,
        dn_w_hot=dn_wh_np,
        dn_s_hot=dn_sh_np,
        dn_xort_packed=dn_xp,
        dn_xort_meta=dn_xm,
        gu_bias=gu_b,
        dn_bias=dn_b,
        scores=scores,
        residual=resid_ref,
    )
    got = np.asarray(out.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
    assert float(np.max(np.abs(got - ref))) <= 1e-3

    # Also verify m_tasks == 0 cleanly wraps a NumPy residual array
    zero_x = np.zeros((0, k_dim), dtype=np.float32)
    zero_e = np.zeros((0, 2), dtype=np.uint32)
    zero_s = np.zeros((0, 2), dtype=np.float32)
    zero_r = np.zeros((0, k_dim), dtype=np.float32)
    out_zero = omx.moe_xort_mixed_switch_glu(
        zero_x, zero_e, k_dim=k_dim, interm_dim=i_dim, scores=zero_s, residual=zero_r
    )
    assert tuple(out_zero.shape) == (0, k_dim) and out_zero.dtype == mx.bfloat16


def test_omx_xort_spill_guard_zero_spill_and_const_device_cpu() -> None:
    """Pure-CPU Mach-O Field-14 stack-spill (0 B) and const_device audit on host Metal compiler."""
    from fast_shared.spill_guard import (
        _CollectorCtx,
        audit_kernel_specs,
        detect_host_metal_info,
        is_metal_compiler_available,
    )

    if not is_metal_compiler_available():
        pytest.skip("Metal.framework CPU compiler unavailable on this host")

    import mlx.core as mx

    info = detect_host_metal_info()
    ctx = _CollectorCtx(Path.cwd(), "fast-shared", "fast_shared.moe_xort_mixed_metal")
    base_ov = {
        "packed": "const device uint*",
        "meta": "const device uint*",
        "pal_dev": "const device half*",
        "w_hot": "const device uint*",
        "lhs_indices": "const device uint*",
        "rhs_indices": "const device uint*",
        "params": "const device uint*",
    }
    for L in (12, 14):
        for hot_fmt in ("none", "mxfp4", "affine_q4_g64"):
            ov = dict(base_ov)
            tdefs = {"T": "bfloat16_t", "ScalarT": "half"}
            if hot_fmt == "mxfp4":
                ov["s_hot"] = "const device uchar*"
            elif hot_fmt == "affine_q4_g64":
                ov["s_hot"] = "const device bfloat16_t*"
                ov["b_hot"] = "const device bfloat16_t*"
                tdefs["ScaleT"] = "bfloat16_t"
            ov["bias"] = "const device half*"
            ctx.capture_one(
                f"qmv_l{L}_{hot_fmt}_b1",
                omx,
                lambda depth=L, hf=hot_fmt: omx._get_omx_xort_qmv_kernel(
                    mx, L=depth, hot_format=hf, k_lanes=8, rn=2, tg_simds=2, k_mod64=True, has_bias=True, dtype_tag="bf16_f16"
                ),
                hot_path="oMX-XORT MoE QMV",
                t_metal="bfloat16_t",
                template_defs=tdefs,
                buf_overrides=ov,
            )
            for act in ("clamped_swiglu", "swiglu", "geglu"):
                ctx.capture_one(
                    f"fused_gu_l{L}_{hot_fmt}_{act}",
                    omx,
                    lambda depth=L, hf=hot_fmt, a=act: omx._get_omx_xort_fused_gu_act_kernel(
                        mx, L=depth, hot_format=hf, act=a, gu_layout="split", k_lanes=8, tg_simds=2, k_mod64=True, has_bias=True, dtype_tag="bf16_f16"
                    ),
                    hot_path="oMX-XORT Fused Gate-Up-Act",
                    t_metal="bfloat16_t",
                    template_defs=tdefs,
                    buf_overrides=ov,
                )

    results = audit_kernel_specs(ctx.specs, max_workers=4, host_info=info)
    assert len(results) == 24
    for r in results:
        assert r.compile_ok and r.status == "ok", f"{r.label}: {r.compile_error}"
        assert r.spill_bytes == 0, f"{r.label} spilled {r.spill_bytes} B on {info.gpu_generation}"
        assert r.tg_sram_bytes == 0, f"{r.label} used {r.tg_sram_bytes} B TG SRAM"
        assert not r.const_device_violation, f"{r.label}: {r.const_device_error}"

    # Verify new xort3_g128 (4 KiB TG-aliased palette, has_cold=True/False) also audit at 0 B spill
    ctx3 = _CollectorCtx(Path.cwd(), "fast-shared", "fast_shared.moe_xort_mixed_metal")
    ov3 = dict(base_ov)
    ov3["s_hot"] = "const device uint*"
    ov3["pal3_dev"] = "const device half*"
    ov3["bias"] = "const device half*"
    tdefs3 = {"T": "bfloat16_t", "ScalarT": "half"}
    for L in (12, 14):
        for has_cold in (True, False):
            hc = int(has_cold)
            ctx3.capture_one(
                f"qmv_l{L}_xort3_g128_hc{hc}_b1",
                omx,
                lambda depth=L, hc_b=has_cold: omx._get_omx_xort_qmv_kernel(
                    mx, L=depth, hot_format="xort3_g128", k_lanes=8, rn=2, tg_simds=2, k_mod64=True, has_bias=True, has_cold=hc_b, dtype_tag="bf16_f16"
                ),
                hot_path="oMX-XORT32 MoE QMV",
                t_metal="bfloat16_t",
                template_defs=tdefs3,
                buf_overrides=ov3,
            )
            for act in ("clamped_swiglu", "swiglu", "geglu"):
                ctx3.capture_one(
                    f"fused_gu_l{L}_xort3_g128_hc{hc}_{act}",
                    omx,
                    lambda depth=L, hc_b=has_cold, a=act: omx._get_omx_xort_fused_gu_act_kernel(
                        mx, L=depth, hot_format="xort3_g128", act=a, gu_layout="split", k_lanes=8, tg_simds=2, k_mod64=True, has_bias=True, has_cold=hc_b, dtype_tag="bf16_f16"
                    ),
                    hot_path="oMX-XORT32 Fused Gate-Up-Act",
                    t_metal="bfloat16_t",
                    template_defs=tdefs3,
                    buf_overrides=ov3,
                )
    results3 = audit_kernel_specs(ctx3.specs, max_workers=4, host_info=info)
    assert len(results3) == 16
    for r in results3:
        assert r.compile_ok and r.status == "ok", f"{r.label}: {r.compile_error}"
        assert r.spill_bytes == 0, f"{r.label} spilled {r.spill_bytes} B on {info.gpu_generation}"
        assert r.tg_sram_bytes == 4096, f"{r.label} used {r.tg_sram_bytes} B TG SRAM (expected 4096)"
        assert not r.const_device_violation, f"{r.label}: {r.const_device_error}"


# ---------------------------------------------------------------------------
# GPU Parity, Small-Buffer Constant-Promotion & E=128 Chunked Prefill Tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _gpu_available(), reason="Apple Silicon Metal GPU required")
@pytest.mark.parametrize("batch_size", [1, 4, 16])
@pytest.mark.parametrize(
    ("num_experts", "n_hot", "hot_format"),
    [
        (32, 0, "none"),
        (32, 8, "mxfp4"),
        (32, 8, "affine_q4_g64"),
        (128, 0, "none"),
        (128, 8, "mxfp4"),
        (128, 8, "affine_q4_g64"),
    ],
)
def test_omx_xort_gpu_parity_matrix(
    batch_size: int,
    num_experts: int,
    n_hot: int,
    hot_format: str,
) -> None:
    """Verify <= 1e-3 BF16 max abs parity vs exact FP32 reference across B=1,4,16, E=32,128, hot formats."""
    import mlx.core as mx

    rng = np.random.default_rng(1000 + batch_size * 17 + num_experts + n_hot)
    # Use K=320 (K % 128 == 64, K % 64 == 0, exact structural match to gpt-oss K=2880!) and I=128
    k_dim, i_dim, top_k = 320, 128, 4
    e_cold = num_experts - n_hot

    gu_wh = gu_sh = gu_bh = dn_wh = dn_sh = dn_bh = None
    gu_wh_np = gu_sh_np = gu_bh_np = dn_wh_np = dn_sh_np = dn_bh_np = None
    if hot_format == "mxfp4":
        gu_wh, gu_sh, gu_wh_np, gu_sh_np = _make_random_hot_mxfp4(rng, n_hot, 2 * i_dim, k_dim, scale_std=0.02)
        dn_wh, dn_sh, dn_wh_np, dn_sh_np = _make_random_hot_mxfp4(rng, n_hot, k_dim, i_dim, scale_std=0.02)
    elif hot_format == "affine_q4_g64":
        gu_wh, gu_sh, gu_bh, gu_wh_np, gu_sh_np, gu_bh_np = _make_random_hot_affine_q4(
            rng, n_hot, 2 * i_dim, k_dim, scale_std=0.02
        )
        dn_wh, dn_sh, dn_bh, dn_wh_np, dn_sh_np, dn_bh_np = _make_random_hot_affine_q4(
            rng, n_hot, k_dim, i_dim, scale_std=0.02
        )

    gu_xp_np, gu_xm_np = _make_random_xort_tensors(rng, e_cold, 2 * i_dim, k_dim, L=12, scale_std=0.008)
    dn_xp_np, dn_xm_np = _make_random_xort_tensors(rng, e_cold, k_dim, i_dim, L=12, scale_std=0.008)
    gu_b_np = (rng.standard_normal((num_experts, 2 * i_dim)) * 0.01).astype(np.float16)
    dn_b_np = (rng.standard_normal((num_experts, k_dim)) * 0.01).astype(np.float16)

    x_bf = mx.array((rng.standard_normal((batch_size, k_dim)) * 0.15).astype(np.float32), dtype=mx.bfloat16)
    resid_bf = mx.array((rng.standard_normal((batch_size, k_dim)) * 0.03).astype(np.float32), dtype=mx.bfloat16)
    mx.eval(x_bf, resid_bf)  # guard: allow-eval
    x_ref = np.asarray(x_bf.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
    resid_ref = np.asarray(resid_bf.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32

    # Ensure every batch row hits BOTH hot (when n_hot > 0) and cold experts
    eids_np = np.empty((batch_size, top_k), dtype=np.int32)
    for b in range(batch_size):
        if n_hot > 0:
            hot_picks = rng.choice(n_hot, size=2, replace=False)
            cold_picks = rng.choice(np.arange(n_hot, num_experts), size=2, replace=False)
            eids_np[b] = np.concatenate([hot_picks, cold_picks])
        else:
            eids_np[b] = rng.choice(num_experts, size=top_k, replace=False)
    scores_np = rng.dirichlet(np.ones(top_k), size=batch_size).astype(np.float32)

    out_mx = omx.moe_xort_mixed_switch_glu(
        x_bf,
        mx.array(eids_np, dtype=mx.uint32),
        k_dim=k_dim,
        interm_dim=i_dim,
        n_hot=n_hot,
        hot_format=hot_format,
        L=12,
        act="clamped_swiglu",
        gu_layout="split",
        gu_w_hot=gu_wh,
        gu_s_hot=gu_sh,
        gu_b_hot=gu_bh,
        gu_xort_packed=mx.array(gu_xp_np, dtype=mx.uint32),
        gu_xort_meta=mx.array(gu_xm_np, dtype=mx.uint32),
        dn_w_hot=dn_wh,
        dn_s_hot=dn_sh,
        dn_b_hot=dn_bh,
        dn_xort_packed=mx.array(dn_xp_np, dtype=mx.uint32),
        dn_xort_meta=mx.array(dn_xm_np, dtype=mx.uint32),
        gu_bias=mx.array(gu_b_np, dtype=mx.float16),
        dn_bias=mx.array(dn_b_np, dtype=mx.float16),
        scores=mx.array(scores_np, dtype=mx.float32),  # guard: allow-fp32
        residual=resid_bf,
        prefill_dequant_min_m=16,
        prefill_min_toks_per_expert=2,
    )
    mx.eval(out_mx)  # guard: allow-eval
    assert out_mx.dtype == mx.bfloat16
    assert tuple(out_mx.shape) == (batch_size, k_dim)

    ref_np = omx.reference_omx_xort_moe_np(
        x_ref,
        eids_np,
        k_dim=k_dim,
        interm_dim=i_dim,
        n_hot=n_hot,
        hot_format=hot_format,
        L=12,
        act="clamped_swiglu",
        gu_layout="split",
        gu_w_hot=gu_wh_np,
        gu_s_hot=gu_sh_np,
        gu_b_hot=gu_bh_np,
        gu_xort_packed=gu_xp_np,
        gu_xort_meta=gu_xm_np,
        dn_w_hot=dn_wh_np,
        dn_s_hot=dn_sh_np,
        dn_b_hot=dn_bh_np,
        dn_xort_packed=dn_xp_np,
        dn_xort_meta=dn_xm_np,
        gu_bias=gu_b_np,
        dn_bias=dn_b_np,
        scores=scores_np,
        residual=resid_ref,
    )
    got_np = np.asarray(out_mx.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
    max_abs = float(np.max(np.abs(got_np - ref_np)))
    assert max_abs <= 1e-3, (
        f"Parity failed for B={batch_size}, E={num_experts}, n_hot={n_hot}, fmt={hot_format}: max_abs={max_abs:.6f}"
    )


@pytest.mark.skipif(not _gpu_available(), reason="Apple Silicon Metal GPU required")
@pytest.mark.parametrize("act", ["clamped_swiglu", "swiglu", "geglu"])
@pytest.mark.parametrize("gu_layout", ["split", "interleaved"])
@pytest.mark.parametrize("in_dtype_name", ["bfloat16", "float16"])
def test_omx_xort_gpu_acts_layouts_dtypes_and_small_buffers(
    act: str,
    gu_layout: str,
    in_dtype_name: str,
) -> None:
    """Verify all activations, split/interleaved layouts, FP16/BF16 inputs, and <= 4 KiB small buffers."""
    import mlx.core as mx

    in_dt = mx.bfloat16 if in_dtype_name == "bfloat16" else mx.float16
    rng = np.random.default_rng(707 + len(act) + len(gu_layout))
    # Tiny <= 4 KiB buffers: K=128, I=32, E=4, B=1 -> x=256B, bias=512B, packed=2048B (< 4 KiB!)
    e_total, n_hot, k_dim, i_dim = 4, 2, 128, 32
    e_cold = e_total - n_hot
    gu_wh, gu_sh, gu_wh_np, gu_sh_np = _make_random_hot_mxfp4(rng, n_hot, 2 * i_dim, k_dim, scale_std=0.025)
    dn_wh, dn_sh, dn_wh_np, dn_sh_np = _make_random_hot_mxfp4(rng, n_hot, k_dim, i_dim, scale_std=0.025)
    gu_xp_np, gu_xm_np = _make_random_xort_tensors(rng, e_cold, 2 * i_dim, k_dim, L=14, scale_std=0.01)
    dn_xp_np, dn_xm_np = _make_random_xort_tensors(rng, e_cold, k_dim, i_dim, L=14, scale_std=0.01)
    gb_np = (rng.standard_normal((e_total, i_dim)) * 0.01).astype(np.float16)
    ub_np = (rng.standard_normal((e_total, i_dim)) * 0.01).astype(np.float16)
    gu_b_ref = (
        np.concatenate([gb_np, ub_np], axis=-1)
        if gu_layout == "split"
        else np.stack([gb_np, ub_np], axis=-1).reshape(e_total, 2 * i_dim)
    )

    x_mx = mx.array((rng.standard_normal((1, k_dim)) * 0.2).astype(np.float32), dtype=in_dt)
    mx.eval(x_mx)  # guard: allow-eval
    assert x_mx.nbytes <= 4096
    x_ref = np.asarray(x_mx.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
    eids_np = np.array([[0, 2]], dtype=np.int32)

    out_mx = omx.moe_xort_mixed_switch_glu(
        x_mx,
        mx.array(eids_np, dtype=mx.uint32),
        k_dim=k_dim,
        interm_dim=i_dim,
        n_hot=n_hot,
        hot_format="mxfp4",
        L=14,
        act=act,
        gu_layout=gu_layout,
        gu_w_hot=gu_wh,
        gu_s_hot=gu_sh,
        gu_xort_packed=mx.array(gu_xp_np, dtype=mx.uint32),
        gu_xort_meta=mx.array(gu_xm_np, dtype=mx.uint32),
        dn_w_hot=dn_wh,
        dn_s_hot=dn_sh,
        dn_xort_packed=mx.array(dn_xp_np, dtype=mx.uint32),
        dn_xort_meta=mx.array(dn_xm_np, dtype=mx.uint32),
        gate_bias=mx.array(gb_np, dtype=mx.float16),
        up_bias=mx.array(ub_np, dtype=mx.float16),
        dn_bias=None,
    )
    mx.eval(out_mx)  # guard: allow-eval
    assert out_mx.dtype == in_dt

    ref_np = omx.reference_omx_xort_moe_np(
        x_ref,
        eids_np,
        k_dim=k_dim,
        interm_dim=i_dim,
        n_hot=n_hot,
        hot_format="mxfp4",
        L=14,
        act=act,
        gu_layout=gu_layout,
        gu_w_hot=gu_wh_np,
        gu_s_hot=gu_sh_np,
        gu_xort_packed=gu_xp_np,
        gu_xort_meta=gu_xm_np,
        dn_w_hot=dn_wh_np,
        dn_s_hot=dn_sh_np,
        dn_xort_packed=dn_xp_np,
        dn_xort_meta=dn_xm_np,
        gu_bias=gu_b_ref,
        dn_bias=None,
    )
    got_np = np.asarray(out_mx.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
    max_abs = float(np.max(np.abs(got_np - ref_np)))
    assert max_abs <= 1e-3, f"act={act}, layout={gu_layout}, dt={in_dtype_name}: max_abs={max_abs:.6f}"


@pytest.mark.skipif(not _gpu_available(), reason="Apple Silicon Metal GPU required")
def test_omx_xort_prefill_e128_m256_bounded_chunk_dequant_never_full_e(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify E=128, M=256 prefill strictly bounds per-chunk dequant bytes and NEVER dequantizes all E."""
    import mlx.core as mx

    rng = np.random.default_rng(909)
    num_experts, n_hot, k_dim, i_dim, batch_m, top_k = 128, 8, 256, 128, 256, 4
    e_cold = num_experts - n_hot

    gu_wh, gu_sh, gu_wh_np, gu_sh_np = _make_random_hot_mxfp4(rng, n_hot, 2 * i_dim, k_dim, scale_std=0.02)
    dn_wh, dn_sh, dn_wh_np, dn_sh_np = _make_random_hot_mxfp4(rng, n_hot, k_dim, i_dim, scale_std=0.02)
    gu_xp_np, gu_xm_np = _make_random_xort_tensors(rng, e_cold, 2 * i_dim, k_dim, L=12, scale_std=0.008)
    dn_xp_np, dn_xm_np = _make_random_xort_tensors(rng, e_cold, k_dim, i_dim, L=12, scale_std=0.008)

    # Set a tight chunk budget (512 KiB) so E=120 cold experts MUST split across many small chunks!
    # 1 gate_up expert = 256 * 256 * 2 B = 128 KiB -> max 4 experts per chunk (vs 120 full-E = 15 MiB!)
    tight_budget = 512 * 1024
    observed_deq_bytes: list[int] = []
    observed_e_chunks: list[int] = []
    orig_deq = omx.dequantize_xor_trellis_metal

    def _spy_deq(
        packed: Any,
        meta: Any,
        *,
        K: int,
        L: int = 14,
        dtype: Any | None = None,
        active_experts: Any | None = None,
    ) -> Any:
        e_sub = int(packed.shape[0]) if active_experts is None else int(active_experts.size)
        n_sub = int(packed.shape[1])
        eb = 4 if dtype == mx.float32 else 2
        observed_e_chunks.append(e_sub)
        observed_deq_bytes.append(e_sub * n_sub * int(K) * eb)
        return orig_deq(packed, meta, K=K, L=L, dtype=dtype, active_experts=active_experts)

    monkeypatch.setattr(omx, "dequantize_xor_trellis_metal", _spy_deq)

    x_bf = mx.array((rng.standard_normal((batch_m, k_dim)) * 0.12).astype(np.float32), dtype=mx.bfloat16)
    mx.eval(x_bf)  # guard: allow-eval
    x_ref = np.asarray(x_bf.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
    eids_np = np.array([rng.choice(num_experts, size=top_k, replace=False) for _ in range(batch_m)], dtype=np.int32)
    scores_np = rng.dirichlet(np.ones(top_k), size=batch_m).astype(np.float32)

    out_mx = omx.moe_xort_mixed_switch_glu(
        x_bf,
        mx.array(eids_np, dtype=mx.uint32),
        k_dim=k_dim,
        interm_dim=i_dim,
        n_hot=n_hot,
        hot_format="mxfp4",
        L=12,
        act="clamped_swiglu",
        gu_w_hot=gu_wh,
        gu_s_hot=gu_sh,
        gu_xort_packed=mx.array(gu_xp_np, dtype=mx.uint32),
        gu_xort_meta=mx.array(gu_xm_np, dtype=mx.uint32),
        dn_w_hot=dn_wh,
        dn_s_hot=dn_sh,
        dn_xort_packed=mx.array(dn_xp_np, dtype=mx.uint32),
        dn_xort_meta=mx.array(dn_xm_np, dtype=mx.uint32),
        scores=mx.array(scores_np, dtype=mx.float32),  # guard: allow-fp32
        prefill_dequant_min_m=16,
        prefill_min_toks_per_expert=4,
        prefill_dequant_max_bytes=tight_budget,
    )
    mx.eval(out_mx)  # guard: allow-eval

    assert len(observed_deq_bytes) >= 2, "Expected multi-chunk active-expert dequantization"
    assert max(observed_e_chunks) < e_cold, f"Must NEVER dequantize all {e_cold} cold experts at once"
    assert max(observed_deq_bytes) <= tight_budget, (
        f"Chunk dequant {max(observed_deq_bytes)} B exceeded budget {tight_budget} B"
    )

    ref_np = omx.reference_omx_xort_moe_np(
        x_ref,
        eids_np,
        k_dim=k_dim,
        interm_dim=i_dim,
        n_hot=n_hot,
        hot_format="mxfp4",
        L=12,
        act="clamped_swiglu",
        gu_w_hot=gu_wh_np,
        gu_s_hot=gu_sh_np,
        gu_xort_packed=gu_xp_np,
        gu_xort_meta=gu_xm_np,
        dn_w_hot=dn_wh_np,
        dn_s_hot=dn_sh_np,
        dn_xort_packed=dn_xp_np,
        dn_xort_meta=dn_xm_np,
        scores=scores_np,
    )
    got_np = np.asarray(out_mx.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
    max_abs = float(np.max(np.abs(got_np - ref_np)))
    assert max_abs <= 1e-3, f"E=128 M=256 chunked prefill parity max_abs={max_abs:.6f}"


@pytest.mark.skipif(not _gpu_available(), reason="Apple Silicon Metal GPU required")
@pytest.mark.parametrize("batch", range(2, 9))
def test_grouped_decode_preserves_each_routed_row(batch: int) -> None:
    import mlx.core as mx

    rng = np.random.default_rng(92)
    tasks, width, rows = 4 * batch, 2880, 16
    packed, meta = _make_random_xort_tensors(rng, 32, rows, width)
    common = dict(n_dim=rows, k_dim=width, n_hot=0, hot_format="none", L=12,
                  w_hot=None, s_hot=None, b_hot=None, xort_packed=mx.array(packed),
                  xort_meta=mx.array(meta))
    x = mx.array(rng.normal(size=(tasks, width)).astype(np.float16))
    bias = mx.array(rng.normal(size=(32, rows)).astype(np.float16))
    ids = np.arange(tasks, dtype=np.uint32)
    # At B=8 these expert runs (before shuffling) have sizes 1 through 7, then 4.
    uneven = np.repeat(np.arange(8), [1, 2, 3, 4, 5, 6, 7, 4])[:tasks]
    for assignment in (ids, rng.permutation(uneven)):
        experts = mx.array(assignment, dtype=mx.uint32)
        routes = omx._get_decode_routes_kernel(mx)(
            inputs=[experts, omx._get_u32_params(mx, tasks)],
            grid=(tasks, 1, 1), threadgroup=(32, 1, 1),
            output_shapes=[(tasks,)], output_dtypes=[mx.uint32],
        )[0]
        for lhs, inline_bias in ((ids // 4, bias), (ids, None)):
            args = (mx, x, mx.array(lhs), experts)
            reference = omx._launch_omx_qmv_metal(*args, **common, bias=inline_bias)
            grouped = omx._launch_omx_qmv_metal(*args, **common, bias=inline_bias, decode_routes=routes)
            np.testing.assert_array_equal(np.asarray(grouped.view(mx.uint16)), np.asarray(reference.view(mx.uint16)))
        if batch <= 4:
            gu_args = (mx, x, mx.array(ids // 4), experts)
            gu_kwargs = {k: v for k, v in common.items() if k != "n_dim"}
            reference = omx._launch_omx_fused_gu_act_metal(
                *gu_args, **gu_kwargs, interm_dim=rows // 2, act="clamped_swiglu",
                gu_layout="split", swiglu_limit=7.0, swiglu_alpha=1.702, bias=bias,
            )
            grouped = omx._launch_grouped_decode(
                *gu_args, routes, common["xort_packed"], common["xort_meta"],
                bias, rows, width, (7.0, 1.702),
            )
            np.testing.assert_array_equal(np.asarray(grouped.view(mx.uint16)), np.asarray(reference.view(mx.uint16)))


@pytest.mark.skipif(not _gpu_available(), reason="Apple Silicon Metal GPU required")
def test_windowed_prefill_keeps_sparse_routes_and_reuses_dense_weights(monkeypatch):
    import mlx.core as mx

    rng = np.random.default_rng(907)
    width = 128
    up, up_meta = _make_random_xort_tensors(rng, 4, 2 * width, width)
    down, down_meta = _make_random_xort_tensors(rng, 4, width, width)
    weights = {
        "k_dim": width, "interm_dim": width, "L": 12,
        "gu_xort_packed": mx.array(up), "gu_xort_meta": mx.array(up_meta),
        "dn_xort_packed": mx.array(down), "dn_xort_meta": mx.array(down_meta),
    }
    # Expert 2 gets six assignments in the first window and twenty in the second.
    experts = mx.array([[0, 1]] * 26 + [[0, 2]] * 6 + [[0, 2]] * 20 + [[1, 3]] * 12)
    x = mx.array(rng.standard_normal((64, width)), dtype=mx.float16)
    decoded_experts = []
    sparse_assignments = []
    original_unpack = omx.dequantize_xor_trellis_metal
    original_qmv = omx._launch_omx_qmv_metal

    def unpack(packed, meta, **kwargs):
        active = kwargs.get("active_experts")
        decoded_experts.append(packed.shape[0] if active is None else active.size)
        return original_unpack(packed, meta, **kwargs)

    def qmv(mx, x, lhs, rhs, **kwargs):
        sparse_assignments.append(np.asarray(rhs).tolist())
        return original_qmv(mx, x, lhs, rhs, **kwargs)

    monkeypatch.setattr(omx, "dequantize_xor_trellis_metal", unpack)
    monkeypatch.setattr(omx, "_launch_omx_qmv_metal", qmv)
    reference = mx.concatenate([
        omx.moe_xort_mixed_switch_glu(x[start:start+32], experts[start:start+32], **weights)
        for start in (0, 32)
    ])
    mx.eval(reference)
    original_decoded = sum(decoded_experts)
    assert sparse_assignments == [[2] * 6] * 2
    decoded_experts.clear()
    sparse_assignments.clear()
    result = omx.moe_xort_mixed_switch_glu(x, experts, prefill_routing_window=32, **weights)
    mx.eval(result)
    assert sparse_assignments == [[2] * 6] * 2
    assert sum(decoded_experts) < original_decoded
    np.testing.assert_array_equal(np.asarray(result), np.asarray(reference))


@pytest.mark.skipif(not _gpu_available(), reason="requires Metal")
@pytest.mark.parametrize("width", [2880, 5760])
def test_four_token_prefill_matches_indexed_gemv_with_partial_groups(width):
    import mlx.core as mx

    if not omx.supports_windowed_xort_prefill(mx):
        pytest.skip("M4 Pro prefill dispatch")
    rng = np.random.default_rng(42)
    counts = np.array([8, 9, 10, 11])
    x = mx.array(rng.standard_normal((17, 2880), dtype=np.float32), dtype=mx.float16)
    w = mx.random.normal((counts.size, width, 2880), dtype=mx.float16)
    lhs = mx.array(rng.integers(0, len(x), size=int(counts.sum())), dtype=mx.uint32)
    rhs = mx.array(np.repeat(np.arange(counts.size), counts), dtype=mx.uint32)
    reference = mx.gather_mm(x[:, None, :], w.swapaxes(-1, -2), lhs_indices=lhs,
                             rhs_indices=rhs, sorted_indices=True).squeeze(1)
    actual = omx._four_token_prefill(mx, x, w, lhs, counts)
    np.testing.assert_array_equal(np.asarray(actual).view(np.uint16),
                                  np.asarray(reference).view(np.uint16))


@pytest.mark.skipif(not _gpu_available(), reason="Apple Silicon Metal GPU required")
@pytest.mark.parametrize("batch_size", [0, 1, 2, 4, 8, 16, 32])
@pytest.mark.parametrize(("num_experts", "n_hot"), [(8, 4), (8, 8)])
def test_omx_xort32_gpu_parity_mixed_and_uniform(batch_size: int, num_experts: int, n_hot: int) -> None:
    """Verify <= 2e-3 BF16 parity for oMX-XORT32 (mixed & uniform e_cold=0) across M in {0,1,2,4,8,16,32}."""
    import mlx.core as mx

    rng = np.random.default_rng(3200 + batch_size * 13 + n_hot)
    k_dim, i_dim, top_k = 192, 128, 4  # K % 128 == 64 half-group tail; B=1 -> <= 4 KiB constant x
    e_cold = num_experts - n_hot
    gu_wh, gu_sh, gu_wh_np, gu_sh_np = _make_random_xort3_tensors(rng, n_hot, 2 * i_dim, k_dim, scale_std=0.015)
    dn_wh, dn_sh, dn_wh_np, dn_sh_np = _make_random_xort3_tensors(rng, n_hot, k_dim, i_dim, scale_std=0.015)
    gu_xp = gu_xm = dn_xp = dn_xm = None
    gu_xp_np = gu_xm_np = dn_xp_np = dn_xm_np = None
    if e_cold > 0:
        gu_xp_np, gu_xm_np = _make_random_xort_tensors(rng, e_cold, 2 * i_dim, k_dim, L=12, scale_std=0.01)
        dn_xp_np, dn_xm_np = _make_random_xort_tensors(rng, e_cold, k_dim, i_dim, L=12, scale_std=0.01)
        gu_xp, gu_xm = mx.array(gu_xp_np, dtype=mx.uint32), mx.array(gu_xm_np, dtype=mx.uint32)
        dn_xp, dn_xm = mx.array(dn_xp_np, dtype=mx.uint32), mx.array(dn_xm_np, dtype=mx.uint32)

    x_bf = mx.array((rng.standard_normal((batch_size, k_dim)) * 0.15).astype(np.float32), dtype=mx.bfloat16)
    eids_np = np.stack(
        [rng.choice(num_experts, size=top_k, replace=False) for _ in range(batch_size)], axis=0
    ).astype(np.int32) if batch_size > 0 else np.zeros((0, top_k), dtype=np.int32)
    scores_np = rng.dirichlet(np.ones(top_k), size=batch_size).astype(np.float32) if batch_size > 0 else np.zeros((0, top_k), dtype=np.float32)
    mx.eval(x_bf)  # guard: allow-eval

    out_mx = omx.moe_xort_mixed_switch_glu(
        x_bf,
        mx.array(eids_np.astype(np.uint32), dtype=mx.uint32),
        k_dim=k_dim,
        interm_dim=i_dim,
        n_hot=n_hot,
        hot_format="xort3_g128",
        L=12,
        act="swiglu",
        gu_layout="split",
        gu_w_hot=gu_wh,
        gu_s_hot=gu_sh,
        gu_xort_packed=gu_xp,
        gu_xort_meta=gu_xm,
        dn_w_hot=dn_wh,
        dn_s_hot=dn_sh,
        dn_xort_packed=dn_xp,
        dn_xort_meta=dn_xm,
        scores=mx.array(scores_np, dtype=mx.float32),  # guard: allow-fp32
        prefill_dequant_min_m=16,
        group_decode_tasks=(batch_size <= 16),
    )
    mx.eval(out_mx)  # guard: allow-eval
    assert tuple(out_mx.shape) == (batch_size, k_dim)
    if batch_size == 0:
        return

    x_ref = np.asarray(x_bf.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
    ref_np = omx.reference_omx_xort_moe_np(
        x_ref,
        eids_np,
        k_dim=k_dim,
        interm_dim=i_dim,
        n_hot=n_hot,
        hot_format="xort3_g128",
        L=12,
        act="swiglu",
        gu_layout="split",
        gu_w_hot=gu_wh_np,
        gu_s_hot=gu_sh_np,
        gu_xort_packed=gu_xp_np,
        gu_xort_meta=gu_xm_np,
        dn_w_hot=dn_wh_np,
        dn_s_hot=dn_sh_np,
        dn_xort_packed=dn_xp_np,
        dn_xort_meta=dn_xm_np,
        scores=scores_np,
    )
    got_np = np.asarray(out_mx.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
    assert np.all(np.isfinite(got_np))
    assert float(np.max(np.abs(got_np - ref_np))) <= 2e-3


@pytest.mark.skipif(not _gpu_available(), reason="Apple Silicon Metal GPU required")
def test_omx_xort32_gpu_k2880_tail_trailing_inf_acts_and_fp32() -> None:
    """Verify K=2880 half-group tail, trailing-K Inf/1e37 (0 NaNs), split/interleaved, all acts, and FP32."""
    import mlx.core as mx

    rng = np.random.default_rng(6401)
    # 1. K=2880 half-group tail (2880 % 128 == 64) + K=100 trailing-K non-mod64 with contiguous row-1 Inf/1e37 poison
    from fast_shared.xort3_metal import dequantize_xort3_g128_np

    for k_dim, i_dim in ((2880, 64), (100, 64)):
        n_dim = 16
        wh, sh, wh_np, sh_np = _make_random_xort3_tensors(rng, 2, n_dim, k_dim, scale_std=0.008)
        xp_np, xm_np = _make_random_xort_tensors(rng, 2, n_dim, k_dim, L=12, scale_std=0.008)
        xp, xm = mx.array(xp_np, dtype=mx.uint32), mx.array(xm_np, dtype=mx.uint32)
        w_ref_hot = dequantize_xort3_g128_np(wh_np, sh_np, K=k_dim)
        w_ref_cold = dequantize_xor_trellis_np(xp_np, xm_np, K=k_dim, L=12)
        x_row0 = (rng.standard_normal((1, k_dim)) * 0.08).astype(np.float32)
        x_row0[0, 0] = 0.0
        for poison_val in (float("inf"), 1e37):
            x_row1 = np.full((1, k_dim), poison_val, dtype=np.float32)
            x_bf = mx.contiguous(mx.array(np.concatenate([x_row0, x_row1], axis=0), dtype=mx.bfloat16))
            mx.eval(x_bf)  # guard: allow-eval
            x0_ref = np.asarray(x_bf[:1].astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
            lhs = mx.array([0, 0], dtype=mx.uint32)
            rhs = mx.array([0, 2], dtype=mx.uint32)
            for dtype_x in (mx.bfloat16, mx.float32):
                xin = x_bf if dtype_x == mx.bfloat16 else x_bf.astype(mx.float32)  # guard: allow-fp32
                out = omx.moe_xort_mixed_qmv(
                    xin,
                    rhs,
                    lhs_indices=lhs,
                    n_dim=n_dim,
                    k_dim=k_dim,
                    n_hot=2,
                    hot_format="xort3_g128",
                    L=12,
                    w_hot=wh,
                    s_hot=sh,
                    xort_packed=xp,
                    xort_meta=xm,
                    prefill_dequant_min_m=16,
                )
                mx.eval(out)  # guard: allow-eval
                got = np.asarray(out.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
                assert np.all(np.isfinite(got)), f"Non-finite output for k={k_dim}, poison={poison_val}, dtype={dtype_x}"
                ref0 = np.stack([(w_ref_hot[0] @ x0_ref[0]), (w_ref_cold[0] @ x0_ref[0])], axis=0)
                tol = 2e-3 if dtype_x == mx.bfloat16 else 1e-4
                assert float(np.max(np.abs(got - ref0))) <= tol, (
                    f"k={k_dim} poison={poison_val} dtype={dtype_x} max_abs={np.max(np.abs(got - ref0)):.6f}"
                )

    # 1b. SwitchGLU contiguous row-1 Inf/1e37 poison checked directly against reference_omx_xort_moe_np
    for k_p, i_p in ((192, 64), (100, 64)):
        gu_wh, gu_sh, gu_wh_np, gu_sh_np = _make_random_xort3_tensors(rng, 2, 2 * i_p, k_p, scale_std=0.01)
        dn_wh, dn_sh, dn_wh_np, dn_sh_np = _make_random_xort3_tensors(rng, 2, k_p, i_p, scale_std=0.01)
        gu_xp_np, gu_xm_np = _make_random_xort_tensors(rng, 2, 2 * i_p, k_p, L=12, scale_std=0.01)
        dn_xp_np, dn_xm_np = _make_random_xort_tensors(rng, 2, k_p, i_p, L=12, scale_std=0.01)
        r0 = (rng.standard_normal((1, k_p)) * 0.1).astype(np.float32)
        r1 = np.where(np.arange(k_p)[None, :] % 2 == 0, float("inf"), 1e37).astype(np.float32)
        x_pair = mx.contiguous(mx.array(np.concatenate([r0, r1], axis=0), dtype=mx.bfloat16))
        mx.eval(x_pair)  # guard: allow-eval
        eids_p = np.array([[0, 2]], dtype=np.int32)
        out_p = omx.moe_xort_mixed_switch_glu(
            x_pair[:1],
            mx.array(eids_p.astype(np.uint32)),
            k_dim=k_p,
            interm_dim=i_p,
            n_hot=2,
            hot_format="xort3_g128",
            L=12,
            act="swiglu",
            gu_layout="split",
            gu_w_hot=gu_wh,
            gu_s_hot=gu_sh,
            gu_xort_packed=mx.array(gu_xp_np, dtype=mx.uint32),
            gu_xort_meta=mx.array(gu_xm_np, dtype=mx.uint32),
            dn_w_hot=dn_wh,
            dn_s_hot=dn_sh,
            dn_xort_packed=mx.array(dn_xp_np, dtype=mx.uint32),
            dn_xort_meta=mx.array(dn_xm_np, dtype=mx.uint32),
            prefill_dequant_min_m=16,
        )
        mx.eval(out_p)  # guard: allow-eval
        ref_p = omx.reference_omx_xort_moe_np(
            np.asarray(x_pair[:1].astype(mx.float32), dtype=np.float32),  # guard: allow-fp32
            eids_p,
            k_dim=k_p,
            interm_dim=i_p,
            n_hot=2,
            hot_format="xort3_g128",
            L=12,
            act="swiglu",
            gu_layout="split",
            gu_w_hot=gu_wh_np,
            gu_s_hot=gu_sh_np,
            gu_xort_packed=gu_xp_np,
            gu_xort_meta=gu_xm_np,
            dn_w_hot=dn_wh_np,
            dn_s_hot=dn_sh_np,
            dn_xort_packed=dn_xp_np,
            dn_xort_meta=dn_xm_np,
        )
        got_p = np.asarray(out_p.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
        assert np.all(np.isfinite(got_p))
        assert float(np.max(np.abs(got_p - ref_p))) <= 2e-3

    # 2. All activations + split/interleaved layouts
    k_dim, i_dim = 128, 64
    for layout in ("split", "interleaved"):
        for act in ("clamped_swiglu", "swiglu", "geglu"):
            gu_wh, gu_sh, gu_wh_np, gu_sh_np = _make_random_xort3_tensors(rng, 2, 2 * i_dim, k_dim, scale_std=0.015)
            dn_wh, dn_sh, dn_wh_np, dn_sh_np = _make_random_xort3_tensors(rng, 2, k_dim, i_dim, scale_std=0.015)
            gu_xp_np, gu_xm_np = _make_random_xort_tensors(rng, 2, 2 * i_dim, k_dim, L=12, scale_std=0.01)
            dn_xp_np, dn_xm_np = _make_random_xort_tensors(rng, 2, k_dim, i_dim, L=12, scale_std=0.01)
            x_bf = mx.array((rng.standard_normal((2, k_dim)) * 0.1).astype(np.float32), dtype=mx.bfloat16)
            mx.eval(x_bf)  # guard: allow-eval
            eids_np = np.array([[0, 2], [1, 3]], dtype=np.int32)
            out = omx.moe_xort_mixed_switch_glu(
                x_bf,
                mx.array(eids_np.astype(np.uint32)),
                k_dim=k_dim,
                interm_dim=i_dim,
                n_hot=2,
                hot_format="xort3_g128",
                L=12,
                act=act,
                gu_layout=layout,
                gu_w_hot=gu_wh,
                gu_s_hot=gu_sh,
                gu_xort_packed=mx.array(gu_xp_np, dtype=mx.uint32),
                gu_xort_meta=mx.array(gu_xm_np, dtype=mx.uint32),
                dn_w_hot=dn_wh,
                dn_s_hot=dn_sh,
                dn_xort_packed=mx.array(dn_xp_np, dtype=mx.uint32),
                dn_xort_meta=mx.array(dn_xm_np, dtype=mx.uint32),
                prefill_dequant_min_m=16,
            )
            mx.eval(out)  # guard: allow-eval
            ref = omx.reference_omx_xort_moe_np(
                np.asarray(x_bf.astype(mx.float32), dtype=np.float32),  # guard: allow-fp32
                eids_np,
                k_dim=k_dim,
                interm_dim=i_dim,
                n_hot=2,
                hot_format="xort3_g128",
                L=12,
                act=act,
                gu_layout=layout,
                gu_w_hot=gu_wh_np,
                gu_s_hot=gu_sh_np,
                gu_xort_packed=gu_xp_np,
                gu_xort_meta=gu_xm_np,
                dn_w_hot=dn_wh_np,
                dn_s_hot=dn_sh_np,
                dn_xort_packed=dn_xp_np,
                dn_xort_meta=dn_xm_np,
            )
            got = np.asarray(out.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
            assert float(np.max(np.abs(got - ref))) <= 2e-3, f"layout={layout} act={act}"


@pytest.mark.skipif(not _gpu_available(), reason="Apple Silicon Metal GPU required")
@pytest.mark.parametrize("hot_format", ["none", "mxfp4", "affine_q4_g64", "xort3_g128"])
def test_grouped_decode_64_tasks_mixed_hot_gpu_parity(hot_format: str) -> None:
    """Verify M_tasks=64 (B=16, k=4) 6-bit ulong grouped decode matches non-grouped & FP32 oracle for all hot formats."""
    import mlx.core as mx

    rng = np.random.default_rng(8800 + len(hot_format))
    b_sz, top_k, num_experts, k_dim, i_dim = 16, 4, 8, 192, 64
    n_hot = 0 if hot_format == "none" else 4
    e_cold = num_experts - n_hot
    gu_wh = gu_sh = gu_bh = dn_wh = dn_sh = dn_bh = None
    if hot_format == "mxfp4":
        gu_wh, gu_sh, _, _ = _make_random_hot_mxfp4(rng, n_hot, 2 * i_dim, k_dim, scale_std=0.015)
        dn_wh, dn_sh, _, _ = _make_random_hot_mxfp4(rng, n_hot, k_dim, i_dim, scale_std=0.015)
    elif hot_format == "affine_q4_g64":
        gu_wh, gu_sh, gu_bh, _, _, _ = _make_random_hot_affine_q4(rng, n_hot, 2 * i_dim, k_dim, scale_std=0.015)
        dn_wh, dn_sh, dn_bh, _, _, _ = _make_random_hot_affine_q4(rng, n_hot, k_dim, i_dim, scale_std=0.015)
    elif hot_format == "xort3_g128":
        gu_wh, gu_sh, _, _ = _make_random_xort3_tensors(rng, n_hot, 2 * i_dim, k_dim, scale_std=0.015)
        dn_wh, dn_sh, _, _ = _make_random_xort3_tensors(rng, n_hot, k_dim, i_dim, scale_std=0.015)
    gu_xp, gu_xm = _make_random_xort_tensors(rng, e_cold, 2 * i_dim, k_dim, L=12, scale_std=0.01)
    dn_xp, dn_xm = _make_random_xort_tensors(rng, e_cold, k_dim, i_dim, L=12, scale_std=0.01)
    x_bf = mx.array((rng.standard_normal((b_sz, k_dim)) * 0.12).astype(np.float32), dtype=mx.bfloat16)
    eids_np = np.stack([rng.choice(num_experts, size=top_k, replace=False) for _ in range(b_sz)], axis=0).astype(np.uint32)
    eids = mx.array(eids_np, dtype=mx.uint32)
    kw = dict(
        k_dim=k_dim, interm_dim=i_dim, n_hot=n_hot, hot_format=hot_format, L=12,
        act="swiglu", gu_layout="split",
        gu_w_hot=gu_wh, gu_s_hot=gu_sh, gu_b_hot=gu_bh,
        gu_xort_packed=mx.array(gu_xp, dtype=mx.uint32), gu_xort_meta=mx.array(gu_xm, dtype=mx.uint32),
        dn_w_hot=dn_wh, dn_s_hot=dn_sh, dn_b_hot=dn_bh,
        dn_xort_packed=mx.array(dn_xp, dtype=mx.uint32), dn_xort_meta=mx.array(dn_xm, dtype=mx.uint32),
        prefill_dequant_min_m=64,
    )
    ref = omx.moe_xort_mixed_switch_glu(x_bf, eids, group_decode_tasks=False, **kw)
    grp = omx.moe_xort_mixed_switch_glu(x_bf, eids, group_decode_tasks=True, **kw)
    mx.eval(ref, grp)  # guard: allow-eval
    diff = float(np.max(np.abs(np.asarray(grp.astype(mx.float32)) - np.asarray(ref.astype(mx.float32)))))  # guard: allow-fp32
    assert diff <= 2e-3, f"hot_format={hot_format} grouped vs ungrouped max_abs={diff:.6f}"


@pytest.mark.skipif(not _gpu_available(), reason="Apple Silicon Metal GPU required")
@pytest.mark.parametrize(
    ("hot_format", "n_hot"),
    [("none", 0), ("mxfp4", 4), ("affine_q4_g64", 4), ("xort3_g128", 4), ("xort3_g128", 8)],
)
@pytest.mark.parametrize("act", ["clamped_swiglu", "swiglu", "geglu"])
@pytest.mark.parametrize("has_bias", [False, True])
def test_grouped_decode_fused_all_formats_acts_and_bias_gpu_parity(
    hot_format: str, n_hot: int, act: str, has_bias: bool
) -> None:
    """Verify fused grouped decode (`m_tasks=16 <= fused_gu_max_m=64`) across all 4 formats, `has_cold=False`, 3 acts, and bias."""
    import mlx.core as mx

    rng = np.random.default_rng(9100 + n_hot * 17 + len(hot_format) + len(act) + int(has_bias))
    b_sz, top_k, num_experts, k_dim, i_dim = 4, 4, 8, 192, 64
    e_cold = num_experts - n_hot
    gu_wh = gu_sh = gu_bh = dn_wh = dn_sh = dn_bh = None
    gu_wh_np = gu_sh_np = gu_bh_np = dn_wh_np = dn_sh_np = dn_bh_np = None
    if hot_format == "mxfp4":
        gu_wh, gu_sh, gu_wh_np, gu_sh_np = _make_random_hot_mxfp4(rng, n_hot, 2 * i_dim, k_dim, scale_std=0.012)
        dn_wh, dn_sh, dn_wh_np, dn_sh_np = _make_random_hot_mxfp4(rng, n_hot, k_dim, i_dim, scale_std=0.012)
    elif hot_format == "affine_q4_g64":
        gu_wh, gu_sh, gu_bh, gu_wh_np, gu_sh_np, gu_bh_np = _make_random_hot_affine_q4(rng, n_hot, 2 * i_dim, k_dim, scale_std=0.012)
        dn_wh, dn_sh, dn_bh, dn_wh_np, dn_sh_np, dn_bh_np = _make_random_hot_affine_q4(rng, n_hot, k_dim, i_dim, scale_std=0.012)
    elif hot_format == "xort3_g128":
        gu_wh, gu_sh, gu_wh_np, gu_sh_np = _make_random_xort3_tensors(rng, n_hot, 2 * i_dim, k_dim, scale_std=0.012)
        dn_wh, dn_sh, dn_wh_np, dn_sh_np = _make_random_xort3_tensors(rng, n_hot, k_dim, i_dim, scale_std=0.012)
    gu_xp = gu_xm = dn_xp = dn_xm = None
    gu_xp_np = gu_xm_np = dn_xp_np = dn_xm_np = None
    if e_cold > 0:
        gu_xp_np, gu_xm_np = _make_random_xort_tensors(rng, e_cold, 2 * i_dim, k_dim, L=12, scale_std=0.01)
        dn_xp_np, dn_xm_np = _make_random_xort_tensors(rng, e_cold, k_dim, i_dim, L=12, scale_std=0.01)
        gu_xp, gu_xm = mx.array(gu_xp_np, dtype=mx.uint32), mx.array(gu_xm_np, dtype=mx.uint32)
        dn_xp, dn_xm = mx.array(dn_xp_np, dtype=mx.uint32), mx.array(dn_xm_np, dtype=mx.uint32)
    gu_b_np = (rng.standard_normal((num_experts, 2 * i_dim)) * 0.01).astype(np.float16) if has_bias else None
    dn_b_np = (rng.standard_normal((num_experts, k_dim)) * 0.01).astype(np.float16) if has_bias else None
    x_bf = mx.array((rng.standard_normal((b_sz, k_dim)) * 0.12).astype(np.float32), dtype=mx.bfloat16)
    mx.eval(x_bf)  # guard: allow-eval
    # Force repeated expert runs of size 4 (both hot and cold when mixed) so B_tile=4 actually triggers!
    eids_np = np.array([[0, 1, 4, 5]] * b_sz, dtype=np.int32)
    eids = mx.array(eids_np.astype(np.uint32), dtype=mx.uint32)
    kw = dict(
        k_dim=k_dim, interm_dim=i_dim, n_hot=n_hot, hot_format=hot_format, L=12,
        act=act, gu_layout="split",
        gu_w_hot=gu_wh, gu_s_hot=gu_sh, gu_b_hot=gu_bh,
        gu_xort_packed=gu_xp, gu_xort_meta=gu_xm,
        dn_w_hot=dn_wh, dn_s_hot=dn_sh, dn_b_hot=dn_bh,
        dn_xort_packed=dn_xp, dn_xort_meta=dn_xm,
        gu_bias=mx.array(gu_b_np, dtype=mx.bfloat16) if gu_b_np is not None else None,
        dn_bias=mx.array(dn_b_np, dtype=mx.bfloat16) if dn_b_np is not None else None,
        fused_gu_max_m=64,
        prefill_dequant_min_m=64,
    )
    ungrp = omx.moe_xort_mixed_switch_glu(x_bf, eids, group_decode_tasks=False, **kw)
    grp = omx.moe_xort_mixed_switch_glu(x_bf, eids, group_decode_tasks=True, **kw)
    mx.eval(ungrp, grp)  # guard: allow-eval
    ref_np = omx.reference_omx_xort_moe_np(
        np.asarray(x_bf.astype(mx.float32), dtype=np.float32),  # guard: allow-fp32
        eids_np,
        k_dim=k_dim, interm_dim=i_dim, n_hot=n_hot, hot_format=hot_format, L=12,
        act=act, gu_layout="split",
        gu_w_hot=gu_wh_np, gu_s_hot=gu_sh_np, gu_b_hot=gu_bh_np,
        gu_xort_packed=gu_xp_np, gu_xort_meta=gu_xm_np,
        dn_w_hot=dn_wh_np, dn_s_hot=dn_sh_np, dn_b_hot=dn_bh_np,
        dn_xort_packed=dn_xp_np, dn_xort_meta=dn_xm_np,
        gu_bias=gu_b_np, dn_bias=dn_b_np,
    )
    grp_np = np.asarray(grp.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
    ungrp_np = np.asarray(ungrp.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
    assert float(np.max(np.abs(grp_np - ungrp_np))) <= 2e-3
    assert float(np.max(np.abs(grp_np - ref_np))) <= 2e-3


@pytest.mark.skipif(not _gpu_available(), reason="Apple Silicon Metal GPU required")
def test_omx_xort32_gpu_parity_xort2_l14_cold() -> None:
    """Verify mixed `xort3_g128` (L=12) hot + `xort2` `L=14` cold GPU parity vs FP32 reference."""
    import mlx.core as mx

    rng = np.random.default_rng(1414)
    k_dim, i_dim, n_hot, e_cold = 192, 64, 4, 4
    gu_wh, gu_sh, gu_wh_np, gu_sh_np = _make_random_xort3_tensors(rng, n_hot, 2 * i_dim, k_dim, scale_std=0.012)
    dn_wh, dn_sh, dn_wh_np, dn_sh_np = _make_random_xort3_tensors(rng, n_hot, k_dim, i_dim, scale_std=0.012)
    gu_xp_np, gu_xm_np = _make_random_xort_tensors(rng, e_cold, 2 * i_dim, k_dim, L=14, scale_std=0.01)
    dn_xp_np, dn_xm_np = _make_random_xort_tensors(rng, e_cold, k_dim, i_dim, L=14, scale_std=0.01)
    x_bf = mx.array((rng.standard_normal((4, k_dim)) * 0.12).astype(np.float32), dtype=mx.bfloat16)
    mx.eval(x_bf)  # guard: allow-eval
    eids_np = np.array([[0, 4, 1, 5], [2, 6, 3, 7], [0, 7, 3, 4], [1, 6, 2, 5]], dtype=np.int32)
    scores_np = rng.dirichlet(np.ones(4), size=4).astype(np.float32)
    out = omx.moe_xort_mixed_switch_glu(
        x_bf,
        mx.array(eids_np.astype(np.uint32)),
        k_dim=k_dim, interm_dim=i_dim, n_hot=n_hot, hot_format="xort3_g128", L=14,
        act="swiglu", gu_layout="split",
        gu_w_hot=gu_wh, gu_s_hot=gu_sh,
        gu_xort_packed=mx.array(gu_xp_np, dtype=mx.uint32), gu_xort_meta=mx.array(gu_xm_np, dtype=mx.uint32),
        dn_w_hot=dn_wh, dn_s_hot=dn_sh,
        dn_xort_packed=mx.array(dn_xp_np, dtype=mx.uint32), dn_xort_meta=mx.array(dn_xm_np, dtype=mx.uint32),
        scores=mx.array(scores_np, dtype=mx.float32),  # guard: allow-fp32
        prefill_dequant_min_m=64,
    )
    mx.eval(out)  # guard: allow-eval
    ref = omx.reference_omx_xort_moe_np(
        np.asarray(x_bf.astype(mx.float32), dtype=np.float32),  # guard: allow-fp32
        eids_np,
        k_dim=k_dim, interm_dim=i_dim, n_hot=n_hot, hot_format="xort3_g128", L=14,
        act="swiglu", gu_layout="split",
        gu_w_hot=gu_wh_np, gu_s_hot=gu_sh_np,
        gu_xort_packed=gu_xp_np, gu_xort_meta=gu_xm_np,
        dn_w_hot=dn_wh_np, dn_s_hot=dn_sh_np,
        dn_xort_packed=dn_xp_np, dn_xort_meta=dn_xm_np,
        scores=scores_np,
    )
    got = np.asarray(out.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
    assert float(np.max(np.abs(got - ref))) <= 2e-3


@pytest.mark.skipif(not _gpu_available(), reason="Apple Silicon Metal GPU required")
def test_omx_adapter_exact_single_launch_zero_ulp_and_xort3_slices_gpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify exact=True single-launch 0.0 ULP parity (B=1..16, m_tasks=128>64, K=2048 BF16) and xort3 slices/all-sparse."""
    import mlx.core as mx
    from fast_shared.xort_io import OmxXortSwitchGLUAdapter

    rng = np.random.default_rng(2048)
    k_dim, i_dim, n_hot, e_cold, top_k = 2048, 128, 6, 6, 8
    gu_wh, gu_sh, _, _ = _make_random_xort3_tensors(rng, n_hot, 2 * i_dim, k_dim, scale_std=0.008)
    dn_wh, dn_sh, _, _ = _make_random_xort3_tensors(rng, n_hot, k_dim, i_dim, scale_std=0.008)
    gu_xp_np, gu_xm_np = _make_random_xort_tensors(rng, e_cold, 2 * i_dim, k_dim, L=12, scale_std=0.006)
    dn_xp_np, dn_xm_np = _make_random_xort_tensors(rng, e_cold, k_dim, i_dim, L=12, scale_std=0.006)

    adapter = OmxXortSwitchGLUAdapter(
        k_dim=k_dim,
        interm_dim=i_dim,
        num_experts=n_hot + e_cold,
        n_hot=n_hot,
        hot_format="xort3_g128",
        L=12,
        act="swiglu",
        gu_layout="split",
        gu_w_hot=gu_wh,
        gu_s_hot=gu_sh,
        gu_xort_packed=mx.array(gu_xp_np, dtype=mx.uint32),
        gu_xort_meta=mx.array(gu_xm_np, dtype=mx.uint32),
        dn_w_hot=dn_wh,
        dn_s_hot=dn_sh,
        dn_xort_packed=mx.array(dn_xp_np, dtype=mx.uint32),
        dn_xort_meta=mx.array(dn_xm_np, dtype=mx.uint32),
        group_decode_tasks=True,
    )

    seen_calls: list[dict[str, Any]] = []
    orig_switch = omx.moe_xort_mixed_switch_glu

    def _spy_switch(*args: Any, **kwargs: Any) -> Any:
        seen_calls.append(dict(kwargs))
        return orig_switch(*args, **kwargs)

    monkeypatch.setattr(omx, "moe_xort_mixed_switch_glu", _spy_switch)
    # 1. Single-launch exact=True vs per-row B=1 loop across B in {1, 2, 4, 8, 16} (B=16 -> m_tasks=128 > 64).
    zipf_rows = np.array(
        [
            [0, 1, 2, 6, 7, 8, 0, 6],
            [0, 1, 3, 6, 7, 9, 1, 7],
            [0, 2, 4, 6, 8, 10, 0, 2],
            [1, 3, 5, 7, 9, 11, 1, 3],
        ],
        dtype=np.uint32,
    )
    for b_sz in (1, 2, 4, 8, 16):
        eids_np = np.tile(zipf_rows, ((b_sz + 3) // 4, 1))[:b_sz]
        logits = rng.standard_normal((b_sz, top_k)).astype(np.float32) * 1.5
        scores_np = np.exp(logits - logits.max(axis=-1, keepdims=True))
        scores_np /= scores_np.sum(axis=-1, keepdims=True)
        x_bf = mx.array((rng.standard_normal((b_sz, k_dim)) * 0.08).astype(np.float32), dtype=mx.bfloat16)
        eids_mx = mx.array(eids_np, dtype=mx.uint32)
        scores_mx = mx.array(scores_np, dtype=mx.float32)
        mx.eval(x_bf, eids_mx, scores_mx)  # guard: allow-eval

        seen_calls.clear()
        y_single = adapter(x_bf, eids_mx, scores=scores_mx, exact=True)
        mx.eval(y_single)  # guard: allow-eval
        assert len(seen_calls) == 1, f"B={b_sz}: expected 1 launch, got {len(seen_calls)}"
        assert seen_calls[0]["group_decode_tasks"] is False
        assert seen_calls[0]["fused_gu_max_m"] == max(64, b_sz * top_k)

        rows_ref = [
            adapter(x_bf[t : t + 1], eids_mx[t : t + 1], scores=scores_mx[t : t + 1], exact=True)
            for t in range(b_sz)
        ]
        y_ref = mx.concatenate(rows_ref, axis=0)
        mx.eval(y_ref)  # guard: allow-eval
        np.testing.assert_array_equal(
            np.asarray(y_single.view(mx.uint16)), np.asarray(y_ref.view(mx.uint16))
        )

    # 2. xort3_g128 e0 > 0 contiguous slices ([1, 2], [3]) and all-sparse early return at K=2048 BF16.
    monkeypatch.setattr(omx, "moe_xort_mixed_switch_glu", orig_switch)
    u_hot = 4
    u_gu_w, u_gu_s, u_gu_w_np, u_gu_s_np = _make_random_xort3_tensors(rng, u_hot, 2 * i_dim, k_dim, scale_std=0.008)
    u_dn_w, u_dn_s, u_dn_w_np, u_dn_s_np = _make_random_xort3_tensors(rng, u_hot, k_dim, i_dim, scale_std=0.008)
    mx.eval(u_gu_w, u_gu_s, u_dn_w, u_dn_s)  # guard: allow-eval
    for e_rows, min_toks in (
        ([[1, 2]] * 4, 2),       # e0=1 contiguous [1, 2]
        ([[3, 3]] * 3, 2),       # e0=3 singleton [3]
        ([[0, 1], [2, 3]], 4),   # all-sparse early return (1 tok/expert < 4)
    ):
        e_arr = np.array(e_rows, dtype=np.int32)
        x_u = mx.array((rng.standard_normal((len(e_rows), k_dim)) * 0.08).astype(np.float32), dtype=mx.bfloat16)
        mx.eval(x_u)  # guard: allow-eval
        got_u = omx.moe_xort_mixed_switch_glu(
            x_u,
            mx.array(e_arr.astype(np.uint32)),
            k_dim=k_dim,
            interm_dim=i_dim,
            n_hot=u_hot,
            hot_format="xort3_g128",
            L=12,
            act="swiglu",
            gu_layout="split",
            gu_w_hot=u_gu_w,
            gu_s_hot=u_gu_s,
            dn_w_hot=u_dn_w,
            dn_s_hot=u_dn_s,
            prefill_dequant_min_m=1,
            prefill_min_toks_per_expert=min_toks,
        )
        mx.eval(got_u)  # guard: allow-eval
        ref_u = omx.reference_omx_xort_moe_np(
            np.asarray(x_u.astype(mx.float32), dtype=np.float32),  # guard: allow-fp32
            e_arr,
            k_dim=k_dim,
            interm_dim=i_dim,
            n_hot=u_hot,
            hot_format="xort3_g128",
            L=12,
            act="swiglu",
            gu_layout="split",
            gu_w_hot=u_gu_w_np,
            gu_s_hot=u_gu_s_np,
            dn_w_hot=u_dn_w_np,
            dn_s_hot=u_dn_s_np,
        )
        got_np = np.asarray(got_u.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
        assert np.all(np.isfinite(got_np))
        assert float(np.max(np.abs(got_np - ref_u))) <= 2e-3


def _sample_zipf_experts(
    rng: np.random.Generator, b_sz: int, top_k: int, num_experts: int, *, alpha: float = 1.25
) -> np.ndarray:
    ranks = np.arange(1, num_experts + 1, dtype=np.float64)
    probs = ranks ** (-alpha)
    probs /= probs.sum()
    return np.stack(
        [rng.choice(num_experts, size=top_k, replace=False, p=probs) for _ in range(b_sz)],
        axis=0,
    ).astype(np.uint32)


def _assert_nonvacuous_slice_parity(
    grp_slice: np.ndarray,
    ref_slice: np.ndarray,
    *,
    ctx: str,
    min_mag: float = 0.05,
    rel_tol: float = 2e-2,
) -> None:
    assert ref_slice.size > 0, f"{ctx}: empty slice"
    assert np.all(np.isfinite(grp_slice)) and np.all(np.isfinite(ref_slice)), f"{ctx}: non-finite output"
    max_ref = float(np.max(np.abs(ref_slice)))
    assert max_ref >= min_mag, f"{ctx}: vacuous ref magnitude max(|ref|)={max_ref:.6f} < {min_mag}"
    max_abs = float(np.max(np.abs(grp_slice - ref_slice)))
    tol = max(1e-4, rel_tol * max_ref)
    assert max_abs <= tol, f"{ctx}: max_abs={max_abs:.6f} > tol={tol:.6f} (max_ref={max_ref:.6f})"


@pytest.mark.skipif(not _gpu_available(), reason="Apple Silicon Metal GPU required")
@pytest.mark.parametrize(
    ("b_sz", "top_k"),
    [(8, 8), (13, 5), (16, 8), (24, 8), (32, 8)],  # m_tasks in {64, 65, 128, 192, 256}
)
@pytest.mark.parametrize("hot_format", ["none", "xort3_g128", "mxfp4", "affine_q4_g64"])
def test_grouped_decode_wide_256_zipf_gpu_parity(
    b_sz: int, top_k: int, hot_format: str
) -> None:
    """Verify wide grouped decode (`m_tasks in {64, 65, 128, 192, 256}`) with colliding Zipf routing at O(0.5) output scale."""
    import mlx.core as mx

    m_tasks = b_sz * top_k
    rng = np.random.default_rng(12000 + m_tasks * 13 + len(hot_format))
    # k_dim=512, i_dim=512 keeps `_select_xort_k_lanes == 8` on both projections, matching grouped decode's k_lanes=8.
    num_experts, k_dim, i_dim = 16, 512, 512
    n_hot = 0 if hot_format == "none" else 6
    e_cold = num_experts - n_hot
    gu_wh = gu_sh = gu_bh = dn_wh = dn_sh = dn_bh = None
    if hot_format == "mxfp4":
        gu_wh, gu_sh, _, _ = _make_random_hot_mxfp4(rng, n_hot, 2 * i_dim, k_dim, scale_std=0.065)
        dn_wh, dn_sh, _, _ = _make_random_hot_mxfp4(rng, n_hot, k_dim, i_dim, scale_std=0.065)
    elif hot_format == "affine_q4_g64":
        gu_wh, gu_sh, gu_bh, _, _, _ = _make_random_hot_affine_q4(rng, n_hot, 2 * i_dim, k_dim, scale_std=0.065)
        dn_wh, dn_sh, dn_bh, _, _, _ = _make_random_hot_affine_q4(rng, n_hot, k_dim, i_dim, scale_std=0.065)
    elif hot_format == "xort3_g128":
        gu_wh, gu_sh, _, _ = _make_random_xort3_tensors(rng, n_hot, 2 * i_dim, k_dim, scale_std=0.015)
        dn_wh, dn_sh, _, _ = _make_random_xort3_tensors(rng, n_hot, k_dim, i_dim, scale_std=0.015)
    gu_xp, gu_xm = _make_random_xort_tensors(rng, e_cold, 2 * i_dim, k_dim, L=12, scale_std=0.022)
    dn_xp, dn_xm = _make_random_xort_tensors(rng, e_cold, k_dim, i_dim, L=12, scale_std=0.022)

    x_bf = mx.array((rng.standard_normal((b_sz, k_dim)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
    eids_np = _sample_zipf_experts(rng, b_sz, top_k, num_experts)
    eids_mx = mx.array(eids_np, dtype=mx.uint32)

    if m_tasks > 64 and hot_format == "none":
        tg_r = ((m_tasks + 31) // 32) * 32
        routes_mx = omx._get_decode_routes_kernel(mx, wide=True)(
            inputs=[eids_mx.reshape(-1), omx._get_u32_params(mx, m_tasks)],
            grid=(tg_r, 1, 1),
            threadgroup=(tg_r, 1, 1),
            output_shapes=[(m_tasks, 2)],
            output_dtypes=[mx.uint32],
        )[0]
        mx.eval(routes_mx)  # guard: allow-eval
        routes_np = np.asarray(routes_mx, dtype=np.uint32)
        flat_e = eids_np.reshape(-1)
        seen: list[int] = []
        for leader in range(m_tasks):
            sz = int(routes_np[leader, 0])
            packed = int(routes_np[leader, 1])
            if sz == 0:
                assert packed == 0
                continue
            assert sz in (1, 2, 4)
            if sz < 4:
                assert (packed >> (8 * sz)) == 0
            members = [(packed >> (8 * j)) & 0xFF for j in range(sz)]
            assert members[0] == leader and members == sorted(members)
            assert all(int(flat_e[m]) == int(flat_e[leader]) for m in members)
            seen.extend(members)
        assert sorted(seen) == list(range(m_tasks))

    kw = dict(
        k_dim=k_dim,
        interm_dim=i_dim,
        n_hot=n_hot,
        hot_format=hot_format,
        L=12,
        act="swiglu",
        gu_layout="split",
        gu_w_hot=gu_wh,
        gu_s_hot=gu_sh,
        gu_b_hot=gu_bh,
        gu_xort_packed=mx.array(gu_xp, dtype=mx.uint32),
        gu_xort_meta=mx.array(gu_xm, dtype=mx.uint32),
        dn_w_hot=dn_wh,
        dn_s_hot=dn_sh,
        dn_b_hot=dn_bh,
        dn_xort_packed=mx.array(dn_xp, dtype=mx.uint32),
        dn_xort_meta=mx.array(dn_xm, dtype=mx.uint32),
        prefill_dequant_min_m=max(64, b_sz + 1),
    )
    hot_mask = eids_np < n_hot
    cold_mask = eids_np >= n_hot
    for fgm in (64, 256):
        ref = omx.moe_xort_mixed_switch_glu(x_bf, eids_mx, group_decode_tasks=False, fused_gu_max_m=fgm, **kw)
        grp = omx.moe_xort_mixed_switch_glu(x_bf, eids_mx, group_decode_tasks=True, fused_gu_max_m=fgm, **kw)
        mx.eval(ref, grp)  # guard: allow-eval
        grp_np = np.asarray(grp.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
        ref_np = np.asarray(ref.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
        tag = f"m_tasks={m_tasks} fmt={hot_format} fgm={fgm}"
        if hot_format == "none":
            assert np.all(np.isfinite(grp_np)) and float(np.max(np.abs(ref_np))) >= 0.05, tag
            np.testing.assert_array_equal(
                np.asarray(grp.view(mx.uint16)), np.asarray(ref.view(mx.uint16)), err_msg=tag
            )
        else:
            _assert_nonvacuous_slice_parity(grp_np[hot_mask], ref_np[hot_mask], ctx=f"{tag} hot")
            _assert_nonvacuous_slice_parity(grp_np[cold_mask], ref_np[cold_mask], ctx=f"{tag} cold")


@pytest.mark.skipif(not _gpu_available(), reason="Apple Silicon Metal GPU required")
@pytest.mark.parametrize("fgm", [64, 256])
def test_grouped_decode_wide_qwen4_256e_b16_gpu_parity(fgm: int) -> None:
    """Verify `qwen4_256e` dims (`E=256, h=48, K=2048, I=512, B=16, top_k=8 -> m_tasks=128`) non-vacuous BF16 parity."""
    import mlx.core as mx

    rng = np.random.default_rng(25616 + fgm)
    num_experts, n_hot, e_cold = 256, 48, 208
    k_dim, i_dim, b_sz, top_k = 2048, 512, 16, 8
    # Pack 4 unique hot + 4 unique cold experts and tile to 256E to keep test setup fast and memory bounded.
    _, _, gu_wh4, gu_sh4 = _make_random_xort3_tensors(rng, 4, 2 * i_dim, k_dim, scale_std=0.01)
    _, _, dn_wh4, dn_sh4 = _make_random_xort3_tensors(rng, 4, k_dim, i_dim, scale_std=0.01)
    gu_xp4, gu_xm4 = _make_random_xort_tensors(rng, 4, 2 * i_dim, k_dim, L=12, scale_std=0.015)
    dn_xp4, dn_xm4 = _make_random_xort_tensors(rng, 4, k_dim, i_dim, L=12, scale_std=0.015)

    gu_wh = mx.array(np.tile(gu_wh4, (n_hot // 4, 1, 1)), dtype=mx.uint32)
    gu_sh = mx.array(np.tile(gu_sh4, (n_hot // 4, 1, 1)), dtype=mx.uint32)
    dn_wh = mx.array(np.tile(dn_wh4, (n_hot // 4, 1, 1)), dtype=mx.uint32)
    dn_sh = mx.array(np.tile(dn_sh4, (n_hot // 4, 1, 1)), dtype=mx.uint32)
    gu_xp = mx.array(np.tile(gu_xp4, (e_cold // 4, 1, 1)), dtype=mx.uint32)
    gu_xm = mx.array(np.tile(gu_xm4, (e_cold // 4, 1, 1)), dtype=mx.uint32)
    dn_xp = mx.array(np.tile(dn_xp4, (e_cold // 4, 1, 1)), dtype=mx.uint32)
    dn_xm = mx.array(np.tile(dn_xm4, (e_cold // 4, 1, 1)), dtype=mx.uint32)

    x_bf = mx.array((rng.standard_normal((b_sz, k_dim)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
    eids_np = _sample_zipf_experts(rng, b_sz, top_k, num_experts, alpha=1.35)
    eids_mx = mx.array(eids_np, dtype=mx.uint32)
    mx.eval(gu_wh, gu_sh, dn_wh, dn_sh, gu_xp, gu_xm, dn_xp, dn_xm, x_bf, eids_mx)  # guard: allow-eval

    kw = dict(
        k_dim=k_dim,
        interm_dim=i_dim,
        n_hot=n_hot,
        hot_format="xort3_g128",
        L=12,
        act="swiglu",
        gu_layout="split",
        gu_w_hot=gu_wh,
        gu_s_hot=gu_sh,
        gu_xort_packed=gu_xp,
        gu_xort_meta=gu_xm,
        dn_w_hot=dn_wh,
        dn_s_hot=dn_sh,
        dn_xort_packed=dn_xp,
        dn_xort_meta=dn_xm,
        fused_gu_max_m=fgm,
        prefill_dequant_min_m=64,
    )
    ref = omx.moe_xort_mixed_switch_glu(x_bf, eids_mx, group_decode_tasks=False, **kw)
    grp = omx.moe_xort_mixed_switch_glu(x_bf, eids_mx, group_decode_tasks=True, **kw)
    mx.eval(ref, grp)  # guard: allow-eval
    grp_np = np.asarray(grp.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
    ref_np = np.asarray(ref.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
    hot_mask = eids_np < n_hot
    cold_mask = eids_np >= n_hot
    _assert_nonvacuous_slice_parity(grp_np[hot_mask], ref_np[hot_mask], ctx=f"qwen4_256e B=16 fgm={fgm} hot")
    _assert_nonvacuous_slice_parity(grp_np[cold_mask], ref_np[cold_mask], ctx=f"qwen4_256e B=16 fgm={fgm} cold")


@pytest.mark.skipif(not _gpu_available(), reason="Apple Silicon Metal GPU required")
@pytest.mark.parametrize("act", ["clamped_swiglu", "geglu"])
def test_grouped_decode_wide_uniform_xort3_bias_acts_gpu_parity(act: str) -> None:
    """Verify wide grouped decode (`m_tasks=128`) with `has_cold=False`, `has_bias=True`, and `clamped_swiglu`/`geglu`."""
    import mlx.core as mx

    rng = np.random.default_rng(31000 + len(act))
    num_experts, k_dim, i_dim, b_sz, top_k = 16, 512, 512, 16, 8
    gu_wh, gu_sh, _, _ = _make_random_xort3_tensors(rng, num_experts, 2 * i_dim, k_dim, scale_std=0.015)
    dn_wh, dn_sh, _, _ = _make_random_xort3_tensors(rng, num_experts, k_dim, i_dim, scale_std=0.015)
    gu_b = mx.array((rng.standard_normal((num_experts, 2 * i_dim)) * 0.05).astype(np.float16), dtype=mx.bfloat16)
    dn_b = mx.array((rng.standard_normal((num_experts, k_dim)) * 0.05).astype(np.float16), dtype=mx.bfloat16)
    x_bf = mx.array((rng.standard_normal((b_sz, k_dim)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
    eids_np = _sample_zipf_experts(rng, b_sz, top_k, num_experts)
    eids_mx = mx.array(eids_np, dtype=mx.uint32)

    kw = dict(
        k_dim=k_dim,
        interm_dim=i_dim,
        n_hot=num_experts,
        hot_format="xort3_g128",
        L=12,
        act=act,
        gu_layout="split",
        gu_w_hot=gu_wh,
        gu_s_hot=gu_sh,
        dn_w_hot=dn_wh,
        dn_s_hot=dn_sh,
        gu_bias=gu_b,
        dn_bias=dn_b,
        prefill_dequant_min_m=64,
    )
    for fgm in (64, 256):
        ref = omx.moe_xort_mixed_switch_glu(x_bf, eids_mx, group_decode_tasks=False, fused_gu_max_m=fgm, **kw)
        grp = omx.moe_xort_mixed_switch_glu(x_bf, eids_mx, group_decode_tasks=True, fused_gu_max_m=fgm, **kw)
        mx.eval(ref, grp)  # guard: allow-eval
        grp_np = np.asarray(grp.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
        ref_np = np.asarray(ref.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
        _assert_nonvacuous_slice_parity(grp_np, ref_np, ctx=f"uniform_xort3 bias act={act} fgm={fgm}")
