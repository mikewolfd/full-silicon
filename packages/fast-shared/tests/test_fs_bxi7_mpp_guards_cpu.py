"""Pure-CPU regression suite for `fs-bxi7` (Part A + Part B):
  1. `fast_shared.mpp_linear` (`MppQuantizedLinear`, `MppBucketedLinearGroup`, `can_dispatch_mpp`,
     `wrap_quantized_linears_with_mpp`): FP32 bypass (zero silent downcast, 0.0 ULP parity),
     `FAST_SILICON_CPU_ONLY` kill switch, and non-GPU default MLX device fallback.
  2. `fast_qwen3._mpp_linear`: `resolve_qwen_mpp_mode()` CPU-only & non-GPU guards and
     `_w8a8_min_m()` Row-41 wide-N (`N >= 8192`) delegation to `is_wide_mpp_w8a8_shape`.
  3. `fast_gemma4.model._apply_qlinear`: FP32 bypass, `FAST_SILICON_CPU_ONLY` short-circuit,
     and non-GPU default device fallback.

Strictly forces `mx.set_default_device(mx.cpu)` across every test so Metal GPU is never touched.
"""

from __future__ import annotations

from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

import fast_shared.mpp_linear as mpp_linear_mod
from fast_shared.kv_quant import SpecBucketedLinearGroup
from fast_shared.mpp_linear import (
    MppBucketedLinearGroup,
    MppPackState,
    MppQuantizedLinear,
    can_dispatch_mpp,
    is_mpp_cpu_only,
    wrap_bucketed_group_if_mpp_eligible,
    wrap_linear_if_mpp_eligible,
    wrap_quantized_linears_with_mpp,
)


@pytest.fixture(autouse=True)
def _force_cpu() -> Iterator[None]:
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _make_affine_qlinear(
    in_dim: int,
    out_dim: int,
    *,
    bits: int = 8,
    group_size: int = 64,
    bias: bool = False,
    scale_dtype: mx.Dtype = mx.bfloat16,
    seed: int = 11,
) -> nn.QuantizedLinear:
    """Create a deterministic affine `nn.QuantizedLinear` on CPU with non-trivial weights."""
    rng = np.random.default_rng(seed)
    lin = nn.QuantizedLinear(
        in_dim, out_dim, bias=bias, group_size=group_size, bits=bits, mode="affine"
    )
    w_cols = (in_dim * bits) // 32
    s_cols = in_dim // group_size
    lin.weight = mx.array(
        rng.integers(0, 2**32, size=(out_dim, w_cols), dtype=np.uint32),
        dtype=mx.uint32,
    )
    lin.scales = mx.array(
        rng.uniform(0.005, 0.02, size=(out_dim, s_cols)).astype(np.float32),
        dtype=scale_dtype,
    )
    lin.biases = mx.array(
        rng.uniform(-0.02, 0.02, size=(out_dim, s_cols)).astype(np.float32),
        dtype=scale_dtype,
    )
    if bias:
        lin.bias = mx.array(
            rng.normal(scale=0.05, size=(out_dim,)).astype(np.float32),
            dtype=scale_dtype,
        )
    mx.eval(lin.parameters())  # guard: allow-eval
    return lin


def _assert_zero_ulp(got: mx.array, ref: mx.array, *, expected_dtype: mx.Dtype) -> None:
    assert got.dtype == expected_dtype
    assert ref.dtype == expected_dtype
    assert got.shape == ref.shape
    mx.eval(got, ref)  # guard: allow-eval
    if expected_dtype == mx.float32:  # guard: allow-fp32
        assert np.array_equal(np.asarray(got.view(mx.uint32)), np.asarray(ref.view(mx.uint32)))
    elif expected_dtype in (mx.bfloat16, mx.float16):
        assert np.array_equal(np.asarray(got.view(mx.uint16)), np.asarray(ref.view(mx.uint16)))
    else:
        assert np.array_equal(np.asarray(got), np.asarray(ref))


def test_mpp_linear_fp32_cpu_only_and_cpu_device_guards_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`MppQuantizedLinear` must bypass MPP on non-GPU device, `FAST_SILICON_CPU_ONLY`, and FP32."""
    # Fast synthetic dims (multiples of 64) for exhaustive guard matrix + real wide-N Row-41 shape check below.
    k_dim, n_dim, m_rows = 128, 128, 8
    lin = _make_affine_qlinear(k_dim, n_dim, bits=8, bias=True, scale_dtype=mx.bfloat16, seed=101)
    lin_f16 = _make_affine_qlinear(k_dim, n_dim, bits=8, bias=True, scale_dtype=mx.float16, seed=104)
    st = MppPackState(
        apple10_nax=True,
        allow_w8a8=True,
        enabled=True,
        min_m_fn=lambda k, n, b: 4 if (b == 8 and (k % 64) == 0 and (n % 64) == 0) else None,
    )
    wrapped = wrap_linear_if_mpp_eligible(lin, st)
    wrapped_f16 = wrap_linear_if_mpp_eligible(lin_f16, st)
    assert isinstance(wrapped, MppQuantizedLinear)
    assert isinstance(wrapped_f16, MppQuantizedLinear)

    mpp_calls: list[tuple[mx.Dtype, tuple[int, ...]]] = []
    pack_calls = 0

    def _fake_pack(
        wq: mx.array, sq: mx.array, bq: mx.array, *, bits: int, group_size: int = 64
    ) -> tuple[mx.array, mx.array]:
        nonlocal pack_calls
        pack_calls += 1
        return mx.zeros((0,), dtype=mx.uint32), mx.zeros((int(sq.shape[-1]), int(wq.shape[0])), dtype=mx.uint32)

    def _fake_mpp_linear(
        x_in: mx.array,
        wq: mx.array,
        sq: mx.array,
        bq: mx.array,
        *,
        bits: int,
        group_size: int = 64,
        mode: str = "affine",
        bias: mx.array | None = None,
        out_dtype: Any = None,
        packed_weights: Any = None,
        prequantized_x: Any = None,
    ) -> mx.array:
        mpp_calls.append((x_in.dtype, tuple(int(d) for d in x_in.shape)))
        assert x_in.dtype in (mx.bfloat16, mx.float16)
        assert packed_weights is not None
        out = mx.quantized_matmul(
            x_in, wq, scales=sq, biases=bq, transpose=True, group_size=group_size, bits=bits, mode=mode
        )
        if bias is not None:
            out = out + bias.astype(out.dtype)
        return out.astype(out_dtype) if out_dtype is not None else out

    monkeypatch.setattr(mpp_linear_mod, "pack_affine_weights_for_mpp_i8", _fake_pack)
    monkeypatch.setattr(mpp_linear_mod, "mpp_quantized_linear", _fake_mpp_linear)

    rng = np.random.default_rng(102)
    x_np = rng.normal(scale=0.1, size=(1, m_rows, k_dim)).astype(np.float32)
    x_f32 = mx.array(x_np, dtype=mx.float32)  # guard: allow-fp32
    x_bf16 = mx.array(x_np, dtype=mx.bfloat16)
    x_f16 = mx.array(x_np, dtype=mx.float16)
    ref_bf16 = lin(x_bf16)
    ref_f16 = lin_f16(x_f16)
    ref_f32 = lin(x_f32)
    mx.eval(x_f32, x_bf16, x_f16, ref_bf16, ref_f16, ref_f32)  # guard: allow-eval

    # 1. Non-GPU default device (`mx.cpu`, `FAST_SILICON_CPU_ONLY` unset): never dispatches MPP.
    monkeypatch.delenv("FAST_SILICON_CPU_ONLY", raising=False)
    assert mx.default_device().type == mx.DeviceType.cpu
    assert is_mpp_cpu_only() is False
    for mod, ref_out, arr, dt in (
        (wrapped, ref_bf16, x_bf16, mx.bfloat16),
        (wrapped_f16, ref_f16, x_f16, mx.float16),
        (wrapped, ref_f32, x_f32, mx.float32),  # guard: allow-fp32
    ):
        assert can_dispatch_mpp(arr) is False
        _assert_zero_ulp(mod(arr), ref_out, expected_dtype=dt)
    assert mpp_calls == []
    assert pack_calls == 0
    assert st.w8_calls == 0
    assert len(st.packed_weights) == 0

    # 2. `FAST_SILICON_CPU_ONLY` truthy variants block MPP even on simulated GPU.
    monkeypatch.setattr(mpp_linear_mod, "_is_gpu_default_device", lambda: True)
    for env_val in ("1", "true", "TRUE", "yes", "YES", "on", " 1 "):
        monkeypatch.setenv("FAST_SILICON_CPU_ONLY", env_val)
        assert is_mpp_cpu_only() is True
        assert can_dispatch_mpp(x_bf16) is False
        assert can_dispatch_mpp(x_f16) is False
        _assert_zero_ulp(wrapped(x_bf16), ref_bf16, expected_dtype=mx.bfloat16)
    assert mpp_calls == []
    assert pack_calls == 0
    assert st.w8_calls == 0

    # 3. Simulated GPU (`FAST_SILICON_CPU_ONLY` unset): FP32 MUST bypass MPP with 0.0 ULP and exact float32 dtype.
    monkeypatch.delenv("FAST_SILICON_CPU_ONLY", raising=False)
    assert can_dispatch_mpp(x_f32) is False
    _assert_zero_ulp(wrapped(x_f32), ref_f32, expected_dtype=mx.float32)  # guard: allow-fp32
    assert mpp_calls == []
    assert pack_calls == 0
    assert st.w8_calls == 0
    assert len(st.packed_weights) == 0

    # 4. Positive control: BF16 & FP16 on simulated GPU dispatch through MPP cleanly.
    assert can_dispatch_mpp(x_bf16) is True
    assert can_dispatch_mpp(x_f16) is True
    _assert_zero_ulp(wrapped(x_bf16), ref_bf16, expected_dtype=mx.bfloat16)
    _assert_zero_ulp(wrapped_f16(x_f16), ref_f16, expected_dtype=mx.float16)
    assert mpp_calls == [(mx.bfloat16, (1, m_rows, k_dim)), (mx.float16, (1, m_rows, k_dim))]
    assert pack_calls == 2
    assert st.w8_calls == 2
    assert len(st.packed_weights) == 2

    # 5. Real Row-41 wide-N default state (`1536x8192`, M=64): FP32 bypasses without packing & preserves float32.
    st_wide = MppPackState(apple10_nax=True, allow_w8a8=True, enabled=True)
    wide_lin = _make_affine_qlinear(1536, 8192, bits=8, seed=105)
    wide_wrapped = wrap_linear_if_mpp_eligible(wide_lin, st_wide)
    assert isinstance(wide_wrapped, MppQuantizedLinear)
    x_wide_f32 = mx.array(
        rng.normal(scale=0.1, size=(1, 64, 1536)).astype(np.float32),
        dtype=mx.float32,  # guard: allow-fp32
    )
    _assert_zero_ulp(wide_wrapped(x_wide_f32), wide_lin(x_wide_f32), expected_dtype=mx.float32)  # guard: allow-fp32
    assert st_wide.w8_calls == 0
    assert len(st_wide.packed_weights) == 0

    # 6. `wrap_quantized_linears_with_mpp(..., apple10_nax=None)` fails closed without HW probe on CPU-only / non-GPU.
    hw_probes = 0

    def _spy_nax() -> bool:
        nonlocal hw_probes
        hw_probes += 1
        return True

    monkeypatch.setattr(mpp_linear_mod, "supports_apple10_nax", _spy_nax)

    class _Stub(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = _make_affine_qlinear(1536, 8192, bits=8, seed=103)

    stub_cpu_env = _Stub()
    monkeypatch.setenv("FAST_SILICON_CPU_ONLY", "1")
    st_cpu_env = wrap_quantized_linears_with_mpp(stub_cpu_env, apple10_nax=None, allow_w8a8=True)
    assert st_cpu_env.enabled is False
    assert type(stub_cpu_env.proj) is nn.QuantizedLinear
    assert hw_probes == 0

    stub_non_gpu = _Stub()
    monkeypatch.delenv("FAST_SILICON_CPU_ONLY", raising=False)
    monkeypatch.setattr(mpp_linear_mod, "_is_gpu_default_device", lambda: False)
    st_non_gpu = wrap_quantized_linears_with_mpp(stub_non_gpu, apple10_nax=None, allow_w8a8=True)
    assert st_non_gpu.enabled is False
    assert type(stub_non_gpu.proj) is nn.QuantizedLinear
    assert hw_probes == 0

    # Even on simulated GPU (`FAST_SILICON_CPU_ONLY` unset), `enabled=False` or an explicit `state`
    # MUST NOT invoke `supports_apple10_nax()`; only `state=None, enabled=True, apple10_nax=None` probes.
    monkeypatch.setattr(mpp_linear_mod, "_is_gpu_default_device", lambda: True)
    stub_disabled = _Stub()
    st_disabled = wrap_quantized_linears_with_mpp(stub_disabled, apple10_nax=None, enabled=False)
    assert st_disabled.enabled is False
    assert type(stub_disabled.proj) is nn.QuantizedLinear
    assert hw_probes == 0

    stub_existing_state = _Stub()
    shared_state = MppPackState(apple10_nax=True, allow_w8a8=True, enabled=True)
    st_reused = wrap_quantized_linears_with_mpp(
        stub_existing_state, apple10_nax=None, state=shared_state
    )
    assert st_reused is shared_state
    assert isinstance(stub_existing_state.proj, MppQuantizedLinear)
    assert hw_probes == 0

    stub_probe = _Stub()
    st_probe = wrap_quantized_linears_with_mpp(stub_probe, apple10_nax=None, allow_w8a8=True, enabled=True)
    assert st_probe.enabled is True
    assert isinstance(stub_probe.proj, MppQuantizedLinear)
    assert hw_probes == 1


def test_mpp_bucketed_linear_group_fp32_cpu_only_and_cpu_device_guards_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`MppBucketedLinearGroup` must bypass shared activation quantization & MPP on CPU-only, non-GPU, and FP32."""
    k_dim, n_dim, m_rows = 128, 128, 8
    q_a = _make_affine_qlinear(k_dim, n_dim, bits=8, bias=False, scale_dtype=mx.bfloat16, seed=201)
    q_b = _make_affine_qlinear(k_dim, n_dim, bits=8, bias=True, scale_dtype=mx.bfloat16, seed=202)
    ref_group = SpecBucketedLinearGroup([("a", q_a), ("b", q_b)])
    # Separate group wrapper with identical weights for clean reference comparison.
    raw_group = SpecBucketedLinearGroup([("a", q_a), ("b", q_b)])
    assert len(raw_group.buckets) == 2

    q_a_f16 = _make_affine_qlinear(k_dim, n_dim, bits=8, bias=False, scale_dtype=mx.float16, seed=204)
    q_b_f16 = _make_affine_qlinear(k_dim, n_dim, bits=8, bias=True, scale_dtype=mx.float16, seed=205)
    ref_group_f16 = SpecBucketedLinearGroup([("a", q_a_f16), ("b", q_b_f16)])
    raw_group_f16 = SpecBucketedLinearGroup([("a", q_a_f16), ("b", q_b_f16)])

    st = MppPackState(
        apple10_nax=True,
        allow_w8a8=True,
        enabled=True,
        min_m_fn=lambda k, n, b: 4 if (b == 8 and (k % 64) == 0 and (n % 64) == 0) else None,
    )
    wrapped = wrap_bucketed_group_if_mpp_eligible(raw_group, st, min_shared_m=4)
    wrapped_f16 = wrap_bucketed_group_if_mpp_eligible(raw_group_f16, st, min_shared_m=4)
    assert isinstance(wrapped, MppBucketedLinearGroup)
    assert isinstance(wrapped_f16, MppBucketedLinearGroup)

    quant_calls: list[mx.Dtype] = []
    mpp_calls: list[tuple[mx.Dtype, bool]] = []

    def _fake_pack(
        wq: mx.array, sq: mx.array, bq: mx.array, *, bits: int, group_size: int = 64
    ) -> tuple[mx.array, mx.array]:
        return mx.zeros((0,), dtype=mx.uint32), mx.zeros((k_dim // 64, n_dim), dtype=mx.uint32)

    def _fake_quant(x2d: mx.array) -> tuple[mx.array, mx.array]:
        quant_calls.append(x2d.dtype)
        assert x2d.dtype in (mx.bfloat16, mx.float16)
        return mx.zeros(x2d.shape, dtype=mx.int8), mx.zeros((k_dim // 64, int(x2d.shape[0]), 2), dtype=mx.uint32)

    def _fake_mpp_linear(
        x_in: mx.array,
        wq: mx.array,
        sq: mx.array,
        bq: mx.array,
        *,
        bits: int,
        group_size: int = 64,
        mode: str = "affine",
        bias: mx.array | None = None,
        out_dtype: Any = None,
        packed_weights: Any = None,
        prequantized_x: Any = None,
    ) -> mx.array:
        mpp_calls.append((x_in.dtype, prequantized_x is not None))
        assert x_in.dtype in (mx.bfloat16, mx.float16)
        out = mx.quantized_matmul(
            x_in, wq, scales=sq, biases=bq, transpose=True, group_size=group_size, bits=bits, mode=mode
        )
        if bias is not None:
            out = out + bias.astype(out.dtype)
        return out.astype(out_dtype) if out_dtype is not None else out

    monkeypatch.setattr(mpp_linear_mod, "pack_affine_weights_for_mpp_i8", _fake_pack)
    monkeypatch.setattr(mpp_linear_mod, "quantize_activations_i8_k64", _fake_quant)
    monkeypatch.setattr(mpp_linear_mod, "mpp_quantized_linear", _fake_mpp_linear)

    rng = np.random.default_rng(203)
    x_np = rng.normal(scale=0.1, size=(1, m_rows, k_dim)).astype(np.float32)
    x_f32 = mx.array(x_np, dtype=mx.float32)  # guard: allow-fp32
    x_bf16 = mx.array(x_np, dtype=mx.bfloat16)
    x_f16 = mx.array(x_np, dtype=mx.float16)
    ref_bf16 = ref_group(x_bf16)
    ref_f32 = ref_group(x_f32)
    ref_f16 = ref_group_f16(x_f16)
    mx.eval(
        x_f32,
        x_bf16,
        x_f16,
        *ref_bf16.values(),
        *ref_f32.values(),
        *ref_f16.values(),
    )  # guard: allow-eval

    # 1. Non-GPU default device (`mx.cpu`): zero shared quant, zero MPP, exact 0.0 ULP.
    monkeypatch.delenv("FAST_SILICON_CPU_ONLY", raising=False)
    for arr, ref_out, dt in ((x_bf16, ref_bf16, mx.bfloat16), (x_f32, ref_f32, mx.float32)):  # guard: allow-fp32
        got = wrapped(arr)
        for name in ("a", "b"):
            _assert_zero_ulp(got[name], ref_out[name], expected_dtype=dt)
    assert quant_calls == []
    assert mpp_calls == []
    assert st.shared_quant_calls == 0
    assert st.w8_calls == 0
    assert st.active_shared_xq is None

    # 2. `FAST_SILICON_CPU_ONLY` blocks shared quant & MPP even on simulated GPU.
    monkeypatch.setattr(mpp_linear_mod, "_is_gpu_default_device", lambda: True)
    for env_val in ("1", "true", "yes"):
        monkeypatch.setenv("FAST_SILICON_CPU_ONLY", env_val)
        got = wrapped(x_bf16)
        for name in ("a", "b"):
            _assert_zero_ulp(got[name], ref_bf16[name], expected_dtype=mx.bfloat16)
    assert quant_calls == []
    assert mpp_calls == []
    assert st.shared_quant_calls == 0
    assert st.w8_calls == 0

    # 3. Simulated GPU + FP32 input: bypasses shared quant & MPP, preserves float32 (0.0 ULP).
    monkeypatch.delenv("FAST_SILICON_CPU_ONLY", raising=False)
    got_f32 = wrapped(x_f32)
    for name in ("a", "b"):
        _assert_zero_ulp(got_f32[name], ref_f32[name], expected_dtype=mx.float32)  # guard: allow-fp32
    assert quant_calls == []
    assert mpp_calls == []
    assert st.shared_quant_calls == 0
    assert st.w8_calls == 0
    assert len(st.packed_weights) == 0

    # 4. Simulated GPU + BF16 / FP16: executes shared quant once per forward and passes `prequantized_x`.
    got_bf16 = wrapped(x_bf16)
    for name in ("a", "b"):
        _assert_zero_ulp(got_bf16[name], ref_bf16[name], expected_dtype=mx.bfloat16)
    got_f16 = wrapped_f16(x_f16)
    for name in ("a", "b"):
        _assert_zero_ulp(got_f16[name], ref_f16[name], expected_dtype=mx.float16)
    assert quant_calls == [mx.bfloat16, mx.float16]
    assert mpp_calls == [
        (mx.bfloat16, True),
        (mx.bfloat16, True),
        (mx.float16, True),
        (mx.float16, True),
    ]
    assert st.shared_quant_calls == 2
    assert st.w8_calls == 4
    assert st.active_shared_xq is None


def test_qwen3_mpp_cpu_only_device_and_row41_wide_n_guards_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`fast_qwen3._mpp_linear` enforces CPU-only/GPU guards in `resolve_qwen_mpp_mode` and Row-41 `N>=8192` in `_w8a8_min_m`."""
    import fast_qwen3._mpp_linear as q3_mpp

    monkeypatch.delenv("FAST_SILICON_QWEN3_MPP", raising=False)
    monkeypatch.delenv("FAST_SILICON_QWEN3_MPP_W8A8", raising=False)
    monkeypatch.delenv("FAST_SILICON_MPP_W8A8", raising=False)

    hw_probes = 0

    def _spy_nax() -> bool:
        nonlocal hw_probes
        hw_probes += 1
        return True

    monkeypatch.setattr(q3_mpp, "supports_apple10_nax", _spy_nax)

    # 1. `FAST_SILICON_CPU_ONLY` forces `(False, False)` even with explicit True args, env=1, and `on_gpu=True`.
    for env_val in ("1", "true", "TRUE", "yes", "on"):
        monkeypatch.setenv("FAST_SILICON_CPU_ONLY", env_val)
        monkeypatch.setenv("FAST_SILICON_QWEN3_MPP_W8A8", "1")
        assert q3_mpp.resolve_qwen_mpp_mode() == (False, False)
        assert q3_mpp.resolve_qwen_mpp_mode(enabled=True, allow_w8a8=True, on_gpu=True) == (False, False)
        assert not q3_mpp.should_use_qwen_mpp_linear(
            128, 4096, 12288, bits=4, apple10_nax=True, on_gpu=True
        )
        assert not q3_mpp.should_use_qwen_mpp_linear(
            128, 4096, 12288, bits=8, apple10_nax=True, allow_w8a8=True, on_gpu=True
        )
    assert hw_probes == 0

    # 2. Non-GPU default MLX device (`mx.cpu`, `FAST_SILICON_CPU_ONLY` unset) forces `(False, False)`.
    monkeypatch.delenv("FAST_SILICON_CPU_ONLY", raising=False)
    assert mx.default_device().type == mx.DeviceType.cpu
    assert q3_mpp.resolve_qwen_mpp_mode() == (False, False)
    assert q3_mpp.resolve_qwen_mpp_mode(enabled=True, allow_w8a8=True) == (False, False)
    assert not q3_mpp.should_use_qwen_mpp_linear(128, 4096, 12288, bits=4)
    assert not q3_mpp.should_use_qwen_mpp_linear(128, 4096, 12288, bits=8, allow_w8a8=True)
    assert hw_probes == 0

    # 3. Simulated Apple10 GPU: Row-41 narrow-N (`N < 8192`) W8A8 shapes MUST be rejected; wide-N (`N >= 8192`) admitted.
    monkeypatch.delenv("FAST_SILICON_QWEN3_MPP_W8A8", raising=False)
    monkeypatch.setattr(mpp_linear_mod, "_is_gpu_default_device", lambda: True)
    assert q3_mpp.resolve_qwen_mpp_mode() == (True, False)
    assert q3_mpp.resolve_qwen_mpp_mode(allow_w8a8=True) == (True, True)
    assert q3_mpp.resolve_qwen_mpp_mode(enabled=False, allow_w8a8=True) == (False, False)

    narrow_shapes = (
        (4096, 2048),
        (12288, 4096),
        (1536, 6144),
        (2048, 8128),
        (1024, 7168),
        (3584, 1024),
        (2048, 2048),
    )
    for k_i, n_i in narrow_shapes:
        assert q3_mpp._w8a8_min_m(k_i, n_i) is None, f"narrow W8A8 shape {(k_i, n_i)} must stay off MPP"
        assert not q3_mpp.is_eligible_qwen_mpp_shape(k_i, n_i, bits=8)
        assert not q3_mpp.should_use_qwen_mpp_linear(
            128, k_i, n_i, bits=8, apple10_nax=True, allow_w8a8=True
        )

    wide_shapes = (
        (1536, 8192),
        (2048, 8192),
        (2048, 9856),
        (2048, 12352),
        (2560, 9216),
        (4096, 12288),
        (4096, 24576),
    )
    for k_i, n_i in wide_shapes:
        assert q3_mpp._w8a8_min_m(k_i, n_i) == 64, f"wide W8A8 shape {(k_i, n_i)} must remain eligible"
        assert q3_mpp.is_eligible_qwen_mpp_shape(k_i, n_i, bits=8)
        assert not q3_mpp.should_use_qwen_mpp_linear(
            32, k_i, n_i, bits=8, apple10_nax=True, allow_w8a8=True
        )
        assert q3_mpp.should_use_qwen_mpp_linear(
            64, k_i, n_i, bits=8, apple10_nax=True, allow_w8a8=True
        )

    # 4. `install_qwen_mpp_linears` stays off on CPU-only/non-GPU (0 HW probes), and on simulated Apple10 GPU
    #    wraps wide-N `1536x8192` while leaving narrow-N `4096x2048` unwrapped.
    narrow_lin = _make_affine_qlinear(4096, 2048, bits=8, seed=301)
    wide_lin = _make_affine_qlinear(1536, 8192, bits=8, seed=302)

    stub_cpu = SimpleNamespace(
        layers=[
            SimpleNamespace(
                mlp=SimpleNamespace(down_proj=narrow_lin),
                self_attn=SimpleNamespace(o_proj=wide_lin),
            )
        ]
    )
    monkeypatch.setenv("FAST_SILICON_CPU_ONLY", "1")
    st_cpu = q3_mpp.install_qwen_mpp_linears(stub_cpu, enabled=True, allow_w8a8=True)
    assert st_cpu.enabled is False
    assert stub_cpu.layers[0].mlp.down_proj is narrow_lin
    assert stub_cpu.layers[0].self_attn.o_proj is wide_lin
    assert hw_probes == 0

    monkeypatch.delenv("FAST_SILICON_CPU_ONLY", raising=False)
    stub_gpu = SimpleNamespace(
        layers=[
            SimpleNamespace(
                mlp=SimpleNamespace(down_proj=narrow_lin),
                self_attn=SimpleNamespace(o_proj=wide_lin),
            )
        ]
    )
    st_gpu = q3_mpp.install_qwen_mpp_linears(stub_gpu, enabled=True, allow_w8a8=True, apple10_nax=True)
    assert st_gpu.enabled is True and st_gpu.allow_w8a8 is True
    assert stub_gpu.layers[0].mlp.down_proj is narrow_lin
    assert isinstance(stub_gpu.layers[0].self_attn.o_proj, q3_mpp.MppQuantizedLinear)

    # FP32 input into wrapped Qwen3 wide-N linear bypasses MPP and preserves float32 (0.0 ULP).
    q3_mpp_calls = 0

    def _fail_if_called(*args: Any, **kwargs: Any) -> mx.array:
        nonlocal q3_mpp_calls
        q3_mpp_calls += 1
        raise AssertionError("Qwen3 MppQuantizedLinear must not dispatch MPP on float32 input")

    monkeypatch.setattr(q3_mpp, "mpp_quantized_linear", _fail_if_called)
    rng = np.random.default_rng(303)
    x_f32 = mx.array(rng.normal(scale=0.1, size=(1, 64, 1536)).astype(np.float32), dtype=mx.float32)  # guard: allow-fp32
    _assert_zero_ulp(
        stub_gpu.layers[0].self_attn.o_proj(x_f32),
        wide_lin(x_f32),
        expected_dtype=mx.float32,  # guard: allow-fp32
    )
    assert q3_mpp_calls == 0
    assert st_gpu.w8_calls == 0


def test_gemma4_apply_qlinear_fp32_cpu_only_and_device_guards_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`FastGemma4Model._apply_qlinear` must guard against FP32, `FAST_SILICON_CPU_ONLY`, and non-GPU device."""
    import fast_gemma4.model as fg4_model
    from fast_gemma4.model import FastGemma4Model

    # Fast dims for exhaustive env/dtype/device matrix (stubbing should_use_mpp_int8_linear to True)
    # plus a real Apple10 Gemma-4 W4A8 shape (`1536x12288`, M=32) check using real `should_use_mpp_int8_linear`.
    k_dim, n_dim, m_rows = 128, 128, 8
    q4_lin = _make_affine_qlinear(k_dim, n_dim, bits=4, bias=True, scale_dtype=mx.bfloat16, seed=401)
    q4_lin_f16 = _make_affine_qlinear(k_dim, n_dim, bits=4, bias=True, scale_dtype=mx.float16, seed=403)
    model = FastGemma4Model.__new__(FastGemma4Model)
    model._mpp_apple10_int8_enabled = True

    mpp_calls: list[mx.Dtype] = []
    pack_calls = 0

    def _fake_get_or_pack(
        ld: dict[str, Any], cache_key: str, mod: Any, *, bits: int, group_size: int = 64
    ) -> tuple[mx.array, mx.array]:
        nonlocal pack_calls
        pack_calls += 1
        val = (
            mx.zeros((0,), dtype=mx.uint32),
            mx.zeros((int(mod.scales.shape[-1]), int(mod.weight.shape[0])), dtype=mx.uint32),
        )
        ld[cache_key] = val
        return val

    def _fake_mpp_linear(
        x_in: mx.array,
        wq: mx.array,
        sq: mx.array,
        bq: mx.array,
        *,
        bits: int,
        group_size: int = 64,
        mode: str = "affine",
        bias: mx.array | None = None,
        out_dtype: Any = None,
        packed_weights: Any = None,
    ) -> mx.array:
        mpp_calls.append(x_in.dtype)
        assert x_in.dtype in (mx.bfloat16, mx.float16)
        out = mx.quantized_matmul(
            x_in, wq, scales=sq, biases=bq, transpose=True, group_size=group_size, bits=bits, mode=mode
        )
        if bias is not None:
            out = out + bias.astype(out.dtype)
        return out.astype(out_dtype) if out_dtype is not None else out

    monkeypatch.setattr(fg4_model, "get_or_pack_affine_module_weights", _fake_get_or_pack)
    monkeypatch.setattr(fg4_model, "mpp_quantized_linear", _fake_mpp_linear)

    rng = np.random.default_rng(402)
    x_np = rng.normal(scale=0.1, size=(1, m_rows, k_dim)).astype(np.float32)
    x_f32 = mx.array(x_np, dtype=mx.float32)  # guard: allow-fp32
    x_bf16 = mx.array(x_np, dtype=mx.bfloat16)
    x_f16 = mx.array(x_np, dtype=mx.float16)
    ref_bf16 = q4_lin(x_bf16)
    ref_f16 = q4_lin_f16(x_f16)
    ref_f32 = q4_lin(x_f32)
    mx.eval(x_f32, x_bf16, x_f16, ref_bf16, ref_f16, ref_f32)  # guard: allow-eval

    with monkeypatch.context() as mp:
        mp.setattr(fg4_model, "should_use_mpp_int8_linear", lambda *a, **kw: True)

        # 1. Non-GPU default device (`mx.cpu`, `FAST_SILICON_CPU_ONLY` unset): bypasses MPP cleanly.
        mp.delenv("FAST_SILICON_CPU_ONLY", raising=False)
        ld: dict[str, Any] = {"gate_up_proj": q4_lin, "gate_up_proj_f16": q4_lin_f16}
        for key, ref_out, arr, dt in (
            ("gate_up_proj", ref_bf16, x_bf16, mx.bfloat16),
            ("gate_up_proj_f16", ref_f16, x_f16, mx.float16),
            ("gate_up_proj", ref_f32, x_f32, mx.float32),  # guard: allow-fp32
        ):
            _assert_zero_ulp(model._apply_qlinear(ld, key, arr), ref_out, expected_dtype=dt)
        assert mpp_calls == []
        assert pack_calls == 0
        assert "_mpp_i8_gate_up_proj" not in ld
        assert "_mpp_i8_gate_up_proj_f16" not in ld

        # 2. `FAST_SILICON_CPU_ONLY` short-circuits even when `mx.default_device()` returns `mx.gpu`.
        mp.setattr(fg4_model.mx, "default_device", lambda: mx.gpu)
        for env_val in ("1", "true", "TRUE", "yes", "on"):
            mp.setenv("FAST_SILICON_CPU_ONLY", env_val)
            _assert_zero_ulp(
                model._apply_qlinear(ld, "gate_up_proj", x_bf16),
                ref_bf16,
                expected_dtype=mx.bfloat16,
            )
        assert mpp_calls == []
        assert pack_calls == 0
        assert "_mpp_i8_gate_up_proj" not in ld

        # 3. Simulated GPU (`FAST_SILICON_CPU_ONLY` unset) + FP32 input: bypasses MPP, preserves float32 (0.0 ULP).
        mp.delenv("FAST_SILICON_CPU_ONLY", raising=False)
        _assert_zero_ulp(
            model._apply_qlinear(ld, "gate_up_proj", x_f32),
            ref_f32,
            expected_dtype=mx.float32,  # guard: allow-fp32
        )
        assert mpp_calls == []
        assert pack_calls == 0
        assert "_mpp_i8_gate_up_proj" not in ld

        # 4. Positive control: BF16 & FP16 on simulated Apple10 GPU dispatch to MPP cleanly.
        _assert_zero_ulp(model._apply_qlinear(ld, "gate_up_proj", x_bf16), ref_bf16, expected_dtype=mx.bfloat16)
        _assert_zero_ulp(model._apply_qlinear(ld, "gate_up_proj_f16", x_f16), ref_f16, expected_dtype=mx.float16)
        assert mpp_calls == [mx.bfloat16, mx.float16]
        assert pack_calls == 2
        assert "_mpp_i8_gate_up_proj" in ld
        assert "_mpp_i8_gate_up_proj_f16" in ld

    # 5. Real Gemma-4 W4A8 shape (`1536x12288`, M=32) with unmocked `should_use_mpp_int8_linear`:
    #    FP32 stays off MPP (0.0 ULP float32), BF16 dispatches on simulated GPU.
    real_lin = _make_affine_qlinear(1536, 12288, bits=4, bias=False, scale_dtype=mx.bfloat16, seed=405)
    real_ld: dict[str, Any] = {"gate_up_proj": real_lin}
    x_real_np = rng.normal(scale=0.1, size=(1, 32, 1536)).astype(np.float32)
    x_real_f32 = mx.array(x_real_np, dtype=mx.float32)  # guard: allow-fp32
    x_real_bf16 = mx.array(x_real_np, dtype=mx.bfloat16)
    monkeypatch.delenv("FAST_SILICON_CPU_ONLY", raising=False)
    monkeypatch.setattr(fg4_model.mx, "default_device", lambda: mx.gpu)
    _assert_zero_ulp(
        model._apply_qlinear(real_ld, "gate_up_proj", x_real_f32),
        real_lin(x_real_f32),
        expected_dtype=mx.float32,  # guard: allow-fp32
    )
    assert len(mpp_calls) == 2
    assert "_mpp_i8_gate_up_proj" not in real_ld
    got_real_bf16 = model._apply_qlinear(real_ld, "gate_up_proj", x_real_bf16)
    assert got_real_bf16.dtype == mx.bfloat16
    assert len(mpp_calls) == 3
    assert "_mpp_i8_gate_up_proj" in real_ld


def test_gemma4_bf16_lm_head_and_mlp_mpp_guards_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`FastGemma4Model` BF16 LM-head (`_can_use_lm_head_mpp`/`_apply_lm_head`) and `_run_mlp` MPP paths must honor CPU-only, non-GPU, and FP32 guards."""
    import fast_gemma4.model as fg4_model
    from fast_gemma4.model import FastGemma4Model

    k_dim, h_dim, v_dim = 64, 64, 64
    rng = np.random.default_rng(501)

    model = FastGemma4Model.__new__(FastGemma4Model)
    model.use_mpp = True
    model._mpp_bf16_supported = True
    model._gpu_family = "apple9"
    model._mpp_apple10_enabled = False
    model._mpp_apple10_int8_enabled = False
    model._lm_head_mpp_min_m = 64
    model._mpp_prefill_min_m = 96
    model.mpp_m32_cutoff = 96
    model.mlp_dtype_name = "bfloat16"
    model.act_dtype = mx.bfloat16
    model.vocab_size = v_dim
    model.softcap = None

    w_lm = mx.array(rng.normal(scale=0.05, size=(v_dim, k_dim)).astype(np.float32), dtype=mx.bfloat16)
    lm_head = nn.Linear(k_dim, v_dim, bias=False)
    lm_head.weight = w_lm
    model.lm_head = lm_head
    model.w_lm_bf16_pad = w_lm

    w_g = mx.array(rng.normal(scale=0.05, size=(h_dim, k_dim)).astype(np.float32), dtype=mx.bfloat16)
    w_u = mx.array(rng.normal(scale=0.05, size=(h_dim, k_dim)).astype(np.float32), dtype=mx.bfloat16)
    w_gu = mx.concatenate([w_g, w_u], axis=0)
    w_dn = mx.array(rng.normal(scale=0.05, size=(k_dim, h_dim)).astype(np.float32), dtype=mx.bfloat16)
    gate_up_lin = nn.Linear(k_dim, 2 * h_dim, bias=False)
    gate_up_lin.weight = w_gu
    down_lin = nn.Linear(h_dim, k_dim, bias=False)
    down_lin.weight = w_dn
    ld: dict[str, Any] = {
        "gate_up_proj": gate_up_lin,
        "down_proj": down_lin,
        "w_g": w_g,
        "w_u": w_u,
        "w_gu": w_gu,
        "w_dn": w_dn,
    }
    mx.eval(w_lm, w_g, w_u, w_gu, w_dn)  # guard: allow-eval

    lm_mpp_calls: list[mx.Dtype] = []
    geglu_mpp_calls: list[tuple[int, mx.Dtype]] = []

    def _cpu_fused_geglu_split(gate_up: mx.array) -> mx.array:
        half = gate_up.shape[-1] // 2
        return nn.gelu_approx(gate_up[..., :half]) * gate_up[..., half:]

    def _fake_mpp_linear_bf16(x_in: mx.array, w_nk: mx.array, tm: int = 32, tn: int = 32) -> mx.array:
        lm_mpp_calls.append(x_in.dtype)
        return x_in @ w_nk.T

    def _fake_mpp_fused_geglu_bf16(
        x_in: mx.array, wg: mx.array, wu: mx.array, wgu: mx.array, m32_cutoff: int = 96
    ) -> mx.array:
        geglu_mpp_calls.append((x_in.size // x_in.shape[-1], x_in.dtype))
        return _cpu_fused_geglu_split(x_in @ wgu.T)

    monkeypatch.setattr(fg4_model, "fused_geglu_split", _cpu_fused_geglu_split)
    monkeypatch.setattr(fg4_model, "mpp_linear_bf16", _fake_mpp_linear_bf16)
    monkeypatch.setattr(fg4_model, "mpp_fused_geglu_bf16", _fake_mpp_fused_geglu_bf16)

    x96_np = rng.normal(scale=0.1, size=(1, 96, k_dim)).astype(np.float32)
    x96_bf16 = mx.array(x96_np, dtype=mx.bfloat16)
    x96_f32 = mx.array(x96_np, dtype=mx.float32)  # guard: allow-fp32
    x32_bf16 = mx.array(x96_np[:, :32, :], dtype=mx.bfloat16)
    x32_f32 = mx.array(x96_np[:, :32, :], dtype=mx.float32)  # guard: allow-fp32
    ref_lm_bf16 = lm_head(x96_bf16)
    ref_lm_f32 = lm_head(x96_f32)
    ref_mlp32_bf16 = down_lin(fg4_model.fused_geglu_split(gate_up_lin(x32_bf16)))
    ref_mlp32_f32 = down_lin(fg4_model.fused_geglu_split(gate_up_lin(x32_f32)))
    ref_mlp96_bf16 = down_lin(fg4_model.fused_geglu_split(gate_up_lin(x96_bf16)))
    ref_mlp96_f32 = down_lin(fg4_model.fused_geglu_split(gate_up_lin(x96_f32)))
    mx.eval(
        x96_bf16,
        x96_f32,
        x32_bf16,
        x32_f32,
        ref_lm_bf16,
        ref_lm_f32,
        ref_mlp32_bf16,
        ref_mlp32_f32,
        ref_mlp96_bf16,
        ref_mlp96_f32,
    )  # guard: allow-eval

    # 1. Non-GPU default device (`mx.cpu`, `FAST_SILICON_CPU_ONLY` unset): zero BF16 MPP dispatches.
    monkeypatch.delenv("FAST_SILICON_CPU_ONLY", raising=False)
    assert mx.default_device().type == mx.DeviceType.cpu
    assert model._can_use_lm_head_mpp(x96_bf16) is False
    _assert_zero_ulp(model._apply_lm_head(x96_bf16, apply_softcap=False), ref_lm_bf16, expected_dtype=mx.bfloat16)
    _assert_zero_ulp(model._run_mlp(x32_bf16, ld, allow_mpp=True), ref_mlp32_bf16, expected_dtype=mx.bfloat16)
    _assert_zero_ulp(model._run_mlp(x96_bf16, ld, allow_mpp=True), ref_mlp96_bf16, expected_dtype=mx.bfloat16)
    assert lm_mpp_calls == []
    assert geglu_mpp_calls == []

    # 2. `FAST_SILICON_CPU_ONLY` blocks LM-head and MLP BF16 MPP even on simulated GPU.
    monkeypatch.setattr(mpp_linear_mod, "_is_gpu_default_device", lambda: True)
    for env_val in ("1", "true", "yes"):
        monkeypatch.setenv("FAST_SILICON_CPU_ONLY", env_val)
        assert model._can_use_lm_head_mpp(x96_bf16) is False
        _assert_zero_ulp(model._apply_lm_head(x96_bf16, apply_softcap=False), ref_lm_bf16, expected_dtype=mx.bfloat16)
        _assert_zero_ulp(model._run_mlp(x32_bf16, ld, allow_mpp=True), ref_mlp32_bf16, expected_dtype=mx.bfloat16)
        _assert_zero_ulp(model._run_mlp(x96_bf16, ld, allow_mpp=True), ref_mlp96_bf16, expected_dtype=mx.bfloat16)
    assert lm_mpp_calls == []
    assert geglu_mpp_calls == []

    # 3. Simulated GPU + FP32 / FP16 input: bypasses BF16 MPP on LM-head (even if act_dtype matches) & MLP, preserving dtype.
    monkeypatch.delenv("FAST_SILICON_CPU_ONLY", raising=False)
    x96_f16 = mx.array(x96_np, dtype=mx.float16)
    model.act_dtype = mx.float16
    assert model._can_use_lm_head_mpp(x96_f16) is False
    model.act_dtype = mx.float32  # guard: allow-fp32
    assert model._can_use_lm_head_mpp(x96_f32) is False
    _assert_zero_ulp(
        model._apply_lm_head(x96_f32, apply_softcap=False),
        ref_lm_f32,
        expected_dtype=mx.float32,  # guard: allow-fp32
    )
    _assert_zero_ulp(
        model._run_mlp(x32_f32, ld, allow_mpp=True),
        ref_mlp32_f32,
        expected_dtype=mx.float32,  # guard: allow-fp32
    )
    _assert_zero_ulp(
        model._run_mlp(x96_f32, ld, allow_mpp=True),
        ref_mlp96_f32,
        expected_dtype=mx.float32,  # guard: allow-fp32
    )
    assert lm_mpp_calls == []
    assert geglu_mpp_calls == []

    # 4. Positive control on simulated GPU with BF16: dispatches LM-head & MLP (`16<=M<=64` and `M>=prefill_min_m`) MPP cleanly.
    model.act_dtype = mx.bfloat16
    assert model._can_use_lm_head_mpp(x96_bf16) is True
    _assert_zero_ulp(model._apply_lm_head(x96_bf16, apply_softcap=False), ref_lm_bf16, expected_dtype=mx.bfloat16)
    _assert_zero_ulp(model._run_mlp(x32_bf16, ld, allow_mpp=True), ref_mlp32_bf16, expected_dtype=mx.bfloat16)
    _assert_zero_ulp(model._run_mlp(x96_bf16, ld, allow_mpp=True), ref_mlp96_bf16, expected_dtype=mx.bfloat16)
    assert lm_mpp_calls == [mx.bfloat16, mx.bfloat16]
    assert geglu_mpp_calls == [(32, mx.bfloat16), (96, mx.bfloat16)]
