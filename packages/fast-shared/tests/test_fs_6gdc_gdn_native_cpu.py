"""Pure-CPU dispatch, gating, state-mode, and validation tests for opt-in Apple10 GDN native any-B (`fs-6gdc`)."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from fast_shared.gdn_cache import RollingDeltaSlotCache
import fast_shared.gdn_kernels as gk
from fast_shared.gdn_kernels import (
    GDN_NATIVE_ANY_B_ENV,
    GDN_NATIVE_ANY_B_MIN_T,
    GDN_NATIVE_PROTECTED_LAYERS,
    gated_delta_update_fallback,
    gdn_delta_update,
    gdn_delta_update_slot_indexed,
    quantize_gdn_state_blk32,
    quantize_gdn_state_ef4,
    resolve_gdn_native_any_b,
)


@pytest.fixture(autouse=True)
def _cpu_and_clean_env(monkeypatch: pytest.MonkeyPatch):
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    monkeypatch.delenv(GDN_NATIVE_ANY_B_ENV, raising=False)
    monkeypatch.delenv("FAST_SILICON_GDN_CHUNKWISE_WY", raising=False)
    monkeypatch.delenv("FAST_SILICON_GDN_WY", raising=False)
    try:
        yield
    finally:
        mx.set_default_device(prev)


@dataclass
class _MockGpuSpies:
    native_calls: list[dict[str, Any]]
    wy_calls: list[tuple[int, int, str]]
    metal_calls: list[str]
    fallback_calls: list[str]
    real_native: Any


def _install_mock_gpu(monkeypatch: pytest.MonkeyPatch, *, run_real_native: bool = True) -> _MockGpuSpies:
    real_native = mx.fast.gated_delta_update
    real_fallback = gk.gated_delta_update_fallback
    spies = _MockGpuSpies(
        native_calls=[],
        wy_calls=[],
        metal_calls=[],
        fallback_calls=[],
        real_native=real_native,
    )

    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(mx, "default_device", lambda: SimpleNamespace(type=mx.DeviceType.gpu))

    def _spy_native(q, k, v, g, beta, init_state=None, mask=None):
        spies.native_calls.append(
            {
                "q_shape": tuple(int(d) for d in q.shape),
                "q_dtype": q.dtype,
                "k_dtype": k.dtype,
                "v_shape": tuple(int(d) for d in v.shape),
                "v_dtype": v.dtype,
                "g_shape": tuple(int(d) for d in g.shape),
                "g_dtype": g.dtype,
                "beta_dtype": beta.dtype,
                "init_state": init_state,
                "mask": mask,
            }
        )
        if run_real_native:
            return real_native(q, k, v, g, beta, init_state, stream=mx.cpu)
        b_sz, hv, dv = int(v.shape[0]), int(v.shape[2]), int(v.shape[3])
        dk = int(q.shape[3])
        y = mx.zeros(v.shape, dtype=q.dtype)
        st = mx.zeros((b_sz, hv, dv, dk), dtype=mx.float32)  # guard: allow-fp32
        return [y, st]

    def _spy_wy(q, k, v, g, beta, state=None, *, state_mode="fp32", use_kernel=True):
        _ = (k, g, beta, state, use_kernel)
        spies.wy_calls.append((int(q.shape[0]), int(q.shape[1]), str(state_mode)))
        b_sz, hv, dv, dk = int(q.shape[0]), int(v.shape[2]), int(v.shape[3]), int(q.shape[3])
        st = gk._state_for_mode(b_sz, hv, dv, dk, None, state_mode)
        return mx.zeros_like(v), st

    def _fake_metal_kern(**kwargs):
        spies.metal_calls.append("metal")
        return [mx.zeros(sh, dtype=dt) for sh, dt in zip(kwargs["output_shapes"], kwargs["output_dtypes"])]

    def _spy_fallback(*args, **kwargs):
        spies.fallback_calls.append("fallback")
        if run_real_native:
            return real_fallback(*args, **kwargs)
        q_a, _k_a, v_a = args[0], args[1], args[2]
        st_mode = kwargs.get("state_mode", "fp32")
        b_sz, hv, dv, dk = int(q_a.shape[0]), int(v_a.shape[2]), int(v_a.shape[3]), int(q_a.shape[3])
        return mx.zeros(v_a.shape, dtype=q_a.dtype), gk._state_for_mode(b_sz, hv, dv, dk, None, st_mode)

    monkeypatch.setattr(mx.fast, "gated_delta_update", _spy_native)
    monkeypatch.setattr(gk, "gdn_chunkwise_wy_prefill", _spy_wy)
    for key in list(gk._GDN_DECODE_SHARED.keys()):
        monkeypatch.setitem(gk._GDN_DECODE_SHARED, key, _fake_metal_kern)
    monkeypatch.setattr(gk, "_gdn_exact_decode_kernel", lambda _seg: _fake_metal_kern)
    monkeypatch.setattr(gk, "_get_gdn_slot_kernel", lambda **_kw: _fake_metal_kern)
    monkeypatch.setattr(gk, "gated_delta_update_fallback", _spy_fallback)
    return spies


def _make_inputs(
    b_sz: int,
    t_len: int,
    *,
    hk: int = 2,
    hv: int = 4,
    dk: int = 32,
    dv: int = 32,
    dtype: mx.Dtype = mx.bfloat16,
    seed: int = 0,
    g_4d_tail: int | None = None,
    beta_dtype: mx.Dtype | None = None,
):
    rng = np.random.default_rng(seed)
    q = mx.array(rng.normal(0.0, 0.15, (b_sz, t_len, hk, dk)).astype(np.float32), dtype=dtype)
    k = mx.array(rng.normal(0.0, 0.15, (b_sz, t_len, hk, dk)).astype(np.float32), dtype=dtype)
    v = mx.array(rng.normal(0.0, 0.15, (b_sz, t_len, hv, dv)).astype(np.float32), dtype=dtype)
    g_shape = (b_sz, t_len, hv) if g_4d_tail is None else (b_sz, t_len, hv, g_4d_tail)
    g = mx.array(rng.uniform(0.8, 0.98, g_shape).astype(np.float32), dtype=mx.float32)  # guard: allow-fp32
    b_dt = dtype if beta_dtype is None else beta_dtype
    beta = mx.array(rng.uniform(0.05, 0.25, (b_sz, t_len, hv)).astype(np.float32), dtype=b_dt)
    return q, k, v, g, beta


def _make_dense_state(b_sz: int, hv: int, dv: int, dk: int, *, seed: int = 10) -> mx.array:
    rng = np.random.default_rng(seed)
    return mx.array(rng.normal(0.0, 0.2, (b_sz, hv, dv, dk)).astype(np.float32), dtype=mx.float32)  # guard: allow-fp32


def _call_dispatcher(
    kind: str,
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    *,
    state_mode: str = "fp32",
    masked: bool = False,
    **kwargs: Any,
):
    b_sz, t_len = int(q.shape[0]), int(q.shape[1])
    hv, dv, dk = int(v.shape[2]), int(v.shape[3]), int(q.shape[3])
    if kind == "slot":
        pool = mx.zeros((max(b_sz, 1), hv, dv, dk), dtype=mx.bfloat16 if state_mode == "bf16" else mx.float32)  # guard: allow-fp32
        slot_ids = mx.arange(b_sz, dtype=mx.int32)
        v_lens = [max(0, t_len - 1)] * b_sz if masked else None
        extra: dict[str, Any] = {}
        if state_mode in ("int8_blk32", "int8_ef4"):
            extra["codes_pool"] = mx.zeros((max(b_sz, 1), hv, dv, dk), dtype=mx.int8)
            extra["scales_pool"] = mx.zeros((max(b_sz, 1), hv, dv, dk // 32), dtype=mx.bfloat16)
            if state_mode == "int8_ef4":
                extra["ef_pool"] = mx.zeros((max(b_sz, 1), hv, dv, dk // 4), dtype=mx.uint16)
        else:
            extra["state_pool"] = pool
        return gdn_delta_update_slot_indexed(
            q,
            k,
            v,
            g,
            beta,
            slot_ids,
            state_mode=state_mode,
            valid_lengths=v_lens,
            **extra,
            **kwargs,
        )
    mask = mx.ones((b_sz, t_len), dtype=mx.bool_) if masked else None
    return gdn_delta_update(
        q,
        k,
        v,
        g,
        beta,
        None,
        mask,
        state_mode=state_mode,
        **kwargs,
    )


def _assert_arrays_close(actual: mx.array, expected: mx.array, *, atol: float = 0.0) -> None:
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    if actual.dtype == mx.bfloat16 and atol == 0.0:
        np.testing.assert_array_equal(np.asarray(actual.view(mx.uint16)), np.asarray(expected.view(mx.uint16)))
        return
    a_np = np.asarray(actual.astype(mx.float32))  # guard: allow-fp32
    e_np = np.asarray(expected.astype(mx.float32))  # guard: allow-fp32
    if atol == 0.0:
        np.testing.assert_array_equal(a_np, e_np)
    else:
        assert float(np.max(np.abs(a_np - e_np))) <= atol


def test_constants_defaults() -> None:
    assert GDN_NATIVE_ANY_B_ENV == "FAST_SILICON_GDN_NATIVE_ANY_B"
    assert GDN_NATIVE_ANY_B_MIN_T == 64
    assert GDN_NATIVE_PROTECTED_LAYERS == (0, 1)


@pytest.mark.parametrize("kind", ("slot", "dense"))
def test_default_off_and_env_override_precedence(monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    spies = _install_mock_gpu(monkeypatch, run_real_native=False)
    q, k, v, g, beta = _make_inputs(4, 128)

    # Default OFF even on Apple10 GPU with B=4, T=128, layer_idx=2
    _call_dispatcher(kind, q, k, v, g, beta, apple10_nax=True, layer_idx=2)
    assert len(spies.native_calls) == 0
    assert len(spies.metal_calls) == 1

    # Env flag off / unrecognized values fail closed
    for raw in ("", "0", "false", "off", "no", "2", "auto", "maybe"):
        monkeypatch.setenv(GDN_NATIVE_ANY_B_ENV, raw)
        _call_dispatcher(kind, q, k, v, g, beta, apple10_nax=True, layer_idx=2)
    assert len(spies.native_calls) == 0

    # Env flag truthy values opt in
    for raw in ("1", "true", "ON", " Yes "):
        spies.native_calls.clear()
        monkeypatch.setenv(GDN_NATIVE_ANY_B_ENV, raw)
        _call_dispatcher(kind, q, k, v, g, beta, apple10_nax=True, layer_idx=2)
        assert len(spies.native_calls) == 1, f"expected env={raw!r} to opt in"

    # Explicit native_any_b=False (and np.bool_(False)) overrides env=1
    monkeypatch.setenv(GDN_NATIVE_ANY_B_ENV, "1")
    spies.native_calls.clear()
    _call_dispatcher(kind, q, k, v, g, beta, apple10_nax=True, layer_idx=2, native_any_b=False)
    _call_dispatcher(kind, q, k, v, g, beta, apple10_nax=True, layer_idx=2, native_any_b=np.bool_(False))
    assert len(spies.native_calls) == 0

    # Explicit native_any_b=True (and np.bool_(True)) overrides env=0
    monkeypatch.setenv(GDN_NATIVE_ANY_B_ENV, "0")
    _call_dispatcher(kind, q, k, v, g, beta, apple10_nax=True, layer_idx=2, native_any_b=True)
    _call_dispatcher(kind, q, k, v, g, beta, apple10_nax=True, layer_idx=2, native_any_b=np.bool_(True))
    assert len(spies.native_calls) == 2


@pytest.mark.parametrize("kind", ("slot", "dense"))
def test_layer_protection_and_unknown_layer_policy(monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    spies = _install_mock_gpu(monkeypatch, run_real_native=False)
    q, k, v, g, beta = _make_inputs(2, 64)

    # L0 and L1 always excluded under default protected layers, even with native_allow_unknown_layer=True
    for bad_layer in (0, 1, np.int32(0), np.int64(1)):
        _call_dispatcher(
            kind,
            q,
            k,
            v,
            g,
            beta,
            apple10_nax=True,
            native_any_b=True,
            layer_idx=bad_layer,
            native_allow_unknown_layer=True,
        )
    assert len(spies.native_calls) == 0

    # layer_idx=None fails closed when native_protected_layers is non-empty
    _call_dispatcher(kind, q, k, v, g, beta, apple10_nax=True, native_any_b=True, layer_idx=None)
    assert len(spies.native_calls) == 0

    # layer_idx=None allowed when native_allow_unknown_layer=True or native_protected_layers=()
    _call_dispatcher(
        kind,
        q,
        k,
        v,
        g,
        beta,
        apple10_nax=True,
        native_any_b=True,
        layer_idx=None,
        native_allow_unknown_layer=True,
    )
    _call_dispatcher(
        kind,
        q,
        k,
        v,
        g,
        beta,
        apple10_nax=True,
        native_any_b=True,
        layer_idx=None,
        native_protected_layers=(),
    )
    assert len(spies.native_calls) == 2

    # L2 and L38 (and np.int64) are eligible
    spies.native_calls.clear()
    for good_layer in (2, 38, np.int64(3)):
        _call_dispatcher(kind, q, k, v, g, beta, apple10_nax=True, native_any_b=True, layer_idx=good_layer)
    assert len(spies.native_calls) == 3

    # Custom protected set blocks extra high-pole layers; empty tuple permits L0 explicitly
    spies.native_calls.clear()
    _call_dispatcher(
        kind,
        q,
        k,
        v,
        g,
        beta,
        apple10_nax=True,
        native_any_b=True,
        layer_idx=34,
        native_protected_layers={0, 1, 34, 37, 38},
    )
    assert len(spies.native_calls) == 0
    _call_dispatcher(
        kind,
        q,
        k,
        v,
        g,
        beta,
        apple10_nax=True,
        native_any_b=True,
        layer_idx=0,
        native_protected_layers=(),
    )
    assert len(spies.native_calls) == 1


@pytest.mark.parametrize("kind", ("slot", "dense"))
def test_boundaries_and_safety_exclusions(monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    spies = _install_mock_gpu(monkeypatch, run_real_native=False)

    # t_len=63 blocked, t_len=64 allowed
    _call_dispatcher(kind, *_make_inputs(2, 63), apple10_nax=True, native_any_b=True, layer_idx=2)
    assert len(spies.native_calls) == 0
    _call_dispatcher(kind, *_make_inputs(2, 64), apple10_nax=True, native_any_b=True, layer_idx=2)
    assert len(spies.native_calls) == 1

    # Custom native_min_t works for T >= 2, but T == 1 is ALWAYS blocked (Row 218)
    spies.native_calls.clear()
    _call_dispatcher(kind, *_make_inputs(2, 1), apple10_nax=True, native_any_b=True, layer_idx=2, native_min_t=1)
    _call_dispatcher(kind, *_make_inputs(2, 15), apple10_nax=True, native_any_b=True, layer_idx=2, native_min_t=16)
    assert len(spies.native_calls) == 0
    _call_dispatcher(kind, *_make_inputs(2, 16), apple10_nax=True, native_any_b=True, layer_idx=2, native_min_t=16)
    assert len(spies.native_calls) == 1

    # exact_order=True, masked, Apple9 (is_nax=False), 4D per-channel g, hv % hk != 0, use_kernel=False all blocked
    q, k, v, g, beta = _make_inputs(2, 64)
    spies.native_calls.clear()
    spies.fallback_calls.clear()
    _call_dispatcher(kind, q, k, v, g, beta, apple10_nax=True, native_any_b=True, layer_idx=2, exact_order=True)
    _call_dispatcher(kind, q, k, v, g, beta, apple10_nax=True, native_any_b=True, layer_idx=2, masked=True)
    _call_dispatcher(kind, q, k, v, g, beta, apple10_nax=False, native_any_b=True, layer_idx=2)
    _call_dispatcher(kind, *_make_inputs(2, 64, g_4d_tail=32), apple10_nax=True, native_any_b=True, layer_idx=2)
    _call_dispatcher(kind, *_make_inputs(2, 64, hk=3, hv=4), apple10_nax=True, native_any_b=True, layer_idx=2)
    _call_dispatcher(kind, q, k, v, g, beta, apple10_nax=True, native_any_b=True, layer_idx=2, use_kernel=False)
    assert len(spies.native_calls) == 0
    assert len(spies.fallback_calls) == 3

    # Trailing-1 4D g squeezes to 3D and IS eligible
    _call_dispatcher(kind, *_make_inputs(2, 64, g_4d_tail=1), apple10_nax=True, native_any_b=True, layer_idx=2)
    assert len(spies.native_calls) == 1

    # chunkwise_wy="on" takes priority over native_any_b at T=128; at T=64 (< WY min_t=128) native_any_b runs
    spies.native_calls.clear()
    spies.wy_calls.clear()
    _call_dispatcher(
        kind,
        *_make_inputs(2, 128),
        apple10_nax=True,
        native_any_b=True,
        layer_idx=2,
        chunkwise_wy="on",
    )
    assert spies.wy_calls == [(2, 128, "fp32")]
    assert len(spies.native_calls) == 0
    _call_dispatcher(
        kind,
        *_make_inputs(2, 64),
        apple10_nax=True,
        native_any_b=True,
        layer_idx=2,
        chunkwise_wy="on",
    )
    assert len(spies.wy_calls) == 1
    assert len(spies.native_calls) == 1

    # Missing mx.fast.gated_delta_update cleanly bypasses native path
    monkeypatch.setattr(gk.mx, "fast", SimpleNamespace())
    spies.metal_calls.clear()
    _call_dispatcher(kind, q, k, v, g, beta, apple10_nax=True, native_any_b=True, layer_idx=2)
    assert len(spies.metal_calls) == 1


def test_non_gpu_cpu_never_calls_native(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []

    def _forbid(*_a, **_kw):
        calls.append(1)
        raise AssertionError("mx.fast.gated_delta_update must not run on CPU default device")

    monkeypatch.setattr(mx.fast, "gated_delta_update", _forbid)
    q, k, v, g, beta = _make_inputs(2, 4, dtype=mx.float32)
    gdn_delta_update(q, k, v, g, beta, None, apple10_nax=True, native_any_b=True, native_min_t=2, layer_idx=2)
    gdn_delta_update_slot_indexed(
        q,
        k,
        v,
        g,
        beta,
        mx.array([0, 1], dtype=mx.int32),
        apple10_nax=True,
        native_any_b=True,
        native_min_t=2,
        layer_idx=2,
    )
    assert calls == []


def test_b1_behavior_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    spies = _install_mock_gpu(monkeypatch, run_real_native=False)

    # slot_indexed preserves existing Apple10 native_b1_tgt1 for B=1, T>1 (including T=4, L0, native_any_b=False)
    for t_len, native_flag, layer_idx in ((4, None, None), (4, False, 0), (128, False, 0)):
        spies.native_calls.clear()
        _call_dispatcher(
            "slot",
            *_make_inputs(1, t_len),
            apple10_nax=True,
            native_any_b=native_flag,
            layer_idx=layer_idx,
        )
        assert len(spies.native_calls) == 1

    # slot_indexed B=1, T=1 and B=1, T=4 exact_order=True stay off
    spies.native_calls.clear()
    _call_dispatcher("slot", *_make_inputs(1, 1), apple10_nax=True, native_any_b=True, layer_idx=2, native_min_t=1)
    _call_dispatcher("slot", *_make_inputs(1, 4), apple10_nax=True, exact_order=True, native_any_b=True, layer_idx=2)
    assert len(spies.native_calls) == 0

    # gdn_delta_update keeps B=1 unchanged (stays on Metal kernel even with native_any_b=True)
    spies.native_calls.clear()
    spies.metal_calls.clear()
    _call_dispatcher("dense", *_make_inputs(1, 4), apple10_nax=True, native_any_b=True, layer_idx=2, native_min_t=2)
    _call_dispatcher("dense", *_make_inputs(1, 128), apple10_nax=True, native_any_b=True, layer_idx=2)
    assert len(spies.native_calls) == 0
    assert len(spies.metal_calls) == 2

    # slot_indexed B=1, T=4 also skips native cleanly when mx.fast.gated_delta_update is absent
    with monkeypatch.context() as mp:
        mp.setattr(gk.mx, "fast", SimpleNamespace())
        spies.metal_calls.clear()
        _call_dispatcher("slot", *_make_inputs(1, 4), apple10_nax=True)
        assert len(spies.metal_calls) == 1


@pytest.mark.parametrize("in_dtype", (mx.bfloat16, mx.float16, mx.float32))
@pytest.mark.parametrize("state_mode", ("fp32", "bf16", "int8_blk32", "int8_ef4"))
def test_state_modes_dtypes_and_scattered_slots(
    monkeypatch: pytest.MonkeyPatch,
    in_dtype: mx.Dtype,
    state_mode: str,
) -> None:
    spies = _install_mock_gpu(monkeypatch, run_real_native=True)
    b_slots, hk, hv, dk, dv, t_len = 6, 2, 4, 32, 32, 64
    order = [4, 1, 5]
    b_act = len(order)
    slot_idx = mx.array(order, dtype=mx.int32)
    q, k, v, g, beta = _make_inputs(
        b_act, t_len, hk=hk, hv=hv, dk=dk, dv=dv, dtype=in_dtype, seed=7, beta_dtype=mx.float32
    )
    bank_f32 = _make_dense_state(b_slots, hv, dv, dk, seed=19)

    cache = RollingDeltaSlotCache(
        b_slots=b_slots,
        conv_depth=3,
        channels=16,
        hv=hv,
        dv=dv,
        dk=dk,
        state_mode=state_mode,
        conv_dtype=mx.bfloat16,
        layer_idx=2,
    )
    if state_mode == "fp32":
        pool_init = bank_f32
        cache.rec_state = mx.array(bank_f32)
        orig_snapshot = (np.asarray(cache.rec_state).copy(),)
        gathered_in: Any = mx.take(pool_init, slot_idx, axis=0)
        pool_kw: dict[str, Any] = {"state_pool": cache.rec_state}
    elif state_mode == "bf16":
        pool_init = bank_f32.astype(mx.bfloat16)
        cache.rec_state = mx.array(pool_init)
        orig_snapshot = (np.asarray(cache.rec_state.view(mx.uint16)).copy(),)
        gathered_in = mx.take(pool_init, slot_idx, axis=0)
        pool_kw = {"state_pool": cache.rec_state}
    elif state_mode == "int8_blk32":
        c0, s0 = quantize_gdn_state_blk32(bank_f32)
        cache.rec_codes, cache.rec_scales = mx.array(c0), mx.array(s0)
        orig_snapshot = (np.asarray(c0).copy(), np.asarray(s0.view(mx.uint16)).copy())
        gathered_in = (mx.take(c0, slot_idx, axis=0), mx.take(s0, slot_idx, axis=0))
        pool_kw = {"codes_pool": cache.rec_codes, "scales_pool": cache.rec_scales}
    else:
        c0, s0, e0 = quantize_gdn_state_ef4(bank_f32)
        cache.rec_codes, cache.rec_scales, cache.rec_ef = mx.array(c0), mx.array(s0), mx.array(e0)
        orig_snapshot = (
            np.asarray(c0).copy(),
            np.asarray(s0.view(mx.uint16)).copy(),
            np.asarray(e0).copy(),
        )
        gathered_in = (
            mx.take(c0, slot_idx, axis=0),
            mx.take(s0, slot_idx, axis=0),
            mx.take(e0, slot_idx, axis=0),
        )
        pool_kw = {"codes_pool": cache.rec_codes, "scales_pool": cache.rec_scales, "ef_pool": cache.rec_ef}

    y_slot, st_slot = gdn_delta_update_slot_indexed(
        q,
        k,
        v,
        g,
        beta,
        slot_idx,
        state_mode=state_mode,
        apple10_nax=True,
        native_any_b=True,
        layer_idx=2,
        **pool_kw,
    )
    y_dense, st_dense = gdn_delta_update(
        q,
        k,
        v,
        g,
        beta,
        gathered_in,
        state_mode=state_mode,
        apple10_nax=True,
        native_any_b=True,
        layer_idx=2,
    )
    assert len(spies.native_calls) == 2
    for call in spies.native_calls:
        assert call["q_dtype"] == in_dtype
        assert call["g_dtype"] == mx.float32
        assert call["beta_dtype"] == in_dtype
        assert call["init_state"].dtype == mx.float32
        assert tuple(int(d) for d in call["init_state"].shape) == (b_act, hv, dv, dk)

    assert y_slot.dtype == in_dtype
    _assert_arrays_close(y_slot, y_dense, atol=0.0)

    if state_mode in ("fp32", "bf16"):
        assert isinstance(st_slot, mx.array) and isinstance(st_dense, mx.array)
        exp_dt = mx.float32 if state_mode == "fp32" else mx.bfloat16
        assert st_slot.dtype == exp_dt
        assert tuple(int(d) for d in st_slot.shape) == (b_act, hv, dv, dk)
        _assert_arrays_close(st_slot, st_dense, atol=0.0)
        # Pool must NOT be mutated in place prior to write_slots
        assert cache.rec_state is not None
        cur_raw = np.asarray(cache.rec_state.view(mx.uint16) if state_mode == "bf16" else cache.rec_state)
        np.testing.assert_array_equal(cur_raw, orig_snapshot[0])
    else:
        exp_len = 2 if state_mode == "int8_blk32" else 3
        assert isinstance(st_slot, tuple) and isinstance(st_dense, tuple)
        assert len(st_slot) == exp_len and len(st_dense) == exp_len
        for a_p, e_p in zip(st_slot, st_dense, strict=True):
            assert int(a_p.shape[0]) == b_act
            _assert_arrays_close(a_p, e_p, atol=0.0)
        pools_pre = (
            (cache.rec_codes, cache.rec_scales)
            if state_mode == "int8_blk32"
            else (cache.rec_codes, cache.rec_scales, cache.rec_ef)
        )
        for p_idx, pool_arr in enumerate(pools_pre):
            assert pool_arr is not None
            cur_p = np.asarray(pool_arr.view(mx.uint16) if pool_arr.dtype == mx.bfloat16 else pool_arr)
            np.testing.assert_array_equal(cur_p, orig_snapshot[p_idx])

    # Exact FP32 numeric parity against pure-MLX fallback when inputs and state are FP32
    if in_dtype == mx.float32 and state_mode == "fp32":
        y_ref, st_ref = gated_delta_update_fallback(q, k, v, g, beta, gathered_in, state_mode="fp32")
        assert isinstance(st_ref, mx.array) and isinstance(st_dense, mx.array)
        _assert_arrays_close(y_dense, y_ref, atol=0.0)
        _assert_arrays_close(st_dense, st_ref, atol=0.0)

    # Caller write_slots scatters active rows [4, 1, 5] and preserves untouched slots [0, 2, 3]
    cache.write_slots(slot_idx, st_slot)
    untouched = [0, 2, 3]
    if state_mode in ("fp32", "bf16"):
        assert cache.rec_state is not None and isinstance(st_slot, mx.array)
        after = np.asarray(cache.rec_state.view(mx.uint16) if state_mode == "bf16" else cache.rec_state)
        np.testing.assert_array_equal(after[untouched], orig_snapshot[0][untouched])
        for row_i, s_id in enumerate(order):
            _assert_arrays_close(cache.rec_state[s_id], st_slot[row_i], atol=0.0)
    else:
        assert isinstance(st_slot, tuple)
        pools = (
            (cache.rec_codes, cache.rec_scales)
            if state_mode == "int8_blk32"
            else (cache.rec_codes, cache.rec_scales, cache.rec_ef)
        )
        for p_idx, (pool_arr, part_out) in enumerate(zip(pools, st_slot, strict=True)):
            assert pool_arr is not None
            after_p = np.asarray(pool_arr.view(mx.uint16) if pool_arr.dtype == mx.bfloat16 else pool_arr)
            np.testing.assert_array_equal(after_p[untouched], orig_snapshot[p_idx][untouched])
            for row_i, s_id in enumerate(order):
                _assert_arrays_close(pool_arr[s_id], part_out[row_i], atol=0.0)


@pytest.mark.parametrize("kind", ("slot", "dense"))
@pytest.mark.parametrize("t_len", (0, 64))
def test_strict_argument_validation(kind: str, t_len: int) -> None:
    q, k, v, g, beta = _make_inputs(2, t_len)

    for bad_bool in (1, 0, "1", "true", 1.0):
        with pytest.raises(TypeError, match="native_any_b"):
            _call_dispatcher(kind, q, k, v, g, beta, native_any_b=bad_bool)
        with pytest.raises(TypeError, match="native_allow_unknown_layer"):
            _call_dispatcher(kind, q, k, v, g, beta, native_allow_unknown_layer=bad_bool)

    for bad_layer in (True, False, np.bool_(False), -1, np.int32(-2), 1.5, "2"):
        with pytest.raises(ValueError, match="layer_idx"):
            _call_dispatcher(kind, q, k, v, g, beta, layer_idx=bad_layer)

    for bad_min_t in (0, -1, True, False, np.bool_(True), 1.5, "64"):
        with pytest.raises(ValueError, match="native_min_t"):
            _call_dispatcher(kind, q, k, v, g, beta, native_min_t=bad_min_t)

    for bad_prot_type in (None, "01", b"01", {0: True}, 0, (i for i in (0, 1))):
        with pytest.raises(TypeError, match="native_protected_layers"):
            _call_dispatcher(kind, q, k, v, g, beta, native_protected_layers=bad_prot_type)

    for bad_prot_val in ((0, True), (0, -1), (0, "1")):
        with pytest.raises(ValueError, match="layer_idx"):
            _call_dispatcher(kind, q, k, v, g, beta, native_protected_layers=bad_prot_val)


def test_resolve_helper_direct_and_host_probe_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    # Direct helper checks numpy integer/bool support and in_dtype guard
    assert resolve_gdn_native_any_b(
        batch_size=2,
        t_len=64,
        exact_order=False,
        has_mask=False,
        is_nax=True,
        on_gpu=True,
        g_ndim=3,
        layer_idx=np.int64(2),
        native_any_b=np.bool_(True),
        hk=2,
        hv=4,
        in_dtype=mx.bfloat16,
    ) is True
    assert resolve_gdn_native_any_b(
        batch_size=2,
        t_len=64,
        exact_order=False,
        has_mask=False,
        is_nax=True,
        on_gpu=True,
        g_ndim=3,
        layer_idx=2,
        native_any_b=True,
        hk=2,
        hv=4,
        in_dtype=mx.int32,
    ) is False
    assert resolve_gdn_native_any_b(
        batch_size=2,
        t_len=64,
        exact_order=False,
        has_mask=False,
        is_nax=True,
        on_gpu=True,
        g_ndim=3,
        beta_ndim=4,
        layer_idx=2,
        native_any_b=True,
    ) is False

    # apple10_nax=None consults _host_is_apple10_nax() only when opted in on GPU
    spies = _install_mock_gpu(monkeypatch, run_real_native=False)
    monkeypatch.setattr(gk, "_host_is_apple10_nax", lambda: True)
    q, k, v, g, beta = _make_inputs(2, 64)
    gdn_delta_update(q, k, v, g, beta, None, apple10_nax=None, native_any_b=True, layer_idx=2)
    assert len(spies.native_calls) == 1
