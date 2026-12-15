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
    GDN_NATIVE_ANY_B_HEAD_DIM,
    GDN_NATIVE_ANY_B_HEAD_PAIRS,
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
                "beta_shape": tuple(int(d) for d in beta.shape),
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
    hk: int = 16,
    hv: int = 32,
    dk: int = 128,
    dv: int = 128,
    dtype: mx.Dtype = mx.bfloat16,
    seed: int = 0,
    g_4d_tail: int | None = None,
    beta_4d_tail: int | None = None,
    beta_dtype: mx.Dtype | None = None,
    zeros: bool = False,
):
    g_shape = (b_sz, t_len, hv) if g_4d_tail is None else (b_sz, t_len, hv, g_4d_tail)
    b_shape = (b_sz, t_len, hv) if beta_4d_tail is None else (b_sz, t_len, hv, beta_4d_tail)
    b_dt = dtype if beta_dtype is None else beta_dtype
    if zeros:
        return (
            mx.zeros((b_sz, t_len, hk, dk), dtype=dtype),
            mx.zeros((b_sz, t_len, hk, dk), dtype=dtype),
            mx.zeros((b_sz, t_len, hv, dv), dtype=dtype),
            mx.ones(g_shape, dtype=mx.float32),  # guard: allow-fp32
            mx.zeros(b_shape, dtype=b_dt),
        )
    rng = np.random.default_rng(seed)
    q = mx.array(rng.normal(0.0, 0.15, (b_sz, t_len, hk, dk)).astype(np.float32), dtype=dtype)
    k = mx.array(rng.normal(0.0, 0.15, (b_sz, t_len, hk, dk)).astype(np.float32), dtype=dtype)
    v = mx.array(rng.normal(0.0, 0.15, (b_sz, t_len, hv, dv)).astype(np.float32), dtype=dtype)
    g = mx.array(rng.uniform(0.8, 0.98, g_shape).astype(np.float32), dtype=mx.float32)  # guard: allow-fp32
    beta = mx.array(rng.uniform(0.05, 0.25, b_shape).astype(np.float32), dtype=b_dt)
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
        slot_ids = mx.arange(b_sz, dtype=mx.int32)
        v_lens = [max(0, t_len - 1)] * b_sz if masked else None
        extra: dict[str, Any] = {}
        n_slots = max(b_sz, 1)
        if state_mode in ("int8_blk32", "int8_ef4"):
            extra["codes_pool"] = mx.zeros((n_slots, hv, dv, dk), dtype=mx.int8)
            extra["scales_pool"] = mx.zeros((n_slots, hv, dv, dk // 32), dtype=mx.bfloat16)
            if state_mode == "int8_ef4":
                extra["ef_pool"] = mx.zeros((n_slots, hv, dv, dk // 4), dtype=mx.uint16)
        else:
            st_dt = mx.bfloat16 if state_mode == "bf16" else mx.float32
            extra["state_pool"] = mx.zeros((n_slots, hv, dv, dk), dtype=st_dt)  # guard: allow-fp32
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
    assert GDN_NATIVE_ANY_B_HEAD_DIM == 128
    assert GDN_NATIVE_ANY_B_HEAD_PAIRS == frozenset(
        {(16, 16), (16, 32), (16, 48), (16, 64), (24, 24), (32, 32)}
    )
    assert GDN_NATIVE_PROTECTED_LAYERS == (0, 1)


@pytest.mark.parametrize("kind", ("slot", "dense"))
def test_default_off_and_env_override_precedence(monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    spies = _install_mock_gpu(monkeypatch, run_real_native=False)
    q, k, v, g, beta = _make_inputs(4, 128, zeros=True)

    # Default OFF even on Apple10 GPU with compiled (16, 32, 128, 128), B=4, T=128, layer_idx=2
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
    q, k, v, g, beta = _make_inputs(2, 64, zeros=True)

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

    # Custom protected set (including 1-d np.ndarray) blocks specified layers; empty tuple permits L0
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
    _call_dispatcher(
        kind,
        q,
        k,
        v,
        g,
        beta,
        apple10_nax=True,
        native_any_b=True,
        layer_idx=1,
        native_protected_layers=np.array([0, 1], dtype=np.int64),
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
        layer_idx=2,
        native_protected_layers=np.array([0, 1], dtype=np.int64),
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
        layer_idx=0,
        native_protected_layers=(),
    )
    assert len(spies.native_calls) == 2


@pytest.mark.parametrize("kind", ("slot", "dense"))
def test_compiled_shapes_head_pairs_and_fs_qwk2_guard(monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    spies = _install_mock_gpu(monkeypatch, run_real_native=False)

    # All 6 compiled MLX 0.32.4 head pairs with dk=dv=128 are eligible
    for hk, hv in sorted(GDN_NATIVE_ANY_B_HEAD_PAIRS):
        spies.native_calls.clear()
        _call_dispatcher(
            kind,
            *_make_inputs(2, 64, hk=hk, hv=hv, dk=128, dv=128, zeros=True),
            apple10_nax=True,
            native_any_b=True,
            layer_idx=2,
        )
        assert len(spies.native_calls) == 1, f"expected {(hk, hv)} to use native"

    # Uncompiled head pairs and non-128 dk/dv (keeping N = B * Hv <= 32 where Metal-incapable) stay off native
    for hk, hv, dk, dv in (
        (8, 16, 128, 128),
        (2, 4, 128, 128),
        (3, 4, 128, 128),
        (16, 16, 0, 128),
        (16, 16, 16, 128),
        (16, 16, 64, 128),
        (16, 16, 128, 0),
        (16, 16, 128, 16),
        (16, 16, 128, 64),
        (16, 32, 64, 128),
        (16, 32, 128, 64),
    ):
        spies.native_calls.clear()
        _call_dispatcher(
            kind,
            *_make_inputs(2, 64, hk=hk, hv=hv, dk=dk, dv=dv, zeros=True),
            apple10_nax=True,
            native_any_b=True,
            layer_idx=2,
        )
        assert len(spies.native_calls) == 0, f"expected {(hk, hv, dk, dv)} to stay off native"

    # fs-qwk2 guard: N = B * Hv = 64 > 32 with Metal-incapable dk (0 or 16) MUST still raise RuntimeError
    for dk, dv in ((16, 16), (16, 128), (0, 0), (0, 128)):
        spies.native_calls.clear()
        with pytest.raises(RuntimeError, match="Apple10 GPU pure-MLX GDN fallback is blocked"):
            _call_dispatcher(
                kind,
                *_make_inputs(2, 64, hk=16, hv=32, dk=dk, dv=dv, zeros=True),
                apple10_nax=True,
                native_any_b=True,
                layer_idx=2,
            )
        assert len(spies.native_calls) == 0


def test_missing_pools_not_suppressed_by_native_any_b(monkeypatch: pytest.MonkeyPatch) -> None:
    spies = _install_mock_gpu(monkeypatch, run_real_native=False)
    b_act, t_len, hk, hv, dk, dv = 2, 64, 16, 32, 128, 128
    q, k, v, g, beta = _make_inputs(b_act, t_len, hk=hk, hv=hv, dk=dk, dv=dv, zeros=True)
    slot_ids = mx.arange(b_act, dtype=mx.int32)
    codes = mx.zeros((b_act, hv, dv, dk), dtype=mx.int8)
    scales = mx.zeros((b_act, hv, dv, dk // 32), dtype=mx.bfloat16)

    for state_mode, pool_kw in (
        ("fp32", {}),
        ("bf16", {}),
        ("int8_blk32", {"codes_pool": codes}),
        ("int8_blk32", {"scales_pool": scales}),
        ("int8_ef4", {"codes_pool": codes, "scales_pool": scales}),
    ):
        with pytest.raises(ValueError, match="required"):
            gdn_delta_update_slot_indexed(
                q,
                k,
                v,
                g,
                beta,
                slot_ids,
                state_mode=state_mode,
                apple10_nax=True,
                native_any_b=True,
                layer_idx=2,
                **pool_kw,
            )
    assert len(spies.native_calls) == 0

    # B=1 native_b1_tgt1 remains unchanged even without state_pool
    q1, k1, v1, g1, b1 = _make_inputs(1, 4, hk=hk, hv=hv, dk=dk, dv=dv, zeros=True)
    gdn_delta_update_slot_indexed(
        q1, k1, v1, g1, b1, mx.array([0], dtype=mx.int32), state_mode="fp32", apple10_nax=True
    )
    assert len(spies.native_calls) == 1


@pytest.mark.parametrize("kind", ("slot", "dense"))
def test_boundaries_and_safety_exclusions(monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    spies = _install_mock_gpu(monkeypatch, run_real_native=False)

    # t_len=63 blocked, t_len=64 allowed
    _call_dispatcher(kind, *_make_inputs(2, 63, zeros=True), apple10_nax=True, native_any_b=True, layer_idx=2)
    assert len(spies.native_calls) == 0
    _call_dispatcher(kind, *_make_inputs(2, 64, zeros=True), apple10_nax=True, native_any_b=True, layer_idx=2)
    assert len(spies.native_calls) == 1

    # Custom native_min_t works for T >= 2, but T == 1 is ALWAYS blocked (Row 218)
    spies.native_calls.clear()
    _call_dispatcher(
        kind, *_make_inputs(2, 1, zeros=True), apple10_nax=True, native_any_b=True, layer_idx=2, native_min_t=1
    )
    _call_dispatcher(
        kind, *_make_inputs(2, 15, zeros=True), apple10_nax=True, native_any_b=True, layer_idx=2, native_min_t=16
    )
    assert len(spies.native_calls) == 0
    _call_dispatcher(
        kind, *_make_inputs(2, 16, zeros=True), apple10_nax=True, native_any_b=True, layer_idx=2, native_min_t=16
    )
    assert len(spies.native_calls) == 1

    # exact_order=True, masked, Apple9, 4D per-channel g, 4D beta (tail-2), float64, use_kernel=False all blocked
    # Use (16, 16, 128, 128) at B=2 (N=32 <= 32) so Metal-incapable checks cleanly reach fallback without fs-qwk2 error.
    q, k, v, g, beta = _make_inputs(2, 64, hk=16, hv=16, zeros=True)
    spies.native_calls.clear()
    spies.fallback_calls.clear()
    _call_dispatcher(kind, q, k, v, g, beta, apple10_nax=True, native_any_b=True, layer_idx=2, exact_order=True)
    _call_dispatcher(kind, q, k, v, g, beta, apple10_nax=True, native_any_b=True, layer_idx=2, masked=True)
    _call_dispatcher(kind, q, k, v, g, beta, apple10_nax=False, native_any_b=True, layer_idx=2)
    _call_dispatcher(
        kind, *_make_inputs(2, 64, hk=16, hv=16, g_4d_tail=32, zeros=True), apple10_nax=True, native_any_b=True, layer_idx=2
    )
    _call_dispatcher(
        kind, *_make_inputs(2, 64, hk=16, hv=16, beta_4d_tail=2, zeros=True), apple10_nax=True, native_any_b=True, layer_idx=2
    )
    _call_dispatcher(
        kind, *_make_inputs(2, 64, hk=16, hv=16, dtype=mx.float64, zeros=True), apple10_nax=True, native_any_b=True, layer_idx=2
    )
    _call_dispatcher(kind, q, k, v, g, beta, apple10_nax=True, native_any_b=True, layer_idx=2, use_kernel=False)
    assert len(spies.native_calls) == 0
    assert len(spies.fallback_calls) == 2

    # Trailing-1 4D g and trailing-1 4D beta squeeze to 3D and ARE eligible
    _call_dispatcher(
        kind, *_make_inputs(2, 64, g_4d_tail=1, beta_4d_tail=1, zeros=True), apple10_nax=True, native_any_b=True, layer_idx=2
    )
    assert len(spies.native_calls) == 1

    # chunkwise_wy="on" takes priority over native_any_b at T=128; at T=64 (< WY min_t=128) native_any_b runs
    spies.native_calls.clear()
    spies.wy_calls.clear()
    _call_dispatcher(
        kind,
        *_make_inputs(2, 128, zeros=True),
        apple10_nax=True,
        native_any_b=True,
        layer_idx=2,
        chunkwise_wy="on",
    )
    assert spies.wy_calls == [(2, 128, "fp32")]
    assert len(spies.native_calls) == 0
    _call_dispatcher(
        kind,
        *_make_inputs(2, 64, zeros=True),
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
    q, k, v, g, beta = _make_inputs(2, 4, hk=16, hv=16, dk=128, dv=128, dtype=mx.float32, zeros=True)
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

    # slot_indexed preserves existing Apple10 native_b1_tgt1 for B=1, T>1 (including T=4, L0, native_any_b=False,
    # and uncompiled shapes like (2, 4, 32, 32) — untouched for B == 1 invariance)
    for t_len, native_flag, layer_idx, shape_kw in (
        (4, None, None, {}),
        (4, False, 0, {"hk": 2, "hv": 4, "dk": 32, "dv": 32}),
        (128, False, 0, {}),
    ):
        spies.native_calls.clear()
        _call_dispatcher(
            "slot",
            *_make_inputs(1, t_len, zeros=True, **shape_kw),
            apple10_nax=True,
            native_any_b=native_flag,
            layer_idx=layer_idx,
        )
        assert len(spies.native_calls) == 1

    # slot_indexed B=1, T=1 and B=1, T=4 exact_order=True stay off
    spies.native_calls.clear()
    _call_dispatcher(
        "slot", *_make_inputs(1, 1, zeros=True), apple10_nax=True, native_any_b=True, layer_idx=2, native_min_t=1
    )
    _call_dispatcher(
        "slot", *_make_inputs(1, 4, zeros=True), apple10_nax=True, exact_order=True, native_any_b=True, layer_idx=2
    )
    assert len(spies.native_calls) == 0

    # gdn_delta_update keeps B=1 unchanged (stays on Metal kernel even with native_any_b=True)
    spies.native_calls.clear()
    spies.metal_calls.clear()
    _call_dispatcher(
        "dense", *_make_inputs(1, 4, zeros=True), apple10_nax=True, native_any_b=True, layer_idx=2, native_min_t=2
    )
    _call_dispatcher("dense", *_make_inputs(1, 128, zeros=True), apple10_nax=True, native_any_b=True, layer_idx=2)
    assert len(spies.native_calls) == 0
    assert len(spies.metal_calls) == 2

    # slot_indexed B=1, T=4 also skips native cleanly when mx.fast.gated_delta_update is absent
    with monkeypatch.context() as mp:
        mp.setattr(gk.mx, "fast", SimpleNamespace())
        spies.metal_calls.clear()
        _call_dispatcher("slot", *_make_inputs(1, 4, zeros=True), apple10_nax=True)
        assert len(spies.metal_calls) == 1


@pytest.mark.parametrize("in_dtype", (mx.bfloat16, mx.float16, mx.float32))
@pytest.mark.parametrize("state_mode", ("fp32", "bf16", "int8_blk32", "int8_ef4"))
def test_state_modes_dtypes_and_scattered_slots(
    monkeypatch: pytest.MonkeyPatch,
    in_dtype: mx.Dtype,
    state_mode: str,
) -> None:
    spies = _install_mock_gpu(monkeypatch, run_real_native=True)
    b_slots, hk, hv, dk, dv, t_len = 6, 16, 16, 128, 128, 4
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
        native_min_t=t_len,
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
        native_min_t=t_len,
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

    if in_dtype == mx.float32 and state_mode == "fp32":
        y_ref, st_ref = gated_delta_update_fallback(q, k, v, g, beta, gathered_in, state_mode="fp32")
        assert isinstance(st_ref, mx.array) and isinstance(st_dense, mx.array)
        _assert_arrays_close(y_dense, y_ref, atol=0.0)
        _assert_arrays_close(st_dense, st_ref, atol=0.0)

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


def test_real_native_state_none_and_nonsquare_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. state=None through gdn_delta_update with compiled GQA shape (16, 32, 128, 128) at T=4
    q, k, v, g, beta = _make_inputs(2, 4, hk=16, hv=32, dk=128, dv=128, dtype=mx.float32, seed=31)
    with monkeypatch.context() as mp:
        spies = _install_mock_gpu(mp, run_real_native=True)
        y_nat, st_nat = gdn_delta_update(
            q,
            k,
            v,
            g,
            beta,
            None,
            state_mode="fp32",
            apple10_nax=True,
            native_any_b=True,
            native_min_t=4,
            layer_idx=2,
        )
        assert len(spies.native_calls) == 1
    y_ref, st_ref = gated_delta_update_fallback(q, k, v, g, beta, None, state_mode="fp32")
    assert isinstance(st_nat, mx.array) and isinstance(st_ref, mx.array)
    _assert_arrays_close(y_nat, y_ref, atol=0.0)
    _assert_arrays_close(st_nat, st_ref, atol=0.0)

    # 2. Direct _run_gdn_native_update FP32 parity on non-square dk != dv (32, 64) and (64, 32)
    for dk, dv in ((32, 64), (64, 32)):
        q_ns, k_ns, v_ns, g_ns, b_ns = _make_inputs(
            2, 6, hk=2, hv=4, dk=dk, dv=dv, dtype=mx.float32, seed=dk
        )
        for st_in in (None, _make_dense_state(2, 4, dv, dk, seed=dv)):
            y_u, st_u = gk._run_gdn_native_update(
                q_ns,
                k_ns,
                v_ns,
                g_ns,
                b_ns,
                st_in,
                b_sz=2,
                hv=4,
                dv=dv,
                dk=dk,
                in_dtype=mx.float32,
                mode="fp32",
            )
            y_r, st_r = gated_delta_update_fallback(q_ns, k_ns, v_ns, g_ns, b_ns, st_in, state_mode="fp32")
            assert isinstance(st_u, mx.array) and isinstance(st_r, mx.array)
            _assert_arrays_close(y_u, y_r, atol=0.0)
            _assert_arrays_close(st_u, st_r, atol=0.0)


def test_slot_ids_rank_and_length_validation() -> None:
    q, k, v, g, beta = _make_inputs(2, 4, zeros=True)
    pool = mx.zeros((4, 32, 128, 128), dtype=mx.float32)  # guard: allow-fp32
    for bad_slots in (
        mx.array([0], dtype=mx.int32),
        mx.array([0, 1, 2], dtype=mx.int32),
        mx.array([[0], [1]], dtype=mx.int32),
        mx.array(0, dtype=mx.int32),
    ):
        with pytest.raises(ValueError, match="slot_ids must have shape"):
            gdn_delta_update_slot_indexed(q, k, v, g, beta, bad_slots, state_pool=pool, state_mode="fp32")

    # b_act == 0: mismatched slot_ids rejected; empty (0,) slot_ids succeeds
    q0, k0, v0, g0, b0 = _make_inputs(0, 4, zeros=True)
    with pytest.raises(ValueError, match="slot_ids must have shape"):
        gdn_delta_update_slot_indexed(
            q0, k0, v0, g0, b0, mx.array([0], dtype=mx.int32), state_pool=pool, state_mode="fp32"
        )
    y0, s0 = gdn_delta_update_slot_indexed(
        q0, k0, v0, g0, b0, mx.zeros((0,), dtype=mx.int32), state_pool=pool, state_mode="fp32"
    )
    assert isinstance(s0, mx.array)
    assert tuple(int(d) for d in y0.shape) == (0, 4, 32, 128)
    assert tuple(int(d) for d in s0.shape) == (0, 32, 128, 128)


@pytest.mark.parametrize("kind", ("slot", "dense"))
@pytest.mark.parametrize("b_sz,t_len", ((0, 64), (2, 0), (2, 4)))
def test_strict_argument_validation(kind: str, b_sz: int, t_len: int) -> None:
    q, k, v, g, beta = _make_inputs(b_sz, t_len, zeros=True)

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

    for bad_prot_type in (
        None,
        "01",
        b"01",
        {0: True},
        0,
        (i for i in (0, 1)),
        np.array(0, dtype=np.int64),
        np.array([[0, 1]], dtype=np.int64),
        mx.array([0, 1], dtype=mx.int32),
    ):
        with pytest.raises(TypeError, match="native_protected_layers"):
            _call_dispatcher(kind, q, k, v, g, beta, native_protected_layers=bad_prot_type)

    for bad_prot_val in (
        (0, True),
        (0, -1),
        (0, "1"),
        np.array([0, -1], dtype=np.int64),
        np.array([True, False], dtype=np.bool_),
    ):
        with pytest.raises(ValueError, match="layer_idx"):
            _call_dispatcher(kind, q, k, v, g, beta, native_protected_layers=bad_prot_val)


def test_resolve_helper_direct_validation_and_host_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    base: dict[str, Any] = {
        "batch_size": 2,
        "t_len": 64,
        "exact_order": False,
        "has_mask": False,
        "is_nax": True,
        "on_gpu": True,
        "g_ndim": 3,
        "hk": 16,
        "hv": 32,
        "dk": 128,
        "dv": 128,
        "layer_idx": np.int64(2),
        "native_any_b": np.bool_(True),
        "in_dtype": mx.bfloat16,
    }
    assert resolve_gdn_native_any_b(**base) is True
    assert resolve_gdn_native_any_b(**{**base, "in_dtype": mx.int32}) is False
    assert resolve_gdn_native_any_b(**{**base, "in_dtype": mx.float64}) is False
    assert resolve_gdn_native_any_b(**{**base, "beta_ndim": 4}) is False
    assert resolve_gdn_native_any_b(**{**base, "dk": 64}) is False
    assert resolve_gdn_native_any_b(**{**base, "dv": 0}) is False
    assert resolve_gdn_native_any_b(**{**base, "hk": 8, "hv": 16}) is False

    # dk/dv/hk/hv are required and strictly validated as non-negative ints (even when native_any_b=False)
    for req in ("hk", "hv", "dk", "dv"):
        missing = {k: val for k, val in base.items() if k != req}
        with pytest.raises(TypeError, match=req):
            resolve_gdn_native_any_b(**missing)
        for bad in (True, False, np.bool_(True), -1, 1.5, "128"):
            with pytest.raises(ValueError, match=req):
                resolve_gdn_native_any_b(**{**base, "native_any_b": False, req: bad})

    # apple10_nax=None consults _host_is_apple10_nax() when opted in on GPU
    spies = _install_mock_gpu(monkeypatch, run_real_native=False)
    monkeypatch.setattr(gk, "_host_is_apple10_nax", lambda: True)
    q, k, v, g, beta = _make_inputs(2, 64, zeros=True)
    gdn_delta_update(q, k, v, g, beta, None, apple10_nax=None, native_any_b=True, layer_idx=2)
    assert len(spies.native_calls) == 1
