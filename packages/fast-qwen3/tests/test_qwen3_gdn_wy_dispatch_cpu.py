"""Pure-CPU dispatch, guard, and parity tests for Chunkwise WY GDN in fast-qwen3/model.py."""
from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

import fast_qwen3.model as q3_model
import fast_shared.gdn_kernels as gk
from fast_qwen3.model import (
    _GDN_CHUNKWISE_WY,
    _GDN_FORCE_NATIVE,
    GatedDeltaLayer,
    Qwen3Config,
    _run_gdn_recurrence,
    chunkwise_wy_gdn,
    exact_gdn_order,
)
from fast_shared.gdn_kernels import (
    dequantize_gdn_state,
    gated_delta_update_fallback,
    gdn_chunkwise_wy_prefill,
    quantize_gdn_state_blk32,
)


def test_qwen3_run_gdn_recurrence_chunkwise_wy_dispatch_and_guards_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify fast-qwen3 _run_gdn_recurrence routes cleanly to WY, GdnDecodeShared, or mx.fast."""
    monkeypatch.delenv("FAST_QWEN3_USE_GDN_METAL", raising=False)
    monkeypatch.delenv("FAST_SILICON_GDN_CHUNKWISE_WY", raising=False)
    monkeypatch.delenv("FAST_SILICON_GDN_WY", raising=False)
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(mx, "default_device", lambda: SimpleNamespace(type=mx.DeviceType.gpu))

    wy_calls: list[tuple[int, int, str]] = []
    delta_calls: list[tuple[int, str, bool, object]] = []
    native_calls: list[int] = []

    def _dummy_out(q, v, state_mode: str):
        b_s, t_l = int(q.shape[0]), int(q.shape[1])
        hv, dv, dk = int(v.shape[2]), int(v.shape[3]), int(q.shape[3])
        y = mx.zeros((b_s, t_l, hv, dv), dtype=q.dtype)
        if state_mode == "int8_blk32":
            return y, (
                mx.zeros((b_s, hv, dv, dk), dtype=mx.int8),
                mx.zeros((b_s, hv, dv, dk // 32), dtype=mx.bfloat16),
                mx.zeros((b_s, hv, dv, dk // 4), dtype=mx.uint16),
            )
        st_dt = mx.bfloat16 if state_mode == "bf16" else mx.float32
        return y, mx.zeros((b_s, hv, dv, dk), dtype=st_dt)

    def _spy_wy(q, k, v, g, beta, state=None, *, state_mode="fp32", use_kernel=True):
        wy_calls.append((int(q.shape[0]), int(q.shape[1]), str(state_mode)))
        return _dummy_out(q, v, str(state_mode))

    def _spy_delta(q, k, v, g, beta, state=None, mask=None, **kw):
        delta_calls.append((int(q.shape[1]), str(kw.get("state_mode")), bool(kw.get("exact_order", False)), kw.get("chunkwise_wy")))
        return _dummy_out(q, v, str(kw.get("state_mode", "fp32")))

    def _spy_native(q, k, v, g, beta, prev_dense=None):
        native_calls.append(int(q.shape[1]))
        b_s, t_l = int(q.shape[0]), int(q.shape[1])
        hv, dv, dk = int(v.shape[2]), int(v.shape[3]), int(q.shape[3])
        return mx.zeros((b_s, t_l, hv, dv), dtype=q.dtype), mx.zeros((b_s, hv, dv, dk), dtype=mx.float32)

    monkeypatch.setattr(q3_model, "gdn_chunkwise_wy_prefill", _spy_wy)
    monkeypatch.setattr(q3_model, "gdn_delta_update", _spy_delta)
    monkeypatch.setattr(mx.fast, "gated_delta_update", _spy_native)

    q = mx.zeros((2, 128, 2, 128), dtype=mx.bfloat16)
    k = mx.zeros((2, 128, 2, 128), dtype=mx.bfloat16)
    v = mx.zeros((2, 128, 4, 128), dtype=mx.bfloat16)
    g = mx.ones((2, 128, 4), dtype=mx.float32)  # guard: allow-fp32
    beta = mx.zeros((2, 128, 4), dtype=mx.bfloat16)

    # 1. Default auto stays fail-closed: fp32 -> mx.fast, int8_blk32 -> gdn_delta_update(chunkwise_wy="off")
    _run_gdn_recurrence(q, k, v, g, beta, None, state_mode="fp32")
    assert wy_calls == [] and native_calls == [128]
    _run_gdn_recurrence(q, k, v, g, beta, None, state_mode="int8_blk32")
    assert wy_calls == [] and delta_calls == [(128, "int8_blk32", False, "off")]

    # 2. Explicit chunkwise_wy="on" and chunkwise_wy_gdn("on") unlock BOTH fp32 and int8_blk32,
    #    and explicit chunkwise_wy kwarg overrides active chunkwise_wy_gdn(...) context in both directions.
    _run_gdn_recurrence(q, k, v, g, beta, None, state_mode="fp32", chunkwise_wy="on")
    with chunkwise_wy_gdn("on"):
        _run_gdn_recurrence(q, k, v, g, beta, None, state_mode="int8_blk32")
        _run_gdn_recurrence(q, k, v, g, beta, None, state_mode="fp32", chunkwise_wy="off")
    with chunkwise_wy_gdn("off"):
        _run_gdn_recurrence(q, k, v, g, beta, None, state_mode="fp32", chunkwise_wy="on")
    assert wy_calls == [(2, 128, "fp32"), (2, 128, "int8_blk32"), (2, 128, "fp32")]
    assert native_calls == [128, 128]

    # 3. FAST_SILICON_GDN_WY=1 unlocks auto, while FAST_QWEN3_USE_GDN_METAL=0 UNCONDITIONALLY blocks
    #    ALL WY modes ("auto", "AUTO", "on", True, context) so autograd/VJP callers stay native.
    wy_calls.clear()
    monkeypatch.setenv("FAST_SILICON_GDN_WY", "1")
    _run_gdn_recurrence(q, k, v, g, beta, None, state_mode="fp32")
    assert wy_calls == [(2, 128, "fp32")]

    monkeypatch.setenv("FAST_QWEN3_USE_GDN_METAL", "0")
    for mode_arg in ("auto", " AUTO ", "on", True):
        _run_gdn_recurrence(q, k, v, g, beta, None, state_mode="fp32", chunkwise_wy=mode_arg)
    with chunkwise_wy_gdn("on"):
        _run_gdn_recurrence(q, k, v, g, beta, None, state_mode="fp32")
    assert len(wy_calls) == 1  # every mode blocked unconditionally by FAST_QWEN3_USE_GDN_METAL=0
    monkeypatch.delenv("FAST_QWEN3_USE_GDN_METAL", raising=False)
    monkeypatch.delenv("FAST_SILICON_GDN_WY", raising=False)

    # 4. Future calibration via gdn_chunkwise_wy_should_auto unlocks auto uniformly
    monkeypatch.setattr(gk, "gdn_chunkwise_wy_should_auto", lambda **kw: True)
    wy_calls.clear()
    _run_gdn_recurrence(q, k, v, g, beta, None, state_mode="fp32")
    assert wy_calls == [(2, 128, "fp32")]
    monkeypatch.setattr(gk, "gdn_chunkwise_wy_should_auto", lambda **kw: False)

    # 5. Hard safety guards: exact_order=True, _GDN_FORCE_NATIVE=True, and T < 128 NEVER route to WY
    wy_calls.clear()
    with exact_gdn_order(True):
        _run_gdn_recurrence(q, k, v, g, beta, None, state_mode="fp32", chunkwise_wy="on")
    assert wy_calls == []

    tok = _GDN_FORCE_NATIVE.set(True)
    try:
        _run_gdn_recurrence(q, k, v, g, beta, None, state_mode="fp32", chunkwise_wy="on")
    finally:
        _GDN_FORCE_NATIVE.reset(tok)
    assert wy_calls == []

    _run_gdn_recurrence(q[:, :64], k[:, :64], v[:, :64], g[:, :64], beta[:, :64], None, state_mode="fp32", chunkwise_wy="on")
    assert wy_calls == []

    with pytest.raises(ValueError, match="chunkwise_wy"):
        with chunkwise_wy_gdn("bogus"):
            pass

    # Fail-fast validation on invalid chunkwise_wy even under exact_order=True, T=0, or CPU
    with pytest.raises(ValueError, match="chunkwise_wy"):
        _run_gdn_recurrence(q, k, v, g, beta, None, state_mode="fp32", exact_order=True, chunkwise_wy="bogus")
    with pytest.raises(ValueError, match="chunkwise_wy"):
        _run_gdn_recurrence(q[:, :0], k[:, :0], v[:, :0], g[:, :0], beta[:, :0], None, state_mode="fp32", chunkwise_wy="bogus")

    # Nested scopes & exception-safe ContextVar restoration
    assert _GDN_CHUNKWISE_WY.get() is None
    with chunkwise_wy_gdn(" ON "):
        assert _GDN_CHUNKWISE_WY.get() == "on"
        with chunkwise_wy_gdn(" OFF "):
            assert _GDN_CHUNKWISE_WY.get() == "off"
        assert _GDN_CHUNKWISE_WY.get() == "on"
        with pytest.raises(RuntimeError, match="boom"):
            with chunkwise_wy_gdn(" AUTO "):
                assert _GDN_CHUNKWISE_WY.get() == "auto"
                raise RuntimeError("boom")
        assert _GDN_CHUNKWISE_WY.get() == "on"
    assert _GDN_CHUNKWISE_WY.get() is None

    # 6. FastQwen3Model.set_gdn_chunkwise_wy normalizes strings, propagates across linear layers, validates eagerly
    fake_lin_a = SimpleNamespace(gdn_chunkwise_wy="auto")
    fake_lin_b = SimpleNamespace(gdn_chunkwise_wy="auto")
    fake_model = SimpleNamespace(
        _gdn_chunkwise_wy="auto",
        layers=[
            SimpleNamespace(is_linear=True, linear_attn=fake_lin_a),
            SimpleNamespace(is_linear=False),
            SimpleNamespace(is_linear=True, linear_attn=fake_lin_b),
        ],
    )
    q3_model.FastQwen3Model.set_gdn_chunkwise_wy(fake_model, " ON ")
    assert fake_model._gdn_chunkwise_wy == "on"
    assert fake_lin_a.gdn_chunkwise_wy == "on" and fake_lin_b.gdn_chunkwise_wy == "on"
    q3_model.FastQwen3Model.set_gdn_chunkwise_wy(fake_model, " AUTO ")
    assert fake_model._gdn_chunkwise_wy == "auto"
    assert fake_lin_a.gdn_chunkwise_wy == "auto" and fake_lin_b.gdn_chunkwise_wy == "auto"
    with pytest.raises(ValueError, match="chunkwise_wy"):
        q3_model.FastQwen3Model.set_gdn_chunkwise_wy(fake_model, "bogus")


def test_qwen3_gated_delta_layer_context_precedence_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Active chunkwise_wy_gdn(...) context overrides persistent layer.gdn_chunkwise_wy inside GatedDeltaLayer.__call__."""
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        cfg = Qwen3Config(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=16,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=32,
            linear_value_head_dim=32,
            linear_conv_kernel_dim=4,
            vocab_size=32,
            layer_types=("linear_attention",),
        )
        key_dim = 2 * 32
        val_dim = 4 * 32
        conv_dim = 2 * key_dim + val_dim
        px = "model.layers.0.linear_attn"
        weights = {
            f"{px}.in_proj_qkv.weight": mx.zeros((conv_dim, 32), dtype=mx.bfloat16),
            f"{px}.in_proj_z.weight": mx.zeros((val_dim, 32), dtype=mx.bfloat16),
            f"{px}.in_proj_b.weight": mx.zeros((4, 32), dtype=mx.bfloat16),
            f"{px}.in_proj_a.weight": mx.zeros((4, 32), dtype=mx.bfloat16),
            f"{px}.out_proj.weight": mx.zeros((32, val_dim), dtype=mx.bfloat16),
            f"{px}.conv1d.weight": mx.zeros((conv_dim, 4, 1), dtype=mx.bfloat16),
            f"{px}.dt_bias": mx.zeros((4,), dtype=mx.float32),  # guard: allow-fp32
            f"{px}.A_log": mx.zeros((4,), dtype=mx.float32),  # guard: allow-fp32
            f"{px}.norm.weight": mx.ones((32,), dtype=mx.bfloat16),
        }
        layer = GatedDeltaLayer(0, cfg, weights, enable_fusion=False)
        seen_wy: list[object] = []

        def _spy_rec(q, k, v, g, beta, prev_rec, *, state_mode, exact_order=None, chunkwise_wy=None):
            seen_wy.append(chunkwise_wy)
            return mx.zeros_like(v), mx.zeros((int(q.shape[0]), 4, 32, 32), dtype=mx.float32)  # guard: allow-fp32

        monkeypatch.setattr(q3_model, "_run_gdn_recurrence", _spy_rec)
        x = mx.zeros((1, 8, 32), dtype=mx.bfloat16)

        layer.gdn_chunkwise_wy = "on"
        layer(x)  # persistent "on" when no context
        with chunkwise_wy_gdn("off"):
            layer(x)  # context "off" overrides persistent "on"
        with chunkwise_wy_gdn("auto"):
            layer(x)  # context "auto" overrides persistent "on"
        layer.gdn_chunkwise_wy = "off"
        with chunkwise_wy_gdn("on"):
            layer(x)  # context "on" overrides persistent "off"
        layer(x)  # persistent "off" resumes after context exit

        # Defensive fallback when layer is constructed via __new__ without gdn_chunkwise_wy attribute
        delattr(layer, "gdn_chunkwise_wy")
        layer(x)
        with chunkwise_wy_gdn("on"):
            layer(x)

        assert seen_wy == ["on", "off", "auto", "on", "off", "auto", "on"]
    finally:
        mx.set_default_device(prev)
