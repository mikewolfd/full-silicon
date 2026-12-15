"""Pure-CPU tests for Qwen4 GDN L0+L1 FP32 protection (`fs-bt2u`)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import mlx.core as mx
import pytest

from fast_qwen4.model import (
    DEFAULT_GDN_FP32_PROTECTED_LAYERS,
    DeltaSlotCache,
    Qwen4Cache,
    Qwen4Config,
    Qwen4GatedDeltaNet,
    Qwen4LanguageModel,
    resolve_qwen4_gdn_layer_state_mode,
)
from fast_shared.gdn_kernels import ReplaySsmRingBuffer


@pytest.fixture(autouse=True)
def _cpu_device():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    mx.random.seed(17)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(previous)


def _tiny_gdn_config(layer_types: list[str] | None = None) -> Qwen4Config:
    lt = layer_types or [
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "full_attention",
    ]
    return Qwen4Config(
        hidden_size=32,
        num_hidden_layers=len(lt),
        layer_types=lt,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        ple_layer_ids=[],
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=8,
        indexer_compress_ratio=4,
        hc_count=4,
        hc_lowrank=8,
        vocab_size=64,
    )


def _load_benchmark_outcomes():
    mod_name = "benchmark_outcomes_fs_bt2u"
    cached = sys.modules.get(mod_name)
    if cached is not None:
        return cached
    repo_root = Path(__file__).resolve().parents[3]
    script_path = repo_root / "scripts" / "benchmark_outcomes.py"
    spec = importlib.util.spec_from_file_location(mod_name, script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(mod_name, None)
        raise
    return mod


def _pending_delta_cache(mode: str, *, layer_idx: int) -> DeltaSlotCache:
    cache = DeltaSlotCache(state_mode=mode, replay_window=8, layer_idx=layer_idx)
    assert cache._eff_state_mode is None
    cache.replay_ring = ReplaySsmRingBuffer(window_size=8)
    cache.replay_ring.append(
        mx.ones((1, 2, 1, 32), dtype=mx.bfloat16) * 0.1,
        mx.ones((1, 2, 2, 32), dtype=mx.float32) * 0.1,  # guard: allow-fp32
        g=mx.full((1, 2, 2), 0.9, dtype=mx.float32),  # guard: allow-fp32
    )
    return cache


def test_default_protected_layers_and_helper_modes() -> None:
    assert DEFAULT_GDN_FP32_PROTECTED_LAYERS == (0, 1)
    for mode in ("fp32", "bf16", "int8_blk32", "int8_ef4"):
        assert resolve_qwen4_gdn_layer_state_mode(0, mode) == "fp32"
        assert resolve_qwen4_gdn_layer_state_mode(1, mode) == "fp32"
        assert resolve_qwen4_gdn_layer_state_mode(2, mode) == mode
        assert resolve_qwen4_gdn_layer_state_mode(37, mode) == mode

    # Explicit overrides: legacy L0-only, none, and extended pole-layer set.
    assert resolve_qwen4_gdn_layer_state_mode(0, "int8_ef4", protected_layers=(0,)) == "fp32"
    assert resolve_qwen4_gdn_layer_state_mode(1, "int8_ef4", protected_layers=(0,)) == "int8_ef4"
    assert resolve_qwen4_gdn_layer_state_mode(0, "int8_ef4", protected_layers=()) == "int8_ef4"
    assert resolve_qwen4_gdn_layer_state_mode(1, "int8_blk32", protected_layers=()) == "int8_blk32"
    pole_set = {0, 1, 34, 37, 38}
    assert resolve_qwen4_gdn_layer_state_mode(34, "int8_ef4", protected_layers=pole_set) == "fp32"
    assert resolve_qwen4_gdn_layer_state_mode(35, "int8_ef4", protected_layers=pole_set) == "int8_ef4"
    assert resolve_qwen4_gdn_layer_state_mode(37, "int8_ef4", protected_layers=pole_set) == "fp32"

    # Case-insensitive normalization and fail-closed validation.
    assert resolve_qwen4_gdn_layer_state_mode(2, "INT8_EF4") == "int8_ef4"
    with pytest.raises(ValueError, match="layer_idx"):
        resolve_qwen4_gdn_layer_state_mode(-1, "int8_ef4")
    with pytest.raises(ValueError, match="layer_idx"):
        resolve_qwen4_gdn_layer_state_mode(True, "int8_ef4")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="layer_idx"):
        resolve_qwen4_gdn_layer_state_mode(1, "int8_ef4", protected_layers=(-1,))
    with pytest.raises(ValueError, match="layer_idx"):
        resolve_qwen4_gdn_layer_state_mode(1, "int8_ef4", protected_layers=(False,))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="protected_layers"):
        resolve_qwen4_gdn_layer_state_mode(1, "int8_ef4", protected_layers="01")  # type: ignore[arg-type]


@pytest.mark.parametrize("mode,tuple_len", [("int8_ef4", 3), ("int8_blk32", 2)])
def test_linear_attn_and_cache_factories_protect_l0_and_l1(mode: str, tuple_len: int) -> None:
    cfg = _tiny_gdn_config()
    model = Qwen4LanguageModel(cfg)
    assert model.layers[0].linear_attn.state_mode(mode) == "fp32"
    assert model.layers[1].linear_attn.state_mode(mode) == "fp32"
    assert model.layers[2].linear_attn.state_mode(mode) == mode
    assert model.layers[1].linear_attn.state_mode(mode, protected_layers=(0,)) == mode

    # Default make_cache and make_rolling_cache keep L0 and L1 FP32, L2 quantized.
    c_b1 = model.make_cache(16, gdn_state_mode=mode)
    assert [c_b1.layers[0].state_mode, c_b1.layers[1].state_mode, c_b1.layers[2].state_mode] == [
        "fp32",
        "fp32",
        mode,
    ]
    c_roll = model.make_rolling_cache(16, b_slots=2, gdn_state_mode=mode)
    assert [c_roll.layers[0].state_mode, c_roll.layers[1].state_mode, c_roll.layers[2].state_mode] == [
        "fp32",
        "fp32",
        mode,
    ]

    # Forward pass produces dense FP32 rec_state on L0 & L1, quantized tuple on L2.
    toks = mx.array([[1, 2, 3]], dtype=mx.int32)
    y = model.forward_hidden(toks, c_b1)
    mx.eval(y)  # guard: allow-eval
    assert isinstance(c_b1.layers[0].rec_state, mx.array) and c_b1.layers[0].rec_state.dtype == mx.float32
    assert isinstance(c_b1.layers[1].rec_state, mx.array) and c_b1.layers[1].rec_state.dtype == mx.float32
    assert isinstance(c_b1.layers[2].rec_state, tuple) and len(c_b1.layers[2].rec_state) == tuple_len

    # Explicit gdn_protected_layers=(0,) override stays quantized on L1 across forward!
    c_override = model.make_cache(16, gdn_state_mode=mode, gdn_protected_layers=(0,))
    assert c_override.gdn_protected_layers == (0,)
    assert [
        c_override.layers[0].state_mode,
        c_override.layers[1].state_mode,
        c_override.layers[2].state_mode,
    ] == ["fp32", mode, mode]
    y_ov = model.forward_hidden(toks, c_override)
    mx.eval(y_ov)  # guard: allow-eval
    assert isinstance(c_override.layers[0].rec_state, mx.array)
    assert isinstance(c_override.layers[1].rec_state, tuple) and len(c_override.layers[1].rec_state) == tuple_len

    c_roll_ext = model.make_rolling_cache(16, b_slots=2, gdn_state_mode=mode, gdn_protected_layers=(0, 1, 2))
    assert [
        c_roll_ext.layers[0].state_mode,
        c_roll_ext.layers[1].state_mode,
        c_roll_ext.layers[2].state_mode,
    ] == ["fp32", "fp32", "fp32"]

    # Layer-level init override is honored by state_mode and forward.
    gdn1_unprot = Qwen4GatedDeltaNet(cfg, layer_idx=1, protected_layers=(0,))
    assert gdn1_unprot.state_mode(mode) == mode
    raw_c = DeltaSlotCache(mode, layer_idx=1)
    x = mx.ones((1, 2, cfg.hidden_size), dtype=mx.bfloat16) * 0.1
    out = gdn1_unprot(x, raw_c)
    mx.eval(out)  # guard: allow-eval
    assert isinstance(raw_c.rec_state, tuple) and len(raw_c.rec_state) == tuple_len

    # Eager validation on invalid override even when model has no linear layers.
    qsa_only = Qwen4LanguageModel(_tiny_gdn_config(["full_attention"]))
    with pytest.raises(ValueError, match="layer_idx"):
        qsa_only.make_cache(8, gdn_state_mode=mode, gdn_protected_layers=(-2,))


@pytest.mark.parametrize("mode,tuple_len", [("int8_ef4", 3), ("int8_blk32", 2)])
def test_flush_replay_rings_protects_l0_and_l1_without_eff_state_mode(mode: str, tuple_len: int) -> None:
    c0 = _pending_delta_cache(mode, layer_idx=0)
    c1 = _pending_delta_cache(mode, layer_idx=1)
    c2 = _pending_delta_cache(mode, layer_idx=2)
    cache = Qwen4Cache(layers=[c0, c1, c2], ple_states={})
    cache.flush_replay_rings()
    mx.eval(c0._raw_rec_base(), c1._raw_rec_base(), *c2._raw_rec_base())  # guard: allow-eval
    assert isinstance(c0._raw_rec_base(), mx.array) and c0._raw_rec_base().dtype == mx.float32
    assert isinstance(c1._raw_rec_base(), mx.array) and c1._raw_rec_base().dtype == mx.float32
    assert isinstance(c2._raw_rec_base(), tuple) and len(c2._raw_rec_base()) == tuple_len

    # Explicit protected_layers=(0,) override on cache flushes L1 quantized.
    d0 = _pending_delta_cache(mode, layer_idx=0)
    d1 = _pending_delta_cache(mode, layer_idx=1)
    cache_ov = Qwen4Cache(layers=[d0, d1], ple_states={}, gdn_protected_layers=(0,))
    cache_ov.flush_replay_rings()
    assert isinstance(d0._raw_rec_base(), mx.array) and d0._raw_rec_base().dtype == mx.float32
    assert isinstance(d1._raw_rec_base(), tuple) and len(d1._raw_rec_base()) == tuple_len

    # Call-site protected_layers override takes precedence over cache default.
    e0 = _pending_delta_cache(mode, layer_idx=0)
    e1 = _pending_delta_cache(mode, layer_idx=1)
    e2 = _pending_delta_cache(mode, layer_idx=2)
    cache_call = Qwen4Cache(layers=[e0, e1, e2], ple_states={})
    cache_call.flush_replay_rings(protected_layers=(0, 1, 2))
    assert isinstance(e2._raw_rec_base(), mx.array) and e2._raw_rec_base().dtype == mx.float32


@pytest.mark.parametrize("mode", ["int8_ef4", "int8_blk32"])
def test_benchmark_outcomes_effective_gdn_modes_by_layer(mode: str) -> None:
    out = _load_benchmark_outcomes()
    model = Qwen4LanguageModel(_tiny_gdn_config())
    telem = out._qwen4_layer_telemetry(model, mode)
    assert telem["effective_gdn_modes_by_layer"] == {
        "0": "fp32",
        "1": "fp32",
        "2": mode,
    }
