"""Pure-CPU regression tests for `fs-f0u3` Part B1 (`fast-qwen3` `keep_from_col` guards).

Verifies:
1. `FastQwen3Model.forward_hidden`, `FastQwen3Model.__call__`, and
   `FastQwen3Model.forward_hidden_stateless_rk3` reject boolean (`True`, `False`,
   `np.bool_(True)`, `np.bool_(False)`), non-integer (`float`, `str`, `None`), negative,
   and `>= seq_len` `keep_from_col` values with `ValueError`.
2. Invalid `keep_from_col` fails fast at the top of `forward_hidden` / `__call__` BEFORE
   invoking ANY transformer layer or mutating `cache` (both `DeltaSlotCache` and
   `GrowingKVCache`), for both `input_ids` and `inputs_embeds`.
3. Valid Python `int` and `np.integer` (`np.int64`, `np.int32`) `keep_from_col` values
   succeed identically with 0.0 ULP parity across `forward_hidden`, `__call__`, and
   `forward_hidden_stateless_rk3`.
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from fast_qwen3 import FastQwen3Model, Qwen3Config
from fast_qwen3.model import DeltaSlotCache, GrowingKVCache


@pytest.fixture(autouse=True)
def _pin_mlx_cpu():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _make_hybrid_cfg() -> Qwen3Config:
    return Qwen3Config(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        tie_word_embeddings=True,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        layer_types=["linear_attention", "full_attention"],
    )


def _make_synthetic_weights(cfg: Qwen3Config, *, seed: int = 41) -> dict[str, mx.array]:
    mx.random.seed(seed)
    h = cfg.hidden_size
    v = cfg.vocab_size
    inter = cfg.intermediate_size
    q_dim = cfg.num_attention_heads * cfg.head_dim
    kv_dim = cfg.num_key_value_heads * cfg.head_dim
    k_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim
    v_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim
    conv_dim = 2 * k_dim + v_dim

    def r_w(out_d: int, in_d: int) -> mx.array:
        return (mx.random.normal((out_d, in_d)) * 0.04).astype(mx.bfloat16)

    def r_n(dim: int) -> mx.array:
        return (mx.ones((dim,), dtype=mx.float32) + mx.random.normal((dim,)) * 0.02).astype(mx.bfloat16)  # guard: allow-fp32

    w: dict[str, mx.array] = {
        "model.embed_tokens.weight": r_w(v, h),
        "model.norm.weight": r_n(h),
    }
    for i in range(cfg.num_hidden_layers):
        px = f"model.layers.{i}"
        w[f"{px}.input_layernorm.weight"] = r_n(h)
        w[f"{px}.post_attention_layernorm.weight"] = r_n(h)
        if cfg.layer_types[i] == "linear_attention":
            gpx = f"{px}.linear_attn"
            w[f"{gpx}.in_proj_qkv.weight"] = r_w(conv_dim, h)
            w[f"{gpx}.in_proj_z.weight"] = r_w(v_dim, h)
            w[f"{gpx}.in_proj_b.weight"] = r_w(cfg.linear_num_value_heads, h)
            w[f"{gpx}.in_proj_a.weight"] = r_w(cfg.linear_num_value_heads, h)
            w[f"{gpx}.out_proj.weight"] = r_w(h, v_dim)
            w[f"{gpx}.conv1d.weight"] = (mx.random.normal((conv_dim, 1, cfg.linear_conv_kernel_dim)) * 0.05).astype(
                mx.bfloat16
            )
            w[f"{gpx}.dt_bias"] = mx.ones((cfg.linear_num_value_heads,), dtype=mx.bfloat16) * 0.5
            w[f"{gpx}.A_log"] = mx.zeros((cfg.linear_num_value_heads,), dtype=mx.bfloat16)
            w[f"{gpx}.norm.weight"] = mx.ones((cfg.linear_value_head_dim,), dtype=mx.bfloat16)
        else:
            apx = f"{px}.self_attn"
            w[f"{apx}.q_proj.weight"] = r_w(2 * q_dim, h)
            w[f"{apx}.k_proj.weight"] = r_w(kv_dim, h)
            w[f"{apx}.v_proj.weight"] = r_w(kv_dim, h)
            w[f"{apx}.o_proj.weight"] = r_w(h, q_dim)
            w[f"{apx}.q_norm.weight"] = r_n(cfg.head_dim)
            w[f"{apx}.k_norm.weight"] = r_n(cfg.head_dim)
        mpx = f"{px}.mlp"
        w[f"{mpx}.gate_proj.weight"] = r_w(inter, h)
        w[f"{mpx}.up_proj.weight"] = r_w(inter, h)
        w[f"{mpx}.down_proj.weight"] = r_w(h, inter)
    return w


def _build_tiny_qwen3_model(seed: int = 41) -> FastQwen3Model:
    cfg = _make_hybrid_cfg()
    w = _make_synthetic_weights(cfg, seed=seed)
    return FastQwen3Model(cfg, w, quantize_bf16_bits=None)


def _snapshot_qwen3_cache(cache: list[DeltaSlotCache | GrowingKVCache]) -> list[dict[str, Any]]:
    snap: list[dict[str, Any]] = []
    for c in cache:
        if isinstance(c, DeltaSlotCache):
            rec = c.rec_state
            snap.append(
                {
                    "kind": "delta",
                    "conv_state": None if c.conv_state is None else np.asarray(c.conv_state.astype(mx.float32)).copy(),  # guard: allow-fp32
                    "rec_state": None
                    if rec is None
                    else (
                        np.asarray(rec.astype(mx.float32)).copy()  # guard: allow-fp32
                        if isinstance(rec, mx.array)
                        else tuple(np.asarray(x.astype(mx.float32)).copy() for x in rec)  # guard: allow-fp32
                    ),
                }
            )
        else:
            snap.append(
                {
                    "kind": "kv",
                    "offset": int(c.offset),
                    "keys": None if c.keys is None else np.asarray(c.keys.astype(mx.float32)).copy(),  # guard: allow-fp32
                    "values": None if c.values is None else np.asarray(c.values.astype(mx.float32)).copy(),  # guard: allow-fp32
                }
            )
    return snap


def _assert_qwen3_cache_unchanged(
    cache: list[DeltaSlotCache | GrowingKVCache],
    snap: list[dict[str, Any]],
) -> None:
    for idx, (c, s) in enumerate(zip(cache, snap)):
        if s["kind"] == "delta":
            assert isinstance(c, DeltaSlotCache)
            if s["conv_state"] is None:
                assert c.conv_state is None
            else:
                assert c.conv_state is not None
                assert np.array_equal(np.asarray(c.conv_state.astype(mx.float32)), s["conv_state"])  # guard: allow-fp32
            rec = c.rec_state
            if s["rec_state"] is None:
                assert rec is None
            elif isinstance(rec, mx.array):
                assert np.array_equal(np.asarray(rec.astype(mx.float32)), s["rec_state"])  # guard: allow-fp32
            else:
                assert rec is not None and len(rec) == len(s["rec_state"])
                for cur, exp in zip(rec, s["rec_state"]):
                    assert np.array_equal(np.asarray(cur.astype(mx.float32)), exp)  # guard: allow-fp32
        else:
            assert isinstance(c, GrowingKVCache)
            assert int(c.offset) == s["offset"], f"layer {idx} cache offset mutated from {s['offset']} to {c.offset}"
            if s["keys"] is None:
                assert c.keys is None
            else:
                assert c.keys is not None
                assert np.array_equal(np.asarray(c.keys.astype(mx.float32)), s["keys"])  # guard: allow-fp32
            if s["values"] is None:
                assert c.values is None
            else:
                assert c.values is not None
                assert np.array_equal(np.asarray(c.values.astype(mx.float32)), s["values"])  # guard: allow-fp32


class TestQwen3KeepFromColValidation:
    @pytest.mark.parametrize(
        "bad_keep_from_col",
        [True, False, np.bool_(True), np.bool_(False), 1.5, 0.0, "1", None, -1, 4],
    )
    @pytest.mark.parametrize("use_embeds", [False, True])
    def test_forward_hidden_and_call_reject_invalid_keep_from_col_before_mutating_cache(
        self,
        bad_keep_from_col: Any,
        use_embeds: bool,
    ) -> None:
        """`forward_hidden` and `__call__` fail fast on invalid `keep_from_col` with 0 layer calls and 0 cache mutation."""
        model = _build_tiny_qwen3_model(seed=51)
        cache = model.make_cache(kv_step=32)

        # Warm the cache with 2 prefix tokens so both DeltaSlotCache and GrowingKVCache hold non-trivial live state.
        h_warm = model.forward_hidden(mx.array([[3, 7]], dtype=mx.int32), cache)
        mx.eval(h_warm)
        snap_before = _snapshot_qwen3_cache(cache)

        seq = mx.array([[11, 13, 17, 19]], dtype=mx.int32)
        embeds = model.embed_tokens(seq)
        mx.eval(embeds)

        layer_calls: list[int] = []
        orig_layers = list(model.layers)

        class _FailIfCalledLayer:
            def __init__(self, idx: int) -> None:
                self.idx = idx

            def __call__(self, *args: Any, **kwargs: Any) -> Any:
                layer_calls.append(self.idx)
                raise AssertionError(f"Layer {self.idx} must NOT execute when keep_from_col={bad_keep_from_col!r}")

        model.layers = [_FailIfCalledLayer(i) for i in range(len(orig_layers))]  # type: ignore[assignment]
        try:
            call_kwargs: dict[str, Any] = {"keep_from_col": bad_keep_from_col}
            if use_embeds:
                call_kwargs["inputs_embeds"] = embeds
                inp_arg = None
            else:
                inp_arg = seq

            with pytest.raises(ValueError, match="keep_from_col"):
                model.forward_hidden(inp_arg, cache, **call_kwargs)
            assert layer_calls == []
            _assert_qwen3_cache_unchanged(cache, snap_before)

            with pytest.raises(ValueError, match="keep_from_col"):
                model(inp_arg, cache, **call_kwargs)
            assert layer_calls == []
            _assert_qwen3_cache_unchanged(cache, snap_before)
        finally:
            model.layers = orig_layers

    @pytest.mark.parametrize(
        "kind,shape,expected_msg",
        [
            ("embeds", (), "Expected 3D inputs_embeds"),
            ("embeds", (64,), "Expected 3D inputs_embeds"),
            ("embeds", (4, 64), "Expected 3D inputs_embeds"),
            ("ids", (), "Expected 2D input_ids"),
            ("ids", (4,), "Expected 2D input_ids"),
            ("ids", (1, 4, 1), "Expected 2D input_ids"),
        ],
    )
    def test_forward_hidden_and_call_reject_non_canonical_rank_with_keep_from_col_gt_0(
        self,
        kind: str,
        shape: tuple[int, ...],
        expected_msg: str,
    ) -> None:
        """0D/1D/2D `inputs_embeds` and 0D/1D/3D `input_ids` with `keep_from_col > 0` raise `ValueError`, not `IndexError`."""
        model = _build_tiny_qwen3_model(seed=53)
        cache = model.make_cache(kv_step=32)
        h_warm = model.forward_hidden(mx.array([[3, 7]], dtype=mx.int32), cache)
        mx.eval(h_warm)
        snap_before = _snapshot_qwen3_cache(cache)

        layer_calls: list[int] = []
        embed_calls: list[tuple[int, ...]] = []
        orig_layers = list(model.layers)
        orig_embed = model.embed_tokens

        class _FailIfCalledLayer:
            def __init__(self, idx: int) -> None:
                self.idx = idx

            def __call__(self, *args: Any, **kwargs: Any) -> Any:
                layer_calls.append(self.idx)
                raise AssertionError(f"Layer {self.idx} must NOT execute on invalid rank shape={shape}")

        def _fail_embed(x: mx.array) -> mx.array:
            embed_calls.append(tuple(int(d) for d in x.shape))
            raise AssertionError(f"embed_tokens must NOT execute on invalid input_ids rank shape={shape}")

        model.layers = [_FailIfCalledLayer(i) for i in range(len(orig_layers))]  # type: ignore[assignment]
        if kind == "ids":
            model.embed_tokens = _fail_embed  # type: ignore[assignment]
        try:
            if kind == "embeds":
                bad_arr = mx.zeros(shape, dtype=mx.bfloat16)
                with pytest.raises(ValueError, match=expected_msg):
                    model.forward_hidden(None, cache, inputs_embeds=bad_arr, keep_from_col=1)
                assert layer_calls == []
                _assert_qwen3_cache_unchanged(cache, snap_before)

                with pytest.raises(ValueError, match=expected_msg):
                    model(None, cache, inputs_embeds=bad_arr, keep_from_col=1)
                assert layer_calls == []
                _assert_qwen3_cache_unchanged(cache, snap_before)
            else:
                bad_arr = mx.zeros(shape, dtype=mx.int32)
                with pytest.raises(ValueError, match=expected_msg):
                    model.forward_hidden(bad_arr, cache, keep_from_col=1)
                assert embed_calls == []
                assert layer_calls == []
                _assert_qwen3_cache_unchanged(cache, snap_before)

                with pytest.raises(ValueError, match=expected_msg):
                    model(bad_arr, cache, keep_from_col=1)
                assert embed_calls == []
                assert layer_calls == []
                _assert_qwen3_cache_unchanged(cache, snap_before)
        finally:
            model.layers = orig_layers
            model.embed_tokens = orig_embed

    @pytest.mark.parametrize("use_embeds", [False, True])
    def test_forward_hidden_seq_len_zero_keep_from_col_behavior(self, use_embeds: bool) -> None:
        """`seq_len == 0`: `keep_from_col=1`/`False`/`True` raise `ValueError` with 0 layer calls; `0` preserves pre-patch path."""
        model = _build_tiny_qwen3_model(seed=57)
        cache = model.make_cache(kv_step=32)
        h_warm = model.forward_hidden(mx.array([[3, 7]], dtype=mx.int32), cache)
        mx.eval(h_warm)
        snap_before = _snapshot_qwen3_cache(cache)

        empty_ids = mx.zeros((1, 0), dtype=mx.int32)
        empty_embeds = mx.zeros((1, 0, model.cfg.hidden_size), dtype=mx.bfloat16)
        inp_arg = None if use_embeds else empty_ids
        extra_kw: dict[str, Any] = {"inputs_embeds": empty_embeds} if use_embeds else {}

        layer_calls: list[int] = []
        orig_layers = list(model.layers)

        class _PassthroughSpyLayer:
            def __init__(self, idx: int) -> None:
                self.idx = idx

            def __call__(self, h: mx.array, *_args: Any, **_kwargs: Any) -> mx.array:
                layer_calls.append(self.idx)
                return h

        model.layers = [_PassthroughSpyLayer(i) for i in range(len(orig_layers))]  # type: ignore[assignment]
        try:
            for bad_kfc in (1, False, True):
                with pytest.raises(ValueError, match="keep_from_col"):
                    model.forward_hidden(inp_arg, cache, keep_from_col=bad_kfc, **extra_kw)
                assert layer_calls == []
                _assert_qwen3_cache_unchanged(cache, snap_before)

            # `keep_from_col=0` preserves pre-patch behavior (not rejected by `keep_from_col` guard).
            out_empty = model.forward_hidden(inp_arg, cache, keep_from_col=0, **extra_kw)
            mx.eval(out_empty)
            assert layer_calls == list(range(len(orig_layers)))
            assert tuple(int(d) for d in out_empty.shape) == (1, 0, model.cfg.hidden_size)
        finally:
            model.layers = orig_layers

    @pytest.mark.parametrize(
        "bad_keep_from_col",
        [True, False, np.bool_(True), np.bool_(False), 1.5, 0.0, "1", None, -1, 4],
    )
    def test_forward_hidden_stateless_rk3_rejects_bool_and_invalid_keep_from_col(
        self,
        bad_keep_from_col: Any,
    ) -> None:
        model = _build_tiny_qwen3_model(seed=61)
        seq = mx.array([[2, 4, 6, 8]], dtype=mx.int32)
        with pytest.raises(ValueError, match="keep_from_col"):
            model.forward_hidden_stateless_rk3(
                seq, start_layer=0, end_layer=1, k_steps=1, keep_from_col=bad_keep_from_col
            )

    @pytest.mark.parametrize("kfc_np", [np.int64(0), np.int64(2), np.int32(3)])
    def test_valid_python_int_and_numpy_integer_keep_from_col_match_0ulp(
        self,
        kfc_np: np.integer,
    ) -> None:
        kfc_py = int(kfc_np)
        model = _build_tiny_qwen3_model(seed=71)
        seq = mx.array([[5, 9, 12, 21]], dtype=mx.int32)

        # forward_hidden
        c_py = model.make_cache(kv_step=32)
        c_np = model.make_cache(kv_step=32)
        h_py = model.forward_hidden(seq, c_py, keep_from_col=kfc_py)
        h_np = model.forward_hidden(seq, c_np, keep_from_col=kfc_np)
        mx.eval(h_py, h_np)
        assert tuple(int(d) for d in h_np.shape) == (1, 4 - kfc_py, model.cfg.hidden_size)
        assert float(np.max(np.abs(np.asarray(h_np.astype(mx.float32)) - np.asarray(h_py.astype(mx.float32))))) == 0.0  # guard: allow-fp32

        # __call__
        c_call_py = model.make_cache(kv_step=32)
        c_call_np = model.make_cache(kv_step=32)
        lg_py = model(seq, c_call_py, keep_from_col=kfc_py)
        lg_np = model(seq, c_call_np, keep_from_col=kfc_np)
        mx.eval(lg_py, lg_np)
        assert tuple(int(d) for d in lg_np.shape) == (1, 4 - kfc_py, model.cfg.vocab_size)
        assert float(np.max(np.abs(np.asarray(lg_np.astype(mx.float32)) - np.asarray(lg_py.astype(mx.float32))))) == 0.0  # guard: allow-fp32

        # forward_hidden_stateless_rk3
        rk3_py = model.forward_hidden_stateless_rk3(seq, start_layer=0, end_layer=1, k_steps=2, keep_from_col=kfc_py)
        rk3_np = model.forward_hidden_stateless_rk3(seq, start_layer=0, end_layer=1, k_steps=2, keep_from_col=kfc_np)
        mx.eval(rk3_py, rk3_np)
        assert tuple(int(d) for d in rk3_np.shape) == (1, 4 - kfc_py, model.cfg.hidden_size)
        assert float(np.max(np.abs(np.asarray(rk3_np.astype(mx.float32)) - np.asarray(rk3_py.astype(mx.float32))))) == 0.0  # guard: allow-fp32
