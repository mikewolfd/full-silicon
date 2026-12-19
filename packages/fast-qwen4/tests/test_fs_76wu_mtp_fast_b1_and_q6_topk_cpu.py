"""CPU unit tests for ticket `fs-76wu`: Fast-B1 `Qwen4MTPModule` draft path & fused Q6_g64 top-k guards."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from PIL import Image
import pytest

from fast_qwen4 import _decode_kernels as b1
from fast_qwen4 import _head as head_mod
from fast_qwen4 import engine as engine_mod
from fast_qwen4 import model as model_mod
from fast_qwen4 import mtp as mtp_mod
from fast_qwen4 import vision as vision_mod
from fast_qwen4._head import HeadRows, _can_use_fused_q6_topk, lm_head_topk_row
from fast_qwen4.engine import FastQwen4Engine
from fast_qwen4.model import Qwen4Config, Qwen4LanguageModel, Qwen4MTPModule
from fast_qwen4.mtp import (
    MtpCircuitBreakerConfig,
    _MtpDraftTracker,
    _call_mtp_step,
    run_decode_mtp,
)
from fast_qwen4.qsa import BatchQSAKVCache
from fast_qwen4.rolling import Qwen4B1State
from fast_qwen4.vision import (
    QWEN4_IMAGE_TOKEN_ID,
    build_qwen4_multimodal_prompt,
    qwen4_multimodal_prefill,
)


@pytest.fixture(autouse=True)
def _cpu_device():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    mx.random.seed(76)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(prev)


def _fast_b1_mtp_config(*, num_experts: int = 8) -> Qwen4Config:
    """Minimal fast-B1-shaped Qwen4 config (2048d, 4x256 mHC, 16Q/2KV/256hd, partial_rotary=0.25)."""
    return Qwen4Config(
        vocab_size=256,
        hidden_size=2048,
        num_hidden_layers=1,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=256,
        hc_count=4,
        hc_lowrank=256,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        num_experts=num_experts,
        num_experts_per_tok=8,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        layer_types=["qwen_sparse_attention"],
        ple_layer_ids=[],
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_budget=64,
        indexer_compress_ratio=4,
        output_gate_type="sigmoid",
        partial_rotary_factor=0.25,
        max_position_embeddings=2048,
        rope_parameters={
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": [11, 11, 10],
            "mrope_interleaved": True,
        },
        mtp={"num_nextn_predict_layers": 1, "rope_theta": 10000.0},
    )


def _cast_module_bf16(mod: nn.Module) -> None:
    """Cast all floating parameters on `mod` to bfloat16 in-place."""
    from mlx.utils import tree_flatten, tree_unflatten

    updates = []
    for k, v in tree_flatten(mod.parameters()):
        if isinstance(v, mx.array) and mx.issubdtype(v.dtype, mx.floating):
            updates.append((k, v.astype(mx.bfloat16)))
        else:
            updates.append((k, v))
    mod.update(tree_unflatten(updates))


def _quantize_hc(hc: Any, *, bits: int = 8, group_size: int = 64) -> None:
    """Quantize a `Qwen4GatedResidual` projections in-place with affine BF16 scales."""
    for name in ("input_mix_weight_down", "input_mix_weight_up", "block_inject_weight"):
        lin = getattr(hc, name, None)
        if isinstance(lin, nn.Linear):
            lin.weight = lin.weight.astype(mx.bfloat16)
            qlin = nn.QuantizedLinear.from_linear(
                lin, group_size=group_size, bits=bits, mode="affine"
            )
            qlin.scales = qlin.scales.astype(mx.bfloat16)
            if qlin.get("biases") is not None:
                qlin.biases = qlin.biases.astype(mx.bfloat16)
            setattr(hc, name, qlin)


def _make_fast_b1_mtp(
    *,
    pack_submodules: bool = True,
    q8_attn_hc: bool = True,
    q8_mlp_hc: bool = True,
    q8_mixer: bool = True,
    fp32_router: bool = True,
) -> tuple[Qwen4MTPModule, BatchQSAKVCache, mx.array, mx.array]:
    cfg = _fast_b1_mtp_config()
    mtp = Qwen4MTPModule(cfg, fp32_router=fp32_router)
    _cast_module_bf16(mtp)
    if q8_attn_hc:
        _quantize_hc(mtp.layers[0].attn_hyper_connection, bits=8, group_size=64)
    if q8_mlp_hc:
        _quantize_hc(mtp.layers[0].mlp_hyper_connection, bits=8, group_size=64)
    if q8_mixer:
        _quantize_hc(mtp.hyper_connection_mixer, bits=8, group_size=64)
    if pack_submodules:
        mtp.layers[0].pack(release_sources=True)
        mtp.hyper_connection_mixer.pack(release_sources=True)
    cache = mtp.make_cache(64, batch_size=1, dtype=mx.bfloat16, mrope=True)
    emb = mx.zeros((1, 1, 2048), dtype=mx.bfloat16)
    streams = mx.zeros((1, 1, 4 * 2048), dtype=mx.bfloat16)
    return mtp, cache, emb, streams


def _pretend_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)


def _make_q6_head(
    rows: int = 128,
    in_dims: int = 256,
    *,
    seed: int = 11,
    active_rows: int | None = None,
) -> HeadRows:
    rng = np.random.default_rng(seed)
    w_dense = mx.array(
        rng.normal(0.0, 0.25, size=(rows, in_dims)).astype(np.float32),
        dtype=mx.bfloat16,
    )
    wq, sc, bi = mx.quantize(w_dense, group_size=64, bits=6, mode="affine")
    sc = sc.astype(mx.bfloat16)
    bi = bi.astype(mx.bfloat16)
    mx.eval(wq, sc, bi)
    head = HeadRows(
        weight=wq,
        scales=sc,
        biases=bi,
        spec={"mode": "affine", "bits": 6, "group_size": 64},
    )
    if active_rows is not None:
        head._active_size = int(active_rows)
    return head


# ---------------------------------------------------------------------------
# Part A: Qwen4MTPModule Fast-B1 Guards, Lazy Cache, HC Fallbacks, & VLM Delta
# ---------------------------------------------------------------------------


def test_mtp_lazy_cache_per_submodule_pack_and_invalidation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Lazy `_fast_b1_weights`/`_fast_b1_hc` stay None in `__init__`, populate after per-submodule `.pack()`, and invalidate on `Qwen4MTPModule.pack()`."""
    mtp, cache, emb, streams = _make_fast_b1_mtp(pack_submodules=False)
    assert mtp._fast_b1_weights is None
    assert mtp._fast_b1_hc is None

    # Simulate `_checkpoint.py:1584-1590`: pack submodules individually without calling `mtp.pack()`.
    mtp.layers[0].pack(release_sources=True)
    mtp.hyper_connection_mixer.pack(release_sources=True)
    assert mtp._fast_b1_weights is None
    assert mtp._fast_b1_hc is None

    # On CPU device, `can_use_fast_b1` returns False before populating the cache.
    assert mtp.can_use_fast_b1(emb, streams, cache) is False
    assert mtp._fast_b1_weights is None

    _pretend_gpu(monkeypatch)
    assert mtp.can_use_fast_b1(emb, streams, cache) is True
    assert mtp._fast_b1_weights is True
    assert mtp._fast_b1_hc == (True, True, True)

    # Swap `hyper_connection_mixer` to BF16 dense (simulating `fs-vs8i` Part B) and invalidate via `mtp.pack()`.
    bf16_mixer = model_mod._mixer(mtp.config, use_combine=False)
    _cast_module_bf16(bf16_mixer)
    mtp.hyper_connection_mixer = bf16_mixer
    mtp.pack(release_sources=True)
    assert mtp._fast_b1_weights is None
    assert mtp._fast_b1_hc is None

    assert mtp.can_use_fast_b1(emb, streams, cache) is True
    assert mtp._fast_b1_weights is True
    assert mtp._fast_b1_hc == (True, True, False)


def test_mtp_empty_layers_and_fp32_weight_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    """`len(layers) == 0` never raises IndexError; FP32 `fc_embedding`/`fc_hidden` disable fast-B1."""
    _pretend_gpu(monkeypatch)

    mtp_empty, cache, emb, streams = _make_fast_b1_mtp(pack_submodules=True)
    mtp_empty.layers = []
    assert mtp_empty.can_use_fast_b1(emb, streams, cache) is False
    assert mtp_empty._fast_b1_weights is False
    assert mtp_empty._fast_b1_hc is None

    # FP32 `fc_embedding` rejected cleanly.
    mtp_fp32_emb, cache2, emb2, streams2 = _make_fast_b1_mtp(pack_submodules=True)
    mtp_fp32_emb.fc_embedding.weight = mtp_fp32_emb.fc_embedding.weight.astype(mx.float32)
    assert mtp_fp32_emb.can_use_fast_b1(emb2, streams2, cache2) is False

    # FP32 `fc_hidden` rejected cleanly.
    mtp_fp32_hid, cache3, emb3, streams3 = _make_fast_b1_mtp(pack_submodules=True)
    mtp_fp32_hid.fc_hidden.weight = mtp_fp32_hid.fc_hidden.weight.astype(mx.float32)
    assert mtp_fp32_hid.can_use_fast_b1(emb3, streams3, cache3) is False


def test_mtp_hc_mixer_fallbacks_bf16_q6_and_unpacked(monkeypatch: pytest.MonkeyPatch) -> None:
    """BF16, Q6, and unpacked HC mixers decouple per-mixer `supports_hc` while keeping `decode_b1` eligible."""
    _pretend_gpu(monkeypatch)

    # (a) BF16 `attn_hc`, Q6 `mlp_hc`, unpacked BF16 `hyper_connection_mixer`.
    mtp, cache, emb, streams = _make_fast_b1_mtp(
        pack_submodules=False,
        q8_attn_hc=False,
        q8_mlp_hc=False,
        q8_mixer=False,
    )
    _quantize_hc(mtp.layers[0].mlp_hyper_connection, bits=6, group_size=64)
    # Pack only layer0 (leaving `hyper_connection_mixer._packed is None`!).
    mtp.layers[0].pack(release_sources=True)
    assert mtp.hyper_connection_mixer._packed is None
    assert mtp.can_use_fast_b1(emb, streams, cache) is True
    assert mtp._fast_b1_hc == (False, False, False)

    # Verify `__call__` forwards exact per-mixer flags to `decode_b1` and `_mix_hc_b1`.
    recorded: dict[str, Any] = {}

    def _fake_decode_b1(
        hidden: mx.array,
        normed: Any,
        c_arg: Any,
        *,
        next_norm: Any = None,
        fast_attn_hc: bool | None = None,
        fast_mlp_hc: bool | None = None,
        **_kw: Any,
    ):
        recorded["decode_b1"] = {
            "normed": normed,
            "next_norm": next_norm,
            "fast_attn_hc": fast_attn_hc,
            "fast_mlp_hc": fast_mlp_hc,
            "hidden_dtype": hidden.dtype,
        }
        return hidden, hidden

    def _fake_mix_hc_b1(hc: Any, normed: mx.array, *, use_fast: bool | None = None):
        recorded["mix_hc_b1"] = {"hc": hc, "use_fast": use_fast}
        return normed[..., :2048]

    monkeypatch.setattr(mtp.layers[0], "decode_b1", _fake_decode_b1)
    monkeypatch.setattr(model_mod, "_mix_hc_b1", _fake_mix_hc_b1)
    mixed, h_out = mtp(emb, streams, cache=cache, position_ids=None)
    assert recorded["decode_b1"]["normed"] is None
    assert recorded["decode_b1"]["next_norm"] is mtp.hyper_connection_mixer.hc_norm
    assert recorded["decode_b1"]["fast_attn_hc"] is False
    assert recorded["decode_b1"]["fast_mlp_hc"] is False
    assert recorded["decode_b1"]["hidden_dtype"] == mx.bfloat16
    assert recorded["mix_hc_b1"]["hc"] is mtp.hyper_connection_mixer
    assert recorded["mix_hc_b1"]["use_fast"] is False
    assert mixed.shape == (1, 1, 2048)
    assert h_out.shape == (1, 1, 8192)


def test_mtp_fused_non_bf16_runtime_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Even when `can_use_fast_b1` is True, a non-BF16 `fuse_inputs` result falls back safely without `decode_b1`."""
    _pretend_gpu(monkeypatch)
    mtp, cache, emb, streams = _make_fast_b1_mtp(pack_submodules=True)
    assert mtp.can_use_fast_b1(emb, streams, cache) is True

    decode_b1_called = False
    slow_layer_called = False

    def _forbid_decode_b1(*_a: Any, **_kw: Any):
        nonlocal decode_b1_called
        decode_b1_called = True
        raise AssertionError("decode_b1 must not run when fused.dtype != bfloat16")

    def _fake_slow_layer(fused: mx.array, c_arg: Any, *, position_ids: Any = None):
        nonlocal slow_layer_called
        slow_layer_called = True
        assert fused.dtype == mx.float32
        assert position_ids is None
        return fused

    monkeypatch.setattr(
        mtp, "fuse_inputs", lambda _e, _s: mx.zeros((1, 1, 8192), dtype=mx.float32)
    )
    monkeypatch.setattr(mtp.layers[0], "decode_b1", _forbid_decode_b1)
    monkeypatch.setattr(mtp, "layers", [_fake_slow_layer])
    monkeypatch.setattr(
        mtp, "hyper_connection_mixer", lambda h: h[..., :2048]
    )
    monkeypatch.setattr(mtp, "can_use_fast_b1", lambda *_a, **_kw: True)

    mixed, h_out = mtp(emb, streams, cache=cache, position_ids=None)
    assert not decode_b1_called
    assert slow_layer_called
    assert mixed.shape == (1, 1, 2048)
    assert h_out.shape == (1, 1, 8192)


def test_call_mtp_step_spy_subclass_offset_and_rope_delta(monkeypatch: pytest.MonkeyPatch) -> None:
    """`_call_mtp_step` preserves `position_ids` for spies/subclasses/mismatched offsets and elides it strictly on verified fast-B1."""
    emb = mx.zeros((1, 1, 2048), dtype=mx.bfloat16)
    streams = mx.zeros((1, 1, 8192), dtype=mx.bfloat16)
    cache = BatchQSAKVCache(1, 32, 2, 256, 128, dtype=mx.bfloat16, mrope=True)
    cache.offsets[0] = 10

    # 1. Plain spy with required `position_ids` kwarg always receives `position_ids`.
    spy_pos: list[Any] = []

    class _StrictSpyMtp:
        def can_use_fast_b1(self, *_a: Any, **_kw: Any) -> bool:
            return True

        def __call__(self, e: mx.array, s: mx.array, *, cache: Any, position_ids: mx.array):
            assert position_ids is not None
            spy_pos.append(int(position_ids[0, 0].item()))
            return e, s

    _call_mtp_step(SimpleNamespace(mtp=_StrictSpyMtp()), emb, streams, cache, 10)
    assert spy_pos == [10]

    # 2. Subclass of `Qwen4MTPModule` (`type(mtp) is not Qwen4MTPModule`) always receives `position_ids`.
    sub_pos: list[Any] = []

    class _SubMtp(Qwen4MTPModule):
        def can_use_fast_b1(self, *_a: Any, **_kw: Any) -> bool:
            return True

        def __call__(self, token_embed, hidden_4stream, cache=None, *, position_ids=None):
            sub_pos.append(position_ids)
            return token_embed, hidden_4stream

    sub_mtp = _SubMtp(_fast_b1_mtp_config())
    _call_mtp_step(SimpleNamespace(mtp=sub_mtp), emb, streams, cache, 10)
    assert len(sub_pos) == 1 and sub_pos[0] is not None
    assert int(sub_pos[0][0, 0].item()) == 10

    # 3. Exact `Qwen4MTPModule`: match -> None; unwarmed/mismatch -> explicit; VLM rope_offset_delta match -> None.
    real_mtp = Qwen4MTPModule(_fast_b1_mtp_config())
    seen_pos: list[Any] = []

    def _spy_real_call(self_obj, e, s, cache=None, *, position_ids=None):
        seen_pos.append(position_ids)
        return e, s

    monkeypatch.setattr(Qwen4MTPModule, "__call__", _spy_real_call)
    monkeypatch.setattr(real_mtp, "can_use_fast_b1", lambda *_a, **_kw: True)
    real_model = SimpleNamespace(mtp=real_mtp)

    # Exact offset match (10 + 0 == 10) -> position_ids=None
    _call_mtp_step(real_model, emb, streams, cache, 10)
    assert seen_pos[-1] is None

    # Unwarmed / mismatched offset (cache.offsets[0]=10, rot_pos=15) -> explicit [[15]]
    _call_mtp_step(real_model, emb, streams, cache, 15)
    assert seen_pos[-1] is not None and int(seen_pos[-1][0, 0].item()) == 15

    # Multimodal rope_offset_delta = -4: offsets[0]=10 -> expected rot_pos = 6
    cache.rope_offset_delta = -4
    _call_mtp_step(real_model, emb, streams, cache, 10)  # mismatch without delta
    assert seen_pos[-1] is not None and int(seen_pos[-1][0, 0].item()) == 10
    _call_mtp_step(real_model, emb, streams, cache, 6)  # exact match with delta!
    assert seen_pos[-1] is None


def test_mtp_tracker_t1_warm_and_catchup_and_3d_mrope_preserved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`warm_chunk(t=1)` and `_warm_mtp_batch(len==1)` route through `_call_mtp_step`, while `t>1` and `warm_chunk_embeds` keep explicit `position_ids`."""
    step_calls: list[int] = []
    direct_calls: list[tuple[int, tuple[int, ...]]] = []

    class _TrackerMtp:
        def make_cache(self, cap: int, batch_size: int = 1, dtype: Any = mx.bfloat16, **_kw: Any):
            return BatchQSAKVCache(batch_size, int(cap), 2, 16, 16, dtype=dtype, mrope=True)

        def __call__(self, emb: mx.array, streams: mx.array, *, cache: Any, position_ids: mx.array):
            t = int(emb.shape[1])
            direct_calls.append((t, tuple(int(d) for d in position_ids.shape)))
            cache.offsets[0] += t
            return emb, streams

    class _TinyModel:
        def __init__(self) -> None:
            self.mtp = _TrackerMtp()

        def _activation_dtype(self) -> mx.Dtype:
            return mx.bfloat16

        def embed_tokens(self, ids: mx.array) -> mx.array:
            return mx.zeros((int(ids.shape[0]), int(ids.shape[1]), 16), dtype=mx.bfloat16)

    def _spy_call_mtp_step(model, emb, streams, cache, rot_pos):
        step_calls.append(int(rot_pos))
        cache.offsets[0] += 1
        return emb, streams

    monkeypatch.setattr(mtp_mod, "_call_mtp_step", _spy_call_mtp_step)
    model = _TinyModel()
    tracker = _MtpDraftTracker(model, 32)  # type: ignore[arg-type]

    # T=1 warm_chunk -> _call_mtp_step
    tracker.warm_chunk([7], mx.zeros((1, 1, 32), dtype=mx.bfloat16), 0)
    assert step_calls == [0]
    assert direct_calls == []

    # T=3 warm_chunk -> direct model.mtp with 2D [1, 3] position_ids
    tracker.warm_chunk([8, 9, 10], mx.zeros((1, 3, 32), dtype=mx.bfloat16), 1)
    assert step_calls == [0]
    assert direct_calls == [(3, (1, 3))]

    # T=1 full-accept catch-up via `_warm_mtp_batch` -> _call_mtp_step
    tracker._warm_mtp_batch([11], mx.zeros((1, 1, 32), dtype=mx.bfloat16), [4], False)
    assert step_calls == [0, 4]

    # T=2 catch-up via `_warm_mtp_batch` -> direct model.mtp with [1, 2]
    tracker._warm_mtp_batch([12, 13], mx.zeros((1, 2, 32), dtype=mx.bfloat16), [5, 6], False)
    assert direct_calls[-1] == (2, (1, 2))

    # 3D M-RoPE `warm_chunk_embeds` even at w=1 MUST stay direct with 3D [3, 1, 1] position_ids!
    pos_3d = mx.zeros((3, 1, 1), dtype=mx.int32)
    tracker.warm_chunk_embeds(
        mx.zeros((1, 1, 16), dtype=mx.bfloat16),
        mx.zeros((1, 1, 32), dtype=mx.bfloat16),
        pos_3d,
    )
    assert step_calls == [0, 4]
    assert direct_calls[-1] == (1, (3, 1, 1))


def _tiny_vlm_qwen4_config() -> Qwen4Config:
    return Qwen4Config(
        vocab_size=248320,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        hc_count=2,
        hc_lowrank=16,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        layer_types=["linear_attention", "qwen_sparse_attention"],
        ple_layer_ids=[],
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=64,
        indexer_compress_ratio=4,
        bos_token_id=1,
        eos_token_id=2,
        partial_rotary_factor=1.0,
        max_position_embeddings=2048,
        rope_parameters={
            "rope_theta": 10000.0,
            "partial_rotary_factor": 1.0,
            "mrope_section": [4, 2, 2],
            "mrope_interleaved": True,
        },
        mtp={"num_nextn_predict_layers": 1, "rope_theta": 10000.0},
    )


class _TinyVlmTok:
    bos_token_id = 1
    eos_token_id = 2
    endoftext_id = 2
    mapped_vocab_size = 64

    def encode(self, text: str, allow_special: bool = False) -> list[int]:
        if text == "<|im_start|>":
            return [3]
        if text == "<|im_end|>":
            return [4]
        return [10 + (ord(ch) % 20) for ch in text[:4]]

    def decode(self, ids: Any, skip_special_tokens: bool = True) -> str:
        return "".join(chr(65 + (int(t) % 26)) for t in ids)


class _StubVlmVisionModel:
    spatial_merge_size = 2

    class cfg:
        patch_size = 16
        spatial_merge_size = 2

    def __init__(self, hidden_size: int) -> None:
        self.hidden_size = hidden_size
        self.calls = 0

    def __call__(self, px: mx.array, grids: list[tuple[int, int, int]]) -> mx.array:
        self.calls += 1
        n_vis = sum((t * h * w) // 4 for t, h, w in grids)
        return mx.ones((n_vis, self.hidden_size), dtype=mx.bfloat16) * 0.25


def test_vlm_rope_offset_delta_stamping_and_breaker_handoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`qwen4_multimodal_prefill`, `engine.generate_vlm`, and `mtp.py` `breaker_handoff` propagate and reset `rope_offset_delta`."""
    cfg = _tiny_vlm_qwen4_config()
    model = Qwen4LanguageModel(cfg, load_mtp=True)
    model.active_vocab_size = 64
    tok = _TinyVlmTok()

    # 1. `qwen4_multimodal_prefill` stamps `rope_offset_delta` onto BOTH `cache.layers` and `mtp_tracker.cache`.
    p_ids = build_qwen4_multimodal_prompt(tok, 4, "Read")
    v_emb = mx.ones((4, cfg.hidden_size), dtype=mx.bfloat16) * 0.25
    n_p = len(p_ids)
    pos_3d = mx.broadcast_to(mx.arange(n_p, dtype=mx.int32)[None, None, :], (3, 1, n_p))

    cache_nz = model.make_cache(n_p * 2 + 16, mrope=True)
    tracker_nz = _MtpDraftTracker(model, n_p * 2 + 16)
    qwen4_multimodal_prefill(
        model,
        p_ids,
        v_emb,
        pos_3d,
        cache_nz,
        mtp_tracker=tracker_nz,
        return_streams=True,
        rope_offset_delta=-13,
    )
    assert tracker_nz.cache.rope_offset_delta == -13
    qsa_layers = [lc for lc in cache_nz.layers if isinstance(lc, BatchQSAKVCache)]
    assert qsa_layers and all(lc.rope_offset_delta == -13 for lc in qsa_layers)

    # P1-3 regression: reusing/trimming a cache with stale `rope_offset_delta=-13` into a
    # `rope_offset_delta=0` prefill MUST unconditionally reset BOTH target QSA and MTP caches to 0!
    for lc in qsa_layers:
        lc.trim(int(lc.offsets[0]), slot_ids=(0,))
    tracker_nz.cache.trim(int(tracker_nz.cache.offsets[0]), slot_ids=(0,))
    assert tracker_nz.cache.rope_offset_delta == -13
    assert all(lc.rope_offset_delta == -13 for lc in qsa_layers)
    qwen4_multimodal_prefill(
        model,
        p_ids,
        v_emb,
        pos_3d,
        cache_nz,
        mtp_tracker=tracker_nz,
        return_streams=True,
        rope_offset_delta=0,
    )
    assert tracker_nz.cache.rope_offset_delta == 0
    assert all(lc.rope_offset_delta == 0 for lc in qsa_layers)

    # 2. `FastQwen4Engine.generate_vlm` passes `rope_offset_delta=int(rope_delta)` on the MTP branch.
    captured_delta: list[int] = []
    orig_mm_prefill = vision_mod.qwen4_multimodal_prefill

    def _spy_mm_prefill(*args: Any, **kwargs: Any):
        captured_delta.append(int(kwargs.get("rope_offset_delta", 0)))
        return orig_mm_prefill(*args, **kwargs)

    monkeypatch.setattr(vision_mod, "qwen4_multimodal_prefill", _spy_mm_prefill)
    vis = _StubVlmVisionModel(cfg.hidden_size)
    eng = FastQwen4Engine(model=model, tokenizer=tok, vision_model=vis, load_mtp=True)
    try:
        img = Image.new("RGB", (64, 64), "white")
        res_mtp = eng.ocr_image(
            img, prompt="Read", max_tokens=6, min_pixels=1024, max_pixels=4096,
            speculative=True, loop_abort=False,
        )
        res_ser = eng.ocr_image(
            img, prompt="Read", max_tokens=6, min_pixels=1024, max_pixels=4096,
            speculative=False, loop_abort=False,
        )
        assert res_mtp.token_ids == res_ser.token_ids
        assert len(captured_delta) == 2
        assert captured_delta[0] == captured_delta[1]
        assert captured_delta[0] < 0  # 2D image grid produces negative M-RoPE delta
    finally:
        eng.close()

    # 3. `mtp.py` `breaker_handoff` honors `lc.offsets[0] + lc.rope_offset_delta == p` and calls `engine._decode`.
    model_b = Qwen4LanguageModel(cfg, load_mtp=True)
    model_b.active_vocab_size = 64
    breaker_cfg = MtpCircuitBreakerConfig(
        min_rounds=1,
        window_size=1,
        min_tokens_per_round=99.0,
        reprobe_after_tokens=None,
    )
    eng_b = FastQwen4Engine(model=model_b, tokenizer=tok, load_mtp=True)
    try:
        for stamp_delta, expect_fast_decode in ((True, True), (False, False)):
            c_br = model_b.make_cache(n_p + 24, mrope=True)
            t_br = _MtpDraftTracker(model_b, n_p + 24)
            _, last_s = qwen4_multimodal_prefill(
                model_b,
                p_ids,
                v_emb,
                pos_3d,
                c_br,
                mtp_tracker=t_br,
                return_streams=True,
                rope_offset_delta=-13 if stamp_delta else 0,
            )
            decode_calls: list[int] = []
            fwd_pos_calls: list[Any] = []
            orig_decode = eng_b._decode
            orig_fwd = model_b.forward_hidden

            def _spy_decode(tok_id: int, cache_arg: Any, _orig=orig_decode) -> mx.array:
                decode_calls.append(int(tok_id))
                return _orig(tok_id, cache_arg)

            def _spy_fwd(*a: Any, _orig=orig_fwd, **kw: Any):
                fwd_pos_calls.append(kw.get("position_ids"))
                return _orig(*a, **kw)

            monkeypatch.setattr(eng_b, "_decode", _spy_decode)
            monkeypatch.setattr(model_b, "forward_hidden", _spy_fwd)

            b1_state = Qwen4B1State(
                doc_index=0,
                phase="answer",
                cache=c_br,
                next_position=n_p - 13,  # matches offsets[0] + rope_offset_delta ONLY when stamp_delta=True
                last_streams=last_s,
                context_ids=tuple(p_ids),
                output_ids=(),
                remaining_tokens=6,
                grammar=None,
                matcher=None,
                rng=np.random.default_rng(1),
                temperature=0.0,
                top_p=1.0,
                stop_ids=frozenset(),
                loop_abort=False,
                telemetry=None,
            )
            out_item = run_decode_mtp(
                eng_b,
                b1_state,
                draft_k=2,
                mtp_tracker=t_br,
                adaptive_circuit_breaker=True,
                breaker_config=breaker_cfg,
            )
            assert len(out_item.token_ids) == 6
            assert eng_b.last_mtp_stats is not None
            assert eng_b.last_mtp_stats["ordinary_steps"] >= 1
            if expect_fast_decode:
                assert len(decode_calls) >= 1
                assert all(pos is None for pos in fwd_pos_calls)
            else:
                assert decode_calls == []
                assert len(fwd_pos_calls) >= 1
                assert all(pos is not None for pos in fwd_pos_calls)
            monkeypatch.setattr(eng_b, "_decode", orig_decode)
            monkeypatch.setattr(model_b, "forward_hidden", orig_fwd)
    finally:
        eng_b.close()


# ---------------------------------------------------------------------------
# Part B: `_can_use_fused_q6_topk` Rejection Matrix & CPU Fallback Tie-Break
# ---------------------------------------------------------------------------


def test_can_use_fused_q6_topk_rejection_matrix(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every safety invariant in `_can_use_fused_q6_topk` rejects unsafe shapes/dtypes/specs and accepts valid Q6_g64."""
    head = _make_q6_head(rows=128, in_dims=256)
    row = mx.zeros((256,), dtype=mx.bfloat16)

    # 1. CPU default device -> rejected.
    assert _can_use_fused_q6_topk(row, head, 16) is False

    # 2. Metal unavailable -> rejected even if default_device == gpu.
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    monkeypatch.setattr(mx.metal, "is_available", lambda: False)
    assert _can_use_fused_q6_topk(row, head, 16) is False

    # 3. Valid Q6_g64 on GPU -> accepted for 1 <= eff_k <= 32.
    _pretend_gpu(monkeypatch)
    assert _can_use_fused_q6_topk(row, head, 1) is True
    assert _can_use_fused_q6_topk(row, head, 16) is True
    assert _can_use_fused_q6_topk(row, head, 32) is True

    # 4. Non-HeadRows rejected.
    assert _can_use_fused_q6_topk(row, SimpleNamespace(size=128, spec=head.spec), 16) is False

    # 5. eff_k out of [1, 32] rejected.
    assert _can_use_fused_q6_topk(row, head, 0) is False
    assert _can_use_fused_q6_topk(row, head, 33) is False

    # 6. head.size < 1 rejected.
    empty_head = HeadRows(
        weight=head.weight[:0], scales=head.scales[:0], biases=head.biases[:0], spec=head.spec
    )
    assert _can_use_fused_q6_topk(row, empty_head, 1) is False

    # 7. spec checks (None, non-affine, non-6-bit, non-g64).
    assert _can_use_fused_q6_topk(row, HeadRows(weight=head.weight, scales=head.scales, biases=head.biases, spec=None), 16) is False
    assert _can_use_fused_q6_topk(row, HeadRows(weight=head.weight, scales=head.scales, biases=head.biases, spec={"mode": "mxfp4", "bits": 6, "group_size": 64}), 16) is False
    assert _can_use_fused_q6_topk(row, HeadRows(weight=head.weight, scales=head.scales, biases=head.biases, spec={"mode": "affine", "bits": 4, "group_size": 64}), 16) is False
    assert _can_use_fused_q6_topk(row, HeadRows(weight=head.weight, scales=head.scales, biases=head.biases, spec={"mode": "affine", "bits": 6, "group_size": 32}), 16) is False

    # 8. Non-None additive bias rejected.
    biased_head = HeadRows(
        weight=head.weight, scales=head.scales, biases=head.biases,
        bias=mx.zeros((128,), dtype=mx.bfloat16), spec=head.spec,
    )
    assert _can_use_fused_q6_topk(row, biased_head, 16) is False

    # 9. Missing scales / biases rejected.
    assert _can_use_fused_q6_topk(row, HeadRows(weight=head.weight, scales=None, biases=head.biases, spec=head.spec), 16) is False
    assert _can_use_fused_q6_topk(row, HeadRows(weight=head.weight, scales=head.scales, biases=None, spec=head.spec), 16) is False

    # 10. Non-uint32 weight rejected.
    assert _can_use_fused_q6_topk(row, HeadRows(weight=head.weight.astype(mx.int32), scales=head.scales, biases=head.biases, spec=head.spec), 16) is False

    # 11. Non-bfloat16 row / scales / biases rejected.
    assert _can_use_fused_q6_topk(row.astype(mx.float32), head, 16) is False
    assert _can_use_fused_q6_topk(row, HeadRows(weight=head.weight, scales=head.scales.astype(mx.float16), biases=head.biases, spec=head.spec), 16) is False
    assert _can_use_fused_q6_topk(row, HeadRows(weight=head.weight, scales=head.scales, biases=head.biases.astype(mx.float32), spec=head.spec), 16) is False

    # 12. Non-2D weight/scales/biases rejected.
    assert _can_use_fused_q6_topk(row, HeadRows(weight=head.weight.reshape(1, 128, -1), scales=head.scales, biases=head.biases, spec=head.spec), 16) is False
    assert _can_use_fused_q6_topk(row, HeadRows(weight=head.weight, scales=head.scales.reshape(-1), biases=head.biases, spec=head.spec), 16) is False
    assert _can_use_fused_q6_topk(row, HeadRows(weight=head.weight, scales=head.scales, biases=head.biases.reshape(1, 128, -1), spec=head.spec), 16) is False

    # 13. Hidden dim < 256 or not divisible by 256 rejected.
    assert _can_use_fused_q6_topk(mx.zeros((128,), dtype=mx.bfloat16), _make_q6_head(rows=64, in_dims=128), 16) is False
    assert _can_use_fused_q6_topk(mx.zeros((320,), dtype=mx.bfloat16), _make_q6_head(rows=64, in_dims=320), 16) is False

    # 14. Bad weight/scales/biases column width rejected.
    assert _can_use_fused_q6_topk(row, HeadRows(weight=head.weight[:, :-1], scales=head.scales, biases=head.biases, spec=head.spec), 16) is False
    assert _can_use_fused_q6_topk(row, HeadRows(weight=head.weight, scales=head.scales[:, :-1], biases=head.biases, spec=head.spec), 16) is False
    assert _can_use_fused_q6_topk(row, HeadRows(weight=head.weight, scales=head.scales, biases=head.biases[:, :-1], spec=head.spec), 16) is False

    # 15. `head.size > shape[0]` rejected for weight, scales, and biases.
    bad_size_head = HeadRows(
        weight=head.weight, scales=head.scales, biases=head.biases, spec=head.spec
    )
    bad_size_head._active_size = 129
    assert _can_use_fused_q6_topk(row, bad_size_head, 16) is False
    bad_sc_rows = HeadRows(
        weight=head.weight, scales=head.scales[:64], biases=head.biases, spec=head.spec
    )
    bad_sc_rows._active_size = 128
    assert _can_use_fused_q6_topk(row, bad_sc_rows, 16) is False
    bad_bi_rows = HeadRows(
        weight=head.weight, scales=head.scales, biases=head.biases[:64], spec=head.spec
    )
    bad_bi_rows._active_size = 128
    assert _can_use_fused_q6_topk(row, bad_bi_rows, 16) is False


def test_lm_head_topk_row_cold_wrapper_dispatch_and_cpu_exact_tiebreak(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Custom `topk_row` wrapper dispatches before fused guard; CPU fallback preserves exact lowest-index tie-break."""
    # 1. Non-HeadRows with `topk_row` (like ColdLMHeadWrapper) runs BEFORE `_can_use_fused_q6_topk`.
    def _forbid_fused(*_a: Any, **_kw: Any) -> bool:
        raise AssertionError("_can_use_fused_q6_topk must not run for custom topk_row wrappers")

    monkeypatch.setattr(head_mod, "_can_use_fused_q6_topk", _forbid_fused)

    class _FakeColdWrapper:
        size = 32

        def topk_row(self, row_1d: mx.array, k: int = 16) -> mx.array:
            return mx.arange(min(k, self.size), dtype=mx.int32)

    got_wrap = lm_head_topk_row(mx.zeros((256,), dtype=mx.bfloat16), _FakeColdWrapper(), k=5)  # type: ignore[arg-type]
    assert got_wrap.tolist() == [0, 1, 2, 3, 4]

    # 2. Restore guard and verify CPU fallback exact lowest-index tie-break with ties & NaNs.
    monkeypatch.undo()
    w = np.zeros((20, 256), dtype=np.float32)
    # Rows 3, 7, 11, 15 tie at +4.0; rows 2, 9 tie at +2.0; row 0 is NaN.
    w[[3, 7, 11, 15], 0] = 4.0
    w[[2, 9], 0] = 2.0
    w[0, 0] = np.nan
    head = HeadRows(weight=mx.array(w, dtype=mx.bfloat16))
    x = mx.zeros((256,), dtype=mx.bfloat16)
    x = mx.concatenate([mx.array([1.0], dtype=mx.bfloat16), x[1:]])
    top8 = [int(v) for v in lm_head_topk_row(x, head, k=8).tolist()]
    assert top8[:6] == [3, 7, 11, 15, 2, 9]
    assert 0 not in top8[:6]


# ---------------------------------------------------------------------------
# Blind-Review Regression Tests (P1-1 .. P1-4, P2-1)
# ---------------------------------------------------------------------------


def test_mtp_fast_b1_identity_key_prepack_and_live_swap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-1: pre-pack `can_use_fast_b1` never permanently latches False, and live HC swap updates without `mtp.pack()`."""
    _pretend_gpu(monkeypatch)
    mtp, cache, emb, streams = _make_fast_b1_mtp(pack_submodules=False)

    # Query BEFORE packing -> returns False (unpacked).
    assert mtp.can_use_fast_b1(emb, streams, cache) is False
    assert mtp._fast_b1_weights is False

    # Pack submodules individually WITHOUT calling `mtp.pack()` -> flips cleanly to True!
    mtp.layers[0].pack(release_sources=True)
    mtp.hyper_connection_mixer.pack(release_sources=True)
    assert mtp.can_use_fast_b1(emb, streams, cache) is True
    assert mtp._fast_b1_weights is True
    assert mtp._fast_b1_hc == (True, True, True)

    # Swap `hyper_connection_mixer` to a BF16 dense mixer WITHOUT calling `mtp.pack()`!
    # Must NOT raise ValueError from `nn.Module` dict equality and must flip `_fast_b1_hc[2]` to False!
    bf16_mixer = model_mod._mixer(mtp.config, use_combine=False)
    _cast_module_bf16(bf16_mixer)
    mtp.hyper_connection_mixer = bf16_mixer
    assert mtp.can_use_fast_b1(emb, streams, cache) is True
    assert mtp._fast_b1_hc == (True, True, False)

    # Re-assign `fc_embedding.weight` to float32 in-place without calling `mtp.pack()` -> flips cleanly to False!
    mtp.fc_embedding.weight = mtp.fc_embedding.weight.astype(mx.float32)
    assert mtp.can_use_fast_b1(emb, streams, cache) is False
    assert mtp._fast_b1_weights is False


def test_linear_compute_dtype_mxfp4_custom_codecs_and_affine_biases() -> None:
    """P1-2: accept `mxfp4`/`nvfp4`/`mxfp8` (uint8 scales) & custom codec linears; reject affine `biases=fp32`."""
    # 1. `mxfp4` / `nvfp4` / `mxfp8` QuantizedLinear with uint8 scales -> bfloat16.
    for mode in ("mxfp4", "nvfp4", "mxfp8"):
        ql_mx = nn.QuantizedLinear(64, 64, bias=False, group_size=32, bits=4, mode="affine")
        ql_mx.mode = mode
        ql_mx.scales = mx.zeros((64, 2), dtype=mx.uint8)
        ql_mx.biases = None
        assert model_mod._linear_compute_dtype(ql_mx) == mx.bfloat16

    # 2. `_ExpertProjection` with `mxfp4` spec and uint8 scales -> bfloat16.
    ep_mx = model_mod._ExpertProjection(4, 64, 64)
    ep_mx.spec = {"mode": "mxfp4", "bits": 4, "group_size": 32}
    ep_mx.scales = mx.zeros((4, 64, 2), dtype=mx.uint8)
    assert model_mod._linear_compute_dtype(ep_mx) == mx.bfloat16

    # 3. Custom input-preserving codec linears (`.packed`+`.meta` or `.fused`+`bucket_spec_key`) -> bfloat16.
    xort_like = SimpleNamespace(packed=mx.zeros((4,), dtype=mx.uint32), meta={})
    l5_like = SimpleNamespace(fused=mx.zeros((4,), dtype=mx.uint32), bucket_spec_key=("l5",))
    l5_fp32_bias = SimpleNamespace(
        fused=mx.zeros((4,), dtype=mx.uint32),
        bucket_spec_key=("l5",),
        bias=mx.zeros((64,), dtype=mx.float32),
    )
    assert model_mod._linear_compute_dtype(xort_like) == mx.bfloat16
    assert model_mod._linear_compute_dtype(l5_like) == mx.bfloat16
    assert model_mod._linear_compute_dtype(l5_fp32_bias) == mx.float32

    # 4. Affine QuantizedLinear & `_ExpertProjection` with `scales=bf16, biases=fp32` -> float32 (rejected!).
    ql_bad = nn.QuantizedLinear(64, 64, bias=False, group_size=64, bits=4, mode="affine")
    ql_bad.scales = ql_bad.scales.astype(mx.bfloat16)
    ql_bad.biases = ql_bad.biases.astype(mx.float32)
    assert model_mod._linear_compute_dtype(ql_bad) == mx.float32

    ep_bad = model_mod._ExpertProjection(4, 64, 64)
    ep_bad.spec = {"mode": "affine", "bits": 4, "group_size": 64}
    ep_bad.scales = mx.zeros((4, 64, 1), dtype=mx.bfloat16)
    ep_bad.biases = mx.zeros((4, 64, 1), dtype=mx.float32)
    assert model_mod._linear_compute_dtype(ep_bad) == mx.float32


def test_shared_prefix_len_and_left_padding_in_call_mtp_step_and_breaker_handoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-4: `_call_mtp_step` and `breaker_handoff` account for `shared_prefix_len + rope_offset_delta` and `left_padding`."""
    # 1. `_call_mtp_step` with `shared_prefix_len` + `rope_offset_delta` + `left_padding`.
    emb = mx.zeros((1, 1, 2048), dtype=mx.bfloat16)
    streams = mx.zeros((1, 1, 8192), dtype=mx.bfloat16)
    cache = BatchQSAKVCache(1, 32, 2, 256, 128, dtype=mx.bfloat16, mrope=True)
    cache.offsets[0] = 10
    cache._shared_prefix = SimpleNamespace(positions=mx.zeros((1, 8), dtype=mx.int32))
    assert cache.shared_prefix_len == 8
    cache.rope_offset_delta = -3

    real_mtp = Qwen4MTPModule(_fast_b1_mtp_config())
    seen_pos: list[Any] = []
    with monkeypatch.context() as mp:
        mp.setattr(
            Qwen4MTPModule,
            "__call__",
            lambda _s, e, st, cache=None, *, position_ids=None: (seen_pos.append(position_ids), (e, st))[1],
        )
        mp.setattr(real_mtp, "can_use_fast_b1", lambda *_a, **_kw: True)
        real_model = SimpleNamespace(mtp=real_mtp)

        # Exact match: 10 + 8 + (-3) == 15 -> position_ids=None
        _call_mtp_step(real_model, emb, streams, cache, 15)
        assert seen_pos[-1] is None

        # Mismatch ignoring shared_prefix_len (10 - 3 == 7) -> explicit [[7]]
        _call_mtp_step(real_model, emb, streams, cache, 7)
        assert seen_pos[-1] is not None and int(seen_pos[-1][0, 0].item()) == 7

        # Nonzero left_padding -> fail closed with explicit [[15]]
        cache.left_padding[0] = 2
        _call_mtp_step(real_model, emb, streams, cache, 15)
        assert seen_pos[-1] is not None and int(seen_pos[-1][0, 0].item()) == 15

    # 2. `breaker_handoff` honors `offsets[0] + shared_prefix_len + rope_offset_delta == p`.
    cfg = _tiny_vlm_qwen4_config()
    model = Qwen4LanguageModel(cfg, load_mtp=True)
    model.active_vocab_size = 64
    tok = _TinyVlmTok()
    p_ids = build_qwen4_multimodal_prompt(tok, 4, "Read")
    v_emb = mx.ones((4, cfg.hidden_size), dtype=mx.bfloat16) * 0.25
    n_p = len(p_ids)
    pos_3d = mx.broadcast_to(mx.arange(n_p, dtype=mx.int32)[None, None, :], (3, 1, n_p))
    breaker_cfg = MtpCircuitBreakerConfig(
        min_rounds=1,
        window_size=1,
        min_tokens_per_round=99.0,
        reprobe_after_tokens=None,
    )
    eng = FastQwen4Engine(model=model, tokenizer=tok, load_mtp=True)
    try:
        for next_pos, expect_fast_decode in ((n_p + 5 - 13, True), (n_p - 13, False)):
            c_br = model.make_cache(n_p + 32, mrope=True)
            t_br = _MtpDraftTracker(model, n_p + 32)
            _, last_s = qwen4_multimodal_prefill(
                model,
                p_ids,
                v_emb,
                pos_3d,
                c_br,
                mtp_tracker=t_br,
                return_streams=True,
                rope_offset_delta=-13,
            )
            # Simulate a 5-token shared prefix on QSA layers (adjusting `_shared_prefix`).
            for lc in c_br.layers:
                if isinstance(lc, BatchQSAKVCache):
                    lc._shared_prefix = SimpleNamespace(
                        positions=mx.zeros((1, 5), dtype=mx.int32)
                    )
                    assert lc.shared_prefix_len == 5

            decode_calls: list[int] = []
            fwd_pos_calls: list[Any] = []
            orig_decode = eng._decode
            orig_fwd = model.forward_hidden

            def _spy_decode(tok_id: int, cache_arg: Any, _orig=orig_decode) -> mx.array:
                decode_calls.append(int(tok_id))
                # Advance offsets safely without requiring shared-prefix K/V buffers in this unit test.
                for lc in cache_arg.layers:
                    if isinstance(lc, BatchQSAKVCache):
                        lc.offsets[0] += 1
                return mx.zeros((1, cfg.hidden_size), dtype=mx.bfloat16)

            def _spy_fwd(*a: Any, _orig=orig_fwd, **kw: Any):
                fwd_pos_calls.append(kw.get("position_ids"))
                c_arg = a[1]
                for lc in c_arg.layers:
                    if isinstance(lc, BatchQSAKVCache):
                        lc.offsets[0] += int(a[0].shape[1])
                return mx.zeros((1, int(a[0].shape[1]), cfg.hidden_size), dtype=mx.bfloat16)

            # Also keep `forward_verify_mtp` lightweight with `shared_prefix_len=5`.
            orig_verify = model.forward_verify_mtp

            def _spy_verify(ids_in: mx.array, cache_arg: Any, **_kw: Any):
                t_len = int(ids_in.shape[1])
                mixed = mx.zeros((1, t_len, cfg.hidden_size), dtype=mx.bfloat16)
                st = mx.zeros((1, t_len, cfg.hc_count * cfg.hidden_size), dtype=mx.bfloat16)
                am = mx.full((1, t_len), 15, dtype=mx.int32)

                class _FakeTx:
                    def commit(self, n_keep: int, _toks: Any = None) -> None:
                        for lc in cache_arg.layers:
                            if isinstance(lc, BatchQSAKVCache):
                                lc.offsets[0] += int(n_keep)

                    def rollback(self) -> None:
                        pass

                return (mixed, st), am, _FakeTx()

            monkeypatch.setattr(eng, "_decode", _spy_decode)
            monkeypatch.setattr(model, "forward_hidden", _spy_fwd)
            monkeypatch.setattr(model, "forward_verify_mtp", _spy_verify)

            b1_state = Qwen4B1State(
                doc_index=0,
                phase="answer",
                cache=c_br,
                next_position=next_pos,
                last_streams=last_s,
                context_ids=tuple(p_ids),
                output_ids=(),
                remaining_tokens=6,
                grammar=None,
                matcher=None,
                rng=np.random.default_rng(1),
                temperature=0.0,
                top_p=1.0,
                stop_ids=frozenset(),
                loop_abort=False,
                telemetry=None,
            )
            out_item = run_decode_mtp(
                eng,
                b1_state,
                draft_k=2,
                mtp_tracker=t_br,
                adaptive_circuit_breaker=True,
                breaker_config=breaker_cfg,
            )
            assert len(out_item.token_ids) == 6
            assert eng.last_mtp_stats is not None
            assert eng.last_mtp_stats["ordinary_steps"] >= 1
            if expect_fast_decode:
                assert len(decode_calls) >= 1
                assert fwd_pos_calls == []
            else:
                assert decode_calls == []
                assert len(fwd_pos_calls) >= 1
                assert all(pos is not None for pos in fwd_pos_calls)
            monkeypatch.setattr(eng, "_decode", orig_decode)
            monkeypatch.setattr(model, "forward_hidden", orig_fwd)
            monkeypatch.setattr(model, "forward_verify_mtp", orig_verify)
    finally:
        eng.close()


def test_fused_q6_topk_buckets_k_out_to_1_16_32(monkeypatch: pytest.MonkeyPatch) -> None:
    """P2-1: `_lm_head_topk_row_q6_g64` buckets `K_OUT` strictly into `{1, 16, 32}` and slices `[:eff_k]`."""
    seen_p1: list[int] = []
    seen_red: list[int] = []

    def _fake_p1_kernel(_h: int):
        def _call(*, inputs, template, grid, threadgroup, output_shapes, output_dtypes):
            tpl = dict(template)
            k_out = int(tpl["K_OUT"])
            seen_p1.append(k_out)
            tiles = int(output_shapes[0][0])
            keys = mx.zeros((tiles, k_out), dtype=mx.uint32)
            ids = mx.broadcast_to(mx.arange(k_out, dtype=mx.int32)[None, :], (tiles, k_out))
            return keys, ids

        return _call

    def _fake_red_kernel():
        def _call(*, inputs, template, grid, threadgroup, output_shapes, output_dtypes):
            tpl = dict(template)
            k_out = int(tpl["K_OUT"])
            assert int(tpl["CHUNKS_PER_SG"]) in (2, 4, 8)
            seen_red.append(k_out)
            n_tgs = int(output_shapes[0][0])
            keys = mx.zeros((n_tgs, k_out), dtype=mx.uint32)
            ids = mx.broadcast_to(mx.arange(k_out, dtype=mx.int32)[None, :], (n_tgs, k_out))
            return keys, ids

        return _call

    monkeypatch.setattr(head_mod, "_q6_g64_topk_pass1_kernel", _fake_p1_kernel)
    monkeypatch.setattr(head_mod, "_topk_reduce_kernel", _fake_red_kernel)

    # Single-tile (`head.size = 5 < k_out`) and multi-tile (`head.size = 130`).
    head_small = _make_q6_head(rows=64, in_dims=256, active_rows=5)
    head_multi = _make_q6_head(rows=130, in_dims=256)
    row = mx.zeros((256,), dtype=mx.bfloat16)

    out_small = head_mod._lm_head_topk_row_q6_g64(row, head_small, eff_k=5)
    assert out_small.shape == (5,)
    assert seen_p1[-1] == 16

    expected = {1: 1, 2: 16, 8: 16, 16: 16, 17: 32, 20: 32, 32: 32}
    for eff_k, bucket in expected.items():
        seen_p1.clear()
        seen_red.clear()
        out = head_mod._lm_head_topk_row_q6_g64(row, head_multi, eff_k=eff_k)
        assert out.shape == (eff_k,)
        assert seen_p1 == [bucket]
        assert seen_red == [bucket]


