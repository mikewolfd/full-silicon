"""Pure-CPU regression tests for Lane O (`fs-sv1g` Part B, `fs-mwzc` stream MTP, `fs-pcfv`, `fs-2bq2`)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from fast_qwen4 import _decode_kernels as b1
from fast_qwen4 import model as model_mod
from fast_qwen4.hc import Qwen4GatedResidual, hc_write
from fast_qwen4.model import Qwen4Config, Qwen4DecoderLayer, Qwen4LanguageModel
from fast_shared.gdn_cache import DeltaSlotCache
from test_fast_qwen4_tokenizer_cpu import toy_dir  # noqa: F401


@pytest.fixture(autouse=True)
def _cpu_device():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    mx.random.seed(20261215)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(prev)


def _make_q8_hc(
    hidden_size: int = 2048,
    hc_lowrank: int = 256,
    *,
    use_combine: bool = True,
    pack: bool = True,
    release_sources: bool = False,
) -> Qwen4GatedResidual:
    hc = Qwen4GatedResidual(
        hidden_size, hc_count=4, hc_lowrank=hc_lowrank, use_combine=use_combine
    )
    hc.set_dtype(mx.bfloat16)
    nn.quantize(hc, group_size=64, bits=8)
    if pack:
        hc.pack(release_sources=release_sources)
    return hc


def _make_quant_hc(
    hidden_size: int,
    hc_lowrank: int,
    *,
    down_bits: int,
    up_bits: int,
    use_combine: bool = True,
    pack: bool = True,
    release_sources: bool = False,
) -> Qwen4GatedResidual:
    hc = Qwen4GatedResidual(
        hidden_size, hc_count=4, hc_lowrank=hc_lowrank, use_combine=use_combine
    )
    hc.set_dtype(mx.bfloat16)
    hc.input_mix_weight_down = hc.input_mix_weight_down.to_quantized(
        group_size=64, bits=down_bits
    )
    hc.input_mix_weight_up = hc.input_mix_weight_up.to_quantized(
        group_size=64, bits=up_bits
    )
    if use_combine:
        hc.block_inject_weight = hc.block_inject_weight.to_quantized(
            group_size=64, bits=8
        )
    if pack:
        hc.pack(release_sources=release_sources)
    return hc


def _stub_b1_gate_model() -> Qwen4LanguageModel:
    """Build a lightweight 2-layer `Qwen4LanguageModel` with real 2048-dim `mHC` modules."""
    cfg = Qwen4Config(
        vocab_size=32,
        hidden_size=2048,
        num_hidden_layers=2,
        layer_types=["linear_attention", "qwen_sparse_attention"],
        ple_layer_ids=[2],
        hc_count=4,
        hc_lowrank=256,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=256,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        num_experts=8,
        num_experts_per_tok=8,
        output_gate_type="sigmoid",
    )
    m = Qwen4LanguageModel.__new__(Qwen4LanguageModel)
    nn.Module.__init__(m)
    m.config = cfg
    emb = nn.Embedding(16, 2048)
    emb.set_dtype(mx.bfloat16)
    m.embed_tokens = emb

    class _StubLayer(nn.Module):
        def __init__(self, *, is_linear: bool, ple: Any) -> None:
            super().__init__()
            self.is_linear = is_linear
            self.ple = ple
            attn = SimpleNamespace(_packed=object(), pack=lambda release_sources=False: attn)
            if is_linear:
                self.linear_attn = attn
            else:
                self.self_attn = attn
            self.mlp = SimpleNamespace(
                shared_expert=SimpleNamespace(_packed=object()),
                pack=lambda release_sources=False: None,
            )
            self.attn_hyper_connection = _make_q8_hc(2048, 256)
            self.mlp_hyper_connection = _make_q8_hc(2048, 256)

        def pack(self, *, release_sources: bool = False):
            self.attn_hyper_connection.pack(release_sources=release_sources)
            self.mlp_hyper_connection.pack(release_sources=release_sources)
            return self

    m.layers = [
        _StubLayer(is_linear=True, ple=None),
        _StubLayer(is_linear=False, ple=SimpleNamespace(pack=lambda release_sources=False: None)),
    ]
    m.hyper_connection_mixer = _make_q8_hc(2048, 256, use_combine=False)
    m._fast_b1_weights = None
    m._fast_b1_hc = None
    return m


def test_sv1g_part_b_per_layer_supports_hc_decoupling_and_invalidation_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`fs-sv1g` Part B: `< Q8` or unpacked `mHC` on one layer/mixer never disables fast-b1 model-wide."""
    model = _stub_b1_gate_model()
    cache_ok = SimpleNamespace(
        layers=[
            DeltaSlotCache("fp32", layer_idx=0, eff_state_mode="fp32"),
            SimpleNamespace(b_slots=1, kv_mode="q4_quarot", dtype=mx.bfloat16),
        ],
        ple_states={},
    )
    cache_b2 = SimpleNamespace(
        layers=[
            DeltaSlotCache("fp32", layer_idx=0, eff_state_mode="fp32"),
            SimpleNamespace(b_slots=2, kv_mode="q4_quarot", dtype=mx.bfloat16),
        ],
        ple_states={},
    )

    def _check(cache: Any) -> bool:
        with monkeypatch.context() as mp:
            mp.setattr(mx, "default_device", lambda: mx.gpu)
            mp.setattr(mx.metal, "is_available", lambda: True)
            return bool(model.can_use_fast_b1_decode(cache))

    # CPU device without Metal stays False.
    assert model.can_use_fast_b1_decode(cache_ok) is False
    assert _check(cache_ok) is True
    assert model._fast_b1_weights is True
    assert model._fast_b1_hc == (((True, True), (True, True)), True)
    assert _check(cache_b2) is False

    # Downgrade layer 1 attn_hc (up stem Q6_g64) and pack -> only that stem turns False.
    model.layers[1].attn_hyper_connection = _make_quant_hc(
        2048, 256, down_bits=8, up_bits=6, pack=False
    )
    assert not b1.supports_hc(model.layers[1].attn_hyper_connection)
    model.pack()
    assert model._fast_b1_weights is None and model._fast_b1_hc is None
    assert _check(cache_ok) is True
    assert model._fast_b1_hc == (((True, True), (False, True)), True)

    # Downgrade layer 0 mlp_hc to Q4_g64 (release_sources=True) and final mixer to Q6_g64.
    model.layers[0].mlp_hyper_connection = _make_quant_hc(
        2048, 256, down_bits=4, up_bits=4, release_sources=True
    )
    model.hyper_connection_mixer = _make_quant_hc(
        2048, 256, down_bits=6, up_bits=6, use_combine=False
    )
    model._fast_b1_weights = None
    assert _check(cache_ok) is True
    assert model._fast_b1_hc == (((True, False), (False, True)), False)

    # Even when every HC is unsupported (e.g. unpacked or Q6), fast-b1 stays active.
    model.layers[0].attn_hyper_connection._packed = None
    model.layers[1].mlp_hyper_connection = _make_quant_hc(
        2048, 256, down_bits=6, up_bits=6
    )
    model._fast_b1_weights = None
    assert _check(cache_ok) is True
    assert model._fast_b1_hc == (((False, False), (False, False)), False)

    # Non-HC invariants still gate fast-b1 cleanly off.
    orig_packed = model.layers[1].self_attn._packed
    model.layers[1].self_attn._packed = None
    model._fast_b1_weights = None
    assert _check(cache_ok) is False and model._fast_b1_hc is None
    model.layers[1].self_attn._packed = orig_packed

    model.layers[0].ple = object()
    model._fast_b1_weights = None
    assert _check(cache_ok) is False
    model.layers[0].ple = None

    model.embed_tokens.set_dtype(mx.float32)  # guard: allow-fp32
    model._fast_b1_weights = None
    assert _check(cache_ok) is False


def test_sv1g_part_b_decode_b1_dispatch_and_zero_ulp_parity_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Q8 `mHC` uses `b1.hc_mix` while `< Q8`/unpacked falls back to `mix_from_normed` at 0.0 ULP."""
    cfg = Qwen4Config(
        vocab_size=32,
        hidden_size=64,
        num_hidden_layers=2,
        layer_types=["linear_attention", "linear_attention"],
        ple_layer_ids=[],
        hc_count=4,
        hc_lowrank=64,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        indexer_head_dim=32,
        indexer_n_heads=2,
        indexer_budget=16,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
    )
    layer0 = Qwen4DecoderLayer(cfg, 0, enable_ple=False)
    layer1 = Qwen4DecoderLayer(cfg, 1, enable_ple=False)
    layer0.set_dtype(mx.bfloat16)
    layer1.set_dtype(mx.bfloat16)

    # Layer 0: both HCs are Q8_g64 (supported). Layer 1: attn up-only Q6_g64, mlp Q4_g64 released.
    layer0.attn_hyper_connection = _make_q8_hc(64, 64)
    layer0.mlp_hyper_connection = _make_q8_hc(64, 64)
    layer1.attn_hyper_connection = _make_quant_hc(64, 64, down_bits=8, up_bits=6)
    layer1.mlp_hyper_connection = _make_quant_hc(
        64, 64, down_bits=4, up_bits=4, release_sources=True
    )
    mixer = _make_quant_hc(64, 64, down_bits=6, up_bits=6, use_combine=False, pack=False)

    assert b1.supports_hc(layer0.attn_hyper_connection)
    assert b1.supports_hc(layer0.mlp_hyper_connection)
    assert not b1.supports_hc(layer1.attn_hyper_connection)
    assert not b1.supports_hc(layer1.mlp_hyper_connection)
    assert layer1.mlp_hyper_connection.input_mix_weight_down is None
    assert not b1.supports_hc(mixer)

    fast_attn_flags: list[tuple[int, bool]] = []
    for li, layer in enumerate((layer0, layer1)):
        def _make_stub_attn(idx: int):
            def _attn(x, _cache=None, *, fast_b1: bool = False, **_kw):
                fast_attn_flags.append((idx, bool(fast_b1)))
                return x * mx.array(0.75, dtype=x.dtype)
            return _attn

        layer.linear_attn = _make_stub_attn(li)  # type: ignore[assignment]

    model = Qwen4LanguageModel.__new__(Qwen4LanguageModel)
    nn.Module.__init__(model)
    model.config = cfg
    model.embed_tokens = nn.Embedding(32, 64)
    model.embed_tokens.set_dtype(mx.bfloat16)
    model.layers = [layer0, layer1]
    model.hyper_connection_mixer = mixer
    model.ple_embeddings = {}
    model._fast_b1_weights = True
    model._fast_b1_hc = (
        (
            (True, True),
            (False, False),
        ),
        False,
    )

    # Exact reference on standard Python/MLX path.
    toks = mx.array([[3]], dtype=mx.int32)
    h_ref = mx.tile(model.embed_tokens(toks), (1, 1, cfg.hc_count))
    h_ref = layer0(h_ref, None)
    h_ref = layer1(h_ref, None)
    mixed_ref = mixer(h_ref)
    mx.eval(h_ref, mixed_ref)  # guard: allow-eval

    # Stub Metal-only epilogue kernels with their exact MLX equivalents on CPU and trace HC dispatch.
    fast_hc_calls: list[int] = []
    fallback_hc_calls: list[int] = []

    def _spy_hc_mix(hc: Qwen4GatedResidual, normed: mx.array):
        assert b1.supports_hc(hc), "b1.hc_mix must never be called on unsupported mHC"
        fast_hc_calls.append(id(hc))
        res = orig_mix(hc, normed)
        return res if hc.use_combine else (res, mx.zeros((1, 1, 4), dtype=normed.dtype))

    orig_mix = Qwen4GatedResidual.mix_from_normed

    def _spy_mix_from_normed(self_hc: Qwen4GatedResidual, normed: mx.array, *, exact: bool = False):
        fallback_hc_calls.append(id(self_hc))
        return orig_mix(self_hc, normed, exact=exact)

    def _ref_moe_write_norm(h, y, scores, shared, shared_gate, gates, next_norm):
        routed = (y * scores[..., None]).sum(axis=-2)
        mlp_out = (routed + shared * shared_gate).reshape(h.shape[0], h.shape[1], -1)
        written = hc_write(h, mlp_out, gates)
        return written, next_norm(written)

    monkeypatch.setattr(model_mod.b1, "hc_norm", lambda h, norm: norm(h))
    monkeypatch.setattr(model_mod.b1, "hc_mix", _spy_hc_mix)
    monkeypatch.setattr(
        model_mod.b1,
        "hc_write_norm",
        lambda h, branch, gates, norm: (w := hc_write(h, branch, gates), norm(w)),
    )
    monkeypatch.setattr(model_mod.b1, "moe_write_norm", _ref_moe_write_norm)
    monkeypatch.setattr(Qwen4GatedResidual, "mix_from_normed", _spy_mix_from_normed)

    cache = SimpleNamespace(layers=[None, None], ple_states={})
    for cached_mode in (True, False):
        fast_hc_calls.clear()
        fallback_hc_calls.clear()
        fast_attn_flags.clear()
        if not cached_mode:
            model._fast_b1_weights = None
        first = model.start_decode_b1(toks, cache)
        mixed_got, h_got = model.finish_decode_b1(
            first, cache, np.asarray([[3]], dtype=np.int32), return_streams=True
        )
        mx.eval(mixed_got, h_got)  # guard: allow-eval

        assert fast_hc_calls == [id(layer0.attn_hyper_connection), id(layer0.mlp_hyper_connection)]
        assert fallback_hc_calls == [
            id(layer1.attn_hyper_connection),
            id(layer1.mlp_hyper_connection),
            id(mixer),
        ]
        # Both layers stay on fast_b1=True attention even when layer 1 HCs fall back.
        assert fast_attn_flags == [(0, True), (1, True)]
        assert bool(mx.array_equal(h_got, h_ref).item())
        assert bool(mx.array_equal(mixed_got, mixed_ref).item())

    # Direct `finish_decode_b1` with `normed=None` computes final norm cleanly and returns `mixed`.
    model.layers = [layer0]
    for q8_mixer in (False, True):
        if q8_mixer:
            model.hyper_connection_mixer = _make_q8_hc(64, 64, use_combine=False)
            model._fast_b1_weights = True
            model._fast_b1_hc = (((True, True),), True)
            expected = model.hyper_connection_mixer(h_ref)
        else:
            model.hyper_connection_mixer = mixer
            model._fast_b1_weights = True
            model._fast_b1_hc = (((True, True),), False)
            expected = mixed_ref
        fast_hc_calls.clear()
        fallback_hc_calls.clear()
        mixed_only = model.finish_decode_b1(
            (h_ref, None),
            SimpleNamespace(layers=[None], ple_states={}),
            np.asarray([[3]], dtype=np.int32),
            return_streams=False,
        )
        mx.eval(mixed_only, expected)  # guard: allow-eval
        assert mixed_only.shape == expected.shape
        assert bool(mx.array_equal(mixed_only, expected).item())
        if q8_mixer:
            assert fast_hc_calls == [id(model.hyper_connection_mixer)] and fallback_hc_calls == []
        else:
            assert fast_hc_calls == [] and fallback_hc_calls == [id(mixer)]


def _mini_mtp_cfg(vocab_size: int) -> Qwen4Config:
    return Qwen4Config(
        hidden_size=128,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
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
        indexer_head_dim=128,
        indexer_budget=256,
        indexer_compress_ratio=4,
        hc_count=4,
        hc_lowrank=16,
        vocab_size=vocab_size,
        eos_token_id=vocab_size - 1,
        bos_token_id=0,
    )


def test_mwzc_generate_chat_stream_mtp_gate_plumbing_and_release_cpu(
    monkeypatch: pytest.MonkeyPatch,
    toy_dir: Any,  # noqa: F811
) -> None:
    """`fs-mwzc`: `generate_chat_stream` checks Two-Cap pre-cache, forwards cache kwargs, and releases pooled BF16."""
    from fast_qwen4 import FastQwen4Engine, Qwen4Tokenizer
    from fast_qwen4 import mtp as mtp_mod
    from fast_qwen4 import qsa as qsa_mod
    from fast_qwen4.mtp import MAX_MTP_DRAFT_K, clear_mtp_probe_cache

    clear_mtp_probe_cache()
    monkeypatch.setattr(qsa_mod, "_has_32b_metal_backend", lambda: True)
    tok = Qwen4Tokenizer(toy_dir)
    cfg = _mini_mtp_cfg(vocab_size=max(64, tok.vocab_size))
    model = Qwen4LanguageModel(cfg, load_mtp=True)
    model.apply(lambda w: w.astype(mx.bfloat16))
    with FastQwen4Engine(
        model=model,
        tokenizer=tok,
        load_mtp=True,
        kv_mode="q4_quarot",
        indexer_mode="rb2_112_32b",
        indexer_transient_bf16_prefill=True,
        prefill_chunk_size=16,
    ) as eng:
        eng.stop_ids = frozenset()
        events: list[str] = []
        seen_trackers: list[Any] = []
        release_calls: list[int] = []
        orig_check = mtp_mod.check_mtp_two_cap
        orig_make_cache = eng._make_b1_cache
        orig_tracker = mtp_mod._MtpDraftTracker
        orig_prefill_streams = eng._prefill_with_streams
        orig_iter_mtp = mtp_mod._iter_decode_mtp

        def _spy_check(*args: Any, **kwargs: Any):
            events.append("check_mtp_two_cap")
            return orig_check(*args, **kwargs)

        def _spy_make_cache(*args: Any, **kwargs: Any):
            events.append("make_b1_cache")
            return orig_make_cache(*args, **kwargs)

        def _spy_prefill_streams(*args: Any, **kwargs: Any):
            events.append("prefill_with_streams")
            return orig_prefill_streams(*args, **kwargs)

        def _spy_iter_mtp(*args: Any, **kwargs: Any):
            events.append("iter_decode_mtp")
            return orig_iter_mtp(*args, **kwargs)

        def _spy_tracker(*args: Any, **kwargs: Any):
            events.append("make_tracker")
            tr = orig_tracker(*args, **kwargs)
            orig_rel = tr.release_prefill_pooled_bf16

            def _spy_rel() -> int:
                events.append("release_prefill_pooled_bf16")
                freed = orig_rel()
                release_calls.append(freed)
                return freed

            tr.release_prefill_pooled_bf16 = _spy_rel  # type: ignore[method-assign]
            seen_trackers.append(tr)
            return tr

        monkeypatch.setattr(mtp_mod, "check_mtp_two_cap", _spy_check)
        monkeypatch.setattr(eng, "_make_b1_cache", _spy_make_cache)
        monkeypatch.setattr(eng, "_prefill_with_streams", _spy_prefill_streams)
        monkeypatch.setattr(mtp_mod, "_iter_decode_mtp", _spy_iter_mtp)
        monkeypatch.setattr(mtp_mod, "_MtpDraftTracker", _spy_tracker)

        messages = [{"role": "user", "content": "hello world"}]
        # 1. Under Two-Cap -> Two-Cap runs BEFORE _make_b1_cache, tracker mirrors q4_quarot + rb2_112_32b, and releases pooled BF16 post-prefill.
        monkeypatch.setattr(mtp_mod, "host_phys_memory_bytes", lambda default=0: 48 << 30)
        monkeypatch.setattr(mtp_mod, "_current_metal_active_bytes", lambda: 0)
        chunks_mtp = list(
            eng.generate_chat_stream(
                messages,
                max_tokens=4,
                temperature=0.0,
                speculative=True,
                enable_thinking=False,
                use_chat_template=False,
                loop_abort=False,
            )
        )
        assert events[:6] == [
            "check_mtp_two_cap",
            "make_b1_cache",
            "make_tracker",
            "prefill_with_streams",
            "release_prefill_pooled_bf16",
            "iter_decode_mtp",
        ]
        assert len(seen_trackers) == 1
        assert len(release_calls) >= 1
        prompt_tokens = int(chunks_mtp[-1]["prompt_tokens"])
        assert seen_trackers[0].cache.kv_mode == "q4_quarot"
        assert seen_trackers[0].cache.indexer_mode == "rb2_112_32b"
        assert seen_trackers[0].cache.pooled_keys.shape == (1, 0, 128)
        assert seen_trackers[0].cache.cap == prompt_tokens + 4 + MAX_MTP_DRAFT_K + 4
        assert eng.last_mtp_stats is not None

        # 2. Above Two-Cap -> tracker is NOT allocated, falls back to exact greedy AR stream.
        events.clear()
        seen_trackers.clear()
        release_calls.clear()
        monkeypatch.setattr(mtp_mod, "host_phys_memory_bytes", lambda default=0: 8 << 30)
        monkeypatch.setattr(mtp_mod, "_current_metal_active_bytes", lambda: 6_184_752_906)
        chunks_gated = list(
            eng.generate_chat_stream(
                messages,
                max_tokens=4,
                temperature=0.0,
                speculative=True,
                enable_thinking=False,
                use_chat_template=False,
                loop_abort=False,
            )
        )
        assert events == ["check_mtp_two_cap", "make_b1_cache"]
        assert seen_trackers == []
        assert release_calls == []
        assert eng.last_mtp_stats is None
        text_mtp = "".join(c.get("content", "") for c in chunks_mtp)
        text_gated = "".join(c.get("content", "") for c in chunks_gated)
        assert text_gated == text_mtp
        assert chunks_gated[-1] == chunks_mtp[-1]
    clear_mtp_probe_cache()
