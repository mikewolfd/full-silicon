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


def test_pcfv_prefix_disk_budget_auto_buckets_overrides_and_cli_cpu(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`fs-pcfv` / `fs-8vbi` Part B: default `'auto'` maps <=24 GiB->4096 and >=36 GiB->8192 `mlx`-free."""
    import inspect
    import os
    import subprocess
    import sys

    from fast_qwen4 import FastQwen4Engine
    from fast_qwen4 import cli as q4_cli
    from fast_qwen4 import engine as engine_mod
    from fast_qwen4 import paths as paths_mod
    from fast_qwen4 import server as srv_mod
    from fast_qwen4.engine import (
        _DEFAULT_PREFIX_DISK_BUDGET_LOW_RAM_MB,
        _DEFAULT_PREFIX_DISK_BUDGET_MB,
        resolve_prefix_disk_budget_mb,
    )
    from fast_shared.idle_evict import SubprocessIdleEngineManager

    assert resolve_prefix_disk_budget_mb is paths_mod.resolve_prefix_disk_budget_mb
    assert _DEFAULT_PREFIX_DISK_BUDGET_LOW_RAM_MB == 4096
    assert _DEFAULT_PREFIX_DISK_BUDGET_MB == 8192

    sig_resolve = inspect.signature(resolve_prefix_disk_budget_mb)
    assert sig_resolve.parameters["prefix_disk_budget_mb"].default == "auto"
    sig = inspect.signature(FastQwen4Engine.__init__)
    assert sig.parameters["prefix_disk_budget_mb"].default == "auto"
    assert sig.parameters["prefill_chunk_size"].default == "auto"

    # Host bucket sweep (decimal & binary + unknown 0): default 'auto' resolves 4096 (<=24 GiB) / 8192 (>=36 GiB).
    for host_bytes, exp_auto_budget, exp_chunk in (
        (0, 4096, 512),
        (8_000_000_000, 4096, 256),
        (8 << 30, 4096, 256),
        (16_000_000_000, 4096, 256),
        (16 << 30, 4096, 256),
        (24_000_000_000, 4096, 512),
        (24 << 30, 4096, 512),
        (36_000_000_000, 8192, 512),
        (36 << 30, 8192, 512),
        (48_000_000_000, 8192, 512),
        (48 << 30, 8192, 512),
    ):
        assert resolve_prefix_disk_budget_mb(host_bytes=host_bytes) == exp_auto_budget
        assert resolve_prefix_disk_budget_mb("auto", host_bytes=host_bytes) == exp_auto_budget
        assert resolve_prefix_disk_budget_mb(" AUTO ", host_bytes=host_bytes) == exp_auto_budget
        monkeypatch.setattr(engine_mod, "_metal_active", lambda: False)
        monkeypatch.setattr(engine_mod, "host_phys_memory_bytes", lambda **_kw: host_bytes)
        monkeypatch.setattr(paths_mod, "host_phys_memory_bytes", lambda **_kw: host_bytes)
        assert resolve_prefix_disk_budget_mb() == exp_auto_budget
        stub_model = SimpleNamespace(
            config=SimpleNamespace(hidden_size=2048, vocab_size=32, layer_types=[], eos_id=0),
            lm_head=None,
            _cold_lm_head=None,
            ple_embeddings={},
            layers=[],
            sample_indices=None,
            active_vocab_size=32,
            close=lambda: None,
        )
        stub_tok = SimpleNamespace(eos_token_id=0, endoftext_id=1, mapped_vocab_size=32)
        with FastQwen4Engine(model=stub_model, tokenizer=stub_tok, prefix_cache_mb=0) as eng:
            assert eng.prefix_disk_budget_mb == exp_auto_budget
            assert eng.prefill_chunk_size == exp_chunk
        with FastQwen4Engine(
            model=stub_model,
            tokenizer=stub_tok,
            prefix_cache_mb=0,
            prefix_disk_budget_mb="auto",
        ) as eng_auto_b:
            assert eng_auto_b.prefix_disk_budget_mb == exp_auto_budget
            assert eng_auto_b.prefill_chunk_size == exp_chunk
        with FastQwen4Engine(
            model=stub_model,
            tokenizer=stub_tok,
            prefix_cache_mb=0,
            prefix_disk_budget_mb=2048,
        ) as eng_fixed:
            assert eng_fixed.prefix_disk_budget_mb == 2048

    # Explicit overrides (including 0 = disabled writes, np.integer) preserved verbatim; invalid rejected.
    for val in (0, 64, 2048, 16384, np.int64(4096)):
        assert resolve_prefix_disk_budget_mb(val, host_bytes=48 << 30) == int(val)
        assert resolve_prefix_disk_budget_mb(val, host_bytes=24 << 30) == int(val)
        assert resolve_prefix_disk_budget_mb(val, host_bytes=16 << 30) == int(val)
    for bad in (-1, True, False, np.bool_(True), np.bool_(False), 1.5, "fast", None, "2048"):
        with pytest.raises(ValueError, match="prefix_disk_budget_mb"):
            resolve_prefix_disk_budget_mb(bad)  # type: ignore[arg-type]
    for bad_host in (True, False, np.bool_(True), np.bool_(False), -1, 1.5, "48"):
        with pytest.raises(ValueError, match="host_bytes"):
            resolve_prefix_disk_budget_mb("auto", host_bytes=bad_host)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="host_bytes"):
            resolve_prefix_disk_budget_mb(2048, host_bytes=bad_host)  # type: ignore[arg-type]

    monkeypatch.setattr(engine_mod, "_metal_active", lambda: False)
    stub_m = SimpleNamespace(
        config=SimpleNamespace(hidden_size=2048, vocab_size=32, layer_types=[], eos_id=0),
        lm_head=None,
        _cold_lm_head=None,
        ple_embeddings={},
        layers=[],
        sample_indices=None,
        active_vocab_size=32,
        close=lambda: None,
    )
    stub_t = SimpleNamespace(eos_token_id=0, endoftext_id=1, mapped_vocab_size=32)

    # Simulated 16 GiB, 24 GiB, and 48 GiB hosts for default engine disk_byte_budget.
    for host_gib, exp_mb in ((16, 4096), (24, 4096), (48, 8192)):
        monkeypatch.setattr(engine_mod, "host_phys_memory_bytes", lambda _g=host_gib, **_kw: _g << 30)
        monkeypatch.setattr(paths_mod, "host_phys_memory_bytes", lambda _g=host_gib, **_kw: _g << 30)
        with FastQwen4Engine(
            model=stub_m,
            tokenizer=stub_t,
            prefix_disk_dir=tmp_path / f"default_{host_gib}g",
        ) as eng_def:
            assert eng_def.prefix_disk_budget_mb == exp_mb
            assert eng_def.prefix_disk_store is not None
            assert eng_def.prefix_disk_store.disk_byte_budget == exp_mb << 20

    monkeypatch.setattr(engine_mod, "host_phys_memory_bytes", lambda **_kw: 48 << 30)
    monkeypatch.setattr(paths_mod, "host_phys_memory_bytes", lambda **_kw: 48 << 30)
    with FastQwen4Engine(
        model=stub_m,
        tokenizer=stub_t,
        prefix_disk_dir=tmp_path / "zero_budget",
        prefix_disk_budget_mb=0,
    ) as eng_zero:
        assert eng_zero.prefix_disk_budget_mb == 0
        assert eng_zero.prefix_disk_store is not None
        assert eng_zero.prefix_disk_store.disk_byte_budget == 0

    with FastQwen4Engine(
        model=stub_m,
        tokenizer=stub_t,
        prefix_disk_dir=tmp_path / "explicit_2048",
        prefix_disk_budget_mb=2048,
    ) as eng_2048:
        assert eng_2048.prefix_disk_budget_mb == 2048
        assert eng_2048.prefix_disk_store is not None
        assert eng_2048.prefix_disk_store.disk_byte_budget == 2048 << 20

    # CLI defaults to "auto" across subcommands and resolves 4096 (16/24 GiB) or 8192 (48 GiB) via mlx-free paths helper.
    parser = q4_cli.build_parser()
    disk_dir = tmp_path / "cli_auto_disk"
    for argv in (
        ["generate", "--prefix-disk-dir", str(disk_dir), "hello"],
        ["chat", "--prefix-disk-dir", str(disk_dir), "hello"],
        ["extract-parquet", "--prefix-disk-dir", str(disk_dir), "--input", "in.parquet", "--output", "out.parquet"],
        ["extract-jsonl", "--prefix-disk-dir", str(disk_dir), "--input", "in.jsonl", "--output", "out.jsonl"],
        ["serve", "--prefix-disk-dir", str(disk_dir)],
        ["bench", "--prefix-disk-dir", str(disk_dir)],
    ):
        args_sub = parser.parse_args(argv)
        assert args_sub.prefix_disk_budget_mb == "auto"

    args_def = parser.parse_args(["serve", "--prefix-disk-dir", str(disk_dir)])
    assert args_def.prefix_disk_budget_mb == "auto"
    for host_gib, exp_mb in ((16, 4096), (24, 4096), (48, 8192)):
        monkeypatch.setattr(paths_mod, "host_phys_memory_bytes", lambda _g=host_gib, **_kw: _g << 30)
        assert q4_cli._engine_kwargs(args_def, profile="interactive")["prefix_disk_budget_mb"] == exp_mb
        assert f"budget_mb={exp_mb}," in q4_cli._format_prefix_disk_status(args_def)

    for raw_arg, exp_parsed, exp_resolved in (
        ("auto", "auto", 8192),
        (" AUTO ", "auto", 8192),
        ("0", 0, 0),
        ("2048", 2048, 2048),
        ("8192", 8192, 8192),
    ):
        monkeypatch.setattr(paths_mod, "host_phys_memory_bytes", lambda **_kw: 48 << 30)
        args_v = parser.parse_args(
            ["serve", "--prefix-disk-dir", str(disk_dir), "--prefix-disk-budget-mb", raw_arg]
        )
        assert args_v.prefix_disk_budget_mb == exp_parsed
        assert q4_cli._engine_kwargs(args_v, profile="interactive")["prefix_disk_budget_mb"] == exp_resolved

    for bad_cli in ("-1", "bogus", "1.5"):
        with pytest.raises(SystemExit):
            parser.parse_args(["serve", "--prefix-disk-budget-mb", bad_cli])
    bad_ns = parser.parse_args(["serve", "--prefix-disk-dir", str(disk_dir)])
    bad_ns.prefix_disk_budget_mb = -5
    with pytest.raises(ValueError, match="prefix-disk-budget-mb"):
        q4_cli._validate_common_args(bad_ns)

    # serve --idle-unload-sec receives resolved int (4096 default on 16/24 GiB, 8192 on 48 GiB, explicit overrides).
    seen_engines: list[Any] = []

    class _SpySrv:
        def __init__(self, eng: Any, **kw: Any) -> None:
            seen_engines.append(eng)
            self.host = kw.get("host", "127.0.0.1")
            self.port = kw.get("port", 8080)
            self.adapter = SimpleNamespace(model_name="fast-qwen4")

        def serve_forever(self) -> None:
            raise KeyboardInterrupt

        def close(self) -> None:
            pass

    monkeypatch.setattr(srv_mod, "FastQwen4Server", _SpySrv)
    for host_gib, extra, exp_mb in (
        (16, [], 4096),
        (24, [], 4096),
        (48, [], 8192),
        (24, ["--prefix-disk-budget-mb", "auto"], 4096),
        (48, ["--prefix-disk-budget-mb", "auto"], 8192),
        (48, ["--prefix-disk-budget-mb", "2048"], 2048),
    ):
        monkeypatch.setattr(paths_mod, "host_phys_memory_bytes", lambda _g=host_gib, **_kw: _g << 30)
        args_idle = parser.parse_args(
            ["serve", "--idle-unload-sec", "30", "--prefix-disk-dir", str(disk_dir), *extra]
        )
        assert q4_cli._cmd_serve(args_idle, parser) == 0
        out = capsys.readouterr().out
        assert f"budget_mb={exp_mb}," in out
        mgr = seen_engines[-1]
        assert isinstance(mgr, SubprocessIdleEngineManager)
        assert mgr._prefix_disk_budget_mb == exp_mb
        assert mgr._factory_kwargs["prefix_disk_budget_mb"] == exp_mb

    # Subprocess check: bare `fast_qwen4.paths` & supervisor CLI parsing/validation/kwargs keep `mlx` and `numpy` out of `sys.modules`.
    probe_dir = str(tmp_path / "mlx_free_probe")
    code = (
        "import sys\n"
        "from fast_qwen4 import paths as q4_paths\n"
        "assert q4_paths.resolve_prefix_disk_budget_mb(host_bytes=16 << 30) == 4096\n"
        "assert q4_paths.resolve_prefix_disk_budget_mb(host_bytes=24 << 30) == 4096\n"
        "assert q4_paths.resolve_prefix_disk_budget_mb(host_bytes=48 << 30) == 8192\n"
        "assert 'mlx' not in sys.modules and not any(k.startswith('mlx.') for k in sys.modules)\n"
        "assert 'numpy' not in sys.modules\n"
        "from fast_qwen4 import cli\n"
        "p = cli.build_parser()\n"
        f"base = ['serve', '--prefix-disk-dir', {probe_dir!r}, '--idle-unload-sec', '30', '--rolling-sse']\n"
        "for extra in ([], ['--prefix-disk-budget-mb', 'auto'], ['--prefix-disk-budget-mb', '0'], ['--prefix-disk-budget-mb', '4096']):\n"
        "    args = p.parse_args(base + extra)\n"
        "    cli._validate_common_args(args)\n"
        "    kw = cli._engine_kwargs(args, profile='interactive')\n"
        "    assert isinstance(kw['prefix_disk_budget_mb'], int)\n"
        "    assert 'budget_mb=' in cli._format_prefix_disk_status(args)\n"
        "assert 'mlx' not in sys.modules and not any(k.startswith('mlx.') for k in sys.modules)\n"
        "assert 'numpy' not in sys.modules\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=dict(os.environ),
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_pcfv_prefix_disk_snapshot_budget_warning_cpu(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    """`fs-pcfv`: warn clearly when estimated/flushed prefix bytes exceed `prefix_disk_budget_mb`."""
    import warnings

    from fast_qwen4 import FastQwen4Engine
    from fast_qwen4 import engine as engine_mod

    full_cfg = Qwen4Config(
        num_hidden_layers=40,
        layer_types=["linear_attention"] * 30 + ["full_attention"] * 10,
        num_key_value_heads=2,
        head_dim=256,
        indexer_head_dim=128,
        indexer_compress_ratio=4,
        linear_num_value_heads=32,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
    )
    stub_m = SimpleNamespace(
        config=full_cfg,
        lm_head=None,
        _cold_lm_head=None,
        ple_embeddings={},
        layers=[],
        sample_indices=None,
        active_vocab_size=32,
        _activation_dtype=lambda: mx.bfloat16,
        close=lambda: None,
    )
    stub_t = SimpleNamespace(eos_token_id=0, endoftext_id=1, mapped_vocab_size=32)
    monkeypatch.setattr(engine_mod, "_metal_active", lambda: True)
    monkeypatch.setattr(engine_mod, "host_phys_memory_bytes", lambda **_kw: 48 << 30)

    # 1. Explicit 2048 MiB warns on 512K (~3.3 GiB incl. transient BF16 pooled_keys), deduplicates, warns again on 1M.
    with FastQwen4Engine(
        model=stub_m,
        tokenizer=stub_t,
        kv_mode="q4_quarot",
        indexer_mode="rb2_112_32b",
        indexer_transient_bf16_prefill=True,
        prefix_disk_dir=tmp_path / "warn_2048",
        prefix_disk_budget_mb=2048,
    ) as eng:
        est_512k_tr = eng._estimate_prefix_snapshot_bytes(524_288, b_slots=1)
        assert (2048 << 20) < est_512k_tr < (4096 << 20)
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            assert eng._warn_if_prefix_snapshot_exceeds_budget(524_288) is True
            assert eng._warn_if_prefix_snapshot_exceeds_budget(524_288) is False
            assert eng._warn_if_prefix_snapshot_exceeds_budget(1_048_576) is True
        assert len(rec) == 2
        assert "prefix_disk_budget_mb=2048" in str(rec[0].message)
        assert "524288" in str(rec[0].message)
        assert "use 'auto' or >=" in str(rec[0].message)
        assert "1048576" in str(rec[1].message)
        # Below min_disk_tokens -> no warning.
        with warnings.catch_warnings(record=True) as rec_short:
            warnings.simplefilter("always")
            assert eng._warn_if_prefix_snapshot_exceeds_budget(1024) is False
        assert rec_short == []

    # 2. Transient BF16 pooled_keys counted at B=1, and B>=2 with 'auto' resolves BF16 indexer (not 32B).
    with FastQwen4Engine(
        model=stub_m,
        tokenizer=stub_t,
        kv_mode="auto",
        indexer_mode="auto",
        indexer_transient_bf16_prefill=False,
        prefix_disk_dir=tmp_path / "notr",
    ) as eng_notr:
        est_b1_notr = eng_notr._estimate_prefix_snapshot_bytes(524_288, b_slots=1)
        est_b2_auto = eng_notr._estimate_prefix_snapshot_bytes(524_288, b_slots=2)
        expected_pooled_bf16 = 10 * (524_288 // 4) * 128 * 2
        expected_idx_32b = 10 * (524_288 // 4) * 32
        assert est_512k_tr - est_b1_notr == expected_pooled_bf16
        assert est_b2_auto - est_b1_notr == expected_pooled_bf16 - expected_idx_32b
        # mode_capacity crossing 8K+ shifts kv_mode from bf16 to q4_quarot when prompt is just below threshold.
        est_short_mode = eng_notr._estimate_prefix_snapshot_bytes(4096, b_slots=1, mode_capacity=4096)
        est_long_mode = eng_notr._estimate_prefix_snapshot_bytes(4096, b_slots=1, mode_capacity=32_768)
        assert est_long_mode < est_short_mode

    # 3. Omit `'auto'` suggestion when already `'auto'` or when required MiB exceeds the host's `'auto'` budget (16/24 GiB).
    for host_gib in (16, 24):
        monkeypatch.setattr(engine_mod, "host_phys_memory_bytes", lambda _g=host_gib, **_kw: _g << 30)
        for tag, budget_arg in ((f"fixed_{host_gib}g", 2048), (f"auto_{host_gib}g", "auto")):
            with FastQwen4Engine(
                model=stub_m,
                tokenizer=stub_t,
                kv_mode="q4_quarot",
                indexer_mode="rb2_112_32b",
                prefix_disk_dir=tmp_path / tag,
                prefix_disk_budget_mb=budget_arg,
            ) as eng_low:
                with warnings.catch_warnings(record=True) as rec_1m:
                    warnings.simplefilter("always")
                    assert eng_low._warn_if_prefix_snapshot_exceeds_budget(1_048_576) is True
                assert len(rec_1m) == 1
                msg_1m = str(rec_1m[0].message)
                assert "'auto'" not in msg_1m and "use >= " in msg_1m

    # 4. Default `'auto'` budget (8192 on 48 GiB, 4096 on 16/24 GiB) and explicit 0 emit no warning at 512K.
    for host_gib, budget_arg in ((48, "auto"), (24, "auto"), (16, "auto"), (48, 0)):
        monkeypatch.setattr(engine_mod, "host_phys_memory_bytes", lambda _g=host_gib, **_kw: _g << 30)
        with FastQwen4Engine(
            model=stub_m,
            tokenizer=stub_t,
            kv_mode="q4_quarot",
            indexer_mode="rb2_112_32b",
            prefix_disk_dir=tmp_path / f"ok_{host_gib}_{budget_arg}",
            prefix_disk_budget_mb=budget_arg,
        ) as eng_ok:
            with warnings.catch_warnings(record=True) as rec_ok:
                warnings.simplefilter("always")
                assert eng_ok._warn_if_prefix_snapshot_exceeds_budget(524_288) is False
            assert rec_ok == []

    # 5. `fs-8vbi` Part B: `flush_prefix_disk` warns strictly on `disk_oversize_rejects > 0` (zero `hits < 2` false positives).
    monkeypatch.setattr(engine_mod, "host_phys_memory_bytes", lambda **_kw: 48 << 30)
    with FastQwen4Engine(
        model=stub_m,
        tokenizer=stub_t,
        prefix_disk_dir=tmp_path / "flush_warn",
        prefix_disk_budget_mb=16,
    ) as eng_fl:
        ds = SimpleNamespace(disk_admission_rejects=0, disk_oversize_rejects=0)

        def _make_ptree(stats_ret: dict[str, int] | None, *, bump_oversize: bool):
            def _flush() -> int:
                ds.disk_admission_rejects += 1
                if bump_oversize:
                    ds.disk_oversize_rejects += 1
                return 0

            return SimpleNamespace(
                disk_store=ds,
                stats=lambda: stats_ret,
                flush_to_disk=_flush,
            )

        # Benign `hits < 2` admission rejections NEVER warn — even when queued bytes > budget!
        for stats_ret in (None, {"bytes_held": 4 << 20}, {"bytes_held": 32 << 20}):
            eng_fl._rolling_cache[(1, "fp32")] = SimpleNamespace(
                prefix_tree=_make_ptree(stats_ret, bump_oversize=False)
            )
            with warnings.catch_warnings(record=True) as rec_benign:
                warnings.simplefilter("always")
                assert eng_fl.flush_prefix_disk() == 0
            assert rec_benign == []

        # Real `disk_oversize_rejects` warns even when `stats()` returns `None` or `bytes_held <= budget`.
        for stats_ret in (None, {"bytes_held": 4 << 20}, {"bytes_held": 32 << 20}):
            eng_fl._rolling_cache[(1, "fp32")] = SimpleNamespace(
                prefix_tree=_make_ptree(stats_ret, bump_oversize=True)
            )
            with warnings.catch_warnings(record=True) as rec_ovf:
                warnings.simplefilter("always")
                assert eng_fl.flush_prefix_disk() == 0
            assert len(rec_ovf) == 1
            fl_msg = str(rec_ovf[0].message)
            assert "prefix_disk_budget_mb=16" in fl_msg
            assert "--prefix-disk-budget-mb" in fl_msg
            assert "disk_oversize_rejects=1" in fl_msg
            assert "queued PrefixTree" not in fl_msg and ">=" not in fl_msg

        # Fallback to `PrefixTree.stats()["disk_oversize_rejects"]` when `disk_store` lacks the attribute.
        stats_only_state = {"oversize": 0}
        ds_no_attr = SimpleNamespace(disk_admission_rejects=0)

        def _flush_stats_only() -> int:
            stats_only_state["oversize"] += 2
            return 0

        eng_fl._rolling_cache[(1, "fp32")] = SimpleNamespace(
            prefix_tree=SimpleNamespace(
                disk_store=ds_no_attr,
                stats=lambda: {
                    "bytes_held": 24 << 20,
                    "disk_oversize_rejects": stats_only_state["oversize"],
                },
                flush_to_disk=_flush_stats_only,
            )
        )
        with warnings.catch_warnings(record=True) as rec_fallback:
            warnings.simplefilter("always")
            assert eng_fl.flush_prefix_disk() == 0
        assert len(rec_fallback) == 1
        assert "disk_oversize_rejects=2" in str(rec_fallback[0].message)
        assert "prefix_disk_budget_mb=16" in str(rec_fallback[0].message)

        # Prior unwarned oversize rejects on `eng_fl.prefix_disk_store` (e.g. inline prefill spill) warn once.
        eng_fl._rolling_cache.clear()
        assert eng_fl.prefix_disk_store is not None
        eng_fl.prefix_disk_store.disk_oversize_rejects = 1
        with warnings.catch_warnings(record=True) as rec_prior:
            warnings.simplefilter("always")
            assert eng_fl.flush_prefix_disk() == 0
        assert len(rec_prior) == 1
        assert "disk_oversize_rejects=1" in str(rec_prior[0].message)
        with warnings.catch_warnings(record=True) as rec_prior_dup:
            warnings.simplefilter("always")
            assert eng_fl.flush_prefix_disk() == 0
        assert rec_prior_dup == []

    # 6. End-to-end real `PrefixDiskStore` + `PrefixTree`: `hits < 2` -> 0 warnings; pinned oversize -> 1 warning.
    from fast_shared.prefix_tree import PrefixTree

    with FastQwen4Engine(
        model=stub_m,
        tokenizer=stub_t,
        prefix_disk_dir=tmp_path / "real_oversize_flush",
        prefix_disk_budget_mb=1,
        prefix_disk_min_tokens=1024,
        prefix_disk_admission_min_hits=2,
        prefix_disk_pin_sessions=False,
    ) as eng_real:
        assert eng_real.prefix_disk_store is not None
        ptree = PrefixTree(
            chunk_tokens=256,
            byte_budget=64 << 20,
            admission_min_hits=1,
            disk_store=eng_real.prefix_disk_store,
        )
        # Four 512 KiB chunks require more than 2 MiB once encoded with token IDs and headers.
        parent_key: str | None = None
        tok_seq = list(range(10, 10 + 1024))
        for depth in range(1, 5):
            chunk_toks = tok_seq[(depth - 1) * 256 : depth * 256]
            parent_key = ptree.insert(
                parent=parent_key,
                tokens=chunk_toks,
                depth=depth,
                chunk=np.zeros((512 * 1024,), dtype=np.uint8),
            )
            assert parent_key is not None
        eng_real._rolling_cache[(1, "fp32")] = SimpleNamespace(prefix_tree=ptree)

        # Turn 1 (unpinned, hits == 1 < 2): rejected by admission, NOT oversize -> ZERO warnings!
        with warnings.catch_warnings(record=True) as rec_t1:
            warnings.simplefilter("always")
            assert eng_real.flush_prefix_disk() == 0
        assert eng_real.prefix_disk_store.disk_admission_rejects >= 1
        assert eng_real.prefix_disk_store.disk_oversize_rejects == 0
        assert rec_t1 == []

        # Pin session -> passes admission, hits oversize reject -> 1 actionable warning!
        assert eng_real.pin_prefix_session(tok_seq, pinned=True) is True
        with warnings.catch_warnings(record=True) as rec_t2:
            warnings.simplefilter("always")
            assert eng_real.flush_prefix_disk() == 0
        assert eng_real.prefix_disk_store.disk_oversize_rejects == 1
        assert len(rec_t2) == 1
        real_msg = str(rec_t2[0].message)
        assert "prefix_disk_budget_mb=1" in real_msg
        assert "--prefix-disk-budget-mb" in real_msg
        assert "disk_oversize_rejects=1" in real_msg
        assert ">=" not in real_msg  # tree payload excludes token IDs, padding and headers

        # A failed earlier tree must not prevent the real pinned chain from being flushed.
        def broken_flush():
            raise OSError("failed write")

        eng_real._rolling_cache = {
            (2, "fp32"): SimpleNamespace(prefix_tree=SimpleNamespace(
                disk_store=eng_real.prefix_disk_store, flush_to_disk=broken_flush,
            )),
            (1, "fp32"): SimpleNamespace(prefix_tree=ptree),
        }
        with pytest.warns(UserWarning, match="disk_oversize_rejects=1") as closed:
            eng_real.close()
        assert len(closed) == 1
        assert eng_real.prefix_disk_store.disk_oversize_rejects == 2
        assert eng_real.prefix_disk_store.closed


def test_6gdc_engine_mpp_state_clear_on_shed_and_close_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`fs-6gdc`: `_on_memory_shed` and `close()` defensively clear deduplicated `MppPackState` caches."""
    from fast_qwen4 import FastQwen4Engine
    from fast_qwen4 import engine as engine_mod
    from fast_shared.kv_quant import SpecBucketedLinearGroup
    from fast_shared.mpp_linear import (
        MppBucketedLinearGroup,
        MppPackState,
        MppQuantizedLinear,
    )

    monkeypatch.setattr(engine_mod, "_metal_active", lambda: False)
    monkeypatch.setattr(engine_mod, "host_phys_memory_bytes", lambda **_kw: 48 << 30)

    def _seed_state(label: str) -> tuple[MppPackState, list[str]]:
        st = MppPackState(apple10_nax=True, allow_w8a8=True, enabled=True)
        arr = mx.zeros((4,), dtype=mx.uint8)
        st.packed_weights[1] = (arr, arr, 8)
        st.packed_bytes = 8
        calls: list[str] = []
        orig_clear = st.clear

        def _spy_clear() -> int:
            calls.append(label)
            return orig_clear()

        st.clear = _spy_clear  # type: ignore[method-assign]
        return st, calls

    # Real `SpecBucketedLinearGroup` (single MppQuantizedLinear bucket) and `MppBucketedLinearGroup` (`_state`).
    st_shared, calls_shared = _seed_state("shared")
    st_eng, calls_eng = _seed_state("eng")
    st_gdn_bucket, calls_gdn_bucket = _seed_state("gdn_bucket")
    st_qsa_group, calls_qsa_group = _seed_state("qsa_group")
    st_mtp_layer, calls_mtp_layer = _seed_state("mtp_layer")
    st_mtp_layers, calls_mtp_layers = _seed_state("mtp_layers")

    q_lin = nn.Linear(64, 64, bias=False).to_quantized(group_size=64, bits=8)
    mpp_lin_single = MppQuantizedLinear(q_lin, bits=8, k=64, n=64, state=st_gdn_bucket)
    spec_single = SpecBucketedLinearGroup([("a", q_lin)], enable_fusion=False)
    spec_single.buckets = [mpp_lin_single]

    q_lin_b1 = nn.Linear(64, 64, bias=False).to_quantized(group_size=64, bits=8)
    q_lin_b2 = nn.Linear(64, 64, bias=False).to_quantized(group_size=64, bits=8)
    spec_multi = SpecBucketedLinearGroup([("a", q_lin_b1), ("b", q_lin_b2)], enable_fusion=False)
    spec_multi.buckets = [
        MppQuantizedLinear(q_lin_b1, bits=8, k=64, n=64, state=st_qsa_group),
        MppQuantizedLinear(q_lin_b2, bits=8, k=64, n=64, state=st_qsa_group),
    ]
    mpp_multi_group = MppBucketedLinearGroup(spec_multi, st_qsa_group)

    broken_calls: list[str] = []

    class _BrokenState:
        def clear(self) -> int:
            broken_calls.append("boom")
            raise RuntimeError("transient clear failure")

    model_closed = {"count": 0}
    stub_model = SimpleNamespace(
        config=SimpleNamespace(hidden_size=2048, vocab_size=32, layer_types=[], eos_id=0),
        lm_head=None,
        _cold_lm_head=None,
        ple_embeddings={},
        _mpp_state=st_shared,
        layers=[
            SimpleNamespace(
                linear_attn=SimpleNamespace(
                    _packed=(
                        SimpleNamespace(_mpp_state=st_shared),
                        spec_single,
                        SimpleNamespace(_mpp_state=_BrokenState()),
                    )
                ),
                self_attn=None,
            ),
            SimpleNamespace(
                linear_attn=None,
                self_attn=SimpleNamespace(
                    _packed=(
                        mpp_multi_group,
                        SimpleNamespace(_mpp_state=st_shared),
                    )
                ),
            ),
        ],
        mtp=SimpleNamespace(
            layer=SimpleNamespace(
                self_attn=SimpleNamespace(_packed=(SimpleNamespace(_mpp_state=st_mtp_layer),))
            ),
            layers=[
                SimpleNamespace(
                    self_attn=SimpleNamespace(_packed=(SimpleNamespace(_mpp_state=st_mtp_layers),))
                )
            ],
        ),
        sample_indices=None,
        active_vocab_size=32,
        close=lambda: model_closed.__setitem__("count", model_closed["count"] + 1),
    )
    stub_tok = SimpleNamespace(eos_token_id=0, endoftext_id=1, mapped_vocab_size=32)

    eng = FastQwen4Engine(model=stub_model, tokenizer=stub_tok, prefix_cache_mb=0)
    eng._mpp_state = st_eng  # type: ignore[attr-defined]

    class LazyGroup:
        @property
        def buckets(self):
            raise RuntimeError("unavailable lazy group")

    stub_model.layers.insert(0, SimpleNamespace(linear_attn=SimpleNamespace(_packed=(LazyGroup(),))))
    exited = []
    real_exit = eng._limits.__exit__

    def track_exit(*exc):
        exited.append(True)
        return real_exit(*exc)

    monkeypatch.setattr(eng._limits, "__exit__", track_exit)

    # 1. Mid-stream `_on_memory_shed` respects `_active_stream` and does NOT clear MPP caches.
    eng._active_stream = True
    eng._on_memory_shed()
    assert calls_shared == []
    assert calls_eng == []
    assert calls_gdn_bucket == []
    assert calls_qsa_group == []
    assert calls_mtp_layer == []
    assert calls_mtp_layers == []
    assert broken_calls == []
    assert len(st_shared.packed_weights) == 1
    eng._active_stream = False

    # 2. Active `active_shared_xq` protects an in-flight bucketed group under `_on_memory_shed`.
    sentinel_xq = (64, 64, (mx.zeros((64, 64), dtype=mx.int8), mx.zeros((64,), dtype=mx.float32)))
    st_qsa_group.active_shared_xq = sentinel_xq
    eng._on_memory_shed()
    # Every inactive unique state cleared exactly once (st_shared deduplicated across 3 sites!); broken caught!
    assert calls_shared == ["shared"]
    assert calls_eng == ["eng"]
    assert calls_gdn_bucket == ["gdn_bucket"]
    assert calls_mtp_layer == ["mtp_layer"]
    assert calls_mtp_layers == ["mtp_layers"]
    assert broken_calls == ["boom"]
    assert calls_qsa_group == []
    assert st_qsa_group.active_shared_xq is sentinel_xq
    assert st_shared.packed_bytes == 0 and st_shared.packed_weights == {}
    assert st_gdn_bucket.packed_bytes == 0 and st_gdn_bucket.packed_weights == {}

    # 3. `close()` unconditionally clears every deduplicated state (even after re-seeding) and still closes `model`.
    arr = mx.zeros((4,), dtype=mx.uint8)
    for st in (st_shared, st_eng, st_gdn_bucket, st_qsa_group, st_mtp_layer, st_mtp_layers):
        st.packed_weights[2] = (arr, arr, 8)
        st.packed_bytes = 8
    eng.close()
    assert calls_shared == ["shared", "shared"]
    assert calls_eng == ["eng", "eng"]
    assert calls_gdn_bucket == ["gdn_bucket", "gdn_bucket"]
    assert calls_qsa_group == ["qsa_group"]
    assert calls_mtp_layer == ["mtp_layer", "mtp_layer"]
    assert calls_mtp_layers == ["mtp_layers", "mtp_layers"]
    assert broken_calls == ["boom", "boom"]
    eng.close()
    assert exited == [True]
    assert model_closed["count"] == 1
    for st in (st_shared, st_eng, st_gdn_bucket, st_qsa_group, st_mtp_layer, st_mtp_layers):
        assert st.packed_weights == {}
        assert st.packed_bytes == 0
        assert st.active_shared_xq is None


def _np_float_to_ord32(x: np.ndarray) -> np.ndarray:
    raw = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32).copy()
    is_nan = (raw & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    raw[raw == np.uint32(0x80000000)] = np.uint32(0)
    out = np.where((raw & np.uint32(0x80000000)) != 0, ~raw, raw | np.uint32(0x80000000))
    out[is_nan] = np.uint32(0xFFFFFFFF)
    return out


def _np_float_to_bin11(x: np.ndarray) -> np.ndarray:
    arr = np.ascontiguousarray(x, dtype=np.float32)
    raw = arr.view(np.uint32)
    is_nan = (raw & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    clamped = np.where(is_nan, np.float32(0.0), np.clip(arr, np.float32(-65504.0), np.float32(65504.0)))
    hb = clamped.astype(np.float16).view(np.uint16).copy()
    hb[hb == np.uint16(0x8000)] = np.uint16(0)
    ord16 = np.where((hb & np.uint16(0x8000)) != 0, np.uint16(~hb), np.uint16(hb | np.uint16(0x8000)))
    bins = (ord16 >> np.uint16(5)).astype(np.uint32)
    bins = np.where(arr < np.float32(-65504.0), np.uint32(0), bins)
    bins = np.where((arr > np.float32(65504.0)) | is_nan, np.uint32(2047), bins)
    return bins


def _hist11_overflow_mirror(row: np.ndarray, complete: int, k: int, *, stable_ties: bool) -> tuple[np.ndarray, bool]:
    """Faithful NumPy mirror of `metal_topk.py` `Hist11Exact` `MAX_BND=1024u` overflow radix path."""
    scan_lim = max(0, min(int(complete), int(row.shape[0])))
    if scan_lim <= k:
        out = np.full((k,), -1, dtype=np.int32)
        out[:scan_lim] = np.arange(scan_lim, dtype=np.int32)
        return out, False
    sub = row[:scan_lim]
    bins = _np_float_to_bin11(sub)
    hist = np.bincount(bins, minlength=2048)
    desc = hist[::-1]
    csum = np.cumsum(desc)
    pos = int(np.searchsorted(csum, k, side="left"))
    b_thresh = 2047 - pos
    n_strict = int(csum[pos - 1]) if pos > 0 else 0
    n_bnd_tot = int(desc[pos])
    need_bnd = k - n_strict
    out = np.empty((k,), dtype=np.int32)
    out[:n_strict] = np.flatnonzero(bins > b_thresh).astype(np.int32)
    if need_bnd == 0:
        return out, False
    bnd_mask = bins == b_thresh
    bnd_idx = np.flatnonzero(bnd_mask)
    ords = _np_float_to_ord32(sub)
    bnd_ord = ords[bnd_idx]
    if n_bnd_tot <= 1024:
        order = np.lexsort((bnd_idx if stable_ties else -bnd_idx, bnd_ord))
        out[n_strict:] = bnd_idx[order[-need_bnd:]].astype(np.int32)
        return out, False
    mn = int(bnd_ord.min())
    mx_o = int(bnd_ord.max())
    if not stable_ties and mn == mx_o:
        out[n_strict:] = bnd_idx[:need_bnd].astype(np.int32)
        return out, True
    df = mn ^ mx_o
    if df == 0:
        pass_start, prefix_val = 3, mn
    elif (df >> 10) == 0:
        pass_start, prefix_val = 2, mn & 0xFFFFFC00
    elif (df >> 21) == 0:
        pass_start, prefix_val = 1, mn & 0xFFE00000
    else:
        pass_start, prefix_val = 0, 0
    need_rem = need_bnd
    in_range = (ords >= np.uint32(mn)) & (ords <= np.uint32(mx_o))
    for p in range(pass_start, 3):
        nb = 1024 if p == 2 else 2048
        sh = 21 if p == 0 else (10 if p == 1 else 0)
        msk = 0x3FF if p == 2 else 0x7FF
        pm = 0 if p == 0 else (0xFFE00000 if p == 1 else 0xFFFFFC00)
        sel = ords[in_range & ((ords & np.uint32(pm)) == np.uint32(prefix_val))]
        ph = np.bincount((sel >> np.uint32(sh)) & np.uint32(msk), minlength=nb)
        pd = ph[::-1]
        pc = np.cumsum(pd)
        pp = int(np.searchsorted(pc, need_rem, side="left"))
        prefix_val |= ((nb - 1) - pp) << sh
        need_rem -= int(pc[pp - 1]) if pp > 0 else 0
    n_bnd_gt = need_bnd - need_rem
    gt_idx = np.flatnonzero((ords > np.uint32(prefix_val)) & (ords <= np.uint32(mx_o)))
    eq_idx = np.flatnonzero(ords == np.uint32(prefix_val))
    assert len(gt_idx) == n_bnd_gt
    if n_bnd_gt:
        out[n_strict : n_strict + n_bnd_gt] = gt_idx.astype(np.int32)
    out[k - need_rem :] = (eq_idx[::-1][:need_rem] if stable_ties else eq_idx[:need_rem]).astype(np.int32)
    return out, True


@pytest.mark.parametrize("n_cols", [131_072, 262_144])
def test_pcfv_metal_topk_max_bnd_overflow_512k_and_1m_cpu(n_cols: int) -> None:
    """`fs-pcfv`: verify `metal_topk.py` `MAX_BND=1024u` overflow handling is exact at 512K/1M block counts."""
    from pathlib import Path

    from fast_search.backends import metal_topk as mt
    from fast_search.backends.metal_topk import hist11_fp16bin_topk_f32_metal

    src = Path(mt.__file__).read_text(encoding="utf-8")
    assert "constexpr uint MAX_BND = 1024u;" in src
    assert "threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);" in src
    assert "0xFFE00000u" in src and "0xFFFFFC00u" in src

    k = 512
    rng = np.random.default_rng(131072 if n_cols == 131_072 else 262144)
    rows: list[tuple[np.ndarray, int, bool]] = []

    # 1. All-equal constant row mixing -0.0 and +0.0 (df == 0, n_bnd = n_cols > 1024).
    r_const = np.zeros((n_cols,), dtype=np.float32)
    r_const[::3] = np.float32(-0.0)
    rows.append((r_const, n_cols, True))

    # 2. >1024 distinct FP32 scores packed in one FP16 bin around 1.0f with masked tail.
    comp = n_cols - 137
    r_bin = np.full((n_cols,), np.float32(-10.0), dtype=np.float32)
    r_bin[:200] = np.float32(5.0)
    base_bits = np.uint32(np.float32(1.0).view(np.uint32))
    cluster_pos = rng.choice(np.arange(200, comp), size=4096, replace=False)
    r_bin[cluster_pos] = (base_bits + np.arange(4096, dtype=np.uint32)).view(np.float32)
    r_bin[comp:] = np.float32(1e9)
    rows.append((r_bin, comp, True))

    # 3. Bin-1024 sign-crossing subnormals (-1e-45..+1e-45 -> pass_start == 0) with 2048 items.
    r_sub = np.full((n_cols,), np.float32(-1.0), dtype=np.float32)
    sub_pos = np.arange(0, 2048 * 7, 7)
    neg_sub = (np.uint32(0x80000000) + np.arange(1, 1025, dtype=np.uint32)).view(np.float32)
    pos_sub = np.arange(1, 1025, dtype=np.uint32).view(np.float32)
    r_sub[sub_pos[:1024]] = neg_sub
    r_sub[sub_pos[1024:]] = pos_sub
    rows.append((r_sub, n_cols - 3, True))

    # 4. Exact MAX_BND=1024 vs 1025 boundary around bin 2047 (>65504 + +inf + NaN).
    for bnd_n, expect_ovf in ((1024, False), (1025, True)):
        r_hi = np.full((n_cols,), np.float32(0.0), dtype=np.float32)
        r_hi[:bnd_n] = np.float32(65536.0) + np.arange(bnd_n, dtype=np.float32) * np.float32(4.0)
        r_hi[bnd_n - 1] = np.float32(np.nan)
        r_hi[bnd_n - 2] = np.float32(np.inf)
        rows.append((r_hi, n_cols, expect_ovf))

    for row, c_val, expect_ovf in rows:
        ords = _np_float_to_ord32(row[:c_val])
        ref_stable = set(int(i) for i in np.argsort(ords, kind="stable")[-k:])
        kth_ord = int(np.partition(ords, -k)[-k])
        strict_set = set(np.flatnonzero(ords > kth_ord).tolist())
        for stable in (True, False):
            mir_idx, overflowed = _hist11_overflow_mirror(row, c_val, k, stable_ties=stable)
            assert overflowed is expect_ovf
            got_mx = hist11_fp16bin_topk_f32_metal(
                mx.array(row[None, :]),
                mx.array([c_val], dtype=mx.int32),
                k=k,
                stable_ties=stable,
            )
            mx.eval(got_mx)  # guard: allow-eval
            api_set = set(int(v) for v in np.asarray(got_mx[0], dtype=np.int32))
            mir_set = set(int(v) for v in mir_idx)
            assert len(api_set) == k and len(mir_set) == k
            if stable:
                assert mir_set == ref_stable
                assert api_set == ref_stable
            else:
                assert strict_set.issubset(mir_set) and int(ords[list(mir_set)].min()) >= kth_ord
                assert strict_set.issubset(api_set) and int(ords[list(api_set)].min()) >= kth_ord


def test_2bq2_qsa_indexer_select_forwards_complete_host_zero_sync_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`fs-2bq2`: `Qwen4QSAIndexer.select` and its callers pass exact `complete_host` with zero `np.asarray` sync."""
    from fast_qwen4 import _qsa_indexer_metal as qim
    from fast_qwen4.qsa import (
        BatchQSAKVCache,
        Qwen4QSAIndexer,
        Qwen4SparseAttention,
        _host_complete_matrix,
    )

    # Force the chunked path inside fused_qsa_indexer_select_topk_metal where missing host counts trigger np.asarray.
    monkeypatch.setattr(qim, "QSA_INDEXER_MAX_SCRATCH_BYTES", 1024)
    monkeypatch.setattr(qim, "resolve_qsa_indexer_scratch_config", lambda **_kw: (4096, 8))

    orig_asarray = np.asarray
    sync_calls = 0

    def _spy_asarray(a: Any, *args: Any, **kwargs: Any):
        nonlocal sync_calls
        if isinstance(a, mx.array):
            sync_calls += 1
        return orig_asarray(a, *args, **kwargs)

    # Direct `Qwen4QSAIndexer.select` forwarding & parity.
    indexer = Qwen4QSAIndexer(hidden_size=64, n_heads=4, head_dim=128, compress_ratio=4, block_topk=4)
    queries = (mx.random.normal((2, 12, 4, 128)) * 0.3).astype(mx.bfloat16)
    pooled = (mx.random.normal((2, 32, 128)) * 0.3).astype(mx.bfloat16)
    pos = mx.broadcast_to(mx.arange(12, dtype=mx.int32)[None, :], (2, 12))
    ends = mx.array(
        [[20 + j for j in range(12)], [12 + j for j in range(12)]], dtype=mx.int32
    )
    padding = mx.array([0, 4], dtype=mx.int32)
    comp_host = _host_complete_matrix((19, 11), (0, 4), 12, 4)

    ref_sel = indexer.select(queries, pooled, pos, ends, padding, 128)
    mx.eval(ref_sel.blocks, ref_sel.complete)  # guard: allow-eval
    assert np.array_equal(comp_host, orig_asarray(ref_sel.complete))

    with monkeypatch.context() as mp:
        mp.setattr(qim.np, "asarray", _spy_asarray)
        sync_calls = 0
        sel_ch = indexer.select(queries, pooled, pos, ends, padding, 128, complete_host=comp_host)
        mx.eval(sel_ch.blocks)  # guard: allow-eval
        assert sync_calls == 0

        sel_mc = indexer.select(queries, pooled, pos, ends, padding, 128, max_complete=32)
        mx.eval(sel_mc.blocks)  # guard: allow-eval
        assert sync_calls == 0

        with pytest.raises(ValueError, match="at most one"):
            indexer.select(
                queries, pooled, pos, ends, padding, 128, complete_host=comp_host, max_complete=32
            )

    assert np.array_equal(orig_asarray(sel_ch.blocks), orig_asarray(ref_sel.blocks))
    assert np.array_equal(orig_asarray(sel_mc.blocks), orig_asarray(ref_sel.blocks))

    # Caller wiring: `Qwen4QSAIndexer.__call__` & `Qwen4SparseAttention` (uncached, cached ragged, exact singleton verify, shared-prefix `pre_len > 0`).
    attn = Qwen4SparseAttention(
        64,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        index_heads=4,
        index_head_dim=32,
        compress_ratio=4,
        block_topk=2,
        partial_rotary_factor=0.5,
    )
    attn.set_dtype(mx.bfloat16)
    seen_kw: list[dict[str, Any]] = []
    orig_fused = qim.fused_qsa_indexer_select_topk_metal

    from fast_qwen4 import qsa as qsa_mod

    def _spy_fused(*args: Any, **kwargs: Any):
        seen_kw.append(dict(kwargs))
        return orig_fused(*args, **kwargs)

    monkeypatch.setattr(qsa_mod, "fused_qsa_indexer_select_topk_metal", _spy_fused)
    with monkeypatch.context() as mp:
        mp.setattr(qim.np, "asarray", _spy_asarray)
        sync_calls = 0

        # 1. `Qwen4QSAIndexer.__call__` and uncached `Qwen4SparseAttention.__call__`
        x_idx = (mx.random.normal((2, 24, 64)) * 0.2).astype(mx.bfloat16)
        sel_u = attn.indexer(x_idx)
        assert sel_u is not None
        mx.eval(sel_u.blocks)  # guard: allow-eval
        assert sync_calls == 0 and "complete_host" in seen_kw[-1]

        seen_before_u = len(seen_kw)
        y_u = attn(x_idx)
        mx.eval(y_u)  # guard: allow-eval
        assert len(seen_kw) == seen_before_u + 1 and "complete_host" in seen_kw[-1]
        assert sync_calls == 0

        # 2. `Qwen4SparseAttention.__call__` cached ragged + padded `B=2` (`_run_sparse`)
        cache = BatchQSAKVCache(2, 64, 2, 16, 32, compress_ratio=4, dtype=mx.bfloat16)
        cache.left_padding[1] = 4
        x_pre = (mx.random.normal((2, 20, 64)) * 0.2).astype(mx.bfloat16)
        y_pre = attn(x_pre, cache=cache, valid_lengths=(20, 16))
        mx.eval(y_pre)  # guard: allow-eval
        assert sync_calls == 0 and "complete_host" in seen_kw[-1]

        # 3. `Qwen4SparseAttention.__call__` `exact=True` singleton verify loop (`B=1, T=2`)
        c_ex = BatchQSAKVCache(1, 64, 2, 16, 32, compress_ratio=4, dtype=mx.bfloat16)
        attn((mx.random.normal((1, 16, 64)) * 0.2).astype(mx.bfloat16), cache=c_ex)
        seen_before = len(seen_kw)
        y_ex = attn((mx.random.normal((1, 2, 64)) * 0.2).astype(mx.bfloat16), cache=c_ex, exact=True)
        mx.eval(y_ex)  # guard: allow-eval
        assert len(seen_kw) == seen_before + 2
        assert all(isinstance(kw.get("complete_host"), int) for kw in seen_kw[seen_before:])
        assert sync_calls == 0

        # 4. `Qwen4SparseAttention.__call__` with attached shared prefix (`pre_len > 0`)
        c_sp = BatchQSAKVCache(2, 64, 2, 16, 32, compress_ratio=4, dtype=mx.bfloat16)
        snap = c_ex.snapshot_slot(0, stop=12)
        assert c_sp.attach_shared_prefix(snap) == 12
        seen_before_sp = len(seen_kw)
        y_sp = attn((mx.random.normal((2, 8, 64)) * 0.2).astype(mx.bfloat16), cache=c_sp)
        mx.eval(y_sp)  # guard: allow-eval
        assert len(seen_kw) == seen_before_sp + 1 and "complete_host" in seen_kw[-1]
        assert sync_calls == 0

    # Verify `_host_complete_matrix` with `pre_len > 0` and `padding > end` never underestimates device formula.
    ch_pre = _host_complete_matrix((0, 8), (4, 0), 3, 4, row_ends=(1, 10), pre_len=256)
    ends_mx = mx.array([[1, 1, 1], [9, 10, 10]], dtype=mx.int32) + 256
    pad_mx = mx.array([4, 0], dtype=mx.int32)
    dev_pre = mx.maximum(ends_mx - pad_mx[:, None], 0) // 4
    mx.eval(dev_pre)  # guard: allow-eval
    assert np.array_equal(ch_pre, orig_asarray(dev_pre))
