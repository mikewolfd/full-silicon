"""Pure-CPU unit tests for `fs-tvon`: Qwen4 prefill chunk / transient BF16 defaults and depth-1 async_eval drain."""

from __future__ import annotations

import inspect
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from fast_qwen4 import Qwen4Config, Qwen4LanguageModel, engine as engine_mod
from fast_qwen4.engine import FastQwen4Engine
from fast_shared.cold_head import HeadRows


def _stub_model(
    *,
    vocab: int = 32,
    cold_wrapper: bool = False,
    cold_head_attr_none: bool = False,
    use_head_rows: bool = False,
    fallback_cold_head: bool = False,
    cold_head_resident: bool | None = None,
    hot_format: str | None = None,
    n_hot_per_layer: list[int] | None = None,
    num_experts: int = 256,
    hidden_size: int = 2048,
) -> Any:
    omx_xort: dict[str, Any] = {}
    if hot_format:
        omx_xort = {
            "format": "omx_xort_v1",
            "hot_format": hot_format,
            "n_hot_per_layer": ([32, 32] if n_hot_per_layer is None else list(n_hot_per_layer)),
        }
    cfg = SimpleNamespace(
        hidden_size=hidden_size,
        vocab_size=vocab,
        eos_id=0,
        omx_xort=omx_xort,
        cold_head_resident=cold_head_resident,
        bitwoven_lm_head=({"hi4_file": "hi.safetensors"} if cold_wrapper else None),
        num_experts=num_experts,
    )
    if use_head_rows:
        lm_head: Any = HeadRows(mx.zeros((vocab, 4), dtype=mx.bfloat16))
    elif cold_wrapper:
        lm_head = SimpleNamespace(cold_head=object())
    elif cold_head_attr_none:
        lm_head = SimpleNamespace(cold_head=None)
    else:
        lm_head = SimpleNamespace()
    return SimpleNamespace(
        config=cfg,
        lm_head=lm_head,
        _cold_lm_head=(object() if (cold_wrapper or fallback_cold_head) else None),
        ple_embeddings={},
        layers=[],
        sample_indices=None,
        active_vocab_size=vocab,
        close=lambda: None,
    )


def _stub_tok() -> Any:
    return SimpleNamespace(eos_token_id=0, endoftext_id=1, mapped_vocab_size=32)


@pytest.mark.parametrize(
    ("host_gib", "model_kw", "engine_kw", "exp_chunk", "exp_idx_bf16"),
    [
        # Standard oQ4e on 48 GB and 24 GB keeps 512 & True (even with default fallback _cold_lm_head).
        (48, {}, {}, 512, True),
        (24, {}, {}, 512, True),
        (48, {"fallback_cold_head": True}, {}, 512, True),
        # modea (affine_q4_g64 hot, resident head) on 48 GB keeps 512 & True.
        (48, {"hot_format": "affine_q4_g64"}, {}, 512, True),
        # Uniform xort3_g128 (256h, 0 cold) is NOT modeb -> keeps 512 & True on 48 GB.
        (48, {"hot_format": "xort3_g128", "n_hot_per_layer": [256, 256], "num_experts": 256}, {}, 512, True),
        # hot_format aliases normalized via normalize_hot_format -> 256 & False when cold experts exist.
        (48, {"hot_format": "xort3"}, {}, 256, False),
        (48, {"hot_format": "xort3_l12"}, {}, 256, False),
        (48, {"hot_format": "xort3_g128_v1"}, {}, 256, False),
        # cold_head=None, resident_lm_head=True, or HeadRows instance override static flags -> 512 & True.
        (48, {"cold_head_attr_none": True}, {}, 512, True),
        (48, {"cold_head_resident": False}, {"resident_lm_head": True}, 512, True),
        (48, {"use_head_rows": True, "cold_head_resident": False}, {}, 512, True),
        # Explicit "auto" / "AUTO" matches default behavior.
        (48, {}, {"prefill_chunk_size": "AUTO", "indexer_transient_bf16_prefill": "auto"}, 512, True),
        # modeb (xort3_g128), non-resident cold_head, cold_head_resident=False, or <= 16 GB host -> 256 & False.
        (48, {"hot_format": "xort3_g128"}, {}, 256, False),
        (48, {"cold_wrapper": True}, {}, 256, False),
        (48, {"cold_head_resident": False}, {}, 256, False),
        (48, {}, {"resident_lm_head": False}, 256, False),
        (16, {}, {}, 256, False),
        (8, {}, {}, 256, False),
        # Explicit caller overrides are always honored verbatim.
        (48, {"hot_format": "xort3_g128", "cold_wrapper": True}, {"prefill_chunk_size": 512}, 512, False),
        (16, {}, {"prefill_chunk_size": 1024, "indexer_transient_bf16_prefill": True}, 1024, True),
        (48, {"cold_wrapper": True}, {"prefill_chunk_size": 128, "indexer_transient_bf16_prefill": True}, 128, True),
        (48, {}, {"prefill_chunk_size": 256, "indexer_transient_bf16_prefill": False}, 256, False),
    ],
)
def test_prefill_chunk_and_indexer_transient_bf16_resolution_cpu(
    monkeypatch: pytest.MonkeyPatch,
    host_gib: int,
    model_kw: dict[str, Any],
    engine_kw: dict[str, Any],
    exp_chunk: int,
    exp_idx_bf16: bool,
) -> None:
    monkeypatch.setattr(engine_mod, "_metal_active", lambda: False)
    monkeypatch.setattr(engine_mod, "host_phys_memory_bytes", lambda **_kw: host_gib << 30)

    sig = inspect.signature(FastQwen4Engine.__init__)
    assert sig.parameters["prefill_chunk_size"].default == "auto"
    assert sig.parameters["indexer_transient_bf16_prefill"].default == "auto"

    model = _stub_model(**model_kw)
    with FastQwen4Engine(model=model, tokenizer=_stub_tok(), prefix_cache_mb=0, **engine_kw) as eng:
        assert eng.prefill_chunk_size == exp_chunk
        assert eng.indexer_transient_bf16_prefill is exp_idx_bf16


def test_prefill_defaults_deferred_load_and_validation_cpu(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(engine_mod, "_metal_active", lambda: False)
    monkeypatch.setattr(engine_mod, "host_phys_memory_bytes", lambda **_kw: 48 << 30)

    # Validation rejects bogus chunk sizes & transient BF16 flags before loading weights.
    for bad_chunk in (0, -4, True, "fast", 1.5, None):
        with pytest.raises(ValueError, match="prefill_chunk_size must be 'auto' or a positive integer"):
            FastQwen4Engine(
                model=_stub_model(),
                tokenizer=_stub_tok(),
                prefill_chunk_size=bad_chunk,  # type: ignore[arg-type]
            )
    for bad_flag in ("yes", 1, 0, None):
        with pytest.raises(ValueError, match="indexer_transient_bf16_prefill"):
            FastQwen4Engine(
                model=_stub_model(),
                tokenizer=_stub_tok(),
                indexer_transient_bf16_prefill=bad_flag,  # type: ignore[arg-type]
            )

    # Deferred resolution when load_qwen4_model returns a modeb model:
    # on a 48 GB host, prefill/indexer still use tight defaults while MLX cache stays 256 MiB (fs-v78z);
    # on a <= 16 GiB host, MLX cache tightens to 64 MiB.
    modeb = _stub_model(cold_wrapper=True, hot_format="xort3_g128")
    monkeypatch.setattr(
        engine_mod,
        "resolve_paths",
        lambda _home: SimpleNamespace(resolve_model_dir=lambda _d, **_kw: tmp_path, vocab_dir=tmp_path),
    )
    monkeypatch.setattr(engine_mod, "Qwen4Tokenizer", lambda _d: _stub_tok())
    monkeypatch.setattr(engine_mod, "load_qwen4_model", lambda _d, **_kw: modeb)
    with FastQwen4Engine(model_dir=tmp_path, prefix_cache_mb=0) as eng:
        assert eng.prefill_chunk_size == 256
        assert eng.indexer_transient_bf16_prefill is False
        assert eng._mlx_cache_limit_mb == 256

    monkeypatch.setattr(engine_mod, "host_phys_memory_bytes", lambda **_kw: 16 << 30)
    with FastQwen4Engine(model_dir=tmp_path, prefix_cache_mb=0) as eng_16:
        assert eng_16.prefill_chunk_size == 256
        assert eng_16.indexer_transient_bf16_prefill is False
        assert eng_16._mlx_cache_limit_mb == 64
    monkeypatch.setattr(engine_mod, "host_phys_memory_bytes", lambda **_kw: 48 << 30)

    # Non-low-mem auto delegates to shared resolve_prefill_chunk_size.
    seen_shared: list[dict[str, Any]] = []
    real_resolve = engine_mod.resolve_prefill_chunk_size

    def _spy_resolve(**kwargs: Any) -> int:
        seen_shared.append(dict(kwargs))
        return real_resolve(**kwargs)

    monkeypatch.setattr(engine_mod, "resolve_prefill_chunk_size", _spy_resolve)
    with FastQwen4Engine(model=_stub_model(), tokenizer=_stub_tok(), prefix_cache_mb=0) as eng_oq4:
        assert eng_oq4.prefill_chunk_size == 512
        assert eng_oq4._prefill_chunk_size_policy == "auto"
    assert len(seen_shared) >= 1
    assert seen_shared[-1]["is_moe"] is True
    assert seen_shared[-1]["low_ram_chunk"] == 512
    assert seen_shared[-1]["high_ram_chunk"] == 512


def test_prefill_depth1_async_eval_drain_and_exact_parity_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    mx.random.seed(7)
    try:
        cfg = Qwen4Config(
            hidden_size=32,
            vocab_size=32,
            num_hidden_layers=2,
            layer_types=["linear_attention", "full_attention"],
            hc_count=1,
            hc_lowrank=16,
            ple_layer_ids=[],
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            indexer_head_dim=8,
            indexer_n_heads=2,
            indexer_budget=8,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            linear_num_key_heads=1,
            linear_num_value_heads=2,
            eos_token_id=0,
            bos_token_id=0,
            num_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=16,
            shared_expert_intermediate_size=16,
        )
        model = Qwen4LanguageModel(cfg)
        mx.eval(model.parameters())
        tok = _stub_tok()
        ids = [1, 2, 3, 4, 5, 6, 7, 8]

        events: list[tuple[str, int]] = []
        arr_tag: dict[int, int] = {}
        counter = [0]
        real_async = mx.async_eval
        real_eval = mx.eval

        def _spy_async(*args: Any, **kwargs: Any) -> Any:
            if len(args) == 1 and isinstance(args[0], mx.array):
                tag = counter[0]
                counter[0] += 1
                arr_tag[id(args[0])] = tag
                events.append(("async_eval", tag))
            return real_async(*args, **kwargs)

        def _spy_eval(*args: Any, **kwargs: Any) -> Any:
            if len(args) == 1 and isinstance(args[0], mx.array) and id(args[0]) in arr_tag:
                events.append(("eval", arr_tag[id(args[0])]))
            return real_eval(*args, **kwargs)

        monkeypatch.setattr(mx, "async_eval", _spy_async)
        monkeypatch.setattr(mx, "eval", _spy_eval)

        with FastQwen4Engine(model=model, tokenizer=tok, prefill_chunk_size=16, prefix_cache_mb=0) as eng1:
            c1 = model.make_cache(16)
            h_single = eng1._prefill(ids, c1)
            real_eval(h_single)
            out_single = np.array(h_single)
        assert events == [("async_eval", 0)]

        events.clear()
        arr_tag.clear()
        counter[0] = 0
        with FastQwen4Engine(model=model, tokenizer=tok, prefill_chunk_size=2, prefix_cache_mb=0) as eng4:
            c4 = model.make_cache(16)
            h_chunked = eng4._prefill(ids, c4)
            real_eval(h_chunked)
            out_chunked = np.array(h_chunked)

        # 4 chunks -> exact depth-1 double-buffered drain ordering (max 1 prior chunk pending).
        assert events == [
            ("async_eval", 0),
            ("async_eval", 1),
            ("eval", 0),
            ("async_eval", 2),
            ("eval", 1),
            ("async_eval", 3),
            ("eval", 2),
        ]
        np.testing.assert_allclose(out_chunked, out_single, rtol=1e-4, atol=1e-4)

        # Exact 0.0 ULP bit-identical parity against un-drained chunk_size=2 forward loop.
        monkeypatch.setattr(mx, "async_eval", real_async)
        monkeypatch.setattr(mx, "eval", real_eval)
        c_ref = model.make_cache(16)
        toks_np = np.asarray([ids], dtype=np.int32)
        for start in range(0, len(ids), 2):
            sl = slice(start, start + 2)
            h_ref = model.forward_hidden(
                mx.array(toks_np[:, sl], dtype=mx.int32),
                c_ref,
                host_token_ids=toks_np[:, sl],
            )[:, -1, :]
        real_eval(h_ref)
        np.testing.assert_array_equal(out_chunked, np.array(h_ref))

        # Matching depth-1 drain ordering & exact 0.0 ULP parity in _prefill_with_streams.
        class _StubMtpTracker:
            def __init__(self) -> None:
                self.warmed: list[tuple[list[int], int]] = []

            def warm_chunk(self, token_ids: list[int], target_streams: mx.array, start_rotary_pos: int) -> None:
                _ = target_streams
                self.warmed.append((list(token_ids), int(start_rotary_pos)))

        events.clear()
        arr_tag.clear()
        counter[0] = 0
        monkeypatch.setattr(mx, "async_eval", _spy_async)
        monkeypatch.setattr(mx, "eval", _spy_eval)
        with FastQwen4Engine(model=model, tokenizer=tok, prefill_chunk_size=2, prefix_cache_mb=0) as eng_s:
            cs = model.make_cache(16)
            tracker = _StubMtpTracker()
            s_chunked = eng_s._prefill_with_streams(ids, cs, tracker)
            real_eval(s_chunked)
            out_s_chunked = np.array(s_chunked)
        assert events == [
            ("async_eval", 0),
            ("async_eval", 1),
            ("eval", 0),
            ("async_eval", 2),
            ("eval", 1),
            ("async_eval", 3),
            ("eval", 2),
        ]
        assert tracker.warmed == [([2], 0), ([3, 4], 1), ([5, 6], 3), ([7, 8], 5)]

        monkeypatch.setattr(mx, "async_eval", real_async)
        monkeypatch.setattr(mx, "eval", real_eval)
        cs_ref = model.make_cache(16)
        for start in range(0, len(ids), 2):
            sl = slice(start, start + 2)
            _, st_ref = model.forward_hidden(
                mx.array(toks_np[:, sl], dtype=mx.int32),
                cs_ref,
                host_token_ids=toks_np[:, sl],
                return_streams=True,
            )
            s_ref = st_ref[:, -1:, :]
        real_eval(s_ref)
        np.testing.assert_array_equal(out_s_chunked, np.array(s_ref))
    finally:
        mx.synchronize()
        mx.set_default_device(prev_dev)
