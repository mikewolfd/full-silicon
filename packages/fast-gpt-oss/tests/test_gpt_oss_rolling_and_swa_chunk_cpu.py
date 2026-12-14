"""Pure-CPU tests for fs-yoiv Part A (`GptOssRollingSlotBackend` 5 fixes + batched decode)
and Part B (Apple10 SWA-128 mask <= [1024, 1152] chunked prefill + `_prefill_b1_suffix`)."""

from __future__ import annotations

import json
from pathlib import Path
import struct
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from fast_gpt_oss.engine import FastGptOssEngine
from fast_gpt_oss.model import FastGptOssModel
from fast_gpt_oss.packager import pack_gpt_oss_checkpoint, quantize_mxfp4_np
from fast_shared.prefix_tree import PrefixTree
from fast_shared.rolling_server import GptOssRollingSlotBackend


@pytest.fixture(autouse=True)
def _force_cpu_device():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    x = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = x.view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    u16 = ((u32 + np.uint32(0x7FFF) + lsb) >> np.uint32(16)).astype(np.dtype("<u2"))
    return u16.tobytes(order="C")


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, tuple[int, ...], bytes]]) -> None:
    hdr: dict[str, Any] = {}
    off = 0
    blobs: list[bytes] = []
    for k, (dt, shp, raw) in tensors.items():
        hdr[k] = {"dtype": dt, "shape": list(shp), "data_offsets": [off, off + len(raw)]}
        off += len(raw)
        blobs.append(raw)
    hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as fp:
        fp.write(struct.pack("<Q", len(hb)))
        fp.write(hb)
        for b in blobs:
            fp.write(b)


def _make_tiny_gpt_oss_model(tmp_path: Path, *, vocab: int = 256, vocab_out: int | None = 128) -> FastGptOssModel:
    src = tmp_path / "src_tiny"
    src.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(777)
    h_dim, d_ff, n_q, n_kv, hd, n_exp = 64, 64, 4, 2, 64, 8
    cfg = {
        "architectures": ["GptOssForCausalLM"],
        "model_type": "gpt_oss",
        "hidden_size": h_dim,
        "intermediate_size": d_ff,
        "num_hidden_layers": 2,
        "num_attention_heads": n_q,
        "num_key_value_heads": n_kv,
        "head_dim": hd,
        "sliding_window": 128,
        "rms_norm_eps": 1e-5,
        "vocab_size": vocab,
        "num_local_experts": n_exp,
        "num_experts_per_tok": 4,
        "swiglu_limit": 7.0,
        "swiglu_alpha": 1.702,
        "rope_theta": 150000.0,
        "rope_scaling": {
            "factor": 32.0,
            "original_max_position_embeddings": 4096,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
        },
        "layer_types": ["sliding_attention", "full_attention"],
    }
    (src / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    t: dict[str, tuple[str, tuple[int, ...], bytes]] = {
        "model.embed_tokens.weight": ("BF16", (vocab, h_dim), _f32_to_bf16_bytes((rng.standard_normal((vocab, h_dim)) * 0.08).astype(np.float32))),
        "model.norm.weight": ("BF16", (h_dim,), _f32_to_bf16_bytes(np.ones((h_dim,), dtype=np.float32))),
        "lm_head.weight": ("BF16", (vocab, h_dim), _f32_to_bf16_bytes((rng.standard_normal((vocab, h_dim)) * 0.08).astype(np.float32))),
    }
    for li in range(2):
        p = f"model.layers.{li}."
        t[p + "input_layernorm.weight"] = ("BF16", (h_dim,), _f32_to_bf16_bytes(np.ones((h_dim,), dtype=np.float32)))
        t[p + "post_attention_layernorm.weight"] = ("BF16", (h_dim,), _f32_to_bf16_bytes(np.ones((h_dim,), dtype=np.float32)))
        t[p + "self_attn.sinks"] = ("BF16", (n_q,), _f32_to_bf16_bytes(rng.uniform(-0.3, 0.3, size=(n_q,)).astype(np.float32)))
        for proj, ro, ci in (
            ("self_attn.q_proj", n_q * hd, h_dim),
            ("self_attn.k_proj", n_kv * hd, h_dim),
            ("self_attn.v_proj", n_kv * hd, h_dim),
            ("self_attn.o_proj", h_dim, n_q * hd),
        ):
            t[p + proj + ".weight"] = ("BF16", (ro, ci), _f32_to_bf16_bytes((rng.standard_normal((ro, ci)) * 0.05).astype(np.float32)))
            t[p + proj + ".bias"] = ("BF16", (ro,), _f32_to_bf16_bytes((rng.standard_normal((ro,)) * 0.01).astype(np.float32)))
        t[p + "mlp.router.weight"] = ("BF16", (n_exp, h_dim), _f32_to_bf16_bytes((rng.standard_normal((n_exp, h_dim)) * 0.05).astype(np.float32)))
        t[p + "mlp.router.bias"] = ("BF16", (n_exp,), _f32_to_bf16_bytes((rng.standard_normal((n_exp,)) * 0.01).astype(np.float32)))
        gw, gs = quantize_mxfp4_np((rng.standard_normal((n_exp, d_ff, h_dim)) * 0.05).astype(np.float32))
        uw, us = quantize_mxfp4_np((rng.standard_normal((n_exp, d_ff, h_dim)) * 0.05).astype(np.float32))
        dw, ds = quantize_mxfp4_np((rng.standard_normal((n_exp, h_dim, d_ff)) * 0.05).astype(np.float32))
        t[p + "mlp.experts.gate_proj.weight"] = (gw.dtype, gw.shape, gw.to_bytes())
        t[p + "mlp.experts.gate_proj.scales"] = (gs.dtype, gs.shape, gs.to_bytes())
        t[p + "mlp.experts.up_proj.weight"] = (uw.dtype, uw.shape, uw.to_bytes())
        t[p + "mlp.experts.up_proj.scales"] = (us.dtype, us.shape, us.to_bytes())
        t[p + "mlp.experts.down_proj.weight"] = (dw.dtype, dw.shape, dw.to_bytes())
        t[p + "mlp.experts.down_proj.scales"] = (ds.dtype, ds.shape, ds.to_bytes())
        t[p + "mlp.experts.gate_proj.bias"] = ("BF16", (n_exp, d_ff), _f32_to_bf16_bytes(np.zeros((n_exp, d_ff), dtype=np.float32)))
        t[p + "mlp.experts.up_proj.bias"] = ("BF16", (n_exp, d_ff), _f32_to_bf16_bytes(np.zeros((n_exp, d_ff), dtype=np.float32)))
        t[p + "mlp.experts.down_proj.bias"] = ("BF16", (n_exp, h_dim), _f32_to_bf16_bytes(np.zeros((n_exp, h_dim), dtype=np.float32)))
    _write_safetensors(src / "model.safetensors", t)

    remap_npz: Path | None = None
    if vocab_out is not None and vocab_out < vocab:
        # Deliberately non-identity kept IDs (shifted by +50) so missing new_to_old remap fails loudly!
        kept = (np.arange(vocab_out, dtype=np.int32) + 50) % vocab
        remap_npz = tmp_path / "remap_non_id.npz"
        np.savez(remap_npz, kept_old_ids=kept)
    return FastGptOssModel(src, vocab_out=vocab_out, vocab_remap_npz=remap_npz, compile_kernels=False)


class _HarmonyFakeTokenizer:
    def __init__(self) -> None:
        self.endoftext_id = 250
        self.return_token_id = 251
        self.end_token_id = 252
        self.call_token_id = 253
        self.eos_token_id = 251
        self.bos_token_id = 1
        self.final_stop_token_ids = frozenset({250, 251, 252, 253})
        self.analysis_stop_token_ids = frozenset({250, 251, 253})
        self.final_channel_seq = (240, 241, 242)

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        specials = {250, 251, 252, 253, 240, 241, 242}
        return " ".join(f"t{int(t)}" for t in ids if (not skip_special_tokens or int(t) not in specials))


class _MinimalGptOssEngine:
    """Thin FastGptOssEngine-compatible wrapper exposing real PrefixTree + encode_prompts on CPU."""

    def __init__(self, model: FastGptOssModel, *, chunk_tokens: int = 32) -> None:
        self.model = model
        self.tokenizer = _HarmonyFakeTokenizer()
        self.prefix_tree = PrefixTree(byte_budget=16 * 1024 * 1024, chunk_tokens=chunk_tokens, admission_min_hits=1)
        self.repeat_4gram_breaker = False

    def encode_prompts(
        self,
        prompts: list[Any],
        *,
        system_prompt: str | None = None,
        use_chat_template: bool = True,
        reasoning_effort: str = "low",
    ) -> list[list[int]]:
        out = []
        for p in prompts:
            s = str(p)
            base = [((ord(ch) + i) % 100) + 5 for i, ch in enumerate(s)]
            if system_prompt:
                base = [((ord(ch) + 3) % 100) + 5 for ch in system_prompt] + base
            out.append(base or [10, 11, 12])
        return out

    def _can_use_prefix_tree(self) -> bool:
        return FastGptOssEngine._can_use_prefix_tree(self)

    def _restore_b1_cache_from_match(self, match: Any, *, max_full_len: int) -> list[dict[str, Any]]:
        return FastGptOssEngine._restore_b1_cache_from_match(self, match, max_full_len=max_full_len)

    def _publish_chunks_into_tree(self, ptree: PrefixTree, ids_list: list[int], c1: list[dict[str, Any]], **kwargs: Any) -> int:
        return FastGptOssEngine._publish_chunks_into_tree(self, ptree, ids_list, c1, **kwargs)

    def _prepare_b1_cache_with_tree(self, prompt_ids: list[int], *, max_full_len: int, sightings: int = 1):
        return FastGptOssEngine._prepare_b1_cache_with_tree(
            self, prompt_ids, max_full_len=max_full_len, sightings=sightings
        )


# ---------------------------------------------------------------------------
# 1. `fs-yoiv` Part A: All 5 `GptOssRollingSlotBackend` Fixes + Batched Decode
# ---------------------------------------------------------------------------


def test_gpt_oss_rolling_2d_wrap_vocab_remap_prefix_tree_and_batched_decode_parity(tmp_path: Path) -> None:
    model = _make_tiny_gpt_oss_model(tmp_path, vocab=256, vocab_out=128)
    try:
        eng = _MinimalGptOssEngine(model, chunk_tokens=32)
        backend = GptOssRollingSlotBackend(eng, max_slots=4, doc_cap_full=512)
        assert backend._refill_min == 2

        shared_sys = "S" * 80
        prompts = [f"user prompt alpha {i}" for i in range(4)]
        reqs = [
            backend.prepare_request(
                [{"role": "user", "content": p}],
                max_tokens=6,
                temperature=0.0,
                top_p=1.0,
                seed=42,
                kwargs={"system_prompt": shared_sys, "reasoning_effort": "skip"},
            )
            for p in prompts
        ]
        # Verify radixflow_prefix_key populated on >= chunk_tokens prompt
        assert all(req.extra.get("radixflow_prefix_key") for req in reqs)

        # Reference sequential B=1 greedy run with explicit new_to_old remap
        ref_tokens: list[list[int]] = []
        for req in reqs:
            c1 = model.make_b1_cache(256, kv_mode="fp16")
            lg = model.forward_b1(mx.array([req.prompt_ids], dtype=mx.int32), c1, last_only=True)[0, 0]
            mx.eval(lg)
            t0 = int(model.new_to_old[int(mx.argmax(lg).item())])
            toks = [t0]
            for _ in range(req.max_tokens - 1):
                lg = model.forward_b1(mx.array([[toks[-1]]], dtype=mx.int32), c1, last_only=True)[0, 0]
                mx.eval(lg)
                toks.append(int(model.new_to_old[int(mx.argmax(lg).item())]))
            ref_tokens.append(toks)

        # Prefill 4 slots (slot 0 publishes PrefixTree, slots 1..3 reuse PrefixTree!)
        out0 = backend.prefill_slots([(i, reqs[i]) for i in range(4)])
        assert out0[0].reused_tokens == 0
        assert out0[1].reused_tokens >= 64
        assert out0[2].reused_tokens >= 64
        assert out0[3].reused_tokens >= 64

        gen_by_slot: dict[int, list[int]] = {i: list(out0[i].token_ids) for i in range(4)}
        for _ in range(8):
            active = [i for i in range(4) if not backend._slots[i].done]
            if not active:
                break
            step = backend.decode_step_slots(active)
            for sid, so in step.items():
                gen_by_slot[sid].extend(so.token_ids)

        # Batched decode MUST have fired and matched sequential B=1 greedy 100%!
        assert backend.batch_decode_steps_total >= 4
        for i in range(4):
            assert gen_by_slot[i] == ref_tokens[i], f"Slot {i} drift: {gen_by_slot[i]} != {ref_tokens[i]}"

        # Verify clean fallback to forward_b1 at B == 1 AND on q4_quarot caches
        backend.reset_cache()
        req_b1 = reqs[0]
        backend.prefill_slots([(0, req_b1)])
        backend.decode_step_slots([0])
        assert backend.b1_decode_steps_total >= 1 and backend._batch_cache is None

        # Verify q4_quarot cache skips batching cleanly
        backend.reset_cache()
        backend.prefill_slots([(0, reqs[0]), (1, reqs[1])])
        backend._slots[0].private_cache = model.make_b1_cache(256, kv_mode="q4_quarot")
        _ = model.forward_b1(mx.array([reqs[0].prompt_ids], dtype=mx.int32), backend._slots[0].private_cache, last_only=True)
        prev_batch = backend.batch_decode_steps_total
        backend.decode_step_slots([0, 1])
        assert backend.batch_decode_steps_total == prev_batch
        assert backend._batch_cache is None

        # Verify release_slot cleans up batched slot mid-wave without corrupting survivors
        backend.reset_cache()
        backend.prefill_slots([(0, reqs[0]), (1, reqs[1]), (2, reqs[2])])
        backend.decode_step_slots([0, 1, 2])
        assert backend._batch_cache is not None and len(backend._batch_slot_ids) == 3
        backend.release_slot(1)
        assert backend._batch_slot_ids == [0, 2]
        backend.release_slot(0)
        assert backend._batch_cache is None and backend._slots[2].private_cache is not None
        backend.release_slot(2)
        assert len(backend._slots) == 0
    finally:
        model.close()


def test_gpt_oss_rolling_harmony_channel_stop_grammar_and_loop_breaker() -> None:
    """Verify Harmony analysis->final stop tracking, json_schema grammar + FF, and 4-gram loop-breaker."""

    class _ScriptedModel:
        def __init__(self, seq: list[int]) -> None:
            self.seq = list(seq)
            self.idx = 0
            self.new_to_old = np.arange(256, dtype=np.int32)
            self.old_to_new = np.arange(256, dtype=np.int32)

        def make_b1_cache(self, max_full_len: int) -> list[dict[str, Any]]:
            return [{"is_full": True, "pos": 0, "cap": max_full_len}]

        def forward_b1(self, tokens: Any, cache: Any, last_only: bool = True) -> np.ndarray:
            assert hasattr(tokens, "shape") and tokens.ndim == 2
            tid = self.seq[min(self.idx, len(self.seq) - 1)]
            self.idx += 1
            lg = np.full((1, 1, 256), -10.0, dtype=np.float32)
            lg[0, 0, tid] = 10.0
            return lg

    # 1. Harmony channel tracking: <|end|> (252) in analysis MUST NOT stop; <|end|> AFTER final_channel_seq MUST stop!
    seq = [10, 252, 240, 241, 242, 30, 31, 252]
    m_harm = _ScriptedModel(seq)

    class _MockEng:
        def __init__(self, model: Any) -> None:
            self.model = model
            self.tokenizer = _HarmonyFakeTokenizer()
            self.prefix_tree = None
            self.repeat_4gram_breaker = True

        def encode_prompts(self, prompts: Any, **kwargs: Any) -> list[list[int]]:
            return [[1, 2, 3]]

    be = GptOssRollingSlotBackend(_MockEng(m_harm), max_slots=2)
    req = be.prepare_request("hi", max_tokens=20, temperature=0.0, top_p=1.0, seed=1, kwargs={"reasoning_effort": "low"})
    out = be.prefill_slots([(0, req)])[0]
    emitted = list(out.token_ids)
    while not out.done:
        out = be.decode_step_slots([0])[0]
        emitted.extend(out.token_ids)
    assert out.finish_reason == "stop"
    assert emitted == [10, 252, 240, 241, 242, 30, 31], f"Harmony channel stop mismatch: {emitted}"

    # 2. GrammarHelper + upfront FF + inline FF
    class _FakeMatcher:
        def __init__(self) -> None:
            self.consumed: list[int] = []
            self.stopped = False

        def consume_token(self, t: int) -> bool:
            self.consumed.append(int(t))
            if int(t) == 88:
                self.stopped = True
            return True

        def consume_tokens(self, ts: list[int]) -> bool:
            self.consumed.extend(int(t) for t in ts)
            if 88 in ts:
                self.stopped = True
            return True

        def compute_ff_tokens(self) -> list[int]:
            return [77, 88] if self.consumed == [66] else []

        def is_stopped(self) -> bool:
            return self.stopped

    class _FakeGrammar:
        upfront_ff = [55]

        def new_matcher(self) -> _FakeMatcher:
            return _FakeMatcher()

        def pick_valid_token(self, matcher: Any, logits_1d: Any, argmax_idx: int, **kwargs: Any) -> tuple[int, bool]:
            return 66, True

    class _GramEng(_MockEng):
        def get_grammar(self, schema: Any, **kwargs: Any) -> _FakeGrammar:
            return _FakeGrammar()

    be_g = GptOssRollingSlotBackend(_GramEng(_ScriptedModel([12, 13])), max_slots=2)
    req_g = be_g.prepare_request("hi", max_tokens=10, temperature=0.0, top_p=1.0, seed=1, kwargs={"json_schema": {"type": "object"}})
    assert req_g.upfront_tokens == [55]
    out_g = be_g.prefill_slots([(0, req_g)])[0]
    assert out_g.done is True and out_g.finish_reason == "stop"
    assert list(out_g.token_ids) == [55, 66, 77, 88]

    # 3. 4-gram loop-breaker penalty suppresses repeated 4-gram continuation
    class _LoopModel(_ScriptedModel):
        def forward_b1(self, tokens: Any, cache: Any, last_only: bool = True) -> np.ndarray:
            lg = np.full((1, 1, 256), -10.0, dtype=np.float32)
            lg[0, 0, 40] = 5.0   # repeated loop token
            lg[0, 0, 99] = 4.0   # clean escape token
            return lg

    be_l = GptOssRollingSlotBackend(_MockEng(_LoopModel([])), max_slots=2)
    req_l = be_l.prepare_request("hi", max_tokens=30, temperature=0.0, top_p=1.0, seed=1, kwargs={"reasoning_effort": "skip"})
    be_l.prefill_slots([(0, req_l)])
    # Seed 4 repeated 4-grams ending right before token 40
    st = be_l._slots[0]
    st.gen_toks = [11, 12, 13, 40] * 5 + [11, 12, 13]
    out_l = be_l.decode_step_slots([0])[0]
    assert out_l.token_ids == (99,), f"Loop breaker failed to penalize repeated token 40: got {out_l.token_ids}"


def test_cold_head_grammar_fallback_penalizes_hot_tokens_once() -> None:
    """WARNING 1: Cold-head grammar fallback MUST NOT double-penalize hot tokens under 4-gram loop-breaker."""

    class _PrunedColdModel:
        def __init__(self) -> None:
            self.new_to_old = np.array([10, 11, 40, 13], dtype=np.int32)
            self.old_to_new = np.full(64, -1, dtype=np.int32)
            for ni, oi in enumerate(self.new_to_old):
                self.old_to_new[int(oi)] = ni
            self._cold_lm_head = {"present": True}
            self._last_hf_2d = None

        def make_b1_cache(self, max_full_len: int) -> list[dict[str, Any]]:
            return [{"is_full": True, "pos": 0, "cap": max_full_len}]

        def forward_b1(self, tokens: Any, cache: Any, last_only: bool = True) -> np.ndarray:
            # Hot token orig_id=40 (pruned idx=2) has raw logit 10.0; others -5.0.
            # With single 8.0 penalty -> 10.0 - 8.0 = +2.0 > cold token 50's 0.0.
            # With double 16.0 penalty -> 10.0 - 16.0 = -6.0 < 0.0 (BUG!).
            lg = np.array([[[-5.0, -5.0, 10.0, -5.0]]], dtype=np.float32)
            return lg

        def compute_full_logits_1d(self, pruned_logits: np.ndarray, **kwargs: Any) -> np.ndarray:
            full = np.full(64, -20.0, dtype=np.float32)
            for ni, oi in enumerate(self.new_to_old):
                full[int(oi)] = pruned_logits[ni]
            full[50] = 0.0  # cold candidate token
            return full

        def compute_candidate_logits_1d(
            self, cids: np.ndarray, pruned_logits: np.ndarray, **kwargs: Any
        ) -> np.ndarray:
            full = self.compute_full_logits_1d(pruned_logits)
            return np.array([full[int(c)] for c in cids], dtype=np.float32)

    observed: dict[str, Any] = {}

    class _InspectGrammar:
        upfront_ff: list[int] = []

        def new_matcher(self) -> Any:
            class _M:
                def consume_token(self, t: int) -> bool:
                    return True

                def compute_ff_tokens(self) -> list[int]:
                    return []

                def is_stopped(self) -> bool:
                    return False

            return _M()

        def pick_valid_token(
            self,
            matcher: Any,
            logits_1d: Any,
            argmax_idx: int,
            *,
            full_logits_1d: Any = None,
            full_candidate_logits_fn: Any = None,
            **kwargs: Any,
        ) -> tuple[int, bool]:
            observed["pruned"] = logits_1d().copy()
            observed["full"] = full_logits_1d().copy()
            observed["cand"] = full_candidate_logits_fn(np.array([40, 50], dtype=np.int32)).copy()
            return 40, True

    class _ColdEng:
        def __init__(self) -> None:
            self.model = _PrunedColdModel()
            self.tokenizer = _HarmonyFakeTokenizer()
            self.prefix_tree = None
            self.repeat_4gram_breaker = True

        def encode_prompts(self, prompts: Any, **kwargs: Any) -> list[list[int]]:
            return [[1, 2, 3]]

        def get_grammar(self, schema: Any, **kwargs: Any) -> _InspectGrammar:
            return _InspectGrammar()

    be = GptOssRollingSlotBackend(_ColdEng(), max_slots=2)
    req = be.prepare_request("hi", max_tokens=20, temperature=0.0, top_p=1.0, seed=1, kwargs={"json_schema": {"type": "object"}})
    be.prefill_slots([(0, req)])
    st = be._slots[0]
    st.done = False
    st.gen_toks = [11, 12, 13, 40] * 5 + [11, 12, 13]
    st.pending_input = [13]
    pen = be._repeat_penalties(st)[40]
    assert pen > 0.0
    _ = be.decode_step_slots([0])

    # Single penalty (never double-penalized): pruned, full, and candidate logits for hot token 40
    # MUST all equal `10.0 - pen` (NOT `10.0 - 2 * pen`)!
    expected_hot = 10.0 - float(pen)
    assert observed["pruned"][2] == pytest.approx(expected_hot, abs=1e-4)
    assert observed["full"][40] == pytest.approx(expected_hot, abs=1e-4)
    assert observed["cand"][0] == pytest.approx(expected_hot, abs=1e-4)
    assert observed["cand"][1] == pytest.approx(0.0, abs=1e-4)


# ---------------------------------------------------------------------------
# 2. `fs-yoiv` Part B: Apple10 SWA-128 Mask Bound & `_prefill_b1_suffix`
# ---------------------------------------------------------------------------


def test_swa_mask_bounded_under_1024x1152_across_all_prefill_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _make_tiny_gpt_oss_model(tmp_path, vocab=256, vocab_out=None)
    try:
        mask_shapes: list[tuple[int, int]] = []
        orig_mask = model._make_swa_additive_mask

        def _spy_mask(l_q: int, kv_len: int, dtype: Any) -> Any:
            mask_shapes.append((int(l_q), int(kv_len)))
            return orig_mask(l_q, kv_len, dtype)

        monkeypatch.setattr(model, "_make_swa_additive_mask", _spy_mask)
        # Force Apple10 SDPA SWA path
        monkeypatch.setattr(model, "_is_m5_nax_moe", True)

        # 1. Long 2300-token forward_b1 prefill
        toks_2300 = mx.array([[(i % 200) + 1 for i in range(2300)]], dtype=mx.int32)
        c1 = model.make_b1_cache(2400, kv_mode="fp16")
        lg = model.forward_b1(toks_2300, c1, last_only=True)
        mx.eval(lg)
        assert mask_shapes, "Expected SWA mask to be invoked"
        for l_q, kv_len in mask_shapes:
            assert l_q <= 1024 and kv_len <= 1152, f"SWA mask exceeded 1024x1152 cap: ({l_q}, {kv_len})"

        # 2. Direct _swa_prefill_attn call with l_q=1500 still tiles <= 1024x1152!
        mask_shapes.clear()
        q = mx.zeros((1, model.n_q, 1500, model.hd), dtype=mx.float16)
        k = mx.zeros((1, model.n_kv, 1600, model.hd), dtype=mx.float16)
        v = mx.zeros((1, model.n_kv, 1600, model.hd), dtype=mx.float16)
        out_swa = model._swa_prefill_attn(q, k, v, model.layers[0])
        mx.eval(out_swa)
        assert out_swa.shape == (1, model.n_q, 1500, model.hd)
        for l_q, kv_len in mask_shapes:
            assert l_q <= 1024 and kv_len <= 1152, f"Direct _swa_prefill_attn mask exceeded cap: ({l_q}, {kv_len})"

        # 3. prefill_batch_suffixes with suffix > 1024 tokens stays <= 1024x1152!
        mask_shapes.clear()
        sp = model.compute_shared_prefix([5, 6, 7, 8])
        bc = model.alloc_batch_cache(sp, B=1, suf_max=1300, max_dec=4)
        suf_1300 = [(i % 200) + 1 for i in range(1300)]
        lg_bs = model.prefill_batch_suffixes([suf_1300], bc)
        mx.eval(lg_bs)
        for l_q, kv_len in mask_shapes:
            assert l_q <= 1024 and kv_len <= 1152, f"prefill_batch_suffixes mask exceeded cap: ({l_q}, {kv_len})"
    finally:
        model.close()


def test_prefill_b1_suffix_chunking_and_prefix_tree_publish_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _make_tiny_gpt_oss_model(tmp_path, vocab=256, vocab_out=None)
    try:
        ct = 64
        ids = [(i * 7 + 3) % 240 + 1 for i in range(ct * 4 + 12)]
        eng = _MinimalGptOssEngine(model, chunk_tokens=ct)
        eng._prefill_b1_suffix = lambda tok_ids, c1: FastGptOssEngine._prefill_b1_suffix(eng, tok_ids, c1)  # type: ignore[attr-defined]

        # Cold publish + suffix prefill via _prefill_b1_suffix
        c1, p_len1, hit1 = eng._prepare_b1_cache_with_tree(ids, max_full_len=len(ids) + 8, sightings=1)
        assert not hit1 and p_len1 == ct * 4
        lg_cold = eng._prefill_b1_suffix(ids[p_len1:], c1)  # type: ignore[attr-defined]

        # Warm restore + suffix prefill must match cold logits exactly
        c2, p_len2, hit2 = eng._prepare_b1_cache_with_tree(ids, max_full_len=len(ids) + 8, sightings=1)
        assert hit2 and p_len2 == ct * 4
        lg_warm = eng._prefill_b1_suffix(ids[p_len2:], c2)  # type: ignore[attr-defined]

        # Direct unchunked forward_b1 reference must match
        c_ref = model.make_b1_cache(len(ids) + 8, kv_mode="fp16")
        lg_ref = model.forward_b1(mx.array([ids], dtype=mx.int32), c_ref, last_only=True)[0]
        mx.eval(lg_cold, lg_warm, lg_ref)
        np.testing.assert_allclose(
            np.asarray(lg_cold.astype(mx.float32)),
            np.asarray(lg_warm.astype(mx.float32)),
            atol=1e-4,
            rtol=1e-4,
        )
        np.testing.assert_allclose(
            np.asarray(lg_warm.astype(mx.float32)),
            np.asarray(lg_ref.astype(mx.float32)),
            atol=2e-2,
            rtol=2e-2,
        )

        # Fallback chunking inside _prefill_b1_suffix for duck-typed models without _supports_chunked_prefill
        monkeypatch.setattr(model, "_supports_chunked_prefill", False)
        monkeypatch.setenv("FAST_GPT_OSS_PREFILL_CHUNK", "64")
        c_fb = model.make_b1_cache(len(ids) + 8, kv_mode="fp16")
        lg_fb = eng._prefill_b1_suffix(ids, c_fb)  # type: ignore[attr-defined]
        mx.eval(lg_fb)
        np.testing.assert_allclose(
            np.asarray(lg_fb.astype(mx.float32)),
            np.asarray(lg_ref.astype(mx.float32)),
            atol=2e-2,
            rtol=2e-2,
        )
    finally:
        model.close()
