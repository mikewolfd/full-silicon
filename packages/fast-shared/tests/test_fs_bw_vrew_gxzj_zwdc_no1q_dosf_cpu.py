"""Comprehensive pure-CPU regression tests for Lane BW:
- `fs-vrew` (engine.py grammar+penalty Top-(P+1)+O(|C|) & rolling.py Part A2 + Part B)
- `fs-gxzj` Part B (rolling wired_limit/OOM dense fallback, existing-tip tag/pin & no zombie k6 revival, Qwen4 non-streaming session_id)
- `fs-no1q` (_estimate_resident_weight_gib offload slab, _resolve_slc_b_star sub-2b cold_codec, per-bucket sparse_kv_uma_plan)
- `fs-dosf` Part A (_on_memory_shed _active_pass safety guard & DiskBackedShardedEmbedding._row_cache clear)
- `fs-zwdc` Parts A & B (LiveMemoryGovernor escalation/mild-hold, PrefixTree pin_key intact disk-pin guard, SubprocessIdleEngineManager zero-spawn/fail-closed pin rollback, Qwen3/Qwen4 rolling prefill pin & slot rollback)
"""

from __future__ import annotations

from collections import OrderedDict
import gc
import os
from pathlib import Path
import site
import subprocess
import sys
from threading import Lock
import types
from types import SimpleNamespace
from typing import Any
import weakref

import mlx.core as mx
import numpy as np
import pytest

import fast_qwen4 as fq4
from fast_qwen4 import engine as fq4_engine_mod
from fast_qwen4 import rolling as fq4_rolling_mod
from fast_qwen4.model import ColdLMHeadWrapper, estimate_resident_model_bytes
from fast_shared.cold_head import (
    BitWovenQ8ColdLMHead,
    pack_q8_g64_to_hi4_lo4,
    save_q8_g64_bitwoven_safetensors,
)
from fast_shared.grammar import (
    GrammarHelper,
    apply_loop_breaker_penalties_1d,
)
from fast_shared.prefix_disk import PrefixDiskStore
from fast_shared.prefix_tree import ROOT_KEY, PrefixMatch, PrefixTree, chain_key
from fast_shared.runtime_lessons import (
    EngineMemoryLifecycle,
    HostMemorySnapshot,
    LiveMemoryGovernor,
    MemoryAdaptation,
    _scale_held_b_slots,
    set_active_mlx_cache_limit_mb,
)
from fast_shared.sparse_kv import (
    SparseKvCapabilities,
    sparse_kv_runtime_overhead_bytes,
)


@pytest.fixture(autouse=True)
def _force_cpu() -> Any:
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    mx.random.seed(2026)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(prev)


def _make_tokens(seed: int, n: int, *, offset: int = 10) -> list[int]:
    rng = np.random.default_rng(seed)
    return [int(offset + (x % 4000)) for x in rng.integers(0, 4000, size=n)]


def _build_bitwoven_fixture(
    tmp_path: Path,
    *,
    vocab: int = 4096,
    dim: int = 128,
    seed: int = 202612,
    boost_rows: dict[int, float] | None = None,
) -> tuple[Path, Path, np.ndarray, mx.array]:
    rng = np.random.default_rng(seed)
    w_np = (rng.standard_normal((vocab, dim)) * 0.05).astype(np.float32)
    anchor = rng.standard_normal((dim,)).astype(np.float32)
    anchor /= max(float(np.linalg.norm(anchor)), 1e-6)
    for rid, scale in (boost_rows or {}).items():
        w_np[int(rid)] = anchor * float(scale)
    qw, qs, qb = mx.quantize(
        mx.array(w_np, dtype=mx.bfloat16), group_size=64, bits=8, mode="affine"
    )
    mx.eval(qw, qs, qb)
    packed = pack_q8_g64_to_hi4_lo4(qw, qs, qb)
    hi_p = tmp_path / f"hi4_{seed}.safetensors"
    lo_p = tmp_path / f"lo4_{seed}.safetensors"
    save_q8_g64_bitwoven_safetensors(hi_p, lo_p, packed)
    return hi_p, lo_p, anchor, mx.array(anchor, dtype=mx.bfloat16)


class _StubGrammarHelper(GrammarHelper):
    def __init__(self, vocab: int, *, eos_id: int = 0) -> None:
        self.ltok = SimpleNamespace(vocab_size=int(vocab))
        self.new_to_old = np.arange(vocab, dtype=np.int32)
        self.eos_token_id = int(eos_id)
        self._is_identity_vocab = True
        self._sparse_inverse = None


class _StubMatcher:
    def __init__(self, allowed_ids: np.ndarray) -> None:
        self._allowed = np.sort(np.asarray(allowed_ids, dtype=np.int32).reshape(-1))
        self._allowed_set = set(int(x) for x in self._allowed.tolist())

    def is_stopped(self) -> bool:
        return False

    def is_accepting(self) -> bool:
        return False

    def allowed_token_ids(self) -> np.ndarray:
        return self._allowed

    def validate_tokens(self, toks: Any) -> int:
        for t in toks:
            if int(t) not in self._allowed_set:
                return 0
        return len(toks)

    def consume_token(self, tok_id: int) -> bool:
        return int(tok_id) in self._allowed_set

    def try_consume_tokens(self, toks: Any) -> int:
        return len(toks) if self.validate_tokens(toks) == len(toks) else 0

    def compute_ff_tokens(self) -> list[int]:
        return []

    def rollback(self, n: int) -> None:
        del n


class _ToyTok:
    def __init__(self, vocab_size: int = 4096, eos_id: int = 0) -> None:
        self.vocab_size = int(vocab_size)
        self.mapped_vocab_size = int(vocab_size)
        self.eos_token_id = int(eos_id)
        self.bos_token_id = int(eos_id)
        self.endoftext_id = int(eos_id)

    def encode(self, text: str, allow_special: bool = False) -> list[int]:
        del allow_special
        return [1 + (ord(c) % max(1, self.vocab_size - 1)) for c in text] or [1]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        del skip_special_tokens
        return " ".join(f"tok{int(i)}" for i in ids)


class _ScriptedQwen4Model(fq4.Qwen4LanguageModel):
    def __init__(
        self,
        hidden_size: int,
        vocab_size: int,
        head: Any,
        step_hidden_fn: Any,
        *,
        eos_id: int = 0,
        dtype: mx.Dtype = mx.bfloat16,
    ) -> None:
        cfg = fq4.Qwen4Config(
            hidden_size=hidden_size,
            vocab_size=vocab_size,
            num_hidden_layers=0,
            layer_types=[],
            hc_count=1,
            hc_lowrank=hidden_size,
            ple_layer_ids=[],
            eos_token_id=eos_id,
            bos_token_id=eos_id,
            num_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=16,
        )
        super().__init__(cfg)
        self.active_vocab_size = vocab_size
        self.sample_indices = None
        self.lm_head = head
        self.hyper_connection_mixer = lambda h: h
        self._step_hidden_fn = step_hidden_fn
        self._dtype = dtype
        self._hist: dict[int, list[int]] = {}

    def make_rolling_cache(
        self,
        capacity: int,
        b_slots: int,
        *,
        gdn_state_mode: str = "int8_ef4",
        kv_mode: str = "bf16",
    ) -> Any:
        self._hist = {s: [] for s in range(b_slots)}
        cache = super().make_rolling_cache(
            capacity, b_slots, gdn_state_mode=gdn_state_mode, kv_mode=kv_mode
        )
        hist = self._hist

        class _Reset:
            def reset_slots(self, slot_ids: Any) -> None:
                for s in slot_ids:
                    hist[int(s)] = []

        cache.ple_states[-1] = _Reset()  # type: ignore[assignment]
        return cache

    def forward_streams(self, inputs: Any, cache: Any = None, **kw: Any) -> mx.array:
        del cache
        host_ids = kw.get("host_token_ids")
        arr = np.asarray(inputs if host_ids is None else host_ids)
        b, t = arr.shape
        slots = tuple(range(b)) if kw.get("slot_ids") is None else tuple(kw["slot_ids"])
        lens = [t] * b if kw.get("valid_lengths") is None else list(kw["valid_lengths"])
        h_dim = int(self.config.hidden_size)
        out = np.zeros((b, t, h_dim), dtype=np.float32)
        for r, (s, w) in enumerate(zip(slots, lens)):
            h = self._hist.setdefault(s, [])
            for k in range(w):
                h.append(int(arr[r, k]))
                out[r, k] = self._step_hidden_fn(h[0], len(h) - 1, list(h))
        return mx.array(out, dtype=self._dtype)


# =============================================================================
# 1. `fs-vrew`: engine.py grammar+penalty Top-(P+1)+O(|C|) & rolling.py A2 + B
# =============================================================================


def test_vrew_engine_choose_grammar_with_penalties_top_p_plus_1_and_oc_slicing_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Removing `helper is None` from `engine.py._choose` eliminates full SSD scans under grammar+penalties."""
    vocab, dim = 4096, 128
    # Ranked top tokens: 50 > 51 > 52 > 53 > 54 > 120 > ...
    hi_p, lo_p, _anchor, x_row = _build_bitwoven_fixture(
        tmp_path,
        vocab=vocab,
        dim=dim,
        seed=901,
        boost_rows={50: 4.0, 51: 3.6, 52: 3.3, 53: 3.0, 54: 2.7, 120: 2.2},
    )
    mx.eval(x_row)

    pen_map = {50: 12.0, 51: 12.0, 52: 12.0, 53: 12.0}
    monkeypatch.setattr(fq4_engine_mod, "compute_loop_breaker_penalties", lambda *a, **kw: dict(pen_map))

    with BitWovenQ8ColdLMHead(
        hi_p, lo_p, active_vocab_size=vocab, hi4_resident=True, lo4_resident=False
    ) as bw:
        full_ref = np.asarray(bw.compute_full_logits_1d(x_row).astype(mx.float32))
        pen_work, expected_unmasked = apply_loop_breaker_penalties_1d(
            full_ref, pen_map, np.arange(vocab, dtype=np.int32)
        )
        assert int(np.argmax(full_ref)) == 50
        assert expected_unmasked == 54

        full_calls = [0]
        rows_read: list[int] = []
        orig_full = bw.compute_full_logits_1d
        orig_read = bw._read_stored_rows

        def _spy_full(h: Any) -> mx.array:
            full_calls[0] += 1
            return orig_full(h)

        def _spy_read(stored_idx: np.ndarray) -> Any:
            rows_read.append(int(np.asarray(stored_idx).size))
            return orig_read(stored_idx)

        bw.compute_full_logits_1d = _spy_full  # type: ignore[method-assign]
        bw._read_stored_rows = _spy_read  # type: ignore[method-assign]

        wrap = ColdLMHeadWrapper(bw)
        eng = fq4.FastQwen4Engine.__new__(fq4.FastQwen4Engine)
        eng.model = SimpleNamespace(
            lm_head=wrap,
            sample_indices=None,
            _cold_lm_head=None,
            lm_head_argmax=lambda r, telemetry=False, valid_mask=None: (
                r,
                wrap.argmax_batch(r.reshape(1, -1))[0],
            ),
        )
        eng.new_to_old = np.arange(vocab, dtype=np.int32)
        eng.old_to_new = np.arange(vocab, dtype=np.int32)
        eng.stop_ids = frozenset({0})
        eng.tokenizer = _ToyTok(vocab)
        helper = _StubGrammarHelper(vocab)

        # Case A: Grammar ALLOWS penalized winner 54 -> Top-(P+1) only, 0 full scans!
        allowed_a = np.array([54, 120, 200, 300], dtype=np.int32)
        rows_read.clear()
        picked_a, masked_a = eng._choose(
            x_row,
            [50, 51, 52, 53],
            helper,
            _StubMatcher(allowed_a),
            temperature=0.0,
            top_p=1.0,
            rng=np.random.default_rng(0),
            telemetry=False,
            loop_abort=True,
            scored_argmax=50,
        )
        assert picked_a == 54
        assert masked_a is None
        assert full_calls[0] == 0
        st_a = dict(bw.last_stats)
        assert int(st_a["lo4_bytes_full"]) / max(1, int(st_a["lo4_bytes_read"])) >= 5.0

        # Case B: Grammar REJECTS penalized winner 54 (K=32 allowed including penalized 50 & unpenalized 120)
        # -> Top-(P+1) + O(|C|) active_candidate_logits_cold (subtracting penalties!), 0 full scans!
        allowed_b = np.unique(
            np.concatenate([np.array([50, 120], dtype=np.int32), np.arange(500, 530, dtype=np.int32)])
        )[:32]
        assert allowed_b.size == 32 and 54 not in allowed_b
        expected_b = int(allowed_b[int(np.argmax(pen_work[allowed_b]))])
        assert expected_b == 120  # token 50 penalized -12.0 loses to unpenalized 120!

        rows_read.clear()
        picked_b, _ = eng._choose(
            x_row,
            [50, 51, 52, 53],
            helper,
            _StubMatcher(allowed_b),
            temperature=0.0,
            top_p=1.0,
            rng=np.random.default_rng(0),
            telemetry=False,
            loop_abort=True,
            scored_argmax=50,
        )
        assert picked_b == expected_b
        assert full_calls[0] == 0
        assert sum(rows_read) == 32
        st_b = dict(bw.last_stats)
        lo4_full = int(st_b["lo4_bytes_full"])
        row_b = max(1, lo4_full // vocab)
        total_b_read = int(st_b["lo4_bytes_read"]) + sum(rows_read) * row_b
        assert lo4_full / max(1, total_b_read) >= 5.0


def test_vrew_rolling_grammar_reject_oc_slicing_and_penalized_sibling_top_p_plus_1_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rolling `FastQwen4RollingEngine._run_pass` on `ColdLMHeadWrapper` uses O(|C|) slicing on grammar
    rejects (Part A2) and Top-(P+1) for penalized slots while keeping `argmax_batch` for siblings (Part B)."""
    vocab, dim = 4096, 128
    hi_p, lo_p, anchor, x_row = _build_bitwoven_fixture(
        tmp_path,
        vocab=vocab,
        dim=dim,
        seed=902,
        boost_rows={50: 4.0, 51: 3.6, 52: 3.3, 53: 3.0, 54: 2.7, 120: 2.2},
    )
    mx.eval(x_row)

    with BitWovenQ8ColdLMHead(
        hi_p, lo_p, active_vocab_size=vocab, hi4_resident=True, lo4_resident=False
    ) as bw:
        full_ref = np.asarray(bw.compute_full_logits_1d(x_row).astype(mx.float32))
        assert int(np.argmax(full_ref)) == 50

        full_calls = [0]
        rows_read: list[int] = []
        orig_full = bw.compute_full_logits_1d
        orig_read = bw._read_stored_rows

        def _spy_full(h: Any) -> mx.array:
            full_calls[0] += 1
            return orig_full(h)

        def _spy_read(stored_idx: np.ndarray) -> Any:
            rows_read.append(int(np.asarray(stored_idx).size))
            return orig_read(stored_idx)

        bw.compute_full_logits_1d = _spy_full  # type: ignore[method-assign]
        bw._read_stored_rows = _spy_read  # type: ignore[method-assign]

        class _CountingColdWrap(ColdLMHeadWrapper):
            def __init__(self, ch: Any) -> None:
                super().__init__(ch)
                self.argmax_batch_calls = 0
                self.call_count = 0

            def __call__(self, x: mx.array) -> mx.array:
                self.call_count += 1
                return super().__call__(x)

            def argmax_batch(self, x: mx.array) -> mx.array:
                self.argmax_batch_calls += 1
                return super().argmax_batch(x)

        wrap = _CountingColdWrap(bw)
        model = _ScriptedQwen4Model(
            dim,
            vocab,
            wrap,
            lambda _tag, _s, _h: anchor.copy(),
            dtype=mx.bfloat16,
        )
        helper = _StubGrammarHelper(vocab)

        # Part A2: 2 grammar slots — doc 0 accepts 50, doc 1 rejects 50 (K=32 allowed -> picks 120).
        allowed_accept = np.array([50, 120], dtype=np.int32)
        allowed_reject = np.unique(
            np.concatenate([np.array([120], dtype=np.int32), np.arange(600, 631, dtype=np.int32)])
        )[:32]
        assert 50 not in allowed_reject and allowed_reject.size == 32
        exp_doc1 = int(allowed_reject[int(np.argmax(full_ref[allowed_reject]))])
        assert exp_doc1 == 120

        class _PerDoc:
            def __init__(self, helpers: list[Any], matchers: list[Any]) -> None:
                self._h = helpers
                self._m = matchers

            def helper_for_doc(self, i: int) -> Any:
                return self._h[i]

            def new_matcher_for_doc(self, i: int, consume_upfront: bool = False) -> Any:
                del consume_upfront
                return self._m[i]

            def upfront_ff_for_doc(self, i: int) -> list[int]:
                del i
                return []

            def schema_group_for_doc(self, i: int) -> None:
                del i
                return None

        with fq4.FastQwen4Engine(model=model, tokenizer=_ToyTok(vocab), prefill_chunk_size=16) as eng:
            roll = fq4.FastQwen4RollingEngine(eng, b_slots=2, capacity=64, refill_min=1, prefix_budget_bytes=0)
            st = roll.generate_batch([], max_tokens=1).stats
            st["admission_order"] = []
            rows_read.clear()
            items = roll._run_pass(
                [[1], [2]],
                [1, 1],
                phase="answer",
                per_doc_grammar=_PerDoc([helper, helper], [_StubMatcher(allowed_accept), _StubMatcher(allowed_reject)]),  # type: ignore[arg-type]
                stop_ids_per_doc=[frozenset((0,)), frozenset((0,))],
                think_close_id=None,
                temperature=0.0,
                top_p=1.0,
                seed=None,
                collect_telemetry=False,
                loop_abort=False,
                pass_capacity=64,
                stats=st,
            )
            assert [list(it.token_ids) for it in items] == [[50], [exp_doc1]]
            assert full_calls[0] == 0
            assert wrap.call_count == 0
            assert wrap.argmax_batch_calls == 1
            assert sum(rows_read) == 32
            assert vocab / sum(rows_read) >= 50.0

            # Part B: Mixed wave with Slot 0 penalized (P=4, both unconstrained & grammar-reject)
            # and Slot 1 non-penalized (keeps argmax_batch)!
            pen_map = {50: 12.0, 51: 12.0, 52: 12.0, 53: 12.0}
            pen_work, exp_pen_tok = apply_loop_breaker_penalties_1d(
                full_ref, pen_map, np.arange(vocab, dtype=np.int32)
            )
            assert exp_pen_tok == 54

            # Trigger penalty ONLY on doc 0 (whose output_ids starts with token 50 on step 1).
            def _selective_pen(ids: list[int], **_kw: Any) -> dict[int, float]:
                return dict(pen_map) if (len(ids) >= 1 and ids[0] == 50) else {}

            monkeypatch.setattr(fq4_engine_mod, "compute_loop_breaker_penalties", _selective_pen)

            # Doc 0 unconstrained (emits 50 on step 0, then penalized -> emits 54 on step 1).
            # Doc 1 grammar-constrained (emits 120 on step 0, then unpenalized -> emits 120 on step 1 via argmax_batch + O(|C|)).
            wrap.argmax_batch_calls = 0
            wrap.call_count = 0
            full_calls[0] = 0
            rows_read.clear()
            st2 = roll.generate_batch([], max_tokens=1).stats
            st2["admission_order"] = []
            items2 = roll._run_pass(
                [[1], [2]],
                [2, 2],
                phase="answer",
                per_doc_grammar=_PerDoc([None, helper], [None, _StubMatcher(allowed_reject)]),  # type: ignore[arg-type]
                stop_ids_per_doc=[frozenset((0,)), frozenset((0,))],
                think_close_id=None,
                temperature=0.0,
                top_p=1.0,
                seed=None,
                collect_telemetry=False,
                loop_abort=True,
                pass_capacity=64,
                stats=st2,
            )
            assert list(items2[0].token_ids) == [50, 54]
            assert list(items2[1].token_ids) == [exp_doc1, exp_doc1]
            assert full_calls[0] == 0
            assert wrap.call_count == 0
            # Step 0 ran argmax_batch for both slots; Step 1 ran argmax_batch for non-penalized doc 1!
            assert wrap.argmax_batch_calls == 2
            st_pen = dict(bw.last_stats)
            assert int(st_pen["lo4_bytes_full"]) / max(1, int(st_pen["lo4_bytes_read"])) >= 5.0
            assert sum(rows_read) == 64  # 2 steps x 32 candidates for grammar-rejected doc 1!

            # Also verify grammar-constrained penalized slot whose penalized winner 54 is REJECTED by grammar:
            # picks exact penalized allowed token (120, not penalized 50!) with 0 full scans!
            allowed_pen_rej = np.unique(
                np.concatenate([np.array([50, 120], dtype=np.int32), np.arange(700, 730, dtype=np.int32)])
            )[:32]
            exp_pen_rej = int(allowed_pen_rej[int(np.argmax(pen_work[allowed_pen_rej]))])
            assert exp_pen_rej == 120

            monkeypatch.setattr(fq4_engine_mod, "compute_loop_breaker_penalties", lambda *a, **kw: dict(pen_map))
            wrap.argmax_batch_calls = 0
            wrap.call_count = 0
            full_calls[0] = 0
            st3 = roll.generate_batch([], max_tokens=1).stats
            st3["admission_order"] = []
            items3 = roll._run_pass(
                [[1], [2]],
                [1, 1],
                phase="answer",
                per_doc_grammar=_PerDoc(
                    [helper, helper],
                    [_StubMatcher(allowed_pen_rej), _StubMatcher(np.array([54, 120], dtype=np.int32))],
                ),  # type: ignore[arg-type]
                stop_ids_per_doc=[frozenset((0,)), frozenset((0,))],
                think_close_id=None,
                temperature=0.0,
                top_p=1.0,
                seed=None,
                collect_telemetry=False,
                loop_abort=True,
                pass_capacity=64,
                stats=st3,
            )
            assert [list(it.token_ids) for it in items3] == [[120], [54]]
            assert full_calls[0] == 0
            assert wrap.call_count == 0


# =============================================================================
# 2. `fs-gxzj` Part B: wired_limit/OOM fallback, existing-tip tag/pin, no zombie k6, session_id
# =============================================================================


def _make_tiny_qwen4_config() -> fq4.Qwen4Config:
    return fq4.Qwen4Config(
        hidden_size=32,
        vocab_size=64,
        num_hidden_layers=1,
        layer_types=["full_attention"],
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        indexer_head_dim=16,
        indexer_n_heads=2,
        indexer_budget=8,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        hc_count=1,
        hc_lowrank=16,
        ple_layer_ids=[],
        eos_token_id=0,
        bos_token_id=0,
        num_experts=2,
        num_experts_per_tok=1,
        moe_intermediate_size=16,
    )


def test_gxzj_b1_rolling_run_pass_wired_limit_and_sparse_pool_oom_auto_fallback_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`FastQwen4RollingEngine._run_pass` honors `wired_limit_bytes` and falls back to dense on pool OOM in 'auto'."""
    cfg = _make_tiny_qwen4_config()
    model = fq4.Qwen4LanguageModel(cfg)
    avail_caps = SparseKvCapabilities(
        available=True,
        platform="darwin",
        supports_placement_sparse=True,
        same_as_default_device=True,
        page_size_bytes=16384,
        mlx_version="0.31.1",
        reason="ok",
    )
    monkeypatch.setattr(fq4_rolling_mod, "probe_sparse_kv_capabilities", lambda: avail_caps)
    monkeypatch.setattr(fq4_rolling_mod, "host_phys_memory_bytes", lambda *a, **kw: 24 << 30)

    pool_inits: list[int] = []

    class _BoomPool:
        def __init__(self, *, budget_bytes: int, **_kw: Any) -> None:
            pool_inits.append(int(budget_bytes))
            raise MemoryError("simulated MTLHeap OOM")

    monkeypatch.setattr(fq4_rolling_mod, "SparseKvPagePool", _BoomPool)

    with fq4.FastQwen4Engine(model=model, tokenizer=_ToyTok(64), prefill_chunk_size=16) as eng:
        # 1) 24 GB host + 12 GiB FAST_WORKER_SAFE_WIRED_LIMIT_BYTES + 11.5 GiB weights ->
        #    Two-Cap rejects BEFORE even instantiating SparseKvPagePool (0 pool inits)!
        monkeypatch.setenv("FAST_WORKER_SAFE_WIRED_LIMIT_BYTES", str(12 << 30))
        roll_auto = fq4.FastQwen4RollingEngine(
            eng,
            b_slots=1,
            capacity=128,
            prefix_budget_bytes=0,
            ple_cache_bytes=0,
            use_placement_sparse="auto",
            resident_weight_gib=11.5,
        )
        res_wired = roll_auto.generate_batch([[1, 2, 3]], max_tokens=1, enable_thinking=False)
        assert len(res_wired.items) == 1
        assert res_wired.stats["sparse_kv"]["active"] is False
        assert res_wired.stats["sparse_kv"]["reason"] == "insufficient_uma_headroom"
        assert pool_inits == []

        # Strict mode (`use_placement_sparse=True`) MUST raise MemoryError under the same wired cap!
        roll_strict = fq4.FastQwen4RollingEngine(
            eng,
            b_slots=1,
            capacity=128,
            prefix_budget_bytes=0,
            ple_cache_bytes=0,
            use_placement_sparse=True,
            resident_weight_gib=11.5,
        )
        with pytest.raises(MemoryError):
            roll_strict.generate_batch([[1, 2, 3]], max_tokens=1, enable_thinking=False)

        # 2) Unset env, set `engine._limits.lifecycle.effective_wired_limit_bytes = 12 GiB` -> also honored!
        monkeypatch.delenv("FAST_WORKER_SAFE_WIRED_LIMIT_BYTES", raising=False)
        orig_limits = eng._limits
        eng._limits = SimpleNamespace(
            _active=False,
            lifecycle=SimpleNamespace(effective_wired_limit_bytes=12 << 30),
        )
        try:
            res_lim = roll_auto.generate_batch([[1, 2, 3]], max_tokens=1, enable_thinking=False)
            assert res_lim.stats["sparse_kv"]["active"] is False
            assert res_lim.stats["sparse_kv"]["reason"] == "insufficient_uma_headroom"
            assert pool_inits == []
        finally:
            eng._limits = orig_limits

        # 3) Generous headroom (4 GiB weights, no tight wired cap), simulated MTLHeap OOM in SparseKvPagePool:
        #    'auto' falls back cleanly to dense; True still raises MemoryError!
        roll_oom_auto = fq4.FastQwen4RollingEngine(
            eng,
            b_slots=1,
            capacity=128,
            prefix_budget_bytes=0,
            ple_cache_bytes=0,
            use_placement_sparse="auto",
            resident_weight_gib=4.0,
        )
        res_oom = roll_oom_auto.generate_batch([[1, 2, 3]], max_tokens=1, enable_thinking=False)
        assert len(res_oom.items) == 1
        assert len(pool_inits) == 1
        assert res_oom.stats["sparse_kv"]["active"] is False
        assert res_oom.stats["sparse_kv"]["reason"] == "insufficient_uma_headroom"

        roll_oom_strict = fq4.FastQwen4RollingEngine(
            eng,
            b_slots=1,
            capacity=128,
            prefix_budget_bytes=0,
            ple_cache_bytes=0,
            use_placement_sparse=True,
            resident_weight_gib=4.0,
        )
        with pytest.raises(MemoryError, match="MTLHeap OOM"):
            roll_oom_strict.generate_batch([[1, 2, 3]], max_tokens=1, enable_thinking=False)


def test_gxzj_b2_publish_qwen4_existing_tip_tags_pins_and_no_zombie_k6_revival_cpu(
    tmp_path: Path,
) -> None:
    """Early `has_snapshot(tip_key)` returns tag session/pin cache_control; orphaned empty `k5` with
    orphaned child `k6` never zombie-revives stale `k6`."""
    ct = 256
    toks = _make_tokens(77, 6 * ct)
    chunks = [tuple(toks[i * ct : (i + 1) * ct]) for i in range(6)]
    keys: list[str] = []
    ck = ROOT_KEY
    for c in chunks:
        ck = chain_key(ck, c)
        keys.append(ck)
    k1, k2, k3, k4, k5, k6 = keys

    # (a) Already-present `tip_key` tags Session B + pins cache_control + anonymous untags!
    ds = PrefixDiskStore(
        tmp_path / "b2_sess_disk",
        disk_byte_budget=16 << 20,
        min_disk_tokens=1024,
        admission_min_hits=2,
    )
    try:
        pt = PrefixTree(
            chunk_tokens=ct,
            byte_budget=64 << 20,
            admission_min_hits=1,
            max_pinned_ratio=0.50,
            disk_store=ds,
        )
        qsa_a = {0: mx.zeros((1, 4), dtype=mx.float32)}
        snap_a = {"gdn": {}, "ple": {}, "last_streams": mx.ones((1, 4), dtype=mx.float32)}
        pub, lk, _, already = fq4_rolling_mod._publish_qwen4_ram_chain_locked(
            pt,
            tip_key=k1,
            chunks_toks=[chunks[0]],
            tokens_seq=toks[:ct],
            target_len=ct,
            qsa_snaps=qsa_a,  # type: ignore[arg-type]
            snap_payload=snap_a,
            deepest=True,
            session_id="sess-A",
        )
        assert pub is True and lk == k1 and already is False
        assert pt._nodes[k1].sessions == {"sess-A"}
        assert len(pt._pinned_entries) == 0

        # Session B hits early `has_snapshot(k1)` with cache_control -> MUST tag sess-B AND pin k1!
        pub_b, lk_b, _, already_b = fq4_rolling_mod._publish_qwen4_ram_chain_locked(
            pt,
            tip_key=k1,
            chunks_toks=[chunks[0]],
            tokens_seq=toks[:ct],
            target_len=ct,
            qsa_snaps=qsa_a,  # type: ignore[arg-type]
            snap_payload=snap_a,
            deepest=True,
            session_id="sess-B",
            cache_control={"type": "ephemeral", "ttl": "1h"},
        )
        assert pub_b is False and lk_b == k1 and already_b is True
        assert pt._nodes[k1].sessions == {"sess-A", "sess-B"}
        assert len(pt._pinned_entries) == 1

        # Releasing sess-A with evict=True MUST preserve k1 for active sess-B!
        pt.release_session("sess-A", evict=True)
        assert pt.has_snapshot(k1) is True
        assert pt._nodes[k1].sessions == {"sess-B"}

        # Anonymous (`session_id=None`) call to `publish_qwen4_prefix_snapshot` upgrades to shared untagged!
        pub_anon, lk_anon, _ = fq4_rolling_mod.publish_qwen4_prefix_snapshot(
            None,
            None,  # type: ignore[arg-type]
            0,
            mx.ones((1, 4), dtype=mx.float32),
            prefix_tree=pt,
            tokens=toks[:ct],
            target_len=ct,
            disk_store=ds,
            session_id=None,
        )
        assert pub_anon is False and lk_anon == k1
        assert pt._nodes[k1].sessions is None
        pt.release_session("sess-B", evict=True)
        assert pt.has_snapshot(k1) is True
    finally:
        ds.close()

    # (b) Orphaned empty RAM placeholder `k5` with orphaned child `k6` (`children > 0`, `not tip_chain_intact`):
    ds2 = PrefixDiskStore(
        tmp_path / "b2_orphan_disk",
        disk_byte_budget=16 << 20,
        min_disk_tokens=1024,
        admission_min_hits=2,
    )
    try:
        pt2 = PrefixTree(
            chunk_tokens=ct,
            byte_budget=64 << 20,
            admission_min_hits=1,
            disk_store=ds2,
        )
        # Put intact disk segment k1..k4 on disk.
        ok_d = ds2.put(
            chain_key=k4,
            parent_chain_key=ROOT_KEY,
            first_chunk_key=k1,
            start_depth=1,
            end_depth=4,
            chunk_tokens=ct,
            tokens=[list(c) for c in chunks[:4]],
            chunks=[(), (), (), {"q": np.ones((4,), dtype=np.float32)}],
            snapshot={"last_streams": np.ones((1, 4), dtype=np.float32)},
            payload_bytes=128,
            pin_session=True,
        )
        assert ok_d is True

        # Insert empty RAM placeholder k5 anchored on disk k4, and child k6 with stale last_streams=7.0!
        nk5 = pt2.insert(parent=k4, depth=5, tokens=chunks[4], chunk=())
        assert nk5 == k5
        stale_qsa6 = {0: mx.full((1, 4), 7.0, dtype=mx.float32)}
        nk6 = pt2.insert(parent=k5, depth=6, tokens=chunks[5], chunk=stale_qsa6)
        assert nk6 == k6
        assert pt2.attach_snapshot(
            k6, {"gdn": {}, "ple": {}, "last_streams": mx.full((1, 4), 7.0, dtype=mx.float32)}
        )
        assert pt2._nodes[k5].children == 1

        # Simulate disk LRU evicting k4 -> k5 is now an orphaned empty placeholder with orphaned child k6!
        ds2.delete(k4)
        assert pt2.has_snapshot(k5) is False
        assert pt2.has_snapshot(k6) is False
        assert pt2._ram_or_disk_chain_intact_unlocked(k5) is False

        # Re-publish attempt on orphaned empty k5 with orphaned child k6 MUST abort cleanly
        # and NEVER insert k1..k4 or zombie-revive stale k6!
        fresh_qsa5 = {0: mx.full((1, 4), 2.0, dtype=mx.float32)}
        fresh_snap5 = {"gdn": {}, "ple": {}, "last_streams": mx.full((1, 4), 2.0, dtype=mx.float32)}
        pub5, lk5, n_ins5, already5 = fq4_rolling_mod._publish_qwen4_ram_chain_locked(
            pt2,
            tip_key=k5,
            chunks_toks=chunks[:5],
            tokens_seq=toks[: 5 * ct],
            target_len=5 * ct,
            qsa_snaps=fresh_qsa5,  # type: ignore[arg-type]
            snap_payload=fresh_snap5,
            deepest=True,
        )
        assert (pub5, lk5, n_ins5, already5) == (False, None, 0, False)
        assert pt2.has_snapshot(k5) is False
        assert pt2.has_snapshot(k6) is False
        assert set(pt2._nodes.keys()) == {k5, k6}  # 0 leaked k1..k4 ancestors!
        m_after = pt2.match(toks, limit=6 * ct, needs_snapshot=True)
        assert int(m_after.reused_tokens) == 0
    finally:
        ds2.close()


def test_gxzj_b3_qwen4_non_streaming_generate_batch_forwards_session_id_cpu() -> None:
    """`FastQwen4Engine.generate_batch` and `FastQwen4RollingEngine.generate_batch` declare & forward `session_id`
    into `PrefixTree` when `n_docs == 1` (and stay untagged when `n_docs > 1`)."""
    from fast_shared.anthropic_api import _fn_has_explicit_kwarg

    assert _fn_has_explicit_kwarg(fq4.FastQwen4Engine.generate_batch, "session_id") is True
    assert _fn_has_explicit_kwarg(fq4.FastQwen4RollingEngine.generate_batch, "session_id") is True

    cfg = _make_tiny_qwen4_config()
    model = fq4.Qwen4LanguageModel(cfg)
    ptree = PrefixTree(chunk_tokens=256, byte_budget=64 << 20, admission_min_hits=1)
    prompt_a = [1 + (i % 60) for i in range(260)]
    prompt_b = [2 + (i % 60) for i in range(260)]
    k1_a = chain_key(ROOT_KEY, tuple(prompt_a[:256]))
    k1_b = chain_key(ROOT_KEY, tuple(prompt_b[:256]))

    with fq4.FastQwen4Engine(
        model=model,
        tokenizer=_ToyTok(64),
        prefill_chunk_size=128,
        prefix_budget_bytes=64 << 20,
    ) as eng:
        eng.prefix_tree = ptree
        # Two hits on prompt_a (1st admits chunk, 2nd publishes) under session_id="sess-A".
        eng.generate_batch([prompt_a], max_tokens=1, use_chat_template=False, enable_thinking=False, session_id="sess-A")
        eng.generate_batch([prompt_a], max_tokens=1, use_chat_template=False, enable_thinking=False, session_id="sess-A")
        assert ptree.has_snapshot(k1_a) is True
        assert ptree._nodes[k1_a].sessions == {"sess-A"}

        # Session B hits the same prefix -> shares ownership so releasing sess-A keeps k1_a!
        eng.generate_batch([prompt_a], max_tokens=1, use_chat_template=False, enable_thinking=False, session_id="sess-B")
        assert ptree._nodes[k1_a].sessions == {"sess-A", "sess-B"}
        ptree.release_session("sess-A", evict=True)
        assert ptree.has_snapshot(k1_a) is True
        assert ptree._nodes[k1_a].sessions == {"sess-B"}

        # Multi-doc batch (`n_docs == 2`) MUST NOT attribute docs to a single session_id!
        eng.generate_batch([prompt_b, prompt_b], max_tokens=1, use_chat_template=False, enable_thinking=False, session_id="sess-multi")
        assert ptree.has_snapshot(k1_b) is True
        assert ptree._nodes[k1_b].sessions is None


# =============================================================================
# 3. `fs-no1q`: offload slab weight, sub-2b cold_codec SLC B*, per-bucket UMA plan
# =============================================================================


def test_no1q_resident_weight_offload_slab_slc_sub2_bpw_and_per_bucket_uma_plan_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All 3 `fs-no1q` fixes in `fast_qwen4.rolling`."""
    # 1. `_estimate_resident_weight_gib` matches `estimate_resident_model_bytes` (600 MiB vs 600 MiB).
    mib = 1 << 20
    store_unmirrored = SimpleNamespace(resident_cold_nbytes=500 * mib)
    adapter_unmirrored = SimpleNamespace(
        is_omx_xort=True,
        resident_nbytes=100 * mib,
        resident_cold_nbytes=0,
        _offload=store_unmirrored,
    )
    model_unmirrored = SimpleNamespace(
        layers=[SimpleNamespace(mlp=SimpleNamespace(switch_mlp=adapter_unmirrored))],
        _cold_expert_offload_ratio=0.5,
    )
    model_b = estimate_resident_model_bytes(model_unmirrored)
    roll_gib = fq4_rolling_mod._estimate_resident_weight_gib(model_unmirrored)
    assert model_b == 600 * mib
    assert roll_gib is not None
    assert round(float(roll_gib) * (1 << 30)) == 600 * mib

    # Mirrored case (`ad_cold_res == st_cold_res`): MUST NOT double count (stays 600 MiB, not 1100 MiB)!
    store_mirrored = SimpleNamespace(resident_cold_nbytes=500 * mib)
    adapter_mirrored = SimpleNamespace(
        is_omx_xort=True,
        resident_nbytes=600 * mib,
        resident_cold_nbytes=500 * mib,
        _offload=store_mirrored,
    )
    model_mirrored = SimpleNamespace(
        layers=[SimpleNamespace(mlp=SimpleNamespace(switch_mlp=adapter_mirrored))],
        _cold_expert_offload_ratio=0.5,
    )
    assert estimate_resident_model_bytes(model_mirrored) == 600 * mib
    roll_mir_gib = fq4_rolling_mod._estimate_resident_weight_gib(model_mirrored)
    assert roll_mir_gib is not None
    assert round(float(roll_mir_gib) * (1 << 30)) == 600 * mib

    # 2. `_resolve_slc_b_star` reads `cold_codec` with `e8cw_1500_ufp8` (B*=8) & `xort1_l8_ufp8` (B*=13)
    #    on 24 MiB SLC while preserving legacy `cold_format` fallback.
    def _moe_stub(omx_cfg: dict[str, Any]) -> Any:
        return SimpleNamespace(
            config=SimpleNamespace(
                num_experts=256,
                num_experts_per_tok=8,
                hidden_size=2048,
                moe_intermediate_size=512,
                omx_xort=omx_cfg,
            )
        )

    b_e8 = fq4_rolling_mod._resolve_slc_b_star(
        _moe_stub({"cold_codec": "e8cw_1500_ufp8", "hot_format": "none"}), slc_mib=24.0
    )
    b_x1 = fq4_rolling_mod._resolve_slc_b_star(
        _moe_stub({"cold_codec": "xort1_l8_ufp8", "hot_format": "none"}), slc_mib=24.0
    )
    b_legacy = fq4_rolling_mod._resolve_slc_b_star(
        _moe_stub({"cold_format": "e8cw_1500_ufp8", "hot_format": "none"}), slc_mib=24.0
    )
    assert b_e8 == 8
    assert b_x1 == 13
    assert b_legacy == 8

    # 3. `sparse_kv_uma_plan(runtime_overhead_bytes=None)` evaluated on a 48 GB host computes per-bucket
    #    runtime overhead matching 8 GB and 16 GB hosts for BOTH bf16 and q4_quarot!
    avail_caps = SparseKvCapabilities(
        available=True,
        platform="darwin",
        supports_placement_sparse=True,
        same_as_default_device=True,
        page_size_bytes=16384,
        mlx_version="0.31.1",
        reason="ok",
    )
    monkeypatch.setattr(fq4_rolling_mod, "probe_sparse_kv_capabilities", lambda: avail_caps)

    full_layers = [
        SimpleNamespace(
            is_linear=False,
            self_attn=SimpleNamespace(n_kv_heads=2, head_dim=256),
        )
        for _ in range(12)
    ]
    fake_model = SimpleNamespace(
        layers=full_layers,
        config=SimpleNamespace(num_key_value_heads=2, head_dim=256),
    )
    fake_eng = SimpleNamespace(model=fake_model, tokenizer=None, prefix_disk_store=None, kv_mode="bf16")

    # 5.65 GB (~5.2619 GiB) 8 GB pack & 11.56 GB (~10.766 GiB) 16 GB pack evaluated on 48 GB vs 8/16 GB hosts:
    for kv_mode in ("bf16", "q4_quarot"):
        for pack_gb, target_bucket in ((5.65, 8), (11.56, 16)):
            weight_gib = (pack_gb * 1_000_000_000.0) / float(1 << 30)
            monkeypatch.setattr(fq4_rolling_mod, "host_phys_memory_bytes", lambda *a, **kw: 48 << 30)
            roll_48 = fq4.FastQwen4RollingEngine(
                fake_eng,  # type: ignore[arg-type]
                b_slots=1,
                capacity=4096,
                prefix_budget_bytes=0,
                ple_cache_bytes=0,
                use_placement_sparse="auto",
                resident_weight_gib=weight_gib,
            )
            plan_48 = roll_48.sparse_kv_uma_plan(avg_seq_len=2048, capacity=4096, kv_mode=kv_mode)

            monkeypatch.setattr(
                fq4_rolling_mod,
                "host_phys_memory_bytes",
                lambda *a, _tb=target_bucket, **kw: _tb << 30,
            )
            roll_native = fq4.FastQwen4RollingEngine(
                fake_eng,  # type: ignore[arg-type]
                b_slots=1,
                capacity=4096,
                prefix_budget_bytes=0,
                ple_cache_bytes=0,
                use_placement_sparse="auto",
                resident_weight_gib=weight_gib,
            )
            plan_native = roll_native.sparse_kv_uma_plan(avg_seq_len=2048, capacity=4096, kv_mode=kv_mode)

            row_48 = next(r for r in plan_48["uma_fit"]["buckets"] if r["bucket_gb"] == target_bucket)
            row_native = next(
                r for r in plan_native["uma_fit"]["buckets"] if r["bucket_gb"] == target_bucket
            )
            assert row_48 == row_native
            assert row_48["sparse_fits"] is True
            assert row_48["sparse_headroom_mib"] > 0.0

        # Explicit integer override MUST still apply uniformly across all buckets!
        monkeypatch.setattr(fq4_rolling_mod, "host_phys_memory_bytes", lambda *a, **kw: 48 << 30)
        roll_ov = fq4.FastQwen4RollingEngine(
            fake_eng,  # type: ignore[arg-type]
            b_slots=1,
            capacity=4096,
            prefix_budget_bytes=0,
            ple_cache_bytes=0,
            use_placement_sparse="auto",
            resident_weight_gib=5.0,
        )
        p_0 = roll_ov.sparse_kv_uma_plan(avg_seq_len=2048, capacity=4096, kv_mode=kv_mode, runtime_overhead_bytes=0)
        p_1g = roll_ov.sparse_kv_uma_plan(
            avg_seq_len=2048, capacity=4096, kv_mode=kv_mode, runtime_overhead_bytes=1 << 30
        )
        for r0, r1 in zip(p_0["uma_fit"]["buckets"], p_1g["uma_fit"]["buckets"]):
            assert abs((r0["sparse_headroom_mib"] - r1["sparse_headroom_mib"]) - 1024.0) < 0.05
        # Default per-bucket overhead on 8 GB vs 48 GB differs by 640 MiB (1024 - 384).
        p_auto = roll_ov.sparse_kv_uma_plan(avg_seq_len=2048, capacity=4096, kv_mode=kv_mode)
        r0_8 = next(r for r in p_0["uma_fit"]["buckets"] if r["bucket_gb"] == 8)
        ra_8 = next(r for r in p_auto["uma_fit"]["buckets"] if r["bucket_gb"] == 8)
        assert abs((r0_8["sparse_headroom_mib"] - ra_8["sparse_headroom_mib"]) - (sparse_kv_runtime_overhead_bytes(8 << 30) / (1 << 20))) < 0.05


# =============================================================================
# 4. `fs-dosf` Part A: _on_memory_shed _active_pass guard & _row_cache clear
# =============================================================================


def test_dosf_a_memory_shed_frees_idle_ple_row_cache_and_guards_active_pass_cpu() -> None:
    """`_on_memory_shed` frees idle PLE caches + `_row_cache`, prevents 2x duplication, and guards `_active_pass`."""
    class _FakePLECache:
        def __init__(self, tag: str) -> None:
            self.tag = tag
            self.budget_bytes = 1024
            self.cleared = 0

        def clear(self) -> None:
            self.cleared += 1

    created: list[_FakePLECache] = []

    class _FakeRowTable:
        def __init__(self) -> None:
            self._row_cache: OrderedDict[int, np.ndarray] = OrderedDict({1: np.zeros(4, dtype=np.uint16)})
            self._row_cache_lock = Lock()

    tbl = _FakeRowTable()

    cfg = fq4.Qwen4Config(
        hidden_size=32,
        vocab_size=64,
        num_hidden_layers=0,
        layer_types=[],
        hc_count=1,
        hc_lowrank=16,
        ple_layer_ids=[],
        eos_token_id=0,
        bos_token_id=0,
        num_experts=2,
        num_experts_per_tok=1,
        moe_intermediate_size=16,
    )
    model = fq4.Qwen4LanguageModel(cfg)
    model.ple_embeddings = {0: tbl}

    with fq4.FastQwen4Engine(model=model, tokenizer=_ToyTok(64), prefill_chunk_size=16) as eng:
        def _fake_get_ple() -> dict[int, Any]:
            if eng._ple_packed_caches is None:
                pc = _FakePLECache(f"gen{len(created)}")
                created.append(pc)
                eng._ple_packed_caches = {0: pc}  # type: ignore[assignment]
            return eng._ple_packed_caches  # type: ignore[return-value]

        eng._get_ple_packed_caches = _fake_get_ple  # type: ignore[method-assign]
        pc1 = _fake_get_ple()[0]
        pc1_ref = weakref.ref(pc1)

        roll_idle = fq4.FastQwen4RollingEngine(
            eng, b_slots=1, capacity=64, prefix_budget_bytes=0, ple_cache_bytes=0
        )
        roll_idle.ple_cache_bytes = 1024
        roll_idle._uses_shared_ple_caches = True
        roll_idle.ple_packed_caches = {0: pc1}  # type: ignore[dict-item]
        eng._rolling_cache[(1, "int8_ef4")] = roll_idle

        # 1) With idle rolling engine: `_on_memory_shed()` frees `pc1` completely and clears `_row_cache`.
        del pc1
        created.clear()
        eng._on_memory_shed()
        gc.collect()
        assert eng._ple_packed_caches is None
        assert roll_idle.ple_packed_caches == {}
        assert pc1_ref() is None
        assert len(tbl._row_cache) == 0

        # Subsequent single-turn + rolling re-adopt share 1 single instance (never 2x caches!).
        pc2 = eng._get_ple_packed_caches()[0]
        adopted = roll_idle._active_ple_packed_caches()
        assert adopted[0] is pc2

        # 2) With active rolling engine (`_active_pass is not None`): shed MUST NOT tear out `pc2`
        #    or drop `eng._ple_packed_caches` (preventing 2x simultaneous caches), while still clearing `_row_cache`!
        tbl._row_cache[2] = np.ones(4, dtype=np.uint16)
        roll_idle._active_pass = SimpleNamespace()  # type: ignore[assignment]

        # Also add a sibling idle rolling engine pointing to the same shared `pc2`:
        roll_sib_idle = fq4.FastQwen4RollingEngine(
            eng, b_slots=2, capacity=64, prefix_budget_bytes=0, ple_cache_bytes=0
        )
        roll_sib_idle.ple_cache_bytes = 1024
        roll_sib_idle._uses_shared_ple_caches = True
        roll_sib_idle.ple_packed_caches = {0: pc2}  # type: ignore[dict-item]
        eng._rolling_cache[(2, "int8_ef4")] = roll_sib_idle

        clears_before = pc2.cleared
        eng._on_memory_shed()
        assert roll_idle.ple_packed_caches.get(0) is pc2
        assert eng._ple_packed_caches is not None and eng._ple_packed_caches.get(0) is pc2
        assert pc2.cleared == clears_before  # active cache was NOT cleared out from under in-flight wave!
        assert roll_sib_idle.ple_packed_caches == {}  # sibling idle rolling released its dict ref
        assert len(tbl._row_cache) == 0  # `_row_cache` still cleared cleanly!
        # Single-turn request after shed reuses the exact same `pc2` (no 2x cache allocation!)
        assert eng._get_ple_packed_caches()[0] is pc2
        # Direct `clear_ple_packed_caches()` on active rolling also guards `_active_pass` unless `force=True`.
        roll_idle.clear_ple_packed_caches()
        assert roll_idle.ple_packed_caches.get(0) is pc2
        roll_idle._active_pass = None


# =============================================================================
# 5. `fs-zwdc` Part A: LiveMemoryGovernor escalation & mild hysteresis_hold
# =============================================================================


def _make_snap(
    *,
    host_gb: int = 24,
    phys_frac: float = 0.50,
    headroom_frac: float = 0.40,
    pressure_level: str = "normal",
) -> HostMemorySnapshot:
    # Decimal GB basis matches `compute_memory_adaptation` cap basis (`host_gb * 10^9`).
    host_b = host_gb * 1_000_000_000
    phys_b = int(host_b * phys_frac)
    avail_b = int(host_b * headroom_frac)
    return HostMemorySnapshot(
        platform="darwin",
        page_size_bytes=16384,
        host_mem_bytes=host_b,
        available_bytes=avail_b,
        healthy_bytes=avail_b,
        phys_footprint_bytes=phys_b,
        compressed_bytes=0,
        file_backed_bytes=2 << 30,
        inactive_bytes=1 << 30,
        file_cache_minimum_bytes=256 << 20,
        free_pages=1024,
        speculative_pages=0,
        external_pages=1024,
        purgeable_pages=0,
        internal_pages=1024,
        compressor_pages=0,
        compressed_pages=0,
        compression_credit_bytes=0,
        pressure_level=pressure_level,  # type: ignore[arg-type]
        pressure_code={"normal": 1, "warning": 2, "warn": 2, "critical": 4}.get(pressure_level, 0),
        uma_fraction=phys_frac,
        host_headroom_fraction=headroom_frac,
        source="mach_host_statistics64",
    )


def test_zwdc_a1_live_governor_no_escalation_poisoning_hysteresis_and_concurrent_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`_last_applied_tier` must not advance upward on `hysteresis_hold` or `allow_shed_and_clear=False`."""
    import fast_shared.bench as bench_mod
    import fast_shared.embeddings as emb_mod

    sheds = [0]
    clears = [0]
    monkeypatch.setattr(emb_mod, "set_mlx_cache_limit", lambda mb, **_kw: int(mb) << 20)
    monkeypatch.setattr(bench_mod, "clear_mlx_arena", lambda *_a, **_kw: clears.__setitem__(0, clears[0] + 1))

    now_t = [100.0]
    monkeypatch.setattr("fast_shared.runtime_lessons.time.monotonic", lambda: now_t[0])

    # (1) Single-threaded: warn(apply=True) -> critical(apply=False) -> clean hysteresis_hold(apply=True)
    #     -> real critical(apply=True) within shed_cooldown_sec MUST fire shed & clear!
    gov = LiveMemoryGovernor(
        shed_cooldown_sec=5.0,
        clean_polls_to_relax=2,
        static_weight_aware=False,
        respect_env=False,
        shed_callbacks=[lambda: sheds.__setitem__(0, sheds[0] + 1)],
    )
    snap_warn = _make_snap(phys_frac=0.73, headroom_frac=0.20, pressure_level="normal")
    snap_crit = _make_snap(phys_frac=0.82, headroom_frac=0.05, pressure_level="critical")
    snap_clean = _make_snap(phys_frac=0.35, headroom_frac=0.55, pressure_level="normal")

    a1 = gov.adapt(8, 256, apply_mlx=True, snapshot=snap_warn)
    assert a1.throttle_tier == "warn"
    assert sheds[0] == 1 and clears[0] == 1

    now_t[0] = 100.5
    a2 = gov.adapt(8, 256, apply_mlx=False, snapshot=snap_crit)
    assert a2.throttle_tier == "critical"

    now_t[0] = 101.0
    a3 = gov.adapt(8, 256, apply_mlx=True, snapshot=snap_clean)
    assert a3.throttle_tier == "critical" and a3.reason.startswith("hysteresis_hold:")
    assert sheds[0] == 1 and clears[0] == 1

    now_t[0] = 101.5
    a4 = gov.adapt(8, 256, apply_mlx=True, snapshot=snap_crit)
    assert a4.throttle_tier == "critical" and not a4.reason.startswith("hysteresis_hold:")
    assert sheds[0] == 2
    assert clears[0] == 2
    assert gov.shed_suppressed_by_cooldown == 0

    # (2) Concurrent cached fast-path racing poll-epoch owner (`allow_shed_and_clear=False` then `True`):
    sheds[0] = 0
    clears[0] = 0
    now_t[0] = 200.0
    gov2 = LiveMemoryGovernor(
        shed_cooldown_sec=5.0,
        clean_polls_to_relax=2,
        static_weight_aware=False,
        respect_env=False,
        shed_callbacks=[lambda: sheds.__setitem__(0, sheds[0] + 1)],
    )
    gov2.adapt(8, 256, apply_mlx=True, snapshot=snap_warn)
    assert sheds[0] == 1 and clears[0] == 1

    now_t[0] = 201.0
    a_crit = MemoryAdaptation(
        b_slots=2,
        cache_limit_mb=0,
        should_clear_cache=True,
        throttle_tier="critical",
        uma_fraction=0.85,
        headroom_fraction=0.05,
        pressure_level=4,
        reason="uma_ceiling_exceeded",
    )
    # Fast-path call with allow_shed_and_clear=False MUST NOT poison `_last_applied_tier`!
    gov2._apply_mlx_limits(a_crit, now=now_t[0], allow_shed_and_clear=False)
    assert sheds[0] == 1 and clears[0] == 1
    # Poll-epoch owner arrives immediately after with allow_shed_and_clear=True -> fires escalation!
    gov2._apply_mlx_limits(a_crit, now=now_t[0], allow_shed_and_clear=True)
    assert sheds[0] == 2
    assert clears[0] == 2
    assert gov2.shed_suppressed_by_cooldown == 0


def test_zwdc_a2_live_governor_mild_hysteresis_hold_scaling_and_os_warning_preserve_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`mild` hysteresis hold scales `b_slots` to `(b0 * 3) // 4` unless `os_warning_trim_cache_preserve_slots`."""
    assert _scale_held_b_slots(8, 1, "mild", 12, "approaching_uma_or_filecache_min") == 6
    assert _scale_held_b_slots(8, 1, "mild", 12, "hysteresis_hold:approaching_uma_or_filecache_min") == 6
    assert _scale_held_b_slots(8, 1, "mild", 16, "os_warning_trim_cache_preserve_slots") == 8
    assert _scale_held_b_slots(8, 1, "mild", 16, "hysteresis_hold:hysteresis_hold:os_warning_trim_cache_preserve_slots") == 8

    now_t = [300.0]
    monkeypatch.setattr("fast_shared.runtime_lessons.time.monotonic", lambda: now_t[0])

    # 1. `approaching_uma_or_filecache_min` mild -> hysteresis_hold at smaller `base_b_slots=8` returns 6
    #    on BOTH fresh poll AND cached fast-path!
    gov = LiveMemoryGovernor(
        poll_interval_sec=1.0,
        clean_polls_to_relax=3,
        static_weight_aware=False,
        respect_env=False,
    )
    snap_mild = _make_snap(phys_frac=0.65, headroom_frac=0.25, pressure_level="normal")
    snap_clean = _make_snap(phys_frac=0.35, headroom_frac=0.55, pressure_level="normal")

    m0 = gov.adapt(16, 256, apply_mlx=False, snapshot=snap_mild)
    assert m0.throttle_tier == "mild"
    assert m0.reason == "approaching_uma_or_filecache_min"
    assert m0.b_slots == 12

    now_t[0] = 302.0
    m1_fresh = gov.adapt(8, 256, apply_mlx=False, snapshot=snap_clean)
    assert m1_fresh.throttle_tier == "mild"
    assert m1_fresh.reason.startswith("hysteresis_hold:")
    assert m1_fresh.b_slots == 6

    now_t[0] = 302.1  # within poll_interval_sec -> cached fast-path!
    m1_fast = gov.adapt(8, 256, apply_mlx=False)
    assert m1_fast.throttle_tier == "mild"
    assert m1_fast.b_slots == 6

    # 2. `os_warning_trim_cache_preserve_slots` mild -> preserves `b_slots == 8` on BOTH fresh & cached!
    gov_os = LiveMemoryGovernor(
        poll_interval_sec=1.0,
        clean_polls_to_relax=3,
        static_weight_aware=False,
        respect_env=False,
    )
    snap_os_warn = _make_snap(phys_frac=0.10, headroom_frac=0.45, pressure_level="warning")
    o0 = gov_os.adapt(16, 256, apply_mlx=False, snapshot=snap_os_warn)
    assert o0.throttle_tier == "mild"
    assert o0.reason == "os_warning_trim_cache_preserve_slots"
    assert o0.b_slots == 16

    now_t[0] = 310.0
    o1_fresh = gov_os.adapt(8, 256, apply_mlx=False, snapshot=snap_clean)
    assert o1_fresh.throttle_tier == "mild"
    assert o1_fresh.b_slots == 8

    now_t[0] = 310.1
    o1_fast = gov_os.adapt(8, 256, apply_mlx=False)
    assert o1_fast.throttle_tier == "mild"
    assert o1_fast.b_slots == 8


def test_zwdc_a3_decoupled_applied_tier_preserves_cache_relaxation_and_lifecycle_ceiling_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Decoupling `_last_applied_tier` from `_last_shed_applied_tier` preserves cache relaxation (`PROBE1A`, `PROBE1B`)
    and `EngineMemoryLifecycle.tighten_cache_limit` ceiling protection (`PROBE1C`) without losing shed escalation."""
    import fast_shared.bench as bench_mod

    state = {"cache": 512 << 20, "wired": 0}
    clears = [0]
    sheds = [0]

    def _set_cache_limit(val: int) -> int:
        prev, state["cache"] = state["cache"], int(val)
        return prev

    def _set_wired_limit(val: int) -> int:
        prev, state["wired"] = state["wired"], int(val)
        return prev

    fake_mlx = types.ModuleType("mlx")
    fake_core = types.ModuleType("mlx.core")
    fake_core.set_cache_limit = _set_cache_limit  # type: ignore[attr-defined]
    fake_core.set_wired_limit = _set_wired_limit  # type: ignore[attr-defined]
    fake_core.clear_cache = lambda: None  # type: ignore[attr-defined]
    fake_core.device_info = lambda: {  # type: ignore[attr-defined]
        "memory_size": 24 << 30,
        "max_recommended_working_set_size": 20 << 30,
    }
    fake_mlx.core = fake_core  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx", fake_mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", fake_core)
    monkeypatch.setattr(bench_mod, "clear_mlx_arena", lambda *_a, **_kw: clears.__setitem__(0, clears[0] + 1))

    now_t = [500.0]
    monkeypatch.setattr("fast_shared.runtime_lessons.time.monotonic", lambda: now_t[0])

    snap_clean = _make_snap(phys_frac=0.30, headroom_frac=0.60, pressure_level="normal")
    snap_warn = _make_snap(phys_frac=0.73, headroom_frac=0.20, pressure_level="normal")
    snap_crit = _make_snap(phys_frac=0.85, headroom_frac=0.05, pressure_level="critical")

    prev_global = set_active_mlx_cache_limit_mb(None)
    try:
        # PROBE1A: none(512, apply=True) -> critical(apply=False) -> hysteresis_hold:critical(apply=True)
        #          -> none(512, apply=True) relaxes cache back to 512 MiB with _last_cache_preserved_external == False!
        state["cache"] = 512 << 20
        gov = LiveMemoryGovernor(
            poll_interval_sec=0.0,
            shed_cooldown_sec=5.0,
            clean_polls_to_relax=2,
            static_weight_aware=False,
            respect_env=False,
            shed_callbacks=[lambda: sheds.__setitem__(0, sheds[0] + 1)],
        )
        a0 = gov.adapt(8, 512, apply_mlx=True, snapshot=snap_clean)
        assert a0.throttle_tier == "none" and a0.cache_limit_mb == 512
        assert state["cache"] == (512 << 20)
        assert gov._last_applied_tier == "none" and gov._last_shed_applied_tier == "none"

        now_t[0] = 500.5
        a1 = gov.adapt(8, 512, apply_mlx=False, snapshot=snap_crit)
        assert a1.throttle_tier == "critical"

        now_t[0] = 501.0
        a2 = gov.adapt(8, 512, apply_mlx=True, snapshot=snap_clean)
        assert a2.throttle_tier == "critical" and a2.reason.startswith("hysteresis_hold:")
        assert a2.cache_limit_mb == 64
        assert state["cache"] == (64 << 20)
        assert gov._last_applied_tier == "critical"
        assert gov._last_shed_applied_tier == "none"
        assert gov._last_cache_preserved_external is False

        # 2nd clean poll relaxes critical -> none and restores cache to 512 MiB!
        now_t[0] = 501.5
        a3 = gov.adapt(8, 512, apply_mlx=True, snapshot=snap_clean)
        assert a3.throttle_tier == "none" and a3.cache_limit_mb == 512
        assert state["cache"] == (512 << 20)
        assert gov._last_applied_cache_mb == 512
        assert gov._last_cache_preserved_external is False

        # Escalation check: warn(apply=True) -> critical(apply=False) -> hysteresis_hold:critical(apply=True)
        # -> real critical(apply=True) within cooldown STILL fires shed & clear!
        sheds[0] = 0
        clears[0] = 0
        now_t[0] = 510.0
        gov.adapt(8, 512, apply_mlx=True, snapshot=snap_warn)
        assert sheds[0] == 1 and clears[0] == 1
        now_t[0] = 510.5
        gov.adapt(8, 512, apply_mlx=False, snapshot=snap_crit)
        now_t[0] = 511.0
        ah = gov.adapt(8, 512, apply_mlx=True, snapshot=snap_clean)
        assert ah.reason.startswith("hysteresis_hold:") and gov._last_applied_tier == "critical"
        assert gov._last_shed_applied_tier == "warn"
        now_t[0] = 511.5
        ac = gov.adapt(8, 512, apply_mlx=True, snapshot=snap_crit)
        assert ac.throttle_tier == "critical" and not ac.reason.startswith("hysteresis_hold:")
        assert sheds[0] == 2 and clears[0] == 2
        assert gov.shed_suppressed_by_cooldown == 0

        # PROBE1B: none(512, apply=True) -> _apply_mlx_limits(a_crit, allow_shed_and_clear=False)
        #          -> _apply_mlx_limits(a_none, allow_shed_and_clear=True) relaxes cache back to 512 MiB!
        state["cache"] = 512 << 20
        gov2 = LiveMemoryGovernor(
            poll_interval_sec=0.0,
            shed_cooldown_sec=5.0,
            clean_polls_to_relax=2,
            static_weight_aware=False,
            respect_env=False,
        )
        now_t[0] = 600.0
        gov2.adapt(8, 512, apply_mlx=True, snapshot=snap_clean)
        assert state["cache"] == (512 << 20)

        a_crit = MemoryAdaptation(
            b_slots=2,
            cache_limit_mb=64,
            should_clear_cache=True,
            throttle_tier="critical",
            uma_fraction=0.85,
            headroom_fraction=0.05,
            pressure_level=4,
            reason="uma_ceiling_exceeded",
        )
        a_none = MemoryAdaptation(
            b_slots=8,
            cache_limit_mb=512,
            should_clear_cache=False,
            throttle_tier="none",
            uma_fraction=0.30,
            headroom_fraction=0.60,
            pressure_level=1,
            reason="healthy",
        )
        gov2._apply_mlx_limits(a_crit, now=601.0, allow_shed_and_clear=False)
        assert state["cache"] == (64 << 20)
        assert gov2._last_applied_tier == "critical"
        assert gov2._last_shed_applied_tier == "none"

        gov2._apply_mlx_limits(a_none, now=601.5, allow_shed_and_clear=True)
        assert state["cache"] == (512 << 20)
        assert gov2._last_applied_cache_mb == 512
        assert gov2._last_cache_preserved_external is False

        # PROBE1C: EngineMemoryLifecycle.tighten_cache_limit(256 MiB) during hysteresis_hold:critical
        #          (cur_lim=64 MiB) preserves ceiling_mb == 256 (does NOT latch 64 MiB)!
        state["cache"] = 512 << 20
        set_active_mlx_cache_limit_mb(None)
        lc = EngineMemoryLifecycle(
            cache_limit_bytes=512 << 20,
            apply_wired_limit=False,
            never_raise_existing=True,
            poll_interval_sec=0.0,
            mx_mod=fake_core,
        ).enter()
        try:
            lc.governor.clean_polls_to_relax = 2
            lc.governor.static_weight_aware = False
            lc.governor.respect_env = False
            now_t[0] = 700.0
            lc.governor.adapt(4, 512, apply_mlx=False, snapshot=snap_crit)
            now_t[0] = 700.5
            ad_hold = lc.governor.adapt(4, 512, apply_mlx=True, snapshot=snap_clean)
            assert ad_hold.throttle_tier == "critical" and ad_hold.reason.startswith("hysteresis_hold:")
            assert state["cache"] == (64 << 20)
            assert lc.governor._last_applied_tier == "critical"

            tightened = lc.tighten_cache_limit(256 << 20)
            assert tightened == (256 << 20)
            assert lc.governor._cache_ceiling_mb == 256

            # Relaxing back to healthy restores up to 256 MiB (not stranded at 64 MiB).
            now_t[0] = 701.0
            ad_rel = lc.governor.adapt(4, 512, apply_mlx=True, snapshot=snap_clean)
            assert ad_rel.throttle_tier == "none" and ad_rel.cache_limit_mb == 256
            assert state["cache"] == (256 << 20)
        finally:
            lc.close()
    finally:
        set_active_mlx_cache_limit_mb(prev_global)


# =============================================================================
# 6. `fs-zwdc` Part B1: PrefixTree.pin_key intact disk-pin preservation
# =============================================================================


def test_zwdc_b1_prefix_tree_pin_key_preserves_intact_disk_pin_on_budget_and_placeholder_cpu(
    tmp_path: Path,
) -> None:
    """`pin_key` rejection on `empty_placeholder` and BOTH `exceeds_pin_byte_budget` branches preserves
    intact SSD disk pins while still unpinning when no intact disk chain exists."""
    ct = 256
    toks_a = _make_tokens(501, 4 * ct, offset=10)
    chunks_a = [tuple(toks_a[i * ct : (i + 1) * ct]) for i in range(4)]
    k1 = chain_key(ROOT_KEY, chunks_a[0])
    k2 = chain_key(k1, chunks_a[1])
    k3 = chain_key(k2, chunks_a[2])
    k4 = chain_key(k3, chunks_a[3])

    toks_b = _make_tokens(502, 2 * ct, offset=5000)
    chunks_b = [tuple(toks_b[i * ct : (i + 1) * ct]) for i in range(2)]
    kb1 = chain_key(ROOT_KEY, chunks_b[0])

    ds = PrefixDiskStore(
        tmp_path / "zwdc_b1_disk",
        disk_byte_budget=16 << 20,
        min_disk_tokens=1024,
        admission_min_hits=2,
    )
    try:
        # Persist intact 4-chunk pinned chain on disk for toks_a.
        assert ds.put(
            chain_key=k4,
            parent_chain_key=ROOT_KEY,
            first_chunk_key=k1,
            start_depth=1,
            end_depth=4,
            chunk_tokens=ct,
            tokens=[list(c) for c in chunks_a],
            chunks=[np.zeros((8,), dtype=np.float32) for _ in range(4)],
            snapshot={"s": np.zeros((4,), dtype=np.float32)},
            payload_bytes=512,
            pin_session=True,
        )
        ds.pin_session(k1, pinned=True)
        assert ds.has_intact_chain_for_first_chunk(k1) is True
        assert ds.is_pinned(k1) is True

        # (a) Constrained RAM pin_byte_budget (L588 single-chain exceeds budget): 8 KiB < 16 KiB chain.
        pt = PrefixTree(
            chunk_tokens=ct,
            byte_budget=16384,
            max_pinned_ratio=0.50,  # pin_byte_budget == 8192
            admission_min_hits=1,
            disk_store=ds,
        )
        # Insert 4 chunks totaling 16 KiB into RAM (each chunk 4096 B).
        parent = None
        for d, c in enumerate(chunks_a, start=1):
            parent = pt.insert(parent=parent, depth=d, tokens=c, chunk=np.zeros((1024,), dtype=np.float32))
        assert parent == k4
        out_budget1 = pt.pin_tokens(toks_a, cache_control={"type": "ephemeral"})
        assert out_budget1.admitted is False and out_budget1.reason == "exceeds_pin_byte_budget"
        assert ds.is_pinned(k1) is True  # intact disk pin PRESERVED!

        # (b) Second `exceeds_pin_byte_budget` branch (L670: chain_bytes <= budget, projected > budget with
        #     pinned node that can't be demoted because budget==chain_bytes? Simulate by shrinking
        #     `_closure_for_keys_unlocked` or setting byte_budget right after check via tight ratio).
        #     Specifically: monkeypatch `pt._closure_for_keys_unlocked` to return a closure > budget for 1 call!
        pt2 = PrefixTree(
            chunk_tokens=ct,
            byte_budget=64 << 20,
            max_pinned_ratio=0.50,
            admission_min_hits=1,
            disk_store=ds,
        )
        p2 = None
        for d, c in enumerate(chunks_a, start=1):
            p2 = pt2.insert(parent=p2, depth=d, tokens=c, chunk=np.zeros((128,), dtype=np.float32))
        orig_closure = pt2._closure_bytes_unlocked
        call_n = [0]

        def _force_l670(keys_set: Any) -> int:
            call_n[0] += 1
            # 1st call is chain_bytes (L586) -> small; 2nd call is projected_bytes (L647) -> huge!
            if call_n[0] == 2:
                return int(pt2.pin_byte_budget) + 1
            return orig_closure(keys_set)

        pt2._closure_bytes_unlocked = _force_l670  # type: ignore[method-assign]
        out_budget2 = pt2.pin_key(k4, cache_control={"type": "ephemeral"})
        pt2._closure_bytes_unlocked = orig_closure  # type: ignore[method-assign]
        assert out_budget2.admitted is False and out_budget2.reason == "exceeds_pin_byte_budget"
        assert ds.is_pinned(k1) is True  # intact disk pin PRESERVED on L670 too!

        # (c) Empty RAM placeholder (L575) over intact pinned `.pfxd` chain:
        pt3 = PrefixTree(
            chunk_tokens=ct,
            byte_budget=64 << 20,
            max_pinned_ratio=0.50,
            admission_min_hits=1,
            disk_store=ds,
        )
        k4_ph = pt3.insert(parent=None, depth=1, tokens=chunks_a[0], chunk=())
        assert k4_ph == k1
        out_ph = pt3.pin_key(k1, cache_control={"type": "ephemeral"})
        assert out_ph.admitted is False and out_ph.reason == "empty_placeholder"
        assert ds.is_pinned(k1) is True  # intact disk pin PRESERVED!

        # (d) Negative control: when NO intact disk chain exists for `kb1`, all 3 rejections DO unpin `kb1`!
        assert ds.has_intact_chain_for_first_chunk(kb1) is False
        ds.pin_session(kb1, pinned=True)
        assert ds.is_pinned(kb1) is True
        pt3.insert(parent=None, depth=1, tokens=chunks_b[0], chunk=())
        out_ph_no = pt3.pin_key(kb1, cache_control={"type": "ephemeral"})
        assert out_ph_no.admitted is False and out_ph_no.reason == "empty_placeholder"
        assert ds.is_pinned(kb1) is False

        ds.pin_session(kb1, pinned=True)
        pt_tiny = PrefixTree(
            chunk_tokens=ct,
            byte_budget=2048,
            max_pinned_ratio=0.50,
            admission_min_hits=1,
            disk_store=ds,
        )
        pt_tiny.insert(parent=None, depth=1, tokens=chunks_b[0], chunk=np.zeros((512,), dtype=np.float32))
        out_ov_no = pt_tiny.pin_key(kb1, cache_control={"type": "ephemeral"})
        assert out_ov_no.admitted is False and out_ov_no.reason == "exceeds_pin_byte_budget"
        assert ds.is_pinned(kb1) is False
    finally:
        ds.close()


# =============================================================================
# 7. `fs-zwdc` Part B2: SubprocessIdleEngineManager proxy pre-pin safety & zero-spawn
# =============================================================================


def test_zwdc_b2_subprocess_proxy_preserves_worker_disk_pins_and_zero_spawn_cpu(
    tmp_path: Path,
) -> None:
    """Failed/0-chunk Anthropic & OpenAI requests against `_SubprocessPrefixTreeProxy` preserve existing
    intact worker disk pins, roll back unconsumed new pins, fix cold hint=None, and never spawn cold workers."""
    from fast_shared.anthropic_api import (
        _pre_pin_disk_sessions,
        _release_unconsumed_disk_pre_pins,
        translate_anthropic_request,
    )
    from fast_shared.idle_evict import SubprocessIdleEngineManager
    from fast_shared.server import _openai_pin_prefix_best_effort

    ct = 256
    toks_pinned = _make_tokens(601, 4 * ct, offset=20)
    toks_fresh = _make_tokens(602, 4 * ct, offset=2000)
    chunks_pinned = [tuple(toks_pinned[i * ct : (i + 1) * ct]) for i in range(4)]
    k1_pinned = chain_key(ROOT_KEY, chunks_pinned[0])
    k4_pinned = k1_pinned
    for c_p in chunks_pinned[1:]:
        k4_pinned = chain_key(k4_pinned, c_p)
    k1_fresh = chain_key(ROOT_KEY, tuple(toks_fresh[:ct]))

    ds = PrefixDiskStore(
        tmp_path / "zwdc_b2_worker_disk",
        disk_byte_budget=16 << 20,
        min_disk_tokens=1024,
        admission_min_hits=2,
    )
    try:
        worker_pt = PrefixTree(
            chunk_tokens=ct,
            byte_budget=64 << 20,
            admission_min_hits=1,
            disk_store=ds,
        )
        # Turn 1 created an intact pinned `.pfxd` chain on worker_ds for `toks_pinned`!
        assert ds.put(
            chain_key=k4_pinned,
            parent_chain_key=ROOT_KEY,
            first_chunk_key=k1_pinned,
            start_depth=1,
            end_depth=4,
            chunk_tokens=ct,
            tokens=[list(c) for c in chunks_pinned],
            chunks=[np.zeros((8,), dtype=np.float32) for _ in range(4)],
            snapshot={"s": np.zeros((4,), dtype=np.float32)},
            payload_bytes=512,
            pin_session=True,
        )
        ds.pin_session(k1_pinned, pinned=True)
        assert ds.is_pinned(k1_pinned) is True
        assert ds.has_intact_chain_for_first_chunk(k1_pinned) is True

        # Wire a real `SubprocessIdleEngineManager` whose `_run_rpc_on_handle` executes the exact
        # in-worker RPC semantics against `worker_pt` (no child GPU spawn needed!).
        spawns = [0]
        live_worker_flag = [True]

        mgr = SubprocessIdleEngineManager(
            factory="builtins:object",
            factory_kwargs={"prefix_chunk_tokens": ct},
            idle_unload_sec=None,
            # Start with prefix_disk_dir=None so `_has_disk_store_hint` starts as `None` (tests dead-branch fix!)
            prefix_disk_dir=None,
            register_atexit=False,
            evict_on_memory_pressure=False,
        )
        assert mgr.prefix_tree.has_disk_store_hint is None
        assert mgr.prefix_tree.disk_store is None

        fake_handle = SimpleNamespace(pid=99999)

        def _fake_acquire(*, touch_activity: bool = False) -> Any:
            del touch_activity
            return fake_handle if live_worker_flag[0] else None

        def _fake_release(handle: Any, *, touch_activity: bool = False) -> None:
            del handle, touch_activity

        def _fake_spawn(*_a: Any, **_kw: Any) -> Any:
            spawns[0] += 1
            raise AssertionError("MUST NOT spawn unloaded worker!")

        def _fake_rpc(handle: Any, cmd: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
            assert handle is fake_handle
            req = payload or {}
            if cmd == "disk_pin_state":
                fk = str(req.get("first_chunk_key") or "")
                return {
                    "is_pinned": bool(ds.is_pinned(fk)),
                    "has_intact_chain": bool(ds.has_intact_chain_for_first_chunk(fk)),
                    "has_disk_store": True,
                    "tree_count": 1,
                }
            if cmd == "pin_session":
                ok = bool(worker_pt.pin_session(req["tokens_or_key"], pinned=bool(req.get("pinned", True))))
                return {"pinned": ok, "tree_count": 1, "has_disk_store": True}
            if cmd == "unpin_if_unconsumed":
                fk = str(req.get("first_chunk_key") or "")
                unp = False
                with worker_pt._lock:
                    if not ds.has_intact_chain_for_first_chunk(fk):
                        worker_pt._sync_disk_unpin_unlocked(fk)
                        unp = True
                return {"unpinned": unp, "tree_count": 1, "has_disk_store": True}
            raise AssertionError(f"Unexpected cmd {cmd}")

        mgr._acquire_live_worker_lease_if_ready = _fake_acquire  # type: ignore[method-assign]
        mgr._release_worker_lease = _fake_release  # type: ignore[method-assign]
        mgr._spawn_worker_process = _fake_spawn  # type: ignore[method-assign]
        mgr._acquire_worker_lease = _fake_spawn  # type: ignore[method-assign]
        mgr._run_rpc_on_handle = _fake_rpc  # type: ignore[method-assign]

        # Attach deterministic encoder on manager so `_encode_engine_prompt_ids` resolves our prompts!
        enc_map = {"pinned": toks_pinned, "fresh": toks_fresh}
        mgr.encode_prompts = lambda batch, **_kw: [enc_map[batch[0][0]["content"]]]  # type: ignore[attr-defined]

        # 1. Cold-hint=None on LIVE worker discovers disk store, preserves Turn 1's active pin on Anthropic error!
        tr = translate_anthropic_request(
            {
                "model": "test",
                "max_tokens": 16,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "pinned", "cache_control": {"type": "ephemeral"}}
                        ],
                    }
                ],
            }
        )
        added_anth: list[tuple[Any, str]] = []
        _pre_pin_disk_sessions(
            mgr, [{"role": "user", "content": "pinned"}], {}, tr, added_pins_out=added_anth
        )
        # Learned `has_disk_store_hint == True` and saw `was_pinned == True` -> NOT queued for rollback!
        assert mgr.prefix_tree.has_disk_store_hint is True
        assert added_anth == []
        _release_unconsumed_disk_pre_pins(added_anth)
        assert ds.is_pinned(k1_pinned) is True

        # Even if `_release_unconsumed_disk_pre_pins` is invoked directly with `(mgr.prefix_tree, k1_pinned)`,
        # atomic `unpin_if_unconsumed` sees intact disk chain and preserves `ds.is_pinned(k1_pinned) is True`!
        _release_unconsumed_disk_pre_pins([(mgr.prefix_tree, k1_pinned)])
        assert ds.is_pinned(k1_pinned) is True

        # 2. OpenAI failed/0-chunk request against the same live worker ALSO preserves Turn 1's active pin!
        added_oai: list[tuple[Any, str]] = []
        _openai_pin_prefix_best_effort(
            mgr,
            [{"role": "user", "content": "pinned"}],
            {},
            {"should_pin": True, "pin_ttl": "5m", "session_id": "s1"},
            phase="pre",
            added_pins_out=added_oai,
        )
        assert added_oai == []
        _release_unconsumed_disk_pre_pins(added_oai)
        assert ds.is_pinned(k1_pinned) is True

        # 3. Fresh unpinned prompt -> pre-pinned (`added_pins_out` populated) -> error rollback unpins cleanly!
        added_fresh: list[tuple[Any, str]] = []
        _pre_pin_disk_sessions(
            mgr, [{"role": "user", "content": "fresh"}], {}, tr, added_pins_out=added_fresh
        )
        assert len(added_fresh) == 1
        assert ds.is_pinned(k1_fresh) is True
        _release_unconsumed_disk_pre_pins(added_fresh)
        assert ds.is_pinned(k1_fresh) is False

        # 4. UNLOADED worker -> ZERO spawns on both Anthropic & OpenAI pre-pin and rollback!
        live_worker_flag[0] = False
        mgr._has_disk_store_hint = None
        added_cold: list[tuple[Any, str]] = []
        _pre_pin_disk_sessions(
            mgr, [{"role": "user", "content": "fresh"}], {}, tr, added_pins_out=added_cold
        )
        _openai_pin_prefix_best_effort(
            mgr,
            [{"role": "user", "content": "fresh"}],
            {},
            {"should_pin": True, "pin_ttl": "5m", "session_id": "s1"},
            phase="pre",
            added_pins_out=added_cold,
        )
        _release_unconsumed_disk_pre_pins([(mgr.prefix_tree, k1_pinned)])
        assert added_cold == []
        assert spawns[0] == 0
        assert ds.is_pinned(k1_pinned) is True

        # 5. Malformed / partial `disk_pin_state` RPC response (e.g. `{"has_disk_store": True}` missing bools)
        #    MUST return `None` and fail closed in `_pre_pin_tree_first_chunk` (never enqueueing blind rollback)!
        live_worker_flag[0] = True
        orig_rpc = mgr._run_rpc_on_handle
        for bad_res in (
            {"has_disk_store": True},
            {"has_disk_store": True, "is_pinned": 0, "has_intact_chain": "no"},
            {"is_pinned": False},
        ):
            mgr._run_rpc_on_handle = lambda _h, _cmd, _p=None, _r=bad_res: dict(_r)  # type: ignore[method-assign]
            assert mgr.disk_pin_state(k1_pinned) is None
            added_bad: list[tuple[Any, str]] = []
            _pre_pin_disk_sessions(
                mgr, [{"role": "user", "content": "pinned"}], {}, tr, added_pins_out=added_bad
            )
            assert added_bad == []
            assert ds.is_pinned(k1_pinned) is True

        # Explicit `has_disk_store: False` returns structured False dict cleanly.
        mgr._run_rpc_on_handle = lambda _h, _cmd, _p=None: {"has_disk_store": False}  # type: ignore[method-assign]
        assert mgr.disk_pin_state(k1_pinned) == {
            "is_pinned": False,
            "has_intact_chain": False,
            "has_disk_store": False,
        }
        mgr._run_rpc_on_handle = orig_rpc  # type: ignore[method-assign]

        # 6. Legacy/mock `_is_subprocess_proxy` without verification methods FAILS CLOSED (never blindly unpins)!
        unpin_calls = [0]

        class _BlindProxy:
            _is_subprocess_proxy = True
            chunk_tokens = ct
            has_disk_store_hint = True
            disk_store = SimpleNamespace()  # no is_pinned, no has_intact_chain_for_first_chunk

            def pin_session(self, key: str, *, pinned: bool = True) -> bool:
                del key
                if not pinned:
                    unpin_calls[0] += 1
                return True

        bp = _BlindProxy()
        mock_eng = SimpleNamespace(
            prefix_tree=bp,
            encode_prompts=lambda batch, **_kw: [toks_pinned],
        )
        added_bp: list[tuple[Any, str]] = []
        _pre_pin_disk_sessions(mock_eng, [{"role": "user", "content": "pinned"}], {}, tr, added_pins_out=added_bp)
        assert added_bp == []
        _release_unconsumed_disk_pre_pins([(bp, k1_pinned)])
        assert unpin_calls[0] == 0
    finally:
        ds.close()


def test_zwdc_b2_real_subprocess_worker_disk_pin_state_and_unpin_if_unconsumed_cpu(
    tmp_path: Path,
) -> None:
    """Real `_run_worker_main` subprocess IPC test for `disk_pin_state` and `unpin_if_unconsumed`:
    (a) intact disk chain -> preserved & returns False;
    (b) RAM-pinned key (no intact disk chain yet) -> preserved & returns False;
    (c) unconsumed fresh disk pin -> unpinned & returns True (idempotent False on retry);
    (d) unloaded worker -> returns None/False with 0 spawns."""
    from fast_shared.idle_evict import SubprocessIdleEngineManager

    worker_mod_src = '''
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

import numpy as np

from fast_shared.prefix_disk import PrefixDiskStore
from fast_shared.prefix_tree import PrefixTree


class _TinyPinWorkerEngine:
    def __init__(self, *, prefix_disk_dir: str, chunk_tokens: int = 256) -> None:
        self.model_name = "mock-zwdc-b2-worker"
        self.ane_available = False
        self.default_mode = "gpu"
        self._disk = PrefixDiskStore(
            Path(prefix_disk_dir),
            disk_byte_budget=16 << 20,
            min_disk_tokens=1024,
            admission_min_hits=2,
        )
        self.prefix_tree = PrefixTree(
            chunk_tokens=int(chunk_tokens),
            byte_budget=32 << 20,
            admission_min_hits=1,
            max_pinned_ratio=0.50,
            disk_store=self._disk,
        )

    def generate_batch(self, prompts: Sequence[Any], **_kwargs: Any) -> Any:
        pt = self.prefix_tree
        ct = pt.chunk_tokens
        items = []
        for raw_ids in prompts:
            tids = [int(t) for t in raw_ids]
            n_chunks = len(tids) // ct
            parent = None
            for c in range(n_chunks):
                seg = tids[c * ct : (c + 1) * ct]
                arr = np.full((64,), float(c + 1), dtype=np.float32)
                k = pt.insert(parent=parent, tokens=seg, depth=c + 1, chunk=arr)
                if k is None:
                    break
                parent = k
            items.append(
                SimpleNamespace(
                    text="ok",
                    token_ids=[1],
                    prompt_tokens=len(tids),
                    completion_tokens=1,
                    finish_reason="stop",
                )
            )
        return SimpleNamespace(items=items, stats={})

    def close(self) -> None:
        self.prefix_tree.clear()
        self._disk.close()


def create_engine(**kwargs: Any) -> _TinyPinWorkerEngine:
    return _TinyPinWorkerEngine(**kwargs)
'''
    mod_file = tmp_path / "_mock_zwdc_b2_worker.py"
    mod_file.write_text(worker_mod_src, encoding="utf-8")
    env = dict(os.environ)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{tmp_path}{os.pathsep}{existing_pp}" if existing_pp else str(tmp_path)

    ct = 256
    toks_disk = _make_tokens(701, 4 * ct, offset=100)
    toks_ram_only = _make_tokens(702, ct, offset=3000)
    toks_fresh = _make_tokens(703, ct, offset=6000)
    fk_disk = chain_key(ROOT_KEY, tuple(toks_disk[:ct]))
    fk_ram = chain_key(ROOT_KEY, tuple(toks_ram_only[:ct]))
    fk_fresh = chain_key(ROOT_KEY, tuple(toks_fresh[:ct]))

    disk_dir = tmp_path / "zwdc_b2_real_disk"
    with SubprocessIdleEngineManager(
        "_mock_zwdc_b2_worker:create_engine",
        factory_kwargs={"prefix_disk_dir": str(disk_dir), "chunk_tokens": ct},
        idle_unload_sec=None,
        env=env,
        register_atexit=False,
        evict_on_memory_pressure=False,
    ) as mgr:
        # (d) UNLOADED worker -> None / False with 0 spawns!
        assert mgr.spawn_count == 0
        assert mgr.disk_pin_state(fk_fresh) is None
        assert mgr.unpin_if_unconsumed(fk_fresh) is False
        assert mgr.spawn_count == 0

        # Spawn real worker subprocess once.
        mgr.ensure_loaded()
        assert mgr.spawn_count == 1

        # (a) Intact disk chain: populate 4 chunks (1024 tokens), pin, flush to SSD -> preserved & False!
        mgr.generate_batch([toks_disk])
        out_a = mgr.pin_tokens(
            toks_disk, breakpoint_tokens=4 * ct, cache_control={"type": "ephemeral", "ttl": "1h"}
        )
        assert out_a.admitted is True
        assert mgr.flush_to_disk() >= 1
        assert mgr.disk_pin_state(fk_disk) == {
            "is_pinned": True,
            "has_intact_chain": True,
            "has_disk_store": True,
        }
        assert mgr.unpin_if_unconsumed(fk_disk) is False
        assert mgr.disk_pin_state(fk_disk) == {
            "is_pinned": True,
            "has_intact_chain": True,
            "has_disk_store": True,
        }

        # (b) RAM-pinned key (1 chunk = 256 < min_disk_tokens=1024 -> no intact disk chain,
        #     held by RAM pin in `_pinned_entries`) -> preserved & returns False (NOT falsely True)!
        mgr.generate_batch([toks_ram_only])
        out_b = mgr.pin_tokens(
            toks_ram_only, breakpoint_tokens=ct, cache_control={"type": "ephemeral", "ttl": "1h"}
        )
        assert out_b.admitted is True
        assert mgr.disk_pin_state(fk_ram) == {
            "is_pinned": True,
            "has_intact_chain": False,
            "has_disk_store": True,
        }
        assert mgr.unpin_if_unconsumed(fk_ram) is False
        assert mgr.disk_pin_state(fk_ram) == {
            "is_pinned": True,
            "has_intact_chain": False,
            "has_disk_store": True,
        }

        # (c) Unconsumed fresh disk pin (no intact disk chain, no RAM pin) -> unpinned & returns True!
        assert mgr.pin_session(fk_fresh, pinned=True) is True
        assert mgr.disk_pin_state(fk_fresh) == {
            "is_pinned": True,
            "has_intact_chain": False,
            "has_disk_store": True,
        }
        assert mgr.unpin_if_unconsumed(fk_fresh) is True
        assert mgr.disk_pin_state(fk_fresh) == {
            "is_pinned": False,
            "has_intact_chain": False,
            "has_disk_store": True,
        }
        # Second unpin on already-unpinned key returns False cleanly.
        assert mgr.unpin_if_unconsumed(fk_fresh) is False

        # (d') After eviction back to UNLOADED -> zero spawns!
        mgr.evict_now()
        assert mgr.state == "UNLOADED"
        assert mgr.disk_pin_state(fk_disk) is None
        assert mgr.unpin_if_unconsumed(fk_disk) is False
        assert mgr.spawn_count == 1


# =============================================================================
# 8. `fs-zwdc` Part B3: Rolling prefill rollback of hoisted pins & zombie slots
# =============================================================================


def test_zwdc_b3_rolling_prefill_error_and_no_publish_rollback_pins_and_slots_cpu(
    tmp_path: Path,
) -> None:
    """Qwen4 rolling prefill rolls back newly added hoisted disk pins & `_slots` entries on error/no-publish;
    Qwen3 rolling prefill pops newly added `_slots` entries on `cache.prefill_slots` error."""
    from fast_shared.rolling_server import (
        PreparedStreamRequest,
        Qwen3RollingSlotBackend,
        Qwen4RollingSlotBackend,
    )

    # 1. Qwen3RollingSlotBackend: `cache.prefill_slots` raises -> 0 zombie slots in `_slots`!
    q3_cache = SimpleNamespace(
        capacity=256,
        max_slots=2,
        reset_slots=lambda sids: None,
        prefill_slots=lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("q3_prefill_boom")),
    )
    q3_model = SimpleNamespace(
        config=SimpleNamespace(max_position_embeddings=1024),
        make_rolling_cache=lambda *_a, **_kw: q3_cache,
    )
    q3_eng = SimpleNamespace(
        model=q3_model,
        tokenizer=_ToyTok(64),
        stop_ids=frozenset({0}),
        prefix_tree=None,
    )
    q3_be = Qwen3RollingSlotBackend(q3_eng, max_slots=2, use_prefix_tree=False)
    q3_be._ensure_cache = lambda *_a, **_kw: q3_cache  # type: ignore[method-assign]
    q3_req = PreparedStreamRequest(
        prompt_ids=[1, 2, 3, 4],
        max_tokens=4,
        temperature=0.0,
        top_p=1.0,
        seed=0,
        prompt_tokens=4,
        extra={},
    )
    with pytest.raises(RuntimeError, match="q3_prefill_boom"):
        q3_be.prefill_slots([(0, q3_req)])
    assert 0 not in q3_be._slots

    # 2. Qwen4RollingSlotBackend: hoisted wave disk pre-pin rollback on error + no-publish + 0 zombie slots!
    ct = 256
    toks_q4 = [1 + (i % 60) for i in range(4 * ct + 8)]
    chunks_q4 = [tuple(toks_q4[i * ct : (i + 1) * ct]) for i in range(4)]
    fk_q4 = chain_key(ROOT_KEY, chunks_q4[0])
    k4_q4 = fk_q4
    for c_q in chunks_q4[1:]:
        k4_q4 = chain_key(k4_q4, c_q)
    ds = PrefixDiskStore(
        tmp_path / "zwdc_b3_q4_disk",
        disk_byte_budget=16 << 20,
        min_disk_tokens=1024,
        admission_min_hits=2,
    )
    try:
        ptree = PrefixTree(
            chunk_tokens=ct,
            byte_budget=64 << 20,
            admission_min_hits=1,
            disk_store=ds,
        )
        cfg = _make_tiny_qwen4_config()
        model = fq4.Qwen4LanguageModel(cfg)
        orig_fwd = model.forward_streams

        def _boom_fwd(*_a: Any, **_kw: Any) -> mx.array:
            raise RuntimeError("q4_forward_streams_boom")

        model.forward_streams = _boom_fwd  # type: ignore[method-assign]
        with fq4.FastQwen4Engine(
            model=model, tokenizer=_ToyTok(64), prefill_chunk_size=128, prefix_budget_bytes=64 << 20
        ) as eng:
            eng.prefix_tree = ptree
            eng.prefix_disk_store = ds
            q4_be = Qwen4RollingSlotBackend(eng, max_slots=2, use_prefix_tree=True)
            req_q4 = PreparedStreamRequest(
                prompt_ids=toks_q4,
                max_tokens=4,
                temperature=0.0,
                top_p=1.0,
                seed=0,
                prompt_tokens=len(toks_q4),
                extra={"pin_session": True},
            )
            # (a) `forward_streams` raises -> newly added hoisted pin is rolled back AND slot 0 is popped!
            assert ds.is_pinned(fk_q4) is False
            with pytest.raises(RuntimeError, match="q4_forward_streams_boom"):
                q4_be.prefill_slots([(0, req_q4)])
            assert ds.is_pinned(fk_q4) is False
            assert 0 not in q4_be._slots

            # (b) Normal completion with NO publish (`should_write_snapshots` -> False) rolls back unconsumed pin!
            model.forward_streams = orig_fwd  # type: ignore[method-assign]
            orig_sws = ptree.should_write_snapshots
            ptree.should_write_snapshots = lambda *_a, **_kw: False  # type: ignore[method-assign]
            try:
                out_ok = q4_be.prefill_slots([(0, req_q4)])
                assert 0 in out_ok
                assert 0 in q4_be._slots
                assert ds.is_pinned(fk_q4) is False
            finally:
                ptree.should_write_snapshots = orig_sws  # type: ignore[method-assign]
                q4_be.release_slot(0)

            # (c) Pre-existing intact disk pin MUST be preserved even if `forward_streams` raises!
            assert ds.put(
                chain_key=k4_q4,
                parent_chain_key=ROOT_KEY,
                first_chunk_key=fk_q4,
                start_depth=1,
                end_depth=4,
                chunk_tokens=ct,
                tokens=[list(c) for c in chunks_q4],
                chunks=[np.zeros((8,), dtype=np.float32) for _ in range(4)],
                snapshot={"s": np.zeros((4,), dtype=np.float32)},
                payload_bytes=512,
                pin_session=True,
            )
            ds.pin_session(fk_q4, pinned=True)
            assert ds.is_pinned(fk_q4) is True
            model.forward_streams = _boom_fwd  # type: ignore[method-assign]
            with pytest.raises(RuntimeError, match="q4_forward_streams_boom"):
                q4_be.prefill_slots([(1, req_q4)])
            assert ds.is_pinned(fk_q4) is True
            assert 1 not in q4_be._slots
    finally:
        ds.close()


# =============================================================================
# 9. Zero-MLX bare `python -S` import hygiene
# =============================================================================


def test_bw_python_dash_s_zero_mlx_imports_cpu() -> None:
    """All 6 modified `fast_shared` modules import cleanly under `python -S` with 0 `mlx` imports."""
    repo_root = Path(__file__).resolve().parents[3]
    entries = [
        str(repo_root / "packages" / "fast-shared" / "src"),
        str(repo_root / "packages" / "fast-search" / "src"),
        *site.getsitepackages(),
    ]
    code = (
        "import sys\n"
        f"sys.path[:0] = {entries!r}\n"
        "import fast_shared.runtime_lessons\n"
        "import fast_shared.prefix_tree\n"
        "import fast_shared.idle_evict\n"
        "import fast_shared.anthropic_api\n"
        "import fast_shared.server\n"
        "import fast_shared.rolling_server\n"
        "mlx_mods = [m for m in sys.modules if m == 'mlx' or m.startswith('mlx.')]\n"
        "assert not mlx_mods, f'unexpected mlx imports: {mlx_mods}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-S", "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"python -S zero-MLX check failed:\n{proc.stderr}\n{proc.stdout}"
