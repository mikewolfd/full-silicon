"""Pure-CPU tests for `fs-1pnn` Parts A, B, and C (grammar cache, WhitespaceGuard, MTP unification, Gemma-4 FF-splice)."""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import inspect
from pathlib import Path
import re
import subprocess
import sys
import time
import types
from typing import Any, Sequence

import llguidance
import mlx.core as mx
import numpy as np
import pytest
from tokenizers import AddedToken, Tokenizer, decoders, pre_tokenizers
from tokenizers.models import BPE

from fast_shared.grammar import (
    DEFAULT_MAX_WHITESPACE_RUN,
    GrammarHelper,
    GrammarHelperCache,
    MatcherRoundTx,
    PerDocGrammarHelper,
    SyncMatcher,
    WhitespaceGuard,
    WhitespaceGuardedMatcher,
    find_whitespace_guards,
    preserve_whitespace_guards,
)
from fast_shared.suffix_drafter import (
    ConstrainedMtpWalker,
    LazyMtpCatchupTracker,
    resolve_mtp_ff_splice,
)


class _MiniJsonTokenizer:
    """Self-contained byte-level BPE tokenizer with JSON punctuation, spaces, and words."""

    def __init__(self, *, vocab_pad: int = 0) -> None:
        base = ["<pad>", "<eos>", "<bos>"] + sorted(pre_tokenizers.ByteLevel.alphabet())
        vocab: dict[str, int] = {p: i for i, p in enumerate(base)}
        merges: list[tuple[str, str]] = [
            ("{", '"'),
            ('"', ":"),
            ('":', "Ġ"),
            (",", "Ġ"),
            ('"', ","),
            ('"', "}"),
            ("Ġ", "Ġ"),
            ("ĠĠ", "ĠĠ"),
            ("n", "a"),
            ("na", "m"),
            ("nam", "e"),
            ("o", "k"),
            ("v", "a"),
            ("va", "l"),
            ("t", "r"),
            ("tr", "u"),
            ("tru", "e"),
            ("f", "a"),
            ("fa", "l"),
            ("fal", "s"),
            ("fals", "e"),
            ("A", "l"),
            ("Al", "i"),
            ("Ali", "c"),
            ("Alic", "e"),
        ]
        for a, b in merges:
            merged = a + b
            if merged not in vocab:
                vocab[merged] = len(vocab)
        for i in range(vocab_pad):
            vocab[f"extra_tok_{i}"] = len(vocab)

        tok = Tokenizer(BPE(vocab=vocab, merges=merges))
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
        tok.decoder = decoders.ByteLevel()
        tok.add_special_tokens(
            [
                AddedToken("<pad>", special=True),
                AddedToken("<eos>", special=True),
                AddedToken("<bos>", special=True),
            ]
        )
        self._tok = tok
        self.eos_token_id = int(tok.token_to_id("<eos>"))
        self.bos_token_id = int(tok.token_to_id("<bos>"))
        self.pad_token_id = int(tok.token_to_id("<pad>"))
        self.stop_token_ids = frozenset((self.eos_token_id,))
        self.vocab_size = int(tok.get_vocab_size())
        self._ltok = llguidance.LLTokenizer(tok.to_str(), eos_token=self.eos_token_id)

    def llguidance_tokenizer(self) -> llguidance.LLTokenizer:
        return self._ltok

    def to_str(self) -> str:
        return self._tok.to_str()

    def get_vocab_size(self) -> int:
        return self.vocab_size

    def encode(self, text: str, add_special_tokens: bool = False, allow_special: bool = False) -> list[int]:
        del allow_special
        return [int(t) for t in self._tok.encode(text, add_special_tokens=add_special_tokens).ids]

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        return self._tok.decode([int(t) for t in ids], skip_special_tokens=skip_special_tokens)


# ---------------------------------------------------------------------------
# Part A1: GrammarHelperCache(64) speedup, memory cap, and thread safety
# ---------------------------------------------------------------------------


def test_qwen4_grammar_helper_cache_100doc_speedup_cap_and_threads() -> None:
    from fast_qwen4.grammar import PerDocGrammarHelper as Q4PerDocGrammarHelper, Qwen4GrammarHelper

    tok = _MiniJsonTokenizer()
    new_to_old = np.arange(tok.vocab_size, dtype=np.int32)
    schemas = [
        {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "ok": {"type": "boolean"},
                "val": {"type": "integer"},
            },
            "required": ["name", "ok", "val"],
            "additionalProperties": False,
        }
        for _ in range(100)
    ]

    # Uncached baseline (100 docs, compiling each schema independently)
    t0 = time.perf_counter()
    uncached = [Qwen4GrammarHelper(tok, s, new_to_old=new_to_old) for s in schemas]
    t_uncached = time.perf_counter() - t0
    assert len(uncached) == 100

    # Cached 100-doc compilation via GrammarHelperCache(64)
    cache = GrammarHelperCache(max_entries=64)
    t1 = time.perf_counter()
    pdg = Q4PerDocGrammarHelper.from_schemas(
        tok, schemas, new_to_old, grammar_cache=cache
    )
    t_cached = time.perf_counter() - t1

    assert pdg.helper_for_doc(0) is pdg.helper_for_doc(99)
    speedup = t_uncached / max(t_cached, 1e-9)
    assert speedup >= 5.0, f"Expected >= 5x speedup on 100 repeated docs, got {speedup:.2f}x ({t_uncached:.4f}s vs {t_cached:.4f}s)"

    # Populate 64 distinct schemas and verify bounded LRU + <= 4 MiB memory footprint
    distinct_cache = GrammarHelperCache(max_entries=64)
    for idx in range(70):
        sch = {
            "type": "object",
            "properties": {f"field_{idx}": {"type": "string"}},
            "required": [f"field_{idx}"],
            "additionalProperties": False,
        }
        distinct_cache.get_or_compile(
            tok, sch, new_to_old=new_to_old, helper_cls=Qwen4GrammarHelper
        )
    assert len(distinct_cache) == 64
    assert distinct_cache.approx_bytes() <= (4 << 20), (
        f"GrammarHelperCache(64) exceeded 4 MiB cap: {distinct_cache.approx_bytes()} B"
    )
    st = distinct_cache.stats()
    assert st["size"] == 64 and st["misses"] == 70 and st["approx_bytes"] <= (4 << 20)

    # Multi-thread concurrency: 8 threads hammering overlapping schemas -> 0 races/errors
    race_cache = GrammarHelperCache(max_entries=64)
    shared_schemas = [
        {
            "type": "object",
            "properties": {f"k{i % 8}": {"type": "integer"}},
            "required": [f"k{i % 8}"],
            "additionalProperties": False,
        }
        for i in range(64)
    ]

    def _worker(i: int) -> GrammarHelper:
        return race_cache.get_or_compile(
            tok, shared_schemas[i], new_to_old=new_to_old, helper_cls=Qwen4GrammarHelper
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        outs = list(pool.map(_worker, range(64)))
    assert len(outs) == 64
    for i in range(8):
        first = outs[i]
        for j in range(i, 64, 8):
            assert outs[j] is first


# ---------------------------------------------------------------------------
# Part A2: fast-qwen3 WhitespaceGuard wiring & Row-24 fixed-mode zero-diff
# ---------------------------------------------------------------------------


def test_qwen3_whitespace_guard_caps_64_spaces_on_flex_and_zero_diff_on_fixed() -> None:
    from fast_qwen3.engine import FastQwen3Engine

    tok = _MiniJsonTokenizer()
    eng = FastQwen3Engine.__new__(FastQwen3Engine)
    eng.tokenizer = tok
    eng._new_to_old = np.arange(tok.vocab_size, dtype=np.int32)
    eng._grammar_cache = {}
    eng._grammar_lock = __import__("threading").RLock()
    eng._default_whitespace_flexible = True

    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}},
        "required": ["name"],
        "additionalProperties": False,
    }

    gh_flex = eng._get_grammar_helper(schema, whitespace_flexible=True)
    assert gh_flex.max_whitespace_run == DEFAULT_MAX_WHITESPACE_RUN == 32
    m_flex = gh_flex.new_matcher()
    assert isinstance(m_flex, WhitespaceGuardedMatcher)

    # Consume opening `{` so interior JSON whitespace is valid, then attempt 64 space tokens.
    open_ids = list(gh_flex.upfront_ff) or tok.encode("{")
    for tid in open_ids:
        assert m_flex.consume_token(tid)
    space_ids = tok.encode(" ")
    assert len(space_ids) == 1
    sp_id = space_ids[0]
    accepted_spaces = 0
    for _ in range(64):
        if m_flex.validate_tokens([sp_id]):
            assert m_flex.consume_token(sp_id)
            accepted_spaces += 1
        else:
            break
    assert 0 < accepted_spaces <= 32, f"Expected WhitespaceGuard cap <= 32 spaces, got {accepted_spaces}"

    # Row-24 invariant: whitespace_flexible=False MUST keep max_whitespace_run == 0 (unwrapped matcher)
    gh_fixed = eng._get_grammar_helper(schema, whitespace_flexible=False)
    assert gh_fixed.max_whitespace_run == 0
    m_fixed = gh_fixed.new_matcher()
    assert not isinstance(m_fixed, WhitespaceGuardedMatcher)


# ---------------------------------------------------------------------------
# Part A3: Zero reverse imports + stdlib-only per_doc_grammar + prefill delegation
# ---------------------------------------------------------------------------


def test_zero_reverse_gemma4_imports_and_stdlib_per_doc_grammar_and_chunk_delegation() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    grammar_src = (repo_root / "packages/fast-shared/src/fast_shared/grammar.py").read_text(encoding="utf-8")
    assert "from fast_gemma4" not in grammar_src

    rs_lines = (repo_root / "packages/fast-shared/src/fast_shared/rolling_server.py").read_text(encoding="utf-8").splitlines()
    # Seam ~L800-880 MUST have zero reverse imports from fast_gemma4
    seam_txt = "\n".join(rs_lines[799:885])
    assert "from fast_gemma4" not in seam_txt

    # Stdlib-only isolation check (`python3 -B -I -S`)
    g4_src = str(repo_root / "packages/fast-gemma4/src")
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-I",
            "-S",
            "-c",
            (
                "import sys\n"
                f"sys.path.insert(0, {g4_src!r})\n"
                "import fast_gemma4.per_doc_grammar as pdg\n"
                "for mod in ('mlx', 'numpy', 'llguidance', 'tokenizers', 'torch'):\n"
                "    assert mod not in sys.modules, f'unexpected {mod}'\n"
                "print('STDLIB_OK')\n"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Stdlib import failed: {proc.stderr}"
    assert "STDLIB_OK" in proc.stdout

    # Verify fast-qwen3._resolve_prefill_chunk_size delegates to fast_shared.runtime_lessons
    from fast_qwen3.engine import FastQwen3Engine
    from fast_shared.runtime_lessons import resolve_prefill_chunk_size

    src = inspect.getsource(FastQwen3Engine._resolve_prefill_chunk_size)
    assert "resolve_prefill_chunk_size" in src
    for is_moe in (False, True):
        for n_tok in (64, 512, 2048, 8192):
            eng = FastQwen3Engine.__new__(FastQwen3Engine)
            eng.model = types.SimpleNamespace(cfg=types.SimpleNamespace(is_moe=is_moe, hidden_size=2560))
            eng._is_apple10 = False
            eng._is_low_ram = False
            assert eng._resolve_prefill_chunk_size(n_tok) == resolve_prefill_chunk_size(
                total_tokens=n_tok,
                is_apple10=False,
                is_low_ram=False,
                is_moe=is_moe,
                hidden_size=2560,
                env_var="FAST_SILICON_QWEN3_PREFILL_CHUNK",
            )


# ---------------------------------------------------------------------------
# Part B: Attack-B2 MatcherRoundTx non-poisoning & 256-entry nested guard fuzz
# ---------------------------------------------------------------------------


def test_matcher_round_tx_attack_b2_non_poisoning() -> None:
    tok = _MiniJsonTokenizer()
    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}, "ok": {"type": "boolean"}},
        "required": ["name", "ok"],
        "additionalProperties": False,
    }
    gh = GrammarHelper(tok, schema, whitespace_flexible=True, max_whitespace_run=32)
    m = gh.new_matcher()

    # Capture clean mask before attack rounds
    valid_json_toks = tok.encode('{"name": "Alice", "ok": true}')
    upfront = list(gh.upfront_ff)
    assert valid_json_toks[: len(upfront)] == upfront
    rem_toks = valid_json_toks[len(upfront) :]

    for step in range(min(8, len(rem_toks))):
        before_mask = gh.active_valid_mask(m).copy()
        before_ws = [g.run for g in find_whitespace_guards(m)]

        # Simulate Attack-B2: consume valid tokens inside a tx, then abort mid-round
        tx = MatcherRoundTx(m)
        tx.consume_token(rem_toks[step])
        if step + 1 < len(rem_toks):
            tx.consume_tokens([rem_toks[step + 1]])
        tx.rollback()

        # Verify 0 state poisoning on both DFA mask and nested WhitespaceGuard
        after_mask = gh.active_valid_mask(m)
        after_ws = [g.run for g in find_whitespace_guards(m)]
        assert np.array_equal(before_mask, after_mask), f"Mask poisoned after rollback at step {step}"
        assert before_ws == after_ws, f"WhitespaceGuard poisoned after rollback at step {step}"

        # Commit one real step and continue
        tx_ok = MatcherRoundTx(m)
        tx_ok.consume_token(rem_toks[step])
        m = tx_ok.commit()


def test_nested_sync_whitespace_guard_256_entry_rollback_fuzz() -> None:
    tok = _MiniJsonTokenizer()
    schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "ok": {"type": "boolean"},
        },
        "required": ["name", "ok"],
        "additionalProperties": False,
    }
    gh = GrammarHelper(tok, schema, whitespace_flexible=True, max_whitespace_run=8)
    raw_m = gh.new_matcher()
    assert isinstance(raw_m, WhitespaceGuardedMatcher)
    # Double-nested SyncMatcher(WhitespaceGuardedMatcher(LLMatcher), ...) — the exact nesting bug fixed in fs-1pnn!
    nested = SyncMatcher(raw_m, gh.new_matcher())
    guards = find_whitespace_guards(nested)
    assert len(guards) == 2 and all(isinstance(g, WhitespaceGuard) for g in guards)

    # Consume opening `{` so interior JSON whitespace is valid, then 3 spaces so run == 3 (non-zero baseline!)
    for tid in (list(gh.upfront_ff) or tok.encode("{")):
        assert nested.consume_token(tid)
    sp_id = tok.encode(" ")[0]
    rng = np.random.default_rng(2026)

    for _ in range(3):
        assert nested.consume_token(sp_id)
    assert [g.run for g in guards] == [3, 3]

    baseline_mask = gh.active_valid_mask(nested).copy()
    valid_ids = [int(i) for i in np.flatnonzero(baseline_mask)]
    assert valid_ids

    walker = ConstrainedMtpWalker(
        nested,
        tok.vocab_size,
        tok.stop_token_ids,
        {},
        {},
        ff_splice=True,
    )

    for trial in range(256):
        # Mix space tokens, valid tokens, and random tokens in MTP candidate matrix
        cands = []
        for _step in range(4):
            row = [sp_id] + [int(rng.choice(valid_ids)) for _ in range(3)] + [int(rng.integers(0, tok.vocab_size)) for _ in range(4)]
            cands.append(row)
        _ = walker.build_draft(cands, [tok.bos_token_id, sp_id], max_draft=4)
        assert [g.run for g in guards] == [3, 3], f"Trial {trial}: run drifted to {[g.run for g in guards]}"
        assert np.array_equal(gh.active_valid_mask(nested), baseline_mask), f"Trial {trial}: mask drifted"

    # Also verify exception unwind inside preserve_whitespace_guards
    with pytest.raises(RuntimeError, match="boom"):
        with preserve_whitespace_guards(nested):
            guards[0].run = 99
            guards[1].run = 77
            raise RuntimeError("boom")
    assert [g.run for g in guards] == [3, 3]


def test_qwen4_mtp_tracker_rebased_and_rolling_suffix_handoff_wired() -> None:
    from fast_qwen4 import mtp as q4_mtp, rolling as q4_rolling

    assert "_catchup" in inspect.getsource(q4_mtp._MtpDraftTracker.__init__)
    assert "LazyMtpCatchupTracker" in inspect.getsource(q4_mtp._MtpDraftTracker.__init__)
    assert "preserve_whitespace_guards" in inspect.getsource(q4_mtp._draft_suffix_candidates)
    assert "suffix_drafter" in inspect.getsource(q4_rolling.FastQwen4RollingEngine._run_pass)


# ---------------------------------------------------------------------------
# Part C: Gemma-4 GaaD FF-splice greedy parity + Row 216 suffix-route invariant
# ---------------------------------------------------------------------------


class _DeterministicJsonMockGemma4Model:
    """Pure-CPU deterministic Gemma-4 mock emitting a multi-field JSON sequence."""

    def __init__(self, target_seq: list[int], vocab_size: int, hidden_size: int = 8) -> None:
        self.target_seq = list(target_seq)
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.new_to_old = np.arange(self.vocab_size, dtype=np.int32)
        self.old_to_new = np.arange(self.vocab_size, dtype=np.int32)
        self.window_size = 512
        self.swa_layers = [0]
        self.full_layers = [1]
        self.enable_moe = False
        self.softcap = 30.0
        self._cold_lm_head = None
        self.verify_calls = 0

    def _logits_for_pos(self, pos_idx: int) -> mx.array:
        arr = np.full((self.vocab_size,), -10.0, dtype=np.float32)
        tok = self.target_seq[min(pos_idx, len(self.target_seq) - 1)]
        arr[tok] = 10.0
        return mx.array(arr, dtype=mx.float32)

    def _apply_lm_head(self, x_in: mx.array, *, apply_softcap: bool = True) -> mx.array:
        del apply_softcap
        B, L, _ = x_in.shape
        rows = []
        for b in range(B):
            row_l = []
            for j in range(L):
                pos_idx = int(round(float(x_in[b, j, 0].item())))
                row_l.append(self._logits_for_pos(pos_idx))
            rows.append(mx.stack(row_l, axis=0))
        return mx.stack(rows, axis=0)

    def forward_decode_step_slot(
        self,
        toks: mx.array,
        cache: dict[str, Any],
        off_cur: mx.array,
        slot_idx: mx.array,
        *,
        n_keep: int = 1,
        return_logits: bool = False,
    ) -> tuple[mx.array, mx.array]:
        del slot_idx, n_keep
        B = int(toks.shape[0])
        l_sys = int(cache["l_sys"])
        xs = []
        ams = []
        for b in range(B):
            pos_idx = int(off_cur[b].item()) - l_sys
            x_v = mx.full((1, self.hidden_size), float(pos_idx), dtype=mx.float32)
            xs.append(x_v)
            ams.append(self.target_seq[min(pos_idx, len(self.target_seq) - 1)])
        x_out = mx.stack(xs, axis=0)
        cache["_last_x_in"] = x_out
        am_mx = mx.array(ams, dtype=mx.int32)
        if return_logits:
            return self._apply_lm_head(x_out), am_mx
        return x_out, am_mx

    def forward_ff_jump_slot(
        self,
        toks: mx.array,
        cache: dict[str, Any],
        off_cur: mx.array,
        slot_idx: mx.array,
        *,
        return_logits: bool = False,
    ) -> tuple[mx.array, mx.array]:
        k_c = int(toks.shape[1])
        x_out, am_2d = self.forward_verify_mtp_slot(
            toks, cache, off_cur, slot_idx=slot_idx, return_logits=return_logits, keep_from_col=k_c - 1
        )
        return x_out, am_2d[:, 0]

    def forward_verify_mtp_slot(
        self,
        toks: mx.array,
        cache: dict[str, Any],
        off_cur: mx.array,
        slot_idx: mx.array | None = None,
        *,
        return_logits: bool = False,
        keep_from_col: int = 0,
    ) -> tuple[mx.array, mx.array]:
        del slot_idx
        self.verify_calls += 1
        B, L_q = int(toks.shape[0]), int(toks.shape[1])
        l_sys = int(cache["l_sys"])
        xs = []
        ams = []
        for b in range(B):
            base = int(off_cur[b].item()) - l_sys
            x_cols = []
            am_cols = []
            for j in range(keep_from_col, L_q):
                pos_idx = base + j
                x_cols.append(mx.full((self.hidden_size,), float(pos_idx), dtype=mx.float32))
                am_cols.append(self.target_seq[min(pos_idx, len(self.target_seq) - 1)])
            xs.append(mx.stack(x_cols, axis=0))
            ams.append(am_cols)
        x_out = mx.stack(xs, axis=0)
        cache["_last_x_in"] = x_out
        am_mx = mx.array(ams, dtype=mx.int32)
        if return_logits:
            return self._apply_lm_head(x_out), am_mx
        return x_out, am_mx


class _MockMtpDrafter:
    """Pure-CPU drafter that predicts the exact remaining JSON token sequence."""

    def __init__(self, target_seq: list[int], vocab_size: int) -> None:
        self.target_seq = list(target_seq)
        self.vocab_size = int(vocab_size)
        self.prefix_calls = 0

    def draft_k_candidates(
        self,
        anchor_tokens: mx.array,
        seed_hidden: mx.array,
        cache: dict[str, Any],
        off_cur: mx.array,
        k: int,
        *,
        top_m: int = 16,
        slot_idx: mx.array | None = None,
    ) -> mx.array:
        del anchor_tokens, seed_hidden, slot_idx
        B = int(off_cur.shape[0])
        l_sys = int(cache["l_sys"])
        out = np.zeros((B, int(k), max(1, int(top_m))), dtype=np.int32)
        for b in range(B):
            base = int(off_cur[b].item()) - l_sys
            for step in range(int(k)):
                tok = self.target_seq[min(base + step, len(self.target_seq) - 1)]
                out[b, step, 0] = tok
        return mx.array(out, dtype=mx.int32)

    def draft_k_candidates_from_prefix(
        self,
        prefix_tokens: mx.array,
        seed_hidden: mx.array,
        cache: dict[str, Any],
        off_cur: mx.array,
        k: int,
        *,
        top_m: int = 16,
        slot_idx: mx.array | None = None,
    ) -> mx.array:
        del seed_hidden, slot_idx
        self.prefix_calls += 1
        B, m_p = int(prefix_tokens.shape[0]), int(prefix_tokens.shape[1])
        l_sys = int(cache["l_sys"])
        out = np.zeros((B, int(k), max(1, int(top_m))), dtype=np.int32)
        for b in range(B):
            base = int(off_cur[b].item()) - l_sys + (m_p - 1)
            for step in range(int(k)):
                tok = self.target_seq[min(base + step, len(self.target_seq) - 1)]
                out[b, step, 0] = tok
        return mx.array(out, dtype=mx.int32)


def test_gemma4_mtp_and_cascade_ff_splice_exact_greedy_parity() -> None:
    from fast_gemma4.grammar import GrammarHelper as GemmaGrammarHelper
    from fast_gemma4.mtp_drafter import run_decode_mtp
    from fast_gemma4.speculative import run_decode_suffix_mtp_cascade_b1

    tok = _MiniJsonTokenizer()
    schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "ok": {"type": "boolean"},
            "val": {"type": "string"},
        },
        "required": ["name", "ok", "val"],
        "additionalProperties": False,
    }
    gh = GemmaGrammarHelper(tok, schema, whitespace_flexible=False, canon_bpe_tier_a=False)
    full_json = '{"name":"Alice","ok":true,"val":"ok"}'
    full_ids = tok.encode(full_json)
    upfront = list(gh.upfront_ff)
    assert full_ids[: len(upfront)] == upfront
    # Target emits the remaining JSON tokens followed by EOS
    target_rem = full_ids[len(upfront) :] + [tok.eos_token_id]

    def _make_cache() -> dict[str, Any]:
        return {
            "batch_size": 1,
            "l_sys": 0,
            "swa_cap": 1024,
            "full_cap": 1024,
            "drain_slack": 32,
            "layers": [{"cap": 1024}, {"cap": 1024}],
            "_last_x_in": mx.full((1, 1, 8), 0.0, dtype=mx.float32),
        }

    # 1. `run_decode_mtp`: ff_splice=False vs ff_splice=True -> 100% greedy parity
    m_off = _DeterministicJsonMockGemma4Model(target_rem, tok.vocab_size)
    d_off = _MockMtpDrafter(target_rem, tok.vocab_size)
    c_off = _make_cache()
    init_lg = m_off._apply_lm_head(c_off["_last_x_in"])
    res_off = run_decode_mtp(
        m_off,
        d_off,
        tok.stop_token_ids,
        gh,
        init_lg,
        mx.array([1], dtype=mx.int32),
        c_off,
        1,
        max_tokens=64,
        draft_k=3,
        doc_prompts=[[tok.bos_token_id] + upfront],
        ff_splice=False,
    )

    m_on = _DeterministicJsonMockGemma4Model(target_rem, tok.vocab_size)
    d_on = _MockMtpDrafter(target_rem, tok.vocab_size)
    c_on = _make_cache()
    res_on = run_decode_mtp(
        m_on,
        d_on,
        tok.stop_token_ids,
        gh,
        init_lg,
        mx.array([1], dtype=mx.int32),
        c_on,
        1,
        max_tokens=64,
        draft_k=3,
        doc_prompts=[[tok.bos_token_id] + upfront],
        ff_splice=True,
    )
    assert res_off["valid_schemas"] == [True]
    assert res_on["valid_schemas"] == [True]
    assert res_on["gen_toks"] == res_off["gen_toks"]
    assert res_on["verify_steps"] <= res_off["verify_steps"]
    assert res_on["ff_spliced"] > 0 or res_on["ff_bypassed"] > 0

    # 2. `run_decode_suffix_mtp_cascade_b1`: ff_splice=False vs ff_splice=True -> 100% greedy parity
    m_c_off = _DeterministicJsonMockGemma4Model(target_rem, tok.vocab_size)
    d_c_off = _MockMtpDrafter(target_rem, tok.vocab_size)
    c_c_off = _make_cache()
    res_c_off = run_decode_suffix_mtp_cascade_b1(
        m_c_off,
        tok.stop_token_ids,
        gh,
        c_c_off["_last_x_in"],
        mx.array([target_rem[0]], dtype=mx.int32),
        mx.array([1], dtype=mx.int32),
        c_c_off,
        [tok.bos_token_id] + upfront,
        suffix_drafter=None,
        mtp_drafter=d_c_off,
        max_tokens=64,
        mtp_draft_k=3,
        ff_splice=False,
    )

    m_c_on = _DeterministicJsonMockGemma4Model(target_rem, tok.vocab_size)
    d_c_on = _MockMtpDrafter(target_rem, tok.vocab_size)
    c_c_on = _make_cache()
    res_c_on = run_decode_suffix_mtp_cascade_b1(
        m_c_on,
        tok.stop_token_ids,
        gh,
        c_c_on["_last_x_in"],
        mx.array([target_rem[0]], dtype=mx.int32),
        mx.array([1], dtype=mx.int32),
        c_c_on,
        [tok.bos_token_id] + upfront,
        suffix_drafter=None,
        mtp_drafter=d_c_on,
        max_tokens=64,
        mtp_draft_k=3,
        ff_splice=True,
    )
    assert res_c_off["valid_schemas"] == [True]
    assert res_c_on["valid_schemas"] == [True]
    assert res_c_on["gen_toks"] == res_c_off["gen_toks"] == res_off["gen_toks"]
    assert res_c_on["verify_steps"] <= res_c_off["verify_steps"]

    # Row 192/64 policy check: temperature > 0 unconditionally disables ff_splice even if explicitly requested
    assert resolve_mtp_ff_splice(None, temperature=0.6, default_greedy=True) is False
    assert resolve_mtp_ff_splice(True, temperature=0.6, default_greedy=True) is False
    assert resolve_mtp_ff_splice(None, temperature=0.0, default_greedy=False) is False
    assert resolve_mtp_ff_splice(None, temperature=0.0, default_greedy=True) is True


def test_grammar_helper_cache_preserves_subclass_defaults_separators_row190_and_extra_kwargs() -> None:
    """Regression for BLOCKER-2: GrammarHelperCache preserves per-subclass Row-24 defaults, separators, Row-190 fence, and extra_kwargs."""
    from fast_gemma4.grammar import GrammarHelper as GemmaGrammarHelper
    from fast_gpt_oss.grammar import GrammarHelper as GptOssGrammarHelper
    from fast_qwen4.grammar import Qwen4GrammarHelper

    tok = _MiniJsonTokenizer()
    new_to_old = np.arange(tok.vocab_size, dtype=np.int32)
    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}, "val": {"type": "integer"}},
        "required": ["name", "val"],
        "additionalProperties": False,
    }

    cache = GrammarHelperCache(max_entries=64)
    # 1. Omitting kwargs in get_or_compile MUST match direct construction identically across all 3 subclasses!
    for cls in (GemmaGrammarHelper, GptOssGrammarHelper, Qwen4GrammarHelper):
        direct = cls(tok, schema, new_to_old)
        cached = cache.get_or_compile(tok, schema, new_to_old, helper_cls=cls)
        assert cached.separators == direct.separators, f"{cls.__name__} separators mismatch"
        assert cached.whitespace_flexible == direct.whitespace_flexible, f"{cls.__name__} whitespace_flexible mismatch"
        assert cached.max_whitespace_run == direct.max_whitespace_run, f"{cls.__name__} max_whitespace_run mismatch"
        assert cached.canon_bpe_tier_a == direct.canon_bpe_tier_a, f"{cls.__name__} canon_bpe_tier_a mismatch"

        # 2. Explicit separators=(", ", ": ") and canon_bpe_tier_a=False on cache miss MUST succeed across all 3 subclasses!
        sep_cached = cache.get_or_compile(
            tok,
            schema,
            new_to_old,
            helper_cls=cls,
            separators=(", ", ": "),
            canon_bpe_tier_a=False,
        )
        assert sep_cached.separators == (", ", ": ")
        assert sep_cached.canon_bpe_tier_a is False

    # 3. Row 190 fail-closed: canon_bpe_tier_a=True on non-Gemma-4 subclasses MUST raise ValueError!
    with pytest.raises(ValueError):
        cache.get_or_compile(tok, schema, new_to_old, helper_cls=GptOssGrammarHelper, canon_bpe_tier_a=True)
    with pytest.raises(ValueError):
        GptOssGrammarHelper(tok, schema, new_to_old, canon_bpe_tier_a=True)
    with pytest.raises(ValueError):
        cache.get_or_compile(tok, schema, new_to_old, helper_cls=Qwen4GrammarHelper, canon_bpe_tier_a=True)

    # 4. Distinct extra_kwargs MUST NOT collide in cache_key!
    class _ExtraTagHelper(GrammarHelper):
        def __init__(self, tokenizer: Any, sch: str | dict[str, Any], n2o: np.ndarray | None = None, *, custom_tag: str = "a", **kw: Any) -> None:
            super().__init__(tokenizer, sch, n2o, **kw)
            self.custom_tag = custom_tag

    h_a = cache.get_or_compile(tok, schema, new_to_old, helper_cls=_ExtraTagHelper, custom_tag="alpha")
    h_b = cache.get_or_compile(tok, schema, new_to_old, helper_cls=_ExtraTagHelper, custom_tag="beta")
    h_a2 = cache.get_or_compile(tok, schema, new_to_old, helper_cls=_ExtraTagHelper, custom_tag="alpha")
    assert h_a is not h_b
    assert h_a.custom_tag == "alpha" and h_b.custom_tag == "beta"
    assert h_a2 is h_a
