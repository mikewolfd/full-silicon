"""Pure-CPU regression tests for Bugfix Lane 7 (`fs-iokp`, `fs-idrn`, `fs-yzsa` grammar slice).

Covers:
  - `fs-iokp` Part A: `WhitespaceGuardedMatcher` & `CanonBPEGuardedMatcher` & `SyncMatcher`
    `.consume_token(s)` non-poisoning + OOV guards (`-1`, `0`, `vocab_size-1`, `vocab_size`,
    `vocab_size+5`, invalid in-range, multi-token partial-failure chunks) on real `llguidance.LLMatcher`.
  - `fs-iokp` Part B & C (`BUG-GRAM-3`):
    - (1a) `WhitespaceGuardedMatcher.compute_bitmask()` fail-open commit via `consume_tokens_non_poisoning(..., allow_guard_fail_open=True)`
    - (1b) `MatcherRoundTx._consume_live_zc_span` upfront OOV guards (zero `OverflowError`, zero live `LLMatcher` poisoning even on bare `LLMatcher` without explicit `vocab_size`)
    - (1c) Forced FF runs crossing `WhitespaceGuardedMatcher.limit` (7/7 forced tokens accepted, not dropped to 0)
    - AST coverage check confirming zero raw `.consume_token(s)` / unchecked matcher `.rollback` sites remain across owned LLM engines, `rolling_server.py`, and `markdown_struct.py`.
    - `rolling_server._rolling_matcher` / `_consume_forced` & `markdown_struct.DynamicTableRowGrammar` OOV safety.
  - `fs-yzsa` (`grammar.py:829`): `gather_topk_stats_mlx` passes `stable_ties=True` to `hist11_fp16bin_topk_f32_metal`.
  - `fs-idrn`: `SessionSuffixTree.draft_tree` active-set $A_t$ pre-masking fixing both Ghost Confidence
    (`confidence == 0.50, hit_count == 2 -> w_opt == 1`) and False Suppression (`top_share == 1.0, K == 4`),
    honoring `_token_in_bounds` OOV guard (Dead-End #60) and inline exception-safe `preserve_whitespace_guards`.
"""

from __future__ import annotations

import ast
from collections.abc import Sequence
import json
from pathlib import Path
from typing import Any

import llguidance
import mlx.core as mx
import numpy as np
import pytest
from tokenizers import AddedToken, Tokenizer, decoders, pre_tokenizers
from tokenizers.models import BPE

from fast_shared.grammar import (
    CanonBPEGuard,
    CanonBPEGuardedMatcher,
    MatcherRoundTx,
    SyncMatcher,
    WhitespaceGuard,
    WhitespaceGuardedMatcher,
    WhitespaceProfile,
    consume_tokens_non_poisoning,
    gather_topk_stats_mlx,
    get_canon_bpe_profile,
    get_whitespace_profile,
    validate_token_non_poisoning,
)
from fast_shared.markdown_struct import DynamicTableRowGrammar
from fast_shared.rolling_server import _consume_forced, _rolling_matcher
from fast_shared.suffix_drafter import (
    MOE_C_TGT,
    SessionSuffixTree,
    select_dinkelbach_draft_len,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


class _ByteBPETok:
    """Self-contained byte-level BPE tokenizer compatible with real `llguidance.LLTokenizer`."""

    def __init__(self) -> None:
        base_pieces = ["<pad>", "<eos>", "<bos>"] + sorted(pre_tokenizers.ByteLevel.alphabet())
        vocab: dict[str, int] = {piece: idx for idx, piece in enumerate(base_pieces)}
        merges: list[tuple[str, str]] = [
            ("{", '"'),
            ('"', ":"),
            ('":', "Ġ"),
            ("Ġ", "Ġ"),
            ("ĠĠ", "Ġ"),
            ("A", "l"),
            ("i", "c"),
            ("ic", "e"),
            ("Al", "ice"),
        ]
        for left, right in merges:
            merged = left + right
            if merged not in vocab:
                vocab[merged] = len(vocab)
        raw = Tokenizer(BPE(vocab=vocab, merges=merges))
        raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
        raw.decoder = decoders.ByteLevel()
        raw.add_special_tokens([AddedToken(piece, special=True) for piece in base_pieces[:3]])
        self._raw = raw
        self.eos_token_id = 1
        self.vocab_size = len(vocab)
        self._ltok = llguidance.LLTokenizer(raw.to_str(), eos_token=self.eos_token_id)

    def llguidance_tokenizer(self) -> llguidance.LLTokenizer:
        return self._ltok

    def encode(self, text: str) -> list[int]:
        return [int(t) for t in self._raw.encode(text, add_special_tokens=False).ids]


def _mask_u32(matcher: Any, vocab_size: int) -> np.ndarray:
    n_words = (int(vocab_size) + 31) // 32
    buf = np.zeros(n_words, dtype=np.uint32)
    matcher.unsafe_compute_mask_ptr(int(buf.ctypes.data), int(buf.nbytes))
    return buf


def _unwrap_ll(matcher: Any) -> Any:
    cur = matcher
    while True:
        if getattr(cur, "kind_m", None) is not None:
            cur = cur.kind_m
        elif getattr(cur, "_inner", None) is not None:
            cur = cur._inner
        else:
            return cur


def _make_open_json_string_state() -> tuple[
    _ByteBPETok, llguidance.LLTokenizer, Any, int, int, list[int]
]:
    tok = _ByteBPETok()
    ltok = tok.llguidance_tokenizer()
    schema = json.dumps(
        {
            "type": "object",
            "properties": {"v": {"type": "string"}},
            "required": ["v"],
            "additionalProperties": False,
        }
    )
    gram = llguidance.JsonCompiler(separators=(",", ":"), whitespace_flexible=False).compile(schema)
    m = llguidance.LLMatcher(ltok, gram)
    prefix = tok.encode('{"v":"')
    assert m.try_consume_tokens(prefix) == len(prefix)
    valid_tok = tok.encode("a")[0]
    invalid_tok = tok.encode("\n")[0]
    assert m.validate_tokens([valid_tok]) == 1
    assert m.validate_tokens([invalid_tok]) == 0
    complete_tail = tok.encode('a"}')
    return tok, ltok, m, valid_tok, invalid_tok, complete_tail


# =============================================================================
# 1. fs-iokp Part A: Guarded matcher consume_token(s) non-poisoning & OOV guards
# =============================================================================


def test_fs_iokp_part_a_guarded_matchers_oov_invalid_and_partial_chunks_no_poison_cpu() -> None:
    """Real LLMatcher + WhitespaceGuardedMatcher + CanonBPEGuardedMatcher + SyncMatcher resist OOV/invalid/partial chunks."""
    tok, ltok, base_m, valid_tok, invalid_tok, complete_tail = _make_open_json_string_state()
    vsz = tok.vocab_size
    ws_prof = get_whitespace_profile(ltok)
    canon_prof = get_canon_bpe_profile(ltok, include_other_valid=False)

    def _build_variants() -> list[tuple[str, Any]]:
        return [
            ("ws", WhitespaceGuardedMatcher(base_m.deep_copy(), WhitespaceGuard(limit=8, profile=ws_prof))),
            (
                "canon",
                CanonBPEGuardedMatcher(
                    base_m.deep_copy(),
                    CanonBPEGuard(canon_prof, eos_token_id=tok.eos_token_id),
                    enforce_dynamic=True,
                ),
            ),
            (
                "nested_ws_canon",
                WhitespaceGuardedMatcher(
                    CanonBPEGuardedMatcher(
                        base_m.deep_copy(),
                        CanonBPEGuard(canon_prof, eos_token_id=tok.eos_token_id),
                        enforce_dynamic=True,
                    ),
                    WhitespaceGuard(limit=8, profile=ws_prof),
                ),
            ),
            ("sync_raw", SyncMatcher(base_m.deep_copy(), base_m.deep_copy())),
        ]

    # Single-token adversarial values: -1, 0, vocab_size-1, vocab_size, vocab_size+5, invalid in-range
    probes = [-1, 0, vsz - 1, vsz, vsz + 5, invalid_tok]

    for name, m_var in _build_variants():
        raw_ll = _unwrap_ll(m_var)
        mask0 = _mask_u32(m_var, vsz)
        for bad_t in probes:
            # Skip any token that happens to be grammar-valid (e.g. if vsz-1 were valid in-string)
            if 0 <= bad_t < vsz and validate_token_non_poisoning(m_var, bad_t, vocab_size=vsz):
                continue
            assert m_var.consume_token(bad_t) is False, f"{name}: expected False for {bad_t}"
            assert raw_ll.is_error() is False, f"{name}: LLMatcher poisoned on consume_token({bad_t})"
            assert str(raw_ll.stop_reason()) != "InternalError"
            assert np.array_equal(_mask_u32(m_var, vsz), mask0), f"{name}: mask drifted after {bad_t}"

            assert m_var.consume_tokens([bad_t]) is False
            assert raw_ll.is_error() is False
            assert np.array_equal(_mask_u32(m_var, vsz), mask0)

        # Multi-token partial-failure chunks: [valid, invalid], [valid, -1], [valid, vsz], [valid, vsz+5]
        for chunk in (
            [valid_tok, invalid_tok],
            [valid_tok, -1],
            [valid_tok, vsz],
            [valid_tok, vsz + 5],
        ):
            assert m_var.consume_tokens(chunk) is False, f"{name}: partial chunk {chunk} should fail atomically"
            assert raw_ll.is_error() is False, f"{name}: LLMatcher poisoned on partial chunk {chunk}"
            assert str(raw_ll.stop_reason()) != "InternalError"
            assert np.array_equal(_mask_u32(m_var, vsz), mask0), f"{name}: partial state leaked on {chunk}"

        # Raw consume_tokens_non_poisoning on bare LLMatcher WITHOUT vocab_size must ALSO never poison!
        bare = base_m.deep_copy()
        bare_mask0 = _mask_u32(bare, vsz)
        for bad_oov in (-1, vsz, vsz + 5, vsz + 100):
            assert consume_tokens_non_poisoning(bare, [bad_oov]) is False
            assert bare.is_error() is False
            assert str(bare.stop_reason()) != "InternalError"
            assert np.array_equal(_mask_u32(bare, vsz), bare_mask0)
        assert consume_tokens_non_poisoning(bare, [valid_tok, vsz]) is False
        assert bare.is_error() is False
        assert np.array_equal(_mask_u32(bare, vsz), bare_mask0)

        # Confirm exact valid completion still succeeds cleanly!
        assert m_var.consume_tokens(complete_tail) is True
        assert m_var.is_accepting() is True
        assert raw_ll.is_error() is False


# =============================================================================
# 2. fs-iokp Part C (BUG-GRAM-3): Live ZC MatcherRoundTx OOV + Fail-Open + FF
# =============================================================================


def test_fs_iokp_part_c_matcher_round_tx_live_zc_oov_no_poison_cpu() -> None:
    """BUG-GRAM-3 (1b): `MatcherRoundTx._consume_live_zc_span` never throws OverflowError or poisons live LLMatcher."""
    tok, ltok, base_m, valid_tok, invalid_tok, complete_tail = _make_open_json_string_state()
    vsz = tok.vocab_size
    ws_prof = get_whitespace_profile(ltok)

    for label, m_live in (
        ("bare_ll", base_m.deep_copy()),
        ("ws_guarded", WhitespaceGuardedMatcher(base_m.deep_copy(), WhitespaceGuard(limit=8, profile=ws_prof))),
    ):
        raw_ll = _unwrap_ll(m_live)
        mask0 = _mask_u32(m_live, vsz)

        # Single OOV / negative / invalid tokens in live ZC tx (even WITHOUT passing vocab_size!)
        for bad_t in (-1, vsz, vsz + 5, vsz + 100, invalid_tok):
            tx = MatcherRoundTx(m_live)
            with pytest.raises(RuntimeError):
                tx.consume_token(bad_t)
            tx.rollback()
            assert raw_ll.is_error() is False, f"{label}: poisoned on tx.consume_token({bad_t})"
            assert str(raw_ll.stop_reason()) != "InternalError"
            assert np.array_equal(_mask_u32(m_live, vsz), mask0)

        # Multi-token span with valid prefix + OOV tail -> rolls back cleanly, zero poison
        for bad_span in ([valid_tok, -1], [valid_tok, vsz], [valid_tok, vsz + 100], [valid_tok, invalid_tok]):
            tx2 = MatcherRoundTx(m_live)
            with pytest.raises(RuntimeError):
                tx2.consume_tokens(bad_span)
            tx2.rollback()
            assert raw_ll.is_error() is False, f"{label}: poisoned on tx.consume_tokens({bad_span})"
            assert str(raw_ll.stop_reason()) != "InternalError"
            assert np.array_equal(_mask_u32(m_live, vsz), mask0)

        # Still completely usable after every aborted OOV round!
        tx_ok = MatcherRoundTx(m_live)
        tx_ok.consume_tokens(complete_tail)
        m_done = tx_ok.commit()
        assert m_done.is_accepting() is True
        assert raw_ll.is_error() is False


def test_fs_iokp_part_c_fail_open_and_forced_ff_under_whitespace_guard_cpu() -> None:
    """BUG-GRAM-3 (1a) & (1c): Guard fail-open single token & 7-token forced FF both commit via safe helper."""
    tok = _ByteBPETok()
    ltok = tok.llguidance_tokenizer()
    ws_prof = get_whitespace_profile(ltok)
    sp_id = tok.encode(" ")[0]

    # (1a) Lark grammar requiring exactly 3 literal spaces -> with limit=2, 3rd space forces bitmask fail-open!
    lark_3sp = 'start: "   " "x"'
    m_raw = llguidance.LLMatcher(ltok, llguidance.grammar_from("lark", lark_3sp))
    wg = WhitespaceGuard(limit=2, profile=ws_prof)
    wgm = WhitespaceGuardedMatcher(m_raw, wg)

    # Consume first two spaces cleanly
    assert consume_tokens_non_poisoning(wgm, [sp_id, sp_id], allow_guard_fail_open=True, vocab_size=tok.vocab_size)
    # 3rd space is blocked by raw try_consume_tokens (would have raised RuntimeError in qwen3 engine/rolling!)
    assert int(wgm.try_consume_tokens([sp_id])) == 0
    # Safe helper with allow_guard_fail_open=True commits cleanly without poisoning!
    assert consume_tokens_non_poisoning(wgm, [sp_id], allow_guard_fail_open=True, vocab_size=tok.vocab_size) is True
    assert m_raw.is_error() is False

    # (1c) Forced FF run of 7 tokens crossing WhitespaceGuard limit=1
    lark_ff = 'start: "    abc" "x"'
    m_ff_raw = llguidance.LLMatcher(ltok, llguidance.grammar_from("lark", lark_ff))
    wgm_ff = WhitespaceGuardedMatcher(m_ff_raw, WhitespaceGuard(limit=1, profile=ws_prof))
    ff_toks = [int(t) for t in wgm_ff.compute_ff_tokens()]
    assert len(ff_toks) >= 2
    # Bare try_consume_tokens drops leading multi-space FF token(s) to 0 when > limit=1
    m_bare_check = wgm_ff.deep_copy()
    bare_n = int(m_bare_check.try_consume_tokens(ff_toks))
    assert bare_n < len(ff_toks)
    # Safe helper accepts ALL forced tokens!
    assert consume_tokens_non_poisoning(wgm_ff, ff_toks, allow_guard_fail_open=True, vocab_size=tok.vocab_size) is True
    assert m_ff_raw.is_error() is False


def test_fs_iokp_rolling_server_and_markdown_struct_oov_safety_cpu() -> None:
    """`rolling_server` helpers & `DynamicTableRowGrammar` fail closed on OOV without poisoning."""
    tok, ltok, base_m, _valid_tok, _invalid_tok, _tail = _make_open_json_string_state()
    vsz = tok.vocab_size

    class _MockGram:
        def __init__(self, m: Any, upfront: list[int]) -> None:
            self._m = m
            self.upfront_ff = upfront
            self.ltok = ltok

        def new_matcher(self, *, consume_upfront: bool = True) -> Any:
            return self._m.deep_copy()

    # _rolling_matcher with OOV upfront token never throws OverflowError or poisons
    g_oov = _MockGram(base_m, [-1, vsz + 3])
    m_out, _ = _rolling_matcher(g_oov, limit=1)
    assert m_out.is_error() is False

    # _consume_forced with bogus OOV FF never poisons
    class _BogusFF:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def compute_ff_tokens(self) -> list[int]:
            return [vsz + 5]

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

    bf = _BogusFF(base_m.deep_copy())
    taken, reason = _consume_forced(bf, remaining=4)
    assert taken == [] and reason == "length"
    assert bf._inner.is_error() is False

    # DynamicTableRowGrammar on OOV token while table lock is active never throws OverflowError or poisons
    dtg = DynamicTableRowGrammar(ltok)
    dtg.advance_text_and_maybe_lock("| a | b |\n", tok.encode("\n")[0])
    assert dtg._matcher is not None
    assert dtg.advance_text_and_maybe_lock("x", -1) == []
    assert dtg._matcher.is_error() is False
    assert dtg.advance_text_and_maybe_lock("x", vsz + 5) == []
    assert dtg._matcher.is_error() is False


def test_fs_iokp_zero_remaining_raw_consume_sites_across_owned_files_cpu() -> None:
    """AST regression check: zero raw unguarded `.consume_token(s)` or raw matcher `.rollback` outside `grammar.py`."""
    owned_files = [
        "packages/fast-shared/src/fast_shared/suffix_drafter.py",
        "packages/fast-shared/src/fast_shared/pld_drafter.py",
        "packages/fast-shared/src/fast_shared/rolling_server.py",
        "packages/fast-shared/src/fast_shared/markdown_struct.py",
        "packages/fast-gemma4/src/fast_gemma4/speculative.py",
        "packages/fast-gemma4/src/fast_gemma4/mtp_drafter.py",
        "packages/fast-gpt-oss/src/fast_gpt_oss/engine.py",
        "packages/fast-qwen3/src/fast_qwen3/engine.py",
        "packages/fast-qwen3/src/fast_qwen3/rolling.py",
        "packages/fast-qwen3/src/fast_qwen3/multimodal_batch.py",
        "packages/fast-qwen4/src/fast_qwen4/engine.py",
        "packages/fast-qwen4/src/fast_qwen4/mtp.py",
        "packages/fast-qwen4/src/fast_qwen4/rolling.py",
    ]
    tx_names = {"matcher_tx", "matcher_tx_k0", "matcher_tx_bh", "tx", "tx_pre", "tx_tail", "tracker", "mtp_catchup", "self"}
    violations: list[str] = []
    for rel in owned_files:
        p = REPO_ROOT / rel
        src = p.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
                continue
            attr = node.func.attr
            if attr not in ("consume_token", "consume_tokens", "rollback"):
                continue
            # Allow MatcherRoundTx / tracker / self.rollback() calls
            recv = node.func.value
            if isinstance(recv, ast.Name) and recv.id in tx_names:
                continue
            violations.append(f"{rel}:{node.lineno} {attr}: {src.splitlines()[node.lineno - 1].strip()}")
    assert violations == [], f"Found raw unguarded matcher calls:\n" + "\n".join(violations)


# =============================================================================
# 3. fs-yzsa (grammar.py:829): hist11_fp16bin_topk_f32_metal(..., stable_ties=True)
# =============================================================================


def test_fs_yzsa_grammar_gather_topk_passes_stable_ties_true_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `grammar.py:gather_topk_stats_mlx` forwards `stable_ties=True` to `hist11_fp16bin_topk_f32_metal`."""
    import fast_shared.grammar as gram_mod
    import fast_shared.topk_metal as tm

    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    seen_kwargs: list[dict[str, Any]] = []
    try:
        monkeypatch.setattr(gram_mod, "_cpu_only_env", lambda: False)
        monkeypatch.setattr(tm, "should_use_hist11_topk_metal", lambda n_rows, v_dim, k_eff: True)

        def _spy_hist11(
            scores: mx.array,
            complete: mx.array | None = None,
            *,
            k: int = 512,
            force_metal: bool = False,
            stable_ties: bool = False,
        ) -> mx.array:
            seen_kwargs.append({"k": k, "stable_ties": stable_ties, "force_metal": force_metal})
            comp = mx.full((int(scores.shape[0]),), int(scores.shape[-1]), dtype=mx.int32)
            return tm._argpartition_topk_fallback(scores, comp, int(k), stable_ties=stable_ties)

        monkeypatch.setattr(tm, "hist11_fp16bin_topk_f32_metal", _spy_hist11)
        logits = mx.ones((4, 32), dtype=mx.float32)
        res = gather_topk_stats_mlx(logits, temperature=1.0, top_k=8)
        assert res is not None
        assert len(seen_kwargs) == 1
        assert seen_kwargs[0]["stable_ties"] is True
        assert seen_kwargs[0]["k"] == 8
    finally:
        mx.set_default_device(prev)


# =============================================================================
# 4. fs-idrn: SessionSuffixTree.draft_tree Active-Set Pre-Masking + Inline Guard
# =============================================================================


class _MockGrammarMatcher:
    def __init__(self, legal_by_depth: dict[int, set[int]], vocab_size: int = 1000) -> None:
        self.legal_by_depth = legal_by_depth
        self.vocab_size = vocab_size
        self.stack: list[int] = []
        self.validate_calls: list[list[int]] = []

    def is_stopped(self) -> bool:
        return False

    def validate_tokens(self, toks: Sequence[int]) -> bool:
        self.validate_calls.append([int(t) for t in toks])
        d = len(self.stack)
        for t in toks:
            if int(t) not in self.legal_by_depth.get(d, set()):
                return False
            d += 1
        return True

    def try_consume_tokens(self, toks: Sequence[int]) -> int:
        n = 0
        for t in toks:
            d = len(self.stack)
            if int(t) not in self.legal_by_depth.get(d, set()):
                break
            self.stack.append(int(t))
            n += 1
        return n

    def consume_token(self, t: int) -> bool:
        return self.try_consume_tokens([int(t)]) == 1

    def consume_tokens(self, toks: Sequence[int]) -> bool:
        return self.try_consume_tokens(list(toks)) == len(toks)

    def can_rollback(self, n: int) -> bool:
        return int(n) <= len(self.stack)

    def rollback(self, n: int) -> bool:
        n_i = int(n)
        if n_i > len(self.stack):
            return False
        if n_i > 0:
            del self.stack[-n_i:]
        return True

    def compute_ff_tokens(self) -> list[int]:
        return []


def test_fs_idrn_ghost_confidence_and_false_suppression_fixed_cpu() -> None:
    """Reproduce and verify fix for both Ghost Confidence and False Suppression in `SessionSuffixTree.draft_tree`."""
    # 1. Ghost Confidence: 9 illegal hits (900) + 2 split legal hits (200, 205)
    st_ghost = SessionSuffixTree(adaptive_gate=True)
    hist_g: list[int] = []
    for _ in range(9):
        hist_g.extend([10, 11, 12, 13, 900, 901, 902, 903, 500])
    hist_g.extend([10, 11, 12, 13, 200, 201, 202, 203, 501])
    hist_g.extend([10, 11, 12, 13, 205, 206, 207, 208, 502])
    st_ghost.begin_request(hist_g)
    ctx_g = hist_g + [10, 11, 12, 13]
    m_ghost = _MockGrammarMatcher({0: {200, 205}, 1: {201, 206}, 2: {202, 207}, 3: {203, 208}})

    cand_g = st_ghost.draft_tree(ctx_g, budget=5, matcher=m_ghost, vocab_size=1000, linear_only=True)
    assert cand_g.hit_count == 2, f"Expected legal hit_count=2, got {cand_g.hit_count}"
    assert abs(cand_g.confidence - 0.50) < 1e-6, f"Expected legal confidence=0.50, got {cand_g.confidence}"
    # Downstream MoE Dinkelbach selection now picks w_opt=1 (1.20x) instead of wasted w_opt=2 (1.48x)!
    p_hat = 0.5 * 0.50 + 0.5 * cand_g.confidence
    assert select_dinkelbach_draft_len(p_hat, 4, max_w=4, cost_curve=MOE_C_TGT) == 1

    # 2. False Suppression: cross-turn 2-gram with 4 illegal (w=2 each) + 1 unique legal (w=2, 100% legal agreement)
    st_supp = SessionSuffixTree(adaptive_gate=True)
    prev_turn: list[int] = []
    for bad_t in (900, 910, 920, 930):
        for _ in range(2):
            prev_turn.extend([20, 21, bad_t, bad_t + 1, bad_t + 2, 600])
    for _ in range(2):
        prev_turn.extend([20, 21, 300, 301, 302, 303, 601])
    st_supp.begin_request(prev_turn)
    # Start a new turn so all matches are cross-turn (`has_recent == False`) -> relies on `top_share >= 0.60`!
    st_supp.begin_request([700, 701, 20, 21])
    m_supp = _MockGrammarMatcher({0: {300}, 1: {301}, 2: {302}, 3: {303}})
    cand_s = st_supp.draft_tree(
        [700, 701, 20, 21],
        budget=5,
        matcher=m_supp,
        vocab_size=1000,
        linear_only=True,
    )
    assert cand_s.size == 5, f"False Suppression: expected size=5 (K=4), got size={cand_s.size}"
    assert cand_s.tokens == (21, 300, 301, 302, 303)
    assert cand_s.hit_count == 2
    assert cand_s.confidence > 0.0

    # 3. Zero legal hits -> short-circuits cleanly with hit_count=0 and size=1
    m_none = _MockGrammarMatcher({0: {999}})
    cand_0 = st_supp.draft_tree([700, 701, 20, 21], budget=5, matcher=m_none, vocab_size=1000, linear_only=True)
    assert cand_0.size == 1 and cand_0.hit_count == 0


def test_fs_idrn_oov_guard_and_inline_preserve_whitespace_guards_cpu() -> None:
    """Verify `_token_in_bounds` OOV guard on real `LLMatcher` and inline exception-safe `preserve_whitespace_guards`."""
    tok, ltok, base_m, valid_tok, _invalid_tok, _tail = _make_open_json_string_state()
    vsz = tok.vocab_size

    # Seed suffix tree with OOV root candidates (>= vsz and negative) + valid token!
    st_oov = SessionSuffixTree(adaptive_gate=False)
    seed_oov = [
        40, 41, 42, vsz, 43, 44,
        40, 41, 42, vsz + 9, 43, 44,
        40, 41, 42, -5, 43, 44,
        40, 41, 42, valid_tok, valid_tok, valid_tok, 45,
    ]
    st_oov.begin_request(seed_oov)
    cand = st_oov.draft_tree(
        seed_oov + [40, 41, 42],
        budget=4,
        matcher=base_m,
        vocab_size=vsz,
        linear_only=True,
    )
    assert base_m.is_error() is False
    assert str(base_m.stop_reason()) != "InternalError"
    assert cand.size >= 2 and cand.tokens[1] == valid_tok and cand.hit_count == 1

    # Inline preserve_whitespace_guards: 300-step stream WITHOUT external wrapper -> 0 history slot erosion!
    tok_strs = [f"t{i}" for i in range(1000)]
    tok_strs[1] = " "
    tok_strs[2] = '"'

    class _MiniLTok:
        vocab_size = 1000

        def decode_bytes(self, ids: list[int]) -> bytes:
            return b"".join(tok_strs[i].encode("utf-8") for i in ids)

    class _OpenMock(_MockGrammarMatcher):
        def try_consume_tokens(self, toks: Sequence[int]) -> int:
            for t in toks:
                self.stack.append(int(t))
            return len(toks)

        def validate_tokens(self, toks: Sequence[int]) -> bool:
            return True

    prof = WhitespaceProfile(_MiniLTok())
    for lin in (True, False):
        wg = WhitespaceGuard(32, prof)
        wgm = WhitespaceGuardedMatcher(_OpenMock({}, vocab_size=1000), wg)
        st_w = SessionSuffixTree(adaptive_gate=False)
        seed = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19] * 40
        st_w.begin_request(seed)
        ctx = list(seed)
        min_hist_after_260 = 999
        for step in range(300):
            t_cur = seed[step % len(seed)]
            assert wgm.consume_token(t_cur)
            ctx.append(t_cur)
            st_w.draft_tree(ctx, budget=8, matcher=wgm, vocab_size=1000, linear_only=lin)
            if step >= 260:
                min_hist_after_260 = min(min_hist_after_260, len(wg._history))
        assert min_hist_after_260 == wg._HISTORY_LIMIT == 256, f"linear_only={lin}: eroded to {min_hist_after_260}"

    # Exception safety: exception mid-probe inside draft_tree restores WhitespaceGuard live state + _history!
    class _ExplodingMock(_OpenMock):
        def __init__(self) -> None:
            super().__init__({}, vocab_size=1000)
            self.calls = 0

        def try_consume_tokens(self, toks: Sequence[int]) -> int:
            self.calls += 1
            if self.calls == 2:
                raise ZeroDivisionError("synthetic probe boom")
            return super().try_consume_tokens(toks)

    wg_ex = WhitespaceGuard(32, prof)
    wgm_ex = WhitespaceGuardedMatcher(_ExplodingMock(), wg_ex)
    assert wgm_ex.consume_token(1)  # space -> run=1
    pre_state = (wg_ex.in_string, wg_ex.escaped, wg_ex.run)
    pre_hist = list(wg_ex._history)
    st_ex = SessionSuffixTree(adaptive_gate=False)
    seed_ex = [10, 11, 12, 1, 2, 13] * 4
    st_ex.begin_request(seed_ex)
    with pytest.raises(ZeroDivisionError, match="synthetic probe boom"):
        st_ex.draft_tree(seed_ex + [10, 11, 12], budget=4, matcher=wgm_ex, vocab_size=1000, linear_only=True)
    assert (wg_ex.in_string, wg_ex.escaped, wg_ex.run) == pre_state
    assert wg_ex._history == pre_hist
