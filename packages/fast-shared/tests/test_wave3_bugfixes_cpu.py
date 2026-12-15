"""Pure-CPU regression tests for Wave-3 live bugfixes (`fs-fz57`).

Covers:
  - `BUG-GRAM-2`: Non-poisoning rollback across all 12 live `llguidance` rollback sites
    (`grammar.py`, `suffix_drafter.py`, `pld_drafter.py`, `ovis_engine.py`) and all wrapper
    classes (`WhitespaceGuardedMatcher`, `CanonBPEGuardedMatcher`, `SyncMatcher`,
    `_BypassFilteredFFMatcher`), preserving Attack-B2 / Attack-C2 fail-open commits while
    guaranteeing `is_error() == False` and `usable_after_rollback == True` on invalid tokens.
  - `BUG-GRAM-1`: Fail-closed `rollback(k > H_buf)` on `WhitespaceGuard` /
    `WhitespaceGuardedMatcher`, `CanonBPEGuard` / `CanonBPEGuardedMatcher` (pre- & post-eviction),
    and `SyncMatcher` (plus nested stacks) returning `False` with all state untouched.
  - `BUG-RMS-1`: `normalize_gdn_qk(..., bf16_exact=True)` FP16 dtype guard preventing
    `mx.square` overflow -> `rsqrt(+inf) == 0.0` silent zero-wipe while keeping `mx.bfloat16`
    bit-for-bit exact.
"""

from __future__ import annotations

from collections.abc import Sequence
import ctypes
import json
from typing import Any

import llguidance
import mlx.core as mx
import numpy as np
import pytest
from tokenizers import AddedToken, Tokenizer, decoders, pre_tokenizers
from tokenizers.models import BPE

from fast_shared.gdn_kernels import normalize_gdn_qk
from fast_shared.grammar import (
    CanonBPEGuard,
    CanonBPEGuardedMatcher,
    GrammarHelper,
    SyncMatcher,
    WhitespaceGuard,
    WhitespaceGuardedMatcher,
    WhitespaceProfile,
    ZeroCloneGaaDSpeculativeVerifier,
    consume_tokens_non_poisoning,
    get_canon_bpe_profile,
    get_whitespace_profile,
    take_ff_prefix,
)
from fast_shared.pld_drafter import _splice_ff_drafts_zero_clone
from fast_shared.suffix_drafter import verify_constrained_mtp_round


@pytest.fixture
def _cpu_mlx_device() -> Any:
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    mx.random.seed(20261214)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(prev)


class _SelfContainedByteTokenizer:
    """Self-contained real byte-level BPE tokenizer compatible with `llguidance.LLTokenizer`."""

    def __init__(self) -> None:
        base_pieces = ["<pad>", "<eos>", "<bos>"] + sorted(pre_tokenizers.ByteLevel.alphabet())
        vocab: dict[str, int] = {piece: idx for idx, piece in enumerate(base_pieces)}
        merges: list[tuple[str, str]] = [
            ("{", '"'),
            ('"', ":"),
            ('":', "Ġ"),
            ("y", "e"),
            ("ye", "s"),
            ("n", "o"),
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

    def decode(self, ids: Sequence[int]) -> str:
        return str(self._ltok.decode_str(list(ids)))


def _mask_u32(matcher: Any, vocab_size: int) -> np.ndarray:
    n_words = (int(vocab_size) + 31) // 32
    buf = np.zeros(n_words, dtype=np.uint32)
    matcher.unsafe_compute_mask_ptr(int(buf.ctypes.data), int(buf.nbytes))
    return buf


def _unwrap_llmatcher(matcher: Any) -> Any:
    cur = matcher
    while True:
        if hasattr(cur, "kind_m") and cur.kind_m is not None:
            cur = cur.kind_m
        elif hasattr(cur, "_inner") and cur._inner is not None:
            cur = cur._inner
        else:
            return cur


class _CountingMockMatcher:
    """Minimal deterministic matcher recording every consumed token & rollback."""

    def __init__(self, valid_tokens: set[int] | None = None) -> None:
        self.consumed: list[int] = []
        self.valid_tokens = set(valid_tokens or set(range(1, 32)))
        self.rollback_calls = 0

    def try_consume_tokens(self, tokens: Sequence[int]) -> int:
        n = 0
        for t in tokens:
            if int(t) not in self.valid_tokens:
                break
            self.consumed.append(int(t))
            n += 1
        return n

    def consume_token(self, tok_id: int) -> bool:
        return self.try_consume_tokens([int(tok_id)]) == 1

    def consume_tokens(self, tokens: Sequence[int]) -> bool:
        toks = [int(t) for t in tokens]
        n = self.try_consume_tokens(toks)
        if n != len(toks):
            if n > 0:
                self.rollback(n)
            return False
        return True

    def rollback(self, count: int) -> bool:
        n = int(count)
        self.rollback_calls += 1
        if n <= 0:
            return True
        if n > len(self.consumed):
            return False
        del self.consumed[-n:]
        return True

    def compute_ff_tokens(self) -> list[int]:
        return []

    def validate_tokens(self, tokens: Sequence[int]) -> bool:
        return all(int(t) in self.valid_tokens for t in tokens)

    def unsafe_compute_mask_ptr(self, ptr: int, nbytes: int) -> None:
        n_words = int(nbytes) // 4
        if n_words > 0:
            arr = (ctypes.c_uint32 * n_words).from_address(int(ptr))
            for i in range(n_words):
                arr[i] = 0xFFFFFFFF

    def is_stopped(self) -> bool:
        return False

    def is_accepting(self) -> bool:
        return len(self.consumed) > 0


class _MiniLTok:
    """Pure-Python tokenizer stub for `WhitespaceProfile` / `CanonBPEProfile` rollback tests."""

    def __init__(self, token_bytes_map: dict[int, bytes]) -> None:
        self._map = dict(token_bytes_map)
        self.vocab_size = max(self._map) + 1
        self.eos_token = 0

    def decode_bytes(self, ids: list[int]) -> bytes:
        return b"".join(self._map.get(int(i), b"") for i in ids)

    def tokenize_bytes(self, data: bytes) -> list[int]:
        out: list[int] = []
        rev = sorted(((b, tid) for tid, b in self._map.items() if b), key=lambda kv: -len(kv[0]))
        i = 0
        while i < len(data):
            matched = False
            for b, tid in rev:
                if data.startswith(b, i):
                    out.append(tid)
                    i += len(b)
                    matched = True
                    break
            if not matched:
                i += 1
        return out


# =============================================================================
# 1. BUG-GRAM-2: Live `llguidance` Sticky-Error Rollback Poisoning (12 Sites)
# =============================================================================


def _make_open_string_matcher_and_tokens() -> tuple[
    _SelfContainedByteTokenizer,
    llguidance.LLTokenizer,
    Any,
    int,
    int,
    list[int],
]:
    tok = _SelfContainedByteTokenizer()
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
    # Inside a JSON string, `'a'` is valid (and emits NO FF afterwards), while raw `\n` is invalid!
    valid_tok = tok.encode("a")[0]
    invalid_tok = tok.encode("\n")[0]
    assert m.validate_tokens([valid_tok]) == 1
    assert m.validate_tokens([invalid_tok]) == 0
    assert m.compute_ff_tokens() == []
    complete_tail = tok.encode('a"}')
    return tok, ltok, m, valid_tok, invalid_tok, complete_tail


def test_bug_gram_2_verify_plan_in_place_invalid_target_and_bonus_no_poison_cpu() -> None:
    """Live Probe-4 repro: `verify_plan_in_place` never poisons `llguidance` on invalid target/bonus/OOV tokens."""
    tok, ltok, base_m, valid_tok, invalid_tok, complete_tail = _make_open_string_matcher_and_tokens()
    ws_prof = get_whitespace_profile(ltok)
    canon_prof = get_canon_bpe_profile(ltok, include_other_valid=False)
    verifier = ZeroCloneGaaDSpeculativeVerifier(
        stop_token_ids=frozenset({tok.eos_token_id}),
        vocab_size=tok.vocab_size,
    )

    # Positive control: confirm raw `LLMatcher.consume_token(invalid_tok)` DOES poison llguidance!
    m_poison = base_m.deep_copy()
    assert m_poison.consume_token(invalid_tok) is False
    assert m_poison.is_error() is True
    assert str(m_poison.stop_reason()) == "InternalError"

    # Build raw + every wrapper class to prove NONE poison their underlying LLMatcher!
    def _build_variants() -> list[tuple[str, Any]]:
        return [
            ("raw", base_m.deep_copy()),
            ("ws", WhitespaceGuardedMatcher(base_m.deep_copy(), WhitespaceGuard(limit=8, profile=ws_prof))),
            (
                "canon",
                CanonBPEGuardedMatcher(
                    base_m.deep_copy(),
                    CanonBPEGuard(canon_prof, eos_token_id=tok.eos_token_id),
                    enforce_dynamic=True,
                ),
            ),
            ("sync", SyncMatcher(base_m.deep_copy(), base_m.deep_copy())),
        ]

    # Case A: Invalid token at target slot j=1 (after valid token at j=0) -> grammar.py:3641
    for name, m_var in _build_variants():
        mask_before = _mask_u32(m_var, tok.vocab_size)
        raw_ll = _unwrap_llmatcher(m_var)
        with pytest.raises(RuntimeError, match="pick_token_fn returned grammar-invalid token"):
            verifier.verify_plan_in_place(
                m_var,
                pending_tokens=[0],
                draft_plan=[(valid_tok, False), (invalid_tok, False)],
                pick_token_fn=lambda j, _m, _h: valid_tok if j == 0 else invalid_tok,
                emitted_history=[],
                max_new_tokens=10,
            )
        assert raw_ll.is_error() is False, f"{name}: LLMatcher poisoned on invalid target token"
        assert str(raw_ll.stop_reason()) != "InternalError", f"{name}: InternalError stop_reason"
        assert np.array_equal(_mask_u32(m_var, tok.vocab_size), mask_before), f"{name}: mask drifted"
        assert int(m_var.try_consume_tokens([valid_tok])) == 1, f"{name}: matcher unusable after rollback"
        assert m_var.rollback(1) is True
        # Full valid completion still succeeds cleanly!
        assert consume_tokens_non_poisoning(m_var, complete_tail) is True
        assert m_var.is_accepting() is True

    # Case B: Invalid / negative / OOV token at bonus slot (after valid draft accepted at j=0) -> grammar.py:3690
    for bad_bonus in (invalid_tok, -1, tok.vocab_size + 5):
        m_b = base_m.deep_copy()
        mask_b = _mask_u32(m_b, tok.vocab_size)
        with pytest.raises(RuntimeError, match="bonus pick_token_fn returned grammar-invalid token"):
            verifier.verify_plan_in_place(
                m_b,
                pending_tokens=[0],
                draft_plan=[(valid_tok, False)],
                pick_token_fn=lambda j, _m, _h, bb=bad_bonus: valid_tok if j == 0 else bb,
                emitted_history=[],
                max_new_tokens=10,
            )
        assert m_b.is_error() is False
        assert str(m_b.stop_reason()) != "InternalError"
        assert np.array_equal(_mask_u32(m_b, tok.vocab_size), mask_b)
        assert int(m_b.try_consume_tokens([valid_tok])) == 1


def test_bug_gram_2_all_sibling_rollback_sites_and_fail_open_preserved_cpu() -> None:
    """Verify `pld_drafter`, `suffix_drafter`, `ovis_engine`, and FF rollback sites never poison `llguidance`."""
    from fast_ocr.ovis_engine import (
        _BypassFilteredFFMatcher,
        _trim_json_drafts_for_verify_b1,
        _trim_stopping_suffix_from_gaad_plan,
        _verify_ovis_json_gaad_round,
    )

    tok, ltok, base_m, valid_tok, invalid_tok, _ = _make_open_string_matcher_and_tokens()
    ws_prof = get_whitespace_profile(ltok)
    stop_ids = frozenset({tok.eos_token_id})
    verifier = ZeroCloneGaaDSpeculativeVerifier(stop_token_ids=stop_ids, vocab_size=tok.vocab_size)

    # 1. Partial multi-token `[valid_tok, invalid_tok]` atomic non-poisoning rollback
    for m_part in (
        base_m.deep_copy(),
        WhitespaceGuardedMatcher(base_m.deep_copy(), WhitespaceGuard(limit=4, profile=ws_prof)),
        _BypassFilteredFFMatcher(
            base_m.deep_copy(),
            stop_ids=stop_ids,
            vocab_size=tok.vocab_size,
            old_to_new=np.arange(tok.vocab_size, dtype=np.int32),
        ),
    ):
        mask0 = _mask_u32(m_part, tok.vocab_size)
        raw_ll = _unwrap_llmatcher(m_part)
        assert consume_tokens_non_poisoning(m_part, [valid_tok, invalid_tok]) is False
        assert raw_ll.is_error() is False
        assert np.array_equal(_mask_u32(m_part, tok.vocab_size), mask0)
        assert int(m_part.try_consume_tokens([valid_tok])) == 1

    # Helper proxy injecting a poisoned/invalid FF list while forwarding consume/try_consume/rollback to real LLMatcher
    class _BogusFFProxy:
        def __init__(self, inner: Any, bogus_ff: list[int], *, allow_validate: bool = False) -> None:
            self._inner = inner
            self._bogus_ff = list(bogus_ff)
            self._allow_validate = allow_validate

        def compute_ff_tokens(self) -> list[int]:
            return list(self._bogus_ff)

        def validate_tokens(self, tokens: Sequence[int]) -> Any:
            return True if self._allow_validate else self._inner.validate_tokens(tokens)

        def try_consume_tokens(self, tokens: Sequence[int]) -> int:
            return int(self._inner.try_consume_tokens(tokens))

        def consume_token(self, tok_id: int) -> bool:
            return bool(self._inner.consume_token(tok_id))

        def consume_tokens(self, tokens: Sequence[int]) -> bool:
            return bool(self._inner.consume_tokens(tokens))

        def rollback(self, count: int) -> Any:
            return self._inner.rollback(count)

        def is_stopped(self) -> bool:
            return bool(self._inner.is_stopped())

        def is_accepting(self) -> bool:
            return bool(self._inner.is_accepting())

        def unsafe_compute_mask_ptr(self, ptr: int, nbytes: int) -> None:
            self._inner.unsafe_compute_mask_ptr(ptr, nbytes)

    # 2. `grammar.py:3495` (`build_gaad_draft_plan` FF site)
    m_3495 = base_m.deep_copy()
    mask_3495 = _mask_u32(m_3495, tok.vocab_size)
    plan_3495 = verifier.build_gaad_draft_plan(
        _BogusFFProxy(m_3495, [valid_tok, invalid_tok]),
        sim_ctx=[0],
        propose_fn=lambda _c, _r: [],
        max_model_tokens=2,
        max_total_tokens=4,
    )
    assert plan_3495 == []
    assert m_3495.is_error() is False
    assert np.array_equal(_mask_u32(m_3495, tok.vocab_size), mask_3495)

    # 3. `grammar.py:3592` (`verify_plan_in_place` `_commit_ff_tokens` FF site)
    m_3592 = base_m.deep_copy()
    mask_3592 = _mask_u32(m_3592, tok.vocab_size)
    with pytest.raises(RuntimeError, match="Deterministic FF consume failed"):
        verifier.verify_plan_in_place(
            _BogusFFProxy(m_3592, [valid_tok, invalid_tok]),
            pending_tokens=[0],
            draft_plan=[(valid_tok, True), (invalid_tok, True)],
            pick_token_fn=lambda _j, _m, _h: valid_tok,
            emitted_history=[],
            max_new_tokens=6,
        )
    assert m_3592.is_error() is False
    assert np.array_equal(_mask_u32(m_3592, tok.vocab_size), mask_3592)

    # 4. `pld_drafter.py:262` (`_splice_ff_drafts_zero_clone` FF site)
    m_262 = base_m.deep_copy()
    mask_262 = _mask_u32(m_262, tok.vocab_size)
    safe_262 = _splice_ff_drafts_zero_clone(
        [valid_tok],
        _BogusFFProxy(m_262, [valid_tok, invalid_tok]),
        stop_ids,
        json_gram=None,
        vocab_size=tok.vocab_size,
        new_to_old=None,
        old_to_new=None,
        limit=4,
        total_cap=8,
    )
    assert safe_262 == []
    assert m_262.is_error() is False
    assert np.array_equal(_mask_u32(m_262, tok.vocab_size), mask_262)

    # 5. `suffix_drafter.py:1870, 1907, 1956` (`verify_constrained_mtp_round`)
    # 5a. Site 1956 (picked token fails consume after validate_tokens passed via proxy)
    m_1956 = base_m.deep_copy()
    mask_1956 = _mask_u32(m_1956, tok.vocab_size)
    with pytest.raises(RuntimeError, match="choose_row_fn returned unconsumable token"):
        verify_constrained_mtp_round(
            _BogusFFProxy(m_1956, [], allow_validate=True),
            pending_tokens=[0],
            draft_path=[valid_tok],
            choose_row_fn=lambda row, _buf: valid_tok if row == 0 else invalid_tok,
            output_prefix=[],
            remaining=6,
            stop_ids=stop_ids,
            stop_reason_fn=lambda _t: "stop",
            ff_splice=False,
        )
    assert m_1956.is_error() is False
    assert np.array_equal(_mask_u32(m_1956, tok.vocab_size), mask_1956)
    assert int(m_1956.try_consume_tokens([valid_tok])) == 1

    # 5b. Site 1907 (in-loop FF bypass) & Site 1870 (`_splice_ff_tail`)
    for draft_p in ([invalid_tok], []):
        m_ff = base_m.deep_copy()
        mask_ff = _mask_u32(m_ff, tok.vocab_size)
        with pytest.raises(RuntimeError, match="Deterministic FF consume_token failed"):
            verify_constrained_mtp_round(
                _BogusFFProxy(m_ff, [invalid_tok], allow_validate=True),
                pending_tokens=[0],
                draft_path=draft_p,
                choose_row_fn=lambda _row, _buf: valid_tok,
                output_prefix=[],
                remaining=6,
                stop_ids=stop_ids,
                stop_reason_fn=lambda _t: "stop",
                ff_splice=True,
            )
        assert m_ff.is_error() is False
        assert np.array_equal(_mask_u32(m_ff, tok.vocab_size), mask_ff)

    # 6. `ovis_engine.py:1100` (`_trim_json_drafts_for_verify_b1`) & `:1214` (`_trim_stopping_suffix_from_gaad_plan`)
    m_1100 = base_m.deep_copy()
    mask_1100 = _mask_u32(m_1100, tok.vocab_size)
    trimmed = _trim_json_drafts_for_verify_b1(
        _BogusFFProxy(m_1100, [valid_tok, invalid_tok]),
        None,
        [valid_tok, invalid_tok],
        stop_ids=stop_ids,
    )
    assert trimmed == []
    assert m_1100.is_error() is False
    assert np.array_equal(_mask_u32(m_1100, tok.vocab_size), mask_1100)

    m_1214 = base_m.deep_copy()
    mask_1214 = _mask_u32(m_1214, tok.vocab_size)
    out_1214 = _trim_stopping_suffix_from_gaad_plan(m_1214, [(valid_tok, True), (invalid_tok, True)])
    assert out_1214 == [(valid_tok, True)]
    assert m_1214.is_error() is False
    assert np.array_equal(_mask_u32(m_1214, tok.vocab_size), mask_1214)

    # 7. `ovis_engine.py:1370, 1393` (`_verify_ovis_json_gaad_round`, `ff_splice=False`)
    m_1370 = base_m.deep_copy()
    mask_1370 = _mask_u32(m_1370, tok.vocab_size)
    with pytest.raises(RuntimeError, match="pick_token_fn returned grammar-invalid token"):
        _verify_ovis_json_gaad_round(
            verifier,
            m_1370,
            pending_tokens=[0],
            draft_plan=[(valid_tok, False), (invalid_tok, False)],
            pick_token_fn=lambda j, _m, _h: valid_tok if j == 0 else invalid_tok,
            emitted_history=[],
            max_new_tokens=10,
            ff_splice=False,
        )
    assert m_1370.is_error() is False
    assert str(m_1370.stop_reason()) != "InternalError"
    assert np.array_equal(_mask_u32(m_1370, tok.vocab_size), mask_1370)
    assert int(m_1370.try_consume_tokens([valid_tok])) == 1

    # Bonus slot (`ovis_engine.py:1393`)
    m_1393 = base_m.deep_copy()
    mask_1393 = _mask_u32(m_1393, tok.vocab_size)
    with pytest.raises(RuntimeError, match="bonus pick_token_fn returned grammar-invalid token"):
        _verify_ovis_json_gaad_round(
            verifier,
            m_1393,
            pending_tokens=[0],
            draft_plan=[(valid_tok, False)],
            pick_token_fn=lambda j, _m, _h: valid_tok if j == 0 else invalid_tok,
            emitted_history=[],
            max_new_tokens=10,
            ff_splice=False,
        )
    assert m_1393.is_error() is False
    assert np.array_equal(_mask_u32(m_1393, tok.vocab_size), mask_1393)
    assert int(m_1393.try_consume_tokens([valid_tok])) == 1

    # 8. Attack B2 preserved: forced Lark FF `'   '` exceeding `WhitespaceGuard(limit=2)` commits cleanly!
    lark_ws3 = llguidance.LarkCompiler().compile('start: "{" "   " /[a-z]+/ "}"')
    m_b2 = WhitespaceGuardedMatcher(llguidance.LLMatcher(ltok, lark_ws3), WhitespaceGuard(limit=2, profile=ws_prof))
    ff_b2 = take_ff_prefix(m_b2, stop_ids)
    assert ff_b2
    assert consume_tokens_non_poisoning(m_b2, ff_b2, allow_guard_fail_open=True) is True
    assert _unwrap_llmatcher(m_b2).is_error() is False
    assert m_b2.rollback(len(ff_b2)) is True


def test_bug_gram_2_round2_oov_exception_rollback_and_proxy_fail_open_cpu() -> None:
    """Round-2 regressions: OOV non-poisoning across all wrappers/callers, fail-open exception rollback, proxy `allow_guard_fail_open=False`, and `SyncMatcher` partial `std_m` rollback desync."""
    from fast_ocr.ovis_engine import _BypassFilteredFFMatcher

    tok, ltok, base_m, valid_tok, _invalid_tok, _ = _make_open_string_matcher_and_tokens()
    ws_prof = get_whitespace_profile(ltok)
    canon_prof = get_canon_bpe_profile(ltok, include_other_valid=False)
    stop_ids = frozenset({tok.eos_token_id})
    oov_tok = tok.vocab_size + 42

    # Positive control: live raw LLMatcher.try_consume_tokens([oov]) DOES poison llguidance!
    m_oov_poison = base_m.deep_copy()
    assert int(m_oov_poison.try_consume_tokens([oov_tok])) == 0
    assert m_oov_poison.is_error() is True

    # 1. Blocking #1: OOV tokens on `consume_tokens_non_poisoning` + direct `validate_tokens`/`try_consume_tokens`
    #    across WhitespaceGuardedMatcher, CanonBPEGuardedMatcher (dynamic & static), SyncMatcher, _BypassFilteredFFMatcher
    guarded_variants: list[tuple[str, Any]] = [
        ("ws", WhitespaceGuardedMatcher(base_m.deep_copy(), WhitespaceGuard(limit=8, profile=ws_prof))),
        (
            "canon_dyn",
            CanonBPEGuardedMatcher(
                base_m.deep_copy(),
                CanonBPEGuard(canon_prof, eos_token_id=tok.eos_token_id),
                enforce_dynamic=True,
            ),
        ),
        (
            "sync_ws",
            SyncMatcher(
                WhitespaceGuardedMatcher(base_m.deep_copy(), WhitespaceGuard(limit=8, profile=ws_prof)),
                base_m.deep_copy(),
            ),
        ),
        (
            "bypass",
            _BypassFilteredFFMatcher(
                base_m.deep_copy(),
                stop_ids=stop_ids,
                vocab_size=tok.vocab_size,
                old_to_new=np.arange(tok.vocab_size, dtype=np.int32),
            ),
        ),
    ]
    for name, m_var in guarded_variants:
        mask0 = _mask_u32(m_var, tok.vocab_size)
        raw_ll = _unwrap_llmatcher(m_var)
        # Single OOV and `[valid, oov]` via `consume_tokens_non_poisoning` (with vocab_size=None!)
        assert consume_tokens_non_poisoning(m_var, [oov_tok]) is False, f"{name}: single OOV should fail"
        assert consume_tokens_non_poisoning(m_var, [valid_tok, oov_tok]) is False, f"{name}: [valid, OOV] should fail"
        assert raw_ll.is_error() is False, f"{name}: OOV poisoned LLMatcher via consume_tokens_non_poisoning"
        assert np.array_equal(_mask_u32(m_var, tok.vocab_size), mask0), f"{name}: mask drifted after OOV"
        # Direct `validate_tokens` & `try_consume_tokens` with OOV (and `[valid, oov]`)
        assert bool(m_var.validate_tokens([oov_tok])) is False
        assert bool(m_var.validate_tokens([valid_tok, oov_tok])) is False
        assert int(m_var.try_consume_tokens([oov_tok])) == 0
        assert int(m_var.try_consume_tokens([valid_tok, oov_tok])) == 1
        assert m_var.rollback(1) is True
        assert raw_ll.is_error() is False, f"{name}: direct validate/try_consume poisoned LLMatcher on OOV"
        assert np.array_equal(_mask_u32(m_var, tok.vocab_size), mask0)
        assert int(m_var.try_consume_tokens([valid_tok])) == 1
        assert m_var.rollback(1) is True

    # Raw LLMatcher with explicit `vocab_size` on `consume_tokens_non_poisoning`
    m_raw_oov = base_m.deep_copy()
    assert consume_tokens_non_poisoning(m_raw_oov, [valid_tok, oov_tok], vocab_size=tok.vocab_size) is False
    assert m_raw_oov.is_error() is False
    assert int(m_raw_oov.try_consume_tokens([valid_tok])) == 1

    # 2. Blocking #1: `ZeroCloneGaaDSpeculativeVerifier(vocab_size=None)` on guarded matchers AND `json_gram` inference
    verifier_no_vsz = ZeroCloneGaaDSpeculativeVerifier(stop_token_ids=stop_ids, vocab_size=None)
    m_ws_v = WhitespaceGuardedMatcher(base_m.deep_copy(), WhitespaceGuard(limit=8, profile=ws_prof))
    mask_wsv = _mask_u32(m_ws_v, tok.vocab_size)
    with pytest.raises(RuntimeError, match="pick_token_fn returned grammar-invalid token"):
        verifier_no_vsz.verify_plan_in_place(
            m_ws_v,
            pending_tokens=[0],
            draft_plan=[(valid_tok, False), (oov_tok, False)],
            pick_token_fn=lambda j, _m, _h: valid_tok if j == 0 else oov_tok,
            emitted_history=[],
            max_new_tokens=10,
        )
    assert _unwrap_llmatcher(m_ws_v).is_error() is False
    assert np.array_equal(_mask_u32(m_ws_v, tok.vocab_size), mask_wsv)
    assert int(m_ws_v.try_consume_tokens([valid_tok])) == 1

    # Infer `vocab_size` from `json_gram.ltok.vocab_size` when `vocab_size=None` on a raw LLMatcher!
    gh_infer = GrammarHelper(
        tok,
        {"type": "object", "properties": {"v": {"type": "string"}}, "required": ["v"], "additionalProperties": False},
        whitespace_flexible=False,
    )
    verifier_inferred = ZeroCloneGaaDSpeculativeVerifier(stop_token_ids=stop_ids, vocab_size=None, json_gram=gh_infer)
    assert verifier_inferred.vocab_size == tok.vocab_size
    m_raw_inf = base_m.deep_copy()
    with pytest.raises(RuntimeError, match="pick_token_fn returned grammar-invalid token"):
        verifier_inferred.verify_plan_in_place(
            m_raw_inf,
            pending_tokens=[0],
            draft_plan=[(valid_tok, False), (oov_tok, False)],
            pick_token_fn=lambda j, _m, _h: valid_tok if j == 0 else oov_tok,
            emitted_history=[],
            max_new_tokens=10,
        )
    assert m_raw_inf.is_error() is False
    assert int(m_raw_inf.try_consume_tokens([valid_tok])) == 1

    # 3. Blocking #1: `verify_constrained_mtp_round` with OOV `picked` (via guarded matcher AND explicit `vocab_size`)
    for m_mtp, kw_vsz in (
        (WhitespaceGuardedMatcher(base_m.deep_copy(), WhitespaceGuard(limit=8, profile=ws_prof)), None),
        (base_m.deep_copy(), tok.vocab_size),
    ):
        raw_mtp = _unwrap_llmatcher(m_mtp)
        res_oov = verify_constrained_mtp_round(
            m_mtp,
            pending_tokens=[0],
            draft_path=[valid_tok],
            choose_row_fn=lambda row, _buf: valid_tok if row == 0 else oov_tok,
            output_prefix=[],
            remaining=6,
            stop_ids=stop_ids,
            stop_reason_fn=lambda _t: "stop",
            ff_splice=False,
            vocab_size=kw_vsz,
        )
        assert res_oov["done"] is True and res_oov["reason"] == "no_valid_token"
        assert raw_mtp.is_error() is False
        assert int(m_mtp.try_consume_tokens([valid_tok])) == 1

    # 4. Blocking #2: Exception mid-fail-open loop inside `consume_tokens_non_poisoning` rolls back partial `pos`!
    lark_ws3 = llguidance.LarkCompiler().compile('start: "{" "   " /[a-z]+/ "}"')
    m_b2_inner = WhitespaceGuardedMatcher(llguidance.LLMatcher(ltok, lark_ws3), WhitespaceGuard(limit=2, profile=ws_prof))
    ff_b2_toks = take_ff_prefix(m_b2_inner, stop_ids)
    assert len(ff_b2_toks) >= 2

    class _ExplodingFailOpenWrapper:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def try_consume_tokens(self, tokens: Sequence[int]) -> int:
            return int(self._inner.try_consume_tokens(tokens))

        def consume_token(self, _tok_id: int) -> bool:
            raise RuntimeError("mid_fail_open_boom")

        def rollback(self, count: int) -> bool:
            return bool(self._inner.rollback(count))

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

    mask_exc0 = _mask_u32(m_b2_inner, tok.vocab_size)
    with pytest.raises(RuntimeError, match="mid_fail_open_boom"):
        consume_tokens_non_poisoning(_ExplodingFailOpenWrapper(m_b2_inner), ff_b2_toks, allow_guard_fail_open=True)
    # Leading `'{'` consumed before `'   '` raised MUST be rolled back cleanly!
    assert _unwrap_llmatcher(m_b2_inner).is_error() is False
    assert np.array_equal(_mask_u32(m_b2_inner, tok.vocab_size), mask_exc0)
    assert m_b2_inner.whitespace_guard.run == 0
    assert len(m_b2_inner.whitespace_guard._history) == 0

    # 5. Minor #3: Consume-only proxy wrapping guarded matcher honors `allow_guard_fail_open=False`!
    class _ConsumeOnlyProxy:
        def __init__(self, inner: Any) -> None:
            self._inner = inner
            self.consume_calls = 0

        def consume_token(self, tid: int) -> bool:
            self.consume_calls += 1
            return bool(self._inner.consume_token(tid))

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

    m_b2_proxy_base = WhitespaceGuardedMatcher(
        llguidance.LLMatcher(ltok, lark_ws3), WhitespaceGuard(limit=2, profile=ws_prof)
    )
    proxy_no_fo = _ConsumeOnlyProxy(m_b2_proxy_base)
    mask_p0 = _mask_u32(m_b2_proxy_base, tok.vocab_size)
    assert consume_tokens_non_poisoning(proxy_no_fo, ff_b2_toks, allow_guard_fail_open=False) is False
    assert _unwrap_llmatcher(m_b2_proxy_base).is_error() is False
    assert np.array_equal(_mask_u32(m_b2_proxy_base, tok.vocab_size), mask_p0)
    # With `allow_guard_fail_open=True`, the same proxy commits the forced Lark FF cleanly!
    assert consume_tokens_non_poisoning(proxy_no_fo, ff_b2_toks, allow_guard_fail_open=True) is True
    assert proxy_no_fo.consume_calls >= len(ff_b2_toks)
    assert m_b2_proxy_base.rollback(len(ff_b2_toks)) is True

    # 6. Minor #1: `SyncMatcher.rollback` when `std_m.rollback` unexpectedly returns `False` after `kind_m` rolled back
    class _FailOnRollbackStd(_CountingMockMatcher):
        def rollback(self, count: int) -> bool:
            self.rollback_calls += 1
            return False

    km = _CountingMockMatcher(valid_tokens={1, 2, 3})
    sm_std_fail = _FailOnRollbackStd(valid_tokens={1, 2, 3})
    sm_partial = SyncMatcher(km, sm_std_fail)
    assert sm_partial.consume_tokens([1, 2]) is True
    assert sm_partial._synced is True
    assert sm_partial.rollback(1) is False
    assert km.consumed == [1]
    assert len(sm_partial._sync_history) == 1
    assert sm_partial._synced is False  # marked desynced instead of stale `_synced=True`!


# =============================================================================
# 2. BUG-GRAM-1: Fail-Closed `rollback(k > H_buf)` Preserving All State
# =============================================================================


def test_bug_gram_1_whitespace_guard_and_matcher_rollback_fail_closed_cpu() -> None:
    """`WhitespaceGuard` & `WhitespaceGuardedMatcher.rollback(k > H_buf)` return `False` without mutating state."""
    ltok = _MiniLTok({0: b"", 1: b"{", 2: b'"', 3: b" ", 4: b"a", 5: b":", 6: b"1", 7: b"}"})
    wprof = WhitespaceProfile(ltok)
    wguard = WhitespaceGuard(limit=4, profile=wprof)
    inner = _CountingMockMatcher(valid_tokens={1, 2, 3, 4, 5, 6, 7})
    wrapped = WhitespaceGuardedMatcher(inner, wguard)

    assert wrapped.consume_token(2) is True  # opens JSON string -> in_string = True
    for _ in range(260):
        assert wrapped.consume_token(4) is True  # overflows _HISTORY_LIMIT = 256
    assert wguard.in_string is True
    assert len(wguard._history) == 256
    assert len(inner.consumed) == 261

    # Rollback k=257 > H_buf=256 MUST fail closed (`False`) and leave BOTH guard and inner untouched!
    rb_calls_before = inner.rollback_calls
    assert wrapped.rollback(257) is False
    assert wguard.in_string is True
    assert len(wguard._history) == 256
    assert len(inner.consumed) == 261
    assert inner.rollback_calls == rb_calls_before  # inner was NEVER mutated!

    # Direct guard.rollback(257) also fails closed without resetting in_string!
    assert wguard.rollback(257) is False
    assert wguard.in_string is True
    assert len(wguard._history) == 256

    # Exact boundary k=256 succeeds and preserves open quote at token 0 (`in_string == True`).
    assert wrapped.rollback(256) is True
    assert wguard.in_string is True
    assert len(wguard._history) == 0
    assert len(inner.consumed) == 5

    # Now history is empty -> rollback(1) fails closed without touching inner or guard!
    assert wrapped.rollback(1) is False
    assert wguard.in_string is True
    assert len(inner.consumed) == 5


def test_bug_gram_1_canon_bpe_guard_and_matcher_rollback_fail_closed_cpu() -> None:
    """`CanonBPEGuard` & `CanonBPEGuardedMatcher.rollback` fail closed on both `n > len` and post-eviction `k > H_buf`."""
    tok = _SelfContainedByteTokenizer()
    ltok = tok.llguidance_tokenizer()
    canon_prof = get_canon_bpe_profile(ltok, include_other_valid=False)
    t_a = tok.encode("a")[0]
    t_b = tok.encode("b")[0]

    # Pre-eviction: rolling back more than accepted returns False with _tokens and inner untouched!
    g_pre = CanonBPEGuard(canon_prof, max_window_tokens=12, eos_token_id=tok.eos_token_id)
    inner_pre = _CountingMockMatcher(valid_tokens={t_a, t_b})
    m_pre = CanonBPEGuardedMatcher(inner_pre, g_pre, enforce_dynamic=True)
    assert m_pre.consume_tokens([t_a, t_b, t_a]) is True
    snap_toks = list(g_pre._tokens)
    rb_pre = inner_pre.rollback_calls
    assert m_pre.rollback(4) is False
    assert g_pre._tokens == snap_toks
    assert inner_pre.consumed == [t_a, t_b, t_a]
    assert inner_pre.rollback_calls == rb_pre
    assert g_pre.rollback(4) is False
    assert g_pre._tokens == snap_toks

    # Post-eviction: consume 275 tokens past _buf_limit (256 + 12 = 268)
    g_ev = CanonBPEGuard(canon_prof, max_window_tokens=12, eos_token_id=tok.eos_token_id)
    inner_ev = _CountingMockMatcher(valid_tokens={t_a, t_b})
    m_ev = CanonBPEGuardedMatcher(inner_ev, g_ev, enforce_dynamic=True)
    seq = [t_a if (i % 2 == 0) else t_b for i in range(275)]
    assert m_ev.consume_tokens(seq) is True
    assert len(g_ev._tokens) == 268
    snap_ev = list(g_ev._tokens)
    rb_ev = inner_ev.rollback_calls

    # Both k=257 (> H_buf=256 after eviction) and k=269 (> _buf_limit=268) MUST fail closed!
    for bad_k in (257, 269):
        assert m_ev.rollback(bad_k) is False
        assert g_ev._tokens == snap_ev
        assert len(inner_ev.consumed) == 275
        assert inner_ev.rollback_calls == rb_ev

    # Exact H_buf boundary k=256 succeeds and retains full max_window_tokens=12 lookbehind!
    assert m_ev.rollback(256) is True
    assert len(g_ev._tokens) == 12
    assert g_ev._tokens == snap_ev[:12]
    assert len(inner_ev.consumed) == 19
    # Any further rollback after eviction would erode lookbehind below 12 -> fails closed!
    assert m_ev.rollback(1) is False
    assert len(g_ev._tokens) == 12
    assert len(inner_ev.consumed) == 19


def test_bug_gram_1_sync_matcher_rollback_fail_closed_and_nested_atomicity_cpu() -> None:
    """`SyncMatcher.rollback(n > len(_sync_history))` returns `False` without mutating `_synced` or sub-matchers."""
    kind_m = _CountingMockMatcher(valid_tokens={1, 2, 3, 4})
    std_m = _CountingMockMatcher(valid_tokens={1, 2})  # rejects 3 -> desync!
    sm = SyncMatcher(kind_m, std_m)

    assert sm.consume_tokens([1, 2, 3]) is True
    assert sm._synced is False
    assert len(sm._sync_history) == 3
    assert kind_m.consumed == [1, 2, 3]
    assert std_m.consumed == [1, 2]

    # n=4 > len(_sync_history)=3 MUST fail closed (`False`), keeping `_synced == False` and sub-matchers untouched!
    k_rb0, s_rb0 = kind_m.rollback_calls, std_m.rollback_calls
    assert sm.rollback(4) is False
    assert sm._synced is False
    assert len(sm._sync_history) == 3
    assert kind_m.consumed == [1, 2, 3]
    assert std_m.consumed == [1, 2]
    assert (kind_m.rollback_calls, std_m.rollback_calls) == (k_rb0, s_rb0)

    # Exact rollback(1) restores `_synced == True`!
    assert sm.rollback(1) is True
    assert sm._synced is True
    assert kind_m.consumed == [1, 2]
    assert std_m.consumed == [1, 2]

    # Nested atomicity: `SyncMatcher(WhitespaceGuardedMatcher(kind), WhitespaceGuardedMatcher(std))`
    # where `std`'s guard has a smaller `_HISTORY_LIMIT = 2`: rollback(3) MUST fail closed BEFORE mutating `kind`!
    class _TinyWSGuard(WhitespaceGuard):
        _HISTORY_LIMIT = 2

    ltok = _MiniLTok({0: b"", 1: b"{", 2: b'"', 3: b"a"})
    wprof = WhitespaceProfile(ltok)
    k_inner = _CountingMockMatcher(valid_tokens={1, 2, 3})
    s_inner = _CountingMockMatcher(valid_tokens={1, 2, 3})
    k_ws = WhitespaceGuardedMatcher(k_inner, WhitespaceGuard(limit=4, profile=wprof))
    s_ws = WhitespaceGuardedMatcher(s_inner, _TinyWSGuard(limit=4, profile=wprof))
    nested = SyncMatcher(k_ws, s_ws)
    assert nested.consume_tokens([2, 3, 3]) is True
    assert nested.rollback(3) is False
    assert k_inner.consumed == [2, 3, 3]
    assert s_inner.consumed == [2, 3, 3]
    assert k_ws.whitespace_guard.in_string is True
    assert s_ws.whitespace_guard.in_string is True


# =============================================================================
# 3. BUG-RMS-1: `normalize_gdn_qk(..., bf16_exact=True)` FP16 Dtype Guard
# =============================================================================


def test_bug_rms_1_normalize_gdn_qk_bf16_exact_fp16_no_zero_wipe_cpu(_cpu_mlx_device: Any) -> None:
    """`normalize_gdn_qk(..., bf16_exact=True)` avoids FP16 square overflow zero-wipe while keeping BF16 exact."""
    d_head = 128
    inv_scale = d_head ** -0.5

    # 1. FP16 at |q| = |k| = 300 (> sqrt(65504)) and near-max |q| = 60000 must stay finite & accurate (NO zero-wipe!)
    for mag in (300.0, 60000.0):
        q_f16 = mx.full((1, 2, 4, d_head), mag, dtype=mx.float16)
        k_f16 = mx.full((1, 2, 4, d_head), mag, dtype=mx.float16)
        q_out, k_out = normalize_gdn_qk(q_f16, k_f16, inv_scale=inv_scale, rms_eps=1e-6, bf16_exact=True)
        mx.eval(q_out, k_out)
        assert q_out.dtype == mx.float16
        assert k_out.dtype == mx.float16
        assert bool(mx.all(mx.isfinite(q_out)).item()) and bool(mx.all(mx.isfinite(k_out)).item())
        assert np.allclose(np.asarray(k_out, dtype=np.float32), inv_scale, atol=1e-3)
        assert np.allclose(np.asarray(q_out, dtype=np.float32), 1.0 / d_head, atol=1e-3)

    # 2. Mixed dtypes (bfloat16 + float16) preserve each tensor's dtype without zero-wipe!
    q_bf = mx.full((1, 1, 2, d_head), 300.0, dtype=mx.bfloat16)
    k_f16 = mx.full((1, 1, 2, d_head), 300.0, dtype=mx.float16)
    q_m, k_m = normalize_gdn_qk(q_bf, k_f16, inv_scale=inv_scale, rms_eps=1e-6, bf16_exact=True)
    mx.eval(q_m, k_m)
    assert q_m.dtype == mx.bfloat16 and k_m.dtype == mx.float16
    assert np.allclose(np.asarray(q_m.astype(mx.float32)), 1.0 / d_head, atol=5e-3)
    assert np.allclose(np.asarray(k_m, dtype=np.float32), inv_scale, atol=1e-3)

    # 3. BF16 path remains 0-ULP bit-for-bit identical to exact BF16 L2 normalization!
    rng = np.random.default_rng(20261214)
    q_rand_bf = mx.array(rng.normal(scale=120.0, size=(2, 3, 4, d_head)).astype(np.float32), dtype=mx.bfloat16)
    k_rand_bf = mx.array(rng.normal(scale=120.0, size=(2, 3, 4, d_head)).astype(np.float32), dtype=mx.bfloat16)
    q_got, k_got = normalize_gdn_qk(q_rand_bf, k_rand_bf, inv_scale=inv_scale, rms_eps=1e-6, bf16_exact=True)
    q_ref = (q_rand_bf * mx.rsqrt(mx.sum(mx.square(q_rand_bf), axis=-1, keepdims=True) + 1e-6)) * inv_scale
    k_ref = k_rand_bf * mx.rsqrt(mx.sum(mx.square(k_rand_bf), axis=-1, keepdims=True) + 1e-6)
    mx.eval(q_got, k_got, q_ref, k_ref)
    assert q_got.dtype == mx.bfloat16 and k_got.dtype == mx.bfloat16
    assert float(mx.max(mx.abs(q_got.astype(mx.float32) - q_ref.astype(mx.float32))).item()) == 0.0
    assert float(mx.max(mx.abs(k_got.astype(mx.float32) - k_ref.astype(mx.float32))).item()) == 0.0
