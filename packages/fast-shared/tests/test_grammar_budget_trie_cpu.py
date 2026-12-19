"""fs-smm1: native masks, closure distances and speculative rollback on CPU."""

import json
from pathlib import Path

import llguidance as ll
import numpy as np
import pytest
from tokenizers import AddedToken, Tokenizer, decoders, pre_tokenizers
from tokenizers.models import BPE

from fast_shared.grammar import (
    _UnsupportedDFA,
    _json_literals,
    BudgetClosureGuardedMatcher,
    FiniteSetTrieMatcher,
    GrammarHelper,
    GrammarHelperCache,
    MatcherRoundTx,
    ZeroCloneGaaDSpeculativeVerifier,
    consume_tokens_non_poisoning,
    matcher_has_any_pruned_token,
    supports_zero_clone_rollback,
)


def tokenizer(width=None, extra_merges=()):
    specials = ["<pad>", "<eos>", "<bos>"]
    merges = [("a", "b"), ("ab", "c"), ('"', "}"), ("{", '"'), ("}", "}"), ('"}', "}")]
    merges.extend(extra_merges)
    pieces = specials + sorted(pre_tokenizers.ByteLevel.alphabet()) + [a + b for a, b in merges]
    tok = Tokenizer(BPE(vocab={p: i for i, p in enumerate(pieces)}, merges=merges))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    tok.decoder = decoders.ByteLevel()
    tok.add_special_tokens([AddedToken(p, special=True) for p in specials])
    return ll.LLTokenizer(tok.to_str(), eos_token=1, n_vocab=width)


def closed(**props):
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


TEXT = closed(ab={"type": "string"})


@pytest.fixture(scope="module", params=[151936, 248320])
def wide(request):
    # Self-contained byte BPE with real merges and padded model rows.
    return tokenizer(request.param)


@pytest.mark.parametrize("k", [50, 500, 5000])
def test_bpe_all_splits_and_terminal_parity(wide, k):
    words = ["abc", "ab", "北京", 'z"', "z\\"] + [f"id{i:04}" for i in range(k - 5)]
    h = GrammarHelper(wide, {"type": "string", "enum": words}, finite_set_trie=True)
    m = h.new_matcher(consume_upfront=False)
    assert isinstance(m, FiniteSetTrieMatcher)
    ref = ll.LLMatcher(wide, h.gram)
    (quote,) = wide.tokenize_str('"')
    assert m.consume_token(quote) and ref.try_consume_tokens([quote]) == 1
    # A canonical encode-only trie loses the single-byte alternative.
    canonical = {wide.tokenize_str(w)[0] for w in words}
    assert set(m.allowed_token_ids()) - canonical
    assert m.compute_bitmask() == ref.compute_bitmask()
    for tid in (-1, 0, wide.vocab_size - 1, 248077, 248320):
        assert not m.validate_tokens([tid]) and not m.consume_token(tid) and not m.is_error()
    for word in words[:6] + words[-2:]:
        text = json.dumps(word, ensure_ascii=False)
        for ids in (wide.tokenize_str(text), [wide.tokenize_bytes(bytes([b]))[0] for b in text.encode()]):
            assert m.reset() and ref.reset()
            for tid in ids:
                assert m.compute_bitmask() == ref.compute_bitmask()
                assert m.compute_ff_tokens() == ref.compute_ff_tokens()
                assert m.validate_tokens([tid]) == ref.validate_tokens([tid]) == 1
                assert m.consume_token(tid) and ref.try_consume_tokens([tid]) == 1
            assert m.is_stopped() and m.is_accepting() and ref.is_stopped()
            assert m.compute_bitmask() == ref.compute_bitmask()
            assert m.compute_logit_bias() == ref.compute_logit_bias()
            assert not m.consume_token(1) and not m.is_error()


def test_budget_tight_200_paired_decodes():
    t = tokenizer()
    counts = [0, 0]
    for schema in (TEXT, closed(x=closed(ab={"type": "string"}))):
        for flexible in (True, False):
            base = GrammarHelper(t, schema, whitespace_flexible=flexible)
            for extra in range(5):
                cap = len(t.tokenize_str('{"ab":""}' if schema == TEXT else '{"x":{"ab":""}}')) + extra
                guarded = GrammarHelper(t, schema, max_tokens=cap, whitespace_flexible=flexible)
                assert isinstance(guarded.new_matcher(), BudgetClosureGuardedMatcher)
                for seed in range(10):
                    # Keep trying to extend a value or indentation past the cap.
                    logits = np.random.default_rng(seed).uniform(size=t.vocab_size)
                    logits[t.tokenize_str(" ")] = 2
                    logits[t.tokenize_str(chr(97 + seed))] = 3
                    logits[t.tokenize_str('"')] = 1.5
                    for arm, h in enumerate((base, guarded)):
                        m = h.new_matcher()
                        out = list(h.upfront_ff)
                        while len(out) < cap and not m.is_stopped():
                            tid, _ = h.pick_valid_token(m, logits, int(logits.argmax()))
                            assert m.try_consume_tokens([tid]) == 1
                            out.append(tid)
                        if m.is_accepting():
                            value = json.loads(t.decode_bytes(out))
                            assert isinstance((value if schema == TEXT else value["x"])["ab"], str)
                            counts[arm] += 1
    assert counts == [0, 200]


def test_budget_distances_forced_prefix_and_pruned_alternative():
    t = tokenizer()
    h = GrammarHelper(t, TEXT, max_tokens=6)
    g = h.budget_guard
    assert g.min_steps_to_accept[g.start] == 6
    with pytest.raises(ValueError, match="Infeasible"):
        GrammarHelper(t, TEXT, max_tokens=5)
    m = h.new_matcher()
    assert m.remaining == 6 - len(h.upfront_ff) == 2
    assert m.consume_tokens(t.tokenize_str('"'))
    (close,) = t.tokenize_str('"}')
    assert np.flatnonzero(h.active_valid_mask(m)).tolist() == [close]
    assert not consume_tokens_non_poisoning(m, t.tokenize_str("x"))
    assert m.consume_token(close) and m.is_accepting() and m.remaining == 0
    assert not m.is_error()
    # A forced merged token is absent from the active head. Its two
    # component tokens are legal, and the mask must still offer a path.
    active = np.asarray([t.tokenize_str(c)[0] for c in '{":ab}'], dtype=np.int32)
    p = GrammarHelper(t, TEXT, active, max_tokens=9)
    cursor = p.new_matcher()
    assert p.upfront_ff == []
    for c in '{"ab":""}':
        (tid,) = t.tokenize_str(c)
        assert p.active_valid_mask(cursor)[active.tolist().index(tid)]
        assert cursor.consume_token(tid)
    assert cursor.is_accepting()


@pytest.mark.parametrize("flexible", [False, True])
def test_normal_masks_escapes_and_nested_suffix(flexible):
    t = tokenizer(320)
    schema = closed(x=closed(ab={"type": "string"}), n={"type": "integer"}, ok={"type": "boolean"})
    h = GrammarHelper(t, schema, max_tokens=128, whitespace_flexible=flexible)
    m = h.new_matcher(consume_upfront=False)
    ref = ll.LLMatcher(t, h.gram)
    text = json.dumps(
        {"x": {"ab": '中"\n'}, "n": -12, "ok": True},
        ensure_ascii=False,
        separators=(", ", ": ") if flexible else (",", ":"),
    )
    for tid in t.tokenize_str(text):
        assert m.compute_bitmask() == ref.compute_bitmask()
        assert m.compute_ff_tokens() == ref.compute_ff_tokens()
        assert m.consume_token(tid) and ref.try_consume_tokens([tid]) == 1
    assert m.is_accepting() and m.is_stopped() and m.compute_bitmask() == ref.compute_bitmask()


@pytest.mark.parametrize("finite", [False, True])
def test_zero_clone_and_failed_commits(finite):
    t = tokenizer()
    schema = {"enum": ["abc", "ab", "ax", "y"]}
    h = GrammarHelper(t, schema, finite_set_trie=finite, max_tokens=None if finite else 4)
    m = h.new_matcher()
    assert supports_zero_clone_rollback(m, 2)
    original = m.compute_bitmask()
    a, b, c = [t.tokenize_str(x)[0] for x in "abc"]
    verifier = ZeroCloneGaaDSpeculativeVerifier({1}, json_gram=h)
    assert verifier.filter_drafts_zero_clone([a, b], m, stop_on_ff=False) == [a, b]
    assert m.compute_bitmask() == original
    assert not consume_tokens_non_poisoning(m, [a, 0])
    assert not m.consume_token(-1) and not m.consume_token(t.vocab_size)
    assert not m.rollback(100) and not m.is_error() and m.compute_bitmask() == original
    clone = m.deep_copy()
    assert clone.consume_token(a)
    assert clone.compute_bitmask() != original and m.compute_bitmask() == original
    assert clone.rollback(1) and clone.compute_bitmask() == original
    tx = MatcherRoundTx(m)
    tx.consume_token(a)
    tx.rollback()
    assert m.compute_bitmask() == original
    with pytest.raises(RuntimeError):
        verifier.verify_plan_in_place(
            m, [1], [(a, False)], lambda j, *_: a if not j else 0, emitted_history=[], max_new_tokens=4
        )
    assert not m.is_error() and m.compute_bitmask() == original
    if not finite:
        assert m.consume_tokens([a, b]) and not m.consume_token(c)
        assert m.remaining == 1 and matcher_has_any_pruned_token(m, h, None)


def test_draft_masks_preserve_cursor_and_budget():
    t = tokenizer()
    h = GrammarHelper(t, {"enum": ["abc", "ab", "yx"]}, finite_set_trie=True)
    m = h.new_matcher(consume_upfront=False)
    ref = ll.LLMatcher(t, h.gram)
    original = m.compute_bitmask()
    for text in ('"abc"', '"qa'):
        draft = t.tokenize_str(text)
        rows = np.full((len(draft) + 1, (t.vocab_size + 31) // 32), 123, dtype=np.uint32)
        expected = rows.copy()
        ref.unsafe_compute_mask_ptr_with_draft_token(expected.ctypes.data, expected.strides[0], draft)
        m.unsafe_compute_mask_ptr_with_draft_token(rows.ctypes.data, rows.strides[0], draft)
        np.testing.assert_array_equal(rows, expected)
        assert not m.is_error() and m.compute_bitmask() == original

    tight = GrammarHelper(t, TEXT, max_tokens=6).new_matcher()
    draft = t.tokenize_str('"x')
    rows = np.zeros((len(draft) + 1, (t.vocab_size + 31) // 32), dtype=np.uint32)
    tight.unsafe_compute_mask_ptr_with_draft_token(rows.ctypes.data, rows.strides[0], draft)
    assert tight.remaining == 2 and rows[0].tobytes() == tight.compute_bitmask()
    assert np.flatnonzero(np.unpackbits(rows[1].view(np.uint8), bitorder="little")).tolist() == t.tokenize_str('"}')
    assert not rows[2].any() and not tight.is_error()


def test_raw_prefix_eos_and_specials():
    t = tokenizer()
    m = FiniteSetTrieMatcher(t, ["ab", "abc"])
    assert m.consume_tokens(t.tokenize_str("ab"))
    assert m.is_accepting() and not m.is_stopped()
    assert 1 in m.allowed_token_ids() and m.consume_token(1)
    assert m.is_stopped() and m.rollback(1)
    assert m.consume_tokens(t.tokenize_str("c")) and m.is_stopped()


@pytest.mark.parametrize("pruned", [True, False])
def test_sparse_scoring_skips_mask_and_preserves_active_order(monkeypatch, pruned):
    t = tokenizer()
    ids = [t.tokenize_str(c)[0] for c in "yxa"]
    active = np.array(ids, dtype=np.int32) if pruned else None
    h = GrammarHelper(t, {"enum": ["abc", "ab", "x", "y"]}, active, finite_set_trie=True)
    m = h.new_matcher()
    expected = np.flatnonzero(h.active_valid_mask(m))
    assert len(expected) >= 3

    def fail(*args):
        pytest.fail("materialized a full mask or logits")

    def score(indices):
        np.testing.assert_array_equal(indices, expected)
        return np.ones(len(indices))

    monkeypatch.setattr(m, "unsafe_compute_mask_ptr", fail)
    assert h.pick_valid_token(m, fail, -1, active_candidate_logits_fn=score)[0] == h.new_to_old[expected[0]]
    assert (
        h.pick_valid_token(m, fail, -1, active_candidate_logits_fn=lambda rows: np.full(len(rows), np.nan))[0]
        == h.new_to_old[expected[0]]
    )


def test_cache_and_unsupported_fallback():
    t = tokenizer()
    cache = GrammarHelperCache()
    schema = {"enum": ["a", "b"]}
    plain = cache.get_or_compile(t, schema)
    assert cache.get_or_compile(t, schema, max_tokens=7) is not plain
    assert cache.get_or_compile(t, schema, finite_set_trie=True) is not plain
    assert isinstance(plain.new_matcher(), ll.LLMatcher)
    for unsupported in (
        {"type": "string", "pattern": "a+"},
        {"type": "array", "items": {"type": "integer"}},
        {"type": "object"},
    ):
        h = GrammarHelper(t, unsupported, max_tokens=1, finite_set_trie=True)
        assert isinstance(h.new_matcher(), ll.LLMatcher)


def test_budget_string_escape_language():
    # "addC" looks like four hex digits but cannot complete a native escape.
    t = tokenizer(extra_merges=[("\\", "u"), ("a", "d"), ("ad", "d"), ("add", "C")])
    h = GrammarHelper(t, {"type": "string"}, max_tokens=4)
    m = h.new_matcher(consume_upfront=False)
    (escape,) = t.tokenize_str("\\u")
    assert len(t.tokenize_str("addC")) == 1
    assert m.consume_tokens(t.tokenize_str('"'))
    assert not h.active_valid_mask(m)[escape] and not m.consume_token(escape)
    assert m.consume_tokens(t.tokenize_str('"')) and m.is_accepting()
    guard = GrammarHelper(t, {"type": "string"}, max_tokens=32).budget_guard
    # Exercise the DFA independently of the native mask. Intersecting with
    # that mask alone cannot repair an underestimated reverse-BFS distance.
    for raw, legal in (
        (b"\\/", False),
        (b"\x7f", False),
        (b"\\u007E", False),
        (b"\\u0020", False),
        (b"\\uaddC", False),
        (b"\\u001A", True),
        (b"\\u000b", True),
        (b"\\u007f", True),
        (b"\\u007F", True),
        (b"\\n", True),
    ):
        ids = t.tokenize_bytes(b'"' + raw + b'"')
        state = guard.start
        for tid in ids:
            state = guard.advance(state, tid, 32)
            if state is None:
                break
        assert (state in guard.final) == legal


@pytest.mark.parametrize("option", [{"finite_set_trie": True}, {"max_tokens": 50}])
def test_control_enums_keep_native_escape_alternatives(option):
    t = tokenizer()
    for code in (*range(32), 127):
        h = GrammarHelper(t, {"enum": [f"a{chr(code)}b", "other"]}, **option)
        assert h._finite_matcher is None and h.budget_guard is None
        for spelling in {f"\\u{code:04X}", f"\\u{code:04x}", json.dumps(chr(code))[1:-1]}:
            ref = ll.LLMatcher(t, h.gram)
            m = h.new_matcher(consume_upfront=False)
            for tid in t.tokenize_str(f'"a{spelling}b"'):
                assert m.compute_bitmask() == ref.compute_bitmask()
                assert m.try_consume_tokens([tid]) == ref.try_consume_tokens([tid]) == 1
            assert m.is_accepting() and ref.is_accepting()
    with pytest.raises(_UnsupportedDFA):
        _json_literals({"const": "\ud800"})
    with pytest.raises(_UnsupportedDFA, match="surrogate"):
        GrammarHelper(t, {"enum": ["ok", "\ud800"]}, **option)


def test_memory_cap_selects_native(monkeypatch):
    t = tokenizer()
    schema = {"enum": ["ab", "abc", "abz"]}
    monkeypatch.setattr("fast_shared.grammar._TRIE_RAM_LIMIT", 1024)
    h = GrammarHelper(t, schema, finite_set_trie=True)
    assert isinstance(h.new_matcher(), ll.LLMatcher)
    assert h.new_matcher(consume_upfront=False).try_consume_tokens(t.tokenize_str('"ab"')) > 0


@pytest.fixture(scope="module")
def qwen():
    hub = Path.home() / ".cache/huggingface/hub"
    path = next(hub.glob("models--Qwen--Qwen3.5-4B/snapshots/*/tokenizer.json"), None)
    if path is None:
        path = next(hub.glob("models--*Qwen3.5*/snapshots/*/tokenizer.json"), None)
    if path is None:
        cand = Path.home() / ".cache/fast-qwen3/artifacts/tokenizer/tokenizer.json"
        if cand.is_file():
            path = cand
    if path is None:
        pytest.skip("requires cached Qwen3.5 tokenizer")
    return ll.LLTokenizer(path.read_text(), n_vocab=248320, eos_token=248046)


@pytest.fixture(scope="module")
def gemma4():
    try:
        from fast_gemma4.paths import resolve_paths
        from fast_gemma4.tokenizer import FastGemma4Tokenizer

        tok_path = resolve_paths().resolve_tokenizer_json()
        return FastGemma4Tokenizer(tok_path)
    except Exception:
        pytest.skip("requires cached Gemma-4 tokenizer")


def test_qwen_short_unicode_budget(qwen):
    h = GrammarHelper(qwen, {"type": "string"}, max_tokens=4)
    m = h.new_matcher(consume_upfront=False)
    (quote,) = qwen.tokenize_str('"')
    (escape,) = qwen.tokenize_str("\\u")
    assert escape == 3642 and m.consume_token(quote)
    assert not h.active_valid_mask(m)[escape]
    assert not m.consume_token(escape) and m.remaining == 3
    scores = np.zeros(qwen.vocab_size, dtype=np.float32)
    scores[escape], scores[quote] = 2, 1
    assert h.pick_valid_token(m, scores, escape)[0] == quote
    assert m.consume_token(quote) and m.is_accepting()


@pytest.mark.parametrize(
    "words,prefixes",
    [
        (["a.com", "/.com"], [['"/'], ['"', "/"], ['"', "a"]]),
        (["foo_bar", "!_bar"], [['"', "foo"], ['"', "!"]]),
        (["/.com", "xyz"], [['"/'], ['"', "/"]]),
    ],
)
def test_qwen_contextual_forcing(qwen, words, prefixes):
    h = GrammarHelper(qwen, {"enum": words}, finite_set_trie=True)
    m = h.new_matcher(consume_upfront=False)
    assert isinstance(m, FiniteSetTrieMatcher)
    root = m.compute_bitmask()
    logits = np.arange(qwen.vocab_size, dtype=np.float32)
    decisions = set()
    for pieces in prefixes:
        ids = [token for part in pieces for token in qwen.tokenize_str(part)]
        ref = ll.LLMatcher(qwen, h.gram)
        assert m.try_consume_tokens(ids) == ref.try_consume_tokens(ids) == len(ids)
        decisions.add(tuple(ref.compute_ff_tokens()))
        assert m.compute_bitmask() == ref.compute_bitmask()
        assert m.compute_ff_tokens() == ref.compute_ff_tokens()
        assert m.compute_ff_bytes() == ref.compute_ff_bytes()
        assert h.pick_valid_token(m, logits, -1) == h.pick_valid_token(ref, logits, -1)
        clone = m.deep_copy()
        assert m.rollback(len(ids)) and m.compute_bitmask() == root
        assert clone.compute_bitmask() == ref.compute_bitmask()
    assert len(decisions) > 1


def test_budget_product_automaton_stateful_ws_deadlock_witness_synthetic():
    # Craft a tokenizer with:
    # - single space " " and 4-space "    " (leading_ws == limit == 4) and 6-space "      " (> limit)
    # - a 1-space shortcut token ' ""}' (leading_ws == 1) while '""}' is NOT a single token!
    t = tokenizer(
        extra_merges=[
            ("Ġ", "Ġ"),
            ("ĠĠ", "ĠĠ"),
            ("ĠĠĠĠ", "ĠĠ"),
            ("Ġ", '"'),
            ('Ġ"', '"}'),
        ]
    )
    schema = closed(a={"type": "string"})
    limit = 4
    # Prefix '{"a":' takes 4 tokens ({" + a + " + :); at r=0..3, ' ""}' closes in 1 token (total 5),
    # while at r=4, ' ""}' is blocked so closing needs '"' + '"}' = 2 tokens!
    prefix_toks = t.tokenize_str('{"a":')
    (sp,) = t.tokenize_str(" ")
    (sp4,) = t.tokenize_str("    ")
    (sp6,) = t.tokenize_str("      ")
    (shortcut,) = t.tokenize_str(' ""}')
    assert len(t.tokenize_str('""}')) >= 2

    # Tight budget R = len(prefix) + limit + 1: stateless filter thinks 4 spaces + shortcut fits,
    # then deadlocks at run=4 with remaining=1; exact product automaton blocks space #4!
    cap = len(prefix_toks) + limit + 1
    h_tight = GrammarHelper(t, schema, whitespace_flexible=True, max_whitespace_run=limit, max_tokens=cap)
    assert h_tight.budget_guard is not None
    m = h_tight.new_matcher(consume_upfront=False)
    assert isinstance(m, BudgetClosureGuardedMatcher)
    out = []
    logits = np.full(t.vocab_size, -5.0, dtype=np.float32)
    logits[sp] = 100.0
    for tid in prefix_toks:
        logits[tid] = 50.0
    while len(out) < cap and not m.is_stopped():
        mask = h_tight.active_valid_mask(m)
        assert mask.any(), f"deadlock at len={len(out)}, rem={m.remaining}"
        tid, _ = h_tight.pick_valid_token(m, logits, int(np.argmax(logits)))
        assert m.try_consume_tokens([tid]) == 1
        out.append(tid)
    assert m.is_accepting()
    assert json.loads(t.decode_bytes(out))["a"] == ""

    # Normal-budget bitmask parity: 0 diffs vs native + WhitespaceGuard
    # including inside JSON strings (sp6 > limit allowed!) AND run=0 leading_ws==limit (sp4 allowed!)
    h_base = GrammarHelper(t, schema, whitespace_flexible=True, max_whitespace_run=limit)
    h_norm = GrammarHelper(t, schema, whitespace_flexible=True, max_whitespace_run=limit, max_tokens=64)
    mb = h_base.new_matcher(consume_upfront=False)
    mg = h_norm.new_matcher(consume_upfront=False)
    seq = prefix_toks + [sp4] + t.tokenize_str('"') + [sp6] + t.tokenize_str(r'hi\"\\"}')
    for idx, tid in enumerate(seq):
        assert mb.compute_bitmask() == mg.compute_bitmask(), f"bitmask diff at step {idx}"
        assert np.array_equal(h_base.active_valid_mask(mb), h_norm.active_valid_mask(mg))
        if idx == len(prefix_toks):
            # run=0: leading_ws==limit (sp4) allowed, leading_ws>limit (sp6) blocked
            mask_now = h_norm.active_valid_mask(mg)
            assert mask_now[sp4] and not mask_now[sp6]
        if idx == len(prefix_toks) + 2:
            # inside string: leading_ws>limit (sp6) MUST be allowed
            assert h_norm.active_valid_mask(mg)[sp6]
        assert mb.try_consume_tokens([tid]) == 1 and mg.try_consume_tokens([tid]) == 1
    assert mb.compute_bitmask() == mg.compute_bitmask()

    # Push / rollback / deep_copy / reset synchronization across BudgetClosure + WhitespaceGuard
    mg2 = h_norm.new_matcher(consume_upfront=False)
    root_bm = mg2.compute_bitmask()
    assert mg2.try_consume_tokens(prefix_toks + [sp, sp]) == len(prefix_toks) + 2
    assert mg2.whitespace_guard.run == 2
    clone = mg2.deep_copy()
    assert mg2.rollback(2) and mg2.whitespace_guard.run == 0
    assert clone.whitespace_guard.run == 2
    assert mg2.reset() and mg2.whitespace_guard.run == 0 and mg2.compute_bitmask() == root_bm


def test_budget_canon_bpe_filtering_advance_restrict_and_ff_recovery():
    from fast_shared.grammar import BudgetClosureGuard, CanonBPEProfile, CanonBPEStaticGuard, CanonBPEGuardedMatcher

    t = tokenizer()
    # Build a synthetic CanonBPEProfile-like object blocking a real merged token ('ab' or '{"')
    # so we can deterministically test both advance()/restrict() non-bypass AND forced-token recovery!
    (tok_open_q,) = t.tokenize_str('{"')
    (tok_ab,) = t.tokenize_str("ab")
    (tok_a,) = t.tokenize_str("a")
    (tok_b,) = t.tokenize_str("b")

    class _FakeCanonProfile:
        def __init__(self, ltok, blocked):
            self.ltok = ltok
            self.vocab_size = int(ltok.vocab_size)
            self.words = (self.vocab_size + 31) // 32
            used = self.vocab_size % 32
            self.last_word_mask = np.uint32(0xFFFFFFFF if used == 0 else ((1 << used) - 1))
            self.include_other_valid = False
            self.static_blocked_ids = frozenset(blocked)
            bm = np.zeros(self.words, dtype=np.uint32)
            for bid in blocked:
                bm[bid >> 5] |= np.uint32(1 << (bid & 31))
            bm.setflags(write=False)
            self.static_blocked_mask = bm

    # Block merged token 'ab' (forces 'a' + 'b' = +1 token in distance!) and '{"' (forces '{' + '"')
    prof = _FakeCanonProfile(t, {tok_ab, tok_open_q})
    schema = closed(ab={"type": "string"})
    g_unfiltered = BudgetClosureGuard(t, schema, max_tokens=32)
    g_filtered = BudgetClosureGuard(t, schema, max_tokens=32, canon_bpe_profile=prof, eos_token_id=1)
    # Distance strictly increases when '{"' and 'ab' are blocked!
    assert g_filtered.min_steps_to_accept[g_filtered.start] > g_unfiltered.min_steps_to_accept[g_unfiltered.start]

    # advance() MUST reject static-blocked tokens even when self._active is None!
    assert g_filtered._active is None
    assert g_filtered.advance(g_filtered.start, tok_open_q, 32) is None

    # restrict() MUST mask static-blocked tokens even at generous budget when self._active is None!
    words = (t.vocab_size + 31) // 32
    full_mask = np.full(words, np.uint32(0xFFFFFFFF), dtype=np.uint32)
    feasible = g_filtered.restrict(full_mask, g_filtered.start, 32)
    assert feasible is not None
    assert ((full_mask[tok_open_q >> 5] >> (tok_open_q & 31)) & 1) == 0

    # Forced-token recovery (L2024-2034): LLMatcher emits blocked ff token `{"` at start!
    gram = ll.JsonCompiler(separators=(",", ":"), whitespace_flexible=False).compile(json.dumps(schema))
    raw_m = ll.LLMatcher(t, gram)
    assert raw_m.compute_ff_tokens()[0] == tok_open_q
    wrapped_canon = CanonBPEGuardedMatcher(raw_m, CanonBPEStaticGuard(prof, eos_token_id=1, fail_open=False))
    m_bud = BudgetClosureGuardedMatcher(wrapped_canon, g_filtered)
    # compute_ff_tokens() MUST stop before the blocked token!
    assert m_bud.compute_ff_tokens() == []
    # unsafe_compute_mask_ptr() MUST recover the unblocked single-byte '{' alternative!
    buf = np.zeros(words, dtype=np.uint32)
    m_bud.unsafe_compute_mask_ptr(buf.ctypes.data, buf.nbytes)
    (tok_lbrace,) = t.tokenize_str("{")
    assert ((buf[tok_open_q >> 5] >> (tok_open_q & 31)) & 1) == 0
    assert ((buf[tok_lbrace >> 5] >> (tok_lbrace & 31)) & 1) == 1
    assert m_bud.try_consume_tokens([tok_lbrace]) == 1


def test_budget_post_eos_stopped_state_validate_tokens_and_rollback_depth():
    t = tokenizer()
    # max_tokens=4 with WhitespaceGuard (returns bool from validate_tokens)
    h = GrammarHelper(t, {"type": "integer"}, whitespace_flexible=True, max_whitespace_run=8, max_tokens=4)
    m = h.new_matcher(consume_upfront=False)
    assert isinstance(m, BudgetClosureGuardedMatcher)
    # _HISTORY_LIMIT = max(256, max_tokens + 1) allows supports_zero_clone_rollback(m, 8) at max_tokens=4
    assert supports_zero_clone_rollback(m, 8)
    # validate_tokens([]) and len >= 2 over bool-returning inner WhitespaceGuardedMatcher
    assert m.validate_tokens([]) is True
    (one,) = t.tokenize_str("1")
    (two,) = t.tokenize_str("2")
    eos = t.eos_tokens[0]
    assert m.validate_tokens([one, two]) is True
    assert m.validate_tokens([one, two, one, two, one]) is False  # exceeds max_tokens=4

    # Consume "1" -> accepting with extensions; consume EOS -> explicit stopped sink state
    assert m.try_consume_tokens([one]) == 1
    assert m.validate_tokens([eos]) is True
    assert m.validate_tokens([eos, one]) is False
    assert m.try_consume_tokens([eos]) == 1
    assert m.is_stopped() and m.is_accepting()
    assert m.validate_tokens([one]) is False
    assert m.validate_tokens([eos]) is False
    assert m.try_consume_tokens([one]) == 0
    assert m.try_consume_tokens([eos]) == 0
    # Post-EOS bitmask matches native ([eos])
    ref = ll.LLMatcher(t, h.gram)
    assert ref.try_consume_tokens([one, eos]) == 2
    assert m.compute_bitmask() == ref.compute_bitmask()
    # Rollback out of stopped state restores digit extensions cleanly
    assert m.rollback(1) is True
    assert not m.is_stopped() and m.validate_tokens([two]) is True

    # can_rollback delegation to inner matcher
    class _LimitedRollbackInner:
        def __init__(self, real):
            self._real = real
        def can_rollback(self, n):
            return n <= 1
        def __getattr__(self, name):
            return getattr(self._real, name)

    m_lim = BudgetClosureGuardedMatcher(_LimitedRollbackInner(ll.LLMatcher(t, h.gram)), h.budget_guard)
    assert m_lim.try_consume_tokens([one, two]) == 2
    assert m_lim.can_rollback(1) is True
    assert m_lim.can_rollback(2) is False
    assert m_lim.rollback(2) is False


def test_budget_dfa_cache_reuse_and_key_isolation():
    t = tokenizer()
    schema = closed(ab={"type": "string"})
    h16 = GrammarHelper(t, schema, whitespace_flexible=True, max_whitespace_run=8, max_tokens=16)
    h32 = GrammarHelper(t, schema, whitespace_flexible=True, max_whitespace_run=8, max_tokens=32)
    assert h16.budget_guard is not None and h32.budget_guard is not None
    # Shared compiled product graph across varying max_tokens
    assert h16.budget_guard._graph is h32.budget_guard._graph
    # Still enforces dist[start] <= max_tokens even on graph cache hit!
    with pytest.raises(ValueError, match="Infeasible"):
        GrammarHelper(t, schema, whitespace_flexible=True, max_whitespace_run=8, max_tokens=2)
    # Distinct cache keys for different ws_limit, separators, whitespace_flexible, vocab_sig
    h_ws16 = GrammarHelper(t, schema, whitespace_flexible=True, max_whitespace_run=16, max_tokens=32)
    h_fixed = GrammarHelper(t, schema, whitespace_flexible=False, max_tokens=32)
    h_sep = GrammarHelper(t, schema, separators=(",", ": "), whitespace_flexible=False, max_tokens=32)
    assert h_ws16.budget_guard._graph is not h32.budget_guard._graph
    assert h_fixed.budget_guard._graph is not h32.budget_guard._graph
    assert h_sep.budget_guard._graph is not h_fixed.budget_guard._graph

    # GrammarHelperCache(64) <= 4 MiB approx_bytes with budget guards
    cache = GrammarHelperCache(64)
    for i in range(64):
        sch = closed(**{f"k{i}": {"type": "string"}})
        cache.get_or_compile(t, sch, whitespace_flexible=True, max_whitespace_run=8, max_tokens=20 + i)
    assert len(cache) == 64 and cache.approx_bytes() <= (4 << 20)


def test_engine_grammar_subclasses_forward_max_tokens_and_guards():
    from collections import OrderedDict
    import threading
    from fast_gemma4.grammar import GrammarHelper as GemmaGrammarHelper
    from fast_qwen4.grammar import Qwen4GrammarHelper
    from fast_gpt_oss.grammar import GrammarHelper as GptOssGrammarHelper
    from fast_qwen3.engine import FastQwen3Engine

    t = tokenizer()

    class _TokWrap:
        eos_token_id = 1
        return_token_id = 1
        vocab_size = t.vocab_size
        def llguidance_tokenizer(self):
            return t

    tw = _TokWrap()
    schema = closed(ab={"type": "string"})
    cache = GrammarHelperCache(16)
    for cls in (GemmaGrammarHelper, Qwen4GrammarHelper, GptOssGrammarHelper):
        h = cls(tw, schema, max_tokens=12)
        assert h.budget_guard is not None, f"{cls.__name__} did not build BudgetClosureGuard"
        m = h.new_matcher()
        assert isinstance(m, BudgetClosureGuardedMatcher)
        hc = cache.get_or_compile(tw, schema, helper_cls=cls, max_tokens=12)
        assert hc.budget_guard is not None
        assert cache.get_or_compile(tw, schema, helper_cls=cls, max_tokens=12) is hc
        assert cache.get_or_compile(tw, schema, helper_cls=cls, max_tokens=16) is not hc

    # fast-qwen3 engine._get_grammar_helper forwards max_tokens with default WhitespaceGuard active
    eng = FastQwen3Engine.__new__(FastQwen3Engine)
    eng.tokenizer = tw
    eng._new_to_old = None
    eng._grammar_cache = OrderedDict()
    eng._grammar_lock = threading.RLock()
    gh_q3 = eng._get_grammar_helper(schema, whitespace_flexible=True, max_tokens=12)
    assert gh_q3.max_whitespace_run == 32 and gh_q3.budget_guard is not None
    assert isinstance(gh_q3.new_matcher(), BudgetClosureGuardedMatcher)


@pytest.mark.parametrize("k_allowed", [4096, 4097, 5000])
def test_part_b_no_minus1e9_forbidden_token_leak(k_allowed):
    import ctypes

    t = tokenizer(8192)
    h = GrammarHelper(t, {"type": "string"})
    allowed_ids = np.arange(1, k_allowed + 1, dtype=np.int32)  # Token 0 is FORBIDDEN!
    allowed_set = set(allowed_ids.tolist())

    class _DenseStubMatcher:
        vocab_size = t.vocab_size
        def validate_tokens(self, toks):
            return int(all(int(x) in allowed_set for x in toks))
        def unsafe_compute_mask_ptr(self, ptr, nbytes):
            arr = np.ctypeslib.as_array((ctypes.c_uint32 * (nbytes // 4)).from_address(ptr))
            arr.fill(0)
            u = allowed_ids.astype(np.uint32)
            np.bitwise_or.at(arr, u >> 5, np.uint32(1) << (u & 31))

    stub = _DenseStubMatcher()
    # Forbidden ID 0 has logit 0.0; ALL allowed tokens have logits < -1e9!
    logits = np.zeros(t.vocab_size, dtype=np.float32)
    logits[allowed_ids] = -2e9
    best_allowed = int(allowed_ids[k_allowed // 2])
    logits[best_allowed] = -1.5e9

    tok_g, was_masked = h.pick_valid_token(stub, logits, 0, temperature=0.0)
    assert tok_g == best_allowed and was_masked is True
    tok_s, _ = h.pick_valid_token(stub, logits, 0, temperature=0.8, top_p=0.95, rng=np.random.default_rng(7))
    assert tok_s in allowed_set
    tok_s1, _ = h.pick_valid_token(stub, logits, 0, temperature=1.0, top_p=1.0, rng=np.random.default_rng(9))
    assert tok_s1 in allowed_set

    # All allowed logits == -inf, forbidden ID 0 == 0.0 -> still 0 leaks!
    logits_inf = np.zeros(t.vocab_size, dtype=np.float32)
    logits_inf[allowed_ids] = -np.inf
    tok_inf, _ = h.pick_valid_token(stub, logits_inf, 0, temperature=0.0)
    assert tok_inf in allowed_set


def test_part_b_finite_trie_eos_sorted_deduped_history_limit_and_x50_fail_open():
    import time

    t = tokenizer()

    class _MultiEosTok:
        def __init__(self, inner):
            self._inner = inner
            self.eos_tokens = [2, 1, 2, 0]  # deliberately unsorted with duplicates
        def __getattr__(self, name):
            return getattr(self._inner, name)

    mtok = _MultiEosTok(t)
    m = FiniteSetTrieMatcher(mtok, ["ab", "ac"])
    np.testing.assert_array_equal(m._eos, np.array([0, 1, 2], dtype=np.int32))
    assert not m._eos.flags.writeable
    # _HISTORY_LIMIT >= 256 so supports_zero_clone_rollback(m, 8) passes on small enums
    assert m._HISTORY_LIMIT >= 256
    assert supports_zero_clone_rollback(m, 8)

    # 'x'*50 exponential BPE splits fail open in < 1.0 s!
    t_x = tokenizer(extra_merges=[("x", "x"), ("xx", "x"), ("xx", "xx"), ("xxxx", "xxxx")])
    t0 = time.perf_counter()
    h_x50 = GrammarHelper(t_x, {"type": "string", "enum": ["x" * 50, "y"]}, finite_set_trie=True)
    dt = time.perf_counter() - t0
    assert h_x50._finite_matcher is None and dt < 1.0


def test_qwen_and_gemma_real_ws_reproducers_parity_and_cached_compile(qwen, gemma4):
    import time
    from fast_gemma4.grammar import GrammarHelper as GemmaGrammarHelper

    gtok = gemma4.llguidance_tokenizer()
    schema_rich = closed(a={"type": "string"}, n={"type": "integer"}, ok={"type": "boolean"})

    # 1. Qwen3.5 normal-budget mask parity (0 diffs including inside string & run=0 leading_ws==32)
    h_qb = GrammarHelper(qwen, schema_rich, whitespace_flexible=True, max_whitespace_run=32)
    h_qg = GrammarHelper(qwen, schema_rich, whitespace_flexible=True, max_whitespace_run=32, max_tokens=256)
    mb, mg = h_qb.new_matcher(consume_upfront=False), h_qg.new_matcher(consume_upfront=False)
    (sp_q,) = qwen.tokenize_str(" ")
    (sp32_q,) = qwen.tokenize_str(" " * 32)
    (sp64_q,) = qwen.tokenize_str(" " * 64)
    seq_q = qwen.tokenize_str('{"a":') + [sp_q] * 32 + qwen.tokenize_str('"') + [sp32_q, sp64_q] + qwen.tokenize_str('ok","n":-5,"ok":true}')
    for idx, tid in enumerate(seq_q):
        assert mb.compute_bitmask() == mg.compute_bitmask()
        if idx == len(qwen.tokenize_str('{"a":')):
            m_now = h_qg.active_valid_mask(mg)
            assert m_now[sp32_q] and not m_now[sp64_q]
        if idx == len(qwen.tokenize_str('{"a":')) + 33:
            assert h_qg.active_valid_mask(mg)[sp64_q]
        assert mb.try_consume_tokens([tid]) == 1 and mg.try_consume_tokens([tid]) == 1
    assert mb.compute_bitmask() == mg.compute_bitmask()

    # 2. Gemma-4 normal-budget mask parity (0 diffs with CanonBPE + WhitespaceGuard)
    h_gb = GemmaGrammarHelper(gemma4, schema_rich, whitespace_flexible=True, max_whitespace_run=32, canon_bpe_tier_a=True)
    h_gg = GemmaGrammarHelper(gemma4, schema_rich, whitespace_flexible=True, max_whitespace_run=32, canon_bpe_tier_a=True, max_tokens=256)
    m_gb, m_gg = h_gb.new_matcher(consume_upfront=False), h_gg.new_matcher(consume_upfront=False)
    (sp_g,) = gtok.tokenize_str(" ")
    seq_g = gtok.tokenize_str('{"a":') + [sp_g] * 32 + gtok.tokenize_str('"ok","n":7,"ok":false}')
    for tid in seq_g:
        assert m_gb.compute_bitmask() == m_gg.compute_bitmask()
        assert m_gb.try_consume_tokens([tid]) == 1 and m_gg.try_consume_tokens([tid]) == 1
    assert m_gb.compute_bitmask() == m_gg.compute_bitmask()

    # 3. Exact Gemma-4 (limit=32, R=36) & Qwen3.5 (limit=32, R=37) whitespace-boundary reproducers (0 deadlocks!)
    h_gr = GemmaGrammarHelper(gemma4, closed(a={"type": "string"}), whitespace_flexible=True, max_whitespace_run=32, canon_bpe_tier_a=True, max_tokens=36)
    m_gr = h_gr.new_matcher()
    out_gr = list(h_gr.upfront_ff)
    lg_g = np.full(gtok.vocab_size, -5.0, dtype=np.float32)
    lg_g[sp_g] = 100.0
    for tid in gtok.tokenize_str('{"a":'):
        lg_g[tid] = 50.0
    while len(out_gr) < 36 and not m_gr.is_stopped():
        assert h_gr.active_valid_mask(m_gr).any()
        tid, _ = h_gr.pick_valid_token(m_gr, lg_g, int(np.argmax(lg_g)))
        assert m_gr.try_consume_tokens([tid]) == 1
        out_gr.append(tid)
    assert m_gr.is_accepting() and isinstance(json.loads(gtok.decode_bytes(out_gr))["a"], str)

    h_qr = GrammarHelper(qwen, closed(a={"const": "="}), whitespace_flexible=True, max_whitespace_run=32, max_tokens=37)
    m_qr = h_qr.new_matcher()
    out_qr = list(h_qr.upfront_ff)
    lg_q = np.full(qwen.vocab_size, -5.0, dtype=np.float32)
    lg_q[sp_q] = 100.0
    for tid in qwen.tokenize_str('{"a":'):
        lg_q[tid] = 50.0
    while len(out_qr) < 37 and not m_qr.is_stopped():
        assert h_qr.active_valid_mask(m_qr).any()
        tid, _ = h_qr.pick_valid_token(m_qr, lg_q, int(np.argmax(lg_q)))
        assert m_qr.try_consume_tokens([tid]) == 1
        out_qr.append(tid)
    assert m_qr.is_accepting() and json.loads(qwen.decode_bytes(out_qr))["a"] == "="

    # 4. Cached compile < 5 ms across varying max_tokens
    t0 = time.perf_counter()
    h_q_cached = GrammarHelper(qwen, schema_rich, whitespace_flexible=True, max_whitespace_run=32, max_tokens=128)
    dt_q = (time.perf_counter() - t0) * 1e3
    t1 = time.perf_counter()
    h_g_cached = GemmaGrammarHelper(gemma4, schema_rich, whitespace_flexible=True, max_whitespace_run=32, canon_bpe_tier_a=True, max_tokens=128)
    dt_g = (time.perf_counter() - t1) * 1e3
    assert h_q_cached.budget_guard._graph is h_qg.budget_guard._graph
    assert h_g_cached.budget_guard._graph is h_gg.budget_guard._graph
    assert dt_q < 5.0 and dt_g < 5.0, f"Cached compile too slow: Qwen={dt_q:.2f}ms, Gemma={dt_g:.2f}ms"

    # 5. Real Qwen3.5 'x'*50 fail-open < 1.0 s
    tx0 = time.perf_counter()
    h_x50 = GrammarHelper(qwen, {"type": "string", "enum": ["x" * 50, "y"]}, finite_set_trie=True)
    assert h_x50._finite_matcher is None and (time.perf_counter() - tx0) < 1.0


def test_budget_cache_profile_identity_isolation():
    """Negative control (P1-2): distinct CanonBPEProfile / WhitespaceProfile instances never share cached graphs."""
    from fast_shared.grammar import BudgetClosureGuard, WhitespaceProfile

    t = tokenizer()
    schema = closed(a={"type": "string"})
    # Two multi-byte tokens already in base tokenizer vocabulary: '{"' and '"}'
    (t_open_a,) = t.tokenize_str('{"')
    (t_close,) = t.tokenize_str('"}')

    class _CustomCanonProfile:
        def __init__(self, blocked):
            self.static_blocked_ids = frozenset(blocked)
            self.include_other_valid = False

    p1 = _CustomCanonProfile({t_open_a})
    p2 = _CustomCanonProfile({t_open_a, t_close})
    g1 = BudgetClosureGuard(t, schema, max_tokens=20, canon_bpe_profile=p1, eos_token_id=1)
    g2 = BudgetClosureGuard(t, schema, max_tokens=20, canon_bpe_profile=p2, eos_token_id=1)
    assert g1._graph is not g2._graph
    assert g1._static_blocked == frozenset({t_open_a})
    assert g2._static_blocked == frozenset({t_open_a, t_close})
    assert g2.min_steps_to_accept[g2.start] > g1.min_steps_to_accept[g1.start]
    # Same profile instance across varying max_tokens still hits cache
    g1_hit = BudgetClosureGuard(t, schema, max_tokens=32, canon_bpe_profile=p1, eos_token_id=1)
    assert g1_hit._graph is g1._graph

    # Distinct WhitespaceProfile instances on same (ltok, schema) must not collide
    wp1 = WhitespaceProfile(t)
    wp2 = WhitespaceProfile(t)
    # Artificially mark space token with larger leading_ws on wp2 to verify distinct graph
    (sp_tid,) = t.tokenize_str(" ")
    wp2_leading = wp2.leading_ws.copy()
    wp2_leading[sp_tid] = 99
    wp2_leading.setflags(write=False)
    wp2.leading_ws = wp2_leading
    gw1 = BudgetClosureGuard(t, schema, max_tokens=20, whitespace_flexible=True, ws_profile=wp1, max_whitespace_run=4)
    gw2 = BudgetClosureGuard(t, schema, max_tokens=20, whitespace_flexible=True, ws_profile=wp2, max_whitespace_run=4)
    assert gw1._graph is not gw2._graph
    (brace_tid,) = t.tokenize_str("{")
    s1 = gw1.advance(gw1.start, brace_tid, 20)
    s2 = gw2.advance(gw2.start, brace_tid, 20)
    assert s1 is not None and s2 is not None
    assert gw1.advance(s1, sp_tid, 19) is not None
    assert gw2.advance(s2, sp_tid, 19) is None
    # Same WhitespaceProfile instance across varying max_tokens still hits cache
    gw1_hit = BudgetClosureGuard(t, schema, max_tokens=32, whitespace_flexible=True, ws_profile=wp1, max_whitespace_run=4)
    assert gw1_hit._graph is gw1._graph


def test_grammar_helper_cache_approx_bytes_counts_graph_trie_and_interns():
    """Verify GrammarHelperCache.approx_bytes() counts budget graph + trie payloads and interns identical arrays."""
    t = tokenizer()
    cache = GrammarHelperCache(64)
    # 1. Budget graph NumPy arrays are counted (strictly > mask/k_word/k_bit baseline) and interned across schemas
    for i in range(16):
        sch = closed(**{f"k{i}": {"type": "string"}})
        cache.get_or_compile(t, sch, whitespace_flexible=True, max_whitespace_run=8, max_tokens=24 + i)
    seen_base = set()
    base_only = 0
    seen_graph = set()
    graph_only = 0
    total_graph_refs = 0
    for gh in cache._entries.values():
        for arr in (gh._mask_buf, gh.k_word, gh.k_bit):
            if isinstance(arr, np.ndarray) and id(arr) not in seen_base:
                seen_base.add(id(arr))
                base_only += int(arr.nbytes)
        g = gh.budget_guard._graph
        for m_list in (g.mode_non_ws, g.mode_all_ws):
            for groups in m_list:
                for _, _, (_, arr) in groups:
                    total_graph_refs += 1
                    if id(arr) not in seen_graph:
                        seen_graph.add(id(arr))
                        graph_only += int(arr.nbytes)
    approx = cache.approx_bytes()
    assert graph_only > 0
    assert approx == base_only + graph_only
    # Interning collapses shared string-body/punctuation arrays across 16 schemas
    assert len(seen_graph) < total_graph_refs

    # 2. FiniteSetTrieMatcher _data and _eos are counted in approx_bytes()
    c_trie = GrammarHelperCache(8)
    s_enum = {"type": "string", "enum": [f"val_{i:03d}" for i in range(30)]}
    c_trie.get_or_compile(t, s_enum, finite_set_trie=False)
    b0 = c_trie.approx_bytes()
    gh_tri = c_trie.get_or_compile(t, s_enum, finite_set_trie=True)
    b1 = c_trie.approx_bytes()
    assert gh_tri._finite_matcher is not None
    expected_delta = gh_tri._mask_buf.nbytes + len(gh_tri._finite_matcher._data) + gh_tri._finite_matcher._eos.nbytes
    assert b1 - b0 == expected_delta


def test_budget_cache_detects_in_place_blocked_set_mutation():
    """Negative control: mutating a non-frozenset static_blocked_ids in-place invalidates cached budget graph."""
    from fast_shared.grammar import BudgetClosureGuard

    t = tokenizer()
    schema = closed(a={"type": "string"})
    (t_open_a,) = t.tokenize_str('{"')
    (t_close,) = t.tokenize_str('"}')

    class _MutableCanonProfile:
        def __init__(self, blocked):
            self.static_blocked_ids = set(blocked)
            self.include_other_valid = False

    p = _MutableCanonProfile({t_open_a})
    g1 = BudgetClosureGuard(t, schema, max_tokens=20, canon_bpe_profile=p, eos_token_id=1)
    assert g1._static_blocked == frozenset({t_open_a})
    p.static_blocked_ids.add(t_close)
    g2 = BudgetClosureGuard(t, schema, max_tokens=20, canon_bpe_profile=p, eos_token_id=1)
    assert g2._graph is not g1._graph
    assert g2._static_blocked == frozenset({t_open_a, t_close})
    assert g2.min_steps_to_accept[g2.start] > g1.min_steps_to_accept[g1.start]


def test_finite_set_trie_lazy_callable_avoids_bitmask_rebuild():
    """Verify lazy callable logits_1d on FiniteSetTrieMatcher slices active rows without rebuilding bitmask."""
    t = tokenizer()
    schema = {"type": "string", "enum": [f"opt_{i:02d}" for i in range(25)]}
    h = GrammarHelper(t, schema, finite_set_trie=True)
    assert h._finite_matcher is not None
    m = h.new_matcher(consume_upfront=False)
    (quote_id,) = t.tokenize_str('"')
    assert m.try_consume_tokens([quote_id]) == 1

    rng = np.random.default_rng(99)
    logits = rng.standard_normal(t.vocab_size).astype(np.float32)
    logits[0] = 50.0  # Forbidden token has highest raw logit

    expected_greedy = h.pick_valid_token(m, logits, 0, temperature=0.0)
    expected_sample = h.pick_valid_token(m, logits, 0, temperature=0.7, top_p=0.9, rng=np.random.default_rng(7))

    class _NoMaskTrieWrapper(FiniteSetTrieMatcher):
        def unsafe_compute_mask_ptr(self, ptr: int, nbytes: int) -> None:
            raise AssertionError("Lazy callable FiniteSetTrieMatcher path must not rebuild full bitmask")

    m_guard = _NoMaskTrieWrapper.__new__(_NoMaskTrieWrapper)
    m_guard.__dict__.update(m.__dict__)
    # 1. Lazy callable without active_candidate_logits_fn
    assert h.pick_valid_token(m_guard, lambda: logits, 0, temperature=0.0) == expected_greedy
    assert (
        h.pick_valid_token(m_guard, lambda: logits, 0, temperature=0.7, top_p=0.9, rng=np.random.default_rng(7))
        == expected_sample
    )
    # 2. Lazy callable whose active_candidate_logits_fn declines (returns None)
    assert (
        h.pick_valid_token(m_guard, lambda: logits, 0, temperature=0.0, active_candidate_logits_fn=lambda _ids: None)
        == expected_greedy
    )


def test_engine_wrappers_reject_bool_max_tokens():
    """Verify all 4 engine grammar wrappers reject bool max_tokens instead of coercing True->1 / False->0."""
    from collections import OrderedDict
    import threading
    from types import SimpleNamespace
    from fast_gemma4.engine import FastGemma4Engine
    from fast_gpt_oss.engine import FastGptOssEngine
    from fast_qwen3.engine import FastQwen3Engine
    from fast_qwen4.engine import FastQwen4Engine

    t = tokenizer()

    class _TokWrap:
        eos_token_id = 1
        return_token_id = 1
        vocab_size = t.vocab_size

        def llguidance_tokenizer(self):
            return t

    tw = _TokWrap()
    schema = closed(a={"type": "string"})

    eng_g4 = FastGemma4Engine.__new__(FastGemma4Engine)
    eng_g4.tokenizer = tw
    eng_g4.model = SimpleNamespace(new_to_old=None)
    eng_g4._grammar_cache = OrderedDict()
    eng_g4.canon_bpe_tier_a = False

    eng_oss = FastGptOssEngine.__new__(FastGptOssEngine)
    eng_oss.tokenizer = tw
    eng_oss.model = SimpleNamespace(new_to_old=None)
    eng_oss._grammar_cache = OrderedDict()
    eng_oss._max_grammar_cache = 16

    eng_q3 = FastQwen3Engine.__new__(FastQwen3Engine)
    eng_q3.tokenizer = tw
    eng_q3._new_to_old = None
    eng_q3._grammar_cache = OrderedDict()
    eng_q3._grammar_lock = threading.RLock()

    eng_q4 = FastQwen4Engine.__new__(FastQwen4Engine)
    eng_q4.tokenizer = tw
    eng_q4.new_to_old = None
    eng_q4._grammar_cache = GrammarHelperCache(8)

    for bad in (True, False):
        with pytest.raises(ValueError, match="max_tokens must be an integer or None"):
            eng_g4.get_grammar(schema, max_tokens=bad)
        with pytest.raises(ValueError, match="max_tokens must be an integer or None"):
            eng_oss._get_grammar(schema, max_tokens=bad)
        with pytest.raises(ValueError, match="max_tokens must be an integer or None"):
            eng_q3._get_grammar_helper(schema, whitespace_flexible=True, max_tokens=bad)
        with pytest.raises(ValueError, match="max_tokens must be an integer or None"):
            eng_q4._get_grammar_helper(schema, max_tokens=bad)


def test_fs_q8ww_part_a_single_pass_mask_calls_sparse_dense_and_zero_leaks():
    """Verify mask_calls==1 on >4096 callback, structural dense sparse-word parity, and 0 -1e9/-inf/NaN leaks."""
    import ctypes

    t = tokenizer(8192)
    h = GrammarHelper(t, {"type": "string"})
    rng = np.random.default_rng(123)
    logits = rng.standard_normal(t.vocab_size).astype(np.float32)
    logits[0] = 50.0  # Forbidden token 0 has top-1

    class _CountingStub:
        vocab_size = t.vocab_size

        def __init__(self, allowed_ids: np.ndarray) -> None:
            self.allowed_ids = allowed_ids
            self.allowed_set = set(allowed_ids.tolist())
            self.mask_calls = 0

        def validate_tokens(self, toks):
            return int(all(int(x) in self.allowed_set for x in toks))

        def unsafe_compute_mask_ptr(self, ptr, nbytes):
            self.mask_calls += 1
            arr = np.ctypeslib.as_array((ctypes.c_uint32 * (nbytes // 4)).from_address(ptr))
            arr.fill(0)
            u = self.allowed_ids.astype(np.uint32)
            np.bitwise_or.at(arr, u >> 5, np.uint32(1) << (u & 31))

    for k in (16, 365, 4096, 4097, 5000, 7500):
        allowed_ids = np.arange(1, k + 1, dtype=np.int32)
        expected_best = int(allowed_ids[int(np.argmax(logits[allowed_ids]))])
        # 1. Callback path (accepted) -> mask_calls == 1 even when k > 4096
        stub = _CountingStub(allowed_ids)
        tok_cb, wm_cb = h.pick_valid_token(
            stub, lambda: logits, 0, temperature=0.0, active_candidate_logits_fn=lambda ids: logits[ids]
        )
        assert stub.mask_calls == 1 and tok_cb == expected_best and wm_cb is True
        # 2. Callback path (declined -> returns None) -> STILL mask_calls == 1!
        stub_dec = _CountingStub(allowed_ids)
        tok_dec, wm_dec = h.pick_valid_token(
            stub_dec, lambda: logits, 0, temperature=0.0, active_candidate_logits_fn=lambda _ids: None
        )
        assert stub_dec.mask_calls == 1 and tok_dec == expected_best and wm_dec is True
        # 3. Dense path (greedy + sampling) -> mask_calls == 1 and exact parity
        stub_dn = _CountingStub(allowed_ids)
        tok_dn, wm_dn = h.pick_valid_token(stub_dn, logits, 0, temperature=0.0)
        assert stub_dn.mask_calls == 1 and tok_dn == expected_best and wm_dn is True
        stub_sp = _CountingStub(allowed_ids)
        tok_sp, wm_sp = h.pick_valid_token(
            stub_sp, logits, 0, temperature=0.8, top_p=0.95, rng=np.random.default_rng(7)
        )
        assert stub_sp.mask_calls == 1 and tok_sp in stub_sp.allowed_set and wm_sp is True

    # 4. Zero leaks at -2e9 / -inf / forbidden-NaN across K in {4096, 4097, 5000} (greedy + sampling)
    for k in (4096, 4097, 5000):
        allowed_ids = np.arange(1, k + 1, dtype=np.int32)
        stub = _CountingStub(allowed_ids)
        lg_neg = np.zeros(t.vocab_size, dtype=np.float32)
        lg_neg[allowed_ids] = -2e9
        best_a = int(allowed_ids[k // 2])
        lg_neg[best_a] = -1.5e9
        assert h.pick_valid_token(stub, lg_neg, 0, temperature=0.0) == (best_a, True)
        # All allowed == -inf, forbidden token 0 == 0.0 (greedy AND sampling!)
        lg_inf = np.zeros(t.vocab_size, dtype=np.float32)
        lg_inf[allowed_ids] = -np.inf
        assert h.pick_valid_token(stub, lg_inf, 0, temperature=0.0)[0] in stub.allowed_set
        assert (
            h.pick_valid_token(stub, lg_inf, 0, temperature=0.8, top_p=0.95, rng=np.random.default_rng(11))[0]
            in stub.allowed_set
        )
        assert (
            h.pick_valid_token(stub, lg_inf, 0, temperature=1.0, top_p=1.0, rng=np.random.default_rng(13))[0]
            in stub.allowed_set
        )
        # Forbidden token 0 == NaN while allowed tokens are finite -> selects best allowed token!
        lg_f_nan = logits.copy()
        lg_f_nan[0] = np.nan
        expected_best = int(allowed_ids[int(np.argmax(lg_f_nan[allowed_ids]))])
        assert h.pick_valid_token(stub, lg_f_nan, 0, temperature=0.0) == (expected_best, True)

    # 5. Non-multiple-of-32 identity-prefix pruned vocab (n_act=127) tail-bit isolation & full-vocab fallback
    n_act = 127
    h_pr = GrammarHelper(t, {"type": "string"}, new_to_old=np.arange(n_act, dtype=np.int32))
    # Only token 127 (bit 31 of word 3, strictly OUTSIDE n_act=127!) is allowed
    stub_tail = _CountingStub(np.array([127], dtype=np.int32))
    tok_fb, wm_fb = h_pr.pick_valid_token(
        stub_tail, logits[:n_act], 0, temperature=0.0, fallback_to_full_vocab=True, full_logits_1d=logits
    )
    assert stub_tail.mask_calls == 1 and tok_fb == 127 and wm_fb is True


def test_fs_q8ww_part_b_hygiene_forced_recovery_and_o1_fastpath_synthetic():
    """Verify read-only leading_ws, plain-dict cache eviction, O(1) restrict + forced-token recovery."""
    import threading
    from fast_qwen3.engine import FastQwen3Engine
    from fast_shared.grammar import (
        BudgetClosureGuard,
        CanonBPEGuardedMatcher,
        CanonBPEStaticGuard,
        WhitespaceProfile,
        _has_active_dynamic_guard,
    )

    t = tokenizer()
    # 1. WhitespaceProfile.leading_ws is read-only
    wp = WhitespaceProfile(t)
    assert wp.leading_ws.flags.writeable is False
    with pytest.raises(ValueError, match="read-only"):
        wp.leading_ws[0] = 7

    # 2. FastQwen3Engine plain-dict _grammar_cache > 32 entries evicts cleanly without TypeError
    class _TokWrap:
        eos_token_id = 1
        vocab_size = t.vocab_size

        def llguidance_tokenizer(self):
            return t

    eng = FastQwen3Engine.__new__(FastQwen3Engine)
    eng.tokenizer = _TokWrap()
    eng._new_to_old = None
    eng._grammar_cache = {}  # plain dict (NOT OrderedDict)
    eng._grammar_lock = threading.RLock()
    for i in range(36):
        eng._get_grammar_helper(closed(**{f"k{i}": {"type": "string"}}), whitespace_flexible=False)
    assert len(eng._grammar_cache) == 32

    # 3. Forced-token recovery STILL works when inner_enforces_canon=True AND remaining > max_outgoing_dist
    (tok_open_q,) = t.tokenize_str('{"')
    (tok_lbrace,) = t.tokenize_str("{")

    class _FakeCanonProfile:
        def __init__(self, ltok, blocked):
            self.ltok = ltok
            self.vocab_size = int(ltok.vocab_size)
            self.words = (self.vocab_size + 31) // 32
            used = self.vocab_size % 32
            self.last_word_mask = np.uint32(0xFFFFFFFF if used == 0 else ((1 << used) - 1))
            self.include_other_valid = False
            self.static_blocked_ids = frozenset(blocked)
            bm = np.zeros(self.words, dtype=np.uint32)
            for bid in blocked:
                bm[bid >> 5] |= np.uint32(1 << (bid & 31))
            bm.setflags(write=False)
            self.static_blocked_mask = bm

    prof = _FakeCanonProfile(t, {tok_open_q})
    schema = closed(ab={"type": "string"})
    g_filt = BudgetClosureGuard(t, schema, max_tokens=64, canon_bpe_profile=prof, eos_token_id=1)
    assert 64 > g_filt._max_outgoing_dist[g_filt.start]
    gram = ll.JsonCompiler(separators=(",", ":"), whitespace_flexible=False).compile(json.dumps(schema))
    raw_m = ll.LLMatcher(t, gram)
    wrapped_c = CanonBPEGuardedMatcher(raw_m, CanonBPEStaticGuard(prof, eos_token_id=1, fail_open=False))
    m_bud = BudgetClosureGuardedMatcher(wrapped_c, g_filt, inner_enforces_canon=True)
    # Normal budget: _has_active_dynamic_guard is False while rem > max_outgoing_dist
    assert _has_active_dynamic_guard(m_bud) is False
    words = (t.vocab_size + 31) // 32
    buf = np.zeros(words, dtype=np.uint32)
    m_bud.unsafe_compute_mask_ptr(buf.ctypes.data, buf.nbytes)
    assert ((buf[tok_open_q >> 5] >> (tok_open_q & 31)) & 1) == 0
    assert ((buf[tok_lbrace >> 5] >> (tok_lbrace & 31)) & 1) == 1

    # 4. budget_full_vocab=True with pruned new_to_old allows cold tokens & isolates GrammarHelperCache
    (tok_x,) = t.tokenize_str("x")
    hot_without_x = np.asarray([tid for tid in range(t.vocab_size) if tid != tok_x], dtype=np.int32)
    s_x = closed(ab={"const": "x"})
    with pytest.raises(ValueError, match="Infeasible"):
        GrammarHelper(t, s_x, new_to_old=hot_without_x, max_tokens=32, budget_full_vocab=False)
    h_full = GrammarHelper(t, s_x, new_to_old=hot_without_x, max_tokens=32, budget_full_vocab=True)
    assert h_full.budget_guard is not None and h_full.budget_guard._active is None
    cache = GrammarHelperCache(8)
    hc_pr = cache.get_or_compile(t, TEXT, new_to_old=hot_without_x, max_tokens=32, budget_full_vocab=False)
    hc_fb = cache.get_or_compile(t, TEXT, new_to_old=hot_without_x, max_tokens=32, budget_full_vocab=True)
    assert hc_pr is not hc_fb and hc_pr.budget_guard._active is not None and hc_fb.budget_guard._active is None


def test_fs_q8ww_part_b_real_qwen_gemma_o1_fastpath_and_cold_head(qwen, gemma4):
    """Verify 13/13 Qwen3.5 & 23/23 Gemma-4 O(1) restrict() hits, dynamic-guard bypass, and ColdLMHead UTF-8."""
    from fast_gemma4.grammar import GrammarHelper as GemmaGrammarHelper
    from fast_shared.grammar import _has_active_dynamic_guard

    gtok = gemma4.llguidance_tokenizer()
    schema_rich = closed(a={"type": "string"}, n={"type": "integer"}, ok={"type": "boolean"})

    h_qb = GrammarHelper(qwen, schema_rich, whitespace_flexible=True, max_whitespace_run=32)
    h_qg = GrammarHelper(qwen, schema_rich, whitespace_flexible=True, max_whitespace_run=32, max_tokens=256)
    h_gb = GemmaGrammarHelper(gemma4, schema_rich, whitespace_flexible=True, max_whitespace_run=32, canon_bpe_tier_a=True)
    h_gg = GemmaGrammarHelper(
        gemma4, schema_rich, whitespace_flexible=True, max_whitespace_run=32, canon_bpe_tier_a=True, max_tokens=256
    )

    sample_json = '{"a": "hello world invoice", "n": 12345, "ok": true}'
    for name, h_base, h_bud, tok_ll in (
        ("qwen35", h_qb, h_qg, qwen),
        ("gemma4", h_gb, h_gg, gtok),
    ):
        seq = tok_ll.tokenize_str(sample_json)
        mb = h_base.new_matcher(consume_upfront=False)
        mg = h_bud.new_matcher(consume_upfront=False)
        bg = h_bud.budget_guard
        assert bg is not None
        mask_buf = np.zeros((tok_ll.vocab_size + 31) // 32, dtype=np.uint32)
        o1_hits = 0
        for step, tid in enumerate(seq):
            st = mg._states[-1]
            rem = mg.remaining
            mg._inner.unsafe_compute_mask_ptr(mask_buf.ctypes.data, mask_buf.nbytes)
            ret = bg.restrict(
                mask_buf,
                st,
                rem,
                inner_enforces_ws=mg._inner_enforces_ws,
                inner_enforces_canon=mg._inner_enforces_canon,
            )
            if ret is None:
                o1_hits += 1
            assert _has_active_dynamic_guard(mg) is False, f"{name} dynamic guard unexpectedly active at step {step}"
            assert mb.compute_bitmask() == mg.compute_bitmask(), f"{name} bitmask diff at step {step}"
            assert mb.try_consume_tokens([tid]) == 1 and mg.try_consume_tokens([tid]) == 1
        assert o1_hits == len(seq), f"{name}: expected {len(seq)}/{len(seq)} O(1) hits, got {o1_hits}"
        assert mb.compute_bitmask() == mg.compute_bitmask()

    # ColdLMHead full-vocab budget mode on Qwen3.5 (65K pruned hot_vocab + cold CJK token >= 65536)
    hot_vocab = np.arange(65536, dtype=np.int32)
    cold_tok = None
    cold_char = None
    for tid in range(65536, qwen.vocab_size):
        if qwen.is_special_token(tid):
            continue
        raw = qwen.decode_bytes([tid])
        try:
            s_dec = raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        if len(s_dec) == 1 and ord(s_dec) > 0x4E00 and qwen.tokenize_str(s_dec) == [tid]:
            cold_tok = tid
            cold_char = s_dec
            break
    assert cold_tok is not None and cold_char is not None
    # Under hard-pruned 65K vocab (budget_full_vocab=False), cold_tok is blocked by advance()
    # and tight-budget single-token closure over s_cold is infeasible; budget_full_vocab=True unlocks both.
    h_pruned_str = GrammarHelper(qwen, {"type": "string"}, new_to_old=hot_vocab, max_tokens=64, budget_full_vocab=False)
    m_ps = h_pruned_str.new_matcher(consume_upfront=False)
    (q_id,) = qwen.tokenize_str('"')
    assert m_ps.try_consume_tokens([q_id]) == 1
    assert h_pruned_str.budget_guard.advance(m_ps._states[-1], cold_tok, m_ps.remaining) is None

    s_cold = closed(city={"const": cold_char})
    h_cold_tight = GrammarHelper(qwen, s_cold, new_to_old=hot_vocab, max_tokens=64, budget_full_vocab=True)
    assert h_cold_tight.budget_guard is not None
    min_full = int(h_cold_tight.budget_guard.min_steps_to_accept[h_cold_tight.budget_guard.start])
    with pytest.raises(ValueError, match="Infeasible"):
        GrammarHelper(qwen, s_cold, new_to_old=hot_vocab, max_tokens=min_full, budget_full_vocab=False)
    h_cold = GrammarHelper(qwen, s_cold, new_to_old=hot_vocab, max_tokens=min_full, budget_full_vocab=True)
    assert h_cold.budget_guard is not None
    m_cold = h_cold.new_matcher(consume_upfront=False)
    prefix = qwen.tokenize_str('{"city":"')
    assert m_cold.try_consume_tokens(prefix) == len(prefix)
    assert h_cold.budget_guard.advance(m_cold._states[-1], cold_tok, m_cold.remaining) is not None
    full_logits = np.full(qwen.vocab_size, -10.0, dtype=np.float32)
    full_logits[cold_tok] = 20.0
    picked, was_m = h_cold.pick_valid_token(
        m_cold,
        full_logits[:65536],
        0,
        temperature=0.0,
        fallback_to_full_vocab=True,
        full_logits_1d=full_logits,
    )
    assert picked == cold_tok and was_m is True
    assert m_cold.try_consume_tokens([cold_tok]) == 1


def test_fs_q8ww_part_c_guard_aware_unwrapped_finite_set_trie_all_engines(qwen, gemma4):
    """Verify unwrapped FiniteSetTrieMatcher on default Gemma-4/Qwen3.5/Qwen4/GPT-OSS with 0 parity diffs."""
    from fast_gemma4.grammar import GrammarHelper as GemmaGrammarHelper
    from fast_gpt_oss.grammar import GrammarHelper as GptOssGrammarHelper
    from fast_qwen4.grammar import Qwen4GrammarHelper
    from fast_shared.grammar import WhitespaceGuard, WhitespaceProfile

    enum_schema = {"type": "string", "enum": ["yes", "no", 'x"y', "z\\w", "  spaces  ", "café", "a   b"]}
    gtok = gemma4.llguidance_tokenizer()

    # 1. Default Gemma-4 (canon_bpe_tier_a=True, both fixed and whitespace_flexible=True) keeps unwrapped trie!
    for wf in (False, True):
        h_tri = GemmaGrammarHelper(
            gemma4, enum_schema, whitespace_flexible=wf, max_whitespace_run=32 if wf else 0, canon_bpe_tier_a=True, finite_set_trie=True
        )
        h_ref = GemmaGrammarHelper(
            gemma4, enum_schema, whitespace_flexible=wf, max_whitespace_run=32 if wf else 0, canon_bpe_tier_a=True, finite_set_trie=False
        )
        assert h_tri._finite_matcher is not None
        m_tri = h_tri.new_matcher(consume_upfront=False)
        m_ref = h_ref.new_matcher(consume_upfront=False)
        assert type(m_tri) is FiniteSetTrieMatcher
        assert callable(getattr(type(m_tri), "allowed_token_ids", None))
        # Verify 0 bitmask / ff / pick_valid_token / static-blocked diffs across every literal & byte-split path
        logits = np.random.default_rng(77).standard_normal(gtok.vocab_size).astype(np.float32)
        # Boost a CanonBPE static-blocked token so parity verifies trie rejects it!
        blocked_sample = next(iter(h_tri._canon_bpe_profile.static_blocked_ids))
        logits[blocked_sample] = 999.0
        for lit in _json_literals(enum_schema):
            for seq in (gtok.tokenize_bytes(lit), [gtok.tokenize_bytes(bytes([b]))[0] for b in lit]):
                assert m_tri.reset() and m_ref.reset()
                for tid in seq:
                    assert m_tri.compute_bitmask() == m_ref.compute_bitmask()
                    assert m_tri.compute_ff_tokens() == m_ref.compute_ff_tokens()
                    assert h_tri.pick_valid_token(m_tri, logits, blocked_sample) == h_ref.pick_valid_token(
                        m_ref, logits, blocked_sample
                    )
                    assert m_tri.validate_tokens([blocked_sample]) == 0
                    assert m_tri.try_consume_tokens([tid]) == m_ref.try_consume_tokens([tid]) == 1
                assert m_tri.is_accepting() == m_ref.is_accepting() is True
                assert m_tri.is_stopped() == m_ref.is_stopped() is True
                assert m_tri.compute_bitmask() == m_ref.compute_bitmask()

    # 2. Qwen3.5, Qwen4, GPT-OSS with default max_whitespace_run=32 keep unwrapped FiniteSetTrieMatcher!
    class _QwenTokWrap:
        eos_token_id = 248046
        vocab_size = qwen.vocab_size

        def llguidance_tokenizer(self):
            return qwen

    qtw = _QwenTokWrap()
    for h_tri, h_ref in (
        (
            GrammarHelper(qwen, enum_schema, whitespace_flexible=True, max_whitespace_run=32, finite_set_trie=True),
            GrammarHelper(qwen, enum_schema, whitespace_flexible=True, max_whitespace_run=32, finite_set_trie=False),
        ),
        (
            Qwen4GrammarHelper(qtw, enum_schema, finite_set_trie=True),
            Qwen4GrammarHelper(qtw, enum_schema, finite_set_trie=False),
        ),
        (
            GptOssGrammarHelper(qtw, enum_schema, whitespace_flexible=True, finite_set_trie=True),
            GptOssGrammarHelper(qtw, enum_schema, whitespace_flexible=True, finite_set_trie=False),
        ),
    ):
        assert h_tri._finite_matcher is not None
        m_tri = h_tri.new_matcher(consume_upfront=False)
        m_ref = h_ref.new_matcher(consume_upfront=False)
        assert type(m_tri) is FiniteSetTrieMatcher
        ws_prof = WhitespaceProfile(qwen)
        for lit in _json_literals(enum_schema):
            wg = WhitespaceGuard(1, ws_prof)
            seq = qwen.tokenize_bytes(lit)
            assert m_tri.reset() and m_ref.reset()
            for tid in seq:
                assert not wg.would_exceed(tid)
                assert m_tri.compute_bitmask() == m_ref.compute_bitmask()
                assert m_tri.compute_ff_tokens() == m_ref.compute_ff_tokens()
                assert m_tri.try_consume_tokens([tid]) == m_ref.try_consume_tokens([tid]) == 1
                wg.accept(tid)
            assert m_tri.compute_bitmask() == m_ref.compute_bitmask()

    # 3. Synthetic fail-open: if static_blocked empties a non-terminal state, FiniteSetTrieMatcher fails open cleanly
    t_syn = tokenizer()
    (tok_a,) = t_syn.tokenize_str("a")
    (tok_ab,) = t_syn.tokenize_str("ab")
    (tok_abc,) = t_syn.tokenize_str("abc")
    with pytest.raises(_UnsupportedDFA):
        FiniteSetTrieMatcher(t_syn, ['"abc"'], static_blocked={tok_a, tok_ab, tok_abc})


def test_qwen3_get_grammar_helper_budget_full_vocab_honors_tied_fallback():
    """Verify `FastQwen3Engine._get_grammar_helper` enables `budget_full_vocab` when
    `model.has_full_vocab_fallback` is True even without `_cold_lm_head` (e.g. pruned tied embeddings)."""
    from collections import OrderedDict
    from contextlib import nullcontext
    from types import SimpleNamespace
    from fast_qwen3.engine import FastQwen3Engine

    t = tokenizer()
    schema = closed(a={"type": "string"})
    (tok_open_a,) = t.tokenize_str('{"')
    (tok_close,) = t.tokenize_str('"}')
    (tok_colon,) = t.tokenize_str(":")
    (tok_quote,) = t.tokenize_str('"')
    (tok_a,) = t.tokenize_str("a")
    (tok_x,) = t.tokenize_str("x")
    pruned_ids = np.array(
        sorted({t.eos_token, tok_open_a, tok_close, tok_colon, tok_quote, tok_a, *t.tokenize_str('{"a":"')}),
        dtype=np.int32,
    )
    assert tok_x not in set(pruned_ids.tolist())

    class _TokStub:
        eos_token_id = t.eos_token

        def llguidance_tokenizer(self):
            return t

    eng = FastQwen3Engine.__new__(FastQwen3Engine)
    eng.tokenizer = _TokStub()
    eng._new_to_old = pruned_ids
    eng._grammar_cache = OrderedDict()
    eng._engine_lock = lambda: nullcontext()

    # 1. Pruned tied-embedding model: `_cold_lm_head=None` AND `has_full_vocab_fallback=True`
    eng.model = SimpleNamespace(_cold_lm_head=None, has_full_vocab_fallback=True)
    gh_tied = eng._get_grammar_helper(schema, whitespace_flexible=False, max_tokens=16)
    assert gh_tied.budget_full_vocab is True
    assert gh_tied.budget_guard is not None
    st = gh_tied.budget_guard.start
    for tid in t.tokenize_str('{"a":"'):
        st = gh_tied.budget_guard.advance(st, tid, 16)
        assert st is not None
    assert gh_tied.budget_guard.advance(st, tok_x, 10) is not None

    # 2. Pruned untied model without fallback: `_cold_lm_head=None` AND `has_full_vocab_fallback=False`
    eng.model = SimpleNamespace(_cold_lm_head=None, has_full_vocab_fallback=False)
    gh_pruned = eng._get_grammar_helper(schema, whitespace_flexible=False, max_tokens=16)
    assert gh_pruned is not gh_tied
    assert gh_pruned.budget_full_vocab is False
    assert gh_pruned.budget_guard is not None
    st_p = gh_pruned.budget_guard.start
    for tid in t.tokenize_str('{"a":"'):
        st_p = gh_pruned.budget_guard.advance(st_p, tid, 16)
        assert st_p is not None
    assert gh_pruned.budget_guard.advance(st_p, tok_x, 10) is None



def test_cross_engine_budget_full_vocab_honors_cold_lm_head_and_fallback():
    """Verify FastGptOssEngine, FastQwen4Engine, and FastGemma4Engine honor `_cold_lm_head` /
    `has_full_vocab_fallback` when compiling `BudgetClosureGuard` (`budget_full_vocab=True`),
    so schemas requiring or branching into cold-vocab tokens never fail falsely."""
    from collections import OrderedDict
    from types import SimpleNamespace
    import threading
    from fast_gemma4.engine import FastGemma4Engine
    from fast_gpt_oss.engine import FastGptOssEngine
    from fast_qwen4.engine import FastQwen4Engine

    t = tokenizer()
    # Schema requiring cold token `'z'` and schema with optional branch `'bz'`
    schema_req_cold = closed(a={"const": "z"})
    schema_opt_cold = {"type": "string", "enum": ["a", "bz"]}
    (tok_z,) = t.tokenize_str("z")
    (tok_b,) = t.tokenize_str("b")
    # Build pruned active vocab omitting `'z'`
    base_tokens = set()
    for s in ('{"', '"}', ':', '"', 'a', 'b', 'x', '{"a":"', '{"a": "', ', '):
        base_tokens.update(t.tokenize_str(s))
    base_tokens.add(t.eos_token)
    base_tokens.discard(tok_z)
    pruned_ids = np.array(sorted(base_tokens), dtype=np.int32)
    assert tok_z not in set(pruned_ids.tolist())

    class _TokStub:
        eos_token_id = t.eos_token
        return_token_id = t.eos_token

        def llguidance_tokenizer(self):
            return t

    # 1. FastGptOssEngine._get_grammar
    go_eng = FastGptOssEngine.__new__(FastGptOssEngine)
    go_eng.tokenizer = _TokStub()
    go_eng._grammar_cache = OrderedDict()
    go_eng._max_grammar_cache = 32
    go_eng.model = SimpleNamespace(new_to_old=pruned_ids, _cold_lm_head=object(), has_full_vocab_fallback=False)
    gh_go_cold = go_eng._get_grammar(schema_req_cold, whitespace_flexible=False, max_tokens=16)
    assert gh_go_cold.budget_full_vocab is True and gh_go_cold.budget_guard is not None
    gh_go_opt = go_eng._get_grammar(schema_opt_cold, whitespace_flexible=False, max_tokens=16)
    m_go_opt = gh_go_opt.new_matcher(consume_upfront=True)
    assert bool(m_go_opt.validate_tokens([tok_b])) is True

    go_eng.model = SimpleNamespace(new_to_old=pruned_ids, _cold_lm_head=None, has_full_vocab_fallback=False)
    with pytest.raises(ValueError, match="Infeasible JSON budget"):
        go_eng._get_grammar(schema_req_cold, whitespace_flexible=False, max_tokens=16)
    gh_go_nocold_opt = go_eng._get_grammar(schema_opt_cold, whitespace_flexible=False, max_tokens=16)
    assert gh_go_nocold_opt is not gh_go_opt and gh_go_nocold_opt.budget_full_vocab is False
    assert bool(gh_go_nocold_opt.new_matcher(consume_upfront=True).validate_tokens([tok_b])) is False

    # 2. FastQwen4Engine._get_grammar_helper
    q4_eng = FastQwen4Engine.__new__(FastQwen4Engine)
    q4_eng.tokenizer = _TokStub()
    q4_eng.new_to_old = pruned_ids
    q4_eng._grammar_cache = GrammarHelperCache(32)
    q4_eng.model = SimpleNamespace(_cold_lm_head=object(), has_full_vocab_fallback=False)
    gh_q4_cold = q4_eng._get_grammar_helper(schema_req_cold, whitespace_flexible=False, max_tokens=16)
    assert gh_q4_cold.budget_full_vocab is True and gh_q4_cold.budget_guard is not None
    gh_q4_opt = q4_eng._get_grammar_helper(schema_opt_cold, whitespace_flexible=False, max_tokens=16)
    assert bool(gh_q4_opt.new_matcher(consume_upfront=True).validate_tokens([tok_b])) is True

    q4_eng.model = SimpleNamespace(_cold_lm_head=None, has_full_vocab_fallback=False)
    with pytest.raises(ValueError, match="Infeasible JSON budget"):
        q4_eng._get_grammar_helper(schema_req_cold, whitespace_flexible=False, max_tokens=16)
    gh_q4_nocold_opt = q4_eng._get_grammar_helper(schema_opt_cold, whitespace_flexible=False, max_tokens=16)
    assert gh_q4_nocold_opt is not gh_q4_opt and gh_q4_nocold_opt.budget_full_vocab is False
    assert bool(gh_q4_nocold_opt.new_matcher(consume_upfront=True).validate_tokens([tok_b])) is False

    # 3. FastGemma4Engine.get_grammar
    g4_eng = FastGemma4Engine.__new__(FastGemma4Engine)
    g4_eng.tokenizer = _TokStub()
    g4_eng._grammar_cache = {}
    g4_eng._cache_lock = threading.Lock()
    g4_eng.canon_bpe_tier_a = False
    g4_eng.model = SimpleNamespace(new_to_old=pruned_ids, _cold_lm_head=object(), has_full_vocab_fallback=False)
    gh_g4_cold = g4_eng.get_grammar(schema_req_cold, whitespace_flexible=False, canon_bpe_tier_a=False, max_tokens=16)
    assert gh_g4_cold.budget_full_vocab is True and gh_g4_cold.budget_guard is not None
    gh_g4_opt = g4_eng.get_grammar(schema_opt_cold, whitespace_flexible=False, canon_bpe_tier_a=False, max_tokens=16)
    assert bool(gh_g4_opt.new_matcher(consume_upfront=True).validate_tokens([tok_b])) is True

    g4_eng.model = SimpleNamespace(new_to_old=pruned_ids, _cold_lm_head=None, has_full_vocab_fallback=False)
    with pytest.raises(ValueError, match="Infeasible JSON budget"):
        g4_eng.get_grammar(schema_req_cold, whitespace_flexible=False, canon_bpe_tier_a=False, max_tokens=16)
    gh_g4_nocold_opt = g4_eng.get_grammar(schema_opt_cold, whitespace_flexible=False, canon_bpe_tier_a=False, max_tokens=16)
    assert gh_g4_nocold_opt is not gh_g4_opt and gh_g4_nocold_opt.budget_full_vocab is False
    assert bool(gh_g4_nocold_opt.new_matcher(consume_upfront=True).validate_tokens([tok_b])) is False
