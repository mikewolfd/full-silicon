"""Pure-CPU unit tests for `fs-32g5` unordered-key hybrid `2^k` subset-DFA Lark + `%json` lowering."""

from __future__ import annotations

import copy
import itertools
import json
from typing import Any

import llguidance
import numpy as np
import pytest
from tokenizers import AddedToken, Tokenizer, decoders, pre_tokenizers
from tokenizers.models import BPE

from fast_gemma4.grammar import GrammarHelper as GemmaGrammarHelper
from fast_gpt_oss.grammar import GrammarHelper as GptOssGrammarHelper
from fast_qwen4.grammar import (
    PerDocGrammarHelper as Qwen4PerDocGrammarHelper,
    Qwen4GrammarHelper,
)
from fast_shared.grammar import (
    CanonBPEGuardedMatcher,
    GrammarHelper,
    GrammarHelperCache,
    PerDocGrammarHelper,
    WhitespaceGuardedMatcher,
    ZeroCloneGaaDSpeculativeVerifier,
    consume_tokens_non_poisoning,
    json_schema_to_unordered_lark,
)
from fast_shared.pld_drafter import filter_drafts_with_grammar


class _ByteLevelTok:
    """Self-contained byte-level BPE tokenizer backed by a real `llguidance.LLTokenizer`."""

    def __init__(self) -> None:
        pieces = ["<pad>", "<eos>", "<bos>"] + sorted(pre_tokenizers.ByteLevel.alphabet())
        raw = Tokenizer(BPE(vocab={piece: idx for idx, piece in enumerate(pieces)}, merges=[]))
        raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
        raw.decoder = decoders.ByteLevel()
        raw.add_special_tokens([AddedToken(piece, special=True) for piece in pieces[:3]])
        self._raw = raw
        self.eos_token_id = 1
        self._ltok = llguidance.LLTokenizer(raw.to_str(), eos_token=self.eos_token_id)
        self.vocab_size = int(self._ltok.vocab_size)

    def llguidance_tokenizer(self) -> llguidance.LLTokenizer:
        return self._ltok

    def encode(self, text: str) -> list[int]:
        return [int(t) for t in self._raw.encode(text, add_special_tokens=False).ids]


@pytest.fixture(scope="module")
def tok() -> _ByteLevelTok:
    return _ByteLevelTok()


def _accepts_helper(helper: GrammarHelper, tok: _ByteLevelTok, text: str) -> bool:
    m = llguidance.LLMatcher(helper.ltok, helper.gram)
    if m.is_error():
        return False
    ids = tok.encode(text)
    if not ids:
        return bool(m.is_accepting() and (m.is_stopped() or m.validate_tokens([tok.eos_token_id]) == 1))
    taken = int(m.try_consume_tokens(ids))
    if taken != len(ids):
        return False
    return bool(m.is_accepting() and (m.is_stopped() or m.validate_tokens([tok.eos_token_id]) == 1))


def _uses_lark(helper: GrammarHelper) -> bool:
    return '"lark_grammar":"' in str(helper.gram)


def _obj_schema(keys: list[str], required: list[str] | None = None) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {k: {"type": "integer"} for k in keys},
        "required": list(keys if required is None else required),
        "additionalProperties": False,
    }


def _dumps_ordered(pairs: list[tuple[str, Any]], *, sep: tuple[str, str] = (",", ":")) -> str:
    return "{" + sep[0].join(f"{json.dumps(k, ensure_ascii=False)}{sep[1]}{json.dumps(v, ensure_ascii=False)}" for k, v in pairs) + "}"


def test_default_flag_is_false_and_preserves_ordered_json_compiler(tok: _ByteLevelTok) -> None:
    schema = _obj_schema(["a", "b"])
    gh_default = GrammarHelper(tok, schema)
    assert gh_default.unordered_object_keys is False
    assert not _uses_lark(gh_default)
    assert _accepts_helper(gh_default, tok, '{"a":1,"b":2}')
    assert not _accepts_helper(gh_default, tok, '{"b":2,"a":1}')

    gh_unord = GrammarHelper(tok, schema, unordered_object_keys=True)
    assert gh_unord.unordered_object_keys is True
    assert _uses_lark(gh_unord)
    assert _accepts_helper(gh_unord, tok, '{"a":1,"b":2}')
    assert _accepts_helper(gh_unord, tok, '{"b":2,"a":1}')


@pytest.mark.parametrize("k", [0, 1])
def test_trivial_objects_return_none_and_fall_back_to_json_compiler(tok: _ByteLevelTok, k: int) -> None:
    keys = [f"k{i}" for i in range(k)]
    schema = _obj_schema(keys)
    assert json_schema_to_unordered_lark(schema) is None
    gh = GrammarHelper(tok, schema, unordered_object_keys=True)
    assert not _uses_lark(gh)
    assert _accepts_helper(gh, tok, _dumps_ordered([(key, i) for i, key in enumerate(keys)]))


@pytest.mark.parametrize("k", [2, 3, 4])
def test_exact_once_all_permutations_k2_to_k4(tok: _ByteLevelTok, k: int) -> None:
    keys = [f"k{i}" for i in range(k)]
    schema = _obj_schema(keys)
    gh = GrammarHelper(tok, schema, unordered_object_keys=True)
    assert _uses_lark(gh)

    # Every single permutation accepted.
    for perm in itertools.permutations(keys):
        payload = _dumps_ordered([(key, idx) for idx, key in enumerate(perm)])
        assert _accepts_helper(gh, tok, payload), f"rejected valid permutation: {payload}"
        assert gh.validate_token_sequence(tok.encode(payload))

    # Every single missing-required-key payload rejected (0% acceptance).
    assert not _accepts_helper(gh, tok, "{}")
    for drop_idx in range(k):
        subset = [key for i, key in enumerate(keys) if i != drop_idx]
        for perm in itertools.permutations(subset):
            assert not _accepts_helper(gh, tok, _dumps_ordered([(key, 1) for key in perm]))

    # Every single duplicate-key payload rejected (0% acceptance), even with total entry count == k.
    for dup_key in keys:
        other = [key for key in keys if key != dup_key]
        dup_same_len = [(dup_key, 1), (dup_key, 2)] + [(key, 3) for key in other[:-1]]
        assert not _accepts_helper(gh, tok, _dumps_ordered(dup_same_len))
        dup_extra = [(key, i) for i, key in enumerate(keys)] + [(dup_key, 99)]
        assert not _accepts_helper(gh, tok, _dumps_ordered(dup_extra))
        dup_pair = [(dup_key, 1), (dup_key, 2)]
        assert not _accepts_helper(gh, tok, _dumps_ordered(dup_pair))

    # Unknown key and trailing comma rejected.
    assert not _accepts_helper(gh, tok, _dumps_ordered([(key, 1) for key in keys] + [("extra", 2)]))
    assert not _accepts_helper(gh, tok, _dumps_ordered([(key, 1) for key in keys[:-1]] + [("extra", 2)]))
    assert not _accepts_helper(gh, tok, _dumps_ordered([(key, 1) for key in keys])[:-1] + ",}")


@pytest.mark.parametrize("k", [5, 6])
def test_exact_once_k5_and_k6_orders_duplicates_and_missing(tok: _ByteLevelTok, k: int) -> None:
    # Non-alphabetical schema order so schema / reversed / alpha are all distinct.
    keys = [f"m{i}" if i % 2 == 0 else f"a{i}" for i in range(k)]
    schema = _obj_schema(keys)
    gh = GrammarHelper(tok, schema, unordered_object_keys=True)
    assert _uses_lark(gh)

    for order in (keys, list(reversed(keys)), sorted(keys), sorted(keys, reverse=True)):
        assert _accepts_helper(gh, tok, _dumps_ordered([(key, i) for i, key in enumerate(order)]))

    assert not _accepts_helper(gh, tok, "{}")
    for drop_key in keys:
        subset = [key for key in keys if key != drop_key]
        assert not _accepts_helper(gh, tok, _dumps_ordered([(key, 1) for key in subset]))
        assert not _accepts_helper(gh, tok, _dumps_ordered([(key, 1) for key in subset] + [(subset[0], 2)]))
        assert not _accepts_helper(gh, tok, _dumps_ordered([(key, 1) for key in subset] + [("unknown", 2)]))


def test_optional_keys_exact_once_subsets(tok: _ByteLevelTok) -> None:
    keys = ["a", "b", "c"]
    # Case 1: all optional (req_mask == 0)
    gh_all_opt = GrammarHelper(tok, _obj_schema(keys, required=[]), unordered_object_keys=True)
    assert _uses_lark(gh_all_opt)
    assert _accepts_helper(gh_all_opt, tok, "{}")
    for r in range(1, 4):
        for comb in itertools.combinations(keys, r):
            for perm in itertools.permutations(comb):
                assert _accepts_helper(gh_all_opt, tok, _dumps_ordered([(k, 1) for k in perm]))
    for dup in keys:
        assert not _accepts_helper(gh_all_opt, tok, _dumps_ordered([(dup, 1), (dup, 2)]))

    # Case 2: partial required (only "b" required)
    gh_part = GrammarHelper(tok, _obj_schema(keys, required=["b"]), unordered_object_keys=True)
    for r in range(0, 4):
        for comb in itertools.combinations(keys, r):
            for perm in itertools.permutations(comb):
                expected = "b" in comb
                assert _accepts_helper(gh_part, tok, _dumps_ordered([(k, 1) for k in perm])) is expected
    for dup in keys:
        assert not _accepts_helper(gh_part, tok, _dumps_ordered([("b", 1), (dup, 2), (dup, 3)]))

    # Case 3: k=2 with 0, 1 (first), 1 (second) required (inlined k=2 path)
    for req in ([], ["a"], ["b"], ["a", "b"]):
        gh2 = GrammarHelper(tok, _obj_schema(["a", "b"], required=req), unordered_object_keys=True)
        for pairs in (
            [],
            [("a", 1)],
            [("b", 2)],
            [("a", 1), ("b", 2)],
            [("b", 2), ("a", 1)],
        ):
            present = {k for k, _ in pairs}
            assert _accepts_helper(gh2, tok, _dumps_ordered(pairs)) is set(req).issubset(present)
        assert not _accepts_helper(gh2, tok, '{"a":1,"a":2}')
        assert not _accepts_helper(gh2, tok, '{"b":1,"b":2}')


@pytest.mark.parametrize("k", [7, 10])
def test_bounded_unordered_loop_above_max_exact_keys(tok: _ByteLevelTok, k: int) -> None:
    keys = [f"p{i:02d}" if i % 2 == 0 else f"a{i:02d}" for i in range(k)]
    # With 2 required keys: empty and 1-entry rejected; 2..k entries accepted; k+1 rejected.
    schema = _obj_schema(keys, required=[keys[0], keys[1]])
    gh = GrammarHelper(tok, schema, unordered_object_keys=True)
    assert _uses_lark(gh)

    for order in (keys, list(reversed(keys)), sorted(keys)):
        assert _accepts_helper(gh, tok, _dumps_ordered([(key, i) for i, key in enumerate(order)]))
    assert not _accepts_helper(gh, tok, "{}")
    assert not _accepts_helper(gh, tok, _dumps_ordered([(keys[0], 1)]))
    assert _accepts_helper(gh, tok, _dumps_ordered([(keys[1], 1), (keys[0], 2)]))
    assert not _accepts_helper(gh, tok, _dumps_ordered([(key, i) for i, key in enumerate(keys)] + [(keys[0], 99)]))
    assert not _accepts_helper(gh, tok, _dumps_ordered([(keys[0], 1), ("bogus", 2)]))

    # All optional: empty object accepted, k+1 rejected.
    gh_opt = GrammarHelper(tok, _obj_schema(keys, required=[]), unordered_object_keys=True)
    assert _accepts_helper(gh_opt, tok, "{}")
    assert not _accepts_helper(gh_opt, tok, _dumps_ordered([(key, i) for i, key in enumerate(keys)] + [(keys[0], 0)]))

    # Large k=50 compiles cleanly via bounded loop.
    keys50 = [f"f{i}" for i in range(50)]
    gh50 = GrammarHelper(tok, _obj_schema(keys50, required=[]), unordered_object_keys=True)
    assert _uses_lark(gh50)
    assert _accepts_helper(gh50, tok, _dumps_ordered([(key, i) for i, key in enumerate(reversed(keys50))]))
    assert not _accepts_helper(gh50, tok, _dumps_ordered([(key, i) for i, key in enumerate(keys50)] + [("f0", 1)]))


def test_state_budget_and_parameter_validation(tok: _ByteLevelTok) -> None:
    # 10 functions each with k=6 (64 states) + k=2 envelope (4 states) = 680 states.
    branches = [
        {
            "type": "object",
            "properties": {
                "name": {"const": f"fn_{i}"},
                "arguments": _obj_schema([f"p{j}" for j in range(6)]),
            },
            "required": ["name", "arguments"],
            "additionalProperties": False,
        }
        for i in range(10)
    ]
    schema = {"anyOf": branches}
    assert json_schema_to_unordered_lark(schema, max_total_states=1024) is not None
    assert json_schema_to_unordered_lark(schema, max_total_states=100) is None

    # Default budget (2048) protects against huge schemas (50 * 68 = 3400 > 2048).
    huge = {"anyOf": branches * 5}
    assert json_schema_to_unordered_lark(huge) is None
    gh_huge = GrammarHelper(tok, huge, unordered_object_keys=True)
    assert not _uses_lark(gh_huge)

    # Validation of negative / bool parameters.
    with pytest.raises(ValueError):
        json_schema_to_unordered_lark(schema, max_exact_keys=-1)
    with pytest.raises(ValueError):
        json_schema_to_unordered_lark(schema, max_exact_keys=True)
    with pytest.raises(ValueError):
        json_schema_to_unordered_lark(schema, max_total_states=-1)
    with pytest.raises(ValueError):
        json_schema_to_unordered_lark(schema, max_total_states=False)


def test_nested_tool_calls_array_anyof_and_bounds(tok: _ByteLevelTok) -> None:
    schema = {
        "type": "object",
        "properties": {
            "tool_calls": {
                "type": "array",
                "minItems": 0,
                "maxItems": 2,
                "items": {
                    "anyOf": [
                        {
                            "type": "object",
                            "properties": {
                                "name": {"const": "search"},
                                "arguments": {
                                    "type": "object",
                                    "properties": {
                                        "query": {"type": "string"},
                                        "limit": {"type": "integer"},
                                    },
                                    "required": ["query"],
                                    "additionalProperties": False,
                                },
                            },
                            "required": ["name", "arguments"],
                            "additionalProperties": False,
                        },
                        {
                            "type": "object",
                            "properties": {
                                "name": {"const": "ping"},
                                "arguments": {"type": "object", "properties": {}, "additionalProperties": False},
                            },
                            "required": ["name", "arguments"],
                            "additionalProperties": False,
                        },
                    ]
                },
            }
        },
        "required": ["tool_calls"],
        "additionalProperties": False,
    }
    gh = GrammarHelper(tok, schema, unordered_object_keys=True)
    assert _uses_lark(gh)

    # Abstention (0 calls)
    assert _accepts_helper(gh, tok, '{"tool_calls":[]}')
    # Reversed args AND reversed envelope keys
    assert _accepts_helper(gh, tok, '{"tool_calls":[{"arguments":{"limit":5,"query":"hi"},"name":"search"}]}')
    # Optional arg omitted
    assert _accepts_helper(gh, tok, '{"tool_calls":[{"name":"search","arguments":{"query":"hi"}}]}')
    # 2 calls (maxItems)
    assert _accepts_helper(
        gh,
        tok,
        '{"tool_calls":[{"name":"ping","arguments":{}},{"arguments":{"query":"x"},"name":"search"}]}',
    )
    # 3 calls rejected (> maxItems)
    assert not _accepts_helper(
        gh,
        tok,
        '{"tool_calls":[{"name":"ping","arguments":{}},{"name":"ping","arguments":{}},{"name":"ping","arguments":{}}]}',
    )
    # Wrong args for chosen tool rejected even with reversed envelope
    assert not _accepts_helper(gh, tok, '{"tool_calls":[{"arguments":{"query":"x"},"name":"ping"}]}')
    # Missing required arg rejected
    assert not _accepts_helper(gh, tok, '{"tool_calls":[{"name":"search","arguments":{"limit":5}}]}')

    # Nullable anyOf: object or null
    nullable = {"anyOf": [_obj_schema(["a", "b"]), {"type": "null"}]}
    gh_null = GrammarHelper(tok, nullable, unordered_object_keys=True)
    assert _accepts_helper(gh_null, tok, "null")
    assert _accepts_helper(gh_null, tok, '{"b":2,"a":1}')
    assert not _accepts_helper(gh_null, tok, '{"b":2}')

    # Unbounded array with minItems=2
    arr_unbounded = {"type": "array", "minItems": 2, "items": _obj_schema(["a", "b"])}
    gh_arr = GrammarHelper(tok, arr_unbounded, unordered_object_keys=True)
    assert not _accepts_helper(gh_arr, tok, "[]")
    assert not _accepts_helper(gh_arr, tok, '[{"b":1,"a":2}]')
    assert _accepts_helper(gh_arr, tok, '[{"b":1,"a":2},{"a":3,"b":4},{"b":5,"a":6}]')

    # maxItems=0 and minItems > maxItems return None (fallback)
    assert json_schema_to_unordered_lark({"type": "array", "maxItems": 0, "items": _obj_schema(["a", "b"])}) is None
    assert json_schema_to_unordered_lark({"type": "array", "minItems": 3, "maxItems": 1, "items": _obj_schema(["a", "b"])}) is None


def test_defs_ref_dag_leaf_propagation_and_cycle_fallback(tok: _ByteLevelTok) -> None:
    # Shared non-cyclic DAG $ref (with RFC 6901 escaped name `Addr~1/v`) + unchanged leaf $ref `Color`.
    dag_schema = {
        "$defs": {
            "Addr~1/v": _obj_schema(["city", "zip"]),
            "Color": {"type": "string", "enum": ["red", "blue"]},
            "Unused": {"type": "object", "properties": {"x": {"type": "integer"}}},
        },
        "type": "object",
        "properties": {
            "home": {"$ref": "#/$defs/Addr~01~1v"},
            "work": {"$ref": "#/$defs/Addr~01~1v"},
            "color": {"$ref": "#/$defs/Color"},
        },
        "required": ["home", "work", "color"],
        "additionalProperties": False,
    }
    lark = json_schema_to_unordered_lark(dag_schema)
    assert lark is not None
    assert "Unused" not in lark  # Only reachable definitions are copied into %json leaves.
    gh = GrammarHelper(tok, dag_schema, unordered_object_keys=True)
    assert _uses_lark(gh)
    assert _accepts_helper(
        gh,
        tok,
        '{"color":"red","work":{"zip":2,"city":1},"home":{"city":3,"zip":4}}',
    )
    assert not _accepts_helper(
        gh,
        tok,
        '{"color":"green","work":{"zip":2,"city":1},"home":{"city":3,"zip":4}}',
    )

    # Draft-07 `definitions`
    def_schema = {
        "definitions": {"Pair": _obj_schema(["x", "y"])},
        "$ref": "#/definitions/Pair",
    }
    gh_def = GrammarHelper(tok, def_schema, unordered_object_keys=True)
    assert _uses_lark(gh_def)
    assert _accepts_helper(gh_def, tok, '{"y":1,"x":2}')

    # Direct cyclic $ref safely aborts to None and falls back to JsonCompiler without RecursionError.
    cyclic = {
        "$defs": {
            "Node": {
                "type": "object",
                "properties": {
                    "val": {"type": "integer"},
                    "next": {"anyOf": [{"$ref": "#/$defs/Node"}, {"type": "null"}]},
                },
                "required": ["val", "next"],
                "additionalProperties": False,
            }
        },
        "$ref": "#/$defs/Node",
    }
    assert json_schema_to_unordered_lark(cyclic) is None
    gh_cyc = GrammarHelper(tok, cyclic, unordered_object_keys=True)
    assert not _uses_lark(gh_cyc)
    assert _accepts_helper(gh_cyc, tok, '{"val":1,"next":{"val":2,"next":null}}')

    # Deep nesting > 16 safely aborts to None.
    deep: dict[str, Any] = _obj_schema(["a", "b"])
    for _ in range(18):
        deep = {"type": "object", "properties": {"wrap": deep}, "required": ["wrap"], "additionalProperties": False}
    assert json_schema_to_unordered_lark(deep) is None
    gh_deep = GrammarHelper(tok, deep, unordered_object_keys=True)
    assert not _uses_lark(gh_deep)


def test_special_property_names_and_escaping(tok: _ByteLevelTok) -> None:
    special_pairs = [
        ("a-b", "a.b"),
        ('say"hi"', "back\\slash"),
        ("with space", "line\nbreak"),
        ("tab\there", "café"),
        ("日本語", "emoji🎉"),
        ("$ref", "a\x7fb"),
    ]
    for k1, k2 in special_pairs:
        schema = _obj_schema([k1, k2])
        gh = GrammarHelper(tok, schema, unordered_object_keys=True)
        assert _uses_lark(gh), f"failed to lower keys {(k1, k2)!r}"
        assert _accepts_helper(gh, tok, _dumps_ordered([(k1, 1), (k2, 2)])), f"rejected fwd {(k1, k2)!r}"
        assert _accepts_helper(gh, tok, _dumps_ordered([(k2, 2), (k1, 1)])), f"rejected rev {(k1, k2)!r}"
        assert not _accepts_helper(gh, tok, _dumps_ordered([(k1, 1), (k1, 2)])), f"accepted dup {(k1, k2)!r}"


@pytest.mark.parametrize(
    ("sep", "ws_flex"),
    [
        ((",", ":"), False),
        ((", ", ": "), False),
        ((",", ": "), False),
        ((",", ":"), True),
        ((", ", ": "), True),
    ],
)
def test_whitespace_and_separator_parity_outer_and_leaf(
    tok: _ByteLevelTok,
    sep: tuple[str, str],
    ws_flex: bool,
) -> None:
    # Outer 2-key object is lowered to Lark; inner `meta` is an open object (%json leaf) and `tags` is a %json array leaf.
    schema = {
        "type": "object",
        "properties": {
            "a": {"type": "array", "items": {"type": "integer"}},
            "b": {
                "type": "object",
                "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}},
                "required": ["x", "y"],
                "additionalProperties": True,
            },
        },
        "required": ["a", "b"],
        "additionalProperties": False,
    }
    gh_json = GrammarHelper(tok, schema, separators=sep, whitespace_flexible=ws_flex, unordered_object_keys=False)
    gh_lark = GrammarHelper(tok, schema, separators=sep, whitespace_flexible=ws_flex, unordered_object_keys=True)
    assert not _uses_lark(gh_json)
    assert _uses_lark(gh_lark)

    candidates = [
        '{"a":[1,2],"b":{"x":1,"y":2}}',
        '{"a": [1, 2], "b": {"x": 1, "y": 2}}',
        '{"a": [1,2],"b": {"x": 1,"y": 2}}',
        '{"a":[1,2],"b":{"x": 1, "y": 2}}',
        '{"a": [1, 2], "b": {"x":1,"y":2}}',
        '{ "a" : [ 1 , 2 ] , "b" : { "x" : 1 , "y" : 2 } }',
        '{\n  "a": [1, 2], \n  "b": {\n    "x": 1, \n    "y": 2\n  }\n}',
        '{"a":\n[1,\n2],"b":\t{"x":\n1,"y":\t2}}',
        '{"a":\x0b[1,2],"b":{"x":1,"y":2}}',
    ]
    for text in candidates:
        assert _accepts_helper(gh_lark, tok, text) is _accepts_helper(gh_json, tok, text), (
            f"parity mismatch for sep={sep!r} ws_flex={ws_flex} text={text!r}"
        )

    # Reversed outer order respects the exact same separator/whitespace contract.
    assert _accepts_helper(gh_lark, tok, '{"b":{"x":1,"y":2},"a":[1,2]}') is (sep == (",", ":"))
    assert _accepts_helper(gh_lark, tok, '{"b": {"x": 1, "y": 2}, "a": [1, 2]}') is (
        sep == (", ", ": ") or ws_flex
    )


def test_strict_compact_rejects_spaces_and_flexible_accepts(tok: _ByteLevelTok) -> None:
    schema = _obj_schema(["a", "b"])
    gh_strict = GrammarHelper(tok, schema, separators=(",", ":"), whitespace_flexible=False, unordered_object_keys=True)
    assert _accepts_helper(gh_strict, tok, '{"b":2,"a":1}')
    assert not _accepts_helper(gh_strict, tok, '{"b": 2, "a": 1}')
    assert not _accepts_helper(gh_strict, tok, '{ "b":2,"a":1 }')

    gh_flex = GrammarHelper(tok, schema, separators=(",", ":"), whitespace_flexible=True, unordered_object_keys=True)
    assert _accepts_helper(gh_flex, tok, '{"b":2,"a":1}')
    assert _accepts_helper(gh_flex, tok, '{"b": 2, "a": 1}')
    assert _accepts_helper(gh_flex, tok, '{\n  "b": 2,\n  "a": 1\n}')


@pytest.mark.parametrize(
    "unsupported_schema",
    [
        {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "additionalProperties": True},
        {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}},
        {"oneOf": [_obj_schema(["a", "b"]), _obj_schema(["c", "d"])]},
        {"allOf": [_obj_schema(["a", "b"])]},
        {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "additionalProperties": False, "minProperties": 1},
        {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "additionalProperties": False, "maxProperties": 2},
        {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "additionalProperties": False, "patternProperties": {"^x": {"type": "integer"}}},
        {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "additionalProperties": False, "dependentRequired": {"a": ["b"]}},
        {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "additionalProperties": False, "propertyNames": {"minLength": 1}},
        {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a", "missing"], "additionalProperties": False},
        {"type": "array", "uniqueItems": True, "items": _obj_schema(["a", "b"])},
        {"type": "array", "prefixItems": [_obj_schema(["a", "b"])], "items": _obj_schema(["a", "b"])},
        {"type": "array", "contains": _obj_schema(["a", "b"]), "items": _obj_schema(["a", "b"])},
        {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "additionalProperties": False, "const": {"a": 1, "b": 2}},
    ],
)
def test_unsupported_constructs_return_none_without_relaxing_constraints(
    tok: _ByteLevelTok,
    unsupported_schema: dict[str, Any],
) -> None:
    assert json_schema_to_unordered_lark(unsupported_schema) is None
    try:
        gh_ref = GrammarHelper(tok, unsupported_schema, unordered_object_keys=False)
    except ValueError:
        with pytest.raises(ValueError):
            GrammarHelper(tok, unsupported_schema, unordered_object_keys=True)
    else:
        gh = GrammarHelper(tok, unsupported_schema, unordered_object_keys=True)
        assert not _uses_lark(gh)
        assert gh.gram == gh_ref.gram


def test_overlapping_oneof_and_unsatisfiable_optional_property(tok: _ByteLevelTok) -> None:
    # Overlapping `oneOf` raises the exact same `JsonCompiler` ValueError under both modes.
    bad_oneof = {"oneOf": [{"type": "integer"}, {"type": "number"}]}
    assert json_schema_to_unordered_lark(bad_oneof) is None
    with pytest.raises(ValueError, match="oneOf"):
        GrammarHelper(tok, bad_oneof, unordered_object_keys=False)
    with pytest.raises(ValueError, match="oneOf"):
        GrammarHelper(tok, bad_oneof, unordered_object_keys=True)

    # Disjoint `oneOf` compiles via `JsonCompiler` fallback without relaxing order.
    disjoint = {"oneOf": [_obj_schema(["a", "b"]), _obj_schema(["c", "d"])]}
    gh_dis = GrammarHelper(tok, disjoint, unordered_object_keys=True)
    assert not _uses_lark(gh_dis)
    assert _accepts_helper(gh_dis, tok, '{"a":1,"b":2}')
    assert not _accepts_helper(gh_dis, tok, '{"b":2,"a":1}')

    # Optional property with provably unsatisfiable `type: array` + string-only `enum` (BFCL v3 quirk)
    # is pruned (matching `JsonCompiler`) so the remaining closed keys still lower cleanly.
    bfcl_quirk = {
        "type": "object",
        "properties": {
            "a": {"type": "integer"},
            "b": {"type": "string"},
            "metrics": {"type": "array", "enum": ["temp", "co2"], "items": {"type": "string"}},
        },
        "required": ["a"],
        "additionalProperties": False,
    }
    gh_q = GrammarHelper(tok, bfcl_quirk, unordered_object_keys=True)
    assert _uses_lark(gh_q)
    assert _accepts_helper(gh_q, tok, '{"b":"ok","a":1}')
    assert _accepts_helper(gh_q, tok, '{"a":1}')
    assert not _accepts_helper(gh_q, tok, '{"a":1,"metrics":["temp"]}')

    # If the unsatisfiable property is required, do not drop it — return None for `JsonCompiler`.
    bfcl_req_quirk = dict(bfcl_quirk, required=["a", "metrics"])
    assert json_schema_to_unordered_lark(bfcl_req_quirk) is None


def test_unsupported_child_inside_supported_parent_stays_constrained(tok: _ByteLevelTok) -> None:
    # `inner` has `additionalProperties: true` (must stay %json leaf), while `outer` is a closed 2-key object.
    schema = {
        "type": "object",
        "properties": {
            "inner": {
                "type": "object",
                "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}},
                "required": ["x", "y"],
                "additionalProperties": True,
            },
            "flag": {"type": "boolean"},
        },
        "required": ["inner", "flag"],
        "additionalProperties": False,
    }
    gh = GrammarHelper(tok, schema, unordered_object_keys=True)
    assert _uses_lark(gh)
    assert _accepts_helper(gh, tok, '{"flag":true,"inner":{"x":1,"y":2,"z":3}}')
    assert not _accepts_helper(gh, tok, '{"flag":true,"inner":{"x":1}}')

    # Overlapping `anyOf` branches mixing lowered multi-key Lark objects with `%json` leaves
    # (1-key, 0-key, open object, and overlapping first keys) must never shadow each other in
    # `llguidance` 1.9.1's greedy lexer, even when `arguments` precedes `name`.
    mixed_anyof = {
        "anyOf": [
            {
                "type": "object",
                "properties": {"name": {"const": "multi"}, "arguments": _obj_schema(["x", "y"])},
                "required": ["name", "arguments"],
                "additionalProperties": False,
            },
            {
                "type": "object",
                "properties": {"name": {"const": "single"}, "arguments": _obj_schema(["x"])},
                "required": ["name", "arguments"],
                "additionalProperties": False,
            },
            {
                "type": "object",
                "properties": {"name": {"const": "empty"}, "arguments": _obj_schema([])},
                "required": ["name", "arguments"],
                "additionalProperties": False,
            },
            {
                "type": "object",
                "properties": {
                    "name": {"const": "open"},
                    "arguments": {
                        "type": "object",
                        "properties": {"x": {"type": "integer"}},
                        "required": ["x"],
                        "additionalProperties": True,
                    },
                },
                "required": ["name", "arguments"],
                "additionalProperties": False,
            },
        ]
    }
    gh_mix = GrammarHelper(tok, mixed_anyof, unordered_object_keys=True)
    for payload in (
        '{"arguments":{"y":2,"x":1},"name":"multi"}',
        '{"arguments":{"x":1},"name":"single"}',
        '{"arguments":{},"name":"empty"}',
        '{"arguments":{"x":1,"extra":9},"name":"open"}',
        '{"name":"single","arguments":{"x":1}}',
        '{"name":"empty","arguments":{}}',
    ):
        assert _accepts_helper(gh_mix, tok, payload), f"shadowed anyOf payload: {payload}"
    assert json_schema_to_unordered_lark("{not valid json") is None
    assert json_schema_to_unordered_lark("[]") is None


def test_cache_and_per_doc_isolation_and_subclasses(tok: _ByteLevelTok) -> None:
    schema = _obj_schema(["a", "b"])
    schema2 = _obj_schema(["c", "d"])
    n2o = np.arange(tok.vocab_size, dtype=np.int32)
    cache = GrammarHelperCache(max_entries=32)

    # Omitted and explicit False share one entry; True gets a distinct entry.
    h_def = cache.get_or_compile(tok, schema, n2o)
    h_false = cache.get_or_compile(tok, schema, n2o, unordered_object_keys=False)
    h_true = cache.get_or_compile(tok, schema, n2o, unordered_object_keys=True)
    assert h_def is h_false
    assert h_true is not h_false
    assert not _uses_lark(h_false)
    assert _uses_lark(h_true)

    # All 3 package subclasses forward `unordered_object_keys` cleanly.
    for cls, expected_sep in (
        (GemmaGrammarHelper, (",", ": ")),
        (GptOssGrammarHelper, (",", ": ")),
        (Qwen4GrammarHelper, (", ", ": ")),
    ):
        c_off = cache.get_or_compile(tok, schema, n2o, helper_cls=cls)
        c_on = cache.get_or_compile(tok, schema, n2o, helper_cls=cls, unordered_object_keys=True)
        assert c_off is not c_on
        assert c_off.unordered_object_keys is False
        assert c_on.unordered_object_keys is True
        assert c_on.separators == expected_sep
        assert _uses_lark(c_on)
        rev_payload = _dumps_ordered([("b", 2), ("a", 1)], sep=expected_sep)
        assert not _accepts_helper(c_off, tok, rev_payload)
        assert _accepts_helper(c_on, tok, rev_payload)

        # Direct construction matches cache lookup.
        direct = cls(tok, schema, n2o, unordered_object_keys=True)
        assert direct.unordered_object_keys is True
        assert direct.separators == expected_sep
        assert _accepts_helper(direct, tok, rev_payload)

    # Legacy subclass without `unordered_object_keys` fails closed on True, passes on False/omitted.
    class _LegacyHelper(GrammarHelper):
        def __init__(self, tokenizer: Any, sch: str | dict[str, Any], kept: np.ndarray | None = None) -> None:
            super().__init__(tokenizer, sch, kept)

    leg = cache.get_or_compile(tok, schema, n2o, helper_cls=_LegacyHelper, unordered_object_keys=False)
    assert isinstance(leg, _LegacyHelper)
    with pytest.raises(ValueError, match="unordered_object_keys"):
        cache.get_or_compile(tok, schema, n2o, helper_cls=_LegacyHelper, unordered_object_keys=True)

    # PerDocGrammarHelper.from_schemas (helpers mode) + Qwen4PerDocGrammarHelper.
    pd_off = PerDocGrammarHelper.from_schemas(tok, [schema, schema2], n2o, grammar_cache=cache)
    pd_on = PerDocGrammarHelper.from_schemas(
        tok, [schema, schema2], n2o, grammar_cache=cache, unordered_object_keys=True
    )
    assert pd_off.unordered_object_keys is False
    assert pd_on.unordered_object_keys is True
    assert _uses_lark(pd_on.helper_for_doc(0))
    assert not _uses_lark(pd_off.helper_for_doc(0))

    # Mixed helpers mode MUST NOT collapse unordered=False and unordered=True helpers into one schema group.
    pd_mix = PerDocGrammarHelper([h_false, h_true], sync_ff_with_std=False)
    assert pd_mix.schema_group_for_doc(0) != pd_mix.schema_group_for_doc(1)

    q4_pd = Qwen4PerDocGrammarHelper.from_schemas(tok, [schema], n2o, unordered_object_keys=True)
    assert q4_pd.unordered_object_keys is True
    assert _accepts_helper(q4_pd.helper_for_doc(0), tok, '{"b": 2, "a": 1}')

    # PerDocGrammarHelper keyed mode: shared external `grammar_cache` isolates unordered=False vs True.
    shared_raw_cache: dict[Any, tuple[Any, list[int]]] = {}
    compiled_calls: list[str] = []

    def schema_for_key(key: str) -> str:
        compiled_calls.append(key)
        return json.dumps(schema if key == "s1" else schema2)

    pd_k_off = PerDocGrammarHelper(
        h_false, [0], doc_schema_keys={0: "s1"}, schema_for_key=schema_for_key, grammar_cache=shared_raw_cache
    )
    pd_k_on = PerDocGrammarHelper(
        h_true, [0], doc_schema_keys={0: "s1"}, schema_for_key=schema_for_key, grammar_cache=shared_raw_cache
    )
    g_off, _ = pd_k_off.get_grammar_entry("s1")
    g_on, _ = pd_k_on.get_grammar_entry("s1")
    assert g_off != g_on
    assert compiled_calls == ["s1", "s1"]
    assert "s1" in shared_raw_cache  # Backward-compatible compact ordered cache key preserved.
    m_on = pd_k_on.new_matcher(consume_upfront=False)
    rev_ids = tok.encode('{"b":2,"a":1}')
    assert m_on.try_consume_tokens(rev_ids) == len(rev_ids) and m_on.is_accepting()


def test_guards_zero_clone_gaad_and_non_poisoning(tok: _ByteLevelTok) -> None:
    schema = _obj_schema(["a", "b"])

    # WhitespaceGuardedMatcher + CanonBPEGuardedMatcher
    gh_ws = GrammarHelper(
        tok,
        schema,
        whitespace_flexible=True,
        max_whitespace_run=3,
        canon_bpe_tier_a=True,
        unordered_object_keys=True,
    )
    assert _uses_lark(gh_ws)
    m = gh_ws.new_matcher(consume_upfront=False)
    assert isinstance(m, WhitespaceGuardedMatcher)
    assert isinstance(m._inner, CanonBPEGuardedMatcher)
    ok_ids = tok.encode('{ "b":  2, "a": 1 }')
    assert consume_tokens_non_poisoning(m, ok_ids, allow_guard_fail_open=False, vocab_size=tok.vocab_size)
    assert m.is_accepting()

    # Excessive whitespace run blocked by WhitespaceGuard without poisoning.
    m_ws_lim = gh_ws.new_matcher(consume_upfront=False)
    bad_ws = tok.encode('{    "b":2,"a":1}')
    assert not consume_tokens_non_poisoning(m_ws_lim, bad_ws, allow_guard_fail_open=False, vocab_size=tok.vocab_size)
    assert not m_ws_lim._inner._inner.is_error()
    assert consume_tokens_non_poisoning(m_ws_lim, tok.encode('{"b":2,"a":1}'), vocab_size=tok.vocab_size)
    assert m_ws_lim.is_accepting()

    # Non-poisoning on invalid syntax, duplicate-key token, and out-of-range token IDs.
    gh = GrammarHelper(tok, schema, unordered_object_keys=True)
    m_np = gh.new_matcher(consume_upfront=False)
    assert not consume_tokens_non_poisoning(m_np, [-1], vocab_size=tok.vocab_size)
    assert not consume_tokens_non_poisoning(m_np, [tok.vocab_size + 7], vocab_size=tok.vocab_size)
    assert not consume_tokens_non_poisoning(m_np, tok.encode('{"b":2,"b":3}'), vocab_size=tok.vocab_size)
    assert not consume_tokens_non_poisoning(m_np, tok.encode('{"z":1}'), vocab_size=tok.vocab_size)
    assert not m_np.is_error()
    # Matcher remains at the exact initial state and accepts reversed valid completion.
    assert consume_tokens_non_poisoning(m_np, tok.encode('{"b":2,"a":1}'), vocab_size=tok.vocab_size)
    assert m_np.is_stopped() and m_np.is_accepting()

    # ZeroCloneGaaDSpeculativeVerifier filters drafts without deep_copy() and leaves matcher clean.
    verifier = ZeroCloneGaaDSpeculativeVerifier({tok.eos_token_id}, vocab_size=tok.vocab_size, json_gram=gh)
    m_zc = gh.new_matcher(consume_upfront=False)

    class _NoCloneSpy:
        def __init__(self, inner: Any) -> None:
            self._inner = inner
            self.clones = 0

        def deep_copy(self) -> Any:
            self.clones += 1
            return _NoCloneSpy(self._inner.deep_copy())

        def try_consume_tokens(self, tokens: Any) -> int:
            return int(self._inner.try_consume_tokens(tokens))

        def rollback(self, count: int) -> Any:
            return self._inner.rollback(count)

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

    spy = _NoCloneSpy(m_zc)
    assert consume_tokens_non_poisoning(spy, tok.encode("{"), vocab_size=tok.vocab_size)
    draft = tok.encode('"b":2,"a":1}XYZ')
    kept = verifier.filter_drafts_zero_clone(draft, spy, stop_on_ff=False)
    # `filter_drafts_zero_clone` intentionally stops before the token (`}`) that sets `is_stopped()`.
    assert kept == tok.encode('"b":2,"a":1')
    # And with default `stop_on_ff=True`, it bisimulates `filter_drafts_with_grammar` identically.
    kept_ff = verifier.filter_drafts_zero_clone(draft, spy, stop_on_ff=True)
    ref_ff = filter_drafts_with_grammar(draft, m_zc, {tok.eos_token_id}, json_gram=gh, vocab_size=tok.vocab_size)
    assert kept_ff == ref_ff
    assert spy.clones == 0
    assert not m_zc.is_error()
    # Spy was rolled back cleanly to `{`, so the forward order is still accepted.
    assert consume_tokens_non_poisoning(spy, tok.encode('"a":1,"b":2}'), vocab_size=tok.vocab_size)
    assert spy.is_stopped() and spy.is_accepting()


def _assert_matches_json_compiler(
    tok: _ByteLevelTok,
    schema: dict[str, Any],
    payloads: list[str],
    *,
    separators: tuple[str, str] = (",", ":"),
    whitespace_flexible: bool = False,
) -> None:
    snap = copy.deepcopy(schema)
    try:
        gh_ord = GrammarHelper(
            tok,
            schema,
            separators=separators,
            whitespace_flexible=whitespace_flexible,
            unordered_object_keys=False,
        )
    except ValueError:
        with pytest.raises(ValueError):
            GrammarHelper(
                tok,
                schema,
                separators=separators,
                whitespace_flexible=whitespace_flexible,
                unordered_object_keys=True,
            )
    else:
        gh_un = GrammarHelper(
            tok,
            schema,
            separators=separators,
            whitespace_flexible=whitespace_flexible,
            unordered_object_keys=True,
        )
        for text in payloads:
            assert _accepts_helper(gh_un, tok, text) is _accepts_helper(gh_ord, tok, text), (
                f"parity mismatch for sep={separators!r} ws={whitespace_flexible} text={text!r}"
            )
    assert schema == snap


def test_p1_1_non_defs_ref_aborts_and_payload_or_property_names_do_not(tok: _ByteLevelTok) -> None:
    # 1. Root self-ref `#` inside a closed k=1 leaf (even when root has NO `$defs`/`definitions`).
    self_ref_k1 = {
        "type": "object",
        "properties": {
            "a": {"type": "integer"},
            "b": {
                "type": "object",
                "properties": {"self": {"anyOf": [{"$ref": "#"}, {"type": "null"}]}},
                "required": ["self"],
                "additionalProperties": False,
            },
        },
        "required": ["a", "b"],
        "additionalProperties": False,
    }
    assert json_schema_to_unordered_lark(self_ref_k1) is None
    _assert_matches_json_compiler(
        tok,
        self_ref_k1,
        ['{"a":1,"b":{"self":null}}', '{"a":1,"b":{"self":{"a":2,"b":{"self":null}}}}', '{"a":1,"b":{"self":{"self":null}}}'],
    )

    # 2. Root self-ref `#` hidden inside an open-object leaf (no root `$defs`).
    self_ref_open = {
        "type": "object",
        "properties": {
            "a": {"type": "integer"},
            "b": {"type": "object", "properties": {"self": {"$ref": "#"}}, "additionalProperties": True},
        },
        "required": ["a", "b"],
        "additionalProperties": False,
    }
    assert json_schema_to_unordered_lark(self_ref_open) is None

    # 3. Root self-ref `#` inside a transitively copied `$defs` entry (via unsupported sibling leaf).
    self_ref_transitive = {
        "$defs": {
            "Wrap": {
                "type": "object",
                "properties": {"inner": {"$ref": "#/$defs/Back"}},
                "additionalProperties": True,
            },
            "Back": {
                "type": "object",
                "properties": {"root": {"$ref": "#"}},
                "additionalProperties": True,
            },
        },
        "type": "object",
        "properties": {
            "a": {"type": "integer"},
            "b": {"type": "object", "properties": {"w": {"$ref": "#/$defs/Wrap"}}, "additionalProperties": True},
        },
        "required": ["a", "b"],
        "additionalProperties": False,
    }
    assert json_schema_to_unordered_lark(self_ref_transitive) is None

    # 4. Root self-ref `#` inside an `anyOf` leaf branch (with no root `$defs`).
    self_ref_anyof = {
        "type": "object",
        "properties": {
            "a": {"type": "integer"},
            "b": {"anyOf": [{"$ref": "#"}, {"type": "null"}]},
        },
        "required": ["a", "b"],
        "additionalProperties": False,
    }
    assert json_schema_to_unordered_lark(self_ref_anyof) is None
    _assert_matches_json_compiler(
        tok,
        self_ref_anyof,
        ['{"a":1,"b":null}', '{"a":1,"b":{"a":2,"b":null}}'],
    )

    # 5. Shadowed non-`$defs` pointer `#/properties/a` (both direct and inside an open leaf).
    ptr_direct = {
        "type": "object",
        "properties": {"a": {"type": "integer"}, "b": {"$ref": "#/properties/a"}},
        "required": ["a", "b"],
        "additionalProperties": False,
    }
    assert json_schema_to_unordered_lark(ptr_direct) is None
    _assert_matches_json_compiler(tok, ptr_direct, ['{"a":1,"b":2}', '{"a":1,"b":"x"}'])

    ptr_in_leaf = {
        "type": "object",
        "properties": {
            "a": {"type": "integer"},
            "b": {"type": "object", "properties": {"x": {"$ref": "#/properties/a"}}, "additionalProperties": True},
        },
        "required": ["a", "b"],
        "additionalProperties": False,
    }
    assert json_schema_to_unordered_lark(ptr_in_leaf) is None

    # 6. Multi-segment pointer `#/$defs/A/properties/sub` (P3-2): sibling `#` in `A` aborts,
    # while sibling `#/definitions/B` in `A` is transitively copied into the leaf!
    multi_seg_bad = {
        "$defs": {
            "A": {
                "type": "object",
                "properties": {"sub": {"type": "string"}, "bad": {"$ref": "#"}},
                "additionalProperties": True,
            }
        },
        "type": "object",
        "properties": {"a": {"$ref": "#/$defs/A/properties/sub"}, "b": {"type": "integer"}},
        "required": ["a", "b"],
        "additionalProperties": False,
    }
    assert json_schema_to_unordered_lark(multi_seg_bad) is None

    multi_seg_ok = {
        "$defs": {
            "A": {
                "type": "object",
                "properties": {
                    "sub": {"type": "object", "properties": {"x": {"$ref": "#/definitions/B"}}, "additionalProperties": True}
                },
            }
        },
        "definitions": {"B": {"type": "integer"}},
        "type": "object",
        "properties": {"a": {"$ref": "#/$defs/A/properties/sub"}, "b": {"type": "integer"}},
        "required": ["a", "b"],
        "additionalProperties": False,
    }
    gh_ms = GrammarHelper(tok, multi_seg_ok, unordered_object_keys=True)
    assert _uses_lark(gh_ms)
    assert _accepts_helper(gh_ms, tok, '{"b":2,"a":{"x":1}}')

    # 7. External URI `$ref` aborts cleanly.
    ext_ref = {
        "type": "object",
        "properties": {"a": {"type": "integer"}, "b": {"$ref": "https://example.com/other.json"}},
        "required": ["a", "b"],
        "additionalProperties": False,
    }
    assert json_schema_to_unordered_lark(ext_ref) is None

    # 8. Positive controls: literal `const: {"$ref": "#"}`, `enum`, `default`, `examples`,
    # `dependentRequired`, and a property literally named `"$ref"` (or `"$defs"`/`"$id"`) do NOT abort!
    literal_const_ref = {
        "type": "object",
        "properties": {
            "a": {"const": {"$ref": "#"}},
            "b": {
                "type": "object",
                "properties": {
                    "$ref": {"type": "string"},
                    "$defs": {"type": "integer"},
                    "$id": {"type": "boolean"},
                },
                "dependentRequired": {"$ref": ["$defs"]},
                "default": {"$ref": "#/properties/a"},
                "examples": [{"$ref": "ok", "$defs": 1}],
                "enum": [{"$ref": "#"}],
                "additionalProperties": True,
            },
        },
        "required": ["a"],
        "additionalProperties": False,
    }
    lark_ok = json_schema_to_unordered_lark(literal_const_ref)
    assert lark_ok is not None

    prop_named_ref = {
        "type": "object",
        "properties": {
            "$ref": {"type": "string"},
            "other": {"type": "integer"},
        },
        "required": ["$ref", "other"],
        "additionalProperties": False,
    }
    gh_pr = GrammarHelper(tok, prop_named_ref, unordered_object_keys=True)
    assert _uses_lark(gh_pr)
    assert _accepts_helper(gh_pr, tok, '{"other":2,"$ref":"ok"}')


def test_p1_2_nested_defs_and_definitions_shadowing_abort(tok: _ByteLevelTok) -> None:
    # Nested `$defs` shadowing root `$defs`
    shadow_defs = {
        "$defs": {"T": {"type": "integer"}},
        "type": "object",
        "properties": {
            "a": {
                "$defs": {"T": {"type": "string"}},
                "type": "object",
                "properties": {"v": {"$ref": "#/$defs/T"}},
                "required": ["v"],
                "additionalProperties": False,
            },
            "b": {"$ref": "#/$defs/T"},
        },
        "required": ["a", "b"],
        "additionalProperties": False,
    }
    assert json_schema_to_unordered_lark(shadow_defs) is None
    _assert_matches_json_compiler(tok, shadow_defs, ['{"a":{"v":1},"b":2}', '{"a":{"v":"s"},"b":2}'])

    # Nested `definitions` shadowing root `definitions`
    shadow_definitions = {
        "definitions": {"T": {"type": "integer"}},
        "type": "object",
        "properties": {
            "a": {
                "definitions": {"T": {"type": "string"}},
                "$ref": "#/definitions/T",
            },
            "b": {"type": "integer"},
        },
        "required": ["a", "b"],
        "additionalProperties": False,
    }
    assert json_schema_to_unordered_lark(shadow_definitions) is None
    _assert_matches_json_compiler(tok, shadow_definitions, ['{"a":1,"b":2}', '{"a":"s","b":2}'])

    # Unscoped nested `$defs` with no root `$defs` (both directly on child and buried inside open leaf)
    unscoped_defs = {
        "type": "object",
        "properties": {
            "a": {
                "$defs": {"Local": {"type": "string"}},
                "type": "object",
                "properties": {"v": {"type": "string"}},
                "additionalProperties": False,
            },
            "b": {"type": "integer"},
        },
        "required": ["a", "b"],
        "additionalProperties": False,
    }
    assert json_schema_to_unordered_lark(unscoped_defs) is None
    _assert_matches_json_compiler(tok, unscoped_defs, ['{"a":{"v":"ok"},"b":1}'])

    buried_defs = {
        "type": "object",
        "properties": {
            "a": {
                "type": "object",
                "additionalProperties": True,
                "properties": {"inner": {"$defs": {"X": {"type": "integer"}}, "type": "string"}},
            },
            "b": {"type": "integer"},
        },
        "required": ["a", "b"],
        "additionalProperties": False,
    }
    assert json_schema_to_unordered_lark(buried_defs) is None


def test_p1_3_nested_x_guidance_not_promoted_to_leaf_root(tok: _ByteLevelTok) -> None:
    # 1. `coerce_one_of: True` on nested leaf must NOT be promoted; both modes raise ValueError.
    sch_coerce = {
        "type": "object",
        "properties": {
            "a": {
                "oneOf": [{"type": "integer"}, {"type": "number"}],
                "x-guidance": {"coerce_one_of": True},
            },
            "b": {"type": "integer"},
        },
        "required": ["a", "b"],
        "additionalProperties": False,
    }
    snap = copy.deepcopy(sch_coerce)
    with pytest.raises(ValueError, match="oneOf"):
        GrammarHelper(tok, sch_coerce, unordered_object_keys=False)
    with pytest.raises(ValueError, match="oneOf"):
        GrammarHelper(tok, sch_coerce, unordered_object_keys=True)
    assert sch_coerce == snap

    # 2. `whitespace_pattern` on nested array leaf must NOT override outer `whitespace_flexible=True`.
    sch_wp = {
        "type": "object",
        "properties": {
            "a": {
                "type": "array",
                "items": {"type": "integer"},
                "x-guidance": {"whitespace_pattern": " "},
            },
            "b": {"type": "integer"},
        },
        "required": ["a", "b"],
        "additionalProperties": False,
    }
    _assert_matches_json_compiler(
        tok,
        sch_wp,
        ['{"a":[1,2],"b":1}', '{"a":[\n1,\t2],"b":1}'],
        whitespace_flexible=True,
    )
    lark_wp = json_schema_to_unordered_lark(sch_wp, whitespace_flexible=True)
    assert lark_wp is not None and "whitespace_pattern" not in lark_wp

    # 3. `json_allow_general_unicode_escapes` on nested string leaf must NOT be promoted.
    sch_uni = {
        "type": "object",
        "properties": {
            "a": {"type": "string", "x-guidance": {"json_allow_general_unicode_escapes": True}},
            "b": {"type": "integer"},
        },
        "required": ["a", "b"],
        "additionalProperties": False,
    }
    _assert_matches_json_compiler(tok, sch_uni, ['{"a":"ok","b":1}', '{"a":"\\u00e9","b":1}'])
    lark_uni = json_schema_to_unordered_lark(sch_uni)
    assert lark_uni is not None and "json_allow_general_unicode_escapes" not in lark_uni

    # 4. `json_allowed_escapes` on nested string leaf must NOT be promoted.
    sch_esc = {
        "type": "object",
        "properties": {
            "a": {"type": "string", "x-guidance": {"json_allowed_escapes": "n"}},
            "b": {"type": "integer"},
        },
        "required": ["a", "b"],
        "additionalProperties": False,
    }
    _assert_matches_json_compiler(tok, sch_esc, ['{"a":"\\n","b":1}', '{"a":"\\t","b":1}'])
    lark_esc = json_schema_to_unordered_lark(sch_esc)
    assert lark_esc is not None and "json_allowed_escapes" not in lark_esc


def test_p2_1_root_vs_nested_id_and_vocabulary(tok: _ByteLevelTok) -> None:
    # Root `$id`, `$schema`, and `$vocabulary` still lower normally.
    root_scoped = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "https://example.com/root.json",
        "$vocabulary": {"https://json-schema.org/draft/2020-12/vocab/core": True},
        "type": "object",
        "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
        "required": ["a", "b"],
        "additionalProperties": False,
    }
    gh_root = GrammarHelper(tok, root_scoped, unordered_object_keys=True)
    assert _uses_lark(gh_root)
    assert _accepts_helper(gh_root, tok, '{"b":2,"a":1}')

    # Non-root `$id` on a lowered child object returns None and matches JsonCompiler.
    nested_id_obj = {
        "type": "object",
        "properties": {
            "a": {
                "$id": "https://example.com/sub.json",
                "type": "object",
                "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}},
                "required": ["x", "y"],
                "additionalProperties": False,
            },
            "b": {"type": "integer"},
        },
        "required": ["a", "b"],
        "additionalProperties": False,
    }
    assert json_schema_to_unordered_lark(nested_id_obj) is None
    _assert_matches_json_compiler(tok, nested_id_obj, ['{"a":{"x":1,"y":2},"b":3}', '{"b":3,"a":{"y":2,"x":1}}'])

    # Non-root `$id` / `$vocabulary` / `$anchor` / `$dynamicAnchor` on a primitive leaf or inside an open leaf.
    for kw, val in (
        ("$id", "https://example.com/leaf.json"),
        ("$vocabulary", {}),
        ("$anchor", "my_anchor"),
        ("$dynamicAnchor", "my_dyn"),
    ):
        nested_leaf = {
            "type": "object",
            "properties": {"a": {"type": "string", kw: val}, "b": {"type": "integer"}},
            "required": ["a", "b"],
            "additionalProperties": False,
        }
        assert json_schema_to_unordered_lark(nested_leaf) is None

        nested_const = {
            "type": "object",
            "properties": {"a": {"const": "ok", kw: val}, "b": {"type": "integer"}},
            "required": ["a", "b"],
            "additionalProperties": False,
        }
        assert json_schema_to_unordered_lark(nested_const) is None

        buried_leaf = {
            "type": "object",
            "properties": {
                "a": {"type": "object", "additionalProperties": True, "properties": {"s": {"type": "string", kw: val}}},
                "b": {"type": "integer"},
            },
            "required": ["a", "b"],
            "additionalProperties": False,
        }
        assert json_schema_to_unordered_lark(buried_leaf) is None


def test_p2_2_regex_meta_separators_float_params_and_nonfinite_numbers(tok: _ByteLevelTok) -> None:
    schema = _obj_schema(["a", "b"])

    # Separators with regex metacharacters return None and fall back cleanly to JsonCompiler.
    for bad_sep in ((", ?", ": ?"), (",.", ":."), (",'", ":\\"), (",*", ":"), (",", ":+"), (",|", ":")):
        assert json_schema_to_unordered_lark(schema, item_separator=bad_sep[0], key_separator=bad_sep[1]) is None
    gh_fb = GrammarHelper(tok, schema, separators=(", ?", ": ?"), whitespace_flexible=False, unordered_object_keys=True)
    assert not _uses_lark(gh_fb)
    _assert_matches_json_compiler(
        tok,
        schema,
        ['{"a":1,"b":2}', '{"a": 1, "b": 2}', '{"a": ?1, ?"b": ?2}'],
        separators=(", ?", ": ?"),
        whitespace_flexible=False,
    )

    # All 4 standard separators continue to lower cleanly.
    for std_sep in ((",", ":"), (", ", ": "), (",", ": "), (", ", ":")):
        assert json_schema_to_unordered_lark(schema, item_separator=std_sep[0], key_separator=std_sep[1]) is not None

    # Float `max_exact_keys` / `max_total_states` rejected (no silent truncation).
    with pytest.raises(ValueError):
        json_schema_to_unordered_lark(schema, max_exact_keys=2.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        json_schema_to_unordered_lark(schema, max_total_states=10.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        json_schema_to_unordered_lark(schema, max_exact_keys="2")  # type: ignore[arg-type]

    # `NaN` / `Inf` in schema (both in leaf constraints, stripped annotations, and JSON string) safely return None.
    for bad_num in (float("nan"), float("inf"), float("-inf")):
        for prop_key in ("minimum", "const", "default"):
            sch_nf = {
                "type": "object",
                "properties": {"a": {"type": "number", prop_key: bad_num}, "b": {"type": "integer"}},
                "required": ["a", "b"],
                "additionalProperties": False,
            }
            assert json_schema_to_unordered_lark(sch_nf) is None
        sch_enum_nf = {
            "type": "object",
            "properties": {"a": {"type": "number", "enum": [1, bad_num]}, "b": {"type": "integer"}},
            "required": ["a", "b"],
            "additionalProperties": False,
        }
        assert json_schema_to_unordered_lark(sch_enum_nf) is None
        sch_root_def_nf = dict(schema, default={"a": bad_num, "b": 1})
        assert json_schema_to_unordered_lark(sch_root_def_nf) is None

    assert json_schema_to_unordered_lark(
        '{"type":"object","properties":{"a":{"type":"number","minimum":NaN},"b":{"type":"integer"}},"additionalProperties":false}'
    ) is None
