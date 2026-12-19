"""`fast-gpt-oss` `llguidance` grammar helper with spaced JSON default and runtime `WhitespaceGuard`."""

from __future__ import annotations

from typing import Any

import numpy as np

from fast_shared.grammar import (
    DEFAULT_MAX_WHITESPACE_RUN,
    GrammarHelper as _BaseGrammarHelper,
    WhitespaceGuard,
    WhitespaceGuardedMatcher,
    WhitespaceProfile,
    _sample_from_logits,
    get_whitespace_profile,
    normalize_json_schema as _normalize_schema,
    sample_unconstrained,
    validate_json_against_schema,
)


class GrammarHelper(_BaseGrammarHelper):
    """Pruned-vocab `llguidance` helper with a space after JSON colons by default."""

    @classmethod
    def _resolve_init_params(
        cls,
        tokenizer: Any,
        schema: str | dict[str, Any],
        new_to_old: np.ndarray | None = None,
        *,
        whitespace_flexible: bool | None = None,
        max_whitespace_run: int | None = None,
        eos_token_id: int | None = None,
        separators: tuple[str, str] | None = None,
        canon_bpe_tier_a: bool = False,
        unordered_object_keys: bool = False,
        max_tokens: int | None = None,
        finite_set_trie: bool = False,
        budget_full_vocab: bool = False,
        _allow_ws_guard_when_fixed: bool = False,
    ) -> dict[str, Any]:
        if bool(canon_bpe_tier_a):
            raise ValueError("canon_bpe_tier_a=True is strictly Gemma-4-only (Row 190); unsupported by fast-gpt-oss")
        return _BaseGrammarHelper._resolve_init_params(
            tokenizer,
            schema,
            new_to_old,
            whitespace_flexible=bool(whitespace_flexible),
            max_whitespace_run=max_whitespace_run,
            eos_token_id=eos_token_id,
            separators=separators if separators is not None else ((",", ": ") if whitespace_flexible is None else (",", ":")),
            canon_bpe_tier_a=False,
            unordered_object_keys=unordered_object_keys,
            max_tokens=max_tokens,
            finite_set_trie=finite_set_trie,
            budget_full_vocab=budget_full_vocab,
        )

    def __init__(
        self,
        tokenizer: Any,
        schema: str | dict[str, Any],
        new_to_old: np.ndarray | None = None,
        *,
        whitespace_flexible: bool | None = None,
        max_whitespace_run: int | None = None,
        eos_token_id: int | None = None,
        separators: tuple[str, str] | None = None,
        canon_bpe_tier_a: bool = False,
        unordered_object_keys: bool = False,
        max_tokens: int | None = None,
        finite_set_trie: bool = False,
        budget_full_vocab: bool = False,
    ) -> None:
        if bool(canon_bpe_tier_a):
            raise ValueError("canon_bpe_tier_a=True is strictly Gemma-4-only (Row 190); unsupported by fast-gpt-oss")
        super().__init__(
            tokenizer,
            schema,
            new_to_old,
            separators=separators if separators is not None else ((",", ": ") if whitespace_flexible is None else (",", ":")),
            whitespace_flexible=bool(whitespace_flexible),
            max_whitespace_run=max_whitespace_run,
            eos_token_id=eos_token_id,
            canon_bpe_tier_a=False,
            unordered_object_keys=unordered_object_keys,
            max_tokens=max_tokens,
            finite_set_trie=finite_set_trie,
            budget_full_vocab=budget_full_vocab,
        )


__all__ = [
    "DEFAULT_MAX_WHITESPACE_RUN",
    "GrammarHelper",
    "WhitespaceGuard",
    "WhitespaceGuardedMatcher",
    "WhitespaceProfile",
    "_normalize_schema",
    "_sample_from_logits",
    "get_whitespace_profile",
    "sample_unconstrained",
    "validate_json_against_schema",
]
