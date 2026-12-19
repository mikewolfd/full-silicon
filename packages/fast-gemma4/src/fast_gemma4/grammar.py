"""Gemma-4 `llguidance` grammar helper with default Tier-A `CanonBPE` guard and `WhitespaceGuard`."""

from __future__ import annotations

from typing import Any

import numpy as np

from fast_shared.grammar import (
    CanonBPEGuard,
    CanonBPEGuardedMatcher,
    CanonBPEProfile,
    CanonBPEStaticGuard,
    DEFAULT_MAX_WHITESPACE_RUN,
    GrammarHelper as _BaseGrammarHelper,
    WhitespaceGuard,
    WhitespaceGuardedMatcher,
    WhitespaceProfile,
    _sample_from_logits,
    get_canon_bpe_profile,
    get_whitespace_profile,
    normalize_json_schema as _normalize_schema,
    sample_unconstrained,
    validate_json_against_schema,
)


class GrammarHelper(_BaseGrammarHelper):
    """Pruned-vocab `llguidance` helper with Tier-A `CanonBPE` guard (`True` by default) and `WhitespaceGuard` (`32`)."""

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
        canon_bpe_tier_a: bool = True,
        unordered_object_keys: bool = False,
        max_tokens: int | None = None,
        finite_set_trie: bool = False,
        budget_full_vocab: bool = False,
        _allow_ws_guard_when_fixed: bool = False,
    ) -> dict[str, Any]:
        return _BaseGrammarHelper._resolve_init_params(
            tokenizer,
            schema,
            new_to_old,
            whitespace_flexible=bool(whitespace_flexible),
            max_whitespace_run=max_whitespace_run,
            eos_token_id=eos_token_id,
            separators=separators if separators is not None else ((",", ": ") if whitespace_flexible is None else (",", ":")),
            canon_bpe_tier_a=canon_bpe_tier_a,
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
        canon_bpe_tier_a: bool = True,
        unordered_object_keys: bool = False,
        max_tokens: int | None = None,
        finite_set_trie: bool = False,
        budget_full_vocab: bool = False,
    ) -> None:
        super().__init__(
            tokenizer,
            schema,
            new_to_old,
            # A fixed space lets Gemma finish the key delimiter before predicting a string value.
            separators=separators if separators is not None else ((",", ": ") if whitespace_flexible is None else (",", ":")),
            whitespace_flexible=bool(whitespace_flexible),
            max_whitespace_run=max_whitespace_run,
            eos_token_id=eos_token_id,
            canon_bpe_tier_a=canon_bpe_tier_a,
            unordered_object_keys=unordered_object_keys,
            max_tokens=max_tokens,
            finite_set_trie=finite_set_trie,
            budget_full_vocab=budget_full_vocab,
        )


def new_doc_matcher(helper: Any, index: int | None = None) -> tuple[Any, str | None]:
    """Open a matcher and identify the JSON layout from its compiler settings."""
    if helper is None:
        return None, None
    by_doc = getattr(helper, "new_matcher_for_doc", None)
    if index is not None and callable(by_doc):
        # A custom dispatcher may substitute a different grammar for this document.
        return by_doc(index), None
    matcher = helper.new_matcher()
    if type(helper) is not GrammarHelper or matcher is None:
        return matcher, None
    if helper.separators == (",", ": ") and helper.whitespace_flexible is False:
        return matcher, "fixed"
    if helper.separators == (",", ":") and type(helper.whitespace_flexible) is bool:
        return matcher, "flexible" if helper.whitespace_flexible else "compact"
    return matcher, None


__all__ = [
    "CanonBPEGuard",
    "CanonBPEGuardedMatcher",
    "CanonBPEProfile",
    "CanonBPEStaticGuard",
    "DEFAULT_MAX_WHITESPACE_RUN",
    "GrammarHelper",
    "WhitespaceGuard",
    "WhitespaceGuardedMatcher",
    "WhitespaceProfile",
    "_normalize_schema",
    "_sample_from_logits",
    "get_canon_bpe_profile",
    "get_whitespace_profile",
    "sample_unconstrained",
    "validate_json_against_schema",
]
