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

    def __init__(
        self,
        tokenizer: Any,
        schema: str | dict[str, Any],
        new_to_old: np.ndarray | None = None,
        *,
        whitespace_flexible: bool | None = None,
        max_whitespace_run: int | None = None,
        eos_token_id: int | None = None,
        canon_bpe_tier_a: bool = True,
    ) -> None:
        super().__init__(
            tokenizer,
            schema,
            new_to_old,
            # A fixed space lets Gemma finish the key delimiter before predicting a string value.
            separators=(",", ": ") if whitespace_flexible is None else (",", ":"),
            whitespace_flexible=bool(whitespace_flexible),
            eos_token_id=eos_token_id,
            canon_bpe_tier_a=canon_bpe_tier_a,
        )
        self.whitespace_flexible = bool(whitespace_flexible)
        if not self.whitespace_flexible:
            self.max_whitespace_run = 0
        elif max_whitespace_run is None:
            self.max_whitespace_run = DEFAULT_MAX_WHITESPACE_RUN
        else:
            if int(max_whitespace_run) < 0:
                raise ValueError(f"max_whitespace_run must be >= 0 (0 disables), got {max_whitespace_run}")
            self.max_whitespace_run = int(max_whitespace_run)
        self._ws_profile: WhitespaceProfile | None = (
            get_whitespace_profile(self.ltok) if self.max_whitespace_run > 0 else None
        )

    def new_matcher(self, *, consume_upfront: bool = True):
        m: Any = self._llguidance.LLMatcher(self.ltok, self.gram)
        if self._canon_bpe_profile is not None:
            m = CanonBPEGuardedMatcher(
                m,
                CanonBPEStaticGuard(self._canon_bpe_profile, eos_token_id=self.eos_token_id),
                enforce_dynamic=False,
            )
        if self._ws_profile is not None and self.max_whitespace_run > 0:
            m = WhitespaceGuardedMatcher(m, WhitespaceGuard(self.max_whitespace_run, self._ws_profile))
        if consume_upfront and self.upfront_ff:
            m.consume_tokens(self.upfront_ff)
        return m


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
