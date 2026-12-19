"""Qwen4 JSON generation with shared grammar masking and whitespace tracking."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from fast_shared.grammar import (
    DEFAULT_MAX_WHITESPACE_RUN,
    GrammarHelper,
    GrammarHelperCache,
    PerDocGrammarHelper as _BasePerDocGrammarHelper,
    SyncMatcher,
    WhitespaceGuard,
    WhitespaceGuardedMatcher,
    WhitespaceProfile,
    compute_rolling_doc_order,
    get_whitespace_profile,
    normalize_json_schema,
)

from .tokenizer import EOS_TOKEN_ID


class Qwen4GrammarHelper(GrammarHelper):
    """Default to spaced JSON (`", "`, `": "`) and the Qwen4 chat stop token."""

    @classmethod
    def _resolve_init_params(
        cls,
        tokenizer: Any,
        schema: str | dict[str, Any],
        new_to_old: np.ndarray | None = None,
        *,
        whitespace_flexible: bool | None = None,
        max_whitespace_run: int | None = DEFAULT_MAX_WHITESPACE_RUN,
        eos_token_id: int | None = None,
        separators: tuple[str, str] | None = None,
        unordered_object_keys: bool = False,
        max_tokens: int | None = None,
        finite_set_trie: bool = False,
        budget_full_vocab: bool = False,
        _allow_ws_guard_when_fixed: bool = False,
        **extra: Any,
    ) -> dict[str, Any]:
        eff_eos = (
            eos_token_id
            if eos_token_id is not None
            else getattr(tokenizer, "eos_token_id", getattr(tokenizer, "eos_token", EOS_TOKEN_ID))
        )
        eff_sep = separators if separators is not None else ((", ", ": ") if whitespace_flexible is None else (",", ":"))
        eff_max_ws = DEFAULT_MAX_WHITESPACE_RUN if max_whitespace_run is None else int(max_whitespace_run)
        if eff_max_ws < 0:
            raise ValueError("max_whitespace_run must be nonnegative")
        return GrammarHelper._resolve_init_params(
            tokenizer,
            schema,
            new_to_old,
            whitespace_flexible=whitespace_flexible,
            max_whitespace_run=eff_max_ws,
            eos_token_id=eff_eos,
            separators=eff_sep,
            unordered_object_keys=unordered_object_keys,
            max_tokens=max_tokens,
            finite_set_trie=finite_set_trie,
            budget_full_vocab=budget_full_vocab,
            _allow_ws_guard_when_fixed=(whitespace_flexible is not False),
            **extra,
        )

    def __init__(
        self,
        tokenizer: Any,
        schema: str | dict[str, Any],
        new_to_old: np.ndarray | None = None,
        *,
        whitespace_flexible: bool | None = None,
        max_whitespace_run: int | None = DEFAULT_MAX_WHITESPACE_RUN,
        eos_token_id: int | None = None,
        separators: tuple[str, str] | None = None,
        unordered_object_keys: bool = False,
        max_tokens: int | None = None,
        finite_set_trie: bool = False,
        budget_full_vocab: bool = False,
    ) -> None:
        eff_max_ws = DEFAULT_MAX_WHITESPACE_RUN if max_whitespace_run is None else int(max_whitespace_run)
        if eff_max_ws < 0:
            raise ValueError("max_whitespace_run must be nonnegative")
        super().__init__(
            tokenizer,
            schema,
            new_to_old,
            separators=separators if separators is not None else ((", ", ": ") if whitespace_flexible is None else (",", ":")),
            whitespace_flexible=whitespace_flexible,
            max_whitespace_run=eff_max_ws,
            eos_token_id=(
                eos_token_id
                if eos_token_id is not None
                else getattr(tokenizer, "eos_token_id", getattr(tokenizer, "eos_token", EOS_TOKEN_ID))
            ),
            unordered_object_keys=unordered_object_keys,
            max_tokens=max_tokens,
            finite_set_trie=finite_set_trie,
            budget_full_vocab=budget_full_vocab,
            _allow_ws_guard_when_fixed=(whitespace_flexible is not False),
        )


class PerDocGrammarHelper(_BasePerDocGrammarHelper):
    """Thin `fast_shared.grammar.PerDocGrammarHelper` specialization defaulting to `Qwen4GrammarHelper`."""

    @classmethod
    def from_schemas(
        cls,
        tokenizer: Any,
        schemas: Sequence[str | dict[str, Any] | None],
        new_to_old: np.ndarray | None = None,
        *,
        whitespace_flexible: bool | None = None,
        max_whitespace_run: int | None = DEFAULT_MAX_WHITESPACE_RUN,
        eos_token_id: int | None = None,
        separators: tuple[str, str] | None = None,
        unordered_object_keys: bool = False,
        max_tokens: int | None = None,
        finite_set_trie: bool = False,
        std_schema: str | dict[str, Any] | None = None,
        sync_ff_with_std: bool = True,
        helper_cls: type[GrammarHelper] = Qwen4GrammarHelper,
        grammar_cache: GrammarHelperCache | None = None,
    ) -> "PerDocGrammarHelper":
        return super().from_schemas(
            tokenizer,
            schemas,
            new_to_old,
            whitespace_flexible=whitespace_flexible,
            max_whitespace_run=max_whitespace_run,
            eos_token_id=eos_token_id,
            separators=separators,
            unordered_object_keys=unordered_object_keys,
            max_tokens=max_tokens,
            finite_set_trie=finite_set_trie,
            std_schema=std_schema,
            sync_ff_with_std=sync_ff_with_std,
            helper_cls=helper_cls,
            grammar_cache=grammar_cache,
        )


__all__ = [
    "DEFAULT_MAX_WHITESPACE_RUN",
    "GrammarHelperCache",
    "PerDocGrammarHelper",
    "Qwen4GrammarHelper",
    "SyncMatcher",
    "WhitespaceGuard",
    "WhitespaceGuardedMatcher",
    "WhitespaceProfile",
    "compute_rolling_doc_order",
    "get_whitespace_profile",
    "normalize_json_schema",
]
