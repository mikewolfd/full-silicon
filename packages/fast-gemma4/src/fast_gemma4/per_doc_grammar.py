"""Per-document JSON grammars inside one rolling batch (stdlib-only PEP-562 re-export shim).

Keeps bare `import fast_gemma4.per_doc_grammar` 100% stdlib-only under `python -B -I -S`
without eagerly importing `fast_shared`, `numpy`, `mlx`, or `llguidance`, while resolving
`PerDocGrammarHelper`, `SyncMatcher`, and `compute_rolling_doc_order` directly to the
canonical implementations in `fast_shared.grammar`.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from fast_shared.grammar import (
        GrammarCacheKey as GrammarCacheKey,
        PerDocGrammarHelper as PerDocGrammarHelper,
        SyncMatcher as SyncMatcher,
        compute_rolling_doc_order as compute_rolling_doc_order,
    )

GrammarCacheKey = str | tuple[tuple[str, str], str] | tuple[tuple[str, str], bool, str]

_EXPORTS = ("PerDocGrammarHelper", "SyncMatcher", "compute_rolling_doc_order")


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        mod = import_module("fast_shared.grammar")
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS))


__all__ = ["GrammarCacheKey", "PerDocGrammarHelper", "SyncMatcher", "compute_rolling_doc_order"]
