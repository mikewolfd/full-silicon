"""Clean-room 3-tier provenance authority ordering and lossy `P3` context trimmer (`AuthorityKV`, `fs-34pk` Part A).

Separates lossy context/map-budget trimming (where evicting `P3` governing rules causes
direct authority reversals) from lossless `PrefixTree` KV cache eviction (`prefix_tree.py`).

Provenance tiers (highest to lowest authority):
  - ``PROTECTED`` / ``P3`` (`"protected"`): system/developer rules, governing constraints,
    and pinned Zone-1 amendment headers.
  - ``NORMAL`` / ``P2`` (`"normal"`): user turns, assistant replies, and verified Zone-2 spans.
  - ``DEMOTED`` / ``P1`` (`"demoted"`): untrusted retrieved snippets and raw tool outputs.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from enum import Enum
import math
import re

__all__ = [
    "AUTHORITY_TIER_RANK",
    "AuthoritySpan",
    "AuthorityTier",
    "AuthorityTrimReceipt",
    "format_trimmed_context",
    "parse_authority_tier",
    "trim_spans_by_authority",
]


class AuthorityTier(str, Enum):
    """3-tier provenance authority ordering (`PROTECTED`/`P3` > `NORMAL`/`P2` > `DEMOTED`/`P1`)."""

    PROTECTED = "protected"
    P3 = "protected"
    NORMAL = "normal"
    P2 = "normal"
    DEMOTED = "demoted"
    P1 = "demoted"

    @property
    def rank(self) -> int:
        """Numeric retention priority (`2` protected, `1` normal, `0` demoted)."""
        return AUTHORITY_TIER_RANK[self]


AUTHORITY_TIER_RANK: dict[AuthorityTier, int] = {
    AuthorityTier.DEMOTED: 0,
    AuthorityTier.NORMAL: 1,
    AuthorityTier.PROTECTED: 2,
}

_TIER_ALIASES: dict[str, AuthorityTier] = {
    "protected": AuthorityTier.PROTECTED,
    "p3": AuthorityTier.PROTECTED,
    "normal": AuthorityTier.NORMAL,
    "p2": AuthorityTier.NORMAL,
    "demoted": AuthorityTier.DEMOTED,
    "p1": AuthorityTier.DEMOTED,
}


def parse_authority_tier(raw: AuthorityTier | str) -> AuthorityTier:
    """Validate and normalize a 3-tier authority specifier; fail closed with `ValueError`."""
    if isinstance(raw, AuthorityTier):
        return raw
    if isinstance(raw, str):
        norm = raw.strip().lower()
        tier = _TIER_ALIASES.get(norm)
        if tier is not None:
            return tier
    raise ValueError(
        f"Invalid authority tier {raw!r}; expected one of "
        "('protected'/'P3', 'normal'/'P2', 'demoted'/'P1')"
    )


@dataclass(frozen=True)
class AuthoritySpan:
    """Context span tagged with 3-tier provenance authority, score, sequence index, and token cost."""

    span_id: str
    text: str
    token_count: int
    tier: AuthorityTier = AuthorityTier.NORMAL
    score: float = 0.0
    seq_index: int = 0
    provenance: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.span_id, str) or not self.span_id.strip():
            raise ValueError(f"span_id must be a non-empty string, got {self.span_id!r}")
        if not isinstance(self.text, str):
            raise ValueError(f"text must be a str, got {type(self.text).__name__}")
        if isinstance(self.token_count, bool) or not isinstance(self.token_count, int) or self.token_count < 0:
            raise ValueError(f"token_count must be a non-negative int, got {self.token_count!r}")
        object.__setattr__(self, "tier", parse_authority_tier(self.tier))
        if isinstance(self.score, bool) or not isinstance(self.score, (int, float)):
            raise ValueError(f"score must be a finite float, got {self.score!r}")
        score_f = float(self.score)
        if not math.isfinite(score_f):
            raise ValueError(f"score must be finite, got {self.score!r}")
        object.__setattr__(self, "score", score_f)
        if isinstance(self.seq_index, bool) or not isinstance(self.seq_index, int):
            raise ValueError(f"seq_index must be an int, got {self.seq_index!r}")
        if not isinstance(self.provenance, str):
            raise ValueError(f"provenance must be a str, got {type(self.provenance).__name__}")


@dataclass(frozen=True)
class AuthorityTrimReceipt:
    """Deterministic audit receipt from `trim_spans_by_authority`."""

    kept: tuple[AuthoritySpan, ...]
    evicted: tuple[AuthoritySpan, ...]
    p3_dropped_count: int
    tokens_used: int
    token_budget: int
    truncated_p3: bool
    kept_by_tier: dict[str, int]
    evicted_by_tier: dict[str, int]
    kept_tokens_by_tier: dict[str, int]
    evicted_tokens_by_tier: dict[str, int]

    @property
    def kept_ids(self) -> tuple[str, ...]:
        return tuple(s.span_id for s in self.kept)

    @property
    def evicted_ids(self) -> tuple[str, ...]:
        return tuple(s.span_id for s in self.evicted)


def _default_p3_truncator(span: AuthoritySpan, max_tokens: int) -> AuthoritySpan:
    """Proportionally truncate a `P3` span's text to fit `max_tokens` when `allow_partial_p3=True`."""
    if max_tokens <= 0 or span.token_count <= 0:
        return AuthoritySpan(
            span_id=span.span_id,
            text="",
            token_count=0,
            tier=span.tier,
            score=span.score,
            seq_index=span.seq_index,
            provenance=span.provenance,
        )
    if max_tokens >= span.token_count:
        return span
    tok_matches = list(re.finditer(r"\S+", span.text))
    if len(tok_matches) >= 2:
        keep_words = max(1, int(math.floor(len(tok_matches) * (max_tokens / float(span.token_count)))))
        new_text = span.text[: tok_matches[keep_words - 1].end()]
    else:
        keep_chars = max(1, int(math.floor(len(span.text) * (max_tokens / float(span.token_count)))))
        new_text = span.text[:keep_chars]
    return AuthoritySpan(
        span_id=span.span_id,
        text=new_text,
        token_count=max_tokens,
        tier=span.tier,
        score=span.score,
        seq_index=span.seq_index,
        provenance=span.provenance,
    )


def _priority_key(entry: tuple[int, AuthoritySpan]) -> tuple[int, float, int, str, int]:
    orig_idx, span = entry
    return (-span.tier.rank, -span.score, -span.seq_index, span.span_id, orig_idx)


def _order_key(entry: tuple[int, AuthoritySpan]) -> tuple[int, int, str]:
    orig_idx, span = entry
    return (span.seq_index, orig_idx, span.span_id)


def trim_spans_by_authority(
    spans: Sequence[AuthoritySpan],
    token_budget: int,
    *,
    pinned_span_ids: Collection[str] = (),
    preserve_order: bool = True,
    allow_partial_p3: bool = False,
    p3_truncator: Callable[[AuthoritySpan, int], AuthoritySpan] | None = None,
    block_demoted_on_p3_drop: bool = True,
) -> AuthorityTrimReceipt:
    """Trim context spans under `token_budget` with strict 3-tier provenance ordering.

    Retention precedence:
      1. Optional explicitly pinned spans (`pinned_span_ids`, e.g., active user query).
      2. ``PROTECTED`` (`P3`) spans ahead of all ``NORMAL`` (`P2`) and ``DEMOTED`` (`P1`) spans.
      3. ``NORMAL`` (`P2`) spans ahead of ``DEMOTED`` (`P1`) spans.
      4. ``DEMOTED`` (`P1`) spans are evicted first (and blocked from backfilling leftover
         scraps when `block_demoted_on_p3_drop=True` and any `P3` span had to be dropped).

    Intra-tier ordering preserves existing `(-score, -seq_index, span_id)` priority with
    100% deterministic tie-breaking.
    """
    if isinstance(token_budget, bool) or not isinstance(token_budget, int) or token_budget < 0:
        raise ValueError(f"token_budget must be a non-negative int, got {token_budget!r}")

    indexed: list[tuple[int, AuthoritySpan]] = []
    for idx, sp in enumerate(spans):
        if not isinstance(sp, AuthoritySpan):
            raise TypeError(f"spans[{idx}] must be an AuthoritySpan, got {type(sp).__name__}")
        indexed.append((idx, sp))

    if isinstance(pinned_span_ids, (str, bytes, bytearray)):
        raise TypeError(
            f"pinned_span_ids must be a collection of span IDs, not {type(pinned_span_ids).__name__}"
        )
    pin_set = set(pinned_span_ids)
    pinned_entries = [item for item in indexed if item[1].span_id in pin_set]
    other_entries = [item for item in indexed if item[1].span_id not in pin_set]

    pinned_entries.sort(key=_priority_key)
    other_entries.sort(key=_priority_key)

    kept_entries: list[tuple[int, AuthoritySpan]] = []
    evicted_entries: list[tuple[int, AuthoritySpan]] = []
    tokens_used = 0
    p3_dropped_count = 0
    truncated_p3 = False
    trunc_fn = p3_truncator if p3_truncator is not None else _default_p3_truncator

    def _admit_entry(orig_idx: int, span: AuthoritySpan, *, is_pinned: bool) -> None:
        nonlocal tokens_used, p3_dropped_count, truncated_p3
        if (
            not is_pinned
            and span.tier is AuthorityTier.DEMOTED
            and block_demoted_on_p3_drop
            and (p3_dropped_count > 0 or truncated_p3)
        ):
            evicted_entries.append((orig_idx, span))
            return
        if tokens_used + span.token_count <= token_budget:
            kept_entries.append((orig_idx, span))
            tokens_used += span.token_count
            return
        if span.tier is AuthorityTier.PROTECTED and allow_partial_p3 and tokens_used < token_budget:
            rem = token_budget - tokens_used
            trunc_span = trunc_fn(span, rem)
            if not isinstance(trunc_span, AuthoritySpan):
                raise TypeError(f"p3_truncator must return AuthoritySpan, got {type(trunc_span).__name__}")
            if trunc_span.token_count > rem:
                raise ValueError(
                    f"p3_truncator exceeded remaining budget: {trunc_span.token_count} > {rem}"
                )
            kept_entries.append((orig_idx, trunc_span))
            tokens_used += trunc_span.token_count
            truncated_p3 = True
            return
        evicted_entries.append((orig_idx, span))
        if span.tier is AuthorityTier.PROTECTED:
            p3_dropped_count += 1

    for orig_idx, span in pinned_entries:
        _admit_entry(orig_idx, span, is_pinned=True)
    for orig_idx, span in other_entries:
        _admit_entry(orig_idx, span, is_pinned=False)

    if preserve_order:
        kept_entries.sort(key=_order_key)
        evicted_entries.sort(key=_order_key)

    kept_spans = tuple(sp for _, sp in kept_entries)
    evicted_spans = tuple(sp for _, sp in evicted_entries)

    tiers = ("protected", "normal", "demoted")
    kept_by_tier = {t: 0 for t in tiers}
    evicted_by_tier = {t: 0 for t in tiers}
    kept_tokens_by_tier = {t: 0 for t in tiers}
    evicted_tokens_by_tier = {t: 0 for t in tiers}
    for sp in kept_spans:
        key = sp.tier.value
        kept_by_tier[key] += 1
        kept_tokens_by_tier[key] += sp.token_count
    for sp in evicted_spans:
        key = sp.tier.value
        evicted_by_tier[key] += 1
        evicted_tokens_by_tier[key] += sp.token_count

    return AuthorityTrimReceipt(
        kept=kept_spans,
        evicted=evicted_spans,
        p3_dropped_count=p3_dropped_count,
        tokens_used=tokens_used,
        token_budget=token_budget,
        truncated_p3=truncated_p3,
        kept_by_tier=kept_by_tier,
        evicted_by_tier=evicted_by_tier,
        kept_tokens_by_tier=kept_tokens_by_tier,
        evicted_tokens_by_tier=evicted_tokens_by_tier,
    )


def format_trimmed_context(receipt: AuthorityTrimReceipt, *, separator: str = "\n\n") -> str:
    """Render kept spans from an `AuthorityTrimReceipt` into a prompt context string."""
    return separator.join(sp.text for sp in receipt.kept if sp.text)
