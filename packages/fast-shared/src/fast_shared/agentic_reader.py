"""Zero-map linear verbatim agentic reader with synthesis-only thinking (`fs-b2ob`).

Opt-in, clean-room production implementation of the promoted E09b `agentic_rag_no_map`
architecture:
  - Auto-bypass to raw single-pass generation when `doc_tokens <= bypass_max_tokens`
    (default `8192`), single-doc cold `doc_tokens < min_agentic_tokens` (default `16384`),
    OR `kv_cached=True` (already warm single-doc KV); activates zero-map agentic reading
    for cold single-doc `L >= 16384` or multi-doc `L > bypass_max_tokens`.
  - Round-1 hybrid `TMM+CC (1.0, 0.25)` search over `fast_search.verbatim_store.ContextBookmarkIndex`
    (`.vpack` + BM25 + SHA-256-verified `FSTX0001`) followed by linear verbatim `+load`
    accumulation with Unicode-aware `seen_searches` deduplication, NO static ~4K symbolic
    map, and NO mandatory Zone-3 rollback on `<= 4` rounds (optional threshold hook only,
    compacting both `loaded_spans` and chat `messages` 1:1 when triggered).
  - Synthesis-only thinking (`route_think=False`, `final_synth_think=True`): forces
    `enable_thinking=False` on all intermediate `SEARCH`/`LOAD` tool-routing turns and enables
    `enable_thinking=True` with full `synthesis_think_budget=1024` (NEVER truncated `1..383`)
    ONLY on the final answer synthesis turn. Default `enable_thinking=False` keeps fast
    non-thinking 1-pass behavior.
  - Directive & verbatim quote integrity: strips/rejects raw directive leaks
    (`^(SEARCH|LOAD|KEEP|REJECT)\\b`) from final answers and verifies every cited quote
    verbatim against loaded `VerifiedSpan.text` (`NFC` + internal quote-mark normalization
    without weakening exact substring entailment or ellipsis matching) with a single shared
    bounded quote-repair budget (`0` unverified quotes accepted).
  - Deterministic exhaustive routing: routes unscoped whole-doc count/heading-count queries
    directly to `ContextBookmarkIndex.count_matches` / `section_scan` (`0` LLM calls) and
    bans blind raw-128K fallback on empty/cue-free escalations unless explicitly opted in.
  - Opt-in `r >= 2` dense query encoding (`enable_r2_dense_search=False` by default).

Imports lazily so CPU tests and non-GPU callers never import MLX or `fast_qwen4`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import hmac
import re
import time
from typing import Any, Literal, Protocol, runtime_checkable
import unicodedata

import numpy as np

from fast_search.verbatim_store import (
    DEFAULT_HYBRID_WEIGHTS,
    BookmarkIntegrityError,
    ContextBookmarkIndex,
    FullDocScanResult,
    SectionScanResult,
    SourceSpanBookmark,
    VerifiedSpan,
)

DEFAULT_BYPASS_MAX_TOKENS: int = 8192
DEFAULT_MIN_AGENTIC_TOKENS: int = 16384
MIN_SAFE_THINKING_BUDGET_TOKENS: int = 384
DEFAULT_SYNTHESIS_THINK_BUDGET: int = 1024
DEFAULT_EG2_MAX_SEQ_LEN: int = 2048

ReaderRouteMode = Literal[
    "direct_bypass",
    "direct_bypass_kv_cached",
    "agentic_no_map",
    "deterministic_fstx_scan",
    "escalated_raw_fallback",
]

ReaderStatus = Literal[
    "answered",
    "bypassed",
    "deterministic_scan",
    "abstained",
    "escalated_no_fallback",
    "escalated_raw_fallback",
    "rejected_unverified_quote",
    "rejected_directive_leak",
]

_DIRECTIVE_START_RE = re.compile(r"^(?:SEARCH|LOAD|KEEP|REJECT)\b")
_MD_LINE_PREFIX_RE = re.compile(r"^\s*(?:[-*•]\s*)?(?:\*\*|`)?\s*")
_MD_LINE_SUFFIX_RE = re.compile(r"(?:\*\*|`)\s*$")
_MD_LABEL_SEP_RE = re.compile(
    r"^(ANSWER|QUOTE|SEARCH|LOAD|KEEP|REJECT|SYNTHESIZE|ESCALATE_FULL_CONTEXT)(?:\*\*|`)?\s*([:=])\s*(?:\*\*|`)?\s*"
)
_MD_LABEL_SPACE_RE = re.compile(
    r"^(ANSWER|QUOTE|SEARCH|LOAD|KEEP|REJECT|SYNTHESIZE|ESCALATE_FULL_CONTEXT)(?:\*\*|`)(\s+|$)"
)

# Scope qualifiers that disqualify whole-document deterministic count hijacking
_EXHAUSTIVE_SCOPE_QUALIFIER_RE = re.compile(
    r"(?i)\b(?:"
    r"(?:in|within|under|from|inside|of)\s+(?:section|article|clause|exhibit|schedule|paragraph|chapter|appendix|part)\b"
    r"|(?:after|before|between|excluding|except|other\s+than|following|preceding)\b"
    r"|within\s+the\s+(?:first|last)\b"
    r"|in\s+(?:that|this|the\s+above|the\s+cited)\s+(?:section|article|clause|exhibit|paragraph|excerpt|chunk)\b"
    r")"
)


@dataclass(frozen=True)
class ReaderGeneration:
    """Normalized generation output returned by any `ReaderBackend` implementation."""

    text: str
    raw_text: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    thinking_tokens: int = 0
    answer_tokens: int = 0
    think_closed: bool | None = None
    finish_reason: str = "stop"


@runtime_checkable
class ReaderBackend(Protocol):
    """Protocol implemented by model backends (e.g. `Qwen4ReaderBackend` or CPU mocks)."""

    def generate_chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        max_tokens: int,
        enable_thinking: bool = False,
        thinking_budget_tokens: int | None = None,
        temperature: float = 0.0,
    ) -> ReaderGeneration:
        """Generate a single assistant turn from chat messages."""
        ...


@dataclass(frozen=True)
class ExhaustiveScanSpec:
    """Structured specification for deterministic CPU full-document `FSTX0001` scans."""

    kind: Literal["count_matches", "section_scan"]
    pattern: str | None = None
    heading_pattern: str | None = None
    filter_pattern: str | None = None
    regex: bool = False
    case_sensitive: bool = False
    whole_word: bool = False
    return_mode: Literal["count", "list"] = "count"


@dataclass(frozen=True)
class QuoteVerification:
    """Outcome of strict verbatim quote verification against loaded `FSTX0001` spans."""

    emitted: bool
    verified: bool | None
    matched_chunk_ids: tuple[int, ...] = ()
    reason: str = ""


@dataclass(frozen=True)
class AgenticReaderConfig:
    """Configuration for `AgenticVerbatimReader` (defaults match promoted E09b architecture)."""

    bypass_max_tokens: int = DEFAULT_BYPASS_MAX_TOKENS
    min_agentic_tokens: int = DEFAULT_MIN_AGENTIC_TOKENS
    max_rounds: int = 4
    max_linear_rounds: int = 4
    search_top_k: int = 4
    load_max_chunks_per_round: int = 4
    hybrid_weights: tuple[float, float] = DEFAULT_HYBRID_WEIGHTS
    # Thinking controls: default False (fast 1-pass). When True, synthesis-only thinking applies.
    enable_thinking: bool = False
    route_think: bool = False
    final_synth_think: bool = True
    synthesis_think_budget: int = DEFAULT_SYNTHESIS_THINK_BUDGET
    route_max_tokens: int = 160
    answer_max_tokens: int = 256
    bypass_max_tokens_gen: int = 256
    temperature: float = 0.0
    # Quote & directive safety
    min_quote_chars: int = 12
    require_verified_quote: bool = True
    max_quote_repair_attempts: int = 1
    fail_closed_on_unverified_quote: bool = True
    # Exhaustive & escalation controls
    enable_deterministic_exhaustive_scan: bool = True
    allow_raw_fallback_on_escalation: bool = False
    # Opt-in r>=2 dense query search (off by default: 0/76 non-NoLiMa BM25 zero-hits in E09b)
    enable_r2_dense_search: bool = False
    # Optional Zone-3 rollback hook (off on <=4 linear rounds per E09b)
    enable_zone3_rollback: bool = False
    zone3_rollback_threshold_tokens: int = 4096
    # Optional span recovery budget caps
    max_chunk_bytes_per_round: int | None = None
    max_chunk_tokens_per_round: int | None = None

    def __post_init__(self) -> None:
        if self.bypass_max_tokens < 0:
            raise ValueError(f"bypass_max_tokens must be >= 0, got {self.bypass_max_tokens}")
        if self.min_agentic_tokens <= self.bypass_max_tokens:
            raise ValueError(
                f"min_agentic_tokens ({self.min_agentic_tokens}) must be > bypass_max_tokens ({self.bypass_max_tokens})"
            )
        if self.max_rounds <= 0:
            raise ValueError(f"max_rounds must be >= 1, got {self.max_rounds}")
        if self.max_linear_rounds <= 0:
            raise ValueError(f"max_linear_rounds must be >= 1, got {self.max_linear_rounds}")
        if self.search_top_k <= 0 or self.load_max_chunks_per_round <= 0:
            raise ValueError("search_top_k and load_max_chunks_per_round must be positive")
        if self.route_think:
            raise ValueError(
                "route_think=True is disallowed: global per-turn thinking burns 71%-88% of tokens "
                "on routing calls (E09b dead-end #197). Use synthesis-only thinking "
                "(enable_thinking=True, route_think=False, final_synth_think=True)."
            )
        if self.enable_thinking and not self.final_synth_think:
            raise ValueError(
                "enable_thinking=True requires final_synth_think=True because intermediate routing "
                "thinking is disabled (synthesis-only thinking policy)."
            )
        if self.synthesis_think_budget < MIN_SAFE_THINKING_BUDGET_TOKENS:
            raise ValueError(
                f"synthesis_think_budget must be >= {MIN_SAFE_THINKING_BUDGET_TOKENS} "
                f"(truncated thinking budgets 1..383 degrade accuracy), got {self.synthesis_think_budget}"
            )
        if self.route_max_tokens <= 0 or self.answer_max_tokens <= 0 or self.bypass_max_tokens_gen <= 0:
            raise ValueError("Generation max token budgets must be positive")
        if self.min_quote_chars < 1:
            raise ValueError(f"min_quote_chars must be >= 1, got {self.min_quote_chars}")
        if self.max_quote_repair_attempts < 0:
            raise ValueError(f"max_quote_repair_attempts must be >= 0, got {self.max_quote_repair_attempts}")
        if self.zone3_rollback_threshold_tokens <= 0:
            raise ValueError("zone3_rollback_threshold_tokens must be positive")


@dataclass
class AgenticReaderResult:
    """Complete verified result and telemetry receipt from `AgenticVerbatimReader.read`."""

    doc_id: str
    source_sha256: str
    route_mode: ReaderRouteMode
    status: ReaderStatus
    answer: str
    quote: str
    quote_verified: bool | None
    quote_matched_chunk_ids: tuple[int, ...] = ()
    loaded_chunk_ids: tuple[int, ...] = ()
    loaded_bookmarks: tuple[SourceSpanBookmark, ...] = ()
    rounds: int = 0
    llm_calls: int = 0
    branch_rollbacks: int = 0
    duplicate_searches_blocked: int = 0
    quote_repair_attempts: int = 0
    unverified_quote_rejected: bool = False
    rejected_quote: str = ""
    directive_leak_stripped: bool = False
    directive_leak_rejected: bool = False
    historical_directive_warnings: int = 0
    escalated_to_raw: bool = False
    r2_dense_searches_used: int = 0
    prompt_tokens_total: int = 0
    completion_tokens_total: int = 0
    routing_thinking_tokens: int = 0
    synthesis_thinking_tokens: int = 0
    thinking_calls: int = 0
    routing_calls: int = 0
    elapsed_ms: float = 0.0
    raw_response: str = ""
    scan_result: FullDocScanResult | SectionScanResult | None = None
    trace: list[dict[str, Any]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Pure Deterministic Routing, Directive Parsing, and Quote Verification
# ---------------------------------------------------------------------------


def route_reader_mode(
    doc_tokens: int,
    *,
    kv_cached: bool = False,
    bypass_max_tokens: int = DEFAULT_BYPASS_MAX_TOKENS,
    min_agentic_tokens: int = DEFAULT_MIN_AGENTIC_TOKENS,
    multi_doc: bool = False,
    force_agentic: bool = False,
) -> Literal["direct_bypass", "direct_bypass_kv_cached", "agentic_no_map"]:
    """Decide whether to auto-bypass to raw generation or activate zero-map agentic reading.

    Rules (zero dead branches; matches E09b crossover & amortization receipts):
      - `force_agentic=True` -> `agentic_no_map`.
      - `kv_cached=True` on a single doc -> `direct_bypass_kv_cached` (`0.76s` vs `4.66s`).
      - `doc_tokens <= bypass_max_tokens` (default `8192`) -> `direct_bypass`.
      - `multi_doc=True` with `doc_tokens > bypass_max_tokens` -> `agentic_no_map`.
      - Cold single-doc with `doc_tokens < min_agentic_tokens` (default `16384`) -> `direct_bypass`.
      - Cold single-doc with `doc_tokens >= min_agentic_tokens` -> `agentic_no_map`.
    """
    b_max = int(bypass_max_tokens)
    m_min = int(min_agentic_tokens)
    if b_max < 0:
        raise ValueError(f"bypass_max_tokens must be >= 0, got {b_max}")
    if m_min <= b_max:
        raise ValueError(f"min_agentic_tokens ({m_min}) must be > bypass_max_tokens ({b_max})")
    if force_agentic:
        return "agentic_no_map"
    if kv_cached and not multi_doc:
        return "direct_bypass_kv_cached"
    toks = int(doc_tokens)
    if toks <= b_max:
        return "direct_bypass"
    if multi_doc:
        return "agentic_no_map"
    if toks < m_min:
        return "direct_bypass"
    return "agentic_no_map"


def norm_search_key(query: str) -> str:
    """Unicode-aware canonical key for `seen_searches` deduplication."""
    norm = unicodedata.normalize("NFC", query or "").casefold()
    return " ".join(re.findall(r"[^\W_]+", norm, flags=re.UNICODE))


def norm_quote_text(text: str) -> str:
    """Normalize Unicode (`NFC`), whitespace, and internal quote marks without weakening entailment.

    Uses `NFC` (NOT `NFKD`, so superscripts like `10²` never collapse to `102`) and maps curly
    quotes (`‘’“”`) and double quotes (`"`) to canonical single quotes (`'`) on both sides so
    internal `"` vs `'` style choices verify while every word, digit, and symbol stays verbatim.
    """
    s = unicodedata.normalize("NFC", text)
    s = (
        s.replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201c", "'")
        .replace("\u201d", "'")
        .replace('"', "'")
    )
    s = re.sub(r"\s+", " ", s).strip().casefold()
    return s


def _strip_line_md(line: str) -> str:
    ln = _MD_LINE_PREFIX_RE.sub("", line).strip()
    ln = _MD_LABEL_SEP_RE.sub(r"\1\2 ", ln)
    ln = _MD_LABEL_SPACE_RE.sub(r"\1\2", ln)
    ln = _MD_LINE_SUFFIX_RE.sub("", ln).strip()
    return ln


def _strip_outer_quotes(s: str) -> str:
    val = s.strip()
    if len(val) >= 2 and (
        (val[0] == '"' and val[-1] == '"')
        or (val[0] == "\u201c" and val[-1] == "\u201d")
        or (val[0] == "'" and val[-1] == "'")
        or (val[0] == "\u2018" and val[-1] == "\u2019")
    ):
        return val[1:-1].strip()
    if len(val) >= 1 and val[0] in ('"', "\u201c", "'", "\u2018"):
        return val[1:].strip()
    return val


def is_raw_directive_leak(text: str) -> bool:
    """Return True if `text` starts with a raw agent command directive (`SEARCH`/`LOAD`/`KEEP`/`REJECT`)."""
    stripped = (text or "").strip()
    if not stripped:
        return False
    first_line = _strip_line_md(stripped.splitlines()[0])
    return bool(_DIRECTIVE_START_RE.match(first_line))


def sanitize_final_answer(answer: str) -> tuple[str, bool, bool]:
    """Strip trailing directive leaks and reject answers whose primary body is a raw directive.

    Returns `(cleaned_answer, stripped_trailing_directive, rejected_as_directive_leak)`.
    """
    raw = (answer or "").strip()
    if not raw:
        return "", False, False
    lines = raw.splitlines()
    non_empty = [ln for ln in lines if ln.strip()]
    if not non_empty:
        return "", False, False
    if _DIRECTIVE_START_RE.match(_strip_line_md(non_empty[0])):
        return "", False, True

    kept: list[str] = []
    stripped_any = False
    for ln in lines:
        cleaned_ln = _strip_line_md(ln)
        if cleaned_ln and _DIRECTIVE_START_RE.match(cleaned_ln):
            stripped_any = True
            continue
        kept.append(ln)
    out = "\n".join(kept).strip()
    if not out:
        return "", stripped_any, True
    return out, stripped_any, False


def _is_abstention_answer(ans: str) -> bool:
    a = (ans or "").strip()
    if not a:
        return False
    if re.search(r"\bESCALATE_FULL_CONTEXT\b", a):
        return True
    return bool(re.match(r"(?i)^\s*(?:NOT_FOUND|not found|none\s*\(\s*not found\s*\))\b", a))


def _normalize_md_labels(text: str) -> str:
    """Strip markdown bold/code wrappers around `ANSWER:` and `QUOTE:` markers."""
    s = re.sub(r"(?i)(?:\*\*|`)?\b(ANSWER|QUOTE)\b(?:\*\*|`)?\s*:\s*(?:\*\*|`)?", r"\1: ", text)
    return s


def extract_answer_and_quote(text: str) -> tuple[str, str]:
    """Parse `ANSWER: <ans> | QUOTE: "<quote>"` with markdown stripping, unescaping, and NOT_FOUND guard."""
    t = _normalize_md_labels((text or "").strip())
    lines = t.splitlines()
    ans_start_idx: int | None = None
    for idx, raw_ln in enumerate(lines):
        ln = _strip_line_md(raw_ln)
        if re.match(r"^ANSWER\s*:", ln):
            ans_start_idx = idx
    sub = "\n".join(lines[ans_start_idx:]) if ans_start_idx is not None else t

    ma = re.search(
        r"ANSWER\s*:\s*(.*?)(?:\|\s*QUOTE\s*:|\n\s*QUOTE\s*:|$)",
        sub,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if ma:
        ans = _MD_LINE_SUFFIX_RE.sub("", ma.group(1).strip()).strip()
    else:
        ans = t

    if _is_abstention_answer(ans):
        return ans, ""

    quote = ""
    mq = re.search(r"(?:\|\s*|\n\s*|^)QUOTE\s*:\s*(.+)$", sub, flags=re.DOTALL | re.IGNORECASE)
    if mq:
        q_raw = mq.group(1).strip()
        q_raw = q_raw.split("\n\n", 1)[0].strip()
        if "\n" in q_raw:
            first_ln = q_raw.splitlines()[0].strip()
            if len(first_ln) >= 12 and (first_ln.endswith('"') or first_ln.endswith("\u201d")):
                q_raw = first_ln
        q_raw = _MD_LINE_SUFFIX_RE.sub("", q_raw).strip()
        q_raw = q_raw.replace('\\"', '"').replace("\\'", "'")
        quote = _strip_outer_quotes(q_raw)
    return ans, quote


def _parse_chunk_ids(body: str, n_chunks: int, *, max_ids: int = 4, require_c_prefix: bool = False) -> list[int]:
    ids: list[int] = []
    range_pat = r"\bc(\d+)\s*[-–]\s*c?(\d+)\b" if require_c_prefix else r"\bc?(\d+)\s*[-–]\s*c?(\d+)\b"
    for rm in re.finditer(range_pat, body):
        a, b = int(rm.group(1)), int(rm.group(2))
        if 0 <= a <= b < n_chunks:
            for x in range(a, min(b + 1, a + max_ids)):
                if x not in ids:
                    ids.append(x)
    tok_pat = r"\bc(\d+)\b" if require_c_prefix else r"\bc?(\d+)\b"
    for sm in re.finditer(tok_pat, body):
        val = int(sm.group(1))
        if 0 <= val < n_chunks and val not in ids:
            ids.append(val)
    return ids[:max_ids]


def _clean_search_query(raw_q: str) -> str:
    q = raw_q.strip()
    q = _MD_LINE_SUFFIX_RE.sub("", q).strip()
    q = re.sub(r"\[r\d+:[A-Z]+\]", "", q).strip()
    q = q.replace('\\"', " ").replace('"', " ").replace("\u201c", " ").replace("\u201d", " ")
    q = re.sub(r"\s+", " ", q).strip(" \t\r\n.,;:")
    if sum(1 for ch in q if ch.isalnum()) < 2:
        return ""
    return q


def parse_reader_action(text: str, n_chunks: int, *, max_load_ids: int = 4) -> tuple[str, Any]:
    """Parse first uppercase line-start directive (`SEARCH`, `LOAD`, `ANSWER`, `SYNTHESIZE`, `ESCALATE`)."""
    t = (text or "").strip()
    if not t:
        return "NO_DIRECTIVE", ""

    lines = t.splitlines()
    found: list[tuple[int, str, Any]] = []
    for idx, raw_line in enumerate(lines):
        ln = _strip_line_md(raw_line)
        if not ln:
            continue
        if re.match(r"^ESCALATE_FULL_CONTEXT\b", ln):
            found.append((idx, "ESCALATE", "ESCALATE_FULL_CONTEXT"))
            continue
        if re.match(r"^SYNTHESIZE\b", ln):
            found.append((idx, "SYNTHESIZE", ""))
            continue
        if re.match(r"^ANSWER\s*:", ln):
            ans, quote = extract_answer_and_quote("\n".join(lines[idx:]))
            found.append((idx, "ANSWER", (ans, quote)))
            continue
        ml = re.match(r"^LOAD\b\s*[:=]?\s*(.+)$", ln)
        if ml:
            ids = _parse_chunk_ids(ml.group(1), n_chunks, max_ids=max_load_ids, require_c_prefix=False)
            if ids:
                found.append((idx, "LOAD", ids))
            continue
        ms = re.match(r"^SEARCH\b\s*[:=]?\s*(.+)$", ln)
        if ms:
            qstr = _clean_search_query(ms.group(1))
            if qstr:
                found.append((idx, "SEARCH", qstr))
            continue

    if found:
        _, kind, val = found[0]
        return kind, val

    # Strictly uppercase inline fallbacks (never match lowercase prose)
    t_norm = _normalize_md_labels(t)
    if re.search(r"\bESCALATE_FULL_CONTEXT\b", t_norm):
        return "ESCALATE", "ESCALATE_FULL_CONTEXT"
    if re.search(r"\bSYNTHESIZE\b", t_norm):
        return "SYNTHESIZE", ""
    ma = re.search(r"\bANSWER\s*:", t_norm)
    if ma:
        return "ANSWER", extract_answer_and_quote(t_norm[ma.start() :])
    ml_in = list(re.finditer(r"\bLOAD\s*[:=]?\s*(c\d+(?:[\s,\-–]+c?\d+)*)", t_norm))
    if ml_in:
        ids = _parse_chunk_ids(ml_in[-1].group(1), n_chunks, max_ids=max_load_ids, require_c_prefix=True)
        if ids:
            return "LOAD", ids
    ms_in = list(re.finditer(r"(?<![a-zA-Z])SEARCH\s*[:=]?\s*([^\n]+)", t_norm))
    for m in reversed(ms_in):
        prefix = t_norm[max(0, m.start() - 24) : m.start()].lower()
        if any(w in prefix for w in ("or ", "emit ", "use ", "action ")):
            continue
        qstr = _clean_search_query(m.group(1))
        if qstr:
            return "SEARCH", qstr

    return "NO_DIRECTIVE", t


def _single_segment_matches(seg: str, norm_texts: Sequence[tuple[int, str]], min_chars: int) -> int | None:
    """Strictly verify a normalized quote segment (exact substring or all-parts ordered ellipsis)."""
    seg_t = re.sub(r"^\.{2,}\s*|\s*\.{2,}$", "", seg).strip()
    if len(seg_t) < min_chars:
        return None
    if "..." in seg_t:
        # NEVER drop short non-empty parts (prevents "...NOT" / "...$999,999" bypass!).
        parts = [p.strip() for p in seg_t.split("...") if p.strip()]
        if len(parts) < 2:
            # Degenerate ellipsis -> require literal match
            for cid, nt in norm_texts:
                if seg_t in nt:
                    return cid
            return None
        if sum(len(p) for p in parts) < min_chars:
            return None
        for cid, nt in norm_texts:
            cursor = 0
            ok = True
            for part in parts:
                pos = nt.find(part, cursor)
                if pos < 0:
                    ok = False
                    break
                cursor = pos + len(part)
            if ok:
                return cid
        return None

    for cid, nt in norm_texts:
        if seg_t in nt:
            return cid
    return None


def verify_quote_verbatim(
    quote: str,
    loaded_spans: Sequence[VerifiedSpan] | Sequence[tuple[int, str]],
    *,
    min_quote_chars: int = 12,
) -> QuoteVerification:
    """Verify a cited quote verbatim against loaded `VerifiedSpan.text` spans.

    Normalizes `NFC`, whitespace, and internal quote marks (`"` / `'` / curly quotes) on both
    sides without weakening exact character-for-character substring entailment or ellipsis parts.
    """
    eff_min = max(1, int(min_quote_chars))
    raw_q = (quote or "").strip()
    if not raw_q:
        return QuoteVerification(emitted=False, verified=None, reason="no_quote")
    q_clean = _strip_outer_quotes(raw_q.replace('\\"', '"').replace("\\'", "'"))
    if not q_clean:
        return QuoteVerification(emitted=False, verified=None, reason="no_quote")
    if len(q_clean) < eff_min:
        return QuoteVerification(emitted=True, verified=False, reason="quote_too_short")
    if not loaded_spans:
        return QuoteVerification(emitted=True, verified=False, reason="no_loaded_chunks")

    pairs: list[tuple[int, str]] = []
    for item in loaded_spans:
        if isinstance(item, VerifiedSpan):
            # Strictly verify against the loaded span's own verified text (never outside sub-span!).
            pairs.append((item.bookmark.chunk_id, item.text))
        else:
            pairs.append((int(item[0]), str(item[1])))

    norm_texts = [(cid, norm_quote_text(txt)) for cid, txt in pairs]
    nq = norm_quote_text(q_clean)
    nq_trimmed = re.sub(r"^\.{2,}\s*|\s*\.{2,}$", "", nq).strip()
    if len(nq_trimmed) < eff_min:
        return QuoteVerification(emitted=True, verified=False, reason="quote_too_short")

    # 1. Single verbatim substring (or all-parts ordered single-chunk ellipsis)
    matched_cid = _single_segment_matches(nq_trimmed, norm_texts, eff_min)
    if matched_cid is not None:
        return QuoteVerification(emitted=True, verified=True, matched_chunk_ids=(matched_cid,), reason="ok")

    # 2. Multi-hop joined verbatim quotes: "<q1>" and "<q2>" (or `;` / `|` / `/`)
    raw_trimmed = q_clean.strip()
    for m in re.finditer(r'(?:["\u201d\'])\s*(?:and|;|\||/)\s*(?:["\u201c\'])', raw_trimmed, flags=re.IGNORECASE):
        left = norm_quote_text(_strip_outer_quotes(raw_trimmed[: m.start()].strip()))
        right = norm_quote_text(_strip_outer_quotes(raw_trimmed[m.end() :].strip()))
        if len(left) >= eff_min and len(right) >= eff_min:
            lc = _single_segment_matches(left, norm_texts, eff_min)
            rc = _single_segment_matches(right, norm_texts, eff_min)
            if lc is not None and rc is not None:
                return QuoteVerification(
                    emitted=True,
                    verified=True,
                    matched_chunk_ids=(lc, rc),
                    reason="ok_multihop_pair",
                )

    return QuoteVerification(emitted=True, verified=False, reason="quote_not_verbatim_in_loaded_chunks")


def detect_exhaustive_scan_query(question: str) -> ExhaustiveScanSpec | None:
    """Detect unscoped whole-document count/heading-count queries suited for `FSTX0001` CPU scans.

    Explicitly rejects scoped queries (e.g., `"in Section 4"`, `"excluding Appendix A"`,
    `"before Article 3"`) and listing/body-content queries so those route cleanly through the
    agentic reader instead of producing wrong whole-doc integers.
    """
    q = (question or "").strip()
    if not q:
        return None
    if _EXHAUSTIVE_SCOPE_QUALIFIER_RE.search(q):
        return None

    # 1. Headings/articles/sections starting with a specific letter (E09b p0_exhaustive pattern)
    m_head_letter = re.search(
        r"(?i)\b(?:how\s+many|count\s+(?:all|every)?)\b.{0,80}\b(?:articles?|sections?|contracts?|headings?|titles?)\b"
        r".{0,60}\bstart(?:s|ing)?\s+with\b.{0,30}['\"]([A-Za-z])['\"]",
        q,
    )
    if m_head_letter:
        ch = m_head_letter.group(1)
        case_sens = "capital" in q.lower() or "uppercase" in q.lower()
        return ExhaustiveScanSpec(
            kind="section_scan",
            filter_pattern=rf"^{re.escape(ch)}",
            regex=True,
            case_sensitive=case_sens,
            return_mode="count",
        )

    # 2. Whole-word occurrences across the entire document
    m_whole = re.search(
        r"(?i)\b(?:how\s+many|count\s+(?:all|the|every)?)\b.{0,60}\b(?:whole[- ]word\s+occurrences?|occurrences?|times?)\b"
        r".{0,40}\b(?:of\s+(?:the\s+)?(?:word|term|token)\s+)?['\"]([^'\"]{2,64})['\"]",
        q,
    )
    if m_whole:
        term = m_whole.group(1).strip()
        if term:
            return ExhaustiveScanSpec(
                kind="count_matches",
                pattern=term,
                regex=False,
                case_sensitive=("case-sensitive" in q.lower() or "exact case" in q.lower()),
                whole_word=True,
            )

    # 3. "How many times does the word/term/phrase 'X' appear..."
    m_appear = re.search(
        r"(?i)\bhow\s+many\s+times\s+does\s+(?:the\s+)?(?:word|term|phrase|string)\s+['\"]([^'\"]{2,64})['\"]\s+appear\b",
        q,
    )
    if m_appear:
        term = m_appear.group(1).strip()
        is_phrase = "phrase" in q.lower() or " " in term
        return ExhaustiveScanSpec(
            kind="count_matches",
            pattern=term,
            regex=False,
            case_sensitive=("case-sensitive" in q.lower() or "exact case" in q.lower()),
            whole_word=(not is_phrase),
        )

    # 4. Explicit heading/title count ONLY (never "list ..." or generic body "articles containing ...")
    m_sec = re.search(
        r"(?i)\b(?:count|how\s+many)\s+(?:all\s+)?(?:section\s+|article\s+|contract\s+)?(?:headings?|titles?)\s+"
        r"(?:match(?:es|ing)?|contain(?:s|ing)?|with)\s+['\"]([^'\"]{2,64})['\"]",
        q,
    )
    if m_sec:
        term = m_sec.group(1).strip()
        if term:
            return ExhaustiveScanSpec(
                kind="section_scan",
                filter_pattern=term,
                regex=False,
                case_sensitive=False,
                return_mode="count",
            )

    return None


# ---------------------------------------------------------------------------
# Concrete Lazy Backends (Zero Eager MLX / fast_qwen4 Imports)
# ---------------------------------------------------------------------------


class Qwen4ReaderBackend:
    """Lazy `FastQwen4Engine` adapter implementing `ReaderBackend`.

    Defers importing `fast_qwen4` until an engine is constructed or invoked so CPU tests
    run cleanly without MLX or GPU hardware.
    """

    def __init__(
        self,
        engine: Any | None = None,
        *,
        model_dir: str | None = None,
        engine_kwargs: Mapping[str, Any] | None = None,
        loop_abort: bool = False,
        speculative: bool | None = False,
        preserve_thinking: bool = True,
    ) -> None:
        if engine is None and model_dir is None:
            raise ValueError("Provide either an initialized `engine` or a `model_dir`")
        self._engine: Any | None = engine
        self._model_dir: str | None = model_dir
        self._engine_kwargs: dict[str, Any] = dict(engine_kwargs or {})
        self.loop_abort: bool = bool(loop_abort)
        self.speculative: bool | None = speculative
        self.preserve_thinking: bool = bool(preserve_thinking)
        self._owns_engine: bool = engine is None

    def _get_engine(self) -> Any:
        if self._engine is None:
            from fast_qwen4.engine import FastQwen4Engine

            kw = dict(self._engine_kwargs)
            # Guardrail (fs-8vbi / E09b): keep prefix_disk_dir=None unless explicitly configured.
            kw.setdefault("prefix_disk_dir", None)
            self._engine = FastQwen4Engine(self._model_dir, **kw)
        return self._engine

    def close(self) -> None:
        if self._owns_engine and self._engine is not None:
            close_fn = getattr(self._engine, "close", None)
            if callable(close_fn):
                close_fn()
            self._engine = None

    def generate_chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        max_tokens: int,
        enable_thinking: bool = False,
        thinking_budget_tokens: int | None = None,
        temperature: float = 0.0,
    ) -> ReaderGeneration:
        if enable_thinking and thinking_budget_tokens is not None:
            if int(thinking_budget_tokens) < MIN_SAFE_THINKING_BUDGET_TOKENS:
                raise ValueError(
                    f"thinking_budget_tokens must be >= {MIN_SAFE_THINKING_BUDGET_TOKENS}, "
                    f"got {thinking_budget_tokens}"
                )
        eng = self._get_engine()
        chat_kw: dict[str, Any] = {
            "enable_thinking": bool(enable_thinking),
            "reasoning_effort": "high" if enable_thinking else "off",
            "preserve_thinking": self.preserve_thinking,
            "max_tokens": int(max_tokens),
            "answer_max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "loop_abort": self.loop_abort,
            "speculative": self.speculative,
        }
        if enable_thinking:
            chat_kw["thinking_budget_tokens"] = int(
                DEFAULT_SYNTHESIS_THINK_BUDGET if thinking_budget_tokens is None else thinking_budget_tokens
            )
        item = eng.chat([dict(m) for m in messages], **chat_kw)
        reasoning = getattr(item, "reasoning", None) or ""
        text = str(getattr(item, "text", "") or "").strip()
        raw_text = f"<think>{reasoning}</think>\n{text}" if reasoning else text
        think_toks = int(getattr(item, "thinking_tokens", 0) or 0)
        ans_toks = int(getattr(item, "answer_tokens", 0) or 0)
        proto_toks = int(getattr(item, "protocol_tokens", 0) or 0)
        comp_toks = int(getattr(item, "completion_tokens", 0) or (think_toks + ans_toks))
        finish = str(getattr(item, "finish_reason", "stop") or "stop")
        think_closed: bool | None = None
        if enable_thinking:
            # `protocol_tokens > 0` signals forced `</think>` injection when the thinking budget ran out.
            think_closed = (proto_toks == 0) and (bool(text) or finish != "length")
        return ReaderGeneration(
            text=text,
            raw_text=raw_text,
            prompt_tokens=int(getattr(item, "prompt_tokens", 0) or 0),
            completion_tokens=comp_toks,
            thinking_tokens=think_toks,
            answer_tokens=ans_toks,
            think_closed=think_closed,
            finish_reason=finish,
        )


class Eg2CpuQueryAdapter:
    """Strictly opt-in lazy adapter for `fast_shared.eg2_cpu_query.Eg2CpuQueryEncoder` (`r >= 2`).

    Accepts either a callable tokenizer `(text) -> Sequence[int]` or an object with `.encode(text)`
    (such as `BaseFastTokenizer`), prevents double-prepending `query_prefix`, enforces non-empty
    token IDs, and truncates safely to `max_seq_len` (default `2048`).
    """

    def __init__(
        self,
        encoder: Any,
        tokenizer: Any,
        *,
        dimensions: int | None = None,
        query_prefix: str = "task: search result | query: ",
        max_seq_len: int = DEFAULT_EG2_MAX_SEQ_LEN,
    ) -> None:
        if not callable(tokenizer) and not callable(getattr(tokenizer, "encode", None)):
            raise TypeError("tokenizer must be callable or expose an .encode(text) method")
        if int(max_seq_len) <= 0:
            raise ValueError(f"max_seq_len must be positive, got {max_seq_len}")
        self._encoder = encoder
        self._tokenizer = tokenizer
        self.dimensions = dimensions
        self.query_prefix = str(query_prefix)
        self.max_seq_len = int(max_seq_len)

    def _tokenize(self, text: str) -> list[int]:
        if callable(self._tokenizer):
            raw = self._tokenizer(text)
        else:
            raw = self._tokenizer.encode(text)
        ids = [int(t) for t in raw]
        if not ids:
            raise ValueError(f"Tokenizer produced empty token_ids for query {text!r}")
        if len(ids) > self.max_seq_len:
            ids = ids[: self.max_seq_len]
        return ids

    def __call__(self, query_text: str) -> np.ndarray:
        q = str(query_text or "")
        prefixed = q if (not self.query_prefix or q.startswith(self.query_prefix)) else f"{self.query_prefix}{q}"
        token_ids = self._tokenize(prefixed)
        out = self._encoder.encode_token_ids(token_ids, dimensions=self.dimensions)
        return np.asarray(out, dtype=np.float32).reshape(-1)


# ---------------------------------------------------------------------------
# Zero-Map Linear Verbatim Agentic Reader (`agentic_rag_no_map`)
# ---------------------------------------------------------------------------


class AgenticVerbatimReader:
    """Zero-map linear verbatim agentic reader + synthesis-only thinking (`fs-b2ob`)."""

    def __init__(
        self,
        backend: ReaderBackend,
        *,
        config: AgenticReaderConfig | None = None,
        query_encoder: Callable[[str], np.ndarray] | None = None,
        r2_query_encoder: Callable[[str], np.ndarray] | None = None,
        zone3_rollback_hook: Callable[[list[VerifiedSpan], int, int], list[VerifiedSpan]] | None = None,
    ) -> None:
        self.backend = backend
        self.config = config or AgenticReaderConfig()
        self.query_encoder = query_encoder
        self.r2_query_encoder = r2_query_encoder
        self.zone3_rollback_hook = zone3_rollback_hook

    def _build_zero_map_system_prompt(self, n_chunks: int, *, synthesis_only_think: bool) -> str:
        synth_hint = (
            "  SYNTHESIZE           (emit once sufficient verbatim chunks are loaded to run final reasoned synthesis)\n"
            if synthesis_only_think
            else ""
        )
        return (
            f"You are a precise long-document retrieval agent navigating a document "
            f"({n_chunks} chunks, c0..c{max(0, n_chunks - 1)}) using ONLY search and chunk-loading tools "
            f"(no static document map is provided).\n"
            f"Never guess from memory — always verify from loaded verbatim chunks.\n"
            f"Do NOT write preamble or commentary before your command. Emit ONLY ONE uppercase command line:\n"
            f"  SEARCH <keywords>    (search the document index for up to {self.config.search_top_k} relevant chunks)\n"
            f"  LOAD c12, c13        (load up to {self.config.load_max_chunks_per_round} specific or adjacent chunk IDs)\n"
            f"{synth_hint}"
            f'  ANSWER: <concise final answer> | QUOTE: "<exact character-for-character verbatim quote from a loaded chunk>"\n'
            f"  ESCALATE_FULL_CONTEXT   (emit if evidence is absent after searching or requires an exhaustive scan)\n\n"
            f"Rules:\n"
            f"1. Start with SEARCH <keywords> to retrieve initial chunks; for multi-hop questions, follow up with SEARCH on bridge entities or LOAD adjacent chunk IDs.\n"
            f"2. Copy QUOTE character-for-character verbatim from a loaded chunk. Omit QUOTE if answering NOT_FOUND or ESCALATE_FULL_CONTEXT.\n"
            f"3. Never fabricate absent facts or full-document counts: emit ESCALATE_FULL_CONTEXT."
        )

    def _run_direct_bypass(
        self,
        *,
        index: ContextBookmarkIndex,
        question: str,
        raw_text: str | None,
        route_mode: Literal["direct_bypass", "direct_bypass_kv_cached", "escalated_raw_fallback"],
        t0: float,
        prior_trace: list[dict[str, Any]] | None = None,
        prior_prompt_tokens: int = 0,
        prior_completion_tokens: int = 0,
        prior_llm_calls: int = 0,
        prior_rounds: int = 0,
        prior_routing_calls: int = 0,
        prior_loaded_chunk_ids: tuple[int, ...] = (),
        prior_loaded_bookmarks: tuple[SourceSpanBookmark, ...] = (),
        prior_dup_searches: int = 0,
        prior_branch_rollbacks: int = 0,
        prior_r2_dense: int = 0,
        prior_quote_repairs: int = 0,
        prior_directive_warnings: int = 0,
        prior_directive_stripped: bool = False,
        prior_thinking_calls: int = 0,
        prior_routing_thinking_tokens: int = 0,
        prior_synthesis_thinking_tokens: int = 0,
    ) -> AgenticReaderResult:
        if raw_text is None:
            doc_text, verified = index.reconstruct_verified_source()
            loaded_ids = prior_loaded_chunk_ids or tuple(v.bookmark.chunk_id for v in verified)
            loaded_bms = prior_loaded_bookmarks or tuple(v.bookmark for v in verified)
        else:
            try:
                raw_bytes = raw_text.encode("utf-8", errors="strict")
            except UnicodeEncodeError as exc:
                raise BookmarkIntegrityError(f"raw_text contains invalid UTF-8 scalar: {exc}") from exc
            got_sha = hashlib.sha256(raw_bytes).hexdigest()
            if not hmac.compare_digest(got_sha, index.source_sha256):
                raise BookmarkIntegrityError(
                    f"Provided raw_text SHA-256 mismatch for {index.doc_id}: "
                    f"expected {index.source_sha256}, got {got_sha}"
                )
            doc_text = raw_text
            loaded_ids = prior_loaded_chunk_ids
            loaded_bms = prior_loaded_bookmarks

        msgs = [
            {
                "role": "system",
                "content": (
                    "You are a precise document analysis assistant. Answer questions strictly based on the provided document below. "
                    "Be concise. If the requested fact is absent from the document, reply NOT_FOUND.\n\n"
                    f"<DOCUMENT>\n{doc_text}\n</DOCUMENT>"
                ),
            },
            {"role": "user", "content": question},
        ]
        use_think = bool(self.config.enable_thinking)
        think_budget = self.config.synthesis_think_budget if use_think else None
        gen = self.backend.generate_chat(
            msgs,
            max_tokens=self.config.bypass_max_tokens_gen,
            enable_thinking=use_think,
            thinking_budget_tokens=think_budget,
            temperature=self.config.temperature,
        )
        cleaned, stripped, rejected_dir = sanitize_final_answer(gen.text)
        trace = list(prior_trace or [])
        trace.append(
            {
                "round": prior_rounds,
                "phase": route_mode,
                "enable_thinking": use_think,
                "thinking_budget_tokens": think_budget,
                "prompt_tokens": gen.prompt_tokens,
                "completion_tokens": gen.completion_tokens,
                "thinking_tokens": gen.thinking_tokens,
            }
        )
        if rejected_dir:
            status: ReaderStatus = "rejected_directive_leak"
        elif route_mode == "escalated_raw_fallback":
            status = "escalated_raw_fallback"
        elif _is_abstention_answer(cleaned):
            status = "abstained"
        else:
            status = "bypassed"
        final_ans = "NOT_FOUND" if rejected_dir else cleaned
        return AgenticReaderResult(
            doc_id=index.doc_id,
            source_sha256=index.source_sha256,
            route_mode=route_mode,
            status=status,
            answer=final_ans,
            quote="",
            quote_verified=None,
            loaded_chunk_ids=loaded_ids,
            loaded_bookmarks=loaded_bms,
            rounds=prior_rounds if route_mode == "escalated_raw_fallback" else 1,
            llm_calls=prior_llm_calls + 1,
            branch_rollbacks=prior_branch_rollbacks,
            duplicate_searches_blocked=prior_dup_searches,
            quote_repair_attempts=prior_quote_repairs,
            directive_leak_stripped=(prior_directive_stripped or stripped),
            directive_leak_rejected=rejected_dir,
            historical_directive_warnings=prior_directive_warnings,
            escalated_to_raw=(route_mode == "escalated_raw_fallback"),
            r2_dense_searches_used=prior_r2_dense,
            prompt_tokens_total=prior_prompt_tokens + gen.prompt_tokens,
            completion_tokens_total=prior_completion_tokens + gen.completion_tokens,
            routing_thinking_tokens=prior_routing_thinking_tokens,
            synthesis_thinking_tokens=prior_synthesis_thinking_tokens + (gen.thinking_tokens if use_think else 0),
            thinking_calls=prior_thinking_calls + (1 if use_think else 0),
            routing_calls=prior_routing_calls,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            raw_response=gen.raw_text or gen.text,
            trace=trace,
        )

    def _run_deterministic_scan(
        self,
        *,
        index: ContextBookmarkIndex,
        spec: ExhaustiveScanSpec,
        t0: float,
    ) -> AgenticReaderResult:
        if spec.kind == "section_scan":
            sres = index.section_scan(
                heading_pattern=spec.heading_pattern,
                filter_pattern=spec.filter_pattern,
                regex=spec.regex,
                case_sensitive=spec.case_sensitive,
            )
            if spec.return_mode == "list":
                answer = "; ".join(e.heading for e in sres.entries) if sres.entries else "NONE"
            else:
                answer = str(sres.total_sections)
            matched_ids = tuple(dict.fromkeys(e.chunk_id for e in sres.entries))
            bms = tuple(e.bookmark for e in sres.entries[:16])
            quote = sres.entries[0].snippet if sres.entries else ""
            q_ver = True if sres.entries else None
            scan_obj: FullDocScanResult | SectionScanResult = sres
            trace_entry = {
                "round": 0,
                "phase": "deterministic_section_scan",
                "chunks_verified": sres.chunks_verified,
                "total_sections": sres.total_sections,
                "scan_ms": sres.elapsed_ms,
            }
        else:
            if not spec.pattern:
                raise ValueError("ExhaustiveScanSpec(kind='count_matches') requires a non-empty pattern")
            cres = index.count_matches(
                spec.pattern,
                regex=spec.regex,
                case_sensitive=spec.case_sensitive,
                whole_word=spec.whole_word,
            )
            answer = str(cres.total_matches)
            matched_ids = cres.matching_chunk_ids
            bms = tuple(m.bookmark for m in cres.matches[:16])
            quote = cres.matches[0].context_excerpt if cres.matches else ""
            q_ver = True if cres.matches else None
            scan_obj = cres
            trace_entry = {
                "round": 0,
                "phase": "deterministic_count_matches",
                "pattern": spec.pattern,
                "chunks_verified": cres.chunks_verified,
                "total_matches": cres.total_matches,
                "scan_ms": cres.elapsed_ms,
            }

        return AgenticReaderResult(
            doc_id=index.doc_id,
            source_sha256=index.source_sha256,
            route_mode="deterministic_fstx_scan",
            status="deterministic_scan",
            answer=answer,
            quote=quote,
            quote_verified=q_ver,
            quote_matched_chunk_ids=matched_ids[:16],
            loaded_chunk_ids=matched_ids[:16],
            loaded_bookmarks=bms,
            rounds=0,
            llm_calls=0,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            raw_response=answer,
            scan_result=scan_obj,
            trace=[trace_entry],
        )

    def read(
        self,
        index: ContextBookmarkIndex,
        question: str,
        *,
        doc_tokens: int | None = None,
        kv_cached: bool = False,
        multi_doc: bool = False,
        force_agentic: bool = False,
        raw_text: str | None = None,
        initial_query_vec: np.ndarray | None = None,
        exhaustive_scan_spec: ExhaustiveScanSpec | None = None,
    ) -> AgenticReaderResult:
        """Answer `question` over a SHA-256-verified `ContextBookmarkIndex`."""
        t0 = time.perf_counter()
        eff_doc_tokens = index.total_token_estimate if doc_tokens is None else int(doc_tokens)

        # 1. Deterministic CPU full-doc FSTX0001 scan for unscoped exhaustive queries
        if exhaustive_scan_spec is not None or self.config.enable_deterministic_exhaustive_scan:
            spec = exhaustive_scan_spec or detect_exhaustive_scan_query(question)
            if spec is not None:
                return self._run_deterministic_scan(index=index, spec=spec, t0=t0)

        # 2. Auto-bypass on L <= bypass_max_tokens, single-doc L < min_agentic_tokens, or kv_cached=True
        route_mode = route_reader_mode(
            eff_doc_tokens,
            kv_cached=kv_cached,
            bypass_max_tokens=self.config.bypass_max_tokens,
            min_agentic_tokens=self.config.min_agentic_tokens,
            multi_doc=multi_doc,
            force_agentic=force_agentic,
        )
        if route_mode in ("direct_bypass", "direct_bypass_kv_cached"):
            return self._run_direct_bypass(
                index=index,
                question=question,
                raw_text=raw_text,
                route_mode=route_mode,
                t0=t0,
            )

        # 3. Zero-Map Linear Verbatim Agentic Loop (`agentic_rag_no_map`)
        cfg = self.config
        n_chunks = index.num_chunks
        synthesis_only_think = bool(cfg.enable_thinking and cfg.final_synth_think)
        sys_msg = self._build_zero_map_system_prompt(n_chunks, synthesis_only_think=synthesis_only_think)
        initial_user_msg = {
            "role": "user",
            "content": (
                f"Question: {question}\n"
                f"Emit your Round 1 single-line command (SEARCH <keywords> or ESCALATE_FULL_CONTEXT)."
            ),
        }
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": sys_msg},
            dict(initial_user_msg),
        ]

        seen_chunks: set[int] = set()
        seen_searches: set[str] = set()
        loaded_spans: list[VerifiedSpan] = []
        loaded_chunk_ids: list[int] = []
        loaded_bookmarks: list[SourceSpanBookmark] = []
        loaded_tokens_total = 0

        dup_searches_blocked = 0
        branch_rollbacks = 0
        r2_dense_used = 0
        quote_repair_attempts = 0
        directive_stripped_any = False
        final_directive_rejected = False
        historical_directive_warnings = 0
        unverified_quote_rejected = False
        rejected_quote_text = ""

        llm_calls = 0
        routing_calls = 0
        thinking_calls = 0
        prompt_tokens_total = 0
        completion_tokens_total = 0
        routing_thinking_tokens = 0
        synthesis_thinking_tokens = 0

        search_used_initial_vec = False
        consecutive_zero_novel = 0
        rounds_used = 0
        trace: list[dict[str, Any]] = []

        final_ans = ""
        final_quote = ""
        final_raw = ""
        final_q_ver: QuoteVerification | None = None
        escalated = False
        ready_for_synthesis = False

        def _invoke_turn(
            msgs: list[dict[str, Any]],
            *,
            phase: str,
            round_idx: int,
            enable_think: bool,
            think_budget: int | None,
            max_toks: int,
        ) -> ReaderGeneration:
            nonlocal llm_calls, routing_calls, thinking_calls
            nonlocal prompt_tokens_total, completion_tokens_total
            nonlocal routing_thinking_tokens, synthesis_thinking_tokens

            # Invariant: intermediate routing/repair calls NEVER run with thinking enabled.
            if phase != "final_synth":
                assert not enable_think and think_budget is None
            gen = self.backend.generate_chat(
                msgs,
                max_tokens=max_toks,
                enable_thinking=enable_think,
                thinking_budget_tokens=think_budget,
                temperature=cfg.temperature,
            )
            llm_calls += 1
            prompt_tokens_total += gen.prompt_tokens
            completion_tokens_total += gen.completion_tokens
            if phase == "final_synth" and enable_think:
                thinking_calls += 1
                synthesis_thinking_tokens += gen.thinking_tokens
            else:
                routing_calls += 1
                routing_thinking_tokens += gen.thinking_tokens
            trace.append(
                {
                    "round": round_idx,
                    "phase": phase,
                    "enable_thinking": enable_think,
                    "thinking_budget_tokens": think_budget,
                    "prompt_tokens": gen.prompt_tokens,
                    "completion_tokens": gen.completion_tokens,
                    "thinking_tokens": gen.thinking_tokens,
                    "raw": gen.text[:220],
                }
            )
            return gen

        def _maybe_run_zone3_hook(round_idx: int) -> bool:
            """Optionally compact both `loaded_spans` and `messages` 1:1 past threshold."""
            nonlocal branch_rollbacks, loaded_spans, loaded_tokens_total, messages
            if not cfg.enable_zone3_rollback or self.zone3_rollback_hook is None:
                return False
            if loaded_tokens_total <= cfg.zone3_rollback_threshold_tokens and round_idx <= cfg.max_linear_rounds:
                return False
            prior_ids = [s.bookmark.chunk_id for s in loaded_spans]
            valid_by_cid = {s.bookmark.chunk_id: s for s in loaded_spans}
            raw_pruned = list(self.zone3_rollback_hook(list(loaded_spans), round_idx, loaded_tokens_total))
            pruned: list[VerifiedSpan] = []
            seen_pruned: set[int] = set()
            for sp in raw_pruned:
                if not isinstance(sp, VerifiedSpan):
                    raise BookmarkIntegrityError(
                        f"zone3_rollback_hook returned non-VerifiedSpan entry: {type(sp).__name__}"
                    )
                cid = sp.bookmark.chunk_id
                orig = valid_by_cid.get(cid)
                if (
                    orig is None
                    or cid in seen_pruned
                    or not hmac.compare_digest(sp.chunk_sha256, orig.chunk_sha256)
                    or not hmac.compare_digest(sp.span_sha256, orig.span_sha256)
                    or sp.text != orig.text
                    or sp.bookmark != orig.bookmark
                ):
                    raise BookmarkIntegrityError(
                        f"zone3_rollback_hook returned unverified, forged, or duplicate span for chunk {cid}"
                    )
                seen_pruned.add(cid)
                pruned.append(orig)
            loaded_spans = pruned
            loaded_tokens_total = sum(s.bookmark.token_estimate for s in loaded_spans)
            branch_rollbacks += 1

            kept_ids = [s.bookmark.chunk_id for s in loaded_spans]
            kept_set = set(kept_ids)
            evicted_ids = [cid for cid in prior_ids if cid not in kept_set]
            kept_str = ", ".join(f"c{cid}" for cid in kept_ids) or "none"
            evicted_str = ", ".join(f"c{cid}" for cid in evicted_ids) or "none"
            kept_blocks = "\n\n".join(f"[c{sp.bookmark.chunk_id}]\n{sp.text}" for sp in loaded_spans)
            next_cmd_hint = (
                'SEARCH, LOAD, SYNTHESIZE, ANSWER: ... | QUOTE: "...", or ESCALATE_FULL_CONTEXT'
                if synthesis_only_think
                else 'SEARCH, LOAD, ANSWER: ... | QUOTE: "...", or ESCALATE_FULL_CONTEXT'
            )
            # Rebuild `messages` strictly 1:1 with retained `loaded_spans` (preserving role alternation!)
            messages = [
                {"role": "system", "content": sys_msg},
                dict(initial_user_msg),
                {"role": "assistant", "content": f"ZONE3_ROLLBACK (round {round_idx}, kept: {kept_str})"},
                {
                    "role": "user",
                    "content": (
                        f"Context compacted after round {round_idx} (evicted: {evicted_str}).\n"
                        f"Retained verified chunks:\n{kept_blocks}\n\n"
                        f"Emit your next single-line command ({next_cmd_hint})."
                    ),
                },
            ]
            trace.append(
                {
                    "round": round_idx,
                    "phase": "zone3_rollback_hook",
                    "kept_chunks": kept_ids,
                    "evicted_chunks": evicted_ids,
                    "loaded_tokens_after": loaded_tokens_total,
                }
            )
            return True

        def _validate_candidate_answer(cand_ans: str, cand_quote: str) -> tuple[bool, str, str, QuoteVerification, str]:
            """Validate directive cleanliness and verbatim quote entailment."""
            nonlocal directive_stripped_any
            cleaned, stripped, rejected_dir = sanitize_final_answer(cand_ans)
            if stripped:
                directive_stripped_any = True
            if rejected_dir:
                return (
                    False,
                    "",
                    "",
                    QuoteVerification(emitted=False, verified=False, reason="directive_leak"),
                    "directive_leak",
                )
            if not cleaned:
                return (
                    False,
                    "",
                    cand_quote,
                    QuoteVerification(emitted=bool((cand_quote or "").strip()), verified=False, reason="empty_answer"),
                    "empty_answer",
                )
            if re.search(r"\bESCALATE_FULL_CONTEXT\b", cleaned):
                return (
                    True,
                    "ESCALATE_FULL_CONTEXT",
                    "",
                    QuoteVerification(emitted=False, verified=None, reason="escalate"),
                    "escalate",
                )
            if _is_abstention_answer(cleaned):
                return (
                    True,
                    cleaned,
                    "",
                    QuoteVerification(emitted=False, verified=None, reason="abstention"),
                    "ok",
                )
            qv = verify_quote_verbatim(cand_quote, loaded_spans, min_quote_chars=cfg.min_quote_chars)
            if qv.emitted and not qv.verified:
                return False, cleaned, cand_quote, qv, "unverified_quote"
            if cfg.require_verified_quote and loaded_spans and not qv.emitted:
                return (
                    False,
                    cleaned,
                    cand_quote,
                    QuoteVerification(emitted=False, verified=False, reason="missing_required_quote"),
                    "missing_quote",
                )
            return True, cleaned, cand_quote, qv, "ok"

        def _run_shared_repair_loop(
            conv_msgs: list[dict[str, Any]],
            *,
            round_idx: int,
            last_text: str,
            cand_ans: str,
            cand_quote: str,
            qv: QuoteVerification,
            err_kind: str,
        ) -> tuple[bool, bool, str, str, QuoteVerification, str, str]:
            """Execute bounded non-thinking repairs under ONE shared `max_quote_repair_attempts` cap."""
            nonlocal quote_repair_attempts
            cur_text = last_text
            cur_ans = cand_ans
            cur_quote = cand_quote
            cur_qv = qv
            cur_err = err_kind
            cur_raw = last_text
            ok_flag = False
            esc_flag = False

            while not ok_flag and quote_repair_attempts < cfg.max_quote_repair_attempts:
                quote_repair_attempts += 1
                trace.append(
                    {
                        "round": round_idx,
                        "phase": "quote_repair_reject" if cur_err != "directive_leak" else "directive_repair_reject",
                        "reason": cur_qv.reason,
                    }
                )
                conv_msgs.append({"role": "assistant", "content": cur_text[:240]})
                if cur_err == "directive_leak":
                    repair_prompt = (
                        "Directive leak rejected: output the factual answer (NOT SEARCH/LOAD/KEEP/REJECT).\n"
                        'Format: ANSWER: <concise answer> | QUOTE: "<exact verbatim quote>" or ESCALATE_FULL_CONTEXT.'
                    )
                elif cur_err == "empty_answer":
                    repair_prompt = (
                        "Empty ANSWER rejected: provide a concise non-empty factual answer before | QUOTE:.\n"
                        'Format: ANSWER: <concise answer> | QUOTE: "<exact verbatim quote>" or ESCALATE_FULL_CONTEXT.'
                    )
                else:
                    repair_prompt = (
                        "FSTX0001 quote check FAILED: your QUOTE was not an exact verbatim substring of the loaded chunks.\n"
                        'Copy an exact substring character-for-character from a loaded [cID] chunk: ANSWER: <answer> | QUOTE: "<exact quote>" '
                        "or reply ESCALATE_FULL_CONTEXT."
                    )
                conv_msgs.append({"role": "user", "content": repair_prompt})
                rep_gen = _invoke_turn(
                    conv_msgs,
                    phase="quote_repair",
                    round_idx=round_idx,
                    enable_think=False,
                    think_budget=None,
                    max_toks=cfg.route_max_tokens,
                )
                cur_text = rep_gen.text
                cur_raw = rep_gen.raw_text or rep_gen.text
                if re.search(r"\bESCALATE_FULL_CONTEXT\b", rep_gen.text):
                    esc_flag = True
                    ok_flag = True
                    cur_ans, cur_quote = "ESCALATE_FULL_CONTEXT", ""
                    cur_qv = QuoteVerification(emitted=False, verified=None, reason="escalated_on_repair")
                    cur_err = "escalate"
                    break
                ca, cq = extract_answer_and_quote(rep_gen.text)
                ok_flag, cur_ans, cur_quote, cur_qv, cur_err = _validate_candidate_answer(ca, cq)
                if cur_err == "escalate":
                    esc_flag = True
                    break

            return ok_flag, esc_flag, cur_ans, cur_quote, cur_qv, cur_err, cur_raw

        for r in range(1, cfg.max_rounds + 1):
            rounds_used = r
            act_gen = _invoke_turn(
                messages,
                phase="routing",
                round_idx=r,
                enable_think=False,
                think_budget=None,
                max_toks=cfg.route_max_tokens,
            )
            act_kind, act_val = parse_reader_action(
                act_gen.text, n_chunks, max_load_ids=cfg.load_max_chunks_per_round
            )
            trace[-1]["action_kind"] = act_kind

            if act_kind == "ESCALATE":
                escalated = True
                final_ans, final_quote, final_raw = "ESCALATE_FULL_CONTEXT", "", act_gen.raw_text or act_gen.text
                break

            if act_kind == "NO_DIRECTIVE":
                if is_raw_directive_leak(act_gen.text):
                    historical_directive_warnings += 1
                if r < cfg.max_rounds:
                    messages.append({"role": "assistant", "content": act_gen.text[:240]})
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Invalid command format. Emit ONLY ONE uppercase command line: "
                                'SEARCH <keywords>, LOAD cIDs, ANSWER: <ans> | QUOTE: "<exact quote>", '
                                "or ESCALATE_FULL_CONTEXT."
                            ),
                        }
                    )
                    continue
                break

            if act_kind == "SYNTHESIZE":
                if not loaded_spans:
                    if r < cfg.max_rounds:
                        messages.append({"role": "assistant", "content": "SYNTHESIZE"})
                        messages.append(
                            {
                                "role": "user",
                                "content": "You have not loaded any verbatim chunks yet. Emit SEARCH <keywords> or LOAD cIDs first.",
                            }
                        )
                        continue
                    escalated = True
                    final_ans = "ESCALATE_FULL_CONTEXT"
                    break
                ready_for_synthesis = True
                break

            if act_kind == "ANSWER":
                cand_ans, cand_quote = act_val
                if re.search(r"\bESCALATE_FULL_CONTEXT\b", cand_ans):
                    escalated = True
                    final_ans, final_quote, final_raw = "ESCALATE_FULL_CONTEXT", "", act_gen.raw_text or act_gen.text
                    break

                if not loaded_spans:
                    if r < cfg.max_rounds:
                        messages.append({"role": "assistant", "content": act_gen.text[:240]})
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    "You have not loaded any verbatim chunks yet. Emit SEARCH <keywords> or LOAD cIDs "
                                    "to verify from text before answering, or ESCALATE_FULL_CONTEXT."
                                ),
                            }
                        )
                        continue
                    escalated = True
                    final_ans = "ESCALATE_FULL_CONTEXT"
                    break

                # Under synthesis-only thinking, route to the single dedicated final thinking synthesis turn!
                if synthesis_only_think:
                    ready_for_synthesis = True
                    break

                ok, clean_ans, clean_quote, qv, err_kind = _validate_candidate_answer(cand_ans, cand_quote)
                if err_kind == "escalate":
                    escalated = True
                    final_ans, final_quote, final_raw = "ESCALATE_FULL_CONTEXT", "", act_gen.raw_text or act_gen.text
                    break
                if ok:
                    final_ans, final_quote, final_q_ver = clean_ans, clean_quote, qv
                    final_raw = act_gen.raw_text or act_gen.text
                    break

                # Bounded repair (works identically on r < max_rounds AND r == max_rounds under shared budget!)
                if err_kind in ("unverified_quote", "missing_quote", "empty_answer"):
                    if quote_repair_attempts < cfg.max_quote_repair_attempts:
                        if r < cfg.max_rounds:
                            quote_repair_attempts += 1
                            trace.append({"round": r, "phase": "quote_repair_reject", "reason": qv.reason})
                            messages.append({"role": "assistant", "content": act_gen.text[:240]})
                            if err_kind == "empty_answer":
                                rep_msg = (
                                    "Empty ANSWER rejected: provide a concise non-empty factual answer before | QUOTE:. "
                                    'Emit ANSWER: <concise answer> | QUOTE: "<exact verbatim quote>" or ESCALATE_FULL_CONTEXT.'
                                )
                            else:
                                rep_msg = (
                                    "FSTX0001 quote check FAILED: your QUOTE was not an exact verbatim substring "
                                    'of the loaded chunks. Copy an exact verbatim substring from a loaded [cID] chunk in QUOTE: "...", '
                                    "LOAD/SEARCH more chunks, or emit ESCALATE_FULL_CONTEXT."
                                )
                            messages.append({"role": "user", "content": rep_msg})
                            continue
                        ok2, esc2, ans2, q2, qv2, err2, raw2 = _run_shared_repair_loop(
                            messages,
                            round_idx=r,
                            last_text=act_gen.text,
                            cand_ans=clean_ans,
                            cand_quote=cand_quote,
                            qv=qv,
                            err_kind=err_kind,
                        )
                        final_raw = raw2
                        if esc2:
                            escalated = True
                            final_ans, final_quote = "ESCALATE_FULL_CONTEXT", ""
                        elif ok2:
                            final_ans, final_quote, final_q_ver = ans2, q2, qv2
                        elif err2 == "directive_leak":
                            final_directive_rejected = True
                            final_ans, final_quote, final_q_ver = "NOT_FOUND", "", qv2
                        elif err2 == "empty_answer":
                            final_ans, final_quote, final_q_ver = "NOT_FOUND", "", qv2
                        else:
                            unverified_quote_rejected = True
                            rejected_quote_text = q2
                            final_q_ver = qv2
                            final_ans = "NOT_FOUND" if cfg.fail_closed_on_unverified_quote else ans2
                            final_quote = ""
                        break

                    if err_kind == "empty_answer":
                        final_ans, final_quote, final_q_ver = "NOT_FOUND", "", qv
                        final_raw = act_gen.raw_text or act_gen.text
                        break
                    unverified_quote_rejected = True
                    rejected_quote_text = cand_quote
                    final_q_ver = qv
                    final_raw = act_gen.raw_text or act_gen.text
                    final_ans = "NOT_FOUND" if cfg.fail_closed_on_unverified_quote else clean_ans
                    final_quote = ""
                    break

                # Directive leak inside ANSWER:
                historical_directive_warnings += 1
                if r < cfg.max_rounds:
                    trace.append({"round": r, "phase": "directive_leak_reject"})
                    messages.append({"role": "assistant", "content": act_gen.text[:240]})
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Directive leak rejected: ANSWER must contain the factual answer text, not a SEARCH/LOAD/KEEP/REJECT command. "
                                'Emit ANSWER: <concise answer> | QUOTE: "<exact verbatim quote>" or ESCALATE_FULL_CONTEXT.'
                            ),
                        }
                    )
                    continue
                if quote_repair_attempts < cfg.max_quote_repair_attempts:
                    ok2, esc2, ans2, q2, qv2, err2, raw2 = _run_shared_repair_loop(
                        messages,
                        round_idx=r,
                        last_text=act_gen.text,
                        cand_ans=clean_ans,
                        cand_quote=cand_quote,
                        qv=qv,
                        err_kind="directive_leak",
                    )
                    final_raw = raw2
                    if esc2:
                        escalated = True
                        final_ans, final_quote = "ESCALATE_FULL_CONTEXT", ""
                    elif ok2:
                        final_ans, final_quote, final_q_ver = ans2, q2, qv2
                    elif err2 == "directive_leak":
                        final_directive_rejected = True
                        final_ans, final_quote, final_q_ver = "NOT_FOUND", "", qv2
                    elif err2 == "empty_answer":
                        final_ans, final_quote, final_q_ver = "NOT_FOUND", "", qv2
                    else:
                        unverified_quote_rejected = True
                        rejected_quote_text = q2
                        final_q_ver = qv2
                        final_ans = "NOT_FOUND" if cfg.fail_closed_on_unverified_quote else ans2
                        final_quote = ""
                    break

                final_directive_rejected = True
                final_ans, final_quote = "NOT_FOUND", ""
                final_raw = act_gen.raw_text or act_gen.text
                break

            if act_kind == "LOAD":
                requested_ids = list(act_val)
                active_loaded_ids = {sp.bookmark.chunk_id for sp in loaded_spans}
                req_ids = [cid for cid in requested_ids if cid not in active_loaded_ids][: cfg.load_max_chunks_per_round]
                if not req_ids:
                    trace[-1]["fetched_ids"] = []
                    trace[-1]["duplicate_load"] = requested_ids
                    if r < cfg.max_rounds:
                        dup_str = ", ".join(f"c{c}" for c in requested_ids)
                        messages.append({"role": "assistant", "content": f"LOAD {dup_str}"})
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    f"All requested chunks ({dup_str}) were already loaded. "
                                    f"Emit LOAD with DIFFERENT chunk IDs, SEARCH <keywords>, "
                                    'ANSWER: ... | QUOTE: "...", or ESCALATE_FULL_CONTEXT.'
                                ),
                            }
                        )
                        continue
                    break
                fetched = index.fetch_verified_chunks(
                    req_ids,
                    max_total_bytes=cfg.max_chunk_bytes_per_round,
                    max_total_tokens=cfg.max_chunk_tokens_per_round,
                )
                canon_act = "LOAD " + ", ".join(f"c{cid}" for cid in req_ids)
            else:  # SEARCH with Unicode-aware seen_searches deduplication
                q_str = str(act_val)
                q_norm = norm_search_key(q_str)
                if q_norm and q_norm in seen_searches:
                    dup_searches_blocked += 1
                    trace[-1]["fetched_ids"] = []
                    trace[-1]["duplicate_search"] = q_str
                    if r < cfg.max_rounds:
                        messages.append({"role": "assistant", "content": f"SEARCH {q_str}"})
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    f'Duplicate SEARCH "{q_str}" was already executed. '
                                    f"Emit SEARCH with DIFFERENT keywords/entities, LOAD adjacent chunk IDs, "
                                    'ANSWER: ... | QUOTE: "...", or ESCALATE_FULL_CONTEXT.'
                                ),
                            }
                        )
                        continue
                    break
                if q_norm:
                    seen_searches.add(q_norm)

                if not search_used_initial_vec:
                    q_vec = initial_query_vec
                    if q_vec is None and self.query_encoder is not None:
                        q_vec = self.query_encoder(q_str)
                    search_used_initial_vec = True
                    if (q_vec is not None and index.has_vpack) or index.has_bm25:
                        hits = index.search_hybrid(
                            q_str,
                            q_vec,
                            top_k=cfg.search_top_k,
                            exclude=seen_chunks,
                            weights=cfg.hybrid_weights,
                        )
                        search_mode = (
                            "hybrid_initial_tmm_cc" if (q_vec is not None and index.has_vpack) else "bm25_initial"
                        )
                    else:
                        hits = []
                        search_mode = "search_unavailable"
                elif (
                    cfg.enable_r2_dense_search
                    and index.has_vpack
                    and (self.r2_query_encoder is not None or self.query_encoder is not None)
                ):
                    enc_fn = self.r2_query_encoder or self.query_encoder
                    assert enc_fn is not None
                    r2_vec = enc_fn(q_str)
                    r2_dense_used += 1
                    if r2_vec is not None or index.has_bm25:
                        hits = index.search_hybrid(
                            q_str,
                            r2_vec,
                            top_k=cfg.search_top_k,
                            exclude=seen_chunks,
                            weights=cfg.hybrid_weights,
                        )
                        search_mode = "hybrid_r2_dense" if r2_vec is not None else "bm25_r2_fallback"
                    else:
                        hits = []
                        search_mode = "search_unavailable"
                elif index.has_bm25:
                    hits = index.search_bm25(q_str, top_k=cfg.search_top_k, exclude=seen_chunks, positive_only=True)
                    search_mode = "bm25_followup"
                else:
                    hits = []
                    search_mode = "bm25_unavailable"

                trace[-1]["search_mode"] = search_mode
                req_bms = [bm for bm, _ in hits]
                fetched = (
                    index.resolve_bookmarks(
                        req_bms,
                        max_total_bytes=cfg.max_chunk_bytes_per_round,
                        max_total_tokens=cfg.max_chunk_tokens_per_round,
                    )
                    if req_bms
                    else []
                )
                canon_act = f"SEARCH {q_str}"

            new_ids = [sp.bookmark.chunk_id for sp in fetched]
            trace[-1]["fetched_ids"] = new_ids

            if not new_ids:
                consecutive_zero_novel += 1
                if not loaded_spans:
                    escalated = True
                    final_ans = "ESCALATE_FULL_CONTEXT"
                    final_raw = act_gen.raw_text or act_gen.text
                    trace.append({"round": r, "phase": "zero_novel_escalate"})
                    break
                if consecutive_zero_novel >= 2 or r == cfg.max_rounds:
                    ready_for_synthesis = True
                    break
                messages.append({"role": "assistant", "content": canon_act})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "SEARCH returned 0 novel chunks. Try different keywords, LOAD adjacent chunk IDs, "
                            "ANSWER from loaded chunks, or emit ESCALATE_FULL_CONTEXT."
                        ),
                    }
                )
                continue

            consecutive_zero_novel = 0
            for sp in fetched:
                cid = sp.bookmark.chunk_id
                seen_chunks.add(cid)
                loaded_spans.append(sp)
                loaded_chunk_ids.append(cid)
                loaded_bookmarks.append(sp.bookmark)
                loaded_tokens_total += sp.bookmark.token_estimate

            rolled_back = _maybe_run_zone3_hook(r)
            if not rolled_back:
                raw_chunks_txt = "\n\n".join(f"[c{sp.bookmark.chunk_id}]\n{sp.text}" for sp in fetched)
                messages.append({"role": "assistant", "content": canon_act})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Loaded verified chunks (round {r}):\n{raw_chunks_txt}\n\n"
                            f"Emit your next single-line command (SEARCH, LOAD, "
                            f'{"SYNTHESIZE, " if synthesis_only_think else ""}'
                            f'ANSWER: ... | QUOTE: "...", or ESCALATE_FULL_CONTEXT).'
                        ),
                    }
                )

        # 4. Final Answer Synthesis Turn (ONLY place where enable_thinking=True may fire!)
        if (
            not escalated
            and (ready_for_synthesis or not final_ans)
            and not unverified_quote_rejected
            and not final_directive_rejected
        ):
            if not loaded_spans:
                escalated = True
                final_ans = "ESCALATE_FULL_CONTEXT"
            else:
                synth_messages = [dict(m) for m in messages]
                synth_instr = (
                    f"Final synthesis for question: {question}\n"
                    f"Using ONLY the verified chunks above, output ONLY ONE line:\n"
                    f'ANSWER: <concise final answer> | QUOTE: "<exact character-for-character verbatim quote>"\n'
                    f"OR if evidence is missing/exhaustive (omit QUOTE): ESCALATE_FULL_CONTEXT"
                )
                # Preserve strict alternating user/assistant roles (never push two consecutive user turns!)
                if synth_messages and synth_messages[-1].get("role") == "user":
                    synth_messages[-1] = {
                        "role": "user",
                        "content": f"{synth_messages[-1]['content']}\n\n{synth_instr}",
                    }
                else:
                    synth_messages.append({"role": "user", "content": synth_instr})

                use_synth_think = bool(cfg.enable_thinking and cfg.final_synth_think)
                synth_budget = cfg.synthesis_think_budget if use_synth_think else None
                fin_gen = _invoke_turn(
                    synth_messages,
                    phase="final_synth",
                    round_idx=rounds_used + 1,
                    enable_think=use_synth_think,
                    think_budget=synth_budget,
                    max_toks=cfg.answer_max_tokens,
                )
                final_raw = fin_gen.raw_text or fin_gen.text

                if re.search(r"\bESCALATE_FULL_CONTEXT\b", fin_gen.text):
                    escalated = True
                    final_ans, final_quote = "ESCALATE_FULL_CONTEXT", ""
                else:
                    cand_ans, cand_quote = extract_answer_and_quote(fin_gen.text)
                    ok, clean_ans, clean_quote, qv, err_kind = _validate_candidate_answer(cand_ans, cand_quote)
                    if err_kind == "escalate":
                        escalated = True
                        final_ans, final_quote = "ESCALATE_FULL_CONTEXT", ""
                    elif not ok:
                        ok, esc_rep, clean_ans, clean_quote, qv, err_kind, rep_raw = _run_shared_repair_loop(
                            synth_messages,
                            round_idx=rounds_used + 1,
                            last_text=fin_gen.text,
                            cand_ans=clean_ans,
                            cand_quote=cand_quote,
                            qv=qv,
                            err_kind=err_kind,
                        )
                        final_raw = rep_raw
                        if esc_rep:
                            escalated = True

                    if not escalated:
                        if ok:
                            final_ans, final_quote, final_q_ver = clean_ans, clean_quote, qv
                        else:
                            final_q_ver = qv
                            if err_kind == "directive_leak":
                                final_directive_rejected = True
                                final_ans, final_quote = "NOT_FOUND", ""
                            elif err_kind == "empty_answer":
                                final_ans, final_quote = "NOT_FOUND", ""
                            else:
                                unverified_quote_rejected = True
                                rejected_quote_text = clean_quote
                                final_ans = "NOT_FOUND" if cfg.fail_closed_on_unverified_quote else clean_ans
                                final_quote = ""

        # 5. Escalation Handling: NEVER blindly run raw-128K unless explicitly opted in!
        if escalated:
            if cfg.allow_raw_fallback_on_escalation:
                return self._run_direct_bypass(
                    index=index,
                    question=question,
                    raw_text=raw_text,
                    route_mode="escalated_raw_fallback",
                    t0=t0,
                    prior_trace=trace,
                    prior_prompt_tokens=prompt_tokens_total,
                    prior_completion_tokens=completion_tokens_total,
                    prior_llm_calls=llm_calls,
                    prior_rounds=rounds_used,
                    prior_routing_calls=routing_calls,
                    prior_loaded_chunk_ids=tuple(dict.fromkeys(loaded_chunk_ids)),
                    prior_loaded_bookmarks=tuple(loaded_bookmarks),
                    prior_dup_searches=dup_searches_blocked,
                    prior_branch_rollbacks=branch_rollbacks,
                    prior_r2_dense=r2_dense_used,
                    prior_quote_repairs=quote_repair_attempts,
                    prior_directive_warnings=historical_directive_warnings,
                    prior_directive_stripped=directive_stripped_any,
                    prior_thinking_calls=thinking_calls,
                    prior_routing_thinking_tokens=routing_thinking_tokens,
                    prior_synthesis_thinking_tokens=synthesis_thinking_tokens,
                )
            return AgenticReaderResult(
                doc_id=index.doc_id,
                source_sha256=index.source_sha256,
                route_mode="agentic_no_map",
                status="escalated_no_fallback",
                answer="ESCALATE_FULL_CONTEXT",
                quote="",
                quote_verified=None,
                loaded_chunk_ids=tuple(dict.fromkeys(loaded_chunk_ids)),
                loaded_bookmarks=tuple(loaded_bookmarks),
                rounds=rounds_used,
                llm_calls=llm_calls,
                branch_rollbacks=branch_rollbacks,
                duplicate_searches_blocked=dup_searches_blocked,
                quote_repair_attempts=quote_repair_attempts,
                unverified_quote_rejected=unverified_quote_rejected,
                rejected_quote=rejected_quote_text,
                directive_leak_stripped=directive_stripped_any,
                directive_leak_rejected=final_directive_rejected,
                historical_directive_warnings=historical_directive_warnings,
                escalated_to_raw=False,
                r2_dense_searches_used=r2_dense_used,
                prompt_tokens_total=prompt_tokens_total,
                completion_tokens_total=completion_tokens_total,
                routing_thinking_tokens=routing_thinking_tokens,
                synthesis_thinking_tokens=synthesis_thinking_tokens,
                thinking_calls=thinking_calls,
                routing_calls=routing_calls,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                raw_response=final_raw,
                trace=trace,
            )

        # Final status classification (strictly driven by final outcome, never historical warnings)
        if unverified_quote_rejected:
            status: ReaderStatus = "rejected_unverified_quote"
        elif final_directive_rejected:
            status = "rejected_directive_leak"
        elif _is_abstention_answer(final_ans):
            status = "abstained"
        else:
            status = "answered"

        return AgenticReaderResult(
            doc_id=index.doc_id,
            source_sha256=index.source_sha256,
            route_mode="agentic_no_map",
            status=status,
            answer=final_ans,
            quote=final_quote,
            quote_verified=(final_q_ver.verified if final_q_ver is not None else None),
            quote_matched_chunk_ids=(final_q_ver.matched_chunk_ids if final_q_ver is not None else ()),
            loaded_chunk_ids=tuple(dict.fromkeys(loaded_chunk_ids)),
            loaded_bookmarks=tuple(loaded_bookmarks),
            rounds=rounds_used,
            llm_calls=llm_calls,
            branch_rollbacks=branch_rollbacks,
            duplicate_searches_blocked=dup_searches_blocked,
            quote_repair_attempts=quote_repair_attempts,
            unverified_quote_rejected=unverified_quote_rejected,
            rejected_quote=rejected_quote_text,
            directive_leak_stripped=directive_stripped_any,
            directive_leak_rejected=final_directive_rejected,
            historical_directive_warnings=historical_directive_warnings,
            escalated_to_raw=False,
            r2_dense_searches_used=r2_dense_used,
            prompt_tokens_total=prompt_tokens_total,
            completion_tokens_total=completion_tokens_total,
            routing_thinking_tokens=routing_thinking_tokens,
            synthesis_thinking_tokens=synthesis_thinking_tokens,
            thinking_calls=thinking_calls,
            routing_calls=routing_calls,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            raw_response=final_raw,
            trace=trace,
        )


__all__ = [
    "DEFAULT_BYPASS_MAX_TOKENS",
    "DEFAULT_EG2_MAX_SEQ_LEN",
    "DEFAULT_MIN_AGENTIC_TOKENS",
    "DEFAULT_SYNTHESIS_THINK_BUDGET",
    "MIN_SAFE_THINKING_BUDGET_TOKENS",
    "AgenticReaderConfig",
    "AgenticReaderResult",
    "AgenticVerbatimReader",
    "Eg2CpuQueryAdapter",
    "ExhaustiveScanSpec",
    "QuoteVerification",
    "Qwen4ReaderBackend",
    "ReaderBackend",
    "ReaderGeneration",
    "ReaderRouteMode",
    "ReaderStatus",
    "detect_exhaustive_scan_query",
    "extract_answer_and_quote",
    "is_raw_directive_leak",
    "norm_quote_text",
    "norm_search_key",
    "parse_reader_action",
    "route_reader_mode",
    "sanitize_final_answer",
    "verify_quote_verbatim",
]
