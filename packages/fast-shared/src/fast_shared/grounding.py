"""Opt-in 1-pass `QUOTE:/ANSWER:` prompting, parsing, and verbatim `_evidence` grounding (`fs-3s3b` Arm B).

Default off — zero runtime overhead or behavioral change for callers that do not opt in.
Pure Python stdlib (zero MLX/NumPy dependencies) so it runs identically in CPU tests,
extraction pipelines, and engine post-processing.

Capabilities:
  1. 1-pass `QUOTE:/ANSWER:` (`enable_thinking=False`) and compact `QUOTE:/WORK:/ANSWER:`
     (`<= 96` tok work budget for multi-step IPT arithmetic) prompt builders, including
     zero-cue mode (omitting oracle topic labels and Exhibit IDs).
  2. Strict `parse_quote_answer` parser rejecting raw agentic directive leaks
     (`^(SEARCH|LOAD|KEEP|REJECT)\\b`).
  3. Exact and whitespace/smart-quote/dash-normalized verbatim substring verification
     returning exact character offsets `(span_start, span_end)` in the original source text
     without fuzzy matching (`0%` fabricated quotes accepted).
  4. Grammar-locked `{"_evidence": str, "answer": Any}` JSON verification and
     multi-occurrence ambiguity / role-label disambiguation (`fs-3s3b` 2026-12-16).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import re
from typing import Any, Literal

__all__ = [
    "DEFAULT_MIN_QUOTE_CHARS",
    "DEFAULT_QUOTE_WORK_MAX_TOKENS",
    "DIRECTIVE_LEAK_RE",
    "ParsedQuoteAnswer",
    "RoleAmbiguityResult",
    "VerbatimEvidenceResult",
    "VerifiedEvidenceJsonResult",
    "VerifiedQuoteAnswerResult",
    "build_evidence_json_prompt",
    "build_evidence_json_schema",
    "build_quote_before_answer_prompt",
    "check_evidence_role_and_ambiguity",
    "detect_directive_leaks",
    "extract_verified_evidence_json",
    "parse_quote_answer",
    "strip_directive_lines",
    "verify_quote_answer_response",
    "verify_verbatim_evidence",
]

DEFAULT_MIN_QUOTE_CHARS: int = 3
DEFAULT_QUOTE_WORK_MAX_TOKENS: int = 96

# Case-sensitive raw uppercase agentic reader directive leak guard (`SEARCH|LOAD|KEEP|REJECT`).
DIRECTIVE_LEAK_RE = re.compile(r"^\s*(?:SEARCH|LOAD|KEEP|REJECT)\b")

_QUOTE_MARKER_RE = re.compile(
    r"(?:^|\n)\s*(?:[-*]\s*)?(?:\*\*)?QUOTE(?:\*\*)?\s*:(?:\*\*)?\s*",
    flags=re.IGNORECASE,
)
_WORK_MARKER_RE = re.compile(
    r"(?:^|\n)\s*(?:[-*]\s*)?(?:\*\*)?WORK(?:\*\*)?\s*:(?:\*\*)?\s*",
    flags=re.IGNORECASE,
)
_ANSWER_MARKER_RE = re.compile(
    r"(?:^|\n)\s*(?:[-*]\s*)?(?:\*\*)?ANSWER(?:\*\*)?\s*:(?:\*\*)?\s*",
    flags=re.IGNORECASE,
)


def _has_alnum(text: str) -> bool:
    """Unicode-aware alphanumeric check (supports ASCII, accented Latin, CJK, Cyrillic, etc.)."""
    return any(ch.isalnum() for ch in text)


def _contains_directive_leak_recursive(obj: Any) -> bool:
    """Recursively scan strings, mappings, and sequences for raw uppercase directive leaks."""
    if isinstance(obj, str):
        return bool(detect_directive_leaks(obj))
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if _contains_directive_leak_recursive(k) or _contains_directive_leak_recursive(v):
                return True
        return False
    if isinstance(obj, (list, tuple)):
        return any(_contains_directive_leak_recursive(item) for item in obj)
    return False

_CHAR_CANON_MAP: dict[str, str] = {
    "\u2018": "'",
    "\u2019": "'",
    "\u201a": "'",
    "\u201b": "'",
    "\u2032": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u201e": '"',
    "\u201f": '"',
    "\u2033": '"',
    "\u2010": "-",
    "\u2011": "-",
    "\u2012": "-",
    "\u2013": "-",
    "\u2014": "-",
    "\u2212": "-",
}


def _normalize_with_char_map(text: str) -> tuple[str, list[int], list[int]]:
    """Canonicalize smart quotes, Unicode dashes, and whitespace while tracking exact source offsets."""
    chars: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    ws_start: int | None = None
    ws_end: int = 0

    for idx, ch in enumerate(text):
        if ch.isspace():
            if chars:
                if ws_start is None:
                    ws_start = idx
                ws_end = idx + 1
            continue
        if ws_start is not None:
            chars.append(" ")
            starts.append(ws_start)
            ends.append(ws_end)
            ws_start = None
        chars.append(_CHAR_CANON_MAP.get(ch, ch))
        starts.append(idx)
        ends.append(idx + 1)

    return "".join(chars), starts, ends


def _normalize_text(text: str) -> str:
    norm, _, _ = _normalize_with_char_map(text)
    return norm


def _find_all_exact(haystack: str, needle: str) -> tuple[tuple[int, int], ...]:
    if not needle:
        return ()
    spans: list[tuple[int, int]] = []
    pos = 0
    nlen = len(needle)
    while True:
        idx = haystack.find(needle, pos)
        if idx < 0:
            break
        spans.append((idx, idx + nlen))
        pos = idx + nlen
    return tuple(spans)


def _find_all_normalized(
    norm_source: str,
    starts: list[int],
    ends: list[int],
    norm_needle: str,
) -> tuple[tuple[int, int], ...]:
    if not norm_needle:
        return ()
    spans: list[tuple[int, int]] = []
    pos = 0
    nlen = len(norm_needle)
    while True:
        idx = norm_source.find(norm_needle, pos)
        if idx < 0:
            break
        spans.append((starts[idx], ends[idx + nlen - 1]))
        pos = idx + nlen
    return tuple(spans)


def detect_directive_leaks(text: str) -> tuple[str, ...]:
    """Return all lines starting with a raw agentic directive (`SEARCH`, `LOAD`, `KEEP`, `REJECT`)."""
    if not text:
        return ()
    return tuple(ln.strip() for ln in text.splitlines() if DIRECTIVE_LEAK_RE.match(ln))


def strip_directive_lines(text: str) -> tuple[str, tuple[str, ...]]:
    """Strip raw leading agentic directive lines and return `(cleaned_text, stripped_lines)`."""
    if not text:
        return "", ()
    kept: list[str] = []
    stripped: list[str] = []
    for ln in text.splitlines():
        if DIRECTIVE_LEAK_RE.match(ln):
            stripped.append(ln.strip())
        else:
            kept.append(ln)
    return "\n".join(kept).strip(), tuple(stripped)


# ---------------------------------------------------------------------------
# 1. 1-Pass QUOTE:/ANSWER: & QUOTE:/WORK:/ANSWER: Prompting & Parsing
# ---------------------------------------------------------------------------


def build_quote_before_answer_prompt(
    question: str,
    *,
    mode: Literal["quote_answer", "quote_work_answer"] = "quote_answer",
    topic_label: str | None = None,
    zero_cue: bool = False,
    work_max_tokens: int = DEFAULT_QUOTE_WORK_MAX_TOKENS,
    source_reference: str = "the document above",
) -> str:
    """Build an opt-in 1-pass `QUOTE:/ANSWER:` (or compact `QUOTE:/WORK:/ANSWER:`) prompt.

    Designed for `enable_thinking=False`. When `zero_cue=True` (or `topic_label` is omitted),
    no oracle topic label or Exhibit ID is injected into the instruction.
    """
    q = str(question).strip()
    if not q:
        raise ValueError("question must be a non-empty string")
    if mode not in ("quote_answer", "quote_work_answer"):
        raise ValueError(f"mode must be 'quote_answer' or 'quote_work_answer', got {mode!r}")
    if isinstance(work_max_tokens, bool) or not isinstance(work_max_tokens, int) or work_max_tokens <= 0:
        raise ValueError(f"work_max_tokens must be a positive int, got {work_max_tokens!r}")
    if mode == "quote_work_answer" and work_max_tokens > DEFAULT_QUOTE_WORK_MAX_TOKENS:
        raise ValueError(
            f"work_max_tokens for compact QUOTE:/WORK:/ANSWER: must be <= {DEFAULT_QUOTE_WORK_MAX_TOKENS}, "
            f"got {work_max_tokens}"
        )
    src_ref = str(source_reference).strip() or "the document above"
    eff_topic = None if zero_cue else (str(topic_label).strip() or None if topic_label is not None else None)

    if eff_topic is not None:
        quote_clause = (
            f"first copy verbatim the exact sentence from {src_ref} that governs {eff_topic} "
            "on a line starting with 'QUOTE:'"
        )
    else:
        quote_clause = (
            f"first copy verbatim the exact sentence or clause from {src_ref} that governs the answer "
            "on a line starting with 'QUOTE:'"
        )

    if mode == "quote_answer":
        return (
            f"In one response, {quote_clause}, and then on a second line starting with "
            f"'ANSWER:' answer concisely: {q}"
        )
    return (
        f"In one response, {quote_clause}, then on a line starting with 'WORK:' show brief "
        f"step-by-step calculation (at most {work_max_tokens} tokens), and finally on a line "
        f"starting with 'ANSWER:' give the concise final answer: {q}"
    )


def build_evidence_json_schema(
    answer_schema: Mapping[str, Any] | None = None,
    *,
    evidence_field: str = "_evidence",
    answer_field: str = "answer",
    min_evidence_length: int = 1,
    require_role_evidence: bool = False,
    role_evidence_field: str = "_role_evidence",
) -> dict[str, Any]:
    """Build a grammar-lockable JSON Schema requiring verbatim `_evidence` before `answer`."""
    if not evidence_field or not answer_field or evidence_field == answer_field:
        raise ValueError("evidence_field and answer_field must be distinct non-empty strings")
    if isinstance(min_evidence_length, bool) or not isinstance(min_evidence_length, int) or min_evidence_length < 0:
        raise ValueError(f"min_evidence_length must be a non-negative int, got {min_evidence_length!r}")

    props: dict[str, Any] = {
        evidence_field: {"type": "string", "minLength": min_evidence_length},
    }
    required = [evidence_field]
    if require_role_evidence:
        if not role_evidence_field or role_evidence_field in (evidence_field, answer_field):
            raise ValueError("role_evidence_field must be distinct and non-empty")
        props[role_evidence_field] = {"type": "string", "minLength": min_evidence_length}
        required.append(role_evidence_field)
    props[answer_field] = (
        dict(answer_schema)
        if answer_schema is not None
        else {"type": ["string", "number", "boolean", "null"]}
    )
    required.append(answer_field)
    return {
        "type": "object",
        "properties": props,
        "required": required,
        "additionalProperties": False,
    }


def build_evidence_json_prompt(
    question: str,
    *,
    evidence_field: str = "_evidence",
    answer_field: str = "answer",
    require_role_evidence: bool = False,
    role_evidence_field: str = "_role_evidence",
    source_reference: str = "the document above",
) -> str:
    """Build a prompt instructing grammar-locked JSON with verbatim `_evidence` prior to `answer`."""
    q = str(question).strip()
    if not q:
        raise ValueError("question must be a non-empty string")
    src_ref = str(source_reference).strip() or "the document above"
    if require_role_evidence:
        fields_desc = (
            f'"{evidence_field}" (exact verbatim span from {src_ref} supporting the answer), '
            f'"{role_evidence_field}" (exact verbatim section/label heading from {src_ref} identifying its role), '
            f'and "{answer_field}" (concise answer, or null if unsupported)'
        )
    else:
        fields_desc = (
            f'"{evidence_field}" (exact verbatim span from {src_ref} supporting the answer) '
            f'and "{answer_field}" (concise answer, or null if unsupported)'
        )
    return f"Return a single JSON object with keys {fields_desc}. Question: {q}"


@dataclass(frozen=True)
class ParsedQuoteAnswer:
    """Structured parse of a 1-pass `QUOTE:/[WORK:]/ANSWER:` model response."""

    quote: str
    answer: str
    work: str | None
    has_quote_marker: bool
    has_work_marker: bool
    has_answer_marker: bool
    directive_leak_detected: bool
    directive_leaks: tuple[str, ...]
    valid_format: bool
    raw_text: str


def parse_quote_answer(
    text: str,
    *,
    require_work: bool = False,
    allow_work: bool = False,
    reject_directive_leaks: bool = True,
) -> ParsedQuoteAnswer:
    """Strictly parse `QUOTE:`, optional `WORK:`, and `ANSWER:` sections in causal order.

    Only splits on `WORK:` when `require_work=True` or `allow_work=True`, preventing
    verbatim source quotes containing a line starting with `WORK:` from being cleaved in
    plain `QUOTE:/ANSWER:` mode. Rejects raw uppercase agentic directive leaks
    (`^(SEARCH|LOAD|KEEP|REJECT)\\b`) by default (`valid_format=False`, cleared fields).
    """
    raw = str(text or "")
    raw_leaks = list(detect_directive_leaks(raw))

    if not reject_directive_leaks and raw_leaks:
        parse_src, _ = strip_directive_lines(raw)
    else:
        parse_src = raw

    q_matches = list(_QUOTE_MARKER_RE.finditer(parse_src))
    a_matches = list(_ANSWER_MARKER_RE.finditer(parse_src))

    m_q = q_matches[0] if q_matches else None
    m_a = a_matches[-1] if a_matches else None

    has_q = m_q is not None
    has_a = m_a is not None
    ordered_qa = bool(m_q is not None and m_a is not None and m_q.end() <= m_a.start())

    parse_work = bool(require_work or allow_work)
    m_w = None
    if parse_work:
        if ordered_qa and m_q is not None and m_a is not None:
            between = parse_src[m_q.end() : m_a.start()]
            w_matches = list(_WORK_MARKER_RE.finditer(between))
            if w_matches:
                m_w = (m_q.end() + w_matches[0].start(), m_q.end() + w_matches[0].end())
        elif has_q and m_q is not None and not has_a:
            after_q = parse_src[m_q.end() :]
            w_matches = list(_WORK_MARKER_RE.finditer(after_q))
            if w_matches:
                m_w = (m_q.end() + w_matches[0].start(), m_q.end() + w_matches[0].end())

    has_w = m_w is not None
    quote = ""
    work: str | None = None
    answer = ""

    if ordered_qa and m_q is not None and m_a is not None:
        if m_w is not None:
            quote = parse_src[m_q.end() : m_w[0]].strip()
            work = parse_src[m_w[1] : m_a.start()].strip()
        else:
            quote = parse_src[m_q.end() : m_a.start()].strip()
        answer = parse_src[m_a.end() :].strip()
    elif has_a and m_a is not None and not has_q:
        quote = parse_src[: m_a.start()].strip()
        answer = parse_src[m_a.end() :].strip()
    elif has_q and m_q is not None and not has_a:
        if m_w is not None:
            quote = parse_src[m_q.end() : m_w[0]].strip()
            work = parse_src[m_w[1] :].strip()
        else:
            quote = parse_src[m_q.end() :].strip()

    # Check inline directive leaks immediately following QUOTE:/WORK:/ANSWER: markers.
    for seg in (quote, work or "", answer):
        if seg and DIRECTIVE_LEAK_RE.match(seg):
            first_ln = seg.splitlines()[0].strip()
            if first_ln not in raw_leaks:
                raw_leaks.append(first_ln)

    leaks_tup = tuple(raw_leaks)
    leak_detected = bool(leaks_tup)

    if leak_detected and reject_directive_leaks:
        return ParsedQuoteAnswer(
            quote="",
            answer="",
            work=None,
            has_quote_marker=has_q,
            has_work_marker=has_w,
            has_answer_marker=has_a,
            directive_leak_detected=True,
            directive_leaks=leaks_tup,
            valid_format=False,
            raw_text=raw,
        )

    if leak_detected and not reject_directive_leaks:
        quote, _ = strip_directive_lines(quote)
        if work is not None:
            work, _ = strip_directive_lines(work)
        answer, _ = strip_directive_lines(answer)

    valid_format = bool(
        ordered_qa
        and bool(quote)
        and bool(answer)
        and ((not require_work) or (has_w and bool(work)))
    )
    return ParsedQuoteAnswer(
        quote=quote,
        answer=answer,
        work=work,
        has_quote_marker=has_q,
        has_work_marker=has_w,
        has_answer_marker=has_a,
        directive_leak_detected=leak_detected,
        directive_leaks=leaks_tup,
        valid_format=valid_format,
        raw_text=raw,
    )


# ---------------------------------------------------------------------------
# 2. Verbatim Evidence Locking & Role/Ambiguity Checks
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VerbatimEvidenceResult:
    """Result of verifying a candidate quote verbatim against `source_text`."""

    verified: bool
    quote: str
    matched_text: str | None
    span_start: int | None
    span_end: int | None
    match_mode: str
    occurrence_count: int
    all_spans: tuple[tuple[int, int], ...]
    reason: str


def verify_verbatim_evidence(
    quote: str,
    source_text: str,
    *,
    min_quote_chars: int = DEFAULT_MIN_QUOTE_CHARS,
    require_alnum: bool = True,
    reject_directive_leaks: bool = True,
) -> VerbatimEvidenceResult:
    """Verify `quote` verbatim against `source_text` and return exact `(span_start, span_end)`.

    Merges exact and whitespace/smart-quote/dash-normalized occurrences so OCR-variant
    duplicates are always reflected in `occurrence_count` and `all_spans`. Never applies
    fuzzy/edit-distance matching (`0%` fabricated quotes pass).
    """
    if isinstance(min_quote_chars, bool) or not isinstance(min_quote_chars, int) or min_quote_chars < 1:
        raise ValueError(f"min_quote_chars must be an int >= 1, got {min_quote_chars!r}")
    raw_quote = "" if quote is None else str(quote)
    raw_source = "" if source_text is None else str(source_text)

    if not raw_source:
        return VerbatimEvidenceResult(
            verified=False,
            quote=raw_quote,
            matched_text=None,
            span_start=None,
            span_end=None,
            match_mode="unverified",
            occurrence_count=0,
            all_spans=(),
            reason="empty_source",
        )
    if not raw_quote.strip():
        return VerbatimEvidenceResult(
            verified=False,
            quote=raw_quote,
            matched_text=None,
            span_start=None,
            span_end=None,
            match_mode="unverified",
            occurrence_count=0,
            all_spans=(),
            reason="empty_quote",
        )
    if reject_directive_leaks and detect_directive_leaks(raw_quote):
        return VerbatimEvidenceResult(
            verified=False,
            quote=raw_quote,
            matched_text=None,
            span_start=None,
            span_end=None,
            match_mode="unverified",
            occurrence_count=0,
            all_spans=(),
            reason="directive_leak",
        )

    norm_quote = _normalize_text(raw_quote)
    if len(norm_quote) < min_quote_chars:
        return VerbatimEvidenceResult(
            verified=False,
            quote=raw_quote,
            matched_text=None,
            span_start=None,
            span_end=None,
            match_mode="unverified",
            occurrence_count=0,
            all_spans=(),
            reason="quote_too_short",
        )
    if require_alnum and not _has_alnum(norm_quote):
        return VerbatimEvidenceResult(
            verified=False,
            quote=raw_quote,
            matched_text=None,
            span_start=None,
            span_end=None,
            match_mode="unverified",
            occurrence_count=0,
            all_spans=(),
            reason="punctuation_only_quote",
        )

    # Compute exact AND whitespace/smart-quote/dash-normalized spans and merge (deduplicated)
    # so OCR-variant duplicates (e.g., line-wrapped dates) are never hidden by an exact hit.
    exact_spans = _find_all_exact(raw_source, raw_quote)
    norm_source, starts, ends = _normalize_with_char_map(raw_source)
    norm_spans = _find_all_normalized(norm_source, starts, ends, norm_quote)

    if exact_spans:
        # Merge normalized spans without double-counting an exact hit whose raw_quote
        # carried leading/trailing whitespace (trimmed during normalization).
        extra_norm = [
            (ns, ne)
            for ns, ne in norm_spans
            if not any(
                es <= ns
                and ne <= ee
                and (es == ns or raw_source[es:ns].isspace())
                and (ne == ee or raw_source[ne:ee].isspace())
                for es, ee in exact_spans
            )
        ]
        merged_spans = tuple(sorted(set(exact_spans) | set(extra_norm)))
        s0, e0 = exact_spans[0]
        return VerbatimEvidenceResult(
            verified=True,
            quote=raw_quote,
            matched_text=raw_source[s0:e0],
            span_start=s0,
            span_end=e0,
            match_mode="exact",
            occurrence_count=len(merged_spans),
            all_spans=merged_spans,
            reason="ok",
        )

    if norm_spans:
        s0, e0 = norm_spans[0]
        return VerbatimEvidenceResult(
            verified=True,
            quote=raw_quote,
            matched_text=raw_source[s0:e0],
            span_start=s0,
            span_end=e0,
            match_mode="normalized",
            occurrence_count=len(norm_spans),
            all_spans=norm_spans,
            reason="ok",
        )

    # Stage 3: Single symmetric outer wrapper quote unwrap ("..." or '...') when model wrapped QUOTE.
    if len(norm_quote) >= 3 and (
        (norm_quote[0] == '"' and norm_quote[-1] == '"')
        or (norm_quote[0] == "'" and norm_quote[-1] == "'")
    ):
        unwrapped = norm_quote[1:-1].strip()
        if (
            len(unwrapped) >= min_quote_chars
            and (not require_alnum or _has_alnum(unwrapped))
            and (not reject_directive_leaks or not detect_directive_leaks(unwrapped))
        ):
            unwrap_spans = _find_all_normalized(norm_source, starts, ends, unwrapped)
            if unwrap_spans:
                s0, e0 = unwrap_spans[0]
                return VerbatimEvidenceResult(
                    verified=True,
                    quote=raw_quote,
                    matched_text=raw_source[s0:e0],
                    span_start=s0,
                    span_end=e0,
                    match_mode="normalized_unquoted",
                    occurrence_count=len(unwrap_spans),
                    all_spans=unwrap_spans,
                    reason="ok",
                )

    return VerbatimEvidenceResult(
        verified=False,
        quote=raw_quote,
        matched_text=None,
        span_start=None,
        span_end=None,
        match_mode="unverified",
        occurrence_count=0,
        all_spans=(),
        reason="not_found",
    )


@dataclass(frozen=True)
class RoleAmbiguityResult:
    """Result of checking multi-occurrence ambiguity & role/section disambiguation (`fs-3s3b`)."""

    passed: bool
    ambiguous: bool
    value_occurrences: int
    value_spans: tuple[tuple[int, int], ...]
    role_verified: bool
    role_span: tuple[int, int] | None
    evidence_covers_role: bool
    resolved_span: tuple[int, int] | None
    reason: str


def _contains_any_role_label(text: str, required_role_labels: Sequence[str]) -> bool:
    if not required_role_labels:
        return True
    norm_low = _normalize_text(text).lower()
    for lbl in required_role_labels:
        lbl_norm = _normalize_text(str(lbl)).lower()
        if lbl_norm and lbl_norm in norm_low:
            return True
    return False


def check_evidence_role_and_ambiguity(
    source_text: str,
    value_text: str,
    evidence: VerbatimEvidenceResult,
    *,
    role_evidence: str | None = None,
    required_role_labels: Sequence[str] = (),
    max_role_distance_chars: int | None = None,
    role_precedes_evidence: bool = False,
    require_value_in_evidence: bool = True,
) -> RoleAmbiguityResult:
    """Refuse ambiguous duplicate values unless role/section evidence uniquely identifies the field.

    Addresses multi-occurrence values (e.g., duplicate dates where a schedule date can
    masquerade as a notice header date unless the quote or verified section heading pins
    its role and source location, per `fs-3s3b` 2026-12-16). When `require_value_in_evidence=False`
    (e.g., normalized ISO dates `"2026-07-14"` or boolean answers `"yes"`), skips verbatim
    value-in-source/evidence substring checks and tracks ambiguity via `evidence.all_spans`.
    """
    if max_role_distance_chars is not None and (
        isinstance(max_role_distance_chars, bool)
        or not isinstance(max_role_distance_chars, int)
        or max_role_distance_chars < 0
    ):
        raise ValueError(
            f"max_role_distance_chars must be a non-negative integer or None, got {max_role_distance_chars!r}"
        )

    if not evidence.verified or evidence.matched_text is None:
        return RoleAmbiguityResult(
            passed=False,
            ambiguous=False,
            value_occurrences=0,
            value_spans=(),
            role_verified=False,
            role_span=None,
            evidence_covers_role=False,
            resolved_span=None,
            reason="evidence_unverified",
        )

    if require_value_in_evidence:
        val_check = verify_verbatim_evidence(
            value_text, source_text, min_quote_chars=1, require_alnum=False, reject_directive_leaks=False
        )
        if not val_check.verified:
            return RoleAmbiguityResult(
                passed=False,
                ambiguous=False,
                value_occurrences=0,
                value_spans=(),
                role_verified=False,
                role_span=None,
                evidence_covers_role=False,
                resolved_span=None,
                reason="value_not_in_source",
            )

        val_in_ev = verify_verbatim_evidence(
            value_text, evidence.matched_text, min_quote_chars=1, require_alnum=False, reject_directive_leaks=False
        )
        if not val_in_ev.verified:
            return RoleAmbiguityResult(
                passed=False,
                ambiguous=False,
                value_occurrences=val_check.occurrence_count,
                value_spans=val_check.all_spans,
                role_verified=False,
                role_span=None,
                evidence_covers_role=False,
                resolved_span=None,
                reason="value_not_in_evidence",
            )
        value_occ = val_check.occurrence_count
        value_spans = val_check.all_spans
    else:
        value_occ = evidence.occurrence_count
        value_spans = evidence.all_spans

    role_ev_res: VerbatimEvidenceResult | None = None
    if role_evidence is not None:
        role_ev_res = verify_verbatim_evidence(role_evidence, source_text, min_quote_chars=1)
        if not role_ev_res.verified:
            return RoleAmbiguityResult(
                passed=False,
                ambiguous=False,
                value_occurrences=value_occ,
                value_spans=value_spans,
                role_verified=False,
                role_span=None,
                evidence_covers_role=False,
                resolved_span=None,
                reason="role_evidence_unverified",
            )

    ev_has_role = bool(required_role_labels) and _contains_any_role_label(
        evidence.matched_text, required_role_labels
    )
    role_ev_has_role = (
        role_ev_res is not None
        and role_ev_res.matched_text is not None
        and _contains_any_role_label(role_ev_res.matched_text, required_role_labels)
    )
    role_verified = (not required_role_labels) or ev_has_role or role_ev_has_role

    # Determine whether the evidence span uniquely resolves one source occurrence.
    resolved_span: tuple[int, int] | None = None
    resolved_role_span: tuple[int, int] | None = (
        (role_ev_res.span_start, role_ev_res.span_end)
        if (role_ev_res is not None and role_ev_res.span_start is not None and role_ev_res.span_end is not None)
        else None
    )

    if evidence.occurrence_count == 1:
        assert evidence.span_start is not None and evidence.span_end is not None
        resolved_span = (evidence.span_start, evidence.span_end)
        if role_ev_res is not None and (max_role_distance_chars is not None or role_precedes_evidence):
            preceding_roles = [
                rs
                for rs in role_ev_res.all_spans
                if (not role_precedes_evidence or rs[0] <= resolved_span[0])
            ]
            if max_role_distance_chars is not None:
                matching_roles = [
                    rs
                    for rs in preceding_roles
                    if (
                        0
                        if (rs[0] <= resolved_span[1] and resolved_span[0] <= rs[1])
                        else min(abs(resolved_span[0] - rs[1]), abs(rs[0] - resolved_span[1]))
                    )
                    <= max_role_distance_chars
                ]
            else:
                matching_roles = preceding_roles
            if not matching_roles:
                fail_reason = (
                    "role_order_violated"
                    if (role_precedes_evidence and not preceding_roles)
                    else "role_distance_exceeded"
                )
                return RoleAmbiguityResult(
                    passed=False,
                    ambiguous=True,
                    value_occurrences=value_occ,
                    value_spans=value_spans,
                    role_verified=False,
                    role_span=None,
                    evidence_covers_role=ev_has_role,
                    resolved_span=None,
                    reason=fail_reason,
                )
            resolved_role_span = matching_roles[0]
    else:
        # Quoted evidence itself occurs multiple times in source_text -> ambiguous unless
        # paired with a verified role_evidence and proximity bound that uniquely selects 1 occurrence.
        if role_ev_res is None or max_role_distance_chars is None:
            return RoleAmbiguityResult(
                passed=False,
                ambiguous=True,
                value_occurrences=value_occ,
                value_spans=value_spans,
                role_verified=role_verified,
                role_span=resolved_role_span,
                evidence_covers_role=ev_has_role,
                resolved_span=None,
                reason="ambiguous_multiple_occurrences",
            )
        paired: list[tuple[tuple[int, int], tuple[int, int]]] = []
        for es in evidence.all_spans:
            for rs in role_ev_res.all_spans:
                if role_precedes_evidence and rs[0] > es[0]:
                    continue
                dist = 0 if (rs[0] <= es[1] and es[0] <= rs[1]) else min(abs(es[0] - rs[1]), abs(rs[0] - es[1]))
                if dist <= max_role_distance_chars:
                    paired.append((es, rs))
        unique_ev_spans = sorted({p[0] for p in paired})
        if len(unique_ev_spans) != 1:
            return RoleAmbiguityResult(
                passed=False,
                ambiguous=True,
                value_occurrences=value_occ,
                value_spans=value_spans,
                role_verified=role_verified,
                role_span=None,
                evidence_covers_role=ev_has_role,
                resolved_span=None,
                reason="ambiguous_multiple_occurrences",
            )
        resolved_span = unique_ev_spans[0]
        resolved_role_span = next(rs for es, rs in paired if es == resolved_span)

    if not role_verified:
        return RoleAmbiguityResult(
            passed=False,
            ambiguous=(value_occ > 1),
            value_occurrences=value_occ,
            value_spans=value_spans,
            role_verified=False,
            role_span=resolved_role_span,
            evidence_covers_role=ev_has_role,
            resolved_span=resolved_span,
            reason="missing_role_evidence",
        )

    return RoleAmbiguityResult(
        passed=True,
        ambiguous=False,
        value_occurrences=value_occ,
        value_spans=value_spans,
        role_verified=role_verified,
        role_span=resolved_role_span,
        evidence_covers_role=ev_has_role,
        resolved_span=resolved_span,
        reason="ok",
    )


def _strict_unique_json_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON key: {k!r}")
        out[k] = v
    return out


@dataclass(frozen=True)
class VerifiedEvidenceJsonResult:
    """Result of verifying grammar-locked `{"_evidence": str, "answer": Any}` JSON."""

    verified: bool
    status: str
    raw_answer: Any
    safe_answer: Any
    abstained: bool
    evidence: VerbatimEvidenceResult | None
    role_check: RoleAmbiguityResult | None
    directive_leak_detected: bool
    span_start: int | None
    span_end: int | None
    reason: str


def extract_verified_evidence_json(
    raw_output: str | Mapping[str, Any],
    source_text: str,
    *,
    evidence_field: str = "_evidence",
    answer_field: str = "answer",
    role_evidence_field: str | None = None,
    required_role_labels: Sequence[str] = (),
    max_role_distance_chars: int | None = None,
    role_precedes_evidence: bool = False,
    require_value_in_evidence: bool = False,
    min_quote_chars: int = DEFAULT_MIN_QUOTE_CHARS,
    reject_directive_leaks: bool = True,
) -> VerifiedEvidenceJsonResult:
    """Verify raw grammar-locked `{"_evidence", "answer"}` JSON against `source_text`.

    Expects raw JSON (grammar-locked mode, without markdown fences) or a parsed mapping.
    Rejects and nulls (`safe_answer=None`) ungrounded inventions, fabricated quotes,
    duplicate/invalid JSON, recursive directive leaks, missing configured role evidence,
    and ambiguous duplicate-value mappings. Abstentions (`answer is None`) always return
    `verified=False, status="abstained", abstained=True` (never `verified=True`).
    """
    if isinstance(raw_output, Mapping):
        obj = dict(raw_output)
    elif isinstance(raw_output, str):
        try:
            parsed = json.loads(raw_output, object_pairs_hook=_strict_unique_json_pairs)
        except (json.JSONDecodeError, ValueError) as exc:
            return VerifiedEvidenceJsonResult(
                verified=False,
                status="rejected_invalid_json",
                raw_answer=None,
                safe_answer=None,
                abstained=False,
                evidence=None,
                role_check=None,
                directive_leak_detected=bool(detect_directive_leaks(raw_output)),
                span_start=None,
                span_end=None,
                reason=f"invalid_json: {exc}",
            )
        if not isinstance(parsed, dict):
            return VerifiedEvidenceJsonResult(
                verified=False,
                status="rejected_invalid_json",
                raw_answer=None,
                safe_answer=None,
                abstained=False,
                evidence=None,
                role_check=None,
                directive_leak_detected=False,
                span_start=None,
                span_end=None,
                reason="json_not_object",
            )
        obj = parsed
    else:
        return VerifiedEvidenceJsonResult(
            verified=False,
            status="rejected_invalid_json",
            raw_answer=None,
            safe_answer=None,
            abstained=False,
            evidence=None,
            role_check=None,
            directive_leak_detected=False,
            span_start=None,
            span_end=None,
            reason=f"unsupported_input_type: {type(raw_output).__name__}",
        )

    if evidence_field not in obj or answer_field not in obj:
        return VerifiedEvidenceJsonResult(
            verified=False,
            status="rejected_missing_fields",
            raw_answer=obj.get(answer_field),
            safe_answer=None,
            abstained=False,
            evidence=None,
            role_check=None,
            directive_leak_detected=False,
            span_start=None,
            span_end=None,
            reason="missing_required_fields",
        )

    raw_ev = obj[evidence_field]
    raw_ans = obj[answer_field]
    raw_role_ev = obj.get(role_evidence_field) if role_evidence_field else None

    if raw_ev is not None and not isinstance(raw_ev, str):
        return VerifiedEvidenceJsonResult(
            verified=False,
            status="rejected_invalid_evidence_type",
            raw_answer=raw_ans,
            safe_answer=None,
            abstained=False,
            evidence=None,
            role_check=None,
            directive_leak_detected=False,
            span_start=None,
            span_end=None,
            reason="evidence_not_str",
        )
    if raw_role_ev is not None and not isinstance(raw_role_ev, str):
        return VerifiedEvidenceJsonResult(
            verified=False,
            status="rejected_invalid_evidence_type",
            raw_answer=raw_ans,
            safe_answer=None,
            abstained=False,
            evidence=None,
            role_check=None,
            directive_leak_detected=False,
            span_start=None,
            span_end=None,
            reason="role_evidence_not_str",
        )

    ev_str = raw_ev or ""
    leak_hit = bool(
        detect_directive_leaks(ev_str)
        or _contains_directive_leak_recursive(raw_ans)
        or (isinstance(raw_role_ev, str) and detect_directive_leaks(raw_role_ev))
    )
    if leak_hit and reject_directive_leaks:
        return VerifiedEvidenceJsonResult(
            verified=False,
            status="rejected_directive_leak",
            raw_answer=raw_ans,
            safe_answer=None,
            abstained=False,
            evidence=None,
            role_check=None,
            directive_leak_detected=True,
            span_start=None,
            span_end=None,
            reason="directive_leak",
        )

    # Explicit abstention (`answer is None`): never return `verified=True` alongside `abstained=True`.
    if raw_ans is None:
        if not ev_str.strip():
            return VerifiedEvidenceJsonResult(
                verified=False,
                status="abstained",
                raw_answer=None,
                safe_answer=None,
                abstained=True,
                evidence=None,
                role_check=None,
                directive_leak_detected=leak_hit,
                span_start=None,
                span_end=None,
                reason="explicit_abstention",
            )
        abst_ev = verify_verbatim_evidence(
            ev_str,
            source_text,
            min_quote_chars=min_quote_chars,
            reject_directive_leaks=reject_directive_leaks,
        )
        return VerifiedEvidenceJsonResult(
            verified=False,
            status="abstained" if abst_ev.verified else "rejected_ungrounded",
            raw_answer=None,
            safe_answer=None,
            abstained=True,
            evidence=abst_ev,
            role_check=None,
            directive_leak_detected=leak_hit,
            span_start=abst_ev.span_start if abst_ev.verified else None,
            span_end=abst_ev.span_end if abst_ev.verified else None,
            reason="abstained_with_evidence" if abst_ev.verified else f"evidence_{abst_ev.reason}",
        )

    # When `role_evidence_field` is explicitly configured, require it to be present and non-empty.
    if role_evidence_field is not None and (
        role_evidence_field not in obj or not isinstance(raw_role_ev, str) or not raw_role_ev.strip()
    ):
        return VerifiedEvidenceJsonResult(
            verified=False,
            status="rejected_missing_role_evidence",
            raw_answer=raw_ans,
            safe_answer=None,
            abstained=False,
            evidence=None,
            role_check=None,
            directive_leak_detected=leak_hit,
            span_start=None,
            span_end=None,
            reason="missing_role_evidence_field",
        )

    ev_res = verify_verbatim_evidence(
        ev_str,
        source_text,
        min_quote_chars=min_quote_chars,
        reject_directive_leaks=reject_directive_leaks,
    )
    if not ev_res.verified:
        return VerifiedEvidenceJsonResult(
            verified=False,
            status="rejected_ungrounded",
            raw_answer=raw_ans,
            safe_answer=None,
            abstained=False,
            evidence=ev_res,
            role_check=None,
            directive_leak_detected=leak_hit,
            span_start=None,
            span_end=None,
            reason=f"evidence_{ev_res.reason}",
        )

    role_res: RoleAmbiguityResult | None = None
    span_start, span_end = ev_res.span_start, ev_res.span_end
    need_role_check = bool(
        require_value_in_evidence
        or required_role_labels
        or role_evidence_field is not None
        or max_role_distance_chars is not None
    )
    if need_role_check:
        role_res = check_evidence_role_and_ambiguity(
            source_text,
            str(raw_ans),
            ev_res,
            role_evidence=raw_role_ev,
            required_role_labels=required_role_labels,
            max_role_distance_chars=max_role_distance_chars,
            role_precedes_evidence=role_precedes_evidence,
            require_value_in_evidence=require_value_in_evidence,
        )
        if not role_res.passed:
            return VerifiedEvidenceJsonResult(
                verified=False,
                status="rejected_ambiguous" if role_res.ambiguous else "rejected_role_unverified",
                raw_answer=raw_ans,
                safe_answer=None,
                abstained=False,
                evidence=ev_res,
                role_check=role_res,
                directive_leak_detected=leak_hit,
                span_start=None,
                span_end=None,
                reason=role_res.reason,
            )
        if role_res.resolved_span is not None:
            span_start, span_end = role_res.resolved_span

    return VerifiedEvidenceJsonResult(
        verified=True,
        status="verified",
        raw_answer=raw_ans,
        safe_answer=raw_ans,
        abstained=False,
        evidence=ev_res,
        role_check=role_res,
        directive_leak_detected=leak_hit,
        span_start=span_start,
        span_end=span_end,
        reason="ok",
    )


@dataclass(frozen=True)
class VerifiedQuoteAnswerResult:
    """Combined 1-pass `QUOTE:/[WORK:]/ANSWER:` parse + verbatim source verification receipt."""

    verified: bool
    status: str
    parsed: ParsedQuoteAnswer
    evidence: VerbatimEvidenceResult | None
    role_check: RoleAmbiguityResult | None
    safe_answer: str | None
    span_start: int | None
    span_end: int | None
    reason: str


def verify_quote_answer_response(
    raw_text: str,
    source_text: str,
    *,
    require_work: bool = False,
    allow_work: bool = False,
    reject_directive_leaks: bool = True,
    min_quote_chars: int = DEFAULT_MIN_QUOTE_CHARS,
    required_role_labels: Sequence[str] = (),
    role_evidence: str | None = None,
    max_role_distance_chars: int | None = None,
    role_precedes_evidence: bool = False,
    require_value_in_evidence: bool = False,
) -> VerifiedQuoteAnswerResult:
    """Parse a 1-pass `QUOTE:/[WORK:]/ANSWER:` response and lock its quote verbatim to `source_text`."""
    parsed = parse_quote_answer(
        raw_text,
        require_work=require_work,
        allow_work=allow_work,
        reject_directive_leaks=reject_directive_leaks,
    )
    if parsed.directive_leak_detected and reject_directive_leaks:
        return VerifiedQuoteAnswerResult(
            verified=False,
            status="rejected_directive_leak",
            parsed=parsed,
            evidence=None,
            role_check=None,
            safe_answer=None,
            span_start=None,
            span_end=None,
            reason="directive_leak",
        )
    if not parsed.valid_format:
        return VerifiedQuoteAnswerResult(
            verified=False,
            status="rejected_invalid_format",
            parsed=parsed,
            evidence=None,
            role_check=None,
            safe_answer=None,
            span_start=None,
            span_end=None,
            reason="invalid_quote_answer_format",
        )

    ev_res = verify_verbatim_evidence(
        parsed.quote,
        source_text,
        min_quote_chars=min_quote_chars,
        reject_directive_leaks=reject_directive_leaks,
    )
    if not ev_res.verified:
        return VerifiedQuoteAnswerResult(
            verified=False,
            status="rejected_ungrounded",
            parsed=parsed,
            evidence=ev_res,
            role_check=None,
            safe_answer=None,
            span_start=None,
            span_end=None,
            reason=f"evidence_{ev_res.reason}",
        )

    role_res: RoleAmbiguityResult | None = None
    span_start, span_end = ev_res.span_start, ev_res.span_end
    if (
        require_value_in_evidence
        or required_role_labels
        or role_evidence is not None
        or max_role_distance_chars is not None
    ):
        role_res = check_evidence_role_and_ambiguity(
            source_text,
            parsed.answer,
            ev_res,
            role_evidence=role_evidence,
            required_role_labels=required_role_labels,
            max_role_distance_chars=max_role_distance_chars,
            role_precedes_evidence=role_precedes_evidence,
            require_value_in_evidence=require_value_in_evidence,
        )
        if not role_res.passed:
            return VerifiedQuoteAnswerResult(
                verified=False,
                status="rejected_ambiguous" if role_res.ambiguous else "rejected_role_unverified",
                parsed=parsed,
                evidence=ev_res,
                role_check=role_res,
                safe_answer=None,
                span_start=None,
                span_end=None,
                reason=role_res.reason,
            )
        if role_res.resolved_span is not None:
            span_start, span_end = role_res.resolved_span

    return VerifiedQuoteAnswerResult(
        verified=True,
        status="verified",
        parsed=parsed,
        evidence=ev_res,
        role_check=role_res,
        safe_answer=parsed.answer,
        span_start=span_start,
        span_end=span_end,
        reason="ok",
    )
