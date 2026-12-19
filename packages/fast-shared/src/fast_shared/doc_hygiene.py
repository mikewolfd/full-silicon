"""Pure-stdlib document text hygiene and structural PDF packet boundary core.

Unifies Tier-0 text/OCR encoding hygiene (`HygieneResult`, `strip_invisible`,
`check_text_hygiene`, including PDFium word-internal `0x02` soft-hyphen stripping)
and zero-GPU structural PDF packet boundary detection with pluggable domain
detectors and configurable score aggregation (`aggregate="sum"` vs `"max"`).

Strictly Python standard library only (zero MLX, zero NumPy, zero cross-package
imports) so `fast-ocr` and `fast-decision-models` share one canonical source of
truth without violating isolation or latency budgets.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import math
import re
import statistics
from typing import Any, Literal
import unicodedata

HygieneStatus = Literal["usable", "unusable_ocr"]
AggregateMode = Literal["sum", "max"]
CorrespondenceMode = Literal["salutation", "honorable"]

_CONTROL_GARBLE_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ufffd]")
_PDFIUM_SOFT_HYPHEN_RE = re.compile(r"(?<=\w)\x02(?=\w|\r?\n)")
_PDFIUM_LINE_END_SOFT_HYPHEN_RE = re.compile(r"(?<=\w)\x02$")
_INVISIBLE_CHAR_RE = re.compile(r"[\u202a-\u202e\u2066-\u2069\u200b\u200e\u200f\u2060\ufeff\u00ad]")
_MOJIBAKE_RE = re.compile(
    r"(?:\u00c3[\x80-\xbf\u00a0-\u00ff]|\u00c2[\x80-\xbf\u00a0-\u00ff]"
    r"|\u00e2\u20ac[\x80-\xbf\u0152-\u017e\u2018-\u203a\u2122]?|\u00d0[\x80-\xbf]|\u00ef\u00bf\u00bd)"
)
_COLLAPSE_FILL_RE = re.compile(r"([_\-.=*~+])\1{3,}")
_WORD_RE = re.compile(r"[a-z0-9]{3,}")

# Unified cohesive single-container guards.
_SPEAKER_TURN_RE = re.compile(
    r"^\s*(?:The\s+(?:CHAIR|CHAIRMAN|CHAIRWOMAN|ACTING\s+CHAIR|CLERK|PRESIDING\s+OFFICER)|"
    r"(?:Mr\.|Mrs\.|Ms\.|Dr\.|Senator|Representative|Chairman|Chairwoman|Chair|Vice\s+Chair)"
    r"\s+[A-Z][A-Za-z'\-\. ]{1,28})\.\s",
    re.MULTILINE,
)
_COHESIVE_REPORT_RE = re.compile(
    r"(?:\b(?:[HS]\.\s*REPT\.|CONFERENCE\s+REPORT|ANNUAL\s+CONSOLIDATED\s+REPORT|UNION\s+CALENDAR|CALENDAR\s+NO\.)\b|"
    r"REPORT\s+\[\s*To\s+accompany|submitted\s+the\s+following\s+R\s*E\s*P\s*O\s*R\s*T|"
    r"Committed\s+to\s+the\s+[A-Za-z]+\s+of\s+the\s+Whole\s+House)",
    re.IGNORECASE | re.DOTALL,
)
_QUESTIONNAIRE_RE = re.compile(
    r"\b(?:QUESTIONNAIRE\s+FOR\s+(?:JUDICIAL|NON-JUDICIAL|TECHNICAL)\s+NOMINEES|ADVANCE\s+POLICY\s+QUESTIONS)\b",
    re.IGNORECASE,
)
_QFR_DOC_RE = re.compile(r"\b(?:QUESTIONS\s+FOR\s+THE\s+RECORD|RESPONSES\s+TO\s+QUESTIONS)\b", re.IGNORECASE)
_QFR_QA_RE = re.compile(r"^\s*(?:Question|Q\d+|Response:|Answer:)", re.IGNORECASE | re.MULTILINE)

# Page-number extraction rules (top/bottom edges; explicit markers prioritized over bare ints).
_PG_EXPLICIT_RE = re.compile(
    r"^(?:[-\u2013\u2014\s]*)(?:Page\s+(\d{1,3})(?:\s+of\s+\d{1,3})?|-+\s*(\d{1,3})\s*-+|\[(\d{1,3})\])"
    r"(?:[-\u2013\u2014\s]*)$",
    re.IGNORECASE,
)
_PG_BARE_INT_RE = re.compile(r"^(\d{1,3})$")

# Multi-letter correspondence cues.
_LETTER_SAL_RE = re.compile(
    r"^\s*Dear\s+(?:Mr\.|Mrs\.|Ms\.|Dr\.|Chair(?:man|woman)?|Ranking\s+Member|Senator|Representative|"
    r"Director|Administrator|Commissioner|Secretary|President|Governor|Mayor|Members|Colleagues|"
    r"To\s+Whom|[A-Z][a-zA-Z'\.\- ]{1,50})[:,]\s*$",
    re.MULTILINE,
)
_LETTER_CLOSE_RE = re.compile(
    r"^\s*(?:Sincerely|Respectfully(?:\s+yours)?|Very\s+truly\s+yours|Best\s+regards),?\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_RUNNING_PAGE_HDR_RE = re.compile(r"The\s+Honorable\s+[A-Z].*?-\s*Page\s+\d+", re.IGNORECASE)
_HONORABLE_ADDRESSEE_RE = re.compile(r"The\s+Honorable\s+([A-Z][a-zA-Z\.\- ]{3,35})")
_INLINE_PREFIX_RE = re.compile(
    r"^(?:see|in|at|of|under|pursuant\s+to|according\s+to|attached\s+(?:as|hereto)|"
    r"referenced\s+in|described\s+in|and|or)\b",
    re.IGNORECASE,
)

# Exhibit divider and appended independent masthead cues.
_EXHIBIT_DIVIDER_RE = re.compile(
    r"^\s*(?:Exhibit|Attachment|Enclosure|Tab|Appendix)\s+[A-Z0-9]{1,4}\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_EXHIBIT_TOP_HEAD_RE = re.compile(
    r"^\s*(?:EXHIBIT|ATTACHMENT|ENCLOSURE)\s+[A-Z0-9]{1,4}(?:\s*[:\-]\s*.*)?$",
    re.MULTILINE,
)
_EMAIL_FROM_RE = re.compile(r"^\s*From:\s+.*@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", re.IGNORECASE | re.MULTILINE)
_EMAIL_SUBJECT_RE = re.compile(r"^\s*Subject:\s+", re.IGNORECASE | re.MULTILINE)
_EMAIL_META_RE = re.compile(r"^\s*(?:To|Date|Sent):\s+", re.IGNORECASE | re.MULTILINE)
_PRESS_MASTHEAD_RE = re.compile(r"^\s*FOR\s+IMMEDIATE\s+RELEASE\b", re.IGNORECASE | re.MULTILINE)
_NON_AUTHOR_STATEMENT_RE = re.compile(
    r"\bstatement\s+of\s+(?:general\s+performance|purpose|policy|facts|cash\s+flows|"
    r"operations|reasons|management|the\s+case|issues|work|need|financial\s+position)\b",
    re.IGNORECASE,
)
_STMT_MASTHEAD_RE = re.compile(
    r"^\s*(?:Written\s+|Prepared\s+)?(?:Testimony|Statement)\s+of\s+([A-Z][A-Za-z\.\-' ]{3,40})",
    re.MULTILINE,
)


@dataclass(frozen=True)
class HygieneResult:
    """Outcome of Tier-0 text/OCR encoding and garble hygiene inspection."""

    is_usable: bool
    status: HygieneStatus
    reason: str | None
    reasons: tuple[str, ...]
    total_chars: int
    nonspace_chars: int
    alpha_chars: int
    replacement_ratio: float
    control_ratio: float
    mojibake_ratio: float
    punctuation_ratio: float
    alpha_ratio: float
    mean_token_len: float
    single_alpha_tok_ratio: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_usable": self.is_usable,
            "status": self.status,
            "reason": self.reason,
            "reasons": list(self.reasons),
            "total_chars": self.total_chars,
            "nonspace_chars": self.nonspace_chars,
            "alpha_chars": self.alpha_chars,
            "replacement_ratio": round(self.replacement_ratio, 6),
            "control_ratio": round(self.control_ratio, 6),
            "mojibake_ratio": round(self.mojibake_ratio, 6),
            "punctuation_ratio": round(self.punctuation_ratio, 6),
            "alpha_ratio": round(self.alpha_ratio, 6),
            "mean_token_len": round(self.mean_token_len, 4),
            "single_alpha_tok_ratio": round(self.single_alpha_tok_ratio, 6),
        }


def count_control_garble_chars(text: str) -> int:
    """Count C0/C1 control characters (excluding \\t, \\n, \\r) and U+FFFD replacement glyphs."""
    return len(_CONTROL_GARBLE_RE.findall(text)) if text else 0


def strip_invisible(text: str) -> str:
    """Remove PDFium word-internal `0x02` soft hyphens, invisible bidi/zero-width marks, BOM, and U+00AD."""
    if not text:
        return ""
    return _INVISIBLE_CHAR_RE.sub("", _PDFIUM_SOFT_HYPHEN_RE.sub("", text))


def _unusable_hygiene(reason: str, total_chars: int = 0) -> HygieneResult:
    return HygieneResult(
        False, "unusable_ocr", reason, (reason,), total_chars,
        0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    )


def check_text_hygiene(
    text: str | None,
    *,
    min_alpha_chars: int = 24,
    max_replacement_ratio: float = 0.01,
    max_control_ratio: float = 0.02,
    max_mojibake_ratio: float = 0.03,
    max_punctuation_ratio: float = 0.60,
    min_alpha_ratio: float = 0.25,
    max_single_alpha_tok_ratio: float = 0.55,
    min_mean_token_len: float = 1.65,
    min_tokens_for_garble_check: int = 24,
) -> HygieneResult:
    """Inspect text for encoding corruption, mojibake, PUA bursts, excessive punctuation, or shredded OCR garble.

    Strips invisible bidi/zero-width marks and PDFium word-internal `0x02` soft hyphens via
    `strip_invisible` before counting control characters so clean PDFium extracts are not rejected.

    Effective ``control_ratio`` contract: isolated Word/PDFium Symbol/Wingdings PUA formatting
    glyphs (``0xF020..0xF0FF``, max contiguous run ``< 3``) are excluded from the reported
    ``control_ratio`` when ``n_hard_ctrl == 0``, prose is readable, and
    ``n_sym_pua / nonspace_chars <= 2.5 * max_control_ratio``; dense or multi-character Symbol PUA
    runs, any non-Symbol PUA, and all C0/DEL bytes remain counted and fail closed.
    """
    if text is None or not isinstance(text, str):
        return _unusable_hygiene("empty_or_none")
    cleaned = strip_invisible(text)
    total_chars = len(cleaned)
    if not cleaned.strip():
        return _unusable_hygiene("empty_text", total_chars=total_chars)

    nonspace = [c for c in cleaned if not c.isspace()]
    n_ns = len(nonspace)
    if n_ns == 0:
        return _unusable_hygiene("empty_text", total_chars=total_chars)

    # Normalize NaN thresholds fail-closed so invalid float thresholds never silently disable guards.
    max_repl_eff = -1.0 if math.isnan(max_replacement_ratio) else float(max_replacement_ratio)
    ctrl_nan = math.isnan(max_control_ratio)
    max_ctrl_eff = -1.0 if ctrl_nan else float(max_control_ratio)
    moj_nan = math.isnan(max_mojibake_ratio)
    max_moj_eff = -1.0 if moj_nan else float(max_mojibake_ratio)
    max_punct_eff = -1.0 if math.isnan(max_punctuation_ratio) else float(max_punctuation_ratio)
    min_alpha_eff = float("inf") if math.isnan(min_alpha_ratio) else float(min_alpha_ratio)
    max_single_eff = -1.0 if math.isnan(max_single_alpha_tok_ratio) else float(max_single_alpha_tok_ratio)
    min_tok_eff = float("inf") if math.isnan(min_mean_token_len) else float(min_mean_token_len)

    n_repl = cleaned.count("\ufffd")
    repl_ratio = float(n_repl) / float(n_ns)

    n_hard_ctrl = 0
    n_c1 = 0
    n_sym_pua = 0
    cur_sym_pua_run = 0
    max_sym_pua_run = 0
    alpha_chars = 0
    for ch in cleaned:
        code = ord(ch)
        if 0xF020 <= code <= 0xF0FF:
            n_sym_pua += 1
            cur_sym_pua_run += 1
            if cur_sym_pua_run > max_sym_pua_run:
                max_sym_pua_run = cur_sym_pua_run
            continue
        cur_sym_pua_run = 0
        if (
            (code < 32 and ch not in ("\n", "\r", "\t"))
            or code == 0x7F
            or (0xE000 <= code <= 0xF01F)
            or (0xF100 <= code <= 0xF8FF)
        ):
            n_hard_ctrl += 1
        elif 0x80 <= code <= 0x9F:
            n_c1 += 1
        elif ch.isalpha():
            alpha_chars += 1

    moj_matches = list(_MOJIBAKE_RE.finditer(cleaned))
    moj_hits = len(moj_matches)
    moj_chars = sum(len(m.group(0)) for m in moj_matches)
    moj_ratio = float(moj_chars + n_c1) / float(n_ns)

    collapsed = _COLLAPSE_FILL_RE.sub(r"\1\1", cleaned)
    col_ns = [c for c in collapsed if not c.isspace()]
    n_col_ns = max(1, len(col_ns))
    punct_ratio = float(sum(1 for c in col_ns if unicodedata.category(c)[0] in ("P", "S"))) / float(n_col_ns)
    # Exclude Mn/Mc combining vowel/diacritic marks from alpha_ratio denominator when real letters
    # are present so Indic/abugida prose matches Latin/CJK/Arabic alpha_ratio semantics.
    col_base_ns = (
        [c for c in col_ns if unicodedata.category(c) not in ("Mn", "Mc")]
        if alpha_chars > 0
        else col_ns
    )
    n_col_base_ns = max(1, len(col_base_ns)) if col_base_ns else n_col_ns
    alpha_ratio = float(sum(1 for c in col_ns if c.isalpha())) / float(n_col_base_ns)
    digit_ratio = float(sum(1 for c in col_ns if c.isdigit())) / float(n_col_ns)

    toks = cleaned.split()
    n_toks = len(toks)
    mean_tok_len = float(sum(len(w) for w in toks)) / float(max(1, n_toks))
    single_alpha_ratio = float(sum(1 for w in toks if len(w) == 1 and w.isalpha())) / float(max(1, n_toks))

    # Word/PDFium Symbol/Wingdings fonts emit isolated PUA 0xF020..0xF0FF for bullets/checkboxes
    # (e.g. U+F0B7, U+F0A7, U+F0FC). Treat isolated symbol PUA (max contiguous run < 3) inside
    # readable prose with zero hard control corruption as benign formatting, measured against
    # nonspace_chars (immune to whitespace dilution), while keeping CID-broken runs strict.
    readable_prose = (
        alpha_chars >= int(min_alpha_chars)
        and alpha_ratio >= 0.50
        and mean_tok_len >= 3.0
    )
    long_readable_prose = (
        n_ns >= 1500
        and alpha_chars >= int(min_alpha_chars)
        and alpha_ratio >= 0.70
        and mean_tok_len >= 3.5
    )
    sym_pua_ratio = float(n_sym_pua) / float(n_ns)
    sym_pua_benign = (
        n_sym_pua > 0
        and n_hard_ctrl == 0
        and max_sym_pua_run < 3
        and readable_prose
        and not ctrl_nan
        and sym_pua_ratio <= 2.5 * max(0.0, max_ctrl_eff)
    )
    n_non_c1_ctrl = n_hard_ctrl + (0 if sym_pua_benign else n_sym_pua)
    n_ctrl = n_non_c1_ctrl + n_c1
    ctrl_ratio = float(n_ctrl) / float(max(1, total_chars))

    reasons: list[str] = []
    if (n_repl >= 2 and repl_ratio > max_repl_eff) or n_repl >= 16 or (n_repl == 1 and n_ns < 40 and repl_ratio > 0.025):
        reasons.append("replacement_char_spike")
    # Hard C0/DEL/non-Symbol-PUA and any non-benign Symbol PUA keep a flat count cap (24) at all
    # lengths and block benign relaxation whenever n_non_c1_ctrl > 0. Legacy C1 smart quotes
    # (0x80..0x9F) and sparse mojibake in long readable prose are governed by ratio caps (unless
    # threshold is NaN) so multi-page clean documents are not linearly penalized by length.
    flat_ctrl_cap = (
        (n_non_c1_ctrl > 0 and n_ctrl >= 24)
        or ((not long_readable_prose or ctrl_nan) and n_ctrl >= 24)
    )
    if (
        (n_ctrl >= 2 and ctrl_ratio > max_ctrl_eff)
        or (n_sym_pua >= 2 and not sym_pua_benign and sym_pua_ratio > max_ctrl_eff)
        or (n_ctrl >= 1 and n_ns < 40 and ctrl_ratio > 0.05)
        or flat_ctrl_cap
    ):
        reasons.append("control_or_nonprintable")
    flat_moj_cap = (not long_readable_prose or moj_nan) and (moj_hits >= 12)
    if (moj_hits >= 2 and moj_ratio > max_moj_eff) or (moj_hits >= 1 and n_ns < 60) or flat_moj_cap or (n_c1 >= 2 and float(n_c1) / float(n_ns) > max_moj_eff):
        reasons.append("mojibake_spike")
    if alpha_chars < int(min_alpha_chars):
        reasons.append("too_few_alpha_chars")
    if len(col_ns) >= max(20, int(min_alpha_chars)):
        if punct_ratio > max_punct_eff:
            reasons.append("excessive_punctuation")
        elif alpha_ratio < min_alpha_eff and digit_ratio < 0.50:
            reasons.append("low_alpha_ratio")
    if n_toks >= int(min_tokens_for_garble_check):
        if mean_tok_len < min_tok_eff or single_alpha_ratio > max_single_eff:
            reasons.append("garbled_ocr")

    reason_tuple = tuple(reasons)
    usable = len(reason_tuple) == 0
    return HygieneResult(
        usable, "usable" if usable else "unusable_ocr",
        reason_tuple[0] if reason_tuple else None, reason_tuple,
        total_chars, n_ns, alpha_chars, repl_ratio, ctrl_ratio,
        moj_ratio, punct_ratio, alpha_ratio, mean_tok_len, single_alpha_ratio,
    )


@dataclass(frozen=True)
class PacketBoundaryCandidate:
    """Single structural packet boundary candidate detected at a page transition."""

    page_index: int
    kind: str
    score: float
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_index": int(self.page_index),
            "kind": str(self.kind),
            "score": round(float(self.score), 4),
            "detail": str(self.detail),
        }


@dataclass(frozen=True)
class PacketBoundaryDecision:
    """Deterministic zero-GPU packet boundary decision and diagnostics for one PDF."""

    is_packet: bool
    score: float
    cohesive_guard: str | None
    candidates: tuple[PacketBoundaryCandidate, ...]
    min_lex_cos: float | None
    max_lex_drop: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_packet": bool(self.is_packet),
            "score": round(float(self.score), 4),
            "cohesive_guard": self.cohesive_guard,
            "candidates": [c.to_dict() for c in self.candidates],
            "boundary_pages": sorted({int(c.page_index) for c in self.candidates}),
            "min_lex_cos": round(float(self.min_lex_cos), 4) if self.min_lex_cos is not None else None,
            "max_lex_drop": round(float(self.max_lex_drop), 4) if self.max_lex_drop is not None else None,
        }


PacketDetectorCallable = Callable[[Sequence[str]], Sequence[PacketBoundaryCandidate]]


def is_printed_heading_line(line: str, prev_line: str = "") -> bool:
    """Return True if `line` looks like a standalone printed heading rather than an inline citation."""
    s = strip_invisible(line).strip()
    if not s or len(s) > 100 or _INLINE_PREFIX_RE.match(s) or s[0].islower() or s.startswith("("):
        return False
    prev = strip_invisible(prev_line).strip()
    return not (prev and prev[-1] not in ".!?:;)]" and prev[-1].isalpha())


def extract_page_number(page_text: str) -> tuple[int, str] | None:
    """Extract explicit (`Page N`, `- N -`, `[N]`) or edge bare integer page number."""
    lines = [ln.strip() for ln in strip_invisible(page_text or "").splitlines() if ln.strip()]
    if not lines:
        return None
    for ln in lines[:6] + (lines[-4:] if len(lines) > 6 else []):
        m = _PG_EXPLICIT_RE.match(ln)
        if m:
            val = int(next(g for g in m.groups() if g is not None))
            if 1 <= val <= 500:
                return val, "explicit"
    bare_candidates = [(0, lines[0]), (len(lines) - 1, lines[-1])]
    if len(lines) > 1:
        bare_candidates.append((1, lines[1]))
    for idx_in_lines, ln in bare_candidates:
        m = _PG_BARE_INT_RE.match(ln)
        if m:
            if idx_in_lines >= 2 and all(_PG_BARE_INT_RE.match(lines[j]) for j in range(idx_in_lines - 2, idx_in_lines)):
                continue
            val = int(m.group(1))
            if 1 <= val <= 500:
                return val, "bare"
    return None


def detect_cohesive_single_container(
    pages: Sequence[str],
    *,
    transcript_masthead_re: re.Pattern[str] | None = None,
) -> str | None:
    """Identify single cohesive transcripts, reports, or questionnaires that must not trigger packet alerts."""
    if not pages:
        return None
    cleaned = [strip_invisible(p or "") for p in pages]
    head = "\n".join(cleaned[:3])
    full = "\n".join(cleaned)
    turns = _SPEAKER_TURN_RE.findall(full)
    uniq_speakers = {t.strip() for t in turns}
    if (len(turns) >= 6 and len(uniq_speakers) >= 2) or (
        transcript_masthead_re is not None and bool(transcript_masthead_re.search(head)) and len(turns) >= 2
    ):
        return "transcript"
    if _COHESIVE_REPORT_RE.search(head):
        return "numbered_report"
    if _QUESTIONNAIRE_RE.search(head):
        return "questionnaire"
    if _QFR_DOC_RE.search(head[:1500]) and len(_QFR_QA_RE.findall(full)) >= 3:
        return "qfr"
    return None


def compute_lexical_adjacent_cosines(pages: Sequence[str]) -> list[float]:
    """Compute bag-of-words cosine similarity between each pair of consecutive pages."""
    if len(pages) < 2:
        return []
    toks = [Counter(_WORD_RE.findall(strip_invisible(p or "").lower())) for p in pages]
    sims: list[float] = []
    for a, b in zip(toks, toks[1:]):
        if not a or not b:
            sims.append(0.0)
            continue
        num = sum(a[w] * b[w] for w in set(a) & set(b))
        den = math.sqrt(sum(v * v for v in a.values())) * math.sqrt(sum(v * v for v in b.values()))
        sims.append(float(num / den) if den > 0.0 else 0.0)
    return sims


def collect_structural_packet_candidates(
    pages: Sequence[str],
    *,
    horizontal_dividers: Sequence[Sequence[Mapping[str, Any]]] | None = None,
    exclude_page0_header_rules: bool = True,
    correspondence_mode: CorrespondenceMode = "salutation",
    stmt_skip_substrings: Sequence[str] = ("summary of testimony", "table of contents"),
    extra_detectors: Sequence[PacketDetectorCallable] = (),
) -> list[PacketBoundaryCandidate]:
    """Extract scored page-to-page packet transition candidates from structural cues, PDF dividers, and domain plugins."""
    cands: list[PacketBoundaryCandidate] = []
    if not pages:
        return cands
    cleaned_pages = [strip_invisible(p or "") for p in pages]
    if len(cleaned_pages) == 1:
        for detector in extra_detectors:
            cands.extend(detector(cleaned_pages))
        return cands

    # 1. Page-number reset detection
    nums = [extract_page_number(pg) for pg in cleaned_pages]
    seen_max = seen_seq = 0
    for i, info in enumerate(nums):
        if info is None:
            continue
        val, kind = info
        if seen_seq >= 2 and (
            (seen_max >= 3 and val == 1)
            or (seen_max >= 4 and val == 2 and i > 0 and nums[i - 1] is None and kind == "explicit")
        ):
            cands.append(PacketBoundaryCandidate(i, "page_reset", 3.0, f"reset_{seen_max}_to_{val}_{kind}"))
            break
        if val == seen_max + 1 or (seen_max == 0 and val >= 1) or (seen_max < val <= seen_max + 3):
            seen_max = val
            seen_seq += 1

    # 2. Multi-letter correspondence cues
    sal_pages: list[tuple[int, str]] = []
    hon_pages: list[tuple[int, str]] = []
    close_pages: list[int] = []
    for i, pg in enumerate(cleaned_pages):
        body_lines = [ln for ln in pg.splitlines() if not _RUNNING_PAGE_HDR_RE.search(ln)]
        body = "\n".join(body_lines)
        sals = _LETTER_SAL_RE.findall(body)
        if sals:
            sal_pages.append((i, sals[0].strip()))
        if _LETTER_CLOSE_RE.search(body):
            close_pages.append(i)
        if correspondence_mode == "honorable":
            top_part = "\n".join(body_lines[:15])
            m_hon = _HONORABLE_ADDRESSEE_RE.search(top_part)
            if m_hon and "cc:" not in top_part.lower() and ("washington" in top_part.lower() or "dear " in body.lower()):
                hon_pages.append((i, m_hon.group(1).strip()))
    distinct_sals = {s.lower() for _, s in sal_pages}
    if len(sal_pages) >= 2 and (len(distinct_sals) >= 2 or sal_pages[-1][0] - sal_pages[0][0] >= 1):
        cands.append(PacketBoundaryCandidate(sal_pages[1][0], "multi_salutation", 3.0, f"sals_{len(sal_pages)}"))
    elif correspondence_mode == "honorable":
        distinct_hons = {h.lower() for _, h in hon_pages}
        if len(distinct_hons) >= 2 and len(hon_pages) >= 2:
            cands.append(PacketBoundaryCandidate(hon_pages[1][0], "multi_addressee", 3.0, f"hons_{len(distinct_hons)}"))
        elif close_pages and hon_pages and any(h_idx > close_pages[0] for h_idx, _ in hon_pages):
            nxt = next(h_idx for h_idx, _ in hon_pages if h_idx > close_pages[0])
            cands.append(PacketBoundaryCandidate(nxt, "signature_then_letterhead", 3.0, f"close_{close_pages[0] + 1}_next_{nxt + 1}"))
    elif close_pages and sal_pages and any(s_idx > close_pages[0] for s_idx, _ in sal_pages):
        nxt = next(s_idx for s_idx, _ in sal_pages if s_idx > close_pages[0])
        cands.append(PacketBoundaryCandidate(nxt, "signature_then_letterhead", 3.0, f"close_{close_pages[0] + 1}_next_{nxt + 1}"))

    # 3. Sparse exhibit / attachment / tab divider pages
    for i in range(1, len(cleaned_pages) - 1):
        pg_no_num = "\n".join(
            ln for ln in cleaned_pages[i].splitlines()
            if ln.strip() and not _PG_EXPLICIT_RE.match(ln.strip()) and not _PG_BARE_INT_RE.match(ln.strip())
        )
        if len(pg_no_num.strip()) <= 80 and _EXHIBIT_DIVIDER_RE.search(pg_no_num):
            cands.append(PacketBoundaryCandidate(i, "exhibit_divider", 3.0, pg_no_num.strip()[:40]))
            break

    # 4. Appended independent email thread
    if not _EMAIL_FROM_RE.search(cleaned_pages[0]):
        for i in range(1, len(cleaned_pages)):
            if _EMAIL_FROM_RE.search(cleaned_pages[i]) and _EMAIL_SUBJECT_RE.search(cleaned_pages[i]) and _EMAIL_META_RE.search(cleaned_pages[i]):
                cands.append(PacketBoundaryCandidate(i, "appended_email", 3.0, f"email_page_{i + 1}"))
                break

    # 5. Appended press release masthead
    if not _PRESS_MASTHEAD_RE.search(cleaned_pages[0][:600]):
        for i in range(1, len(cleaned_pages)):
            if _PRESS_MASTHEAD_RE.search(cleaned_pages[i][:400]):
                cands.append(PacketBoundaryCandidate(i, "appended_press", 3.0, f"press_page_{i + 1}"))
                break

    # 6. Multiple distinct written/prepared statement mastheads
    stmt_authors: list[tuple[int, str]] = []
    for i, pg in enumerate(cleaned_pages):
        top_lines = [ln.strip() for ln in pg.splitlines() if ln.strip()][:8]
        top = "\n".join(top_lines)
        if any(sub in top.lower() for sub in stmt_skip_substrings):
            continue
        for ln_idx, ln in enumerate(top_lines):
            if not is_printed_heading_line(ln, top_lines[ln_idx - 1] if ln_idx > 0 else ""):
                continue
            m = _STMT_MASTHEAD_RE.search(ln)
            if m and not _NON_AUTHOR_STATEMENT_RE.search(top):
                who = re.sub(r"\s+", " ", m.group(1).strip().lower())
                if not any(who.startswith(prev[:8]) or prev.startswith(who[:8]) for _, prev in stmt_authors):
                    stmt_authors.append((i, who))
                break
    if len(stmt_authors) >= 2:
        cands.append(PacketBoundaryCandidate(stmt_authors[1][0], "multi_statement", 3.0, f"stmt_{stmt_authors[1][0] + 1}"))

    # 7. Borderline printed exhibit top heading
    for i in range(1, len(cleaned_pages)):
        non_empty = [ln.strip() for ln in cleaned_pages[i].splitlines() if ln.strip()]
        for ln_idx, ln in enumerate(non_empty[:4]):
            if is_printed_heading_line(ln, non_empty[ln_idx - 1] if ln_idx > 0 else "") and _EXHIBIT_TOP_HEAD_RE.match(ln):
                cands.append(PacketBoundaryCandidate(i, "borderline_exhibit_top", 1.5, ln[:40]))
                break

    # 8. Borderline PDF vector horizontal dividers in top 35%
    if horizontal_dividers:
        p0_ys = (
            [float(d["y"]) for d in (horizontal_dividers[0] or ()) if isinstance(d, Mapping) and "y" in d and float(d["y"]) < 0.35]
            if exclude_page0_header_rules
            else []
        )
        n_div_pages = min(len(cleaned_pages), len(horizontal_dividers)) if exclude_page0_header_rules else len(horizontal_dividers)
        for i in range(1, n_div_pages):
            for d in horizontal_dividers[i] or ():
                if isinstance(d, Mapping) and "y" in d:
                    dy = float(d["y"])
                    if dy < 0.35 and (not exclude_page0_header_rules or not any(abs(dy - y0) <= 0.015 for y0 in p0_ys)):
                        cands.append(PacketBoundaryCandidate(i, "borderline_pdf_divider", 1.5, f"pdf_div_{i + 1}"))
                        break

    # 9. Pluggable domain-specific boundary detectors
    for detector in extra_detectors:
        cands.extend(detector(cleaned_pages))
    return cands


def score_packet_boundary_candidates(
    candidates: Sequence[PacketBoundaryCandidate],
    *,
    aggregate: AggregateMode = "sum",
    decision_threshold: float = 3.0,
    min_lex_cos: float | None = None,
    lex_sim_boost_threshold: float = 0.10,
    max_emb_drop: float | None = None,
    emb_drop_boost_threshold: float = 0.07,
) -> tuple[bool, float]:
    """Aggregate candidate scores (`sum` per-page distinct kinds or global `max`) and apply similarity boost."""
    if aggregate not in ("sum", "max"):
        raise ValueError(f"Unsupported aggregate mode: {aggregate!r} (expected 'sum' or 'max')")
    if not candidates:
        return False, 0.0
    if aggregate == "sum":
        by_page_kind: dict[int, dict[str, float]] = {}
        for c in candidates:
            kinds = by_page_kind.setdefault(int(c.page_index), {})
            kinds[c.kind] = max(kinds.get(c.kind, 0.0), float(c.score))
        best_struct = max(sum(kinds.values()) for kinds in by_page_kind.values())
    else:
        best_struct = max(float(c.score) for c in candidates)

    boost = 0.0
    if best_struct < float(decision_threshold):
        if max_emb_drop is not None and max_emb_drop >= float(emb_drop_boost_threshold):
            boost += 1.5
        elif min_lex_cos is not None and min_lex_cos <= float(lex_sim_boost_threshold):
            boost += 1.0
    total_score = best_struct + boost
    return total_score >= float(decision_threshold), round(float(total_score), 4)


def detect_pdf_packet_boundaries(
    pages: Sequence[str],
    *,
    horizontal_dividers: Sequence[Sequence[Mapping[str, Any]]] | None = None,
    decision_threshold: float = 3.0,
    lex_sim_boost_threshold: float = 0.10,
    aggregate: AggregateMode = "sum",
    exclude_page0_header_rules: bool = True,
    correspondence_mode: CorrespondenceMode = "salutation",
    extra_detectors: Sequence[PacketDetectorCallable] = (),
    transcript_masthead_re: re.Pattern[str] | None = None,
) -> PacketBoundaryDecision:
    """Classify whether a PDF page sequence bundles multiple distinct documents (`is_packet`)."""
    guard = detect_cohesive_single_container(pages, transcript_masthead_re=transcript_masthead_re)
    lex_sims = compute_lexical_adjacent_cosines(pages)
    min_lex = min(lex_sims) if lex_sims else None
    max_lex_drop = (float(statistics.median(lex_sims)) - min_lex) if (lex_sims and min_lex is not None) else None
    r_min = round(min_lex, 4) if min_lex is not None else None
    r_drop = round(max_lex_drop, 4) if max_lex_drop is not None else None

    if guard is not None:
        return PacketBoundaryDecision(False, 0.0, guard, (), r_min, r_drop)

    cands = collect_structural_packet_candidates(
        pages,
        horizontal_dividers=horizontal_dividers,
        exclude_page0_header_rules=exclude_page0_header_rules,
        correspondence_mode=correspondence_mode,
        extra_detectors=extra_detectors,
    )
    if not cands:
        return PacketBoundaryDecision(False, 0.0, None, (), r_min, r_drop)

    is_pkt, total_score = score_packet_boundary_candidates(
        cands,
        aggregate=aggregate,
        decision_threshold=decision_threshold,
        min_lex_cos=min_lex,
        lex_sim_boost_threshold=lex_sim_boost_threshold,
    )
    return PacketBoundaryDecision(is_pkt, total_score, None, tuple(cands), r_min, r_drop)


__all__ = [
    "AggregateMode",
    "CorrespondenceMode",
    "HygieneResult",
    "HygieneStatus",
    "PacketBoundaryCandidate",
    "PacketBoundaryDecision",
    "PacketDetectorCallable",
    "check_text_hygiene",
    "collect_structural_packet_candidates",
    "compute_lexical_adjacent_cosines",
    "count_control_garble_chars",
    "detect_cohesive_single_container",
    "detect_pdf_packet_boundaries",
    "extract_page_number",
    "is_printed_heading_line",
    "score_packet_boundary_candidates",
    "strip_invisible",
]
