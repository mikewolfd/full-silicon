"""Pure-stdlib opt-in document pre-flight abstention guard and JSON Schema abstention envelope.

Clean-room standalone implementation for `fs-w5br`:
- Part A (deterministic pre-flight): delegates to `fast_shared.doc_hygiene.check_text_hygiene`
  plus blank, whitespace, redacted-placeholder-only, and control-char short-circuiting so
  unusable documents abstain deterministically at 0 GPU tokens.
- Part B (runtime grammar envelope — strictly opt-in): `wrap_abstention_schema` /
  `unwrap_abstention_response` producing a valid JSON Schema `anyOf: [abstain_obj, original]`
  compatible with both default `llguidance.JsonCompiler` and `unordered_object_keys=True`
  (`fs-32g5`) without mutating the caller's schema dict. Do NOT enable by default on
  uncalibrated zero-shot LLMs: Stage-0 paired ABBA (`fs-w5br` Part B KILL) showed uncalibrated
  zero-shot models over-abstain on valid multilingual documents (`-26.4..-30.4 pp` Field-F1),
  confirming arXiv:2608.13959v2 (reserve runtime `anyOf` abstention for abstention-trained or
  explicitly calibrated models).

Strictly Python standard library at import time (zero eager `mlx`, `numpy`, `torch`, or
`fast_shared` imports; bare import `< 10 ms`).
"""

from __future__ import annotations

import copy
import json
import re
import time
import unicodedata
from collections.abc import Mapping
from types import MappingProxyType

DEFAULT_ABSTAIN_KEY: str = "__abstain__"
DEFAULT_REASON_KEY: str = "__reason__"
DEFAULT_ABSTENTION_REASONS: tuple[str, ...] = (
    "empty_evidence",
    "insufficient_evidence",
    "corrupted_input",
)
DEFAULT_MIN_ALPHA_CHARS: int = 12

# Root-level JSON Schema scoping/definition keywords that must remain at the root of the
# wrapped schema so `#/$defs/...`, `#/definitions/...`, `$schema`, `$id`, and `x-guidance`
# retain exact semantics under `jsonschema`, `llguidance.JsonCompiler`, and unordered Lark.
_ROOT_SCOPED_SCHEMA_KEYS: frozenset[str] = frozenset(
    {
        "$schema",
        "$id",
        "$defs",
        "definitions",
        "$vocabulary",
        "x-guidance",
    }
)
_NON_SCHEMA_LITERAL_KEYS: frozenset[str] = frozenset({"const", "enum", "default", "examples"})

# Strong standalone redaction / blank-page / empty-OCR markers (bracketed tags, explicit
# blank-page notices, repeated X masks, or redaction blocks).
_STRONG_PLACEHOLDER_RE = re.compile(
    r"(?:"
    r"[\[\(<]\s*(?:"
    r"redacted|confidential|blank(?:\s+page)?|empty(?:\s+page|\s+document)?|omitted|removed|"
    r"withheld|sealed|unavailable|unreadable|illegible|corrupted|"
    r"ocr\s+failed|no\s+text(?:\s+extracted)?|no\s+content|n\s*/\s*a|none|null|tbd"
    r")\s*[\]\)>]"
    r"|\bthis\s+page\s+(?:is\s+|has\s+been\s+)?intentionally\s+left\s+blank\b"
    r"|\bintentionally\s+left\s+blank\b"
    r"|\b(?:blank\s+page|no\s+text\s+extracted|no\s+content|ocr\s+failed)\b"
    r"|\bx{4,}\b"
    r"|[\u2588\u2593\u2592\u2591\u25a0\u25fc]+"
    r")",
    re.IGNORECASE,
)
# Bare standalone placeholder words; only abstain on their own when ZERO other alphanumeric
# characters remain (preventing false positives on e.g. "Confidential - Q4" or "Withheld: $0").
_WEAK_PLACEHOLDER_WORD_RE = re.compile(
    r"\b(?:redacted|confidential|withheld|omitted|n/a|none|null|empty|tbd)\b",
    re.IGNORECASE,
)

# Binary/non-printable controls excluding benign form-feed (\x0c), which is handled separately.
_BINARY_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0e-\x1f\x7f-\x9f]")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_NON_CTRL_NON_WS_RE = re.compile(r"[^\s\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_CJK_CHAR_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af\uf900-\ufaff]")
_INVISIBLE_FALLBACK_RE = re.compile(
    r"[\u202a-\u202e\u2066-\u2069\u200b\u200e\u200f\u2060\ufeff\u00ad]"
)
_PDFIUM_SOFT_HYPHEN_RE = re.compile(r"(?<=\w)\x02(?=\w|\r?\n)")
_MAX_RAW_DECODE_FAILURES: int = 16

_HYGIENE_TO_CANONICAL_REASON: dict[str, str] = {
    "empty_or_none": "empty_evidence",
    "empty_text": "empty_evidence",
    "redacted_placeholder_only": "empty_evidence",
    "too_few_alpha_chars": "insufficient_evidence",
    "replacement_char_spike": "corrupted_input",
    "control_or_nonprintable": "corrupted_input",
    "mojibake_spike": "corrupted_input",
    "excessive_punctuation": "corrupted_input",
    "low_alpha_ratio": "corrupted_input",
    "garbled_ocr": "corrupted_input",
}

# Lazy-cached `fast_shared.doc_hygiene.check_text_hygiene` hook (populated on first
# preflight call to keep bare module import strictly stdlib and `< 10 ms`).
_CHECK_TEXT_HYGIENE_FN: object | None = None


def _get_check_text_hygiene():
    global _CHECK_TEXT_HYGIENE_FN
    if _CHECK_TEXT_HYGIENE_FN is None:
        from fast_shared.doc_hygiene import check_text_hygiene

        _CHECK_TEXT_HYGIENE_FN = check_text_hygiene
    return _CHECK_TEXT_HYGIENE_FN


def _validate_abstention_keys(abstain_key: str, reason_key: str) -> None:
    if not isinstance(abstain_key, str) or not abstain_key.strip():
        raise ValueError(f"abstain_key must be a non-empty string, got {abstain_key!r}")
    if not isinstance(reason_key, str) or not reason_key.strip():
        raise ValueError(f"reason_key must be a non-empty string, got {reason_key!r}")
    if abstain_key == reason_key:
        raise ValueError("abstain_key and reason_key must be distinct")


def _validate_reasons(reasons: object) -> list[str]:
    if isinstance(reasons, (str, bytes, bytearray)):
        raise TypeError("reasons must be a sequence of reason strings, not a bare string/bytes")
    try:
        items = list(reasons)  # type: ignore[arg-type]
    except TypeError as exc:
        raise TypeError(f"reasons must be an iterable of strings, got {type(reasons).__name__}") from exc
    if not items:
        raise ValueError("reasons must contain at least one non-empty string")
    out: list[str] = []
    for r in items:
        if not isinstance(r, str) or not r.strip():
            raise ValueError(f"reasons must contain only non-empty strings, got {r!r}")
        out.append(r)
    return list(dict.fromkeys(out))


def _reconstruct_preflight_result(
    should_abstain: bool,
    reason: str | None,
    abstention_payload: dict | None,
    latency_ms: float,
    detail: str | None,
    reasons: tuple[str, ...],
    abstain_key: str,
    reason_key: str,
) -> "PreflightAbstentionResult":
    return PreflightAbstentionResult(
        should_abstain=should_abstain,
        reason=reason,
        abstention_payload=abstention_payload,
        latency_ms=latency_ms,
        detail=detail,
        reasons=reasons,
        abstain_key=abstain_key,
        reason_key=reason_key,
    )


class PreflightAbstentionResult:
    """Immutable deterministic outcome of zero-GPU pre-flight document abstention."""

    __slots__ = (
        "should_abstain",
        "reason",
        "abstention_payload",
        "latency_ms",
        "detail",
        "reasons",
        "abstain_key",
        "reason_key",
    )

    def __init__(
        self,
        *,
        should_abstain: bool,
        reason: str | None,
        abstention_payload: Mapping[str, object] | None,
        latency_ms: float,
        detail: str | None = None,
        reasons: tuple[str, ...] = (),
        abstain_key: str = DEFAULT_ABSTAIN_KEY,
        reason_key: str = DEFAULT_REASON_KEY,
    ) -> None:
        object.__setattr__(self, "should_abstain", bool(should_abstain))
        object.__setattr__(self, "reason", reason)
        frozen_payload = MappingProxyType(dict(abstention_payload)) if abstention_payload is not None else None
        object.__setattr__(self, "abstention_payload", frozen_payload)
        object.__setattr__(self, "latency_ms", float(latency_ms))
        object.__setattr__(self, "detail", detail)
        object.__setattr__(self, "reasons", tuple(reasons))
        object.__setattr__(self, "abstain_key", str(abstain_key))
        object.__setattr__(self, "reason_key", str(reason_key))

    def __reduce__(self):
        """Support `copy.deepcopy` and `pickle` despite immutable `MappingProxyType` storage."""
        payload = dict(self.abstention_payload) if self.abstention_payload is not None else None
        return (
            _reconstruct_preflight_result,
            (
                self.should_abstain,
                self.reason,
                payload,
                self.latency_ms,
                self.detail,
                self.reasons,
                self.abstain_key,
                self.reason_key,
            ),
        )

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError(f"{type(self).__name__} is immutable")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"{type(self).__name__} is immutable")

    def __repr__(self) -> str:
        return (
            f"PreflightAbstentionResult(should_abstain={self.should_abstain!r}, "
            f"reason={self.reason!r}, detail={self.detail!r}, "
            f"abstention_payload={self.abstention_payload!r}, latency_ms={self.latency_ms:.4f})"
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PreflightAbstentionResult):
            return NotImplemented
        return (
            self.should_abstain == other.should_abstain
            and self.reason == other.reason
            and self.abstention_payload == other.abstention_payload
            and self.detail == other.detail
            and self.reasons == other.reasons
            and self.abstain_key == other.abstain_key
            and self.reason_key == other.reason_key
        )

    def abstention_json(self) -> str | None:
        """Return compact JSON representation of `abstention_payload`, or `None` if usable."""
        if not self.should_abstain or self.abstention_payload is None:
            return None
        return json.dumps(dict(self.abstention_payload), separators=(",", ":"), ensure_ascii=False)

    def to_dict(self) -> dict:
        return {
            "should_abstain": self.should_abstain,
            "reason": self.reason,
            "detail": self.detail,
            "reasons": list(self.reasons),
            "abstention_payload": dict(self.abstention_payload) if self.abstention_payload is not None else None,
            "latency_ms": round(self.latency_ms, 4),
        }


def _strip_invisible_fast(text: str) -> str:
    return _INVISIBLE_FALLBACK_RE.sub("", _PDFIUM_SOFT_HYPHEN_RE.sub("", text))


def _is_redacted_placeholder_only(cleaned: str, *, min_residual_alnum: int = 4) -> bool:
    """Return True iff the entire non-whitespace document consists solely of redaction/blank placeholders."""
    if not cleaned or not cleaned.strip():
        return False
    has_strong = _STRONG_PLACEHOLDER_RE.search(cleaned) is not None
    if has_strong:
        residual = _WEAK_PLACEHOLDER_WORD_RE.sub(" ", _STRONG_PLACEHOLDER_RE.sub(" ", cleaned))
        residual_alnum = sum(1 for ch in residual if ch.isalnum())
        return residual_alnum < max(1, int(min_residual_alnum))
    if _WEAK_PLACEHOLDER_WORD_RE.search(cleaned) is not None:
        residual = _WEAK_PLACEHOLDER_WORD_RE.sub(" ", cleaned)
        residual_alnum = sum(1 for ch in residual if ch.isalnum())
        return residual_alnum == 0
    return False


def _make_abstention_payload(
    reason: str,
    *,
    abstain_key: str = DEFAULT_ABSTAIN_KEY,
    reason_key: str = DEFAULT_REASON_KEY,
) -> dict:
    return {str(abstain_key): True, str(reason_key): str(reason)}


def _map_hygiene_reasons(hygiene_reasons: tuple[str, ...]) -> str:
    """Map one or more `doc_hygiene` reason codes to a canonical abstention reason."""
    for code in hygiene_reasons:
        if code in (
            "replacement_char_spike",
            "control_or_nonprintable",
            "mojibake_spike",
            "excessive_punctuation",
            "low_alpha_ratio",
            "garbled_ocr",
        ):
            return "corrupted_input"
    if hygiene_reasons:
        return _HYGIENE_TO_CANONICAL_REASON.get(hygiene_reasons[0], "corrupted_input")
    return "empty_evidence"


def preflight_document_abstention(
    text: str | None,
    *,
    min_alpha_chars: int = DEFAULT_MIN_ALPHA_CHARS,
    abstain_key: str = DEFAULT_ABSTAIN_KEY,
    reason_key: str = DEFAULT_REASON_KEY,
    check_redacted_placeholders: bool = True,
    max_replacement_ratio: float = 0.01,
    max_control_ratio: float = 0.02,
    max_mojibake_ratio: float = 0.03,
    max_punctuation_ratio: float = 0.60,
    min_alpha_ratio: float = 0.25,
    max_single_alpha_tok_ratio: float = 0.55,
    min_mean_token_len: float = 1.65,
    min_tokens_for_garble_check: int = 24,
) -> PreflightAbstentionResult:
    """Deterministically abstain on blank, whitespace, redacted-stub, or corrupted text before GPU decode.

    Delegates encoding, control-char, mojibake, and OCR-garble checks to
    `fast_shared.doc_hygiene.check_text_hygiene` while adding fast-path empty/invisible and
    whole-document redaction-placeholder detection.
    """
    t0 = time.perf_counter()

    _validate_abstention_keys(abstain_key, reason_key)

    # Fast-path O(1)/O(N) empty/None/whitespace/invisible guard before delegating.
    if text is None or not isinstance(text, str):
        reason = "empty_evidence"
        return PreflightAbstentionResult(
            should_abstain=True,
            reason=reason,
            abstention_payload=_make_abstention_payload(
                reason, abstain_key=abstain_key, reason_key=reason_key
            ),
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            detail="empty_or_none",
            reasons=("empty_or_none",),
            abstain_key=abstain_key,
            reason_key=reason_key,
        )

    cleaned = _strip_invisible_fast(text)
    if not cleaned.strip():
        # Python str.strip() strips binary control separators (\x1c-\x1f, \x85); classify those
        # as corrupted_input rather than empty_evidence while keeping printable/page whitespace empty.
        if _BINARY_CONTROL_RE.search(cleaned):
            reason = "corrupted_input"
            return PreflightAbstentionResult(
                should_abstain=True,
                reason=reason,
                abstention_payload=_make_abstention_payload(
                    reason, abstain_key=abstain_key, reason_key=reason_key
                ),
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                detail="control_or_nonprintable",
                reasons=("control_or_nonprintable",),
                abstain_key=abstain_key,
                reason_key=reason_key,
            )
        reason = "empty_evidence"
        return PreflightAbstentionResult(
            should_abstain=True,
            reason=reason,
            abstention_payload=_make_abstention_payload(
                reason, abstain_key=abstain_key, reason_key=reason_key
            ),
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            detail="empty_text",
            reasons=("empty_text",),
            abstain_key=abstain_key,
            reason_key=reason_key,
        )

    # Pure control-character-only text (e.g. "\x00\x01\x02") is corrupted input even if short.
    # O(1)-short-circuit regex avoids allocating a full list of characters on large docs.
    if _NON_CTRL_NON_WS_RE.search(cleaned) is None:
        reason = "corrupted_input"
        return PreflightAbstentionResult(
            should_abstain=True,
            reason=reason,
            abstention_payload=_make_abstention_payload(
                reason, abstain_key=abstain_key, reason_key=reason_key
            ),
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            detail="control_or_nonprintable",
            reasons=("control_or_nonprintable",),
            abstain_key=abstain_key,
            reason_key=reason_key,
        )

    # Compute CJK, Indic combining-mark, & alphanumeric content stats so compact CJK/Indic docs,
    # short numeric receipts/JSON, and PDF form-feed (\x0c) page breaks avoid false abstentions.
    alpha_count = 0
    alnum_count = 0
    nonws_count = 0
    script_mark_count = 0
    for ch in cleaned:
        if not ch.isspace():
            nonws_count += 1
            if ch.isalpha():
                alpha_count += 1
                alnum_count += 1
            elif ch.isalnum():
                alnum_count += 1
            elif unicodedata.category(ch) in ("Mn", "Mc"):
                script_mark_count += 1
    cjk_count = len(_CJK_CHAR_RE.findall(cleaned))
    non_cjk_alpha = max(0, alpha_count - cjk_count)
    cjk_weighted_alpha = cjk_count * 3 + non_cjk_alpha
    # Indic / Southeast-Asian scripts use Unicode combining vowel/nasal marks (`Mn`/`Mc`) attached
    # to base letters; include attached marks in effective script content when letters are present.
    effective_alnum = alnum_count + (script_mark_count if alpha_count >= 3 else 0)
    effective_alpha = alpha_count + (script_mark_count if alpha_count >= 3 else 0)

    # Treat benign PDF form-feed page breaks (\x0c) as newlines when alphanumeric content exists.
    hygiene_input = text.replace("\x0c", "\n") if ("\x0c" in text and alnum_count > 0) else text
    eff_min_alpha = int(min_alpha_chars)
    if cjk_count >= 3 and cjk_weighted_alpha >= eff_min_alpha:
        eff_min_alpha = min(eff_min_alpha, alpha_count)
    elif script_mark_count >= 2 and alpha_count >= 4 and effective_alpha >= eff_min_alpha:
        eff_min_alpha = min(eff_min_alpha, alpha_count)

    # Delegate core encoding/garble/alpha hygiene to canonical `fast_shared.doc_hygiene`.
    check_text_hygiene = _get_check_text_hygiene()
    hyg = check_text_hygiene(
        hygiene_input,
        min_alpha_chars=eff_min_alpha,
        max_replacement_ratio=float(max_replacement_ratio),
        max_control_ratio=float(max_control_ratio),
        max_mojibake_ratio=float(max_mojibake_ratio),
        max_punctuation_ratio=float(max_punctuation_ratio),
        min_alpha_ratio=float(min_alpha_ratio),
        max_single_alpha_tok_ratio=float(max_single_alpha_tok_ratio),
        min_mean_token_len=float(min_mean_token_len),
        min_tokens_for_garble_check=int(min_tokens_for_garble_check),
    )

    if not hyg.is_usable:
        hyg_reasons = list(hyg.reasons)
        encoding_corruption = bool(
            set(hyg_reasons) & {"replacement_char_spike", "control_or_nonprintable", "mojibake_spike"}
        )
        # Spaced CJK OCR legitimately consists of single-ideograph tokens; do not classify CJK as
        # shredded Latin OCR.
        if "garbled_ocr" in hyg_reasons and cjk_count >= 0.5 * max(1, alpha_count):
            hyg_reasons = [r for r in hyg_reasons if r != "garbled_ocr"]
        # Valid compact receipts, JSON objects, Indic short documents, and numeric financial tables
        # have >= 5 letters and high alphanumeric density even when digits/marks dominate pure letters.
        if not encoding_corruption and "excessive_punctuation" not in hyg_reasons:
            alnum_ratio = (float(effective_alnum) / float(nonws_count)) if nonws_count > 0 else 0.0
            if alpha_count >= 5 and effective_alnum >= int(min_alpha_chars) and alnum_ratio >= 0.45:
                hyg_reasons = [r for r in hyg_reasons if r not in ("too_few_alpha_chars", "low_alpha_ratio")]

        if hyg_reasons:
            hyg_reasons_tup = tuple(hyg_reasons)
            # If doc_hygiene flagged no encoding corruption and the text consists solely of
            # redaction/blank placeholders (e.g. `[REDACTED]`, `N/A`, `████████`), classify
            # cleanly as `empty_evidence`.
            if check_redacted_placeholders and not encoding_corruption and _is_redacted_placeholder_only(cleaned):
                reason = "empty_evidence"
                detail = "redacted_placeholder_only"
                out_reasons = ("redacted_placeholder_only",) + hyg_reasons_tup
            else:
                reason = _map_hygiene_reasons(hyg_reasons_tup)
                detail = hyg_reasons_tup[0]
                out_reasons = hyg_reasons_tup
            return PreflightAbstentionResult(
                should_abstain=True,
                reason=reason,
                abstention_payload=_make_abstention_payload(
                    reason, abstain_key=abstain_key, reason_key=reason_key
                ),
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                detail=detail,
                reasons=out_reasons,
                abstain_key=abstain_key,
                reason_key=reason_key,
            )

    # Whole-document redacted-placeholder check (catches repeated `[REDACTED] [REDACTED] ...`
    # or `THIS PAGE INTENTIONALLY LEFT BLANK` that exceed `min_alpha_chars`).
    if check_redacted_placeholders and _is_redacted_placeholder_only(cleaned):
        reason = "empty_evidence"
        return PreflightAbstentionResult(
            should_abstain=True,
            reason=reason,
            abstention_payload=_make_abstention_payload(
                reason, abstain_key=abstain_key, reason_key=reason_key
            ),
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            detail="redacted_placeholder_only",
            reasons=("redacted_placeholder_only",),
            abstain_key=abstain_key,
            reason_key=reason_key,
        )

    return PreflightAbstentionResult(
        should_abstain=False,
        reason=None,
        abstention_payload=None,
        latency_ms=(time.perf_counter() - t0) * 1000.0,
        detail=None,
        reasons=(),
        abstain_key=abstain_key,
        reason_key=reason_key,
    )


def _is_abstain_branch(
    branch: object,
    *,
    abstain_key: str,
    reason_key: str,
) -> bool:
    if not isinstance(branch, dict) or branch.get("type") != "object":
        return False
    props = branch.get("properties")
    if not isinstance(props, dict):
        return False
    abstain_prop = props.get(abstain_key)
    return (
        isinstance(abstain_prop, dict)
        and abstain_prop.get("const") is True
        and reason_key in props
    )


def _resolve_local_ref(root: dict, ref: str) -> dict | None:
    if not isinstance(ref, str) or not ref.startswith("#/"):
        return None
    cur: object = root
    for seg in ref[2:].split("/"):
        seg = seg.replace("~1", "/").replace("~0", "~")
        if isinstance(cur, dict) and seg in cur:
            cur = cur[seg]
        else:
            return None
    return cur if isinstance(cur, dict) else None


def _schema_declares_property(schema: dict, key: str, root: dict | None = None, _seen: set[int] | None = None) -> bool:
    if root is None:
        root = schema
    if _seen is None:
        _seen = set()
    obj_id = id(schema)
    if obj_id in _seen:
        return False
    _seen.add(obj_id)

    props = schema.get("properties")
    if isinstance(props, dict) and key in props:
        return True
    req = schema.get("required")
    if isinstance(req, list) and key in req:
        return True
    for comb in ("anyOf", "oneOf", "allOf"):
        branches = schema.get(comb)
        if isinstance(branches, list):
            for b in branches:
                if isinstance(b, dict) and _schema_declares_property(b, key, root, _seen):
                    return True
    ref = schema.get("$ref")
    if isinstance(ref, str):
        target = _resolve_local_ref(root, ref)
        if target is not None and _schema_declares_property(target, key, root, _seen):
            return True
    return False


def _rewrite_root_relative_refs(
    node: object,
    hoisted_keys: frozenset[str],
    *,
    is_root: bool = False,
) -> None:
    """Rewrite root-relative JSON Pointer `$ref` targets after moving the root schema to `#/anyOf/1`.

    Stops at embedded sub-resources declaring their own `$id`, and skips non-schema literal
    payload keywords (`const`, `enum`, `default`, `examples`).
    """
    if isinstance(node, dict):
        if not is_root and isinstance(node.get("$id"), str):
            return
        ref = node.get("$ref")
        if isinstance(ref, str):
            if ref == "#":
                node["$ref"] = "#/anyOf/1"
            elif ref.startswith("#/"):
                first_seg = ref[2:].split("/", 1)[0].replace("~1", "/").replace("~0", "~")
                if first_seg not in hoisted_keys:
                    node["$ref"] = "#/anyOf/1/" + ref[2:]
        for k, v in node.items():
            if k in _NON_SCHEMA_LITERAL_KEYS:
                continue
            _rewrite_root_relative_refs(v, hoisted_keys, is_root=False)
    elif isinstance(node, list):
        for item in node:
            _rewrite_root_relative_refs(item, hoisted_keys, is_root=False)


def wrap_abstention_schema(
    schema: dict | str,
    *,
    abstain_key: str = DEFAULT_ABSTAIN_KEY,
    reason_key: str = DEFAULT_REASON_KEY,
    reasons: tuple[str, ...] | list[str] = DEFAULT_ABSTENTION_REASONS,
) -> dict:
    """Wrap a JSON Schema in an opt-in `anyOf: [abstain_obj, original_schema]` envelope.

    - Never mutates the caller's `schema` dict (returns an independent deep copy).
    - Hoists root-scoped keywords (`$defs`, `definitions`, `$schema`, `$id`, `$vocabulary`,
      `$anchor`, `$dynamicAnchor`, `$recursiveAnchor`, `x-guidance`) to the wrapper root and
      rewrites non-hoisted root-relative `$ref` pointers (`#`, `#/properties/...`) to `#/anyOf/1`
      so local `$ref` targets and `fs-32g5` unordered-key Lark lowering remain 100% sound.
    - Preserves top-level `anyOf`, `oneOf`, `allOf`, `$ref`, and empty `properties` cleanly.
    - Idempotent if `schema` is already wrapped with the same `abstain_key`/`reason_key`
      (updating `reasons` enum if a different `reasons` sequence is supplied).
    """
    _validate_abstention_keys(abstain_key, reason_key)
    dedup_reasons = _validate_reasons(reasons)

    if isinstance(schema, str):
        try:
            parsed = json.loads(schema)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON schema string: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError(f"JSON schema must be an object, got {type(parsed).__name__}")
        src = parsed
    elif isinstance(schema, dict):
        src = copy.deepcopy(schema)
    else:
        raise TypeError(f"schema must be a dict or JSON string, got {type(schema).__name__}")

    # Idempotency: if already wrapped with matching abstain/reason keys, sync requested reasons.
    existing_anyof = src.get("anyOf")
    if isinstance(existing_anyof, list):
        for b in existing_anyof:
            if _is_abstain_branch(b, abstain_key=abstain_key, reason_key=reason_key):
                props = b.get("properties")
                if isinstance(props, dict) and isinstance(props.get(reason_key), dict):
                    props[reason_key]["enum"] = dedup_reasons
                return src

    if _schema_declares_property(src, abstain_key):
        raise ValueError(
            f"Input schema already declares property {abstain_key!r}; choose a distinct abstain_key"
        )

    abstain_branch: dict = {
        "type": "object",
        "properties": {
            abstain_key: {"const": True},
            reason_key: {"type": "string", "enum": dedup_reasons},
        },
        "required": [abstain_key, reason_key],
        "additionalProperties": False,
    }

    wrapped: dict = {}
    inner: dict = {}
    hoisted_present: set[str] = set()
    for k, v in src.items():
        if k in _ROOT_SCOPED_SCHEMA_KEYS:
            wrapped[k] = v
            hoisted_present.add(k)
        else:
            inner[k] = v

    hoisted_frozen = frozenset(hoisted_present)
    _rewrite_root_relative_refs(inner, hoisted_frozen, is_root=True)
    for k in hoisted_frozen:
        if k in ("$defs", "definitions"):
            _rewrite_root_relative_refs(wrapped[k], hoisted_frozen, is_root=True)

    wrapped["anyOf"] = [abstain_branch, inner]
    return wrapped


def _is_citation_bracket_list(obj: object) -> bool:
    return isinstance(obj, list) and len(obj) <= 3 and all(isinstance(x, int) and not isinstance(x, bool) for x in obj)


def _strip_optional_json_tag(body: str) -> str:
    """Strip an optional leading `json` language tag from the inside of a code fence in O(N)."""
    if len(body) >= 4 and body[:4].lower() == "json" and (len(body) == 4 or body[4].isspace()):
        return body[4:].strip()
    return body.strip()


def _extract_code_fences_linear(s: str) -> tuple[str | None, list[str]]:
    """Linear-time O(N) markdown triple-backtick fence extractor (zero regex backtracking)."""
    anchored: str | None = None
    if s.startswith("```") and s.endswith("```") and len(s) >= 6:
        inner = s[3:-3]
        if "```" not in inner:
            anchored = _strip_optional_json_tag(inner)
            return anchored, [anchored]

    fences: list[str] = []
    pos = 0
    n = len(s)
    while pos < n:
        start = s.find("```", pos)
        if start < 0:
            break
        end = s.find("```", start + 3)
        if end < 0:
            break
        fences.append(_strip_optional_json_tag(s[start + 3 : end]))
        pos = end + 3
    return anchored, fences


def _try_parse_json_lenient(raw: str) -> tuple[bool, object]:
    """Parse JSON strictly first, then attempt O(N) fence and bounded embedded-object recovery."""
    s = raw.strip()
    if not s:
        return False, None
    try:
        return True, json.loads(s)
    except (json.JSONDecodeError, ValueError, RecursionError):
        pass

    # Strip anchored or embedded ```json ... ``` fences in strictly linear O(N) time.
    anchored, fences = _extract_code_fences_linear(s)
    if anchored is not None:
        try:
            return True, json.loads(anchored)
        except (json.JSONDecodeError, ValueError, RecursionError):
            s = anchored
    elif len(fences) == 1:
        try:
            return True, json.loads(fences[0])
        except (json.JSONDecodeError, ValueError, RecursionError):
            pass

    # Collect non-overlapping top-level JSON objects/arrays in s with a hard failure budget so
    # degenerate malformed streams like "[1," * 4000 stay O(N) instead of O(N^2).
    decoder = json.JSONDecoder()
    decoded: list[object] = []
    idx = 0
    n = len(s)
    failed_attempts = 0
    while idx < n:
        ch = s[idx]
        if ch in ("{", "["):
            try:
                obj, end = decoder.raw_decode(s, idx)
            except (json.JSONDecodeError, ValueError, RecursionError):
                failed_attempts += 1
                if failed_attempts >= _MAX_RAW_DECODE_FAILURES:
                    return False, None
                idx += 1
                continue
            decoded.append(obj)
            idx = end
        else:
            idx += 1

    if len(decoded) == 1:
        return True, decoded[0]
    if len(decoded) >= 2:
        dicts = [i for i, obj in enumerate(decoded) if isinstance(obj, dict)]
        if len(dicts) == 1:
            dict_pos = dicts[0]
            if all(_is_citation_bracket_list(decoded[j]) for j in range(len(decoded)) if j != dict_pos):
                return True, decoded[dict_pos]
    return False, None


def unwrap_abstention_response(
    parsed_or_str: object,
    *,
    abstain_key: str = DEFAULT_ABSTAIN_KEY,
    reason_key: str = DEFAULT_REASON_KEY,
) -> tuple[bool, str | None, object]:
    """Unwrap a model or pre-flight response into `(is_abstained, reason, data)`.

    - Valid abstention envelope (`{abstain_key: True, reason_key: "..."}`):
      returns `(True, reason, None)`.
    - Valid non-abstention extraction payload:
      returns `(False, None, parsed_obj)`.
    - Empty / `None` / malformed JSON input (never raises `JSONDecodeError`):
      returns `(False, "empty_response" | "invalid_json", None)`.
    """
    _validate_abstention_keys(abstain_key, reason_key)

    if parsed_or_str is None:
        return False, "empty_response", None

    if isinstance(parsed_or_str, (bytes, bytearray)):
        try:
            parsed_or_str = parsed_or_str.decode("utf-8")
        except UnicodeDecodeError:
            return False, "invalid_json", None

    if isinstance(parsed_or_str, str):
        if not parsed_or_str.strip():
            return False, "empty_response", None
        ok, obj = _try_parse_json_lenient(parsed_or_str)
        if not ok:
            return False, "invalid_json", None
    else:
        obj = parsed_or_str

    if isinstance(obj, dict) and obj.get(abstain_key) is True:
        allowed_keys = {abstain_key, reason_key}
        if set(obj.keys()) <= allowed_keys:
            raw_reason = obj.get(reason_key)
            reason = str(raw_reason) if isinstance(raw_reason, str) and raw_reason.strip() else "unspecified"
            return True, reason, None

    return False, None, obj


def build_abstention_prompt_instruction(
    *,
    abstain_key: str = DEFAULT_ABSTAIN_KEY,
    reason_key: str = DEFAULT_REASON_KEY,
    reasons: tuple[str, ...] | list[str] = DEFAULT_ABSTENTION_REASONS,
) -> str:
    """Return a concise single-line abstention instruction matching `wrap_abstention_schema`."""
    _validate_abstention_keys(abstain_key, reason_key)
    dedup_reasons = _validate_reasons(reasons)
    reason_opts = "|".join(dedup_reasons)
    ak_json = json.dumps(abstain_key, ensure_ascii=False)
    rk_json = json.dumps(reason_key, ensure_ascii=False)
    val_json = json.dumps(f"<{reason_opts}>", ensure_ascii=False)
    return (
        f"If the document is blank, redacted, corrupted, or lacks evidence for the required fields, "
        f"do NOT guess or fabricate values; instead output {{{ak_json}:true,{rk_json}:{val_json}}}."
    )


__all__ = [
    "DEFAULT_ABSTAIN_KEY",
    "DEFAULT_ABSTENTION_REASONS",
    "DEFAULT_MIN_ALPHA_CHARS",
    "DEFAULT_REASON_KEY",
    "PreflightAbstentionResult",
    "build_abstention_prompt_instruction",
    "preflight_document_abstention",
    "unwrap_abstention_response",
    "wrap_abstention_schema",
]
