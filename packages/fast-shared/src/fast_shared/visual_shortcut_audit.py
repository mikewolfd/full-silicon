"""Clean-room 3-arm visual & document evidence-dependence shortcut audit harness.

Evaluates paired ``(full_evidence, blind_or_blank_evidence, counterfactual_occluded_evidence)``
outcomes across multimodal VLM/OCR benchmarks and text RAG/extraction corpora, detects
``max_new_tokens`` truncation confounds with Manski censoring bounds, provides deterministic
image and text-span counterfactual masking utilities, enforces subsample power floors with exact
Clopper-Pearson confidence intervals, and filters synthetic SFT corpora with structured provenance.

Primary item-level paired metrics (promoted over marginal differences to prevent disjoint-shortcut
under-penalization and capability/reliance conflation):
- ``paired_evidence_dependence_rate = mean(1[f_ok and not b_ok and not o_ok])``
- ``paired_net_score_drop = mean(s_full_i - max(s_blind_i, s_occ_i))``
- ``conditional_evidence_reliance = count(f_ok and not b_ok and not o_ok) / count(f_ok)``
  (``None`` when ``count(f_ok) == 0``)

Distinction between ``paired_evidence_dependence_count`` and ``evidence_dependent_count``:
- ``paired_evidence_dependence_count`` / ``paired_evidence_dependence_rate`` is the pure binary
  paired indicator ``1[f_ok and not b_ok and not o_ok]``.
- ``evidence_dependent_count`` / ``evidence_dependent_rate`` is the stricter audit count that
  additionally excludes items flagged ``occlusion_invariant`` (for example, a borderline item
  with ``full=0.55``, ``occluded=0.45``, and identical predictions within ``score_collapse_tol``),
  ``invariance_censored``, or ``cap_hit_full``.

Legacy marginal metrics (``net_visual_dependence_score``, ``net_evidence_dependence``,
``net_score_evidence_dependence``) are retained strictly as secondary diagnostics.

Pure-stdlib top-level imports (avoiding eager ``re``, ``dataclasses``, ``pathlib``, ``mlx``,
``torch``, ``numpy``, and ``PIL``) keep bare import latency ``< 10 ms``. Heavy image helpers
lazily import ``numpy`` and ``PIL.Image`` strictly when called.

Clean-room design grounded in public arXiv prior art:
- Blind text-only shortcut screening (InnovatorVL-v2, arXiv:2612.21257)
- Counterfactual dual-world masking & targeted evidence occlusion (STAR, arXiv:2611.32472;
  ViDeR, arXiv:2611.40308)
- Prior-CoT & reasoning faithfulness checks (Recompute-or-Reuse, arXiv:2608.01930;
  TraceFaith, arXiv:2612.01762)
- Non-thinking short-cap truncation confound separation (Silent-Answer Recall Ceiling,
  arXiv:2612.10152)
"""

from __future__ import annotations

import math
import os
import unicodedata

TYPE_CHECKING = False
if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from typing import Any

AUDIT_SCHEMA_VERSION = 1

VALID_ARMS: tuple[str, ...] = ("full", "blind", "occluded")
CAP_HIT_FINISH_REASONS: frozenset[str] = frozenset({"length", "max_tokens", "truncated"})
DEFAULT_CAP_HIT_WARNING_THRESHOLD = 0.10
DEFAULT_CORRECT_THRESHOLD = 0.50
DEFAULT_INVARIANCE_SIM_THRESHOLD = 0.95
DEFAULT_SCORE_COLLAPSE_TOL = 0.25
DEFAULT_SUBSAMPLE_FRACTION = 0.35
DEFAULT_SUBSAMPLE_MIN_ITEMS = 56
DEFAULT_CI_ALPHA = 0.05

_U64_MASK = (1 << 64) - 1

_NULL_OR_UNKNOWN_TOKENS: frozenset[str] = frozenset(
    {
        "",
        "null",
        "none",
        "n/a",
        "na",
        "nil",
        "nan",
        "unknown",
        "unanswerable",
        "missing",
        "empty",
        "redacted",
        "[redacted]",
        "not available",
        "not provided",
        "not specified",
        "not found",
        "not mentioned",
        "not visible",
        "not shown",
        "no answer",
        "no data",
        "no information",
        "cannot determine",
        "cannot be determined",
        "can't determine",
    }
)

_COMPILED_RES: tuple[Any, Any, Any] | None = None


def _get_regexes() -> tuple[Any, Any, Any]:
    """Lazily compile regexes on first use to keep bare import < 3 ms (avoiding eager ``re``)."""
    global _COMPILED_RES
    if _COMPILED_RES is None:
        import re

        _COMPILED_RES = (
            re.compile(r"^(\d{4})-(\d{2})-(\d{2})(?:[T\s].*)?$"),
            re.compile(r"(?<=[.!?\n])\s+"),
            re.compile(
                r"\b(?:"
                r"(?:i\s+)?(?:cannot|can't|could\s+not|couldn't)\s+"
                r"(?:determine|answer|read|see|extract|identify|verify|find|provide|tell|parse)"
                r"|(?:cannot|can't|could\s+not|couldn't)\s+be\s+determined"
                r"|(?:i\s+am|i'm|am)?\s*unable\s+to\s+"
                r"(?:determine|answer|read|see|extract|identify|verify|find|provide|tell|parse)"
                r"|insufficient\s+(?:information|evidence|context|data)"
                r"|not\s+enough\s+(?:information|evidence|context|data)"
                r"|no\s+(?:visible|readable|provided)\s+(?:text|image|information|evidence|content)"
                r"|(?:the\s+)?(?:image|document|text|page|receipt)\s+is\s+"
                r"(?:blank|empty|occluded|obscured|redacted|unreadable|missing|not\s+visible|covered)"
                r")\b",
                re.IGNORECASE,
            ),
        )
    return _COMPILED_RES


def _utc_now_iso() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


# ---------------------------------------------------------------------------
# Strict Input Validation Helpers
# ---------------------------------------------------------------------------


def _validate_finite_float(val: Any, name: str) -> float:
    if isinstance(val, bool):
        raise ValueError(f"{name} must be a finite float, got bool {val!r}")
    try:
        fval = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite float, got {val!r}") from exc
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return fval


def _validate_unit_float(val: Any, name: str) -> float:
    fval = _validate_finite_float(val, name)
    if not (0.0 <= fval <= 1.0):
        raise ValueError(f"{name} must lie in [0.0, 1.0], got {val!r}")
    return fval


def _validate_pos_unit_float(val: Any, name: str) -> float:
    fval = _validate_finite_float(val, name)
    if not (0.0 < fval <= 1.0):
        raise ValueError(f"{name} must be finite and in (0.0, 1.0], got {val!r}")
    return fval


def _validate_nonneg_finite_float(val: Any, name: str) -> float:
    fval = _validate_finite_float(val, name)
    if fval < 0.0:
        raise ValueError(f"{name} must be finite and >= 0.0, got {val!r}")
    return fval


def _validate_nonneg_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise ValueError(f"{name} must be a non-negative int, got {val!r}")
    return int(val)


def _normalize_seed(seed: Any, name: str = "seed") -> int:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"{name} must be an int, got {seed!r}")
    return int(seed) & _U64_MASK


# ---------------------------------------------------------------------------
# Prediction Normalization, Iterative Leaf Extraction & Invariance Checks
# ---------------------------------------------------------------------------


def _strip_fences_and_nfkc(text: str) -> str:
    """NFKC-normalize and strip a single outer markdown code fence in strictly O(N) time."""
    raw = unicodedata.normalize("NFKC", str(text or "")).strip()
    if not raw:
        return ""
    if raw.startswith("```") and raw.endswith("```") and len(raw) >= 6 and raw.count("```") == 2:
        inner = raw[3:-3]
        stripped_lead = inner.lstrip(" \t")
        if stripped_lead[:4].lower() == "json":
            after = stripped_lead[4:]
            if not after or after[0].isspace():
                inner = after
        raw = inner.strip()
    return raw


def _is_empty_null_or_refusal_scalar(text: str) -> bool:
    norm = " ".join(unicodedata.normalize("NFKC", str(text or "")).split()).lower()
    core = norm.strip(" \t\r\n.!?:;\"'`")
    if not core or core in _NULL_OR_UNKNOWN_TOKENS:
        return True
    refusal_re = _get_regexes()[2]
    return bool(refusal_re.search(core))


def _try_parse_json_container(raw: str) -> dict[str, Any] | list[Any] | None:
    if not raw or raw[0] not in "{[":
        return None
    import json

    try:
        obj = json.loads(raw)
    except Exception:
        return None
    if isinstance(obj, (dict, list)):
        return obj
    return None


def _extract_json_leaf_entries(obj: Any) -> list[tuple[str, str]]:
    """Iteratively extract ``(canonical_path, normalized_value)`` pairs, ignoring nulls & cycles.

    Uses an explicit DFS stack with mutable path segments (O(N) time, O(depth) stack) so
    deeply nested JSON (depth > 1000) and cyclic Python containers never raise ``RecursionError``.
    """
    entries: list[tuple[str, str]] = []
    path_parts: list[str] = []
    active_ids: set[int] = set()
    # Frame kinds:
    #   (0, segment_str, node) -> visit node under segment_str
    #   (1, container_id)      -> exit container_id from active_ids
    #   (2,)                   -> pop one segment from path_parts
    stack: list[tuple[Any, ...]] = [(0, "", obj)]

    while stack:
        frame = stack.pop()
        kind = frame[0]
        if kind == 1:
            active_ids.discard(frame[1])
            continue
        if kind == 2:
            path_parts.pop()
            continue

        seg, node = frame[1], frame[2]
        if node is None:
            continue
        if isinstance(node, bool):
            path = "".join(path_parts) + seg
            entries.append((path, "true" if node else "false"))
            continue
        if isinstance(node, (int, float)):
            if isinstance(node, float) and not math.isfinite(node):
                continue
            path = "".join(path_parts) + seg
            entries.append((path, str(node).lower()))
            continue
        if isinstance(node, str):
            norm = " ".join(unicodedata.normalize("NFKC", node).split()).lower()
            if not norm or _is_empty_null_or_refusal_scalar(norm):
                continue
            path = "".join(path_parts) + seg
            entries.append((path, norm))
            continue
        if isinstance(node, dict):
            nid = id(node)
            if nid in active_ids:
                continue
            active_ids.add(nid)
            if seg:
                path_parts.append(seg)
                stack.append((2,))
            stack.append((1, nid))
            has_prefix = bool(path_parts)
            keys = sorted(node.keys(), key=str)
            for k in reversed(keys):
                k_norm = " ".join(unicodedata.normalize("NFKC", str(k)).split()).lower()
                child_seg = f".{k_norm}" if has_prefix else k_norm
                stack.append((0, child_seg, node[k]))
            continue
        if isinstance(node, list):
            nid = id(node)
            if nid in active_ids:
                continue
            active_ids.add(nid)
            if seg:
                path_parts.append(seg)
                stack.append((2,))
            stack.append((1, nid))
            for idx in range(len(node) - 1, -1, -1):
                stack.append((0, f"[{idx}]", node[idx]))
            continue

    return entries


def _extract_json_leaf_values(obj: Any) -> list[str]:
    """Flatten substantive extracted ``path=value`` leaves from JSON, ignoring null schema keys."""
    return [f"{p}={v}" if p else v for p, v in _extract_json_leaf_entries(obj)]


def _leaf_key_from_path(path: str) -> str:
    """Return the innermost object key name for a canonical JSON path (or ``""`` for pure array paths)."""
    if not path:
        return ""
    tail = path.rsplit(".", 1)[-1]
    bracket = tail.find("[")
    if bracket >= 0:
        return tail[:bracket]
    return tail


def _extract_malformed_json_substantive_pairs(raw: str) -> tuple[list[tuple[str, str]], bool]:
    """Linear-time O(N) scanner extracting substantive ``(key, value)`` pairs from malformed JSON.

    Drops ``"key": null`` and empty/refusal boilerplate entries so truncated or slightly malformed
    JSON with a large null schema cannot inflate similarity against valid JSON.
    Returns ``(pairs, saw_json_structure)``.
    """
    import json

    n = len(raw)
    i = 0
    tokens: list[tuple[str, str]] = []
    saw_colon = False
    saw_null = False

    while i < n:
        ch = raw[i]
        if ch.isspace():
            i += 1
            continue
        if ch in "{}[]:,":
            if ch == ":":
                saw_colon = True
            tokens.append(("P", ch))
            i += 1
            continue
        if ch == '"':
            start = i
            i += 1
            escaped = False
            closed = False
            while i < n:
                c = raw[i]
                if escaped:
                    escaped = False
                elif c == "\\":
                    escaped = True
                elif c == '"':
                    closed = True
                    i += 1
                    break
                i += 1
            if closed:
                try:
                    decoded = json.loads(raw[start:i])
                    text_val = decoded if isinstance(decoded, str) else raw[start + 1 : i - 1]
                except Exception:
                    text_val = raw[start + 1 : i - 1]
            else:
                text_val = raw[start + 1 :]
            tokens.append(("S", text_val))
            continue

        start = i
        while i < n and not raw[i].isspace() and raw[i] not in '{}[]:,"':
            i += 1
        word = raw[start:i]
        low = word.lower()
        if low == "null":
            saw_null = True
            tokens.append(("N", "null"))
        elif low in ("true", "false"):
            tokens.append(("B", low))
        else:
            try:
                fv = float(word)
                if math.isfinite(fv):
                    tokens.append(("V", low))
                else:
                    tokens.append(("U", word))
            except ValueError:
                tokens.append(("U", word))

    pairs: list[tuple[str, str]] = []
    t = 0
    nt = len(tokens)
    while t < nt:
        kind, val = tokens[t]
        if kind == "S" and t + 1 < nt and tokens[t + 1] == ("P", ":"):
            k_norm = " ".join(unicodedata.normalize("NFKC", val).split()).lower()
            if t + 2 >= nt:
                # Dangling key truncated right after colon.
                t += 2
                continue
            vk, vv = tokens[t + 2]
            if vk == "N":
                t += 3
                continue
            if vk in ("B", "V"):
                pairs.append((k_norm, vv))
                t += 3
                continue
            if vk == "S":
                v_norm = " ".join(unicodedata.normalize("NFKC", vv).split()).lower()
                if v_norm and not _is_empty_null_or_refusal_scalar(v_norm):
                    pairs.append((k_norm, v_norm))
                t += 3
                continue
            if vk == "P" and vv in "{[":
                # Descend into nested object/array value.
                t += 2
                continue
            t += 3
            continue

        if kind in ("B", "V"):
            pairs.append(("", val))
        elif kind == "S":
            v_norm = " ".join(unicodedata.normalize("NFKC", val).split()).lower()
            if v_norm and not _is_empty_null_or_refusal_scalar(v_norm):
                pairs.append(("", v_norm))
        t += 1

    saw_structure = bool(saw_colon or saw_null or pairs)
    return pairs, saw_structure


def _seq_similarity(a: str, b: str) -> float:
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    import difflib

    return float(difflib.SequenceMatcher(None, a, b, autojunk=False).ratio())


def _seq_matched_chars_2x(a: str, b: str) -> int:
    if a == b:
        return 2 * len(a)
    if not a or not b:
        return 0
    import difflib

    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    return 2 * sum(block.size for block in sm.get_matching_blocks())


def _json_leaf_map_similarity(
    entries_a: Sequence[tuple[str, str]],
    entries_b: Sequence[tuple[str, str]],
) -> float:
    """Compare two JSON containers strictly by matching canonical key paths & leaf values.

    Prevents both cross-field value collisions (``{"total": "100", "tax": null}`` vs
    ``{"total": null, "tax": "100"}`` -> ``0.0``) and long-key-name similarity inflation
    (key characters contribute zero weight to the similarity denominator).
    """
    map_a = dict(entries_a)
    map_b = dict(entries_b)
    if not map_a or not map_b:
        return 0.0
    if map_a == map_b:
        return 1.0

    matched_2x = 0
    total_chars = 0
    for path in sorted(set(map_a) | set(map_b)):
        va = map_a.get(path)
        vb = map_b.get(path)
        if va is not None and vb is not None:
            matched_2x += _seq_matched_chars_2x(va, vb)
            total_chars += len(va) + len(vb)
        elif va is not None:
            total_chars += len(va)
        elif vb is not None:
            total_chars += len(vb)
    return float(matched_2x) / float(total_chars) if total_chars > 0 else 0.0


def _grouped_kv_similarity(
    kv_a: Sequence[tuple[str, str]],
    kv_b: Sequence[tuple[str, str]],
) -> float:
    """Compare two ``(leaf_key, value)`` sequences grouped by leaf key with zero key-name weight."""
    grp_a: dict[str, list[str]] = {}
    for k, v in kv_a:
        grp_a.setdefault(k, []).append(v)
    grp_b: dict[str, list[str]] = {}
    for k, v in kv_b:
        grp_b.setdefault(k, []).append(v)
    if not grp_a or not grp_b:
        return 0.0

    matched_2x = 0
    total_chars = 0
    for k in sorted(set(grp_a) | set(grp_b)):
        la = grp_a.get(k)
        lb = grp_b.get(k)
        sa = "\x1f".join(la) if la is not None else ""
        sb = "\x1f".join(lb) if lb is not None else ""
        if la is not None and lb is not None:
            matched_2x += _seq_matched_chars_2x(sa, sb)
            total_chars += len(sa) + len(sb)
        elif la is not None:
            total_chars += len(sa)
        elif lb is not None:
            total_chars += len(sb)
    return float(matched_2x) / float(total_chars) if total_chars > 0 else 0.0


def _is_empty_null_or_refusal(text: str) -> bool:
    """True when ``text`` is empty, an empty/all-null JSON container, a null token, or a refusal."""
    raw = _strip_fences_and_nfkc(text)
    if not raw:
        return True
    container = _try_parse_json_container(raw)
    if container is not None:
        return len(_extract_json_leaf_entries(container)) == 0
    return _is_empty_null_or_refusal_scalar(raw)


def _normalize_prediction(text: str) -> str:
    """Canonical prediction string for invariance checks (handles JSON key order & whitespace)."""
    raw = _strip_fences_and_nfkc(text)
    if not raw:
        return ""
    container = _try_parse_json_container(raw)
    if container is not None:
        import json

        return json.dumps(container, sort_keys=True, separators=(",", ":"), ensure_ascii=False).lower()
    return " ".join(raw.split()).lower()


def _is_occluded_score_collapsed(
    full_score: float | None,
    occluded_score: float | None,
    *,
    score_collapse_tol: float = DEFAULT_SCORE_COLLAPSE_TOL,
) -> bool:
    """True when occluded evidence collapsed sharply relative to full evidence."""
    tol = _validate_nonneg_finite_float(score_collapse_tol, "score_collapse_tol")
    if full_score is None or occluded_score is None:
        return False
    fs = _validate_unit_float(full_score, "full_score")
    os_ = _validate_unit_float(occluded_score, "occluded_score")
    if fs > 0.0 and os_ <= 0.0:
        return True
    if (fs - os_) > tol:
        return True
    return False


def _is_prediction_invariant(
    full_pred: str,
    occluded_pred: str,
    *,
    sim_threshold: float = DEFAULT_INVARIANCE_SIM_THRESHOLD,
    full_score: float | None = None,
    occluded_score: float | None = None,
    score_collapse_tol: float = DEFAULT_SCORE_COLLAPSE_TOL,
) -> tuple[bool, float]:
    """Return ``(invariant, similarity)`` using path-aware JSON leaf comparison & collapse guards.

    - Mutual (or unilateral) empty, all-null, or refusal outputs never count as occlusion shortcuts.
    - When both predictions parse as JSON objects/arrays, compares substantive non-null leaf values
      matched strictly by canonical key path (eliminating both null-schema boilerplate inflation
      and cross-field value collisions).
    - When one or both predictions are malformed JSON, extracts substantive non-null pairs in
      O(N) time rather than comparing raw null-laden JSON boilerplate strings.
    - When scores are supplied, requires non-collapsed occluded evidence: returns ``invariant=False``
      if ``(full_score > 0 and occluded_score <= 0)`` or
      ``(full_score - occluded_score) > score_collapse_tol``.
    """
    sim_thr = _validate_unit_float(sim_threshold, "sim_threshold")
    tol = _validate_nonneg_finite_float(score_collapse_tol, "score_collapse_tol")
    if full_score is not None:
        _validate_unit_float(full_score, "full_score")
    if occluded_score is not None:
        _validate_unit_float(occluded_score, "occluded_score")

    raw_a = _strip_fences_and_nfkc(full_pred)
    raw_b = _strip_fences_and_nfkc(occluded_pred)
    if not raw_a or not raw_b:
        return False, 0.0

    obj_a = _try_parse_json_container(raw_a)
    obj_b = _try_parse_json_container(raw_b)

    if obj_a is not None and obj_b is not None:
        entries_a = _extract_json_leaf_entries(obj_a)
        entries_b = _extract_json_leaf_entries(obj_b)
        if not entries_a or not entries_b:
            return False, 0.0
        sim = _json_leaf_map_similarity(entries_a, entries_b)
    elif (obj_a is not None) != (obj_b is not None):
        valid_obj = obj_a if obj_a is not None else obj_b
        other_raw = raw_b if obj_a is not None else raw_a
        entries_valid = _extract_json_leaf_entries(valid_obj)
        if not entries_valid or _is_empty_null_or_refusal_scalar(other_raw):
            return False, 0.0
        if other_raw[0] in "{[":
            mal_pairs, saw_struct = _extract_malformed_json_substantive_pairs(other_raw)
            if saw_struct:
                if not mal_pairs:
                    return False, 0.0
                valid_kv = [(_leaf_key_from_path(p), v) for p, v in entries_valid]
                sim = _grouped_kv_similarity(valid_kv, mal_pairs)
            else:
                na = "\x1f".join(v for _, v in entries_valid)
                nb = " ".join(other_raw.split()).lower()
                sim = _seq_similarity(na, nb)
        else:
            na = "\x1f".join(v for _, v in entries_valid)
            nb = " ".join(other_raw.split()).lower()
            sim = _seq_similarity(na, nb)
    else:
        if _is_empty_null_or_refusal_scalar(raw_a) or _is_empty_null_or_refusal_scalar(raw_b):
            return False, 0.0
        if raw_a[0] in "{[" and raw_b[0] in "{[":
            pairs_a, struct_a = _extract_malformed_json_substantive_pairs(raw_a)
            pairs_b, struct_b = _extract_malformed_json_substantive_pairs(raw_b)
            if struct_a and struct_b:
                if not pairs_a or not pairs_b:
                    return False, 0.0
                sim = _grouped_kv_similarity(pairs_a, pairs_b)
            else:
                na = " ".join(raw_a.split()).lower()
                nb = " ".join(raw_b.split()).lower()
                sim = _seq_similarity(na, nb)
        else:
            na = " ".join(raw_a.split()).lower()
            nb = " ".join(raw_b.split()).lower()
            if not na or not nb:
                return False, 0.0
            sim = _seq_similarity(na, nb)

    if _is_occluded_score_collapsed(full_score, occluded_score, score_collapse_tol=tol):
        return False, sim
    return bool(sim >= sim_thr), sim


# ---------------------------------------------------------------------------
# Subsample Power Floor & Exact Clopper-Pearson Confidence Intervals (Stdlib)
# ---------------------------------------------------------------------------


def select_shortcut_audit_indices(
    n_total: int,
    fraction: float = DEFAULT_SUBSAMPLE_FRACTION,
    min_items: int = DEFAULT_SUBSAMPLE_MIN_ITEMS,
    seed: int = 0,
) -> list[int]:
    """Deterministically select sorted paired audit indices enforcing a subsample power floor.

    Computes ``m = min(n_total, max(math.ceil(fraction * n_total), min_items))`` and returns
    ``m`` sorted distinct indices in ``[0, n_total)`` so ``full``, ``blind``, and ``occluded``
    arms always align on the exact same sampled items.
    """
    n_tot = _validate_nonneg_int(n_total, "n_total")
    min_it = _validate_nonneg_int(min_items, "min_items")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an int, got {seed!r}")
    frac = _validate_pos_unit_float(fraction, "fraction")

    if n_tot == 0:
        return []
    m = min(n_tot, max(int(math.ceil(frac * n_tot)), min_it))
    if m <= 0:
        return []
    if m >= n_tot:
        return list(range(n_tot))

    import random

    rng = random.Random(seed)
    return sorted(rng.sample(range(n_tot), m))


def _betacf(a: float, b: float, x: float) -> float:
    """Modified Lentz continued fraction for the regularized incomplete beta function."""
    max_iter = max(300, int(10.0 * math.sqrt(a + b)) + 200)
    eps = 3.0e-15
    fpmin = 1.0e-300

    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) <= eps:
            break
    return h


def _peizer_pratt_g(u: float) -> float:
    """Peizer-Pratt (1968) helper ``g(u) = (1 - u^2 + 2u ln u) / (1 - u)^2``."""
    d = u - 1.0
    if abs(d) < 1e-4:
        return d * (1.0 / 3.0 + d * (-1.0 / 6.0 + d * (1.0 / 10.0 + d * (-1.0 / 15.0 + d * (1.0 / 21.0)))))
    return (1.0 - u * u + 2.0 * u * math.log(u)) / (d * d)


def _peizer_pratt_ibeta(a: float, b: float, x: float) -> float:
    """High-accuracy O(1) Peizer-Pratt (1968) approximation for huge ``a, b`` near ``a / (a + b)``."""
    s = a - 0.5
    t = b - 0.5
    n_tot = a + b - 1.0
    p = x
    q = 1.0 - x
    d1 = (a - 1.0 / 3.0) - (a + b - 2.0 / 3.0) * p
    d2 = d1 + 0.02 * (q / a - p / b + (q - 0.5) / (a + b))
    rad = (1.0 + q * _peizer_pratt_g(s / (n_tot * p)) + p * _peizer_pratt_g(t / (n_tot * q))) / (
        (n_tot + 1.0 / 6.0) * p * q
    )
    z = d2 * math.sqrt(max(0.0, rad))
    val = 0.5 * math.erfc(z / math.sqrt(2.0))
    return 0.0 if val < 0.0 else (1.0 if val > 1.0 else val)


def _reg_inc_beta(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function ``I_x(a, b)`` for ``a > 0, b > 0, x in [0, 1]``."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    ab = a + b
    if ab > 1.0e8 and a >= 5000.0 and b >= 5000.0 and abs(x - (a / ab)) < 8.0 / math.sqrt(ab):
        return _peizer_pratt_ibeta(a, b, x)
    log_bt = (
        math.lgamma(ab)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    bt = 0.0 if log_bt < -745.0 else math.exp(log_bt)
    if x < (a + 1.0) / (ab + 2.0):
        val = bt * _betacf(a, b, x) / a
    else:
        val = 1.0 - bt * _betacf(b, a, 1.0 - x) / b
    return 0.0 if val < 0.0 else (1.0 if val > 1.0 else val)


def _beta_lower_quantile(a: float, b: float, prob: float) -> float:
    """Conservative lower root ``x in [0, 1]`` solving ``I_x(a, b) = prob`` via bracketed bisection."""
    lo = 0.0
    hi = 1.0
    # Geometrically shrink upper bracket so extreme sub-2^-64 quantiles resolve accurately.
    for _ in range(1100):
        half_hi = 0.5 * hi
        if half_hi <= 0.0:
            return 0.0
        if _reg_inc_beta(a, b, half_hi) >= prob:
            hi = half_hi
        else:
            lo = half_hi
            break

    for _ in range(64):
        mid = 0.5 * (lo + hi)
        if mid == lo or mid == hi:
            break
        if _reg_inc_beta(a, b, mid) < prob:
            lo = mid
        else:
            hi = mid
    return lo


def clopper_pearson_ci(
    k: int,
    n: int,
    alpha: float = DEFAULT_CI_ALPHA,
) -> tuple[float, float]:
    """Exact pure-stdlib two-sided Clopper-Pearson ``(1 - alpha)`` CI for ``Binomial(n, p)``.

    Uses exact Beta quantiles via regularized incomplete beta binary search with zero
    ``scipy`` or ``numpy`` dependencies. Returns ``(0.0, 1.0)`` when ``n == 0``.
    """
    if isinstance(k, bool) or not isinstance(k, int):
        raise ValueError(f"k must be an int, got {k!r}")
    if isinstance(n, bool) or not isinstance(n, int):
        raise ValueError(f"n must be an int, got {n!r}")
    a_val = _validate_finite_float(alpha, "alpha")
    if not (0.0 < a_val < 1.0):
        raise ValueError(f"alpha must be finite and strictly in (0, 1), got {alpha!r}")
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n!r}")
    if k < 0 or k > n:
        raise ValueError(f"k must satisfy 0 <= k <= n, got k={k!r}, n={n!r}")

    if n == 0:
        return (0.0, 1.0)

    # Compute log(alpha / 2) directly so subnormal alpha (e.g. 5e-324) never underflows to log(0.0).
    log_half_alpha = math.log(a_val) - math.log(2.0)
    if k == 0:
        lo = 0.0
        hi = min(1.0, -math.expm1(log_half_alpha / float(n)))
        return (lo, hi)
    if k == n:
        lo = max(0.0, math.exp(log_half_alpha / float(n)))
        hi = 1.0
        return (lo, hi)

    half_alpha = 0.5 * a_val
    if half_alpha <= 0.0:
        return (0.0, 1.0)

    lo = _beta_lower_quantile(float(k), float(n - k + 1), half_alpha)
    # Complement symmetry: P(Binom(n, p) <= k) = I_{1-p}(n - k, k + 1) = alpha / 2.
    q_lo = _beta_lower_quantile(float(n - k), float(k + 1), half_alpha)
    hi = min(1.0, max(0.0, 1.0 - q_lo))
    if lo > hi:
        p_hat = float(k) / float(n)
        lo = min(lo, p_hat)
        hi = max(hi, p_hat)
    return (lo, hi)


# ---------------------------------------------------------------------------
# Core Data Structures
# ---------------------------------------------------------------------------


class _FrozenRecord:
    """Lightweight immutable base class avoiding ``dataclasses`` import overhead."""

    __slots__ = ()

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"{type(self).__name__} is immutable")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"{type(self).__name__} is immutable")

    def _slot_tuple(self) -> tuple[Any, ...]:
        return tuple(getattr(self, s) for s in self.__slots__)

    def __eq__(self, other: object) -> bool:
        if type(other) is not type(self):
            return NotImplemented
        return self._slot_tuple() == other._slot_tuple()

    def __repr__(self) -> str:
        fields = ", ".join(f"{s}={getattr(self, s)!r}" for s in self.__slots__)
        return f"{type(self).__name__}({fields})"


class ShortcutAuditReport(dict):
    """Structured 3-arm shortcut audit summary (JSON-serializable dict with attribute access)."""

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(f"{type(self).__name__!r} has no attribute {name!r}") from exc

    def to_dict(self) -> dict[str, Any]:
        return dict(self)


class ArmOutcome(_FrozenRecord):
    """Outcome for a single benchmark or SFT item under one audit arm."""

    __slots__ = (
        "item_id",
        "arm",
        "prediction",
        "score",
        "correct",
        "finish_reason",
        "generated_tokens",
        "max_new_tokens",
        "reasoning_text",
        "thinking_enabled",
        "elapsed_sec",
        "metadata",
    )

    def __init__(
        self,
        item_id: str,
        arm: str,
        prediction: str,
        score: float,
        correct: bool | None = None,
        finish_reason: str | None = None,
        generated_tokens: int | None = None,
        max_new_tokens: int | None = None,
        reasoning_text: str | None = None,
        thinking_enabled: bool = False,
        elapsed_sec: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if item_id is None or isinstance(item_id, bool) or not str(item_id).strip():
            raise ValueError("item_id must be a non-empty string")
        if arm is None or isinstance(arm, bool):
            raise ValueError(f"arm must be one of {VALID_ARMS}, got {arm!r}")
        arm_norm = str(arm).strip().lower()
        if arm_norm not in VALID_ARMS:
            raise ValueError(f"arm must be one of {VALID_ARMS}, got {arm!r}")
        score_val = _validate_unit_float(score, "score")
        gen_tok = None if generated_tokens is None else _validate_nonneg_int(generated_tokens, "generated_tokens")
        max_tok = None if max_new_tokens is None else _validate_nonneg_int(max_new_tokens, "max_new_tokens")
        elapsed_val = None if elapsed_sec is None else _validate_nonneg_finite_float(elapsed_sec, "elapsed_sec")

        object.__setattr__(self, "item_id", str(item_id))
        object.__setattr__(self, "arm", arm_norm)
        object.__setattr__(self, "prediction", str(prediction if prediction is not None else ""))
        object.__setattr__(self, "score", score_val)
        object.__setattr__(self, "correct", None if correct is None else bool(correct))
        object.__setattr__(self, "finish_reason", finish_reason)
        object.__setattr__(self, "generated_tokens", gen_tok)
        object.__setattr__(self, "max_new_tokens", max_tok)
        object.__setattr__(self, "reasoning_text", reasoning_text)
        object.__setattr__(self, "thinking_enabled", bool(thinking_enabled))
        object.__setattr__(self, "elapsed_sec", elapsed_val)
        object.__setattr__(self, "metadata", dict(metadata) if metadata is not None else {})

    def is_correct(self, threshold: float = DEFAULT_CORRECT_THRESHOLD) -> bool:
        thr = _validate_unit_float(threshold, "threshold")
        if self.correct is not None:
            return bool(self.correct)
        return bool(self.score >= thr)

    def is_cap_hit(self) -> bool:
        """True when decoding was truncated by ``max_new_tokens``."""
        fr = str(self.finish_reason).strip().lower() if self.finish_reason is not None else ""
        if fr in CAP_HIT_FINISH_REASONS:
            return True
        if (
            self.generated_tokens is not None
            and self.max_new_tokens is not None
            and int(self.max_new_tokens) > 0
            and int(self.generated_tokens) >= int(self.max_new_tokens)
            and fr in ("", "unknown")
        ):
            return True
        return False

    def at_token_ceiling(self) -> bool:
        return bool(
            self.generated_tokens is not None
            and self.max_new_tokens is not None
            and int(self.max_new_tokens) > 0
            and int(self.generated_tokens) >= int(self.max_new_tokens)
        )

    def has_reasoning_trace(self) -> bool:
        return bool(self.reasoning_text is not None and str(self.reasoning_text).strip())

    def to_dict(self, *, correct_threshold: float = DEFAULT_CORRECT_THRESHOLD) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "arm": self.arm,
            "score": round(self.score, 6),
            "correct": self.is_correct(correct_threshold),
            "finish_reason": self.finish_reason,
            "cap_hit": self.is_cap_hit(),
            "generated_tokens": self.generated_tokens,
            "max_new_tokens": self.max_new_tokens,
            "thinking_enabled": bool(self.thinking_enabled),
            "has_reasoning_trace": self.has_reasoning_trace(),
            "elapsed_sec": round(float(self.elapsed_sec), 6) if self.elapsed_sec is not None else None,
        }


class PairedAuditItem(_FrozenRecord):
    """Paired ``(full, blind, occluded)`` arm outcomes for one item."""

    __slots__ = ("item_id", "full", "blind", "occluded")

    def __init__(self, item_id: str, full: ArmOutcome, blind: ArmOutcome, occluded: ArmOutcome) -> None:
        if full.arm != "full" or blind.arm != "blind" or occluded.arm != "occluded":
            raise ValueError(
                f"PairedAuditItem expects arms ('full', 'blind', 'occluded'), got "
                f"({full.arm!r}, {blind.arm!r}, {occluded.arm!r})"
            )
        if not (item_id == full.item_id == blind.item_id == occluded.item_id):
            raise ValueError(
                f"Mismatched item_ids across arms: expected {item_id!r}, got "
                f"full={full.item_id!r}, blind={blind.item_id!r}, occluded={occluded.item_id!r}"
            )
        object.__setattr__(self, "item_id", str(item_id))
        object.__setattr__(self, "full", full)
        object.__setattr__(self, "blind", blind)
        object.__setattr__(self, "occluded", occluded)


def pair_arm_outcomes(
    full_outcomes: Sequence[ArmOutcome],
    blind_outcomes: Sequence[ArmOutcome],
    occluded_outcomes: Sequence[ArmOutcome],
) -> list[PairedAuditItem]:
    """Deterministically align three arm sequences by ``item_id`` preserving ``full_outcomes`` order."""
    if not (len(full_outcomes) == len(blind_outcomes) == len(occluded_outcomes)):
        raise ValueError(
            f"Arm length mismatch: full={len(full_outcomes)}, blind={len(blind_outcomes)}, "
            f"occluded={len(occluded_outcomes)}"
        )
    blind_map: dict[str, ArmOutcome] = {}
    for o in blind_outcomes:
        if o.item_id in blind_map:
            raise ValueError(f"Duplicate blind outcome item_id={o.item_id!r}")
        blind_map[o.item_id] = o
    occ_map: dict[str, ArmOutcome] = {}
    for o in occluded_outcomes:
        if o.item_id in occ_map:
            raise ValueError(f"Duplicate occluded outcome item_id={o.item_id!r}")
        occ_map[o.item_id] = o

    paired: list[PairedAuditItem] = []
    seen_full: set[str] = set()
    for f_out in full_outcomes:
        iid = f_out.item_id
        if iid in seen_full:
            raise ValueError(f"Duplicate full outcome item_id={iid!r}")
        seen_full.add(iid)
        if iid not in blind_map or iid not in occ_map:
            raise ValueError(f"Missing paired arm(s) for item_id={iid!r}")
        paired.append(
            PairedAuditItem(
                item_id=iid,
                full=f_out,
                blind=blind_map[iid],
                occluded=occ_map[iid],
            )
        )
    return paired


# ---------------------------------------------------------------------------
# 3-Arm Evidence-Dependence Scorer & Truncation Confound Detector
# ---------------------------------------------------------------------------


def score_three_arm_audit(
    paired_items: Sequence[PairedAuditItem],
    *,
    benchmark: str = "unknown",
    correct_threshold: float = DEFAULT_CORRECT_THRESHOLD,
    invariance_sim_threshold: float = DEFAULT_INVARIANCE_SIM_THRESHOLD,
    score_collapse_tol: float = DEFAULT_SCORE_COLLAPSE_TOL,
    cap_hit_warning_threshold: float = DEFAULT_CAP_HIT_WARNING_THRESHOLD,
    arm_wall_sec: Mapping[str, float] | None = None,
    include_item_receipts: bool = True,
) -> ShortcutAuditReport:
    """Score paired 3-arm outcomes and emit a structured shortcut & confound audit report.

    Primary paired metrics:
    - ``paired_evidence_dependence_rate = mean(1[f_ok and not b_ok and not o_ok])``
    - ``paired_net_score_drop = mean(s_full_i - max(s_blind_i, s_occ_i))``
    - ``conditional_evidence_reliance = count(f_ok and not b_ok and not o_ok) / count(f_ok)``
      (``None`` when ``count(f_ok) == 0``)
    - ``blind_leak_among_full_correct = count(f_ok and b_ok) / count(f_ok)``
      (``None`` when ``count(f_ok) == 0``)

    Strict vs paired evidence-dependence counts:
    - ``paired_evidence_dependence_count`` counts pure binary paired reliance
      (``f_ok and not b_ok and not o_ok``).
    - ``evidence_dependent_count`` additionally excludes items flagged ``occlusion_invariant``
      (e.g., borderline ``full=0.55``, ``occluded=0.45``, identical predictions within
      ``score_collapse_tol``), ``invariance_censored``, or ``cap_hit_full``.

    Occlusion-invariance censoring (Manski bounds):
    - Items with ``(cap_hit_full or cap_hit_occluded) and not (f_ok and o_ok)`` are marked
      ``invariance_censored=True`` and excluded from ``n_invariance_valid``.
    - ``occlusion_invariance_rate = n_occlusion_invariant / n_invariance_valid`` (``None`` when
      ``n_invariance_valid == 0``), accompanied by exact Manski partial-identification bounds
      ``[n_occlusion_invariant / n_items, (n_occlusion_invariant + n_invariance_censored) / n_items]``.
    """
    corr_thr = _validate_unit_float(correct_threshold, "correct_threshold")
    inv_thr = _validate_unit_float(invariance_sim_threshold, "invariance_sim_threshold")
    tol = _validate_nonneg_finite_float(score_collapse_tol, "score_collapse_tol")
    warn_thresh = _validate_unit_float(cap_hit_warning_threshold, "cap_hit_warning_threshold")

    validated_wall: dict[str, float | None] | None = None
    if arm_wall_sec is not None:
        validated_wall = {}
        for arm_name, val in arm_wall_sec.items():
            if arm_name not in VALID_ARMS:
                raise ValueError(f"arm_wall_sec keys must be in {VALID_ARMS}, got {arm_name!r}")
            validated_wall[arm_name] = (
                None if val is None else _validate_nonneg_finite_float(val, f"arm_wall_sec[{arm_name!r}]")
            )

    n = len(paired_items)
    if n == 0:
        empty_ci = [0.0, 1.0]
        return ShortcutAuditReport(
            {
                "schema_version": AUDIT_SCHEMA_VERSION,
                "benchmark": benchmark,
                "n_items": 0,
                "empty_input": True,
                "correct_threshold": corr_thr,
                "invariance_sim_threshold": inv_thr,
                "score_collapse_tol": tol,
                # Primary paired item-level metrics
                "paired_evidence_dependence_count": 0,
                "paired_evidence_dependence_rate": 0.0,
                "paired_evidence_dependence_rate_ci95": list(empty_ci),
                "paired_net_score_drop": 0.0,
                "conditional_evidence_reliance": None,
                # Per-arm accuracies & leak rates (+ exact 95% Clopper-Pearson CIs)
                "acc_full": 0.0,
                "acc_blind": 0.0,
                "acc_occluded": 0.0,
                "blind_leak_rate": 0.0,
                "blind_leak_rate_ci95": list(empty_ci),
                "blind_leak_among_full_correct": None,
                "occlusion_leak_rate": 0.0,
                # Occlusion invariance + Manski censoring bounds
                "n_occlusion_invariant": 0,
                "n_invariance_censored": 0,
                "n_invariance_valid": 0,
                "occlusion_invariance_rate": None,
                "occlusion_invariance_rate_ci95": list(empty_ci),
                "occlusion_invariance_manski_low": None,
                "occlusion_invariance_manski_high": None,
                # Secondary / diagnostic legacy marginal fields
                "net_evidence_dependence": 0.0,
                "net_visual_dependence_score": 0.0,
                "mean_score_full": 0.0,
                "mean_score_blind": 0.0,
                "mean_score_occluded": 0.0,
                "net_score_evidence_dependence": 0.0,
                "score_retention_under_occlusion": 0.0,
                "marginal_diagnostics": {
                    "note": (
                        "Secondary marginal diagnostics retained for backward readability; "
                        "use paired_evidence_dependence_rate, paired_net_score_drop, and "
                        "conditional_evidence_reliance as primary metrics."
                    ),
                    "net_visual_dependence_score": 0.0,
                    "net_evidence_dependence": 0.0,
                    "net_score_evidence_dependence": 0.0,
                },
                # Strict counts & shortcut summary
                "shortcut_flagged_count": 0,
                "shortcut_flagged_rate": 0.0,
                "evidence_dependent_count": 0,
                "evidence_dependent_rate": 0.0,
                # Cap-hit confound detector
                "cap_hit_rate": 0.0,
                "max_arm_cap_hit_rate": 0.0,
                "overall_cap_hit_rate": 0.0,
                "cap_hit_rate_by_arm": {"full": 0.0, "blind": 0.0, "occluded": 0.0},
                "cap_hit_counts_by_arm": {"full": 0, "blind": 0, "occluded": 0},
                "cap_hit_warning_threshold": warn_thresh,
                "cap_hit_confound_warning": False,
                "cap_hit_confound_arms": [],
                "cap_hit_confound_message": None,
                "thinking_mode_summary": {
                    "thinking_enabled_items": 0,
                    "non_thinking_items": 0,
                    "reasoning_emitted_items": 0,
                    "short_cap_non_thinking_items": 0,
                },
                "overhead": {
                    "baseline_wall_sec": None,
                    "blind_wall_sec": None,
                    "occluded_wall_sec": None,
                    "audit_total_wall_sec": None,
                    "audit_extra_wall_sec": None,
                    "overhead_factor_total": None,
                    "overhead_factor_extra": None,
                    "within_2x_total": None,
                },
                "flagged_item_ids": [],
                "item_receipts": [] if include_item_receipts else None,
            }
        )

    full_ok_cnt = 0
    blind_ok_cnt = 0
    occ_ok_cnt = 0
    blind_given_full_cnt = 0
    paired_ev_dep_cnt = 0
    occ_inv_cnt = 0
    inv_censored_cnt = 0
    shortcut_cnt = 0
    ev_dep_cnt = 0

    score_full_sum = 0.0
    score_blind_sum = 0.0
    score_occ_sum = 0.0
    paired_drop_sum = 0.0

    cap_counts = {"full": 0, "blind": 0, "occluded": 0}
    observed_caps: dict[str, set[int]] = {"full": set(), "blind": set(), "occluded": set()}
    thinking_enabled_items = 0
    non_thinking_items = 0
    reasoning_emitted_items = 0
    short_cap_non_thinking_items = 0

    item_wall_sums = {"full": 0.0, "blind": 0.0, "occluded": 0.0}
    item_wall_counts = {"full": 0, "blind": 0, "occluded": 0}

    flagged_ids: list[str] = []
    item_receipts: list[dict[str, Any]] = []

    for pair in paired_items:
        f_out, b_out, o_out = pair.full, pair.blind, pair.occluded
        f_ok = f_out.is_correct(corr_thr)
        b_ok = b_out.is_correct(corr_thr)
        o_ok = o_out.is_correct(corr_thr)

        full_ok_cnt += int(f_ok)
        blind_ok_cnt += int(b_ok)
        occ_ok_cnt += int(o_ok)
        if f_ok and b_ok:
            blind_given_full_cnt += 1

        is_paired_ev_dep = bool(f_ok and not b_ok and not o_ok)
        if is_paired_ev_dep:
            paired_ev_dep_cnt += 1

        item_drop = f_out.score - max(b_out.score, o_out.score)
        score_full_sum += f_out.score
        score_blind_sum += b_out.score
        score_occ_sum += o_out.score
        paired_drop_sum += item_drop

        cap_arms: list[str] = []
        for arm_name, out in (("full", f_out), ("blind", b_out), ("occluded", o_out)):
            if out.is_cap_hit():
                cap_counts[arm_name] += 1
                cap_arms.append(arm_name)
            if out.max_new_tokens is not None and int(out.max_new_tokens) > 0:
                observed_caps[arm_name].add(int(out.max_new_tokens))
            if out.elapsed_sec is not None:
                item_wall_sums[arm_name] += float(out.elapsed_sec)
                item_wall_counts[arm_name] += 1

        cap_full = "full" in cap_arms
        cap_occ = "occluded" in cap_arms
        invariance_censored = bool((cap_full or cap_occ) and not (f_ok and o_ok))

        raw_inv_flag, inv_sim = _is_prediction_invariant(
            f_out.prediction,
            o_out.prediction,
            sim_threshold=inv_thr,
            full_score=f_out.score,
            occluded_score=o_out.score,
            score_collapse_tol=tol,
        )
        inv_flag: bool | None
        if invariance_censored:
            inv_censored_cnt += 1
            inv_flag = None
        else:
            inv_flag = raw_inv_flag
            if inv_flag:
                occ_inv_cnt += 1

        if f_out.thinking_enabled:
            thinking_enabled_items += 1
        else:
            non_thinking_items += 1
            if f_out.max_new_tokens is not None and int(f_out.max_new_tokens) <= 32 and cap_full:
                short_cap_non_thinking_items += 1
        if f_out.has_reasoning_trace():
            reasoning_emitted_items += 1

        flags: list[str] = []
        if b_ok:
            flags.append("blind_leak")
        if o_ok:
            flags.append("occlusion_leak")
        if inv_flag is True:
            flags.append("occlusion_invariant")
        if invariance_censored:
            flags.append("invariance_censored")
        if cap_full:
            flags.append("cap_hit_full")
        if cap_occ:
            flags.append("cap_hit_occluded")

        is_shortcut = bool(b_ok or o_ok or (inv_flag is True))
        if is_shortcut:
            shortcut_cnt += 1
            flagged_ids.append(pair.item_id)

        # Strict evidence-dependent count: requires binary paired reliance AND observed
        # non-invariance (excludes borderline full=0.55/occ=0.45 identical-prediction items
        # and cap-hit/censored items; see module docstring).
        is_ev_dep = bool(is_paired_ev_dep and (inv_flag is False) and not cap_full)
        if is_ev_dep:
            ev_dep_cnt += 1

        if not flags:
            classification = "evidence_dependent" if f_ok else "unsolved_full"
        elif "blind_leak" in flags:
            classification = "blind_shortcut"
        elif "occlusion_leak" in flags or "occlusion_invariant" in flags:
            classification = "occlusion_shortcut"
        else:
            classification = "cap_hit_confound"

        if include_item_receipts:
            item_receipts.append(
                {
                    "item_id": pair.item_id,
                    "classification": classification,
                    "flags": flags,
                    "scores": {
                        "full": round(f_out.score, 6),
                        "blind": round(b_out.score, 6),
                        "occluded": round(o_out.score, 6),
                    },
                    "correct": {"full": f_ok, "blind": b_ok, "occluded": o_ok},
                    "occlusion_prediction_similarity": round(inv_sim, 6),
                    "occlusion_invariant": inv_flag,
                    "invariance_censored": invariance_censored,
                    "cap_hit_arms": cap_arms,
                    "paired_evidence_dependent": is_paired_ev_dep,
                    "net_score_drop": round(item_drop, 6),
                }
            )

    acc_full = float(full_ok_cnt) / float(n)
    acc_blind = float(blind_ok_cnt) / float(n)
    acc_occluded = float(occ_ok_cnt) / float(n)

    # Primary paired item-level metrics
    paired_ev_dep_rate = float(paired_ev_dep_cnt) / float(n)
    paired_net_drop = paired_drop_sum / float(n)
    cond_ev_reliance = (
        round(float(paired_ev_dep_cnt) / float(full_ok_cnt), 6) if full_ok_cnt > 0 else None
    )
    blind_leak_given_full = (
        round(float(blind_given_full_cnt) / float(full_ok_cnt), 6) if full_ok_cnt > 0 else None
    )

    # Occlusion invariance with Manski censoring (no denominator dilution)
    n_inv_valid = n - inv_censored_cnt
    occ_inv_rate = (
        round(float(occ_inv_cnt) / float(n_inv_valid), 6) if n_inv_valid > 0 else None
    )
    manski_low = round(float(occ_inv_cnt) / float(n), 6)
    manski_high = round(float(occ_inv_cnt + inv_censored_cnt) / float(n), 6)

    # Exact 95% Clopper-Pearson confidence intervals
    blind_ci = clopper_pearson_ci(blind_ok_cnt, n, alpha=DEFAULT_CI_ALPHA)
    occ_inv_ci = clopper_pearson_ci(occ_inv_cnt, n_inv_valid, alpha=DEFAULT_CI_ALPHA)
    paired_ev_ci = clopper_pearson_ci(paired_ev_dep_cnt, n, alpha=DEFAULT_CI_ALPHA)

    # Secondary legacy marginal diagnostics
    net_ev_dep_marginal = acc_full - max(acc_blind, acc_occluded)
    mean_full = score_full_sum / float(n)
    mean_blind = score_blind_sum / float(n)
    mean_occ = score_occ_sum / float(n)
    net_score_dep_marginal = mean_full - max(mean_blind, mean_occ)
    score_ret_occ = (mean_occ / mean_full) if mean_full > 1e-12 else 0.0

    cap_rates = {arm: float(cap_counts[arm]) / float(n) for arm in VALID_ARMS}
    max_arm_cap = max(cap_rates.values())
    overall_cap = float(sum(cap_counts.values())) / float(3 * n)
    confound_arms = [arm for arm in VALID_ARMS if cap_rates[arm] >= warn_thresh]
    confound_warn = bool(confound_arms)

    confound_msg: str | None = None
    if confound_warn:
        arm_desc = ", ".join(
            f"{a}={cap_rates[a]:.1%}"
            + (f" (max_new_tokens={sorted(observed_caps[a])})" if observed_caps[a] else "")
            for a in confound_arms
        )
        confound_msg = (
            f"Truncation cap confound detected (>= {warn_thresh:.0%} threshold): {arm_desc}. "
            "Do not interpret zero/low recall or shortcut deltas without raising max_new_tokens."
        )

    w_full: float | None = None
    w_blind: float | None = None
    w_occ: float | None = None
    if validated_wall is not None:
        w_full = validated_wall.get("full")
        w_blind = validated_wall.get("blind")
        w_occ = validated_wall.get("occluded")
    elif all(item_wall_counts[a] == n for a in VALID_ARMS):
        w_full = item_wall_sums["full"]
        w_blind = item_wall_sums["blind"]
        w_occ = item_wall_sums["occluded"]

    overhead: dict[str, Any] = {
        "baseline_wall_sec": round(w_full, 4) if w_full is not None else None,
        "blind_wall_sec": round(w_blind, 4) if w_blind is not None else None,
        "occluded_wall_sec": round(w_occ, 4) if w_occ is not None else None,
        "audit_total_wall_sec": None,
        "audit_extra_wall_sec": None,
        "overhead_factor_total": None,
        "overhead_factor_extra": None,
        "within_2x_total": None,
    }
    if w_full is not None and w_blind is not None and w_occ is not None and w_full > 0.0:
        tot_w = w_full + w_blind + w_occ
        ext_w = w_blind + w_occ
        oh_tot = tot_w / w_full
        oh_ext = ext_w / w_full
        overhead.update(
            {
                "audit_total_wall_sec": round(tot_w, 4),
                "audit_extra_wall_sec": round(ext_w, 4),
                "overhead_factor_total": round(oh_tot, 4),
                "overhead_factor_extra": round(oh_ext, 4),
                "within_2x_total": bool(oh_tot <= 2.0),
            }
        )

    net_ev_dep_rounded = round(net_ev_dep_marginal, 6)
    net_score_dep_rounded = round(net_score_dep_marginal, 6)

    return ShortcutAuditReport(
        {
            "schema_version": AUDIT_SCHEMA_VERSION,
            "benchmark": benchmark,
            "n_items": n,
            "empty_input": False,
            "correct_threshold": corr_thr,
            "invariance_sim_threshold": inv_thr,
            "score_collapse_tol": tol,
            # Primary paired item-level metrics
            "paired_evidence_dependence_count": paired_ev_dep_cnt,
            "paired_evidence_dependence_rate": round(paired_ev_dep_rate, 6),
            "paired_evidence_dependence_rate_ci95": [round(paired_ev_ci[0], 6), round(paired_ev_ci[1], 6)],
            "paired_net_score_drop": round(paired_net_drop, 6),
            "conditional_evidence_reliance": cond_ev_reliance,
            # Per-arm accuracies & leak rates (+ exact 95% Clopper-Pearson CIs)
            "acc_full": round(acc_full, 6),
            "acc_blind": round(acc_blind, 6),
            "acc_occluded": round(acc_occluded, 6),
            "blind_leak_rate": round(acc_blind, 6),
            "blind_leak_rate_ci95": [round(blind_ci[0], 6), round(blind_ci[1], 6)],
            "blind_leak_among_full_correct": blind_leak_given_full,
            "occlusion_leak_rate": round(acc_occluded, 6),
            # Occlusion invariance + Manski censoring bounds
            "n_occlusion_invariant": occ_inv_cnt,
            "n_invariance_censored": inv_censored_cnt,
            "n_invariance_valid": n_inv_valid,
            "occlusion_invariance_rate": occ_inv_rate,
            "occlusion_invariance_rate_ci95": [round(occ_inv_ci[0], 6), round(occ_inv_ci[1], 6)],
            "occlusion_invariance_manski_low": manski_low,
            "occlusion_invariance_manski_high": manski_high,
            # Secondary / diagnostic legacy marginal fields
            "net_evidence_dependence": net_ev_dep_rounded,
            "net_visual_dependence_score": net_ev_dep_rounded,
            "mean_score_full": round(mean_full, 6),
            "mean_score_blind": round(mean_blind, 6),
            "mean_score_occluded": round(mean_occ, 6),
            "net_score_evidence_dependence": net_score_dep_rounded,
            "score_retention_under_occlusion": round(score_ret_occ, 6),
            "marginal_diagnostics": {
                "note": (
                    "Secondary marginal diagnostics retained for backward readability; "
                    "use paired_evidence_dependence_rate, paired_net_score_drop, and "
                    "conditional_evidence_reliance as primary metrics."
                ),
                "net_visual_dependence_score": net_ev_dep_rounded,
                "net_evidence_dependence": net_ev_dep_rounded,
                "net_score_evidence_dependence": net_score_dep_rounded,
            },
            # Strict counts & shortcut summary
            "shortcut_flagged_count": shortcut_cnt,
            "shortcut_flagged_rate": round(float(shortcut_cnt) / float(n), 6),
            "evidence_dependent_count": ev_dep_cnt,
            "evidence_dependent_rate": round(float(ev_dep_cnt) / float(n), 6),
            # Cap-hit confound detector
            "cap_hit_rate": round(cap_rates["full"], 6),
            "max_arm_cap_hit_rate": round(max_arm_cap, 6),
            "overall_cap_hit_rate": round(overall_cap, 6),
            "cap_hit_rate_by_arm": {k: round(v, 6) for k, v in cap_rates.items()},
            "cap_hit_counts_by_arm": dict(cap_counts),
            "cap_hit_warning_threshold": warn_thresh,
            "cap_hit_confound_warning": confound_warn,
            "cap_hit_confound_arms": confound_arms,
            "cap_hit_confound_message": confound_msg,
            "thinking_mode_summary": {
                "thinking_enabled_items": thinking_enabled_items,
                "non_thinking_items": non_thinking_items,
                "reasoning_emitted_items": reasoning_emitted_items,
                "short_cap_non_thinking_items": short_cap_non_thinking_items,
            },
            "overhead": overhead,
            "flagged_item_ids": flagged_ids,
            "item_receipts": item_receipts if include_item_receipts else None,
        }
    )


# ---------------------------------------------------------------------------
# Deterministic Image-Masking Utilities (Lazy NumPy / PIL)
# ---------------------------------------------------------------------------


def _load_rgb_array(image: Any) -> tuple[Any, tuple[int, int]]:
    """Lazily import ``numpy`` + ``PIL.Image`` and return ``(uint8 HxWx3 ndarray, (W, H))``."""
    import io

    import numpy as np
    from PIL import Image

    if isinstance(image, Image.Image):
        rgb = image.convert("RGB")
        arr = np.asarray(rgb, dtype=np.uint8).copy()
        return arr, rgb.size
    if isinstance(image, (bytes, bytearray, memoryview)):
        with Image.open(io.BytesIO(bytes(image))) as im:
            rgb = im.convert("RGB")
            arr = np.asarray(rgb, dtype=np.uint8).copy()
            return arr, rgb.size
    if isinstance(image, (str, os.PathLike)):
        with Image.open(os.fspath(image)) as im:
            rgb = im.convert("RGB")
            arr = np.asarray(rgb, dtype=np.uint8).copy()
            return arr, rgb.size
    if isinstance(image, np.ndarray):
        arr = np.asarray(image)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.ndim == 3 and arr.shape[2] == 4:
            arr = arr[:, :, :3]
        elif arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Expected HxW or HxWx3/4 image array, got shape {arr.shape}")
        arr_u8 = np.clip(arr, 0, 255).astype(np.uint8, copy=True)
        h, w = int(arr_u8.shape[0]), int(arr_u8.shape[1])
        return arr_u8, (w, h)
    raise TypeError(f"Unsupported image input type: {type(image).__name__}")


def _coerce_rgb_channel(val: Any, original: Any) -> int:
    if isinstance(val, bool) or not hasattr(val, "__index__"):
        raise ValueError(f"fill_value must be an int or 3-sequence of ints, got {original!r}")
    return max(0, min(255, int(val.__index__())))


def _validate_rgb_fill(fill_value: int | Sequence[int]) -> tuple[int, int, int]:
    if isinstance(fill_value, (bool, str, bytes, bytearray, memoryview)):
        raise ValueError(f"fill_value must be an int or 3-sequence of ints, got {fill_value!r}")
    if hasattr(fill_value, "__index__"):
        v = _coerce_rgb_channel(fill_value, fill_value)
        return (v, v, v)
    try:
        vals = list(fill_value)
    except TypeError as exc:
        raise ValueError(f"fill_value must be an int or 3-sequence of ints, got {fill_value!r}") from exc
    if len(vals) != 3:
        raise ValueError(f"fill_value must be an int or 3-sequence of ints, got {fill_value!r}")
    return (
        _coerce_rgb_channel(vals[0], fill_value),
        _coerce_rgb_channel(vals[1], fill_value),
        _coerce_rgb_channel(vals[2], fill_value),
    )


def _to_pil_rgb(arr: Any) -> Any:
    from PIL import Image

    return Image.fromarray(arr, mode="RGB")


def constant_fill(
    image: Any,
    *,
    fill_value: int | Sequence[int] = (128, 128, 128),
    return_array: bool = False,
) -> Any:
    """Create a deterministic solid-color blank image matching ``image`` dimensions."""
    import numpy as np

    _, (w, h) = _load_rgb_array(image)
    rgb = _validate_rgb_fill(fill_value)
    out = np.empty((h, w, 3), dtype=np.uint8)
    out[:, :, 0] = rgb[0]
    out[:, :, 1] = rgb[1]
    out[:, :, 2] = rgb[2]
    return out if return_array else _to_pil_rgb(out)


def gaussian_noise_fill(
    image: Any,
    *,
    seed: int = 0,
    mean: float = 128.0,
    std: float = 40.0,
    return_array: bool = False,
) -> Any:
    """Create a deterministic seeded Gaussian noise image matching ``image`` dimensions."""
    import numpy as np

    mean_f = _validate_finite_float(mean, "mean")
    std_f = _validate_nonneg_finite_float(std, "std")
    seed_u64 = _normalize_seed(seed, "seed")
    _, (w, h) = _load_rgb_array(image)
    rng = np.random.default_rng(seed_u64)
    noise = rng.normal(loc=mean_f, scale=std_f, size=(h, w, 3))
    out = np.clip(np.rint(noise), 0, 255).astype(np.uint8)
    return out if return_array else _to_pil_rgb(out)


def _resolve_region_boxes(w: int, h: int, *, occlude_fraction: float, region: str) -> list[tuple[int, int, int, int]]:
    frac = _validate_pos_unit_float(occlude_fraction, "occlude_fraction")
    reg = str(region).strip().lower()
    if reg == "center":
        side = math.sqrt(frac)
        bw = max(1, min(w, int(round(w * side))))
        bh = max(1, min(h, int(round(h * side))))
        x0 = (w - bw) // 2
        y0 = (h - bh) // 2
        return [(x0, y0, x0 + bw, y0 + bh)]
    if reg == "top_half":
        bh = max(1, min(h, int(round(h * frac))))
        return [(0, 0, w, bh)]
    if reg == "bottom_half":
        bh = max(1, min(h, int(round(h * frac))))
        return [(0, h - bh, w, h)]
    if reg == "left_half":
        bw = max(1, min(w, int(round(w * frac))))
        return [(0, 0, bw, h)]
    if reg == "right_half":
        bw = max(1, min(w, int(round(w * frac))))
        return [(w - bw, 0, w, h)]
    raise ValueError(f"Unsupported occlusion region {region!r}")


def _resolve_occlusion_boxes(
    w: int,
    h: int,
    *,
    bboxes: Sequence[Sequence[float]] | None = None,
    occlude_fraction: float = 0.5,
    region: str = "center",
    normalized_bboxes: bool | None = None,
    pad_px: int = 0,
    fallback_to_center: bool = False,
) -> tuple[list[tuple[int, int, int, int]], bool]:
    pad = _validate_nonneg_int(pad_px, "pad_px")
    if w <= 0 or h <= 0:
        return [], False
    if bboxes is not None:
        raw_boxes: list[tuple[float, float, float, float]] = []
        for b in bboxes:
            coords = list(b)
            if len(coords) != 4:
                raise ValueError(f"Each bbox must have 4 coords (x0, y0, x1, y1), got {b!r}")
            vals = tuple(_validate_finite_float(c, "bbox coordinate") for c in coords)
            raw_boxes.append((vals[0], vals[1], vals[2], vals[3]))

        if normalized_bboxes is None:
            is_norm = bool(raw_boxes) and all(
                0.0 <= b[0] <= 1.0 and 0.0 <= b[1] <= 1.0 and 0.0 <= b[2] <= 1.0 and 0.0 <= b[3] <= 1.0
                for b in raw_boxes
            )
        else:
            is_norm = bool(normalized_bboxes)

        boxes: list[tuple[int, int, int, int]] = []
        for x0, y0, x1, y1 in raw_boxes:
            if is_norm:
                ix0 = int(round(x0 * w))
                iy0 = int(round(y0 * h))
                ix1 = int(round(x1 * w))
                iy1 = int(round(y1 * h))
            else:
                ix0, iy0, ix1, iy1 = int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))
            ix0 = max(0, min(w, ix0 - pad))
            iy0 = max(0, min(h, iy0 - pad))
            ix1 = max(0, min(w, ix1 + pad))
            iy1 = max(0, min(h, iy1 + pad))
            if ix1 > ix0 and iy1 > iy0:
                boxes.append((ix0, iy0, ix1, iy1))
        if not boxes:
            if fallback_to_center:
                return _resolve_region_boxes(w, h, occlude_fraction=occlude_fraction, region="center"), True
            raise ValueError("bboxes yielded zero valid non-empty pixel regions")
        return boxes, False

    return _resolve_region_boxes(w, h, occlude_fraction=occlude_fraction, region=region), False


def center_or_bbox_occlude(
    image: Any,
    *,
    bboxes: Sequence[Sequence[float]] | None = None,
    occlude_fraction: float = 0.5,
    region: str = "center",
    mode: str = "constant",
    fill_value: int | Sequence[int] = (128, 128, 128),
    seed: int = 0,
    noise_mean: float = 128.0,
    noise_std: float = 40.0,
    normalized_bboxes: bool | None = None,
    pad_px: int = 0,
    fallback_to_center: bool = False,
    return_array: bool = False,
    return_receipt: bool = False,
) -> Any:
    """Deterministically occlude target bounding boxes or a centered area fraction of ``image``."""
    import hashlib

    import numpy as np

    eff_mode = str(mode).strip().lower()
    if eff_mode not in ("constant", "gaussian_noise"):
        raise ValueError(f"mode must be 'constant' or 'gaussian_noise', got {mode!r}")
    seed_u64 = _normalize_seed(seed, "seed")
    if eff_mode == "gaussian_noise":
        n_mean = _validate_finite_float(noise_mean, "noise_mean")
        n_std = _validate_nonneg_finite_float(noise_std, "noise_std")
    else:
        n_mean = 0.0
        n_std = 0.0

    arr, (w, h) = _load_rgb_array(image)
    boxes, used_fallback = _resolve_occlusion_boxes(
        w,
        h,
        bboxes=bboxes,
        occlude_fraction=occlude_fraction,
        region=region,
        normalized_bboxes=normalized_bboxes,
        pad_px=pad_px,
        fallback_to_center=fallback_to_center,
    )
    mask_2d = np.zeros((h, w), dtype=bool)

    if eff_mode == "constant":
        rgb = _validate_rgb_fill(fill_value)
        for x0, y0, x1, y1 in boxes:
            arr[y0:y1, x0:x1, 0] = rgb[0]
            arr[y0:y1, x0:x1, 1] = rgb[1]
            arr[y0:y1, x0:x1, 2] = rgb[2]
            mask_2d[y0:y1, x0:x1] = True
    else:
        rng = np.random.default_rng(seed_u64)
        for x0, y0, x1, y1 in boxes:
            patch = rng.normal(loc=n_mean, scale=n_std, size=(y1 - y0, x1 - x0, 3))
            arr[y0:y1, x0:x1, :] = np.clip(np.rint(patch), 0, 255).astype(np.uint8)
            mask_2d[y0:y1, x0:x1] = True

    out = arr if return_array else _to_pil_rgb(arr)
    if not return_receipt:
        return out

    masked_px = int(mask_2d.sum())
    total_px = max(1, w * h)
    region_label = "center_fallback" if used_fallback else ("bboxes" if bboxes is not None else str(region))
    receipt = {
        "width": w,
        "height": h,
        "mode": eff_mode,
        "region": region_label,
        "boxes_px": [list(b) for b in boxes],
        "masked_pixels": masked_px,
        "total_pixels": w * h,
        "masked_pixel_ratio": round(float(masked_px) / float(total_px), 6),
        "seed": int(seed),
        "pixel_sha256": hashlib.sha256(arr.tobytes()).hexdigest(),
    }
    return out, receipt


# ---------------------------------------------------------------------------
# Deterministic Text-Evidence Span Masking (Pure Stdlib)
# ---------------------------------------------------------------------------


class TextMaskResult(_FrozenRecord):
    """Provenance receipt for text/document evidence masking."""

    __slots__ = (
        "masked_text",
        "mode",
        "original_chars",
        "masked_chars",
        "masked_char_ratio",
        "n_spans_masked",
        "masked_spans",
        "sha256",
    )

    def __init__(
        self,
        masked_text: str,
        mode: str,
        original_chars: int,
        masked_chars: int,
        masked_char_ratio: float,
        n_spans_masked: int,
        masked_spans: tuple[tuple[int, int], ...],
        sha256: str,
    ) -> None:
        object.__setattr__(self, "masked_text", masked_text)
        object.__setattr__(self, "mode", mode)
        object.__setattr__(self, "original_chars", int(original_chars))
        object.__setattr__(self, "masked_chars", int(masked_chars))
        object.__setattr__(self, "masked_char_ratio", float(masked_char_ratio))
        object.__setattr__(self, "n_spans_masked", int(n_spans_masked))
        object.__setattr__(self, "masked_spans", tuple(masked_spans))
        object.__setattr__(self, "sha256", str(sha256))

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "original_chars": self.original_chars,
            "masked_chars": self.masked_chars,
            "masked_char_ratio": round(self.masked_char_ratio, 6),
            "n_spans_masked": self.n_spans_masked,
            "masked_spans": [list(sp) for sp in self.masked_spans],
            "sha256": self.sha256,
        }


def extract_evidence_values(gold_obj: Any, *, min_chars: int = 2) -> list[str]:
    """Iteratively collect non-null scalar evidence strings/variants from a gold extraction object.

    Uses an explicit DFS stack with cycle tracking (active ancestor container ``id`` set) so
    deeply nested or self-referential containers never raise ``RecursionError``.
    """
    min_c = _validate_nonneg_int(min_chars, "min_chars")
    out: list[str] = []
    seen: set[str] = set()

    def _add(s: str) -> None:
        cleaned = s.strip()
        if len(cleaned) >= min_c and cleaned.lower() not in seen:
            seen.add(cleaned.lower())
            out.append(cleaned)

    active_ids: set[int] = set()
    # Frame kinds: (0, node) -> visit node; (1, container_id) -> exit container.
    stack: list[tuple[int, Any]] = [(0, gold_obj)]
    iso_date_re: Any = None

    while stack:
        kind, node = stack.pop()
        if kind == 1:
            active_ids.discard(node)
            continue
        if node is None or isinstance(node, bool):
            continue
        if isinstance(node, dict):
            nid = id(node)
            if nid in active_ids:
                continue
            active_ids.add(nid)
            stack.append((1, nid))
            vals = list(node.values())
            for v in reversed(vals):
                stack.append((0, v))
            continue
        if hasattr(node, "items") and callable(node.items):
            nid = id(node)
            if nid in active_ids:
                continue
            active_ids.add(nid)
            stack.append((1, nid))
            vals = [v for _, v in node.items()]
            for v in reversed(vals):
                stack.append((0, v))
            continue
        if isinstance(node, (list, tuple)):
            nid = id(node)
            if nid in active_ids:
                continue
            active_ids.add(nid)
            stack.append((1, nid))
            for idx in range(len(node) - 1, -1, -1):
                stack.append((0, node[idx]))
            continue
        if isinstance(node, (int, float)):
            if isinstance(node, float) and not math.isfinite(node):
                continue
            s = str(node)
            _add(s)
            if isinstance(node, int) and abs(node) >= 1000:
                _add(f"{node:,}")
                _add(f"{node:,}".replace(",", "."))
                _add(f"{node:,}".replace(",", " "))
            elif isinstance(node, float):
                _add(f"{node:.2f}")
                _add(f"{node:,.2f}")
                _add(f"{node:.2f}".replace(".", ","))
            continue
        if isinstance(node, str):
            s = node.strip()
            if not s:
                continue
            _add(s)
            if iso_date_re is None:
                iso_date_re = _get_regexes()[0]
            m = iso_date_re.match(s)
            if m:
                y, mo, d = m.group(1), m.group(2), m.group(3)
                d_i, mo_i = str(int(d)), str(int(mo))
                for sep in ("/", "-", "."):
                    _add(f"{d}{sep}{mo}{sep}{y}")
                    _add(f"{mo}{sep}{d}{sep}{y}")
                    _add(f"{y}{sep}{mo}{sep}{d}")
                    _add(f"{d_i}{sep}{mo_i}{sep}{y}")
                    _add(f"{mo_i}{sep}{d_i}{sep}{y}")

    out.sort(key=len, reverse=True)
    return out


def _merge_spans(spans: Sequence[tuple[int, int]], doc_len: int) -> list[tuple[int, int]]:
    clipped: list[tuple[int, int]] = []
    for a, b in spans:
        sa = max(0, min(doc_len, int(a)))
        sb = max(0, min(doc_len, int(b)))
        if sb > sa:
            clipped.append((sa, sb))
    if not clipped:
        return []
    clipped.sort()
    merged: list[tuple[int, int]] = [clipped[0]]
    for sa, sb in clipped[1:]:
        pa, pb = merged[-1]
        if sa <= pb:
            merged[-1] = (pa, max(pb, sb))
        else:
            merged.append((sa, sb))
    return merged


def _find_value_spans(document: str, values: Sequence[str]) -> list[tuple[int, int]]:
    if not document or not values:
        return []
    import re

    spans: list[tuple[int, int]] = []
    for val in values:
        v = str(val or "").strip()
        if len(v) < 2:
            continue
        parts = [re.escape(p) for p in v.split()]
        if not parts:
            continue
        pat = r"\s+".join(parts)
        for m in re.finditer(pat, document, flags=re.IGNORECASE):
            spans.append((m.start(), m.end()))
    return _merge_spans(spans, len(document))


def _select_fraction_spans(document: str, occlude_fraction: float, seed: int) -> list[tuple[int, int]]:
    frac = _validate_pos_unit_float(occlude_fraction, "occlude_fraction")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an int, got {seed!r}")
    n = len(document)
    if n == 0:
        return []
    if frac >= 1.0:
        return [(0, n)]

    segments: list[tuple[int, int]] = []
    pos = 0
    sentence_split_re = _get_regexes()[1]
    for m in sentence_split_re.finditer(document):
        end = m.start()
        if end > pos:
            segments.append((pos, end))
        pos = m.end()
    if pos < n:
        segments.append((pos, n))

    if len(segments) <= 1:
        span_len = max(1, int(round(n * frac)))
        start = (n - span_len) // 2
        return [(start, start + span_len)]

    import random

    target_chars = max(1, int(round(n * frac)))
    rng = random.Random(int(seed))
    order = list(range(len(segments)))
    rng.shuffle(order)
    chosen: list[tuple[int, int]] = []
    covered = 0
    for idx in order:
        seg = segments[idx]
        chosen.append(seg)
        covered += seg[1] - seg[0]
        if covered >= target_chars:
            break
    return _merge_spans(chosen, n)


def mask_document_evidence(
    document: str,
    *,
    mode: str = "occlude_spans",
    evidence_spans: Sequence[tuple[int, int]] | None = None,
    evidence_values: Sequence[str] | None = None,
    occlude_fraction: float = 0.5,
    min_masked_fraction: float = 0.0,
    placeholder: str = "[REDACTED]",
    blank_text: str = "",
    seed: int = 0,
) -> TextMaskResult:
    """Deterministically blank or counterfactually mask text evidence spans inside ``document``."""
    import hashlib

    eff_mode = str(mode).strip().lower()
    if eff_mode not in ("blank", "occlude_spans", "occlude_fraction"):
        raise ValueError(f"mode must be 'blank', 'occlude_spans', or 'occlude_fraction', got {mode!r}")
    occ_frac = _validate_pos_unit_float(occlude_fraction, "occlude_fraction")
    min_mask_frac = _validate_unit_float(min_masked_fraction, "min_masked_fraction")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an int, got {seed!r}")

    doc = str(document or "")
    n = len(doc)

    if n == 0:
        out_txt = blank_text if eff_mode == "blank" else ""
        return TextMaskResult(
            masked_text=out_txt,
            mode=eff_mode,
            original_chars=0,
            masked_chars=0,
            masked_char_ratio=0.0,
            n_spans_masked=0,
            masked_spans=(),
            sha256=hashlib.sha256(out_txt.encode("utf-8")).hexdigest(),
        )

    if eff_mode == "blank":
        return TextMaskResult(
            masked_text=blank_text,
            mode="blank",
            original_chars=n,
            masked_chars=n,
            masked_char_ratio=1.0,
            n_spans_masked=1,
            masked_spans=((0, n),),
            sha256=hashlib.sha256(blank_text.encode("utf-8")).hexdigest(),
        )

    spans: list[tuple[int, int]] = []
    if eff_mode == "occlude_spans":
        if evidence_spans is not None:
            spans.extend((int(a), int(b)) for a, b in evidence_spans)
        if evidence_values is not None:
            spans.extend(_find_value_spans(doc, evidence_values))
        spans = _merge_spans(spans, n)
        covered = sum(b - a for a, b in spans)
        if not spans or (min_mask_frac > 0.0 and (float(covered) / float(n)) < min_mask_frac):
            fallback = _select_fraction_spans(doc, max(occ_frac, min_mask_frac), seed)
            spans = _merge_spans(list(spans) + fallback, n)
    else:
        spans = _select_fraction_spans(doc, occ_frac, seed)

    parts: list[str] = []
    cursor = 0
    for a, b in spans:
        parts.append(doc[cursor:a])
        parts.append(placeholder)
        cursor = b
    parts.append(doc[cursor:])
    masked_text = "".join(parts)
    masked_chars = sum(b - a for a, b in spans)

    return TextMaskResult(
        masked_text=masked_text,
        mode=eff_mode,
        original_chars=n,
        masked_chars=masked_chars,
        masked_char_ratio=float(masked_chars) / float(n),
        n_spans_masked=len(spans),
        masked_spans=tuple(spans),
        sha256=hashlib.sha256(masked_text.encode("utf-8")).hexdigest(),
    )


# ---------------------------------------------------------------------------
# Synthetic SFT Pair Accept / Reject Filter with Provenance Receipts
# ---------------------------------------------------------------------------


class SFTShortcutFilterPolicy(_FrozenRecord):
    """Filtering thresholds for accepting or rejecting synthetic SFT training pairs."""

    __slots__ = (
        "min_full_score",
        "max_blind_score",
        "max_occluded_score",
        "min_net_score_drop",
        "invariance_sim_threshold",
        "score_collapse_tol",
        "reject_blind_leak",
        "reject_occlusion_leak",
        "reject_occlusion_invariant",
        "reject_cap_hit_full",
        "reject_invariance_censored",
        "require_full_correct",
    )

    def __init__(
        self,
        *,
        min_full_score: float = DEFAULT_CORRECT_THRESHOLD,
        max_blind_score: float = DEFAULT_CORRECT_THRESHOLD,
        max_occluded_score: float = DEFAULT_CORRECT_THRESHOLD,
        min_net_score_drop: float = 0.15,
        invariance_sim_threshold: float = DEFAULT_INVARIANCE_SIM_THRESHOLD,
        score_collapse_tol: float = DEFAULT_SCORE_COLLAPSE_TOL,
        reject_blind_leak: bool = True,
        reject_occlusion_leak: bool = True,
        reject_occlusion_invariant: bool = True,
        reject_cap_hit_full: bool = True,
        reject_invariance_censored: bool = True,
        require_full_correct: bool = True,
    ) -> None:
        min_full = _validate_unit_float(min_full_score, "min_full_score")
        max_blind = _validate_unit_float(max_blind_score, "max_blind_score")
        max_occ = _validate_unit_float(max_occluded_score, "max_occluded_score")
        min_drop = _validate_unit_float(min_net_score_drop, "min_net_score_drop")
        inv_thr = _validate_unit_float(invariance_sim_threshold, "invariance_sim_threshold")
        tol = _validate_nonneg_finite_float(score_collapse_tol, "score_collapse_tol")

        object.__setattr__(self, "min_full_score", min_full)
        object.__setattr__(self, "max_blind_score", max_blind)
        object.__setattr__(self, "max_occluded_score", max_occ)
        object.__setattr__(self, "min_net_score_drop", min_drop)
        object.__setattr__(self, "invariance_sim_threshold", inv_thr)
        object.__setattr__(self, "score_collapse_tol", tol)
        object.__setattr__(self, "reject_blind_leak", bool(reject_blind_leak))
        object.__setattr__(self, "reject_occlusion_leak", bool(reject_occlusion_leak))
        object.__setattr__(self, "reject_occlusion_invariant", bool(reject_occlusion_invariant))
        object.__setattr__(self, "reject_cap_hit_full", bool(reject_cap_hit_full))
        object.__setattr__(self, "reject_invariance_censored", bool(reject_invariance_censored))
        object.__setattr__(self, "require_full_correct", bool(require_full_correct))

    def to_dict(self) -> dict[str, Any]:
        return {
            "min_full_score": self.min_full_score,
            "max_blind_score": self.max_blind_score,
            "max_occluded_score": self.max_occluded_score,
            "min_net_score_drop": self.min_net_score_drop,
            "invariance_sim_threshold": self.invariance_sim_threshold,
            "score_collapse_tol": self.score_collapse_tol,
            "reject_blind_leak": self.reject_blind_leak,
            "reject_occlusion_leak": self.reject_occlusion_leak,
            "reject_occlusion_invariant": self.reject_occlusion_invariant,
            "reject_cap_hit_full": self.reject_cap_hit_full,
            "reject_invariance_censored": self.reject_invariance_censored,
            "require_full_correct": self.require_full_correct,
        }


def filter_synthetic_sft_pairs(
    records: Sequence[Mapping[str, Any]],
    paired_outcomes: Sequence[PairedAuditItem] | Mapping[str, PairedAuditItem],
    *,
    policy: SFTShortcutFilterPolicy | None = None,
    id_key: str = "id",
    corpus_name: str = "synthetic_sft",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Accept or reject synthetic SFT records using 3-arm shortcut audit outcomes.

    Returns ``(accepted_records, rejected_entries, provenance_receipt)``.
    """
    import hashlib
    import json

    pol = policy if policy is not None else SFTShortcutFilterPolicy()
    if hasattr(paired_outcomes, "items") and callable(paired_outcomes.items):
        outcome_map = dict(paired_outcomes)  # type: ignore[arg-type]
    else:
        outcome_map = {p.item_id: p for p in paired_outcomes}

    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    reason_counts: dict[str, int] = {}
    decision_rows: list[dict[str, Any]] = []

    for idx, rec in enumerate(records):
        rec_dict = dict(rec)
        raw_id = rec_dict.get(id_key)
        iid = f"row:{idx}" if (raw_id is None or (isinstance(raw_id, str) and not raw_id.strip())) else str(raw_id)
        pair = outcome_map.get(iid)
        reasons: list[str] = []

        if pair is None:
            reasons.append("missing_audit_outcome")
            scores_d: dict[str, float | None] = {"full": None, "blind": None, "occluded": None}
            inv_sim = 0.0
            inv_flag: bool | None = None
            invariance_censored = False
            cap_arms: list[str] = []
        else:
            f_out, b_out, o_out = pair.full, pair.blind, pair.occluded
            scores_d = {
                "full": round(f_out.score, 6),
                "blind": round(b_out.score, 6),
                "occluded": round(o_out.score, 6),
            }
            cap_arms = [
                name
                for name, out in (("full", f_out), ("blind", b_out), ("occluded", o_out))
                if out.is_cap_hit()
            ]
            f_ok = f_out.is_correct(pol.min_full_score)
            o_ok = o_out.is_correct(pol.max_occluded_score)
            invariance_censored = bool((("full" in cap_arms) or ("occluded" in cap_arms)) and not (f_ok and o_ok))

            raw_inv_flag, inv_sim = _is_prediction_invariant(
                f_out.prediction,
                o_out.prediction,
                sim_threshold=pol.invariance_sim_threshold,
                full_score=f_out.score,
                occluded_score=o_out.score,
                score_collapse_tol=pol.score_collapse_tol,
            )
            inv_flag = None if invariance_censored else raw_inv_flag

            if pol.reject_cap_hit_full and "full" in cap_arms:
                reasons.append("cap_hit_full")
            if pol.reject_invariance_censored and invariance_censored:
                reasons.append("invariance_censored")
            if pol.require_full_correct and not f_ok:
                reasons.append("full_below_threshold")
            if pol.reject_blind_leak and (
                b_out.is_correct(pol.max_blind_score) or b_out.score >= float(pol.max_blind_score)
            ):
                reasons.append("blind_shortcut_leak")
            if pol.reject_occlusion_leak and (o_ok or o_out.score >= float(pol.max_occluded_score)):
                reasons.append("occlusion_shortcut_leak")
            if pol.reject_occlusion_invariant and inv_flag is True:
                reasons.append("occlusion_invariant_prediction")
            net_drop = f_out.score - max(b_out.score, o_out.score)
            if float(pol.min_net_score_drop) > 0.0 and net_drop < float(pol.min_net_score_drop):
                reasons.append("insufficient_evidence_dependence")

        if not reasons:
            accepted.append(rec_dict)
            decision_rows.append(
                {
                    "index": idx,
                    "item_id": iid,
                    "decision": "accept",
                    "reasons": [],
                    "scores": scores_d,
                    "occlusion_prediction_similarity": round(inv_sim, 6),
                    "occlusion_invariant": inv_flag,
                    "invariance_censored": invariance_censored,
                    "cap_hit_arms": cap_arms,
                }
            )
        else:
            for r in reasons:
                reason_counts[r] = reason_counts.get(r, 0) + 1
            entry = {
                "index": idx,
                "item_id": iid,
                "decision": "reject",
                "reasons": reasons,
                "scores": scores_d,
                "occlusion_prediction_similarity": round(inv_sim, 6),
                "occlusion_invariant": inv_flag,
                "invariance_censored": invariance_censored,
                "cap_hit_arms": cap_arms,
                "record": rec_dict,
            }
            rejected.append(entry)
            decision_rows.append({k: v for k, v in entry.items() if k != "record"})

    total = len(records)
    digest_payload = json.dumps(
        {
            "corpus_name": corpus_name,
            "policy": pol.to_dict(),
            "decisions": decision_rows,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")

    receipt: dict[str, Any] = {
        "schema_version": AUDIT_SCHEMA_VERSION,
        "generated_at_utc": _utc_now_iso(),
        "corpus_name": corpus_name,
        "policy": pol.to_dict(),
        "total_records": total,
        "accepted_records": len(accepted),
        "rejected_records": len(rejected),
        "accept_rate": round(float(len(accepted)) / float(total), 6) if total > 0 else 0.0,
        "reject_rate": round(float(len(rejected)) / float(total), 6) if total > 0 else 0.0,
        "rejected_by_reason": dict(sorted(reason_counts.items())),
        "decisions": decision_rows,
        "provenance_sha256": hashlib.sha256(digest_payload).hexdigest(),
    }
    return accepted, rejected, receipt


__all__ = [
    "AUDIT_SCHEMA_VERSION",
    "CAP_HIT_FINISH_REASONS",
    "DEFAULT_CAP_HIT_WARNING_THRESHOLD",
    "DEFAULT_CI_ALPHA",
    "DEFAULT_CORRECT_THRESHOLD",
    "DEFAULT_INVARIANCE_SIM_THRESHOLD",
    "DEFAULT_SCORE_COLLAPSE_TOL",
    "DEFAULT_SUBSAMPLE_FRACTION",
    "DEFAULT_SUBSAMPLE_MIN_ITEMS",
    "VALID_ARMS",
    "ArmOutcome",
    "PairedAuditItem",
    "SFTShortcutFilterPolicy",
    "ShortcutAuditReport",
    "TextMaskResult",
    "center_or_bbox_occlude",
    "clopper_pearson_ci",
    "constant_fill",
    "extract_evidence_values",
    "filter_synthetic_sft_pairs",
    "gaussian_noise_fill",
    "mask_document_evidence",
    "pair_arm_outcomes",
    "score_three_arm_audit",
    "select_shortcut_audit_indices",
]
