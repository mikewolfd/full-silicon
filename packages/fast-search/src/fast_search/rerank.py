"""Pure-Python duck-typed candidate rerank fusion (`LayaRerankFusion`, `build_rerank_noul_qdef`, `format_candidate_concept_summary`)."""

from __future__ import annotations
from typing import Literal

from collections.abc import Callable, Mapping, Sequence
import math
import threading
from typing import Any

import numpy as np

from ._math import accepts_kwarg

_SCHEME_URN_PREFIX = "urn:ref:atlas-resource-scheme:"
_EXACT_MATCH_REASONS: frozenset[str] = frozenset(
    {"exact_preferred", "exact_alternate", "exact_hidden"}
)

def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or int(value) <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _validate_finite_float(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a finite float, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be a finite float, got {value!r}")
    return out

def _short_scheme_name(scheme: Any) -> str:
    raw = str(scheme or "").strip()
    if raw.startswith(_SCHEME_URN_PREFIX):
        return raw[len(_SCHEME_URN_PREFIX) :]
    return raw


def _truncate_with_ellipsis(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    if max_chars <= 3:
        return text[:max_chars]
    prefix = text[: max_chars - 3].rstrip(" ,;:-") or text[: max_chars - 3].rstrip()
    return prefix + "..."


def format_candidate_concept_summary(
    candidate: Mapping[str, Any],
    *,
    max_definition_chars: int = 200,
    max_broader: int = 4,
    max_label_chars: int = 160,
    max_broader_chars: int = 120,
) -> str:
    """Format a hydrated RefSpec concept dict into a compact summary for Laya ``head_max_len=192``."""
    label = " ".join(str(candidate.get("label") or "").split())
    if label and max_label_chars > 0 and len(label) > max_label_chars:
        label = _truncate_with_ellipsis(label, int(max_label_chars))
    scheme = _short_scheme_name(candidate.get("scheme"))
    defn_raw = str(candidate.get("definition") or "").strip()
    broader_raw = candidate.get("broaderLabels")

    parts: list[str] = [f"Concept: {label}" if label else "Concept: (unlabeled)"]
    if scheme:
        parts.append(f"Scheme: {scheme}")

    if (
        max_broader > 0
        and max_broader_chars > 0
        and isinstance(broader_raw, Sequence)
        and not isinstance(broader_raw, (str, bytes))
    ):
        broader_items = [
            " ".join(str(b).split()) for b in broader_raw if str(b).strip()
        ][: int(max_broader)]
        if broader_items:
            broader_str = ", ".join(broader_items)
            if len(broader_str) > max_broader_chars:
                broader_str = _truncate_with_ellipsis(broader_str, int(max_broader_chars))
            parts.append("Broader: " + broader_str)

    if defn_raw and max_definition_chars > 0:
        clean_def = " ".join(defn_raw.split())
        if len(clean_def) > max_definition_chars:
            clean_def = clean_def[: max(1, max_definition_chars - 1)].rstrip() + "…"
        parts.append(f"Definition: {clean_def}")

    return " | ".join(parts)


def build_rerank_noul_qdef(
    candidate: Mapping[str, Any],
    *,
    index: int = 0,
    max_definition_chars: int = 200,
    max_broader: int = 4,
    max_label_chars: int = 160,
    max_broader_chars: int = 120,
) -> dict[str, Any]:
    """Build a valid Laya ``noul`` typed-question payload judging query-to-concept relevance.

    Sized deliberately to stay well below Laya's ``head_max_len=192`` token budget (0% truncation)
    and land in Laya's fastest ``s128``/``s192`` ANE sequence buckets.
    """
    summary = format_candidate_concept_summary(
        candidate,
        max_definition_chars=max_definition_chars,
        max_broader=max_broader,
        max_label_chars=max_label_chars,
        max_broader_chars=max_broader_chars,
    )
    return {
        "id": f"refspec_rerank_{int(index)}",
        "type": "noul",
        "instructions": (
            "Does this vocabulary concept directly and concisely match the user query? "
            + summary
        ),
        "criteria": {
            "false": "Unrelated, ambiguous, or an overly narrow subdivision.",
            "true": "Direct, concise, accurate vocabulary match for the query.",
        },
    }


def _is_exact_candidate(candidate: Mapping[str, Any], query_lower: str) -> bool:
    reason = candidate.get("matchReason") or candidate.get("_matchReason")
    if reason in _EXACT_MATCH_REASONS:
        return True
    if not query_lower:
        return False
    label_lower = str(candidate.get("label") or "").strip().lower()
    if label_lower == query_lower:
        return True
    labels = candidate.get("labels")
    if isinstance(labels, Sequence) and not isinstance(labels, (str, bytes)):
        return any(
            isinstance(lbl, Mapping) and str(lbl.get("text") or "").strip().lower() == query_lower
            for lbl in labels
        )
    return False


def _copy_candidate(candidate: Mapping[str, Any]) -> dict[str, Any]:
    card = dict(candidate)
    if isinstance(card.get("counterparts"), list):
        card["counterparts"] = [dict(cp) if isinstance(cp, Mapping) else cp for cp in card["counterparts"]]
    return card


def _deduplicate_by_label(ordered: Sequence[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    grouped: list[dict[str, Any]] = []
    by_label: dict[str, dict[str, Any]] = {}
    for item in ordered:
        key = str(item.get("label") or "").strip().lower()
        existing = by_label.get(key)
        if existing is None:
            if len(grouped) >= limit:
                continue
            card = _copy_candidate(item)
            by_label[key] = card
            grouped.append(card)
        else:
            counterparts = existing.setdefault("counterparts", [])
            counterparts.append(
                {
                    "id": item.get("id"),
                    "scheme": item.get("scheme"),
                    "release": item.get("release"),
                    "label": item.get("label"),
                    "definition": item.get("definition"),
                    "sourceRecord": item.get("sourceRecord"),
                }
            )
    return grouped


def _validate_binary_profile(profile: Any, *, name: str = "binary_profile") -> Any:
    if profile is None:
        return None
    if callable(getattr(profile, "apply", None)):
        return profile
    if (
        isinstance(profile, Sequence)
        and not isinstance(profile, (str, bytes))
        and len(profile) == 2
    ):
        a_raw, b_raw = profile[0], profile[1]
        if isinstance(a_raw, (bool, np.bool_)) or isinstance(b_raw, (bool, np.bool_)):
            raise ValueError(f"{name} Platt tuple must contain floats, got {profile!r}")
        a, b = float(a_raw), float(b_raw)
        if not (math.isfinite(a) and math.isfinite(b)):
            raise ValueError(f"{name} Platt parameters must be finite, got {profile!r}")
        return (a, b)
    raise TypeError(
        f"`{name}` must implement `.apply(probs, from_probs=True)` or be a `(platt_a, platt_b)` pair"
    )


def _apply_binary_calibration(probs: Sequence[float], profile: Any | None) -> list[float]:
    if not probs:
        return []
    if profile is None:
        return [float(p) for p in probs]
    arr = np.asarray(probs, dtype=np.float64)
    apply_fn = getattr(profile, "apply", None)
    if callable(apply_fn):
        if accepts_kwarg(apply_fn, "from_probs"):
            cal = np.asarray(apply_fn(arr, from_probs=True), dtype=np.float64).reshape(-1)
        else:
            cal = np.asarray(apply_fn(arr), dtype=np.float64).reshape(-1)
    else:
        a, b = float(profile[0]), float(profile[1])
        p_clamped = np.clip(arr, 1e-7, 1.0 - 1e-7)
        logits = np.log(p_clamped / (1.0 - p_clamped))
        z = np.clip(a * logits + b, -30.0, 30.0)
        cal = 1.0 / (1.0 + np.exp(-z))
    if cal.size != len(probs):
        raise RuntimeError(
            f"binary_profile returned {cal.size} calibrated probabilities for {len(probs)} inputs"
        )
    out: list[float] = []
    for v in cal.tolist():
        fv = float(v)
        out.append(0.5 if not math.isfinite(fv) else max(0.0, min(1.0, fv)))
    return out


def _sanitize_prob_list(probs: Sequence[float], expected_len: int, backend_label: str) -> list[float]:
    if len(probs) != expected_len:
        raise RuntimeError(
            f"{backend_label} returned {len(probs)} scores for {expected_len} candidates"
        )
    clean: list[float] = []
    for p in probs:
        fp = float(p)
        clean.append(0.5 if not math.isfinite(fp) else max(0.0, min(1.0, fp)))
    return clean


class LayaRerankFusion:
    """RefSpec ``CandidateReranker`` fusing batched Laya ``noul`` scores with strict Tier-0 exact pinning.

    Accepts any injected Laya backend (``LayaAneBackend``, ``LayaHeteroEngine``,
    ``LayaMlxGpuBackend``, or a lightweight test fake implementing ``encode_items_for_state``
    or ``encode_state`` + ``encode_item`` along with ``score_noul_batch`` or ``score_choice_batch``),
    plus optional Platt probability calibration (``binary_profile``) and lazy confidence-cascade
    escalation to a stronger scorer (such as ``Kev08bMlxBackend`` via ``score_multi_states``,
    with optional ``escalation_binary_profile``).

    When ``attach_score=True``, each reranked candidate's ``layaScore`` field holds the final
    post-calibration/post-escalation rerank probability (matching ``rerankConfidence`` when
    ``attach_confidence=True``).
    """

    def __init__(
        self,
        backend: Any | None = None,
        *,
        backend_factory: Callable[[], Any] | None = None,
        max_rerank: int = 20,
        prior_weight: float = 0.25,
        deduplicate_labels: bool = True,
        attach_score: bool = True,
        max_definition_chars: int = 200,
        max_broader: int = 4,
        max_label_chars: int = 160,
        max_broader_chars: int = 120,
        max_len: int | None = None,
        on_truncate: Literal["warn", "error", "ignore"] = "ignore",
        fallback_on_error: bool = False,
        binary_profile: Any | None = None,
        escalation_binary_profile: Any | None = None,
        escalation_backend: Any | None = None,
        escalation_factory: Callable[[], Any] | None = None,
        uncertainty_band: tuple[float, float] = (0.30, 0.70),
        escalation_margin: float = 0.08,
        max_escalation_candidates: int = 8,
        kev_batch_docs: int = 8,
        high_confidence_threshold: float = 0.70,
        low_confidence_threshold: float = 0.35,
        attach_confidence: bool = False,
    ) -> None:
        if (backend is None) == (backend_factory is None):
            raise ValueError("Provide exactly one of `backend` or `backend_factory`")
        if backend_factory is not None and not callable(backend_factory):
            raise TypeError("`backend_factory` must be callable")
        if escalation_backend is not None and escalation_factory is not None:
            raise ValueError("Provide at most one of `escalation_backend` or `escalation_factory`")
        if escalation_factory is not None and not callable(escalation_factory):
            raise TypeError("`escalation_factory` must be callable")
        prior_w = _validate_finite_float(prior_weight, "prior_weight")
        if not (0.0 <= prior_w <= 1.0):
            raise ValueError(f"prior_weight must be in [0.0, 1.0], got {prior_weight!r}")
        if on_truncate not in ("warn", "error", "ignore"):
            raise ValueError(f"on_truncate must be 'warn', 'error', or 'ignore', got {on_truncate!r}")

        if (
            not isinstance(uncertainty_band, Sequence)
            or isinstance(uncertainty_band, (str, bytes))
            or len(uncertainty_band) != 2
        ):
            raise ValueError(f"uncertainty_band must be a (low, high) pair, got {uncertainty_band!r}")
        band_lo = _validate_finite_float(uncertainty_band[0], "uncertainty_band[0]")
        band_hi = _validate_finite_float(uncertainty_band[1], "uncertainty_band[1]")
        if not (0.0 <= band_lo <= band_hi <= 1.0):
            raise ValueError(
                f"uncertainty_band must satisfy 0.0 <= low <= high <= 1.0, got {uncertainty_band!r}"
            )

        margin_f = _validate_finite_float(escalation_margin, "escalation_margin")
        if margin_f < 0.0:
            raise ValueError(f"escalation_margin must be finite and >= 0.0, got {escalation_margin!r}")

        hi_thr = _validate_finite_float(high_confidence_threshold, "high_confidence_threshold")
        lo_thr = _validate_finite_float(low_confidence_threshold, "low_confidence_threshold")
        if not (0.0 <= lo_thr <= hi_thr <= 1.0):
            raise ValueError(
                "confidence thresholds must satisfy 0.0 <= low_confidence_threshold <= "
                f"high_confidence_threshold <= 1.0, got ({lo_thr!r}, {hi_thr!r})"
            )

        self._backend: Any | None = backend
        self._backend_factory: Callable[[], Any] | None = backend_factory
        self._owns_backend: bool = False
        self._escalation_backend: Any | None = escalation_backend
        self._escalation_factory: Callable[[], Any] | None = escalation_factory
        self._owns_escalation: bool = False
        self._lock = threading.Lock()

        self.max_rerank: int = _validate_positive_int(max_rerank, "max_rerank")
        self.prior_weight: float = prior_w
        self.deduplicate_labels: bool = bool(deduplicate_labels)
        self.attach_score: bool = bool(attach_score)
        self.max_definition_chars: int = max(0, int(max_definition_chars))
        self.max_broader: int = max(0, int(max_broader))
        self.max_label_chars: int = max(0, int(max_label_chars))
        self.max_broader_chars: int = max(0, int(max_broader_chars))
        self.max_len: int | None = (
            _validate_positive_int(max_len, "max_len") if max_len is not None else None
        )
        self.on_truncate: Literal["warn", "error", "ignore"] = on_truncate
        self.fallback_on_error: bool = bool(fallback_on_error)
        self.binary_profile: Any | None = _validate_binary_profile(binary_profile)
        self.escalation_binary_profile: Any | None = _validate_binary_profile(
            escalation_binary_profile, name="escalation_binary_profile"
        )
        self.uncertainty_band: tuple[float, float] = (band_lo, band_hi)
        self.escalation_margin: float = margin_f
        self.max_escalation_candidates: int = _validate_positive_int(
            max_escalation_candidates, "max_escalation_candidates"
        )
        self.kev_batch_docs: int = _validate_positive_int(kev_batch_docs, "kev_batch_docs")
        self.high_confidence_threshold: float = hi_thr
        self.low_confidence_threshold: float = lo_thr
        self.attach_confidence: bool = bool(attach_confidence)

    def _get_backend(self) -> Any:
        be = self._backend
        if be is not None:
            return be
        with self._lock:
            be = self._backend
            if be is not None:
                return be
            assert self._backend_factory is not None
            be = self._backend_factory()
            self._backend = be
            self._owns_backend = True
            return be

    def _get_escalation_backend(self) -> Any | None:
        be = self._escalation_backend
        if be is not None:
            return be
        if self._escalation_factory is None:
            return None
        with self._lock:
            be = self._escalation_backend
            if be is not None:
                return be
            be = self._escalation_factory()
            self._escalation_backend = be
            self._owns_escalation = True
            return be

    @property
    def is_initialized(self) -> bool:
        return self._backend is not None

    @property
    def is_escalation_initialized(self) -> bool:
        return self._escalation_backend is not None

    def _classify_decision(
        self, score: float
    ) -> Literal["high_confidence", "disambiguate", "low_confidence"]:
        if score >= self.high_confidence_threshold:
            return "high_confidence"
        if score < self.low_confidence_threshold:
            return "low_confidence"
        return "disambiguate"

    def _build_qdefs(self, candidates: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            build_rerank_noul_qdef(
                cand,
                index=i,
                max_definition_chars=self.max_definition_chars,
                max_broader=self.max_broader,
                max_label_chars=self.max_label_chars,
                max_broader_chars=self.max_broader_chars,
            )
            for i, cand in enumerate(candidates)
        ]

    def _score_with_laya_style_backend(
        self,
        backend: Any,
        state: dict[str, str],
        qdefs: Sequence[dict[str, Any]],
        *,
        backend_label: str = "Laya backend",
    ) -> list[float]:
        enc_batch_fn = getattr(backend, "encode_items_for_state", None)
        if callable(enc_batch_fn):
            enc_kwargs: dict[str, Any] = {}
            if self.max_len is not None and accepts_kwarg(enc_batch_fn, "max_len"):
                enc_kwargs["max_len"] = self.max_len
            if accepts_kwarg(enc_batch_fn, "on_truncate"):
                enc_kwargs["on_truncate"] = self.on_truncate
            encoded_items = enc_batch_fn(state, qdefs, **enc_kwargs)
        else:
            enc_item_fn = getattr(backend, "encode_item", None)
            if not callable(enc_item_fn):
                raise TypeError(
                    f"Injected {backend_label} {type(backend).__name__!r} must implement "
                    "`encode_items_for_state` or `encode_item`"
                )
            enc_state_fn = getattr(backend, "encode_state", None)
            st_ids = enc_state_fn(state) if callable(enc_state_fn) else None
            encoded_items = []
            for qd in qdefs:
                item_kwargs: dict[str, Any] = {}
                if self.max_len is not None and accepts_kwarg(enc_item_fn, "max_len"):
                    item_kwargs["max_len"] = self.max_len
                if accepts_kwarg(enc_item_fn, "on_truncate"):
                    item_kwargs["on_truncate"] = self.on_truncate
                if st_ids is not None and accepts_kwarg(enc_item_fn, "state_ids"):
                    item_kwargs["state_ids"] = st_ids
                encoded_items.append(enc_item_fn(state, qd, **item_kwargs))

        score_noul_fn = getattr(backend, "score_noul_batch", None)
        score_choice_fn = getattr(backend, "score_choice_batch", None)

        if callable(score_noul_fn):
            raw_probs = score_noul_fn(encoded_items)
            probs = [float(p) for p in raw_probs]
        elif callable(score_choice_fn):
            choice_probs = score_choice_fn(encoded_items)
            probs = [
                float(row[1]) if len(row) >= 2 else (float(row[0]) if row else 0.5)
                for row in choice_probs
            ]
        else:
            raise TypeError(
                f"Injected {backend_label} {type(backend).__name__!r} must implement "
                "`score_noul_batch` or `score_choice_batch`"
            )

        return _sanitize_prob_list(probs, len(qdefs), backend_label)

    def _score_candidates_laya(
        self,
        query: str,
        candidates: Sequence[dict[str, Any]],
        *,
        qdefs: Sequence[dict[str, Any]] | None = None,
    ) -> list[float]:
        backend = self._get_backend()
        state: dict[str, str] = {"query": query}
        eff_qdefs = list(qdefs) if qdefs is not None else self._build_qdefs(candidates)
        return self._score_with_laya_style_backend(
            backend, state, eff_qdefs, backend_label="Laya backend"
        )

    def _score_candidates_escalation(
        self,
        query: str,
        qdefs: Sequence[dict[str, Any]],
    ) -> list[float]:
        esc_backend = self._get_escalation_backend()
        if esc_backend is None:
            raise RuntimeError("Escalation requested without an escalation backend")
        state: dict[str, str] = {"query": query}
        eff_qdefs = list(qdefs)

        score_multi_fn = getattr(esc_backend, "score_multi_states", None)
        if callable(score_multi_fn):
            kw: dict[str, Any] = {}
            if accepts_kwarg(score_multi_fn, "batch_docs"):
                kw["batch_docs"] = self.kev_batch_docs
            raw = score_multi_fn([(state, eff_qdefs)], **kw)
            if (
                not isinstance(raw, (Sequence, np.ndarray))
                or isinstance(raw, (str, bytes))
                or len(raw) != 1
                or len(raw[0]) != len(eff_qdefs)
            ):
                raise RuntimeError(
                    f"Escalation backend returned unexpected shape for {len(eff_qdefs)} candidates"
                )
            probs: list[float] = []
            for q_res in raw[0]:
                # Kev08bMlxBackend returns (probs_list, raw_logits) per question where
                # `noul` options are ordered [no (false), yes (true)] -> P(true) = probs[1].
                if (
                    isinstance(q_res, (tuple, list))
                    and len(q_res) >= 1
                    and isinstance(q_res[0], (Sequence, np.ndarray))
                    and not isinstance(q_res[0], (str, bytes))
                ):
                    p_entry = q_res[0]
                else:
                    p_entry = q_res
                if (
                    isinstance(p_entry, (int, float, np.integer, np.floating))
                    and not isinstance(p_entry, (bool, np.bool_))
                ):
                    probs.append(float(p_entry))
                elif isinstance(p_entry, (Sequence, np.ndarray)) and not isinstance(
                    p_entry, (str, bytes)
                ):
                    p_arr = np.asarray(p_entry, dtype=np.float64).reshape(-1)
                    if p_arr.size >= 2:
                        probs.append(float(p_arr[1]))
                    elif p_arr.size == 1:
                        probs.append(float(p_arr[0]))
                    else:
                        probs.append(0.5)
                else:
                    probs.append(0.5)
            return _sanitize_prob_list(probs, len(eff_qdefs), "Escalation backend")

        score_multi_noul_fn = getattr(esc_backend, "score_multi_states_noul", None)
        if callable(score_multi_noul_fn):
            kw = {}
            if accepts_kwarg(score_multi_noul_fn, "batch_docs"):
                kw["batch_docs"] = self.kev_batch_docs
            raw = score_multi_noul_fn([(state, eff_qdefs)], **kw)
            if not isinstance(raw, Sequence) or len(raw) != 1 or len(raw[0]) != len(eff_qdefs):
                raise RuntimeError(
                    f"Escalation backend returned unexpected shape for {len(eff_qdefs)} candidates"
                )
            probs = [
                float(item[0]) if isinstance(item, tuple) and len(item) >= 1 else float(item)
                for item in raw[0]
            ]
            return _sanitize_prob_list(probs, len(eff_qdefs), "Escalation backend")

        if callable(getattr(esc_backend, "encode_items_for_state", None)) or callable(
            getattr(esc_backend, "encode_item", None)
        ):
            return self._score_with_laya_style_backend(
                esc_backend, state, eff_qdefs, backend_label="Escalation backend"
            )

        score_noul_fn = getattr(esc_backend, "score_noul_batch", None)
        if callable(score_noul_fn):
            raw_probs = score_noul_fn([{"state": state, "qdef": qd} for qd in eff_qdefs])
            return _sanitize_prob_list(
                [float(p) for p in raw_probs], len(eff_qdefs), "Escalation backend"
            )

        raise TypeError(
            f"Injected escalation backend {type(esc_backend).__name__!r} must implement "
            "`score_multi_states`, `score_multi_states_noul`, or `score_noul_batch`"
        )

    def rerank(
        self,
        *,
        query: str,
        candidates: Sequence[Mapping[str, Any]],
        limit: int,
    ) -> list[dict[str, Any]]:
        """Return up to ``limit`` reranked concept dicts with Tier-0 exact matches strictly pinned."""
        if limit <= 0 or not candidates:
            return []

        q_clean = str(query or "").strip()
        ql = q_clean.lower()

        exact_cards: list[dict[str, Any]] = []
        non_exact_cards: list[dict[str, Any]] = []
        for item in candidates:
            card = _copy_candidate(item)
            if _is_exact_candidate(card, ql):
                if self.attach_confidence:
                    card["rerankConfidence"] = 1.0
                    card["rerankEscalated"] = False
                    card["rerankDecision"] = "exact"
                exact_cards.append(card)
            else:
                non_exact_cards.append(card)

        # Skip Laya inference entirely if pinned Tier-0 exact matches already satisfy `limit`.
        exact_fills_limit = (
            len({str(c.get("label") or "").strip().lower() for c in exact_cards}) >= limit
            if self.deduplicate_labels
            else len(exact_cards) >= limit
        )

        reranked_non_exact: list[dict[str, Any]]
        if not non_exact_cards or exact_fills_limit or not q_clean:
            if self.attach_confidence and not exact_fills_limit:
                for card in non_exact_cards:
                    card["rerankConfidence"] = 0.0
                    card["rerankEscalated"] = False
                    card["rerankDecision"] = "low_confidence"
            reranked_non_exact = non_exact_cards
        else:
            head = non_exact_cards[: self.max_rerank]
            tail = non_exact_cards[self.max_rerank :]
            qdefs = self._build_qdefs(head)
            try:
                raw_laya_probs = self._score_candidates_laya(q_clean, head, qdefs=qdefs)
                cal_probs = _apply_binary_calibration(raw_laya_probs, self.binary_profile)
            except Exception:
                if not self.fallback_on_error:
                    raise
                if self.attach_confidence:
                    for card in non_exact_cards:
                        card["rerankConfidence"] = 0.0
                        card["rerankEscalated"] = False
                        card["rerankDecision"] = "low_confidence"
                reranked_non_exact = non_exact_cards
            else:
                m = len(head)
                w_prior = self.prior_weight
                w_laya = 1.0 - w_prior
                priors = [1.0 - (float(pos) / float(max(1, m))) for pos in range(m)]
                primary_blended = [
                    w_laya * p_cal + w_prior * priors[pos] for pos, p_cal in enumerate(cal_probs)
                ]
                primary_order = sorted(
                    range(m),
                    key=lambda idx: (-primary_blended[idx], -cal_probs[idx], idx),
                )

                final_probs = list(cal_probs)
                escalated = [False] * m
                has_escalation = (
                    self._escalation_backend is not None or self._escalation_factory is not None
                )
                if has_escalation and primary_order:
                    top_pool = primary_order[: self.max_escalation_candidates]
                    band_lo, band_hi = self.uncertainty_band
                    should_escalate = any(
                        band_lo <= cal_probs[idx] <= band_hi for idx in top_pool
                    )
                    if not should_escalate and len(top_pool) >= 2:
                        i0, i1 = top_pool[0], top_pool[1]
                        if (
                            min(
                                abs(primary_blended[i0] - primary_blended[i1]),
                                abs(cal_probs[i0] - cal_probs[i1]),
                            )
                            <= self.escalation_margin
                        ):
                            should_escalate = True

                    if should_escalate:
                        esc_qdefs = [qdefs[idx] for idx in top_pool]
                        try:
                            raw_esc_probs = self._score_candidates_escalation(q_clean, esc_qdefs)
                            esc_probs = _apply_binary_calibration(
                                raw_esc_probs, self.escalation_binary_profile
                            )
                        except Exception:
                            if not self.fallback_on_error:
                                raise
                        else:
                            for idx, p_esc in zip(top_pool, esc_probs, strict=True):
                                final_probs[idx] = p_esc
                                escalated[idx] = True

                scored: list[tuple[float, float, int, dict[str, Any]]] = []
                for pos, (card, p_final, was_esc) in enumerate(
                    zip(head, final_probs, escalated, strict=True)
                ):
                    blended = w_laya * p_final + w_prior * priors[pos]
                    if self.attach_score:
                        card["layaScore"] = round(p_final, 6)
                    if self.attach_confidence:
                        card["rerankConfidence"] = round(p_final, 6)
                        card["rerankEscalated"] = bool(was_esc)
                        card["rerankDecision"] = self._classify_decision(p_final)
                    scored.append((blended, p_final, pos, card))
                scored.sort(key=lambda tup: (-tup[0], -tup[1], tup[2]))
                if self.attach_confidence:
                    for card in tail:
                        card["rerankConfidence"] = 0.0
                        card["rerankEscalated"] = False
                        card["rerankDecision"] = "low_confidence"
                reranked_non_exact = [tup[3] for tup in scored] + tail

        ordered = exact_cards + reranked_non_exact
        if not self.deduplicate_labels:
            return ordered[:limit]
        return _deduplicate_by_label(ordered, limit)

    def close(self) -> None:
        with self._lock:
            backend, owns_backend = self._backend, self._owns_backend
            esc, owns_esc = self._escalation_backend, self._owns_escalation
            self._backend = None
            self._owns_backend = False
            self._escalation_backend = None
            self._owns_escalation = False
        try:
            if owns_backend and backend is not None:
                close_fn = getattr(backend, "close", None)
                if callable(close_fn):
                    close_fn()
        finally:
            if owns_esc and esc is not None:
                close_fn = getattr(esc, "close", None)
                if callable(close_fn):
                    close_fn()

    def __enter__(self) -> LayaRerankFusion:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

__all__ = [
    "LayaRerankFusion",
    "build_rerank_noul_qdef",
    "format_candidate_concept_summary",
]
