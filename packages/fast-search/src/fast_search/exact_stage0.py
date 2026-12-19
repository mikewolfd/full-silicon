"""Stage-0 exact lookups around hybrid retrieval (`fs-3wbc`, `fs-tlqa`).

Pure Python + NumPy, no index format changes. Four independent pieces:

* :class:`ExactKeyIndex` maps normalized canonical IDs and scoped aliases to documents. Its hits are
  pinned above fused dense/BM25 results, so an exact docket or statute ID cannot be outranked by
  vector similarity. Only registered keys can pin, so out-of-domain strings never pin anything.
* :func:`lexical_ladder` runs exact-token AND, then ``*`` prefix AND, then soft OR with
  ``min_should_match = ceil(n / 2)``, then (only after zero hits) a typo fallback, and otherwise
  abstains. Identifier-shaped queries stop after the exact tiers.
* :func:`phrase_search` returns ordered phrase/proximity matches from an existing
  :class:`~fast_search.hybrid.BM25Index` without position postings: posting intersection supplies
  candidates in BM25 order and each candidate's text is verified lazily.
* :func:`apply_authority_prior` reorders an oversampled list by ``raw + weight * prior`` while keeping
  the raw scores for calibration and abstention.

The BM25 helpers read the index's CSR postings (``_term_to_id``, ``_term_offsets``,
``_posting_doc_ids``, ``_posting_scores``, ``_window_to_doc``) and never mutate them.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
import math
import re
import unicodedata
from typing import Any, Literal
import weakref

import numpy as np

from fast_search.context_map import TextSource, read_text

_SEP_RE = re.compile(r"[\W_]+", re.UNICODE)
_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_PAD_SCORE = np.float32(-1e30)
_PROX_REGEX_MAX_SLOP = 64

# ---------------------------------------------------------------------------
# Exact canonical-ID / alias pins
# ---------------------------------------------------------------------------


def normalize_exact_key(text: str) -> str:
    """NFKC + casefold, collapse each run of non-alphanumerics to ``-`` and trim (``RFC 9110`` -> ``rfc-9110``)."""
    folded = unicodedata.normalize("NFKC", str(text or "")).casefold()
    return _SEP_RE.sub("-", folded).strip("-")


def compact_exact_key(text: str) -> str:
    """Separator-free form of :func:`normalize_exact_key` (``42 U.S.C. 1983`` -> ``42usc1983``)."""
    return normalize_exact_key(text).replace("-", "")


ExactKind = Literal["canonical", "alias"]


@dataclass(frozen=True)
class ExactPin:
    """One exact key hit. ``match`` is ``normalized`` or ``compact``; ``ambiguous`` marks a compact key shared by several keys."""

    doc_idx: int
    key: str
    kind: ExactKind
    match: Literal["normalized", "compact"]
    ambiguous: bool = False


@dataclass(frozen=True)
class _KeyEntry:
    doc_idx: int
    key: str
    kind: ExactKind
    scope: str | None


class ExactKeyIndex:
    """Deterministic exact-key table for Stage-0 pinning.

    Keys are matched against every run of 1..``max_query_tokens`` whitespace-separated query tokens,
    first in :func:`normalize_exact_key` form and then, for runs with no normalized hit, in
    :func:`compact_exact_key` form. Canonical keys always match. Aliases with a ``scope`` match only
    when the query supplies the same scope; aliases without a scope match everywhere.
    """

    def __init__(self, num_docs: int, *, max_query_tokens: int = 8) -> None:
        if isinstance(num_docs, bool) or not isinstance(num_docs, (int, np.integer)) or int(num_docs) < 0:
            raise ValueError(f"num_docs must be a non-negative integer, got {num_docs!r}")
        if int(max_query_tokens) < 1:
            raise ValueError(f"max_query_tokens must be >= 1, got {max_query_tokens!r}")
        self.num_docs = int(num_docs)
        self.max_query_tokens = int(max_query_tokens)
        self._by_norm: dict[str, list[_KeyEntry]] = {}
        self._norms_by_compact: dict[str, set[str]] = {}
        self._compact_p1: set[str] = set()
        self._compact_p2: set[str] = set()
        self._compact_p3: set[str] = set()
        self._max_compact_len: int = 0
        self._num_keys = 0

    def __len__(self) -> int:
        return self._num_keys

    def add(
        self,
        doc_idx: int,
        key: str,
        *,
        alias: bool = False,
        scope: str | None = None,
    ) -> None:
        """Register ``key`` for ``doc_idx``. Keys need at least two alphanumeric characters."""
        if isinstance(doc_idx, bool) or not isinstance(doc_idx, (int, np.integer)):
            raise TypeError(f"doc_idx must be an integer, got {type(doc_idx).__name__}")
        di = int(doc_idx)
        if di < 0 or di >= self.num_docs:
            raise IndexError(f"doc_idx {doc_idx} out of range for {self.num_docs} documents")
        if scope is not None and not alias:
            raise ValueError("scope applies to aliases only; canonical keys always match")
        norm = normalize_exact_key(key)
        compact = norm.replace("-", "")
        if len(compact) < 2:
            raise ValueError(f"exact key {key!r} needs at least two alphanumeric characters")
        entry = _KeyEntry(di, str(key), "alias" if alias else "canonical", scope)
        bucket = self._by_norm.setdefault(norm, [])
        if entry not in bucket:
            bucket.append(entry)
            self._num_keys += 1
        self._norms_by_compact.setdefault(compact, set()).add(norm)
        self._compact_p1.add(compact[0])
        self._compact_p2.add(compact[:2])
        if len(compact) >= 3:
            self._compact_p3.add(compact[:3])
        if len(compact) > self._max_compact_len:
            self._max_compact_len = len(compact)

    @classmethod
    def from_doc_keys(
        cls,
        doc_keys: Sequence[str | Iterable[str] | None],
        *,
        aliases: Iterable[tuple[int, str, str | None]] = (),
        max_query_tokens: int = 8,
    ) -> ExactKeyIndex:
        """Build from per-document canonical keys plus ``(doc_idx, alias, scope)`` triples."""
        index = cls(len(doc_keys), max_query_tokens=max_query_tokens)
        for di, keys in enumerate(doc_keys):
            if keys is None:
                continue
            for key in [keys] if isinstance(keys, str) else keys:
                index.add(di, key)
        for di, alias_key, scope in aliases:
            index.add(di, alias_key, alias=True, scope=scope)
        return index

    def _entries_visible(self, entries: Iterable[_KeyEntry], scope: str | None) -> list[_KeyEntry]:
        return [e for e in entries if e.kind == "canonical" or e.scope is None or e.scope == scope]

    def lookup(
        self,
        query: str,
        *,
        scope: str | None = None,
        allow_mask: np.ndarray | None = None,
    ) -> list[ExactPin]:
        """Return pins for ``query``: canonical before alias, longer key span first, then normalized, then position.

        Maximal munch: a key whose query token span lies strictly inside a longer matched key of the same
        or higher kind is part of that identifier and is not pinned ("42 U.S.C." inside
        "42 U.S.C. § 1983"). Containment is decided before ``allow_mask``, so filtering out the full
        identifier never promotes its prefix to an exact pin.
        """
        tokens = str(query or "").split()
        if not tokens or not self._by_norm:
            return []
        n_tok = len(tokens)
        tok_norms: list[str] = []
        tok_comps: list[str] = []
        for tok in tokens:
            if tok.isascii() and tok.isalnum():
                low = tok.lower()
                tok_norms.append(low)
                tok_comps.append(low)
            else:
                nt = normalize_exact_key(tok)
                tok_norms.append(nt)
                tok_comps.append(nt.replace("-", ""))
        p1 = self._compact_p1
        p2 = self._compact_p2
        p3 = self._compact_p3
        max_clen = self._max_compact_len
        by_norm = self._by_norm
        by_compact = self._norms_by_compact
        max_q = self.max_query_tokens
        matches: list[tuple[int, int, int, _KeyEntry, str, bool]] = []
        for start in range(n_tok):
            norm = tok_norms[start]
            if not norm:
                continue
            stop_lim = min(n_tok, start + max_q)
            fc = tok_comps[start]
            fl = len(fc)
            if fl == 1:
                if fc not in p1:
                    continue
            elif fl == 2:
                if fc not in p2:
                    continue
            elif fc[:3] not in p3:
                continue
            comp = fc
            n_key_toks = 1
            for stop in range(start + 1, stop_lim + 1):
                if stop > start + 1:
                    nt = tok_norms[stop - 1]
                    if not nt:
                        continue
                    norm = f"{norm}-{nt}"
                    comp = f"{comp}{tok_comps[stop - 1]}"
                    n_key_toks += 1
                clen = len(comp)
                if clen > max_clen:
                    break
                if clen < 2:
                    continue
                raw_entries = by_norm.get(norm)
                if raw_entries:
                    entries = self._entries_visible(raw_entries, scope)
                    if entries:
                        matches.extend((start, stop, n_key_toks, e, "normalized", False) for e in entries)
                        continue
                norms = by_compact.get(comp)
                if norms:
                    entries = [e for n in sorted(norms) for e in self._entries_visible(by_norm[n], scope)]
                    if entries:
                        ambiguous = len({e.doc_idx for e in entries}) > 1
                        matches.extend((start, stop, n_key_toks, e, "compact", ambiguous) for e in entries)
        if not matches:
            return []
        kind_rank = {"canonical": 0, "alias": 1}
        found: dict[int, tuple[tuple[int, int, int, int], ExactPin]] = {}
        for start, stop, n_key_toks, entry, how, ambiguous in matches:
            if any(
                o_start <= start
                and stop <= o_stop
                and o_stop - o_start > stop - start
                and kind_rank[o_entry.kind] <= kind_rank[entry.kind]
                for o_start, o_stop, _o_ntoks, o_entry, _how, _amb in matches
            ):
                continue
            if allow_mask is not None and not bool(allow_mask[entry.doc_idx]):
                continue
            rank = (kind_rank[entry.kind], -n_key_toks, 0 if how == "normalized" else 1, start)
            prev = found.get(entry.doc_idx)
            if prev is None or rank < prev[0]:
                found[entry.doc_idx] = (
                    rank,
                    ExactPin(entry.doc_idx, entry.key, entry.kind, how, ambiguous),  # type: ignore[arg-type]
                )
        ordered = sorted(found.items(), key=lambda item: (item[1][0], item[0]))
        return [pin for _doc, (_rank, pin) in ordered]


def pin_ranked_row(
    indices: np.ndarray,
    scores: np.ndarray,
    pin_docs: Sequence[int],
    k: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Place ``pin_docs`` ahead of a ranked row and drop their later copies.

    ``indices`` uses ``-1`` padding. Every pinned row reports the same score, the maximum valid score in
    the input row (``0.0`` when the row is empty), so the output stays non-increasing. Returns
    ``(indices[k], scores[k], pinned_mask[k])``.
    """
    idx = np.asarray(indices, dtype=np.int64).ravel()
    sc = np.asarray(scores, dtype=np.float32).ravel()
    valid = idx >= 0
    out_idx = np.full((k,), -1, dtype=np.int32)
    out_sc = np.full((k,), _PAD_SCORE, dtype=np.float32)
    out_pin = np.zeros((k,), dtype=np.bool_)
    if not pin_docs:
        valid_idx = idx[valid]
        valid_sc = sc[valid]
        take = min(int(k), int(valid_idx.size))
        if take > 0:
            out_idx[:take] = valid_idx[:take]
            out_sc[:take] = valid_sc[:take]
        return out_idx, out_sc, out_pin
    pin_list = list(dict.fromkeys(int(d) for d in pin_docs))
    pin_score = np.float32(sc[valid].max()) if bool(valid.any()) else np.float32(0.0)
    pinned = set(pin_list)
    rest = [(int(d), s) for d, s in zip(idx[valid], sc[valid], strict=True) if int(d) not in pinned]
    merged = [(d, pin_score, True) for d in pin_list] + [(d, s, False) for d, s in rest]
    for pos, (d, s, is_pin) in enumerate(merged[:k]):
        out_idx[pos] = d
        out_sc[pos] = s
        out_pin[pos] = is_pin
    return out_idx, out_sc, out_pin


# ---------------------------------------------------------------------------
# Authority / uniqueness prior (Stage-1)
# ---------------------------------------------------------------------------


def prior_oversample_k(k: int, num_docs: int) -> int:
    """Candidate depth for prior reranking: ``max(4k, 512)`` capped at the corpus size (never below ``k``)."""
    return max(int(k), min(int(num_docs), max(4 * int(k), 512)))


def apply_authority_prior(
    indices: np.ndarray,
    scores: np.ndarray,
    prior: np.ndarray,
    *,
    weight: float = 1.0,
    k: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reorder ``[Q, K]`` (or ``[K]``) results by ``score + weight * prior[doc]``.

    Returns ``(indices, adjusted_scores, raw_scores)`` cut to ``k``. ``raw_scores`` are the input values
    moved with their documents, never rescaled. Ties keep the input order; ``-1`` padding stays last.
    """
    w = float(weight)
    if not math.isfinite(w):
        raise ValueError(f"weight must be finite, got {weight!r}")
    pri = np.asarray(prior, dtype=np.float64).ravel()
    if not np.all(np.isfinite(pri)):
        raise ValueError("authority prior must be finite")
    idx = np.asarray(indices)
    raw = np.asarray(scores, dtype=np.float32)
    single = idx.ndim == 1
    idx2 = np.atleast_2d(idx).astype(np.int64, copy=False)
    raw2 = np.atleast_2d(raw)
    if idx2.shape != raw2.shape:
        raise ValueError(f"indices {idx2.shape} and scores {raw2.shape} must match")
    q_n, width = idx2.shape
    eff_k = width if k is None else int(k)
    out_idx = np.full((q_n, eff_k), -1, dtype=np.int32)
    out_adj = np.full((q_n, eff_k), _PAD_SCORE, dtype=np.float32)
    out_raw = np.full((q_n, eff_k), _PAD_SCORE, dtype=np.float32)
    for qi in range(q_n):
        valid = np.flatnonzero(idx2[qi] >= 0)
        if valid.size == 0:
            continue
        docs = idx2[qi, valid]
        if int(docs.max()) >= pri.size:
            raise IndexError(f"prior has {pri.size} entries but result references doc {int(docs.max())}")
        adj = raw2[qi, valid].astype(np.float64) + w * pri[docs]
        order = np.lexsort((np.arange(valid.size), -adj))[:eff_k]
        take = order.size
        out_idx[qi, :take] = docs[order]
        out_adj[qi, :take] = adj[order].astype(np.float32)
        out_raw[qi, :take] = raw2[qi, valid][order]
    if single:
        return out_idx[0], out_adj[0], out_raw[0]
    return out_idx, out_adj, out_raw


# ---------------------------------------------------------------------------
# Shared BM25 posting helpers
# ---------------------------------------------------------------------------


def _term_postings(bm25: Any, tid: int) -> tuple[np.ndarray, np.ndarray]:
    s0 = int(bm25._term_offsets[tid])
    s1 = int(bm25._term_offsets[tid + 1])
    return bm25._posting_doc_ids[s0:s1], bm25._posting_scores[s0:s1]


def _window_doc(bm25: Any, windows: np.ndarray) -> np.ndarray:
    w2d = getattr(bm25, "_window_to_doc", None)
    return windows if w2d is None else w2d[windows]


def _best_docs(
    bm25: Any,
    windows: np.ndarray,
    scores: np.ndarray,
    k: int,
    allow_mask: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Collapse window hits to documents (max score), filter, and take top-``k`` (score desc, doc asc)."""
    out_idx = np.full((k,), -1, dtype=np.int32)
    out_sc = np.full((k,), _PAD_SCORE, dtype=np.float32)
    if windows.size == 0:
        return out_idx, out_sc
    docs = _window_doc(bm25, windows).astype(np.int64, copy=False)
    if allow_mask is not None:
        keep = allow_mask[docs]
        docs, scores = docs[keep], scores[keep]
        if docs.size == 0:
            return out_idx, out_sc
    order = np.lexsort((-scores, docs))
    docs, scores = docs[order], scores[order]
    first = np.ones(docs.size, dtype=np.bool_)
    first[1:] = docs[1:] != docs[:-1]
    docs, scores = docs[first], scores[first]
    top = np.lexsort((docs, -scores))[:k]
    out_idx[: top.size] = docs[top]
    out_sc[: top.size] = scores[top]
    return out_idx, out_sc


def _validate_allow_mask(allow_mask: np.ndarray | None, num_docs: int) -> np.ndarray | None:
    if allow_mask is None:
        return None
    mask = np.asarray(allow_mask, dtype=np.bool_).ravel()
    if mask.size != num_docs:
        raise ValueError(f"allow_mask has {mask.size} entries, expected {num_docs}")
    return mask


# ---------------------------------------------------------------------------
# Lexical query ladder
# ---------------------------------------------------------------------------

LadderTier = Literal["and", "prefix", "soft_or", "typo_and", "typo_soft_or", "abstain"]


@dataclass(frozen=True)
class LadderResult:
    indices: np.ndarray
    scores: np.ndarray
    tier: LadderTier
    corrections: dict[str, str] = field(default_factory=dict)


@dataclass
class _VocabAux:
    sorted_terms: list[str]
    sorted_tids: np.ndarray
    bigram_index: dict[str, np.ndarray] | None = None
    bigram_counts: np.ndarray | None = None
    df: np.ndarray | None = None
    terms_by_tid: list[str] | None = None


_VOCAB_AUX: weakref.WeakKeyDictionary[Any, _VocabAux] = weakref.WeakKeyDictionary()


def _vocab_aux(bm25: Any) -> _VocabAux:
    aux = _VOCAB_AUX.get(bm25)
    if aux is None:
        terms = sorted(bm25._term_to_id)
        aux = _VocabAux(terms, np.asarray([bm25._term_to_id[t] for t in terms], dtype=np.int64))
        _VOCAB_AUX[bm25] = aux
    return aux


def _bigrams(term: str) -> set[str]:
    return {term[i : i + 2] for i in range(len(term) - 1)}


def _ensure_bigram_index(bm25: Any, aux: _VocabAux) -> None:
    if aux.bigram_index is not None:
        return
    lists: dict[str, list[int]] = {}
    counts = np.zeros((bm25.vocab_size,), dtype=np.int32)
    for term, tid in bm25._term_to_id.items():
        grams = _bigrams(term)
        counts[tid] = len(grams)
        for g in grams:
            lists.setdefault(g, []).append(tid)
    aux.bigram_index = {g: np.asarray(v, dtype=np.int64) for g, v in lists.items()}
    aux.bigram_counts = counts
    aux.df = np.diff(np.asarray(bm25._term_offsets, dtype=np.int64))
    by_tid = [""] * bm25.vocab_size
    for term, tid in bm25._term_to_id.items():
        by_tid[tid] = term
    aux.terms_by_tid = by_tid


def _levenshtein_within(a: str, b: str, limit: int) -> int | None:
    if abs(len(a) - len(b)) > limit:
        return None
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        if min(cur) > limit:
            return None
        prev = cur
    return prev[-1] if prev[-1] <= limit else None


def _typo_correction(
    bm25: Any, term: str, *, max_edit: int, min_dice: float, min_chars: int, min_df: int
) -> str | None:
    # Length-scaled edit budget (Lucene AUTO): short terms are too easy to "correct" into noise.
    limit = min(int(max_edit), 0 if len(term) <= 2 else 1 if len(term) <= 5 else 2)
    if len(term) < min_chars or limit <= 0:
        return None
    aux = _vocab_aux(bm25)
    _ensure_bigram_index(bm25, aux)
    assert aux.bigram_index is not None and aux.bigram_counts is not None
    assert aux.df is not None and aux.terms_by_tid is not None
    grams = _bigrams(term)
    parts = [aux.bigram_index[g] for g in grams if g in aux.bigram_index]
    if not parts:
        return None
    shared = np.bincount(np.concatenate(parts), minlength=bm25.vocab_size)
    dice = 2.0 * shared / np.maximum(1, aux.bigram_counts + len(grams))
    best: tuple[int, float, int, str] | None = None
    for tid in np.flatnonzero(dice >= min_dice):
        cand = aux.terms_by_tid[int(tid)]
        # Short targets are acronyms/tickers ("jcpg" -> "jcp"); rewriting into them invents evidence.
        if cand == term or len(cand) < min_chars or int(aux.df[tid]) < min_df:
            continue
        dist = _levenshtein_within(term, cand, limit)
        if dist is None:
            continue
        key = (dist, -float(dice[tid]), -int(aux.df[tid]), cand)
        if best is None or key < best:
            best = key
    return None if best is None else best[3]


def _group_postings(bm25: Any, tids: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """Union of postings for one query group, max score per window."""
    if not tids:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
    if len(tids) == 1:
        return _term_postings(bm25, tids[0])
    wins = np.concatenate([_term_postings(bm25, t)[0] for t in tids])
    scs = np.concatenate([_term_postings(bm25, t)[1] for t in tids])
    order = np.lexsort((-scs, wins))
    wins, scs = wins[order], scs[order]
    first = np.ones(wins.size, dtype=np.bool_)
    first[1:] = wins[1:] != wins[:-1]
    return wins[first], scs[first]


def _match_groups(
    bm25: Any,
    groups: Sequence[tuple[Sequence[int], float]],
    min_match: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Windows matching at least ``min_match`` groups; score = sum of ``weight * max group posting``."""
    wins_parts: list[np.ndarray] = []
    sc_parts: list[np.ndarray] = []
    for tids, weight in groups:
        w, s = _group_postings(bm25, tids)
        if w.size:
            wins_parts.append(w)
            sc_parts.append(s.astype(np.float32) * np.float32(weight))
    if not wins_parts:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
    wins = np.concatenate(wins_parts)
    uniq, inv, counts = np.unique(wins, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=np.concatenate(sc_parts), minlength=uniq.size).astype(np.float32)
    keep = counts >= int(min_match)
    return uniq[keep], sums[keep]


_ID_STRIP = "()[]{}.,;:?!\"'"
_MULTIPART_ID_RE = re.compile(r"^[^\W_]+(?:[-_./:§]+[^\W_]+)+$")
_SPACED_ID_PART_RE = re.compile(r"^(?:\d+|[A-Z][A-Z.&]{0,7}|§+)$")


def identifier_spans(query: str) -> tuple[bool, str]:
    """Find identifier-shaped parts of ``query``; return ``(whole_query_is_identifier, identifier_text)``.

    A token is an identifier when it holds both a digit and a letter and either passes the SAFE-QE
    single-token rule (``RFC-9110``, ``401(k)``) or joins two or more alphanumeric parts with
    ``- _ . / : §`` (``EPA-HQ-OAR-2021-0317``); bare numbers ("top 10") are not. Two or more consecutive
    tokens that are each digits, upper-case acronyms or ``§`` form one spaced identifier when they hold
    both a digit and a letter (``EPA HQ OAR 2021 0317``, ``42 U.S.C. § 1983``).
    """
    from fast_search.sparse_v2 import is_exact_identifier_query

    raw_tokens = str(query or "").split()
    toks = [t.strip(_ID_STRIP) or t for t in raw_tokens]
    covered = [False] * len(toks)
    for i, tok in enumerate(toks):
        if (
            any(ch.isdigit() for ch in tok)
            and any(ch.isalpha() for ch in tok)
            and (is_exact_identifier_query(raw_tokens[i]) or _MULTIPART_ID_RE.match(tok))
        ):
            covered[i] = True
    i = 0
    while i < len(toks):
        j = i
        while j < len(toks) and _SPACED_ID_PART_RE.match(toks[j]):
            j += 1
        run = toks[i:j]
        if j - i >= 2 and any(t.isdigit() for t in run) and any(any(c.isalpha() for c in t) for t in run):
            for p in range(i, j):
                covered[p] = True
        i = max(j, i + 1)
    whole = bool(toks) and all(covered)
    return whole, " ".join(raw_tokens[p] for p in range(len(toks)) if covered[p])


def _prefix_tids(bm25: Any, prefix: str, max_terms: int) -> list[int]:
    aux = _vocab_aux(bm25)
    out: list[int] = []
    for pos in range(bisect_left(aux.sorted_terms, prefix), len(aux.sorted_terms)):
        term = aux.sorted_terms[pos]
        if not term.startswith(prefix):
            break
        out.append(int(aux.sorted_tids[pos]))
        if len(out) >= max_terms:
            break
    return out


def lexical_ladder(
    bm25: Any,
    query: str,
    k: int = 10,
    *,
    allow_mask: np.ndarray | None = None,
    min_prefix_chars: int = 3,
    max_prefix_terms: int = 64,
    max_edit: int = 2,
    min_dice: float = 0.55,
    typo: bool = False,
    min_typo_chars: int = 4,
    min_typo_df: int = 5,
) -> LadderResult:
    """Run the Stage-0 lexical ladder over ``bm25`` postings and return the first tier with hits.

    Tiers: ``and`` (every distinct query term, ``*`` stripped) -> ``prefix`` (terms written ``foo*``
    expand to at most ``max_prefix_terms`` vocabulary terms) -> ``soft_or`` (at least ``ceil(n/2)`` of the
    ``n`` distinct terms) -> ``typo_and`` / ``typo_soft_or`` (opt-in with ``typo=True``, only when every
    earlier tier is empty; each unknown term of at least ``min_typo_chars`` characters is replaced by its
    closest vocabulary term of at least that length and document frequency >= ``min_typo_df``, within
    ``min(max_edit, 1 if len <= 5 else 2)`` edits and character-bigram Dice >= ``min_dice``) ->
    ``abstain``. Identifier-shaped queries (``RFC-9110``, ``401(k)``) stop after the exact tiers.
    Scores are the BM25 contributions of the matched terms, so they match :meth:`BM25Index.score_all`
    on the ``and`` tier.

    The typo tier is off by default because it cannot keep out-of-domain abstention at zero false
    positives: on 50K FiQA documents, pronounceable nonsense one edit from a real word ("daxi" ->
    "taxi") was rewritten 6.3% of the time at ``min_typo_df=5`` (12.2% with no floor), while real typos
    were fixed correctly 66% of the time and to the wrong word 17% of the time.
    """
    eff_k = int(k)
    if eff_k <= 0:
        raise ValueError(f"k must be positive, got {k!r}")
    mask = _validate_allow_mask(allow_mask, bm25.num_docs)
    empty = LadderResult(
        np.full((eff_k,), -1, dtype=np.int32), np.full((eff_k,), _PAD_SCORE, dtype=np.float32), "abstain"
    )
    raw = str(query or "")
    terms = bm25.tokenize(raw)
    if not terms or bm25.vocab_size == 0:
        return empty
    from fast_search.sparse_v2 import is_exact_identifier_query

    whole_id, id_text = identifier_spans(raw)
    identifier = whole_id or is_exact_identifier_query(raw)
    prefix_terms: set[str] = set()
    for raw_tok in raw.split():
        if raw_tok.endswith("*"):
            toks = bm25.tokenize(raw_tok.rstrip("*"))
            if toks and len(toks[-1]) >= int(min_prefix_chars):
                prefix_terms.add(toks[-1])
    q_tf = Counter(terms)
    distinct = list(q_tf)
    vocab = bm25._term_to_id
    n = len(distinct)

    # Identifier terms embedded in a longer query are mandatory below the exact tiers, and an unknown one
    # abstains: "comments on EPA-HQ-OAR-2021-9999" must never return docket ...-0317 through soft OR.
    required = list(dict.fromkeys(bm25.tokenize(id_text))) if id_text else []
    required_tids = [vocab[t] for t in required if t in vocab]

    def run(
        groups: list[tuple[list[int], float]], need: int, *, mandatory: bool = False
    ) -> tuple[np.ndarray, np.ndarray]:
        wins, scs = _match_groups(bm25, groups, need)
        if mandatory:
            for tid in required_tids:
                keep = np.isin(wins, _term_postings(bm25, tid)[0], assume_unique=True)
                wins, scs = wins[keep], scs[keep]
        return _best_docs(bm25, wins, scs, eff_k, mask)

    exact_groups = [([vocab[t]] if t in vocab else [], float(q_tf[t])) for t in distinct]
    if all(g for g, _ in exact_groups):
        idx, sc = run(exact_groups, n)
        if idx[0] >= 0:
            return LadderResult(idx, sc, "and")
    prefix_groups = exact_groups
    if prefix_terms:
        prefix_groups = [
            (
                sorted(set(g) | set(_prefix_tids(bm25, t, int(max_prefix_terms))))
                if t in prefix_terms
                else g,
                w,
            )
            for t, (g, w) in zip(distinct, exact_groups, strict=True)
        ]
        if all(g for g, _ in prefix_groups):
            idx, sc = run(prefix_groups, n)
            if idx[0] >= 0:
                return LadderResult(idx, sc, "prefix")
    if identifier or len(required_tids) < len(required):
        return empty
    need = max(1, math.ceil(n / 2))
    if n > 1:
        idx, sc = run(prefix_groups, need, mandatory=True)
        if idx[0] >= 0:
            return LadderResult(idx, sc, "soft_or")
    if not typo:
        return empty
    corrections: dict[str, str] = {}
    typo_groups = []
    for t, (g, w) in zip(distinct, prefix_groups, strict=True):
        if not g and t not in required:
            fixed = _typo_correction(
                bm25,
                t,
                max_edit=int(max_edit),
                min_dice=float(min_dice),
                min_chars=int(min_typo_chars),
                min_df=int(min_typo_df),
            )
            if fixed is not None:
                corrections[t] = fixed
                g = [vocab[fixed]]
        typo_groups.append((g, w))
    if not corrections:
        return empty
    if all(g for g, _ in typo_groups):
        idx, sc = run(typo_groups, n)
        if idx[0] >= 0:
            return LadderResult(idx, sc, "typo_and", corrections)
    if n > 1:
        idx, sc = run(typo_groups, need, mandatory=True)
        if idx[0] >= 0:
            return LadderResult(idx, sc, "typo_soft_or", corrections)
    return LadderResult(empty.indices, empty.scores, "abstain", corrections)


# ---------------------------------------------------------------------------
# Position-free phrase / proximity search
# ---------------------------------------------------------------------------

_TOKEN_CHARS = r"[^\W_]"


def ordered_phrase_match(tokens: Sequence[str], phrase: Sequence[str], slop: int = 0) -> bool:
    """True when ``phrase`` occurs in ``tokens`` in order with at most ``slop`` extra tokens in total."""
    n = len(phrase)
    if n == 0 or len(tokens) < n:
        return False
    first = phrase[0]
    if slop <= 0:
        target = list(phrase)
        for i, tok in enumerate(tokens):
            if tok == first and list(tokens[i : i + n]) == target:
                return True
        return False
    positions: dict[str, list[int]] = {}
    wanted = set(phrase)
    for i, tok in enumerate(tokens):
        if tok in wanted:
            positions.setdefault(tok, []).append(i)
    if any(t not in positions for t in wanted):
        return False
    for start in positions[first]:
        end = start
        for tok in phrase[1:]:
            lst = positions[tok]
            j = bisect_right(lst, end)
            if j == len(lst):
                # Greedy ends only grow with the start, so no later start can finish either.
                return False
            end = lst[j]
        if end - start + 1 - n <= slop:
            return True
    return False


def _phrase_regex(phrase: Sequence[str], slop: int = 0) -> re.Pattern[str]:
    # Literal-first on purpose: a leading lookbehind disables sre's literal-prefix scan, which cost
    # 9.5x per candidate on FiQA (15.9 -> 1.7 us). The left boundary is checked in _regex_match.
    if slop <= 0 or len(phrase) <= 1:
        body = r"[\W_]++".join(re.escape(t) for t in phrase)
        return re.compile(rf"{body}(?!{_TOKEN_CHARS})", re.UNICODE)
    # Atomic non-greedy per-gap matcher with possessive separator/token classes keeps the literal
    # prefix for sre's C scan, is exact for 2-word phrases, and is a zero-FN O(n * slop) coarse
    # prefilter for >=3-word phrases (greedy earliest-next-token dominance guarantees per-gap <= slop).
    parts = [re.escape(phrase[0])]
    for tok in phrase[1:]:
        parts.append(
            rf"(?>(?:[\W_]++{_TOKEN_CHARS}++){{0,{int(slop)}}}?[\W_]++{re.escape(tok)}(?!{_TOKEN_CHARS}))"
        )
    return re.compile("".join(parts), re.UNICODE)


def _score_doc_keys(cand: np.ndarray, score: np.ndarray) -> np.ndarray:
    """Strict total-order ``uint64`` key matching ``np.lexsort((cand, -score))`` without tie ambiguity."""
    bits = np.where(score == np.float32(0.0), np.float32(0.0), score).view(np.uint32)
    ord_desc = np.where((bits & np.uint32(0x80000000)) != 0, bits, (~bits) ^ np.uint32(0x80000000))
    ord_desc = np.where(np.isnan(score), np.uint32(0xFFFFFFFF), ord_desc)
    return (ord_desc.astype(np.uint64) << np.uint64(32)) | cand.astype(np.uint32).astype(np.uint64)


def _iter_cand_waves(
    cand: np.ndarray,
    score: np.ndarray,
    eff_k: int,
    *,
    uniform_scores: bool = False,
) -> Iterable[np.ndarray]:
    """Yield index slices into ``cand`` in exact ``np.lexsort((cand, -score))`` order.

    Small candidate sets sort in one pass; large sets partition geometrically (64 -> 256 -> 1024 -> ...)
    with tie-free ``uint64`` composite keys so top-``k`` scans finish without sorting all candidates.
    """
    n = int(cand.size)
    if n == 0:
        return
    if uniform_scores:
        yield np.arange(n, dtype=np.intp)
        return
    wave = max(64, int(eff_k) * 4)
    if n <= max(256, wave * 2):
        yield np.lexsort((cand, -score))
        return
    rem_keys = _score_doc_keys(cand, score)
    rem_idx = np.arange(n, dtype=np.intp)
    while True:
        if rem_keys.size <= wave or wave >= rem_keys.size // 2:
            yield rem_idx[np.argsort(rem_keys)]
            return
        part = np.argpartition(rem_keys, wave - 1)
        head = part[:wave]
        tail = part[wave:]
        yield rem_idx[head[np.argsort(rem_keys[head])]]
        rem_idx = rem_idx[tail]
        rem_keys = rem_keys[tail]
        wave *= 4


def _regex_match(pattern: re.Pattern[str], text: str) -> bool:
    r"""Phrase hit starting at a token boundary; ``[^\W_]`` is exactly ``str.isalnum`` in CPython's sre.

    A hit rejected for its left boundary restarts at ``start + 1`` so an overlapping valid hit is kept.
    """
    pos = 0
    while (m := pattern.search(text, pos)) is not None:
        start = m.start()
        if start == 0 or not text[start - 1].isalnum():
            return True
        pos = start + 1
    return False


@dataclass(frozen=True)
class PhraseStats:
    """Per-query work: candidate windows, texts verified, characters read, and whether a cap cut the scan."""

    candidates: np.ndarray
    verified: np.ndarray
    chars_read: np.ndarray
    truncated: np.ndarray
    extra_posting_bytes: int = 0


def phrase_search(
    bm25: Any,
    phrases: str | Sequence[str],
    k: int = 10,
    *,
    texts: TextSource,
    slop: int = 0,
    allow_mask: np.ndarray | None = None,
    max_verify: int | None = None,
) -> tuple[np.ndarray, np.ndarray, PhraseStats]:
    """Exact ordered phrase (``slop=0``) or proximity search over ``bm25`` with lazy text verification.

    ``texts[i]`` must return the text of BM25 unit ``i`` (the sequence passed to ``BM25Index``).
    Candidates are the units holding every indexed phrase term; they are verified in descending BM25
    order of the phrase terms, so the first ``k`` verified documents are the exact top-``k``. Phrase
    tokens use the index tokenizer without its stopword and length filters, so stopwords still have to
    appear in order. Matches never cross unit boundaries. With ``doc_offsets`` a document scores its
    best verified window. ``max_verify`` caps verification per query; capped queries report
    ``truncated=True`` and may miss matches. Returns ``(indices [Q, k], scores [Q, k], stats)``.
    """
    eff_k = int(k)
    if eff_k <= 0:
        raise ValueError(f"k must be positive, got {k!r}")
    eff_slop = int(slop)
    if eff_slop < 0:
        raise ValueError(f"slop must be >= 0, got {slop!r}")
    if max_verify is not None and int(max_verify) <= 0:
        raise ValueError(f"max_verify must be positive, got {max_verify!r}")
    mask = _validate_allow_mask(allow_mask, bm25.num_docs)
    if isinstance(texts, Sequence) and len(texts) != bm25.num_windows:
        raise ValueError(f"texts has {len(texts)} entries, expected {bm25.num_windows} BM25 units")
    q_list = [phrases] if isinstance(phrases, str) else list(phrases)
    q_n = len(q_list)
    out_idx = np.full((q_n, eff_k), -1, dtype=np.int32)
    out_sc = np.full((q_n, eff_k), _PAD_SCORE, dtype=np.float32)
    n_cand = np.zeros((q_n,), dtype=np.int64)
    n_ver = np.zeros((q_n,), dtype=np.int64)
    n_chars = np.zeros((q_n,), dtype=np.int64)
    cut = np.zeros((q_n,), dtype=np.bool_)
    fast_regex = getattr(bm25, "_custom_tokenizer", None) is None and not getattr(
        bm25, "dehyphenate_linebreaks", False
    )
    w2d = getattr(bm25, "_window_to_doc", None)
    vocab = bm25._term_to_id

    for qi, phrase in enumerate(q_list):
        ph_tokens = bm25.tokenize_unfiltered(phrase)
        if not ph_tokens or bm25.num_windows == 0:
            continue
        q_tf = Counter(bm25.tokenize(phrase))
        tids = [vocab.get(t) for t in q_tf]
        if any(t is None for t in tids):
            continue
        if tids:
            post = sorted((_term_postings(bm25, t) for t in tids), key=lambda p: p[0].size)
            cand = post[0][0]
            for wins, _ in post[1:]:
                cand = np.intersect1d(cand, wins, assume_unique=True)
                if cand.size == 0:
                    break
            score = np.zeros(cand.size, dtype=np.float32)
            for term, tid in zip(q_tf, tids, strict=True):
                wins, vals = _term_postings(bm25, tid)
                score += np.float32(q_tf[term]) * vals[np.searchsorted(wins, cand)]
        else:
            cand = np.arange(bm25.num_windows, dtype=np.int32)
            score = np.zeros(cand.size, dtype=np.float32)
        if mask is not None and cand.size:
            keep = mask[_window_doc(bm25, cand)]
            cand, score = cand[keep], score[keep]
        n_cand[qi] = cand.size
        if cand.size == 0:
            continue
        use_regex = fast_regex and (
            eff_slop == 0 or len(ph_tokens) <= 1 or eff_slop <= _PROX_REGEX_MAX_SLOP
        )
        regex = _phrase_regex(ph_tokens, eff_slop) if use_regex else None
        need_exact_slop = use_regex and eff_slop > 0 and len(ph_tokens) > 2
        lower = bool(getattr(bm25, "lowercase", True))
        seen: set[int] = set()
        found = 0
        done = False
        for wave in _iter_cand_waves(cand, score, eff_k, uniform_scores=not tids):
            for pos in wave:
                win = int(cand[pos])
                doc = win if w2d is None else int(w2d[win])
                if doc in seen:
                    continue
                if max_verify is not None and n_ver[qi] >= int(max_verify):
                    cut[qi] = True
                    done = True
                    break
                text = read_text(texts, win) or ""
                n_ver[qi] += 1
                n_chars[qi] += len(text)
                if regex is not None:
                    prepared = text.lower() if lower else text
                    ok = _regex_match(regex, prepared)
                    if ok and need_exact_slop:
                        ok = ordered_phrase_match(_TOKEN_RE.findall(prepared), ph_tokens, eff_slop)
                else:
                    ok = ordered_phrase_match(bm25.tokenize_unfiltered(text), ph_tokens, eff_slop)
                if not ok:
                    continue
                seen.add(doc)
                out_idx[qi, found] = doc
                out_sc[qi, found] = score[pos]
                found += 1
                if found >= eff_k:
                    done = True
                    break
            if done:
                break
    return out_idx, out_sc, PhraseStats(n_cand, n_ver, n_chars, cut)


__all__ = [
    "ExactKeyIndex",
    "ExactPin",
    "LadderResult",
    "PhraseStats",
    "apply_authority_prior",
    "compact_exact_key",
    "identifier_spans",
    "lexical_ladder",
    "normalize_exact_key",
    "ordered_phrase_match",
    "phrase_search",
    "pin_ranked_row",
    "prior_oversample_k",
]
