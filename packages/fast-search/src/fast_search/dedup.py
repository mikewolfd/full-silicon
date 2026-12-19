"""Deterministic two-stage duplicate collapsing for retrieval corpora (`fs-3wbc`).

Stage 1 groups documents whose normalized bodies (NFKC, casefold, alphanumeric tokens joined by one
space) hash identically. Stage 2 runs token 3-shingle MinHash-LSH (64 permutations, 16 bands of 4
rows) over one representative per stage-1 group and merges a candidate pair only when the exact
shingle Jaccard similarity reaches ``jaccard_threshold``.

Why MinHash and not SimHash-64: the Stage-0 screen on all 57,638 FiQA documents plus 1,000 synthetic
form letters found SimHash Hamming <= 3 caught only 32.8% of lightly and 6.5% of heavily personalized
letters (median distance 4.5 and 7), while MinHash-LSH 16x4 caught all of them as candidates with
21,403 background candidate pairs to verify. Heavily personalized letters kept exact Jaccard >= 0.827,
hence the 0.8 default.

Documents with no tokens never merge with anything: an empty body carries no evidence of duplication.
Each group's exemplar is its lowest document index, and its count is
``SUM(coalesce(duplicate_count, 1))`` over its members.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import math
import re
import unicodedata

import numpy as np

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_ASCII_TOKEN_RE = re.compile(r"[a-z0-9]+")
_U64 = np.uint64
_INT64_MAX = int(np.iinfo(np.int64).max)


def normalized_tokens(text: str) -> list[str]:
    """Alphanumeric tokens of the NFKC-casefolded text (whitespace, case and punctuation insensitive)."""
    raw = str(text or "")
    if not raw:
        return []
    if raw.isascii():
        return _ASCII_TOKEN_RE.findall(raw.lower())
    return _TOKEN_RE.findall(unicodedata.normalize("NFKC", raw).casefold())


def _stable_hash64(data: bytes) -> int:
    return int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(), "little")


def _mix64(x: np.ndarray) -> np.ndarray:
    """SplitMix64 finalizer (a bijection on uint64)."""
    with np.errstate(over="ignore"):
        x = x ^ (x >> _U64(30))
        x = x * _U64(0xBF58476D1CE4E5B9)
        x = x ^ (x >> _U64(27))
        x = x * _U64(0x94D049BB133111EB)
        return x ^ (x >> _U64(31))


@dataclass(frozen=True)
class DedupResult:
    """Per-document group assignment.

    ``exemplar[i]`` is the group's lowest document index, ``group_count[i]`` the summed multiplicity of
    the group, and ``group_size[i]`` its number of member documents. ``exact_merges`` and
    ``near_merges`` count documents absorbed by each stage.
    """

    exemplar: np.ndarray
    weight: np.ndarray
    group_count: np.ndarray
    group_size: np.ndarray
    exact_merges: int
    near_merges: int
    candidate_pairs: int

    @property
    def num_docs(self) -> int:
        return int(self.exemplar.size)

    @property
    def num_groups(self) -> int:
        return int(np.count_nonzero(self.exemplar == np.arange(self.exemplar.size)))

    @property
    def dedup_ratio(self) -> float:
        """Documents per group (``1.0`` for an empty corpus)."""
        groups = self.num_groups
        return float(self.num_docs) / groups if groups else 1.0


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        parent = self.parent
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        lo, hi = (ra, rb) if ra < rb else (rb, ra)
        self.parent[hi] = lo
        return True


def _coalesce_weights(duplicate_count: Sequence[object] | np.ndarray | None, n: int) -> np.ndarray:
    if duplicate_count is None:
        return np.ones((n,), dtype=np.int64)
    if len(duplicate_count) != n:
        raise ValueError(f"duplicate_count has {len(duplicate_count)} entries, expected {n}")
    values: list[int] = []
    for i, raw in enumerate(duplicate_count):
        if raw is None or (isinstance(raw, (float, np.floating)) and math.isnan(float(raw))):
            values.append(1)
            continue
        if isinstance(raw, (bool, np.bool_)):
            raise ValueError(f"duplicate_count[{i}] must be an integer or None, got {raw!r}")
        if isinstance(raw, (int, np.integer)):
            val = int(raw)  # exact: never routed through float
        elif isinstance(raw, (float, np.floating)) and math.isfinite(float(raw)) and float(raw).is_integer():
            val = int(raw)
        else:
            raise ValueError(f"duplicate_count[{i}] must be a non-negative integer or None, got {raw!r}")
        if val < 0:
            raise ValueError(f"duplicate_count[{i}] must be a non-negative integer or None, got {raw!r}")
        values.append(val)
    # Group sums are exact int64; reject inputs whose total could overflow instead of wrapping.
    if sum(values) > _INT64_MAX:
        raise ValueError(f"duplicate_count total {sum(values)} exceeds int64 ({_INT64_MAX})")
    return np.asarray(values, dtype=np.int64)


def _shingle_hashes(tokens: list[str], width: int, token_cache: dict[str, int]) -> np.ndarray:
    if not tokens:
        return np.empty(0, dtype=np.uint64)
    get_h = token_cache.get
    hashes: list[int] = []
    for t in tokens:
        h = get_h(t)
        if h is None:
            h = _stable_hash64(t.encode("utf-8"))
            token_cache[t] = h
        hashes.append(h)
    hashed = np.asarray(hashes, dtype=np.uint64)
    if hashed.size <= width:
        acc = np.zeros(1, dtype=np.uint64)
        for i in range(hashed.size):
            acc = _mix64(acc ^ hashed[i : i + 1])
        return acc
    n_sh = hashed.size - width + 1
    acc = _mix64(hashed[:n_sh])
    for i in range(1, width):
        acc = _mix64(acc ^ hashed[i : i + n_sh])
    return np.unique(acc)


def _build_flat_shingles(
    tok_lists: Sequence[list[str]], width: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized flat-buffer shingle hashing across non-empty token lists.

    Produces the exact same ``uint64`` shingle hashes as :func:`_shingle_hashes` without per-doc
    NumPy dispatch or redundant BLAKE2b calls on repeated vocabulary tokens. Per-doc deduplication
    (``np.unique``) is deferred to candidate verification because MinHash ``min`` is idempotent.
    """
    m = len(tok_lists)
    if m == 0:
        empty_i = np.empty(0, dtype=np.int64)
        return np.empty(0, dtype=np.uint64), empty_i, empty_i
    token_cache: dict[str, int] = {}
    get_h = token_cache.get
    sh_counts = np.empty(m, dtype=np.int64)
    long_toks: list[int] = []
    long_ends: list[int] = []
    short_docs: list[tuple[int, int]] = []
    long_pos = 0
    for idx, toks in enumerate(tok_lists):
        lt = len(toks)
        if lt >= width:
            sh_counts[idx] = lt - width + 1
            for t in toks:
                h = get_h(t)
                if h is None:
                    h = _stable_hash64(t.encode("utf-8"))
                    token_cache[t] = h
                long_toks.append(h)
            long_pos += lt
            long_ends.append(long_pos)
        else:
            sh_counts[idx] = 1
            acc_u64 = np.zeros(1, dtype=np.uint64)
            for t in toks:
                h = get_h(t)
                if h is None:
                    h = _stable_hash64(t.encode("utf-8"))
                    token_cache[t] = h
                acc_u64 = _mix64(acc_u64 ^ np.uint64(h))
            short_docs.append((idx, int(acc_u64[0])))
    ends = np.cumsum(sh_counts, dtype=np.int64)
    starts = np.empty(m, dtype=np.int64)
    starts[0] = 0
    starts[1:] = ends[:-1]
    if long_toks:
        flat_toks = np.asarray(long_toks, dtype=np.uint64)
        n_win = flat_toks.size - width + 1
        acc = _mix64(flat_toks[:n_win])
        for off in range(1, width):
            acc = _mix64(acc ^ flat_toks[off : n_win + off])
        if width > 1 and len(long_ends) > 1:
            keep = np.ones(n_win, dtype=np.bool_)
            bd = np.asarray(long_ends[:-1], dtype=np.int64)
            for step in range(1, width):
                keep[bd - step] = False
            long_sh = acc[keep]
        else:
            long_sh = acc
        if not short_docs:
            flat = long_sh
        else:
            flat = np.empty(int(ends[-1]), dtype=np.uint64)
            is_short = np.zeros(m, dtype=np.bool_)
            for idx, val in short_docs:
                is_short[idx] = True
                flat[starts[idx]] = np.uint64(val)
            flat[np.repeat(~is_short, sh_counts)] = long_sh
    else:
        flat = np.empty(int(ends[-1]), dtype=np.uint64)
        for idx, val in short_docs:
            flat[starts[idx]] = np.uint64(val)
    return flat, starts, ends


def _jaccard(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.intersect1d(a, b, assume_unique=True).size
    return inter / float(a.size + b.size - inter)


def deduplicate(
    texts: Sequence[str],
    *,
    duplicate_count: Sequence[object] | np.ndarray | None = None,
    near: bool = True,
    shingle: int = 3,
    jaccard_threshold: float = 0.8,
    num_perm: int = 64,
    bands: int = 16,
    seed: int = 0x5EED,
    max_pivots_per_bucket: int = 32,
    anchor_exemplar: bool = True,
) -> DedupResult:
    """Group exact and near-duplicate documents; see the module docstring for the two stages.

    ``max_pivots_per_bucket`` bounds verification inside one LSH bucket; a bucket that needs more pivots
    leaves its remaining members unmerged (a recall loss, never a false merge). When ``anchor_exemplar``
    is True (the default), merging two groups requires every member of the absorbed group to meet
    ``jaccard_threshold`` against the surviving group's exemplar, preventing transitive single-linkage
    chaining below threshold.
    """
    n = len(texts)
    eff_thresh = float(jaccard_threshold)
    if not 0.0 < eff_thresh <= 1.0:
        raise ValueError(f"jaccard_threshold must be in (0, 1], got {jaccard_threshold!r}")
    eff_shingle = int(shingle)
    if eff_shingle < 1:
        raise ValueError(f"shingle must be >= 1, got {shingle!r}")
    eff_perm = int(num_perm)
    eff_bands = int(bands)
    if eff_perm < 1 or eff_bands < 1 or eff_perm % eff_bands:
        raise ValueError(f"num_perm ({num_perm}) must be a positive multiple of bands ({bands})")
    weights = _coalesce_weights(duplicate_count, n)
    uf = _UnionFind(n)
    tokens = [normalized_tokens(t) for t in texts]

    exact_merges = 0
    first_by_body: dict[int, int] = {}
    reps: list[int] = []
    for i, toks in enumerate(tokens):
        if not toks:
            continue
        body = _stable_hash64(" ".join(toks).encode("utf-8"))
        j = first_by_body.get(body)
        if j is None:
            first_by_body[body] = i
            reps.append(i)
        elif tokens[j] == toks and uf.union(j, i):
            exact_merges += 1
        else:
            reps.append(i)

    near_merges = 0
    candidate_pairs = 0
    if near and len(reps) > 1:
        rep_tokens = [tokens[i] for i in reps]
        flat, starts, ends = _build_flat_shingles(rep_tokens, eff_shingle)
        rng = np.random.default_rng(int(seed))
        salts = rng.integers(0, np.iinfo(np.uint64).max, size=eff_perm, dtype=np.uint64, endpoint=True)
        sigs = np.empty((len(reps), eff_perm), dtype=np.uint64)
        for p in range(eff_perm):
            sigs[:, p] = np.minimum.reduceat(_mix64(flat ^ salts[p]), starts)
        uniq_cache: dict[int, np.ndarray] = {}

        def get_sh(rep_idx: int) -> np.ndarray:
            arr = uniq_cache.get(rep_idx)
            if arr is None:
                arr = np.unique(flat[int(starts[rep_idx]) : int(ends[rep_idx])])
                uniq_cache[rep_idx] = arr
            return arr

        rep_pos: dict[int, int] = {doc: idx for idx, doc in enumerate(reps)} if anchor_exemplar else {}
        group_members: dict[int, list[int]] = (
            {doc: [idx] for idx, doc in enumerate(reps)} if anchor_exemplar else {}
        )
        rows = eff_perm // eff_bands
        for b in range(eff_bands):
            keys = np.zeros(len(reps), dtype=np.uint64)
            for r in range(rows):
                keys = _mix64(keys ^ sigs[:, b * rows + r])
            order = np.argsort(keys, kind="stable")
            run_starts = np.flatnonzero(np.r_[True, keys[order][1:] != keys[order][:-1]])
            run_ends = np.r_[run_starts[1:], order.size]
            for r0, r1 in zip(run_starts[run_ends - run_starts > 1], run_ends[run_ends - run_starts > 1]):
                pending = [int(m) for m in order[r0:r1]]
                pivots = 0
                while len(pending) > 1 and pivots < int(max_pivots_per_bucket):
                    pivot, rest = pending[0], pending[1:]
                    pivots += 1
                    remaining = []
                    for m in rest:
                        rp = uf.find(reps[pivot])
                        rm = uf.find(reps[m])
                        if rp == rm:
                            continue
                        candidate_pairs += 1
                        if _jaccard(get_sh(pivot), get_sh(m)) >= eff_thresh:
                            can_merge = True
                            if anchor_exemplar:
                                lo, hi = (rp, rm) if rp < rm else (rm, rp)
                                lo_idx = rep_pos[lo]
                                sh_lo = get_sh(lo_idx)
                                for mem_idx in group_members[hi]:
                                    if (lo_idx == pivot and mem_idx == m) or (lo_idx == m and mem_idx == pivot):
                                        continue
                                    if _jaccard(sh_lo, get_sh(mem_idx)) < eff_thresh:
                                        can_merge = False
                                        break
                            if can_merge and uf.union(reps[pivot], reps[m]):
                                near_merges += 1
                                if anchor_exemplar:
                                    lo, hi = (rp, rm) if rp < rm else (rm, rp)
                                    group_members[lo].extend(group_members.pop(hi))
                            elif not can_merge:
                                remaining.append(m)
                        else:
                            remaining.append(m)
                    pending = remaining

    roots = np.fromiter((uf.find(i) for i in range(n)), dtype=np.int64, count=n)
    sums = np.zeros((n,), dtype=np.int64)
    np.add.at(sums, roots, weights)  # integer accumulation (bincount weights would go through float64)
    group_count = sums[roots]
    group_size = np.bincount(roots, minlength=n).astype(np.int32)[roots]
    return DedupResult(
        exemplar=roots.astype(np.int32),
        weight=weights,
        group_count=group_count,
        group_size=group_size,
        exact_merges=exact_merges,
        near_merges=near_merges,
        candidate_pairs=candidate_pairs,
    )


def collapse_ranked(
    indices: np.ndarray,
    scores: np.ndarray,
    dedup: DedupResult,
    *,
    k: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keep the best-ranked member of each group in a ``[K]`` or ``[Q, K]`` ranking.

    Returns ``(indices, scores, group_counts)`` cut to ``k``; the kept member keeps its own score and
    reports its group's summed multiplicity. ``-1`` padding is preserved.
    """
    idx = np.asarray(indices)
    sc = np.asarray(scores, dtype=np.float32)
    single = idx.ndim == 1
    idx2 = np.atleast_2d(idx).astype(np.int64, copy=False)
    sc2 = np.atleast_2d(sc)
    q_n, width = idx2.shape
    eff_k = width if k is None else int(k)
    out_idx = np.full((q_n, eff_k), -1, dtype=np.int32)
    out_sc = np.full((q_n, eff_k), np.float32(-1e30), dtype=np.float32)
    out_cnt = np.zeros((q_n, eff_k), dtype=np.int64)
    for qi in range(q_n):
        seen: set[int] = set()
        pos = 0
        for d, s in zip(idx2[qi], sc2[qi], strict=True):
            if d < 0 or pos >= eff_k:
                break
            group = int(dedup.exemplar[d])
            if group in seen:
                continue
            seen.add(group)
            out_idx[qi, pos] = d
            out_sc[qi, pos] = s
            out_cnt[qi, pos] = dedup.group_count[d]
            pos += 1
    if single:
        return out_idx[0], out_sc[0], out_cnt[0]
    return out_idx, out_sc, out_cnt


__all__ = ["DedupResult", "collapse_ranked", "deduplicate", "normalized_tokens"]
