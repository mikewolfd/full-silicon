"""KEYWORD cluster tests: exact BM25 MaxScore window scoring across builds (`fs-en0f`).

`build_keyword_fixture` is the shared exact-ranking fixture for the native keyword
scorers (also meant for the Rust port, `fs-p8py`): windows holding exactly 95, 96 and
97 postings per term, tied scores, an ARM64 FMA witness, mixed 2^-16 / O(10)
magnitudes, 30 dense terms (more than 16 window-essential terms), repeated query
terms and empty results. `exact_topk` is a routing-aware reference: Block-Max
MaxScore queries sum float32 products in float64, the small-query fallback sums them
in float32 like `BM25Index.score_all`, and neither may fuse a multiply into an add.
The hybrid window mix is the one deliberate fusion: fma(alpha, max, (1 - alpha) * mean).
"""

from __future__ import annotations

import ctypes
from fractions import Fraction

import numpy as np
import pytest

from fast_search.backends import bm25_cpp
from fast_search.backends.cpu import _compile_shared_kernel, pack_allow_bitset
from fast_search.hybrid import _BM25_AGG_MODE_TO_ID, BM25Index

N_DOCS = 4096
BLOCK = 128


def build_keyword_fixture(seed: int = 1234) -> dict:
    rng = np.random.default_rng(seed)
    lists: list[np.ndarray] = []
    scores: list[np.ndarray] = []
    for count in (95, 96, 97, 32, 300, 700):
        for w in range(4):
            lists.append(np.sort(rng.choice(np.arange(w * 1024, (w + 1) * 1024), count, replace=False)))
            if len(lists) % 3 == 0:
                scores.append(np.full(count, 1.25, dtype=np.float32))
            else:
                s = rng.uniform(0.05, 9.0, count).astype(np.float32)
                s[rng.random(count) < 0.1] = np.float32(2.0**-16)
                scores.append(s)
    fma = len(lists)
    lists += [np.array([10, 2000, 3000]), np.array([10, 2000, 3000])]
    scores += [np.array([0.4103905559, 1.0, 2.0], np.float32), np.array([1.211131096, 1.0, 2.0], np.float32)]
    dense = len(lists)
    for _ in range(30):
        lists.append(np.sort(rng.choice(N_DOCS, 600, replace=False)))
        scores.append(rng.uniform(0.5, 3.0, 600).astype(np.float32))
    n_terms = len(lists)
    queries: list[tuple[list[int], list[float]]] = []
    for base in (0, 4, 8):  # 95 / 96 / 97 postings in each 1024-doc window
        queries.append(([base, base + 1, base + 2, base + 3], [1.0] * 4))
        queries.append(([base, 12], [1.0, 1.0]))
    queries.append(([fma, fma + 1], [1.0, 1.3125]))  # 6 postings: fallback route
    queries.append(([fma, fma + 1, 0], [1.0, 1.3125, 1.0]))  # same docs, MaxScore route
    queries.append((list(range(dense, n_terms)), [1.0] * 30))
    queries.append(([0, 3, 6, 9], [2.0, 1.0, 2.0, 0.5]))
    queries.append(([], []))
    for _ in range(30):
        m = int(rng.integers(2, 12))
        queries.append((rng.choice(n_terms, m, replace=False).tolist(), rng.choice([1.0, 2.0, 0.75], m).tolist()))
    q_offsets = np.zeros(len(queries) + 1, dtype=np.int64)
    q_offsets[1:] = np.cumsum([len(t) for t, _ in queries])
    term_offsets = np.zeros(n_terms + 1, dtype=np.int64)
    term_offsets[1:] = np.cumsum([x.size for x in lists])
    return {
        "term_offsets": term_offsets,
        "posting_doc_ids": np.concatenate(lists).astype(np.int32),
        "posting_scores": np.concatenate(scores).astype(np.float32),
        "q_offsets": q_offsets,
        "q_tids": np.asarray([t for ts, _ in queries for t in ts], dtype=np.int32),
        "q_tfs": np.asarray([w for _, ws in queries for w in ws], dtype=np.float32),
        "fma_query": 6,
    }


def _window_scores(fx: dict, q: int, k: int, n_windows: int) -> np.ndarray:
    """Per-window float32 scores exactly as the routed native path computes them."""
    to, pd, ps = fx["term_offsets"], fx["posting_doc_ids"], fx["posting_scores"]
    lo, hi = int(fx["q_offsets"][q]), int(fx["q_offsets"][q + 1])
    total = sum(int(to[t + 1] - to[t]) for t in fx["q_tids"][lo:hi])
    maxscore = bool(np.all(fx["q_tfs"][lo:hi] > 0)) and min(k, n_windows) <= 512 and total > 64
    acc64 = np.zeros(n_windows, dtype=np.float64)
    acc32 = np.zeros(n_windows, dtype=np.float32)
    for t, w in zip(fx["q_tids"][lo:hi], fx["q_tfs"][lo:hi], strict=True):
        s0, s1 = int(to[t]), int(to[t + 1])
        prod = (np.float32(w) * ps[s0:s1]).astype(np.float32)
        if maxscore:
            acc64 += np.bincount(pd[s0:s1], weights=prod.astype(np.float64), minlength=n_windows)
        else:
            acc32[pd[s0:s1]] += prod  # rounded product, then rounded add
    return acc64.astype(np.float32) if maxscore else acc32


def _fma32(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Correctly rounded float32 a * b + c (one rounding). The float64 product is exact;
    sums that float64 cannot hold exactly are redone in rationals."""
    a64, b64, c64 = (np.asarray(x, dtype=np.float64) for x in (a, b, c))
    prod = a64 * b64
    total = prod + c64
    back = total - prod
    err = (prod - (total - back)) + (c64 - back)  # TwoSum: exact rounding error of total
    out = total.astype(np.float32)
    for i in np.flatnonzero(err != 0):
        exact = Fraction(float(prod.flat[i])) + Fraction(float(c64.flat[i]))
        lo = np.float32(float(exact))
        cands = [lo, np.nextafter(lo, np.float32(np.inf)), np.nextafter(lo, np.float32(-np.inf))]
        out.flat[i] = min(cands, key=lambda v: (abs(Fraction(float(v)) - exact), int(v.view(np.uint32)) & 1))
    return out


def _aggregate(win: np.ndarray, doc_offsets: np.ndarray, agg: str, alpha: float) -> np.ndarray:
    """Float32 window aggregation in native evaluation order (docs hold at most 4 windows)."""
    f = np.float32
    sizes = np.diff(doc_offsets)
    assert sizes.max() <= 4
    cols = np.zeros((sizes.size, 4), dtype=np.float32)
    for j in range(4):
        has = sizes > j
        cols[has, j] = win[doc_offsets[:-1][has] + j]
    total = cols[:, 0]
    for j in range(1, 4):
        total = total + cols[:, j]  # sequential; adding the +0.0 padding is exact
    nw = np.maximum(sizes, 1).astype(np.float32)
    mean = total / nw
    if agg == "maxsim":
        out = cols.max(axis=1)
    elif agg == "mean":
        out = mean
    elif agg == "hybrid":
        out = _fma32(np.full(sizes.size, f(alpha)), cols.max(axis=1), (f(1.0) - f(alpha)) * mean)
    else:
        top = -np.sort(-cols, axis=1)
        out = np.where(sizes == 1, top[:, 0], f(0.5) * (top[:, 0] + top[:, 1]))
    return np.where(sizes == 0, f(-1e30), out).astype(np.float32)


def exact_topk(fx, k, *, allow=None, positive_only=False, doc_offsets=None, agg="maxsim", alpha=0.7):
    n_windows = N_DOCS
    n_docs = N_DOCS if doc_offsets is None else doc_offsets.size - 1
    nq = fx["q_offsets"].size - 1
    out_i = np.full((nq, k), -1, dtype=np.int32)
    out_s = np.full((nq, k), -1e30, dtype=np.float32)
    ids = np.arange(n_docs, dtype=np.int32)
    for q in range(nq):
        sc = _window_scores(fx, q, k, n_windows)
        if doc_offsets is not None:
            sc = _aggregate(sc, doc_offsets, agg, alpha)
        mask = np.ones(n_docs, dtype=bool) if allow is None else allow.copy()
        if positive_only:
            mask &= sc > 0
        if doc_offsets is not None:
            sc = np.where((sc > 0) | (np.diff(doc_offsets) == 0), sc, np.float32(0.0))
        take = min(k, int(mask.sum()))
        order = np.lexsort((ids[mask], -sc[mask]))[:take]
        out_i[q, :take] = ids[mask][order]
        out_s[q, :take] = sc[mask][order]
    return out_i, out_s


def _native_topk(lib, fx, k, *, allow=None, positive_only=False, doc_offsets=None, agg="maxsim", alpha=0.7, threads=1):
    blocks = bm25_cpp.build_bm25_maxscore_blocks(
        lib, fx["term_offsets"], fx["posting_doc_ids"], fx["posting_scores"], block_size=BLOCK
    )
    n_docs = N_DOCS if doc_offsets is None else doc_offsets.size - 1
    w2d = None
    if doc_offsets is not None:
        w2d = np.repeat(np.arange(n_docs, dtype=np.int32), np.diff(doc_offsets)).astype(np.int32)
    bitset = None if allow is None else pack_allow_bitset(allow, n_docs)
    nq = fx["q_offsets"].size - 1
    out_i = np.empty((nq, k), dtype=np.int32)
    out_s = np.empty((nq, k), dtype=np.float32)
    lib.fast_cpu_bm25_maxscore_topk_filtered(
        fx["term_offsets"].ctypes.data, fx["posting_doc_ids"].ctypes.data, fx["posting_scores"].ctypes.data,
        *(b.ctypes.data for b in blocks),
        doc_offsets.ctypes.data if doc_offsets is not None else 0,
        w2d.ctypes.data if w2d is not None else 0,
        N_DOCS, n_docs, BLOCK, _BM25_AGG_MODE_TO_ID[agg], float(alpha), int(positive_only), nq,
        fx["q_offsets"].ctypes.data, fx["q_tids"].ctypes.data, fx["q_tfs"].ctypes.data, k, threads,
        bitset.ctypes.data if bitset is not None else 0, 0 if bitset is None else int(bitset.size),
        out_i.ctypes.data, out_s.ctypes.data,
    )
    return out_i, out_s


def _assert_bit_exact(got, ref) -> None:
    assert np.array_equal(got[0], ref[0])
    assert np.array_equal(got[1].view(np.uint32), ref[1].view(np.uint32))


@pytest.fixture(scope="module")
def fixture() -> dict:
    return build_keyword_fixture()


@pytest.fixture(scope="module")
def native_lib() -> ctypes.CDLL:
    _, lib = bm25_cpp.get_bm25_maxscore_lib()
    if lib is None:
        pytest.skip("C++ compiler unavailable")
    return lib


@pytest.fixture(scope="module")
def doc_offsets() -> np.ndarray:
    rng = np.random.default_rng(7)
    sizes, total = [], 0
    while total < N_DOCS:  # 0..4 windows per doc, including empty docs
        sizes.append(min(int(rng.integers(0, 5)), N_DOCS - total))
        total += sizes[-1]
    return np.concatenate([[0], np.cumsum(sizes)]).astype(np.int32)


@pytest.mark.parametrize("k", [1, 3, 10, 50])
@pytest.mark.parametrize("positive_only", [False, True])
@pytest.mark.parametrize("filt", [None, "half", "range"])
def test_flat_topk_matches_exact_reference(fixture, native_lib, k, positive_only, filt) -> None:
    allow = None
    if filt == "half":
        allow = np.random.default_rng(3).random(N_DOCS) < 0.5
    elif filt == "range":
        allow = np.arange(N_DOCS) < 1500
    got = _native_topk(native_lib, fixture, k, allow=allow, positive_only=positive_only, threads=4)
    _assert_bit_exact(got, exact_topk(fixture, k, allow=allow, positive_only=positive_only))


@pytest.mark.parametrize("agg", ["maxsim", "hybrid", "top2_mean", "mean"])
def test_window_aggregates_match_exact_reference(fixture, native_lib, doc_offsets, agg) -> None:
    allow = np.random.default_rng(5).random(doc_offsets.size - 1) < 0.6
    for kwargs in ({}, {"allow": allow, "positive_only": True}):
        got = _native_topk(native_lib, fixture, 10, doc_offsets=doc_offsets, agg=agg, **kwargs)
        _assert_bit_exact(got, exact_topk(fixture, 10, doc_offsets=doc_offsets, agg=agg, **kwargs))


def test_portable_and_accelerated_builds_rank_identically(fixture, native_lib, doc_offsets) -> None:
    portable = _compile_shared_kernel(
        "bm25_maxscore", bm25_cpp._BM25_MAXSCORE_CPP_SOURCE, "portable_cpp",
        extra_flags=bm25_cpp._BM25_MAXSCORE_CXX_FLAGS,
    )
    if portable is None:
        pytest.skip("C++ compiler unavailable")
    bm25_cpp._bind_bm25_maxscore_argtypes(portable)
    for kwargs in ({}, {"doc_offsets": doc_offsets, "agg": "hybrid"}, {"doc_offsets": doc_offsets, "agg": "mean"}):
        for k in (3, 50):
            _assert_bit_exact(
                _native_topk(portable, fixture, k, **kwargs),
                _native_topk(native_lib, fixture, k, threads=4, **kwargs),
            )


def test_fma_witness_rounds_each_product(fixture, native_lib) -> None:
    q = fixture["fma_query"]
    got_i, got_s = _native_topk(native_lib, fixture, 3)
    expect = np.float32(np.float32(0.4103905559) + np.float32(np.float32(1.3125) * np.float32(1.211131096)))
    assert got_i[q, 2] == 10 and got_s[q, 2].view(np.uint32) == expect.view(np.uint32)
    # Negative control: a build allowed to fuse multiply-add must be visible to this check
    # on hosts that can fuse (ARM64 builds and x86_64 AVX2/AVX512 with -mfma).
    resolved, _ = bm25_cpp.get_bm25_maxscore_lib()
    fused = _compile_shared_kernel(
        "bm25_maxscore", bm25_cpp._BM25_MAXSCORE_CPP_SOURCE, resolved, extra_flags=("-ffp-contract=fast",)
    )
    if fused is None:
        pytest.skip("C++ compiler unavailable")
    bm25_cpp._bind_bm25_maxscore_argtypes(fused)
    fused_s = _native_topk(fused, fixture, 3)[1][q, 2]
    if fused_s.view(np.uint32) == expect.view(np.uint32):
        pytest.skip("this host build cannot fuse multiply-add")
    assert fused_s.view(np.uint32) != got_s[q, 2].view(np.uint32)


def test_repeated_query_terms_match_score_all_through_bm25_index() -> None:
    # <= 64 postings per query keeps these on the float32 fallback, which must equal score_all.
    rng = np.random.default_rng(11)
    vocab = [f"w{i}" for i in range(40)]
    docs = []
    for i in range(48):
        words = list(rng.choice(vocab, int(rng.integers(3, 30))))
        words += ["alpha"] * int(i % 2 == 0) * int(rng.integers(1, 4))
        words += ["beta"] * int(i % 3 == 0) * int(rng.integers(1, 4))
        docs.append(" ".join(words))
    idx = BM25Index(docs)
    queries = ["beta alpha alpha alpha", "alpha alpha beta beta beta", "alpha w3 w3 w3", "missing"]
    got_i, got_s = idx.search(queries, k=20)
    full = idx.score_all(queries)
    for q in range(len(queries)):
        valid = got_i[q] >= 0
        np.testing.assert_array_equal(got_s[q][valid].view(np.uint32), full[q][got_i[q][valid]].view(np.uint32))
        order = np.lexsort((np.arange(full.shape[1]), -full[q]))[: int(valid.sum())]
        np.testing.assert_array_equal(got_i[q][valid], order)
