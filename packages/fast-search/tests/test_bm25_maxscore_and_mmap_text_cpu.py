"""Pure-CPU tests for fs-p12t Part A (BM25 MaxScore), fs-xa2r (MmapTextStore) and fs-wjvp (lazy FSTX0001 text)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import time
from typing import Any

import numpy as np
import pytest

from fast_search.backends.cpu import detect_cpu_isa, get_cpu_bm25_lib, pack_allow_bitset
import fast_search.hybrid as hr
from fast_search.hybrid import BM25Index, HybridRetrievalPipeline, MmapTextStore
from fast_search.index import CompactRetrievalIndex


def _brute_bm25_oracle(
    idx: BM25Index,
    queries: Sequence[str],
    top_k: int,
    *,
    positive_only: bool = False,
    allow_mask: np.ndarray | None = None,
    agg: str | None = None,
    hybrid_alpha: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    q_n = len(queries)
    n_docs = idx.num_docs
    eff_k = min(top_k, n_docs)
    out_i = np.full((q_n, top_k), -1, dtype=np.int32)
    out_s = np.full((q_n, top_k), -1e30, dtype=np.float32)
    if q_n == 0 or n_docs == 0:
        return out_i, out_s

    all_sc = idx.score_all(queries, agg=agg, hybrid_alpha=hybrid_alpha)  # type: ignore[arg-type]
    doc_ids = np.arange(n_docs, dtype=np.int32)
    for qi in range(q_n):
        row = all_sc[qi]
        mask = np.ones((n_docs,), dtype=np.bool_)
        if allow_mask is not None:
            mask &= allow_mask
        if positive_only:
            mask &= row > np.float32(0.0)
        cand_ids = doc_ids[mask]
        cand_sc = row[mask]
        if cand_ids.size == 0:
            continue
        take = min(eff_k, int(cand_ids.size))
        order = np.lexsort((cand_ids, -cand_sc))[:take]
        out_i[qi, :take] = cand_ids[order]
        out_s[qi, :take] = cand_sc[order]
    return out_i, out_s


def _legacy_bm25_search(
    idx: BM25Index,
    queries: Sequence[str],
    top_k: int,
    *,
    positive_only: bool = False,
    allow_bitset: np.ndarray | None = None,
    agg: str | None = None,
    hybrid_alpha: float | None = None,
    max_threads: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    from collections import Counter

    _, lib = get_cpu_bm25_lib(cpu_backend="auto")
    assert lib is not None
    eff_agg = agg or idx.default_agg
    eff_alpha = idx.default_hybrid_alpha if hybrid_alpha is None else float(hybrid_alpha)
    q_n = len(queries)
    q_offsets = np.zeros((q_n + 1,), dtype=np.int64)
    tids_list: list[int] = []
    tfs_list: list[float] = []
    for qi, q_str in enumerate(queries):
        tokens = idx.tokenize(q_str)
        if tokens:
            for term, tf in Counter(tokens).items():
                tid = idx._term_to_id.get(term)
                if tid is not None:
                    tids_list.append(tid)
                    tfs_list.append(float(tf))
        q_offsets[qi + 1] = len(tids_list)
    q_tids = np.asarray(tids_list, dtype=np.int32) if tids_list else np.empty((0,), dtype=np.int32)
    q_tfs = np.asarray(tfs_list, dtype=np.float32) if tfs_list else np.empty((0,), dtype=np.float32)
    out_i = np.empty((q_n, top_k), dtype=np.int32)
    out_s = np.empty((q_n, top_k), dtype=np.float32)
    has_flat_blocks = (
        idx.doc_offsets is None
        and idx._term_blk_offsets is not None
        and idx._blk_max_doc is not None
        and idx._blk_max_score is not None
        and idx._term_max_score is not None
    )
    lib.fast_cpu_bm25_topk_filtered(
        idx._term_offsets.ctypes.data,
        idx._posting_doc_ids.ctypes.data,
        idx._posting_scores.ctypes.data,
        idx._term_blk_offsets.ctypes.data if has_flat_blocks else 0,
        idx._blk_max_doc.ctypes.data if has_flat_blocks else 0,
        idx._blk_max_score.ctypes.data if has_flat_blocks else 0,
        idx._term_max_score.ctypes.data if has_flat_blocks else 0,
        idx.doc_offsets.ctypes.data if idx.doc_offsets is not None else 0,
        idx._window_to_doc.ctypes.data if idx._window_to_doc is not None else 0,
        int(idx.num_windows),
        int(idx.num_docs),
        int(idx._block_size),
        int(hr._BM25_AGG_MODE_TO_ID[eff_agg]),
        float(eff_alpha),
        1 if positive_only else 0,
        int(q_n),
        q_offsets.ctypes.data,
        q_tids.ctypes.data if q_tids.size else 0,
        q_tfs.ctypes.data if q_tfs.size else 0,
        int(top_k),
        int(max_threads),
        allow_bitset.ctypes.data if allow_bitset is not None else 0,
        int(allow_bitset.size) if allow_bitset is not None else 0,
        out_i.ctypes.data,
        out_s.ctypes.data,
    )
    return out_i, out_s


def _assert_exact_parity(
    got_i: np.ndarray,
    got_s: np.ndarray,
    ref_i: np.ndarray,
    ref_s: np.ndarray,
    *,
    atol: float = 1e-5,
) -> None:
    assert np.array_equal(got_i, ref_i), f"ID mismatch:\ngot={got_i}\nref={ref_i}"
    valid = (ref_i >= 0) | (got_i >= 0)
    if np.any(valid):
        np.testing.assert_allclose(got_s[valid], ref_s[valid], atol=atol, rtol=1e-5)


def _build_adversarial_corpus(seed: int = 42, n_docs: int = 4096) -> tuple[list[str], list[str]]:
    """Build a synthetic Zipfian + tie-heavy corpus with massive stopwords and rare terms."""
    rng = np.random.default_rng(seed)
    rare = [f"rare{i}" for i in range(120)]
    med = [f"med{i}" for i in range(40)]
    stops = [f"stop{i}" for i in range(8)]

    docs: list[str] = []
    for i in range(n_docs):
        toks: list[str] = []
        # High-DF stopwords present in ~70-90% of documents
        for si, st in enumerate(stops):
            if rng.random() < (0.90 - 0.03 * si):
                toks.append(st)
        # Medium terms (~20% of docs)
        for m_idx in rng.choice(len(med), size=3, replace=False):
            toks.append(med[int(m_idx)])
        # Rare discriminating terms
        for r_idx in rng.choice(len(rare), size=2, replace=False):
            toks.append(rare[int(r_idx)])
        docs.append(" ".join(toks))

    # Inject identical plateau-tie documents & empty docs at deterministic positions
    for pos in (17, 128, 129, 1024, 2047, 2048, 3500):
        if pos < n_docs:
            docs[pos] = "stop0 stop1 med0 rare0"
    for pos in (5, 2000):
        if pos < n_docs:
            docs[pos] = ""

    queries = [
        "",
        "unseen_oov_token",
        "rare0",
        "stop0",
        "stop0 stop1 stop2 stop3 rare0 rare1",
        "stop0 stop1 stop2 stop3 stop4",
        "rare0 rare0 rare1 stop0 stop2",
        "med0 med1 rare2 rare3 stop0 stop5",
        "rare5 rare6 rare7 med5 stop1 stop3 stop7",
    ]
    return docs, queries


def test_bm25_maxscore_flat_adversarial_ties_stopwords_and_filters() -> None:
    isa = detect_cpu_isa()
    if not isa.get("has_cxx", False):
        pytest.skip("C++17 compiler required for BM25 MaxScore parity tests")

    docs, queries = _build_adversarial_corpus(seed=42, n_docs=4096)
    bm_t1 = BM25Index(docs, cpu_backend="auto", max_threads=1)
    bm_t4 = BM25Index(docs, cpu_backend="auto", max_threads=4)
    bm_np = BM25Index(docs, cpu_backend="numpy")

    assert bm_t1._term_blk_offsets is not None
    assert bm_t1._blk_max_doc is not None
    assert bm_t1._blk_max_score is not None
    assert bm_t1._term_max_score is not None
    assert bm_np.resolved_cpu_backend == "numpy"

    n_docs = bm_t1.num_docs
    rng = np.random.default_rng(777)
    filters: dict[str, np.ndarray | None] = {
        "none": None,
        "0_hit": np.zeros((n_docs,), dtype=np.bool_),
        "1_doc": np.arange(n_docs) == 1024,
        "5_docs": np.isin(np.arange(n_docs), [5, 17, 128, 2048, 4095]),
        "10pct_rand": rng.random(n_docs) < 0.10,
        "50pct_rand": rng.random(n_docs) < 0.50,
        "clustered_10pct": (np.arange(n_docs) >= 1600) & (np.arange(n_docs) < 2010),
    }

    for fname, fmask in filters.items():
        fbs = pack_allow_bitset(fmask, n_docs) if fmask is not None else None
        for pos_only in (False, True):
            for top_k in (1, 10, 64):
                ref_i, ref_s = _brute_bm25_oracle(
                    bm_np, queries, top_k, positive_only=pos_only, allow_mask=fmask
                )
                leg_i, leg_s = _legacy_bm25_search(
                    bm_t1, queries, top_k, positive_only=pos_only, allow_bitset=fbs, max_threads=4
                )
                t1_i, t1_s = bm_t1.search(
                    queries, k=top_k, positive_only=pos_only, allow_bitset=fbs
                )
                t4_i, t4_s = bm_t4.search(
                    queries, k=top_k, positive_only=pos_only, allow_bitset=fbs
                )
                _assert_exact_parity(t1_i, t1_s, ref_i, ref_s)
                _assert_exact_parity(t4_i, t4_s, ref_i, ref_s)
                _assert_exact_parity(t1_i, t1_s, leg_i, leg_s)
                # 1 vs 4 threads must be bit-identical
                assert np.array_equal(t1_i, t4_i)
                assert np.array_equal(t1_s, t4_s)

        # Also verify allow_mask, allow_ids, search_filtered, and NumPy parity
        if fmask is not None:
            fids = np.flatnonzero(fmask).astype(np.int32)
            ref_i, ref_s = _brute_bm25_oracle(bm_np, queries, 10, allow_mask=fmask)
            mi, ms = bm_t4.search(queries, k=10, allow_mask=fmask)
            ii, is_ = bm_t4.search_filtered(queries, k=10, allow_ids=fids)
            ni, ns = bm_np.search(queries, k=10, allow_bitset=fbs)
            _assert_exact_parity(mi, ms, ref_i, ref_s)
            _assert_exact_parity(ii, is_, ref_i, ref_s)
            _assert_exact_parity(ni, ns, ref_i, ref_s)

    # Single-string query, k > num_docs, empty bitset, short bitset, and conflicting filter kwargs
    s_i, s_s = bm_t4.search("stop0 rare0", k=5, allow_ids=[17, 128, 129, 2048])
    assert s_i.shape == (5,) and s_s.shape == (5,)
    assert list(s_i[:4]) == [17, 128, 129, 2048]
    assert int(s_i[4]) == -1

    empty_bs_i, empty_bs_s = bm_t4.search(queries, k=5, allow_bitset=np.empty((0,), dtype=np.uint64))
    assert np.all(empty_bs_i == -1) and np.all(empty_bs_s < -1e20)

    short_bs = np.array([0b10101], dtype=np.uint64)  # only docs 0, 2, 4 allowed
    sh_cpp_i, sh_cpp_s = bm_t4.search(queries, k=5, allow_bitset=short_bs)
    sh_np_i, sh_np_s = bm_np.search(queries, k=5, allow_bitset=short_bs)
    _assert_exact_parity(sh_cpp_i, sh_cpp_s, sh_np_i, sh_np_s)

    with pytest.raises(ValueError, match="Specify at most one"):
        bm_t4.search("rare0", k=5, allow_bitset=short_bs, allow_ids=[0, 2])
    with pytest.raises(ValueError, match="uint64"):
        bm_t4.search("rare0", k=5, allow_bitset=np.array([1, 2], dtype=np.int32))


def test_bm25_maxscore_multiwindow_all_aggs_and_filters() -> None:
    isa = detect_cpu_isa()
    if not isa.get("has_cxx", False):
        pytest.skip("C++17 compiler required for multi-window BM25 MaxScore parity tests")

    win_lens = [3, 0, 5, 2, 4] * 250  # 1,250 docs, 3,500 windows (includes 0-window docs!)
    doc_offsets = np.zeros((len(win_lens) + 1,), dtype=np.int32)
    np.cumsum(win_lens, out=doc_offsets[1:])
    n_win = int(doc_offsets[-1])
    n_docs = len(win_lens)

    windows, queries = _build_adversarial_corpus(seed=101, n_docs=n_win)
    bm_t1 = BM25Index(windows, doc_offsets=doc_offsets, cpu_backend="auto", max_threads=1)
    bm_t4 = BM25Index(windows, doc_offsets=doc_offsets, cpu_backend="auto", max_threads=4)
    bm_np = BM25Index(windows, doc_offsets=doc_offsets, cpu_backend="numpy")

    # Blocks must be built for multi-window indexes too (fs-p12t Part A)!
    assert bm_t1._term_blk_offsets is not None
    assert bm_t1._blk_max_doc is not None
    assert bm_t1._blk_max_score is not None
    assert bm_t1._term_max_score is not None

    rng = np.random.default_rng(2026)
    mw_filters: list[tuple[str, np.ndarray | None]] = [
        ("none", None),
        ("25pct", rng.random(n_docs) < 0.25),
        ("clustered", (np.arange(n_docs) >= 400) & (np.arange(n_docs) < 550)),
        ("0hit", np.zeros((n_docs,), dtype=np.bool_)),
    ]

    for agg in ("maxsim", "hybrid", "top2_mean", "mean"):
        for pos_only in (False, True):
            for fname, fmask in mw_filters:
                fbs = pack_allow_bitset(fmask, n_docs) if fmask is not None else None
                ref_i, ref_s = _brute_bm25_oracle(
                    bm_np,
                    queries,
                    15,
                    positive_only=pos_only,
                    allow_mask=fmask,
                    agg=agg,
                    hybrid_alpha=0.6,
                )
                leg_i, leg_s = _legacy_bm25_search(
                    bm_t1,
                    queries,
                    15,
                    positive_only=pos_only,
                    allow_bitset=fbs,
                    agg=agg,
                    hybrid_alpha=0.6,
                    max_threads=4,
                )
                t1_i, t1_s = bm_t1.search(
                    queries,
                    k=15,
                    positive_only=pos_only,
                    agg=agg,  # type: ignore[arg-type]
                    hybrid_alpha=0.6,
                    allow_bitset=fbs,
                )
                t4_i, t4_s = bm_t4.search(
                    queries,
                    k=15,
                    positive_only=pos_only,
                    agg=agg,  # type: ignore[arg-type]
                    hybrid_alpha=0.6,
                    allow_bitset=fbs,
                )
                _assert_exact_parity(t1_i, t1_s, ref_i, ref_s)
                _assert_exact_parity(t4_i, t4_s, ref_i, ref_s)
                _assert_exact_parity(t1_i, t1_s, leg_i, leg_s)
                assert np.array_equal(t1_i, t4_i)
                assert np.array_equal(t1_s, t4_s)


def test_bm25_maxscore_clean_fallbacks_when_lib_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    docs, queries = _build_adversarial_corpus(seed=99, n_docs=512)
    bm_ref = BM25Index(docs, cpu_backend="numpy")
    rng = np.random.default_rng(7)
    fmask = rng.random(len(docs)) < 0.30
    fbs = pack_allow_bitset(fmask, len(docs))
    ref_i, ref_s = _brute_bm25_oracle(bm_ref, queries, 10, allow_mask=fmask)

    # 1. MaxScore unavailable -> falls back to legacy C++ lib cleanly
    monkeypatch.setattr(hr, "get_bm25_maxscore_lib", lambda **_kw: ("numpy", None))
    bm_leg = BM25Index(docs, cpu_backend="auto", max_threads=2)
    li, ls = bm_leg.search(queries, k=10, allow_bitset=fbs)
    _assert_exact_parity(li, ls, ref_i, ref_s)

    # 2. Both C++ libs unavailable -> falls back to NumPy cleanly
    monkeypatch.setattr(hr, "get_cpu_bm25_lib", lambda **_kw: ("numpy", None))
    bm_fb = BM25Index(docs, cpu_backend="auto")
    assert bm_fb.resolved_cpu_backend == "numpy"
    fi, fs = bm_fb.search(queries, k=10, allow_bitset=fbs)
    _assert_exact_parity(fi, fs, ref_i, ref_s)


def test_hybrid_pipeline_filtered_bm25_routes_via_allow_bitset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    docs, queries = _build_adversarial_corpus(seed=314, n_docs=1024)
    rng = np.random.default_rng(314)
    vecs = rng.standard_normal((len(docs), 32)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    q_vecs = rng.standard_normal((len(queries), 32)).astype(np.float32)
    q_vecs /= np.linalg.norm(q_vecs, axis=1, keepdims=True)

    dense = CompactRetrievalIndex(vecs, mode="fp32", use_neon=False)
    bm25 = BM25Index(docs, cpu_backend="auto", max_threads=2)
    pipe = HybridRetrievalPipeline(dense_index=dense, bm25_index=bm25, doc_texts=docs)

    seen_bitsets: list[np.ndarray | None] = []
    orig_search = bm25.search

    def _spy_search(*args: Any, **kwargs: Any) -> tuple[np.ndarray, np.ndarray]:
        seen_bitsets.append(kwargs.get("allow_bitset"))
        return orig_search(*args, **kwargs)

    monkeypatch.setattr(bm25, "search", _spy_search)

    fmask = rng.random(len(docs)) < 0.20
    got_i, got_s = pipe.search(queries, q_vecs, k=10, mode="bm25", allow_mask=fmask)
    assert len(seen_bitsets) == 1 and seen_bitsets[0] is not None

    ref_i, ref_s = _brute_bm25_oracle(bm25, queries, 10, allow_mask=fmask)
    _assert_exact_parity(got_i, got_s, ref_i, ref_s)

    # Filtered hybrid mode also routes BM25 via allow_bitset and returns only allowed docs
    h_i, h_s = pipe.search(queries, q_vecs, k=10, mode="hybrid", allow_mask=fmask)
    assert len(seen_bitsets) == 2 and seen_bitsets[1] is not None
    allowed_set = set(np.flatnonzero(fmask).tolist())
    for row in h_i:
        for d in row:
            assert int(d) == -1 or int(d) in allowed_set

    # Zero-hit filter in bm25 and hybrid modes returns all -1
    zero_mask = np.zeros((len(docs),), dtype=np.bool_)
    zi, zs = pipe.search(queries[:2], q_vecs[:2], k=5, mode="bm25", allow_mask=zero_mask)
    assert np.all(zi == -1) and np.all(zs < -1e20)


def test_mmap_text_store_roundtrip_utf8_alignment_and_bounds(tmp_path: Path) -> None:
    texts = [
        "plain ASCII passage zero",
        "",
        "Multibyte UTF-8: café naïve résumé — 日本語 中文 한국어 🚀🔬✨",
        "Line 1\nLine 2\tTabbed\r\nTrailing spaces   ",
        "Long passage: " + ("clause indemnification warranty " * 256),
        "Single char: Ω",
    ]
    store_path = tmp_path / "texts.bin"
    written = MmapTextStore.write(store_path, (t for t in texts))
    assert written == store_path

    raw = store_path.read_bytes()
    assert len(raw) % 64 == 0
    magic, version, flags, num_docs, offsets_offset, data_offset, data_bytes, reserved = struct.unpack_from(
        "<8sIIQQQQ16s", raw, 0
    )
    assert magic == b"FSTXT001"
    assert version == 1
    assert flags == 0
    assert num_docs == len(texts)
    assert data_offset == 64
    assert offsets_offset % 64 == 0
    assert offsets_offset >= data_offset + data_bytes
    assert reserved == b"\x00" * 16

    with MmapTextStore.open(store_path) as store:
        assert not store.closed
        assert len(store) == len(texts)
        assert isinstance(store, Sequence)
        for i, expected in enumerate(texts):
            assert store[i] == expected
            assert store[np.int64(i)] == expected
        assert store[-1] == texts[-1]
        assert store[-len(texts)] == texts[0]
        assert store[1:4] == texts[1:4]
        assert list(store) == texts

        with pytest.raises(IndexError):
            _ = store[len(texts)]
        with pytest.raises(IndexError):
            _ = store[-len(texts) - 1]
        with pytest.raises(TypeError):
            _ = store[True]  # type: ignore[index]
        with pytest.raises(TypeError):
            _ = store["0"]  # type: ignore[index]

    assert store.closed
    store.close()  # idempotent
    with pytest.raises(ValueError, match="closed"):
        _ = store[0]

    # Empty corpus round-trip
    empty_path = tmp_path / "empty.bin"
    MmapTextStore.write(empty_path, [])
    with MmapTextStore.open(empty_path) as empty_store:
        assert len(empty_store) == 0
        assert list(empty_store) == []
        with pytest.raises(IndexError):
            _ = empty_store[0]

    # Reject bare string/bytes input to write()
    with pytest.raises(TypeError):
        MmapTextStore.write(tmp_path / "bad_str.bin", "not an iterable of docs")

    # Symlink rejection on open() AND write()
    sym_path = tmp_path / "link.bin"
    sym_path.symlink_to(store_path)
    with pytest.raises(ValueError, match="symlink"):
        MmapTextStore.open(sym_path)
    with pytest.raises(ValueError, match="symlink"):
        MmapTextStore.write(sym_path, ["a"])

    # Directory rejection
    dir_path = tmp_path / "a_dir"
    dir_path.mkdir()
    with pytest.raises(ValueError, match="directory"):
        MmapTextStore.write(dir_path, ["a"])
    with pytest.raises(ValueError, match="regular file"):
        MmapTextStore.open(dir_path)

    # Truncated file, bad magic, bad alignment, bad sentinel, corrupt interior offset
    trunc_path = tmp_path / "trunc.bin"
    trunc_path.write_bytes(raw[:32])
    with pytest.raises(ValueError, match="truncated"):
        MmapTextStore.open(trunc_path)

    bad_magic = tmp_path / "bad_magic.bin"
    bad_magic.write_bytes(b"BADMAGIC" + raw[8:])
    with pytest.raises(ValueError, match="magic"):
        MmapTextStore.open(bad_magic)

    bad_align = tmp_path / "bad_align.bin"
    bad_align_bytes = bytearray(raw)
    struct.pack_into("<Q", bad_align_bytes, 24, offsets_offset - 8)
    bad_align.write_bytes(bad_align_bytes)
    with pytest.raises(ValueError, match="64-byte aligned"):
        MmapTextStore.open(bad_align)

    bad_sentinel = tmp_path / "bad_sentinel.bin"
    bad_sent_bytes = bytearray(raw)
    struct.pack_into("<Q", bad_sent_bytes, offsets_offset, 1)  # first_off != 0
    bad_sentinel.write_bytes(bad_sent_bytes)
    with pytest.raises(ValueError, match="sentinel"):
        MmapTextStore.open(bad_sentinel)

    bad_interior = tmp_path / "bad_interior.bin"
    bad_int_bytes = bytearray(raw)
    # Set offsets[1] > data_bytes while keeping offsets[0]==0 and offsets[N]==data_bytes
    struct.pack_into("<Q", bad_int_bytes, offsets_offset + 8, data_bytes + 999)
    bad_interior.write_bytes(bad_int_bytes)
    with MmapTextStore.open(bad_interior) as corrupt_store:
        with pytest.raises(ValueError, match="Corrupt MmapTextStore offsets"):
            _ = corrupt_store[0]


class _CountingFakeLayaBackend:
    """Minimal deterministic Laya-compatible test double."""

    def __init__(self, target_phrase: str) -> None:
        self._target_phrase = target_phrase
        self.seen_definitions: list[str] = []

    def encode_items_for_state(
        self,
        state: Any,
        qdefs: Sequence[Mapping[str, Any]],
        *,
        max_len: int | None = None,
        on_truncate: str = "ignore",
    ) -> list[dict[str, Any]]:
        _ = (max_len, on_truncate)
        return [{"state": state, "qdef": dict(qd)} for qd in qdefs]

    def score_noul_batch(self, encoded_items: Sequence[Mapping[str, Any]]) -> list[float]:
        out: list[float] = []
        for item in encoded_items:
            ins = str(item["qdef"]["instructions"])
            self.seen_definitions.append(ins)
            if self._target_phrase in ins:
                out.append(0.95)
            else:
                out.append(0.15)
        return out


def test_hybrid_pipeline_lazy_doc_texts_only_reads_topk(tmp_path: Path) -> None:
    rng = np.random.default_rng(2026)
    n_docs = 250
    dim = 32
    target_doc = 137

    texts = [f"Standard commercial clause boilerplate paragraph {i} with café UTF-8." for i in range(n_docs)]
    texts[target_doc] = "Section 9.4 Quantum Indemnification Override: exclusive remedy upon breach."
    doc_ids = [f"doc_{i // 5}#chunk{i % 5}" for i in range(n_docs)]
    doc_titles = [f"doc_{i // 5}" for i in range(n_docs)]

    vecs = rng.standard_normal((n_docs, dim)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    q_vec = vecs[target_doc].copy()
    # Slightly perturb query so dense puts target near top without trivial r1 bypass
    q_vec = (0.75 * q_vec + 0.25 * vecs[10]).astype(np.float32)
    q_vec /= float(np.linalg.norm(q_vec))

    dense = CompactRetrievalIndex(vecs, mode="fp32", use_neon=False)
    bm25 = BM25Index(texts, cpu_backend="auto")

    store_path = tmp_path / "lazy_250.bin"
    MmapTextStore.write(store_path, texts)

    # Track exact accessed indices via a spy Callable[[int], str]
    accessed_indices: list[int] = []

    def _lazy_resolver(doc_idx: int) -> str:
        accessed_indices.append(doc_idx)
        return texts[doc_idx]

    rerank_k = 8
    query = "Quantum Indemnification Override breach"

    with MmapTextStore.open(store_path) as store:
        pipe_eager = HybridRetrievalPipeline(
            dense_index=dense,
            bm25_index=bm25,
            doc_texts=texts,
            doc_ids=doc_ids,
            doc_titles=doc_titles,
            reranker=_CountingFakeLayaBackend("Quantum Indemnification Override"),
            rerank_top_k=rerank_k,
            neighbor_context_chars=0,
            allow_hybrid_r1_agree_bypass=False,
        )
        pipe_mmap = HybridRetrievalPipeline(
            dense_index=dense,
            bm25_index=bm25,
            doc_texts=store,
            doc_ids=doc_ids,
            doc_titles=doc_titles,
            reranker=_CountingFakeLayaBackend("Quantum Indemnification Override"),
            rerank_top_k=rerank_k,
            neighbor_context_chars=0,
            allow_hybrid_r1_agree_bypass=False,
        )
        pipe_fn = HybridRetrievalPipeline(
            dense_index=dense,
            bm25_index=bm25,
            doc_texts=_lazy_resolver,
            doc_ids=doc_ids,
            doc_titles=doc_titles,
            reranker=_CountingFakeLayaBackend("Quantum Indemnification Override"),
            rerank_top_k=rerank_k,
            neighbor_context_chars=0,
            allow_hybrid_r1_agree_bypass=False,
        )

        # Backward compatibility vs lazy preservation
        assert isinstance(pipe_eager.doc_texts, tuple)
        assert pipe_mmap.doc_texts is store
        assert pipe_fn.doc_texts is _lazy_resolver
        assert accessed_indices == []

        # Non-rerank modes must touch ZERO doc_texts!
        _ = pipe_fn.search(query, q_vec, k=10, mode="hybrid")
        _ = pipe_fn.search(query, q_vec, k=10, mode="bm25")
        _ = pipe_fn.search(query, q_vec, k=10, mode="dense")
        assert accessed_indices == []

        # Rerank mode must touch ONLY the top rerank_k candidates!
        ei, es = pipe_eager.search(query, q_vec, k=10, mode="hybrid_rerank")
        mi, ms = pipe_mmap.search(query, q_vec, k=10, mode="hybrid_rerank")
        fi, fs = pipe_fn.search(query, q_vec, k=10, mode="hybrid_rerank")

        assert len(accessed_indices) == rerank_k
        assert len(set(accessed_indices)) == rerank_k
        assert target_doc in accessed_indices
        assert int(ei[0]) == target_doc
        assert np.array_equal(mi, ei) and np.allclose(ms, es, atol=1e-6)
        assert np.array_equal(fi, ei) and np.allclose(fs, es, atol=1e-6)

        # Neighbor context hydration also stays lazy and exact across all 3 modes
        accessed_nbr: list[int] = []

        def _nbr_resolver(doc_idx: int) -> str:
            accessed_nbr.append(doc_idx)
            return texts[doc_idx]

        pipe_nbr_eager = HybridRetrievalPipeline(
            dense_index=dense,
            bm25_index=bm25,
            doc_texts=texts,
            doc_ids=doc_ids,
            doc_titles=doc_titles,
            reranker=_CountingFakeLayaBackend("Quantum Indemnification Override"),
            rerank_top_k=rerank_k,
            neighbor_context_chars=80,
            allow_hybrid_r1_agree_bypass=False,
        )
        pipe_nbr_mmap = HybridRetrievalPipeline(
            dense_index=dense,
            bm25_index=bm25,
            doc_texts=store,
            doc_ids=doc_ids,
            doc_titles=doc_titles,
            reranker=_CountingFakeLayaBackend("Quantum Indemnification Override"),
            rerank_top_k=rerank_k,
            neighbor_context_chars=80,
            allow_hybrid_r1_agree_bypass=False,
        )
        pipe_nbr_fn = HybridRetrievalPipeline(
            dense_index=dense,
            bm25_index=bm25,
            doc_texts=_nbr_resolver,
            doc_ids=doc_ids,
            doc_titles=doc_titles,
            reranker=_CountingFakeLayaBackend("Quantum Indemnification Override"),
            rerank_top_k=rerank_k,
            neighbor_context_chars=80,
            allow_hybrid_r1_agree_bypass=False,
        )
        he = pipe_nbr_eager.search_detailed(query, q_vec, k=5, mode="hybrid_rerank")
        hm = pipe_nbr_mmap.search_detailed(query, q_vec, k=5, mode="hybrid_rerank")
        hf = pipe_nbr_fn.search_detailed(query, q_vec, k=5, mode="hybrid_rerank")
        assert [h.doc_idx for h in hm] == [h.doc_idx for h in he]
        assert [h.doc_idx for h in hf] == [h.doc_idx for h in he]
        assert [h.score for h in hm] == pytest.approx([h.score for h in he], abs=1e-6)
        assert [h.score for h in hf] == pytest.approx([h.score for h in he], abs=1e-6)
        # Even with prev/next neighbors, at most 3 * rerank_k accesses (vs 250 corpus docs)
        assert 0 < len(accessed_nbr) <= 3 * rerank_k

        # from_corpus preserves MmapTextStore lazily without copying into a tuple
        pipe_fc = HybridRetrievalPipeline.from_corpus(
            store,
            vectors=dense,
            cpu_backend="auto",
        )
        assert pipe_fc.doc_texts is store
        assert len(pipe_fc.doc_ids) == n_docs
        assert pipe_fc.doc_ids[target_doc] == str(target_doc)

    # Sized callable length mismatch raises ValueError cleanly
    class _SizedBadCallable:
        def __len__(self) -> int:
            return n_docs - 1

        def __call__(self, idx: int) -> str:
            return texts[idx]

    with pytest.raises(ValueError, match="doc_texts length"):
        HybridRetrievalPipeline(
            dense_index=dense,
            bm25_index=bm25,
            doc_texts=_SizedBadCallable(),
        )


def test_hybrid_pipeline_lazy_seekable_text_store_inflates_only_topk_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """fs-wjvp: a compressed FSTX0001 store stays lazy and hydrates the same text as eager input."""
    from fast_search.seekable_text import SeekableTextStore, pack_seekable_text_store

    rng = np.random.default_rng(2027)
    n_docs, dim, target_doc, rerank_k = 250, 32, 137, 8
    texts = [f"Standard commercial clause boilerplate paragraph {i} with café UTF-8." for i in range(n_docs)]
    texts[target_doc] = "Section 9.4 Quantum Indemnification Override: exclusive remedy upon breach."
    texts[3] = ""
    vecs = rng.standard_normal((n_docs, dim)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    q_vec = (0.75 * vecs[target_doc] + 0.25 * vecs[10]).astype(np.float32)
    q_vec /= float(np.linalg.norm(q_vec))
    dense = CompactRetrievalIndex(vecs, mode="fp32", use_neon=False)
    bm25 = BM25Index(texts, cpu_backend="auto")
    query = "Quantum Indemnification Override breach"

    store_path = tmp_path / "lazy_250.fstx"
    pack_seekable_text_store(
        texts, store_path, frame_codec="deflate-raw-zdict", dict_trainer="python", frame_checksums=True
    )
    frames_read: list[int] = []
    real_inflate = SeekableTextStore._inflate_frame

    def _counting_inflate(self: SeekableTextStore, frame_idx: int) -> tuple[bytes, int]:
        frames_read.append(int(frame_idx))
        return real_inflate(self, frame_idx)

    monkeypatch.setattr(SeekableTextStore, "_inflate_frame", _counting_inflate)

    def _pipe(doc_texts: Any, neighbor_chars: int) -> HybridRetrievalPipeline:
        return HybridRetrievalPipeline(
            dense_index=dense,
            bm25_index=bm25,
            doc_texts=doc_texts,
            reranker=_CountingFakeLayaBackend("Quantum Indemnification Override"),
            rerank_top_k=rerank_k,
            neighbor_context_chars=neighbor_chars,
            allow_hybrid_r1_agree_bypass=False,
        )

    with SeekableTextStore.open(store_path) as store:
        assert store.docs_per_frame == 8 and len(store) == n_docs
        for neighbor_chars, max_frames in ((0, rerank_k), (80, 3 * rerank_k)):
            eager = _pipe(texts, neighbor_chars)
            lazy = _pipe(store, neighbor_chars)
            assert lazy.doc_texts is store
            frames_read.clear()
            for mode in ("hybrid", "bm25", "dense"):
                lazy.search(query, q_vec, k=10, mode=mode)
            assert frames_read == []
            he = eager.search_detailed(query, q_vec, k=5, mode="hybrid_rerank")
            hl = lazy.search_detailed(query, q_vec, k=5, mode="hybrid_rerank")
            assert [h.doc_idx for h in hl] == [h.doc_idx for h in he]
            assert [h.score for h in hl] == pytest.approx([h.score for h in he], abs=1e-6)
            assert he[0].doc_idx == target_doc
            assert 0 < len(frames_read) <= max_frames < store.num_frames * 2
            # Batched get_docs hydration must inflate every unique touched frame at most once
            # (even when doc_idx and doc_idx +/- 1 neighbor context share the same f8 frame).
            assert len(frames_read) == len(set(frames_read))

        # Also verify unpatched native GIL-free libz batch hydration through HybridRetrievalPipeline
        monkeypatch.undo()
        eager_n = _pipe(texts, 80)
        lazy_n = _pipe(store, 80)
        he_n = eager_n.search_detailed(query, q_vec, k=5, mode="hybrid_rerank")
        hl_n = lazy_n.search_detailed(query, q_vec, k=5, mode="hybrid_rerank")
        assert [h.doc_idx for h in hl_n] == [h.doc_idx for h in he_n]
        assert [h.score for h in hl_n] == pytest.approx([h.score for h in he_n], abs=1e-6)

        monkeypatch.setattr(SeekableTextStore, "_inflate_frame", _counting_inflate)
        frames_read.clear()
        pipe_fc = HybridRetrievalPipeline.from_corpus(store, vectors=dense, cpu_backend="auto")
        assert pipe_fc.doc_texts is store
        # Building BM25 iterates the store once, inflating each frame exactly once.
        assert sorted(frames_read) == list(range(store.num_frames))
        assert pipe_fc.bm25_index.search(query, k=1)[0][0] == bm25.search(query, k=1)[0][0]


def test_mmap_text_store_200k_lookup_latency_and_memory_reduction(tmp_path: Path) -> None:
    """Verify fs-xa2r acceptance criteria: < 100 us top-20 lookup & >= 90% RAM reduction on 200K docs."""
    n_docs = 200_000
    store_path = tmp_path / "corpus_200k.bin"
    payload_pad = "lorem ipsum dolor sit amet consectetur adipiscing elit " * 8  # ~440 bytes

    MmapTextStore.write(
        store_path,
        (f"doc-{i:06d} {payload_pad} tail-{i}" for i in range(n_docs)),
    )

    # 1. Measure median top-20 random lookup latency from MmapTextStore
    rng = np.random.default_rng(2026)
    batches = [rng.integers(0, n_docs, size=20).tolist() for _ in range(100)]
    with MmapTextStore.open(store_path) as store:
        assert len(store) == n_docs
        # Warm up OS page table / interpreter
        for idx in batches[0]:
            s = store[idx]
            assert s.startswith(f"doc-{idx:06d} ")
        timings_us: list[float] = []
        for batch in batches:
            t0 = time.perf_counter()
            out = [store[idx] for idx in batch]
            dt_us = (time.perf_counter() - t0) * 1e6
            assert len(out) == 20
            timings_us.append(dt_us)
    med_us = float(np.median(timings_us))
    assert med_us < 100.0, f"Median top-20 MmapTextStore lookup took {med_us:.1f} us (>= 100 us)"

    # 2. Measure RSS & Python heap delta in clean isolated subprocesses (200K docs)
    probe_script = r"""
import json, resource, sys, tracemalloc
from fast_search.hybrid import MmapTextStore

mode = sys.argv[1]
path = sys.argv[2]
n_docs = int(sys.argv[3])

def _rss_bytes() -> int:
    # macOS ru_maxrss is in bytes; Linux ru_maxrss is in KiB
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(ru) if sys.platform == "darwin" else int(ru) * 1024

rss_before = _rss_bytes()
tracemalloc.start()
if mode == "eager":
    with MmapTextStore.open(path) as st:
        holder = tuple(st[i] for i in range(n_docs))
    sample = [holder[i] for i in range(0, 20)]
else:
    store = MmapTextStore.open(path)
    sample = [store[i * 9973 % n_docs] for i in range(20)]
cur_py, peak_py = tracemalloc.get_traced_memory()
tracemalloc.stop()
rss_after = _rss_bytes()
if mode != "eager":
    store.close()
print(json.dumps({
    "mode": mode,
    "n_sample": len(sample),
    "cur_py": cur_py,
    "peak_py": peak_py,
    "rss_delta": max(0, rss_after - rss_before),
}))
"""
    env = dict(os.environ)
    env["FAST_SILICON_CPU_ONLY"] = "1"
    eager_proc = subprocess.run(
        [sys.executable, "-c", probe_script, "eager", str(store_path), str(n_docs)],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    lazy_proc = subprocess.run(
        [sys.executable, "-c", probe_script, "lazy", str(store_path), str(n_docs)],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    eager_stats = json.loads(eager_proc.stdout.strip())
    lazy_stats = json.loads(lazy_proc.stdout.strip())

    # Eager 200K x ~460B strings should be ~100+ MB Python heap; lazy should be < 1 MB!
    assert eager_stats["cur_py"] > 80 * 1024 * 1024
    py_reduction = 1.0 - (lazy_stats["cur_py"] / eager_stats["cur_py"])
    rss_reduction = 1.0 - (lazy_stats["rss_delta"] / max(1, eager_stats["rss_delta"]))
    assert py_reduction >= 0.99, (
        f"Expected >= 99% Python text heap reduction, got {py_reduction * 100:.2f}% "
        f"(eager={eager_stats['cur_py']}, lazy={lazy_stats['cur_py']})"
    )
    assert rss_reduction >= 0.90, (
        f"Expected >= 90% RSS reduction on 200K docs, got {rss_reduction * 100:.2f}% "
        f"(eager_rss_delta={eager_stats['rss_delta']}, lazy_rss_delta={lazy_stats['rss_delta']})"
    )
