"""CPU kernel cluster checks: PQ4D boundary-band polish (`fs-nund`) and SME2 INT8 top-k (`fs-oldz`)."""

from __future__ import annotations

import ctypes

import numpy as np
import pytest

from fast_search.backends.cpu import (
    _as_pq4d_codes_u8,
    _int8_sme2_auto_default,
    detect_cpu_isa,
    get_cpu_retrieval_lib,
    pack_allow_bitset,
    pack_pq4d_c16_fastscan_blocks,
    pq4d_c16_topk_dense_fastscan,
    search_int8_topk,
    set_int8_sme2_enabled,
)
from fast_search import vpack as vpack_mod
from fast_search.vpack import CompressedVPackIndex


def _bits(x: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)


def _assert_same(a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray]) -> None:
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(_bits(a[1]), _bits(b[1]))


def _pq4d_exhaustive_fp32_oracle(
    q_c_rot: np.ndarray,
    q_const: np.ndarray,
    codebook: np.ndarray,
    raw_codes: np.ndarray,
    scale_bias: np.ndarray | None,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Independent exhaustive FP32 PQ4D exact-score oracle over ALL N rows (no FastScan shortlist)."""
    qr = np.ascontiguousarray(q_c_rot, dtype=np.float32)
    if qr.ndim == 1:
        qr = qr[None, :]
    qc = np.ascontiguousarray(np.atleast_1d(q_const), dtype=np.float32)
    cb = np.ascontiguousarray(codebook, dtype=np.float32)
    codes_u8 = _as_pq4d_codes_u8(raw_codes)
    n_q, dim = qr.shape
    n_vecs = int(codes_u8.shape[0])
    n_groups = dim // 4
    nibbles = np.empty((n_vecs, n_groups), dtype=np.uint8)
    nibbles[:, 0::2] = codes_u8 & np.uint8(0x0F)
    nibbles[:, 1::2] = (codes_u8 >> np.uint8(4)) & np.uint8(0x0F)

    has_sb = scale_bias is not None
    cb_hn2 = np.zeros(16, dtype=np.float32) if has_sb else (0.5 * np.sum(cb * cb, axis=1)).astype(np.float32)
    if has_sb:
        sb_f32 = np.ascontiguousarray(scale_bias, dtype=np.float16).astype(np.float32)
        d_scale = sb_f32[:, 0]
        d_bias = sb_f32[:, 1]
        valid_sb = np.isfinite(d_scale) & np.isfinite(d_bias)
    else:
        d_scale = None
        d_bias = None
        valid_sb = np.ones(n_vecs, dtype=np.bool_)

    eff_k = min(int(k), n_vecs)
    out_ids = np.full((n_q, k), -1, dtype=np.int32)
    out_sc = np.full((n_q, k), -1e30, dtype=np.float32)
    g_idx = np.arange(n_groups, dtype=np.int64)[None, :]
    doc_ids = np.arange(n_vecs, dtype=np.int32)

    for qi in range(n_q):
        q_row = qr[qi]
        if not np.all(np.isfinite(q_row)) or not np.isfinite(qc[qi]):
            continue
        q_blocks = q_row.reshape(n_groups, 4)
        lut = q_blocks @ cb.T - cb_hn2[None, :]  # [G, 16] float32
        raw = np.sum(lut[g_idx, nibbles], axis=1, dtype=np.float64).astype(np.float32)
        if has_sb:
            assert d_scale is not None and d_bias is not None
            sc = np.where(d_bias > 0.0, np.float32(0.0), (raw * d_scale + d_bias + qc[qi]).astype(np.float32))
            sc = np.where(valid_sb, sc, np.float32(np.nan))
        else:
            sc = (raw + qc[qi]).astype(np.float32)
        valid = np.flatnonzero(np.isfinite(sc))
        if valid.size == 0:
            continue
        take = min(eff_k, int(valid.size))
        v_ids = doc_ids[valid]
        v_sc = sc[valid]
        order = np.lexsort((v_ids, -v_sc))[:take]
        out_ids[qi, :take] = v_ids[order]
        out_sc[qi, :take] = v_sc[order]
    return out_ids, out_sc


@pytest.fixture(scope="module")
def pq4d_case() -> dict:
    rng = np.random.default_rng(2026)
    n, dim, q = 20011, 256, 17
    codes = rng.integers(0, 2**32, (n, dim // 32), dtype=np.uint32)
    codes[100:140] = codes[0:40]  # exact duplicates force score ties broken by id
    sb = np.column_stack((rng.uniform(0.8, 1.2, n), rng.uniform(-0.6, -0.4, n))).astype(np.float16)
    sb[100:140] = sb[0:40]
    sb[7] = (1.0, 0.5)  # positive bias scores exactly zero on both paths
    sb[9] = (np.nan, -0.5)  # NaN rows never enter the shortlist
    queries = rng.standard_normal((q, dim)).astype(np.float32)
    return dict(
        queries=queries,
        const=rng.standard_normal(q).astype(np.float32),
        book=rng.standard_normal((16, 4)).astype(np.float32),
        blocks=pack_pq4d_c16_fastscan_blocks(codes),
        codes=codes,
        sb=sb,
        n=n,
    )


def _pq(case: dict, q: slice, *, sb: bool = True, **kw) -> tuple[np.ndarray, np.ndarray]:
    args = dict(num_vectors=case["n"], raw_codes=case["codes"], max_threads=4)
    args.update(kw)
    return pq4d_c16_topk_dense_fastscan(case["queries"][q], case["const"][q], case["book"], case["blocks"],
                                        case["sb"] if sb else None, **args)


def _band_raw(case: dict, q: slice, k: int, z: float, exact_top: bool, *, lut_bits: int = 6,
              polish_extra: int = 48, sb: bool = True, raw: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Call the native band export directly to read per-query FP32 rescore counts."""
    _, lib = get_cpu_retrieval_lib()
    if lib is None:
        pytest.skip("native retrieval library unavailable")
    qr = np.ascontiguousarray(case["queries"][q], dtype=np.float32)
    qc = np.ascontiguousarray(case["const"][q], dtype=np.float32)
    raw_u8 = _as_pq4d_codes_u8(case["codes"]) if raw else None
    sbu = np.ascontiguousarray(case["sb"], dtype=np.float16).view(np.uint16) if sb else None
    n_q, dim = qr.shape
    ids = np.empty((n_q, k), dtype=np.int32)
    scores = np.empty((n_q, k), dtype=np.float32)
    polished = np.zeros(n_q, dtype=np.int32)
    lib.fast_cpu_pq4d_c16_topk_band_filtered(
        qr.ctypes.data, qc.ctypes.data, case["book"].ctypes.data, case["blocks"].ctypes.data,
        raw_u8.ctypes.data if raw else None, sbu.ctypes.data if sb else None,
        n_q, case["n"], dim, k, lut_bits, polish_extra, 4, None, 0, None, 0, float(z), 1 if exact_top else 0,
        ids.ctypes.data, scores.ctypes.data, polished.ctypes.data)
    return ids, scores, polished


def _exact_scores(case: dict, q: slice, *, sb: bool = True) -> list[dict[int, int]]:
    """FP32 rescoring of every row (full polish) as id -> float32 bit pattern per query."""
    n = case["n"]
    ids, scores = _pq(case, q, sb=sb, k=n, polish_extra=n)
    return [{int(i): int(b) for i, b in zip(r_i, _bits(r_s)) if i >= 0} for r_i, r_s in zip(ids, scores)]


@pytest.mark.parametrize("k", [1, 10, 64, 128])
@pytest.mark.parametrize("width", [1, 4, 16, 17])
def test_band_polish_matches_full_polish(pq4d_case: dict, k: int, width: int) -> None:
    stock = _pq(pq4d_case, slice(0, width), k=k)
    band = _pq(pq4d_case, slice(0, width), k=k, band_z=3.5)
    _assert_same(stock, band)
    # Mode 3 keeps the certified set but may leave FastScan scores on safe rows.
    mode3 = _pq(pq4d_case, slice(0, width), k=k, band_z=3.5, band_exact_top_scores=False)
    for r in range(width):
        assert set(mode3[0][r].tolist()) == set(stock[0][r].tolist())


def test_band_polish_with_filters_and_single_thread(pq4d_case: dict) -> None:
    n = pq4d_case["n"]
    allow = pack_allow_bitset(np.arange(0, n, 3), n)
    blocks = np.arange(0, (n + 31) // 32, 2, dtype=np.int32)
    for kw in (dict(allow_bitset=allow), dict(block_ids=blocks), dict(allow_bitset=allow, block_ids=blocks), dict(max_threads=1)):
        _assert_same(_pq(pq4d_case, slice(0, 8), k=32, **kw), _pq(pq4d_case, slice(0, 8), k=32, band_z=3.5, **kw))


def test_band_polish_edges(pq4d_case: dict) -> None:
    # A huge band rescores everything; tiny corpora and disabled polish never enter the band.
    _assert_same(_pq(pq4d_case, slice(0, 5), k=50), _pq(pq4d_case, slice(0, 5), k=50, band_z=1e6))
    _assert_same(_pq(pq4d_case, slice(0, 5), k=10, polish_extra=0), _pq(pq4d_case, slice(0, 5), k=10, polish_extra=0, band_z=3.5))
    small = dict(pq4d_case, n=40, codes=pq4d_case["codes"][:40], sb=pq4d_case["sb"][:40],
                 blocks=pack_pq4d_c16_fastscan_blocks(pq4d_case["codes"][:40]))
    _assert_same(_pq(small, slice(0, 3), k=64), _pq(small, slice(0, 3), k=64, band_z=3.5))
    bad = dict(pq4d_case, queries=np.full_like(pq4d_case["queries"], np.nan))
    _assert_same(_pq(bad, slice(0, 2), k=10), _pq(bad, slice(0, 2), k=10, band_z=3.5))
    for z in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="band_z"):
            _pq(pq4d_case, slice(0, 1), k=10, band_z=z)


def test_band_polish_rescoring_is_non_vacuous(pq4d_case: dict) -> None:
    for k in (10, 128):
        eff_over = k + 48
        _, _, exact_top = _band_raw(pq4d_case, slice(0, 17), k, 3.5, True)
        _, _, mode3 = _band_raw(pq4d_case, slice(0, 17), k, 3.5, False)
        assert np.all(exact_top >= k) and np.all(exact_top <= eff_over)
        assert int(exact_top.sum()) < 17 * eff_over  # the band skips work
        assert int(mode3.sum()) < int(exact_top.sum())  # Mode 3 skips certified top rows too


@pytest.mark.parametrize("z", [1e-44, 0.05, 0.25, 3.5])
def test_band_exact_top_scores_are_fp32_for_any_band_width(pq4d_case: dict, z: float) -> None:
    # Tiny z underflows the half-width to zero; exact-top must still rescore every returned row.
    exact = _exact_scores(pq4d_case, slice(0, 6))
    for k in (10, 64):
        ids, scores, polished = _band_raw(pq4d_case, slice(0, 6), k, z, True)
        assert np.all(polished >= k)
        for r in range(6):
            assert [exact[r][int(i)] for i in ids[r]] == _bits(scores[r]).tolist()
            order = np.lexsort((ids[r], -scores[r]))
            np.testing.assert_array_equal(order, np.arange(k))


def test_band_expansion_path_runs_and_stays_exact(pq4d_case: dict) -> None:
    # With a zero-width band only the k-th row is rescored up front, so any count above k comes from
    # the certificate failing and the expansion loop rescoring rows that cross the threshold.
    k = 10
    exact = _exact_scores(pq4d_case, slice(0, 17))
    ids, scores, polished = _band_raw(pq4d_case, slice(0, 17), k, 1e-44, True)
    assert np.any(polished > k)
    for r in range(17):
        assert [exact[r][int(i)] for i in ids[r]] == _bits(scores[r]).tolist()


@pytest.mark.parametrize("lut_bits", [6, 7, 8])
@pytest.mark.parametrize(("sb", "raw"), [(True, True), (True, False), (False, True), (False, False)])
def test_band_polish_modes_match_full_polish(pq4d_case: dict, lut_bits: int, sb: bool, raw: bool) -> None:
    kw = dict(k=32, lut_bits=lut_bits)
    if not raw:
        kw["raw_codes"] = None
    stock = _pq(pq4d_case, slice(0, 9), sb=sb, **kw)
    _assert_same(stock, _pq(pq4d_case, slice(0, 9), sb=sb, band_z=3.5, **kw))
    ids, scores, _ = _band_raw(pq4d_case, slice(0, 9), 32, 3.5, True, lut_bits=lut_bits, sb=sb, raw=raw)
    _assert_same(stock, (ids, scores))


def _pack_nibbles_to_u32(nibbles: np.ndarray) -> np.ndarray:
    """Pack [N, G] 4-bit codes (G divisible by 8) into [N, G // 8] uint32 raw_codes."""
    n, g = nibbles.shape
    assert g % 8 == 0
    raw_u8 = (nibbles[:, 0::2] & np.uint8(0x0F)) | ((nibbles[:, 1::2] & np.uint8(0x0F)) << np.uint8(4))
    return np.ascontiguousarray(raw_u8, dtype=np.uint8).view(np.uint32).reshape(n, g // 8)


def test_band_polish_revalidates_membership_counterexample_k10() -> None:
    # P0-2 deterministic 11-doc K=10 counterexample (64 groups, 6-bit LUT, z=3.5, unit scale, zero bias):
    # Repeated per-group LUT entries [0, 0.625, 1, 63] yield lut_scale = 1.0 and hw = 3.5*sqrt(64/12) = 8.083.
    # Docs 0..7 score 64 (approx and exact); remaining three have approx [48, 32, 31] and exact [30, 32, 31]
    # (48 copies of 0.625 -> approx 48, exact 30; 32 copies of 1 -> 32; 31 copies of 1 -> 31).
    # Without membership revalidation after polishing safe-top doc 8 (48 -> 30), the fast path returned 30
    # while discarding already-polished doc 10 (31).
    n, g, dim, k = 11, 64, 256, 10
    book = np.zeros((16, 4), dtype=np.float32)
    book[0, 0] = 0.0
    book[1, 0] = 0.625  # rounds to u8=1 (+0.375 error/group)
    book[2, 0] = 1.0
    book[3, 0] = 63.0   # sets max_span=63 so 6-bit lut_scale=63/63=1.0 exactly

    nibbles = np.zeros((n, g), dtype=np.uint8)
    nibbles[:8, :] = 2         # 64 copies of 1.0 -> approx=64, exact=64
    nibbles[8, :48] = 1        # 48 copies of 0.625 -> approx=48, exact=30
    nibbles[9, :32] = 2        # 32 copies of 1.0 -> approx=32, exact=32
    nibbles[10, :31] = 2       # 31 copies of 1.0 -> approx=31, exact=31
    codes = _pack_nibbles_to_u32(nibbles)
    blocks = pack_pq4d_c16_fastscan_blocks(codes)
    sb = np.column_stack((np.ones(n, dtype=np.float16), np.zeros(n, dtype=np.float16)))
    q = np.zeros((1, dim), dtype=np.float32)
    q[0, 0::4] = 1.0
    q_const = np.zeros((1,), dtype=np.float32)

    # Confirm the approximate FastScan scores match [64 x 8, 48, 32, 31] as specified.
    approx_ids, approx_sc = pq4d_c16_topk_dense_fastscan(
        q, q_const, book, blocks, sb, num_vectors=n, k=n, raw_codes=codes, lut_bits=6, polish_extra=0, max_threads=1
    )
    approx_by_id = {int(i): float(s) for i, s in zip(approx_ids[0], approx_sc[0])}
    assert [approx_by_id[i] for i in (8, 9, 10)] == [48.0, 32.0, 31.0]

    oracle = _pq4d_exhaustive_fp32_oracle(q, q_const, book, codes, sb, k=k)
    stock = pq4d_c16_topk_dense_fastscan(
        q, q_const, book, blocks, sb, num_vectors=n, k=k, raw_codes=codes, lut_bits=6, polish_extra=1, max_threads=1
    )
    band = pq4d_c16_topk_dense_fastscan(
        q, q_const, book, blocks, sb, num_vectors=n, k=k, raw_codes=codes, lut_bits=6, polish_extra=1, max_threads=1,
        band_z=3.5, band_exact_top_scores=True,
    )
    _assert_same(oracle, stock)
    _assert_same(oracle, band)
    assert 8 not in band[0][0].tolist()
    assert band[0][0].tolist() == [0, 1, 2, 3, 4, 5, 6, 7, 9, 10]
    assert band[1][0].tolist() == [64.0] * 8 + [32.0, 31.0]


def test_band_polish_revalidation_wakes_newly_crossing_safe_bot() -> None:
    # Extended P0-2 negative control: two deceptive safe-top docs drop below the cutoff on exact polish,
    # lowering tau enough that a previously certified safe-bot doc now crosses tau and must be rescued.
    n, g, dim, k = 12, 64, 256, 10
    book = np.zeros((16, 4), dtype=np.float32)
    book[0, 0] = 0.0
    book[1, 0] = 0.625   # rounds to 1 (exact 0.625)
    book[2, 0] = 1.0
    book[3, 0] = 63.0    # lut_scale = 1.0, hw = 8.083
    book[4, 0] = 1.4375  # rounds to 1 (exact 1.4375, negative rounding bias)

    nibbles = np.zeros((n, g), dtype=np.uint8)
    nibbles[:7, :] = 2          # 7 docs scoring 64 (approx=64, exact=64)
    nibbles[7, :48] = 1         # deceptive safe-top: approx=48, exact=30
    nibbles[8, :47] = 1         # deceptive safe-top: approx=47, exact=29.375
    nibbles[9, :32] = 2         # band cutoff: approx=32, exact=32
    nibbles[10, :31] = 2        # band tail: approx=31, exact=31
    nibbles[11, :22] = 4        # safe-bot at tau=32 (22 + 8.083 = 30.083 < 32), exact=31.625!
    codes = _pack_nibbles_to_u32(nibbles)
    blocks = pack_pq4d_c16_fastscan_blocks(codes)
    sb = np.column_stack((np.ones(n, dtype=np.float16), np.zeros(n, dtype=np.float16)))
    q = np.zeros((1, dim), dtype=np.float32)
    q[0, 0::4] = 1.0
    q_const = np.zeros((1,), dtype=np.float32)

    oracle = _pq4d_exhaustive_fp32_oracle(q, q_const, book, codes, sb, k=k)
    band = pq4d_c16_topk_dense_fastscan(
        q, q_const, book, blocks, sb, num_vectors=n, k=k, raw_codes=codes, lut_bits=6, polish_extra=2, max_threads=1,
        band_z=3.5, band_exact_top_scores=True,
    )
    _assert_same(oracle, band)
    assert 11 in band[0][0].tolist()
    assert 7 not in band[0][0].tolist() and 8 not in band[0][0].tolist()


def test_band_polish_exhaustive_fp32_oracle_control() -> None:
    # P1-1: Independent exhaustive FP32 PQ4D exact-score control (over ALL N rows, not a shortlist).
    # Exercises clustered tight scores + zero-norm sentinel to verify direct exact-top K=10 and Mode-3 K=128.
    rng = np.random.default_rng(77123)
    n, dim, n_q = 2048, 256, 32
    codes = rng.integers(0, 2**32, (n, dim // 32), dtype=np.uint32)
    sb = np.column_stack((rng.uniform(0.85, 1.15, n), rng.uniform(-0.55, -0.35, n))).astype(np.float16)
    sb[0] = (0.0, 1.0)  # zero-norm sentinel -> exact 0.0
    book = rng.standard_normal((16, 4)).astype(np.float32)
    blocks = pack_pq4d_c16_fastscan_blocks(codes)
    queries = rng.standard_normal((n_q, dim)).astype(np.float32)
    q_const = np.full(n_q, 0.72, dtype=np.float32)
    case = dict(queries=queries, const=q_const, book=book, blocks=blocks, codes=codes, sb=sb, n=n)

    oracle10_ids, oracle10_sc = _pq4d_exhaustive_fp32_oracle(queries, q_const, book, codes, sb, k=10)
    stock10 = _pq(case, slice(0, n_q), k=10, polish_extra=48)
    band10 = _pq(case, slice(0, n_q), k=10, polish_extra=48, band_z=3.5, band_exact_top_scores=True)
    _assert_same(stock10, band10)
    # Direct K=10 must match the independent exhaustive FP32 oracle across every query
    # (within ~1-2 FP32 ULPs from 4-lane FP32 vs FP64 summation order).
    np.testing.assert_array_equal(band10[0], oracle10_ids)
    np.testing.assert_allclose(band10[1], oracle10_sc, rtol=1e-6, atol=1e-5)

    # Mode-3 R128 must match stock candidate set, retain 100% of exhaustive FP32 top-10 winners,
    # and skip the majority of FP32 polish calls.
    stock128 = _pq(case, slice(0, n_q), k=128, polish_extra=48)
    m3_ids, _, m3_pol = _band_raw(case, slice(0, n_q), 128, 3.5, False, polish_extra=48)
    for r in range(n_q):
        assert set(m3_ids[r].tolist()) == set(stock128[0][r].tolist())
        assert set(oracle10_ids[r].tolist()).issubset(set(m3_ids[r].tolist()))
    assert float(m3_pol.mean()) < 0.5 * (128 + 48)


@pytest.mark.parametrize("polish_extra", [24, 48])
def test_band_polish_r384_4097x384_regression(monkeypatch, polish_extra: int) -> None:
    # P1-1: Specified 4,097-row, 384-dimensional R384 regression (.tickets/fs-nund.md:63).
    # Separately validates (a) exact band-vs-stock parity on Stage-1 R=384 and E2E Packed10 top-10,
    # and (b) Stage-1 overlap + top-10 retention vs an independent exhaustive FP32 PQ4D oracle over
    # all 4,097 rows. (Separate from the held-out MS MARCO 1M R128 q154/row 88396 shortlist miss,
    # where stock pe=48, band, and Mode-3 all agree with stock while missing exact rank-10 row 88396.)
    rng = np.random.default_rng(4097384)
    n, dim, n_q, r_top = 4097, 384, 16, 384
    # Clustered 384D unit-norm corpus (like bge-small in serve.py --web-search) so top-384 has
    # realistic cosine separation while the R=384 cutoff sits inside a dense semantic neighborhood.
    centroids = rng.standard_normal((24, dim)).astype(np.float32)
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)
    cluster_ids = rng.integers(0, len(centroids), size=n)
    docs = centroids[cluster_ids] + 0.55 * rng.standard_normal((n, dim)).astype(np.float32)
    docs /= np.linalg.norm(docs, axis=1, keepdims=True)
    queries = centroids[:n_q] + 0.30 * rng.standard_normal((n_q, dim)).astype(np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)

    idx = CompressedVPackIndex.build(docs, codec="pq4d_c16", rerank_precision="packed10", use_metal=False)
    captured: list[tuple] = []
    stock_fn = vpack_mod.pq4d_c16_topk_dense_fastscan

    def _capture_stage1(q_rot, q_const, cb, blocks, sb, **kw):
        captured.append((q_rot.copy(), np.atleast_1d(q_const).copy(), cb, blocks, sb, dict(kw)))
        return stock_fn(q_rot, q_const, cb, blocks, sb, **dict(kw, polish_extra=polish_extra))

    monkeypatch.setattr(vpack_mod, "pq4d_c16_topk_dense_fastscan", _capture_stage1)
    e2e_stock = idx.search_dense(queries, k=10, rerank_top_r=r_top, use_metal=False, max_threads=4)
    assert len(captured) == 1
    q_rot, q_const, cb, blocks, sb, cap_kw = captured[0]
    assert cap_kw["k"] == r_top and cap_kw["num_vectors"] == n
    case = dict(
        queries=np.ascontiguousarray(q_rot, dtype=np.float32),
        const=np.ascontiguousarray(q_const, dtype=np.float32),
        book=np.ascontiguousarray(cb, dtype=np.float32),
        blocks=blocks,
        codes=cap_kw["raw_codes"],
        sb=sb,
        n=n,
    )

    # 1. Exhaustive FP32 PQ4D exact-score oracle over all 4,097 rows.
    oracle_r384_ids, oracle_r384_sc = _pq4d_exhaustive_fp32_oracle(
        case["queries"], case["const"], case["book"], case["codes"], case["sb"], k=r_top
    )
    # 2. Stock, band exact-top, and Mode-3 at Stage-1 R=384.
    stock_ids, stock_sc = _pq(case, slice(0, n_q), k=r_top, polish_extra=polish_extra)
    band_ids, band_sc, band_pol = _band_raw(case, slice(0, n_q), r_top, 3.5, True, polish_extra=polish_extra)
    mode3_ids, _, mode3_pol = _band_raw(case, slice(0, n_q), r_top, 3.5, False, polish_extra=polish_extra)

    # 3. E2E Packed10 top-10 with band exact-top and Mode-3 must match stock bit-for-bit.
    monkeypatch.setattr(
        vpack_mod,
        "pq4d_c16_topk_dense_fastscan",
        lambda *a, **kw: stock_fn(*a, **dict(kw, polish_extra=polish_extra, band_z=3.5, band_exact_top_scores=True)),
    )
    e2e_band = idx.search_dense(queries, k=10, rerank_top_r=r_top, use_metal=False, max_threads=4)
    monkeypatch.setattr(
        vpack_mod,
        "pq4d_c16_topk_dense_fastscan",
        lambda *a, **kw: stock_fn(*a, **dict(kw, polish_extra=polish_extra, band_z=3.5, band_exact_top_scores=False)),
    )
    e2e_mode3 = idx.search_dense(queries, k=10, rerank_top_r=r_top, use_metal=False, max_threads=4)
    _assert_same(e2e_stock, e2e_band)
    _assert_same(e2e_stock, e2e_mode3)

    # Band parity vs stock at Stage-1 R=384: bit-exact IDs/scores for exact-top, exact set for Mode-3.
    _assert_same((stock_ids, stock_sc), (band_ids, band_sc))
    assert int(mode3_pol.sum()) < int(band_pol.sum()) <= n_q * (r_top + polish_extra)
    assert int(mode3_pol.sum()) < int(0.6 * n_q * (r_top + polish_extra))
    for r in range(n_q):
        assert set(mode3_ids[r].tolist()) == set(stock_ids[r].tolist())
        # Exhaustive FP32 ranking controls tracked separately from stock parity:
        # Stage-1 top-384 overlap vs exhaustive FP32 stays tight (any FastScan shortlist boundary diff
        # is shared identically by stock and band), and top-10 winners are preserved 10/10.
        stock_overlap = len(set(oracle_r384_ids[r].tolist()) & set(stock_ids[r].tolist()))
        band_overlap = len(set(oracle_r384_ids[r].tolist()) & set(band_ids[r].tolist()))
        mode3_overlap = len(set(oracle_r384_ids[r].tolist()) & set(mode3_ids[r].tolist()))
        assert band_overlap == stock_overlap and mode3_overlap == stock_overlap
        assert band_overlap >= (r_top - 10 if polish_extra <= 24 else r_top - 4)
        assert set(oracle_r384_ids[r, :10].tolist()).issubset(set(band_ids[r].tolist()))
        assert set(oracle_r384_ids[r, :10].tolist()).issubset(set(mode3_ids[r].tolist()))
        np.testing.assert_array_equal(band_ids[r, :10], oracle_r384_ids[r, :10])
        np.testing.assert_allclose(band_sc[r, :10], oracle_r384_sc[r, :10], rtol=1e-6, atol=1e-5)


def _int8_case(rng: np.random.Generator, n: int, dim: int, q: int) -> tuple[np.ndarray, ...]:
    docs = rng.integers(-127, 128, (n, dim), dtype=np.int16).astype(np.int8)
    docs[0] = -128  # largest magnitude products
    docs[5] = 0
    docs[6] = docs[2]  # tie broken by id
    queries = rng.integers(-127, 128, (q, dim), dtype=np.int16).astype(np.int8)
    queries[0] = -128
    d_sc = rng.uniform(0.002, 0.02, n).astype(np.float16)
    d_sc[3] = 0
    d_sc[4] = np.nan
    q_sc = rng.uniform(0.002, 0.02, q).astype(np.float16)
    return queries, q_sc, docs, d_sc


@pytest.fixture()
def sme2_restore():
    _, lib = get_cpu_retrieval_lib()
    was_active = bool(lib is not None and hasattr(lib, "fast_cpu_sme_int8_dots_active") and lib.fast_cpu_sme_int8_dots_active())
    yield
    set_int8_sme2_enabled(was_active)


def test_isa_reports_sme2_and_sme2p1_flags() -> None:
    isa = detect_cpu_isa()
    assert isinstance(isa.get("arm_sme2"), bool)
    assert isinstance(isa.get("arm_sme2p1"), bool)


def test_sme2_auto_default_gating_policy(monkeypatch) -> None:
    # P1-2: Auto-default promotion is gated conservatively on Apple10+ (FEAT_SME2 + FEAT_SME2p1,
    # verified on M5 with paired_valid=True), while M4/Apple9 (FEAT_SME2 without FEAT_SME2p1)
    # stays opt-in via FAST_SEARCH_ENABLE_SME2=1 or set_int8_sme2_enabled(True) until qualified.
    monkeypatch.delenv("FAST_SEARCH_DISABLE_SME2", raising=False)
    monkeypatch.delenv("FAST_SEARCH_ENABLE_SME2", raising=False)
    m5_isa = {"arm_sme2": True, "arm_sme2p1": True}
    m4_isa = {"arm_sme2": True, "arm_sme2p1": False}
    no_sme = {"arm_sme2": False, "arm_sme2p1": False}
    assert _int8_sme2_auto_default(m5_isa) is True
    assert _int8_sme2_auto_default(m4_isa) is False
    assert _int8_sme2_auto_default(no_sme) is False

    monkeypatch.setenv("FAST_SEARCH_ENABLE_SME2", "1")
    assert _int8_sme2_auto_default(m4_isa) is True
    assert _int8_sme2_auto_default(no_sme) is False

    monkeypatch.setenv("FAST_SEARCH_DISABLE_SME2", "1")
    assert _int8_sme2_auto_default(m5_isa) is False
    assert _int8_sme2_auto_default(m4_isa) is False


def test_sme2_live_default_matches_qualification_policy() -> None:
    backend, lib = get_cpu_retrieval_lib()
    if lib is None or not hasattr(lib, "fast_cpu_sme_int8_dots_active"):
        pytest.skip("native retrieval library unavailable")
    if backend != "neon":
        assert lib.fast_cpu_sme_int8_dots_active() == 0
        return
    expected = _int8_sme2_auto_default(detect_cpu_isa())
    assert bool(lib.fast_cpu_sme_int8_dots_active()) is expected


@pytest.mark.parametrize("dim", [131068, 131072])
@pytest.mark.parametrize("q", [1, 8])
def test_int8_topk_no_int32_overflow_at_boundary_dims(sme2_restore, dim: int, q: int) -> None:
    # P0-1 regression: at D=131068, D*(-128)^2 = 2,147,418,112 <= INT32_MAX (max safe SME2 dim).
    # At D=131072, D*(-128)^2 = 2,147,483,648 = 2^31 overflows signed int32 to -2^31, which used
    # to rank the competing zero document above the true all-(-128) winner.
    n, k = 4, 4
    queries = np.full((q, dim), -128, dtype=np.int8)
    docs = np.zeros((n, dim), dtype=np.int8)
    docs[0] = 0          # competing zero document (score 0.0)
    docs[1] = -128       # true winner: exact dot = dim * 16384 (2,147,418,112 or 2,147,483,648)
    docs[2] = 127        # large negative dot = -dim * 16256
    docs[3] = -64        # mid positive dot = dim * 8192
    q_sc = np.ones((q,), dtype=np.float16)
    d_sc = np.ones((n,), dtype=np.float16)

    # Independent exact INT64 oracle.
    dots_i64 = queries.astype(np.int64) @ docs.astype(np.int64).T
    expected_sc = dots_i64.astype(np.float32) * (q_sc.astype(np.float32)[:, None] * d_sc.astype(np.float32)[None, :])
    expected_ids = np.empty((q, k), dtype=np.int32)
    expected_scores = np.empty((q, k), dtype=np.float32)
    doc_ids = np.arange(n, dtype=np.int32)
    for qi in range(q):
        order = np.lexsort((doc_ids, -expected_sc[qi]))[:k]
        expected_ids[qi] = doc_ids[order]
        expected_scores[qi] = expected_sc[qi, order]
    oracle = (expected_ids, expected_scores)
    assert expected_ids[0, 0] == 1  # all-(-128) doc MUST beat zero doc 0
    assert float(expected_scores[0, 0]) == float(dim * 16384)

    # Verify with SME2 explicitly enabled (hits SME2 at D=131068, Q=8; guarded fallback at D=131072).
    if detect_cpu_isa().get("arm_sme2"):
        assert set_int8_sme2_enabled(True) is True
        _assert_same(oracle, search_int8_topk(queries, q_sc, docs, d_sc, k=k, max_threads=2))
    # Verify with SME2 disabled (NEON chunked int64), portable_cpp, and numpy fallback.
    set_int8_sme2_enabled(False)
    _assert_same(oracle, search_int8_topk(queries, q_sc, docs, d_sc, k=k, max_threads=2))
    for backend in ("portable_cpp", "numpy"):
        _assert_same(oracle, search_int8_topk(queries, q_sc, docs, d_sc, k=k, max_threads=2, cpu_backend=backend))
    if detect_cpu_isa().get("arm_i8mm"):
        _assert_same(oracle, search_int8_topk(queries, q_sc, docs, d_sc, k=k, max_threads=2, cpu_backend="neon_i8mm"))


@pytest.mark.parametrize(("n", "dim"), [(1000, 64), (4099, 1000), (2051, 1028), (33, 8192)])
@pytest.mark.parametrize("q", [8, 9, 16, 17, 33])
def test_sme2_int8_topk_matches_neon(sme2_restore, n: int, dim: int, q: int) -> None:
    if not set_int8_sme2_enabled(True):
        pytest.skip("host has no SME2 INT8 kernel")
    rng = np.random.default_rng(n * 31 + dim + q)
    queries, q_sc, docs, d_sc = _int8_case(rng, n, dim, q)
    for k in (1, 10, 50):
        sme = search_int8_topk(queries, q_sc, docs, d_sc, k=k, max_threads=4)
        assert set_int8_sme2_enabled(False) is False
        neon = search_int8_topk(queries, q_sc, docs, d_sc, k=k, max_threads=4)
        assert set_int8_sme2_enabled(True) is True
        _assert_same(sme, neon)
    dots = queries.astype(np.int64) @ docs.astype(np.int64).T
    assert int(np.abs(dots).max()) < 2**31


def test_sme2_dispatch_keeps_neon_for_small_batches_filters_and_odd_dims(sme2_restore) -> None:
    set_int8_sme2_enabled(True)
    rng = np.random.default_rng(7)
    queries, q_sc, docs, d_sc = _int8_case(rng, 3001, 1022, 12)  # D % 4 != 0 stays on NEON
    allow = pack_allow_bitset(np.arange(0, 3001, 2), 3001)
    for kw in (dict(), dict(allow_bitset=allow)):
        a = search_int8_topk(queries, q_sc, docs, d_sc, k=10, max_threads=4, **kw)
        set_int8_sme2_enabled(False)
        b = search_int8_topk(queries, q_sc, docs, d_sc, k=10, max_threads=4, **kw)
        set_int8_sme2_enabled(True)
        _assert_same(a, b)
    q4, q4_sc, d4, d4_sc = _int8_case(rng, 2000, 256, 4)  # Q < 8 always stays on NEON
    a = search_int8_topk(q4, q4_sc, d4, d4_sc, k=10)
    set_int8_sme2_enabled(False)
    _assert_same(a, search_int8_topk(q4, q4_sc, d4, d4_sc, k=10))


@pytest.mark.parametrize("backend", ["portable_cpp", "neon_i8mm"])
def test_sme2_never_attaches_to_portable_or_i8mm_builds(backend: str, sme2_restore) -> None:
    resolved, lib = get_cpu_retrieval_lib(cpu_backend=backend)
    if lib is None or not hasattr(lib, "fast_cpu_sme_int8_dots_active"):
        pytest.skip(f"{backend} native library unavailable")
    if resolved == "neon":
        pytest.skip(f"{backend} resolves to the neon library on this host")
    assert lib.fast_cpu_sme_int8_dots_active() == 0
    assert set_int8_sme2_enabled(True, cpu_backend=backend) is False
    # Even a direct registration attempt is a no-op in builds without the hook.
    _, neon = get_cpu_retrieval_lib()
    lib.fast_cpu_set_sme_int8_dots(ctypes.cast(neon.fast_cpu_int8_topk, ctypes.c_void_p).value)
    assert lib.fast_cpu_sme_int8_dots_active() == 0


def test_int8_topk_matches_across_backends(sme2_restore) -> None:
    # auto (SME2 when available) vs scalar portable C++ vs NumPy: identical ids and scores.
    rng = np.random.default_rng(11)
    queries, q_sc, docs, d_sc = _int8_case(rng, 3001, 256, 17)
    d_sc[4] = np.float16(0.01)  # NumPy fallback has no NaN-scale contract to compare
    set_int8_sme2_enabled(True)
    ref = search_int8_topk(queries, q_sc, docs, d_sc, k=10, max_threads=4)
    for backend in ("portable_cpp", "numpy"):
        _assert_same(ref, search_int8_topk(queries, q_sc, docs, d_sc, k=10, max_threads=4, cpu_backend=backend))


def test_sme2_filtered_batches_match_neon(sme2_restore) -> None:
    set_int8_sme2_enabled(True)
    rng = np.random.default_rng(13)
    queries, q_sc, docs, d_sc = _int8_case(rng, 4099, 512, 16)  # D % 4 == 0, Q >= 8, filtered stays on NEON
    allow = pack_allow_bitset(np.arange(1, 4099, 3), 4099)
    a = search_int8_topk(queries, q_sc, docs, d_sc, k=10, max_threads=4, allow_bitset=allow)
    set_int8_sme2_enabled(False)
    _assert_same(a, search_int8_topk(queries, q_sc, docs, d_sc, k=10, max_threads=4, allow_bitset=allow))


def test_sme2_can_be_disabled_by_environment(monkeypatch, sme2_restore) -> None:
    _, lib = get_cpu_retrieval_lib()
    if lib is None or not hasattr(lib, "fast_cpu_set_sme_int8_dots"):
        pytest.skip("native retrieval library unavailable")
    set_int8_sme2_enabled(False)
    monkeypatch.setenv("FAST_SEARCH_DISABLE_SME2", "1")
    assert set_int8_sme2_enabled(True) is False
    monkeypatch.delenv("FAST_SEARCH_DISABLE_SME2")
    assert set_int8_sme2_enabled(True) is bool(detect_cpu_isa().get("arm_sme2"))
