"""Pure-CPU unit, parity, edge-case, recall, and portable fallback tests for `_vpack_osq.py` (`fs-m6ie`)."""

from __future__ import annotations

import math
import subprocess
import sys

import numpy as np
import pytest

from fast_search.codecs import osq as osq
from fast_search.codecs.common import DEFAULT_FWHT_SEED, _cached_fwht_signs, fwht128x2, l2_normalize_f32
from fast_search.backends.cpu import detect_cpu_isa, pack_allow_bitset


def _make_clustered_unit_corpus(
    n_docs: int,
    n_queries: int,
    dim: int,
    *,
    n_clusters: int = 32,
    noise_norm: float = 0.5,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate realistic hierarchically clustered unit-sphere vectors with non-zero global mean."""
    rng = np.random.default_rng(seed)
    inv_sqrt_d = 1.0 / math.sqrt(float(dim))
    global_shift = rng.normal(0.0, 0.3 * inv_sqrt_d, size=(1, dim)).astype(np.float32)
    topics = l2_normalize_f32(
        rng.normal(0.0, 1.0, size=(n_clusters, dim)).astype(np.float32) + global_shift
    )
    sub_per_topic = 8
    n_sub = n_clusters * sub_per_topic
    sub = l2_normalize_f32(
        topics[np.repeat(np.arange(n_clusters), sub_per_topic)]
        + rng.normal(0.0, 0.45 * inv_sqrt_d, size=(n_sub, dim)).astype(np.float32)
    )
    doc_s = rng.integers(0, n_sub, size=(n_docs,))
    radii = rng.uniform(0.15 * noise_norm, 1.8 * noise_norm, size=(n_docs, 1)).astype(np.float32)
    docs = l2_normalize_f32(
        sub[doc_s] + radii * rng.normal(0.0, inv_sqrt_d, size=(n_docs, dim)).astype(np.float32)
    )
    q_s = rng.integers(0, n_sub, size=(n_queries,))
    queries = l2_normalize_f32(
        sub[q_s] + rng.normal(0.0, 0.5 * noise_norm * inv_sqrt_d, size=(n_queries, dim)).astype(np.float32)
    )
    return docs, queries


def _prepare_rot(
    docs: np.ndarray,
    queries: np.ndarray,
    *,
    seed: int = DEFAULT_FWHT_SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dim = int(docs.shape[1])
    mu = np.mean(docs, axis=0, dtype=np.float64).astype(np.float32)
    r1, r2 = _cached_fwht_signs(dim, seed)
    d_rot = fwht128x2(docs - mu[None, :], r1, r2)
    qc = queries - mu[None, :]
    q_rot = fwht128x2(qc, r1, r2)
    q_const = (1.0 - 0.5 * np.sum(qc * qc, axis=1)).astype(np.float32)
    return d_rot, q_rot, q_const


def _available_backends() -> list[str]:
    isa = detect_cpu_isa()
    backends = ["numpy", "portable_cpp"]
    if isa.get("has_cxx") and isa.get("machine") in ("arm64", "aarch64") and isa.get("arm_dotprod"):
        backends.append("neon")
    return backends


def test_zero_mlx_import_in_fresh_cpu_only_subprocess() -> None:
    code = (
        "import sys; "
        "import fast_search.codecs.osq as m; "
        "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules; "
        "assert hasattr(m, 'OsqIndex') and hasattr(m, 'encode_osq_2b') and hasattr(m, 'encode_osq_4b')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0


@pytest.mark.parametrize("n_docs", [0, 1, 31, 32, 33, 97])
@pytest.mark.parametrize("dim", [128, 384, 1024, 1536])
def test_bit_packing_roundtrip_and_byte_budgets(n_docs: int, dim: int) -> None:
    rng = np.random.default_rng(100 + n_docs + dim)
    c2 = rng.integers(0, 4, size=(n_docs, dim), dtype=np.uint8)
    blk2 = osq.pack_osq_2b_fastscan_blocks(c2)
    assert blk2.shape == ((n_docs + 31) // 32, dim // 4, 32)
    np.testing.assert_array_equal(osq.unpack_osq_2b_fastscan_blocks(blk2, n_docs), c2)

    c4 = rng.integers(0, 16, size=(n_docs, dim), dtype=np.uint8)
    pk4 = osq.pack_osq_4b_sdot_codes(c4)
    assert pk4.shape == (n_docs, dim // 2)
    np.testing.assert_array_equal(osq.unpack_osq_4b_sdot_codes(pk4), c4)


def test_exact_bytes_per_vec_at_1024d() -> None:
    docs, _ = _make_clustered_unit_corpus(64, 4, 1024, seed=7)
    idx2 = osq.OsqIndex.build(docs, codec="osq_2b", include_rerank_fp16=False)
    idx4 = osq.OsqIndex.build(docs, codec="osq_4b", include_rerank_fp16=False)
    assert idx2.bytes_per_vec == 260
    assert idx4.bytes_per_vec == 516
    assert idx2.codes_packed.nbytes == 64 * 256
    assert idx2.scale_bias_f16.nbytes == 64 * 4
    assert idx4.codes_packed.nbytes == 64 * 512
    assert idx4.scale_bias_f16.nbytes == 64 * 4


@pytest.mark.parametrize("dim", [128, 384, 1024, 1536])
@pytest.mark.parametrize("q_batch", [1, 3, 4, 9])
def test_osq_2b_and_4b_three_way_backend_parity(dim: int, q_batch: int) -> None:
    docs, queries = _make_clustered_unit_corpus(197, q_batch, dim, seed=11 + dim + q_batch)
    d_rot, q_rot, q_const = _prepare_rot(docs, queries)

    blk2, sb2 = osq.encode_osq_2b(d_rot)
    c4, sb4 = osq.encode_osq_4b(d_rot)

    ref_s2 = osq.score_osq_2b_cpu(q_rot, q_const, blk2, sb2, cpu_backend="numpy")
    ref_i2, ref_v2 = osq.topk_osq_2b_fastscan(q_rot, q_const, blk2, sb2, k=10, polish_extra=32, cpu_backend="numpy")

    ref_s4 = osq.score_osq_4b_cpu(q_rot, q_const, c4, sb4, cpu_backend="numpy")
    ref_i4, ref_v4 = osq.topk_osq_4b_fast(q_rot, q_const, c4, sb4, k=10, cpu_backend="numpy")

    backends = _available_backends()
    assert "portable_cpp" in backends

    raw_fastscan_results: list[tuple[np.ndarray, np.ndarray]] = []
    for backend in backends:
        if backend == "numpy":
            continue
        s2 = osq.score_osq_2b_cpu(q_rot, q_const, blk2, sb2, cpu_backend=backend, max_threads=2)
        assert float(np.max(np.abs(s2 - ref_s2))) <= 1e-4

        i2, v2 = osq.topk_osq_2b_fastscan(
            q_rot, q_const, blk2, sb2, k=10, polish_extra=32, cpu_backend=backend, max_threads=2
        )
        np.testing.assert_array_equal(i2, ref_i2)
        assert float(np.max(np.abs(v2 - ref_v2))) <= 1e-4

        # Also verify raw 7-bit FastScan (polish_extra=0) matches across portable_cpp and neon!
        i2_raw, v2_raw = osq.topk_osq_2b_fastscan(
            q_rot, q_const, blk2, sb2, k=10, polish_extra=0, cpu_backend=backend, max_threads=2
        )
        raw_fastscan_results.append((i2_raw, v2_raw))

        s4 = osq.score_osq_4b_cpu(q_rot, q_const, c4, sb4, cpu_backend=backend, max_threads=2)
        assert float(np.max(np.abs(s4 - ref_s4))) <= 1e-5

        i4, v4 = osq.topk_osq_4b_fast(q_rot, q_const, c4, sb4, k=10, cpu_backend=backend, max_threads=2)
        np.testing.assert_array_equal(i4, ref_i4)
        assert float(np.max(np.abs(v4 - ref_v4))) <= 1e-5

    if len(raw_fastscan_results) >= 2:
        base_i, base_v = raw_fastscan_results[0]
        for other_i, other_v in raw_fastscan_results[1:]:
            np.testing.assert_array_equal(other_i, base_i)
            assert float(np.max(np.abs(other_v - base_v))) <= 1e-5


@pytest.mark.parametrize("codec", ["osq_2b", "osq_4b"])
def test_zero_norm_sentinel_and_zero_query(codec: osq.OsqCodec) -> None:
    docs, queries = _make_clustered_unit_corpus(75, 5, 384, seed=21)
    zero_doc_ids = [0, 31, 32, 74]
    docs[zero_doc_ids] = 0.0
    # Make query 2 a zero-norm query
    queries[2] = 0.0

    idx = osq.OsqIndex.build(docs, codec=codec, include_rerank_fp16=False)
    for zid in zero_doc_ids:
        assert float(idx.scale_bias_f16[zid, 0]) == 0.0
        assert float(idx.scale_bias_f16[zid, 1]) == 1.0

    for backend in _available_backends():
        scores = idx.score_all(queries, cpu_backend=backend, max_threads=2)
        # Zero-norm docs must score exact 0.0 for every finite query (including zero query)
        for zid in zero_doc_ids:
            np.testing.assert_array_equal(scores[:, zid], np.zeros((5,), dtype=np.float32))
        # Zero-norm query against unit docs should be near 0.0 (within quantization error)
        assert float(np.max(np.abs(scores[2]))) < 0.05

        # Negative-correlated query where zero-norm docs (score 0.0) should win top-k with deterministic IDs
        neg_q = -np.mean(docs[~np.isin(np.arange(len(docs)), zero_doc_ids)], axis=0).astype(np.float32)
        top_i, top_s = idx.search_dense(neg_q, k=4, cpu_backend=backend, max_threads=2)
        if np.all(scores[:, ~np.isin(np.arange(len(docs)), zero_doc_ids)].min() < 0.0):
            # Whenever zero docs beat negative docs, exact 0.0 scores must break ties by ascending ID
            zero_hits = [int(i) for i, s in zip(top_i, top_s, strict=True) if s == 0.0]
            assert zero_hits == sorted(zero_hits)


@pytest.mark.parametrize("codec", ["osq_2b", "osq_4b"])
def test_nan_and_inf_propagation_in_mixed_batches(codec: osq.OsqCodec) -> None:
    docs, queries = _make_clustered_unit_corpus(80, 6, 384, seed=31)
    docs[5] = 0.0  # zero-norm sentinel doc
    idx = osq.OsqIndex.build(docs, codec=codec, include_rerank_fp16=True)

    # Inject NaN into query 1, +Inf into query 4 (inside 4-query tile and tail!)
    bad_q = queries.copy()
    bad_q[1, 17] = np.nan
    bad_q[4, 99] = np.inf
    # Also inject a NaN doc metadata row to verify doc-side NaN skipping
    idx.scale_bias_f16[12, 0] = np.float16(np.nan)

    allow_bs = pack_allow_bitset(np.arange(0, 80, 2, dtype=np.int32), 80)

    for backend in _available_backends():
        sc = idx.score_all(bad_q, allow_bitset=allow_bs, cpu_backend=backend, max_threads=2)
        # Disallowed odd docs must be -1e30 even for bad queries; allowed even docs must be NaN for bad queries
        for bqi in (1, 4):
            assert np.all(np.isnan(sc[bqi, 0::2]))
            np.testing.assert_array_equal(sc[bqi, 1::2], np.full((40,), -1e30, dtype=np.float32))
        # Valid queries must have NaN on doc 12 (NaN metadata), 0.0 on doc 5 if allowed (5 is odd -> -1e30), finite elsewhere
        for gqi in (0, 2, 3, 5):
            assert math.isnan(float(sc[gqi, 12]))
            allowed_other = [d for d in range(0, 80, 2) if d != 12]
            assert np.all(np.isfinite(sc[gqi, allowed_other]))

        # Top-K must skip NaN queries (-> -1, -1e30) and skip doc 12, while keeping valid queries intact
        for use_rr in (False, True):
            ids, vals = idx.search_dense(
                bad_q, k=8, use_rerank=use_rr, allow_bitset=allow_bs, cpu_backend=backend, max_threads=2
            )
            for bqi in (1, 4):
                np.testing.assert_array_equal(ids[bqi], np.full((8,), -1, dtype=np.int32))
                np.testing.assert_array_equal(vals[bqi], np.full((8,), -1e30, dtype=np.float32))
            for gqi in (0, 2, 3, 5):
                assert 12 not in ids[gqi].tolist()
                assert all(int(d) % 2 == 0 for d in ids[gqi].tolist() if d >= 0)
                assert np.all(np.isfinite(vals[gqi]))


@pytest.mark.parametrize("codec", ["osq_2b", "osq_4b"])
def test_deterministic_tie_breaking_across_backends_and_batches(codec: osq.OsqCodec) -> None:
    rng = np.random.default_rng(77)
    base_vec = l2_normalize_f32(rng.normal(0.0, 1.0, size=(1, 384)).astype(np.float32))[0]
    other_vec = l2_normalize_f32(rng.normal(0.0, 1.0, size=(1, 384)).astype(np.float32))[0]
    docs = np.repeat(other_vec[None, :], 96, axis=0)
    tied_ids = [7, 19, 32, 33, 64, 71, 88, 95]
    for tid in tied_ids:
        docs[tid] = base_vec

    idx = osq.OsqIndex.build(docs, codec=codec, include_rerank_fp16=False)
    queries = np.repeat(base_vec[None, :], 5, axis=0)

    for backend in _available_backends():
        # B=1 (doc-parallel path) and B=5 (4-query-tiled + remainder path) must pick smallest tied IDs first!
        i1, s1 = idx.search_dense(queries[0], k=5, cpu_backend=backend, max_threads=4)
        np.testing.assert_array_equal(i1, np.array(tied_ids[:5], dtype=np.int32))
        assert float(np.max(np.abs(s1 - s1[0]))) <= 1e-6

        i5, s5 = idx.search_dense(queries, k=5, cpu_backend=backend, max_threads=4)
        for qi in range(5):
            np.testing.assert_array_equal(i5[qi], np.array(tied_ids[:5], dtype=np.int32))
            assert float(np.max(np.abs(s5[qi] - s1[0]))) <= 1e-6


@pytest.mark.parametrize("codec", ["osq_2b", "osq_4b"])
def test_allow_bitset_zero_leak_and_edge_selectivities(codec: osq.OsqCodec) -> None:
    docs, queries = _make_clustered_unit_corpus(260, 6, 384, seed=55)
    idx = osq.OsqIndex.build(docs, codec=codec, include_rerank_fp16=True)

    filter_cases: list[list[int]] = [
        [],
        [0],
        [31, 32, 63, 64, 259],
        list(range(10, 260, 17)),
        list(range(0, 260, 3)),
    ]

    for allowed_list in filter_cases:
        allowed_set = set(allowed_list)
        bs = pack_allow_bitset(np.asarray(allowed_list, dtype=np.int32), len(docs))

        ref_i, ref_s = idx.search_dense(
            queries, k=10, use_rerank=False, allow_bitset=bs, cpu_backend="numpy"
        )
        for backend in _available_backends():
            ids, sc = idx.search_dense(
                queries, k=10, use_rerank=False, allow_bitset=bs, cpu_backend=backend, max_threads=2
            )
            np.testing.assert_array_equal(ids, ref_i)
            if allowed_list:
                valid = ids >= 0
                assert float(np.max(np.abs(sc[valid] - ref_s[valid]))) <= 1e-4
                returned = {int(x) for x in ids[valid].tolist()}
                assert returned.issubset(allowed_set)
                expected_count = min(10, len(allowed_list))
                for qi in range(len(queries)):
                    assert int(np.sum(ids[qi] >= 0)) == expected_count
                    assert np.all(ids[qi, expected_count:] == -1)
            else:
                np.testing.assert_array_equal(ids, np.full((len(queries), 10), -1, dtype=np.int32))
                np.testing.assert_array_equal(sc, np.full((len(queries), 10), -1e30, dtype=np.float32))

        # Verify allow_ids and allow_mask convenience arguments match allow_bitset
        mask = np.zeros((len(docs),), dtype=np.bool_)
        if allowed_list:
            mask[allowed_list] = True
        i_ids, _ = idx.search_dense(queries, k=10, use_rerank=False, allow_ids=allowed_list, cpu_backend="portable_cpp")
        i_msk, _ = idx.search_dense(queries, k=10, use_rerank=False, allow_mask=mask, cpu_backend="portable_cpp")
        np.testing.assert_array_equal(i_ids, ref_i)
        np.testing.assert_array_equal(i_msk, ref_i)


@pytest.mark.parametrize("dim", [384, 1024])
def test_recall_on_clustered_corpus(dim: int) -> None:
    docs, queries = _make_clustered_unit_corpus(2048, 64, dim, n_clusters=32, noise_norm=0.5, seed=99 + dim)
    exact_scores = queries @ docs.T
    gt_top10 = np.argsort(-exact_scores, axis=1)[:, :10]

    def recall_at_10(pred_ids: np.ndarray) -> float:
        hits = sum(
            len(set(pred_ids[i].tolist()).intersection(gt_top10[i].tolist())) for i in range(len(queries))
        )
        return hits / float(len(queries) * 10)

    idx2 = osq.OsqIndex.build(docs, codec="osq_2b", include_rerank_fp16=True)
    idx4 = osq.OsqIndex.build(docs, codec="osq_4b", include_rerank_fp16=True)

    s2 = idx2.score_all(queries, max_threads=2)
    s4 = idx4.score_all(queries, max_threads=2)
    rmse2 = float(np.sqrt(np.mean((s2 - exact_scores) ** 2)))
    rmse4 = float(np.sqrt(np.mean((s4 - exact_scores) ** 2)))
    assert rmse2 < (0.022 if dim == 384 else 0.014)
    assert rmse4 < (0.007 if dim == 384 else 0.0045)

    ids2_r0, _ = idx2.search_dense(queries, k=10, use_rerank=False, max_threads=2)
    ids2_r32, _ = idx2.search_dense(queries, k=10, rerank_top_r=32, use_rerank=True, max_threads=2)
    ids4_r0, _ = idx4.search_dense(queries, k=10, use_rerank=False, max_threads=2)
    ids4_r16, _ = idx4.search_dense(queries, k=10, rerank_top_r=16, use_rerank=True, max_threads=2)

    assert recall_at_10(ids2_r0) >= (0.82 if dim == 384 else 0.85)
    assert recall_at_10(ids2_r32) >= 0.99
    assert recall_at_10(ids4_r0) >= 0.94
    assert recall_at_10(ids4_r16) >= 0.995


def test_linux_portable_cpp_and_compilerless_numpy_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Verify portable_cpp compiles and executes cleanly (pure scalar C++17, zero ARM NEON intrinsics)
    lib_portable = osq._load_osq_native_lib("portable_cpp")
    assert lib_portable is not None

    docs, queries = _make_clustered_unit_corpus(96, 5, 384, seed=123)
    d_rot, q_rot, q_const = _prepare_rot(docs, queries)
    blk2, sb2 = osq.encode_osq_2b(d_rot)
    c4, sb4 = osq.encode_osq_4b(d_rot)

    p_i2, p_s2 = osq.topk_osq_2b_fastscan(q_rot, q_const, blk2, sb2, k=8, cpu_backend="portable_cpp")
    p_i4, p_s4 = osq.topk_osq_4b_fast(q_rot, q_const, c4, sb4, k=8, cpu_backend="portable_cpp")

    # 2. Simulate Linux/compilerless host where native library loading returns None -> NumPy fallback
    monkeypatch.setattr(osq, "_load_osq_native_lib", lambda _mode: None)
    fb_i2, fb_s2 = osq.topk_osq_2b_fastscan(q_rot, q_const, blk2, sb2, k=8, cpu_backend="auto")
    fb_i4, fb_s4 = osq.topk_osq_4b_fast(q_rot, q_const, c4, sb4, k=8, cpu_backend="auto")

    np.testing.assert_array_equal(fb_i2, p_i2)
    assert float(np.max(np.abs(fb_s2 - p_s2))) <= 1e-4
    np.testing.assert_array_equal(fb_i4, p_i4)
    assert float(np.max(np.abs(fb_s4 - p_s4))) <= 1e-5


def test_empty_inputs_and_validation_errors() -> None:
    empty_idx2 = osq.OsqIndex.build(np.empty((0, 384), dtype=np.float32), codec="osq_2b")
    ei, es = empty_idx2.search_dense(np.ones((384,), dtype=np.float32), k=5)
    np.testing.assert_array_equal(ei, np.full((5,), -1, dtype=np.int32))
    np.testing.assert_array_equal(es, np.full((5,), -1e30, dtype=np.float32))
    assert empty_idx2.score_all(np.ones((2, 384), dtype=np.float32)).shape == (2, 0)

    with pytest.raises(ValueError, match="divisible by 128"):
        osq.encode_osq_2b(np.zeros((4, 100), dtype=np.float32))
    with pytest.raises(ValueError, match="Unsupported OSQ codec"):
        osq.OsqIndex.build(np.zeros((4, 128), dtype=np.float32), codec="osq_8b")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="k must be a positive integer"):
        empty_idx2.search_dense(np.ones((384,), dtype=np.float32), k=0)
