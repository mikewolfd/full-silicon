"""Pure-CPU unit tests for static-CDN `Range` bundle packer & reader (`fs-j9sa`, `fs-uwa1`, `fs-wjvp`, `fs-kfdo`)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from fast_search.codecs.common import (
    QUANT_MODE_ECSQ_4B,
    QUANT_MODE_NTQ_4B,
    QUANT_MODE_OSQ_UNIFORM,
    l2_normalize_f32,
)
from fast_search.range_bundle import (
    DEFAULT_COLD_START_LIMIT_BYTES,
    DEFAULT_WHOLE_GET_THRESHOLD_BYTES,
    FSRSLM_V1_MAGIC,
    RANGE_MANIFEST_SCHEMA_VERSION,
    RangeBundleReader,
    coalesce_byte_ranges,
    fuse_tmm_cc,
    pack_ivf_rslm_shards,
    pack_range_bundle,
    project_149m_cold_start_bytes,
    sha256_strong_etag,
    train_superkmeans_centroids,
)
from fast_search.sparse import SparseInvertedIndex


def _make_clustered_corpus(
    n_docs: int = 512,
    dim: int = 128,
    n_clusters: int = 16,
    *,
    seed: int = 42,
    cone_strength: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    rng = np.random.default_rng(seed)
    centers = l2_normalize_f32(rng.standard_normal((n_clusters, dim)).astype(np.float32))
    if cone_strength > 0.0:
        axis = l2_normalize_f32(rng.standard_normal((1, dim)).astype(np.float32))[0]
        centers = l2_normalize_f32(cone_strength * axis[None, :] + (1.0 - cone_strength) * centers)
    cids = rng.integers(0, n_clusters, size=n_docs)
    noise = l2_normalize_f32(rng.standard_normal((n_docs, dim)).astype(np.float32))
    vecs = l2_normalize_f32(0.82 * centers[cids] + 0.57 * noise)
    q_cids = rng.integers(0, n_clusters, size=16)
    q_noise = l2_normalize_f32(rng.standard_normal((16, dim)).astype(np.float32))
    queries = l2_normalize_f32(0.84 * centers[q_cids] + 0.54 * q_noise)
    topics = [
        "dividend tax yield portfolio bond",
        "mortgage interest equity credit score",
        "retirement ira contribution deduction",
        "inflation monetary treasury yield curve",
        "brokerage index fund expense ratio",
        "options hedge volatility delta gamma",
        "capital gains wash sale harvesting",
        "balance sheet cash flow amortization",
    ]
    texts = [
        f"doc {i} topic {topics[int(cids[i]) % len(topics)]} cluster {int(cids[i])} needle_{i % 37}"
        for i in range(n_docs)
    ]
    return vecs, queries, texts


def test_coalesce_byte_ranges_gap_merge_and_cap() -> None:
    spans = [(1000, 2000), (2500, 4000), (40000, 42000), (41000, 45000), (90000, 91000)]
    merged = coalesce_byte_ranges(spans, gap_merge_bytes=16_384, max_ranges=16)
    assert merged == [(1000, 4000), (40000, 45000), (90000, 91000)]

    # Safe default never bridges gaps >= gap_merge_bytes (36,000 B > 16,384 B)
    safe = coalesce_byte_ranges(spans, gap_merge_bytes=16_384, max_ranges=2)
    assert safe == [(1000, 4000), (40000, 45000), (90000, 91000)]

    # Explicit max_bridge_bytes=40_000 bridges the 36,000 B gap to cap at 2 single-Range GETs
    capped = coalesce_byte_ranges(spans, gap_merge_bytes=16_384, max_ranges=2, max_bridge_bytes=40_000)
    assert len(capped) == 2
    assert capped == [(1000, 45000), (90000, 91000)]
    assert coalesce_byte_ranges([]) == []


def test_superkmeans_1bit_prefilter_and_unit_norms() -> None:
    vecs, _, _ = _make_clustered_corpus(n_docs=1024, dim=128, n_clusters=72, seed=7)
    # nlist=72 exercises the 1-bit sign prefilter path (>= 64)
    c1 = train_superkmeans_centroids(vecs, nlist=72, iters=6, seed=13)
    c2 = train_superkmeans_centroids(vecs, nlist=72, iters=6, seed=13)
    assert c1.shape == (72, 128)
    np.testing.assert_allclose(np.linalg.norm(c1, axis=1), 1.0, atol=1e-5)
    np.testing.assert_array_equal(c1, c2)

    # Single-cluster edge case
    c_one = train_superkmeans_centroids(vecs[:16], nlist=1, iters=3, seed=1)
    assert c_one.shape == (1, 128)
    np.testing.assert_allclose(np.linalg.norm(c_one, axis=1), 1.0, atol=1e-5)


def test_wave1c_uncentered_pca_256d_lock_and_guard(tmp_path: Path) -> None:
    vecs, queries, texts = _make_clustered_corpus(n_docs=320, dim=384, n_clusters=8, seed=99)

    # Wave 1C trap guard: centered PCA + L2 normalize MUST fail closed
    with pytest.raises(ValueError, match="Never L2-normalize|Cannot combine"):
        pack_ivf_rslm_shards(
            vecs,
            tmp_path / "bad.meta.bin",
            tmp_path / "bad.clusters.bin",
            nlist=8,
            codec="osq_2b",
            target_dim=256,
            pca_centered=True,
            pca_l2_normalize=True,
        )

    # Explicit non-zero mean + L2 normalize MUST also fail closed
    with pytest.raises(ValueError, match="Cannot combine non-zero"):
        pack_ivf_rslm_shards(
            vecs,
            tmp_path / "bad2.meta.bin",
            tmp_path / "bad2.clusters.bin",
            nlist=8,
            codec="osq_2b",
            target_dim=256,
            pca_mean_f32=np.ones(384, dtype=np.float32),
            pca_proj_f16=np.eye(384, 256, dtype=np.float16),
            pca_l2_normalize=True,
        )

    # Default uncentered Orthogonal PCA-256D (L2) succeeds and writes zero pca_mean_f32
    bundle_dir = tmp_path / "bundle_pca256"
    stats = pack_range_bundle(
        vecs,
        texts,
        bundle_dir,
        bundle_id="test-pca256",
        nlist=8,
        codec="osq_2b",
        target_dim=256,
        kmeans_iters=6,
        max_workers=1,
    )
    assert stats.canonical_dim == 256
    assert stats.ivf_stats.input_dim == 384
    with RangeBundleReader(bundle_dir) as reader:
        assert reader.dim == 256
        assert reader.input_dim == 384
        assert reader.pca_mean_f32 is not None
        assert float(np.max(np.abs(reader.pca_mean_f32))) == 0.0
        assert reader.ivf_header["pcaProjection"]["centered"] is False
        assert reader.ivf_header["pcaProjection"]["l2Normalize"] is True
        ids, scores, tel = reader.search_dense(queries[0], top_k=10, nprobe=8)
        assert ids.shape == (10,)
        assert np.all(ids >= 0)
        assert np.all(np.isfinite(scores))
        assert tel.rtt1_dense_bytes > 0


@pytest.mark.parametrize(
    ("codec", "quant_mode"),
    [
        ("osq_2b", QUANT_MODE_OSQ_UNIFORM),
        ("osq_4b", QUANT_MODE_OSQ_UNIFORM),
        ("osq_4b", QUANT_MODE_NTQ_4B),
        ("osq_4b", QUANT_MODE_ECSQ_4B),
        ("pq4d_c16", QUANT_MODE_OSQ_UNIFORM),
    ],
)
def test_range_bundle_codecs_zero_norm_radial_early_stop_and_etag(
    tmp_path: Path, codec: str, quant_mode: int
) -> None:
    vecs, queries, texts = _make_clustered_corpus(n_docs=384, dim=128, n_clusters=8, seed=19)
    # Inject exact zero-norm doc at index 7
    vecs[7] = 0.0
    bundle_dir = tmp_path / f"b_{codec}_{quant_mode}"
    stats = pack_range_bundle(
        vecs,
        texts,
        bundle_dir,
        bundle_id=f"test-{codec}-q{quant_mode}",
        nlist=8,
        codec=codec,  # type: ignore[arg-type]
        quant_mode=quant_mode,
        kmeans_iters=6,
        radial_comp=True,
        radial_sort=True,
        include_slot_sigma=True,
        sparse_leg="fsbm0002",
        text_codec="deflate-raw-zdict",
        text_docs_per_frame=8,
        max_nprobe=8,
        max_workers=1,
    )

    man = stats.manifest
    assert man["schemaVersion"] == RANGE_MANIFEST_SCHEMA_VERSION
    assert man["cachePolicy"]["opfsKeyTuple"] == ["fileId", "etag", "blockIdx"]
    assert man["cachePolicy"]["wholeGetThresholdBytes"] == DEFAULT_WHOLE_GET_THRESHOLD_BYTES
    assert man["cachePolicy"]["rangeGapMergeBytes"] == 16_384
    assert man["cachePolicy"]["maxParallelRanges"] == 16
    assert man["searchDefaults"]["nprobeMode"] == "auto"
    assert man["searchDefaults"]["fusionMode"] == "tmm_cc"
    assert man["assets"]["ivfMeta"]["wholeGetShortcut"] is True
    assert man["assets"]["ivfMeta"]["pinClass"] == "pinned_meta"
    assert man["assets"]["ivfClusters"]["wholeGetShortcut"] is False
    assert man["assets"]["textMeta"]["frameCodec"] == "deflate-raw-zdict"
    assert man["assets"]["textMeta"]["docsPerFrame"] == 8

    # All-probe recall vs exact cosine on non-zero docs
    gt_scores = queries @ vecs.T
    gt_scores[:, 7] = 0.0
    hits = 0
    with RangeBundleReader(bundle_dir, verify_etags=True) as reader:
        for qi in range(8):
            ids, sc, tel = reader.search_dense(queries[qi], top_k=10, nprobe=8)
            assert tel.nprobe_used == 8
            assert tel.rtt1_single_range_gets <= 16
            gt_top10 = set(np.argsort(-gt_scores[qi])[:10].tolist())
            hits += len(gt_top10 & set(ids.tolist()))

        # Check zero-norm doc receives exact 0.0 score when scanning all docs
        ids_all, sc_all, _ = reader.search_dense(queries[0], top_k=384, nprobe=8)
        pos7 = int(np.flatnonzero(ids_all == 7)[0])
        assert sc_all[pos7] == 0.0

        # NaN query fails safely
        bad_q = queries[0].copy()
        bad_q[0] = np.nan
        ids_nan, _, _ = reader.search_dense(bad_q, top_k=5, nprobe=4)
        assert np.all(ids_nan == -1)

        # Radial early-stop scans strictly fewer sub-blocks than full scan
        _, _, tel_full = reader.search_dense(queries[0], top_k=10, nprobe=8, radial_early_stop_frac=1.0)
        _, _, tel_half = reader.search_dense(queries[0], top_k=10, nprobe=8, radial_early_stop_frac=0.5)
        assert tel_half.subblocks_scanned < tel_full.subblocks_scanned

        # End-to-end hybrid query (RTT#1 Dense+Sparse -> TMM+CC -> RTT#2 FSTX0001 v2 text)
        res = reader.search_hybrid(
            queries[0],
            "dividend tax yield needle_5",
            top_k=10,
            nprobe="auto",
            fetch_texts=True,
        )
        assert res.doc_ids.shape == (10,)
        assert len(res.texts) == 10
        for did, txt in zip(res.doc_ids.tolist(), res.texts):
            assert txt == texts[did]
        assert res.telemetry.rtt1_single_range_gets <= 16
        assert res.telemetry.rtt2_single_range_gets <= 16
        assert res.telemetry.rtt2_text_bytes > 0
        assert res.telemetry.sim_50mbps_30ms_ms >= 60.0

    min_r10 = {"pq4d_c16": 0.60, "osq_2b": 0.72, "osq_4b": 0.85}[codec]
    assert (hits / (8 * 10)) >= min_r10

    # Tamper detection: flipping 1 byte in ivf_rslm.meta.bin breaks strong SHA-256 ETag check
    meta_p = bundle_dir / "ivf_rslm.meta.bin"
    raw = bytearray(meta_p.read_bytes())
    raw[-1] ^= 0x01
    meta_p.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="ETag/size mismatch"):
        RangeBundleReader(bundle_dir, verify_etags=True)


def test_range_bundle_fssp0002_learned_sparse_leg_and_cold_start_budget(tmp_path: Path) -> None:
    vecs, queries, texts = _make_clustered_corpus(n_docs=256, dim=128, n_clusters=8, seed=31)
    rng = np.random.default_rng(31)
    vocab_size = 512
    doc_terms = []
    for i in range(256):
        k_t = int(rng.integers(4, 12))
        tids = rng.choice(vocab_size, size=k_t, replace=False)
        wts = rng.uniform(0.7, 3.0, size=k_t).astype(np.float32)
        doc_terms.append({int(t): float(w) for t, w in zip(tids.tolist(), wts.tolist())})
    sp_idx = SparseInvertedIndex.build(doc_terms, vocab_size=vocab_size)

    bundle_dir = tmp_path / "bundle_fssp"
    stats = pack_range_bundle(
        vecs,
        texts,
        bundle_dir,
        bundle_id="test-fssp0002",
        nlist=8,
        codec="osq_2b",
        kmeans_iters=5,
        sparse_leg="fssp0002",
        sparse_index=sp_idx,
        sparse_w_min=0.65,
        text_codec="deflate-raw-zdict",
        text_docs_per_frame=8,
        max_workers=1,
    )
    assert stats.sparse_leg == "fssp0002"
    with RangeBundleReader(bundle_dir, verify_etags=True) as reader:
        assert reader.sparse.kind == "fssp0002"
        q_terms = [(int(t), float(w)) for t, w in list(doc_terms[3].items())[:4]]
        res = reader.search_hybrid(
            queries[0],
            sparse_terms=q_terms,
            top_k=10,
            nprobe="auto",
            sparse_weight=0.5,
            fetch_texts=True,
        )
        assert res.telemetry.rtt1_sparse_bytes > 0
        assert res.doc_ids[0] >= 0
        assert res.texts[0] == texts[int(res.doc_ids[0])]

    # 1.49M cold-start budget without killed Tier-0 StaRSE must be well under 15 MB
    est_149m_fssp = project_149m_cold_start_bytes(
        nlist=4096,
        dim=256,
        num_docs_sample=57_638,
        sparse_meta_bytes=1_450_000,
        text_dict_bytes=32_768,
        docs_per_frame=8,
        sparse_leg="fssp0002",
        offset_encoding="u64",
    )
    est_149m_bm25 = project_149m_cold_start_bytes(
        nlist=4096,
        dim=256,
        num_docs_sample=57_638,
        sparse_meta_bytes=850_000,
        text_dict_bytes=32_768,
        docs_per_frame=8,
        sparse_leg="fsbm0002",
        offset_encoding="u64",
    )
    assert est_149m_fssp <= DEFAULT_COLD_START_LIMIT_BYTES
    assert est_149m_fssp < 9_000_000  # ~5-9 MB target for FSSP0002 without Tier-0 StaRSE
    assert est_149m_bm25 <= DEFAULT_COLD_START_LIMIT_BYTES


def test_range_bundle_delta_rad_narrow_cone_lift(tmp_path: Path) -> None:
    vecs, queries, texts = _make_clustered_corpus(
        n_docs=512, dim=128, n_clusters=8, seed=101, cone_strength=0.90
    )
    b_off = tmp_path / "off"
    b_on = tmp_path / "on"
    pack_range_bundle(
        vecs, texts, b_off, nlist=8, codec="osq_2b", radial_comp=False, kmeans_iters=6, max_workers=1
    )
    pack_range_bundle(
        vecs, texts, b_on, nlist=8, codec="osq_2b", radial_comp=True, kmeans_iters=6, max_workers=1
    )
    # 0 B clusters bloat!
    assert (b_on / "ivf_rslm.clusters.bin").stat().st_size == (b_off / "ivf_rslm.clusters.bin").stat().st_size

    gt = queries @ vecs.T
    hits_off = 0
    hits_on = 0
    with RangeBundleReader(b_off) as r_off, RangeBundleReader(b_on) as r_on:
        for qi in range(queries.shape[0]):
            gt10 = set(np.argsort(-gt[qi])[:10].tolist())
            i_off, _, _ = r_off.search_dense(queries[qi], top_k=10, nprobe=8)
            i_on, _, _ = r_on.search_dense(queries[qi], top_k=10, nprobe=8)
            hits_off += len(gt10 & set(i_off.tolist()))
            hits_on += len(gt10 & set(i_on.tolist()))
    assert hits_on >= hits_off


def test_range_bundle_numpy_only_isolation() -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    code = (
        "import sys, fast_search.range_bundle as rb; "
        "bad = [m for m in ('mlx', 'fast_shared', 'torch', 'zstandard', 'brotli', 'scipy') if m in sys.modules]; "
        "assert not bad, f'Forbidden imports: {bad}'; "
        "assert rb.FSRSLM_V1_MAGIC == b'FSRSLM01'"
    )
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Isolation check failed:\n{proc.stdout}\n{proc.stderr}"


def test_fuse_tmm_cc_singleton_and_tied_positive_sparse_matches_hybrid() -> None:
    """P1-3: fuse_tmm_cc matches production hybrid.tmm_cc_fuse on singleton & tied positive sparse needles."""
    from fast_search.hybrid import tmm_cc_fuse

    dense_ids = np.array([10, 20, 30], dtype=np.int32)
    dense_sc = np.array([0.90, 0.80, 0.70], dtype=np.float32)

    # 1. Singleton positive sparse needle (doc 99 absent from dense) MUST score +sparse_weight (0.25), NOT 0.0!
    s_ids_one = np.array([99], dtype=np.int32)
    s_sc_one = np.array([4.25], dtype=np.float32)
    got_ids, got_sc = fuse_tmm_cc(dense_ids, dense_sc, s_ids_one, s_sc_one, sparse_weight=0.25, top_k=5)
    ref = tmm_cc_fuse(
        [(dense_ids.tolist(), dense_sc.tolist()), (s_ids_one.tolist(), s_sc_one.tolist())],
        weights=(0.75, 0.25),
        top_k=5,
        theoretical_mins=(None, 0.0),
    )
    assert got_ids[: len(ref)].tolist() == [d for d, _ in ref]
    np.testing.assert_allclose(got_sc[: len(ref)], [s for _, s in ref], atol=1e-6)
    pos99 = int(np.flatnonzero(got_ids == 99)[0])
    assert got_sc[pos99] == pytest.approx(0.25, abs=1e-6)

    # 2. Tied positive sparse matches MUST both receive full +sparse_weight contribution!
    s_ids_tie = np.array([30, 99], dtype=np.int32)
    s_sc_tie = np.array([3.5, 3.5], dtype=np.float32)
    got_ids2, got_sc2 = fuse_tmm_cc(dense_ids, dense_sc, s_ids_tie, s_sc_tie, sparse_weight=0.25, top_k=5)
    ref2 = tmm_cc_fuse(
        [(dense_ids.tolist(), dense_sc.tolist()), (s_ids_tie.tolist(), s_sc_tie.tolist())],
        weights=(0.75, 0.25),
        top_k=5,
        theoretical_mins=(None, 0.0),
    )
    assert got_ids2[: len(ref2)].tolist() == [d for d, _ in ref2]
    np.testing.assert_allclose(got_sc2[: len(ref2)], [s for _, s in ref2], atol=1e-6)
    assert got_sc2[int(np.flatnonzero(got_ids2 == 30)[0])] == pytest.approx(0.25, abs=1e-6)
    assert got_sc2[int(np.flatnonzero(got_ids2 == 99)[0])] == pytest.approx(0.25, abs=1e-6)

    # 3. Singleton positive dense match receives 0.75 (const_norm = 1.0 when s_max > 0.0)
    g_d1_i, g_d1_s = fuse_tmm_cc(
        np.array([5], dtype=np.int32),
        np.array([0.85], dtype=np.float32),
        np.array([], dtype=np.int32),
        np.array([], dtype=np.float32),
        sparse_weight=0.25,
        top_k=3,
    )
    assert g_d1_i[0] == 5 and g_d1_s[0] == pytest.approx(0.75, abs=1e-6)


def test_range_bundle_p1_4_security_bounds_and_zero_fd_leak(tmp_path: Path) -> None:
    """P1-4: Reject path traversal URLs, symlinks (O_NOFOLLOW), truncated clusters, with zero FD leaks."""
    vecs, _, texts = _make_clustered_corpus(n_docs=128, dim=128, n_clusters=4, seed=714)
    bdir = tmp_path / "bundle_sec"
    pack_range_bundle(vecs, texts, bdir, nlist=4, codec="osq_2b", kmeans_iters=5, max_workers=1)
    man_p = bdir / "range_manifest.json"
    orig_man = json.loads(man_p.read_text(encoding="utf-8"))

    # 1. Path traversal / slash / dot-dot URLs rejected even with verify_etags=False
    for bad_url in ("../escape.bin", "/etc/passwd", "sub/ivf.bin", "..", ".", ""):
        mut = json.loads(json.dumps(orig_man))
        mut["assets"]["ivfClusters"]["url"] = bad_url
        man_p.write_text(json.dumps(mut), encoding="utf-8")
        with pytest.raises(ValueError, match="Unsafe non-local bundle asset url"):
            RangeBundleReader(bdir, verify_etags=False)
    man_p.write_text(json.dumps(orig_man), encoding="utf-8")

    # 2. Symlink manifest or asset file rejected atomically via O_NOFOLLOW
    sym_dir = tmp_path / "bundle_sym"
    sym_dir.mkdir()
    for fname in os.listdir(bdir):
        if fname == "ivf_rslm.clusters.bin":
            os.symlink(bdir / fname, sym_dir / fname)
        else:
            (sym_dir / fname).write_bytes((bdir / fname).read_bytes())
    with pytest.raises((ValueError, OSError)):
        RangeBundleReader(sym_dir, verify_etags=True)
    with pytest.raises((ValueError, OSError)):
        RangeBundleReader(sym_dir, verify_etags=False)

    # Symlinked range_manifest.json also rejected
    sym_man_dir = tmp_path / "bundle_sym_man"
    sym_man_dir.mkdir()
    for fname in os.listdir(bdir):
        if fname == "range_manifest.json":
            os.symlink(bdir / fname, sym_man_dir / fname)
        else:
            (sym_man_dir / fname).write_bytes((bdir / fname).read_bytes())
    with pytest.raises((ValueError, OSError)):
        RangeBundleReader(sym_man_dir, verify_etags=False)

    # 3. Truncated ivf_rslm.clusters.bin fails closed on open AND leaks zero FDs!
    trunc_dir = tmp_path / "bundle_trunc"
    trunc_dir.mkdir()
    for fname in os.listdir(bdir):
        data = (bdir / fname).read_bytes()
        if fname == "ivf_rslm.clusters.bin":
            data = data[: max(0, len(data) - 128)]
        (trunc_dir / fname).write_bytes(data)

    def _open_fd_count() -> int:
        return len(os.listdir("/dev/fd")) if Path("/dev/fd").is_dir() else 0

    fd_before = _open_fd_count()
    for _ in range(5):
        with pytest.raises(ValueError, match="Corrupt cluster_offsets_u64|truncated"):
            RangeBundleReader(trunc_dir, verify_etags=False)
    fd_after = _open_fd_count()
    assert fd_after <= fd_before + 1, f"FD leak detected on failed RangeBundleReader open: {fd_before} -> {fd_after}"

    # 4. Failed sparse open after clusters mmap succeeded also leaks zero FDs!
    bad_sp_dir = tmp_path / "bundle_bad_sp"
    bad_sp_dir.mkdir()
    for fname in os.listdir(bdir):
        data = (bdir / fname).read_bytes()
        if fname == "sparse.postings.bin":
            data = b""  # Truncate postings so _SplitRangeSparseReader fails after ivf_rslm.clusters.bin is mmapped
        (bad_sp_dir / fname).write_bytes(data)
    fd_before2 = _open_fd_count()
    for _ in range(5):
        with pytest.raises(ValueError, match="Sparse postings offsets exceed"):
            RangeBundleReader(bad_sp_dir, verify_etags=False)
    fd_after2 = _open_fd_count()
    assert fd_after2 <= fd_before2 + 1, f"FD leak detected on partial init failure: {fd_before2} -> {fd_after2}"


def test_range_bundle_p2_2_validation_pca_reader_guard_and_fssp_doc_order(tmp_path: Path) -> None:
    """P2-2: Strict nprobe/top_k validation, reader fail-closed on centered+L2 PCA, and synced text docOrder."""
    import struct
    from fast_search.bm25_wire import read_sectioned_container_header

    vecs, queries, texts = _make_clustered_corpus(n_docs=160, dim=384, n_clusters=4, seed=722)
    bdir = tmp_path / "b_p22"
    pack_range_bundle(vecs, texts, bdir, nlist=4, codec="osq_2b", target_dim=256, kmeans_iters=5, max_workers=1)

    with RangeBundleReader(bdir) as reader:
        for bad_np in (0, -1, True, False, "invalid"):
            with pytest.raises(ValueError):
                reader.select_probes(queries[0], nprobe=bad_np)  # type: ignore[arg-type]
        for bad_k in (0, -5, True, False):
            with pytest.raises(ValueError):
                reader.search_dense(queries[0], top_k=bad_k)  # type: ignore[arg-type]
            with pytest.raises(ValueError):
                reader.search_hybrid(queries[0], "dividend", top_k=bad_k)  # type: ignore[arg-type]

    # Tamper ivf_rslm.meta.bin pcaProjection.centered=True with l2Normalize=True -> Reader MUST fail closed!
    meta_p = bdir / "ivf_rslm.meta.bin"
    raw = bytearray(meta_p.read_bytes())
    hdr_len = int(struct.unpack("<Q", raw[8:16])[0])
    hdr = json.loads(raw[16 : 16 + hdr_len].decode("utf-8"))
    hdr["pcaProjection"]["centered"] = True
    hdr["pcaProjection"]["l2Normalize"] = True
    new_hdr = json.dumps(hdr, sort_keys=True, separators=(",", ":")).encode("utf-8")
    first_off = min(int(m["offset"]) for m in hdr["sections"].values())
    assert 16 + len(new_hdr) <= first_off
    meta_p.write_bytes(
        bytes(raw[:8]) + struct.pack("<Q", len(new_hdr)) + new_hdr + b"\x00" * (first_off - 16 - len(new_hdr)) + bytes(raw[first_off:])
    )
    with pytest.raises(ValueError, match="centered=True"):
        RangeBundleReader(bdir, verify_etags=False)

    # Synced docOrder when sparse_leg='fssp0002' coerces sparse_doc_order='bp' -> 'rgp'
    rng = np.random.default_rng(722)
    doc_terms = [
        {int(t): float(w) for t, w in zip(rng.choice(128, size=5, replace=False), rng.uniform(0.8, 2.0, size=5))}
        for _ in range(160)
    ]
    sp_idx = SparseInvertedIndex.build(doc_terms, vocab_size=128)
    fssp_dir = tmp_path / "b_fssp_order"
    pack_range_bundle(
        vecs,
        texts,
        fssp_dir,
        nlist=4,
        codec="osq_2b",
        target_dim=256,
        kmeans_iters=5,
        sparse_leg="fssp0002",
        sparse_index=sp_idx,
        sparse_doc_order="bp",
        max_workers=1,
    )
    _, t_hdr, _ = read_sectioned_container_header(fssp_dir / "text.meta.bin")
    _, s_hdr, _ = read_sectioned_container_header(fssp_dir / "sparse.meta.bin")
    assert s_hdr["docOrder"] == "rgp"
    assert t_hdr["docOrder"] == "rgp"
