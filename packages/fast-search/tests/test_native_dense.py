"""Integration tests for the separately installed vpack-py wheel."""

import platform
import sys
import threading

import numpy as np
import pytest

from fast_search.backends import cpu, isa
from fast_search.vpack import open_vpack_v3, write_vpack_v3


def test_missing_wheel(monkeypatch):
    monkeypatch.setitem(sys.modules, "vpack_py", None)
    with pytest.raises(ImportError, match="optional vpack-py"):
        cpu.open_native_dense("unused")


@pytest.fixture
def archive(tmp_path):
    pytest.importorskip("vpack_py")

    def write(codec="osq_4b", precision=None, dim=128, *, sidecar=False):
        path = tmp_path / "dense.vpack"
        rng = np.random.default_rng(107)
        docs = rng.standard_normal((67, dim), dtype=np.float32)
        docs[1] = docs[0]
        docs[-1] = 0
        write_vpack_v3(
            path,
            docs,
            codec=codec,
            use_metal=False,
            pq_iters=3,
            include_rerank_fp16=precision is not None,
            rerank_precision=precision,
            rerank_sidecar=sidecar,
        )
        return path, docs

    return write


@pytest.mark.parametrize(
    "codec,precision",
    [
        ("osq_2b", None),
        ("osq_4b", None),
        ("pq4d_c16", None),
        ("osq_4b", "fp16"),
        ("pq4d_c16", "fp16"),
        ("pq4d_c16", "packed10"),
        ("pq4d_c16", "grouped9"),
    ],
)
def test_native_dense(archive, codec, precision):
    path, docs = archive(codec, precision)
    auto = cpu.open_native_dense(path)
    scalar = cpu.open_native_dense(path, backend="scalar")
    if platform.machine() in ("arm64", "aarch64"):
        assert auto.backend == "neon"
    assert scalar.backend == "scalar"
    q = np.vstack([docs[:4], docs[-1], docs[60:63]])
    depth = len(docs) if precision else 0
    ids, scores = auto.search_dense(q, 7, rerank_top_r=depth)
    with open_vpack_v3(path) as reference:
        ri, rs = reference.search_dense(
            q,
            7,
            use_metal=False,
            use_rerank=bool(depth),
            rerank_top_r=depth,
            max_threads=4,
        )
    np.testing.assert_array_equal(ids, ri)
    np.testing.assert_allclose(scores, rs, atol=1e-4, rtol=0)
    assert list(ids[0, :2]) == [0, 1]
    si, ss = scalar.search_dense(q, 7, rerank_top_r=depth)
    np.testing.assert_array_equal(ids, si)
    np.testing.assert_array_equal(scores, ss)

    # Last partial word includes dirty padding. Only the zero vector is eligible.
    mask = np.array([0, 0xFFFFFFFFFFFFFFFC], np.uint64)
    ii, sc = auto.search_dense(q[0], 3, rerank_top_r=depth, allow_bitset=mask)
    np.testing.assert_array_equal(ii, [66, -1, -1])
    np.testing.assert_array_equal(sc, np.array([0, -1e30, -1e30], np.float32))
    bad = q[:3].copy()
    bad[:, -1] = [np.nan, np.inf, -np.inf]
    ii, sc = auto.search_dense(bad, 3, rerank_top_r=depth)
    assert np.all(ii == -1) and np.all(sc == np.float32(-1e30))


@pytest.mark.parametrize("dim", [384, 1024, 1536])
def test_width_and_fallback(archive, dim, monkeypatch):
    path, docs = archive(dim=dim)

    def forbidden(*args, **kwargs):
        pytest.fail("native query attempted to compile a C++ kernel")

    monkeypatch.setattr(cpu, "_compile_shared_kernel", forbidden)
    monkeypatch.setattr(isa, "_find_cxx_compiler", forbidden)
    other = "neon" if platform.machine() in ("x86_64", "AMD64") else "avx2"
    fallback = cpu.open_native_dense(path, backend=other)
    assert fallback.backend == "scalar"
    auto = cpu.open_native_dense(path)
    for a, b in zip(
        auto.search_dense(docs[:64]), fallback.search_dense(docs[:64]), strict=True
    ):
        np.testing.assert_array_equal(a, b)


def test_invalid_requests(archive):
    path, docs = archive()
    index = cpu.open_native_dense(path)
    for options in (
        {"allow_bitset": np.zeros(1, np.uint64)},
        {"k": 0},
        {"k": 68},
        {"rerank_top_r": 8},
    ):
        with pytest.raises(ValueError):
            index.search_dense(docs, **options)
    with pytest.raises(ValueError):
        index.search_dense(docs[0, :-1])
    with pytest.raises(ValueError):
        cpu.open_native_dense(path, backend="unknown")
    path.write_bytes(path.read_bytes()[:-10])
    with pytest.raises(ValueError):
        cpu.open_native_dense(path)


def test_detaches_gil(archive):
    # With automatic thread switching disabled, a waiting thread can only
    # run during the native call if the extension releases the interpreter.
    path, docs = archive(dim=1024)
    index = cpu.open_native_dense(path)._index
    data = np.tile(docs, (16, 1)).tobytes()
    ready, start, ran = threading.Event(), threading.Event(), threading.Event()

    def observer():
        ready.set()
        start.wait()
        ran.set()

    thread = threading.Thread(target=observer)
    thread.start()
    ready.wait()
    previous = sys.getswitchinterval()
    try:
        sys.setswitchinterval(10)
        start.set()
        index.search(data, 5, 0, None)
        assert ran.is_set()
    finally:
        sys.setswitchinterval(previous)
        thread.join()


def test_parallel_tail_and_thread_limits(archive, monkeypatch):
    path, docs = archive(dim=1024)
    q = np.tile(docs, (5, 1))[:331]
    one = cpu.open_native_dense(path, max_threads=1)
    reference = one.search_dense(q, return_active=True)
    assert reference[2] == one.max_threads == 1
    for mode in ("scalar", "auto"):
        parallel = cpu.open_native_dense(path, backend=mode, max_threads=999)
        assert 1 <= parallel.max_threads <= 4
        for b in (0, 1, 2, 5, 17, len(q)):
            ids, scores, active = parallel.search_dense(q[:b], return_active=True)
            assert int(b > 0) <= active <= min(parallel.max_threads, b)
            if b == len(q) and parallel.max_threads > 1:
                assert active > 1
            np.testing.assert_array_equal(ids, reference[0][:b])
            np.testing.assert_array_equal(scores, reference[1][:b])
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    assert cpu.open_native_dense(path).max_threads <= 2
    monkeypatch.setenv("RAYON_NUM_THREADS", "1")
    assert cpu.open_native_dense(path).max_threads == 1
    with pytest.raises(ValueError):
        cpu.open_native_dense(path, max_threads=0)


def test_fp16_sidecar_integrity(archive):
    path, docs = archive(precision="fp16", sidecar=True)
    sidecar = path.with_suffix(".rerank.f16")
    index = cpu.open_native_dense(path, sidecar=sidecar)
    query = docs[7]
    ids, scores = index.search_dense(query, 5, rerank_top_r=len(docs))
    with open_vpack_v3(path) as reference:
        ri, rs = reference.search_dense(
            query, 5, use_metal=False, use_rerank=True, rerank_top_r=len(docs)
        )
    np.testing.assert_array_equal(ids, ri)
    np.testing.assert_allclose(scores, rs, atol=1e-4, rtol=0)
    sidecar.write_bytes(bytes(sidecar.stat().st_size))
    with pytest.raises(ValueError, match="sidecar digest mismatch"):
        cpu.open_native_dense(path, sidecar=sidecar)
    stage_one = cpu.open_native_dense(path)
    np.testing.assert_array_equal(
        stage_one.search_dense(query)[0], index.search_dense(query)[0]
    )
    with pytest.raises(ValueError, match="missing rerank payload"):
        stage_one.search_dense(query, 5, rerank_top_r=len(docs))


def test_vector_space(tmp_path):
    pytest.importorskip("vpack_py")
    tag = "emb2_q512_qr_v1"
    docs = np.eye(512, dtype=np.float32)[:32]
    path = tmp_path / "tagged.vpack"
    write_vpack_v3(
        path, docs, vector_space=tag, codec="pq4d_c16", use_metal=False, pq_iters=2
    )
    index = cpu.open_native_dense(path)
    for space in (None, "unknown"):
        with pytest.raises(ValueError, match="Vector space mismatch"):
            index.search_dense(docs[0], query_vector_space=space)
    ids, _ = index.search_dense(docs[0], 1, rerank_top_r=32, query_vector_space=tag)
    assert ids[0] == 0
    path.write_bytes(path.read_bytes().replace(tag.encode(), b"x" * len(tag)))
    with pytest.raises(ValueError, match="unsupported vector space"):
        cpu.open_native_dense(path)


@pytest.mark.parametrize("codec", ["osq_2b", "pq4d_c16"])
def test_shortlist_winner(tmp_path, codec):
    """7-bit ties and 6-bit rounding can both hide the true top candidate."""
    pytest.importorskip("vpack_py")
    from fast_search.codecs.common import rotate_v3_vectors
    from fast_search.codecs.osq import OsqIndex
    from fast_search.vpack import CompressedVPackIndex

    basis = np.eye(128, dtype=np.float32)
    q_rot = np.zeros(128, np.float32)
    if codec == "osq_2b":
        # Only candidate 25 differs. A k+24 shortlist drops it on the tie.
        data = OsqIndex.build(basis[:26], codec=codec, include_rerank_fp16=False)
        data.mu_f32.fill(0)
        data.scale_bias_f16[:] = [1 / 16, -0.5]
        data.codes_packed.fill(0)
        data.codes_packed[0, 0, :25] = 0x02
        data.codes_packed[0, 0, 25] = 0x32
        q_rot[[0, 2]] = [1, 0.003]
        winner = 25
    else:
        # Candidate 1 rounds to zero in all 32 groups and falls outside
        # the statistical band. Full rescoring recovers it.
        cb = np.zeros((16, 4), np.float32)
        cb[:4, 0] = [0, 0.49 / 63, 0.51 / 63, 1]
        codes = np.array([[0x22222222, 0x222222, 0, 0], [0x11111111] * 4], np.uint32)
        data = CompressedVPackIndex(
            codec=codec,
            dim=128,
            fwht_seed=42,
            mu_f32=np.zeros_like(q_rot),
            codes_u32=codes,
            codebook_f32=cb,
            scale_bias_f16=np.array([[1, -0.5]] * 2, np.float16),
        )
        q_rot[::4] = 1
        winner = 1
    q_rot /= np.linalg.norm(q_rot)
    query = rotate_v3_vectors(basis, seed=data.fwht_seed) @ q_rot
    path = tmp_path / "boundary.vpack"
    write_vpack_v3(path, data, include_rerank_fp16=False, use_metal=False)
    with open_vpack_v3(path) as reference:
        ri, rs = reference.search_dense(query, 1, use_rerank=False, use_metal=False)
    assert ri.item() == winner
    for backend in ("auto", "scalar"):
        ids, scores = cpu.open_native_dense(path, backend=backend).search_dense(
            query, 1
        )
        np.testing.assert_array_equal(ids, ri)
        np.testing.assert_allclose(scores, rs, atol=1e-4, rtol=0)


def test_legacy_pq4d_refused_at_open(tmp_path):
    pytest.importorskip("vpack_py")
    from fast_search.vpack import CompressedVPackIndex

    path = tmp_path / "legacy.vpack"
    legacy = CompressedVPackIndex(
        codec="pq4d_c16",
        dim=128,
        fwht_seed=42,
        mu_f32=np.zeros(128, np.float32),
        codes_u32=np.zeros((2, 4), np.uint32),
        codebook_f32=np.zeros((16, 4), np.float32),
    )
    write_vpack_v3(path, legacy, include_rerank_fp16=False, use_metal=False)
    with pytest.raises(ValueError, match="PQ4D requires scale_bias_f16"):
        cpu.open_native_dense(path)


def test_tagged_pca_uses_input_width(tmp_path):
    pytest.importorskip("vpack_py")
    tag = "emb2_q512_qr_v1"
    docs = np.random.default_rng(710).standard_normal((640, 512), dtype=np.float32)
    path = tmp_path / "pca.vpack"
    write_vpack_v3(
        path,
        docs,
        codec="osq_4b",
        use_metal=False,
        pca_dim=128,
        include_rerank_fp16=False,
        vector_space=tag,
    )
    index = cpu.open_native_dense(path)
    assert index.dim == 512
    with pytest.raises(ValueError, match="Vector space mismatch"):
        index.search_dense(docs[0])
    with open_vpack_v3(path) as ref:
        ri, rs = ref.search_dense(docs[0], 5, use_rerank=False, use_metal=False)
    ids, scores = index.search_dense(docs[0], 5, query_vector_space=tag)
    np.testing.assert_array_equal(ids, ri)
    np.testing.assert_allclose(scores, rs, atol=1e-4, rtol=0)


@pytest.mark.parametrize("depth", [0, 128])
def test_pq4d_fp16_boundary(tmp_path, depth):
    """Near ties at the tenth result expose different query rounding."""
    pytest.importorskip("vpack_py")
    rng = np.random.default_rng(5701)
    docs = rng.standard_normal((2051, 128), dtype=np.float32)
    queries = rng.standard_normal((812, 128), dtype=np.float32)[[43, 88, 522, 710, 811]]
    path = tmp_path / "pq.vpack"
    write_vpack_v3(
        path,
        docs,
        codec="pq4d_c16",
        use_metal=False,
        pq_iters=4,
        include_rerank_fp16=True,
        rerank_precision="fp16",
    )
    native = cpu.open_native_dense(path)
    with open_vpack_v3(path) as ref:
        for limit in (None, 512):
            mask = None
            allowed = None
            if limit:
                allowed = np.arange(limit, dtype=np.int32)
                mask = np.zeros((len(docs) + 63) // 64, np.uint64)
                mask[: limit // 64] = np.iinfo(np.uint64).max
            ri, rs = ref.search_dense(
                queries,
                10,
                allow_ids=allowed,
                use_metal=False,
                use_rerank=bool(depth),
                rerank_top_r=depth,
                max_threads=4,
            )
            ids, scores = native.search_dense(
                queries, 10, rerank_top_r=depth, allow_bitset=mask
            )
            np.testing.assert_array_equal(ids, ri)
            np.testing.assert_allclose(scores, rs, atol=1e-4, rtol=0)


@pytest.mark.parametrize("precision", ["fp16", "packed10", "grouped9"])
def test_pq4d_filtered_paths(tmp_path, precision):
    pytest.importorskip("vpack_py")
    rng = np.random.default_rng(241)
    docs = rng.standard_normal((2112, 256), dtype=np.float32) + np.float32(0.2)
    queries = rng.standard_normal((3, 256), dtype=np.float32)
    path = tmp_path / "filtered.vpack"
    write_vpack_v3(
        path,
        docs,
        codec="pq4d_c16",
        use_metal=False,
        pq_iters=4,
        include_rerank_fp16=True,
        rerank_precision=precision,
    )
    native = cpu.open_native_dense(path)
    with open_vpack_v3(path) as ref:
        for width, count in ((1, 37), (2, 256), (3, 2050)):
            mask = np.zeros(len(docs), dtype=bool)
            mask[rng.choice(len(docs), count, replace=False)] = True
            words = np.packbits(mask, bitorder="little").view(np.uint64)
            q = queries[:width]
            ids, scores = native.search_dense(
                q, 10, rerank_top_r=128, allow_bitset=words
            )
            ri, rs = ref.search_dense(
                q,
                10,
                allow_mask=mask,
                use_metal=False,
                use_rerank=True,
                rerank_top_r=128,
                max_threads=4,
            )
            np.testing.assert_array_equal(ids, ri)
            np.testing.assert_allclose(scores, rs, atol=1e-4, rtol=0)
    huge = np.zeros(256, np.float32)
    huge[0] = 1e20
    zero = np.zeros_like(huge)
    ids, scores = native.search_dense(huge, 5)
    assert (ids >= 0).all()
    np.testing.assert_array_equal(ids, native.search_dense(zero, 5)[0])
    assert np.isfinite(scores).all()
    huge[0] = np.inf
    assert (native.search_dense(huge, 5)[0] == -1).all()
