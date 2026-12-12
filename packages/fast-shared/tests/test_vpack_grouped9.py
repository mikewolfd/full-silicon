"""Grouped signed nine-bit planes through native scoring and the public v3 lifecycle."""

import numpy as np
import pytest
from fast_shared import vpack_compressed as vp
from fast_shared import _vpack_grouped9 as g9
from fast_shared import _vpack_pq4d_builder as builder


def fixture(n, dim=128):
    rng = np.random.default_rng(99)
    docs = rng.normal(size=(n, dim)).astype(np.float32)
    docs[::7, :16] = 0
    docs[::11] = 0
    return docs


def reference(docs):
    q = vp.l2_normalize_f32(docs)
    n, dim = q.shape
    blocks = q.reshape(n, dim // 16, 16)
    scale = (np.max(np.abs(blocks), axis=-1) / 255).astype(np.float16)
    scale = np.where(scale > 0, scale, np.float16(1))
    ints = np.rint(blocks / scale[:, :, None].astype(np.float32)).clip(-255, 255).astype(np.int16)
    return (ints * scale[:, :, None].astype(np.float32)).reshape(n, dim)


@pytest.mark.parametrize("external", [False, True])
def test_grouped_public_build_append_reopen_and_filter(tmp_path, external):
    from fast_shared.refspec_bridge import write_vpack
    from fast_shared.retrieval_index import search_compressed_dense

    path = tmp_path / "g.vpack"
    rows = fixture(70)
    opts = dict(mode="pq4d_c16", use_metal=False, rerank_sidecar=external, rerank_precision="grouped9")
    digest = write_vpack(path, rows[:0], **opts)
    q = fixture(5)[1:]
    with vp.open_vpack_v3(path, trusted_sidecar_digest=digest) as h:
        assert h.header["rerankPrecision"] == "grouped9"
        assert h.index.rerank_fp16 is None and h.index.rerank_packed10 is None
        assert np.all(h.search_dense(q, k=2, use_metal=False)[0] == -1)
        assert h.index.append(rows[:48], use_metal=False) == 48
        assert h.index.append(rows[48:], use_metal=False) == 22
        assert h.index.append(rows[:0], use_metal=False) == 0
        digest = vp.write_vpack_v3(path, h.index, rerank_sidecar=external)
    with vp.open_vpack_v3(path, trusted_sidecar_digest=digest) as h:
        p = h.index.rerank_grouped9
        assert p.nbytes == len(rows) * 160 == h.index.total_nbytes - h.index.nbytes
        if external:
            file = tmp_path / h.header["rerankSidecar"]
            assert file.suffix == ".g9" and file.stat().st_size == p.nbytes
        else:
            assert h.header["sections"]["rerank_g9"]["nbytes"] == p.nbytes
        recon = reference(rows)
        np.testing.assert_equal(p.reconstruct(np.arange(len(rows))), recon)
        truth = vp.l2_normalize_f32(q) @ recon.T
        for allowed in (None, [], [5, 3, 5, 8, 11, 16], list(range(0, 70, 2))):
            eligible = (
                np.arange(70, dtype=np.int32) if allowed is None else np.unique(allowed).astype(np.int32)
            )
            for backend in ("numpy", "portable_cpp"):
                ids, s = search_compressed_dense(
                    h,
                    q,
                    k=7,
                    rerank_top_r=70,
                    use_metal=False,
                    cpu_backend=backend,
                    max_threads=4,
                    allow_ids=allowed,
                )
                order = np.lexsort(
                    (np.broadcast_to(eligible, (len(q), len(eligible))), -truth[:, eligible]), axis=1
                )
                wanted = eligible[order[:, :7]]
                np.testing.assert_array_equal(ids[:, : wanted.shape[1]], wanted)
                np.testing.assert_array_equal(ids[:, wanted.shape[1] :], -1)
                np.testing.assert_allclose(
                    s[:, : wanted.shape[1]], np.take_along_axis(truth, wanted, axis=1), atol=2e-6
                )
        mask = np.arange(70) % 3 == 1
        ids, s = h.search_dense(q, k=4, rerank_top_r=6, use_metal=False, allow_mask=mask)
        assert np.all(mask[ids])
        np.testing.assert_allclose(s, np.take_along_axis(truth, ids, axis=1), atol=2e-6)
        with pytest.raises(ValueError, match="disagrees"):
            vp.write_vpack_v3(path, h.index, rerank_precision="packed10")
        with pytest.raises(ValueError, match="override"):
            h.search_dense(q, k=1, rerank_fp16=rows.astype(np.float16))
        with pytest.raises(ValueError, match="dense search"):
            h.search_maxsim(q, k=1, use_metal=False)
        if external:
            off = 0
        else:
            file = path
            off = h.header["sections"]["rerank_g9"]["offset"]
    with file.open("r+b") as f:
        f.seek(off)
        val = f.read(1)
        f.seek(off)
        f.write(bytes([val[0] ^ 1]))
    with pytest.raises(ValueError, match="digest mismatch"):
        vp.open_vpack_v3(path)
    if external:
        with vp.open_vpack_v3(path, load_rerank_sidecar=False) as h:
            assert h.index.packed_refinement is None
        file.unlink()
        with pytest.raises(ValueError, match="Cannot open"):
            vp.open_vpack_v3(path)


def test_bounded_grouped_rows_and_rejections(monkeypatch):
    docs = fixture(55)
    kwargs = dict(codec="pq4d_c16", rerank_precision="grouped9", use_metal=False, pq_iters=2)
    old = vp.CompressedVPackIndex.from_vectors(docs, **kwargs)
    monkeypatch.setattr(builder, "BOUNDED_BUILD_THRESHOLD_BYTES", 0)
    monkeypatch.setattr(builder, "_GROUP", 16)
    new = vp.CompressedVPackIndex.build(docs, **kwargs)
    for name in ("codes_u32", "mu_f32", "codebook_f32", "scale_bias_f16"):
        np.testing.assert_equal(getattr(new, name), getattr(old, name))
    for name in ("high", "low", "scales"):
        np.testing.assert_equal(getattr(new.rerank_grouped9, name), getattr(old.rerank_grouped9, name))
    for overrides in (dict(codec="e8q_c4"), dict(doc_offsets=[0, len(docs)])):
        with pytest.raises(ValueError, match="dense pq4d"):
            vp.CompressedVPackIndex.build(docs, **{**kwargs, **overrides})


@pytest.mark.parametrize("nq,r", [(1, 321), (7, 129)])
def test_grouped_thread_bits_and_sentinels(nq, r):
    docs = fixture(322, 1024)
    p = g9.Grouped9.encode(vp.l2_normalize_f32(docs))
    rng = np.random.default_rng(21)
    queries = vp.l2_normalize_f32(rng.normal(size=(nq, 1024)))
    ids = rng.integers(-1, len(docs) + 2, size=(nq, r), dtype=np.int32)
    ids[:, 0] = -1
    one = p.cpu_scores(queries, ids, "portable_cpp", 1)
    for threads in (2, 4):
        many = p.cpu_scores(queries, ids, "portable_cpp", threads)
        np.testing.assert_equal(many.view(np.uint32), one.view(np.uint32))
    valid = (ids >= 0) & (ids < len(docs))
    scores = queries @ reference(docs).T
    expected = np.take_along_axis(scores, np.where(valid, ids, 0), axis=1)
    np.testing.assert_allclose(one[valid], expected[valid], atol=2e-6)
    assert np.isneginf(one[~valid]).all()


@pytest.mark.skipif(not vp.metal_available(), reason="Apple Metal required")
def test_grouped_metal_public_and_invalid_ids():
    import mlx.core as mx

    docs = fixture(133)
    index = vp.CompressedVPackIndex.build(
        docs, codec="pq4d_c16", rerank_precision="grouped9", use_metal=False
    )
    queries = fixture(17)[1:]
    q = vp.l2_normalize_f32(queries).astype(np.float16).astype(np.float32)
    truth = q @ reference(docs).T
    for allowed in (None, [3, 5, 7, 8, 17]):
        ids, s = index.search_dense(queries, k=4, rerank_top_r=133, use_metal=True, allow_ids=allowed)
        elig = np.arange(133) if allowed is None else np.array(allowed)
        order = np.lexsort((np.broadcast_to(elig, (len(q), len(elig))), -truth[:, elig]), axis=1)
        np.testing.assert_array_equal(ids, elig[order[:, :4]])
        np.testing.assert_allclose(s, np.take_along_axis(truth, ids, axis=1), atol=2e-6)
    q[1, 1] = np.nan
    i, s = index.rerank_grouped9.topk(
        q[:2], np.array([[-1, 1, 200], [0, 1, 2]], np.int32), 3, mx=mx, backend="auto"
    )
    np.testing.assert_array_equal(i, [[1, -1, -1], [-1, -1, -1]])
    np.testing.assert_array_equal(s[i == -1], np.float32(-1e30))
