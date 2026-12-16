"""Prove the radial IVF path scores on Metal and unsupported layouts stay on CPU."""

import numpy as np
import pytest

from fast_search import vpack
from fast_search.backends import ivf_metal
from fast_search.ivf import IVFPQ4DIndex


def _fixture(**kw):
    rng = np.random.default_rng(812)
    docs = rng.normal(size=(96, 128)).astype(np.float32)
    docs[:, 0] += 16
    docs[1] = docs[0]  # stable duplicate
    docs[2:4] = 0  # sentinel
    index = IVFPQ4DIndex.build(
        docs, nlist=4, residual_mu_c=True, kmeans_iters=3, pq_iters=4, max_threads=1, **kw
    )
    return index, np.stack([docs[0], -docs[0], docs[5], docs[7]])


@pytest.mark.parametrize(
    "options,reason",
    [
        ({"soar_lambda": 1, "soar_spill_frac": 0.25}, "SOAR"),
        ({"radial_comp": False}, "Legacy"),
        ({"doc_ids": np.arange(96)[::-1]}, "custom"),
    ],
)
def test_unsupported_layouts_stay_on_cpu(options, reason):
    index, q = _fixture(**options)
    with pytest.raises(ValueError, match=reason):
        ivf_metal.MetalIVFIndex.from_ivfpq4d(index)
    assert ivf_metal.search_ivfpq4d_metal(index, q, force_metal=True, _fallback_cpu=False) is None
    np.testing.assert_array_equal(index.search(q, use_metal=True)[1], index.search(q)[1])


def test_invalid_queries_preserve_cpu_sentinels():
    index, q = _fixture()
    q[0, 2] = np.nan
    q[2, 3] = np.inf
    assert ivf_metal.search_ivfpq4d_metal(index, q, force_metal=True, _fallback_cpu=False) is None
    scores, ids = index.search(q, use_metal=True)
    np.testing.assert_array_equal(ids[[0, 2]], -1)
    np.testing.assert_array_equal(scores[[0, 2]], np.float32(-1e30))


def test_radial_filters_stay_on_cpu():
    index, q = _fixture()
    assert ivf_metal.search_ivfpq4d_metal(index, q, _fallback_cpu=False) is None
    for filt in ({"allow_ids": [0, 7]}, {"allow_mask": np.arange(96) == 7}):
        assert ivf_metal.search_ivfpq4d_metal(index, q, force_metal=True, _fallback_cpu=False, **filt) is None
        _, ids = index.search(q, top_k=4, use_metal=True, **filt)
        np.testing.assert_array_equal(ids, index.search(q, top_k=4, **filt)[1])
        assert set(ids.ravel()) <= {0, 7, -1}


@pytest.mark.skipif(not vpack.metal_available(), reason="Apple Metal required")
def test_radial_gpu_probe_scoring_and_rerank(monkeypatch):
    index, q = _fixture()
    calls = []
    build = ivf_metal._build_ivf_pq4d_fused_topk_kernel

    def trace(*args, **kwargs):
        kernel, width = build(*args, **kwargs)
        assert kwargs["radial"]

        def record(*, inputs, **config):
            calls.append(np.asarray(inputs[3]))
            return kernel(inputs=inputs, **config)

        return record, width

    monkeypatch.setattr(ivf_metal, "_build_ivf_pq4d_fused_topk_kernel", trace)
    assert np.any((index.slot_scale_bias_f16[:, 1] > 0) & (index.slot_scale_bias_f16[:, 1] < 4))
    s, ids = index.search(q, top_k=96, nprobe=4, use_metal=True, rerank_k=0)
    sr, ir = index.search(q, top_k=96, nprobe=4, cpu_backend="numpy", rerank_k=0)
    np.testing.assert_allclose(
        np.take_along_axis(s, np.argsort(ids), axis=1),
        np.take_along_axis(sr, np.argsort(ir), axis=1), atol=3e-4,
    )
    np.testing.assert_array_equal(np.sort(ids, axis=1), np.broadcast_to(np.arange(96), ids.shape))
    assert np.all(s[(ids == 2) | (ids == 3)] == 0)
    assert np.all(np.argmax(ids == 0, axis=1) < np.argmax(ids == 1, axis=1))
    for probes in (2, 4):
        ex, ix = index.search(q, top_k=5, nprobe=probes, cpu_backend="numpy", rerank_k=96)
        sc, ic = index.search(q, top_k=5, nprobe=probes, use_metal=True, rerank_k=96, rerank_on_cpu=False)
        np.testing.assert_array_equal(ic, ix)
        np.testing.assert_allclose(sc, ex, atol=5e-4)
        truth = np.argsort(-(q @ index.centroids_f32.T), axis=1)[:, :probes]
        np.testing.assert_array_equal(np.sort(calls[-1], axis=1), np.sort(truth, axis=1))
    assert len(calls) == 3


@pytest.mark.skipif(not vpack.metal_available(), reason="Apple Metal required")
def test_batched_centroid_scores_keep_close_probes():
    """The 16th and 17th probes must stay distinct even when their FP16 values tie."""
    import mlx.core as mx  # noqa: PLC0415

    nlist, dim = 19, 128
    cent = np.eye(nlist, dim, dtype=np.float32)
    q = np.repeat(np.linspace(1, 0.5, dim, dtype=np.float32)[None, :], 4, axis=0)
    q[::2, 16] = q[::2, 15] + np.float32(1e-5)
    q[1::2, 16] = q[1::2, 15] - np.float32(1e-5)
    (scores,) = ivf_metal._build_radial_coarse_kernel()(  # guard: allow-fp32
        inputs=[mx.array(q), mx.array(cent)],
        output_shapes=[(4, nlist)],
        output_dtypes=[mx.float32],
        grid=(5 * 128, 4, 1),
        threadgroup=(128, 1, 1),
    )
    np.testing.assert_array_equal(np.asarray(scores), q[:, :nlist])


@pytest.mark.skipif(not vpack.metal_available(), reason="Apple Metal required")
@pytest.mark.parametrize("k", [10, 16])
def test_radial_singleton_lists_do_not_exhaust_one_lane(k):
    docs = np.eye(16, 128, dtype=np.float32)
    idx = IVFPQ4DIndex.build(docs, nlist=16, residual_mu_c=True, max_threads=1)
    np.testing.assert_array_equal(idx.list_sizes, np.ones(16))
    q = np.arange(1, 17, dtype=np.float32) @ docs
    expected = idx.search(q, top_k=k, nprobe=16, use_metal=False, rerank_k=0)
    view = ivf_metal.MetalIVFIndex.from_ivfpq4d(idx)
    scores, ids = view.search(q, top_k=k, nprobe=16, rerank_k=0)
    np.testing.assert_array_equal(ids, expected[1])
    np.testing.assert_allclose(scores, expected[0], atol=3e-4)


@pytest.mark.parametrize("damage", ["centroids", "negative", "count", "row", "rerank"])
def test_reject_malformed_radial_view_before_dispatch(damage):
    idx, _ = _fixture()
    if damage == "centroids":
        idx.centroids_f32 = idx.centroids_f32[:-1]
    elif damage == "negative":
        idx.list_sizes[0] = -1
    elif damage == "count":
        idx.list_sizes[0] += 1
    elif damage == "row":
        idx.slot_vec_idx[0] = idx.num_vectors
    else:
        idx.rerank_fp16 = idx.rerank_fp16[:-1]
    with pytest.raises(ValueError, match="IVF"):
        ivf_metal.MetalIVFIndex.from_ivfpq4d(idx)
