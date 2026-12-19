"""Apple Metal GPU tests for exact final-stage top-K selection (`fs-n7un`).

Metal availability is checked inside an autouse fixture (never at module collection time)
so pure-CPU pytest discovery never imports `mlx`.
"""

from __future__ import annotations

import numpy as np
import pytest

from fast_search import vpack as vp
from fast_search.backends import cpu as ck
from fast_search.backends.cpu import exact_topk_rows
from fast_search.backends.ivf_metal import _pack_ivf_keys_u64, _pack_ivf_keys_u64_mlx
from fast_search.ivf import IVFPQ4DIndex

_SPECIALS = np.array(
    [np.nan, -np.nan, 0.0, -0.0, np.inf, -np.inf, 1.0, -1.0, 1e-45, -1e-45, 3.0e38, -3.0e38],
    dtype=np.float32,
)


@pytest.fixture(autouse=True)
def _require_metal() -> None:
    if not vp.metal_available():
        pytest.skip("Apple Metal required")


def _forced_row_loop(monkeypatch: pytest.MonkeyPatch, fn):
    """Run `fn` on the pre-`fs-n7un` selection: host per-row lexsort, no device final top-K."""
    with monkeypatch.context() as mp:
        mp.setattr(ck, "EXACT_TOPK_VECTOR_MIN_ROWS", 1 << 30)
        mp.setattr(vp, "FINAL_TOPK_METAL", "off")
        return fn()


@pytest.fixture(params=["off", "kernel", "mlx"])
def device_mode(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    """Final top-K on the host (Part A) or on the GPU (custom kernel / MLX primitives)."""
    monkeypatch.setattr(vp, "FINAL_TOPK_METAL", request.param)
    return request.param


def _tied_docs(n: int, dim: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    base = vp.l2_normalize_f32(rng.standard_normal((n // 4, dim)).astype(np.float32))
    docs = np.repeat(base, 4, axis=0)  # every vector appears four times -> exact score ties
    queries = vp.l2_normalize_f32(
        base[rng.integers(0, len(base), 16)] + 0.05 * rng.standard_normal((16, dim)).astype(np.float32)
    )
    return docs, queries


def test_pack_ivf_keys_u64_mlx_matches_numpy_exact() -> None:
    """Device `_pack_ivf_keys_u64_mlx` used for Part C Rule-3 saturation matches CPU exactly."""
    mx = vp._resolve_use_metal(True)
    sc = np.tile(_SPECIALS, (2, 1))
    ids = np.arange(sc.size, dtype=np.int64).reshape(sc.shape)
    ids[0, 0] = -1
    ids[1, -1] = -1
    got = np.array(_pack_ivf_keys_u64_mlx(mx, mx.array(sc), mx.array(ids)), dtype=np.uint64)
    want = np.where(ids >= 0, _pack_ivf_keys_u64(sc, np.where(ids >= 0, ids, 0).astype(np.uint32)), np.uint64(0))
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("rerank_on_cpu", [False, True])
@pytest.mark.parametrize("custom_ids", [False, True])
def test_metal_ivf_final_topk_matches_row_loop(
    monkeypatch: pytest.MonkeyPatch, rerank_on_cpu: bool, custom_ids: bool, device_mode: str
) -> None:
    docs, queries = _tied_docs(2048, 128, 5)
    queries64 = np.tile(queries, (4, 1))  # Q=64, top_k=10 -> 640 >= 512 vectorization gate
    doc_ids = (np.arange(len(docs), dtype=np.int64) * 3 + 11) if custom_ids else None
    idx = IVFPQ4DIndex.build(docs, nlist=8, kmeans_iters=4, pq_iters=4, doc_ids=doc_ids)
    for rerank_k in (0, 64):
        def run(rk: int = rerank_k):
            return idx.search(
                queries64, top_k=10, nprobe=4, rerank_k=rk, use_metal=True, rerank_on_cpu=rerank_on_cpu
            )

        got, want = run(), _forced_row_loop(monkeypatch, run)
        np.testing.assert_array_equal(got[1], want[1])
        np.testing.assert_array_equal(got[0].view(np.uint32), want[0].view(np.uint32))
        tied = got[0][:, :-1] == got[0][:, 1:]
        assert tied.any(), "fixture must produce exact ties"
        assert np.all(got[1][:, :-1][tied] < got[1][:, 1:][tied])  # ascending ids within ties


@pytest.mark.parametrize("mma_escape", [False, True])
def test_metal_vpack_dense_final_topk_matches_row_loop(
    monkeypatch: pytest.MonkeyPatch, mma_escape: bool, device_mode: str
) -> None:
    docs, queries = _tied_docs(2048, 128, 9)
    idx = vp.CompressedVPackIndex.build(docs, codec="pq4d_c16", include_rerank_fp16=True, pq_iters=4, use_metal=False)

    def run():
        return idx.search_dense(
            queries, k=10, rerank_top_r=64, use_metal=True, rerank_on_cpu=False, mma_escape=mma_escape
        )

    got, want = run(), _forced_row_loop(monkeypatch, run)
    np.testing.assert_array_equal(got[0], want[0])
    np.testing.assert_array_equal(got[1].view(np.uint32), want[1].view(np.uint32))


@pytest.mark.parametrize("rerank_on_cpu", [False, True])
@pytest.mark.parametrize("n_tok", [600, 4000])  # direct FP16 path / Stage-1 + batched rerank path
def test_metal_vpack_maxsim_final_topk_matches_row_loop(
    monkeypatch: pytest.MonkeyPatch, rerank_on_cpu: bool, n_tok: int, device_mode: str
) -> None:
    rng = np.random.default_rng(13)
    toks = vp.l2_normalize_f32(rng.standard_normal((n_tok, 128)).astype(np.float32))
    docs = np.concatenate([toks, toks])  # second half repeats the first -> tied documents
    offs = np.arange(0, 2 * n_tok + 1, 8 if n_tok % 8 == 0 else 6, dtype=np.int32)
    idx = vp.CompressedVPackIndex.build(
        docs, codec="pq4d_c16", doc_offsets=offs, include_rerank_fp16=True, pq_iters=4, use_metal=False
    )
    noise = 0.05 * rng.standard_normal((8, 4, 128)).astype(np.float32)
    q = vp.l2_normalize_f32(toks[rng.integers(0, n_tok, (8, 4))] + noise)

    def run():
        return idx.search_maxsim(q, k=10, rerank_top_r=48, use_metal=True, rerank_on_cpu=rerank_on_cpu)

    got, want = run(), _forced_row_loop(monkeypatch, run)
    np.testing.assert_array_equal(got[0], want[0])
    np.testing.assert_array_equal(got[1].view(np.uint32), want[1].view(np.uint32))


def test_metal_rerank_sorts_ties_by_doc_id() -> None:
    mx = vp._resolve_use_metal(True)
    rng = np.random.default_rng(17)
    dim, n_docs = 128, 64
    tok = vp.l2_normalize_f32(rng.standard_normal((4, dim)).astype(np.float32))
    docs_tok = np.tile(tok, (n_docs, 1))  # every document has identical tokens -> all scores tie
    offs = np.arange(0, 4 * n_docs + 1, 4, dtype=np.int32)
    q = tok[:2].astype(np.float16)
    s1 = rng.standard_normal((n_docs,)).astype(np.float32)
    runs = set()
    for _ in range(5):
        d, s = vp.rerank_maxsim_fp16_metal(
            mx.array(s1), mx.array(q), mx.array(docs_tok.astype(np.float16)), mx.array(offs), top_r=32, top_k=10
        )
        d, s = np.array(d), np.array(s)
        assert np.all(s == s[0])
        assert np.all(np.diff(d.astype(np.int64)) > 0)  # ascending doc ids among equal scores
        runs.add(tuple(d.tolist()))
    assert len(runs) == 1
    cand = np.argpartition(-s1, 31)[:32]
    assert list(runs)[0] == tuple(np.sort(cand)[:10].tolist())

    b_q = 3
    d2, s2 = vp.rerank_maxsim_fp16_metal(
        mx.array(np.tile(s1, (b_q, 1))),
        mx.array(np.tile(q[None], (b_q, 1, 1))),
        mx.array(docs_tok.astype(np.float16)),
        mx.array(offs),
        top_r=32,
        top_k=10,
    )
    assert np.array(d2).tolist() == [list(list(runs)[0])] * b_q

    dense_docs = np.tile(tok[:1], (n_docs, 1)).astype(np.float16)
    di, ds = vp.rerank_dense_fp16_metal(mx.array(s1), mx.array(tok[0].astype(np.float16)), mx.array(dense_docs), top_r=32, top_k=10)
    assert np.array(di).tolist() == list(list(runs)[0])


def _stage1_reference(sc: np.ndarray, ids: np.ndarray, k: int):
    """MetalIVF no-rerank selection before Part C: Stage-1 key argpartition (NaN first), then host lexsort."""
    b = sc.view(np.uint32).copy()
    b[b == 0x80000000] = 0
    ordk = np.where(b >> 31 == 1, ~b, b | np.uint32(0x80000000)).astype(np.uint64)
    ordk[np.isnan(sc)] = 0xFFFFFFFF
    key = (ordk << np.uint64(32)) | (np.uint64(0xFFFFFFFF) - ids.astype(np.uint64))
    key[ids == 0xFFFFFFFF] = 0
    sel = np.argsort(key, axis=1)[:, ::-1][:, :k]
    s_sc, s_id = np.take_along_axis(sc, sel, 1), np.take_along_axis(ids, sel, 1)
    return exact_topk_rows(s_sc, s_id, k, valid=s_id != 0xFFFFFFFF, id_dtype=np.int64)


@pytest.mark.parametrize("mode", ["kernel", "mlx"])
def test_final_topk_metal_matches_host_on_adversarial_rows(monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    mx = vp._resolve_use_metal(True)
    monkeypatch.setattr(vp, "FINAL_TOPK_METAL", mode)
    monkeypatch.setattr(vp, "FINAL_TOPK_METAL_MAX_COLS", 2048)
    rng = np.random.default_rng(31)
    r_buckets = (16, 48, 96, 192, 400, 768, 1200)
    for t in range(160):
        q = int(rng.integers(1, 9))
        r_hi = r_buckets[t % len(r_buckets)]
        r = int(rng.integers(max(1, r_hi // 2), r_hi + 1))
        k = int(rng.integers(1, 40))
        sc = rng.choice(_SPECIALS, (q, r)) if t % 2 else np.round(rng.standard_normal((q, r)), 1).astype(np.float32)
        kind = t % 4
        if kind in (0, 3):  # uint32 ids with invalid sentinels; 3 = Stage-1 (Part C) semantics
            k = min(k, 16) if kind == 3 else k
            oi64 = (t % 8) >= 4
            ids = np.stack([rng.permutation(10**6)[:r] for _ in range(q)]).astype(np.uint32)
            ids[rng.random((q, r)) < 0.2] = 0xFFFFFFFF
            dev = vp.final_topk_metal(
                mx, mx.array(sc), mx.array(ids), k, drop_invalid=True, stage1_nan_first=kind == 3, out_i64=oi64
            )
            want = _stage1_reference(sc, ids, min(k, r)) if kind == 3 else exact_topk_rows(
                sc, ids, k, valid=ids != 0xFFFFFFFF, id_dtype=np.int64)
            if oi64:
                got_i = np.array(dev[0], dtype=np.int64)
            else:
                got_i = np.array(dev[0]).astype(np.int64)
                got_i[got_i == 0xFFFFFFFF] = -1
        elif kind == 1:  # signed int32 ids, including negatives
            ids = np.stack([rng.permutation(np.arange(-50, 10**5))[:r] for _ in range(q)]).astype(np.int32)
            dev = vp.final_topk_metal(mx, mx.array(sc), mx.array(ids), k)
            want = exact_topk_rows(sc, ids, k)
            got_i = np.array(dev[0]).view(np.int32)
        else:  # ids are column positions
            dev = vp.final_topk_metal(mx, mx.array(sc), None, k)
            want = exact_topk_rows(sc, np.arange(r, dtype=np.int32), k)
            got_i = np.array(dev[0]).astype(np.int64)
        w = min(k, r)
        np.testing.assert_array_equal(got_i[:, :w], want[0][:, :w])
        np.testing.assert_array_equal(np.array(dev[1])[:, :w].view(np.uint32), want[1][:, :w].view(np.uint32))


@pytest.mark.parametrize("rerank_k", [0, 64])
def test_metal_ivf_device_topk_keeps_nan_query_semantics(
    monkeypatch: pytest.MonkeyPatch, device_mode: str, rerank_k: int
) -> None:
    """Called directly (the drop-in wrapper reroutes non-finite queries), a NaN row must match the host path."""
    docs, queries = _tied_docs(2048, 128, 7)
    idx = IVFPQ4DIndex.build(docs, nlist=8, kmeans_iters=4, pq_iters=4)
    idx.search(queries, top_k=10, nprobe=4, use_metal=True)
    metal_idx = idx._metal_ivf_cache[1]
    q = queries.copy()
    q[3] = np.nan

    def run():
        return metal_idx.search(q, top_k=10, nprobe=4, rerank_k=rerank_k, rerank_on_cpu=False)

    got, want = run(), _forced_row_loop(monkeypatch, run)
    np.testing.assert_array_equal(got[1], want[1])
    np.testing.assert_array_equal(got[0].view(np.uint32), want[0].view(np.uint32))


def test_metal_rerank_tie_break_on_mixed_scores() -> None:
    """`_topk_desc_by_id_metal` on device: distinct, tied, negative, +-inf and NaN scores in lexsort order."""
    mx = vp._resolve_use_metal(True)
    rng = np.random.default_rng(41)
    for _ in range(40):
        q, r = int(rng.integers(1, 6)), int(rng.integers(2, 300))
        k = int(rng.integers(1, r + 1))
        sc = rng.choice(np.concatenate([_SPECIALS, np.array([0.5, 0.5, -2.0], np.float32)]), (q, r))
        ids = np.stack([rng.permutation(10**5)[:r] for _ in range(q)]).astype(np.uint32)
        d, s = vp._topk_desc_by_id_metal(mx, mx.array(sc), mx.array(ids), k)
        d, s = np.array(d), np.array(s)
        for i in range(q):
            o = np.lexsort((ids[i], -sc[i]))[:k]
            np.testing.assert_array_equal(d[i], ids[i][o])
            np.testing.assert_array_equal(s[i].view(np.uint32), sc[i][o].view(np.uint32))


def test_metal_ivf_part_c_zero_norm_empty_lists_and_stage1_k_gt_16_fallback(
    monkeypatch: pytest.MonkeyPatch, device_mode: str
) -> None:
    """Part C edge cases: zero-norm sentinels, empty lists, non-identity ids, and `stage1_k > 16` fallback."""
    rng = np.random.default_rng(43)
    base = vp.l2_normalize_f32(rng.standard_normal((12, 128)).astype(np.float32))
    docs = np.repeat(base, 40, axis=0)  # only 12 distinct directions with nlist=32 -> empty lists
    docs[:8] = 0.0  # zero-norm sentinel docs
    queries = vp.l2_normalize_f32(base[:8] + 0.02 * rng.standard_normal((8, 128)).astype(np.float32))
    for custom_ids in (False, True):
        doc_ids = (np.arange(len(docs), dtype=np.int64) * 9 + 2) if custom_ids else None
        idx = IVFPQ4DIndex.build(docs, nlist=32, kmeans_iters=4, pq_iters=4, doc_ids=doc_ids)
        for top_k in (10, 16, 20):  # 10/16 hit Part C; 20 exercises clean fallback for stage1_k > 16
            def run(k: int = top_k):
                return idx.search(queries, top_k=k, nprobe=4, rerank_k=0, use_metal=True, rerank_on_cpu=False)

            got, want = run(), _forced_row_loop(monkeypatch, run)
            np.testing.assert_array_equal(got[1], want[1])
            np.testing.assert_array_equal(got[0].view(np.uint32), want[0].view(np.uint32))


def test_final_topk_metal_invalid_ids_and_mlx_signed_drop_invalid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`final_topk_metal` rejects bad `ids` shape/dtype; `_final_topk_mlx` matches kernel on signed + drop_invalid."""
    mx = vp._resolve_use_metal(True)
    scores_2x2 = mx.array(np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32))
    assert vp.final_topk_metal(mx, scores_2x2, mx.array(np.array([0, 1], dtype=np.int32)), 1) is None
    assert vp.final_topk_metal(mx, scores_2x2, mx.array(np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32)), 1) is None
    assert vp.final_topk_metal(mx, scores_2x2, mx.array(np.array([[0, 1], [2, 3]], dtype=np.int64)), 1) is None

    # Signed int32 with negative valid IDs, (NaN, INT32_MAX), and -1 (0xFFFFFFFF) dropped sentinels.
    sc_np = np.array(
        [
            [np.nan, 1.0, 2.0, -1.0],
            [1.0, 2.0, np.nan, -5.0],
        ],
        dtype=np.float32,
    )
    id_np = np.array(
        [
            [2147483647, -1, -5, -1],
            [-1, -5, 2147483647, -1],
        ],
        dtype=np.int32,
    )
    sc_mx = mx.array(sc_np)
    id_mx = mx.array(id_np)
    for k in (2, 3):
        for s1 in (False, True):
            monkeypatch.setattr(vp, "FINAL_TOPK_METAL", "kernel")
            ki, ks = vp.final_topk_metal(mx, sc_mx, id_mx, k, drop_invalid=True, stage1_nan_first=s1, out_i64=True)
            monkeypatch.setattr(vp, "FINAL_TOPK_METAL", "mlx")
            mi, ms = vp.final_topk_metal(mx, sc_mx, id_mx, k, drop_invalid=True, stage1_nan_first=s1, out_i64=True)
            mx.eval(ki, ks, mi, ms)
            np.testing.assert_array_equal(np.asarray(mi, dtype=np.int64), np.asarray(ki, dtype=np.int64))
            np.testing.assert_array_equal(
                np.asarray(ms, dtype=np.float32).view(np.uint32),
                np.asarray(ks, dtype=np.float32).view(np.uint32),
            )
            assert np.asarray(mi, dtype=np.int64)[0, 0] == -5
            assert np.asarray(mi, dtype=np.int64)[1, 0] == -5
            assert np.asarray(mi, dtype=np.int64)[1, 1] == 2147483647
