"""Exact final-stage top-K selection (`fs-n7un`).

CPU checks compare `exact_topk_rows` with the per-row `np.lexsort` loops it
replaced. Metal checks compare each rewired search path with the same path
forced back onto the per-row loop, and pin the device tie-break.
"""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest

from fast_search import vpack as vp
from fast_search.backends import cpu as ck
from fast_search.backends.cpu import desc_score_key_u32, exact_topk_rows
from fast_search.ivf import IVFPQ4DIndex

_SPECIALS = np.array(
    [np.nan, -np.nan, 0.0, -0.0, np.inf, -np.inf, 1.0, -1.0, 1e-45, -1e-45, 3.0e38, -3.0e38],
    dtype=np.float32,
)


def _row_loop(scores, ids, k, valid=None, drop_nan=False, id_dtype=np.int32):
    """The per-row loop shape every rewired call site used before `fs-n7un`."""
    q_n, n = scores.shape
    ids2 = np.broadcast_to(ids, scores.shape)
    out_i = np.full((q_n, k), -1, dtype=id_dtype)
    out_s = np.full((q_n, k), -1e30, dtype=np.float32)
    for qi in range(q_n):
        keep = np.ones(n, dtype=bool) if valid is None else valid[qi].copy()
        if drop_nan:
            keep &= ~np.isnan(scores[qi])
        if not keep.any():
            continue
        s, i = scores[qi][keep], ids2[qi][keep]
        order = np.lexsort((i, -s))[:k]
        out_i[qi, : order.size] = i[order]
        out_s[qi, : order.size] = s[order]
    return out_i, out_s


@pytest.fixture(params=["auto", "stable", "partition"])
def select_path(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    """Run a test under the shipped gates, and with the packed paths forced on small inputs."""
    if request.param != "auto":
        monkeypatch.setattr(ck, "EXACT_TOPK_VECTOR_MIN_ROWS", 2)
        monkeypatch.setattr(ck, "EXACT_TOPK_VECTOR_MIN_ELEMS", 0)
        monkeypatch.setattr(ck, "_EXACT_TOPK_PARTITION_MIN_ELEMS", 1 if request.param == "partition" else 1 << 30)
    return request.param


def _assert_bit_equal(got, want):
    np.testing.assert_array_equal(got[0], want[0])
    np.testing.assert_array_equal(
        np.asarray(got[1], np.float32).view(np.uint32), np.asarray(want[1], np.float32).view(np.uint32)
    )


def _adversarial_case(rng, q_n):
    n = int(rng.integers(0, 96))
    k = int(rng.integers(1, 40))
    mode = int(rng.integers(0, 3))
    if mode == 0:
        sc = rng.standard_normal((q_n, n)).astype(np.float32)
    elif mode == 1:
        sc = rng.choice(_SPECIALS, size=(q_n, n))
    else:
        sc = rng.integers(-2, 3, size=(q_n, n)).astype(np.float32)
    kind = int(rng.integers(0, 6))
    if kind == 0:  # identity-like unique int32 ids
        ids, id_dtype = np.argsort(rng.random((q_n, n)), axis=1).astype(np.int32), np.int32
    elif kind == 1:  # duplicated ids -> equal packed keys
        ids, id_dtype = rng.integers(0, 4, size=(q_n, n)).astype(np.int32), np.int32
    elif kind == 2:  # 0xFFFFFFFF sentinels mixed into uint32 ids
        ids = rng.integers(0, 2**32, size=(q_n, n), dtype=np.uint64).astype(np.uint32)
        ids[rng.random((q_n, n)) < 0.3] = np.uint32(0xFFFFFFFF)
        id_dtype = np.int64
    elif kind == 3:  # non-identity custom doc ids beyond 32 bits
        ids, id_dtype = rng.integers(-(2**40), 2**40, size=(q_n, n)).astype(np.int64), np.int64
    elif kind == 4:  # negative int64 ids that still fit in int32
        ids, id_dtype = rng.integers(-50, 50, size=(q_n, n)).astype(np.int64), np.int64
    else:  # one shared id row
        ids, id_dtype = np.arange(n, dtype=np.int32)[::-1].copy(), np.int32
    valid = None if rng.random() < 0.4 else rng.random((q_n, n)) < 0.75
    if valid is not None and q_n > 1:
        valid[0] = False  # empty list
    return sc, ids, k, valid, bool(rng.random() < 0.3), id_dtype


def test_desc_score_key_orders_like_negated_lexsort() -> None:
    vals = np.array([np.nan, -np.inf, -1.0, -1e-45, -0.0, 0.0, 1e-45, 1.0, np.inf, -np.nan], dtype=np.float32)
    key = desc_score_key_u32(vals)
    assert key[4] == key[5]  # -0.0 ties +0.0
    assert key[0] == key[9] == np.uint32(0xFFFFFFFF)  # every NaN canonical
    assert key[1] == np.uint32(0xFF800000)  # -inf sorts just before NaN
    finite_desc = [8, 7, 6, 5, 3, 2, 1]
    assert np.all(np.diff(key[finite_desc].astype(np.int64)) > 0)


def test_raw_inverted_ieee_key_is_a_real_negative_control(select_path: str) -> None:
    """The raw bijection mis-orders NaN and signed zero; the tests below would see that."""
    bits = np.array([0x7FC00000, 0x7F800000], dtype=np.uint32)  # +NaN, +inf
    raw = np.where(bits >> 31 == 1, ~bits, bits | np.uint32(0x80000000))
    assert raw[0] > raw[1]  # raw: NaN ranks above +inf; lexsort puts NaN last
    sc = np.array([[-0.0, 0.0]], dtype=np.float32)
    ids = np.array([[5, 10]], dtype=np.int32)
    raw_desc = ~np.where(sc.view(np.uint32) >> 31 == 1, ~sc.view(np.uint32), sc.view(np.uint32) | np.uint32(0x80000000))
    raw_order = np.lexsort((ids[0], raw_desc[0]))
    assert raw_order.tolist() == [1, 0]  # raw key splits the tie the wrong way
    sc4, ids4 = np.repeat(sc, 4, 0), np.repeat(ids, 4, 0)
    got = exact_topk_rows(sc4, ids4, 2)
    _assert_bit_equal(got, _row_loop(sc4, ids4, 2))
    assert got[0][0].tolist() == [5, 10]


@pytest.mark.parametrize("q_n", [1, 4, 8, 16, 32, 64, 128])
def test_exact_topk_rows_adversarial_matches_row_loop(q_n: int, select_path: str) -> None:
    rng = np.random.default_rng(7000 + q_n)
    rows = 0
    while rows < 15_000:  # >= 100K rows across the seven widths, per selection path
        sc, ids, k, valid, drop_nan, id_dtype = _adversarial_case(rng, q_n)
        got = exact_topk_rows(sc, ids, k, valid=valid, drop_nan=drop_nan, id_dtype=id_dtype)
        _assert_bit_equal(got, _row_loop(sc, ids, k, valid, drop_nan, id_dtype))
        rows += q_n


def test_exact_topk_rows_partition_boundary_and_duplicate_keys(select_path: str) -> None:
    rng = np.random.default_rng(11)
    q_n, n, k = 64, 512, 10
    sc = np.round(rng.standard_normal((q_n, n)), 1).astype(np.float32)
    sc[:, :40] = np.float32(5.0)  # 40-way tie straddles the k=10 cut
    ids = np.argsort(rng.random((q_n, n)), axis=1).astype(np.int32)
    _assert_bit_equal(exact_topk_rows(sc, ids, k), _row_loop(sc, ids, k))
    # Equal packed keys whose raw score bits differ: input order must decide.
    sc2 = np.zeros((q_n, n), dtype=np.float32)
    sc2[:, ::2] = -0.0
    dup = np.zeros((q_n, n), dtype=np.int32)
    _assert_bit_equal(exact_topk_rows(sc2, dup, k), _row_loop(sc2, dup, k))
    _assert_bit_equal(exact_topk_rows(sc2, dup, n), _row_loop(sc2, dup, n))
    # NaN with id 0xFFFFFFFF packs to the drop sentinel itself.
    sc3 = np.full((8, 6), np.nan, dtype=np.float32)
    ids3 = np.full((8, 6), 0xFFFFFFFF, dtype=np.uint32)
    valid3 = np.tile(np.array([True, False, True, False, False, True]), (8, 1))
    _assert_bit_equal(
        exact_topk_rows(sc3, ids3, 4, valid=valid3, id_dtype=np.int64),
        _row_loop(sc3, ids3, 4, valid3, False, np.int64),
    )


@pytest.mark.parametrize("ids", [np.full((8, 512), 0x7FFFFFFF, np.int32), np.full((8, 512), 0xFFFFFFFF, np.uint32)])
def test_partition_keeps_nan_payload_order_for_kept_sentinel_keys(ids: np.ndarray) -> None:
    """Kept (NaN, max id) keys equal the drop sentinel; without drops they must still keep input order."""
    bits = np.where(np.arange(512) % 2 == 0, 0xFFC00000, 0x7FC00000).astype(np.uint32)
    sc = np.tile(bits, (8, 1)).view(np.float32)
    assert 8 * 512 >= ck._EXACT_TOPK_PARTITION_MIN_ELEMS  # partition branch, valid=None
    _assert_bit_equal(exact_topk_rows(sc, ids, 10, id_dtype=np.int64), _row_loop(sc, ids, 10, id_dtype=np.int64))


def test_exact_topk_rows_gate_keeps_small_batches_on_row_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    real = ck._packed_order
    monkeypatch.setattr(ck, "_packed_order", lambda *a: calls.append(a[0].shape) or real(*a))
    rng = np.random.default_rng(2)
    for q_n, n in ((1, 8192), (2, 4096), (3, 512), (4, 64), (8, 16), (64, 64), (4, 256)):
        sc = rng.standard_normal((q_n, n)).astype(np.float32)
        exact_topk_rows(sc, np.arange(n, dtype=np.int32), 10)
    assert calls == [(64, 64), (4, 256)]


def test_exact_topk_rows_shapes_and_padding() -> None:
    out_i, out_s = exact_topk_rows(np.zeros((5, 0), np.float32), np.zeros((0,), np.int32), 3)
    assert out_i.shape == (5, 3) and np.all(out_i == -1) and np.all(out_s == np.float32(-1e30))
    out_i, out_s = exact_topk_rows(np.ones((4, 2), np.float32), np.array([9, 3], np.int32), 5)
    assert out_i[:, :2].tolist() == [[3, 9]] * 4 and np.all(out_i[:, 2:] == -1)
    with pytest.raises(ValueError, match="ids shape"):
        exact_topk_rows(np.zeros((2, 3), np.float32), np.zeros((4,), np.int32), 1)


def test_exact_topk_rows_stays_numpy_only() -> None:
    code = (
        "import sys, numpy as np\n"
        "from fast_search.backends.cpu import exact_topk_rows\n"
        "for q, n in ((8, 64), (8, 256)):\n"
        "    i, s = exact_topk_rows(np.ones((q, n), np.float32), np.arange(n, dtype=np.int32), 4)\n"
        "    assert i.tolist() == [[0, 1, 2, 3]] * q\n"
        "assert not any(m == 'mlx' or m.startswith('mlx.') for m in sys.modules)\n"
    )
    env = dict(os.environ, FAST_SILICON_CPU_ONLY="1")
    subprocess.run([sys.executable, "-c", code], check=True, env=env)


def test_final_topk_metal_falls_back_on_cpu_mock_stub(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pure-CPU mock `mx` namespaces without `fast.metal_kernel` or uint64 cleanly fall back to host."""
    import types

    stub = types.SimpleNamespace(float32=np.float32)
    sc = np.ones((4, 8), dtype=np.float32)
    for mode in ("kernel", "mlx"):
        monkeypatch.setattr(vp, "FINAL_TOPK_METAL", mode)
        assert vp.final_topk_metal(stub, sc, None, 4) is None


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
    queries = vp.l2_normalize_f32(base[rng.integers(0, len(base), 16)] + 0.05 * rng.standard_normal((16, dim)).astype(np.float32))
    return docs, queries


@pytest.mark.parametrize("custom_ids", [False, True])
def test_ivf_cpu_finalize_matches_row_loop(monkeypatch: pytest.MonkeyPatch, custom_ids: bool) -> None:
    docs, queries = _tied_docs(1024, 128, 3)
    queries64 = np.tile(queries, (4, 1))  # Q=64, top_k=12 -> 768 >= 512 vectorization gate
    doc_ids = (np.arange(len(docs), dtype=np.int64)[::-1] * 7 + 3) if custom_ids else None
    idx = IVFPQ4DIndex.build(docs, nlist=8, kmeans_iters=4, pq_iters=4, doc_ids=doc_ids)
    for rerank_k in (0, 64):
        def run(rk: int = rerank_k):
            return idx.search(queries64, top_k=12, nprobe=4, rerank_k=rk, use_metal=False, max_threads=1)

        got, want = run(), _forced_row_loop(monkeypatch, run)
        np.testing.assert_array_equal(got[1], want[1])
        np.testing.assert_array_equal(got[0].view(np.uint32), want[0].view(np.uint32))
        assert np.all(got[1][:, 0] >= 0)


def test_ivf_finalize_vidx_candidates_batch_drops_nans_and_matches_row_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Direct parity check for `IVFPQ4DIndex._finalize_vidx_candidates_batch` (`drop_nan=True`)."""
    docs, queries = _tied_docs(256, 128, 29)
    doc_ids = np.arange(len(docs), dtype=np.int64)[::-1] * 11 + 5
    idx = IVFPQ4DIndex.build(docs, nlist=4, kmeans_iters=4, pq_iters=4, doc_ids=doc_ids)
    rng = np.random.default_rng(29)
    q_n, m_cand, top_k = 16, 40, 8  # 640 >= 512 vectorization gate
    cand_vidx = rng.integers(0, len(docs), size=(q_n, m_cand), dtype=np.int32)
    cand_vidx[:, -4:] = -1
    cand_sc = np.round(rng.standard_normal((q_n, m_cand)), 1).astype(np.float32)
    cand_sc[:, ::7] = np.nan
    cand_sc[0, :] = np.nan  # all-NaN row must stay padded with -1 / -1e30

    def run():
        out_sc = np.full((q_n, top_k), -1e30, dtype=np.float32)
        out_id = np.full((q_n, top_k), -1, dtype=np.int64)
        idx._finalize_vidx_candidates_batch(
            queries[:q_n], cand_vidx, cand_sc, top_k=top_k, eff_rerank_k=0,
            cpu_backend="numpy", max_threads=1, out_sc=out_sc, out_id=out_id,
        )
        return out_sc, out_id

    got, want = run(), _forced_row_loop(monkeypatch, run)
    np.testing.assert_array_equal(got[1], want[1])
    np.testing.assert_array_equal(got[0].view(np.uint32), want[0].view(np.uint32))
    assert np.all(got[1][0] == -1) and not np.isnan(got[0]).any()


def test_ivf_maxsim_search_fixed_docs_matches_row_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    """Parity for `IVFMaxSimIndex.search` batched exact_topk_rows path (`ivf.py:4884`)."""
    from fast_search.ivf import IVFMaxSimIndex

    rng = np.random.default_rng(37)
    base_tok = vp.l2_normalize_f32(rng.standard_normal((160, 128)).astype(np.float32))
    docs_tok = np.concatenate([base_tok, base_tok], axis=0)  # 80 docs, exact score ties
    offs = np.arange(0, len(docs_tok) + 1, 4, dtype=np.int32)
    doc_ids = np.arange(len(offs) - 1, dtype=np.int64)[::-1] * 3 + 7
    idx = IVFMaxSimIndex.build(docs_tok, offs, nlist=4, kmeans_iters=4, pq_iters=4, doc_ids=doc_ids)
    q = vp.l2_normalize_f32(
        base_tok[rng.integers(0, len(base_tok), (12, 4))] + 0.05 * rng.standard_normal((12, 4, 128)).astype(np.float32)
    )

    def run():
        return idx.search(q, top_k=10, allow_ids=doc_ids, cpu_backend="numpy", max_threads=1)

    got, want = run(), _forced_row_loop(monkeypatch, run)
    np.testing.assert_array_equal(got[1], want[1])
    np.testing.assert_array_equal(got[0].view(np.uint32), want[0].view(np.uint32))
    tied = got[0][:, :-1] == got[0][:, 1:]
    assert tied.any() and np.all(got[1][:, :-1][tied] < got[1][:, 1:][tied])


@pytest.mark.parametrize("rerank_k", [0, 64])
def test_ivf_cpu_filtered_finalize_never_returns_disallowed_ids(monkeypatch: pytest.MonkeyPatch, rerank_k: int) -> None:
    docs, queries = _tied_docs(1024, 128, 21)
    doc_ids = np.arange(len(docs), dtype=np.int64) * 5 + 1
    idx = IVFPQ4DIndex.build(docs, nlist=8, kmeans_iters=4, pq_iters=4, doc_ids=doc_ids)
    allowed = doc_ids[np.random.default_rng(4).random(len(docs)) < 0.4]

    def run():
        return idx.search(
            queries, top_k=10, nprobe=4, rerank_k=rerank_k, allow_ids=allowed, use_metal=False, max_threads=1
        )

    got, want = run(), _forced_row_loop(monkeypatch, run)
    np.testing.assert_array_equal(got[1], want[1])
    np.testing.assert_array_equal(got[0].view(np.uint32), want[0].view(np.uint32))
    hits = got[1][got[1] >= 0]
    assert hits.size > 0 and np.isin(hits, allowed).all()
    assert not np.isin(doc_ids[~np.isin(doc_ids, allowed)], hits).any()



def test_final_topk_metal_caps_unmeasured_large_cols_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """Default `FINAL_TOPK_METAL_MAX_COLS=1024` routes R > 1024 back to host `exact_topk_rows`."""
    import types

    class _SentinelKernel:
        def __call__(self, *args, **kwargs):
            raise AssertionError("metal_kernel must not be invoked when n_cols > FINAL_TOPK_METAL_MAX_COLS")

    stub = types.SimpleNamespace(
        float32=np.float32,
        int32=np.int32,
        fast=types.SimpleNamespace(metal_kernel=_SentinelKernel()),
    )
    monkeypatch.setattr(vp, "FINAL_TOPK_METAL", "kernel")
    assert vp.FINAL_TOPK_METAL_MAX_COLS == 1024
    sc = np.ones((2, 1025), dtype=np.float32)
    assert vp.final_topk_metal(stub, sc, None, 10) is None

