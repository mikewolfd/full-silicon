"""fs-9w1t: overlap the CPU BM25 leg only when every dense search of the call stays on Metal.

CPU-only and portable: Metal resolution is faked where the gate is under test, and the overlap
mechanics run with a CPU dense index by forcing eligibility.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import threading
import time
from typing import Any

import numpy as np
import pytest

import fast_search.codecs.common as codecs_common
import fast_search.hybrid as hyb
import fast_search.vpack as vp
from fast_search import BM25Index, CompactRetrievalIndex, HybridRetrievalPipeline
from fast_search.vpack import CompressedVPackIndex

_N = 96
_DIM = 128
_RNG = np.random.default_rng(91)
_WORDS = [f"w{i}" for i in range(24)]
_TEXTS = [" ".join(_RNG.choice(_WORDS, size=10)) for _ in range(_N - 2)] + ["w1 w2 w3"] * 2  # exact ties
_VECS = _RNG.standard_normal((_N, _DIM)).astype(np.float32)
_Q_TEXT = [" ".join(_RNG.choice(_WORDS, size=4)) for _ in range(16)]
_Q_VEC = _RNG.standard_normal((16, _DIM)).astype(np.float32)


@pytest.fixture(scope="module")
def bm25() -> BM25Index:
    return BM25Index(_TEXTS)


@pytest.fixture(scope="module")
def vpack_fp16() -> CompressedVPackIndex:
    return CompressedVPackIndex.build(_VECS, codec="pq4d_c16", include_rerank_fp16=True, pq_iters=4, use_metal=False)


@pytest.fixture(scope="module")
def vpack_packed10() -> CompressedVPackIndex:
    return CompressedVPackIndex.build(_VECS, codec="pq4d_c16", rerank_precision="packed10", pq_iters=4, use_metal=False)


@pytest.fixture
def fake_metal(monkeypatch: pytest.MonkeyPatch) -> None:
    def resolve(use_metal: Any) -> Any:
        if use_metal is False:
            return None
        return object()

    monkeypatch.setattr(codecs_common, "_resolve_use_metal", resolve)
    monkeypatch.setattr(codecs_common, "metal_available", lambda: True)


@pytest.fixture
def forced(monkeypatch: pytest.MonkeyPatch) -> None:
    # Skip only the dense-device check so CPU dense indexes exercise the overlap; the knob still applies.
    monkeypatch.setattr(HybridRetrievalPipeline, "_bm25_overlap_eligible", lambda self, *a, **k: self.bm25_overlap)


def _eligible(pipe: HybridRetrievalPipeline, q: np.ndarray, **kw: Any) -> bool:
    return pipe._bm25_overlap_eligible(
        int(q.shape[0]), q, None, filtered=kw.get("filtered", False), has_q_neg=kw.get("has_q_neg", False)
    )


def _cpu_dense() -> CompactRetrievalIndex:
    return CompactRetrievalIndex(_VECS, mode="fp32", cpu_backend="numpy")


def _assert_lock_free() -> None:
    job = hyb._BM25_OVERLAP_INFLIGHT
    assert job is None or job.done(), "keyword work still running after the call returned"
    assert not hyb._BM25_OVERLAP_LOCK.locked()


# --- gate -------------------------------------------------------------------------------------


def test_gate_accepts_metal_vpack(fake_metal: None, bm25: BM25Index, vpack_fp16: CompressedVPackIndex) -> None:
    pipe = HybridRetrievalPipeline(dense_index=vpack_fp16, bm25_index=bm25)
    assert _eligible(pipe, _Q_VEC[:4])
    assert _eligible(HybridRetrievalPipeline(dense_index=vpack_fp16, bm25_index=bm25, dense_use_metal=True), _Q_VEC[:1])


@pytest.mark.parametrize(
    "case",
    ["knob_off", "dense_use_metal_false", "filtered", "q_neg", "multi_token_query", "no_metal", "metal_raises"],
)
def test_gate_refuses(
    case: str, monkeypatch: pytest.MonkeyPatch, fake_metal: None, bm25: BM25Index, vpack_fp16: CompressedVPackIndex
) -> None:
    kw: dict[str, Any] = {}
    q = _Q_VEC[:4]
    pipe_kw: dict[str, Any] = {}
    if case == "knob_off":
        pipe_kw["bm25_overlap"] = False
    elif case == "dense_use_metal_false":
        pipe_kw["dense_use_metal"] = False
    elif case in ("filtered", "q_neg"):
        kw[{"filtered": "filtered", "q_neg": "has_q_neg"}[case]] = True
    elif case == "multi_token_query":
        q = q[:, None, :]
    elif case == "no_metal":
        monkeypatch.setattr(codecs_common, "_resolve_use_metal", lambda use_metal: None)
    else:

        def boom(use_metal: Any) -> Any:
            raise RuntimeError("use_metal=True requested, but no Metal")

        monkeypatch.setattr(codecs_common, "_resolve_use_metal", boom)
        pipe_kw["dense_use_metal"] = True
    pipe = HybridRetrievalPipeline(dense_index=vpack_fp16, bm25_index=bm25, **pipe_kw)
    assert not _eligible(pipe, q, **kw)


def test_gate_refuses_cpu_indexes(fake_metal: None, bm25: BM25Index) -> None:
    assert not _eligible(HybridRetrievalPipeline(dense_index=_cpu_dense(), bm25_index=bm25), _Q_VEC[:4])


def test_gate_refuses_cpu_neon_rerank_of_large_fp16_store(
    monkeypatch: pytest.MonkeyPatch,
    fake_metal: None,
    bm25: BM25Index,
    vpack_fp16: CompressedVPackIndex,
    vpack_packed10: CompressedVPackIndex,
) -> None:
    # fs-4uyb reranks FP16 stores of at least the threshold on CPU NEON even under Metal.
    monkeypatch.setattr(vp, "CHIMERA_UMA_RERANK_CPU_THRESHOLD_BYTES", 1)
    assert not _eligible(HybridRetrievalPipeline(dense_index=vpack_fp16, bm25_index=bm25), _Q_VEC[:4])
    # A packed refinement reranks on Metal at any size.
    assert _eligible(HybridRetrievalPipeline(dense_index=vpack_packed10, bm25_index=bm25), _Q_VEC[:4])


def test_gate_follows_metal_min_batch(
    monkeypatch: pytest.MonkeyPatch, fake_metal: None, bm25: BM25Index, vpack_fp16: CompressedVPackIndex
) -> None:
    pipe = HybridRetrievalPipeline(dense_index=vpack_fp16, bm25_index=bm25, dense_metal_min_batch=8)
    assert not _eligible(pipe, _Q_VEC[:4])
    assert _eligible(pipe, _Q_VEC[:8])
    monkeypatch.setattr(codecs_common, "metal_available", lambda: False)
    assert not _eligible(pipe, _Q_VEC[:8])


def test_gate_requires_every_partition_on_metal(
    fake_metal: None, bm25: BM25Index, vpack_fp16: CompressedVPackIndex
) -> None:
    maps = [np.arange(0, _N, 2), np.arange(1, _N, 2)]
    on_metal = [CompressedVPackIndex.build(_VECS[m], codec="pq4d_c16", pq_iters=4, use_metal=False) for m in maps]
    qs = [_Q_VEC[:4], _Q_VEC[:4]]
    all_metal = HybridRetrievalPipeline(dense_partitions=on_metal, dense_partition_doc_ids=maps, bm25_index=bm25)
    assert all_metal._bm25_overlap_eligible(4, qs[0], qs, filtered=False, has_q_neg=False)
    mixed = HybridRetrievalPipeline(
        dense_partitions=[on_metal[0], CompactRetrievalIndex(_VECS[maps[1]], mode="fp32", cpu_backend="numpy")],
        dense_partition_doc_ids=maps,
        bm25_index=bm25,
    )
    assert not mixed._bm25_overlap_eligible(4, qs[0], qs, filtered=False, has_q_neg=False)


def test_bm25_overlap_must_be_bool(bm25: BM25Index) -> None:
    with pytest.raises(TypeError, match="bm25_overlap"):
        HybridRetrievalPipeline(dense_index=_cpu_dense(), bm25_index=bm25, bm25_overlap="yes")  # type: ignore[arg-type]


# --- overlap mechanics --------------------------------------------------------------------------


@pytest.mark.parametrize("fusion_mode", ["rrf", "tmm_cc"])
@pytest.mark.parametrize("batch", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("dense", ["compact", "vpack"])
def test_overlap_is_bit_identical(
    forced: None,
    monkeypatch: pytest.MonkeyPatch,
    bm25: BM25Index,
    vpack_fp16: CompressedVPackIndex,
    fusion_mode: str,
    batch: int,
    dense: str,
) -> None:
    idx: Any = _cpu_dense() if dense == "compact" else vpack_fp16
    serial = HybridRetrievalPipeline(dense_index=idx, bm25_index=bm25, bm25_overlap=False, dense_use_metal=False)
    overlap = HybridRetrievalPipeline(dense_index=idx, bm25_index=bm25, dense_use_metal=False)
    threads: list[str] = []
    real_search = bm25.search

    def spy(*a: Any, **k: Any) -> Any:
        threads.append(threading.current_thread().name)
        return real_search(*a, **k)

    q_t, q_v = _Q_TEXT[:batch], _Q_VEC[:batch]
    want = serial.search(q_t, q_v, k=10, mode="hybrid", fusion_mode=fusion_mode)
    monkeypatch.setattr(bm25, "search", spy)
    got = overlap.search(q_t, q_v, k=10, mode="hybrid", fusion_mode=fusion_mode)
    assert threads and threads[-1].startswith("fs-hybrid-bm25")
    for w, g in zip(want, got, strict=True):
        assert w.dtype == g.dtype and w.shape == g.shape and w.tobytes() == g.tobytes()
    _assert_lock_free()


def test_ineligible_call_never_touches_the_worker(
    monkeypatch: pytest.MonkeyPatch, bm25: BM25Index
) -> None:
    calls: list[Any] = []
    monkeypatch.setattr(hyb, "_submit_bm25_overlap", lambda fn: calls.append(fn))
    pipe = HybridRetrievalPipeline(dense_index=_cpu_dense(), bm25_index=bm25)
    pipe.search(_Q_TEXT[:4], _Q_VEC[:4], k=5, mode="hybrid")
    assert calls == []


@pytest.mark.parametrize("exc", [ValueError("dense boom"), KeyboardInterrupt()])
def test_dense_failure_waits_for_bm25_then_propagates(
    forced: None, monkeypatch: pytest.MonkeyPatch, bm25: BM25Index, exc: BaseException
) -> None:
    pipe = HybridRetrievalPipeline(dense_index=_cpu_dense(), bm25_index=bm25)
    started = threading.Event()
    finished = threading.Event()
    real_search = bm25.search

    def slow_bm25(*a: Any, **k: Any) -> Any:
        started.set()
        time.sleep(0.05)
        try:
            return real_search(*a, **k)
        finally:
            finished.set()

    def failing_dense(*a: Any, **k: Any) -> Any:
        assert started.wait(5.0)
        raise exc

    monkeypatch.setattr(bm25, "search", slow_bm25)
    monkeypatch.setattr(pipe, "_search_vector_index", failing_dense)
    with pytest.raises(type(exc)):
        pipe.search(_Q_TEXT[:4], _Q_VEC[:4], k=5, mode="hybrid")
    assert finished.is_set(), "keyword leg must finish before the dense error leaves the call"
    _assert_lock_free()


def test_bm25_failure_propagates_and_worker_recovers(
    forced: None, monkeypatch: pytest.MonkeyPatch, bm25: BM25Index
) -> None:
    pipe = HybridRetrievalPipeline(dense_index=_cpu_dense(), bm25_index=bm25)
    serial = HybridRetrievalPipeline(dense_index=_cpu_dense(), bm25_index=bm25, bm25_overlap=False)
    real_search = bm25.search

    def broken(*a: Any, **k: Any) -> Any:
        raise RuntimeError("bm25 boom")

    monkeypatch.setattr(bm25, "search", broken)
    with pytest.raises(RuntimeError, match="bm25 boom"):
        pipe.search(_Q_TEXT[:4], _Q_VEC[:4], k=5, mode="hybrid")
    _assert_lock_free()
    monkeypatch.setattr(bm25, "search", real_search)
    want = serial.search(_Q_TEXT[:4], _Q_VEC[:4], k=5, mode="hybrid")
    got = pipe.search(_Q_TEXT[:4], _Q_VEC[:4], k=5, mode="hybrid")
    assert all(w.tobytes() == g.tobytes() for w, g in zip(want, got, strict=True))


def test_busy_worker_runs_inline_on_caller(forced: None, monkeypatch: pytest.MonkeyPatch, bm25: BM25Index) -> None:
    pipe = HybridRetrievalPipeline(dense_index=_cpu_dense(), bm25_index=bm25)
    serial = HybridRetrievalPipeline(dense_index=_cpu_dense(), bm25_index=bm25, bm25_overlap=False)
    want = serial.search(_Q_TEXT[:4], _Q_VEC[:4], k=5, mode="hybrid")
    threads: list[str] = []
    real_search = bm25.search

    def spy(*a: Any, **k: Any) -> Any:
        threads.append(threading.current_thread().name)
        return real_search(*a, **k)

    monkeypatch.setattr(bm25, "search", spy)
    monkeypatch.setattr(hyb, "_BM25_OVERLAP_INFLIGHT", Future())  # another caller's leg is in flight
    got = pipe.search(_Q_TEXT[:4], _Q_VEC[:4], k=5, mode="hybrid")
    assert threads == [threading.current_thread().name]
    assert all(w.tobytes() == g.tobytes() for w, g in zip(want, got, strict=True))


def test_concurrent_callers_match_serial(forced: None, bm25: BM25Index) -> None:
    pipe = HybridRetrievalPipeline(dense_index=_cpu_dense(), bm25_index=bm25)
    serial = HybridRetrievalPipeline(dense_index=_cpu_dense(), bm25_index=bm25, bm25_overlap=False)
    jobs = [(_Q_TEXT[i : i + 4], _Q_VEC[i : i + 4]) for i in range(0, 12, 2)]
    want = [serial.search(t, v, k=8, mode="hybrid") for t, v in jobs]
    errors: list[BaseException] = []
    results: dict[tuple[int, int], Any] = {}

    def worker(tid: int) -> None:
        try:
            for rep in range(5):
                for j, (t, v) in enumerate(jobs):
                    results[(tid, rep * len(jobs) + j)] = (j, pipe.search(t, v, k=8, mode="hybrid"))
        except BaseException as e:  # noqa: BLE001 - surfaced below
            errors.append(e)

    ts = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert not errors
    assert len(results) == 4 * 5 * len(jobs)
    for j, got in results.values():
        assert all(w.tobytes() == g.tobytes() for w, g in zip(want[j], got, strict=True))
    _assert_lock_free()


def test_interrupt_while_awaiting_bm25_waits_then_raises(
    forced: None, monkeypatch: pytest.MonkeyPatch, bm25: BM25Index
) -> None:
    """Dense finished first; an interrupt during ``bm25_job.result()`` must not return early."""
    pipe = HybridRetrievalPipeline(dense_index=_cpu_dense(), bm25_index=bm25)
    started = threading.Event()
    finished = threading.Event()
    real_search = bm25.search
    real_submit = hyb._submit_bm25_overlap

    def slow_bm25(*a: Any, **k: Any) -> Any:
        started.set()
        time.sleep(0.05)
        try:
            return real_search(*a, **k)
        finally:
            finished.set()

    def submit(fn: Any) -> Any:
        job = real_submit(fn)
        assert job is not None

        def interrupted(timeout: float | None = None) -> Any:
            assert started.wait(5.0) and not finished.is_set()
            raise KeyboardInterrupt

        job.result = interrupted  # type: ignore[method-assign]
        return job

    monkeypatch.setattr(bm25, "search", slow_bm25)
    monkeypatch.setattr(hyb, "_submit_bm25_overlap", submit)
    with pytest.raises(KeyboardInterrupt):
        pipe.search(_Q_TEXT[:4], _Q_VEC[:4], k=5, mode="hybrid")
    assert finished.is_set(), "keyword leg must finish before the interrupt leaves the call"
    _assert_lock_free()


def test_cancelled_queued_job_frees_the_slot(monkeypatch: pytest.MonkeyPatch) -> None:
    pool = ThreadPoolExecutor(max_workers=1)
    monkeypatch.setattr(hyb, "_BM25_OVERLAP_POOL", pool)
    monkeypatch.setattr(hyb, "_BM25_OVERLAP_INFLIGHT", None)
    gate = threading.Event()
    try:
        pool.submit(gate.wait, 5.0)  # occupy the worker so the next job stays queued
        queued = hyb._submit_bm25_overlap(lambda: (np.zeros(1), np.zeros(1)))
        assert queued is not None and queued.cancel()
        _assert_lock_free()
        gate.set()
        again = hyb._submit_bm25_overlap(lambda: (np.ones(1), np.ones(1)))
        assert again is not None and float(again.result(5.0)[0][0]) == 1.0
    finally:
        gate.set()
        pool.shutdown(wait=True)


def test_real_executor_shutdown_falls_back_inline_then_recovers(
    forced: None, monkeypatch: pytest.MonkeyPatch, bm25: BM25Index
) -> None:
    pipe = HybridRetrievalPipeline(dense_index=_cpu_dense(), bm25_index=bm25)
    serial = HybridRetrievalPipeline(dense_index=_cpu_dense(), bm25_index=bm25, bm25_overlap=False)
    want = serial.search(_Q_TEXT[:4], _Q_VEC[:4], k=5, mode="hybrid")
    threads: list[str] = []
    real_search = bm25.search

    def spy(*a: Any, **k: Any) -> Any:
        threads.append(threading.current_thread().name)
        return real_search(*a, **k)

    monkeypatch.setattr(bm25, "search", spy)
    pipe.search(_Q_TEXT[:4], _Q_VEC[:4], k=5, mode="hybrid")
    pool = hyb._BM25_OVERLAP_POOL
    assert pool is not None and threads[-1].startswith("fs-hybrid-bm25")
    workers = [t for t in threading.enumerate() if t.name.startswith("fs-hybrid-bm25")]
    pool.shutdown(wait=True)  # what interpreter exit does to the real executor
    got = pipe.search(_Q_TEXT[:4], _Q_VEC[:4], k=5, mode="hybrid")
    assert threads[-1] == threading.current_thread().name
    assert all(w.tobytes() == g.tobytes() for w, g in zip(want, got, strict=True))
    assert workers and not any(t.is_alive() for t in workers)
    hyb._shutdown_bm25_overlap_pool()  # the atexit teardown helper
    assert hyb._BM25_OVERLAP_POOL is None and hyb._BM25_OVERLAP_INFLIGHT is None
    got = pipe.search(_Q_TEXT[:4], _Q_VEC[:4], k=5, mode="hybrid")
    assert threads[-1].startswith("fs-hybrid-bm25")
    assert all(w.tobytes() == g.tobytes() for w, g in zip(want, got, strict=True))
    hyb._shutdown_bm25_overlap_pool()
    assert not any(t.is_alive() for t in threading.enumerate() if t.name.startswith("fs-hybrid-bm25"))


def test_fork_reset_gives_child_fresh_state(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("_BM25_OVERLAP_LOCK", "_BM25_OVERLAP_POOL", "_BM25_OVERLAP_INFLIGHT"):
        monkeypatch.setattr(hyb, name, getattr(hyb, name))
    held = hyb._BM25_OVERLAP_LOCK
    monkeypatch.setattr(hyb, "_BM25_OVERLAP_INFLIGHT", Future())
    assert held.acquire(blocking=False)
    try:
        hyb._reset_bm25_overlap_after_fork()
        assert hyb._BM25_OVERLAP_POOL is None and hyb._BM25_OVERLAP_INFLIGHT is None
        assert hyb._BM25_OVERLAP_LOCK is not held and not hyb._BM25_OVERLAP_LOCK.locked()
    finally:
        held.release()


# --- fs-yme4 Part A: vectorized 2-way TMM+CC & RRF array fusion parity -------------------------


@pytest.mark.parametrize("weights", [(0.7, 0.3), (0.5, 0.5), (1.0, 0.0), (0.0, 1.0)])
@pytest.mark.parametrize("top_k", [10, 64, 250])
def test_vectorized_2way_tmm_cc_and_rrf_bit_exact_adversarial(
    weights: tuple[float, float], top_k: int
) -> None:
    rng = np.random.default_rng(2026)
    q_n, kd, kb = 128, 80, 60
    d_idx = np.empty((q_n, kd), dtype=np.int32)
    b_idx = np.empty((q_n, kb), dtype=np.int32)
    for qi in range(q_n):
        d_idx[qi] = rng.choice(220, size=kd, replace=False).astype(np.int32)
        b_idx[qi] = rng.choice(220, size=kb, replace=False).astype(np.int32)
    d_sc = np.sort(rng.uniform(-0.3, 0.95, size=(q_n, kd)).astype(np.float32), axis=1)[:, ::-1].copy()
    b_sc = np.sort(rng.uniform(0.0, 20.0, size=(q_n, kb)).astype(np.float32), axis=1)[:, ::-1].copy()

    # Adversarial edge rows:
    d_idx[0, 30:] = -1  # trailing sentinels
    b_idx[1, :] = -1  # empty BM25
    d_idx[2, :] = -1  # empty dense
    d_idx[3, :] = -1
    b_idx[3, :] = -1  # both empty
    d_idx[4, 5] = -1  # embedded sentinel (shifts RRF ranks)
    b_idx[4, 2] = -1
    d_sc[4, 5] = np.float32("nan")  # NaN on sentinel slot MUST be ignored
    b_sc[4, 2] = np.float32("inf")  # Inf on sentinel slot MUST be ignored
    d_sc[5, :] = np.float32(0.5)  # constant positive dense
    b_sc[5, :] = np.float32(3.0)  # constant positive BM25
    d_sc[6, :] = np.float32(-0.5)  # constant negative dense
    b_sc[6, :] = np.float32(0.0)  # constant zero BM25
    d_sc[7, 10:35] = d_sc[7, 10]  # exact score ties
    b_sc[7, 5:25] = b_sc[7, 5]
    d_idx[8, 3] = d_idx[8, 1]  # 2x within-list duplicate in dense only (not in BM25)
    d_sc[8, 3] = np.float32(0.99)  # higher score on later duplicate changes s_max
    b_idx[9, 4] = b_idx[9, 0]  # 2x within-list duplicate in BM25 only
    d_idx[10, 2] = d_idx[10, 0]
    d_idx[10, 5] = d_idx[10, 0]  # 3x within-list duplicate
    d_idx[11, 0] = np.int32(0x7FFFFFFF)  # int32 sentinel-value valid doc ID
    d_sc[12, -5:] = np.float32(-0.0)  # negative zero scores
    b_sc[12, -5:] = np.float32(-0.0)
    # Force a cross-list duplicate BEFORE a zero-score valid doc to test invalid-vs-zero sort order!
    d_idx[13, :3] = [1, 2, 100]
    d_idx[13, 3:] = -1
    d_sc[13, :3] = [0.9, 0.5, 0.1]
    b_idx[13, :2] = [1, 2]
    b_idx[13, 2:] = -1
    b_sc[13, :2] = [5.0, 2.0]

    w_d, w_b = weights
    w_sum = w_d + w_b

    # 1. TMM+CC array helper & batch wrapper bit-identity
    got_ti, got_ts = hyb._tmm_cc_fuse_2way_arrays(
        d_idx,
        d_sc,
        b_idx,
        b_sc,
        nw_d=w_d / w_sum,
        nw_b=w_b / w_sum,
        tmin_d=None,
        tmin_b=0.0,
        top_k=top_k,
    )
    batch_t = hyb.tmm_cc_fuse_batch(
        [(d_idx, d_sc), (b_idx, b_sc)], weights=[w_d, w_b], top_k=top_k, theoretical_mins=(None, 0.0)
    )
    for qi in range(q_n):
        ref = hyb.tmm_cc_fuse(
            [(d_idx[qi], d_sc[qi]), (b_idx[qi], b_sc[qi])],
            weights=[w_d, w_b],
            top_k=top_k,
            theoretical_mins=(None, 0.0),
        )
        got_list = [(int(di), float(sc)) for di, sc in zip(got_ti[qi].tolist(), got_ts[qi].tolist()) if di >= 0]
        assert got_list == ref, f"TMM+CC array mismatch row {qi}"
        assert batch_t[qi] == ref, f"TMM+CC batch mismatch row {qi}"

    # 2. RRF array helper & batch wrapper bit-identity
    got_ri, got_rs = hyb._rrf_fuse_2way_arrays(
        d_idx, b_idx, rrf_k=60.0, w_d=w_d, w_b=w_b, top_k=top_k
    )
    batch_r = hyb.rrf_fuse_batch([d_idx, b_idx], rrf_k=60.0, weights=[w_d, w_b], top_k=top_k)
    for qi in range(q_n):
        ref = hyb.rrf_fuse([d_idx[qi], b_idx[qi]], rrf_k=60.0, weights=[w_d, w_b], top_k=top_k)
        got_list = [(int(di), float(sc)) for di, sc in zip(got_ri[qi].tolist(), got_rs[qi].tolist()) if di >= 0]
        assert got_list == ref, f"RRF array mismatch row {qi}"
        assert batch_r[qi] == ref, f"RRF batch mismatch row {qi}"


def test_vectorized_2way_fusion_int64_and_nonfinite_validation() -> None:
    d_i = np.array([[10, 20, -1], [5, 0x7FFFFFFF, 3]], dtype=np.int64)
    b_i = np.array([[20, 30, -1], [3, 0x7FFFFFFF, -1]], dtype=np.int64)
    d_s = np.array([[0.9, 0.2, np.nan], [0.8, 0.7, 0.1]], dtype=np.float32)
    b_s = np.array([[4.0, 1.0, np.inf], [2.0, 1.0, -np.inf]], dtype=np.float32)
    got = hyb.tmm_cc_fuse_batch([(d_i, d_s), (b_i, b_s)], weights=[0.5, 0.5], top_k=5)
    for qi in range(2):
        ref = hyb.tmm_cc_fuse([(d_i[qi], d_s[qi]), (b_i[qi], b_s[qi])], weights=[0.5, 0.5], top_k=5)
        assert got[qi] == ref
    # Non-finite score on a VALID entry must raise ValueError.
    bad_s = d_s.copy()
    bad_s[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        hyb.tmm_cc_fuse_batch([(d_i, bad_s), (b_i, b_s)], weights=[0.5, 0.5], top_k=5)


@pytest.mark.parametrize("fusion_mode", ["tmm_cc", "rrf"])
@pytest.mark.parametrize("batch", [1, 2, 16])
def test_pipeline_search_and_detailed_match_after_rank_map_skip(
    bm25: BM25Index, fusion_mode: str, batch: int
) -> None:
    pipe = HybridRetrievalPipeline(
        dense_index=_cpu_dense(),
        bm25_index=bm25,
        bm25_overlap=False,
        dense_use_metal=False,
    )
    q_t, q_v = _Q_TEXT[:batch], _Q_VEC[:batch]
    idx, sc = pipe.search(q_t, q_v, k=10, mode="hybrid", fusion_mode=fusion_mode)
    hits_batch = pipe.search_detailed(q_t, q_v, k=10, mode="hybrid", fusion_mode=fusion_mode)
    for qi in range(batch):
        got_ids = [int(d) for d in idx[qi].tolist() if d >= 0]
        assert [h.doc_idx for h in hits_batch[qi]] == got_ids
        for pos, h in enumerate(hits_batch[qi]):
            assert np.float32(h.score) == sc[qi, pos]
            assert (h.dense_rank is not None) or (h.bm25_rank is not None)
