"""ROUTE cluster tests: Metal IVF schedule (`fs-eewn`), build cache release (`fs-ej2j`) and the
Metal MaxSim Stage-1 candidate pass (`fs-4uyb`).

The pure-CPU tests never import `mlx`. Metal checks run in spawned children so the pytest
process stays MLX-free for sibling suites that assert that invariant.
"""

from __future__ import annotations

import inspect
import os
import subprocess
import sys
import textwrap
from typing import Any

import numpy as np
import pytest

from fast_search import ivf
from fast_search.backends import ivf_metal
from fast_search.backends.ivf_metal import _BUILD_CACHE_RELEASE_BYTES, _release_mlx_build_cache
from fast_search.codecs import pq4d

_ON_METAL_HOST = sys.platform == "darwin" and os.environ.get("FAST_SILICON_CPU_ONLY") != "1"


def _run_child(code: str, *, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        timeout=600,
        env={**os.environ, **(env or {})},
    )


# ---------------------------------------------------------------------------
# fs-ej2j: release MLX's build cache once per bulk build, never per query
# ---------------------------------------------------------------------------


class _CacheMX:
    def __init__(self, cache_bytes: int) -> None:
        self.cache_bytes = cache_bytes
        self.clears = 0

    def get_cache_memory(self) -> int:
        return self.cache_bytes

    def clear_cache(self) -> None:
        self.clears += 1
        self.cache_bytes = 0


def test_release_only_above_threshold() -> None:
    small = _CacheMX(_BUILD_CACHE_RELEASE_BYTES)
    _release_mlx_build_cache(small)
    assert small.clears == 0

    big = _CacheMX(_BUILD_CACHE_RELEASE_BYTES + 1)
    _release_mlx_build_cache(big)
    assert big.clears == 1 and big.cache_bytes == 0


def test_release_tolerates_mlx_without_cache_api() -> None:
    _release_mlx_build_cache(object())  # no attribute errors on older MLX builds


def test_release_runs_in_builders_only() -> None:
    query_paths = [
        ivf_metal.MetalIVFIndex.search,
        ivf_metal.MetalIVFIndex._get_mlx_buffers,
        ivf_metal.search_ivfpq4d_metal,
        ivf.IVFMaxSimIndex.search,
        ivf.IVFMaxSimIndex._stage1_metal,
    ]
    for fn in query_paths:
        assert "_release_mlx_build_cache" not in inspect.getsource(fn), fn.__qualname__
    # Released by the callers, after the streaming builder's chunk temporaries are dead.
    for fn in (ivf_metal.build_ivfpq4d_metal, ivf_metal.MetalIVFIndex.build):
        assert inspect.getsource(fn).count("_release_mlx_build_cache(mx)") == 1, fn.__qualname__
    assert "_release_mlx_build_cache" not in inspect.getsource(ivf_metal._streaming_ivf_build_metal_arrays)


def test_builder_cache_cleanup_on_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_mx = _CacheMX(_BUILD_CACHE_RELEASE_BYTES + 1)

    def boom(*_a: Any, **_k: Any) -> Any:
        fake_mx.cache_bytes = _BUILD_CACHE_RELEASE_BYTES + 1
        raise RuntimeError("injected build failure")

    monkeypatch.setattr(ivf_metal, "_resolve_use_metal", lambda _v: fake_mx)
    monkeypatch.setattr(ivf_metal, "_streaming_ivf_build_metal_arrays", boom)
    x = np.ones((8, 128), dtype=np.float32)
    with pytest.raises(RuntimeError, match="injected build failure"):
        ivf_metal.build_ivfpq4d_metal(x, nlist=2, use_metal=True)
    assert fake_mx.clears == 1 and fake_mx.cache_bytes == 0
    with pytest.raises(RuntimeError, match="injected build failure"):
        ivf_metal.MetalIVFIndex.build(x, nlist=2)
    assert fake_mx.clears == 2 and fake_mx.cache_bytes == 0


# ---------------------------------------------------------------------------
# fs-eewn: the fused IVF schedule is unchanged (candidates were rejected)
# ---------------------------------------------------------------------------

# Golden table at D=1024 (vecs_per_tg=16) and D=384 (vecs_per_tg=32).
_SCHEDULE_CASES = [
    # q_n, n_vecs, nlist, stage1_k, vpt -> (p_split, m_sw)
    (1, 100_000, 128, 64, 16, (16, 4)),
    (4, 100_000, 128, 64, 16, (16, 4)),
    (8, 100_000, 128, 64, 16, (8, 4)),
    (16, 100_000, 128, 64, 16, (8, 4)),
    (32, 100_000, 128, 64, 16, (4, 8)),
    (64, 250_000, 128, 64, 16, (4, 8)),
    (1, 1_000_000, 1024, 64, 16, (32, 4)),
    (32, 1_000_000, 1024, 64, 16, (8, 8)),
    (1, 100_000, 1024, 64, 16, (7, 8)),
    (32, 100_000, 1024, 64, 16, (4, 8)),
    (1, 100_000, 128, 64, 32, (16, 4)),
    (1, 2_000, 128, 64, 16, (4, 8)),
    (1, 100_000, 128, 256, 16, (16, 4)),
    (32, 100_000, 128, 512, 16, (16, 8)),
]


@pytest.mark.parametrize("q_n,n_vecs,nlist,stage1_k,vpt,expected", _SCHEDULE_CASES)
def test_schedule_golden(q_n: int, n_vecs: int, nlist: int, stage1_k: int, vpt: int, expected: tuple[int, int]) -> None:
    assert ivf_metal._resolve_ivf_fused_topk_schedule(q_n, n_vecs, nlist, stage1_k, vpt) == expected


@pytest.mark.parametrize("q_n", [1, 2, 3, 4, 5, 8, 16, 17, 32, 64, 256])
@pytest.mark.parametrize("n_vecs,nlist", [(1, 1), (300, 128), (100_000, 128), (250_000, 512), (1_000_000, 4096)])
@pytest.mark.parametrize("stage1_k", [10, 64, 128, 512])
@pytest.mark.parametrize("vpt", [16, 32])
def test_schedule_keeps_candidate_floor(q_n: int, n_vecs: int, nlist: int, stage1_k: int, vpt: int) -> None:
    """Every schedule must expose at least `max(4 * stage1_k, 512)` raw candidate slots."""
    p_split, m_sw = ivf_metal._resolve_ivf_fused_topk_schedule(q_n, n_vecs, nlist, stage1_k, vpt)
    assert p_split >= 1 and m_sw in (2, 4, 8)
    assert p_split * vpt * m_sw >= max(4 * stage1_k, 512)


def test_imports_and_cpu_helpers_stay_mlx_free() -> None:
    proc = _run_child(
        """
        import sys
        import fast_search.ivf
        from fast_search.backends.ivf_metal import _resolve_ivf_fused_topk_schedule as f
        f(32, 100_000, 128, 64, 16)
        assert 'mlx' not in sys.modules, sorted(m for m in sys.modules if m.startswith('mlx'))
        """
    )
    assert proc.returncode == 0, proc.stderr[-2000:]


# ---------------------------------------------------------------------------
# fs-4uyb: Metal Stage-1 candidate pass for IVFMaxSimIndex
# ---------------------------------------------------------------------------


class _Captured:
    def __init__(self) -> None:
        self.kernels: dict[str, dict[str, Any]] = {}

    def metal_kernel(self, name: str, input_names: list[str], output_names: list[str], header: str, source: str) -> str:
        self.kernels[name] = {"inputs": input_names, "source": source}
        return name


def test_candidate_kernel_variant_is_separate(monkeypatch: pytest.MonkeyPatch) -> None:
    cap = _Captured()
    fake = type("FakeMX", (), {"fast": cap})
    monkeypatch.setattr(pq4d, "_resolve_use_metal", lambda _v: fake)
    pq4d._build_pq4d_c16_maxsim_q8_kernel.cache_clear()
    try:
        full = pq4d._build_pq4d_c16_maxsim_q8_kernel(1024, True, False)
        cand = pq4d._build_pq4d_c16_maxsim_q8_kernel(1024, True, False, candidates=True)
        with pytest.raises(ValueError):
            pq4d._build_pq4d_c16_maxsim_q8_kernel(1024, True, False, flat_grid=True, candidates=True)
    finally:
        pq4d._build_pq4d_c16_maxsim_q8_kernel.cache_clear()
    assert cand == full + "_cand"
    assert "cand" not in cap.kernels[full]["inputs"]
    assert cap.kernels[cand]["inputs"] == ["T_t", "q_const", "codes", "doc_offsets", "cand", "q_toks_param", "scale_bias"]
    src = cap.kernels[cand]["source"]
    assert "const int doc = cand[out];" in src and "doc_scores[out] = -INFINITY" in src


class _NumpyMX:
    uint32, float16, int32, float32 = np.uint32, np.float16, np.int32, np.float32

    @staticmethod
    def array(x: Any, dtype: Any = None) -> np.ndarray:
        return np.asarray(x, dtype=dtype)

    @staticmethod
    def eval(*_a: Any) -> None:
        return None


def _tiny_maxsim(doc_ids: np.ndarray | None = None) -> ivf.IVFMaxSimIndex:
    rng = np.random.default_rng(3)
    toks = rng.standard_normal((40, 128)).astype(np.float32)
    offs = np.array([0, 4, 8, 8, 12, 20, 28, 40], dtype=np.int32)  # doc 2 has zero tokens
    return ivf.IVFMaxSimIndex.build(toks, offs, nlist=4, doc_ids=doc_ids, kmeans_iters=2, pq_iters=2)


@pytest.mark.parametrize("custom_ids", [False, True])
def test_stage1_metal_selection_ties_nan_and_padding(monkeypatch: pytest.MonkeyPatch, custom_ids: bool) -> None:
    ext = np.array([70, 60, 50, 40, 30, 20, 10], dtype=np.int64) if custom_ids else None
    idx = _tiny_maxsim(ext)
    # Scores per document: ties at 1.0 (docs 1 and 5), NaN for doc 4, empty doc 2 at -1e30.
    table = {0: 0.25, 1: 1.0, 2: -1e30, 3: 0.5, 4: float("nan"), 5: 1.0, 6: -2.0}

    def fake_scores(q_rot, q_const, cb, codes, offs, cand, sb):
        out = np.full(cand.shape, -np.inf, dtype=np.float32)
        for (qi, j), d in np.ndenumerate(cand):
            if 0 <= int(d) < idx.num_docs:
                out[qi, j] = table[int(d)]
        return out

    monkeypatch.setattr(ivf, "pq4d_c16_maxsim_score_candidates_metal", fake_scores)
    q = np.random.default_rng(4).standard_normal((2, 3, 128)).astype(np.float32)
    # Row 1 holds the two best documents (5 and 1) in slots 2-3: inside the scored width of 7
    # but beyond its count of 2, so only the count mask can keep them out. Also test OOB positive ID.
    cand_mat = np.array([[5, 1, 4, 3, 0, 6, 2, 6], [6, 0, 5, 1, -1, -1, -1, -1]], dtype=np.int32)
    counts = np.array([7, 2], dtype=np.int32)
    ids, scs = idx._stage1_metal(_NumpyMX, ivf.l2_normalize_f32(q), cand_mat, counts, stage1_k=4)
    tie_first, tie_second = (5, 1) if custom_ids else (1, 5)  # ties break on the (external) doc id
    assert ids[0].tolist() == [tie_first, tie_second, 3, 0]
    assert np.allclose(scs[0], [1.0, 1.0, 0.5, 0.25])
    assert ids[1].tolist() == [0, 6, -1, -1] and scs[1, 2] == np.float32(-1e30)
    # Direct attribute swap must rebuild cached device buffers, and OOB positive IDs are ignored.
    first_bufs = idx._metal_bufs
    idx.codes_u32 = idx.codes_u32.copy()
    oob_mat = np.array([[0, 999], [1, -1]], dtype=np.int32)
    oob_ids, _ = idx._stage1_metal(_NumpyMX, ivf.l2_normalize_f32(q), oob_mat, np.array([2, 2], dtype=np.int32), stage1_k=2)
    assert idx._metal_bufs is not first_bufs
    assert oob_ids[0].tolist() == [0, -1] and oob_ids[1].tolist() == [1, -1]


def test_use_metal_values_are_validated_on_every_path() -> None:
    idx = _tiny_maxsim()
    rng = np.random.default_rng(5)
    q = rng.standard_normal((2, 3, 128)).astype(np.float32)
    paths = [
        {"query_toks": q[:0]},  # empty batch returns early
        {"query_toks": q, "nprobe": 8},  # nprobe >= nlist -> fixed candidate set
        {"query_toks": q[:, :0, :]},  # no query tokens
        {"query_toks": q, "nprobe": 1, "allow_ids": [0, 1, 3]},  # small filter -> fixed set
        {"query_toks": q, "nprobe": 1, "allow_ids": [9]},  # filter with no matching document
        {"query_toks": q, "nprobe": 1},  # routed
    ]
    for kw in paths:
        for bad in ("gpu", None, 1, "AUTO"):
            with pytest.raises(ValueError, match="use_metal"):
                idx.search(top_k=3, use_metal=bad, **kw)  # type: ignore[arg-type]

    wide = ivf.IVFMaxSimIndex.build(
        rng.standard_normal((24, 2048)).astype(np.float32), np.array([0, 8, 16, 24], dtype=np.int32),
        nlist=2, kmeans_iters=2, pq_iters=2,
    )
    qw = rng.standard_normal((1, 2, 2048)).astype(np.float32)
    with pytest.raises(ValueError, match="dim <= 1024"):
        wide.search(qw, top_k=2, use_metal=True)
    base, auto = wide.search(qw, top_k=2), wide.search(qw, top_k=2, use_metal="auto")
    assert all(np.array_equal(a, b) for a, b in zip(base, auto))  # "auto" keeps wide indexes on CPU


def test_use_metal_true_fails_closed_without_metal() -> None:
    proc = _run_child(
        """
        import numpy as np, sys
        from fast_search.ivf import IVFMaxSimIndex
        rng = np.random.default_rng(3)
        toks = rng.standard_normal((40, 128)).astype(np.float32)
        offs = np.array([0, 4, 8, 8, 12, 20, 28, 40], dtype=np.int32)
        idx = IVFMaxSimIndex.build(toks, offs, nlist=4, kmeans_iters=2, pq_iters=2)
        q = rng.standard_normal((2, 3, 128)).astype(np.float32)
        paths = [dict(query_toks=q, nprobe=1), dict(query_toks=q, nprobe=8), dict(query_toks=q[:0]),
                 dict(query_toks=q, nprobe=1, allow_ids=[0, 1, 3]), dict(query_toks=q[:, :0, :])]
        for kw in paths:
            base = idx.search(top_k=3, **kw)
            auto = idx.search(top_k=3, use_metal="auto", **kw)
            assert all(np.array_equal(a, b) for a, b in zip(base, auto))
            try:
                idx.search(top_k=3, use_metal=True, **kw)
            except RuntimeError as exc:
                assert "FAST_SILICON_CPU_ONLY" in str(exc)
            else:
                raise SystemExit(f"use_metal=True silently ran on CPU for {sorted(kw)}")
        assert "mlx" not in sys.modules
        print("OK")
        """,
        env={"FAST_SILICON_CPU_ONLY": "1"},
    )
    assert proc.returncode == 0 and "OK" in proc.stdout, proc.stderr[-3000:] + proc.stdout[-2000:]


class _FakeKernelMX:
    """NumPy stand-in for the MLX calls `pq4d_c16_maxsim_score_candidates_metal` makes."""

    uint32, float16, float32, int32 = np.uint32, np.float16, np.float32, np.int32
    contiguous = staticmethod(np.ascontiguousarray)
    where = staticmethod(np.where)
    clip = staticmethod(np.clip)
    take = staticmethod(np.take)
    zeros = staticmethod(np.zeros)

    @staticmethod
    def array(x: Any, dtype: Any = None) -> np.ndarray:
        return np.asarray(x, dtype=dtype)

    @staticmethod
    def concatenate(arrs: list[np.ndarray], axis: int = 0) -> np.ndarray:
        return np.concatenate(arrs, axis=axis)


def _fake_tile_kernel(*_a: Any, **_k: Any) -> Any:
    """Mirror the candidate kernel's per-tile contract: -inf for bad slots, -1e30 for empty docs,
    -2**100 (< -1e30, exact in float32) for doc 4 so valid extreme scores are not clobbered, 1.0 otherwise."""

    def run(inputs: list[Any], output_shapes: list[tuple[int, ...]], **_kw: Any) -> tuple[np.ndarray]:
        offs, cand = np.asarray(inputs[3]), np.asarray(inputs[4])
        n_docs = offs.size - 1
        out = np.ones(output_shapes[0], dtype=np.float32)
        safe = np.clip(cand, 0, n_docs - 1)
        out[safe == 4] = np.float32(-(2.0**100))
        out[offs[safe + 1] <= offs[safe]] = -1e30
        out[(cand < 0) | (cand >= n_docs)] = -np.inf
        return (out,)

    return run


@pytest.mark.parametrize("q_toks,valid_score", [(5, 1.0), (8, 1.0), (17, 3.0), (24, 3.0)])
def test_candidate_scores_keep_sentinels_across_query_tiles(monkeypatch: pytest.MonkeyPatch, q_toks: int, valid_score: float) -> None:
    monkeypatch.setattr(pq4d, "_resolve_use_metal", lambda _v: _FakeKernelMX)
    monkeypatch.setattr(pq4d, "_build_pq4d_c16_maxsim_lut_kernel", lambda *a, **k: (lambda **kw: (np.zeros(kw["output_shapes"][0], np.float32),)))
    monkeypatch.setattr(pq4d, "_build_pq4d_c16_maxsim_q8_kernel", _fake_tile_kernel)
    offs = np.array([0, 3, 3, 5, 5, 9, 12], dtype=np.int32)  # docs 1 and 3 are empty; doc 4 scores -2**100/tile
    cand = np.array([[0, 1, 4, -1], [6, 2, 3, 99]], dtype=np.int32)  # 6 and 99 are out of range
    q = np.zeros((2, q_toks, 128), dtype=np.float32)
    cb = np.zeros((16, 4), dtype=np.float32)
    codes = np.zeros((12, 4), dtype=np.uint32)
    sb = np.zeros((12, 2), dtype=np.float16)
    out = pq4d.pq4d_c16_maxsim_score_candidates_metal(q, np.zeros((2, q_toks), np.float32), cb, codes, offs, cand, sb)
    expected = np.array(
        [[valid_score, -1e30, np.float32(-(2.0**100) * valid_score), -np.inf], [-np.inf, valid_score, -1e30, -np.inf]],
        dtype=np.float32,
    )
    assert np.array_equal(out, expected)


def test_append_and_close_clear_cached_metal_buffers() -> None:
    idx = _tiny_maxsim()
    idx._metal_bufs = ((), {"sentinel": True})
    rng = np.random.default_rng(9)
    idx.append(rng.standard_normal((6, 128)).astype(np.float32), np.array([0, 6], dtype=np.int32))
    assert idx._metal_bufs is None
    idx._metal_bufs = ((), {"sentinel": True})
    idx.close()
    assert idx._metal_bufs is None
    empty = ivf.IVFMaxSimIndex.build(np.empty((0, 128), dtype=np.float32), np.array([0], dtype=np.int32), nlist=2)
    empty._metal_bufs = ((), {"sentinel": True})
    empty.append(rng.standard_normal((6, 128)).astype(np.float32), np.array([0, 6], dtype=np.int32))
    assert empty._metal_bufs is None


def test_candidate_scores_validate_shapes_and_dtypes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pq4d, "_resolve_use_metal", lambda _v: _FakeKernelMX)
    offs = np.array([0, 2, 4], dtype=np.int32)
    q = np.zeros((2, 3, 128), dtype=np.float32)
    qc = np.zeros((2, 3), dtype=np.float32)
    cb = np.zeros((16, 4), dtype=np.float32)
    codes = np.zeros((4, 4), dtype=np.uint32)
    cand = np.zeros((2, 4), dtype=np.int32)
    sb = np.zeros((4, 2), dtype=np.float16)
    with pytest.raises(ValueError, match="non-None"):
        pq4d.pq4d_c16_maxsim_score_candidates_metal(q, qc, cb, codes, offs, cand, None)
    with pytest.raises(ValueError, match="non-None"):
        pq4d.pq4d_c16_maxsim_score_candidates_metal(q, qc, None, codes, offs, cand, sb)
    with pytest.raises(ValueError):
        pq4d.pq4d_c16_maxsim_score_candidates_metal(q, np.zeros((2, 2), np.float32), cb, codes, offs, cand, sb)
    with pytest.raises(ValueError):
        pq4d.pq4d_c16_maxsim_score_candidates_metal(q, qc, cb, codes, offs, np.zeros((3, 4), np.int32), sb)
    with pytest.raises(ValueError):
        pq4d.pq4d_c16_maxsim_score_candidates_metal(q, qc, cb, codes, offs, np.zeros((4,), np.int32), sb)
    with pytest.raises(ValueError, match="1D doc_offsets"):
        pq4d.pq4d_c16_maxsim_score_candidates_metal(q, qc, cb, codes, np.zeros((2, 2), np.int32), cand, sb)
    with pytest.raises(ValueError, match="int32"):
        pq4d.pq4d_c16_maxsim_score_candidates_metal(q, qc, cb, codes, offs, cand.astype(np.int64), sb)
    with pytest.raises(ValueError, match="float32"):
        pq4d.pq4d_c16_maxsim_score_candidates_metal(q.astype(np.float16), qc, cb, codes, offs, cand, sb)
    with pytest.raises(ValueError, match="codebook_f32"):
        pq4d.pq4d_c16_maxsim_score_candidates_metal(q, qc, np.zeros((8, 4), np.float32), codes, offs, cand, sb)
    with pytest.raises(ValueError, match="codes_packed_u32"):
        pq4d.pq4d_c16_maxsim_score_candidates_metal(q, qc, cb, np.zeros((4, 4), np.int32), offs, cand, sb)
    with pytest.raises(ValueError, match="codes_packed_u32"):
        pq4d.pq4d_c16_maxsim_score_candidates_metal(q, qc, cb, np.zeros((4, 8), np.uint32), offs, cand, sb)
    with pytest.raises(ValueError, match="scale_bias_f16"):
        pq4d.pq4d_c16_maxsim_score_candidates_metal(q, qc, cb, codes, offs, cand, sb.view(np.uint16))
    with pytest.raises(ValueError, match="scale_bias_f16"):
        pq4d.pq4d_c16_maxsim_score_candidates_metal(q, qc, cb, codes, offs, cand, np.zeros((3, 2), np.float16))
    with pytest.raises(ValueError, match="scale_bias_f16"):
        pq4d.pq4d_c16_maxsim_score_candidates_metal(q, qc, cb, codes, offs, cand, np.zeros((4, 1), np.float16))


# ---------------------------------------------------------------------------
# Metal integration (spawned children)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _ON_METAL_HOST, reason="Apple Metal required")
def test_builders_release_once_and_search_never_does_gpu() -> None:
    proc = _run_child(
        """
        import numpy as np
        import fast_search.backends.ivf_metal as im
        mx = im._resolve_use_metal("auto")
        if mx is None:
            print("NO_METAL"); raise SystemExit(0)
        calls = []
        real = im._release_mlx_build_cache
        def spy(m):
            calls.append(int(m.get_cache_memory()))
            real(m)
        im._release_mlx_build_cache = spy
        im._BUILD_CACHE_RELEASE_BYTES = 0  # small fixture: force the release branch
        x = np.random.default_rng(5).standard_normal((6000, 256)).astype(np.float32)
        idx = im.build_ivfpq4d_metal(x, nlist=16, use_metal=True, kmeans_iters=3, pq_iters=3)
        assert len(calls) == 1 and calls[0] > 0 and mx.get_cache_memory() == 0, (calls, mx.get_cache_memory())
        m_idx = im.MetalIVFIndex.build(x, nlist=16, codec="both", kmeans_iters=3, pq_iters=3)
        assert len(calls) == 2 and calls[1] > 0 and mx.get_cache_memory() == 0, (calls, mx.get_cache_memory())
        im.MetalIVFIndex.from_ivfpq4d(idx).search(x[:8], top_k=5, nprobe=4)
        im.search_ivfpq4d_metal(idx, x[:8], top_k=5, nprobe=4, force_metal=True)
        assert len(calls) == 2 and m_idx.num_vectors == 6000, calls  # searches never release
        print("OK")
        """
    )
    if "NO_METAL" in proc.stdout:
        pytest.skip("MLX Metal unavailable")
    assert proc.returncode == 0 and "OK" in proc.stdout, proc.stderr[-3000:]


@pytest.mark.skipif(not _ON_METAL_HOST, reason="Apple Metal required")
def test_metal_stage1_only_matches_exact_pq_oracle_gpu() -> None:
    """With no FP16 rerank the output is the Stage-1 result itself: compare it to exact NumPy PQ MaxSim."""
    proc = _run_child(
        """
        import numpy as np
        import fast_search.ivf as ivf
        from fast_search.codecs.pq4d import pq4d_c16_score_dense_cpu
        from fast_search.vpack import maxsim_aggregate_cpu
        if ivf._resolve_use_metal("auto") is None:
            print("NO_METAL"); raise SystemExit(0)
        rng = np.random.default_rng(21)
        lens = np.clip(rng.lognormal(np.log(12), 0.7, 400).round(), 1, 60).astype(np.int32)
        offs = np.zeros(lens.size + 1, dtype=np.int32)
        np.cumsum(lens, out=offs[1:])
        toks = rng.standard_normal((offs[-1], 256)).astype(np.float32)
        for rr in (False, True):
            idx = ivf.IVFMaxSimIndex.build(toks, offs, nlist=16, kmeans_iters=3, pq_iters=3, include_rerank_fp16=rr)
            for qt in (3, 8, 11):
                q = ivf.l2_normalize_f32(toks[rng.integers(0, offs[-1], (6, qt))])
                for nprobe in (16, 4):  # fixed all-docs candidate set, then routed candidates
                    sc, ids = idx.search(q, top_k=12, nprobe=nprobe, rerank_k=0, use_metal=True)
                    for qi in range(len(q)):
                        q_rot, q_c = ivf._prepare_pq4d_queries_cpu(q[qi], idx.mu_f32, idx._r1_f32, idx._r2_f32)
                        exact = maxsim_aggregate_cpu(
                            pq4d_c16_score_dense_cpu(q_rot, q_c, idx.codebook_f32, idx.codes_u32, idx.scale_bias_f16), offs)
                        got = ids[qi][ids[qi] >= 0]
                        assert np.allclose(sc[qi][: got.size], exact[got], rtol=1e-5, atol=1e-4), (rr, qt, nprobe)
                        assert np.all(np.diff(sc[qi][: got.size]) <= 1e-6)
                        if nprobe == 16:  # every document is a candidate: the top-12 must be exact
                            kth = np.sort(exact)[::-1][11]
                            assert got.size == 12 and np.all(exact[got] >= kth - 1e-4), (rr, qt)
        print("OK")
        """
    )
    if "NO_METAL" in proc.stdout:
        pytest.skip("MLX Metal unavailable")
    assert proc.returncode == 0 and "OK" in proc.stdout, proc.stderr[-3000:]


@pytest.mark.skipif(not _ON_METAL_HOST, reason="Apple Metal required")
def test_metal_stage1_matches_cpu_without_leaks_gpu() -> None:
    proc = _run_child(
        """
        import numpy as np
        import fast_search.ivf as ivf
        if ivf._resolve_use_metal("auto") is None:
            print("NO_METAL"); raise SystemExit(0)
        hits = []
        real = ivf.pq4d_c16_maxsim_score_candidates_metal
        ivf.pq4d_c16_maxsim_score_candidates_metal = lambda *a: hits.append(1) or real(*a)
        rng = np.random.default_rng(11)
        lens = np.clip(rng.lognormal(np.log(20), 0.8, 900).round(), 2, 120).astype(np.int32)
        lens[[50, 51, 52]] = 0
        lens[[60, 61]] = 1
        lens[[3, 4]] = 9
        offs = np.zeros(lens.size + 1, dtype=np.int32)
        np.cumsum(lens, out=offs[1:])
        cent = rng.standard_normal((32, 256)).astype(np.float32)
        toks = cent[rng.zipf(1.6, offs[-1]) % 32] + 0.5 * rng.standard_normal((offs[-1], 256)).astype(np.float32)
        toks[offs[4]:offs[5]] = toks[offs[3]:offs[4]]  # tied twin documents
        ext = rng.permutation(np.arange(5000, 5000 + 2 * lens.size, 2))
        for doc_ids in (None, ext):
            idx = ivf.IVFMaxSimIndex.build(toks, offs, nlist=24, doc_ids=doc_ids, kmeans_iters=4, pq_iters=4)
            ids_ext = idx.doc_ids_i64
            base = np.concatenate([toks[offs[3]:offs[3] + 2][None], toks[rng.integers(0, offs[-1], (11, 2))]])
            for extra in (0, 7):
                q = base if not extra else np.concatenate(
                    [base, 0.1 * rng.standard_normal((12, extra, 256)).astype(np.float32)], axis=1)
                mask = np.zeros(lens.size, dtype=bool)
                mask[rng.choice(lens.size, 650, replace=False)] = True
                filters = (
                    {},
                    {"allow_ids": ids_ext[rng.choice(lens.size, 700, replace=False)]},  # routed with bitset
                    {"allow_ids": ids_ext[rng.choice(lens.size, 300, replace=False)]},  # fixed candidate set
                    {"allow_mask": mask},
                )
                for kw in filters:
                    n0 = len(hits)
                    a = idx.search(q, top_k=10, **kw)
                    b = idx.search(q, top_k=10, use_metal=True, **kw)
                    assert len(hits) == n0 + 1, ("Metal Stage-1 did not dispatch", sorted(kw))
                    assert np.array_equal(a[1], b[1]) and np.allclose(a[0], b[0], rtol=1e-6, atol=1e-6)
                    allowed = (set(int(v) for v in kw["allow_ids"]) if "allow_ids" in kw
                               else set(int(v) for v in ids_ext[mask]) if "allow_mask" in kw else None)
                    if allowed is not None:
                        assert all(int(v) in allowed for v in b[1].ravel() if v >= 0)
            twins = sorted(int(v) for v in ids_ext[[3, 4]])
            twin_q = toks[offs[3]:offs[4]][None]
            ta, tb = idx.search(twin_q, top_k=10), idx.search(twin_q, top_k=10, use_metal=True)
            assert np.array_equal(ta[1], tb[1]) and tb[1][0, :2].tolist() == twins, (tb[1][0, :4].tolist(), twins)
        # append() must clear and refresh the device copies: new documents are scored, results match CPU.
        new = rng.standard_normal((30, 256)).astype(np.float32)
        idx.append(new, np.array([0, 12, 30], dtype=np.int32), doc_ids=[900_001, 900_003])
        assert idx._metal_bufs is None
        qa = new[None, 12:14]
        n0 = len(hits)
        a, b = idx.search(qa, top_k=5), idx.search(qa, top_k=5, use_metal=True)
        assert len(hits) == n0 + 1 and np.array_equal(a[1], b[1]) and 900_003 in b[1].ravel().tolist()
        # 0 < rerank_k < top_k must preserve full top_k on both fixed and routed paths (CPU == Metal).
        for np_val in (idx.nlist, 4):
            a_rk = idx.search(q[:4], top_k=12, nprobe=np_val, rerank_k=4)
            b_rk = idx.search(q[:4], top_k=12, nprobe=np_val, rerank_k=4, use_metal=True)
            assert np.all(b_rk[1] >= 0), (np_val, b_rk[1].tolist())
            assert np.array_equal(a_rk[1], b_rk[1]) and np.allclose(a_rk[0], b_rk[0], rtol=1e-6, atol=1e-6)
        # Empty-only candidate set and n_q > 64 chunk boundary match CPU exactly.
        empty_ids = idx.doc_ids_i64[[50, 51, 52]]
        ae = idx.search(q[:2], top_k=3, nprobe=idx.nlist, allow_ids=empty_ids)
        be = idx.search(q[:2], top_k=3, nprobe=idx.nlist, allow_ids=empty_ids, use_metal=True)
        assert np.array_equal(ae[1], be[1]) and np.allclose(ae[0], be[0], rtol=1e-6, atol=1e-6)
        q70 = rng.standard_normal((70, 9, 256)).astype(np.float32)
        a70 = idx.search(q70, top_k=5, nprobe=4, rerank_k=0)
        b70 = idx.search(q70, top_k=5, nprobe=4, rerank_k=0, use_metal=True)
        assert np.array_equal(a70[1], b70[1]) and np.allclose(a70[0], b70[0], rtol=1e-5, atol=1e-5)
        # 2D single-query, cpu_backend="numpy" + use_metal=True, and NaN/Inf query tokens match CPU.
        a2d = idx.search(q[0], top_k=5, nprobe=4)
        b2d = idx.search(q[0], top_k=5, nprobe=4, use_metal=True)
        assert a2d[1].shape == (5,) and np.array_equal(a2d[1], b2d[1]) and np.allclose(a2d[0], b2d[0], rtol=1e-6, atol=1e-6)
        anp = idx.search(q[:2], top_k=5, nprobe=4, cpu_backend="numpy")
        bnp = idx.search(q[:2], top_k=5, nprobe=4, cpu_backend="numpy", use_metal=True)
        assert np.array_equal(anp[1], bnp[1]) and np.allclose(anp[0], bnp[0], rtol=1e-6, atol=1e-6)
        q_bad = q[:2].copy()
        q_bad[0, 0, 0] = np.nan
        q_bad[1, 0, 0] = np.inf
        ab = idx.search(q_bad, top_k=5, nprobe=idx.nlist, rerank_k=0)
        bb = idx.search(q_bad, top_k=5, nprobe=idx.nlist, rerank_k=0, use_metal=True)
        assert np.array_equal(ab[1], bb[1]) and np.allclose(ab[0], bb[0], rtol=1e-5, atol=1e-5)
        # mmap load + Metal Stage-1 + close() releases both device buffers and mmap views cleanly.
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            idx.save_mmap(td)
            mm = ivf.IVFMaxSimIndex.load_mmap(td)
            ma = mm.search(qa, top_k=5, use_metal=False)
            mb = mm.search(qa, top_k=5, use_metal=True)
            assert np.array_equal(ma[1], mb[1]) and mm._metal_bufs is not None
            mm.close()
            assert mm._metal_bufs is None
        print("OK", len(hits))
        """
    )
    if "NO_METAL" in proc.stdout:
        pytest.skip("MLX Metal unavailable")
    assert proc.returncode == 0 and "OK" in proc.stdout, proc.stderr[-3000:]
