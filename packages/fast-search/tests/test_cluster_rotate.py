"""CPU tests for the ROTATE cluster: native structured OSQ query rotations (`fs-tae7`) and the
parked Metal `Q_3` fusion trigger (`fs-e3gd`)."""

from __future__ import annotations

import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from fast_search.codecs import osq
from fast_search.codecs.common import (
    ROT_MODE_FUSED_PCA_ROT,
    ROT_MODE_FWHT128X2,
    ROT_MODE_H12_PALEY_FWHT,
    ROT_MODE_Q3_FWHT,
    _cached_sgha_signs,
    _paley_h12_unscaled_np,
    _sylvester_unscaled_np,
    l2_normalize_f32,
    rotate_v3_vectors,
)
from fast_search.vpack import CompressedVPackIndex, open_vpack_v3, write_vpack_v3

STRUCTURED = (ROT_MODE_Q3_FWHT, ROT_MODE_H12_PALEY_FWHT)
SEED = 42


def _native_available() -> bool:
    return osq._load_osq_native_lib(osq._resolve_osq_kernel_mode("auto")) is not None


needs_native = pytest.mark.skipif(not _native_available(), reason="no C++ compiler for the OSQ kernel")


def _rot(x: np.ndarray, rm: int, **kw) -> np.ndarray:
    return osq._rotate_osq_rows(x, rot_mode=rm, seed=SEED, r1=None, r2=None, signs=None, **kw)


def _ref64(x: np.ndarray, rm: int) -> np.ndarray:
    d = int(x.shape[1])
    k = 12 if rm == ROT_MODE_H12_PALEY_FWHT else 3
    m = d // k
    y = (x.astype(np.float64) * _cached_sgha_signs(d, SEED)).reshape(-1, k, m) @ _sylvester_unscaled_np(m)
    if k == 12:
        out = np.einsum("ik,nkm->nim", _paley_h12_unscaled_np().astype(np.float64), y) / math.sqrt(d)
    else:
        y = y / math.sqrt(m)
        out = y - (2.0 / 3.0) * y.sum(axis=1, keepdims=True)
    return out.reshape(-1, d)


# ---------------------------------------------------------------------------------------- kernel


@needs_native
@pytest.mark.parametrize("rm", STRUCTURED)
@pytest.mark.parametrize("d", [96, 192, 384, 768, 1536])
def test_native_rotation_matches_fp64_and_numpy(rm: int, d: int) -> None:
    try:
        osq.validate_v3_dim(d, rot_mode=rm)
    except ValueError:
        pytest.skip(f"rot_mode={rm} does not support d={d}")
    rng = np.random.default_rng(d + rm)
    for b in (1, 3, 17):
        x = rng.standard_normal((b, d)).astype(np.float32)
        x[0] = 0.0
        got = _rot(x, rm)
        assert got.dtype == np.float32 and got.shape == x.shape
        assert np.max(np.abs(got - _ref64(x, rm))) <= 2e-6
        assert np.max(np.abs(got - rotate_v3_vectors(x, rot_mode=rm, seed=SEED))) <= 2e-6
        assert np.all(got[0] == 0.0) and not np.any(np.signbit(got[0]))


@needs_native
@pytest.mark.parametrize("rm", STRUCTURED)
def test_native_rotation_is_thread_and_backend_invariant(rm: int) -> None:
    x = np.random.default_rng(5).standard_normal((4099, 384)).astype(np.float32)
    single = _rot(x, rm, max_threads=1)
    assert np.array_equal(single, _rot(x, rm, max_threads=4))
    assert np.array_equal(single[:64], _rot(x[:64], rm, cpu_backend="portable_cpp", max_threads=1))


@needs_native
@pytest.mark.parametrize("rm,name", [(ROT_MODE_Q3_FWHT, "rotate_factorized_q3"), (ROT_MODE_H12_PALEY_FWHT, "rotate_paley_h12")])
def test_native_rotation_fails_closed(rm: int, name: str) -> None:
    for bad in (np.nan, np.inf, -np.inf):
        x = np.ones((3, 384), dtype=np.float32)
        x[2, 5] = bad
        with pytest.raises(ValueError, match=f"{name} received non-finite input"):
            _rot(x, rm)
    for d in (128, 160, 200, 1024):
        for rows in (1, 0):
            with pytest.raises(ValueError, match="rot_mode="):
                _rot(np.ones((rows, d), dtype=np.float32), rm)
    with pytest.raises(ValueError, match="signs contains non-finite"):
        osq._rotate_osq_rows(
            np.ones((1, 384), np.float32), rot_mode=rm, seed=SEED, r1=None, r2=None, signs=np.full(384, np.nan, np.float32)
        )
    with pytest.raises(ValueError, match="signs contains non-finite"):
        osq._rotate_osq_rows(
            np.empty((0, 384), np.float32), rot_mode=rm, seed=SEED, r1=None, r2=None, signs=np.full(384, np.nan, np.float32)
        )
    with pytest.raises(ValueError, match="signs must be 1D of length 384"):
        osq._rotate_osq_rows(np.ones((1, 384), np.float32), rot_mode=rm, seed=SEED, r1=None, r2=None, signs=np.ones(96, np.float32))
    with pytest.raises(ValueError, match="rot_mode="):
        osq._rotate_osq_rows(np.ones((1, 128), np.float32), rot_mode=rm, seed=SEED, r1=None, r2=None, signs=np.ones(96, np.float32))
    with pytest.raises(ValueError, match="rot_mode must be an integer"):
        osq._rotate_osq_rows(np.ones((1, 384), np.float32), rot_mode=True, seed=SEED, r1=None, r2=None, signs=None)  # type: ignore[arg-type]
    assert _rot(np.empty((0, 384), np.float32), rm).shape == (0, 384)


def test_numpy_backend_and_legacy_fwht_keep_the_reference_path() -> None:
    x = np.random.default_rng(9).standard_normal((5, 384)).astype(np.float32)
    for rm in STRUCTURED:
        assert np.array_equal(_rot(x, rm, cpu_backend="numpy"), rotate_v3_vectors(x, rot_mode=rm, seed=SEED))
    assert np.array_equal(_rot(x, ROT_MODE_FWHT128X2), rotate_v3_vectors(x, rot_mode=ROT_MODE_FWHT128X2, seed=SEED))


# ------------------------------------------------------------------------- archive matrix


def _corpus(n: int, q: int, d: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    mu = l2_normalize_f32(rng.standard_normal((1, d)).astype(np.float32))
    basis = rng.standard_normal((min(48, d // 2), d)).astype(np.float32) / math.sqrt(d)
    docs = l2_normalize_f32(0.7 * mu + rng.standard_normal((n, basis.shape[0])).astype(np.float32) @ basis
                            + 0.05 * rng.standard_normal((n, d)).astype(np.float32))
    qs = l2_normalize_f32(0.7 * mu + rng.standard_normal((q, basis.shape[0])).astype(np.float32) @ basis)
    docs[[0, 31, n - 1]] = 0.0  # zero rows, including the tail block
    return docs, qs


# Nine archives: both OSQ codecs, every rotation mode, every 4-bit quantizer, PCA with and without fusion.
ARCHIVES = [
    ("osq_2b", 256, ROT_MODE_FWHT128X2, 0, None),
    ("osq_4b", 256, ROT_MODE_FWHT128X2, 0, None),
    ("osq_4b", 192, ROT_MODE_Q3_FWHT, 0, None),
    ("osq_4b", 192, ROT_MODE_H12_PALEY_FWHT, 0, None),
    ("osq_2b", 96, ROT_MODE_H12_PALEY_FWHT, 0, None),
    ("osq_4b", 384, ROT_MODE_H12_PALEY_FWHT, 1, None),
    ("osq_4b", 384, ROT_MODE_Q3_FWHT, 2, None),
    ("osq_4b", 256, ROT_MODE_H12_PALEY_FWHT, 0, 96),
    ("osq_4b", 384, ROT_MODE_FUSED_PCA_ROT, 0, 192),
]


@pytest.mark.parametrize("codec,d,rm,qm,pca", ARCHIVES)
def test_reference_archives_keep_ids_under_native_rotation(
    tmp_path: Path, codec: str, d: int, rm: int, qm: int, pca: int | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    docs, qs = _corpus(1013, 16, d, seed=d + rm + qm)
    ref = osq.OsqIndex.build(
        docs, codec=codec, rot_mode=rm, quant_mode=qm, pca_dim=pca, include_rerank_fp16=True, cpu_backend="numpy", max_threads=2
    )
    path = tmp_path / f"{codec}_{rm}_{qm}_{pca}.vpack"
    digest = write_vpack_v3(path, ref, include_rerank_fp16=True)
    with open_vpack_v3(path, trusted_sidecar_digest=digest) as h:
        assert h.header["rotMode"] == rm and h.header["quantMode"] == qm
        idx = h.index
        nat = {b: idx.search_dense(qs[:b], k=10, use_rerank=False, max_threads=2) for b in (1, 2, 4, 8, 16)}
        nat_rr = idx.search_dense(qs, k=10, rerank_top_r=48, max_threads=2)
        nat_scores = idx.score_all(qs, max_threads=2)
        monkeypatch.setattr(osq, "_STRUCTURED_ROT_FN_NAMES", {})
        for b, (ids, sc) in nat.items():
            ref_ids, ref_sc = idx.search_dense(qs[:b], k=10, use_rerank=False, max_threads=2)
            assert np.array_equal(ids, ref_ids), f"B={b} identifiers changed"
            np.testing.assert_allclose(sc, ref_sc, rtol=0, atol=2e-5)
        rr_ids, _ = idx.search_dense(qs, k=10, rerank_top_r=48, max_threads=2)
        assert np.array_equal(nat_rr[0], rr_ids)
        ref_scores = idx.score_all(qs, max_threads=2)
        np.testing.assert_allclose(nat_scores, ref_scores, rtol=0, atol=2e-5)
        zero_cols = np.flatnonzero(np.linalg.norm(docs, axis=1) == 0)
        assert np.all(nat_scores[:, zero_cols] == 0.0)
        if rm not in STRUCTURED:
            assert np.array_equal(nat_scores, ref_scores)  # untouched paths stay bit-identical
    monkeypatch.undo()

    # Encoding keeps the canonical NumPy rotation: a default rebuild reproduces the archive payload.
    fresh = osq.OsqIndex.build(docs, codec=codec, rot_mode=rm, quant_mode=qm, pca_dim=pca, max_threads=2)
    assert np.array_equal(fresh.codes_packed, ref.codes_packed)
    assert np.array_equal(fresh.scale_bias_f16.view(np.uint16), ref.scale_bias_f16.view(np.uint16))


@pytest.mark.parametrize("rm", STRUCTURED)
def test_identifier_check_detects_a_wrong_rotation(rm: int) -> None:
    """Negative control: the ID comparison above must fail when the query rotation is wrong."""
    docs, qs = _corpus(1013, 16, 192, seed=21)
    idx = osq.OsqIndex.build(docs, codec="osq_4b", rot_mode=rm, max_threads=2)

    def top10(seed: int) -> np.ndarray:
        _, q_rot, q_const, _, _, _ = osq._prepare_osq_queries_cpu(
            qs, idx.mu_f32, None, None, rot_mode=rm, fwht_seed=seed, sgha_signs=None, query_cone_proj="off"
        )
        return osq.topk_osq_4b_fast(q_rot, q_const, idx.codes_packed, idx.scale_bias_f16, k=10, max_threads=2)[0]

    good = top10(idx.fwht_seed)
    assert np.array_equal(good, idx.search_dense(qs, k=10, use_rerank=False, query_cone_proj="off", max_threads=2)[0])
    assert not np.array_equal(good, top10(idx.fwht_seed + 1))


@pytest.mark.parametrize("rm", STRUCTURED)
@pytest.mark.parametrize("pca", [None, 96])
def test_native_query_rotation_preserves_nan_and_inf_query_contract(rm: int, pca: int | None) -> None:
    d = 256 if pca is not None else 192
    docs, qs = _corpus(300, 4, d, seed=3 + rm + (pca or 0))
    idx = osq.OsqIndex.build(docs, codec="osq_4b", rot_mode=rm, pca_dim=pca, max_threads=1)
    bad = qs.copy()
    bad[1, 7] = np.nan
    bad[2, 3] = np.inf
    sc = idx.score_all(bad, max_threads=1)
    assert np.all(np.isnan(sc[1])) and np.all(np.isnan(sc[2]))
    assert np.all(np.isfinite(sc[[0, 3]]))
    ids, top_sc = idx.search_dense(bad, k=5, use_rerank=False, max_threads=1)
    assert np.all(ids[1] == -1) and np.all(ids[2] == -1)
    assert np.all(np.isfinite(top_sc[[0, 3]]))


def test_structured_rotation_stays_mlx_free_in_subprocess() -> None:
    code = (
        "import sys\n"
        "for blocked in ('mlx', 'mlx.core', 'fast_shared'):\n"
        "    sys.modules[blocked] = None\n"
        "import numpy as np\n"
        "from fast_search.codecs import osq\n"
        "from fast_search.codecs.common import ROT_MODE_Q3_FWHT, ROT_MODE_H12_PALEY_FWHT\n"
        "rng = np.random.default_rng(17)\n"
        "docs = rng.standard_normal((160, 192)).astype(np.float32)\n"
        "for rm in (ROT_MODE_Q3_FWHT, ROT_MODE_H12_PALEY_FWHT):\n"
        "    idx = osq.OsqIndex.build(docs, codec='osq_4b', rot_mode=rm, max_threads=2)\n"
        "    ids, sc = idx.search_dense(docs[:4], k=5, use_rerank=False, max_threads=2)\n"
        "    assert ids.shape == (4, 5) and list(ids[:, 0]) == [0, 1, 2, 3]\n"
        "    all_sc = idx.score_all(docs[:4], max_threads=2)\n"
        "    assert all_sc.shape == (4, 160) and np.all(np.isfinite(all_sc))\n"
        "assert 'mlx' not in sys.modules or sys.modules['mlx'] is None\n"
        "print('ROTATE_MLX_FREE_OK')\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "ROTATE_MLX_FREE_OK" in proc.stdout


def test_structured_build_rejects_unsupported_dims() -> None:
    docs = np.random.default_rng(1).standard_normal((40, 256)).astype(np.float32)
    for rm in STRUCTURED:
        with pytest.raises(ValueError, match="rot_mode="):
            osq.OsqIndex.build(docs, codec="osq_4b", rot_mode=rm)


# ------------------------------------------------------------------- fs-e3gd parked trigger


def test_no_metal_route_reaches_structured_rotation(tmp_path: Path) -> None:
    """`fs-e3gd` stays parked: only pure-CPU OSQ accepts rotMode 1/2, and non-OSQ loaders reject them."""
    docs, qs = _corpus(200, 2, 192, seed=8)
    oidx = osq.OsqIndex.build(docs, codec="osq_4b", rot_mode=ROT_MODE_Q3_FWHT, max_threads=1)
    path = tmp_path / "q3.vpack"
    write_vpack_v3(path, oidx)
    with open_vpack_v3(path) as h:
        assert isinstance(h.index, osq.OsqIndex) and h.header["rotMode"] == ROT_MODE_Q3_FWHT
        with pytest.raises(ValueError, match="pure-CPU"):
            h.search_dense(qs, k=5, use_metal=True)
        ids_auto, _ = h.search_dense(qs, k=5, use_metal="auto")
        ids_cpu, _ = h.search_dense(qs, k=5, use_metal=False)
        assert np.array_equal(ids_auto, ids_cpu)
    pdocs = np.random.default_rng(2).standard_normal((64, 192)).astype(np.float32)
    for rm in STRUCTURED:
        with pytest.raises(ValueError, match="requires rot_mode=0"):
            write_vpack_v3(tmp_path / f"pq{rm}.vpack", pdocs, codec="pq4d_c16", rot_mode=rm, use_metal=False)
    cidx = CompressedVPackIndex.build(np.random.default_rng(3).standard_normal((64, 256)).astype(np.float32), codec="pq4d_c16", use_metal=False)
    for rm in STRUCTURED:
        with pytest.raises(ValueError, match="requires rot_mode=0"):
            write_vpack_v3(tmp_path / f"pqidx{rm}.vpack", cidx, rot_mode=rm)
