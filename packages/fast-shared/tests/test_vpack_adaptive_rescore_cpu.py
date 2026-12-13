"""CPU tests for fs-gwr8 error-calibrated adaptive z*sigma re-scoring and uncached NVMe disk prefetch."""

from __future__ import annotations

import json
import math
import os
import platform
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from fast_shared import _vpack_adaptive_rescore as ar
from fast_shared import cpu_kernels as ck
from fast_shared import vpack_compressed as vp
from fast_shared._vpack_common import DEFAULT_FWHT_SEED, _cached_fwht_signs, fwht128x2, l2_normalize_f32
from fast_shared._vpack_grouped9 import Grouped9
from fast_shared._vpack_packed10 import Packed10, sorted_topk
from fast_shared._vpack_pq4d import (
    compute_pq4d_residual_sigma,
    encode_pq4d_c16_with_codebook,
    fit_and_encode_pq4d_c16,
    quantize_sigma_u8,
    unpack_nibbles_u32,
)


def _make_clustered_corpus(n: int, dim: int, *, seed: int = 123, n_clusters: int = 16) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centers = l2_normalize_f32(rng.normal(size=(n_clusters, dim)).astype(np.float32))
    assign = rng.integers(0, n_clusters, size=n)
    noise = rng.normal(scale=0.18, size=(n, dim)).astype(np.float32)
    return l2_normalize_f32(centers[assign] + noise)


def _rewrite_v3_header(raw: bytes, mutate_fn) -> bytes:
    magic = vp.VPACK_MAGIC
    hlen = struct.unpack("<Q", raw[len(magic) : len(magic) + 8])[0]
    hdr = json.loads(raw[len(magic) + 8 : len(magic) + 8 + hlen].decode("utf-8"))
    mutate_fn(hdr)
    new_hdr = json.dumps(hdr, sort_keys=True, separators=(",", ":")).encode("utf-8")
    pad_len = len(magic) + 8 + hlen
    assert len(new_hdr) <= hlen + 64
    # Re-pad sections if header grew beyond old body start
    old_body_start = min(s["offset"] for s in hdr["sections"].values()) if hdr["sections"] else pad_len
    new_hdr_end = len(magic) + 8 + len(new_hdr)
    if new_hdr_end <= old_body_start:
        return (
            magic
            + struct.pack("<Q", len(new_hdr))
            + new_hdr
            + b"\x00" * (old_body_start - new_hdr_end)
            + raw[old_body_start:]
        )
    shift = vp._align64(new_hdr_end) - old_body_start
    for meta in hdr["sections"].values():
        meta["offset"] += shift
    new_hdr = json.dumps(hdr, sort_keys=True, separators=(",", ":")).encode("utf-8")
    new_body_start = old_body_start + shift
    return (
        magic
        + struct.pack("<Q", len(new_hdr))
        + new_hdr
        + b"\x00" * (new_body_start - (len(magic) + 8 + len(new_hdr)))
        + raw[old_body_start:]
    )


def test_zero_top_level_mlx_imports_and_kill_list_30_framing():
    env = dict(os.environ, FAST_SILICON_CPU_ONLY="1")
    code = (
        "import sys; "
        "import fast_shared._vpack_adaptive_rescore as ar; "
        "import fast_shared._vpack_pq4d as pq; "
        "import fast_shared.vpack_compressed as vp; "
        "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules; "
        "assert 'probabilistic early-exit' in (ar.__doc__ or '').lower(); "
        "assert 'not a deterministic worst-case' in (ar.__doc__ or '').lower(); "
        "assert 'probabilistic' in (vp.CompressedVPackIndex.search_dense.__doc__ or '').lower(); "
        "assert 'probabilistic' in (vp.CompressedVPackIndex.search_maxsim.__doc__ or '').lower()"
    )
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert res.returncode == 0, f"stderr={res.stderr}"


def test_clean_compile_werror_neon_and_linux_portable_runtime_parity(tmp_path):
    """Compile with -Wall -Wextra -Werror on native NEON + Linux std::thread/scalar simulation and verify parity."""
    b_native, lib_native = ar.get_adaptive_rescore_lib("auto")
    if lib_native is None:
        pytest.skip("C++ compiler unavailable")

    lib_linux_sim = ck._compile_shared_kernel(
        "vpack_adaptive_rescore_linux_sim_test",
        ar._ADAPTIVE_RESCORE_CPP_SOURCE,
        "portable_cpp",
        extra_flags=["-Wall", "-Wextra", "-Werror", "-DFS_FORCE_STD_THREAD_POOL=1", "-DFS_FORCE_SCALAR=1"],
        cache_dir=tmp_path,
    )
    assert lib_linux_sim is not None
    ar._bind_adaptive_rescore_argtypes(lib_linux_sim)

    # Verify runtime parity between native (NEON/AMX/GCD) and simulated Linux (std::thread + scalar)
    docs = _make_clustered_corpus(160, 512, seed=7)
    idx_p10 = vp.CompressedVPackIndex.build(docs, codec="pq4d_c16", rerank_precision="packed10", use_metal=False)
    sig_u8, sig_scale = idx_p10.ensure_sigma_u8()
    p10 = idx_p10.rerank_packed10
    assert p10 is not None
    q = _make_clustered_corpus(4, 512, seed=19)
    q_rot, q_sq, q_const = vp._rotate_query_cpu(q, idx_p10.mu_f32, idx_p10._r1_f32, idx_p10._r2_f32)
    q_norm = np.sqrt(q_sq).astype(np.float32)
    cids, cest = ck.pq4d_c16_topk_dense_fastscan(
        q_rot, q_const, idx_p10.codebook_f32, idx_p10._get_pq4d_fastscan_blocks(),
        idx_p10.scale_bias_f16, num_vectors=len(docs), k=128, raw_codes=idx_p10.codes_u32, max_threads=2,
    )

    out_i_nat, out_s_nat = ar.adaptive_packed10_rerank_fast(
        q, cids, cest, p10, sig_u8, sig_scale,
        q_norm=q_norm, q_const=q_const, scale_bias_f16=idx_p10.scale_bias_f16,
        k=10, z=3.25, force_adaptive=True, cpu_backend="auto", max_threads=4,
    )
    out_i_sim = np.empty((4, 10), dtype=np.int32)
    out_s_sim = np.empty((4, 10), dtype=np.float32)
    ev_sim = np.empty((4,), dtype=np.int32)
    rs_sim = np.empty((4,), dtype=np.int32)
    lib_linux_sim.fs_ar_adaptive_packed10_topk(
        q.ctypes.data, cids.ctypes.data, cest.ctypes.data,
        p10.high.ctypes.data, p10.low.ctypes.data, p10.scales.view(np.uint16).ctypes.data,
        sig_u8.ctypes.data, float(sig_scale), idx_p10.scale_bias_f16.view(np.uint16).ctypes.data,
        q_norm.ctypes.data, q_const.ctypes.data,
        3.25, 1, 16, 8, 1, 4, 128, 512, len(docs), 10, 4,
        out_i_sim.ctypes.data, out_s_sim.ctypes.data, ev_sim.ctypes.data, rs_sim.ctypes.data,
    )
    np.testing.assert_array_equal(out_i_sim, out_i_nat)
    np.testing.assert_allclose(out_s_sim, out_s_nat, atol=1e-5)

    # Also test MaxSim scalar + std::thread path vs native AMX/NEON
    offs = np.arange(0, 161, 4, dtype=np.int32)
    idx_ms = vp.CompressedVPackIndex.build(docs, codec="pq4d_c16", doc_offsets=offs, use_metal=False)
    doc_sig_u8, doc_sig_scale = idx_ms.ensure_sigma_u8()
    q_ms = _make_clustered_corpus(16, 512, seed=23).reshape(2, 8, 512).astype(np.float16).astype(np.float32)
    ms_cids = np.broadcast_to(np.arange(40, dtype=np.int32)[None, :], (2, 40)).copy()
    ms_cest = np.linspace(5.0, 1.0, 40, dtype=np.float32)[None, :].repeat(2, axis=0)
    ql2 = np.array([2.5, 2.5], dtype=np.float32)

    mi_nat, ms_nat = ar.adaptive_maxsim_fp16_rerank_fast(
        q_ms, ms_cids, ms_cest, idx_ms.rerank_fp16, offs, doc_sig_u8, doc_sig_scale,
        q_l2_scale=ql2, k=5, z=math.inf, force_adaptive=True, cpu_backend="auto", max_threads=2,
    )
    mi_sim = np.empty((2, 5), dtype=np.int32)
    ms_sim = np.empty((2, 5), dtype=np.float32)
    mev_sim = np.empty((2,), dtype=np.int32)
    mrs_sim = np.empty((2,), dtype=np.int32)
    lib_linux_sim.fs_ar_adaptive_maxsim_fp16_topk(
        q_ms.ctypes.data, ms_cids.ctypes.data, ms_cest.ctypes.data,
        idx_ms.rerank_fp16.view(np.uint16).ctypes.data, offs.ctypes.data,
        doc_sig_u8.ctypes.data, float(doc_sig_scale), ql2.ctypes.data,
        float(math.inf), 16, 8, 1, 2, 8, 40, 512, 40, 5, 2,
        mi_sim.ctypes.data, ms_sim.ctypes.data, mev_sim.ctypes.data, mrs_sim.ctypes.data,
    )
    np.testing.assert_array_equal(mi_sim, mi_nat)
    np.testing.assert_allclose(ms_sim, ms_nat, atol=1e-5)
    assert b_native in ("neon", "avx512", "avx512_vnni", "avx512_bw", "avx2_vnni", "avx2", "sse42", "portable_cpp")


def test_pq4d_sigma_helpers_and_encode_return_signatures():
    # Empty and zero arrays
    su_empty, sc_empty = quantize_sigma_u8(np.empty((0,), dtype=np.float32))
    assert su_empty.shape == (0,) and su_empty.dtype == np.uint8 and sc_empty == 0.0
    su_zero, sc_zero = quantize_sigma_u8(np.zeros((12,), dtype=np.float32))
    assert np.all(su_zero == 0) and sc_zero == 0.0
    with pytest.raises(ValueError, match="non-finite"):
        quantize_sigma_u8(np.array([0.1, np.nan], dtype=np.float32))
    with pytest.raises(ValueError, match="1D"):
        quantize_sigma_u8(np.zeros((2, 2), dtype=np.float32))

    # Ceil conservatism
    raw_sig = np.linspace(0.0, 0.37, 100, dtype=np.float32)
    su, sc = quantize_sigma_u8(raw_sig)
    assert su.dtype == np.uint8
    assert np.all(su.astype(np.float64) * sc + 1e-7 >= raw_sig.astype(np.float64))

    # Exact formula parity on PQ4D encoding + return signature backward compatibility
    docs = _make_clustered_corpus(128, 256, seed=31)
    docs[0] = 0.0
    mu = np.mean(docs[1:], axis=0, dtype=np.float64).astype(np.float32)
    r1, r2 = _cached_fwht_signs(256, DEFAULT_FWHT_SEED)
    x_rot = fwht128x2(docs - mu[None, :], r1, r2)

    cb2, codes2 = fit_and_encode_pq4d_c16(x_rot, iters=6, use_metal=False)
    cb3, codes3, sb3 = fit_and_encode_pq4d_c16(x_rot, iters=6, use_metal=False, return_scale_bias=True)
    cb4, codes4, su4, sc4 = fit_and_encode_pq4d_c16(x_rot, iters=6, use_metal=False, return_sigma_u8=True)
    cb5, codes5, sb5, su5, sc5 = fit_and_encode_pq4d_c16(
        x_rot, iters=6, use_metal=False, return_scale_bias=True, return_sigma_u8=True
    )
    np.testing.assert_array_equal(cb2, cb3)
    np.testing.assert_array_equal(cb3, cb5)
    np.testing.assert_array_equal(codes3, codes5)
    np.testing.assert_array_equal(sb3, sb5)

    # Compare against explicit FP64 formula
    cids = unpack_nibbles_u32(codes5)
    d_hat = cb5.astype(np.float64)[cids].reshape(128, 256)
    res = x_rot.astype(np.float64) - sb5[:, 0].astype(np.float64)[:, None] * d_hat
    ref_sig = (np.linalg.norm(res, axis=-1) / math.sqrt(255.0)).astype(np.float32)
    got_sig = compute_pq4d_residual_sigma(x_rot, cb5, codes5, sb5)
    np.testing.assert_allclose(got_sig, ref_sig, atol=1e-6)
    ref_su, ref_sc = quantize_sigma_u8(ref_sig)
    np.testing.assert_array_equal(su5, ref_su)
    assert math.isclose(sc5, ref_sc, rel_tol=1e-6)

    # Zero-vector sentinel (bias > 0) produces sigma_i == 0.0
    sb_zero_row = sb5.copy()
    sb_zero_row[0, 0] = np.float16(0.0)
    sb_zero_row[0, 1] = np.float16(1.0)
    sig_with_zero = compute_pq4d_residual_sigma(x_rot, cb5, codes5, sb_zero_row)
    assert sig_with_zero[0] == 0.0

    # encode_pq4d_c16_with_codebook signatures (including empty)
    enc_only = encode_pq4d_c16_with_codebook(x_rot, cb5, return_scale_bias=False, use_metal=False)
    assert isinstance(enc_only, np.ndarray)
    enc_sb = encode_pq4d_c16_with_codebook(x_rot, cb5, return_scale_bias=True, use_metal=False)
    assert len(enc_sb) == 2
    enc_sig_only = encode_pq4d_c16_with_codebook(x_rot, cb5, return_scale_bias=False, return_sigma_u8=True, use_metal=False)
    assert len(enc_sig_only) == 3
    np.testing.assert_array_equal(enc_sig_only[1], su4)
    enc_full = encode_pq4d_c16_with_codebook(x_rot, cb5, return_scale_bias=True, return_sigma_u8=True, use_metal=False)
    assert len(enc_full) == 4
    np.testing.assert_array_equal(enc_full[2], su5)
    assert math.isclose(enc_full[3], sc5, rel_tol=1e-6)

    e_empty = encode_pq4d_c16_with_codebook(np.empty((0, 256), dtype=np.float32), cb5, return_sigma_u8=True, use_metal=False)
    assert len(e_empty) == 4 and e_empty[2].shape == (0,) and e_empty[3] == 0.0

    # Multi-vector doc_offsets reduction with empty docs at start, middle, and end
    offs = np.array([0, 0, 10, 10, 50, 128, 128], dtype=np.int32)
    doc_su, doc_sc = ar.compute_pq4d_sigma_u8(
        x_rot, cb5, codes5, sb5, already_rotated=True, doc_offsets=offs
    )
    assert doc_su.shape == (6,)
    assert doc_su[0] == 0 and doc_su[2] == 0 and doc_su[5] == 0
    assert doc_su[1] > 0 and doc_su[3] > 0 and doc_su[4] > 0 and doc_sc > 0.0


@pytest.mark.parametrize("precision", ["packed10", "grouped9"])
@pytest.mark.parametrize("batch_size", [1, 2, 4, 8, 16])
def test_packed10_and_grouped9_parity_and_early_exit(precision, batch_size):
    docs = _make_clustered_corpus(320, 256, seed=41)
    idx = vp.CompressedVPackIndex.build(docs, codec="pq4d_c16", rerank_precision=precision, use_metal=False)
    sig_u8, sig_scale = idx.ensure_sigma_u8()
    store = idx.packed_refinement
    assert store is not None
    q = _make_clustered_corpus(batch_size, 256, seed=99)
    q_rot, q_sq, q_const = vp._rotate_query_cpu(q, idx.mu_f32, idx._r1_f32, idx._r2_f32)
    q_norm = np.sqrt(q_sq).astype(np.float32)
    r_max = 256
    cids, cest = ck.pq4d_c16_topk_dense_fastscan(
        q_rot, q_const, idx.codebook_f32, idx._get_pq4d_fastscan_blocks(),
        idx.scale_bias_f16, num_vectors=len(docs), k=r_max, raw_codes=idx.codes_u32, max_threads=2,
    )
    fn = ar.adaptive_packed10_rerank_fast if precision == "packed10" else ar.adaptive_grouped9_rerank_fast

    # Exact parity at z=inf vs production store.topk (including k=80 > 64 heap path!)
    for k in (10, 80):
        ref_i, ref_s = store.topk(q, cids, k, mx=None, backend="auto", max_threads=2)
        for backend in ("auto", "portable_cpp", "numpy"):
            got_i, got_s, st = fn(
                q, cids, cest, store, sig_u8, sig_scale,
                q_norm=q_norm, q_const=q_const, scale_bias_f16=idx.scale_bias_f16,
                k=k, z=math.inf, force_adaptive=True, cpu_backend=backend, max_threads=4, return_stats=True,
            )
            assert st["used_adaptive"] is True
            np.testing.assert_array_equal(got_i, ref_i)
            np.testing.assert_allclose(got_s, ref_s, atol=1e-5)

    # Calibrated z=3.25 prunes tail candidates while preserving exact score accuracy on returned docs
    ad_i, ad_s, ad_st = fn(
        q, cids, cest, store, sig_u8, sig_scale,
        q_norm=q_norm, q_const=q_const, scale_bias_f16=idx.scale_bias_f16,
        k=10, z=3.25, force_adaptive=True, cpu_backend="auto", max_threads=4, return_stats=True,
    )
    assert ad_st["used_adaptive"] is True
    assert float(np.mean(ad_st["evals"])) < r_max
    recon = store.reconstruct(slice(None))
    truth = q @ recon.T
    np.testing.assert_allclose(ad_s, np.take_along_axis(truth, ad_i, axis=1), atol=1e-5)


@pytest.mark.parametrize("q_toks", [1, 8])
def test_maxsim_fp16_exact_score_parity_and_early_exit(q_toks):
    rng = np.random.default_rng(77)
    # 160 docs with variable lengths (including empty doc and longer doc)
    lengths = rng.integers(2, 8, size=160, dtype=np.int32)
    lengths[5] = 0
    lengths[17] = 16
    offs = np.concatenate([[0], np.cumsum(lengths, dtype=np.int32)])
    toks = _make_clustered_corpus(int(offs[-1]), 512, seed=78, n_clusters=24)
    idx = vp.CompressedVPackIndex.build(toks, codec="pq4d_c16", doc_offsets=offs, use_metal=False)
    doc_sig_u8, doc_sig_scale = idx.ensure_sigma_u8()
    assert idx.rerank_fp16 is not None and doc_sig_u8.shape == (160,)

    n_q = 4
    r_max = 128
    q_raw = _make_clustered_corpus(n_q * q_toks, 512, seed=79, n_clusters=24).reshape(n_q, q_toks, 512)
    q_f16 = np.ascontiguousarray(q_raw.astype(np.float16).astype(np.float32), dtype=np.float32)
    cids = np.empty((n_q, r_max), dtype=np.int32)
    cest = np.empty((n_q, r_max), dtype=np.float32)
    q_l2 = np.empty((n_q,), dtype=np.float32)
    pb = idx._get_pq4d_fastscan_blocks()
    for qi in range(n_q):
        qr, qsq, qc = vp._rotate_query_cpu(q_raw[qi], idx.mu_f32, idx._r1_f32, idx._r2_f32)
        q_l2[qi] = float(np.sqrt(np.sum(qsq)))
        ci, cs = ck.pq4d_c16_maxsim_search_topk_fastscan(
            qr, qc, idx.codebook_f32, pb, offs, idx.scale_bias_f16,
            k=r_max, raw_codes=idx.codes_u32, polish_top_r=r_max, max_threads=2,
        )
        cids[qi] = ci
        cest[qi] = cs

    ref_all = ck.fp16_maxsim_rerank_candidates_fast(q_f16, idx.rerank_fp16, offs, cids, max_threads=2)
    ref_i, ref_s = sorted_topk(cids, ref_all, 10, 160)

    for backend in ("auto", "portable_cpp", "numpy"):
        got_i, got_s, st = ar.adaptive_maxsim_fp16_rerank_fast(
            q_f16, cids, cest, idx.rerank_fp16, offs, doc_sig_u8, doc_sig_scale,
            q_l2_scale=q_l2, k=10, z=math.inf, cpu_backend=backend, max_threads=4, return_stats=True,
        )
        assert st["used_adaptive"] is True
        np.testing.assert_array_equal(got_i, ref_i)
        np.testing.assert_allclose(got_s, ref_s, atol=1e-5)

    # Calibrated z=2.5 achieves early-exit and preserves score parity
    ad_i, ad_s, ad_st = ar.adaptive_maxsim_fp16_rerank_fast(
        q_f16, cids, cest, idx.rerank_fp16, offs, doc_sig_u8, doc_sig_scale,
        q_l2_scale=q_l2, k=10, z=2.5, cpu_backend="auto", max_threads=4, return_stats=True,
    )
    assert ad_st["used_adaptive"] is True
    assert float(np.mean(ad_st["evals"])) < r_max
    # Verify exact MaxSim score for every returned doc
    for qi in range(n_q):
        sc_check = ck.fp16_maxsim_rerank_candidates_fast(
            q_f16[qi : qi + 1], idx.rerank_fp16, offs, ad_i[qi : qi + 1], max_threads=1
        )[0]
        np.testing.assert_allclose(ad_s[qi], sc_check, atol=1e-5)


@pytest.mark.parametrize("mode", ["nocache_pread", "mmap_madvise"])
@pytest.mark.parametrize("batch_size", [1, 2, 4, 8, 16])
def test_adaptive_disk_rerank_store_cross_query_pooled_batches(tmp_path, mode, batch_size):
    """Verify F_NOCACHE pread and cold-mmap MADV_WILLNEED across B=1,2,4,8,16 + non-page-aligned file size."""
    n_docs, dim = 317, 256  # 317 * 512 = 162,304 B (intentionally not a multiple of 4096)
    docs = _make_clustered_corpus(n_docs, dim, seed=55)
    idx = vp.CompressedVPackIndex.build(docs, codec="pq4d_c16", include_rerank_fp16=True, use_metal=False)
    sig_u8, sig_scale = idx.ensure_sigma_u8()
    assert idx.rerank_fp16 is not None

    f16_path = tmp_path / f"rerank_{mode}_{batch_size}.f16"
    written_path, w_n, w_d = ar.AdaptiveDiskRerankStore.write_fp16(f16_path, idx.rerank_fp16, nocache=True)
    assert written_path == f16_path.resolve() and w_n == n_docs and w_d == dim

    q = _make_clustered_corpus(batch_size, dim, seed=101)
    q_f16 = np.ascontiguousarray(q.astype(np.float16).astype(np.float32), dtype=np.float32)
    q_rot, q_sq, q_const = vp._rotate_query_cpu(q, idx.mu_f32, idx._r1_f32, idx._r2_f32)
    q_norm = np.sqrt(q_sq).astype(np.float32)
    r_max = 256
    cids, cest = ck.pq4d_c16_topk_dense_fastscan(
        q_rot, q_const, idx.codebook_f32, idx._get_pq4d_fastscan_blocks(),
        idx.scale_bias_f16, num_vectors=n_docs, k=r_max, raw_codes=idx.codes_u32, max_threads=2,
    )
    ref_i, ref_s = ck.rerank_dense_fp16_candidates_fast(q_f16, idx.rerank_fp16, cids, k=10, max_threads=2)

    with ar.AdaptiveDiskRerankStore(f16_path, dim=dim, mode=mode) as store:
        if mode == "nocache_pread" and platform.system() == "Darwin":
            assert store.is_nocache is True
        # Fixed-R parity
        fi, fs, f_st = store.rerank_fixed(q_f16, cids, k=10, max_threads=4, return_stats=True)
        np.testing.assert_array_equal(fi, ref_i)
        np.testing.assert_allclose(fs, ref_s, atol=1e-5)

        # Adaptive z=inf parity across threads=1 and threads=4
        ai_1, as_1 = store.rerank_adaptive(
            q_f16, cids, cest, sig_u8, sig_scale,
            q_norm=q_norm, q_const=q_const, scale_bias_f16=idx.scale_bias_f16,
            k=10, z=math.inf, max_threads=1,
        )
        ai_4, as_4 = store.rerank_adaptive(
            q_f16, cids, cest, sig_u8, sig_scale,
            q_norm=q_norm, q_const=q_const, scale_bias_f16=idx.scale_bias_f16,
            k=10, z=math.inf, max_threads=4,
        )
        np.testing.assert_array_equal(ai_1, ref_i)
        np.testing.assert_array_equal(ai_4, ref_i)
        np.testing.assert_allclose(as_1, ref_s, atol=1e-5)
        np.testing.assert_allclose(as_4, ref_s, atol=1e-5)

        # Adaptive z=3.25 prunes reads and matches 1-thread vs 4-thread bit-for-bit
        ad1_i, ad1_s, st1 = store.rerank_adaptive(
            q_f16, cids, cest, sig_u8, sig_scale,
            q_norm=q_norm, q_const=q_const, scale_bias_f16=idx.scale_bias_f16,
            k=10, z=3.25, max_threads=1, return_stats=True,
        )
        ad4_i, ad4_s, st4 = store.rerank_adaptive(
            q_f16, cids, cest, sig_u8, sig_scale,
            q_norm=q_norm, q_const=q_const, scale_bias_f16=idx.scale_bias_f16,
            k=10, z=3.25, max_threads=4, return_stats=True,
        )
        np.testing.assert_array_equal(ad1_i, ad4_i)
        np.testing.assert_array_equal(ad1_s.view(np.uint32), ad4_s.view(np.uint32))
        np.testing.assert_array_equal(st1["evals"], st4["evals"])
        assert float(np.mean(st4["evals"])) < r_max
        if mode == "nocache_pread":
            assert int(np.sum(st4["preads"])) <= int(np.sum(st4["evals"]))


def test_disk_store_b4_straggler_cross_query_coalescing_and_nonzero_offset(tmp_path):
    """Exercise heterogeneous B=4 straggler wave pooling, page coalescing, and non-4KB-aligned data_offset."""
    n_docs, dim = 300, 256
    docs = _make_clustered_corpus(n_docs, dim, seed=88)
    vp_path = tmp_path / "inline_rr.vpack"
    vp.write_vpack_v3(vp_path, docs, codec="pq4d_c16", include_rerank_fp16=True, include_sigma_u8=True, use_metal=False)
    with vp.open_vpack_v3(vp_path) as h:
        rr_off = int(h.header["sections"]["rerank_f16"]["offset"])
        assert rr_off > 0  # Non-zero section offset inside .vpack container
        idx = h.index
        assert idx.rerank_fp16 is not None and idx.sigma_u8 is not None

        q = _make_clustered_corpus(4, dim, seed=89)
        q_f16 = np.ascontiguousarray(q.astype(np.float16).astype(np.float32), dtype=np.float32)
        q_rot, q_sq, q_const = vp._rotate_query_cpu(q, idx.mu_f32, idx._r1_f32, idx._r2_f32)
        q_norm = np.sqrt(q_sq).astype(np.float32)
        cids, cest = ck.pq4d_c16_topk_dense_fastscan(
            q_rot, q_const, idx.codebook_f32, idx._get_pq4d_fastscan_blocks(),
            idx.scale_bias_f16, num_vectors=n_docs, k=256, raw_codes=idx.codes_u32, max_threads=2,
        )
        # Artificially widen query 3's estimates so queries 0..2 stop early and query 3 is a deep straggler
        cest_het = cest.copy()
        cest_het[3, :] = cest_het[3, 0] + 0.5
        # Make queries 0 and 1 share exact first 16 candidates to guarantee cross-query 4KB page coalescing
        cids[1, :16] = cids[0, :16]

        # Test functional wrapper with Path + non-zero data_offset AND mmap-backed ndarray
        i_disk, s_disk, st_disk = ar.adaptive_disk_fp16_rerank_fast(
            vp_path, q_f16, cids, cest_het, idx.sigma_u8, idx.sigma_scale,
            q_norm=q_norm, q_const=q_const, scale_bias_f16=idx.scale_bias_f16,
            k=10, z=3.0, data_offset=rr_off, num_vectors=n_docs,
            mode="nocache_pread", sort_offsets=True, max_threads=4, return_stats=True,
        )
        i_unsorted, s_unsorted, st_unsorted = ar.adaptive_disk_fp16_rerank_fast(
            vp_path, q_f16, cids, cest_het, idx.sigma_u8, idx.sigma_scale,
            q_norm=q_norm, q_const=q_const, scale_bias_f16=idx.scale_bias_f16,
            k=10, z=3.0, data_offset=rr_off, num_vectors=n_docs,
            mode="nocache_pread", sort_offsets=False, max_threads=4, return_stats=True,
        )
        i_mm, s_mm, st_mm = ar.adaptive_disk_fp16_rerank_fast(
            idx.rerank_fp16, q_f16, cids, cest_het, idx.sigma_u8, idx.sigma_scale,
            q_norm=q_norm, q_const=q_const, scale_bias_f16=idx.scale_bias_f16,
            k=10, z=3.0, max_threads=4, return_stats=True,
        )
        i_np, s_np, st_np = ar.adaptive_disk_fp16_rerank_fast(
            vp_path, q_f16, cids, cest_het, idx.sigma_u8, idx.sigma_scale,
            q_norm=q_norm, q_const=q_const, scale_bias_f16=idx.scale_bias_f16,
            k=10, z=3.0, data_offset=rr_off, num_vectors=n_docs,
            mode="nocache_pread", cpu_backend="numpy", return_stats=True,
        )

        # Query 3 scanned all 256 while sibling queries stopped early; sorted preads < unsorted preads
        assert st_disk["evals"][3] == 256
        assert int(np.min(st_disk["evals"][:3])) < 256
        assert int(np.sum(st_disk["preads"])) < int(np.sum(st_unsorted["preads"]))
        np.testing.assert_array_equal(i_disk, i_unsorted)
        np.testing.assert_array_equal(i_disk, i_mm)
        np.testing.assert_array_equal(i_disk, i_np)
        np.testing.assert_allclose(s_disk, s_unsorted, atol=1e-6)
        np.testing.assert_allclose(s_disk, s_mm, atol=1e-6)
        np.testing.assert_allclose(s_disk, s_np, atol=1e-5)


def test_deterministic_ties_nan_zero_norm_empty_and_k_gt_r_edge_cases(tmp_path):
    dim = 128
    base_vec = l2_normalize_f32(np.arange(1, dim + 1, dtype=np.float32)[None, :])[0]
    # 20 identical docs (exact score ties) + 4 zero docs
    docs = np.tile(base_vec, (24, 1))
    docs[20:] = 0.0

    p10 = Packed10.encode(docs)
    g9 = Grouped9.encode(docs)
    rr_f16 = np.ascontiguousarray(docs.astype(np.float16), dtype=np.float16)
    f16_path = tmp_path / "ties.f16"
    ar.AdaptiveDiskRerankStore.write_fp16(f16_path, rr_f16, nocache=True)

    # Queries: [0] unit tie query, [1] zero query, [2] NaN query
    q = np.stack([base_vec, np.zeros(dim, dtype=np.float32), np.full(dim, np.nan, dtype=np.float32)], axis=0)
    q_norm = np.array([1.0, 0.0, np.nan], dtype=np.float32)
    # Reverse IDs + include invalid sentinels (-1, 999) + k > R_valid
    cand_ids = np.array(
        [
            [19, 15, -1, 3, 999, 1, 7, 0, 20, 21],
            [10, 2, -1, 5, 22, 0, 1, 3, 4, 6],
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        ],
        dtype=np.int32,
    )
    cand_est = np.ones_like(cand_ids, dtype=np.float32)
    sig_u8 = np.full((24,), 10, dtype=np.uint8)
    sig_u8[20:] = 0

    k_req = 12  # k > R (10)
    expected_q0_ids = np.array([0, 1, 3, 7, 15, 19, 20, 21, -1, -1, -1, -1], dtype=np.int32)
    expected_q1_ids = np.array([0, 1, 2, 3, 4, 5, 6, 10, 22, -1, -1, -1], dtype=np.int32)
    expected_q2_ids = np.full((k_req,), -1, dtype=np.int32)

    for fn, store in ((ar.adaptive_packed10_rerank_fast, p10), (ar.adaptive_grouped9_rerank_fast, g9)):
        for threads in (1, 4):
            oi, os_ = fn(
                q, cand_ids, cand_est, store, sig_u8, 0.01,
                q_norm=q_norm, k=k_req, z=3.25, force_adaptive=True, max_threads=threads,
            )
            np.testing.assert_array_equal(oi[0], expected_q0_ids)
            np.testing.assert_array_equal(oi[1], expected_q1_ids)
            np.testing.assert_array_equal(oi[2], expected_q2_ids)
            assert np.all(os_[oi == -1] == np.float32(-1e30))
            assert np.all(os_[1, :9] == np.float32(0.0))

    for mode in ("nocache_pread", "mmap_madvise"):
        with ar.AdaptiveDiskRerankStore(f16_path, dim=dim, mode=mode) as dstore:
            oi, os_ = dstore.rerank_adaptive(
                q, cand_ids, cand_est, sig_u8, 0.01, q_norm=q_norm, k=k_req, z=3.25, max_threads=4
            )
            np.testing.assert_array_equal(oi[0], expected_q0_ids)
            np.testing.assert_array_equal(oi[1], expected_q1_ids)
            np.testing.assert_array_equal(oi[2], expected_q2_ids)
            assert np.all(os_[oi == -1] == np.float32(-1e30))
            assert np.all(os_[1, :9] == np.float32(0.0))

    # MaxSim tie-breaking + NaN query + empty doc
    offs = np.arange(0, 25, dtype=np.int32)
    q_ms = q[:, None, :]
    mi, ms = ar.adaptive_maxsim_fp16_rerank_fast(
        q_ms, cand_ids, cand_est, rr_f16, offs, sig_u8, 0.01,
        q_l2_scale=q_norm, k=k_req, z=3.25, force_adaptive=True, max_threads=4,
    )
    np.testing.assert_array_equal(mi[0], expected_q0_ids)
    np.testing.assert_array_equal(mi[1], expected_q1_ids)
    np.testing.assert_array_equal(mi[2], expected_q2_ids)
    assert np.all(ms[mi == -1] == np.float32(-1e30))

    # Empty (Q=0, R=0, N=0) edge cases + symlink / closed store validation
    empty_q = np.empty((0, dim), dtype=np.float32)
    empty_c = np.empty((0, 0), dtype=np.int32)
    empty_e = np.empty((0, 0), dtype=np.float32)
    ei, es = ar.adaptive_packed10_rerank_fast(
        empty_q, empty_c, empty_e, p10, sig_u8, 0.01, q_norm=np.empty((0,), dtype=np.float32), k=5, z=3.25, force_adaptive=True
    )
    assert ei.shape == (0, 5) and es.shape == (0, 5)

    empty_f16 = tmp_path / "empty.f16"
    ar.AdaptiveDiskRerankStore.write_fp16(empty_f16, np.empty((0, dim), dtype=np.float16))
    with ar.AdaptiveDiskRerankStore(empty_f16, dim=dim) as estore:
        assert estore.num_vectors == 0
        di, ds = estore.rerank_adaptive(
            q[:1], cand_ids[:1], cand_est[:1], np.empty((0,), dtype=np.uint8), 0.0,
            q_norm=np.array([1.0], dtype=np.float32), k=4, z=3.25,
        )
        np.testing.assert_array_equal(di, [[-1, -1, -1, -1]])
        assert np.all(ds == np.float32(-1e30))
    with pytest.raises(ValueError, match="closed"):
        estore.rerank_fixed(q[:1], cand_ids[:1], k=4)

    sym = tmp_path / "sym.f16"
    sym.symlink_to(f16_path)
    with pytest.raises(ValueError, match="symlink"):
        ar.AdaptiveDiskRerankStore(sym, dim=dim)

    for bad_z in (-0.1, float("nan"), True, "3.25"):
        with pytest.raises(ValueError, match="rescore_width_z"):
            ar.validate_rescore_width_z(bad_z)  # type: ignore[arg-type]


def test_vpack_search_dense_and_maxsim_default_untouched_and_scope_guards(monkeypatch):
    """Verify rescore_width_z=None is 100% untouched, excluded regimes fall back, and eligible regimes route adaptively."""
    calls: list[str] = []
    orig_p10 = vp.adaptive_packed10_rerank_fast
    orig_g9 = vp.adaptive_grouped9_rerank_fast
    orig_ms = vp.adaptive_maxsim_fp16_rerank_fast

    def spy_p10(*args, **kwargs):
        calls.append("packed10")
        return orig_p10(*args, **kwargs)

    def spy_g9(*args, **kwargs):
        calls.append("grouped9")
        return orig_g9(*args, **kwargs)

    def spy_ms(*args, **kwargs):
        calls.append("maxsim")
        return orig_ms(*args, **kwargs)

    monkeypatch.setattr(vp, "adaptive_packed10_rerank_fast", spy_p10)
    monkeypatch.setattr(vp, "adaptive_grouped9_rerank_fast", spy_g9)
    monkeypatch.setattr(vp, "adaptive_maxsim_fp16_rerank_fast", spy_ms)

    docs256 = _make_clustered_corpus(420, 256, seed=11)
    q10 = _make_clustered_corpus(10, 256, seed=12)

    # 1. Packed10: default rescore_width_z=None -> 0 adaptive calls; B=1 or R<=64 or R>384 -> 0 adaptive calls; B>=2 & 64<R<=384 -> adaptive!
    idx_p10 = vp.CompressedVPackIndex.build(docs256, codec="pq4d_c16", rerank_precision="packed10", use_metal=False)
    base_i, base_s = idx_p10.search_dense(q10[:4], k=10, rerank_top_r=128, use_metal=False)
    assert calls == []

    # Excluded: B=1, R=64, R=400
    for q_sub, r_val in ((q10[:1], 128), (q10[:4], 64), (q10[:4], 400)):
        ref = idx_p10.search_dense(q_sub, k=10, rerank_top_r=r_val, use_metal=False)
        got = idx_p10.search_dense(q_sub, k=10, rerank_top_r=r_val, use_metal=False, rescore_width_z=3.25)
        np.testing.assert_array_equal(got[0], ref[0])
        np.testing.assert_array_equal(got[1], ref[1])
    assert calls == []

    # Eligible: B=4, R=128 (unfiltered and filtered with zero leaks)
    ad_i, ad_s = idx_p10.search_dense(q10[:4], k=10, rerank_top_r=128, use_metal=False, rescore_width_z=math.inf)
    assert calls == ["packed10"]
    np.testing.assert_array_equal(ad_i, base_i)
    np.testing.assert_allclose(ad_s, base_s, atol=1e-5)

    allow_mask = np.zeros(len(docs256), dtype=bool)
    allow_mask[::2] = True  # 210 allowed docs > depth=128
    calls.clear()
    fi, fs = idx_p10.search_dense(
        q10[:4], k=10, rerank_top_r=128, allow_mask=allow_mask, use_metal=False, rescore_width_z=3.25
    )
    assert calls == ["packed10"]
    assert bool(np.all(allow_mask[fi[fi >= 0]]))

    # 2. Grouped9: excluded at B=4 (<8), R=64, R=300 (>256); eligible at B>=8 & 64<R<=256 (unfiltered + filtered)
    idx_g9 = vp.CompressedVPackIndex.build(docs256, codec="pq4d_c16", rerank_precision="grouped9", use_metal=False)
    calls.clear()
    for q_sub, r_val in ((q10[:4], 128), (q10[:8], 64), (q10[:8], 300)):
        ref = idx_g9.search_dense(q_sub, k=10, rerank_top_r=r_val, use_metal=False)
        got = idx_g9.search_dense(q_sub, k=10, rerank_top_r=r_val, use_metal=False, rescore_width_z=3.25)
        np.testing.assert_array_equal(got[0], ref[0])
        np.testing.assert_array_equal(got[1], ref[1])
    assert calls == []

    ref_g9_i, ref_g9_s = idx_g9.search_dense(
        q10[:8], k=10, rerank_top_r=128, allow_mask=allow_mask, prefer_masked_scan=True, use_metal=False
    )
    got_g9_i, got_g9_s = idx_g9.search_dense(
        q10[:8], k=10, rerank_top_r=128, allow_mask=allow_mask, prefer_masked_scan=True, use_metal=False, rescore_width_z=math.inf
    )
    assert calls == ["grouped9"]
    np.testing.assert_array_equal(got_g9_i, ref_g9_i)
    np.testing.assert_allclose(got_g9_s, ref_g9_s, atol=1e-5)
    assert bool(np.all(allow_mask[got_g9_i[got_g9_i >= 0]]))

    # 3. Excluded codec gw1b_fwht always falls back to exact fixed-R
    idx_gw = vp.CompressedVPackIndex.build(docs256, codec="gw1b_fwht", use_metal=False)
    calls.clear()
    gw_ref = idx_gw.search_dense(q10[:8], k=10, rerank_top_r=128, use_metal=False)
    gw_got = idx_gw.search_dense(q10[:8], k=10, rerank_top_r=128, use_metal=False, rescore_width_z=3.25)
    assert calls == []
    np.testing.assert_array_equal(gw_got[0], gw_ref[0])
    np.testing.assert_array_equal(gw_got[1], gw_ref[1])

    # 4. MaxSim: D=128 (<512) excluded; D=512 with R<=64 or R>128 excluded; D=512 with 64<R<=128 active for B>=1!
    offs_ms = np.arange(0, 321, 2, dtype=np.int32)  # 160 docs, 2 tokens each
    toks128 = _make_clustered_corpus(320, 128, seed=61)
    idx_ms128 = vp.CompressedVPackIndex.build(toks128, codec="pq4d_c16", doc_offsets=offs_ms, use_metal=False)
    q_ms128 = _make_clustered_corpus(8, 128, seed=62).reshape(2, 4, 128)
    calls.clear()
    ms128_ref = idx_ms128.search_maxsim(q_ms128, k=5, rerank_top_r=96, use_metal=False)
    ms128_got = idx_ms128.search_maxsim(q_ms128, k=5, rerank_top_r=96, use_metal=False, rescore_width_z=2.5)
    assert calls == []
    np.testing.assert_array_equal(ms128_got[0], ms128_ref[0])
    np.testing.assert_array_equal(ms128_got[1], ms128_ref[1])

    toks512 = _make_clustered_corpus(320, 512, seed=63)
    idx_ms512 = vp.CompressedVPackIndex.build(toks512, codec="pq4d_c16", doc_offsets=offs_ms, use_metal=False)
    q_ms512 = _make_clustered_corpus(8, 512, seed=64).reshape(2, 4, 512)
    calls.clear()
    # Excluded R=64 and R=140 (>128)
    for r_bad in (64, 140):
        ref_m = idx_ms512.search_maxsim(q_ms512, k=5, rerank_top_r=r_bad, use_metal=False)
        got_m = idx_ms512.search_maxsim(q_ms512, k=5, rerank_top_r=r_bad, use_metal=False, rescore_width_z=2.5)
        np.testing.assert_array_equal(got_m[0], ref_m[0])
        np.testing.assert_array_equal(got_m[1], ref_m[1])
    assert calls == []

    # Eligible B=1 (2D single query) & B=2 (3D batch) + filtered zero leaks
    ref_m1 = idx_ms512.search_maxsim(q_ms512[0], k=5, rerank_top_r=96, use_metal=False)
    got_m1 = idx_ms512.search_maxsim(q_ms512[0], k=5, rerank_top_r=96, use_metal=False, rescore_width_z=math.inf)
    assert calls == ["maxsim"]
    np.testing.assert_array_equal(got_m1[0], ref_m1[0])
    np.testing.assert_allclose(got_m1[1], ref_m1[1], atol=1e-5)

    allow_docs = np.arange(0, 160, 2, dtype=np.int32)  # 80 allowed docs (<512 sparse branch, eff_r=72)
    calls.clear()
    fm_i, fm_s = idx_ms512.search_maxsim(
        q_ms512, k=5, rerank_top_r=72, allow_ids=allow_docs, use_metal=False, rescore_width_z=2.5
    )
    assert calls == ["maxsim"]
    assert set(fm_i[fm_i >= 0].tolist()).issubset(set(allow_docs.tolist()))


def test_vpack_v3_sigma_u8_roundtrip_backward_compat_and_append_invalidation(tmp_path):
    """Verify .vpack v3 round-trip with and without sigma_u8, zero-copy mmap close, and append invalidation."""
    docs = _make_clustered_corpus(160, 256, seed=201)
    q = _make_clustered_corpus(4, 256, seed=202)

    # 1. Legacy v3 WITHOUT sigma_u8: header and sections remain completely unchanged
    p_legacy = tmp_path / "legacy_p10.vpack"
    vp.write_vpack_v3(p_legacy, docs, codec="pq4d_c16", rerank_precision="packed10", use_metal=False)
    with vp.open_vpack_v3(p_legacy) as h:
        assert "sigma_u8" not in h.header["sections"]
        assert "sigmaScale" not in h.header
        assert h.index.sigma_u8 is None and h.index.sigma_scale == 0.0
        # Lazy computation on demand via search_dense(rescore_width_z=...)
        ids, sc = h.search_dense(q, k=10, rerank_top_r=96, use_metal=False, rescore_width_z=3.25)
        assert h.index.sigma_u8 is not None and h.index.sigma_u8.shape == (160,) and h.index.sigma_scale > 0.0
        assert ids.shape == (4, 10) and np.all(np.isfinite(sc))

    # 2. Dense v3 WITH sigma_u8 persisted
    p_sig = tmp_path / "with_sigma_p10.vpack"
    idx_built = vp.CompressedVPackIndex.build(
        docs, codec="pq4d_c16", rerank_precision="packed10", include_sigma_u8=True, use_metal=False
    )
    assert idx_built.sigma_u8 is not None and idx_built.sigma_u8.shape == (160,)
    expected_sig_u8 = idx_built.sigma_u8.copy()
    expected_sig_scale = idx_built.sigma_scale
    digest = vp.write_vpack_v3(p_sig, idx_built, use_metal=False)
    with vp.open_vpack_v3(p_sig, trusted_sidecar_digest=digest) as h:
        assert "sigma_u8" in h.header["sections"]
        assert h.header["sections"]["sigma_u8"]["nbytes"] == 160
        assert math.isclose(h.header["sigmaScale"], expected_sig_scale, rel_tol=1e-7)
        assert h.index.sigma_u8 is not None
        np.testing.assert_array_equal(h.index.sigma_u8, expected_sig_u8)
        assert math.isclose(h.index.sigma_scale, expected_sig_scale, rel_tol=1e-7)
        assert h.index.total_nbytes - h.index.nbytes == h.index.rerank_packed10.nbytes
        # Verify search works cleanly on mmap-backed sigma_u8
        ai, as_ = h.search_dense(q, k=10, rerank_top_r=96, use_metal=False, rescore_width_z=3.25)
        assert ai.shape == (4, 10) and np.all(np.isfinite(as_))

    # 3. Multi-vector MaxSim v3 WITH 1 B/doc sigma_u8 persisted
    offs = np.arange(0, 161, 4, dtype=np.int32)  # 40 docs
    p_ms = tmp_path / "with_sigma_maxsim.vpack"
    vp.write_vpack_v3(p_ms, docs, codec="pq4d_c16", doc_offsets=offs, include_sigma_u8=True, use_metal=False)
    with vp.open_vpack_v3(p_ms) as h:
        assert h.header["sections"]["sigma_u8"]["nbytes"] == 40
        assert h.index.sigma_u8 is not None and h.index.sigma_u8.shape == (40,) and h.index.sigma_scale > 0.0

    # 4. Append invalidates stale sigma_u8 cleanly; ensure_sigma_u8 recomputes for new size
    idx_built.append(docs[:16], use_metal=False)
    assert idx_built.sigma_u8 is None and idx_built.sigma_scale == 0.0
    su_new, sc_new = idx_built.ensure_sigma_u8()
    assert su_new.shape == (176,) and sc_new > 0.0

    # 5. Corrupted header sigmaScale / sigma_u8 length rejected on open_vpack_v3
    raw = p_sig.read_bytes()
    bad_scale_p = tmp_path / "bad_scale.vpack"
    bad_scale_p.write_bytes(_rewrite_v3_header(raw, lambda h: h.__setitem__("sigmaScale", -1.0)))
    with pytest.raises(ValueError, match="sigmaScale"):
        vp.open_vpack_v3(bad_scale_p)

    bad_len_p = tmp_path / "bad_len.vpack"
    bad_len_p.write_bytes(_rewrite_v3_header(raw, lambda h: h["sections"]["sigma_u8"].__setitem__("nbytes", 159)))
    with pytest.raises(ValueError, match="sigma_u8"):
        vp.open_vpack_v3(bad_len_p)


def test_post_review_regressions_coalescing_stats_sidecar_and_mmap_guard(tmp_path, monkeypatch):
    """Regression suite for post-review fixes: overlapping-page coalescing, empty stats keys,
    VPackV3MmapHandle.open_disk_rerank_store, sidecar search_dense routing, and cold-mmap guard."""
    # 1. Empty rerank_adaptive(..., return_stats=True) returns complete stats schema
    dim_sm = 128
    empty_f16 = tmp_path / "empty_stats.f16"
    ar.AdaptiveDiskRerankStore.write_fp16(empty_f16, np.empty((0, dim_sm), dtype=np.float16))
    with ar.AdaptiveDiskRerankStore(empty_f16, dim=dim_sm) as estore:
        q1 = np.ones((1, dim_sm), dtype=np.float32)
        c1 = np.zeros((1, 4), dtype=np.int32)
        e1 = np.zeros((1, 4), dtype=np.float32)
        di, ds, st = estore.rerank_adaptive(
            q1, c1, e1, np.empty((0,), dtype=np.uint8), 0.0,
            q_norm=np.array([1.0], dtype=np.float32), k=4, z=3.25, return_stats=True,
        )
        assert di.shape == (1, 4) and ds.shape == (1, 4)
        assert {"used_adaptive", "backend", "evals", "r_stop", "preads"}.issubset(st.keys())
        np.testing.assert_array_equal(st["evals"], [0])
        np.testing.assert_array_equal(st["r_stop"], [0])
        np.testing.assert_array_equal(st["preads"], [0])

        # Also Q=0 with non-empty store
        ei, es, est_q0 = estore.rerank_adaptive(
            np.empty((0, dim_sm), dtype=np.float32),
            np.empty((0, 0), dtype=np.int32),
            np.empty((0, 0), dtype=np.float32),
            np.empty((0,), dtype=np.uint8),
            0.0,
            q_norm=np.empty((0,), dtype=np.float32),
            k=4,
            z=3.25,
            return_stats=True,
        )
        assert ei.shape == (0, 4) and es.shape == (0, 4)
        assert {"used_adaptive", "backend", "evals", "r_stop", "preads"}.issubset(est_q0.keys())

    # 2. Non-4KB-aligned data_offset=64 overlapping-page coalescing + no gap bridging
    # dim=1024 -> row_bytes=2048. With data_offset=64:
    # row 0: [64, 2112) -> page 0; row 1: [2112, 4160) -> pages 0..1 (overlaps page 0!)
    # row 6: [12352, 14400) -> pages 3..4 (page 2 gap -> must NOT bridge!)
    dim_lg = 1024
    rows = _make_clustered_corpus(8, dim_lg, seed=311).astype(np.float16)
    prefix = bytes(64)
    unaligned_path = tmp_path / "unaligned_offset64.bin"
    unaligned_path.write_bytes(prefix + np.ascontiguousarray(rows, dtype=np.float16).tobytes())
    q_u = _make_clustered_corpus(1, dim_lg, seed=312).astype(np.float16).astype(np.float32)

    with ar.AdaptiveDiskRerankStore(
        unaligned_path, dim=dim_lg, num_vectors=8, data_offset=64, mode="nocache_pread"
    ) as ustore:
        # Overlapping rows (0, 1) -> must coalesce into 1 pread and match exact dot products
        c_ov = np.array([[1, 0]], dtype=np.int32)
        e_ov = np.array([[1.0, 0.9]], dtype=np.float32)
        sig_u = np.full((8,), 10, dtype=np.uint8)
        oi, os_, st_ov = ustore.rerank_adaptive(
            q_u, c_ov, e_ov, sig_u, 0.05, q_norm=np.array([1.0], dtype=np.float32),
            k=2, z=math.inf, sort_offsets=True, max_threads=1, return_stats=True,
        )
        assert int(st_ov["preads"][0]) == 1
        ref_sc = (rows[[0, 1]].astype(np.float32) @ q_u[0]).astype(np.float32)
        ref_order = np.lexsort((np.array([0, 1], dtype=np.int32), -ref_sc))
        np.testing.assert_array_equal(oi[0], np.array([0, 1], dtype=np.int32)[ref_order])
        np.testing.assert_allclose(os_[0], ref_sc[ref_order], atol=1e-5)

        # Separated rows (0, 6) with unrequested page 2 in between -> 2 preads (no gap bridging)
        c_gap = np.array([[6, 0]], dtype=np.int32)
        gi, gs, st_gap = ustore.rerank_adaptive(
            q_u, c_gap, e_ov, sig_u, 0.05, q_norm=np.array([1.0], dtype=np.float32),
            k=2, z=math.inf, sort_offsets=True, max_threads=1, return_stats=True,
        )
        assert int(st_gap["preads"][0]) == 2
        ref_sc2 = (rows[[0, 6]].astype(np.float32) @ q_u[0]).astype(np.float32)
        ref_ord2 = np.lexsort((np.array([0, 6], dtype=np.int32), -ref_sc2))
        np.testing.assert_array_equal(gi[0], np.array([0, 6], dtype=np.int32)[ref_ord2])
        np.testing.assert_allclose(gs[0], ref_sc2[ref_ord2], atol=1e-5)

    # 3. VPackV3MmapHandle.open_disk_rerank_store (inline + sidecar + error paths)
    docs = _make_clustered_corpus(180, 256, seed=321)
    qs = _make_clustered_corpus(4, 256, seed=322)
    p_inline = tmp_path / "inline_fp16.vpack"
    vp.write_vpack_v3(p_inline, docs, codec="pq4d_c16", include_sigma_u8=True, rerank_sidecar=False, use_metal=False)
    with vp.open_vpack_v3(p_inline) as h_in:
        ref_i, ref_s = h_in.search_dense(qs, k=10, rerank_top_r=96, use_metal=False)
        q_rot, q_sq, q_const = vp._rotate_query_cpu(qs, h_in.index.mu_f32, h_in.index._r1_f32, h_in.index._r2_f32)
        cids, cest = vp.pq4d_c16_topk_dense_fastscan(
            q_rot, q_const, h_in.index.codebook_f32, h_in.index._get_pq4d_fastscan_blocks(),
            h_in.index.scale_bias_f16, num_vectors=len(docs), k=96, raw_codes=h_in.index.codes_u32,
        )
        q_f16 = np.ascontiguousarray(qs.astype(np.float16).astype(np.float32), dtype=np.float32)
        for mode in ("nocache_pread", "mmap_madvise"):
            with h_in.open_disk_rerank_store(mode=mode) as dstore:
                di, ds = dstore.rerank_adaptive(
                    q_f16, cids, cest, h_in.index.sigma_u8, h_in.index.sigma_scale,
                    q_norm=np.ascontiguousarray(np.sqrt(q_sq), dtype=np.float32),
                    q_const=q_const, scale_bias_f16=h_in.index.scale_bias_f16, k=10, z=math.inf,
                )
                np.testing.assert_array_equal(di, ref_i)
                np.testing.assert_allclose(ds, ref_s, atol=1e-5)
    with pytest.raises(ValueError, match="closed"):
        h_in.open_disk_rerank_store()

    # Packed-only container cannot open FP16 disk rerank store
    p_packed = tmp_path / "packed_only.vpack"
    vp.write_vpack_v3(p_packed, docs, codec="pq4d_c16", rerank_precision="packed10", use_metal=False)
    with vp.open_vpack_v3(p_packed) as h_pk:
        with pytest.raises(ValueError, match="no FP16 rerank"):
            h_pk.open_disk_rerank_store()

    # 4. External .rerank.f16 sidecar: open_disk_rerank_store + search_dense adaptive routing + large mmap guard
    p_sc = tmp_path / "sidecar_fp16.vpack"
    vp.write_vpack_v3(p_sc, docs, codec="pq4d_c16", include_sigma_u8=True, rerank_sidecar=True, use_metal=False)
    calls: list[bool] = []
    orig_ad_fp16 = vp.adaptive_dense_fp16_rerank_fast

    def spy_ad_fp16(*args, **kwargs):
        calls.append(bool(kwargs.get("use_madvise", False)))
        return orig_ad_fp16(*args, **kwargs)

    monkeypatch.setattr(vp, "adaptive_dense_fp16_rerank_fast", spy_ad_fp16)

    with vp.open_vpack_v3(p_sc) as h_sc:
        with h_sc.open_disk_rerank_store(mode="nocache_pread") as sc_store:
            assert sc_store.data_offset == 0 and sc_store.num_vectors == len(docs)
        ref_sc_i, ref_sc_s = h_sc.search_dense(qs, k=10, rerank_top_r=96, use_metal=False)
        assert calls == []
        ad_sc_i, ad_sc_s = h_sc.search_dense(qs, k=10, rerank_top_r=96, use_metal=False, rescore_width_z=math.inf)
        assert calls == [True]
        np.testing.assert_array_equal(ad_sc_i, ref_sc_i)
        np.testing.assert_allclose(ad_sc_s, ref_sc_s, atol=1e-5)

        # Simulate unpersisted sigma_u8 + large cold-mmap sidecar >= threshold
        h_sc.index.sigma_u8 = None
        h_sc.index.sigma_scale = 0.0
        monkeypatch.setattr(vp, "CHIMERA_UMA_RERANK_CPU_THRESHOLD_BYTES", 1024)
        with pytest.raises(ValueError, match="cold-mmap"):
            h_sc.index.ensure_sigma_u8()
        su, sc_val = h_sc.index.ensure_sigma_u8(allow_large_mmap_scan=True)
        assert su.shape == (len(docs),) and sc_val > 0.0

