"""Pure-CPU tests for `fs-uwa1` Part A: Zero-Byte Radial Error Compensation (`delta_rad`) in `IVFPQ4DIndex`."""

from __future__ import annotations

import ctypes
import json
import math
from pathlib import Path

import numpy as np
import pytest

from fast_search.backends.ivf_native import (
    get_ivf_native_lib,
    ivf_soar_score_slot_exact_f32_fast,
)
from fast_search.ivf import (
    IVFPQ4DIndex,
    _DELTA_RAD_CLIP,
    _ZERO_NORM_SENTINEL_RADIAL_F16,
    _compute_list_delta_rad_f16,
)
from fast_search.vpack import fwht128x2, l2_normalize_f32


def _make_narrow_cone(
    n_docs: int,
    dim: int,
    n_queries: int,
    n_topics: int,
    *,
    seed: int = 101,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    axis = l2_normalize_f32(rng.standard_normal((1, dim)).astype(np.float32))[0]
    t_noise = l2_normalize_f32(rng.standard_normal((n_topics, dim)).astype(np.float32))
    topics = l2_normalize_f32(0.84 * axis[None, :] + 0.54 * t_noise)
    assign = rng.integers(0, n_topics, size=n_docs)
    d_noise = l2_normalize_f32(rng.standard_normal((n_docs, dim)).astype(np.float32))
    docs = l2_normalize_f32(0.88 * topics[assign] + 0.47 * d_noise)
    q_assign = rng.integers(0, n_topics, size=n_queries)
    q_noise = l2_normalize_f32(rng.standard_normal((n_queries, dim)).astype(np.float32))
    queries = l2_normalize_f32(0.88 * topics[q_assign] + 0.47 * q_noise)
    return (
        np.ascontiguousarray(docs, dtype=np.float32),
        np.ascontiguousarray(queries, dtype=np.float32),
    )


def _recall_at_k(pred: np.ndarray, gt: np.ndarray, k: int = 10) -> float:
    hits = 0
    for qi in range(int(pred.shape[0])):
        hits += len(set(pred[qi, :k].tolist()) & set(gt[qi, :k].tolist()))
    return float(hits) / float(max(1, int(pred.shape[0]) * k))


def test_delta_rad_zero_extra_bytes_and_narrow_cone_lift() -> None:
    """Verify `radial_comp=True` adds 0 B index bloat and lifts narrow-cone S1 & rk=32 recall."""
    docs, queries = _make_narrow_cone(3200, 256, 64, 32, seed=101)
    docs[[3, 77, 512, 1999]] = 0.0

    idx_base = IVFPQ4DIndex.build(
        docs,
        nlist=32,
        residual_mu_c=True,
        radial_comp=False,
        soar_lambda=1.0,
        soar_spill_frac=1.0,
        kmeans_iters=8,
        pq_iters=8,
        max_threads=2,
    )
    idx_cand = IVFPQ4DIndex.build(
        docs,
        nlist=32,
        residual_mu_c=True,
        radial_comp=True,
        soar_lambda=1.0,
        soar_spill_frac=1.0,
        kmeans_iters=8,
        pq_iters=8,
        max_threads=2,
    )

    assert not idx_base.radial_comp
    assert idx_cand.radial_comp
    assert idx_cand.nbytes == idx_base.nbytes
    assert idx_cand.total_nbytes == idx_base.total_nbytes
    assert idx_cand.slot_scale_bias_f16.shape == idx_base.slot_scale_bias_f16.shape

    # Default when residual_mu_c=True is radial_comp=True
    idx_default = IVFPQ4DIndex.build(docs[:256], nlist=8, residual_mu_c=True, kmeans_iters=4, pq_iters=4)
    assert idx_default.radial_comp
    with pytest.raises(ValueError, match="residual_mu_c"):
        IVFPQ4DIndex.build(docs[:256], nlist=8, residual_mu_c=False, radial_comp=True)

    # Exact FP32 ground truth
    exact = queries @ docs.T
    gt = np.argsort(-exact, axis=1)[:, :10]

    _, id_b_s1 = idx_base.search(queries, top_k=10, nprobe=16, rerank_k=0, max_threads=2)
    _, id_c_s1 = idx_cand.search(queries, top_k=10, nprobe=16, rerank_k=0, max_threads=2)
    _, id_b_r32 = idx_base.search(queries, top_k=10, nprobe=16, rerank_k=32, max_threads=2)
    _, id_c_r32 = idx_cand.search(queries, top_k=10, nprobe=16, rerank_k=32, max_threads=2)

    r_b_s1 = _recall_at_k(id_b_s1, gt, 10)
    r_c_s1 = _recall_at_k(id_c_s1, gt, 10)
    r_b_r32 = _recall_at_k(id_b_r32, gt, 10)
    r_c_r32 = _recall_at_k(id_c_r32, gt, 10)

    assert (r_c_s1 - r_b_s1) >= 0.08, f"Expected S1 lift >= +8 pp, got {r_b_s1:.4f} -> {r_c_s1:.4f}"
    assert (r_c_r32 - r_b_r32) >= 0.04, f"Expected rk=32 lift >= +4 pp, got {r_b_r32:.4f} -> {r_c_r32:.4f}"


def test_delta_rad_lut_matches_dense_reference() -> None:
    """Verify fast build-time LUT `delta_rad` matches explicit dense `d_rot @ c_unit_rot` within 1e-3."""
    docs, _ = _make_narrow_cone(1200, 256, 8, 16, seed=202)
    idx = IVFPQ4DIndex.build(
        docs, nlist=16, residual_mu_c=True, radial_comp=True, kmeans_iters=6, pq_iters=6, max_threads=2
    )
    assert idx.mu_c_norms_f32 is not None
    c_rot = fwht128x2(idx.centroids_f32, idx._r1_f32, idx._r2_f32)
    n_bytes = idx.dim // 8
    max_diff = 0.0
    for cid in range(idx.nlist):
        sz = int(idx.list_sizes[cid])
        if sz <= 0:
            continue
        s0 = int(idx.list_block_offsets[cid]) * 32
        s1 = s0 + sz
        slots = np.arange(s0, s1, dtype=np.int32)
        vidx = idx.slot_vec_idx[s0:s1]
        codes_u8 = idx.packed_blocks[slots >> 5, :, slots & 31]
        nibs = np.empty((sz, 2 * n_bytes), dtype=np.uint8)
        nibs[:, 0::2] = codes_u8 & np.uint8(0x0F)
        nibs[:, 1::2] = codes_u8 >> np.uint8(4)
        d_rot = idx.codebook_f32[nibs].reshape(sz, idx.dim)
        dot_dc = (d_rot @ c_rot[cid]).astype(np.float32)
        rad_true = (docs[vidx] @ idx.centroids_f32[cid]) - idx.mu_c_norms_f32[cid]
        rad_hat = idx.slot_scale_bias_f16[s0:s1, 0].astype(np.float32) * dot_dc
        ref_f16 = np.clip(rad_true - rad_hat, -_DELTA_RAD_CLIP, _DELTA_RAD_CLIP).astype(np.float16)
        stored = idx.slot_scale_bias_f16[s0:s1, 1]
        max_diff = max(max_diff, float(np.max(np.abs(stored.astype(np.float32) - ref_f16.astype(np.float32)))))
    assert max_diff <= 1e-3, f"LUT vs dense delta_rad max_diff={max_diff}"


def test_delta_rad_neon_scalar_numpy_batch_and_thread_parity() -> None:
    """Verify NEON, portable scalar, NumPy, thread (1 vs 8), and batch (1,2,4,8,16) parity."""
    docs, queries = _make_narrow_cone(2000, 256, 16, 24, seed=303)
    zero_ids = [7, 113, 500, 1500, 1999]
    docs[zero_ids] = 0.0

    idx = IVFPQ4DIndex.build(
        docs,
        nlist=24,
        residual_mu_c=True,
        radial_comp=True,
        soar_lambda=1.0,
        soar_spill_frac=1.0,
        kmeans_iters=8,
        pq_iters=8,
        max_threads=2,
    )

    for rk in (0, 16, 32, 64):
        sc_t1, id_t1 = idx.search(queries, top_k=10, nprobe=24, rerank_k=rk, max_threads=1, cpu_backend="auto")
        sc_t8, id_t8 = idx.search(queries, top_k=10, nprobe=24, rerank_k=rk, max_threads=8, cpu_backend="auto")
        sc_sc, id_sc = idx.search(
            queries, top_k=10, nprobe=24, rerank_k=rk, max_threads=2, cpu_backend="portable_cpp"
        )
        assert np.array_equal(id_t1, id_t8), f"Thread ID mismatch rk={rk}"
        assert np.array_equal(id_t1, id_sc), f"NEON vs scalar ID mismatch rk={rk}"
        np.testing.assert_allclose(sc_t1, sc_t8, atol=1e-6)
        np.testing.assert_allclose(sc_t1, sc_sc, atol=1e-6)

        for bs in (1, 2, 4, 8, 16):
            sc_b, id_b = idx.search(queries[:bs], top_k=10, nprobe=24, rerank_k=rk, max_threads=4)
            assert np.array_equal(id_b, id_t8[:bs]), f"Batch mismatch B={bs}, rk={rk}"
            np.testing.assert_allclose(sc_b, sc_t8[:bs], atol=1e-6)
            for qi in range(bs):
                row = id_b[qi][id_b[qi] >= 0].tolist()
                assert len(row) == 10 and len(set(row)) == 10

    # Pure-NumPy parity against native C++
    _, id_np0 = idx.search(queries[:8], top_k=10, nprobe=24, rerank_k=0, cpu_backend="numpy")
    _, id_auto0 = idx.search(queries[:8], top_k=10, nprobe=24, rerank_k=0, cpu_backend="auto")
    assert _recall_at_k(id_np0, id_auto0, 10) >= 0.96
    _, id_np64 = idx.search(queries[:8], top_k=10, nprobe=24, rerank_k=64, cpu_backend="numpy")
    _, id_auto64 = idx.search(queries[:8], top_k=10, nprobe=24, rerank_k=64, cpu_backend="auto")
    assert _recall_at_k(id_np64, id_auto64, 10) >= 0.98


def test_delta_rad_sentinels_negative_qdc_nan_321_ties_and_filters() -> None:
    """Verify zero-norm +4.0 sentinel, negative q@c_hat, NaN/Inf, 321-way ties, and bitset filters."""
    docs, queries = _make_narrow_cone(1800, 128, 8, 16, seed=404)
    zero_ids = [2, 55, 333, 1799]
    docs[zero_ids] = 0.0

    idx = IVFPQ4DIndex.build(
        docs,
        nlist=16,
        residual_mu_c=True,
        radial_comp=True,
        soar_lambda=1.0,
        soar_spill_frac=0.5,
        kmeans_iters=6,
        pq_iters=6,
        max_threads=2,
    )
    assert idx.mu_c_norms_f32 is not None and idx.block_to_list is not None

    # 1. Exact zero-norm sentinel check (+4.0 in sb[:,1], exact 0.0 score for finite query, NaN for NaN/Inf)
    q0 = queries[0]
    q0_rot = fwht128x2(q0[None, :], idx._r1_f32, idx._r2_f32)[0]
    for zid in zero_ids:
        slot = int(idx.vec_to_slot[zid])
        assert float(idx.slot_scale_bias_f16[slot, 0]) == 0.0
        assert float(idx.slot_scale_bias_f16[slot, 1]) == float(_ZERO_NORM_SENTINEL_RADIAL_F16)
        cid = int(idx.block_to_list[slot >> 5])
        qdc = float(q0 @ idx.centroids_f32[cid])
        lb = qdc * float(idx.mu_c_norms_f32[cid])
        for be in ("auto", "portable_cpp"):
            sc_z = ivf_soar_score_slot_exact_f32_fast(
                q0_rot, lb, idx.codebook_f32, idx.packed_blocks, idx.slot_scale_bias_f16, slot,
                q_dot_c=qdc, radial_comp=True, cpu_backend=be,
            )
            assert sc_z == 0.0
            sc_neg = ivf_soar_score_slot_exact_f32_fast(
                -q0_rot, -lb, idx.codebook_f32, idx.packed_blocks, idx.slot_scale_bias_f16, slot,
                q_dot_c=-qdc, radial_comp=True, cpu_backend=be,
            )
            assert sc_neg == 0.0
            sc_inf = ivf_soar_score_slot_exact_f32_fast(
                q0_rot, math.inf, idx.codebook_f32, idx.packed_blocks, idx.slot_scale_bias_f16, slot,
                q_dot_c=qdc, radial_comp=True, cpu_backend=be,
            )
            assert sc_inf is not None and math.isnan(sc_inf)

    # 2. Anti-correlated negative q_dot_c query: valid docs must not leak pad slots & match NEON vs scalar vs NumPy
    q_neg = -queries[:4].copy()
    sc_a, id_a = idx.search(q_neg, top_k=10, nprobe=16, rerank_k=0, cpu_backend="auto", max_threads=2)
    sc_p, id_p = idx.search(q_neg, top_k=10, nprobe=16, rerank_k=0, cpu_backend="portable_cpp", max_threads=2)
    assert np.array_equal(id_a, id_p)
    np.testing.assert_allclose(sc_a, sc_p, atol=1e-6)
    assert np.all(id_a >= 0) and np.all(np.isfinite(sc_a))

    # 3. Direct pq4d_finalize_delta_rad check on non-finite and sentinel lanes
    _, lib = get_ivf_native_lib(cpu_backend="auto")
    assert lib is not None
    sums16 = np.arange(16, dtype=np.uint16) * np.uint16(3)
    sb_test = np.zeros((16, 2), dtype=np.float16)
    sb_test[:, 0] = np.float16(0.25)
    sb_test[:, 1] = np.float16(0.125)
    sb_test[3, 0] = np.float16(0.0)
    sb_test[3, 1] = _ZERO_NORM_SENTINEL_RADIAL_F16
    sb_test[11, 0] = np.float16(0.0)
    sb_test[11, 1] = _ZERO_NORM_SENTINEL_RADIAL_F16
    out_f32 = np.empty((16,), dtype=np.float32)
    lib.ivf_pq4d_finalize_delta_rad_f32(
        sums16.ctypes.data, 16, ctypes.c_float(0.1), ctypes.c_float(-0.5),
        ctypes.c_float(0.6), ctypes.c_float(-0.8),
        sb_test.view(np.uint16).ctypes.data, 0, out_f32.ctypes.data,
    )
    assert out_f32[3] == 0.0 and out_f32[11] == 0.0
    expected_0 = (0.6 + 0.125 * (-0.8)) + (-0.5) * 0.25
    assert abs(float(out_f32[0]) - expected_0) < 1e-5

    # 4. NaN / Inf queries return (-1e30, -1) cleanly
    q_bad = queries[:3].copy()
    q_bad[1, 3] = np.nan
    q_bad[2, 7] = np.inf
    for be in ("auto", "portable_cpp", "numpy"):
        sc_b, id_b = idx.search(q_bad, top_k=10, nprobe=8, rerank_k=0, cpu_backend=be)
        assert np.all(id_b[0] >= 0)
        assert np.all(id_b[1] == -1) and np.all(sc_b[1] == np.float32(-1e30))
        assert np.all(id_b[2] == -1) and np.all(sc_b[2] == np.float32(-1e30))

    # 5. Filtered bitsets (zero leaks, NEON == portable_cpp)
    rng = np.random.default_rng(405)
    allow_ids = np.sort(rng.choice(len(docs), size=500, replace=False)).astype(np.int64)
    allow_set = set(allow_ids.tolist())
    for rr_k in (0, 32):
        _, fa = idx.search(queries[:4], top_k=10, nprobe=8, rerank_k=rr_k, allow_ids=allow_ids, cpu_backend="auto")
        _, fp = idx.search(
            queries[:4], top_k=10, nprobe=8, rerank_k=rr_k, allow_ids=allow_ids, cpu_backend="portable_cpp"
        )
        assert np.array_equal(fa, fp)
        for row in fa.tolist():
            assert all(d in allow_set for d in row) and len(set(row)) == 10

    # 6. Adversarial 321-way ties with reversed 64-bit custom doc IDs
    rng_t = np.random.default_rng(777)
    v_tie = l2_normalize_f32(rng_t.standard_normal((1200, 128)).astype(np.float32))
    base_v = np.zeros((128,), dtype=np.float32)
    base_v[0] = 1.0
    tie_pos = np.arange(0, 321 * 3, 3, dtype=np.int32)
    v_tie[tie_pos] = base_v
    big64 = np.int64(1 << 35)
    custom_ids = big64 + np.arange(5000, 6200, dtype=np.int64)
    custom_ids[tie_pos] = big64 + np.arange(900 + 320, 900 - 1, -1, dtype=np.int64)
    idx_t = IVFPQ4DIndex.build(
        v_tie, nlist=12, doc_ids=custom_ids, residual_mu_c=True, radial_comp=True,
        soar_lambda=1.0, soar_spill_frac=1.0, kmeans_iters=6, pq_iters=6, max_threads=2,
    )
    expected = sorted(custom_ids[tie_pos].tolist())[:10]
    for be in ("auto", "portable_cpp", "numpy"):
        _, id_t = idx_t.search(base_v, top_k=10, nprobe=12, rerank_k=0, cpu_backend=be, max_threads=2)
        assert id_t.tolist() == expected


def test_rebalance_lire_radial_comp_preserves_sentinels_and_recomputes_delta_rad(tmp_path: Path) -> None:
    """CRITICAL `ivf.py:1911-1915` fix: `rebalance_lire` checks `>= 4.0`, re-emits `+4.0`, and recomputes `delta_rad`."""
    rng = np.random.default_rng(909)
    dim = 128
    axis = l2_normalize_f32(rng.standard_normal((1, dim)).astype(np.float32))[0]
    topics = l2_normalize_f32(0.75 * axis[None, :] + 0.35 * rng.standard_normal((24, dim)).astype(np.float32))

    def _samp(t_sl: np.ndarray, n: int) -> np.ndarray:
        pick = rng.integers(0, t_sl.shape[0], size=n)
        return l2_normalize_f32(t_sl[pick] + 0.16 * rng.standard_normal((n, dim)).astype(np.float32))

    base = _samp(topics[:6], 350)
    drifted = _samp(topics[6:], 1200)
    zero_base = [4, 51, 210]
    zero_drift = [10, 400, 999]
    base[zero_base] = 0.0
    drifted[zero_drift] = 0.0
    all_zeros = zero_base + [350 + z for z in zero_drift]

    idx = IVFPQ4DIndex.build(
        base, nlist=12, residual_mu_c=True, radial_comp=True, list_slack_blocks=1, kmeans_iters=6, pq_iters=6
    )
    assert idx.radial_comp
    idx.append(drifted)

    # Confirm positive delta_rad values exist before rebalance (would have been falsely zeroed by `> 0.0`!)
    valid_slots = idx.slot_vec_idx >= 0
    sb_before = idx.slot_scale_bias_f16[valid_slots, 1].astype(np.float32)
    pos_non_sentinel_before = int(np.sum((sb_before > 0.0) & (sb_before < 4.0)))
    assert pos_non_sentinel_before > 100

    stats = idx.rebalance_lire(split_ratio=1.6, merge_ratio=0.25, k_neighbors=8, refresh_centroids=True)
    assert stats["splits_done"] > 0
    assert idx.radial_comp

    # 1. Exact zero-norm slots preserved with +4.0 (NOT 1.0!) and non-zero slots NOT misclassified!
    zero_set = set(all_zeros)
    n_pos_after = 0
    n_sent_after = 0
    assert idx.mu_c_norms_f32 is not None and idx.block_to_list is not None
    for cid in range(idx.nlist):
        sz = int(idx.list_sizes[cid])
        if sz <= 0:
            continue
        s0 = int(idx.list_block_offsets[cid]) * 32
        s1 = s0 + sz
        v_sl = idx.slot_vec_idx[s0:s1]
        sb_sl = idx.slot_scale_bias_f16[s0:s1]
        for loc_i, vi in enumerate(v_sl.tolist()):
            b_val = float(sb_sl[loc_i, 1])
            s_val = float(sb_sl[loc_i, 0])
            if vi in zero_set:
                assert s_val == 0.0 and b_val == 4.0, f"Zero-norm doc {vi} corrupted: (s={s_val}, b={b_val})"
                n_sent_after += 1
            else:
                assert abs(b_val) <= _DELTA_RAD_CLIP, f"Valid doc {vi} has out-of-range delta_rad={b_val}"
                if b_val > 0.0:
                    n_pos_after += 1

    assert n_sent_after == len(all_zeros)
    assert n_pos_after > 100, f"Expected > 100 positive delta_rad slots preserved, got {n_pos_after}"

    # 2. Verify recomputed delta_rad matches fresh LUT formula on rebalanced lists
    c_rot = fwht128x2(idx.centroids_f32, idx._r1_f32, idx._r2_f32)
    n_bytes = dim // 8
    for cid in range(idx.nlist):
        sz = int(idx.list_sizes[cid])
        if sz <= 0:
            continue
        b0 = int(idx.list_block_offsets[cid])
        s0 = b0 * 32
        v_sl = idx.slot_vec_idx[s0 : s0 + sz]
        non_z = np.array([vi not in zero_set for vi in v_sl.tolist()], dtype=np.bool_)
        if not bool(np.any(non_z)):
            continue
        raw_u8 = np.transpose(idx.packed_blocks[b0 : b0 + (sz + 31) // 32], (0, 2, 1)).reshape(-1, n_bytes)[:sz]
        codes_u32 = np.ascontiguousarray(raw_u8, dtype=np.uint8).view(np.uint32).reshape(sz, dim // 32)
        x_c = idx.rerank_fp16[v_sl].astype(np.float32)  # type: ignore[index]
        recomp = _compute_list_delta_rad_f16(
            x_c, codes_u32, idx.slot_scale_bias_f16[s0 : s0 + sz, 0],
            idx.centroids_f32[cid], c_rot[cid], float(idx.mu_c_norms_f32[cid]), idx.codebook_f32,
        )
        np.testing.assert_allclose(
            idx.slot_scale_bias_f16[s0 : s0 + sz, 1][non_z].astype(np.float32),
            recomp[non_z].astype(np.float32),
            atol=1e-3,
        )

    # 3. Versioned save_mmap / load_mmap preserves radialComp=True AND legacy manifest without radialComp loads False!
    rad_dir = tmp_path / "radial_mmap"
    idx.save_mmap(rad_dir)
    man = json.loads((rad_dir / "manifest.json").read_text(encoding="utf-8"))
    assert man.get("residualMuC") is True and man.get("radialComp") is True
    q_test = _samp(topics[6:], 8)
    ref_sc, ref_id = idx.search(q_test, top_k=10, nprobe=8, rerank_k=0)
    with IVFPQ4DIndex.load_mmap(rad_dir) as loaded:
        assert loaded.radial_comp is True
        ld_sc, ld_id = loaded.search(q_test, top_k=10, nprobe=8, rerank_k=0)
        assert np.array_equal(ref_id, ld_id)
        assert np.array_equal(ref_sc, ld_sc)

    # Legacy residual_mu_c=True without radialComp flag in manifest
    idx_leg = IVFPQ4DIndex.build(base, nlist=8, residual_mu_c=True, radial_comp=False, kmeans_iters=4, pq_iters=4)
    leg_dir = tmp_path / "legacy_muc_mmap"
    idx_leg.save_mmap(leg_dir)
    leg_man = json.loads((leg_dir / "manifest.json").read_text(encoding="utf-8"))
    assert leg_man.get("residualMuC") is True and "radialComp" not in leg_man
    ref_l_sc, ref_l_id = idx_leg.search(q_test, top_k=10, nprobe=8, rerank_k=0)
    with IVFPQ4DIndex.load_mmap(leg_dir) as loaded_leg:
        assert loaded_leg.residual_mu_c is True and loaded_leg.radial_comp is False
        ll_sc, ll_id = loaded_leg.search(q_test, top_k=10, nprobe=8, rerank_k=0)
        assert np.array_equal(ref_l_id, ll_id)
        assert np.array_equal(ref_l_sc, ll_sc)


def test_delta_rad_negative_q_dot_c_pad_bias_and_inf_finalize() -> None:
    """P2-1: Padding sentinel (`bd < -4.0`) stays `-1e30` under negative `q_dot_c` even without `list_sizes`,
    and `+inf` `list_bias` aligns `ivf_pq4d_finalize_delta_rad_f32` with `ivf_soar_score_slot_exact_f32_delta_rad`."""
    from fast_search.backends.ivf_native import ivf_soar_batch_topk_fast
    from fast_search.ivf import _PAD_BIAS_F16

    rng = np.random.default_rng(711)
    dim = 128
    # Single list with 5 real vectors + 27 padding slots in 1 block (32 slots total)
    docs = l2_normalize_f32(rng.standard_normal((5, dim)).astype(np.float32))
    idx = IVFPQ4DIndex.build(
        docs,
        nlist=1,
        residual_mu_c=True,
        radial_comp=True,
        kmeans_iters=4,
        pq_iters=4,
        max_threads=1,
    )
    assert idx.mu_c_norms_f32 is not None
    assert int(idx.slot_scale_bias_f16.shape[0]) == 32
    assert float(idx.slot_scale_bias_f16[10, 1]) == float(_PAD_BIAS_F16)

    # Anti-correlated query with negative q_dot_c; pass list_sizes=None and slot_doc_ids=None
    q_neg = (-idx.centroids_f32[0])[None, :]
    q_rot = np.ascontiguousarray(fwht128x2(q_neg, idx._r1_f32, idx._r2_f32), dtype=np.float32)
    q_const = np.zeros((1,), dtype=np.float32)
    q_dot_c = np.ascontiguousarray((q_neg @ idx.centroids_f32.T), dtype=np.float32)
    assert float(q_dot_c[0, 0]) < -0.5

    for be in ("auto", "portable_cpp"):
        res = ivf_soar_batch_topk_fast(
            q_rot,
            q_const,
            idx.codebook_f32,
            idx.packed_blocks,
            idx.slot_scale_bias_f16,
            np.array([[0]], dtype=np.int32),
            idx.list_block_offsets,
            q_dot_c_f32=q_dot_c,
            mu_c_norms_f32=idx.mu_c_norms_f32,
            list_sizes=None,
            radial_comp=True,
            block_to_list=idx.block_to_list,
            slot_vec_idx=None,
            slot_doc_ids=None,
            top_k=5,
            polish_extra=16,
            cpu_backend=be,
            max_threads=1,
        )
        assert res is not None
        slots_out, scores_out = res
        # ALL 5 selected slots must be real slots 0..4, NEVER padding slots 5..31!
        assert set(slots_out[0].tolist()) == {0, 1, 2, 3, 4}, f"Padding slot leaked ({be}): {slots_out[0].tolist()}"
        assert np.all(scores_out[0] > -1e20)

    # +inf list_bias alignment in ivf_pq4d_finalize_delta_rad_f32 (AssumeFinite=false)
    for be in ("auto", "portable_cpp"):
        _, lib = get_ivf_native_lib(cpu_backend=be)
        assert lib is not None
        sums16 = np.arange(16, dtype=np.uint16) * np.uint16(2)
        sb = np.zeros((16, 2), dtype=np.float16)
        sb[:, 0] = np.float16(0.25)
        sb[:, 1] = np.float16(0.125)
        sb[3, 1] = _ZERO_NORM_SENTINEL_RADIAL_F16
        sb[12, 1] = _PAD_BIAS_F16
        out_f32 = np.empty((16,), dtype=np.float32)
        ret_mx = lib.ivf_pq4d_finalize_delta_rad_f32(
            sums16.ctypes.data,
            16,
            ctypes.c_float(0.1),
            ctypes.c_float(-0.5),
            ctypes.c_float(math.inf),
            ctypes.c_float(-0.8),
            sb.view(np.uint16).ctypes.data,
            0,
            out_f32.ctypes.data,
        )
        assert math.isnan(float(ret_mx))
        assert np.all(np.isnan(out_f32)), f"Expected all-NaN lanes on +inf list_bias ({be}), got {out_f32}"

        # Finite list_bias + negative q_dot_c: pad lane 12 MUST be -1e30f (not +52400f!)
        ret_fin = lib.ivf_pq4d_finalize_delta_rad_f32(
            sums16.ctypes.data,
            16,
            ctypes.c_float(0.1),
            ctypes.c_float(-0.5),
            ctypes.c_float(0.2),
            ctypes.c_float(-0.8),
            sb.view(np.uint16).ctypes.data,
            0,
            out_f32.ctypes.data,
        )
        assert math.isfinite(float(ret_fin))
        assert out_f32[3] == 0.0
        assert out_f32[12] == np.float32(-1e30)
