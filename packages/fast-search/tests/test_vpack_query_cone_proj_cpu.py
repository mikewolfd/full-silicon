"""Pure-CPU unit tests for zero-byte query-time orthogonal cone projection (`fs-1e93`).

Covers:
  1. Exact algebraic identity & `1/a^2` cancellation safety at `a = 0.15`..`2.0`.
  2. All dense codecs (`OsqIndex`: `osq_2b` exact & FastScan, `osq_4b`;
     `CompressedVPackIndex`: `gw1b_fwht` 4bQ & 1bQ, `e8_2b`, `l5_r4`, `pq4d_c16`, `e8q_c4`).
  3. Edge-case contracts: `zero_m` zero docs (`0.0`), zero queries (bit-exact bypass),
     `NaN`/`Inf` queries in mixed batches (`NaN` on allowed, `-1e30` untouched on disallowed),
     `allow_ids`/`allow_mask`/`allow_bitset` (`-1e30` never scaled, zero leaks),
     `||mu||^2 <= 1e-4` & `|a_raw - 1.0| <= 0.05` deadband bit-exact bypass,
     1D vs 2D, `Q=0`, `N=0`, `use_rerank=True/False`, `rescore_width_z` (`Packed10`/`Grouped9`),
     invalid `query_cone_proj` raising `ValueError`, `.vpack v3` mmap round-trip, and MaxSim invariance.
  4. Asymmetric-cone MSE/R@10 improvement & symmetric-cone non-regression.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from fast_search.codecs import osq
from fast_search import vpack as vp
from fast_search.codecs.common import (
    apply_query_cone_scale_cpu,
    compute_query_cone_proj_cpu,
    l2_normalize_f32,
    validate_query_cone_proj,
)
from fast_search.index import pack_allow_bitset


def _make_asymmetric_cone(
    n_docs: int,
    n_queries: int,
    dim: int,
    *,
    doc_dc: float = 0.72,
    query_dc: float = 0.18,
    seed: int = 1234,
) -> tuple[np.ndarray, np.ndarray]:
    """Build unit-sphere corpus & queries with asymmetric DC cone alignment (`a_raw ~ query_dc / doc_dc`)."""
    rng = np.random.default_rng(seed)
    dc = l2_normalize_f32(rng.standard_normal((1, dim)).astype(np.float32))[0]
    n_topics = 16
    topics = l2_normalize_f32(rng.standard_normal((n_topics, dim)).astype(np.float32))
    # Orthogonalize topics against DC so cone alignment is cleanly controlled
    topics = l2_normalize_f32(topics - np.outer(topics @ dc, dc))

    d_t = rng.integers(0, n_topics, size=n_docs)
    d_noise = rng.standard_normal((n_docs, dim)).astype(np.float32)
    d_noise = l2_normalize_f32(d_noise - np.outer(d_noise @ dc, dc))
    d_orth = l2_normalize_f32(0.55 * topics[d_t] + 0.83 * d_noise)
    docs = l2_normalize_f32(doc_dc * dc[None, :] + math.sqrt(max(0.0, 1.0 - doc_dc * doc_dc)) * d_orth)

    q_t = rng.integers(0, n_topics, size=n_queries)
    q_noise = rng.standard_normal((n_queries, dim)).astype(np.float32)
    q_noise = l2_normalize_f32(q_noise - np.outer(q_noise @ dc, dc))
    q_orth = l2_normalize_f32(0.55 * topics[q_t] + 0.83 * q_noise)
    q_scales = rng.uniform(query_dc - 0.12, query_dc + 0.12, size=(n_queries, 1)).astype(np.float32)
    q_orth_w = np.sqrt(np.maximum(0.0, 1.0 - q_scales * q_scales)).astype(np.float32)
    queries = l2_normalize_f32(q_scales * dc[None, :] + q_orth_w * q_orth)
    return docs, queries


def _recall_at_10(gt: np.ndarray, scores: np.ndarray) -> float:
    n_q = int(gt.shape[0])
    gt10 = np.argpartition(-gt, 10, axis=1)[:, :10]
    pr10 = np.argpartition(-scores, 10, axis=1)[:, :10]
    hits = sum(len(set(gt10[i].tolist()) & set(pr10[i].tolist())) for i in range(n_q))
    return hits / float(n_q * 10)


def test_exact_identity_energy_reduction_and_cancellation_safety() -> None:
    """Verify exact identity, `||q - a_safe*mu||^2 <= ||q - mu||^2`, and zero `1/a^2` cancellation at `a=0.15`."""
    docs, _ = _make_asymmetric_cone(256, 4, 256, doc_dc=0.75, query_dc=0.10, seed=11)
    mu = np.mean(docs, axis=0, dtype=np.float64).astype(np.float32)
    mu_n2 = float(np.dot(mu.astype(np.float64), mu.astype(np.float64)))
    mu_hat = mu / np.float32(math.sqrt(mu_n2))

    # Build unit queries spanning a_raw in {-0.5, 0.0, 0.15, 0.5, 1.0 (deadband), 1.5, 2.5 (clamped to 2.0)}
    rng = np.random.default_rng(19)
    orth = rng.standard_normal((7, 256)).astype(np.float32)
    orth = l2_normalize_f32(orth - np.outer(orth @ mu_hat, mu_hat))
    target_a = np.array([-0.5, 0.0, 0.15, 0.5, 1.02, 1.4, 2.5], dtype=np.float64)
    # q @ mu = a * mu_n2 => cos(q, mu_hat) = clip(a * ||mu||, -0.99, 0.99)
    cos_t = np.clip(target_a * math.sqrt(mu_n2), -0.95, 0.95).astype(np.float32)
    sin_t = np.sqrt(1.0 - cos_t * cos_t).astype(np.float32)
    qs = l2_normalize_f32(cos_t[:, None] * mu_hat[None, :] + sin_t[:, None] * orth)

    q_scaled, q_const_ovr, a_safe, active, any_active = compute_query_cone_proj_cpu(qs, mu, query_cone_proj="auto")
    assert any_active is True
    assert q_const_ovr is not None
    # Row 4 (a_raw ~ 1.02) is inside |a - 1| <= 0.05 deadband -> inactive, a_safe == 1.0!
    assert bool(active[4]) is False and float(a_safe[4]) == 1.0
    # Rows 0, 1, 2 clamp to a_safe == 0.15; row 6 hits upper clamp or exact a_raw <= 2.0
    np.testing.assert_allclose(a_safe[:3], 0.15, atol=1e-6)
    assert bool(np.all(a_safe >= 0.15)) and bool(np.all(a_safe <= 2.0))

    # Energy reduction: ||q - a_safe*mu||^2 <= ||q - mu||^2 + 1e-6 for EVERY query
    e_stock = np.sum((qs - mu[None, :]) ** 2, axis=1)
    e_proj = np.sum((qs - a_safe[:, None] * mu[None, :]) ** 2, axis=1)
    assert bool(np.all(e_proj <= e_stock + 1e-6))
    # Strict reduction on active queries
    assert bool(np.all(e_proj[active] < e_stock[active] - 1e-4))

    # Exact unquantized identity at a = 0.15 (zero 1/a^2 cancellation!)
    cc = docs - mu[None, :]
    exact_b = (-0.5 * np.sum(cc.astype(np.float64) ** 2, axis=1)).astype(np.float32)
    q_c_eff = q_scaled - mu[None, :]
    q_sq_stock = np.sum((qs - mu[None, :]) ** 2, axis=1, dtype=np.float32)
    q_const = np.where(active, q_const_ovr, np.float32(1.0) - np.float32(0.5) * q_sq_stock).astype(np.float32)
    reconstructed = (q_const[:, None] + q_c_eff @ cc.T + exact_b[None, :]) * a_safe[:, None]
    gt = qs @ docs.T
    assert float(np.max(np.abs(reconstructed - gt))) < 5e-6


def test_invalid_query_cone_proj_raises_value_error() -> None:
    docs, qs = _make_asymmetric_cone(32, 4, 128, seed=23)
    idx_osq = osq.OsqIndex.build(docs, codec="osq_2b", include_rerank_fp16=False)
    idx_vp = vp.CompressedVPackIndex.build(docs, codec="gw1b_fwht", include_rerank_fp16=False, use_metal=False)
    empty_osq = osq.OsqIndex.build(np.empty((0, 128), dtype=np.float32), codec="osq_2b", include_rerank_fp16=False)
    empty_vp = vp.CompressedVPackIndex.build(
        np.empty((0, 128), dtype=np.float32), codec="gw1b_fwht", include_rerank_fp16=False, use_metal=False
    )

    bad_modes: list[Any] = ["on", "AUTO", "", None, True, False, 1, 0.5]
    for bad in bad_modes:
        with pytest.raises(ValueError, match="query_cone_proj"):
            validate_query_cone_proj(bad)
        with pytest.raises(ValueError, match="query_cone_proj"):
            idx_osq.score_all(qs, query_cone_proj=bad)
        with pytest.raises(ValueError, match="query_cone_proj"):
            idx_osq.search_dense(qs, k=4, query_cone_proj=bad)
        with pytest.raises(ValueError, match="query_cone_proj"):
            idx_osq.search(qs, k=4, query_cone_proj=bad)
        with pytest.raises(ValueError, match="query_cone_proj"):
            empty_osq.score_all(qs[:0], query_cone_proj=bad)
        with pytest.raises(ValueError, match="query_cone_proj"):
            idx_vp.score_dense(qs, use_metal=False, query_cone_proj=bad)
        with pytest.raises(ValueError, match="query_cone_proj"):
            idx_vp.search_dense(qs, k=4, use_rerank=False, use_metal=False, query_cone_proj=bad)
        with pytest.raises(ValueError, match="query_cone_proj"):
            empty_vp.score_dense(qs[:0], use_metal=False, query_cone_proj=bad)
        with pytest.raises(ValueError, match="query_cone_proj"):
            empty_vp.search_dense(qs[:0], k=4, use_rerank=False, use_metal=False, query_cone_proj=bad)
        with pytest.raises(ValueError, match="query_cone_proj"):
            vp._rotate_query_cpu(qs, idx_vp.mu_f32, idx_vp._r1_f32, idx_vp._r2_f32, query_cone_proj=bad)
        with pytest.raises(ValueError, match="query_cone_proj"):
            vp.prepare_queries_cpu(qs, idx_vp.mu_f32, idx_vp._r1_f32, idx_vp._r2_f32, query_cone_proj=bad)


def test_deadband_and_small_mu_bit_exact_bypass() -> None:
    """Verify `||mu||^2 <= 1e-4` and `|a_raw - 1.0| <= 0.05` are 100% bit-exact with `'off'`."""
    rng = np.random.default_rng(41)
    dim = 128

    # 1. Zero-mean corpus (exact antipodal pairs => ||mu||^2 == 0 <= 1e-4)
    half = l2_normalize_f32(rng.standard_normal((32, dim)).astype(np.float32))
    zero_mu_docs = np.concatenate([half, -half], axis=0)
    qs = l2_normalize_f32(rng.standard_normal((6, dim)).astype(np.float32))

    idx_osq = osq.OsqIndex.build(zero_mu_docs, codec="osq_2b", include_rerank_fp16=False)
    assert float(np.dot(idx_osq.mu_f32, idx_osq.mu_f32)) <= 1e-4
    np.testing.assert_array_equal(
        idx_osq.score_all(qs, query_cone_proj="auto"),
        idx_osq.score_all(qs, query_cone_proj="off"),
    )
    i_a, s_a = idx_osq.search_dense(qs, k=5, use_rerank=False, query_cone_proj="auto")
    i_o, s_o = idx_osq.search_dense(qs, k=5, use_rerank=False, query_cone_proj="off")
    np.testing.assert_array_equal(i_a, i_o)
    np.testing.assert_array_equal(s_a, s_o)

    idx_vp = vp.CompressedVPackIndex.build(zero_mu_docs, codec="gw1b_fwht", include_rerank_fp16=False, use_metal=False)
    np.testing.assert_array_equal(
        idx_vp.score_dense(qs, use_metal=False, query_cone_proj="auto"),
        idx_vp.score_dense(qs, use_metal=False, query_cone_proj="off"),
    )

    # 2. Non-zero mu corpus, queries engineered inside |a_raw - 1.0| <= 0.05 deadband
    docs, _ = _make_asymmetric_cone(128, 4, dim, doc_dc=0.70, query_dc=0.70, seed=43)
    idx_osq2 = osq.OsqIndex.build(docs, codec="osq_4b", include_rerank_fp16=False)
    idx_e8 = vp.CompressedVPackIndex.build(docs, codec="e8_2b", include_rerank_fp16=False, use_metal=False)
    mu = idx_osq2.mu_f32
    mu_n2 = float(np.dot(mu.astype(np.float64), mu.astype(np.float64)))
    assert mu_n2 > 0.3
    mu_hat = mu / np.float32(math.sqrt(mu_n2))
    orth = rng.standard_normal((5, dim)).astype(np.float32)
    orth = l2_normalize_f32(orth - np.outer(orth @ mu_hat, mu_hat))
    # Choose a_raw in [0.96, 1.04] => strictly inside deadband |a_raw - 1.0| <= 0.05
    a_in = np.array([0.96, 0.98, 1.00, 1.02, 1.04], dtype=np.float32)
    cos_v = a_in * np.float32(math.sqrt(mu_n2))
    sin_v = np.sqrt(1.0 - cos_v * cos_v).astype(np.float32)
    q_deadband = l2_normalize_f32(cos_v[:, None] * mu_hat[None, :] + sin_v[:, None] * orth)

    np.testing.assert_array_equal(
        idx_osq2.score_all(q_deadband, query_cone_proj="auto"),
        idx_osq2.score_all(q_deadband, query_cone_proj="off"),
    )
    np.testing.assert_array_equal(
        idx_e8.score_dense(q_deadband, use_metal=False, query_cone_proj="auto"),
        idx_e8.score_dense(q_deadband, use_metal=False, query_cone_proj="off"),
    )


@pytest.mark.parametrize("codec", ["osq_2b", "osq_4b"])
def test_osq_edge_cases_and_sentinel_guard(codec: osq.OsqCodec) -> None:
    """Verify OsqIndex zero docs, zero queries, NaN/Inf, allow_bitset (-1e30 untouched), 1D/2D, Q=0, N=0, rerank."""
    docs, qs = _make_asymmetric_cone(96, 6, 256, doc_dc=0.72, query_dc=0.15, seed=51)
    zero_docs = [0, 31, 32, 95]
    docs[zero_docs] = 0.0
    idx = osq.OsqIndex.build(docs, codec=codec, include_rerank_fp16=True)
    # Inject NaN doc metadata on doc 12
    idx.scale_bias_f16[12, 0] = np.float16(np.nan)

    q_mix = qs.copy()
    q_mix[1, :] = 0.0        # zero query -> bit-exact with "off"
    q_mix[2, 11] = np.nan    # NaN query
    q_mix[4, 77] = np.inf    # +Inf query

    allowed_ids = np.arange(0, 96, 2, dtype=np.int32)
    allow_bs = pack_allow_bitset(allowed_ids, 96)

    for backend in ("auto", "portable_cpp", "numpy"):
        sc_on = idx.score_all(q_mix, allow_bitset=allow_bs, cpu_backend=backend, max_threads=2, query_cone_proj="auto")
        sc_off = idx.score_all(q_mix, allow_bitset=allow_bs, cpu_backend=backend, max_threads=2, query_cone_proj="off")

        # 1. Zero query row (row 1) is 100% bit-exact with "off"
        np.testing.assert_array_equal(sc_on[1], sc_off[1])
        # 2. Disallowed odd docs are EXACT -1e30 (NEVER scaled by a_safe!) for ALL rows (active, zero, bad)
        np.testing.assert_array_equal(sc_on[:, 1::2], np.full((6, 48), -1e30, dtype=np.float32))
        # 3. Allowed zero docs (0, 32) score exact 0.0 for finite queries and NaN for bad queries
        for gqi in (0, 1, 3, 5):
            assert float(sc_on[gqi, 0]) == 0.0 and float(sc_on[gqi, 32]) == 0.0
            assert math.isnan(float(sc_on[gqi, 12]))
        for bqi in (2, 4):
            assert bool(np.all(np.isnan(sc_on[bqi, 0::2])))
        # 4. Active finite queries actually differ from "off" on normal docs (excluding doc 12 NaN metadata)
        assert float(np.nanmax(np.abs(sc_on[0, 2::2] - sc_off[0, 2::2]))) > 1e-4

        # 5. Top-K with use_rerank=False & True, allow_bitset & under-filled filter (k > n_allowed)
        for use_rr in (False, True):
            ids, vals = idx.search_dense(
                q_mix, k=8, use_rerank=use_rr, allow_bitset=allow_bs,
                cpu_backend=backend, max_threads=2, query_cone_proj="auto",
            )
            for bqi in (2, 4):
                np.testing.assert_array_equal(ids[bqi], np.full((8,), -1, dtype=np.int32))
                np.testing.assert_array_equal(vals[bqi], np.full((8,), -1e30, dtype=np.float32))
            for gqi in (0, 1, 3, 5):
                assert 12 not in ids[gqi].tolist()
                assert all(int(d) % 2 == 0 for d in ids[gqi].tolist() if d >= 0)
                if use_rr:
                    # Stage-2 FP16 rerank MUST use original unscaled q_norm!
                    expected_rr = (idx.rerank_fp16[ids[gqi]].astype(np.float32) @ q_mix[gqi]).astype(np.float32)
                    np.testing.assert_allclose(vals[gqi], expected_rr, atol=2e-5)

        # Under-filled filter: 2 allowed docs with k=5 -> tail 3 slots MUST stay exact -1e30!
        sub_i, sub_s = idx.search_dense(
            q_mix[0], k=5, use_rerank=False, allow_ids=[2, 4],
            cpu_backend=backend, max_threads=2, query_cone_proj="auto",
        )
        assert sub_i.shape == (5,) and sub_s.shape == (5,)
        np.testing.assert_array_equal(sub_i[2:], np.array([-1, -1, -1], dtype=np.int32))
        np.testing.assert_array_equal(sub_s[2:], np.full((3,), -1e30, dtype=np.float32))

        # Empty allow filter -> all -1 / -1e30
        em_i, em_s = idx.search_dense(
            q_mix[:2], k=4, use_rerank=False, allow_ids=[],
            cpu_backend=backend, max_threads=2, query_cone_proj="auto",
        )
        np.testing.assert_array_equal(em_i, np.full((2, 4), -1, dtype=np.int32))
        np.testing.assert_array_equal(em_s, np.full((2, 4), -1e30, dtype=np.float32))

    # 1D vs 2D parity + search alias + Q=0 + N=0
    s1 = idx.score_all(qs[0], query_cone_proj="auto")
    s2 = idx.score_all(qs[:1], query_cone_proj="auto")[0]
    np.testing.assert_allclose(s1, s2, atol=1e-6)
    i1, v1 = idx.search(qs[0], k=6, use_rerank=False, query_cone_proj="auto")
    i2, v2 = idx.search_dense(qs[:1], k=6, use_rerank=False, query_cone_proj="auto")
    np.testing.assert_array_equal(i1, i2[0])
    np.testing.assert_allclose(v1, v2[0], atol=1e-6)
    assert idx.score_all(qs[:0], query_cone_proj="auto").shape == (0, 96)
    ei, es = idx.search_dense(qs[:0], k=4, use_rerank=False, query_cone_proj="auto")
    assert ei.shape == (0, 4) and es.shape == (0, 4)

    empty_idx = osq.OsqIndex.build(np.empty((0, 256), dtype=np.float32), codec=codec, include_rerank_fp16=False)
    assert empty_idx.score_all(qs, query_cone_proj="auto").shape == (6, 0)
    ni, ns = empty_idx.search_dense(qs, k=4, use_rerank=False, query_cone_proj="auto")
    np.testing.assert_array_equal(ni, np.full((6, 4), -1, dtype=np.int32))
    np.testing.assert_array_equal(ns, np.full((6, 4), -1e30, dtype=np.float32))


@pytest.mark.parametrize(
    "codec,query_bits",
    [
        ("gw1b_fwht", 4),
        ("gw1b_fwht", 1),
        ("e8_2b", 4),
        ("l5_r4", 4),
        ("pq4d_c16", 4),
        ("e8q_c4", 4),
    ],
)
def test_vpack_compressed_all_codecs_edge_cases_and_filters(
    codec: str, query_bits: int, tmp_path: Path
) -> None:
    """Verify all `.vpack v3` dense codecs on CPU: zero docs, zero/NaN/Inf queries, filters, rerank, mmap."""
    if codec == "l5_r4" and not vp._HAS_L5_CODEC:
        pytest.skip("l5_r4 codec not included in this build")
    docs, qs = _make_asymmetric_cone(96, 6, 128, doc_dc=0.72, query_dc=0.16, seed=67)
    docs[0] = 0.0
    docs[33] = 0.0
    idx = vp.CompressedVPackIndex.build(docs, codec=codec, include_rerank_fp16=True, use_metal=False)

    q_mix = qs.copy()
    q_mix[1, :] = 0.0       # zero query -> bit-exact with "off"
    q_mix[2, 5] = np.nan    # NaN query
    q_mix[4, 9] = -np.inf   # -Inf query

    sc_on = idx.score_dense(q_mix, use_metal=False, query_bits=query_bits, query_cone_proj="auto")
    sc_off = idx.score_dense(q_mix, use_metal=False, query_bits=query_bits, query_cone_proj="off")

    # Zero query row bit-exact with "off"
    np.testing.assert_array_equal(sc_on[1], sc_off[1])
    # Zero docs score exact 0.0 for finite queries
    for gqi in (0, 1, 3, 5):
        assert float(sc_on[gqi, 0]) == 0.0 and float(sc_on[gqi, 33]) == 0.0
    # NaN / -Inf queries propagate NaN across all docs
    for bqi in (2, 4):
        assert bool(np.all(np.isnan(sc_on[bqi])))
    # Active query scores differ from "off"
    assert float(np.max(np.abs(sc_on[0, 1:33] - sc_off[0, 1:33]))) > 1e-4

    # 1D vs 2D parity + Q=0
    np.testing.assert_allclose(
        idx.score_dense(qs[0], use_metal=False, query_bits=query_bits, query_cone_proj="auto"),
        sc_on[0],
        atol=1e-6,
    )
    assert idx.score_dense(qs[:0], use_metal=False, query_bits=query_bits, query_cone_proj="auto").shape == (0, 96)

    # Search Stage-1 (use_rerank=False) matches exact top-k of score_dense on finite queries
    sc_qs = idx.score_dense(qs, use_metal=False, query_bits=query_bits, query_cone_proj="auto")
    ids_s1, vals_s1 = idx.search_dense(
        qs, k=6, use_rerank=False, use_metal=False, query_bits=query_bits, max_threads=2, query_cone_proj="auto"
    )
    for qi in range(len(qs)):
        # Check returned scores match score_dense (allow small FastScan LUT tolerance for pq4d)
        tol = 5e-3 if codec == "pq4d_c16" else 5e-5
        np.testing.assert_allclose(vals_s1[qi], sc_qs[qi, ids_s1[qi]], atol=tol)

    # Search Stage-2 (use_rerank=True) uses ORIGINAL unscaled q_norm (NOT q / a_safe)!
    ids_s2, vals_s2 = idx.search_dense(
        qs, k=6, rerank_top_r=24, use_rerank=True, use_metal=False, query_bits=query_bits, max_threads=2,
        query_cone_proj="auto",
    )
    q_f16 = qs.astype(np.float16).astype(np.float32)
    for qi in range(len(qs)):
        expected_rr = (idx.rerank_fp16[ids_s2[qi]].astype(np.float32) @ q_f16[qi]).astype(np.float32)
        np.testing.assert_allclose(vals_s2[qi], expected_rr, atol=2e-5)

    # Filtered search: sparse allow_ids, dense allow_mask, under-filled (k > n_allowed), and empty allow_ids
    for allowed in ([2, 5, 17], list(range(0, 96, 2))):
        mask = np.zeros((96,), dtype=np.bool_)
        mask[allowed] = True
        fi_ids, fs_ids = idx.search_dense(
            qs, k=5, use_rerank=False, use_metal=False, query_bits=query_bits,
            allow_ids=allowed, max_threads=2, query_cone_proj="auto",
        )
        fi_msk, fs_msk = idx.search_dense(
            qs, k=5, use_rerank=False, use_metal=False, query_bits=query_bits,
            allow_mask=mask, max_threads=2, query_cone_proj="auto",
        )
        np.testing.assert_array_equal(fi_ids, fi_msk)
        np.testing.assert_allclose(fs_ids, fs_msk, atol=1e-6)
        allowed_set = set(allowed)
        for qi in range(len(qs)):
            valid = fi_ids[qi] >= 0
            assert set(fi_ids[qi, valid].tolist()).issubset(allowed_set)
            # Padding slots when k > len(allowed) MUST stay exact -1e30 (NEVER scaled by a_safe!)
            if int(np.sum(~valid)) > 0:
                np.testing.assert_array_equal(fs_ids[qi, ~valid], np.full((int(np.sum(~valid)),), -1e30, dtype=np.float32))

    ei, es = idx.search_dense(
        qs[:2], k=4, use_rerank=False, use_metal=False, query_bits=query_bits,
        allow_ids=[], max_threads=2, query_cone_proj="auto",
    )
    np.testing.assert_array_equal(ei, np.full((2, 4), -1, dtype=np.int32))
    np.testing.assert_array_equal(es, np.full((2, 4), -1e30, dtype=np.float32))

    # .vpack v3 mmap handle round-trip with 0 extra bytes on disk
    vp_path = tmp_path / f"cone_{codec}.vpack"
    vp.write_vpack_v3(vp_path, idx, include_rerank_fp16=True)
    with vp.open_vpack_v3(vp_path) as h:
        np.testing.assert_array_equal(
            h.score_dense(qs, use_metal=False, query_bits=query_bits, query_cone_proj="auto"),
            idx.score_dense(qs, use_metal=False, query_bits=query_bits, query_cone_proj="auto"),
        )
        hi, hs = h.search_dense(
            qs, k=6, use_rerank=False, use_metal=False, query_bits=query_bits, max_threads=2, query_cone_proj="auto"
        )
        np.testing.assert_array_equal(hi, ids_s1)
        np.testing.assert_allclose(hs, vals_s1, atol=1e-6)


@pytest.mark.parametrize("precision", ["packed10", "grouped9"])
def test_adaptive_rescore_width_z_consistency_with_query_cone_proj(precision: str) -> None:
    """Verify `rescore_width_z` (`Packed10`/`Grouped9`) scales `est` & `q_norm` consistently under cone projection."""
    dim = 256 if precision == "packed10" else 512
    n_docs = 320
    n_q = 8
    docs, qs = _make_asymmetric_cone(n_docs, n_q, dim, doc_dc=0.72, query_dc=0.18, seed=79)
    idx = vp.CompressedVPackIndex.build(
        docs, codec="pq4d_c16", rerank_precision=precision, use_metal=False
    )

    # Unfiltered adaptive rescore (eligible: B=8 >= 8, R=128 in (64, 256])
    ref_i, ref_s = idx.search_dense(
        qs, k=10, rerank_top_r=128, use_metal=False, rescore_width_z=None,
        max_threads=2, query_cone_proj="auto",
    )
    ad_i, ad_s = idx.search_dense(
        qs, k=10, rerank_top_r=128, use_metal=False, rescore_width_z=3.5,
        max_threads=2, query_cone_proj="auto",
    )
    # High z=3.5 must achieve near-100% agreement with exact fixed-R rerank and exact Stage-2 scores
    overlap = sum(len(set(ref_i[i].tolist()) & set(ad_i[i].tolist())) for i in range(n_q)) / float(n_q * 10)
    assert overlap >= 0.95, f"{precision} adaptive rescore overlap too low under cone_proj: {overlap:.3f}"
    # Check exact scores on matching IDs
    for qi in range(n_q):
        ref_map = {int(d): float(s) for d, s in zip(ref_i[qi], ref_s[qi], strict=True)}
        for d, s in zip(ad_i[qi], ad_s[qi], strict=True):
            if int(d) in ref_map:
                assert abs(float(s) - ref_map[int(d)]) <= 1e-5

    # Filtered adaptive rescore (subset size 220 > depth 128)
    allowed = np.arange(0, 220, dtype=np.int32)
    f_ref_i, f_ref_s = idx.search_dense(
        qs, k=10, rerank_top_r=128, use_metal=False, allow_ids=allowed,
        rescore_width_z=None, max_threads=2, query_cone_proj="auto",
    )
    f_ad_i, f_ad_s = idx.search_dense(
        qs, k=10, rerank_top_r=128, use_metal=False, allow_ids=allowed,
        rescore_width_z=3.5, max_threads=2, query_cone_proj="auto",
    )
    f_overlap = sum(len(set(f_ref_i[i].tolist()) & set(f_ad_i[i].tolist())) for i in range(n_q)) / float(n_q * 10)
    assert f_overlap >= 0.95, f"{precision} filtered adaptive rescore overlap too low: {f_overlap:.3f}"
    assert bool(np.all(np.isin(f_ad_i, allowed)))


def test_asymmetric_cone_lifts_mse_and_recall_and_symmetric_stays_neutral() -> None:
    """Verify asymmetric cone gets >= 1.15x MSE cut & recall gain while symmetric cone stays non-regressive."""
    # Asymmetric cone: doc_dc=0.75, query_dc=0.15 => E[||q-mu||^2] drops from ~1.34 to ~0.98
    docs_a, qs_a = _make_asymmetric_cone(2048, 128, 256, doc_dc=0.75, query_dc=0.15, seed=101)
    gt_a = qs_a @ docs_a.T

    for codec in ("osq_2b", "osq_4b"):
        idx = osq.OsqIndex.build(docs_a, codec=codec, include_rerank_fp16=False, max_threads=2)
        s_off = idx.score_all(qs_a, query_cone_proj="off", max_threads=2)
        s_on = idx.score_all(qs_a, query_cone_proj="auto", max_threads=2)
        mse_ratio = float(np.mean((s_off - gt_a) ** 2)) / float(np.mean((s_on - gt_a) ** 2))
        assert mse_ratio >= 1.25, f"Expected >=1.25x MSE cut on asymmetric {codec}, got {mse_ratio:.3f}x"
        assert _recall_at_10(gt_a, s_on) >= _recall_at_10(gt_a, s_off)

    for codec, qb in (("gw1b_fwht", 4), ("gw1b_fwht", 1), ("e8_2b", 4), ("pq4d_c16", 4), ("e8q_c4", 4)):
        idx = vp.CompressedVPackIndex.build(docs_a, codec=codec, include_rerank_fp16=False, use_metal=False)
        s_off = idx.score_dense(qs_a, use_metal=False, query_bits=qb, query_cone_proj="off")
        s_on = idx.score_dense(qs_a, use_metal=False, query_bits=qb, query_cone_proj="auto")
        mse_ratio = float(np.mean((s_off - gt_a) ** 2)) / float(np.mean((s_on - gt_a) ** 2))
        assert mse_ratio >= 1.20, f"Expected >=1.20x MSE cut on asymmetric {codec}/qb={qb}, got {mse_ratio:.3f}x"
        assert _recall_at_10(gt_a, s_on) >= _recall_at_10(gt_a, s_off)

    # Symmetric cone: doc_dc == query_dc == 0.65 (matched distribution) => MSE_opt <= 1.005 * MSE_stock, non-regressive
    docs_s, qs_s = _make_asymmetric_cone(1024, 256, 256, doc_dc=0.65, query_dc=0.65, seed=103)
    gt_s = qs_s @ docs_s.T
    idx_sym = osq.OsqIndex.build(docs_s, codec="osq_2b", include_rerank_fp16=False, max_threads=2)
    s_off = idx_sym.score_all(qs_s, query_cone_proj="off", max_threads=2)
    s_on = idx_sym.score_all(qs_s, query_cone_proj="auto", max_threads=2)
    mse_opt_over_stock = float(np.mean((s_on - gt_s) ** 2)) / float(np.mean((s_off - gt_s) ** 2))
    assert mse_opt_over_stock <= 1.005, f"Symmetric MSE regressed: {mse_opt_over_stock:.4f}"
    assert (_recall_at_10(gt_s, s_on) - _recall_at_10(gt_s, s_off)) >= -0.005


def test_maxsim_paths_remain_untouched() -> None:
    """Verify MaxSim (including fallback `score_dense` delegation for `e8_2b`) stays untouched by cone projection."""
    docs, _ = _make_asymmetric_cone(64, 4, 128, doc_dc=0.72, query_dc=0.15, seed=202)
    offs = np.arange(0, 65, 4, dtype=np.int32)
    _, q_flat = _make_asymmetric_cone(16, 8, 128, doc_dc=0.72, query_dc=0.15, seed=203)
    q_ms = q_flat.reshape(2, 4, 128)

    for codec in ("gw1b_fwht", "e8_2b"):
        idx = vp.CompressedVPackIndex.build(
            docs, codec=codec, doc_offsets=offs, include_rerank_fp16=False, use_metal=False
        )
        # FastScan path vs non-FastScan fallback path (which delegates to score_dense(query_cone_proj="off"))
        ms_fs = idx.score_maxsim(q_ms, use_metal=False, fastscan=True)
        ms_ref = idx.score_maxsim(q_ms, use_metal=False, fastscan=False)
        np.testing.assert_allclose(ms_fs, ms_ref, atol=1e-4)
        # Verify exact match against manual stock _rotate_query_cpu(query_cone_proj="off")
        q_rot, q_sq, q_const = vp._rotate_query_cpu(
            q_flat, idx.mu_f32, idx._r1_f32, idx._r2_f32, query_cone_proj="off"
        )
        if codec == "e8_2b":
            tok_sc = vp.e8_2b_score_dense_cpu(q_rot, q_const, idx.codes_u32, idx.scale_bias_f16)
        else:
            tok_sc = vp.gw1b_score_dense_cpu(
                vp.pack_sign_bits_u32(q_rot), np.sqrt(q_sq), q_const, idx.codes_u32, idx.norms_f16, 128
            )
        expected = np.stack([vp.maxsim_aggregate_cpu(tok_sc[4 * i : 4 * (i + 1)], offs) for i in range(2)])
        np.testing.assert_allclose(ms_ref, expected, atol=1e-5)


def test_apply_query_cone_scale_sentinel_boundary() -> None:
    """Direct unit test for `-1e30` sentinel protection, `0.0`, and `NaN` preservation."""
    sc = np.array(
        [[-1e30, 0.0, 0.5, -0.25, np.nan], [-1e30, -1e29, 0.0, 1.0, -0.8]],
        dtype=np.float32,
    )
    a = np.array([0.15, 2.0], dtype=np.float32)
    out = apply_query_cone_scale_cpu(sc, a, True)
    assert float(out[0, 0]) == np.float32(-1e30)
    assert float(out[1, 0]) == np.float32(-1e30)
    assert float(out[1, 1]) == np.float32(-1e29)
    assert float(out[0, 1]) == 0.0 and float(out[1, 2]) == 0.0
    assert math.isnan(float(out[0, 4]))
    np.testing.assert_allclose(out[0, 2:4], [0.075, -0.0375], atol=1e-7)
    np.testing.assert_allclose(out[1, 3:5], [2.0, -1.6], atol=1e-7)
    # any_active=False returns input untouched
    assert apply_query_cone_scale_cpu(sc, a, False) is sc


@pytest.mark.skipif(not vp.metal_available(), reason="Apple Metal required")
@pytest.mark.parametrize(
    "codec,query_bits",
    [
        ("gw1b_fwht", 4),
        ("gw1b_fwht", 1),
        ("e8_2b", 4),
        ("l5_r4", 4),
        ("pq4d_c16", 4),
        ("e8q_c4", 4),
    ],
)
def test_metal_cpu_parity_all_dense_codecs_and_edge_cases(
    codec: str,
    query_bits: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Metal vs CPU score parity across all dense codecs, B in {1,2,4,8,16,32}, and edge cases."""
    if codec == "l5_r4" and not vp._HAS_L5_CODEC:
        pytest.skip("l5_r4 codec not included in this build")
    n_docs = 640 if codec == "l5_r4" else 256
    docs, qs = _make_asymmetric_cone(n_docs, 32, 256, doc_dc=0.72, query_dc=0.16, seed=303)
    docs[0] = 0.0
    docs[33] = 0.0
    idx = vp.CompressedVPackIndex.build(
        docs,
        codec=codec,
        include_rerank_fp16=True,
        l5_compand_mode="none" if codec == "l5_r4" else None,
        use_metal=True,
    )

    # 1. Exact Metal vs CPU parity across B in {1, 2, 4, 8, 16, 32} (both "auto" and "off")
    tol = 2e-4 if codec in ("pq4d_c16", "e8q_c4") else 1e-4
    for b in (1, 2, 4, 8, 16, 32):
        qb_in = qs[:b]
        sc_cpu = idx.score_dense(qb_in, use_metal=False, query_bits=query_bits, fastscan=False, query_cone_proj="auto")
        sc_gpu = idx.score_dense(qb_in, use_metal=True, query_bits=query_bits, query_cone_proj="auto")
        assert sc_gpu.shape == sc_cpu.shape
        np.testing.assert_array_equal(sc_gpu[:, 0], np.zeros((b,), dtype=np.float32))
        np.testing.assert_array_equal(sc_gpu[:, 33], np.zeros((b,), dtype=np.float32))
        assert float(np.max(np.abs(sc_gpu - sc_cpu))) <= tol, (
            f"{codec}/qb={query_bits} B={b} Metal vs CPU max_abs={float(np.max(np.abs(sc_gpu - sc_cpu))):.6f}"
        )

        # Stage-1 Top-K search_dense (use_rerank=False)
        id_c, sc_c = idx.search_dense(
            qb_in, k=8, use_rerank=False, use_metal=False, query_bits=query_bits, query_cone_proj="auto"
        )
        id_g, sc_g = idx.search_dense(
            qb_in, k=8, use_rerank=False, use_metal=True, query_bits=query_bits, query_cone_proj="auto"
        )
        assert float(np.max(np.abs(sc_g - sc_gpu[np.arange(b)[:, None], id_g]))) <= tol
        assert float(np.max(np.abs(sc_g - sc_c))) <= (5e-3 if codec in ("pq4d_c16", "l5_r4") else tol)
        assert id_g.shape == id_c.shape

        # Stage-2 FP16 rerank (use_rerank=True) uses original unscaled q_norm
        id_rc, sc_rc = idx.search_dense(
            qb_in, k=8, rerank_top_r=32, use_rerank=True, use_metal=False, query_bits=query_bits, query_cone_proj="auto"
        )
        id_rg, sc_rg = idx.search_dense(
            qb_in, k=8, rerank_top_r=32, use_rerank=True, use_metal=True, query_bits=query_bits, query_cone_proj="auto"
        )
        assert idx.rerank_fp16 is not None
        qb_norm = qb_in / np.linalg.norm(qb_in, axis=-1, keepdims=True)
        qb_f16 = qb_norm.astype(np.float16).astype(np.float32)
        exp_rg = np.einsum("qd,qkd->qk", qb_f16, idx.rerank_fp16[id_rg].astype(np.float32))
        assert float(np.max(np.abs(sc_rg - exp_rg))) <= 5e-4
        assert float(np.max(np.abs(sc_rg - sc_rc))) <= (5e-3 if codec == "pq4d_c16" else 1e-3)

    # 2. Mixed batch edge cases: zero query, NaN query, +Inf query, deadband query, active query
    q_mix = qs[:5].copy()
    q_mix[1, :] = 0.0
    q_mix[2, 7] = np.nan
    q_mix[3, 19] = np.inf
    sc_m_on = idx.score_dense(q_mix, use_metal=True, query_bits=query_bits, query_cone_proj="auto")
    sc_m_off = idx.score_dense(q_mix, use_metal=True, query_bits=query_bits, query_cone_proj="off")
    sc_c_on = idx.score_dense(q_mix, use_metal=False, query_bits=query_bits, fastscan=False, query_cone_proj="auto")
    np.testing.assert_array_equal(sc_m_on[1], sc_m_off[1])  # zero query bit-exact with "off"
    assert float(sc_m_on[0, 0]) == 0.0 and float(sc_m_on[0, 33]) == 0.0
    assert bool(np.all(np.isnan(sc_m_on[2]))) and bool(np.all(np.isnan(sc_m_on[3])))
    assert float(np.max(np.abs(sc_m_on[0] - sc_c_on[0]))) <= tol
    assert float(np.max(np.abs(sc_m_on[4] - sc_c_on[4]))) <= tol

    # 3. Filtered Metal search with under-filled allow_mask (k > n_allowed -> -1e30 untouched!)
    allow_mask = np.zeros((n_docs,), dtype=np.bool_)
    allow_mask[[2, 11, 29]] = True
    fi_g, fs_g = idx.search_dense(
        qs[:4], k=6, use_rerank=False, use_metal=True, query_bits=query_bits, allow_mask=allow_mask, query_cone_proj="auto"
    )
    assert set(fi_g[:, :3].reshape(-1).tolist()).issubset({2, 11, 29})
    np.testing.assert_array_equal(fi_g[:, 3:], np.full((4, 3), -1, dtype=np.int32))
    np.testing.assert_array_equal(fs_g[:, 3:], np.full((4, 3), -1e30, dtype=np.float32))

    # 4. Codec-specific Metal fastpaths
    if codec == "gw1b_fwht" and query_bits == 4:
        monkeypatch.setattr(vp, "_GW1B_FUSED_TOPK_MIN_N", 1)
        f_i, f_s = idx.search_dense(
            qs[0], k=8, use_rerank=False, use_metal=True, query_bits=4, query_cone_proj="auto"
        )
        ref_sc = idx.score_dense(qs[0], use_metal=True, query_bits=4, query_cone_proj="auto")
        ref_ids = np.lexsort((np.arange(n_docs, dtype=np.int32), -ref_sc))[:8]
        np.testing.assert_array_equal(f_i, ref_ids)
        assert float(np.max(np.abs(f_s - ref_sc[ref_ids]))) <= 1e-4

    if codec == "pq4d_c16":
        # Exercise chunked pq4d->fp16 dequant + MMA escape path (rr_mx is None, mma_escape=True)
        m_i, m_s = idx.search_dense(
            qs[:8], k=8, use_rerank=False, use_metal=True, mma_escape=True, query_cone_proj="auto"
        )
        ref_sc = idx.score_dense(qs[:8], use_metal=True, query_cone_proj="auto")
        for qi in range(8):
            assert float(np.max(np.abs(m_s[qi] - ref_sc[qi, m_i[qi]]))) <= 2e-3

    if codec == "l5_r4":
        # Exercise l5_split_r512=True single-query Metal path
        s_i, s_s = idx.search_dense(
            qs[0], k=8, use_rerank=False, use_metal=True, l5_split_r512=True, query_cone_proj="auto"
        )
        ref_sc = idx.score_dense(qs[0], use_metal=True, query_cone_proj="auto")
        assert s_i.shape == (8,) and s_s.shape == (8,)
        assert float(np.max(np.abs(s_s - ref_sc[s_i]))) <= 1e-4

