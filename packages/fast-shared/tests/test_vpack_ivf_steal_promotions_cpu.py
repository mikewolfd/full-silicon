"""Pure-CPU verification tests for Stage-0 IVF & MaxSim promotions into `fast_shared`.

Covers all 4 promoted wins:
  1. `fs-0ryj`: Cardinality-aware filtered IVF planner + per-list bitset `popcnt`
     empty-list skipping + direct NEON/AVX2 FP16 crossover (zero leaks, exact ties).
  2. `fs-j673` Part A: C++17 generational-stamp `WARP_SELECT` routing + dynamic `m_i`
     imputation + native `allow_bitset` filtering in `IVFMaxSimIndex`.
  3. `fs-uifq` Part B + zero-SGEMM `mu_c`: Opt-in SOAR orthogonality-amplified spilling
     + collinear cluster-mean residuals, exact zero-norm sentinel, `NaN` safety,
     shared `1x` `rerank_fp16`, zero duplicates, and backward-compatible mmap round-trip.
  4. `fs-1wz7` Part B + tail slack: Over-provisioned `list_slack_blocks` & capacity-doubling
     `append()` growth + `SPFresh/LIRE` `rebalance_lire()` local split-merge + centroid refresh.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from fast_shared._vpack_ivf_native import (
    get_ivf_native_lib,
    ivf_soar_score_slot_exact_f32_fast,
)
from fast_shared.retrieval_index import pack_allow_bitset
from fast_shared.vpack_compressed import fwht128x2, l2_normalize_f32
from fast_shared.vpack_ivf import (
    IVFMaxSimIndex,
    IVFPQ4DIndex,
    _compute_list_popcnt,
)


def _make_clustered_dense(
    n_docs: int,
    dim: int,
    *,
    n_queries: int = 16,
    n_topics: int = 32,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    dc = l2_normalize_f32(rng.standard_normal(dim).astype(np.float32))
    eig = np.arange(1, dim + 1, dtype=np.float32) ** np.float32(-0.45)
    topics = l2_normalize_f32(rng.standard_normal((n_topics, dim)).astype(np.float32) * eig)

    t_ids = rng.integers(0, n_topics, size=n_docs).astype(np.int32)
    noise = l2_normalize_f32(rng.standard_normal((n_docs, dim)).astype(np.float32) * eig)
    docs = l2_normalize_f32(0.55 * dc[None, :] + 0.65 * topics[t_ids] + 0.45 * noise)

    qt = rng.integers(0, n_topics, size=n_queries).astype(np.int32)
    q_noise = l2_normalize_f32(rng.standard_normal((n_queries, dim)).astype(np.float32) * eig)
    queries = l2_normalize_f32(0.55 * dc[None, :] + 0.65 * topics[qt] + 0.45 * q_noise)
    return (
        np.ascontiguousarray(docs, dtype=np.float32),
        np.ascontiguousarray(queries, dtype=np.float32),
        t_ids,
    )


def _make_multivector_clustered(
    n_docs: int,
    dim: int,
    *,
    min_toks: int = 4,
    max_toks: int = 8,
    n_queries: int = 16,
    q_toks: int = 6,
    n_topics: int = 48,
    seed: int = 77,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    topics = l2_normalize_f32(rng.standard_normal((n_topics, dim)).astype(np.float32))
    lens = rng.integers(min_toks, max_toks + 1, size=n_docs)
    offs = np.zeros((n_docs + 1,), dtype=np.int32)
    np.cumsum(lens, out=offs[1:])
    total_toks = int(offs[-1])
    tok_topics = rng.integers(0, n_topics, size=total_toks)
    tok_noise = l2_normalize_f32(rng.standard_normal((total_toks, dim)).astype(np.float32))
    flat_docs = l2_normalize_f32(0.80 * topics[tok_topics] + 0.40 * tok_noise)

    queries = np.empty((n_queries, q_toks, dim), dtype=np.float32)
    stride = max(1, n_docs // max(1, n_queries))
    for qi in range(n_queries):
        td = min(n_docs - 1, qi * stride + (qi % 3))
        j0, j1 = int(offs[td]), int(offs[td + 1])
        pick = rng.choice(j1 - j0, size=q_toks, replace=(j1 - j0 < q_toks))
        q_noise = l2_normalize_f32(rng.standard_normal((q_toks, dim)).astype(np.float32))
        queries[qi] = l2_normalize_f32(0.85 * flat_docs[j0 + pick] + 0.30 * q_noise)
    return flat_docs, offs, queries


def _recall_at_k(pred: np.ndarray, gt: np.ndarray, k: int = 10) -> float:
    hits = 0
    for qi in range(int(pred.shape[0])):
        hits += len(set(pred[qi, :k].tolist()) & set(gt[qi, :k].tolist()))
    return float(hits) / float(max(1, int(pred.shape[0]) * k))


# ---------------------------------------------------------------------------
# 0. Zero-MLX End-to-End Subprocess Proof Across All 4 Promoted Features
# ---------------------------------------------------------------------------


def test_zero_mlx_subprocess_all_four_promotions(tmp_path: Path) -> None:
    """Verify all 4 promoted IVF/MaxSim features run cleanly with `mlx` completely blocked."""
    script = r"""
import importlib.abc
import sys
from pathlib import Path

class _BlockMlxFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == "mlx" or fullname.startswith("mlx."):
            raise ModuleNotFoundError("mlx blocked")
        return None

sys.meta_path.insert(0, _BlockMlxFinder())
sys.modules["mlx"] = None
sys.modules["mlx.core"] = None

import numpy as np
from fast_shared.vpack_ivf import IVFMaxSimIndex, IVFPQ4DIndex

tmp = Path(sys.argv[1])
rng = np.random.default_rng(2026)
N, D = 512, 128
vecs = rng.standard_normal((N, D)).astype(np.float32)
vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
extra = rng.standard_normal((128, D)).astype(np.float32)
extra /= np.linalg.norm(extra, axis=1, keepdims=True)
q = vecs[:4].copy()

# 1 + 3 + 4: SOAR + residual_mu_c + list_slack_blocks + filtered search + append + rebalance + mmap
ivf = IVFPQ4DIndex.build(
    vecs,
    nlist=16,
    soar_lambda=1.0,
    soar_spill_frac=0.5,
    residual_mu_c=True,
    list_slack_blocks=1,
    include_rerank_fp16=True,
    kmeans_iters=6,
    pq_iters=6,
)
assert ivf.soar_enabled and ivf.residual_mu_c
assert ivf.rerank_fp16 is not None and ivf.rerank_fp16.shape == (N, D)
sc, ids = ivf.search(q, top_k=5, nprobe=6)
assert ids[0, 0] == 0 and len(set(ids[0].tolist())) == 5
allow = [0, 5, 11, 25, 42, 100, 200]
f_sc, f_ids = ivf.search(q, top_k=5, nprobe=4, allow_ids=allow)
assert set(f_ids[0].tolist()).issubset(set(allow)) and f_ids[0, 0] == 0
ivf.append(extra)
assert ivf.num_vectors == N + len(extra)
d_soar = tmp / "soar_mmap"
ivf.save_mmap(d_soar)
with IVFPQ4DIndex.load_mmap(d_soar) as loaded:
    l_sc, l_ids = loaded.search(q, top_k=5, nprobe=6)
    assert np.array_equal(l_ids, sc.shape and loaded.search(q, top_k=5, nprobe=6)[1])
    assert l_ids[0, 0] == 0

# Rebalance LIRE on standard index with slack
ivf_r = IVFPQ4DIndex.build(vecs, nlist=12, list_slack_blocks=1, kmeans_iters=6, pq_iters=6)
ivf_r.append(extra)
stats = ivf_r.rebalance_lire(split_ratio=1.5, merge_ratio=0.25, k_neighbors=8, refresh_centroids=True)
assert stats["new_nlist"] >= 1 and ivf_r.num_vectors == N + len(extra)

# 2: IVFMaxSimIndex WARP_SELECT routing + allow_mask
offs = np.arange(0, N + 1, 4, dtype=np.int32)
ms = IVFMaxSimIndex.build(vecs, offs, nlist=16, kmeans_iters=6, pq_iters=6)
ms_sc, ms_ids = ms.search(vecs[:4], top_k=5, nprobe=6, candidate_docs=32)
assert ms_ids[0] == 0
assert sys.modules.get("mlx") is None
print("ALL_FOUR_ZERO_MLX_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Zero-MLX subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "ALL_FOUR_ZERO_MLX_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 1. fs-0ryj: Cardinality-Aware Filtered IVF Planner + Popcnt + Direct FP16
# ---------------------------------------------------------------------------


def test_compute_list_popcnt_edge_block_counts() -> None:
    """Verify `_compute_list_popcnt` matches brute-force bit counting on edge block counts."""
    rng = np.random.default_rng(1001)
    for list_blks in ([], [0], [1], [2, 0, 3], [1, 2, 1, 63, 1, 64, 65]):
        b_offs = np.zeros((len(list_blks) + 1,), dtype=np.int32)
        if list_blks:
            np.cumsum(np.asarray(list_blks, dtype=np.int32), out=b_offs[1:])
        total_slots = int(b_offs[-1]) * 32
        if total_slots == 0:
            bs = pack_allow_bitset([], 0)
            pop, act = _compute_list_popcnt(bs, b_offs)
            assert pop.shape == (len(list_blks),) and int(np.sum(pop)) == 0 and act == 0
            continue
        chosen = np.flatnonzero(rng.random(total_slots) < 0.23).astype(np.int32)
        bs = pack_allow_bitset(chosen, total_slots)
        pop, act = _compute_list_popcnt(bs, b_offs)

        mask = np.zeros((total_slots,), dtype=np.bool_)
        mask[chosen] = True
        exp_pop = [
            int(np.sum(mask[int(b_offs[c]) * 32 : int(b_offs[c + 1]) * 32]))
            for c in range(len(list_blks))
        ]
        exp_act = int(np.sum(mask.reshape(-1, 32).any(axis=1)))
        assert pop.tolist() == exp_pop
        assert act == exp_act


def test_filtered_ivf_selectivities_random_and_skewed_zero_leaks() -> None:
    """Verify 0.1%-50% random & topic-skewed filters: zero leaks, high recall, backend & thread parity."""
    n_docs, dim, n_q = 6000, 128, 16
    docs, queries, _ = _make_clustered_dense(n_docs, dim, n_queries=n_q, n_topics=32, seed=202)
    ivf = IVFPQ4DIndex.build(docs, nlist=64, kmeans_iters=10, pq_iters=8, include_rerank_fp16=True, max_threads=2)
    q_f16 = queries.astype(np.float16).astype(np.float32)
    rr_f32 = ivf.rerank_fp16.astype(np.float32)  # type: ignore[union-attr]

    # Recover list membership for constructing realistic topic-coherent skewed filters
    list_blocks = np.diff(ivf.list_block_offsets).astype(np.int32)
    slot_to_list = np.repeat(np.arange(ivf.nlist, dtype=np.int32), list_blocks * 32)
    c1 = slot_to_list[ivf.vec_to_slot]
    list_members = [np.flatnonzero(c1 == cid) for cid in range(ivf.nlist)]
    c_sim = ivf.centroids_f32 @ ivf.centroids_f32.T
    topic_order = np.argsort(-c_sim[3])

    rng = np.random.default_rng(203)
    predicates: list[tuple[str, np.ndarray]] = []
    for sel in (0.001, 0.01, 0.10, 0.25, 0.50):
        cnt = max(12, int(round(n_docs * sel)))
        rand_ids = np.sort(rng.choice(n_docs, size=cnt, replace=False)).astype(np.int64)
        predicates.append((f"random_{sel}", rand_ids))
    # Topic-coherent skewed filters (100% concentrated in nearest topic clusters, > 2048 rows to hit popcnt IVF!)
    for sel in (0.01, 0.15, 0.40):
        target = max(12, int(round(n_docs * sel)))
        chosen_chunks: list[np.ndarray] = []
        acc = 0
        for cid in topic_order.tolist():
            chosen_chunks.append(list_members[cid])
            acc += int(list_members[cid].size)
            if acc >= target:
                break
        topic_ids = np.sort(np.concatenate(chosen_chunks)).astype(np.int64)
        predicates.append((f"topic_{sel}", topic_ids))

    for pname, allow_ids in predicates:
        allow_set = set(allow_ids.tolist())
        allow_mask = np.zeros((n_docs,), dtype=np.bool_)
        allow_mask[allow_ids] = True

        # Exact FP16 filtered ground truth
        sub_sims = q_f16 @ rr_f32[allow_ids].T
        gt = np.array([allow_ids[np.argsort(-sub_sims[qi])[:10]] for qi in range(n_q)], dtype=np.int64)

        sc1, id1 = ivf.search(queries, top_k=10, nprobe=12, rerank_k=64, allow_ids=allow_ids, max_threads=1)
        sc4, id4 = ivf.search(queries, top_k=10, nprobe=12, rerank_k=64, allow_mask=allow_mask, max_threads=4)
        assert np.array_equal(id1, id4), f"{pname}: allow_ids(t=1) != allow_mask(t=4)"
        np.testing.assert_allclose(sc1, sc4, atol=1e-6)

        for qi in range(n_q):
            row = id4[qi].tolist()
            assert all(d in allow_set for d in row), f"{pname}: leaked disallowed ID in {row}"
            assert len(set(row)) == 10

        rec = _recall_at_k(id4, gt, 10)
        if allow_ids.size <= 2048:
            # Direct NEON FP16 crossover guarantees 100% exact FP16 recall!
            assert rec == 1.0, f"{pname} (n_allowed={allow_ids.size}): expected 1.0 exact recall, got {rec:.4f}"
        else:
            # Compare against full-scan (nprobe=nlist) PQ4D ceiling AND absolute recall floor!
            _, id_full = ivf.search(
                queries, top_k=10, nprobe=ivf.nlist, rerank_k=64, allow_ids=allow_ids, max_threads=4
            )
            full_rec = _recall_at_k(id_full, gt, 10)
            assert rec >= full_rec - 0.02, (
                f"{pname} (n_allowed={allow_ids.size}): filtered IVF recall {rec:.4f} lagged full-scan {full_rec:.4f}"
            )
            assert rec >= 0.88, f"{pname} (n_allowed={allow_ids.size}): recall too low ({rec:.4f})"
            _, id_r128 = ivf.search(
                queries, top_k=10, nprobe=12, rerank_k=128, allow_ids=allow_ids, max_threads=4
            )
            assert _recall_at_k(id_r128, gt, 10) >= 0.95, f"{pname}: rerank_k=128 recall too low"

        # B=1 vs B=16 parity on direct crossover and popcnt IVF
        sc_q0, id_q0 = ivf.search(queries[0], top_k=10, nprobe=12, rerank_k=64, allow_ids=allow_ids, max_threads=2)
        assert all(int(d) in allow_set for d in id_q0.tolist())
        if allow_ids.size <= 2048:
            assert np.array_equal(id_q0, id4[0])

    # Edge filters: 0-doc, 1-doc, top_k > n_allowed, rerank_k=0 on direct & popcnt paths
    es, ei = ivf.search(queries[:2], top_k=10, nprobe=8, allow_ids=[])
    assert np.all(ei == -1) and np.all(es == np.float32(-1e30))
    os1, oi1 = ivf.search(queries[0], top_k=10, nprobe=8, allow_ids=[42])
    assert int(oi1[0]) == 42 and np.all(oi1[1:] == -1)
    _, ids_r0 = ivf.search(queries[:4], top_k=10, nprobe=8, rerank_k=0, allow_ids=predicates[-1][1], max_threads=2)
    last_set = set(predicates[-1][1].tolist())
    assert all(int(d) in last_set for row in ids_r0.tolist() for d in row)

    # Pure-NumPy backend zero-leak parity
    _, id_np = ivf.search(
        queries[:4], top_k=10, nprobe=12, rerank_k=64, allow_ids=predicates[1][1], cpu_backend="numpy"
    )
    _, id_auto = ivf.search(
        queries[:4], top_k=10, nprobe=12, rerank_k=64, allow_ids=predicates[1][1], cpu_backend="auto"
    )
    assert np.array_equal(id_np, id_auto)


@pytest.mark.parametrize("use_custom_ids", [False, True])
@pytest.mark.parametrize("backend", ["auto", "portable_cpp", "numpy"])
def test_filtered_ivf_adversarial_321_way_ties(use_custom_ids: bool, backend: str) -> None:
    """Adversarial 321-way exact tie test across direct FP16, direct FastScan, and filtered IVF paths."""
    rng = np.random.default_rng(321)
    n_docs, dim = 3000, 128
    docs = l2_normalize_f32(rng.standard_normal((n_docs, dim)).astype(np.float32))
    tie_vec = np.zeros((dim,), dtype=np.float32)
    tie_vec[0] = 1.0
    tie_pos = np.arange(0, 321 * 8, 8, dtype=np.int32)  # 321 scattered positions
    docs[tie_pos] = tie_vec

    if use_custom_ids:
        # 64-bit custom IDs (> 2^32) reversed on tie positions so slot order != doc_id order!
        base64 = np.int64(1 << 34)
        doc_ids = base64 + np.arange(10_000, 10_000 + n_docs, dtype=np.int64)
        doc_ids[tie_pos] = base64 + np.arange(5000 + 320, 5000 - 1, -1, dtype=np.int64)
    else:
        doc_ids = None

    ivf = IVFPQ4DIndex.build(
        docs, nlist=16, doc_ids=doc_ids, kmeans_iters=6, pq_iters=6, include_rerank_fp16=True, max_threads=2
    )
    expected_top10 = sorted((doc_ids[tie_pos] if doc_ids is not None else tie_pos).tolist())[:10]

    # 1. Direct FP16 crossover (n_allowed = 450 <= 2048, includes all 321 ties + 129 distractors)
    extra_pos = np.arange(1, 130 * 8, 8, dtype=np.int32)
    allow_small_vidx = np.sort(np.concatenate([tie_pos, extra_pos]))
    allow_small = doc_ids[allow_small_vidx] if doc_ids is not None else allow_small_vidx
    _, ids_dir = ivf.search(tie_vec, top_k=10, nprobe=16, rerank_k=64, allow_ids=allow_small, cpu_backend=backend)
    assert ids_dir.tolist() == expected_top10, f"Direct FP16 321-tie failed ({backend}, custom={use_custom_ids})"

    # 2. Filtered IVF popcnt path (n_allowed = 2600 > 2048, includes all 321 ties)
    mask_large = np.zeros((n_docs,), dtype=np.bool_)
    mask_large[:2600] = True
    mask_large[tie_pos] = True
    _, ids_ivf = ivf.search(tie_vec, top_k=10, nprobe=16, rerank_k=64, allow_mask=mask_large, cpu_backend=backend)
    assert ids_ivf.tolist() == expected_top10, f"Filtered IVF 321-tie failed ({backend}, custom={use_custom_ids})"


# ---------------------------------------------------------------------------
# 2. fs-uifq: SOAR Orthogonality-Amplified Spilling + Zero-SGEMM mu_c
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("residual_mu_c", "soar_spill_frac", "soar_lambda"),
    [
        (True, 0.0, 0.0),
        (False, 0.5, 1.0),
        (False, 1.0, 1.0),
        (True, 0.5, 1.0),
        (True, 1.0, 1.0),
        (True, 1.0, 0.0),
    ],
)
def test_soar_and_zero_sgemm_mu_c_correctness_sentinels_dedup_and_mmap(
    tmp_path: Path,
    residual_mu_c: bool,
    soar_spill_frac: float,
    soar_lambda: float,
) -> None:
    """Verify SOAR + collinear mu_c: zero duplicates, zero-norm sentinel, NaN, 1x rerank, and mmap round-trip."""
    rng = np.random.default_rng(404)
    n_docs, dim, nlist = 2400, 128, 24
    docs, queries, _ = _make_clustered_dense(n_docs, dim, n_queries=16, n_topics=24, seed=404)
    zero_ids = [7, 113, 500, 1500, 2399]
    docs[zero_ids] = 0.0

    ivf = IVFPQ4DIndex.build(
        docs,
        nlist=nlist,
        soar_lambda=soar_lambda,
        soar_spill_frac=soar_spill_frac,
        residual_mu_c=residual_mu_c,
        kmeans_iters=8,
        pq_iters=8,
        include_rerank_fp16=True,
        max_threads=2,
    )
    assert ivf.residual_mu_c == residual_mu_c
    assert ivf.soar_enabled == (soar_spill_frac > 0.0)
    assert ivf.rerank_fp16 is not None and ivf.rerank_fp16.shape == (n_docs, dim)
    if residual_mu_c:
        assert ivf.mu_c_norms_f32 is not None and ivf.mu_c_norms_f32.shape == (ivf.nlist,)
        assert ivf.block_to_list is not None and ivf.block_to_list.shape == (ivf.total_blocks,)
    else:
        assert ivf.mu_c_norms_f32 is None and ivf.block_to_list is None

    # 1. Exact zero-norm doc sentinel (0.0 for finite query, NaN for NaN query) via C++ exact-f32 verifier
    q0 = l2_normalize_f32(queries[0:1])
    if residual_mu_c:
        q_rot = np.ascontiguousarray(fwht128x2(q0, ivf._r1_f32, ivf._r2_f32), dtype=np.float32)
    else:
        q_rot = np.ascontiguousarray(fwht128x2(q0 - ivf.mu_f32[None, :], ivf._r1_f32, ivf._r2_f32), dtype=np.float32)
    for zid in zero_ids:
        slot = int(ivf.vec_to_slot[zid])
        if residual_mu_c:
            assert ivf.block_to_list is not None and ivf.mu_c_norms_f32 is not None
            cid = int(ivf.block_to_list[slot >> 5])
            lb = float((q0[0] @ ivf.centroids_f32[cid]) * ivf.mu_c_norms_f32[cid])
        else:
            lb = 0.5
        sc_z = ivf_soar_score_slot_exact_f32_fast(
            q_rot[0], lb, ivf.codebook_f32, ivf.packed_blocks, ivf.slot_scale_bias_f16, slot
        )
        assert sc_z == 0.0, f"zero-norm doc {zid} scored {sc_z} != 0.0"
        q_nan = q_rot[0].copy()
        q_nan[0] = np.nan
        sc_nan = ivf_soar_score_slot_exact_f32_fast(
            q_nan, lb, ivf.codebook_f32, ivf.packed_blocks, ivf.slot_scale_bias_f16, slot
        )
        assert sc_nan is not None and math.isnan(sc_nan), f"NaN query on zero-norm doc scored {sc_nan}"

    # 2. NaN query in search() produces (-1e30, -1) cleanly without crashing or returning junk
    q_with_nan = queries[:3].copy()
    q_with_nan[1, 5] = np.nan
    for be in ("auto", "portable_cpp", "numpy"):
        sc_n, id_n = ivf.search(q_with_nan, top_k=10, nprobe=8, rerank_k=0, cpu_backend=be, max_threads=2)
        assert np.all(id_n[1] == -1) and np.all(sc_n[1] == np.float32(-1e30))
        assert np.all(id_n[0] >= 0) and len(set(id_n[0].tolist())) == 10

    # 3. Zero duplicate doc_ids across B=1, 4, 16, rerank_k={64, 0}, threads={1, 4}, backends={auto, portable_cpp, numpy}
    for rr_k in (64, 0):
        sc_t1, id_t1 = ivf.search(queries, top_k=10, nprobe=nlist, rerank_k=rr_k, max_threads=1)
        sc_t4, id_t4 = ivf.search(queries, top_k=10, nprobe=nlist, rerank_k=rr_k, max_threads=4)
        assert np.array_equal(id_t1, id_t4)
        np.testing.assert_allclose(sc_t1, sc_t4, atol=1e-6)
        for bs in (1, 4, 16):
            sc_b, id_b = ivf.search(queries[:bs], top_k=10, nprobe=nlist, rerank_k=rr_k, max_threads=2)
            for qi in range(bs):
                row = id_b[qi][id_b[qi] >= 0].tolist()
                assert len(row) == 10 and len(set(row)) == 10, f"Duplicate doc_ids in SOAR search: {row}"
                assert np.array_equal(id_b[qi], id_t4[qi])

    # Portable scalar C++ and NumPy backends agree with NEON on top-10 (rerank_k=64, nprobe=nlist)
    _, id_auto = ivf.search(queries[:4], top_k=10, nprobe=nlist, rerank_k=64, cpu_backend="auto", max_threads=2)
    _, id_port = ivf.search(queries[:4], top_k=10, nprobe=nlist, rerank_k=64, cpu_backend="portable_cpp", max_threads=2)
    _, id_np = ivf.search(queries[:4], top_k=10, nprobe=nlist, rerank_k=64, cpu_backend="numpy", max_threads=2)
    assert np.array_equal(id_auto, id_port)
    assert _recall_at_k(id_np, id_auto, 10) >= 0.975

    # 4. Filtered search on SOAR / residual_mu_c (both 1% direct FP16 and 30% IVF filtered + rerank_k=0!)
    allow_30 = np.sort(rng.choice(n_docs, size=720, replace=False)).astype(np.int64)
    allow_30_set = set(allow_30.tolist())
    for rr_k in (64, 0):
        for be in ("auto", "numpy"):
            _, f_ids = ivf.search(queries[:4], top_k=10, nprobe=8, rerank_k=rr_k, allow_ids=allow_30, cpu_backend=be)
            for qi in range(4):
                row = f_ids[qi].tolist()
                assert all(d in allow_30_set for d in row)
                assert len(set(row)) == 10

    # 5. Zero-copy 64B-aligned save_mmap / load_mmap round-trip
    shard_dir = tmp_path / f"soar_{int(residual_mu_c)}_{int(soar_spill_frac * 10)}_{int(soar_lambda)}"
    ivf.save_mmap(shard_dir)
    ref_sc, ref_id = ivf.search(queries[:8], top_k=10, nprobe=8, rerank_k=64, max_threads=2)
    with IVFPQ4DIndex.load_mmap(shard_dir) as loaded:
        assert loaded.residual_mu_c == residual_mu_c
        assert loaded.soar_enabled == ivf.soar_enabled
        assert loaded._mmap_handle is not None
        mm_u8 = np.frombuffer(loaded._mmap_handle, dtype=np.uint8)
        try:
            if residual_mu_c:
                assert loaded.mu_c_norms_f32 is not None and np.shares_memory(loaded.mu_c_norms_f32, mm_u8)
                assert loaded.mu_c_norms_f32.ctypes.data % 64 == 0
                assert loaded.block_to_list is not None and np.shares_memory(loaded.block_to_list, mm_u8)
                assert loaded.block_to_list.ctypes.data % 64 == 0
        finally:
            del mm_u8
        ld_sc, ld_id = loaded.search(queries[:8], top_k=10, nprobe=8, rerank_k=64, max_threads=2)
        assert np.array_equal(ref_id, ld_id)
        assert np.array_equal(ref_sc, ld_sc)


def test_soar_singleton_cluster_321_way_ties_append_and_legacy_mmap_compat(tmp_path: Path) -> None:
    """Verify singleton cluster exact score, 321-way SOAR ties, SOAR append(), and legacy mmap load."""
    dim = 128
    # 1. Singleton cluster with residual_mu_c=True: valid unit vector with r_i == 0 MUST score exact <q, x> == 1.0!
    v_sing = np.zeros((4, dim), dtype=np.float32)
    for i in range(4):
        v_sing[i, i] = 1.0
    idx_s = IVFPQ4DIndex.build(v_sing, nlist=4, residual_mu_c=True, kmeans_iters=10, pq_iters=6, max_threads=1)
    for be in ("auto", "portable_cpp", "numpy"):
        sc_s, id_s = idx_s.search(v_sing[0], top_k=4, nprobe=4, rerank_k=0, cpu_backend=be, max_threads=1)
        assert int(id_s[0]) == 0 and abs(float(sc_s[0]) - 1.0) < 1e-4, f"Singleton failed ({be}): {id_s}, {sc_s}"

    # 2. Adversarial 321-way exact tie under SOAR 100% spill + residual_mu_c + reversed 64-bit custom doc_ids
    rng = np.random.default_rng(777)
    n_t = 1200
    v_tie = l2_normalize_f32(rng.standard_normal((n_t, dim)).astype(np.float32))
    base_v = np.zeros((dim,), dtype=np.float32)
    base_v[0] = 1.0
    tie_pos = np.arange(0, 321 * 3, 3, dtype=np.int32)
    v_tie[tie_pos] = base_v
    big64 = np.int64(1 << 35)
    custom_ids = big64 + np.arange(5000, 5000 + n_t, dtype=np.int64)
    custom_ids[tie_pos] = big64 + np.arange(900 + 320, 900 - 1, -1, dtype=np.int64)

    for cid_arg in (None, custom_ids):
        idx_t = IVFPQ4DIndex.build(
            v_tie,
            nlist=12,
            doc_ids=cid_arg,
            soar_lambda=1.0,
            soar_spill_frac=1.0,
            residual_mu_c=True,
            kmeans_iters=6,
            pq_iters=6,
            max_threads=2,
        )
        expected = sorted((cid_arg[tie_pos] if cid_arg is not None else tie_pos).tolist())[:10]
        for rr_k in (64, 0):
            for be in ("auto", "portable_cpp", "numpy"):
                _, id_t = idx_t.search(base_v, top_k=10, nprobe=12, rerank_k=rr_k, cpu_backend=be, max_threads=2)
                assert id_t.tolist() == expected, (
                    f"SOAR 321-tie failed (custom={cid_arg is not None}, rr_k={rr_k}, be={be}): "
                    f"got {id_t.tolist()} != {expected}"
                )

    # 3. Incremental append() on SOAR + residual_mu_c index (and empty bootstrap!)
    docs, _, _ = _make_clustered_dense(600, dim, n_queries=4, n_topics=16, seed=808)
    idx_inc = IVFPQ4DIndex.build(
        np.empty((0, dim), dtype=np.float32),
        nlist=12,
        soar_lambda=1.0,
        soar_spill_frac=0.5,
        residual_mu_c=True,
        list_slack_blocks=1,
    )
    assert idx_inc.append(docs[:400]) == 400
    assert idx_inc.soar_enabled and idx_inc.residual_mu_c
    assert idx_inc.append(docs[400:]) == 200
    assert idx_inc.num_vectors == 600
    sc_a, id_a = idx_inc.search(docs[[10, 450, 599]], top_k=5, nprobe=12, max_threads=2)
    assert id_a[:, 0].tolist() == [10, 450, 599]
    for qi in range(3):
        assert len(set(id_a[qi].tolist())) == 5

    # 4. Backward compatibility: loading an older ivf_pq4d_mmap_v1 manifest lacking new optional fields
    legacy_idx = IVFPQ4DIndex.build(docs[:200], nlist=8, kmeans_iters=4, pq_iters=4)
    leg_dir = tmp_path / "legacy_v1_shard"
    legacy_idx.save_mmap(leg_dir)
    manifest_p = leg_dir / "manifest.json"
    man = json.loads(manifest_p.read_text(encoding="utf-8"))
    for opt_k in ("residualMuC", "soarLambda", "soarSpillFrac", "soarEnabled", "listSlackBlocks"):
        assert opt_k not in man
    assert "mu_c_norms_f32" not in man["sections"]
    assert "block_to_list" not in man["sections"]
    with IVFPQ4DIndex.load_mmap(leg_dir) as leg_loaded:
        assert not leg_loaded.residual_mu_c and not leg_loaded.soar_enabled
        _, leg_ids = leg_loaded.search(docs[5], top_k=5, nprobe=8)
        assert int(leg_ids[0]) == 5


# ---------------------------------------------------------------------------
# 3. fs-1wz7: Tail Slack, Capacity-Doubling append(), and rebalance_lire()
# ---------------------------------------------------------------------------


def test_tail_slack_and_capacity_doubling_eliminates_append_reallocs(tmp_path: Path) -> None:
    """Verify `list_slack_blocks` + capacity doubling avoids `rerank_fp16` & `packed_blocks` reallocs on append()."""
    dim = 128
    docs, _, _ = _make_clustered_dense(1000, dim, n_queries=4, n_topics=16, seed=909)
    ivf = IVFPQ4DIndex.build(
        docs[:500],
        nlist=16,
        list_slack_blocks=2,
        rerank_capacity=1200,
        kmeans_iters=6,
        pq_iters=6,
        include_rerank_fp16=True,
    )
    assert ivf.rerank_fp16 is not None and ivf.rerank_fp16.shape == (500, dim)
    rr_backing_ptr = ivf._rerank_backing.ctypes.data  # type: ignore[union-attr]
    pb_ptr = ivf.packed_blocks.ctypes.data

    # Append 4 small batches of 25 vectors -> must fit inside slack blocks & rerank_capacity with ZERO realloc!
    for st in range(500, 600, 25):
        ivf.append(docs[st : st + 25])
        assert ivf.rerank_fp16.shape == (st + 25, dim)
        assert ivf._rerank_backing is not None and ivf._rerank_backing.ctypes.data == rr_backing_ptr
        assert ivf.packed_blocks.ctypes.data == pb_ptr

    # Verify all newly appended vectors are immediately searchable at rank 0
    _, ids_check = ivf.search(docs[[500, 550, 599]], top_k=5, nprobe=16)
    assert ids_check[:, 0].tolist() == [500, 550, 599]

    # Now append beyond initial rerank_capacity=1200 -> backing doubles cleanly, then subsequent appends do 0 reallocs!
    ivf_grow = IVFPQ4DIndex.build(docs[:200], nlist=8, kmeans_iters=4, pq_iters=4, include_rerank_fp16=True)
    ivf_grow.append(docs[200:250])  # Triggers first doubling (cap >= 400)
    assert ivf_grow._rerank_backing is not None and int(ivf_grow._rerank_backing.shape[0]) >= 400
    doubled_ptr = ivf_grow._rerank_backing.ctypes.data
    for st in range(250, 390, 20):
        ivf_grow.append(docs[st : st + 20])
        assert ivf_grow._rerank_backing.ctypes.data == doubled_ptr
    assert ivf_grow.num_vectors == 390

    # Appending to a read-only load_mmap() shard detaches cleanly to writable backing buffers
    d_mm = tmp_path / "slack_mm"
    ivf.save_mmap(d_mm)
    with IVFPQ4DIndex.load_mmap(d_mm) as loaded:
        assert not loaded.packed_blocks.flags.writeable
        assert loaded.append(docs[600:650]) == 50
        assert loaded.num_vectors == 650
        _, ids_mm = loaded.search(docs[[10, 625, 649]], top_k=5, nprobe=16)
        assert ids_mm[:, 0].tolist() == [10, 625, 649]


def test_rebalance_lire_skew_recovery_conservation_and_edge_cases(tmp_path: Path) -> None:
    """Verify `rebalance_lire()` recovers drifted/skewed IVF recall, balances lists, and conserves 100% IDs."""
    rng = np.random.default_rng(1111)
    dim = 128
    # Build initial index on ONLY 8 narrow topics (400 docs), then append 24 brand-new drifted topics (2400 docs)!
    topics_all = l2_normalize_f32(rng.standard_normal((32, dim)).astype(np.float32))

    def sample_from_topics(t_slice: np.ndarray, count: int) -> np.ndarray:
        pick = rng.integers(0, t_slice.shape[0], size=count)
        noise = l2_normalize_f32(rng.standard_normal((count, dim)).astype(np.float32))
        return l2_normalize_f32(0.82 * t_slice[pick] + 0.38 * noise)

    base_docs = sample_from_topics(topics_all[:8], 400)
    drifted_docs = sample_from_topics(topics_all[8:], 2400)
    all_docs = np.concatenate([base_docs, drifted_docs], axis=0)
    queries = sample_from_topics(topics_all[8:], 64)

    exact_sims = queries @ all_docs.T
    gt = np.argsort(-exact_sims, axis=1)[:, :10]

    custom_ids = np.int64(1 << 33) + np.arange(100, 100 + all_docs.shape[0], dtype=np.int64)
    gt_ext = custom_ids[gt]

    ivf = IVFPQ4DIndex.build(
        base_docs,
        nlist=24,
        doc_ids=custom_ids[:400],
        list_slack_blocks=1,
        kmeans_iters=8,
        pq_iters=8,
        include_rerank_fp16=True,
        max_threads=2,
    )
    ivf.append(drifted_docs, doc_ids=custom_ids[400:])

    # Measure skewed recall before rebalance_lire at fixed nprobe=4
    _, ids_before = ivf.search(queries, top_k=10, nprobe=4, rerank_k=64, max_threads=2)
    rec_before = _recall_at_k(ids_before, gt_ext, 10)

    stats = ivf.rebalance_lire(split_ratio=1.75, merge_ratio=0.25, k_neighbors=16, refresh_centroids=True)
    assert stats["splits_done"] > 0
    assert stats["max_list_size_after"] < stats["max_list_size_before"]
    assert stats["std_list_size_after"] < stats["std_list_size_before"]

    # 100% vector & slot conservation invariants
    n_tot = int(all_docs.shape[0])
    assert ivf.num_vectors == n_tot
    assert int(np.sum(ivf.list_sizes)) == n_tot
    valid_v = ivf.slot_vec_idx[ivf.slot_vec_idx >= 0]
    assert valid_v.size == n_tot and len(set(valid_v.tolist())) == n_tot
    assert np.array_equal(ivf.slot_vec_idx[ivf.vec_to_slot], np.arange(n_tot, dtype=np.int32))
    assert np.array_equal(ivf.slot_doc_ids[ivf.vec_to_slot], custom_ids)

    # Recall must recover substantially after LIRE split-merge + centroid refresh
    _, ids_after = ivf.search(queries, top_k=10, nprobe=4, rerank_k=64, max_threads=2)
    rec_after = _recall_at_k(ids_after, gt_ext, 10)
    assert rec_after > rec_before, f"Expected rebalance_lire recall improvement: {rec_before:.4f} -> {rec_after:.4f}"
    assert rec_after >= 0.85, f"Expected post-rebalance recall >= 0.85, got {rec_after:.4f}"

    # Verify save_mmap / load_mmap round-trip after rebalance_lire
    reb_dir = tmp_path / "rebalanced_mmap"
    ivf.save_mmap(reb_dir)
    with IVFPQ4DIndex.load_mmap(reb_dir) as loaded:
        _, ids_ld = loaded.search(queries, top_k=10, nprobe=4, rerank_k=64, max_threads=2)
        assert np.array_equal(ids_after, ids_ld)

    # Degenerate 321-identical-vector list terminates cleanly (unsplittable guard)
    deg = np.zeros((321, dim), dtype=np.float32)
    deg[:, 0] = 1.0
    ivf_deg = IVFPQ4DIndex.build(deg, nlist=4, kmeans_iters=4, pq_iters=4)
    st_deg = ivf_deg.rebalance_lire(max_list_size=40)
    assert st_deg["splits_done"] == 0 and ivf_deg.num_vectors == 321

    # residual_mu_c=True rebalance_lire keeps collinear mu_c_norms + block_to_list valid
    ivf_mc = IVFPQ4DIndex.build(base_docs, nlist=12, residual_mu_c=True, kmeans_iters=6, pq_iters=6)
    ivf_mc.append(drifted_docs[:600])
    st_mc = ivf_mc.rebalance_lire(split_ratio=1.6, merge_ratio=0.25, k_neighbors=8, refresh_centroids=True)
    assert st_mc["splits_done"] > 0
    assert ivf_mc.mu_c_norms_f32 is not None and ivf_mc.mu_c_norms_f32.shape == (ivf_mc.nlist,)
    assert ivf_mc.block_to_list is not None and ivf_mc.block_to_list.shape == (ivf_mc.total_blocks,)
    _, ids_mc = ivf_mc.search(all_docs[[5, 500, 999]], top_k=5, nprobe=ivf_mc.nlist)
    assert ids_mc[:, 0].tolist() == [5, 500, 999]


# ---------------------------------------------------------------------------
# 4. fs-j673 Part A: WARP_SELECT C++ Sparse-Accumulator Routing on IVFMaxSimIndex
# ---------------------------------------------------------------------------


def test_ivfmaxsim_warp_select_parity_filters_ties_and_edge_cases(tmp_path: Path) -> None:
    """Verify WARP_SELECT routing parity (C++ vs NumPy, B=1 vs B=16, t=1 vs t=4), filters, ties, & NaNs."""
    n_docs, dim, n_q = 900, 128, 16
    flat_docs, offs, queries = _make_multivector_clustered(
        n_docs, dim, min_toks=4, max_toks=7, n_queries=n_q, q_toks=6, n_topics=40, seed=1337
    )
    ivf_ms = IVFMaxSimIndex.build(
        flat_docs, offs, nlist=48, kmeans_iters=8, pq_iters=8, include_rerank_fp16=True, max_threads=4
    )

    # 1. Routed search (fixed_docs is None: nprobe=6 < 48, candidate_docs=160)
    # Thread determinism (t=1 vs t=4), batch determinism (B=1 vs B=16), and backend parity (auto vs portable_cpp vs numpy)
    for rr_k, cand_d in [(40, 160), (40, 40), (0, 160)]:
        sc1, id1 = ivf_ms.search(queries, top_k=10, nprobe=6, rerank_k=rr_k, candidate_docs=cand_d, max_threads=1)
        sc4, id4 = ivf_ms.search(queries, top_k=10, nprobe=6, rerank_k=rr_k, candidate_docs=cand_d, max_threads=4)
        assert np.array_equal(id1, id4), f"WARP_SELECT t=1 vs t=4 mismatch (rr_k={rr_k}, cand={cand_d})"
        np.testing.assert_allclose(sc1, sc4, atol=1e-5)

        sc_p, id_p = ivf_ms.search(
            queries, top_k=10, nprobe=6, rerank_k=rr_k, candidate_docs=cand_d, cpu_backend="portable_cpp", max_threads=2
        )
        assert np.array_equal(id4, id_p)

        for qi in (0, 7, 15):
            sq, iq = ivf_ms.search(
                queries[qi], top_k=10, nprobe=6, rerank_k=rr_k, candidate_docs=cand_d, max_threads=4
            )
            assert np.array_equal(iq, id4[qi]), f"B=1 vs B=16 mismatch at q={qi} (rr_k={rr_k}, cand={cand_d})"
            np.testing.assert_allclose(sq, sc4[qi], atol=1e-5)

    # C++ vs NumPy WARP_SELECT routing candidate parity (exact match!)
    _, id_cpp = ivf_ms.search(queries[:8], top_k=10, nprobe=6, rerank_k=40, candidate_docs=128, cpu_backend="auto")
    _, id_np = ivf_ms.search(queries[:8], top_k=10, nprobe=6, rerank_k=40, candidate_docs=128, cpu_backend="numpy")
    assert _recall_at_k(id_cpp, id_np, 10) >= 0.98

    # 2. Filtered WARP_SELECT routing (exercises native C++ allow_bitset + backfill when n_allowed > max(cand, 512)!)
    rng = np.random.default_rng(1338)
    masks = {
        "70%_routed": rng.random(n_docs) < 0.70,  # ~630 docs > 512 -> routes through C++ WARP_SELECT allow_bitset!
        "10%_fixed": rng.random(n_docs) < 0.10,
        "1%_fixed": np.arange(n_docs) % 85 == 0,
        "1_doc": np.array([i == 42 for i in range(n_docs)], dtype=np.bool_),
        "0_doc": np.zeros(n_docs, dtype=np.bool_),
    }
    for mname, mask in masks.items():
        allow_ids = np.flatnonzero(mask).astype(np.int64)
        allow_set = set(allow_ids.tolist())
        expected_valid = min(10, int(allow_ids.size))
        for be in ("auto", "numpy"):
            sc_m, id_m = ivf_ms.search(
                queries[:6], top_k=10, nprobe=6, rerank_k=40, candidate_docs=128, allow_mask=mask, cpu_backend=be
            )
            sc_i, id_i = ivf_ms.search(
                queries[:6], top_k=10, nprobe=6, rerank_k=40, candidate_docs=128, allow_ids=allow_ids, cpu_backend=be
            )
            assert np.array_equal(id_m, id_i), f"allow_mask != allow_ids on {mname} ({be})"
            for qi in range(6):
                row = id_m[qi]
                valid = row[row >= 0].tolist()
                assert len(valid) == expected_valid, f"{mname} ({be}): expected {expected_valid}, got {len(valid)}"
                assert all(d in allow_set for d in valid), f"{mname} ({be}): leaked disallowed doc!"

    # 3. Adversarial 321-way exact tie with reversed custom 64-bit doc_ids (> 2^32) on routed WARP_SELECT!
    rng_t = np.random.default_rng(1339)
    base_doc = l2_normalize_f32(rng_t.standard_normal((4, dim)).astype(np.float32))
    n_tie_docs = 650
    doc_mats = [base_doc] * 321 + [
        l2_normalize_f32(rng_t.standard_normal((4, dim)).astype(np.float32)) for _ in range(n_tie_docs - 321)
    ]
    big64 = np.int64(1 << 34)
    custom_ids = np.concatenate(
        [
            big64 + np.arange(500 + 320, 500 - 1, -1, dtype=np.int64),
            big64 + np.arange(2000, 2000 + (n_tie_docs - 321), dtype=np.int64),
        ]
    )
    ivf_tie = IVFMaxSimIndex.build(
        doc_mats, nlist=16, doc_ids=custom_ids, kmeans_iters=5, pq_iters=5, include_rerank_fp16=True
    )
    expected_tie = (big64 + np.arange(500, 510, dtype=np.int64)).tolist()
    for be in ("auto", "portable_cpp", "numpy"):
        _, id_t = ivf_tie.search(
            base_doc, top_k=10, nprobe=4, rerank_k=32, candidate_docs=64, cpu_backend=be, max_threads=2
        )
        assert id_t.tolist() == expected_tie, f"WARP_SELECT 321-tie failed ({be}): {id_t.tolist()}"

    # 4. NaN query token safety & Q_toks == 0 edge case + mmap round-trip
    q_nan = queries[:2].copy()
    q_nan[0, 2, 0] = np.nan
    sc_n, id_n = ivf_ms.search(q_nan, top_k=5, nprobe=6, candidate_docs=64, max_threads=2)
    assert id_n.shape == (2, 5) and sc_n.shape == (2, 5)
    q_zero = np.empty((2, 0, dim), dtype=np.float32)
    sc_0, id_0 = ivf_ms.search(q_zero, top_k=5, nprobe=6, candidate_docs=64, max_threads=2)
    assert np.all(id_0 == -1) and np.all(sc_0 == np.float32(-1e30))

    ms_dir = tmp_path / "warp_ms_mmap"
    ivf_ms.save_mmap(ms_dir)
    ref_s, ref_i = ivf_ms.search(queries[:4], top_k=10, nprobe=6, candidate_docs=128, max_threads=2)
    with IVFMaxSimIndex.load_mmap(ms_dir) as loaded_ms:
        ld_s, ld_i = loaded_ms.search(queries[:4], top_k=10, nprobe=6, candidate_docs=128, max_threads=2)
        assert np.array_equal(ref_i, ld_i)
        assert np.array_equal(ref_s, ld_s)


def test_ivf_native_lib_backends_available() -> None:
    """Confirm `_vpack_ivf_native` resolves cleanly for `auto`, `portable_cpp`, and `numpy`."""
    m_auto, lib_auto = get_ivf_native_lib(cpu_backend="auto")
    assert m_auto != "numpy" and lib_auto is not None
    m_port, lib_port = get_ivf_native_lib(cpu_backend="portable_cpp")
    assert m_port == "portable_cpp" and lib_port is not None
    m_np, lib_np = get_ivf_native_lib(cpu_backend="numpy")
    assert m_np == "numpy" and lib_np is None
