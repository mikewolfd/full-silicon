"""Adversarial pure-CPU regression tests for Track A1 search correctness fixes.

Covers all 4 Track A1 bugs without requiring Metal GPU or MLX:
  1. `fs-rtmi` Part A: `StaticLutExpander.expand` never evicts original query terms.
  2. `fs-rtmi` Part B: PQ4D `band_quic` post-rescore winner validation (11-doc K=10 counterexample).
  3. `fs-rtmi` Part C: Metal IVF saturated-partition shortlist certification & overflow rescan.
  4. `fs-yme4` Part B: `pq4d_c16_dense_mma_topk_metal` canonical u64 chunk-merge tie determinism.
"""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import pytest

from fast_search.backends.cpu import pack_pq4d_c16_fastscan_blocks, pq4d_c16_topk_dense_fastscan
import fast_search.backends.ivf_metal as ivf_metal_mod
from fast_search.backends.ivf_metal import (
    _INVALID_U32,
    MetalIVFIndex,
    _collect_ivf_group_positions,
    _find_saturated_ivf_groups,
    _pack_ivf_keys_u64,
    certify_and_recover_ivf_shortlist,
)
import fast_search.codecs.pq4d as pq4d_mod
from fast_search.codecs.pq4d import (
    _pq4d_float32_to_ord32_desc_np,
    _pq4d_select_topk_desc_asc_id_np,
    pq4d_c16_dense_mma_topk_metal,
)
from fast_search.sparse import _canonicalize_terms
from fast_search.sparse_v2 import StaticLutExpander, is_exact_identifier_query


# ---------------------------------------------------------------------------
# Minimal Pure-NumPy Duck-Typed MLX Adapter (zero MLX import, CPU-only)
# ---------------------------------------------------------------------------


class _FakeMxArray:
    """Minimal NumPy-backed stand-in exercising MLX array expressions in pure-CPU tests."""

    def __init__(self, data: np.ndarray) -> None:
        self._arr = np.asarray(data)

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(int(d) for d in self._arr.shape)

    @property
    def dtype(self) -> np.dtype:
        return self._arr.dtype

    @property
    def ndim(self) -> int:
        return self._arr.ndim

    @property
    def T(self) -> _FakeMxArray:
        return _FakeMxArray(self._arr.T)

    def astype(self, dt: Any) -> _FakeMxArray:
        return _FakeMxArray(self._arr.astype(dt))

    def view(self, dt: Any) -> _FakeMxArray:
        return _FakeMxArray(np.ascontiguousarray(self._arr).view(dt))

    def reshape(self, *shape: Any) -> _FakeMxArray:
        if len(shape) == 1 and isinstance(shape[0], tuple):
            return _FakeMxArray(self._arr.reshape(shape[0]))
        return _FakeMxArray(self._arr.reshape(*shape))

    def __getitem__(self, item: Any) -> _FakeMxArray:
        return _FakeMxArray(self._arr[item])

    def __array__(self, dtype: Any = None, copy: bool | None = None) -> np.ndarray:
        return np.array(self._arr, dtype=dtype, copy=bool(copy)) if copy is not None else np.asarray(self._arr, dtype=dtype)

    def __bool__(self) -> bool:
        return bool(self._arr)

    @staticmethod
    def _raw(x: Any) -> Any:
        return x._arr if isinstance(x, _FakeMxArray) else x

    def __add__(self, o: Any) -> _FakeMxArray:
        return _FakeMxArray(self._arr + self._raw(o))

    def __and__(self, o: Any) -> _FakeMxArray:
        return _FakeMxArray(np.bitwise_and(self._arr, self._raw(o)))

    def __or__(self, o: Any) -> _FakeMxArray:
        return _FakeMxArray(np.bitwise_or(self._arr, self._raw(o)))

    def __xor__(self, o: Any) -> _FakeMxArray:
        return _FakeMxArray(np.bitwise_xor(self._arr, self._raw(o)))

    def __lshift__(self, o: Any) -> _FakeMxArray:
        return _FakeMxArray(np.left_shift(self._arr, self._raw(o)))

    def __gt__(self, o: Any) -> _FakeMxArray:
        return _FakeMxArray(self._arr > self._raw(o))

    def __ge__(self, o: Any) -> _FakeMxArray:
        return _FakeMxArray(self._arr >= self._raw(o))

    def __eq__(self, o: Any) -> _FakeMxArray:  # type: ignore[override]
        return _FakeMxArray(self._arr == self._raw(o))

    def __ne__(self, o: Any) -> _FakeMxArray:  # type: ignore[override]
        return _FakeMxArray(self._arr != self._raw(o))


class _FakeMx:
    float16 = np.float16
    float32 = np.float32
    int32 = np.int32
    uint32 = np.uint32
    uint64 = np.uint64

    @staticmethod
    def _u(x: Any) -> np.ndarray:
        return x._arr if isinstance(x, _FakeMxArray) else np.asarray(x)

    @classmethod
    def array(cls, data: Any, dtype: Any = None) -> _FakeMxArray:
        return _FakeMxArray(np.array(cls._u(data), dtype=dtype))

    @classmethod
    def zeros(cls, shape: tuple[int, ...], dtype: Any = np.float32) -> _FakeMxArray:
        return _FakeMxArray(np.zeros(shape, dtype=dtype))

    @classmethod
    def zeros_like(cls, x: Any) -> _FakeMxArray:
        return _FakeMxArray(np.zeros_like(cls._u(x)))

    @classmethod
    def arange(cls, *args: Any, dtype: Any = None) -> _FakeMxArray:
        return _FakeMxArray(np.arange(*args, dtype=dtype))

    @classmethod
    def contiguous(cls, x: Any) -> _FakeMxArray:
        return _FakeMxArray(np.ascontiguousarray(cls._u(x)))

    @classmethod
    def broadcast_to(cls, x: Any, shape: tuple[int, ...]) -> _FakeMxArray:
        return _FakeMxArray(np.broadcast_to(cls._u(x), shape).copy())

    @classmethod
    def matmul(cls, a: Any, b: Any) -> _FakeMxArray:
        return _FakeMxArray(cls._u(a).astype(np.float32) @ cls._u(b).astype(np.float32))

    @classmethod
    def isnan(cls, x: Any) -> _FakeMxArray:
        return _FakeMxArray(np.isnan(cls._u(x)))

    @classmethod
    def where(cls, cond: Any, a: Any, b: Any) -> _FakeMxArray:
        return _FakeMxArray(np.where(cls._u(cond), cls._u(a), cls._u(b)))

    @classmethod
    def concatenate(cls, seq: list[Any], axis: int = -1) -> _FakeMxArray:
        return _FakeMxArray(np.concatenate([cls._u(x) for x in seq], axis=axis))

    @classmethod
    def argpartition(cls, x: Any, kth: int, axis: int = -1) -> _FakeMxArray:
        arr = cls._u(x)
        eff_kth = kth if kth >= 0 else arr.shape[axis] + kth
        return _FakeMxArray(np.argpartition(arr, kth=eff_kth, axis=axis))

    @classmethod
    def argsort(cls, x: Any, axis: int = -1) -> _FakeMxArray:
        return _FakeMxArray(np.argsort(cls._u(x), axis=axis, kind="mergesort"))

    @classmethod
    def take_along_axis(cls, x: Any, idx: Any, axis: int = -1) -> _FakeMxArray:
        return _FakeMxArray(np.take_along_axis(cls._u(x), cls._u(idx), axis=axis))

    @classmethod
    def min(cls, x: Any, axis: int = -1, keepdims: bool = False) -> _FakeMxArray:
        return _FakeMxArray(np.min(cls._u(x), axis=axis, keepdims=keepdims))

    @classmethod
    def any(cls, x: Any) -> _FakeMxArray:
        return _FakeMxArray(np.array(bool(np.any(cls._u(x)))))

    @staticmethod
    def eval(*_args: Any) -> None:
        return None


# ---------------------------------------------------------------------------
# 1. `fs-rtmi` Part A — `StaticLutExpander.expand` Original-Term Eviction
# ---------------------------------------------------------------------------


def test_static_lut_expander_never_evicts_original_terms_gt_64(tmp_path: Path) -> None:
    """Reproduce the >64-term uniform-weight eviction bug (NanoArguAna -20.6 pp) and verify fix."""
    vocab_size = 128
    term_df = np.full(vocab_size, 5, dtype=np.uint32)
    # Source term 0 emits high-weight candidate expansions 100, 101, 102, 103.
    lut = StaticLutExpander.from_mapping(
        {0: [(100, 5.0), (101, 4.0), (102, 3.0), (103, 2.0)]},
        vocab_size=vocab_size,
        num_docs=1000,
        term_df=term_df,
        w_orig=0.70,
        max_exp_terms=8,
    )
    # Roundtrip through FSLUT001 binary container too.
    lut_path = lut.save(tmp_path / "no_evict.fslut")
    lut = StaticLutExpander.open(lut_path)

    # 80 uniform-weight original query terms: IDs 0..63 (low-ID tokens) + 64..79 (high-IDF content terms).
    base_80 = [(tid, 1.0) for tid in range(80)]
    # Baseline pre-truncation (`_canonicalize_terms(..., max_terms=64)`) dropped all 16 high-ID terms!
    buggy_baseline = _canonicalize_terms(base_80, vocab_size=vocab_size, max_terms=64)
    assert len(buggy_baseline) == 64
    assert {tid for tid, _ in buggy_baseline}.isdisjoint(set(range(64, 80)))

    # Fixed `expand` with default `max_terms=64` MUST preserve 100% of original `(tid, weight)` pairs!
    out_default = lut.expand("long argumentation prose query with many clauses", base_80)
    assert out_default == base_80

    # Long exact-identifier query (>64 terms, mixed weights) MUST preserve canonical `(tid, weight)` verbatim!
    long_id_q = " ".join(f"RFC-{1000 + i}" for i in range(40))
    assert is_exact_identifier_query(long_id_q)
    base_id_80 = [(tid, round(0.25 + 0.01 * tid, 4)) for tid in range(80)]
    out_id = lut.expand(long_id_q, base_id_80)
    assert out_id == base_id_80

    # Unbounded `max_terms=None` preserves all 80 originals AND appends top-weighted expansions.
    out_unbounded = lut.expand("long argumentation prose query with many clauses", base_80, max_terms=None)
    out_unbounded_map = dict(out_unbounded)
    for tid, w in base_80:
        assert out_unbounded_map[tid] == w
    assert set(out_unbounded_map.keys()) == set(range(80)) | {100, 101, 102, 103}

    # Tight `max_terms`: low-weight originals NEVER evicted in favor of higher-weight expansions.
    low_orig = [(0, 0.05), (1, 0.02), (2, 0.01)]
    out_budget_4 = lut.expand("bond yield", low_orig, max_terms=4)
    assert [tid for tid, _ in out_budget_4] == [0, 1, 2, 100]
    assert out_budget_4[:3] == low_orig

    # Even `max_terms < len(orig)` or `max_terms == 0` preserves ALL original query terms verbatim!
    assert lut.expand("bond yield", low_orig, max_terms=2) == low_orig
    assert lut.expand("bond yield", low_orig, max_terms=1) == low_orig
    assert lut.expand("bond yield", low_orig, max_terms=0) == low_orig

    # Negative or boolean `max_terms` rejected fail-closed.
    with pytest.raises(ValueError, match="max_terms"):
        lut.expand("bond yield", low_orig, max_terms=-1)
    with pytest.raises(ValueError, match="max_terms"):
        lut.expand("bond yield", low_orig, max_terms=True)


# ---------------------------------------------------------------------------
# 2. `fs-rtmi` Part B — PQ4D Post-Rescore Winner Validation Counterexample
# ---------------------------------------------------------------------------


def test_pq4d_11doc_k10_counterexample_parity_cpu() -> None:
    """Confirm CPU `pq4d_c16_topk_dense_fastscan` matches Rust `vpack-core` on the 11-doc K=10 fixture."""
    n, g, dim, k = 11, 64, 256, 10
    book = np.zeros((16, 4), dtype=np.float32)
    book[0, 0] = 0.0
    book[1, 0] = 0.625  # rounds to u8=1 (+0.375/group)
    book[2, 0] = 1.0
    book[3, 0] = 63.0   # lut_scale = 1.0 exactly

    nibbles = np.zeros((n, g), dtype=np.uint8)
    nibbles[:8, :] = 2
    nibbles[8, :48] = 1   # approx=48, exact=30
    nibbles[9, :32] = 2   # approx=32, exact=32
    nibbles[10, :31] = 2  # approx=31, exact=31
    raw_u8 = (nibbles[:, 0::2] & np.uint8(0x0F)) | ((nibbles[:, 1::2] & np.uint8(0x0F)) << np.uint8(4))
    codes = np.ascontiguousarray(raw_u8, dtype=np.uint8).view(np.uint32).reshape(n, g // 8)
    blocks = pack_pq4d_c16_fastscan_blocks(codes)
    sb = np.column_stack((np.ones(n, dtype=np.float16), np.zeros(n, dtype=np.float16)))
    q = np.zeros((1, dim), dtype=np.float32)
    q[0, 0::4] = 1.0
    q_const = np.zeros((1,), dtype=np.float32)

    band_ids, band_sc = pq4d_c16_topk_dense_fastscan(
        q,
        q_const,
        book,
        blocks,
        sb,
        num_vectors=n,
        k=k,
        raw_codes=codes,
        lut_bits=6,
        polish_extra=1,
        max_threads=1,
        band_z=3.5,
        band_exact_top_scores=True,
    )
    assert band_ids[0].tolist() == [0, 1, 2, 3, 4, 5, 6, 7, 9, 10]
    assert band_sc[0].tolist() == [64.0] * 8 + [32.0, 31.0]


# ---------------------------------------------------------------------------
# 3. `fs-rtmi` Part C — Metal IVF Saturated-Partition Shortlist Overflow Rescan
# ---------------------------------------------------------------------------


def _simulate_subwarp_local_topk(
    list_offsets: np.ndarray,
    probed_lists: np.ndarray,
    all_scores: np.ndarray,
    all_doc_ids: np.ndarray,
    *,
    n_groups: int,
    m_per_subwarp: int,
    radial: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact CPU mirror of the fused Metal IVF per-subwarp register Top-M kernel."""
    q_n = int(probed_lists.shape[0])
    n_raw = n_groups * m_per_subwarp
    out_k = np.zeros((q_n, n_raw), dtype=np.uint64)
    out_s = np.full((q_n, n_raw), np.float32(-1e30), dtype=np.float32)
    out_i = np.full((q_n, n_raw), np.uint32(_INVALID_U32), dtype=np.uint32)
    for qi in range(q_n):
        for g in range(n_groups):
            pos, _ = _collect_ivf_group_positions(
                probed_lists[qi], list_offsets, g, n_groups, radial=radial
            )
            if pos.size == 0:
                continue
            scs = all_scores[qi, pos].astype(np.float32)
            dids = all_doc_ids[pos].astype(np.uint32)
            keys = _pack_ivf_keys_u64(scs, dids)
            take = min(m_per_subwarp, int(pos.size))
            order = np.argsort(~keys, kind="mergesort")[:take]
            base = g * m_per_subwarp
            out_k[qi, base : base + take] = keys[order]
            out_s[qi, base : base + take] = scs[order]
            out_i[qi, base : base + take] = dids[order]
    return out_k, out_s, out_i


def _exhaustive_probed_topk(
    list_offsets: np.ndarray,
    probed_lists: np.ndarray,
    all_scores: np.ndarray,
    all_doc_ids: np.ndarray,
    *,
    stage1_k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Ground-truth exhaustive Stage-1 Top-K over every vector in the probed lists."""
    q_n = int(probed_lists.shape[0])
    gt_i = np.full((q_n, stage1_k), np.uint32(_INVALID_U32), dtype=np.uint32)
    gt_s = np.full((q_n, stage1_k), np.float32(-1e30), dtype=np.float32)
    for qi in range(q_n):
        chunks = [
            np.arange(int(list_offsets[int(lid)]), int(list_offsets[int(lid) + 1]), dtype=np.int64)
            for lid in probed_lists[qi]
            if int(list_offsets[int(lid) + 1]) > int(list_offsets[int(lid)])
        ]
        if not chunks:
            continue
        pos = np.concatenate(chunks)
        scs = all_scores[qi, pos].astype(np.float32)
        dids = all_doc_ids[pos].astype(np.uint32)
        keys = _pack_ivf_keys_u64(scs, dids)
        take = min(stage1_k, int(pos.size))
        order = np.argsort(~keys, kind="mergesort")[:take]
        gt_i[qi, :take] = dids[order]
        gt_s[qi, :take] = scs[order]
    return gt_i, gt_s


@pytest.mark.parametrize("radial", [False, True])
@pytest.mark.parametrize(("m_sw", "n_colliding"), [(4, 5), (4, 9), (8, 9)])
def test_ivf_saturated_partition_overflow_recovers_all_dropped_winners(
    radial: bool, m_sw: int, n_colliding: int
) -> None:
    """Adversarial stride collisions: prove raw local top-M drops winners and recovery rescans ONLY saturated groups."""
    rng = np.random.default_rng(2026 + (100 if radial else 0) + m_sw * 10 + n_colliding)
    n_groups = 16
    stage1_k = 16
    # Mix empty list, singleton list, skewed big list, and medium lists.
    list_sizes = np.array([0, 1, 2, 160, 0, 75, 48, 19], dtype=np.int32)
    list_offsets = np.zeros(list_sizes.size + 1, dtype=np.int32)
    np.cumsum(list_sizes, out=list_offsets[1:])
    n_vecs = int(list_offsets[-1])
    doc_ids = rng.permutation(n_vecs).astype(np.uint32)

    # 3 queries:
    # q=0: adversarial collision placing `n_colliding > m_sw` true winners all into group 3!
    # q=1: equal-score ties spanning the top-K boundary inside group 5 (exact ascending doc_id tie-break!)
    # q=2: clean non-saturated query (winners spread across distinct groups -> 0 groups rescored!)
    probed = np.array(
        [
            [0, 1, 2, 3, 4, 5],
            [1, 3, 5, 6, 7, 0],
            [3, 5, 6, 7, 2, 1],
        ],
        dtype=np.uint32,
    )
    scores = rng.uniform(-0.5, 0.2, size=(3, n_vecs)).astype(np.float32)

    # q=0: inject `n_colliding` top winners all in subwarp group 3.
    g3_pos, _ = _collect_ivf_group_positions(probed[0], list_offsets, 3, n_groups, radial=radial)
    assert g3_pos.size >= n_colliding + 2
    for rank_i in range(n_colliding):
        scores[0, g3_pos[rank_i]] = np.float32(10.0 - 0.1 * rank_i)
    # Also put a few winners in other groups (strictly fewer than m_sw per group).
    for other_g in (0, 1, 2):
        og_pos, _ = _collect_ivf_group_positions(probed[0], list_offsets, other_g, n_groups, radial=radial)
        scores[0, og_pos[0]] = np.float32(5.0 - 0.1 * other_g)

    # q=1: inject `m_sw + 3` exact-score ties all in group 5 + boundary ties in group 6.
    g5_pos, _ = _collect_ivf_group_positions(probed[1], list_offsets, 5, n_groups, radial=radial)
    g6_pos, _ = _collect_ivf_group_positions(probed[1], list_offsets, 6, n_groups, radial=radial)
    scores[1, g5_pos[: m_sw + 3]] = np.float32(3.5)
    scores[1, g6_pos[:2]] = np.float32(3.5)

    # q=2: place 12 winners across 12 distinct groups (max 1 winner/group < m_sw -> zero saturation!).
    for g in range(12):
        gp, _ = _collect_ivf_group_positions(probed[2], list_offsets, g, n_groups, radial=radial)
        scores[2, gp[0]] = np.float32(8.0 - 0.1 * g)

    raw_k, raw_s, raw_i = _simulate_subwarp_local_topk(
        list_offsets, probed, scores, doc_ids, n_groups=n_groups, m_per_subwarp=m_sw, radial=radial
    )
    gt_i, gt_s = _exhaustive_probed_topk(list_offsets, probed, scores, doc_ids, stage1_k=stage1_k)

    # Confirm baseline unrecovered local Top-M DROPS at least `n_colliding - m_sw` winners on q=0!
    raw_top0 = raw_i[0, np.argsort(~raw_k[0])[:stage1_k]]
    missing_baseline = set(gt_i[0].tolist()) - set(raw_top0.tolist())
    assert len(missing_baseline) >= n_colliding - m_sw

    # Verify saturated mask flags group 3 on q=0, group 5 on q=1, and ZERO groups on q=2!
    sat_mask = _find_saturated_ivf_groups(raw_k, m_sw, stage1_k)
    assert bool(sat_mask[0, 3]) is True
    assert bool(sat_mask[1, 5]) is True
    assert not bool(sat_mask[2].any())

    rescored_calls: list[tuple[int, int]] = []

    def _rescore(qi: int, g: int) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        pos, _ = _collect_ivf_group_positions(probed[qi], list_offsets, g, n_groups, radial=radial)
        if pos.size <= m_sw:
            return None
        rescored_calls.append((qi, g))
        s = scores[qi, pos]
        d = doc_ids[pos]
        return _pack_ivf_keys_u64(s, d), s, d

    rec_i, rec_s, stats = certify_and_recover_ivf_shortlist(
        raw_k, raw_s, raw_i, m_per_subwarp=m_sw, stage1_k=stage1_k, rescore_group_fn=_rescore
    )

    # Exact bit-for-bit parity with exhaustive probed scan across ALL 3 queries (0 misses, 0 dups)!
    np.testing.assert_array_equal(rec_i, gt_i)
    np.testing.assert_array_equal(rec_s.view(np.uint32), gt_s.view(np.uint32))
    for qi in range(3):
        valid_ids = rec_i[qi][rec_i[qi] != np.uint32(_INVALID_U32)]
        assert valid_ids.size == np.unique(valid_ids).size
    # Non-saturated q=2 was NEVER rescored, and only saturated groups were rescored!
    assert all(qi != 2 for qi, _ in rescored_calls)
    assert stats["rescored_groups"] == len(rescored_calls)
    assert stats["rescored_groups"] < 3 * n_groups
    assert stats["queries_recovered"] == 2


def test_ivf_shortlist_recovery_edges_small_groups_and_ncand_le_k() -> None:
    """Verify `n_cand_raw <= stage1_k` overflow detection and `|P_g| <= M` zero-rescore skip."""
    # 4 groups, M=2 -> n_cand_raw=8 == stage1_k=8!
    # Group 0 has 4 rows (overflowed!), Group 1 has exactly 2 rows (|P_g| == M -> returns None),
    # Group 2 has 1 row (unfilled slot -> NOT saturated), Group 3 is empty (NOT saturated).
    list_offsets = np.array([0, 7], dtype=np.int32)
    probed = np.array([[0]], dtype=np.uint32)
    # Assign rows to groups with stride 4:
    # g=0 -> pos [0, 4] (only 2 rows here, let's use 13 rows so g=0 has 4 rows [0,4,8,12],
    # g=1 has 3 rows [1,5,9], g=2 has 3 rows, wait — control sizes directly with 2 lists!):
    # List 0 len=4 (pos 0,1,2,3 -> g=0,1,2,3), List 1 len=1 (pos 4 -> g=0), List 2 len=1 (pos 5 -> g=0),
    # List 3 len=1 (pos 6 -> g=0), List 4 len=2 (pos 7,8 -> g=0,1):
    # non-radial (per-list reset): g=0 visits [0, 4, 5, 6, 7] (5 rows > M=2!), g=1 visits [1, 8] (2 rows == M!),
    # g=2 visits [2] (1 row < M), g=3 visits [3] (1 row < M).
    list_offsets = np.array([0, 4, 5, 6, 7, 9], dtype=np.int32)
    probed = np.array([[0, 1, 2, 3, 4]], dtype=np.uint32)
    doc_ids = np.arange(9, dtype=np.uint32)
    scores = np.array([[5.0, 4.0, 3.0, 2.0, 4.9, 4.8, 4.7, 4.6, 3.9]], dtype=np.float32)

    raw_k, raw_s, raw_i = _simulate_subwarp_local_topk(
        list_offsets, probed, scores, doc_ids, n_groups=4, m_per_subwarp=2, radial=False
    )
    gt_i, gt_s = _exhaustive_probed_topk(list_offsets, probed, scores, doc_ids, stage1_k=8)

    sat_mask = _find_saturated_ivf_groups(raw_k, m_per_subwarp=2, stage1_k=8)
    assert sat_mask[0].tolist() == [True, True, False, False]

    def _rescore(qi: int, g: int) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        pos, _ = _collect_ivf_group_positions(probed[qi], list_offsets, g, 4, radial=False)
        if pos.size <= 2:
            return None
        s = scores[qi, pos]
        d = doc_ids[pos]
        return _pack_ivf_keys_u64(s, d), s, d

    rec_i, rec_s, stats = certify_and_recover_ivf_shortlist(
        raw_k, raw_s, raw_i, m_per_subwarp=2, stage1_k=8, rescore_group_fn=_rescore
    )
    # Group 1 (|P_1| == 2 == M) returned None and was skipped; only Group 0 was rescored!
    assert stats["saturated_groups"] == 2
    assert stats["rescored_groups"] == 1
    assert stats["rescored_rows"] == 5
    np.testing.assert_array_equal(rec_i, gt_i)
    np.testing.assert_array_equal(rec_s.view(np.uint32), gt_s.view(np.uint32))


@pytest.mark.parametrize("mode", ["pq4d_std", "pq4d_radial", "gw1b"])
def test_metal_ivf_index_rescore_positions_cpu_and_search_recovery(
    mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify `MetalIVFIndex._rescore_stage1_positions_cpu` and `MetalIVFIndex.search` overflow hook on CPU."""
    rng = np.random.default_rng(777)
    dim = 128
    n_words = dim // 32
    n_vecs = 240
    nlist = 4
    list_offsets = np.array([0, 80, 140, 190, 240], dtype=np.int32)
    vec_ids = np.arange(n_vecs, dtype=np.uint32)
    centroids = rng.standard_normal((nlist, dim)).astype(np.float32)
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)
    mu = np.zeros((dim,), dtype=np.float32)
    codebook = rng.standard_normal((16, 4)).astype(np.float32)
    pq_codes = rng.integers(0, 2**32, size=(n_vecs, n_words), dtype=np.uint32)
    pq_sb = np.column_stack(
        (rng.uniform(0.5, 1.5, n_vecs), rng.uniform(-0.3, -0.05, n_vecs))
    ).astype(np.float16)
    pq_sb[0] = (np.float16(0.0), np.float16(4.0 if mode == "pq4d_radial" else 1.0))  # zero-vec sentinel
    gw_bits = rng.integers(0, 2**32, size=(n_vecs, n_words), dtype=np.uint32)
    gw_norms = rng.uniform(0.4, 1.2, n_vecs).astype(np.float16)
    gw_norms[0] = np.float16(-1.0)  # zero-vec sentinel

    idx = MetalIVFIndex(
        dim=dim,
        nlist=nlist,
        fwht_seed=42,
        centroids_f32=centroids,
        mu_f32=mu,
        list_offsets=list_offsets,
        list_vec_idx=vec_ids,
        doc_ids_i64=np.arange(n_vecs, dtype=np.int64),
        identity_doc_ids=True,
        codebook_f32=codebook if mode != "gw1b" else None,
        ivf_pq_codes=pq_codes if mode != "gw1b" else None,
        ivf_pq_sb=pq_sb if mode != "gw1b" else None,
        radial_norms=np.full(nlist, 0.25, dtype=np.float32) if mode == "pq4d_radial" else None,
        ivf_gw_bits=gw_bits if mode == "gw1b" else None,
        ivf_gw_norms=gw_norms if mode == "gw1b" else None,
        rerank_fp16=None,
        default_codec="gw1b_fwht" if mode == "gw1b" else "pq4d_c16",
    )

    # Verify zero-vector sentinel scores exact 0.0 on all 3 Stage-1 modes.
    t_lut = rng.standard_normal((1, dim // 4, 16)).astype(np.float32)
    coarse = np.full((1, nlist), 0.3, dtype=np.float32)
    q_planes = rng.integers(0, 2**32, size=(1, 4, n_words), dtype=np.uint32)
    all_pos = np.arange(n_vecs, dtype=np.int64)
    all_lids = np.repeat(np.arange(nlist, dtype=np.int64), np.diff(list_offsets))
    k_all, sc_all, id_all = idx._rescore_stage1_positions_cpu(
        all_pos,
        all_lids,
        codec="gw1b_fwht" if mode == "gw1b" else "pq4d_c16",
        radial=(mode == "pq4d_radial"),
        t_lut_qi=t_lut[0],
        q_const_qi=0.1,
        coarse_qi=coarse[0],
        q_planes_qi=q_planes[0],
        q_delta_qi=0.2,
    )
    assert float(sc_all[0]) == 0.0
    assert id_all.tolist() == list(range(n_vecs))

    # Exercise `MetalIVFIndex.search` end-to-end with `_FakeMx` where a stubbed fused kernel
    # intentionally saturates group 0 (dropping its 5th..6th winners at M=4), proving `search`
    # invokes `_recover_saturated_queries` and returns exact exhaustive top-k!
    if mode != "pq4d_std":
        return

    fake_mx = _FakeMx()
    monkeypatch.setattr(ivf_metal_mod, "_resolve_use_metal", lambda _u: fake_mx)
    monkeypatch.setattr(
        ivf_metal_mod,
        "_q_center_fwht_rotate_metal",
        lambda q_mx, _mu, _r1, _r2: (q_mx, fake_mx.zeros((q_mx.shape[0],), dtype=np.float32)),
    )
    monkeypatch.setattr(ivf_metal_mod, "_pq4d_build_lut_mlx", lambda _qr, _cb: fake_mx.array(t_lut))

    # Make 6 rows in group 0 (stride=p_split*vecs_per_tg) dominate all other rows!
    # At dim=128 -> n_words=4 -> lanes=4 -> vecs_per_tg=32; nlist=4, n_vecs=240, q_n=1, stage1_k=10:
    # target_cand=512, m_sw=4, p_split=4 -> n_groups=128, but list 0 has 80 rows.
    # Let's make 1 list with 240 rows and inject 6 strong rows at positions 0, 32, 64, 96, 128, 160 (group 0 for n_groups=32)!
    # Even simpler: check the exact `n_groups` and `m_sw` the kernel receives and build exact local Top-M!
    def _fake_pq4d_kern(_dim: int, m_per_subwarp: int = 4, *, radial: bool = False) -> tuple[Any, int]:
        def _call(inputs: list[Any], **_kw: Any) -> tuple[Any, Any, Any]:
            tl_in = np.asarray(inputs[0], dtype=np.float32)
            qc_in = np.asarray(inputs[1], dtype=np.float32)
            probed_in = np.asarray(inputs[2], dtype=np.uint32)
            p_split = int(np.asarray(inputs[7])[0])
            vecs_per_tg = 32
            n_grp = p_split * vecs_per_tg
            cur_lids = np.repeat(np.arange(idx.nlist, dtype=np.int64), np.diff(idx.list_offsets))
            # Compute exact Stage-1 scores for all positions, then simulate local Top-M per group
            _, sc_ex, _ = idx._rescore_stage1_positions_cpu(
                all_pos, cur_lids, codec="pq4d_c16", radial=False, t_lut_qi=tl_in[0], q_const_qi=float(qc_in[0])
            )
            ok, os_, oi = _simulate_subwarp_local_topk(
                idx.list_offsets,
                probed_in,
                sc_ex[None, :],
                vec_ids,
                n_groups=n_grp,
                m_per_subwarp=m_per_subwarp,
                radial=radial,
            )
            return fake_mx.array(ok), fake_mx.array(os_), fake_mx.array(oi)

        return _call, 32

    # Make 10 lists of length 24 so group 0 visits 10 rows (> m_sw=8), forcing overflow on group 0!
    list_offsets_10 = np.arange(0, 241, 24, dtype=np.int32)
    idx.nlist = 10
    idx.list_offsets = list_offsets_10
    idx.centroids_f32 = rng.standard_normal((10, dim)).astype(np.float32)
    idx._mlx_cache.clear()
    # Set huge scale on all 10 group-0 rows (list starts 0, 24, 48, ..., 216) so ALL 10 are top-10 winners!
    g0_rows = list_offsets_10[:-1]
    idx.ivf_pq_sb[g0_rows, 0] = np.float16(50.0)
    idx.ivf_pq_sb[g0_rows, 1] = np.float16(0.0)
    # Make `t_lut` strictly positive so `acc * 50.0` dominates every other vector!
    t_lut[:] = np.float32(1.0)
    monkeypatch.setattr(ivf_metal_mod, "_build_ivf_pq4d_fused_topk_kernel", _fake_pq4d_kern)

    q = np.ones((1, dim), dtype=np.float32)
    got_sc, got_ids = idx.search(q, top_k=10, nprobe=10, codec="pq4d_c16")
    # All 10 group-0 winners MUST be recovered (even though m_sw=8 dropped 2 of them before recovery!).
    assert set(got_ids[0].tolist()) == set(g0_rows.tolist())
    assert np.all(got_sc[0] > 100.0)

    # Also verify Chimera CPU rerank path (`rerank_on_cpu=True`) recovers all 10 before Stage-2 reranking!
    rr_fp16 = np.zeros((n_vecs, dim), dtype=np.float16)
    rr_fp16[g0_rows] = np.float16(1.0 / np.sqrt(dim))
    idx.rerank_fp16 = rr_fp16
    got_rr_sc, got_rr_ids = idx.search(
        q, top_k=10, nprobe=10, rerank_k=10, codec="pq4d_c16", rerank_on_cpu=True
    )
    assert set(got_rr_ids[0].tolist()) == set(g0_rows.tolist())
    assert np.all(got_rr_sc[0] > 0.9)

    # Also verify GPU-rerank path (`rerank_on_cpu=False`) re-reranks recovered saturated queries cleanly!
    monkeypatch.setattr(
        ivf_metal_mod,
        "rerank_dense_fp16_batch_metal",
        lambda q_h, rr_h, ids_u, _d: fake_mx.array(
            np.einsum(
                "qd,qkd->qk",
                np.asarray(q_h, dtype=np.float32),
                np.asarray(rr_h, dtype=np.float32)[np.asarray(ids_u, dtype=np.int64)],
            ).astype(np.float32)
        ),
    )
    got_gpu_rr_sc, got_gpu_rr_ids = idx.search(
        q, top_k=10, nprobe=10, rerank_k=10, codec="pq4d_c16", rerank_on_cpu=False
    )
    assert set(got_gpu_rr_ids[0].tolist()) == set(g0_rows.tolist())
    assert np.all(got_gpu_rr_sc[0] > 0.9)


# ---------------------------------------------------------------------------
# 4. `fs-yme4` Part B — `pq4d.py` Chunk-Merge Canonical u64 Tie Determinism
# ---------------------------------------------------------------------------


def test_pq4d_ord32_desc_strict_ieee754_monotonicity() -> None:
    """Verify `_pq4d_float32_to_ord32_desc_np` handles +/-inf, +/-0.0, subnormals, negatives, and NaN."""
    min_sub = np.nextafter(np.float32(0.0), np.float32(1.0))
    vals = np.array(
        [
            np.float32("inf"),
            np.float32(1e38),
            np.float32(2.0),
            np.float32(1.0),
            np.float32(1e-30),
            min_sub,
            np.float32(0.0),
            np.float32(-0.0),
            -min_sub,
            np.float32(-1e-30),
            np.float32(-1.0),
            np.float32(-2.0),
            np.float32(-1e38),
            np.float32("-inf"),
            np.float32("nan"),
            -np.float32("nan"),
        ],
        dtype=np.float32,
    )
    ords = _pq4d_float32_to_ord32_desc_np(vals)
    # +0.0 and -0.0 MUST map identically (0x7FFFFFFF), strictly between +min_sub and -min_sub!
    assert int(ords[6]) == int(ords[7]) == 0x7FFFFFFF
    # +NaN and -NaN MUST map to 0xFFFFFFFF (strictly worse than -inf).
    assert int(ords[14]) == int(ords[15]) == 0xFFFFFFFF
    assert int(ords[13]) < int(ords[14])
    # Strictly increasing ord_desc across strictly decreasing non-NaN values (collapsing +0/-0).
    strict_idx = [0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14]
    for a, b in zip(strict_idx, strict_idx[1:], strict=False):
        assert int(ords[a]) < int(ords[b]), f"Order violation between {vals[a]} ({ords[a]:#x}) and {vals[b]} ({ords[b]:#x})"


def test_pq4d_chunk_merge_eliminates_atomic_order_tie_flips() -> None:
    """Reproduce 62-chunk atomic-order tie nondeterminism and prove 0/50 flips with canonical u64 merge."""
    rng = np.random.default_rng(7)
    n_chunks = 62
    eff_k = 100
    chunk_ids: list[np.ndarray] = []
    chunk_scs: list[np.ndarray] = []
    for c in range(n_chunks):
        ids = rng.choice(16384, size=eff_k, replace=False).astype(np.uint32) + np.uint32(c * 16384)
        scs = (np.round(rng.uniform(0.55, 0.72, size=eff_k) * 1024.0) / 1024.0).astype(np.float32)
        chunk_ids.append(ids)
        chunk_scs.append(scs)

    base_ids = np.concatenate(chunk_ids)[None, :]
    base_scs = np.concatenate(chunk_scs)[None, :]

    # Reference exact descending-score + ascending-doc_id ordering.
    ref_order = np.lexsort((base_ids[0].astype(np.int64), -base_scs[0]))[:eff_k]
    ref_ids = base_ids[0, ref_order]
    ref_scs = base_scs[0, ref_order]

    # Confirm baseline unstable `np.argpartition` flips shortlist membership under within-chunk permutations!
    base_unstable = set(base_ids[0, np.argpartition(base_scs[0], base_scs.size - eff_k)[-eff_k:]].tolist())
    unstable_flips = 0
    stable_flips = 0
    for _ in range(50):
        p_ids_l, p_scs_l = [], []
        for ids, scs in zip(chunk_ids, chunk_scs, strict=True):
            perm = rng.permutation(eff_k)
            p_ids_l.append(ids[perm])
            p_scs_l.append(scs[perm])
        all_id = np.concatenate(p_ids_l)
        all_sc = np.concatenate(p_scs_l)

        u_set = set(all_id[np.argpartition(all_sc, all_sc.size - eff_k)[-eff_k:]].tolist())
        if u_set != base_unstable:
            unstable_flips += 1

        got_ids, got_scs = _pq4d_select_topk_desc_asc_id_np(all_sc[None, :], all_id[None, :], eff_k)
        if not np.array_equal(got_ids[0], ref_ids) or not np.array_equal(
            got_scs[0].view(np.uint32), ref_scs.view(np.uint32)
        ):
            stable_flips += 1

    assert unstable_flips > 0, "Expected baseline unstable argpartition to flip under within-chunk tie permutations"
    assert stable_flips == 0


def test_pq4d_dense_mma_topk_metal_deterministic_ascending_id_across_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise `pq4d_c16_dense_mma_topk_metal` directly across chunk boundaries under randomized atomic emits."""
    fake_mx = _FakeMx()
    rng = np.random.default_rng(12345)

    # 1,024 docs across 4 chunks (`chunk_rows = 256` via tiny `chunk_bytes`), `dim = 128`, `Q = 4`, `k = 16`.
    n_vecs, dim, n_q, k = 1024, 128, 4, 16
    n_words = dim // 32

    # Craft dequantized docs so chunks produce massive equal-score ties spanning all 4 chunk boundaries:
    # - Query 0: ALL 1024 docs tie identically -> MUST return [0, 1, ..., 15] regardless of chunking!
    # - Query 1: Docs at stride 64 across all 4 chunks tie at +1.0, others at -1.0 -> MUST return [0, 64, 128, ..., 960]!
    # - Query 2: Mix of +0.0, -0.0, -0.5, and zero-norm sentinels (`bias > 0`) -> -0.0 == +0.0 ascending doc_id!
    # - Query 3: NaN query (`q_const = NaN`) -> all docs NaN -> MUST return deterministic [0, 1, ..., 15]!
    d_hat_all = np.zeros((n_vecs, dim), dtype=np.float16)
    d_hat_all[:, 0] = np.float16(0.5)
    d_hat_all[:, 1] = np.float16(-1.0)
    d_hat_all[np.arange(0, n_vecs, 64), 1] = np.float16(1.0)
    d_hat_all[:, 2] = np.float16(-0.5)
    d_hat_all[10:20, 2] = np.float16(0.0)
    d_hat_all[300:310, 2] = np.float16(-0.0)  # negative zero!

    q_rot = np.zeros((n_q, dim), dtype=np.float32)
    q_rot[0, 0] = 1.0
    q_rot[1, 1] = 1.0
    q_rot[2, 2] = 1.0
    q_rot[3, 0] = 1.0
    q_const = np.array([0.0, 0.0, 0.0, np.float32("nan")], dtype=np.float32)
    # Put row indices into `codes[:, 0]` so stubbed dequantizer returns exact slice `d_hat_all[st:ed]`.
    codes = np.zeros((n_vecs, n_words), dtype=np.uint32)
    codes[:, 0] = np.arange(n_vecs, dtype=np.uint32)
    sb = np.column_stack((np.ones(n_vecs, dtype=np.float16), np.zeros(n_vecs, dtype=np.float16)))
    sb[600:605, 1] = np.float16(1.0)  # zero-norm sentinel -> scores 0.0 (ties with +0.0/-0.0 on q=2)
    cb = np.zeros((16, 4), dtype=np.float32)

    monkeypatch.setattr(pq4d_mod, "_resolve_use_metal", lambda _u: fake_mx)
    monkeypatch.setattr(
        pq4d_mod,
        "pq4d_c16_dequant_f16_metal",
        lambda c_sub, _sb, _cb, _d: fake_mx.array(d_hat_all[np.asarray(c_sub)[:, 0]]),
    )

    # Also test WITH simulated relaxed-atomic out-of-order `hist11` emissions across 20 trials!
    import fast_search.backends.metal_topk as metal_topk_mod  # noqa: PLC0415

    # Trial A: `else:` branch (exact u64 per-chunk + u64 merge) across different `chunk_bytes`!
    monkeypatch.setattr(metal_topk_mod, "should_use_hist11_topk_metal", lambda *_a, **_kw: False)
    ids_4chunks, sc_4chunks = pq4d_c16_dense_mma_topk_metal(
        fake_mx.array(q_rot),
        fake_mx.array(q_const),
        fake_mx.array(cb),
        fake_mx.array(codes),
        fake_mx.array(sb),
        k=k,
        chunk_bytes=256 * dim * 2,  # forces 4 chunks of 256 rows
    )
    ids_1chunk, sc_1chunk = pq4d_c16_dense_mma_topk_metal(
        fake_mx.array(q_rot),
        fake_mx.array(q_const),
        fake_mx.array(cb),
        fake_mx.array(codes),
        fake_mx.array(sb),
        k=k,
        chunk_bytes=32 * 1024 * 1024,  # single chunk of 1024 rows
    )
    np.testing.assert_array_equal(np.asarray(ids_4chunks), np.asarray(ids_1chunk))
    np.testing.assert_array_equal(
        np.asarray(sc_4chunks).view(np.uint32), np.asarray(sc_1chunk).view(np.uint32)
    )
    assert np.asarray(ids_4chunks)[0].tolist() == list(range(k))
    assert np.asarray(ids_4chunks)[1].tolist() == [64 * i for i in range(k)]
    # Query 2: +0.0 at [10..19], -0.0 at [300..309], zero-norm 0.0 at [600..604] -> ascending IDs!
    assert np.asarray(ids_4chunks)[2].tolist() == list(range(10, 20)) + list(range(300, 306))
    # Query 3: all NaN -> deterministic ascending [0..15]!
    assert np.asarray(ids_4chunks)[3].tolist() == list(range(k))

    # Trial B: simulate `hist11` emitting per-chunk winners in RANDOM atomic order across 20 runs!
    def _atomic_scrambled_hist11(sc_mx: Any, *, k: int, **_kw: Any) -> Any:
        sc_np = np.asarray(sc_mx, dtype=np.float32)
        qn_l, cn_l = sc_np.shape
        out = np.empty((qn_l, k), dtype=np.int32)
        cids = np.broadcast_to(np.arange(cn_l, dtype=np.uint32)[None, :], (qn_l, cn_l))
        top_i, _ = _pq4d_select_topk_desc_asc_id_np(sc_np, cids, k)
        for qi in range(qn_l):
            out[qi] = top_i[qi, rng.permutation(k)].astype(np.int32)
        return fake_mx.array(out)

    monkeypatch.setattr(metal_topk_mod, "should_use_hist11_topk_metal", lambda *_a, **_kw: True)
    monkeypatch.setattr(metal_topk_mod, "hist11_fp16bin_topk_f32_metal", _atomic_scrambled_hist11)

    for _ in range(20):
        got_i, got_s = pq4d_c16_dense_mma_topk_metal(
            fake_mx.array(q_rot),
            fake_mx.array(q_const),
            fake_mx.array(cb),
            fake_mx.array(codes),
            fake_mx.array(sb),
            k=k,
            chunk_bytes=256 * dim * 2,
        )
        np.testing.assert_array_equal(np.asarray(got_i), np.asarray(ids_1chunk))
        np.testing.assert_array_equal(
            np.asarray(got_s).view(np.uint32), np.asarray(sc_1chunk).view(np.uint32)
        )


def test_tracka_modules_zero_mlx_cpu_import_hygiene() -> None:
    """Ensure edited Track A1 Python modules import cleanly with `mlx` completely blocked."""
    code = (
        "import sys\n"
        "for b in ('mlx', 'mlx.core', 'fast_shared'):\n"
        "    sys.modules[b] = None\n"
        "import fast_search.sparse_v2 as sv2\n"
        "import fast_search.backends.ivf_metal as im\n"
        "import fast_search.codecs.pq4d as pq\n"
        "assert hasattr(sv2.StaticLutExpander, 'expand')\n"
        "assert hasattr(im, 'certify_and_recover_ivf_shortlist')\n"
        "assert hasattr(pq, '_pq4d_select_topk_desc_asc_id_np')\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_2way_fusion_uint32_high_bit_ids_not_dropped_cpu() -> None:
    """2-way vectorized RRF and TMM+CC must preserve uint32 doc IDs >= 2^31 without int32 wraparound."""
    from fast_search.hybrid import rrf_fuse, rrf_fuse_batch, tmm_cc_fuse, tmm_cc_fuse_batch

    high_a = np.uint32(2**31 + 5)
    high_b = np.uint32(2**31 + 9)
    high_c = np.uint32(0xFFFFFFFE)
    d_ids = np.array([[high_a, 10], [high_c, 20]], dtype=np.uint32)
    b_ids = np.array([[10, high_b], [20, high_a]], dtype=np.uint32)
    d_sc = np.array([[0.9, 0.5], [0.8, 0.4]], dtype=np.float32)
    b_sc = np.array([[2.0, 1.0], [3.0, 1.5]], dtype=np.float32)

    want_rrf = [rrf_fuse([d_ids[i], b_ids[i]], top_k=5) for i in range(2)]
    got_rrf = rrf_fuse_batch([d_ids, b_ids], top_k=5)
    assert got_rrf == want_rrf
    assert int(high_a) in [doc for doc, _ in got_rrf[0]]
    assert int(high_b) in [doc for doc, _ in got_rrf[0]]
    assert int(high_c) in [doc for doc, _ in got_rrf[1]]

    want_tmm = [tmm_cc_fuse([(d_ids[i], d_sc[i]), (b_ids[i], b_sc[i])], top_k=5) for i in range(2)]
    got_tmm = tmm_cc_fuse_batch([(d_ids, d_sc), (b_ids, b_sc)], top_k=5)
    assert got_tmm == want_tmm
    assert int(high_a) in [doc for doc, _ in got_tmm[0]]
    assert int(high_b) in [doc for doc, _ in got_tmm[0]]

    # Mixed uint32 + int32 must also promote output to int64.
    b_i32 = np.array([[10, 11], [20, 21]], dtype=np.int32)
    assert rrf_fuse_batch([d_ids, b_i32], top_k=5) == [
        rrf_fuse([d_ids[i], b_i32[i]], top_k=5) for i in range(2)
    ]
    assert tmm_cc_fuse_batch([(d_ids, d_sc), (b_i32, b_sc)], top_k=5) == [
        tmm_cc_fuse([(d_ids[i], d_sc[i]), (b_i32[i], b_sc[i])], top_k=5) for i in range(2)
    ]


def test_tmm_cc_extreme_finite_span_no_nan_cpu() -> None:
    """Extreme finite float64 score spans overflowing s_max - m_r must normalize finitely without NaN."""
    from fast_search.hybrid import tmm_cc_fuse, tmm_cc_fuse_batch

    ids = np.array([[0, 1, 2], [0, 1, 2]], dtype=np.int32)
    scs = np.array([[-1e308, 0.0, 1e308], [-1e308, 1e308, 5e307]], dtype=np.float64)
    want = [
        tmm_cc_fuse(
            [(ids[i], scs[i]), (ids[i], scs[i])],
            theoretical_mins=(None, None),
            top_k=3,
        )
        for i in range(2)
    ]
    got = tmm_cc_fuse_batch(
        [(ids, scs), (ids, scs)],
        theoretical_mins=(None, None),
        top_k=3,
    )
    assert got == want
    for row in got:
        assert all(np.isfinite(sc) and 0.0 <= sc <= 1.0 for _, sc in row)
    assert got[0][0] == (2, 1.0)
    assert got[0][1] == (1, 0.5)
    assert got[0][2] == (0, 0.0)


def test_pq4d_band_polish_overflow_z_and_large_scores_cpu() -> None:
    """Band polish must fail closed when z*sigma overflows (hw=0*inf=NaN) or scores exceed 1e30."""
    n, g, dim, k = 16, 8, 32, 5
    book = np.zeros((16, 4), dtype=np.float32)
    book[0, 0] = -8.0
    book[1, 0] = 7.75
    book[2, 0] = 0.05
    book[3, 0] = 5.0
    nibbles = np.zeros((n, g), dtype=np.uint8)
    nibbles[:5, :] = 3
    nibbles[5, :] = 2
    nibbles[6:, :] = 0
    raw_u8 = (nibbles[:, 0::2] & np.uint8(0x0F)) | ((nibbles[:, 1::2] & np.uint8(0x0F)) << np.uint8(4))
    codes = np.ascontiguousarray(raw_u8, dtype=np.uint8).view(np.uint32).reshape(n, g // 8)
    blocks = pack_pq4d_c16_fastscan_blocks(codes)
    sb = np.column_stack((np.ones(n, dtype=np.float16), np.zeros(n, dtype=np.float16)))
    sb[5, 0] = np.float16(0.0)  # triggers hw = 0.0 * inf = NaN when z*sigma overflows
    q = np.zeros((1, dim), dtype=np.float32)
    q[0, 0::4] = 1.0
    q_const = np.zeros((1,), dtype=np.float32)

    ref_i, ref_s = pq4d_c16_topk_dense_fastscan(
        q, q_const, book, blocks, sb, num_vectors=n, k=k, raw_codes=codes, polish_extra=11, band_z=None
    )
    band_i, band_s = pq4d_c16_topk_dense_fastscan(
        q, q_const, book, blocks, sb, num_vectors=n, k=k, raw_codes=codes, polish_extra=11, band_z=1e38
    )
    np.testing.assert_array_equal(band_i, ref_i)
    np.testing.assert_array_equal(band_s.view(np.uint32), ref_s.view(np.uint32))

    # Huge finite scores > 1e30 must not trip stale +-1e30 sentinels.
    q_big = q * np.float32(1e30)
    ref_bi, ref_bs = pq4d_c16_topk_dense_fastscan(
        q_big, q_const, book, blocks, sb, num_vectors=n, k=k, raw_codes=codes, polish_extra=11, band_z=None
    )
    band_bi, band_bs = pq4d_c16_topk_dense_fastscan(
        q_big, q_const, book, blocks, sb, num_vectors=n, k=k, raw_codes=codes, polish_extra=11, band_z=3.0
    )
    np.testing.assert_array_equal(band_bi, ref_bi)
    np.testing.assert_array_equal(band_bs.view(np.uint32), ref_bs.view(np.uint32))


def test_exact_key_lookup_punctuation_does_not_inflate_span_or_bypass_maximal_munch_cpu() -> None:
    """Standalone leading, trailing, or internal punctuation must not inflate spans or escape maximal munch."""
    from fast_search.exact_stage0 import ExactKeyIndex

    # 1) Maximal-munch & allow_mask containment with leading/trailing standalone punctuation at max_query_tokens.
    eki = ExactKeyIndex(3)
    eki.add(0, "T1 T2 T3 T4 T5 T6 T7 T8")
    eki.add(1, "T1 T2 T3 T4 T5 T6 T7")
    eki.add(2, "T2 T3 T4 T5 T6 T7 T8")
    mask_hide_full = np.array([False, True, True], dtype=bool)
    for q in (
        "T1 T2 T3 T4 T5 T6 T7 T8",
        "( T1 T2 T3 T4 T5 T6 T7 T8",
        "T1 T2 T3 T4 T5 T6 T7 T8 )",
        "( ( T1 T2 T3 T4 T5 T6 T7 T8 ) )",
    ):
        assert [p.doc_idx for p in eki.lookup(q)] == [0], q
        assert eki.lookup(q, allow_mask=mask_hide_full) == [], q

    # 2) Leading/trailing/internal standalone punctuation must not invert rank order.
    eki2 = ExactKeyIndex(4)
    eki2.add(0, "42 U.S.C.")
    eki2.add(1, "RFC-7230")
    eki2.add(2, "RFC-9110")
    eki2.add(3, "42 U.S.C. § 1983")
    assert [p.doc_idx for p in eki2.lookup("RFC-9110 vs RFC-7230 ?")] == [2, 1]
    assert [p.doc_idx for p in eki2.lookup("42 U.S.C. vs ( RFC-7230 )")] == [0, 1]
    # Internal standalone punctuation ("§") still bridges cleanly and suppresses its prefix.
    assert [p.doc_idx for p in eki2.lookup("42 U.S.C. § 1983")] == [3]
    assert eki2.lookup("42 U.S.C. § 1983", allow_mask=np.array([True, True, True, False])) == []

    # Internal standalone punctuation must not inflate a 2-token key over an earlier 2-token key.
    eki3 = ExactKeyIndex(2)
    eki3.add(0, "baz qux")
    eki3.add(1, "foo bar")
    assert [p.doc_idx for p in eki3.lookup("baz qux vs foo --- bar")] == [0, 1]
