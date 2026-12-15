"""Pure-CPU tests for `fs-2bq2`: GPU tile assembly, adaptive UMA scratch, and modular M-RoPE phase."""

from __future__ import annotations

import math
import os
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from fast_qwen4 import _qsa_indexer_metal as qim
from fast_qwen4 import qsa
from fast_qwen4._qsa_indexer_metal import (
    QSA_INDEXER_MAX_SCRATCH_BYTES,
    QSA_INDEXER_MAX_SCRATCH_CAP_BYTES,
    QSA_INDEXER_MAX_T_CHUNK,
    fused_qsa_indexer_select_topk_metal,
    resolve_qsa_indexer_scratch_config,
)
from fast_shared.kv_sketch import RoPEProfile
from fast_shared.topk_metal import _argpartition_topk_fallback


@pytest.fixture(autouse=True)
def _cpu_device():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    mx.random.seed(20261215)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(prev)


def _oracle_stable_topk_sets(scores_np: np.ndarray, complete_np: np.ndarray, k: int) -> list[list[list[int]]]:
    """Exact sorted block-index lists per `(b, t)` using highest-index-wins tie breaking (`stable_ties=True`)."""
    b_sz, t_sz, n_sz = scores_np.shape
    out: list[list[list[int]]] = []
    for bi in range(b_sz):
        row_out: list[list[int]] = []
        for ti in range(t_sz):
            c = max(0, min(n_sz, int(complete_np[bi, ti])))
            if c <= k:
                row_out.append(list(range(c)) + [-1] * (k - c))
                continue
            vals = scores_np[bi, ti, :c]
            # Lexicographic sort descending by (score, index); matches stable ascending sort tail.
            order = sorted(range(c), key=lambda idx: (float(vals[idx]), idx), reverse=True)
            row_out.append(sorted(order[:k]))
        out.append(row_out)
    return out


def _assert_exact_topk_parity(got: mx.array, scores_ref: np.ndarray, complete_ref: np.ndarray, k: int) -> None:
    mx.eval(got)
    assert got.dtype == mx.int32
    got_np = np.array(got, dtype=np.int32)
    b_sz, t_sz, _ = scores_ref.shape
    assert got_np.shape == (b_sz, t_sz, k)
    want = _oracle_stable_topk_sets(scores_ref, complete_ref, k)
    for bi in range(b_sz):
        for ti in range(t_sz):
            exp = sorted(want[bi][ti])
            act = sorted(int(x) for x in got_np[bi, ti])
            assert act == exp, f"mismatch at (b={bi}, t={ti}): got={act}, want={exp}"


def _t_c_for_budget(budget: int, t_cap: int, n_eff: int, t_rem: int) -> int:
    raw = budget // max(1, n_eff * 4)
    t_fit = (raw // 32) * 32 if raw >= 32 else min(32, t_cap)
    return min(t_cap, max(1, t_fit), t_rem)


def test_resolve_qsa_indexer_scratch_config_buckets_and_headroom_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify adaptive Two-Cap UMA scratch across 8/16/24/36/48 GB (decimal & binary) and validation."""
    assert QSA_INDEXER_MAX_SCRATCH_BYTES == 8 << 20
    assert QSA_INDEXER_MAX_T_CHUNK == 256
    assert QSA_INDEXER_MAX_SCRATCH_CAP_BYTES == 128 << 20
    doc = fused_qsa_indexer_select_topk_metal.__doc__ or ""
    assert "16 MiB` default" not in doc
    assert "8 MiB" in doc

    expected_mib = {8: 8, 16: 8, 24: 32, 36: 64, 48: 128, 64: 128, 128: 128}
    for gb, exp_mib in expected_mib.items():
        # Decimal GB bucket
        sc_dec, tc_dec = resolve_qsa_indexer_scratch_config(host_bytes=gb * 1_000_000_000)
        assert (sc_dec, tc_dec) == (exp_mib << 20, 256), f"decimal {gb} GB -> {sc_dec}"
        # Binary GiB bucket
        sc_bin, tc_bin = resolve_qsa_indexer_scratch_config(host_bytes=gb << 30)
        assert (sc_bin, tc_bin) == (exp_mib << 20, 256), f"binary {gb} GiB -> {sc_bin}"

    # Unknown / 0 host memory stays at 8 MiB floor; <= 16 GB stays 8 MiB even with huge headroom.
    assert resolve_qsa_indexer_scratch_config(host_bytes=0) == (8 << 20, 256)
    assert resolve_qsa_indexer_scratch_config(host_bytes=16 << 30, uma_headroom_bytes=32 << 30) == (
        8 << 20,
        256,
    )

    # T_c stays in [128, 256] through 512K (n_eff = 131,072) on 36 GB and 48 GB hosts.
    sc_36, tc_36 = resolve_qsa_indexer_scratch_config(host_bytes=36 << 30)
    sc_48, tc_48 = resolve_qsa_indexer_scratch_config(host_bytes=48 << 30)
    for n_eff in (32_768, 65_536, 131_072):
        assert 128 <= _t_c_for_budget(sc_36, tc_36, n_eff, 512) <= 256
        assert _t_c_for_budget(sc_48, tc_48, n_eff, 512) == 256
    assert _t_c_for_budget(sc_48, tc_48, 262_144, 512) == 128

    # Two-Cap live headroom throttling (memory pressure / tight used_bytes / tight available_bytes).
    assert resolve_qsa_indexer_scratch_config(host_bytes=48 << 30, uma_headroom_bytes=0) == (8 << 20, 256)
    assert resolve_qsa_indexer_scratch_config(host_bytes=48 << 30, uma_headroom_bytes=512 << 20) == (
        16 << 20,
        256,
    )
    assert resolve_qsa_indexer_scratch_config(host_bytes=48 << 30, uma_headroom_bytes=1 << 30) == (
        32 << 20,
        256,
    )
    assert resolve_qsa_indexer_scratch_config(host_bytes=48 << 30, uma_headroom_bytes=2 << 30) == (
        64 << 20,
        256,
    )
    assert resolve_qsa_indexer_scratch_config(host_bytes=48 << 30, used_bytes=35 << 30) == (32 << 20, 256)
    assert resolve_qsa_indexer_scratch_config(host_bytes=48 << 30, used_bytes=40 << 30) == (8 << 20, 256)
    assert resolve_qsa_indexer_scratch_config(host_bytes=36 << 30, available_bytes=1 << 30) == (
        32 << 20,
        256,
    )
    assert resolve_qsa_indexer_scratch_config(host_bytes=24 << 30, used_bytes=16 << 30) == (32 << 20, 256)
    assert resolve_qsa_indexer_scratch_config(host_bytes=24 << 30, available_bytes=512 << 20) == (
        16 << 20,
        256,
    )

    # Explicit overrides are returned verbatim and bypass host/headroom probes.
    def _boom(**_kw: Any) -> int:
        raise AssertionError("headroom probe must not run when max_scratch_bytes is explicit")

    monkeypatch.setattr(qim, "estimate_uma_headroom_bytes", _boom)
    assert resolve_qsa_indexer_scratch_config(max_scratch_bytes=4096, max_t_chunk=12) == (4096, 12)
    assert resolve_qsa_indexer_scratch_config(max_scratch_bytes=12345, max_t_chunk=512) == (12345, 512)
    assert resolve_qsa_indexer_scratch_config(max_scratch_bytes=256 << 20, max_t_chunk=1) == (256 << 20, 1)
    assert resolve_qsa_indexer_scratch_config(max_scratch_bytes=np.int64(8 << 20)) == (8 << 20, 256)

    # Tiny calls fitting in the 8 MiB floor also skip live headroom probing.
    q_tiny = mx.zeros((1, 4, 4, 8), dtype=mx.bfloat16)
    k_tiny = mx.zeros((1, 16, 8), dtype=mx.bfloat16)
    out_tiny = fused_qsa_indexer_select_topk_metal(q_tiny, k_tiny, 16, k=4)
    mx.eval(out_tiny)
    assert out_tiny.shape == (1, 4, 4)

    # Bool / non-int / out-of-range validation.
    for bad in (True, False, np.bool_(True), 1.5, "8192", [8192]):
        with pytest.raises(TypeError):
            resolve_qsa_indexer_scratch_config(max_scratch_bytes=bad)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            resolve_qsa_indexer_scratch_config(max_t_chunk=bad)  # type: ignore[arg-type]
    for bad_host in (True, False, 16.0, "16"):
        with pytest.raises(TypeError):
            resolve_qsa_indexer_scratch_config(host_bytes=bad_host)  # type: ignore[arg-type]
    for bad_val in (0, -1, -4096):
        with pytest.raises(ValueError):
            resolve_qsa_indexer_scratch_config(max_scratch_bytes=bad_val)
        with pytest.raises(ValueError):
            resolve_qsa_indexer_scratch_config(max_t_chunk=bad_val)
    with pytest.raises(ValueError):
        resolve_qsa_indexer_scratch_config(host_bytes=-1)
    with pytest.raises(ValueError):
        resolve_qsa_indexer_scratch_config(uma_headroom_bytes=-1)


def test_select_topk_exact_parity_ties_padded_and_edges_cpu() -> None:
    """Verify empty shapes, n_eff <= k, complete > N clamping, exact ties, and masked/padded B=1..16."""
    # Empty dimensions
    for b_sz, t_sz, n_sz in ((0, 4, 8), (2, 0, 8), (2, 4, 0)):
        q = mx.zeros((b_sz, 2, t_sz, 8), dtype=mx.bfloat16)
        k_pool = mx.zeros((b_sz, n_sz, 8), dtype=mx.bfloat16)
        comp = mx.zeros((b_sz, t_sz), dtype=mx.int32)
        out = fused_qsa_indexer_select_topk_metal(q, k_pool, comp, k=6)
        mx.eval(out)
        assert out.shape == (b_sz, t_sz, 6)
        assert out.dtype == mx.int32
        assert np.all(np.array(out) == -1)

    # n_sz <= k (with negative, zero, partial, and complete > n_sz)
    q_small = (mx.random.normal((2, 2, 5, 8)) * 0.5).astype(mx.bfloat16)
    k_small = (mx.random.normal((2, 6, 8)) * 0.5).astype(mx.bfloat16)
    comp_small = np.array([[-3, 0, 1, 6, 99], [2, 5, 6, 7, 1000]], dtype=np.int32)
    ref_small = np.array(qim._reference_score_and_mask(q_small, k_small, mx.array(comp_small)), dtype=np.float32)
    for snc in (None, 3):
        got = fused_qsa_indexer_select_topk_metal(
            q_small, k_small, mx.array(comp_small), k=8, max_scratch_bytes=4096, stream_n_chunk=snc
        )
        _assert_exact_topk_parity(got, ref_small, comp_small, k=8)

    # All-tied (0.0 from ReLU) + partial distinct peaks across chunked & streaming modes.
    q_tie = -mx.ones((2, 2, 18, 8), dtype=mx.float32)
    k_tie = mx.ones((2, 48, 8), dtype=mx.float32)
    # Give a few columns identical positive scores and leave the rest tied at 0.0.
    k_np = np.ones((2, 48, 8), dtype=np.float32)
    k_np[:, [3, 17, 31, 44], :] = -1.0
    k_np[:, [11, 29], :] = -2.0
    k_tie = mx.array(k_np)
    comp_tie = np.array(
        [[min(48, i * 3) for i in range(18)], [max(-2, min(60, i * 4 - 10)) for i in range(18)]],
        dtype=np.int32,
    )
    ref_tie = np.array(qim._reference_score_and_mask(q_tie, k_tie, mx.array(comp_tie)), dtype=np.float32)
    for max_t, snc in ((18, None), (5, None), (4, 7), (6, 16), (3, 32)):
        got = fused_qsa_indexer_select_topk_metal(
            q_tie,
            k_tie,
            mx.array(comp_tie),
            k=6,
            max_t_chunk=max_t,
            max_scratch_bytes=4096 if max_t < 18 else (1 << 20),
            stream_n_chunk=snc,
        )
        _assert_exact_topk_parity(got, ref_tie, comp_tie, k=6)

    # Masked/padded B in {1, 2, 4, 8, 16}
    rng = np.random.default_rng(42)
    for b_sz in (1, 2, 4, 8, 16):
        t_sz, n_sz, k_top = 14, 32, 5
        q_b = mx.array(rng.normal(scale=0.5, size=(b_sz, 2, t_sz, 8)), dtype=mx.bfloat16)
        k_b = mx.array(rng.normal(scale=0.5, size=(b_sz, n_sz, 8)), dtype=mx.bfloat16)
        comp_b = np.zeros((b_sz, t_sz), dtype=np.int32)
        for bi in range(b_sz):
            if bi % 4 == 1:
                comp_b[bi] = 0
            elif bi % 4 == 2:
                comp_b[bi] = np.clip(np.arange(t_sz) - 3, 0, k_top)
            else:
                comp_b[bi] = np.clip(np.arange(t_sz) * 3 - (bi % 5), 0, n_sz + (bi % 2) * 5)
        ref_b = np.array(qim._reference_score_and_mask(q_b, k_b, mx.array(comp_b)), dtype=np.float32)
        got_b = fused_qsa_indexer_select_topk_metal(
            q_b, k_b, mx.array(comp_b), k=k_top, max_t_chunk=4, max_scratch_bytes=4096, stream_n_chunk=11
        )
        _assert_exact_topk_parity(got_b, ref_b, comp_b, k=k_top)


def test_select_topk_streaming_over_65536_n_tiles_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify exact streaming Top-K parity when `n_eff > 65,536`, including cross-boundary ties."""
    n_sz = 70_000
    k_top = 8
    q = mx.array(np.array([[[[1.0, -0.5, 0.25, 0.75], [-0.5, 1.0, 0.5, -0.25]]]], dtype=np.float32), dtype=mx.bfloat16)
    rng = np.random.default_rng(7)
    k_np = rng.normal(scale=0.25, size=(1, n_sz, 4)).astype(np.float32)
    # Plant exact-tied maxima spanning the 65,536 tile boundary.
    peak_cols = [17, 1024, 65_530, 65_535, 65_536, 65_540, 68_000, 69_999]
    for col in peak_cols:
        k_np[0, col] = np.array([2.0, 2.0, 2.0, 2.0], dtype=np.float32)
    k_pool = mx.array(k_np, dtype=mx.bfloat16)
    comp = mx.array([[69_999, 70_000]], dtype=mx.int32)

    ref_sc = qim._reference_score_and_mask(q, k_pool, comp)
    ref_blk = _argpartition_topk_fallback(ref_sc, comp, k_top, stable_ties=True)
    mx.eval(ref_blk)
    ref_blk_np = np.array(ref_blk, dtype=np.int32)

    seen_chunks: list[tuple[int, int]] = []
    orig_score = qim.fused_qsa_indexer_score_and_mask_metal

    def _spy_score(qs: mx.array, ks: mx.array, cs: mx.array, *, force_metal: bool = False) -> mx.array:
        seen_chunks.append((int(qs.shape[2]), int(ks.shape[1])))
        return orig_score(qs, ks, cs, force_metal=force_metal)

    monkeypatch.setattr(qim, "fused_qsa_indexer_score_and_mask_metal", _spy_score)
    # Budget triggers automatic streaming across the 65,536 boundary.
    got = fused_qsa_indexer_select_topk_metal(
        q,
        k_pool,
        comp,
        k=k_top,
        max_t_chunk=2,
        max_scratch_bytes=2 * 65_536 * 4,
    )
    mx.eval(got)
    got_np = np.array(got, dtype=np.int32)
    assert seen_chunks == [(2, 65_536), (2, 4_464)]
    for ti in range(2):
        assert sorted(int(x) for x in got_np[0, ti]) == sorted(int(x) for x in ref_blk_np[0, ti])

    # Explicit smaller stream_n_chunk across multiple tiles also matches exact stable tie-breaking.
    seen_chunks.clear()
    got_multi = fused_qsa_indexer_select_topk_metal(
        q,
        k_pool,
        [69_999, 70_000],
        k=k_top,
        max_t_chunk=2,
        max_scratch_bytes=8 << 20,
        stream_n_chunk=16_384,
    )
    mx.eval(got_multi)
    assert len(seen_chunks) == math.ceil(n_sz / 16_384)
    got_multi_np = np.array(got_multi, dtype=np.int32)
    for ti in range(2):
        assert sorted(int(x) for x in got_multi_np[0, ti]) == sorted(int(x) for x in ref_blk_np[0, ti])


def test_select_topk_zero_per_tile_asarray_and_host_complete_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify 0 per-tile `np.asarray` calls and 0 total host syncs when `complete` is known on host."""
    orig_asarray = np.asarray
    mx_asarray_calls: list[tuple[int, ...]] = []
    any_asarray_calls = 0

    def _spy_asarray(a: Any, *args: Any, **kwargs: Any) -> np.ndarray:
        nonlocal any_asarray_calls
        any_asarray_calls += 1
        if isinstance(a, mx.array):
            mx_asarray_calls.append(tuple(int(d) for d in a.shape))
        return orig_asarray(a, *args, **kwargs)

    rng = np.random.default_rng(123)
    b_sz, t_sz, n_sz, k_top = 2, 64, 40, 6
    q = mx.array(rng.normal(scale=0.4, size=(b_sz, 2, t_sz, 8)), dtype=mx.bfloat16)
    k_pool = mx.array(rng.normal(scale=0.4, size=(b_sz, n_sz, 8)), dtype=mx.bfloat16)
    comp_np = np.stack(
        [np.clip(np.arange(t_sz) + 2, 0, n_sz), np.clip(np.arange(t_sz) * 2 - 12, 0, n_sz)],
        axis=0,
    ).astype(np.int32)
    comp_mx = mx.array(comp_np)
    ref_sc = np.array(qim._reference_score_and_mask(q, k_pool, comp_mx), dtype=np.float32)
    mx.eval(q, k_pool, comp_mx)

    monkeypatch.setattr(qim.np, "asarray", _spy_asarray)

    # Case A: mx.array complete across 16 tiles -> at most 1 upfront np.asarray (never per tile).
    got_16 = fused_qsa_indexer_select_topk_metal(
        q, k_pool, comp_mx, k=k_top, max_t_chunk=8, max_scratch_bytes=4096
    )
    assert mx_asarray_calls == [(b_sz, t_sz)]
    assert any_asarray_calls == 1
    _assert_exact_topk_parity(got_16, ref_sc, comp_np, k_top)

    # 32 tiles -> still exactly 1 upfront np.asarray call (0 per tile).
    mx_asarray_calls.clear()
    any_asarray_calls = 0
    got_32 = fused_qsa_indexer_select_topk_metal(
        q, k_pool, comp_mx, k=k_top, max_t_chunk=4, max_scratch_bytes=4096
    )
    assert mx_asarray_calls == [(b_sz, t_sz)]
    assert any_asarray_calls == 1
    _assert_exact_topk_parity(got_32, ref_sc, comp_np, k_top)

    # Case B: mx.array complete + complete_host (list / ndarray / scalar int) -> 0 np.asarray calls.
    for host_arg in (comp_np.tolist(), comp_np, n_sz):
        mx_asarray_calls.clear()
        any_asarray_calls = 0
        got_h = fused_qsa_indexer_select_topk_metal(
            q, k_pool, comp_mx, k=k_top, max_t_chunk=8, max_scratch_bytes=4096, complete_host=host_arg
        )
        assert mx_asarray_calls == []
        assert any_asarray_calls == 0
        _assert_exact_topk_parity(got_h, ref_sc, comp_np, k_top)

    # Case C: mx.array complete + max_complete upper bound -> 0 np.asarray calls.
    for mc_arg in (n_sz, n_sz + 100, [n_sz, n_sz]):
        mx_asarray_calls.clear()
        any_asarray_calls = 0
        got_mc = fused_qsa_indexer_select_topk_metal(
            q, k_pool, comp_mx, k=k_top, max_t_chunk=8, max_scratch_bytes=4096, max_complete=mc_arg
        )
        assert mx_asarray_calls == []
        assert any_asarray_calls == 0
        _assert_exact_topk_parity(got_mc, ref_sc, comp_np, k_top)

    # Case D: complete passed directly on host (2D list, 1D range for B=1, int64 ndarray > INT32_MAX, scalar int).
    for direct_arg in (comp_np.tolist(), comp_np.astype(np.int64)):
        mx_asarray_calls.clear()
        any_asarray_calls = 0
        got_d = fused_qsa_indexer_select_topk_metal(
            q, k_pool, direct_arg, k=k_top, max_t_chunk=8, max_scratch_bytes=4096
        )
        assert mx_asarray_calls == []
        assert any_asarray_calls == 0
        _assert_exact_topk_parity(got_d, ref_sc, comp_np, k_top)

    # Huge int64 ndarray clamped cleanly without int32 wraparound.
    comp_huge = np.full((b_sz, t_sz), 10**12, dtype=np.int64)
    comp_full_np = np.full((b_sz, t_sz), n_sz, dtype=np.int32)
    ref_huge = np.array(qim._reference_score_and_mask(q, k_pool, mx.array(comp_full_np)), dtype=np.float32)
    mx_asarray_calls.clear()
    any_asarray_calls = 0
    got_huge = fused_qsa_indexer_select_topk_metal(
        q, k_pool, comp_huge, k=k_top, max_t_chunk=16, max_scratch_bytes=4096
    )
    assert mx_asarray_calls == []
    assert any_asarray_calls == 0
    _assert_exact_topk_parity(got_huge, ref_huge, comp_full_np, k_top)

    # Uniform scalar int (<= 0, <= k, and > k) and B=1 1D range.
    q1 = q[:1]
    k1 = k_pool[:1]
    for scalar_c in (0, 3, 25, 10**12):
        mx_asarray_calls.clear()
        any_asarray_calls = 0
        got_s = fused_qsa_indexer_select_topk_metal(
            q1, k1, scalar_c, k=k_top, max_t_chunk=8, max_scratch_bytes=4096
        )
        assert mx_asarray_calls == []
        assert any_asarray_calls == 0
        c_arr = np.full((1, t_sz), min(scalar_c, n_sz), dtype=np.int32)
        r_arr = np.array(qim._reference_score_and_mask(q1, k1, mx.array(c_arr)), dtype=np.float32)
        _assert_exact_topk_parity(got_s, r_arr, c_arr, k_top)

    mx_asarray_calls.clear()
    any_asarray_calls = 0
    got_rng = fused_qsa_indexer_select_topk_metal(
        q1, k1, range(2, 2 + t_sz), k=k_top, max_t_chunk=8, max_scratch_bytes=4096
    )
    assert mx_asarray_calls == []
    assert any_asarray_calls == 0
    _assert_exact_topk_parity(got_rng, ref_sc[:1], comp_np[:1], k_top)

    # Case E: single-shot fast path & n_sz <= k -> 0 np.asarray calls.
    mx_asarray_calls.clear()
    any_asarray_calls = 0
    got_fast = fused_qsa_indexer_select_topk_metal(
        q, k_pool, comp_mx, k=k_top, max_scratch_bytes=8 << 20
    )
    assert mx_asarray_calls == []
    assert any_asarray_calls == 0
    _assert_exact_topk_parity(got_fast, ref_sc, comp_np, k_top)

    mx_asarray_calls.clear()
    any_asarray_calls = 0
    got_nk = fused_qsa_indexer_select_topk_metal(
        q, k_pool[:, :4, :], comp_mx, k=k_top, max_scratch_bytes=4096
    )
    assert mx_asarray_calls == []
    assert any_asarray_calls == 0
    mx.eval(got_nk)
    assert got_nk.shape == (b_sz, t_sz, k_top)

    # Case F: validation errors on invalid overrides/host args.
    with pytest.raises(ValueError, match="at most one"):
        fused_qsa_indexer_select_topk_metal(q, k_pool, comp_mx, k=k_top, complete_host=n_sz, max_complete=n_sz)
    with pytest.raises(TypeError):
        fused_qsa_indexer_select_topk_metal(q, k_pool, True, k=k_top)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        fused_qsa_indexer_select_topk_metal(q, k_pool, comp_mx, k=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        fused_qsa_indexer_select_topk_metal(q, k_pool, comp_mx, k=k_top, max_complete=False)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        fused_qsa_indexer_select_topk_metal(q, k_pool, comp_mx, k=k_top, stream_n_chunk=1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        fused_qsa_indexer_select_topk_metal(q, k_pool, comp_mx, k=k_top, max_complete=[n_sz])
    with pytest.raises(ValueError):
        fused_qsa_indexer_select_topk_metal(q, k_pool, [1] * t_sz, k=k_top)


def test_select_topk_bounded_inflight_scratch_across_batches_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify unevaluated score scratch stays `<= budget` across `B in {1, 2, 4, 8, 16}`."""
    budget = 4096
    orig_score = qim.fused_qsa_indexer_score_and_mask_metal
    orig_eval = qim.mx.eval
    live_bytes = 0
    peak_bytes = 0

    def _spy_score(qs: mx.array, ks: mx.array, cs: mx.array, *, force_metal: bool = False) -> mx.array:
        nonlocal live_bytes, peak_bytes
        tile_b = int(qs.shape[0]) * int(qs.shape[2]) * int(ks.shape[1]) * 4
        live_bytes += tile_b
        peak_bytes = max(peak_bytes, live_bytes)
        return orig_score(qs, ks, cs, force_metal=force_metal)

    def _spy_eval(*args: Any, **kwargs: Any) -> None:
        nonlocal live_bytes
        orig_eval(*args, **kwargs)
        live_bytes = 0

    monkeypatch.setattr(qim, "fused_qsa_indexer_score_and_mask_metal", _spy_score)
    monkeypatch.setattr(qim.mx, "eval", _spy_eval)

    for b_sz in (1, 2, 4, 8, 16):
        live_bytes = 0
        peak_bytes = 0
        q = mx.zeros((b_sz, 2, 16, 8), dtype=mx.bfloat16)
        k_pool = mx.zeros((b_sz, 32, 8), dtype=mx.bfloat16)
        # 16 * 32 * 4 = 2048 B per batch item (<= budget=4096); B >= 3 exceeds single-shot and flushes.
        out = fused_qsa_indexer_select_topk_metal(
            q, k_pool, 32, k=4, max_t_chunk=16, max_scratch_bytes=budget
        )
        orig_eval(out)
        assert out.shape == (b_sz, 16, 4)
        assert peak_bytes <= budget, f"B={b_sz}: peak unevaluated scratch {peak_bytes} > {budget}"


@pytest.mark.parametrize("dims", [2, 32, 64, 128])
@pytest.mark.parametrize("theta", [1_000.0, 10_000.0, 10_000_000.0])
def test_qwen4_mrope_modular_phase_fp64_parity_cpu(dims: int, theta: float) -> None:
    """Verify `Qwen4RotaryEmbedding` / `_modular_phase_rad` / `_rotate` match FP64 oracle `<= 1e-5` up to 1M+."""
    head_dim = dims + 16
    half = dims // 2
    rot = qsa.Qwen4RotaryEmbedding(dims, theta=theta)
    assert rot.inv_freq.shape == (half,)
    assert rot.inv_freq.dtype == mx.float32
    assert rot._phase_inc_u64.shape == (half,)
    assert rot._phase_inc_u32.shape == (2 * half,)

    # Verify packed uint32 lo/hi matches uint64 and RoPEProfile FP64 Q0.64 increment.
    prof = RoPEProfile(name="test", head_dim=head_dim, rope_dims=dims, theta=theta)
    inv_f64 = prof.inv_freq_f64()
    mask64 = (1 << 64) - 1
    exp_u64 = np.array(
        [int(round(((float(f) / (2.0 * math.pi)) % 1.0) * float(1 << 64))) & mask64 for f in inv_f64],
        dtype=np.uint64,
    )
    got_u64 = np.array(rot._phase_inc_u64, dtype=np.uint64)
    got_u32 = np.array(rot._phase_inc_u32, dtype=np.uint32)
    np.testing.assert_array_equal(got_u64, exp_u64)
    rebuilt_u64 = got_u32[0::2].astype(np.uint64) | (got_u32[1::2].astype(np.uint64) << np.uint64(32))
    np.testing.assert_array_equal(rebuilt_u64, exp_u64)

    pos_vals = np.array(
        [
            -2_000_003,
            -1_048_576,
            -524_001,
            -13,
            -1,
            0,
            1,
            2,
            7,
            150,
            1024,
            32_768,
            131_071,
            262_144,
            524_001,
            524_287,
            524_288,
            524_289,
            1_048_001,
            1_048_575,
            1_048_576,
            1_048_577,
            2_097_153,
        ],
        dtype=np.int32,
    )
    t_sz = len(pos_vals)
    b_sz, h_sz = 2, 3
    rng = np.random.default_rng(2026 + dims + int(theta))
    x_np = rng.normal(scale=1.0, size=(b_sz, h_sz, t_sz, head_dim)).astype(np.float32)
    x_mx = mx.array(x_np)

    def _oracle(pos_arr: np.ndarray) -> np.ndarray:
        if pos_arr.ndim == 1:
            pos_exp = np.broadcast_to(pos_arr[None, :, None], (b_sz, t_sz, half))
        elif pos_arr.ndim == 2:
            pos_exp = pos_arr[:, :, None]
        else:
            sel = np.array(rot.selector, dtype=np.int32)
            pos_exp = pos_arr[sel].transpose(1, 2, 0)
        ang = pos_exp.astype(np.float64)[:, None, :, :] * inv_f64[None, None, None, :]
        c = np.cos(ang)
        s = np.sin(ang)
        x64 = x_np.astype(np.float64)
        a, z = x64[..., :half], x64[..., dims - half : dims]
        return np.concatenate([a * c - z * s, z * c + a * s, x64[..., dims:]], axis=-1)

    pos_1d = pos_vals
    pos_2d = np.stack([pos_vals, pos_vals[::-1]], axis=0)
    pos_3d = np.stack([pos_2d, pos_2d + 524_001, -pos_2d - 13], axis=0)

    for pos_case in (pos_1d, pos_2d, pos_3d):
        y_mx = rot(x_mx, mx.array(pos_case, dtype=mx.int32))
        mx.eval(y_mx)
        y_np = np.array(y_mx, dtype=np.float64)
        want = _oracle(pos_case)
        max_diff = float(np.max(np.abs(y_np[..., :dims] - want[..., :dims])))
        assert max_diff <= 1e-5, f"dims={dims} theta={theta} ndim={pos_case.ndim}: max_diff={max_diff}"
        np.testing.assert_array_equal(y_np[..., dims:], x_np[..., dims:].astype(np.float64))

    # Exact identity at position 0 and bit-exact angle parity with the Metal kernel expression.
    idx_zero = int(np.where(pos_vals == 0)[0][0])
    y_1d = np.array(rot(x_mx, mx.array(pos_1d, dtype=mx.int32)), dtype=np.float32)
    np.testing.assert_array_equal(y_1d[:, :, idx_zero, :], x_np[:, :, idx_zero, :])

    ang_mlx = np.array(
        qsa._modular_phase_rad(mx.array(pos_vals, dtype=mx.int32)[:, None], rot._phase_inc_u64),
        dtype=np.float32,
    )
    with np.errstate(over="ignore"):
        prod_u64 = pos_vals.astype(np.int64).astype(np.uint64)[:, None] * rebuilt_u64[None, :]
    ph_s = prod_u64.view(np.int64)
    ang_metal_sim = (ph_s.astype(np.float32) * np.float32(qsa._TWO_PI_OVER_2P64)).astype(np.float32)
    np.testing.assert_array_equal(ang_mlx, ang_metal_sim)


def test_qwen4_mrope_short_range_empty_and_msl_contract_cpu() -> None:
    """Verify short-range accuracy (`0..1024`), `dims=0`/empty shapes, and `qwen4_mrope` MSL contract."""
    rot0 = qsa.Qwen4RotaryEmbedding(0)
    x = mx.ones((1, 2, 4, 8), dtype=mx.float32)
    assert np.array_equal(np.array(rot0(x, mx.arange(4, dtype=mx.int32))), np.array(x))

    rot = qsa.Qwen4RotaryEmbedding(64)
    x_empty = mx.zeros((1, 2, 0, 128), dtype=mx.float32)
    y_empty = rot(x_empty, mx.zeros((0,), dtype=mx.int32))
    assert y_empty.shape == (1, 2, 0, 128)

    # Exhaustive short-range 0..1024 cosine/sine parity vs FP64 oracle (0-drift vs FP64).
    pos_short = np.arange(0, 1025, dtype=np.int32)
    ang_short = np.array(
        qsa._modular_phase_rad(mx.array(pos_short)[:, None], rot._phase_inc_u64),
        dtype=np.float64,
    )
    inv_f64 = 1.0 / (10_000_000.0 ** (np.arange(0, 64, 2, dtype=np.float64) / 64.0))
    ref_short = pos_short.astype(np.float64)[:, None] * inv_f64[None, :]
    assert float(np.max(np.abs(np.cos(ang_short) - np.cos(ref_short)))) <= 1e-6
    assert float(np.max(np.abs(np.sin(ang_short) - np.sin(ref_short)))) <= 1e-6

    # BF16 parity on non-power-of-2 512K/1M positions (matches FP64 oracle cast to BF16).
    pos = np.array([0, 1, 524_001, 1_048_001, -1_048_001], dtype=np.int32)
    rng = np.random.default_rng(99)
    x_bf = mx.array(rng.normal(size=(1, 2, len(pos), 128)), dtype=mx.bfloat16)
    y_bf = rot(x_bf, mx.array(pos))
    mx.eval(y_bf)
    x_f64 = np.array(x_bf.astype(mx.float32), dtype=np.float64)
    ang = pos.astype(np.float64)[None, None, :, None] * inv_f64[None, None, None, :]
    want_f32 = np.concatenate(
        [
            x_f64[..., :32] * np.cos(ang) - x_f64[..., 32:64] * np.sin(ang),
            x_f64[..., 32:64] * np.cos(ang) + x_f64[..., :32] * np.sin(ang),
            x_f64[..., 64:],
        ],
        axis=-1,
    ).astype(np.float32)
    want_bf = np.array(mx.array(want_f32, dtype=mx.bfloat16).astype(mx.float32))
    got_bf = np.array(y_bf.astype(mx.float32))
    np.testing.assert_allclose(got_bf, want_bf, rtol=1e-2, atol=1e-4)

    # Capture MSL spec without polluting `_rotary_kernel`'s lru_cache and verify zero-spill compilation (incl. MULTI=true).
    from fast_shared import spill_guard as sg

    recs = sg._capture_kernels(lambda: qsa._rotary_kernel.__wrapped__())
    assert len(recs) == 1
    rec = recs[0]
    assert rec["name"] == "qwen4_mrope"
    assert list(rec["input_names"]) == ["x", "positions", "w_u32", "selector"]
    assert "TWO_PI_OVER_2P64" in rec["header"]
    assert "metal::sincos" in rec["source"]
    assert "as_type<long>" in rec["source"]

    if os.environ.get("FAST_SILICON_CPU_ONLY") != "1" and sg.is_metal_compiler_available():
        for multi in ("false", "true"):
            for act in ("bfloat16_t", "float"):
                for half in ("16", "32", "64"):
                    tdefs = {"ACT": act, "HALF": half, "MULTI": multi}
                    bov = {
                        "x": f"const device {act}*",
                        "positions": "const device int*",
                        "w_u32": "const device uint*",
                        "selector": "const device int*",
                        "y": f"device {act}*",
                    }
                    msl = sg.build_standalone_msl(
                        "qwen4_mrope",
                        rec["header"],
                        rec["source"],
                        rec["input_names"],
                        rec["output_names"],
                        t_metal=act,
                        template_defs=tdefs,
                        buf_overrides=bov,
                    )
                    const_msl = sg.build_standalone_msl(
                        "qwen4_mrope",
                        rec["header"],
                        rec["source"],
                        rec["input_names"],
                        rec["output_names"],
                        t_metal=act,
                        template_defs=tdefs,
                        buf_overrides=bov,
                        input_address_space="constant",
                    )
                    res = sg.compile_and_inspect_msl(
                        msl,
                        "qwen4_mrope",
                        const_msl_source=const_msl,
                        label=f"qwen4_mrope_{act}_h{half}_m{multi}",
                    )
                    assert res.compile_ok, res.compile_error
                    assert res.spill_bytes == 0, f"{res.label}: spill_bytes={res.spill_bytes}"
                    assert not res.const_device_violation, f"{res.label}: const_device_violation"
