"""Pure-CPU tests for `fs-2bq2`: GPU tile assembly, adaptive UMA scratch, and modular M-RoPE phase."""

from __future__ import annotations

import math
import os
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from fast_qwen4 import _decode_kernels as q4d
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


def _gpu_available() -> bool:
    return (
        os.environ.get("FAST_SILICON_CPU_ONLY") != "1"
        and os.environ.get("MLX_DEFAULT_DEVICE", "").strip().lower() != "cpu"
        and bool(mx.metal.is_available())
    )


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


def test_resolve_qsa_indexer_scratch_forwarding_and_huge_host_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify huge host ints avoid float overflow and partial headroom calls keep `host_bytes=None`."""
    assert resolve_qsa_indexer_scratch_config(host_bytes=1 << 2000, uma_headroom_bytes=8 << 30) == (
        128 << 20,
        256,
    )

    seen_calls: list[dict[str, Any]] = []

    def _spy_headroom(**kwargs: Any) -> int:
        seen_calls.append(dict(kwargs))
        return 2 << 30

    monkeypatch.setattr(qim, "host_phys_memory_bytes", lambda default=0: 48 << 30)
    monkeypatch.setattr(qim, "estimate_uma_headroom_bytes", _spy_headroom)
    assert resolve_qsa_indexer_scratch_config(available_bytes=2 << 30) == (64 << 20, 256)
    assert seen_calls[-1] == {
        "host_bytes": None,
        "used_bytes": None,
        "available_bytes": 2 << 30,
        "respect_env": True,
    }
    assert resolve_qsa_indexer_scratch_config(used_bytes=1 << 30) == (64 << 20, 256)
    assert seen_calls[-1] == {
        "host_bytes": None,
        "used_bytes": 1 << 30,
        "available_bytes": None,
        "respect_env": True,
    }
    assert resolve_qsa_indexer_scratch_config(host_bytes=48 << 30, available_bytes=2 << 30) == (
        64 << 20,
        256,
    )
    assert seen_calls[-1]["host_bytes"] == 48 << 30
    assert seen_calls[-1]["respect_env"] is False


def test_select_topk_mx_complete_clamping_and_conflict_validation_cpu() -> None:
    """Verify `mx.array` `complete` clamping (`int64 ±1e12`, `uint64`, `INT32_MIN`, `int8`), dtype rejection, and host conflict."""
    b_sz, t_sz, n_sz, k_top = 1, 4, 24, 6
    rng = np.random.default_rng(314)
    q = mx.array(rng.normal(scale=0.5, size=(b_sz, 2, t_sz, 8)), dtype=mx.bfloat16)
    k_pool = mx.array(rng.normal(scale=0.5, size=(b_sz, n_sz, 8)), dtype=mx.bfloat16)

    cases = [
        (
            mx.array(np.array([[-10**12, 0, 5, 10**12]], dtype=np.int64), dtype=mx.int64),
            np.array([[0, 0, 5, n_sz]], dtype=np.int32),
        ),
        (
            mx.array(np.array([[0, 5, (1 << 63) + 7, (1 << 64) - 1]], dtype=np.uint64), dtype=mx.uint64),
            np.array([[0, 5, n_sz, n_sz]], dtype=np.int32),
        ),
        (
            mx.array(np.array([[-(1 << 31), -1, 10, (1 << 31) - 1]], dtype=np.int32), dtype=mx.int32),
            np.array([[0, 0, 10, n_sz]], dtype=np.int32),
        ),
        (
            mx.array(np.array([[-10, 0, 7, 127]], dtype=np.int8), dtype=mx.int8),
            np.array([[0, 0, 7, n_sz]], dtype=np.int32),
        ),
    ]
    for comp_mx, exp_comp in cases:
        ref_sc = np.array(qim._reference_score_and_mask(q, k_pool, mx.array(exp_comp)), dtype=np.float32)
        # Exercise: (a) <= 8 MiB auto fast path, (b) explicit single-shot, (c) chunked + streaming.
        for kwargs in (
            {},
            {"max_scratch_bytes": 1 << 20},
            {"max_t_chunk": 2, "max_scratch_bytes": 4096, "stream_n_chunk": 8},
        ):
            got = fused_qsa_indexer_select_topk_metal(q, k_pool, comp_mx, k=k_top, **kwargs)
            _assert_exact_topk_parity(got, ref_sc, exp_comp, k_top)
        # (d) n_sz <= k path
        k_short = k_pool[:, :4, :]
        exp_short = np.clip(exp_comp, 0, 4)
        ref_short = np.array(qim._reference_score_and_mask(q, k_short, mx.array(exp_short)), dtype=np.float32)
        got_short = fused_qsa_indexer_select_topk_metal(q, k_short, comp_mx, k=k_top)
        _assert_exact_topk_parity(got_short, ref_short, exp_short, k_top)

    # Direct `_stream_topk_over_n_tiles` defense in depth against `INT32_MIN` underflow.
    comp_min = mx.array([[-(1 << 31), -(1 << 31), 3, 10]], dtype=mx.int32)
    exp_min = np.array([[0, 0, 3, 10]], dtype=np.int32)
    ref_min = np.array(qim._reference_score_and_mask(q, k_pool, mx.array(exp_min)), dtype=np.float32)
    got_min = qim._stream_topk_over_n_tiles(q, k_pool, comp_min, k=k_top, n_eff=n_sz, n_chunk=8, force_metal=False)
    _assert_exact_topk_parity(got_min, ref_min, exp_min, k_top)

    # Reject mx.bool_ and floating mx.array complete (including on empty T=0).
    for bad_dt in (mx.bool_, mx.float32, mx.bfloat16):
        with pytest.raises(TypeError, match="integer dtype"):
            fused_qsa_indexer_select_topk_metal(q, k_pool, mx.zeros((b_sz, t_sz), dtype=bad_dt), k=k_top)
        with pytest.raises(TypeError, match="integer dtype"):
            fused_qsa_indexer_select_topk_metal(
                mx.zeros((1, 2, 0, 8), dtype=mx.bfloat16),
                k_pool,
                mx.zeros((1, 0), dtype=bad_dt),
                k=k_top,
            )

    # Reject host `complete` combined with `complete_host` or `max_complete`.
    for host_comp in (n_sz, [n_sz] * t_sz, np.full((b_sz, t_sz), n_sz, dtype=np.int32)):
        with pytest.raises(ValueError, match="only be passed when complete is an mx.array"):
            fused_qsa_indexer_select_topk_metal(q, k_pool, host_comp, k=k_top, complete_host=n_sz)
        with pytest.raises(ValueError, match="only be passed when complete is an mx.array"):
            fused_qsa_indexer_select_topk_metal(q, k_pool, host_comp, k=k_top, max_complete=n_sz)

    # Reject bool/float max_complete ndarray with TypeError, non-1D integer ndarray with ValueError.
    comp_ok = mx.full((b_sz, t_sz), n_sz, dtype=mx.int32)
    for bad_mc in (np.array([True], dtype=np.bool_), np.array([1.0], dtype=np.float32)):
        with pytest.raises(TypeError, match="integer dtype"):
            fused_qsa_indexer_select_topk_metal(q, k_pool, comp_ok, k=k_top, max_complete=bad_mc)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="1D"):
        fused_qsa_indexer_select_topk_metal(
            q, k_pool, comp_ok, k=k_top, max_complete=np.array([[n_sz]], dtype=np.int32)  # type: ignore[arg-type]
        )


def test_select_topk_bounded_inflight_scratch_across_batches_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify unevaluated score scratch tracks exact evaluated tile IDs and applies `6x` fallback weighting."""
    budget = 4096
    orig_score = qim.fused_qsa_indexer_score_and_mask_metal
    orig_topk = qim._select_topk_from_scores
    orig_eval = qim.mx.eval

    for use_hist11 in (True, False):
        live_tiles: dict[int, int] = {}
        inflight_score_bytes: list[int] = []
        peak_bytes = 0
        max_live_count = 0
        eval_calls = 0

        def _spy_score(qs: mx.array, ks: mx.array, cs: mx.array, *, force_metal: bool = False) -> mx.array:
            nonlocal peak_bytes, max_live_count
            tile_b = int(qs.shape[0]) * int(qs.shape[2]) * int(ks.shape[1]) * 4
            inflight_score_bytes.append(tile_b)
            peak_bytes = max(peak_bytes, sum(live_tiles.values()) + sum(inflight_score_bytes))
            max_live_count = max(max_live_count, len(live_tiles) + len(inflight_score_bytes))
            return orig_score(qs, ks, cs, force_metal=force_metal)

        def _spy_topk(scores: mx.array, complete: mx.array, k: int) -> mx.array:
            blk = _argpartition_topk_fallback(scores, complete, k, stable_ties=True)
            if inflight_score_bytes:
                live_tiles[id(blk)] = inflight_score_bytes.pop(0)
            return blk

        def _spy_eval(*args: Any, **kwargs: Any) -> None:
            nonlocal eval_calls
            eval_calls += 1
            orig_eval(*args, **kwargs)
            for item in args:
                if isinstance(item, (list, tuple)):
                    for sub in item:
                        live_tiles.pop(id(sub), None)
                else:
                    live_tiles.pop(id(item), None)

        monkeypatch.setattr(qim, "should_use_hist11_topk_metal", lambda r, n, k, v=use_hist11: v)
        monkeypatch.setattr(qim, "fused_qsa_indexer_score_and_mask_metal", _spy_score)
        monkeypatch.setattr(qim, "_select_topk_from_scores", _spy_topk)
        monkeypatch.setattr(qim.mx, "eval", _spy_eval)

        for b_sz in (1, 2, 4, 8, 16):
            live_tiles.clear()
            inflight_score_bytes.clear()
            peak_bytes = 0
            max_live_count = 0
            eval_calls = 0
            q = mx.zeros((b_sz, 2, 16, 8), dtype=mx.bfloat16)
            k_pool = mx.zeros((b_sz, 32, 8), dtype=mx.bfloat16)
            # 16 * 32 * 4 = 2048 B base per tile (<= budget=4096); B >= 3 enters chunked path.
            out = fused_qsa_indexer_select_topk_metal(
                q, k_pool, 32, k=4, max_t_chunk=16, max_scratch_bytes=budget
            )
            # Unrelated mx.eval must not falsely clear tracked live tiles.
            before_dummy = dict(live_tiles)
            _spy_eval(mx.array(0, dtype=mx.int32))
            assert live_tiles == before_dummy
            eval_calls -= 1
            orig_eval(out)
            assert out.shape == (b_sz, 16, 4)
            assert peak_bytes <= budget, f"hist11={use_hist11} B={b_sz}: peak={peak_bytes} > {budget}"
            if b_sz >= 3 and not use_hist11:
                # 6x fallback weight (12288 > 4096) flushes each prior tile before the next begins.
                assert max_live_count == 1
                assert eval_calls == b_sz - 1
            elif b_sz >= 4 and use_hist11:
                # 1x hist11 weight allows 2 tiles (4096 B) concurrently before flushing.
                assert max_live_count == 2
                assert eval_calls == (b_sz - 1) // 2
    assert orig_topk is not None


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

    # Verify packed uint32 lo/hi matches uint64 and exact Decimal Q0.64 increment from RoPEProfile FP64 inv_freq.
    from fast_shared.rope_q064 import build_rope_q064_table

    prof = RoPEProfile(name="test", head_dim=head_dim, rope_dims=dims, theta=theta)
    inv_f64 = prof.inv_freq_f64()
    exp_u64, exp_u32 = build_rope_q064_table(inv_f64, exact_decimal=True)
    got_u64 = np.array(rot._phase_inc_u64, dtype=np.uint64)
    got_u32 = np.array(rot._phase_inc_u32, dtype=np.uint32)
    np.testing.assert_array_equal(got_u64, exp_u64)
    np.testing.assert_array_equal(got_u32, exp_u32)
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
    assert "rope_q064_sincos_i32" in rec["header"]
    assert "rope_q064_sincos_i32" in rec["source"]
    assert "rope_q064_load_step2" in rec["source"]
    assert "metal::sincos" not in rec["source"]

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


def test_qwen4_mrope_small_theta_u64_msb_shapeless_and_qsa_prep_contract_cpu() -> None:
    """Verify `theta=0.1` (`w_u64 >= 2**63`), shapeless `_modular_phase_rad`, and `qsa_prep_b1` Q0.64 parity contract."""
    rot = qsa.Qwen4RotaryEmbedding(4, theta=0.1)
    u64 = np.array(rot._phase_inc_u64, dtype=np.uint64)
    assert np.any(u64 >= np.uint64(1 << 63)), f"expected w_u64 >= 2^63 for theta=0.1, got {u64}"

    inv_f64 = 1.0 / (0.1 ** (np.arange(0, 4, 2, dtype=np.float64) / 4.0))
    for shp in ((1, 3, 1), (2, 7, 2), (1, 0, 1)):
        if shp[1] == 0:
            p_np = np.zeros(shp, dtype=np.int32)
        elif shp == (1, 3, 1):
            p_np = np.array([[[-524_001], [0], [1_048_576]]], dtype=np.int32)
        else:
            p_np = np.broadcast_to(
                np.array([-13, -1, 0, 1, 7, 524_001, 1_048_001], dtype=np.int32)[None, :, None],
                shp,
            ).copy()
        ang = np.array(qsa._modular_phase_rad(mx.array(p_np), rot._phase_inc_u64), dtype=np.float64)
        if shp[1] > 0:
            ref = p_np.astype(np.float64) * inv_f64
            assert float(np.max(np.abs(np.cos(ang) - np.cos(ref)))) <= 1e-5
            assert float(np.max(np.abs(np.sin(ang) - np.sin(ref)))) <= 1e-5

    # Verify qsa_prep_b1 and qwen4_mrope share the exact same Q0.64 constant, w_u32 input, and MSL phase math.
    assert qsa._TWO_PI_OVER_2P64 == q4d._TWO_PI_OVER_2P64
    from fast_shared import spill_guard as sg

    prep_recs = sg._capture_kernels(lambda: q4d._kernel.__wrapped__("qsa_prep"))
    assert len(prep_recs) == 1
    prep = prep_recs[0]
    assert list(prep["input_names"]) == ["q_gate", "k_raw", "q_scale", "k_scale", "w_u32", "pos_arr"]
    assert "rope_q064_sincos_i32" in prep["header"]
    assert "rope_q064_load_step2" in prep["source"]
    assert "rope_q064_sincos_i32" in prep["source"]
    assert "metal::sincos" not in prep["source"]

    # Confirm both kernels share identical Q0.64 angle simulation at 524K and 1M.
    rot64 = qsa.Qwen4RotaryEmbedding(64)
    w_u32 = np.array(rot64._phase_inc_u32, dtype=np.uint32)
    w64 = w_u32[0::2].astype(np.uint64) | (w_u32[1::2].astype(np.uint64) << np.uint64(32))
    pos = np.array([-13, 0, 524_001, 1_048_001], dtype=np.int32)
    with np.errstate(over="ignore"):
        ang_sim = (
            (pos.astype(np.int64).astype(np.uint64)[:, None] * w64[None, :]).view(np.int64).astype(np.float32)
            * np.float32(q4d._TWO_PI_OVER_2P64)
        ).astype(np.float32)
    ang_mrope = np.array(qsa._modular_phase_rad(mx.array(pos)[:, None], rot64._phase_inc_u64), dtype=np.float32)
    np.testing.assert_array_equal(ang_sim, ang_mrope)


@pytest.mark.skipif(
    not _gpu_available(),
    reason="Requires Metal GPU (FAST_SILICON_CPU_ONLY=1 or Metal unavailable)",
)
def test_fs_2bq2_mrope_stream_topk_and_qsa_prep_b1_parity_gpu() -> None:
    """Guarded GPU parity for `qwen4_mrope` (1D/3D), `_stream_topk_over_n_tiles` uint64 merge, and `qsa_prep_b1`."""
    from fast_qwen4.hc import Qwen4RMSNorm

    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        # 1. qwen4_mrope GPU FP64 parity (1D & 3D, negative, 524,001, 1,048,001, 1,048,576).
        rot = qsa.Qwen4RotaryEmbedding(64)
        inv_f64 = 1.0 / (10_000_000.0 ** (np.arange(0, 64, 2, dtype=np.float64) / 64.0))
        pos_1d = np.array([-524_001, -13, 0, 1, 524_001, 1_048_001, 1_048_576], dtype=np.int32)
        pos_2d = np.stack([pos_1d, pos_1d[::-1]], axis=0)
        pos_3d = np.stack([pos_2d, pos_2d + 524_001, -pos_2d - 13], axis=0)
        rng = np.random.default_rng(20261215)
        x_np = rng.normal(scale=1.0, size=(2, 3, len(pos_1d), 128)).astype(np.float32)
        x_mx = mx.array(x_np)
        sel = np.array(rot.selector, dtype=np.int32)
        for pos_case in (pos_1d, pos_3d):
            y_gpu = rot(x_mx, mx.array(pos_case, dtype=mx.int32))
            mx.eval(y_gpu)
            if pos_case.ndim == 1:
                p_exp = np.broadcast_to(pos_case[None, :, None], (2, len(pos_1d), 32))
            else:
                p_exp = pos_case[sel].transpose(1, 2, 0)
            ang = p_exp.astype(np.float64)[:, None] * inv_f64[None, None, None]
            x64 = x_np.astype(np.float64)
            want = np.concatenate(
                [
                    x64[..., :32] * np.cos(ang) - x64[..., 32:64] * np.sin(ang),
                    x64[..., 32:64] * np.cos(ang) + x64[..., :32] * np.sin(ang),
                    x64[..., 64:],
                ],
                axis=-1,
            )
            got = np.array(y_gpu, dtype=np.float64)
            assert float(np.max(np.abs(got[..., :64] - want[..., :64]))) <= 1e-5
            np.testing.assert_array_equal(got[..., 64:], x_np[..., 64:].astype(np.float64))

        # 2. _stream_topk_over_n_tiles uint64 argpartition parity with exact ties across tile boundary.
        q_s = -mx.ones((1, 2, 6, 8), dtype=mx.float32)
        k_s_np = np.ones((1, 64, 8), dtype=np.float32)
        k_s_np[:, [7, 15, 16, 31, 32, 60], :] = -1.5
        k_s = mx.array(k_s_np)
        c_s_np = np.array([[0, 3, 16, 32, 61, 64]], dtype=np.int32)
        ref_sc = np.array(qim._reference_score_and_mask(q_s, k_s, mx.array(c_s_np)), dtype=np.float32)
        got_s = qim._stream_topk_over_n_tiles(
            q_s, k_s, mx.array(c_s_np), k=6, n_eff=64, n_chunk=16, force_metal=False
        )
        _assert_exact_topk_parity(got_s, ref_sc, c_s_np, k=6)

        # 3. qsa_prep_b1 bit-exact parity vs Qwen4RotaryEmbedding (qwen4_mrope) at 524K/1M.
        t_len = 5
        q_gate = mx.array(rng.normal(scale=0.3, size=(1, t_len, 16 * 512)), dtype=mx.bfloat16)
        k_raw = mx.array(rng.normal(scale=0.3, size=(1, t_len, 2 * 256)), dtype=mx.bfloat16)
        q_norm = Qwen4RMSNorm(256, eps=1e-6)
        k_norm = Qwen4RMSNorm(256, eps=1e-6)
        q_norm.weight = mx.array(rng.normal(scale=0.3, size=(256,)), dtype=mx.bfloat16)
        k_norm.weight = mx.array(rng.normal(scale=0.3, size=(256,)), dtype=mx.bfloat16)
        pos_b1 = mx.array([[0, 5, 524_001, 1_048_001, -13]], dtype=mx.int32)
        q_got, g_got, k_got = q4d.qsa_prep_b1(
            q_gate, k_raw, q_norm.scale, k_norm.scale, rot._phase_inc_u32, pos_b1[0], 1e-6
        )
        q_raw, g_ref = mx.split(q_gate.reshape(1, t_len, 16, 512), 2, axis=-1)
        q_ref = rot(q_norm(q_raw).transpose(0, 2, 1, 3), pos_b1)
        k_ref = rot(k_norm(k_raw.reshape(1, t_len, 2, 256)).transpose(0, 2, 1, 3), pos_b1).transpose(
            0, 2, 1, 3
        )
        mx.eval(q_got, g_got, k_got, q_ref, g_ref, k_ref)
        np.testing.assert_array_equal(np.array(q_got.view(mx.uint16)), np.array(q_ref.view(mx.uint16)))
        np.testing.assert_array_equal(
            np.array(g_got.view(mx.uint16)), np.array(g_ref.reshape(1, t_len, 4096).view(mx.uint16))
        )
        np.testing.assert_array_equal(np.array(k_got.view(mx.uint16)), np.array(k_ref.view(mx.uint16)))
    finally:
        mx.synchronize()
        mx.clear_cache()
        mx.set_default_device(prev)
