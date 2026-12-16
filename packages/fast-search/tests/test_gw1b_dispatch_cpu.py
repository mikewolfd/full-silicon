"""Pure-CPU unit tests for `gw1b_4bq_dense_fused_topk_metal` dispatch (`fs-bspv`).

Zero MLX imports: verifies `(eff_p, eff_m)` selection, `gpu_cores` scaling, grid/threadgroup
sizing, small/large `N` clamping, odd batch sizes, large `k` scaling, explicit overrides,
Stage-2 `argpartition` top-K selection, and boundary guards without polluting `sys.modules`
with `mlx`.
"""

from __future__ import annotations

import math
import sys
from typing import Any

import numpy as np
import pytest

from fast_search.codecs import gw1b
from fast_search.codecs.gw1b import (
    _resolve_gw1b_4bq_fused_topk_dispatch,
    gw1b_4bq_dense_fused_topk_metal,
)


class _FakeMX:
    """Minimal pure-NumPy MLX stand-in to verify Metal kernel dispatch without importing MLX."""

    uint32 = np.uint32
    uint64 = np.uint64
    float32 = np.float32

    @staticmethod
    def zeros(shape: tuple[int, ...], dtype: Any = np.float32) -> np.ndarray:
        return np.zeros(shape, dtype=dtype)

    @staticmethod
    def array(val: Any, dtype: Any = None) -> np.ndarray:
        return np.asarray(val, dtype=dtype)

    @staticmethod
    def contiguous(arr: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(arr)

    @staticmethod
    def argpartition(arr: np.ndarray, kth: int, axis: int = -1) -> np.ndarray:
        return np.argpartition(arr, kth=kth, axis=axis)

    @staticmethod
    def take_along_axis(arr: np.ndarray, indices: np.ndarray, axis: int = -1) -> np.ndarray:
        return np.take_along_axis(arr, indices, axis=axis)


def test_pure_cpu_dispatch_does_not_import_mlx() -> None:
    """Importing and running pure-CPU dispatch resolution must never pull `mlx` into `sys.modules`."""
    assert "mlx" not in sys.modules
    assert _resolve_gw1b_4bq_fused_topk_dispatch(1, 248_320, 256, 16) == (128, 2)
    assert "mlx" not in sys.modules


@pytest.mark.parametrize(
    ("n_q", "expected_p"),
    [
        (1, 128),
        (2, 64),
        (3, 64),
        (4, 64),
        (7, 32),
        (8, 32),
        (16, 32),
        (32, 16),
    ],
)
@pytest.mark.parametrize("n_vecs", [65_536, 248_320, 1_000_000])
@pytest.mark.parametrize("vecs_per_tg", [16, 32])
def test_dispatch_large_n_targets_and_no_m8_cliff(
    n_q: int,
    expected_p: int,
    n_vecs: int,
    vecs_per_tg: int,
) -> None:
    """Large-N dispatch selects p_split=128/m=2 at B=1, p_split=32/m=2 at B=8, and never spills to m=8."""
    for eff_k in (10, 64, 128, 256):
        eff_p, eff_m = _resolve_gw1b_4bq_fused_topk_dispatch(n_q, n_vecs, eff_k, vecs_per_tg)
        assert eff_p == expected_p
        assert eff_m == 2
        assert eff_p * vecs_per_tg * eff_m >= max(eff_k * 2, 64)


def test_dispatch_gpu_cores_scaling_for_base_vs_wide_silicon() -> None:
    """<=12-core GPUs (Base M4/M5) use p_split=48 at B=1; >12-core and None keep p_split=128."""
    for gpu_cores, exp_b1_p in ((8, 48), (10, 48), (12, 48), (13, 128), (20, 128), (40, 128), (None, 128)):
        assert _resolve_gw1b_4bq_fused_topk_dispatch(1, 248_320, 256, 16, gpu_cores=gpu_cores) == (exp_b1_p, 2)
        assert _resolve_gw1b_4bq_fused_topk_dispatch(1, 500_000, 128, 16, gpu_cores=gpu_cores) == (exp_b1_p, 2)
        assert _resolve_gw1b_4bq_fused_topk_dispatch(1, 100_000, 64, 16, gpu_cores=gpu_cores) == (exp_b1_p, 2)
        # B >= 2 tiers remain invariant across GPU core counts.
        assert _resolve_gw1b_4bq_fused_topk_dispatch(2, 248_320, 256, 16, gpu_cores=gpu_cores) == (64, 2)
        assert _resolve_gw1b_4bq_fused_topk_dispatch(8, 248_320, 256, 16, gpu_cores=gpu_cores) == (32, 2)
        assert _resolve_gw1b_4bq_fused_topk_dispatch(16, 248_320, 256, 16, gpu_cores=gpu_cores) == (32, 2)
        assert _resolve_gw1b_4bq_fused_topk_dispatch(32, 248_320, 256, 16, gpu_cores=gpu_cores) == (16, 2)

    # Large k on a 10-core GPU still scales eff_p up past 48 instead of escalating eff_m.
    assert _resolve_gw1b_4bq_fused_topk_dispatch(1, 248_320, 1024, 16, gpu_cores=10) == (64, 2)
    # Small N on a 10-core GPU still clamps to max_useful_p.
    assert _resolve_gw1b_4bq_fused_topk_dispatch(1, 100, 32, 16, gpu_cores=10) == (7, 2)
    # Invalid gpu_cores values raise ValueError.
    with pytest.raises(ValueError, match="gpu_cores"):
        _resolve_gw1b_4bq_fused_topk_dispatch(1, 1024, 32, 16, gpu_cores=0)
    with pytest.raises(ValueError, match="gpu_cores"):
        _resolve_gw1b_4bq_fused_topk_dispatch(1, 1024, 32, 16, gpu_cores=-4)
    with pytest.raises(ValueError, match="gpu_cores"):
        _resolve_gw1b_4bq_fused_topk_dispatch(1, 1024, 32, 16, gpu_cores=True)


def test_dispatch_large_batch_gt_32_and_direct_k_clamping() -> None:
    """Verify n_q > 32 tier (`target_p=8`) and direct `eff_k > n_vecs` clamping."""
    # n_q > 32 with small k uses target_p=8 and eff_m=2.
    assert _resolve_gw1b_4bq_fused_topk_dispatch(64, 248_320, 10, 16) == (8, 2)
    assert _resolve_gw1b_4bq_fused_topk_dispatch(64, 248_320, 128, 16) == (8, 2)
    # n_q > 32 with k=256 scales eff_p to 16 while keeping eff_m=2.
    assert _resolve_gw1b_4bq_fused_topk_dispatch(64, 248_320, 256, 16) == (16, 2)
    # Direct call with eff_k > n_vecs clamps k_clamped = min(eff_k, n_vecs).
    assert _resolve_gw1b_4bq_fused_topk_dispatch(8, 100, 500, 16) == (7, 2)
    assert _resolve_gw1b_4bq_fused_topk_dispatch(1, 10, 100, 16) == (1, 2)


@pytest.mark.parametrize("n_q", [1, 2, 3, 4, 7, 8, 16, 32, 64])
@pytest.mark.parametrize("n_vecs", [1, 5, 16, 17, 63, 100, 256, 512, 1024, 2048])
@pytest.mark.parametrize("vecs_per_tg", [16, 32])
def test_dispatch_small_n_clamped_and_lossless(
    n_q: int,
    n_vecs: int,
    vecs_per_tg: int,
) -> None:
    """Small N never launches idle threadgroups beyond ceil(N / vecs_per_tg) and stays at m=2."""
    max_useful_p = math.ceil(n_vecs / vecs_per_tg)
    for k_req in (1, 10, 32, 128, n_vecs, n_vecs + 50):
        eff_k = min(k_req, n_vecs)
        eff_p, eff_m = _resolve_gw1b_4bq_fused_topk_dispatch(n_q, n_vecs, eff_k, vecs_per_tg)
        assert 1 <= eff_p <= max_useful_p
        assert eff_m == 2
        assert eff_p * vecs_per_tg * eff_m >= eff_k
        # Either the 2x candidate margin holds, or every subwarp visits <= 1 vector (lossless).
        assert (eff_p * vecs_per_tg * eff_m >= max(eff_k * 2, 64)) or (eff_p == max_useful_p)


@pytest.mark.parametrize("n_q", [1, 2, 3, 4, 7, 8, 16, 32, 64])
@pytest.mark.parametrize("eff_k", [256, 512, 1024, 4096])
def test_dispatch_large_k_scales_p_instead_of_spilling_m(n_q: int, eff_k: int) -> None:
    """Large k scales eff_p upward while keeping eff_m=2 so register-spill m=8 never triggers automatically."""
    n_vecs = 248_320
    vecs_per_tg = 16
    eff_p, eff_m = _resolve_gw1b_4bq_fused_topk_dispatch(n_q, n_vecs, eff_k, vecs_per_tg)
    assert eff_m == 2
    assert eff_p * vecs_per_tg * eff_m >= eff_k * 2
    assert eff_p <= math.ceil(n_vecs / vecs_per_tg)


def test_dispatch_explicit_overrides_and_validation() -> None:
    """Explicit p_split/m_per_subwarp overrides work (for ABBA sweeps), and invalid inputs raise."""
    # Exact historical buggy configs remain callable via explicit overrides for paired ABBA verification.
    assert _resolve_gw1b_4bq_fused_topk_dispatch(1, 248_320, 256, 16, p_split=32, m_per_subwarp=2) == (32, 2)
    assert _resolve_gw1b_4bq_fused_topk_dispatch(8, 248_320, 256, 16, p_split=4, m_per_subwarp=8) == (4, 8)
    # Explicit small p_split with m=None preserves fallback escalation for pinned callers.
    assert _resolve_gw1b_4bq_fused_topk_dispatch(8, 248_320, 256, 16, p_split=4) == (4, 8)
    assert _resolve_gw1b_4bq_fused_topk_dispatch(8, 248_320, 128, 16, p_split=4) == (4, 4)
    # Explicit p_split >= max_useful_p with m_per_subwarp=None keeps eff_m=2 even if 2*eff_p*vpt < 64.
    assert _resolve_gw1b_4bq_fused_topk_dispatch(1, 10, 10, 16, p_split=1) == (1, 2)
    assert _resolve_gw1b_4bq_fused_topk_dispatch(4, 16, 16, 16, p_split=2) == (2, 2)
    # Explicit non-power-of-two p_split (e.g. 3, 7) is honored cleanly.
    assert _resolve_gw1b_4bq_fused_topk_dispatch(1, 248_320, 32, 16, p_split=3) == (3, 2)
    assert _resolve_gw1b_4bq_fused_topk_dispatch(4, 248_320, 64, 16, p_split=7) == (7, 2)
    assert _resolve_gw1b_4bq_fused_topk_dispatch(8, 248_320, 256, 16, p_split=3) == (3, 8)
    # Non-positive p_split clamps to >= 1 and satisfies capacity guard eff_p * vpt * eff_m >= eff_k.
    eff_p, eff_m = _resolve_gw1b_4bq_fused_topk_dispatch(1, 1000, 1000, 16, p_split=0, m_per_subwarp=2)
    assert eff_m == 2
    assert eff_p * 16 * eff_m >= 1000
    # Explicit m_per_subwarp validation & non-positive dimensions validation.
    with pytest.raises(ValueError, match="m_per_subwarp"):
        _resolve_gw1b_4bq_fused_topk_dispatch(1, 1024, 32, 16, m_per_subwarp=3)
    with pytest.raises(ValueError, match="positive"):
        _resolve_gw1b_4bq_fused_topk_dispatch(0, 1024, 32, 16)
    with pytest.raises(ValueError, match="positive"):
        _resolve_gw1b_4bq_fused_topk_dispatch(1, 0, 32, 16)
    with pytest.raises(ValueError, match="positive"):
        _resolve_gw1b_4bq_fused_topk_dispatch(1, 1024, 0, 16)
    with pytest.raises(ValueError, match="positive"):
        _resolve_gw1b_4bq_fused_topk_dispatch(1, 1024, -5, 16)
    with pytest.raises(ValueError, match="positive"):
        _resolve_gw1b_4bq_fused_topk_dispatch(1, 1024, 32, 0)
    with pytest.raises(ValueError, match="positive"):
        _resolve_gw1b_4bq_fused_topk_dispatch(1, 1024, 32, -16)


@pytest.mark.parametrize(
    ("n_q", "n_vecs", "dim", "k", "gpu_cores", "expected_p", "expected_m"),
    [
        (1, 248_320, 2048, 256, 20, 128, 2),
        (1, 248_320, 2048, 256, 10, 48, 2),
        (1, 248_320, 2048, 256, None, 128, 2),
        (2, 248_320, 2048, 256, 20, 64, 2),
        (3, 248_320, 1024, 64, 10, 64, 2),
        (4, 248_320, 1024, 128, 20, 64, 2),
        (7, 248_320, 1024, 128, 10, 32, 2),
        (8, 248_320, 2048, 256, 20, 32, 2),
        (8, 248_320, 2048, 256, 10, 32, 2),
        (16, 248_320, 2048, 256, 20, 32, 2),
        (32, 248_320, 2048, 256, 10, 16, 2),
        (1, 1024, 384, 32, 20, 32, 2),  # vecs_per_tg=32 -> max_useful_p=32
        (8, 100, 512, 32, 20, 7, 2),    # vecs_per_tg=16 -> max_useful_p=7
        (1, 5, 512, 10, 10, 1, 2),      # k clamped to n_vecs=5, max_useful_p=1
    ],
)
def test_metal_wrapper_passes_expected_grid_cfg_and_shapes_cpu(
    monkeypatch: pytest.MonkeyPatch,
    n_q: int,
    n_vecs: int,
    dim: int,
    k: int,
    gpu_cores: int | None,
    expected_p: int,
    expected_m: int,
) -> None:
    """Verify `gw1b_4bq_dense_fused_topk_metal` forwards exact grid, threadgroup, cfg, shapes, and top-K values."""
    captured: dict[str, Any] = {}
    n_words = dim // 32
    lanes = 8 if (n_words % 8 == 0) else 4
    expected_vpt = 4 * (32 // lanes)
    rng = np.random.default_rng(1000 + n_q * 31 + k)

    def _fake_build(d: int, *, m_per_subwarp: int = 2, smaller_id_wins: bool = True) -> tuple[Any, int]:
        captured["build"] = (d, m_per_subwarp, smaller_id_wins)

        def _fake_kern(
            *,
            inputs: list[Any],
            output_shapes: list[tuple[int, ...]],
            output_dtypes: list[Any],
            grid: tuple[int, int, int],
            threadgroup: tuple[int, int, int],
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            captured["cfg"] = int(inputs[5][0])
            captured["output_shapes"] = output_shapes
            captured["grid"] = grid
            captured["threadgroup"] = threadgroup
            q_out, n_raw = output_shapes[0]
            # Shuffled unique uint64 keys per row so Stage-2 argpartition correctness is verified.
            keys = np.empty((q_out, n_raw), dtype=np.uint64)
            scores = np.empty((q_out, n_raw), dtype=np.float32)
            ids = np.empty((q_out, n_raw), dtype=np.uint32)
            for qi in range(q_out):
                perm = rng.permutation(n_raw).astype(np.uint64) + np.uint64(1)
                keys[qi] = perm
                scores[qi] = perm.astype(np.float32) * np.float32(0.01)
                ids[qi] = perm.astype(np.uint32)
            captured["raw_keys"] = keys
            captured["raw_scores"] = scores
            captured["raw_ids"] = ids
            return keys, scores, ids

        return _fake_kern, expected_vpt

    monkeypatch.setattr(gw1b, "_resolve_use_metal", lambda _use: _FakeMX)
    monkeypatch.setattr(gw1b, "_detect_apple_gpu_cores", lambda: gpu_cores)
    monkeypatch.setattr(gw1b, "_build_gw1b_4bq_dense_fused_topk_kernel", _fake_build)

    q_planes = np.zeros((n_q, 4, n_words), dtype=np.uint32)
    q_delta = np.ones((n_q,), dtype=np.float32)
    q_const = np.zeros((n_q,), dtype=np.float32)
    d_bits = np.zeros((n_vecs, n_words), dtype=np.uint32)
    d_norms = np.ones((n_vecs,), dtype=np.float16)

    ids, scores = gw1b_4bq_dense_fused_topk_metal(q_planes, q_delta, q_const, d_bits, d_norms, dim, k=k)
    eff_k = min(k, n_vecs)
    expected_n_raw = expected_p * expected_vpt * expected_m

    assert captured["build"] == (dim, expected_m, True)
    assert captured["cfg"] == expected_p
    assert captured["grid"] == (expected_p * 128, n_q, 1)
    assert captured["threadgroup"] == (128, 1, 1)
    assert captured["output_shapes"] == [(n_q, expected_n_raw)] * 3
    assert ids.shape == (n_q, eff_k)
    assert scores.shape == (n_q, eff_k)
    # Verify Stage-2 argpartition actually selected the exact top-eff_k keys and matched scores.
    expected_top_ids = np.arange(expected_n_raw - eff_k + 1, expected_n_raw + 1, dtype=np.uint32)
    for qi in range(n_q):
        np.testing.assert_array_equal(np.sort(ids[qi]), expected_top_ids)
        np.testing.assert_allclose(scores[qi], ids[qi].astype(np.float32) * np.float32(0.01), rtol=0.0, atol=1e-6)
    assert "mlx" not in sys.modules


def test_metal_wrapper_zero_edge_cases_and_exact_n_raw_branch_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify early returns for empty B/N/k and direct return when n_raw == eff_k."""
    monkeypatch.setattr(gw1b, "_resolve_use_metal", lambda _use: _FakeMX)

    q_planes0 = np.zeros((0, 4, 16), dtype=np.uint32)
    q_delta0 = np.zeros((0,), dtype=np.float32)
    q_const0 = np.zeros((0,), dtype=np.float32)
    d_bits = np.zeros((32, 16), dtype=np.uint32)
    d_norms = np.ones((32,), dtype=np.float16)

    ids0, sc0 = gw1b_4bq_dense_fused_topk_metal(q_planes0, q_delta0, q_const0, d_bits, d_norms, 512, k=8)
    assert ids0.shape == (0, 8) and sc0.shape == (0, 8)

    q_planes1 = np.zeros((2, 4, 16), dtype=np.uint32)
    q_delta1 = np.ones((2,), dtype=np.float32)
    q_const1 = np.zeros((2,), dtype=np.float32)
    ids_k0, sc_k0 = gw1b_4bq_dense_fused_topk_metal(q_planes1, q_delta1, q_const1, d_bits, d_norms, 512, k=0)
    assert ids_k0.shape == (2, 0) and sc_k0.shape == (2, 0)

    ids_n0, sc_n0 = gw1b_4bq_dense_fused_topk_metal(
        q_planes1, q_delta1, q_const1, np.zeros((0, 16), dtype=np.uint32), np.zeros((0,), dtype=np.float16), 512, k=8
    )
    assert ids_n0.shape == (2, 0) and sc_n0.shape == (2, 0)

    # n_raw == eff_k == 32 (p_split=1, vpt=16, m=2) exercises the direct-return branch without argpartition.
    def _fake_build_exact(_d: int, *, m_per_subwarp: int = 2, smaller_id_wins: bool = True) -> tuple[Any, int]:
        def _fake_kern(**kwargs: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            q_out, n_raw = kwargs["output_shapes"][0]
            return (
                np.ones((q_out, n_raw), dtype=np.uint64),
                np.full((q_out, n_raw), 0.5, dtype=np.float32),
                np.broadcast_to(np.arange(n_raw, dtype=np.uint32), (q_out, n_raw)).copy(),
            )

        return _fake_kern, 16

    monkeypatch.setattr(gw1b, "_build_gw1b_4bq_dense_fused_topk_kernel", _fake_build_exact)
    ids_eq, sc_eq = gw1b_4bq_dense_fused_topk_metal(
        q_planes1, q_delta1, q_const1, d_bits, d_norms, 512, k=32, p_split=1, m_per_subwarp=2
    )
    assert ids_eq.shape == (2, 32)
    assert sc_eq.shape == (2, 32)
    np.testing.assert_array_equal(ids_eq[0], np.arange(32, dtype=np.uint32))
    assert "mlx" not in sys.modules
