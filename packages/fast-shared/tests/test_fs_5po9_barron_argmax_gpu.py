"""Live Metal GPU parity tests for fs-5po9 argmax-excluded Barron 1-pass & Split-V S1/S2 kernels.

Skips cleanly on hosts without Metal GPU availability. Exercises both Metal kernel paths:
  - 1-pass (`_get_argmax_conf_kernel`): `rows=32` (`parts == 1`) with `V in {1024, 8193}`
    and `rows=9` with `V < 8192`
  - 2-stage Split-V (`_get_argmax_conf_splitv_s1_kernel` + `_get_argmax_conf_splitv_s2_kernel`):
    `rows in {1, 4, 9}` with `V in {8193, 32768}` (`parts >= 2`)

Verifies against both exact FP64 oracle and MLX CPU fallback across:
  - `BF16`, `FP16`, `FP32`
  - Margins `m in [0, 5, 10, 14, 16, 20, 25, 34, 40]` (0 false `lp == 0` collapses, `<= 1e-5` NLL rel err)
  - Cross-partition 2-way & 4-way ties, single-valid `-inf` (first/last slot), all `-inf`,
    `+inf` (1x and 2x across partitions), `NaN` in last partition, all-negative `m=40`, `V=1`,
    empty rows `(0, 16)`, empty vocab `(3, 0)`
  - Piecewise `_am_log1p_nonneg` boundary continuity across `s = 0`, `< 1e-4`, `[1e-4, 0.5)`, `>= 0.5`
"""

from __future__ import annotations

import math
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from fast_shared import argmax as am

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="Metal GPU unavailable")

MARGINS = (0.0, 5.0, 10.0, 14.0, 16.0, 20.0, 25.0, 34.0, 40.0)


@pytest.fixture(autouse=True)
def _force_gpu_device() -> Any:
    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        assert am._can_use_metal_argmax() is True
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(prev)


def _make_zipfian_row_f32(
    rng: np.random.Generator,
    v_dim: int,
    margin: float,
    top1_pos: int = 0,
) -> np.ndarray:
    z = rng.normal(loc=-12.0, scale=2.0, size=v_dim).astype(np.float64)
    runners = np.array(
        [0.0, -1.2, -2.1, -3.0, -3.8, -4.5, -5.2, -6.0, -6.7, -7.4, -8.0, -8.6, -9.2, -9.8, -10.5],
        dtype=np.float64,
    )
    n_run = min(len(runners), max(0, v_dim - 1))
    for k in range(n_run):
        z[(top1_pos + 1 + k) % v_dim] = runners[k]
    z[top1_pos] = float(margin)
    return z.astype(np.float32)


def _fp64_argmax_oracle(z32: np.ndarray) -> dict[str, Any]:
    z64 = np.asarray(z32, dtype=np.float64)
    v_dim = int(z64.size)
    if v_dim == 0 or bool(np.any(np.isnan(z64))):
        return {"idx": -1, "top1": float("nan"), "top2": float("nan"), "lse": float("nan"), "nll_top1": float("nan")}
    if bool(np.any(z64 == np.inf)):
        idx = int(np.argmax(z64))
        other = np.delete(z64, idx)
        top2 = float(np.max(other)) if other.size > 0 else float("-inf")
        return {"idx": idx, "top1": float("inf"), "top2": top2, "lse": float("inf"), "nll_top1": float("inf")}
    fin = np.isfinite(z64)
    if not bool(np.any(fin)):
        return {"idx": 0, "top1": float("-inf"), "top2": float("-inf"), "lse": float("-inf"), "nll_top1": float("inf")}
    idx = int(np.argmax(z64))
    m1 = float(z64[idx])
    other_idx = np.arange(v_dim) != idx
    top2 = float(np.max(z64[other_idx])) if v_dim > 1 else float("-inf")
    other_fin = other_idx & fin
    if bool(np.any(other_fin)):
        ov = z64[other_fin] - m1
        om = float(np.max(ov))
        s_other = float(np.sum(np.exp(ov - om))) * math.exp(om)
        nll_top1 = math.log1p(s_other)
    else:
        nll_top1 = 0.0
    return {"idx": idx, "top1": m1, "top2": top2, "lse": m1 + nll_top1, "nll_top1": nll_top1}


def _rel_err(got: float, ref: float) -> float:
    return abs(got) if ref == 0.0 else abs(got - ref) / abs(ref)


def _run_cpu_fallback(x_dt: mx.array) -> tuple[list[int], np.ndarray]:
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        idx_c, st_c = am.gpu_argmax_conf(x_dt)
        mx.eval(idx_c, st_c)  # guard: allow-eval
        return idx_c.tolist(), np.asarray(st_c)
    finally:
        mx.set_default_device(prev)


@pytest.mark.parametrize(
    ("rows", "v_dim", "expect_split_v"),
    [
        (32, 1024, False),   # 1-pass via V < 8192 & rows >= 32
        (32, 8193, False),   # 1-pass via rows >= 32 on odd V >= 8192
        (1, 8193, True),     # Split-V S1/S2 at B=1 odd V
        (4, 8193, True),     # Split-V S1/S2 at B=4 odd V
        (1, 32768, True),    # Split-V S1/S2 at B=1 large V
        (4, 32768, True),    # Split-V S1/S2 at B=4 large V
    ],
)
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
def test_metal_argmax_conf_1pass_and_splitv_margin_sweep_gpu(
    rows: int,
    v_dim: int,
    expect_split_v: bool,
    dtype: mx.Dtype,
) -> None:
    """Live Metal GPU parity vs FP64 oracle and CPU fallback across 1-pass and Split-V S1/S2."""
    parts = am._select_splitv_parts(rows, v_dim)
    assert (parts > 1) is expect_split_v

    rng = np.random.default_rng(50900 + rows * 31 + v_dim)
    if rows == 1:
        # Exercise every margin in [0..40] at B=1 Split-V individually
        margin_batches = [[m] for m in MARGINS]
    else:
        margin_batches = [[MARGINS[(r + k) % len(MARGINS)] for r in range(rows)] for k in (0, 5)]

    for b_idx, batch_margins in enumerate(margin_batches):
        rows_np = [
            _make_zipfian_row_f32(rng, v_dim, m, top1_pos=((r * 137 + b_idx * 7919) % v_dim))
            for r, m in enumerate(batch_margins)
        ]
        mat_np = np.stack(rows_np, axis=0)
        x_dt = mx.array(mat_np).astype(dtype)
        x_f32_np = np.asarray(x_dt.astype(mx.float32))  # guard: allow-fp32

        idx_g, st_g = am.gpu_argmax_conf(x_dt)
        mx.eval(idx_g, st_g)  # guard: allow-eval
        idx_gl = idx_g.tolist()
        st_gnp = np.asarray(st_g)
        assert st_gnp.shape == (rows, 4)

        idx_cl, st_cnp = _run_cpu_fallback(x_dt)
        assert idx_gl == idx_cl

        for r, margin in enumerate(batch_margins):
            orc = _fp64_argmax_oracle(x_f32_np[r])
            assert idx_gl[r] == orc["idx"], f"rows={rows} V={v_dim} dt={dtype} m={margin}"
            lp_g, mar_g = am.stats_to_logprob_margin(
                float(st_gnp[r, 0]), float(st_gnp[r, 1]), float(st_gnp[r, 2]), float(st_gnp[r, 3])
            )
            lp_c, _ = am.stats_to_logprob_margin(
                float(st_cnp[r, 0]), float(st_cnp[r, 1]), float(st_cnp[r, 2]), float(st_cnp[r, 3])
            )
            assert orc["nll_top1"] == 0.0 or lp_g < 0.0, f"False GPU lp==0 collapse at rows={rows} V={v_dim} m={margin}"
            assert _rel_err(-lp_g, orc["nll_top1"]) <= 1e-5, (
                f"GPU NLL err at rows={rows} V={v_dim} dt={dtype} m={margin}: got {-lp_g} vs {orc['nll_top1']}"
            )
            assert _rel_err(-lp_g, -lp_c) <= 1e-5
            assert abs(mar_g - (orc["top1"] - orc["top2"])) <= 1e-4


@pytest.mark.parametrize(
    ("v_dim", "expect_split_v"),
    [
        (4, False),
        (1024, False),
        (8193, True),
        (32768, True),
    ],
)
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
def test_metal_argmax_conf_edge_cases_ties_neginf_posinf_nan_gpu(
    v_dim: int,
    expect_split_v: bool,
    dtype: mx.Dtype,
) -> None:
    """Live GPU parity on cross-partition ties, single-valid/all -inf, +inf, NaN, and neg m=40."""
    rng = np.random.default_rng(60900 + v_dim)
    edge_rows: list[tuple[str, np.ndarray]] = []

    r0 = np.full((v_dim,), -np.inf, dtype=np.float32)
    r0[0] = 5.0
    edge_rows.append(("single_valid_0", r0))

    r1 = np.full((v_dim,), -np.inf, dtype=np.float32)
    r1[v_dim - 1] = -3.25
    edge_rows.append(("single_valid_last", r1))

    # Cross-partition 2-way tie (partition 0 vs last partition)
    r2 = np.full((v_dim,), -5.0, dtype=np.float32)
    r2[1] = 20.0
    r2[v_dim - 1] = 20.0
    edge_rows.append(("cross_part_tie_2way", r2))

    # Cross-partition 4-way tie with -inf elsewhere
    r3 = np.full((v_dim,), -np.inf, dtype=np.float32)
    for idx_t in sorted({0, 1, v_dim // 2, v_dim - 1}):
        r3[idx_t] = 12.5
    edge_rows.append(("cross_part_tie_4way_neginf", r3))

    r4 = np.full((v_dim,), 7.5, dtype=np.float32)
    edge_rows.append(("all_tied", r4))

    r5 = np.full((v_dim,), -np.inf, dtype=np.float32)
    edge_rows.append(("all_neginf", r5))

    # +inf spanning distinct partitions
    r6 = np.full((v_dim,), -2.0, dtype=np.float32)
    r6[2] = np.inf
    r6[v_dim - 1] = np.inf
    edge_rows.append(("pos_inf_2x", r6))

    # Single +inf at last partition
    r7 = np.full((v_dim,), -1.0, dtype=np.float32)
    r7[v_dim - 1] = np.inf
    edge_rows.append(("pos_inf_1x_last", r7))

    # NaN in last partition
    r8 = np.zeros((v_dim,), dtype=np.float32)
    r8[v_dim - 1] = np.nan
    edge_rows.append(("nan_last", r8))

    r9 = (_make_zipfian_row_f32(rng, v_dim, 40.0, top1_pos=3) - np.float32(45.0)).astype(np.float32)
    edge_rows.append(("neg_logits_m40", r9))

    assert (am._select_splitv_parts(len(edge_rows), v_dim) > 1) is expect_split_v
    emat = np.stack([r for _, r in edge_rows], axis=0)
    x_dt = mx.array(emat).astype(dtype)
    x_f32_np = np.asarray(x_dt.astype(mx.float32))  # guard: allow-fp32

    idx_g, st_g = am.gpu_argmax_conf(x_dt)
    mx.eval(idx_g, st_g)  # guard: allow-eval
    idx_gl = idx_g.tolist()
    st_gnp = np.asarray(st_g)
    idx_cl, _ = _run_cpu_fallback(x_dt)
    assert idx_gl == idx_cl

    for ri, (tag, _) in enumerate(edge_rows):
        orc = _fp64_argmax_oracle(x_f32_np[ri])
        assert idx_gl[ri] == orc["idx"], f"{tag} V={v_dim} dt={dtype}"
        if tag == "nan_last":
            assert bool(np.all(np.isnan(st_gnp[ri])))
        elif tag in ("all_neginf", "pos_inf_2x", "pos_inf_1x_last"):
            assert not bool(np.any(np.isnan(st_gnp[ri])))
            lp_e, mar_e = am.stats_to_logprob_margin(
                float(st_gnp[ri, 0]), float(st_gnp[ri, 1]), float(st_gnp[ri, 2]), float(st_gnp[ri, 3])
            )
            assert lp_e == -60.0 and mar_e == 0.0
        else:
            assert not bool(np.any(np.isnan(st_gnp[ri])))
            lp_e, _ = am.stats_to_logprob_margin(
                float(st_gnp[ri, 0]), float(st_gnp[ri, 1]), float(st_gnp[ri, 2]), float(st_gnp[ri, 3])
            )
            assert _rel_err(-lp_e, orc["nll_top1"]) <= 1e-5, (
                f"{tag} V={v_dim} dt={dtype}: got {-lp_e} vs {orc['nll_top1']}"
            )


def test_metal_argmax_conf_tiny_empty_and_log1p_piecewise_boundaries_gpu() -> None:
    """Verify V=1, V=2, empty dims, and `_am_log1p_nonneg` regime boundaries on live Metal GPU."""
    i0, s0 = am.gpu_argmax_conf(mx.zeros((0, 16), dtype=mx.bfloat16))
    iv0, sv0 = am.gpu_argmax_conf(mx.zeros((3, 0), dtype=mx.bfloat16))
    iv1, sv1 = am.gpu_argmax_conf(mx.array([[1.25]], dtype=mx.float32))  # guard: allow-fp32
    mx.eval(i0, s0, iv0, sv0, iv1, sv1)  # guard: allow-eval
    assert i0.shape == (0,) and s0.shape == (0, 4)
    assert iv0.tolist() == [-1, -1, -1] and sv0.shape == (3, 4) and bool(np.all(np.isnan(np.asarray(sv0))))
    assert iv1.tolist() == [0] and float(sv1[0, 3].item()) == 0.0
    assert float(sv1[0, 1].item()) == float("-inf")

    # 2-element rows `[m, 0]` sweep s_other = exp(-m) across every `_am_log1p_nonneg` piecewise branch:
    # s >= 0.5 (m=0.01, 0.5), 1e-4 <= s < 0.5 (m=0.7, 1.0, 3.0, 9.2), s < 1e-4 (m=9.3, 14, 16, 20, 34, 40)
    ms = [0.01, 0.5, 0.7, 1.0, 3.0, 9.2, 9.2104, 9.3, 14.0, 16.0, 20.0, 34.0, 40.0]
    rows_2 = np.array([[m, 0.0] for m in ms], dtype=np.float32)
    idx_2, st_2 = am.gpu_argmax_conf(mx.array(rows_2, dtype=mx.float32))  # guard: allow-fp32
    mx.eval(idx_2, st_2)  # guard: allow-eval
    st_2_np = np.asarray(st_2)
    for ri, m in enumerate(ms):
        assert int(idx_2[ri].item()) == 0
        ref_nll = math.log1p(math.exp(-float(rows_2[ri, 0])))
        got_nll = float(st_2_np[ri, 3])
        assert got_nll > 0.0
        assert _rel_err(got_nll, ref_nll) <= 2e-6, f"m={m}: got {got_nll} vs {ref_nll}"
