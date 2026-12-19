"""Pure-CPU property-based tests for fs-5po9 (Cross-Domain Barron Softmax & Bregman KL).

Covers:
  - Part A:
      1. `fast_shared.argmax.gpu_argmax_conf` & `stats_to_logprob_margin` (4-col stats,
         backward-compat 3-arg call, m in [0..40], ties, single-valid -inf, all -inf, +inf, NaN,
         BF16/FP16/FP32, Metal kernel source & offline spill_guard 0 B spill contract).
      2. Callers (`fast_qwen3.engine._gpu_stats_to_step_telemetry` + `_safe_argmax_conf_with_nan_guard`,
         `fast_qwen3.multimodal_batch._stats_to_telemetry`) wiring `nll_top1` and `-expm1(lp)` `p_rest`.
      3. `fast_shared.cold_head.logit_tile_stats` (m in [0..40], ties, -inf/+inf/NaN, `valid_mask`).
      4. `fast_shared.chunked_head.chunked_token_entropies` & `_barron_logits_entropies_f32`
         (m in [0..40], softcap=None/30.0, chunk_size=2/7, ties, -inf/+inf/NaN).
      5. `fast_gemma4.playbook_compiler._barron_target_nll_per_token` & `extract_teacher_topk_logits`
         (argmax & non-argmax targets, m in [0..40], single-valid -inf, all -inf, +inf, NaN).
  - Part B:
      6. `fast_shared.chunked_head._barron_hutchinson_score_v_f32` & `chunked_hutchinson_head_grad`
         (zero-argmax Max-Set Barron, m in [0..40], ties, -inf, softcap=None/30.0,
         cos >= 0.99999 and |sum(v)| / ||v|| <= 1e-5).
      7. `fast_shared.subspace_adapter._bregman_kl_from_p1_f32` & `MolDisagreementClampedAdapter`
         (0 negative KL, exact 0 at eps=0, rel_err <= 1e-4 for eps >= 1e-4, argmax-flip overflow
         guard, finite VJP gradients).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from fast_shared import argmax as am
from fast_shared import spill_guard as sg
from fast_shared.chunked_head import (
    _barron_hutchinson_score_v_f32,
    _barron_logits_entropies_f32,
    chunked_hutchinson_head_grad,
    chunked_token_entropies,
)
from fast_shared.cold_head import logit_tile_stats
from fast_shared.subspace_adapter import (
    MolDisagreementClampedAdapter,
    _bregman_kl_from_p1_f32,
    compute_proud_basis_fp64,
)

MARGINS = (0.0, 5.0, 10.0, 14.0, 16.0, 20.0, 25.0, 34.0, 40.0)
KL_MARGINS = (0.0, 2.0, 5.0, 10.0, 14.0, 16.0, 17.0, 20.0, 25.0, 34.0, 40.0)
KL_EPS = (0.0, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)


@pytest.fixture(autouse=True)
def _force_cpu_device() -> Any:
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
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
    """Realistic peaked LLM logit row in FP32 with exact top1-top2 gap `margin`."""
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


def _fp64_softmax_oracle(z32: np.ndarray, target_idx: int | None = None) -> dict[str, Any]:
    """Exact FP64 argmax-excluded / target-excluded oracle on FP32 logit vector `z32`."""
    z64 = np.asarray(z32, dtype=np.float64)
    v_dim = int(z64.size)
    if v_dim == 0 or bool(np.any(np.isnan(z64))):
        return {
            "idx": -1,
            "top1": float("nan"),
            "top2": float("nan"),
            "lse": float("nan"),
            "nll_top1": float("nan"),
            "entropy": float("nan"),
            "p_rest": float("nan"),
            "target_nll": float("nan"),
        }
    if bool(np.any(z64 == np.inf)):
        idx = int(np.argmax(z64))
        other = np.delete(z64, idx)
        top2 = float(np.max(other)) if other.size > 0 else float("-inf")
        out_pi: dict[str, Any] = {
            "idx": idx,
            "top1": float("inf"),
            "top2": top2,
            "lse": float("inf"),
            "nll_top1": float("inf"),
            "entropy": float("nan"),
            "p_rest": 0.0,
        }
        if target_idx is not None:
            out_pi["target_nll"] = float("nan") if z64[int(target_idx)] == np.inf else float("inf")
        return out_pi
    fin_mask = np.isfinite(z64)
    if not bool(np.any(fin_mask)):
        return {
            "idx": 0,
            "top1": float("-inf"),
            "top2": float("-inf"),
            "lse": float("-inf"),
            "nll_top1": float("inf"),
            "entropy": 0.0,
            "p_rest": 0.0,
            "target_nll": float("inf"),
        }

    idx = int(np.argmax(z64))
    m1 = float(z64[idx])
    other_idx = np.arange(v_dim) != idx
    top2 = float(np.max(z64[other_idx])) if v_dim > 1 else float("-inf")
    other_fin = other_idx & fin_mask
    if bool(np.any(other_fin)):
        ov = z64[other_fin] - m1
        om = float(np.max(ov))
        exp_rel = np.exp(ov - om)
        os_sum = float(np.sum(exp_rel))
        exp_om = math.exp(om)
        s_other = os_sum * exp_om
        nll_top1 = math.log1p(s_other)
        lse = m1 + nll_top1
        p_other = exp_rel * (exp_om / (1.0 + s_other))
        entropy = float(nll_top1 - float(np.sum(p_other * ov)))
        z_masked = np.where(other_idx, z64, -np.inf)
        idx2 = int(np.argmax(z_masked))
        rest_fin = other_fin & (np.arange(v_dim) != idx2)
        if bool(np.any(rest_fin)):
            rv = z64[rest_fin] - m1
            rm = float(np.max(rv))
            p_rest = float(np.sum(np.exp(rv - rm)) * math.exp(rm) / (1.0 + s_other))
        else:
            p_rest = 0.0
    else:
        nll_top1 = 0.0
        lse = m1
        entropy = 0.0
        p_rest = 0.0

    out: dict[str, Any] = {
        "idx": idx,
        "top1": m1,
        "top2": top2,
        "lse": lse,
        "nll_top1": nll_top1,
        "entropy": entropy,
        "p_rest": p_rest,
    }
    if target_idx is not None:
        yt = int(target_idx)
        zy = float(z64[yt])
        if not math.isfinite(zy):
            out["target_nll"] = float("inf")
        else:
            t_other_fin = (np.arange(v_dim) != yt) & fin_mask
            if not bool(np.any(t_other_fin)):
                out["target_nll"] = 0.0
            else:
                sh = z64[t_other_fin] - zy
                om_t = float(np.max(sh))
                s_sc = float(np.sum(np.exp(sh - om_t)))
                if om_t > 0.0:
                    out["target_nll"] = float(om_t + math.log(math.exp(-om_t) + s_sc))
                else:
                    out["target_nll"] = float(math.log1p(s_sc * math.exp(om_t)))
    return out


def _fp64_hutchinson_oracle(z32: np.ndarray, eps32: np.ndarray) -> np.ndarray:
    z64 = np.asarray(z32, dtype=np.float64)
    e64 = np.asarray(eps32, dtype=np.float64)
    v_dim = int(z64.size)
    fin = np.isfinite(z64)
    if not bool(np.any(fin)):
        return np.zeros(v_dim, dtype=np.float64)
    i0 = int(np.argmax(z64))
    m = float(z64[i0])
    other = (np.arange(v_dim) != i0) & fin
    if not bool(np.any(other)):
        return np.zeros(v_dim, dtype=np.float64)
    ov = z64[other] - m
    om = float(np.max(ov))
    exp_rel = np.exp(ov - om)
    exp_om = math.exp(om)
    s_other = float(np.sum(exp_rel)) * exp_om
    p0 = 1.0 / (1.0 + s_other)
    p_other = np.zeros(v_dim, dtype=np.float64)
    p_other[other] = exp_rel * (exp_om * p0)
    sp_other = np.sqrt(p_other) * e64
    s_other_eps = float(np.sum(sp_other))
    v = sp_other - p_other * (math.sqrt(p0) * float(e64[i0]) + s_other_eps)
    v[i0] = math.sqrt(p0) * (s_other / (1.0 + s_other)) * float(e64[i0]) - p0 * s_other_eps
    return v


def _fp64_bregman_kl_oracle(z1_32: np.ndarray, z2_32: np.ndarray) -> float:
    z1 = np.asarray(z1_32, dtype=np.float64)
    z2 = np.asarray(z2_32, dtype=np.float64)
    i0 = int(np.argmax(z1))
    m1 = float(z1[i0])
    other = np.arange(z1.size) != i0
    ov = z1[other] - m1
    om = float(np.max(ov))
    exp_rel = np.exp(ov - om)
    exp_om = math.exp(om)
    s1 = float(np.sum(exp_rel)) * exp_om
    p0 = 1.0 / (1.0 + s1)
    p1 = np.zeros_like(z1)
    p1[i0] = p0
    p1[other] = exp_rel * (exp_om * p0)

    delta = z2 - z1
    tilde = delta - delta[i0]
    d = tilde - float(np.sum(p1 * tilde))
    if float(np.max(d)) > 50.0:
        lp1 = np.zeros_like(z1)
        lp1[i0] = -math.log1p(s1)
        lp1[other] = ov - math.log1p(s1)
        a = lp1 + d
        am = float(np.max(a))
        return max(0.0, float(am + math.log(float(np.sum(np.exp(a - am))))))
    phi = np.where(
        np.abs(d) < 1e-4,
        (d * d) * (0.5 + d * ((1.0 / 6.0) + d * ((1.0 / 24.0) + d * (1.0 / 120.0)))),
        np.expm1(d) - d,
    )
    return max(0.0, float(math.log1p(max(0.0, float(np.sum(p1 * phi))))))


def _rel_err(got: float, ref: float) -> float:
    return abs(got) if ref == 0.0 else abs(got - ref) / abs(ref)


# ---------------------------------------------------------------------------
# Part A: argmax.py, Qwen3/OCR callers, cold_head, chunked_token_entropies, playbook_compiler
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("v_dim", [4, 1024, 32768])
def test_part_a_argmax_qwen3_cold_head_chunked_ent_margin_sweep_cpu(v_dim: int) -> None:
    """Zero lp==0 / p_rest==0 collapses and <= 1e-5 rel err vs FP64 oracle across m in [0..40]."""
    from fast_qwen3.engine import _gpu_stats_to_step_telemetry, _safe_argmax_conf_with_nan_guard
    from fast_qwen3.multimodal_batch import _stats_to_telemetry

    rng = np.random.default_rng(20261216 + v_dim)
    rows_np = []
    oracles = []
    for mi, margin in enumerate(MARGINS):
        pos = (mi * 137) % v_dim
        row = _make_zipfian_row_f32(rng, v_dim, margin, top1_pos=pos)
        rows_np.append(row)
        oracles.append(_fp64_softmax_oracle(row, target_idx=pos))

    mat_np = np.stack(rows_np, axis=0)
    mat_mx = mx.array(mat_np, dtype=mx.float32)  # guard: allow-fp32

    idx_mx, stats_mx = am.gpu_argmax_conf(mat_mx)
    ent_mx = _barron_logits_entropies_f32(mat_mx)
    mx.eval(idx_mx, stats_mx, ent_mx)  # guard: allow-eval
    idx_l = idx_mx.tolist()
    stats_np = np.asarray(stats_mx)
    ent_np = np.asarray(ent_mx)
    assert stats_np.shape == (len(MARGINS), 4)

    # Also check non-MLX spy-array fallback of _safe_argmax_conf_with_nan_guard returns exact 4-col stats
    spy_idx, spy_stats = _safe_argmax_conf_with_nan_guard(mat_np)  # type: ignore[arg-type]
    mx.eval(spy_idx, spy_stats)  # guard: allow-eval
    spy_st_np = np.asarray(spy_stats)
    assert spy_st_np.shape == (len(MARGINS), 4)

    for mi, margin in enumerate(MARGINS):
        orc = oracles[mi]
        assert idx_l[mi] == orc["idx"]
        assert int(spy_idx[mi].item()) == orc["idx"]

        t1, t2, lse_v, nll_v = (
            float(stats_np[mi, 0]),
            float(stats_np[mi, 1]),
            float(stats_np[mi, 2]),
            float(stats_np[mi, 3]),
        )
        lp, mar = am.stats_to_logprob_margin(t1, t2, lse_v, nll_v)
        assert orc["nll_top1"] == 0.0 or lp < 0.0, f"False lp==0 collapse at V={v_dim} m={margin}"
        assert _rel_err(-lp, orc["nll_top1"]) <= 1e-5, f"NLL err at V={v_dim} m={margin}"
        assert abs(mar - (orc["top1"] - orc["top2"])) <= 1e-4

        # Spy-array fallback matches Barron NLL to <= 1e-5
        lp_spy, _ = am.stats_to_logprob_margin(
            float(spy_st_np[mi, 0]),
            float(spy_st_np[mi, 1]),
            float(spy_st_np[mi, 2]),
            float(spy_st_np[mi, 3]),
        )
        assert _rel_err(-lp_spy, orc["nll_top1"]) <= 1e-5

        # Backward-compat 3-arg call still returns valid float tuple
        lp3, mar3 = am.stats_to_logprob_margin(t1, t2, lse_v)
        assert math.isfinite(lp3) and lp3 <= 0.0 and mar3 == pytest.approx(mar, abs=1e-5)

        # Qwen3 step telemetry (`_gpu_stats_to_step_telemetry`) and multimodal_batch (`_stats_to_telemetry`)
        q3_tel = _gpu_stats_to_step_telemetry(t1, t2, lse_v, nll_v, was_masked=False)
        mb_tel = _stats_to_telemetry(t1, t2, lse_v, nll_v)
        assert q3_tel["logprob"] == pytest.approx(lp, abs=1e-12)
        assert mb_tel["logprob"] == pytest.approx(lp, abs=1e-12)
        assert q3_tel["entropy"] >= 0.0 and q3_tel["h_pre"] >= 0.0
        if orc["p_rest"] > 0.0:
            assert q3_tel["p_rest"] > 0.0, f"False p_rest==0 collapse at V={v_dim} m={margin}"
            assert _rel_err(q3_tel["p_rest"], orc["p_rest"]) <= 1e-5

        # cold_head.logit_tile_stats
        w_ch, s_ch = logit_tile_stats(mat_mx[mi], 0, True, None)
        mx.eval(w_ch, s_ch)  # guard: allow-eval
        assert int(w_ch.item()) == orc["idx"]
        assert tuple(s_ch.shape) == (5,)
        assert _rel_err(float(s_ch[3].item()), orc["entropy"]) <= 1e-5

        # chunked_head entropy
        assert _rel_err(float(ent_np[mi]), orc["entropy"]) <= 1e-5


@pytest.mark.parametrize("v_dim", [4, 1024, 8193])
def test_part_a_edge_cases_ties_neginf_posinf_nan_and_dtypes_cpu(v_dim: int) -> None:
    """Property-based edge cases (single-valid -inf, all -inf, +inf, NaN, ties, BF16/FP16/FP32)."""
    rng = np.random.default_rng(7700 + v_dim)
    edge_rows: list[tuple[str, np.ndarray, int]] = []

    r0 = np.full((v_dim,), -np.inf, dtype=np.float32)
    r0[0] = 5.0
    edge_rows.append(("single_valid_0", r0, 0))

    r1 = np.full((v_dim,), -np.inf, dtype=np.float32)
    r1[v_dim - 1] = -3.25
    edge_rows.append(("single_valid_last", r1, v_dim - 1))

    r2 = np.full((v_dim,), -5.0, dtype=np.float32)
    r2[1] = 20.0
    r2[v_dim - 1] = 20.0
    edge_rows.append(("tie_2way_m25", r2, 1))

    r3 = np.full((v_dim,), -np.inf, dtype=np.float32)
    for idx_t in sorted({0, 1, v_dim // 2, v_dim - 1}):
        r3[idx_t] = 12.5
    edge_rows.append(("tie_4way_neginf", r3, 0))

    r4 = np.full((v_dim,), 7.5, dtype=np.float32)
    edge_rows.append(("all_tied", r4, 0))

    r5 = np.full((v_dim,), -np.inf, dtype=np.float32)
    edge_rows.append(("all_neginf", r5, 0))

    r6 = np.full((v_dim,), -2.0, dtype=np.float32)
    r6[2] = np.inf
    r6[v_dim - 1] = np.inf
    edge_rows.append(("pos_inf", r6, 2))

    r7 = np.zeros((v_dim,), dtype=np.float32)
    r7[v_dim - 1] = np.nan
    edge_rows.append(("nan_row", r7, -1))

    r8 = (_make_zipfian_row_f32(rng, v_dim, 40.0, top1_pos=3) - np.float32(45.0)).astype(np.float32)
    edge_rows.append(("neg_logits_m40", r8, 3))

    emat = np.stack([x[1] for x in edge_rows], axis=0)
    for dt in (mx.float32, mx.bfloat16, mx.float16):
        x_dt = mx.array(emat).astype(dt)
        x_f32_np = np.asarray(x_dt.astype(mx.float32))  # guard: allow-fp32
        idx_p, st_p = am.gpu_argmax_conf(x_dt)
        mx.eval(idx_p, st_p)  # guard: allow-eval
        idx_l = idx_p.tolist()
        st_np = np.asarray(st_p)
        assert st_np.shape == (len(edge_rows), 4)

        for ri, (tag, _, expected_idx) in enumerate(edge_rows):
            orc = _fp64_softmax_oracle(x_f32_np[ri], target_idx=max(0, expected_idx))
            assert idx_l[ri] == orc["idx"], f"{tag} V={v_dim} dt={dt}"
            if tag == "nan_row":
                assert bool(np.all(np.isnan(st_np[ri])))
            elif tag in ("all_neginf", "pos_inf"):
                assert not bool(np.any(np.isnan(st_np[ri])))
                lp_e, mar_e = am.stats_to_logprob_margin(
                    float(st_np[ri, 0]), float(st_np[ri, 1]), float(st_np[ri, 2]), float(st_np[ri, 3])
                )
                assert lp_e == -60.0 and mar_e == 0.0
            else:
                assert not bool(np.any(np.isnan(st_np[ri])))
                lp_e, _ = am.stats_to_logprob_margin(
                    float(st_np[ri, 0]), float(st_np[ri, 1]), float(st_np[ri, 2]), float(st_np[ri, 3])
                )
                assert _rel_err(-lp_e, orc["nll_top1"]) <= 1e-5, f"{tag} V={v_dim} dt={dt}"

    # Verify cold_head.logit_tile_stats & chunked_head entropy on finite/tie/single-valid -inf rows + valid_mask
    x_f32_mx = mx.array(emat, dtype=mx.float32)  # guard: allow-fp32
    ent_e = _barron_logits_entropies_f32(x_f32_mx)
    mx.eval(ent_e)  # guard: allow-eval
    ent_e_np = np.asarray(ent_e)
    for ri in (0, 1, 2, 3, 4, 8):
        orc = _fp64_softmax_oracle(emat[ri], target_idx=edge_rows[ri][2])
        assert math.isfinite(float(ent_e_np[ri]))
        assert _rel_err(float(ent_e_np[ri]), orc["entropy"]) <= 1e-5
        w_ch, s_ch = logit_tile_stats(x_f32_mx[ri], 100, True, None)
        mx.eval(w_ch, s_ch)  # guard: allow-eval
        assert int(w_ch.item()) == 100 + orc["idx"]
        assert math.isfinite(float(s_ch[3].item()))
        assert _rel_err(float(s_ch[3].item()), orc["entropy"]) <= 1e-5

    # All -inf -> entropy=0.0, lse=-inf; +inf & NaN -> entropy=NaN
    assert float(ent_e_np[5]) == 0.0
    assert math.isnan(float(ent_e_np[6])) and math.isnan(float(ent_e_np[7]))
    _, s_all_ni = logit_tile_stats(x_f32_mx[5], 0, True, None)
    _, s_pi = logit_tile_stats(x_f32_mx[6], 0, True, None)
    w_nan, s_nan = logit_tile_stats(x_f32_mx[7], 0, True, None)
    mx.eval(s_all_ni, s_pi, w_nan, s_nan)  # guard: allow-eval
    assert float(s_all_ni[2].item()) == float("-inf") and float(s_all_ni[3].item()) == 0.0
    assert float(s_pi[2].item()) == float("inf") and math.isnan(float(s_pi[3].item()))
    assert int(w_nan.item()) == -1 and math.isnan(float(s_nan[2].item())) and math.isnan(float(s_nan[3].item()))

    # valid_mask: single-valid & empty
    row_m25 = mx.array(_make_zipfian_row_f32(rng, v_dim, 25.0, top1_pos=2), dtype=mx.float32)  # guard: allow-fp32
    vm_single = mx.array([i == 2 for i in range(v_dim)], dtype=mx.bool_)
    vm_empty = mx.zeros((v_dim,), dtype=mx.bool_)
    _, s_vm1 = logit_tile_stats(row_m25, 0, True, vm_single)
    _, s_vm0 = logit_tile_stats(row_m25, 0, True, vm_empty)
    w_nt, b_nt = logit_tile_stats(row_m25, 50, False, None)
    mx.eval(s_vm1, s_vm0, w_nt, b_nt)  # guard: allow-eval
    assert float(s_vm1[4].item()) == pytest.approx(25.0, abs=1e-5)
    assert float(s_vm0[4].item()) == float("-inf")
    assert int(w_nt.item()) == 52 and tuple(b_nt.shape) == (1,)

    # Empty rows, empty vocab, V=1
    i0, s0 = am.gpu_argmax_conf(mx.zeros((0, 16), dtype=mx.bfloat16))
    iv0, sv0 = am.gpu_argmax_conf(mx.zeros((3, 0), dtype=mx.bfloat16))
    iv1, sv1 = am.gpu_argmax_conf(mx.array([[1.25]], dtype=mx.float32))  # guard: allow-fp32
    w_v1, s_v1 = logit_tile_stats(mx.array([1.25], dtype=mx.float32), 0, True, None)  # guard: allow-fp32
    mx.eval(i0, s0, iv0, sv0, iv1, sv1, w_v1, s_v1)  # guard: allow-eval
    assert i0.shape == (0,) and s0.shape == (0, 4)
    assert iv0.tolist() == [-1, -1, -1] and sv0.shape == (3, 4) and bool(np.all(np.isnan(np.asarray(sv0))))
    assert iv1.tolist() == [0] and float(sv1[0, 3].item()) == 0.0
    assert int(w_v1.item()) == 0 and float(s_v1[1].item()) == float("-inf") and float(s_v1[3].item()) == 0.0


def test_part_a_chunked_token_entropies_e2e_softcap_and_chunk_sizes_cpu() -> None:
    """End-to-end `chunked_token_entropies` through nn.Linear with softcap=None and 30.0."""
    rng = np.random.default_rng(20260509)
    lin = nn.Linear(16, 256, bias=False)
    w_np = rng.normal(0.0, 0.5, size=(256, 16)).astype(np.float32)
    w_np[7] *= 4.0
    lin.weight = mx.array(w_np, dtype=mx.float32)  # guard: allow-fp32
    h_np = rng.normal(0.0, 1.0, size=(2, 5, 16)).astype(np.float32)
    h_np[0, 0] = w_np[7] / max(float(np.linalg.norm(w_np[7])), 1e-6) * 3.5  # high margin ~28
    h_mx = mx.array(h_np, dtype=mx.float32)  # guard: allow-fp32

    z_mlx_raw = lin(h_mx).reshape(-1, 256)
    mx.eval(z_mlx_raw)  # guard: allow-eval
    z_mlx_np = np.asarray(z_mlx_raw, dtype=np.float32)

    for sc in (None, 30.0):
        ent_c2 = chunked_token_entropies(lin, h_mx, softcap=sc, chunk_size=2)
        ent_c7 = chunked_token_entropies(lin, h_mx, softcap=sc, chunk_size=7)
        mx.eval(ent_c2, ent_c7)  # guard: allow-eval
        assert ent_c2.shape == (2, 5) and ent_c7.shape == (2, 5)
        if sc is not None:
            z_sc = mx.tanh(z_mlx_raw * (1.0 / sc)) * sc
            mx.eval(z_sc)  # guard: allow-eval
            z_ref = np.asarray(z_sc, dtype=np.float32)
        else:
            z_ref = z_mlx_np
        ref_ents = np.array([_fp64_softmax_oracle(z_ref[i])["entropy"] for i in range(z_ref.shape[0])])
        for arr in (np.asarray(ent_c2).reshape(-1), np.asarray(ent_c7).reshape(-1)):
            for i in range(ref_ents.size):
                assert _rel_err(float(arr[i]), float(ref_ents[i])) <= 1e-5


def test_part_a_playbook_compiler_gold_nll_and_extract_topk_cpu() -> None:
    """Target-excluded `gold_nll` parity across argmax/non-argmax targets, m=0..40, and -inf/+inf/NaN."""
    pc = pytest.importorskip("fast_gemma4.playbook_compiler")
    rng = np.random.default_rng(5091)

    for v_dim in (4, 1024, 32768):
        rows_pb = []
        ys_pb = []
        refs_pb = []
        for margin in (0.0, 10.0, 16.0, 20.0, 34.0, 40.0):
            z = _make_zipfian_row_f32(rng, v_dim, margin, top1_pos=0)
            for y_cand in (0, 1, v_dim - 1):
                rows_pb.append(z)
                ys_pb.append(y_cand)
                refs_pb.append(_fp64_softmax_oracle(z, target_idx=y_cand)["target_nll"])
        z_mx = mx.array(np.stack(rows_pb, axis=0), dtype=mx.float32)  # guard: allow-fp32
        y_mx = mx.array(ys_pb, dtype=mx.int32)
        nll_tok = pc._barron_target_nll_per_token(z_mx, y_mx)
        mx.eval(nll_tok)  # guard: allow-eval
        nll_np = np.asarray(nll_tok)
        for i, ref_nll in enumerate(refs_pb):
            assert ref_nll == 0.0 or float(nll_np[i]) > 0.0
            assert _rel_err(float(nll_np[i]), ref_nll) <= 1e-5

    # Maaz single-valid -inf, all -inf, +inf (target & non-target), NaN
    edge_z = np.array(
        [
            [5.0, -np.inf, -np.inf, -np.inf],
            [5.0, -np.inf, -np.inf, -np.inf],
            [-np.inf, -np.inf, -np.inf, -np.inf],
            [np.inf, 0.0, -1.0, -2.0],
            [np.inf, 0.0, -1.0, -2.0],
            [1.0, np.nan, 0.0, -1.0],
        ],
        dtype=np.float32,
    )
    edge_y = np.array([0, 1, 0, 0, 1, 0], dtype=np.int32)
    edge_nll = pc._barron_target_nll_per_token(
        mx.array(edge_z, dtype=mx.float32),  # guard: allow-fp32
        mx.array(edge_y, dtype=mx.int32),
    )
    mx.eval(edge_nll)  # guard: allow-eval
    en = np.asarray(edge_nll)
    assert float(en[0]) == 0.0  # single-valid target -> exact 0.0 (no NaN)
    assert math.isinf(float(en[1])) and float(en[1]) > 0.0  # masked target -> +inf
    assert math.isinf(float(en[2])) and float(en[2]) > 0.0  # all -inf -> +inf
    assert math.isnan(float(en[3]))  # target=+inf -> NaN
    assert math.isinf(float(en[4])) and float(en[4]) > 0.0  # other=+inf -> +inf
    assert math.isnan(float(en[5]))  # NaN anywhere -> NaN

    # End-to-end `extract_teacher_topk_logits` at high margin (m ~ 24 with softcap=30.0)
    class _PeakedMockGemma4:
        def __init__(self) -> None:
            self.num_layers = 0
            self.first_kv_shared = 0
            self.hidden_size = 16
            self.window_size = 16
            self.softcap = 30.0
            self.eps = 1e-6
            self.act_dtype = mx.float32  # guard: allow-fp32
            self.layers: list[dict[str, Any]] = []
            w = rng.normal(0.0, 0.1, size=(128, 16)).astype(np.float32)
            w[5] = np.ones((16,), dtype=np.float32) * 3.0  # peaked token -> margin ~ 24 after softcap
            w[7] = np.ones((16,), dtype=np.float32) * 1.0
            emb = nn.Embedding(128, 16)
            emb.weight = mx.array(w, dtype=mx.float32)  # guard: allow-fp32
            self.embed_tokens = emb
            self.lm_head = emb
            self.embed_scale = mx.array(4.0, dtype=mx.float32)  # guard: allow-fp32
            self.norm_w = mx.ones((16,), dtype=mx.float32)  # guard: allow-fp32
            mx.eval(emb.weight, self.embed_scale, self.norm_w)  # guard: allow-eval

        def _compute_embed_and_pli(self, toks: mx.array) -> tuple[mx.array, mx.array | None]:
            return self.embed_tokens(toks) * self.embed_scale, None

    model = _PeakedMockGemma4()
    out = pc.extract_teacher_topk_logits(model, [7, 7, 5, 5], prompt_len=2, top_k=16, chunk_size=4)
    assert out["gold_nll"] > 0.0 and math.isfinite(out["gold_nll"])
    assert out["top1_match_rate"] == 1.0
    assert np.allclose(np.sum(out["topk_probs"], axis=-1), 1.0, atol=1e-5)

    # Off-top-K NaN propagation (Finding 5): a single NaN logit must poison topk_probs, mass, and gold_nll
    w_nan = np.asarray(model.embed_tokens.weight, dtype=np.float32).copy()
    w_nan[127, :] = np.nan
    model.embed_tokens.weight = mx.array(w_nan, dtype=mx.float32)  # guard: allow-fp32
    mx.eval(model.embed_tokens.weight)  # guard: allow-eval
    out_nan = pc.extract_teacher_topk_logits(model, [7, 7, 5, 5], prompt_len=2, top_k=4, chunk_size=4)
    assert bool(np.all(np.isnan(out_nan["topk_probs"])))
    assert math.isnan(float(out_nan["mean_topk_mass"]))
    assert math.isnan(float(out_nan["gold_nll"]))


def test_part_a_qwen3_step_telemetry_high_margin_and_nonfinite_cpu() -> None:
    """Verify Qwen3 `_gpu_stats_to_step_telemetry` preserves `p_rest` at m=65 and zeros non-finite `t1`."""
    from fast_qwen3.engine import _gpu_stats_to_step_telemetry

    # 1. High margin m=65 (60 < m < 87): relaxing FP64 lp2 clamp to -700 avoids p_rest==0 collapse
    z_m65 = np.array([65.0, 0.0, -0.5, -1.2], dtype=np.float32)
    orc65 = _fp64_softmax_oracle(z_m65)
    idx_mx, st_mx = am.gpu_argmax_conf(mx.array(z_m65[None, :], dtype=mx.float32))  # guard: allow-fp32
    mx.eval(idx_mx, st_mx)  # guard: allow-eval
    s0 = st_mx.tolist()[0]
    tel65 = _gpu_stats_to_step_telemetry(s0[0], s0[1], s0[2], s0[3], was_masked=False)
    assert tel65["p_rest"] > 0.0
    assert _rel_err(tel65["p_rest"], orc65["p_rest"]) <= 1e-5
    assert tel65["entropy"] > 0.0 and tel65["h_pre"] == tel65["entropy"]

    # 2. Non-finite top1 (+inf, -inf, NaN) must return p_rest=0.0, entropy=0.0, h_pre=0.0, prob=0.0
    for t1, t2, lse_v, nll_v in (
        (float("inf"), 1.0, float("inf"), float("inf")),
        (float("-inf"), float("-inf"), float("-inf"), float("inf")),
        (float("nan"), float("nan"), float("nan"), float("nan")),
    ):
        tel_nf = _gpu_stats_to_step_telemetry(t1, t2, lse_v, nll_v, was_masked=False)
        assert tel_nf["logprob"] == -60.0
        assert tel_nf["prob"] == 0.0
        assert tel_nf["p_rest"] == 0.0
        assert tel_nf["margin"] == 0.0 and tel_nf["top2_margin"] == 0.0
        assert tel_nf["entropy"] == 0.0 and tel_nf["h_pre"] == 0.0
        assert "lse_all" not in tel_nf


def test_part_a_extreme_span_entropy_no_zero_times_inf_nan_cpu() -> None:
    """Guard `[2e38, 0, -2e38]`, `[2e38, -2e38]`, and `[2e38, 2e38, -2e38]` against `0 * (-inf) = NaN`."""
    rows = [
        (np.array([2e38, 0.0, -2e38], dtype=np.float32), 0.0),
        (np.array([2e38, -2e38, -2e38], dtype=np.float32), 0.0),
        (np.array([2e38, 2e38, -2e38], dtype=np.float32), math.log(2.0)),
    ]
    mat = mx.array(np.stack([r for r, _ in rows], axis=0), dtype=mx.float32)  # guard: allow-fp32
    ents = _barron_logits_entropies_f32(mat)
    mx.eval(ents)  # guard: allow-eval
    ents_np = np.asarray(ents)
    for ri, (row_np, expected_h) in enumerate(rows):
        assert math.isfinite(float(ents_np[ri]))
        assert float(ents_np[ri]) == pytest.approx(expected_h, abs=1e-5)
        w_ch, s_ch = logit_tile_stats(mx.array(row_np, dtype=mx.float32), 0, True, None)  # guard: allow-fp32
        mx.eval(w_ch, s_ch)  # guard: allow-eval
        assert int(w_ch.item()) == 0
        assert math.isfinite(float(s_ch[3].item()))
        assert float(s_ch[3].item()) == pytest.approx(expected_h, abs=1e-5)


def test_part_a_metal_argmax_source_and_offline_spill_guard_cpu() -> None:
    """Verify argmax Barron Metal kernels keep 0 B stack spill & 0 const_device violations offline."""
    assert "_am_log1p_nonneg" in am._ARGMAX_BARRON_S2_HEADER
    assert "_am_log1p_nonneg" in am._ARGMAX_CONF_HEADER
    assert "stats[sb + 3ul] = nll;" in am._build_argmax_conf_scan_source(split_v=False)

    info = sg.detect_host_metal_info()
    if not info.available:
        pytest.skip("Offline Metal CPU compiler unavailable on this host")

    repo_root = Path(__file__).resolve().parents[3]
    specs = sg.collect_repo_kernels(repo_root, modules=["fast_shared.argmax"])
    assert len(specs) >= 9
    results = sg.audit_kernel_specs(specs, max_workers=4, host_info=info)
    for res in results:
        assert res.compile_ok, f"{res.key} compile failed: {res.compile_error}"
        assert res.spill_bytes == 0, f"{res.key} spilled {res.spill_bytes} B"
        assert res.const_device_violation is False, f"{res.key} const_device violation: {res.const_device_error}"
        if res.label in ("argmax_conf_splitv_s2", "argmax_nan_splitv_s2"):
            assert res.tg_sram_bytes == 0


# ---------------------------------------------------------------------------
# Part B: chunked_hutchinson_head_grad & subspace_adapter d_kl
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("v_dim", [4, 1024, 32768])
def test_part_b_hutchinson_max_set_barron_parity_and_zero_sum_cpu(v_dim: int) -> None:
    """Max-Set Barron Hutchinson achieves cos >= 0.99999 and |sum(v)|/||v|| <= 1e-5 up to m=40."""
    rng = np.random.default_rng(8800 + v_dim)
    z_rows = []
    e_rows = []
    for mi, margin in enumerate(MARGINS):
        pos = (mi * 97) % v_dim
        z_rows.append(_make_zipfian_row_f32(rng, v_dim, margin, top1_pos=pos))
        e_rows.append(rng.choice([-1.0, 1.0], size=v_dim).astype(np.float32))
    z_mx = mx.array(np.stack(z_rows, axis=0), dtype=mx.float32)  # guard: allow-fp32
    e_mx = mx.array(np.stack(e_rows, axis=0), dtype=mx.float32)  # guard: allow-fp32

    v_mx = _barron_hutchinson_score_v_f32(z_mx, e_mx)
    mx.eval(v_mx)  # guard: allow-eval
    v_np = np.asarray(v_mx, dtype=np.float64)

    for mi, margin in enumerate(MARGINS):
        v_ref = _fp64_hutchinson_oracle(z_rows[mi], e_rows[mi])
        n_ref = float(np.linalg.norm(v_ref))
        n_got = float(np.linalg.norm(v_np[mi]))
        cos_v = float(np.dot(v_np[mi], v_ref) / max(n_got * n_ref, 1e-30))
        zero_sum = abs(float(np.sum(v_np[mi]))) / max(n_got, 1e-30)
        rel_l2 = float(np.linalg.norm(v_np[mi] - v_ref)) / max(n_ref, 1e-30)
        assert cos_v >= 0.99999, f"V={v_dim} m={margin}: cos={cos_v}"
        assert zero_sum <= 1e-5, f"V={v_dim} m={margin}: zero_sum={zero_sum}"
        assert rel_l2 <= 1e-4, f"V={v_dim} m={margin}: rel_l2={rel_l2}"


def test_part_b_hutchinson_edge_cases_and_e2e_softcap_cpu() -> None:
    """Verify Hutchinson ties (same-sign & opp-sign at m=40), single-valid/all -inf, and e2e softcap=30.0."""
    z_edge = np.array(
        [
            [5.0, -np.inf, -np.inf, -np.inf],
            [20.0, 20.0, -5.0, -5.0],
            [40.0, 40.0, 0.0, -2.0],
            [-np.inf, -np.inf, -np.inf, -np.inf],
        ],
        dtype=np.float32,
    )
    e_edge = np.array(
        [
            [1.0, -1.0, 1.0, -1.0],
            [1.0, -1.0, 1.0, 1.0],
            [1.0, 1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0, -1.0],
        ],
        dtype=np.float32,
    )
    v_edge = _barron_hutchinson_score_v_f32(
        mx.array(z_edge, dtype=mx.float32),  # guard: allow-fp32
        mx.array(e_edge, dtype=mx.float32),  # guard: allow-fp32
    )
    mx.eval(v_edge)  # guard: allow-eval
    ve = np.asarray(v_edge, dtype=np.float64)
    assert bool(np.all(np.isfinite(ve)))
    assert float(np.max(np.abs(ve[0]))) == 0.0
    assert float(np.max(np.abs(ve[3]))) == 0.0
    for row_idx in (1, 2):
        v_ref = _fp64_hutchinson_oracle(z_edge[row_idx], e_edge[row_idx])
        err = float(np.linalg.norm(ve[row_idx] - v_ref)) / float(np.linalg.norm(v_ref))
        assert err <= 1e-5
        assert abs(float(np.sum(ve[row_idx]))) / float(np.linalg.norm(ve[row_idx])) <= 1e-5

    # End-to-end `chunked_hutchinson_head_grad` through nn.Linear (m ~ 34, softcap=None and 30.0)
    rng = np.random.default_rng(5092)
    lin = nn.Linear(32, 1024, bias=False)
    w_np = rng.normal(0.0, 0.3, size=(1024, 32)).astype(np.float32)
    w_np[0] *= 20.0
    lin.weight = mx.array(w_np, dtype=mx.float32)  # guard: allow-fp32
    h_np = rng.normal(0.0, 0.4, size=(6, 32)).astype(np.float32)
    h_np[0] = w_np[0] / float(np.linalg.norm(w_np[0])) * 1.15
    h_mx = mx.array(h_np, dtype=mx.float32)  # guard: allow-fp32

    for sc in (None, 30.0):
        # Capture the exact same Rademacher chunks drawn by `chunked_hutchinson_head_grad`
        mx.random.seed(2026509)
        eps_chunks = [
            (mx.random.randint(0, 2, shape=(2, 1024)) * 2 - 1).astype(mx.float32)  # guard: allow-fp32
            for _ in range(3)
        ]
        eps_all = mx.concatenate(eps_chunks, axis=0)
        mx.eval(eps_all)  # guard: allow-eval
        eps_np = np.asarray(eps_all, dtype=np.float64)

        mx.random.seed(2026509)
        g_mx = chunked_hutchinson_head_grad(lin, h_mx, inv_scale=0.5, softcap=sc, chunk_size=2)
        mx.eval(g_mx)  # guard: allow-eval
        g_np = np.asarray(g_mx, dtype=np.float64)

        z_raw = h_np.astype(np.float64) @ w_np.astype(np.float64).T
        if sc is not None:
            t_ref = np.tanh(z_raw / sc)
            z_ref = t_ref * sc
            sech2 = 1.0 - t_ref * t_ref
        else:
            z_ref = z_raw
            sech2 = np.ones_like(z_raw)
        v_ref = np.stack(
            [_fp64_hutchinson_oracle(z_ref[i].astype(np.float32), eps_np[i].astype(np.float32)) for i in range(6)],
            axis=0,
        )
        g_ref = ((v_ref * sech2) @ w_np.astype(np.float64)) * 0.5
        for i in range(6):
            cos_i = float(np.dot(g_np[i], g_ref[i]) / max(float(np.linalg.norm(g_np[i]) * np.linalg.norm(g_ref[i])), 1e-30))
            assert cos_i >= 0.99999, f"sc={sc} row={i}: cos={cos_i}"


def test_part_b_subspace_adapter_bregman_kl_nonneg_accuracy_and_vjp_cpu() -> None:
    """Zero negative KL, exact 0 at eps=0, <= 1e-4 rel err for eps >= 1e-4, and finite VJP."""
    rng = np.random.default_rng(5093)

    for g_dim in (4, 8, 16):
        for margin in KL_MARGINS:
            z1_base = np.linspace(0.0, -3.5, g_dim, dtype=np.float64)
            z1_base[0] = float(margin)
            z1_32 = z1_base.astype(np.float32)
            u_dir = rng.normal(0.0, 1.0, size=g_dim).astype(np.float64)
            for eps in KL_EPS:
                z2_32 = (z1_32.astype(np.float64) + eps * u_dir).astype(np.float32)
                kl_ref = _fp64_bregman_kl_oracle(z1_32, z2_32)

                z1_mx = mx.array(z1_32[None, :], dtype=mx.float32)  # guard: allow-fp32
                z2_mx = mx.array(z2_32[None, :], dtype=mx.float32)  # guard: allow-fp32
                log_p1 = z1_mx - mx.logsumexp(z1_mx, axis=-1, keepdims=True)
                p1 = mx.exp(log_p1)
                d_kl = _bregman_kl_from_p1_f32(z1_mx, z2_mx, p1, log_p1)
                mx.eval(d_kl)  # guard: allow-eval
                kp = float(d_kl[0, 0].item())

                assert math.isfinite(kp) and kp >= 0.0, f"G={g_dim} m={margin} eps={eps}: kp={kp}"
                if eps == 0.0:
                    assert kp == 0.0
                if eps >= 1e-4 and kl_ref > 1e-35:
                    assert _rel_err(kp, kl_ref) <= 1e-4, f"G={g_dim} m={margin} eps={eps}: {kp} vs {kl_ref}"

    # Large disagreement / argmax-flip overflow, constant-offset shift invariance, m=40 d_1=21.0, & VJP finiteness
    shift_cases: list[tuple[np.ndarray, np.ndarray]] = [
        (np.array([40.0, 0.0, -5.0, -10.0], dtype=np.float32), np.array([0.0, 40.0, -5.0, -10.0], dtype=np.float32)),
        (np.array([40.0, 0.0, -5.0, -10.0], dtype=np.float32), np.array([40.0, 21.0, -5.0, -10.0], dtype=np.float32)),
        (np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32), np.array([100.0, 0.0, 0.0, 0.0], dtype=np.float32)),
        (np.array([2.0, 0.5, -1.0, -2.0], dtype=np.float32), np.array([2.01, 0.49, -1.02, -1.98], dtype=np.float32)),
        (np.array([5.0, 1.0, -2.0, -3.0], dtype=np.float32), np.array([5.0, 1.0, -2.0, -3.0], dtype=np.float32)),
    ]
    u_shift = np.array([0.3, -0.7, 0.5, -0.2], dtype=np.float64)
    for c_shift in (10.0, 100.0):
        z1_s = np.array([10.0, 0.0, -1.5, -3.0], dtype=np.float32)
        shift_cases.append((z1_s, (z1_s.astype(np.float64) + c_shift).astype(np.float32)))
        shift_cases.append((z1_s, (z1_s.astype(np.float64) + c_shift + 1e-4 * u_shift).astype(np.float32)))

    for z1_arr, z2_arr in shift_cases:
        kl_ref = _fp64_bregman_kl_oracle(z1_arr, z2_arr)
        z1_mx = mx.array(z1_arr[None, :], dtype=mx.float32)  # guard: allow-fp32
        z2_mx = mx.array(z2_arr[None, :], dtype=mx.float32)  # guard: allow-fp32

        def _kl_sum(a: mx.array, b: mx.array) -> mx.array:
            lp1 = a - mx.logsumexp(a, axis=-1, keepdims=True)
            return mx.sum(_bregman_kl_from_p1_f32(a, b, mx.exp(lp1), lp1))

        val, (g1, g2) = mx.value_and_grad(_kl_sum, argnums=(0, 1))(z1_mx, z2_mx)
        mx.eval(val, g1, g2)  # guard: allow-eval
        vf = float(val.item())
        assert math.isfinite(vf) and vf >= 0.0
        if kl_ref == 0.0:
            assert vf == 0.0
        else:
            assert vf > 0.0
            assert _rel_err(vf, kl_ref) <= 1e-4, f"vf={vf} vs kl_ref={kl_ref}"
        assert bool(mx.all(mx.isfinite(g1)).item()) and bool(mx.all(mx.isfinite(g2)).item())

    # End-to-end `MolDisagreementClampedAdapter` with identical & nearly-equal high-margin gate logits + VJP
    d_mod = 64
    u_true, _ = np.linalg.qr(rng.standard_normal((d_mod, 12)))
    c_clean = (u_true * np.linspace(40.0, 2.0, 12)) @ u_true.T + 0.05 * np.eye(d_mod)
    g_prev = rng.standard_normal((d_mod, d_mod))
    proud = compute_proud_basis_fp64(c_clean, g_prev, rank=16, gamma=0.01)
    ad = MolDisagreementClampedAdapter(proud["P"], d_mod, num_groups=4, norm_clamp_ratio=0.15, seed=13)
    ad.B = mx.array(rng.standard_normal((d_mod, 16)).astype(np.float32) * 0.25)  # guard: allow-fp32
    # Force high-margin nearly-equal router gates (m ~ 10, eps ~ 1e-4) that previously gave negative KL
    ad.w_out = ad.w_in + mx.array(rng.normal(0.0, 1e-4, size=ad.w_in.shape).astype(np.float32))  # guard: allow-fp32
    ad.b_in = mx.array([10.0, 0.0, -1.0, -2.0], dtype=mx.float32)  # guard: allow-fp32
    ad.b_out = mx.array([10.0, 0.0, -1.0, -2.0], dtype=mx.float32)  # guard: allow-fp32

    x_mol = mx.array(rng.standard_normal((2, 8, d_mod)).astype(np.float32))  # guard: allow-fp32
    yb_mol = x_mol + mx.array(rng.normal(0.0, 1e-4, size=x_mol.shape).astype(np.float32))  # guard: allow-fp32

    out_m, aux_m = ad(x_mol, yb_mol)
    val_g, grads_g = nn.value_and_grad(
        ad, lambda m: mx.mean((m(x_mol, yb_mol)[0] - 0.1 * yb_mol) ** 2) + 0.01 * m.isometric_reg_sq()
    )(ad)
    mx.eval(out_m, aux_m["kl_disagreement"], val_g, grads_g)  # guard: allow-eval
    assert float(mx.min(aux_m["kl_disagreement"]).item()) >= 0.0
    assert bool(mx.all(mx.isfinite(out_m)).item())
    for pname, g_arr in grads_g.items():
        assert bool(mx.all(mx.isfinite(g_arr)).item()), f"Non-finite grad in {pname}"
