"""Pure-CPU tests for Wave 3B (`fs-smqq` + `fs-pof0`) RCO allocator and Pareto front-end."""

from __future__ import annotations

import copy
import math
import os
import sys
import warnings

import numpy as np
import pytest

from fast_shared.mixed_bit_calibrator import (
    DEFAULT_MIN_GENERAL_ANCHOR_WEIGHT,
    DEFAULT_RCO_BETAS,
    DEFAULT_RCO_EPS,
    DEFAULT_RCO_LR,
    DEFAULT_RCO_MAX_ITERS,
    DEFAULT_RCO_MAX_POLISH_SWAPS,
    DEFAULT_RCO_MIN_PROB,
    DEFAULT_RCO_NEWTON_ITERS,
    DEFAULT_RCO_VIOL_TOL,
    SHIPPED_V1_ALLOC_MENU,
    _RcoInfeasibleError,
    _rco_entropic_retract,
    _rco_eval_coupled_loss_and_grad,
    _rco_parse_h12_edges,
    allocate_joint_trunk_moe_rushton,
    compute_mm_router_pullback,
    compute_tile_aligned_codec_cost,
    score_allocation_pareto_frontier,
    solve_exact_exhaustive_allocation,
    solve_hutchinson_kkt_allocation,
    solve_rco_multibudget_allocation,
)


def _coupled_loss_ref(
    assign: list[int] | np.ndarray,
    distortions: np.ndarray,
    unit_layers: np.ndarray | None,
    moe_coupling: np.ndarray | None,
    eta: float,
    concavity_f: float,
    h12_edges: list[tuple[int, int, np.ndarray]] | None,
) -> float:
    a = np.asarray(assign, dtype=np.int64)
    n_units = distortions.shape[0]
    loss = float(np.sum(distortions[np.arange(n_units), a]))
    if eta > 0.0 and moe_coupling is not None:
        layers = np.arange(n_units) if unit_layers is None else np.asarray(unit_layers, dtype=np.int64)
        n_layers = int(moe_coupling.shape[0])
        dl = np.bincount(layers, weights=distortions[np.arange(n_units), a], minlength=n_layers)
        dp = np.cumsum(np.maximum(dl[:-1], 0.0))
        loss += eta * float(np.sum(moe_coupling[1:] * np.power(np.maximum(dp, 1e-12), concavity_f)))
    if h12_edges:
        for u, v, mat in h12_edges:
            loss += float(mat[int(a[u]), int(a[v])])
    return loss


def _make_coupled_moe_instance(
    seed: int,
    *,
    n_layers: int = 40,
    units_per_layer: int = 3,
    n_opts: int = 4,
    q: int = 3,
) -> dict[str, object]:
    """Build a realistic coupled MoE multi-budget instance (UMA, Lat(B=1), Lat(B=8))."""
    rng = np.random.default_rng(seed)
    n_units = n_layers * units_per_layer
    unit_layers = np.repeat(np.arange(n_layers, dtype=np.int64), units_per_layer)
    unit_blocks = unit_layers.copy()

    # Non-uniform per-unit sensitivity and decreasing distortion across higher-precision options.
    bpw_grid = np.linspace(2.25, 8.5, n_opts)
    base_d = np.power(2.0, -0.9 * (bpw_grid - 2.25))
    # Later layers have slightly larger frozen distortion so additive Rushton over-spends late,
    # while early layers drive the concave router-flip pullback.
    layer_tilt = 0.7 + 0.8 * (unit_layers / max(n_layers - 1, 1))
    sens = rng.lognormal(mean=0.0, sigma=0.35, size=n_units) * layer_tilt * 1e-3
    jitter = rng.uniform(0.85, 1.15, size=(n_units, n_opts))
    distortions = sens[:, None] * base_d[None, :] * jitter

    # Option costs: row 0 = UMA size, row 1 = Lat(B=1), row 2 = Lat(B=8).
    # Unit 0 is trunk-like (active_prob=1.0), units 1.. are MoE-tier-like (diverse activity +
    # realistic codec BW-scale differences so Lat(B=1), Lat(B=8), and UMA are non-collinear).
    sizes = rng.uniform(0.7, 1.5, size=n_units)
    c_uma = sizes[:, None] * bpw_grid[None, :]
    p_b1 = np.where((np.arange(n_units) % units_per_layer) == 0, 1.0, rng.uniform(0.05, 0.35, size=n_units))
    p_b8 = np.where((np.arange(n_units) % units_per_layer) == 0, 1.0, 1.0 - np.power(1.0 - p_b1, 8))
    bw_inv_b1 = 1.0 + np.linspace(0.0, 0.25, n_opts) * (1.0 + 0.3 * rng.normal(size=(n_units, 1)))
    bw_inv_b1 = np.clip(bw_inv_b1, 0.7, 1.8)
    bw_inv_b8 = np.clip(1.0 + np.linspace(0.20, 0.0, n_opts), 0.7, 1.8)
    # Add small option-specific transform overhead on option 1 (FWHT-like) for non-collinearity.
    xform = np.zeros((n_opts,), dtype=np.float64)
    if n_opts >= 2:
        xform[1] = 0.65
    c_lat1 = p_b1[:, None] * (c_uma * bw_inv_b1 + xform[None, :])
    c_lat8 = p_b8[:, None] * (c_uma * bw_inv_b8[None, :] + 0.15 * xform[None, :])

    all_costs = np.stack([c_uma, c_lat1, c_lat8], axis=0)[:q]

    # Pick budgets strictly inside the joint feasible polytope using a convex mixture of interior points.
    w_ref = rng.dirichlet(np.array([2.2, 2.0, 1.4, 0.9][:n_opts] + [1.0] * max(0, n_opts - 4)), size=n_units)
    budgets = np.array([float(np.sum(w_ref * all_costs[r])) for r in range(q)], dtype=np.float64)

    moe_coupling = rng.uniform(0.02, 0.06, size=n_layers)
    eta = 1.4
    concavity_f = 0.55

    # Intra-block cross-Hessian edges with both sign-cancellation (negative) and amplification.
    h12_edges: list[tuple[int, int, np.ndarray]] = []
    for l_id in range(n_layers):
        u0 = l_id * units_per_layer
        for a_i in range(units_per_layer):
            for b_i in range(a_i + 1, units_per_layer):
                u = u0 + a_i
                v = u0 + b_i
                sign = -1.0 if ((l_id + a_i + b_i) % 2 == 0) else 0.7
                scale = 0.8 * math.sqrt(float(sens[u] * sens[v]))
                mat = sign * scale * np.outer(base_d, base_d)
                h12_edges.append((u, v, mat))

    return {
        "distortions": distortions,
        "costs": all_costs,
        "budgets": budgets,
        "unit_layers": unit_layers,
        "unit_blocks": unit_blocks,
        "moe_coupling": moe_coupling,
        "eta": eta,
        "concavity_f": concavity_f,
        "h12_edges": h12_edges,
    }


def _additive_rushton_baseline(
    distortions: np.ndarray,
    costs: np.ndarray,
    budgets: np.ndarray,
) -> np.ndarray:
    """Additive-only greedy KKT on UMA (row 0) with multi-budget feasibility guard."""
    q, n_units, n_opts = costs.shape
    a = np.argmin(costs[0], axis=1).astype(np.int64)
    totals = np.array([float(np.sum(costs[r, np.arange(n_units), a])) for r in range(q)])
    # Repair any latency overshoot if row-0 min violated another constraint.
    for _ in range(4 * n_units):
        if bool(np.all(totals <= budgets)):
            break
        worst_r = int(np.argmax((totals - budgets) / np.maximum(np.abs(budgets), 1e-12)))
        dc = costs[worst_r, np.arange(n_units), a][:, None] - costs[worst_r]
        flat = int(np.argmax(dc))
        bi, bk = divmod(flat, n_opts)
        if dc[bi, bk] <= 0.0:
            break
        old_k = int(a[bi])
        totals += costs[:, bi, bk] - costs[:, bi, old_k]
        a[bi] = bk
    # Greedy additive marginal -dd / dc_0 ignoring router pullback and H_12.
    idx = np.arange(n_units)
    for _ in range(n_units * (n_opts - 1)):
        slack = budgets - totals
        dc = costs - costs[:, idx, a][:, :, None]
        feas = np.all(dc <= slack[:, None, None], axis=0)
        feas[idx, a] = False
        gain = distortions[idx, a][:, None] - distortions
        feas &= gain > 1e-15
        if not bool(np.any(feas)):
            break
        dc0 = np.maximum(costs[0] - costs[0, idx, a][:, None], 1e-12)
        dens = np.where(feas, gain / dc0, -1.0)
        bi, bk = divmod(int(np.argmax(dens)), n_opts)
        old_k = int(a[bi])
        totals += costs[:, bi, bk] - costs[:, bi, old_k]
        a[bi] = bk
    return a


def _evopress_baseline(
    a_init: np.ndarray,
    distortions: np.ndarray,
    costs: np.ndarray,
    budgets: np.ndarray,
    unit_layers: np.ndarray,
    moe_coupling: np.ndarray,
    eta: float,
    concavity_f: float,
    h12_edges: list[tuple[int, int, np.ndarray]],
    *,
    n_swaps: int = 5_000,
    seed: int = 0,
) -> tuple[np.ndarray, float]:
    """Standard 5,000-swap stochastic EvoPress (1-unit + 2-unit coupled swaps) baseline."""
    rng = np.random.default_rng(seed)
    q, n_units, n_opts = costs.shape
    a = a_init.copy()
    totals = np.array([float(np.sum(costs[r, np.arange(n_units), a])) for r in range(q)])
    cur_loss = _coupled_loss_ref(a, distortions, unit_layers, moe_coupling, eta, concavity_f, h12_edges)
    for _ in range(n_swaps):
        i = int(rng.integers(0, n_units))
        j = int(rng.integers(0, n_units - 1))
        if j >= i:
            j += 1
        k0, m0 = int(a[i]), int(a[j])
        k1 = int(rng.integers(0, n_opts - 1))
        if k1 >= k0:
            k1 += 1
        m1 = int(rng.integers(0, n_opts))
        dc = (costs[:, i, k1] - costs[:, i, k0]) + (costs[:, j, m1] - costs[:, j, m0])
        if bool(np.any(totals + dc > budgets)):
            continue
        a[i] = k1
        a[j] = m1
        cand_loss = _coupled_loss_ref(a, distortions, unit_layers, moe_coupling, eta, concavity_f, h12_edges)
        if cand_loss < cur_loss - 1e-15:
            totals += dc
            cur_loss = cand_loss
        else:
            a[i] = k0
            a[j] = m0
    return a, cur_loss


def test_shipped_v1_menu_and_tile_aligned_codec_cost() -> None:
    expected_codecs = {
        "xort2_g128",
        "l5_d8_g128_3bpw",
        "xort3_g128",
        "l5_d8_g128_4bpw",
        "e8",
        "affine_q4_g128",
        "affine_q4_g64",
        "affine_q6_g64",
        "affine_q8_g128",
        "affine_q8_g64",
        "mxfp4",
        "bf16",
    }
    assert set(SHIPPED_V1_ALLOC_MENU.keys()) == expected_codecs
    for name, spec in SHIPPED_V1_ALLOC_MENU.items():
        assert spec["payload_bytes_per_group"] + spec["aux_bytes_per_group"] == spec["bytes_per_group"]
        assert math.isclose(spec["bytes_per_group"] * 8.0 / spec["group_size"], spec["bpw"], rel_tol=0.0, abs_tol=1e-12)
        assert "bw16" not in name

    # Exact Qwen4-35B single expert (gate+up+down) in xort2_g128 = 884,736 B (Lean Thm C5 anchor).
    g_u = compute_tile_aligned_codec_cost(512, 2048, "xort2_g128", metadata_bytes=0)
    dn = compute_tile_aligned_codec_cost(2048, 512, "xort_g128", metadata_bytes=0)  # alias
    assert dn["codec"] == "xort2_g128"
    assert 2 * g_u["total_bytes"] + dn["total_bytes"] == 884_736
    assert g_u["padding_bytes"] == 0
    assert math.isclose(g_u["effective_bpw"], 2.25)

    # Exact affine_q8_g64 parity (256 x 8192) and affine_q4_g64 tile padding (k_in=704 -> 768).
    q8 = compute_tile_aligned_codec_cost(256, 8192, "affine_q8_g64", metadata_bytes=0)
    assert q8["total_bytes"] == 256 * 8192 + 2 * 256 * (8192 // 64) * 2
    assert q8["payload_bytes"] == 256 * 8192
    assert q8["aux_bytes"] == 2 * 256 * 128 * 2

    q4_pad = compute_tile_aligned_codec_cost(128, 704, "affine_q4_g64", tile_align=128, metadata_bytes=0)
    assert q4_pad["padding_bytes"] == 128 * 1 * 36
    assert q4_pad["total_bytes"] == 128 * 12 * 36
    assert q4_pad["payload_bytes"] + q4_pad["aux_bytes"] + q4_pad["padding_bytes"] + q4_pad["metadata_bytes"] == q4_pad["total_bytes"]

    # Metadata tiers (31 B, 4 KiB, 1 MiB) and num_copies + active_prob + transform overhead.
    for meta in (31, 4096, 1_048_576):
        c1 = compute_tile_aligned_codec_cost(
            64, 256, "xort3_g128", metadata_bytes=meta, num_copies=1, active_prob=0.25,
            dram_bw_gbs=200.0, bw_scale=0.85, transform_overhead_ms=0.02,
        )
        c2 = compute_tile_aligned_codec_cost(64, 256, "xort3_g128", metadata_bytes=meta, num_copies=2)
        assert c1["total_bytes"] == 64 * 2 * 52 + meta
        assert c2["total_bytes"] == 2 * c1["total_bytes"]
        assert math.isclose(c1["active_bytes"], 0.25 * c1["total_bytes"])
        expected_lat = c1["active_bytes"] / (200.0 * 0.85 * 1e6) + 0.25 * 0.02
        assert math.isclose(c1["est_latency_ms"], expected_lat, rel_tol=1e-12)

    # Reject BW16 / killed / unshipped codecs and invalid K alignment.
    for bad in ("bw16", "BW16-R3", "bw16_r4", "ec_e8", "pair_tans", "hidm_16d", "e8_bise6", ""):
        with pytest.raises(ValueError):
            compute_tile_aligned_codec_cost(64, 256, bad)
    for codec, bad_k in (("l5_d8_g128_4bpw", 704), ("xort2_g128", 192), ("affine_q4_g64", 100), ("mxfp4", 48)):
        with pytest.raises(ValueError, match="alignment"):
            compute_tile_aligned_codec_cost(64, bad_k, codec)
    with pytest.raises(TypeError):
        compute_tile_aligned_codec_cost(True, 128, "bf16")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        compute_tile_aligned_codec_cost(64, 128, "bf16", active_prob=1.5)


def test_analytic_gradient_matches_central_finite_differences() -> None:
    rng = np.random.default_rng(7)
    n_units, n_opts, n_layers = 6, 4, 3
    d = rng.uniform(0.05, 0.8, size=(n_units, n_opts))
    layers = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)
    coupling = np.array([0.1, 0.6, 1.1], dtype=np.float64)
    raw_edges = [
        (0, 1, rng.normal(scale=0.3, size=(n_opts, n_opts))),
        (1, 0, rng.normal(scale=0.2, size=(n_opts, n_opts))),
        (2, 4, rng.normal(scale=0.25, size=(n_opts, n_opts))),
        (3, 5, -0.4 * np.ones((n_opts, n_opts))),
    ]
    merged = _rco_parse_h12_edges(raw_edges, n_units, n_opts)
    ekeys = sorted(merged)
    eu = np.array([k[0] for k in ekeys], dtype=np.int64)
    ev = np.array([k[1] for k in ekeys], dtype=np.int64)
    em = np.stack([merged[k] for k in ekeys], axis=0)
    emt = np.swapaxes(em, 1, 2).copy()

    logits = rng.normal(size=(n_units, n_opts))
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    d_pin = np.array([0.05, 0.0, 0.02], dtype=np.float64)

    for conc_f in (0.55, 1.0):
        _, grad = _rco_eval_coupled_loss_and_grad(
            p, d, d, 0.123,
            layer_free=layers, d_pin_layer=d_pin, coupling=coupling,
            eta=1.3, concavity_f=conc_f, eps_d=1e-12, has_coupling=True,
            edge_u=eu, edge_v=ev, edge_m=em, edge_mt=emt, need_grad=True,
        )
        assert grad is not None
        h = 1e-6
        fd = np.zeros_like(p)
        for i in range(n_units):
            for k in range(n_opts):
                pp = p.copy()
                pm = p.copy()
                pp[i, k] += h
                pm[i, k] -= h
                lp, _ = _rco_eval_coupled_loss_and_grad(
                    pp, d, d, 0.123,
                    layer_free=layers, d_pin_layer=d_pin, coupling=coupling,
                    eta=1.3, concavity_f=conc_f, eps_d=1e-12, has_coupling=True,
                    edge_u=eu, edge_v=ev, edge_m=em, edge_mt=emt, need_grad=False,
                )
                lm, _ = _rco_eval_coupled_loss_and_grad(
                    pm, d, d, 0.123,
                    layer_free=layers, d_pin_layer=d_pin, coupling=coupling,
                    eta=1.3, concavity_f=conc_f, eps_d=1e-12, has_coupling=True,
                    edge_u=eu, edge_v=ev, edge_m=em, edge_mt=emt, need_grad=False,
                )
                fd[i, k] = (lp - lm) / (2.0 * h)
        rel_err = float(np.max(np.abs(grad - fd) / np.maximum(np.abs(fd), 1.0)))
        assert rel_err < 1e-6, f"concavity_f={conc_f}: rel_err={rel_err}"


@pytest.mark.parametrize("q", [1, 2, 3])
def test_manifold_feasibility_and_zero_discrete_overshoot(q: int) -> None:
    inst = _make_coupled_moe_instance(100 + q, n_layers=16, units_per_layer=3, n_opts=4, q=q)
    res = solve_rco_multibudget_allocation(
        inst["distortions"],  # type: ignore[arg-type]
        inst["costs"],  # type: ignore[arg-type]
        inst["budgets"],  # type: ignore[arg-type]
        is_moe=True,
        unit_layers=inst["unit_layers"],  # type: ignore[arg-type]
        unit_blocks=inst["unit_blocks"],  # type: ignore[arg-type]
        moe_coupling=inst["moe_coupling"],  # type: ignore[arg-type]
        eta=float(inst["eta"]),  # type: ignore[arg-type]
        concavity_f=float(inst["concavity_f"]),  # type: ignore[arg-type]
        h12_edges=inst["h12_edges"],  # type: ignore[arg-type]
        strict_interior=True,
        general_anchor_weight=0.20,
    )
    assert res["q"] == q
    assert res["is_moe"] is True
    assert res["max_continuous_viol"] <= 1e-10
    assert res["max_discrete_overshoot"] == 0.0
    assert all(s >= 0.0 for s in res["constraint_slack"])
    assert res["polish_swaps_tried"] <= DEFAULT_RCO_MAX_POLISH_SWAPS
    assert res["polish_swaps_accepted"] <= res["polish_swaps_tried"]
    assert res["loss_discrete"] <= res["loss_baseline"] + 1e-15
    probs = res["continuous_probs"]
    assert probs.shape == inst["distortions"].shape  # type: ignore[union-attr]
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-12)
    assert np.all(probs >= 0.0)


def test_exact_integer_bytes_mixed_scale_and_non_monotone_costs() -> None:
    # 12 GB-scale exact integer bytes paired with ~0.005 ms latencies (~1e13 dynamic range)
    # and deliberately unsorted/non-monotone cost columns.
    n_units = 16
    codecs = ["xort3_g128", "xort2_g128", "l5_d8_g128_3bpw", "affine_q4_g64"]
    byte_row = np.zeros((n_units, 4), dtype=np.float64)
    lat_row = np.zeros((n_units, 4), dtype=np.float64)
    rng = np.random.default_rng(19)
    for i in range(n_units):
        pa = 1.0 if i < 4 else float(rng.uniform(0.05, 0.25))
        for k, cn in enumerate(codecs):
            xf = 0.004 if SHIPPED_V1_ALLOC_MENU[cn]["requires_fwht"] else 0.0
            rep = compute_tile_aligned_codec_cost(
                4096, 4096, cn, metadata_bytes=31, active_prob=pa, transform_overhead_ms=xf
            )
            byte_row[i, k] = float(rep["total_bytes"] * 100)  # ~100x to hit ~12 GB scale
            lat_row[i, k] = rep["est_latency_ms"]
    costs = np.stack([byte_row, lat_row], axis=0)
    dist = rng.uniform(0.01, 0.5, size=(n_units, 4))
    w = np.full((n_units, 4), 0.25)
    b_bytes = int(math.floor(float(np.sum(w * byte_row))))
    b_lat = float(np.sum(w * lat_row))
    res = solve_rco_multibudget_allocation(
        dist, costs, [float(b_bytes), b_lat], is_moe=True, strict_interior=True
    )
    assert res["max_continuous_viol"] <= 1e-10
    assert res["max_discrete_overshoot"] == 0.0
    exact_sum = sum(int(byte_row[i, res["assignment"][i]]) for i in range(n_units))
    assert exact_sum <= b_bytes
    assert res["bucket_fits"] is not None
    assert "16GB" in res["bucket_fits"]

    # Extreme distortion scale (overflow protection on g_tan**2).
    res_big = solve_rco_multibudget_allocation(
        dist * 1e180, byte_row.astype(np.int64), [b_bytes], is_moe=False, strict_interior=True
    )
    assert res_big["max_discrete_overshoot"] == 0.0
    assert math.isfinite(res_big["loss_discrete"])
    assert math.isfinite(res_big["loss_continuous"])

    res_tiny = solve_rco_multibudget_allocation(
        dist * 1e-14, byte_row.astype(np.int64), [b_bytes], is_moe=False, strict_interior=True
    )
    assert res_tiny["max_discrete_overshoot"] == 0.0
    assert res_tiny["loss_discrete"] <= res_tiny["loss_baseline"] + 1e-28


def test_guards_infeasible_collinear_pinned_fallback_and_dense_q1() -> None:
    d = np.array([[1.0, 0.5, 0.1], [0.9, 0.4, 0.2], [0.8, 0.6, 0.3]], dtype=np.float64)
    c0 = np.array([[1.0, 2.0, 4.0], [1.0, 3.0, 5.0], [2.0, 3.0, 4.0]], dtype=np.float64)
    c1 = np.array([[4.0, 2.0, 1.0], [2.0, 4.0, 5.0], [3.0, 1.0, 4.0]], dtype=np.float64)
    c2 = np.stack([c0, c1], axis=0)

    # Dense q >= 2 rejected.
    with pytest.raises(ValueError, match="MoE-only"):
        solve_rco_multibudget_allocation(d, c2, [7.0, 8.0], is_moe=False)

    # Anti-lobotomy anchor < 0.20 rejected.
    with pytest.raises(ValueError, match="anti-lobotomy"):
        solve_rco_multibudget_allocation(d, c0, [7.0], general_anchor_weight=0.19)
    assert DEFAULT_MIN_GENERAL_ANCHOR_WEIGHT == 0.20

    # NaN / Inf / bool rejected.
    d_nan = d.copy()
    d_nan[0, 1] = np.nan
    with pytest.raises(ValueError):
        solve_rco_multibudget_allocation(d_nan, c0, [7.0])
    c_inf = c0.copy()
    c_inf[1, 0] = np.inf
    with pytest.raises(ValueError):
        solve_rco_multibudget_allocation(d, c_inf, [7.0])
    with pytest.raises(TypeError):
        solve_rco_multibudget_allocation(d, c0, [7.0], is_moe=1)  # type: ignore[arg-type]

    # Infeasible and boundary budgets.
    c_min = float(np.sum(c0.min(axis=1)))  # 4.0
    c_max = float(np.sum(c0.max(axis=1)))  # 13.0
    with pytest.raises(ValueError, match="infeasible"):
        solve_rco_multibudget_allocation(d, c0, [c_min - 0.1], strict_interior=True)
    with pytest.raises(ValueError, match="strict interior"):
        solve_rco_multibudget_allocation(d, c0, [c_min], strict_interior=True)
    with pytest.raises(ValueError, match="strict interior"):
        solve_rco_multibudget_allocation(d, c0, [c_max], strict_interior=True)

    # strict_interior=False handles exact boundary B == c_min and slack B >= c_max.
    res_min = solve_rco_multibudget_allocation(d, c0, [c_min], strict_interior=False)
    assert res_min["assignment"] == [0, 0, 0]
    assert res_min["max_discrete_overshoot"] == 0.0
    res_max = solve_rco_multibudget_allocation(d, c0, [c_max + 5.0], strict_interior=False)
    assert res_max["assignment"] == [2, 2, 2]
    assert res_max["max_discrete_overshoot"] == 0.0

    # Rank-deficient / collinear rows rejected when strict_interior=True.
    c_col = np.stack([c0, 2.0 * c0 + 1.0], axis=0)
    with pytest.raises(ValueError, match="collinear|Rank-deficient"):
        solve_rco_multibudget_allocation(d, c_col, [7.0, 17.0], is_moe=True, strict_interior=True)

    # Empty joint intersection (each budget individually inside (c_min, c_max)).
    ca = np.array([[0.0, 1.0], [0.0, 1.0]], dtype=np.float64)
    cb = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float64)
    cc = np.array([[0.0, 0.5], [0.5, 0.0]], dtype=np.float64)
    # Non-collinear triplet with ca + cb = 2 constant -> ca <= 0.5 and cb <= 0.5 impossible.
    c_disj = np.stack([ca, cb], axis=0)
    with pytest.raises(ValueError):
        solve_rco_multibudget_allocation(
            np.array([[1.0, 0.5], [1.0, 0.5]]), c_disj, [0.5, 0.5], is_moe=True, strict_interior=False
        )
    # Strictly non-collinear empty joint intersection under strict_interior=True:
    # unit 0: [(0, 1), (1, 0), (0.9, 0.9)], unit 1: [(0, 1), (1, 0), (0.8, 0.95)] -> sum(c0+c1) >= 2.0!
    c_e0 = np.array([[0.0, 1.0, 0.9], [0.0, 1.0, 0.8]], dtype=np.float64)
    c_e1 = np.array([[1.0, 0.0, 0.9], [1.0, 0.0, 0.95]], dtype=np.float64)
    with pytest.raises(ValueError, match="infeasible|joint"):
        solve_rco_multibudget_allocation(
            np.ones((2, 3)), np.stack([c_e0, c_e1], axis=0), [0.4, 0.4], is_moe=True, strict_interior=True
        )
    _ = cc  # silence unused

    # Continuously interior, discretely infeasible -> fail-closed ValueError.
    with pytest.raises(ValueError, match="infeasible discrete"):
        solve_rco_multibudget_allocation(
            np.array([[1.0, 0.5, 0.2]]),
            np.array([[[0.0, 1.0, 0.9]], [[1.0, 0.0, 0.9]]]),
            [0.5, 0.5],
            is_moe=True,
            strict_interior=False,
        )

    # Pinned units unchanged + all-pinned fast path + infeasible pinned error.
    res_pin = solve_rco_multibudget_allocation(
        d, c0, [8.0], pinned_choices={0: 2}, strict_interior=True
    )
    assert res_pin["assignment"][0] == 2
    assert res_pin["continuous_probs"][0, 2] == 1.0
    res_all_pin = solve_rco_multibudget_allocation(
        d, c0, [13.0], pinned_choices={0: 0, 1: 1, 2: 2}, strict_interior=True
    )
    assert res_all_pin["assignment"] == [0, 1, 2]
    assert res_all_pin["iters_run"] == 0
    with pytest.raises(ValueError, match="infeasible"):
        solve_rco_multibudget_allocation(d, c0, [5.0], pinned_choices={0: 2, 1: 2})

    # Monotone fallback forced when optimal feasible baseline beats 0-iter/0-polish RCO.
    ex = solve_exact_exhaustive_allocation(d, c0, [8.0])
    res_fb = solve_rco_multibudget_allocation(
        d, c0, [8.0], baseline_assignment=ex["assignment"], max_iters=0, max_polish_swaps=0
    )
    assert res_fb["loss_discrete"] <= ex["loss"] + 1e-15
    if res_fb["used_fallback"]:
        assert res_fb["assignment"] == ex["assignment"]

    # Infeasible baseline is NEVER returned.
    res_bad_base = solve_rco_multibudget_allocation(d, c0, [6.0], baseline_assignment=[2, 2, 2])
    assert res_bad_base["max_discrete_overshoot"] == 0.0
    assert res_bad_base["assignment"] != [2, 2, 2]

    # Self-loop in h12_edges rejected.
    with pytest.raises(ValueError, match="self-loop"):
        solve_rco_multibudget_allocation(d, c0, [7.0], h12_edges=[(0, 0, np.zeros((3, 3)))])


def test_coupled_swap_polish_monotonicity_and_sign_cancellation() -> None:
    # 2 units in same block, tight budget=1 so exactly one of (0,1) or (1,0) can upgrade.
    # Start RCO with max_iters=0 (prefers (0,0) or (1,0)), verify polish finds the strictly better
    # 2-unit coupled swap via negative cross-Hessian H_12 entry at (1, 0) vs (0, 1).
    d = np.array([[1.0, 0.9], [1.0, 0.9]], dtype=np.float64)
    c = np.array([[0.0, 1.0], [0.0, 1.0]], dtype=np.float64)
    h12 = np.array([[0.0, 0.5], [-0.8, 0.0]], dtype=np.float64)
    r0 = solve_rco_multibudget_allocation(
        d, c, [1.0], unit_blocks=[0, 0], h12_edges=[(0, 1, h12)],
        max_iters=0, max_polish_swaps=0, baseline_assignment=[0, 0],
    )
    r1 = solve_rco_multibudget_allocation(
        d, c, [1.0], unit_blocks=[0, 0], h12_edges=[(0, 1, h12)],
        max_iters=0, max_polish_swaps=50, baseline_assignment=[0, 0],
    )
    assert r1["loss_discrete"] <= r0["loss_discrete"] + 1e-15
    assert r1["assignment"] == [1, 0]
    assert math.isclose(r1["loss_discrete"], 1.1)
    assert r1["polish_swaps_tried"] <= 50
    assert r1["polish_swaps_accepted"] <= r1["polish_swaps_tried"]

    # Also verify Phase 2 accepts a 2-unit coupled swap on units beyond the top-4 fractional set.
    d6 = np.array([[1.0, 0.9]] * 6, dtype=np.float64)
    c6 = np.array([[0.0, 1.0]] * 6, dtype=np.float64)
    h6 = [(4, 5, np.array([[0.0, 0.6], [-0.9, 0.0]], dtype=np.float64))]
    p0 = solve_rco_multibudget_allocation(
        d6, c6, [1.0], unit_blocks=[0, 0, 1, 1, 2, 2], h12_edges=h6,
        max_iters=0, max_polish_swaps=0,
    )
    p1 = solve_rco_multibudget_allocation(
        d6, c6, [1.0], unit_blocks=[0, 0, 1, 1, 2, 2], h12_edges=h6,
        max_iters=0, max_polish_swaps=50,
    )
    assert p1["loss_discrete"] <= p0["loss_discrete"] + 1e-15


def test_exhaustive_small_instance_parity_and_state_cap() -> None:
    rng = np.random.default_rng(42)
    n_units, n_opts = 8, 3
    d = rng.uniform(0.1, 1.0, size=(n_units, n_opts)) * np.array([1.0, 0.55, 0.25])
    c0 = np.array([1, 2, 4], dtype=np.int64)[None, :] * rng.integers(1, 4, size=(n_units, 1))
    budget0 = int(np.sum(c0.min(axis=1)) + 0.45 * np.sum(c0.max(axis=1) - c0.min(axis=1)))

    # q=1 dense additive parity vs exact brute force (3^8 = 6,561 states).
    ex1 = solve_exact_exhaustive_allocation(d, c0, [budget0])
    assert ex1["num_states_checked"] == 3 ** 8
    rco1 = solve_rco_multibudget_allocation(
        d, c0, [budget0], is_moe=False, unit_blocks=[0] * n_units, strict_interior=True
    )
    assert rco1["max_discrete_overshoot"] == 0.0
    gap1 = (rco1["loss_discrete"] - ex1["loss"]) / ex1["loss"]
    assert gap1 >= -1e-12
    assert gap1 < 0.005, f"q=1 gap={gap1:.5f}"

    # q=2 coupled MoE parity vs exact brute force (inequality mode matches Cp <= b when c1 is
    # non-monotone and strictly slack at the global optimum).
    c1 = rng.uniform(0.5, 2.0, size=(n_units, 1)) * np.array([1.2, 0.9, 1.5])
    w = np.full((n_units, n_opts), 1.0 / n_opts)
    b_vec = [float(int(np.sum(w * c0))), float(np.sum(w * c1))]
    layers = np.array([0, 0, 1, 1, 2, 2, 3, 3], dtype=np.int64)
    coup = np.array([0.05, 0.2, 0.3, 0.4], dtype=np.float64)
    edges = [(0, 1, -0.05 * np.eye(3)), (2, 3, 0.04 * np.eye(3))]
    ex2 = solve_exact_exhaustive_allocation(
        d, np.stack([c0.astype(np.float64), c1], axis=0), b_vec,
        unit_layers=layers, moe_coupling=coup, eta=0.5, h12_edges=edges,
    )
    rco2 = solve_rco_multibudget_allocation(
        d, np.stack([c0.astype(np.float64), c1], axis=0), b_vec,
        is_moe=True, unit_layers=layers, unit_blocks=[0] * n_units,
        moe_coupling=coup, eta=0.5, h12_edges=edges, strict_interior=False,
    )
    assert rco2["max_discrete_overshoot"] == 0.0
    assert rco2["loss_discrete"] >= ex2["loss"] - 1e-12
    assert rco2["loss_discrete"] <= rco2["loss_baseline"] + 1e-15
    assert (rco2["loss_discrete"] - ex2["loss"]) / ex2["loss"] < 0.005

    # Also verify strict_interior=True never exceeds baseline on the same non-monotone q=2 problem.
    rco2_eq = solve_rco_multibudget_allocation(
        d, np.stack([c0.astype(np.float64), c1], axis=0), b_vec,
        is_moe=True, unit_layers=layers, unit_blocks=layers,
        moe_coupling=coup, eta=0.5, h12_edges=edges, strict_interior=True,
    )
    assert rco2_eq["max_continuous_viol"] <= 1e-10
    assert rco2_eq["max_discrete_overshoot"] == 0.0
    assert rco2_eq["loss_discrete"] <= rco2_eq["loss_baseline"] + 1e-15

    # Huge state space rejected without overflow/hang.
    with pytest.raises(ValueError, match="exceeds max_states"):
        solve_exact_exhaustive_allocation(np.ones((200, 4)), np.ones((1, 200, 4)), [200.0])

    # Existing dense q=1 KKT allocator untouched (parity check).
    kkt = solve_hutchinson_kkt_allocation([1.0, 2.0, 4.0, 8.0], target_bpw=3.5, r_min=3.0, r_max=4.0)
    assert len(kkt["discrete_bits"]) == 4


def test_wall_time_budget_n256_and_n512() -> None:
    """Verify <= 50 ms (N=256) and <= 150 ms (N=512) on unthrottled Apple Silicon.

    Mirrors ``test_embedding_rank_cpu.py`` by scaling headroom on shared CI/Linux VMs and
    unquiesced background-QoS ``fast-worker --pausable`` runs (E-core throttled when a GPU
    job shares the host; timed checks run under ``--profile bench`` with ``budget_scale=1.0``).
    """
    is_ci = bool(os.environ.get("CI") or os.environ.get("GITHUB_ACTIONS"))
    is_bg_worker = os.environ.get("FAST_WORKER_PREEMPTIBLE") == "1"
    budget_scale = 4.0 if (is_ci or is_bg_worker) else (3.0 if sys.platform != "darwin" else 1.0)

    inst_256 = _make_coupled_moe_instance(776, n_layers=64, units_per_layer=4, n_opts=4, q=3)
    solve_rco_multibudget_allocation(
        inst_256["distortions"],  # type: ignore[arg-type]
        inst_256["costs"],  # type: ignore[arg-type]
        inst_256["budgets"],  # type: ignore[arg-type]
        is_moe=True,
        unit_layers=inst_256["unit_layers"],  # type: ignore[arg-type]
        moe_coupling=inst_256["moe_coupling"],  # type: ignore[arg-type]
        eta=float(inst_256["eta"]),  # type: ignore[arg-type]
        h12_edges=inst_256["h12_edges"],  # type: ignore[arg-type]
    )
    times_256 = []
    for _ in range(5):
        r256 = solve_rco_multibudget_allocation(
            inst_256["distortions"],  # type: ignore[arg-type]
            inst_256["costs"],  # type: ignore[arg-type]
            inst_256["budgets"],  # type: ignore[arg-type]
            is_moe=True,
            unit_layers=inst_256["unit_layers"],  # type: ignore[arg-type]
            moe_coupling=inst_256["moe_coupling"],  # type: ignore[arg-type]
            eta=float(inst_256["eta"]),  # type: ignore[arg-type]
            h12_edges=inst_256["h12_edges"],  # type: ignore[arg-type]
        )
        assert r256["max_continuous_viol"] <= 1e-10
        assert r256["max_discrete_overshoot"] == 0.0
        times_256.append(r256["wall_ms"])
    assert min(times_256) <= 50.0 * budget_scale, (
        f"N=256 K=4 q=3 wall_ms={times_256} (limit={50.0 * budget_scale:.1f} ms)"
    )

    inst_512 = _make_coupled_moe_instance(777, n_layers=128, units_per_layer=4, n_opts=4, q=3)
    solve_rco_multibudget_allocation(
        inst_512["distortions"],  # type: ignore[arg-type]
        inst_512["costs"],  # type: ignore[arg-type]
        inst_512["budgets"],  # type: ignore[arg-type]
        is_moe=True,
        unit_layers=inst_512["unit_layers"],  # type: ignore[arg-type]
        moe_coupling=inst_512["moe_coupling"],  # type: ignore[arg-type]
        eta=float(inst_512["eta"]),  # type: ignore[arg-type]
        h12_edges=inst_512["h12_edges"],  # type: ignore[arg-type]
    )
    times_512 = []
    for _ in range(5):
        r = solve_rco_multibudget_allocation(
            inst_512["distortions"],  # type: ignore[arg-type]
            inst_512["costs"],  # type: ignore[arg-type]
            inst_512["budgets"],  # type: ignore[arg-type]
            is_moe=True,
            unit_layers=inst_512["unit_layers"],  # type: ignore[arg-type]
            moe_coupling=inst_512["moe_coupling"],  # type: ignore[arg-type]
            eta=float(inst_512["eta"]),  # type: ignore[arg-type]
            h12_edges=inst_512["h12_edges"],  # type: ignore[arg-type]
        )
        assert r["max_continuous_viol"] <= 1e-10
        assert r["max_discrete_overshoot"] == 0.0
        times_512.append(r["wall_ms"])
    assert min(times_512) <= 150.0 * budget_scale, (
        f"N=512 K=4 q=3 wall_ms={times_512} (limit={150.0 * budget_scale:.1f} ms)"
    )


def test_twenty_seeded_coupled_moe_beats_additive_rushton_and_evopress() -> None:
    import time

    rco_losses: list[float] = []
    add_losses: list[float] = []
    evo_losses: list[float] = []
    rco_ms_list: list[float] = []
    evo_ms_list: list[float] = []

    for seed in range(20):
        inst = _make_coupled_moe_instance(1000 + seed, n_layers=40, units_per_layer=3, n_opts=4, q=3)
        d = inst["distortions"]
        c = inst["costs"]
        b = inst["budgets"]
        ul = inst["unit_layers"]
        ub = inst["unit_blocks"]
        mc = inst["moe_coupling"]
        eta = float(inst["eta"])  # type: ignore[arg-type]
        cf = float(inst["concavity_f"])  # type: ignore[arg-type]
        h12 = inst["h12_edges"]

        a_add = _additive_rushton_baseline(d, c, b)  # type: ignore[arg-type]
        l_add = _coupled_loss_ref(a_add, d, ul, mc, eta, cf, h12)  # type: ignore[arg-type]

        res = solve_rco_multibudget_allocation(
            d, c, b,  # type: ignore[arg-type]
            is_moe=True, unit_layers=ul, unit_blocks=ub,  # type: ignore[arg-type]
            moe_coupling=mc, eta=eta, concavity_f=cf, h12_edges=h12,  # type: ignore[arg-type]
            baseline_assignment=a_add, max_polish_swaps=500, seed=seed,
        )
        assert res["max_continuous_viol"] <= 1e-10
        assert res["max_discrete_overshoot"] == 0.0
        assert res["polish_swaps_tried"] <= 500
        rco_ms_list.append(float(res["wall_ms"]))

        t0 = time.perf_counter()
        _, l_evo = _evopress_baseline(
            a_add, d, c, b, ul, mc, eta, cf, h12, n_swaps=5_000, seed=seed  # type: ignore[arg-type]
        )
        evo_ms_list.append((time.perf_counter() - t0) * 1000.0)

        add_losses.append(l_add)
        rco_losses.append(float(res["loss_discrete"]))
        evo_losses.append(l_evo)

    mean_add = float(np.mean(add_losses))
    mean_rco = float(np.mean(rco_losses))
    mean_evo = float(np.mean(evo_losses))
    gain_vs_add = (mean_add - mean_rco) / mean_add
    # Use median per-seed wall time so a single --pausable SIGSTOP pause cannot skew the ratio.
    time_ratio = float(np.median(rco_ms_list)) / max(float(np.median(evo_ms_list)), 1e-9)
    assert gain_vs_add >= 0.05, f"Expected >= 5% gain vs Additive Rushton, got {gain_vs_add:.4%}"
    assert mean_rco <= mean_evo + 1e-12, f"Expected RCO ({mean_rco:.6f}) <= EvoPress ({mean_evo:.6f})"
    assert time_ratio <= 0.30, f"Expected RCO/EvoPress wall <= 0.30x, got {time_ratio:.3f}x"


def test_rushton_hook_preserves_default_and_supports_rco_with_wave0b() -> None:
    trunk_blocks = [
        {"name": "layers.0.linear_attn.in_proj_qkv.weight", "layer": 0, "n_params": 65536, "lambda_base": 0.2},
        {"name": "layers.0.mlp.gate.weight", "layer": 0, "n_params": 4096, "lambda_base": 0.5, "current_bpw": 16.0},
        {"name": "layers.1.linear_attn.in_proj_qkv.weight", "layer": 1, "n_params": 65536, "lambda_base": 0.2},
        {"name": "layers.2.linear_attn.in_proj_qkv.weight", "layer": 2, "n_params": 65536, "lambda_base": 0.2},
        {"name": "layers.3.linear_attn.in_proj_qkv.weight", "layer": 3, "n_params": 65536, "lambda_base": 0.2},
        {"name": "layers.4.linear_attn.in_proj_qkv.weight", "layer": 4, "n_params": 65536, "lambda_base": 0.2},
        {"name": "layers.5.linear_attn.in_proj_qkv.weight", "layer": 5, "n_params": 65536, "lambda_base": 0.2},
    ]
    rng = np.random.default_rng(11)
    pi = rng.uniform(0.02, 0.35, size=(6, 8))
    kl_m = np.full((6,), 0.4, dtype=np.float64)
    exp_d = rng.uniform(0.1, 1.0, size=(6, 8))
    rtaq = np.zeros((6, 8), dtype=bool)
    rtaq[2, 0] = True
    kwargs = dict(
        pi_counts_or_probs=pi,
        kl_frozen_moe=kl_m,
        expert_distortion=exp_d,
        expert_params=16384,
        expert_hot_bpw=3.25,
        expert_cold_bpw=2.25,
        uma_budget_bytes=560_000,
        rtaq_reserve_mask=rtaq,
        force_full_layers=(5,),
        trunk_options_bpw=(4.5, 6.5, 8.5),
        r_min_trunk=4.0,
        r_max_trunk=8.5,
    )
    r_def = allocate_joint_trunk_moe_rushton(trunk_blocks, **kwargs)
    r_exp = allocate_joint_trunk_moe_rushton(trunk_blocks, solver="rushton", **kwargs)
    assert set(r_def.keys()) == set(r_exp.keys())
    assert "solver" not in r_def
    assert r_def["trunk_bpw"] == r_exp["trunk_bpw"]
    assert r_def["total_bytes"] == r_exp["total_bytes"]
    assert np.array_equal(r_def["moe_allocation"]["hot_mask"], r_exp["moe_allocation"]["hot_mask"])

    # Invalid solver rejected.
    with pytest.raises(ValueError, match="solver"):
        allocate_joint_trunk_moe_rushton(trunk_blocks, solver="bogus", **kwargs)

    # RCO with tight (UMA, Lat(B=1), Lat(B=8)) budgets.
    lat1_cap = r_def["est_latency_ms_by_b"][1] * 1.02
    lat8_cap = r_def["est_latency_ms_by_b"][8] * 1.02
    r_rco = allocate_joint_trunk_moe_rushton(
        trunk_blocks,
        solver="rco",
        latency_budgets_ms={1: lat1_cap, 8: lat8_cap},
        **kwargs,
    )
    assert r_rco["solver"] == "rco"
    assert "rco_report" in r_rco
    for key in r_def:
        assert key in r_rco
    assert r_rco["total_bytes"] <= 560_000
    assert r_rco["slack_bytes"] == 560_000 - r_rco["total_bytes"]
    assert r_rco["est_latency_ms_by_b"][1] <= lat1_cap + 1e-12
    assert r_rco["est_latency_ms_by_b"][8] <= lat8_cap + 1e-12
    assert r_rco["trunk_bpw"]["layers.0.linear_attn.in_proj_qkv.weight"] == 8.0  # L0 GDN pinned
    assert r_rco["trunk_bpw"]["layers.0.mlp.gate.weight"] == 16.0  # router pinned
    hm = r_rco["moe_allocation"]["hot_mask"]
    assert bool(hm[2, 0])  # rtaq reserved
    assert bool(np.all(hm[5, :]))  # force_full_layers
    assert r_rco["total_hot_slots"] == int(np.sum(hm))

    # Passing h12_edges on unpinned trunk blocks (indices 2, 3) succeeds and keeps schema intact.
    r_h12 = allocate_joint_trunk_moe_rushton(
        trunk_blocks,
        solver="rco",
        latency_budgets_ms={1: lat1_cap, 8: lat8_cap},
        h12_edges=[(2, 3, -0.02 * np.eye(3, dtype=np.float64))],
        max_polish_swaps=200,
        **kwargs,
    )
    assert r_h12["solver"] == "rco"
    assert r_h12["total_bytes"] <= 560_000
    assert r_h12["rco_report"]["polish_swaps_tried"] <= 200

    # Strictly tighter latency cap than Rushton's solution forces RCO to reduce latency under cap.
    r_min = allocate_joint_trunk_moe_rushton(trunk_blocks, **{**kwargs, "uma_budget_bytes": 497_664})
    tight_lat1 = 0.5 * (r_min["est_latency_ms_by_b"][1] + r_def["est_latency_ms_by_b"][1])
    assert tight_lat1 < r_def["est_latency_ms_by_b"][1]
    r_tight = allocate_joint_trunk_moe_rushton(
        trunk_blocks, solver="rco", latency_budgets_ms={1: tight_lat1}, **kwargs
    )
    assert r_tight["total_bytes"] <= 560_000
    assert r_tight["est_latency_ms_by_b"][1] <= tight_lat1 + 1e-12

    # Wave 0B guard blocks quantized oQ4e -> 2.25/3.25 under solver="rco".
    with pytest.raises(ValueError, match="Wave 0B"):
        allocate_joint_trunk_moe_rushton(
            trunk_blocks, solver="rco", expert_source_format="oQ4e", **kwargs
        )
    r_rco_ok = allocate_joint_trunk_moe_rushton(
        trunk_blocks, solver="rco", expert_source_format="oQ4e", allow_lossy_cold_repack=True, **kwargs
    )
    assert r_rco_ok["solver"] == "rco"

    # Dense model with q >= 2 (UMA + latency cap) rejected under solver="rco".
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with pytest.raises(ValueError, match="MoE-only"):
            allocate_joint_trunk_moe_rushton(
                trunk_blocks,
                uma_budget_bytes=560_000,
                r_max_trunk=8.5,
                trunk_options_bpw=(4.5, 6.5, 8.5),
                solver="rco",
                latency_budgets_ms={1: 10.0},
            )
        # Dense q=0 (no budgets) returns cleanly with skipped report.
        r_nb = allocate_joint_trunk_moe_rushton(
            trunk_blocks, r_max_trunk=8.5, trunk_options_bpw=(4.5, 6.5, 8.5), solver="rco"
        )
        assert r_nb["rco_report"]["skipped"] is True


def test_score_allocation_pareto_frontier_and_no_scipy() -> None:
    specs = [{"n_out": 256, "k_in": 256, "active_prob": 1.0 if i < 2 else 0.15} for i in range(6)]
    codecs = ["xort2_g128", "xort3_g128", "affine_q4_g64"]
    # Highly skewed distortion across units -> huge mixed-bit upside vs uniform -> PASS.
    dist_skew = np.array(
        [
            [2.0, 0.5, 0.05],
            [1.8, 0.4, 0.04],
            [0.05, 0.04, 0.03],
            [0.04, 0.03, 0.02],
            [0.03, 0.02, 0.015],
            [0.02, 0.015, 0.01],
        ],
        dtype=np.float64,
    )
    c_min = sum(compute_tile_aligned_codec_cost(256, 256, "xort2_g128")["total_bytes"] for _ in range(6))
    c_max = sum(compute_tile_aligned_codec_cost(256, 256, "affine_q4_g64")["total_bytes"] for _ in range(6))
    mid = (c_min + c_max) // 2
    front = score_allocation_pareto_frontier(
        specs, codecs, dist_skew, [c_min, mid, c_max],
        unit_blocks=[0] * 6, run_exact_check=True, general_anchor_weight=0.25,
    )
    assert front["verdict"] == "PASS"
    assert front["exact_check_passed"] is True
    assert front["hindsight_upside"]["max_kl_reduction_frac"] >= 0.05
    pf = front["pareto_front"]
    assert len(pf) >= 1
    # Verify strict non-dominance on Pareto front.
    for i, a in enumerate(pf):
        for j, b in enumerate(pf):
            if i == j:
                continue
            dom = (
                b["total_bytes"] <= a["total_bytes"]
                and b["est_latency_ms_b1"] <= a["est_latency_ms_b1"] + 1e-15
                and b["loss"] <= a["loss"] + 1e-15
                and (
                    b["total_bytes"] < a["total_bytes"]
                    or b["est_latency_ms_b1"] < a["est_latency_ms_b1"] - 1e-15
                    or b["loss"] < a["loss"] - 1e-15
                )
            )
            assert not dom

    # Flat distortions -> < 5% KL and < 1.10x work/s -> KILL.
    dist_flat = np.full((6, 3), 1.0, dtype=np.float64)
    front_kill = score_allocation_pareto_frontier(specs, codecs, dist_flat, [c_min, mid])
    assert front_kill["verdict"] == "KILL"
    assert "insufficient_hindsight_upside" in front_kill["kill_reasons"]

    # Infeasible byte budget -> KILL.
    front_inf = score_allocation_pareto_frontier(specs, codecs, dist_skew, [c_min - 1])
    assert front_inf["verdict"] == "KILL"
    assert "infeasible_budget" in front_inf["kill_reasons"]

    # BW16 rejected, Wave 0B guard on expert unit enforced, dense multi-budget rejected.
    with pytest.raises(ValueError, match="killed"):
        score_allocation_pareto_frontier(specs, ["bw16", "xort2_g128"], dist_skew[:, :2], [c_min])
    exp_specs = copy.deepcopy(specs)
    exp_specs[2]["is_expert"] = True
    with pytest.raises(ValueError, match="Wave 0B"):
        score_allocation_pareto_frontier(
            exp_specs, ["xort2_g128", "xort3_g128"], dist_skew[:, :2], [mid], expert_source_format="mxfp4"
        )
    with pytest.raises(ValueError, match="MoE-only"):
        score_allocation_pareto_frontier(
            specs, codecs, dist_skew, [mid], is_moe=False, latency_budgets_by_b={1: 10.0}
        )

    # Constants sanity + zero scipy/cvxpy imported.
    assert DEFAULT_RCO_MAX_ITERS == 200
    assert DEFAULT_RCO_LR == 0.05
    assert DEFAULT_RCO_BETAS == (0.9, 0.999)
    assert DEFAULT_RCO_EPS == 1e-8
    assert DEFAULT_RCO_VIOL_TOL == 1e-10
    assert DEFAULT_RCO_NEWTON_ITERS == 20
    assert DEFAULT_RCO_MIN_PROB == 1e-9
    assert "scipy" not in sys.modules
    assert "cvxpy" not in sys.modules


def test_p1_1_inequality_retract_kkt_and_strict_false_40l_parity() -> None:
    # Standalone _rco_entropic_retract(..., inequality=True) must enforce complementary slackness.
    rng = np.random.default_rng(202601)
    for trial in range(120):
        q = (trial % 3) + 1
        nf = int(rng.integers(4, 24))
        k_opt = int(rng.integers(2, 6))
        c_raw = rng.uniform(0.0, 1.0, size=(q, nf, k_opt))
        # Shift- and span-normalize per row like the solver.
        c_min = c_raw.min(axis=2, keepdims=True)
        span = np.maximum(np.sum(c_raw.max(axis=2, keepdims=True) - c_min, axis=1, keepdims=True), 1e-9)
        c_act = np.ascontiguousarray((c_raw - c_min) / span, dtype=np.float64)
        c_flat = c_act.reshape(q, nf * k_opt)
        w_feas = rng.dirichlet(np.ones((k_opt,)), size=nf)
        # Mix active (tight) and slack budgets by adding random positive offsets on some rows.
        b_act = c_flat @ w_feas.ravel() + rng.choice([0.0, 0.0, 0.05, 0.25], size=q)
        logits = rng.normal(0.0, 1.5, size=(nf, k_opt))
        ok, p, _, lam, viol = _rco_entropic_retract(
            logits, c_act, c_flat, b_act, None, max_newton=100, viol_tol=1e-10, inequality=True
        )
        res = (c_flat @ p.ravel()) - b_act
        kkt = max(abs(float(res[r])) if float(lam[r]) > 0.0 else max(0.0, float(res[r])) for r in range(q))
        assert np.all(lam >= 0.0), f"trial={trial}: negative lam={lam}"
        assert ok, f"trial={trial} q={q}: failed to converge, viol={viol}, kkt={kkt}"
        assert viol <= 1e-10
        assert kkt <= 1e-8, f"trial={trial} q={q}: kkt={kkt}, lam={lam}, res={res}"
        assert float(np.max(np.abs(lam * res))) <= 1e-6, f"trial={trial}: lam*res={lam * res}"

    # 5-seed 40L N=120 K=4 q=3: strict_interior=False must match strict_interior=True (no collapse).
    add_l, eq_l, iq_l = [], [], []
    for seed in range(5):
        inst = _make_coupled_moe_instance(1000 + seed, n_layers=40, units_per_layer=3, n_opts=4, q=3)
        d = inst["distortions"]
        c = inst["costs"]
        b = inst["budgets"]
        ul = inst["unit_layers"]
        ub = inst["unit_blocks"]
        mc = inst["moe_coupling"]
        eta = float(inst["eta"])  # type: ignore[arg-type]
        cf = float(inst["concavity_f"])  # type: ignore[arg-type]
        h12 = inst["h12_edges"]
        a_add = _additive_rushton_baseline(d, c, b)  # type: ignore[arg-type]
        add_l.append(_coupled_loss_ref(a_add, d, ul, mc, eta, cf, h12))  # type: ignore[arg-type]
        r_eq = solve_rco_multibudget_allocation(
            d, c, b,  # type: ignore[arg-type]
            is_moe=True, unit_layers=ul, unit_blocks=ub, moe_coupling=mc,  # type: ignore[arg-type]
            eta=eta, concavity_f=cf, h12_edges=h12, baseline_assignment=a_add,  # type: ignore[arg-type]
            strict_interior=True, max_polish_swaps=500, seed=seed,
        )
        r_iq = solve_rco_multibudget_allocation(
            d, c, b,  # type: ignore[arg-type]
            is_moe=True, unit_layers=ul, unit_blocks=ub, moe_coupling=mc,  # type: ignore[arg-type]
            eta=eta, concavity_f=cf, h12_edges=h12, baseline_assignment=a_add,  # type: ignore[arg-type]
            strict_interior=False, max_polish_swaps=500, seed=seed,
        )
        assert r_iq["max_continuous_viol"] <= 1e-10
        assert r_iq["max_discrete_overshoot"] == 0.0
        eq_l.append(float(r_eq["loss_discrete"]))
        iq_l.append(float(r_iq["loss_discrete"]))
    m_add, m_eq, m_iq = float(np.mean(add_l)), float(np.mean(eq_l)), float(np.mean(iq_l))
    gain_eq = (m_add - m_eq) / m_add
    gain_iq = (m_add - m_iq) / m_add
    assert gain_iq >= 0.10, f"strict_interior=False collapsed: gain_iq={gain_iq:.4%} vs gain_eq={gain_eq:.4%}"
    assert abs(gain_iq - gain_eq) <= 0.03, f"gain_iq={gain_iq:.4%} diverged from gain_eq={gain_eq:.4%}"


def test_p1_2_multipass_violated_inactive_and_no_act_idx_leak(monkeypatch: pytest.MonkeyPatch) -> None:
    import fast_shared.mixed_bit_calibrator as mbc

    # 50 random q=3 anti-correlated constraint runs under strict_interior=False.
    rng = np.random.default_rng(314159)
    for seed in range(50):
        nf, k_opt = 8, 4
        c0 = rng.uniform(0.0, 1.0, size=(nf, k_opt))
        c1 = np.clip(1.0 - c0 + rng.normal(0.0, 0.25, size=(nf, k_opt)), 0.0, 1.5)
        c2 = np.clip(c0 - 0.8 * c1 + rng.uniform(0.5, 1.2, size=(nf, k_opt)), 0.0, 2.0)
        costs = np.stack([c0, c1, c2], axis=0)
        # Pick a feasible integer reference assignment so discrete feasibility is guaranteed.
        a_ref = rng.integers(0, k_opt, size=nf)
        b_ref = np.array([float(np.sum(costs[r, np.arange(nf), a_ref])) for r in range(3)])
        # Slacken c1 and c2 slightly so some rows start inactive and get activated on retraction.
        budgets = b_ref + np.array([0.05, 0.20, 0.08])
        d = rng.uniform(0.0, 1.0, size=(nf, k_opt)) - 0.8 * c2
        res = solve_rco_multibudget_allocation(
            d, costs, budgets, is_moe=True, strict_interior=False, seed=seed, max_iters=60
        )
        p = res["continuous_probs"]
        spans = np.array([float(np.sum(costs[r].max(axis=1) - costs[r].min(axis=1))) for r in range(3)])
        for r in range(3):
            if spans[r] > 0.0:
                norm_viol = (float(np.sum(costs[r] * p)) - float(budgets[r])) / spans[r]
                assert norm_viol <= 1e-8, f"seed={seed} r={r}: norm_viol={norm_viol}"
        assert res["max_continuous_viol"] <= 1e-8
        assert res["max_discrete_overshoot"] == 0.0

    # Verify failed backtrack after local active-set drop does NOT mutate outer act_idx.
    orig_retract = mbc._rco_entropic_retract
    c0 = np.array([[0.0, 1.0, 0.0]] * 4, dtype=np.float64)
    c1 = np.array([[0.0, 0.0, 1.0]] * 4, dtype=np.float64)
    costs2 = np.stack([c0, c1], axis=0)
    # 1.0 + 3.5 = 4.5 > 4.0 forces inequality init with only row 0 active (c0=1.0, c1=1.5 < 3.5).
    d2 = np.array([[0.5, 0.6, 0.0]] * 4, dtype=np.float64)
    seen_rows: list[np.ndarray] = []
    injected = {"drop": False, "fail": False}

    def _wrapped(log_p_base: np.ndarray, c_act: np.ndarray, c_act_flat: np.ndarray, b_act: np.ndarray, *args: object, **kwargs: object):  # type: ignore[no-untyped-def]
        if kwargs.get("inequality") and c_act.shape[0] == 1 and not injected["drop"]:
            seen_rows.append(c_act.copy())
            injected["drop"] = True
            # Return a point strictly slack on row 0 (so local cand_act drops it) and violating row 1.
            p_fake = np.array([[0.0, 0.0, 1.0]] * 4, dtype=np.float64)
            return True, p_fake, np.log(np.maximum(p_fake, 1e-30)), np.zeros((1,)), 0.0
        if kwargs.get("inequality") and injected["drop"] and not injected["fail"] and c_act.shape[0] == 1:
            seen_rows.append(c_act.copy())
            injected["fail"] = True
            return False, np.full_like(log_p_base, 1.0 / 3.0), np.zeros_like(log_p_base), np.zeros((1,)), 1.0
        if kwargs.get("inequality") and injected["drop"]:
            seen_rows.append(c_act.copy())
        return orig_retract(log_p_base, c_act, c_act_flat, b_act, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(mbc, "_rco_entropic_retract", _wrapped)
    res2 = solve_rco_multibudget_allocation(
        d2, costs2, [1.0, 3.5], is_moe=True, strict_interior=False, max_iters=5
    )
    assert res2["max_discrete_overshoot"] == 0.0
    assert injected["drop"] and injected["fail"]
    # The retry right after the injected failure must still receive row 0 (NOT dropped or leaked to row 1).
    assert seen_rows[2].shape == seen_rows[0].shape and np.allclose(seen_rows[2], seen_rows[0]), (
        f"act_idx leaked after failed backtrack: shapes={[r.shape for r in seen_rows[:4]]}"
    )


def test_p1_3_p2_1_p2_2_rushton_hook_lambda_t_exact_lat_and_metadata() -> None:
    trunk_blocks = [
        {"name": "layers.1.linear_attn.in_proj_qkv.weight", "layer": 0, "n_params": 65536, "lambda_base": 0.2},
        {"name": "layers.2.linear_attn.in_proj_qkv.weight", "layer": 1, "n_params": 65536, "lambda_base": 0.2},
        {"name": "layers.3.linear_attn.in_proj_qkv.weight", "layer": 2, "n_params": 65536, "lambda_base": 0.2},
        {"name": "layers.4.linear_attn.in_proj_qkv.weight", "layer": 3, "n_params": 65536, "lambda_base": 0.2},
    ]
    rng = np.random.default_rng(77)
    pi = rng.uniform(0.05, 0.35, size=(4, 4))  # 16 unpinned experts
    pi[1, 3] = 0.0  # unvisited expert for median imputation symmetry
    kl_m = np.full((4,), 0.4, dtype=np.float64)
    exp_d = rng.uniform(0.1, 0.8, size=(4, 4))
    base_kw = dict(
        pi_counts_or_probs=pi,
        kl_frozen_moe=kl_m,
        expert_distortion=exp_d,
        expert_params=16384,
        expert_hot_bpw=3.25,
        expert_cold_bpw=2.25,
        uma_budget_bytes=420_000,
        trunk_options_bpw=(4.5, 6.5, 8.0),
        r_min_trunk=4.0,
        r_max_trunk=8.0,
        impute_unvisited="median",
    )
    # P1-3: Huge lambda_t penalizes hot experts via pi_prob_opt -> Rushton and RCO both pick hot=0.
    r_rush_lt = allocate_joint_trunk_moe_rushton(trunk_blocks, lambda_t=1e6, **base_kw)
    assert r_rush_lt["total_hot_slots"] == 0
    r_rco_lt = allocate_joint_trunk_moe_rushton(trunk_blocks, solver="rco", lambda_t=1e6, **base_kw)
    assert r_rco_lt["total_hot_slots"] == 0, f"expected 0 hot slots, got {r_rco_lt['total_hot_slots']}"
    assert r_rco_lt["rco_report"]["latency_budget_uses_imputed_pi"] is False

    # P2-1: Rushton's own est_latency_ms_by_b passed back as latency_budgets_ms never fails by 1 ULP.
    # min_total_bytes = 4 * (65536 * 4.5 / 8) + 16 * (16384 * 2.25 / 8) = 221_184 B.
    for bw in (199.9, 273.0, 300.3, 546.0):
        for uma in (221_184, 280_000, 360_000):
            kw = {**base_kw, "dram_bw_gbs": bw, "uma_budget_bytes": uma}
            rd = allocate_joint_trunk_moe_rushton(trunk_blocks, **kw)
            caps = {1: rd["est_latency_ms_by_b"][1], 8: rd["est_latency_ms_by_b"][8]}
            rr = allocate_joint_trunk_moe_rushton(
                trunk_blocks, solver="rco", latency_budgets_ms=caps, **kw
            )
            assert rr["total_bytes"] <= uma
            assert rr["est_latency_ms_by_b"][1] <= caps[1]
            assert rr["est_latency_ms_by_b"][8] <= caps[8]
            assert rr["rco_report"]["constraint_units"] == ["bytes", "ms", "ms"]

    # P2-2: Tight latency cap leaves huge UMA slack -> storage_active becomes False, pullback updated.
    rd_tight = allocate_joint_trunk_moe_rushton(trunk_blocks, **{**base_kw, "uma_budget_bytes": 300_000})
    rd_min = allocate_joint_trunk_moe_rushton(trunk_blocks, **{**base_kw, "uma_budget_bytes": 221_184})
    assert rd_tight["storage_active"] is True
    cap_mid = 0.5 * (rd_min["est_latency_ms_by_b"][1] + rd_tight["est_latency_ms_by_b"][1])
    rr_lat = allocate_joint_trunk_moe_rushton(
        trunk_blocks, solver="rco", latency_budgets_ms={1: cap_mid}, **{**base_kw, "uma_budget_bytes": 300_000}
    )
    assert rr_lat["total_bytes"] < rd_tight["total_bytes"]
    assert rr_lat["storage_active"] is False
    # Verify router_pullback and effective_layer_lambda match compute_mm_router_pullback at final trunk_bpw.
    ld = np.array(
        [2.0 ** (-2.0 * rr_lat["trunk_bpw"][tb["name"]]) for tb in trunk_blocks], dtype=np.float64
    )
    exp_lam, exp_pb = compute_mm_router_pullback(
        np.full((4,), 0.2), kl_m, ld, eta=rr_lat["eta"], concavity_f=rr_lat["concavity_f"]
    )
    assert np.allclose(rr_lat["effective_layer_lambda"], exp_lam, rtol=1e-12, atol=1e-12)
    assert np.allclose(rr_lat["router_pullback"], exp_pb, rtol=1e-12, atol=1e-12)


def test_p1_4_pareto_validation_error_narrowing_and_small_scale_gap(monkeypatch: pytest.MonkeyPatch) -> None:
    import fast_shared.mixed_bit_calibrator as mbc

    specs = [{"n_out": 256, "k_in": 256} for _ in range(3)]
    codecs = ["xort2_g128", "xort3_g128"]
    dist = np.array([[1.0, 0.2], [0.8, 0.1], [0.5, 0.05]], dtype=np.float64)
    c_min = 3 * compute_tile_aligned_codec_cost(256, 256, "xort2_g128")["total_bytes"]
    c_max = 3 * compute_tile_aligned_codec_cost(256, 256, "xort3_g128")["total_bytes"]
    mid = (c_min + c_max) // 2

    with pytest.raises(ValueError, match="unit_blocks"):
        score_allocation_pareto_frontier(specs, codecs, dist, [mid], unit_blocks=[0])
    with pytest.raises(ValueError, match="max_polish_swaps"):
        score_allocation_pareto_frontier(specs, codecs, dist, [mid], max_polish_swaps=-5)
    with pytest.raises(ValueError, match="max_exact_states"):
        score_allocation_pareto_frontier(specs, codecs, dist, [mid], max_exact_states=0)
    with pytest.raises(ValueError, match="exact_gap_tol"):
        score_allocation_pareto_frontier(specs, codecs, dist, [mid], exact_gap_tol=-0.01)
    with pytest.raises(TypeError, match="is_moe"):
        score_allocation_pareto_frontier(specs, codecs, dist, [mid], is_moe=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="run_exact_check"):
        score_allocation_pareto_frontier(specs, codecs, dist, [mid], run_exact_check="yes")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="allow_lossy_cold_repack"):
        score_allocation_pareto_frontier(specs, codecs, dist, [mid], allow_lossy_cold_repack=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="seed"):
        score_allocation_pareto_frontier(specs, codecs, dist, [mid], seed=True)

    # Non-infeasibility ValueError from RCO is propagated, not silently absorbed.
    def _boom(*args: object, **kwargs: object) -> dict[str, object]:
        raise ValueError("Non-finite coupled objective encountered")

    monkeypatch.setattr(mbc, "solve_rco_multibudget_allocation", _boom)
    with pytest.raises(ValueError, match="Non-finite"):
        score_allocation_pareto_frontier(specs, codecs, dist, [mid])

    # Genuine _RcoInfeasibleError on a feasible budget records rco_failed and still runs exact check.
    def _inf(*args: object, **kwargs: object) -> dict[str, object]:
        raise _RcoInfeasibleError("infeasible discrete budget")

    monkeypatch.setattr(mbc, "solve_rco_multibudget_allocation", _inf)
    pf_fail = score_allocation_pareto_frontier(specs, codecs, dist, [mid], run_exact_check=True)
    assert "rco_failed" in pf_fail["kill_reasons"]
    assert pf_fail["exact_check_passed"] is False
    assert pf_fail["budgets"][0]["exact"] is not None
    assert pf_fail["budgets"][0]["exact"]["passed"] is False

    # Small-scale distortion (ex_loss ~ 4e-5): a 2,475% suboptimal RCO must fail exact_check.
    dist_small = np.array([[4.0e-5, 1.0e-5], [1.0e-3, 1.0e-5], [1.0e-5, 2.0e-5]], dtype=np.float64)
    # Budget allows exactly 1 upgrade: optimal is [0, 1, 0] (loss 6e-5); [0, 0, 0] gives 1.05e-3 (~1650% gap).
    b_one = c_min + (c_max - c_min) // 3

    def _subopt(*args: object, **kwargs: object) -> dict[str, object]:
        return {"assignment": [0, 0, 0], "wall_ms": 0.1}

    monkeypatch.setattr(mbc, "solve_rco_multibudget_allocation", _subopt)
    pf_gap = score_allocation_pareto_frontier(specs, codecs, dist_small, [b_one], run_exact_check=True)
    assert pf_gap["exact_check_passed"] is False
    assert "exact_check_failed" in pf_gap["kill_reasons"]
    assert pf_gap["budgets"][0]["exact"]["passed"] is False


def test_p1_5_and_p2_4_exact_int64_above_2p53_and_fractional_interior() -> None:
    big = 1 << 53  # 9_007_199_254_740_992
    # Mixed [2*big - 1, 2.0]: np.asarray([2*big-1, 2.0]) would round 2*big-1 up to 2*big!
    c_big = np.array([[big - 1, big], [big - 1, big]], dtype=np.int64)
    c_small = np.array([[1.0, 1.0], [1.0, 1.0]], dtype=np.float64)
    d = np.array([[1.0, 0.1], [1.0, 0.2]], dtype=np.float64)
    res_mix = solve_rco_multibudget_allocation(
        d, [c_big, c_small], [2 * big - 1, 2.0], is_moe=True, strict_interior=False
    )
    a = res_mix["assignment"]
    assert int(c_big[0, a[0]]) + int(c_big[1, a[1]]) <= 2 * big - 1
    assert a == [1, 0]
    assert res_mix["max_discrete_overshoot"] == 0.0
    assert res_mix["constraint_slack"][0] == 0.0

    # Also test int64 3D array costs with mixed Python list budgets [2*big - 1, 2.0].
    c_3d = np.stack([c_big, np.array([[0, 1], [0, 1]], dtype=np.int64)], axis=0)
    res_3d = solve_rco_multibudget_allocation(
        d, c_3d, [2 * big - 1, 2.0], is_moe=True, strict_interior=False
    )
    a3 = res_3d["assignment"]
    assert int(c_big[0, a3[0]]) + int(c_big[1, a3[1]]) <= 2 * big - 1
    assert res_3d["max_discrete_overshoot"] == 0.0
    assert res_3d["constraint_slack"][0] == 0.0

    # Zero-span normalization above 2^53: base=big+1, delta=1 would collapse to 0 in naive float64.
    base = big + 1
    c_span = np.array([[base, base + 1], [base, base + 1]], dtype=np.int64)
    res_span = solve_rco_multibudget_allocation(
        d, c_span, [2 * base + 1], is_moe=False, strict_interior=True
    )
    as_ = res_span["assignment"]
    assert int(c_span[0, as_[0]]) + int(c_span[1, as_[1]]) == 2 * base + 1
    assert as_ == [1, 0]
    assert res_span["constraint_slack"][0] == 0.0
    assert res_span["max_discrete_overshoot"] == 0.0

    # solve_exact_exhaustive_allocation at (1 << 53) + 3 (float64 pre-screen must not drop exact state).
    c_ex = np.array([[0, big + 3], [0, 1]], dtype=np.int64)
    ex = solve_exact_exhaustive_allocation(d, c_ex, [big + 3])
    assert ex["assignment"] == [1, 0]
    assert ex["constraint_slack"] == [0.0]

    # P2-4: Fractional budget 2.5 on integer costs (min=2, max=4) is strictly interior.
    c_int = np.array([[1, 2], [1, 2]], dtype=np.int64)
    res_frac = solve_rco_multibudget_allocation(d, c_int, [2.5], is_moe=False, strict_interior=True)
    assert res_frac["assignment"] == [0, 0]
    assert res_frac["max_discrete_overshoot"] == 0.0
    assert math.isclose(res_frac["constraint_slack"][0], 0.5)
    with pytest.raises(ValueError, match="strict interior"):
        solve_rco_multibudget_allocation(d, c_int, [2.0], is_moe=False, strict_interior=True)
    with pytest.raises(ValueError, match="strict interior"):
        solve_rco_multibudget_allocation(d, c_int, [4.0], is_moe=False, strict_interior=True)
    with pytest.raises(ValueError, match="strict interior"):
        solve_rco_multibudget_allocation(d, c_int, [4.5], is_moe=False, strict_interior=True)
    with pytest.raises(ValueError, match="infeasible"):
        solve_rco_multibudget_allocation(d, c_int, [1.9], is_moe=False, strict_interior=True)


def test_p2_3_pareto_codec_alias_wave0b_masking_and_k3_gcd() -> None:
    specs = [{"n_out": 256, "k_in": 256, "active_prob": 1.0 if i == 0 else 0.25} for i in range(4)]
    dist2 = np.array([[1.0, 0.2], [0.8, 0.2], [0.6, 0.2], [0.4, 0.2]], dtype=np.float64)
    c_min = 4 * compute_tile_aligned_codec_cost(256, 256, "xort2_g128")["total_bytes"]
    c_max = 4 * compute_tile_aligned_codec_cost(256, 256, "mxfp4")["total_bytes"]

    # Alias canonicalization in bw_scale_by_codec & transform_overhead_ms_by_codec.
    pf_alias = score_allocation_pareto_frontier(
        specs,
        ["xort2_g128", "mxfp4"],
        dist2,
        [c_min],
        bw_scale_by_codec={"xort_g128": 0.5},
        transform_overhead_ms_by_codec={"xort_g128": 0.01},
    )
    pf_canon = score_allocation_pareto_frontier(
        specs,
        ["xort2_g128", "mxfp4"],
        dist2,
        [c_min],
        bw_scale_by_codec={"xort2_g128": 0.5},
        transform_overhead_ms_by_codec={"xort2_g128": 0.01},
    )
    assert math.isclose(
        pf_alias["budgets"][0]["methods"]["rco"]["est_latency_ms_b1"],
        pf_canon["budgets"][0]["methods"]["rco"]["est_latency_ms_b1"],
        rel_tol=0.0,
        abs_tol=1e-15,
    )
    with pytest.raises(ValueError, match="conflicting"):
        score_allocation_pareto_frontier(
            specs, ["xort2_g128", "mxfp4"], dist2, [c_min],
            bw_scale_by_codec={"xort_g128": 0.5, "xort2_g128": 0.75},
        )

    # Wave 0B masking: quantized mxfp4 + is_moe=True requires explicit is_expert;
    # with is_expert set, expert units are masked to mxfp4 while trunk units may use xort2_g128.
    with pytest.raises(ValueError, match="is_expert"):
        score_allocation_pareto_frontier(
            specs, ["mxfp4", "xort2_g128"], dist2, [c_max], is_moe=True, expert_source_format="mxfp4"
        )
    mixed_specs = copy.deepcopy(specs)
    for i, sp in enumerate(mixed_specs):
        sp["is_expert"] = i in (1, 2)
    b_xort = compute_tile_aligned_codec_cost(256, 256, "xort2_g128")["total_bytes"]
    b_mx = compute_tile_aligned_codec_cost(256, 256, "mxfp4")["total_bytes"]
    b_mixed = 2 * b_mx + 2 * b_xort
    pf_mix = score_allocation_pareto_frontier(
        mixed_specs, ["mxfp4", "xort2_g128"], dist2, [b_mixed, c_max],
        is_moe=True, expert_source_format="mxfp4", run_exact_check=True,
    )
    assert pf_mix["exact_check_passed"] is True
    for rec in pf_mix["candidates"]:
        assert rec["assignment"][1] == 0  # mxfp4 (index 0)
        assert rec["assignment"][2] == 0  # mxfp4 (index 0)
    assert pf_mix["budgets"][0]["methods"]["rco"]["assignment"] == [1, 0, 0, 1]

    # K=3 GCD check: unit_bytes covers ALL positive deltas, and exact_hit reflects 3rd option.
    one_spec = [{"n_out": 256, "k_in": 256}]
    codecs3 = ["xort2_g128", "l5_d8_g128_3bpw", "xort3_g128"]
    b0 = compute_tile_aligned_codec_cost(256, 256, codecs3[0])["total_bytes"]
    b1 = compute_tile_aligned_codec_cost(256, 256, codecs3[1])["total_bytes"]
    b2 = compute_tile_aligned_codec_cost(256, 256, codecs3[2])["total_bytes"]
    d1, d2_b = b1 - b0, b2 - b0
    assert d1 > 0 and d2_b > d1 and d2_b % d1 != 0
    pf_k3 = score_allocation_pareto_frontier(
        one_spec, codecs3, np.array([[1.0, 0.5, 0.1]]), [b2, b0 + d1 + d2_b], run_exact_check=False
    )
    gcd_b2 = pf_k3["budgets"][0]["gcd_check"]
    gcd_both = pf_k3["budgets"][1]["gcd_check"]
    assert gcd_b2["unit_bytes"] == math.gcd(d1, d2_b)
    assert gcd_b2["exact_hit"] is True
    # Cannot pick both option 1 and option 2 for the same single unit.
    assert gcd_both["exact_hit"] is False
