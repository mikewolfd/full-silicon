"""Pure-CPU unit tests for `fast_shared.power_planner` and `solve_gcd_byte_budget` (`fs-n6wy`)."""

from __future__ import annotations

import math
from pathlib import Path
from statistics import NormalDist
import subprocess
import sys
import time

import numpy as np
import pytest

from fast_shared.mixed_bit_calibrator import solve_gcd_byte_budget
from fast_shared.power_planner import (
    bonferroni_ratio_power,
    leave_one_out_sign_audit,
    plan_paired_comparison_power,
)


def _brute_force_subset_sum(costs: list[int], rem: int) -> int:
    best = 0
    n = len(costs)
    for mask in range(1 << n):
        s = 0
        for i in range(n):
            if (mask >> i) & 1:
                s += costs[i]
                if s > rem:
                    break
        if s <= rem and s > best:
            best = s
    return best


def test_power_planner_zero_mlx_and_zero_pyarrow_import_cpu() -> None:
    """`power_planner.py` is strictly zero-MLX and zero-pyarrow, even with both blocked."""
    mod_path = Path(__file__).resolve().parents[1] / "src" / "fast_shared" / "power_planner.py"
    code = (
        "import importlib.util, sys; "
        f"spec = importlib.util.spec_from_file_location('_iso_pp', {str(mod_path)!r}); "
        "iso = importlib.util.module_from_spec(spec); "
        "sys.modules['_iso_pp'] = iso; "
        "spec.loader.exec_module(iso); "
        "iso.bonferroni_ratio_power([10, 20, 30], [11, 19, 32]); "
        "iso.plan_paired_comparison_power([10, 20, 30], [11, 19, 32], num_comparisons=4); "
        "iso.leave_one_out_sign_audit([1.0, -0.1, -0.1]); "
        "assert 'mlx' not in sys.modules, 'standalone power_planner imported mlx'; "
        "assert 'pyarrow' not in sys.modules, 'standalone power_planner imported pyarrow'; "
        "import fast_shared.power_planner as pp; "
        "assert 'mlx' not in sys.modules, 'mlx imported via fast_shared.power_planner'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stderr={proc.stderr}"

    blocked = "\n".join(
        [
            "import sys",
            "for m in ('mlx', 'mlx.core', 'pyarrow', 'pyarrow.parquet', 'pyarrow.compute', 'pyarrow.ipc'):",
            "    sys.modules[m] = None",
            "import fast_shared.power_planner as pp",
            "assert pp.bonferroni_ratio_power([10, 20, 30], [11, 19, 32])['n_independent'] == 3",
            "assert pp.leave_one_out_sign_audit([1.0, -0.1, -0.1])['sign_reversal'] is True",
        ]
    )
    proc_b = subprocess.run([sys.executable, "-c", blocked], capture_output=True, text=True, check=False)
    assert proc_b.returncode == 0, f"stderr={proc_b.stderr}"


def test_bonferroni_ratio_power_exact_clustered_and_guards_cpu() -> None:
    """Verify paired delta-method ratio CI, Bonferroni scaling, zero-variance guard, and clustering."""
    x = np.array([10.0, 20.0, 30.0, 40.0, 25.0], dtype=np.float64)
    y = np.array([10.5, 19.0, 31.5, 38.0, 26.0], dtype=np.float64)
    r_exp = float(np.sum(y) / np.sum(x))
    z_exp = (y - r_exp * x) / float(np.mean(x))
    sd_exp = float(np.std(z_exp, ddof=1))
    se_exp = sd_exp / math.sqrt(len(x))

    res1 = bonferroni_ratio_power(x, y, target_half_width=0.025, num_comparisons=1, alpha=0.05)
    z1 = NormalDist().inv_cdf(1.0 - 0.05 / 2.0)
    assert math.isclose(res1["ratio"], r_exp, rel_tol=1e-12)
    assert math.isclose(res1["sd_z"], sd_exp, rel_tol=1e-12)
    assert math.isclose(res1["se"], se_exp, rel_tol=1e-12)
    assert math.isclose(res1["z_crit"], z1, rel_tol=1e-12)
    assert math.isclose(res1["half_width"], z1 * se_exp, rel_tol=1e-12)
    assert math.isclose(res1["ci_low"], r_exp - res1["half_width"], rel_tol=1e-12)
    assert math.isclose(res1["ci_high"], r_exp + res1["half_width"], rel_tol=1e-12)
    assert res1["required_independent_n"] == math.ceil((z1 * sd_exp / 0.025) ** 2)
    assert res1["meets_target"] is (res1["half_width"] <= 0.025)
    assert res1["n_items"] == 5 and res1["n_independent"] == 5

    res6 = bonferroni_ratio_power(x, y, target_half_width=0.025, num_comparisons=6, alpha=0.05)
    z6 = NormalDist().inv_cdf(1.0 - 0.05 / 12.0)
    assert math.isclose(res6["z_crit"], z6, rel_tol=1e-12)
    assert res6["z_crit"] > res1["z_crit"]
    assert res6["half_width"] > res1["half_width"]
    assert res6["required_independent_n"] >= res1["required_independent_n"]

    # Zero-variance guard (including FP-tricky decimal ratios)
    for xv, yv in (([1.0, 2.0, 4.0], [2.0, 4.0, 8.0]), ([1.0, 2.0, 3.0], [0.1, 0.2, 0.3]), ([2.0, 5.0], [0.0, 0.0])):
        rz = bonferroni_ratio_power(xv, yv)
        assert rz["sd_z"] == 0.0
        assert rz["se"] == 0.0
        assert rz["half_width"] == 0.0
        assert rz["required_independent_n"] == 0
        assert rz["meets_target"] is True

    # Tiny non-zero variance at 1e-20 scale must not be zeroed out
    rtiny = bonferroni_ratio_power([1.0, 2.0], [1e-20, 4e-20], target_half_width=1e-21)
    assert rtiny["sd_z"] > 0.0
    assert rtiny["required_independent_n"] > 0

    # Group clustering: repeating every row 5x with identical group_ids keeps all stats invariant
    gids = ["g0", "g1", "g2", "g3", "g4"]
    x_rep = np.tile(x, 5)
    y_rep = np.tile(y, 5)
    g_rep = gids * 5
    res_grp = bonferroni_ratio_power(x_rep, y_rep, group_ids=g_rep)
    assert res_grp["n_items"] == 25
    assert res_grp["n_independent"] == 5
    assert math.isclose(res_grp["ratio"], res1["ratio"], rel_tol=1e-12)
    assert math.isclose(res_grp["sd_z"], res1["sd_z"], rel_tol=1e-12)
    assert math.isclose(res_grp["se"], res1["se"], rel_tol=1e-12)
    assert res_grp["required_independent_n"] == res1["required_independent_n"]

    # Naive ungrouped call falsely shrinks SE when repeated pages share a group
    res_naive = bonferroni_ratio_power(x_rep, y_rep)
    assert res_naive["se"] < res_grp["se"]

    # Validation
    with pytest.raises(ValueError, match="strictly positive"):
        bonferroni_ratio_power([0.0, 0.0], [1.0, 2.0])
    with pytest.raises(ValueError, match="strictly positive"):
        bonferroni_ratio_power([-5.0, 2.0], [1.0, 2.0])
    with pytest.raises(ValueError, match="at least 2|At least 2"):
        bonferroni_ratio_power([10.0], [11.0])
    with pytest.raises(ValueError, match="at least 2|At least 2"):
        bonferroni_ratio_power([10.0, 20.0], [11.0, 22.0], group_ids=["same", "same"])
    with pytest.raises(ValueError, match="length mismatch"):
        bonferroni_ratio_power([1.0, 2.0], [1.0])
    with pytest.raises(ValueError, match="non-finite"):
        bonferroni_ratio_power([1.0, float("nan")], [1.0, 2.0])
    with pytest.raises(ValueError, match="alpha"):
        bonferroni_ratio_power([1.0, 2.0], [1.0, 2.0], alpha=0.0)
    with pytest.raises(ValueError, match="alpha"):
        bonferroni_ratio_power([1.0, 2.0], [1.0, 2.0], alpha=1.0)
    with pytest.raises(ValueError, match="target_half_width"):
        bonferroni_ratio_power([1.0, 2.0], [1.0, 2.0], target_half_width=0.0)
    with pytest.raises(ValueError, match="num_comparisons"):
        bonferroni_ratio_power([1.0, 2.0], [1.0, 2.0], num_comparisons=0)
    with pytest.raises(TypeError):
        bonferroni_ratio_power([1.0, 2.0], [1.0, 2.0], num_comparisons=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        bonferroni_ratio_power([1.0, 2.0], [1.0, 2.0], group_ids="ab")  # type: ignore[arg-type]


def test_plan_paired_comparison_power_cpu() -> None:
    """`plan_paired_comparison_power` returns both 5% gain (2.5 pp) and 2% guard (1.0 pp) plans."""
    x = [100.0, 120.0, 80.0, 110.0, 90.0, 105.0]
    y = [104.0, 118.0, 85.0, 112.0, 93.0, 102.0]
    plan = plan_paired_comparison_power(x, y, num_comparisons=3, alpha=0.05)
    assert "gain_5pct" in plan and "guard_2pct" in plan
    assert plan["gain_5pct"]["target_half_width"] == pytest.approx(0.025)
    assert plan["guard_2pct"]["target_half_width"] == pytest.approx(0.010)
    assert plan["guard_2pct"]["required_independent_n"] > plan["gain_5pct"]["required_independent_n"]
    assert plan["n_independent"] == 6 and plan["num_comparisons"] == 3


def test_leave_one_out_sign_audit_and_grouping_cpu() -> None:
    """`leave_one_out_sign_audit` catches outlier sign reversals, zero-crossings, and grouped docs."""
    # Single positive outlier masking negative majority
    pos = leave_one_out_sign_audit([10.0, -0.2, -0.2, -0.2, -0.2], ids=["d0", "d1", "d2", "d3", "d4"])
    assert pos["sign_reversal"] is True
    assert pos["influential_ids"] == ["d0"]
    assert pos["full_mean"] == pytest.approx(9.2 / 5.0)
    assert pos["min_loo_mean"] == pytest.approx(-0.2)
    assert pos["max_loo_mean"] == pytest.approx(9.4 / 4.0)
    assert pos["max_abs_shift"] == pytest.approx(abs(-0.2 - pos["full_mean"]))
    assert len(pos["per_item"]) == 5

    # Single negative outlier masking positive majority
    neg = leave_one_out_sign_audit([0.1, -5.0, 0.2, 0.1], ids=["a", "bad", "c", "d"])
    assert neg["sign_reversal"] is True
    assert neg["influential_ids"] == ["bad"]

    # Non-zero mean turning to exact zero when dropping an item
    zero_turn = leave_one_out_sign_audit([1.0, -1.0, 0.5], ids=["a", "b", "c"])
    assert zero_turn["sign_reversal"] is True
    assert zero_turn["influential_ids"] == ["a", "c"]

    # Already-zero mean does not flag sign reversal
    for vals in ([1.0, -1.0], [0.0, 0.0, 0.0], [0.1, 0.2, -0.3]):
        res0 = leave_one_out_sign_audit(vals)
        assert res0["sign_reversal"] is False
        assert res0["influential_ids"] == []

    # Stable positive signal
    stable = leave_one_out_sign_audit([0.5, 0.4, 0.6, 0.5])
    assert stable["sign_reversal"] is False
    assert stable["influential_ids"] == []

    # Giant-outlier cancellation accuracy
    giant = leave_one_out_sign_audit([1e16, -1.0, -1.0, -1.0], ids=["huge", "a", "b", "c"])
    assert giant["sign_reversal"] is True
    assert giant["influential_ids"] == ["huge"]
    assert giant["min_loo_mean"] == pytest.approx(-1.0)

    # Grouped audit catches multi-page outlier doc that item-level LOO misses
    deltas = [2.0, 2.0, 2.0, 2.0, 2.0, -1.0, -1.0, -1.0, -1.0]
    gids = ["outlier_doc"] * 5 + ["d1", "d2", "d3", "d4"]
    ungrouped = leave_one_out_sign_audit(deltas)
    assert ungrouped["sign_reversal"] is False
    grouped = leave_one_out_sign_audit(deltas, group_ids=gids)
    assert grouped["grouped"] is True
    assert grouped["n_items"] == 9 and grouped["n_units"] == 5
    assert grouped["sign_reversal"] is True
    assert grouped["influential_ids"] == ["outlier_doc"]
    assert grouped["min_loo_mean"] == pytest.approx(-1.0)

    # Validation
    with pytest.raises(ValueError):
        leave_one_out_sign_audit([])
    with pytest.raises(ValueError):
        leave_one_out_sign_audit([1.0])
    with pytest.raises(ValueError):
        leave_one_out_sign_audit([1.0, 2.0], group_ids=["g", "g"])
    with pytest.raises(ValueError):
        leave_one_out_sign_audit([1.0, 2.0], ids=["only_one"])
    with pytest.raises(ValueError):
        leave_one_out_sign_audit([1.0, float("inf")])
    with pytest.raises(TypeError):
        leave_one_out_sign_audit([1.0, 2.0], ids="ab")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        leave_one_out_sign_audit([1.0, 2.0], group_ids="ab")  # type: ignore[arg-type]


def test_solve_gcd_byte_budget_brute_force_parity_cpu() -> None:
    """`solve_gcd_byte_budget` matches exhaustive brute force across 200 randomized fixtures."""
    rng = np.random.default_rng(20261215)
    for _ in range(200):
        n = int(rng.integers(0, 11))
        scale = int(rng.choice([1, 2, 16, 4096, 1 << 20]))
        raw = [int(rng.integers(0, 25)) * scale for _ in range(n)]
        if n > 0 and scale <= 4096 and rng.random() < 0.25:
            raw[int(rng.integers(0, n))] += 1  # introduce coprime term within bounded DP size
        base = int(rng.integers(0, 50)) * scale
        rem_offset = int(rng.integers(-5, max(10, sum(c // max(1, scale) for c in raw) + 10)))
        budget = max(0, base + rem_offset * scale + int(rng.integers(0, 3)))

        res_nosel = solve_gcd_byte_budget(raw, budget, base_bytes=base, return_selection=False)
        res_sel = solve_gcd_byte_budget(raw, budget, base_bytes=base, return_selection=True)
        assert res_nosel["selected_indices"] is None

        pos = [c for c in raw if c > 0]
        exp_unit = math.gcd(*pos) if pos else 1
        assert res_sel["unit_bytes"] == exp_unit
        assert res_nosel["unit_bytes"] == exp_unit

        rem = budget - base
        if rem < 0:
            for r in (res_nosel, res_sel):
                assert r["feasible"] is False
                assert r["exact_hit"] is False
                assert r["best_bytes"] == base
                assert r["slack_bytes"] == rem
                assert r["selected_indices"] is None
        else:
            exp_add = _brute_force_subset_sum(raw, rem)
            exp_best = base + exp_add
            for r in (res_nosel, res_sel):
                assert r["feasible"] is True
                assert r["best_bytes"] == exp_best
                assert r["slack_bytes"] == budget - exp_best
                assert r["exact_hit"] is (exp_best == budget)
            sel = res_sel["selected_indices"]
            assert sel is not None
            assert sel == sorted(set(sel))
            assert all(0 <= idx < n for idx in sel)
            assert sum(raw[idx] for idx in sel) == exp_add
            for idx, c in enumerate(raw):
                if c == 0:
                    assert idx in sel


def test_solve_gcd_byte_budget_edges_and_256_item_perf_cpu() -> None:
    """Verify GCD solver edge cases, strict bool rejection, and fast 256-item model budget."""
    # best_units == cap_units with nonzero remainder must report exact_hit=False
    r_rem = solve_gcd_byte_budget([4096, 8192], 10000, return_selection=True)
    assert r_rem["feasible"] is True
    assert r_rem["best_bytes"] == 8192
    assert r_rem["slack_bytes"] == 1808
    assert r_rem["exact_hit"] is False
    assert r_rem["selected_indices"] == [1]

    # All-fit fast path with huge budget
    huge_budget = 1 << 60
    r_all = solve_gcd_byte_budget([0, 4096, 12288], huge_budget, base_bytes=1024, return_selection=True)
    assert r_all["best_bytes"] == 1024 + 16384
    assert r_all["selected_indices"] == [0, 1, 2]
    assert r_all["exact_hit"] is False

    # Oversized coprime item > rem does not stall DP
    r_over = solve_gcd_byte_budget([4096, 8192, 10**12 + 1], 12288, return_selection=True)
    assert r_over["exact_hit"] is True
    assert r_over["unit_bytes"] == 1
    assert r_over["selected_indices"] == [0, 1]

    # Exact zero remaining budget with 0-cost items
    r_zero = solve_gcd_byte_budget([0, 4096, 0], 5000, base_bytes=5000, return_selection=True)
    assert r_zero["feasible"] is True and r_zero["exact_hit"] is True
    assert r_zero["selected_indices"] == [0, 2]

    # 1D numpy integer array accepted
    r_np = solve_gcd_byte_budget(np.asarray([1024, 2048, 4096], dtype=np.int64), 3072, return_selection=True)
    assert r_np["exact_hit"] is True and r_np["selected_indices"] == [0, 1]

    # Reject bools (including np.bool_), floats, negative ints, bare str/bytes/memoryview even when budget < base
    for bad_call in (
        lambda: solve_gcd_byte_budget([True], 10),  # type: ignore[list-item]
        lambda: solve_gcd_byte_budget([np.bool_(False)], 10),  # type: ignore[list-item]
        lambda: solve_gcd_byte_budget([10], True),  # type: ignore[arg-type]
        lambda: solve_gcd_byte_budget([10], 20, base_bytes=False),  # type: ignore[arg-type]
        lambda: solve_gcd_byte_budget([10], 20, max_dp_bytes=True),  # type: ignore[arg-type]
        lambda: solve_gcd_byte_budget([1.5], 10),  # type: ignore[list-item]
        lambda: solve_gcd_byte_budget("123", 10),  # type: ignore[arg-type]
        lambda: solve_gcd_byte_budget(b"123", 10),  # type: ignore[arg-type]
        lambda: solve_gcd_byte_budget(memoryview(b"\x01\x02\x03"), 10),  # type: ignore[arg-type]
    ):
        with pytest.raises(TypeError):
            bad_call()
    for bad_val in (
        lambda: solve_gcd_byte_budget([-1], 10),
        lambda: solve_gcd_byte_budget([-1], 0, base_bytes=10),
        lambda: solve_gcd_byte_budget([1], -1),
        lambda: solve_gcd_byte_budget([1], 10, base_bytes=-1),
        lambda: solve_gcd_byte_budget([1], 10, max_dp_bytes=0),
        lambda: solve_gcd_byte_budget([1], 10, max_dp_bytes=-16),
        lambda: solve_gcd_byte_budget(np.zeros((2, 2), dtype=np.int64), 10),
    ):
        with pytest.raises(ValueError):
            bad_val()

    # Single-item exact coprime hit succeeds in O(n) without entering bitset DP
    big = 10**19
    r_single_exact = solve_gcd_byte_budget([1, big, big], big, return_selection=True)
    assert r_single_exact["feasible"] is True
    assert r_single_exact["exact_hit"] is True
    assert r_single_exact["best_bytes"] == big
    assert r_single_exact["selected_indices"] == [1]
    r_single = solve_gcd_byte_budget([0, 1, big, big], big, return_selection=True, max_dp_bytes=64)
    assert r_single["feasible"] is True
    assert r_single["exact_hit"] is True
    assert r_single["best_bytes"] == big
    assert r_single["slack_bytes"] == 0
    assert r_single["unit_bytes"] == 1
    assert r_single["selected_indices"] == [0, 2]

    # Coprime budget exceeding max_dp_bytes fails closed with ValueError (no MemoryError)
    with pytest.raises(ValueError, match="align or coarsen costs"):
        solve_gcd_byte_budget([1, big, big], big + 5)

    # History growth exceeding max_dp_bytes fails closed when return_selection=True
    hist_costs = [1] + [10] * 40
    r_hist_ok = solve_gcd_byte_budget(hist_costs, 200, return_selection=False, max_dp_bytes=200)
    assert r_hist_ok["exact_hit"] is True
    with pytest.raises(ValueError, match="align or coarsen costs"):
        solve_gcd_byte_budget(hist_costs, 200, return_selection=True, max_dp_bytes=200)

    # Realistic 256-item model upgrade budget (MiB-aligned expert/layer upgrades)
    mib = 1 << 20
    rng = np.random.default_rng(7)
    costs_256 = [int(k) * mib for k in rng.choice([2, 3, 4, 6, 8, 12], size=256)]
    base_256 = 18 * (1 << 30)
    budget_256 = base_256 + 777 * mib
    # Warmup
    out_256 = solve_gcd_byte_budget(costs_256, budget_256, base_bytes=base_256, return_selection=True)
    assert out_256["feasible"] is True
    assert out_256["exact_hit"] is True
    assert out_256["selected_indices"] is not None
    assert sum(costs_256[i] for i in out_256["selected_indices"]) == 777 * mib

    timings_ms: list[float] = []
    for _ in range(10):
        t0 = time.perf_counter()
        solve_gcd_byte_budget(costs_256, budget_256, base_bytes=base_256, return_selection=False)
        timings_ms.append((time.perf_counter() - t0) * 1000.0)
    assert min(timings_ms) < 50.0, f"Unexpectedly slow 256-item GCD solve: min={min(timings_ms):.3f} ms"


def test_power_planner_overflow_underflow_and_direct_fsum_precision_cpu() -> None:
    """`power_planner` converts float64 overflow/underflow to `ValueError` and keeps LOO exact."""
    # tail_p underflow to 0.0 and int->float overflow in num_comparisons
    with pytest.raises(ValueError, match="underflow"):
        bonferroni_ratio_power([1.0, 2.0], [1.0, 2.1], alpha=1e-300, num_comparisons=10**30)
    with pytest.raises(ValueError, match="underflow"):
        bonferroni_ratio_power([1.0, 2.0], [1.0, 2.1], alpha=0.05, num_comparisons=10**400)

    # math.fsum OverflowError converted to ValueError
    with pytest.raises(ValueError, match="overflow"):
        bonferroni_ratio_power([1e308, 1e308], [1.0, 1.0])
    with pytest.raises(ValueError, match="overflow"):
        bonferroni_ratio_power([1.0, 1.0], [1e308, 1e308])
    with pytest.raises(ValueError, match="overflow"):
        bonferroni_ratio_power([1e308, 1e308, 1.0], [1.0, 1.0, 1.0], group_ids=["g0", "g0", "g1"])
    with pytest.raises(ValueError, match="overflow"):
        leave_one_out_sign_audit([1e308, 1e308])

    # Non-finite sd_z overflow (np.std squaring 1e200 -> inf)
    with pytest.raises(ValueError, match="overflow"):
        bonferroni_ratio_power([1.0, 1.0], [1e200, -1e200])

    # (z_crit * sd_z / target_half_width)**2 overflow
    with pytest.raises(ValueError, match="required_independent_n overflows"):
        bonferroni_ratio_power([1.0, 1.0], [1.0, 2.0], target_half_width=1e-200)

    # Direct math.fsum for m <= 4096 preserves exact loo_sum despite 1e16 cancellation + 1e12 offset
    vals = [1.0, 1e16, -1e16, 1e12, 2.0]
    audit = leave_one_out_sign_audit(vals, ids=["one", "pos16", "neg16", "pos12", "two"])
    assert audit["full_sum"] == 1e12 + 3.0
    assert audit["per_item"][4]["loo_sum"] == 1e12 + 1.0

    # memoryview rejected
    with pytest.raises(TypeError):
        bonferroni_ratio_power(memoryview(b"\x01\x02"), [1.0, 2.0])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        leave_one_out_sign_audit([1.0, 2.0], group_ids=memoryview(b"ab"))  # type: ignore[arg-type]
