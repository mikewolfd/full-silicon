"""Pure-CPU unit, scaling, FPR/recall, [U2] sparse-disambiguation, and fuzz tests for hodge_cycle_verifier."""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time

import pytest

from fast_shared import hodge_cycle_verifier as hcv


# ---------------------------------------------------------------------------
# Graph & Realistic OCR Fault Generators (Pure Stdlib, Deterministic)
# ---------------------------------------------------------------------------


def _make_biconnected_graph(
    rng: random.Random,
    n_nodes: int,
    n_edges: int,
    *,
    min_deg3: bool = True,
) -> list[tuple[int, int]]:
    """Generate a guaranteed biconnected (and optionally min-deg >= 3) graph."""
    if n_edges < n_nodes:
        raise ValueError("n_edges must be >= n_nodes")
    pairs: list[tuple[int, int]] = [(i, (i + 1) % n_nodes) for i in range(n_nodes)]
    seen: set[tuple[int, int]] = set(pairs)
    deg = [2] * n_nodes

    if min_deg3 and n_nodes >= 4:
        step = n_nodes // 2
        for i in range(n_nodes):
            if len(pairs) >= n_edges:
                break
            if deg[i] >= 3:
                continue
            j = (i + step) % n_nodes
            if j == i or (i, j) in seen or (j, i) in seen:
                j = (i + 2) % n_nodes
            if j != i and (i, j) not in seen and (j, i) not in seen:
                seen.add((i, j))
                pairs.append((i, j))
                deg[i] += 1
                deg[j] += 1

    attempts = 0
    while len(pairs) < n_edges and attempts < n_edges * 20:
        attempts += 1
        u = rng.randrange(n_nodes)
        v = rng.randrange(n_nodes)
        if u != v and (u, v) not in seen and (v, u) not in seen:
            seen.add((u, v))
            pairs.append((u, v))
            deg[u] += 1
            deg[v] += 1
    return pairs


def _make_dense_t0(rng: random.Random) -> list[tuple[str, str, float, float]]:
    """T0: Dense biconnected 8-node 16-edge graph (all nodes degree >= 3)."""
    pots = [round(rng.uniform(0.0, 500.0), 2) for _ in range(8)]
    pairs = [(i, (i + 1) % 8) for i in range(8)] + [
        (0, 2),
        (0, 4),
        (1, 3),
        (1, 5),
        (2, 5),
        (2, 6),
        (3, 6),
        (4, 7),
    ]
    return [(f"n{u}", f"n{v}", round(pots[v] - pots[u], 2), 0.01) for u, v in pairs]


def _make_invoice_t1(
    rng: random.Random,
) -> tuple[list[tuple[str, str, float, float, str]], dict[str, object]]:
    """T1: Single-cycle 5-item invoice (6 nodes, 6 edges, 1 cycle)."""
    items = [round(rng.uniform(5.0, 250.0), 2) for _ in range(5)]
    sub = round(sum(items), 2)
    edges = [
        ("v0", "s1", items[0], 0.01, "item_0"),
        ("s1", "s2", items[1], 0.01, "item_1"),
        ("s2", "s3", items[2], 0.01, "item_2"),
        ("s3", "s4", items[3], 0.01, "item_3"),
        ("s4", "sub", items[4], 0.01, "item_4"),
        ("v0", "sub", sub, 0.01, "subtotal"),
    ]
    return edges, {"item_edges": [0, 1, 2, 3, 4], "subtotal_edge": 5}


def _make_invoice_t2(
    rng: random.Random,
) -> tuple[list[tuple[str, str, float, float, str]], dict[str, object]]:
    """T2: 2-cycle invoice (4 items -> subtotal bridge, subtotal + tax = total)."""
    items = [round(rng.uniform(10.0, 200.0), 2) for _ in range(4)]
    sub = round(sum(items), 2)
    tax = round(sub * rng.uniform(0.05, 0.12), 2)
    tot = round(sub + tax, 2)
    edges = [
        ("v0", "s1", items[0], 0.01, "item_0"),
        ("s1", "s2", items[1], 0.01, "item_1"),
        ("s2", "s3", items[2], 0.01, "item_2"),
        ("s3", "sub", items[3], 0.01, "item_3"),
        ("v0", "sub", sub, 0.01, "subtotal"),
        ("sub", "tot", tax, 0.01, "tax"),
        ("v0", "tot", tot, 0.01, "total"),
    ]
    return edges, {"item_edges": [0, 1, 2, 3], "subtotal_edge": 4, "tax_edge": 5, "total_edge": 6}


def _make_statement_t3(
    rng: random.Random,
) -> tuple[list[tuple[str, str, float, float, str]], dict[str, object]]:
    """T3: 3-cycle financial statement with 3 bridge edges and 1 series opex pair."""
    rev = round(rng.uniform(1000.0, 5000.0), 2)
    cogs = round(rev * rng.uniform(0.30, 0.55), 2)
    gross = round(rev - cogs, 2)
    opex1 = round(gross * rng.uniform(0.15, 0.30), 2)
    opex2 = round(gross * rng.uniform(0.10, 0.25), 2)
    ebit = round(gross - opex1 - opex2, 2)
    tax = round(max(ebit * rng.uniform(0.15, 0.28), 5.0), 2)
    net = round(ebit - tax, 2)
    tot_exp = round(cogs + opex1 + opex2 + tax, 2)
    edges = [
        ("0", "rev", rev, 0.01, "revenue"),
        ("gross", "rev", cogs, 0.01, "cogs"),
        ("0", "gross", gross, 0.01, "gross_profit"),
        ("g1", "gross", opex1, 0.01, "opex_1"),
        ("ebit", "g1", opex2, 0.01, "opex_2"),
        ("0", "ebit", ebit, 0.01, "ebit"),
        ("net", "ebit", tax, 0.01, "tax"),
        ("0", "net", net, 0.01, "net_income"),
        ("net", "rev", tot_exp, 0.01, "total_expenses"),
    ]
    return edges, {"bridges": {2, 5, 7}, "series_pair": {3, 4}}


def _inject_ocr_fault(val: float, rng: random.Random, mode: str) -> float:
    if mode == "decimal_drop":
        return round(val * rng.choice((10.0, 100.0)), 2)
    if mode == "sign_flip":
        return -val
    if mode == "leading_digit":
        return round(val + rng.choice((500.0, 1000.0, 2000.0)), 2)
    delta = rng.choice((-1.0, 1.0)) * rng.uniform(10.0, 40.0)
    return round(val + delta, 2)


# ---------------------------------------------------------------------------
# Gate (i): Pure-Stdlib Bare Import < 5 ms & Zero Heavy Imports
# ---------------------------------------------------------------------------


def test_bare_import_latency_and_zero_heavy_deps(tmp_path: Path) -> None:
    """Cold `-B` (no-pyc) bare import stays < 5 ms with zero heavy deps, even after lazy detail load."""
    mod_path = Path(hcv.__file__).resolve()
    mod_dir = mod_path.parent
    pkg_src = str(mod_dir.parent)

    # Copy both stdlib modules into an empty tmp_path (guaranteed zero __pycache__ / .pyc!)
    for fname in ("hodge_cycle_verifier.py", "_hodge_cycle_detail.py"):
        (tmp_path / fname).write_text((mod_dir / fname).read_text(encoding="utf-8"), encoding="utf-8")

    cold_code = (
        "import sys, time\n"
        "class _BlockHeavy:\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        for p in ('numpy', 'mlx', 'scipy', 'torch', 'dataclasses'):\n"
        "            if fullname == p or fullname.startswith(p + '.'):\n"
        "                raise ImportError(f'{fullname} blocked by pure-stdlib test')\n"
        "sys.meta_path.insert(0, _BlockHeavy())\n"
        f"sys.path.insert(0, {str(tmp_path)!r})\n"
        "t0 = time.perf_counter()\n"
        "import hodge_cycle_verifier as m\n"
        "dt_ms = (time.perf_counter() - t0) * 1e3\n"
        "assert not ({'mlx', 'numpy', 'scipy', 'torch', 'dataclasses'} & set(sys.modules))\n"
        "r = m.verify_additive_cycle_consistency([(0, 1, 10.0), (1, 2, 5.0), (0, 2, 15.0)])\n"
        "assert r.is_consistent is True\n"
        "# Also trigger lazy _hodge_cycle_detail load and confirm STILL zero heavy deps!\n"
        "r_bad = m.verify_additive_cycle_consistency([(0, 1, 10.0), (1, 2, 5.0), (0, 2, 25.0)])\n"
        "assert not r_bad.is_consistent\n"
        "m.refine_suspects_with_inequalities(r_bad, [(0, 1, 10.0), (1, 2, 5.0), (0, 2, 25.0)], default_bounds=(0.0, None))\n"
        "assert not ({'mlx', 'numpy', 'scipy', 'torch', 'dataclasses'} & set(sys.modules))\n"
        "print(f'{dt_ms:.4f}')\n"
    )
    env_no_pyc = {"PYTHONDONTWRITEBYTECODE": "1"}
    samples_ms: list[float] = []
    for _ in range(7):
        proc = subprocess.run(
            [sys.executable, "-B", "-c", cold_code],
            capture_output=True,
            text=True,
            check=True,
            env=env_no_pyc,
        )
        samples_ms.append(float(proc.stdout.strip()))
    med_ms = statistics.median(samples_ms)
    print(f"[hodge] cold -B (no-pyc) bare import median={med_ms:.3f} ms (min={min(samples_ms):.3f} ms)")
    assert med_ms < 5.0, f"Cold -B bare import took {med_ms:.3f} ms >= 5.0 ms"

    # Also verify package import `fast_shared.hodge_cycle_verifier` stays free of mlx/numpy/scipy
    pkg_code = (
        "import sys\n"
        "class _BlockHeavy:\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        for p in ('numpy', 'mlx', 'scipy', 'torch'):\n"
        "            if fullname == p or fullname.startswith(p + '.'):\n"
        "                raise ImportError(f'{fullname} blocked')\n"
        "sys.meta_path.insert(0, _BlockHeavy())\n"
        f"sys.path.insert(0, {pkg_src!r})\n"
        "from fast_shared import hodge_cycle_verifier as m\n"
        "assert not ({'mlx', 'numpy', 'scipy', 'torch'} & set(sys.modules))\n"
        "assert m.verify_additive_cycle_consistency([]).is_consistent is True\n"
    )
    subprocess.run([sys.executable, "-B", "-c", pkg_code], capture_output=True, text=True, check=True, env=env_no_pyc)


# ---------------------------------------------------------------------------
# Gate (ii): O(|V| + |E|) Runtime Scaling Benchmark (E in {16, 64, 256, 500})
# ---------------------------------------------------------------------------


def test_linear_runtime_scaling_and_e500_latency() -> None:
    """Verify O(|V| + |E|) scaling and sub-millisecond runtime up to E=500 edges."""
    rng = random.Random(2026121701)
    bench_rows: list[dict[str, float]] = []

    for e_cnt in (16, 64, 256, 500):
        v_cnt = max(8, e_cnt // 3)
        pairs = _make_biconnected_graph(rng, v_cnt, e_cnt, min_deg3=True)
        x = [rng.uniform(10.0, 1000.0) for _ in range(v_cnt)]
        e_clean = [(u, v, x[v] - x[u], 0.01) for u, v in pairs]
        e_round = [(u, v, round(x[v] - x[u], 2), 0.01) for u, v in pairs]
        e_ratio = [(u, v, x[v] / x[u], 1e-4) for u, v in pairs]

        for _ in range(20):
            assert hcv.verify_additive_cycle_consistency(e_clean).is_consistent
            assert hcv.verify_additive_cycle_consistency(e_round).is_consistent
            assert hcv.verify_log_ratio_cycle_consistency(e_ratio).is_consistent

        iters = 400 if e_cnt <= 256 else 250
        trials = 5
        clean_runs: list[float] = []
        round_runs: list[float] = []
        ratio_runs: list[float] = []
        clean_wall: list[float] = []
        for _ in range(trials):
            # Use CPU process_time so --pausable SIGSTOP pauses never inflate measured latency
            w0 = time.perf_counter()
            t0 = time.process_time()
            for _ in range(iters):
                hcv.verify_additive_cycle_consistency(e_clean)
            clean_runs.append((time.process_time() - t0) * 1e6 / iters)
            clean_wall.append((time.perf_counter() - w0) * 1e6 / iters)

            t0 = time.process_time()
            for _ in range(iters):
                hcv.verify_additive_cycle_consistency(e_round)
            round_runs.append((time.process_time() - t0) * 1e6 / iters)

            t0 = time.process_time()
            for _ in range(iters):
                hcv.verify_log_ratio_cycle_consistency(e_ratio)
            ratio_runs.append((time.process_time() - t0) * 1e6 / iters)

        med_clean = statistics.median(clean_runs)
        med_round = statistics.median(round_runs)
        med_ratio = statistics.median(ratio_runs)
        med_wall = statistics.median(clean_wall)
        bench_rows.append(
            {
                "E": float(len(pairs)),
                "V": float(v_cnt),
                "clean_us": med_clean,
                "round_us": med_round,
                "ratio_us": med_ratio,
                "us_per_edge": med_clean / float(len(pairs)),
            }
        )
        print(
            f"[hodge] E={len(pairs):3d} V={v_cnt:3d}: clean_cpu={med_clean:6.2f} us (wall={med_wall:6.2f} us), "
            f"round_cpu={med_round:6.2f} us, log_ratio_cpu={med_ratio:6.2f} us"
        )

    scaling_ratio = bench_rows[3]["us_per_edge"] / max(bench_rows[1]["us_per_edge"], 1e-9)
    print(f"[hodge] E=500/E=64 us-per-edge scaling ratio={scaling_ratio:.3f}")
    assert scaling_ratio < 2.5, f"Super-linear scaling detected: ratio={scaling_ratio:.3f}"
    # Ticket KILL gate is > 500 us; target is < 100 us at E=500 clean (generous 200 us CI cap)
    assert bench_rows[3]["clean_us"] < 200.0, f"E=500 clean took {bench_rows[3]['clean_us']:.2f} us"
    assert bench_rows[3]["round_us"] < 500.0, f"E=500 penny-round took {bench_rows[3]['round_us']:.2f} us"
    assert bench_rows[3]["ratio_us"] < 500.0, f"E=500 log-ratio took {bench_rows[3]['ratio_us']:.2f} us"


# ---------------------------------------------------------------------------
# Gate (iii): 4,000 Dense + 3,000 Sparse Clean/Rounded Graphs -> Strictly 0.0% FPR
# ---------------------------------------------------------------------------


def test_dense_4000_clean_and_rounded_zero_fpr() -> None:
    """Strictly 0.0% FPR across 4,000 dense financial, penny-rounded, timeline, and FX graphs."""
    rng = random.Random(2026121703)
    n_graphs = 1000
    fp_clean = fp_penny = fp_time = fp_fx = 0

    for _ in range(n_graphs):
        v_cnt = rng.randint(8, 20)
        e_cnt = rng.randint(v_cnt + 6, min(v_cnt * (v_cnt - 1) // 2, v_cnt * 3))
        pairs = _make_biconnected_graph(rng, v_cnt, e_cnt, min_deg3=True)

        x_fin = [rng.uniform(-5000.0, 50000.0) for _ in range(v_cnt)]
        e_exact = [(u, v, x_fin[v] - x_fin[u], 0.0) for u, v in pairs]
        if not hcv.verify_additive_cycle_consistency(e_exact).is_consistent:
            fp_clean += 1

        e_penny = [(u, v, round(x_fin[v] - x_fin[u], 2), 0.01) for u, v in pairs]
        if not hcv.verify_additive_cycle_consistency(e_penny).is_consistent:
            fp_penny += 1

        dates = [rng.uniform(0.0, 3650.0) for _ in range(v_cnt)]
        e_time = [(u, v, float(round(dates[v] - dates[u])), 1.0) for u, v in pairs]
        if not hcv.verify_additive_cycle_consistency(e_time).is_consistent:
            fp_time += 1

        rates = [rng.uniform(0.5, 160.0) for _ in range(v_cnt)]
        e_fx = [
            (u, v, (rates[v] / rates[u]) * (1.0 + rng.uniform(-5e-4, 5e-4)), 5e-4)
            for u, v in pairs
        ]
        if not hcv.verify_log_ratio_cycle_consistency(e_fx, tol_mode="relative").is_consistent:
            fp_fx += 1

    print(
        f"[hodge] dense 4000 FPR: clean={fp_clean}/1000 penny={fp_penny}/1000 "
        f"timeline={fp_time}/1000 fx={fp_fx}/1000"
    )
    assert (fp_clean, fp_penny, fp_time, fp_fx) == (0, 0, 0, 0)


def test_sparse_3000_clean_and_rounded_zero_fpr_and_cycle_gate() -> None:
    """Strictly 0.0% FPR across 3,000 sparse 1..3 cycle invoices/statements + cycle-gate no-op."""
    rng = random.Random(2026121801)
    n_graphs = 1000
    fp_t1 = fp_t2 = fp_t3 = 0
    ineq_clean_triggers = 0

    t1_ineqs = [(i, 5) for i in range(5)]
    t2_ineqs = [*[(i, 4) for i in range(4)], (4, 6), (5, 4, 0.35), (6, 4, 2.5)]

    for _ in range(n_graphs):
        e1, _ = _make_invoice_t1(rng)
        r1 = hcv.verify_additive_cycle_consistency(e1)
        if not r1.is_consistent:
            fp_t1 += 1
        assert r1.ambiguity_classes == () and r1.is_uniquely_localized is False
        # Even with impossible/tight bounds (max_value=-1.0), cycle gate MUST stay silent on clean docs!
        ref1 = hcv.refine_suspects_with_inequalities(
            r1, e1, default_bounds=(0.0, None), inequalities=t1_ineqs
        )
        if ref1.applied or ref1.refined_edge_indices:
            ineq_clean_triggers += 1

        e2, _ = _make_invoice_t2(rng)
        r2 = hcv.verify_additive_cycle_consistency(e2)
        if not r2.is_consistent:
            fp_t2 += 1
        ref2 = hcv.refine_suspects_with_inequalities(
            r2, e2, default_bounds=(0.0, None), inequalities=t2_ineqs
        )
        if ref2.applied or ref2.refined_edge_indices:
            ineq_clean_triggers += 1

        e3, _ = _make_statement_t3(rng)
        r3 = hcv.verify_additive_cycle_consistency(e3)
        if not r3.is_consistent:
            fp_t3 += 1

    print(
        f"[hodge] sparse 3000 FPR: T1={fp_t1}/1000 T2={fp_t2}/1000 T3={fp_t3}/1000 "
        f"clean_ineq_triggers={ineq_clean_triggers}"
    )
    assert (fp_t1, fp_t2, fp_t3, ineq_clean_triggers) == (0, 0, 0, 0)


# ---------------------------------------------------------------------------
# Gate (iv): Dense 1-Fault & 2-Fault Recall / Localization + OCR Subtotal Demo
# ---------------------------------------------------------------------------


def test_dense_1fault_and_2fault_recall_and_localization() -> None:
    """Verify >=99% recall and >=95% 1-fault top-1 localization on biconnected financial & FX graphs."""
    rng = random.Random(2026121704)
    n_graphs = 1000

    fin_1_rec = fin_1_top1 = fin_1_uniq = 0
    fin_2_rec = fin_2_top1 = fin_2_top2_exact = 0
    for _ in range(n_graphs):
        pairs = _make_biconnected_graph(rng, 12, 28, min_deg3=True)
        x = [rng.uniform(10.0, 1000.0) for _ in range(12)]
        base = [(u, v, round(x[v] - x[u], 2), 0.01, f"field_{i}") for i, (u, v) in enumerate(pairs)]

        f1 = rng.randrange(len(base))
        e1 = list(base)
        u, v, y, t, lbl = e1[f1]
        e1[f1] = (u, v, y + rng.choice((-1.0, 1.0)) * rng.uniform(0.50, 50.0), t, lbl)
        res1 = hcv.verify_additive_cycle_consistency(e1)
        if not res1.is_consistent:
            fin_1_rec += 1
            if res1.suspects and res1.suspects[0].edge_index == f1:
                fin_1_top1 += 1
            if res1.is_uniquely_localized and res1.ambiguity_classes[0].edge_indices == (f1,):
                fin_1_uniq += 1

        f1, f2 = rng.sample(range(len(base)), 2)
        e2 = list(base)
        for fi in (f1, f2):
            u, v, y, t, lbl = e2[fi]
            e2[fi] = (u, v, y + rng.choice((-1.0, 1.0)) * rng.uniform(0.50, 50.0), t, lbl)
        res2 = hcv.verify_additive_cycle_consistency(e2)
        if not res2.is_consistent:
            fin_2_rec += 1
            top_ids = [s.edge_index for s in res2.suspects[:2]]
            if top_ids and top_ids[0] in (f1, f2):
                fin_2_top1 += 1
            if len(top_ids) >= 2 and set(top_ids) == {f1, f2}:
                fin_2_top2_exact += 1

    fx_1_rec = fx_1_top1 = fx_1_uniq = 0
    fx_2_rec = fx_2_top1 = fx_2_top2_exact = 0
    for _ in range(n_graphs):
        pairs = _make_biconnected_graph(rng, 10, 24, min_deg3=True)
        rates = [rng.uniform(0.5, 160.0) for _ in range(10)]
        base_fx = [
            (u, v, (rates[v] / rates[u]) * (1.0 + rng.uniform(-5e-4, 5e-4)), 5e-4, f"fx_{i}")
            for i, (u, v) in enumerate(pairs)
        ]

        f1 = rng.randrange(len(base_fx))
        e1 = list(base_fx)
        u, v, r, t, lbl = e1[f1]
        mult = rng.choice((rng.uniform(1.05, 1.50), rng.uniform(0.65, 0.95)))
        e1[f1] = (u, v, r * mult, t, lbl)
        res1 = hcv.verify_log_ratio_cycle_consistency(e1, tol_mode="relative")
        if not res1.is_consistent:
            fx_1_rec += 1
            if res1.suspects and res1.suspects[0].edge_index == f1:
                fx_1_top1 += 1
            if res1.is_uniquely_localized and res1.ambiguity_classes[0].edge_indices == (f1,):
                fx_1_uniq += 1

        f1, f2 = rng.sample(range(len(base_fx)), 2)
        e2 = list(base_fx)
        for fi in (f1, f2):
            u, v, r, t, lbl = e2[fi]
            mult = rng.choice((rng.uniform(1.05, 1.50), rng.uniform(0.65, 0.95)))
            e2[fi] = (u, v, r * mult, t, lbl)
        res2 = hcv.verify_log_ratio_cycle_consistency(e2, tol_mode="relative")
        if not res2.is_consistent:
            fx_2_rec += 1
            top_ids = [s.edge_index for s in res2.suspects[:2]]
            if top_ids and top_ids[0] in (f1, f2):
                fx_2_top1 += 1
            if len(top_ids) >= 2 and set(top_ids) == {f1, f2}:
                fx_2_top2_exact += 1

    print(
        f"[hodge] dense financial: 1f_rec={fin_1_rec/n_graphs:.4f} top1={fin_1_top1/n_graphs:.4f} "
        f"uniq={fin_1_uniq/n_graphs:.4f} | 2f_rec={fin_2_rec/n_graphs:.4f} top1={fin_2_top1/n_graphs:.4f} "
        f"top2_set={fin_2_top2_exact/n_graphs:.4f}"
    )
    print(
        f"[hodge] dense FX ratio : 1f_rec={fx_1_rec/n_graphs:.4f} top1={fx_1_top1/n_graphs:.4f} "
        f"uniq={fx_1_uniq/n_graphs:.4f} | 2f_rec={fx_2_rec/n_graphs:.4f} top1={fx_2_top1/n_graphs:.4f} "
        f"top2_set={fx_2_top2_exact/n_graphs:.4f}"
    )
    assert fin_1_rec / n_graphs >= 0.99
    assert fin_1_top1 / n_graphs >= 0.95
    assert fin_1_uniq / n_graphs >= 0.95
    assert fin_2_rec / n_graphs >= 0.99
    assert fin_2_top1 / n_graphs >= 0.95
    assert fin_2_top2_exact / n_graphs >= 0.90

    assert fx_1_rec / n_graphs >= 0.99
    assert fx_1_top1 / n_graphs >= 0.95
    assert fx_1_uniq / n_graphs >= 0.95
    assert fx_2_rec / n_graphs >= 0.99
    assert fx_2_top1 / n_graphs >= 0.95
    assert fx_2_top2_exact / n_graphs >= 0.90

    # Concrete structured OCR financial table multi-hop subtotal contradiction demo
    table_edges = [
        hcv.CycleEdge("zero", "sub_a", 120.00, 0.01, "line_item_a"),
        hcv.CycleEdge("sub_a", "sub_ab", 80.00, 0.01, "line_item_b"),
        hcv.CycleEdge("zero", "sub_ab", 200.00, 0.01, "subtotal"),
        hcv.CycleEdge("sub_ab", "gross", 18.00 + 10.00, 0.01, "tax_line"),
        hcv.CycleEdge("zero", "gross", 218.00, 0.01, "gross_total"),
        hcv.CycleEdge("gross", "net", -15.00, 0.01, "discount"),
        hcv.CycleEdge("sub_ab", "net", 3.00, 0.01, "net_adjustment"),
        hcv.CycleEdge("zero", "net", 203.00, 0.01, "grand_total"),
    ]
    res_tbl = hcv.verify_additive_cycle_consistency(table_edges)
    assert not res_tbl.is_consistent
    assert res_tbl.is_uniquely_localized is True
    assert res_tbl.suspects[0].label == "tax_line"
    assert abs(res_tbl.suspects[0].estimated_delta - 10.0) < 0.05
    assert res_tbl.ambiguity_classes[0].edge_indices == (3,)
    assert res_tbl.ambiguity_classes[0].labels == ("tax_line",)


# ---------------------------------------------------------------------------
# [U2] Sparse 1..3 Cycle Equivalence Classes + Cycle-Gated Inequality Lift
# ---------------------------------------------------------------------------


def test_u2_sparse_ambiguity_classes_100pct_recall() -> None:
    """Confirm 100.0% pre-peel ambiguity_classes recall across dense T0 & sparse T1/T2/T3 topologies."""
    rng = random.Random(2026121802)
    n_graphs = 1000

    for topo_name in ("T0_dense_8N16E", "T1_invoice_1cyc", "T2_invoice_2cyc_bridge", "T3_stmt_3cyc_bridges"):
        f1_rec = 0
        f1_raw_top1 = 0
        f1_ambig_recall = 0
        f1_uniq_count = 0
        f1_bridge_uniq = 0
        f1_bridge_tot = 0
        f1_nonbridge_uniq = 0
        f1_nonbridge_tot = 0
        class_sizes: list[int] = []

        for _ in range(n_graphs):
            if topo_name == "T0_dense_8N16E":
                edges = _make_dense_t0(rng)
                bridges: set[int] = set()
            elif topo_name == "T1_invoice_1cyc":
                edges, _ = _make_invoice_t1(rng)
                bridges = set()
            elif topo_name == "T2_invoice_2cyc_bridge":
                edges, meta = _make_invoice_t2(rng)
                bridges = {int(meta["subtotal_edge"])}  # type: ignore[arg-type]
            else:
                edges, meta = _make_statement_t3(rng)
                bridges = set(meta["bridges"])  # type: ignore[arg-type]

            e1 = rng.randrange(len(edges))
            bad = list(edges)
            rec = bad[e1]
            bad_val = _inject_ocr_fault(rec[2], rng, "small_typo")
            bad[e1] = (rec[0], rec[1], bad_val, rec[3]) + rec[4:]

            res = hcv.verify_additive_cycle_consistency(bad)
            assert not res.is_consistent
            f1_rec += 1
            if res.suspects and res.suspects[0].edge_index == e1:
                f1_raw_top1 += 1
            assert res.ambiguity_classes
            top_cls = res.ambiguity_classes[0]
            class_sizes.append(top_cls.size)
            if e1 in top_cls.edge_indices:
                f1_ambig_recall += 1
            if res.is_uniquely_localized:
                f1_uniq_count += 1
            if e1 in bridges:
                f1_bridge_tot += 1
                if res.is_uniquely_localized and top_cls.edge_indices == (e1,):
                    f1_bridge_uniq += 1
            else:
                f1_nonbridge_tot += 1
                if res.is_uniquely_localized:
                    f1_nonbridge_uniq += 1

        mean_size = sum(class_sizes) / float(len(class_sizes))
        print(
            f"[hodge][U2] {topo_name}: raw_top1={f1_raw_top1/n_graphs:.3f}, "
            f"ambig_class_recall={f1_ambig_recall/n_graphs:.4f}, mean_size={mean_size:.2f}, "
            f"unique_rate={f1_uniq_count/n_graphs:.3f}"
        )
        assert f1_rec == n_graphs
        assert f1_ambig_recall == n_graphs, f"{topo_name} missed true fault in ambiguity_classes[0]"
        if topo_name == "T0_dense_8N16E":
            assert f1_uniq_count == n_graphs and mean_size == 1.0
        elif topo_name == "T1_invoice_1cyc":
            assert f1_uniq_count == 0 and mean_size == 6.0
            assert f1_raw_top1 / n_graphs < 0.25  # raw greedy peeling collapses to ~1/6
        elif topo_name == "T2_invoice_2cyc_bridge":
            assert f1_bridge_tot > 0 and f1_bridge_uniq == f1_bridge_tot
            assert f1_nonbridge_uniq == 0
            assert 2.7 <= mean_size <= 3.3
        elif topo_name == "T3_stmt_3cyc_bridges":
            assert f1_bridge_tot > 0 and f1_bridge_uniq == f1_bridge_tot
            assert 1.1 <= mean_size <= 1.35


def test_u2_cycle_gated_inequality_disambiguation_lift() -> None:
    """Confirm [U2] cycle-gated 1D inequality tie-breaker lifts unique top-1 with 0.0% clean regression."""
    rng = random.Random(2026121803)
    n_graphs = 1000
    ocr_modes = ["decimal_drop"] * 35 + ["leading_digit"] * 25 + ["sign_flip"] * 15 + ["small_typo"] * 25

    t1_ineqs = [hcv.EdgeInequality(i, 5) for i in range(5)]
    t2_ineqs = [
        *[hcv.EdgeInequality(i, 4) for i in range(4)],
        hcv.EdgeInequality(4, 6),
        hcv.EdgeInequality(5, 4, rhs_scale=0.35),
        hcv.EdgeInequality(6, 4, rhs_scale=2.5),
    ]

    for topo_name, builder, ineqs, min_lift_pp in (
        ("T1_invoice_1cyc", _make_invoice_t1, t1_ineqs, 35.0),
        ("T2_invoice_2cyc_bridge", _make_invoice_t2, t2_ineqs, 35.0),
    ):
        raw_top1 = 0
        hard_recall = 0
        hard_sizes: list[int] = []
        ref_unique_exact = 0
        ref_recall = 0
        ref_sizes: list[int] = []
        clean_fp = 0

        for _ in range(n_graphs):
            edges, _ = builder(rng)
            r_clean = hcv.verify_additive_cycle_consistency(edges)
            ref_clean = hcv.refine_suspects_with_inequalities(
                r_clean, edges, default_bounds=(0.0, None), inequalities=ineqs
            )
            if not r_clean.is_consistent or ref_clean.applied:
                clean_fp += 1

            e1 = rng.randrange(len(edges))
            mode = ocr_modes[rng.randrange(len(ocr_modes))]
            bad = list(edges)
            u, v, val, t_e, lbl = bad[e1]
            bad[e1] = (u, v, _inject_ocr_fault(val, rng, mode), t_e, lbl)

            r_bad = hcv.verify_additive_cycle_consistency(bad)
            assert not r_bad.is_consistent
            if r_bad.suspects and r_bad.suspects[0].edge_index == e1:
                raw_top1 += 1

            # 1. Strict hard counterfactual feasibility (prefer_direct_violators=False) -> 100% recall
            ref_hard = hcv.refine_suspects_with_inequalities(
                r_bad,
                bad,
                default_bounds=(0.0, None),
                inequalities=ineqs,
                prefer_direct_violators=False,
            )
            hard_sizes.append(len(ref_hard.refined_edge_indices))
            if e1 in ref_hard.refined_edge_indices:
                hard_recall += 1

            # 2. Full two-stage disambiguation (prefer_direct_violators=True) -> massive unique top-1 lift
            ref = hcv.refine_suspects_with_inequalities(
                r_bad,
                bad,
                default_bounds=(0.0, None),
                inequalities=ineqs,
                prefer_direct_violators=True,
            )
            ref_sizes.append(len(ref.refined_edge_indices))
            if e1 in ref.refined_edge_indices:
                ref_recall += 1
            if ref.is_uniquely_localized and ref.refined_edge_indices == (e1,):
                ref_unique_exact += 1

        raw_rate = raw_top1 / float(n_graphs)
        uniq_rate = ref_unique_exact / float(n_graphs)
        lift_pp = (uniq_rate - raw_rate) * 100.0
        print(
            f"[hodge][U2] INEQ {topo_name}: clean_fp={clean_fp} | "
            f"raw_top1={raw_rate:.3f} -> ref_unique_top1={uniq_rate:.3f} (+{lift_pp:.1f} pp) | "
            f"hard_recall={hard_recall/n_graphs:.4f} (mean_size={sum(hard_sizes)/n_graphs:.2f}) | "
            f"ref_recall={ref_recall/n_graphs:.4f} (mean_size={sum(ref_sizes)/n_graphs:.2f})"
        )
        assert clean_fp == 0
        assert hard_recall == n_graphs, f"{topo_name} hard counterfactual recall dropped below 100%"
        assert ref_recall / n_graphs >= 0.995
        assert lift_pp >= min_lift_pp, f"{topo_name} unique top-1 lift {lift_pp:.1f} pp < {min_lift_pp} pp"


def test_u2_timeline_monotonic_and_log_ratio_inequalities() -> None:
    """Verify monotonic timestamp NodeInequality, label references, >= sense, and log-ratio bounds."""
    # Timeline: t0 -> t1 (20d) -> t2 (-30d, corrupted sign flip!) -> t3 (50d), total t0 -> t3 (100d)
    # True intervals: [20, 30, 50], total = 100.
    timeline_edges = [
        hcv.CycleEdge("t0", "t1", 20.0, 0.5, "phase_1"),
        hcv.CycleEdge("t1", "t2", -30.0, 0.5, "phase_2"),
        hcv.CycleEdge("t2", "t3", 50.0, 0.5, "phase_3"),
        hcv.CycleEdge("t0", "t3", 100.0, 0.5, "total_span"),
    ]
    res = hcv.verify_additive_cycle_consistency(timeline_edges)
    assert not res.is_consistent
    assert res.is_uniquely_localized is False
    assert res.ambiguity_classes[0].edge_indices == (0, 1, 2, 3)

    # Disambiguate purely via monotonic node timestamp order `t0 <= t1 <= t2 <= t3` (NodeInequality)!
    ref_node = hcv.refine_suspects_with_inequalities(
        res,
        timeline_edges,
        node_inequalities=[
            hcv.NodeInequality("t0", "t1", min_diff=0.0),
            hcv.NodeInequality("t1", "t2", min_diff=0.0),
            hcv.NodeInequality("t2", "t3", min_diff=0.0),
            ("t0", "t3", 0.0, 365.0),
        ],
    )
    assert ref_node.applied is True
    assert ref_node.is_uniquely_localized is True
    assert ref_node.refined_edge_indices == (1,)
    assert ref_node.refined_labels == ("phase_2",)

    # Also test EdgeBound + EdgeInequality with string label references and `>=` sense
    ref_lbl = hcv.refine_suspects_with_inequalities(
        res,
        timeline_edges,
        edge_bounds={"phase_1": (0.0, None), "phase_2": (0.0, None), "phase_3": (0.0, None)},
        inequalities=[hcv.EdgeInequality("total_span", "phase_2", rhs_scale=1.0, sense=">=")],
    )
    assert ref_lbl.is_uniquely_localized is True
    assert ref_lbl.refined_edge_indices == (1,)

    # Log-ratio 1-cycle: USD->EUR (0.90), EUR->GBP (0.85), USD->GBP (7.65 -- decimal drop 10x from 0.765!)
    fx_edges = [
        hcv.CycleEdge("USD", "EUR", 0.90, 5e-4, "usd_eur"),
        hcv.CycleEdge("EUR", "GBP", 0.85, 5e-4, "eur_gbp"),
        hcv.CycleEdge("USD", "GBP", 7.65, 5e-4, "usd_gbp"),
    ]
    res_fx = hcv.verify_log_ratio_cycle_consistency(fx_edges, tol_mode="relative")
    assert not res_fx.is_consistent
    assert res_fx.is_uniquely_localized is False
    # Each FX rate is plausibly in [0.5, 2.0]
    ref_fx = hcv.refine_suspects_with_inequalities(
        res_fx,
        fx_edges,
        default_bounds=(0.5, 2.0),
        node_inequalities=[hcv.NodeInequality("USD", "GBP", min_diff=0.5, max_diff=1.5)],
    )
    assert ref_fx.applied is True
    assert ref_fx.is_uniquely_localized is True
    assert ref_fx.refined_edge_indices == (2,)
    assert ref_fx.refined_labels == ("usd_gbp",)

    # Verify RFC 8259 JSON round-trip of InequalityRefinementResult
    dumped = json.dumps(ref_fx.to_dict(), allow_nan=False)
    parsed = json.loads(dumped)
    assert parsed["is_uniquely_localized"] is True
    assert parsed["refined_edge_indices"] == [2]


# ---------------------------------------------------------------------------
# Gate (v): 40+ Edge-Case & Fail-Closed Fuzzing Checks (29/29 Stage-0 + [U2])
# ---------------------------------------------------------------------------


def test_edge_cases_and_fail_closed_fuzzing() -> None:
    """Exhaustive edge-case and fail-closed validation checks across additive, log-ratio, and [U2]."""
    # 1. Empty graphs
    r_empty = hcv.verify_additive_cycle_consistency([])
    assert r_empty.is_consistent and r_empty.n_nodes == 0 and r_empty.n_edges == 0 and r_empty.n_components == 0
    assert r_empty.ambiguity_classes == () and r_empty.is_uniquely_localized is False
    r_empty_lr = hcv.verify_log_ratio_cycle_consistency([])
    assert r_empty_lr.is_consistent and r_empty_lr.mode == "log_ratio"

    # 2. Disconnected 3 components (clean & localized fault)
    disc_edges = [
        ("a0", "a1", 10.0, 0.01, "c1_0"),
        ("a1", "a2", 20.0, 0.01, "c1_1"),
        ("a0", "a2", 30.0, 0.01, "c1_2"),
        ("b0", "b1", 5.0, 0.01, "c2_0"),
        ("b1", "b2", 5.0, 0.01, "c2_1"),
        ("b2", "b3", 5.0, 0.01, "c2_2"),
        ("b0", "b3", 15.0, 0.01, "c2_3"),
        ("c0", "c1", 1.0, 0.01, "c3_0"),
        ("c1", "c2", 2.0, 0.01, "c3_1"),
        ("c2", "c3", 3.0, 0.01, "c3_2"),
        ("c0", "c2", 3.0, 0.01, "c3_3"),
        ("c1", "c3", 5.0, 0.01, "c3_4"),
        ("c0", "c3", 6.0 + 7.5, 0.01, "c3_bad"),
    ]
    r_disc = hcv.verify_additive_cycle_consistency(disc_edges)
    assert not r_disc.is_consistent and r_disc.n_components == 3
    assert r_disc.is_uniquely_localized is True
    assert r_disc.suspects[0].label == "c3_bad"
    assert abs(r_disc.suspects[0].estimated_delta - 7.5) < 1e-6

    disc_clean = list(disc_edges[:-1]) + [("c0", "c3", 6.0, 0.01, "c3_ok")]
    r_disc_clean = hcv.verify_additive_cycle_consistency(disc_clean)
    assert r_disc_clean.is_consistent and r_disc_clean.n_components == 3

    # 3. Parallel multi-edges: 2-edge ambiguity vs 3-edge unique localization (chord & tree faults)
    two_parallel = [("u", "v", 100.0, 0.01, "p0"), ("u", "v", 112.0, 0.01, "p1")]
    r_p2 = hcv.verify_additive_cycle_consistency(two_parallel)
    assert not r_p2.is_consistent and r_p2.is_uniquely_localized is False
    assert r_p2.ambiguity_classes[0].edge_indices == (0, 1)

    multi = [("u", "v", 100.0, 0.01, "m0"), ("u", "v", 100.0, 0.01, "m1"), ("u", "v", 112.0, 0.01, "m2_bad")]
    r_multi = hcv.verify_additive_cycle_consistency(multi)
    assert not r_multi.is_consistent and r_multi.is_uniquely_localized is True
    assert r_multi.suspects[0].label == "m2_bad"

    multi_tree_bad = [
        ("u", "v", 112.0, 0.01, "m0_bad"),
        ("u", "v", 100.0, 0.01, "m1"),
        ("u", "v", 100.0, 0.01, "m2"),
    ]
    r_multi2 = hcv.verify_additive_cycle_consistency(multi_tree_bad)
    assert not r_multi2.is_consistent and r_multi2.is_uniquely_localized is True
    assert r_multi2.suspects[0].label == "m0_bad"

    # 4. Self-loops (additive & log-ratio, clean/rounded/faulty/isolated)
    assert hcv.verify_additive_cycle_consistency([("s", "s", 0.0, 0.0)]).is_consistent
    assert hcv.verify_additive_cycle_consistency([("s", "s", 0.005, 0.01)]).is_consistent
    r_sl = hcv.verify_additive_cycle_consistency([("s", "s", 2.5, 0.01, "self_bad")])
    assert not r_sl.is_consistent and r_sl.is_uniquely_localized is True
    assert r_sl.suspects[0].label == "self_bad" and r_sl.n_components == 1
    assert hcv.verify_log_ratio_cycle_consistency([("s", "s", 1.0, 0.0)]).is_consistent
    r_sl_lr = hcv.verify_log_ratio_cycle_consistency([("s", "s", 1.25, 0.01, "self_fx_bad")])
    assert not r_sl_lr.is_consistent and r_sl_lr.is_uniquely_localized is True
    assert r_sl_lr.suspects[0].label == "self_fx_bad"

    # 5. Zero-tol, zero-weight, float precision (0.1 + 0.2 - 0.3), and exact cancellation
    assert hcv.verify_additive_cycle_consistency([(0, 1, 0.0, 0.0), (1, 2, 0.0, 0.0), (0, 2, 0.0, 0.0)]).is_consistent
    assert hcv.verify_additive_cycle_consistency([(0, 1, 0.1, 0.0), (1, 2, 0.2, 0.0), (0, 2, 0.3, 0.0)]).is_consistent
    assert not hcv.verify_additive_cycle_consistency(
        [(0, 1, 0.1, 0.0), (1, 2, 0.2, 0.0), (0, 2, 0.3 + 1e-6, 0.0)]
    ).is_consistent
    assert hcv.verify_additive_cycle_consistency(
        [(0, 1, 10, 0.0), (1, 2, 20, 0.0), (0, 2, 30, 0.0)], rtol=0.0
    ).is_consistent
    # Two equal-and-opposite corruptions on the same triangle cancel in curl -> consistent (known gradient nullspace)
    assert hcv.verify_additive_cycle_consistency(
        [(0, 1, 10.0 + 5.0, 0.0), (1, 2, 20.0 - 5.0, 0.0), (0, 2, 30.0, 0.0)]
    ).is_consistent

    # 6. Log-ratio absolute/log/relative modes + abs_tol/rel_tol aliases
    assert hcv.verify_log_ratio_cycle_consistency(
        [(0, 1, 2.0, 0.01), (1, 2, 3.0, 0.01), (0, 2, 6.01, 0.02)], tol_mode="absolute"
    ).is_consistent
    assert hcv.verify_log_ratio_cycle_consistency(
        [(0, 1, 2.0, 0.01), (1, 2, 3.0, 0.01), (0, 2, 6.0, 0.01)], tol_mode="log"
    ).is_consistent
    assert hcv.verify_additive_cycle_consistency(
        [(0, 1, 10.01), (1, 2, 20.01), (0, 2, 30.0)], abs_tol=0.01, rel_tol=1e-12
    ).is_consistent
    assert hcv.verify_log_ratio_cycle_consistency(
        [(0, 1, 2.0005), (1, 2, 3.0005), (0, 2, 6.0)], rel_tol=5e-4
    ).is_consistent
    assert hcv.verify_log_ratio_cycle_consistency(
        [(0, 1, 2.01), (1, 2, 3.01), (0, 2, 6.0)], abs_tol=0.05
    ).is_consistent

    # 7. max_suspects=0 still emits ambiguity_classes & is_uniquely_localized
    r_ms0 = hcv.verify_additive_cycle_consistency(two_parallel, max_suspects=0)
    assert not r_ms0.is_consistent and r_ms0.suspects == ()
    assert r_ms0.ambiguity_classes[0].edge_indices == (0, 1) and r_ms0.is_uniquely_localized is False

    # 8. Multi-component 2-fault ambiguity classes
    two_comp = [
        ("a0", "a1", 10.0, 0.0),
        ("a1", "a2", 20.0, 0.0),
        ("a0", "a2", 40.0, 0.0),
        ("b0", "b1", 5.0, 0.0),
        ("b1", "b2", 5.0, 0.0),
        ("b0", "b2", 25.0, 0.0),
    ]
    r_2c = hcv.verify_additive_cycle_consistency(two_comp)
    assert not r_2c.is_consistent and len(r_2c.ambiguity_classes) == 2
    assert {c.edge_indices for c in r_2c.ambiguity_classes} == {(0, 1, 2), (3, 4, 5)}

    # 9. Large finite floats (1e300) clean & faulty without spurious overflow
    assert hcv.verify_additive_cycle_consistency(
        [(0, 1, 1e300, 0.0), (1, 2, -1e300, 0.0), (0, 2, 0.0, 0.0)]
    ).is_consistent
    assert not hcv.verify_additive_cycle_consistency(
        [(0, 1, 1e300, 0.0), (1, 2, -1e300, 0.0), (0, 2, 1e295, 0.0)]
    ).is_consistent

    # 10. RFC 8259 JSON round-trip (allow_nan=False)
    raw = json.dumps(r_disc.to_dict(), allow_nan=False)
    parsed = json.loads(raw)
    assert parsed["is_consistent"] is False and parsed["n_components"] == 3
    assert parsed["is_uniquely_localized"] is True
    assert parsed["ambiguity_classes"][0]["edge_indices"] == [12]


def test_huge_finite_overflow_fails_closed() -> None:
    """Cycle sums or scale sums overflowing IEEE-754 float64 fail closed rather than silently passing."""
    with pytest.raises(ValueError, match="overflow"):
        hcv.verify_additive_cycle_consistency(
            [(0, 1, 1e308, 0.0), (1, 2, 1e308, 0.0), (0, 2, 0.0, 0.0)]
        )
    with pytest.raises(ValueError, match="overflow"):
        hcv.verify_additive_cycle_consistency(
            [(0, 1, 1e308, 0.0), (0, 2, 1e308, 0.0), (1, 2, 1e300, 0.0)]
        )


@pytest.mark.parametrize(
    "fn",
    [
        # Additive fail-closed (13 Stage-0 cases + alias conflicts)
        lambda: hcv.verify_additive_cycle_consistency([(0, 1, float("nan"), 0.0)]),
        lambda: hcv.verify_additive_cycle_consistency([(0, 1, float("inf"), 0.0)]),
        lambda: hcv.verify_additive_cycle_consistency([(0, 1, float("-inf"), 0.0)]),
        lambda: hcv.verify_additive_cycle_consistency([(0, 1, 1.0, -0.01)]),
        lambda: hcv.verify_additive_cycle_consistency([(0, 1, 1.0, float("nan"))]),
        lambda: hcv.verify_additive_cycle_consistency([(0, 1, 1.0, float("inf"))]),
        lambda: hcv.verify_additive_cycle_consistency([(0, 1, True, 0.0)]),
        lambda: hcv.verify_additive_cycle_consistency([(0, 1, 1.0, True)]),
        lambda: hcv.verify_additive_cycle_consistency([(0, 1, [1.0, 2.0], 0.0)]),
        lambda: hcv.verify_additive_cycle_consistency([(None, 1, 1.0, 0.0)]),
        lambda: hcv.verify_additive_cycle_consistency([(float("nan"), 1, 1.0, 0.0)]),
        lambda: hcv.verify_additive_cycle_consistency([([1], 2, 1.0, 0.0)]),
        lambda: hcv.verify_additive_cycle_consistency([(0, 0, 5.0, 0.0), (1, 2, float("nan"), 0.0)]),
        lambda: hcv.verify_additive_cycle_consistency([], default_tol=0.01, abs_tol=0.01),
        lambda: hcv.verify_additive_cycle_consistency([], rtol=1e-9, rel_tol=1e-9),
        lambda: hcv.verify_additive_cycle_consistency([], max_suspects=-1),
        lambda: hcv.verify_additive_cycle_consistency([], max_suspects=True),
        # Log-ratio fail-closed (8 Stage-0 cases + alias conflicts)
        lambda: hcv.verify_log_ratio_cycle_consistency([(0, 1, 0.0, 0.0)]),
        lambda: hcv.verify_log_ratio_cycle_consistency([(0, 1, -2.0, 0.0)]),
        lambda: hcv.verify_log_ratio_cycle_consistency([(0, 1, float("nan"), 0.0)]),
        lambda: hcv.verify_log_ratio_cycle_consistency([(0, 1, float("inf"), 0.0)]),
        lambda: hcv.verify_log_ratio_cycle_consistency([(0, 1, 1.5, 1.0)], tol_mode="relative"),
        lambda: hcv.verify_log_ratio_cycle_consistency([(0, 1, 0.5, 0.5)], tol_mode="absolute"),
        lambda: hcv.verify_log_ratio_cycle_consistency([(0, 1, 1.5, -0.01)]),
        lambda: hcv.verify_log_ratio_cycle_consistency([(0, 1, [1.0, 2.0], 0.0)]),
        lambda: hcv.verify_log_ratio_cycle_consistency([], default_tol=0.01, rel_tol=0.01),
        lambda: hcv.verify_log_ratio_cycle_consistency([], abs_tol=0.01, tol_mode="relative"),
        lambda: hcv.verify_log_ratio_cycle_consistency([], tol_mode="bogus"),
    ],
)
def test_fail_closed_verifier_validation(fn: object) -> None:
    """All malformed / NaN / Inf / bool / negative-tol / high-d inputs raise ValueError."""
    with pytest.raises(ValueError):
        fn()  # type: ignore[operator]


def test_fail_closed_inequality_refinement_validation() -> None:
    """refine_suspects_with_inequalities validates all arguments and constraint specs fail-closed."""
    bad_edges = [
        ("a", "b", 10.0, 0.0, "e0"),
        ("b", "c", 20.0, 0.0, "dup"),
        ("a", "c", 40.0, 0.0, "dup"),
    ]
    res = hcv.verify_additive_cycle_consistency(bad_edges)
    assert not res.is_consistent

    with pytest.raises(ValueError):
        hcv.refine_suspects_with_inequalities("not_a_result", bad_edges)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        hcv.refine_suspects_with_inequalities(res, bad_edges, class_index=5)
    with pytest.raises(ValueError):
        hcv.refine_suspects_with_inequalities(res, bad_edges[:-1])
    with pytest.raises(ValueError):
        hcv.refine_suspects_with_inequalities(res, bad_edges, default_bounds=(10.0, 5.0))
    with pytest.raises(ValueError):
        hcv.refine_suspects_with_inequalities(res, bad_edges, default_bounds=(float("nan"), None))
    with pytest.raises(ValueError):
        hcv.refine_suspects_with_inequalities(res, bad_edges, edge_bounds={99: (0.0, None)})
    with pytest.raises(ValueError):
        hcv.refine_suspects_with_inequalities(res, bad_edges, edge_bounds={"missing": (0.0, None)})
    with pytest.raises(ValueError):
        hcv.refine_suspects_with_inequalities(res, bad_edges, edge_bounds={"dup": (0.0, None)})
    with pytest.raises(ValueError):
        hcv.refine_suspects_with_inequalities(
            res, bad_edges, inequalities=[hcv.EdgeInequality(0, 1, sense="==")]
        )
    with pytest.raises(ValueError):
        hcv.refine_suspects_with_inequalities(
            res, bad_edges, inequalities=[hcv.EdgeInequality(0, 1, weight=0.0)]
        )
    with pytest.raises(ValueError):
        hcv.refine_suspects_with_inequalities(
            res, bad_edges, node_inequalities=[hcv.NodeInequality("a", "c", min_diff=5.0, max_diff=1.0)]
        )
    with pytest.raises(ValueError):
        hcv.refine_suspects_with_inequalities(res, bad_edges, tol=-0.1)
    with pytest.raises(ValueError):
        hcv.refine_suspects_with_inequalities(res, bad_edges, rtol=float("inf"))


# ---------------------------------------------------------------------------
# Blind-Review P0 & P1 Regression Tests
# ---------------------------------------------------------------------------


def test_p0_2_root_scale_cancellation_and_tree_tol_immunity() -> None:
    """Spanning-tree prefix scale, float64 cancellation, and tree_tol ULP inflation never cause FNs."""
    # 1. Scale contamination via huge stem (0->1 = 1e15) attached to small inconsistent triangle
    r1 = hcv.verify_additive_cycle_consistency([(0, 1, 1e15, 0.0), (1, 2, 10.0, 0.0), (2, 3, 20.0, 0.0), (1, 3, 30.5, 0.0)])
    assert not r1.is_consistent and abs(r1.max_abs_curl - 0.5) < 1e-9

    # 2. Catastrophic cancellation with rtol=0.0 (1e16 + 0.1 == 1e16 in float64)
    r2 = hcv.verify_additive_cycle_consistency(
        [(0, 1, 1e16, 0.0), (1, 2, 0.1, 0.0), (2, 3, 0.2, 0.0), (1, 3, 0.0, 0.0)], rtol=0.0
    )
    assert not r2.is_consistent and abs(r2.max_abs_curl - 0.3) < 1e-9

    # 3. tree_tol ULP inflation (1e16 + 1.01 rounds up to +2.0 twice, inflating naive lca_tol)
    r3 = hcv.verify_additive_cycle_consistency(
        [(0, 1, 0.0, 1e16), (1, 2, 10.0, 1.01), (2, 3, 20.0, 1.01), (1, 3, 33.5, 0.5)]
    )
    assert not r3.is_consistent and abs(r3.max_abs_curl - 3.5) < 1e-9

    # 4. Exact max_abs_curl on clean triangle attached to 1e16 stem (no approx_curl pollution)
    r4 = hcv.verify_additive_cycle_consistency([(0, 1, 1e16, 0.0), (1, 2, 0.1, 0.0), (2, 3, 0.2, 0.0), (1, 3, 0.3, 0.0)])
    assert r4.is_consistent and r4.max_abs_curl < 1e-12

    # 5. NodeInequality path-local scale immune to huge root anchor ("anchor" -> "t0" = 1e13)
    t_edges = [
        ("anchor", "t0", 1e13, 0.0, "anc"),
        ("t0", "t1", 20.0, 0.5, "p1"),
        ("t1", "t2", -30.0, 0.5, "p2"),
        ("t2", "t3", 50.0, 0.5, "p3"),
        ("t0", "t3", 100.0, 0.5, "tot"),
    ]
    rt = hcv.verify_additive_cycle_consistency(t_edges)
    ref = hcv.refine_suspects_with_inequalities(
        rt, t_edges, node_inequalities=[("t0", "t1", 0.0), ("t1", "t2", 0.0), ("t2", "t3", 0.0)]
    )
    assert ref.applied and ref.is_uniquely_localized and ref.refined_edge_indices == (2,)


def test_p0_3_refinement_natural_tolerances_and_default_tol() -> None:
    """refine_suspects_with_inequalities uses natural log_ratio margins and preserves default_tol."""
    # 1. log_ratio relative tolerance: 100.04 vs 99.96 within +-5e-4 relative (0.05 each -> 0.10 combined)
    lr_edges = [("A", "B", 100.04, 5e-4, "ab"), ("B", "C", 99.96, 5e-4, "bc"), ("A", "C", 5000.0, 5e-4, "ac")]
    rlr = hcv.verify_log_ratio_cycle_consistency(lr_edges, tol_mode="relative")
    assert not rlr.is_consistent
    ref_lr = hcv.refine_suspects_with_inequalities(rlr, lr_edges, inequalities=[hcv.EdgeInequality("ab", "bc")])
    assert 2 in ref_lr.feasible_edge_indices and 2 in ref_lr.refined_edge_indices

    # 2. 3-tuples with default_tol=0.01 (both implicit from result.default_tol and explicit tol=0.01)
    e3 = [(0, 1, 100.01), (1, 2, 99.99), (0, 2, 150.00)]
    r3 = hcv.verify_additive_cycle_consistency(e3, default_tol=0.01)
    assert not r3.is_consistent and r3.default_tol == 0.01
    ref3a = hcv.refine_suspects_with_inequalities(r3, e3, inequalities=[(0, 1)])
    assert 2 in ref3a.feasible_edge_indices and 2 in ref3a.refined_edge_indices
    ref3b = hcv.refine_suspects_with_inequalities(r3, e3, inequalities=[(0, 1)], tol=0.01)
    assert 2 in ref3b.feasible_edge_indices and 2 in ref3b.refined_edge_indices

    # 3. log_ratio tol_mode="log" converts to r * expm1(log_tol)
    rlg = hcv.verify_log_ratio_cycle_consistency(lr_edges, tol_mode="log")
    ref_lg = hcv.refine_suspects_with_inequalities(rlg, lr_edges, inequalities=[("ab", "bc")])
    assert 2 in ref_lg.feasible_edge_indices


def test_p0_4_deep_path_bridges_linear_tarjan_lca() -> None:
    """Adversarial hub + two depth-N chains + N bridges stays strictly linear O(|V|+|E|)."""
    us_per_edge: dict[int, float] = {}
    for n_len in (50, 100, 200):
        edges: list[tuple[object, object, float, float]] = []
        for i in range(n_len):
            edges.append((0 if i == 0 else f"a{i}", f"a{i + 1}", 10.0, 0.01))
            edges.append((0 if i == 0 else f"b{i}", f"b{i + 1}", 10.0, 0.01))
        for i in range(n_len):
            edges.append((f"a{n_len}", f"c{i}", 5.0, 0.01))
            edges.append((f"c{i}", f"b{n_len}", -5.0, 0.01))
            edges.append((f"a{n_len}", f"d{i}", 2.0, 0.01))
        g_clean = list(edges) + [(f"a{n_len}", f"b{n_len}", 0.0, 0.01)]
        g_fault = list(edges) + [(0, "f1", 10.0, 0.01), ("f1", "f2", 20.0, 0.01), (0, "f2", 50.0, 0.01)]

        assert hcv.verify_additive_cycle_consistency(g_clean).is_consistent
        rf = hcv.verify_additive_cycle_consistency(g_fault)
        assert not rf.is_consistent and len(rf.violated_cycles) == 1

        iters = 120 if n_len <= 100 else 60
        runs_clean: list[float] = []
        runs_fault: list[float] = []
        for _ in range(3):
            t0 = time.process_time()
            for _ in range(iters):
                hcv.verify_additive_cycle_consistency(g_clean)
            runs_clean.append((time.process_time() - t0) * 1e6 / iters)

            t0 = time.process_time()
            for _ in range(iters):
                hcv.verify_additive_cycle_consistency(g_fault)
            runs_fault.append((time.process_time() - t0) * 1e6 / iters)

        med_c = statistics.median(runs_clean)
        med_f = statistics.median(runs_fault)
        us_per_edge[n_len] = med_f / float(len(g_fault))
        print(f"[hodge][P0-4] N={n_len:3d} E={len(g_fault):4d}: clean={med_c:6.1f} us, 1fault={med_f:6.1f} us")
        if n_len == 100:
            assert med_c < 500.0, f"Deep-path E=501 clean took {med_c:.1f} us >= 500 us"

    # Linear O(|V|+|E|) scaling: us/edge at N=200 must stay near N=50 (quadratic would be ~4x!)
    ratio = us_per_edge[200] / max(us_per_edge[50], 1e-9)
    print(f"[hodge][P0-4] deep-path 1fault N=200/N=50 us-per-edge ratio={ratio:.3f}")
    assert ratio < 2.0, f"Quadratic LCA regression detected: ratio={ratio:.3f}"


def test_p1_1_top_score_ties_and_distinct_clean_cycle_signatures() -> None:
    """Top-score ties set is_uniquely_localized=False, merge for refinement, and distinguish clean cycles."""
    # 1. Exact top-score tie across two disjoint faulty self-loops
    tied_edges = [(0, 0, 10.0, 0.0), (1, 1, 10.0, 0.0)]
    r_tie = hcv.verify_additive_cycle_consistency(tied_edges)
    assert not r_tie.is_consistent and len(r_tie.ambiguity_classes) == 2
    assert r_tie.is_uniquely_localized is False
    ref_tie = hcv.refine_suspects_with_inequalities(
        r_tie, tied_edges, edge_bounds={0: (-5.0, 5.0), 1: (0.0, 20.0)}
    )
    assert ref_tie.applied and ref_tie.original_edge_indices == (0, 1)
    assert ref_tie.is_uniquely_localized and ref_tie.refined_edge_indices == (0,)

    # 2. Edges in same violated cycle + DIFFERENT clean cycles (both cc=1) are NOT collapsed into one class
    # Violated 4-cycle: 0->1->2->3 + 0->3 (corrupted). Clean ear A on (0,1): 0->p->1; Clean ear B on (2,3): 2->q->3.
    ear_edges = [
        ("0", "1", 10.0, 0.0, "e01"),
        ("1", "2", 20.0, 0.0, "e12"),
        ("2", "3", 30.0, 0.0, "e23"),
        ("0", "3", 99.0, 0.0, "e03_bad"),
        ("0", "p", 4.0, 0.0, "ear_a1"),
        ("p", "1", 6.0, 0.0, "ear_a2"),
        ("2", "q", 12.0, 0.0, "ear_b1"),
        ("q", "3", 18.0, 0.0, "ear_b2"),
    ]
    r_ear = hcv.verify_additive_cycle_consistency(ear_edges)
    assert not r_ear.is_consistent
    # e01 (idx 0) and e23 (idx 2) both have cc=1, but on DIFFERENT clean cycles -> distinct AmbiguityClasses!
    cls_sets = [set(c.edge_indices) for c in r_ear.ambiguity_classes]
    assert {0} in cls_sets and {2} in cls_sets


def test_p1_2_huge_python_ints_fail_closed() -> None:
    """Huge Python ints (10**400), including cancelling pairs, raise ValueError rather than OverflowError."""
    for bad in (
        [(0, 1, 10**400, 0.0)],
        [(0, 1, 10**400, 0.0), (1, 2, -(10**400), 0.0), (0, 2, 0.0, 0.0)],
        [(0, 1, 1.0, 10**400)],
    ):
        with pytest.raises(ValueError):
            hcv.verify_additive_cycle_consistency(bad)
    with pytest.raises(ValueError):
        hcv.verify_log_ratio_cycle_consistency([(0, 1, 10**400, 0.0)])
    with pytest.raises(ValueError):
        hcv.verify_additive_cycle_consistency([], default_tol=10**400)
    with pytest.raises(ValueError):
        hcv.verify_additive_cycle_consistency([], rtol=10**400)


def test_p1_3_refinement_log_ratio_overflow_underflow_safety() -> None:
    """Refinement avoids premature exp() overflow/underflow and never lets inf-inf=nan silently pass."""
    # 1. Underflow-safe log_rep: 1e-300 * exp(+736.827) == 1e20 (must not overflow to inf!)
    e_under = [("a", "b", 1e-300, 1e-4, "e0"), ("b", "c", 1e-20, 1e-4, "e1"), ("a", "c", 1.0, 1e-4, "e2")]
    ru = hcv.verify_log_ratio_cycle_consistency(e_under)
    assert not ru.is_consistent
    ref_u = hcv.refine_suspects_with_inequalities(ru, e_under, edge_bounds={"e0": (1e10, 1e30)})
    assert 0 in ref_u.feasible_edge_indices

    # 2. Huge log tolerance (> 709) does not raise OverflowError in expm1
    e_bigtol = [("a", "b", 2.0, 800.0, "e0"), ("b", "c", 3.0, 0.0, "e1"), ("a", "c", 100.0, 0.0, "e2")]
    rbt = hcv.verify_log_ratio_cycle_consistency(e_bigtol, tol_mode="log")
    assert rbt.is_consistent  # cycle tol 800 >> curl
    e_bigtol2 = [("a", "b", 2.0, 0.0, "e0"), ("b", "c", 3.0, 0.0, "e1"), ("a", "c", 1e200, 0.0, "e2")]
    rbt2 = hcv.verify_log_ratio_cycle_consistency(e_bigtol2, tol_mode="log")
    assert not rbt2.is_consistent
    ref_bt = hcv.refine_suspects_with_inequalities(
        rbt2,
        e_bigtol2,
        inequalities=[hcv.EdgeInequality("e0", "e2", rhs_scale=1e308)],  # sc * vr overflows -> finite-guarded
    )
    assert ref_bt.applied


def test_p1_4_exact_interval_stabbing_mode_k_gt_12() -> None:
    """Exact O(k log k) interval-stabbing finds true mode when k > 12 (no median-band failure)."""
    from fast_shared import _hodge_cycle_detail as det

    act = [(10.0 + (i - 7) * 0.001, 0.05, i, 1) for i in range(15)] + [
        (13.0 + (i - 4) * 0.001, 0.05, 15 + i, 1) for i in range(8)
    ]
    rem = [x[0] for x in act]
    sc = [abs(x[0]) for x in act]
    fixed, d_cand, _ = det.find_best_delta_mode(act, rem, 1e-12, sc)
    assert fixed == 15 and abs(d_cand - 10.0) < 0.05


def test_duplicate_edge_bounds_intersection_and_contradiction() -> None:
    """Duplicate EdgeBound entries intersect cleanly and fail closed when contradictory."""
    edges = [("a", "b", 50.0, 0.01, "e0"), ("b", "c", -20.0, 0.01, "e1"), ("a", "c", 80.0, 0.01, "e2")]
    res = hcv.verify_additive_cycle_consistency(edges)
    assert not res.is_consistent
    ref = hcv.refine_suspects_with_inequalities(
        res,
        edges,
        edge_bounds=[
            hcv.EdgeBound("e1", min_value=0.0),
            hcv.EdgeBound("e1", max_value=100.0),
        ],
    )
    assert ref.applied and ref.is_uniquely_localized and ref.refined_edge_indices == (1,)

    with pytest.raises(ValueError, match="Contradictory"):
        hcv.refine_suspects_with_inequalities(
            res,
            edges,
            edge_bounds=[
                hcv.EdgeBound("e0", min_value=10.0, max_value=20.0),
                hcv.EdgeBound("e0", min_value=30.0, max_value=40.0),
            ],
        )
