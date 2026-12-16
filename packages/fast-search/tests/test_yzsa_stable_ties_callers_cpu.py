"""Stable tie resolution in retrieval.

Runs MLX checks in a child Python process so collecting/running `packages/fast-search/tests/`
in a single pytest session never pollutes `sys.modules` with `mlx` for MLX-free `fast-search` tests.
"""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]


def _require_mlx_spec() -> None:
    if importlib.util.find_spec("mlx") is None:
        pytest.skip("mlx is not installed in standalone fast-search environment")


def _run_mlx_cpu_script(body: str) -> None:
    _require_mlx_spec()
    code = (
        "import mlx.core as mx\n"
        "import numpy as np\n"
        "mx.set_default_device(mx.cpu)\n"
        "mx.random.seed(20261215)\n"
        + textwrap.dedent(body)
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def _extract_hist11_calls(rel_path: str) -> list[tuple[int, bool]]:
    """Return `(lineno, has_stable_ties_true)` for every call to `hist11_fp16bin_topk_f32_metal`."""
    tree = ast.parse((REPO_ROOT / rel_path).read_text(encoding="utf-8"))
    found: list[tuple[int, bool]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else None)
            if name == "hist11_fp16bin_topk_f32_metal":
                st_true = any(
                    kw.arg == "stable_ties"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value is True
                    for kw in node.keywords
                )
                found.append((node.lineno, st_true))
    return sorted(found)


def test_search_callers_pass_stable_ties_true_cpu() -> None:
    expected_counts = {
        "packages/fast-search/src/fast_search/vpack.py": 1,
        "packages/fast-search/src/fast_search/codecs/pq4d.py": 1,
    }
    for rel_path, exp_n in expected_counts.items():
        calls = _extract_hist11_calls(rel_path)
        assert len(calls) == exp_n, f"{rel_path}: expected {exp_n} hist11 calls, found {calls}"
        for lineno, is_stable in calls:
            assert is_stable, f"{rel_path}:{lineno} missing explicit stable_ties=True"


def test_yzsa_200way_tie_plateau_edge_cases_12_repeated_cpu() -> None:
    """Verify 0/12 cross-run diffs and exact highest-index parity on 200-way ties, N<k, complete<k, -inf/NaN."""
    _run_mlx_cpu_script(
        """
        from fast_search.backends.metal_topk import (
            _argpartition_topk_fallback,
            hist11_fp16bin_topk_f32_metal,
        )

        def _exact_ref(row: np.ndarray, complete: int, k: int) -> tuple[set[int], int]:
            n = int(row.shape[0])
            eff = max(0, min(int(complete), n))
            if eff <= k:
                return set(range(eff)), k - eff
            sub = row[:eff].astype(np.float32, copy=True)
            raw = sub.view(np.uint32)
            is_nan = (raw & 0x7FFFFFFF) > 0x7F800000
            raw[raw == 0x80000000] = 0
            ord32 = np.where((raw & 0x80000000) != 0, ~raw, raw | 0x80000000)
            ord32[is_nan] = 0xFFFFFFFF
            order = np.argsort(ord32, kind="stable")
            return {int(i) for i in order[-k:]}, 0

        rng = np.random.default_rng(20261215)
        n_cols, k = 1536, 64
        sc = rng.normal(-5.0, 1.0, size=(8, n_cols)).astype(np.float32)
        comp = np.full((8,), n_cols, dtype=np.int32)

        # Row 0..1: 200-way tie plateau at cutoff k (32 strict + 200 tied at 1.5 -> must pick 32 strict + indices 268..299)
        for r in (0, 1):
            sc[r, :] = -10.0
            sc[r, :32] = np.linspace(5.0, 10.0, 32, dtype=np.float32)
            sc[r, 100:300] = 1.5
        # Row 2: >1024-way overflow tie plateau (1100 tied at 2.0)
        sc[2, :] = -10.0
        sc[2, :16] = 9.0
        sc[2, 200:1300] = 2.0
        # Row 3: complete < k
        comp[3] = 19
        sc[3, 19:] = 1e6
        # Row 4: complete == 0
        comp[4] = 0
        # Row 5: all -inf valid with k < complete < N
        comp[5] = 200
        sc[5, :200] = -np.inf
        sc[5, 200:] = np.inf
        # Row 6: NaN, +inf, -0.0, +0.0, -inf mix
        sc[6, :] = -np.inf
        sc[6, [3, 17, 99]] = np.nan
        sc[6, [10, 20]] = np.inf
        sc[6, 50:300:2] = -0.0
        sc[6, 51:300:2] = 0.0

        sc_mx = mx.array(sc, dtype=mx.float32)
        comp_mx = mx.array(comp, dtype=mx.int32)
        runs = []
        for _ in range(12):
            out = hist11_fp16bin_topk_f32_metal(sc_mx, comp_mx, k=k, stable_ties=True)
            mx.eval(out)
            runs.append(np.sort(np.asarray(out, dtype=np.int32), axis=-1))

        assert all(np.array_equal(runs[0], r) for r in runs[1:])
        fb = _argpartition_topk_fallback(sc_mx, comp_mx, k, stable_ties=True)
        mx.eval(fb)
        assert np.array_equal(runs[0], np.sort(np.asarray(fb, dtype=np.int32), axis=-1))

        for r in range(8):
            ref_set, ref_neg = _exact_ref(sc[r], int(comp[r]), k)
            got_row = runs[0][r]
            assert {int(v) for v in got_row if v >= 0} == ref_set
            assert int(np.sum(got_row < 0)) == ref_neg

        # N < k case
        short = hist11_fp16bin_topk_f32_metal(
            mx.full((2, 12), 1.0, dtype=mx.float32),
            mx.array([20, 5], dtype=mx.int32),
            k=32,
            stable_ties=True,
        )
        mx.eval(short)
        s_np = np.asarray(short, dtype=np.int32)
        assert s_np[0].tolist() == list(range(12)) + [-1] * 20
        assert s_np[1].tolist() == list(range(5)) + [-1] * 27
        """
    )
