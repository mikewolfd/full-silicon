"""Pure-CPU regression tests for `Hist11Exact` `_argpartition_topk_fallback` `stable_ties` (`BUG-HIST-1`, `fs-fz57`).

Runs MLX checks in a child Python process so collecting/running `packages/fast-search/tests/`
in a single pytest session never pollutes `sys.modules` with `mlx` for MLX-free `fast-search` tests.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import textwrap

import pytest


def _require_mlx_spec() -> None:
    # Check top-level `"mlx"` (not `"mlx.core"`) so `find_spec` never imports `mlx` into `sys.modules`.
    if importlib.util.find_spec("mlx") is None:
        pytest.skip("mlx is not installed in standalone fast-search environment")


def _run_mlx_cpu_script(body: str) -> None:
    _require_mlx_spec()
    code = (
        "import inspect\n"
        "from pathlib import Path\n"
        "import mlx.core as mx\n"
        "import numpy as np\n"
        "mx.set_default_device(mx.cpu)\n"
        "mx.random.seed(20261214)\n"
        "from fast_search.backends import metal_topk as mt\n"
        "from fast_search.backends.metal_topk import (\n"
        "    _argpartition_topk_fallback,\n"
        "    _float32_to_ord32_mlx,\n"
        "    hist11_fp16bin_topk_f32_metal,\n"
        ")\n"
        + textwrap.dedent(body)
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_argpartition_topk_fallback_accepts_stable_ties_and_matches_metal_contract_cpu() -> None:
    """Verify `_argpartition_topk_fallback` exposes `stable_ties` and matches Metal highest-index tie-break."""
    _run_mlx_cpu_script(
        """
        sig = inspect.signature(_argpartition_topk_fallback)
        assert "stable_ties" in sig.parameters
        assert sig.parameters["stable_ties"].default is False
        assert sig.parameters["stable_ties"].kind == inspect.Parameter.KEYWORD_ONLY

        # Confirm Metal kernel template uses highest-index tie-break when `stable_ties=True`
        src = Path(mt.__file__).read_text()
        assert "stable_ties ? tg_buf.bnd.idx[j] > my_id" in src
        assert "stable_ties ? i0 > i1 : i0 < i1" in src

        # Concrete boundary tie: indices 0..3 all tie at 1.0, index 4 is 2.0 -> top-2 MUST be {3, 4}
        sc = mx.array([[1.0, 1.0, 1.0, 1.0, 2.0]], dtype=mx.float32)
        comp = mx.array([5], dtype=mx.int32)
        got_fb = _argpartition_topk_fallback(sc, comp, 2, stable_ties=True)
        got_api = hist11_fp16bin_topk_f32_metal(sc, comp, k=2, stable_ties=True)
        mx.eval(got_fb, got_api)
        assert sorted(int(v) for v in np.asarray(got_fb[0])) == [3, 4]
        assert sorted(int(v) for v in np.asarray(got_api[0])) == [3, 4]
        """
    )


def test_argpartition_topk_fallback_stable_ties_200_tied_trials_and_specials_cpu() -> None:
    """Verify `_argpartition_topk_fallback(..., stable_ties=True)` matches exact highest-index tie-break across 200 trials."""
    _run_mlx_cpu_script(
        """
        def _exact_highest_index_topk(row_f32: np.ndarray, complete: int, k: int) -> set[int]:
            n = int(row_f32.shape[0])
            eff = max(0, min(int(complete), n))
            if eff <= k:
                return set(range(eff))
            sub = row_f32[:eff].astype(np.float32, copy=True)
            raw = sub.view(np.uint32)
            is_nan = (raw & 0x7FFFFFFF) > 0x7F800000
            raw[raw == 0x80000000] = 0
            ord32 = np.where((raw & 0x80000000) != 0, ~raw, raw | 0x80000000)
            ord32[is_nan] = 0xFFFFFFFF
            order = np.argsort(ord32, kind="stable")
            return {int(i) for i in order[-k:]}

        rng = np.random.default_rng(8201)
        palette = np.array([-np.inf, -1.0, -0.0, 0.0, 1.0, 2.0, np.inf], dtype=np.float32)

        mismatches = 0
        for trial in range(200):
            n_cols = int(rng.integers(8, 64))
            k_sel = int(rng.integers(1, min(14, n_cols)))
            comp_val = n_cols if (trial % 2 == 0) else int(rng.integers(k_sel + 1, n_cols + 1))
            sc_np = rng.choice(palette, size=(1, n_cols)).astype(np.float32)
            if trial % 10 == 0:
                sc_np[0, int(rng.integers(0, comp_val))] = np.float32(np.nan)
            if comp_val < n_cols:
                sc_np[0, comp_val:] = np.float32(1e9)

            comp_mx = mx.array([comp_val], dtype=mx.int32)
            got_fb = _argpartition_topk_fallback(mx.array(sc_np), comp_mx, k_sel, stable_ties=True)
            got_api = hist11_fp16bin_topk_f32_metal(mx.array(sc_np), comp_mx, k=k_sel, stable_ties=True)
            mx.eval(got_fb, got_api)

            ref_top = _exact_highest_index_topk(sc_np[0], comp_val, k_sel)
            fb_top = {int(v) for v in np.asarray(got_fb[0])}
            api_top = {int(v) for v in np.asarray(got_api[0])}
            if fb_top != ref_top or api_top != ref_top:
                mismatches += 1
        assert mismatches == 0

        # Also verify `stable_ties=True` on 3D batches, `complete <= k`, `N < k`, and `-inf` vs masked 0u
        sc_3d = np.full((2, 3, 10), 1.0, dtype=np.float32)
        sc_3d[0, 0, :6] = -np.inf
        sc_3d[0, 1, :] = 0.0
        sc_3d[0, 1, ::2] = -0.0
        sc_3d[1, 2, :2] = 5.0
        comp_3d = np.array([[6, 10, 3], [10, 0, 2]], dtype=np.int32)
        got_3d = _argpartition_topk_fallback(mx.array(sc_3d), mx.array(comp_3d), 4, stable_ties=True)
        mx.eval(got_3d)
        g3 = np.asarray(got_3d, dtype=np.int32)
        assert sorted(g3[0, 0].tolist()) == [2, 3, 4, 5]
        assert sorted(g3[0, 1].tolist()) == [6, 7, 8, 9]
        assert g3[0, 2].tolist() == [0, 1, 2, -1]
        assert g3[1, 1].tolist() == [-1, -1, -1, -1]
        assert g3[1, 2].tolist() == [0, 1, -1, -1]

        # N < k with stable_ties=True
        short = _argpartition_topk_fallback(
            mx.ones((2, 3), dtype=mx.float32), mx.array([5, 2], dtype=mx.int32), 6, stable_ties=True
        )
        mx.eval(short)
        assert np.asarray(short[0]).tolist() == [0, 1, 2, -1, -1, -1]
        assert np.asarray(short[1]).tolist() == [0, 1, -1, -1, -1, -1]

        # Verify `stable_ties=False` still returns bit-exact top-k sets on tie-heavy inputs
        sc_tie = rng.choice(np.array([-1.0, 0.0, 1.0, 2.0], dtype=np.float32), size=(8, 32))
        got_unstab = _argpartition_topk_fallback(
            mx.array(sc_tie), mx.full((8,), 32, dtype=mx.int32), 6, stable_ties=False
        )
        mx.eval(got_unstab)
        g_u = np.asarray(got_unstab, dtype=np.int32)
        ord_all = np.asarray(_float32_to_ord32_mlx(mx.array(sc_tie)))
        for r in range(8):
            kth = int(np.partition(ord_all[r], -6)[-6])
            strict = set(np.flatnonzero(ord_all[r] > kth).tolist())
            picked = set(g_u[r].tolist())
            assert len(picked) == 6
            assert strict.issubset(picked)
            assert int(np.min(ord_all[r][g_u[r]])) >= kth
        """
    )
