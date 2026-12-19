"""Top-K selection contract against a CPU oracle (`fs-2bq2`, cluster `fs-tsf3`).

Covers empty requests, threshold ties, unsigned ascending ordering, `complete` masks, routing
boundaries, and the Multi-TG Metal path at every admitted shape. The oracle keeps the `k`
largest `(ord32(score), index)` keys, which is the `stable_ties=True` set: equal scores at the
cutoff keep their highest indices. MLX runs in a child process so this package's pytest
session never imports `mlx`; `_gpu` tests skip without Metal or under `FAST_SILICON_CPU_ONLY=1`.
The child reports an oracle mismatch, another failed check, and a crash with distinct exit codes,
so negative controls can require the oracle assertion rather than any failure.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import textwrap

import pytest

_SKIP_EXIT = 77
_ORACLE_MISMATCH_EXIT = 3
_CHECK_FAILED_EXIT = 5


class OracleMismatch(AssertionError):
    """The child found a selection, mask, or order that differs from the CPU oracle."""


class ChildCheckFailed(AssertionError):
    """The child failed a non-oracle assertion (routing, shape, determinism)."""


class ChildCrashed(RuntimeError):
    """The child raised something other than an assertion (compile error, runtime error)."""


_PRELUDE = """
import sys
import traceback
import mlx.core as mx
import numpy as np
from fast_search.backends import metal_topk as mt

DEVICE = {device!r}
if DEVICE == "gpu":
    if not mx.metal.is_available():
        sys.exit({skip})
    mx.set_default_device(mx.gpu)
else:
    mx.set_default_device(mx.cpu)


def ord32(a):
    raw = np.asarray(a, dtype=np.float32).view(np.uint32).copy()
    nan = (raw & 0x7FFFFFFF) > 0x7F800000
    raw[raw == 0x80000000] = 0
    out = np.where((raw & 0x80000000) != 0, ~raw, raw | 0x80000000).astype(np.uint32)
    out[nan] = 0xFFFFFFFF
    return out


def oracle(row, complete, k):
    # Sorted eligible top-k indices (stable ties), then -1 padding.
    eff = max(0, min(int(complete), int(row.shape[0])))
    if eff <= k:
        return list(range(eff)) + [-1] * (k - eff)
    key = (ord32(row[:eff]).astype(np.uint64) << np.uint64(32)) | np.arange(eff, dtype=np.uint64)
    return sorted(int(i) for i in np.argpartition(key, eff - k)[eff - k:])


def topk(x, c, k, *, sort=False, **kw):
    fn = mt.hist11_fp16bin_topk_f32_metal_sorted_ids if sort else mt.hist11_fp16bin_topk_f32_metal
    return fn(x, c, k=k, **kw)


class OracleMismatch(AssertionError):
    pass


def assert_rows(scores, complete, k, got, *, ordered, label=""):
    scores = np.asarray(scores, dtype=np.float32).reshape(-1, scores.shape[-1])
    complete = np.asarray(complete).reshape(-1)
    got = np.asarray(got).reshape(scores.shape[0], k)
    for r in range(scores.shape[0]):
        exp = oracle(scores[r], complete[r], k)
        row = [int(x) for x in got[r]]
        lim = max(0, min(int(complete[r]), scores.shape[1]))
        # Mask: every returned index is eligible and -1 appears exactly k - min(k, lim) times.
        if not all(-1 <= x < lim for x in row):
            reason = "index outside complete"
        elif row.count(-1) != max(0, k - lim):
            reason = "padding count"
        elif ordered and row != exp:
            reason = "order or set"
        elif not ordered and sorted(row, key=lambda x: (x < 0, x)) != exp:
            reason = "set"
        else:
            continue
        raise OracleMismatch(label, r, reason, row[:8], exp[:8])
"""

_EPILOGUE = """
try:
    _body()
except OracleMismatch as exc:
    print("ORACLE_MISMATCH " + repr(exc.args)[:2000])
    sys.exit({mismatch})
except AssertionError:
    traceback.print_exc()
    sys.exit({check})
"""


def _run(body: str, *, device: str) -> None:
    if importlib.util.find_spec("mlx") is None:
        pytest.skip("mlx is not installed in standalone fast-search environment")
    if device == "gpu" and os.environ.get("FAST_SILICON_CPU_ONLY", "").strip().lower() in ("1", "true", "yes", "on"):
        pytest.skip("Metal GPU test disabled by FAST_SILICON_CPU_ONLY=1")
    code = (
        _PRELUDE.format(device=device, skip=_SKIP_EXIT)
        + "\ndef _body():\n"
        + textwrap.indent(textwrap.dedent(body), "    ")
        + _EPILOGUE.format(mismatch=_ORACLE_MISMATCH_EXIT, check=_CHECK_FAILED_EXIT)
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    if proc.returncode == 0:
        return
    if proc.returncode == _SKIP_EXIT:
        pytest.skip("Apple Metal GPU unavailable")
    detail = f"exit {proc.returncode}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    if proc.returncode == _ORACLE_MISMATCH_EXIT:
        raise OracleMismatch(detail)
    if proc.returncode == _CHECK_FAILED_EXIT:
        raise ChildCheckFailed(detail)
    raise ChildCrashed(detail)


def test_empty_requests_cpu() -> None:
    _run(
        """
        sc = mx.array(np.arange(12, dtype=np.float32).reshape(2, 6))
        for bad_k in (0, -1):
            for call in (
                lambda: topk(sc, None, bad_k),
                lambda: topk(sc, None, bad_k, sort=True),
                lambda: mt._argpartition_topk_fallback(sc, mx.array([6, 6]), bad_k),
                lambda: mt._argpartition_topk_fallback(sc, mx.array([6, 6]), bad_k, stable_ties=True),
            ):
                try:
                    call()
                except ValueError as exc:
                    assert "positive" in str(exc)
                else:
                    raise AssertionError(f"k={bad_k} must be rejected (`[..., -0:]` returned all columns)")

        for bad_k in (0, -2):
            try:
                mt._multitg_topk_metal(sc, mx.array([6, 6], dtype=mx.int32), bad_k, parts=2, sort_in_sram=False)
            except ValueError as exc:
                assert "positive" in str(exc)
            else:
                raise AssertionError("direct Multi-TG dispatch accepted k <= 0")
        no_rows = mt._multitg_topk_metal(mx.zeros((0, 16)), mx.zeros((0,), dtype=mx.int32), 4, parts=2, sort_in_sram=True)
        assert no_rows.shape == (0, 4)

        for sort in (False, True):
            empty_rows = topk(mx.zeros((0, 16)), None, 4, sort=sort)
            assert empty_rows.shape == (0, 4)
            no_cols = topk(mx.zeros((3, 0)), None, 4, sort=sort)
            assert np.array(no_cols).tolist() == [[-1] * 4] * 3
            comp = mx.array([0, -5, 2], dtype=mx.int32)
            masked = topk(mx.ones((3, 8)), comp, 4, sort=sort)
            assert_rows(np.ones((3, 8)), np.array([0, -5, 2]), 4, np.array(masked), ordered=sort)

        # Wide/unsigned integer `complete` must clamp without mod-2^32 wraparound; non-integer must fail closed.
        sc_w = np.arange(32, dtype=np.float32).reshape(4, 8)
        sc_w_mx = mx.array(sc_w)
        comp_i64 = mx.array([-(10**12), 10**12, 1 << 31, 3], dtype=mx.int64)
        exp_i64 = np.array([0, 8, 8, 3], dtype=np.int64)
        for sort in (False, True):
            got_i64 = topk(sc_w_mx, comp_i64, 4, sort=sort, stable_ties=True)
            assert_rows(sc_w, exp_i64, 4, np.array(got_i64), ordered=sort, label=f"i64_sort{int(sort)}")
        fb_i64 = mt._argpartition_topk_fallback(sc_w_mx, comp_i64, 4, stable_ties=True)
        assert_rows(sc_w, exp_i64, 4, np.array(fb_i64), ordered=False, label="fb_i64")

        comp_u32 = mx.array([0, 1 << 31, 0xFFFFFFFF, 5], dtype=mx.uint32)
        exp_u32 = np.array([0, 8, 8, 5], dtype=np.int64)
        assert_rows(sc_w, exp_u32, 4, np.array(topk(sc_w_mx, comp_u32, 4, sort=True, stable_ties=True)), ordered=True, label="u32")
        comp_u64 = mx.array(np.array([0, 1 << 31, (1 << 64) - 1, 2], dtype=np.uint64))
        exp_u64 = np.array([0, 8, 8, 2], dtype=np.int64)
        assert_rows(sc_w, exp_u64, 4, np.array(topk(sc_w_mx, comp_u64, 4, sort=True, stable_ties=True)), ordered=True, label="u64")
        comp_i32_min = mx.array([-(1 << 31), 0, 5, (1 << 31) - 1], dtype=mx.int32)
        exp_i32_min = np.array([0, 0, 5, 8], dtype=np.int64)
        assert_rows(sc_w, exp_i32_min, 4, np.array(topk(sc_w_mx, comp_i32_min, 4, sort=True, stable_ties=True)), ordered=True, label="i32_min")

        for bad_comp in (mx.array([True, False, True, False]), mx.array([4.0, 4.0, 4.0, 4.0], dtype=mx.float32)):
            for call in (
                lambda c=bad_comp: topk(sc_w_mx, c, 4),
                lambda c=bad_comp: topk(sc_w_mx, c, 4, sort=True),
                lambda c=bad_comp: mt._argpartition_topk_fallback(sc_w_mx, c, 4, stable_ties=True),
                lambda c=bad_comp: mt._multitg_topk_metal(sc_w_mx, c, 4, parts=2, sort_in_sram=False),
            ):
                try:
                    call()
                except TypeError as exc:
                    assert "integer" in str(exc)
                else:
                    raise AssertionError(f"non-integer complete dtype {bad_comp.dtype} must raise TypeError")
        """,
        device="cpu",
    )


def test_threshold_ties_and_ordering_match_cpu_oracle_cpu() -> None:
    _run(
        """
        rng = np.random.default_rng(20261216)
        palette = np.array([-np.inf, -1.0, -0.0, 0.0, 0.5, 1.0, np.inf, np.nan], dtype=np.float32)
        for trial in range(120):
            r, n = int(rng.integers(1, 5)), int(rng.integers(2, 80))
            k = int(rng.integers(1, n + 3))
            sc = rng.choice(palette, size=(r, n)).astype(np.float32)
            if trial % 3 == 0:
                sc += rng.standard_normal((r, n)).astype(np.float32) * np.float32(1e-3)
            comp = rng.integers(-2, n + 3, size=(r,)).astype(np.int32)
            for sort in (False, True):
                got = topk(mx.array(sc), mx.array(comp), k, sort=sort, stable_ties=True)
                assert_rows(sc, comp, k, np.array(got), ordered=sort, label=f"trial{trial}")

        # Negative control: a lowest-index tie-break differs from the oracle on this row,
        # so the comparison above can detect a wrong cutoff choice.
        row = np.array([1.0, 1.0, 1.0, 1.0, 2.0], dtype=np.float32)
        assert oracle(row, 5, 2) == [3, 4]
        try:
            assert_rows(row[None, :], np.array([5]), 2, np.array([[0, 4]]), ordered=False)
        except OracleMismatch:
            pass
        else:
            raise AssertionError("oracle check accepted a lowest-index tie-break")
        try:
            assert_rows(row[None, :], np.array([5]), 2, np.array([[4, 3]]), ordered=True)
        except OracleMismatch:
            pass
        else:
            raise AssertionError("oracle check accepted a descending row for sorted output")
        """,
        device="cpu",
    )


def test_low_row_routing_and_partition_policy_cpu() -> None:
    _run(
        """
        assert mt.should_use_low_row_topk_metal(1, 1 << 20, 512) is False  # CPU device
        mt._is_gpu_metal = lambda: True
        use = mt.should_use_low_row_topk_metal
        assert use(1, mt.LOW_ROW_TOPK_MIN_COLS, 512) and use(15, 262144, 512)
        assert use(1, 16384, 1) and use(8, 16384, mt.LOW_ROW_TOPK_MAX_K)
        assert not use(16, 16384, 512)  # R >= 16 keeps the existing 1-TG gate
        assert not use(1, mt.LOW_ROW_TOPK_MIN_COLS - 1, 512)
        assert not use(1, 16384, mt.LOW_ROW_TOPK_MAX_K + 1)
        assert not use(1, 16384, 0) and not use(0, 16384, 512)
        # The existing 1-TG contract is unchanged: low-row calls are not routed there.
        assert mt.should_use_hist11_topk_metal(1, 32768, 512) is False
        assert mt.should_use_hist11_topk_metal(16, 8192, 512) is True

        kern = mt._low_row_kernel
        assert kern(1, mt.MULTITG_TOPK_MIN_COLS, 20) == "mtg"
        assert kern(1, mt.MULTITG_TOPK_MIN_COLS - 1, 20) == "1tg"
        assert kern(15, 65536, 20) == "mtg" and kern(15, 65536, 10) == "1tg"
        assert kern(9, 262144, 10) == "mtg" and kern(10, 262144, 10) == "1tg"
        assert kern(15, 65536, None) == "mtg"  # unknown core count assumes 16

        for cores in (None, 8, 10, 16, 20, 40, 80):
            for r in range(1, 16):
                for n in (65536, 262144, 1 << 20):
                    assert 1 <= mt._multitg_parts(r, n, cores) <= 16
        assert mt._multitg_parts(1, 262144, 20) == 16
        assert mt._multitg_parts(1, 65536, 20) == 8
        assert mt._multitg_parts(4, 65536, 20) == 8
        assert mt._multitg_parts(4, 262144, 10) == 5
        assert mt._multitg_parts(15, 262144, 20) == 3
        """,
        device="cpu",
    )


def test_low_row_exact_parity_and_mask_at_admitted_shapes_gpu() -> None:
    _run(
        """
        rng = np.random.default_rng(7)
        cores = mt._gpu_core_count()
        for n in (16384, 65536, 131072, 262144):
            for r in (1, 2, 4, 8, 15, 16, 32):  # R >= 16 checks the unchanged 1-TG route
                parts = mt._multitg_parts(r, n, cores)
                for k in (1, 64, 512, mt.LOW_ROW_TOPK_MAX_K):
                    assert mt.should_use_low_row_topk_metal(r, n, k) == (r < 16), (r, n, k)
                    sc = rng.standard_normal((r, n)).astype(np.float32)
                    edges = [n, k, k + 1, n // 3, 0, -3, n + 7]
                    comp = np.array([edges[i % len(edges)] for i in range(r)], dtype=np.int32)
                    x, c = mx.array(sc), mx.array(comp)
                    for sort in (False, True):
                        label = f"r{r}_n{n}_k{k}_sort{int(sort)}"
                        got = topk(x, c, k, sort=sort, stable_ties=True)
                        assert_rows(sc, comp, k, np.array(got), ordered=sort, label="api_" + label)
                        mtg = mt._multitg_topk_metal(x, c, k, parts=parts, sort_in_sram=sort)
                        assert_rows(sc, comp, k, np.array(mtg), ordered=sort, label="mtg_" + label)
        # 1D score vector and leading batch dims [B, T, N] reshape onto the same rows.
        sc1 = rng.standard_normal((65536,)).astype(np.float32)
        got1 = topk(mx.array(sc1), None, 64, sort=True)
        assert got1.shape == (64,)
        assert_rows(sc1[None, :], np.array([65536]), 64, np.array(got1)[None, :], ordered=True, label="api_1d")
        sc3 = rng.standard_normal((2, 3, 70000)).astype(np.float32)
        comp3 = np.array([[70000, 512, 7], [69999, 600, 70000]], dtype=np.int32)
        got3 = topk(mx.array(sc3), mx.array(comp3), 512, sort=True)
        assert got3.shape == (2, 3, 512)
        assert_rows(sc3.reshape(6, -1), comp3.reshape(-1), 512, np.array(got3).reshape(6, -1), ordered=True)
        """,
        device="gpu",
    )


def test_low_row_threshold_ties_specials_and_partition_edges_gpu() -> None:
    _run(
        """
        rng = np.random.default_rng(11)
        n = 65536
        cases = {}
        cases["flood"] = np.full((1, n), 2.5, dtype=np.float32)
        for ties in (600, 3000, 4096, 4097):  # staged <= 1024, staged <= 4096, exact MAX_STAGE, overflow
            row = rng.standard_normal((1, n)).astype(np.float32) - 10.0
            row[0, rng.choice(n, ties, replace=False)] = 2.5
            cases[f"ties{ties}"] = row
        # Overflow tie scan with BOTH n_strict > 0 (5.0) AND same-bin n_gt > 0 (2.5001 > 2.5 in same FP16 bin)
        ov_mix = rng.standard_normal((1, n)).astype(np.float32) - 10.0
        ov_pick = rng.choice(n, 20150, replace=False)
        ov_mix[0, ov_pick[:50]] = 5.0
        ov_mix[0, ov_pick[50:150]] = 2.5001
        ov_mix[0, ov_pick[150:]] = 2.5
        cases["ties20000_same_bin_gt"] = ov_mix
        # Overflow bin (5000 > MAX_STAGE) with strictly distinct FP32 values -> exact cutoff (done=True, tie_scan=False)
        ov_dist = rng.standard_normal((1, n)).astype(np.float32) - 10.0
        ov_dist_idx = rng.choice(n, 5000, replace=False)
        ov_dist_vals = np.linspace(1.0, 1.01, 5000, dtype=np.float32)
        assert len(np.unique(ov_dist_vals)) == 5000
        ov_dist[0, ov_dist_idx] = ov_dist_vals
        cases["overflow_distinct_no_tie"] = ov_dist
        cases["one_fp16_bin_distinct"] = (1.0 + rng.random((1, n)) * 1e-4).astype(np.float32)
        spec = rng.standard_normal((1, n)).astype(np.float32)
        spec[0, :50] = np.nan
        spec[0, 50:100] = np.inf
        spec[0, 100:5000] = -0.0
        spec[0, 5000:9000] = 0.0
        spec[0, 9000:] = -np.inf
        cases["specials"] = spec
        zero = np.zeros((2, n), dtype=np.float32)
        zero[:, rng.choice(n, 256, replace=False)] = 1.0
        cases["relu_zero_cutoff"] = zero
        sparse_ties = rng.standard_normal((1, n)).astype(np.float32) - 10.0
        sparse_ties[0, rng.choice(n // 8, 5000, replace=False)] = 3.0  # ties far from the row end
        cases["overflow_ties_at_row_start"] = sparse_ties
        for name, sc in cases.items():
            r = sc.shape[0]
            comp = np.full((r,), n, dtype=np.int32)
            comp[-1] = n - 5
            x, c = mx.array(sc), mx.array(comp)
            for k in (1, 512, 1500, 2048):
                assert mt.should_use_low_row_topk_metal(r, n, k)
                got = topk(x, c, k, sort=True, stable_ties=True)
                assert_rows(sc, comp, k, np.array(got), ordered=True, label=f"api_{name}_k{k}")
                for parts in (1, 3, 8, 16):
                    mtg = mt._multitg_topk_metal(x, c, k, parts=parts, sort_in_sram=parts != 3)
                    assert_rows(sc, comp, k, np.array(mtg), ordered=parts != 3, label=f"mtg{parts}_{name}_k{k}")

        # Low-row 1-TG route (16384 <= N < 65536) on adversarial ties + specials with stable_ties=True.
        n_1tg = mt.LOW_ROW_TOPK_MIN_COLS
        sc_1tg = np.full((3, n_1tg), 2.5, dtype=np.float32)
        sc_1tg[1] = np.linspace(1.0, 1.01, n_1tg, dtype=np.float32)
        sc_1tg[2, :20] = np.nan
        sc_1tg[2, 20:40] = np.inf
        sc_1tg[2, 40:4000] = -0.0
        sc_1tg[2, 4000:8000] = 0.0
        sc_1tg[2, 8000:] = -np.inf
        comp_1tg = np.array([n_1tg, n_1tg - 3, 5000], dtype=np.int32)
        got_1tg = topk(mx.array(sc_1tg), mx.array(comp_1tg), 512, sort=True, stable_ties=True)
        assert_rows(sc_1tg, comp_1tg, 512, np.array(got_1tg), ordered=True, label="low_row_1tg_adv")

        # Wide/unsigned integer `complete` across Multi-TG, 1-TG, and direct Multi-TG on GPU.
        sc_wide = rng.standard_normal((4, n)).astype(np.float32)
        x_wide = mx.array(sc_wide)
        wide_cases = [
            ("i64", mx.array([-(10**12), 10**12, 1 << 31, 700], dtype=mx.int64), np.array([0, n, n, 700], dtype=np.int64)),
            ("u32", mx.array([0, 1 << 31, 0xFFFFFFFF, 700], dtype=mx.uint32), np.array([0, n, n, 700], dtype=np.int64)),
            ("u64", mx.array(np.array([0, 1 << 31, (1 << 64) - 1, 700], dtype=np.uint64)), np.array([0, n, n, 700], dtype=np.int64)),
            ("i32_min", mx.array([-(1 << 31), 0, 700, (1 << 31) - 1], dtype=mx.int32), np.array([0, 0, 700, n], dtype=np.int64)),
        ]
        for wlbl, c_mx, c_exp in wide_cases:
            got_w = topk(x_wide, c_mx, 512, sort=True, stable_ties=True)
            assert_rows(sc_wide, c_exp, 512, np.array(got_w), ordered=True, label=f"gpu_api_{wlbl}")
            got_w_1tg = topk(x_wide, c_mx, 512, sort=True, force_metal=True, stable_ties=True)
            assert_rows(sc_wide, c_exp, 512, np.array(got_w_1tg), ordered=True, label=f"gpu_1tg_{wlbl}")
            got_w_mtg = mt._multitg_topk_metal(x_wide, c_mx, 512, parts=8, sort_in_sram=True)
            assert_rows(sc_wide, c_exp, 512, np.array(got_w_mtg), ordered=True, label=f"gpu_mtg_{wlbl}")

        # Direct partition edges: empty partitions, unaligned tails, k = n - 1, k > in-SRAM sort.
        for n_cols, parts, k in [(5, 3, 2), (6, 32, 5), (100, 7, 10), (1000, 32, 1), (4097, 2, 4096), (4099, 5, 7)]:
            sc = rng.standard_normal((3, n_cols)).astype(np.float32)
            sc[1, ::3] = 0.5
            comp = np.array([n_cols, n_cols // 2, n_cols + 9], dtype=np.int32)
            in_sram = k <= mt.SORT_ASCENDING_SRAM_MAX_K
            got = mt._multitg_topk_metal(mx.array(sc), mx.array(comp), k, parts=parts, sort_in_sram=in_sram)
            assert_rows(sc, comp, k, np.array(got), ordered=in_sram, label=f"direct_{n_cols}_{parts}_{k}")
        """,
        device="gpu",
    )


def test_low_row_deterministic_and_kernels_agree_gpu() -> None:
    _run(
        """
        rng = np.random.default_rng(3)
        sc = rng.choice(np.array([0.0, 0.25, 0.5, 1.0], dtype=np.float32), size=(4, 65536))
        comp = mx.array([65536, 65536, 40000, 1000], dtype=mx.int32)
        x = mx.array(sc)
        runs = [np.array(topk(x, comp, 512, sort=True)) for _ in range(5)]
        runs += [np.array(mt._multitg_topk_metal(x, comp, 512, parts=p, sort_in_sram=True)) for p in (2, 8, 16)]
        assert all(np.array_equal(runs[0], g) for g in runs[1:])
        one_tg = mt.hist11_fp16bin_topk_f32_metal(x, comp, k=512, force_metal=True, stable_ties=True)
        fallback = mt._argpartition_topk_fallback(x, comp, 512, stable_ties=True)
        for other in (one_tg, fallback):
            assert np.array_equal(np.sort(np.array(other), axis=-1), runs[0])
        assert_rows(sc, np.array(comp), 512, runs[0], ordered=True)
        """,
        device="gpu",
    )
