"""Pure-CPU unit, contract, and Metal Mach-O spill/const_device tests for `fs-qy8z` (Parts A, B, C).

Covers:
- Part A (`fast_shared.topk_metal`): `8,256 B` TG-SRAM union aliasing, TG-SRAM bitonic/constant-tie
  boundary selection, vectorized overflow without Pass 6, `const_device` overloaded `_load_f4`,
  exact signature preservation, and `0 B` spill / `const_device_violation=False`.
- Part B (`fast_shared.argmax` + `fast_qwen4._head`): Split-V partition selector (`R < 32, V >= 8192`),
  overloaded `_am_load4`, `ulong` row indexing, `sizeof(T) < 4` coalescing guard, SIMD-parallelized
  `_head.py` tile reductions (`_bf16_tiles_kernel`, `_q6_g64_argmax_rows_kernel`), CPU parity, and
  `0 B` spill / `const_device_violation=False` across all 6 argmax + `_head` kernels.
- Part C (`fast_shared.kv_quant` + `fast_pplx.gpu`): 64-bit `ulong` indexing in `FWHT64` fwd/inv,
  widened `TG=(256,1,1)` `pplx_rms_norm_f32` for `D >= 256 and D % 256 == 0` (`TG=(32,1,1)` fallback
  for smaller/non-multiple `D`), zero-norm/NaN/Inf/outlier parity, and `0 B` spill up to `D=4096`.
"""

from __future__ import annotations

import inspect
import math
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from fast_shared import argmax as am
from fast_shared import kv_quant as kvq
from fast_shared import spill_guard as sg
from fast_shared import topk_metal as tm


def _with_cpu_device(fn):
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        return fn()
    finally:
        mx.set_default_device(prev)


# ---------------------------------------------------------------------------
# Part A: topk_metal.py contracts, CPU parity, and Mach-O spill/const_device
# ---------------------------------------------------------------------------


def test_part_a_topk_metal_signature_and_msl_invariants_cpu() -> None:
    """Verify exact `hist11_fp16bin_topk_f32_metal` signature, union aliasing, no Pass 6, and const_device helpers."""
    sig = inspect.signature(tm.hist11_fp16bin_topk_f32_metal)
    assert list(sig.parameters.keys()) == ["scores", "complete", "k", "force_metal", "stable_ties"]
    assert sig.parameters["complete"].default is None
    assert sig.parameters["k"].default == 512
    assert sig.parameters["k"].kind == inspect.Parameter.KEYWORD_ONLY
    assert sig.parameters["force_metal"].default is False
    assert sig.parameters["force_metal"].kind == inspect.Parameter.KEYWORD_ONLY
    assert sig.parameters["stable_ties"].default is False
    assert sig.parameters["stable_ties"].kind == inspect.Parameter.KEYWORD_ONLY

    assert "inline float4 _load_f4(const device float* p)" in tm._HIST11_METAL_HEADER
    assert "inline float4 _load_f4(const constant float* p)" in tm._HIST11_METAL_HEADER
    assert "union _Hist11TgAlias" in tm._HIST11_METAL_HEADER

    ctx = sg._CollectorCtx(Path("."), "fast-shared", "fast_shared.topk_metal")
    ctx.capture_one("h11", tm, lambda: tm._build_hist11_fp16bin_topk_f32_kernel())
    src = ctx.specs[0].source
    assert "const device float*" not in src
    assert "threadgroup int tg_bnd_idx[" not in src
    assert "threadgroup uint tg_bnd_ord[" not in src
    assert "threadgroup _Hist11TgAlias tg_buf;" in src
    assert "my_gt" not in src and "total_gt" not in src  # Pass 6 dropped


def test_part_a_topk_clustered_tie_and_distinct_cpu_fallback_parity() -> None:
    """Verify CPU fallback exact Top-K parity across uniform + clustered-tie/distinct (`n_bnd=512..2048`)."""

    def _run() -> None:
        rng = np.random.default_rng(20261211)
        for rows in (1, 4):
            for n_bnd in (512, 1024, 2048):
                for exact_tie in (False, True):
                    n_cols, k = 4096, 512
                    sc = rng.uniform(-50.0, -5.0, size=(rows, n_cols)).astype(np.float32)
                    for r in range(rows):
                        perm = rng.permutation(n_cols)
                        sc[r, perm[:256]] = rng.uniform(10.0, 50.0, size=256).astype(np.float32)
                        if exact_tie:
                            sc[r, perm[256 : 256 + n_bnd]] = 1.0002
                        else:
                            vals = np.linspace(1.0, 1.0004, n_bnd, dtype=np.float32)
                            rng.shuffle(vals)
                            sc[r, perm[256 : 256 + n_bnd]] = vals
                    got = tm.hist11_fp16bin_topk_f32_metal(mx.array(sc), k=k)
                    mx.eval(got)
                    g_np = np.array(got, dtype=np.int32)
                    assert g_np.shape == (rows, k)
                    for r in range(rows):
                        raw = sc[r].view(np.uint32)
                        ord32 = np.where((raw & 0x80000000) != 0, ~raw, raw | 0x80000000)
                        kth = int(np.partition(ord32, -k)[-k])
                        strict = set(np.flatnonzero(ord32 > kth).tolist())
                        picked = set(g_np[r].tolist())
                        assert len(picked) == k
                        assert strict.issubset(picked)
                        assert int(np.min(ord32[g_np[r]])) >= kth

    _with_cpu_device(_run)


# ---------------------------------------------------------------------------
# Part B: argmax.py & fast_qwen4._head contracts and CPU parity
# ---------------------------------------------------------------------------


def test_part_b_argmax_splitv_selector_and_msl_invariants_cpu() -> None:
    """Verify Split-V partition selector boundaries and const_device/ulong/sizeof(T)<4 MSL invariants."""
    # Disabled for R <= 0, R >= 32, or V < 8192
    assert am._select_splitv_parts(0, 248077) == 1
    assert am._select_splitv_parts(32, 248077) == 1
    assert am._select_splitv_parts(64, 248077) == 1
    assert am._select_splitv_parts(1, 8191) == 1
    assert am._select_splitv_parts(4, 4096) == 1

    # Active for 1 <= R < 32 and V >= 8192, capped at P <= 64
    assert am._select_splitv_parts(1, 248077) == 64
    assert am._select_splitv_parts(1, 262144) == 64
    assert am._select_splitv_parts(1, 8192) == 8
    assert am._select_splitv_parts(2, 248077) == 32
    assert am._select_splitv_parts(4, 248077) == 16
    assert am._select_splitv_parts(16, 248077) == 4
    assert am._select_splitv_parts(31, 248077) == 3

    # Verify overloaded _am_load4 helpers and zero hardcoded device const T* casts
    for ty in ("float", "half", "bfloat"):
        assert f"inline float4 _am_load4(const device {ty}* p)" in am._ARGMAX_ADDR_HELPERS_HEADER
        assert f"inline float4 _am_load4(const constant {ty}* p)" in am._ARGMAX_ADDR_HELPERS_HEADER

    for src in (
        am._build_argmax_conf_scan_source(split_v=False),
        am._build_argmax_conf_scan_source(split_v=True),
        am._build_argmax_nan_scan_source(split_v=False),
        am._build_argmax_nan_scan_source(split_v=True),
    ):
        assert "device const T*" not in src
        assert "const device T*" not in src
        assert "(ulong)row * (ulong)V" in src
        assert "sizeof(T) < 4u" in src


def test_part_b_argmax_cpu_edge_cases_and_large_v_cpu() -> None:
    """Verify CPU fallback handles empty dims, NaN/+Inf/-Inf, exact ties, and V >= 8192."""

    def _run() -> None:
        # Empty rows / empty vocab
        i0, s0 = am.gpu_argmax_conf(mx.zeros((0, 16), dtype=mx.bfloat16))
        n0 = am.gpu_argmax_nan(mx.zeros((0, 16), dtype=mx.bfloat16))
        i_v0, s_v0 = am.gpu_argmax_conf(mx.zeros((3, 0), dtype=mx.bfloat16))
        n_v0 = am.gpu_argmax_nan(mx.zeros((3, 0), dtype=mx.bfloat16))
        mx.eval(i0, s0, n0, i_v0, s_v0, n_v0)
        assert i0.shape == (0,) and s0.shape == (0, 3) and n0.shape == (0,)
        assert i_v0.tolist() == [-1, -1, -1] and n_v0.tolist() == [-1, -1, -1]
        assert bool(np.all(np.isnan(np.array(s_v0))))

        # V = 8193 (odd vocab >= 8192) with distant tie, NaN, +Inf, all -Inf
        rng = np.random.default_rng(42)
        arr = (rng.standard_normal((5, 8193)) * 2.0).astype(np.float32)
        arr[0, 5] = 15.0
        arr[0, 8192] = 15.0  # lowest-index tie -> 5
        arr[1, 4096] = np.nan
        arr[2, :] = -3.0
        arr[2, 10] = np.inf
        arr[2, 8000] = np.inf
        arr[3, :] = -np.inf
        x = mx.array(arr, dtype=mx.float32)
        idx_c, st = am.gpu_argmax_conf(x)
        idx_n = am.gpu_argmax_nan(x)
        mx.eval(idx_c, st, idx_n)
        assert idx_c.tolist() == idx_n.tolist()
        assert idx_c[0].item() == 5
        assert idx_c[1].item() == -1 and bool(np.all(np.isnan(np.array(st[1]))))
        assert idx_c[2].item() == 10 and math.isinf(float(st[2, 0].item())) and math.isinf(float(st[2, 2].item()))
        assert idx_c[3].item() == 0 and float(st[3, 0].item()) == float("-inf")

    _with_cpu_device(_run)


def test_part_b_qwen4_head_simd_epilogue_and_cpu_contracts() -> None:
    """Verify `_head.py` removes serial 64-row loops and preserves telemetry/argmax/topk APIs on CPU."""
    q4h = pytest.importorskip("fast_qwen4._head")
    from fast_shared.cold_head import HeadRows

    ctx = sg._CollectorCtx(Path("."), "fast-qwen4", "fast_qwen4._head")
    ctx.capture_one("bf16", q4h, lambda: q4h._bf16_tiles_kernel())
    ctx.capture_one("q6", q4h, lambda: q4h._q6_g64_argmax_rows_kernel(4, 2048))
    bf16_src, q6_src = ctx.specs[0].source, ctx.specs[1].source

    # Confirm serial 64-row single-thread loops are replaced by SIMD-group parallel reductions
    assert "thread_position_in_threadgroup.x != 0" not in bf16_src
    assert "simd_shuffle_down" in bf16_src and "simd_broadcast_first" in bf16_src
    assert "thread_position_in_threadgroup.x < R" not in q6_src
    assert "simd_shuffle_down" in q6_src and "for (uint r = sg; r < R; r += 8u)" in q6_src

    def _run() -> None:
        rng = np.random.default_rng(123)
        w = mx.array(rng.standard_normal((135, 256)).astype(np.float32) * 0.1, dtype=mx.bfloat16)
        x = mx.array(rng.standard_normal((256,)).astype(np.float32) * 0.5, dtype=mx.bfloat16)
        mask = mx.array(rng.random(135) > 0.3)
        head = HeadRows(w)
        win, summary = q4h._argmax_bf16_single_pass(x, head, telemetry=True, valid_mask=mask)
        rows_out = q4h.lm_head_argmax_rows(x.reshape(1, 1, 256), head)
        topk_out = q4h.lm_head_topk_row(x, head, k=8)
        mx.eval(win, summary, rows_out, topk_out)
        assert summary is not None and summary.shape == (4,)  # [lse, entropy, margin, valid_lse]
        assert int(win.item()) == int(rows_out[0, 0].item())
        assert int(topk_out[0].item()) == int(win.item())
        assert topk_out.shape == (8,)

    _with_cpu_device(_run)


# ---------------------------------------------------------------------------
# Part C: kv_quant.py (ulong FWHT64) & fast_pplx.gpu (TG=256 PplxRMSNorm)
# ---------------------------------------------------------------------------


def test_part_c_kv_quant_fwht64_ulong_indexing_cpu() -> None:
    """Verify both FWHT64 fwd & inv Metal sources use 64-bit `ulong` offsets to prevent 64K+ 32-bit wrap."""
    assert "ulong base = (ulong)vec_idx * 64ul;" in kvq._METAL_FWHT64_FWD_SRC
    assert "ulong base = (ulong)vec_idx * 64ul;" in kvq._METAL_FWHT64_INV_SRC
    assert "uint base = vec_idx * 64u;" not in kvq._METAL_FWHT64_FWD_SRC
    assert "uint base = vec_idx * 64u;" not in kvq._METAL_FWHT64_INV_SRC

    def _run() -> None:
        bank = kvq.HadamardTransformBank(128)
        x = mx.random.normal((2, 4, 128)).astype(mx.float32)
        y = bank.transform_compile(x, inverse=False)
        rt = bank.transform_compile(y, inverse=True)
        mx.eval(y, rt)
        assert float(mx.max(mx.abs(rt - x)).item()) <= 1e-5

    _with_cpu_device(_run)


def test_part_c_pplx_rms_norm_tg_selection_and_sentinels_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `PplxRMSNorm` routes `D >= 256 and D % 256 == 0` to `TG=(256,1,1)` and preserves sentinels."""
    pg = pytest.importorskip("fast_pplx.gpu")

    # 1. Inspect Metal kernel source for 8-simdgroup widening + zero-norm/NaN guard + size_t base
    ctx = sg._CollectorCtx(Path("."), "fast-pplx", "fast_pplx.gpu")
    ctx.capture_one("rms", pg, lambda: pg._make_rms_norm_kernel())
    src = ctx.specs[0].source
    assert "((D >= 256) && ((D % 256) == 0)) ? 256 : 32" in src
    assert "threadgroup float sg_sq[8];" in src
    assert "size_t base = size_t(row) * size_t(D);" in src

    # 2. Verify Python caller grid/threadgroup selection across D=32..4096 via mock kernel
    captured: list[tuple[int, tuple[int, int, int], tuple[int, int, int]]] = []

    def _fake_kernel(*, inputs, template, grid, threadgroup, output_shapes, output_dtypes):
        d_val = dict(template)["D"]
        captured.append((int(d_val), tuple(grid), tuple(threadgroup)))
        return [mx.zeros(output_shapes[0], dtype=output_dtypes[0])]

    monkeypatch.setattr(pg, "_RMS_NORM_KERNEL", _fake_kernel)
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    for d, exp_tg in ((32, 32), (128, 32), (256, 256), (384, 32), (512, 256), (1024, 256), (4096, 256)):
        norm = pg.PplxRMSNorm(d, eps=1e-6)
        _ = norm(mx.zeros((7, d), dtype=mx.float16))
        assert captured[-1] == (d, (exp_tg, 7, 1), (exp_tg, 1, 1))

    # 3. CPU fallback parity on zero-norm, NaN, +Inf, and D=4096
    monkeypatch.undo()

    def _run() -> None:
        for d in (128, 1024, 4096):
            norm = pg.PplxRMSNorm(d, eps=1e-6)
            arr = np.random.default_rng(d).standard_normal((4, d)).astype(np.float32)
            arr[1, :] = 0.0
            arr[2, d - 1] = np.nan
            arr[3, :] = 300.0
            x = mx.array(arr, dtype=mx.float16)
            y = norm(x)
            ref = mx.fast.rms_norm(x.astype(mx.float32), norm.weight, 1e-6).astype(mx.float16)
            mx.eval(y, ref)
            yn = np.array(y.astype(mx.float32))
            rn = np.array(ref.astype(mx.float32))
            assert float(np.max(np.abs(yn[0] - rn[0]))) <= 5e-3
            assert np.all(yn[1] == 0.0)
            assert np.all(np.isnan(yn[2]))
            assert float(np.max(np.abs(yn[3] - rn[3]))) <= 2e-2

    _with_cpu_device(_run)


# ---------------------------------------------------------------------------
# Pure-CPU Apple Silicon AGX Mach-O Field-14 Spill & const_device Audit
# ---------------------------------------------------------------------------


def test_qy8z_all_kernels_zero_spill_and_const_device_clean_cpu() -> None:
    """Pure-CPU Mach-O Field-14 spill (0 B) and `const_device` audit for all fs-qy8z existing + new kernels."""
    info = sg.detect_host_metal_info()
    if not info.available:
        pytest.skip("Requires macOS Apple Silicon Metal.framework compiler")

    q4h = pytest.importorskip("fast_qwen4._head")
    pg = pytest.importorskip("fast_pplx.gpu")

    specs: list[sg.KernelAuditSpec] = []

    # Part A: hist11_fp16bin_topk_f32_1tg (must be <= 8256 B TG SRAM, 0 B spill, const_device clean)
    c_tm = sg._CollectorCtx(Path("."), "fast-shared", "fast_shared.topk_metal")
    c_tm.capture_one(
        "hist11_fp16bin_topk_f32_1tg",
        tm,
        lambda: tm._build_hist11_fp16bin_topk_f32_kernel(),
        t_metal="float",
        buf_overrides={
            "scores": "const device float*",
            "complete": "const device int*",
            "cfg": "const device int*",
            "blocks": "device int*",
        },
    )
    specs.extend(c_tm.specs)

    # Part B1: all 6 argmax kernels (2 single-stage + 4 new Split-V S1/S2 across bf16/f16/f32)
    c_am = sg._CollectorCtx(Path("."), "fast-shared", "fast_shared.argmax")
    c_am.capture_one(
        "argmax_conf_stats_1pass",
        am,
        lambda: am._get_argmax_conf_kernel(),
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t", "V": "262144"},
        buf_overrides={"x": "const device bfloat16_t*", "out_idx": "device int*", "stats": "device float*"},
    )
    c_am.capture_one(
        "argmax_nan",
        am,
        lambda: am._get_argmax_nan_kernel(),
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t", "V": "262144"},
        buf_overrides={"x": "const device bfloat16_t*", "out_idx": "device int*"},
    )
    for t_lbl, t_m in (("bf16", "bfloat16_t"), ("f16", "half"), ("f32", "float")):
        c_am.capture_one(
            f"argmax_conf_splitv_s1_{t_lbl}",
            am,
            lambda: am._get_argmax_conf_splitv_s1_kernel(),
            t_metal=t_m,
            template_defs={"T": t_m, "V": "248077"},
            buf_overrides={"x": f"const device {t_m}*", "part_idx": "device int*", "part_stats": "device float*"},
        )
        c_am.capture_one(
            f"argmax_nan_splitv_s1_{t_lbl}",
            am,
            lambda: am._get_argmax_nan_splitv_s1_kernel(),
            t_metal=t_m,
            template_defs={"T": t_m, "V": "248077"},
            buf_overrides={"x": f"const device {t_m}*", "part_idx": "device int*", "part_val": "device float*"},
        )
    c_am.capture_one(
        "argmax_conf_splitv_s2",
        am,
        lambda: am._get_argmax_conf_splitv_s2_kernel(),
        t_metal="float",
        buf_overrides={
            "part_idx": "const device int*",
            "part_stats": "const device float*",
            "out_idx": "device int*",
            "stats": "device float*",
        },
    )
    c_am.capture_one(
        "argmax_nan_splitv_s2",
        am,
        lambda: am._get_argmax_nan_splitv_s2_kernel(),
        t_metal="float",
        buf_overrides={
            "part_idx": "const device int*",
            "part_val": "const device float*",
            "out_idx": "device int*",
        },
    )
    specs.extend(c_am.specs)

    # Part B2: fast_qwen4._head
    c_h = sg._CollectorCtx(Path("."), "fast-qwen4", "fast_qwen4._head")
    for tel, msk in ((False, False), (True, True)):
        c_h.capture_one(
            f"bf16_tiles_t{int(tel)}_m{int(msk)}",
            q4h,
            lambda: q4h._bf16_tiles_kernel(),
            t_metal="bfloat16_t",
            template_defs={"T": "bfloat16_t", "TELEMETRY": "true" if tel else "false", "MASKED": "true" if msk else "false"},
            buf_overrides={
                "x": "const device bfloat16_t*",
                "weight": "const device bfloat16_t*",
                "allowed": "const device uchar*",
                "winner": "device int*",
                "summary": "device float*",
            },
        )
    for nr in (1, 4):
        c_h.capture_one(
            f"q6_g64_argmax_r{nr}_d2048",
            q4h,
            lambda nr=nr: q4h._q6_g64_argmax_rows_kernel(nr, 2048),
            t_metal="bfloat16_t",
            template_defs={"T": "bfloat16_t", "ACTIVE_ROWS": "248077"},
            buf_overrides={
                "x": "const device bfloat16_t*",
                "weight": "const device uint*",
                "scales": "const device bfloat16_t*",
                "biases": "const device bfloat16_t*",
                "tile_winners": "device int*",
                "tile_scores": "device bfloat16_t*",
            },
        )
    specs.extend(c_h.specs)

    # Part C: kv_quant FWHT64 + pplx_rms_norm_f32 (D=128, 1024, 4096)
    c_kv = sg._CollectorCtx(Path("."), "fast-shared", "fast_shared.kv_quant")
    c_kv.capture_many(
        kvq,
        lambda: kvq._get_metal_fwht64_kernels(),
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides={
            "inp": "const device bfloat16_t*",
            "signs": "const device bfloat16_t*",
            "params": "const device uint*",
            "out": "device bfloat16_t*",
        },
    )
    specs.extend(c_kv.specs)

    c_p = sg._CollectorCtx(Path("."), "fast-pplx", "fast_pplx.gpu")
    for d in (128, 1024, 4096):
        c_p.capture_one(
            f"pplx_rms_norm_f32_d{d}",
            pg,
            lambda: pg._make_rms_norm_kernel(),
            t_metal="float",
            template_defs={"T": "half", "WgtT": "float", "D": str(d)},
            buf_overrides={
                "x": "const device half*",
                "w": "const device float*",
                "eps_arr": "const device float*",
                "out": "device half*",
            },
        )
    specs.extend(c_p.specs)

    results = sg.audit_kernel_specs(specs, max_workers=4, host_info=info)
    assert len(results) == len(specs)
    for res in results:
        assert res.compile_ok, f"{res.key} compile failed: {res.compile_error}"
        assert res.spill_bytes == 0, f"{res.key} spilled {res.spill_bytes} B"
        assert res.const_device_violation is False, f"{res.key} const_device violation: {res.const_device_error}"
        if res.label == "hist11_fp16bin_topk_f32_1tg":
            assert res.tg_sram_bytes is not None and res.tg_sram_bytes <= 8256
        elif res.label == "pplx_rms_norm_f32_d128":
            assert res.tg_sram_bytes == 0
        elif res.label in ("pplx_rms_norm_f32_d1024", "pplx_rms_norm_f32_d4096"):
            assert res.tg_sram_bytes == 32
        elif res.label in ("argmax_conf_splitv_s2", "argmax_nan_splitv_s2"):
            assert res.tg_sram_bytes == 0
