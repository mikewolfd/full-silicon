"""Pure-CPU regression tests for `fs-eh8v` (Bugs 1-2) + Bug 5 CPU-only isolation + Bug 6 Paper-5 READMEs.

Covers:
  1. Bug 1: FP16 scale clamping in `quantize_l5_block` and `quantize_e8_block` (both `none` and `wc1_c`)
     prevents silent scale overflow -> all-zero weight wipe on large finite weights.
  2. Bug 2: Fail-closed `ValueError` on non-finite weights/vectors/scales across `l5_lattice.py`,
     `e8_lattice.py`, `weighted_cvp.py`, and `l5_d8.py` (including `pack_l5_fused_g64` with
     `dual_grid=True/False` and `pack_e8_2b_cl1152`).
  3. Bug 5 (non-`l5_metal.py` slice): `FAST_SILICON_CPU_ONLY=1` disables Metal in
     `e8_lattice._metal_active()` and `weighted_cvp._metal_active_if_loaded()` (plus explicit
     `use_gpu=True`), and prevents eager top-level `import mlx` in `fast_shared.l5_d8`.
  4. Bug 6: Paper-5 Lean 4.36 artifact READMEs run `leanchecker` / `leanchecker-paranoid`
     sequentially (one module per process) to avoid Lean 4.36 multi-module SIGSEGV exit 139.
"""

from __future__ import annotations

from collections.abc import Iterator
import os
from pathlib import Path
import re
import subprocess
import sys
import warnings

import numpy as np
import pytest

from fast_shared.l5_lattice import (
    _nearest_l5_bounded_warped,
    dequantize_l5_fused_g64_np,
    dequantize_l5_np,
    nearest_l5,
    nearest_l5_bounded,
    pack_l5_fused_g64,
    quantize_l5_block,
    quantize_l5_fused_g64_np,
)
from fast_shared.weighted_cvp import (
    quantize_e8_2b_wc1_c_weighted,
    quantize_e8_weighted_cvp,
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


# ---------------------------------------------------------------------------
# 1. Bug 1: FP16 Scale Overflow Clamping (`quantize_l5_block`, `quantize_e8_block`)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("box_bits", [3, 4, 5])
@pytest.mark.parametrize("mode", ["fast", "exact"])
def test_bug1_quantize_l5_block_clips_fp16_scale_instead_of_wiping_to_zero(
    box_bits: int,
    mode: str,
) -> None:
    """Large finite weights (|s_opt| > 65504) must saturate FP16 scales instead of wiping to 0.0."""
    rng = np.random.default_rng(700 + box_bits * 13 + (0 if mode == "fast" else 1))
    w_big = (rng.standard_normal((2, 64)) * 4e5).astype(np.float64)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        qt_big = quantize_l5_block(w_big, box_bits=box_bits, mode=mode)
    rt_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert len(rt_warns) == 0, f"Unexpected RuntimeWarnings: {[str(w.message) for w in rt_warns]}"

    w_hat = dequantize_l5_np(qt_big)
    assert bool(np.all(np.isfinite(qt_big.scales)))
    assert bool(np.all(np.isfinite(w_hat)))
    assert bool(np.all(np.abs(qt_big.scales) > 0.0)), f"Silent scale zero-out: {qt_big.scales}"
    assert float(np.max(np.abs(w_hat))) > 1e5, "quantize_l5_block wiped large weights to 0.0"

    # Reconstruction must remain positively correlated with w_big (not arbitrary sign flip)
    corr = float(np.sum(w_big * w_hat.astype(np.float64)))
    assert corr > 0.0

    # Cross-check sibling quantize_l5_fused_g64_np stays finite & non-zero on identical input
    fused_big = quantize_l5_fused_g64_np(w_big, box_bits=box_bits, mode="fast")
    w_fused_hat = dequantize_l5_fused_g64_np(fused_big, box_bits=box_bits)
    assert bool(np.all(np.isfinite(w_fused_hat))) and float(np.max(np.abs(w_fused_hat))) > 1e5


def test_bug1_quantize_e8_block_clips_fp16_scale_none_and_wc1_c() -> None:
    """`quantize_e8_block` (none + wc1_c) must clip s_opt to finite FP16 range without zero-out."""
    import mlx.core as mx
    from fast_shared.e8_lattice import dequantize_e8_np, quantize_e8_block

    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        rng = np.random.default_rng(701)
        w_big = (rng.standard_normal((1, 2, 64)) * 4e5).astype(np.float64)
        # Include a row with strong negative skew so wc1_c tests both + and - mirrored signs
        w_big[0, 1] = -np.abs(w_big[0, 1])

        for bits, compand_mode in ((2, "none"), (2, "wc1_c"), (3, "none")):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                c_mx, s_mx = quantize_e8_block(w_big, bits=bits, symmetric=True, compand_mode=compand_mode)
                mx.eval(c_mx, s_mx)
            rt_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
            assert len(rt_warns) == 0, f"Unexpected RuntimeWarnings ({bits}, {compand_mode}): {rt_warns}"

            c_np = np.asarray(c_mx, dtype=np.uint32)
            s_np = np.asarray(s_mx, dtype=np.float16)
            assert bool(np.all(np.isfinite(s_np)))
            assert bool(np.all(np.abs(s_np) > 0.0)), f"Silent scale zero-out ({bits}, {compand_mode}): {s_np}"
            assert not bool(np.any(s_np.view(np.uint16) == np.uint16(0x8000))), "Emitted -0.0 scale"

            w_hat = dequantize_e8_np(c_np, s_np, bits=bits, symmetric=True, compand_mode=compand_mode)
            assert bool(np.all(np.isfinite(w_hat)))
            assert float(np.max(np.abs(w_hat))) > 1e5, f"Weight wipe on ({bits}, {compand_mode})"
            assert float(np.sum(w_big * w_hat.astype(np.float64))) > 0.0
    finally:
        mx.set_default_device(prev)


# ---------------------------------------------------------------------------
# 2. Bug 2: Fail-Closed Non-Finite Guards (`l5_lattice`, `e8_lattice`, `weighted_cvp`, `l5_d8`)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_val", [np.nan, np.inf, -np.inf])
def test_bug2_l5_lattice_quantizers_and_nearest_fail_closed_on_nonfinite(bad_val: float) -> None:
    """Single NaN/±Inf must raise ValueError cleanly with zero RuntimeWarnings (never zero-wipe)."""
    rng = np.random.default_rng(702)
    w = rng.standard_normal((2, 128)).astype(np.float64)
    w[0, 5] = bad_val

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for fwht_block in (0, 32, 64):
            with pytest.raises(ValueError, match="finite"):
                quantize_l5_block(w, box_bits=4, fwht_block=fwht_block, mode="fast")
        for dual_grid in (False, True):
            for use_subgain in (False, True):
                with pytest.raises(ValueError, match="finite"):
                    quantize_l5_fused_g64_np(
                        w, box_bits=4, mode="fast", dual_grid=dual_grid, use_subgain=use_subgain
                    )

        x32 = rng.standard_normal((2, 32)).astype(np.float64)
        x32[1, 17] = bad_val
        with pytest.raises(ValueError, match="finite"):
            nearest_l5(x32, k_level=5, mode="fast")
        with pytest.raises(ValueError, match="finite"):
            nearest_l5_bounded(x32, box_bits=4, k_level=5, mode="fast")
        with pytest.raises(ValueError, match="finite"):
            _nearest_l5_bounded_warped(x32, box_bits=4, k_level=5, mode="fast", c_z1=7.5)

    rt_warns = [w_msg for w_msg in caught if issubclass(w_msg.category, RuntimeWarning)]
    assert len(rt_warns) == 0, f"Unexpected RuntimeWarnings: {[str(x.message) for x in rt_warns]}"


@pytest.mark.parametrize("dual_grid", [False, True])
@pytest.mark.parametrize("bad_scale", [np.float16(np.nan), np.float16(np.inf), np.float16(-np.inf), np.float32(1e6)])
def test_bug2_pack_l5_fused_g64_rejects_nonfinite_and_overflow_scales(
    dual_grid: bool,
    bad_scale: np.floating,
) -> None:
    """`pack_l5_fused_g64` must reject NaN, ±Inf, and FP16-overflowing scales for both dual_grid modes."""
    rng = np.random.default_rng(703)
    w_ok = rng.standard_normal((1, 64)).astype(np.float64)
    _, z_v, h_v, m_v, a_v = nearest_l5_bounded(w_ok.reshape(2, 32), box_bits=4, mode="fast")
    z_ok = z_v.reshape(1, 2, 32)
    h_ok = h_v.reshape(1, 2)
    m_ok = m_v.reshape(1, 2)
    a_ok = a_v.reshape(1, 2)
    sc_bad = np.array([[bad_scale]])
    mb = np.array([[1]], dtype=np.uint8) if dual_grid else None

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="[Nn]on-finite|finite"):
            pack_l5_fused_g64(z_ok, h_ok, m_ok, a_ok, sc_bad, box_bits=4, dual_grid=dual_grid, mode_bits=mb)
    rt_warns = [w_msg for w_msg in caught if issubclass(w_msg.category, RuntimeWarning)]
    assert len(rt_warns) == 0, f"Unexpected RuntimeWarnings: {[str(x.message) for x in rt_warns]}"


@pytest.mark.parametrize("bad_val", [np.nan, np.inf, -np.inf])
def test_bug2_e8_lattice_and_weighted_cvp_fail_closed_on_nonfinite(bad_val: float) -> None:
    """`quantize_e8_block`, nearest-E8/D8 helpers, `pack_e8_2b_cl1152`, and E8 weighted CVP fail closed."""
    import mlx.core as mx
    from fast_shared.e8_lattice import (
        nearest_d8,
        nearest_d8_bounded,
        nearest_e8,
        nearest_e8_bounded,
        pack_e8_2b_cl1152,
        quantize_e8_block,
    )

    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        rng = np.random.default_rng(704)
        w = rng.standard_normal((1, 2, 64)).astype(np.float64)
        w[0, 1, 7] = bad_val
        h_diag = np.ones((64,), dtype=np.float32)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for bits, cm in ((2, "none"), (2, "wc1_c"), (3, "none")):
                with pytest.raises(ValueError, match="finite"):
                    quantize_e8_block(w, bits=bits, symmetric=True, compand_mode=cm)

            with pytest.raises(ValueError, match="finite"):
                quantize_e8_weighted_cvp(w, h_diag, bits=2, use_gpu=False, return_mlx=False)
            with pytest.raises(ValueError, match="finite"):
                quantize_e8_2b_wc1_c_weighted(w, h_diag, use_gpu=False, return_mlx=False)

            v8 = rng.standard_normal((2, 8)).astype(np.float64)
            v8[0, 3] = bad_val
            with pytest.raises(ValueError, match="finite"):
                nearest_d8(v8)
            with pytest.raises(ValueError, match="finite"):
                nearest_e8(v8)
            with pytest.raises(ValueError, match="finite"):
                nearest_d8_bounded(v8, 0, 3)
            with pytest.raises(ValueError, match="finite"):
                nearest_e8_bounded(v8, bits=2, compand_mode="none")
            with pytest.raises(ValueError, match="finite"):
                nearest_e8_bounded(v8, bits=2, compand_mode="wc1_c")

            codes_ok = np.zeros((1, 2, 4), dtype=np.uint32)
            scales_bad = np.array([[[1.0], [bad_val]]], dtype=np.float32)
            with pytest.raises(ValueError, match="[Nn]on-finite|finite"):
                pack_e8_2b_cl1152(codes_ok, scales_bad)

            scales_over = np.array([[[1.0], [1e6]]], dtype=np.float32)
            with pytest.raises(ValueError, match="[Nn]on-finite|finite"):
                pack_e8_2b_cl1152(codes_ok, scales_over)

        rt_warns = [w_msg for w_msg in caught if issubclass(w_msg.category, RuntimeWarning)]
        assert len(rt_warns) == 0, f"Unexpected RuntimeWarnings: {[str(x.message) for x in rt_warns]}"
    finally:
        mx.set_default_device(prev)


# ---------------------------------------------------------------------------
# 3. Bug 5 (Non-`l5_metal.py` Slice): `FAST_SILICON_CPU_ONLY=1` Isolation
# ---------------------------------------------------------------------------


def test_bug5_l5_d8_pure_cpu_import_under_cpu_only_never_loads_mlx() -> None:
    """With `FAST_SILICON_CPU_ONLY=1`, importing `fast_shared.l5_d8` must NEVER load `mlx`."""
    code = (
        "import os, sys, numpy as np\n"
        "os.environ['FAST_SILICON_CPU_ONLY'] = '1'\n"
        "import fast_shared.l5_lattice as l5_lat\n"
        "import fast_shared.weighted_cvp as wcvp\n"
        "import fast_shared.l5_d8 as d8\n"
        "assert 'mlx' not in sys.modules, f'mlx leaked: {[k for k in sys.modules if k.startswith(\"mlx\")]}'\n"
        "assert 'mlx.core' not in sys.modules\n"
        "assert d8._HAS_MLX is False\n"
        "assert d8._metal_active() is False\n"
        "assert wcvp._metal_active_if_loaded() is False\n"
        "rng = np.random.default_rng(11)\n"
        "w = (rng.standard_normal((2, 128)) * 0.1).astype(np.float32)\n"
        "packed = d8.quantize_l5_d8_g128_np(w, bpw=4)\n"
        "deq = d8.dequantize_l5_d8_g128_np(packed, bpw=4)\n"
        "assert packed.shape == (2, 16) and deq.shape == (2, 128) and np.all(np.isfinite(deq))\n"
        "# Non-finite weights in quantize_l5_d8_g128_np fail closed cleanly with zero mlx loaded\n"
        "w_bad = w.copy(); w_bad[0, 3] = np.nan\n"
        "try:\n"
        "    d8.quantize_l5_d8_g128_np(w_bad, bpw=4)\n"
        "    raise AssertionError('Expected ValueError on NaN')\n"
        "except ValueError:\n"
        "    pass\n"
        "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules\n"
    )
    env = dict(os.environ)
    env["FAST_SILICON_CPU_ONLY"] = "1"
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_bug5_e8_lattice_and_weighted_cvp_respect_fast_silicon_cpu_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`e8_lattice._metal_active()` and `weighted_cvp._metal_active_if_loaded()` honor `FAST_SILICON_CPU_ONLY=1`."""
    import mlx.core as mx
    import fast_shared.e8_lattice as e8_mod
    import fast_shared.weighted_cvp as wcvp_mod

    monkeypatch.setenv("FAST_SILICON_CPU_ONLY", "1")
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)

    assert e8_mod._cpu_only_env() is True
    assert e8_mod._metal_active() is False
    assert wcvp_mod._cpu_only_env() is True
    assert wcvp_mod._metal_active_if_loaded() is False

    # Explicit use_gpu=True in weighted_cvp also fails closed under FAST_SILICON_CPU_ONLY=1
    w = np.zeros((2, 64), dtype=np.float32)
    h = np.ones((64,), dtype=np.float32)
    with pytest.raises(RuntimeError, match="Metal GPU is unavailable"):
        quantize_e8_weighted_cvp(w, h, bits=2, use_gpu=True)
    with pytest.raises(RuntimeError, match="Metal GPU is unavailable"):
        quantize_e8_2b_wc1_c_weighted(w, h, use_gpu=True)


# ---------------------------------------------------------------------------
# 4. Bug 6: Paper-5 Artifact READMEs Use Sequential Single-Module `leanchecker`
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "rel_path",
    [
        "research/05-crystallization-beyond-e8/artifact/lean_bw16_half2/README.md",
        "research/05-crystallization-beyond-e8/artifact/lean_leech_t8/README.md",
    ],
)
def test_bug6_paper5_readmes_use_sequential_single_module_leanchecker(rel_path: str) -> None:
    """Paper-5 READMEs must invoke `leanchecker` one module per process (Lean 4.36 exit-139 guard)."""
    readme = _repo_root() / rel_path
    text = readme.read_text(encoding="utf-8")
    assert "leanchecker" in text and "leanchecker-paranoid" in text
    assert "139" in text

    # No command line may pass two or more module arguments to leanchecker / leanchecker-paranoid
    multi_mod = re.compile(r"leanchecker(?:-paranoid)?\s+\S+\s+\S+")
    for idx, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if stripped.startswith("#"):
            continue
        assert not multi_mod.search(stripped), f"Multi-module leanchecker at {rel_path}:{idx}: {stripped}"
