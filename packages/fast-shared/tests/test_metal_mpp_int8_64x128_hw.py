"""Apple10+ NAX `metal_mpp_int8` `64x128 sg8` hardware parity & paired ABBA benchmark suite.

Covers:
1. Exact `max_diff == 0.0` (and `np.all(np.isfinite(...))`) parity of `64x128 sg8` vs `64x64 sg4`
   plus non-tautological fidelity against `mx.quantized_matmul` across:
   - `M in {1, 2, 4, 8, 16, 64, 256, 512, 513, 1024, 2048}` (B=1, B<=16, B>8, non-multiple tail M=513)
   - `bits in {8, 4}` (`W8A8` and `W4A8`)
   - Both `PACKS_META_ONLY=True` (`include_packed=False`) and `include_packed=True` (packed)
   - Small `<= 4 KiB` constant-promoted buffers (`64x128`, `128x192`), `NG == 1` device-space MPP
     buffers (`64x192` at `M in {65, 128}`), `TN > N` whole-tile exceedance (`128x64` at `M=65`
     with forced `64x128`), `band16=True` non-multiple-of-1024 with `device`-space bias (`5376x12352`
     at `M=1088`, both W8 & W4), wide shapes (`4096x8192`, `4096x12288`), `bfloat16`/`float16`,
     bias/no-bias, 3D `(B, S, K)` shapes, and zero-input + `NaN`/`Inf` row-isolation sentinels
     (`N=320`, `bits in {8, 4}`, `dtype in {bfloat16, float16}`).
2. Paired ABBA benchmark on Apple10+ comparing `64x128 sg8` vs `64x64 sg4` vs `mx.quantized_matmul`
   (`q8_g64`/`q4_g64`) across `M in {1, 16, 64, 256, 512, 1024, 2048}` on `(4096, 8192)` and
   `(4096, 4096)`, using `fast_shared.bench.read_process_rusage_v6` (offset 240
   `ri_lifetime_max_phys_footprint`) and `sample_host_swap_used_mib()` against the
   8/16/24/36/48 GB decimal + wiredPolicy buckets.

Run as pytest (Apple10+ hardware):
    .venv/bin/fast-worker run --profile gpu --sync bundle --require gpu_family=Apple10 -- \\
        .venv/bin/python -m pytest -q packages/fast-shared/tests/test_metal_mpp_int8_64x128_hw.py

Run full paired ABBA benchmark receipt:
    .venv/bin/fast-worker run --profile bench --sync bundle --prefer chip=M5 -- \\
        .venv/bin/python packages/fast-shared/tests/test_metal_mpp_int8_64x128_hw.py --bench
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import time
from statistics import median
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from fast_shared import metal_mpp_int8 as mppi
from fast_shared.bench import read_process_rusage_v6, sample_host_swap_used_mib
from fast_shared.hw_check import supports_apple10_nax

_MEMORY_BUCKETS_GB: tuple[tuple[int, float], ...] = (
    (8, 0.72),
    (16, 0.72),
    (24, 0.72),
    (36, 0.735),
    (48, 0.75),
)


def _sample_host_mem() -> dict[str, Any]:
    """Sample Darwin swap usage, `vm_stat` swapouts, and `RUSAGE_INFO_V6` lifetime peak footprint."""
    swap_mib_opt = sample_host_swap_used_mib()
    swap_mib = round(float(swap_mib_opt), 3) if swap_mib_opt is not None else -1.0

    swapouts = -1
    try:
        vm_out = subprocess.check_output(["vm_stat"], text=True)
        for line in vm_out.splitlines():
            if line.startswith("Swapouts:"):
                swapouts = int(line.split(":", 1)[1].strip().rstrip("."))
                break
    except Exception:
        swapouts = -1

    ru = read_process_rusage_v6(os.getpid())
    if ru is not None:
        phys_bytes = int(ru["phys_footprint_bytes"])
        lifetime_max_bytes = int(ru["lifetime_max_phys_footprint_bytes"])
        peak_bytes = max(phys_bytes, lifetime_max_bytes)
    else:
        phys_bytes = -1
        lifetime_max_bytes = -1
        peak_bytes = -1
    return {
        "swap_used_mib": swap_mib,
        "vm_swapouts": swapouts,
        "phys_footprint_bytes": phys_bytes,
        "lifetime_max_phys_footprint_bytes": lifetime_max_bytes,
        "peak_phys_footprint_bytes": peak_bytes,
        "peak_phys_footprint_mib": round(peak_bytes / (1024.0 * 1024.0), 3) if peak_bytes >= 0 else -1.0,
    }


def _evaluate_memory_buckets(peak_bytes: int) -> dict[str, Any]:
    """Check whole-job peak bytes against 8/16/24/36/48 GB decimal (80%/78%) & wiredPolicy caps."""
    rows: list[dict[str, Any]] = []
    smallest_fit_78_binding: int | None = None
    smallest_fit_80: int | None = None
    for gb, wired_frac in _MEMORY_BUCKETS_GB:
        cap_80 = gb * 1_000_000_000 * 80 // 100
        cap_78 = gb * 1_000_000_000 * 78 // 100
        wired_cap = int(gb * (1 << 30) * wired_frac)
        binding_78 = min(cap_78, wired_cap)
        fits_80 = 0 <= peak_bytes <= cap_80
        fits_78_binding = 0 <= peak_bytes <= binding_78
        if fits_80 and smallest_fit_80 is None:
            smallest_fit_80 = gb
        if fits_78_binding and smallest_fit_78_binding is None:
            smallest_fit_78_binding = gb
        rows.append(
            {
                "bucket_gb": gb,
                "cap_80_gb": round(cap_80 / 1e9, 3),
                "cap_78_gb": round(cap_78 / 1e9, 3),
                "wired_policy_gb": round(wired_cap / 1e9, 3),
                "binding_cap_gb": round(binding_78 / 1e9, 3),
                "fits_80": fits_80,
                "fits_binding_78": fits_78_binding,
            }
        )
    return {
        "peak_bytes": peak_bytes,
        "peak_gb_decimal": round(peak_bytes / 1e9, 4) if peak_bytes >= 0 else -1.0,
        "peak_gib_binary": round(peak_bytes / (1 << 30), 4) if peak_bytes >= 0 else -1.0,
        "smallest_fitting_bucket_gb_80": smallest_fit_80,
        "smallest_fitting_bucket_gb_binding_78": smallest_fit_78_binding,
        "buckets": rows,
    }


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    a64 = a.astype(np.float64).ravel()
    b64 = b.astype(np.float64).ravel()
    denom = float(np.linalg.norm(a64) * np.linalg.norm(b64))
    if denom == 0.0:
        return 1.0 if float(np.max(np.abs(a64 - b64))) == 0.0 else 0.0
    return float(np.dot(a64, b64) / denom)


def _assert_exact_finite_parity(cand: mx.array, ref: mx.array, label: str) -> None:
    c_np = np.asarray(cand.astype(mx.float32))
    r_np = np.asarray(ref.astype(mx.float32))
    assert np.all(np.isfinite(r_np)), f"{label}: non-finite reference output"
    assert np.all(np.isfinite(c_np)), f"{label}: non-finite candidate output"
    diff = float(np.max(np.abs(c_np - r_np)))
    assert diff == 0.0, f"{label}: max_diff={diff}"


def _gpu_dvfs_prewarm() -> None:
    w = mx.ones((2048, 2048), dtype=mx.bfloat16)
    for _ in range(16):
        w = w @ w * 0.0 + 1.0
    mx.eval(w)


_REQUIRES_APPLE10 = pytest.mark.skipif(
    not supports_apple10_nax(),
    reason="metal_mpp_int8 64x128 sg8 hardware tests require Apple10+ NAX",
)


@_REQUIRES_APPLE10
def test_mpp_int8_64x128_exact_parity_all_m_and_shapes_hw() -> None:
    """Verify exact finite max_diff == 0.0 parity vs 64x64 sg4 across B=1..2048, W8/W4, inline/packed, small & wide."""
    mx.set_default_device(mx.gpu)
    rng = np.random.default_rng(20261219)

    # 1. Small <= 4 KiB constant-promoted buffers, NG==1 device-space MPP buffers (64x192 at M=65,128 -> x_q>4KiB & w_i4>4KiB),
    #    and TN > N whole-tile exceedance (128x64 at M=65 with forced 64x128), both bf16 & f16, bias & no-bias.
    for bits in (8, 4):
        for K, N, ms in (
            (64, 128, (1, 2, 4, 8, 16)),
            (64, 192, (65, 128)),
            (128, 64, (65,)),
            (128, 192, (1, 2, 4, 8, 16, 64, 65)),
        ):
            for dt in (mx.bfloat16, mx.float16):
                w = mx.array(rng.normal(scale=0.05, size=(N, K)).astype(np.float32), dtype=dt)
                wq, sq, bq = mx.quantize(w, group_size=64, bits=bits, mode="affine")
                bias = mx.array(rng.normal(scale=0.05, size=(N,)).astype(np.float32), dtype=dt)
                pw_in = mppi.pack_affine_weights_for_mpp_i8(wq, sq, bq, bits=bits, include_packed=False)
                pw_pk = mppi.pack_affine_weights_for_mpp_i8(wq, sq, bq, bits=bits, include_packed=True)
                mx.eval(wq, sq, bq, bias, pw_in[0], pw_in[1], pw_pk[0], pw_pk[1])
                for M in ms:
                    x = mx.array(rng.normal(scale=0.3, size=(M, K)).astype(np.float32), dtype=dt)
                    mx.eval(x)
                    for use_bias in (False, True):
                        b_arg = bias if use_bias else None
                        qref = mx.quantized_matmul(
                            x, wq, scales=sq, biases=bq, transpose=True, group_size=64, bits=bits, mode="affine"
                        )
                        if use_bias:
                            qref = qref + bias
                        out_64_in = mppi.mpp_quantized_linear(
                            x, wq, sq, bq, bits=bits, bias=b_arg, out_dtype=dt, packed_weights=pw_in, tile_mode="64x64"
                        )
                        out_128_in = mppi.mpp_quantized_linear(
                            x, wq, sq, bq, bits=bits, bias=b_arg, out_dtype=dt, packed_weights=pw_in, tile_mode="64x128"
                        )
                        out_64_pk = mppi.mpp_quantized_linear(
                            x, wq, sq, bq, bits=bits, bias=b_arg, out_dtype=dt, packed_weights=pw_pk, tile_mode="64x64"
                        )
                        out_128_pk = mppi.mpp_quantized_linear(
                            x, wq, sq, bq, bits=bits, bias=b_arg, out_dtype=dt, packed_weights=pw_pk, tile_mode="64x128"
                        )
                        mx.eval(qref, out_64_in, out_128_in, out_64_pk, out_128_pk)
                        for tag, cand in (
                            ("128_in", out_128_in),
                            ("64_pk", out_64_pk),
                            ("128_pk", out_128_pk),
                        ):
                            _assert_exact_finite_parity(
                                cand,
                                out_64_in,
                                f"bits={bits} dt={dt} bias={use_bias} M={M} K={K} N={N} {tag}",
                            )
                        cos = _cosine_sim(np.asarray(out_128_in.astype(mx.float32)), np.asarray(qref.astype(mx.float32)))
                        assert cos > 0.999, f"bits={bits} dt={dt} M={M} K={K} N={N}: cos={cos}"

    # 2. Full M sweep {1, 2, 4, 8, 16, 64, 256, 512, 513, 1024, 2048} on wide production shapes
    all_ms = (1, 2, 4, 8, 16, 64, 256, 512, 513, 1024, 2048)
    for bits in (8, 4):
        for K, N in ((2048, 8192), (2048, 12352), (4096, 8192), (4096, 12288)):
            w = mx.array(rng.normal(scale=0.05, size=(N, K)).astype(np.float32), dtype=mx.bfloat16)
            wq, sq, bq = mx.quantize(w, group_size=64, bits=bits, mode="affine")
            pw_in = mppi.pack_affine_weights_for_mpp_i8(wq, sq, bq, bits=bits, include_packed=False)
            pw_pk = mppi.pack_affine_weights_for_mpp_i8(wq, sq, bq, bits=bits, include_packed=True)
            mx.eval(wq, sq, bq, pw_in[0], pw_in[1], pw_pk[0], pw_pk[1])
            ms_for_shape = all_ms if (K, N) == (4096, 8192) else (1, 16, 64, 512, 513, 2048)
            for M in ms_for_shape:
                x = mx.array(rng.normal(scale=0.3, size=(M, K)).astype(np.float32), dtype=mx.bfloat16)
                xq, xm = mppi.quantize_activations_i8_k64(x)
                out_64_in = mppi.mpp_quantized_linear(
                    x, wq, sq, bq, bits=bits, packed_weights=pw_in, prequantized_x=(xq, xm), tile_mode="64x64"
                )
                out_128_in = mppi.mpp_quantized_linear(
                    x, wq, sq, bq, bits=bits, packed_weights=pw_in, prequantized_x=(xq, xm), tile_mode="64x128"
                )
                out_128_pk = mppi.mpp_quantized_linear(
                    x, wq, sq, bq, bits=bits, packed_weights=pw_pk, prequantized_x=(xq, xm), tile_mode="64x128"
                )
                out_auto_pk = mppi.mpp_quantized_linear(
                    x, wq, sq, bq, bits=bits, packed_weights=pw_pk, prequantized_x=(xq, xm)
                )
                qref = mx.quantized_matmul(
                    x, wq, scales=sq, biases=bq, transpose=True, group_size=64, bits=bits, mode="affine"
                )
                mx.eval(out_64_in, out_128_in, out_128_pk, out_auto_pk, qref)
                for tag, cand in (("128_in", out_128_in), ("128_pk", out_128_pk), ("auto_pk", out_auto_pk)):
                    _assert_exact_finite_parity(cand, out_64_in, f"bits={bits} M={M} K={K} N={N} {tag}")
                cos = _cosine_sim(np.asarray(out_128_pk.astype(mx.float32)), np.asarray(qref.astype(mx.float32)))
                assert cos > 0.999, f"bits={bits} M={M} K={K} N={N}: cos={cos}"

    # 3. Active band16=True (band_tiles=8 on TN=128) non-multiple-of-1024 shape with device-space bias (N > 2048):
    #    K=5376, N=12352, M=1088 -> m_tiles=17 > 16, W4=35.6 MiB > 32 MiB, W8=67.5 MiB > 32 MiB, 12352 % 1024 == 64!
    K_b, N_b, M_b = 5376, 12352, 1088
    x_b = mx.array(rng.normal(scale=0.3, size=(M_b, K_b)).astype(np.float32), dtype=mx.bfloat16)
    xq_b, xm_b = mppi.quantize_activations_i8_k64(x_b)
    bias_b = mx.array(rng.normal(scale=0.05, size=(N_b,)).astype(np.float32), dtype=mx.bfloat16)
    mx.eval(x_b, xq_b, xm_b, bias_b)
    for bits in (8, 4):
        w_b = mx.array(rng.normal(scale=0.05, size=(N_b, K_b)).astype(np.float32), dtype=mx.bfloat16)
        wq_b, sq_b, bq_b = mx.quantize(w_b, group_size=64, bits=bits, mode="affine")
        pw_in_b = mppi.pack_affine_weights_for_mpp_i8(wq_b, sq_b, bq_b, bits=bits, include_packed=False)
        pw_pk_b = mppi.pack_affine_weights_for_mpp_i8(wq_b, sq_b, bq_b, bits=bits, include_packed=True)
        mx.eval(wq_b, sq_b, bq_b, pw_in_b[0], pw_in_b[1], pw_pk_b[0], pw_pk_b[1])

        ref_64 = mppi.mpp_quantized_linear(
            x_b, wq_b, sq_b, bq_b, bits=bits, bias=bias_b, packed_weights=pw_in_b, prequantized_x=(xq_b, xm_b), tile_mode="64x64"
        )
        out_in_128 = mppi.mpp_quantized_linear(
            x_b, wq_b, sq_b, bq_b, bits=bits, bias=bias_b, packed_weights=pw_in_b, prequantized_x=(xq_b, xm_b), tile_mode="64x128"
        )
        # Also explicitly exercise band16=True (band_tiles=8) on BOTH inline and packed 64x128 sg8 with device-space bias
        nt128 = (N_b + 127) // 128
        mt64 = (M_b + 63) // 64
        k_in_b16 = mppi._get_gemm_kernel(
            bits=bits, k=K_b, n=N_b, tm=64, tn=128, sgs=8, has_bias=True, out_dtype_name="bf16", inline_weight_unpack=True, use_band16=True
        )
        k_pk_b16 = mppi._get_gemm_kernel(
            bits=bits, k=K_b, n=N_b, tm=64, tn=128, sgs=8, has_bias=True, out_dtype_name="bf16", inline_weight_unpack=False, use_band16=True
        )
        out_in_b16 = k_in_b16(
            inputs=[xq_b, xm_b, mx.contiguous(wq_b), pw_in_b[1], bias_b],
            grid=(nt128 * 256, mt64, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(M_b, N_b)],
            output_dtypes=[mx.bfloat16],
        )[0]
        out_pk_b16 = k_pk_b16(
            inputs=[xq_b, xm_b, pw_pk_b[0], pw_pk_b[1], bias_b],
            grid=(nt128 * 256, mt64, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(M_b, N_b)],
            output_dtypes=[mx.bfloat16],
        )[0]
        mx.eval(ref_64, out_in_128, out_in_b16, out_pk_b16)
        _assert_exact_finite_parity(out_in_128, ref_64, f"band16_auto bits={bits} in128")
        _assert_exact_finite_parity(out_in_b16, ref_64, f"band16_explicit bits={bits} in128")
        _assert_exact_finite_parity(out_pk_b16, ref_64, f"band16_explicit bits={bits} pk128")


@_REQUIRES_APPLE10
def test_mpp_int8_64x128_zero_nan_and_3d_sentinels_hw() -> None:
    """Verify zero-input exactness, NaN/Inf row isolation, and 3D shape preservation across W8/W4 & bf16/f16."""
    mx.set_default_device(mx.gpu)
    rng = np.random.default_rng(99)
    K, N = 256, 320  # non-multiple of 128 on N (320 = 2 * 128 + 64)

    for bits in (8, 4):
        for dt in (mx.bfloat16, mx.float16):
            w = mx.array(rng.normal(scale=0.05, size=(N, K)).astype(np.float32), dtype=dt)
            wq, sq, bq = mx.quantize(w, group_size=64, bits=bits, mode="affine")
            pw_in = mppi.pack_affine_weights_for_mpp_i8(wq, sq, bq, bits=bits, include_packed=False)
            pw_pk = mppi.pack_affine_weights_for_mpp_i8(wq, sq, bq, bits=bits, include_packed=True)
            mx.eval(wq, sq, bq, pw_in[0], pw_in[1], pw_pk[0], pw_pk[1])

            # 1. Zero-input sentinel -> exact finite 0.0
            x_zero = mx.zeros((513, K), dtype=dt)
            for pw in (pw_in, pw_pk):
                y_z = mppi.mpp_quantized_linear(
                    x_zero, wq, sq, bq, bits=bits, out_dtype=dt, packed_weights=pw, tile_mode="64x128"
                )
                mx.eval(y_z)
                yz_np = np.asarray(y_z.astype(mx.float32))
                assert np.all(np.isfinite(yz_np)) and float(np.max(np.abs(yz_np))) == 0.0

            # 2. NaN / +Inf row-isolation sentinel: bad rows -> all NaN; sibling rows -> exact 0.0 diff vs 64x64
            x_np = rng.normal(scale=0.3, size=(513, K)).astype(np.float32)
            x_np[0, 17] = np.nan
            x_np[512, 199] = np.inf
            x_nf = mx.array(x_np, dtype=dt)
            mx.eval(x_nf)
            for pw in (pw_in, pw_pk):
                y_64 = mppi.mpp_quantized_linear(
                    x_nf, wq, sq, bq, bits=bits, out_dtype=dt, packed_weights=pw, tile_mode="64x64"
                )
                y_128 = mppi.mpp_quantized_linear(
                    x_nf, wq, sq, bq, bits=bits, out_dtype=dt, packed_weights=pw, tile_mode="64x128"
                )
                mx.eval(y_64, y_128)
                y64_np = np.asarray(y_64.astype(mx.float32))
                y128_np = np.asarray(y_128.astype(mx.float32))
                assert np.all(np.isnan(y128_np[0])), f"bits={bits} dt={dt}: row 0 NaN lost"
                assert np.all(np.isnan(y128_np[512])), f"bits={bits} dt={dt}: row 512 Inf->NaN lost"
                assert np.all(np.isfinite(y128_np[1:512]))
                assert float(np.max(np.abs(y128_np[1:512] - y64_np[1:512]))) == 0.0

            # 3. 3D (B, S, K) shape preservation across B=17, S=31 -> M=527 (non-multiple of 64)
            if dt == mx.bfloat16:
                x3 = mx.array(rng.normal(scale=0.3, size=(17, 31, K)).astype(np.float32), dtype=dt)
                y3_64 = mppi.mpp_quantized_linear(x3, wq, sq, bq, bits=bits, out_dtype=dt, packed_weights=pw_pk, tile_mode="64x64")
                y3_128 = mppi.mpp_quantized_linear(x3, wq, sq, bq, bits=bits, out_dtype=dt, packed_weights=pw_pk, tile_mode="64x128")
                mx.eval(y3_64, y3_128)
                assert y3_128.shape == (17, 31, N)
                _assert_exact_finite_parity(y3_128, y3_64, f"3d bits={bits} dt={dt}")


def run_paired_abba_benchmark(
    *,
    shapes: tuple[tuple[int, int], ...] = ((4096, 8192), (4096, 4096)),
    bits_list: tuple[int, ...] = (8, 4),
    ms: tuple[int, ...] = (1, 16, 64, 256, 512, 1024, 2048),
    cycles: int = 2,
) -> dict[str, Any]:
    """Run paired alternating ABBA timing on Apple10+ with verified rusage_v6 & swap receipts."""
    mx.set_default_device(mx.gpu)
    snap0 = _sample_host_mem()
    _gpu_dvfs_prewarm()
    rng = np.random.default_rng(20261219)
    rows: list[dict[str, Any]] = []

    for bits in bits_list:
        for K, N in shapes:
            w = mx.array(rng.normal(scale=0.05, size=(N, K)).astype(np.float32), dtype=mx.bfloat16)
            wq, sq, bq = mx.quantize(w, group_size=64, bits=bits, mode="affine")
            pw_in = mppi.pack_affine_weights_for_mpp_i8(wq, sq, bq, bits=bits, include_packed=False)
            pw_pk = mppi.pack_affine_weights_for_mpp_i8(wq, sq, bq, bits=bits, include_packed=True)
            mx.eval(wq, sq, bq, pw_in[0], pw_in[1], pw_pk[0], pw_pk[1])

            for M in ms:
                x = mx.array(rng.normal(scale=0.3, size=(M, K)).astype(np.float32), dtype=mx.bfloat16)
                mx.eval(x)

                arms: list[tuple[str, Any]] = [
                    (
                        f"mlx_q{bits}_g64",
                        lambda _x=x, _wq=wq, _sq=sq, _bq=bq, _b=bits: mx.quantized_matmul(
                            _x, _wq, scales=_sq, biases=_bq, transpose=True, group_size=64, bits=_b, mode="affine"
                        ),
                    ),
                    (
                        "in_64x64_sg4",
                        lambda _x=x, _wq=wq, _sq=sq, _bq=bq, _b=bits, _pw=pw_in: mppi.mpp_quantized_linear(
                            _x, _wq, _sq, _bq, bits=_b, packed_weights=_pw, tile_mode="64x64"
                        ),
                    ),
                    (
                        "in_64x128_sg8",
                        lambda _x=x, _wq=wq, _sq=sq, _bq=bq, _b=bits, _pw=pw_in: mppi.mpp_quantized_linear(
                            _x, _wq, _sq, _bq, bits=_b, packed_weights=_pw, tile_mode="64x128"
                        ),
                    ),
                    (
                        "pk_64x64_sg4",
                        lambda _x=x, _wq=wq, _sq=sq, _bq=bq, _b=bits, _pw=pw_pk: mppi.mpp_quantized_linear(
                            _x, _wq, _sq, _bq, bits=_b, packed_weights=_pw, tile_mode="64x64"
                        ),
                    ),
                    (
                        "pk_64x128_sg8",
                        lambda _x=x, _wq=wq, _sq=sq, _bq=bq, _b=bits, _pw=pw_pk: mppi.mpp_quantized_linear(
                            _x, _wq, _sq, _bq, bits=_b, packed_weights=_pw, tile_mode="64x128"
                        ),
                    ),
                ]

                # Exact finite parity check inside the same harness before timing
                ref_64 = arms[1][1]()
                cand_in128 = arms[2][1]()
                cand_pk128 = arms[4][1]()
                mx.eval(ref_64, cand_in128, cand_pk128)
                _assert_exact_finite_parity(cand_in128, ref_64, f"bench bits={bits} M={M} K={K} N={N} in128")
                _assert_exact_finite_parity(cand_pk128, ref_64, f"bench bits={bits} M={M} K={K} N={N} pk128")

                chain_ops = 32 if M <= 64 else 16
                for _, fn in arms:
                    mx.eval(*[fn() for _ in range(4)])

                legs: dict[str, list[float]] = {nm: [] for nm, _ in arms}
                fwd = list(range(len(arms)))
                rev = list(reversed(fwd))
                for cyc in range(cycles):
                    order = (fwd + rev) if (cyc % 2 == 0) else (rev + fwd)
                    for idx in order:
                        nm, fn = arms[idx]
                        t0 = time.perf_counter()
                        mx.eval(*[fn() for _ in range(chain_ops)])
                        legs[nm].append((time.perf_counter() - t0) * 1e3 / chain_ops)

                med = {nm: median(vals) for nm, vals in legs.items()}
                flops = 2.0 * M * N * K
                tf = {nm: round((flops / (ms_v * 1e-3)) * 1e-12, 3) for nm, ms_v in med.items()}
                q_key = f"mlx_q{bits}_g64"
                rec = {
                    "bits": bits,
                    "K": K,
                    "N": N,
                    "M_requested": M,
                    "M_active": M,
                    "chain_ops": chain_ops,
                    "parity_max_diff_in128": 0.0,
                    "parity_max_diff_pk128": 0.0,
                    "auto_tile_inline": list(mppi.select_mpp_int8_tile(M, K, N, bits=bits, inline_weight_unpack=True)),
                    "auto_tile_packed": list(mppi.select_mpp_int8_tile(M, K, N, bits=bits, inline_weight_unpack=False)),
                    "p50_ms": {nm: round(v, 4) for nm, v in med.items()},
                    "tflops": tf,
                    "speedup_in128_over_in64": round(med["in_64x64_sg4"] / med["in_64x128_sg8"], 4),
                    "speedup_pk128_over_pk64": round(med["pk_64x64_sg4"] / med["pk_64x128_sg8"], 4),
                    "speedup_in64_over_mlx": round(med[q_key] / med["in_64x64_sg4"], 4),
                    "speedup_in128_over_mlx": round(med[q_key] / med["in_64x128_sg8"], 4),
                    "speedup_pk128_over_mlx": round(med[q_key] / med["pk_64x128_sg8"], 4),
                    "legs_ms": {nm: [round(x_v, 4) for x_v in vals] for nm, vals in legs.items()},
                }
                rows.append(rec)

    snap1 = _sample_host_mem()
    peak_bytes = max(snap0["peak_phys_footprint_bytes"], snap1["peak_phys_footprint_bytes"])
    return {
        "device_name": str(mx.device_info().get("device_name", "unknown")),
        "os_version": platform.mac_ver()[0],
        "mlx_version": mx.__version__,
        "validity": {
            "swap_used_before_mib": snap0["swap_used_mib"],
            "swap_used_after_mib": snap1["swap_used_mib"],
            "swap_delta_mib": round(snap1["swap_used_mib"] - snap0["swap_used_mib"], 3),
            "vm_swapouts_before": snap0["vm_swapouts"],
            "vm_swapouts_after": snap1["vm_swapouts"],
            "vm_swapouts_delta": snap1["vm_swapouts"] - snap0["vm_swapouts"],
            "phys_footprint_after_mib": round(snap1["phys_footprint_bytes"] / (1024.0 * 1024.0), 3)
            if snap1["phys_footprint_bytes"] >= 0
            else -1.0,
            "lifetime_max_phys_footprint_mib": round(snap1["lifetime_max_phys_footprint_bytes"] / (1024.0 * 1024.0), 3)
            if snap1["lifetime_max_phys_footprint_bytes"] >= 0
            else -1.0,
            "peak_phys_footprint_bytes": peak_bytes,
            "peak_phys_footprint_mib": round(peak_bytes / (1024.0 * 1024.0), 3) if peak_bytes >= 0 else -1.0,
            "memory_buckets": _evaluate_memory_buckets(peak_bytes),
        },
        "rows": rows,
    }


@_REQUIRES_APPLE10
def test_mpp_int8_64x128_packed_abba_win_hw() -> None:
    """Smoke-check paired ABBA harness, exact parity, routing, and rusage_v6 telemetry.

    Strict speedup (`>= 1.05x`) and quiet-host swapout (`vm_swapouts_delta == 0`) assertions are
    gated on `FAST_SILICON_STRICT_ABBA=1` (or `--bench` under `--profile bench`) so unquiesced
    `--profile gpu` test runs do not flake.
    """
    rep = run_paired_abba_benchmark(
        shapes=((4096, 8192),),
        bits_list=(8,),
        ms=(512, 1024),
        cycles=2,
    )
    v = rep["validity"]
    assert v["swap_used_before_mib"] >= 0.0 and v["swap_used_after_mib"] >= 0.0
    assert v["vm_swapouts_before"] >= 0 and v["vm_swapouts_after"] >= 0
    assert v["peak_phys_footprint_bytes"] > 0
    strict_abba = os.environ.get("FAST_SILICON_STRICT_ABBA", "").strip().lower() in ("1", "true", "yes", "on")
    if strict_abba:
        assert v["swap_delta_mib"] <= 0.0
        assert v["vm_swapouts_delta"] == 0
    for row in rep["rows"]:
        assert row["parity_max_diff_in128"] == 0.0
        assert row["parity_max_diff_pk128"] == 0.0
        assert row["auto_tile_packed"] == [64, 128, 8]
        assert row["auto_tile_inline"] == [64, 64, 4]
        for arm_ms in row["p50_ms"].values():
            assert np.isfinite(arm_ms) and arm_ms > 0.0
        if strict_abba:
            assert row["speedup_pk128_over_pk64"] >= 1.05, (
                f"Expected packed 64x128 sg8 win at M={row['M_active']}, got {row['speedup_pk128_over_pk64']}x"
            )


def _print_table(report: dict[str, Any]) -> None:
    v = report["validity"]
    mb = v["memory_buckets"]
    print(
        f"Device: {report['device_name']} | macOS {report['os_version']} | MLX {report['mlx_version']}\n"
        f"Validity: swap_before={v['swap_used_before_mib']:.3f} -> after={v['swap_used_after_mib']:.3f} MiB "
        f"(delta={v['swap_delta_mib']:+.3f} MiB), vm_swapouts={v['vm_swapouts_before']}->{v['vm_swapouts_after']} "
        f"(delta={v['vm_swapouts_delta']}), phys_after={v['phys_footprint_after_mib']:.1f} MiB, "
        f"lifetime_max_phys={v['lifetime_max_phys_footprint_mib']:.1f} MiB "
        f"({mb['peak_gb_decimal']:.3f} GB decimal / {mb['peak_gib_binary']:.3f} GiB binary) | "
        f"smallest_fit: 80%={mb['smallest_fitting_bucket_gb_80']}GB, binding_78%={mb['smallest_fitting_bucket_gb_binding_78']}GB"
    )
    print(
        "bits |  K   x  N   |    M | ch | mlx_q  | in64   | in128  | in128/64 | pk64   | pk128  | pk128/64 | pk128/mlx | in64/mlx | pk128_TF"
    )
    print("-" * 138)
    for r in report["rows"]:
        qk = f"mlx_q{r['bits']}_g64"
        p = r["p50_ms"]
        print(
            f"W{r['bits']}A8 | {r['K']:4d}x{r['N']:5d} | {r['M_active']:4d} | {r['chain_ops']:2d} | "
            f"{p[qk]:6.3f} | {p['in_64x64_sg4']:6.3f} | {p['in_64x128_sg8']:6.3f} | {r['speedup_in128_over_in64']:7.3f}x | "
            f"{p['pk_64x64_sg4']:6.3f} | {p['pk_64x128_sg8']:6.3f} | {r['speedup_pk128_over_pk64']:7.3f}x | "
            f"{r['speedup_pk128_over_mlx']:8.3f}x | {r['speedup_in64_over_mlx']:7.3f}x | {r['tflops']['pk_64x128_sg8']:6.2f}TF"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", action="store_true", help="Run full paired ABBA benchmark table.")
    ap.add_argument("--json-out", type=str, default="", help="Optional JSON receipt output path.")
    args = ap.parse_args()
    if not supports_apple10_nax():
        raise SystemExit("Apple10+ NAX not available on this host")
    if args.bench:
        rep = run_paired_abba_benchmark()
        _print_table(rep)
        v = rep["validity"]
        assert v["swap_used_before_mib"] >= 0.0 and v["swap_used_after_mib"] >= 0.0
        assert v["vm_swapouts_before"] >= 0 and v["vm_swapouts_after"] >= 0
        assert v["peak_phys_footprint_bytes"] > 0
        if args.json_out:
            with open(args.json_out, "w", encoding="utf-8") as fh:
                json.dump(rep, fh, indent=2)
            print(f"Wrote JSON receipt to {args.json_out}")


if __name__ == "__main__":
    main()
