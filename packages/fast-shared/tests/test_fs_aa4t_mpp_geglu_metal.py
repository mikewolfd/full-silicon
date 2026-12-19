"""Metal GPU parity and adversarial-control tests for fs-aa4t `mpp_fused_geglu_bf16`."""

from __future__ import annotations

import os

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from fast_shared import metal_mpp_bf16 as mppb  # noqa: E402
from fast_shared.hw_check import supports_metal4_bf16  # noqa: E402

_CPU_ONLY = os.environ.get("FAST_SILICON_CPU_ONLY", "").strip().lower() in ("1", "true", "yes")
_SKIP_GPU = pytest.mark.skipif(
    _CPU_ONLY or not supports_metal4_bf16(),
    reason="Requires live Apple Silicon GPU with Metal 4 BF16 MPP support",
)


def _fp32_geglu_ref_bf16(x: mx.array, wg: mx.array, wu: mx.array) -> mx.array:
    g = x.astype(mx.float32) @ wg.astype(mx.float32).T
    u = x.astype(mx.float32) @ wu.astype(mx.float32).T
    t = mx.tanh(0.7978845608 * g * (1.0 + 0.044715 * g * g))
    return (0.5 * g * (1.0 + t) * u).astype(mx.bfloat16)


@_SKIP_GPU
@pytest.mark.parametrize(
    "shape",
    [
        (32, 32, 32),  # tiny <= 4 KiB buffers (tests constant-buffer promotion safety)
        (1, 64, 64),
        (16, 64, 128),
        (31, 64, 96),
        (64, 128, 256),
        (70, 128, 160),  # non-64-divisible H=160 (exercises 64x32) + tail M=70
        (195, 256, 512),  # non-divisible M=195 + 64x64 on Apple10 / 64x32 on Apple9
    ],
)
def test_mpp_fused_geglu_bf16_gpu_parity(shape: tuple[int, int, int]) -> None:
    M, K, H = shape
    rng = np.random.default_rng(1000 + M + H)
    x = mx.array(rng.normal(scale=0.3, size=(M, K)).astype(np.float32), dtype=mx.bfloat16)
    wg = mx.array(rng.normal(scale=0.15, size=(H, K)).astype(np.float32), dtype=mx.bfloat16)
    wu = mx.array(rng.normal(scale=0.15, size=(H, K)).astype(np.float32), dtype=mx.bfloat16)
    mx.eval(x, wg, wu)

    out = mppb.mpp_fused_geglu_bf16(x, wg, wu, min_m=1)
    ref = _fp32_geglu_ref_bf16(x, wg, wu)
    mx.eval(out, ref)

    assert out.shape == (M, H)
    assert out.dtype == mx.bfloat16
    out_f = np.asarray(out.astype(mx.float32))
    ref_f = np.asarray(ref.astype(mx.float32))
    np.testing.assert_allclose(out_f, ref_f, rtol=2e-2, atol=2e-2)


@_SKIP_GPU
def test_mpp_fused_geglu_bf16_all_tiles_and_swap2d_exact_parity_gpu() -> None:
    """Verify 32x32, 64x32, 64x64 with swap_2d=False and swap_2d=True produce bit-identical BF16 output."""
    rng = np.random.default_rng(2026)
    M, K, H = 135, 128, 256
    x = mx.array(rng.normal(scale=0.35, size=(M, K)).astype(np.float32), dtype=mx.bfloat16)
    wg = mx.array(rng.normal(scale=0.15, size=(H, K)).astype(np.float32), dtype=mx.bfloat16)
    wu = mx.array(rng.normal(scale=0.15, size=(H, K)).astype(np.float32), dtype=mx.bfloat16)
    mx.eval(x, wg, wu)

    outputs: list[tuple[str, np.ndarray]] = []
    for tm, tn in ((32, 32), (64, 32), (64, 64)):
        pad_m = (tm - (M % tm)) % tm
        a_in = mx.contiguous(mx.pad(x, [(0, pad_m), (0, 0)])) if pad_m else x
        mp = M + pad_m
        m_tiles = mp // tm
        n_tiles = H // tn
        for swap_2d in (False, True):
            kern = mppb.make_mpp_bf16_geglu_kernel(tm, tn, swap_2d=swap_2d)
            grid = (m_tiles * 128, n_tiles, 1) if swap_2d else (n_tiles * 128, m_tiles, 1)
            y = kern(
                inputs=[a_in, wg, wu],
                output_shapes=[(mp, H)],
                output_dtypes=[mx.bfloat16],
                grid=grid,
                threadgroup=(128, 1, 1),
            )[0]
            if pad_m:
                y = y[:M]
            mx.eval(y)
            outputs.append((f"{tm}x{tn}_sw{int(swap_2d)}", np.asarray(y.view(mx.uint16))))

    ref_name, ref_u16 = outputs[0]
    for name, u16 in outputs[1:]:
        assert np.array_equal(u16, ref_u16), f"Bit mismatch between {name} and {ref_name}"


@_SKIP_GPU
def test_mpp_fused_geglu_bf16_adversarial_inputs_gpu() -> None:
    """Negative/adversarial control: NaN propagation, subnormals, large finite values, +/-0, and +/-inf."""
    rng = np.random.default_rng(99)
    M, K, H = 64, 64, 64
    a_np = np.zeros((M, K), dtype=np.float32)
    a_np[0, 0] = np.nan
    a_np[1, :4] = [1e-38, -1e-38, 1e-40, -1e-40]
    a_np[2, :8] = [100.0, -100.0, 1e4, -1e4, 1e10, -1e10, 1e20, -1e20]
    a_np[3, :2] = [0.0, -0.0]
    a_np[4, 0] = np.inf
    a_np[5, 0] = -np.inf
    a_np[6:] = rng.normal(scale=1.5, size=(58, K)).astype(np.float32)

    wg_np = np.eye(H, K, dtype=np.float32)
    wu_np = np.eye(H, K, dtype=np.float32)

    x = mx.array(a_np, dtype=mx.bfloat16)
    wg = mx.array(wg_np, dtype=mx.bfloat16)
    wu = mx.array(wu_np, dtype=mx.bfloat16)
    mx.eval(x, wg, wu)

    out = mppb.mpp_fused_geglu_bf16(x, wg, wu, min_m=1)
    mx.eval(out)
    out_f = np.asarray(out.astype(mx.float32))

    # Row 0: NaN must propagate (never silently zeroed)
    assert np.isnan(out_f[0, 0])
    # Row 1: subnormals stay finite (no NaN/inf blowup)
    assert np.all(np.isfinite(out_f[1, :4]))
    # Row 2: large positive finite and large negative -> exact 0.0
    assert np.isfinite(out_f[2, 0]) and out_f[2, 0] > 9000.0
    assert out_f[2, 1] == 0.0 and out_f[2, 3] == 0.0 and out_f[2, 5] == 0.0 and out_f[2, 7] == 0.0
    # Row 3: +/-0 -> exact 0.0
    assert out_f[3, 0] == 0.0 and out_f[3, 1] == 0.0
    # Row 4: +inf -> +inf (exact GeGLU(+inf, +inf) = +inf)
    assert np.isposinf(out_f[4, 0])
    # Row 5: -inf -> NaN (0.5 * (-inf) * 0 = NaN, matching exact GeGLU)
    assert np.isnan(out_f[5, 0])
