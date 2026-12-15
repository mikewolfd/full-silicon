"""Apple Silicon Metal GPU parity tests for `fast_shared.xort3_metal` and `xort2` `R_tile=4` (`fs-wg5y`).

Covers:
  - `qmm_xort3` & `qmm_xor_trellis` (`L in {12, 14}`) BF16 & FP16 parity across
    `M in {1, 2, 4, 7, 8, 12, 16}` including `<= 4 KiB` constant-promoted `x` (`K <= 2048`)
    and unaligned `K=192`.
  - `dequantize_xort3_metal` bit-exact parity vs `dequantize_xort3_g128_np`.
  - `viterbi_encode_xort3_gpu` and `quantize_xort3_weights(..., H=H)` GPU `Block-LDLQ(128)`
    parity vs CPU reference.
"""

from __future__ import annotations

from collections.abc import Iterator
import os

import mlx.core as mx
import numpy as np
import pytest

from fast_shared.xor_trellis_metal import (
    dequantize_xor_trellis_np,
    pack_xort_g128_np,
    qmm_xor_trellis,
)
from fast_shared.xort3_metal import (
    dequantize_xort3_g128_np,
    dequantize_xort3_metal,
    pack_xort3_g128_np,
    qmm_xort3,
    quantize_xort3_weights,
    viterbi_encode_xort3_gpu,
    viterbi_encode_xort3_np,
)


def _gpu_available() -> bool:
    val = os.environ.get("FAST_SILICON_CPU_ONLY", "").strip().lower()
    if val in ("1", "true", "yes", "on"):
        return False
    return bool(mx.metal.is_available())


pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not _gpu_available(), reason="Apple Silicon Metal GPU unavailable"),
]


@pytest.fixture(autouse=True)
def _use_gpu_device() -> Iterator[None]:
    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


@pytest.mark.parametrize("K", [128, 512, 2048])
@pytest.mark.parametrize("dt_name,dt", [("bf16", mx.bfloat16), ("fp16", mx.float16)])
def test_qmm_xort3_and_xort2_rtile4_gpu_parity_all_m_and_const_x(
    K: int, dt_name: str, dt: mx.Dtype
) -> None:
    """Verify <= 2e-3 max abs err across M in {1, 2, 4, 7, 8, 12, 16} including <= 4 KiB constant x."""
    rng = np.random.default_rng(1000 + K + (0 if dt_name == "bf16" else 7))
    N = 64
    n_g128 = K // 128
    # Scale weights & activations so output magnitude is ~O(0.05..0.2), exercising tight <= 2e-3 BF16 tolerance
    sc_scale = 0.008 / float(np.sqrt(n_g128))
    sc = rng.uniform(0.3 * sc_scale, sc_scale, size=(N, n_g128)).astype(np.float16)

    c3 = rng.integers(0, 8, size=(N, n_g128, 128), dtype=np.uint8)
    b3 = rng.integers(0, 1024, size=(N, n_g128), dtype=np.uint32)
    pk3_np, mt3_np = pack_xort3_g128_np(c3, b3, sc)
    w3_ref = dequantize_xort3_g128_np(pk3_np, mt3_np, K=K)
    pk3_mx, mt3_mx = mx.array(pk3_np), mx.array(mt3_np)

    c2 = rng.integers(0, 4, size=(N, n_g128, 128), dtype=np.uint8)
    b2_14 = rng.integers(0, 4096, size=(N, n_g128), dtype=np.uint32)
    b2_12 = rng.integers(0, 1024, size=(N, n_g128), dtype=np.uint32)
    pk2_14_np, mt2_14_np = pack_xort_g128_np(c2, b2_14, sc, L=14)
    pk2_12_np, mt2_12_np = pack_xort_g128_np(c2, b2_12, sc, L=12)
    w2_14_ref = dequantize_xor_trellis_np(pk2_14_np, mt2_14_np, K=K, L=14)
    w2_12_ref = dequantize_xor_trellis_np(pk2_12_np, mt2_12_np, K=K, L=12)
    pk2_14_mx, mt2_14_mx = mx.array(pk2_14_np), mx.array(mt2_14_np)
    pk2_12_mx, mt2_12_mx = mx.array(pk2_12_np), mx.array(mt2_12_np)
    mx.eval(pk3_mx, mt3_mx, pk2_14_mx, mt2_14_mx, pk2_12_mx, mt2_12_mx)

    for M in (1, 2, 3, 4, 7, 8, 12, 15, 16):
        x_mx = mx.array((rng.standard_normal((M, K)) * 0.15).astype(np.float32), dtype=dt)
        mx.eval(x_mx)
        x_ref = np.asarray(x_mx.astype(mx.float32), dtype=np.float32)

        y3 = qmm_xort3(x_mx, pk3_mx, mt3_mx, K=K)
        y2_14 = qmm_xor_trellis(x_mx, pk2_14_mx, mt2_14_mx, K=K, L=14, lut_mode="auto")
        y2_12 = qmm_xor_trellis(x_mx, pk2_12_mx, mt2_12_mx, K=K, L=12, lut_mode="auto")
        mx.eval(y3, y2_14, y2_12)

        assert y3.shape == (M, N) and y3.dtype == dt
        err3 = float(np.max(np.abs(np.asarray(y3.astype(mx.float32)) - x_ref @ w3_ref.T)))
        err2_14 = float(np.max(np.abs(np.asarray(y2_14.astype(mx.float32)) - x_ref @ w2_14_ref.T)))
        err2_12 = float(np.max(np.abs(np.asarray(y2_12.astype(mx.float32)) - x_ref @ w2_12_ref.T)))
        assert err3 <= 2e-3, f"xort3 K={K} M={M} dt={dt_name} err={err3:.6f}"
        assert err2_14 <= 2e-3, f"xort2 L=14 K={K} M={M} dt={dt_name} err={err2_14:.6f}"
        assert err2_12 <= 2e-3, f"xort2 L=12 K={K} M={M} dt={dt_name} err={err2_12:.6f}"


def test_dequantize_xort3_metal_and_unaligned_k_gpu() -> None:
    rng = np.random.default_rng(31415)
    for prefix, K in [((32,), 256), ((2, 17), 192), ((7,), 131)]:
        n_g128 = (K + 127) // 128
        codes = rng.integers(0, 8, size=(*prefix, n_g128, 128), dtype=np.uint8)
        bnd = rng.integers(0, 1024, size=(*prefix, n_g128), dtype=np.uint32)
        sc = rng.uniform(-0.2, 0.2, size=(*prefix, n_g128)).astype(np.float16)
        pk_np, mt_np = pack_xort3_g128_np(codes, bnd, sc)
        ref = dequantize_xort3_g128_np(pk_np, mt_np, K=K)

        pk_mx, mt_mx = mx.array(pk_np), mx.array(mt_np)
        for dt in (mx.float32, mx.bfloat16, mx.float16):
            got = dequantize_xort3_metal(pk_mx, mt_mx, K=K, dtype=dt)
            mx.eval(got)
            expected = np.asarray(mx.array(ref, dtype=dt).astype(mx.float32))
            np.testing.assert_array_equal(np.asarray(got.astype(mx.float32)), expected)

        # Unaligned & aligned K qmm_xort3 smoke (BF16 output has 7-bit mantissa -> <= 1 ULP + 2e-3)
        if len(prefix) == 1:
            x_mx = mx.array((rng.standard_normal((5, K)) * 0.05).astype(np.float32), dtype=mx.bfloat16)
            y = qmm_xort3(x_mx, pk_mx, mt_mx, K=K)
            mx.eval(y)
            x_ref = np.asarray(x_mx.astype(mx.float32))
            ref_y = x_ref @ ref.T
            got_y = np.asarray(y.astype(mx.float32))
            np.testing.assert_allclose(got_y, ref_y, rtol=1.5e-2, atol=2e-3)


def test_viterbi_and_block_ldlq_gpu_parity_vs_cpu() -> None:
    rng = np.random.default_rng(27182)
    # 1. GPU Viterbi vs CPU FP64 Viterbi parity
    w_blks = rng.standard_normal((16, 128)).astype(np.float32) * 2.5
    om = rng.uniform(0.2, 5.0, size=(16, 128)).astype(np.float32)
    rec_g_mx, cod_g_mx, bnd_g_mx = viterbi_encode_xort3_gpu(w_blks, om, normalize_omega=True)
    mx.eval(rec_g_mx, cod_g_mx, bnd_g_mx)
    rec_g = np.asarray(rec_g_mx, dtype=np.float32)
    cod_g = np.asarray(cod_g_mx, dtype=np.uint8)
    bnd_g = np.asarray(bnd_g_mx, dtype=np.uint32)

    rec_c, _, _ = viterbi_encode_xort3_np(w_blks, om, normalize_omega=True)
    mse_g = float(np.mean(om * (rec_g - w_blks) ** 2))
    mse_c = float(np.mean(om * (rec_c - w_blks) ** 2))
    assert mse_g <= mse_c * 1.005 + 1e-5, f"GPU Viterbi MSE {mse_g} > CPU {mse_c}"

    # Bit-exact pack -> dequant roundtrip of GPU Viterbi output
    pk_v, mt_v = pack_xort3_g128_np(cod_g[:, None, :], bnd_g[:, None], np.ones((16, 1), dtype=np.float16))
    deq_v = dequantize_xort3_g128_np(pk_v, mt_v, K=128)
    assert float(np.max(np.abs(deq_v - rec_g))) == 0.0

    # 2. GPU Block-LDLQ(128) parity vs CPU and SNR win over diagonal
    N, K = 16, 256
    z = rng.standard_normal((1024, 32)).astype(np.float64)
    mix = rng.standard_normal((32, K)).astype(np.float64)
    X = z @ mix + 0.05 * rng.standard_normal((1024, K)).astype(np.float64)
    H = (X.T @ X) / float(X.shape[0])
    h_diag = np.diag(H).astype(np.float32)
    W = (rng.standard_normal((N, K)) * 0.08).astype(np.float32)

    pk_d, mt_d = quantize_xort3_weights(W, h_diag=h_diag, n_alpha=2)
    pk_l, mt_l = quantize_xort3_weights(W, H=H, damp_frac=0.05, n_alpha=2)
    mx.eval(pk_d, mt_d, pk_l, mt_l)

    w_d = dequantize_xort3_g128_np(np.asarray(pk_d), np.asarray(mt_d), K=K).astype(np.float64)
    w_l = dequantize_xort3_g128_np(np.asarray(pk_l), np.asarray(mt_l), K=K).astype(np.float64)
    loss_d = float(np.sum(((W - w_d) @ H) * (W - w_d)))
    loss_l = float(np.sum(((W - w_l) @ H) * (W - w_l)))
    assert loss_l < loss_d * 0.80, f"GPU Block-LDLQ failed to beat diag: {loss_l} vs {loss_d}"

    # Verify GPU Block-LDLQ closely matches CPU Block-LDLQ loss
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        pk_lc, mt_lc = quantize_xort3_weights(W, H=H, damp_frac=0.05, n_alpha=2)
        mx.eval(pk_lc, mt_lc)
    finally:
        mx.set_default_device(prev)
    w_lc = dequantize_xort3_g128_np(np.asarray(pk_lc), np.asarray(mt_lc), K=K).astype(np.float64)
    loss_lc = float(np.sum(((W - w_lc) @ H) * (W - w_lc)))
    assert abs(loss_l - loss_lc) / max(loss_lc, 1e-12) < 0.02, (
        f"GPU vs CPU Block-LDLQ loss diverged: gpu={loss_l} cpu={loss_lc}"
    )

    # 3. Fail-closed GPU Viterbi input validation (non-finite w / negative omega)
    w_bad = w_blks.copy()
    w_bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        viterbi_encode_xort3_gpu(w_bad, om)
    om_bad = om.copy()
    om_bad[0, 0] = -1.0
    with pytest.raises(ValueError, match="non-negative"):
        viterbi_encode_xort3_gpu(w_blks, om_bad)


def test_gpu_edge_shapes_inactive_klanes_l16_and_half2_widen_safety() -> None:
    """Exercise tail N, trailing inactive K-lanes (n_g128 % 4 != 0), device x > 4 KiB, M=0/1/2/3/15/16, L=16, 1D/3D/strided x, and half2 horizontal-add widening."""
    rng = np.random.default_rng(9001)

    # 1. Tail N in {1, 17, 33} x K in {128, 640, 2560} (n_g128 = 1, 5, 20; K=2560 forces device x > 4 KiB)
    for N, K in ((1, 128), (17, 640), (33, 2560)):
        n_g128 = K // 128
        sc_scale = 0.008 / float(np.sqrt(n_g128))
        sc = rng.uniform(0.3 * sc_scale, sc_scale, size=(N, n_g128)).astype(np.float16)
        c3 = rng.integers(0, 8, size=(N, n_g128, 128), dtype=np.uint8)
        b3 = rng.integers(0, 1024, size=(N, n_g128), dtype=np.uint32)
        pk3_np, mt3_np = pack_xort3_g128_np(c3, b3, sc)
        w3_ref = dequantize_xort3_g128_np(pk3_np, mt3_np, K=K)
        pk3_mx, mt3_mx = mx.array(pk3_np), mx.array(mt3_np)

        c2 = rng.integers(0, 4, size=(N, n_g128, 128), dtype=np.uint8)
        b2_14 = rng.integers(0, 4096, size=(N, n_g128), dtype=np.uint32)
        b2_16 = rng.integers(0, 16384, size=(N, n_g128), dtype=np.uint32)
        pk2_14_np, mt2_14_np = pack_xort_g128_np(c2, b2_14, sc, L=14)
        pk2_16_np, mt2_16_np = pack_xort_g128_np(c2, b2_16, sc, L=16)
        w2_14_ref = dequantize_xor_trellis_np(pk2_14_np, mt2_14_np, K=K, L=14)
        w2_16_ref = dequantize_xor_trellis_np(pk2_16_np, mt2_16_np, K=K, L=16)
        pk2_14_mx, mt2_14_mx = mx.array(pk2_14_np), mx.array(mt2_14_np)
        pk2_16_mx, mt2_16_mx = mx.array(pk2_16_np), mx.array(mt2_16_np)
        mx.eval(pk3_mx, mt3_mx, pk2_14_mx, mt2_14_mx, pk2_16_mx, mt2_16_mx)

        for M in (0, 1, 2, 3, 7, 15, 16):
            x_mx = mx.array((rng.standard_normal((M, K)) * 0.15).astype(np.float32), dtype=mx.bfloat16)
            mx.eval(x_mx)
            y3 = qmm_xort3(x_mx, pk3_mx, mt3_mx, K=K)
            y2_14 = qmm_xor_trellis(x_mx, pk2_14_mx, mt2_14_mx, K=K, L=14, lut_mode="auto")
            y2_16 = qmm_xor_trellis(x_mx, pk2_16_mx, mt2_16_mx, K=K, L=16, lut_mode="auto")
            mx.eval(y3, y2_14, y2_16)
            assert y3.shape == (M, N) and y2_14.shape == (M, N) and y2_16.shape == (M, N)
            if M > 0:
                x_ref = np.asarray(x_mx.astype(mx.float32), dtype=np.float32)
                assert float(np.max(np.abs(np.asarray(y3.astype(mx.float32)) - x_ref @ w3_ref.T))) <= 2e-3
                assert float(np.max(np.abs(np.asarray(y2_14.astype(mx.float32)) - x_ref @ w2_14_ref.T))) <= 2e-3
                assert float(np.max(np.abs(np.asarray(y2_16.astype(mx.float32)) - x_ref @ w2_16_ref.T))) <= 2e-3

        # 1D, 3D, and non-contiguous strided x
        x_1d = mx.array((rng.standard_normal((K,)) * 0.15).astype(np.float32), dtype=mx.bfloat16)
        x_3d = mx.array((rng.standard_normal((2, 3, K)) * 0.15).astype(np.float32), dtype=mx.float16)
        x_wide = mx.array((rng.standard_normal((4, K * 2)) * 0.15).astype(np.float32), dtype=mx.bfloat16)
        x_nc = x_wide[:, ::2]  # non-contiguous stride=2
        y_1d = qmm_xort3(x_1d, pk3_mx, mt3_mx, K=K)
        y_3d = qmm_xort3(x_3d, pk3_mx, mt3_mx, K=K)
        y_nc = qmm_xort3(x_nc, pk3_mx, mt3_mx, K=K)
        y2_nc = qmm_xor_trellis(x_nc, pk2_14_mx, mt2_14_mx, K=K, L=14, lut_mode="auto")
        mx.eval(y_1d, y_3d, y_nc, y2_nc)
        assert y_1d.shape == (N,) and y_3d.shape == (2, 3, N) and y_nc.shape == (4, N)
        x_nc_ref = np.asarray(x_nc.astype(mx.float32), dtype=np.float32)
        assert float(np.max(np.abs(np.asarray(y_nc.astype(mx.float32)) - x_nc_ref @ w3_ref.T))) <= 2e-3
        assert float(np.max(np.abs(np.asarray(y2_nc.astype(mx.float32)) - x_nc_ref @ w2_14_ref.T))) <= 2e-3

    # 2. Half2 horizontal-add widening check: individual dh0.x, dh0.y ~ 40,000 (< 65504) whose
    #    sum (~80,000) would overflow half if added before widening to float!
    #    Use a constant positive decoded pattern (codes chosen via Viterbi targeting +8.0 everywhere)
    w_pos = np.full((2, 128), 8.0, dtype=np.float32)
    rec_p, cod_p, bnd_p = viterbi_encode_xort3_np(w_pos, normalize_omega=False)
    sc_tiny = np.full((2, 1), 1e-4, dtype=np.float16)
    pk_p, mt_p = pack_xort3_g128_np(cod_p[:, None, :], bnd_p[:, None], sc_tiny)
    w_p_ref = dequantize_xort3_g128_np(pk_p, mt_p, K=128)
    # 16 terms per lane of dh0.x/dh0.y, each ~8 * 300 = 2400 -> dh0.x ~ 38400 (< 65504),
    # dh0.x + dh0.y ~ 76800 (> 65504 -> would be +inf in half, finite ~76800 in float!)
    x_big = mx.full((4, 128), 300.0, dtype=mx.bfloat16)
    pk_p_mx, mt_p_mx = mx.array(pk_p), mx.array(mt_p)
    for M_big in (1, 2, 4):
        yb = qmm_xort3(x_big[:M_big], pk_p_mx, mt_p_mx, K=128)
        mx.eval(yb)
        yb_np = np.asarray(yb.astype(mx.float32), dtype=np.float32)
        ref_b = np.asarray(x_big[:M_big].astype(mx.float32)) @ w_p_ref.T
        assert np.all(np.isfinite(yb_np)), f"half2 horizontal add overflowed at M={M_big}: {yb_np}"
        np.testing.assert_allclose(yb_np, ref_b, rtol=2e-2, atol=0.5)
