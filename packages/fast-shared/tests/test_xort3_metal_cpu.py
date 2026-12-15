"""100% CPU-only unit tests for `fast_shared.xort3_metal`, `xort_io` xort3 persistence, and R_tile=4 Mach-O zero-spill.

Strictly forces `FAST_SILICON_CPU_ONLY=1` and `mx.set_default_device(mx.cpu)` across every MLX
test and verifies zero eager `mlx` import in a clean subprocess. Offline Mach-O spill audits
use only the macOS Metal.framework CPU compiler (`fast_shared.spill_guard`).
"""

from __future__ import annotations

from collections.abc import Iterator
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import pytest

from fast_shared import spill_guard as sg
from fast_shared.xor_trellis_metal import (
    dequantize_xor_trellis_np,
    pack_xort_g128_np,
    qmm_xor_trellis,
)
from fast_shared.xort3_metal import (
    DEFAULT_XORT3_LDLQ_DAMP_FRAC,
    DEFAULT_XORT3_PREFILL_DEQUANT_MIN_M,
    PAL32_RMS,
    PAL32_SORTED_FP5_WIDE11,
    PAL32_SP,
    XORT3_ALL_IDX16,
    XORT3_ALL_IDX32,
    XORT3_BND_MASK,
    XORT3_CODEC_TAG,
    XORT3_DS4096,
    XORT3_DS_B0,
    XORT3_DS_B1,
    XORT3_G128_BPW,
    XORT3_G128_BYTES_PER_GROUP,
    XORT3_G128_FORMAT_ID,
    XORT3_G128_FORMAT_VERSION,
    XORT3_G128_PACKED_WORDS,
    XORT3_GROUP_SIZE,
    XORT3_L,
    XORT3_NUM_STATES,
    XORT3_NUM_TRANSITIONS,
    Xort3QuantStats,
    build_pal1024_h2_np,
    build_pal32_sp,
    dequantize_xort3_g128_np,
    dequantize_xort3_metal,
    pack_xort3_g128_np,
    qmm_xort3,
    quantize_xort3_weights,
    unpack_xort3_g128_np,
    validate_xort3_g128_tensors,
    viterbi_encode_xort3_gpu,
    viterbi_encode_xort3_np,
    xort3_g128_metadata,
    xort3_scalar_idx32,
)


REPO_ROOT = Path(__file__).resolve().parents[3]
_REQUIRES_METAL = pytest.mark.skipif(
    not sg.is_metal_compiler_available(),
    reason="macOS Metal.framework CPU compiler unavailable",
)


@pytest.fixture(autouse=True)
def _force_cpu_device(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Ensure every test executes strictly on CPU (never touching Metal GPU)."""
    monkeypatch.setenv("FAST_SILICON_CPU_ONLY", "1")
    import mlx.core as mx

    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _scalar_dequant_oracle(
    codes: np.ndarray,
    bnd10: np.ndarray,
    scales_f16: np.ndarray,
    *,
    K: int,
) -> np.ndarray:
    """Reference scalar state-transition oracle matching ``C2_ub2_L12`` ``xort3_scalar_idx32``."""
    prefix = codes.shape[:-2]
    n_g128 = int(codes.shape[-2])
    c_flat = codes.reshape(-1, n_g128, 128).astype(np.uint32)
    b_flat = bnd10.reshape(-1, n_g128).astype(np.uint32) & np.uint32(XORT3_BND_MASK)
    s_flat = scales_f16.reshape(-1, n_g128).astype(np.float16)
    out = np.empty((c_flat.shape[0], n_g128 * 128), dtype=np.float32)
    for r in range(c_flat.shape[0]):
        for g in range(n_g128):
            b = int(b_flat[r, g])
            c01 = c_flat[r, g] & np.uint32(3)
            b2 = (c_flat[r, g] >> np.uint32(2)) & np.uint32(1)
            c01_ext = np.concatenate(
                [
                    c01,
                    np.array(
                        [(b >> (2 * j)) & 3 for j in range(5)],
                        dtype=np.uint32,
                    ),
                ]
            )
            sc = float(s_flat[r, g])
            for t in range(128):
                t12 = 0
                for j in range(6):
                    t12 |= int(c01_ext[t + j]) << (2 * j)
                out[r, g * 128 + t] = (
                    float(np.float16(PAL32_SP[xort3_scalar_idx32(t12, int(b2[t]))])) * sc
                )
    return out[:, :K].reshape(*prefix, K)


# ---------------------------------------------------------------------------
# 1. Zero-MLX Eager Import & ABI / Palette / State Uniformity
# ---------------------------------------------------------------------------


def test_zero_mlx_eager_import_and_pure_numpy_path() -> None:
    """Importing `fast_shared.xort3_metal` and running NumPy helpers must not load `mlx`."""
    src_dir = str(REPO_ROOT / "packages" / "fast-shared" / "src")
    code = (
        "import sys, numpy as np\n"
        "import fast_shared.xort3_metal as m\n"
        "assert 'mlx' not in sys.modules, f'unexpected mlx import: {[k for k in sys.modules if \"mlx\" in k]}'\n"
        "meta_info = m.xort3_g128_metadata(K=192, N=7, E=2, ldlq=True)\n"
        "assert meta_info['format_version'] == 1 and meta_info['bpw'] == 3.25 and meta_info['L'] == 12\n"
        "rng = np.random.default_rng(7)\n"
        "codes = rng.integers(0, 8, size=(2, 1, 128), dtype=np.uint8)\n"
        "bnd = rng.integers(0, 1024, size=(2, 1), dtype=np.uint32)\n"
        "sc = np.full((2, 1), 0.25, dtype=np.float16)\n"
        "pk, mt = m.pack_xort3_g128_np(codes, bnd, sc)\n"
        "w = m.dequantize_xort3_g128_np(pk, mt, K=128)\n"
        "assert w.shape == (2, 128) and w.dtype == np.float32\n"
        "rec, c, b = m.viterbi_encode_xort3_np(w[:1])\n"
        "assert rec.shape == (1, 128)\n"
        "assert 'mlx' not in sys.modules, 'NumPy helpers unexpectedly imported mlx'\n"
    )
    env = dict(os.environ)
    env["FAST_SILICON_CPU_ONLY"] = "1"
    env["PYTHONPATH"] = src_dir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"


def test_abi_constants_exact_256_uniform_state_occupancy_and_pal1024() -> None:
    assert XORT3_G128_FORMAT_VERSION == 1
    assert XORT3_G128_FORMAT_ID == "xort3_g128_v1"
    assert XORT3_CODEC_TAG == "xort3_g128"
    assert XORT3_GROUP_SIZE == 128
    assert XORT3_L == 12
    assert XORT3_NUM_STATES == 1024
    assert XORT3_NUM_TRANSITIONS == 4096
    assert XORT3_BND_MASK == 0x3FF
    assert XORT3_G128_PACKED_WORDS == 12
    assert XORT3_G128_BYTES_PER_GROUP == 52
    assert XORT3_G128_BPW == 3.25
    assert DEFAULT_XORT3_PREFILL_DEQUANT_MIN_M == 16
    assert DEFAULT_XORT3_LDLQ_DAMP_FRAC == 0.05

    # Exact dual-zero symmetric FP5-wide11 palette, all values FP16-exact
    assert PAL32_SORTED_FP5_WIDE11.shape == (32,)
    assert int(np.sum(PAL32_SP == 0.0)) == 2
    assert float(PAL32_SP.min()) == -11.0 and float(PAL32_SP.max()) == 11.0
    assert np.array_equal(PAL32_SP.astype(np.float16).astype(np.float32), PAL32_SP)
    assert np.array_equal(build_pal32_sp(PAL32_SORTED_FP5_WIDE11), PAL32_SP)
    assert abs(float(np.mean(PAL32_SP))) < 1e-7
    assert PAL32_RMS > 4.0

    # Exact 256/256 uniform state occupancy across all 16 (p, bp01) cosets and all 32 palette levels
    counts16 = np.bincount(XORT3_ALL_IDX16, minlength=16)
    assert counts16.shape == (16,)
    assert int(counts16.min()) == 256 and int(counts16.max()) == 256
    counts32 = np.bincount(XORT3_ALL_IDX32.ravel(), minlength=32)
    assert counts32.shape == (32,)
    assert int(counts32.min()) == 256 and int(counts32.max()) == 256
    assert XORT3_DS_B0.shape == (4096,) and XORT3_DS_B1.shape == (4096,)
    assert XORT3_DS4096.shape == (2, 4096)
    assert abs(float(np.mean(XORT3_DS4096))) < 1e-6

    # Verify all 1024 entries of pair-LUT match PAL32_SP identically
    pal1024 = build_pal1024_h2_np()
    assert pal1024.shape == (1024, 2) and pal1024.dtype == np.float16
    for b2p in range(4):
        for idx8 in range(256):
            p0, p1 = idx8 & 3, (idx8 >> 2) & 3
            bp0, bp1 = (idx8 >> 4) & 3, (idx8 >> 6) & 3
            v0 = np.float16(PAL32_SP[(p0 << 3) | ((b2p & 1) << 2) | bp0])
            v1 = np.float16(PAL32_SP[(p1 << 3) | (((b2p >> 1) & 1) << 2) | bp1])
            assert pal1024[(b2p << 8) | idx8, 0] == v0
            assert pal1024[(b2p << 8) | idx8, 1] == v1

    meta = xort3_g128_metadata(K=2560, N=9216, E=1, n_alpha=2, ldlq=True)
    assert meta["k_aligned"] is True
    assert meta["n_g128"] == 20
    assert meta["packed_shape"] == [1, 9216, 240]
    assert meta["meta_shape"] == [1, 9216, 20]
    assert meta["hadamard_transform"] == "none"
    assert meta["uncoded_b2"] is True
    assert meta["num_states"] == 1024
    assert meta["bnd_bits"] == 10
    assert meta["ldlq"] is True


# ---------------------------------------------------------------------------
# 2. 0.0 ULP Pack / Unpack / Dequant Parity & Validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "prefix,K",
    [((4,), 128), ((3,), 256), ((2, 3), 192), ((1, 2), 1), ((2, 3), 131)],
)
def test_pack_unpack_and_dequant_zero_ulp_parity(prefix: tuple[int, ...], K: int) -> None:
    rng = np.random.default_rng(400 + K + len(prefix))
    n_g128 = (K + 127) // 128
    codes = rng.integers(0, 8, size=(*prefix, n_g128, 128), dtype=np.uint8)
    bnd_raw = rng.integers(0, 1 << 12, size=(*prefix, n_g128), dtype=np.uint32)
    scales = rng.uniform(-0.4, 0.4, size=(*prefix, n_g128)).astype(np.float16)

    packed, meta = pack_xort3_g128_np(codes, bnd_raw, scales)
    assert packed.dtype == np.uint32 and meta.dtype == np.uint32
    assert packed.shape == (*prefix, n_g128 * 12)
    assert meta.shape == (*prefix, n_g128)
    # 52 B / 128w = 3.250 bpw exact
    total_bytes = packed.nbytes + meta.nbytes
    total_padded_w = int(np.prod(prefix)) * n_g128 * 128
    assert total_bytes * 8 / total_padded_w == 3.25

    u_codes, u_bnd, u_sc = unpack_xort3_g128_np(packed, meta, K=K)
    np.testing.assert_array_equal(u_codes, codes)
    np.testing.assert_array_equal(u_bnd, bnd_raw & np.uint32(XORT3_BND_MASK))
    np.testing.assert_array_equal(u_sc.view(np.uint16), scales.view(np.uint16))

    deq = dequantize_xort3_g128_np(packed, meta, K=K)
    ref = _scalar_dequant_oracle(codes, bnd_raw, scales, K=K)
    assert deq.shape == (*prefix, K) and deq.dtype == np.float32
    # 0.0 ULP bit-exact equality!
    assert float(np.max(np.abs(deq - ref))) == 0.0
    np.testing.assert_array_equal(deq, ref)


def test_validation_fail_closed_and_empty_tensors() -> None:
    p_empty = np.zeros((0, 12), dtype=np.uint32)
    m_empty = np.zeros((0, 1), dtype=np.uint32)
    assert validate_xort3_g128_tensors(p_empty, m_empty, K=128) == (1, 0, 1, True)
    assert dequantize_xort3_g128_np(p_empty, m_empty, K=128).shape == (0, 128)

    with pytest.raises(ValueError, match="uint32"):
        validate_xort3_g128_tensors(np.zeros((2, 12), dtype=np.int32), np.zeros((2, 1), dtype=np.uint32), K=128)
    with pytest.raises(ValueError, match="packed last dim"):
        validate_xort3_g128_tensors(np.zeros((2, 8), dtype=np.uint32), np.zeros((2, 1), dtype=np.uint32), K=128)
    with pytest.raises(ValueError, match="K must be > 0"):
        validate_xort3_g128_tensors(np.zeros((2, 12), dtype=np.uint32), np.zeros((2, 1), dtype=np.uint32), K=0)


# ---------------------------------------------------------------------------
# 3. CPU Viterbi & Block-LDLQ(128) SNR Win over Diagonal
# ---------------------------------------------------------------------------


def test_viterbi_cpu_roundtrip_and_fallback_parity() -> None:
    import mlx.core as mx

    rng = np.random.default_rng(99)
    w_blks = rng.standard_normal((3, 128)).astype(np.float32) * 2.5
    om = rng.uniform(0.1, 10.0, size=(3, 128)).astype(np.float32)

    rec_np, cod_np, bnd_np = viterbi_encode_xort3_np(w_blks, om, normalize_omega=True)
    rec_mx, cod_mx, bnd_mx = viterbi_encode_xort3_gpu(w_blks, om, normalize_omega=True)
    mx.eval(rec_mx, cod_mx, bnd_mx)
    np.testing.assert_array_equal(np.asarray(rec_mx), rec_np)
    np.testing.assert_array_equal(np.asarray(cod_mx), cod_np)
    np.testing.assert_array_equal(np.asarray(bnd_mx), bnd_np)

    # Bit-exact pack -> dequant roundtrip with unit scale
    sc = np.ones((3, 1), dtype=np.float16)
    pk, mt = pack_xort3_g128_np(cod_np[:, None, :], bnd_np[:, None], sc)
    deq = dequantize_xort3_g128_np(pk, mt, K=128)
    assert float(np.max(np.abs(deq - rec_np))) == 0.0


def test_block_ldlq_128_beats_diagonal_on_correlated_hessian() -> None:
    """Block-LDLQ(128) must achieve strictly lower H-weighted output error than diagonal h_diag."""
    import mlx.core as mx

    rng = np.random.default_rng(2026)
    N, K = 8, 256
    # Strongly correlated activations across the two 128-wide blocks so error feedback pays off!
    z = rng.standard_normal((1024, 32)).astype(np.float64)
    mix = rng.standard_normal((32, K)).astype(np.float64)
    X = z @ mix + 0.05 * rng.standard_normal((1024, K)).astype(np.float64)
    H = (X.T @ X) / float(X.shape[0])
    h_diag = np.diag(H).astype(np.float32)
    W = (rng.standard_normal((N, K)) * 0.08).astype(np.float32)

    pk_diag, mt_diag, st_diag = quantize_xort3_weights(
        W, h_diag=h_diag, n_alpha=1, return_stats=True
    )
    pk_ldlq, mt_ldlq, st_ldlq = quantize_xort3_weights(
        W, H=H, damp_frac=0.05, n_alpha=1, return_stats=True
    )
    mx.eval(pk_diag, mt_diag, pk_ldlq, mt_ldlq)
    assert isinstance(st_diag, Xort3QuantStats) and st_diag.used_ldlq is False
    assert isinstance(st_ldlq, Xort3QuantStats) and st_ldlq.used_ldlq is True

    w_diag = dequantize_xort3_g128_np(np.asarray(pk_diag), np.asarray(mt_diag), K=K).astype(np.float64)
    w_ldlq = dequantize_xort3_g128_np(np.asarray(pk_ldlq), np.asarray(mt_ldlq), K=K).astype(np.float64)

    e_diag = W.astype(np.float64) - w_diag
    e_ldlq = W.astype(np.float64) - w_ldlq
    loss_diag = float(np.sum((e_diag @ H) * e_diag))
    loss_ldlq = float(np.sum((e_ldlq @ H) * e_ldlq))
    sig_h = float(np.sum((W.astype(np.float64) @ H) * W.astype(np.float64)))
    snr_diag_db = 10.0 * np.log10(sig_h / max(loss_diag, 1e-30))
    snr_ldlq_db = 10.0 * np.log10(sig_h / max(loss_ldlq, 1e-30))
    assert loss_ldlq < loss_diag * 0.80, (
        f"Expected Block-LDLQ(128) to beat diagonal on correlated H: "
        f"SNR {snr_ldlq_db:.2f} dB vs {snr_diag_db:.2f} dB"
    )

    # Also verify non-aligned K=192 and fail-closed mutual exclusion
    W_un = (rng.standard_normal((2, 192)) * 0.08).astype(np.float32)
    H_un = H[:192, :192]
    pk_un, mt_un = quantize_xort3_weights(W_un, H=H_un, n_alpha=1)
    mx.eval(pk_un, mt_un)
    assert pk_un.shape == (2, 24) and mt_un.shape == (2, 2)
    with pytest.raises(ValueError, match="at most one"):
        quantize_xort3_weights(W, H=H, h_diag=h_diag)


# ---------------------------------------------------------------------------
# 4. CPU Fallback for `qmm_xort3` & `qmm_xor_trellis` across M in {0,1,2,4,7,8,12,16}
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("M", [0, 1, 2, 4, 7, 8, 12, 16])
def test_qmm_xort3_and_xort2_cpu_fallback_all_batch_sizes(M: int) -> None:
    import mlx.core as mx

    rng = np.random.default_rng(700 + M)
    N, K = 17, 256
    c3 = rng.integers(0, 8, size=(N, K // 128, 128), dtype=np.uint8)
    b3 = rng.integers(0, 1024, size=(N, K // 128), dtype=np.uint32)
    sc = rng.uniform(0.02, 0.12, size=(N, K // 128)).astype(np.float16)
    pk3_np, mt3_np = pack_xort3_g128_np(c3, b3, sc)
    w3_ref = dequantize_xort3_g128_np(pk3_np, mt3_np, K=K)

    c2 = rng.integers(0, 4, size=(N, K // 128, 128), dtype=np.uint8)
    b2 = rng.integers(0, 4096, size=(N, K // 128), dtype=np.uint32)
    pk2_np, mt2_np = pack_xort_g128_np(c2, b2, sc, L=14)
    w2_ref = dequantize_xor_trellis_np(pk2_np, mt2_np, K=K, L=14)

    pk3_mx, mt3_mx = mx.array(pk3_np), mx.array(mt3_np)
    pk2_mx, mt2_mx = mx.array(pk2_np), mx.array(mt2_np)

    for dt in (mx.bfloat16, mx.float16, mx.float32):
        x_np = (rng.standard_normal((M, K)) * 0.2).astype(np.float32)
        x_mx = mx.array(x_np, dtype=dt)
        x_ref = np.asarray(x_mx.astype(mx.float32), dtype=np.float32)

        y3 = qmm_xort3(x_mx, pk3_mx, mt3_mx, K=K)
        y2 = qmm_xor_trellis(x_mx, pk2_mx, mt2_mx, K=K, L=14)
        mx.eval(y3, y2)
        assert y3.shape == (M, N) and y3.dtype == dt
        assert y2.shape == (M, N) and y2.dtype == dt
        if M > 0:
            ref3 = np.asarray(mx.array(x_ref @ w3_ref.T, dtype=dt).astype(mx.float32))
            ref2 = np.asarray(mx.array(x_ref @ w2_ref.T, dtype=dt).astype(mx.float32))
            np.testing.assert_allclose(np.asarray(y3.astype(mx.float32)), ref3, atol=1e-5, rtol=1e-5)
            np.testing.assert_allclose(np.asarray(y2.astype(mx.float32)), ref2, atol=1e-5, rtol=1e-5)

    # Verify 1D, 3D, N=0, and dequantize_xort3_metal CPU fallback
    if M == 4:
        x_1d = mx.array(rng.standard_normal((K,)).astype(np.float32), dtype=mx.bfloat16)
        y_1d = qmm_xort3(x_1d, pk3_mx, mt3_mx, K=K)
        mx.eval(y_1d)
        assert y_1d.shape == (N,)

        x_3d = mx.array(rng.standard_normal((2, 3, K)).astype(np.float32), dtype=mx.float16)
        y_3d = qmm_xort3(x_3d, pk3_mx, mt3_mx, K=K)
        mx.eval(y_3d)
        assert y_3d.shape == (2, 3, N)

        y_n0 = qmm_xort3(
            x_3d,
            mx.zeros((0, 24), dtype=mx.uint32),
            mx.zeros((0, 2), dtype=mx.uint32),
            K=K,
        )
        mx.eval(y_n0)
        assert y_n0.shape == (2, 3, 0)

        w_deq = dequantize_xort3_metal(pk3_mx, mt3_mx, K=K, dtype=mx.float32)
        mx.eval(w_deq)
        np.testing.assert_array_equal(np.asarray(w_deq), w3_ref)


# ---------------------------------------------------------------------------
# 5. `Xort3Linear` + `xort_io` Round-Trip Persistence & Backwards Compatibility
# ---------------------------------------------------------------------------


def test_xort3_linear_and_xort_io_roundtrip_persistence(tmp_path: Path) -> None:
    import mlx.core as mx
    import mlx.nn as nn
    from fast_shared.kv_quant import SpecBucketedLinearGroup
    from fast_shared.xort_io import (
        XORT_CODEC_XORT2,
        XORT_CODEC_XORT3,
        Xort3Linear,
        XortLinear,
        concat_compatible_xort_linears,
        discover_xort_layer_files,
        install_xort_adapters_from_dir,
        load_xort_layer_tensors,
        load_xort_linear,
        save_xort_model_dir,
        split_xort_q_proj_to_q_gate,
    )

    rng = np.random.default_rng(5150)
    d = 128

    class _ToyAttn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
                lin = nn.Linear(d, d, bias=(attr == "q_proj"))
                lin.weight = mx.array((rng.standard_normal((d, d)) * 0.04).astype(np.float32))
                if attr == "q_proj":
                    lin.bias = mx.array((rng.standard_normal((d,)) * 0.01).astype(np.float32))
                setattr(self, attr, lin)

    class _ToyMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_proj = nn.Linear(d, d, bias=False)
            self.up_proj = nn.Linear(d, d, bias=False)
            self.down_proj = nn.Linear(d, d, bias=False)
            for m in (self.gate_proj, self.up_proj, self.down_proj):
                m.weight = mx.array((rng.standard_normal((d, d)) * 0.04).astype(np.float32))

    class _ToyLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = _ToyAttn()
            self.mlp = _ToyMLP()

    class _ToyModel:
        def __init__(self) -> None:
            self.layers = [_ToyLayer()]

    model = _ToyModel()
    X_cal = rng.standard_normal((256, d)).astype(np.float64)
    H_cal = (X_cal.T @ X_cal) / 256.0
    h_map = {"layers.0.mlp.down_proj": H_cal}

    # Guardrail: Block-LDLQ hessian_map must be rejected on 2.25 bpw xort_g128!
    with pytest.raises(ValueError, match="disabled on 2.25 bpw"):
        save_xort_model_dir(model, tmp_path / "bad_x2", codec=XORT_CODEC_XORT2, hessian_map=h_map, n_alpha=1)

    # Save & reload xort3_g128 with Block-LDLQ(128)
    x3_dir = tmp_path / "xort3_ckpt"
    man = save_xort_model_dir(
        model,
        x3_dir,
        codec=XORT_CODEC_XORT3,
        hessian_map=h_map,
        n_alpha=1,
        in_place=False,
    )
    assert man.codec == XORT_CODEC_XORT3
    assert man.L == 12
    assert 0 in man.layer_files

    raw_json = json.loads((x3_dir / "xort_manifest.json").read_text(encoding="utf-8"))
    assert raw_json["codec"] == "xort3_g128"
    assert raw_json["L"] == 12

    disc = discover_xort_layer_files(x3_dir)
    assert disc.codec == XORT_CODEC_XORT3
    tensors = load_xort_layer_tensors(x3_dir, 0, disc.layer_files[0])
    loaded_q = load_xort_linear(tensors, "layers.0.self_attn.q_proj", manifest=disc)
    assert isinstance(loaded_q, Xort3Linear)
    assert loaded_q.bias is not None and loaded_q.out_features == d and loaded_q.in_features == d

    # Test Q/Gate split and axis-0 fusion on Xort3Linear
    q_only, g_only = split_xort_q_proj_to_q_gate(loaded_q, num_q_heads=2, head_dim=32)
    assert isinstance(q_only, Xort3Linear) and isinstance(g_only, Xort3Linear)
    cat = concat_compatible_xort_linears([q_only, g_only])
    assert isinstance(cat, Xort3Linear) and cat.out_features == d
    grp = SpecBucketedLinearGroup([("q", q_only), ("g", g_only)], enable_fusion=True)
    x_in = mx.array((rng.standard_normal((2, d)) * 0.2).astype(np.float32), dtype=mx.bfloat16)
    out_grp = grp(x_in)
    mx.eval(out_grp["q"], out_grp["g"])
    np.testing.assert_allclose(
        np.asarray(out_grp["q"].astype(mx.float32)),
        np.asarray(q_only(x_in).astype(mx.float32)),
        atol=1e-5,
    )

    # Install onto fresh model and verify forward parity with direct loaded Xort3Linear
    installed = install_xort_adapters_from_dir(model, x3_dir)
    assert installed == [0]
    assert isinstance(model.layers[0].self_attn.q_proj, Xort3Linear)
    assert isinstance(model.layers[0].mlp.down_proj, Xort3Linear)
    y_inst = model.layers[0].self_attn.q_proj(x_in)
    y_dir = loaded_q(x_in)
    mx.eval(y_inst, y_dir)
    np.testing.assert_array_equal(np.asarray(y_inst.astype(mx.float32)), np.asarray(y_dir.astype(mx.float32)))

    # Backwards compatibility: legacy xort_g128 manifest without "codec" loads as XortLinear
    x2_dir = tmp_path / "xort2_legacy"
    model2 = _ToyModel()
    save_xort_model_dir(model2, x2_dir, codec=XORT_CODEC_XORT2, L=12, n_alpha=1)
    mp2 = x2_dir / "xort_manifest.json"
    raw2 = json.loads(mp2.read_text(encoding="utf-8"))
    raw2.pop("codec", None)
    mp2.write_text(json.dumps(raw2, indent=2) + "\n", encoding="utf-8")
    disc2 = discover_xort_layer_files(x2_dir)
    assert disc2.codec == XORT_CODEC_XORT2
    install_xort_adapters_from_dir(model2, x2_dir)
    assert isinstance(model2.layers[0].mlp.down_proj, XortLinear)


# ---------------------------------------------------------------------------
# 6. Offline Mach-O `spill_guard` Audit: 0 B Spill & `const_device=False`
# ---------------------------------------------------------------------------


@_REQUIRES_METAL
def test_xort3_and_xort2_rtile4_macho_zero_spill_and_const_device_cpu() -> None:
    """Every new `xort3_metal` and `xort_rtile4` kernel MUST have 0 B spill & const_device=False."""
    host = sg.detect_host_metal_info()
    specs = sg.collect_repo_kernels(
        REPO_ROOT,
        modules=["fast_shared.xort3_metal", "fast_shared.xor_trellis_metal"],
    )
    results = sg.audit_kernel_specs(specs, max_workers=4, host_info=host)
    by_key = {r.key: r for r in results}

    expected_zero_spill_keys = (
        "fast_shared.xort3_metal::xort3_qmv_L12_tg_bf16",
        "fast_shared.xort3_metal::xort3_qmv_L12_tg_fp16",
        "fast_shared.xort3_metal::xort3_rtile4_L12_tg_bf16",
        "fast_shared.xort3_metal::xort3_rtile4_L12_tg_fp16",
        "fast_shared.xort3_metal::xort3_dequant_L12_al1_bf16",
        "fast_shared.xort3_metal::xort3_dequant_L12_al1_fp16",
        "fast_shared.xort3_metal::xort3_dequant_L12_al1_f32",
        "fast_shared.xort3_metal::xort3_dequant_L12_al0_bf16",
        "fast_shared.xort3_metal::xort3_dequant_L12_al0_fp16",
        "fast_shared.xort3_metal::xort3_dequant_L12_al0_f32",
        "fast_shared.xort3_metal::xort3_viterbi_L12",
        "fast_shared.xor_trellis_metal::xort_rtile4_L12_tg_bf16",
        "fast_shared.xor_trellis_metal::xort_rtile4_L12_tg_fp16",
        "fast_shared.xor_trellis_metal::xort_rtile4_L14_tg_bf16",
        "fast_shared.xor_trellis_metal::xort_rtile4_L14_tg_fp16",
    )
    for key in expected_zero_spill_keys:
        assert key in by_key, f"Missing audited kernel {key}"
        res = by_key[key]
        assert res.status == "ok", f"{key}: status={res.status} err={res.compile_error}"
        assert res.compile_ok is True
        assert res.spill_bytes == 0, f"{key}: expected 0 B spill, got {res.spill_bytes} B"
        assert res.const_device_violation is False, (
            f"{key}: const_device_violation={res.const_device_error}"
        )


# ---------------------------------------------------------------------------
# 7. Round-1 Review Edge Cases: Fail-Closed IO, Gemma-4 Dict, Mixed Buckets, Cholesky & 3D H
# ---------------------------------------------------------------------------


def test_xort_io_fail_closed_manifest_moe_prescan_and_mixed_buckets(tmp_path: Path) -> None:
    import mlx.core as mx
    import mlx.nn as nn
    from fast_shared.kv_quant import SpecBucketedLinearGroup
    from fast_shared.xort_io import (
        XORT_CODEC_XORT2,
        XORT_CODEC_XORT3,
        Xort3Linear,
        XortLayerManifest,
        XortLinear,
        _build_xort_switch_glu_from_tensors,
        discover_xort_layer_files,
        install_xort_adapters_from_dir,
        load_xort_linear,
        save_xort_layer_safetensors,
        save_xort_model_dir,
    )

    rng = np.random.default_rng(8888)
    d = 128

    # 1. Manifest fail-closed: "codec": null, "codecs": {"k": null}, unknown codec, bad L
    bad_dir = tmp_path / "bad_manifest"
    bad_dir.mkdir()
    save_xort_layer_safetensors(
        bad_dir,
        0,
        {"layers.0.mlp.down_proj.packed": mx.zeros((4, 12), dtype=mx.uint32)},
    )
    base_manifest: dict[str, Any] = {
        "format_version": 1,
        "kind": "dense",
        "L": 12,
        "layer_files": {"0": "layer_00.safetensors"},
        "k_dims": {"layers.0.mlp.down_proj": d},
    }
    mp = bad_dir / "xort_manifest.json"
    for bad_patch in (
        {"codec": None},
        {"codec": "unknown_codec"},
        {"codec": "xort3_g128", "L": 14},
        {"codec": "xort_g128", "L": 10},
        {"codec": "xort_g128", "codecs": None},
        {"codec": "xort_g128", "codecs": {"layers.0.mlp.down_proj": None}},
    ):
        payload = {**base_manifest, **bad_patch}
        mp.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError):
            discover_xort_layer_files(bad_dir)

    # 2. load_xort_linear rejects E != 1 (3D MoE tensors) and _build_xort_switch_glu rejects xort3_g128
    man_x3 = XortLayerManifest(root=bad_dir, kind="dense", L=12, codec=XORT_CODEC_XORT3)
    man_x2 = XortLayerManifest(root=bad_dir, kind="moe", L=14, codec=XORT_CODEC_XORT2)
    with pytest.raises(ValueError, match="E=2"):
        load_xort_linear(
            {
                "p.packed": mx.zeros((2, 4, 12), dtype=mx.uint32),
                "p.meta": mx.zeros((2, 4, 1), dtype=mx.uint32),
            },
            "p",
            manifest=man_x3,
        )
    with pytest.raises(ValueError, match="E=2"):
        load_xort_linear(
            {
                "p.packed": mx.zeros((2, 4, 8), dtype=mx.uint32),
                "p.meta": mx.zeros((2, 4, 1), dtype=mx.uint32),
            },
            "p",
            manifest=man_x2,
        )
    with pytest.raises(ValueError, match="xort3_g128 is not supported for MoE"):
        _build_xort_switch_glu_from_tensors(
            {
                "layers.0.mlp.switch_mlp.gate_up_proj.packed": mx.zeros((2, 8, 12), dtype=mx.uint32),
                "layers.0.mlp.switch_mlp.gate_up_proj.meta": mx.zeros((2, 8, 1), dtype=mx.uint32),
                "layers.0.mlp.switch_mlp.down_proj.packed": mx.zeros((2, 4, 12), dtype=mx.uint32),
                "layers.0.mlp.switch_mlp.down_proj.meta": mx.zeros((2, 4, 1), dtype=mx.uint32),
            },
            0,
            manifest=man_x3,
        )

    # 3. Pre-scan prevents partial in_place=True mutation when layer 0 is dense and layer 1 has MoE
    class _DenseLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mlp = nn.Module()
            self.mlp.gate_proj = nn.Linear(d, d, bias=False)
            self.mlp.up_proj = nn.Linear(d, d, bias=False)
            self.mlp.down_proj = nn.Linear(d, d, bias=False)

    class _MoeLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mlp = nn.Module()
            self.mlp.switch_mlp = nn.Module()
            self.mlp.switch_mlp.gate_up_proj = nn.Linear(d, d, bias=False)
            self.mlp.switch_mlp.down_proj = nn.Linear(d, d, bias=False)

    class _HybridModel:
        def __init__(self) -> None:
            self.layers = [_DenseLayer(), _MoeLayer()]

    hm = _HybridModel()
    orig_down0 = hm.layers[0].mlp.down_proj
    with pytest.raises(ValueError, match="dense projections only"):
        save_xort_model_dir(hm, tmp_path / "should_not_mutate", codec=XORT_CODEC_XORT3, in_place=True, n_alpha=1)
    assert hm.layers[0].mlp.down_proj is orig_down0
    assert not (tmp_path / "should_not_mutate" / "layer_00.safetensors").exists()

    # 4. Mixed XortLinear + Xort3Linear in SpecBucketedLinearGroup
    l_a = nn.Linear(d, 32, bias=False)
    l_b = nn.Linear(d, 32, bias=False)
    l_a.weight = mx.array((rng.standard_normal((32, d)) * 0.05).astype(np.float32))
    l_b.weight = mx.array((rng.standard_normal((32, d)) * 0.05).astype(np.float32))
    xl2 = XortLinear.from_linear(l_a, L=12, n_alpha=1)
    xl3 = Xort3Linear.from_linear(l_b, n_alpha=1)
    grp_mix = SpecBucketedLinearGroup([("a", xl2), ("b", xl3)], enable_fusion=True)
    x_in = mx.array((rng.standard_normal((2, d)) * 0.2).astype(np.float32), dtype=mx.bfloat16)
    out_mix = grp_mix(x_in)
    mx.eval(out_mix["a"], out_mix["b"])
    np.testing.assert_allclose(np.asarray(out_mix["a"].astype(mx.float32)), np.asarray(xl2(x_in).astype(mx.float32)), atol=1e-5)
    np.testing.assert_allclose(np.asarray(out_mix["b"].astype(mx.float32)), np.asarray(xl3(x_in).astype(mx.float32)), atol=1e-5)

    # 5. Gemma-4 dict-layer Xort3Linear round-trip + qkv_proj split slicing
    qkv = nn.Linear(d, 96, bias=False)
    o_p = nn.Linear(d, d, bias=False)
    qkv.weight = mx.array((rng.standard_normal((96, d)) * 0.05).astype(np.float32))
    o_p.weight = mx.array((rng.standard_normal((d, d)) * 0.05).astype(np.float32))
    q_split_orig = nn.Linear(d, 64, bias=False)
    kv_only_orig = nn.Linear(d, 32, bias=False)

    class _GemmaDictModel:
        def __init__(self) -> None:
            self.layers = [
                {
                    "qkv_proj": qkv,
                    "q_proj_split": q_split_orig,
                    "kv_proj_only": kv_only_orig,
                    "o_proj": o_p,
                }
            ]

    gm = _GemmaDictModel()
    g_dir = tmp_path / "gemma_x3"
    save_xort_model_dir(gm, g_dir, codec=XORT_CODEC_XORT3, in_place=True, n_alpha=1)
    assert isinstance(gm.layers[0]["qkv_proj"], Xort3Linear)
    assert isinstance(gm.layers[0]["q_proj_split"], Xort3Linear) and gm.layers[0]["q_proj_split"].out_features == 64
    assert isinstance(gm.layers[0]["kv_proj_only"], Xort3Linear) and gm.layers[0]["kv_proj_only"].out_features == 32
    y_full = gm.layers[0]["qkv_proj"](x_in)
    y_qs = gm.layers[0]["q_proj_split"](x_in)
    y_kv = gm.layers[0]["kv_proj_only"](x_in)
    mx.eval(y_full, y_qs, y_kv)
    np.testing.assert_allclose(
        np.asarray(mx.concatenate([y_qs, y_kv], axis=-1).astype(mx.float32)),
        np.asarray(y_full.astype(mx.float32)),
        atol=1e-5,
    )
    gm_fresh = _GemmaDictModel()
    install_xort_adapters_from_dir(gm_fresh, g_dir)
    assert isinstance(gm_fresh.layers[0]["qkv_proj"], Xort3Linear)
    assert isinstance(gm_fresh.layers[0]["q_proj_split"], Xort3Linear)


def test_cholesky_indefinite_large_scale_and_3d_block_ldlq_cpu() -> None:
    import mlx.core as mx
    from fast_shared.xort3_metal import _cholesky_damped_f64

    rng = np.random.default_rng(1337)
    K = 128
    # Large-scale strongly indefinite / singular Hessian (scale ~ 1e9, negative eigenvalue ~ -1e8)
    A = rng.standard_normal((K, 16)).astype(np.float64) * 1e4
    H_bad = A @ A.T
    H_bad[0, 0] -= 1e8
    Lc, hd = _cholesky_damped_f64(H_bad, damp_frac=0.05)
    assert np.all(np.isfinite(Lc)) and np.all(np.diag(Lc) > 0.0)
    assert np.all(np.isfinite(hd)) and np.all(hd >= 0.0)

    # 3D (E, N, K) quantize_xort3_weights with shared (K, K) and per-expert (E, K, K) H
    W3 = (rng.standard_normal((2, 3, K)) * 0.06).astype(np.float32)
    X = rng.standard_normal((256, K)).astype(np.float64)
    H_shared = (X.T @ X) / 256.0
    H_per_exp = np.stack([H_shared, H_shared * 2.0], axis=0)
    pk_s, mt_s, st_s = quantize_xort3_weights(W3, H=H_shared, n_alpha=1, return_stats=True)
    pk_e, mt_e = quantize_xort3_weights(W3, H=H_per_exp, n_alpha=1)
    mx.eval(pk_s, mt_s, pk_e, mt_e)
    assert pk_s.shape == (2, 3, 12) and mt_s.shape == (2, 3, 1) and st_s.used_ldlq is True
    assert pk_e.shape == (2, 3, 12) and mt_e.shape == (2, 3, 1)
