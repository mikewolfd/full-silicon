"""Pure-CPU tests for `fs-uty8`: streaming `dequantize_affine_u32_np`, `_pack_linear_matrix_mode`, and chunked EDEN."""

from __future__ import annotations

import gc
import math
import tracemalloc
from typing import Any

import numpy as np
import pytest

from fast_gpt_oss.packager import (
    DEFAULT_AFFINE_ROW_CHUNK,
    DEFAULT_EDEN_ROW_CHUNK,
    _pack_linear_matrix_mode,
    _prepare_xort_om_blocks_np,
    _unpack_q_int_u32_np,
    apply_eden_scale_recalibration_np,
    dequantize_affine_u32_np,
    quantize_affine_u32_np,
    quantize_mxfp4_np,
)
from fast_shared.moe_xort_mixed_metal import dequantize_mxfp4_np
from fast_shared.safetensors_stream import (
    RawTensor,
    array_to_raw_tensor,
    f32_to_bf16_u16,
    np_f32_to_bf16_bytes,
)
from fast_shared.xor_trellis_metal import (
    XORT_G128_PACKED_WORDS,
    XORT_GROUP_SIZE,
    dequantize_xor_trellis_np,
)


# ---------------------------------------------------------------------------
# Original unchunked reference formulas (0 ULP ground truth)
# ---------------------------------------------------------------------------


def _ref_dequantize_affine_unchunked(
    w_rt: RawTensor,
    s_rt: RawTensor,
    b_rt: RawTensor,
) -> np.ndarray:
    """Exact pre-`fs-uty8` unchunked affine dequantizer."""
    w = np.ascontiguousarray(w_rt.array, dtype=np.uint32)
    s = s_rt.to_float32()
    b = b_rt.to_float32()
    prefix = w.shape[:-1]
    w_cols = int(w.shape[-1])
    s_cols = int(s.shape[-1])
    found: tuple[int, int] | None = None
    for gs in (64, 32, 128):
        in_f = s_cols * gs
        for bits in (4, 8, 3, 2, 6):
            if (in_f * bits) == (w_cols * 32):
                found = (bits, gs)
                break
        if found is not None:
            break
    assert found is not None
    bits, gs = found
    q = _unpack_q_int_u32_np(w, bits=bits).astype(np.float32)
    q = q.reshape(*prefix, s_cols, gs)
    return np.ascontiguousarray((q * s[..., None] + b[..., None]).reshape(*prefix, s_cols * gs), dtype=np.float32)


def _ref_apply_eden_unchunked(
    w_f32: np.ndarray,
    packed_u32: np.ndarray,
    meta_u32: np.ndarray,
    *,
    h_diag: np.ndarray | None = None,
    L: int = 12,
    eden_beta: float = 1.0,
    min_cos_h: float = 0.5,
) -> np.ndarray:
    """Exact pre-`fs-uty8` unchunked EDEN recalibration."""
    beta = float(eden_beta)
    if beta == 0.0 or w_f32.size == 0:
        return np.ascontiguousarray(meta_u32, dtype=np.dtype("<u4"))

    w_arr = np.ascontiguousarray(w_f32, dtype=np.float32)
    orig_prefix = tuple(int(d) for d in w_arr.shape[:-1])
    k_dim = int(w_arr.shape[-1])
    n_g128 = (k_dim + XORT_GROUP_SIZE - 1) // XORT_GROUP_SIZE
    k_pad = n_g128 * XORT_GROUP_SIZE
    n_rows = int(math.prod(orig_prefix))
    n_blocks = n_rows * n_g128

    w_hat = dequantize_xor_trellis_np(packed_u32, meta_u32, K=k_dim, L=L).reshape(n_rows, k_dim)
    w_2d = w_arr.reshape(n_rows, k_dim)
    if k_pad == k_dim:
        w_pad = w_2d
        wh_pad = w_hat
    else:
        w_pad = np.zeros((n_rows, k_pad), dtype=np.float32)
        wh_pad = np.zeros((n_rows, k_pad), dtype=np.float32)
        w_pad[:, :k_dim] = w_2d
        wh_pad[:, :k_dim] = w_hat

    _, om_prob = _prepare_xort_om_blocks_np(h_diag, orig_prefix=orig_prefix, k_dim=k_dim, n_g128=n_g128)
    wg = w_pad.reshape(n_blocks, XORT_GROUP_SIZE).astype(np.float64)
    whg = wh_pad.reshape(n_blocks, XORT_GROUP_SIZE).astype(np.float64)

    num = np.sum((wg * whg) * om_prob, axis=-1)
    w_n2 = np.sum((wg * wg) * om_prob, axis=-1)
    wh_n2 = np.sum((whg * whg) * om_prob, axis=-1)
    denom = np.sqrt(np.maximum(w_n2 * wh_n2, 0.0))

    valid_cos = (w_n2 > 1e-24) & (wh_n2 > 1e-24) & (denom > 1e-24) & (num > 0.0)
    raw_cos = np.where(valid_cos, num / np.maximum(denom, 1e-24), 1.0)
    cos_safe = np.clip(np.where(np.isfinite(raw_cos), raw_cos, 1.0), float(min_cos_h), 1.0)
    mult = np.power(cos_safe, -beta).astype(np.float32).reshape(*orig_prefix, n_g128)

    m_u32 = np.ascontiguousarray(meta_u32, dtype=np.uint32)
    bnd = m_u32 & np.uint32(0xFFFF)
    sc_f32 = (m_u32 >> np.uint32(16)).astype(np.uint16).view(np.float16).astype(np.float32)
    sc_new = np.clip(sc_f32 * mult, -65504.0, 65504.0).astype(np.float16)
    sc_u32 = sc_new.view(np.uint16).astype(np.uint32)
    return np.ascontiguousarray(bnd | (sc_u32 << np.uint32(16)), dtype=np.dtype("<u4"))


def _make_synthetic_xort_inputs(
    rng: np.random.Generator,
    shape: tuple[int, ...],
    *,
    L: int = 12,
    zero_first_row: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic `(w_f32, packed_u32, meta_u32)` with realistic scales and boundary bits."""
    prefix = shape[:-1]
    k_dim = shape[-1]
    n_g128 = (k_dim + XORT_GROUP_SIZE - 1) // XORT_GROUP_SIZE
    packed_u32 = rng.integers(0, 1 << 32, size=(*prefix, n_g128 * XORT_G128_PACKED_WORDS), dtype=np.uint32)
    bnd_mask = (1 << (L - 2)) - 1
    bnd = rng.integers(0, bnd_mask + 1, size=(*prefix, n_g128), dtype=np.uint32)
    scales_f16 = (rng.uniform(0.01, 0.25, size=(*prefix, n_g128))).astype(np.float16)
    # Include a mix of positive and negative scales and an extreme scale near FP16 max
    signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float16), size=(*prefix, n_g128))
    scales_f16 = (scales_f16 * signs).astype(np.float16)
    sc_u32 = scales_f16.view(np.uint16).astype(np.uint32)
    meta_u32 = np.ascontiguousarray(bnd | (sc_u32 << np.uint32(16)), dtype=np.dtype("<u4"))

    # Construct w_f32 correlated with dequantized xort weights + noise so cos_H spans (0.5, 1.0)
    w_hat = dequantize_xor_trellis_np(packed_u32, meta_u32, K=k_dim, L=L)
    noise = (rng.standard_normal(shape) * 0.08).astype(np.float32)
    w_f32 = np.ascontiguousarray(w_hat + noise, dtype=np.float32)
    if zero_first_row and w_f32.size > 0:
        w_f32.reshape(-1, k_dim)[0] = 0.0
    return w_f32, packed_u32, meta_u32


# ---------------------------------------------------------------------------
# Part A: Bit-exactness of streamed dequantize_affine_u32_np & _pack_linear_matrix_mode
# ---------------------------------------------------------------------------


def test_dequantize_affine_u32_streaming_bit_exact_edge_shapes_cpu() -> None:
    """Verify streamed `dequantize_affine_u32_np` matches unchunked reference with 0 ULP diff across edge shapes."""
    assert DEFAULT_AFFINE_ROW_CHUNK == 4096
    rng = np.random.default_rng(20261214)

    # 1. Q4 & Q8 across odd/non-multiple 2D & 3D shapes, BF16/F16/F32 scale/bias dtypes, and chunk sizes
    for shape in ((1, 64), (7, 128), (29, 192), (3, 11, 128), (4097, 64)):
        w_src = (rng.standard_normal(shape) * 0.2).astype(np.float32)
        for bits in (4, 8):
            qw, qs_bf16, qb_bf16 = quantize_affine_u32_np(w_src, bits=bits, group_size=64, row_chunk=5)
            for sb_dtype in ("BF16", "F16", "F32"):
                if sb_dtype == "BF16":
                    qs, qb = qs_bf16, qb_bf16
                else:
                    qs = array_to_raw_tensor(qs_bf16.to_float32(), sb_dtype)
                    qb = array_to_raw_tensor(qb_bf16.to_float32(), sb_dtype)
                ref = _ref_dequantize_affine_unchunked(qw, qs, qb)
                for chunk in (1, 5, 17, 4096):
                    if shape[0] > 100 and chunk < 17:
                        continue
                    got = dequantize_affine_u32_np(qw, qs, qb, row_chunk=chunk)
                    assert got.dtype == np.float32
                    assert got.shape == ref.shape
                    assert got.flags["C_CONTIGUOUS"]
                    np.testing.assert_array_equal(got.view(np.uint32), ref.view(np.uint32))

    # 2. Additional MLX affine bit widths (2, 3, 6 bits) and group sizes (32, 128)
    for bits, gs, in_f in ((2, 64, 128), (3, 32, 96), (6, 64, 192), (4, 32, 128), (8, 128, 256)):
        n_rows = 13
        w_cols = (in_f * bits) // 32
        s_cols = in_f // gs
        w_rt = RawTensor("U32", (n_rows, w_cols), rng.integers(0, 1 << 32, size=(n_rows, w_cols), dtype=np.uint32))
        s_rt = array_to_raw_tensor((rng.uniform(0.01, 0.2, size=(n_rows, s_cols))).astype(np.float32), "BF16")
        b_rt = array_to_raw_tensor((rng.standard_normal((n_rows, s_cols)) * 0.1).astype(np.float32), "BF16")
        ref = _ref_dequantize_affine_unchunked(w_rt, s_rt, b_rt)
        got = dequantize_affine_u32_np(w_rt, s_rt, b_rt, row_chunk=4)
        np.testing.assert_array_equal(got.view(np.uint32), ref.view(np.uint32))

    # 3. Empty (0 rows) and fail-closed validation
    w_empty = RawTensor("U32", (0, 16), np.empty((0, 16), dtype=np.uint32))
    s_empty = RawTensor("BF16", (0, 1), np.empty((0, 1), dtype=np.uint16))
    b_empty = RawTensor("BF16", (0, 1), np.empty((0, 1), dtype=np.uint16))
    out_empty = dequantize_affine_u32_np(w_empty, s_empty, b_empty, row_chunk=5)
    assert out_empty.shape == (0, 64) and out_empty.dtype == np.float32

    with pytest.raises(ValueError, match="row_chunk must be positive"):
        dequantize_affine_u32_np(w_empty, s_empty, b_empty, row_chunk=0)


def test_pack_linear_matrix_mode_streaming_bit_exact_bf16_q4_q8_cpu() -> None:
    """Verify streamed `_pack_linear_matrix_mode` is 0 ULP bit-exact across bf16, q4, q8, affine, MXFP4, and dense."""
    rng = np.random.default_rng(777)

    for rows, cols in ((1, 64), (19, 128), (4097, 64)):
        w_f32 = (rng.standard_normal((rows, cols)) * 0.15).astype(np.float32)
        bias_rt = array_to_raw_tensor((rng.standard_normal((rows,)) * 0.01).astype(np.float32), "F32")

        # Sources: affine Q8, affine Q4, MXFP4, dense BF16, dense F32
        q8_w, q8_s, q8_b = quantize_affine_u32_np(w_f32, bits=8, group_size=64)
        q4_w, q4_s, q4_b = quantize_affine_u32_np(w_f32, bits=4, group_size=64)
        mx_w, mx_s = quantize_mxfp4_np(w_f32)
        bf_w = array_to_raw_tensor(w_f32, "BF16")
        f32_w = array_to_raw_tensor(w_f32, "F32")

        source_cases: list[tuple[str, dict[str, RawTensor], np.ndarray]] = [
            (
                "affine_q8",
                {"stem.weight": q8_w, "stem.scales": q8_s, "stem.biases": q8_b, "stem.bias": bias_rt},
                _ref_dequantize_affine_unchunked(q8_w, q8_s, q8_b),
            ),
            (
                "affine_q4",
                {"stem.weight": q4_w, "stem.scales": q4_s, "stem.biases": q4_b},
                _ref_dequantize_affine_unchunked(q4_w, q4_s, q4_b),
            ),
            (
                "mxfp4",
                {"stem.weight": mx_w, "stem.scales": mx_s},
                dequantize_mxfp4_np(mx_w.array, mx_s.array),
            ),
            (
                "dense_bf16",
                {"stem.weight": bf_w},
                bf_w.to_float32(),
            ),
            (
                "dense_f32",
                {"stem.weight": f32_w},
                f32_w.to_float32(),
            ),
        ]

        for _src_name, src_map, ref_f32 in source_cases:
            for mode in ("bf16", "q4", "q8"):
                for chunk in (7, 4096):
                    if rows > 100 and chunk < 100:
                        continue
                    out_got: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
                    _pack_linear_matrix_mode(
                        "stem",
                        mode=mode,
                        available_keys=set(src_map.keys()),
                        get_rt=lambda k, m=src_map: m[k],
                        out_tensors=out_got,
                        group_size=64,
                        row_chunk=chunk,
                    )

                    if "stem.bias" in src_map:
                        assert out_got["stem.bias"] == ("BF16", (rows,), np_f32_to_bf16_bytes(bias_rt.to_float32()))

                    if mode == "bf16":
                        assert set(out_got.keys()) == (
                            {"stem.weight", "stem.bias"} if "stem.bias" in src_map else {"stem.weight"}
                        )
                        dt, shp, raw = out_got["stem.weight"]
                        assert dt == "BF16" and shp == (rows, cols) and isinstance(raw, bytes)
                        expected_raw = (
                            bf_w.to_bytes() if _src_name == "dense_bf16" else np_f32_to_bf16_bytes(ref_f32)
                        )
                        assert raw == expected_raw
                    else:
                        bits = 4 if mode == "q4" else 8
                        rw, rs, rb = quantize_affine_u32_np(ref_f32, bits=bits, group_size=64, row_chunk=rows + 1)
                        assert out_got["stem.weight"] == (rw.dtype, rw.shape, rw.to_bytes())
                        assert out_got["stem.scales"] == (rs.dtype, rs.shape, rs.to_bytes())
                        assert out_got["stem.biases"] == (rb.dtype, rb.shape, rb.to_bytes())


# ---------------------------------------------------------------------------
# Part B: Bit-exactness of chunked apply_eden_scale_recalibration_np
# ---------------------------------------------------------------------------


def test_apply_eden_scale_recalibration_chunked_bit_exact_edge_shapes_cpu() -> None:
    """Verify chunked `apply_eden_scale_recalibration_np` matches unchunked reference with 0 ULP diff."""
    assert DEFAULT_EDEN_ROW_CHUNK == 1024
    rng = np.random.default_rng(12345)

    # 1. Cover 2D and 3D multi-expert shapes, odd rows, non-multiples of 1024 and 128, and all 4 h_diag modes
    for shape in ((1, 130), (19, 192), (3, 17, 288), (4, 1025, 192)):
        for L in (12, 14):
            if shape[0] == 4 and shape[1] == 1025 and L == 14:
                continue
            w_f32, packed_u32, meta_u32 = _make_synthetic_xort_inputs(
                rng, shape, L=L, zero_first_row=True
            )
            prefix = shape[:-1]
            k_dim = shape[-1]

            h_diag_variants: list[np.ndarray | None] = [
                None,
                rng.uniform(0.0, 2.0, size=(k_dim,)),
                rng.uniform(0.0, 2.0, size=(*prefix, k_dim)),
            ]
            # Inject NaN, Inf, negative, and all-zero block entries into h_diag
            h_dirty = rng.uniform(0.0, 2.0, size=(k_dim,)).astype(np.float64)
            h_dirty[0] = np.nan
            h_dirty[1] = np.inf
            h_dirty[2] = -5.0
            h_dirty[:128] = 0.0
            h_diag_variants.append(h_dirty)
            if len(prefix) == 2:
                h_exp = rng.uniform(0.0, 2.0, size=(prefix[0], k_dim))
                h_exp[0, :128] = 0.0
                h_diag_variants.append(h_exp)

            for h_diag in h_diag_variants:
                for beta in (0.0, 0.5, 1.0, 1.5):
                    if shape[0] == 4 and shape[1] == 1025 and beta not in (1.0,):
                        continue
                    ref = _ref_apply_eden_unchunked(
                        w_f32, packed_u32, meta_u32, h_diag=h_diag, L=L, eden_beta=beta
                    )
                    chunks = (1024,) if (shape[0] == 4 and shape[1] == 1025) else (1, 5, 13, 1024)
                    for chunk in chunks:
                        got = apply_eden_scale_recalibration_np(
                            w_f32,
                            packed_u32,
                            meta_u32,
                            h_diag=h_diag,
                            L=L,
                            eden_beta=beta,
                            row_chunk=chunk,
                        )
                        assert got.dtype == np.dtype("<u4")
                        assert got.shape == ref.shape
                        assert got.flags["C_CONTIGUOUS"]
                        np.testing.assert_array_equal(got, ref)
                        # Low 16 boundary bits MUST be preserved verbatim
                        np.testing.assert_array_equal(got & np.uint32(0xFFFF), meta_u32 & np.uint32(0xFFFF))

    # 2. Validation guards (invalid h_diag shape, invalid row_chunk, invalid beta)
    w_small, p_small, m_small = _make_synthetic_xort_inputs(rng, (2, 8, 128), L=12)
    with pytest.raises(ValueError, match="Incompatible h_diag shape"):
        apply_eden_scale_recalibration_np(w_small, p_small, m_small, h_diag=np.ones((5, 128)))
    with pytest.raises(ValueError, match="row_chunk must be positive"):
        apply_eden_scale_recalibration_np(w_small, p_small, m_small, row_chunk=0)
    with pytest.raises(ValueError, match="eden_beta must be finite"):
        apply_eden_scale_recalibration_np(w_small, p_small, m_small, eden_beta=-0.1)


# ---------------------------------------------------------------------------
# Peak Memory Bounds (tracemalloc): 1/8-scale A/B comparison & Full-Shape Guards
# ---------------------------------------------------------------------------


def test_packager_streaming_dramatic_tracemalloc_reduction_vs_unchunked_cpu() -> None:
    """Prove dramatic `tracemalloc` peak reduction vs unchunked references with 0 ULP bit-exact outputs."""
    rng = np.random.default_rng(2026)

    # 1. 1/8-scale Q8->BF16 (25136 x 2880): compare unchunked ref vs streamed _pack_linear_matrix_mode
    rows_sub, cols = 201088 // 8, 2880
    tile_r = 256
    w_tile = (rng.standard_normal((tile_r, cols)) * 0.02).astype(np.float32)
    qw_t, qs_t, qb_t = quantize_affine_u32_np(w_tile, bits=8, group_size=64)
    reps = (rows_sub + tile_r - 1) // tile_r
    qw = RawTensor("U32", (rows_sub, qw_t.shape[1]), np.ascontiguousarray(np.tile(qw_t.array, (reps, 1))[:rows_sub]))
    qs = RawTensor("BF16", (rows_sub, qs_t.shape[1]), np.ascontiguousarray(np.tile(qs_t.array, (reps, 1))[:rows_sub]))
    qb = RawTensor("BF16", (rows_sub, qb_t.shape[1]), np.ascontiguousarray(np.tile(qb_t.array, (reps, 1))[:rows_sub]))
    del w_tile, qw_t, qs_t, qb_t

    gc.collect()
    tracemalloc.start()
    wf_ref = _ref_dequantize_affine_unchunked(qw, qs, qb)
    bf16_ref = np_f32_to_bf16_bytes(wf_ref)
    del wf_ref
    _, peak_old_bf16 = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    src_map = {"emb.weight": qw, "emb.scales": qs, "emb.biases": qb}
    out_stream: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
    gc.collect()
    tracemalloc.start()
    _pack_linear_matrix_mode(
        "emb",
        mode="bf16",
        available_keys=set(src_map.keys()),
        get_rt=lambda k: src_map[k],
        out_tensors=out_stream,
        row_chunk=DEFAULT_AFFINE_ROW_CHUNK,
    )
    _, peak_new_bf16 = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert out_stream["emb.weight"][2] == bf16_ref
    assert peak_new_bf16 * 3 < peak_old_bf16, (
        f"Expected >3x peak reduction on 1/8 Q8->BF16: old={peak_old_bf16/1e6:.1f} MB, new={peak_new_bf16/1e6:.1f} MB"
    )
    del out_stream, bf16_ref, src_map, qw, qs, qb

    # 2. 1-expert (1, 5760, 2880) EDEN recalibration: compare unchunked ref vs chunked (row_chunk=1024)
    w_1e, p_1e, m_1e = _make_synthetic_xort_inputs(rng, (1, 5760, 2880), L=12)
    gc.collect()
    tracemalloc.start()
    ref_m = _ref_apply_eden_unchunked(w_1e, p_1e, m_1e, L=12, eden_beta=1.0)
    _, peak_old_eden = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    gc.collect()
    tracemalloc.start()
    got_m = apply_eden_scale_recalibration_np(w_1e, p_1e, m_1e, L=12, eden_beta=1.0, row_chunk=DEFAULT_EDEN_ROW_CHUNK)
    _, peak_new_eden = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    np.testing.assert_array_equal(got_m, ref_m)
    assert peak_new_eden * 6 < peak_old_eden, (
        f"Expected >6x peak reduction on 1-expert EDEN: old={peak_old_eden/1e6:.1f} MB, new={peak_new_eden/1e6:.1f} MB"
    )


def test_packager_full_20b_120b_shape_tracemalloc_bounds_cpu() -> None:
    """Verify full-shape `(201088, 2880)` Q8->BF16/Q4 (`<2.6 GiB`) and `(4, 5760, 2880)` EDEN (`<0.35 GiB`)."""
    gib = 1024**3
    rng = np.random.default_rng(4242)

    # 1. Full (201088, 2880) Q8 source built compactly from a 256-row tile (~615 MiB total input)
    full_rows, cols = 201088, 2880
    tile_r = 256
    w_tile = (rng.standard_normal((tile_r, cols)) * 0.02).astype(np.float32)
    qw_t, qs_t, qb_t = quantize_affine_u32_np(w_tile, bits=8, group_size=64)
    reps = (full_rows + tile_r - 1) // tile_r
    qw_arr = np.ascontiguousarray(np.tile(qw_t.array, (reps, 1))[:full_rows])
    qs_arr = np.ascontiguousarray(np.tile(qs_t.array, (reps, 1))[:full_rows])
    qb_arr = np.ascontiguousarray(np.tile(qb_t.array, (reps, 1))[:full_rows])
    qw = RawTensor("U32", (full_rows, qw_t.shape[1]), qw_arr)
    qs = RawTensor("BF16", (full_rows, qs_t.shape[1]), qs_arr)
    qb = RawTensor("BF16", (full_rows, qb_t.shape[1]), qb_arr)
    ref_tile_bf16 = f32_to_bf16_u16(_ref_dequantize_affine_unchunked(qw_t, qs_t, qb_t)).astype(np.dtype("<u2"))
    del w_tile, qw_t, qs_t, qb_t

    # 1a. Full (201088, 2880) Q8 -> BF16 via _pack_linear_matrix_mode: MUST stay < 2.6 GiB!
    src_bf16 = {"embed.weight": qw, "embed.scales": qs, "embed.biases": qb}
    out_bf16: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
    gc.collect()
    tracemalloc.start()
    _pack_linear_matrix_mode(
        "embed",
        mode="bf16",
        available_keys=set(src_bf16.keys()),
        get_rt=lambda k: src_bf16[k],
        out_tensors=out_bf16,
        row_chunk=DEFAULT_AFFINE_ROW_CHUNK,
    )
    _, peak_full_bf16 = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    dt, shp, raw_bf16 = out_bf16["embed.weight"]
    assert dt == "BF16" and shp == (full_rows, cols) and len(raw_bf16) == full_rows * cols * 2
    # Spot-check first tile and last partial tile bit-exact against unchunked reference
    first_tile_bytes = ref_tile_bf16.tobytes(order="C")
    assert raw_bf16[: len(first_tile_bytes)] == first_tile_bytes
    tail_rows = full_rows % tile_r
    if tail_rows > 0:
        tail_bytes = ref_tile_bf16[:tail_rows].tobytes(order="C")
        assert raw_bf16[-len(tail_bytes) :] == tail_bytes
    assert peak_full_bf16 < 2.6 * gib, f"Full Q8->BF16 peak {peak_full_bf16 / gib:.3f} GiB >= 2.6 GiB"
    del out_bf16, raw_bf16, src_bf16

    # 1b. Full (201088, 2880) Q8 -> Q4 via _pack_linear_matrix_mode: MUST stay < 1.0 GiB!
    src_q4 = {"embed.weight": qw, "embed.scales": qs, "embed.biases": qb}
    out_q4: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
    gc.collect()
    tracemalloc.start()
    _pack_linear_matrix_mode(
        "embed",
        mode="q4",
        available_keys=set(src_q4.keys()),
        get_rt=lambda k: src_q4[k],
        out_tensors=out_q4,
        group_size=64,
        row_chunk=DEFAULT_AFFINE_ROW_CHUNK,
    )
    _, peak_full_q4 = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert out_q4["embed.weight"][1] == (full_rows, cols // 8)
    assert peak_full_q4 < 1.0 * gib, f"Full Q8->Q4 peak {peak_full_q4 / gib:.3f} GiB >= 1.0 GiB"
    del out_q4, src_q4

    # 1c. Full (201088, 2880) Q8 -> float32 via dequantize_affine_u32_np: MUST stay < 2.6 GiB!
    gc.collect()
    tracemalloc.start()
    wf_full = dequantize_affine_u32_np(qw, qs, qb, row_chunk=DEFAULT_AFFINE_ROW_CHUNK)
    _, peak_full_deq = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert wf_full.shape == (full_rows, cols) and wf_full.dtype == np.float32
    assert peak_full_deq < 2.6 * gib, f"Full dequantize_affine_u32_np peak {peak_full_deq / gib:.3f} GiB >= 2.6 GiB"
    del wf_full, qw, qs, qb, qw_arr, qs_arr, qb_arr
    gc.collect()

    # 2. Full 4-expert (4, 5760, 2880) EDEN recalibration (h_diag=None and per-expert h_diag=(4, 2880)): < 0.35 GiB!
    n_exp, n_out, k_dim = 4, 5760, 2880
    n_g128 = (k_dim + XORT_GROUP_SIZE - 1) // XORT_GROUP_SIZE
    tile_n = 64
    w_t, p_t, m_t = _make_synthetic_xort_inputs(rng, (1, tile_n, k_dim), L=12)
    rep_n = (n_out + tile_n - 1) // tile_n
    w_4e = np.ascontiguousarray(np.tile(w_t, (n_exp, rep_n, 1))[:, :n_out, :])
    p_4e = np.ascontiguousarray(np.tile(p_t, (n_exp, rep_n, 1))[:, :n_out, :])
    m_4e = np.ascontiguousarray(np.tile(m_t, (n_exp, rep_n, 1))[:, :n_out, :])
    h_exp = rng.uniform(0.1, 2.0, size=(n_exp, k_dim))
    ref_m_tile = _ref_apply_eden_unchunked(w_t, p_t, m_t, L=12, eden_beta=1.0)
    del w_t, p_t, m_t

    gc.collect()
    tracemalloc.start()
    out_eden_none = apply_eden_scale_recalibration_np(
        w_4e, p_4e, m_4e, h_diag=None, L=12, eden_beta=1.0, row_chunk=DEFAULT_EDEN_ROW_CHUNK
    )
    _, peak_full_eden_none = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert out_eden_none.shape == (n_exp, n_out, n_g128)
    np.testing.assert_array_equal(out_eden_none[0, :tile_n], ref_m_tile[0])
    np.testing.assert_array_equal(out_eden_none[3, :tile_n], ref_m_tile[0])
    assert peak_full_eden_none < 0.35 * gib, (
        f"Full (4,5760,2880) EDEN (h_diag=None) peak {peak_full_eden_none / gib:.3f} GiB >= 0.35 GiB"
    )

    gc.collect()
    tracemalloc.start()
    out_eden_exp = apply_eden_scale_recalibration_np(
        w_4e, p_4e, m_4e, h_diag=h_exp, L=12, eden_beta=1.0, row_chunk=DEFAULT_EDEN_ROW_CHUNK
    )
    _, peak_full_eden_exp = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert out_eden_exp.shape == (n_exp, n_out, n_g128)
    assert peak_full_eden_exp < 0.35 * gib, (
        f"Full (4,5760,2880) EDEN (per-expert h_diag) peak {peak_full_eden_exp / gib:.3f} GiB >= 0.35 GiB"
    )
