"""Word-Parallel Bit-Sliced XOR-Trellis (2.250 bpw) Metal Decoder, GPU Viterbi & BF16 Prefill.

Implements the promoted Stage-2 production stack for Hadamard-free, zero-IMUL ``xort_g128``
weights (``36 B / 128w = 2.2500 bpw`` exact, 16B-aligned ``2 x uint4`` payload + ``uint32``
metadata word):

  1. Versioned ``xort_g128_v1`` wire ABI (``XORT_G128_FORMAT_VERSION``, ``xort_g128_metadata``)
     supporting trellis depths ``L in {12, 14, 16}`` in the identical byte layout with the fixed
     zero-byte ``FP4 E2M1`` palette (``PAL16_FP4``) and zero runtime Hadamard transform.
  2. Pure-NumPy bit-exact scalar oracle & CPU fallback (``dequantize_xor_trellis_np``,
     ``pack_xort_g128_np``, ``unpack_xort_g128_np``, ``viterbi_encode_xor_trellis_np``) with
     zero eager ``mlx`` import at module load.
  3. High-speed Apple Silicon Metal QMV / Gather-QMM (``gather_qmm_xor_trellis``,
     ``qmm_xor_trellis``) using native 64-bit funnel shifts (``uint(S >> k)``), ``uchar4``
     2-weight packing, 1 KiB ``half2[256]`` LUT (``dev_h2`` default for MoE/gather, ``tg_h2``
     default for Dense), and independent ``float4`` FMA accumulation.
  4. Decoupled BF16/FP16/FP32 tile-dequant prefill path (``dequantize_xor_trellis_metal``)
     using the exact same ``u64`` funnel-shift decoder, dispatched automatically for
     ``M >= prefill_dequant_min_m`` (default ``16``) into native ``mx.matmul`` / ``mx.gather_mm``.
  5. Fused Metal GPU Viterbi encoder (``viterbi_encode_xor_trellis_gpu``,
     ``quantize_xor_trellis_weights``) with per-block ``H_ii`` normalization and target-clamped
     incremental costs preventing ``L=14`` / ``L=16`` FP16 path-metric saturation on extreme
     outlier layers, supporting both 1-alpha and 2-alpha refinement and mixed-depth ``L=12`` /
     ``L=14`` encoding in the identical ``xort_g128`` ABI.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
import struct
import time
from typing import Any

import numpy as np

from . import hw_check as _hw_check
from ._codec_trace import trace_dispatch
from .hw_check import apple_gpu_generation

# ---------------------------------------------------------------------------
# 1. Versioned `xort_g128` ABI Constants & Verified Masks (Zero MLX Import!)
# ---------------------------------------------------------------------------

XORT_G128_FORMAT_VERSION: int = 1
XORT_G128_FORMAT_ID: str = "xort_g128_v1"
XORT_GROUP_SIZE: int = 128
XORT_G128_PACKED_WORDS: int = 8  # 8 x uint32 = 32 B = 2 x uint4 (16B-aligned)
XORT_G128_META_WORDS: int = 1  # 1 x uint32 = 4 B: bnd[13:0] | (f16_scale << 16)
XORT_G128_BYTES_PER_GROUP: int = 36  # 32 + 4 = 36 B / 128w = 2.2500 bpw exact
XORT_G128_BPW: float = 2.25

XORT_VALID_DEPTHS: tuple[int, ...] = (12, 14, 16)
XORT_VALID_LUT_MODES: tuple[str, ...] = ("auto", "dev_h2", "tg_h2")

DEFAULT_XORT_L: int = 14
DEFAULT_XORT_PREFILL_DEQUANT_MIN_M: int = 16
DEFAULT_XORT_MAX_DEQUANT_BYTES: int = 512 * 1024 * 1024  # 512 MiB transient full-E dequant cap
DEFAULT_XORT_L16_MAX_WORKERS: int = 128  # A1 persistent L2-resident worker pool cap
DEFAULT_XORT_ALPHA_GRID_1A: tuple[float, ...] = (0.80,)
DEFAULT_XORT_ALPHA_GRID_2A: tuple[float, ...] = (0.72, 0.90)
DEFAULT_XORT_DEAD_FLOOR_FRAC: float = 0.10  # fs-ficg Part A: prevents 60x-107x Viterbi dead-channel garbage-dump
XORT_DEAD_CHANNEL_EPS: float = 1e-12

# Fixed zero-byte FP4 (E2M1) palette table [p in 0..3, b' in 0..3] (arXiv:2610.00432v1)
FP4_PALETTES: np.ndarray = np.array(
    [
        [-6.0, -1.5, 0.0, 2.0],
        [-4.0, -1.0, 0.5, 3.0],
        [-3.0, -0.5, 1.0, 4.0],
        [-2.0, 0.0, 1.5, 6.0],
    ],
    dtype=np.float32,
)
FP4_PALETTES.setflags(write=False)

PAL16_FP4: np.ndarray = FP4_PALETTES.reshape(16)
PAL16_FP4.setflags(write=False)

PAL16_FP4_RMS: float = float(np.sqrt(np.mean(PAL16_FP4.astype(np.float64) ** 2)))
PAL16_FP4_NORM: np.ndarray = (PAL16_FP4 / np.float32(PAL16_FP4_RMS)).astype(np.float32)
PAL16_FP4_NORM.setflags(write=False)

# Verified full-rank, zero-correlation F_2 parity masks per trellis depth L
MASKS_BY_L: dict[int, tuple[int, int, int, int]] = {
    16: (0x1089, 0x2112, 0x0A24, 0x2441),  # Published 2610.00432v1 (p1 == p0 << 1)
    14: (0x0089, 0x0112, 0x0A24, 0x0441),  # Exact 12-bit truncated published (14/14 active)
    12: (0x0123, 0x0246, 0x0149, 0x0292),  # Full-rank 6-shift 0-mask (p1=p0<<1, q1=q0<<1)
}


@dataclass(frozen=True)
class XortQuantStats:
    """Summary telemetry returned by `quantize_xor_trellis_weights(..., return_stats=True)`."""

    sqnr_db: float
    weighted_sqnr_db: float
    effective_bpw: float
    L: int
    n_alpha: int
    elapsed_s: float
    total_weights: int


# ---------------------------------------------------------------------------
# 2. Fail-Closed Validation & ABI Metadata Helpers (Zero MLX Import!)
# ---------------------------------------------------------------------------


def _validate_positive_int(val: Any, name: str) -> int:
    if type(val) is int:
        if val <= 0:
            raise ValueError(f"{name} must be > 0, got {val}")
        return val
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {type(val).__name__}")
    iv = int(val)
    if iv <= 0:
        raise ValueError(f"{name} must be > 0, got {iv}")
    return iv


def _validate_nonneg_int(val: Any, name: str) -> int:
    if type(val) is int:
        if val < 0:
            raise ValueError(f"{name} must be >= 0, got {val}")
        return val
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {type(val).__name__}")
    iv = int(val)
    if iv < 0:
        raise ValueError(f"{name} must be >= 0, got {iv}")
    return iv


def _validate_depth(L: Any) -> int:
    if type(L) is int:
        if L in (12, 14, 16):
            return L
        raise ValueError(f"Unsupported trellis depth L={L}; expected one of {XORT_VALID_DEPTHS}")
    if isinstance(L, bool) or not isinstance(L, (int, np.integer)):
        raise ValueError(f"Unsupported trellis depth L={L!r}; expected one of {XORT_VALID_DEPTHS}")
    iv = int(L)
    if iv not in XORT_VALID_DEPTHS:
        raise ValueError(f"Unsupported trellis depth L={iv}; expected one of {XORT_VALID_DEPTHS}")
    return iv


def _validate_lut_mode(lut_mode: str) -> str:
    if lut_mode not in XORT_VALID_LUT_MODES:
        raise ValueError(
            f"Unsupported lut_mode={lut_mode!r}; expected one of {XORT_VALID_LUT_MODES}"
        )
    return lut_mode


def _is_uint32_dtype(dtype: Any) -> bool:
    if dtype == np.uint32:
        return True
    mx = _MX_MOD
    if mx is not None and dtype == mx.uint32:
        return True
    name = getattr(dtype, "name", None)
    if name == "uint32":
        return True
    return str(dtype) in ("uint32", "mlx.core.uint32")


def xort_g128_metadata(
    *,
    K: int,
    N: int,
    E: int = 1,
    L: int = DEFAULT_XORT_L,
    n_alpha: int = 2,
    h_diag_weighted: bool = True,
) -> dict[str, Any]:
    """Return versioned ``xort_g128_v1`` ABI metadata for serialization and loader guards."""
    k_dim = _validate_positive_int(K, "K")
    n_dim = _validate_positive_int(N, "N")
    e_dim = _validate_positive_int(E, "E")
    depth = _validate_depth(L)
    na = _validate_positive_int(n_alpha, "n_alpha")
    n_g128 = (k_dim + XORT_GROUP_SIZE - 1) // XORT_GROUP_SIZE
    return {
        "format_id": XORT_G128_FORMAT_ID,
        "format_version": XORT_G128_FORMAT_VERSION,
        "group_size": XORT_GROUP_SIZE,
        "L": depth,
        "masks": list(MASKS_BY_L[depth]),
        "palette": "fp4_e2m1",
        "bpw": XORT_G128_BPW,
        "bytes_per_group": XORT_G128_BYTES_PER_GROUP,
        "E": e_dim,
        "N": n_dim,
        "K": k_dim,
        "n_g128": n_g128,
        "k_padded": n_g128 * XORT_GROUP_SIZE,
        "k_aligned": (k_dim % XORT_GROUP_SIZE == 0),
        "packed_shape": [e_dim, n_dim, n_g128 * XORT_G128_PACKED_WORDS],
        "packed_dtype": "uint32",
        "meta_shape": [e_dim, n_dim, n_g128],
        "meta_dtype": "uint32",
        "n_alpha": na,
        "h_diag_weighted": bool(h_diag_weighted),
        "hadamard_transform": "none",
    }


def validate_xort_g128_tensors(
    packed: Any,
    meta: Any,
    *,
    K: int,
    L: int = DEFAULT_XORT_L,
) -> tuple[int, int, int, bool]:
    """Fail-closed validation of ``xort_g128`` ``(packed, meta)`` shapes, dtypes, ``K`` & ``L``.

    Works on both ``np.ndarray`` and ``mx.array`` without importing ``mlx``.
    Returns ``(E, N, n_g128, is_2d)``.
    """
    k_dim = _validate_positive_int(K, "K")
    _validate_depth(L)

    if not hasattr(packed, "shape") or not hasattr(packed, "dtype"):
        raise TypeError(f"packed must be an array-like tensor, got {type(packed).__name__}")
    if not hasattr(meta, "shape") or not hasattr(meta, "dtype"):
        raise TypeError(f"meta must be an array-like tensor, got {type(meta).__name__}")

    if not _is_uint32_dtype(packed.dtype):
        raise ValueError(f"packed must have uint32 dtype, got {packed.dtype}")
    if not _is_uint32_dtype(meta.dtype):
        raise ValueError(f"meta must have uint32 dtype, got {meta.dtype}")

    p_shape = packed.shape
    m_shape = meta.shape
    p_ndim = len(p_shape)
    if p_ndim not in (2, 3):
        raise ValueError(
            f"packed must be 2D (N, n_g128*8) or 3D (E, N, n_g128*8), got shape {tuple(p_shape)}"
        )
    if len(m_shape) != p_ndim:
        raise ValueError(f"meta ndim ({len(m_shape)}) must match packed ndim ({p_ndim})")

    n_g128 = (k_dim + XORT_GROUP_SIZE - 1) >> 7
    exp_packed_last = n_g128 << 3
    if p_shape[:-1] != m_shape[:-1]:
        raise ValueError(
            f"packed leading dims {tuple(p_shape[:-1])} != meta leading dims {tuple(m_shape[:-1])}"
        )
    if p_shape[-1] != exp_packed_last:
        raise ValueError(
            f"packed last dim {p_shape[-1]} != expected {exp_packed_last} for K={k_dim} (n_g128={n_g128})"
        )
    if m_shape[-1] != n_g128:
        raise ValueError(
            f"meta last dim {m_shape[-1]} != expected {n_g128} for K={k_dim}"
        )

    if p_ndim == 2:
        return 1, int(p_shape[0]), n_g128, True
    return int(p_shape[0]), int(p_shape[1]), n_g128, False


# ---------------------------------------------------------------------------
# 3. Pure-NumPy Bit-Exact Packers, Oracle Dequantizer & Exact Viterbi (Zero MLX!)
# ---------------------------------------------------------------------------

_DECODED_STATES_NP_CACHE: dict[tuple[int, bool], np.ndarray] = {}


def build_decoded_states_np(
    L: int,
    masks: tuple[int, int, int, int] | None = None,
    pal16: np.ndarray = PAL16_FP4,
) -> np.ndarray:
    """Build exact ``decoded_states[2^L]`` FP32 table matching the word-parallel decoder."""
    depth = _validate_depth(L)
    if masks is None and (pal16 is PAL16_FP4 or pal16 is PAL16_FP4_NORM):
        is_norm = pal16 is PAL16_FP4_NORM
        cached = _DECODED_STATES_NP_CACHE.get((depth, is_norm))
        if cached is not None:
            return cached
    pal_arr = np.asarray(pal16, dtype=np.float32)
    if pal_arr.shape != (16,):
        raise ValueError(f"pal16 must have shape (16,), got {pal_arr.shape}")
    eff_masks = MASKS_BY_L[depth] if masks is None else masks
    if len(eff_masks) != 4:
        raise ValueError(f"masks must have 4 elements, got {len(eff_masks)}")

    states = np.arange(1 << depth, dtype=np.uint32)
    slot = states & np.uint32(3)
    hist = states >> np.uint32(2)

    def _parity(mask: int) -> np.ndarray:
        y = hist & np.uint32(mask)
        y ^= y >> np.uint32(8)
        y ^= y >> np.uint32(4)
        y ^= y >> np.uint32(2)
        y ^= y >> np.uint32(1)
        return y & np.uint32(1)

    p = _parity(eff_masks[0]) | (_parity(eff_masks[1]) << np.uint32(1))
    bp = slot ^ (_parity(eff_masks[2]) | (_parity(eff_masks[3]) << np.uint32(1)))
    idx = (p << np.uint32(2)) | bp
    out = np.ascontiguousarray(pal_arr[idx], dtype=np.float32)
    if masks is None and (pal16 is PAL16_FP4 or pal16 is PAL16_FP4_NORM):
        out.setflags(write=False)
        _DECODED_STATES_NP_CACHE[(depth, pal16 is PAL16_FP4_NORM)] = out
    return out


def _pack_codes_k2_u32_np(codes: np.ndarray) -> np.ndarray:
    """Pack ``(..., T)`` 2-bit codes (``T`` multiple of 16) into ``(..., T // 16)`` ``uint32``."""
    arr = np.asarray(codes)
    if arr.ndim < 1 or arr.shape[-1] == 0 or arr.shape[-1] % 16 != 0:
        raise ValueError(f"codes last dim must be a positive multiple of 16, got {arr.shape}")
    orig = arr.shape[:-1]
    t_dim = int(arr.shape[-1])
    if arr.size == 0:
        return np.zeros((*orig, t_dim // 16), dtype=np.uint32)
    c = (arr.reshape(-1, t_dim // 16, 16).astype(np.uint32)) & np.uint32(3)
    shifts = (np.arange(16, dtype=np.uint32) * np.uint32(2))[None, None, :]
    out = np.bitwise_or.reduce(c << shifts, axis=-1)
    return np.ascontiguousarray(out.reshape(*orig, t_dim // 16), dtype=np.uint32)


def pack_xort_g128_np(
    codes: np.ndarray,
    boundary: np.ndarray,
    scales_f16: np.ndarray,
    *,
    L: int = DEFAULT_XORT_L,
) -> tuple[np.ndarray, np.ndarray]:
    """Pack ``(..., n_g128, 128)`` 2-bit codes, boundaries, and FP16 scales into ``xort_g128``.

    Supports both 2D weight prefix ``(N, n_g128, 128)`` and 3D ``(E, N, n_g128, 128)``.
    Returns contiguous ``(packed_u32, meta_u32)``.
    """
    depth = _validate_depth(L)
    codes_arr = np.asarray(codes)
    bnd_arr = np.asarray(boundary)
    sc_arr = np.asarray(scales_f16)
    if codes_arr.ndim not in (3, 4) or int(codes_arr.shape[-1]) != XORT_GROUP_SIZE:
        raise ValueError(
            f"codes must have shape (N, n_g128, 128) or (E, N, n_g128, 128), got {codes_arr.shape}"
        )
    prefix = codes_arr.shape[:-2]
    n_g128 = int(codes_arr.shape[-2])
    exp_meta_shape = (*prefix, n_g128)
    if bnd_arr.shape != exp_meta_shape:
        raise ValueError(f"boundary shape {bnd_arr.shape} != expected {exp_meta_shape}")
    if sc_arr.shape != exp_meta_shape:
        raise ValueError(f"scales_f16 shape {sc_arr.shape} != expected {exp_meta_shape}")

    packed = _pack_codes_k2_u32_np(codes_arr).reshape(*prefix, n_g128 * XORT_G128_PACKED_WORDS)
    bmask = np.uint32((1 << (depth - 2)) - 1)
    b_masked = bnd_arr.astype(np.uint32) & bmask
    sc_u16 = np.ascontiguousarray(sc_arr, dtype=np.float16).view(np.uint16).astype(np.uint32)
    meta = b_masked | (sc_u16 << np.uint32(16))
    return (
        np.ascontiguousarray(packed, dtype=np.uint32),
        np.ascontiguousarray(meta, dtype=np.uint32),
    )


def unpack_xort_g128_np(
    packed: np.ndarray,
    meta: np.ndarray,
    *,
    K: int,
    L: int = DEFAULT_XORT_L,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unpack ``xort_g128`` ``(packed, meta)`` into ``(codes_u8, boundary_u32, scales_f16)``."""
    e_dim, n_dim, n_g128, is_2d = validate_xort_g128_tensors(packed, meta, K=K, L=L)
    depth = _validate_depth(L)
    p_np = np.asarray(packed, dtype=np.uint32)
    m_np = np.asarray(meta, dtype=np.uint32)
    prefix = (n_dim,) if is_2d else (e_dim, n_dim)

    w = p_np.reshape(*prefix, n_g128, XORT_G128_PACKED_WORDS)
    shifts = (np.arange(16, dtype=np.uint32) * np.uint32(2)).reshape((1,) * (len(prefix) + 2) + (16,))
    codes = ((w[..., None] >> shifts) & np.uint32(3)).astype(np.uint8).reshape(
        *prefix, n_g128, XORT_GROUP_SIZE
    )
    bmask = np.uint32((1 << (depth - 2)) - 1)
    bnd = (m_np & bmask).astype(np.uint32)
    scales_f16 = (m_np >> np.uint32(16)).astype(np.uint16).view(np.float16)
    return (
        np.ascontiguousarray(codes, dtype=np.uint8),
        np.ascontiguousarray(bnd, dtype=np.uint32),
        np.ascontiguousarray(scales_f16, dtype=np.float16),
    )


def _decode_stream_np(words_ext: np.ndarray, T: int, ds: np.ndarray, state_mask: int) -> np.ndarray:
    """Decode ``T`` weights from ``(..., n_words + 1)`` uint32 bitstream using ``ds[2^L]``."""
    out = np.empty(words_ext.shape[:-1] + (T,), dtype=np.float32)
    sm = np.uint32(state_mask)
    for t in range(T):
        pos = 2 * t
        wi = pos >> 5
        sh = pos & 31
        if sh <= 16:
            q = (words_ext[..., wi] >> np.uint32(sh)) & sm
        else:
            q = (
                (words_ext[..., wi] >> np.uint32(sh))
                | (words_ext[..., wi + 1] << np.uint32(32 - sh))
            ) & sm
        out[..., t] = ds[q]
    return out


def dequantize_xor_trellis_np(
    packed: np.ndarray,
    meta: np.ndarray,
    *,
    K: int,
    L: int = DEFAULT_XORT_L,
    pal16: np.ndarray = PAL16_FP4,
) -> np.ndarray:
    """Pure-NumPy bit-exact FP32 scalar oracle dequantizer for ``xort_g128`` weights.

    Supports both 2D ``(N, n_g128*8)`` -> ``(N, K)`` and 3D ``(E, N, n_g128*8)`` -> ``(E, N, K)``,
    including non-aligned ``K % 128 != 0`` and empty leading dims.
    """
    e_dim, n_dim, n_g128, is_2d = validate_xort_g128_tensors(packed, meta, K=K, L=L)
    k_dim = int(K)
    depth = _validate_depth(L)
    out_shape = (n_dim, k_dim) if is_2d else (e_dim, n_dim, k_dim)
    if e_dim == 0 or n_dim == 0:
        return np.zeros(out_shape, dtype=np.float32)

    p_np = np.asarray(packed, dtype=np.uint32).reshape(e_dim, n_dim, n_g128, XORT_G128_PACKED_WORDS)
    m_np = np.asarray(meta, dtype=np.uint32).reshape(e_dim, n_dim, n_g128)
    ds = build_decoded_states_np(depth, MASKS_BY_L[depth], pal16)
    bmask = np.uint32((1 << (depth - 2)) - 1)
    smask = (1 << depth) - 1
    bnd = m_np & bmask
    sc = (m_np >> np.uint32(16)).astype(np.uint16).view(np.float16).astype(np.float32)
    w_ext = np.concatenate([p_np, bnd[..., None]], axis=-1)
    out = _decode_stream_np(w_ext, XORT_GROUP_SIZE, ds, smask) * sc[..., None]
    out_trimmed = out.reshape(e_dim, n_dim, n_g128 * XORT_GROUP_SIZE)[:, :, :k_dim]
    if is_2d:
        return np.ascontiguousarray(out_trimmed[0], dtype=np.float32)
    return np.ascontiguousarray(out_trimmed, dtype=np.float32)


def _normalize_omega_block_np(
    w_blk: np.ndarray,
    om_blk: np.ndarray,
    *,
    d_min: float,
    d_max: float,
    normalize_omega: bool,
) -> np.ndarray:
    """Per-block ``H_ii`` normalization guaranteeing bounded path-metric spread across 128 steps."""
    om = np.asarray(om_blk, dtype=np.float64)
    if not np.all(np.isfinite(om)):
        raise ValueError("omega / h_diag must contain only finite values")
    if np.any(om < 0.0):
        raise ValueError("omega / h_diag must be non-negative")
    if not normalize_omega:
        return om
    om_sum = float(np.sum(om))
    if om_sum <= 0.0:
        return np.ones_like(om, dtype=np.float64)
    span = max(float(d_max - d_min), 1e-6)
    mid = 0.5 * float(d_min + d_max)
    step_bound = om * span * (2.0 * np.abs(w_blk.astype(np.float64) - mid) + 0.5 * span)
    total_bound = float(np.sum(step_bound))
    om_mean = om_sum / float(XORT_GROUP_SIZE)
    scale = max(om_mean, total_bound / 32768.0, 1e-30)
    return om / scale


def viterbi_encode_xor_trellis_np(
    w_blocks: np.ndarray,
    omega: np.ndarray | None = None,
    *,
    L: int = 12,
    pal16: np.ndarray = PAL16_FP4,
    decoded_states: np.ndarray | None = None,
    normalize_omega: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact pure-NumPy FP64 Viterbi encoder for ``(n_blocks, 128)`` weights (CPU fallback & oracle).

    Returns ``(recon_f32, codes_u8, bnd_u32)`` bit-exact with `dequantize_xor_trellis_np`.
    """
    depth = _validate_depth(L)
    wb = np.asarray(w_blocks, dtype=np.float32)
    if wb.ndim != 2 or int(wb.shape[1]) != XORT_GROUP_SIZE:
        raise ValueError(f"w_blocks must have shape (n_blocks, 128), got {wb.shape}")
    if not np.all(np.isfinite(wb)):
        raise ValueError("w_blocks must contain only finite values")

    n_blocks = int(wb.shape[0])
    if n_blocks == 0:
        return (
            np.zeros((0, XORT_GROUP_SIZE), dtype=np.float32),
            np.zeros((0, XORT_GROUP_SIZE), dtype=np.uint8),
            np.zeros((0,), dtype=np.uint32),
        )

    if decoded_states is None:
        ds_f32 = build_decoded_states_np(depth, MASKS_BY_L[depth], pal16)
    else:
        ds_f32 = np.asarray(decoded_states, dtype=np.float32)
        if ds_f32.shape != (1 << depth,):
            raise ValueError(
                f"decoded_states must have shape ({1 << depth},) for L={depth}, got {ds_f32.shape}"
            )
    ds_f64 = ds_f32.astype(np.float64)
    d_min = float(np.min(ds_f64))
    d_max = float(np.max(ds_f64))

    if omega is None:
        om_2d = np.ones((n_blocks, XORT_GROUP_SIZE), dtype=np.float64)
    else:
        om_arr = np.asarray(omega, dtype=np.float64)
        if om_arr.ndim == 1:
            if int(om_arr.shape[0]) != XORT_GROUP_SIZE:
                raise ValueError(f"1D omega must have shape (128,), got {om_arr.shape}")
            om_2d = np.broadcast_to(om_arr[None, :], (n_blocks, XORT_GROUP_SIZE))
        elif om_arr.ndim == 2:
            if om_arr.shape != (n_blocks, XORT_GROUP_SIZE):
                raise ValueError(
                    f"2D omega shape {om_arr.shape} != expected {(n_blocks, XORT_GROUP_SIZE)}"
                )
            om_2d = om_arr
        else:
            raise ValueError(f"omega must be 1D (128,) or 2D (n_blocks, 128), got {om_arr.shape}")
        if not np.all(np.isfinite(om_2d)):
            raise ValueError("omega / h_diag must contain only finite values")
        if np.any(om_2d < 0.0):
            raise ValueError("omega / h_diag must be non-negative")

    n_states = 1 << (depth - 2)
    n_q = n_states >> 2
    ds_4p = ds_f64.reshape(4, n_states)
    idx_p = np.arange(n_states, dtype=np.intp)

    recon_out = np.empty((n_blocks, XORT_GROUP_SIZE), dtype=np.float32)
    codes_out = np.empty((n_blocks, XORT_GROUP_SIZE), dtype=np.uint8)
    bnd_out = np.empty((n_blocks,), dtype=np.uint32)

    for b in range(n_blocks):
        w_b = wb[b].astype(np.float64)
        om_b = _normalize_omega_block_np(
            w_b, om_2d[b], d_min=d_min, d_max=d_max, normalize_omega=normalize_omega
        )
        a_cur = np.zeros((n_states,), dtype=np.float64)
        bp = np.empty((XORT_GROUP_SIZE, n_states), dtype=np.uint8)

        for t in range(XORT_GROUP_SIZE - 1, 0, -1):
            wt = float(w_b[t])
            omt = float(om_b[t])
            base = np.repeat(a_cur.reshape(4, n_q), 4, axis=1)
            if normalize_omega:
                w_clip = min(max(wt, d_min), d_max)
                step_err = (ds_4p - w_clip) * (ds_4p + (w_clip - 2.0 * wt))
            else:
                df = ds_4p - wt
                step_err = df * df
            cost = base + omt * step_err
            h_best = np.argmin(cost, axis=0)
            a_cur = cost[h_best, idx_p]
            a_cur -= float(np.min(a_cur))
            bp[t] = h_best.astype(np.uint8)

        w0 = float(w_b[0])
        om0 = float(om_b[0])
        base0 = np.repeat(a_cur.reshape(4, n_q), 4, axis=1)
        if normalize_omega:
            w0_clip = min(max(w0, d_min), d_max)
            step0 = (ds_4p - w0_clip) * (ds_4p + (w0_clip - 2.0 * w0))
        else:
            df0 = ds_4p - w0
            step0 = df0 * df0
        cost0 = base0 + om0 * step0
        s = int(np.argmin(cost0.reshape(-1)))

        for t in range(XORT_GROUP_SIZE):
            recon_out[b, t] = ds_f32[s]
            codes_out[b, t] = np.uint8(s & 3)
            suf = s >> 2
            if t + 1 < XORT_GROUP_SIZE:
                h = int(bp[t + 1, suf])
                s = (h << (depth - 2)) | suf
            else:
                bnd_out[b] = np.uint32(suf)

    return recon_out, codes_out, bnd_out


# ---------------------------------------------------------------------------
# 4. Lazy MLX Runtime Helpers & Metal Source Templates (Zero Eager Import!)
# ---------------------------------------------------------------------------


_MX_MOD: Any | None = None
_METAL_AVAILABLE: bool | None = None
_DTYPE_TAG_MAP: dict[Any, str] | None = None


def _import_mlx() -> Any:
    global _MX_MOD, _DTYPE_TAG_MAP
    if _MX_MOD is None:
        import mlx.core as mx

        _MX_MOD = mx
        _DTYPE_TAG_MAP = {
            mx.float16: "f16",
            mx.bfloat16: "bf16",
            mx.float32: "f32",
        }
    return _MX_MOD


def _cpu_only_env() -> bool:
    val = os.environ.get("FAST_SILICON_CPU_ONLY")
    if not val:
        return False
    return val.strip().lower() in ("1", "true", "yes", "on")


def _metal_active(mx: Any | None = None) -> bool:
    if _cpu_only_env():
        return False
    if mx is None:
        mx = _import_mlx()
    global _METAL_AVAILABLE
    if _METAL_AVAILABLE is None:
        _METAL_AVAILABLE = bool(mx.metal.is_available())
    return _METAL_AVAILABLE and mx.default_device() == mx.gpu


def _resolve_mlx_dtype(mx: Any, dtype: Any | None, *, default_bf16: bool = True) -> Any:
    if dtype is None:
        return mx.bfloat16 if default_bf16 else mx.float32
    if isinstance(dtype, str):
        key = dtype.strip().lower()
        mapping = {
            "bfloat16": mx.bfloat16,
            "bf16": mx.bfloat16,
            "float16": mx.float16,
            "f16": mx.float16,
            "float32": mx.float32,
            "f32": mx.float32,
        }
        if key not in mapping:
            raise ValueError(
                f"Unsupported dtype={dtype!r}; expected float16, bfloat16, or float32"
            )
        return mapping[key]
    if dtype in (mx.float16, mx.bfloat16, mx.float32):
        return dtype
    raise ValueError(f"Unsupported dtype {dtype}; expected float16, bfloat16, or float32")


def _dtype_tag(mx: Any, dtype: Any) -> str:
    tag = _DTYPE_TAG_MAP.get(dtype) if _DTYPE_TAG_MAP is not None else None
    if tag is not None:
        return tag
    if dtype == mx.float16:
        return "f16"
    if dtype == mx.bfloat16:
        return "bf16"
    if dtype == mx.float32:
        return "f32"
    raise ValueError(f"Unsupported dtype {dtype}; expected float16, bfloat16, or float32")


def _build_pal256_h2_np() -> np.ndarray:
    arr = np.empty((256, 2), dtype=np.float16)
    for idx8 in range(256):
        pn = idx8 & 0xF
        bn = (idx8 >> 4) & 0xF
        arr[idx8, 0] = np.float16(FP4_PALETTES[pn & 3, bn & 3])
        arr[idx8, 1] = np.float16(FP4_PALETTES[(pn >> 2) & 3, (bn >> 2) & 3])
    return arr


def _build_pal256_h2_literal() -> str:
    elems: list[str] = []
    for idx8 in range(256):
        pn = idx8 & 0xF
        bn = (idx8 >> 4) & 0xF
        v0 = float(FP4_PALETTES[pn & 3, bn & 3])
        v1 = float(FP4_PALETTES[(pn >> 2) & 3, (bn >> 2) & 3])
        elems.append(f"half2({v0:.1f}h, {v1:.1f}h)")
    return ", ".join(elems)


_DECODE_HEADER_CACHE: str | None = None
_PAL256_F16_DEV_CACHE: Any | None = None
_PARAMS_U32_CACHE: dict[tuple[int, ...], Any] = {}
_LHS_REPEAT_CACHE: dict[tuple[int, int], Any] = {}
_DUMMY_U32_CACHE: Any | None = None
_DS_MX_CACHE: dict[tuple[int, bool], Any] = {}
_PAL16_MX_CACHE: dict[bool, Any] = {}

_QMV_KERNELS: dict[tuple[Any, ...], Any] = {}
_RTILE4_KERNELS: dict[tuple[int, str], Any] = {}
_DEQUANT_KERNELS: dict[tuple[Any, ...], Any] = {}
_DEQUANT_ACTIVE_KERNELS: dict[tuple[Any, ...], Any] = {}
_VITERBI_KERNELS: dict[int, Any] = {}
_SELECT_PACK_KERNEL: Any | None = None


def _get_decode_header() -> str:
    global _DECODE_HEADER_CACHE
    if _DECODE_HEADER_CACHE is not None:
        return _DECODE_HEADER_CACHE
    pal_lit = _build_pal256_h2_literal()
    _DECODE_HEADER_CACHE = f"""
#include <metal_stdlib>
using namespace metal;

constant half2 PAL256_H2[256] = {{ {pal_lit} }};

inline float4 load_x4(const device half* p) {{
    half4 h = *(const device half4*)p;
    return float4(float(h.x), float(h.y), float(h.z), float(h.w));
}}

inline float4 load_x4(const constant half* p) {{
    half4 h = *(const constant half4*)p;
    return float4(float(h.x), float(h.y), float(h.z), float(h.w));
}}

inline float4 load_x4(const device bfloat16_t* p) {{
    uint2 raw = *(const device uint2*)p;
    return float4(
        as_type<float>(raw.x << 16),
        as_type<float>(raw.x & 0xFFFF0000u),
        as_type<float>(raw.y << 16),
        as_type<float>(raw.y & 0xFFFF0000u)
    );
}}

inline float4 load_x4(const constant bfloat16_t* p) {{
    uint2 raw = *(const constant uint2*)p;
    return float4(
        as_type<float>(raw.x << 16),
        as_type<float>(raw.x & 0xFFFF0000u),
        as_type<float>(raw.y << 16),
        as_type<float>(raw.y & 0xFFFF0000u)
    );
}}

inline float4 load_x4(const device float* p) {{
    return *(const device float4*)p;
}}

inline float4 load_x4(const constant float* p) {{
    return *(const constant float4*)p;
}}

inline half4 xort_load_h4(const device half* p) {{
    return *(const device half4*)p;
}}

inline half4 xort_load_h4(const constant half* p) {{
    return *(const constant half4*)p;
}}

inline half4 xort_load_h4(const device bfloat16_t* p) {{
    uint2 raw = *(const device uint2*)p;
    return half4(
        half(as_type<float>(raw.x << 16)),
        half(as_type<float>(raw.x & 0xFFFF0000u)),
        half(as_type<float>(raw.y << 16)),
        half(as_type<float>(raw.y & 0xFFFF0000u))
    );
}}

inline half4 xort_load_h4(const constant bfloat16_t* p) {{
    uint2 raw = *(const constant uint2*)p;
    return half4(
        half(as_type<float>(raw.x << 16)),
        half(as_type<float>(raw.x & 0xFFFF0000u)),
        half(as_type<float>(raw.y << 16)),
        half(as_type<float>(raw.y & 0xFFFF0000u))
    );
}}

inline half4 xort_load_h4(const device float* p) {{
    return half4(*(const device float4*)p);
}}

inline half4 xort_load_h4(const constant float* p) {{
    return half4(*(const constant float4*)p);
}}

inline uint4 xort_load_u4(const device uint* p) {{
    return *(const device uint4*)p;
}}

inline uint4 xort_load_u4(const constant uint* p) {{
    return *(const constant uint4*)p;
}}

inline half2 xort_load_h2(const device half* p, uint idx) {{
    return ((const device half2*)p)[idx];
}}

inline half2 xort_load_h2(const constant half* p, uint idx) {{
    return ((const constant half2*)p)[idx];
}}

inline half2 xort_load_h2(const device half2* p, uint idx) {{
    return p[idx];
}}

inline half2 xort_load_h2(const constant half2* p, uint idx) {{
    return p[idx];
}}

template <typename T>
inline float4 load_x4_masked(const device T* x_base, uint col, uint K) {{
    if (((K & 3u) == 0u) && (col + 4u <= K)) {{
        return load_x4(x_base + col);
    }}
    return float4(
        (col + 0u < K) ? float(x_base[col + 0u]) : 0.0f,
        (col + 1u < K) ? float(x_base[col + 1u]) : 0.0f,
        (col + 2u < K) ? float(x_base[col + 2u]) : 0.0f,
        (col + 3u < K) ? float(x_base[col + 3u]) : 0.0f
    );
}}

template <typename T>
inline float4 load_x4_masked(const constant T* x_base, uint col, uint K) {{
    if (((K & 3u) == 0u) && (col + 4u <= K)) {{
        return load_x4(x_base + col);
    }}
    return float4(
        (col + 0u < K) ? float(x_base[col + 0u]) : 0.0f,
        (col + 1u < K) ? float(x_base[col + 1u]) : 0.0f,
        (col + 2u < K) ? float(x_base[col + 2u]) : 0.0f,
        (col + 3u < K) ? float(x_base[col + 3u]) : 0.0f
    );
}}

inline void xort_u64_l16(uint w_lo, uint w_hi, thread uint& P, thread uint& Bp) {{
    ulong S = ulong(w_lo) | (ulong(w_hi) << 32u);
    uint s1  = uint(S >>  1u);
    uint s2  = uint(S >>  2u);
    uint s4  = uint(S >>  4u);
    uint s5  = uint(S >>  5u);
    uint s7  = uint(S >>  7u);
    uint s9  = uint(S >>  9u);
    uint s11 = uint(S >> 11u);
    uint s13 = uint(S >> 13u);
    uint s14 = uint(S >> 14u);
    P = s2 ^ s5 ^ s9 ^ s14;
    uint t7_11 = s7 ^ s11;
    uint q0 = s4 ^ s13 ^ t7_11;
    uint q1 = s1 ^ s14 ^ t7_11;
    Bp = w_lo ^ ((q0 & 0x55555555u) | (q1 & 0xAAAAAAAAu));
}}

inline void xort_u64_l14(uint w_lo, uint w_hi, thread uint& P, thread uint& Bp) {{
    ulong S = ulong(w_lo) | (ulong(w_hi) << 32u);
    P = uint(S >> 2u) ^ uint(S >> 5u) ^ uint(S >> 9u);
    uint t7_11 = uint(S >> 7u) ^ uint(S >> 11u);
    uint q0 = uint(S >> 4u) ^ uint(S >> 13u) ^ t7_11;
    uint q1 = uint(S >> 1u) ^ t7_11;
    Bp = w_lo ^ ((q0 & 0x55555555u) | (q1 & 0xAAAAAAAAu));
}}

inline void xort_u64_l12(uint w_lo, uint w_hi, thread uint& P, thread uint& Bp) {{
    ulong S = ulong(w_lo) | (ulong(w_hi) << 32u);
    uint s2  = uint(S >>  2u);
    uint s3  = uint(S >>  3u);
    uint s5  = uint(S >>  5u);
    uint s7  = uint(S >>  7u);
    uint s8  = uint(S >>  8u);
    uint s10 = uint(S >> 10u);
    uint s2_10 = s2 ^ s10;
    P  = s2_10 ^ s3 ^ s7;
    Bp = w_lo ^ s2_10 ^ s5 ^ s8;
}}
"""
    return _DECODE_HEADER_CACHE


def _get_pal256_f16_dev(mx: Any) -> Any:
    """4 KiB page-aligned device ``half2[256]`` LUT (2048 ``float16``, active prefix ``[:512]``).

    Allocating a full 4 KiB page prevents small-buffer slab aliasing with ``params``/``indices``
    and keeps ``pal_dev`` in ``device`` L1 cache (~116 GB/s MoE vs ~105 GB/s unpadded 1 KiB).
    """
    global _PAL256_F16_DEV_CACHE
    if _PAL256_F16_DEV_CACHE is None:
        buf = np.zeros((2048,), dtype=np.float16)
        buf[:512] = _build_pal256_h2_np().reshape(512)
        dev = mx.array(buf, dtype=mx.float16)
        mx.eval(dev)  # guard: allow-eval
        _PAL256_F16_DEV_CACHE = dev
    return _PAL256_F16_DEV_CACHE


def _get_u32_params(mx: Any, *vals: int) -> Any:
    arr = _PARAMS_U32_CACHE.get(vals)
    if arr is None:
        key = tuple(int(v) for v in vals)
        arr = _PARAMS_U32_CACHE.get(key)
        if arr is None:
            arr = mx.array(list(key), dtype=mx.uint32)
            mx.eval(arr)  # guard: allow-eval
            if len(_PARAMS_U32_CACHE) < 512:
                _PARAMS_U32_CACHE[key] = arr
    return arr


def _get_dummy_u32(mx: Any) -> Any:
    global _DUMMY_U32_CACHE
    if _DUMMY_U32_CACHE is None:
        _DUMMY_U32_CACHE = mx.zeros((1,), dtype=mx.uint32)
        mx.eval(_DUMMY_U32_CACHE)  # guard: allow-eval
    return _DUMMY_U32_CACHE


def _get_lhs_repeat(mx: Any, b_dim: int, top_k: int) -> Any:
    key = (int(b_dim), int(top_k))
    arr = _LHS_REPEAT_CACHE.get(key)
    if arr is None:
        arr = mx.repeat(mx.arange(b_dim, dtype=mx.uint32), top_k)
        mx.eval(arr)  # guard: allow-eval
        if len(_LHS_REPEAT_CACHE) < 128:
            _LHS_REPEAT_CACHE[key] = arr
    return arr


def _get_decoded_states_mx(mx: Any, L: int, *, normalized: bool = False) -> Any:
    key = (int(L), bool(normalized))
    arr = _DS_MX_CACHE.get(key)
    if arr is None:
        pal = PAL16_FP4_NORM if normalized else PAL16_FP4
        ds_np = build_decoded_states_np(L, MASKS_BY_L[L], pal)
        arr = mx.array(ds_np, dtype=mx.float32)  # guard: allow-fp32
        mx.eval(arr)  # guard: allow-eval
        _DS_MX_CACHE[key] = arr
    return arr


def _get_pal16_mx(mx: Any, *, normalized: bool = False) -> Any:
    key = bool(normalized)
    arr = _PAL16_MX_CACHE.get(key)
    if arr is None:
        pal = PAL16_FP4_NORM if key else PAL16_FP4
        arr = mx.array(pal, dtype=mx.float32)  # guard: allow-fp32
        mx.eval(arr)  # guard: allow-eval
        _PAL16_MX_CACHE[key] = arr
    return arr


_ORIG_APPLE_GPU_GENERATION = _hw_check.apple_gpu_generation
_ORIG_PROBE_HOST_HARDWARE = _hw_check.probe_host_hardware
_APPLE_GPU_GEN_CACHE: tuple[int | None] | None = None


def _cached_apple_gpu_generation() -> int | None:
    """Return cached Apple Metal GPU family generation (monkeypatch-safe).

    Stores a 1-tuple so ``None`` (unknown/non-Apple) is distinguished from an unset cache,
    and bypasses the cache without poisoning it whenever ``apple_gpu_generation`` or
    ``hw_check.probe_host_hardware`` is monkeypatched.
    """
    global _APPLE_GPU_GEN_CACHE
    fn = apple_gpu_generation
    hc_fn = _hw_check.apple_gpu_generation
    hc_probe = _hw_check.probe_host_hardware
    if (
        fn is _ORIG_APPLE_GPU_GENERATION
        and hc_fn is _ORIG_APPLE_GPU_GENERATION
        and hc_probe is _ORIG_PROBE_HOST_HARDWARE
    ):
        cached = _APPLE_GPU_GEN_CACHE
        if cached is not None:
            return cached[0]
        try:
            val = fn()
        except Exception:
            val = None
        _APPLE_GPU_GEN_CACHE = (val,)
        return val
    try:
        target = fn if fn is not _ORIG_APPLE_GPU_GENERATION else hc_fn
        return target()
    except Exception:
        return None


def _select_xort_k_lanes(k_dim: int) -> int:
    """Select power-of-2 K-reduction lanes (multiple of 2) matching Apple Silicon QMV peak."""
    n_g128 = (k_dim + XORT_GROUP_SIZE - 1) // XORT_GROUP_SIZE
    if n_g128 <= 1:
        return 2
    if n_g128 <= 3:
        return 4
    return 8


def _select_xort_rn(
    gpu_gen: int | None,
    eff_lut: str,
    n_dim: int,
    m_tokens: int,
) -> int:
    """Select QMV output-row unroll factor ``RN`` (``1`` vs ``2``) by chip, LUT, ``N``, and ``M``.

    Only single-token decode (``m_tokens == 1``) switches to ``RN=1``:
      - Apple9 (``gpu_gen == 9``): ``RN=1`` for ``dev_h2``.
      - Apple10+ (``gpu_gen >= 10``): ``RN=1`` for ``tg_h2`` when ``1 <= n_dim <= 4096``.
    Multi-token calls, unknown/older GPUs, and invalid/non-positive dimensions stay on ``RN=2``.
    """
    if isinstance(m_tokens, (bool, np.bool_)) or m_tokens != 1:
        return 2
    if gpu_gen is None or isinstance(gpu_gen, (bool, np.bool_)):
        return 2
    if isinstance(n_dim, (bool, np.bool_)) or n_dim <= 0:
        return 2
    if gpu_gen == 9 and eff_lut == "dev_h2":
        return 1
    if gpu_gen >= 10 and eff_lut == "tg_h2" and n_dim <= 4096:
        return 1
    return 2


# ---------------------------------------------------------------------------
# 5. High-Speed Metal QMV / Gather-QMM Kernels (`dev_h2` & `tg_h2`)
# ---------------------------------------------------------------------------


def _get_qmv_kernel(
    mx: Any,
    *,
    L: int,
    lut_kind: str,
    k_lanes: int,
    rn: int,
    tg_simds: int,
    k_aligned: bool,
    dtype_tag: str,
) -> Any:
    key = (L, lut_kind, k_lanes, rn, tg_simds, k_aligned, dtype_tag)
    kern = _QMV_KERNELS.get(key)
    if kern is not None:
        return kern

    subs_per_simd = 32 // k_lanes
    k_lanes_shift = int(math.log2(k_lanes))
    groups_per_step = k_lanes // 2
    tg_threads = tg_simds * 32
    wfn = f"xort_u64_l{L}"
    bmask_hex = {16: "0x3FFFu", 14: "0xFFFu", 12: "0x3FFu"}[L]

    if lut_kind == "tg_h2":
        tg_setup = f"""
    threadgroup half2 pal_tg[256];
    for (uint i = tid_in_tg; i < 256u; i += {tg_threads}u) {{
        pal_tg[i] = PAL256_H2[i];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
"""
        lut_expr = lambda idx: f"pal_tg[{idx}]"
        in_names = ["x", "packed", "meta", "lhs_indices", "rhs_indices", "params"]
    else:
        tg_setup = ""
        # Native `half2` L1 load from 4 KiB-padded device buffer (`pal_dev[:512]` active 1 KiB).
        lut_expr = lambda idx: f"xort_load_h2(pal_dev, {idx})"
        in_names = ["x", "packed", "meta", "pal_dev", "lhs_indices", "rhs_indices", "params"]

    row_decls = "\n".join(f"    uint r{r}_idx = min(row0 + {r}u, N - 1u);" for r in range(rn))
    acc_decls = "    float " + ", ".join(f"acc{r} = 0.0f" for r in range(rn)) + ";"

    load_lines: list[str] = []
    for r in range(rn):
        load_lines.append(
            f"        auto p_{r} = w_exp + ((size_t)r{r}_idx * n_g128 + g_clamped) * 8u;"
        )
        load_lines.append(f"        uint4 qv_{r} = xort_load_u4(p_{r} + sub2 * 4u);")
        load_lines.append(
            f"        uint w0_{r} = qv_{r}.x, w1_{r} = qv_{r}.y, w2_{r} = qv_{r}.z, w3_{r} = qv_{r}.w;"
        )
        load_lines.append(
            f"        uint meta_{r} = meta_exp[(size_t)r{r}_idx * n_g128 + g_clamped];"
        )
        load_lines.append(f"        uint peer_w0_{r} = simd_shuffle_xor(w0_{r}, 1u);")
        load_lines.append(
            f"        uint wnext_{r} = (sub2 == 0u) ? peer_w0_{r} : (meta_{r} & {bmask_hex});"
        )
        load_lines.append(
            f"        float sc_{r} = float(as_type<half>(ushort(meta_{r} >> 16)));"
        )

    acc_cond = "g_valid" if k_aligned else "g_valid && (col_base < K)"
    dec_lines: list[str] = [f"        if ({acc_cond}) {{"]
    for r in range(rn):
        dec_lines.append(f"            float4 dot4_{r} = float4(0.0f);")
    comps = ("x", "y", "z", "w")
    for wi in range(4):
        dec_lines.append(f"        {{ // w{wi}")
        for r in range(rn):
            w_lo = f"w{wi}_{r}"
            w_hi = f"w{wi + 1}_{r}" if wi < 3 else f"wnext_{r}"
            dec_lines.append(f"            uint P_{r}, Bp_{r}; {wfn}({w_lo}, {w_hi}, P_{r}, Bp_{r});")
            dec_lines.append(
                f"            uchar4 ie_{r} = as_type<uchar4>((P_{r} & 0x0F0F0F0Fu) | ((Bp_{r} & 0x0F0F0F0Fu) << 4u));"
            )
            dec_lines.append(
                f"            uchar4 io_{r} = as_type<uchar4>(((P_{r} >> 4u) & 0x0F0F0F0Fu) | (Bp_{r} & 0xF0F0F0F0u));"
            )
        for ci in range(4):
            col_off = wi * 16 + ci * 4
            cc = comps[ci]
            if k_aligned:
                dec_lines.append(f"            {{ float4 xv = load_x4(x_lane + {col_off}u);")
            else:
                dec_lines.append(
                    f"            {{ float4 xv = load_x4_masked(x_ptr, col_base + {col_off}u, K);"
                )
            for r in range(rn):
                dec_lines.append(
                    f"                half2 a_{r} = {lut_expr(f'ie_{r}.{cc}')}; half2 b_{r} = {lut_expr(f'io_{r}.{cc}')};"
                )
                dec_lines.append(
                    f"                dot4_{r} = fma(float4(float(a_{r}.x), float(a_{r}.y), float(b_{r}.x), float(b_{r}.y)), xv, dot4_{r});"
                )
            dec_lines.append("            }")
        dec_lines.append("        }")

    for r in range(rn):
        dec_lines.append(
            f"            float ds_{r} = (dot4_{r}.x + dot4_{r}.y) + (dot4_{r}.z + dot4_{r}.w);"
        )
        dec_lines.append(f"            acc{r} = fma(ds_{r}, sc_{r}, acc{r});")
    dec_lines.append("        }")

    if k_lanes == 32:
        reduce_code = "\n".join(f"    acc{r} = simd_sum(acc{r});" for r in range(rn))
    else:
        rlines: list[str] = []
        step = k_lanes >> 1
        while step >= 1:
            for r in range(rn):
                rlines.append(f"    acc{r} += simd_shuffle_xor(acc{r}, {step});")
            step >>= 1
        reduce_code = "\n".join(rlines)

    stores = "\n".join(
        f"        if (row0 + {r}u < N) y_ptr[row0 + {r}u] = static_cast<T>(acc{r});"
        for r in range(rn)
    )

    src = f"""
    constexpr uint K_LANES = {k_lanes}u;
    constexpr uint SUBS_PER_SIMD = {subs_per_simd}u;
    constexpr uint RN = {rn}u;

    uint N = params[0];
    uint K = params[1];
    uint M_tasks = params[2];
    uint task_idx = threadgroup_position_in_grid.y;
    if (task_idx >= M_tasks) return;

    uint tid_in_tg = thread_position_in_threadgroup.x;
    uint simd_id = tid_in_tg >> 5;
    uint lane = thread_index_in_simdgroup;
    uint lane_k = lane & (K_LANES - 1u);
    uint sub_in_simd = lane >> {k_lanes_shift}u;
{tg_setup}
    uint row_block = (threadgroup_position_in_grid.x * {tg_simds}u + simd_id) * SUBS_PER_SIMD + sub_in_simd;
    uint row0 = row_block * RN;
{row_decls}
    uint tok = lhs_indices[task_idx];
    uint exp = rhs_indices[task_idx];
    uint n_g128 = (K + 127u) >> 7;
    uint sub2 = lane_k & 1u;
    uint g_in_step = lane_k >> 1;
    auto w_exp = packed + (size_t)exp * ((size_t)N * n_g128 * 8u);
    auto meta_exp = meta + (size_t)exp * ((size_t)N * n_g128);
    auto x_ptr = x + (size_t)tok * K;
{acc_decls}
    for (uint g_base = 0u; g_base < n_g128; g_base += {groups_per_step}u) {{
        uint g = g_base + g_in_step;
        bool g_valid = (g < n_g128);
        uint g_clamped = g_valid ? g : 0u;
        uint col_base = g_clamped * 128u + sub2 * 64u;
        auto x_lane = x_ptr + col_base;
        (void)x_lane;
{chr(10).join(load_lines)}
{chr(10).join(dec_lines)}
    }}
{reduce_code}
    if (lane_k == 0u && row0 < N) {{
        device T* y_ptr = out + (size_t)task_idx * N;
{stores}
    }}
"""
    kern = mx.fast.metal_kernel(
        name=f"xort_g128_qmv_l{L}_{lut_kind}_kl{k_lanes}_rn{rn}_sg{tg_simds}_al{int(k_aligned)}_{dtype_tag}",
        input_names=in_names,
        output_names=["out"],
        source=src,
        header=_get_decode_header(),
        ensure_row_contiguous=True,
    )
    _QMV_KERNELS[key] = kern
    return kern


def _get_rtile4_kernel(
    mx: Any,
    *,
    L: int,
    dtype_tag: str,
) -> Any:
    """Zero-spill ``R_tile=4`` dense verify QMM kernel for ``xort_g128`` (``L in {12, 14}``)."""
    if L not in (12, 14):
        raise ValueError(f"xort R_tile=4 kernel only supports L in (12, 14), got L={L}")
    key = (int(L), dtype_tag)
    kern = _RTILE4_KERNELS.get(key)
    if kern is not None:
        return kern

    tg_simds = 4
    tg_threads = tg_simds * 32
    wfn = f"xort_u64_l{L}"
    bmask_hex = {14: "0xFFFu", 12: "0x3FFu"}[L]
    comps = ("x", "y", "z", "w")

    # Combine `threadgroup half4 x_tg[4][128]` staging (eliminates 4x BF16->FP16 unpacks and
    # 16 pointer GPRs) with a non-unrolled shift-register `wi` loop for strictly 0 B Mach-O
    # stack spill on Apple9 & Apple10.
    dec_lines: list[str] = [
        "        uint cw0 = w0, cw1 = w1, cw2 = w2, cw3 = w3;",
        "        #pragma clang loop unroll(disable)",
        "        for (uint wi = 0u; wi < 4u; ++wi) {",
        f"            uint P, Bp; {wfn}(cw0, cw1, P, Bp);",
        "            cw0 = cw1; cw1 = cw2; cw2 = cw3; cw3 = wnext;",
        "            uchar4 ie = as_type<uchar4>((P & 0x0F0F0F0Fu) | ((Bp & 0x0F0F0F0Fu) << 4u));",
        "            uchar4 io = as_type<uchar4>(((P >> 4u) & 0x0F0F0F0Fu) | (Bp & 0xF0F0F0F0u));",
        "            uint v_base = x_idx_base + (wi << 2);",
    ]
    for ci in range(4):
        cc = comps[ci]
        dec_lines.append("            {")
        dec_lines.append(f"                half2 a = pal_tg[ie.{cc}]; half2 b = pal_tg[io.{cc}];")
        for m in range(4):
            dec_lines.append(
                f"                {{ half4 xh = x_tg[{m}][v_base + {ci}u];"
                f" dh0_{m} = fma(a, xh.xy, dh0_{m}); dh1_{m} = fma(b, xh.zw, dh1_{m}); }}"
            )
        dec_lines.append("            }")
    dec_lines.append("        }")

    src = f"""
    uint N = params[0], K = params[1], M = params[2];
    uint m_base = threadgroup_position_in_grid.y * 4u;
    if (m_base >= M) return;

    uint tid_in_tg = thread_position_in_threadgroup.x;
    uint simd_id = tid_in_tg >> 5;
    uint lane = thread_index_in_simdgroup;
    uint lane_k = lane & 7u;
    uint sub_in_simd = lane >> 3u;

    threadgroup half2 pal_tg[256];
    threadgroup half4 x_tg[4][128];
    for (uint i = tid_in_tg; i < 256u; i += {tg_threads}u) {{
        pal_tg[i] = PAL256_H2[i];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row0 = (threadgroup_position_in_grid.x * {tg_simds}u + simd_id) * 4u + sub_in_simd;
    uint r_idx = min(row0, N - 1u);
    uint n_g128 = (K + 127u) >> 7;
    uint sub2 = lane_k & 1u, g_in_step = lane_k >> 1;
    uint x_idx_base = lane_k << 4;
    uint g_ld_off = tid_in_tg >> 5;
    uint col_in_g = (tid_in_tg & 31u) * 4u;

    uint m0 = min(m_base + 0u, M - 1u);
    uint m1 = min(m_base + 1u, M - 1u);
    uint m2 = min(m_base + 2u, M - 1u);
    uint m3 = min(m_base + 3u, M - 1u);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint g_base = 0u; g_base < n_g128; g_base += 4u) {{
        uint g_ld = g_base + g_ld_off;
        if (g_ld < n_g128) {{
            uint col_ld = g_ld * 128u + col_in_g;
            x_tg[0][tid_in_tg] = xort_load_h4(x + (size_t)m0 * K + col_ld);
            x_tg[1][tid_in_tg] = xort_load_h4(x + (size_t)m1 * K + col_ld);
            x_tg[2][tid_in_tg] = xort_load_h4(x + (size_t)m2 * K + col_ld);
            x_tg[3][tid_in_tg] = xort_load_h4(x + (size_t)m3 * K + col_ld);
        }} else {{
            x_tg[0][tid_in_tg] = half4(0.0h);
            x_tg[1][tid_in_tg] = half4(0.0h);
            x_tg[2][tid_in_tg] = half4(0.0h);
            x_tg[3][tid_in_tg] = half4(0.0h);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint g = g_base + g_in_step;
        bool gv = (g < n_g128);
        uint gc = gv ? g : 0u;

        size_t p_off = ((size_t)r_idx * n_g128 + gc) * 8u;
        uint4 qv = xort_load_u4(packed + p_off + sub2 * 4u);
        uint w0 = qv.x, w1 = qv.y, w2 = qv.z, w3 = qv.w;
        uint mw = meta[(size_t)r_idx * n_g128 + gc];
        uint peer_w0 = simd_shuffle_xor(w0, 1u);
        uint wnext = (sub2 == 0u) ? peer_w0 : (mw & {bmask_hex});
        float sc = float(as_type<half>(ushort(mw >> 16)));
        half2 dh0_0 = half2(0.0h), dh1_0 = half2(0.0h);
        half2 dh0_1 = half2(0.0h), dh1_1 = half2(0.0h);
        half2 dh0_2 = half2(0.0h), dh1_2 = half2(0.0h);
        half2 dh0_3 = half2(0.0h), dh1_3 = half2(0.0h);
{chr(10).join(dec_lines)}
        if (gv) {{
            acc0 = fma((float(dh0_0.x) + float(dh0_0.y)) + (float(dh1_0.x) + float(dh1_0.y)), sc, acc0);
            acc1 = fma((float(dh0_1.x) + float(dh0_1.y)) + (float(dh1_1.x) + float(dh1_1.y)), sc, acc1);
            acc2 = fma((float(dh0_2.x) + float(dh0_2.y)) + (float(dh1_2.x) + float(dh1_2.y)), sc, acc2);
            acc3 = fma((float(dh0_3.x) + float(dh0_3.y)) + (float(dh1_3.x) + float(dh1_3.y)), sc, acc3);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    acc0 += simd_shuffle_xor(acc0, 4); acc1 += simd_shuffle_xor(acc1, 4);
    acc2 += simd_shuffle_xor(acc2, 4); acc3 += simd_shuffle_xor(acc3, 4);
    acc0 += simd_shuffle_xor(acc0, 2); acc1 += simd_shuffle_xor(acc1, 2);
    acc2 += simd_shuffle_xor(acc2, 2); acc3 += simd_shuffle_xor(acc3, 2);
    acc0 += simd_shuffle_xor(acc0, 1); acc1 += simd_shuffle_xor(acc1, 1);
    acc2 += simd_shuffle_xor(acc2, 1); acc3 += simd_shuffle_xor(acc3, 1);
    if (lane_k == 0u && row0 < N) {{
        out[(size_t)(m_base + 0u) * N + row0] = static_cast<T>(acc0);
        if (m_base + 1u < M) out[(size_t)(m_base + 1u) * N + row0] = static_cast<T>(acc1);
        if (m_base + 2u < M) out[(size_t)(m_base + 2u) * N + row0] = static_cast<T>(acc2);
        if (m_base + 3u < M) out[(size_t)(m_base + 3u) * N + row0] = static_cast<T>(acc3);
    }}
"""
    kern = mx.fast.metal_kernel(
        name=f"xort_rtile4_L{L}_tg_{dtype_tag}",
        input_names=["x", "packed", "meta", "params"],
        output_names=["out"],
        source=src,
        header=_get_decode_header(),
        ensure_row_contiguous=True,
    )
    _RTILE4_KERNELS[key] = kern
    return kern


def _launch_rtile4_metal(
    mx: Any,
    x_2d: Any,
    packed_2d: Any,
    meta_2d: Any,
    *,
    n_dim: int,
    k_dim: int,
    m_rows: int,
    depth: int,
) -> Any:
    dtag = "fp16" if x_2d.dtype == mx.float16 else _dtype_tag(mx, x_2d.dtype)
    kern = _get_rtile4_kernel(mx, L=depth, dtype_tag=dtag)
    params = _get_u32_params(mx, n_dim, k_dim, m_rows)
    n_tgs_x = (n_dim + 15) // 16
    n_tgs_y = (m_rows + 3) // 4
    (out_2d,) = kern(
        inputs=[x_2d, packed_2d, meta_2d, params],
        template=[("T", x_2d.dtype)],
        grid=(n_tgs_x * 128, n_tgs_y, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(m_rows, n_dim)],
        output_dtypes=[x_2d.dtype],
    )
    return out_2d


# ---------------------------------------------------------------------------
# 6. Decoupled BF16/FP16/FP32 Tile-Dequant Metal Kernel (`M >= 16` Prefill)
# ---------------------------------------------------------------------------


def _get_dequant_kernel(
    mx: Any,
    *,
    L: int,
    k_aligned: bool,
    dtype_tag: str,
) -> Any:
    key = (L, k_aligned, dtype_tag)
    kern = _DEQUANT_KERNELS.get(key)
    if kern is not None:
        return kern

    wfn = f"xort_u64_l{L}"
    bmask_hex = {16: "0x3FFFu", 14: "0xFFFu", 12: "0x3FFu"}[L]

    comps = ("x", "y", "z", "w")
    store_blocks: list[str] = []
    for ci, cc in enumerate(comps):
        off = ci * 4
        if k_aligned:
            store_blocks.append(
                f"""    {{
        half2 a = pal_tg[ie.{cc}];
        half2 b = pal_tg[io.{cc}];
        out_row[col + {off + 0}u] = static_cast<T>(float(a.x) * sc);
        out_row[col + {off + 1}u] = static_cast<T>(float(a.y) * sc);
        out_row[col + {off + 2}u] = static_cast<T>(float(b.x) * sc);
        out_row[col + {off + 3}u] = static_cast<T>(float(b.y) * sc);
    }}"""
            )
        else:
            store_blocks.append(
                f"""    {{
        half2 a = pal_tg[ie.{cc}];
        half2 b = pal_tg[io.{cc}];
        if (col + {off + 0}u < K) out_row[col + {off + 0}u] = static_cast<T>(float(a.x) * sc);
        if (col + {off + 1}u < K) out_row[col + {off + 1}u] = static_cast<T>(float(a.y) * sc);
        if (col + {off + 2}u < K) out_row[col + {off + 2}u] = static_cast<T>(float(b.x) * sc);
        if (col + {off + 3}u < K) out_row[col + {off + 3}u] = static_cast<T>(float(b.y) * sc);
    }}"""
            )

    src = f"""
    uint total_rows = params[0];
    uint K = params[1];
    uint n_g128 = params[2];

    uint tid = thread_position_in_threadgroup.x;
    threadgroup half2 pal_tg[256];
    pal_tg[tid] = PAL256_H2[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint word_global = thread_position_in_grid.x;
    uint total_words = total_rows * n_g128 * 8u;
    if (word_global >= total_words) return;

    uint wi = word_global & 7u;
    uint grp_global = word_global >> 3;
    uint row = grp_global / n_g128;
    uint g = grp_global - row * n_g128;

    size_t p_base = (size_t)grp_global * 8u;
    uint m_word = meta[grp_global];
    uint w_lo = packed[p_base + wi];
    uint w_hi = (wi < 7u) ? packed[p_base + wi + 1u] : (m_word & {bmask_hex});
    float sc = float(as_type<half>(ushort(m_word >> 16)));

    uint P, Bp;
    {wfn}(w_lo, w_hi, P, Bp);
    uchar4 ie = as_type<uchar4>((P & 0x0F0F0F0Fu) | ((Bp & 0x0F0F0F0Fu) << 4u));
    uchar4 io = as_type<uchar4>(((P >> 4u) & 0x0F0F0F0Fu) | (Bp & 0xF0F0F0F0u));

    uint col = g * 128u + wi * 16u;
    device T* out_row = out + (size_t)row * K;
{chr(10).join(store_blocks)}
"""
    kern = mx.fast.metal_kernel(
        name=f"xort_g128_dequant_l{L}_al{int(k_aligned)}_{dtype_tag}",
        input_names=["packed", "meta", "params"],
        output_names=["out"],
        source=src,
        header=_get_decode_header(),
        ensure_row_contiguous=True,
    )
    _DEQUANT_KERNELS[key] = kern
    return kern


def _get_dequant_active_kernel(
    mx: Any,
    *,
    L: int,
    k_aligned: bool,
    dtype_tag: str,
) -> Any:
    """Promoted fs-qgwm A3 active-expert MoE dequant kernel (0 B spill, const_device=False)."""
    key = (L, k_aligned, dtype_tag)
    kern = _DEQUANT_ACTIVE_KERNELS.get(key)
    if kern is not None:
        return kern

    wfn = f"xort_u64_l{L}"
    bmask_hex = {16: "0x3FFFu", 14: "0xFFFu", 12: "0x3FFu"}[L]

    comps = ("x", "y", "z", "w")
    store_blocks: list[str] = []
    for ci, cc in enumerate(comps):
        off = ci * 4
        if k_aligned:
            store_blocks.append(
                f"""    {{
        half2 a = pal_tg[ie.{cc}];
        half2 b = pal_tg[io.{cc}];
        out_row[col + {off + 0}u] = static_cast<T>(float(a.x) * sc);
        out_row[col + {off + 1}u] = static_cast<T>(float(a.y) * sc);
        out_row[col + {off + 2}u] = static_cast<T>(float(b.x) * sc);
        out_row[col + {off + 3}u] = static_cast<T>(float(b.y) * sc);
    }}"""
            )
        else:
            store_blocks.append(
                f"""    {{
        half2 a = pal_tg[ie.{cc}];
        half2 b = pal_tg[io.{cc}];
        if (col + {off + 0}u < K) out_row[col + {off + 0}u] = static_cast<T>(float(a.x) * sc);
        if (col + {off + 1}u < K) out_row[col + {off + 1}u] = static_cast<T>(float(a.y) * sc);
        if (col + {off + 2}u < K) out_row[col + {off + 2}u] = static_cast<T>(float(b.x) * sc);
        if (col + {off + 3}u < K) out_row[col + {off + 3}u] = static_cast<T>(float(b.y) * sc);
    }}"""
            )

    src = f"""
    uint E_act = params[0];
    uint N = params[1];
    uint K = params[2];
    uint n_g128 = params[3];
    uint E_total = params[4];

    uint tid = thread_position_in_threadgroup.x;
    threadgroup half2 pal_tg[256];
    pal_tg[tid] = PAL256_H2[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint word_global = thread_position_in_grid.x;
    size_t total_words = (size_t)E_act * (size_t)N * (size_t)n_g128 * 8u;
    if ((size_t)word_global >= total_words) return;

    uint wi = word_global & 7u;
    uint grp_local = word_global >> 3;
    uint row_local = grp_local / n_g128;
    uint g = grp_local - row_local * n_g128;
    uint e_local = row_local / N;
    uint n_idx = row_local - e_local * N;
    uint exp_id = active_experts[e_local];
    if (exp_id >= E_total) return;

    size_t src_grp = ((size_t)exp_id * (size_t)N + (size_t)n_idx) * (size_t)n_g128 + (size_t)g;
    size_t p_base = src_grp * 8u;
    uint m_word = meta[src_grp];
    uint w_lo = packed[p_base + (size_t)wi];
    uint w_hi = (wi < 7u) ? packed[p_base + (size_t)wi + 1u] : (m_word & {bmask_hex});
    float sc = float(as_type<half>(ushort(m_word >> 16)));

    uint P, Bp;
    {wfn}(w_lo, w_hi, P, Bp);
    uchar4 ie = as_type<uchar4>((P & 0x0F0F0F0Fu) | ((Bp & 0x0F0F0F0Fu) << 4u));
    uchar4 io = as_type<uchar4>(((P >> 4u) & 0x0F0F0F0Fu) | (Bp & 0xF0F0F0F0u));

    uint col = g * 128u + wi * 16u;
    device T* out_row = out + (size_t)row_local * (size_t)K;
{chr(10).join(store_blocks)}
"""
    kern = mx.fast.metal_kernel(
        name=f"xort_g128_dequant_active_l{L}_al{int(k_aligned)}_{dtype_tag}",
        input_names=["packed", "meta", "active_experts", "params"],
        output_names=["out"],
        source=src,
        header=_get_decode_header(),
        ensure_row_contiguous=True,
    )
    _DEQUANT_ACTIVE_KERNELS[key] = kern
    return kern


def dequantize_xor_trellis_active_experts_metal(
    packed: Any,
    meta: Any,
    active_experts: Any,
    *,
    K: int,
    L: int = DEFAULT_XORT_L,
    dtype: Any | None = None,
) -> Any:
    """Materialize only the requested ``active_experts`` slice ``(E_act, N, K)`` from 3D MoE ``xort_g128`` weights.

    Avoids full-``E`` transient BF16 dequantization on sparse ``E=128..256`` MoE layers (``2.3x–32x``
    lower transient RAM and ``2.0x–20.3x`` faster dequant than full-``E``), bit-exact with
    ``dequantize_xor_trellis_metal(packed, meta, ...)[active_experts]``.
    """
    mx = _import_mlx()
    e_dim, n_dim, n_g128, is_2d = validate_xort_g128_tensors(packed, meta, K=K, L=L)
    k_dim = int(K)
    depth = _validate_depth(L)
    out_dtype = _resolve_mlx_dtype(mx, dtype, default_bf16=True)

    act_mx = active_experts if isinstance(active_experts, mx.array) else mx.array(active_experts)
    if act_mx.ndim != 1:
        raise ValueError(f"active_experts must be 1D (E_act,), got shape {act_mx.shape}")
    e_act = int(act_mx.shape[0])
    if e_act == 0 or n_dim == 0:
        return mx.zeros((e_act, n_dim, k_dim), dtype=out_dtype)

    # Validate bounds consistently on BOTH CPU and Metal GPU paths BEFORE uint32 cast.
    act_np = np.asarray(act_mx, dtype=np.int64)
    min_exp = int(np.min(act_np))
    max_exp = int(np.max(act_np))
    if min_exp < 0 or max_exp >= e_dim:
        raise IndexError(
            f"active_experts indices out of bounds for E={e_dim}: [{min_exp}, {max_exp}]"
        )

    if not _metal_active(mx):
        p_np = np.asarray(packed, dtype=np.uint32)
        m_np = np.asarray(meta, dtype=np.uint32)
        if is_2d:
            p_np = p_np[None, :, :]
            m_np = m_np[None, :, :]
        w_f32 = dequantize_xor_trellis_np(p_np[act_np], m_np[act_np], K=k_dim, L=depth)
        return mx.array(w_f32, dtype=out_dtype)

    total_words = e_act * n_dim * n_g128 * XORT_G128_PACKED_WORDS
    grid_x = ((total_words + 255) // 256) * 256
    if grid_x > 0xFFFFFFFF or max(e_act, n_dim, k_dim, n_g128, e_dim) > 0xFFFFFFFF:
        raise ValueError(
            f"Active-expert dequant launch exceeds uint32 grid limit: "
            f"E_act={e_act}, N={n_dim}, K={k_dim}, total_words={total_words}"
        )

    p_mx = packed if isinstance(packed, mx.array) else mx.array(packed, dtype=mx.uint32)
    m_mx = meta if isinstance(meta, mx.array) else mx.array(meta, dtype=mx.uint32)
    if is_2d:
        p_mx = p_mx[None, :, :]
        m_mx = m_mx[None, :, :]
    p_flat = mx.contiguous(p_mx.reshape(e_dim * n_dim * n_g128 * XORT_G128_PACKED_WORDS))
    m_flat = mx.contiguous(m_mx.reshape(e_dim * n_dim * n_g128))
    act_u32 = mx.contiguous(mx.array(act_np.astype(np.uint32), dtype=mx.uint32))
    params = _get_u32_params(mx, e_act, n_dim, k_dim, n_g128, e_dim)
    kern = _get_dequant_active_kernel(
        mx,
        L=depth,
        k_aligned=(k_dim % XORT_GROUP_SIZE == 0),
        dtype_tag=_dtype_tag(mx, out_dtype),
    )
    (out_2d,) = kern(
        inputs=[p_flat, m_flat, act_u32, params],
        template=[("T", out_dtype)],
        grid=(grid_x, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(e_act * n_dim, k_dim)],
        output_dtypes=[out_dtype],
    )
    return out_2d.reshape(e_act, n_dim, k_dim)


def dequantize_xor_trellis_metal(
    packed: Any,
    meta: Any,
    *,
    K: int,
    L: int = DEFAULT_XORT_L,
    dtype: Any | None = None,
    active_experts: Any | None = None,
) -> Any:
    """Materialize ``xort_g128`` weights to BF16/FP16/FP32 via the ``u64`` funnel-shift decoder.

    Defaults to ``mx.bfloat16`` for decoupled ``M >= 16`` prefill GEMM (``x @ W.T`` /
    ``mx.gather_mm``). Preserves 2D ``(N, K)`` vs 3D ``(E, N, K)`` layout and falls back
    cleanly to the bit-exact NumPy oracle when Metal is disabled or running on CPU.
    When ``active_experts`` is provided, routes directly to
    :func:`dequantize_xor_trellis_active_experts_metal`.
    """
    if active_experts is not None:
        return dequantize_xor_trellis_active_experts_metal(
            packed,
            meta,
            active_experts,
            K=K,
            L=L,
            dtype=dtype,
        )
    mx = _import_mlx()
    e_dim, n_dim, n_g128, is_2d = validate_xort_g128_tensors(packed, meta, K=K, L=L)
    k_dim = int(K)
    depth = _validate_depth(L)
    out_dtype = _resolve_mlx_dtype(mx, dtype, default_bf16=True)
    out_shape = (n_dim, k_dim) if is_2d else (e_dim, n_dim, k_dim)

    if e_dim == 0 or n_dim == 0:
        return mx.zeros(out_shape, dtype=out_dtype)

    if not _metal_active(mx):
        p_np = np.asarray(packed, dtype=np.uint32)
        m_np = np.asarray(meta, dtype=np.uint32)
        w_f32 = dequantize_xor_trellis_np(p_np, m_np, K=k_dim, L=depth)
        return mx.array(w_f32, dtype=out_dtype)

    p_mx = packed if isinstance(packed, mx.array) else mx.array(packed, dtype=mx.uint32)
    m_mx = meta if isinstance(meta, mx.array) else mx.array(meta, dtype=mx.uint32)
    total_rows = e_dim * n_dim
    p_flat = mx.contiguous(p_mx.reshape(total_rows * n_g128 * XORT_G128_PACKED_WORDS))
    m_flat = mx.contiguous(m_mx.reshape(total_rows * n_g128))
    params = _get_u32_params(mx, total_rows, k_dim, n_g128)
    kern = _get_dequant_kernel(
        mx,
        L=depth,
        k_aligned=(k_dim % XORT_GROUP_SIZE == 0),
        dtype_tag=_dtype_tag(mx, out_dtype),
    )
    total_words = total_rows * n_g128 * XORT_G128_PACKED_WORDS
    grid_x = ((total_words + 255) // 256) * 256
    (out_2d,) = kern(
        inputs=[p_flat, m_flat, params],
        template=[("T", out_dtype)],
        grid=(grid_x, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(total_rows, k_dim)],
        output_dtypes=[out_dtype],
    )
    return out_2d.reshape(out_shape)


# ---------------------------------------------------------------------------
# 7. Public Quantized Matmul APIs (`gather_qmm_xor_trellis`, `qmm_xor_trellis`)
# ---------------------------------------------------------------------------


def _gather_qmm_cpu(
    mx: Any,
    x_2d: Any,
    packed_3d: Any,
    meta_3d: Any,
    lhs_flat: Any,
    rhs_flat: Any,
    *,
    K: int,
    L: int,
) -> Any:
    x_f32 = np.asarray(x_2d.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
    p_np = np.asarray(packed_3d, dtype=np.uint32)
    m_np = np.asarray(meta_3d, dtype=np.uint32)
    lhs_np = np.asarray(lhs_flat, dtype=np.int64)
    rhs_np = np.asarray(rhs_flat, dtype=np.int64)

    uniq_e = sorted(set(int(e) for e in rhs_np.tolist()))
    e_to_local = {e: idx for idx, e in enumerate(uniq_e)}
    w_sub = dequantize_xor_trellis_np(p_np[uniq_e], m_np[uniq_e], K=K, L=L)

    m_tasks = int(rhs_np.shape[0])
    n_dim = int(p_np.shape[1])
    out_f32 = np.empty((m_tasks, n_dim), dtype=np.float32)
    for t in range(m_tasks):
        out_f32[t] = x_f32[int(lhs_np[t])] @ w_sub[e_to_local[int(rhs_np[t])]].T
    return mx.array(out_f32, dtype=x_2d.dtype)


def _fast_validate_mx_xort_g128(
    mx: Any,
    packed: Any,
    meta: Any,
    K: int,
    L: int,
) -> tuple[int, int, int, bool]:
    """Fast-path MLX validation with identical fail-closed errors via `validate_xort_g128_tensors`."""
    if (
        type(K) is int
        and K > 0
        and type(L) is int
        and (L == 14 or L == 12 or L == 16)
        and isinstance(packed, mx.array)
        and isinstance(meta, mx.array)
        and packed.dtype == mx.uint32
        and meta.dtype == mx.uint32
    ):
        ps = packed.shape
        ms = meta.shape
        nd = len(ps)
        n_g128 = (K + 127) >> 7
        if nd == 3 and len(ms) == 3 and ps[0] == ms[0] and ps[1] == ms[1] and ps[2] == (n_g128 << 3) and ms[2] == n_g128:
            return ps[0], ps[1], n_g128, False
        if nd == 2 and len(ms) == 2 and ps[0] == ms[0] and ps[1] == (n_g128 << 3) and ms[1] == n_g128:
            return 1, ps[0], n_g128, True
    return validate_xort_g128_tensors(packed, meta, K=K, L=L)


def _launch_qmv_metal(
    mx: Any,
    x_2d: Any,
    packed_mx: Any,
    meta_mx: Any,
    lhs_flat: Any,
    rhs_flat: Any,
    *,
    n_dim: int,
    k_dim: int,
    m_tasks: int,
    depth: int,
    eff_lut: str,
    m_tokens: int | None = None,
) -> Any:
    k_lanes = _select_xort_k_lanes(k_dim)
    if m_tokens is None:
        rn = 2
    else:
        gpu_gen = (
            _cached_apple_gpu_generation()
            if (not isinstance(m_tokens, (bool, np.bool_)) and m_tokens == 1)
            else None
        )
        rn = _select_xort_rn(gpu_gen, eff_lut, n_dim, m_tokens)
    tg_simds = 4 if (eff_lut == "tg_h2" and n_dim >= 4096) else 2
    tg_threads = tg_simds * 32
    subs_per_simd = 32 // k_lanes
    rows_per_tg = tg_simds * subs_per_simd * rn
    n_tgs = (n_dim + rows_per_tg - 1) // rows_per_tg

    params = _get_u32_params(mx, n_dim, k_dim, m_tasks)
    kern = _get_qmv_kernel(
        mx,
        L=depth,
        lut_kind=eff_lut,
        k_lanes=k_lanes,
        rn=rn,
        tg_simds=tg_simds,
        k_aligned=(k_dim % XORT_GROUP_SIZE == 0),
        dtype_tag=_dtype_tag(mx, x_2d.dtype),
    )
    if eff_lut == "dev_h2":
        pal_dev = _get_pal256_f16_dev(mx)
        kern_inputs = [x_2d, packed_mx, meta_mx, pal_dev, lhs_flat, rhs_flat, params]
    else:
        kern_inputs = [x_2d, packed_mx, meta_mx, lhs_flat, rhs_flat, params]

    (out_flat,) = kern(
        inputs=kern_inputs,
        template=[("T", x_2d.dtype)],
        grid=(n_tgs * tg_threads, m_tasks, 1),
        threadgroup=(tg_threads, 1, 1),
        output_shapes=[(m_tasks, n_dim)],
        output_dtypes=[x_2d.dtype],
    )
    return out_flat


def gather_qmm_xor_trellis(
    x: Any,
    packed: Any,
    meta: Any,
    rhs_indices: Any,
    *,
    K: int,
    L: int = DEFAULT_XORT_L,
    lhs_indices: Any | None = None,
    sorted_indices: bool = False,
    lut_mode: str = "auto",
    prefill_dequant_min_m: int = DEFAULT_XORT_PREFILL_DEQUANT_MIN_M,
    dequant_dtype: Any | None = None,
    max_dequant_bytes: int = DEFAULT_XORT_MAX_DEQUANT_BYTES,
) -> Any:
    """Gathered quantized matmul ``x[lhs] @ W_xort[rhs]^T`` for ``xort_g128`` weights.

    Dispatch policy on Apple Silicon Metal GPU:
      - ``M_tok < prefill_dequant_min_m`` (default ``M_tok < 16``, decode): certified
        ``u64`` funnel-shift + ``1 KiB`` ``half2[256]`` LUT (``dev_h2`` default) + ``float4``
        FMA QMV kernel (``115-121 GB/s`` on M5).
      - ``M_tok >= prefill_dequant_min_m`` (default ``M_tok >= 16``, prefill): decoupled
        ``dequantize_xor_trellis_metal`` -> sorted ``mx.gather_mm`` (or ``mx.matmul`` if ``E==1``).
      - CPU / ``FAST_SILICON_CPU_ONLY=1``: exact NumPy FP32 dequantize + matmul fallback.
    """
    mx = _import_mlx()
    e_dim, n_dim, _, is_2d = _fast_validate_mx_xort_g128(mx, packed, meta, K, L)
    k_dim = int(K)
    depth = int(L)
    if lut_mode not in XORT_VALID_LUT_MODES:
        _validate_lut_mode(lut_mode)
    min_m = prefill_dequant_min_m if (type(prefill_dequant_min_m) is int and prefill_dequant_min_m > 0) else _validate_positive_int(prefill_dequant_min_m, "prefill_dequant_min_m")

    x_mx = x if isinstance(x, mx.array) else mx.array(x)
    dt_tag = _DTYPE_TAG_MAP.get(x_mx.dtype) if _DTYPE_TAG_MAP is not None else None
    if dt_tag is None:
        _resolve_mlx_dtype(mx, x_mx.dtype, default_bf16=False)
    if x_mx.ndim < 1 or x_mx.shape[-1] != k_dim:
        raise ValueError(f"x last dim {x_mx.shape[-1] if x_mx.ndim else None} != K={k_dim}")
    x_2d = x_mx if x_mx.ndim == 2 else x_mx.reshape(-1, k_dim)
    m_tokens = x_2d.shape[0]

    rhs_mx = rhs_indices if isinstance(rhs_indices, mx.array) else mx.array(rhs_indices)
    out_prefix = rhs_mx.shape
    rhs_flat = (
        rhs_mx
        if (rhs_mx.ndim == 1 and rhs_mx.dtype == mx.uint32)
        else rhs_mx.reshape(-1).astype(mx.uint32)
    )
    m_tasks = rhs_flat.size
    if m_tasks == 0 or n_dim == 0 or e_dim == 0:
        return mx.zeros((*out_prefix, n_dim), dtype=x_2d.dtype)

    if lhs_indices is None:
        if rhs_mx.ndim == 2:
            b_dim, top_k = rhs_mx.shape[0], rhs_mx.shape[1]
            if m_tokens != b_dim:
                raise ValueError(f"x rows ({m_tokens}) != rhs_indices batch ({b_dim})")
            lhs_flat = _get_lhs_repeat(mx, b_dim, top_k)
        elif rhs_mx.ndim == 1:
            if m_tokens == 1:
                lhs_flat = _get_lhs_repeat(mx, 1, m_tasks)
            elif m_tokens == m_tasks:
                lhs_flat = _get_lhs_repeat(mx, m_tasks, 1)
            else:
                raise ValueError(
                    f"Ambiguous lhs_indices for x.shape={x_mx.shape} and rhs_indices.shape={rhs_mx.shape}"
                )
        else:
            raise ValueError(f"Unsupported rhs_indices.ndim={rhs_mx.ndim}; expected 1 or 2")
    else:
        lhs_mx = lhs_indices if isinstance(lhs_indices, mx.array) else mx.array(lhs_indices)
        lhs_flat = (
            lhs_mx
            if (lhs_mx.ndim == 1 and lhs_mx.dtype == mx.uint32)
            else lhs_mx.reshape(-1).astype(mx.uint32)
        )
        if lhs_flat.size != m_tasks:
            raise ValueError(
                f"lhs_indices size ({lhs_flat.size}) != rhs_indices size ({m_tasks})"
            )

    p_mx = packed if isinstance(packed, mx.array) else mx.array(packed, dtype=mx.uint32)
    m_mx = meta if isinstance(meta, mx.array) else mx.array(meta, dtype=mx.uint32)
    eff_lut_req = lut_mode
    p_3d = p_mx[None, :, :] if is_2d else p_mx
    m_3d = m_mx[None, :, :] if is_2d else m_mx

    # Gate full-E BF16 dequantization on dense (e_dim == 1) or high expert reuse (avg_tok_per_exp >= 8.0)
    # AND explicit transient byte cap (max_dequant_bytes, default 512 MiB) to prevent multi-GiB/layer
    # transient OOM on E=128..256 MoE layers (fs-9srx / fs-qgwm).
    max_bytes = (
        max_dequant_bytes
        if (type(max_dequant_bytes) is int and max_dequant_bytes >= 0)
        else _validate_nonneg_int(max_dequant_bytes, "max_dequant_bytes")
    )
    eff_deq_dt_cap = (
        x_2d.dtype
        if dequant_dtype is None
        else _resolve_mlx_dtype(mx, dequant_dtype, default_bf16=True)
    )
    deq_elem_bytes = 4 if eff_deq_dt_cap == mx.float32 else 2
    full_dequant_bytes = e_dim * n_dim * k_dim * deq_elem_bytes
    avg_tok_per_exp = float(m_tasks) / float(max(1, e_dim))
    allow_full_e_dequant = ((e_dim == 1) or (avg_tok_per_exp >= 8.0)) and (
        full_dequant_bytes <= max_bytes
    )

    if not _metal_active(mx):
        trace_dispatch(packed, "xort", "cpu", "gather")
        if m_tokens >= min_m and dequant_dtype is not None and allow_full_e_dequant:
            eff_deq_dt = _resolve_mlx_dtype(mx, dequant_dtype, default_bf16=True)
            w_deq = dequantize_xor_trellis_metal(p_3d, m_3d, K=k_dim, L=depth, dtype=eff_deq_dt)
            x_mm = x_2d if x_2d.dtype == eff_deq_dt else x_2d.astype(eff_deq_dt)
            # MLX CPU GatherMM only supports float32; emulate eff_deq_dt rounding in float32.
            x_f32 = x_mm.astype(mx.float32)  # guard: allow-fp32
            w_f32 = w_deq.astype(mx.float32)  # guard: allow-fp32
            out_flat = mx.gather_mm(
                x_f32[:, None, :],
                w_f32.swapaxes(-1, -2),
                lhs_indices=lhs_flat,
                rhs_indices=rhs_flat,
                sorted_indices=sorted_indices,
            ).squeeze(-2)
            if out_flat.dtype != x_2d.dtype:
                out_flat = out_flat.astype(x_2d.dtype)
            return out_flat if len(out_prefix) == 1 else out_flat.reshape(*out_prefix, n_dim)

        out_flat = _gather_qmm_cpu(mx, x_2d, p_3d, m_3d, lhs_flat, rhs_flat, K=k_dim, L=depth)
        return out_flat if len(out_prefix) == 1 else out_flat.reshape(*out_prefix, n_dim)

    # Decoupled BF16/FP16/FP32 tile-dequant prefill path for M >= prefill_dequant_min_m
    if m_tokens >= min_m and allow_full_e_dequant:
        trace_dispatch(packed, "xort", "mlx", "dequant_gather")
        eff_deq_dt = (
            x_2d.dtype
            if dequant_dtype is None
            else _resolve_mlx_dtype(mx, dequant_dtype, default_bf16=True)
        )
        w_deq = dequantize_xor_trellis_metal(p_3d, m_3d, K=k_dim, L=depth, dtype=eff_deq_dt)
        x_mm = x_2d if x_2d.dtype == eff_deq_dt else x_2d.astype(eff_deq_dt)
        if e_dim == 1:
            y_all = mx.matmul(x_mm, w_deq[0].T)
            out_flat = y_all[lhs_flat]
        elif sorted_indices:
            out_flat = mx.gather_mm(
                x_mm[:, None, :],
                w_deq.swapaxes(-1, -2),
                lhs_indices=lhs_flat,
                rhs_indices=rhs_flat,
                sorted_indices=True,
            ).squeeze(-2)
        else:
            order = mx.argsort(rhs_flat)
            rhs_s = rhs_flat[order]
            lhs_s = lhs_flat[order]
            inv = mx.argsort(order)
            out_s = mx.gather_mm(
                x_mm[:, None, :],
                w_deq.swapaxes(-1, -2),
                lhs_indices=lhs_s,
                rhs_indices=rhs_s,
                sorted_indices=True,
            ).squeeze(-2)
            out_flat = out_s[inv]
        if out_flat.dtype != x_2d.dtype:
            out_flat = out_flat.astype(x_2d.dtype)
        return out_flat if len(out_prefix) == 1 else out_flat.reshape(*out_prefix, n_dim)

    # Low-batch M < prefill_dequant_min_m: high-speed QMV kernel (`dev_h2` default for MoE/gather)
    eff_lut = "dev_h2" if eff_lut_req == "auto" else eff_lut_req
    trace_dispatch(packed, "xort", "metal", "qmv")
    out_flat = _launch_qmv_metal(
        mx,
        x_2d,
        p_3d,
        m_3d,
        lhs_flat,
        rhs_flat,
        n_dim=n_dim,
        k_dim=k_dim,
        m_tasks=m_tasks,
        depth=depth,
        eff_lut=eff_lut,
        m_tokens=m_tokens,
    )
    return out_flat if len(out_prefix) == 1 else out_flat.reshape(*out_prefix, n_dim)


def qmm_xor_trellis(
    x: Any,
    packed: Any,
    meta: Any,
    *,
    K: int,
    L: int = DEFAULT_XORT_L,
    lut_mode: str = "auto",
    prefill_dequant_min_m: int = DEFAULT_XORT_PREFILL_DEQUANT_MIN_M,
    dequant_dtype: Any | None = None,
) -> Any:
    """Dense quantized matmul ``x @ W_xort^T`` for ``xort_g128`` weights.

    Dispatch policy on Apple Silicon Metal GPU:
      - ``M in {1, 2}``: ``tg_h2`` default QMV kernel (chip/LUT-aware ``rn`` in ``{1, 2}`` at
        ``M=1``, ``rn=2`` at ``M=2``, overridable via ``lut_mode="dev_h2"|"tg_h2"``; avoids
        4-wide tile waste at ``M=2``).
      - ``3 <= M < prefill_dequant_min_m`` (default ``3..15``) for ``L in {12, 14}`` BF16/FP16
        aligned ``K`` with ``lut_mode in {"auto", "tg_h2"}``: zero-spill ``R_tile=4`` dense
        verify QMM amortizing weight reads 4x across tokens.
      - ``M >= prefill_dequant_min_m`` (default ``M >= 16``): decoupled
        ``dequantize_xor_trellis_metal`` -> native ``mx.matmul(x, W.T)``.
      - CPU / ``FAST_SILICON_CPU_ONLY=1``: exact NumPy FP32 dequantize + matmul fallback.

    Activation dynamic-range envelope (``R_tile=4`` path):
      The ``R_tile=4`` dense verify kernel stages ``x`` into ``half4`` and accumulates 64-element
      half-group dot products in ``half2`` before widening each lane individually to FP32. Keep
      activations and 64-element unscaled partial sums within finite FP16 range (``<= 65504``), or
      pass FP32 / ``prefill_dequant_min_m=1`` for unbounded FP32 dequantize + matmul.
    """
    mx = _import_mlx()
    e_dim, n_dim, _, is_2d = _fast_validate_mx_xort_g128(mx, packed, meta, K, L)
    if e_dim != 1:
        raise ValueError(
            f"qmm_xor_trellis expects 2D (N, n_g128*8) or (1, N, n_g128*8) weights, got E={e_dim}"
        )
    k_dim = int(K)
    depth = int(L)
    if lut_mode not in XORT_VALID_LUT_MODES:
        _validate_lut_mode(lut_mode)
    eff_lut_req = lut_mode
    min_m = prefill_dequant_min_m if (type(prefill_dequant_min_m) is int and prefill_dequant_min_m > 0) else _validate_positive_int(prefill_dequant_min_m, "prefill_dequant_min_m")

    x_mx = x if isinstance(x, mx.array) else mx.array(x)
    dt_tag = _DTYPE_TAG_MAP.get(x_mx.dtype) if _DTYPE_TAG_MAP is not None else None
    if dt_tag is None:
        _resolve_mlx_dtype(mx, x_mx.dtype, default_bf16=False)
    if x_mx.ndim < 1 or x_mx.shape[-1] != k_dim:
        raise ValueError(f"x last dim {x_mx.shape[-1] if x_mx.ndim else None} != K={k_dim}")

    out_prefix = x_mx.shape[:-1]
    m_rows = out_prefix[0] if len(out_prefix) == 1 else (math.prod(out_prefix) if out_prefix else 1)
    if m_rows == 0 or n_dim == 0:
        return mx.zeros((*out_prefix, n_dim), dtype=x_mx.dtype)

    x_2d = x_mx if x_mx.ndim == 2 else x_mx.reshape(m_rows, k_dim)
    p_mx = packed if isinstance(packed, mx.array) else mx.array(packed, dtype=mx.uint32)
    m_mx = meta if isinstance(meta, mx.array) else mx.array(meta, dtype=mx.uint32)
    p_2d = p_mx if is_2d else p_mx[0]
    m_2d = m_mx if is_2d else m_mx[0]

    if not _metal_active(mx):
        if m_rows >= min_m and dequant_dtype is not None:
            eff_deq_dt = _resolve_mlx_dtype(mx, dequant_dtype, default_bf16=True)
            w_deq = dequantize_xor_trellis_metal(p_2d, m_2d, K=k_dim, L=depth, dtype=eff_deq_dt)
            x_mm = x_2d if x_2d.dtype == eff_deq_dt else x_2d.astype(eff_deq_dt)
            out_2d = mx.matmul(x_mm, w_deq.T)
            if out_2d.dtype != x_2d.dtype:
                out_2d = out_2d.astype(x_2d.dtype)
            return out_2d.reshape(*out_prefix, n_dim)
        w_f32 = dequantize_xor_trellis_np(
            np.asarray(p_2d, dtype=np.uint32),
            np.asarray(m_2d, dtype=np.uint32),
            K=k_dim,
            L=depth,
        )
        x_f32 = np.asarray(x_2d.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
        out_2d = mx.array((x_f32 @ w_f32.T).astype(np.float32), dtype=x_2d.dtype)
        return out_2d.reshape(*out_prefix, n_dim)

    if m_rows >= min_m:
        eff_deq_dt = (
            x_2d.dtype
            if dequant_dtype is None
            else _resolve_mlx_dtype(mx, dequant_dtype, default_bf16=True)
        )
        w_deq = dequantize_xor_trellis_metal(p_2d, m_2d, K=k_dim, L=depth, dtype=eff_deq_dt)
        x_mm = x_2d if x_2d.dtype == eff_deq_dt else x_2d.astype(eff_deq_dt)
        out_2d = mx.matmul(x_mm, w_deq.T)
        if out_2d.dtype != x_2d.dtype:
            out_2d = out_2d.astype(x_2d.dtype)
        return out_2d.reshape(*out_prefix, n_dim)

    eff_lut = "tg_h2" if eff_lut_req == "auto" else eff_lut_req
    if (
        m_rows >= 3
        and depth in (12, 14)
        and eff_lut == "tg_h2"
        and (k_dim % XORT_GROUP_SIZE == 0)
        and x_2d.dtype in (mx.bfloat16, mx.float16)
    ):
        out_2d = _launch_rtile4_metal(
            mx,
            x_2d,
            p_2d,
            m_2d,
            n_dim=n_dim,
            k_dim=k_dim,
            m_rows=m_rows,
            depth=depth,
        )
        return out_2d.reshape(*out_prefix, n_dim)

    rhs0 = _get_dummy_u32(mx) if m_rows == 1 else mx.zeros((m_rows,), dtype=mx.uint32)
    lhs0 = _get_dummy_u32(mx) if m_rows == 1 else _get_lhs_repeat(mx, m_rows, 1)
    # Pass 2D buffers directly (`exp=0` in Metal), avoiding expand_dims & duplicate validation overhead.
    out_2d = _launch_qmv_metal(
        mx,
        x_2d,
        p_2d,
        m_2d,
        lhs0,
        rhs0,
        n_dim=n_dim,
        k_dim=k_dim,
        m_tasks=m_rows,
        depth=depth,
        eff_lut=eff_lut,
        m_tokens=m_rows,
    )
    return out_2d.reshape(*out_prefix, n_dim)


# ---------------------------------------------------------------------------
# 8. Fused Metal GPU Viterbi Encoders (`L=12/14/16`) with Per-Block H_ii Norm
# ---------------------------------------------------------------------------

_VITERBI_HEADER = """
#include <metal_stdlib>
using namespace metal;

inline float4 xort_load_f4(const device float* p) { return *(const device float4*)p; }
inline float4 xort_load_f4(const constant float* p) { return *(const constant float4*)p; }
"""

_OMEGA_NORM_PROLOGUE = r"""
    float my_om = (tid < 128u) ? max(om_sh[tid], 0.0f) : 0.0f;
    float my_w = (tid < 128u) ? w_sh[tid] : 0.0f;
    float span = max(d_max - d_min, 1e-6f);
    float mid = 0.5f * (d_min + d_max);
    float my_sb = my_om * span * (2.0f * fabs(my_w - mid) + 0.5f * span);

    float sg_om = simd_sum(my_om);
    float sg_sb = simd_sum(my_sb);
    if (lane == 0u) {
        red_c[simd_id] = sg_om;
        red_b[simd_id] = sg_sb;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float om_sum = (red_c[0] + red_c[1]) + (red_c[2] + red_c[3]);
    float sb_sum = (red_b[0] + red_b[1]) + (red_b[2] + red_b[3]);
    if (tid < 128u) {
        if (normalize_omega != 0u) {
            if (om_sum <= 0.0f) {
                om_sh[tid] = 1.0f;
            } else {
                float om_mean = om_sum * (1.0f / 128.0f);
                float om_scale = max(om_mean, sb_sum * (1.0f / 32768.0f));
                om_sh[tid] = my_om / max(om_scale, 1e-30f);
            }
        } else {
            om_sh[tid] = my_om;
        }
    }
"""


_VITERBI_L16_HEADER = r"""
#include <metal_stdlib>
using namespace metal;

template <typename PalPtr>
inline float xort_decode_l16_scalar_any(uint s, PalPtr pal) {
    uint slot = s & 3u;
    uint hist = s >> 2;
    uint p0 = popcount(hist & 0x1089u) & 1u;
    uint p1 = popcount(hist & 0x2112u) & 1u;
    uint q0 = popcount(hist & 0x0A24u) & 1u;
    uint q1 = popcount(hist & 0x2441u) & 1u;
    uint p  = p0 | (p1 << 1);
    uint bp = slot ^ (q0 | (q1 << 1));
    return pal[(p << 2) | bp];
}
"""


def _build_viterbi_l16_s1p_src() -> str:
    """Promoted fs-qgwm A1 Zero-Double-Pass Exact L=16 Viterbi (T=256 persistent, 0 B spill).

    Eliminates the 2nd DRAM pass & device barrier per step (prev_step_min folded on read),
    precomputes step-local 256 B ``err_tbl[2][16]`` from 64 B ``pal_sh[16]`` with compile-time
    zero-popcount XOR constants, and runs a persistent L2-resident worker pool.
    """
    tg_threads = 256
    n_g = 4096 // tg_threads  # 16
    n_sg = tg_threads // 32  # 8

    p_g_mask = 0
    qm_g_mask = 0
    for g in range(n_g):
        hi = g * tg_threads
        p0 = bin(hi & 0x0089).count("1") & 1
        p1 = bin(hi & 0x0112).count("1") & 1
        q0 = bin(hi & 0x0A24).count("1") & 1
        q1 = bin(hi & 0x0441).count("1") & 1
        p_g_mask |= (p0 | (p1 << 1)) << (2 * g)
        qm_g_mask |= (q0 | (q1 << 1)) << (2 * g)

    return f"""
    uint n_blocks = params[0];
    uint omega_per_blk = params[1];
    uint normalize_omega = params[2];
    float d_min = as_type<float>(params[3]);
    float d_max = as_type<float>(params[4]);

    uint tid = thread_position_in_threadgroup.x; // 0..255
    uint simd_id = tid >> 5;
    uint lane = thread_index_in_simdgroup;

    // Precompute tid's fixed parity bits ONCE for the entire kernel (zero popcounts in inner loop).
    uint p_tid  = (popcount(tid & 0x0089u) & 1u) | ((popcount(tid & 0x0112u) & 1u) << 1);
    uint qm_tid = (popcount(tid & 0x0A24u) & 1u) | ((popcount(tid & 0x0441u) & 1u) << 1);

    threadgroup float  w_sh[128];
    threadgroup float  om_sh[128];
    threadgroup float  pal_sh[16];
    threadgroup float4 err_tbl[2][16];
    threadgroup float  red_c[2][{n_sg}];
    threadgroup float  red_b[4];
    threadgroup uint   red_s[{n_sg}];

    if (tid < 16u) pal_sh[tid] = pal16_in[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 my_pal4 = float4(0.0f);
    if (tid < 16u) {{
        uint rp = (tid >> 2) << 2;
        uint rq = tid & 3u;
        my_pal4 = float4(pal_sh[rp | (0u ^ rq)], pal_sh[rp | (1u ^ rq)], pal_sh[rp | (2u ^ rq)], pal_sh[rp | (3u ^ rq)]);
    }}

    uint worker = threadgroup_position_in_grid.x;
    uint n_workers = threadgroups_per_grid.x;
    device half*  a0     = a_work + (size_t)worker * (2u * 16384u);
    device half*  a1     = a0 + 16384u;
    device uchar* bp_blk = bp_out + (size_t)worker * (128u * 4096u);
    for (uint blk = worker; blk < n_blocks; blk += n_workers) {{
        if (tid < 128u) {{
            w_sh[tid]  = w_in[(size_t)blk * 128u + tid];
            om_sh[tid] = omega_per_blk ? omega_in[(size_t)blk * 128u + tid] : omega_in[tid];
        }}
        for (uint q = tid; q < 4096u; q += {tg_threads}u) {{
            *(device half4*)(a0 + (q << 2)) = half4(0.0h);
        }}
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        {{
            float my_om = (tid < 128u) ? max(om_sh[tid], 0.0f) : 0.0f;
            float my_w  = (tid < 128u) ? w_sh[tid] : 0.0f;
            float span  = max(d_max - d_min, 1e-6f);
            float mid   = 0.5f * (d_min + d_max);
            float my_sb = my_om * span * (2.0f * fabs(my_w - mid) + 0.5f * span);
            float sg_om = simd_sum(my_om);
            float sg_sb = simd_sum(my_sb);
            if (lane == 0u && simd_id < 4u) {{
                red_c[0][simd_id] = sg_om;
                red_b[simd_id]    = sg_sb;
            }}
            if (tid < 16u) {{
                float wt127 = w_sh[127];
                float wc127 = (normalize_omega != 0u) ? clamp(wt127, d_min, d_max) : wt127;
                float4 df1 = my_pal4 - wc127;
                float4 df2 = (normalize_omega != 0u) ? (my_pal4 + (wc127 - 2.0f * wt127)) : df1;
                err_tbl[0][tid] = df1 * df2;
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float om_sum = (red_c[0][0] + red_c[0][1]) + (red_c[0][2] + red_c[0][3]);
            float sb_sum = (red_b[0] + red_b[1]) + (red_b[2] + red_b[3]);
            if (tid < 128u) {{
                if (normalize_omega != 0u) {{
                    if (om_sum <= 0.0f) om_sh[tid] = 1.0f;
                    else {{
                        float om_scale = max(om_sum * (1.0f / 128.0f), sb_sum * (1.0f / 32768.0f));
                        om_sh[tid] = my_om / max(om_scale, 1e-30f);
                    }}
                }} else {{
                    om_sh[tid] = my_om;
                }}
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint cur = 0u;
        float prev_step_min = 0.0f;

        for (int t = 127; t >= 1; --t) {{
            uint nxt = 1u - cur;
            device half* ac = (cur == 0u) ? a0 : a1;
            device half* an = (cur == 0u) ? a1 : a0;
            threadgroup float4* err_cur = err_tbl[cur];
            float4 om4 = float4(om_sh[t]);
            bool do_sub = (prev_step_min > 0.0f);

            float local_min = 1e38f;
            for (uint g = 0u; g < {n_g}u; ++g) {{
                uint q   = tid + g * {tg_threads}u;
                uint pb  = q << 2;
                uint pg  = p_tid ^ ((0x{p_g_mask:08X}u >> (g << 1)) & 3u);
                uint qmg = qm_tid ^ ((0x{qm_g_mask:08X}u >> (g << 1)) & 3u);

                float r0 = float(ac[q]);
                float c0 = do_sub ? float(half(max(r0 - prev_step_min, 0.0f))) : r0;
                float4 best = fma(om4, err_cur[(pg << 2) | qmg], float4(c0));
                uint h0 = 0u, h1 = 0u, h2 = 0u, h3 = 0u;

                #pragma unroll
                for (uint h = 1u; h < 4u; ++h) {{
                    float rc = float(ac[(h << 12) + q]);
                    float bc = do_sub ? float(half(max(rc - prev_step_min, 0.0f))) : rc;
                    float4 cc = fma(om4, err_cur[((pg ^ h) << 2) | (qmg ^ (h & 2u))], float4(bc));
                    if (cc.x < best.x) {{ best.x = cc.x; h0 = h; }}
                    if (cc.y < best.y) {{ best.y = cc.y; h1 = h; }}
                    if (cc.z < best.z) {{ best.z = cc.z; h2 = h; }}
                    if (cc.w < best.w) {{ best.w = cc.w; h3 = h; }}
                }}
                *(device half4*)(an + pb) = half4(
                    half(min(best.x, 60000.0f)),
                    half(min(best.y, 60000.0f)),
                    half(min(best.z, 60000.0f)),
                    half(min(best.w, 60000.0f))
                );
                bp_blk[(size_t)t * 4096u + q] = uchar(h0 | (h1 << 2) | (h2 << 4) | (h3 << 6));
                local_min = min(local_min, min(min(best.x, best.y), min(best.z, best.w)));
            }}
            if (tid < 16u) {{
                float wn = w_sh[t - 1];
                float wnc = (normalize_omega != 0u) ? clamp(wn, d_min, d_max) : wn;
                float4 df1 = my_pal4 - wnc;
                float4 df2 = (normalize_omega != 0u) ? (my_pal4 + (wnc - 2.0f * wn)) : df1;
                err_tbl[nxt][tid] = df1 * df2;
            }}
            float sg_m = simd_min(local_min);
            if (lane == 0u) red_c[cur][simd_id] = sg_m;
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            prev_step_min = min(min(min(red_c[cur][0], red_c[cur][1]), min(red_c[cur][2], red_c[cur][3])),
                                min(min(red_c[cur][4], red_c[cur][5]), min(red_c[cur][6], red_c[cur][7])));
            cur = nxt;
        }}

        device half* ac = (cur == 0u) ? a0 : a1;
        threadgroup float4* err_cur = err_tbl[cur];
        float4 om04 = float4(om_sh[0]);
        bool do_sub0 = (prev_step_min > 0.0f);
        float my_best = 1e38f;
        uint my_s0 = 0u;
        for (uint g = 0u; g < {n_g}u; ++g) {{
            uint q   = tid + g * {tg_threads}u;
            uint pb  = q << 2;
            uint pg  = p_tid ^ ((0x{p_g_mask:08X}u >> (g << 1)) & 3u);
            uint qmg = qm_tid ^ ((0x{qm_g_mask:08X}u >> (g << 1)) & 3u);
            #pragma unroll
            for (uint h = 0u; h < 4u; ++h) {{
                float rc = float(ac[(h << 12) + q]);
                float bc = do_sub0 ? float(half(max(rc - prev_step_min, 0.0f))) : rc;
                uint s_base = (h << 14) + pb;
                float4 cc = fma(om04, err_cur[((pg ^ h) << 2) | (qmg ^ (h & 2u))], float4(bc));
                if (cc.x < my_best) {{ my_best = cc.x; my_s0 = s_base + 0u; }}
                if (cc.y < my_best) {{ my_best = cc.y; my_s0 = s_base + 1u; }}
                if (cc.z < my_best) {{ my_best = cc.z; my_s0 = s_base + 2u; }}
                if (cc.w < my_best) {{ my_best = cc.w; my_s0 = s_base + 3u; }}
            }}
        }}

        float sg_min = simd_min(my_best);
        uint win_mask = simd_or((my_best == sg_min) ? (1u << lane) : 0u);
        uint win_lane = ctz(win_mask);
        uint sg_s0 = simd_shuffle(my_s0, win_lane);
        if (lane == 0u) {{ red_c[cur][simd_id] = sg_min; red_s[simd_id] = sg_s0; }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {{
            float g_best = red_c[cur][0];
            uint s = red_s[0];
            for (uint i = 1u; i < {n_sg}u; ++i) {{
                if (red_c[cur][i] < g_best) {{ g_best = red_c[cur][i]; s = red_s[i]; }}
            }}
            device float* ro = recon_out + (size_t)blk * 128u;
            device uchar* co = codes_out + (size_t)blk * 128u;
            for (uint t = 0u; t < 128u; ++t) {{
                ro[t] = xort_decode_l16_scalar_any(s, pal_sh);
                co[t] = uchar(s & 3u);
                uint suf = s >> 2;
                if (t + 1u < 128u) {{
                    uchar pk = bp_blk[(size_t)(t + 1u) * 4096u + (suf >> 2)];
                    uint h = (uint(pk) >> ((suf & 3u) << 1)) & 3u;
                    s = (h << 14) | suf;
                }} else {{
                    bnd_out[blk] = suf;
                }}
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
"""


_SELECT_PACK_GPU_SRC = r"""
    uint n_blocks = params[0];
    uint n_alpha  = params[1];
    float pal_rms = as_type<float>(params[2]);
    uint bnd_mask = params[3];

    uint blk  = (threadgroup_position_in_grid.x * 4u) + simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup; // 0..31 (4 weights per lane -> 128 weights)
    if (blk >= n_blocks) return;

    float w0 = w_raw_in[(size_t)blk * 128u + lane * 4u + 0u];
    float w1 = w_raw_in[(size_t)blk * 128u + lane * 4u + 1u];
    float w2 = w_raw_in[(size_t)blk * 128u + lane * 4u + 2u];
    float w3 = w_raw_in[(size_t)blk * 128u + lane * 4u + 3u];

    float p0 = om_prob_in[(size_t)blk * 128u + lane * 4u + 0u];
    float p1 = om_prob_in[(size_t)blk * 128u + lane * 4u + 1u];
    float p2 = om_prob_in[(size_t)blk * 128u + lane * 4u + 2u];
    float p3 = om_prob_in[(size_t)blk * 128u + lane * 4u + 3u];

    float best_err = 1e38f;
    uint  best_ai  = 0u;
    ushort best_sc_u16 = 0u;

    for (uint ai = 0u; ai < n_alpha; ++ai) {
        size_t base = ((size_t)ai * (size_t)n_blocks + (size_t)blk) * 128u + lane * 4u;
        float z0 = recons_in[base + 0u] * pal_rms;
        float z1 = recons_in[base + 1u] * pal_rms;
        float z2 = recons_in[base + 2u] * pal_rms;
        float z3 = recons_in[base + 3u] * pal_rms;

        float l_num = fma(w0 * z0, p0, fma(w1 * z1, p1, fma(w2 * z2, p2, (w3 * z3) * p3)));
        float l_den = fma(z0 * z0, p0, fma(z1 * z1, p1, fma(z2 * z2, p2, (z3 * z3) * p3)));
        float num = simd_sum(l_num);
        float den = simd_sum(l_den);

        float sc_opt;
        if (den > 1e-24f) {
            sc_opt = num / max(den, 1e-24f);
        } else {
            float l_nu = fma(w0, z0, fma(w1, z1, fma(w2, z2, w3 * z3)));
            float l_du = fma(z0, z0, fma(z1, z1, fma(z2, z2, z3 * z3)));
            float du = simd_sum(l_du);
            float nu = simd_sum(l_nu);
            sc_opt = (du > 1e-24f) ? (nu / max(du, 1e-24f)) : 0.0f;
        }
        half sc_h = half(clamp(sc_opt, -65504.0f, 65504.0f));
        float sc_f = float(sc_h);

        float d0 = w0 - z0 * sc_f;
        float d1 = w1 - z1 * sc_f;
        float d2 = w2 - z2 * sc_f;
        float d3 = w3 - z3 * sc_f;
        float l_err = fma(d0 * d0, p0, fma(d1 * d1, p1, fma(d2 * d2, p2, (d3 * d3) * p3)));
        float err = simd_sum(l_err);

        if (ai == 0u || err < best_err) {
            best_err = err;
            best_ai = ai;
            best_sc_u16 = as_type<ushort>(sc_h);
        }
    }

    size_t c_base = ((size_t)best_ai * (size_t)n_blocks + (size_t)blk) * 128u;
    if (lane < 8u) {
        uint word = 0u;
        uint off = lane * 16u;
        #pragma unroll
        for (uint k = 0u; k < 16u; ++k) {
            word |= (uint(codes_in[c_base + off + k]) & 3u) << (k * 2u);
        }
        packed_out[(size_t)blk * 8u + lane] = word;
    }
    if (lane == 0u) {
        uint bnd = bnds_in[(size_t)best_ai * (size_t)n_blocks + (size_t)blk] & bnd_mask;
        meta_out[blk] = bnd | (uint(best_sc_u16) << 16);
    }
"""


def _get_select_pack_kernel(mx: Any) -> Any:
    """Promoted fs-qgwm A1 GPU alpha-sweep select, scale opt & bit-pack kernel (0 B spill)."""
    global _SELECT_PACK_KERNEL
    if _SELECT_PACK_KERNEL is None:
        _SELECT_PACK_KERNEL = mx.fast.metal_kernel(
            name="xort_select_pack_gpu",
            input_names=["w_raw_in", "om_prob_in", "recons_in", "codes_in", "bnds_in", "params"],
            output_names=["packed_out", "meta_out"],
            source=_SELECT_PACK_GPU_SRC,
            header=_VITERBI_L16_HEADER,
            ensure_row_contiguous=True,
        )
    return _SELECT_PACK_KERNEL


def _extract_pal16_from_l16_decoded_states_np(ds_f32: np.ndarray) -> np.ndarray | None:
    """Recover the 16-entry palette from a 65536-entry L=16 decoded_states table if exact."""
    pal = np.empty((16,), dtype=np.float32)
    for p_idx, hist in enumerate((0x0000, 0x1000, 0x0002, 0x1002)):
        base = hist << 2
        pal[p_idx * 4 : (p_idx + 1) * 4] = ds_f32[base : base + 4]
    if np.array_equal(ds_f32, build_decoded_states_np(16, MASKS_BY_L[16], pal)):
        return pal
    return None


def _get_viterbi_kernel(mx: Any, L: int) -> Any:
    kern = _VITERBI_KERNELS.get(L)
    if kern is not None:
        return kern

    if L == 12:
        src = (
            r"""
    uint blk = threadgroup_position_in_grid.x;
    uint n_blocks = params[0];
    uint omega_per_blk = params[1];
    uint normalize_omega = params[2];
    float d_min = as_type<float>(params[3]);
    float d_max = as_type<float>(params[4]);
    if (blk >= n_blocks) return;

    uint tid = thread_position_in_threadgroup.x; // 0..255
    uint simd_id = tid >> 5;
    uint lane = thread_index_in_simdgroup;

    threadgroup float a_buf[2][1024];
    threadgroup float w_sh[128];
    threadgroup float om_sh[128];
    threadgroup float red_c[8];
    threadgroup float red_b[8];
    threadgroup uint red_s[8];

    if (tid < 128u) {
        w_sh[tid] = w_in[(size_t)blk * 128u + tid];
        om_sh[tid] = omega_per_blk ? omega_in[(size_t)blk * 128u + tid] : omega_in[tid];
    }
    uint p_base = tid << 2;
    a_buf[0][p_base + 0u] = 0.0f;
    a_buf[0][p_base + 1u] = 0.0f;
    a_buf[0][p_base + 2u] = 0.0f;
    a_buf[0][p_base + 3u] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
"""
            + _OMEGA_NORM_PROLOGUE
            + r"""
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device uchar* bp_blk = bp_out + (size_t)blk * (128u * 256u);
    uint cur = 0u;
    for (int t = 127; t >= 1; --t) {
        uint nxt = 1u - cur;
        float wt = w_sh[t];
        float om = om_sh[t];
        float w_clip = (normalize_omega != 0u) ? clamp(wt, d_min, d_max) : wt;
        float w_shf = w_clip - 2.0f * wt;

        float b0, b1, b2, b3;
        uint h0 = 0u, h1 = 0u, h2 = 0u, h3 = 0u;
        {
            float base_c = a_buf[cur][tid];
            float4 ds = xort_load_f4(decoded_states + p_base);
            float4 df1 = ds - w_clip;
            float4 df2 = (normalize_omega != 0u) ? (ds + w_shf) : df1;
            float4 cc = fma(float4(om), df1 * df2, float4(base_c));
            b0 = cc.x; b1 = cc.y; b2 = cc.z; b3 = cc.w;
        }
        #pragma unroll
        for (uint h = 1u; h < 4u; ++h) {
            float base_c = a_buf[cur][(h << 8) + tid];
            float4 ds = xort_load_f4(decoded_states + (h << 10) + p_base);
            float4 df1 = ds - w_clip;
            float4 df2 = (normalize_omega != 0u) ? (ds + w_shf) : df1;
            float4 cc = fma(float4(om), df1 * df2, float4(base_c));
            if (cc.x < b0) { b0 = cc.x; h0 = h; }
            if (cc.y < b1) { b1 = cc.y; h1 = h; }
            if (cc.z < b2) { b2 = cc.z; h2 = h; }
            if (cc.w < b3) { b3 = cc.w; h3 = h; }
        }
        a_buf[nxt][p_base + 0u] = b0;
        a_buf[nxt][p_base + 1u] = b1;
        a_buf[nxt][p_base + 2u] = b2;
        a_buf[nxt][p_base + 3u] = b3;
        bp_blk[(size_t)t * 256u + tid] = uchar(h0 | (h1 << 2) | (h2 << 4) | (h3 << 6));
        cur = nxt;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float w0 = w_sh[0];
    float om0 = om_sh[0];
    float w0_clip = (normalize_omega != 0u) ? clamp(w0, d_min, d_max) : w0;
    float w0_shf = w0_clip - 2.0f * w0;
    float my_best = 1e38f;
    uint my_s0 = 0u;
    #pragma unroll
    for (uint h = 0u; h < 4u; ++h) {
        float base_c = a_buf[cur][(h << 8) + tid];
        uint s_base = (h << 10) + p_base;
        float4 ds = xort_load_f4(decoded_states + s_base);
        float4 df1 = ds - w0_clip;
        float4 df2 = (normalize_omega != 0u) ? (ds + w0_shf) : df1;
        float4 cc = fma(float4(om0), df1 * df2, float4(base_c));
        if (cc.x < my_best) { my_best = cc.x; my_s0 = s_base + 0u; }
        if (cc.y < my_best) { my_best = cc.y; my_s0 = s_base + 1u; }
        if (cc.z < my_best) { my_best = cc.z; my_s0 = s_base + 2u; }
        if (cc.w < my_best) { my_best = cc.w; my_s0 = s_base + 3u; }
    }

    float sg_min = simd_min(my_best);
    uint win_mask = simd_or((my_best == sg_min) ? (1u << lane) : 0u);
    uint win_lane = ctz(win_mask);
    uint sg_s0 = simd_shuffle(my_s0, win_lane);
    if (lane == 0u) { red_c[simd_id] = sg_min; red_s[simd_id] = sg_s0; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float g_best = red_c[0];
        uint s = red_s[0];
        for (uint i = 1u; i < 8u; ++i) {
            if (red_c[i] < g_best) { g_best = red_c[i]; s = red_s[i]; }
        }
        device float* ro = recon_out + (size_t)blk * 128u;
        device uchar* co = codes_out + (size_t)blk * 128u;
        for (uint t = 0u; t < 128u; ++t) {
            ro[t] = decoded_states[s];
            co[t] = uchar(s & 3u);
            uint suf = s >> 2;
            if (t + 1u < 128u) {
                uchar pk = bp_blk[(size_t)(t + 1u) * 256u + (suf >> 2)];
                uint h = (uint(pk) >> ((suf & 3u) << 1)) & 3u;
                s = (h << 10) | suf;
            } else {
                bnd_out[blk] = suf;
            }
        }
    }
"""
        )
        kern = mx.fast.metal_kernel(
            name="xort_viterbi_g128_l12",
            input_names=["w_in", "omega_in", "decoded_states", "params"],
            output_names=["recon_out", "codes_out", "bnd_out", "bp_out"],
            source=src,
            header=_VITERBI_HEADER,
            ensure_row_contiguous=True,
        )
    elif L == 14:
        src = (
            r"""
    uint blk = threadgroup_position_in_grid.x;
    uint n_blocks = params[0];
    uint omega_per_blk = params[1];
    uint normalize_omega = params[2];
    float d_min = as_type<float>(params[3]);
    float d_max = as_type<float>(params[4]);
    if (blk >= n_blocks) return;

    uint tid = thread_position_in_threadgroup.x; // 0..255
    uint simd_id = tid >> 5;
    uint lane = thread_index_in_simdgroup;

    threadgroup half a_buf[2][4096];
    threadgroup float w_sh[128];
    threadgroup float om_sh[128];
    threadgroup float red_c[8];
    threadgroup float red_b[8];
    threadgroup uint red_s[8];

    if (tid < 128u) {
        w_sh[tid] = w_in[(size_t)blk * 128u + tid];
        om_sh[tid] = omega_per_blk ? omega_in[(size_t)blk * 128u + tid] : omega_in[tid];
    }
    for (uint q = tid; q < 1024u; q += 256u) {
        uint pb = q << 2;
        a_buf[0][pb + 0u] = half(0.0h);
        a_buf[0][pb + 1u] = half(0.0h);
        a_buf[0][pb + 2u] = half(0.0h);
        a_buf[0][pb + 3u] = half(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
"""
            + _OMEGA_NORM_PROLOGUE
            + r"""
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device uchar* bp_blk = bp_out + (size_t)blk * (128u * 1024u);
    uint cur = 0u;
    for (int t = 127; t >= 1; --t) {
        uint nxt = 1u - cur;
        float wt = w_sh[t];
        float om = om_sh[t];
        float w_clip = (normalize_omega != 0u) ? clamp(wt, d_min, d_max) : wt;
        float w_shf = w_clip - 2.0f * wt;

        float local_min = 1e38f;
        float vals[16];
        uchar bpk[4];

        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) {
            uint q = tid + g * 256u;
            uint pb = q << 2;
            float b0, b1, b2, b3;
            uint h0 = 0u, h1 = 0u, h2 = 0u, h3 = 0u;
            {
                float base_c = float(a_buf[cur][q]);
                float4 ds = xort_load_f4(decoded_states + pb);
                float4 df1 = ds - w_clip;
                float4 df2 = (normalize_omega != 0u) ? (ds + w_shf) : df1;
                float4 cc = fma(float4(om), df1 * df2, float4(base_c));
                b0 = cc.x; b1 = cc.y; b2 = cc.z; b3 = cc.w;
            }
            #pragma unroll
            for (uint h = 1u; h < 4u; ++h) {
                float base_c = float(a_buf[cur][(h << 10) + q]);
                float4 ds = xort_load_f4(decoded_states + (h << 12) + pb);
                float4 df1 = ds - w_clip;
                float4 df2 = (normalize_omega != 0u) ? (ds + w_shf) : df1;
                float4 cc = fma(float4(om), df1 * df2, float4(base_c));
                if (cc.x < b0) { b0 = cc.x; h0 = h; }
                if (cc.y < b1) { b1 = cc.y; h1 = h; }
                if (cc.z < b2) { b2 = cc.z; h2 = h; }
                if (cc.w < b3) { b3 = cc.w; h3 = h; }
            }
            vals[g * 4u + 0u] = b0; vals[g * 4u + 1u] = b1;
            vals[g * 4u + 2u] = b2; vals[g * 4u + 3u] = b3;
            bpk[g] = uchar(h0 | (h1 << 2) | (h2 << 4) | (h3 << 6));
            local_min = min(local_min, min(min(b0, b1), min(b2, b3)));
        }

        float sg_m = simd_min(local_min);
        if (lane == 0u) red_c[simd_id] = sg_m;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float step_min = min(min(min(red_c[0], red_c[1]), min(red_c[2], red_c[3])),
                             min(min(red_c[4], red_c[5]), min(red_c[6], red_c[7])));

        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) {
            uint q = tid + g * 256u;
            uint pb = q << 2;
            a_buf[nxt][pb + 0u] = half(min(vals[g * 4u + 0u] - step_min, 60000.0f));
            a_buf[nxt][pb + 1u] = half(min(vals[g * 4u + 1u] - step_min, 60000.0f));
            a_buf[nxt][pb + 2u] = half(min(vals[g * 4u + 2u] - step_min, 60000.0f));
            a_buf[nxt][pb + 3u] = half(min(vals[g * 4u + 3u] - step_min, 60000.0f));
            bp_blk[(size_t)t * 1024u + q] = bpk[g];
        }
        cur = nxt;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float w0 = w_sh[0];
    float om0 = om_sh[0];
    float w0_clip = (normalize_omega != 0u) ? clamp(w0, d_min, d_max) : w0;
    float w0_shf = w0_clip - 2.0f * w0;
    float my_best = 1e38f;
    uint my_s0 = 0u;
    for (uint g = 0u; g < 4u; ++g) {
        uint q = tid + g * 256u;
        uint pb = q << 2;
        #pragma unroll
        for (uint h = 0u; h < 4u; ++h) {
            float base_c = float(a_buf[cur][(h << 10) + q]);
            uint s_base = (h << 12) + pb;
            float4 ds = xort_load_f4(decoded_states + s_base);
            float4 df1 = ds - w0_clip;
            float4 df2 = (normalize_omega != 0u) ? (ds + w0_shf) : df1;
            float4 cc = fma(float4(om0), df1 * df2, float4(base_c));
            if (cc.x < my_best) { my_best = cc.x; my_s0 = s_base + 0u; }
            if (cc.y < my_best) { my_best = cc.y; my_s0 = s_base + 1u; }
            if (cc.z < my_best) { my_best = cc.z; my_s0 = s_base + 2u; }
            if (cc.w < my_best) { my_best = cc.w; my_s0 = s_base + 3u; }
        }
    }

    float sg_min = simd_min(my_best);
    uint win_mask = simd_or((my_best == sg_min) ? (1u << lane) : 0u);
    uint win_lane = ctz(win_mask);
    uint sg_s0 = simd_shuffle(my_s0, win_lane);
    if (lane == 0u) { red_c[simd_id] = sg_min; red_s[simd_id] = sg_s0; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float g_best = red_c[0];
        uint s = red_s[0];
        for (uint i = 1u; i < 8u; ++i) {
            if (red_c[i] < g_best) { g_best = red_c[i]; s = red_s[i]; }
        }
        device float* ro = recon_out + (size_t)blk * 128u;
        device uchar* co = codes_out + (size_t)blk * 128u;
        for (uint t = 0u; t < 128u; ++t) {
            ro[t] = decoded_states[s];
            co[t] = uchar(s & 3u);
            uint suf = s >> 2;
            if (t + 1u < 128u) {
                uchar pk = bp_blk[(size_t)(t + 1u) * 1024u + (suf >> 2)];
                uint h = (uint(pk) >> ((suf & 3u) << 1)) & 3u;
                s = (h << 12) | suf;
            } else {
                bnd_out[blk] = suf;
            }
        }
    }
"""
        )
        kern = mx.fast.metal_kernel(
            name="xort_viterbi_g128_l14",
            input_names=["w_in", "omega_in", "decoded_states", "params"],
            output_names=["recon_out", "codes_out", "bnd_out", "bp_out"],
            source=src,
            header=_VITERBI_HEADER,
            ensure_row_contiguous=True,
        )
    elif L == 16:
        kern = mx.fast.metal_kernel(
            name="xort_viterbi_g128_l16",
            input_names=["w_in", "omega_in", "pal16_in", "params"],
            output_names=["recon_out", "codes_out", "bnd_out", "bp_out", "a_work"],
            source=_build_viterbi_l16_s1p_src(),
            header=_VITERBI_L16_HEADER,
            ensure_row_contiguous=True,
        )
    else:
        raise ValueError(f"Unsupported trellis depth L={L}")

    _VITERBI_KERNELS[L] = kern
    return kern


def _f32_to_u32_bits(val: float) -> int:
    return int(struct.unpack("<I", struct.pack("<f", float(val)))[0])


def viterbi_encode_xor_trellis_gpu(
    w_blocks: Any,
    omega: Any | None = None,
    *,
    L: int = DEFAULT_XORT_L,
    decoded_states: Any | None = None,
    pal16: Any | None = None,
    normalize_omega: bool = True,
    chunk_blocks: int | None = None,
) -> tuple[Any, Any, Any]:
    """Encode ``(n_blocks, 128)`` weights via fused Metal GPU Viterbi at ``L in {12, 14, 16}``.

    At ``L=16`` uses the promoted ``fs-qgwm`` A1 single-pass, zero-popcount, persistent
    worker-pool Metal kernel (``2.2x–2.3x`` faster, bit-exact, ``0 B`` spill).
    Applies per-block ``H_ii`` normalization and target-clamped step costs by default
    (``normalize_omega=True``) so ``L=14`` / ``L=16`` FP16 path metrics never saturate on
    extreme outlier weights or high-dynamic-range ``h_diag`` spikes. Falls back cleanly to
    `viterbi_encode_xor_trellis_np` when running on CPU.
    """
    mx = _import_mlx()
    depth = _validate_depth(L)

    w_mx = w_blocks if isinstance(w_blocks, mx.array) else mx.array(w_blocks, dtype=mx.float32)  # guard: allow-fp32
    if w_mx.ndim != 2 or int(w_mx.shape[1]) != XORT_GROUP_SIZE:
        raise ValueError(f"w_blocks must have shape (n_blocks, 128), got {w_mx.shape}")
    n_tot = int(w_mx.shape[0])
    if n_tot == 0:
        return (
            mx.zeros((0, XORT_GROUP_SIZE), dtype=mx.float32),  # guard: allow-fp32
            mx.zeros((0, XORT_GROUP_SIZE), dtype=mx.uint8),
            mx.zeros((0,), dtype=mx.uint32),
        )

    if omega is None:
        om_mx = mx.ones((XORT_GROUP_SIZE,), dtype=mx.float32)  # guard: allow-fp32
    else:
        om_mx = omega if isinstance(omega, mx.array) else mx.array(omega, dtype=mx.float32)  # guard: allow-fp32
        if om_mx.ndim == 1:
            if int(om_mx.shape[0]) != XORT_GROUP_SIZE:
                raise ValueError(f"1D omega must have shape (128,), got {om_mx.shape}")
        elif om_mx.ndim == 2:
            if tuple(int(d) for d in om_mx.shape) != (n_tot, XORT_GROUP_SIZE):
                raise ValueError(
                    f"2D omega shape {om_mx.shape} != expected {(n_tot, XORT_GROUP_SIZE)}"
                )
        else:
            raise ValueError(f"omega must be 1D (128,) or 2D (n_blocks, 128), got {om_mx.shape}")

    pal16_mx: Any | None = None
    ds_mx: Any | None = None
    ds_np_fallback: np.ndarray | None = None
    pal16_np_fallback: np.ndarray = PAL16_FP4

    if pal16 is not None and decoded_states is not None:
        raise ValueError("Pass at most one of pal16 or decoded_states")

    if pal16 is not None:
        if pal16 is PAL16_FP4:
            pal16_mx = _get_pal16_mx(mx, normalized=False)
            pal16_np_fallback = PAL16_FP4
            d_min, d_max = float(np.min(PAL16_FP4)), float(np.max(PAL16_FP4))
            if depth != 16:
                ds_mx = _get_decoded_states_mx(mx, depth, normalized=False)
        elif pal16 is PAL16_FP4_NORM:
            pal16_mx = _get_pal16_mx(mx, normalized=True)
            pal16_np_fallback = PAL16_FP4_NORM
            d_min, d_max = float(np.min(PAL16_FP4_NORM)), float(np.max(PAL16_FP4_NORM))
            if depth != 16:
                ds_mx = _get_decoded_states_mx(mx, depth, normalized=True)
        else:
            pal_arr = np.asarray(pal16, dtype=np.float32)
            if pal_arr.shape != (16,):
                raise ValueError(f"pal16 must have shape (16,), got {pal_arr.shape}")
            pal16_np_fallback = pal_arr
            d_min, d_max = float(np.min(pal_arr)), float(np.max(pal_arr))
            pal16_mx = mx.array(pal_arr, dtype=mx.float32)  # guard: allow-fp32
            if depth != 16:
                ds_mx = mx.array(
                    build_decoded_states_np(depth, MASKS_BY_L[depth], pal_arr),
                    dtype=mx.float32,  # guard: allow-fp32
                )
    elif decoded_states is None:
        pal16_np_fallback = PAL16_FP4
        d_min, d_max = float(np.min(PAL16_FP4)), float(np.max(PAL16_FP4))
        if depth == 16:
            pal16_mx = _get_pal16_mx(mx, normalized=False)
        else:
            ds_mx = _get_decoded_states_mx(mx, depth, normalized=False)
    else:
        if depth == 16 and decoded_states is _DS_MX_CACHE.get((16, False)):
            pal16_mx = _get_pal16_mx(mx, normalized=False)
            pal16_np_fallback = PAL16_FP4
            d_min, d_max = float(np.min(PAL16_FP4)), float(np.max(PAL16_FP4))
        elif depth == 16 and decoded_states is _DS_MX_CACHE.get((16, True)):
            pal16_mx = _get_pal16_mx(mx, normalized=True)
            pal16_np_fallback = PAL16_FP4_NORM
            d_min, d_max = float(np.min(PAL16_FP4_NORM)), float(np.max(PAL16_FP4_NORM))
        else:
            ds_mx = (
                decoded_states
                if isinstance(decoded_states, mx.array)
                else mx.array(decoded_states, dtype=mx.float32)  # guard: allow-fp32
            )
            if tuple(int(d) for d in ds_mx.shape) != (1 << depth,):
                raise ValueError(
                    f"decoded_states must have shape ({1 << depth},) for L={depth}, got {ds_mx.shape}"
                )
            ds_mx = mx.contiguous(ds_mx.astype(mx.float32))  # guard: allow-fp32
            mx.eval(ds_mx)  # guard: allow-eval
            ds_np_check = np.asarray(ds_mx, dtype=np.float32)
            ds_np_fallback = ds_np_check
            d_min, d_max = float(np.min(ds_np_check)), float(np.max(ds_np_check))
            if depth == 16:
                pal_extracted = _extract_pal16_from_l16_decoded_states_np(ds_np_check)
                if pal_extracted is not None:
                    pal16_mx = mx.array(pal_extracted, dtype=mx.float32)  # guard: allow-fp32
                    pal16_np_fallback = pal_extracted

    use_metal = _metal_active(mx) and not (depth == 16 and pal16_mx is None)
    if not use_metal:
        w_np = np.asarray(w_mx.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
        om_np = None if omega is None else np.asarray(om_mx.astype(mx.float32), dtype=np.float64)  # guard: allow-fp32
        if ds_np_fallback is None and ds_mx is not None:
            ds_np_fallback = np.asarray(ds_mx, dtype=np.float32)
        r_np, c_np, b_np = viterbi_encode_xor_trellis_np(
            w_np,
            om_np,
            L=depth,
            pal16=pal16_np_fallback,
            decoded_states=ds_np_fallback,
            normalize_omega=normalize_omega,
        )
        return (
            mx.array(r_np, dtype=mx.float32),  # guard: allow-fp32
            mx.array(c_np, dtype=mx.uint8),
            mx.array(b_np, dtype=mx.uint32),
        )

    om_per_blk = 1 if om_mx.ndim == 2 else 0
    # L=16 uses the A1 persistent L2-resident worker pool (fixed <= 128 workers -> <= 72 MiB
    # scratch regardless of n_blocks), so large layers run in a single GPU launch by default.
    eff_chunk = (
        {12: 2048, 14: 1024, 16: 16384}[depth]
        if chunk_blocks is None
        else _validate_positive_int(chunk_blocks, "chunk_blocks")
    )
    kern = _get_viterbi_kernel(mx, depth)
    d_min_bits = _f32_to_u32_bits(d_min)
    d_max_bits = _f32_to_u32_bits(d_max)
    norm_flag = 1 if normalize_omega else 0

    recons: list[Any] = []
    codes: list[Any] = []
    bnds: list[Any] = []
    om_1d = mx.contiguous(om_mx.astype(mx.float32)) if not om_per_blk else None  # guard: allow-fp32

    for s0 in range(0, n_tot, eff_chunk):
        s1 = min(s0 + eff_chunk, n_tot)
        nb = s1 - s0
        wc = mx.contiguous(w_mx[s0:s1].astype(mx.float32))  # guard: allow-fp32
        omc = (
            mx.contiguous(om_mx[s0:s1].astype(mx.float32))  # guard: allow-fp32
            if om_per_blk
            else om_1d
        )
        params = _get_u32_params(mx, nb, om_per_blk, norm_flag, d_min_bits, d_max_bits)
        if depth == 12:
            r_c, c_c, b_c, _bp = kern(  # guard: allow-fp32
                inputs=[wc, omc, ds_mx, params],
                grid=(nb * 256, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(nb, XORT_GROUP_SIZE), (nb, XORT_GROUP_SIZE), (nb,), (nb, XORT_GROUP_SIZE, 256)],
                output_dtypes=[mx.float32, mx.uint8, mx.uint32, mx.uint8],
            )
            del _bp
        elif depth == 14:
            r_c, c_c, b_c, _bp = kern(  # guard: allow-fp32
                inputs=[wc, omc, ds_mx, params],
                grid=(nb * 256, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(nb, XORT_GROUP_SIZE), (nb, XORT_GROUP_SIZE), (nb,), (nb, XORT_GROUP_SIZE, 1024)],
                output_dtypes=[mx.float32, mx.uint8, mx.uint32, mx.uint8],
            )
            del _bp
        else:
            n_workers = min(nb, DEFAULT_XORT_L16_MAX_WORKERS)
            r_c, c_c, b_c, _bp, _aw = kern(  # guard: allow-fp32
                inputs=[wc, omc, pal16_mx, params],
                grid=(n_workers * 256, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[
                    (nb, XORT_GROUP_SIZE),
                    (nb, XORT_GROUP_SIZE),
                    (nb,),
                    (n_workers, XORT_GROUP_SIZE, 4096),
                    (n_workers, 2, 16384),
                ],
                output_dtypes=[mx.float32, mx.uint8, mx.uint32, mx.uint8, mx.float16],
            )
            del _bp, _aw
        if s0 > 0 or s1 < n_tot:
            mx.eval(r_c, c_c, b_c)  # guard: allow-eval
            if depth >= 14:
                mx.clear_cache()
        recons.append(r_c)
        codes.append(c_c)
        bnds.append(b_c)

    if len(recons) == 1:
        return recons[0], codes[0], bnds[0]
    return mx.concatenate(recons, axis=0), mx.concatenate(codes, axis=0), mx.concatenate(bnds, axis=0)


# ---------------------------------------------------------------------------
# 9. High-Level Weight Quantizer (`1-alpha` / `2-alpha`, Mixed `L=12/14/16`)
# ---------------------------------------------------------------------------


def _prepare_h_diag_blocks_np(
    h_diag: Any | None,
    *,
    orig_prefix: tuple[int, ...],
    k_dim: int,
    n_g128: int,
    dead_floor_frac: float = DEFAULT_XORT_DEAD_FLOOR_FRAC,
) -> tuple[np.ndarray, np.ndarray]:
    """Build padded ``(n_rows, n_g128, 128)`` weights for Viterbi & scale opt (zero on pad cols).

    Inside mixed active+dead 128-blocks (`fs-ficg` Part A), floors dead valid channels
    (`h <= 1e-12`) to `dead_floor_frac * mean_alive` so Viterbi DP state transitions cannot dump
    garbage into zero-weighted channels; all-dead 128-blocks fall back cleanly to uniform weight
    over valid (non-pad) columns.
    """
    if isinstance(dead_floor_frac, bool):
        raise ValueError(f"dead_floor_frac must be finite and >= 0, got {dead_floor_frac!r}")
    dff = float(dead_floor_frac)
    if (not math.isfinite(dff)) or dff < 0.0:
        raise ValueError(f"dead_floor_frac must be finite and >= 0, got {dead_floor_frac!r}")
    k_pad = n_g128 * XORT_GROUP_SIZE
    n_rows = int(math.prod(orig_prefix))
    valid_mask = np.zeros((k_pad,), dtype=np.float64)
    valid_mask[:k_dim] = 1.0

    if h_diag is None:
        om_pad = np.broadcast_to(valid_mask[None, :], (n_rows, k_pad)).copy()
    else:
        h_np = np.asarray(h_diag, dtype=np.float64)
        if not np.all(np.isfinite(h_np)):
            raise ValueError("h_diag must contain only finite values")
        if np.any(h_np < 0.0):
            raise ValueError("h_diag must be non-negative")
        if h_np.ndim == 1 and int(h_np.shape[0]) == k_dim:
            h_2d = np.broadcast_to(h_np[None, :], (n_rows, k_dim))
        elif len(orig_prefix) == 2 and h_np.ndim == 2 and tuple(int(d) for d in h_np.shape) == (orig_prefix[0], k_dim):
            h_2d = np.repeat(h_np, orig_prefix[1], axis=0)
        elif tuple(int(d) for d in h_np.shape) == (*orig_prefix, k_dim):
            h_2d = h_np.reshape(n_rows, k_dim)
        else:
            raise ValueError(
                f"Incompatible h_diag shape {h_np.shape} for weight shape {(*orig_prefix, k_dim)}"
            )
        om_pad = np.zeros((n_rows, k_pad), dtype=np.float64)
        om_pad[:, :k_dim] = h_2d

    om_blk = om_pad.reshape(n_rows, n_g128, XORT_GROUP_SIZE)
    valid_blk = valid_mask.reshape(1, n_g128, XORT_GROUP_SIZE)
    valid_bool = valid_blk > 0.0
    valid_cnt = np.maximum(np.sum(valid_blk, axis=-1, keepdims=True), 1.0)

    alive_blk = valid_bool & (om_blk > XORT_DEAD_CHANNEL_EPS)
    alive_cnt = np.sum(alive_blk, axis=-1, keepdims=True)
    has_alive = alive_cnt > 0
    alive_sum = np.sum(np.where(alive_blk, om_blk, 0.0), axis=-1, keepdims=True)
    mean_alive = np.where(has_alive, alive_sum / np.maximum(alive_cnt, 1), 0.0)

    if dff > 0.0 and h_diag is not None:
        dead_valid = valid_bool & ~alive_blk & has_alive
        om_eff = np.where(dead_valid, np.maximum(om_blk, dff * mean_alive), om_blk)
    else:
        om_eff = om_blk

    blk_sum = np.sum(om_eff, axis=-1, keepdims=True)
    # All-dead 128-blocks fall back cleanly to uniform weight over valid (non-pad) columns.
    om_prob = np.where(has_alive, om_eff / np.maximum(blk_sum, 1e-300), valid_blk / valid_cnt)
    om_vit = np.where(has_alive, om_eff, valid_blk)
    return om_vit, om_prob


def quantize_xor_trellis_weights(
    w: Any,
    *,
    h_diag: Any | None = None,
    L: int = DEFAULT_XORT_L,
    n_alpha: int = 2,
    alpha_grid: tuple[float, ...] | None = None,
    normalize_omega: bool = True,
    chunk_blocks: int | None = None,
    return_stats: bool = False,
    dead_floor_frac: float = DEFAULT_XORT_DEAD_FLOOR_FRAC,
) -> tuple[Any, Any] | tuple[Any, Any, XortQuantStats]:
    """Quantize 2D ``(N, K)`` or 3D ``(E, N, K)`` weights into ``xort_g128`` ``(packed, meta)``.

    Supports:
      - ``L in {12, 14, 16}`` in the identical ``36 B / 128w = 2.2500 bpw`` wire ABI,
      - ``n_alpha=1`` (``(0.80,)``) or ``n_alpha=2`` (``(0.72, 0.90)``) refinement (or custom
        ``alpha_grid``),
      - optional diagonal curvature weighting ``h_diag`` (``(K,)``, ``(E, K)``, or matching ``w``),
      - non-aligned ``K % 128 != 0`` via zero-weighted tail padding,
      - per-block ``H_ii`` normalization (``normalize_omega=True``) preventing ``L=14`` / ``L=16``
        FP16 Viterbi saturation on outlier blocks, and
      - clean CPU fallback when ``FAST_SILICON_CPU_ONLY=1`` or running on CPU device.
    """
    t0 = time.perf_counter()
    mx = _import_mlx()
    depth = _validate_depth(L)
    if isinstance(dead_floor_frac, bool):
        raise ValueError(f"dead_floor_frac must be finite and >= 0, got {dead_floor_frac!r}")
    dff = float(dead_floor_frac)
    if (not math.isfinite(dff)) or dff < 0.0:
        raise ValueError(f"dead_floor_frac must be finite and >= 0, got {dead_floor_frac!r}")

    if alpha_grid is not None:
        if len(alpha_grid) == 0:
            raise ValueError("alpha_grid must be non-empty")
        eff_alphas = tuple(float(a) for a in alpha_grid)
        if any((not math.isfinite(a)) or a <= 0.0 for a in eff_alphas):
            raise ValueError(f"alpha_grid values must be finite and > 0, got {eff_alphas}")
    else:
        na = _validate_positive_int(n_alpha, "n_alpha")
        if na == 1:
            eff_alphas = DEFAULT_XORT_ALPHA_GRID_1A
        elif na == 2:
            eff_alphas = DEFAULT_XORT_ALPHA_GRID_2A
        else:
            eff_alphas = tuple(float(a) for a in np.linspace(0.68, 0.96, na))

    w_np = (
        np.asarray(w.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
        if isinstance(w, mx.array)
        else np.asarray(w, dtype=np.float32)
    )
    if w_np.ndim not in (2, 3):
        raise ValueError(f"Expected 2D (N, K) or 3D (E, N, K) weight tensor, got shape {w_np.shape}")
    if not np.all(np.isfinite(w_np)):
        raise ValueError("Weight tensor must contain only finite values")

    orig_prefix = tuple(int(d) for d in w_np.shape[:-1])
    k_dim = _validate_positive_int(int(w_np.shape[-1]), "K")
    n_g128 = (k_dim + XORT_GROUP_SIZE - 1) // XORT_GROUP_SIZE
    k_pad = n_g128 * XORT_GROUP_SIZE
    n_rows = int(math.prod(orig_prefix))

    if n_rows == 0:
        p_empty = mx.zeros((*orig_prefix, n_g128 * XORT_G128_PACKED_WORDS), dtype=mx.uint32)
        m_empty = mx.zeros((*orig_prefix, n_g128), dtype=mx.uint32)
        if not return_stats:
            return p_empty, m_empty
        return p_empty, m_empty, XortQuantStats(0.0, 0.0, XORT_G128_BPW, depth, len(eff_alphas), 0.0, 0)

    w_2d = w_np.reshape(n_rows, k_dim)
    if k_pad == k_dim:
        w_pad = w_2d
    else:
        w_pad = np.zeros((n_rows, k_pad), dtype=np.float32)
        w_pad[:, :k_dim] = w_2d

    om_vit_blk, om_prob_blk = _prepare_h_diag_blocks_np(
        h_diag,
        orig_prefix=orig_prefix,
        k_dim=k_dim,
        n_g128=n_g128,
        dead_floor_frac=dff,
    )

    n_blocks = n_rows * n_g128
    wg_f64 = w_pad.reshape(n_blocks, XORT_GROUP_SIZE).astype(np.float64)
    om_prob_2d = om_prob_blk.reshape(n_blocks, XORT_GROUP_SIZE)
    om_vit_2d = om_vit_blk.reshape(n_blocks, XORT_GROUP_SIZE)

    # Weighted RMS with Euclidean safeguard against zero-on-outlier-channel blowup
    rms_w = np.sqrt(np.sum((wg_f64 * wg_f64) * om_prob_2d, axis=-1, keepdims=True))
    rms_e = np.sqrt(np.mean(wg_f64 * wg_f64, axis=-1, keepdims=True))
    sc_rms = np.maximum(np.maximum(rms_w, 1e-4 * rms_e), 1e-12)

    use_gpu = _metal_active(mx)
    if use_gpu:
        # Promoted fs-qgwm A1 pure-GPU alpha-sweep select & bit-pack in bounded stripes
        # (<= 16384 blocks/stripe -> bounded transient RAM, zero host round-trips per alpha).
        n_a = len(eff_alphas)
        bnd_mask = (1 << (depth - 2)) - 1
        pal_rms_bits = _f32_to_u32_bits(PAL16_FP4_RMS)
        k_selpack = _get_select_pack_kernel(mx)
        alphas_mx = mx.array(list(eff_alphas), dtype=mx.float32).reshape(n_a, 1, 1)  # guard: allow-fp32
        w_blk_f32 = np.ascontiguousarray(w_pad.reshape(n_blocks, XORT_GROUP_SIZE), dtype=np.float32)
        om_prob_f32 = np.ascontiguousarray(om_prob_2d, dtype=np.float32)
        sc_rms_f32 = np.ascontiguousarray(sc_rms, dtype=np.float32)
        uniform_om_vit = (h_diag is None) and (k_pad == k_dim)
        om_vit_1d = mx.ones((XORT_GROUP_SIZE,), dtype=mx.float32) if uniform_om_vit else None  # guard: allow-fp32
        om_vit_f32 = None if uniform_om_vit else np.ascontiguousarray(om_vit_2d, dtype=np.float32)

        stripe_blocks = max(1, 16384 // max(1, n_a))
        packed_parts: list[Any] = []
        meta_parts: list[Any] = []
        multi_stripe = n_blocks > stripe_blocks

        for b0 in range(0, n_blocks, stripe_blocks):
            b1 = min(b0 + stripe_blocks, n_blocks)
            sb = b1 - b0
            w_s = mx.array(w_blk_f32[b0:b1], dtype=mx.float32)  # guard: allow-fp32
            om_prob_s = mx.array(om_prob_f32[b0:b1], dtype=mx.float32)  # guard: allow-fp32
            sc_rms_s = mx.array(sc_rms_f32[b0:b1], dtype=mx.float32)  # guard: allow-fp32
            wn_base = w_s / sc_rms_s
            if n_a == 1:
                wn_all = mx.contiguous(wn_base * float(eff_alphas[0]))
            else:
                wn_all = mx.contiguous(
                    (wn_base[None, :, :] * alphas_mx).reshape(n_a * sb, XORT_GROUP_SIZE)
                )
            if uniform_om_vit:
                om_vit_all = om_vit_1d
            else:
                assert om_vit_f32 is not None
                om_s = mx.array(om_vit_f32[b0:b1], dtype=mx.float32)  # guard: allow-fp32
                om_vit_all = om_s if n_a == 1 else mx.tile(om_s, (n_a, 1))

            r_all, c_all, b_all = viterbi_encode_xor_trellis_gpu(
                wn_all,
                om_vit_all,
                L=depth,
                pal16=PAL16_FP4_NORM,
                normalize_omega=normalize_omega,
                chunk_blocks=chunk_blocks,
            )
            params_sp = _get_u32_params(mx, sb, n_a, pal_rms_bits, bnd_mask)
            n_tg = (sb + 3) // 4
            p_s, m_s = k_selpack(
                inputs=[w_s, om_prob_s, r_all, c_all, b_all, params_sp],
                grid=(n_tg * 128, 1, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(sb, XORT_G128_PACKED_WORDS), (sb,)],
                output_dtypes=[mx.uint32, mx.uint32],
            )
            if multi_stripe:
                mx.eval(p_s, m_s)  # guard: allow-eval
            packed_parts.append(p_s)
            meta_parts.append(m_s)

        p_flat = packed_parts[0] if len(packed_parts) == 1 else mx.concatenate(packed_parts, axis=0)
        m_flat = meta_parts[0] if len(meta_parts) == 1 else mx.concatenate(meta_parts, axis=0)
        packed_mx = p_flat.reshape(*orig_prefix, n_g128 * XORT_G128_PACKED_WORDS)
        meta_mx = m_flat.reshape(*orig_prefix, n_g128)

        if not return_stats:
            return packed_mx, meta_mx

        w_hat_mx = dequantize_xor_trellis_metal(
            packed_mx, meta_mx, K=k_dim, L=depth, dtype=mx.float32  # guard: allow-fp32
        )
        mx.eval(packed_mx, meta_mx, w_hat_mx)  # guard: allow-eval
        w_hat_trim = np.asarray(w_hat_mx, dtype=np.float64).reshape(n_rows, k_dim)
    else:
        best_err: np.ndarray | None = None
        best_codes = np.zeros((n_blocks, XORT_GROUP_SIZE), dtype=np.uint8)
        best_bnd = np.zeros((n_blocks,), dtype=np.uint32)
        best_sc_f16 = np.zeros((n_blocks,), dtype=np.float16)
        best_recon_raw = np.zeros((n_blocks, XORT_GROUP_SIZE), dtype=np.float64)

        for alpha in eff_alphas:
            wn_f32 = ((wg_f64 / sc_rms) * float(alpha)).astype(np.float32)
            rec_f32, cod_np, bnd_np = viterbi_encode_xor_trellis_np(
                wn_f32,
                om_vit_2d,
                L=depth,
                pal16=PAL16_FP4_NORM,
                normalize_omega=normalize_omega,
            )
            rec_norm = rec_f32.astype(np.float64)

            # Convert unit-RMS palette reconstruction back to exact wire PAL16_FP4 units.
            z_raw = rec_norm * PAL16_FP4_RMS
            num = np.sum((wg_f64 * z_raw) * om_prob_2d, axis=-1)
            den = np.sum((z_raw * z_raw) * om_prob_2d, axis=-1)
            sc_opt = np.where(den > 1e-24, num / np.maximum(den, 1e-24), 0.0)
            # Fallback to unweighted scale if weighted denominator vanished on nonzero block
            zero_den = (den <= 1e-24) & (np.sum(z_raw * z_raw, axis=-1) > 1e-24)
            if np.any(zero_den):
                den_u = np.sum(z_raw[zero_den] * z_raw[zero_den], axis=-1)
                num_u = np.sum(wg_f64[zero_den] * z_raw[zero_den], axis=-1)
                sc_opt[zero_den] = num_u / np.maximum(den_u, 1e-24)
            sc_f16 = np.clip(sc_opt, -65504.0, 65504.0).astype(np.float16)
            w_hat = z_raw * sc_f16.astype(np.float64)[:, None]

            if len(eff_alphas) == 1:
                best_codes = cod_np
                best_bnd = bnd_np
                best_sc_f16 = sc_f16
                best_recon_raw = w_hat
            else:
                diff = wg_f64 - w_hat
                err = np.sum((diff * diff) * om_prob_2d, axis=-1)
                if best_err is None:
                    best_err = err
                    best_codes = cod_np.copy()
                    best_bnd = bnd_np.copy()
                    best_sc_f16 = sc_f16.copy()
                    best_recon_raw = w_hat
                else:
                    better = err < best_err
                    if np.any(better):
                        best_err = np.where(better, err, best_err)
                        best_codes[better] = cod_np[better]
                        best_bnd[better] = bnd_np[better]
                        best_sc_f16[better] = sc_f16[better]
                        best_recon_raw[better] = w_hat[better]

        packed_np, meta_np = pack_xort_g128_np(
            best_codes.reshape(*orig_prefix, n_g128, XORT_GROUP_SIZE),
            best_bnd.reshape(*orig_prefix, n_g128),
            best_sc_f16.reshape(*orig_prefix, n_g128),
            L=depth,
        )
        packed_mx = mx.array(packed_np, dtype=mx.uint32)
        meta_mx = mx.array(meta_np, dtype=mx.uint32)

        if not return_stats:
            return packed_mx, meta_mx

        w_hat_trim = best_recon_raw.reshape(n_rows, k_pad)[:, :k_dim]
    w_ref_f64 = w_2d.astype(np.float64)
    dw = w_ref_f64 - w_hat_trim
    sig = float(np.sum(w_ref_f64 * w_ref_f64))
    err_s = float(np.sum(dw * dw))
    sqnr_db = 10.0 * math.log10(sig / max(err_s, 1e-30)) if sig > 0.0 else 0.0

    om_trim = om_vit_blk.reshape(n_rows, k_pad)[:, :k_dim]
    sig_w = float(np.sum((w_ref_f64 * w_ref_f64) * om_trim))
    err_w = float(np.sum((dw * dw) * om_trim))
    w_sqnr_db = 10.0 * math.log10(sig_w / max(err_w, 1e-30)) if sig_w > 0.0 else sqnr_db

    stats = XortQuantStats(
        sqnr_db=round(sqnr_db, 4),
        weighted_sqnr_db=round(w_sqnr_db, 4),
        effective_bpw=XORT_G128_BPW,
        L=depth,
        n_alpha=len(eff_alphas),
        elapsed_s=round(time.perf_counter() - t0, 4),
        total_weights=int(n_rows * k_dim),
    )
    return packed_mx, meta_mx, stats


__all__ = [
    "DEFAULT_XORT_ALPHA_GRID_1A",
    "DEFAULT_XORT_ALPHA_GRID_2A",
    "DEFAULT_XORT_DEAD_FLOOR_FRAC",
    "DEFAULT_XORT_L",
    "DEFAULT_XORT_L16_MAX_WORKERS",
    "DEFAULT_XORT_MAX_DEQUANT_BYTES",
    "DEFAULT_XORT_PREFILL_DEQUANT_MIN_M",
    "FP4_PALETTES",
    "MASKS_BY_L",
    "PAL16_FP4",
    "PAL16_FP4_NORM",
    "PAL16_FP4_RMS",
    "XORT_G128_BPW",
    "XORT_G128_BYTES_PER_GROUP",
    "XORT_G128_FORMAT_ID",
    "XORT_G128_FORMAT_VERSION",
    "XORT_G128_META_WORDS",
    "XORT_G128_PACKED_WORDS",
    "XORT_GROUP_SIZE",
    "XORT_VALID_DEPTHS",
    "XORT_VALID_LUT_MODES",
    "XortQuantStats",
    "build_decoded_states_np",
    "dequantize_xor_trellis_active_experts_metal",
    "dequantize_xor_trellis_metal",
    "dequantize_xor_trellis_np",
    "gather_qmm_xor_trellis",
    "pack_xort_g128_np",
    "qmm_xor_trellis",
    "quantize_xor_trellis_weights",
    "unpack_xort_g128_np",
    "validate_xort_g128_tensors",
    "viterbi_encode_xor_trellis_gpu",
    "viterbi_encode_xor_trellis_np",
    "xort_g128_metadata",
]
