"""Word-Parallel Bit-Sliced 3.250 bpw XOR-Trellis (`xort3_g128`, `FWHT=0`, `C2_ub2_L12`) & `Block-LDLQ(128)`.

Production Apple Silicon Metal decoder, `L_c01=12` 1,024-state Ungerboeck uncoded-`b2` Viterbi
encoder, and `Block-LDLQ(128)` Cholesky error-feedback quantizer for rotation-free (`FWHT=0`)
`3.2500 bpw` `xort3_g128` weights (`52 B / 128w`, 16B-aligned `3 x uint4` payload + `uint32`
metadata word):

  1. Versioned ``xort3_g128_v1`` wire ABI (`XORT3_G128_FORMAT_VERSION`, `xort3_g128_metadata`):
     * `8 x uint32` (`32 B`) interleaved 2-bit plane `c01` (16 weights/word) + `4 x uint32`
       (`16 B`) uncoded 3rd bitplane `b2` (32 weights/word) = `48 B` (`3 x uint4`, 16B-aligned).
     * `1 x uint32` (`4 B`) metadata word:
       ``bnd_c01[9:0] | (fp16_scale << 16)`` (6 free bits `[15:10]`).
     * `L_c01=12` 1,024-state Mealy trellis (`4,096` `c01` transitions × uncoded parallel-transition
       MSB `b2 in {0, 1}`, exact `256/256` uniform occupancy across all 16 `(p, bp01)` cosets and
       all 32 palette levels) with unconstrained per-block 10-bit `bnd_c01` boundary state and
       fixed `FP5-wide11` (`±11`, dual-zero rank-mod-4 Ungerboeck set-partitioned 32-level)
       zero-byte palette (`PAL32_SP`).
  2. Pure-NumPy bit-exact oracle & CPU fallback (`pack_xort3_g128_np`, `unpack_xort3_g128_np`,
     `dequantize_xort3_g128_np`, `viterbi_encode_xort3_np`) with zero eager ``mlx`` import at
     module load.
  3. Zero-spill (`0 B` AGX Mach-O stack spill, `const_device_violation=False` on Apple9 & Apple10)
     Apple Silicon Metal inference kernels (`qmm_xort3`, `dequantize_xort3_metal`):
     * `M in {1, 2}`: interleaved `rn=2` `tg_h2_1024` (`4 KiB` TG-SRAM `half2[1024]` pair-LUT) +
       `half2` FMA shift-register QMV (`xort3_qmv_L12_tg_{bf16,fp16}`).
     * `M in 3..15`: register-amortized `R_tile=4` dense verify QMM with `x_tg[4][128]` staging
       (`xort3_rtile4_L12_tg_{bf16,fp16}`).
     * `M >= 16` (or FP32 / unaligned `K`): decoupled Metal dequantize (`xort3_dequant_L12_*`)
       followed by native `mx.matmul(x, W.T)`.
     * **Activation dynamic-range envelope:** the fused BF16/FP16 QMV and `R_tile=4` kernels cast
       `x` elements into `half` and accumulate each 64-weight half-group dot product in `half2`
       before widening each lane to FP32 (`(float(dh0.x) + float(dh0.y)) + ...`). Inputs `x` and
       their unscaled 64-element half-group dot products must stay within finite FP16 range
       (`<= 65504`); callers with extreme activation magnitudes should pass FP32 or
       `prefill_dequant_min_m=1` to route through the decoupled FP32 dequant path.
  4. `L_c01=12` 1,024-state full-FP32 (`8 KiB` TG-SRAM) Metal GPU Viterbi with per-step min-shift
     (`viterbi_encode_xort3_gpu`) and `quantize_xort3_weights` supporting both diagonal `h_diag`
     weighting and full-rank `Block-LDLQ(128)` Cholesky error feedback (using
     `diag(L_jj L_jj^T) = diag(D_b)` branch weights, ridge damping `damp_frac * mean(diag(H))`,
     and clean CPU fallback when `FAST_SILICON_CPU_ONLY=1`).

Prior-Art Attribution (Engineering Synthesis):
  This module is a production Apple Silicon engineering synthesis combining known techniques
  rather than a standalone algorithmic novelty claim:
    - `Block-LDLQ` Cholesky error feedback for trellis quantization: Arm XOR-Trellis
      (arXiv:2610.00432).
    - `k=3` rotation-free (`FWHT=0`) trellis weight quantization: CurveTQ (arXiv:2610.09212).
    - `2b+1b` bit-planar split + `half2` shared-memory pair-LUT decoding: FLUTE
      (arXiv:2407.10960).
    - Ungerboeck parallel-transition uncoded MSB (`b2`) + set-partitioned coset trellis:
      Ungerboeck (1982).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
import struct
import time
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# 1. Versioned `xort3_g128` ABI Constants & `FP5-wide11` Palette (Zero MLX!)
# ---------------------------------------------------------------------------

XORT3_G128_FORMAT_VERSION: int = 1
XORT3_G128_FORMAT_ID: str = "xort3_g128_v1"
XORT3_CODEC_TAG: str = "xort3_g128"
XORT3_GROUP_SIZE: int = 128
XORT3_L: int = 12
XORT3_NUM_STATES: int = 1024  # 2^(L_c01 - 2) = 1,024 states (10-bit bnd_c01)
XORT3_NUM_TRANSITIONS: int = 4096  # 2^L_c01 = 4,096 c01 transitions (1,024 states x 4 branches)
XORT3_BND_MASK: int = 0x3FF  # 10-bit unconstrained boundary state mask
XORT3_G128_C01_WORDS: int = 8  # 8 x uint32 = 32 B (16 x 2-bit codes / word)
XORT3_G128_B2_WORDS: int = 4  # 4 x uint32 = 16 B (32 x 1-bit uncoded MSB codes / word)
XORT3_G128_PACKED_WORDS: int = 12  # 12 x uint32 = 48 B = 3 x uint4 (16B-aligned)
XORT3_G128_META_WORDS: int = 1  # 1 x uint32 = 4 B: bnd_c01[9:0] | free[15:10] | f16_scale<<16
XORT3_G128_BYTES_PER_GROUP: int = 52  # 48 + 4 = 52 B / 128w = 3.2500 bpw exact
XORT3_G128_BPW: float = 3.25

DEFAULT_XORT3_PREFILL_DEQUANT_MIN_M: int = 16
DEFAULT_XORT3_ALPHA_GRID_1A: tuple[float, ...] = (0.80,)
DEFAULT_XORT3_ALPHA_GRID_2A: tuple[float, ...] = (0.72, 0.90)
DEFAULT_XORT3_LDLQ_DAMP_FRAC: float = 0.05
VALID_LDLQ_DIRECTIONS: tuple[str, ...] = ("bwd", "fwd", "auto")
DEFAULT_XORT3_LDLQ_DIRECTION: str = "auto"
_VALID_XORT3_META_LDLQ_DIRECTIONS: tuple[str, ...] = (*VALID_LDLQ_DIRECTIONS, "mixed", "none")
DEFAULT_XORT3_DEAD_FLOOR_FRAC: float = 0.10  # fs-ficg: diagonal h_diag Viterbi dead-channel floor
DEFAULT_XORT3_LDLQ_DEAD_FLOOR_FRAC: float = 1.0  # fs-ficg: Block-LDLQ Schur-complement dead weight (=1x block alive mean)
XORT3_DEAD_CHANNEL_EPS: float = 1e-12

# Verified `FP5-wide11` 32-level symmetric palette (exact dual-zero + ±11 log tail reach;
# every entry is an exact dyadic FP16 value).
_POS_FP5_WIDE11: np.ndarray = np.array(
    [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.75, 4.75, 6.0, 8.0, 11.0],
    dtype=np.float32,
)
PAL32_SORTED_FP5_WIDE11: np.ndarray = np.concatenate(
    [-_POS_FP5_WIDE11[::-1], _POS_FP5_WIDE11]
).astype(np.float32)
PAL32_SORTED_FP5_WIDE11.setflags(write=False)


def build_pal32_sp(sorted32: np.ndarray = PAL32_SORTED_FP5_WIDE11) -> np.ndarray:
    """Build Ungerboeck rank-mod-4 set-partitioned 32-entry palette indexed by `(p<<3)|(b2<<2)|bp01`."""
    arr = np.asarray(sorted32, dtype=np.float32)
    if arr.shape != (32,):
        raise ValueError(f"sorted32 must have shape (32,), got {arr.shape}")
    out = np.zeros(32, dtype=np.float32)
    for p in range(4):
        for bp in range(8):
            out[(p << 3) | bp] = arr[bp * 4 + p]
    out.setflags(write=False)
    return out


PAL32_SP: np.ndarray = build_pal32_sp(PAL32_SORTED_FP5_WIDE11)
PAL32_RMS: float = float(math.sqrt(float(np.mean(PAL32_SP.astype(np.float64) ** 2))))


def xort3_scalar_idx32(s12: int, b2: int = 0) -> int:
    """Exact scalar map from 12-bit ``c01`` transition ``t`` and uncoded ``b2 in {0, 1}`` to 5-bit idx.

    Zero-mask 3-tap ``L_c01 = 12`` (1,024-state) Ungerboeck polynomial:
      ``P    = (t >> 2) ^ (t >> 7) ^ (t >> 10)``
      ``Bp01 = t ^ (t >> 4) ^ (t >> 9)``
      ``idx5 = (P << 3) | ((b2 & 1) << 2) | Bp01``
    """
    t = int(s12) & 0xFFF
    pk = ((t >> 2) ^ (t >> 7) ^ (t >> 10)) & 3
    bk = (t ^ (t >> 4) ^ (t >> 9)) & 3
    b2k = int(b2) & 1
    return (pk << 3) | (b2k << 2) | bk


def _build_xort3_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    t = np.arange(XORT3_NUM_TRANSITIONS, dtype=np.uint32)
    pk = ((t >> np.uint32(2)) ^ (t >> np.uint32(7)) ^ (t >> np.uint32(10))) & np.uint32(3)
    bk = (t ^ (t >> np.uint32(4)) ^ (t >> np.uint32(9))) & np.uint32(3)
    idx16 = (pk << np.uint32(2)) | bk
    idx_b0 = (pk << np.uint32(3)) | bk
    idx_b1 = idx_b0 | np.uint32(4)
    all_idx32 = np.ascontiguousarray(np.stack([idx_b0, idx_b1], axis=0), dtype=np.uint32)
    ds_b0 = np.ascontiguousarray(PAL32_SP[idx_b0], dtype=np.float32)
    ds_b1 = np.ascontiguousarray(PAL32_SP[idx_b1], dtype=np.float32)
    return idx16, all_idx32, ds_b0, ds_b1


XORT3_ALL_IDX16, XORT3_ALL_IDX32, XORT3_DS_B0, XORT3_DS_B1 = _build_xort3_tables()
XORT3_ALL_IDX16.setflags(write=False)
XORT3_ALL_IDX32.setflags(write=False)
XORT3_DS_B0.setflags(write=False)
XORT3_DS_B1.setflags(write=False)

XORT3_DS4096: np.ndarray = np.ascontiguousarray(
    np.stack([XORT3_DS_B0, XORT3_DS_B1], axis=0), dtype=np.float32
)
XORT3_DS4096.setflags(write=False)


def build_pal1024_h2_np(pal32_sp: np.ndarray = PAL32_SP) -> np.ndarray:
    """Build exact 4 KiB (`1024 x half2`) pair-LUT indexed by ``idx8 | (b2_pair << 8)``."""
    pal_arr = np.asarray(pal32_sp, dtype=np.float32)
    if pal_arr.shape != (32,):
        raise ValueError(f"pal32_sp must have shape (32,), got {pal_arr.shape}")
    arr = np.empty((1024, 2), dtype=np.float16)
    for b2p in range(4):
        b2_0 = b2p & 1
        b2_1 = (b2p >> 1) & 1
        for idx8 in range(256):
            pn = idx8 & 0xF
            bn = (idx8 >> 4) & 0xF
            p0 = pn & 3
            p1 = (pn >> 2) & 3
            bp0 = bn & 3
            bp1 = (bn >> 2) & 3
            i0 = (p0 << 3) | (b2_0 << 2) | bp0
            i1 = (p1 << 3) | (b2_1 << 2) | bp1
            arr[(b2p << 8) | idx8, 0] = np.float16(pal_arr[i0])
            arr[(b2p << 8) | idx8, 1] = np.float16(pal_arr[i1])
    return arr


@dataclass(frozen=True)
class Xort3QuantStats:
    """Summary telemetry returned by `quantize_xort3_weights(..., return_stats=True)`.

    Notes:
      - ``sqnr_db`` is unweighted FP64 signal-to-quantization-noise ratio over the weight tensor.
      - ``weighted_sqnr_db`` is curvature-weighted SQNR weighted by ``diag(H_d)`` (damped Hessian
        diagonal) when ``H`` is provided for ``Block-LDLQ(128)``, or by ``h_diag`` when diagonal
        weights are provided.
    """

    sqnr_db: float
    weighted_sqnr_db: float
    effective_bpw: float
    L: int
    n_alpha: int
    used_ldlq: bool
    damp_frac: float
    elapsed_s: float
    total_weights: int
    ldlq_direction: str = "none"
    ldlq_fwd_frac: float = 0.0


# ---------------------------------------------------------------------------
# 2. Fail-Closed Validation & ABI Metadata Helpers (Zero MLX Import!)
# ---------------------------------------------------------------------------


def _validate_ldlq_direction(direction: Any) -> str:
    if not isinstance(direction, str) or direction not in VALID_LDLQ_DIRECTIONS:
        raise ValueError(
            f"ldlq_direction must be one of {VALID_LDLQ_DIRECTIONS}, got {direction!r}"
        )
    return direction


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


def xort3_g128_metadata(
    *,
    K: int,
    N: int,
    E: int = 1,
    n_alpha: int = 2,
    h_diag_weighted: bool = True,
    ldlq: bool = False,
    damp_frac: float = DEFAULT_XORT3_LDLQ_DAMP_FRAC,
    ldlq_direction: str | None = None,
) -> dict[str, Any]:
    """Return versioned ``xort3_g128_v1`` ABI metadata for serialization and loader guards."""
    k_dim = _validate_positive_int(K, "K")
    n_dim = _validate_positive_int(N, "N")
    e_dim = _validate_positive_int(E, "E")
    na = _validate_positive_int(n_alpha, "n_alpha")
    df = float(damp_frac)
    if not math.isfinite(df) or df < 0.0:
        raise ValueError(f"damp_frac must be finite and >= 0, got {damp_frac}")
    if ldlq_direction is not None and (
        not isinstance(ldlq_direction, str)
        or ldlq_direction not in _VALID_XORT3_META_LDLQ_DIRECTIONS
    ):
        raise ValueError(
            f"ldlq_direction must be one of {_VALID_XORT3_META_LDLQ_DIRECTIONS} or None, "
            f"got {ldlq_direction!r}"
        )
    n_g128 = (k_dim + XORT3_GROUP_SIZE - 1) // XORT3_GROUP_SIZE
    meta: dict[str, Any] = {
        "format_id": XORT3_G128_FORMAT_ID,
        "format_version": XORT3_G128_FORMAT_VERSION,
        "codec": XORT3_CODEC_TAG,
        "group_size": XORT3_GROUP_SIZE,
        "L": XORT3_L,
        "num_states": XORT3_NUM_STATES,
        "uncoded_b2": True,
        "bnd_bits": 10,
        "palette": "fp5_wide11_sp",
        "bpw": XORT3_G128_BPW,
        "bytes_per_group": XORT3_G128_BYTES_PER_GROUP,
        "E": e_dim,
        "N": n_dim,
        "K": k_dim,
        "n_g128": n_g128,
        "k_padded": n_g128 * XORT3_GROUP_SIZE,
        "k_aligned": (k_dim % XORT3_GROUP_SIZE == 0),
        "packed_shape": [e_dim, n_dim, n_g128 * XORT3_G128_PACKED_WORDS],
        "packed_dtype": "uint32",
        "meta_shape": [e_dim, n_dim, n_g128],
        "meta_dtype": "uint32",
        "n_alpha": na,
        "h_diag_weighted": bool(h_diag_weighted),
        "ldlq": bool(ldlq),
        "damp_frac": df,
        "hadamard_transform": "none",
    }
    if ldlq_direction is not None:
        meta["ldlq_direction"] = ldlq_direction
    return meta


def validate_xort3_g128_tensors(
    packed: Any,
    meta: Any,
    *,
    K: int,
) -> tuple[int, int, int, bool]:
    """Fail-closed validation of ``xort3_g128`` ``(packed, meta)`` shapes, dtypes & ``K``.

    Works on both ``np.ndarray`` and ``mx.array`` without importing ``mlx``.
    Returns ``(E, N, n_g128, is_2d)``.
    """
    k_dim = _validate_positive_int(K, "K")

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
            f"packed must be 2D (N, n_g128*12) or 3D (E, N, n_g128*12), got shape {tuple(p_shape)}"
        )
    if len(m_shape) != p_ndim:
        raise ValueError(f"meta ndim ({len(m_shape)}) must match packed ndim ({p_ndim})")

    n_g128 = (k_dim + XORT3_GROUP_SIZE - 1) >> 7
    exp_packed_last = n_g128 * XORT3_G128_PACKED_WORDS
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
# 3. Pure-NumPy Bit-Exact Pack/Unpack, Oracle Dequantizer & Viterbi (Zero MLX!)
# ---------------------------------------------------------------------------


def pack_xort3_g128_np(
    codes: np.ndarray,
    boundary: np.ndarray,
    scales_f16: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Pack ``(..., n_g128, 128)`` 3-bit codes, 10-bit boundaries & FP16 scales into ``xort3_g128``.

    Supports both 2D weight prefix ``(N, n_g128, 128)`` and 3D ``(E, N, n_g128, 128)``.
    Returns contiguous ``(packed_u32, meta_u32)``.
    """
    codes_arr = np.asarray(codes)
    bnd_arr = np.asarray(boundary)
    sc_arr = np.asarray(scales_f16)
    if codes_arr.ndim not in (3, 4) or int(codes_arr.shape[-1]) != XORT3_GROUP_SIZE:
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

    n_rows = int(math.prod(prefix))
    if n_rows == 0 or n_g128 == 0:
        return (
            np.zeros((*prefix, n_g128 * XORT3_G128_PACKED_WORDS), dtype=np.uint32),
            np.zeros(exp_meta_shape, dtype=np.uint32),
        )

    c_flat = (codes_arr.reshape(n_rows, n_g128, XORT3_GROUP_SIZE).astype(np.uint32)) & np.uint32(7)

    # c01: 8 x uint32 (16 weights per word, 2 bits/weight)
    c01 = (c_flat & np.uint32(3)).reshape(n_rows, n_g128, XORT3_G128_C01_WORDS, 16)
    sh2 = (np.arange(16, dtype=np.uint32) * np.uint32(2))[None, None, None, :]
    w_c01 = np.bitwise_or.reduce(c01 << sh2, axis=-1)

    # b2: 4 x uint32 (32 weights per word, 1 bit/weight)
    b2 = ((c_flat >> np.uint32(2)) & np.uint32(1)).reshape(n_rows, n_g128, XORT3_G128_B2_WORDS, 32)
    sh1 = np.arange(32, dtype=np.uint32)[None, None, None, :]
    w_b2 = np.bitwise_or.reduce(b2 << sh1, axis=-1)

    packed = np.concatenate([w_c01, w_b2], axis=-1).reshape(*prefix, n_g128 * XORT3_G128_PACKED_WORDS)

    b10 = bnd_arr.astype(np.uint32) & np.uint32(XORT3_BND_MASK)
    sc_u16 = np.ascontiguousarray(sc_arr, dtype=np.float16).view(np.uint16).astype(np.uint32)
    meta = b10 | (sc_u16 << np.uint32(16))
    return (
        np.ascontiguousarray(packed, dtype=np.uint32),
        np.ascontiguousarray(meta, dtype=np.uint32),
    )


def unpack_xort3_g128_np(
    packed: np.ndarray,
    meta: np.ndarray,
    *,
    K: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unpack ``xort3_g128`` ``(packed, meta)`` into ``(codes_u8, boundary_u32, scales_f16)``."""
    e_dim, n_dim, n_g128, is_2d = validate_xort3_g128_tensors(packed, meta, K=K)
    prefix = (n_dim,) if is_2d else (e_dim, n_dim)
    if e_dim == 0 or n_dim == 0:
        return (
            np.zeros((*prefix, n_g128, XORT3_GROUP_SIZE), dtype=np.uint8),
            np.zeros((*prefix, n_g128), dtype=np.uint32),
            np.zeros((*prefix, n_g128), dtype=np.float16),
        )

    p_np = np.asarray(packed, dtype=np.uint32).reshape(*prefix, n_g128, XORT3_G128_PACKED_WORDS)
    m_np = np.asarray(meta, dtype=np.uint32)

    w_c01 = p_np[..., :XORT3_G128_C01_WORDS]
    sh2 = (np.arange(16, dtype=np.uint32) * np.uint32(2)).reshape(
        (1,) * (len(prefix) + 2) + (16,)
    )
    c01 = ((w_c01[..., None] >> sh2) & np.uint32(3)).reshape(*prefix, n_g128, XORT3_GROUP_SIZE)

    w_b2 = p_np[..., XORT3_G128_C01_WORDS:]
    sh1 = np.arange(32, dtype=np.uint32).reshape((1,) * (len(prefix) + 2) + (32,))
    b2 = ((w_b2[..., None] >> sh1) & np.uint32(1)).reshape(*prefix, n_g128, XORT3_GROUP_SIZE)
    codes = (c01 | (b2 << np.uint32(2))).astype(np.uint8)

    bnd = (m_np & np.uint32(XORT3_BND_MASK)).astype(np.uint32)
    scales_f16 = (m_np >> np.uint32(16)).astype(np.uint16).view(np.float16)
    return (
        np.ascontiguousarray(codes, dtype=np.uint8),
        np.ascontiguousarray(bnd, dtype=np.uint32),
        np.ascontiguousarray(scales_f16, dtype=np.float16),
    )


def dequantize_xort3_g128_np(
    packed: np.ndarray,
    meta: np.ndarray,
    *,
    K: int,
    pal32_sp: np.ndarray = PAL32_SP,
) -> np.ndarray:
    """Pure-NumPy bit-exact FP32 oracle dequantizer matching the Metal word-parallel decoder.

    Supports both 2D ``(N, n_g128*12)`` -> ``(N, K)`` and 3D ``(E, N, n_g128*12)`` -> ``(E, N, K)``,
    including non-aligned ``K % 128 != 0`` and empty leading dims.
    """
    e_dim, n_dim, n_g128, is_2d = validate_xort3_g128_tensors(packed, meta, K=K)
    k_dim = int(K)
    out_shape = (n_dim, k_dim) if is_2d else (e_dim, n_dim, k_dim)
    if e_dim == 0 or n_dim == 0:
        return np.zeros(out_shape, dtype=np.float32)

    pal_arr = np.asarray(pal32_sp, dtype=np.float32)
    if pal_arr.shape != (32,):
        raise ValueError(f"pal32_sp must have shape (32,), got {pal_arr.shape}")
    pal_f16_f32 = pal_arr.astype(np.float16).astype(np.float32)

    n_rows = e_dim * n_dim
    p_blk = np.asarray(packed, dtype=np.uint32).reshape(n_rows, n_g128, XORT3_G128_PACKED_WORDS)
    m_blk = np.asarray(meta, dtype=np.uint32).reshape(n_rows, n_g128)

    bnd_c01 = (m_blk & np.uint32(XORT3_BND_MASK)).astype(np.uint64)
    sc = (m_blk >> np.uint32(16)).astype(np.uint16).view(np.float16).astype(np.float32)

    # Word-parallel 2-bit c01 stream (8 x uint32 + 10-bit boundary -> 8 x 16 weights)
    c01_u64 = p_blk[:, :, :XORT3_G128_C01_WORDS].astype(np.uint64)
    c01_ext = np.concatenate([c01_u64, bnd_c01[:, :, None]], axis=-1)
    s_u64 = c01_ext[:, :, :-1] | (c01_ext[:, :, 1:] << np.uint64(32))
    mask32 = np.uint64(0xFFFFFFFF)
    p_u32 = (((s_u64 >> np.uint64(2)) ^ (s_u64 >> np.uint64(7)) ^ (s_u64 >> np.uint64(10))) & mask32).astype(
        np.uint32
    )
    bp01_u32 = ((c01_ext[:, :, :-1] ^ (s_u64 >> np.uint64(4)) ^ (s_u64 >> np.uint64(9))) & mask32).astype(
        np.uint32
    )

    # Uncoded 1-bit b2 stream (4 x uint32 -> 8 x uint16 directly, zero XOR / zero boundary)
    b2_w = p_blk[:, :, XORT3_G128_C01_WORDS:]
    b2p_u32 = np.empty((n_rows, n_g128, XORT3_G128_C01_WORDS), dtype=np.uint32)
    b2p_u32[:, :, 0:8:2] = b2_w & np.uint32(0xFFFF)
    b2p_u32[:, :, 1:8:2] = (b2_w >> np.uint32(16)) & np.uint32(0xFFFF)

    sh2 = (np.arange(16, dtype=np.uint32) * np.uint32(2))[None, None, None, :]
    sh1 = np.arange(16, dtype=np.uint32)[None, None, None, :]
    pk = (p_u32[..., None] >> sh2) & np.uint32(3)
    bk = (bp01_u32[..., None] >> sh2) & np.uint32(3)
    b2k = (b2p_u32[..., None] >> sh1) & np.uint32(1)
    idx = ((pk << np.uint32(3)) | (b2k << np.uint32(2)) | bk).reshape(
        n_rows, n_g128, XORT3_GROUP_SIZE
    )

    out = (pal_f16_f32[idx] * sc[..., None]).reshape(n_rows, n_g128 * XORT3_GROUP_SIZE)[:, :k_dim]
    return np.ascontiguousarray(out.reshape(out_shape), dtype=np.float32)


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
    om_mean = om_sum / float(XORT3_GROUP_SIZE)
    scale = max(om_mean, total_bound / 32768.0, 1e-30)
    return om / scale


def _resolve_ds_pair_np(
    decoded_states: Any | None,
) -> tuple[np.ndarray, np.ndarray]:
    if decoded_states is None:
        return XORT3_DS_B0, XORT3_DS_B1
    if isinstance(decoded_states, (tuple, list)) and len(decoded_states) == 2:
        d0 = np.ascontiguousarray(decoded_states[0], dtype=np.float32)
        d1 = np.ascontiguousarray(decoded_states[1], dtype=np.float32)
        if d0.shape != (XORT3_NUM_TRANSITIONS,) or d1.shape != (XORT3_NUM_TRANSITIONS,):
            raise ValueError(
                f"decoded_states pair must have shapes ({XORT3_NUM_TRANSITIONS},), got {d0.shape}, {d1.shape}"
            )
        return d0, d1
    arr = np.asarray(decoded_states, dtype=np.float32)
    if arr.shape != (2, XORT3_NUM_TRANSITIONS):
        raise ValueError(
            f"decoded_states must have shape (2, {XORT3_NUM_TRANSITIONS}) or a 2-tuple of ({XORT3_NUM_TRANSITIONS},), got {arr.shape}"
        )
    return np.ascontiguousarray(arr[0], dtype=np.float32), np.ascontiguousarray(arr[1], dtype=np.float32)


def viterbi_encode_xort3_np(
    w_blocks: np.ndarray,
    omega: np.ndarray | None = None,
    *,
    decoded_states: Any | None = None,
    normalize_omega: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact pure-NumPy FP64 `L_c01=12` 1,024-state uncoded-`b2` Viterbi for ``(n_blocks, 128)`` weights.

    Returns ``(recon_f32, codes_u8, bnd_u32)`` bit-exact with `pack_xort3_g128_np` /
    `dequantize_xort3_g128_np`.
    """
    wb = np.asarray(w_blocks, dtype=np.float32)
    if wb.ndim != 2 or int(wb.shape[1]) != XORT3_GROUP_SIZE:
        raise ValueError(f"w_blocks must have shape (n_blocks, 128), got {wb.shape}")
    if not np.all(np.isfinite(wb)):
        raise ValueError("w_blocks must contain only finite values")

    n_blocks = int(wb.shape[0])
    if n_blocks == 0:
        return (
            np.zeros((0, XORT3_GROUP_SIZE), dtype=np.float32),
            np.zeros((0, XORT3_GROUP_SIZE), dtype=np.uint8),
            np.zeros((0,), dtype=np.uint32),
        )

    ds_b0_f32, ds_b1_f32 = _resolve_ds_pair_np(decoded_states)
    ds_b0_f64 = ds_b0_f32.astype(np.float64)
    ds_b1_f64 = ds_b1_f32.astype(np.float64)
    d_min = float(min(np.min(ds_b0_f64), np.min(ds_b1_f64)))
    d_max = float(max(np.max(ds_b0_f64), np.max(ds_b1_f64)))

    if omega is None:
        om_2d = np.ones((n_blocks, XORT3_GROUP_SIZE), dtype=np.float64)
    else:
        om_arr = np.asarray(omega, dtype=np.float64)
        if om_arr.ndim == 1:
            if int(om_arr.shape[0]) != XORT3_GROUP_SIZE:
                raise ValueError(f"1D omega must have shape (128,), got {om_arr.shape}")
            om_2d = np.broadcast_to(om_arr[None, :], (n_blocks, XORT3_GROUP_SIZE))
        elif om_arr.ndim == 2:
            if om_arr.shape != (n_blocks, XORT3_GROUP_SIZE):
                raise ValueError(
                    f"2D omega shape {om_arr.shape} != expected {(n_blocks, XORT3_GROUP_SIZE)}"
                )
            om_2d = om_arr
        else:
            raise ValueError(f"omega must be 1D (128,) or 2D (n_blocks, 128), got {om_arr.shape}")
        if not np.all(np.isfinite(om_2d)):
            raise ValueError("omega / h_diag must contain only finite values")
        if np.any(om_2d < 0.0):
            raise ValueError("omega / h_diag must be non-negative")

    n_states = XORT3_NUM_STATES  # 1,024
    n_q = n_states >> 2  # 256
    ds_b0_4p = ds_b0_f64.reshape(4, n_states)
    ds_b1_4p = ds_b1_f64.reshape(4, n_states)
    idx_s = np.arange(n_states, dtype=np.intp)

    recon_out = np.empty((n_blocks, XORT3_GROUP_SIZE), dtype=np.float32)
    codes_out = np.empty((n_blocks, XORT3_GROUP_SIZE), dtype=np.uint8)
    bnd_out = np.empty((n_blocks,), dtype=np.uint32)

    for b in range(n_blocks):
        w_b = wb[b].astype(np.float64)
        om_b = _normalize_omega_block_np(
            w_b, om_2d[b], d_min=d_min, d_max=d_max, normalize_omega=normalize_omega
        )
        a_cur = np.zeros((n_states,), dtype=np.float64)
        bp = np.empty((XORT3_GROUP_SIZE, n_states), dtype=np.uint8)

        for t in range(XORT3_GROUP_SIZE - 1, 0, -1):
            wt = float(w_b[t])
            omt = float(om_b[t])
            # ns = (h << 8) | (s >> 2): repeat each suf in 0..255 four times across s = 0..1023
            base = np.repeat(a_cur.reshape(4, n_q), 4, axis=1)
            if normalize_omega:
                w_clip = min(max(wt, d_min), d_max)
                w_shf = w_clip - 2.0 * wt
                e0 = (ds_b0_4p - w_clip) * (ds_b0_4p + w_shf)
                e1 = (ds_b1_4p - w_clip) * (ds_b1_4p + w_shf)
            else:
                df0 = ds_b0_4p - wt
                df1 = ds_b1_4p - wt
                e0 = df0 * df0
                e1 = df1 * df1
            b2_pick = e1 < e0
            step_err = np.where(b2_pick, e1, e0)
            cost = base + omt * step_err
            h_best = np.argmin(cost, axis=0)
            b2_best = b2_pick[h_best, idx_s].astype(np.uint8)
            a_cur = cost[h_best, idx_s]
            a_cur -= float(np.min(a_cur))
            bp[t] = ((b2_best << np.uint8(2)) | h_best.astype(np.uint8))

        w0 = float(w_b[0])
        om0 = float(om_b[0])
        base0 = np.repeat(a_cur.reshape(4, n_q), 4, axis=1)
        if normalize_omega:
            w0_clip = min(max(w0, d_min), d_max)
            w0_shf = w0_clip - 2.0 * w0
            e0_0 = (ds_b0_4p - w0_clip) * (ds_b0_4p + w0_shf)
            e1_0 = (ds_b1_4p - w0_clip) * (ds_b1_4p + w0_shf)
        else:
            df0_0 = ds_b0_4p - w0
            df1_0 = ds_b1_4p - w0
            e0_0 = df0_0 * df0_0
            e1_0 = df1_0 * df1_0
        b2_pick0 = e1_0 < e0_0
        step0 = np.where(b2_pick0, e1_0, e0_0)
        cost0 = base0 + om0 * step0
        s12 = int(np.argmin(cost0.reshape(-1)))

        s = s12 & XORT3_BND_MASK
        h = s12 >> 10
        b2w = int(b2_pick0[h, s])
        for t in range(XORT3_GROUP_SIZE):
            ti = (h << 10) | s
            recon_out[b, t] = ds_b1_f32[ti] if b2w else ds_b0_f32[ti]
            codes_out[b, t] = np.uint8((b2w << 2) | (s & 3))
            s = (h << 8) | (s >> 2)
            if t + 1 < XORT3_GROUP_SIZE:
                bp3 = int(bp[t + 1, s])
                h = bp3 & 3
                b2w = (bp3 >> 2) & 1
            else:
                bnd_out[b] = np.uint32(s)

    return recon_out, codes_out, bnd_out


# ---------------------------------------------------------------------------
# 4. Lazy MLX Runtime Helpers & Zero-Spill Metal Headers (Zero Eager Import!)
# ---------------------------------------------------------------------------

_MX_MOD: Any | None = None
_METAL_AVAILABLE: bool | None = None
_DTYPE_TAG_MAP: dict[Any, str] | None = None

_PAL1024_F16_DEV_CACHE: Any | None = None
_DS_PAIR_MX_CACHE: tuple[Any, Any] | None = None
_PARAMS_U32_CACHE: dict[tuple[int, ...], Any] = {}
_VITERBI_PARAMS_U32_CACHE: dict[tuple[int, ...], Any] = {}

_QMV_M1_KERNELS: dict[str, Any] = {}
_RTILE4_KERNELS: dict[str, Any] = {}
_DEQUANT_KERNELS: dict[tuple[bool, str], Any] = {}
_VITERBI_KERNEL: Any | None = None


def _import_mlx() -> Any:
    global _MX_MOD, _DTYPE_TAG_MAP
    if _MX_MOD is None:
        import mlx.core as mx

        _MX_MOD = mx
        _DTYPE_TAG_MAP = {
            mx.float16: "fp16",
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
            "fp16": mx.float16,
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
        return "fp16"
    if dtype == mx.bfloat16:
        return "bf16"
    if dtype == mx.float32:
        return "f32"
    raise ValueError(f"Unsupported dtype {dtype}; expected float16, bfloat16, or float32")


def _f32_to_u32_bits(val: float) -> int:
    return int(struct.unpack("<I", struct.pack("<f", float(val)))[0])


def _get_u32_params(mx: Any, *vals: int) -> Any:
    key = tuple(int(v) for v in vals)
    arr = _PARAMS_U32_CACHE.get(key)
    if arr is None:
        arr = mx.array(list(key), dtype=mx.uint32)
        if len(_PARAMS_U32_CACHE) < 512:
            mx.eval(arr)  # guard: allow-eval
            _PARAMS_U32_CACHE[key] = arr
    return arr


def _get_viterbi_u32_params(mx: Any, *vals: int) -> Any:
    key = tuple(int(v) for v in vals)
    arr = _VITERBI_PARAMS_U32_CACHE.get(key)
    if arr is None:
        arr = mx.array(list(key), dtype=mx.uint32)
        if len(_VITERBI_PARAMS_U32_CACHE) < 64:
            mx.eval(arr)  # guard: allow-eval
            _VITERBI_PARAMS_U32_CACHE[key] = arr
    return arr


def _get_pal1024_f16_dev(mx: Any) -> Any:
    """Exact 4 KiB ``half2[1024]`` pair-LUT buffer (`2048` ``float16``)."""
    global _PAL1024_F16_DEV_CACHE
    if _PAL1024_F16_DEV_CACHE is None:
        arr = build_pal1024_h2_np().reshape(2048)
        dev = mx.array(arr, dtype=mx.float16)
        mx.eval(dev)  # guard: allow-eval
        _PAL1024_F16_DEV_CACHE = dev
    return _PAL1024_F16_DEV_CACHE


def _get_ds_pair_mx(mx: Any) -> tuple[Any, Any]:
    global _DS_PAIR_MX_CACHE
    if _DS_PAIR_MX_CACHE is None:
        d0 = mx.array(XORT3_DS_B0, dtype=mx.float32)  # guard: allow-fp32
        d1 = mx.array(XORT3_DS_B1, dtype=mx.float32)  # guard: allow-fp32
        mx.eval(d0, d1)  # guard: allow-eval
        _DS_PAIR_MX_CACHE = (d0, d1)
    return _DS_PAIR_MX_CACHE


_XORT3_DECODE_HEADER: str = """
#include <metal_stdlib>
using namespace metal;

inline half4 x3_load_h4(const device bfloat16_t* p) {
    uint2 raw = *(const device uint2*)p;
    return half4(
        half(as_type<float>(raw.x << 16)),
        half(as_type<float>(raw.x & 0xFFFF0000u)),
        half(as_type<float>(raw.y << 16)),
        half(as_type<float>(raw.y & 0xFFFF0000u))
    );
}

inline half4 x3_load_h4(const constant bfloat16_t* p) {
    uint2 raw = *(const constant uint2*)p;
    return half4(
        half(as_type<float>(raw.x << 16)),
        half(as_type<float>(raw.x & 0xFFFF0000u)),
        half(as_type<float>(raw.y << 16)),
        half(as_type<float>(raw.y & 0xFFFF0000u))
    );
}

inline half4 x3_load_h4(const device half* p) {
    return *(const device half4*)p;
}

inline half4 x3_load_h4(const constant half* p) {
    return *(const constant half4*)p;
}

inline half4 x3_load_h4(const device float* p) {
    return half4(*(const device float4*)p);
}

inline half4 x3_load_h4(const constant float* p) {
    return half4(*(const constant float4*)p);
}

inline uint4 x3_load_u4(const device uint* p, uint off_u4) {
    return *((const device uint4*)p + off_u4);
}

inline uint4 x3_load_u4(const constant uint* p, uint off_u4) {
    return *((const constant uint4*)p + off_u4);
}

inline uint2 x3_load_u2(const device uint* p, uint off_u2) {
    return *((const device uint2*)p + off_u2);
}

inline uint2 x3_load_u2(const constant uint* p, uint off_u2) {
    return *((const constant uint2*)p + off_u2);
}

inline half2 x3_load_h2(const device half* p, uint idx) {
    return ((const device half2*)p)[idx];
}

inline half2 x3_load_h2(const constant half* p, uint idx) {
    return ((const constant half2*)p)[idx];
}

inline half2 x3_load_h2(const device half2* p, uint idx) {
    return p[idx];
}

inline half2 x3_load_h2(const constant half2* p, uint idx) {
    return p[idx];
}

inline void xort3_u64_l12(
    uint w_lo, uint w_hi,
    thread uint& P, thread uint& Bp01
) {
    ulong S = ulong(w_lo) | (ulong(w_hi) << 32u);
    P    = uint(S >> 2u) ^ uint(S >> 7u) ^ uint(S >> 10u);
    Bp01 = w_lo ^ uint(S >> 4u) ^ uint(S >> 9u);
}
"""


def _get_xort3_decode_header() -> str:
    return _XORT3_DECODE_HEADER


# ---------------------------------------------------------------------------
# 5. Zero-Spill Metal Kernels: M=1..2 QMV, M=3..15 R_tile=4, M>=16 Dequant, Viterbi
# ---------------------------------------------------------------------------


def _build_xort3_qmv_m1_src(*, tg_simds: int = 4) -> str:
    """Zero-spill M=1..2 `tg_h2_1024 + half2 FMA` interleaved `rn=2` shift-register QMV (`C2_ub2_L12`).

    Interleaving two rows per lane-group amortizes `x` loads & BF16->FP16 unpacks 2x and doubles
    weight memory-level parallelism without per-block TG barriers, while uncoded `b2` deletes
    `peer_b0` shuffles and all `b2` shift/XOR ALU (`0 B` AGX stack spill on Apple9 & Apple10).
    """
    tg_threads = tg_simds * 32
    comps = ("x", "y", "z", "w")
    dec_lines: list[str] = [
        "        uint cw0_0 = qv_0.x, cw1_0 = qv_0.y, cw2_0 = qv_0.z, cw3_0 = qv_0.w;",
        "        uint cb0_0 = bv_0.x, cb1_0 = bv_0.y;",
        "        uint cw0_1 = qv_1.x, cw1_1 = qv_1.y, cw2_1 = qv_1.z, cw3_1 = qv_1.w;",
        "        uint cb0_1 = bv_1.x, cb1_1 = bv_1.y;",
        "        #pragma clang loop unroll(disable)",
        "        for (uint wi = 0u; wi < 4u; ++wi) {",
        "            uint P_0, Bp_0; xort3_u64_l12(cw0_0, cw1_0, P_0, Bp_0);",
        "            uint B2p_0 = cb0_0 & 0xFFFFu;",
        "            cw0_0 = cw1_0; cw1_0 = cw2_0; cw2_0 = cw3_0; cw3_0 = wnext_0;",
        "            cb0_0 = (cb0_0 >> 16u) | (cb1_0 << 16u); cb1_0 >>= 16u;",
        "            uchar4 ie_0 = as_type<uchar4>((P_0 & 0x0F0F0F0Fu) | ((Bp_0 & 0x0F0F0F0Fu) << 4u));",
        "            uchar4 io_0 = as_type<uchar4>(((P_0 >> 4u) & 0x0F0F0F0Fu) | (Bp_0 & 0xF0F0F0F0u));",
        "            uint P_1, Bp_1; xort3_u64_l12(cw0_1, cw1_1, P_1, Bp_1);",
        "            uint B2p_1 = cb0_1 & 0xFFFFu;",
        "            cw0_1 = cw1_1; cw1_1 = cw2_1; cw2_1 = cw3_1; cw3_1 = wnext_1;",
        "            cb0_1 = (cb0_1 >> 16u) | (cb1_1 << 16u); cb1_1 >>= 16u;",
        "            uchar4 ie_1 = as_type<uchar4>((P_1 & 0x0F0F0F0Fu) | ((Bp_1 & 0x0F0F0F0Fu) << 4u));",
        "            uchar4 io_1 = as_type<uchar4>(((P_1 >> 4u) & 0x0F0F0F0Fu) | (Bp_1 & 0xF0F0F0F0u));",
        "            uint w_off = wi << 4;",
    ]
    for ci in range(4):
        cc = comps[ci]
        sh_e, sh_o = ci * 4, ci * 4 + 2
        b2_e0 = "(B2p_0 & 3u)" if sh_e == 0 else f"((B2p_0 >> {sh_e}u) & 3u)"
        b2_o0 = f"((B2p_0 >> {sh_o}u) & 3u)"
        b2_e1 = "(B2p_1 & 3u)" if sh_e == 0 else f"((B2p_1 >> {sh_e}u) & 3u)"
        b2_o1 = f"((B2p_1 >> {sh_o}u) & 3u)"
        dec_lines.append(
            f"            {{ half4 xh = x3_load_h4(x_lane + w_off + {ci * 4}u);"
            f" dh0_0 = fma(pal_tg[uint(ie_0.{cc}) | ({b2_e0} << 8u)], xh.xy, dh0_0);"
            f" dh1_0 = fma(pal_tg[uint(io_0.{cc}) | ({b2_o0} << 8u)], xh.zw, dh1_0);"
            f" dh0_1 = fma(pal_tg[uint(ie_1.{cc}) | ({b2_e1} << 8u)], xh.xy, dh0_1);"
            f" dh1_1 = fma(pal_tg[uint(io_1.{cc}) | ({b2_o1} << 8u)], xh.zw, dh1_1); }}"
        )
    dec_lines.append("        }")
    dec_code = "\n".join(dec_lines)
    return f"""
    uint N = params[0], K = params[1], M = params[2];
    uint m_idx = threadgroup_position_in_grid.y;
    if (m_idx >= M) return;

    uint tid_in_tg = thread_position_in_threadgroup.x;
    uint simd_id = tid_in_tg >> 5;
    uint lane = thread_index_in_simdgroup;
    uint lane_k = lane & 7u;
    uint sub_in_simd = lane >> 3u;

    threadgroup half2 pal_tg[1024];
    for (uint i = tid_in_tg; i < 1024u; i += {tg_threads}u) {{
        pal_tg[i] = x3_load_h2(pal_dev, i);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row0 = ((threadgroup_position_in_grid.x * {tg_simds}u + simd_id) * 4u + sub_in_simd) * 2u;
    uint r0_idx = min(row0, N - 1u), r1_idx = min(row0 + 1u, N - 1u);
    uint n_g128 = (K + 127u) >> 7;
    uint sub2 = lane_k & 1u, g_in_step = lane_k >> 1;
    auto x_ptr = x + (size_t)m_idx * K;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint g_base = 0u; g_base < n_g128; g_base += 4u) {{
        uint g = g_base + g_in_step;
        bool gv = (g < n_g128);
        uint gc = gv ? g : 0u;
        auto x_lane = x_ptr + gc * 128u + sub2 * 64u;

        size_t p_0 = ((size_t)r0_idx * n_g128 + gc) * 12u;
        uint4 qv_0 = x3_load_u4(packed + p_0, sub2);
        uint2 bv_0 = x3_load_u2(packed + p_0 + 8u, sub2);
        uint mw_0 = meta[(size_t)r0_idx * n_g128 + gc];
        uint peer_w0_0 = simd_shuffle_xor(qv_0.x, 1u);
        uint wnext_0 = (sub2 == 0u) ? peer_w0_0 : (mw_0 & 0x3FFu);
        float sc_0 = float(as_type<half>(ushort(mw_0 >> 16)));

        size_t p_1 = ((size_t)r1_idx * n_g128 + gc) * 12u;
        uint4 qv_1 = x3_load_u4(packed + p_1, sub2);
        uint2 bv_1 = x3_load_u2(packed + p_1 + 8u, sub2);
        uint mw_1 = meta[(size_t)r1_idx * n_g128 + gc];
        uint peer_w0_1 = simd_shuffle_xor(qv_1.x, 1u);
        uint wnext_1 = (sub2 == 0u) ? peer_w0_1 : (mw_1 & 0x3FFu);
        float sc_1 = float(as_type<half>(ushort(mw_1 >> 16)));

        half2 dh0_0 = half2(0.0h), dh1_0 = half2(0.0h);
        half2 dh0_1 = half2(0.0h), dh1_1 = half2(0.0h);
{dec_code}
        if (gv) {{
            acc0 = fma((float(dh0_0.x) + float(dh0_0.y)) + (float(dh1_0.x) + float(dh1_0.y)), sc_0, acc0);
            acc1 = fma((float(dh0_1.x) + float(dh0_1.y)) + (float(dh1_1.x) + float(dh1_1.y)), sc_1, acc1);
        }}
    }}
    acc0 += simd_shuffle_xor(acc0, 4); acc1 += simd_shuffle_xor(acc1, 4);
    acc0 += simd_shuffle_xor(acc0, 2); acc1 += simd_shuffle_xor(acc1, 2);
    acc0 += simd_shuffle_xor(acc0, 1); acc1 += simd_shuffle_xor(acc1, 1);
    if (lane_k == 0u && row0 < N) {{
        device T* out_ptr = out + (size_t)m_idx * N;
        out_ptr[row0] = static_cast<T>(acc0);
        if (row0 + 1u < N) out_ptr[row0 + 1u] = static_cast<T>(acc1);
    }}
"""


def _build_xort3_rtile4_src(*, tg_simds: int = 4) -> str:
    """Zero-spill M=3..15 `R_tile=4` dense verify QMM (`tg_h2_1024 + x_tg[4][128] + half2 FMA`, `C2_ub2_L12`)."""
    tg_threads = tg_simds * 32
    comps = ("x", "y", "z", "w")
    # Combining `threadgroup half4 x_tg[4][128]` staging with a non-unrolled shift-register `wi`
    # loop eliminates all inner-loop BF16->FP16 unpacks and pointer registers while keeping
    # Mach-O stack spill strictly 0 B on BOTH Apple9 (M4 Pro) and Apple10 (Base M5).
    dec_lines: list[str] = [
        "        uint cur_w0 = w0, cur_w1 = w1, cur_w2 = w2, cur_w3 = w3;",
        "        uint cur_b0 = b0, cur_b1 = b1;",
        "        #pragma clang loop unroll(disable)",
        "        for (uint wi = 0u; wi < 4u; ++wi) {",
        "            uint P, Bp; xort3_u64_l12(cur_w0, cur_w1, P, Bp);",
        "            uint B2p = cur_b0 & 0xFFFFu;",
        "            cur_w0 = cur_w1; cur_w1 = cur_w2; cur_w2 = cur_w3; cur_w3 = wnext;",
        "            cur_b0 = (cur_b0 >> 16u) | (cur_b1 << 16u);",
        "            cur_b1 >>= 16u;",
        "            uchar4 ie = as_type<uchar4>((P & 0x0F0F0F0Fu) | ((Bp & 0x0F0F0F0Fu) << 4u));",
        "            uchar4 io = as_type<uchar4>(((P >> 4u) & 0x0F0F0F0Fu) | (Bp & 0xF0F0F0F0u));",
        "            uint v_base = x_idx_base + (wi << 2);",
    ]
    for ci in range(4):
        cc = comps[ci]
        sh_e, sh_o = ci * 4, ci * 4 + 2
        b2_e = "(B2p & 3u)" if sh_e == 0 else f"((B2p >> {sh_e}u) & 3u)"
        b2_o = f"((B2p >> {sh_o}u) & 3u)"
        dec_lines.append("            {")
        dec_lines.append(f"                half2 a = pal_tg[uint(ie.{cc}) | ({b2_e} << 8u)];")
        dec_lines.append(f"                half2 b = pal_tg[uint(io.{cc}) | ({b2_o} << 8u)];")
        for m in range(4):
            dec_lines.append(
                f"                {{ half4 xh = x_tg[{m}][v_base + {ci}u];"
                f" dh0_{m} = fma(a, xh.xy, dh0_{m}); dh1_{m} = fma(b, xh.zw, dh1_{m}); }}"
            )
        dec_lines.append("            }")
    dec_lines.append("        }")

    return f"""
    uint N = params[0], K = params[1], M = params[2];
    uint m_base = threadgroup_position_in_grid.y * 4u;
    if (m_base >= M) return;

    uint tid_in_tg = thread_position_in_threadgroup.x;
    uint simd_id = tid_in_tg >> 5;
    uint lane = thread_index_in_simdgroup;
    uint lane_k = lane & 7u;
    uint sub_in_simd = lane >> 3u;

    threadgroup half2 pal_tg[1024];
    threadgroup half4 x_tg[4][128];
    for (uint i = tid_in_tg; i < 1024u; i += {tg_threads}u) {{
        pal_tg[i] = x3_load_h2(pal_dev, i);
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
            x_tg[0][tid_in_tg] = x3_load_h4(x + (size_t)m0 * K + col_ld);
            x_tg[1][tid_in_tg] = x3_load_h4(x + (size_t)m1 * K + col_ld);
            x_tg[2][tid_in_tg] = x3_load_h4(x + (size_t)m2 * K + col_ld);
            x_tg[3][tid_in_tg] = x3_load_h4(x + (size_t)m3 * K + col_ld);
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

        size_t p_off = ((size_t)r_idx * n_g128 + gc) * 12u;
        uint4 qv = x3_load_u4(packed + p_off, sub2);
        uint2 bv = x3_load_u2(packed + p_off + 8u, sub2);
        uint w0 = qv.x, w1 = qv.y, w2 = qv.z, w3 = qv.w;
        uint b0 = bv.x, b1 = bv.y;
        uint mw = meta[(size_t)r_idx * n_g128 + gc];
        uint peer_w0 = simd_shuffle_xor(w0, 1u);
        uint wnext = (sub2 == 0u) ? peer_w0 : (mw & 0x3FFu);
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


def _build_xort3_dequant_src(*, k_aligned: bool) -> str:
    """Zero-spill decoupled BF16/FP16/FP32 tile-dequant kernel for ``M >= 16`` prefill."""
    comps = ("x", "y", "z", "w")
    store_blocks: list[str] = []
    for ci, cc in enumerate(comps):
        off = ci * 4
        sh_e, sh_o = ci * 4, ci * 4 + 2
        b2_e = "(B2p & 3u)" if sh_e == 0 else f"((B2p >> {sh_e}u) & 3u)"
        b2_o = f"((B2p >> {sh_o}u) & 3u)"
        if k_aligned:
            store_blocks.append(
                f"""    {{
        half2 a = pal_tg[uint(ie.{cc}) | ({b2_e} << 8u)];
        half2 b = pal_tg[uint(io.{cc}) | ({b2_o} << 8u)];
        out_row[col + {off + 0}u] = static_cast<T>(float(a.x) * sc);
        out_row[col + {off + 1}u] = static_cast<T>(float(a.y) * sc);
        out_row[col + {off + 2}u] = static_cast<T>(float(b.x) * sc);
        out_row[col + {off + 3}u] = static_cast<T>(float(b.y) * sc);
    }}"""
            )
        else:
            store_blocks.append(
                f"""    {{
        half2 a = pal_tg[uint(ie.{cc}) | ({b2_e} << 8u)];
        half2 b = pal_tg[uint(io.{cc}) | ({b2_o} << 8u)];
        if (col + {off + 0}u < K) out_row[col + {off + 0}u] = static_cast<T>(float(a.x) * sc);
        if (col + {off + 1}u < K) out_row[col + {off + 1}u] = static_cast<T>(float(a.y) * sc);
        if (col + {off + 2}u < K) out_row[col + {off + 2}u] = static_cast<T>(float(b.x) * sc);
        if (col + {off + 3}u < K) out_row[col + {off + 3}u] = static_cast<T>(float(b.y) * sc);
    }}"""
            )

    return f"""
    uint total_rows = params[0];
    uint K = params[1];
    uint n_g128 = params[2];

    uint tid = thread_position_in_threadgroup.x;
    threadgroup half2 pal_tg[1024];
    for (uint i = tid; i < 1024u; i += 256u) {{
        pal_tg[i] = x3_load_h2(pal_dev, i);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint word_global = thread_position_in_grid.x;
    size_t total_words = (size_t)total_rows * (size_t)n_g128 * 8u;
    if ((size_t)word_global >= total_words) return;

    uint wi = word_global & 7u;
    uint grp_global = word_global >> 3;
    uint row = grp_global / n_g128;
    uint g = grp_global - row * n_g128;

    size_t p_base = (size_t)grp_global * 12u;
    uint m_word = meta[grp_global];
    uint w_lo = packed[p_base + wi];
    uint w_hi = (wi < 7u) ? packed[p_base + wi + 1u] : (m_word & 0x3FFu);

    uint bw = packed[p_base + 8u + (wi >> 1)];
    uint B2p = ((wi & 1u) == 0u) ? (bw & 0xFFFFu) : (bw >> 16u);
    float sc = float(as_type<half>(ushort(m_word >> 16)));

    uint P, Bp;
    xort3_u64_l12(w_lo, w_hi, P, Bp);
    uchar4 ie = as_type<uchar4>((P & 0x0F0F0F0Fu) | ((Bp & 0x0F0F0F0Fu) << 4u));
    uchar4 io = as_type<uchar4>(((P >> 4u) & 0x0F0F0F0Fu) | (Bp & 0xF0F0F0F0u));

    uint col = g * 128u + wi * 16u;
    device T* out_row = out + (size_t)row * (size_t)K;
{chr(10).join(store_blocks)}
"""


_XORT3_VITERBI_SRC: str = r"""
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

    // C2_ub2_L12: 1,024-state full-FP32 ping-pong DP (8 KiB TG-SRAM) with ping-pong min-shift
    threadgroup float a_buf[2][1024];
    threadgroup float w_sh[128];
    threadgroup float om_sh[128];
    threadgroup float red_c[2][8];
    threadgroup float red_b[8];
    threadgroup uint red_s[8];

    if (tid < 128u) {
        w_sh[tid] = w_in[(size_t)blk * 128u + tid];
        om_sh[tid] = omega_per_blk ? omega_in[(size_t)blk * 128u + tid] : omega_in[tid];
    }
    for (uint k = 0u; k < 4u; ++k) {
        a_buf[0][tid + k * 256u] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float my_om = (tid < 128u) ? max(om_sh[tid], 0.0f) : 0.0f;
    float my_w = (tid < 128u) ? w_sh[tid] : 0.0f;
    float span = max(d_max - d_min, 1e-6f);
    float mid = 0.5f * (d_min + d_max);
    float my_sb = my_om * span * (2.0f * fabs(my_w - mid) + 0.5f * span);
    float sg_om = simd_sum(my_om);
    float sg_sb = simd_sum(my_sb);
    if (lane == 0u) { red_c[0][simd_id] = sg_om; red_b[simd_id] = sg_sb; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float om_sum = (red_c[0][0] + red_c[0][1]) + (red_c[0][2] + red_c[0][3]);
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
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pack 2 backpointers (3 bits each: `(b2_win << 2) | h_win`) per byte -> 512 bytes/step/block
    device uchar* bp_blk = bp_out + (size_t)blk * (128u * 512u);
    uint cur = 0u;
    float prev_min = 0.0f;

    for (int t = 127; t >= 1; --t) {
        uint nxt = 1u - cur;
        float wt = w_sh[t];
        float om = om_sh[t];
        float w_clip = (normalize_omega != 0u) ? clamp(wt, d_min, d_max) : wt;
        float w_shf = w_clip - 2.0f * wt;
        float thr_min = INFINITY;

        #pragma clang loop unroll(disable)
        for (uint kp = 0u; kp < 2u; ++kp) {
            uint s0 = tid + (kp * 2u) * 256u;
            uint s1 = tid + (kp * 2u + 1u) * 256u;
            uint suf0 = s0 >> 2u;
            uint suf1 = s1 >> 2u;

            float best0 = INFINITY, best1 = INFINITY;
            uint bp0 = 0u, bp1 = 0u;
            #pragma unroll
            for (uint h = 0u; h < 4u; ++h) {
                uint ns0 = (h << 8u) | suf0;
                uint ti0 = (h << 10u) | s0;
                float d0_0 = ds_b0[ti0];
                float d0_1 = ds_b1[ti0];
                float e0_0 = (d0_0 - w_clip) * ((normalize_omega != 0u) ? (d0_0 + w_shf) : (d0_0 - w_clip));
                float e0_1 = (d0_1 - w_clip) * ((normalize_omega != 0u) ? (d0_1 + w_shf) : (d0_1 - w_clip));
                uint b2_0 = (e0_1 < e0_0) ? 1u : 0u;
                float c0 = fma(om, min(e0_0, e0_1), a_buf[cur][ns0] - prev_min);
                if (c0 < best0) { best0 = c0; bp0 = (b2_0 << 2u) | h; }

                uint ns1 = (h << 8u) | suf1;
                uint ti1 = (h << 10u) | s1;
                float d1_0 = ds_b0[ti1];
                float d1_1 = ds_b1[ti1];
                float e1_0 = (d1_0 - w_clip) * ((normalize_omega != 0u) ? (d1_0 + w_shf) : (d1_0 - w_clip));
                float e1_1 = (d1_1 - w_clip) * ((normalize_omega != 0u) ? (d1_1 + w_shf) : (d1_1 - w_clip));
                uint b2_1 = (e1_1 < e1_0) ? 1u : 0u;
                float c1 = fma(om, min(e1_0, e1_1), a_buf[cur][ns1] - prev_min);
                if (c1 < best1) { best1 = c1; bp1 = (b2_1 << 2u) | h; }
            }
            a_buf[nxt][s0] = best0;
            a_buf[nxt][s1] = best1;
            thr_min = min(thr_min, min(best0, best1));
            bp_blk[(size_t)t * 512u + kp * 256u + tid] = uchar(bp0 | (bp1 << 3u));
        }
        float sg_min_t = simd_min(thr_min);
        if (lane == 0u) red_c[nxt][simd_id] = sg_min_t;
        cur = nxt;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float m01 = min(red_c[nxt][0], red_c[nxt][1]);
        float m23 = min(red_c[nxt][2], red_c[nxt][3]);
        float m45 = min(red_c[nxt][4], red_c[nxt][5]);
        float m67 = min(red_c[nxt][6], red_c[nxt][7]);
        float step_min = min(min(m01, m23), min(m45, m67));
        prev_min = isfinite(step_min) ? step_min : 0.0f;
    }

    float w0 = w_sh[0];
    float om0 = om_sh[0];
    float w0_clip = (normalize_omega != 0u) ? clamp(w0, d_min, d_max) : w0;
    float w0_shf = w0_clip - 2.0f * w0;
    float my_best = INFINITY;
    uint my_pack = 0u; // `(b2_0 << 12) | (h << 10) | s`
    #pragma clang loop unroll(disable)
    for (uint k = 0u; k < 4u; ++k) {
        uint s = tid + k * 256u;
        uint suf = s >> 2u;
        #pragma unroll
        for (uint h = 0u; h < 4u; ++h) {
            uint ns = (h << 8u) | suf;
            uint ti = (h << 10u) | s;
            float d0 = ds_b0[ti];
            float d1 = ds_b1[ti];
            float e0 = (d0 - w0_clip) * ((normalize_omega != 0u) ? (d0 + w0_shf) : (d0 - w0_clip));
            float e1 = (d1 - w0_clip) * ((normalize_omega != 0u) ? (d1 + w0_shf) : (d1 - w0_clip));
            uint b2w = (e1 < e0) ? 1u : 0u;
            float cost = fma(om0, min(e0, e1), a_buf[cur][ns] - prev_min);
            if (cost < my_best) { my_best = cost; my_pack = (b2w << 12u) | ti; }
        }
    }

    float sg_min = simd_min(my_best);
    uint win_mask = simd_or((my_best == sg_min) ? (1u << lane) : 0u);
    uint win_lane = ctz(win_mask);
    uint sg_pack = simd_shuffle(my_pack, win_lane);
    if (lane == 0u) { red_b[simd_id] = sg_min; red_s[simd_id] = sg_pack; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float g_best = red_b[0];
        uint pk_win = red_s[0];
        for (uint i = 1u; i < 8u; ++i) {
            if (red_b[i] < g_best) { g_best = red_b[i]; pk_win = red_s[i]; }
        }
        device float* ro = recon_out + (size_t)blk * 128u;
        device uchar* co = codes_out + (size_t)blk * 128u;
        uint s = pk_win & 1023u;
        uint h = (pk_win >> 10u) & 3u;
        uint b2w = (pk_win >> 12u) & 1u;
        for (uint t = 0u; t < 128u; ++t) {
            uint ti = (h << 10u) | s;
            ro[t] = (b2w == 0u) ? ds_b0[ti] : ds_b1[ti];
            co[t] = uchar((b2w << 2u) | (s & 3u));
            s = (h << 8u) | (s >> 2u);
            if (t + 1u < 128u) {
                uint k_slot = s >> 8u;
                uint kp = k_slot >> 1u;
                uint odd = k_slot & 1u;
                uchar bp_byte = bp_blk[(size_t)(t + 1u) * 512u + kp * 256u + (s & 255u)];
                uint bp3 = (odd == 0u) ? (uint(bp_byte) & 7u) : ((uint(bp_byte) >> 3u) & 7u);
                h = bp3 & 3u;
                b2w = (bp3 >> 2u) & 1u;
            } else {
                bnd_out[blk] = s;
            }
        }
    }
"""


def _get_qmv_m1_kernel(mx: Any, *, dtype_tag: str) -> Any:
    kern = _QMV_M1_KERNELS.get(dtype_tag)
    if kern is None:
        kern = mx.fast.metal_kernel(
            name=f"xort3_qmv_L12_tg_{dtype_tag}",
            input_names=["x", "packed", "meta", "pal_dev", "params"],
            output_names=["out"],
            source=_build_xort3_qmv_m1_src(tg_simds=4),
            header=_XORT3_DECODE_HEADER,
            ensure_row_contiguous=True,
        )
        _QMV_M1_KERNELS[dtype_tag] = kern
    return kern


def _get_rtile4_kernel(mx: Any, *, dtype_tag: str) -> Any:
    kern = _RTILE4_KERNELS.get(dtype_tag)
    if kern is None:
        kern = mx.fast.metal_kernel(
            name=f"xort3_rtile4_L12_tg_{dtype_tag}",
            input_names=["x", "packed", "meta", "pal_dev", "params"],
            output_names=["out"],
            source=_build_xort3_rtile4_src(tg_simds=4),
            header=_XORT3_DECODE_HEADER,
            ensure_row_contiguous=True,
        )
        _RTILE4_KERNELS[dtype_tag] = kern
    return kern


def _get_dequant_kernel(mx: Any, *, k_aligned: bool, dtype_tag: str) -> Any:
    key = (bool(k_aligned), dtype_tag)
    kern = _DEQUANT_KERNELS.get(key)
    if kern is None:
        kern = mx.fast.metal_kernel(
            name=f"xort3_dequant_L12_al{int(k_aligned)}_{dtype_tag}",
            input_names=["packed", "meta", "pal_dev", "params"],
            output_names=["out"],
            source=_build_xort3_dequant_src(k_aligned=k_aligned),
            header=_XORT3_DECODE_HEADER,
            ensure_row_contiguous=True,
        )
        _DEQUANT_KERNELS[key] = kern
    return kern


def _get_viterbi_kernel(mx: Any) -> Any:
    global _VITERBI_KERNEL
    if _VITERBI_KERNEL is None:
        _VITERBI_KERNEL = mx.fast.metal_kernel(
            name="xort3_viterbi_L12",
            input_names=["w_in", "omega_in", "ds_b0", "ds_b1", "params"],
            output_names=["recon_out", "codes_out", "bnd_out", "bp_out"],
            source=_XORT3_VITERBI_SRC,
            header="#include <metal_stdlib>\nusing namespace metal;\n",
            ensure_row_contiguous=True,
        )
    return _VITERBI_KERNEL


# ---------------------------------------------------------------------------
# 6. Public Metal Dequantize & Quantized Matmul (`dequantize_xort3_metal`, `qmm_xort3`)
# ---------------------------------------------------------------------------


def _fast_validate_mx_xort3_g128(
    mx: Any,
    packed: Any,
    meta: Any,
    K: int,
) -> tuple[int, int, int, bool]:
    if (
        type(K) is int
        and K > 0
        and isinstance(packed, mx.array)
        and isinstance(meta, mx.array)
        and packed.dtype == mx.uint32
        and meta.dtype == mx.uint32
    ):
        ps = packed.shape
        ms = meta.shape
        nd = len(ps)
        n_g128 = (K + 127) >> 7
        if (
            nd == 2
            and len(ms) == 2
            and ps[0] == ms[0]
            and ps[1] == n_g128 * XORT3_G128_PACKED_WORDS
            and ms[1] == n_g128
        ):
            return 1, ps[0], n_g128, True
        if (
            nd == 3
            and len(ms) == 3
            and ps[0] == ms[0]
            and ps[1] == ms[1]
            and ps[2] == n_g128 * XORT3_G128_PACKED_WORDS
            and ms[2] == n_g128
        ):
            return ps[0], ps[1], n_g128, False
    return validate_xort3_g128_tensors(packed, meta, K=K)


def dequantize_xort3_metal(
    packed: Any,
    meta: Any,
    *,
    K: int,
    dtype: Any | None = None,
) -> Any:
    """Materialize ``xort3_g128`` weights to BF16/FP16/FP32 via the word-parallel Metal decoder.

    Preserves 2D ``(N, K)`` vs 3D ``(E, N, K)`` layout and falls back cleanly to
    `dequantize_xort3_g128_np` when Metal is disabled or running on CPU.
    """
    mx = _import_mlx()
    e_dim, n_dim, n_g128, is_2d = _fast_validate_mx_xort3_g128(mx, packed, meta, K)
    k_dim = int(K)
    out_dtype = _resolve_mlx_dtype(mx, dtype, default_bf16=True)
    out_shape = (n_dim, k_dim) if is_2d else (e_dim, n_dim, k_dim)

    if e_dim == 0 or n_dim == 0:
        return mx.zeros(out_shape, dtype=out_dtype)

    if not _metal_active(mx):
        p_np = np.asarray(packed, dtype=np.uint32)
        m_np = np.asarray(meta, dtype=np.uint32)
        w_f32 = dequantize_xort3_g128_np(p_np, m_np, K=k_dim)
        return mx.array(w_f32, dtype=out_dtype)

    p_mx = packed if isinstance(packed, mx.array) else mx.array(packed, dtype=mx.uint32)
    m_mx = meta if isinstance(meta, mx.array) else mx.array(meta, dtype=mx.uint32)
    total_rows = e_dim * n_dim
    total_words = total_rows * n_g128 * XORT3_G128_C01_WORDS
    grid_x = ((total_words + 255) // 256) * 256
    if grid_x > 0xFFFFFFFF or max(total_rows, k_dim, n_g128) > 0xFFFFFFFF:
        raise ValueError(
            f"xort3 dequant launch exceeds uint32 grid limit: rows={total_rows}, K={k_dim}"
        )

    p_flat = mx.contiguous(p_mx.reshape(total_rows * n_g128 * XORT3_G128_PACKED_WORDS))
    m_flat = mx.contiguous(m_mx.reshape(total_rows * n_g128))
    pal_dev = _get_pal1024_f16_dev(mx)
    params = _get_u32_params(mx, total_rows, k_dim, n_g128)
    kern = _get_dequant_kernel(
        mx,
        k_aligned=(k_dim % XORT3_GROUP_SIZE == 0),
        dtype_tag=_dtype_tag(mx, out_dtype),
    )
    (out_2d,) = kern(
        inputs=[p_flat, m_flat, pal_dev, params],
        template=[("T", out_dtype)],
        grid=(grid_x, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(total_rows, k_dim)],
        output_dtypes=[out_dtype],
    )
    return out_2d.reshape(out_shape)


def qmm_xort3(
    x: Any,
    packed: Any,
    meta: Any,
    *,
    K: int,
    prefill_dequant_min_m: int = DEFAULT_XORT3_PREFILL_DEQUANT_MIN_M,
    dequant_dtype: Any | None = None,
) -> Any:
    """Dense quantized matmul ``x @ W_xort3^T`` for ``3.250 bpw`` ``xort3_g128`` weights.

    Dispatch policy on Apple Silicon Metal GPU (aligned ``K % 128 == 0``, BF16/FP16):
      - ``M in {1, 2}``: zero-spill ``tg_h2_1024 + half2 FMA`` interleaved ``rn=2`` QMV
        (avoids 4-wide tile waste at ``M=2``).
      - ``3 <= M < prefill_dequant_min_m`` (default ``3..15``): zero-spill ``R_tile=4``
        register-amortized dense verify QMM with ``x_tg[4][128]`` staging.
      - ``M >= prefill_dequant_min_m`` (default ``16``), FP32 inputs, or unaligned ``K``:
        decoupled ``dequantize_xort3_metal`` -> native ``mx.matmul(x, W.T)``.
      - CPU / ``FAST_SILICON_CPU_ONLY=1``: exact NumPy FP32 dequantize + matmul fallback.

    Activation dynamic-range envelope:
      Fused BF16/FP16 QMV and ``R_tile=4`` kernels accumulate each 64-weight half-group dot product
      in ``half2`` before widening each lane individually to FP32. Keep activations and 64-element
      unscaled partial sums within finite FP16 range (``<= 65504``), or pass FP32 /
      ``prefill_dequant_min_m=1`` for unbounded FP32 dequantize + matmul.
    """
    mx = _import_mlx()
    e_dim, n_dim, _, is_2d = _fast_validate_mx_xort3_g128(mx, packed, meta, K)
    if e_dim != 1:
        raise ValueError(
            f"qmm_xort3 expects 2D (N, n_g128*12) or (1, N, n_g128*12) weights, got E={e_dim}"
        )
    k_dim = int(K)
    min_m = (
        prefill_dequant_min_m
        if (type(prefill_dequant_min_m) is int and prefill_dequant_min_m > 0)
        else _validate_positive_int(prefill_dequant_min_m, "prefill_dequant_min_m")
    )

    x_mx = x if isinstance(x, mx.array) else mx.array(x)
    dt_tag = _DTYPE_TAG_MAP.get(x_mx.dtype) if _DTYPE_TAG_MAP is not None else None
    if dt_tag is None:
        _resolve_mlx_dtype(mx, x_mx.dtype, default_bf16=False)
        dt_tag = _dtype_tag(mx, x_mx.dtype)
    if x_mx.ndim < 1 or int(x_mx.shape[-1]) != k_dim:
        raise ValueError(f"x last dim {x_mx.shape[-1] if x_mx.ndim else None} != K={k_dim}")

    out_prefix = x_mx.shape[:-1]
    m_rows = (
        int(out_prefix[0])
        if len(out_prefix) == 1
        else (int(math.prod(out_prefix)) if out_prefix else 1)
    )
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
            w_deq = dequantize_xort3_metal(p_2d, m_2d, K=k_dim, dtype=eff_deq_dt)
            x_mm = x_2d if x_2d.dtype == eff_deq_dt else x_2d.astype(eff_deq_dt)
            out_2d = mx.matmul(x_mm, w_deq.T)
            if out_2d.dtype != x_2d.dtype:
                out_2d = out_2d.astype(x_2d.dtype)
            return out_2d.reshape(*out_prefix, n_dim)
        w_f32 = dequantize_xort3_g128_np(
            np.asarray(p_2d, dtype=np.uint32),
            np.asarray(m_2d, dtype=np.uint32),
            K=k_dim,
        )
        x_f32 = np.asarray(x_2d.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
        out_2d = mx.array((x_f32 @ w_f32.T).astype(np.float32), dtype=x_2d.dtype)
        return out_2d.reshape(*out_prefix, n_dim)

    if (
        m_rows >= min_m
        or x_2d.dtype == mx.float32
        or (k_dim % XORT3_GROUP_SIZE != 0)
    ):
        eff_deq_dt = (
            x_2d.dtype
            if dequant_dtype is None
            else _resolve_mlx_dtype(mx, dequant_dtype, default_bf16=True)
        )
        w_deq = dequantize_xort3_metal(p_2d, m_2d, K=k_dim, dtype=eff_deq_dt)
        x_mm = x_2d if x_2d.dtype == eff_deq_dt else x_2d.astype(eff_deq_dt)
        out_2d = mx.matmul(x_mm, w_deq.T)
        if out_2d.dtype != x_2d.dtype:
            out_2d = out_2d.astype(x_2d.dtype)
        return out_2d.reshape(*out_prefix, n_dim)

    pal_dev = _get_pal1024_f16_dev(mx)
    if m_rows <= 2:
        kern = _get_qmv_m1_kernel(mx, dtype_tag=dt_tag)
        params = _get_u32_params(mx, n_dim, k_dim, m_rows)
        n_tgs = (n_dim + 31) // 32
        (out_2d,) = kern(
            inputs=[x_2d, p_2d, m_2d, pal_dev, params],
            template=[("T", x_2d.dtype)],
            grid=(n_tgs * 128, m_rows, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(m_rows, n_dim)],
            output_dtypes=[x_2d.dtype],
        )
        return out_2d.reshape(*out_prefix, n_dim)

    # 3 <= m_rows < min_m: zero-spill R_tile=4 dense verify QMM
    kern = _get_rtile4_kernel(mx, dtype_tag=dt_tag)
    params = _get_u32_params(mx, n_dim, k_dim, m_rows)
    n_tgs_x = (n_dim + 15) // 16
    n_tgs_y = (m_rows + 3) // 4
    (out_2d,) = kern(
        inputs=[x_2d, p_2d, m_2d, pal_dev, params],
        template=[("T", x_2d.dtype)],
        grid=(n_tgs_x * 128, n_tgs_y, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(m_rows, n_dim)],
        output_dtypes=[x_2d.dtype],
    )
    return out_2d.reshape(*out_prefix, n_dim)


# ---------------------------------------------------------------------------
# 7. GPU `L_c01=12` 1,024-State FP32 Viterbi & `Block-LDLQ(128)` Weight Quantizer
# ---------------------------------------------------------------------------


def viterbi_encode_xort3_gpu(
    w_blocks: Any,
    omega: Any | None = None,
    *,
    decoded_states: Any | None = None,
    normalize_omega: bool = True,
    chunk_blocks: int = 2048,
    _validate_inputs: bool = True,
) -> tuple[Any, Any, Any]:
    """Run ``L_c01=12`` 1,024-state full-FP32 Metal GPU Viterbi on ``(n_blocks, 128)`` FP32 blocks.

    Falls back cleanly to `viterbi_encode_xort3_np` when ``FAST_SILICON_CPU_ONLY=1`` or
    running on CPU device. Returns ``(recon_mx_f32, codes_mx_u8, bnd_mx_u32)``.
    """
    mx = _import_mlx()
    eff_chunk = _validate_positive_int(chunk_blocks, "chunk_blocks")
    w_mx = w_blocks if isinstance(w_blocks, mx.array) else mx.array(w_blocks, dtype=mx.float32)  # guard: allow-fp32
    if w_mx.ndim != 2 or int(w_mx.shape[1]) != XORT3_GROUP_SIZE:
        raise ValueError(f"w_blocks must have shape (n_blocks, 128), got {w_mx.shape}")

    n_tot = int(w_mx.shape[0])
    if n_tot == 0:
        return (
            mx.zeros((0, XORT3_GROUP_SIZE), dtype=mx.float32),  # guard: allow-fp32
            mx.zeros((0, XORT3_GROUP_SIZE), dtype=mx.uint8),
            mx.zeros((0,), dtype=mx.uint32),
        )

    if omega is None:
        om_mx = mx.ones((XORT3_GROUP_SIZE,), dtype=mx.float32)  # guard: allow-fp32
    else:
        om_mx = omega if isinstance(omega, mx.array) else mx.array(omega, dtype=mx.float32)  # guard: allow-fp32
        if om_mx.ndim == 1:
            if int(om_mx.shape[0]) != XORT3_GROUP_SIZE:
                raise ValueError(f"1D omega must have shape (128,), got {om_mx.shape}")
        elif om_mx.ndim == 2:
            if tuple(int(d) for d in om_mx.shape) != (n_tot, XORT3_GROUP_SIZE):
                raise ValueError(
                    f"2D omega shape {om_mx.shape} != expected {(n_tot, XORT3_GROUP_SIZE)}"
                )
        else:
            raise ValueError(f"omega must be 1D (128,) or 2D (n_blocks, 128), got {om_mx.shape}")

    if decoded_states is None:
        ds_b0_mx, ds_b1_mx = _get_ds_pair_mx(mx)
        ds_np_fallback: tuple[np.ndarray, np.ndarray] | None = None
        d_min = float(min(np.min(XORT3_DS_B0), np.min(XORT3_DS_B1)))
        d_max = float(max(np.max(XORT3_DS_B0), np.max(XORT3_DS_B1)))
    else:
        d0_np, d1_np = _resolve_ds_pair_np(
            (np.asarray(decoded_states[0]), np.asarray(decoded_states[1]))
            if isinstance(decoded_states, (tuple, list)) and len(decoded_states) == 2
            else np.asarray(decoded_states)
        )
        ds_b0_mx = mx.array(d0_np, dtype=mx.float32)  # guard: allow-fp32
        ds_b1_mx = mx.array(d1_np, dtype=mx.float32)  # guard: allow-fp32
        mx.eval(ds_b0_mx, ds_b1_mx)  # guard: allow-eval
        ds_np_fallback = (d0_np, d1_np)
        d_min = float(min(np.min(d0_np), np.min(d1_np)))
        d_max = float(max(np.max(d0_np), np.max(d1_np)))

    if not _metal_active(mx):
        w_np = np.asarray(w_mx.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
        om_np = (
            None
            if omega is None
            else np.asarray(om_mx.astype(mx.float32), dtype=np.float64)  # guard: allow-fp32
        )
        r_np, c_np, b_np = viterbi_encode_xort3_np(
            w_np,
            om_np,
            decoded_states=ds_np_fallback,
            normalize_omega=normalize_omega,
        )
        return (
            mx.array(r_np, dtype=mx.float32),  # guard: allow-fp32
            mx.array(c_np, dtype=mx.uint8),
            mx.array(b_np, dtype=mx.uint32),
        )

    if _validate_inputs:
        w_fin = mx.all(mx.isfinite(w_mx))
        if omega is not None:
            om_ok = mx.all(mx.isfinite(om_mx) & (om_mx >= 0.0))
            mx.eval(w_fin, om_ok)  # guard: allow-eval
            if not bool(w_fin.item()):
                raise ValueError("w_blocks must contain only finite values")
            if not bool(om_ok.item()):
                raise ValueError("omega / h_diag must contain only finite non-negative values")
        else:
            mx.eval(w_fin)  # guard: allow-eval
            if not bool(w_fin.item()):
                raise ValueError("w_blocks must contain only finite values")

    om_per_blk = 1 if om_mx.ndim == 2 else 0
    kern = _get_viterbi_kernel(mx)
    d_min_bits = _f32_to_u32_bits(d_min)
    d_max_bits = _f32_to_u32_bits(d_max)
    norm_flag = 1 if normalize_omega else 0

    om_1d = mx.contiguous(om_mx.astype(mx.float32)) if not om_per_blk else None  # guard: allow-fp32
    recons: list[Any] = []
    codes: list[Any] = []
    bnds: list[Any] = []

    for s0 in range(0, n_tot, eff_chunk):
        s1 = min(s0 + eff_chunk, n_tot)
        nb = s1 - s0
        wc = mx.contiguous(w_mx[s0:s1].astype(mx.float32))  # guard: allow-fp32
        omc = (
            mx.contiguous(om_mx[s0:s1].astype(mx.float32))  # guard: allow-fp32
            if om_per_blk
            else om_1d
        )
        params = _get_viterbi_u32_params(mx, nb, om_per_blk, norm_flag, d_min_bits, d_max_bits)
        r_c, c_c, b_c, _bp = kern(  # guard: allow-fp32
            inputs=[wc, omc, ds_b0_mx, ds_b1_mx, params],
            grid=(nb * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[
                (nb, XORT3_GROUP_SIZE),
                (nb, XORT3_GROUP_SIZE),
                (nb,),
                (nb, XORT3_GROUP_SIZE, 512),
            ],
            output_dtypes=[mx.float32, mx.uint8, mx.uint32, mx.uint8],
        )
        del _bp
        if s0 > 0 or s1 < n_tot:
            mx.eval(r_c, c_c, b_c)  # guard: allow-eval
        recons.append(r_c)
        codes.append(c_c)
        bnds.append(b_c)

    if len(recons) == 1:
        return recons[0], codes[0], bnds[0]
    return (
        mx.concatenate(recons, axis=0),
        mx.concatenate(codes, axis=0),
        mx.concatenate(bnds, axis=0),
    )


def _prepare_h_diag_blocks_np(
    h_diag: Any | None,
    *,
    orig_prefix: tuple[int, ...],
    k_dim: int,
    n_g128: int,
    dead_floor_frac: float = DEFAULT_XORT3_DEAD_FLOOR_FRAC,
) -> tuple[np.ndarray, np.ndarray]:
    """Build padded ``(n_rows, n_g128, 128)`` weights for Viterbi & scale opt (zero on pad cols).

    Mixed active+dead blocks floor dead valid channels (``h <= 1e-12``) to
    ``dead_floor_frac * mean_alive`` (``fs-ficg``) to prevent coupled Viterbi
    garbage-dumping into zero-weight channels while keeping pad cols at ``0.0``.
    """
    k_pad = n_g128 * XORT3_GROUP_SIZE
    n_rows = int(math.prod(orig_prefix))
    valid_mask = np.zeros((k_pad,), dtype=np.float64)
    valid_mask[:k_dim] = 1.0
    if isinstance(dead_floor_frac, bool):
        raise ValueError(f"dead_floor_frac must be finite and >= 0, got {dead_floor_frac}")
    df_dead = float(dead_floor_frac)
    if not math.isfinite(df_dead) or df_dead < 0.0:
        raise ValueError(f"dead_floor_frac must be finite and >= 0, got {dead_floor_frac}")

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
        elif (
            len(orig_prefix) == 2
            and h_np.ndim == 2
            and tuple(int(d) for d in h_np.shape) == (orig_prefix[0], k_dim)
        ):
            h_2d = np.repeat(h_np, orig_prefix[1], axis=0)
        elif tuple(int(d) for d in h_np.shape) == (*orig_prefix, k_dim):
            h_2d = h_np.reshape(n_rows, k_dim)
        else:
            raise ValueError(
                f"Incompatible h_diag shape {h_np.shape} for weight shape {(*orig_prefix, k_dim)}"
            )
        om_pad = np.zeros((n_rows, k_pad), dtype=np.float64)
        om_pad[:, :k_dim] = h_2d

    om_blk = om_pad.reshape(n_rows, n_g128, XORT3_GROUP_SIZE)
    valid_blk = valid_mask.reshape(1, n_g128, XORT3_GROUP_SIZE)
    valid_bool = valid_blk > 0.0
    valid_cnt = np.maximum(np.sum(valid_blk, axis=-1, keepdims=True), 1.0)
    alive_bool = valid_bool & (om_blk > XORT3_DEAD_CHANNEL_EPS)
    alive_cnt = np.sum(alive_bool, axis=-1, keepdims=True)
    has_alive = alive_cnt > 0
    if h_diag is not None and df_dead > 0.0:
        alive_sum = np.sum(np.where(alive_bool, om_blk, 0.0), axis=-1, keepdims=True)
        mean_alive = np.where(has_alive, alive_sum / np.maximum(alive_cnt, 1), 0.0)
        dead_valid = valid_bool & (~alive_bool) & has_alive
        om_blk = np.where(dead_valid, np.maximum(om_blk, df_dead * mean_alive), om_blk)
    blk_sum = np.sum(om_blk, axis=-1, keepdims=True)
    om_prob = np.where(has_alive, om_blk / np.maximum(blk_sum, 1e-300), valid_blk / valid_cnt)
    om_vit = np.where(has_alive, om_blk, valid_blk)
    return om_vit, om_prob


def _quantize_xort3_blocks(
    mx: Any,
    w_blks_f32: np.ndarray,
    om_blks_f64: np.ndarray,
    *,
    eff_alphas: tuple[float, ...],
    normalize_omega: bool,
    chunk_blocks: int,
    use_gpu: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Quantize ``(n_blocks, 128)`` blocks across ``eff_alphas`` -> ``(rec_f32, codes_u8, bnd_u32, sc_f16)``."""
    n_blocks = int(w_blks_f32.shape[0])
    wg_f64 = w_blks_f32.astype(np.float64)
    om_sum = np.sum(om_blks_f64, axis=-1, keepdims=True)
    om_prob = np.where(
        om_sum > 0.0, om_blks_f64 / np.maximum(om_sum, 1e-300), 1.0 / float(XORT3_GROUP_SIZE)
    )
    om_vit = np.where(om_sum > 0.0, om_blks_f64, 1.0)

    rms_w = np.sqrt(np.sum((wg_f64 * wg_f64) * om_prob, axis=-1, keepdims=True))
    rms_e = np.sqrt(np.mean(wg_f64 * wg_f64, axis=-1, keepdims=True))
    sc_rms = np.maximum(np.maximum(rms_w, 1e-4 * rms_e), 1e-12)

    if use_gpu:
        stripe_blocks = max(1, 16384 // max(1, len(eff_alphas)))
        rec_out = np.empty((n_blocks, XORT3_GROUP_SIZE), dtype=np.float32)
        cod_out = np.empty((n_blocks, XORT3_GROUP_SIZE), dtype=np.uint8)
        bnd_out = np.empty((n_blocks,), dtype=np.uint32)
        sc_out = np.empty((n_blocks,), dtype=np.float16)

        om_prob_f32 = np.ascontiguousarray(om_prob, dtype=np.float32)
        om_vit_f32 = np.ascontiguousarray(om_vit, dtype=np.float32)
        sc_rms_f32 = np.ascontiguousarray(sc_rms, dtype=np.float32)

        for b0 in range(0, n_blocks, stripe_blocks):
            b1 = min(b0 + stripe_blocks, n_blocks)
            w_mx = mx.array(w_blks_f32[b0:b1], dtype=mx.float32)  # guard: allow-fp32
            om_p_mx = mx.array(om_prob_f32[b0:b1], dtype=mx.float32)  # guard: allow-fp32
            om_v_mx = mx.array(om_vit_f32[b0:b1], dtype=mx.float32)  # guard: allow-fp32
            sc_rms_mx = mx.array(sc_rms_f32[b0:b1], dtype=mx.float32)  # guard: allow-fp32

            best_rec: Any | None = None
            best_cod: Any | None = None
            best_bnd: Any | None = None
            best_sc: Any | None = None
            best_err: Any | None = None

            for alpha in eff_alphas:
                sc0 = sc_rms_mx / (PAL32_RMS * float(alpha))
                wn = w_mx / sc0
                rn, co, bn = viterbi_encode_xort3_gpu(
                    wn,
                    om_v_mx,
                    normalize_omega=normalize_omega,
                    chunk_blocks=chunk_blocks,
                    _validate_inputs=False,
                )
                num = mx.sum(om_p_mx * w_mx * rn, axis=-1, keepdims=True)
                den = mx.sum(om_p_mx * rn * rn, axis=-1, keepdims=True)
                num_u = mx.sum(w_mx * rn, axis=-1, keepdims=True)
                den_u = mx.sum(rn * rn, axis=-1, keepdims=True)
                sc_w = num / mx.maximum(den, 1e-24)
                sc_u = mx.where(den_u > 1e-24, num_u / mx.maximum(den_u, 1e-24), 0.0)
                sc_opt = mx.where(den > 1e-24, sc_w, sc_u)
                sc_f16 = mx.clip(sc_opt, -65504.0, 65504.0).astype(mx.float16)
                rec = rn * sc_f16.astype(mx.float32)  # guard: allow-fp32
                diff = w_mx - rec
                err = mx.sum(om_p_mx * diff * diff, axis=-1)
                if best_rec is None:
                    best_rec = rec
                    best_cod = co
                    best_bnd = bn
                    best_sc = sc_f16.squeeze(-1)
                    best_err = err
                else:
                    better = err < best_err
                    better_2d = better[:, None]
                    best_rec = mx.where(better_2d, rec, best_rec)
                    best_cod = mx.where(better_2d, co, best_cod)
                    best_bnd = mx.where(better, bn, best_bnd)
                    best_sc = mx.where(better, sc_f16.squeeze(-1), best_sc)
                    best_err = mx.where(better, err, best_err)
                mx.eval(best_rec, best_cod, best_bnd, best_sc, best_err)  # guard: allow-eval

            assert best_rec is not None and best_cod is not None and best_bnd is not None and best_sc is not None
            rec_out[b0:b1] = np.asarray(best_rec, dtype=np.float32)
            cod_out[b0:b1] = np.asarray(best_cod, dtype=np.uint8)
            bnd_out[b0:b1] = np.asarray(best_bnd, dtype=np.uint32)
            sc_out[b0:b1] = np.asarray(best_sc, dtype=np.float16)
            del w_mx, om_p_mx, om_v_mx, sc_rms_mx, best_rec, best_cod, best_bnd, best_sc, best_err
            if b1 < n_blocks:
                mx.clear_cache()

        return rec_out, cod_out, bnd_out, sc_out

    # Pure-CPU FP64 path
    best_err_np: np.ndarray | None = None
    best_rec_np = np.zeros((n_blocks, XORT3_GROUP_SIZE), dtype=np.float32)
    best_cod_np = np.zeros((n_blocks, XORT3_GROUP_SIZE), dtype=np.uint8)
    best_bnd_np = np.zeros((n_blocks,), dtype=np.uint32)
    best_sc_np = np.zeros((n_blocks,), dtype=np.float16)

    for alpha in eff_alphas:
        sc0 = sc_rms / (PAL32_RMS * float(alpha))
        wn_f32 = (wg_f64 / sc0).astype(np.float32)
        rec_f32, cod_np, bnd_np = viterbi_encode_xort3_np(
            wn_f32,
            om_vit,
            normalize_omega=normalize_omega,
        )
        z_raw = rec_f32.astype(np.float64)
        num = np.sum((wg_f64 * z_raw) * om_prob, axis=-1)
        den = np.sum((z_raw * z_raw) * om_prob, axis=-1)
        sc_opt = np.where(den > 1e-24, num / np.maximum(den, 1e-24), 0.0)
        zero_den = (den <= 1e-24) & (np.sum(z_raw * z_raw, axis=-1) > 1e-24)
        if np.any(zero_den):
            den_u = np.sum(z_raw[zero_den] * z_raw[zero_den], axis=-1)
            num_u = np.sum(wg_f64[zero_den] * z_raw[zero_den], axis=-1)
            sc_opt[zero_den] = num_u / np.maximum(den_u, 1e-24)
        sc_f16 = np.clip(sc_opt, -65504.0, 65504.0).astype(np.float16)
        w_hat = z_raw * sc_f16.astype(np.float64)[:, None]

        if len(eff_alphas) == 1:
            best_rec_np = w_hat.astype(np.float32)
            best_cod_np = cod_np
            best_bnd_np = bnd_np
            best_sc_np = sc_f16
        else:
            diff = wg_f64 - w_hat
            err = np.sum((diff * diff) * om_prob, axis=-1)
            if best_err_np is None:
                best_err_np = err
                best_rec_np = w_hat.astype(np.float32)
                best_cod_np = cod_np.copy()
                best_bnd_np = bnd_np.copy()
                best_sc_np = sc_f16.copy()
            else:
                better = err < best_err_np
                if np.any(better):
                    best_err_np = np.where(better, err, best_err_np)
                    best_rec_np[better] = w_hat[better].astype(np.float32)
                    best_cod_np[better] = cod_np[better]
                    best_bnd_np[better] = bnd_np[better]
                    best_sc_np[better] = sc_f16[better]

    return best_rec_np, best_cod_np, best_bnd_np, best_sc_np


def _reverse_cholesky_f64(H_d: np.ndarray) -> np.ndarray:
    """Compute lower-triangular ``L_rev`` satisfying ``H_d = L_rev^T L_rev`` in a single pass."""
    H = np.asarray(H_d, dtype=np.float64)
    if H.ndim != 2 or H.shape[0] != H.shape[1]:
        raise ValueError(f"Expected square 2D Hessian (K, K), got shape {H.shape}")
    if H.shape[0] == 0:
        return np.empty((0, 0), dtype=np.float64)
    C = np.linalg.cholesky(np.ascontiguousarray(H[::-1, ::-1]))
    return np.ascontiguousarray(C.T[::-1, ::-1])


def _damp_hessian_f64(
    H_in: np.ndarray,
    *,
    damp_frac: float,
    reverse: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Symmetrize, decouple dead channels, alive-only ridge-damp, and factor ``H_d``.

    Dead channels (``diag(H) <= 1e-12``, ``fs-ficg`` Part C) are excluded from ``mean_d`` so they
    cannot dilute damping, decoupled from active rows/cols (zero off-diagonals) so LDLQ error
    feedback never dumps into them, and assigned ``diag[dead] = mean_alive`` prior to damping.
    All-dead Hessians return the exact isotropic identity factor. All damping floors and spectral
    jitter retries are strictly scale-relative (no fixed ``1e-6`` or ``1.0`` floor).

    Returns ``(H_d, factor, h_diag_eff)`` where ``factor`` is lower-triangular ``Lc_bwd``
    (``H_d = Lc_bwd Lc_bwd^T``) when ``reverse=False`` or lower-triangular ``L_rev``
    (``H_d = L_rev^T L_rev``) when ``reverse=True``.
    """
    if isinstance(damp_frac, bool):
        raise ValueError(f"damp_frac must be finite and >= 0, got {damp_frac!r}")
    df = float(damp_frac)
    if not math.isfinite(df) or df < 0.0:
        raise ValueError(f"damp_frac must be finite and >= 0, got {damp_frac!r}")
    H = np.asarray(H_in, dtype=np.float64)
    if H.ndim != 2 or H.shape[0] != H.shape[1]:
        raise ValueError(f"Expected square 2D Hessian (K, K), got shape {H.shape}")
    if not np.all(np.isfinite(H)):
        raise ValueError("Hessian H must contain only finite values")
    k_dim = int(H.shape[0])
    if k_dim == 0:
        return (
            np.empty((0, 0), dtype=np.float64),
            np.empty((0, 0), dtype=np.float64),
            np.empty((0,), dtype=np.float64),
        )
    H_d = np.array(H, dtype=np.float64, copy=True)  # freshly allocated; never mutates H_in
    H_d += H.T
    H_d *= 0.5
    diag = np.diag(H_d)
    alive = diag > XORT3_DEAD_CHANNEL_EPS
    if not bool(np.any(alive)):
        return (
            np.eye(k_dim, dtype=np.float64),
            np.eye(k_dim, dtype=np.float64),
            np.ones((k_dim,), dtype=np.float64),
        )
    mean_d = float(np.mean(diag[alive]))
    dead = ~alive
    if bool(np.any(dead)):
        H_d[dead, :] = 0.0
        H_d[:, dead] = 0.0
        H_d[dead, dead] = mean_d
    damp = max(df * mean_d, 1e-12 * mean_d, 1e-300)
    H_d[np.diag_indices(k_dim)] += damp

    def _factor(mat: np.ndarray) -> np.ndarray:
        return _reverse_cholesky_f64(mat) if reverse else np.linalg.cholesky(mat)

    try:
        factor = _factor(H_d)
    except np.linalg.LinAlgError:
        H_d[np.diag_indices(k_dim)] += 4.0 * damp
        try:
            factor = _factor(H_d)
        except np.linalg.LinAlgError:
            eig_min = float(np.min(np.linalg.eigvalsh(H_d)))
            scale_ref = max(abs(eig_min), float(np.max(np.abs(np.diag(H_d)))), mean_d, 1e-300)
            shift = max(-eig_min, 0.0) + max(damp, 1e-6 * scale_ref)
            factor_ok: np.ndarray | None = None
            for _ in range(8):
                H_try = H_d.copy()
                H_try[np.diag_indices(k_dim)] += shift
                try:
                    factor_ok = _factor(H_try)
                    H_d = H_try
                    break
                except np.linalg.LinAlgError:
                    shift *= 2.0
            if factor_ok is None:
                raise np.linalg.LinAlgError(
                    "Failed to Cholesky-factor damped Hessian after bounded jitter retries"
                )
            factor = factor_ok
    return H_d, factor, np.maximum(np.diag(H_d), 0.0)


def _cholesky_damped_f64(H_in: np.ndarray, *, damp_frac: float) -> tuple[np.ndarray, np.ndarray]:
    """Symmetrize, decouple dead channels, alive-only ridge-damp, and factor ``H = Lc Lc^T``."""
    _, Lc, h_diag_eff = _damp_hessian_f64(H_in, damp_frac=damp_frac)
    return Lc, h_diag_eff


def _prepare_ldlq_factors_f64(
    H_in: np.ndarray,
    *,
    damp_frac: float,
    direction: str,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray]:
    """Compute only the Cholesky factor(s) required for ``direction`` (``bwd``/``fwd``/``auto``)."""
    eff_dir = _validate_ldlq_direction(direction)
    if eff_dir == "bwd":
        _, lc_bwd, h_diag_eff = _damp_hessian_f64(H_in, damp_frac=damp_frac)
        return lc_bwd, None, h_diag_eff
    if eff_dir == "fwd":
        _, l_rev, h_diag_eff = _damp_hessian_f64(H_in, damp_frac=damp_frac, reverse=True)
        return None, l_rev, h_diag_eff
    h_d, lc_bwd, h_diag_eff = _damp_hessian_f64(H_in, damp_frac=damp_frac)
    try:
        l_rev = _reverse_cholesky_f64(h_d)
    except np.linalg.LinAlgError:
        lc_bwd = None  # free stale factor before reverse-Cholesky retry (W2-S3)
        k_dim = int(h_d.shape[0])
        scale_ref = max(float(np.max(np.abs(np.diag(h_d)))), 1e-300)
        shift = 1e-12 * scale_ref
        l_rev_ok: np.ndarray | None = None
        for _ in range(8):
            h_d[np.diag_indices(k_dim)] += shift
            try:
                l_rev_ok = _reverse_cholesky_f64(h_d)
                lc_bwd = np.linalg.cholesky(h_d)
                h_diag_eff = np.maximum(np.diag(h_d), 0.0)
                break
            except np.linalg.LinAlgError:
                l_rev_ok = None
                lc_bwd = None
                shift *= 10.0
        if l_rev_ok is None:
            raise np.linalg.LinAlgError(
                "Failed to reverse-Cholesky-factor damped Hessian after bounded jitter retries"
            )
        l_rev = l_rev_ok
    return lc_bwd, l_rev, h_diag_eff


def select_ldlq_direction_f64(
    w_2d: np.ndarray,
    Lc_bwd: np.ndarray,
    L_rev: np.ndarray,
    block_size: int = XORT3_GROUP_SIZE,
) -> tuple[str, float, float]:
    """Select 0-byte 2-way ``min(J_fwd, J_bwd)`` Block-LDLQ direction in FP64.

    Computes ``J_dir = sum_b tr(S_b^dir) * mean_{j in b}(mean_i(W[i, j]^2))`` using explicit
    ``s0:s1`` slicing (supporting non-multiple ``K % block_size != 0`` tails). Ties break
    deterministically to ``"bwd"`` (``"fwd" if j_fwd < j_bwd else "bwd"``).

    Returns ``(direction, j_fwd, j_bwd)``.
    """
    bs = _validate_positive_int(block_size, "block_size")
    w_arr = np.asarray(w_2d)
    if w_arr.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix (N, K), got shape {w_arr.shape}")
    n_rows, k_dim = int(w_arr.shape[0]), int(w_arr.shape[1])
    lc = np.asarray(Lc_bwd, dtype=np.float64)
    lr = np.asarray(L_rev, dtype=np.float64)
    if lc.shape != (k_dim, k_dim):
        raise ValueError(f"Expected Lc_bwd shape {(k_dim, k_dim)}, got {lc.shape}")
    if lr.shape != (k_dim, k_dim):
        raise ValueError(f"Expected L_rev shape {(k_dim, k_dim)}, got {lr.shape}")
    if n_rows == 0 or k_dim == 0:
        return "bwd", 0.0, 0.0

    # Chunk rows in FP64 so large (N, K) projections avoid an extra full-matrix copy.
    col_sum_sq = np.zeros((k_dim,), dtype=np.float64)
    row_chunk = 1024
    for r0 in range(0, n_rows, row_chunk):
        blk = np.asarray(w_arr[r0 : min(r0 + row_chunk, n_rows)], dtype=np.float64)
        col_sum_sq += np.sum(blk * blk, axis=0)
    col_var = col_sum_sq / float(n_rows)
    if not bool(np.all(np.isfinite(col_var))):
        raise ValueError("Weight matrix must contain only finite values")

    j_bwd = 0.0
    j_fwd = 0.0
    for s0 in range(0, k_dim, bs):
        s1 = min(s0 + bs, k_dim)
        blk_var = float(np.mean(col_var[s0:s1]))
        lc_b = lc[s0:s1, s0:s1]
        lr_b = lr[s0:s1, s0:s1]
        # sum(diag(L_bb L_bb^T)) == sum(L_bb^2) == sum(diag(L_rev_bb^T L_rev_bb)) == sum(L_rev_bb^2).
        j_bwd += float(np.sum(lc_b * lc_b)) * blk_var
        j_fwd += float(np.sum(lr_b * lr_b)) * blk_var
    if not (math.isfinite(j_bwd) and math.isfinite(j_fwd)):
        raise ValueError("Cholesky factors must contain only finite values")
    return ("fwd" if j_fwd < j_bwd else "bwd"), j_fwd, j_bwd


def _select_ldlq_factor_f64(
    w_2d: np.ndarray,
    lc_bwd: np.ndarray | None,
    l_rev: np.ndarray | None,
    *,
    direction: str,
    block_size: int = XORT3_GROUP_SIZE,
) -> tuple[str, np.ndarray]:
    eff_dir = _validate_ldlq_direction(direction)
    if eff_dir == "bwd":
        if lc_bwd is None:
            raise ValueError("Backward Cholesky factor Lc_bwd is required for ldlq_direction='bwd'")
        return "bwd", lc_bwd
    if eff_dir == "fwd":
        if l_rev is None:
            raise ValueError("Reverse Cholesky factor L_rev is required for ldlq_direction='fwd'")
        return "fwd", l_rev
    if lc_bwd is None or l_rev is None:
        raise ValueError(
            "Both Lc_bwd and L_rev Cholesky factors are required for ldlq_direction='auto'"
        )
    chosen, _, _ = select_ldlq_direction_f64(w_2d, lc_bwd, l_rev, block_size)
    return chosen, (l_rev if chosen == "fwd" else lc_bwd)


def _ldlq_block_target_and_diag_f64(
    W: np.ndarray,
    W_rec: np.ndarray,
    factor: np.ndarray,
    s0: int,
    s1: int,
    *,
    is_fwd: bool,
    has_prev: bool,
    compute_diag: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Compute compensated target block and optional exact Schur-complement diagonal."""
    Lbb = factor[s0:s1, s0:s1]
    if is_fwd:
        h_eff_diag = np.sum(Lbb * Lbb, axis=0) if compute_diag else None
        if has_prev:
            err_prev = W[:, :s0] - W_rec[:, :s0]
            rhs = err_prev @ factor[s0:s1, :s0].T
            delta = np.linalg.solve(Lbb, rhs.T).T
            return W[:, s0:s1] + delta, h_eff_diag
        return W[:, s0:s1], h_eff_diag
    # Exact block-diagonal Hessian diag(D_b) = diag(L_jj L_jj^T) = sum(L_jj^2, axis=1).
    # NEVER use blind column 1/d_i^2 weighting.
    h_eff_diag = np.sum(Lbb * Lbb, axis=1) if compute_diag else None
    if has_prev:
        err_hi = W[:, s1:] - W_rec[:, s1:]
        rhs = err_hi @ factor[s1:, s0:s1]
        delta = np.linalg.solve(Lbb.T, rhs.T).T
        return W[:, s0:s1] + delta, h_eff_diag
    return W[:, s0:s1], h_eff_diag


def _block_ldlq_128_encode_2d(
    mx: Any,
    w_2d_f32: np.ndarray,
    H_2d: np.ndarray | None,
    *,
    damp_frac: float,
    dead_floor_frac: float = DEFAULT_XORT3_LDLQ_DEAD_FLOOR_FRAC,
    dead_mask: np.ndarray | None = None,
    eff_alphas: tuple[float, ...],
    normalize_omega: bool,
    chunk_blocks: int,
    use_gpu: bool,
    ldlq_direction: str = DEFAULT_XORT3_LDLQ_DIRECTION,
    precomputed_factors: tuple[np.ndarray | None, np.ndarray | None, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run Block-LDLQ(128) Cholesky error feedback on 2D ``(N, K)`` -> ``(codes, bnd, sc, w_rec, h_diag_eff)``."""
    eff_dir = _validate_ldlq_direction(ldlq_direction)
    W = np.asarray(w_2d_f32, dtype=np.float64)
    n_rows, k_dim = W.shape
    n_g128 = (k_dim + XORT3_GROUP_SIZE - 1) // XORT3_GROUP_SIZE
    if isinstance(dead_floor_frac, bool):
        raise ValueError(f"dead_floor_frac must be finite and >= 0, got {dead_floor_frac!r}")
    df_dead = float(dead_floor_frac)
    if not math.isfinite(df_dead) or df_dead < 0.0:
        raise ValueError(f"dead_floor_frac must be finite and >= 0, got {dead_floor_frac!r}")
    eff_dead_mask = dead_mask
    if eff_dead_mask is None and H_2d is not None:
        eff_dead_mask = np.asarray(np.diag(H_2d), dtype=np.float64) <= XORT3_DEAD_CHANNEL_EPS
    has_dead = eff_dead_mask is not None and bool(np.any(eff_dead_mask))

    if precomputed_factors is None:
        if H_2d is None:
            raise ValueError("H_2d must be provided when precomputed_factors is None")
        lc_bwd, l_rev, h_diag_eff = _prepare_ldlq_factors_f64(
            H_2d, damp_frac=damp_frac, direction=eff_dir
        )
    else:
        lc_bwd, l_rev, h_diag_eff = precomputed_factors
        if lc_bwd is not None and lc_bwd.shape != (k_dim, k_dim):
            raise ValueError(f"Expected Lc_bwd shape {(k_dim, k_dim)}, got {lc_bwd.shape}")
        if l_rev is not None and l_rev.shape != (k_dim, k_dim):
            raise ValueError(f"Expected L_rev shape {(k_dim, k_dim)}, got {l_rev.shape}")
        if h_diag_eff.shape != (k_dim,):
            raise ValueError(f"Expected h_diag_eff shape {(k_dim,)}, got {h_diag_eff.shape}")

    chosen_dir, factor = _select_ldlq_factor_f64(
        W, lc_bwd, l_rev, direction=eff_dir, block_size=XORT3_GROUP_SIZE
    )
    lc_bwd = None
    l_rev = None

    codes_all = np.zeros((n_rows, n_g128, XORT3_GROUP_SIZE), dtype=np.uint8)
    bnd_all = np.zeros((n_rows, n_g128), dtype=np.uint32)
    sc_all = np.zeros((n_rows, n_g128), dtype=np.float16)
    W_rec = np.zeros((n_rows, k_dim), dtype=np.float64)

    is_fwd = chosen_dir == "fwd"
    block_iter = range(n_g128) if is_fwd else range(n_g128 - 1, -1, -1)
    for jb in block_iter:
        s0 = jb * XORT3_GROUP_SIZE
        s1 = min((jb + 1) * XORT3_GROUP_SIZE, k_dim)
        blk_len = s1 - s0
        has_prev = (jb > 0) if is_fwd else (jb < n_g128 - 1)

        tgt, h_eff_diag = _ldlq_block_target_and_diag_f64(
            W, W_rec, factor, s0, s1, is_fwd=is_fwd, has_prev=has_prev, compute_diag=True
        )
        assert h_eff_diag is not None
        if has_dead and eff_dead_mask is not None:
            dead_local = eff_dead_mask[s0:s1]
            if bool(np.any(dead_local)):
                alive_local = ~dead_local
                if bool(np.any(alive_local)):
                    h_eff_diag = h_eff_diag.copy()
                    h_eff_diag[dead_local] = df_dead * float(np.mean(h_eff_diag[alive_local]))
                else:
                    h_eff_diag = np.ones((blk_len,), dtype=np.float64)

        if blk_len == XORT3_GROUP_SIZE:
            tgt_pad = np.ascontiguousarray(tgt, dtype=np.float32)
            om_pad = np.broadcast_to(h_eff_diag[None, :], (n_rows, XORT3_GROUP_SIZE)).copy()
        else:
            tgt_pad = np.zeros((n_rows, XORT3_GROUP_SIZE), dtype=np.float32)
            tgt_pad[:, :blk_len] = tgt.astype(np.float32)
            om_pad = np.zeros((n_rows, XORT3_GROUP_SIZE), dtype=np.float64)
            om_pad[:, :blk_len] = h_eff_diag[None, :]

        rec_b, cod_b, bnd_b, sc_b = _quantize_xort3_blocks(
            mx,
            tgt_pad,
            om_pad,
            eff_alphas=eff_alphas,
            normalize_omega=normalize_omega,
            chunk_blocks=chunk_blocks,
            use_gpu=use_gpu,
        )
        codes_all[:, jb, :] = cod_b
        bnd_all[:, jb] = bnd_b
        sc_all[:, jb] = sc_b
        W_rec[:, s0:s1] = rec_b[:, :blk_len].astype(np.float64)
        if use_gpu:
            mx.clear_cache()

    return codes_all, bnd_all, sc_all, W_rec, h_diag_eff


def quantize_xort3_weights(
    weight: Any,
    *,
    H: Any | None = None,
    h_diag: Any | None = None,
    damp_frac: float = DEFAULT_XORT3_LDLQ_DAMP_FRAC,
    n_alpha: int = 2,
    alpha_grid: tuple[float, ...] | None = None,
    normalize_omega: bool = True,
    chunk_blocks: int = 2048,
    return_stats: bool = False,
    dead_floor_frac: float | None = None,
    ldlq_direction: str = DEFAULT_XORT3_LDLQ_DIRECTION,
) -> tuple[Any, Any] | tuple[Any, Any, Xort3QuantStats]:
    """Quantize 2D ``(N, K)`` or 3D ``(E, N, K)`` weights into ``3.250 bpw`` ``xort3_g128``.

    Supports:
      - Unweighted (`H=None, h_diag=None`), diagonal curvature (`h_diag`), and full-rank
        `Block-LDLQ(128)` Cholesky error feedback (`H` of shape `(K, K)` or `(E, K, K)`).
      - `Block-LDLQ(128)` uses `diag(L_jj L_jj^T) = diag(D_b)` Viterbi branch weights (never
        blind column `1/d_i^2`), alive-only ridge damping `damp_frac * mean_d` (default `0.05`,
        excluding dead `H_ii <= 1e-12`), and per-block Schur-complement dead-channel scaling
        (`dead_floor_frac`, defaulting to `1.0` for `H` and `0.10` for diagonal `h_diag`).
      - `ldlq_direction` defaults to `DEFAULT_XORT3_LDLQ_DIRECTION` (`"auto"`), choosing the
        lower-trace direction from 0-byte 2-way `min(J_fwd, J_bwd)` Reverse-Cholesky Schur
        scoring per 2D matrix / expert (ties break to `"bwd"`). Explicit `"bwd"` (bit-identical
        to the legacy backward sweep) and `"fwd"` overrides remain supported.
      - `n_alpha=1` (`(0.80,)`) or `n_alpha=2` (`(0.72, 0.90)`) refinement (or custom `alpha_grid`).
      - Non-aligned `K % 128 != 0` via zero-weighted tail padding.
      - Clean CPU fallback when `FAST_SILICON_CPU_ONLY=1` or running on CPU device.
    """
    t0 = time.perf_counter()
    mx = _import_mlx()

    if H is not None and h_diag is not None:
        raise ValueError("Pass at most one of H (Block-LDLQ) or h_diag (diagonal curvature)")
    eff_ldlq_dir = _validate_ldlq_direction(ldlq_direction)

    if isinstance(damp_frac, bool):
        raise ValueError(f"damp_frac must be finite and >= 0, got {damp_frac}")
    df = float(damp_frac)
    if not math.isfinite(df) or df < 0.0:
        raise ValueError(f"damp_frac must be finite and >= 0, got {damp_frac}")
    if dead_floor_frac is None:
        df_dead = DEFAULT_XORT3_LDLQ_DEAD_FLOOR_FRAC if H is not None else DEFAULT_XORT3_DEAD_FLOOR_FRAC
    else:
        if isinstance(dead_floor_frac, bool):
            raise ValueError(f"dead_floor_frac must be finite and >= 0, got {dead_floor_frac}")
        df_dead = float(dead_floor_frac)
        if not math.isfinite(df_dead) or df_dead < 0.0:
            raise ValueError(f"dead_floor_frac must be finite and >= 0, got {dead_floor_frac}")
    eff_chunk = _validate_positive_int(chunk_blocks, "chunk_blocks")

    if alpha_grid is not None:
        if len(alpha_grid) == 0:
            raise ValueError("alpha_grid must be non-empty")
        eff_alphas = tuple(float(a) for a in alpha_grid)
        if any((not math.isfinite(a)) or a <= 0.0 for a in eff_alphas):
            raise ValueError(f"alpha_grid values must be finite and > 0, got {eff_alphas}")
    else:
        na = _validate_positive_int(n_alpha, "n_alpha")
        if na == 1:
            eff_alphas = DEFAULT_XORT3_ALPHA_GRID_1A
        elif na == 2:
            eff_alphas = DEFAULT_XORT3_ALPHA_GRID_2A
        else:
            eff_alphas = tuple(float(a) for a in np.linspace(0.68, 0.96, na))

    w_np = (
        np.asarray(weight.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
        if isinstance(weight, mx.array)
        else np.asarray(weight, dtype=np.float32)
    )
    if w_np.ndim not in (2, 3):
        raise ValueError(
            f"Expected 2D (N, K) or 3D (E, N, K) weight tensor, got shape {w_np.shape}"
        )
    if not np.all(np.isfinite(w_np)):
        raise ValueError("Weight tensor must contain only finite values")

    orig_prefix = tuple(int(d) for d in w_np.shape[:-1])
    k_dim = _validate_positive_int(int(w_np.shape[-1]), "K")
    n_g128 = (k_dim + XORT3_GROUP_SIZE - 1) // XORT3_GROUP_SIZE
    k_pad = n_g128 * XORT3_GROUP_SIZE
    n_rows = int(math.prod(orig_prefix))
    used_ldlq = H is not None

    if n_rows == 0:
        p_empty = mx.zeros((*orig_prefix, n_g128 * XORT3_G128_PACKED_WORDS), dtype=mx.uint32)
        m_empty = mx.zeros((*orig_prefix, n_g128), dtype=mx.uint32)
        if not return_stats:
            return p_empty, m_empty
        return (
            p_empty,
            m_empty,
            Xort3QuantStats(
                0.0, 0.0, XORT3_G128_BPW, XORT3_L, len(eff_alphas), used_ldlq, df, 0.0, 0
            ),
        )

    use_gpu = _metal_active(mx)

    stat_ldlq_dir = "none"
    stat_ldlq_fwd_frac = 0.0

    if H is not None:
        H_np = (
            np.asarray(H.astype(mx.float32), dtype=np.float64)  # guard: allow-fp32
            if isinstance(H, mx.array)
            else np.asarray(H, dtype=np.float64)
        )
        if w_np.ndim == 2:
            if H_np.shape != (k_dim, k_dim):
                raise ValueError(f"Expected H shape {(k_dim, k_dim)} for 2D weight, got {H_np.shape}")
            dm_2d = np.asarray(np.diag(H_np), dtype=np.float64) <= XORT3_DEAD_CHANNEL_EPS
            lc_bwd, l_rev, h_diag_pre = _prepare_ldlq_factors_f64(
                H_np, damp_frac=df, direction=eff_ldlq_dir
            )
            del H_np
            chosen_dir, factor = _select_ldlq_factor_f64(
                w_np, lc_bwd, l_rev, direction=eff_ldlq_dir, block_size=XORT3_GROUP_SIZE
            )
            del lc_bwd, l_rev
            pre = (None, factor, h_diag_pre) if chosen_dir == "fwd" else (factor, None, h_diag_pre)
            del factor
            codes_all, bnd_all, sc_all, w_hat_2d, h_diag_stat = _block_ldlq_128_encode_2d(
                mx,
                w_np,
                None,
                damp_frac=df,
                dead_floor_frac=df_dead,
                dead_mask=dm_2d,
                eff_alphas=eff_alphas,
                normalize_omega=normalize_omega,
                chunk_blocks=eff_chunk,
                use_gpu=use_gpu,
                ldlq_direction=chosen_dir,
                precomputed_factors=pre,
            )
            del pre
            packed_np, meta_np = pack_xort3_g128_np(codes_all, bnd_all, sc_all)
            om_stat = np.broadcast_to(h_diag_stat[None, :], (n_rows, k_dim))
            stat_ldlq_dir = chosen_dir
            stat_ldlq_fwd_frac = 1.0 if chosen_dir == "fwd" else 0.0
        else:
            e_dim, n_dim = orig_prefix
            if H_np.shape == (k_dim, k_dim):
                # Hoist shared 2D Hessian factorization outside the expert loop; select direction per expert.
                shared_dm: np.ndarray | None = (
                    np.asarray(np.diag(H_np), dtype=np.float64) <= XORT3_DEAD_CHANNEL_EPS
                )
                shared_factors: tuple[np.ndarray | None, np.ndarray | None, np.ndarray] | None = (
                    _prepare_ldlq_factors_f64(H_np, damp_frac=df, direction=eff_ldlq_dir)
                )
                h_per_expert: np.ndarray | None = None
            elif H_np.shape == (e_dim, k_dim, k_dim):
                shared_dm = None
                shared_factors = None
                h_per_expert = H_np
            else:
                raise ValueError(
                    f"Expected H shape {(k_dim, k_dim)} or {(e_dim, k_dim, k_dim)} for 3D weight, got {H_np.shape}"
                )
            del H_np
            codes_e = np.empty((e_dim, n_dim, n_g128, XORT3_GROUP_SIZE), dtype=np.uint8)
            bnd_e = np.empty((e_dim, n_dim, n_g128), dtype=np.uint32)
            sc_e = np.empty((e_dim, n_dim, n_g128), dtype=np.float16)
            w_hat_parts: list[np.ndarray] = []
            om_stat_parts: list[np.ndarray] = []
            n_fwd = 0
            for e in range(e_dim):
                if shared_factors is not None:
                    lc_e, lr_e, hd_pre = shared_factors
                    if e == e_dim - 1:
                        shared_factors = None  # release losing factor before final expert's Viterbi
                    chosen_e, factor_e = _select_ldlq_factor_f64(
                        w_np[e], lc_e, lr_e, direction=eff_ldlq_dir, block_size=XORT3_GROUP_SIZE
                    )
                    dm_e = shared_dm
                else:
                    assert h_per_expert is not None
                    dm_e = np.asarray(np.diag(h_per_expert[e]), dtype=np.float64) <= XORT3_DEAD_CHANNEL_EPS
                    lc_e, lr_e, hd_pre = _prepare_ldlq_factors_f64(
                        h_per_expert[e], damp_frac=df, direction=eff_ldlq_dir
                    )
                    chosen_e, factor_e = _select_ldlq_factor_f64(
                        w_np[e], lc_e, lr_e, direction=eff_ldlq_dir, block_size=XORT3_GROUP_SIZE
                    )
                del lc_e, lr_e
                pre_e = (
                    (None, factor_e, hd_pre) if chosen_e == "fwd" else (factor_e, None, hd_pre)
                )
                del factor_e
                if chosen_e == "fwd":
                    n_fwd += 1
                c_e, b_e, s_e, wr_e, hd_e = _block_ldlq_128_encode_2d(
                    mx,
                    w_np[e],
                    None,
                    damp_frac=df,
                    dead_floor_frac=df_dead,
                    dead_mask=dm_e,
                    eff_alphas=eff_alphas,
                    normalize_omega=normalize_omega,
                    chunk_blocks=eff_chunk,
                    use_gpu=use_gpu,
                    ldlq_direction=chosen_e,
                    precomputed_factors=pre_e,
                )
                del pre_e
                codes_e[e] = c_e
                bnd_e[e] = b_e
                sc_e[e] = s_e
                w_hat_parts.append(wr_e)
                om_stat_parts.append(np.broadcast_to(hd_e[None, :], (n_dim, k_dim)))
            del shared_factors, h_per_expert
            packed_np, meta_np = pack_xort3_g128_np(codes_e, bnd_e, sc_e)
            w_hat_2d = np.concatenate(w_hat_parts, axis=0)
            om_stat = np.concatenate(om_stat_parts, axis=0)
            stat_ldlq_fwd_frac = float(n_fwd) / float(e_dim)
            stat_ldlq_dir = "fwd" if n_fwd == e_dim else ("bwd" if n_fwd == 0 else "mixed")
    else:
        w_2d = w_np.reshape(n_rows, k_dim)
        if k_pad == k_dim:
            w_pad = w_2d
        else:
            w_pad = np.zeros((n_rows, k_pad), dtype=np.float32)
            w_pad[:, :k_dim] = w_2d

        h_diag_np = (
            None
            if h_diag is None
            else (
                np.asarray(h_diag.astype(mx.float32), dtype=np.float64)  # guard: allow-fp32
                if isinstance(h_diag, mx.array)
                else np.asarray(h_diag, dtype=np.float64)
            )
        )
        om_vit_blk, _ = _prepare_h_diag_blocks_np(
            h_diag_np,
            orig_prefix=orig_prefix,
            k_dim=k_dim,
            n_g128=n_g128,
            dead_floor_frac=df_dead,
        )
        n_blocks = n_rows * n_g128
        rec_b, cod_b, bnd_b, sc_b = _quantize_xort3_blocks(
            mx,
            np.ascontiguousarray(w_pad.reshape(n_blocks, XORT3_GROUP_SIZE), dtype=np.float32),
            om_vit_blk.reshape(n_blocks, XORT3_GROUP_SIZE),
            eff_alphas=eff_alphas,
            normalize_omega=normalize_omega,
            chunk_blocks=eff_chunk,
            use_gpu=use_gpu,
        )
        packed_np, meta_np = pack_xort3_g128_np(
            cod_b.reshape(*orig_prefix, n_g128, XORT3_GROUP_SIZE),
            bnd_b.reshape(*orig_prefix, n_g128),
            sc_b.reshape(*orig_prefix, n_g128),
        )
        w_hat_2d = rec_b.astype(np.float64).reshape(n_rows, k_pad)[:, :k_dim]
        om_stat = om_vit_blk.reshape(n_rows, k_pad)[:, :k_dim]

    packed_mx = mx.array(packed_np, dtype=mx.uint32)
    meta_mx = mx.array(meta_np, dtype=mx.uint32)
    if not return_stats:
        return packed_mx, meta_mx

    w_ref_f64 = w_np.reshape(n_rows, k_dim).astype(np.float64)
    dw = w_ref_f64 - w_hat_2d
    sig = float(np.sum(w_ref_f64 * w_ref_f64))
    err_s = float(np.sum(dw * dw))
    sqnr_db = 10.0 * math.log10(sig / max(err_s, 1e-30)) if sig > 0.0 else 0.0

    sig_w = float(np.sum((w_ref_f64 * w_ref_f64) * om_stat))
    err_w = float(np.sum((dw * dw) * om_stat))
    w_sqnr_db = 10.0 * math.log10(sig_w / max(err_w, 1e-30)) if sig_w > 0.0 else sqnr_db

    stats = Xort3QuantStats(
        sqnr_db=round(sqnr_db, 4),
        weighted_sqnr_db=round(w_sqnr_db, 4),
        effective_bpw=XORT3_G128_BPW,
        L=XORT3_L,
        n_alpha=len(eff_alphas),
        used_ldlq=used_ldlq,
        damp_frac=df,
        elapsed_s=round(time.perf_counter() - t0, 4),
        total_weights=int(n_rows * k_dim),
        ldlq_direction=stat_ldlq_dir,
        ldlq_fwd_frac=stat_ldlq_fwd_frac,
    )
    return packed_mx, meta_mx, stats


__all__ = [
    "DEFAULT_XORT3_ALPHA_GRID_1A",
    "DEFAULT_XORT3_ALPHA_GRID_2A",
    "DEFAULT_XORT3_DEAD_FLOOR_FRAC",
    "DEFAULT_XORT3_LDLQ_DAMP_FRAC",
    "DEFAULT_XORT3_LDLQ_DEAD_FLOOR_FRAC",
    "DEFAULT_XORT3_LDLQ_DIRECTION",
    "DEFAULT_XORT3_PREFILL_DEQUANT_MIN_M",
    "PAL32_RMS",
    "PAL32_SORTED_FP5_WIDE11",
    "PAL32_SP",
    "VALID_LDLQ_DIRECTIONS",
    "XORT3_ALL_IDX16",
    "XORT3_ALL_IDX32",
    "XORT3_BND_MASK",
    "XORT3_CODEC_TAG",
    "XORT3_DS4096",
    "XORT3_DS_B0",
    "XORT3_DS_B1",
    "XORT3_G128_B2_WORDS",
    "XORT3_G128_BPW",
    "XORT3_G128_BYTES_PER_GROUP",
    "XORT3_G128_C01_WORDS",
    "XORT3_G128_FORMAT_ID",
    "XORT3_G128_FORMAT_VERSION",
    "XORT3_G128_META_WORDS",
    "XORT3_G128_PACKED_WORDS",
    "XORT3_GROUP_SIZE",
    "XORT3_L",
    "XORT3_NUM_STATES",
    "XORT3_NUM_TRANSITIONS",
    "Xort3QuantStats",
    "build_pal1024_h2_np",
    "build_pal32_sp",
    "dequantize_xort3_g128_np",
    "dequantize_xort3_metal",
    "pack_xort3_g128_np",
    "qmm_xort3",
    "quantize_xort3_weights",
    "select_ldlq_direction_f64",
    "unpack_xort3_g128_np",
    "validate_xort3_g128_tensors",
    "viterbi_encode_xort3_gpu",
    "viterbi_encode_xort3_np",
    "xort3_g128_metadata",
    "xort3_scalar_idx32",
]
