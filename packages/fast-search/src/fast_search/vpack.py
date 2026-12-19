"""Production `.vpack v3` compressed-domain retrieval codecs (`gw1b_fwht`, `pq4d_c16`, `e8_2b`, `l5_r4`, dense-only `e8q_c4`).

Dependency-light (`numpy` + lazy `mlx`) implementation of compressed-domain Dense and
multi-vector `MaxSim` retrieval across Apple Silicon Metal GPU and portable NumPy CPU:

  1. Exact 2-pass block-128 randomized orthogonal FWHT (`fwht128x2`) for ANY `D % 128 == 0`
     (`384`, `512`, `768`, `1024`, ...), with zero zero-padding overhead.
  2. Two-sided Sabin-Gray DC-mean centering (`d' = d - mu`, `q' = q - mu`) via the exact
     unit-sphere identity:
         <q, d> = (1 - 0.5 * ||q - mu||^2) - 0.5 * ||d - mu||^2 + <q - mu, d - mu>
  3. Four backward-compatible `.vpack v3` codecs (`schemaVersion = "3"`, magic `RFVP0001`):
     - `gw1b_fwht`: `~15.7x` vs FP16, Goemans-Williamson 1-bit `XOR+popcount` + register-resident
       `uint4` broadcast `MaxSim` kernel (`0 B` TG SRAM, `metal::fast::cos`, zero `D=1024` cliff).
     - `pq4d_c16`: `~16.0x` vs FP16, Homomorphic 4D-PQ `C=16` (`256 B` shared codebook, TG SRAM
       L2-folded ADC LUT `T[G, 16]`, zero multiplies in inner loop, Dense + `MaxSim`).
     - `e8_2b`: `~7.9x` vs FP16, `0 B` codebook Conway-Sloane algebraic `E8-2.0b` pure-register
       lattice decode (`Dense` + `MaxSim`).
     - `l5_r4`: `~5.7x` vs FP16 (`~2.9x` smaller than `INT8`, `136 / 180 / 356 B` for
       `384 / 512 / 1024D`), 32D `L_5` Zador-breaking lattice (`R=4`, `2.75 bpw` payload =
       `11 uint32 / 128D` SoA with zero cross-word fields + separate FP16 `(scale, bias)` +
       6-bit per-64D log-ratio sub-gain), delivering `+7.4 to +9.8 pp` Raw Stage-1 `R@10` over
       `e8_2b` with zero-barrier Metal decode (`B_sep(reg)` / `A_once`) and fused `B2_4x2`/`B2_1x1`
       Metal encoding (`28.6x` faster than `e8_2b` CPU).
"""

from __future__ import annotations

import atexit
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
from itertools import combinations as combinations
import json
import threading
import weakref
import math
import mmap
import os
import re
from pathlib import Path
import struct
import tempfile
from typing import Any, Literal
import numpy as np
from fast_search.backends import cpu as _cpu_kernels
from fast_search.profiles import DEFAULT_DENSE_RERANK_TOP_R, DEFAULT_MAXSIM_RERANK_TOP_R, DEFAULT_VPACK_CODEC
from fast_search.backends.cpu import (
    CpuBackendMode as CpuBackendMode,
    e8_2b_maxsim_search_topk_fastscan,
    e8_2b_score_dense_fastscan as e8_2b_score_dense_fastscan,
    e8_2b_score_maxsim_fastscan,
    e8_2b_topk_dense_fastscan,
    exact_topk_rows,
    fp16_maxsim_rerank_candidates_fast,
    gw1b_1bq_maxsim_search_topk_fast,
    gw1b_1bq_score_dense as gw1b_1bq_score_dense,
    gw1b_1bq_score_maxsim_fast,
    gw1b_1bq_topk_dense,
    gw1b_4bq_maxsim_search_topk_fast,
    gw1b_4bq_score_dense_fast,
    gw1b_4bq_score_maxsim_fast,
    gw1b_4bq_topk_dense_fast,
    l5_r4_maxsim_search_topk_fastscan,
    l5_r4_score_dense_fastscan as l5_r4_score_dense_fastscan,
    l5_r4_score_maxsim_fastscan,
    l5_r4_topk_dense_fastscan,
    pack_pq4d_c16_fastscan_blocks,
    pq4d_c16_maxsim_search_topk_fastscan,
    pq4d_c16_score_dense_fastscan,
    pq4d_c16_score_maxsim_fastscan,
    pq4d_c16_topk_dense_fastscan,
    rabitq_siftmax_maxsim_topk_fast,
    rerank_dense_fp16_candidates_fast,
)
from fast_search.index import (
    EMB2_Q512_QR_VECTOR_SPACE,
    L5_R4_DEFAULT_COMPAND_MODE,
    VALID_VECTOR_SPACES,
    VectorSpace,
    _fn_accepts_kwarg,
    _resolve_allow_filter,
    _safe_madvise,
    pack_allow_bitset,
    validate_vector_space,
    validate_vector_space_match,
)

# Keep codec helpers importable from their original module.
from fast_search.codecs.common import (  # noqa: F401
    DCNegAgg,
    DEFAULT_FWHT_SEED,
    QUANT_MODE_ECSQ_4B,
    QUANT_MODE_NAMES,
    QUANT_MODE_NTQ_4B,
    QUANT_MODE_OSQ_UNIFORM,
    QueryConeProjMode,
    ROT_MODE_FUSED_PCA_ROT,
    ROT_MODE_FWHT128X2,
    ROT_MODE_H12_PALEY_FWHT,
    ROT_MODE_NAMES,
    ROT_MODE_Q3_FWHT,
    ROT_MODE_RESERVED_RHT128,
    VALID_QUANT_MODES,
    VALID_QUERY_CONE_PROJ_MODES,
    VALID_ROT_MODES,
    VPackV3Codec,
    VALID_VPACK_V3_CODECS,
    _MAXSIM_METAL_SCRATCH_CAP_BYTES,
    _METAL_COMMON_HEADER,
    _MISSING_VIDX,
    _cached_fwht_signs,
    _cached_sgha_signs,
    _cpu_only_env,
    _FWHT_BUILD_ROWS,
    _fwht128_np,
    _h128_blocks_np,
    _h128_matrix_np,
    _h128_unscaled_matrix_np,
    _has_mlx,
    _pad_q16_batch_mx,
    _pad_query_batch_mx,
    _pad_q16_mx,
    _pad_q32_batch_mx,
    _pad_q32_mx,
    _resolve_use_metal,
    _try_import_mlx,
    apply_query_cone_scale_cpu,
    compute_query_cone_proj_cpu,
    fwht128x2,
    fwht128x2_inverse,
    fwht128x2_mlx,
    l2_normalize_f32,
    make_fwht_signs,
    make_sgha_signs,
    metal_available,
    pack_sign_bits_u32,
    pack_sign_bits_u32_mlx,
    rotate_factorized_q3,
    rotate_factorized_q3_inverse,
    rotate_paley_h12,
    rotate_paley_h12_inverse,
    rotate_v3_vectors,
    snake3_permutation,
    unpack_sign_bits_u32,
    validate_quant_mode,
    validate_query_cone_proj,
    validate_rot_mode,
    validate_v3_dim,
)
from fast_search.codecs.osq import (  # noqa: F401
    ECSQ_4B_DEFAULT_DEADZONE_MULT,
    ECSQ_4B_DEFAULT_STEP_SIGMA,
    OSQ_2B_DEFAULT_CLIP_SIGMA,
    OSQ_4B_DEFAULT_CLIP_SIGMA,
    OsqIndex,
    PcaRotationMode,
    VALID_OSQ_CODECS,
    _validate_clip_sigma,
)
from fast_search.codecs.e8 import (  # noqa: F401
    E8_DIM,
    _build_e8_2b_dense_kernel,
    _build_e8_2b_dense_qtiled_kernel,
    _nearest_d8_bounded_mlx,
    _nearest_d8_bounded_np,
    _nearest_e8_bounded_mlx,
    _nearest_e8_bounded_np,
    dequantize_e8_2b,
    e8_2b_dense_batch_score_metal,
    e8_2b_dense_score_metal,
    e8_2b_score_dense_cpu,
    e8_shift_base,
    encode_e8_2b,
    pack_e8_2b_codes_np,
    unpack_e8_2b_codes_np,
)
from fast_search.codecs.gw1b import (  # noqa: F401
    _ORD32_METAL_HELPER,
    _POPCOUNT_U8,
    _build_gw1b_4bq_dense_fused_topk_kernel,
    _build_gw1b_4bq_dense_kernel,
    _build_gw1b_4bq_dense_qtiled_kernel,
    _build_gw1b_dense_kernel,
    _build_gw1b_dense_qtiled_kernel,
    _build_gw1b_maxsim_batch_kernel,
    _build_gw1b_maxsim_kernel,
    _build_quantize_query_4bit_planes_kernel,
    gw1b_4bq_dense_batch_score_metal,
    gw1b_4bq_dense_fused_topk_metal,
    gw1b_4bq_dense_score_metal,
    gw1b_4bq_score_dense_cpu,
    gw1b_dense_batch_score_metal,
    gw1b_dense_score_metal,
    gw1b_score_dense_cpu,
    quantize_query_4bit_planes_cpu,
    quantize_query_4bit_planes_mlx,
)
try:
    from fast_search.codecs.l5 import (  # noqa: F401
        L5R4AlphaMode,
        L5R4CompandMode,
        L5R4CompandSpec,
        L5_DIM,
        L5_R4_DEFAULT_ALPHA,
        L5_R4_DEFAULT_ALPHA_MODE,
        L5_R4_WORDS_PER_128D,
        VALID_L5_R4_ALPHA_MODES,
        VALID_L5_R4_COMPAND_MODES,
        _L5_R4_COMPAND_SPECS,
        _L5_R4_QTILED_DISPATCH_BY_DIM,
        _L5_R4_QTILED_F4_HEADER,
        _L5_R4_QTILED_MAX_TG_SRAM_BYTES,
        _build_l5_r4_block_encoder_kernel,
        _build_l5_r4_dense_kernel,
        _build_l5_r4_dense_qtiled_kernel,
        _build_l5_r4_dual_pack_finalize_kernel,
        _build_l5_r4_encoder_header,
        _build_l5_r4_pack_finalize_kernel,
        _build_l5_r4_qtiled_header,
        _build_l5_r4_query_header,
        _build_l5_r4_warped_block_encoder_kernel,
        _c_mask_to_rm_msg_np,
        _encode_l5_r4_blocks_cpu,
        _encode_l5_r4_blocks_multialpha_cpu,
        _encode_l5_r4_warped_blocks_metal,
        _fht_last_axis_np,
        _finalize_l5_r4_dual_cpu,
        _l5_gf32_mul,
        _l5_gf32_pow,
        _l5_gf32_trace,
        _l5_popcount_u32,
        _l5_r4_qtiled_dispatch,
        _l5_vpack_tables,
        _resolve_l5_compand_mode_for_codec,
        dequantize_l5_r4,
        encode_l5_r4,
        l5_r4_compand_spec,
        l5_r4_dense_batch_score_metal,
        l5_r4_dense_score_metal,
        l5_r4_score_dense_cpu,
        l5_r4_shift_base,
        l5_r4_subgain_lut,
        l5_r4_words_per_vec,
        pack_l5_r4_codes_np,
        unpack_l5_r4_codes_np,
        validate_l5_r4_alpha_mode,
        validate_l5_r4_compand_mode,
    )
    _HAS_L5_CODEC = True
except ImportError:
    _HAS_L5_CODEC = False
    VALID_L5_R4_COMPAND_MODES = frozenset({"none", "dg_55_75", "dg_65_75"})
    L5R4CompandMode = Literal["none", "dg_55_75", "dg_65_75"]  # type: ignore[misc]
    VALID_L5_R4_ALPHA_MODES = frozenset({"1a", "4a"})
    L5R4AlphaMode = Literal["1a", "4a"]  # type: ignore[misc]
    L5R4CompandSpec = Any  # type: ignore[misc,assignment]
    L5_DIM = 32
    L5_R4_WORDS_PER_128D = 11
    L5_R4_DEFAULT_ALPHA = 3.65
    L5_R4_DEFAULT_ALPHA_MODE = "1a"  # type: ignore[assignment]
    _L5_R4_COMPAND_SPECS: dict[str, Any] = {}
    _L5_R4_QTILED_DISPATCH_BY_DIM: dict[int, Any] = {}
    _L5_R4_QTILED_F4_HEADER = ""
    _L5_R4_QTILED_MAX_TG_SRAM_BYTES = 0

    def _l5_unavailable(*_args: Any, **_kwargs: Any) -> Any:
        raise ImportError("fast_search.codecs.l5 (l5_r4 codec) is not included in this build")

    _build_l5_r4_block_encoder_kernel = _l5_unavailable  # type: ignore[assignment]
    _build_l5_r4_dense_kernel = _l5_unavailable  # type: ignore[assignment]
    _build_l5_r4_dense_qtiled_kernel = _l5_unavailable  # type: ignore[assignment]
    _build_l5_r4_dual_pack_finalize_kernel = _l5_unavailable  # type: ignore[assignment]
    _build_l5_r4_encoder_header = _l5_unavailable  # type: ignore[assignment]
    _build_l5_r4_pack_finalize_kernel = _l5_unavailable  # type: ignore[assignment]
    _build_l5_r4_qtiled_header = _l5_unavailable  # type: ignore[assignment]
    _build_l5_r4_query_header = _l5_unavailable  # type: ignore[assignment]
    _build_l5_r4_warped_block_encoder_kernel = _l5_unavailable  # type: ignore[assignment]
    _c_mask_to_rm_msg_np = _l5_unavailable  # type: ignore[assignment]
    _encode_l5_r4_blocks_cpu = _l5_unavailable  # type: ignore[assignment]
    _encode_l5_r4_blocks_multialpha_cpu = _l5_unavailable  # type: ignore[assignment]
    _encode_l5_r4_warped_blocks_metal = _l5_unavailable  # type: ignore[assignment]
    _fht_last_axis_np = _l5_unavailable  # type: ignore[assignment]
    _finalize_l5_r4_dual_cpu = _l5_unavailable  # type: ignore[assignment]
    _l5_gf32_mul = _l5_unavailable  # type: ignore[assignment]
    _l5_gf32_pow = _l5_unavailable  # type: ignore[assignment]
    _l5_gf32_trace = _l5_unavailable  # type: ignore[assignment]
    _l5_popcount_u32 = _l5_unavailable  # type: ignore[assignment]
    _l5_r4_qtiled_dispatch = _l5_unavailable  # type: ignore[assignment]
    _l5_vpack_tables = _l5_unavailable  # type: ignore[assignment]
    def validate_l5_r4_compand_mode(compand_mode: str) -> L5R4CompandMode:
        if not isinstance(compand_mode, str) or compand_mode not in VALID_L5_R4_COMPAND_MODES:
            raise ValueError(
                f"Unsupported l5_r4 compand_mode {compand_mode!r}; expected one of {sorted(VALID_L5_R4_COMPAND_MODES)}"
            )
        return str(compand_mode)  # type: ignore[return-value]

    def _resolve_l5_compand_mode_for_codec(
        raw_codec: VPackV3Codec,
        l5_compand_mode: str | None,
    ) -> L5R4CompandMode:
        if l5_compand_mode is None:
            return L5_R4_DEFAULT_COMPAND_MODE if raw_codec == "l5_r4" else "none"
        eff = validate_l5_r4_compand_mode(l5_compand_mode)
        if raw_codec != "l5_r4" and eff != "none":
            raise ValueError(
                f"l5_compand_mode={eff!r} is only valid for codec='l5_r4', got codec={raw_codec!r}"
            )
        return eff

    def validate_l5_r4_alpha_mode(alpha_mode: str) -> L5R4AlphaMode:
        if not isinstance(alpha_mode, str) or alpha_mode not in VALID_L5_R4_ALPHA_MODES:
            raise ValueError(
                f"Unsupported l5_r4 alpha_mode {alpha_mode!r}; expected one of {sorted(VALID_L5_R4_ALPHA_MODES)}"
            )
        return alpha_mode  # type: ignore[return-value]

    dequantize_l5_r4 = _l5_unavailable  # type: ignore[assignment]
    encode_l5_r4 = _l5_unavailable  # type: ignore[assignment]
    l5_r4_compand_spec = _l5_unavailable  # type: ignore[assignment]
    l5_r4_dense_batch_score_metal = _l5_unavailable  # type: ignore[assignment]
    l5_r4_dense_score_metal = _l5_unavailable  # type: ignore[assignment]
    l5_r4_score_dense_cpu = _l5_unavailable  # type: ignore[assignment]
    l5_r4_shift_base = _l5_unavailable  # type: ignore[assignment]
    l5_r4_subgain_lut = _l5_unavailable  # type: ignore[assignment]
    l5_r4_words_per_vec = _l5_unavailable  # type: ignore[assignment]
    pack_l5_r4_codes_np = _l5_unavailable  # type: ignore[assignment]
    unpack_l5_r4_codes_np = _l5_unavailable  # type: ignore[assignment]
from fast_search.codecs import packed10 as _vpack_packed10
from fast_search.codecs import pq4d_builder as _vpack_pq4d_builder
from fast_search.codecs.grouped9 import Grouped9, PACKED_TYPES
from fast_search.codecs.e8q_c4 import C4_ROOTS, e8q_c4_score_cpu, e8q_c4_score_metal, encode_e8q_c4
from fast_search.codecs.pq4d import (  # noqa: F401
    _build_pq4d_c16_dense_kernel,
    _build_pq4d_c16_dense_qtiled_kernel,
    _build_pq4d_c16_maxsim_kernel,
    _pq4d_flat_grid_device,
    _build_pq4d_c16_maxsim_q8_kernel,
    _build_pq4d_c16_maxsim_lut_kernel,
    _build_pq4d_dequant_f16_kernel,
    _pq4d_build_lut_mlx,
    compute_pq4d_residual_sigma,
    encode_pq4d_c16_with_codebook,
    fit_and_encode_pq4d_c16,
    pack_nibbles_u32,
    pq4d_c16_dense_batch_score_metal,
    pq4d_c16_dense_mma_topk_metal,
    pq4d_c16_dense_score_metal,
    pq4d_c16_dequant_f16_metal,
    pq4d_c16_score_dense_cpu,
    quantize_sigma_u8,
    unpack_nibbles_u32,
)
from fast_search.codecs.adaptive_rescore import (  # noqa: F401
    AdaptiveDiskRerankStore,
    DiskRerankMode,
    adaptive_dense_fp16_rerank_fast,
    adaptive_disk_fp16_rerank_fast,
    adaptive_grouped9_rerank_fast,
    adaptive_maxsim_fp16_rerank_fast,
    adaptive_packed10_rerank_fast,
    close_handles,
    compute_pq4d_sigma_u8,
    is_adaptive_rescore_eligible,
    validate_rescore_width_z,
)

def __getattr__(name: str) -> Any:
    if name == "_L5_METAL_ENC_HEADER_CACHE":
        try:
            from fast_search.codecs import l5 as _vpack_l5
        except ImportError as exc:
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
        return _vpack_l5._L5_METAL_ENC_HEADER_CACHE
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


VPACK_MAGIC: bytes = b"RFVP0001"
VPACK_V2_SCHEMA_VERSION: str = "2"
VPACK_V3_SCHEMA_VERSION: str = "3"
VALID_DC_NEG_AGGS: frozenset[str] = frozenset({"sum", "mean", "max"})
VALID_VPACK_PRUNE_MODES: frozenset[str] = frozenset({"none", "siftmax"})
VPackPruneMode = Literal["none", "siftmax"]

CHIMERA_UMA_RERANK_CPU_THRESHOLD_BYTES: int = 256 * 1024 * 1024
_GW1B_FUSED_TOPK_MIN_N: int = 500_000
_PQ4D_MMA_FP16_BYPASS_MIN_N: int = 4096
_PQ4D_MMA_FP16_BYPASS_MAX_N: int = 250_000
_PQ4D_MMA_FP16_BYPASS_MIN_B: int = 64
_PQ4D_MMA_DEQUANT_MIN_N: int = 4096
_PQ4D_MMA_DEQUANT_MIN_B_APPLE9: int = 128
_PQ4D_MMA_DEQUANT_MIN_B_APPLE10: int = 32

_CHIMERA_POOL_LOCK = threading.Lock()
_CHIMERA_POOL: ThreadPoolExecutor | None = None


def _get_chimera_rerank_pool() -> ThreadPoolExecutor:
    global _CHIMERA_POOL
    with _CHIMERA_POOL_LOCK:
        if _CHIMERA_POOL is None:
            _CHIMERA_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fs-chimera-rr")
            atexit.register(_shutdown_chimera_rerank_pool)
        return _CHIMERA_POOL


def _shutdown_chimera_rerank_pool() -> None:
    global _CHIMERA_POOL
    with _CHIMERA_POOL_LOCK:
        pool = _CHIMERA_POOL
        _CHIMERA_POOL = None
    if pool is not None:
        pool.shutdown(wait=False)


def _resolve_rerank_on_cpu(
    rerank_on_cpu: bool | Literal["auto"],
    rr_store: Any,
) -> bool:
    """Resolve whether Stage-2 FP16 rerank should run on CPU NEON over zero-copy mmap (`fs-4uyb`)."""
    if rerank_on_cpu not in (True, False, "auto"):
        raise ValueError(f"rerank_on_cpu must be True, False, or 'auto', got {rerank_on_cpu!r}")
    if rr_store is None or isinstance(rr_store, Grouped9) or not isinstance(rr_store, np.ndarray):
        return False
    if rerank_on_cpu is True:
        return True
    if rerank_on_cpu is False:
        return False
    return int(rr_store.nbytes) >= CHIMERA_UMA_RERANK_CPU_THRESHOLD_BYTES


def validate_v3_codec(codec: str) -> VPackV3Codec:
    if codec not in VALID_VPACK_V3_CODECS:
        raise ValueError(
            f"Unsupported vpack v3 codec {codec!r}; expected one of {sorted(VALID_VPACK_V3_CODECS)}"
        )
    return codec  # type: ignore[return-value]


def validate_dc_neg_agg(neg_agg: str) -> DCNegAgg:
    """Validate DC-MaxSim negative-query aggregation mode (`'sum'`, `'mean'`, or `'max'`)."""
    if not isinstance(neg_agg, str) or neg_agg not in VALID_DC_NEG_AGGS:
        raise ValueError(
            f"Unsupported neg_agg {neg_agg!r}; expected one of {sorted(VALID_DC_NEG_AGGS)}"
        )
    return neg_agg  # type: ignore[return-value]


def _validate_neg_weight(neg_weight: float) -> float:
    if isinstance(neg_weight, (bool, np.bool_)) or not isinstance(
        neg_weight, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"neg_weight must be a finite non-negative float, got {neg_weight!r}")
    w = float(neg_weight)
    if not math.isfinite(w) or w < 0.0 or w > float(np.finfo(np.float32).max):
        raise ValueError(
            f"neg_weight must be finite, >= 0.0, and representable in float32, got {neg_weight!r}"
        )
    return w


def _validate_query_bits_opt(query_bits: int | None) -> int | None:
    if query_bits is None:
        return None
    if isinstance(query_bits, (bool, np.bool_)) or not isinstance(query_bits, (int, np.integer)):
        raise ValueError(f"query_bits must be 1, 4, or None, got {query_bits!r}")
    qb = int(query_bits)
    if qb not in (1, 4):
        raise ValueError(f"query_bits must be 1, 4, or None, got {query_bits!r}")
    return qb


def _validate_query_bits(query_bits: int) -> int:
    if isinstance(query_bits, (bool, np.bool_)) or not isinstance(query_bits, (int, np.integer)):
        raise ValueError(f"query_bits must be 1 or 4, got {query_bits!r}")
    qb = int(query_bits)
    if qb not in (1, 4):
        raise ValueError(f"query_bits must be 1 or 4, got {query_bits!r}")
    return qb


def _validate_non_negative_int(value: int, *, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    ival = int(value)
    if ival < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return ival


def _validate_positive_int(value: int, *, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    ival = int(value)
    if ival <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return ival


def validate_prune_mode(prune_mode: str) -> VPackPruneMode:
    """Validate MaxSim pruning mode (`'none'` default or opt-in `'siftmax'`)."""
    if type(prune_mode) is not str or prune_mode not in VALID_VPACK_PRUNE_MODES:
        raise ValueError(
            f"Unsupported prune_mode {prune_mode!r}; expected one of {sorted(VALID_VPACK_PRUNE_MODES)}"
        )
    return prune_mode  # type: ignore[return-value]


def _resolve_siftmax_t_sigma(q_toks: int, t_sigma: float | None) -> float:
    """Resolve safe probabilistic RaBitQ/SiftMax `t_sigma` (`0.0` multi-token, `1.5` single-token; never defaults to `inf`)."""
    if t_sigma is None:
        return 0.0 if int(q_toks) > 1 else 1.5
    if isinstance(t_sigma, (bool, np.bool_)) or not isinstance(
        t_sigma, (int, float, np.floating, np.integer)
    ):
        raise ValueError(f"siftmax_t_sigma must be a non-negative float or None, got {t_sigma!r}")
    val = float(t_sigma)
    if math.isnan(val) or val < 0.0:
        raise ValueError(f"siftmax_t_sigma must be >= 0.0 (or None), got {t_sigma!r}")
    return val


def _resolve_dc_top_k(k: int | None, top_k: int | None) -> int:
    if k is not None and top_k is not None:
        raise ValueError("Specify at most one of k or top_k, not both")
    raw = 10 if (k is None and top_k is None) else (k if k is not None else top_k)
    if isinstance(raw, (bool, np.bool_)) or not isinstance(raw, (int, np.integer)):
        raise ValueError(f"k/top_k must be a positive integer, got {raw!r}")
    val = int(raw)
    if val <= 0:
        raise ValueError(f"k/top_k must be positive, got {val}")
    return val


def _validate_doc_offsets(
    doc_offsets: np.ndarray | Sequence[int],
    n_vecs: int,
) -> np.ndarray:
    raw = np.asarray(doc_offsets)
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.integer):
        raise ValueError(f"doc_offsets must contain integers, got dtype={raw.dtype}")
    if raw.ndim != 1 or raw.size < 1:
        raise ValueError(f"doc_offsets must be 1D with length >= 1, got shape {raw.shape}")
    # Overflow-free monotonicity & endpoint checks (never uses signed np.diff!)
    if (
        int(raw[0]) != 0
        or int(raw[-1]) != int(n_vecs)
        or (raw.size > 1 and bool(np.any(raw[1:] < raw[:-1])))
    ):
        raise ValueError(
            f"doc_offsets must be 1D, non-decreasing, start at 0, and end at N={n_vecs}"
        )
    if int(raw[-1]) > int(np.iinfo(np.int32).max):
        raise ValueError(f"doc_offsets[-1]={int(raw[-1])} exceeds int32 range")
    if raw.dtype == np.int32 and raw.flags.c_contiguous:
        return raw
    return np.ascontiguousarray(raw, dtype=np.int32)


def _resolve_dc_allow_filter(
    allow_ids: Sequence[int] | set[int] | frozenset[int] | np.ndarray | None,
    allow_mask: np.ndarray | None,
    allow_bitset: np.ndarray | None,
    n_docs: int,
    *,
    skip_sparse_words: bool = False,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Validate and resolve `(allow_ids, allow_mask, allow_bitset)` -> `(allow_bitset_u64, allowed_ids_i32)`."""
    n_spec = int(allow_ids is not None) + int(allow_mask is not None) + int(allow_bitset is not None)
    if n_spec == 0:
        return None, None
    if n_spec > 1:
        raise ValueError("Specify at most one of allow_ids, allow_mask, or allow_bitset")
    if allow_bitset is not None:
        arr = np.asarray(allow_bitset)
        if arr.dtype == np.bool_:
            if arr.ndim != 1 or int(arr.shape[0]) != int(n_docs):
                raise ValueError(
                    f"Boolean allow_bitset must be 1D of length {n_docs}, got shape {arr.shape}"
                )
            mask = np.ascontiguousarray(arr, dtype=np.bool_)
        elif arr.dtype == np.uint64:
            if arr.ndim != 1:
                raise ValueError(f"allow_bitset must be 1D uint64 array, got shape {arr.shape}")
            n_words = (n_docs + 63) // 64
            words = np.zeros(n_words, dtype=np.uint64)
            count = min(n_words, arr.size)
            words[:count] = arr[:count]
            tail = n_docs % 64
            if tail:
                words[-1] &= np.uint64((1 << tail) - 1)
            # Unpack only occupied words for sparse filters. In the dense case
            # each bit position is already a document ID, so skip remapping.
            occupied = np.flatnonzero(words)
            if occupied.size * 10 < n_words:
                raw = words[occupied].astype("<u8", copy=False).view(np.uint8)
                positions = np.flatnonzero(np.unpackbits(raw, bitorder="little").view(np.bool_))
                ids = occupied[positions >> 6] * 64 + (positions & 63)
            else:
                raw = words.astype("<u8", copy=False).view(np.uint8)
                ids = np.flatnonzero(np.unpackbits(raw, bitorder="little").view(np.bool_))
            return words, ids.astype(np.int32)
        else:
            raise ValueError(f"allow_bitset must have dtype uint64 or bool, got {arr.dtype}")
        bitset = pack_allow_bitset(mask, int(n_docs))
        allowed_i32 = np.flatnonzero(mask).astype(np.int32)
        return bitset, allowed_i32
    return _resolve_allow_filter(allow_ids, allow_mask, int(n_docs), skip_sparse_words=skip_sparse_words)


def _validate_dc_queries_raw(
    q_pos: np.ndarray,
    q_neg: np.ndarray | None,
    dim: int,
) -> tuple[np.ndarray, np.ndarray | None, bool]:
    """Validate positive/negative DC-MaxSim query shapes & finiteness -> 3D `[N_q, Q, D]` float32 (unnormalized)."""
    qp_raw = np.asarray(q_pos)
    if qp_raw.dtype == np.bool_ or not (
        np.issubdtype(qp_raw.dtype, np.floating) or np.issubdtype(qp_raw.dtype, np.integer)
    ):
        raise ValueError(f"q_pos must be a numeric array, got dtype={qp_raw.dtype}")
    qp = np.asarray(qp_raw, dtype=np.float32)
    if qp.ndim == 1:
        if int(qp.shape[0]) != dim:
            raise ValueError(f"Expected 1D q_pos shape [{dim}], got {qp.shape}")
        was_single = True
        qp = qp[None, None, :]
    elif qp.ndim == 2:
        if int(qp.shape[1]) != dim:
            raise ValueError(f"Expected 2D q_pos shape [Q+, {dim}], got {qp.shape}")
        was_single = True
        qp = qp[None, :, :]
    elif qp.ndim == 3:
        if int(qp.shape[2]) != dim:
            raise ValueError(f"Expected 3D q_pos shape [N_q, Q+, {dim}], got {qp.shape}")
        was_single = False
    else:
        raise ValueError(
            f"Expected q_pos shape [{dim}], [Q+, {dim}], or [N_q, Q+, {dim}], got {qp.shape}"
        )
    if qp.size > 0 and not bool(np.all(np.isfinite(qp))):
        raise ValueError("q_pos contains non-finite values (NaN or Inf)")

    n_q = int(qp.shape[0])
    qn: np.ndarray | None = None
    if q_neg is not None:
        qn_raw = np.asarray(q_neg)
        if qn_raw.dtype == np.bool_ or not (
            np.issubdtype(qn_raw.dtype, np.floating) or np.issubdtype(qn_raw.dtype, np.integer)
        ):
            raise ValueError(f"q_neg must be a numeric array, got dtype={qn_raw.dtype}")
        qn_f32 = np.asarray(qn_raw, dtype=np.float32)
        if was_single:
            if qn_f32.ndim == 1:
                if int(qn_f32.shape[0]) != dim:
                    raise ValueError(f"Expected 1D q_neg shape [{dim}], got {qn_f32.shape}")
                qn = qn_f32[None, None, :]
            elif qn_f32.ndim == 2:
                if int(qn_f32.shape[1]) != dim:
                    raise ValueError(f"Expected 2D q_neg shape [Q-, {dim}], got {qn_f32.shape}")
                qn = qn_f32[None, :, :]
            else:
                raise ValueError(
                    f"Expected 1D [{dim}] or 2D [Q-, {dim}] q_neg for single-query q_pos, got {qn_f32.shape}"
                )
        else:
            if qn_f32.ndim == 3:
                if int(qn_f32.shape[2]) != dim:
                    raise ValueError(f"Expected 3D q_neg shape [{n_q}, Q-, {dim}], got {qn_f32.shape}")
                if int(qn_f32.shape[0]) != n_q:
                    raise ValueError(
                        f"q_neg batch size ({qn_f32.shape[0]}) != q_pos batch size ({n_q})"
                    )
                qn = qn_f32
            elif qn_f32.ndim == 2 and int(qn_f32.shape[0]) == 0 and int(qn_f32.shape[1]) == dim:
                qn = np.empty((n_q, 0, dim), dtype=np.float32)
            else:
                raise ValueError(
                    f"Expected 3D [{n_q}, Q-, {dim}] q_neg for batched 3D q_pos, got {qn_f32.shape}"
                )
        if qn.size > 0 and not bool(np.all(np.isfinite(qn))):
            raise ValueError("q_neg contains non-finite values (NaN or Inf)")

    return (
        np.ascontiguousarray(qp, dtype=np.float32),
        np.ascontiguousarray(qn, dtype=np.float32) if qn is not None else None,
        was_single,
    )


def _combine_dc_scores(
    s_pos: np.ndarray,
    s_neg: np.ndarray,
    alpha: float,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Compute `s_pos - alpha * s_neg` in float32 while preserving sentinel `-1e30` on invalid/empty docs."""
    a32 = np.float32(alpha)
    if valid_mask is None or bool(np.all(valid_mask)):
        return np.ascontiguousarray(s_pos - a32 * s_neg, dtype=np.float32)
    out = np.full(s_pos.shape, np.float32(-1e30), dtype=np.float32)
    if bool(np.any(valid_mask)):
        out[..., valid_mask] = s_pos[..., valid_mask] - a32 * s_neg[..., valid_mask]
    return out


def resolve_v3_codec(
    codec: str,
    *,
    use_metal: bool | Literal["auto"] | None = "auto",
    fallback_to_e8: bool = False,
) -> VPackV3Codec:
    """Validate `codec` and optionally fall back from `l5_r4` to `e8_2b` on CPU-only hosts.

    When `fallback_to_e8=True` and Metal GPU is unavailable (or `use_metal=False`), `l5_r4`
    cleanly degrades to `e8_2b` for fast CPU-only builds while keeping `l5_r4` on Metal GPUs.
    """
    eff = validate_v3_codec(codec)
    if eff == "l5_r4" and fallback_to_e8 and _resolve_use_metal(use_metal) is None:
        return "e8_2b"
    return eff


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


def _align64(offset: int) -> int:
    rem = offset % 64
    return offset if rem == 0 else offset + (64 - rem)


def _mk_tmp_path(directory: Path, prefix: str, suffix: str = ".tmp") -> Path:
    fd, raw_name = tempfile.mkstemp(prefix=prefix, suffix=suffix, dir=str(directory))
    os.close(fd)
    return Path(raw_name)


def _rotate_query_cone_cpu(
    q_f32: np.ndarray,
    mu_f32: np.ndarray,
    r1_f32: np.ndarray,
    r2_f32: np.ndarray,
    *,
    query_cone_proj: QueryConeProjMode = "auto",
    mu_n2: float | None = None,
    need_q_sq: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    """Rotate normalized queries with optional zero-byte `alpha*(q)` orthogonal cone projection (`fs-1e93`)."""
    mode = validate_query_cone_proj(query_cone_proj)
    q2 = np.asarray(q_f32, dtype=np.float32)
    if q2.ndim == 1:
        q2 = q2[None, :]
    q_scaled, q_const_ovr, a_safe, active, any_active = compute_query_cone_proj_cpu(
        q2, mu_f32, query_cone_proj=mode, mu_n2=mu_n2
    )
    if not any_active:
        q_c = q2 - mu_f32[None, :]
        q_rot = fwht128x2(q_c, r1_f32, r2_f32)
        q_sq = (q_c * q_c).sum(axis=-1, dtype=np.float32)
        q_raw_sq = (q2 * q2).sum(axis=-1, dtype=np.float32)
        # Select the offset before subtracting, avoiding a second copy of
        # the same float32 norm calculation for zero and nonzero queries.
        offset = np.where(q_raw_sq < np.float32(1e-12), np.float32(0.5), np.float32(1.0))
        q_const = (offset - np.float32(0.5) * q_sq).astype(np.float32)
        return q_rot, q_sq, q_const, a_safe, False

    assert q_const_ovr is not None
    q_c = q_scaled - mu_f32[None, :]
    q_rot = fwht128x2(q_c, r1_f32, r2_f32)
    if bool(active.all()):
        q_sq = (q_c * q_c).sum(axis=-1, dtype=np.float32) if need_q_sq else np.empty((0,), dtype=np.float32)
        q_const = q_const_ovr
    else:
        q_sq = (q_c * q_c).sum(axis=-1, dtype=np.float32)
        q_raw_sq = (q2 * q2).sum(axis=-1, dtype=np.float32)
        offset = np.where(q_raw_sq < np.float32(1e-12), np.float32(0.5), np.float32(1.0))
        q_const_stock = (offset - np.float32(0.5) * q_sq).astype(np.float32)
        q_const = np.where(active, q_const_ovr, q_const_stock).astype(np.float32)
    return q_rot, q_sq, q_const, a_safe, True


def _rotate_query_cpu(
    q_f32: np.ndarray,
    mu_f32: np.ndarray,
    r1_f32: np.ndarray,
    r2_f32: np.ndarray,
    *,
    query_cone_proj: QueryConeProjMode = "off",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    q_rot, q_sq, q_const, _, _ = _rotate_query_cone_cpu(
        q_f32, mu_f32, r1_f32, r2_f32, query_cone_proj=query_cone_proj
    )
    return q_rot, q_sq, q_const


def _maxsim_query_l2_scale(
    q_rot: np.ndarray,
    q_sq: np.ndarray,
    *,
    coherence_weight: float = 1.0,
) -> float:
    """Compute MaxSim adaptive rerank query L2 error scale with 0 B cross-token coherence guard (`fs-fib2`).

    When multiple query tokens are positively correlated (e.g., ColBERT ``[MASK]`` padding) and
    collide onto the same document token ``j*``, the MaxSim residual scales with ``||sum_t q_t||_2``
    rather than the independent-hit ``sqrt(sum_t ||q_t||^2)``. Since FWHT is orthogonal,
    ``||sum_t q_rot[t]||_2 == ||sum_t q_c[t]||_2`` with zero extra index memory and zero inflation
    on independent/orthogonal query tokens.
    """
    if (
        isinstance(coherence_weight, (bool, np.bool_))
        or not isinstance(coherence_weight, (int, float, np.floating, np.integer))
        or not math.isfinite(float(coherence_weight))
        or float(coherence_weight) < 0.0
    ):
        raise ValueError(f"coherence_weight must be a finite float >= 0, got {coherence_weight!r}")
    sum_sq = max(0.0, float(np.sum(q_sq, dtype=np.float64)))
    if q_rot.size == 0 or sum_sq == 0.0:
        return 0.0
    c = float(coherence_weight)
    if q_rot.ndim == 1 or int(q_rot.shape[0]) <= 1 or c == 0.0:
        return math.sqrt(sum_sq)
    sum_vec = np.sum(q_rot, axis=0, dtype=np.float64)
    sum_vec_sq = float(np.dot(sum_vec, sum_vec))
    excess = max(0.0, sum_vec_sq - sum_sq)
    return math.sqrt(sum_sq + c * excess)


def prepare_queries_cpu(
    q_f32: np.ndarray,
    mu_f32: np.ndarray,
    r1_f32: np.ndarray,
    r2_f32: np.ndarray,
    *,
    query_cone_proj: QueryConeProjMode = "off",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Center, 2-pass FWHT rotate, sign-pack, and compute sphere constants on CPU."""
    q_rot, q_sq, q_const = _rotate_query_cpu(
        q_f32, mu_f32, r1_f32, r2_f32, query_cone_proj=query_cone_proj
    )
    return q_rot, pack_sign_bits_u32(q_rot), np.sqrt(q_sq), q_const


def _override_q_const_metal(
    mx: Any,
    q_const: Any,
    q_const_override: Any | None,
    cone_active_mx: Any | None,
) -> Any:
    if q_const_override is None:
        return q_const
    if cone_active_mx is None:
        return q_const_override
    return mx.where(cone_active_mx, q_const_override, q_const)


def _build_siftmax_tables_cpu(
    rr_store: np.ndarray,
    mu_f32: np.ndarray,
    r1_f32: np.ndarray,
    r2_f32: np.ndarray,
) -> dict[str, np.ndarray]:
    """Lazily compute per-token RaBitQ/SiftMax metadata against `rr_store` (bounded-RAM chunked build, zero format change)."""
    n_vecs, dim = int(rr_store.shape[0]), int(rr_store.shape[1])
    n_bytes = dim // 8
    d_bits = np.empty((n_vecs, n_bytes), dtype=np.uint8)
    d_pop_sign = np.empty((n_vecs,), dtype=np.float32)
    d_bias = np.empty((n_vecs,), dtype=np.float32)
    d_scale = np.empty((n_vecs,), dtype=np.float32)
    d_sigma = np.empty((n_vecs,), dtype=np.float32)
    d_det_scale = np.empty((n_vecs,), dtype=np.float32)
    d_det_eta = np.empty((n_vecs,), dtype=np.float32)
    d_norm = np.empty((n_vecs,), dtype=np.float32)
    if n_vecs == 0:
        return {
            "d_bits": d_bits,
            "d_pop_sign": d_pop_sign,
            "d_bias": d_bias,
            "d_scale": d_scale,
            "d_sigma": d_sigma,
            "d_det_scale": d_det_scale,
            "d_det_eta": d_det_eta,
            "d_norm": d_norm,
        }

    sqrt_d = math.sqrt(float(dim))
    sqrt_dm1 = math.sqrt(float(max(1, dim - 1)))
    bitwise_count = getattr(np, "bitwise_count", None)
    chunk = 8192
    for st in range(0, n_vecs, chunk):
        ed = min(st + chunk, n_vecs)
        df32 = rr_store[st:ed].astype(np.float32)
        d_orig_n2 = np.sum(df32.astype(np.float64) ** 2, axis=1)
        zero_m = d_orig_n2 < 1e-12
        xc = df32 - mu_f32[None, :]
        xrot = fwht128x2(xc, r1_f32, r2_f32)
        xrot64 = xrot.astype(np.float64)
        x_norm = np.linalg.norm(xrot64, axis=1)
        safe_n = np.maximum(x_norm, 1e-12)
        gamma = np.clip(np.sum(np.abs(xrot64), axis=1) / (safe_n * sqrt_d), 1e-6, 1.0)
        sin_phi = np.sqrt(np.maximum(0.0, 1.0 - gamma * gamma))

        bits_u32 = pack_sign_bits_u32(xrot)
        bits_u8 = bits_u32.view(np.uint8).reshape(ed - st, n_bytes)
        if bitwise_count is not None:
            d_pop = np.sum(bitwise_count(bits_u8), axis=1, dtype=np.int32)
        else:
            d_pop = np.sum(_POPCOUNT_U8[bits_u8], axis=1, dtype=np.int32)

        pop_s = (2.0 * d_pop.astype(np.float64) - float(dim)).astype(np.float32)
        bias_c = (0.5 * (d_orig_n2 - 1.0) - 0.5 * (x_norm * x_norm)).astype(np.float32)
        scale_c = (x_norm / (gamma * sqrt_d)).astype(np.float32)
        sigma_c = (x_norm * sin_phi / (gamma * sqrt_dm1)).astype(np.float32)
        det_sc_c = (gamma * x_norm / sqrt_d).astype(np.float32)
        det_eta_c = (x_norm * sin_phi).astype(np.float32)
        norm_c = x_norm.astype(np.float32)

        if bool(np.any(zero_m)):
            bits_u8 = bits_u8.copy()
            bits_u8[zero_m] = np.uint8(0)
            pop_s[zero_m] = np.float32(0.0)
            bias_c[zero_m] = np.float32(0.0)
            scale_c[zero_m] = np.float32(0.0)
            sigma_c[zero_m] = np.float32(0.0)
            det_sc_c[zero_m] = np.float32(0.0)
            det_eta_c[zero_m] = np.float32(0.0)
            norm_c[zero_m] = np.float32(-1.0)

        d_bits[st:ed] = bits_u8
        d_pop_sign[st:ed] = pop_s
        d_bias[st:ed] = bias_c
        d_scale[st:ed] = scale_c
        d_sigma[st:ed] = sigma_c
        d_det_scale[st:ed] = det_sc_c
        d_det_eta[st:ed] = det_eta_c
        d_norm[st:ed] = norm_c

    return {
        "d_bits": d_bits,
        "d_pop_sign": d_pop_sign,
        "d_bias": d_bias,
        "d_scale": d_scale,
        "d_sigma": d_sigma,
        "d_det_scale": d_det_scale,
        "d_det_eta": d_det_eta,
        "d_norm": d_norm,
    }


def _prepare_siftmax_queries_cpu(
    q_f16: np.ndarray,
    mu_f32: np.ndarray,
    r1_f32: np.ndarray,
    r2_f32: np.ndarray,
) -> dict[str, np.ndarray]:
    """Prepare 4-bit asymmetric RaBitQ/SiftMax query bitplanes & bounds for `[N_qtok, D]` FP16-rounded queries."""
    q2 = np.ascontiguousarray(q_f16, dtype=np.float32)
    n_qt, dim = int(q2.shape[0]), int(q2.shape[1])
    n_bytes = dim // 8
    if n_qt == 0:
        return {
            "q_planes": np.empty((0, 4, n_bytes), dtype=np.uint8),
            "q_min": np.empty((0,), dtype=np.float32),
            "q_delta": np.empty((0,), dtype=np.float32),
            "q_sum_u": np.empty((0,), dtype=np.float32),
            "q_norm": np.empty((0,), dtype=np.float32),
            "q_const": np.empty((0,), dtype=np.float32),
            "q_4b_err": np.empty((0,), dtype=np.float32),
        }
    qc = q2 - mu_f32[None, :]
    qrot = fwht128x2(qc, r1_f32, r2_f32)
    q_orig_n2 = np.sum(q2.astype(np.float64) ** 2, axis=1)
    q_n2 = np.sum(qrot.astype(np.float64) ** 2, axis=1)
    q_norm = np.ascontiguousarray(np.sqrt(np.maximum(0.0, q_n2)).astype(np.float32))
    q_const = np.ascontiguousarray((0.5 * (q_orig_n2 + 1.0) - 0.5 * q_n2).astype(np.float32))

    q_min = np.min(qrot, axis=1).astype(np.float32)
    q_max = np.max(qrot, axis=1).astype(np.float32)
    q_delta = np.maximum(np.float32(1e-12), (q_max - q_min) / np.float32(15.0)).astype(np.float32)
    u4_f = np.clip(np.rint((qrot - q_min[:, None]) / q_delta[:, None]), 0.0, 15.0)
    u4 = np.where(np.isfinite(u4_f), u4_f, 0.0).astype(np.uint8)
    q_hat_4b = q_min[:, None] + q_delta[:, None] * u4.astype(np.float32)
    q_4b_err = np.ascontiguousarray(
        np.linalg.norm((qrot - q_hat_4b).astype(np.float64), axis=1).astype(np.float32)
    )
    q_sum_u = np.ascontiguousarray(np.sum(u4, axis=1, dtype=np.float32))

    n_words = dim // 32
    shifts = np.arange(32, dtype=np.uint32)
    u4_blk = u4.astype(np.uint32).reshape(n_qt, n_words, 32)
    planes_u32 = np.empty((n_qt, 4, n_words), dtype=np.uint32)
    for bp in range(4):
        bits = (u4_blk >> np.uint32(bp)) & np.uint32(1)
        planes_u32[:, bp, :] = np.sum(bits << shifts, axis=-1, dtype=np.uint32)
    q_planes = np.ascontiguousarray(planes_u32.view(np.uint8).reshape(n_qt, 4, n_bytes), dtype=np.uint8)
    return {
        "q_planes": q_planes,
        "q_min": np.ascontiguousarray(q_min, dtype=np.float32),
        "q_delta": np.ascontiguousarray(q_delta, dtype=np.float32),
        "q_sum_u": q_sum_u,
        "q_norm": q_norm,
        "q_const": q_const,
        "q_4b_err": q_4b_err,
    }


def _rerank_maxsim_fp16_candidates_cpu(
    q_normed: np.ndarray,
    rr_store: np.ndarray | Grouped9,
    offs: np.ndarray,
    cand_docs: np.ndarray,
    *,
    q_neg_normed: np.ndarray | None = None,
    alpha: float = 0.0,
    neg_agg: DCNegAgg = "sum",
) -> np.ndarray:
    """SIMD C++17 FP16 Stage-2 MaxSim (or DC-MaxSim) candidate reranker matching exact FP16 query rounding."""
    q_f16 = q_normed.astype(np.float16).astype(np.float32)
    c_i32 = np.ascontiguousarray(cand_docs, dtype=np.int32)

    def score(query, agg):
        if isinstance(rr_store, Grouped9):
            return rr_store.maxsim_scores(query, offs, c_i32, agg)
        return fp16_maxsim_rerank_candidates_fast(query, rr_store, offs, c_i32, agg=agg)

    s_pos = score(q_f16, "sum")
    if q_neg_normed is None or alpha == 0.0 or int(q_neg_normed.shape[-2]) == 0:
        return s_pos
    q_neg_f16 = q_neg_normed.astype(np.float16).astype(np.float32)
    s_neg = score(q_neg_f16, neg_agg)
    n_docs = max(0, int(offs.size) - 1)
    if n_docs == 0:
        return np.full_like(s_pos, np.float32(-1e30))
    safe_c = np.clip(c_i32, 0, n_docs - 1)
    valid = (c_i32 >= 0) & (c_i32 < n_docs) & ((offs[safe_c + 1] - offs[safe_c]) > 0)
    return np.where(valid, s_pos - np.float32(alpha) * s_neg, np.float32(-1e30)).astype(np.float32)


def maxsim_aggregate_cpu(token_scores: np.ndarray, doc_offsets: np.ndarray) -> np.ndarray:
    """Aggregate `[Q_toks, N_doc_toks]` token scores into `[N_docs]` MaxSim float32 scores."""
    ts = np.asarray(token_scores, dtype=np.float32)
    offs = np.asarray(doc_offsets, dtype=np.int64)
    n_docs = int(offs.size) - 1
    if n_docs <= 0:
        return np.empty((0,), dtype=np.float32)
    counts = np.diff(offs)
    if bool(np.all(counts > 0)):
        max_per_q = np.maximum.reduceat(ts, offs[:-1], axis=1)
        return np.ascontiguousarray(np.sum(max_per_q, axis=0, dtype=np.float32), dtype=np.float32)
    out = np.full((n_docs,), np.float32(-1e30), dtype=np.float32)
    for d in range(n_docs):
        j0, j1 = int(offs[d]), int(offs[d + 1])
        if j1 > j0:
            out[d] = np.float32(np.sum(np.max(ts[:, j0:j1], axis=1), dtype=np.float32))
    return out


def _maxsim_aggregate_with_mode_cpu(
    token_scores: np.ndarray,
    doc_offsets: np.ndarray,
    *,
    agg: DCNegAgg = "sum",
) -> np.ndarray:
    """Aggregate `[Q_toks, N_doc_toks]` token scores into `[N_docs]` float32 via `sum`, `mean`, or `max`."""
    eff_agg = validate_dc_neg_agg(agg)
    if eff_agg == "sum":
        return maxsim_aggregate_cpu(token_scores, doc_offsets)
    ts = np.asarray(token_scores, dtype=np.float32)
    if ts.ndim != 2:
        raise ValueError(f"token_scores must be 2D [Q_toks, N_doc_toks], got shape {ts.shape}")
    offs = np.asarray(doc_offsets, dtype=np.int64)
    n_docs = int(offs.size) - 1
    if n_docs <= 0:
        return np.empty((0,), dtype=np.float32)
    q_toks = int(ts.shape[0])
    counts = np.diff(offs)
    if q_toks == 0:
        return np.where(counts > 0, np.float32(0.0), np.float32(-1e30)).astype(np.float32)
    if bool(np.all(counts > 0)):
        max_per_q = np.maximum.reduceat(ts, offs[:-1], axis=1)
        if eff_agg == "mean":
            return np.ascontiguousarray(
                np.sum(max_per_q, axis=0, dtype=np.float32) / np.float32(q_toks),
                dtype=np.float32,
            )
        return np.ascontiguousarray(np.max(max_per_q, axis=0), dtype=np.float32)
    out = np.full((n_docs,), np.float32(-1e30), dtype=np.float32)
    for d in range(n_docs):
        j0, j1 = int(offs[d]), int(offs[d + 1])
        if j1 > j0:
            per_q = np.max(ts[:, j0:j1], axis=1)
            if eff_agg == "mean":
                out[d] = np.float32(np.sum(per_q, dtype=np.float32) / np.float32(q_toks))
            else:
                out[d] = np.float32(np.max(per_q))
    return out


def dc_maxsim_aggregate_cpu(
    pos_token_scores: np.ndarray,
    neg_token_scores: np.ndarray | None,
    doc_offsets: np.ndarray | Sequence[int],
    *,
    neg_weight: float = 1.0,
    neg_agg: DCNegAgg = "sum",
) -> np.ndarray:
    """Aggregate exact Difference-of-Convex `DC-MaxSim` document scores from token similarity matrices.

    Computes `S_DC(Q+, Q-, D) = MaxSim(Q+, D) - neg_weight * Agg_neg(max_{d in D} s(q-, d))`
    where `Agg_neg` is `'sum'` (exact `MaxSim(Q-, D)`), `'mean'`, or `'max'`. Empty documents
    (`doc_offsets[d+1] == doc_offsets[d]`) preserve `-1e30` without sentinel cancellation.
    When `neg_token_scores is None`, `neg_weight == 0.0`, or `Q- == 0`, returns the exact
    bit-identical `maxsim_aggregate_cpu(pos_token_scores, doc_offsets)` output.
    """
    alpha = _validate_neg_weight(neg_weight)
    eff_agg = validate_dc_neg_agg(neg_agg)
    pos_raw = np.asarray(pos_token_scores)
    if pos_raw.dtype == np.bool_ or not (
        np.issubdtype(pos_raw.dtype, np.floating) or np.issubdtype(pos_raw.dtype, np.integer)
    ):
        raise ValueError(f"pos_token_scores must be numeric, got dtype={pos_raw.dtype}")
    pos_ts = np.asarray(pos_raw, dtype=np.float32)
    if pos_ts.ndim != 2:
        raise ValueError(
            f"pos_token_scores must be 2D [Q+, N_doc_toks], got shape {pos_ts.shape}"
        )
    if pos_ts.size > 0 and not bool(np.all(np.isfinite(pos_ts))):
        raise ValueError("pos_token_scores contains non-finite values (NaN or Inf)")
    n_toks = int(pos_ts.shape[1])
    offs = _validate_doc_offsets(doc_offsets, n_toks)
    n_docs = int(offs.size) - 1

    neg_ts: np.ndarray | None = None
    if neg_token_scores is not None:
        neg_raw = np.asarray(neg_token_scores)
        if neg_raw.dtype == np.bool_ or not (
            np.issubdtype(neg_raw.dtype, np.floating) or np.issubdtype(neg_raw.dtype, np.integer)
        ):
            raise ValueError(f"neg_token_scores must be numeric, got dtype={neg_raw.dtype}")
        neg_ts = np.asarray(neg_raw, dtype=np.float32)
        if neg_ts.ndim != 2 or int(neg_ts.shape[1]) != n_toks:
            raise ValueError(
                f"neg_token_scores must be 2D [Q-, {n_toks}], got shape {neg_ts.shape}"
            )
        if neg_ts.size > 0 and not bool(np.all(np.isfinite(neg_ts))):
            raise ValueError("neg_token_scores contains non-finite values (NaN or Inf)")

    if n_docs <= 0:
        return np.empty((0,), dtype=np.float32)
    s_pos = maxsim_aggregate_cpu(pos_ts, offs)
    if neg_ts is None or alpha == 0.0 or int(neg_ts.shape[0]) == 0:
        return s_pos

    s_neg = _maxsim_aggregate_with_mode_cpu(neg_ts, offs, agg=eff_agg)
    return _combine_dc_scores(s_pos, s_neg, alpha, valid_mask=(np.diff(offs) > 0))


def score_dc_maxsim_exact_cpu(
    q_pos: np.ndarray,
    doc_vecs: np.ndarray,
    doc_offsets: np.ndarray | Sequence[int] | None = None,
    *,
    q_neg: np.ndarray | None = None,
    neg_weight: float = 1.0,
    neg_agg: DCNegAgg = "sum",
    doc_scales: np.ndarray | None = None,
    normalize_queries: bool = True,
    allow_ids: Sequence[int] | set[int] | frozenset[int] | np.ndarray | None = None,
    allow_mask: np.ndarray | None = None,
    allow_bitset: np.ndarray | None = None,
) -> np.ndarray:
    """Exact CPU `DC-MaxSim` scorer over FP32, FP16, or symmetric INT8 (`doc_scales`) document sub-vectors.

    Computes `S_DC(Q+, Q-, D) = MaxSim(Q+, D) - neg_weight * Agg_neg(max_{d in D} <q-, d>)`.
    Supports single-doc (`doc_offsets=None` -> `[0, N_toks]`) and ragged multi-doc corpora,
    single queries (`[D]` or `[Q+, D]` -> `[N_docs]`) and batched queries (`[N_q, Q+, D]` -> `[N_q, N_docs]`),
    plus `allow_ids` / `allow_mask` / `allow_bitset` filtering (`-1e30` on empty or disallowed docs).
    """
    alpha = _validate_neg_weight(neg_weight)
    eff_agg = validate_dc_neg_agg(neg_agg)
    d_arr = np.asarray(doc_vecs)
    if d_arr.ndim != 2:
        raise ValueError(f"doc_vecs must be 2D [N_toks, D], got shape {d_arr.shape}")
    n_toks, dim = int(d_arr.shape[0]), int(d_arr.shape[1])
    if dim <= 0:
        raise ValueError(f"doc_vecs embedding dim must be > 0, got {dim}")

    is_int8 = d_arr.dtype == np.int8
    scales_f32: np.ndarray | None = None
    if is_int8:
        if doc_scales is None:
            raise ValueError("doc_scales is required when doc_vecs has dtype int8")
        sc_raw = np.asarray(doc_scales)
        if sc_raw.dtype == np.bool_ or not (
            np.issubdtype(sc_raw.dtype, np.floating) or np.issubdtype(sc_raw.dtype, np.integer)
        ):
            raise ValueError(f"doc_scales must be numeric, got dtype={sc_raw.dtype}")
        scales_f32 = np.ascontiguousarray(sc_raw, dtype=np.float32)
        if scales_f32.ndim != 1 or int(scales_f32.shape[0]) != n_toks:
            raise ValueError(f"doc_scales must have shape ({n_toks},), got {scales_f32.shape}")
        if scales_f32.size > 0 and not bool(np.all(np.isfinite(scales_f32))):
            raise ValueError("doc_scales contains non-finite values (NaN or Inf)")
    else:
        if doc_scales is not None:
            raise ValueError("doc_scales is only valid when doc_vecs has dtype int8")
        if d_arr.dtype == np.bool_ or not np.issubdtype(d_arr.dtype, np.floating):
            raise ValueError(
                f"doc_vecs must have floating or int8 dtype, got {d_arr.dtype}"
            )
        if d_arr.size > 0 and not bool(np.all(np.isfinite(d_arr))):
            raise ValueError("doc_vecs contains non-finite values (NaN or Inf)")
        if (
            d_arr.size > 0
            and d_arr.dtype.itemsize > 4
            and float(np.max(np.abs(d_arr))) > float(np.finfo(np.float32).max)
        ):
            raise ValueError("doc_vecs contains values that overflow float32")

    offs = (
        np.array([0, n_toks], dtype=np.int32)
        if doc_offsets is None
        else _validate_doc_offsets(doc_offsets, n_toks)
    )
    n_docs = int(offs.size) - 1
    allow_bs, allowed_docs = _resolve_dc_allow_filter(allow_ids, allow_mask, allow_bitset, n_docs)
    qp_raw, qn_raw, was_single = _validate_dc_queries_raw(q_pos, q_neg, dim)
    qp = l2_normalize_f32(qp_raw) if normalize_queries else qp_raw
    qn = (
        (l2_normalize_f32(qn_raw) if normalize_queries else qn_raw)
        if qn_raw is not None
        else None
    )

    n_q = int(qp.shape[0])
    if n_q == 0 or n_docs == 0:
        empty = np.empty((n_q, n_docs), dtype=np.float32)
        return empty[0] if was_single else empty

    out = np.full((n_q, n_docs), np.float32(-1e30), dtype=np.float32)
    if allow_bs is not None:
        assert allowed_docs is not None
        active_docs = allowed_docs
    else:
        active_docs = np.arange(n_docs, dtype=np.int32)
    n_active = int(active_docs.size)
    if n_active == 0:
        return out[0] if was_single else out

    has_neg = qn is not None and alpha > 0.0 and int(qn.shape[1]) > 0
    q_pos_toks = int(qp.shape[1])
    chunk_toks = max(256, (16 << 20) // max(dim * 4, 1))

    # Walk active_docs in memory-bounded token chunks (<= 16 MiB float32 temporary matrix)
    a_starts = offs[active_docs]
    a_ends = offs[active_docs + 1]
    a_lens = a_ends - a_starts
    a_lens_list = a_lens.tolist()
    pos_idx = 0
    while pos_idx < n_active:
        tok_acc = 0
        end_idx = pos_idx
        while end_idx < n_active:
            doc_len = a_lens_list[end_idx]
            if end_idx > pos_idx and tok_acc + doc_len > chunk_toks:
                break
            tok_acc += doc_len
            end_idx += 1

        blk_docs = active_docs[pos_idx:end_idx]
        blk_lens = a_lens[pos_idx:end_idx]
        blk_offs = np.zeros((blk_docs.size + 1,), dtype=np.int32)
        np.cumsum(blk_lens, out=blk_offs[1:])
        if tok_acc > 0:
            blk_starts = a_starts[pos_idx:end_idx]
            blk_ends = a_ends[pos_idx:end_idx]
            if allow_bs is None:
                t0, t1 = int(blk_starts[0]), int(blk_ends[-1])
                d_slice = d_arr[t0:t1]
                sc_slice = scales_f32[t0:t1] if scales_f32 is not None else None
            else:
                spans = [
                    np.arange(int(s), int(e), dtype=np.int32)
                    for s, e in zip(blk_starts.tolist(), blk_ends.tolist())
                    if e > s
                ]
                flat_t = np.concatenate(spans)
                d_slice = d_arr[flat_t]
                sc_slice = scales_f32[flat_t] if scales_f32 is not None else None

            d_f32 = np.ascontiguousarray(d_slice, dtype=np.float32)
            if is_int8:
                assert sc_slice is not None
                with np.errstate(over="ignore"):
                    d_f32 *= sc_slice[:, None]
            if not bool(np.all(np.isfinite(d_f32))):
                raise ValueError("doc_vecs produced non-finite float32 values (overflow)")
            valid_blk = blk_lens > 0
            for qi in range(n_q):
                if q_pos_toks == 0:
                    s_pos_b = np.where(valid_blk, np.float32(0.0), np.float32(-1e30)).astype(
                        np.float32
                    )
                else:
                    pos_sims = (qp[qi] @ d_f32.T).astype(np.float32, copy=False)
                    s_pos_b = maxsim_aggregate_cpu(pos_sims, blk_offs)
                if not has_neg:
                    out[qi, blk_docs] = s_pos_b
                else:
                    assert qn is not None
                    neg_sims = (qn[qi] @ d_f32.T).astype(np.float32, copy=False)
                    s_neg_b = _maxsim_aggregate_with_mode_cpu(neg_sims, blk_offs, agg=eff_agg)
                    out[qi, blk_docs] = _combine_dc_scores(
                        s_pos_b, s_neg_b, alpha, valid_mask=valid_blk
                    )
        pos_idx = end_idx

    return out[0] if was_single else out


@lru_cache(maxsize=64)
def _build_q_center_fwht_pack_kernel(
    dim: int, *, output: Literal["full", "rotate", "signs", "planes4"] = "full"
) -> Any:
    mx = _resolve_use_metal(True)
    assert mx is not None
    validate_v3_dim(dim)
    if dim > 2048:
        raise ValueError(f"Metal query FWHT kernel supports dim <= 2048, got {dim}")
    n_blk = dim // 128
    half_d = dim // 2
    n_words = dim // 32
    inv_sqrt128 = 1.0 / math.sqrt(128.0)

    norm_store = "" if output in ("rotate", "planes4") else "q_norm[q_idx] = metal::sqrt(tot_sq);"
    src = f"""
    constexpr uint D = {dim}u;
    constexpr uint B = {n_blk}u;
    constexpr uint HALF_D = {half_d}u;
    constexpr uint N_WORDS = {n_words}u;
    constexpr float INV_SQRT128 = {inv_sqrt128:.10f}f;

    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint q_idx = threadgroup_position_in_grid.y;

    threadgroup float buf[D];
    threadgroup float tmp[D];
    threadgroup float sg_sq[8];
    threadgroup float sg_raw_sq[8];

    const size_t q_base = (size_t)q_idx * D;
    float local_sq = 0.0f;
    float local_raw_sq = 0.0f;
    for (uint i = tid; i < D; i += 256u) {{
        float qv = Q[q_base + i];
        float qc = qv - mu[i];
        local_sq = fma(qc, qc, local_sq);
        local_raw_sq = fma(qv, qv, local_raw_sq);
        buf[i] = qc * r1[i];
    }}
    float sg_sum = simd_sum(local_sq);
    float sg_raw_sum = simd_sum(local_raw_sq);
    if (lane == 0u) {{
        sg_sq[sg] = sg_sum;
        sg_raw_sq[sg] = sg_raw_sum;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {{
        float v = (lane < 8u) ? sg_sq[lane] : 0.0f;
        float vr = (lane < 8u) ? sg_raw_sq[lane] : 0.0f;
        float tot_sq = simd_sum(v);
        float tot_raw_sq = simd_sum(vr);
        if (lane == 0u) {{
            {norm_store}
            q_const[q_idx] = ((tot_raw_sq < 1e-12f) ? 0.5f : 1.0f) - 0.5f * tot_sq;
        }}
    }}

    """
    if output == "planes4":
        # Fused centering + 2-pass FWHT + 4-bit asymmetric RaBitQ plane packing (`fs-v1z4`).
        # Reuses buf[D] and sg_sq[8] in TG SRAM with zero global q_c_rot materialization.
        src += """
        for (uint block = sg; block < B; block += 8u) {
            uint base = 128u * block + lane;
            float4 v = vpack_h128(buf, base, lane) * INV_SQRT128;
            for (uint j = 0; j < 4u; ++j) {
                uint dst = (lane + 32u * j) * B + block;
                tmp[dst] = v[j] * r2[dst];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float local_max = 0.0f;
        for (uint block = sg; block < B; block += 8u) {
            uint base = 128u * block + lane;
            float4 v = vpack_h128(tmp, base, lane) * INV_SQRT128;
            #pragma unroll
            for (uint j = 0; j < 4u; ++j) {
                float val = v[j];
                buf[base + 32u * j] = val;
                float av = fabs(val);
                local_max = (vpack_is_nan_bits(av) || vpack_is_nan_bits(local_max)) ? NAN : max(local_max, av);
            }
        }
        const bool sg_nan = simd_any(vpack_is_nan_bits(local_max));
        const float sg_m = sg_nan ? NAN : simd_max(local_max);
        if (lane == 0u) sg_sq[sg] = sg_m;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float mv = (lane < 8u) ? sg_sq[lane] : 0.0f;
            const bool tg_nan = simd_any(vpack_is_nan_bits(mv));
            const float tot_max = tg_nan ? NAN : simd_max(mv);
            if (lane == 0u) {
                const float d_out = (tot_max >= 1e-12f) ? (tot_max / 15.0f) : 0.0f;
                q_delta[q_idx] = d_out;
                sg_raw_sq[0] = d_out;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float d_val = sg_raw_sq[0];
        const float safe_d = max(d_val, 1e-12f);
        const uint bit = 1u << lane;
        const size_t p_base = (size_t)q_idx * (4u * N_WORDS);
        for (uint block = sg; block < B; block += 8u) {
            const uint base = 128u * block + lane;
            #pragma unroll
            for (uint j = 0; j < 4u; ++j) {
                const float val = buf[base + 32u * j];
                uint k = 0u;
                if (d_val > 0.0f) {
                    const float scaled = metal::floor((val / safe_d + 15.0f) * 0.5f + 0.5f);
                    k = isfinite(scaled) ? uint(clamp(scaled, 0.0f, 15.0f)) : 0u;
                }
                const uint w = 4u * block + j;
                const uint w0 = simd_or((k & 1u) ? bit : 0u);
                const uint w1 = simd_or((k & 2u) ? bit : 0u);
                const uint w2 = simd_or((k & 4u) ? bit : 0u);
                const uint w3 = simd_or((k & 8u) ? bit : 0u);
                if (lane == 0u) {
                    q_planes[p_base + 0u * N_WORDS + w] = w0;
                    q_planes[p_base + 1u * N_WORDS + w] = w1;
                    q_planes[p_base + 2u * N_WORDS + w] = w2;
                    q_planes[p_base + 3u * N_WORDS + w] = w3;
                }
            }
        }
        """
        return mx.fast.metal_kernel(
            name=f"vpack_v3_q_fwht_planes4_d{dim}",
            input_names=["Q", "mu", "r1", "r2"],
            output_names=["q_planes", "q_delta", "q_const"],
            header=_METAL_COMMON_HEADER
            + _ORD32_METAL_HELPER
            + """
            inline float4 vpack_h128(threadgroup const float* data, uint base, uint lane) {
                float4 v(data[base], data[base + 32], data[base + 64], data[base + 96]);
                #pragma unroll
                for (ushort step = 1; step < 32; step <<= 1) {
                    float4 other = simd_shuffle_xor(v, step);
                    v = (lane & step) ? other - v : v + other;
                }
                v = float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
                return float4(v.xy + v.zw, v.xy - v.zw);
            }
            """,
            source=src,
        )
    if output != "full":
        if output == "rotate":
            store = "q_c_rot[q_base + base + 32u * j] = v[j] * INV_SQRT128;"
            names = ["q_c_rot", "q_const"]
        else:
            # The sign test uses the unscaled result, just as the full pack does.
            store = """
                uint word = simd_or(v[j] >= 0.0f ? (1u << lane) : 0u);
                if (lane == 0u) q_bits[(size_t)q_idx * N_WORDS + 4u * block + j] = word;
            """
            names = ["q_bits", "q_norm", "q_const"]
        # One SIMD group owns a block. Its 32 lanes hold four coordinates each.
        src += """
        for (uint block = sg; block < B; block += 8u) {
            uint base = 128u * block + lane;
            float4 v = vpack_h128(buf, base, lane) * INV_SQRT128;
            for (uint j = 0; j < 4u; ++j) {
                uint dst = (lane + 32u * j) * B + block;
                tmp[dst] = v[j] * r2[dst];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint block = sg; block < B; block += 8u) {
            uint base = 128u * block + lane;
            float4 v = vpack_h128(tmp, base, lane);
            for (uint j = 0; j < 4u; ++j) {
        """ + store + """
            }
        }
        """
        return mx.fast.metal_kernel(
            name=f"vpack_v3_q_fwht_{output}_d{dim}",
            input_names=["Q", "mu", "r1", "r2"],
            output_names=names,
            header=_METAL_COMMON_HEADER + """
            inline float4 vpack_h128(threadgroup const float* data, uint base, uint lane) {
                float4 v(data[base], data[base + 32], data[base + 64], data[base + 96]);
                #pragma unroll
                for (ushort step = 1; step < 32; step <<= 1) {
                    float4 other = simd_shuffle_xor(v, step);
                    v = (lane & step) ? other - v : v + other;
                }
                v = float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
                return float4(v.xy + v.zw, v.xy - v.zw);
            }
            """,
            source=src,
        )

    src += f"""
    for (uint step = 1u; step < 128u; step <<= 1) {{
        for (uint p = tid; p < HALF_D; p += 256u) {{
            uint b_id = p >> 6;
            uint p_in_b = p & 63u;
            uint blk = p_in_b / step;
            uint off = p_in_b % step;
            uint i0 = b_id * 128u + blk * (step << 1) + off;
            uint i1 = i0 + step;
            float a = buf[i0];
            float b = buf[i1];
            buf[i0] = a + b;
            buf[i1] = a - b;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    for (uint i = tid; i < D; i += 256u) {{
        uint b_id = i >> 7;
        uint k = i & 127u;
        uint dst = k * B + b_id;
        tmp[dst] = buf[i] * INV_SQRT128 * r2[dst];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint step = 1u; step < 128u; step <<= 1) {{
        for (uint p = tid; p < HALF_D; p += 256u) {{
            uint b_id = p >> 6;
            uint p_in_b = p & 63u;
            uint blk = p_in_b / step;
            uint off = p_in_b % step;
            uint i0 = b_id * 128u + blk * (step << 1) + off;
            uint i1 = i0 + step;
            float a = tmp[i0];
            float b = tmp[i1];
            tmp[i0] = a + b;
            tmp[i1] = a - b;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    for (uint i = tid; i < D; i += 256u) {{
        q_c_rot[q_base + i] = tmp[i] * INV_SQRT128;
    }}

    if (tid < N_WORDS) {{
        uint word = 0u;
        uint w_off = tid * 32u;
        #pragma unroll
        for (uint b = 0u; b < 32u; ++b) {{
            if (tmp[w_off + b] >= 0.0f) word |= (1u << b);
        }}
        q_bits[(size_t)q_idx * N_WORDS + tid] = word;
    }}
    """
    return mx.fast.metal_kernel(
        name=f"vpack_v3_q_fwht_pack_d{dim}",
        input_names=["Q", "mu", "r1", "r2"],
        output_names=["q_c_rot", "q_bits", "q_norm", "q_const"],
        header=_METAL_COMMON_HEADER,
        source=src,
    )


def _q_center_fwht_rotate_metal(q: Any, mu: Any, r1: Any, r2: Any) -> tuple[Any, Any]:
    """Rotate normalized query vectors and compute their scoring constants."""
    mx = _resolve_use_metal(True)
    assert mx is not None
    q = q[None, :] if q.ndim == 1 else q
    n, dim = q.shape
    validate_v3_dim(dim)
    if not n:
        return mx.zeros((0, dim), mx.float32), mx.zeros((0,), mx.float32)  # guard: allow-fp32
    # Dense scorers consume FP32 rotations and constants from the original packed kernel.
    rot, const = _build_q_center_fwht_pack_kernel(dim, output="rotate")(  # guard: allow-fp32
        inputs=[q.astype(mx.float32), mu, r1, r2],  # guard: allow-fp32
        output_shapes=[(n, dim), (n,)],
        output_dtypes=[mx.float32, mx.float32],  # guard: allow-fp32
        grid=(256, n, 1),
        threadgroup=(256, 1, 1),
    )
    return rot, const


def _q_center_fwht_signs_metal(q: Any, mu: Any, r1: Any, r2: Any) -> tuple[Any, Any, Any]:
    """Return only the packed signs, norms and constants consumed by the one-bit scorer."""
    mx = _resolve_use_metal(True)
    assert mx is not None
    n, dim = q.shape
    bits, norms, const = _build_q_center_fwht_pack_kernel(dim, output="signs")(  # guard: allow-fp32
        inputs=[q.astype(mx.float32), mu, r1, r2],  # guard: allow-fp32
        output_shapes=[(n, dim // 32), (n,), (n,)],
        output_dtypes=[mx.uint32, mx.float32, mx.float32],  # guard: allow-fp32
        grid=(256, n, 1),
        threadgroup=(256, 1, 1),
    )
    return bits, norms, const


def _q_center_fwht_4bq_metal(q: Any, mu: Any, r1: Any, r2: Any) -> tuple[Any, Any, Any]:
    """Single-launch fused query Sabin-Gray centering + 2-pass FWHT + 4-bit RaBitQ planes (`fs-v1z4`)."""
    mx = _resolve_use_metal(True)
    assert mx is not None
    q2 = q[None, :] if q.ndim == 1 else q
    n, dim = int(q2.shape[0]), validate_v3_dim(int(q2.shape[1]))
    n_words = dim // 32
    if n == 0:
        return (
            mx.zeros((0, 4, n_words), dtype=mx.uint32),
            mx.zeros((0,), dtype=mx.float32),  # guard: allow-fp32
            mx.zeros((0,), dtype=mx.float32),  # guard: allow-fp32
        )
    planes, delta, const = _build_q_center_fwht_pack_kernel(dim, output="planes4")(  # guard: allow-fp32
        inputs=[mx.contiguous(q2.astype(mx.float32)), mu, r1, r2],  # guard: allow-fp32
        output_shapes=[(n, 4, n_words), (n,), (n,)],
        output_dtypes=[mx.uint32, mx.float32, mx.float32],  # guard: allow-fp32
        grid=(256, n, 1),
        threadgroup=(256, 1, 1),
    )
    return planes, delta, const


def q_center_fwht_pack_metal(q_f32: Any, mu_f32: Any, r1_f32: Any, r2_f32: Any) -> tuple[Any, Any, Any, Any]:
    """Fused Metal query Sabin-Gray centering + 2-pass `H_128` FWHT + 1-bit sign pack."""
    mx = _resolve_use_metal(True)
    assert mx is not None
    q2 = q_f32[None, :] if q_f32.ndim == 1 else q_f32
    q_n, dim = int(q2.shape[0]), validate_v3_dim(int(q2.shape[1]))
    if q_n == 0:
        return (
            mx.zeros((0, dim), dtype=mx.float32),  # guard: allow-fp32
            mx.zeros((0, dim // 32), dtype=mx.uint32),
            mx.zeros((0,), dtype=mx.float32),  # guard: allow-fp32
            mx.zeros((0,), dtype=mx.float32),  # guard: allow-fp32
        )
    kern = _build_q_center_fwht_pack_kernel(dim)
    q_c_rot, q_bits, q_norm, q_const = kern(  # guard: allow-fp32
        inputs=[q2.astype(mx.float32), mu_f32, r1_f32, r2_f32],  # guard: allow-fp32
        output_shapes=[(q_n, dim), (q_n, dim // 32), (q_n,), (q_n,)],
        output_dtypes=[mx.float32, mx.uint32, mx.float32, mx.float32],
        grid=(256, q_n, 1),
        threadgroup=(256, 1, 1),
    )
    return q_c_rot, q_bits, q_norm, q_const


def gw1b_maxsim_score_metal(
    q_bits: Any,
    q_norm: Any,
    q_const: Any,
    d_bits: Any,
    d_norms_f16: Any,
    doc_offsets_i32: Any,
    dim: int,
    *,
    agg: DCNegAgg = "sum",
) -> Any:
    """Metal `gw1b_fwht` MaxSim scorer (`[Q_toks, W]` -> `[N_docs]` or `[N_q, Q_toks, W]` -> `[N_q, N_docs]`)."""
    mx = _resolve_use_metal(True)
    assert mx is not None
    if agg not in ("sum", "mean", "max"):
        raise ValueError(f"Unsupported agg {agg!r}; expected 'sum', 'mean', or 'max'")
    agg_max = agg == "max"
    n_docs = int(doc_offsets_i32.shape[0]) - 1
    is_batched = len(q_bits.shape) == 3
    if is_batched:
        n_q = int(q_bits.shape[0])
        total_q = int(q_bits.shape[1])
        if n_docs <= 0 or n_q <= 0:
            return mx.zeros((n_q, max(0, n_docs)), dtype=mx.float32)  # guard: allow-fp32
        nonempty = doc_offsets_i32[1:] > doc_offsets_i32[:-1]
        if total_q <= 0:
            row0 = mx.where(
                nonempty,
                mx.array(0.0, dtype=mx.float32),  # guard: allow-fp32
                mx.array(-1e30, dtype=mx.float32),  # guard: allow-fp32
            )
            return mx.broadcast_to(row0[None, :], (n_q, n_docs))
        if n_q == 1:
            res_1d = gw1b_maxsim_score_metal(
                q_bits[0], q_norm[0], q_const[0], d_bits, d_norms_f16, doc_offsets_i32, dim, agg=agg
            )
            return res_1d[None, :]
        kern = _build_gw1b_maxsim_batch_kernel(dim, agg_max=agg_max)
        n_qy_tg = (n_q + 3) // 4
        acc: Any | None = None
        nan_mx = mx.array(float("nan"), dtype=mx.float32)  # guard: allow-fp32
        neg_inf_mx = mx.array(-1e30, dtype=mx.float32)  # guard: allow-fp32
        nonempty_2d = nonempty[None, :]
        for st in range(0, total_q, 32):
            ed = min(st + 32, total_q)
            qb_pad, qt = _pad_q32_batch_mx(mx, q_bits[:, st:ed, :])
            qn_pad, _ = _pad_q32_batch_mx(mx, q_norm[:, st:ed])
            qc_pad, _ = _pad_q32_batch_mx(mx, q_const[:, st:ed])
            q_param = mx.array([qt, n_q], dtype=mx.uint32)
            (part,) = kern(  # guard: allow-fp32
                inputs=[qb_pad, qn_pad, qc_pad, d_bits, d_norms_f16, doc_offsets_i32, q_param],
                output_shapes=[(n_q, n_docs)],
                output_dtypes=[mx.float32],
                grid=(n_docs * 128, n_qy_tg, 1),
                threadgroup=(128, 1, 1),
            )
            if acc is None:
                acc = part
            elif agg_max:
                comb = mx.where(mx.isnan(acc) | mx.isnan(part), nan_mx, mx.maximum(acc, part))
                acc = mx.where(nonempty_2d, comb, neg_inf_mx)
            else:
                acc = mx.where(nonempty_2d, acc + part, neg_inf_mx)
        assert acc is not None
        if agg == "mean" and total_q > 1:
            acc = mx.where(nonempty_2d, acc / mx.array(float(total_q), dtype=mx.float32), neg_inf_mx)  # guard: allow-fp32
        return acc

    if n_docs <= 0:
        return mx.zeros((0,), dtype=mx.float32)  # guard: allow-fp32
    total_q = int(q_bits.shape[0])
    nonempty = doc_offsets_i32[1:] > doc_offsets_i32[:-1]
    if total_q <= 0:
        return mx.where(
            nonempty,
            mx.array(0.0, dtype=mx.float32),  # guard: allow-fp32
            mx.array(-1e30, dtype=mx.float32),  # guard: allow-fp32
        )

    kern = _build_gw1b_maxsim_kernel(dim, agg_max=agg_max)
    n_tg = (n_docs + 3) // 4
    acc = None
    nan_mx = mx.array(float("nan"), dtype=mx.float32)  # guard: allow-fp32
    neg_inf_mx = mx.array(-1e30, dtype=mx.float32)  # guard: allow-fp32
    for st in range(0, total_q, 32):
        ed = min(st + 32, total_q)
        qb_pad, qt = _pad_q32_mx(mx, q_bits[st:ed])
        qn_pad, _ = _pad_q32_mx(mx, q_norm[st:ed])
        qc_pad, _ = _pad_q32_mx(mx, q_const[st:ed])
        q_param = mx.array([qt], dtype=mx.uint32)
        (part,) = kern(  # guard: allow-fp32
            inputs=[qb_pad, qn_pad, qc_pad, d_bits, d_norms_f16, doc_offsets_i32, q_param],
            output_shapes=[(n_docs,)],
            output_dtypes=[mx.float32],
            grid=(n_tg * 128, 1, 1),
            threadgroup=(128, 1, 1),
        )
        if acc is None:
            acc = part
        elif agg_max:
            comb = mx.where(mx.isnan(acc) | mx.isnan(part), nan_mx, mx.maximum(acc, part))
            acc = mx.where(nonempty, comb, neg_inf_mx)
        else:
            acc = mx.where(nonempty, acc + part, neg_inf_mx)
    assert acc is not None
    if agg == "mean" and total_q > 1:
        acc = mx.where(nonempty, acc / mx.array(float(total_q), dtype=mx.float32), neg_inf_mx)  # guard: allow-fp32
    return acc


def _pq4d_q8_flat_grid(mx: Any, dim: int, batch: int, slabs: int) -> bool:
    # Use the actual chunk after scratch limiting. Small grids favor the original launch.
    if dim != 1024 or batch < 8 or slabs < 1024 or slabs * batch * 128 >= 2**31:
        return False
    return _pq4d_flat_grid_device(mx, include_m4pro_default=True)


def _pq4d_q16_flat_grid(mx: Any, dim: int, batch: int, slabs: int) -> bool:
    """Route `Q_CHUNK=16` MaxSim chunks to the query-serial 1D grid (`fs-6pnc`).

    Each query reads a 128-256 KiB LUT at D=512..1024. Paired Base M5 screens (`paired_valid=True`)
    measured 1.03x-1.61x at 2-8 queries and 1.68x-5.64x at 16-64 over 256 or more document slabs;
    one query is neutral and dimensions below 512 were not measured. M4 Pro stays opt-in via
    `FAST_SILICON_PQ4D_FLAT_GRID_M4PRO=1` until quiet M4 Pro paired certification completes.
    """
    if not 512 <= dim <= 1024 or batch < 2 or slabs < 256 or slabs * batch * 128 >= 2**31:
        return False
    return _pq4d_flat_grid_device(mx)


def pq4d_c16_maxsim_score_metal(
    q_c_rot: Any,
    q_const: Any,
    codebook_f32: Any,
    cb_half_n2: Any,
    codes_packed_u32: Any,
    doc_offsets_i32: Any,
    scale_bias_f16: Any | None = None,
    *,
    agg: DCNegAgg = "sum",
) -> Any:
    """Metal `pq4d_c16` MaxSim scorer (`[Q_toks, D]` -> `[N_docs]` or `[N_q, Q_toks, D]` -> `[N_q, N_docs]`)."""
    mx = _resolve_use_metal(True)
    assert mx is not None
    if agg not in ("sum", "mean", "max"):
        raise ValueError(f"Unsupported agg {agg!r}; expected 'sum', 'mean', or 'max'")
    agg_max = agg == "max"
    n_docs = int(doc_offsets_i32.shape[0]) - 1
    is_batched = len(q_c_rot.shape) == 3
    if not is_batched:
        q_c_rot = q_c_rot[None, :, :]
        q_const = q_const[None, :]
    n_q, total_q, dim = q_c_rot.shape
    validate_v3_dim(dim)
    if n_docs <= 0 or n_q <= 0:
        empty = mx.zeros((n_q, max(0, n_docs)), dtype=mx.float32)  # guard: allow-fp32
        return empty if is_batched else empty[0]
    nonempty = doc_offsets_i32[1:] > doc_offsets_i32[:-1]
    if total_q <= 0:
        row0 = mx.where(
            nonempty,
            mx.array(0.0, dtype=mx.float32),  # guard: allow-fp32
            mx.array(-1e30, dtype=mx.float32),  # guard: allow-fp32
        )
        return mx.broadcast_to(row0[None, :], (n_q, n_docs)) if is_batched else row0
    g = dim // 4
    use_sb = scale_bias_f16 is not None
    q_tile = 8 if total_q <= 8 else 16
    lut_kern = _build_pq4d_c16_maxsim_lut_kernel(dim, subtract_cb_half_n2=not use_sb, q_tile=q_tile)
    lut_grid_x = ((g * q_tile + 255) // 256) * 256
    n_tg = (n_docs + 3) // 4
    nan_mx = mx.array(float("nan"), dtype=mx.float32)  # guard: allow-fp32
    neg_inf_mx = mx.array(-1e30, dtype=mx.float32)  # guard: allow-fp32
    nonempty_2d = nonempty[None, :]
    q_batch_cap = 64
    out_chunks: list[Any] = []
    for q0 in range(0, n_q, q_batch_cap):
        q1 = min(q0 + q_batch_cap, n_q)
        b_q = q1 - q0
        if q_tile == 8:
            flat_grid = _pq4d_q8_flat_grid(mx, dim, b_q, n_tg)
            kern = _build_pq4d_c16_maxsim_q8_kernel(dim, use_sb, agg_max, flat_grid=flat_grid)
        else:
            flat_grid = _pq4d_q16_flat_grid(mx, dim, b_q, n_tg)
            kern = _build_pq4d_c16_maxsim_kernel(dim, use_sb, agg_max, flat_grid=flat_grid)
        grid = (n_tg * 128 * b_q, 1, 1) if flat_grid else (n_tg * 128, b_q, 1)
        acc: Any | None = None
        for st in range(0, total_q, q_tile):
            ed = min(st + q_tile, total_q)
            q_pad, qt = _pad_query_batch_mx(mx, q_c_rot[q0:q1, st:ed, :], q_tile)
            qc_pad, _ = _pad_query_batch_mx(mx, q_const[q0:q1, st:ed], q_tile)
            lut_inputs = [q_pad, codebook_f32] if use_sb else [q_pad, codebook_f32, cb_half_n2]
            (t_t_f32,) = lut_kern(  # guard: allow-fp32
                inputs=lut_inputs,
                output_shapes=[(b_q, g, 16, q_tile)],
                output_dtypes=[mx.float32],
                grid=(lut_grid_x, b_q, 1),
                threadgroup=(256, 1, 1),
            )
            q_param = mx.array([qt], dtype=mx.uint32)
            k_inputs = [t_t_f32, qc_pad, codes_packed_u32, doc_offsets_i32, q_param]
            if use_sb:
                k_inputs.append(scale_bias_f16)
            (part,) = kern(  # guard: allow-fp32
                inputs=k_inputs,
                output_shapes=[(b_q, n_docs)],
                output_dtypes=[mx.float32],
                grid=grid,
                threadgroup=(128, 1, 1),
            )
            if acc is None:
                acc = part
            elif agg_max:
                comb = mx.where(mx.isnan(acc) | mx.isnan(part), nan_mx, mx.maximum(acc, part))
                acc = mx.where(nonempty_2d, comb, neg_inf_mx)
            else:
                acc = mx.where(nonempty_2d, acc + part, neg_inf_mx)
        assert acc is not None
        if agg == "mean" and total_q > 1:
            acc = mx.where(nonempty_2d, acc / mx.array(float(total_q), dtype=mx.float32), neg_inf_mx)  # guard: allow-fp32
        out_chunks.append(acc)
    scores = out_chunks[0] if len(out_chunks) == 1 else mx.concatenate(out_chunks, axis=0)
    return scores if is_batched else scores[0]


@lru_cache(maxsize=32)
def _build_fp16_maxsim_rerank_kernel(dim: int, q_tile: int = 32, *, grouped9: bool = False) -> Any:
    """Coalesced `simdgroup_half8x8 -> simdgroup_float8x8` batched FP16 MaxSim rerank kernel (`fs-ux5e`).

    - `q_tile=16`: 4 simdgroups (128 threads) tile `Q[16] x J[32]` (`8.75 KiB` TG SRAM).
    - `q_tile=32`: 4 simdgroups (128 threads) tile `Q[32] x J[16]` (`8.75 KiB` TG SRAM).
    Zero padding buffers, zero `const device` casts, 0 B AGX stack spill on Apple9 & Apple10.
    """
    mx = _resolve_use_metal(True)
    assert mx is not None
    d = validate_v3_dim(dim)
    if q_tile not in (16, 32):
        raise ValueError(f"q_tile must be 16 or 32, got {q_tile}")
    j_tile = 32 if q_tile == 16 else 16

    if grouped9:
        load_docs = """
                const size_t base = (size_t)(j + (int)r) * D + k + col;
                const uint lower = low[base / 8u];
                const float scale = float(scales[base / 16u]);
                #pragma unroll
                for (uint u = 0u; u < 8u; ++u) {
                    const int value = 2 * int(high[base + u]) + int((lower >> u) & 1u);
                    d_sh[dst + u] = half(float(value) * scale);
                }
        """
        doc_inputs = ["high", "low", "scales"]
    else:
        load_docs = """
                auto d_src = doc_toks_f16 + (size_t)(j + (int)r) * D + k + col;
                #pragma unroll
                for (uint u = 0u; u < 8u; ++u) d_sh[dst + u] = d_src[u];
        """
        doc_inputs = ["doc_toks_f16"]

    if q_tile == 16:
        mma_and_store = """
        const uint sg_q = sg & 1u;
        const uint sg_j = sg >> 1;
        simdgroup_float8x8 acc0(0.0f);
        simdgroup_float8x8 acc1(0.0f);

        for (uint k = 0u; k < D; k += BK) {
            {
                const uint r = tid >> 3;
                const uint col = (tid & 7u) * 8u;
                const bool q_ok = (r < Q_TOKS);
                const uint q_tok = Q_OFF + (q_ok ? r : 0u);
                auto q_src = Q_f16 + ((size_t)qi * Q_STRIDE + q_tok) * D + k + col;
                const uint dst = r * BK_PAD + col;
                if (q_ok) {
                    #pragma unroll
                    for (uint u = 0u; u < 8u; ++u) q_sh[dst + u] = q_src[u];
                } else {
                    #pragma unroll
                    for (uint u = 0u; u < 8u; ++u) q_sh[dst + u] = half(0.0h);
                }
            }
            #pragma unroll
            for (uint p = 0u; p < 2u; ++p) {
                const uint r = p * 16u + (tid >> 3);
                const uint col = (tid & 7u) * 8u;
                const bool d_ok = (r < tile_j);
                const uint dst = r * BK_PAD + col;
                if (d_ok) {
                    """ + load_docs + """
                } else {
                    #pragma unroll
                    for (uint u = 0u; u < 8u; ++u) d_sh[dst + u] = half(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint ks = 0u; ks < BK; ks += 8u) {
                simdgroup_half8x8 mq, md0, md1;
                simdgroup_load(mq,  q_sh + (sg_q * 8u) * BK_PAD + ks, BK_PAD);
                simdgroup_load(md0, d_sh + (sg_j * 16u + 0u) * BK_PAD + ks, BK_PAD, ulong2(0, 0), true);
                simdgroup_load(md1, d_sh + (sg_j * 16u + 8u) * BK_PAD + ks, BK_PAD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc0, mq, md0, acc0);
                simdgroup_multiply_accumulate(acc1, mq, md1, acc1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(acc0, s_sh + (sg_q * 8u) * 32u + (sg_j * 16u + 0u), 32u);
        simdgroup_store(acc1, s_sh + (sg_q * 8u) * 32u + (sg_j * 16u + 8u), 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < Q_TOKS) {
            const uint base = tid * 32u;
            for (uint t = 0u; t < tile_j; ++t) {
                const float v = s_sh[base + t];
                my_max = (isnan(v) || v > my_max) ? v : my_max;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        """
    else:
        mma_and_store = """
        simdgroup_float8x8 acc0(0.0f);
        simdgroup_float8x8 acc1(0.0f);

        for (uint k = 0u; k < D; k += BK) {
            #pragma unroll
            for (uint p = 0u; p < 2u; ++p) {
                const uint r = p * 16u + (tid >> 3);
                const uint col = (tid & 7u) * 8u;
                const bool q_ok = (r < Q_TOKS);
                const uint q_tok = Q_OFF + (q_ok ? r : 0u);
                auto q_src = Q_f16 + ((size_t)qi * Q_STRIDE + q_tok) * D + k + col;
                const uint dst = r * BK_PAD + col;
                if (q_ok) {
                    #pragma unroll
                    for (uint u = 0u; u < 8u; ++u) q_sh[dst + u] = q_src[u];
                } else {
                    #pragma unroll
                    for (uint u = 0u; u < 8u; ++u) q_sh[dst + u] = half(0.0h);
                }
            }
            {
                const uint r = tid >> 3;
                const uint col = (tid & 7u) * 8u;
                const bool d_ok = (r < tile_j);
                const uint dst = r * BK_PAD + col;
                if (d_ok) {
                    """ + load_docs + """
                } else {
                    #pragma unroll
                    for (uint u = 0u; u < 8u; ++u) d_sh[dst + u] = half(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint ks = 0u; ks < BK; ks += 8u) {
                simdgroup_half8x8 mq, md0, md1;
                simdgroup_load(mq,  q_sh + (sg * 8u) * BK_PAD + ks, BK_PAD);
                simdgroup_load(md0, d_sh + 0u * BK_PAD + ks, BK_PAD, ulong2(0, 0), true);
                simdgroup_load(md1, d_sh + 8u * BK_PAD + ks, BK_PAD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc0, mq, md0, acc0);
                simdgroup_multiply_accumulate(acc1, mq, md1, acc1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(acc0, s_sh + (sg * 8u) * 16u + 0u, 16u);
        simdgroup_store(acc1, s_sh + (sg * 8u) * 16u + 8u, 16u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < Q_TOKS) {
            const uint base = tid * 16u;
            for (uint t = 0u; t < tile_j; ++t) {
                const float v = s_sh[base + t];
                my_max = (isnan(v) || v > my_max) ? v : my_max;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        """

    src = f"""
    constexpr uint D = {d}u;
    constexpr uint Q_TILE = {q_tile}u;
    constexpr uint J_TILE = {j_tile}u;
    constexpr uint BK = 64u;
    constexpr uint BK_PAD = 72u;

    const uint Q_TOKS = q_toks_param[0];
    const uint B_Q = q_toks_param[1];
    const uint TOP_R = q_toks_param[2];
    const uint Q_STRIDE = q_toks_param[3];
    const uint Q_OFF = q_toks_param[4];
    const uint N_DOCS = (uint)doc_offsets_shape[0] - 1u;

    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint ci = threadgroup_position_in_grid.x;
    const uint qi = threadgroup_position_in_grid.y;
    if (qi >= B_Q || ci >= TOP_R) return;

    const size_t out_i = (size_t)qi * TOP_R + ci;
    const uint d = cand_docs[out_i];
    if (d >= N_DOCS) {{
        if (tid == 0u) cand_scores[out_i] = -1e30f;
        return;
    }}
    const int j0 = doc_offsets[d];
    const int j1 = doc_offsets[d + 1u];
    if (j1 <= j0) {{
        if (tid == 0u) cand_scores[out_i] = -1e30f;
        return;
    }}

    threadgroup half q_sh[Q_TILE * BK_PAD];
    threadgroup half d_sh[J_TILE * BK_PAD];
    threadgroup float s_sh[512];

    float my_max = -1e30f;

    for (int j = j0; j < j1; j += (int)J_TILE) {{
        const uint tile_j = (uint)min((int)J_TILE, j1 - j);
{mma_and_store}
    }}

    if (sg == 0u) {{
        const float total = simd_sum((lane < Q_TOKS) ? my_max : 0.0f);
        if (lane == 0u) cand_scores[out_i] = total;
    }}
    """
    return mx.fast.metal_kernel(
        name=f"vpack_v3_{'grouped9' if grouped9 else 'fp16'}_maxsim_rerank_mma_qt{q_tile}_d{d}",
        input_names=["Q_f16", *doc_inputs, "doc_offsets", "cand_docs", "q_toks_param"],
        output_names=["cand_scores"],
        header=_METAL_COMMON_HEADER,
        source=src,
    )


@lru_cache(maxsize=4)
def _build_fp16_maxsim_sims_reduce_kernel() -> Any:
    """Coalesced ragged segment-max + query-token sum over `[B_q, Q_toks, N_toks]` FP16 sims (`fs-ux5e`).

    4 simdgroups (128 threads) per threadgroup; each simdgroup reduces 1 `(qi, doc)` pair with
    contiguous 32-lane coalesced reads across `[j0, j1)` and IEEE-754 NaN-propagating `simd_max`.
    0 B TG SRAM, 0 B AGX stack spill, `const_device_violation=False` on Apple9 & Apple10.
    """
    mx = _resolve_use_metal(True)
    assert mx is not None
    src = """
    const uint B_Q = params[0];
    const uint Q_TOKS = params[1];
    const uint N_DOCS = params[2];
    const uint N_TOKS = params[3];

    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint d = threadgroup_position_in_grid.x * 4u + sg;
    const uint qi = threadgroup_position_in_grid.y;
    if (qi >= B_Q || d >= N_DOCS) return;

    const size_t out_i = (size_t)qi * N_DOCS + d;
    const int j0 = doc_offsets[d];
    const int j1 = doc_offsets[d + 1u];
    if (j1 <= j0) {
        if (lane == 0u) doc_scores[out_i] = -1e30f;
        return;
    }

    const size_t q_base = (size_t)qi * Q_TOKS;
    float total = 0.0f;
    for (uint qt = 0u; qt < Q_TOKS; ++qt) {
        auto s_row = sims_f16 + (q_base + qt) * N_TOKS;
        float m = -1e30f;
        for (int j = j0 + (int)lane; j < j1; j += 32) {
            const float v = float(s_row[j]);
            m = (isnan(v) || v > m) ? v : m;
        }
        #pragma unroll
        for (ushort off = 16u; off >= 1u; off >>= 1u) {
            const float ov = simd_shuffle_xor(m, off);
            m = (isnan(m) || isnan(ov)) ? NAN : max(m, ov);
        }
        if (lane == 0u) total += m;
    }
    if (lane == 0u) doc_scores[out_i] = total;
    """
    return mx.fast.metal_kernel(
        name="vpack_v3_fp16_maxsim_sims_reduce",
        input_names=["sims_f16", "doc_offsets", "params"],
        output_names=["doc_scores"],
        header=_METAL_COMMON_HEADER,
        source=src,
    )


_APPLE10_GPU_CACHE: weakref.WeakKeyDictionary[Any, bool] = weakref.WeakKeyDictionary()


def _is_apple10_gpu(mx: Any) -> bool:
    """Return True when `mx` targets an Apple10+ (M5+ NAX) GPU (weak-cached per MLX module)."""
    try:
        cached = _APPLE10_GPU_CACHE.get(mx)
    except TypeError:
        cached = None
    if cached is not None:
        return cached
    fn = getattr(mx, "device_info", None)
    if not callable(fn):
        return False
    try:
        info = fn()
        arch = str(info.get("architecture", "")).lower()
        name = str(info.get("device_name", "")).lower()
        res = ("apple m5" in name) or ("apple m6" in name) or ("g17" in arch) or ("g18" in arch)
    except Exception:
        res = False
    try:
        _APPLE10_GPU_CACHE[mx] = res
    except TypeError:
        pass
    return res


def _direct_fp16_maxsim_metal(
    mx: Any,
    q_f16_3d: Any,
    doc_toks_f16: Any,
    doc_offsets_i32: Any,
    *,
    max_scratch_bytes: int = _MAXSIM_METAL_SCRATCH_CAP_BYTES,
) -> Any:
    """Exact small-corpus GPU FP16 MaxSim (`mx.matmul` + ragged segment-max+sum) capped at `<= 64 MiB` sims (`fs-ux5e`)."""
    b_q, q_toks, dim = int(q_f16_3d.shape[0]), int(q_f16_3d.shape[1]), int(q_f16_3d.shape[2])
    n_toks = int(doc_toks_f16.shape[0])
    n_docs = max(0, int(doc_offsets_i32.shape[0]) - 1)
    if b_q == 0 or n_docs == 0:
        return mx.zeros((b_q, n_docs), dtype=mx.float32)  # guard: allow-fp32
    doc_offs_c = mx.contiguous(doc_offsets_i32)
    if q_toks == 0 or n_toks == 0:
        nonempty = doc_offs_c[1:] > doc_offs_c[:-1]
        row0 = mx.where(
            nonempty,
            mx.array(0.0 if q_toks == 0 else -1e30, dtype=mx.float32),  # guard: allow-fp32
            mx.array(-1e30, dtype=mx.float32),  # guard: allow-fp32
        )
        return mx.broadcast_to(row0[None, :], (b_q, n_docs))

    kern = _build_fp16_maxsim_sims_reduce_kernel()
    n_tg_x = (n_docs + 3) // 4
    # sims_f16 uses 2 bytes/elem; cap strictly <= max_scratch_bytes (64 MiB default)
    max_elems = max(1, int(max_scratch_bytes) // 2)
    per_q_elems = q_toks * n_toks
    q_c = mx.contiguous(q_f16_3d if q_f16_3d.dtype == mx.float16 else q_f16_3d.astype(mx.float16))
    d_f16 = doc_toks_f16 if doc_toks_f16.dtype == mx.float16 else doc_toks_f16.astype(mx.float16)
    d_t = d_f16.T

    if per_q_elems <= max_elems:
        b_chunk = max(1, min(b_q, max_elems // per_q_elems))
        chunks: list[Any] = []
        for q0 in range(0, b_q, b_chunk):
            q1 = min(q0 + b_chunk, b_q)
            cb = q1 - q0
            q_sub = q_c if (q0 == 0 and q1 == b_q) else q_c[q0:q1]
            sims = mx.matmul(q_sub.reshape(cb * q_toks, dim), d_t)
            params = mx.array([cb, q_toks, n_docs, n_toks], dtype=mx.uint32)
            (sc_chunk,) = kern(  # guard: allow-fp32
                inputs=[sims, doc_offs_c, params],
                output_shapes=[(cb, n_docs)],
                output_dtypes=[mx.float32],
                grid=(n_tg_x * 128, cb, 1),
                threadgroup=(128, 1, 1),
            )
            if b_chunk < b_q:
                mx.eval(sc_chunk)  # guard: allow-eval
            chunks.append(sc_chunk)
        return chunks[0] if len(chunks) == 1 else mx.concatenate(chunks, axis=0)

    qt_chunk = max(1, max_elems // n_toks)
    nonempty_2d = (doc_offs_c[1:] > doc_offs_c[:-1])[None, :]
    neg_inf_mx = mx.array(-1e30, dtype=mx.float32)  # guard: allow-fp32
    row_chunks: list[Any] = []
    for qi in range(b_q):
        acc: Any | None = None
        for qt0 in range(0, q_toks, qt_chunk):
            qt1 = min(qt0 + qt_chunk, q_toks)
            cqt = qt1 - qt0
            sims = mx.matmul(q_c[qi, qt0:qt1, :], d_t)
            params = mx.array([1, cqt, n_docs, n_toks], dtype=mx.uint32)
            (part,) = kern(  # guard: allow-fp32
                inputs=[sims, doc_offs_c, params],
                output_shapes=[(1, n_docs)],
                output_dtypes=[mx.float32],
                grid=(n_tg_x * 128, 1, 1),
                threadgroup=(128, 1, 1),
            )
            acc = part if acc is None else mx.where(nonempty_2d, acc + part, neg_inf_mx)
            mx.eval(acc)  # guard: allow-eval
        assert acc is not None
        row_chunks.append(acc)
    return row_chunks[0] if len(row_chunks) == 1 else mx.concatenate(row_chunks, axis=0)


@lru_cache(maxsize=16)
def _build_fp16_dense_rerank_batch_kernel(dim: int) -> Any:
    """Zero-copy batched FP16 Dense rerank kernel (`0 B` `[Q, R, D]` gather buffer, `fs-bxwc`)."""
    mx = _resolve_use_metal(True)
    assert mx is not None
    d_valid = validate_v3_dim(dim)
    n_h4 = d_valid // 4
    src = f"""
    constexpr uint D = {d_valid}u;
    constexpr uint N_H4 = {n_h4}u;
    const uint Q_TOT = (uint)Q_f16_shape[0];
    const uint R_TOT = (uint)cand_idx_shape[1];
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint r = threadgroup_position_in_grid.x * 4u + sg;
    const uint qi = threadgroup_position_in_grid.y;
    if (qi >= Q_TOT || r >= R_TOT) return;

    const uint doc_id = cand_idx[(size_t)qi * R_TOT + r];
    auto q_row = Q_f16 + (size_t)qi * D;
    auto d_row = docs_f16 + (size_t)doc_id * D;

    float acc = 0.0f;
    #pragma unroll(4)
    for (uint i = lane; i < N_H4; i += 32u) {{
        const uint off = i * 4u;
        float4 qv = float4(q_row[off + 0u], q_row[off + 1u], q_row[off + 2u], q_row[off + 3u]);
        float4 dv = float4(d_row[off + 0u], d_row[off + 1u], d_row[off + 2u], d_row[off + 3u]);
        acc = fma(qv.x, dv.x, acc);
        acc = fma(qv.y, dv.y, acc);
        acc = fma(qv.z, dv.z, acc);
        acc = fma(qv.w, dv.w, acc);
    }}
    float tot = simd_sum(acc);
    if (lane == 0u) {{
        cand_scores[(size_t)qi * R_TOT + r] = tot;
    }}
    """
    return mx.fast.metal_kernel(
        name=f"vpack_v3_fp16_dense_rerank_batch_d{d_valid}",
        input_names=["Q_f16", "docs_f16", "cand_idx"],
        output_names=["cand_scores"],
        header=_METAL_COMMON_HEADER,
        source=src,
    )


def rerank_dense_fp16_batch_metal(
    q_f16: Any,
    docs_f16: Any,
    cand_idx_u32: Any,
    dim: int,
) -> Any:
    """Zero-copy batched FP16 dot-product rerank for `[Q, R]` candidate IDs -> `[Q, R]` float32 (`fs-bxwc`)."""
    mx = _resolve_use_metal(True)
    assert mx is not None
    n_q, n_r = int(cand_idx_u32.shape[0]), int(cand_idx_u32.shape[1])
    if n_q == 0 or n_r == 0:
        return mx.zeros((n_q, n_r), dtype=mx.float32)  # guard: allow-fp32
    kern = _build_fp16_dense_rerank_batch_kernel(dim)
    n_tg_x = (n_r + 3) // 4
    (scores,) = kern(  # guard: allow-fp32
        inputs=[mx.contiguous(q_f16), docs_f16, mx.contiguous(cand_idx_u32.astype(mx.uint32))],
        output_shapes=[(n_q, n_r)],
        output_dtypes=[mx.float32],
        grid=(n_tg_x * 128, n_q, 1),
        threadgroup=(128, 1, 1),
    )
    return scores


def _desc_key32_mlx(mx: Any, scores: Any) -> Any:
    """Device twin of `desc_score_key_u32`: ascending uint32 order is `np.lexsort(-score)` order."""
    u32 = mx.uint32
    bits = scores.view(u32)
    mag = bits & mx.array(0x7FFFFFFF, dtype=u32)
    key = mx.where(bits > mx.array(0x80000000, dtype=u32), bits, mx.array(0x7FFFFFFF, dtype=u32) - mag)
    return mx.where(mag > mx.array(0x7F800000, dtype=u32), mx.array(0xFFFFFFFF, dtype=u32), key)


# Final ordered top-K on the GPU for batched search (`fs-n7un` Parts B/C).
# "kernel" (single-load register-sorted simdgroup / 48-96 B TG-SRAM Metal
# kernel) is the default; "off" keeps host `exact_topk_rows` and "mlx" runs
# packed uint64 keys + `mx.argsort`.
FINAL_TOPK_METAL: str = "kernel"
FINAL_TOPK_METAL_MIN_ROWS: int = 1
_FINAL_TOPK_METAL_MAX_K: int = 64
# Cap default kernel dispatch to the register-resident layouts (R <= 1024); larger R uses
# O(K*R) streaming scans (`m0`) so default calls fall back to O(R + K log K) host `exact_topk_rows`.
FINAL_TOPK_METAL_MAX_COLS: int = 1024
_INVALID_ID_U32: int = 0xFFFFFFFF

_FINAL_TOPK_METAL_HEADER: str = r"""
// Ascending order == np.lexsort(-score) order: -0.0 ties +0.0, every NaN last.
inline uint vpack_desc_key32(float x) {
    const uint b = as_type<uint>(x);
    const uint mag = b & 0x7FFFFFFFu;
    if (mag > 0x7F800000u) return 0xFFFFFFFFu;
    return (b > 0x80000000u) ? b : (0x7FFFFFFFu - mag);
}

inline bool vpack_key_less(uint ah, uint al, uint ap, uint bh, uint bl, uint bp) {
    return ah < bh || (ah == bh && (al < bl || (al == bl && ap < bp)));
}

inline bool vpack_pair_less(ulong ak, uint ap, ulong bk, uint bp) {
    return ak < bk || (ak == bk && ap < bp);
}

inline void vpack_cswap(thread ulong &ak, thread uint &ap, thread ulong &bk, thread uint &bp) {
    if (vpack_pair_less(bk, bp, ak, ap)) {
        const ulong tk = ak; ak = bk; bk = tk;
        const uint tp = ap; ap = bp; bp = tp;
    }
}
"""


def _final_topk_layout(n_cols: int) -> tuple[int, int]:
    """Return `(threadgroup_size, items_per_thread)` for a row of `n_cols` candidates.

    `items_per_thread in (1, 2, 4)` caches the row in registers with one coalesced
    load and sorts locally (`0 B` TG-SRAM for `tg=32`, `48 B` ping-pong for
    `tg=64`, `96 B` ping-pong for `tg=128`, `192 B` ping-pong for `tg=256`).
    `items_per_thread == 0` streams arbitrary `n_cols > 1024` across 4 simdgroups.
    """
    if n_cols <= 32:
        return 32, 1
    if n_cols <= 64:
        return 32, 2
    if n_cols <= 128:
        return 32, 4
    if n_cols <= 256:
        return 64, 4
    if n_cols <= 512:
        return 128, 4
    if n_cols <= 1024:
        return 256, 4
    return 128, 0


@lru_cache(maxsize=128)
def _build_final_topk_kernel(
    k: int,
    tg_size: int,
    items_per_thread: int,
    *,
    drop_invalid: bool,
    signed_ids: bool,
    pos_ids: bool,
    stage1_nan_first: bool = False,
    out_i64: bool = False,
) -> Any:
    """Emit the `k` smallest `(score key, id key, column)` triples per row in order.

    Matches per-row `np.lexsort((ids, -scores))[:k]` (stable on exact
    duplicates via the column). `items_per_thread in (1, 2, 4)` performs a
    single coalesced load per candidate into sorted scalar registers (zero
    repeat global scans, zero stack spill); `items_per_thread == 0` streams
    rows wider than 1024. With `stage1_nan_first`, rows containing NaNs match
    the IVF Stage-1 `argpartition` (NaN ranked first) followed by host
    `lexsort` (NaN ranked last) in a single pass with zero extra TG-SRAM.
    """
    mx = _resolve_use_metal(True)
    assert mx is not None
    n_sg = tg_size // 32
    id_of = "(j)" if pos_ids else "uint(ids[base + (j)])"
    keep = "id != 0xFFFFFFFFu" if drop_invalid else "true"
    pad_id = "-1L" if out_i64 else "0xFFFFFFFFu"
    if out_i64:
        out_id_expr = "long(int(x))" if signed_ids else "long(x)"
    else:
        out_id_expr = "(x)"

    tg_decl = (
        f"    threadgroup uint tg_h[{2 * n_sg}];\n"
        f"    threadgroup uint tg_l[{2 * n_sg}];\n"
        f"    threadgroup uint tg_p[{2 * n_sg}];\n"
        if n_sg > 1
        else ""
    )

    if n_sg > 1:
        reduce_sg = f"""
        const uint bank = (t & 1u) * {n_sg}u;
        if (lane == 0u) {{
            tg_h[bank + sg] = b_h;
            tg_l[bank + sg] = b_l;
            tg_p[bank + sg] = b_p;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint w_h = tg_h[bank], w_l = tg_l[bank], w_p = tg_p[bank];
        for (uint s = 1u; s < {n_sg}u; ++s) {{
            const uint sh = tg_h[bank + s], sl = tg_l[bank + s], sp = tg_p[bank + s];
            if (vpack_key_less(sh, sl, sp, w_h, w_l, w_p)) {{
                w_h = sh;
                w_l = sl;
                w_p = sp;
            }}
        }}"""
        nan_reduce = f"""
        uint sg_nan = simd_sum(local_nan);
        uint sg_val = simd_sum(local_val);
        if (lane == 0u) {{
            tg_h[sg] = sg_nan;
            tg_l[sg] = sg_val;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint tot_nan = 0u, tot_val = 0u;
        for (uint s = 0u; s < {n_sg}u; ++s) {{
            tot_nan += tg_h[s];
            tot_val += tg_l[s];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);"""
    else:
        reduce_sg = (
            "\n        const uint w_h = b_h, w_l = b_l, w_p = b_p;"
            if items_per_thread == 0
            else "\n        const uint w_p = b_p;"
        )
        nan_reduce = """
        const uint tot_nan = simd_sum(local_nan);
        const uint tot_val = simd_sum(local_val);"""

    simd_min = """
        for (ushort off = 16; off > 0; off >>= 1) {
            const uint o_h = simd_shuffle_xor(b_h, off);
            const uint o_l = simd_shuffle_xor(b_l, off);
            const uint o_p = simd_shuffle_xor(b_p, off);
            if (vpack_key_less(o_h, o_l, o_p, b_h, b_l, b_p)) {
                b_h = o_h;
                b_l = o_l;
                b_p = o_p;
            }
        }"""

    emit_or_pad = f"""
        if (w_p == EMPTY_P) {{
            if (tid == 0u) {{
                for (uint u = t; u < K; ++u) {{
                    out_ids[obase + u] = {pad_id};
                    out_scores[obase + u] = -1e30f;
                }}
            }}
            return;
        }}
        if (tid == 0u) {{
            out_ids[obase + t] = OUT_ID(ID_OF(w_p));
            out_scores[obase + t] = scores[base + w_p];
        }}"""

    if items_per_thread > 0:
        m_items = items_per_thread
        decls = "\n".join(
            f"    ulong k{i} = EMPTY_K; uint p{i} = EMPTY_P;" for i in range(m_items)
        )
        nan_init = "    uint local_nan = 0u, local_val = 0u;" if stage1_nan_first else ""
        nan_acc = (
            "\n                local_val += 1u;\n                if (h == 0xFFFFFFFFu) local_nan += 1u;"
            if stage1_nan_first
            else ""
        )
        loads = "\n".join(
            f"""    {{
        const uint j = tid + {i * tg_size}u;
        if (j < R) {{
            const uint id = ID_OF(j);
            if ({keep}) {{
                const uint h = vpack_desc_key32(scores[base + j]);
                const uint l = ID_KEY(id);
                k{i} = (ulong(h) << 32) | ulong(l);
                p{i} = j;{nan_acc}
            }}
        }}
    }}"""
            for i in range(m_items)
        )
        if m_items == 1:
            sort_net = ""
            pop_stmt = "k0 = EMPTY_K; p0 = EMPTY_P;"
        elif m_items == 2:
            sort_net = "    vpack_cswap(k0, p0, k1, p1);"
            pop_stmt = "k0 = k1; p0 = p1; k1 = EMPTY_K; p1 = EMPTY_P;"
        elif m_items == 4:
            sort_net = (
                "    vpack_cswap(k0, p0, k1, p1);\n"
                "    vpack_cswap(k2, p2, k3, p3);\n"
                "    vpack_cswap(k0, p0, k2, p2);\n"
                "    vpack_cswap(k1, p1, k3, p3);\n"
                "    vpack_cswap(k1, p1, k2, p2);"
            )
            pop_stmt = (
                "k0 = k1; p0 = p1; k1 = k2; p1 = p2; "
                "k2 = k3; p2 = p3; k3 = EMPTY_K; p3 = EMPTY_P;"
            )
        else:
            raise ValueError(f"Unsupported items_per_thread={m_items}")

        if stage1_nan_first:
            nan_setup = f"""
    uint cut_to_nan = K;
    {{{nan_reduce}
        if (tot_nan > 0u && tot_val > K) {{
            cut_to_nan = (tot_nan >= K) ? 0u : (K - tot_nan);
        }}
    }}"""
            nan_discard = (
                "        if (t == cut_to_nan) {\n"
                + "\n".join(
                    f"            if (uint(k0 >> 32) < 0xFFFFFFFFu) {{ {pop_stmt} }}"
                    for _ in range(m_items)
                )
                + "\n        }"
            )
        else:
            nan_setup = ""
            nan_discard = ""

        body = f"""{tg_decl}
{decls}
{nan_init}
{loads}
{sort_net}
{nan_setup}
    for (uint t = 0u; t < K; ++t) {{
{nan_discard}
        uint b_h = uint(k0 >> 32);
        uint b_l = uint(k0);
        uint b_p = p0;{simd_min}{reduce_sg}{emit_or_pad}
        if (p0 == w_p) {{
            {pop_stmt}
        }}
    }}"""
    else:
        if stage1_nan_first:
            nan_setup = f"""
    uint local_nan = 0u, local_val = 0u;
    for (uint j = tid; j < R; j += {tg_size}u) {{
        const uint id = ID_OF(j);
        if (!({keep})) continue;
        local_val += 1u;
        if (vpack_desc_key32(scores[base + j]) == 0xFFFFFFFFu) local_nan += 1u;
    }}
    uint cut_to_nan = K;
    {{{nan_reduce}
        if (tot_nan > 0u && tot_val > K) {{
            cut_to_nan = (tot_nan >= K) ? 0u : (K - tot_nan);
        }}
    }}
    bool nan_only = false;"""
            nan_switch = "        if (t == cut_to_nan) { nan_only = true; have_last = false; }\n"
            nan_filter = "            if (nan_only && h != 0xFFFFFFFFu) continue;\n"
        else:
            nan_setup = ""
            nan_switch = ""
            nan_filter = ""

        body = f"""{tg_decl}{nan_setup}
    uint last_h = 0u, last_l = 0u, last_p = 0u;
    bool have_last = false;
    for (uint t = 0u; t < K; ++t) {{
{nan_switch}        uint b_h = 0xFFFFFFFFu, b_l = 0xFFFFFFFFu, b_p = EMPTY_P;
        for (uint j = tid; j < R; j += {tg_size}u) {{
            const uint id = ID_OF(j);
            if (!({keep})) continue;
            const uint h = vpack_desc_key32(scores[base + j]);
{nan_filter}            const uint l = ID_KEY(id);
            const bool after = !have_last || vpack_key_less(last_h, last_l, last_p, h, l, j);
            if (after && vpack_key_less(h, l, j, b_h, b_l, b_p)) {{
                b_h = h;
                b_l = l;
                b_p = j;
            }}
        }}{simd_min}{reduce_sg}{emit_or_pad}
        last_h = w_h;
        last_l = w_l;
        last_p = w_p;
        have_last = true;
    }}"""

    src = f"""
    #define ID_OF(j) {id_of}
    #define ID_KEY(id) {"((id) ^ 0x80000000u)" if signed_ids else "(id)"}
    #define OUT_ID(x) {out_id_expr}
    constexpr ulong EMPTY_K = 0xFFFFFFFFFFFFFFFFULL;
    constexpr uint EMPTY_P = 0xFFFFFFFFu;
    constexpr uint K = {int(k)}u;
    const uint R = uint(scores_shape[1]);
    const uint row = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const size_t base = (size_t)row * R;
    const size_t obase = (size_t)row * K;
{body}
    #undef ID_OF
    #undef ID_KEY
    #undef OUT_ID
    """
    tag = (
        f"k{int(k)}_tg{tg_size}_m{items_per_thread}{'_drop' if drop_invalid else ''}"
        f"{'_i32' if signed_ids else '_u32'}{'_pos' if pos_ids else ''}"
        f"{'_s1' if stage1_nan_first else ''}{'_i64' if out_i64 else ''}"
    )
    return mx.fast.metal_kernel(
        name=f"vpack_final_topk_f32_{tag}",
        input_names=["scores"] if pos_ids else ["scores", "ids"],
        output_names=["out_ids", "out_scores"],
        header=_FINAL_TOPK_METAL_HEADER,
        source=src,
    )


def _final_topk_mlx(
    mx: Any,
    scores: Any,
    ids: Any | None,
    k: int,
    *,
    drop_invalid: bool,
    stage1_nan_first: bool = False,
    out_i64: bool = False,
) -> tuple[Any, Any]:
    """MLX-primitive twin of `_build_final_topk_kernel` (packed uint64 keys, unique ids per row)."""
    u32, u64 = mx.uint32, mx.uint64
    n_rows, n_cols = int(scores.shape[0]), int(scores.shape[1])
    signed = ids is not None and ids.dtype == mx.int32
    if ids is None:
        ids_u = mx.broadcast_to(mx.arange(n_cols, dtype=u32)[None, :], (n_rows, n_cols))
        lo = ids_u
    elif signed:
        ids_u = ids.view(u32)
        lo = ids_u ^ mx.array(0x80000000, dtype=u32)
    else:
        ids_u = ids.astype(u32)
        lo = ids_u
    hi = _desc_key32_mlx(mx, scores)
    if drop_invalid:
        # Map NaN from 0xFFFFFFFF to 0xFFFFFFFE (still > -inf = 0xFF800000) so valid
        # (NaN, INT32_MAX) never collides with the 0xFFFFFFFFFFFFFFFF dropped-sentinel key.
        hi = mx.where(hi == mx.array(0xFFFFFFFF, dtype=u32), mx.array(0xFFFFFFFE, dtype=u32), hi)
    lo64 = lo.astype(u64)
    last = mx.array(np.array(0xFFFFFFFFFFFFFFFF, dtype=np.uint64))
    invalid = ids_u == mx.array(_INVALID_ID_U32, dtype=u32) if drop_invalid else None
    key = (hi.astype(u64) << 32) | lo64
    if invalid is not None:
        key = mx.where(invalid, last, key)
    pick = key
    if stage1_nan_first:
        pick = (mx.where(mx.isnan(scores), mx.array(0, dtype=u32), hi).astype(u64) << 32) | lo64
        if invalid is not None:
            pick = mx.where(invalid, last, pick)
    if 4 * k < n_cols or stage1_nan_first:
        part = mx.argpartition(pick, kth=k - 1, axis=-1)[:, :k] if k < n_cols else mx.argsort(pick, axis=-1)
        order = mx.take_along_axis(part, mx.argsort(mx.take_along_axis(key, part, axis=-1), axis=-1), axis=-1)
    else:
        order = mx.argsort(key, axis=-1)[:, :k]
    out_ids = mx.take_along_axis(ids_u, order, axis=-1)
    out_sc = mx.take_along_axis(scores, order, axis=-1)
    if drop_invalid:
        is_inv = out_ids == mx.array(_INVALID_ID_U32, dtype=u32)
        out_sc = mx.where(is_inv, mx.array(-1e30, dtype=scores.dtype), out_sc)
        if out_i64:
            valid_i64 = (out_ids.view(mx.int32) if signed else out_ids).astype(mx.int64)
            out_ids = mx.where(is_inv, mx.array(-1, dtype=mx.int64), valid_i64)
    elif out_i64:
        out_ids = (out_ids.view(mx.int32) if signed else out_ids).astype(mx.int64)
    return out_ids, out_sc


def final_topk_metal(
    mx: Any,
    scores: Any,
    ids: Any | None,
    k: int,
    *,
    drop_invalid: bool = False,
    stage1_nan_first: bool = False,
    out_i64: bool = False,
) -> tuple[Any, Any] | None:
    """Device `(ids [Q, w], scores [Q, w])`, `w = min(k, R)`, in per-row `np.lexsort((ids, -scores))` order.

    Returns `None` (caller keeps host `exact_topk_rows`) unless `FINAL_TOPK_METAL`
    selects a device path and the batch passes its gates. `ids=None` means ids
    are column positions; int32 ids order as signed. Ids must be unique per row
    apart from `0xFFFFFFFF` sentinels, which `drop_invalid` removes and pads.
    `stage1_nan_first` keeps the entries an IVF Stage-1 key partition would keep
    (NaN first) before ordering them, as the Stage-1 + host-sort path does.
    With `out_i64=True`, `ids` is emitted directly as `int64` with `-1` padding.
    """
    mode = FINAL_TOPK_METAL
    if mode == "off" or scores.ndim != 2 or scores.dtype != mx.float32:  # guard: allow-fp32
        return None
    n_rows, n_cols = int(scores.shape[0]), int(scores.shape[1])
    if ids is not None:
        valid_id_dtypes = tuple(
            t for t in (getattr(mx, "uint32", None), getattr(mx, "int32", None)) if t is not None
        )
        if ids.ndim != 2 or tuple(ids.shape) != (n_rows, n_cols) or ids.dtype not in valid_id_dtypes:
            return None
    width = min(int(k), n_cols)
    if n_rows < FINAL_TOPK_METAL_MIN_ROWS or width <= 0 or width > _FINAL_TOPK_METAL_MAX_K:
        return None
    if mode == "mlx":
        if getattr(mx, "uint32", None) is None or getattr(mx, "uint64", None) is None:
            return None
        return _final_topk_mlx(
            mx,
            scores,
            ids,
            width,
            drop_invalid=drop_invalid,
            stage1_nan_first=stage1_nan_first,
            out_i64=out_i64,
        )
    if mode != "kernel":
        raise ValueError(f"FINAL_TOPK_METAL must be 'off', 'kernel' or 'mlx', got {mode!r}")
    if FINAL_TOPK_METAL_MAX_COLS > 0 and n_cols > FINAL_TOPK_METAL_MAX_COLS:
        return None
    if getattr(getattr(mx, "fast", None), "metal_kernel", None) is None:
        return None
    signed = ids is not None and ids.dtype == mx.int32
    tg_size, items_per_thread = _final_topk_layout(n_cols)
    kern = _build_final_topk_kernel(
        width,
        tg_size,
        items_per_thread,
        drop_invalid=drop_invalid,
        signed_ids=signed,
        pos_ids=ids is None,
        stage1_nan_first=stage1_nan_first,
        out_i64=out_i64,
    )
    inputs = [mx.contiguous(scores)] if ids is None else [mx.contiguous(scores), mx.contiguous(ids)]
    out_ids, out_sc = kern(  # guard: allow-fp32
        inputs=inputs,
        output_shapes=[(n_rows, width), (n_rows, width)],
        output_dtypes=[mx.int64 if out_i64 else mx.uint32, mx.float32],
        grid=(tg_size, n_rows, 1),
        threadgroup=(tg_size, 1, 1),
    )
    return out_ids, out_sc


def _final_topk_into(
    mx: Any, scores: Any, ids: Any | None, k: int, out_idx: np.ndarray, out_sc: np.ndarray, rows: slice
) -> bool:
    """Write `final_topk_metal` results into `out_idx[rows]`/`out_sc[rows]`; False means run the host path."""
    dev = final_topk_metal(mx, scores, ids, k)
    if dev is None:
        return False
    mx.eval(*dev)  # guard: allow-eval
    width = int(dev[0].shape[1])
    out_idx[rows, :width] = np.asarray(dev[0], dtype=np.uint32).view(np.int32)
    out_sc[rows, :width] = np.asarray(dev[1], dtype=np.float32)
    return True


def _topk_desc_by_id_metal(mx: Any, scores: Any, ids: Any, k: int) -> tuple[Any, Any]:
    """Top-`k` of `[..., R]` scores ordered like `np.lexsort((ids, -scores))` on device (`fs-n7un`).

    `mx.argsort(-scores)` leaves equal scores in arbitrary order, so tied
    documents could swap or cross the `k` cut between runs. Ids are unique per
    row, so one sort of `(score key << 32) | id` is a total order. Backends
    without 64-bit integers (CPU test stubs) pre-sort by id and rely on a
    stable score sort instead.
    """
    key = _desc_key32_mlx(mx, scores)
    u64 = getattr(mx, "uint64", None)
    if u64 is not None:
        order = mx.argsort((key.astype(u64) << 32) | ids.astype(u64), axis=-1)[..., :k]
    else:
        by_id = mx.argsort(ids, axis=-1)
        order = mx.take_along_axis(by_id, mx.argsort(mx.take_along_axis(key, by_id, axis=-1), axis=-1), axis=-1)
        order = order[..., :k]
    return mx.take_along_axis(ids, order, axis=-1), mx.take_along_axis(scores, order, axis=-1)


def rerank_dense_fp16_metal(
    stage1_scores: Any,
    q_f16: Any,
    docs_f16: Any,
    *,
    top_r: int = DEFAULT_DENSE_RERANK_TOP_R,
    top_k: int = 10,
) -> tuple[Any, Any]:
    """GPU top-R shortlist + exact FP16 Dense rerank -> `(top_k_idx, top_k_scores)`."""
    mx = _resolve_use_metal(True)
    assert mx is not None
    n = int(stage1_scores.shape[0])
    if n == 0 or top_k <= 0:
        return mx.zeros((0,), dtype=mx.uint32), mx.zeros((0,), dtype=mx.float32)  # guard: allow-fp32
    eff_r = min(max(int(top_k), int(top_r)), n)
    eff_k = min(int(top_k), eff_r)
    if eff_r < n:
        cand_idx = mx.argpartition(-stage1_scores, kth=eff_r - 1)[:eff_r]
    else:
        cand_idx = mx.arange(n, dtype=mx.uint32)
    q2 = q_f16[None, :] if q_f16.ndim == 1 else q_f16
    cand_scores = mx.matmul(docs_f16[cand_idx], q2.T).squeeze(-1).astype(mx.float32)  # guard: allow-fp32
    return _topk_desc_by_id_metal(mx, cand_scores, cand_idx, eff_k)


def rerank_maxsim_fp16_metal(
    stage1_doc_scores: Any,
    q_f16: Any,
    doc_toks_f16: Any,
    doc_offsets_i32: Any,
    *,
    top_r: int = DEFAULT_MAXSIM_RERANK_TOP_R,
    top_k: int = 10,
    max_scratch_bytes: int = _MAXSIM_METAL_SCRATCH_CAP_BYTES,
    sort_output: bool = True,
) -> tuple[Any, Any]:
    """GPU top-R document shortlist + fused exact FP16 MaxSim rerank (`fs-ux5e`).

    Supports both unbatched (`stage1_doc_scores [N_docs]`, `q_f16 [Q_toks, D]` -> `([eff_k], [eff_k])`)
    and batched (`stage1_doc_scores [B_q, N_docs]`, `q_f16 [B_q, Q_toks, D]` -> `([B_q, eff_k], [B_q, eff_k])`)
    inputs in a single Metal dispatch, enforcing `<= max_scratch_bytes` (default `64 MiB`) chunking.
    """
    mx = _resolve_use_metal(True)
    assert mx is not None
    grouped9 = isinstance(doc_toks_f16, Grouped9)
    dim = validate_v3_dim(int((doc_toks_f16.high if grouped9 else doc_toks_f16).shape[1]))
    kernel_options = {"grouped9": True} if grouped9 else {}
    s1_ndim = len(stage1_doc_scores.shape)
    q_ndim = len(q_f16.shape)
    is_batched = s1_ndim == 2 or q_ndim == 3

    if is_batched:
        if s1_ndim != 2 or q_ndim != 3:
            raise ValueError(
                f"Batched rerank_maxsim_fp16_metal expects stage1_doc_scores [B_q, N_docs] and "
                f"q_f16 [B_q, Q_toks, D], got {tuple(stage1_doc_scores.shape)} and {tuple(q_f16.shape)}"
            )
        b_q = int(stage1_doc_scores.shape[0])
        n_docs = int(stage1_doc_scores.shape[1])
        if int(q_f16.shape[0]) != b_q:
            raise ValueError(
                f"Batch mismatch in rerank_maxsim_fp16_metal: stage1 B_q={b_q} != q_f16 B_q={int(q_f16.shape[0])}"
            )
        if b_q == 0 or n_docs == 0 or top_k <= 0:
            return (
                mx.zeros((b_q, 0), dtype=mx.uint32),
                mx.zeros((b_q, 0), dtype=mx.float32),  # guard: allow-fp32
            )
        eff_r = min(max(int(top_k), int(top_r)), n_docs)
        eff_k = min(int(top_k), eff_r)
        total_q = int(q_f16.shape[1])
        if int(q_f16.shape[2]) != dim:
            raise ValueError(f"q_f16 dim {int(q_f16.shape[2])} != doc_toks_f16 dim {dim}")

        doc_inputs = doc_toks_f16.metal_buffers(mx) if grouped9 else (mx.contiguous(doc_toks_f16),)
        doc_offs_c = mx.contiguous(doc_offsets_i32)
        q_tile = 16 if total_q <= 16 else 32
        kern = _build_fp16_maxsim_rerank_kernel(dim, q_tile=q_tile, **kernel_options) if total_q > 0 else None
        per_q_bytes = max(
            1,
            (n_docs * 8 if eff_r < n_docs else 0)
            + eff_r * 28
            + max(1, total_q) * dim * 2,
        )
        b_chunk = max(1, min(b_q, max(1, int(max_scratch_bytes)) // per_q_bytes))
        out_d_chunks: list[Any] = []
        out_s_chunks: list[Any] = []

        for q0 in range(0, b_q, b_chunk):
            q1 = min(q0 + b_chunk, b_q)
            cb = q1 - q0
            if eff_r < n_docs:
                s1_slice = stage1_doc_scores if (q0 == 0 and q1 == b_q) else stage1_doc_scores[q0:q1]
                cand_docs = mx.contiguous(
                    mx.argpartition(-s1_slice, kth=eff_r - 1, axis=-1)[:, :eff_r].astype(mx.uint32)
                )
            else:
                cand_docs = mx.contiguous(
                    mx.broadcast_to(mx.arange(n_docs, dtype=mx.uint32)[None, :], (cb, n_docs))
                )

            if total_q <= 0:
                c_i32 = cand_docs.astype(mx.int32)
                nonempty = doc_offs_c[c_i32 + 1] > doc_offs_c[c_i32]
                cand_scores = mx.where(
                    nonempty,
                    mx.array(0.0, dtype=mx.float32),  # guard: allow-fp32
                    mx.array(-1e30, dtype=mx.float32),  # guard: allow-fp32
                )
            else:
                assert kern is not None
                q_src = q_f16 if (q0 == 0 and q1 == b_q) else q_f16[q0:q1]
                q_c = mx.contiguous(q_src if q_src.dtype == mx.float16 else q_src.astype(mx.float16))
                cand_scores = None
                for st in range(0, total_q, q_tile):
                    qt = min(q_tile, total_q - st)
                    q_param = mx.array([qt, cb, eff_r, total_q, st], dtype=mx.uint32)
                    (part,) = kern(  # guard: allow-fp32
                        inputs=[q_c, *doc_inputs, doc_offs_c, cand_docs, q_param],
                        output_shapes=[(cb, eff_r)],
                        output_dtypes=[mx.float32],
                        grid=(eff_r * 128, cb, 1),
                        threadgroup=(128, 1, 1),
                    )
                    cand_scores = (
                        part if cand_scores is None else mx.where(part <= -1e29, -1e30, cand_scores + part)
                    )
            assert cand_scores is not None
            if not sort_output and eff_k == eff_r:
                chunk_d, chunk_s = cand_docs, cand_scores
            else:
                chunk_d, chunk_s = _topk_desc_by_id_metal(mx, cand_scores, cand_docs, eff_k)
            if b_chunk < b_q:
                mx.eval(chunk_d, chunk_s)  # guard: allow-eval
            out_d_chunks.append(chunk_d)
            out_s_chunks.append(chunk_s)

        if len(out_d_chunks) == 1:
            return out_d_chunks[0], out_s_chunks[0]
        return mx.concatenate(out_d_chunks, axis=0), mx.concatenate(out_s_chunks, axis=0)

    if s1_ndim != 1 or q_ndim != 2:
        raise ValueError(
            f"Unbatched rerank_maxsim_fp16_metal expects stage1_doc_scores [N_docs] and "
            f"q_f16 [Q_toks, D], got {tuple(stage1_doc_scores.shape)} and {tuple(q_f16.shape)}"
        )
    n_docs = int(stage1_doc_scores.shape[0])
    if n_docs == 0 or top_k <= 0:
        return mx.zeros((0,), dtype=mx.uint32), mx.zeros((0,), dtype=mx.float32)  # guard: allow-fp32
    eff_r = min(max(int(top_k), int(top_r)), n_docs)
    eff_k = min(int(top_k), eff_r)
    if eff_r < n_docs:
        cand_docs = mx.contiguous(mx.argpartition(-stage1_doc_scores, kth=eff_r - 1)[:eff_r].astype(mx.uint32))
    else:
        cand_docs = mx.arange(n_docs, dtype=mx.uint32)

    total_q = int(q_f16.shape[0])
    if int(q_f16.shape[1]) != dim:
        raise ValueError(f"q_f16 dim {int(q_f16.shape[1])} != doc_toks_f16 dim {dim}")
    doc_offs_c = mx.contiguous(doc_offsets_i32)
    if total_q <= 0:
        c_i32 = cand_docs.astype(mx.int32)
        nonempty = doc_offs_c[c_i32 + 1] > doc_offs_c[c_i32]
        cand_scores = mx.where(
            nonempty,
            mx.array(0.0, dtype=mx.float32),  # guard: allow-fp32
            mx.array(-1e30, dtype=mx.float32),  # guard: allow-fp32
        )
        return _topk_desc_by_id_metal(mx, cand_scores, cand_docs, eff_k)
    doc_inputs = doc_toks_f16.metal_buffers(mx) if grouped9 else (mx.contiguous(doc_toks_f16),)
    q_c = mx.contiguous(q_f16 if q_f16.dtype == mx.float16 else q_f16.astype(mx.float16))
    q_tile = 16 if total_q <= 16 else 32
    kern = _build_fp16_maxsim_rerank_kernel(dim, q_tile=q_tile, **kernel_options)
    cand_scores = None
    for st in range(0, total_q, q_tile):
        qt = min(q_tile, total_q - st)
        q_param = mx.array([qt, 1, eff_r, total_q, st], dtype=mx.uint32)
        (part,) = kern(  # guard: allow-fp32
            inputs=[q_c, *doc_inputs, doc_offs_c, cand_docs, q_param],
            output_shapes=[(eff_r,)],
            output_dtypes=[mx.float32],
            grid=(eff_r * 128, 1, 1),
            threadgroup=(128, 1, 1),
        )
        cand_scores = part if cand_scores is None else mx.where(part <= -1e29, -1e30, cand_scores + part)
    assert cand_scores is not None
    if not sort_output and eff_k == eff_r:
        return cand_docs, cand_scores
    return _topk_desc_by_id_metal(mx, cand_scores, cand_docs, eff_k)


_DEFAULT_RERANK_MAXSIM_FP16_METAL = rerank_maxsim_fp16_metal


def _select_topk_indices_2d_metal(
    mx: Any,
    scores_2d: Any,
    k: int,
    *,
    out_dtype: Any,
    grouped9_pq4d_1024: bool = False,
) -> Any:
    """Select unsorted top-`k` indices along axis -1 of `[Q, N]` FP32 scores.

    Match the scalar partition's cutoff membership even when equal scores
    span the shortlist boundary. Keep single queries on `mx.argpartition`.
    """
    n_rows = int(scores_2d.shape[0])
    n_cols = int(scores_2d.shape[-1])
    k_eff = int(k)
    if k_eff <= 0:
        return mx.zeros((n_rows, 0), dtype=out_dtype)
    if k_eff >= n_cols:
        return mx.broadcast_to(mx.arange(n_cols, dtype=out_dtype)[None, :], (n_rows, n_cols))
    if not _cpu_only_env() and getattr(mx, "__name__", "") == "mlx.core":
        from fast_search.backends.metal_topk import hist11_fp16bin_topk_f32_metal, should_use_hist11_topk_metal  # noqa: PLC0415

        # Smaller batches only qualified on unfiltered PQ4D with grouped9
        # refinement, and large-N small-B scans (>= 64K cols) beat multi-pass argpartition cleanly.
        short_batch = grouped9_pq4d_1024 and 8 <= n_rows < 16 and 65536 <= n_cols <= 131072 and k_eff == 128
        large_small_b = (1 <= n_rows < 16) and n_cols >= 65536 and k_eff <= 512
        if short_batch or large_small_b or (n_rows > 1 and should_use_hist11_topk_metal(n_rows, n_cols, k_eff)):
            idx = hist11_fp16bin_topk_f32_metal(
                scores_2d, k=k_eff, force_metal=(short_batch or large_small_b), stable_ties=True
            )
            return idx if idx.dtype == out_dtype else idx.astype(out_dtype)
    return mx.argpartition(scores_2d, kth=-k_eff, axis=-1)[:, -k_eff:].astype(out_dtype)


# ---------------------------------------------------------------------------
# 4. High-Level `CompressedVPackIndex` (Unified CPU + Lazy Metal Scorer)
# ---------------------------------------------------------------------------


@dataclass
class CompressedVPackIndex:
    """Compressed-domain retrieval index backing `.vpack v3` (`gw1b_fwht`, `pq4d_c16`, `e8_2b`, `l5_r4`, dense-only `e8q_c4`).

    Holds contiguous or zero-copy `mmap`-backed NumPy buffers and lazily caches Metal GPU
    mirrors when queried with `use_metal=True` (or `use_metal=None` on Apple Silicon GPU).
    """

    codec: VPackV3Codec
    dim: int
    fwht_seed: int
    mu_f32: np.ndarray
    codes_u32: np.ndarray
    norms_f16: np.ndarray | None = None
    codebook_f32: np.ndarray | None = None
    scale_bias_f16: np.ndarray | None = None
    doc_offsets_i32: np.ndarray | None = None
    rerank_fp16: np.ndarray | None = None
    rerank_sidecar_name: str | None = None
    vector_space: str | None = None
    l5_compand_mode: L5R4CompandMode = "none"
    rerank_packed10: _vpack_packed10.Packed10 | None = None
    rerank_grouped9: Grouped9 | None = None
    sigma_u8: np.ndarray | None = None
    sigma_scale: float = 0.0
    _stored_depth: int | None = field(default=None, init=False, repr=False)
    _r1_f32: np.ndarray = field(init=False, repr=False)
    _r2_f32: np.ndarray = field(init=False, repr=False)
    _mlx_cache: dict[str, Any] = field(default_factory=dict, init=False, repr=False)
    _pq4d_fastscan_blocks: np.ndarray | None = field(default=None, init=False, repr=False)
    _siftmax_cache: tuple[np.ndarray, np.ndarray, tuple[int, ...], dict[str, np.ndarray]] | None = field(
        default=None, init=False, repr=False
    )
    _maxsim_sigma_cache: tuple[int, tuple[int, ...], bytes, np.ndarray, float] | None = field(
        default=None, init=False, repr=False
    )

    def __post_init__(self) -> None:
        self.codec = validate_v3_codec(self.codec)
        if self.codec in VALID_OSQ_CODECS:
            raise ValueError(
                f"Codec {self.codec!r} is backed by OsqIndex; use OsqIndex.build(...) or write_vpack_v3(..., codec={self.codec!r})"
            )
        self.dim = validate_v3_dim(self.dim)
        self.vector_space = validate_vector_space(self.vector_space, dim=self.dim)
        self.l5_compand_mode = validate_l5_r4_compand_mode(self.l5_compand_mode)
        if self.codec != "l5_r4" and self.l5_compand_mode != "none":
            raise ValueError(
                f"l5_compand_mode={self.l5_compand_mode!r} is only valid for codec='l5_r4', got codec={self.codec!r}"
            )
        if self.codec == "e8q_c4":
            if self.doc_offsets_i32 is not None:
                raise ValueError("e8q_c4 supports dense indexes only")
            if self.norms_f16 is not None or self.codebook_f32 is not None:
                raise ValueError("e8q_c4 uses fixed roots and per-vector scale/bias")
            if (
                self.codes_u32.ndim != 2
                or self.codes_u32.shape[1] != self.dim // 64
                or self.codes_u32.dtype != np.uint32
                or self.scale_bias_f16 is None
                or self.scale_bias_f16.shape != (len(self.codes_u32), 2)
                or self.scale_bias_f16.dtype != np.float16
            ):
                raise ValueError("Invalid e8q_c4 packed codes or scale_bias_f16")
        if self.rerank_grouped9 is not None and self.rerank_packed10 is not None:
            raise ValueError("An index can carry only one packed refinement precision")
        if self.packed_refinement is not None and (
            self.codec != "pq4d_c16"
            or (self.is_multi_vector and self.rerank_packed10 is not None)
            or self.rerank_fp16 is not None
            or self.packed_refinement.high.shape != (self.num_vectors, self.dim)
        ):
            raise ValueError(f"{self.packed_refinement.precision} refinement requires a compatible PQ4D index with matching rows")
        if isinstance(self.sigma_scale, (bool, np.bool_)) or not isinstance(
            self.sigma_scale, (int, float, np.floating, np.integer)
        ):
            raise ValueError(f"sigma_scale must be a finite non-negative float, got {self.sigma_scale!r}")
        self.sigma_scale = float(self.sigma_scale)
        if not math.isfinite(self.sigma_scale) or self.sigma_scale < 0.0:
            raise ValueError(f"sigma_scale must be finite and >= 0.0, got {self.sigma_scale!r}")
        if self.sigma_u8 is not None:
            sig = np.asarray(self.sigma_u8)
            if sig.ndim != 1 or sig.dtype != np.uint8 or int(sig.shape[0]) != self.num_docs:
                raise ValueError(
                    f"sigma_u8 must be 1D uint8 of length num_docs={self.num_docs}, "
                    f"got shape={sig.shape}, dtype={sig.dtype}"
                )
            if not sig.flags.c_contiguous:
                sig = np.ascontiguousarray(sig, dtype=np.uint8)
            self.sigma_u8 = sig
        self.fwht_seed = int(self.fwht_seed)
        r1, r2 = _cached_fwht_signs(self.dim, self.fwht_seed)
        self._r1_f32 = r1
        self._r2_f32 = r2

    @property
    def packed_refinement(self) -> _vpack_packed10.Packed10 | None:
        return self.rerank_grouped9 if self.rerank_grouped9 is not None else self.rerank_packed10

    @property
    def num_vectors(self) -> int:
        return 0 if self.codes_u32 is None else int(self.codes_u32.shape[0])

    @property
    def num_docs(self) -> int:
        if self.doc_offsets_i32 is not None:
            return max(0, int(self.doc_offsets_i32.size) - 1)
        return self.num_vectors

    @property
    def is_multi_vector(self) -> bool:
        return self.doc_offsets_i32 is not None

    @property
    def default_rerank_top_r(self) -> int:
        return self._default_depth(maxsim=self.is_multi_vector)

    def _default_depth(self, *, maxsim: bool) -> int:
        if self._stored_depth is not None and maxsim == self.is_multi_vector:
            return self._stored_depth
        if self.codec != DEFAULT_VPACK_CODEC or self.rerank_fp16 is None:
            return 32 if maxsim else 100
        return DEFAULT_MAXSIM_RERANK_TOP_R if maxsim else DEFAULT_DENSE_RERANK_TOP_R

    @property
    def nbytes(self) -> int:
        """Compressed Stage-1 hot index bytes (excluding optional FP16 rerank store)."""
        total = 0
        for buf in (
            self.mu_f32,
            self.codes_u32,
            self.norms_f16,
            self.codebook_f32,
            self.scale_bias_f16,
            self.doc_offsets_i32,
            self.sigma_u8,
        ):
            if buf is not None:
                total += int(buf.nbytes)
        return total

    @property
    def total_nbytes(self) -> int:
        """Total bytes including optional FP16 rerank store."""
        rr = int(self.rerank_fp16.nbytes) if self.rerank_fp16 is not None else 0
        return self.nbytes + rr + (self.packed_refinement.nbytes if self.packed_refinement is not None else 0)

    @property
    def compression_ratio_vs_fp16(self) -> float:
        fp16_b = self.num_vectors * self.dim * 2
        if fp16_b <= 0 or self.nbytes <= 0:
            return 1.0
        return float(fp16_b) / float(self.nbytes)

    @property
    def compression_ratio_vs_fp32(self) -> float:
        fp32_b = self.num_vectors * self.dim * 4
        if fp32_b <= 0 or self.nbytes <= 0:
            return 1.0
        return float(fp32_b) / float(self.nbytes)

    def _get_pq4d_fastscan_blocks(self) -> np.ndarray:
        """Lazily transpose `[N, D/32] uint32` on-disk codes into `[ceil(N/32), D/8, 32]` (<1 ms for 100K×1024D)."""
        if self._pq4d_fastscan_blocks is None:
            self._pq4d_fastscan_blocks = pack_pq4d_c16_fastscan_blocks(self.codes_u32)
        return self._pq4d_fastscan_blocks

    def ensure_sigma_u8(
        self,
        vectors: np.ndarray | None = None,
        *,
        doc_offsets: np.ndarray | Sequence[int] | None = None,
        chunk_vecs: int = 4096,
        allow_large_mmap_scan: bool = False,
    ) -> tuple[np.ndarray, float]:
        """Lazily compute and cache ``1 B/vec`` (dense) or ``1 B/doc`` (MaxSim) ceil-quantized ``sigma_u8``.

        Computes exact PQ4D residual norms ``sigma_i = ||x - s_unb * d_hat||_2 / sqrt(D - 1)`` from
        ``vectors`` (if provided), ``rerank_fp16``, or ``packed_refinement`` (``Packed10``/``Grouped9``)
        in bounded-RAM chunks. Refuses to silently fault a large cold-mmap ``rerank.f16`` sidecar
        (``>= 256 MiB``) into RAM unless ``allow_large_mmap_scan=True`` is explicitly passed.
        Used for calibrated probabilistic ``z * sigma`` early-exit rescoring (NOT a deterministic
        worst-case exactness guarantee).
        """
        if self.codec != "pq4d_c16":
            raise ValueError(f"ensure_sigma_u8 requires codec='pq4d_c16', got {self.codec!r}")
        if self.codes_u32 is None or self.codebook_f32 is None:
            raise ValueError("CompressedVPackIndex views have been released")

        offs: np.ndarray | None
        use_index_offs = False
        if doc_offsets is None:
            offs = self.doc_offsets_i32
            use_index_offs = True
        else:
            offs = _validate_doc_offsets(doc_offsets, self.num_vectors)
            use_index_offs = self.doc_offsets_i32 is not None and bool(
                np.array_equal(offs, self.doc_offsets_i32)
            )

        if use_index_offs and vectors is None and self.sigma_u8 is not None and int(self.sigma_u8.shape[0]) == self.num_docs:
            return self.sigma_u8, self.sigma_scale

        n_vecs = self.num_vectors
        n_docs = max(0, int(offs.size) - 1) if offs is not None else n_vecs
        if n_vecs == 0 or n_docs == 0:
            sig_u8 = np.zeros((n_docs,), dtype=np.uint8)
            sig_scale = 0.0
            if use_index_offs:
                self.sigma_u8 = sig_u8
                self.sigma_scale = sig_scale
            return sig_u8, sig_scale

        sigma_f32 = np.empty((n_vecs,), dtype=np.float32)
        max_chunk = max(256, (16 << 20) // max(self.dim * 8, 1))
        step = max(256, min(n_vecs, int(chunk_vecs), max_chunk))

        if vectors is not None:
            src_arr = np.asarray(vectors)
            if src_arr.shape != (n_vecs, self.dim):
                raise ValueError(f"vectors must have shape ({n_vecs}, {self.dim}), got {src_arr.shape}")
            for st in range(0, n_vecs, step):
                ed = min(st + step, n_vecs)
                blk = l2_normalize_f32(np.asarray(src_arr[st:ed], dtype=np.float32))
                x_rot = fwht128x2(blk - self.mu_f32[None, :], self._r1_f32, self._r2_f32)
                sb_c = self.scale_bias_f16[st:ed] if self.scale_bias_f16 is not None else None
                sigma_f32[st:ed] = compute_pq4d_residual_sigma(
                    x_rot, self.codebook_f32, self.codes_u32[st:ed], sb_c, chunk_vecs=step
                )
        elif self.rerank_fp16 is not None:
            if (
                not allow_large_mmap_scan
                and self.rerank_sidecar_name is not None
                and int(self.rerank_fp16.nbytes) >= CHIMERA_UMA_RERANK_CPU_THRESHOLD_BYTES
            ):
                raise ValueError(
                    "Refusing to lazily scan a cold-mmap rerank.f16 sidecar >= 256 MiB into RAM "
                    "to compute sigma_u8; persist sigma_u8 at build time (include_sigma_u8=True) "
                    "or pass allow_large_mmap_scan=True explicitly."
                )
            for st in range(0, n_vecs, step):
                ed = min(st + step, n_vecs)
                blk = self.rerank_fp16[st:ed].astype(np.float32)
                x_rot = fwht128x2(blk - self.mu_f32[None, :], self._r1_f32, self._r2_f32)
                sb_c = self.scale_bias_f16[st:ed] if self.scale_bias_f16 is not None else None
                sigma_f32[st:ed] = compute_pq4d_residual_sigma(
                    x_rot, self.codebook_f32, self.codes_u32[st:ed], sb_c, chunk_vecs=step
                )
        elif self.packed_refinement is not None:
            packed_rr = self.packed_refinement
            for st in range(0, n_vecs, step):
                ed = min(st + step, n_vecs)
                blk = packed_rr.reconstruct(slice(st, ed))
                x_rot = fwht128x2(blk - self.mu_f32[None, :], self._r1_f32, self._r2_f32)
                sb_c = self.scale_bias_f16[st:ed] if self.scale_bias_f16 is not None else None
                sigma_f32[st:ed] = compute_pq4d_residual_sigma(
                    x_rot, self.codebook_f32, self.codes_u32[st:ed], sb_c, chunk_vecs=step
                )
        else:
            raise ValueError(
                "Cannot lazily compute sigma_u8 without vectors or a refinement store "
                "(rerank_fp16, rerank_packed10, or rerank_grouped9)"
            )

        if offs is not None:
            doc_sigma = np.zeros((n_docs,), dtype=np.float32)
            lengths = offs[1:] - offs[:-1]
            non_empty = lengths > 0
            if bool(np.any(non_empty)):
                doc_sigma[non_empty] = np.maximum.reduceat(sigma_f32, offs[:-1][non_empty])
            sig_u8, sig_scale = quantize_sigma_u8(doc_sigma)
        else:
            sig_u8, sig_scale = quantize_sigma_u8(sigma_f32)

        if use_index_offs:
            self.sigma_u8 = sig_u8
            self.sigma_scale = sig_scale
        return sig_u8, sig_scale

    def _resolve_maxsim_doc_sigma(
        self, rr_store: np.ndarray, offs: np.ndarray
    ) -> tuple[np.ndarray, float]:
        if (
            rr_store is self.rerank_fp16
            and self.doc_offsets_i32 is not None
            and (offs is self.doc_offsets_i32 or bool(np.array_equal(offs, self.doc_offsets_i32)))
        ):
            return self.ensure_sigma_u8()
        offs_key = offs.tobytes()
        cached = self._maxsim_sigma_cache
        if cached is not None and cached[0] == id(rr_store) and cached[1] == rr_store.shape and cached[2] == offs_key:
            return cached[3], cached[4]
        assert self.codebook_f32 is not None
        sig_u8, sig_scale = compute_pq4d_sigma_u8(
            rr_store,
            self.codebook_f32,
            self.codes_u32,
            self.scale_bias_f16,
            mu_f32=self.mu_f32,
            r1_f32=self._r1_f32,
            r2_f32=self._r2_f32,
            normalize=False,
            doc_offsets=offs,
        )
        self._maxsim_sigma_cache = (id(rr_store), rr_store.shape, offs_key, sig_u8, sig_scale)
        return sig_u8, sig_scale

    def _get_siftmax_tables(self, rr_store: np.ndarray) -> dict[str, np.ndarray]:
        """Lazily build & cache per-token RaBitQ/SiftMax pruning tables when `prune_mode='siftmax'` is requested."""
        if rr_store is self.rerank_fp16:
            cached = self._siftmax_cache
            if (
                cached is not None
                and cached[0] is rr_store
                and cached[1] is self.mu_f32
                and cached[2] == rr_store.shape
            ):
                return cached[3]
            tables = _build_siftmax_tables_cpu(
                rr_store, self.mu_f32, self._r1_f32, self._r2_f32
            )
            self._siftmax_cache = (rr_store, self.mu_f32, rr_store.shape, tables)
            return tables
        return _build_siftmax_tables_cpu(rr_store, self.mu_f32, self._r1_f32, self._r2_f32)

    def _search_maxsim_siftmax_cpu(
        self,
        q_normed: np.ndarray,
        offs: np.ndarray,
        k: int,
        *,
        rr_store: np.ndarray,
        allow_bitset: np.ndarray | None,
        allowed_docs: np.ndarray | None,
        t_sigma: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run opt-in C++17 SIMD probabilistic RaBitQ/SiftMax pruning over exact FP16 Stage-2."""
        n_q, q_toks, dim = int(q_normed.shape[0]), int(q_normed.shape[1]), int(q_normed.shape[2])
        n_docs = max(0, int(offs.size) - 1)
        if n_q == 0 or n_docs == 0 or (allowed_docs is not None and int(allowed_docs.size) == 0):
            return (
                np.full((n_q, k), -1, dtype=np.int32),
                np.full((n_q, k), np.float32(-1e30), dtype=np.float32),
            )
        tables = self._get_siftmax_tables(rr_store)
        q_f16 = np.ascontiguousarray(
            q_normed.astype(np.float16).astype(np.float32).reshape(n_q * q_toks, dim),
            dtype=np.float32,
        )
        q_offs = np.arange(n_q + 1, dtype=np.int32) * np.int32(q_toks)
        q_prep = _prepare_siftmax_queries_cpu(q_f16, self.mu_f32, self._r1_f32, self._r2_f32)
        use_doc_ids = allowed_docs is not None and (
            int(allowed_docs.size) * 4 <= n_docs or int(allowed_docs.size) <= 512
        )
        res_i, res_s = rabitq_siftmax_maxsim_topk_fast(
            q_f16,
            q_prep["q_planes"],
            q_prep["q_min"],
            q_prep["q_delta"],
            q_prep["q_sum_u"],
            q_prep["q_norm"],
            q_prep["q_const"],
            q_prep["q_4b_err"],
            q_offs,
            tables["d_bits"],
            tables["d_pop_sign"],
            tables["d_bias"],
            tables["d_scale"],
            tables["d_sigma"],
            tables["d_det_scale"],
            tables["d_det_eta"],
            tables["d_norm"],
            rr_store,
            offs,
            k=int(k),
            t_sigma=float(t_sigma),
            allow_bitset=None if use_doc_ids else allow_bitset,
            doc_ids=allowed_docs if use_doc_ids else None,
        )
        return res_i, res_s

    def release_views(self) -> None:
        """Drop all buffer references (used before closing backing `mmap` handles)."""
        self._mlx_cache.clear()
        self._pq4d_fastscan_blocks = None
        self._siftmax_cache = None
        self._maxsim_sigma_cache = None
        self.mu_f32 = None  # type: ignore[assignment]
        self.codes_u32 = None  # type: ignore[assignment]
        self.norms_f16 = None
        self.codebook_f32 = None
        self.scale_bias_f16 = None
        self.doc_offsets_i32 = None
        self.rerank_fp16 = None
        self.rerank_packed10 = None
        self.rerank_grouped9 = None
        self.sigma_u8 = None
        self.sigma_scale = 0.0
        self._mu_n2_key = None

    @classmethod
    def build(
        cls,
        vectors: np.ndarray,
        *,
        codec: VPackV3Codec = DEFAULT_VPACK_CODEC,
        doc_offsets: np.ndarray | Sequence[int] | None = None,
        fwht_seed: int = DEFAULT_FWHT_SEED,
        include_rerank_fp16: bool = True,
        rerank_precision: Literal["fp16", "packed10", "grouped9"] | None = None,
        pq_iters: int = 12,
        l5_encoder: Literal["B2_4x2", "B2_1x1"] = "B2_4x2",
        l5_compand_mode: L5R4CompandMode | None = None,
        l5_alpha_mode: L5R4AlphaMode = L5_R4_DEFAULT_ALPHA_MODE,
        fallback_to_e8: bool = False,
        use_metal: bool | Literal["auto"] | None = "auto",
        e8_fused_encode: bool = False,
        vector_space: str | None = None,
        include_sigma_u8: bool = False,
    ) -> CompressedVPackIndex:
        """Build a `CompressedVPackIndex` from `[N, D]` embeddings (L2-normalized automatically)."""
        validate_vector_space(vector_space)
        raw_codec = validate_v3_codec(codec)
        if raw_codec in VALID_OSQ_CODECS:
            raise ValueError(
                f"Codec {raw_codec!r} is backed by OsqIndex; use OsqIndex.build(...) or write_vpack_v3(..., codec={raw_codec!r})"
            )
        eff_l5_cm = _resolve_l5_compand_mode_for_codec(raw_codec, l5_compand_mode)
        eff_l5_am = validate_l5_r4_alpha_mode(l5_alpha_mode)
        eff_codec = resolve_v3_codec(raw_codec, use_metal=use_metal, fallback_to_e8=fallback_to_e8)
        if e8_fused_encode and eff_codec != "e8_2b":
            raise ValueError("e8_fused_encode requires codec=e8_2b")
        applied_l5_cm: L5R4CompandMode = eff_l5_cm if eff_codec == "l5_r4" else "none"
        arr = np.asarray(vectors)
        if arr.ndim != 2:
            raise ValueError(f"vectors must be a 2D array [N, D], got shape {arr.shape}")
        n_vecs, dim = int(arr.shape[0]), validate_v3_dim(int(arr.shape[1]))
        eff_vs = validate_vector_space(vector_space, dim=dim)

        offs_i32: np.ndarray | None = None
        if doc_offsets is not None:
            if eff_codec == "e8q_c4":
                raise ValueError("e8q_c4 supports dense indexes only")
            offs_i32 = np.ascontiguousarray(doc_offsets, dtype=np.int32)
            if (
                offs_i32.ndim != 1
                or offs_i32.size < 1
                or int(offs_i32[0]) != 0
                or int(offs_i32[-1]) != n_vecs
                or bool(np.any(np.diff(offs_i32) < 0))
            ):
                raise ValueError(
                    f"doc_offsets must be 1D, non-decreasing, start at 0, and end at N={n_vecs}"
                )

        if rerank_precision not in (None, "fp16", *PACKED_TYPES):
            raise ValueError(f"Unsupported rerank_precision {rerank_precision!r}")
        if rerank_precision == "packed10" and (eff_codec != "pq4d_c16" or offs_i32 is not None):
            raise ValueError("packed10 refinement requires a dense pq4d_c16 index")
        if rerank_precision == "grouped9" and eff_codec != "pq4d_c16":
            raise ValueError("grouped9 refinement requires a pq4d_c16 index")
        if eff_codec == "pq4d_c16" and n_vecs * dim * 4 > _vpack_pq4d_builder.BOUNDED_BUILD_THRESHOLD_BYTES:
            buffers = _vpack_pq4d_builder.build_rows(
                arr, seed=fwht_seed, iters=pq_iters, use_metal=use_metal,
                precision=rerank_precision, include_fp16=include_rerank_fp16,
            )
            built_idx = cls(codec=eff_codec, dim=dim, fwht_seed=fwht_seed, doc_offsets_i32=offs_i32,
                            vector_space=eff_vs, **buffers)
            if include_sigma_u8:
                built_idx.ensure_sigma_u8(arr)
            return built_idx
        normed = l2_normalize_f32(arr)
        zero_mask = np.linalg.norm(normed, axis=-1) < np.float32(1e-6)
        has_zero = bool(np.any(zero_mask))
        if has_zero:
            normed[zero_mask] = np.float32(0.0)
        row_type = PACKED_TYPES.get(rerank_precision)
        packed_store = row_type.encode(normed) if row_type is not None else None
        rerank_f16 = (
            np.ascontiguousarray(normed.astype(np.float16), dtype=np.float16)
            if include_rerank_fp16 and packed_store is None
            else None
        )

        if n_vecs == 0:
            mu_f32 = np.zeros((dim,), dtype=np.float32)
            if eff_codec == "gw1b_fwht":
                return cls(
                    codec=eff_codec,
                    dim=dim,
                    fwht_seed=fwht_seed,
                    mu_f32=mu_f32,
                    codes_u32=np.empty((0, dim // 32), dtype=np.uint32),
                    norms_f16=np.empty((0,), dtype=np.float16),
                    doc_offsets_i32=offs_i32,
                    rerank_fp16=rerank_f16,
                    vector_space=eff_vs,
                )
            if eff_codec == "pq4d_c16":
                n_empty_docs = max(0, int(offs_i32.size) - 1) if offs_i32 is not None else 0
                return cls(
                    codec=eff_codec,
                    dim=dim,
                    fwht_seed=fwht_seed,
                    mu_f32=mu_f32,
                    codes_u32=np.empty((0, dim // 32), dtype=np.uint32),
                    codebook_f32=np.zeros((16, 4), dtype=np.float32),
                    scale_bias_f16=np.empty((0, 2), dtype=np.float16),
                    doc_offsets_i32=offs_i32,
                    rerank_fp16=rerank_f16,
                    rerank_packed10=packed_store if rerank_precision == "packed10" else None,
                    rerank_grouped9=packed_store if rerank_precision == "grouped9" else None,
                    vector_space=eff_vs,
                    sigma_u8=np.zeros((n_empty_docs,), dtype=np.uint8) if include_sigma_u8 else None,
                    sigma_scale=0.0,
                )
            if eff_codec == "l5_r4":
                return cls(
                    codec=eff_codec,
                    dim=dim,
                    fwht_seed=fwht_seed,
                    mu_f32=mu_f32,
                    codes_u32=np.empty((0, l5_r4_words_per_vec(dim)), dtype=np.uint32),
                    scale_bias_f16=np.empty((0, 2), dtype=np.float16),
                    doc_offsets_i32=offs_i32,
                    rerank_fp16=rerank_f16,
                    vector_space=eff_vs,
                    l5_compand_mode=applied_l5_cm,
                )
            return cls(
                codec=eff_codec,
                dim=dim,
                fwht_seed=fwht_seed,
                mu_f32=mu_f32,
                codes_u32=np.empty((0, dim // (64 if eff_codec == "e8q_c4" else 16)), dtype=np.uint32),
                scale_bias_f16=np.empty((0, 2), dtype=np.float16),
                doc_offsets_i32=offs_i32,
                rerank_fp16=rerank_f16,
                vector_space=eff_vs,
            )

        if not has_zero:
            mu_f32 = np.ascontiguousarray(
                np.mean(normed, axis=0, dtype=np.float64).astype(np.float32), dtype=np.float32
            )
        elif bool(np.any(~zero_mask)):
            mu_f32 = np.ascontiguousarray(
                np.mean(normed[~zero_mask], axis=0, dtype=np.float64).astype(np.float32),
                dtype=np.float32,
            )
        else:
            mu_f32 = np.zeros((dim,), dtype=np.float32)
        r1, r2 = _cached_fwht_signs(dim, int(fwht_seed))
        mx = _resolve_use_metal(use_metal)

        # Center + 2-pass FWHT in bounded chunks
        chunk = _FWHT_BUILD_ROWS
        d_c_rot = np.empty((n_vecs, dim), dtype=np.float32)
        norms_f16: np.ndarray | None = (
            np.empty((n_vecs,), dtype=np.float16) if eff_codec == "gw1b_fwht" else None
        )

        if mx is not None and n_vecs >= 512:
            mu_mx = mx.array(mu_f32, dtype=mx.float32)  # guard: allow-fp32
            r1_mx = mx.array(r1, dtype=mx.float32)  # guard: allow-fp32
            r2_mx = mx.array(r2, dtype=mx.float32)  # guard: allow-fp32
            for st in range(0, n_vecs, chunk):
                ed = min(st + chunk, n_vecs)
                xc = mx.array(normed[st:ed], dtype=mx.float32) - mu_mx[None, :]  # guard: allow-fp32
                if norms_f16 is not None:
                    rn = mx.sqrt(mx.sum(xc * xc, axis=-1)).astype(mx.float16)
                    mx.eval(rn)  # guard: allow-eval
                    norms_f16[st:ed] = np.array(rn, dtype=np.float16)
                xr = fwht128x2_mlx(xc, r1_mx, r2_mx, chunk_rows=chunk)
                mx.eval(xr)  # guard: allow-eval
                d_c_rot[st:ed] = np.array(xr, dtype=np.float32)
        else:
            for st in range(0, n_vecs, chunk):
                ed = min(st + chunk, n_vecs)
                xc = normed[st:ed] - mu_f32[None, :]
                if norms_f16 is not None:
                    norms_f16[st:ed] = np.linalg.norm(xc, axis=-1).astype(np.float16)
                d_c_rot[st:ed] = fwht128x2(xc, r1, r2)

        if eff_codec == "gw1b_fwht":
            codes_u32 = pack_sign_bits_u32(d_c_rot)
            if has_zero:
                assert norms_f16 is not None
                codes_u32[zero_mask] = np.uint32(0)
                norms_f16[zero_mask] = np.float16(-1.0)
            return cls(
                codec=eff_codec,
                dim=dim,
                fwht_seed=fwht_seed,
                mu_f32=mu_f32,
                codes_u32=codes_u32,
                norms_f16=norms_f16,
                doc_offsets_i32=offs_i32,
                rerank_fp16=rerank_f16,
                vector_space=eff_vs,
            )

        if eff_codec == "pq4d_c16":
            sig_u8_built: np.ndarray | None = None
            sig_scale_built = 0.0
            if not has_zero:
                if include_sigma_u8 and offs_i32 is None:
                    cb_f32, codes_u32, sb_f16, sig_u8_built, sig_scale_built = fit_and_encode_pq4d_c16(
                        d_c_rot,
                        iters=pq_iters,
                        seed=int(fwht_seed) + 1,
                        use_metal=use_metal,
                        return_scale_bias=True,
                        return_sigma_u8=True,
                    )
                else:
                    cb_f32, codes_u32, sb_f16 = fit_and_encode_pq4d_c16(
                        d_c_rot,
                        iters=pq_iters,
                        seed=int(fwht_seed) + 1,
                        use_metal=use_metal,
                        return_scale_bias=True,
                    )
            elif bool(np.any(~zero_mask)):
                nz_idx = np.flatnonzero(~zero_mask)
                cb_f32, nz_codes, nz_sb = fit_and_encode_pq4d_c16(
                    np.ascontiguousarray(d_c_rot[nz_idx], dtype=np.float32),
                    iters=pq_iters,
                    seed=int(fwht_seed) + 1,
                    use_metal=use_metal,
                    return_scale_bias=True,
                )
                codes_u32 = np.zeros((n_vecs, dim // 32), dtype=np.uint32)
                codes_u32[nz_idx] = nz_codes
                sb_f16 = np.empty((n_vecs, 2), dtype=np.float16)
                sb_f16[:, 0] = np.float16(0.0)
                sb_f16[:, 1] = np.float16(1.0)
                sb_f16[nz_idx] = nz_sb
            else:
                cb_f32 = np.zeros((16, 4), dtype=np.float32)
                codes_u32 = np.zeros((n_vecs, dim // 32), dtype=np.uint32)
                sb_f16 = np.empty((n_vecs, 2), dtype=np.float16)
                sb_f16[:, 0] = np.float16(0.0)
                sb_f16[:, 1] = np.float16(1.0)
            if include_sigma_u8 and sig_u8_built is None:
                sig_u8_built, sig_scale_built = compute_pq4d_sigma_u8(
                    d_c_rot,
                    cb_f32,
                    codes_u32,
                    sb_f16,
                    already_rotated=True,
                    doc_offsets=offs_i32,
                )
            return cls(
                codec=eff_codec,
                dim=dim,
                fwht_seed=fwht_seed,
                mu_f32=mu_f32,
                codes_u32=codes_u32,
                codebook_f32=cb_f32,
                scale_bias_f16=sb_f16,
                doc_offsets_i32=offs_i32,
                rerank_fp16=rerank_f16,
                rerank_packed10=packed_store if rerank_precision == "packed10" else None,
                rerank_grouped9=packed_store if rerank_precision == "grouped9" else None,
                vector_space=eff_vs,
                sigma_u8=sig_u8_built,
                sigma_scale=sig_scale_built,
            )

        if eff_codec == "l5_r4":
            codes_u32, sb_f16 = encode_l5_r4(
                d_c_rot,
                symmetric=True,
                encoder=l5_encoder,
                compand_mode=applied_l5_cm,
                alpha_mode=eff_l5_am,
                use_metal=use_metal,
            )
            if has_zero:
                codes_u32[zero_mask] = np.uint32(0)
                sb_f16[zero_mask, 0] = np.float16(0.0)
                sb_f16[zero_mask, 1] = np.float16(1.0)
            return cls(
                codec=eff_codec,
                dim=dim,
                fwht_seed=fwht_seed,
                mu_f32=mu_f32,
                codes_u32=codes_u32,
                scale_bias_f16=sb_f16,
                doc_offsets_i32=offs_i32,
                rerank_fp16=rerank_f16,
                vector_space=eff_vs,
                l5_compand_mode=applied_l5_cm,
            )

        if eff_codec == "e8q_c4":
            codes_u32, sb_f16 = encode_e8q_c4(d_c_rot)
        else:
            codes_u32, sb_f16 = encode_e8_2b(d_c_rot, symmetric=True, use_metal=use_metal, fused=e8_fused_encode)
        if has_zero:
            codes_u32[zero_mask] = np.uint32(0)
            sb_f16[zero_mask, 0] = np.float16(0.0)
            sb_f16[zero_mask, 1] = np.float16(1.0)
        return cls(
            codec=eff_codec,
            dim=dim,
            fwht_seed=fwht_seed,
            mu_f32=mu_f32,
            codes_u32=codes_u32,
            scale_bias_f16=sb_f16,
            doc_offsets_i32=offs_i32,
            rerank_fp16=rerank_f16,
            vector_space=eff_vs,
        )

    @classmethod
    def from_vectors(
        cls,
        vectors: np.ndarray,
        *,
        codec: VPackV3Codec = DEFAULT_VPACK_CODEC,
        doc_offsets: np.ndarray | Sequence[int] | None = None,
        fwht_seed: int = DEFAULT_FWHT_SEED,
        include_rerank_fp16: bool = True,
        rerank_precision: Literal["fp16", "packed10", "grouped9"] | None = None,
        pq_iters: int = 12,
        l5_encoder: Literal["B2_4x2", "B2_1x1"] = "B2_4x2",
        l5_compand_mode: L5R4CompandMode | None = None,
        l5_alpha_mode: L5R4AlphaMode = L5_R4_DEFAULT_ALPHA_MODE,
        fallback_to_e8: bool = False,
        use_metal: bool | Literal["auto"] | None = "auto",
        e8_fused_encode: bool = False,
        vector_space: str | None = None,
        include_sigma_u8: bool = False,
    ) -> CompressedVPackIndex:
        """Build a `.vpack v3` index from `[N, D]` vectors (alias for `build`, works with zero MLX)."""
        return cls.build(
            vectors,
            codec=codec,
            doc_offsets=doc_offsets,
            fwht_seed=fwht_seed,
            include_rerank_fp16=include_rerank_fp16,
            rerank_precision=rerank_precision,
            pq_iters=pq_iters,
            l5_encoder=l5_encoder,
            l5_compand_mode=l5_compand_mode,
            l5_alpha_mode=l5_alpha_mode,
            fallback_to_e8=fallback_to_e8,
            use_metal=use_metal,
            e8_fused_encode=e8_fused_encode,
            vector_space=vector_space,
            include_sigma_u8=include_sigma_u8,
        )

    @classmethod
    def open_mmap(
        cls,
        vpack_path: Path | str,
        *,
        trusted_sidecar_digest: str | None = None,
        load_rerank_sidecar: bool = True,
        madvise: bool = True,
        willneed: bool = False,
    ) -> VPackV3MmapHandle:
        """Open a `.vpack v3` container via read-only zero-copy `mmap` with safe `madvise` hints."""
        return open_vpack_v3(
            vpack_path,
            trusted_sidecar_digest=trusted_sidecar_digest,
            load_rerank_sidecar=load_rerank_sidecar,
            madvise=madvise,
            willneed=willneed,
        )

    def append(
        self,
        vectors: np.ndarray,
        *,
        doc_offsets: np.ndarray | Sequence[int] | None = None,
        use_metal: bool | Literal["auto"] | None = "auto",
        e8_fused_encode: bool = False,
        pq_iters: int = 12,
        l5_encoder: Literal["B2_4x2", "B2_1x1"] = "B2_4x2",
        l5_alpha_mode: L5R4AlphaMode = L5_R4_DEFAULT_ALPHA_MODE,
    ) -> int:
        """Incrementally append `[M, D]` vectors against frozen `mu_f32` and `codebook_f32` (O(1) refit)."""
        if e8_fused_encode and self.codec != "e8_2b":
            raise ValueError("e8_fused_encode requires codec=e8_2b")
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2 or int(arr.shape[1]) != self.dim:
            raise ValueError(f"Expected vectors shape [M, {self.dim}], got {arr.shape}")
        n_new = int(arr.shape[0])

        new_offs_i32: np.ndarray | None = None
        if self.is_multi_vector:
            if doc_offsets is None:
                new_offs_i32 = np.arange(n_new + 1, dtype=np.int32)
            else:
                new_offs_i32 = np.ascontiguousarray(doc_offsets, dtype=np.int32)
                if (
                    new_offs_i32.ndim != 1
                    or new_offs_i32.size < 1
                    or int(new_offs_i32[0]) != 0
                    or int(new_offs_i32[-1]) != n_new
                    or bool(np.any(np.diff(new_offs_i32) < 0))
                ):
                    raise ValueError(
                        f"doc_offsets must be 1D, non-decreasing, start at 0, and end at M={n_new}"
                    )
        elif doc_offsets is not None:
            raise ValueError("Cannot pass doc_offsets when appending to a single-vector Dense index")

        if n_new == 0:
            if self.doc_offsets_i32 is not None and new_offs_i32 is not None and new_offs_i32.size > 1:
                tail = np.full((new_offs_i32.size - 1,), self.num_vectors, dtype=np.int32)
                self.doc_offsets_i32 = np.ascontiguousarray(
                    np.concatenate([self.doc_offsets_i32, tail], axis=0), dtype=np.int32
                )
                self.sigma_u8 = None
                self.sigma_scale = 0.0
                self._maxsim_sigma_cache = None
                self._mlx_cache.clear()
            return 0

        old_n = self.num_vectors
        if old_n == 0 and bool(np.all(self.mu_f32 == np.float32(0.0))):
            built = CompressedVPackIndex.build(
                arr,
                codec=self.codec,
                doc_offsets=new_offs_i32,
                fwht_seed=self.fwht_seed,
                include_rerank_fp16=(self.rerank_fp16 is not None),
                rerank_precision=self.packed_refinement.precision if self.packed_refinement is not None else None,
                pq_iters=pq_iters,
                l5_encoder=l5_encoder,
                l5_compand_mode=self.l5_compand_mode,
                l5_alpha_mode=l5_alpha_mode,
                e8_fused_encode=e8_fused_encode,
                use_metal=use_metal,
                vector_space=self.vector_space,
            )
            self.mu_f32 = built.mu_f32
            self.codes_u32 = built.codes_u32
            self.norms_f16 = built.norms_f16
            self.codebook_f32 = built.codebook_f32
            self.scale_bias_f16 = built.scale_bias_f16
            self.rerank_fp16 = built.rerank_fp16
            self.rerank_packed10 = built.rerank_packed10
            self.rerank_grouped9 = built.rerank_grouped9
            if self.doc_offsets_i32 is not None and built.doc_offsets_i32 is not None:
                if self.doc_offsets_i32.size > 1:
                    self.doc_offsets_i32 = np.ascontiguousarray(
                        np.concatenate([self.doc_offsets_i32, built.doc_offsets_i32[1:]], axis=0),
                        dtype=np.int32,
                    )
                else:
                    self.doc_offsets_i32 = built.doc_offsets_i32
            self._pq4d_fastscan_blocks = None
            self._siftmax_cache = None
            self._maxsim_sigma_cache = None
            self.sigma_u8 = None
            self.sigma_scale = 0.0
            self._mlx_cache.clear()
            return n_new

        normed = l2_normalize_f32(arr)
        zero_mask = np.linalg.norm(normed, axis=-1) < np.float32(1e-6)
        has_zero = bool(np.any(zero_mask))
        if has_zero:
            normed[zero_mask] = np.float32(0.0)
        packed_appended = self.packed_refinement.append(normed) if self.packed_refinement is not None else None
        if self.codec == "pq4d_c16":
            assert self.codebook_f32 is not None
            has_sb = self.scale_bias_f16 is not None
            if (
                has_sb
                and bool(np.all(self.codebook_f32 == np.float32(0.0)))
                and bool(np.all(self.scale_bias_f16[:, 1] > np.float16(0.0)))
                and bool(np.any(~zero_mask))
            ):
                nz_idx = np.flatnonzero(~zero_mask)
                self.mu_f32 = np.ascontiguousarray(
                    np.mean(normed[nz_idx], axis=0, dtype=np.float64).astype(np.float32),
                    dtype=np.float32,
                )
                d_c_rot_nz = fwht128x2(normed[nz_idx] - self.mu_f32[None, :], self._r1_f32, self._r2_f32)
                cb_f32, nz_codes, nz_sb = fit_and_encode_pq4d_c16(
                    d_c_rot_nz,
                    iters=pq_iters,
                    seed=int(self.fwht_seed) + 1,
                    use_metal=use_metal,
                    return_scale_bias=True,
                )
                self.codebook_f32 = cb_f32
                new_codes = np.zeros((n_new, self.dim // 32), dtype=np.uint32)
                new_codes[nz_idx] = nz_codes
                new_sb = np.empty((n_new, 2), dtype=np.float16)
                new_sb[:, 0] = np.float16(0.0)
                new_sb[:, 1] = np.float16(1.0)
                new_sb[nz_idx] = nz_sb
                assert self.scale_bias_f16 is not None
                self.scale_bias_f16 = np.ascontiguousarray(
                    np.concatenate([self.scale_bias_f16, new_sb], axis=0), dtype=np.float16
                )
                self.codes_u32 = np.ascontiguousarray(
                    np.concatenate([self.codes_u32, new_codes], axis=0), dtype=np.uint32
                )
            else:
                enc = encode_pq4d_c16_with_codebook(
                    normed,
                    self.codebook_f32,
                    mu_f32=self.mu_f32,
                    r1_f32=self._r1_f32,
                    r2_f32=self._r2_f32,
                    normalize=False,
                    apply_fwht=True,
                    return_scale_bias=has_sb,
                    use_metal=use_metal,
                )
                if has_sb:
                    new_codes, new_sb = enc  # type: ignore[misc]
                    if has_zero:
                        new_codes[zero_mask] = np.uint32(0)
                        new_sb[zero_mask, 0] = np.float16(0.0)
                        new_sb[zero_mask, 1] = np.float16(1.0)
                    assert self.scale_bias_f16 is not None
                    self.scale_bias_f16 = np.ascontiguousarray(
                        np.concatenate([self.scale_bias_f16, new_sb], axis=0), dtype=np.float16
                    )
                else:
                    new_codes = enc  # type: ignore[assignment]
                self.codes_u32 = np.ascontiguousarray(
                    np.concatenate([self.codes_u32, new_codes], axis=0), dtype=np.uint32
                )
        elif self.codec == "gw1b_fwht":
            assert self.norms_f16 is not None
            xc = normed - self.mu_f32[None, :]
            new_norms = np.linalg.norm(xc, axis=-1).astype(np.float16)
            new_rot = fwht128x2(xc, self._r1_f32, self._r2_f32)
            new_codes = pack_sign_bits_u32(new_rot)
            if has_zero:
                new_codes[zero_mask] = np.uint32(0)
                new_norms[zero_mask] = np.float16(-1.0)
            self.codes_u32 = np.ascontiguousarray(
                np.concatenate([self.codes_u32, new_codes], axis=0), dtype=np.uint32
            )
            self.norms_f16 = np.ascontiguousarray(
                np.concatenate([self.norms_f16, new_norms], axis=0), dtype=np.float16
            )
        elif self.codec == "l5_r4":
            assert self.scale_bias_f16 is not None
            new_rot = fwht128x2(normed - self.mu_f32[None, :], self._r1_f32, self._r2_f32)
            new_codes, new_sb = encode_l5_r4(
                new_rot,
                symmetric=True,
                encoder=l5_encoder,
                compand_mode=self.l5_compand_mode,
                alpha_mode=l5_alpha_mode,
                use_metal=use_metal,
            )
            if has_zero:
                new_codes[zero_mask] = np.uint32(0)
                new_sb[zero_mask, 0] = np.float16(0.0)
                new_sb[zero_mask, 1] = np.float16(1.0)
            self.codes_u32 = np.ascontiguousarray(
                np.concatenate([self.codes_u32, new_codes], axis=0), dtype=np.uint32
            )
            self.scale_bias_f16 = np.ascontiguousarray(
                np.concatenate([self.scale_bias_f16, new_sb], axis=0), dtype=np.float16
            )
        else:
            assert self.scale_bias_f16 is not None
            new_rot = fwht128x2(normed - self.mu_f32[None, :], self._r1_f32, self._r2_f32)
            if self.codec == "e8q_c4":
                new_codes, new_sb = encode_e8q_c4(new_rot)
            else:
                new_codes, new_sb = encode_e8_2b(new_rot, symmetric=True, use_metal=use_metal, fused=e8_fused_encode)
            if has_zero:
                new_codes[zero_mask] = np.uint32(0)
                new_sb[zero_mask, 0] = np.float16(0.0)
                new_sb[zero_mask, 1] = np.float16(1.0)
            self.codes_u32 = np.ascontiguousarray(
                np.concatenate([self.codes_u32, new_codes], axis=0), dtype=np.uint32
            )
            self.scale_bias_f16 = np.ascontiguousarray(
                np.concatenate([self.scale_bias_f16, new_sb], axis=0), dtype=np.float16
            )

        if self.rerank_grouped9 is not None:
            self.rerank_grouped9 = packed_appended
        else:
            self.rerank_packed10 = packed_appended
        if self.rerank_fp16 is not None:
            new_rr = np.ascontiguousarray(normed.astype(np.float16), dtype=np.float16)
            self.rerank_fp16 = np.ascontiguousarray(
                np.concatenate([self.rerank_fp16, new_rr], axis=0), dtype=np.float16
            )
        if self.doc_offsets_i32 is not None and new_offs_i32 is not None:
            shifted = new_offs_i32[1:] + np.int32(old_n)
            self.doc_offsets_i32 = np.ascontiguousarray(
                np.concatenate([self.doc_offsets_i32, shifted], axis=0), dtype=np.int32
            )
        self._pq4d_fastscan_blocks = None
        self._siftmax_cache = None
        self._maxsim_sigma_cache = None
        self.sigma_u8 = None
        self.sigma_scale = 0.0
        self._mu_n2_key = None
        self._mlx_cache.clear()
        return n_new

    def _get_mlx_buffers(
        self,
        mx: Any,
        *,
        need_rerank: bool = False,
        rerank_on_cpu: bool | Literal["auto"] = False,
    ) -> dict[str, Any]:
        c = self._mlx_cache
        if "codes" not in c:
            c["mu"] = mx.array(self.mu_f32, dtype=mx.float32)  # guard: allow-fp32
            c["r1"] = mx.array(self._r1_f32, dtype=mx.float32)  # guard: allow-fp32
            c["r2"] = mx.array(self._r2_f32, dtype=mx.float32)  # guard: allow-fp32
            c["codes"] = mx.array(self.codes_u32, dtype=mx.uint32)
            if self.norms_f16 is not None:
                c["norms"] = mx.array(self.norms_f16, dtype=mx.float16)
            if self.codec == "e8q_c4":
                c["c4_roots"] = mx.array(C4_ROOTS)
            if self.codebook_f32 is not None:
                cb_mx = mx.array(self.codebook_f32, dtype=mx.float32)  # guard: allow-fp32
                c["codebook"] = cb_mx
                c["cb_half_n2"] = mx.array(
                    0.5 * np.sum(self.codebook_f32 * self.codebook_f32, axis=-1),
                    dtype=mx.float32,  # guard: allow-fp32
                )
            if self.scale_bias_f16 is not None:
                c["scale_bias"] = mx.array(self.scale_bias_f16, dtype=mx.float16)
            if self.doc_offsets_i32 is not None:
                c["doc_offsets"] = mx.array(self.doc_offsets_i32, dtype=mx.int32)
            mx.eval(*c.values())  # guard: allow-eval
        offload_rr = _resolve_rerank_on_cpu(rerank_on_cpu, self.rerank_fp16)
        if need_rerank and not offload_rr and "rerank_fp16" not in c and self.rerank_fp16 is not None:
            c["rerank_fp16"] = mx.array(self.rerank_fp16, dtype=mx.float16)
            mx.eval(c["rerank_fp16"])  # guard: allow-eval
        return c

    def _normalize_queries(self, query_vecs: np.ndarray) -> tuple[np.ndarray, bool]:
        q = np.asarray(query_vecs, dtype=np.float32)
        was_1d = q.ndim == 1
        if was_1d:
            q = q[None, :]
        if q.ndim != 2 or int(q.shape[1]) != self.dim:
            raise ValueError(f"Expected query shape [Q, {self.dim}] or [{self.dim}], got {q.shape}")
        if int(q.shape[0]) == 0:
            return np.empty((0, self.dim), dtype=np.float32), was_1d
        q_bad = ~np.all(np.isfinite(q), axis=-1)
        if bool(np.any(q_bad)):
            q_safe = np.where(q_bad[:, None], np.float32(0.0), q)
            q_norm = l2_normalize_f32(q_safe)
            q_norm[q_bad, :] = np.float32(np.nan)
            return q_norm, was_1d
        return l2_normalize_f32(q), was_1d

    def _mu_n2(self) -> float:
        mu = self.mu_f32
        key = (id(mu), int(mu.ctypes.data), int(mu.size))
        if getattr(self, "_mu_n2_key", None) != key:
            self._mu_n2_f64 = float(np.dot(mu.astype(np.float64), mu.astype(np.float64)))
            self._mu_n2_key = key
        return self._mu_n2_f64

    def _prepare_dense_cone_metal(
        self,
        mx: Any,
        q2: np.ndarray,
        *,
        query_cone_proj: QueryConeProjMode,
        q_orig_mx: Any | None = None,
    ) -> tuple[Any, Any | None, Any | None, np.ndarray, bool]:
        """Prepare Metal dense query inputs with optional `alpha*(q)` cone projection (`fs-1e93`)."""
        q_scaled, q_const_ovr, a_safe, active, any_active = compute_query_cone_proj_cpu(
            q2, self.mu_f32, query_cone_proj=query_cone_proj, mu_n2=self._mu_n2()
        )
        if not any_active:
            q_in_mx = q_orig_mx if q_orig_mx is not None else mx.array(q2, dtype=mx.float32)  # guard: allow-fp32
            return q_in_mx, None, None, a_safe, False
        assert q_const_ovr is not None
        q_in_mx = mx.array(q_scaled, dtype=mx.float32)  # guard: allow-fp32
        qc_ovr_mx = mx.array(q_const_ovr, dtype=mx.float32)  # guard: allow-fp32
        act_mx = None if bool(active.all()) else mx.array(active, dtype=mx.bool_)
        return q_in_mx, qc_ovr_mx, act_mx, a_safe, True

    def _score_l5_split_r512_metal(
        self,
        mx: Any,
        bufs: dict[str, Any],
        q_mx: Any,
        *,
        q_const_override: Any | None = None,
        cone_active_mx: Any | None = None,
    ) -> tuple[Any, Any]:
        """Return global row IDs and full L5 scores for the single-query sign shortlist."""
        if "l5_sign_scan" not in bufs:
            words = self.dim // 32
            signs = mx.contiguous(bufs["codes"][:, words : 2 * words])
            bias = bufs["scale_bias"][:, 1].astype(mx.float32)  # guard: allow-fp32
            # L5 stores +1 bias for zero embeddings. The sign scorer uses a negative norm.
            norms = mx.where(bias > 0, -1, mx.sqrt(mx.maximum(-2 * bias, 0))).astype(mx.float16)
            mx.eval(signs, norms)  # guard: allow-eval
            bufs["l5_sign_scan"] = (signs, norms)
        signs, norms = bufs["l5_sign_scan"]
        rot, const = _q_center_fwht_rotate_metal(q_mx, bufs["mu"], bufs["r1"], bufs["r2"])
        const = _override_q_const_metal(mx, const, q_const_override, cone_active_mx)
        planes, delta = quantize_query_4bit_planes_mlx(rot)
        coarse = gw1b_4bq_dense_batch_score_metal(planes, delta, const, signs, norms, self.dim)
        rows = _select_topk_indices_2d_metal(mx, coarse, 512, out_dtype=mx.uint32)
        scores = l5_r4_dense_batch_score_metal(rot, const, bufs["codes"][rows[0]], bufs["scale_bias"][rows[0]])
        return rows, scores

    def _score_dense_stage1_metal(
        self,
        mx: Any,
        bufs: dict[str, Any],
        q_mx: Any,
        *,
        query_bits: int,
        q_const_override: Any | None = None,
        cone_active_mx: Any | None = None,
        cone_scale_mx: Any | None = None,
    ) -> Any:
        """Single-graph Metal Stage-1 Dense scorer `[Q, N]` across all `.vpack v3` codecs (`fs-bxwc`, `fs-7v2y`, `fs-v1z4`)."""
        if self.codec == "gw1b_fwht":
            if query_bits == 1:
                q_bits, q_norm, q_const = _q_center_fwht_signs_metal(
                    q_mx, bufs["mu"], bufs["r1"], bufs["r2"]
                )
                q_const = _override_q_const_metal(mx, q_const, q_const_override, cone_active_mx)
                sc = gw1b_dense_batch_score_metal(
                    q_bits, q_norm, q_const, bufs["codes"], bufs["norms"], self.dim
                )
            else:
                q_planes, q_delta, q_const = _q_center_fwht_4bq_metal(
                    q_mx, bufs["mu"], bufs["r1"], bufs["r2"]
                )
                q_const = _override_q_const_metal(mx, q_const, q_const_override, cone_active_mx)
                sc = gw1b_4bq_dense_batch_score_metal(
                    q_planes, q_delta, q_const, bufs["codes"], bufs["norms"], self.dim
                )
        else:
            q_rot, q_const = _q_center_fwht_rotate_metal(q_mx, bufs["mu"], bufs["r1"], bufs["r2"])
            q_const = _override_q_const_metal(mx, q_const, q_const_override, cone_active_mx)
            if self.codec == "pq4d_c16":
                sc = pq4d_c16_dense_batch_score_metal(
                    q_rot,
                    q_const,
                    bufs["codebook"],
                    bufs["cb_half_n2"],
                    bufs["codes"],
                    bufs.get("scale_bias"),
                )
            elif self.codec == "l5_r4":
                sc = l5_r4_dense_batch_score_metal(
                    q_rot,
                    q_const,
                    bufs["codes"],
                    bufs["scale_bias"],
                    compand_mode=self.l5_compand_mode,
                )
            elif self.codec == "e8q_c4":
                sc = e8q_c4_score_metal(mx, q_rot, q_const, bufs["codes"], bufs["scale_bias"], bufs["c4_roots"])
            else:
                sc = e8_2b_dense_batch_score_metal(q_rot, q_const, bufs["codes"], bufs["scale_bias"])
        if cone_scale_mx is not None:
            guard_mx = mx.array(-1e29, dtype=mx.float32)  # guard: allow-fp32
            sc = mx.where(sc <= guard_mx, sc, sc * cone_scale_mx[:, None])
        return sc

    def score_dense(
        self,
        query_vecs: np.ndarray,
        *,
        use_metal: bool | Literal["auto"] | None = "auto",
        query_bits: int = 4,
        query_vector_space: str | None = None,
        fastscan: bool = True,
        query_cone_proj: QueryConeProjMode = "auto",
    ) -> np.ndarray:
        """Compute Stage-1 compressed Dense similarity scores `[Q, N]` (`[N]` if 1D query).

        For `gw1b_fwht`, `query_bits=4` (default, `fs-moi3`) applies zero-rebuild 4-bit RaBitQ
        asymmetric query scoring over existing on-disk 1-bit `d_bits` (`2x-5.3x` smaller rerank
        budget at `~1.00x` Stage-1 time), while `query_bits=1` selects the legacy 1-bit symmetric scorer.
        With `query_cone_proj="auto"` (default, `fs-1e93`), applies zero-byte query-time orthogonal
        cone projection `alpha*(q)` on non-zero-mean unit-sphere corpora.
        """
        cone_mode = validate_query_cone_proj(query_cone_proj)
        validate_vector_space_match(
            self.vector_space,
            query_vector_space,
            context="CompressedVPackIndex.score_dense",
        )
        query_bits = _validate_query_bits(query_bits)
        q2, was_1d = self._normalize_queries(query_vecs)
        q_n = int(q2.shape[0])
        n_vecs = self.num_vectors
        if q_n == 0 or n_vecs == 0:
            empty = np.empty((q_n, n_vecs), dtype=np.float32)
            return empty[0] if was_1d else empty

        mx = _resolve_use_metal(use_metal)
        if mx is not None and self.dim <= 2048:
            bufs = self._get_mlx_buffers(mx)
            q_in_mx, qc_ovr_mx, act_mx, a_safe, any_active = self._prepare_dense_cone_metal(
                mx, q2, query_cone_proj=cone_mode
            )
            a_mx = mx.array(a_safe, dtype=mx.float32) if any_active else None  # guard: allow-fp32
            sc_all = self._score_dense_stage1_metal(
                mx,
                bufs,
                q_in_mx,
                query_bits=query_bits,
                q_const_override=qc_ovr_mx,
                cone_active_mx=act_mx,
                cone_scale_mx=a_mx,
            )
            mx.eval(sc_all)  # guard: allow-eval
            out = np.array(sc_all, dtype=np.float32)
            return out[0] if was_1d else out

        need_q_sq = self.codec == "gw1b_fwht" and query_bits == 1
        q_rot, q_sq, q_const, a_safe, any_active = _rotate_query_cone_cpu(
            q2,
            self.mu_f32,
            self._r1_f32,
            self._r2_f32,
            query_cone_proj=cone_mode,
            mu_n2=self._mu_n2(),
            need_q_sq=need_q_sq,
        )
        if self.codec == "gw1b_fwht":
            assert self.norms_f16 is not None
            if query_bits == 4:
                q_planes, q_delta = quantize_query_4bit_planes_cpu(q_rot)
                out = gw1b_4bq_score_dense_fast(
                    q_planes, q_delta, q_const, self.codes_u32, self.norms_f16, self.dim
                )
            else:
                q_bits = pack_sign_bits_u32(q_rot)
                q_norm = np.sqrt(q_sq)
                out = gw1b_score_dense_cpu(
                    q_bits, q_norm, q_const, self.codes_u32, self.norms_f16, self.dim, use_fastscan=fastscan
                )
        elif self.codec == "pq4d_c16":
            assert self.codebook_f32 is not None
            if fastscan:
                out = pq4d_c16_score_dense_fastscan(
                    q_rot,
                    q_const,
                    self.codebook_f32,
                    self._get_pq4d_fastscan_blocks(),
                    self.scale_bias_f16,
                    num_vectors=self.num_vectors,
                    lut_bits=21,
                )
            else:
                out = pq4d_c16_score_dense_cpu(
                    q_rot, q_const, self.codebook_f32, self.codes_u32, self.scale_bias_f16
                )
        elif self.codec == "e8q_c4":
            assert self.scale_bias_f16 is not None
            out = e8q_c4_score_cpu(q_rot, q_const, self.codes_u32, self.scale_bias_f16)
        elif self.codec == "l5_r4":
            assert self.scale_bias_f16 is not None
            out = l5_r4_score_dense_cpu(
                q_rot,
                q_const,
                self.codes_u32,
                self.scale_bias_f16,
                compand_mode=self.l5_compand_mode,
                use_fastscan=fastscan,
            )
        else:
            assert self.scale_bias_f16 is not None
            out = e8_2b_score_dense_cpu(
                q_rot, q_const, self.codes_u32, self.scale_bias_f16, use_fastscan=fastscan
            )
        out = apply_query_cone_scale_cpu(out, a_safe, any_active)
        return out[0] if was_1d else out

    def _score_maxsim_stage1_metal(
        self, bufs: dict[str, Any], q: Any, offsets: Any, *, agg: DCNegAgg = "sum"
    ) -> Any:
        """Score normalized tokens. Preserve the leading batch axis if supplied."""
        token_shape = q.shape[:-1]
        flat = q.reshape(-1, self.dim)
        if self.codec == "gw1b_fwht":
            bits, norms, const = _q_center_fwht_signs_metal(flat, bufs["mu"], bufs["r1"], bufs["r2"])
            return gw1b_maxsim_score_metal(
                bits.reshape(*token_shape, self.dim // 32), norms.reshape(*token_shape),
                const.reshape(*token_shape), bufs["codes"], bufs["norms"], offsets, self.dim, agg=agg,
            )
        rotated, const = _q_center_fwht_rotate_metal(flat, bufs["mu"], bufs["r1"], bufs["r2"])
        return pq4d_c16_maxsim_score_metal(
            rotated.reshape(*q.shape), const.reshape(*token_shape), bufs["codebook"],
            bufs["cb_half_n2"], bufs["codes"], offsets, bufs.get("scale_bias"), agg=agg,
        )

    def _score_maxsim_agg_raw(
        self,
        q_normed: np.ndarray,
        offs: np.ndarray,
        *,
        agg: DCNegAgg,
        use_metal: bool | Literal["auto"] | None,
        eff_qbits: int,
        query_vector_space: str | None,
        fastscan: bool,
        fastscan_polish_top_r: int,
        allow_bitset: np.ndarray | None,
        allowed_docs: np.ndarray | None,
    ) -> np.ndarray:
        """Internal multi-vector MaxSim / negative-agg scorer over validated 3D `[N_q, Q, D]` queries."""
        n_q, q_toks = int(q_normed.shape[0]), int(q_normed.shape[1])
        n_docs = int(offs.size) - 1
        if n_q == 0 or n_docs == 0:
            return np.empty((n_q, n_docs), dtype=np.float32)

        nonempty_mask = np.diff(offs) > 0
        if (allowed_docs is not None and int(allowed_docs.size) == 0) or self.num_vectors == 0:
            return np.full((n_q, n_docs), np.float32(-1e30), dtype=np.float32)

        if q_toks == 0:
            valid = nonempty_mask.copy()
            if allowed_docs is not None:
                allow_m = np.zeros((n_docs,), dtype=np.bool_)
                allow_m[allowed_docs] = True
                valid &= allow_m
            row = np.where(valid, np.float32(0.0), np.float32(-1e30)).astype(np.float32)
            return np.ascontiguousarray(np.broadcast_to(row[None, :], (n_q, n_docs)).copy(), dtype=np.float32)

        mx = _resolve_use_metal(use_metal)
        prefer_cpu_filtered_fs = (
            fastscan
            and use_metal is not True
            and allow_bitset is not None
            and allowed_docs is not None
            and int(allowed_docs.size) < n_docs
        )
        can_metal_ms = (
            mx is not None
            and not prefer_cpu_filtered_fs
            and self.dim <= 2048
            and (
                (self.codec == "gw1b_fwht" and eff_qbits == 1)
                or (self.codec == "pq4d_c16" and self.dim <= 1024)
            )
        )

        if can_metal_ms:
            assert mx is not None
            bufs = self._get_mlx_buffers(mx)
            offs_mx = (
                bufs["doc_offsets"]
                if (offs is self.doc_offsets_i32 and "doc_offsets" in bufs)
                else mx.array(offs, dtype=mx.int32)
            )
            tokens = q_normed[0] if n_q == 1 else q_normed
            q_mx = mx.array(np.ascontiguousarray(tokens), dtype=mx.float32)  # guard: allow-fp32
            sc_mx = self._score_maxsim_stage1_metal(bufs, q_mx, offs_mx, agg=agg)
            mx.eval(sc_mx)  # guard: allow-eval
            out = np.array(sc_mx, dtype=np.float32).reshape(n_q, n_docs)
        elif fastscan and self.codec == "pq4d_c16":
            assert self.codebook_f32 is not None
            packed = self._get_pq4d_fastscan_blocks()
            q_flat = np.ascontiguousarray(q_normed.reshape(n_q * q_toks, self.dim), dtype=np.float32)
            q_rot, _, q_const = _rotate_query_cpu(
                q_flat, self.mu_f32, self._r1_f32, self._r2_f32
            )
            out = pq4d_c16_score_maxsim_fastscan(
                q_rot.reshape(n_q, q_toks, self.dim),
                q_const.reshape(n_q, q_toks),
                self.codebook_f32,
                packed,
                offs,
                self.scale_bias_f16,
                raw_codes=self.codes_u32,
                polish_top_r=int(fastscan_polish_top_r),
                agg=agg,
                allow_bitset=allow_bitset,
            )
        elif fastscan and self.codec == "gw1b_fwht" and eff_qbits == 1:
            assert self.norms_f16 is not None
            q_flat = np.ascontiguousarray(q_normed.reshape(n_q * q_toks, self.dim), dtype=np.float32)
            _, q_bits, q_norm, q_const = prepare_queries_cpu(
                q_flat, self.mu_f32, self._r1_f32, self._r2_f32
            )
            out = gw1b_1bq_score_maxsim_fast(
                q_bits.reshape(n_q, q_toks, self.dim // 32),
                q_norm.reshape(n_q, q_toks),
                q_const.reshape(n_q, q_toks),
                self.codes_u32,
                self.norms_f16,
                offs,
                self.dim,
                agg=agg,
                allow_bitset=allow_bitset,
            )
        elif fastscan and self.codec == "gw1b_fwht" and eff_qbits == 4:
            assert self.norms_f16 is not None
            q_flat = np.ascontiguousarray(q_normed.reshape(n_q * q_toks, self.dim), dtype=np.float32)
            q_rot, _, q_const = _rotate_query_cpu(
                q_flat, self.mu_f32, self._r1_f32, self._r2_f32
            )
            q_planes, q_delta = quantize_query_4bit_planes_cpu(q_rot)
            out = gw1b_4bq_score_maxsim_fast(
                q_planes.reshape(n_q, q_toks, *q_planes.shape[1:]),
                q_delta.reshape(n_q, q_toks),
                q_const.reshape(n_q, q_toks),
                self.codes_u32,
                self.norms_f16,
                offs,
                self.dim,
                agg=agg,
                allow_bitset=allow_bitset,
            )
        elif fastscan and self.codec == "e8_2b":
            assert self.scale_bias_f16 is not None
            q_flat = np.ascontiguousarray(q_normed.reshape(n_q * q_toks, self.dim), dtype=np.float32)
            q_rot, _, q_const = _rotate_query_cpu(
                q_flat, self.mu_f32, self._r1_f32, self._r2_f32
            )
            out = e8_2b_score_maxsim_fastscan(
                q_rot.reshape(n_q, q_toks, self.dim),
                q_const.reshape(n_q, q_toks),
                self.codes_u32,
                self.scale_bias_f16,
                offs,
                agg=agg,
                allow_bitset=allow_bitset,
            )
        elif fastscan and self.codec == "l5_r4":
            assert self.scale_bias_f16 is not None
            q_flat = np.ascontiguousarray(q_normed.reshape(n_q * q_toks, self.dim), dtype=np.float32)
            q_rot, _, q_const = _rotate_query_cpu(
                q_flat, self.mu_f32, self._r1_f32, self._r2_f32
            )
            out = l5_r4_score_maxsim_fastscan(
                q_rot.reshape(n_q, q_toks, self.dim),
                q_const.reshape(n_q, q_toks),
                self.codes_u32,
                self.scale_bias_f16,
                offs,
                compand_mode=self.l5_compand_mode,
                agg=agg,
                allow_bitset=allow_bitset,
            )
        else:
            out = np.empty((n_q, n_docs), dtype=np.float32)
            use_metal_dense = (
                use_metal
                if (
                    self.codec in ("e8_2b", "l5_r4")
                    or (self.codec == "gw1b_fwht" and eff_qbits == 4)
                )
                else False
            )
            for qi in range(n_q):
                tok_scores = self.score_dense(
                    q_normed[qi],
                    use_metal=use_metal_dense,
                    query_bits=eff_qbits,
                    query_vector_space=query_vector_space,
                    fastscan=fastscan,
                    query_cone_proj="off",
                )
                out[qi] = _maxsim_aggregate_with_mode_cpu(tok_scores, offs, agg=agg)

        if not bool(np.all(nonempty_mask)):
            out[:, ~nonempty_mask] = np.float32(-1e30)
        if allowed_docs is not None:
            allow_m = np.zeros((n_docs,), dtype=np.bool_)
            allow_m[allowed_docs] = True
            out[:, ~allow_m] = np.float32(-1e30)
        return out

    def _score_dc_maxsim_sparse_subset(
        self,
        qp_norm: np.ndarray,
        qn_norm: np.ndarray | None,
        offs: np.ndarray,
        allowed_docs: np.ndarray,
        *,
        alpha: float,
        neg_agg: DCNegAgg,
        eff_qbits: int,
        fastscan: bool,
        fastscan_polish_top_r: int,
    ) -> np.ndarray:
        """O(n_allowed) sparse-filtered DC-MaxSim scorer sharing gathered subset tokens across `q_pos`/`q_neg`."""
        n_q = int(qp_norm.shape[0])
        n_docs = int(offs.size) - 1
        n_allowed = int(allowed_docs.size)
        out = np.full((n_q, n_docs), np.float32(-1e30), dtype=np.float32)
        if n_q == 0 or n_allowed == 0 or self.num_vectors == 0:
            return out

        starts = offs[allowed_docs]
        ends = offs[allowed_docs + 1]
        lens = ends - starts
        sub_offsets = np.zeros((n_allowed + 1,), dtype=np.int32)
        np.cumsum(lens, out=sub_offsets[1:])
        total_sub_toks = int(sub_offsets[-1])
        if total_sub_toks == 0:
            return out

        valid_sub = lens > 0
        q_pos_toks = int(qp_norm.shape[1])
        has_neg = qn_norm is not None and alpha > 0.0 and int(qn_norm.shape[1]) > 0

        use_fused_docids = (
            fastscan
            and n_docs <= 262144
            and (
                (self.codec == "gw1b_fwht" and eff_qbits in (1, 4))
                or self.codec in ("e8_2b", "l5_r4")
            )
        )
        if use_fused_docids:
            def _score_fused_batch(q_3d: np.ndarray, agg: DCNegAgg) -> np.ndarray:
                qt = int(q_3d.shape[1])
                if qt == 0:
                    row0 = np.where(valid_sub, np.float32(0.0), np.float32(-1e30)).astype(np.float32)
                    return np.ascontiguousarray(np.broadcast_to(row0[None, :], (n_q, n_allowed)).copy(), dtype=np.float32)
                q_flat = np.ascontiguousarray(q_3d.reshape(n_q * qt, self.dim), dtype=np.float32)
                q_rot, q_sq, q_const = _rotate_query_cpu(
                    q_flat, self.mu_f32, self._r1_f32, self._r2_f32
                )
                if self.codec == "gw1b_fwht":
                    assert self.norms_f16 is not None
                    if eff_qbits == 4:
                        q_planes, q_delta = quantize_query_4bit_planes_cpu(q_rot)
                        full_sc = gw1b_4bq_score_maxsim_fast(
                            q_planes.reshape(n_q, qt, *q_planes.shape[1:]),
                            q_delta.reshape(n_q, qt),
                            q_const.reshape(n_q, qt),
                            self.codes_u32,
                            self.norms_f16,
                            offs,
                            self.dim,
                            agg=agg,
                            doc_ids=allowed_docs,
                        )
                    else:
                        q_bits = pack_sign_bits_u32(q_rot)
                        q_norm = np.sqrt(q_sq)
                        full_sc = gw1b_1bq_score_maxsim_fast(
                            q_bits.reshape(n_q, qt, self.dim // 32),
                            q_norm.reshape(n_q, qt),
                            q_const.reshape(n_q, qt),
                            self.codes_u32,
                            self.norms_f16,
                            offs,
                            self.dim,
                            agg=agg,
                            doc_ids=allowed_docs,
                        )
                elif self.codec == "l5_r4":
                    assert self.scale_bias_f16 is not None
                    full_sc = l5_r4_score_maxsim_fastscan(
                        q_rot.reshape(n_q, qt, self.dim),
                        q_const.reshape(n_q, qt),
                        self.codes_u32,
                        self.scale_bias_f16,
                        offs,
                        compand_mode=self.l5_compand_mode,
                        agg=agg,
                        doc_ids=allowed_docs,
                    )
                else:
                    assert self.scale_bias_f16 is not None
                    full_sc = e8_2b_score_maxsim_fastscan(
                        q_rot.reshape(n_q, qt, self.dim),
                        q_const.reshape(n_q, qt),
                        self.codes_u32,
                        self.scale_bias_f16,
                        offs,
                        agg=agg,
                        doc_ids=allowed_docs,
                    )
                return np.ascontiguousarray(full_sc[:, allowed_docs], dtype=np.float32)

            s_pos_sub = _score_fused_batch(qp_norm, "sum")
            if not has_neg:
                out[:, allowed_docs] = s_pos_sub
            else:
                assert qn_norm is not None
                s_neg_sub = _score_fused_batch(qn_norm, neg_agg)
                for qi in range(n_q):
                    out[qi, allowed_docs] = _combine_dc_scores(
                        s_pos_sub[qi], s_neg_sub[qi], alpha, valid_mask=valid_sub
                    )
            return out

        spans = [
            np.arange(int(s), int(e), dtype=np.int32)
            for s, e in zip(starts.tolist(), ends.tolist())
            if e > s
        ]
        flat_toks = np.concatenate(spans)

        use_pq_fs = fastscan and self.codec == "pq4d_c16" and total_sub_toks >= 128
        sub_codes_u32 = (
            np.ascontiguousarray(self.codes_u32[flat_toks], dtype=np.uint32) if use_pq_fs else None
        )
        sub_packed = (
            pack_pq4d_c16_fastscan_blocks(sub_codes_u32) if sub_codes_u32 is not None else None
        )
        sub_sb_f16 = (
            np.ascontiguousarray(self.scale_bias_f16[flat_toks], dtype=np.float16)
            if (use_pq_fs and self.scale_bias_f16 is not None)
            else None
        )

        if sub_packed is not None:
            assert self.codebook_f32 is not None

            def _score_pq_sub_batch(q_3d: np.ndarray, agg: DCNegAgg) -> np.ndarray:
                qt = int(q_3d.shape[1])
                if qt == 0:
                    row0 = np.where(valid_sub, np.float32(0.0), np.float32(-1e30)).astype(np.float32)
                    return np.ascontiguousarray(np.broadcast_to(row0[None, :], (n_q, n_allowed)).copy(), dtype=np.float32)
                q_flat = np.ascontiguousarray(q_3d.reshape(n_q * qt, self.dim), dtype=np.float32)
                q_rot, _, q_const = _rotate_query_cpu(
                    q_flat, self.mu_f32, self._r1_f32, self._r2_f32
                )
                return pq4d_c16_score_maxsim_fastscan(
                    q_rot.reshape(n_q, qt, self.dim),
                    q_const.reshape(n_q, qt),
                    self.codebook_f32,
                    sub_packed,
                    sub_offsets,
                    sub_sb_f16,
                    raw_codes=sub_codes_u32,
                    polish_top_r=int(fastscan_polish_top_r),
                    agg=agg,
                )

            s_pos_sub = _score_pq_sub_batch(qp_norm, "sum")
            if not has_neg:
                out[:, allowed_docs] = s_pos_sub
            else:
                assert qn_norm is not None
                s_neg_sub = _score_pq_sub_batch(qn_norm, neg_agg)
                for qi in range(n_q):
                    out[qi, allowed_docs] = _combine_dc_scores(
                        s_pos_sub[qi], s_neg_sub[qi], alpha, valid_mask=valid_sub
                    )
            return out

        def _score_sub_one(q_2d: np.ndarray, agg: DCNegAgg) -> np.ndarray:
            qt = int(q_2d.shape[0])
            if qt == 0:
                return np.where(valid_sub, np.float32(0.0), np.float32(-1e30)).astype(np.float32)
            q_rot, q_sq, q_const = _rotate_query_cpu(
                q_2d, self.mu_f32, self._r1_f32, self._r2_f32
            )
            tok_sc = self._score_dense_subset_cpu(
                q_rot, q_sq, q_const, flat_toks, query_bits=eff_qbits, fastscan=fastscan
            )
            return _maxsim_aggregate_with_mode_cpu(tok_sc, sub_offsets, agg=agg)

        for qi in range(n_q):
            s_pos_sub = (
                np.where(valid_sub, np.float32(0.0), np.float32(-1e30)).astype(np.float32)
                if q_pos_toks == 0
                else _score_sub_one(qp_norm[qi], "sum")
            )
            if not has_neg:
                out[qi, allowed_docs] = s_pos_sub
            else:
                assert qn_norm is not None
                s_neg_sub = _score_sub_one(qn_norm[qi], neg_agg)
                out[qi, allowed_docs] = _combine_dc_scores(
                    s_pos_sub, s_neg_sub, alpha, valid_mask=valid_sub
                )
        return out

    def score_dc_maxsim(
        self,
        q_pos: np.ndarray,
        q_neg: np.ndarray | None = None,
        *,
        neg_weight: float = 1.0,
        neg_agg: DCNegAgg = "sum",
        doc_offsets: np.ndarray | Sequence[int] | None = None,
        use_metal: bool | Literal["auto"] | None = "auto",
        query_bits: int | None = None,
        query_vector_space: str | None = None,
        fastscan: bool = True,
        fastscan_polish_top_r: int = 64,
        allow_ids: Sequence[int] | set[int] | frozenset[int] | np.ndarray | None = None,
        allow_mask: np.ndarray | None = None,
        allow_bitset: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute exact Difference-of-Convex `DC-MaxSim` document scores over existing `.vpack v3` codecs.

        Computes `S_DC(Q+, Q-, D) = MaxSim(Q+, D) - neg_weight * Agg_neg(max_{d in D} s(q-, d))`
        with zero index format changes and zero extra index RAM across `gw1b_fwht` (`query_bits=1`
        or `4`), `pq4d_c16`, `e8_2b`, and `l5_r4`. When `q_neg is None`, `neg_weight == 0.0`, or
        `q_neg` is empty (`Q- == 0`), returns exact bit-identical `score_maxsim` scores.
        """
        self._check_maxsim_refinement(doc_offsets)
        if self.codec == "e8q_c4":
            raise ValueError("e8q_c4 supports dense search only; MaxSim is unavailable")
        if self.codes_u32 is None:
            raise ValueError("CompressedVPackIndex views have been released")
        validate_vector_space_match(
            self.vector_space,
            query_vector_space,
            context="CompressedVPackIndex.score_dc_maxsim",
        )
        alpha = _validate_neg_weight(neg_weight)
        eff_agg = validate_dc_neg_agg(neg_agg)
        qb_opt = _validate_query_bits_opt(query_bits)
        eff_qbits = qb_opt if qb_opt is not None else (1 if self.codec == "gw1b_fwht" else 4)
        _resolve_use_metal(use_metal)

        offs = (
            _validate_doc_offsets(doc_offsets, self.num_vectors)
            if doc_offsets is not None
            else self.doc_offsets_i32
        )
        if offs is None:
            raise ValueError("score_dc_maxsim requires `doc_offsets` on the index or as an argument")
        if doc_offsets is None:
            offs = _validate_doc_offsets(offs, self.num_vectors)
        n_docs = int(offs.size) - 1

        allow_bs, allowed_docs = _resolve_dc_allow_filter(allow_ids, allow_mask, allow_bitset, n_docs)
        qp_raw, qn_raw, was_single = _validate_dc_queries_raw(q_pos, q_neg, self.dim)
        n_q = int(qp_raw.shape[0])
        if n_q == 0 or n_docs == 0:
            empty = np.empty((n_q, n_docs), dtype=np.float32)
            return empty[0] if was_single else empty

        has_neg = qn_raw is not None and alpha > 0.0 and int(qn_raw.shape[1]) > 0
        # Zero-overhead bit-identical identity path when positive-only & unfiltered
        if (
            not has_neg
            and allow_bs is None
            and qb_opt is None
            and int(qp_raw.shape[1]) > 0
            and self.num_vectors > 0
        ):
            out = self.score_maxsim(
                qp_raw,
                doc_offsets=None if doc_offsets is None else offs,
                use_metal=use_metal,
                query_vector_space=query_vector_space,
                fastscan=fastscan,
                fastscan_polish_top_r=fastscan_polish_top_r,
            )
            return out[0] if was_single else out

        qp_norm = l2_normalize_f32(qp_raw)
        qn_norm = l2_normalize_f32(qn_raw) if has_neg and qn_raw is not None else None

        if allowed_docs is not None and (int(allowed_docs.size) * 4 <= n_docs or int(allowed_docs.size) <= 512):
            out = self._score_dc_maxsim_sparse_subset(
                qp_norm,
                qn_norm,
                offs,
                allowed_docs,
                alpha=alpha,
                neg_agg=eff_agg,
                eff_qbits=eff_qbits,
                fastscan=fastscan,
                fastscan_polish_top_r=fastscan_polish_top_r,
            )
            return out[0] if was_single else out

        s_pos = self._score_maxsim_agg_raw(
            qp_norm,
            offs,
            agg="sum",
            use_metal=use_metal,
            eff_qbits=eff_qbits,
            query_vector_space=query_vector_space,
            fastscan=fastscan,
            fastscan_polish_top_r=fastscan_polish_top_r,
            allow_bitset=allow_bs,
            allowed_docs=allowed_docs,
        )
        if not has_neg:
            return s_pos[0] if was_single else s_pos

        assert qn_norm is not None
        s_neg = self._score_maxsim_agg_raw(
            qn_norm,
            offs,
            agg=eff_agg,
            use_metal=use_metal,
            eff_qbits=eff_qbits,
            query_vector_space=query_vector_space,
            fastscan=fastscan,
            fastscan_polish_top_r=fastscan_polish_top_r,
            allow_bitset=allow_bs,
            allowed_docs=allowed_docs,
        )
        valid_mask = np.diff(offs) > 0
        if allowed_docs is not None:
            allow_m = np.zeros((n_docs,), dtype=np.bool_)
            allow_m[allowed_docs] = True
            valid_mask &= allow_m
        out = _combine_dc_scores(s_pos, s_neg, alpha, valid_mask=valid_mask)
        return out[0] if was_single else out

    def score_maxsim(
        self,
        query_toks: np.ndarray,
        *,
        doc_offsets: np.ndarray | Sequence[int] | None = None,
        use_metal: bool | Literal["auto"] | None = "auto",
        query_bits: int | None = None,
        query_vector_space: str | None = None,
        fastscan: bool = True,
        fastscan_polish_top_r: int = 64,
        q_neg: np.ndarray | None = None,
        neg_weight: float = 1.0,
        neg_agg: DCNegAgg = "sum",
        allow_ids: Sequence[int] | set[int] | frozenset[int] | np.ndarray | None = None,
        allow_mask: np.ndarray | None = None,
        allow_bitset: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute Stage-1 compressed `MaxSim` (or opt-in `DC-MaxSim` when `q_neg` is given) document scores.

        Accepts `[Q_toks, D]` (returns `[N_docs]`) or `[N_q, Q_toks, D]` (returns `[N_q, N_docs]`).
        When `q_neg is None` and optional DC/filter arguments are omitted, executes the zero-overhead
        bit-identical legacy `MaxSim` fast path.
        """
        self._check_maxsim_refinement(doc_offsets)
        if self.codec == "e8q_c4":
            raise ValueError("e8q_c4 supports dense search only; MaxSim is unavailable")
        if (
            q_neg is not None
            or type(neg_weight) not in (int, float)
            or neg_weight != 1.0
            or type(neg_agg) is not str
            or neg_agg != "sum"
            or query_bits is not None
            or allow_ids is not None
            or allow_mask is not None
            or allow_bitset is not None
        ):
            return self.score_dc_maxsim(
                query_toks,
                q_neg,
                neg_weight=neg_weight,
                neg_agg=neg_agg,
                doc_offsets=doc_offsets,
                use_metal=use_metal,
                query_bits=query_bits,
                query_vector_space=query_vector_space,
                fastscan=fastscan,
                fastscan_polish_top_r=fastscan_polish_top_r,
                allow_ids=allow_ids,
                allow_mask=allow_mask,
                allow_bitset=allow_bitset,
            )
        validate_vector_space_match(
            self.vector_space,
            query_vector_space,
            context="CompressedVPackIndex.score_maxsim",
        )
        offs = (
            _validate_doc_offsets(doc_offsets, self.num_vectors)
            if doc_offsets is not None
            else self.doc_offsets_i32
        )
        if offs is None:
            raise ValueError("score_maxsim requires `doc_offsets` on the index or as an argument")
        if (
            offs.ndim != 1
            or offs.size < 1
            or int(offs[0]) != 0
            or int(offs[-1]) != self.num_vectors
            or bool(np.any(np.diff(offs) < 0))
        ):
            raise ValueError(
                f"doc_offsets must be 1D, non-decreasing, start at 0, and end at N={self.num_vectors}"
            )
        n_docs = int(offs.size) - 1

        q_arr = np.asarray(query_toks, dtype=np.float32)
        was_2d = q_arr.ndim == 2
        if was_2d:
            q_arr = q_arr[None, :, :]
        if q_arr.ndim != 3 or int(q_arr.shape[2]) != self.dim:
            raise ValueError(
                f"Expected query_toks shape [Q_toks, {self.dim}] or [N_q, Q_toks, {self.dim}], got {q_arr.shape}"
            )
        n_q = int(q_arr.shape[0])
        q_toks = int(q_arr.shape[1])
        if n_q == 0 or n_docs == 0:
            empty = np.empty((n_q, n_docs), dtype=np.float32)
            return empty[0] if was_2d else empty
        if q_toks == 0:
            nonempty_m = np.diff(offs) > 0
            row0 = np.where(nonempty_m, np.float32(0.0), np.float32(-1e30)).astype(np.float32)
            out0 = np.ascontiguousarray(np.broadcast_to(row0[None, :], (n_q, n_docs)).copy(), dtype=np.float32)
            return out0[0] if was_2d else out0

        q_normed = l2_normalize_f32(q_arr)
        mx = _resolve_use_metal(use_metal)
        can_metal_ms = (
            mx is not None
            and self.dim <= 2048
            and (self.codec == "gw1b_fwht" or (self.codec == "pq4d_c16" and self.dim <= 1024))
        )

        if can_metal_ms:
            assert mx is not None
            bufs = self._get_mlx_buffers(mx)
            offs_mx = (
                bufs["doc_offsets"]
                if (doc_offsets is None and "doc_offsets" in bufs)
                else mx.array(offs, dtype=mx.int32)
            )
            tokens = q_normed[0] if n_q == 1 else q_normed
            q_mx = mx.array(np.ascontiguousarray(tokens), dtype=mx.float32)  # guard: allow-fp32
            sc_mx = self._score_maxsim_stage1_metal(bufs, q_mx, offs_mx)
            mx.eval(sc_mx)  # guard: allow-eval
            out = np.array(sc_mx, dtype=np.float32).reshape(n_q, n_docs)
            return out[0] if was_2d else out

        # CPU fallback (covers all 4 codecs including `e8_2b` & `l5_r4`; match Metal `gw1b_maxsim_score_metal` 1bQ)
        if fastscan and self.codec == "pq4d_c16":
            assert self.codebook_f32 is not None
            packed = self._get_pq4d_fastscan_blocks()
            q_flat = np.ascontiguousarray(q_normed.reshape(n_q * q_toks, self.dim), dtype=np.float32)
            q_rot, _, q_const = _rotate_query_cpu(
                q_flat, self.mu_f32, self._r1_f32, self._r2_f32
            )
            out = pq4d_c16_score_maxsim_fastscan(
                q_rot.reshape(n_q, q_toks, self.dim),
                q_const.reshape(n_q, q_toks),
                self.codebook_f32,
                packed,
                offs,
                self.scale_bias_f16,
                raw_codes=self.codes_u32,
                polish_top_r=int(fastscan_polish_top_r),
            )
            return out[0] if was_2d else out
        if fastscan and self.codec == "gw1b_fwht":
            assert self.norms_f16 is not None
            q_flat = np.ascontiguousarray(q_normed.reshape(n_q * q_toks, self.dim), dtype=np.float32)
            _, q_bits, q_norm, q_const = prepare_queries_cpu(
                q_flat, self.mu_f32, self._r1_f32, self._r2_f32
            )
            out = gw1b_1bq_score_maxsim_fast(
                q_bits.reshape(n_q, q_toks, self.dim // 32),
                q_norm.reshape(n_q, q_toks),
                q_const.reshape(n_q, q_toks),
                self.codes_u32,
                self.norms_f16,
                offs,
                self.dim,
                agg="sum",
            )
            return out[0] if was_2d else out
        if fastscan and self.codec == "e8_2b":
            assert self.scale_bias_f16 is not None
            q_flat = np.ascontiguousarray(q_normed.reshape(n_q * q_toks, self.dim), dtype=np.float32)
            q_rot, _, q_const = _rotate_query_cpu(
                q_flat, self.mu_f32, self._r1_f32, self._r2_f32
            )
            out = e8_2b_score_maxsim_fastscan(
                q_rot.reshape(n_q, q_toks, self.dim),
                q_const.reshape(n_q, q_toks),
                self.codes_u32,
                self.scale_bias_f16,
                offs,
                agg="sum",
            )
            return out[0] if was_2d else out
        if fastscan and self.codec == "l5_r4":
            assert self.scale_bias_f16 is not None
            q_flat = np.ascontiguousarray(q_normed.reshape(n_q * q_toks, self.dim), dtype=np.float32)
            q_rot, _, q_const = _rotate_query_cpu(
                q_flat, self.mu_f32, self._r1_f32, self._r2_f32
            )
            out = l5_r4_score_maxsim_fastscan(
                q_rot.reshape(n_q, q_toks, self.dim),
                q_const.reshape(n_q, q_toks),
                self.codes_u32,
                self.scale_bias_f16,
                offs,
                compand_mode=self.l5_compand_mode,
                agg="sum",
            )
            return out[0] if was_2d else out
        out = np.empty((n_q, n_docs), dtype=np.float32)
        for qi in range(n_q):
            tok_scores = self.score_dense(
                q_normed[qi],
                use_metal=use_metal if self.codec in ("e8_2b", "l5_r4") else False,
                query_bits=1 if self.codec == "gw1b_fwht" else 4,
                query_vector_space=query_vector_space,
                fastscan=fastscan,
                query_cone_proj="off",
            )
            out[qi] = maxsim_aggregate_cpu(tok_scores, offs)
        return out[0] if was_2d else out

    def _score_dense_subset_cpu(
        self,
        q_rot: np.ndarray,
        q_sq: np.ndarray,
        q_const: np.ndarray,
        subset_ids: np.ndarray,
        *,
        query_bits: int = 4,
        fastscan: bool = True,
        cpu_backend: CpuBackendMode = "auto",
        max_threads: int = 0,
        cone_scale: np.ndarray | None = None,
        cone_any_active: bool = False,
    ) -> np.ndarray:
        """Score `[Q, M]` strictly over the indexed `subset_ids` without touching disallowed rows."""
        sub_codes = np.ascontiguousarray(self.codes_u32[subset_ids], dtype=np.uint32)
        if self.codec == "gw1b_fwht":
            assert self.norms_f16 is not None
            sub_norms = np.ascontiguousarray(self.norms_f16[subset_ids], dtype=np.float16)
            if query_bits == 4:
                q_planes, q_delta = quantize_query_4bit_planes_cpu(q_rot)
                out = gw1b_4bq_score_dense_fast(
                    q_planes, q_delta, q_const, sub_codes, sub_norms, self.dim,
                    cpu_backend=cpu_backend, max_threads=max_threads,
                )
            else:
                q_bits = pack_sign_bits_u32(q_rot)
                q_norm = np.sqrt(q_sq)
                out = gw1b_score_dense_cpu(
                    q_bits, q_norm, q_const, sub_codes, sub_norms, self.dim, use_fastscan=fastscan,
                    cpu_backend=cpu_backend, max_threads=max_threads,
                )
        elif self.codec == "pq4d_c16":
            assert self.codebook_f32 is not None
            sub_sb = (
                np.ascontiguousarray(self.scale_bias_f16[subset_ids], dtype=np.float16)
                if self.scale_bias_f16 is not None
                else None
            )
            out = pq4d_c16_score_dense_cpu(q_rot, q_const, self.codebook_f32, sub_codes, sub_sb)
        elif self.codec == "l5_r4":
            assert self.scale_bias_f16 is not None
            sub_sb = np.ascontiguousarray(self.scale_bias_f16[subset_ids], dtype=np.float16)
            out = l5_r4_score_dense_cpu(
                q_rot, q_const, sub_codes, sub_sb, compand_mode=self.l5_compand_mode, use_fastscan=fastscan,
                cpu_backend=cpu_backend, max_threads=max_threads,
            )
        else:
            assert self.scale_bias_f16 is not None
            sub_sb = np.ascontiguousarray(self.scale_bias_f16[subset_ids], dtype=np.float16)
            if self.codec == "e8q_c4":
                out = e8q_c4_score_cpu(q_rot, q_const, sub_codes, sub_sb)
            else:
                out = e8_2b_score_dense_cpu(
                    q_rot, q_const, sub_codes, sub_sb, use_fastscan=fastscan,
                    cpu_backend=cpu_backend, max_threads=max_threads,
                )
        if cone_any_active and cone_scale is not None:
            out = apply_query_cone_scale_cpu(out, cone_scale, True)
        return out

    def _search_dense_filtered(
        self,
        q2: np.ndarray,
        k: int,
        *,
        rerank_top_r: int,
        rr_store: np.ndarray | None,
        use_metal: bool | Literal["auto"] | None,
        query_bits: int,
        query_vector_space: str | None,
        allow_bitset: np.ndarray,
        allowed_ids: np.ndarray,
        prefer_masked_scan: bool = False,
        cpu_backend: CpuBackendMode = "auto",
        max_threads: int = 0,
        query_cone_proj: QueryConeProjMode = "auto",
    ) -> tuple[np.ndarray, np.ndarray]:
        """In-scan filtered Dense Top-K (never post-filters Top-K; 0 leaked disallowed IDs)."""
        cone_mode = validate_query_cone_proj(query_cone_proj)
        q_n = int(q2.shape[0])
        n_vecs = self.num_vectors
        n_allowed = int(allowed_ids.size)
        out_idx = np.full((q_n, k), -1, dtype=np.int32)
        out_sc = np.full((q_n, k), -1e30, dtype=np.float32)
        if q_n == 0 or n_allowed == 0:
            return out_idx, out_sc

        eff_k = min(int(k), n_allowed)
        eff_r = min(max(eff_k, int(rerank_top_r)), n_allowed)

        # Direct exact FP16 fast path when allowed set fits within rerank budget
        if rr_store is not None and eff_r >= n_allowed and n_allowed <= 4096:
            sub_rr = rr_store[allowed_ids].astype(np.float32)
            q_f16 = q2.astype(np.float16).astype(np.float32)
            exact_sc = (q_f16 @ sub_rr.T).astype(np.float32)
            for qi in range(q_n):
                row = exact_sc[qi]
                part = (
                    np.argpartition(-row, eff_k - 1)[:eff_k]
                    if eff_k < n_allowed
                    else np.arange(n_allowed)
                )
                sub_ids = allowed_ids[part]
                sub_vals = row[part]
                order = np.lexsort((sub_ids, -sub_vals))
                out_idx[qi, :eff_k] = sub_ids[order]
                out_sc[qi, :eff_k] = sub_vals[order]
            return out_idx, out_sc

        mx = _resolve_use_metal(use_metal)

        # The masked scanner has a different tie order at the shortlist boundary.
        # Use it for sparse grouped9 only when the caller explicitly requests it.
        sparse = mx is None and (n_allowed * 4 <= n_vecs or n_allowed <= 2048)
        masked = (
            sparse and prefer_masked_scan and self.codec == "pq4d_c16"
            and self.rerank_grouped9 is not None and n_allowed > 128
            and cpu_backend != "numpy"
            and _cpu_kernels.get_cpu_retrieval_lib(cpu_backend=cpu_backend)[1] is not None
        )
        if sparse and not masked:
            q_rot, q_sq, q_const, a_safe, any_active = _rotate_query_cone_cpu(
                q2,
                self.mu_f32,
                self._r1_f32,
                self._r2_f32,
                query_cone_proj=cone_mode,
                mu_n2=self._mu_n2(),
                need_q_sq=(self.codec == "gw1b_fwht" and query_bits == 1),
            )
            sub_stage1 = self._score_dense_subset_cpu(
                q_rot, q_sq, q_const, allowed_ids, query_bits=query_bits,
                cpu_backend=cpu_backend, max_threads=max_threads,
                cone_scale=a_safe if rr_store is None else None,
                cone_any_active=any_active and rr_store is None,
            )
            for qi in range(q_n):
                row = sub_stage1[qi]
                if rr_store is not None:
                    loc_c = (
                        np.argpartition(-row, eff_r - 1)[:eff_r]
                        if eff_r < n_allowed
                        else np.arange(n_allowed)
                    )
                    cids = allowed_ids[loc_c]
                    q_f16 = q2[qi].astype(np.float16).astype(np.float32)
                    cand_sc = (rr_store[cids].astype(np.float32) @ q_f16).astype(np.float32)
                    order = np.lexsort((cids, -cand_sc))[:eff_k]
                    out_idx[qi, :eff_k] = cids[order]
                    out_sc[qi, :eff_k] = cand_sc[order]
                else:
                    loc_c = (
                        np.argpartition(-row, eff_k - 1)[:eff_k]
                        if eff_k < n_allowed
                        else np.arange(n_allowed)
                    )
                    cids = allowed_ids[loc_c]
                    sub_vals = row[loc_c]
                    order = np.lexsort((cids, -sub_vals))
                    out_idx[qi, :eff_k] = cids[order]
                    out_sc[qi, :eff_k] = sub_vals[order]
            return out_idx, out_sc

        # Dense CPU filter: take Wave 1 C++ in-scan allow_bitset fast-path when available
        stage1_k = eff_r if rr_store is not None else eff_k
        if mx is None and self.codec == "pq4d_c16":
            pq_fn = getattr(_cpu_kernels, "pq4d_c16_search_topk_fastscan", None)
            if not _fn_accepts_kwarg(pq_fn, "allow_bitset"):
                pq_fn = pq4d_c16_topk_dense_fastscan
            if _fn_accepts_kwarg(pq_fn, "allow_bitset"):
                assert self.codebook_f32 is not None
                q_rot, _, q_const, a_safe, any_active = _rotate_query_cone_cpu(
                    q2,
                    self.mu_f32,
                    self._r1_f32,
                    self._r2_f32,
                    query_cone_proj=cone_mode,
                    mu_n2=self._mu_n2(),
                    need_q_sq=False,
                )
                cand_ids_all, cand_sc_all = pq_fn(
                    q_rot,
                    q_const,
                    self.codebook_f32,
                    self._get_pq4d_fastscan_blocks(),
                    self.scale_bias_f16,
                    num_vectors=n_vecs,
                    k=stage1_k,
                    cpu_backend=cpu_backend,
                    max_threads=max_threads,
                    raw_codes=self.codes_u32,
                    allow_bitset=allow_bitset,
                )
                if rr_store is None:
                    cand_sc_all = apply_query_cone_scale_cpu(cand_sc_all, a_safe, any_active)
                    out_idx[:, :eff_k] = cand_ids_all[:, :eff_k]
                    out_sc[:, :eff_k] = cand_sc_all[:, :eff_k]
                    return out_idx, out_sc
                for qi in range(q_n):
                    cids = cand_ids_all[qi, :eff_r]
                    cids = cids[cids >= 0]
                    if cids.size == 0:
                        continue
                    q_f16 = q2[qi].astype(np.float16).astype(np.float32)
                    cand_sc = (rr_store[cids].astype(np.float32) @ q_f16).astype(np.float32)
                    take = min(eff_k, int(cids.size))
                    order = np.lexsort((cids, -cand_sc))[:take]
                    out_idx[qi, :take] = cids[order]
                    out_sc[qi, :take] = cand_sc[order]
                return out_idx, out_sc

        if mx is None and self.codec == "gw1b_fwht" and query_bits == 4 and _fn_accepts_kwarg(
            gw1b_4bq_topk_dense_fast, "allow_bitset"
        ):
            assert self.norms_f16 is not None
            q_rot, _, q_const, a_safe, any_active = _rotate_query_cone_cpu(
                q2,
                self.mu_f32,
                self._r1_f32,
                self._r2_f32,
                query_cone_proj=cone_mode,
                mu_n2=self._mu_n2(),
                need_q_sq=False,
            )
            q_planes, q_delta = quantize_query_4bit_planes_cpu(q_rot)
            cand_ids_all, cand_sc_all = gw1b_4bq_topk_dense_fast(
                q_planes,
                q_delta,
                q_const,
                self.codes_u32,
                self.norms_f16,
                self.dim,
                k=stage1_k,
                cpu_backend=cpu_backend,
                max_threads=max_threads,
                allow_bitset=allow_bitset,
            )
            if rr_store is None:
                cand_sc_all = apply_query_cone_scale_cpu(cand_sc_all, a_safe, any_active)
                out_idx[:, :eff_k] = cand_ids_all[:, :eff_k]
                out_sc[:, :eff_k] = cand_sc_all[:, :eff_k]
                return out_idx, out_sc
            for qi in range(q_n):
                cids = cand_ids_all[qi, :eff_r]
                cids = cids[cids >= 0]
                if cids.size == 0:
                    continue
                q_f16 = q2[qi].astype(np.float16).astype(np.float32)
                cand_sc = (rr_store[cids].astype(np.float32) @ q_f16).astype(np.float32)
                take = min(eff_k, int(cids.size))
                order = np.lexsort((cids, -cand_sc))[:take]
                out_idx[qi, :take] = cids[order]
                out_sc[qi, :take] = cand_sc[order]
            return out_idx, out_sc

        if mx is None and self.codec == "gw1b_fwht" and query_bits == 1:
            assert self.norms_f16 is not None
            q_rot, q_sq, q_const, a_safe, any_active = _rotate_query_cone_cpu(
                q2,
                self.mu_f32,
                self._r1_f32,
                self._r2_f32,
                query_cone_proj=cone_mode,
                mu_n2=self._mu_n2(),
                need_q_sq=True,
            )
            q_bits = pack_sign_bits_u32(q_rot)
            q_norm = np.sqrt(q_sq)
            cand_ids_all, cand_sc_all = gw1b_1bq_topk_dense(
                q_bits,
                q_norm,
                q_const,
                self.codes_u32,
                self.norms_f16,
                self.dim,
                k=stage1_k,
                cpu_backend=cpu_backend,
                max_threads=max_threads,
                allow_bitset=allow_bitset,
            )
            if rr_store is None:
                cand_sc_all = apply_query_cone_scale_cpu(cand_sc_all, a_safe, any_active)
                out_idx[:, :eff_k] = cand_ids_all[:, :eff_k]
                out_sc[:, :eff_k] = cand_sc_all[:, :eff_k]
                return out_idx, out_sc
            for qi in range(q_n):
                cids = cand_ids_all[qi, :eff_r]
                cids = cids[cids >= 0]
                if cids.size == 0:
                    continue
                q_f16 = q2[qi].astype(np.float16).astype(np.float32)
                cand_sc = (rr_store[cids].astype(np.float32) @ q_f16).astype(np.float32)
                take = min(eff_k, int(cids.size))
                order = np.lexsort((cids, -cand_sc))[:take]
                out_idx[qi, :take] = cids[order]
                out_sc[qi, :take] = cand_sc[order]
            return out_idx, out_sc

        if mx is None and self.codec in ("l5_r4", "e8_2b"):
            assert self.scale_bias_f16 is not None
            q_rot, _, q_const, a_safe, any_active = _rotate_query_cone_cpu(
                q2,
                self.mu_f32,
                self._r1_f32,
                self._r2_f32,
                query_cone_proj=cone_mode,
                mu_n2=self._mu_n2(),
                need_q_sq=False,
            )
            if self.codec == "l5_r4":
                cand_ids_all, cand_sc_all = l5_r4_topk_dense_fastscan(
                    q_rot,
                    q_const,
                    self.codes_u32,
                    self.scale_bias_f16,
                    k=stage1_k,
                    cpu_backend=cpu_backend,
                    max_threads=max_threads,
                    compand_mode=self.l5_compand_mode,
                    allow_bitset=allow_bitset,
                )
            else:
                cand_ids_all, cand_sc_all = e8_2b_topk_dense_fastscan(
                    q_rot,
                    q_const,
                    self.codes_u32,
                    self.scale_bias_f16,
                    k=stage1_k,
                    cpu_backend=cpu_backend,
                    max_threads=max_threads,
                    allow_bitset=allow_bitset,
                )
            if rr_store is None:
                cand_sc_all = apply_query_cone_scale_cpu(cand_sc_all, a_safe, any_active)
                out_idx[:, :eff_k] = cand_ids_all[:, :eff_k]
                out_sc[:, :eff_k] = cand_sc_all[:, :eff_k]
                return out_idx, out_sc
            for qi in range(q_n):
                cids = cand_ids_all[qi, :eff_r]
                cids = cids[cids >= 0]
                if cids.size == 0:
                    continue
                q_f16 = q2[qi].astype(np.float16).astype(np.float32)
                cand_sc = (rr_store[cids].astype(np.float32) @ q_f16).astype(np.float32)
                take = min(eff_k, int(cids.size))
                order = np.lexsort((cids, -cand_sc))[:take]
                out_idx[qi, :take] = cids[order]
                out_sc[qi, :take] = cand_sc[order]
            return out_idx, out_sc

        # General in-scan mask before top-R/top-K (strictly indexes allowed_ids so 0 disallowed IDs can leak)
        stage1 = self.score_dense(
            q2,
            use_metal=use_metal,
            query_bits=query_bits,
            query_vector_space=query_vector_space,
            fastscan=True,
            query_cone_proj=cone_mode,
        )
        for qi in range(q_n):
            row_allowed = stage1[qi, allowed_ids]
            if rr_store is not None:
                loc_c = (
                    np.argpartition(-row_allowed, eff_r - 1)[:eff_r]
                    if eff_r < n_allowed
                    else np.arange(n_allowed)
                )
                cids = allowed_ids[loc_c]
                q_f16 = q2[qi].astype(np.float16).astype(np.float32)
                cand_sc = (rr_store[cids].astype(np.float32) @ q_f16).astype(np.float32)
                order = np.lexsort((cids, -cand_sc))[:eff_k]
                out_idx[qi, :eff_k] = cids[order]
                out_sc[qi, :eff_k] = cand_sc[order]
            else:
                loc_c = (
                    np.argpartition(-row_allowed, eff_k - 1)[:eff_k]
                    if eff_k < n_allowed
                    else np.arange(n_allowed)
                )
                cids = allowed_ids[loc_c]
                sub_vals = row_allowed[loc_c]
                order = np.lexsort((cids, -sub_vals))
                out_idx[qi, :eff_k] = cids[order]
                out_sc[qi, :eff_k] = sub_vals[order]
        return out_idx, out_sc

    def search_dense(
        self,
        query_vecs: np.ndarray,
        k: int = 10,
        *,
        rerank_top_r: int | None = None,
        rerank_fp16: np.ndarray | None = None,
        use_rerank: bool = True,
        use_metal: bool | Literal["auto"] | None = "auto",
        query_bits: int = 4,
        l5_split_r512: bool = False,
        prefer_masked_scan: bool = False,
        rerank_on_cpu: bool | Literal["auto"] = "auto",
        mma_escape: bool | Literal["auto"] = "auto",
        cpu_backend: CpuBackendMode = "auto",
        max_threads: int = 0,
        query_vector_space: str | None = None,
        allow_ids: Sequence[int] | set[int] | frozenset[int] | np.ndarray | None = None,
        allow_mask: np.ndarray | None = None,
        rescore_width_z: float | None = None,
        query_cone_proj: QueryConeProjMode = "auto",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return top-k row indices and scores.

        CPU kernels use `cpu_backend` and at most `max_threads` worker threads
        (zero selects the kernel default). NumPy and BLAS manage their own threads.
        Set `use_rerank=False` to return compressed scores even with an FP16 store.

        With `prefer_masked_scan=True`, filtered PQ4D grouped9 requests prefer native
        CPU bitset scoring over subset scoring. The shortlist can change, including
        at score ties. The same eligibility mask applies in both paths.

        With `l5_split_r512=True`, a single unfiltered Metal query on a uniform L5
        index scans its sign bits, then scores 512 candidates with full L5. This
        approximate shortlist can change recall. Other shapes, codecs, filters,
        CPU searches and requests needing over 512 candidates use the regular path.
        The first eligible call caches a sign mirror and FP16 norms on the GPU.

        With opt-in `rescore_width_z` (e.g. `3.25`), eligible CPU `pq4d_c16`
        `Packed10` (`B >= 2`, `64 < R <= 384`) and `Grouped9` (`B >= 8`,
        `64 < R <= 256`) queries use calibrated probabilistic `z * sigma`
        early-exit rescoring (NOT a deterministic worst-case exactness guarantee).
        When `rescore_width_z is None` (default) or outside the promoted scope,
        exact deterministic fixed-`R` reranking runs unchanged.

        With `query_cone_proj="auto"` (default, `fs-1e93`), applies zero-byte
        query-time orthogonal cone projection `alpha*(q)` on non-zero-mean corpora.
        """
        cone_mode = validate_query_cone_proj(query_cone_proj)
        if mma_escape not in (True, False, "auto"):
            raise ValueError(f"mma_escape must be True, False, or 'auto', got {mma_escape!r}")
        z_opt = validate_rescore_width_z(rescore_width_z)
        validate_vector_space_match(
            self.vector_space,
            query_vector_space,
            context="CompressedVPackIndex.search_dense",
        )
        k = _validate_positive_int(k, name="k")
        if rerank_top_r is None:
            rerank_top_r = self._default_depth(maxsim=False)
        rerank_top_r = _validate_non_negative_int(rerank_top_r, name="rerank_top_r")
        max_threads = _validate_non_negative_int(max_threads, name="max_threads")
        query_bits = _validate_query_bits(query_bits)
        q2, was_1d = self._normalize_queries(query_vecs)
        q_n = int(q2.shape[0])
        n_vecs = self.num_vectors
        allow_bitset, allowed_ids = _resolve_allow_filter(allow_ids, allow_mask, n_vecs)
        packed = self.packed_refinement if use_rerank else None
        if packed is not None and rerank_fp16 is not None:
            raise ValueError(f"Cannot combine {packed.precision} refinement with a rerank_fp16 override")
        if q_n == 0 or n_vecs == 0:
            ei = np.full((q_n, k), -1, dtype=np.int32)
            es = np.full((q_n, k), -1e30, dtype=np.float32)
            return (ei[0], es[0]) if was_1d else (ei, es)

        rr_store = rerank_fp16 if rerank_fp16 is not None else self.rerank_fp16
        if not use_rerank:
            rr_store = None
        if allow_bitset is not None:
            assert allowed_ids is not None
            if packed is not None:
                depth = min(max(k, rerank_top_r), allowed_ids.size)
                if depth == allowed_ids.size:
                    ids = np.broadcast_to(allowed_ids, (q_n, depth))
                    est = None
                else:
                    ids, est = self._search_dense_filtered(
                        q2, depth, rerank_top_r=0, rr_store=None, use_metal=use_metal,
                        query_bits=query_bits, query_vector_space=query_vector_space,
                        allow_bitset=allow_bitset, allowed_ids=allowed_ids,
                        prefer_masked_scan=prefer_masked_scan,
                        cpu_backend=cpu_backend, max_threads=max_threads,
                        query_cone_proj=cone_mode,
                    )
                mx_filt = _resolve_use_metal(use_metal)
                if (
                    z_opt is not None
                    and est is not None
                    and mx_filt is None
                    and is_adaptive_rescore_eligible(
                        regime="grouped9" if isinstance(packed, Grouped9) else "packed10",
                        codec=self.codec,
                        batch_size=q_n,
                        r_max=depth,
                        k=k,
                        dim=self.dim,
                    )
                ):
                    sig_u8, sig_scale = self.ensure_sigma_u8()
                    _, _, a_safe_f, _, any_active_f = compute_query_cone_proj_cpu(
                        q2, self.mu_f32, query_cone_proj=cone_mode, mu_n2=self._mu_n2()
                    )
                    if any_active_f:
                        q_c_proj = q2 - a_safe_f[:, None] * self.mu_f32[None, :]
                        q_norm_f = np.sqrt((q_c_proj * q_c_proj).sum(axis=-1, dtype=np.float32)).astype(np.float32)
                        q_const_f = None
                        use_q_perp_f = False
                    else:
                        q_c = q2 - self.mu_f32[None, :]
                        q_sq_f = (q_c * q_c).sum(axis=-1, dtype=np.float32)
                        q_raw_sq_f = (q2 * q2).sum(axis=-1, dtype=np.float32)
                        offset_f = np.where(q_raw_sq_f < np.float32(1e-12), np.float32(0.5), np.float32(1.0))
                        q_const_f = (offset_f - np.float32(0.5) * q_sq_f).astype(np.float32)
                        q_norm_f = np.sqrt(q_sq_f).astype(np.float32)
                        use_q_perp_f = True
                    if isinstance(packed, Grouped9):
                        f_idx, f_sc = adaptive_grouped9_rerank_fast(
                            q2, ids, est, packed, sig_u8, sig_scale,
                            q_norm=q_norm_f, q_const=q_const_f, scale_bias_f16=self.scale_bias_f16,
                            k=k, z=z_opt, use_q_perp=use_q_perp_f, codec=self.codec,
                            cpu_backend=cpu_backend, max_threads=max_threads,
                        )
                    else:
                        f_idx, f_sc = adaptive_packed10_rerank_fast(
                            q2, ids, est, packed, sig_u8, sig_scale,
                            q_norm=q_norm_f, q_const=q_const_f, scale_bias_f16=self.scale_bias_f16,
                            k=k, z=z_opt, use_q_perp=use_q_perp_f, codec=self.codec,
                            cpu_backend=cpu_backend, max_threads=max_threads,
                        )
                    return (f_idx[0], f_sc[0]) if was_1d else (f_idx, f_sc)
                f_idx, f_sc = packed.topk(
                    q2, ids, k, mx=mx_filt, backend=cpu_backend, max_threads=max_threads
                )
                return (f_idx[0], f_sc[0]) if was_1d else (f_idx, f_sc)
            f_idx, f_sc = self._search_dense_filtered(
                q2,
                int(k),
                rerank_top_r=rerank_top_r,
                rr_store=rr_store,
                use_metal=use_metal,
                query_bits=query_bits,
                query_vector_space=query_vector_space,
                allow_bitset=allow_bitset,
                allowed_ids=allowed_ids,
                cpu_backend=cpu_backend,
                max_threads=max_threads,
                query_cone_proj=cone_mode,
            )
            return (f_idx[0], f_sc[0]) if was_1d else (f_idx, f_sc)

        eff_k = min(int(k), n_vecs)
        eff_r = min(max(eff_k, int(rerank_top_r)), n_vecs)

        mx = _resolve_use_metal(use_metal)
        if mx is not None and self.dim <= 2048:
            use_cpu_rerank = (packed is None) and _resolve_rerank_on_cpu(rerank_on_cpu, rr_store)
            bufs = self._get_mlx_buffers(
                mx,
                need_rerank=(rerank_fp16 is None and rr_store is not None and not use_cpu_rerank),
                rerank_on_cpu=use_cpu_rerank,
            )
            rr_mx = None
            if rr_store is not None and not use_cpu_rerank:
                rr_mx = mx.array(rr_store, dtype=mx.float16) if rerank_fp16 is not None else bufs.get("rerank_fp16")

            # TileMaxSim MMA Escape Part 1 (fs-v1z4): when rerank_fp16 is GPU-resident and B >= 64
            # (N <= 250K), bypass pq4d Stage-1 LUT scan directly with exact FP16 mx.matmul.
            use_fp16_mma_bypass = (
                self.codec == "pq4d_c16"
                and rr_mx is not None
                and packed is None
                and (
                    mma_escape is True
                    or (
                        mma_escape == "auto"
                        and q_n >= _PQ4D_MMA_FP16_BYPASS_MIN_B
                        and _PQ4D_MMA_FP16_BYPASS_MIN_N <= n_vecs <= _PQ4D_MMA_FP16_BYPASS_MAX_N
                    )
                )
            )
            if use_fp16_mma_bypass:
                assert rr_mx is not None
                out_idx = np.full((q_n, k), -1, dtype=np.int32)
                out_sc = np.full((q_n, k), -1e30, dtype=np.float32)
                b_chunk = max(1, min(q_n, (64 << 20) // max(n_vecs * 4, 1)))
                polish_r = min(n_vecs, max(eff_k * 2, min(eff_r, 32))) if eff_k < n_vecs else n_vecs
                rr_t = rr_mx.T
                for q0 in range(0, q_n, b_chunk):
                    q1 = min(q0 + b_chunk, q_n)
                    cb = q1 - q0
                    q_f16_sub = mx.array(q2[q0:q1].astype(np.float16, copy=False), dtype=mx.float16)
                    dots_f32 = mx.matmul(q_f16_sub, rr_t).astype(mx.float32)  # guard: allow-fp32
                    if polish_r < n_vecs:
                        top_ids_mx = _select_topk_indices_2d_metal(
                            mx, dots_f32, polish_r, out_dtype=mx.uint32
                        )
                    else:
                        top_ids_mx = mx.broadcast_to(mx.arange(n_vecs, dtype=mx.uint32)[None, :], (cb, n_vecs))
                    rr_sc_mx = rerank_dense_fp16_batch_metal(q_f16_sub, rr_mx, top_ids_mx, self.dim)
                    dev_ids = top_ids_mx if polish_r < n_vecs else None
                    if _final_topk_into(mx, rr_sc_mx, dev_ids, eff_k, out_idx, out_sc, slice(q0, q1)):
                        continue
                    mx.eval(top_ids_mx, rr_sc_mx)  # guard: allow-eval
                    cid_np = np.array(top_ids_mx, dtype=np.int32)
                    rsc_np = np.array(rr_sc_mx, dtype=np.float32)
                    out_idx[q0:q1, :eff_k], out_sc[q0:q1, :eff_k] = exact_topk_rows(rsc_np, cid_np, eff_k)
                return (out_idx[0], out_sc[0]) if was_1d else (out_idx, out_sc)

            def _run_stage1_topk_metal(
                q_sub_mx: Any,
                depth_req: int,
                *,
                q_const_override: Any | None = None,
                cone_active_mx: Any | None = None,
            ) -> tuple[Any, Any | None]:
                cb = int(q_sub_mx.shape[0])
                # fs-v1z4 Part A: single-pass fused per-subwarp register-TopK on 1M B=1 gw1b 4bQ
                if (
                    self.codec == "gw1b_fwht"
                    and query_bits == 4
                    and cb == 1
                    and n_vecs >= _GW1B_FUSED_TOPK_MIN_N
                    and depth_req <= 128
                    and depth_req < n_vecs
                ):
                    qp, qd, qc = _q_center_fwht_4bq_metal(q_sub_mx, bufs["mu"], bufs["r1"], bufs["r2"])
                    qc = _override_q_const_metal(mx, qc, q_const_override, cone_active_mx)
                    c_ids_mx, c_sc_mx = gw1b_4bq_dense_fused_topk_metal(
                        qp, qd, qc, bufs["codes"], bufs["norms"], self.dim, k=depth_req
                    )
                    return c_ids_mx, c_sc_mx
                # fs-v1z4 Part B2: TileMaxSim chunked 16K pq4d->fp16 dequant + MMA escape
                deq_min_b = (
                    _PQ4D_MMA_DEQUANT_MIN_B_APPLE10
                    if _is_apple10_gpu(mx)
                    else _PQ4D_MMA_DEQUANT_MIN_B_APPLE9
                )
                if (
                    self.codec == "pq4d_c16"
                    and rr_mx is None
                    and bufs.get("scale_bias") is not None
                    and depth_req < n_vecs
                    and (
                        mma_escape is True
                        or (
                            mma_escape == "auto"
                            and n_vecs >= _PQ4D_MMA_DEQUANT_MIN_N
                            and cb >= deq_min_b
                        )
                    )
                ):
                    q_rot_sub, q_const_sub = _q_center_fwht_rotate_metal(
                        q_sub_mx, bufs["mu"], bufs["r1"], bufs["r2"]
                    )
                    q_const_sub = _override_q_const_metal(mx, q_const_sub, q_const_override, cone_active_mx)
                    c_ids_mx, c_sc_mx = pq4d_c16_dense_mma_topk_metal(
                        q_rot_sub,
                        q_const_sub,
                        bufs["codebook"],
                        bufs["codes"],
                        bufs["scale_bias"],
                        k=depth_req,
                    )
                    return c_ids_mx, c_sc_mx
                shortlist = None
                if (
                    l5_split_r512
                    and self.codec == "l5_r4"
                    and self.l5_compand_mode == "none"
                    and cb == 1
                    and depth_req <= 512 < n_vecs
                ):
                    shortlist, s1_mx = self._score_l5_split_r512_metal(
                        mx,
                        bufs,
                        q_sub_mx,
                        q_const_override=q_const_override,
                        cone_active_mx=cone_active_mx,
                    )
                else:
                    s1_mx = self._score_dense_stage1_metal(
                        mx,
                        bufs,
                        q_sub_mx,
                        query_bits=query_bits,
                        q_const_override=q_const_override,
                        cone_active_mx=cone_active_mx,
                    )
                loc_ids = _select_topk_indices_2d_metal(
                    mx,
                    s1_mx,
                    depth_req,
                    out_dtype=mx.uint32,
                    grouped9_pq4d_1024=(
                        self.codec == "pq4d_c16" and self.dim == 1024 and isinstance(packed, Grouped9)
                    ),
                )
                c_ids_mx = loc_ids if shortlist is None else mx.take_along_axis(shortlist, loc_ids, axis=-1)
                if depth_req == n_vecs and shortlist is None:
                    return c_ids_mx, s1_mx
                return c_ids_mx, mx.take_along_axis(s1_mx, loc_ids, axis=-1)

            # Chimera-UMA Zero-Copy CPU NEON Rerank (fs-4uyb Part A): keep rerank_fp16 off MLX GPU!
            if use_cpu_rerank and rr_store is not None and packed is None:
                q_f16_all = np.ascontiguousarray(q2.astype(np.float16).astype(np.float32), dtype=np.float32)
                if eff_r >= n_vecs:
                    all_cids = np.broadcast_to(np.arange(n_vecs, dtype=np.int32)[None, :], (q_n, n_vecs))
                    rr_i, rr_s = rerank_dense_fp16_candidates_fast(
                        q_f16_all,
                        rr_store,
                        all_cids,
                        k=int(k),
                        cpu_backend=cpu_backend,
                        max_threads=max_threads,
                    )
                    return (rr_i[0], rr_s[0]) if was_1d else (rr_i, rr_s)
                pipe_min_b = (
                    256
                    if (self.codec == "pq4d_c16" and mma_escape == "auto" and not _is_apple10_gpu(mx))
                    else 128
                )
                if q_n >= pipe_min_b:
                    mid = q_n // 2
                    q0_in_mx, qc0_ovr_mx, act0_mx, _, _ = self._prepare_dense_cone_metal(
                        mx, q2[:mid], query_cone_proj=cone_mode
                    )
                    c0_mx, _ = _run_stage1_topk_metal(
                        q0_in_mx, eff_r, q_const_override=qc0_ovr_mx, cone_active_mx=act0_mx
                    )
                    mx.eval(c0_mx)  # guard: allow-eval
                    c0_np = np.array(c0_mx, dtype=np.int32)
                    fut0 = _get_chimera_rerank_pool().submit(
                        rerank_dense_fp16_candidates_fast,
                        q_f16_all[:mid],
                        rr_store,
                        c0_np,
                        k=int(k),
                        cpu_backend=cpu_backend,
                        max_threads=max_threads,
                    )
                    q1_in_mx, qc1_ovr_mx, act1_mx, _, _ = self._prepare_dense_cone_metal(
                        mx, q2[mid:], query_cone_proj=cone_mode
                    )
                    c1_mx, _ = _run_stage1_topk_metal(
                        q1_in_mx, eff_r, q_const_override=qc1_ovr_mx, cone_active_mx=act1_mx
                    )
                    mx.eval(c1_mx)  # guard: allow-eval
                    c1_np = np.array(c1_mx, dtype=np.int32)
                    r0_i, r0_s = fut0.result()
                    r1_i, r1_s = rerank_dense_fp16_candidates_fast(
                        q_f16_all[mid:],
                        rr_store,
                        c1_np,
                        k=int(k),
                        cpu_backend=cpu_backend,
                        max_threads=max_threads,
                    )
                    rr_i = np.concatenate([r0_i, r1_i], axis=0)
                    rr_s = np.concatenate([r0_s, r1_s], axis=0)
                    return (rr_i[0], rr_s[0]) if was_1d else (rr_i, rr_s)
                q_in_mx, qc_ovr_mx, act_mx, _, _ = self._prepare_dense_cone_metal(
                    mx, q2, query_cone_proj=cone_mode
                )
                cand_mx, _ = _run_stage1_topk_metal(
                    q_in_mx, eff_r, q_const_override=qc_ovr_mx, cone_active_mx=act_mx
                )
                mx.eval(cand_mx)  # guard: allow-eval
                cand_ids = np.array(cand_mx, dtype=np.int32)
                rr_i, rr_s = rerank_dense_fp16_candidates_fast(
                    q_f16_all,
                    rr_store,
                    cand_ids,
                    k=int(k),
                    cpu_backend=cpu_backend,
                    max_threads=max_threads,
                )
                return (rr_i[0], rr_s[0]) if was_1d else (rr_i, rr_s)

            need_orig_q_mx = rr_mx is not None or packed is not None
            q_mx = mx.array(q2, dtype=mx.float32) if need_orig_q_mx else None  # guard: allow-fp32
            a_safe_metal: np.ndarray | None = None
            any_active_metal = False
            if need_orig_q_mx and eff_r >= n_vecs:
                assert q_mx is not None
                all_ids_mx = mx.broadcast_to(mx.arange(n_vecs, dtype=mx.uint32)[None, :], (q_n, n_vecs))
                all_sc = (packed.metal_scores(mx, q_mx, all_ids_mx) if packed is not None else
                          rerank_dense_fp16_batch_metal(q_mx.astype(mx.float16), rr_mx, all_ids_mx, self.dim))
                if eff_k < n_vecs and packed is None:
                    cand_mx = _select_topk_indices_2d_metal(mx, all_sc, eff_k, out_dtype=mx.int32)
                    cand_sc_mx = mx.take_along_axis(all_sc, cand_mx, axis=-1)
                else:
                    cand_mx = all_ids_mx.astype(mx.int32)
                    cand_sc_mx = all_sc
            else:
                depth = eff_r if need_orig_q_mx else eff_k
                q_in_mx, qc_ovr_mx, act_mx, a_safe_metal, any_active_metal = self._prepare_dense_cone_metal(
                    mx, q2, query_cone_proj=cone_mode, q_orig_mx=q_mx
                )
                cand_mx, s1_cand_sc_mx = _run_stage1_topk_metal(
                    q_in_mx, depth, q_const_override=qc_ovr_mx, cone_active_mx=act_mx
                )
                if packed is not None:
                    assert q_mx is not None
                    cand_sc_mx = packed.metal_scores(mx, q_mx, cand_mx)
                elif rr_mx is not None:
                    assert q_mx is not None
                    cand_sc_mx = rerank_dense_fp16_batch_metal(q_mx.astype(mx.float16), rr_mx, cand_mx, self.dim)
                else:
                    assert s1_cand_sc_mx is not None
                    cand_sc_mx = s1_cand_sc_mx
            host_cone = not need_orig_q_mx and any_active_metal and a_safe_metal is not None
            if packed is None and not host_cone:
                out_idx = np.full((q_n, k), -1, dtype=np.int32)
                out_sc = np.full((q_n, k), -1e30, dtype=np.float32)
                if _final_topk_into(mx, cand_sc_mx, cand_mx, eff_k, out_idx, out_sc, slice(None)):
                    return (out_idx[0], out_sc[0]) if was_1d else (out_idx, out_sc)
            mx.eval(cand_mx, cand_sc_mx)  # guard: allow-eval
            cand_ids = np.array(cand_mx, dtype=np.int32)
            cand_sc = np.array(cand_sc_mx, dtype=np.float32)
            if not need_orig_q_mx and any_active_metal and a_safe_metal is not None:
                cand_sc = apply_query_cone_scale_cpu(cand_sc, a_safe_metal, True)
            if packed is not None:
                out_idx, out_sc = _vpack_packed10.sorted_topk(cand_ids, cand_sc, k, n_vecs)
                return (out_idx[0], out_sc[0]) if was_1d else (out_idx, out_sc)
            out_idx = np.full((q_n, k), -1, dtype=np.int32)
            out_sc = np.full((q_n, k), -1e30, dtype=np.float32)
            out_idx[:, :eff_k], out_sc[:, :eff_k] = exact_topk_rows(cand_sc, cand_ids, eff_k)
            return (out_idx[0], out_sc[0]) if was_1d else (out_idx, out_sc)

        need_q_sq_s = (self.codec == "gw1b_fwht" and query_bits == 1) or (z_opt is not None)
        q_rot, q_sq, q_const, a_safe, any_active = _rotate_query_cone_cpu(
            q2,
            self.mu_f32,
            self._r1_f32,
            self._r2_f32,
            query_cone_proj=cone_mode,
            mu_n2=self._mu_n2(),
            need_q_sq=need_q_sq_s,
        )
        stage1_k = eff_r if rr_store is not None or packed is not None else eff_k
        if self.codec == "pq4d_c16":
            assert self.codebook_f32 is not None
            cand_ids_all, cand_sc_all = pq4d_c16_topk_dense_fastscan(
                q_rot,
                q_const,
                self.codebook_f32,
                self._get_pq4d_fastscan_blocks(),
                self.scale_bias_f16,
                num_vectors=n_vecs,
                k=stage1_k,
                cpu_backend=cpu_backend,
                max_threads=max_threads,
                raw_codes=self.codes_u32,
            )
        elif self.codec == "l5_r4":
            assert self.scale_bias_f16 is not None
            cand_ids_all, cand_sc_all = l5_r4_topk_dense_fastscan(
                q_rot,
                q_const,
                self.codes_u32,
                self.scale_bias_f16,
                k=stage1_k,
                cpu_backend=cpu_backend,
                max_threads=max_threads,
                compand_mode=self.l5_compand_mode,
            )
        elif self.codec == "e8_2b":
            assert self.scale_bias_f16 is not None
            cand_ids_all, cand_sc_all = e8_2b_topk_dense_fastscan(
                q_rot,
                q_const,
                self.codes_u32,
                self.scale_bias_f16,
                k=stage1_k,
                cpu_backend=cpu_backend,
                max_threads=max_threads,
            )
        elif self.codec == "e8q_c4":
            assert self.scale_bias_f16 is not None
            stage1 = e8q_c4_score_cpu(q_rot, q_const, self.codes_u32, self.scale_bias_f16)
            cand_ids_all, cand_sc_all = _cpu_kernels._numpy_exact_topk_from_scores(
                stage1, np.arange(n_vecs, dtype=np.int32), stage1_k
            )
        elif query_bits == 4:
            assert self.norms_f16 is not None
            q_planes, q_delta = quantize_query_4bit_planes_cpu(q_rot)
            cand_ids_all, cand_sc_all = gw1b_4bq_topk_dense_fast(
                q_planes, q_delta, q_const, self.codes_u32, self.norms_f16, self.dim,
                k=stage1_k, cpu_backend=cpu_backend, max_threads=max_threads,
            )
        else:
            assert self.norms_f16 is not None
            cand_ids_all, cand_sc_all = gw1b_1bq_topk_dense(
                pack_sign_bits_u32(q_rot), np.sqrt(q_sq), q_const, self.codes_u32, self.norms_f16, self.dim,
                k=stage1_k, cpu_backend=cpu_backend, max_threads=max_threads,
            )
        cand_sc_all = apply_query_cone_scale_cpu(cand_sc_all, a_safe, any_active)
        if packed is not None:
            if z_opt is not None and is_adaptive_rescore_eligible(
                regime="grouped9" if isinstance(packed, Grouped9) else "packed10",
                codec=self.codec,
                batch_size=q_n,
                r_max=int(cand_ids_all.shape[1]),
                k=k,
                dim=self.dim,
            ):
                sig_u8, sig_scale = self.ensure_sigma_u8()
                q_norm_f = np.ascontiguousarray(a_safe * np.sqrt(q_sq), dtype=np.float32)
                q_const_f = None if any_active else q_const
                use_q_perp_f = not any_active
                if isinstance(packed, Grouped9):
                    rr_i, rr_s = adaptive_grouped9_rerank_fast(
                        q2, cand_ids_all, cand_sc_all, packed, sig_u8, sig_scale,
                        q_norm=q_norm_f, q_const=q_const_f, scale_bias_f16=self.scale_bias_f16,
                        k=k, z=z_opt, use_q_perp=use_q_perp_f, codec=self.codec,
                        cpu_backend=cpu_backend, max_threads=max_threads,
                    )
                else:
                    rr_i, rr_s = adaptive_packed10_rerank_fast(
                        q2, cand_ids_all, cand_sc_all, packed, sig_u8, sig_scale,
                        q_norm=q_norm_f, q_const=q_const_f, scale_bias_f16=self.scale_bias_f16,
                        k=k, z=z_opt, use_q_perp=use_q_perp_f, codec=self.codec,
                        cpu_backend=cpu_backend, max_threads=max_threads,
                    )
                return (rr_i[0], rr_s[0]) if was_1d else (rr_i, rr_s)
            rr_i, rr_s = packed.topk(q2, cand_ids_all, k, mx=None, backend=cpu_backend, max_threads=max_threads)
            return (rr_i[0], rr_s[0]) if was_1d else (rr_i, rr_s)
        if rr_store is None:
            if eff_k == k:
                return (cand_ids_all[0], cand_sc_all[0]) if was_1d else (cand_ids_all, cand_sc_all)
            out_idx = np.full((q_n, k), -1, dtype=np.int32)
            out_sc = np.full((q_n, k), -1e30, dtype=np.float32)
            out_idx[:, :eff_k] = cand_ids_all[:, :eff_k]
            out_sc[:, :eff_k] = cand_sc_all[:, :eff_k]
            return (out_idx[0], out_sc[0]) if was_1d else (out_idx, out_sc)
        q_f16_all = np.ascontiguousarray(q2.astype(np.float16).astype(np.float32), dtype=np.float32)
        if (
            z_opt is not None
            and self.codec == "pq4d_c16"
            and rr_store is self.rerank_fp16
            and self.rerank_sidecar_name is not None
            and self.sigma_u8 is not None
            and is_adaptive_rescore_eligible(
                regime="disk_fp16",
                codec=self.codec,
                batch_size=q_n,
                r_max=eff_r,
                k=eff_k,
                dim=self.dim,
            )
        ):
            rr_i, rr_s = adaptive_dense_fp16_rerank_fast(
                q_f16_all,
                cand_ids_all[:, :eff_r],
                cand_sc_all[:, :eff_r],
                rr_store,
                self.sigma_u8,
                self.sigma_scale,
                q_norm=np.ascontiguousarray(a_safe * np.sqrt(q_sq), dtype=np.float32),
                q_const=None if any_active else q_const,
                scale_bias_f16=self.scale_bias_f16,
                k=int(k),
                z=z_opt,
                use_q_perp=not any_active,
                codec=self.codec,
                use_madvise=True,
                cpu_backend=cpu_backend,
                max_threads=max_threads,
            )
            return (rr_i[0], rr_s[0]) if was_1d else (rr_i, rr_s)
        rr_i, rr_s = rerank_dense_fp16_candidates_fast(
            q_f16_all,
            rr_store,
            cand_ids_all[:, :eff_r],
            k=int(k),
            cpu_backend=cpu_backend,
            max_threads=max_threads,
        )
        return (rr_i[0], rr_s[0]) if was_1d else (rr_i, rr_s)

    def _search_maxsim_filtered(
        self,
        q_normed: np.ndarray,
        offs: np.ndarray,
        k: int,
        *,
        rerank_top_r: int,
        rr_store: np.ndarray | Grouped9 | None,
        use_metal: bool | Literal["auto"] | None,
        query_vector_space: str | None,
        allow_bitset: np.ndarray | None,
        allowed_docs: np.ndarray,
        query_bits: int | None = None,
        rescore_width_z: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """In-scan filtered Multi-Vector MaxSim Top-K (0 leaked disallowed docs)."""
        n_q = int(q_normed.shape[0])
        n_docs = max(0, int(offs.size) - 1)
        n_allowed = int(allowed_docs.size)
        out_idx = np.full((n_q, k), -1, dtype=np.int32)
        out_sc = np.full((n_q, k), -1e30, dtype=np.float32)
        if n_q == 0 or n_allowed == 0:
            return out_idx, out_sc

        eff_qbits = int(query_bits) if query_bits is not None else (1 if self.codec == "gw1b_fwht" else 4)
        eff_k = min(int(k), n_allowed)
        eff_r = min(max(eff_k, int(rerank_top_r)), n_allowed)

        # Score eligible documents directly, using compact token spans when needed.
        if n_allowed * 4 <= n_docs or n_allowed <= 512:
            starts = offs[allowed_docs]
            ends = offs[allowed_docs + 1]
            lens = ends - starts
            sub_offsets = np.zeros((n_allowed + 1,), dtype=np.int32)
            np.cumsum(lens, out=sub_offsets[1:])
            total_sub_toks = int(sub_offsets[-1])
            if total_sub_toks == 0:
                return out_idx, out_sc

            # Exact FP16 MaxSim fast path when allowed docs fit in rerank budget
            if rr_store is not None and eff_r >= n_allowed and total_sub_toks <= 8192:
                score_offsets, score_ids = offs, allowed_docs
                if isinstance(rr_store, np.ndarray) and n_docs >= max(4096, 8 * n_allowed):
                    # Point into the original FP16 rows. Odd local IDs are the selected
                    # documents, with gaps between them represented by even IDs.
                    score_offsets = np.empty(2 * n_allowed + 1, dtype=np.int32)
                    score_offsets[0] = 0
                    score_offsets[1::2] = starts
                    score_offsets[2::2] = ends
                    score_ids = np.arange(1, 2 * n_allowed, 2, dtype=np.int32)
                all_doc_sc = _rerank_maxsim_fp16_candidates_cpu(q_normed, rr_store, score_offsets, score_ids)
                for qi in range(n_q):
                    doc_sc = all_doc_sc[qi]
                    part = (
                        np.argpartition(-doc_sc, eff_k - 1)[:eff_k]
                        if eff_k < n_allowed
                        else np.arange(n_allowed)
                    )
                    cids = allowed_docs[part]
                    sub_vals = doc_sc[part]
                    order = np.lexsort((cids, -sub_vals))
                    out_idx[qi, :eff_k] = cids[order]
                    out_sc[qi, :eff_k] = sub_vals[order]
                return out_idx, out_sc

            # Zero-copy C++ fused MaxSim Top-K over allowed_docs (avoids token gather copy)
            if self.codec in ("gw1b_fwht", "e8_2b", "l5_r4"):
                stage1_k = eff_r if rr_store is not None else eff_k
                c_ids_all = np.full((n_q, stage1_k), -1, dtype=np.int32) if rr_store is not None else None
                for qi in range(n_q):
                    q_rot, q_sq, q_const = _rotate_query_cpu(
                        q_normed[qi], self.mu_f32, self._r1_f32, self._r2_f32
                    )
                    if self.codec == "gw1b_fwht":
                        assert self.norms_f16 is not None
                        if eff_qbits == 4:
                            q_planes, q_delta = quantize_query_4bit_planes_cpu(q_rot)
                            c_ids, c_sc = gw1b_4bq_maxsim_search_topk_fast(
                                q_planes,
                                q_delta,
                                q_const,
                                self.codes_u32,
                                self.norms_f16,
                                offs,
                                self.dim,
                                k=stage1_k,
                                agg="sum",
                                doc_ids=allowed_docs,
                            )
                        else:
                            q_bits = pack_sign_bits_u32(q_rot)
                            q_norm = np.sqrt(q_sq)
                            c_ids, c_sc = gw1b_1bq_maxsim_search_topk_fast(
                                q_bits,
                                q_norm,
                                q_const,
                                self.codes_u32,
                                self.norms_f16,
                                offs,
                                self.dim,
                                k=stage1_k,
                                agg="sum",
                                doc_ids=allowed_docs,
                            )
                    elif self.codec == "l5_r4":
                        assert self.scale_bias_f16 is not None
                        c_ids, c_sc = l5_r4_maxsim_search_topk_fastscan(
                            q_rot,
                            q_const,
                            self.codes_u32,
                            self.scale_bias_f16,
                            offs,
                            k=stage1_k,
                            compand_mode=self.l5_compand_mode,
                            agg="sum",
                            doc_ids=allowed_docs,
                        )
                    else:
                        assert self.scale_bias_f16 is not None
                        c_ids, c_sc = e8_2b_maxsim_search_topk_fastscan(
                            q_rot,
                            q_const,
                            self.codes_u32,
                            self.scale_bias_f16,
                            offs,
                            k=stage1_k,
                            agg="sum",
                            doc_ids=allowed_docs,
                        )
                    if rr_store is None:
                        take = min(eff_k, int(c_ids.size))
                        out_idx[qi, :take] = c_ids[:take]
                        out_sc[qi, :take] = c_sc[:take]
                    else:
                        assert c_ids_all is not None
                        c_ids_all[qi, : int(c_ids.size)] = c_ids
                if rr_store is not None:
                    assert c_ids_all is not None
                    all_cand_sc = _rerank_maxsim_fp16_candidates_cpu(q_normed, rr_store, offs, c_ids_all)
                    for qi in range(n_q):
                        valid_m = c_ids_all[qi] >= 0
                        valid_c = c_ids_all[qi, valid_m]
                        if valid_c.size == 0:
                            continue
                        cand_sc = all_cand_sc[qi, valid_m]
                        take = min(eff_k, int(valid_c.size))
                        order = np.lexsort((valid_c, -cand_sc))[:take]
                        out_idx[qi, :take] = valid_c[order]
                        out_sc[qi, :take] = cand_sc[order]
                return out_idx, out_sc

            use_fastscan = self.codec == "pq4d_c16" and total_sub_toks >= 128
            packed = None
            scan_docs = None
            # Reuse the full token layout for substantial multi-token queries only if
            # it is already resident. A first filtered query packs just its own rows.
            if (
                use_fastscan
                and self._pq4d_fastscan_blocks is not None
                and q_normed.shape[1] > 1
                and n_allowed * 8 >= n_docs
                and _cpu_kernels.get_cpu_retrieval_lib()[1] is not None
            ):
                packed = self._pq4d_fastscan_blocks
                scan_docs = allowed_docs
                scan_offsets, codes, scales = offs, self.codes_u32, self.scale_bias_f16
            else:
                if np.all(lens == 1):
                    flat_toks = starts
                else:
                    # Translate compact token positions back into their original document spans.
                    flat_toks = np.arange(total_sub_toks, dtype=np.int32)
                    flat_toks += np.repeat(starts - sub_offsets[:-1], lens)
                if use_fastscan:
                    scan_offsets = sub_offsets
                    codes = self.codes_u32[flat_toks]
                    scales = self.scale_bias_f16[flat_toks] if self.scale_bias_f16 is not None else None
                    packed = pack_pq4d_c16_fastscan_blocks(codes)
            use_adaptive_sparse = (
                rescore_width_z is not None
                and rr_store is not None
                and not isinstance(rr_store, Grouped9)
                and eff_r < n_allowed
                and is_adaptive_rescore_eligible(
                    regime="maxsim_fp16",
                    codec=self.codec,
                    batch_size=n_q,
                    r_max=eff_r,
                    k=eff_k,
                    dim=self.dim,
                )
            )
            c_ids_sparse = np.full((n_q, eff_r), -1, dtype=np.int32) if use_adaptive_sparse else None
            c_sc_sparse = np.full((n_q, eff_r), -1e30, dtype=np.float32) if use_adaptive_sparse else None
            q_l2_sparse = np.empty((n_q,), dtype=np.float32) if use_adaptive_sparse else None
            for qi in range(n_q):
                q_rot, q_sq, q_const = _rotate_query_cpu(
                    q_normed[qi], self.mu_f32, self._r1_f32, self._r2_f32
                )
                if packed is not None:
                    assert self.codebook_f32 is not None
                    doc_sc = pq4d_c16_score_maxsim_fastscan(
                        q_rot,
                        q_const,
                        self.codebook_f32,
                        packed,
                        scan_offsets,
                        scales,
                        raw_codes=codes,
                        doc_ids=scan_docs,
                        polish_top_r=max(64, eff_r),
                    )
                    if scan_docs is not None:
                        doc_sc = doc_sc[scan_docs]
                else:
                    tok_sc = self._score_dense_subset_cpu(
                        q_rot,
                        q_sq,
                        q_const,
                        flat_toks,
                        query_bits=eff_qbits,
                    )
                    doc_sc = maxsim_aggregate_cpu(tok_sc, sub_offsets)

                if use_adaptive_sparse:
                    assert c_ids_sparse is not None and c_sc_sparse is not None and q_l2_sparse is not None
                    loc_c = np.argpartition(-doc_sc, eff_r - 1)[:eff_r]
                    sub_ids = allowed_docs[loc_c]
                    sub_est = doc_sc[loc_c]
                    ord_loc = np.lexsort((sub_ids, -sub_est))
                    c_ids_sparse[qi] = sub_ids[ord_loc]
                    c_sc_sparse[qi] = sub_est[ord_loc]
                    q_l2_sparse[qi] = _maxsim_query_l2_scale(q_rot, q_sq)
                elif rr_store is not None:
                    loc_c = (
                        np.argpartition(-doc_sc, eff_r - 1)[:eff_r]
                        if eff_r < n_allowed
                        else np.arange(n_allowed)
                    )
                    cand_docs = allowed_docs[loc_c]
                    cand_sc = _rerank_maxsim_fp16_candidates_cpu(q_normed[qi], rr_store, offs, cand_docs)
                    order = np.lexsort((cand_docs, -cand_sc))[:eff_k]
                    out_idx[qi, :eff_k] = cand_docs[order]
                    out_sc[qi, :eff_k] = cand_sc[order]
                else:
                    loc_c = (
                        np.argpartition(-doc_sc, eff_k - 1)[:eff_k]
                        if eff_k < n_allowed
                        else np.arange(n_allowed)
                    )
                    cand_docs = allowed_docs[loc_c]
                    sub_vals = doc_sc[loc_c]
                    order = np.lexsort((cand_docs, -sub_vals))
                    out_idx[qi, :eff_k] = cand_docs[order]
                    out_sc[qi, :eff_k] = sub_vals[order]
            if use_adaptive_sparse:
                assert (
                    rr_store is not None
                    and not isinstance(rr_store, Grouped9)
                    and c_ids_sparse is not None
                    and c_sc_sparse is not None
                    and q_l2_sparse is not None
                    and rescore_width_z is not None
                )
                doc_sig_u8, doc_sig_scale = self._resolve_maxsim_doc_sigma(rr_store, offs)
                q_f16 = np.ascontiguousarray(q_normed.astype(np.float16).astype(np.float32), dtype=np.float32)
                return adaptive_maxsim_fp16_rerank_fast(
                    q_f16, c_ids_sparse, c_sc_sparse, rr_store, offs, doc_sig_u8, doc_sig_scale,
                    q_l2_scale=q_l2_sparse, k=int(k), z=rescore_width_z, codec=self.codec,
                )
            return out_idx, out_sc

        assert allow_bitset is not None
        # Dense filter: feature-detect Wave 1 C++ MaxSim topk allow_bitset fast-path if available.
        # Note: `e8_2b`, `l5_r4`, and `gw1b_4bq` have no Metal MaxSim kernel, and `gw1b_1bq`/`pq4d_c16` Metal
        # kernels cannot skip disallowed docs via `allow_bitset`; preserve Metal when explicitly
        # requested (`use_metal is True`) or when no docs are excluded and a Metal MaxSim kernel exists.
        mx = _resolve_use_metal(use_metal)
        prefer_metal_filtered = (
            mx is not None
            and (use_metal is True or n_allowed >= n_docs)
            and self.dim <= 2048
            and (
                (self.codec == "gw1b_fwht" and eff_qbits == 1)
                or (self.codec == "pq4d_c16" and self.dim <= 1024)
            )
        )
        ms_topk_fn = getattr(_cpu_kernels, "pq4d_c16_maxsim_search_topk_fastscan", None)
        if (
            not prefer_metal_filtered
            and self.codec == "pq4d_c16"
            and _fn_accepts_kwarg(ms_topk_fn, "allow_bitset")
        ):
            assert self.codebook_f32 is not None
            packed = self._get_pq4d_fastscan_blocks()
            stage1_k = eff_r if rr_store is not None else eff_k
            ms_extra: dict[str, Any] = {}
            if _fn_accepts_kwarg(ms_topk_fn, "polish_top_r"):
                ms_extra["polish_top_r"] = max(64, eff_r)
            c_ids_all = np.full((n_q, stage1_k), -1, dtype=np.int32) if rr_store is not None else None
            use_adaptive_dense_f = (
                rescore_width_z is not None
                and rr_store is not None
                and not isinstance(rr_store, Grouped9)
                and is_adaptive_rescore_eligible(
                    regime="maxsim_fp16",
                    codec=self.codec,
                    batch_size=n_q,
                    r_max=stage1_k,
                    k=eff_k,
                    dim=self.dim,
                )
            )
            c_sc_all = np.full((n_q, stage1_k), -1e30, dtype=np.float32) if use_adaptive_dense_f else None
            q_l2_all = np.empty((n_q,), dtype=np.float32) if use_adaptive_dense_f else None
            for qi in range(n_q):
                q_rot, q_sq, q_const = _rotate_query_cpu(
                    q_normed[qi], self.mu_f32, self._r1_f32, self._r2_f32
                )
                c_ids, c_sc = ms_topk_fn(
                    q_rot,
                    q_const,
                    self.codebook_f32,
                    packed,
                    offs,
                    self.scale_bias_f16,
                    k=stage1_k,
                    raw_codes=self.codes_u32,
                    allow_bitset=allow_bitset,
                    **ms_extra,
                )
                if rr_store is None:
                    take = min(eff_k, int(c_ids.size))
                    out_idx[qi, :take] = c_ids[:take]
                    out_sc[qi, :take] = c_sc[:take]
                else:
                    assert c_ids_all is not None
                    c_ids_all[qi, : int(c_ids.size)] = c_ids
                    if use_adaptive_dense_f:
                        assert c_sc_all is not None and q_l2_all is not None
                        c_sc_all[qi, : int(c_sc.size)] = c_sc
                        q_l2_all[qi] = _maxsim_query_l2_scale(q_rot, q_sq)
            if rr_store is not None:
                assert c_ids_all is not None
                if use_adaptive_dense_f:
                    assert (
                        not isinstance(rr_store, Grouped9)
                        and c_sc_all is not None
                        and q_l2_all is not None
                        and rescore_width_z is not None
                    )
                    doc_sig_u8, doc_sig_scale = self._resolve_maxsim_doc_sigma(rr_store, offs)
                    q_f16 = np.ascontiguousarray(q_normed.astype(np.float16).astype(np.float32), dtype=np.float32)
                    return adaptive_maxsim_fp16_rerank_fast(
                        q_f16, c_ids_all, c_sc_all, rr_store, offs, doc_sig_u8, doc_sig_scale,
                        q_l2_scale=q_l2_all, k=int(k), z=rescore_width_z, codec=self.codec,
                    )
                all_cand_sc = _rerank_maxsim_fp16_candidates_cpu(q_normed, rr_store, offs, c_ids_all)
                for qi in range(n_q):
                    valid_m = c_ids_all[qi] >= 0
                    valid_c = c_ids_all[qi, valid_m]
                    if valid_c.size == 0:
                        continue
                    cand_sc = all_cand_sc[qi, valid_m]
                    take = min(eff_k, int(valid_c.size))
                    order = np.lexsort((valid_c, -cand_sc))[:take]
                    out_idx[qi, :take] = valid_c[order]
                    out_sc[qi, :take] = cand_sc[order]
            return out_idx, out_sc

        if not prefer_metal_filtered and self.codec in ("gw1b_fwht", "e8_2b", "l5_r4"):
            stage1_k = eff_r if rr_store is not None else eff_k
            c_ids_all = np.full((n_q, stage1_k), -1, dtype=np.int32) if rr_store is not None else None
            for qi in range(n_q):
                q_rot, q_sq, q_const = _rotate_query_cpu(
                    q_normed[qi], self.mu_f32, self._r1_f32, self._r2_f32
                )
                if self.codec == "gw1b_fwht":
                    assert self.norms_f16 is not None
                    if eff_qbits == 4:
                        q_planes, q_delta = quantize_query_4bit_planes_cpu(q_rot)
                        c_ids, c_sc = gw1b_4bq_maxsim_search_topk_fast(
                            q_planes,
                            q_delta,
                            q_const,
                            self.codes_u32,
                            self.norms_f16,
                            offs,
                            self.dim,
                            k=stage1_k,
                            agg="sum",
                            allow_bitset=allow_bitset,
                        )
                    else:
                        q_bits = pack_sign_bits_u32(q_rot)
                        q_norm = np.sqrt(q_sq)
                        c_ids, c_sc = gw1b_1bq_maxsim_search_topk_fast(
                            q_bits,
                            q_norm,
                            q_const,
                            self.codes_u32,
                            self.norms_f16,
                            offs,
                            self.dim,
                            k=stage1_k,
                            agg="sum",
                            allow_bitset=allow_bitset,
                        )
                elif self.codec == "l5_r4":
                    assert self.scale_bias_f16 is not None
                    c_ids, c_sc = l5_r4_maxsim_search_topk_fastscan(
                        q_rot,
                        q_const,
                        self.codes_u32,
                        self.scale_bias_f16,
                        offs,
                        k=stage1_k,
                        compand_mode=self.l5_compand_mode,
                        agg="sum",
                        allow_bitset=allow_bitset,
                    )
                else:
                    assert self.scale_bias_f16 is not None
                    c_ids, c_sc = e8_2b_maxsim_search_topk_fastscan(
                        q_rot,
                        q_const,
                        self.codes_u32,
                        self.scale_bias_f16,
                        offs,
                        k=stage1_k,
                        agg="sum",
                        allow_bitset=allow_bitset,
                    )
                if rr_store is None:
                    take = min(eff_k, int(c_ids.size))
                    out_idx[qi, :take] = c_ids[:take]
                    out_sc[qi, :take] = c_sc[:take]
                else:
                    assert c_ids_all is not None
                    c_ids_all[qi, : int(c_ids.size)] = c_ids
            if rr_store is not None:
                assert c_ids_all is not None
                all_cand_sc = _rerank_maxsim_fp16_candidates_cpu(q_normed, rr_store, offs, c_ids_all)
                for qi in range(n_q):
                    valid_m = c_ids_all[qi] >= 0
                    valid_c = c_ids_all[qi, valid_m]
                    if valid_c.size == 0:
                        continue
                    cand_sc = all_cand_sc[qi, valid_m]
                    take = min(eff_k, int(valid_c.size))
                    order = np.lexsort((valid_c, -cand_sc))[:take]
                    out_idx[qi, :take] = valid_c[order]
                    out_sc[qi, :take] = cand_sc[order]
            return out_idx, out_sc

        stage1 = self.score_maxsim(
            q_normed,
            doc_offsets=offs,
            use_metal=use_metal,
            query_bits=query_bits,
            query_vector_space=query_vector_space,
            fastscan=True,
            fastscan_polish_top_r=max(64, eff_r),
        )
        for qi in range(n_q):
            row_allowed = stage1[qi, allowed_docs]
            if rr_store is not None:
                loc_c = (
                    np.argpartition(-row_allowed, eff_r - 1)[:eff_r]
                    if eff_r < n_allowed
                    else np.arange(n_allowed)
                )
                cand_docs = allowed_docs[loc_c]
                cand_sc = _rerank_maxsim_fp16_candidates_cpu(q_normed[qi], rr_store, offs, cand_docs)
                order = np.lexsort((cand_docs, -cand_sc))[:eff_k]
                out_idx[qi, :eff_k] = cand_docs[order]
                out_sc[qi, :eff_k] = cand_sc[order]
            else:
                loc_c = (
                    np.argpartition(-row_allowed, eff_k - 1)[:eff_k]
                    if eff_k < n_allowed
                    else np.arange(n_allowed)
                )
                cand_docs = allowed_docs[loc_c]
                sub_vals = row_allowed[loc_c]
                order = np.lexsort((cand_docs, -sub_vals))
                out_idx[qi, :eff_k] = cand_docs[order]
                out_sc[qi, :eff_k] = sub_vals[order]
        return out_idx, out_sc

    def _check_maxsim_refinement(self, doc_offsets: Any) -> None:
        packed = self.packed_refinement
        if packed is not None and (self.rerank_packed10 is not None or (
            self.doc_offsets_i32 is None and doc_offsets is None
        )):
            raise ValueError(f"{packed.precision} refinement on this index supports dense search only")

    def _maxsim_refinement(self, override: np.ndarray | None) -> Grouped9 | np.ndarray | None:
        if self.rerank_grouped9 is not None:
            if override is not None:
                raise ValueError("Cannot override grouped9 refinement with rerank_fp16")
            return self.rerank_grouped9
        rows = override if override is not None else self.rerank_fp16
        if rows is None:
            return None
        rows = np.asarray(rows)
        if not np.issubdtype(rows.dtype, np.floating):
            raise ValueError(f"rerank_fp16 must have floating dtype, got {rows.dtype}")
        if rows.shape != (self.num_vectors, self.dim):
            raise ValueError(f"rerank_fp16 must have shape ({self.num_vectors}, {self.dim}), got {rows.shape}")
        return np.ascontiguousarray(rows, dtype=np.float16)

    def search_dc_maxsim(
        self,
        q_pos: np.ndarray,
        q_neg: np.ndarray | None = None,
        k: int | None = None,
        *,
        top_k: int | None = None,
        neg_weight: float = 1.0,
        neg_agg: DCNegAgg = "sum",
        doc_offsets: np.ndarray | Sequence[int] | None = None,
        rerank_top_r: int | None = None,
        rerank_fp16: np.ndarray | None = None,
        use_metal: bool | Literal["auto"] | None = "auto",
        query_bits: int | None = None,
        query_vector_space: str | None = None,
        allow_ids: Sequence[int] | set[int] | frozenset[int] | np.ndarray | None = None,
        allow_mask: np.ndarray | None = None,
        allow_bitset: np.ndarray | None = None,
        prune_mode: VPackPruneMode = "none",
        siftmax_t_sigma: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Search Multi-Vector index with exact Difference-of-Convex `DC-MaxSim` returning `(top_k_docs, top_k_scores)`.

        Computes Stage-1 compressed DC-MaxSim (`MaxSim(q_pos, D) - neg_weight * Agg_neg(q_neg, D)`)
        across all allowed documents and optionally reranks the top `rerank_top_r` candidates using
        exact FP16 DC-MaxSim. Supports `allow_ids`, `allow_mask`, and packed `allow_bitset` with
        strict in-scan filtering (0 leaked disallowed docs). When `q_neg is None`, `neg_weight == 0.0`,
        or `q_neg` is empty, delegates to the zero-overhead bit-identical `search_maxsim` path.
        """
        self._check_maxsim_refinement(doc_offsets)
        if self.codec == "e8q_c4":
            raise ValueError("e8q_c4 supports dense search only; MaxSim is unavailable")
        if self.codes_u32 is None:
            raise ValueError("CompressedVPackIndex views have been released")
        validate_vector_space_match(
            self.vector_space,
            query_vector_space,
            context="CompressedVPackIndex.search_dc_maxsim",
        )
        eff_k_req = _resolve_dc_top_k(k, top_k)
        alpha = _validate_neg_weight(neg_weight)
        eff_agg = validate_dc_neg_agg(neg_agg)
        qb_opt = _validate_query_bits_opt(query_bits)
        explicit_depth = rerank_top_r
        if rerank_top_r is None:
            rerank_top_r = 32  # Contrastive queries have a separate, uncalibrated shortlist.
        eff_prune_mode = validate_prune_mode(prune_mode)
        if siftmax_t_sigma is not None:
            _resolve_siftmax_t_sigma(1, siftmax_t_sigma)
        if isinstance(rerank_top_r, (bool, np.bool_)) or not isinstance(
            rerank_top_r, (int, np.integer)
        ) or int(rerank_top_r) < 0:
            raise ValueError(f"rerank_top_r must be a non-negative integer, got {rerank_top_r!r}")
        _resolve_use_metal(use_metal)

        offs = (
            _validate_doc_offsets(doc_offsets, self.num_vectors)
            if doc_offsets is not None
            else self.doc_offsets_i32
        )
        if offs is None:
            raise ValueError("search_dc_maxsim requires `doc_offsets` on the index or as an argument")
        if doc_offsets is None:
            offs = _validate_doc_offsets(offs, self.num_vectors)
        n_docs = int(offs.size) - 1

        allow_bs, allowed_docs = _resolve_dc_allow_filter(allow_ids, allow_mask, allow_bitset, n_docs)
        qp_raw, qn_raw, was_single = _validate_dc_queries_raw(q_pos, q_neg, self.dim)
        n_q = int(qp_raw.shape[0])

        rr_store = self._maxsim_refinement(rerank_fp16)

        if n_q == 0 or n_docs == 0:
            ei = np.full((n_q, eff_k_req), -1, dtype=np.int32)
            es = np.full((n_q, eff_k_req), np.float32(-1e30), dtype=np.float32)
            return (ei[0], es[0]) if was_single else (ei, es)

        has_neg = qn_raw is not None and alpha > 0.0 and int(qn_raw.shape[1]) > 0
        if (
            not has_neg
            and int(qp_raw.shape[1]) > 0
            and self.num_vectors > 0
        ):
            top_i, top_s = self.search_maxsim(
                qp_raw,
                k=eff_k_req,
                doc_offsets=None if doc_offsets is None else offs,
                rerank_top_r=explicit_depth,
                rerank_fp16=rr_store if rerank_fp16 is not None else None,
                use_metal=use_metal,
                query_bits=qb_opt,
                query_vector_space=query_vector_space,
                allow_ids=allowed_docs if allow_bs is not None else None,
                prune_mode=eff_prune_mode,
                siftmax_t_sigma=siftmax_t_sigma,
            )
            return (top_i[0], top_s[0]) if was_single else (top_i, top_s)

        cand_pool = allowed_docs if allowed_docs is not None else np.arange(n_docs, dtype=np.int32)
        n_cand = int(cand_pool.size)
        out_idx = np.full((n_q, eff_k_req), -1, dtype=np.int32)
        out_sc = np.full((n_q, eff_k_req), np.float32(-1e30), dtype=np.float32)
        if n_cand == 0:
            return (out_idx[0], out_sc[0]) if was_single else (out_idx, out_sc)

        # Consistent across unfiltered, sparse, and dense filters: if all candidate docs are empty, return (-1, -1e30)
        cand_starts = offs[cand_pool]
        cand_ends = offs[cand_pool + 1]
        cand_lens = cand_ends - cand_starts
        total_cand_toks = int(np.sum(cand_lens, dtype=np.int64))
        if total_cand_toks == 0:
            return (out_idx[0], out_sc[0]) if was_single else (out_idx, out_sc)

        eff_k = min(eff_k_req, n_cand)
        eff_r = min(max(eff_k, int(rerank_top_r)), n_cand)
        qp_norm = l2_normalize_f32(qp_raw)
        qn_norm = l2_normalize_f32(qn_raw) if has_neg and qn_raw is not None else None

        # Sparse filter exact FP16 fast path when all allowed docs fit within rerank budget
        if allowed_docs is not None and (n_cand * 4 <= n_docs or n_cand <= 512):
            sub_offsets = np.zeros((n_cand + 1,), dtype=np.int32)
            np.cumsum(cand_lens, out=sub_offsets[1:])
            if rr_store is not None and eff_r >= n_cand and total_cand_toks <= 8192:
                spans = [
                    np.arange(int(s), int(e), dtype=np.int32)
                    for s, e in zip(cand_starts.tolist(), cand_ends.tolist())
                    if e > s
                ]
                flat_toks = np.concatenate(spans)
                rr_sub = (
                    rr_store._decode_selected_rows(flat_toks) if isinstance(rr_store, Grouped9)
                    else rr_store[flat_toks]
                ).astype(np.float32)
                valid_sub = cand_lens > 0
                q_pos_toks = int(qp_norm.shape[1])
                for qi in range(n_q):
                    if q_pos_toks == 0:
                        s_pos_sub = np.where(valid_sub, np.float32(0.0), np.float32(-1e30)).astype(
                            np.float32
                        )
                    else:
                        q_pos_f16 = qp_norm[qi].astype(np.float16).astype(np.float32)
                        s_pos_sub = maxsim_aggregate_cpu(
                            (q_pos_f16 @ rr_sub.T).astype(np.float32), sub_offsets
                        )
                    if not has_neg:
                        doc_sc = s_pos_sub
                    else:
                        assert qn_norm is not None
                        q_neg_f16 = qn_norm[qi].astype(np.float16).astype(np.float32)
                        s_neg_sub = _maxsim_aggregate_with_mode_cpu(
                            (q_neg_f16 @ rr_sub.T).astype(np.float32), sub_offsets, agg=eff_agg
                        )
                        doc_sc = _combine_dc_scores(s_pos_sub, s_neg_sub, alpha, valid_mask=valid_sub)
                    part = (
                        np.argpartition(-doc_sc, eff_k - 1)[:eff_k]
                        if eff_k < n_cand
                        else np.arange(n_cand)
                    )
                    cids = allowed_docs[part]
                    sub_vals = doc_sc[part]
                    order = np.lexsort((cids, -sub_vals))
                    out_idx[qi, :eff_k] = cids[order]
                    out_sc[qi, :eff_k] = sub_vals[order]
                return (out_idx[0], out_sc[0]) if was_single else (out_idx, out_sc)

        stage1 = self.score_dc_maxsim(
            qp_raw,
            qn_raw if has_neg else None,
            neg_weight=alpha,
            neg_agg=eff_agg,
            doc_offsets=None if doc_offsets is None else offs,
            use_metal=use_metal,
            query_bits=qb_opt,
            query_vector_space=query_vector_space,
            fastscan=True,
            fastscan_polish_top_r=max(64, eff_r),
            allow_bitset=allow_bs,
        )
        for qi in range(n_q):
            row = stage1[qi, cand_pool]
            if rr_store is not None:
                loc_c = (
                    np.argpartition(-row, eff_r - 1)[:eff_r]
                    if eff_r < n_cand
                    else np.arange(n_cand)
                )
                cand_docs = cand_pool[loc_c]
                cand_sc = _rerank_maxsim_fp16_candidates_cpu(
                    qp_norm[qi],
                    rr_store,
                    offs,
                    cand_docs,
                    q_neg_normed=qn_norm[qi] if (has_neg and qn_norm is not None) else None,
                    alpha=alpha,
                    neg_agg=eff_agg,
                )
                order = np.lexsort((cand_docs, -cand_sc))[:eff_k]
                out_idx[qi, :eff_k] = cand_docs[order]
                out_sc[qi, :eff_k] = cand_sc[order]
            else:
                loc_c = (
                    np.argpartition(-row, eff_k - 1)[:eff_k]
                    if eff_k < n_cand
                    else np.arange(n_cand)
                )
                cand_docs = cand_pool[loc_c]
                sub_vals = row[loc_c]
                order = np.lexsort((cand_docs, -sub_vals))
                out_idx[qi, :eff_k] = cand_docs[order]
                out_sc[qi, :eff_k] = sub_vals[order]
        return (out_idx[0], out_sc[0]) if was_single else (out_idx, out_sc)

    def search_maxsim(
        self,
        query_toks: np.ndarray,
        k: int = 10,
        *,
        doc_offsets: np.ndarray | Sequence[int] | None = None,
        rerank_top_r: int | None = None,
        rerank_fp16: np.ndarray | None = None,
        use_metal: bool | Literal["auto"] | None = "auto",
        query_bits: int | None = None,
        rerank_on_cpu: bool | Literal["auto"] = "auto",
        query_vector_space: str | None = None,
        allow_ids: Sequence[int] | set[int] | frozenset[int] | np.ndarray | None = None,
        allow_mask: np.ndarray | None = None,
        allow_bitset: np.ndarray | None = None,
        q_neg: np.ndarray | None = None,
        neg_weight: float = 1.0,
        neg_agg: DCNegAgg = "sum",
        prune_mode: VPackPruneMode = "none",
        siftmax_t_sigma: float | None = None,
        rescore_width_z: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Search Multi-Vector `MaxSim` (or opt-in `DC-MaxSim` when `q_neg` is given) returning `(top_k_docs, top_k_scores)`.

        With opt-in `rescore_width_z` (e.g. `2.5`), eligible CPU `pq4d_c16` FP16 `MaxSim` queries
        (`D >= 512`, `64 < R <= 128`, `B >= 1`) use calibrated probabilistic `z * sigma` early-exit
        rescoring with `1 B/doc` max-token `sigma_u8` (NOT a deterministic worst-case exactness
        guarantee). When `rescore_width_z is None` (default) or outside the promoted scope (e.g.
        `D < 512`, `R <= 64`, `gw1b_fwht`, or Metal), exact deterministic fixed-`R` reranking runs.
        """
        self._check_maxsim_refinement(doc_offsets)
        if self.codec == "e8q_c4":
            raise ValueError("e8q_c4 supports dense search only; MaxSim is unavailable")
        if self.codes_u32 is None:
            raise ValueError("CompressedVPackIndex views have been released")
        z_opt = validate_rescore_width_z(rescore_width_z)
        eff_prune_mode = validate_prune_mode(prune_mode)
        if siftmax_t_sigma is not None:
            _resolve_siftmax_t_sigma(1, siftmax_t_sigma)
        if (
            q_neg is not None
            or type(neg_weight) not in (int, float)
            or neg_weight != 1.0
            or type(neg_agg) is not str
            or neg_agg != "sum"
        ):
            return self.search_dc_maxsim(
                query_toks,
                q_neg,
                k=k,
                neg_weight=neg_weight,
                neg_agg=neg_agg,
                doc_offsets=doc_offsets,
                rerank_top_r=rerank_top_r,
                rerank_fp16=rerank_fp16,
                use_metal=use_metal,
                query_bits=query_bits,
                query_vector_space=query_vector_space,
                allow_ids=allow_ids,
                allow_mask=allow_mask,
                allow_bitset=allow_bitset,
                prune_mode=eff_prune_mode,
                siftmax_t_sigma=siftmax_t_sigma,
            )
        if rerank_top_r is None:
            rerank_top_r = self._default_depth(maxsim=True)
        validate_vector_space_match(
            self.vector_space,
            query_vector_space,
            context="CompressedVPackIndex.search_maxsim",
        )
        qb_opt = _validate_query_bits_opt(query_bits)
        eff_qbits = qb_opt if qb_opt is not None else (1 if self.codec == "gw1b_fwht" else 4)
        if k <= 0:
            raise ValueError(f"k must be positive, got {k}")
        mx = _resolve_use_metal(use_metal)
        offs = (
            _validate_doc_offsets(doc_offsets, self.num_vectors)
            if doc_offsets is not None
            else self.doc_offsets_i32
        )
        if offs is None:
            raise ValueError("search_maxsim requires `doc_offsets` on the index or as an argument")
        n_docs = max(0, int(offs.size) - 1)
        allow_bs, allowed_docs = _resolve_dc_allow_filter(
            allow_ids, allow_mask, allow_bitset, n_docs, skip_sparse_words=eff_prune_mode == "none"
        )
        q_arr = np.asarray(query_toks, dtype=np.float32)
        was_2d = q_arr.ndim == 2
        if was_2d:
            q_arr = q_arr[None, :, :]
        n_q = int(q_arr.shape[0])
        if n_q == 0 or n_docs == 0:
            ei = np.full((n_q, k), -1, dtype=np.int32)
            es = np.full((n_q, k), -1e30, dtype=np.float32)
            return (ei[0], es[0]) if was_2d else (ei, es)

        q_normed = l2_normalize_f32(q_arr)
        rr_store = self._maxsim_refinement(rerank_fp16)

        # Opt-in Probabilistic RaBitQ/SiftMax pruning (Paper #7) over exact FP16 Stage-2.
        if (
            eff_prune_mode == "siftmax"
            and rr_store is not None and not isinstance(rr_store, Grouped9)
            and use_metal is not True
            and self.num_vectors > 0
        ):
            eff_t = _resolve_siftmax_t_sigma(int(q_normed.shape[1]), siftmax_t_sigma)
            sf_idx, sf_sc = self._search_maxsim_siftmax_cpu(
                q_normed,
                offs,
                int(k),
                rr_store=rr_store,
                allow_bitset=allow_bs,
                allowed_docs=allowed_docs,
                t_sigma=eff_t,
            )
            return (sf_idx[0], sf_sc[0]) if was_2d else (sf_idx, sf_sc)

        if allowed_docs is not None:
            f_idx, f_sc = self._search_maxsim_filtered(
                q_normed,
                offs,
                int(k),
                rerank_top_r=rerank_top_r,
                rr_store=rr_store,
                use_metal=use_metal,
                query_vector_space=query_vector_space,
                allow_bitset=allow_bs,
                allowed_docs=allowed_docs,
                query_bits=qb_opt,
                rescore_width_z=z_opt,
            )
            return (f_idx[0], f_sc[0]) if was_2d else (f_idx, f_sc)

        eff_k = min(int(k), n_docs)
        eff_r = min(max(eff_k, int(rerank_top_r)), n_docs)
        out_idx = np.full((n_q, k), -1, dtype=np.int32)
        out_sc = np.full((n_q, k), -1e30, dtype=np.float32)

        can_metal_ms = (
            (self.codec == "gw1b_fwht" and eff_qbits == 1)
            or (self.codec == "pq4d_c16" and self.dim <= 1024)
        )
        use_cpu_rerank = (
            rr_store is not None
            and not isinstance(rr_store, Grouped9)
            and _resolve_rerank_on_cpu(rerank_on_cpu, rr_store)
        )
        if mx is not None and rr_store is not None and self.dim <= 2048:
            if use_cpu_rerank:
                # Chimera-UMA Zero-Copy CPU NEON MaxSim Rerank (fs-4uyb Part A):
                # NEVER mirror rerank_fp16 into MLX GPU buffers (-4..8 GB on MaxSim).
                if eff_r >= n_docs:
                    all_cand = np.broadcast_to(np.arange(n_docs, dtype=np.int32)[None, :], (n_q, n_docs))
                    all_cand_sc = _rerank_maxsim_fp16_candidates_cpu(q_normed, rr_store, offs, all_cand)
                    out_idx[:, :eff_k], out_sc[:, :eff_k] = exact_topk_rows(all_cand_sc, all_cand[0], eff_k)
                    return (out_idx[0], out_sc[0]) if was_2d else (out_idx, out_sc)
                if can_metal_ms:
                    bufs = self._get_mlx_buffers(mx, need_rerank=False, rerank_on_cpu=True)
                    offs_mx = (
                        bufs["doc_offsets"]
                        if (doc_offsets is None and "doc_offsets" in bufs)
                        else mx.array(offs, dtype=mx.int32)
                    )
                    q_toks = int(q_normed.shape[1])
                    est_bytes_per_q = max(
                        1,
                        n_docs * 8
                        + eff_r * 28
                        + max(1, q_toks) * self.dim * 8
                        + (self.dim * 256 if self.codec == "pq4d_c16" else 0),
                    )
                    q_chunk = max(1, min(n_q, _MAXSIM_METAL_SCRATCH_CAP_BYTES // est_bytes_per_q))
                    for q0 in range(0, n_q, q_chunk):
                        q1 = min(q0 + q_chunk, n_q)
                        cb = q1 - q0
                        q_slice = q_normed if (q0 == 0 and q1 == n_q) else q_normed[q0:q1]
                        q_chunk_np = (
                            q_slice
                            if (q_slice.dtype == np.float32 and q_slice.flags.c_contiguous)
                            else np.ascontiguousarray(q_slice, dtype=np.float32)
                        )
                        if cb == 1:
                            q_mx_1 = mx.array(q_chunk_np[0], dtype=mx.float32)  # guard: allow-fp32
                            s1_2d = self._score_maxsim_stage1_metal(bufs, q_mx_1, offs_mx)[None, :]
                        else:
                            q_chunk_mx = mx.array(q_chunk_np, dtype=mx.float32)  # guard: allow-fp32
                            s1_2d = self._score_maxsim_stage1_metal(bufs, q_chunk_mx, offs_mx)
                        cand_docs_mx = _select_topk_indices_2d_metal(mx, s1_2d, eff_r, out_dtype=mx.int32)
                        mx.eval(cand_docs_mx)  # guard: allow-eval
                        cand_docs_np = np.array(cand_docs_mx, dtype=np.int32)
                        cand_sc_np = _rerank_maxsim_fp16_candidates_cpu(
                            q_chunk_np, rr_store, offs, cand_docs_np
                        )
                        out_idx[q0:q1, :eff_k], out_sc[q0:q1, :eff_k] = exact_topk_rows(
                            cand_sc_np, cand_docs_np, eff_k
                        )
                    return (out_idx[0], out_sc[0]) if was_2d else (out_idx, out_sc)
            else:
                bufs = self._get_mlx_buffers(mx, need_rerank=(rerank_fp16 is None and self.rerank_fp16 is not None))
                rr_mx = rr_store if isinstance(rr_store, Grouped9) else (
                    mx.array(rr_store, dtype=mx.float16) if rerank_fp16 is not None else bufs.get("rerank_fp16")
                )
                if rr_mx is not None:
                    offs_mx = (
                        bufs["doc_offsets"]
                        if (doc_offsets is None and "doc_offsets" in bufs)
                        else mx.array(offs, dtype=mx.int32)
                    )
                    q_toks = int(q_normed.shape[1])
                    is_default_rerank = rerank_maxsim_fp16_metal is _DEFAULT_RERANK_MAXSIM_FP16_METAL
                    skip_stage1 = eff_r >= n_docs

                    # Direct exact GPU FP16 MaxSim (`mx.matmul` + coalesced ragged segment-max+sum, <= 64 MiB sims)
                    # for small corpora when not mocked (`fs-ux5e`). On Apple10 (M5+ NAX), batched FP16 matmul
                    # stays faster up to 6400 tokens; on Apple9 (M4), Stage-1 + MMA wins above 3200 tokens.
                    direct_tok_cap = 6400 if (n_q >= 8 and _is_apple10_gpu(mx)) else 3200
                    if (
                        is_default_rerank and not isinstance(rr_mx, Grouped9)
                        and self.num_vectors > 0
                        and self.num_vectors <= 8192
                        and (skip_stage1 or self.num_vectors <= direct_tok_cap)
                    ):
                        q_in_f16 = mx.array(q_normed.astype(np.float16, copy=False), dtype=mx.float16)
                        doc_sc_mx = _direct_fp16_maxsim_metal(
                            mx,
                            q_in_f16,
                            rr_mx,
                            offs_mx,
                            max_scratch_bytes=_MAXSIM_METAL_SCRATCH_CAP_BYTES,
                        )
                        if _final_topk_into(mx, doc_sc_mx, None, eff_k, out_idx, out_sc, slice(None)):
                            return (out_idx[0], out_sc[0]) if was_2d else (out_idx, out_sc)
                        mx.eval(doc_sc_mx)  # guard: allow-eval
                        doc_sc_np = np.array(doc_sc_mx, dtype=np.float32)
                        all_docs = np.arange(n_docs, dtype=np.int32)
                        out_idx[:, :eff_k], out_sc[:, :eff_k] = exact_topk_rows(doc_sc_np, all_docs, eff_k)
                        return (out_idx[0], out_sc[0]) if was_2d else (out_idx, out_sc)

                    def _dummy_s1(shape: tuple[int, ...]) -> Any:
                        zeros_fn = getattr(mx, "zeros", None)
                        if zeros_fn is not None:
                            return zeros_fn(shape, dtype=mx.float32)  # guard: allow-fp32
                        return mx.array(np.zeros(shape, dtype=np.float32), dtype=mx.float32)  # guard: allow-fp32

                    if n_q == 1:
                        if skip_stage1:
                            q_f16_mx = mx.array(q_normed[0].astype(np.float16, copy=False), dtype=mx.float16)
                            s1_mx = _dummy_s1((n_docs,))
                        else:
                            q_mx = mx.array(q_normed[0], dtype=mx.float32)  # guard: allow-fp32
                            if can_metal_ms:
                                s1_mx = self._score_maxsim_stage1_metal(bufs, q_mx, offs_mx)
                            else:
                                stage1_np = self.score_maxsim(
                                    q_normed,
                                    doc_offsets=offs,
                                    use_metal=use_metal,
                                    query_bits=qb_opt,
                                    query_vector_space=query_vector_space,
                                    fastscan=True,
                                    fastscan_polish_top_r=max(64, eff_r),
                                )
                                s1_mx = mx.array(stage1_np[0], dtype=mx.float32)  # guard: allow-fp32
                            q_f16_mx = q_mx.astype(mx.float16)
                        rerank_kw: dict[str, Any] = {"top_r": eff_r, "top_k": eff_r}
                        if is_default_rerank:
                            rerank_kw["sort_output"] = False
                        top_d_mx, top_s_mx = rerank_maxsim_fp16_metal(
                            s1_mx,
                            q_f16_mx,
                            rr_mx,
                            offs_mx,
                            **rerank_kw,
                        )
                        mx.eval(top_d_mx, top_s_mx)  # guard: allow-eval
                        c_ids = np.array(top_d_mx, dtype=np.int32)
                        c_sc = np.array(top_s_mx, dtype=np.float32)
                        take = min(eff_k, int(c_ids.size))
                        if take > 0:
                            order = np.lexsort((c_ids, -c_sc))[:take]
                            out_idx[0, :take] = c_ids[order]
                            out_sc[0, :take] = c_sc[order]
                        return (out_idx[0], out_sc[0]) if was_2d else (out_idx, out_sc)

                    # Batched Metal Stage-1 + Stage-2 rerank in ONE dispatch per <= 64 MiB chunk (fs-ux5e)
                    est_bytes_per_q = max(
                        1,
                        (n_docs * 4 if skip_stage1 else n_docs * 8)
                        + eff_r * 28
                        + max(1, q_toks) * self.dim * 8
                        + (self.dim * 256 if (not skip_stage1 and can_metal_ms and self.codec == "pq4d_c16") else 0),
                    )
                    q_chunk = max(1, min(n_q, _MAXSIM_METAL_SCRATCH_CAP_BYTES // est_bytes_per_q))

                    for q0 in range(0, n_q, q_chunk):
                        q1 = min(q0 + q_chunk, n_q)
                        cb = q1 - q0
                        q_slice = q_normed if (q0 == 0 and q1 == n_q) else q_normed[q0:q1]
                        q_chunk_np = (
                            q_slice
                            if (q_slice.dtype == np.float32 and q_slice.flags.c_contiguous)
                            else np.ascontiguousarray(q_slice, dtype=np.float32)
                        )
                        if skip_stage1:
                            q_f16_mx = mx.array(q_chunk_np.astype(np.float16, copy=False), dtype=mx.float16)
                            s1_mx = _dummy_s1((cb, n_docs))
                        elif can_metal_ms:
                            q_chunk_mx = mx.array(q_chunk_np, dtype=mx.float32)  # guard: allow-fp32
                            s1_mx = self._score_maxsim_stage1_metal(bufs, q_chunk_mx, offs_mx)
                            q_f16_mx = q_chunk_mx.astype(mx.float16)
                        else:
                            stage1_chunk_np = self.score_maxsim(
                                q_chunk_np,
                                doc_offsets=offs,
                                use_metal=use_metal,
                                query_bits=qb_opt,
                                query_vector_space=query_vector_space,
                                fastscan=True,
                                fastscan_polish_top_r=max(64, eff_r),
                            )
                            s1_mx = mx.array(stage1_chunk_np, dtype=mx.float32)  # guard: allow-fp32
                            q_f16_mx = mx.array(q_chunk_np.astype(np.float16, copy=False), dtype=mx.float16)

                        rerank_kw: dict[str, Any] = {"top_r": eff_r, "top_k": eff_r}
                        if is_default_rerank:
                            rerank_kw["sort_output"] = False
                        top_d_mx, top_s_mx = rerank_maxsim_fp16_metal(
                            s1_mx,
                            q_f16_mx,
                            rr_mx,
                            offs_mx,
                            **rerank_kw,
                        )
                        if top_d_mx.ndim == 2 and _final_topk_into(
                            mx, top_s_mx, top_d_mx, eff_k, out_idx, out_sc, slice(q0, q1)
                        ):
                            continue
                        mx.eval(top_d_mx, top_s_mx)  # guard: allow-eval
                        c_ids_2d = np.array(top_d_mx, dtype=np.int32)
                        c_sc_2d = np.array(top_s_mx, dtype=np.float32)
                        take = min(eff_k, int(c_ids_2d.shape[1])) if c_ids_2d.ndim == 2 else 0
                        if take > 0:
                            out_idx[q0:q1, :take], out_sc[q0:q1, :take] = exact_topk_rows(c_sc_2d, c_ids_2d, take)
                    return (out_idx[0], out_sc[0]) if was_2d else (out_idx, out_sc)

        can_metal_ms_s1 = mx is not None and self.dim <= 2048 and can_metal_ms
        if not can_metal_ms_s1 and self.codec in ("gw1b_fwht", "e8_2b", "l5_r4", "pq4d_c16"):
            stage1_k = eff_r if rr_store is not None else eff_k
            packed = self._get_pq4d_fastscan_blocks() if self.codec == "pq4d_c16" else None
            c_ids_all = np.full((n_q, stage1_k), -1, dtype=np.int32) if rr_store is not None else None
            use_adaptive_ms = (
                z_opt is not None
                and rr_store is not None
                and not isinstance(rr_store, Grouped9)
                and is_adaptive_rescore_eligible(
                    regime="maxsim_fp16",
                    codec=self.codec,
                    batch_size=n_q,
                    r_max=stage1_k,
                    k=eff_k,
                    dim=self.dim,
                )
            )
            c_sc_all = np.full((n_q, stage1_k), -1e30, dtype=np.float32) if use_adaptive_ms else None
            q_l2_all = np.empty((n_q,), dtype=np.float32) if use_adaptive_ms else None
            for qi in range(n_q):
                q_rot, q_sq, q_const = _rotate_query_cpu(
                    q_normed[qi], self.mu_f32, self._r1_f32, self._r2_f32
                )
                if self.codec == "gw1b_fwht":
                    assert self.norms_f16 is not None
                    if eff_qbits == 4:
                        q_planes, q_delta = quantize_query_4bit_planes_cpu(q_rot)
                        c_ids, c_sc = gw1b_4bq_maxsim_search_topk_fast(
                            q_planes, q_delta, q_const, self.codes_u32, self.norms_f16, offs, self.dim, k=stage1_k, agg="sum"
                        )
                    else:
                        q_bits = pack_sign_bits_u32(q_rot)
                        q_norm = np.sqrt(q_sq)
                        c_ids, c_sc = gw1b_1bq_maxsim_search_topk_fast(
                            q_bits, q_norm, q_const, self.codes_u32, self.norms_f16, offs, self.dim, k=stage1_k, agg="sum"
                        )
                elif self.codec == "e8_2b":
                    assert self.scale_bias_f16 is not None
                    c_ids, c_sc = e8_2b_maxsim_search_topk_fastscan(
                        q_rot, q_const, self.codes_u32, self.scale_bias_f16, offs, k=stage1_k, agg="sum"
                    )
                elif self.codec == "l5_r4":
                    assert self.scale_bias_f16 is not None
                    c_ids, c_sc = l5_r4_maxsim_search_topk_fastscan(
                        q_rot,
                        q_const,
                        self.codes_u32,
                        self.scale_bias_f16,
                        offs,
                        k=stage1_k,
                        compand_mode=self.l5_compand_mode,
                        agg="sum",
                    )
                else:
                    assert self.codebook_f32 is not None and packed is not None
                    c_ids, c_sc = pq4d_c16_maxsim_search_topk_fastscan(
                        q_rot,
                        q_const,
                        self.codebook_f32,
                        packed,
                        offs,
                        self.scale_bias_f16,
                        k=stage1_k,
                        raw_codes=self.codes_u32,
                        polish_top_r=max(64, eff_r),
                    )
                if rr_store is None:
                    take = min(eff_k, int(c_ids.size))
                    out_idx[qi, :take] = c_ids[:take]
                    out_sc[qi, :take] = c_sc[:take]
                else:
                    assert c_ids_all is not None
                    c_ids_all[qi, : int(c_ids.size)] = c_ids
                    if use_adaptive_ms:
                        assert c_sc_all is not None and q_l2_all is not None
                        c_sc_all[qi, : int(c_sc.size)] = c_sc
                        q_l2_all[qi] = _maxsim_query_l2_scale(q_rot, q_sq)
            if rr_store is not None:
                assert c_ids_all is not None
                if use_adaptive_ms:
                    assert (
                        not isinstance(rr_store, Grouped9)
                        and c_sc_all is not None
                        and q_l2_all is not None
                        and z_opt is not None
                    )
                    doc_sig_u8, doc_sig_scale = self._resolve_maxsim_doc_sigma(rr_store, offs)
                    q_f16 = np.ascontiguousarray(q_normed.astype(np.float16).astype(np.float32), dtype=np.float32)
                    ad_i, ad_s = adaptive_maxsim_fp16_rerank_fast(
                        q_f16, c_ids_all, c_sc_all, rr_store, offs, doc_sig_u8, doc_sig_scale,
                        q_l2_scale=q_l2_all, k=int(k), z=z_opt, codec=self.codec,
                    )
                    return (ad_i[0], ad_s[0]) if was_2d else (ad_i, ad_s)
                all_cand_sc = _rerank_maxsim_fp16_candidates_cpu(q_normed, rr_store, offs, c_ids_all)
                for qi in range(n_q):
                    valid_m = c_ids_all[qi] >= 0
                    valid_c = c_ids_all[qi, valid_m]
                    if valid_c.size == 0:
                        continue
                    cand_sc = all_cand_sc[qi, valid_m]
                    take = min(eff_k, int(valid_c.size))
                    order = np.lexsort((valid_c, -cand_sc))[:take]
                    out_idx[qi, :take] = valid_c[order]
                    out_sc[qi, :take] = cand_sc[order]
            return (out_idx[0], out_sc[0]) if was_2d else (out_idx, out_sc)

        stage1 = self.score_maxsim(
            q_normed,
            doc_offsets=offs,
            use_metal=use_metal,
            query_bits=qb_opt,
            query_vector_space=query_vector_space,
            fastscan=True,
            fastscan_polish_top_r=max(64, eff_r),
        )
        all_docs = np.arange(n_docs, dtype=np.int32)

        for qi in range(n_q):
            row = stage1[qi]
            if rr_store is not None:
                cand_docs = (
                    np.argpartition(-row, eff_r - 1)[:eff_r].astype(np.int32)
                    if eff_r < n_docs
                    else all_docs
                )
                cand_sc = _rerank_maxsim_fp16_candidates_cpu(q_normed[qi], rr_store, offs, cand_docs)
                order = np.lexsort((cand_docs, -cand_sc))[:eff_k]
                out_idx[qi, :eff_k] = cand_docs[order]
                out_sc[qi, :eff_k] = cand_sc[order]
            else:
                part = np.argpartition(-row, eff_k - 1)[:eff_k] if eff_k < n_docs else all_docs
                sub_sc = row[part]
                order = np.lexsort((part, -sub_sc))
                out_idx[qi, :eff_k] = part[order]
                out_sc[qi, :eff_k] = sub_sc[order]
        return (out_idx[0], out_sc[0]) if was_2d else (out_idx, out_sc)

    def reconstruct_vector(self, vidx: int) -> np.ndarray:
        """Reconstruct a unit-L2 float32 vector for window/vector index `vidx`."""
        if vidx < 0 or vidx >= self.num_vectors:
            raise IndexError(f"vidx={vidx} out of range [0, {self.num_vectors})")
        if self.packed_refinement is not None:
            return l2_normalize_f32(self.packed_refinement.reconstruct(vidx))
        if self.rerank_fp16 is not None:
            return l2_normalize_f32(self.rerank_fp16[vidx].astype(np.float32))
        if self.codec == "gw1b_fwht":
            assert self.norms_f16 is not None
            if float(self.norms_f16[vidx]) < 0.0:
                return np.zeros((self.dim,), dtype=np.float32)
            signs = unpack_sign_bits_u32(self.codes_u32[vidx])
            scale = float(self.norms_f16[vidx]) / math.sqrt(float(self.dim))
            d_rot_hat = signs * np.float32(scale)
        elif self.codec == "pq4d_c16":
            assert self.codebook_f32 is not None
            if self.scale_bias_f16 is not None and float(self.scale_bias_f16[vidx, 1]) > 0.0:
                return np.zeros((self.dim,), dtype=np.float32)
            nibbles = unpack_nibbles_u32(self.codes_u32[vidx])
            d_rot_hat = self.codebook_f32[nibbles].reshape(-1).astype(np.float32)
        elif self.codec == "e8q_c4":
            assert self.scale_bias_f16 is not None
            scale, bias = self.scale_bias_f16[vidx]
            if bias > 0:
                return np.zeros(self.dim, dtype=np.float32)
            d_rot_hat = C4_ROOTS[unpack_nibbles_u32(self.codes_u32[vidx])].reshape(-1) * scale
        elif self.codec == "l5_r4":
            assert self.scale_bias_f16 is not None
            if float(self.scale_bias_f16[vidx, 1]) > 0.0:
                return np.zeros((self.dim,), dtype=np.float32)
            d_hat, _ = dequantize_l5_r4(
                self.codes_u32[vidx : vidx + 1],
                self.scale_bias_f16[vidx : vidx + 1],
                dim=self.dim,
                compand_mode=self.l5_compand_mode,
            )
            d_rot_hat = d_hat[0]
        else:
            assert self.scale_bias_f16 is not None
            if float(self.scale_bias_f16[vidx, 1]) > 0.0:
                return np.zeros((self.dim,), dtype=np.float32)
            d_hat, _ = dequantize_e8_2b(self.codes_u32[vidx : vidx + 1], self.scale_bias_f16[vidx : vidx + 1])
            d_rot_hat = d_hat[0]
        approx = self.mu_f32 + fwht128x2_inverse(d_rot_hat, self._r1_f32, self._r2_f32)
        return l2_normalize_f32(approx)


VPackV3Index = CompressedVPackIndex


# ---------------------------------------------------------------------------
# 5. `.vpack v3` Writer & Zero-Copy `mmap` Reader
# ---------------------------------------------------------------------------


def write_vpack_v3(
    out_path: Path | str,
    vectors: np.ndarray | CompressedVPackIndex | OsqIndex,
    rids_per_doc: Sequence[int | Sequence[int]] | None = None,
    *,
    codec: VPackV3Codec | None = None,
    mode: VPackV3Codec | None = None,
    doc_offsets: np.ndarray | Sequence[int] | None = None,
    fwht_seed: int = DEFAULT_FWHT_SEED,
    include_rerank_fp16: bool = True,
    rerank_precision: Literal["fp16", "packed10", "grouped9"] | None = None,
    rerank_sidecar: bool = False,
    default_rerank_top_r: int | None = None,
    rid_layout: Literal["explicit", "identity"] = "explicit",
    pq_iters: int = 12,
    l5_encoder: Literal["B2_4x2", "B2_1x1"] = "B2_4x2",
    l5_compand_mode: L5R4CompandMode | None = None,
    l5_alpha_mode: L5R4AlphaMode = L5_R4_DEFAULT_ALPHA_MODE,
    fallback_to_e8: bool = False,
    pack_sha256: str = "sha256:" + "0" * 64,
    source_manifest_digest: str = "sha256:" + "0" * 64,
    model_id: str = "unknown",
    pack_id: str = "",
    use_metal: bool | Literal["auto"] | None = "auto",
    e8_fused_encode: bool = False,
    vector_space: str | None = None,
    include_sigma_u8: bool = False,
    rot_mode: int | None = None,
    quant_mode: int | None = None,
    clip_sigma: float | None = None,
    unbiased: bool | None = None,
    pca_dim: int | None = None,
    pca_rotation: PcaRotationMode = "auto",
    pca_sample_rows: int = 25000,
    ecsq_step_sigma: float = ECSQ_4B_DEFAULT_STEP_SIGMA,
    ecsq_deadzone_mult: float = ECSQ_4B_DEFAULT_DEADZONE_MULT,
) -> str:
    """Write a `.vpack v3` (`RFVP0001`, `schemaVersion = "3"`) container.

    Supports both `CompressedVPackIndex` codecs (`gw1b_fwht`, `pq4d_c16`, `e8_2b`, `l5_r4`,
    `e8q_c4`) and pure-CPU `OsqIndex` codecs (`osq_2b`, `osq_4b`, with optional `rotMode`,
    `quantMode`, and fused `pcaProjection`). `mode` is accepted as an alias for `codec` so
    `vpack_profile(...).write_kwargs` round-trips cleanly.

    Returns the `sha256:...` digest of the written `.vpack` file.
    """
    explicit_codec: VPackV3Codec | None = None
    if codec is not None and mode is not None:
        c_val = validate_v3_codec(codec)
        m_val = validate_v3_codec(mode)
        if c_val != m_val:
            raise ValueError(f"Conflicting codec={codec!r} and mode={mode!r}")
        explicit_codec = c_val
    elif mode is not None:
        explicit_codec = validate_v3_codec(mode)
    elif codec is not None:
        explicit_codec = validate_v3_codec(codec)
    eff_codec_arg: VPackV3Codec = DEFAULT_VPACK_CODEC if explicit_codec is None else explicit_codec

    if default_rerank_top_r is not None:
        default_rerank_top_r = _validate_positive_int(default_rerank_top_r, name="default_rerank_top_r")
    if rid_layout not in ("explicit", "identity"):
        raise ValueError(f"Unknown vpack RID layout {rid_layout!r}")
    if rid_layout == "identity" and rids_per_doc is not None:
        raise ValueError("The identity RID layout requires default sequential resource IDs")
    validate_vector_space(vector_space)
    eff_l5_am_arg = validate_l5_r4_alpha_mode(l5_alpha_mode)
    target = Path(out_path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)

    oidx: OsqIndex | None = None
    cidx: CompressedVPackIndex | None = None
    is_osq = isinstance(vectors, OsqIndex) or (
        not isinstance(vectors, CompressedVPackIndex) and eff_codec_arg in VALID_OSQ_CODECS
    )

    if is_osq:
        if doc_offsets is not None:
            raise ValueError("OSQ codecs support dense indexes only (doc_offsets not supported)")
        if e8_fused_encode:
            raise ValueError("e8_fused_encode applies only to e8_2b")
        if include_sigma_u8:
            raise ValueError("sigma_u8 is only supported for pq4d_c16")
        if rerank_precision not in (None, "fp16"):
            raise ValueError(f"OSQ codecs only support rerank_precision=None or 'fp16', got {rerank_precision!r}")
        if not include_rerank_fp16 and rerank_precision == "fp16":
            raise ValueError("Conflicting include_rerank_fp16=False and rerank_precision='fp16'")
        if isinstance(vectors, OsqIndex):
            oidx = vectors
            if explicit_codec is not None and explicit_codec != oidx.codec:
                raise ValueError(
                    f"write_vpack_v3 codec/mode ({explicit_codec!r}) disagrees with OsqIndex.codec ({oidx.codec!r})"
                )
            if rot_mode is not None and validate_rot_mode(rot_mode) != oidx.rot_mode:
                raise ValueError(
                    f"write_vpack_v3 rot_mode ({rot_mode!r}) disagrees with OsqIndex.rot_mode ({oidx.rot_mode!r})"
                )
            if quant_mode is not None and validate_quant_mode(quant_mode) != oidx.quant_mode:
                raise ValueError(
                    f"write_vpack_v3 quant_mode ({quant_mode!r}) disagrees with OsqIndex.quant_mode ({oidx.quant_mode!r})"
                )
            if pca_dim is not None and (not oidx.has_pca or int(pca_dim) != oidx.dim):
                raise ValueError(
                    f"write_vpack_v3 pca_dim ({pca_dim!r}) disagrees with pre-built OsqIndex "
                    f"(has_pca={oidx.has_pca}, dim={oidx.dim})"
                )
            if clip_sigma is not None:
                cs_arg = _validate_clip_sigma(clip_sigma)
                if not math.isclose(cs_arg, oidx.clip_sigma, rel_tol=1e-6, abs_tol=1e-6):
                    raise ValueError(
                        f"write_vpack_v3 clip_sigma ({cs_arg!r}) disagrees with OsqIndex.clip_sigma ({oidx.clip_sigma!r})"
                    )
            if unbiased is not None and bool(unbiased) != bool(oidx.unbiased):
                raise ValueError(
                    f"write_vpack_v3 unbiased ({unbiased!r}) disagrees with OsqIndex.unbiased ({oidx.unbiased!r})"
                )
            if rerank_precision == "fp16" and oidx.rerank_fp16 is None:
                raise ValueError("write_vpack_v3 rerank_precision='fp16' requires OsqIndex with rerank_fp16")
            oidx_vs = validate_vector_space(oidx.vector_space, dim=oidx.input_dim)
            arg_vs = validate_vector_space(vector_space, dim=oidx.input_dim) if vector_space is not None else None
            if arg_vs is not None and oidx_vs is not None and arg_vs != oidx_vs:
                raise ValueError(
                    f"write_vpack_v3 vector_space ({arg_vs!r}) disagrees with index.vector_space ({oidx_vs!r})"
                )
            eff_codec = oidx.codec
            eff_vector_space = arg_vs if arg_vs is not None else oidx_vs
        else:
            raw_codec = eff_codec_arg
            eff_qm = QUANT_MODE_OSQ_UNIFORM if quant_mode is None else validate_quant_mode(quant_mode)
            eff_unb = True if unbiased is None else bool(unbiased)
            oidx = OsqIndex.build(
                vectors,
                codec=raw_codec,  # type: ignore[arg-type]
                fwht_seed=fwht_seed,
                clip_sigma=clip_sigma,
                unbiased=eff_unb,
                include_rerank_fp16=bool(include_rerank_fp16),
                rot_mode=rot_mode,
                quant_mode=eff_qm,
                pca_dim=pca_dim,
                pca_rotation=pca_rotation,
                pca_sample_rows=pca_sample_rows,
                ecsq_step_sigma=ecsq_step_sigma,
                ecsq_deadzone_mult=ecsq_deadzone_mult,
                vector_space=vector_space,
            )
            eff_codec = oidx.codec
            eff_vector_space = oidx.vector_space
        n_vecs = oidx.num_vectors
        n_docs = oidx.num_docs
        dim = oidx.dim
        doc_offsets_i32_arr: np.ndarray | None = None
        rr_fp16_arr: np.ndarray | None = oidx.rerank_fp16
        packed_store = None
        eff_fwht_seed = oidx.fwht_seed
        eff_default_r = oidx.default_rerank_top_r
    elif isinstance(vectors, CompressedVPackIndex):
        if e8_fused_encode:
            raise ValueError("e8_fused_encode applies when building from vectors")
        if rot_mode is not None and validate_rot_mode(rot_mode) != ROT_MODE_FWHT128X2:
            raise ValueError(f"Non-OSQ codec {vectors.codec!r} requires rot_mode=0 (fwht128x2)")
        if quant_mode is not None and validate_quant_mode(quant_mode) != QUANT_MODE_OSQ_UNIFORM:
            raise ValueError(f"Non-OSQ codec {vectors.codec!r} requires quant_mode=0")
        if pca_dim is not None:
            raise ValueError(f"pca_dim is only supported for OSQ codecs, got {vectors.codec!r}")
        if clip_sigma is not None:
            raise ValueError(f"clip_sigma is only supported for OSQ codecs, got {vectors.codec!r}")
        cidx = vectors
        if explicit_codec is not None and explicit_codec != cidx.codec:
            raise ValueError(
                f"write_vpack_v3 codec/mode ({explicit_codec!r}) disagrees with CompressedVPackIndex.codec ({cidx.codec!r})"
            )
        if rerank_precision not in (None, "fp16", *PACKED_TYPES):
            raise ValueError(f"Unsupported rerank_precision {rerank_precision!r}")
        built_precision = cidx.packed_refinement.precision if cidx.packed_refinement is not None else "fp16"
        if rerank_precision is not None and rerank_precision != built_precision:
            raise ValueError("rerank_precision disagrees with the built index")

        eff_codec = cidx.codec
        if l5_compand_mode is not None:
            eff_l5_cm_arg = validate_l5_r4_compand_mode(l5_compand_mode)
            if eff_l5_cm_arg != cidx.l5_compand_mode:
                raise ValueError(
                    f"write_vpack_v3 l5_compand_mode ({eff_l5_cm_arg!r}) disagrees with "
                    f"index.l5_compand_mode ({cidx.l5_compand_mode!r})"
                )
        cidx_vs = validate_vector_space(cidx.vector_space, dim=cidx.dim)
        arg_vs = validate_vector_space(vector_space, dim=cidx.dim) if vector_space is not None else None
        if arg_vs is not None and cidx_vs is not None and arg_vs != cidx_vs:
            raise ValueError(
                f"write_vpack_v3 vector_space ({arg_vs!r}) disagrees with index.vector_space ({cidx_vs!r})"
            )
        eff_vector_space = arg_vs if arg_vs is not None else cidx_vs
        if include_sigma_u8 and cidx.sigma_u8 is None and eff_codec == "pq4d_c16":
            cidx.ensure_sigma_u8()
        n_vecs = cidx.num_vectors
        n_docs = cidx.num_docs
        dim = cidx.dim
        doc_offsets_i32_arr = cidx.doc_offsets_i32
        rr_fp16_arr = cidx.rerank_fp16
        packed_store = cidx.packed_refinement
        eff_fwht_seed = cidx.fwht_seed
        eff_default_r = cidx.default_rerank_top_r
    else:
        raw_codec = eff_codec_arg
        if rot_mode is not None and validate_rot_mode(rot_mode) != ROT_MODE_FWHT128X2:
            raise ValueError(f"Non-OSQ codec {raw_codec!r} requires rot_mode=0 (fwht128x2)")
        if quant_mode is not None and validate_quant_mode(quant_mode) != QUANT_MODE_OSQ_UNIFORM:
            raise ValueError(f"Non-OSQ codec {raw_codec!r} requires quant_mode=0")
        if pca_dim is not None:
            raise ValueError(f"pca_dim is only supported for OSQ codecs, got {raw_codec!r}")
        if clip_sigma is not None:
            raise ValueError(f"clip_sigma is only supported for OSQ codecs, got {raw_codec!r}")
        eff_l5_cm_arg = _resolve_l5_compand_mode_for_codec(raw_codec, l5_compand_mode)
        eff_codec = resolve_v3_codec(raw_codec, use_metal=use_metal, fallback_to_e8=fallback_to_e8)
        applied_l5_cm: L5R4CompandMode = eff_l5_cm_arg if eff_codec == "l5_r4" else "none"
        cidx = CompressedVPackIndex.build(
            vectors,
            codec=eff_codec,
            doc_offsets=doc_offsets,
            fwht_seed=fwht_seed,
            include_rerank_fp16=include_rerank_fp16,
            rerank_precision=rerank_precision,
            pq_iters=pq_iters,
            l5_encoder=l5_encoder,
            l5_compand_mode=applied_l5_cm,
            l5_alpha_mode=eff_l5_am_arg,
            fallback_to_e8=False,
            use_metal=use_metal,
            e8_fused_encode=e8_fused_encode,
            vector_space=vector_space,
            include_sigma_u8=include_sigma_u8,
        )
        eff_vector_space = cidx.vector_space
        n_vecs = cidx.num_vectors
        n_docs = cidx.num_docs
        dim = cidx.dim
        doc_offsets_i32_arr = cidx.doc_offsets_i32
        rr_fp16_arr = cidx.rerank_fp16
        packed_store = cidx.packed_refinement
        eff_fwht_seed = cidx.fwht_seed
        eff_default_r = cidx.default_rerank_top_r

    if rids_per_doc is None:
        if n_docs > _MISSING_VIDX:
            raise ValueError("Default document RIDs exceed the v3 uint32 range")
        rid_offsets = np.arange(n_docs + 1, dtype=np.uint32)
        rids_u32 = rid_offsets[:-1]
        max_rid = max(n_docs - 1, 0)
        if n_docs == 0:
            rid_to_vidx = np.array([_MISSING_VIDX], dtype=np.uint32)
        elif doc_offsets_i32_arr is None:
            rid_to_vidx = None if rid_layout == "identity" else rids_u32
        else:
            offsets = doc_offsets_i32_arr
            empty = offsets[1:] == offsets[:-1]
            if rid_layout == "identity" and not np.any(empty):
                # Every primary vector is already the first offset of its document.
                rid_to_vidx = None
            else:
                rid_to_vidx = offsets[:-1].astype(np.uint32)
                rid_to_vidx[empty] = _MISSING_VIDX
    else:
        if len(rids_per_doc) != n_docs:
            raise ValueError(f"len(rids_per_doc)={len(rids_per_doc)} != n_docs={n_docs}")
        norm_rids = []
        for entry in rids_per_doc:
            if isinstance(entry, (int, np.integer)) and not isinstance(entry, bool):
                norm_rids.append((int(entry),))
            else:
                norm_rids.append(tuple(int(r) for r in entry))  # type: ignore[union-attr]

        rid_offsets = np.zeros(n_docs + 1, dtype=np.uint32)
        flat_rids: list[int] = []
        max_rid = 0
        for i, rids in enumerate(norm_rids):
            for r in rids:
                if r < 0 or r >= _MISSING_VIDX:
                    raise ValueError(f"rid must be in [0, {_MISSING_VIDX - 1}], got {r}")
                flat_rids.append(r)
                if r > max_rid:
                    max_rid = r
            rid_offsets[i + 1] = len(flat_rids)

        rids_u32 = np.asarray(flat_rids, dtype=np.uint32)
        rid_to_vidx = np.full(max_rid + 1, _MISSING_VIDX, dtype=np.uint32)
        for d_idx, rids in enumerate(norm_rids):
            if doc_offsets_i32_arr is not None:
                j0, j1 = int(doc_offsets_i32_arr[d_idx]), int(doc_offsets_i32_arr[d_idx + 1])
                primary = j0 if j1 > j0 else _MISSING_VIDX
            else:
                primary = d_idx
            for r in rids:
                if rid_to_vidx[r] == _MISSING_VIDX:
                    rid_to_vidx[r] = primary

    sections: dict[str, tuple[memoryview, ...]] = {}

    def add_array(name: str, array: np.ndarray, dtype: Any) -> None:
        # Flatten before casting so empty multidimensional arrays also work.
        buf = np.ascontiguousarray(array, dtype=dtype).reshape(-1)
        sections[name] = (memoryview(buf).cast("B"),)

    if oidx is not None:
        add_array("mu_f32", oidx.mu_f32, np.float32)
        add_array("codes", oidx.codes_packed, np.uint8)
        add_array("scale_bias_f16", oidx.scale_bias_f16, np.float16)
        if oidx.has_pca:
            assert oidx.pca_mean_f32 is not None and oidx.pca_proj_f16 is not None
            add_array("pca_mean_f32", oidx.pca_mean_f32, np.float32)
            add_array("pca_proj_f16", oidx.pca_proj_f16, np.float16)
    else:
        assert cidx is not None
        add_array("mu_f32", cidx.mu_f32, np.float32)
        add_array("codes_u32", cidx.codes_u32, np.uint32)
        if eff_codec == "gw1b_fwht":
            assert cidx.norms_f16 is not None
            add_array("norms_f16", cidx.norms_f16, np.float16)
        elif eff_codec == "pq4d_c16":
            assert cidx.codebook_f32 is not None
            add_array("codebook_f32", cidx.codebook_f32, np.float32)
            if cidx.scale_bias_f16 is not None:
                add_array("scale_bias_f16", cidx.scale_bias_f16, np.float16)
        else:
            assert cidx.scale_bias_f16 is not None
            add_array("scale_bias_f16", cidx.scale_bias_f16, np.float16)
        if cidx.doc_offsets_i32 is not None:
            add_array("doc_offsets_i32", cidx.doc_offsets_i32, np.int32)
        if cidx.sigma_u8 is not None:
            add_array("sigma_u8", cidx.sigma_u8, np.uint8)

    sidecar_name: str | None = None
    sidecar_sha256: str | None = None
    has_inline_rerank = False
    if include_rerank_fp16 and rr_fp16_arr is not None:
        add_array("rerank_f16", rr_fp16_arr, np.float16)
        if rerank_sidecar:
            sidecar_name = f"{target.stem}.rerank.f16"
            sidecar_path = target.parent / sidecar_name
            sc_tmp = _mk_tmp_path(target.parent, f".{sidecar_name}.")
            try:
                with sc_tmp.open("wb") as f:
                    f.writelines(sections.pop("rerank_f16"))
                sidecar_sha256 = _sha256_file(sc_tmp)
                os.replace(sc_tmp, sidecar_path)
            except BaseException:
                sc_tmp.unlink(missing_ok=True)
                raise
        else:
            has_inline_rerank = True

    packed_digest: str | None = None
    if packed_store is not None and (include_rerank_fp16 or rerank_precision in PACKED_TYPES):
        parts = packed_store.payload_parts()
        if rerank_sidecar:
            # A content-addressed sibling keeps the previous index readable until replacement.
            sc_tmp = _mk_tmp_path(target.parent, f".{target.name}.")
            try:
                with sc_tmp.open("wb") as f:
                    f.writelines(parts)
                packed_digest = _sha256_file(sc_tmp)
                sidecar_name = f"{target.stem}.{packed_digest[7:]}.{packed_store.suffix}"
                os.replace(sc_tmp, target.parent / sidecar_name)
            finally:
                sc_tmp.unlink(missing_ok=True)
            sidecar_sha256 = packed_digest
        else:
            sections[packed_store.section] = parts
            digest = hashlib.sha256()
            for part in parts:
                digest.update(part)
            packed_digest = "sha256:" + digest.hexdigest()

    add_array("rid_offsets_u32", rid_offsets, np.uint32)
    if rid_layout == "explicit":
        add_array("rids_u32", rids_u32, np.uint32)
    if rid_to_vidx is not None:
        add_array("rid_to_vidx_u32", rid_to_vidx, np.uint32)

    base_header: dict[str, Any] = {
        "recordType": "AtlasSemanticSidecar",
        "schemaVersion": VPACK_V3_SCHEMA_VERSION,
        "packId": pack_id,
        "packSha256": pack_sha256,
        "sourceManifestDigest": source_manifest_digest,
        "modelId": model_id,
        "mode": eff_codec,
        "codec": eff_codec,
        "dimensions": int(dim),
        "uniqueVectorCount": int(n_vecs),
        "docCount": int(n_docs),
        "multiVector": bool(doc_offsets_i32_arr is not None),
        "mappedResourceCount": int(rids_u32.size),
        "maxRid": int(max_rid),
        "nClusters": 0,
        "fwhtSeed": int(eff_fwht_seed),
        "defaultRerankTopR": default_rerank_top_r or int(eff_default_r),
        "hasRerankFp16": bool(has_inline_rerank),
        "rerankSidecar": sidecar_name,
        "rerankSidecarSha256": sidecar_sha256,
        "builtAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sections": {},
    }
    if oidx is not None:
        base_header["rotMode"] = int(oidx.rot_mode)
        base_header["quantMode"] = int(oidx.quant_mode)
        base_header["clipSigma"] = float(oidx.clip_sigma)
        base_header["unbiased"] = bool(oidx.unbiased)
        base_header["osqCodeLayout"] = oidx.osq_code_layout
        if oidx.has_pca:
            base_header["pcaProjection"] = {
                "inputDim": int(oidx.input_dim),
                "outputDim": int(oidx.dim),
                "meanSection": "pca_mean_f32",
                "matrixSection": "pca_proj_f16",
                "fullNormBiasIncluded": True,
            }
    if rid_layout == "identity":
        base_header["ridLayout"] = "identity"
    if packed_digest is not None:
        assert packed_store is not None
        base_header["rerankPrecision"] = packed_store.precision
        base_header[packed_store.digest_key] = packed_digest
    if eff_vector_space is not None:
        base_header["vectorSpace"] = eff_vector_space
    if cidx is not None and eff_codec == "l5_r4" and cidx.l5_compand_mode != "none":
        base_header["l5CompandMode"] = cidx.l5_compand_mode
    if cidx is not None and cidx.sigma_u8 is not None:
        base_header["sigmaScale"] = float(cidx.sigma_scale)

    sec_meta: dict[str, dict[str, int]] = {}
    section_sizes = {name: sum(map(len, parts)) for name, parts in sections.items()}
    header_bytes = b""
    for _ in range(8):
        cand = dict(base_header, sections=sec_meta)
        header_bytes = json.dumps(cand, sort_keys=True, separators=(",", ":")).encode("utf-8")
        cursor = _align64(len(VPACK_MAGIC) + 8 + len(header_bytes))
        new_meta: dict[str, dict[str, int]] = {}
        for name, size in section_sizes.items():
            off = _align64(cursor)
            new_meta[name] = {"offset": off, "nbytes": size}
            cursor = off + size
        if new_meta == sec_meta:
            break
        sec_meta = new_meta
    else:
        raise RuntimeError(
            "vpack v3 header layout failed to converge to a stable offset fixpoint within 8 iterations"
        )

    tmp_path = _mk_tmp_path(target.parent, f".{target.name}.")
    try:
        with tmp_path.open("wb") as handle:
            handle.write(VPACK_MAGIC)
            handle.write(struct.pack("<Q", len(header_bytes)))
            handle.write(header_bytes)
            for name, parts in sections.items():
                pad = sec_meta[name]["offset"] - handle.tell()
                if pad > 0:
                    handle.write(b"\x00" * pad)
                handle.writelines(parts)
        file_digest = _sha256_file(tmp_path)
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    return file_digest


class VPackV3MmapHandle:
    """Zero-copy `mmap` handle for a `.vpack v3` container + optional FP16 rerank sidecar."""

    def __init__(
        self,
        *,
        path: Path,
        header: dict[str, Any],
        index: CompressedVPackIndex | OsqIndex,
        rid_offsets_u32: np.ndarray,
        rids_u32: np.ndarray,
        rid_to_vidx_u32: np.ndarray,
        mm: mmap.mmap,
        file_obj: Any,
        rerank_mm: mmap.mmap | None = None,
        rerank_file: Any | None = None,
    ) -> None:
        self.path = path
        self.header = header
        self.index = index
        self.vector_space: str | None = index.vector_space
        self.l5_compand_mode: L5R4CompandMode = getattr(index, "l5_compand_mode", "none")
        self.rid_offsets_u32 = rid_offsets_u32
        self.rids_u32 = rids_u32
        self.rid_to_vidx_u32 = rid_to_vidx_u32
        self._mm: mmap.mmap | None = mm
        self._file: Any | None = file_obj
        self._rerank_mm: mmap.mmap | None = rerank_mm
        self._rerank_file: Any | None = rerank_file
        self._closed = False

    def close(self) -> None:
        """Release views and close mappings/files; idempotent, and safe to retry after an interrupt.

        The handles stay owned until they are closed: if ``release_views`` is interrupted, the
        mappings it still pins are unmapped by the retry instead of staying open for the handle's life.
        """
        self._closed = True
        self.rid_offsets_u32 = None  # type: ignore[assignment]
        self.rids_u32 = None  # type: ignore[assignment]
        self.rid_to_vidx_u32 = None  # type: ignore[assignment]
        try:
            if self.index is not None:
                self.index.release_views()
        finally:
            close_handles(self._rerank_mm, self._rerank_file, self._mm, self._file)
        self._rerank_mm = self._rerank_file = self._mm = self._file = None

    def __enter__(self) -> VPackV3MmapHandle:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def score_dense(self, *args: Any, **kwargs: Any) -> np.ndarray:
        return self.index.score_dense(*args, **kwargs)

    def score_maxsim(self, *args: Any, **kwargs: Any) -> np.ndarray:
        if isinstance(self.index, OsqIndex):
            raise ValueError(f"OSQ codec {self.index.codec!r} supports dense search only (MaxSim not supported)")
        return self.index.score_maxsim(*args, **kwargs)

    def score_dc_maxsim(self, *args: Any, **kwargs: Any) -> np.ndarray:
        if self._closed:
            raise ValueError("VPackV3MmapHandle is closed")
        if isinstance(self.index, OsqIndex):
            raise ValueError(f"OSQ codec {self.index.codec!r} supports dense search only (DC-MaxSim not supported)")
        return self.index.score_dc_maxsim(*args, **kwargs)

    def search_dense(self, *args: Any, **kwargs: Any) -> tuple[np.ndarray, np.ndarray]:
        return self.index.search_dense(*args, **kwargs)

    def search_maxsim(self, *args: Any, **kwargs: Any) -> tuple[np.ndarray, np.ndarray]:
        if isinstance(self.index, OsqIndex):
            raise ValueError(f"OSQ codec {self.index.codec!r} supports dense search only (MaxSim not supported)")
        return self.index.search_maxsim(*args, **kwargs)

    def search_dc_maxsim(self, *args: Any, **kwargs: Any) -> tuple[np.ndarray, np.ndarray]:
        if self._closed:
            raise ValueError("VPackV3MmapHandle is closed")
        if isinstance(self.index, OsqIndex):
            raise ValueError(f"OSQ codec {self.index.codec!r} supports dense search only (DC-MaxSim not supported)")
        return self.index.search_dc_maxsim(*args, **kwargs)

    def open_disk_rerank_store(
        self,
        *,
        mode: DiskRerankMode = "nocache_pread",
        cpu_backend: CpuBackendMode = "auto",
    ) -> AdaptiveDiskRerankStore:
        """Open an ``AdaptiveDiskRerankStore`` backed by this container's FP16 rerank sidecar or inline section."""
        if self._closed:
            raise ValueError("VPackV3MmapHandle is closed")
        secs = self.header.get("sections", {})
        rr_dim = self.index.input_dim if isinstance(self.index, OsqIndex) else self.index.dim
        if isinstance(secs, dict) and ("rerank_f16" in secs or "rerank_fp16" in secs):
            rr_sec = "rerank_f16" if "rerank_f16" in secs else "rerank_fp16"
            return AdaptiveDiskRerankStore(
                self.path,
                dim=rr_dim,
                num_vectors=self.index.num_vectors,
                data_offset=int(secs[rr_sec]["offset"]),
                mode=mode,
                cpu_backend=cpu_backend,
            )
        sidecar = self.header.get("rerankSidecar")
        if self.header.get("rerankPrecision") is None and isinstance(sidecar, str) and sidecar.strip():
            sc_clean = Path(sidecar).name
            if sc_clean != sidecar:
                raise ValueError(f"Invalid rerankSidecar filename {sidecar!r}")
            return AdaptiveDiskRerankStore(
                self.path.parent / sc_clean,
                dim=rr_dim,
                num_vectors=self.index.num_vectors,
                data_offset=0,
                mode=mode,
                cpu_backend=cpu_backend,
            )
        raise ValueError("This .vpack v3 container has no FP16 rerank section or sidecar")


def _unwrap_vpack_index(index: CompressedVPackIndex | VPackV3MmapHandle) -> CompressedVPackIndex:
    if isinstance(index, VPackV3MmapHandle):
        if index._closed:
            raise ValueError("VPackV3MmapHandle is closed")
        if isinstance(index.index, OsqIndex):
            raise ValueError(
                f"DC-MaxSim requires a CompressedVPackIndex multi-vector codec, got OsqIndex ({index.index.codec!r})"
            )
        return index.index
    if isinstance(index, OsqIndex):
        raise ValueError(
            f"DC-MaxSim requires a CompressedVPackIndex multi-vector codec, got OsqIndex ({index.codec!r})"
        )
    if isinstance(index, CompressedVPackIndex):
        return index
    raise TypeError(
        f"Expected CompressedVPackIndex or VPackV3MmapHandle, got {type(index).__name__}"
    )


def score_dc_maxsim(
    index: CompressedVPackIndex | VPackV3MmapHandle,
    q_pos: np.ndarray,
    q_neg: np.ndarray | None = None,
    *,
    neg_weight: float = 1.0,
    neg_agg: DCNegAgg = "sum",
    doc_offsets: np.ndarray | Sequence[int] | None = None,
    use_metal: bool | Literal["auto"] | None = "auto",
    query_bits: int | None = None,
    query_vector_space: str | None = None,
    fastscan: bool = True,
    fastscan_polish_top_r: int = 64,
    allow_ids: Sequence[int] | set[int] | frozenset[int] | np.ndarray | None = None,
    allow_mask: np.ndarray | None = None,
    allow_bitset: np.ndarray | None = None,
) -> np.ndarray:
    """Compute exact Difference-of-Convex `DC-MaxSim` scores on a `.vpack v3` index or mmap handle."""
    return _unwrap_vpack_index(index).score_dc_maxsim(
        q_pos,
        q_neg,
        neg_weight=neg_weight,
        neg_agg=neg_agg,
        doc_offsets=doc_offsets,
        use_metal=use_metal,
        query_bits=query_bits,
        query_vector_space=query_vector_space,
        fastscan=fastscan,
        fastscan_polish_top_r=fastscan_polish_top_r,
        allow_ids=allow_ids,
        allow_mask=allow_mask,
        allow_bitset=allow_bitset,
    )


def search_dc_maxsim(
    index: CompressedVPackIndex | VPackV3MmapHandle,
    q_pos: np.ndarray,
    q_neg: np.ndarray | None = None,
    k: int | None = None,
    *,
    top_k: int | None = None,
    neg_weight: float = 1.0,
    neg_agg: DCNegAgg = "sum",
    doc_offsets: np.ndarray | Sequence[int] | None = None,
    rerank_top_r: int | None = None,
    rerank_fp16: np.ndarray | None = None,
    use_metal: bool | Literal["auto"] | None = "auto",
    query_bits: int | None = None,
    query_vector_space: str | None = None,
    allow_ids: Sequence[int] | set[int] | frozenset[int] | np.ndarray | None = None,
    allow_mask: np.ndarray | None = None,
    allow_bitset: np.ndarray | None = None,
    prune_mode: VPackPruneMode = "none",
    siftmax_t_sigma: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Search a `.vpack v3` index or mmap handle with exact `DC-MaxSim` negation."""
    return _unwrap_vpack_index(index).search_dc_maxsim(
        q_pos,
        q_neg,
        k=k,
        top_k=top_k,
        neg_weight=neg_weight,
        neg_agg=neg_agg,
        doc_offsets=doc_offsets,
        rerank_top_r=rerank_top_r,
        rerank_fp16=rerank_fp16,
        use_metal=use_metal,
        query_bits=query_bits,
        query_vector_space=query_vector_space,
        allow_ids=allow_ids,
        allow_mask=allow_mask,
        allow_bitset=allow_bitset,
        prune_mode=prune_mode,
        siftmax_t_sigma=siftmax_t_sigma,
    )


def open_vpack_v3(
    vpack_path: Path | str,
    *,
    trusted_sidecar_digest: str | None = None,
    load_rerank_sidecar: bool = True,
    madvise: bool = True,
    willneed: bool = False,
) -> VPackV3MmapHandle:
    """Open a `.vpack v3` container with strict bounds/alignment validation and zero-copy `mmap`."""
    raw_path = Path(vpack_path).expanduser()
    if raw_path.is_symlink():
        raise ValueError(f"vpack path must not be a symlink: {vpack_path}")
    try:
        resolved = raw_path.resolve(strict=True)
    except OSError as exc:
        raise ValueError(f"vpack file not found: {vpack_path}") from exc
    if not resolved.is_file():
        raise ValueError(f"vpack path is not a regular file: {resolved}")

    if trusted_sidecar_digest is not None:
        if not isinstance(trusted_sidecar_digest, str) or not trusted_sidecar_digest.strip():
            raise ValueError("`trusted_sidecar_digest` must be a non-empty string when provided")
        norm_digest = trusted_sidecar_digest.strip().lower()
        if not norm_digest.startswith("sha256:"):
            norm_digest = f"sha256:{norm_digest}"
        actual = _sha256_file(resolved)
        if actual != norm_digest:
            raise ValueError(
                f"vpack digest mismatch for {resolved}: expected {norm_digest}, got {actual}"
            )

    try:
        file_obj = resolved.open("rb")
    except OSError as exc:
        raise ValueError(f"Unable to open vpack file {resolved}: {exc}") from exc

    mm: mmap.mmap | None = None
    rerank_file: Any | None = None
    rerank_mm: mmap.mmap | None = None
    rid_offsets_u32: np.ndarray | None = None
    rids_u32: np.ndarray | None = None
    rid_to_vidx_u32: np.ndarray | None = None
    mu_view: np.ndarray | None = None
    codes_view: np.ndarray | None = None
    norms_view: np.ndarray | None = None
    cb_view: np.ndarray | None = None
    sb_view: np.ndarray | None = None
    doc_offs_view: np.ndarray | None = None
    rerank_view: np.ndarray | None = None
    packed_view: _vpack_packed10.Packed10 | None = None
    sigma_view: np.ndarray | None = None
    pca_mean_view: np.ndarray | None = None
    pca_proj_view: np.ndarray | None = None
    cidx: CompressedVPackIndex | OsqIndex | None = None

    try:
        file_size = resolved.stat().st_size
        min_prefix = len(VPACK_MAGIC) + 8
        if file_size < min_prefix:
            raise ValueError(f"vpack file is empty or truncated ({file_size} bytes): {resolved}")
        mm = mmap.mmap(file_obj.fileno(), 0, access=mmap.ACCESS_READ)
        if madvise:
            hints = ("MADV_SEQUENTIAL", "MADV_WILLNEED") if willneed else ("MADV_SEQUENTIAL",)
            _safe_madvise(mm, hints)
        mm_len = len(mm)
        if mm_len < min_prefix or mm[: len(VPACK_MAGIC)] != VPACK_MAGIC:
            raise ValueError(f"Invalid vpack magic header in {resolved}")

        header_len = struct.unpack("<Q", mm[len(VPACK_MAGIC) : min_prefix])[0]
        h_start = min_prefix
        h_end = h_start + header_len
        if header_len == 0 or h_end > mm_len:
            raise ValueError(f"Truncated or invalid vpack header length ({header_len}) in {resolved}")

        try:
            header = json.loads(mm[h_start:h_end].decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Malformed vpack JSON header in {resolved}: {exc}") from exc
        if not isinstance(header, dict):
            raise ValueError(f"vpack JSON header must be an object in {resolved}")

        schema_version = header.get("schemaVersion")
        if schema_version != VPACK_V3_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported vpack v3 schemaVersion {schema_version!r} "
                f"(expected {VPACK_V3_SCHEMA_VERSION!r}) in {resolved}"
            )

        codec_raw = header.get("codec") or header.get("mode")
        if not isinstance(codec_raw, str) or codec_raw not in VALID_VPACK_V3_CODECS:
            raise ValueError(f"Unsupported vpack v3 codec {codec_raw!r} in {resolved}")
        codec = validate_v3_codec(codec_raw)
        is_osq = codec in VALID_OSQ_CODECS
        if "e8q_c4" in (header.get("codec"), header.get("mode")) and any(
            name in header and header[name] != "e8q_c4" for name in ("codec", "mode")
        ):
            raise ValueError("Inconsistent e8q_c4 codec and mode in vpack header")
        if is_osq and any(name in header and header[name] != codec for name in ("codec", "mode")):
            raise ValueError(f"Inconsistent {codec} codec and mode in vpack header")

        def _req_int(key: str, *, min_val: int = 0) -> int:
            val = header.get(key)
            if isinstance(val, bool) or not isinstance(val, int) or val < min_val:
                raise ValueError(
                    f"Invalid vpack v3 header field {key!r}: expected int >= {min_val}, got {val!r}"
                )
            return val

        rot_mode = validate_rot_mode(header.get("rotMode", ROT_MODE_FWHT128X2))
        quant_mode = validate_quant_mode(header.get("quantMode", QUANT_MODE_OSQ_UNIFORM))

        pca_obj = header.get("pcaProjection")
        has_pca = False
        pca_input_dim = 0
        pca_mean_sec = "pca_mean_f32"
        pca_mat_sec = "pca_proj_f16"
        if pca_obj is not None:
            if not is_osq:
                raise ValueError(f"pcaProjection is only supported for OSQ codecs, got {codec!r}")
            if not isinstance(pca_obj, dict):
                raise ValueError(f"Invalid vpack v3 header field 'pcaProjection': expected object, got {pca_obj!r}")
            raw_in_d = pca_obj.get("inputDim")
            raw_out_d = pca_obj.get("outputDim")
            if isinstance(raw_in_d, bool) or not isinstance(raw_in_d, int) or raw_in_d <= 0:
                raise ValueError(f"Invalid pcaProjection.inputDim: {raw_in_d!r}")
            if isinstance(raw_out_d, bool) or not isinstance(raw_out_d, int) or raw_out_d <= 0:
                raise ValueError(f"Invalid pcaProjection.outputDim: {raw_out_d!r}")
            if raw_out_d > raw_in_d:
                raise ValueError(f"pcaProjection.outputDim ({raw_out_d}) > inputDim ({raw_in_d})")
            raw_m_sec = pca_obj.get("meanSection")
            raw_w_sec = pca_obj.get("matrixSection")
            if not isinstance(raw_m_sec, str) or not raw_m_sec.strip():
                raise ValueError(f"Invalid pcaProjection.meanSection: {raw_m_sec!r}")
            if not isinstance(raw_w_sec, str) or not raw_w_sec.strip():
                raise ValueError(f"Invalid pcaProjection.matrixSection: {raw_w_sec!r}")
            if pca_obj.get("fullNormBiasIncluded") is not True:
                raise ValueError("pcaProjection.fullNormBiasIncluded must be True")
            pca_input_dim = raw_in_d
            pca_mean_sec = raw_m_sec
            pca_mat_sec = raw_w_sec
            has_pca = True

        if not is_osq:
            if rot_mode != ROT_MODE_FWHT128X2:
                raise ValueError(f"Non-OSQ codec {codec!r} requires rotMode=0, got {rot_mode}")
            if quant_mode != QUANT_MODE_OSQ_UNIFORM:
                raise ValueError(f"Non-OSQ codec {codec!r} requires quantMode=0, got {quant_mode}")
        else:
            if codec == "osq_2b" and quant_mode != QUANT_MODE_OSQ_UNIFORM:
                raise ValueError(f"osq_2b requires quantMode=0, got {quant_mode}")
            if rot_mode == ROT_MODE_FUSED_PCA_ROT and not has_pca:
                raise ValueError("rotMode=4 (fused_pca_rot) requires pcaProjection header")

        min_dim = 128 if rot_mode == ROT_MODE_FWHT128X2 else 32
        dim = validate_v3_dim(_req_int("dimensions", min_val=min_dim), rot_mode=rot_mode, has_pca=has_pca)
        if has_pca and int(pca_obj["outputDim"]) != dim:
            raise ValueError(f"pcaProjection.outputDim ({pca_obj['outputDim']}) != dimensions ({dim})")
        rr_dim = pca_input_dim if has_pca else dim

        n_vecs = _req_int("uniqueVectorCount", min_val=0)
        n_docs = _req_int("docCount", min_val=0) if "docCount" in header else n_vecs
        if (codec == "e8q_c4" or is_osq) and (header.get("multiVector", False) is not False or n_docs != n_vecs):
            raise ValueError(f"{codec} requires one vector per document")
        mapped_count = _req_int("mappedResourceCount", min_val=0)
        max_rid = _req_int("maxRid", min_val=0)
        n_clusters = _req_int("nClusters", min_val=0) if "nClusters" in header else 0
        if n_clusters != 0:
            raise ValueError(
                f"Unsupported vpack v3 header field 'nClusters'={n_clusters}: "
                f"vpack v3 requires nClusters == 0 (multi-chart containers require a future schema version) "
                f"in {resolved}"
            )
        fwht_seed = _req_int("fwhtSeed", min_val=0) if "fwhtSeed" in header else DEFAULT_FWHT_SEED
        if "vectorSpace" in header:
            raw_vs = header["vectorSpace"]
            if raw_vs is None:
                raise ValueError(
                    f"Invalid vpack v3 header field 'vectorSpace': must be a non-empty string "
                    f"when present (omit for untagged default), got None in {resolved}"
                )
            vector_space = validate_vector_space(raw_vs, dim=rr_dim)
        else:
            vector_space = None

        osq_clip_sigma = OSQ_2B_DEFAULT_CLIP_SIGMA if codec == "osq_2b" else OSQ_4B_DEFAULT_CLIP_SIGMA
        osq_unbiased = True
        if is_osq:
            expected_layout = "fastscan_32" if codec == "osq_2b" else "nibble_packed"
            raw_layout = header.get("osqCodeLayout")
            if raw_layout != expected_layout:
                raise ValueError(
                    f"Invalid vpack v3 header field 'osqCodeLayout' for {codec}: "
                    f"expected {expected_layout!r}, got {raw_layout!r}"
                )
            if "clipSigma" in header:
                osq_clip_sigma = _validate_clip_sigma(header["clipSigma"])
            if "unbiased" in header:
                if not isinstance(header["unbiased"], bool):
                    raise ValueError(f"Invalid vpack v3 header field 'unbiased': expected bool, got {header['unbiased']!r}")
                osq_unbiased = header["unbiased"]

        if "l5CompandMode" in header:
            raw_cm = header["l5CompandMode"]
            if not isinstance(raw_cm, str) or raw_cm not in VALID_L5_R4_COMPAND_MODES:
                raise ValueError(
                    f"Invalid vpack v3 header field 'l5CompandMode': expected one of "
                    f"{sorted(VALID_L5_R4_COMPAND_MODES)}, got {raw_cm!r} in {resolved}"
                )
            l5_compand_mode = validate_l5_r4_compand_mode(raw_cm)
            if codec != "l5_r4" and l5_compand_mode != "none":
                raise ValueError(
                    f"Invalid vpack v3 header field 'l5CompandMode'={l5_compand_mode!r} "
                    f"for non-l5_r4 codec {codec!r} in {resolved}"
                )
        else:
            l5_compand_mode = "none"

        secs = header.get("sections")
        if not isinstance(secs, dict):
            raise ValueError(f"vpack v3 header 'sections' must be a mapping in {resolved}")

        checked_sections: set[str] = set()
        section_intervals: list[tuple[int, int, str]] = []

        def _validate_section_meta(
            name: str,
            meta: Any,
            *,
            expected_bytes: int = 0,
            align: int = 1,
        ) -> tuple[int, int]:
            if not isinstance(meta, dict):
                raise ValueError(f"vpack v3 missing or invalid section {name!r} in {resolved}")
            offset = meta.get("offset")
            nbytes = meta.get("nbytes")
            if (
                isinstance(offset, bool)
                or not isinstance(offset, int)
                or isinstance(nbytes, bool)
                or not isinstance(nbytes, int)
            ):
                raise ValueError(f"vpack v3 section {name!r} offset/nbytes must be integers")
            if offset < h_end:
                raise ValueError(
                    f"vpack v3 section {name!r} bounds invalid: overlaps header "
                    f"(offset={offset}, header_end={h_end}, nbytes={nbytes}, file_size={mm_len})"
                )
            if (
                nbytes < expected_bytes
                or offset + expected_bytes > mm_len
                or offset + nbytes > mm_len
            ):
                raise ValueError(
                    f"vpack v3 section {name!r} bounds invalid "
                    f"(offset={offset}, nbytes={nbytes}, expected={expected_bytes}, file_size={mm_len})"
                )
            if align > 1 and offset % align != 0:
                raise ValueError(
                    f"vpack v3 section {name!r} offset {offset} is not {align}-byte aligned"
                )
            return offset, nbytes

        def _checked_section(name: str, expected_bytes: int, *, align: int = 1) -> int:
            offset, nbytes = _validate_section_meta(
                name, secs.get(name), expected_bytes=expected_bytes, align=align
            )
            checked_sections.add(name)
            if nbytes > 0:
                section_intervals.append((offset, offset + nbytes, name))
            return offset

        # Validate ALL section bounds and alignments BEFORE creating any np.frombuffer views!
        off_mu = _checked_section("mu_f32", dim * 4, align=4)
        off_rid_offsets = _checked_section("rid_offsets_u32", (n_docs + 1) * 4, align=4)
        rid_layout = header.get("ridLayout", "explicit")
        if rid_layout not in ("identity", "explicit"):
            raise ValueError(f"Unknown vpack RID layout {rid_layout!r}")
        has_spans = "doc_offsets_i32" in secs
        dense_identity = rid_layout == "identity" and n_docs > 0 and not has_spans
        if rid_layout == "identity":
            if (
                mapped_count != n_docs
                or max_rid != max(n_docs - 1, 0)
                or header.get("multiVector") is not has_spans
                or (not has_spans and n_docs != n_vecs)
            ):
                raise ValueError("Inconsistent identity RID counts or document layout")
            if "rids_u32" in secs or (dense_identity and "rid_to_vidx_u32" in secs):
                raise ValueError("Identity RID layout declares redundant RID sections")
            off_rids = off_rid_offsets
        else:
            off_rids = _checked_section("rids_u32", mapped_count * 4, align=4)

        off_codes: int
        off_norms: int | None = None
        off_cb: int | None = None
        off_sb: int | None = None
        off_pca_mean: int | None = None
        off_pca_proj: int | None = None
        code_words = 0
        osq_code_bytes = 0
        if is_osq:
            if codec == "osq_2b":
                osq_code_bytes = ((n_vecs + 31) // 32) * (dim // 4) * 32
            else:
                osq_code_bytes = n_vecs * (dim // 2)
            off_codes = _checked_section("codes", osq_code_bytes, align=1)
            if secs["codes"]["nbytes"] != osq_code_bytes:
                raise ValueError(
                    f"vpack v3 section 'codes' length {secs['codes']['nbytes']} != expected {osq_code_bytes}"
                )
            off_sb = _checked_section("scale_bias_f16", n_vecs * 2 * 2, align=2)
            if secs["scale_bias_f16"]["nbytes"] != n_vecs * 4:
                raise ValueError(
                    f"vpack v3 section 'scale_bias_f16' length {secs['scale_bias_f16']['nbytes']} != {n_vecs * 4}"
                )
            if has_pca:
                off_pca_mean = _checked_section(pca_mean_sec, pca_input_dim * 4, align=4)
                if secs[pca_mean_sec]["nbytes"] != pca_input_dim * 4:
                    raise ValueError(f"vpack v3 section {pca_mean_sec!r} length mismatch")
                off_pca_proj = _checked_section(pca_mat_sec, pca_input_dim * dim * 2, align=2)
                if secs[pca_mat_sec]["nbytes"] != pca_input_dim * dim * 2:
                    raise ValueError(f"vpack v3 section {pca_mat_sec!r} length mismatch")
        elif codec == "gw1b_fwht":
            code_words = dim // 32
            off_codes = _checked_section("codes_u32", n_vecs * code_words * 4, align=4)
            off_norms = _checked_section("norms_f16", n_vecs * 2, align=2)
        elif codec == "pq4d_c16":
            code_words = dim // 32
            off_codes = _checked_section("codes_u32", n_vecs * code_words * 4, align=4)
            off_cb = _checked_section("codebook_f32", 16 * 4 * 4, align=4)
            if "scale_bias_f16" in secs:
                off_sb = _checked_section("scale_bias_f16", n_vecs * 2 * 2, align=2)
        elif codec == "l5_r4":
            code_words = l5_r4_words_per_vec(dim)
            off_codes = _checked_section("codes_u32", n_vecs * code_words * 4, align=4)
            off_sb = _checked_section("scale_bias_f16", n_vecs * 2 * 2, align=2)
        else:
            code_words = dim // (64 if codec == "e8q_c4" else 16)
            off_codes = _checked_section("codes_u32", n_vecs * code_words * 4, align=4)
            off_sb = _checked_section("scale_bias_f16", n_vecs * 2 * 2, align=2)
            if codec == "e8q_c4" and (
                secs["codes_u32"]["nbytes"] != n_vecs * code_words * 4
                or secs["scale_bias_f16"]["nbytes"] != n_vecs * 4
                or "norms_f16" in secs
                or "codebook_f32" in secs
            ):
                raise ValueError("e8q_c4 file has incompatible packed codes or metadata")

        off_doc_offs: int | None = None
        if "doc_offsets_i32" in secs:
            if codec == "e8q_c4" or is_osq:
                raise ValueError(f"{codec} supports dense indexes only")
            off_doc_offs = _checked_section("doc_offsets_i32", (n_docs + 1) * 4, align=4)

        share_spans = (
            rid_layout == "identity" and n_docs > 0 and off_doc_offs is not None
            and "rid_to_vidx_u32" not in secs
        )
        if dense_identity:
            off_rid_to_vidx = off_rid_offsets
        elif share_spans:
            assert off_doc_offs is not None
            off_rid_to_vidx = off_doc_offs
        else:
            off_rid_to_vidx = _checked_section("rid_to_vidx_u32", (max_rid + 1) * 4, align=4)

        off_rerank: int | None = None
        if "rerank_f16" in secs and "rerank_fp16" in secs:
            raise ValueError("vpack v3 declares both 'rerank_f16' and 'rerank_fp16'")
        if "rerank_f16" in secs:
            off_rerank = _checked_section("rerank_f16", n_vecs * rr_dim * 2, align=2)
        elif "rerank_fp16" in secs:
            off_rerank = _checked_section("rerank_fp16", n_vecs * rr_dim * 2, align=2)

        off_sigma: int | None = None
        sigma_scale_val = 0.0
        if "sigma_u8" in secs:
            if is_osq:
                raise ValueError("sigma_u8 is not supported for OSQ codecs")
            off_sigma = _checked_section("sigma_u8", n_docs, align=1)
            if secs["sigma_u8"]["nbytes"] != n_docs:
                raise ValueError(
                    f"vpack v3 section 'sigma_u8' length {secs['sigma_u8']['nbytes']} != docCount {n_docs}"
                )
            raw_sig_scale = header.get("sigmaScale")
            if (
                isinstance(raw_sig_scale, bool)
                or not isinstance(raw_sig_scale, (int, float))
                or not math.isfinite(float(raw_sig_scale))
                or float(raw_sig_scale) < 0.0
            ):
                raise ValueError(
                    f"Invalid vpack v3 header field 'sigmaScale': expected finite float >= 0.0, got {raw_sig_scale!r}"
                )
            sigma_scale_val = float(raw_sig_scale)

        precision = header.get("rerankPrecision")
        row_type = PACKED_TYPES.get(precision) if isinstance(precision, str) else None
        for declared in PACKED_TYPES.values():
            if declared is not row_type and (declared.section in secs or declared.digest_key in header):
                raise ValueError("Inconsistent vpack packed refinement metadata")
        off_packed = None
        packed_digest = None
        if row_type is not None:
            multi = off_doc_offs is not None
            if (codec != "pq4d_c16" or (multi and precision != "grouped9") or header.get("multiVector") is not multi
                or (not multi and n_docs != n_vecs) or off_rerank is not None or header.get("hasRerankFp16") is not False):
                raise ValueError(f"{precision} refinement requires compatible PQ4D document metadata without FP16 refinement")
            packed_digest = header.get(row_type.digest_key)
            if not isinstance(packed_digest,str) or re.fullmatch(r"sha256:[0-9a-f]{64}",packed_digest) is None:
                raise ValueError(f"Missing or invalid {precision} digest")
            external = header.get("rerankSidecar")
            if (row_type.section in secs) == (external is not None):
                raise ValueError(f"{precision} refinement requires exactly one inline or external payload")
            if external is None:
                size = n_vecs * row_type.bytes_per_row(dim)
                off_packed = _checked_section(row_type.section, size, align=2)
                if secs[row_type.section]["nbytes"] != size:
                    raise ValueError(f"Incorrect {precision} section length")
            elif (not isinstance(external, str) or Path(external).name != external
                  or not external.endswith("." + packed_digest[7:] + "." + row_type.suffix)
                  or header.get("rerankSidecarSha256") != packed_digest):
                raise ValueError(f"Invalid {precision} sidecar identity")
        elif precision is not None:
            raise ValueError("Unknown vpack rerank precision")

        # Validate any extra/unrecognized declared sections so none collide with the header or exceed EOF.
        for sec_name, sec_meta in secs.items():
            if not isinstance(sec_name, str):
                raise ValueError(f"vpack v3 section key must be a string, got {sec_name!r}")
            if sec_name in checked_sections:
                continue
            off_extra, nb_extra = _validate_section_meta(sec_name, sec_meta, expected_bytes=0, align=1)
            if nb_extra > 0:
                section_intervals.append((off_extra, off_extra + nb_extra, sec_name))

        # Reject overlapping byte ranges across all non-empty declared sections.
        section_intervals.sort(key=lambda item: (item[0], item[1], item[2]))
        for idx in range(1, len(section_intervals)):
            prev_start, prev_end, prev_name = section_intervals[idx - 1]
            curr_start, curr_end, curr_name = section_intervals[idx]
            if curr_start < prev_end:
                raise ValueError(
                    f"vpack v3 sections {prev_name!r} [{prev_start}, {prev_end}) and "
                    f"{curr_name!r} [{curr_start}, {curr_end}) overlap"
                )

        # Bind ZERO-COPY mmap views
        rid_offsets_u32 = np.frombuffer(mm, dtype=np.uint32, count=n_docs + 1, offset=off_rid_offsets)
        rids_u32 = np.frombuffer(mm, dtype=np.uint32, count=mapped_count, offset=off_rids)
        rid_to_vidx_u32 = np.frombuffer(mm, dtype=np.uint32, count=max_rid + 1, offset=off_rid_to_vidx)
        if int(rid_offsets_u32[0]) != 0 or int(rid_offsets_u32[-1]) != mapped_count:
            raise ValueError("vpack v3 rid_offsets_u32 endpoints invalid")
        if rid_layout == "identity":
            # With endpoints 0 and N, N strictly increasing steps must each equal one.
            if np.any(rid_offsets_u32[1:] <= rid_offsets_u32[:-1]):
                raise ValueError("Identity RID offsets must equal the document ordinals")
            if n_docs == 0 and rid_to_vidx_u32[0] != _MISSING_VIDX:
                raise ValueError("Invalid empty identity RID mapping")
        elif n_docs > 0 and bool(np.any(rid_offsets_u32[1:] < rid_offsets_u32[:-1])):
            raise ValueError("vpack v3 rid_offsets_u32 must be monotonically non-decreasing")

        mu_view = np.frombuffer(mm, dtype=np.float32, count=dim, offset=off_mu)
        if not bool(np.all(np.isfinite(mu_view))):
            raise ValueError("vpack v3 mu_f32 contains non-finite values")
        if is_osq:
            if codec == "osq_2b":
                n_blocks = (n_vecs + 31) // 32
                codes_view = np.frombuffer(mm, dtype=np.uint8, count=osq_code_bytes, offset=off_codes).reshape(
                    n_blocks, dim // 4, 32
                )
            else:
                codes_view = np.frombuffer(mm, dtype=np.uint8, count=osq_code_bytes, offset=off_codes).reshape(
                    n_vecs, dim // 2
                )
            assert off_sb is not None
            sb_view = np.frombuffer(mm, dtype=np.float16, count=n_vecs * 2, offset=off_sb).reshape(n_vecs, 2)
            if has_pca:
                assert off_pca_mean is not None and off_pca_proj is not None
                pca_mean_view = np.frombuffer(mm, dtype=np.float32, count=pca_input_dim, offset=off_pca_mean)
                if not bool(np.all(np.isfinite(pca_mean_view))):
                    raise ValueError(f"vpack v3 {pca_mean_sec} contains non-finite values")
                pca_proj_view = np.frombuffer(
                    mm, dtype=np.float16, count=pca_input_dim * dim, offset=off_pca_proj
                ).reshape(pca_input_dim, dim)
                if not bool(np.all(np.isfinite(pca_proj_view))):
                    raise ValueError(f"vpack v3 {pca_mat_sec} contains non-finite values")
        else:
            codes_view = np.frombuffer(mm, dtype=np.uint32, count=n_vecs * code_words, offset=off_codes).reshape(
                n_vecs, code_words
            )
            if off_norms is not None:
                norms_view = np.frombuffer(mm, dtype=np.float16, count=n_vecs, offset=off_norms)
            if off_cb is not None:
                cb_view = np.frombuffer(mm, dtype=np.float32, count=16 * 4, offset=off_cb).reshape(16, 4)
                if not bool(np.all(np.isfinite(cb_view))):
                    raise ValueError("vpack v3 codebook_f32 contains non-finite values")
            if off_sb is not None:
                sb_view = np.frombuffer(mm, dtype=np.float16, count=n_vecs * 2, offset=off_sb).reshape(n_vecs, 2)
            if off_doc_offs is not None:
                doc_offs_view = np.frombuffer(mm, dtype=np.int32, count=n_docs + 1, offset=off_doc_offs)
                if (
                    int(doc_offs_view[0]) != 0
                    or int(doc_offs_view[-1]) != n_vecs
                    or (n_docs > 0 and bool(np.any(doc_offs_view[1:] < doc_offs_view[:-1])))
                ):
                    raise ValueError("vpack v3 doc_offsets_i32 endpoints or monotonicity invalid")
            if off_sigma is not None:
                sigma_view = np.frombuffer(mm, dtype=np.uint8, count=n_docs, offset=off_sigma)

        if share_spans:
            assert doc_offs_view is not None
            if np.any(doc_offs_view[1:] == doc_offs_view[:-1]):
                raise ValueError("Empty documents require an explicit identity RID reverse map")
        elif rid_layout == "identity" and doc_offs_view is not None:
            for start in range(0, n_docs, 65536):
                stop = min(start + 65536, n_docs)
                first = doc_offs_view[start:stop].astype(np.uint32)
                first[doc_offs_view[start + 1:stop + 1] == first] = _MISSING_VIDX
                if not np.array_equal(rid_to_vidx_u32[start:stop], first):
                    raise ValueError("Identity RID reverse map disagrees with document spans")

        sidecar_name = header.get("rerankSidecar")
        if row_type is not None:
            if off_packed is not None:
                packed_view = _vpack_packed10.load_buffer(mm, off_packed, n_vecs, dim, packed_digest, row_type)
            elif load_rerank_sidecar:
                packed_view, rerank_file, rerank_mm = _vpack_packed10.open_external(
                    resolved.parent / sidecar_name, n_vecs, dim, packed_digest, row_type)
        elif off_rerank is not None:
            rerank_view = np.frombuffer(mm, dtype=np.float16, count=n_vecs * rr_dim, offset=off_rerank).reshape(
                n_vecs, rr_dim
            )
        elif load_rerank_sidecar and isinstance(sidecar_name, str) and sidecar_name.strip():
            # Reject directory traversal or symlinks on sidecar path
            sc_clean = Path(sidecar_name).name
            if sc_clean != sidecar_name:
                raise ValueError(f"Invalid rerankSidecar filename {sidecar_name!r}")
            sc_path = resolved.parent / sc_clean
            if sc_path.is_symlink():
                raise ValueError(f"vpack v3 rerank sidecar must not be a symlink: {sc_path}")
            if sc_path.is_file():
                expected_sc_bytes = n_vecs * rr_dim * 2
                if sc_path.stat().st_size < expected_sc_bytes:
                    raise ValueError(f"vpack v3 rerank sidecar truncated: {sc_path}")
                exp_sc_sha = header.get("rerankSidecarSha256")
                if isinstance(exp_sc_sha, str) and exp_sc_sha.strip():
                    act_sc_sha = _sha256_file(sc_path)
                    if act_sc_sha != exp_sc_sha.strip().lower():
                        raise ValueError(
                            f"vpack v3 rerank sidecar digest mismatch: expected {exp_sc_sha}, got {act_sc_sha}"
                        )
                if expected_sc_bytes > 0:
                    rerank_file = sc_path.open("rb")
                    rerank_mm = mmap.mmap(rerank_file.fileno(), 0, access=mmap.ACCESS_READ)
                    if madvise:
                        _safe_madvise(rerank_mm, ("MADV_RANDOM",))
                    rerank_view = np.frombuffer(
                        rerank_mm, dtype=np.float16, count=n_vecs * rr_dim, offset=0
                    ).reshape(n_vecs, rr_dim)
                else:
                    rerank_view = np.empty((0, rr_dim), dtype=np.float16)

        if is_osq:
            assert sb_view is not None
            cidx = OsqIndex(
                codec=codec,  # type: ignore[arg-type]
                dim=dim,
                num_vectors=n_vecs,
                fwht_seed=fwht_seed,
                clip_sigma=osq_clip_sigma,
                unbiased=osq_unbiased,
                mu_f32=mu_view,
                codes_packed=codes_view,
                scale_bias_f16=sb_view,
                rerank_fp16=rerank_view,
                rot_mode=rot_mode,
                quant_mode=quant_mode,
                pca_mean_f32=pca_mean_view,
                pca_proj_f16=pca_proj_view,
                vector_space=vector_space,
            )
        else:
            cidx = CompressedVPackIndex(
                codec=codec,
                dim=dim,
                fwht_seed=fwht_seed,
                mu_f32=mu_view,
                codes_u32=codes_view,
                norms_f16=norms_view,
                codebook_f32=cb_view,
                scale_bias_f16=sb_view,
                doc_offsets_i32=doc_offs_view,
                rerank_fp16=rerank_view,
                rerank_packed10=packed_view if precision == "packed10" else None,
                rerank_grouped9=packed_view if precision == "grouped9" else None,
                rerank_sidecar_name=sidecar_name if isinstance(sidecar_name, str) else None,
                vector_space=vector_space,
                l5_compand_mode=l5_compand_mode,
                sigma_u8=sigma_view,
                sigma_scale=sigma_scale_val,
            )
        if "defaultRerankTopR" in header:
            cidx._stored_depth = _validate_positive_int(header["defaultRerankTopR"], name="defaultRerankTopR")
        return VPackV3MmapHandle(
            path=resolved,
            header=header,
            index=cidx,
            rid_offsets_u32=rid_offsets_u32,
            rids_u32=rids_u32,
            rid_to_vidx_u32=rid_to_vidx_u32,
            mm=mm,
            file_obj=file_obj,
            rerank_mm=rerank_mm,
            rerank_file=rerank_file,
        )
    except BaseException:
        if cidx is not None:
            cidx.release_views()
        rid_offsets_u32 = None
        rids_u32 = None
        rid_to_vidx_u32 = None
        mu_view = None
        codes_view = None
        norms_view = None
        cb_view = None
        sb_view = None
        doc_offs_view = None
        rerank_view = None
        packed_view = None
        sigma_view = None
        pca_mean_view = None
        pca_proj_view = None
        close_handles(rerank_mm, rerank_file, mm, file_obj)
        raise


__all__ = [
    "DEFAULT_DENSE_RERANK_TOP_R",
    "DEFAULT_FWHT_SEED",
    "DEFAULT_MAXSIM_RERANK_TOP_R",
    "E8_DIM",
    "EMB2_Q512_QR_VECTOR_SPACE",
    "L5_DIM",
    "L5_R4_DEFAULT_ALPHA",
    "L5_R4_DEFAULT_ALPHA_MODE",
    "L5_R4_DEFAULT_COMPAND_MODE",
    "L5_R4_WORDS_PER_128D",
    "QUANT_MODE_ECSQ_4B",
    "QUANT_MODE_NAMES",
    "QUANT_MODE_NTQ_4B",
    "QUANT_MODE_OSQ_UNIFORM",
    "ROT_MODE_FUSED_PCA_ROT",
    "ROT_MODE_FWHT128X2",
    "ROT_MODE_H12_PALEY_FWHT",
    "ROT_MODE_NAMES",
    "ROT_MODE_Q3_FWHT",
    "ROT_MODE_RESERVED_RHT128",
    "VALID_DC_NEG_AGGS",
    "VALID_L5_R4_ALPHA_MODES",
    "VALID_L5_R4_COMPAND_MODES",
    "VALID_OSQ_CODECS",
    "VALID_QUANT_MODES",
    "VALID_QUERY_CONE_PROJ_MODES",
    "VALID_ROT_MODES",
    "VALID_VECTOR_SPACES",
    "VALID_VPACK_PRUNE_MODES",
    "VALID_VPACK_V3_CODECS",
    "VPACK_MAGIC",
    "VPACK_V2_SCHEMA_VERSION",
    "VPACK_V3_SCHEMA_VERSION",
    "AdaptiveDiskRerankStore",
    "CHIMERA_UMA_RERANK_CPU_THRESHOLD_BYTES",
    "CompressedVPackIndex",
    "DCNegAgg",
    "L5R4AlphaMode",
    "L5R4CompandMode",
    "L5R4CompandSpec",
    "QueryConeProjMode",
    "VPackPruneMode",
    "VPackV3Codec",
    "VPackV3Index",
    "VPackV3MmapHandle",
    "VectorSpace",
    "_fwht128_np",
    "_has_mlx",
    "adaptive_disk_fp16_rerank_fast",
    "adaptive_grouped9_rerank_fast",
    "adaptive_maxsim_fp16_rerank_fast",
    "adaptive_packed10_rerank_fast",
    "compute_pq4d_residual_sigma",
    "compute_pq4d_sigma_u8",
    "dc_maxsim_aggregate_cpu",
    "dequantize_e8_2b",
    "dequantize_l5_r4",
    "e8_2b_dense_score_metal",
    "e8_2b_score_dense_cpu",
    "e8_shift_base",
    "encode_e8_2b",
    "encode_l5_r4",
    "encode_pq4d_c16_with_codebook",
    "fit_and_encode_pq4d_c16",
    "fwht128x2",
    "fwht128x2_inverse",
    "fwht128x2_mlx",
    "gw1b_4bq_dense_batch_score_metal",
    "gw1b_4bq_dense_fused_topk_metal",
    "gw1b_4bq_dense_score_metal",
    "gw1b_4bq_score_dense_cpu",
    "gw1b_dense_score_metal",
    "gw1b_maxsim_score_metal",
    "gw1b_score_dense_cpu",
    "l2_normalize_f32",
    "l5_r4_compand_spec",
    "l5_r4_dense_batch_score_metal",
    "l5_r4_dense_score_metal",
    "l5_r4_score_dense_cpu",
    "l5_r4_shift_base",
    "l5_r4_subgain_lut",
    "l5_r4_words_per_vec",
    "make_fwht_signs",
    "make_sgha_signs",
    "maxsim_aggregate_cpu",
    "metal_available",
    "open_vpack_v3",
    "pack_allow_bitset",
    "pack_e8_2b_codes_np",
    "pack_l5_r4_codes_np",
    "pack_nibbles_u32",
    "pack_sign_bits_u32",
    "pack_sign_bits_u32_mlx",
    "pq4d_c16_dense_batch_score_metal",
    "pq4d_c16_dense_mma_topk_metal",
    "pq4d_c16_dense_score_metal",
    "pq4d_c16_dequant_f16_metal",
    "pq4d_c16_maxsim_score_metal",
    "pq4d_c16_score_dense_cpu",
    "prepare_queries_cpu",
    "q_center_fwht_pack_metal",
    "quantize_query_4bit_planes_cpu",
    "quantize_query_4bit_planes_mlx",
    "quantize_sigma_u8",
    "rerank_dense_fp16_batch_metal",
    "rerank_dense_fp16_metal",
    "rerank_maxsim_fp16_metal",
    "resolve_v3_codec",
    "rotate_factorized_q3",
    "rotate_factorized_q3_inverse",
    "rotate_paley_h12",
    "rotate_paley_h12_inverse",
    "rotate_v3_vectors",
    "score_dc_maxsim",
    "score_dc_maxsim_exact_cpu",
    "search_dc_maxsim",
    "snake3_permutation",
    "unpack_e8_2b_codes_np",
    "unpack_l5_r4_codes_np",
    "unpack_nibbles_u32",
    "unpack_sign_bits_u32",
    "validate_dc_neg_agg",
    "validate_l5_r4_alpha_mode",
    "validate_l5_r4_compand_mode",
    "validate_prune_mode",
    "validate_quant_mode",
    "validate_query_cone_proj",
    "validate_rot_mode",
    "validate_v3_codec",
    "validate_v3_dim",
    "validate_vector_space",
    "validate_vector_space_match",
    "write_vpack_v3",
]
