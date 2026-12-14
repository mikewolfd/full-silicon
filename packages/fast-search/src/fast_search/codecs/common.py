"""Shared validation, FWHT rotation and Metal primitives for vpack codecs."""

from __future__ import annotations

import math
import os
from functools import lru_cache
from typing import Any, Literal, get_args

import numpy as np

VPackV3Codec = Literal["gw1b_fwht", "pq4d_c16", "e8_2b", "l5_r4", "e8q_c4", "osq_2b", "osq_4b"]
VALID_VPACK_V3_CODECS: frozenset[str] = frozenset(get_args(VPackV3Codec))
DCNegAgg = Literal["sum", "mean", "max"]
QueryConeProjMode = Literal["auto", "off"]
VALID_QUERY_CONE_PROJ_MODES: frozenset[str] = frozenset(get_args(QueryConeProjMode))

# Canonical .vpack v3 rotation-mode enum (Wave 0 schema freeze / fs-tae7 / fs-mkbo).
# Slot 3 (rht128_1pass, closed fs-oagn) is strictly RESERVED and must never be reused.
ROT_MODE_FWHT128X2: int = 0
ROT_MODE_Q3_FWHT: int = 1
ROT_MODE_H12_PALEY_FWHT: int = 2
ROT_MODE_RESERVED_RHT128: int = 3
ROT_MODE_FUSED_PCA_ROT: int = 4

ROT_MODE_NAMES: dict[int, str] = {
    ROT_MODE_FWHT128X2: "fwht128x2",
    ROT_MODE_Q3_FWHT: "q3_fwht",
    ROT_MODE_H12_PALEY_FWHT: "h12_paley_fwht",
    ROT_MODE_FUSED_PCA_ROT: "fused_pca_rot",
}
VALID_ROT_MODES: frozenset[int] = frozenset(ROT_MODE_NAMES.keys())

# Canonical .vpack v3 scalar quantizer mode enum (Wave 0 schema freeze / fs-sh6e Tier S0 / fs-mkbo).
QUANT_MODE_OSQ_UNIFORM: int = 0
QUANT_MODE_NTQ_4B: int = 1
QUANT_MODE_ECSQ_4B: int = 2

QUANT_MODE_NAMES: dict[int, str] = {
    QUANT_MODE_OSQ_UNIFORM: "osq_uniform",
    QUANT_MODE_NTQ_4B: "ntq_4b",
    QUANT_MODE_ECSQ_4B: "ecsq_4b",
}
VALID_QUANT_MODES: frozenset[int] = frozenset(QUANT_MODE_NAMES.keys())

QUERY_CONE_PROJ_MU_N2_MIN: float = 1e-4
QUERY_CONE_PROJ_DEADBAND: float = 0.05
QUERY_CONE_PROJ_ALPHA_MIN: float = 0.15
QUERY_CONE_PROJ_ALPHA_MAX: float = 2.0

_CONE_SENTINEL_GUARD_F32 = np.float32(-1e29)
_CONE_ONES_1_F32 = np.ones((1,), dtype=np.float32)
_CONE_ONES_1_F32.setflags(write=False)
_CONE_FALSE_1_BOOL = np.zeros((1,), dtype=np.bool_)
_CONE_FALSE_1_BOOL.setflags(write=False)
_CONE_TRUE_1_BOOL = np.ones((1,), dtype=np.bool_)
_CONE_TRUE_1_BOOL.setflags(write=False)

DEFAULT_FWHT_SEED: int = 2026
_MAXSIM_METAL_SCRATCH_CAP_BYTES: int = 64 * 1024 * 1024  # 64 MiB hard cap (fs-pr2h H3 / fs-ux5e)
_MISSING_VIDX: int = 0xFFFFFFFF


# ---------------------------------------------------------------------------
# Lazy MLX / Metal Probe (Zero Top-Level MLX Import)
# ---------------------------------------------------------------------------


def _try_import_mlx() -> Any | None:
    try:
        import mlx.core as mx  # noqa: PLC0415

        return mx
    except (ImportError, OSError):
        return None


def _has_mlx() -> bool:
    """Return True iff `mlx.core` can be imported in the current runtime."""
    return _try_import_mlx() is not None


def _cpu_only_env() -> bool:
    val = os.environ.get("FAST_SILICON_CPU_ONLY")
    if not val:
        return False
    return val.strip().lower() in ("1", "true", "yes", "on")


def metal_available() -> bool:
    """Return True iff `mlx.core` is importable, its default device is GPU, and `FAST_SILICON_CPU_ONLY` is not enabled."""
    if _cpu_only_env():
        return False
    mx = _try_import_mlx()
    if mx is None:
        return False
    try:
        dev = mx.default_device()
        return getattr(dev, "type", None) == mx.DeviceType.gpu
    except Exception:
        return False


def _resolve_use_metal(use_metal: bool | Literal["auto"] | None) -> Any | None:
    if use_metal is False:
        return None
    if use_metal not in (None, True, "auto"):
        raise ValueError(f"use_metal must be True, False, 'auto', or None; got {use_metal!r}")
    if _cpu_only_env():
        if use_metal is True:
            raise RuntimeError("use_metal=True requested, but FAST_SILICON_CPU_ONLY=1 disables Metal")
        return None
    mx = _try_import_mlx()
    if mx is None:
        if use_metal is True:
            raise RuntimeError("use_metal=True requested, but `mlx.core` is not installed")
        return None
    try:
        is_gpu = getattr(mx.default_device(), "type", None) == mx.DeviceType.gpu
    except Exception:
        is_gpu = False
    if not is_gpu:
        if use_metal is True:
            raise RuntimeError("use_metal=True requested, but MLX default device is not Metal GPU")
        return None
    return mx


# ---------------------------------------------------------------------------
# Validation & Normalization Helpers
# ---------------------------------------------------------------------------


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def validate_rot_mode(rot_mode: int) -> int:
    """Validate canonical `.vpack v3` rotation mode (`0, 1, 2, 4`; slot `3` is reserved)."""
    if isinstance(rot_mode, (bool, np.bool_)) or not isinstance(rot_mode, (int, np.integer)):
        raise ValueError(f"rot_mode must be an integer in {sorted(VALID_ROT_MODES)}, got {rot_mode!r}")
    rm = int(rot_mode)
    if rm == ROT_MODE_RESERVED_RHT128:
        raise ValueError(
            "rot_mode=3 (rht128_1pass) is permanently reserved and unsupported; "
            f"expected one of {sorted(VALID_ROT_MODES)}"
        )
    if rm not in VALID_ROT_MODES:
        raise ValueError(f"Unsupported rot_mode {rm!r}; expected one of {sorted(VALID_ROT_MODES)}")
    return rm


def validate_quant_mode(quant_mode: int) -> int:
    """Validate canonical `.vpack v3` quantizer mode (`0=osq_uniform, 1=ntq_4b, 2=ecsq_4b`)."""
    if isinstance(quant_mode, (bool, np.bool_)) or not isinstance(quant_mode, (int, np.integer)):
        raise ValueError(f"quant_mode must be an integer in {sorted(VALID_QUANT_MODES)}, got {quant_mode!r}")
    qm = int(quant_mode)
    if qm not in VALID_QUANT_MODES:
        raise ValueError(f"Unsupported quant_mode {qm!r}; expected one of {sorted(VALID_QUANT_MODES)}")
    return qm


def validate_v3_dim(
    dim: int,
    *,
    rot_mode: int = ROT_MODE_FWHT128X2,
    has_pca: bool = False,
) -> int:
    rm = validate_rot_mode(rot_mode)
    if rm == ROT_MODE_FUSED_PCA_ROT and not has_pca:
        raise ValueError("rot_mode=4 (fused_pca_rot) requires has_pca=True")
    if isinstance(dim, (bool, np.bool_)) or not isinstance(dim, (int, np.integer)):
        req = 128 if rm == ROT_MODE_FWHT128X2 else 32
        raise ValueError(f"dim must be a positive multiple of {req}, got {dim!r}")
    d = int(dim)
    if rm == ROT_MODE_FWHT128X2:
        if d <= 0 or d % 128 != 0:
            raise ValueError(f"vpack v3 codecs require dim > 0 divisible by 128, got {d}")
        return d
    if d <= 0 or d % 32 != 0:
        raise ValueError(
            f"vpack v3 codecs with rot_mode={rm} (has_pca={has_pca}) require dim > 0 divisible by 32, got {d}"
        )
    if rm == ROT_MODE_Q3_FWHT:
        if d % 3 != 0 or not _is_power_of_two(d // 3):
            raise ValueError(
                f"rot_mode=1 (q3_fwht) requires dim % 32 == 0, dim % 3 == 0, and (dim // 3) power of 2, got {d}"
            )
    elif rm == ROT_MODE_H12_PALEY_FWHT:
        if d % 96 != 0 or (d // 12) < 8 or not _is_power_of_two(d // 12):
            raise ValueError(
                f"rot_mode=2 (h12_paley_fwht) requires dim % 96 == 0 and (dim // 12) power of 2 >= 8, got {d}"
            )
    return d


def l2_normalize_f32(vecs: np.ndarray) -> np.ndarray:
    """L2-normalize vectors along the last axis in float32 (zero vectors remain zero)."""
    f32 = np.ascontiguousarray(vecs, dtype=np.float32)
    if f32.size == 0:
        return f32
    norms = np.linalg.norm(f32, axis=-1, keepdims=True)
    return np.ascontiguousarray(
        np.where(norms > 1e-12, f32 / np.maximum(norms, 1e-12), np.float32(0.0)),
        dtype=np.float32,
    )


def validate_query_cone_proj(query_cone_proj: str) -> QueryConeProjMode:
    """Validate dense query-time orthogonal cone projection mode (`'auto'` or `'off'`)."""
    if type(query_cone_proj) is not str or query_cone_proj not in VALID_QUERY_CONE_PROJ_MODES:
        raise ValueError(
            f"Unsupported query_cone_proj {query_cone_proj!r}; expected one of {sorted(VALID_QUERY_CONE_PROJ_MODES)}"
        )
    return query_cone_proj  # type: ignore[return-value]


def compute_query_cone_proj_cpu(
    q_norm: np.ndarray,
    mu_f32: np.ndarray,
    *,
    query_cone_proj: QueryConeProjMode = "auto",
    mu_n2: float | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray, bool]:
    """Compute zero-byte query-time orthogonal cone projection parameters (`fs-1e93`).

    For unit queries `||q|| = 1` and corpus mean `mu` (`||mu||^2 > 1e-4`), applies:
        a_raw = (q @ mu) / ||mu||^2
        active = (||mu||^2 > 1e-4) & finite(q) & (||q||^2 >= 1e-12) & (|a_raw - 1.0| > 0.05)
        a_safe = clip(a_raw, 0.15, 2.0) when active else 1.0
        q_scaled = q / a_safe when active else q
        q_const_override = (q @ mu) / a_safe + 0.5 * (1.0 - ||mu||^2) when active

    Returns `(q_scaled, q_const_override_or_None, a_safe, active, any_active)`.
    When `any_active` is False, callers run the bit-identical stock formula with zero overhead.
    """
    mode = validate_query_cone_proj(query_cone_proj)
    q_n = int(q_norm.shape[0])
    if mode == "off" or q_n == 0:
        if q_n == 1:
            return q_norm, None, _CONE_ONES_1_F32, _CONE_FALSE_1_BOOL, False
        return q_norm, None, np.ones((q_n,), dtype=np.float32), np.zeros((q_n,), dtype=np.bool_), False
    eff_mu_n2 = (
        float(np.dot(mu_f32.astype(np.float64), mu_f32.astype(np.float64)))
        if mu_n2 is None
        else float(mu_n2)
    )
    if not math.isfinite(eff_mu_n2) or eff_mu_n2 <= QUERY_CONE_PROJ_MU_N2_MIN:
        if q_n == 1:
            return q_norm, None, _CONE_ONES_1_F32, _CONE_FALSE_1_BOOL, False
        return q_norm, None, np.ones((q_n,), dtype=np.float32), np.zeros((q_n,), dtype=np.bool_), False

    # Fast scalar path for B=1 avoids NumPy array-dispatch overhead (~10 us -> ~1 us).
    if q_n == 1:
        q0 = q_norm[0]
        q_raw_sq_s = float(np.dot(q0, q0))
        if not math.isfinite(q_raw_sq_s) or q_raw_sq_s < 1e-12:
            return q_norm, None, _CONE_ONES_1_F32, _CONE_FALSE_1_BOOL, False
        q_dot_mu_s = float(np.dot(q0, mu_f32))
        a_raw_s = q_dot_mu_s / eff_mu_n2
        if abs(a_raw_s - 1.0) <= QUERY_CONE_PROJ_DEADBAND:
            return q_norm, None, _CONE_ONES_1_F32, _CONE_FALSE_1_BOOL, False
        if a_raw_s < QUERY_CONE_PROJ_ALPHA_MIN:
            a_val = QUERY_CONE_PROJ_ALPHA_MIN
        elif a_raw_s > QUERY_CONE_PROJ_ALPHA_MAX:
            a_val = QUERY_CONE_PROJ_ALPHA_MAX
        else:
            a_val = a_raw_s
        a_f32 = float(np.float32(a_val))
        q_scaled = q_norm * np.float32(1.0 / a_f32)
        q_const_val = q_dot_mu_s / a_f32 + 0.5 * (1.0 - eff_mu_n2)
        return (
            q_scaled,
            np.array([q_const_val], dtype=np.float32),
            np.array([a_f32], dtype=np.float32),
            _CONE_TRUE_1_BOOL,
            True,
        )

    q_raw_sq = (q_norm * q_norm).sum(axis=-1, dtype=np.float32)
    q_bad = ~np.isfinite(q_raw_sq)
    q_safe = np.where(q_bad[:, None], np.float32(0.0), q_norm) if bool(q_bad.any()) else q_norm
    q_dot_mu = np.matmul(q_safe, mu_f32).astype(np.float64)
    a_raw = q_dot_mu / eff_mu_n2
    active = (
        (~q_bad)
        & (q_raw_sq >= np.float32(1e-12))
        & (np.abs(a_raw - 1.0) > QUERY_CONE_PROJ_DEADBAND)
    )
    if not bool(active.any()):
        return q_norm, None, np.ones((q_n,), dtype=np.float32), active, False

    a_clipped = np.clip(a_raw, QUERY_CONE_PROJ_ALPHA_MIN, QUERY_CONE_PROJ_ALPHA_MAX)
    a_safe = np.where(active, a_clipped, 1.0).astype(np.float32)
    half_rem = 0.5 * (1.0 - eff_mu_n2)
    if bool(active.all()):
        inv_a = (np.float32(1.0) / a_safe)[:, None]
        q_scaled = q_safe * inv_a
        q_const_override = (q_dot_mu / a_safe.astype(np.float64) + half_rem).astype(np.float32)
    else:
        q_scaled = np.ascontiguousarray(q_norm, dtype=np.float32).copy()
        q_scaled[active] = q_safe[active] * (np.float32(1.0) / a_safe[active])[:, None]
        q_const_override = np.zeros((q_n,), dtype=np.float32)
        q_const_override[active] = (
            q_dot_mu[active] / a_safe[active].astype(np.float64) + half_rem
        ).astype(np.float32)
    return q_scaled, q_const_override, a_safe, active, True


def apply_query_cone_scale_cpu(
    scores: np.ndarray,
    a_safe: np.ndarray,
    any_active: bool,
) -> np.ndarray:
    """Multiply finite unmasked Stage-1 scores by `a_safe > 0`, preserving `-1e30` sentinels, `0.0`, and `NaN`."""
    if not any_active or scores.size == 0:
        return scores
    if a_safe.size == 1:
        a0 = a_safe[0]
        return np.where(scores <= _CONE_SENTINEL_GUARD_F32, scores, scores * a0)
    a_b = a_safe[:, None] if scores.ndim == 2 else a_safe
    return np.where(scores <= _CONE_SENTINEL_GUARD_F32, scores, scores * a_b)


# ---------------------------------------------------------------------------
# 1. Exact 2-Pass Block-128 Randomized Orthogonal FWHT (`fwht128x2`)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=64)
def _cached_fwht_signs(dim: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(int(seed))
    r1 = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(dim,)).astype(np.float32)
    r2 = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(dim,)).astype(np.float32)
    r1.setflags(write=False)
    r2.setflags(write=False)
    return r1, r2


def make_fwht_signs(dim: int, seed: int = DEFAULT_FWHT_SEED) -> tuple[np.ndarray, np.ndarray]:
    """Generate deterministic `(r1, r2)` Rademacher +-1 float32 sign vectors of length `dim`."""
    d = validate_v3_dim(dim)
    r1, r2 = _cached_fwht_signs(d, int(seed))
    return r1.copy(), r2.copy()


@lru_cache(maxsize=1)
def _h128_unscaled_matrix_np() -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float32)
    for _ in range(7):
        h = np.block([[h, h], [h, -h]])
    h = np.ascontiguousarray(h, dtype=np.float32)
    h.setflags(write=False)
    return h


@lru_cache(maxsize=1)
def _h128_matrix_np() -> np.ndarray:
    h = np.ascontiguousarray(
        _h128_unscaled_matrix_np() * np.float32(1.0 / math.sqrt(128.0)),
        dtype=np.float32,
    )
    h.setflags(write=False)
    return h


_FWHT_BUILD_ROWS = 16384
_FWHT_BLAS_BLOCKS = 65536


def _fwht128_np(x: np.ndarray) -> np.ndarray:
    """Vectorized pure-NumPy orthonormal 128-point Hadamard transform along the last axis (`D % 128 == 0`)."""
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim < 1:
        raise ValueError(f"Expected >=1D array for _fwht128_np, got shape {arr.shape}")
    validate_v3_dim(int(arr.shape[-1]))
    if arr.size == 0:
        return np.empty(arr.shape, dtype=np.float32)
    orig_shape = arr.shape
    h_unscaled = _h128_unscaled_matrix_np()
    inv_sqrt_128 = np.float32(1.0 / math.sqrt(128.0))
    flat = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1, 128)
    n_blocks = int(flat.shape[0])
    # Bound temporary matmul chunk size for large batches while keeping BLAS SGEMM saturated.
    # Multiply by unscaled +-1 H_128 first and apply 1/sqrt(128) once after summation to avoid
    # accumulating 128 irrational scale rounding errors.
    chunk = _FWHT_BLAS_BLOCKS
    if n_blocks <= chunk:
        out = flat @ h_unscaled
        out *= inv_sqrt_128
        return np.ascontiguousarray(out, dtype=np.float32).reshape(orig_shape)
    out = np.empty_like(flat)
    for st in range(0, n_blocks, chunk):
        ed = min(st + chunk, n_blocks)
        blk = flat[st:ed] @ h_unscaled
        blk *= inv_sqrt_128
        out[st:ed] = blk
    return out.reshape(orig_shape)


def _h128_blocks_np(arr: np.ndarray) -> np.ndarray:
    return _fwht128_np(arr)


def fwht128x2(
    x: np.ndarray,
    r1: np.ndarray | None = None,
    r2: np.ndarray | None = None,
    *,
    seed: int = DEFAULT_FWHT_SEED,
) -> np.ndarray:
    """Exact orthogonal 2-pass block-128 randomized FWHT along the last axis (`D % 128 == 0`).

    Computes `U(x) = H_128 @ diag(r2) @ P_interleave @ H_128 @ diag(r1) @ x` with zero padding.
    """
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim < 1:
        raise ValueError(f"Expected >=1D array for fwht128x2, got shape {arr.shape}")
    d = validate_v3_dim(int(arr.shape[-1]))
    if r1 is None or r2 is None:
        r1, r2 = _cached_fwht_signs(d, int(seed))
    if arr.size == 0:
        return np.empty(arr.shape, dtype=np.float32)
    orig_shape = arr.shape
    n_blk = d // 128
    y = _h128_blocks_np(arr * r1)
    y = y.reshape(*orig_shape[:-1], n_blk, 128).swapaxes(-2, -1).reshape(orig_shape)
    return np.ascontiguousarray(_h128_blocks_np(y * r2), dtype=np.float32)


def fwht128x2_inverse(
    z: np.ndarray,
    r1: np.ndarray | None = None,
    r2: np.ndarray | None = None,
    *,
    seed: int = DEFAULT_FWHT_SEED,
) -> np.ndarray:
    """Exact orthogonal inverse `U^T(z)` of `fwht128x2` along the last axis."""
    arr = np.asarray(z, dtype=np.float32)
    if arr.ndim < 1:
        raise ValueError(f"Expected >=1D array for fwht128x2_inverse, got shape {arr.shape}")
    d = validate_v3_dim(int(arr.shape[-1]))
    if r1 is None or r2 is None:
        r1, r2 = _cached_fwht_signs(d, int(seed))
    if arr.size == 0:
        return np.empty(arr.shape, dtype=np.float32)
    orig_shape = arr.shape
    n_blk = d // 128
    y = _h128_blocks_np(arr) * r2
    y = y.reshape(*orig_shape[:-1], 128, n_blk).swapaxes(-2, -1).reshape(orig_shape)
    return np.ascontiguousarray(_h128_blocks_np(y) * r1, dtype=np.float32)


# ---------------------------------------------------------------------------
# 1b. Structured Zero-Matrix Flat-Orthogonal Rotations (`fs-tae7`: Q_3 & Paley H_12)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=64)
def _cached_sgha_signs(dim: int, seed: int) -> np.ndarray:
    """Deterministic SGHAQuant Rademacher +-1 float32 diagonal signs `S` (identical to `r1` for `seed`)."""
    rng = np.random.default_rng(int(seed))
    s = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(dim,)).astype(np.float32)
    s.setflags(write=False)
    return s


def make_sgha_signs(dim: int, seed: int = DEFAULT_FWHT_SEED) -> np.ndarray:
    """Generate deterministic SGHAQuant diagonal signs `S` in `{-1.0, +1.0}^dim` (`dim > 0`, `dim % 32 == 0`)."""
    if isinstance(dim, (bool, np.bool_)) or not isinstance(dim, (int, np.integer)):
        raise ValueError(f"dim must be a positive multiple of 32, got {dim!r}")
    d = int(dim)
    if d <= 0 or d % 32 != 0:
        raise ValueError(f"make_sgha_signs requires dim > 0 divisible by 32, got {d}")
    return _cached_sgha_signs(d, int(seed)).copy()


@lru_cache(maxsize=16)
def _sylvester_unscaled_np(n: int) -> np.ndarray:
    if not _is_power_of_two(n):
        raise ValueError(f"Sylvester Hadamard size must be a power of 2, got {n}")
    if n == 128:
        return _h128_unscaled_matrix_np()
    h = np.array([[1.0]], dtype=np.float32)
    k = 1
    while k < n:
        h = np.block([[h, h], [h, -h]])
        k *= 2
    h = np.ascontiguousarray(h, dtype=np.float32)
    h.setflags(write=False)
    return h


@lru_cache(maxsize=1)
def _paley_h12_unscaled_np() -> np.ndarray:
    """Unscaled +-1 Paley `H_12` QR-circulant matrix matching `neon_rot_s1.cpp` (`QR mod 11 = {1,3,4,5,9}`)."""
    qr = frozenset((1, 3, 4, 5, 9))
    h = np.ones((12, 12), dtype=np.float32)
    for r in range(11):
        for c in range(11):
            h[r + 1, c + 1] = 1.0 if ((c - r) % 11) in qr else -1.0
    h = np.ascontiguousarray(h, dtype=np.float32)
    h.setflags(write=False)
    return h


def _fwht_unscaled_pow2_np(x_2d: np.ndarray) -> np.ndarray:
    """Apply unscaled +-1 Sylvester Hadamard `H_n` along axis 1 of 2D `[M, n]` float32 array (`n` power of 2).

    Uses radix-16 Kronecker stages `H_n = H_{r_k} (x) ... (x) H_{r_0}` for pairwise-tree FP32 accuracy
    (`<= 1e-6` vs FP64 through `d = 1536`) and `O(n log n)` work.
    """
    n_rows, n = int(x_2d.shape[0]), int(x_2d.shape[1])
    if n_rows == 0 or n == 1:
        return np.ascontiguousarray(x_2d, dtype=np.float32)

    def _apply_chunk(chunk_arr: np.ndarray) -> np.ndarray:
        m_rows = int(chunk_arr.shape[0])
        if n <= 16:
            return np.ascontiguousarray(chunk_arr @ _sylvester_unscaled_np(n), dtype=np.float32)
        cur = np.ascontiguousarray(chunk_arr, dtype=np.float32)
        stride = 1
        while stride < n:
            r = min(16, n // stride)
            h_mat = _sylvester_unscaled_np(r)
            if stride == 1:
                cur = np.matmul(cur.reshape(m_rows, n // r, r), h_mat).reshape(m_rows, n)
            else:
                v = cur.reshape(m_rows, n // (stride * r), r, stride)
                cur = np.matmul(v.swapaxes(-2, -1), h_mat).swapaxes(-2, -1).reshape(m_rows, n)
            stride *= r
        return np.ascontiguousarray(cur, dtype=np.float32)

    chunk = max(1, (_FWHT_BLAS_BLOCKS * 128) // max(n, 1))
    if n_rows <= chunk:
        return _apply_chunk(x_2d)
    out = np.empty_like(x_2d, dtype=np.float32)
    for st in range(0, n_rows, chunk):
        ed = min(st + chunk, n_rows)
        out[st:ed] = _apply_chunk(x_2d[st:ed])
    return out


def _validate_sgha_signs(signs: np.ndarray | None, dim: int, seed: int) -> np.ndarray:
    if signs is None:
        return _cached_sgha_signs(dim, int(seed))
    s = np.asarray(signs, dtype=np.float32)
    if s.ndim != 1 or int(s.shape[0]) != dim:
        raise ValueError(f"signs must be 1D of length {dim}, got shape {s.shape}")
    if not bool(np.all(np.isfinite(s))):
        raise ValueError("signs contains non-finite values (NaN or Inf)")
    return s


def snake3_permutation(dim: int) -> np.ndarray:
    """Deterministic zero-runtime-cost offline snake permutation balancing sorted PCA eigenvalues across 3 blocks."""
    if isinstance(dim, (bool, np.bool_)) or not isinstance(dim, (int, np.integer)) or int(dim) <= 0 or int(dim) % 3 != 0:
        raise ValueError(f"snake3_permutation requires positive dim divisible by 3, got {dim!r}")
    n = int(dim) // 3
    blocks: list[list[int]] = [[], [], []]
    for step in range(n):
        order = (0, 1, 2) if (step % 2 == 0) else (2, 1, 0)
        for k, blk in enumerate(order):
            blocks[blk].append(3 * step + k)
    return np.asarray(blocks[0] + blocks[1] + blocks[2], dtype=np.int64)


def rotate_factorized_q3(
    x: np.ndarray,
    signs: np.ndarray | None = None,
    *,
    seed: int = DEFAULT_FWHT_SEED,
) -> np.ndarray:
    """SGHAQuant signed minimax Householder `Q_3 = I_3 - (2/3) 11^T` x `H_{D/3}` rotation (`rotMode=1`).

    Fail-closed on NaN/Inf; exact zero-norm rows remain exact `+0.0`.
    """
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim < 1:
        raise ValueError(f"Expected >=1D array for rotate_factorized_q3, got shape {arr.shape}")
    d = validate_v3_dim(int(arr.shape[-1]), rot_mode=ROT_MODE_Q3_FWHT)
    s = _validate_sgha_signs(signs, d, seed)
    if arr.size == 0:
        return np.empty(arr.shape, dtype=np.float32)
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("rotate_factorized_q3 received non-finite input (NaN or Inf)")

    orig_shape = arr.shape
    n = d // 3
    flat = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1, d)
    n_rows = int(flat.shape[0])
    xs = (flat * s[None, :]).reshape(n_rows * 3, n)
    y = _fwht_unscaled_pow2_np(xs)
    y *= np.float32(1.0 / math.sqrt(float(n)))
    y3 = y.reshape(n_rows, 3, n)
    c = np.float32(-2.0 / 3.0)
    s_blk = (y3[:, 0, :] + y3[:, 1, :] + y3[:, 2, :]) * c
    out = np.empty_like(y3)
    out[:, 0, :] = y3[:, 0, :] + s_blk
    out[:, 1, :] = y3[:, 1, :] + s_blk
    out[:, 2, :] = y3[:, 2, :] + s_blk
    out_2d = out.reshape(n_rows, d)
    out_2d += np.float32(0.0)  # canonicalize -0.0 -> +0.0 for exact zero-norm sentinel
    return np.ascontiguousarray(out_2d, dtype=np.float32).reshape(orig_shape)


def rotate_factorized_q3_inverse(
    z: np.ndarray,
    signs: np.ndarray | None = None,
    *,
    seed: int = DEFAULT_FWHT_SEED,
) -> np.ndarray:
    """Exact orthogonal inverse of `rotate_factorized_q3` (`Q_3` and `H_n` are symmetric orthogonal)."""
    arr = np.asarray(z, dtype=np.float32)
    if arr.ndim < 1:
        raise ValueError(f"Expected >=1D array for rotate_factorized_q3_inverse, got shape {arr.shape}")
    d = validate_v3_dim(int(arr.shape[-1]), rot_mode=ROT_MODE_Q3_FWHT)
    s = _validate_sgha_signs(signs, d, seed)
    if arr.size == 0:
        return np.empty(arr.shape, dtype=np.float32)
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("rotate_factorized_q3_inverse received non-finite input (NaN or Inf)")

    orig_shape = arr.shape
    n = d // 3
    y3 = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1, 3, n)
    n_rows = int(y3.shape[0])
    c = np.float32(-2.0 / 3.0)
    s_blk = (y3[:, 0, :] + y3[:, 1, :] + y3[:, 2, :]) * c
    tmp = np.empty_like(y3)
    tmp[:, 0, :] = y3[:, 0, :] + s_blk
    tmp[:, 1, :] = y3[:, 1, :] + s_blk
    tmp[:, 2, :] = y3[:, 2, :] + s_blk
    out = _fwht_unscaled_pow2_np(tmp.reshape(n_rows * 3, n))
    out *= np.float32(1.0 / math.sqrt(float(n)))
    out_2d = out.reshape(n_rows, d) * s[None, :]
    out_2d += np.float32(0.0)
    return np.ascontiguousarray(out_2d, dtype=np.float32).reshape(orig_shape)


def rotate_paley_h12(
    x: np.ndarray,
    signs: np.ndarray | None = None,
    *,
    seed: int = DEFAULT_FWHT_SEED,
) -> np.ndarray:
    """SGHAQuant signed QR-circulant Paley `H_12 x H_{D/12}` flat-orthogonal rotation (`rotMode=2`).

    Exact crest 1.000, uniform 1.00x block-RMS on sorted PCA. Fail-closed on NaN/Inf; zero-norm -> exact `+0.0`.
    """
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim < 1:
        raise ValueError(f"Expected >=1D array for rotate_paley_h12, got shape {arr.shape}")
    d = validate_v3_dim(int(arr.shape[-1]), rot_mode=ROT_MODE_H12_PALEY_FWHT)
    s = _validate_sgha_signs(signs, d, seed)
    if arr.size == 0:
        return np.empty(arr.shape, dtype=np.float32)
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("rotate_paley_h12 received non-finite input (NaN or Inf)")

    orig_shape = arr.shape
    m = d // 12
    flat = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1, d)
    n_rows = int(flat.shape[0])
    xs = (flat * s[None, :]).reshape(n_rows * 12, m)
    y = _fwht_unscaled_pow2_np(xs).reshape(n_rows, 12, m)
    h12 = _paley_h12_unscaled_np()
    # Apply unscaled +-1 Paley H_12 along axis 1 (12 blocks) and scale once by 1/sqrt(d) for minimum FP32 error.
    out = np.matmul(h12[None, :, :], y)
    out *= np.float32(1.0 / math.sqrt(float(d)))
    out_2d = out.reshape(n_rows, d)
    out_2d += np.float32(0.0)
    return np.ascontiguousarray(out_2d, dtype=np.float32).reshape(orig_shape)


def rotate_paley_h12_inverse(
    z: np.ndarray,
    signs: np.ndarray | None = None,
    *,
    seed: int = DEFAULT_FWHT_SEED,
) -> np.ndarray:
    """Exact orthogonal inverse `(H_12^T x H_{D/12}) @ diag(S)` of `rotate_paley_h12`."""
    arr = np.asarray(z, dtype=np.float32)
    if arr.ndim < 1:
        raise ValueError(f"Expected >=1D array for rotate_paley_h12_inverse, got shape {arr.shape}")
    d = validate_v3_dim(int(arr.shape[-1]), rot_mode=ROT_MODE_H12_PALEY_FWHT)
    s = _validate_sgha_signs(signs, d, seed)
    if arr.size == 0:
        return np.empty(arr.shape, dtype=np.float32)
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("rotate_paley_h12_inverse received non-finite input (NaN or Inf)")

    orig_shape = arr.shape
    m = d // 12
    y = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1, 12, m)
    n_rows = int(y.shape[0])
    h12_t = np.ascontiguousarray(_paley_h12_unscaled_np().T)
    tmp = np.matmul(h12_t[None, :, :], y).reshape(n_rows * 12, m)
    out = _fwht_unscaled_pow2_np(tmp)
    out *= np.float32(1.0 / math.sqrt(float(d)))
    out_2d = out.reshape(n_rows, d) * s[None, :]
    out_2d += np.float32(0.0)
    return np.ascontiguousarray(out_2d, dtype=np.float32).reshape(orig_shape)


def rotate_v3_vectors(
    x: np.ndarray,
    *,
    rot_mode: int = ROT_MODE_FWHT128X2,
    seed: int = DEFAULT_FWHT_SEED,
    r1: np.ndarray | None = None,
    r2: np.ndarray | None = None,
    signs: np.ndarray | None = None,
) -> np.ndarray:
    """Dispatch canonical `.vpack v3` rotation by `rot_mode` (`0, 1, 2, 4`)."""
    rm = validate_rot_mode(rot_mode)
    if rm == ROT_MODE_FWHT128X2:
        return fwht128x2(x, r1, r2, seed=seed)
    if rm == ROT_MODE_Q3_FWHT:
        return rotate_factorized_q3(x, signs, seed=seed)
    if rm == ROT_MODE_H12_PALEY_FWHT:
        return rotate_paley_h12(x, signs, seed=seed)
    # ROT_MODE_FUSED_PCA_ROT (4): rotation already folded offline into pca_proj_f16 (zero runtime FWHT).
    arr = np.ascontiguousarray(x, dtype=np.float32)
    if arr.size > 0 and not bool(np.all(np.isfinite(arr))):
        raise ValueError("rotate_v3_vectors (rot_mode=4) received non-finite input (NaN or Inf)")
    return arr


def fwht128x2_mlx(x: Any, r1: Any, r2: Any, *, chunk_rows: int = 16384) -> Any:
    """GPU 2-pass block-128 FWHT using MLX matmul with orthonormal `H_128`."""
    mx = _resolve_use_metal(True)
    assert mx is not None
    orig_shape = x.shape
    d = validate_v3_dim(int(orig_shape[-1]))
    n_blk = d // 128
    x2 = x.reshape(-1, d).astype(mx.float32)  # guard: allow-fp32
    n_rows = int(x2.shape[0])
    if n_rows == 0:
        return mx.zeros(orig_shape, dtype=mx.float32)  # guard: allow-fp32

    h_mat = mx.array(_h128_matrix_np(), dtype=mx.float32)  # guard: allow-fp32
    out_chunks: list[Any] = []
    for st in range(0, n_rows, chunk_rows):
        ed = min(st + chunk_rows, n_rows)
        xc = x2[st:ed] * r1
        y = mx.matmul(xc.reshape(-1, n_blk, 128), h_mat)
        y = mx.swapaxes(y, -2, -1).reshape(-1, d) * r2
        z = mx.matmul(y.reshape(-1, n_blk, 128), h_mat).reshape(-1, d)
        mx.eval(z)  # guard: allow-eval
        out_chunks.append(z)
    out = out_chunks[0] if len(out_chunks) == 1 else mx.concatenate(out_chunks, axis=0)
    return out.reshape(orig_shape)


# ---------------------------------------------------------------------------
# 2. Codec Bit-Packing, Fitting, Encoding & CPU Reference Scorers
# ---------------------------------------------------------------------------


def pack_sign_bits_u32(x: np.ndarray) -> np.ndarray:
    """Pack `x >= 0` of shape `(..., D)` (`D % 32 == 0`) into `(..., D // 32)` uint32 words."""
    arr = np.asarray(x)
    d = int(arr.shape[-1])
    if d <= 0 or d % 32 != 0:
        raise ValueError(f"Last dim must be a positive multiple of 32, got {d}")
    n_words = d // 32
    if arr.size == 0:
        return np.empty((*arr.shape[:-1], n_words), dtype=np.uint32)
    packed = np.packbits(arr >= 0.0, axis=-1, bitorder="little")
    return np.ascontiguousarray(packed).view("<u4").astype(np.uint32, copy=False)


def unpack_sign_bits_u32(packed_u32: np.ndarray) -> np.ndarray:
    """Unpack `(..., W)` uint32 sign bits back to `(..., W * 32)` float32 in `{-1.0, +1.0}`."""
    w = np.asarray(packed_u32, dtype=np.uint32)
    n_words = int(w.shape[-1])
    if w.size == 0:
        return np.empty((*w.shape[:-1], n_words * 32), dtype=np.float32)
    shifts = np.arange(32, dtype=np.uint32)
    bits = ((w[..., None] >> shifts) & np.uint32(1)).reshape(*w.shape[:-1], n_words * 32)
    return np.where(bits != 0, np.float32(1.0), np.float32(-1.0)).astype(np.float32)


def pack_sign_bits_u32_mlx(x: Any, *, chunk_rows: int = 32768) -> Any:
    """GPU sign-bit packer `(N, D)` -> `(N, D // 32)` uint32."""
    mx = _resolve_use_metal(True)
    assert mx is not None
    n, d = int(x.shape[0]), int(x.shape[1])
    n_words = d // 32
    if n == 0:
        return mx.zeros((0, n_words), dtype=mx.uint32)
    shifts = mx.arange(32, dtype=mx.uint32)
    chunks: list[Any] = []
    for st in range(0, n, chunk_rows):
        ed = min(st + chunk_rows, n)
        b = (x[st:ed] >= 0.0).astype(mx.uint32).reshape(-1, n_words, 32)
        w = mx.sum(b << shifts, axis=-1).astype(mx.uint32)
        mx.eval(w)  # guard: allow-eval
        chunks.append(w)
    return chunks[0] if len(chunks) == 1 else mx.concatenate(chunks, axis=0)


# ---------------------------------------------------------------------------
# 3. Parity-Verified Metal Kernels (Lazily Built When MLX GPU Is Active)
# ---------------------------------------------------------------------------

_METAL_COMMON_HEADER = r"""
#include <metal_stdlib>
using namespace metal;

template <uint LANES>
inline float subwarp_sum_f32(float v) {
    if (LANES == 32u) return simd_sum(v);
    if (LANES >= 16u) v += simd_shuffle_xor(v, 8);
    if (LANES >= 8u)  v += simd_shuffle_xor(v, 4);
    if (LANES >= 4u)  v += simd_shuffle_xor(v, 2);
    if (LANES >= 2u)  v += simd_shuffle_xor(v, 1);
    return v;
}

template <uint LANES>
inline uint subwarp_sum_u32(uint v) {
    if (LANES == 32u) return simd_sum(v);
    if (LANES >= 16u) v += simd_shuffle_xor(v, 8);
    if (LANES >= 8u)  v += simd_shuffle_xor(v, 4);
    if (LANES >= 4u)  v += simd_shuffle_xor(v, 2);
    if (LANES >= 2u)  v += simd_shuffle_xor(v, 1);
    return v;
}

// Conway-Sloane (1982) 16-bit algebraic E_8 decode + shifted-integer dot (0 B codebook)
inline float dot_e8_16b(
    uint code,
    float x0, float x1, float x2, float x3,
    float x4, float x5, float x6, float x7,
    float xsum,
    float shift0, float shift1
) {
    uint p7 = popcount(code & 0x1555u) & 1u;
    uint u0 = (code      ) & 3u;
    uint u1 = (code >>  2) & 3u;
    uint u2 = (code >>  4) & 3u;
    uint u3 = (code >>  6) & 3u;
    uint u4 = (code >>  8) & 3u;
    uint u5 = (code >> 10) & 3u;
    uint u6 = (code >> 12) & 3u;
    uint u7 = (((code >> 14) & 1u) << 1) | p7;
    float sh = (code & 0x8000u) ? shift1 : shift0;
    float d = sh * xsum;
    d = fma(float(u0), x0, d);
    d = fma(float(u1), x1, d);
    d = fma(float(u2), x2, d);
    d = fma(float(u3), x3, d);
    d = fma(float(u4), x4, d);
    d = fma(float(u5), x5, d);
    d = fma(float(u6), x6, d);
    d = fma(float(u7), x7, d);
    return d;
}
"""


def _pad_q32_mx(mx: Any, arr: Any) -> tuple[Any, int]:
    q_toks = int(arr.shape[0])
    if q_toks <= 0 or q_toks > 32:
        raise ValueError(f"Metal MaxSim chunk expects 1 <= Q_toks <= 32, got {q_toks}")
    if q_toks == 32:
        return arr, 32
    pad_shape = (32 - q_toks, *arr.shape[1:])
    return mx.concatenate([arr, mx.zeros(pad_shape, dtype=arr.dtype)], axis=0), q_toks


def _pad_q16_mx(mx: Any, arr: Any) -> tuple[Any, int]:
    q_toks = int(arr.shape[0])
    if q_toks <= 0 or q_toks > 16:
        raise ValueError(f"Metal MaxSim Q16 chunk expects 1 <= Q_toks <= 16, got {q_toks}")
    if q_toks == 16:
        return mx.contiguous(arr), 16
    pad_shape = (16 - q_toks, *arr.shape[1:])
    return mx.concatenate([arr, mx.zeros(pad_shape, dtype=arr.dtype)], axis=0), q_toks


def _pad_q32_batch_mx(mx: Any, arr: Any) -> tuple[Any, int]:
    q_toks = int(arr.shape[1])
    if q_toks <= 0 or q_toks > 32:
        raise ValueError(f"Metal MaxSim Q32 batch chunk expects 1 <= Q_toks <= 32, got {q_toks}")
    if q_toks == 32:
        return mx.contiguous(arr), 32
    pad_shape = (int(arr.shape[0]), 32 - q_toks, *arr.shape[2:])
    return mx.concatenate([arr, mx.zeros(pad_shape, dtype=arr.dtype)], axis=1), q_toks


def _pad_q16_batch_mx(mx: Any, arr: Any) -> tuple[Any, int]:
    return _pad_query_batch_mx(mx, arr, 16)


def _pad_query_batch_mx(mx: Any, arr: Any, width: int) -> tuple[Any, int]:
    q_toks = int(arr.shape[1])
    if q_toks <= 0 or q_toks > width:
        raise ValueError(f"Metal MaxSim Q{width} batch chunk expects 1 <= Q_toks <= {width}, got {q_toks}")
    if q_toks == width:
        return mx.contiguous(arr), width
    pad_shape = (int(arr.shape[0]), width - q_toks, *arr.shape[2:])
    return mx.concatenate([arr, mx.zeros(pad_shape, dtype=arr.dtype)], axis=1), q_toks
