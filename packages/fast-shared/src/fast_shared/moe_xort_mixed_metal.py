"""Unified Offline-Permuted `oMX-XORT` Mixed Hot + XOR-Trellis MoE Metal Runtime.

Supports both uniform XOR-Trellis (`hot_format="none"`, `n_hot == 0`, e.g. `gpt-oss-120b`
`uniform-xort` `32.12 GiB` MVP) and offline-permuted mixed-precision MoE checkpoints
(`[0, n_hot)` hot experts in `"mxfp4"` or `"affine_q4_g64"` | `[n_hot, E)` cold experts in
`xort_g128_v1` `L in {12, 14, 16}`), sharing one exact ABI across `fast-gpt-oss`, `fast-qwen4`,
and `fast-gemma4`.

Tensor & ABI Contract:
  - Cold experts `[n_hot, E)` (`E_cold = E - n_hot`):
      * `packed`: `uint32` `(E_cold, N, n_g128 * 8)` where `n_g128 = ceil(K / 128)`
      * `meta`:   `uint32` `(E_cold, N, n_g128)` with boundary bits `[0..L-3]` and FP16 scale `[16..31]`
  - Hot experts `[0, n_hot)` (`E_hot = n_hot`):
      * `hot_format == "none"`: `n_hot == 0`, hot weight/scale/bias inputs may be `None`.
      * `hot_format == "mxfp4"`: MLX OCP MXFP4 (`group_size=32, bits=4`), `K % 32 == 0`:
          - `w_hot`: `uint32` `(E_hot, N, K // 8)` (8 little-endian E2M1 nibbles/word)
          - `s_hot`: `uint8`  `(E_hot, N, K // 32)` (OCP E8M0 exponent bytes)
      * `hot_format == "affine_q4_g64"`: MLX affine Q4 (`group_size=64, bits=4`), `K % 64 == 0`:
          - `w_hot`: `uint32` `(E_hot, N, K // 8)` (8 little-endian unsigned 4-bit nibbles/word)
          - `s_hot`: `bfloat16`/`float16` `(E_hot, N, K // 64)`
          - `b_hot`: `bfloat16`/`float16` `(E_hot, N, K // 64)`
  - `gate_up` Row Layout (`gu_layout`):
      * `"split"` (default, matching `fast-gpt-oss/model.py`, `fast-qwen4`, `fast-gemma4`):
        `N = 2 * I`, rows `[0 .. I-1]` are `gate_proj` and rows `[I .. 2*I-1]` are `up_proj`.
      * `"interleaved"`:
        `N = 2 * I`, even rows `2*i` are `gate_proj` and odd rows `2*i + 1` are `up_proj`.
  - Activations (`act`):
      * `"clamped_swiglu"`: `g = min(g, limit)`, `u = clamp(u, -limit, limit)`,
        `act = (u + 1.0) * g * sigmoid(alpha * g)` (default `limit=7.0, alpha=1.702`, exact `gpt-oss`).
      * `"swiglu"` (alias `"silu"`): `silu(g) * u`.
      * `"geglu"` (aliases `"gelu"`, `"gelu_approx"`, `"gelu_tanh"`): `gelu_tanh(g) * u`.
  - Biases & Weighted Combine:
      * Optional `gu_bias` `(E, 2*I)` (or separate `gate_bias` `(E, I)` + `up_bias` `(E, I)`) and
        optional `dn_bias` `(E, H)`.
      * When `scores` `(..., top_k)` is provided, combines `(dn + dn_bias) * scores` in FP32 and
        optionally adds to residual `h`, returning `bfloat16` `h` (matching `FastGptOssModel`).

Hardware Safety Invariants:
  - **0 B Mach-O Field-14 stack spill** and **`const_device_violation == False`** on both
    Apple9 (M4) and Apple10 (M5+): all read-only buffer helpers overload `const device` and
    `const constant`, with 0 B threadgroup SRAM and 0 barriers in QMV kernels.
  - **Bounded prefill dequant scratch (`<= 512 MiB` hard cap; `256 MiB` uniform, `128 MiB` mixed
    native hot, `64 MiB` `xort3_g128` hot default):** `B > 1` / prefill NEVER allocates full
    `E`-expert dense dequantization; sparse active experts stay on zero-dequant Metal QMV while
    dense active experts are chunk-dequantized under a shared lazy scratch budget across hot/cold
    and `gate_up`/`down` phases (`<= prefill_dequant_max_bytes`) so `E=128..256, M>=256` never OOMs.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
import math
import os
import struct
import threading
from typing import Any

import numpy as np

from .xor_trellis_metal import (
    DEFAULT_XORT_L,
    FP4_PALETTES,
    MASKS_BY_L,
    PAL16_FP4,
    XORT_G128_PACKED_WORDS,
    XORT_GROUP_SIZE,
    XORT_VALID_DEPTHS,
    _build_pal256_h2_np,
    _get_pal256_f16_dev,
    _select_xort_k_lanes,
    _validate_depth,
    _validate_positive_int,
    dequantize_xor_trellis_metal,
    dequantize_xor_trellis_np,
    validate_xort_g128_tensors,
)
from .xort3_metal import (
    XORT3_G128_PACKED_WORDS,
    _get_pal1024_f16_dev,
    _get_xort3_decode_header,
    dequantize_xort3_g128_np,
    dequantize_xort3_metal,
    validate_xort3_g128_tensors,
)

VALID_HOT_FORMATS: tuple[str, ...] = ("none", "mxfp4", "affine_q4_g64", "xort3_g128")
_NATIVE_GATHER_QMM_HOT_FORMATS: tuple[str, ...] = ("mxfp4", "affine_q4_g64")
VALID_MOE_ACTS: tuple[str, ...] = ("clamped_swiglu", "swiglu", "geglu")
VALID_GU_LAYOUTS: tuple[str, ...] = ("split", "interleaved")

DEFAULT_SWIGLU_LIMIT: float = 7.0
DEFAULT_SWIGLU_ALPHA: float = 1.702
DEFAULT_FUSED_GU_MAX_M: int = 64
_GROUPED_DECODE_NARROW_MAX_TASKS: int = 64
_GROUPED_DECODE_MAX_TASKS: int = 256
DEFAULT_PREFILL_DEQUANT_MIN_M: int = 16
DEFAULT_PREFILL_MIN_TOKS_PER_EXPERT: int = 8
DEFAULT_MIXED_PREFILL_MIN_TOKS_PER_EXPERT: int = 16
DEFAULT_PREFILL_DEQUANT_MAX_BYTES: int = 256 * 1024 * 1024
DEFAULT_MIXED_PREFILL_DEQUANT_MAX_BYTES: int = 128 * 1024 * 1024
DEFAULT_XORT3_PREFILL_DEQUANT_MAX_BYTES: int = 64 * 1024 * 1024
HARD_MAX_PREFILL_DEQUANT_BYTES: int = 512 * 1024 * 1024

# Exact OCP MXFP4 E2M1 16-entry LUT (4-bit nibble -> float32)
E2M1_LUT_NP: np.ndarray = np.array(
    [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ],
    dtype=np.float32,
)
E2M1_LUT_NP.setflags(write=False)


# ---------------------------------------------------------------------------
# 1. Pure-Python / Pure-NumPy Validation & Exact FP32 Reference Oracle
# ---------------------------------------------------------------------------


def normalize_hot_format(hot_format: str | None) -> str:
    if hot_format is None:
        return "none"
    key = str(hot_format).strip().lower()
    if key in ("none", "", "uniform", "uniform_xort", "xort"):
        return "none"
    if key == "mxfp4":
        return "mxfp4"
    if key in ("affine_q4_g64", "q4_g64", "affine_q4", "q4"):
        return "affine_q4_g64"
    if key in ("xort3_g128", "xort3", "xort3_l12", "xort3_g128_v1"):
        return "xort3_g128"
    raise ValueError(
        f"Unsupported hot_format={hot_format!r}; expected one of {VALID_HOT_FORMATS}"
    )


def normalize_moe_act(act: str) -> str:
    key = str(act).strip().lower()
    if key in ("clamped_swiglu", "gpt_oss_swiglu", "gpt_oss"):
        return "clamped_swiglu"
    if key in ("swiglu", "silu"):
        return "swiglu"
    if key in ("geglu", "gelu", "gelu_approx", "gelu_tanh"):
        return "geglu"
    raise ValueError(
        f"Unsupported act={act!r}; expected one of {VALID_MOE_ACTS}"
    )


def normalize_gu_layout(gu_layout: str) -> str:
    key = str(gu_layout).strip().lower()
    if key in VALID_GU_LAYOUTS:
        return key
    raise ValueError(
        f"Unsupported gu_layout={gu_layout!r}; expected one of {VALID_GU_LAYOUTS}"
    )


def _validate_int_not_bool(val: Any, name: str) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"{name} must be an int, got {type(val).__name__}")
    return int(val)


def _validate_bool(val: Any, name: str) -> bool:
    if not isinstance(val, (bool, np.bool_)):
        raise ValueError(f"{name} must be a bool, got {type(val).__name__}")
    return bool(val)


def _validate_max_dequant_bytes(max_bytes: int) -> int:
    val = _validate_int_not_bool(max_bytes, "prefill_dequant_max_bytes")
    if val <= 0:
        raise ValueError(f"prefill_dequant_max_bytes must be > 0, got {val}")
    if val > HARD_MAX_PREFILL_DEQUANT_BYTES:
        raise ValueError(
            f"prefill_dequant_max_bytes={val} exceeds hard ceiling {HARD_MAX_PREFILL_DEQUANT_BYTES} (512 MiB)"
        )
    return val


def validate_prefill_min_toks_per_expert(val: Any) -> int:
    """Validate a non-bool integer `prefill_min_toks_per_expert` value (clamped to `>= 1`)."""
    return max(1, _validate_int_not_bool(val, "prefill_min_toks_per_expert"))


def resolve_prefill_min_toks_per_expert(
    prefill_min_toks_per_expert: int | None,
    *,
    hot_format: str = "none",
    n_hot: int = 0,
) -> int:
    """Resolve minimum routed tokens/expert before dense dequant (`None` -> format default; explicit int preserved).

    When ``prefill_min_toks_per_expert is None``, callers use ``eff_min_toks = 16``
    (``DEFAULT_MIXED_PREFILL_MIN_TOKS_PER_EXPERT``) for mixed / ``xort3_g128`` (``n_hot > 0``)
    per-expert routing (and ``8`` for uniform ``"none"``), while keeping the
    :func:`resolve_prefill_dequant_min_m` entry crossover ``eff_min_m`` anchored at
    ``DEFAULT_PREFILL_MIN_TOKS_PER_EXPERT`` (``8``, e.g. ``256`` on ``256E, top_k=8``
    ``xort3_g128``). Passing an explicit ``int`` preserves it for per-expert routing **and**
    scales ``eff_min_m`` directly in :func:`moe_xort_mixed_qmv` /
    :func:`moe_xort_mixed_switch_glu` (so e.g. ``10**6`` still raises ``eff_min_m`` unless
    ``prefill_dequant_min_m`` is set explicitly).
    """
    if prefill_min_toks_per_expert is not None:
        return validate_prefill_min_toks_per_expert(prefill_min_toks_per_expert)
    nh = _validate_int_not_bool(n_hot, "n_hot")
    if nh > 0 and normalize_hot_format(hot_format) != "none":
        return DEFAULT_MIXED_PREFILL_MIN_TOKS_PER_EXPERT
    return DEFAULT_PREFILL_MIN_TOKS_PER_EXPERT


def resolve_prefill_dequant_max_bytes(
    prefill_dequant_max_bytes: int | None,
    *,
    hot_format: str = "none",
    n_hot: int = 0,
) -> int:
    """Resolve shared prefill dequant scratch budget (`None` -> format default; explicit int preserved)."""
    if prefill_dequant_max_bytes is not None:
        return _validate_max_dequant_bytes(prefill_dequant_max_bytes)
    nh = _validate_int_not_bool(n_hot, "n_hot")
    hfmt = normalize_hot_format(hot_format)
    if nh > 0 and hfmt == "xort3_g128":
        return DEFAULT_XORT3_PREFILL_DEQUANT_MAX_BYTES
    if nh > 0 and hfmt in _NATIVE_GATHER_QMM_HOT_FORMATS:
        return DEFAULT_MIXED_PREFILL_DEQUANT_MAX_BYTES
    return DEFAULT_PREFILL_DEQUANT_MAX_BYTES


def resolve_prefill_dequant_min_m(
    prefill_dequant_min_m: int | None,
    *,
    e_cold: int,
    top_k: int,
    n_hot: int = 0,
    min_toks_per_expert: int = DEFAULT_PREFILL_MIN_TOKS_PER_EXPERT,
    hot_format: str = "none",
) -> int:
    """Resolve `E_cold`-scaled prefill crossover (`None` -> auto; explicit int preserved).

    Native ``mx.gather_qmm`` hot formats (``affine_q4_g64``, ``mxfp4`` with ``n_hot > 0``)
    return ``DEFAULT_PREFILL_DEQUANT_MIN_M`` (16) so ``e_cold`` cancellation does not trap
    hot experts in unsorted QMV at ``M in 16..255`` (sparse cold tails still stay on
    zero-dequant Metal QMV via ``prefill_min_toks_per_expert``).

    ``xort3_g128`` hot experts require dequantization on prefill, so both mixed (``e_cold > 0``)
    and uniform (``e_cold <= 0``) ``xort3_g128`` keep the scaled crossover to avoid premature
    scratch inflation at low ``M``.
    """
    if prefill_dequant_min_m is not None:
        return max(1, int(prefill_dequant_min_m))
    ec = max(0, int(e_cold))
    nh = max(0, int(n_hot))
    tk = max(1, int(top_k))
    mte = max(1, int(min_toks_per_expert))
    hfmt = normalize_hot_format(hot_format)
    if nh > 0 and hfmt in _NATIVE_GATHER_QMM_HOT_FORMATS:
        return DEFAULT_PREFILL_DEQUANT_MIN_M
    if ec <= 0:
        if nh > 0 and hfmt == "xort3_g128":
            return max(DEFAULT_PREFILL_DEQUANT_MIN_M, int(math.ceil(float(mte * nh) / float(tk))))
        return DEFAULT_PREFILL_DEQUANT_MIN_M
    e_tot = max(1, ec + nh)
    p_cold = max(0.05, float(ec) / float(e_tot))
    return max(
        DEFAULT_PREFILL_DEQUANT_MIN_M,
        int(math.ceil(float(mte * ec) / max(1e-6, float(tk) * p_cold))),
    )


def validate_omx_xort_metadata(
    raw_config: Mapping[str, Any],
    *,
    num_layers: int,
    num_experts: int,
    default_act: str = "clamped_swiglu",
) -> dict[str, Any] | None:
    """Fail-closed validation for ``config.json['omx_xort']`` (``omx_xort_v1`` ABI)."""
    omx = raw_config.get("omx_xort")
    if omx is None:
        return None
    if not isinstance(omx, Mapping):
        raise ValueError(f"config.json['omx_xort'] must be a dict, got {type(omx).__name__}")

    fmt = omx.get("format")
    if fmt != "omx_xort_v1":
        raise ValueError(f"Unsupported omx_xort format={fmt!r}; expected 'omx_xort_v1'")

    xort_l = omx.get("xort_L")
    if isinstance(xort_l, bool) or not isinstance(xort_l, int) or xort_l not in XORT_VALID_DEPTHS:
        raise ValueError(f"Invalid omx_xort.xort_L={xort_l!r}; expected one of {XORT_VALID_DEPTHS}")

    hot_format = normalize_hot_format(omx.get("hot_format", "none"))
    gu_layout = normalize_gu_layout(omx.get("gu_layout", "split"))
    act = normalize_moe_act(omx.get("act", default_act))

    n_hot_raw = omx.get("n_hot_per_layer")
    if not isinstance(n_hot_raw, (list, tuple)) or len(n_hot_raw) != int(num_layers):
        raise ValueError(
            f"omx_xort.n_hot_per_layer must be a list of length num_layers={num_layers}, "
            f"got {type(n_hot_raw).__name__} len={len(n_hot_raw) if isinstance(n_hot_raw, (list, tuple)) else 'N/A'}"
        )
    n_hot_per_layer: list[int] = []
    for li, val in enumerate(n_hot_raw):
        if isinstance(val, bool) or not isinstance(val, int) or val < 0 or val > int(num_experts):
            raise ValueError(
                f"Invalid omx_xort.n_hot_per_layer[{li}]={val!r}; expected int in [0, {num_experts}]"
            )
        if val > 0 and hot_format == "none":
            raise ValueError(
                f"omx_xort.n_hot_per_layer[{li}]={val} > 0 requires hot_format != 'none'"
            )
        n_hot_per_layer.append(int(val))

    out = dict(omx)
    out["format"] = "omx_xort_v1"
    out["xort_L"] = int(xort_l)
    out["hot_format"] = hot_format
    out["gu_layout"] = gu_layout
    out["act"] = act
    out["n_hot_per_layer"] = n_hot_per_layer
    return out


def dequantize_mxfp4_np(w_u32: np.ndarray, scales_u8: np.ndarray) -> np.ndarray:
    """Bit-exact pure-NumPy FP32 dequantizer for MLX OCP MXFP4 (`group_size=32, bits=4`)."""
    w_arr = np.ascontiguousarray(w_u32, dtype=np.uint32)
    s_arr = np.ascontiguousarray(scales_u8, dtype=np.uint8)
    if w_arr.ndim < 2 or s_arr.shape[:-1] != w_arr.shape[:-1]:
        raise ValueError(f"Incompatible MXFP4 shapes: weight={w_arr.shape}, scales={s_arr.shape}")
    k_dim = int(w_arr.shape[-1]) * 8
    n_g32 = k_dim // 32
    if k_dim % 32 != 0 or int(s_arr.shape[-1]) != n_g32:
        raise ValueError(
            f"Incompatible MXFP4 K={k_dim} (n_g32={n_g32}) vs scales shape {s_arr.shape}"
        )
    prefix = w_arr.shape[:-1]
    raw_u8 = w_arr.view(np.uint8).reshape(*prefix, n_g32, 16)
    lo = E2M1_LUT_NP[raw_u8 & np.uint8(0x0F)]
    hi = E2M1_LUT_NP[(raw_u8 >> np.uint8(4)) & np.uint8(0x0F)]
    vals = np.stack([lo, hi], axis=-1).reshape(*prefix, n_g32, 32)
    e8m0_u32 = np.where(
        s_arr == np.uint8(0),
        np.uint32(0x00400000),
        s_arr.astype(np.uint32) << np.uint32(23),
    )
    scales_f32 = e8m0_u32.view(np.float32)
    return np.ascontiguousarray((vals * scales_f32[..., None]).reshape(*prefix, k_dim), dtype=np.float32)


def dequantize_affine_q4_g64_np(
    w_u32: np.ndarray,
    scales: np.ndarray,
    biases: np.ndarray,
) -> np.ndarray:
    """Bit-exact pure-NumPy FP32 dequantizer for MLX affine Q4 (`group_size=64, bits=4`)."""
    w_arr = np.ascontiguousarray(w_u32, dtype=np.uint32)
    s_arr = np.asarray(scales, dtype=np.float32)
    b_arr = np.asarray(biases, dtype=np.float32)
    if w_arr.ndim < 2 or s_arr.shape != b_arr.shape or s_arr.shape[:-1] != w_arr.shape[:-1]:
        raise ValueError(
            f"Incompatible affine_q4_g64 shapes: weight={w_arr.shape}, scales={s_arr.shape}, biases={b_arr.shape}"
        )
    k_dim = int(w_arr.shape[-1]) * 8
    n_g64 = k_dim // 64
    if k_dim % 64 != 0 or int(s_arr.shape[-1]) != n_g64:
        raise ValueError(
            f"Incompatible affine_q4_g64 K={k_dim} (n_g64={n_g64}) vs scales shape {s_arr.shape}"
        )
    prefix = w_arr.shape[:-1]
    shifts = (np.arange(8, dtype=np.uint32) * np.uint32(4)).reshape((1,) * w_arr.ndim + (8,))
    nibbles = ((w_arr[..., None] >> shifts) & np.uint32(0xF)).astype(np.float32)
    nibbles = nibbles.reshape(*prefix, n_g64, 64)
    out = nibbles * s_arr[..., None] + b_arr[..., None]
    return np.ascontiguousarray(out.reshape(*prefix, k_dim), dtype=np.float32)


def apply_moe_act_np(
    gu_f32: np.ndarray,
    *,
    act: str = "clamped_swiglu",
    gu_layout: str = "split",
    swiglu_limit: float = DEFAULT_SWIGLU_LIMIT,
    swiglu_alpha: float = DEFAULT_SWIGLU_ALPHA,
) -> np.ndarray:
    """Exact FP32 NumPy reference activation matching Metal fused & unfused kernels."""
    act_n = normalize_moe_act(act)
    lay = normalize_gu_layout(gu_layout)
    arr = np.asarray(gu_f32, dtype=np.float32)
    if arr.shape[-1] % 2 != 0:
        raise ValueError(f"gate_up last dim must be even, got {arr.shape}")
    if lay == "split":
        half_n = int(arr.shape[-1]) // 2
        g = arr[..., :half_n].astype(np.float64)
        u = arr[..., half_n:].astype(np.float64)
    else:
        g = arr[..., 0::2].astype(np.float64)
        u = arr[..., 1::2].astype(np.float64)

    if act_n == "clamped_swiglu":
        gc = np.minimum(g, float(swiglu_limit))
        uc = np.clip(u, -float(swiglu_limit), float(swiglu_limit))
        sig = 1.0 / (1.0 + np.exp(-np.clip(gc * float(swiglu_alpha), -80.0, 80.0)))
        out = (uc + 1.0) * (gc * sig)
    elif act_n == "swiglu":
        sig = 1.0 / (1.0 + np.exp(-np.clip(g, -80.0, 80.0)))
        out = (g * sig) * u
    else:
        inner = 0.7978845608028654 * (g + 0.044715 * (g * g * g))
        out = (0.5 * g * (1.0 + np.tanh(inner))) * u
    return out.astype(np.float32)


def reference_omx_xort_moe_np(
    x: np.ndarray,
    experts: np.ndarray,
    *,
    k_dim: int,
    interm_dim: int,
    n_hot: int = 0,
    hot_format: str = "none",
    L: int = DEFAULT_XORT_L,
    act: str = "clamped_swiglu",
    gu_layout: str = "split",
    swiglu_limit: float = DEFAULT_SWIGLU_LIMIT,
    swiglu_alpha: float = DEFAULT_SWIGLU_ALPHA,
    gu_w_hot: np.ndarray | None = None,
    gu_s_hot: np.ndarray | None = None,
    gu_b_hot: np.ndarray | None = None,
    gu_xort_packed: np.ndarray | None = None,
    gu_xort_meta: np.ndarray | None = None,
    dn_w_hot: np.ndarray | None = None,
    dn_s_hot: np.ndarray | None = None,
    dn_b_hot: np.ndarray | None = None,
    dn_xort_packed: np.ndarray | None = None,
    dn_xort_meta: np.ndarray | None = None,
    gu_bias: np.ndarray | None = None,
    dn_bias: np.ndarray | None = None,
    scores: np.ndarray | None = None,
    residual: np.ndarray | None = None,
) -> np.ndarray:
    """Exact FP32 NumPy reference for offline-permuted `oMX-XORT` MoE SwitchGLU."""
    hfmt = normalize_hot_format(hot_format)
    act_n = normalize_moe_act(act)
    lay = normalize_gu_layout(gu_layout)
    depth = _validate_depth(L)
    k_i = _validate_positive_int(k_dim, "k_dim")
    i_i = _validate_positive_int(interm_dim, "interm_dim")
    nh = int(n_hot)

    x_f32 = np.asarray(x, dtype=np.float32)
    eids = np.asarray(experts, dtype=np.int64)
    top_k = int(eids.shape[-1])
    x_2d = x_f32.reshape(-1, k_i)
    eids_2d = eids.reshape(-1, top_k)
    m_tok = int(x_2d.shape[0])

    # Dequantize only experts referenced by `experts` so E=128 references stay fast and bounded
    uniq_e = sorted(set(int(e) for e in eids_2d.reshape(-1).tolist()))
    gu_map: dict[int, np.ndarray] = {}
    dn_map: dict[int, np.ndarray] = {}
    for e in uniq_e:
        if e < nh:
            if hfmt == "mxfp4":
                assert gu_w_hot is not None and gu_s_hot is not None
                assert dn_w_hot is not None and dn_s_hot is not None
                gu_map[e] = dequantize_mxfp4_np(gu_w_hot[e : e + 1], gu_s_hot[e : e + 1])[0]
                dn_map[e] = dequantize_mxfp4_np(dn_w_hot[e : e + 1], dn_s_hot[e : e + 1])[0]
            elif hfmt == "affine_q4_g64":
                assert gu_w_hot is not None and gu_s_hot is not None and gu_b_hot is not None
                assert dn_w_hot is not None and dn_s_hot is not None and dn_b_hot is not None
                gu_map[e] = dequantize_affine_q4_g64_np(
                    gu_w_hot[e : e + 1], gu_s_hot[e : e + 1], gu_b_hot[e : e + 1]
                )[0]
                dn_map[e] = dequantize_affine_q4_g64_np(
                    dn_w_hot[e : e + 1], dn_s_hot[e : e + 1], dn_b_hot[e : e + 1]
                )[0]
            elif hfmt == "xort3_g128":
                assert gu_w_hot is not None and gu_s_hot is not None
                assert dn_w_hot is not None and dn_s_hot is not None
                gu_map[e] = dequantize_xort3_g128_np(
                    gu_w_hot[e : e + 1], gu_s_hot[e : e + 1], K=k_i
                )[0]
                dn_map[e] = dequantize_xort3_g128_np(
                    dn_w_hot[e : e + 1], dn_s_hot[e : e + 1], K=i_i
                )[0]
            else:
                raise ValueError(f"Expert {e} < n_hot={nh} requires hot_format != 'none'")
        else:
            ce = e - nh
            assert gu_xort_packed is not None and gu_xort_meta is not None
            assert dn_xort_packed is not None and dn_xort_meta is not None
            gu_map[e] = dequantize_xor_trellis_np(
                gu_xort_packed[ce : ce + 1], gu_xort_meta[ce : ce + 1], K=k_i, L=depth
            )[0]
            dn_map[e] = dequantize_xor_trellis_np(
                dn_xort_packed[ce : ce + 1], dn_xort_meta[ce : ce + 1], K=i_i, L=depth
            )[0]

    gu_b_np = None if gu_bias is None else np.asarray(gu_bias, dtype=np.float32)
    dn_b_np = None if dn_bias is None else np.asarray(dn_bias, dtype=np.float32)

    out_per_exp = np.empty((m_tok, top_k, k_i), dtype=np.float32)
    for t in range(m_tok):
        xt = x_2d[t]
        for s in range(top_k):
            e = int(eids_2d[t, s])
            gu = xt @ gu_map[e].T
            if gu_b_np is not None:
                gu = gu + gu_b_np[e]
            mid = apply_moe_act_np(
                gu,
                act=act_n,
                gu_layout=lay,
                swiglu_limit=swiglu_limit,
                swiglu_alpha=swiglu_alpha,
            )
            dn = mid @ dn_map[e].T
            if dn_b_np is not None:
                dn = dn + dn_b_np[e]
            out_per_exp[t, s] = dn

    if scores is None:
        return out_per_exp.reshape(*eids.shape, k_i)

    sc_f32 = np.asarray(scores, dtype=np.float32).reshape(m_tok, top_k, 1)
    comb = np.sum(out_per_exp * sc_f32, axis=1).reshape(*eids.shape[:-1], k_i)
    if residual is not None:
        comb = np.asarray(residual, dtype=np.float32) + comb
    return comb.astype(np.float32)


# ---------------------------------------------------------------------------
# 2. Lazy MLX Helpers & `const_device`-Safe Zero-Spill Metal Header
# ---------------------------------------------------------------------------

_MX_MOD: Any | None = None
_METAL_AVAILABLE: bool | None = None
_DTYPE_TAG_MAP: dict[Any, str] | None = None
_PARAMS_CACHE_MAX: int = 512
_LHS_REPEAT_CACHE_MAX: int = 128
_PARAMS_CACHE_LOCK = threading.Lock()
_LHS_REPEAT_CACHE_LOCK = threading.Lock()
_PARAMS_CACHE: OrderedDict[tuple[int, ...], Any] = OrderedDict()
_LHS_REPEAT_CACHE: OrderedDict[tuple[int, int], Any] = OrderedDict()
_OMX_QMV_KERNELS: dict[tuple[Any, ...], Any] = {}
_OMX_FUSED_GU_KERNELS: dict[tuple[Any, ...], Any] = {}
_COMPILED_ACT_CACHE: dict[tuple[Any, ...], Any] = {}
_COMPILED_COMBINE_CACHE: dict[bool, Any] = {}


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


def _metal_active(mx: Any | None = None) -> bool:
    val = os.environ.get("FAST_SILICON_CPU_ONLY", "").strip().lower()
    if val in ("1", "true", "yes", "on"):
        return False
    val2 = os.environ.get("FAST_SILICON_DISABLE_OMX_XORT_METAL", "").strip().lower()
    if val2 in ("1", "true", "yes", "on"):
        return False
    if mx is None:
        mx = _import_mlx()
    global _METAL_AVAILABLE
    if _METAL_AVAILABLE is None:
        _METAL_AVAILABLE = bool(mx.metal.is_available())
    return _METAL_AVAILABLE and mx.default_device() == mx.gpu


_MAX_SINGLE_LAUNCH_EXACT_TASKS: int = 65535


def can_single_launch_exact_omx(
    mx: Any,
    *,
    weights: Any,
    x_dtype: Any,
    m_tasks: int,
) -> bool:
    """Return whether ``exact=True`` can run in one ungrouped Metal QMV launch at 0.0 ULP.

    Mirrors the low-batch QMV gate in :func:`moe_xort_mixed_switch_glu` and checks the
    actual loaded cold XORT tensors rather than ``num_experts - n_hot``.
    """
    tasks = _validate_int_not_bool(m_tasks, "m_tasks")
    if tasks <= 0 or tasks > _MAX_SINGLE_LAUNCH_EXACT_TASKS:
        return False
    if not _metal_active(mx):
        return False
    hfmt = normalize_hot_format(weights.hot_format)
    if x_dtype == mx.float32 and hfmt == "xort3_g128":
        return False
    gu_xp = weights.gu_xort_packed
    gu_xm = weights.gu_xort_meta
    has_cold = gu_xp is not None and gu_xm is not None and gu_xp.ndim >= 1 and int(gu_xp.shape[0]) > 0
    return has_cold or hfmt == "xort3_g128"


def supports_windowed_xort_prefill(mx: Any) -> bool:
    """Only the M4 Pro Metal path has end-to-end parity and timing coverage."""
    return _metal_active(mx) and mx.device_info().get("device_name") == "Apple M4 Pro"


def _dtype_tag(mx: Any, dtype: Any) -> str:
    if _DTYPE_TAG_MAP is not None:
        tag = _DTYPE_TAG_MAP.get(dtype)
        if tag is not None:
            return tag
    if dtype == mx.float16:
        return "f16"
    if dtype == mx.bfloat16:
        return "bf16"
    if dtype == mx.float32:
        return "f32"
    raise ValueError(f"Unsupported float dtype {dtype}; expected float16, bfloat16, or float32")


def _f32_to_u32_bits(val: float) -> int:
    return int(struct.unpack("<I", struct.pack("<f", float(val)))[0])


def _get_u32_params(mx: Any, *vals: int) -> Any:
    key = tuple(int(v) for v in vals)
    with _PARAMS_CACHE_LOCK:
        arr = _PARAMS_CACHE.get(key)
        if arr is not None:
            _PARAMS_CACHE.move_to_end(key)
            return arr
    arr = mx.array(list(key), dtype=mx.uint32)
    mx.eval(arr)  # guard: allow-eval
    with _PARAMS_CACHE_LOCK:
        _PARAMS_CACHE[key] = arr
        _PARAMS_CACHE.move_to_end(key)
        while len(_PARAMS_CACHE) > _PARAMS_CACHE_MAX:
            _PARAMS_CACHE.popitem(last=False)
    return arr


def _get_lhs_repeat(mx: Any, b_dim: int, top_k: int) -> Any:
    key = (int(b_dim), int(top_k))
    with _LHS_REPEAT_CACHE_LOCK:
        arr = _LHS_REPEAT_CACHE.get(key)
        if arr is not None:
            _LHS_REPEAT_CACHE.move_to_end(key)
            return arr
    arr = mx.repeat(mx.arange(b_dim, dtype=mx.uint32), top_k)
    mx.eval(arr)  # guard: allow-eval
    with _LHS_REPEAT_CACHE_LOCK:
        _LHS_REPEAT_CACHE[key] = arr
        _LHS_REPEAT_CACHE.move_to_end(key)
        while len(_LHS_REPEAT_CACHE) > _LHS_REPEAT_CACHE_MAX:
            _LHS_REPEAT_CACHE.popitem(last=False)
    return arr


_OMX_XORT_HEADER = r"""
#include <metal_stdlib>
using namespace metal;

// Overloaded `device`/`constant` pointer adapters (zero `const_device_violation` on <= 4 KiB buffers)
inline const device uint4* _as_u32x4(const device uint* p) { return (const device uint4*)p; }
inline const constant uint4* _as_u32x4(const constant uint* p) { return (const constant uint4*)p; }
inline const device half2* _as_h2(const device half* p) { return (const device half2*)p; }
inline const constant half2* _as_h2(const constant half* p) { return (const constant half2*)p; }

inline float4 _load_x4(const device half* p) {
    half4 h = *(const device half4*)p;
    return float4(float(h.x), float(h.y), float(h.z), float(h.w));
}
inline float4 _load_x4(const constant half* p) {
    half4 h = *(const constant half4*)p;
    return float4(float(h.x), float(h.y), float(h.z), float(h.w));
}
inline float4 _load_x4(const device bfloat16_t* p) {
    uint2 raw = *(const device uint2*)p;
    return float4(
        as_type<float>(raw.x << 16),
        as_type<float>(raw.x & 0xFFFF0000u),
        as_type<float>(raw.y << 16),
        as_type<float>(raw.y & 0xFFFF0000u)
    );
}
inline float4 _load_x4(const constant bfloat16_t* p) {
    uint2 raw = *(const constant uint2*)p;
    return float4(
        as_type<float>(raw.x << 16),
        as_type<float>(raw.x & 0xFFFF0000u),
        as_type<float>(raw.y << 16),
        as_type<float>(raw.y & 0xFFFF0000u)
    );
}
inline float4 _load_x4(const device float* p) { return *(const device float4*)p; }
inline float4 _load_x4(const constant float* p) { return *(const constant float4*)p; }

template <typename XPtr>
inline float4 _load_x4_masked(XPtr x_base, uint col, uint K) {
    if (((K & 3u) == 0u) && (col + 4u <= K)) {
        return _load_x4(x_base + col);
    }
    return float4(
        (col + 0u < K) ? float(x_base[col + 0u]) : 0.0f,
        (col + 1u < K) ? float(x_base[col + 1u]) : 0.0f,
        (col + 2u < K) ? float(x_base[col + 2u]) : 0.0f,
        (col + 3u < K) ? float(x_base[col + 3u]) : 0.0f
    );
}

// Exact OCP MXFP4 E2M1 LUT & E8M0 scale decoder
constant half kOMX_E2M1_LUT[16] = {
    0.0h,  0.5h,  1.0h,  1.5h,  2.0h,  3.0h,  4.0h,  6.0h,
   -0.0h, -0.5h, -1.0h, -1.5h, -2.0h, -3.0h, -4.0h, -6.0h
};

inline float4 _unpack4_e2m1_f4(uint packed16) {
    return float4(
        float(kOMX_E2M1_LUT[(packed16      ) & 0xFu]),
        float(kOMX_E2M1_LUT[(packed16 >>  4) & 0xFu]),
        float(kOMX_E2M1_LUT[(packed16 >>  8) & 0xFu]),
        float(kOMX_E2M1_LUT[(packed16 >> 12) & 0xFu])
    );
}

inline float _e8m0_to_float(uchar s) {
    return (s == 0u) ? as_type<float>(0x00400000u) : as_type<float>(uint(s) << 23);
}

template <typename XPtr>
inline float _dot_mxfp4_32(uint4 w128, uchar e8m0, XPtr x_blk) {
    float4 acc = float4(0.0f);
    acc = fma(_unpack4_e2m1_f4(w128.x & 0xFFFFu), _load_x4(x_blk +  0u), acc);
    acc = fma(_unpack4_e2m1_f4(w128.x >> 16),     _load_x4(x_blk +  4u), acc);
    acc = fma(_unpack4_e2m1_f4(w128.y & 0xFFFFu), _load_x4(x_blk +  8u), acc);
    acc = fma(_unpack4_e2m1_f4(w128.y >> 16),     _load_x4(x_blk + 12u), acc);
    acc = fma(_unpack4_e2m1_f4(w128.z & 0xFFFFu), _load_x4(x_blk + 16u), acc);
    acc = fma(_unpack4_e2m1_f4(w128.z >> 16),     _load_x4(x_blk + 20u), acc);
    acc = fma(_unpack4_e2m1_f4(w128.w & 0xFFFFu), _load_x4(x_blk + 24u), acc);
    acc = fma(_unpack4_e2m1_f4(w128.w >> 16),     _load_x4(x_blk + 28u), acc);
    return ((acc.x + acc.y) + (acc.z + acc.w)) * _e8m0_to_float(e8m0);
}

inline float4 _unpack4_u4_f4(uint packed16) {
    return float4(
        float((packed16      ) & 0xFu),
        float((packed16 >>  4) & 0xFu),
        float((packed16 >>  8) & 0xFu),
        float((packed16 >> 12) & 0xFu)
    );
}

inline float _dot_u4_16_x(uint2 w64, float4 x0, float4 x1, float4 x2, float4 x3) {
    float4 acc = float4(0.0f);
    acc = fma(_unpack4_u4_f4(w64.x & 0xFFFFu), x0, acc);
    acc = fma(_unpack4_u4_f4(w64.x >> 16),     x1, acc);
    acc = fma(_unpack4_u4_f4(w64.y & 0xFFFFu), x2, acc);
    acc = fma(_unpack4_u4_f4(w64.y >> 16),     x3, acc);
    return (acc.x + acc.y) + (acc.z + acc.w);
}

inline const device uint2* _as_u32x2(const device uint* p) { return (const device uint2*)p; }
inline const constant uint2* _as_u32x2(const constant uint* p) { return (const constant uint2*)p; }

// Word-parallel u64 funnel-shift XOR-Trellis decoders (exact match to xor_trellis_metal.py)
inline void _omx_xort_u64_l16(uint w_lo, uint w_hi, thread uint& P, thread uint& Bp) {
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
}

inline void _omx_xort_u64_l14(uint w_lo, uint w_hi, thread uint& P, thread uint& Bp) {
    ulong S = ulong(w_lo) | (ulong(w_hi) << 32u);
    P = uint(S >> 2u) ^ uint(S >> 5u) ^ uint(S >> 9u);
    uint t7_11 = uint(S >> 7u) ^ uint(S >> 11u);
    uint q0 = uint(S >> 4u) ^ uint(S >> 13u) ^ t7_11;
    uint q1 = uint(S >> 1u) ^ t7_11;
    Bp = w_lo ^ ((q0 & 0x55555555u) | (q1 & 0xAAAAAAAAu));
}

inline void _omx_xort_u64_l12(uint w_lo, uint w_hi, thread uint& P, thread uint& Bp) {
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
}

inline float _act_clamped_swiglu_f32(float g, float u, float limit, float alpha) {
    float gc = min(g, limit);
    float uc = clamp(u, -limit, limit);
    return (uc + 1.0f) * (gc / (1.0f + metal::precise::exp(-gc * alpha)));
}

inline float _act_swiglu_f32(float g, float u) {
    return (g / (1.0f + metal::precise::exp(-g))) * u;
}

inline float _act_geglu_f32(float g, float u) {
    float g3 = g * g * g;
    float inner = 0.7978845608028654f * metal::fma(0.044715f, g3, g);
    return (0.5f * g * (1.0f + metal::tanh(inner))) * u;
}
"""


def _build_omx_xort3_header() -> str:
    """Append `xort3_metal` decode helpers (no duplicate tables/polynomials)."""
    x3_hdr = _get_xort3_decode_header()
    body_lines = [
        ln
        for ln in x3_hdr.splitlines()
        if ln.strip() not in ("#include <metal_stdlib>", "using namespace metal;")
    ]
    return _OMX_XORT_HEADER + "\n" + "\n".join(body_lines) + "\n"


_OMX_XORT3_HEADER: str = _build_omx_xort3_header()


# ---------------------------------------------------------------------------
# 3. Code Generators for Zero-Spill Mixed Hot + XORT QMV & Fused Gate-Up-Act
# ---------------------------------------------------------------------------


def _emit_xort_loop_body(
    *,
    L: int,
    row_vars: tuple[str, ...],
    acc_vars: tuple[str, ...],
    groups_per_step: int,
    k_mod64: bool,
    eid_expr: str,
    n_expr: str,
    task_suffixes: tuple[str, ...] = ("",),
    pal_expr: str = "_as_h2(pal_dev)",
    use_xoff: bool = False,
) -> str:
    """Emit zero-spill `xort_g128` accumulation loop for 1 or 2 rows."""
    # Tasks sharing a weight block retain independent FP32 accumulators.
    if not k_mod64 and task_suffixes != ("",):
        raise ValueError("Grouped XORT decode requires K divisible by 64")
    wfn = f"_omx_xort_u64_l{L}"
    bmask_hex = {16: "0x3FFFu", 14: "0xFFFu", 12: "0x3FFu"}[L]
    rn = len(row_vars)
    lines: list[str] = [
        f"        const uint cid = {eid_expr};",
        f"        auto w_exp = packed + (size_t)cid * ((size_t){n_expr} * n_g128 * 8u);",
        f"        auto meta_exp = meta + (size_t)cid * ((size_t){n_expr} * n_g128);",
        f"        auto pal2 = {pal_expr};",
    ]
    comps = ("x", "y", "z", "w")
    if k_mod64:
        if groups_per_step <= 0 or (groups_per_step & (groups_per_step - 1)) != 0:
            raise ValueError(f"groups_per_step must be a positive power of 2, got {groups_per_step}")
        compact_wi = (len(task_suffixes) > 1) or (pal_expr == "pal_tg")
        # Fast branchless full-step loop: every lane is guaranteed strictly in-bounds
        # (`g < (K >> 7)` -> all 128 cols < K), eliminating `g_clamped`, `g_mask`, and `if`.
        lines.extend(
            [
                f"        uint full_end = (K >> 7) & ~({groups_per_step}u - 1u);",
                f"        for (uint g_base = 0u; g_base < full_end; g_base += {groups_per_step}u) {{",
                "            uint g = g_base + g_in_step;",
                "            uint col_base = g * 128u + sub2 * 64u;",
            ]
        )
        if not use_xoff:
            for t in task_suffixes:
                lines.append(f"            auto x_lane{t} = x_ptr{t} + col_base;")
        if compact_wi and rn > 1 and task_suffixes == ("",):
            # Sequential per-row shift-register loop keeps mixed xort3+xort2 at 0 B spill
            # (x stays in a single 128 B L1 line) with bit-exact FP32 `dot4` order.
            for r in range(rn):
                rv, av = row_vars[r], acc_vars[r]
                lines.extend(
                    [
                        "            {",
                        f"                auto p_0 = w_exp + ((size_t){rv} * n_g128 + g) * 8u;",
                        "                uint4 qv_0 = *(_as_u32x4(p_0) + sub2);",
                        "                uint cw0 = qv_0.x, cw1 = qv_0.y, cw2 = qv_0.z, cw3 = qv_0.w;",
                        f"                uint meta_0 = meta_exp[(size_t){rv} * n_g128 + g];",
                        "                uint peer_w0 = simd_shuffle_xor(cw0, 1u);",
                        f"                uint wnext = (sub2 == 0u) ? peer_w0 : (meta_0 & {bmask_hex});",
                        "                float sc_0 = float(as_type<half>(ushort(meta_0 >> 16)));",
                        "                float4 dot4 = float4(0.0f);",
                        "                #pragma clang loop unroll(disable)",
                        "                for (uint wi = 0u; wi < 4u; ++wi) {",
                        "                    uint w_off = wi << 4;",
                        f"                    uint P, Bp; {wfn}(cw0, cw1, P, Bp);",
                        "                    cw0 = cw1; cw1 = cw2; cw2 = cw3; cw3 = wnext;",
                        "                    uint ie_u = (P & 0x0F0F0F0Fu) | ((Bp & 0x0F0F0F0Fu) << 4u);",
                        "                    uint io_u = ((P >> 4u) & 0x0F0F0F0Fu) | (Bp & 0xF0F0F0F0u);",
                        "                    #pragma clang loop unroll(disable)",
                        "                    for (uint ci = 0u; ci < 4u; ++ci) {",
                        "                        uint sh = ci * 8u;",
                        "                        half2 a = pal2[(ie_u >> sh) & 0xFFu];",
                        "                        half2 b = pal2[(io_u >> sh) & 0xFFu];",
                        "                        dot4 = fma(float4(float(a.x), float(a.y), float(b.x), float(b.y)), "
                        "_load_x4(x_lane + w_off + ci * 4u), dot4);",
                        "                    }",
                        "                }",
                        f"                {av} = fma((dot4.x + dot4.y) + (dot4.z + dot4.w), sc_0, {av});",
                        "            }",
                    ]
                )
        else:
            for r in range(rn):
                rv = row_vars[r]
                lines.append(f"            auto p_{r} = w_exp + ((size_t){rv} * n_g128 + g) * 8u;")
                lines.append(f"            uint4 qv_{r} = *(_as_u32x4(p_{r}) + sub2);")
                if compact_wi:
                    lines.append(f"            uint cw0_{r} = qv_{r}.x, cw1_{r} = qv_{r}.y, cw2_{r} = qv_{r}.z, cw3_{r} = qv_{r}.w;")
                else:
                    lines.append(f"            uint w0_{r} = qv_{r}.x, w1_{r} = qv_{r}.y, w2_{r} = qv_{r}.z, w3_{r} = qv_{r}.w;")
                lines.append(f"            uint meta_{r} = meta_exp[(size_t){rv} * n_g128 + g];")
                w0_sym = f"cw0_{r}" if compact_wi else f"w0_{r}"
                lines.append(f"            uint peer_w0_{r} = simd_shuffle_xor({w0_sym}, 1u);")
                lines.append(f"            uint wnext_{r} = (sub2 == 0u) ? peer_w0_{r} : (meta_{r} & {bmask_hex});")
                lines.append(f"            float sc_{r} = float(as_type<half>(ushort(meta_{r} >> 16)));")
                for t in task_suffixes:
                    lines.append(f"            float4 dot4_{r}{t} = float4(0.0f);")
            if compact_wi:
                lines.append("            #pragma clang loop unroll(disable)")
                lines.append("            for (uint wi = 0u; wi < 4u; ++wi) {")
                lines.append("                uint w_off = wi << 4;")
                for r in range(rn):
                    lines.append(f"                uint P_{r}, Bp_{r}; {wfn}(cw0_{r}, cw1_{r}, P_{r}, Bp_{r});")
                    lines.append(f"                cw0_{r} = cw1_{r}; cw1_{r} = cw2_{r}; cw2_{r} = cw3_{r}; cw3_{r} = wnext_{r};")
                    lines.append(
                        f"                uint ie_u_{r} = (P_{r} & 0x0F0F0F0Fu) | ((Bp_{r} & 0x0F0F0F0Fu) << 4u);"
                    )
                    lines.append(
                        f"                uint io_u_{r} = ((P_{r} >> 4u) & 0x0F0F0F0Fu) | (Bp_{r} & 0xF0F0F0F0u);"
                    )
                lines.append("                #pragma clang loop unroll(disable)")
                lines.append("                for (uint ci = 0u; ci < 4u; ++ci) {")
                lines.append("                    uint sh = ci * 8u;")
                lines.append("                    uint off = w_off + ci * 4u;")
                if rn == 1 and len(task_suffixes) > 1:
                    lines.append("                    half2 a_0 = pal2[(ie_u_0 >> sh) & 0xFFu]; half2 b_0 = pal2[(io_u_0 >> sh) & 0xFFu];")
                    lines.append("                    float4 wv_0 = float4(float(a_0.x), float(a_0.y), float(b_0.x), float(b_0.y));")
                    for t in task_suffixes:
                        xp = f"x + (size_t(xoff{t}) + (col_base + off))" if use_xoff else f"x_lane{t} + off"
                        lines.append(f"                    dot4_0{t} = fma(wv_0, _load_x4({xp}), dot4_0{t});")
                else:
                    for t in task_suffixes:
                        xp = f"x + (size_t(xoff{t}) + (col_base + off))" if use_xoff else f"x_lane{t} + off"
                        lines.append(f"                    float4 xv{t} = _load_x4({xp});")
                    for r in range(rn):
                        lines.append(f"                    half2 a_{r} = pal2[(ie_u_{r} >> sh) & 0xFFu]; half2 b_{r} = pal2[(io_u_{r} >> sh) & 0xFFu];")
                        for t in task_suffixes:
                            lines.append(
                                f"                    dot4_{r}{t} = fma(float4(float(a_{r}.x), float(a_{r}.y), "
                                f"float(b_{r}.x), float(b_{r}.y)), xv{t}, dot4_{r}{t});"
                            )
                lines.append("                }")
                lines.append("            }")
            else:
                for wi in range(4):
                    lines.append(f"            {{ // w{wi}")
                    for r in range(rn):
                        w_lo = f"w{wi}_{r}"
                        w_hi = f"w{wi + 1}_{r}" if wi < 3 else f"wnext_{r}"
                        lines.append(f"                uint P_{r}, Bp_{r}; {wfn}({w_lo}, {w_hi}, P_{r}, Bp_{r});")
                        lines.append(
                            f"                uchar4 ie_{r} = as_type<uchar4>((P_{r} & 0x0F0F0F0Fu) | ((Bp_{r} & 0x0F0F0F0Fu) << 4u));"
                        )
                        lines.append(
                            f"                uchar4 io_{r} = as_type<uchar4>(((P_{r} >> 4u) & 0x0F0F0F0Fu) | (Bp_{r} & 0xF0F0F0F0u));"
                        )
                    for ci in range(4):
                        col_off = wi * 16 + ci * 4
                        cc = comps[ci]
                        lines.append("                {")
                        for t in task_suffixes:
                            xp = f"x + (size_t(xoff{t}) + (col_base + {col_off}u))" if use_xoff else f"x_lane{t} + {col_off}u"
                            lines.append(f"                    float4 xv{t} = _load_x4({xp});")
                        for r in range(rn):
                            lines.append(f"                    half2 a_{r} = pal2[ie_{r}.{cc}]; half2 b_{r} = pal2[io_{r}.{cc}];")
                            for t in task_suffixes:
                                lines.append(
                                    f"                    dot4_{r}{t} = fma(float4(float(a_{r}.x), float(a_{r}.y), "
                                    f"float(b_{r}.x), float(b_{r}.y)), xv{t}, dot4_{r}{t});"
                                )
                        lines.append("                }")
                    lines.append("            }")
            for r in range(rn):
                for t in task_suffixes:
                    dot = f"dot4_{r}{t}"
                    av = acc_vars[r] + t
                    lines.append(f"            float ds_{r}{t} = ({dot}.x + {dot}.y) + ({dot}.z + {dot}.w);")
                    lines.append(f"            {av} = fma(ds_{r}{t}, sc_{r}, {av});")
        lines.append("        }")

        # Single guarded trailing step (at most 1 iteration when K is not a multiple of
        # `groups_per_step * 128`). Uses shift-register `wi` loop + unrolled `ci=0..3`
        # (matching `xor_trellis_metal.py:1173`) for 0 B stack spill and full speed,
        # guarded by `if (col_base < K)` to prevent IEEE-754 `Inf * 0.0f -> NaN`.
        lines.extend(
            [
                "        if (full_end < n_g128) {",
                "            uint g = full_end + g_in_step;",
                "            uint g_clamped = (g < n_g128) ? g : 0u;",
            ]
        )
        for r in range(rn):
            rv = row_vars[r]
            lines.append(
                f"            uint peer_w0_{r} = simd_shuffle_xor((w_exp + ((size_t){rv} * n_g128 + g_clamped) * 8u)[sub2 * 4u], 1u);"
            )
        lines.append("            uint col_base = g * 128u + sub2 * 64u;")
        lines.append("            if (col_base < K) {")
        if not use_xoff:
            for t in task_suffixes:
                lines.append(f"                auto x_lane{t} = x_ptr{t} + col_base;")
        if compact_wi and rn > 1 and task_suffixes == ("",):
            for r in range(rn):
                rv, av = row_vars[r], acc_vars[r]
                lines.extend(
                    [
                        "                {",
                        f"                    auto p_0 = w_exp + ((size_t){rv} * n_g128 + g) * 8u;",
                        "                    uint4 qv_0 = *(_as_u32x4(p_0) + sub2);",
                        "                    uint cw0 = qv_0.x, cw1 = qv_0.y, cw2 = qv_0.z, cw3 = qv_0.w;",
                        f"                    uint meta_0 = meta_exp[(size_t){rv} * n_g128 + g];",
                        f"                    uint wnext = (sub2 == 0u) ? peer_w0_{r} : (meta_0 & {bmask_hex});",
                        "                    float sc_0 = float(as_type<half>(ushort(meta_0 >> 16)));",
                        "                    float4 dot4 = float4(0.0f);",
                        "                    #pragma clang loop unroll(disable)",
                        "                    for (uint wi = 0u; wi < 4u; ++wi) {",
                        "                        uint w_off = wi << 4;",
                        f"                        uint P, Bp; {wfn}(cw0, cw1, P, Bp);",
                        "                        cw0 = cw1; cw1 = cw2; cw2 = cw3; cw3 = wnext;",
                        "                        uint ie_u = (P & 0x0F0F0F0Fu) | ((Bp & 0x0F0F0F0Fu) << 4u);",
                        "                        uint io_u = ((P >> 4u) & 0x0F0F0F0Fu) | (Bp & 0xF0F0F0F0u);",
                        "                        #pragma clang loop unroll(disable)",
                        "                        for (uint ci = 0u; ci < 4u; ++ci) {",
                        "                            uint sh = ci * 8u;",
                        "                            half2 a = pal2[(ie_u >> sh) & 0xFFu];",
                        "                            half2 b = pal2[(io_u >> sh) & 0xFFu];",
                        "                            dot4 = fma(float4(float(a.x), float(a.y), float(b.x), float(b.y)), "
                        "_load_x4(x_lane + w_off + ci * 4u), dot4);",
                        "                        }",
                        "                    }",
                        f"                    {av} = fma((dot4.x + dot4.y) + (dot4.z + dot4.w), sc_0, {av});",
                        "                }",
                    ]
                )
        else:
            for r in range(rn):
                rv = row_vars[r]
                lines.append(f"                auto p_{r} = w_exp + ((size_t){rv} * n_g128 + g) * 8u;")
                lines.append(f"                uint4 qv_{r} = *(_as_u32x4(p_{r}) + sub2);")
                lines.append(f"                uint cw0_{r} = qv_{r}.x, cw1_{r} = qv_{r}.y, cw2_{r} = qv_{r}.z, cw3_{r} = qv_{r}.w;")
                lines.append(f"                uint meta_{r} = meta_exp[(size_t){rv} * n_g128 + g];")
                lines.append(f"                uint wnext_{r} = (sub2 == 0u) ? peer_w0_{r} : (meta_{r} & {bmask_hex});")
                lines.append(f"                float sc_{r} = float(as_type<half>(ushort(meta_{r} >> 16)));")
                for t in task_suffixes:
                    lines.append(f"                float4 dot4_{r}{t} = float4(0.0f);")
            lines.append("                #pragma clang loop unroll(disable)")
            lines.append("                for (uint wi = 0u; wi < 4u; ++wi) {")
            lines.append("                    uint w_off = wi << 4;")
            for r in range(rn):
                lines.append(f"                    uint P_{r}, Bp_{r}; {wfn}(cw0_{r}, cw1_{r}, P_{r}, Bp_{r});")
                lines.append(f"                    cw0_{r} = cw1_{r}; cw1_{r} = cw2_{r}; cw2_{r} = cw3_{r}; cw3_{r} = wnext_{r};")
                lines.append(
                    f"                    uchar4 ie_{r} = as_type<uchar4>((P_{r} & 0x0F0F0F0Fu) | ((Bp_{r} & 0x0F0F0F0Fu) << 4u));"
                )
                lines.append(
                    f"                    uchar4 io_{r} = as_type<uchar4>(((P_{r} >> 4u) & 0x0F0F0F0Fu) | (Bp_{r} & 0xF0F0F0F0u));"
                )
            if compact_wi and rn == 1 and len(task_suffixes) > 1:
                lines.append("                    uint ie_u_0 = as_type<uint>(ie_0), io_u_0 = as_type<uint>(io_0);")
                lines.append("                    #pragma clang loop unroll(disable)")
                lines.append("                    for (uint ci = 0u; ci < 4u; ++ci) {")
                lines.append("                        uint sh = ci * 8u; uint off = w_off + ci * 4u;")
                lines.append("                        half2 a_0 = pal2[(ie_u_0 >> sh) & 0xFFu]; half2 b_0 = pal2[(io_u_0 >> sh) & 0xFFu];")
                lines.append("                        float4 wv_0 = float4(float(a_0.x), float(a_0.y), float(b_0.x), float(b_0.y));")
                for t in task_suffixes:
                    xp = f"x + (size_t(xoff{t}) + (col_base + off))" if use_xoff else f"x_lane{t} + off"
                    lines.append(f"                        dot4_0{t} = fma(wv_0, _load_x4({xp}), dot4_0{t});")
                lines.append("                    }")
            else:
                for ci in range(4):
                    cc = comps[ci]
                    lines.append("                    {")
                    for t in task_suffixes:
                        xp = f"x + (size_t(xoff{t}) + (col_base + w_off + {ci * 4}u))" if use_xoff else f"x_lane{t} + w_off + {ci * 4}u"
                        lines.append(f"                        float4 xv{t} = _load_x4({xp});")
                    for r in range(rn):
                        lines.append(f"                        half2 a_{r} = pal2[ie_{r}.{cc}]; half2 b_{r} = pal2[io_{r}.{cc}];")
                        for t in task_suffixes:
                            lines.append(
                                f"                        dot4_{r}{t} = fma(float4(float(a_{r}.x), float(a_{r}.y), "
                                f"float(b_{r}.x), float(b_{r}.y)), xv{t}, dot4_{r}{t});"
                            )
                    lines.append("                    }")
            lines.append("                }")
            for r in range(rn):
                for t in task_suffixes:
                    dot = f"dot4_{r}{t}"
                    av = acc_vars[r] + t
                    lines.append(f"                float ds_{r}{t} = ({dot}.x + {dot}.y) + ({dot}.z + {dot}.w);")
                    lines.append(f"                {av} = fma(ds_{r}{t}, sc_{r}, {av});")
        lines.append("            }")
        lines.append("        }")
    else:
        # Compact non-unrolled loop for arbitrary K % 64 != 0 (0 B register spill)
        lines.extend(
            [
                f"        for (uint g_base = 0u; g_base < n_g128; g_base += {groups_per_step}u) {{",
                "            uint g = g_base + g_in_step;",
                "            uint g_clamped = (g < n_g128) ? g : 0u;",
            ]
        )
        for r in range(rn):
            rv = row_vars[r]
            lines.append(
                f"            uint peer_w0_{r} = simd_shuffle_xor((w_exp + ((size_t){rv} * n_g128 + g_clamped) * 8u)[sub2 * 4u], 1u);"
            )
        lines.append("            uint col_base = g * 128u + sub2 * 64u;")
        lines.append("            if (col_base < K) {")
        for r in range(rn):
            rv = row_vars[r]
            lines.append(f"                auto p_{r} = w_exp + ((size_t){rv} * n_g128 + g) * 8u;")
            lines.append(f"                uint4 qv_{r} = *(_as_u32x4(p_{r}) + sub2);")
            lines.append(f"                uint w0_{r} = qv_{r}.x, w1_{r} = qv_{r}.y, w2_{r} = qv_{r}.z, w3_{r} = qv_{r}.w;")
            lines.append(f"                uint meta_{r} = meta_exp[(size_t){rv} * n_g128 + g];")
            lines.append(f"                uint wnext_{r} = (sub2 == 0u) ? peer_w0_{r} : (meta_{r} & {bmask_hex});")
            lines.append(f"                float sc_{r} = float(as_type<half>(ushort(meta_{r} >> 16)));")
            lines.append(f"                float4 dot4_{r} = float4(0.0f);")
        lines.append("                for (uint wi = 0u; wi < 4u; ++wi) {")
        lines.append("                    uint w_col = col_base + wi * 16u;")
        for r in range(rn):
            lines.append(
                f"                    uint wlo_{r} = (wi == 0u) ? w0_{r} : ((wi == 1u) ? w1_{r} : ((wi == 2u) ? w2_{r} : w3_{r}));"
            )
            lines.append(
                f"                    uint whi_{r} = (wi == 0u) ? w1_{r} : ((wi == 1u) ? w2_{r} : ((wi == 2u) ? w3_{r} : wnext_{r}));"
            )
            lines.append(f"                    uint P_{r}, Bp_{r}; {wfn}(wlo_{r}, whi_{r}, P_{r}, Bp_{r});")
            lines.append(
                f"                    uint ie_u_{r} = (P_{r} & 0x0F0F0F0Fu) | ((Bp_{r} & 0x0F0F0F0Fu) << 4u);"
            )
            lines.append(
                f"                    uint io_u_{r} = ((P_{r} >> 4u) & 0x0F0F0F0Fu) | (Bp_{r} & 0xF0F0F0F0u);"
            )
        lines.append("                    for (uint ci = 0u; ci < 4u; ++ci) {")
        lines.append("                        uint sh = ci * 8u;")
        lines.append("                        float4 xv = _load_x4_masked(x_ptr, w_col + ci * 4u, K);")
        for r in range(rn):
            lines.append(
                f"                        half2 a_{r} = pal2[(ie_u_{r} >> sh) & 0xFFu];"
                f" half2 b_{r} = pal2[(io_u_{r} >> sh) & 0xFFu];"
            )
            lines.append(
                f"                        dot4_{r} = fma(float4(float(a_{r}.x), float(a_{r}.y), float(b_{r}.x), float(b_{r}.y)), xv, dot4_{r});"
            )
        lines.append("                    }")
        lines.append("                }")
        for r in range(rn):
            av = acc_vars[r]
            lines.append(f"                float ds_{r} = (dot4_{r}.x + dot4_{r}.y) + (dot4_{r}.z + dot4_{r}.w);")
            lines.append(f"                {av} = fma(ds_{r}, sc_{r}, {av});")
        lines.append("            }")
        lines.append("        }")
    return "\n".join(lines)


def _emit_pal_tg_prologue(tg_threads: int, *, has_cold: bool) -> str:
    """Emit exact 4 KiB TG-aliased `pal_tg[1024]` cooperative load + unconditional barrier."""
    if has_cold:
        return (
            "    threadgroup half2 pal_tg[1024];\n"
            "    if (eid < n_hot) {\n"
            f"        for (uint i = tid_in_tg; i < 1024u; i += {tg_threads}u) {{\n"
            "            pal_tg[i] = x3_load_h2(pal3_dev, i);\n"
            "        }\n"
            "    } else {\n"
            f"        for (uint i = tid_in_tg; i < 256u; i += {tg_threads}u) {{\n"
            "            pal_tg[i] = x3_load_h2(pal_dev, i);\n"
            "        }\n"
            "    }\n"
            "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        )
    return (
        "    threadgroup half2 pal_tg[1024];\n"
        f"    for (uint i = tid_in_tg; i < 1024u; i += {tg_threads}u) {{\n"
        "        pal_tg[i] = x3_load_h2(pal3_dev, i);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    )


def _emit_xort3_shift_block(
    rn: int,
    task_suffixes: tuple[str, ...],
    *,
    masked: bool,
    ind: str,
    use_xoff: bool = False,
    single_dh: bool = False,
) -> list[str]:
    """Emit non-unrolled `wi=0..3` shift-register `xort3_g128` (`ub2_L12`) dot-product loop."""
    comps = ("x", "y", "z", "w")
    lines: list[str] = [
        f"{ind}#pragma clang loop unroll(disable)",
        f"{ind}for (uint wi = 0u; wi < 4u; ++wi) {{",
        f"{ind}    uint w_off = wi << 4;",
    ]
    for r in range(rn):
        lines.extend(
            [
                f"{ind}    uint P_{r}, Bp_{r}; xort3_u64_l12(cw0_{r}, cw1_{r}, P_{r}, Bp_{r});",
                f"{ind}    uint B2p_{r} = cb0_{r} & 0xFFFFu;",
                f"{ind}    cw0_{r} = cw1_{r}; cw1_{r} = cw2_{r}; cw2_{r} = cw3_{r}; cw3_{r} = wnext_{r};",
                f"{ind}    cb0_{r} = (cb0_{r} >> 16u) | (cb1_{r} << 16u); cb1_{r} >>= 16u;",
                f"{ind}    uchar4 ie_{r} = as_type<uchar4>((P_{r} & 0x0F0F0F0Fu) | ((Bp_{r} & 0x0F0F0F0Fu) << 4u));",
                f"{ind}    uchar4 io_{r} = as_type<uchar4>(((P_{r} >> 4u) & 0x0F0F0F0Fu) | (Bp_{r} & 0xF0F0F0F0u));",
            ]
        )
    for ci in range(4):
        cc = comps[ci]
        sh_e, sh_o = ci * 4, ci * 4 + 2
        lines.append(f"{ind}    {{")
        if rn == 1:
            b2_e = "(B2p_0 & 3u)" if sh_e == 0 else f"((B2p_0 >> {sh_e}u) & 3u)"
            b2_o = f"((B2p_0 >> {sh_o}u) & 3u)"
            lines.append(f"{ind}        half2 a_0 = pal_tg[uint(ie_0.{cc}) | ({b2_e} << 8u)];")
            lines.append(f"{ind}        half2 b_0 = pal_tg[uint(io_0.{cc}) | ({b2_o} << 8u)];")
            for t in task_suffixes:
                if masked:
                    x_expr = f"half4(_load_x4_masked(x_ptr{t}, col_base + w_off + {ci * 4}u, K))"
                elif use_xoff:
                    x_expr = f"x3_load_h4(x + (size_t(xoff{t}) + (col_base + w_off + {ci * 4}u)))"
                else:
                    x_expr = f"x3_load_h4(x_lane{t} + w_off + {ci * 4}u)"
                if single_dh:
                    lines.append(
                        f"{ind}        {{ half4 xh = {x_expr};"
                        f" dh0_0{t} = fma(a_0, xh.xy, fma(b_0, xh.zw, dh0_0{t})); }}"
                    )
                else:
                    lines.append(
                        f"{ind}        {{ half4 xh = {x_expr};"
                        f" dh0_0{t} = fma(a_0, xh.xy, dh0_0{t});"
                        f" dh1_0{t} = fma(b_0, xh.zw, dh1_0{t}); }}"
                    )
        else:
            for t in task_suffixes:
                if masked:
                    x_expr = f"half4(_load_x4_masked(x_ptr{t}, col_base + w_off + {ci * 4}u, K))"
                elif use_xoff:
                    x_expr = f"x3_load_h4(x + (size_t(xoff{t}) + (col_base + w_off + {ci * 4}u)))"
                else:
                    x_expr = f"x3_load_h4(x_lane{t} + w_off + {ci * 4}u)"
                lines.append(f"{ind}        half4 xh{t} = {x_expr};")
            for r in range(rn):
                b2_e = f"(B2p_{r} & 3u)" if sh_e == 0 else f"((B2p_{r} >> {sh_e}u) & 3u)"
                b2_o = f"((B2p_{r} >> {sh_o}u) & 3u)"
                lines.append(
                    f"{ind}        half2 a_{r} = pal_tg[uint(ie_{r}.{cc}) | ({b2_e} << 8u)];"
                    f" half2 b_{r} = pal_tg[uint(io_{r}.{cc}) | ({b2_o} << 8u)];"
                )
                for t in task_suffixes:
                    lines.append(
                        f"{ind}        dh0_{r}{t} = fma(a_{r}, xh{t}.xy, dh0_{r}{t});"
                        f" dh1_{r}{t} = fma(b_{r}, xh{t}.zw, dh1_{r}{t});"
                    )
        lines.append(f"{ind}    }}")
    lines.append(f"{ind}}}")
    return lines


def _emit_xort3_loop_body(
    *,
    row_vars: tuple[str, ...],
    acc_vars: tuple[str, ...],
    groups_per_step: int,
    k_mod64: bool,
    n_expr: str,
    task_suffixes: tuple[str, ...] = ("",),
    use_xoff: bool = False,
) -> str:
    """Emit zero-spill `xort3_g128` (`ub2_L12`) loop using `pal_tg[1024]` and `fs-xh68` trailing-K guards."""
    if not k_mod64 and task_suffixes != ("",):
        raise ValueError("Grouped xort3_g128 decode requires K divisible by 64")
    if groups_per_step <= 0 or (groups_per_step & (groups_per_step - 1)) != 0:
        raise ValueError(f"groups_per_step must be a positive power of 2, got {groups_per_step}")
    rn = len(row_vars)
    single_dh = len(task_suffixes) > 1
    lines: list[str] = [
        f"        auto w_h_exp = w_hot + (size_t)eid * ((size_t){n_expr} * n_g128 * 12u);",
        f"        auto s_h_exp = s_hot + (size_t)eid * ((size_t){n_expr} * n_g128);",
    ]

    def _emit_single_row(ind: str, r: int, *, hoisted_peer: bool, masked: bool) -> None:
        rv = row_vars[r]
        av_base = acc_vars[r]
        lines.append(f"{ind}{{")
        ri = ind + "    "
        lines.append(f"{ri}auto p_0 = w_h_exp + ((size_t){rv} * n_g128 + g) * 12u;")
        lines.append(f"{ri}uint4 qv_0 = x3_load_u4(p_0, sub2);")
        lines.append(f"{ri}uint2 bv_0 = x3_load_u2(p_0 + 8u, sub2);")
        lines.append(f"{ri}uint cw0_0 = qv_0.x, cw1_0 = qv_0.y, cw2_0 = qv_0.z, cw3_0 = qv_0.w;")
        lines.append(f"{ri}uint cb0_0 = bv_0.x, cb1_0 = bv_0.y;")
        lines.append(f"{ri}uint mw_0 = s_h_exp[(size_t){rv} * n_g128 + g];")
        if hoisted_peer:
            lines.append(f"{ri}uint wnext_0 = (sub2 == 0u) ? peer_w0_{r} : (mw_0 & 0x3FFu);")
        else:
            lines.append(f"{ri}uint peer_w0_0 = simd_shuffle_xor(cw0_0, 1u);")
            lines.append(f"{ri}uint wnext_0 = (sub2 == 0u) ? peer_w0_0 : (mw_0 & 0x3FFu);")
        lines.append(f"{ri}float sc_0 = float(as_type<half>(ushort(mw_0 >> 16)));")
        for t in task_suffixes:
            if single_dh:
                lines.append(f"{ri}half2 dh0_0{t} = half2(0.0h);")
            else:
                lines.append(f"{ri}half2 dh0_0{t} = half2(0.0h), dh1_0{t} = half2(0.0h);")
        lines.extend(
            _emit_xort3_shift_block(1, task_suffixes, masked=masked, ind=ri, use_xoff=use_xoff, single_dh=single_dh)
        )
        for t in task_suffixes:
            av = av_base + t
            if single_dh:
                lines.append(f"{ri}{av} = fma(float(dh0_0{t}.x) + float(dh0_0{t}.y), sc_0, {av});")
            else:
                lines.append(
                    f"{ri}{av} = fma((float(dh0_0{t}.x) + float(dh0_0{t}.y)) + "
                    f"(float(dh1_0{t}.x) + float(dh1_0{t}.y)), sc_0, {av});"
                )
        lines.append(f"{ind}}}")

    def _emit_group_body(ind: str, *, hoisted_peer: bool, masked: bool) -> None:
        if not masked and not use_xoff:
            for t in task_suffixes:
                lines.append(f"{ind}auto x_lane{t} = x_ptr{t} + col_base;")
        # Process each output row sequentially in its own scope (x stays in 128 B L1 line)
        # so multi-row shift-register state never overlaps -> 0 B spill in mixed xort3+xort2.
        for r in range(rn):
            _emit_single_row(ind, r, hoisted_peer=hoisted_peer, masked=masked)

    if k_mod64:
        lines.extend(
            [
                f"        uint full_end = (K >> 7) & ~({groups_per_step}u - 1u);",
                f"        for (uint g_base = 0u; g_base < full_end; g_base += {groups_per_step}u) {{",
                "            uint g = g_base + g_in_step;",
                "            uint col_base = g * 128u + sub2 * 64u;",
            ]
        )
        _emit_group_body("            ", hoisted_peer=False, masked=False)
        lines.extend(
            [
                "        }",
                "        if (full_end < n_g128) {",
                "            uint g = full_end + g_in_step;",
                "            uint g_clamped = (g < n_g128) ? g : 0u;",
            ]
        )
        for r in range(rn):
            rv = row_vars[r]
            lines.append(
                f"            uint peer_w0_{r} = simd_shuffle_xor("
                f"(w_h_exp + ((size_t){rv} * n_g128 + g_clamped) * 12u)[sub2 * 4u], 1u);"
            )
        lines.append("            uint col_base = g * 128u + sub2 * 64u;")
        lines.append("            if (col_base < K) {")
        _emit_group_body("                ", hoisted_peer=True, masked=False)
        lines.append("            }")
        lines.append("        }")
    else:
        lines.extend(
            [
                f"        for (uint g_base = 0u; g_base < n_g128; g_base += {groups_per_step}u) {{",
                "            uint g = g_base + g_in_step;",
                "            uint g_clamped = (g < n_g128) ? g : 0u;",
            ]
        )
        for r in range(rn):
            rv = row_vars[r]
            lines.append(
                f"            uint peer_w0_{r} = simd_shuffle_xor("
                f"(w_h_exp + ((size_t){rv} * n_g128 + g_clamped) * 12u)[sub2 * 4u], 1u);"
            )
        lines.append("            uint col_base = g * 128u + sub2 * 64u;")
        lines.append("            if (col_base < K) {")
        _emit_group_body("                ", hoisted_peer=True, masked=True)
        lines.append("            }")
        lines.append("        }")
    return "\n".join(lines)


def _emit_hot_loop_body(
    *,
    hot_format: str,
    row_vars: tuple[str, ...],
    acc_vars: tuple[str, ...],
    groups_per_step: int,
    n_expr: str,
    task_suffixes: tuple[str, ...] = ("",),
    use_xoff: bool = False,
) -> str:
    """Emit zero-SRAM hot-expert accumulation loop (`mxfp4` or `affine_q4_g64`) on 64-weight lanes."""
    rn = len(row_vars)
    if hot_format == "mxfp4":
        lines = [
            "        const uint n_g32 = K >> 5;",
            f"        auto w_h_exp = _as_u32x4(w_hot + (size_t)eid * ((size_t){n_expr} * n_g32 * 4u));",
            f"        auto s_h_exp = s_hot + (size_t)eid * ((size_t){n_expr} * n_g32);",
            f"        for (uint g_base = 0u; g_base < n_g128; g_base += {groups_per_step}u) {{",
        ]
        if len(task_suffixes) > 1:
            lines.extend(
                [
                    "            uint blk0 = (g_base + g_in_step) * 4u + sub2 * 2u;",
                    "            #pragma clang loop unroll(disable)",
                    "            for (uint bi = 0u; bi < 2u; ++bi) {",
                    "                uint blk = blk0 + bi;",
                    "                if (blk < n_g32) {",
                ]
            )
            for r in range(rn):
                rv, av = row_vars[r], acc_vars[r]
                lines.append(f"                    size_t idx_{r} = (size_t){rv} * n_g32 + blk;")
                lines.append(f"                    uint4 wv_{r} = w_h_exp[idx_{r}];")
                lines.append(f"                    float sc_{r} = _e8m0_to_float(s_h_exp[idx_{r}]);")
                lines.append(f"                    uint cw0_{r} = wv_{r}.x, cw1_{r} = wv_{r}.y, cw2_{r} = wv_{r}.z, cw3_{r} = wv_{r}.w;")
                lines.append("                    #pragma clang loop unroll(disable)")
                lines.append("                    for (uint wi = 0u; wi < 4u; ++wi) {")
                lines.append(f"                        uint ww = cw0_{r}; cw0_{r} = cw1_{r}; cw1_{r} = cw2_{r}; cw2_{r} = cw3_{r};")
                lines.append("                        float4 u0 = _unpack4_e2m1_f4(ww & 0xFFFFu);")
                lines.append("                        float4 u1 = _unpack4_e2m1_f4(ww >> 16);")
                lines.append("                        uint off = blk * 32u + wi * 8u;")
                for t in task_suffixes:
                    xp = f"x + (size_t(xoff{t}) + off)" if use_xoff else f"x_ptr{t} + off"
                    lines.append(
                        f"                        {{ float4 d = fma(u1, _load_x4(({xp}) + 4u), u0 * _load_x4({xp}));"
                        f" {av}{t} = fma((d.x + d.y) + (d.z + d.w), sc_{r}, {av}{t}); }}"
                    )
                lines.append("                    }")
            lines.extend(["                }", "            }", "        }"])
            return "\n".join(lines)

        lines.extend(
            [
                "            uint blk0 = (g_base + g_in_step) * 4u + sub2 * 2u;",
                "            if (blk0 < n_g32) {",
            ]
        )
        for r in range(rn):
            rv, av = row_vars[r], acc_vars[r]
            lines.append(f"                size_t idx0_{r} = (size_t){rv} * n_g32 + blk0;")
            lines.append(f"                uint4 w0_{r} = w_h_exp[idx0_{r}]; uchar s0_{r} = s_h_exp[idx0_{r}];")
            for t in task_suffixes:
                xp = f"x + (size_t(xoff{t}) + blk0 * 32u)" if use_xoff else f"x_ptr{t} + blk0 * 32u"
                lines.append(f"                {av}{t} += _dot_mxfp4_32(w0_{r}, s0_{r}, {xp});")
        lines.append("            }")
        lines.append("            uint blk1 = blk0 + 1u;")
        lines.append("            if (blk1 < n_g32) {")
        for r in range(rn):
            rv, av = row_vars[r], acc_vars[r]
            lines.append(f"                size_t idx1_{r} = (size_t){rv} * n_g32 + blk1;")
            lines.append(f"                uint4 w1_{r} = w_h_exp[idx1_{r}]; uchar s1_{r} = s_h_exp[idx1_{r}];")
            for t in task_suffixes:
                xp = f"x + (size_t(xoff{t}) + blk1 * 32u)" if use_xoff else f"x_ptr{t} + blk1 * 32u"
                lines.append(f"                {av}{t} += _dot_mxfp4_32(w1_{r}, s1_{r}, {xp});")
        lines.append("            }")
        lines.append("        }")
        return "\n".join(lines)

    if hot_format == "affine_q4_g64":
        lines = [
            "        const uint n_g64 = K >> 6;",
            f"        auto w_h_exp = _as_u32x2(w_hot + (size_t)eid * ((size_t){n_expr} * n_g64 * 8u));",
            f"        auto s_h_exp = s_hot + (size_t)eid * ((size_t){n_expr} * n_g64);",
            f"        auto b_h_exp = b_hot + (size_t)eid * ((size_t){n_expr} * n_g64);",
            f"        for (uint g_base = 0u; g_base < n_g128; g_base += {groups_per_step}u) {{",
            "            uint blk = (g_base + g_in_step) * 2u + sub2;",
            "            if (blk < n_g64) {",
        ]
        inline_scale = len(task_suffixes) > 1
        for r in range(rn):
            rv = row_vars[r]
            lines.append(f"                size_t gidx_{r} = (size_t){rv} * n_g64 + blk;")
            lines.append(f"                size_t wbase_{r} = gidx_{r} * 4u;")
            if inline_scale:
                lines.append(
                    f"                float sv_{r} = float(s_h_exp[gidx_{r}]); float bv_{r} = float(b_h_exp[gidx_{r}]);"
                )
            else:
                for t in task_suffixes:
                    lines.append(f"                float dq_{r}{t} = 0.0f;")
        if not inline_scale:
            for t in task_suffixes:
                lines.append(f"                float sx_blk{t} = 0.0f;")
        lines.append("                #pragma clang loop unroll(disable)")
        lines.append("                for (uint c = 0u; c < 4u; ++c) {")
        for r in range(rn):
            lines.append(f"                    uint2 wc_{r} = w_h_exp[wbase_{r} + c];")
        for t in task_suffixes:
            xp = f"x + (size_t(xoff{t}) + (blk * 64u + c * 16u))" if use_xoff else f"x_ptr{t} + blk * 64u + c * 16u"
            lines.append("                    {")
            lines.append(f"                        auto xc = {xp};")
            lines.append("                        float4 x0 = _load_x4(xc + 0u), x1 = _load_x4(xc + 4u);")
            lines.append("                        float4 x2 = _load_x4(xc + 8u), x3 = _load_x4(xc + 12u);")
            lines.append("                        float4 sx4 = (x0 + x1) + (x2 + x3);")
            if inline_scale:
                lines.append("                        float sx_c = (sx4.x + sx4.y) + (sx4.z + sx4.w);")
                for r in range(rn):
                    av = acc_vars[r]
                    lines.append(
                        f"                        {av}{t} = fma(sv_{r}, _dot_u4_16_x(wc_{r}, x0, x1, x2, x3), "
                        f"fma(bv_{r}, sx_c, {av}{t}));"
                    )
            else:
                lines.append(f"                        sx_blk{t} += (sx4.x + sx4.y) + (sx4.z + sx4.w);")
                for r in range(rn):
                    lines.append(f"                        dq_{r}{t} += _dot_u4_16_x(wc_{r}, x0, x1, x2, x3);")
            lines.append("                    }")
        lines.append("                }")
        if not inline_scale:
            for r in range(rn):
                av = acc_vars[r]
                lines.append(f"                float sv_{r} = float(s_h_exp[gidx_{r}]); float bv_{r} = float(b_h_exp[gidx_{r}]);")
                for t in task_suffixes:
                    lines.append(f"                {av}{t} = fma(sv_{r}, dq_{r}{t}, fma(bv_{r}, sx_blk{t}, {av}{t}));")
        lines.append("            }")
        lines.append("        }")
        return "\n".join(lines)

    raise ValueError(f"Unsupported hot_format={hot_format!r}")


def _emit_k_reduce(acc_vars: tuple[str, ...], k_lanes: int) -> str:
    if k_lanes == 32:
        return "\n".join(f"    {av} = simd_sum({av});" for av in acc_vars)
    lines: list[str] = []
    step = k_lanes >> 1
    while step >= 1:
        for av in acc_vars:
            lines.append(f"    {av} += simd_shuffle_xor({av}, {step});")
        step >>= 1
    return "\n".join(lines)


def _get_omx_xort_qmv_kernel(
    mx: Any,
    *,
    L: int,
    hot_format: str,
    k_lanes: int,
    rn: int,
    tg_simds: int,
    k_mod64: bool,
    has_bias: bool,
    dtype_tag: str,
    has_cold: bool = True,
) -> Any:
    if not has_cold and hot_format != "xort3_g128":
        raise ValueError("has_cold=False is only supported for hot_format='xort3_g128'")
    key = (L, hot_format, k_lanes, rn, tg_simds, k_mod64, has_bias, dtype_tag, has_cold)
    kern = _OMX_QMV_KERNELS.get(key)
    if kern is not None:
        return kern

    subs_per_simd = 32 // k_lanes
    k_lanes_shift = int(math.log2(k_lanes))
    groups_per_step = k_lanes // 2

    row_vars = tuple(f"r{r}_idx" for r in range(rn))
    acc_vars = tuple(f"acc{r}" for r in range(rn))
    row_decls = "\n".join(f"    uint r{r}_idx = min(row0 + {r}u, N - 1u);" for r in range(rn))
    acc_decls = "    float " + ", ".join(f"acc{r} = 0.0f" for r in range(rn)) + ";"
    pal_prologue = ""
    header = _OMX_XORT_HEADER

    if hot_format == "none":
        in_names = ["x", "packed", "meta", "pal_dev"]
        if has_bias:
            in_names.append("bias")
        in_names.extend(["lhs_indices", "rhs_indices", "params"])
        body_code = _emit_xort_loop_body(
            L=L,
            row_vars=row_vars,
            acc_vars=acc_vars,
            groups_per_step=groups_per_step,
            k_mod64=k_mod64,
            eid_expr="eid",
            n_expr="N",
        )
    elif hot_format == "mxfp4":
        in_names = ["x", "w_hot", "s_hot", "packed", "meta", "pal_dev"]
        if has_bias:
            in_names.append("bias")
        in_names.extend(["lhs_indices", "rhs_indices", "params"])
        hot_code = _emit_hot_loop_body(
            hot_format="mxfp4",
            row_vars=row_vars,
            acc_vars=acc_vars,
            groups_per_step=groups_per_step,
            n_expr="N",
        )
        cold_code = _emit_xort_loop_body(
            L=L,
            row_vars=row_vars,
            acc_vars=acc_vars,
            groups_per_step=groups_per_step,
            k_mod64=k_mod64,
            eid_expr="eid - n_hot",
            n_expr="N",
        )
        body_code = f"    if (eid < n_hot) {{\n{hot_code}\n    }} else {{\n{cold_code}\n    }}"
    elif hot_format == "affine_q4_g64":
        in_names = ["x", "w_hot", "s_hot", "b_hot", "packed", "meta", "pal_dev"]
        if has_bias:
            in_names.append("bias")
        in_names.extend(["lhs_indices", "rhs_indices", "params"])
        hot_code = _emit_hot_loop_body(
            hot_format="affine_q4_g64",
            row_vars=row_vars,
            acc_vars=acc_vars,
            groups_per_step=groups_per_step,
            n_expr="N",
        )
        cold_code = _emit_xort_loop_body(
            L=L,
            row_vars=row_vars,
            acc_vars=acc_vars,
            groups_per_step=groups_per_step,
            k_mod64=k_mod64,
            eid_expr="eid - n_hot",
            n_expr="N",
        )
        body_code = f"    if (eid < n_hot) {{\n{hot_code}\n    }} else {{\n{cold_code}\n    }}"
    elif hot_format == "xort3_g128":
        header = _OMX_XORT3_HEADER
        pal_prologue = _emit_pal_tg_prologue(tg_simds * 32, has_cold=has_cold)
        in_names = ["x", "w_hot", "s_hot", "pal3_dev"]
        if has_cold:
            in_names.extend(["packed", "meta", "pal_dev"])
        if has_bias:
            in_names.append("bias")
        in_names.extend(["lhs_indices", "rhs_indices", "params"])
        hot_code = _emit_xort3_loop_body(
            row_vars=row_vars,
            acc_vars=acc_vars,
            groups_per_step=groups_per_step,
            k_mod64=k_mod64,
            n_expr="N",
        )
        if has_cold:
            cold_code = _emit_xort_loop_body(
                L=L,
                row_vars=row_vars,
                acc_vars=acc_vars,
                groups_per_step=groups_per_step,
                k_mod64=k_mod64,
                eid_expr="eid - n_hot",
                n_expr="N",
                pal_expr="pal_tg",
            )
            body_code = f"    if (eid < n_hot) {{\n{hot_code}\n    }} else {{\n{cold_code}\n    }}"
        else:
            body_code = hot_code
    else:
        raise ValueError(f"Unsupported hot_format={hot_format!r}")

    reduce_code = _emit_k_reduce(acc_vars, k_lanes)
    store_lines: list[str] = []
    for r in range(rn):
        if has_bias:
            store_lines.append(
                f"        if (row0 + {r}u < N) y_ptr[row0 + {r}u] = static_cast<T>(acc{r} + float(bias[(size_t)eid * N + row0 + {r}u]));"
            )
        else:
            store_lines.append(
                f"        if (row0 + {r}u < N) y_ptr[row0 + {r}u] = static_cast<T>(acc{r});"
            )

    src = f"""
    constexpr uint K_LANES = {k_lanes}u;
    constexpr uint SUBS_PER_SIMD = {subs_per_simd}u;
    constexpr uint RN = {rn}u;

    uint N = params[0];
    uint K = params[1];
    uint M_tasks = params[2];
    uint n_hot = params[3];
    (void)n_hot;
    uint task_idx = threadgroup_position_in_grid.y;
    if (task_idx >= M_tasks) return;

    uint tid_in_tg = thread_position_in_threadgroup.x;
    uint simd_id = tid_in_tg >> 5;
    uint lane = thread_index_in_simdgroup;
    uint lane_k = lane & (K_LANES - 1u);
    uint sub_in_simd = lane >> {k_lanes_shift}u;

    uint tok = lhs_indices[task_idx];
    uint eid = rhs_indices[task_idx];
{pal_prologue}    uint row_block = (threadgroup_position_in_grid.x * {tg_simds}u + simd_id) * SUBS_PER_SIMD + sub_in_simd;
    uint row0 = row_block * RN;
{row_decls}
    uint n_g128 = (K + 127u) >> 7;
    uint sub2 = lane_k & 1u;
    uint g_in_step = lane_k >> 1;
    auto x_ptr = x + (size_t)tok * K;
{acc_decls}
{body_code}
{reduce_code}
    if (lane_k == 0u && row0 < N) {{
        device T* y_ptr = out + (size_t)task_idx * N;
{chr(10).join(store_lines)}
    }}
"""
    hc_tag = "" if has_cold else "_hc0"
    kern = mx.fast.metal_kernel(
        name=f"omx_xort_qmv_l{L}_{hot_format}{hc_tag}_kl{k_lanes}_rn{rn}_sg{tg_simds}_m64{int(k_mod64)}_b{int(has_bias)}_{dtype_tag}",
        input_names=in_names,
        output_names=["out"],
        source=src,
        header=header,
        ensure_row_contiguous=True,
    )
    _OMX_QMV_KERNELS[key] = kern
    return kern


def _get_omx_xort_fused_gu_act_kernel(
    mx: Any,
    *,
    L: int,
    hot_format: str,
    act: str,
    gu_layout: str,
    k_lanes: int,
    tg_simds: int,
    k_mod64: bool,
    has_bias: bool,
    dtype_tag: str,
    has_cold: bool = True,
) -> Any:
    if not has_cold and hot_format != "xort3_g128":
        raise ValueError("has_cold=False is only supported for hot_format='xort3_g128'")
    key = (L, hot_format, act, gu_layout, k_lanes, tg_simds, k_mod64, has_bias, dtype_tag, has_cold)
    kern = _OMX_FUSED_GU_KERNELS.get(key)
    if kern is not None:
        return kern

    subs_per_simd = 32 // k_lanes
    k_lanes_shift = int(math.log2(k_lanes))
    groups_per_step = k_lanes // 2

    if gu_layout == "split":
        row_decls = (
            "    uint row_g = min(out_i, I_dim - 1u);\n"
            "    uint row_u = row_g + I_dim;"
        )
    else:
        row_decls = (
            "    uint row_g = min(out_i, I_dim - 1u) * 2u;\n"
            "    uint row_u = row_g + 1u;"
        )

    row_vars = ("row_g", "row_u")
    acc_vars = ("acc_g", "acc_u")
    pal_prologue = ""
    header = _OMX_XORT_HEADER

    if hot_format == "none":
        in_names = ["x", "packed", "meta", "pal_dev"]
        if has_bias:
            in_names.append("bias")
        in_names.extend(["lhs_indices", "rhs_indices", "params"])
        body_code = _emit_xort_loop_body(
            L=L,
            row_vars=row_vars,
            acc_vars=acc_vars,
            groups_per_step=groups_per_step,
            k_mod64=k_mod64,
            eid_expr="eid",
            n_expr="N2",
        )
    elif hot_format == "mxfp4":
        in_names = ["x", "w_hot", "s_hot", "packed", "meta", "pal_dev"]
        if has_bias:
            in_names.append("bias")
        in_names.extend(["lhs_indices", "rhs_indices", "params"])
        hot_code = _emit_hot_loop_body(
            hot_format="mxfp4",
            row_vars=row_vars,
            acc_vars=acc_vars,
            groups_per_step=groups_per_step,
            n_expr="N2",
        )
        cold_code = _emit_xort_loop_body(
            L=L,
            row_vars=row_vars,
            acc_vars=acc_vars,
            groups_per_step=groups_per_step,
            k_mod64=k_mod64,
            eid_expr="eid - n_hot",
            n_expr="N2",
        )
        body_code = f"    if (eid < n_hot) {{\n{hot_code}\n    }} else {{\n{cold_code}\n    }}"
    elif hot_format == "affine_q4_g64":
        in_names = ["x", "w_hot", "s_hot", "b_hot", "packed", "meta", "pal_dev"]
        if has_bias:
            in_names.append("bias")
        in_names.extend(["lhs_indices", "rhs_indices", "params"])
        hot_code = _emit_hot_loop_body(
            hot_format="affine_q4_g64",
            row_vars=row_vars,
            acc_vars=acc_vars,
            groups_per_step=groups_per_step,
            n_expr="N2",
        )
        cold_code = _emit_xort_loop_body(
            L=L,
            row_vars=row_vars,
            acc_vars=acc_vars,
            groups_per_step=groups_per_step,
            k_mod64=k_mod64,
            eid_expr="eid - n_hot",
            n_expr="N2",
        )
        body_code = f"    if (eid < n_hot) {{\n{hot_code}\n    }} else {{\n{cold_code}\n    }}"
    elif hot_format == "xort3_g128":
        header = _OMX_XORT3_HEADER
        pal_prologue = _emit_pal_tg_prologue(tg_simds * 32, has_cold=has_cold)
        in_names = ["x", "w_hot", "s_hot", "pal3_dev"]
        if has_cold:
            in_names.extend(["packed", "meta", "pal_dev"])
        if has_bias:
            in_names.append("bias")
        in_names.extend(["lhs_indices", "rhs_indices", "params"])
        hot_code = _emit_xort3_loop_body(
            row_vars=row_vars,
            acc_vars=acc_vars,
            groups_per_step=groups_per_step,
            k_mod64=k_mod64,
            n_expr="N2",
        )
        if has_cold:
            cold_code = _emit_xort_loop_body(
                L=L,
                row_vars=row_vars,
                acc_vars=acc_vars,
                groups_per_step=groups_per_step,
                k_mod64=k_mod64,
                eid_expr="eid - n_hot",
                n_expr="N2",
                pal_expr="pal_tg",
            )
            body_code = f"    if (eid < n_hot) {{\n{hot_code}\n    }} else {{\n{cold_code}\n    }}"
        else:
            body_code = hot_code
    else:
        raise ValueError(f"Unsupported hot_format={hot_format!r}")

    reduce_code = _emit_k_reduce(acc_vars, k_lanes)
    if has_bias:
        bias_add = (
            "        acc_g += float(bias[(size_t)eid * N2 + row_g]);\n"
            "        acc_u += float(bias[(size_t)eid * N2 + row_u]);\n"
        )
    else:
        bias_add = ""

    if act == "clamped_swiglu":
        act_expr = "_act_clamped_swiglu_f32(acc_g, acc_u, as_type<float>(params[4]), as_type<float>(params[5]))"
    elif act == "swiglu":
        act_expr = "_act_swiglu_f32(acc_g, acc_u)"
    else:
        act_expr = "_act_geglu_f32(acc_g, acc_u)"

    src = f"""
    constexpr uint K_LANES = {k_lanes}u;
    constexpr uint SUBS_PER_SIMD = {subs_per_simd}u;

    uint I_dim = params[0];
    uint K = params[1];
    uint M_tasks = params[2];
    uint n_hot = params[3];
    (void)n_hot;
    uint N2 = I_dim * 2u;
    uint task_idx = threadgroup_position_in_grid.y;
    if (task_idx >= M_tasks) return;

    uint tid_in_tg = thread_position_in_threadgroup.x;
    uint simd_id = tid_in_tg >> 5;
    uint lane = thread_index_in_simdgroup;
    uint lane_k = lane & (K_LANES - 1u);
    uint sub_in_simd = lane >> {k_lanes_shift}u;

    uint tok = lhs_indices[task_idx];
    uint eid = rhs_indices[task_idx];
{pal_prologue}    uint out_i = (threadgroup_position_in_grid.x * {tg_simds}u + simd_id) * SUBS_PER_SIMD + sub_in_simd;
{row_decls}
    uint n_g128 = (K + 127u) >> 7;
    uint sub2 = lane_k & 1u;
    uint g_in_step = lane_k >> 1;
    auto x_ptr = x + (size_t)tok * K;
    float acc_g = 0.0f, acc_u = 0.0f;
{body_code}
{reduce_code}
    if (lane_k == 0u && out_i < I_dim) {{
{bias_add}        out[(size_t)task_idx * I_dim + out_i] = static_cast<T>({act_expr});
    }}
"""
    hc_tag = "" if has_cold else "_hc0"
    kern = mx.fast.metal_kernel(
        name=f"omx_xort_gu_{act}_{gu_layout}_l{L}_{hot_format}{hc_tag}_kl{k_lanes}_sg{tg_simds}_m64{int(k_mod64)}_b{int(has_bias)}_{dtype_tag}",
        input_names=in_names,
        output_names=["out"],
        source=src,
        header=header,
        ensure_row_contiguous=True,
    )
    _OMX_FUSED_GU_KERNELS[key] = kern
    return kern


# ---------------------------------------------------------------------------
# 4. Compiled MLX Activation & Exact FP32 Combine Helpers
# ---------------------------------------------------------------------------


def _get_compiled_act(
    mx: Any,
    act: str,
    gu_layout: str,
    swiglu_limit: float,
    swiglu_alpha: float,
) -> Any:
    key = (act, gu_layout, float(swiglu_limit), float(swiglu_alpha))
    fn = _COMPILED_ACT_CACHE.get(key)
    if fn is None:
        import mlx.nn as nn

        lim = float(swiglu_limit)
        alp = float(swiglu_alpha)

        def _fn(gu: Any) -> Any:
            out_dt = gu.dtype
            if gu_layout == "split":
                g, u = mx.split(gu, 2, axis=-1)
            else:
                g = gu[..., 0::2]
                u = gu[..., 1::2]
            gf = g.astype(mx.float32)  # guard: allow-fp32
            uf = u.astype(mx.float32)  # guard: allow-fp32
            if act == "clamped_swiglu":
                gc = mx.minimum(gf, lim)
                uc = mx.clip(uf, -lim, lim)
                res = (uc + 1.0) * (gc * mx.sigmoid(gc * alp))
            elif act == "swiglu":
                res = nn.silu(gf) * uf
            else:
                res = nn.gelu_approx(gf) * uf
            return res.astype(out_dt)

        fn = mx.compile(_fn)
        _COMPILED_ACT_CACHE[key] = fn
    return fn


def _combine_expert_outputs_f32_to_bf16(
    mx: Any,
    dn_per_exp: Any,
    scores: Any,
    *,
    dn_bias: Any | None = None,
    experts: Any | None = None,
    residual: Any | None = None,
) -> Any:
    """Exact FP32 `(dn + dn_bias) * scores` weighted combine + optional residual into BF16."""
    y_f32 = dn_per_exp.astype(mx.float32)  # guard: allow-fp32
    if dn_bias is not None:
        if experts is None:
            raise ValueError("experts is required when applying dn_bias inside weighted combine")
        b_e = dn_bias[experts.astype(mx.uint32)].astype(mx.float32)  # guard: allow-fp32
        y_f32 = y_f32 + b_e
    w_f32 = scores.astype(mx.float32)[..., None]  # guard: allow-fp32
    acc = mx.sum(y_f32 * w_f32, axis=-2)
    if residual is not None:
        return (residual.astype(mx.float32) + acc).astype(mx.bfloat16)  # guard: allow-fp32
    return acc.astype(mx.bfloat16)


def _normalize_gu_bias(
    mx: Any,
    gu_bias: Any | None,
    gate_bias: Any | None,
    up_bias: Any | None,
    *,
    gu_layout: str,
) -> Any | None:
    if gu_bias is not None:
        if gate_bias is not None or up_bias is not None:
            raise ValueError("Pass either gu_bias or (gate_bias, up_bias), not both")
        return gu_bias if isinstance(gu_bias, mx.array) else mx.array(gu_bias)
    if gate_bias is None and up_bias is None:
        return None
    if gate_bias is None or up_bias is None:
        raise ValueError("Both gate_bias and up_bias must be provided together")
    gb = gate_bias if isinstance(gate_bias, mx.array) else mx.array(gate_bias)
    ub = up_bias if isinstance(up_bias, mx.array) else mx.array(up_bias)
    if gb.shape != ub.shape:
        raise ValueError(f"gate_bias shape {gb.shape} != up_bias shape {ub.shape}")
    if gu_layout == "split":
        return mx.contiguous(mx.concatenate([gb, ub], axis=-1))
    # Interleaved: [g0, u0, g1, u1, ...]
    stacked = mx.stack([gb, ub], axis=-1)
    return mx.contiguous(stacked.reshape(*gb.shape[:-1], int(gb.shape[-1]) * 2))


def _validate_hot_tensors(
    mx: Any,
    hot_format: str,
    n_hot: int,
    n_dim: int,
    k_dim: int,
    w_hot: Any | None,
    s_hot: Any | None,
    b_hot: Any | None,
) -> tuple[Any | None, Any | None, Any | None]:
    if n_hot <= 0 or hot_format == "none":
        return None, None, None
    if w_hot is None or s_hot is None:
        raise ValueError(f"w_hot and s_hot are required when n_hot={n_hot} > 0 (hot_format={hot_format!r})")
    w_mx = w_hot if isinstance(w_hot, mx.array) else mx.array(w_hot, dtype=mx.uint32)
    s_mx = s_hot if isinstance(s_hot, mx.array) else mx.array(s_hot)
    if w_mx.ndim != 3 or int(w_mx.shape[0]) < n_hot or int(w_mx.shape[1]) != n_dim:
        raise ValueError(
            f"w_hot must have shape (>= {n_hot}, {n_dim}, K//8), got {tuple(w_mx.shape)}"
        )
    if hot_format == "mxfp4":
        if k_dim % 32 != 0:
            raise ValueError(f"MXFP4 hot experts require K % 32 == 0, got K={k_dim}")
        if int(w_mx.shape[2]) != k_dim // 8:
            raise ValueError(f"MXFP4 w_hot last dim {w_mx.shape[2]} != K//8 ({k_dim // 8})")
        if s_mx.dtype != mx.uint8 or tuple(s_mx.shape[:2]) != tuple(w_mx.shape[:2]) or int(s_mx.shape[2]) != k_dim // 32:
            raise ValueError(
                f"MXFP4 s_hot must be uint8 ({w_mx.shape[0]}, {n_dim}, {k_dim // 32}), got {s_mx.dtype} {tuple(s_mx.shape)}"
            )
        return w_mx, s_mx, None
    if hot_format == "affine_q4_g64":
        if b_hot is None:
            raise ValueError("b_hot is required for hot_format='affine_q4_g64'")
        if k_dim % 64 != 0:
            raise ValueError(f"affine_q4_g64 hot experts require K % 64 == 0, got K={k_dim}")
        if int(w_mx.shape[2]) != k_dim // 8:
            raise ValueError(f"affine_q4_g64 w_hot last dim {w_mx.shape[2]} != K//8 ({k_dim // 8})")
        b_mx = b_hot if isinstance(b_hot, mx.array) else mx.array(b_hot)
        exp_s = (int(w_mx.shape[0]), n_dim, k_dim // 64)
        if tuple(s_mx.shape) != exp_s or tuple(b_mx.shape) != exp_s:
            raise ValueError(
                f"affine_q4_g64 scales/biases must have shape {exp_s}, got {tuple(s_mx.shape)} / {tuple(b_mx.shape)}"
            )
        if s_mx.dtype != b_mx.dtype:
            b_mx = b_mx.astype(s_mx.dtype)
        return w_mx, s_mx, b_mx
    if hot_format == "xort3_g128":
        if b_hot is not None:
            raise ValueError("b_hot must be None for hot_format='xort3_g128'")
        e_h, n_h, _, is_2d = validate_xort3_g128_tensors(w_mx, s_mx, K=k_dim)
        if is_2d or e_h < n_hot or n_h != n_dim:
            raise ValueError(
                f"xort3_g128 w_hot must have shape (>= {n_hot}, {n_dim}, n_g128*{XORT3_G128_PACKED_WORDS}), "
                f"got {tuple(w_mx.shape)}"
            )
        return w_mx, s_mx, None
    raise ValueError(f"Unsupported hot_format={hot_format!r}")


# ---------------------------------------------------------------------------
# 5. Low-Level Dispatchers: Zero-Dequant QMV & Memory-Bounded Active Prefill
# ---------------------------------------------------------------------------


def _get_decode_routes_kernel(mx: Any, *, wide: bool = False) -> Any:
    """Partition routed tasks by expert (zero host sync).

    - ``wide=False`` (``m_tasks <= 64``): unchanged 64-bit ``ulong`` bitmask packing up to
      four 6-bit task indices plus ``size << 24`` into one ``uint32`` per task.
    - ``wide=True`` (``64 < m_tasks <= 256``): branchless zero-SRAM single scan over
      ``rhs_indices`` emitting ``uint32[m_tasks, 2]`` rows ``[size, packed_4x_u8]`` where
      ``size in {0, 1, 2, 4}`` and ``packed_4x_u8`` holds up to four 8-bit task indices
      in little-endian byte order (unused high bytes cleared to ``0``).
    """
    if not _validate_bool(wide, "wide"):
        key: tuple[Any, ...] = ("decode_routes",)
        if key not in _OMX_QMV_KERNELS:
            _OMX_QMV_KERNELS[key] = mx.fast.metal_kernel(
                name="omx_xort_decode_routes",
                input_names=["rhs_indices", "params"],
                output_names=["routes"],
                source="""
                uint i = thread_position_in_grid.x;
                uint count = params[0];
                if (i >= count) return;
                ulong matches = 0ul;
                uint target = rhs_indices[i];
                for (uint j = 0; j < count; ++j) {
                    matches |= ulong(rhs_indices[j] == target) << j;
                }
                ulong earlier = (1ul << i) - 1ul;
                uint rank = uint(popcount(matches & earlier));
                uint remaining = uint(popcount(matches)) - rank;
                // Groups of four, then a pair and/or a singleton at the tail.
                if (rank % 4 != 0 && !(rank % 4 == 2 && remaining == 1)) {
                    routes[i] = 0;
                    return;
                }
                uint size = remaining >= 4 ? 4u : (remaining >= 2 ? 2u : 1u);
                ulong members = matches & ~earlier;
                // A leader stores up to four 6-bit output indices below the group size (`size << 24`).
                uint route = size << 24;
                for (uint j = 0; j < size; ++j) {
                    route |= uint(ctz(members)) << (6 * j);
                    members &= members - 1ul;
                }
                routes[i] = route;
            """,
                ensure_row_contiguous=True,
            )
        return _OMX_QMV_KERNELS[key]
    key = ("decode_routes", _GROUPED_DECODE_MAX_TASKS)
    if key not in _OMX_QMV_KERNELS:
        _OMX_QMV_KERNELS[key] = mx.fast.metal_kernel(
            name="omx_xort_decode_routes_256",
            input_names=["rhs_indices", "params"],
            output_names=["routes"],
            source="""
                uint i = thread_position_in_grid.x;
                uint count = params[0];
                if (i >= count) return;
                uint target = rhs_indices[i];
                uint rank = 0u;
                uint remaining = 0u;
                uint packed = 0u;
                for (uint j = 0u; j < count; ++j) {
                    uint eq = uint(rhs_indices[j] == target);
                    uint ge = uint(j >= i);
                    rank += eq & (1u - ge);
                    uint take = eq & ge;
                    uint shift = (remaining & 3u) << 3u;
                    packed |= (take != 0u && remaining < 4u) ? ((j & 255u) << shift) : 0u;
                    remaining += take;
                }
                // Groups of four, then a pair and/or a singleton at the tail.
                uint rem4 = rank & 3u;
                if (rem4 != 0u && !(rem4 == 2u && remaining == 1u)) {
                    routes[i * 2u] = 0u;
                    routes[i * 2u + 1u] = 0u;
                    return;
                }
                uint size = remaining >= 4u ? 4u : (remaining >= 2u ? 2u : 1u);
                // Clear unused trailing member bytes (e.g. remaining == 3 -> size == 2).
                uint keep_mask = (size == 4u) ? 0xFFFFFFFFu : ((1u << (8u * size)) - 1u);
                routes[i * 2u] = size;
                routes[i * 2u + 1u] = packed & keep_mask;
            """,
            ensure_row_contiguous=True,
        )
    return _OMX_QMV_KERNELS[key]


def _emit_grouped_decode_row(
    size: int,
    has_bias: bool,
    fused: bool,
    *,
    kind: str = "xort2",
    act: str = "clamped_swiglu",
    eid_expr: str = "eid",
    pal_expr: str = "_as_h2(pal_dev)",
    wide_routes: bool = False,
) -> str:
    """Unpack each weight once and retain a separate dot product for every task."""
    wide_routes = _validate_bool(wide_routes, "wide_routes")
    idx_bits = 8 if wide_routes else 6
    idx_mask = 255 if wide_routes else 63
    tasks = tuple(f"_s{i}" for i in range(size))
    accumulators = tuple("acc" + t for t in tasks)
    lines = []
    if kind == "xort2":
        for i, t in enumerate(tasks):
            lines.extend([
                f"float acc{t} = 0;",
                f"auto x_ptr{t} = x + size_t(lhs_indices[(route >> {idx_bits * i}) & {idx_mask}u]) * K;",
            ])
        lines.append(_emit_xort_loop_body(
            L=12, row_vars=("row",), acc_vars=("acc",), groups_per_step=4, k_mod64=True,
            eid_expr=eid_expr, n_expr="N", task_suffixes=tasks, pal_expr=pal_expr, use_xoff=False,
        ))
    else:
        for i, t in enumerate(tasks):
            lines.extend([
                f"float acc{t} = 0;",
                f"uint xoff{t} = lhs_indices[(route >> {idx_bits * i}) & {idx_mask}u] * K;",
            ])
        if kind == "xort3_g128":
            lines.append(_emit_xort3_loop_body(
                row_vars=("row",), acc_vars=("acc",), groups_per_step=4, k_mod64=True,
                n_expr="N", task_suffixes=tasks, use_xoff=True,
            ))
        else:
            lines.append(_emit_hot_loop_body(
                hot_format=kind, row_vars=("row",), acc_vars=("acc",), groups_per_step=4,
                n_expr="N", task_suffixes=tasks, use_xoff=True,
            ))
    lines.append(_emit_k_reduce(accumulators, 8))
    for i, (t, acc) in enumerate(zip(tasks, accumulators)):
        task_expr = f"((route >> {idx_bits * i}) & {idx_mask}u)"
        if has_bias:
            lines.append(f"{acc} += float(bias[size_t(eid) * N + row]);")
        if fused:
            if act == "clamped_swiglu":
                act_expr = (
                    f"_act_clamped_swiglu_f32({acc}, up{t}, "
                    "as_type<float>(params[3]), as_type<float>(params[4]))"
                )
            elif act == "swiglu":
                act_expr = f"_act_swiglu_f32({acc}, up{t})"
            else:
                act_expr = f"_act_geglu_f32({acc}, up{t})"
            # Adjacent eight-lane groups compute gate and up. Exchange the finished
            # FP32 dots before applying the same activation and single output cast.
            lines.extend([
                f"float up{t} = simd_shuffle_xor({acc}, 8u);",
                f"if ((lane & 15u) == 0) out[size_t({task_expr}) * (N / 2u) + row] = T({act_expr});",
            ])
        else:
            lines.append(f"if (lane_k == 0) out[size_t({task_expr}) * N + row] = T({acc});")
    return "\n".join(lines)


def _get_grouped_decode_qmv_kernel(
    mx: Any,
    has_bias: bool,
    fused: bool = False,
    *,
    hot_format: str = "none",
    has_cold: bool = True,
    act: str = "clamped_swiglu",
    dtype_tag: str = "",
    wide_routes: bool = False,
) -> Any:
    wide_routes = _validate_bool(wide_routes, "wide_routes")
    if not has_cold and hot_format != "xort3_g128":
        raise ValueError("has_cold=False is only supported for hot_format='xort3_g128'")
    eff_act = normalize_moe_act(act)
    is_legacy = (
        hot_format == "none"
        and has_cold
        and eff_act == "clamped_swiglu"
        and dtype_tag == ""
        and not wide_routes
    )
    key: tuple[Any, ...] = (
        ("grouped_decode", has_bias, fused)
        if is_legacy
        else (
            ("grouped_decode", has_bias, fused, hot_format, has_cold, eff_act, dtype_tag)
            if not wide_routes
            else ("grouped_decode", has_bias, fused, hot_format, has_cold, eff_act, dtype_tag, True)
        )
    )
    if key not in _OMX_QMV_KERNELS:
        header = _OMX_XORT3_HEADER if hot_format == "xort3_g128" else _OMX_XORT_HEADER
        pal_prologue = ""
        in_names = ["x"]
        if hot_format == "mxfp4":
            in_names.extend(["w_hot", "s_hot"])
        elif hot_format == "affine_q4_g64":
            in_names.extend(["w_hot", "s_hot", "b_hot"])
        elif hot_format == "xort3_g128":
            in_names.extend(["w_hot", "s_hot", "pal3_dev"])
            pal_prologue = _emit_pal_tg_prologue(64, has_cold=has_cold)
        if has_cold:
            in_names.extend(["packed", "meta", "pal_dev"])
        in_names.extend(["lhs_indices", "rhs_indices", "routes", "params"])
        if has_bias:
            in_names.append("bias")

        def _dispatch_sizes(kind: str, *, eid_expr: str = "eid", pal_expr: str = "_as_h2(pal_dev)") -> str:
            return (
                f"if (size == 4) {{ {_emit_grouped_decode_row(4, has_bias, fused, kind=kind, act=eff_act, eid_expr=eid_expr, pal_expr=pal_expr, wide_routes=wide_routes)} }}\n"
                f"else if (size == 2) {{ {_emit_grouped_decode_row(2, has_bias, fused, kind=kind, act=eff_act, eid_expr=eid_expr, pal_expr=pal_expr, wide_routes=wide_routes)} }}\n"
                f"else {{ {_emit_grouped_decode_row(1, has_bias, fused, kind=kind, act=eff_act, eid_expr=eid_expr, pal_expr=pal_expr, wide_routes=wide_routes)} }}"
            )

        if hot_format == "none":
            body_code = _dispatch_sizes("xort2", eid_expr="eid", pal_expr="_as_h2(pal_dev)")
        elif hot_format == "xort3_g128" and not has_cold:
            body_code = _dispatch_sizes("xort3_g128")
        else:
            cold_pal = "pal_tg" if hot_format == "xort3_g128" else "_as_h2(pal_dev)"
            body_code = (
                f"if (eid < n_hot) {{\n{_dispatch_sizes(hot_format)}\n}} else {{\n"
                f"{_dispatch_sizes('xort2', eid_expr='eid - n_hot', pal_expr=cold_pal)}\n}}"
            )

        if is_legacy:
            kname = f"omx_xort_grouped_decode_bias{int(has_bias)}_act{int(fused)}"
        else:
            hc_tag = "" if has_cold else "_hc0"
            act_tag = f"_{eff_act}" if fused else ""
            dt_tag = f"_{dtype_tag}" if dtype_tag else ""
            w_tag = "_w256" if wide_routes else ""
            kname = f"omx_xort_grouped_decode_{hot_format}{hc_tag}{act_tag}_bias{int(has_bias)}_act{int(fused)}{dt_tag}{w_tag}"

        route_load = (
            "uint size = routes[task * 2u];\n"
            "                if (size == 0u) return;\n"
            "                uint route = routes[task * 2u + 1u];"
            if wide_routes
            else (
                "uint route = routes[task], size = route >> 24;\n"
                "                if (size == 0) return;"
            )
        )

        _OMX_QMV_KERNELS[key] = mx.fast.metal_kernel(
            name=kname,
            input_names=in_names,
            output_names=["out"],
            header=header,
            source=f"""
                uint N = params[0], K = params[1], n_hot = params[2];
                (void)n_hot;
                uint task = threadgroup_position_in_grid.y;
                {route_load}
                uint eid = rhs_indices[task];
                uint tid_in_tg = thread_position_in_threadgroup.x;
{pal_prologue}                uint lane = thread_index_in_simdgroup, lane_k = lane & 7u;
                uint sub2 = lane_k & 1u, g_in_step = lane_k >> 1;
                uint index = threadgroup_position_in_grid.x * 8u
                    + (tid_in_tg >> 5) * 4u + (lane >> 3);
                uint row = {"(index >> 1) + (index & 1u) * (N / 2u)" if fused else "index"};
                uint n_g128 = (K + 127u) >> 7;
                {body_code}
            """,
            ensure_row_contiguous=True,
        )
    return _OMX_QMV_KERNELS[key]


def _launch_grouped_decode(
    mx: Any, x: Any, lhs: Any, rhs: Any, routes: Any, packed: Any | None, meta: Any | None,
    bias: Any | None, n_dim: int, k_dim: int, activation: tuple[float, ...] | None = None,
    *,
    n_hot: int = 0,
    hot_format: str = "none",
    w_hot: Any | None = None,
    s_hot: Any | None = None,
    b_hot: Any | None = None,
    act: str = "clamped_swiglu",
    wide_routes: bool = False,
) -> Any:
    wide_routes = _validate_bool(wide_routes, "wide_routes")
    m_tasks = int(rhs.size)
    max_tasks = _GROUPED_DECODE_MAX_TASKS if wide_routes else _GROUPED_DECODE_NARROW_MAX_TASKS
    if m_tasks > max_tasks:
        raise ValueError(
            f"grouped decode received m_tasks={m_tasks} > max_tasks={max_tasks} "
            f"(wide_routes={wide_routes})"
        )
    routes_shape = tuple(int(d) for d in getattr(routes, "shape", (m_tasks,)))
    expected_shape = (m_tasks, 2) if wide_routes else (m_tasks,)
    if routes_shape != expected_shape:
        raise ValueError(
            f"decode_routes shape {routes_shape} does not match expected {expected_shape} "
            f"(wide_routes={wide_routes})"
        )
    # For fused gate-up the two weight rows produce one activated output.
    eff_fmt = "none" if int(n_hot) <= 0 else hot_format
    if eff_fmt != "none" and int(x.size) > 0xFFFFFFFF:
        raise ValueError(
            f"grouped decode x.size={int(x.size)} exceeds uint32 xoff limit for hot_format={eff_fmt!r}"
        )
    has_cold = packed is not None and meta is not None
    fused = activation is not None
    eff_act = normalize_moe_act(act)
    params = [n_dim, k_dim, int(n_hot)]
    if fused and eff_act == "clamped_swiglu":
        assert activation is not None
        params.extend(_f32_to_u32_bits(value) for value in activation)
    inputs: list[Any] = [x]
    if eff_fmt == "mxfp4":
        assert w_hot is not None and s_hot is not None
        inputs.extend([w_hot, s_hot])
    elif eff_fmt == "affine_q4_g64":
        assert w_hot is not None and s_hot is not None and b_hot is not None
        inputs.extend([w_hot, s_hot, b_hot])
    elif eff_fmt == "xort3_g128":
        assert w_hot is not None and s_hot is not None
        inputs.extend([w_hot, s_hot, _get_pal1024_f16_dev(mx)])
    if has_cold:
        assert packed is not None and meta is not None
        inputs.extend([packed, meta, _get_pal256_f16_dev(mx)])
    inputs.extend([lhs, rhs, routes, _get_u32_params(mx, *params)])
    if bias is not None:
        inputs.append(bias)
    width = n_dim if not fused else n_dim // 2
    tag_parts: list[str] = []
    if eff_fmt == "affine_q4_g64" and s_hot is not None:
        tag_parts.append(_dtype_tag(mx, s_hot.dtype))
    dtag = "_".join(tag_parts)
    return _get_grouped_decode_qmv_kernel(
        mx,
        bias is not None,
        fused,
        hot_format=eff_fmt,
        has_cold=has_cold,
        act=eff_act,
        dtype_tag=dtag,
        wide_routes=wide_routes,
    )(
        inputs=inputs, template=[("T", x.dtype)],
        grid=(n_dim // 8 * 64, m_tasks, 1), threadgroup=(64, 1, 1),
        output_shapes=[(m_tasks, width)], output_dtypes=[x.dtype],
    )[0]


def _launch_omx_qmv_metal(
    mx: Any,
    x_2d: Any,
    lhs_flat: Any,
    rhs_flat: Any,
    *,
    n_dim: int,
    k_dim: int,
    n_hot: int,
    hot_format: str,
    L: int,
    w_hot: Any | None,
    s_hot: Any | None,
    b_hot: Any | None,
    xort_packed: Any | None,
    xort_meta: Any | None,
    bias: Any | None = None,
    decode_routes: Any | None = None,
    wide_routes: bool = False,
) -> Any:
    wide_routes = _validate_bool(wide_routes, "wide_routes")
    m_tasks = int(rhs_flat.size)
    if decode_routes is not None:
        return _launch_grouped_decode(
            mx, x_2d, lhs_flat, rhs_flat, decode_routes,
            xort_packed, xort_meta, bias, n_dim, k_dim,
            n_hot=n_hot, hot_format=hot_format, w_hot=w_hot, s_hot=s_hot, b_hot=b_hot,
            wide_routes=wide_routes,
        )

    k_lanes = _select_xort_k_lanes(k_dim)
    rn = 2
    tg_simds = 2
    tg_threads = tg_simds * 32
    subs_per_simd = 32 // k_lanes
    rows_per_tg = tg_simds * subs_per_simd * rn
    n_tgs = (n_dim + rows_per_tg - 1) // rows_per_tg

    eff_fmt = "none" if n_hot <= 0 else hot_format
    has_cold = xort_packed is not None and xort_meta is not None
    has_bias = bias is not None
    x_tag = _dtype_tag(mx, x_2d.dtype)
    tmpl: list[tuple[str, Any]] = [("T", x_2d.dtype)]
    tag_parts = [x_tag]
    if eff_fmt == "affine_q4_g64":
        assert s_hot is not None
        tmpl.append(("ScaleT", s_hot.dtype))
        tag_parts.append(_dtype_tag(mx, s_hot.dtype))
    if has_bias:
        assert bias is not None
        tmpl.append(("ScalarT", bias.dtype))
        tag_parts.append(_dtype_tag(mx, bias.dtype))
    dtag = "_".join(tag_parts)

    kern = _get_omx_xort_qmv_kernel(
        mx,
        L=L,
        hot_format=eff_fmt,
        k_lanes=k_lanes,
        rn=rn,
        tg_simds=tg_simds,
        k_mod64=(k_dim % 64 == 0),
        has_bias=has_bias,
        dtype_tag=dtag,
        has_cold=has_cold,
    )
    params = _get_u32_params(mx, n_dim, k_dim, m_tasks, n_hot)

    if eff_fmt == "none":
        assert xort_packed is not None and xort_meta is not None
        inputs: list[Any] = [x_2d, xort_packed, xort_meta, _get_pal256_f16_dev(mx)]
    elif eff_fmt == "mxfp4":
        assert w_hot is not None and s_hot is not None
        assert xort_packed is not None and xort_meta is not None
        inputs = [x_2d, w_hot, s_hot, xort_packed, xort_meta, _get_pal256_f16_dev(mx)]
    elif eff_fmt == "xort3_g128":
        assert w_hot is not None and s_hot is not None
        inputs = [x_2d, w_hot, s_hot, _get_pal1024_f16_dev(mx)]
        if has_cold:
            assert xort_packed is not None and xort_meta is not None
            inputs.extend([xort_packed, xort_meta, _get_pal256_f16_dev(mx)])
    else:
        assert w_hot is not None and s_hot is not None and b_hot is not None
        assert xort_packed is not None and xort_meta is not None
        inputs = [x_2d, w_hot, s_hot, b_hot, xort_packed, xort_meta, _get_pal256_f16_dev(mx)]
    if has_bias:
        inputs.append(bias)
    inputs.extend([lhs_flat, rhs_flat, params])

    (out_flat,) = kern(
        inputs=inputs,
        template=tmpl,
        grid=(n_tgs * tg_threads, m_tasks, 1),
        threadgroup=(tg_threads, 1, 1),
        output_shapes=[(m_tasks, n_dim)],
        output_dtypes=[x_2d.dtype],
    )
    return out_flat


def _launch_omx_fused_gu_act_metal(
    mx: Any,
    x_2d: Any,
    lhs_flat: Any,
    rhs_flat: Any,
    *,
    interm_dim: int,
    k_dim: int,
    n_hot: int,
    hot_format: str,
    L: int,
    act: str,
    gu_layout: str,
    swiglu_limit: float,
    swiglu_alpha: float,
    w_hot: Any | None,
    s_hot: Any | None,
    b_hot: Any | None,
    xort_packed: Any | None,
    xort_meta: Any | None,
    bias: Any | None = None,
) -> Any:
    m_tasks = int(rhs_flat.size)
    k_lanes = _select_xort_k_lanes(k_dim)
    tg_simds = 2
    tg_threads = tg_simds * 32
    subs_per_simd = 32 // k_lanes
    items_per_tg = tg_simds * subs_per_simd
    n_tgs = (interm_dim + items_per_tg - 1) // items_per_tg

    eff_fmt = "none" if n_hot <= 0 else hot_format
    has_cold = xort_packed is not None and xort_meta is not None
    has_bias = bias is not None
    x_tag = _dtype_tag(mx, x_2d.dtype)
    tmpl: list[tuple[str, Any]] = [("T", x_2d.dtype)]
    tag_parts = [x_tag]
    if eff_fmt == "affine_q4_g64":
        assert s_hot is not None
        tmpl.append(("ScaleT", s_hot.dtype))
        tag_parts.append(_dtype_tag(mx, s_hot.dtype))
    if has_bias:
        assert bias is not None
        tmpl.append(("ScalarT", bias.dtype))
        tag_parts.append(_dtype_tag(mx, bias.dtype))
    dtag = "_".join(tag_parts)

    kern = _get_omx_xort_fused_gu_act_kernel(
        mx,
        L=L,
        hot_format=eff_fmt,
        act=act,
        gu_layout=gu_layout,
        k_lanes=k_lanes,
        tg_simds=tg_simds,
        k_mod64=(k_dim % 64 == 0),
        has_bias=has_bias,
        dtype_tag=dtag,
        has_cold=has_cold,
    )
    params = _get_u32_params(
        mx,
        interm_dim,
        k_dim,
        m_tasks,
        n_hot,
        _f32_to_u32_bits(swiglu_limit),
        _f32_to_u32_bits(swiglu_alpha),
    )

    if eff_fmt == "none":
        assert xort_packed is not None and xort_meta is not None
        inputs: list[Any] = [x_2d, xort_packed, xort_meta, _get_pal256_f16_dev(mx)]
    elif eff_fmt == "mxfp4":
        assert w_hot is not None and s_hot is not None
        assert xort_packed is not None and xort_meta is not None
        inputs = [x_2d, w_hot, s_hot, xort_packed, xort_meta, _get_pal256_f16_dev(mx)]
    elif eff_fmt == "xort3_g128":
        assert w_hot is not None and s_hot is not None
        inputs = [x_2d, w_hot, s_hot, _get_pal1024_f16_dev(mx)]
        if has_cold:
            assert xort_packed is not None and xort_meta is not None
            inputs.extend([xort_packed, xort_meta, _get_pal256_f16_dev(mx)])
    else:
        assert w_hot is not None and s_hot is not None and b_hot is not None
        assert xort_packed is not None and xort_meta is not None
        inputs = [x_2d, w_hot, s_hot, b_hot, xort_packed, xort_meta, _get_pal256_f16_dev(mx)]
    if has_bias:
        inputs.append(bias)
    inputs.extend([lhs_flat, rhs_flat, params])

    (out_flat,) = kern(
        inputs=inputs,
        template=tmpl,
        grid=(n_tgs * tg_threads, m_tasks, 1),
        threadgroup=(tg_threads, 1, 1),
        output_shapes=[(m_tasks, interm_dim)],
        output_dtypes=[x_2d.dtype],
    )
    return out_flat


def _get_four_token_prefill_kernel(mx: Any) -> Any:
    """Compute four routed tokens by four weight rows using the MLX GEMV reduction order."""
    key = ("four_token_prefill",)
    if key not in _OMX_QMV_KERNELS:
        _OMX_QMV_KERNELS[key] = mx.fast.metal_kernel(
            name="omx_xort_prefill_4x4",
            input_names=["x", "weights", "lhs", "groups", "params"],
            output_names=["out"],
            source="""
                uint lane = thread_index_in_simdgroup;
                uint row = (thread_position_in_grid.x / 32u) * 4u;
                uint group = thread_position_in_grid.y * 3u;
                uint first = groups[group], end = groups[group + 1], expert = groups[group + 2];
                uint N = params[0];
                constexpr uint K = 2880;
                float acc[4][4] = {};
                uint token[4];
                #pragma clang loop unroll(full)
                for (uint t = 0; t < 4; ++t) token[t] = lhs[min(first + t, end - 1u)];

                // Each lane takes four consecutive inputs, then advances one SIMD group.
                // Keep its fused adds and the final shuffle tree in the same order as GEMV.
                for (uint k = lane * 4u; k < K; k += 128u) {
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 4; ++j) {
                        float value[4];
                        #pragma clang loop unroll(full)
                        for (uint t = 0; t < 4; ++t)
                            value[t] = float(x[size_t(token[t]) * K + k + j]);
                        #pragma clang loop unroll(full)
                        for (uint r = 0; r < 4; ++r) {
                            float w = float(weights[(size_t(expert) * N + row + r) * K + k + j]);
                            #pragma clang loop unroll(full)
                            for (uint t = 0; t < 4; ++t) acc[t][r] = fma(value[t], w, acc[t][r]);
                        }
                    }
                }
                #pragma clang loop unroll(full)
                for (uint t = 0; t < 4; ++t) {
                    #pragma clang loop unroll(full)
                    for (uint r = 0; r < 4; ++r) {
                        float a = acc[t][r];
                        for (ushort s = 16; s > 0; s >>= 1) a += simd_shuffle_down(a, s);
                        if (lane == 0 && first + t < end)
                            out[size_t(first + t) * N + row + r] = half(a);
                    }
                }
            """,
            ensure_row_contiguous=True,
        )
    return _OMX_QMV_KERNELS[key]


def _four_token_prefill(mx: Any, x: Any, weights: Any, lhs: Any, counts: np.ndarray) -> Any:
    """Group up to four sorted assignments per expert, including the last partial group."""
    ends = np.cumsum(counts)
    tiles = (counts + 3) // 4
    expert = np.repeat(np.arange(counts.size), tiles)
    tile_in_expert = np.arange(expert.size) - np.repeat(np.cumsum(tiles) - tiles, tiles)
    first = (ends - counts)[expert] + 4 * tile_in_expert
    groups = mx.array(np.column_stack((first, ends[expert], expert)), dtype=mx.uint32)
    n = int(weights.shape[1])
    return _get_four_token_prefill_kernel(mx)(
        inputs=[x, weights, lhs, groups, _get_u32_params(mx, n)],
        grid=(n // 4 * 32, int(expert.size), 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(int(lhs.size), n)],
        output_dtypes=[mx.float16],
    )[0]


class _DequantScratchBudget:
    """Shared lazy dequantization byte tracker across hot/cold and gate_up/down phases.

    Prevents MLX's lazy graph from retaining up to 4 independent ``w_sub`` slabs
    (``gu`` hot/cold + ``dn`` hot/cold) simultaneously when each phase fits in one chunk.
    """

    __slots__ = ("max_bytes", "pending_bytes", "flushed", "_pending")

    def __init__(self, max_bytes: int) -> None:
        self.max_bytes = max(1, int(max_bytes))
        self.pending_bytes = 0
        self.flushed = False
        self._pending: list[Any] = []

    def flush(self, mx: Any, extra: Any | None = None) -> None:
        items = self._pending if extra is None else [*self._pending, extra]
        if items:
            mx.eval(*items)  # guard: allow-eval
            self.flushed = True
        self._pending.clear()
        self.pending_bytes = 0

    def flush_trailing(self, mx: Any) -> None:
        """Flush a trailing partial chunk when an earlier flush occurred in this budget."""
        if self.flushed and self.pending_bytes > 0:
            self.flush(mx)

    def reserve(self, mx: Any, chunk_bytes: int) -> None:
        if self.pending_bytes > 0 and self.pending_bytes + int(chunk_bytes) > self.max_bytes:
            self.flush(mx)

    def record(self, mx: Any, out: Any, chunk_bytes: int) -> None:
        self.pending_bytes += int(chunk_bytes)
        if self.pending_bytes >= self.max_bytes:
            self.flush(mx, extra=out)
        else:
            self._pending.append(out)


def _cold_xort_chunked_active_prefill(
    mx: Any,
    x_2d: Any,
    cold_packed: Any,
    cold_meta: Any,
    cold_lhs_sorted: Any,
    cold_rhs_sorted: Any,
    *,
    n_dim: int,
    k_dim: int,
    L: int,
    min_toks_per_expert: int,
    max_dequant_bytes: int,
    dequant_dtype: Any | None = None,
    dense_tasks: np.ndarray | None = None,
    _cold_rhs_np: np.ndarray | None = None,
    _is_windowed: bool | None = None,
    _scratch_budget: _DequantScratchBudget | None = None,
) -> Any:
    """Memory-bounded (`<= max_dequant_bytes <= 512 MiB`) active-expert-only XORT prefill.

    NEVER materializes all `E_cold` experts at once:
      - Active cold experts with `< min_toks_per_expert` tasks run via zero-dequant XORT QMV.
      - Active cold experts with `>= min_toks_per_expert` tasks are chunk-dequantized strictly
        under `max_dequant_bytes` and multiplied via sorted `mx.gather_mm`, flushing each chunk.
    """
    m_cold = int(cold_rhs_sorted.size)
    out_dt = x_2d.dtype
    if m_cold == 0:
        return mx.zeros((0, n_dim), dtype=out_dt)

    eff_dt = out_dt if dequant_dtype is None else dequant_dtype
    if not _metal_active(mx):
        # Pure-CPU active-expert-only exact fallback
        x_f32 = np.asarray(x_2d.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
        p_np = np.asarray(cold_packed, dtype=np.uint32)
        m_np = np.asarray(cold_meta, dtype=np.uint32)
        lhs_np = np.asarray(cold_lhs_sorted, dtype=np.int64)
        rhs_np = np.asarray(cold_rhs_sorted, dtype=np.int64)
        uniq_e, starts, counts = np.unique(rhs_np, return_index=True, return_counts=True)
        out_f32 = np.empty((m_cold, n_dim), dtype=np.float32)
        elem_b = 4
        bpe = max(1, n_dim * k_dim * elem_b)
        max_ce = max(1, max_dequant_bytes // bpe)
        for c0 in range(0, len(uniq_e), max_ce):
            c1 = min(len(uniq_e), c0 + max_ce)
            ce_ids = uniq_e[c0:c1]
            w_sub = dequantize_xor_trellis_np(p_np[ce_ids], m_np[ce_ids], K=k_dim, L=L)
            for local_i, (st, cnt) in enumerate(zip(starts[c0:c1], counts[c0:c1])):
                sl = slice(int(st), int(st + cnt))
                out_f32[sl] = x_f32[lhs_np[sl]] @ w_sub[local_i].T
            del w_sub
        return mx.array(out_f32, dtype=out_dt)

    # GPU path: inspect active cold experts from sorted `cold_rhs_sorted` (0 extra sync when hoisted)
    rhs_np = (
        _cold_rhs_np
        if _cold_rhs_np is not None
        else np.asarray(cold_rhs_sorted, dtype=np.int32)  # guard: allow-sync
    )
    windowed_prefill = (dense_tasks is not None) if _is_windowed is None else bool(_is_windowed)
    if dense_tasks is None:
        _, inverse, counts = np.unique(rhs_np, return_inverse=True, return_counts=True)
        dense_tasks = counts[inverse] >= min_toks_per_expert
    four_token_prefill = (
        windowed_prefill and eff_dt == mx.float16 and L == 12 and k_dim == 2880
        and n_dim in (2880, 5760) and cold_packed.shape[0] == 32
        and supports_windowed_xort_prefill(mx)
    )
    dense_pos = np.flatnonzero(dense_tasks)
    sparse_pos = np.flatnonzero(~dense_tasks)
    if not dense_pos.size:
        return _launch_omx_qmv_metal(
            mx,
            x_2d,
            cold_lhs_sorted,
            cold_rhs_sorted,
            n_dim=n_dim,
            k_dim=k_dim,
            n_hot=0,
            hot_format="none",
            L=L,
            w_hot=None,
            s_hot=None,
            b_hot=None,
            xort_packed=cold_packed,
            xort_meta=cold_meta,
            bias=None,
        )

    elem_bytes = 4 if eff_dt == mx.float32 else 2
    bytes_per_expert = max(1, int(n_dim) * int(k_dim) * elem_bytes)
    max_chunk_e = max(1, int(max_dequant_bytes) // bytes_per_expert)
    x_mm = x_2d if x_2d.dtype == eff_dt else x_2d.astype(eff_dt)

    # Collect `(orig_slice_start, tensor)` segments and reassemble in exact sorted task order
    # Note: sparse experts can be interleaved with dense experts in sorted `rhs_np`; group all
    # sparse tasks into 1 QMV launch, then scatter/merge by task index!
    parts: list[tuple[np.ndarray, Any]] = []

    if sparse_pos.size:
        sp_pos_mx = mx.array(sparse_pos, dtype=mx.uint32)
        sp_y = _launch_omx_qmv_metal(
            mx,
            x_2d,
            cold_lhs_sorted[sp_pos_mx],
            cold_rhs_sorted[sp_pos_mx],
            n_dim=n_dim,
            k_dim=k_dim,
            n_hot=0,
            hot_format="none",
            L=L,
            w_hot=None,
            s_hot=None,
            b_hot=None,
            xort_packed=cold_packed,
            xort_meta=cold_meta,
            bias=None,
        )
        parts.append((sparse_pos, sp_y))

    dense_eids, starts, counts = np.unique(rhs_np[dense_pos], return_index=True, return_counts=True)
    n_dense = len(dense_eids)
    budget = _DequantScratchBudget(max_dequant_bytes) if _scratch_budget is None else _scratch_budget
    for c0 in range(0, n_dense, max_chunk_e):
        c1 = min(n_dense, c0 + max_chunk_e)
        chunk_eids = dense_eids[c0:c1]
        chunk_bytes = (c1 - c0) * bytes_per_expert
        stop = starts[c1 - 1] + counts[c1 - 1]
        chunk_pos = dense_pos[starts[c0]:stop]

        eids_mx = mx.array(chunk_eids, dtype=mx.uint32)
        pos_mx = mx.array(chunk_pos, dtype=mx.uint32)
        local_lhs_mx = cold_lhs_sorted[pos_mx]

        budget.reserve(mx, chunk_bytes)
        w_sub = dequantize_xor_trellis_metal(
            cold_packed, cold_meta, active_experts=eids_mx, K=k_dim, L=L, dtype=eff_dt,
        )
        if four_token_prefill:
            y_sub = _four_token_prefill(mx, x_mm, w_sub, local_lhs_mx, counts[c0:c1])
        else:
            rhs = np.repeat(np.arange(c1 - c0, dtype=np.uint32), counts[c0:c1])
            local_rhs_mx = mx.array(rhs, dtype=mx.uint32)
            y_sub = mx.gather_mm(
                x_mm[:, None, :],
                w_sub.swapaxes(-1, -2),
                lhs_indices=local_lhs_mx,
                rhs_indices=local_rhs_mx,
                sorted_indices=True,
            ).squeeze(-2)
        if y_sub.dtype != out_dt:
            y_sub = y_sub.astype(out_dt)
        del w_sub
        budget.record(mx, y_sub, chunk_bytes)
        parts.append((chunk_pos, y_sub))

    if _scratch_budget is None:
        budget.flush_trailing(mx)

    # Fast zero-scatter path when there is only 1 contiguous segment covering [0..m_cold)
    if len(parts) == 1 and int(parts[0][0].size) == m_cold:
        return parts[0][1]

    # Fast monotonic concat when all experts were dense (already contiguous chunks in ascending order)
    if not sparse_pos.size:
        return mx.concatenate([p[1] for p in parts], axis=0)

    # Reorder combined sparse + dense outputs back into exact sorted `cold_rhs_sorted` order
    all_pos = np.concatenate([p[0] for p in parts])
    all_y = mx.concatenate([p[1] for p in parts], axis=0)
    inv_pos = np.empty((m_cold,), dtype=np.int32)
    inv_pos[all_pos] = np.arange(m_cold, dtype=np.int32)
    return all_y[mx.array(inv_pos, dtype=mx.uint32)]


def _xort3_chunked_active_prefill(
    mx: Any,
    x_2d: Any,
    hot_packed: Any,
    hot_meta: Any,
    hot_lhs_sorted: Any,
    hot_rhs_sorted: Any,
    *,
    n_dim: int,
    k_dim: int,
    max_dequant_bytes: int,
    min_toks_per_expert: int = 1,
    dequant_dtype: Any | None = None,
    dense_tasks: np.ndarray | None = None,
    _hot_rhs_np: np.ndarray | None = None,
    _scratch_budget: _DequantScratchBudget | None = None,
) -> Any:
    """Memory-bounded (`<= max_dequant_bytes <= 512 MiB`) active-expert-only `xort3_g128` prefill."""
    m_hot = int(hot_rhs_sorted.size)
    out_dt = x_2d.dtype
    if m_hot == 0:
        return mx.zeros((0, n_dim), dtype=out_dt)

    eff_dt = out_dt if dequant_dtype is None else dequant_dtype
    if not _metal_active(mx):
        x_f32 = np.asarray(x_2d.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
        p_np = np.asarray(hot_packed, dtype=np.uint32)
        m_np = np.asarray(hot_meta, dtype=np.uint32)
        lhs_np = np.asarray(hot_lhs_sorted, dtype=np.int64)
        rhs_np = (
            _hot_rhs_np.astype(np.int64, copy=False)
            if _hot_rhs_np is not None
            else np.asarray(hot_rhs_sorted, dtype=np.int64)
        )
        uniq_e, starts, counts = np.unique(rhs_np, return_index=True, return_counts=True)
        out_f32 = np.empty((m_hot, n_dim), dtype=np.float32)
        bpe = max(1, n_dim * k_dim * 4)
        max_ce = max(1, max_dequant_bytes // bpe)
        for c0 in range(0, len(uniq_e), max_ce):
            c1 = min(len(uniq_e), c0 + max_ce)
            ce_ids = uniq_e[c0:c1]
            w_sub = dequantize_xort3_g128_np(p_np[ce_ids], m_np[ce_ids], K=k_dim)
            for local_i, (st, cnt) in enumerate(zip(starts[c0:c1], counts[c0:c1])):
                sl = slice(int(st), int(st + cnt))
                out_f32[sl] = x_f32[lhs_np[sl]] @ w_sub[local_i].T
            del w_sub
        return mx.array(out_f32, dtype=out_dt)

    rhs_np = (
        _hot_rhs_np
        if _hot_rhs_np is not None
        else np.asarray(hot_rhs_sorted, dtype=np.int32)  # guard: allow-sync
    )
    # Keep FP32 inputs on decoupled dequant so xort3's half2 QMV accumulator cannot narrow them.
    eff_min_toks = 1 if out_dt == mx.float32 else max(1, int(min_toks_per_expert))
    eff_dense = None if out_dt == mx.float32 else dense_tasks
    if eff_dense is None and eff_min_toks > 1:
        _, inverse, all_counts = np.unique(rhs_np, return_inverse=True, return_counts=True)
        eff_dense = all_counts[inverse] >= eff_min_toks

    dense_pos: np.ndarray | None = None
    parts: list[tuple[np.ndarray, Any]] = []
    if eff_dense is not None:
        dense_pos = np.flatnonzero(eff_dense)
        sparse_pos = np.flatnonzero(~eff_dense)
        if not dense_pos.size:
            return _launch_omx_qmv_metal(
                mx,
                x_2d,
                hot_lhs_sorted,
                hot_rhs_sorted,
                n_dim=n_dim,
                k_dim=k_dim,
                n_hot=int(hot_packed.shape[0]),
                hot_format="xort3_g128",
                L=DEFAULT_XORT_L,
                w_hot=hot_packed,
                s_hot=hot_meta,
                b_hot=None,
                xort_packed=None,
                xort_meta=None,
                bias=None,
            )
        if sparse_pos.size:
            sp_pos_mx = mx.array(sparse_pos, dtype=mx.uint32)
            sp_y = _launch_omx_qmv_metal(
                mx,
                x_2d,
                hot_lhs_sorted[sp_pos_mx],
                hot_rhs_sorted[sp_pos_mx],
                n_dim=n_dim,
                k_dim=k_dim,
                n_hot=int(hot_packed.shape[0]),
                hot_format="xort3_g128",
                L=DEFAULT_XORT_L,
                w_hot=hot_packed,
                s_hot=hot_meta,
                b_hot=None,
                xort_packed=None,
                xort_meta=None,
                bias=None,
            )
            parts.append((sparse_pos, sp_y))
        else:
            dense_pos = None

    active_rhs = rhs_np if dense_pos is None else rhs_np[dense_pos]
    uniq_e, starts, counts = np.unique(active_rhs, return_index=True, return_counts=True)
    elem_bytes = 4 if eff_dt == mx.float32 else 2
    bytes_per_expert = max(1, int(n_dim) * int(k_dim) * elem_bytes)
    max_chunk_e = max(1, int(max_dequant_bytes) // bytes_per_expert)
    x_mm = x_2d if x_2d.dtype == eff_dt else x_2d.astype(eff_dt)
    budget = _DequantScratchBudget(max_dequant_bytes) if _scratch_budget is None else _scratch_budget

    chunks: list[Any] = []
    n_uniq = len(uniq_e)
    for c0 in range(0, n_uniq, max_chunk_e):
        c1 = min(n_uniq, c0 + max_chunk_e)
        chunk_eids = uniq_e[c0:c1]
        chunk_bytes = (c1 - c0) * bytes_per_expert
        st = int(starts[c0])
        sp = int(starts[c1 - 1] + counts[c1 - 1])
        chunk_pos: np.ndarray | None = None
        if dense_pos is None:
            local_lhs_mx = hot_lhs_sorted[st:sp]
        else:
            chunk_pos = dense_pos[st:sp]
            local_lhs_mx = hot_lhs_sorted[mx.array(chunk_pos, dtype=mx.uint32)]
        local_rhs_mx = mx.array(
            np.repeat(np.arange(c1 - c0, dtype=np.uint32), counts[c0:c1]),
            dtype=mx.uint32,
        )
        budget.reserve(mx, chunk_bytes)
        if int(chunk_eids[-1]) - int(chunk_eids[0]) + 1 == len(chunk_eids):
            # Contiguous sorted expert span -> zero-copy view instead of gather copy.
            e0, e1 = int(chunk_eids[0]), int(chunk_eids[-1]) + 1
            p_sub = hot_packed[e0:e1]
            m_sub = hot_meta[e0:e1]
        else:
            # dequantize_xort3_metal does not yet take active_experts; gather only sparse holes.
            eids_mx = mx.array(chunk_eids, dtype=mx.uint32)
            p_sub = hot_packed[eids_mx]
            m_sub = hot_meta[eids_mx]
        w_sub = dequantize_xort3_metal(p_sub, m_sub, K=k_dim, dtype=eff_dt)
        y_sub = mx.gather_mm(
            x_mm[:, None, :],
            w_sub.swapaxes(-1, -2),
            lhs_indices=local_lhs_mx,
            rhs_indices=local_rhs_mx,
            sorted_indices=True,
        ).squeeze(-2)
        if y_sub.dtype != out_dt:
            y_sub = y_sub.astype(out_dt)
        del p_sub, m_sub, w_sub
        budget.record(mx, y_sub, chunk_bytes)
        if chunk_pos is None:
            chunks.append(y_sub)
        else:
            parts.append((chunk_pos, y_sub))

    if _scratch_budget is None:
        budget.flush_trailing(mx)

    if dense_pos is None:
        return chunks[0] if len(chunks) == 1 else mx.concatenate(chunks, axis=0)
    all_pos = np.concatenate([p[0] for p in parts])
    all_y = mx.concatenate([p[1] for p in parts], axis=0)
    inv_pos = np.empty((m_hot,), dtype=np.int32)
    inv_pos[all_pos] = np.arange(m_hot, dtype=np.int32)
    return all_y[mx.array(inv_pos, dtype=mx.uint32)]


def _hot_gather_qmm_sorted(
    mx: Any,
    x_2d: Any,
    lhs_sorted: Any,
    rhs_sorted: Any,
    *,
    hot_format: str,
    w_hot: Any,
    s_hot: Any,
    b_hot: Any | None,
    k_dim: int | None = None,
    n_dim: int | None = None,
    max_dequant_bytes: int = DEFAULT_PREFILL_DEQUANT_MAX_BYTES,
    min_toks_per_expert: int = 1,
    dequant_dtype: Any | None = None,
    dense_tasks: np.ndarray | None = None,
    _hot_rhs_np: np.ndarray | None = None,
    _scratch_budget: _DequantScratchBudget | None = None,
) -> Any:
    if hot_format == "xort3_g128":
        eff_k = int(x_2d.shape[-1]) if k_dim is None else int(k_dim)
        eff_n = int(w_hot.shape[1]) if n_dim is None else int(n_dim)
        return _xort3_chunked_active_prefill(
            mx,
            x_2d,
            w_hot,
            s_hot,
            lhs_sorted,
            rhs_sorted,
            n_dim=eff_n,
            k_dim=eff_k,
            max_dequant_bytes=max_dequant_bytes,
            min_toks_per_expert=min_toks_per_expert,
            dequant_dtype=dequant_dtype,
            dense_tasks=dense_tasks,
            _hot_rhs_np=_hot_rhs_np,
            _scratch_budget=_scratch_budget,
        )
    out_dt = x_2d.dtype
    x_in = x_2d[:, None, :]
    if hot_format == "mxfp4":
        y = mx.gather_qmm(
            x_in,
            w_hot,
            s_hot,
            lhs_indices=lhs_sorted,
            rhs_indices=rhs_sorted,
            transpose=True,
            group_size=32,
            bits=4,
            mode="mxfp4",
            sorted_indices=True,
        ).squeeze(-2)
        return y if y.dtype == out_dt else y.astype(out_dt)
    if hot_format == "affine_q4_g64":
        s_al = s_hot if (out_dt not in (mx.bfloat16, mx.float16) or s_hot.dtype == out_dt) else s_hot.astype(out_dt)
        b_al = b_hot if (b_hot is None or out_dt not in (mx.bfloat16, mx.float16) or b_hot.dtype == out_dt) else b_hot.astype(out_dt)
        y = mx.gather_qmm(
            x_in,
            w_hot,
            s_al,
            b_al,
            lhs_indices=lhs_sorted,
            rhs_indices=rhs_sorted,
            transpose=True,
            group_size=64,
            bits=4,
            mode="affine",
            sorted_indices=True,
        ).squeeze(-2)
        return y if y.dtype == out_dt else y.astype(out_dt)
    raise ValueError(f"Unsupported hot_format={hot_format!r}")


# ---------------------------------------------------------------------------
# 6. Public Production APIs
# ---------------------------------------------------------------------------


def moe_xort_mixed_qmv(
    x: Any,
    rhs_indices: Any,
    *,
    k_dim: int,
    n_dim: int,
    n_hot: int = 0,
    hot_format: str = "none",
    L: int = DEFAULT_XORT_L,
    w_hot: Any | None = None,
    s_hot: Any | None = None,
    b_hot: Any | None = None,
    xort_packed: Any | None = None,
    xort_meta: Any | None = None,
    bias: Any | None = None,
    lhs_indices: Any | None = None,
    sorted_indices: bool = False,
    prefill_dequant_min_m: int | None = None,
    prefill_min_toks_per_expert: int | None = None,
    prefill_dequant_max_bytes: int | None = None,
    dequant_dtype: Any | None = None,
    split: int | None = None,
    _dense_cold_tasks: np.ndarray | None = None,
    _dense_hot_tasks: np.ndarray | None = None,
    _cold_rhs_np: np.ndarray | None = None,
    _hot_rhs_np: np.ndarray | None = None,
    _is_windowed: bool | None = None,
    _scratch_budget: _DequantScratchBudget | None = None,
) -> Any:
    """Single-projection offline-permuted `oMX-XORT` gathered quantized matmul.

    Routes `[0, n_hot)` hot experts to `hot_format` (`"mxfp4"` or `"affine_q4_g64"`) and
    `[n_hot, E)` cold experts to `xort_g128_v1` (`L in {12, 14, 16}`):
      - Low-batch decode (`M_tok < prefill_dequant_min_m`): zero-SRAM, zero-spill Metal QMV.
      - Prefill (`M_tok >= prefill_dequant_min_m`): native `mx.gather_qmm` for hot tasks +
        strictly `<= prefill_dequant_max_bytes` (`<= 512 MiB`) active-expert-only chunked
        dequantization for dense experts (and zero-dequant QMV for sparse tails).
      - `prefill_min_toks_per_expert=None` resolves `eff_min_toks=16` for mixed / `xort3_g128`
        per-expert routing (`8` for uniform `"none"`) while keeping the `eff_min_m` entry
        crossover anchored at `8` (`256` on `256E, top_k=8` `xort3_g128`); passing an explicit
        `int` also scales `eff_min_m` directly (e.g. `10**6` still raises `eff_min_m` unless
        `prefill_dequant_min_m` is passed explicitly).
    """
    mx = _import_mlx()
    hfmt = normalize_hot_format(hot_format)
    depth = _validate_depth(L)
    k_i = _validate_positive_int(k_dim, "k_dim")
    n_i = _validate_positive_int(n_dim, "n_dim")
    nh = _validate_int_not_bool(n_hot, "n_hot")
    if nh < 0:
        raise ValueError(f"n_hot must be >= 0, got {nh}")
    if nh > 0 and hfmt == "none":
        raise ValueError(f"hot_format='none' requires n_hot == 0, got n_hot={nh}")
    eff_min_toks = resolve_prefill_min_toks_per_expert(
        prefill_min_toks_per_expert, hot_format=hfmt, n_hot=nh
    )
    max_dq_bytes = resolve_prefill_dequant_max_bytes(
        prefill_dequant_max_bytes, hot_format=hfmt, n_hot=nh
    )

    x_mx = x if isinstance(x, mx.array) else mx.array(x)
    if x_mx.ndim < 1 or int(x_mx.shape[-1]) != k_i:
        raise ValueError(f"x last dim {x_mx.shape[-1] if x_mx.ndim else None} != k_dim={k_i}")
    x_2d = mx.contiguous(x_mx if x_mx.ndim == 2 else x_mx.reshape(-1, k_i))
    m_tokens = int(x_2d.shape[0])

    rhs_mx = rhs_indices if isinstance(rhs_indices, mx.array) else mx.array(rhs_indices)
    out_prefix = rhs_mx.shape
    rhs_flat = rhs_mx.reshape(-1).astype(mx.uint32)
    m_tasks = int(rhs_flat.size)
    if m_tasks == 0:
        return mx.zeros((*out_prefix, n_i), dtype=x_2d.dtype)

    if lhs_indices is None:
        if rhs_mx.ndim == 2:
            b_dim, top_k = int(rhs_mx.shape[0]), int(rhs_mx.shape[1])
            if m_tokens != b_dim:
                raise ValueError(f"x rows ({m_tokens}) != rhs_indices batch ({b_dim})")
            lhs_flat = _get_lhs_repeat(mx, b_dim, top_k)
        elif rhs_mx.ndim == 1:
            if m_tokens == 1:
                lhs_flat = _get_lhs_repeat(mx, 1, m_tasks)
            elif m_tokens == m_tasks:
                lhs_flat = _get_lhs_repeat(mx, m_tasks, 1)
            else:
                raise ValueError(f"Ambiguous lhs_indices for x={x_mx.shape}, rhs={rhs_mx.shape}")
        else:
            raise ValueError(f"Unsupported rhs_indices.ndim={rhs_mx.ndim}")
    else:
        lhs_mx = lhs_indices if isinstance(lhs_indices, mx.array) else mx.array(lhs_indices)
        lhs_flat = lhs_mx.reshape(-1).astype(mx.uint32)
        if int(lhs_flat.size) != m_tasks:
            raise ValueError(f"lhs_indices size ({lhs_flat.size}) != rhs_indices size ({m_tasks})")

    wh_mx, sh_mx, bh_mx = _validate_hot_tensors(mx, hfmt, nh, n_i, k_i, w_hot, s_hot, b_hot)
    e_cold = 0
    xp_mx: Any | None = None
    xm_mx: Any | None = None
    if xort_packed is not None and xort_meta is not None:
        e_cold, xn, _, is_2d = validate_xort_g128_tensors(xort_packed, xort_meta, K=k_i, L=depth)
        if is_2d or xn != n_i:
            raise ValueError(f"xort_packed must be 3D (E_cold, {n_i}, n_g128*8), got {xort_packed.shape}")
        xp_mx = xort_packed if isinstance(xort_packed, mx.array) else mx.array(xort_packed, dtype=mx.uint32)
        xm_mx = xort_meta if isinstance(xort_meta, mx.array) else mx.array(xort_meta, dtype=mx.uint32)
    e_total = nh + e_cold
    if e_total <= 0:
        raise ValueError("At least one hot or cold expert must be provided")

    bias_mx = None if bias is None else (bias if isinstance(bias, mx.array) else mx.array(bias))
    eff_top_k = (
        int(rhs_mx.shape[1])
        if rhs_mx.ndim == 2
        else max(1, (m_tasks + max(1, m_tokens) - 1) // max(1, m_tokens))
    )
    eff_min_m = resolve_prefill_dequant_min_m(
        prefill_dequant_min_m,
        e_cold=e_cold,
        top_k=eff_top_k,
        n_hot=nh,
        min_toks_per_expert=(
            DEFAULT_PREFILL_MIN_TOKS_PER_EXPERT
            if prefill_min_toks_per_expert is None
            else eff_min_toks
        ),
        hot_format=hfmt,
    )
    force_decoupled_f32 = x_2d.dtype == mx.float32 and hfmt == "xort3_g128"

    # Pure hot checkpoint (all experts hot)
    if e_cold == 0:
        assert wh_mx is not None and sh_mx is not None
        if hfmt == "xort3_g128" and _metal_active(mx) and (not force_decoupled_f32) and m_tokens < eff_min_m:
            y_flat = _launch_omx_qmv_metal(
                mx,
                x_2d,
                lhs_flat,
                rhs_flat,
                n_dim=n_i,
                k_dim=k_i,
                n_hot=nh,
                hot_format=hfmt,
                L=depth,
                w_hot=wh_mx,
                s_hot=sh_mx,
                b_hot=None,
                xort_packed=None,
                xort_meta=None,
                bias=bias_mx,
            )
            return y_flat if len(out_prefix) == 1 else y_flat.reshape(*out_prefix, n_i)
        hot_budget = (
            (_DequantScratchBudget(max_dq_bytes) if _scratch_budget is None else _scratch_budget)
            if (hfmt == "xort3_g128" and _metal_active(mx))
            else None
        )
        if sorted_indices:
            y = _hot_gather_qmm_sorted(
                mx,
                x_2d,
                lhs_flat,
                rhs_flat,
                hot_format=hfmt,
                w_hot=wh_mx,
                s_hot=sh_mx,
                b_hot=bh_mx,
                k_dim=k_i,
                n_dim=n_i,
                max_dequant_bytes=max_dq_bytes,
                min_toks_per_expert=eff_min_toks,
                dequant_dtype=dequant_dtype,
                dense_tasks=_dense_hot_tasks,
                _hot_rhs_np=_hot_rhs_np,
                _scratch_budget=hot_budget,
            )
            if bias_mx is not None:
                y = y + bias_mx[rhs_flat].astype(y.dtype)
        else:
            order = mx.argsort(rhs_flat)
            inv = mx.argsort(order)
            rs = rhs_flat[order]
            ls = lhs_flat[order]
            ys = _hot_gather_qmm_sorted(
                mx,
                x_2d,
                ls,
                rs,
                hot_format=hfmt,
                w_hot=wh_mx,
                s_hot=sh_mx,
                b_hot=bh_mx,
                k_dim=k_i,
                n_dim=n_i,
                max_dequant_bytes=max_dq_bytes,
                min_toks_per_expert=eff_min_toks,
                dequant_dtype=dequant_dtype,
                _scratch_budget=hot_budget,
            )
            y = ys[inv]
            if bias_mx is not None:
                y = y + bias_mx[rhs_flat].astype(y.dtype)
        if _scratch_budget is None and hot_budget is not None:
            hot_budget.flush_trailing(mx)
        return y if len(out_prefix) == 1 else y.reshape(*out_prefix, n_i)

    # Low-batch Metal QMV path (zero dequant scratch, zero host sync)
    if _metal_active(mx) and (not force_decoupled_f32) and m_tokens < eff_min_m:
        y_flat = _launch_omx_qmv_metal(
            mx,
            x_2d,
            lhs_flat,
            rhs_flat,
            n_dim=n_i,
            k_dim=k_i,
            n_hot=nh,
            hot_format=hfmt,
            L=depth,
            w_hot=wh_mx,
            s_hot=sh_mx,
            b_hot=bh_mx,
            xort_packed=xp_mx,
            xort_meta=xm_mx,
            bias=bias_mx,
        )
        return y_flat if len(out_prefix) == 1 else y_flat.reshape(*out_prefix, n_i)

    # Prefill or CPU fallback: sort once (if not already sorted), split hot vs cold, chunk-dequant cold
    if sorted_indices:
        rhs_s, lhs_s, inv_order = rhs_flat, lhs_flat, None
    else:
        order = mx.argsort(rhs_flat)
        rhs_s = rhs_flat[order]
        lhs_s = lhs_flat[order]
        inv_order = mx.argsort(order)

    if nh == 0:
        split_idx = 0
    elif split is not None:
        split_idx = int(split)
    else:
        split_idx = int(mx.sum(rhs_s < mx.array(nh, dtype=mx.uint32)).item())  # guard: allow-sync

    scratch_budget = (
        (_DequantScratchBudget(max_dq_bytes) if _scratch_budget is None else _scratch_budget)
        if _metal_active(mx)
        else None
    )
    y_parts: list[Any] = []
    if split_idx > 0:
        assert wh_mx is not None and sh_mx is not None
        y_hot = _hot_gather_qmm_sorted(
            mx,
            x_2d,
            lhs_s[:split_idx],
            rhs_s[:split_idx],
            hot_format=hfmt,
            w_hot=wh_mx,
            s_hot=sh_mx,
            b_hot=bh_mx,
            k_dim=k_i,
            n_dim=n_i,
            max_dequant_bytes=max_dq_bytes,
            min_toks_per_expert=eff_min_toks,
            dequant_dtype=dequant_dtype,
            dense_tasks=_dense_hot_tasks if sorted_indices else None,
            _hot_rhs_np=_hot_rhs_np if sorted_indices else None,
            _scratch_budget=scratch_budget,
        )
        y_parts.append(y_hot)
    if split_idx < m_tasks:
        assert xp_mx is not None and xm_mx is not None
        cold_rhs = rhs_s[split_idx:] if nh == 0 else (rhs_s[split_idx:] - mx.array(nh, dtype=mx.uint32))
        y_cold = _cold_xort_chunked_active_prefill(
            mx,
            x_2d,
            xp_mx,
            xm_mx,
            lhs_s[split_idx:],
            cold_rhs,
            n_dim=n_i,
            k_dim=k_i,
            L=depth,
            min_toks_per_expert=eff_min_toks,
            max_dequant_bytes=max_dq_bytes,
            dequant_dtype=dequant_dtype,
            dense_tasks=_dense_cold_tasks,
            _cold_rhs_np=_cold_rhs_np if sorted_indices else None,
            _is_windowed=_is_windowed,
            _scratch_budget=scratch_budget,
        )
        y_parts.append(y_cold)

    if _scratch_budget is None and scratch_budget is not None:
        scratch_budget.flush_trailing(mx)

    y_sorted = y_parts[0] if len(y_parts) == 1 else mx.concatenate(y_parts, axis=0)
    if bias_mx is not None:
        y_sorted = y_sorted + bias_mx[rhs_s].astype(y_sorted.dtype)
    y_flat = y_sorted if inv_order is None else y_sorted[inv_order]
    return y_flat if len(out_prefix) == 1 else y_flat.reshape(*out_prefix, n_i)


def moe_xort_mixed_switch_glu(
    x: Any,
    experts: Any,
    *,
    k_dim: int,
    interm_dim: int,
    n_hot: int = 0,
    hot_format: str = "none",
    L: int = DEFAULT_XORT_L,
    act: str = "clamped_swiglu",
    gu_layout: str = "split",
    swiglu_limit: float = DEFAULT_SWIGLU_LIMIT,
    swiglu_alpha: float = DEFAULT_SWIGLU_ALPHA,
    gu_w_hot: Any | None = None,
    gu_s_hot: Any | None = None,
    gu_b_hot: Any | None = None,
    gu_xort_packed: Any | None = None,
    gu_xort_meta: Any | None = None,
    dn_w_hot: Any | None = None,
    dn_s_hot: Any | None = None,
    dn_b_hot: Any | None = None,
    dn_xort_packed: Any | None = None,
    dn_xort_meta: Any | None = None,
    gu_bias: Any | None = None,
    gate_bias: Any | None = None,
    up_bias: Any | None = None,
    dn_bias: Any | None = None,
    scores: Any | None = None,
    residual: Any | None = None,
    fused_gu_max_m: int = DEFAULT_FUSED_GU_MAX_M,
    prefill_dequant_min_m: int | None = None,
    prefill_min_toks_per_expert: int | None = None,
    prefill_dequant_max_bytes: int | None = None,
    group_decode_tasks: bool = False,
    prefill_routing_window: int | None = None,
    dequant_dtype: Any | None = None,
) -> Any:
    """Unified offline-permuted `oMX-XORT` MoE SwitchGLU (`uniform-xort`, `mxfp4|xort`, `affine_q4_g64|xort`).

    Dispatch policy:
      - **Fast `B=1` / low-batch (`M_tasks <= fused_gu_max_m` and `M_tok < prefill_dequant_min_m` on Metal):**
        Fused zero-SRAM, zero-spill `gate_up (+ bias) + act` QMV -> `down` QMV (+ exact FP32
        `dn + dn_bias` weighted combine into BF16 when `scores` is provided).
      - **Medium batch (`fused_gu_max_m < M_tasks` and `M_tok < prefill_dequant_min_m` on Metal):**
        Unfused mixed QMV `gate_up` -> compiled `act` -> mixed QMV `down`.
      - **Grouped decode (`group_decode_tasks=True`, `M_tok >= 2`, `M_tasks <= 256`, `L=12`,
        `K, I % 64 == 0`, `gu_layout="split"`):** partitions same-expert tasks into `{4, 2, 1}`
        groups using the unchanged 6-bit packed `uint32[M_tasks]` route kernel for `M_tasks <= 64`
        and the wide 8-bit packed `uint32[M_tasks, 2]` (`[size, packed_4x_u8]`) route kernel for
        `64 < M_tasks <= 256` (falling back to ungrouped decode when `M_tasks > 256`).
        `gate_up` still honors `fused_gu_max_m` (default `DEFAULT_FUSED_GU_MAX_M=64`):
        `M_tasks <= fused_gu_max_m` uses fused grouped `gate_up + act`, while
        `M_tasks > fused_gu_max_m` uses unfused grouped `gate_up` -> compiled `act`
        (`moe_xort_mixed_switch_glu` and `OmxXortMoEWeights` callers enabling grouped decode
        for `64 < M_tasks <= 256` can pass `fused_gu_max_m=256` to keep `gate_up + act` fused).
      - **Prefill (`M_tok >= prefill_dequant_min_m` or CPU):**
        Single hoisted `argsort` + single hoisted hot/cold `split` across `gate_up` & `down`,
        with strictly `<= prefill_dequant_max_bytes` (`<= 512 MiB`) active-expert-only chunked
        dequantization under a shared scratch budget (NEVER full-`E` dense dequantization).
      - `prefill_min_toks_per_expert=None` uses `eff_min_toks=16` for mixed / `xort3_g128`
        per-expert routing (`8` for uniform `"none"`) while keeping the `eff_min_m` entry
        crossover anchored at `8` (`256` on `256E, top_k=8` `xort3_g128`); passing an explicit
        `int` also scales `eff_min_m` directly (e.g. `10**6` still raises `eff_min_m` unless
        `prefill_dequant_min_m` is passed explicitly).
    """
    mx = _import_mlx()
    hfmt = normalize_hot_format(hot_format)
    act_n = normalize_moe_act(act)
    lay = normalize_gu_layout(gu_layout)
    depth = _validate_depth(L)
    k_i = _validate_positive_int(k_dim, "k_dim")
    i_i = _validate_positive_int(interm_dim, "interm_dim")
    nh = _validate_int_not_bool(n_hot, "n_hot")
    fgm = _validate_int_not_bool(fused_gu_max_m, "fused_gu_max_m")
    if nh < 0:
        raise ValueError(f"n_hot must be >= 0, got {nh}")
    if nh > 0 and hfmt == "none":
        raise ValueError(f"hot_format='none' requires n_hot == 0, got n_hot={nh}")
    eff_min_toks = resolve_prefill_min_toks_per_expert(
        prefill_min_toks_per_expert, hot_format=hfmt, n_hot=nh
    )
    max_dq_bytes = resolve_prefill_dequant_max_bytes(
        prefill_dequant_max_bytes, hot_format=hfmt, n_hot=nh
    )

    x_mx = x if isinstance(x, mx.array) else mx.array(x)
    exp_mx = experts if isinstance(experts, mx.array) else mx.array(experts)
    if x_mx.ndim < 1 or int(x_mx.shape[-1]) != k_i:
        raise ValueError(f"x last dim {x_mx.shape[-1] if x_mx.ndim else None} != k_dim={k_i}")
    top_k = int(exp_mx.shape[-1])
    x_2d = mx.contiguous(x_mx if x_mx.ndim == 2 else x_mx.reshape(-1, k_i))
    m_tokens = int(x_2d.shape[0])
    eid_flat = exp_mx.reshape(-1).astype(mx.uint32)
    m_tasks = int(eid_flat.size)
    if m_tasks == 0:
        if scores is not None:
            out_z = mx.zeros((*exp_mx.shape[:-1], k_i), dtype=mx.bfloat16)
            if residual is None:
                return out_z
            resid_mx = residual if isinstance(residual, mx.array) else mx.array(residual)
            return resid_mx.astype(mx.bfloat16) + out_z
        return mx.zeros((*exp_mx.shape, k_i), dtype=x_2d.dtype)
    if m_tasks != m_tokens * top_k:
        raise ValueError(f"Mismatch between x tokens ({m_tokens}) * top_k ({top_k}) and experts.size ({m_tasks})")

    gu_wh, gu_sh, gu_bh = _validate_hot_tensors(mx, hfmt, nh, 2 * i_i, k_i, gu_w_hot, gu_s_hot, gu_b_hot)
    dn_wh, dn_sh, dn_bh = _validate_hot_tensors(mx, hfmt, nh, k_i, i_i, dn_w_hot, dn_s_hot, dn_b_hot)

    e_cold = 0
    gu_xp = gu_xm = dn_xp = dn_xm = None
    if gu_xort_packed is not None and gu_xort_meta is not None:
        e_cold, gn, _, g2d = validate_xort_g128_tensors(gu_xort_packed, gu_xort_meta, K=k_i, L=depth)
        d_cold, dn_n, _, d2d = validate_xort_g128_tensors(dn_xort_packed, dn_xort_meta, K=i_i, L=depth)
        if g2d or d2d or gn != 2 * i_i or dn_n != k_i or e_cold != d_cold:
            raise ValueError(
                f"Incompatible cold XORT shapes: gu={gu_xort_packed.shape}, dn={getattr(dn_xort_packed, 'shape', None)}"
            )
        gu_xp = gu_xort_packed if isinstance(gu_xort_packed, mx.array) else mx.array(gu_xort_packed, dtype=mx.uint32)
        gu_xm = gu_xort_meta if isinstance(gu_xort_meta, mx.array) else mx.array(gu_xort_meta, dtype=mx.uint32)
        dn_xp = dn_xort_packed if isinstance(dn_xort_packed, mx.array) else mx.array(dn_xort_packed, dtype=mx.uint32)
        dn_xm = dn_xort_meta if isinstance(dn_xort_meta, mx.array) else mx.array(dn_xort_meta, dtype=mx.uint32)

    if nh + e_cold <= 0:
        raise ValueError("At least one hot or cold expert must be provided")

    gu_b_mx = _normalize_gu_bias(mx, gu_bias, gate_bias, up_bias, gu_layout=lay)
    dn_b_mx = None if dn_bias is None else (dn_bias if isinstance(dn_bias, mx.array) else mx.array(dn_bias))
    scores_mx = None if scores is None else (scores if isinstance(scores, mx.array) else mx.array(scores))
    resid_mx = None if residual is None else (residual if isinstance(residual, mx.array) else mx.array(residual))

    eff_min_m = resolve_prefill_dequant_min_m(
        prefill_dequant_min_m,
        e_cold=e_cold,
        top_k=top_k,
        n_hot=nh,
        min_toks_per_expert=(
            DEFAULT_PREFILL_MIN_TOKS_PER_EXPERT
            if prefill_min_toks_per_expert is None
            else eff_min_toks
        ),
        hot_format=hfmt,
    )
    force_decoupled_f32 = x_2d.dtype == mx.float32 and hfmt == "xort3_g128"

    # Fast zero-dequant Metal QMV path for low-batch decode (including B=1 fused gate_up + act!)
    if _metal_active(mx) and (e_cold > 0 or hfmt == "xort3_g128") and (not force_decoupled_f32) and m_tokens < eff_min_m:
        lhs_gu = _get_lhs_repeat(mx, m_tokens, top_k)
        lhs_dn = _get_lhs_repeat(mx, m_tasks, 1)

        decode_routes = None
        wide_routes = False
        if (
            group_decode_tasks
            and 2 <= m_tokens
            and m_tasks <= _GROUPED_DECODE_MAX_TASKS
            and depth == 12
            and k_i % 64 == 0
            and i_i % 64 == 0
            and lay == "split"
            and act_n in VALID_MOE_ACTS
        ):
            if m_tasks <= _GROUPED_DECODE_NARROW_MAX_TASKS:
                tg_r = 32 if m_tasks <= 32 else 64
                decode_routes = _get_decode_routes_kernel(mx)(
                    inputs=[eid_flat, _get_u32_params(mx, m_tasks)],
                    grid=(tg_r, 1, 1), threadgroup=(tg_r, 1, 1),
                    output_shapes=[(m_tasks,)], output_dtypes=[mx.uint32],
                )[0]
            else:
                wide_routes = True
                tg_r = ((m_tasks + 31) // 32) * 32
                decode_routes = _get_decode_routes_kernel(mx, wide=True)(
                    inputs=[eid_flat, _get_u32_params(mx, m_tasks)],
                    grid=(tg_r, 1, 1), threadgroup=(tg_r, 1, 1),
                    output_shapes=[(m_tasks, 2)], output_dtypes=[mx.uint32],
                )[0]

        if decode_routes is not None and m_tasks <= fgm:
            act_params = (swiglu_limit, swiglu_alpha) if act_n == "clamped_swiglu" else ()
            mid = _launch_grouped_decode(
                mx, x_2d, lhs_gu, eid_flat, decode_routes, gu_xp, gu_xm, gu_b_mx,
                2 * i_i, k_i, act_params,
                n_hot=nh, hot_format=hfmt, w_hot=gu_wh, s_hot=gu_sh, b_hot=gu_bh, act=act_n,
                wide_routes=wide_routes,
            )
        elif m_tasks <= fgm:
            mid = _launch_omx_fused_gu_act_metal(
                mx,
                x_2d,
                lhs_gu,
                eid_flat,
                interm_dim=i_i,
                k_dim=k_i,
                n_hot=nh,
                hot_format=hfmt,
                L=depth,
                act=act_n,
                gu_layout=lay,
                swiglu_limit=swiglu_limit,
                swiglu_alpha=swiglu_alpha,
                w_hot=gu_wh,
                s_hot=gu_sh,
                b_hot=gu_bh,
                xort_packed=gu_xp,
                xort_meta=gu_xm,
                bias=gu_b_mx,
            )
        else:
            gu_out = _launch_omx_qmv_metal(
                mx,
                x_2d,
                lhs_gu,
                eid_flat,
                n_dim=2 * i_i,
                k_dim=k_i,
                n_hot=nh,
                hot_format=hfmt,
                L=depth,
                w_hot=gu_wh,
                s_hot=gu_sh,
                b_hot=gu_bh,
                xort_packed=gu_xp,
                xort_meta=gu_xm,
                bias=gu_b_mx,
                decode_routes=decode_routes,
                wide_routes=wide_routes,
            )
            mid = _get_compiled_act(mx, act_n, lay, swiglu_limit, swiglu_alpha)(gu_out)

        # Defer dn_bias into exact FP32 combine when `scores` is given; else apply inline in QMV
        dn_inline_bias = None if scores_mx is not None else dn_b_mx
        dn_flat = _launch_omx_qmv_metal(
            mx,
            mid,
            lhs_dn,
            eid_flat,
            n_dim=k_i,
            k_dim=i_i,
            n_hot=nh,
            hot_format=hfmt,
            L=depth,
            w_hot=dn_wh,
            s_hot=dn_sh,
            b_hot=dn_bh,
            xort_packed=dn_xp,
            xort_meta=dn_xm,
            bias=dn_inline_bias,
            decode_routes=decode_routes,
            wide_routes=wide_routes,
        )
        dn_per_exp = dn_flat.reshape(*exp_mx.shape, k_i)
        if scores_mx is None:
            return dn_per_exp
        return _combine_expert_outputs_f32_to_bf16(
            mx,
            dn_per_exp,
            scores_mx,
            dn_bias=dn_b_mx,
            experts=exp_mx,
            residual=resid_mx,
        )

    # Prefill (M_tok >= eff_min_m), pure-hot, or CPU path:
    # Hoist single argsort + single host transfer across gate_up and down (3 -> 1 sync/layer)!
    if prefill_routing_window is not None and prefill_routing_window < 1:
        raise ValueError("prefill_routing_window must be positive")
    order = mx.argsort(eid_flat)
    rhs_s = eid_flat[order]
    lhs_gu_s = (order // top_k).astype(mx.uint32)
    inv_order = mx.argsort(order)

    is_gpu_prefill = _metal_active(mx) and (m_tokens >= eff_min_m or force_decoupled_f32)
    dense_cold_tasks: np.ndarray | None = None
    dense_hot_tasks: np.ndarray | None = None
    cold_rhs_np: np.ndarray | None = None
    hot_rhs_np: np.ndarray | None = None
    is_windowed = False

    if is_gpu_prefill and e_cold > 0 and prefill_routing_window is None:
        rhs_np = np.asarray(rhs_s, dtype=np.int32)  # guard: allow-sync
        shared_split: int | None = 0 if nh == 0 else int(np.searchsorted(rhs_np, nh, side="left"))
        if shared_split > 0:
            hot_rhs_np = rhs_np[:shared_split]
            if hfmt == "xort3_g128" and eff_min_toks > 1 and not force_decoupled_f32:
                _, h_inv, h_cnt = np.unique(hot_rhs_np, return_inverse=True, return_counts=True)
                dense_hot_tasks = h_cnt[h_inv] >= eff_min_toks
        cold_rhs_np = rhs_np[shared_split:] if nh == 0 else (rhs_np[shared_split:] - nh)
        if cold_rhs_np.size > 0:
            _, inverse, counts = np.unique(cold_rhs_np, return_inverse=True, return_counts=True)
            dense_cold_tasks = counts[inverse] >= eff_min_toks
        else:
            dense_cold_tasks = np.empty((0,), dtype=bool)
    elif is_gpu_prefill and e_cold == 0 and hfmt == "xort3_g128":
        shared_split = m_tasks
        hot_rhs_np = np.asarray(rhs_s, dtype=np.int32)  # guard: allow-sync
        if hot_rhs_np.size > 0 and eff_min_toks > 1 and not force_decoupled_f32:
            _, h_inv, h_cnt = np.unique(hot_rhs_np, return_inverse=True, return_counts=True)
            dense_hot_tasks = h_cnt[h_inv] >= eff_min_toks
    elif nh == 0:
        shared_split = 0
    elif e_cold == 0:
        shared_split = m_tasks
    else:
        shared_split = int(mx.sum(rhs_s < mx.array(nh, dtype=mx.uint32)).item())  # guard: allow-sync

    # Keep the same dot product for each assignment as in the original prompt
    # windows. Reuse each dense weight slab across the complete prefill.
    if prefill_routing_window is not None and nh == 0 and m_tokens > prefill_routing_window:
        experts_np = np.asarray(rhs_s, dtype=np.int32)  # guard: allow-sync
        token_np = np.asarray(lhs_gu_s, dtype=np.int32)  # guard: allow-sync
        window_expert = (token_np // prefill_routing_window) * e_cold + experts_np
        counts = np.bincount(window_expert)
        dense_cold_tasks = counts[window_expert] >= eff_min_toks
        cold_rhs_np = experts_np
        is_windowed = True

    child_min_m = 1 if (m_tokens >= eff_min_m or force_decoupled_f32) else eff_min_m
    shared_budget = _DequantScratchBudget(max_dq_bytes) if _metal_active(mx) else None
    gu_s = moe_xort_mixed_qmv(
        x_2d,
        rhs_s,
        k_dim=k_i,
        n_dim=2 * i_i,
        n_hot=nh,
        hot_format=hfmt,
        L=depth,
        w_hot=gu_wh,
        s_hot=gu_sh,
        b_hot=gu_bh,
        xort_packed=gu_xp,
        xort_meta=gu_xm,
        bias=gu_b_mx,
        lhs_indices=lhs_gu_s,
        sorted_indices=True,
        prefill_dequant_min_m=child_min_m,
        prefill_min_toks_per_expert=eff_min_toks,
        prefill_dequant_max_bytes=max_dq_bytes,
        dequant_dtype=dequant_dtype,
        split=shared_split,
        _dense_cold_tasks=dense_cold_tasks,
        _dense_hot_tasks=dense_hot_tasks,
        _cold_rhs_np=cold_rhs_np,
        _hot_rhs_np=hot_rhs_np,
        _is_windowed=is_windowed,
        _scratch_budget=shared_budget,
    )
    mid_s = _get_compiled_act(mx, act_n, lay, swiglu_limit, swiglu_alpha)(gu_s)
    lhs_dn_s = _get_lhs_repeat(mx, m_tasks, 1)
    dn_inline_bias = None if scores_mx is not None else dn_b_mx
    dn_s = moe_xort_mixed_qmv(
        mid_s,
        rhs_s,
        k_dim=i_i,
        n_dim=k_i,
        n_hot=nh,
        hot_format=hfmt,
        L=depth,
        w_hot=dn_wh,
        s_hot=dn_sh,
        b_hot=dn_bh,
        xort_packed=dn_xp,
        xort_meta=dn_xm,
        bias=dn_inline_bias,
        lhs_indices=lhs_dn_s,
        sorted_indices=True,
        prefill_dequant_min_m=child_min_m,
        prefill_min_toks_per_expert=eff_min_toks,
        prefill_dequant_max_bytes=max_dq_bytes,
        dequant_dtype=dequant_dtype,
        split=shared_split,
        _dense_cold_tasks=dense_cold_tasks,
        _dense_hot_tasks=dense_hot_tasks,
        _cold_rhs_np=cold_rhs_np,
        _hot_rhs_np=hot_rhs_np,
        _is_windowed=is_windowed,
        _scratch_budget=shared_budget,
    )
    if shared_budget is not None:
        shared_budget.flush_trailing(mx)
    dn_per_exp = dn_s[inv_order].reshape(*exp_mx.shape, k_i)
    if scores_mx is None:
        return dn_per_exp
    return _combine_expert_outputs_f32_to_bf16(
        mx,
        dn_per_exp,
        scores_mx,
        dn_bias=dn_b_mx,
        experts=exp_mx,
        residual=resid_mx,
    )


@dataclass
class OmxXortMoEWeights:
    """Container bundling offline-permuted `oMX-XORT` layer tensors for clean engine integration."""

    k_dim: int
    interm_dim: int
    num_experts: int
    n_hot: int = 0
    hot_format: str = "none"
    L: int = DEFAULT_XORT_L
    act: str = "clamped_swiglu"
    gu_layout: str = "split"
    swiglu_limit: float = DEFAULT_SWIGLU_LIMIT
    swiglu_alpha: float = DEFAULT_SWIGLU_ALPHA
    gu_w_hot: Any | None = None
    gu_s_hot: Any | None = None
    gu_b_hot: Any | None = None
    gu_xort_packed: Any | None = None
    gu_xort_meta: Any | None = None
    dn_w_hot: Any | None = None
    dn_s_hot: Any | None = None
    dn_b_hot: Any | None = None
    dn_xort_packed: Any | None = None
    dn_xort_meta: Any | None = None
    gu_bias: Any | None = None
    dn_bias: Any | None = None

    def __call__(
        self,
        x: Any,
        experts: Any,
        scores: Any | None = None,
        *,
        residual: Any | None = None,
        fused_gu_max_m: int = DEFAULT_FUSED_GU_MAX_M,
        group_decode_tasks: bool = False,
        prefill_routing_window: int | None = None,
        prefill_dequant_min_m: int | None = None,
        prefill_min_toks_per_expert: int | None = None,
        prefill_dequant_max_bytes: int | None = None,
    ) -> Any:
        return moe_xort_mixed_switch_glu(
            x,
            experts,
            k_dim=self.k_dim,
            interm_dim=self.interm_dim,
            n_hot=self.n_hot,
            hot_format=self.hot_format,
            L=self.L,
            act=self.act,
            gu_layout=self.gu_layout,
            swiglu_limit=self.swiglu_limit,
            swiglu_alpha=self.swiglu_alpha,
            gu_w_hot=self.gu_w_hot,
            gu_s_hot=self.gu_s_hot,
            gu_b_hot=self.gu_b_hot,
            gu_xort_packed=self.gu_xort_packed,
            gu_xort_meta=self.gu_xort_meta,
            dn_w_hot=self.dn_w_hot,
            dn_s_hot=self.dn_s_hot,
            dn_b_hot=self.dn_b_hot,
            dn_xort_packed=self.dn_xort_packed,
            dn_xort_meta=self.dn_xort_meta,
            gu_bias=self.gu_bias,
            dn_bias=self.dn_bias,
            scores=scores,
            residual=residual,
            fused_gu_max_m=fused_gu_max_m,
            group_decode_tasks=group_decode_tasks,
            prefill_routing_window=prefill_routing_window,
            prefill_dequant_min_m=prefill_dequant_min_m,
            prefill_min_toks_per_expert=prefill_min_toks_per_expert,
            prefill_dequant_max_bytes=prefill_dequant_max_bytes,
        )


__all__ = [
    "DEFAULT_FUSED_GU_MAX_M",
    "DEFAULT_MIXED_PREFILL_DEQUANT_MAX_BYTES",
    "DEFAULT_MIXED_PREFILL_MIN_TOKS_PER_EXPERT",
    "DEFAULT_PREFILL_DEQUANT_MAX_BYTES",
    "DEFAULT_PREFILL_DEQUANT_MIN_M",
    "DEFAULT_PREFILL_MIN_TOKS_PER_EXPERT",
    "DEFAULT_SWIGLU_ALPHA",
    "DEFAULT_SWIGLU_LIMIT",
    "DEFAULT_XORT3_PREFILL_DEQUANT_MAX_BYTES",
    "E2M1_LUT_NP",
    "HARD_MAX_PREFILL_DEQUANT_BYTES",
    "OmxXortMoEWeights",
    "VALID_GU_LAYOUTS",
    "VALID_HOT_FORMATS",
    "VALID_MOE_ACTS",
    "apply_moe_act_np",
    "can_single_launch_exact_omx",
    "dequantize_affine_q4_g64_np",
    "dequantize_mxfp4_np",
    "moe_xort_mixed_qmv",
    "moe_xort_mixed_switch_glu",
    "normalize_gu_layout",
    "normalize_hot_format",
    "normalize_moe_act",
    "reference_omx_xort_moe_np",
    "resolve_prefill_dequant_max_bytes",
    "resolve_prefill_dequant_min_m",
    "resolve_prefill_min_toks_per_expert",
    "supports_windowed_xort_prefill",
    "validate_omx_xort_metadata",
    "validate_prefill_min_toks_per_expert",
]
