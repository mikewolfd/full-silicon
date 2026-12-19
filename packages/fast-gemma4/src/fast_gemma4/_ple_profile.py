"""Runtime Gemma-4 PLE tier profiles, multimodal key prefixes, and q4_0 loader helper.

Kept separate from `packager.py` so inference runtime modules (`model.py`) never require
offline packaging or calibration code at import time.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from fast_shared._tensor_utils import to_numpy_bf16_safe
from fast_shared.safetensors_stream import RawTensor, bf16_u16_to_f32, f32_to_bf16_u16

_BF16_ONE_U16 = np.uint16(0x3F80)
_BF16_MIN_POS_NORMAL_U16 = np.uint16(0x0080)

MULTIMODAL_PREFIXES: tuple[str, ...] = (
    "vision_tower",
    "audio_tower",
    "embed_vision",
    "embed_audio",
    "multi_modal_projector",
    "mm_projector",
    "vision_model",
    "audio_model",
    "vision_proj",
    "audio_proj",
)


def is_ple_gate_or_proj_key(key: str) -> bool:
    return key.endswith(
        (
            ".per_layer_input_gate.weight",
            ".per_layer_projection.weight",
            "per_layer_input_gate.weight",
            "per_layer_projection.weight",
        )
    )


def quantize_q4_0_sym_u32(
    weight_f32: np.ndarray,
    *,
    group_size: int = 32,
) -> tuple[RawTensor, RawTensor, RawTensor]:
    """Quantize 2D `(out_f, in_f)` weights onto `ggml q4_0` symmetric signed INT4 (`[-8, 7]`, `group_size=32`).

    Encoded identically into MLX `mode='affine'`, `bits=4`, `group_size=32` via unsigned nibbles
    `u = q_s + 8 in [0..15]`, `scales = d` (`BF16`), and `biases = -8 * d` (`BF16`, exact exponent shift).
    """
    if weight_f32.ndim != 2:
        raise ValueError(f"Expected 2D matrix for q4_0 quantization, got shape {weight_f32.shape}")
    out_f, in_f = int(weight_f32.shape[0]), int(weight_f32.shape[1])
    if in_f % group_size != 0 or in_f % 8 != 0:
        raise ValueError(f"Input dim {in_f} must be divisible by group_size={group_size} and 8")

    w = np.ascontiguousarray(to_numpy_bf16_safe(weight_f32, dtype=np.float32), dtype=np.float32)
    n_groups = in_f // group_size
    wg = w.reshape(out_f, n_groups, group_size)

    neg_part = np.maximum(0.0, -wg.min(axis=-1)) / 8.0
    pos_part = np.maximum(0.0, wg.max(axis=-1)) / 7.0
    d_raw = np.maximum(neg_part, pos_part).astype(np.float32)
    nonzero_span = d_raw > 0.0
    raw_scale = np.where(nonzero_span, d_raw, 1.0).astype(np.float32)
    scales_u16 = f32_to_bf16_u16(raw_scale)
    scales_f32 = bf16_u16_to_f32(scales_u16)
    zero_mask = scales_f32 == 0.0
    if np.any(zero_mask):
        fallback_u16 = np.where(~nonzero_span, _BF16_ONE_U16, _BF16_MIN_POS_NORMAL_U16)
        scales_u16 = np.where(zero_mask, fallback_u16, scales_u16).astype(np.uint16)
        scales_f32 = bf16_u16_to_f32(scales_u16)

    biases_u16 = f32_to_bf16_u16((-8.0 * scales_f32).astype(np.float32))
    q_s = np.clip(np.rint(wg / scales_f32[:, :, None]), -8.0, 7.0).astype(np.int32)
    u = (q_s + 8).astype(np.uint32)

    u8 = u.reshape(out_f, in_f // 8, 8)
    packed_u32 = np.zeros((out_f, in_f // 8), dtype=np.uint32)
    for idx_n in range(8):
        packed_u32 |= u8[..., idx_n] << np.uint32(4 * idx_n)

    return (
        RawTensor(dtype="U32", shape=(out_f, in_f // 8), array=np.ascontiguousarray(packed_u32, dtype=np.dtype("<u4"))),
        RawTensor(dtype="BF16", shape=(out_f, n_groups), array=np.ascontiguousarray(scales_u16, dtype=np.dtype("<u2"))),
        RawTensor(dtype="BF16", shape=(out_f, n_groups), array=np.ascontiguousarray(biases_u16, dtype=np.dtype("<u2"))),
    )


_E2B_EARLY14: tuple[int, ...] = tuple(range(14))
_E2B_DEAD10: tuple[int, ...] = (14, 15, 16, 17, 18, 19, 26, 27, 30, 31)
_E2B_DEAD14: tuple[int, ...] = (14, 15, 16, 17, 18, 19, 20, 24, 25, 26, 27, 29, 30, 31)
_E2B_WARM5: tuple[int, ...] = (21, 22, 28, 33, 34)
_E2B_WARM7: tuple[int, ...] = (21, 22, 23, 28, 32, 33, 34)
_E2B_WARM11: tuple[int, ...] = (20, 21, 22, 23, 24, 25, 28, 29, 32, 33, 34)
_E2B_HOT_LATE2: tuple[int, ...] = (23, 32)

PLE_TIER_PROFILES: dict[str, dict[str, Any]] = {
    "balanced": {
        "tiers": (
            ("head", (*_E2B_EARLY14, *_E2B_HOT_LATE2), 6),
            ("mid", _E2B_WARM5, 4),
            ("tail", _E2B_DEAD14, 3),
        ),
        "group_size": 64,
        "scale_dtype": "float16",
        "early_exit_layers": 14,
    },
    "compact": {
        "tiers": (
            ("head", _E2B_EARLY14, 6),
            ("mid", _E2B_WARM11, 4),
            ("tail", _E2B_DEAD10, 2),
        ),
        "group_size": 64,
        "scale_dtype": "float16",
        "early_exit_layers": 14,
    },
    "ultra": {
        "tiers": (
            ("head", (*_E2B_EARLY14, *_E2B_HOT_LATE2), 6),
            ("mid", _E2B_WARM5, 4),
            ("tail", _E2B_DEAD14, 2),
        ),
        "group_size": 64,
        "scale_dtype": "float16",
        "early_exit_layers": 14,
    },
    "quality": {
        "tiers": (
            ("head", (*_E2B_EARLY14, 23), 8),
            ("tail", tuple(i for i in range(14, 35) if i != 23), 4),
        ),
        "group_size": 64,
        "scale_dtype": "float16",
        "early_exit_layers": 14,
    },
    "i8_q4_q2": {
        "tiers": (
            ("head", _E2B_EARLY14, 8),
            ("mid", _E2B_WARM7, 4),
            ("tail", _E2B_DEAD14, 2),
        ),
        "group_size": 64,
        "scale_dtype": "float16",
        "early_exit_layers": 14,
    },
}

DEFAULT_PLE_TIER_PROFILE = "balanced"


def resolve_ple_tier_profile(
    profile: str,
    *,
    num_layers: int,
    first_kv_shared: int,
    ple_dim: int,
) -> dict[str, Any] | None:
    """Resolve a canonical 35-layer Gemma-4-E2B tiered PLE profile, returning `None` on non-35L models."""
    norm = str(profile or "").strip().lower()
    if norm == "auto":
        norm = DEFAULT_PLE_TIER_PROFILE
    if norm not in PLE_TIER_PROFILES:
        valid = ", ".join(sorted(("auto", *PLE_TIER_PROFILES.keys())))
        raise ValueError(f"Unsupported ple_tier_profile={profile!r}; expected one of: {valid}")

    spec = PLE_TIER_PROFILES[norm]
    gs = int(spec["group_size"])
    ee_layers = int(spec["early_exit_layers"])
    if int(num_layers) != 35 or int(first_kv_shared) != (ee_layers + 1) or int(ple_dim) <= 0 or int(ple_dim) % gs != 0:
        return None

    tiers_norm: list[dict[str, Any]] = []
    layer_order: list[int] = []
    for t_name, t_layers, t_bits in spec["tiers"]:
        l_tuple = tuple(int(x) for x in t_layers)
        if not l_tuple:
            raise ValueError(f"Empty layer list in PLE tier {t_name!r}")
        if (len(l_tuple) * int(ple_dim) * int(t_bits)) % 32 != 0:
            raise ValueError(f"Tier {t_name!r} column count incompatible with bits={t_bits}")
        tiers_norm.append(
            {
                "name": str(t_name),
                "layers": l_tuple,
                "bits": int(t_bits),
                "cols": len(l_tuple) * int(ple_dim),
            }
        )
        layer_order.extend(l_tuple)

    if len(layer_order) != int(num_layers) or sorted(layer_order) != list(range(int(num_layers))):
        raise ValueError(f"PLE tier profile {norm!r} is not a valid permutation of 0..{num_layers - 1}")
    if tuple(layer_order[:ee_layers]) != tuple(range(ee_layers)):
        raise ValueError(f"PLE tier profile {norm!r} violates EarlyExit{ee_layers} contiguous prefix invariant")

    slot_of = [0] * int(num_layers)
    for slot_i, orig_l in enumerate(layer_order):
        slot_of[orig_l] = slot_i
    return {
        "profile": norm,
        "tiers": tuple(tiers_norm),
        "layer_order": tuple(layer_order),
        "slot_of": tuple(slot_of),
        "group_size": gs,
        "scale_dtype": str(spec["scale_dtype"]),
        "early_exit_layers": ee_layers,
        "ple_dim": int(ple_dim),
    }
