"""Utilities for loading standard Gemma checkpoints and GGML Q4_0 weights."""
import numpy as np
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

    w = np.ascontiguousarray(weight_f32, dtype=np.float32)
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
