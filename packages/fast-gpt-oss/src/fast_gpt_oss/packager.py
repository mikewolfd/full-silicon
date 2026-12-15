"""Streaming Offline `uniform-xort` & `oMX-XORT` Checkpoint Packager for `gpt-oss` (`20B` & `120B`).

Packs local or streamed HuggingFace `gpt-oss` checkpoints (default 120B source:
``mlx-community/gpt-oss-120b-mxfp4-bf16``, 13 shards with pristine BF16 routers) into bounded-RAM,
resumable, unified ``oMX-XORT`` safetensors checkpoints directly consumable by
``fast_shared.moe_xort_mixed_metal``:

  - **``preset="uniform-xort"`` (default 120B ``32.12 GiB`` MVP):**
      * All MoE expert ``gate_up_proj`` (split ``[gate; up]``) & ``down_proj`` weights packed to
        ``xort_g128_v1`` (``L=12``, ``2.3000 bpw`` on ``K=2880->2944``), ``n_hot=0``, ``hot_format="none"``.
      * MoE routers (``mlp.router.weight`` / ``.bias``) preserved verbatim in ``BF16`` (fail-closed
        router precision guard against quantized routers unless ``allow_quantized_router=True``).
      * Attention projections & norms preserved in ``BF16`` (or kept as-is via ``attn_quant="keep"``).
      * ``embed_tokens`` & ``lm_head`` independently selectable between ``bf16``, ``q4`` (MLX affine
        ``g64``), ``q8`` (MLX affine ``g64``), or ``keep``.
  - **``preset="omx-xort"`` (mixed hot + XORT cold, identical ABI):**
      * Offline-permuted ``[0, n_hot[l])`` hot experts (``"mxfp4"`` with zero double-quantization
        when source is MXFP4, or ``"affine_q4_g64"``) + ``[n_hot[l], E)`` ``xort_g128_v1`` cold experts.
      * Router rows & expert biases permuted by the exact same ``perm_new_to_old[l]`` bijection,
        verified bit-exact per layer (``max_abs_diff == 0.0``).
  - **Bounded Disk & RAM (``< 6 GiB`` peak RSS, zero ``$HF_HOME`` blob leaks):**
      * ``--stream-hf-shards`` uses ``DirectHttpShardStreamer`` to download one shard at a time into
        a private ephemeral temp dir and ``os.unlink`` the real file immediately after consuming it.
      * Each layer is encoded in small expert chunks (default 4 experts/chunk), persisted atomically
        as ``model-layer-{l:05d}.safetensors``, and recorded in fail-closed ``pack_manifest.json``
        with byte-size + SHA-256 checksums for deterministic ``--resume``.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
from typing import Any
import urllib.error
import uuid
import warnings

import numpy as np

from fast_shared.moe_xort_mixed_metal import (
    E2M1_LUT_NP,
    dequantize_mxfp4_np,
    normalize_hot_format,
)
from fast_shared.safetensors_stream import (
    PACK_MANIFEST_FILENAME,
    PACK_MANIFEST_SCHEMA_VERSION,
    DirectHttpShardStreamer,
    PackManifest,
    PackShardRecord,
    RawTensor,
    TensorLocation,
    array_to_raw_tensor,
    bf16_u16_to_f32,
    f32_to_bf16_u16,
    load_and_validate_pack_manifest_for_resume,
    np_f32_to_bf16_bytes,
    read_raw_tensor_bytes,
    read_tensor_np,
    save_pack_manifest_atomic,
    scan_checkpoint_tensors,
    scan_safetensors_file,
    write_safetensors_index,
    write_safetensors_raw_atomic,
)
from fast_shared.xor_trellis_metal import (
    DEFAULT_XORT_ALPHA_GRID_1A,
    DEFAULT_XORT_ALPHA_GRID_2A,
    PAL16_FP4_NORM,
    PAL16_FP4_RMS,
    XORT_G128_PACKED_WORDS,
    XORT_GROUP_SIZE,
    XORT_VALID_DEPTHS,
    dequantize_xor_trellis_np,
    pack_xort_g128_np,
    validate_xort_g128_tensors,
    viterbi_encode_xor_trellis_np,
)

DEFAULT_120B_SOURCE_REPO: str = "mlx-community/gpt-oss-120b-mxfp4-bf16"
DEFAULT_20B_SOURCE_REPO: str = "mlx-community/gpt-oss-20b-MXFP4-Q8"
DEFAULT_PRESET: str = "uniform-xort"
VALID_PRESETS: tuple[str, ...] = ("uniform-xort", "omx-xort")
VALID_EMBED_HEAD_QUANTS: tuple[str, ...] = ("bf16", "q4", "q8", "keep")
VALID_ATTN_QUANTS: tuple[str, ...] = ("bf16", "keep")

# Phase 1A locked L=12 (187.64 vs 216.97 mnats at L=14, 3.17x faster pack) + EDEN beta=1.0 (-9.32% KL -> 170.15 mnats).
DEFAULT_XORT_L: int = 12
DEFAULT_EDEN_BETA: float = 1.0
DEFAULT_EDEN_MIN_COS: float = 0.5
DEFAULT_XORT_N_ALPHA: int = 2
DEFAULT_AFFINE_GROUP_SIZE: int = 64
DEFAULT_AFFINE_ROW_CHUNK: int = 4096
DEFAULT_EDEN_ROW_CHUNK: int = 1024
DEFAULT_EXPERT_ENCODE_CHUNK: int = 4

_BF16_ONE_U16 = np.uint16(0x3F80)
_BF16_MIN_POS_NORMAL_U16 = np.uint16(0x0080)
_LAYER_KEY_RE = re.compile(r"^(?P<prefix>(?:model\.)?)layers\.(?P<layer>\d+)\.(?P<field>.+)$")

_OPTIONAL_AUX_FILES: tuple[str, ...] = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "generation_config.json",
    "merges.txt",
    "vocab.json",
)


# ---------------------------------------------------------------------------
# 1. Pure-NumPy Affine & MXFP4 Quantization / Dequantization Helpers
# ---------------------------------------------------------------------------


def _pack_q_int_u32_np(q_int: np.ndarray, *, bits: int) -> np.ndarray:
    """Pack unsigned integer codes `q_int` (`[..., in_d]`) into MLX affine `uint32` words."""
    q_u32 = np.ascontiguousarray(q_int, dtype=np.uint32)
    prefix = q_u32.shape[:-1]
    in_d = int(q_u32.shape[-1])
    mask = np.uint32((1 << bits) - 1)
    if bits in (2, 4, 8):
        pf = 32 // bits
        if in_d % pf != 0:
            raise ValueError(f"in_d={in_d} must be divisible by {pf} for {bits}-bit affine packing")
        q = q_u32.reshape(*prefix, in_d // pf, pf) & mask
        w = np.zeros((*prefix, in_d // pf), dtype=np.uint32)
        for k in range(pf):
            w |= q[..., k] << np.uint32(bits * k)
        return np.ascontiguousarray(w, dtype=np.dtype("<u4"))
    raise ValueError(f"Unsupported affine pack bits={bits}; expected 2, 4, or 8")


def _unpack_q_int_u32_np(packed_u32: np.ndarray, *, bits: int) -> np.ndarray:
    """Unpack MLX affine `uint32` words (`[..., cols]`) -> unsigned integer codes (`[..., in_d]`)."""
    w = np.ascontiguousarray(packed_u32, dtype=np.uint32)
    prefix = w.shape[:-1]
    cols = int(w.shape[-1])
    mask = np.uint32((1 << bits) - 1)
    if bits in (2, 4, 8):
        pf = 32 // bits
        parts = [(w >> np.uint32(bits * k)) & mask for k in range(pf)]
        return np.stack(parts, axis=-1).reshape(*prefix, cols * pf)
    if bits == 3:
        if cols % 3 != 0:
            raise ValueError(f"3-bit packed cols={cols} must be divisible by 3")
        tri = w.reshape(*prefix, cols // 3, 3)
        out = np.zeros((*prefix, cols // 3, 32), dtype=np.uint32)
        for k in range(32):
            bp = 3 * k
            wd = bp // 32
            sh = bp % 32
            v = (tri[..., wd] >> np.uint32(sh)) & mask
            if sh > 29:
                v |= (tri[..., wd + 1] << np.uint32(32 - sh)) & mask
            out[..., k] = v
        return out.reshape(*prefix, (cols // 3) * 32)
    if bits == 6:
        if cols % 3 != 0:
            raise ValueError(f"6-bit packed cols={cols} must be divisible by 3")
        tri = w.reshape(*prefix, cols // 3, 3)
        out = np.zeros((*prefix, cols // 3, 16), dtype=np.uint32)
        for k in range(16):
            bp = 6 * k
            wd = bp // 32
            sh = bp % 32
            v = (tri[..., wd] >> np.uint32(sh)) & mask
            if sh > 26:
                v |= (tri[..., wd + 1] << np.uint32(32 - sh)) & mask
            out[..., k] = v
        return out.reshape(*prefix, (cols // 3) * 16)
    raise ValueError(f"Unsupported affine unpack bits={bits}; expected 2, 3, 4, 6, or 8")


def _infer_affine_bits_group_size(
    w_shape: tuple[int, ...],
    s_shape: tuple[int, ...],
) -> tuple[int, int]:
    """Infer MLX affine `(bits, group_size)` directly from packed weight & scale shapes."""
    w_cols = int(w_shape[-1])
    s_cols = int(s_shape[-1])
    for gs in (64, 32, 128):
        in_f = s_cols * gs
        for bits in (4, 8, 3, 2, 6):
            if (in_f * bits) == (w_cols * 32):
                return bits, gs
    raise ValueError(
        f"Cannot infer affine (bits, group_size) from weight={w_shape}, scales={s_shape}"
    )


def _raw_float_array_2d(rt: RawTensor, n_rows: int, cols: int) -> np.ndarray:
    """Validate a float `RawTensor` and return a contiguous 2D view without upcasting the full tensor."""
    if rt.dtype not in ("BF16", "F16", "F32", "F64"):
        rt.to_float32()  # raises canonical TypeError
    return np.ascontiguousarray(rt.array).reshape(n_rows, cols)


def _raw_slice_to_f32(sl: np.ndarray, *, dtype: str) -> np.ndarray:
    """Convert a single row-chunk slice of a float `RawTensor` to `float32`."""
    if dtype == "BF16":
        return bf16_u16_to_f32(sl)
    return np.asarray(sl, dtype=np.float32)


def _quantize_affine_chunk_into(
    w_chunk_f32: np.ndarray,
    packed_chunk_out: np.ndarray,
    scales_chunk_out: np.ndarray,
    biases_chunk_out: np.ndarray,
    *,
    bits: int,
    group_size: int,
) -> None:
    """Quantize a contiguous `(m, in_f)` float32 chunk bit-exact into pre-allocated affine outputs."""
    m, in_f = int(w_chunk_f32.shape[0]), int(w_chunk_f32.shape[1])
    n_groups = in_f // group_size
    maxq = float((1 << bits) - 1)
    wg = w_chunk_f32.reshape(m, n_groups, group_size)

    biases_u16 = f32_to_bf16_u16(wg.min(axis=-1))
    biases_f32 = bf16_u16_to_f32(biases_u16)

    span = np.maximum(wg.max(axis=-1) - biases_f32, 0.0)
    raw_scale = np.where(span > 0.0, span / maxq, 1.0).astype(np.float32)
    scales_u16 = f32_to_bf16_u16(raw_scale)
    scales_f32 = bf16_u16_to_f32(scales_u16)
    zero_mask = scales_f32 == 0.0
    if np.any(zero_mask):
        fallback_u16 = np.where(span <= 0.0, _BF16_ONE_U16, _BF16_MIN_POS_NORMAL_U16)
        scales_u16 = np.where(zero_mask, fallback_u16, scales_u16).astype(np.uint16)
        scales_f32 = bf16_u16_to_f32(scales_u16)

    q_int = np.clip(
        np.rint((wg - biases_f32[..., None]) / scales_f32[..., None]),
        0.0,
        maxq,
    ).astype(np.uint32).reshape(m, in_f)
    packed_chunk_out[:] = _pack_q_int_u32_np(q_int, bits=bits)
    scales_chunk_out[:] = scales_u16.astype(np.dtype("<u2"), copy=False)
    biases_chunk_out[:] = biases_u16.astype(np.dtype("<u2"), copy=False)


def _dequantize_affine_chunk_into(
    w_chunk: np.ndarray,
    s_chunk_f32: np.ndarray,
    b_chunk_f32: np.ndarray,
    out_chunk: np.ndarray,
    *,
    bits: int,
    group_size: int,
    tmp_u32: np.ndarray | None = None,
) -> None:
    """Decode a contiguous `(m, w_cols)` affine chunk bit-exact into `(m, in_f)` float32 `out_chunk`."""
    m, w_cols = int(w_chunk.shape[0]), int(w_chunk.shape[1])
    s_cols = int(s_chunk_f32.shape[1])
    if bits in (2, 4, 8):
        pf = 32 // bits
        mask = np.uint32((1 << bits) - 1)
        tmp = (
            tmp_u32[:m]
            if (tmp_u32 is not None and tmp_u32.shape[0] >= m and tmp_u32.shape[1] == w_cols)
            else np.empty((m, w_cols), dtype=np.uint32)
        )
        out_packed = out_chunk.reshape(m, w_cols, pf)
        for k in range(pf):
            np.right_shift(w_chunk, np.uint32(bits * k), out=tmp)
            np.bitwise_and(tmp, mask, out=tmp)
            out_packed[:, :, k] = tmp
    else:
        out_chunk[:] = _unpack_q_int_u32_np(w_chunk, bits=bits)
    out_g = out_chunk.reshape(m, s_cols, group_size)
    np.multiply(out_g, s_chunk_f32[:, :, None], out=out_g)
    np.add(out_g, b_chunk_f32[:, :, None], out=out_g)


def quantize_affine_u32_np(
    weight_f32: np.ndarray,
    *,
    bits: int = 4,
    group_size: int = DEFAULT_AFFINE_GROUP_SIZE,
    row_chunk: int = DEFAULT_AFFINE_ROW_CHUNK,
) -> tuple[RawTensor, RawTensor, RawTensor]:
    """Pure-NumPy MLX-compatible bounded-RAM affine quantizer (`bits in {4, 8}`, `group_size=64`, `BF16` scales/biases).

    Processes leading rows in bounded `row_chunk` slices (default `4096` rows -> ~45 MiB scratch
    instead of ~8.6 GiB on 120B `(201088, 2880)` embeddings/LM head).
    """
    if bits not in (4, 8):
        raise ValueError(f"Unsupported affine bits={bits}; expected 4 or 8")
    if int(row_chunk) <= 0:
        raise ValueError(f"row_chunk must be positive, got {row_chunk}")
    w = np.ascontiguousarray(weight_f32, dtype=np.float32)
    if w.ndim < 2:
        raise ValueError(f"Expected >=2D matrix for affine quantization, got shape {w.shape}")
    prefix = tuple(int(d) for d in w.shape[:-1])
    in_f = int(w.shape[-1])
    if in_f % group_size != 0 or (in_f * bits) % 32 != 0:
        raise ValueError(f"in_f={in_f} incompatible with bits={bits}, group_size={group_size}")

    n_rows = int(math.prod(prefix))
    n_groups = in_f // group_size
    packed_cols = (in_f * bits) // 32

    w_2d = w.reshape(n_rows, in_f)
    packed_out = np.empty((n_rows, packed_cols), dtype=np.dtype("<u4"))
    scales_out = np.empty((n_rows, n_groups), dtype=np.dtype("<u2"))
    biases_out = np.empty((n_rows, n_groups), dtype=np.dtype("<u2"))

    step = int(row_chunk)
    for r0 in range(0, n_rows, step):
        r1 = min(n_rows, r0 + step)
        _quantize_affine_chunk_into(
            w_2d[r0:r1],
            packed_out[r0:r1],
            scales_out[r0:r1],
            biases_out[r0:r1],
            bits=bits,
            group_size=group_size,
        )

    return (
        RawTensor(dtype="U32", shape=(*prefix, packed_cols), array=packed_out.reshape(*prefix, packed_cols)),
        RawTensor(dtype="BF16", shape=(*prefix, n_groups), array=scales_out.reshape(*prefix, n_groups)),
        RawTensor(dtype="BF16", shape=(*prefix, n_groups), array=biases_out.reshape(*prefix, n_groups)),
    )


def dequantize_affine_u32_np(
    w_rt: RawTensor,
    s_rt: RawTensor,
    b_rt: RawTensor,
    *,
    row_chunk: int = DEFAULT_AFFINE_ROW_CHUNK,
) -> np.ndarray:
    """Pure-NumPy MLX bounded-RAM affine dequantizer inferring `(bits, group_size)` directly from shapes.

    Processes leading rows in bounded `row_chunk` slices (default `4096` rows -> ~14 MiB scratch
    instead of ~9+ GiB on 20B/120B `(201088, 2880)` embeddings/LM head).
    """
    if int(row_chunk) <= 0:
        raise ValueError(f"row_chunk must be positive, got {row_chunk}")
    w = np.ascontiguousarray(w_rt.array, dtype=np.uint32)
    prefix = tuple(int(d) for d in w.shape[:-1])
    w_cols = int(w.shape[-1])
    s_shape = tuple(int(d) for d in s_rt.shape)
    b_shape = tuple(int(d) for d in b_rt.shape)
    if s_shape[:-1] != prefix or b_shape != s_shape:
        raise ValueError(
            f"Incompatible affine shapes: weight={w.shape}, scales={s_shape}, biases={b_shape}"
        )
    s_cols = int(s_shape[-1])
    bits, gs = _infer_affine_bits_group_size(w.shape, s_shape)
    in_f = s_cols * gs
    n_rows = int(math.prod(prefix))
    s_2d = _raw_float_array_2d(s_rt, n_rows, s_cols)
    b_2d = _raw_float_array_2d(b_rt, n_rows, s_cols)
    if n_rows == 0:
        return np.empty((*prefix, in_f), dtype=np.float32)

    w_2d = w.reshape(n_rows, w_cols)
    out = np.empty((n_rows, in_f), dtype=np.float32)
    step = int(row_chunk)
    tmp_u32 = np.empty((min(step, n_rows), w_cols), dtype=np.uint32) if bits in (2, 4, 8) else None
    for r0 in range(0, n_rows, step):
        r1 = min(n_rows, r0 + step)
        s_c = _raw_slice_to_f32(s_2d[r0:r1], dtype=s_rt.dtype)
        b_c = _raw_slice_to_f32(b_2d[r0:r1], dtype=b_rt.dtype)
        _dequantize_affine_chunk_into(
            w_2d[r0:r1],
            s_c,
            b_c,
            out[r0:r1],
            bits=bits,
            group_size=gs,
            tmp_u32=tmp_u32,
        )
    return out.reshape(*prefix, in_f)


def quantize_mxfp4_np(weight_f32: np.ndarray) -> tuple[RawTensor, RawTensor]:
    """Pure-NumPy OCP MXFP4 (`E2M1` + `E8M0`, `group_size=32`) quantizer for dense sources."""
    w = np.ascontiguousarray(weight_f32, dtype=np.float32)
    if w.ndim < 2 or int(w.shape[-1]) % 32 != 0:
        raise ValueError(f"MXFP4 requires >=2D weight with K % 32 == 0, got shape {w.shape}")
    prefix = w.shape[:-1]
    k_dim = int(w.shape[-1])
    n_g32 = k_dim // 32
    wg = w.reshape(*prefix, n_g32, 32)

    # OCP MXFP4 E8M0 shared exponent: scale = 2^(floor(log2(max_abs)) - 2), clamped to uint8 [0..254]
    max_abs = np.max(np.abs(wg), axis=-1)
    safe_max = np.where(max_abs > 0.0, max_abs, 1.0)
    exp_unbiased = np.floor(np.log2(safe_max)).astype(np.int32) - 2
    e8m0_i32 = np.where(max_abs > 0.0, np.clip(exp_unbiased + 127, 0, 254), 0)
    scales_u8 = e8m0_i32.astype(np.uint8)
    e8m0_u32 = np.where(
        scales_u8 == np.uint8(0),
        np.uint32(0x00400000),
        scales_u8.astype(np.uint32) << np.uint32(23),
    )
    scales_f32 = e8m0_u32.view(np.float32)

    scaled = wg / scales_f32[..., None]
    # Nearest E2M1 code (index 0..15)
    pos_lut = E2M1_LUT_NP[:8]  # [0, 0.5, 1, 1.5, 2, 3, 4, 6]
    abs_s = np.abs(scaled)
    dist = np.abs(abs_s[..., None] - pos_lut)
    mag_idx = np.argmin(dist, axis=-1).astype(np.uint8)
    sign_bit = np.where(scaled < 0.0, np.uint8(8), np.uint8(0))
    nib = (sign_bit | mag_idx).reshape(*prefix, k_dim // 8, 8).astype(np.uint32)
    packed_u32 = np.zeros((*prefix, k_dim // 8), dtype=np.uint32)
    for i in range(8):
        packed_u32 |= nib[..., i] << np.uint32(4 * i)

    return (
        RawTensor(
            dtype="U32",
            shape=(*prefix, k_dim // 8),
            array=np.ascontiguousarray(packed_u32, dtype=np.dtype("<u4")),
        ),
        RawTensor(
            dtype="U8",
            shape=(*prefix, n_g32),
            array=np.ascontiguousarray(scales_u8, dtype=np.dtype("<u1")),
        ),
    )


# ---------------------------------------------------------------------------
# 2. Pure-NumPy / GPU-Accelerated Bounded-RAM XORT Chunk Encoder
# ---------------------------------------------------------------------------


def _prepare_xort_om_blocks_np(
    h_diag: np.ndarray | None,
    *,
    orig_prefix: tuple[int, ...],
    k_dim: int,
    n_g128: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build `(om_vit, om_prob)` `(n_blocks, 128)` with exact tail-pad zero masking."""
    n_rows = int(math.prod(orig_prefix))
    k_pad = n_g128 * XORT_GROUP_SIZE
    n_blocks = n_rows * n_g128

    valid_row = np.ones((n_rows, k_pad), dtype=np.float64)
    if k_pad > k_dim:
        valid_row[:, k_dim:] = 0.0

    om_row = valid_row.copy()
    if h_diag is not None:
        hd = np.asarray(h_diag, dtype=np.float64)
        hd = np.maximum(np.nan_to_num(hd, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
        if hd.ndim == 1 and hd.shape[0] == k_dim:
            om_row[:, :k_dim] = hd[None, :]
        elif hd.shape == (*orig_prefix, k_dim):
            om_row[:, :k_dim] = hd.reshape(n_rows, k_dim)
        elif hd.ndim == 2 and len(orig_prefix) == 2 and hd.shape == (orig_prefix[0], k_dim):
            om_row[:, :k_dim] = np.repeat(hd, orig_prefix[1], axis=0)
        else:
            raise ValueError(f"Incompatible h_diag shape {hd.shape} for weights {(*orig_prefix, k_dim)}")
        if k_pad > k_dim:
            om_row[:, k_dim:] = 0.0

    valid_blk = valid_row.reshape(n_blocks, XORT_GROUP_SIZE)
    valid_cnt = np.maximum(np.sum(valid_blk, axis=-1, keepdims=True), 1.0)
    om_blk = om_row.reshape(n_blocks, XORT_GROUP_SIZE) * valid_blk

    blk_sum = np.sum(om_blk, axis=-1, keepdims=True)
    om_prob = np.where(
        blk_sum > 1e-24,
        om_blk / np.maximum(blk_sum, 1e-24),
        valid_blk / valid_cnt,
    )
    blk_mean = np.sum(om_blk, axis=-1, keepdims=True) / valid_cnt
    om_vit = np.where(
        blk_mean > 1e-24,
        om_blk / np.maximum(blk_mean, 1e-24),
        valid_blk,
    )
    return om_vit, om_prob


def _build_xort_valid_row_np(k_dim: int, n_g128: int) -> tuple[np.ndarray, np.ndarray]:
    """Return `(valid_1row, valid_cnt)` of shapes `(1, n_g128, 128)` and `(1, n_g128, 1)`."""
    k_pad = n_g128 * XORT_GROUP_SIZE
    valid = np.ones((1, k_pad), dtype=np.float64)
    if k_pad > k_dim:
        valid[:, k_dim:] = 0.0
    valid_blk = valid.reshape(1, n_g128, XORT_GROUP_SIZE)
    valid_cnt = np.maximum(np.sum(valid_blk, axis=-1, keepdims=True), 1.0)
    return valid_blk, valid_cnt


def _om_prob_from_h_rows_np(
    h_rows: np.ndarray | None,
    *,
    k_dim: int,
    n_g128: int,
    valid_1row: np.ndarray,
    valid_cnt: np.ndarray,
) -> np.ndarray:
    """Compute exact per-`g128` normalized `om_prob` `(m, n_g128, 128)` (or `(1, n_g128, 128)` when `h_rows is None`)."""
    if h_rows is None:
        blk_sum = np.sum(valid_1row, axis=-1, keepdims=True)
        return np.where(
            blk_sum > 1e-24,
            valid_1row / np.maximum(blk_sum, 1e-24),
            valid_1row / valid_cnt,
        )
    m = int(h_rows.shape[0])
    k_pad = n_g128 * XORT_GROUP_SIZE
    om_row = np.zeros((m, k_pad), dtype=np.float64)
    hd = np.asarray(h_rows, dtype=np.float64)
    om_row[:, :k_dim] = np.maximum(np.nan_to_num(hd, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    om_blk = om_row.reshape(m, n_g128, XORT_GROUP_SIZE) * valid_1row
    blk_sum = np.sum(om_blk, axis=-1, keepdims=True)
    return np.where(
        blk_sum > 1e-24,
        om_blk / np.maximum(blk_sum, 1e-24),
        valid_1row / valid_cnt,
    )


def apply_eden_scale_recalibration_np(
    w_f32: np.ndarray,
    packed_u32: np.ndarray,
    meta_u32: np.ndarray,
    *,
    h_diag: np.ndarray | None = None,
    L: int = DEFAULT_XORT_L,
    eden_beta: float = DEFAULT_EDEN_BETA,
    min_cos_h: float = DEFAULT_EDEN_MIN_COS,
    row_chunk: int = DEFAULT_EDEN_ROW_CHUNK,
) -> np.ndarray:
    """Apply Phase-1A Capped-SwiGLU EDEN per-`g128` scale recalibration `s_new = s / (cos_H ** beta)`.

    Preserves low 16 boundary bits in `meta_u32` bit-exact and rescales only the upper-16-bit FP16
    scale in place (returning a new `uint32` array). Iterates per-expert and in bounded `row_chunk`
    slices (default `1024` rows) so peak transient float64 scratch stays `< 0.15 GiB` instead of
    `3.80 GiB` on `(4, 5760, 2880)` chunks, while preserving 0 ULP bit-exact output parity.
    """
    beta = float(eden_beta)
    if not math.isfinite(beta) or beta < 0.0:
        raise ValueError(f"eden_beta must be finite and >= 0.0, got {eden_beta}")
    if int(row_chunk) <= 0:
        raise ValueError(f"row_chunk must be positive, got {row_chunk}")
    if beta == 0.0 or w_f32.size == 0:
        return np.ascontiguousarray(meta_u32, dtype=np.dtype("<u4"))

    w_arr = np.asarray(w_f32)
    p_arr = np.asarray(packed_u32)
    m_arr = np.asarray(meta_u32)
    orig_prefix = tuple(int(d) for d in w_arr.shape[:-1])
    k_dim = int(w_arr.shape[-1])
    e_dim, n_dim, n_g128, is_2d = validate_xort_g128_tensors(p_arr, m_arr, K=k_dim, L=L)
    exp_prefix = (n_dim,) if is_2d else (e_dim, n_dim)
    if orig_prefix != exp_prefix:
        raise ValueError(
            f"w_f32 leading dims {orig_prefix} != packed/meta leading dims {exp_prefix}"
        )
    k_pad = n_g128 * XORT_GROUP_SIZE

    hd_mode = "none"
    hd_arr: np.ndarray | None = None
    if h_diag is not None:
        hd_arr = np.asarray(h_diag)
        if hd_arr.ndim == 1 and hd_arr.shape[0] == k_dim:
            hd_mode = "shared_1d"
        elif hd_arr.shape == (*orig_prefix, k_dim):
            hd_mode = "per_row"
        elif hd_arr.ndim == 2 and len(orig_prefix) == 2 and hd_arr.shape == (orig_prefix[0], k_dim):
            hd_mode = "per_expert"
        else:
            raise ValueError(
                f"Incompatible h_diag shape {hd_arr.shape} for weights {(*orig_prefix, k_dim)}"
            )

    valid_1row, valid_cnt = _build_xort_valid_row_np(k_dim, n_g128)
    om_prob_shared: np.ndarray | None = None
    if hd_mode == "none":
        om_prob_shared = _om_prob_from_h_rows_np(
            None, k_dim=k_dim, n_g128=n_g128, valid_1row=valid_1row, valid_cnt=valid_cnt
        )
    elif hd_mode == "shared_1d":
        assert hd_arr is not None
        om_prob_shared = _om_prob_from_h_rows_np(
            hd_arr[None, :], k_dim=k_dim, n_g128=n_g128, valid_1row=valid_1row, valid_cnt=valid_cnt
        )

    w_3d = w_arr[None, ...] if is_2d else w_arr
    p_3d = p_arr[None, ...] if is_2d else p_arr
    m_3d = m_arr[None, ...] if is_2d else m_arr
    hd_3d = (hd_arr[None, ...] if is_2d else hd_arr) if (hd_mode == "per_row" and hd_arr is not None) else None

    meta_out = np.empty((e_dim, n_dim, n_g128), dtype=np.dtype("<u4"))
    step = min(int(row_chunk), n_dim)
    wg_buf = np.zeros((step, k_pad), dtype=np.float64)
    whg_buf = np.zeros((step, k_pad), dtype=np.float64)
    prod_buf = np.empty((step, n_g128, XORT_GROUP_SIZE), dtype=np.float64)
    min_cos = float(min_cos_h)

    for e in range(e_dim):
        if hd_mode == "per_expert":
            assert hd_arr is not None
            om_prob_e: np.ndarray | None = _om_prob_from_h_rows_np(
                hd_arr[e : e + 1], k_dim=k_dim, n_g128=n_g128, valid_1row=valid_1row, valid_cnt=valid_cnt
            )
        else:
            om_prob_e = om_prob_shared

        for n0 in range(0, n_dim, step):
            n1 = min(n_dim, n0 + step)
            m = n1 - n0
            w_slice = w_3d[e, n0:n1]
            wg_buf[:m, :k_dim] = (
                w_slice if w_slice.dtype == np.float32 else np.asarray(w_slice, dtype=np.float32)
            )
            wh_c = dequantize_xor_trellis_np(p_3d[e, n0:n1], m_3d[e, n0:n1], K=k_dim, L=L)
            whg_buf[:m, :k_dim] = wh_c
            del wh_c

            if hd_mode == "per_row":
                assert hd_3d is not None
                om_c = _om_prob_from_h_rows_np(
                    hd_3d[e, n0:n1], k_dim=k_dim, n_g128=n_g128, valid_1row=valid_1row, valid_cnt=valid_cnt
                )
            else:
                assert om_prob_e is not None
                om_c = om_prob_e

            wg_v = wg_buf[:m].reshape(m, n_g128, XORT_GROUP_SIZE)
            whg_v = whg_buf[:m].reshape(m, n_g128, XORT_GROUP_SIZE)
            prod_v = prod_buf[:m]

            np.multiply(wg_v, whg_v, out=prod_v)
            np.multiply(prod_v, om_c, out=prod_v)
            num = np.sum(prod_v, axis=-1)

            np.multiply(wg_v, wg_v, out=prod_v)
            np.multiply(prod_v, om_c, out=prod_v)
            w_n2 = np.sum(prod_v, axis=-1)

            np.multiply(whg_v, whg_v, out=prod_v)
            np.multiply(prod_v, om_c, out=prod_v)
            wh_n2 = np.sum(prod_v, axis=-1)

            denom = np.sqrt(np.maximum(w_n2 * wh_n2, 0.0))
            valid_cos = (w_n2 > 1e-24) & (wh_n2 > 1e-24) & (denom > 1e-24) & (num > 0.0)
            raw_cos = np.where(valid_cos, num / np.maximum(denom, 1e-24), 1.0)
            cos_safe = np.clip(np.where(np.isfinite(raw_cos), raw_cos, 1.0), min_cos, 1.0)
            mult = np.power(cos_safe, -beta).astype(np.float32)

            m_c = np.ascontiguousarray(m_3d[e, n0:n1], dtype=np.uint32)
            bnd = m_c & np.uint32(0xFFFF)
            sc_f32 = (m_c >> np.uint32(16)).astype(np.uint16).view(np.float16).astype(np.float32)
            sc_new = np.clip(sc_f32 * mult, -65504.0, 65504.0).astype(np.float16)
            sc_u32 = sc_new.view(np.uint16).astype(np.uint32)
            meta_out[e, n0:n1] = bnd | (sc_u32 << np.uint32(16))

    return meta_out[0] if is_2d else meta_out


def _quantize_xort3_chunk_np(
    w_f32: np.ndarray,
    *,
    H: np.ndarray | None = None,
    h_diag: np.ndarray | None = None,
    ldlq_direction: str | None = None,
    n_alpha: int = DEFAULT_XORT_N_ALPHA,
    force_cpu: bool = False,
    chunk_blocks: int = 2048,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode `(E_chunk, N, K)` FP32 weights to `(packed_u32, meta_u32)` (`xort3_g128_v1`)."""
    import mlx.core as mx  # noqa: PLC0415
    from fast_shared.xort3_metal import (  # noqa: PLC0415
        DEFAULT_XORT3_LDLQ_DIRECTION,
        _validate_ldlq_direction,
        quantize_xort3_weights,
    )

    eff_ldlq_dir = (
        DEFAULT_XORT3_LDLQ_DIRECTION
        if ldlq_direction is None
        else _validate_ldlq_direction(ldlq_direction)
    )
    cpu_only = bool(force_cpu) or (os.environ.get("FAST_SILICON_CPU_ONLY", "0") == "1")
    prev_dev = mx.default_device()
    if cpu_only:
        mx.set_default_device(mx.cpu)
    try:
        p_mx, m_mx = quantize_xort3_weights(
            w_f32,
            H=H,
            h_diag=h_diag,
            n_alpha=int(n_alpha),
            chunk_blocks=int(chunk_blocks),
            ldlq_direction=eff_ldlq_dir,
        )
        mx.eval(p_mx, m_mx)  # guard: allow-eval
        p_np = np.ascontiguousarray(np.asarray(p_mx), dtype=np.dtype("<u4"))
        m_np = np.ascontiguousarray(np.asarray(m_mx), dtype=np.dtype("<u4"))
        del p_mx, m_mx
        return p_np, m_np
    finally:
        if cpu_only:
            mx.set_default_device(prev_dev)


def _quantize_xort_chunk_np(
    w_f32: np.ndarray,
    *,
    h_diag: np.ndarray | None = None,
    L: int = DEFAULT_XORT_L,
    n_alpha: int = DEFAULT_XORT_N_ALPHA,
    eden_beta: float = DEFAULT_EDEN_BETA,
    force_cpu: bool = False,
    chunk_blocks: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode `(E_chunk, N, K)` FP32 weights to `(packed_u32, meta_u32)` (`xort_g128_v1`).

    Uses the Metal Viterbi encoder via ``quantize_xor_trellis_weights`` when GPU is active and
    ``not force_cpu``, and falls back to the pure-NumPy ``viterbi_encode_xor_trellis_np`` path
    (zero MLX/GPU usage) when ``force_cpu=True`` or ``FAST_SILICON_CPU_ONLY=1``. Applies Phase-1A
    Capped-SwiGLU EDEN scale recalibration uniformly across both paths when ``eden_beta > 0.0``.
    """
    if L not in XORT_VALID_DEPTHS:
        raise ValueError(f"Unsupported xort_L={L}; expected one of {XORT_VALID_DEPTHS}")
    if int(n_alpha) <= 0:
        raise ValueError(f"n_alpha must be positive, got {n_alpha}")
    if not math.isfinite(float(eden_beta)) or float(eden_beta) < 0.0:
        raise ValueError(f"eden_beta must be finite and >= 0.0, got {eden_beta}")

    cpu_only = bool(force_cpu) or (os.environ.get("FAST_SILICON_CPU_ONLY", "0") == "1")
    if not cpu_only:
        try:
            import mlx.core as mx  # noqa: PLC0415

            if mx.metal.is_available() and mx.default_device() == mx.gpu:
                from fast_shared.xor_trellis_metal import (  # noqa: PLC0415
                    quantize_xor_trellis_weights,
                )

                p_mx, m_mx = quantize_xor_trellis_weights(
                    w_f32,
                    h_diag=h_diag,
                    L=L,
                    n_alpha=n_alpha,
                    chunk_blocks=chunk_blocks,
                )
                mx.eval(p_mx, m_mx)  # guard: allow-eval
                p_np = np.ascontiguousarray(np.asarray(p_mx), dtype=np.dtype("<u4"))
                m_np = np.ascontiguousarray(np.asarray(m_mx), dtype=np.dtype("<u4"))
                del p_mx, m_mx
                mx.clear_cache()
                if float(eden_beta) > 0.0:
                    m_np = apply_eden_scale_recalibration_np(
                        w_f32, p_np, m_np, h_diag=h_diag, L=L, eden_beta=eden_beta
                    )
                return p_np, m_np
        except ImportError:
            pass

    # Pure-NumPy CPU Viterbi path (exact bit-for-bit same ABI as quantize_xor_trellis_weights)
    w_arr = np.ascontiguousarray(w_f32, dtype=np.float32)
    orig_prefix = tuple(int(d) for d in w_arr.shape[:-1])
    k_dim = int(w_arr.shape[-1])
    n_g128 = (k_dim + XORT_GROUP_SIZE - 1) // XORT_GROUP_SIZE
    k_pad = n_g128 * XORT_GROUP_SIZE
    n_rows = int(math.prod(orig_prefix))
    if n_rows == 0:
        return (
            np.zeros((*orig_prefix, n_g128 * XORT_G128_PACKED_WORDS), dtype=np.dtype("<u4")),
            np.zeros((*orig_prefix, n_g128), dtype=np.dtype("<u4")),
        )

    w_2d = w_arr.reshape(n_rows, k_dim)
    if k_pad == k_dim:
        w_pad = w_2d
    else:
        w_pad = np.zeros((n_rows, k_pad), dtype=np.float32)
        w_pad[:, :k_dim] = w_2d

    n_blocks = n_rows * n_g128
    wg_f64 = w_pad.reshape(n_blocks, XORT_GROUP_SIZE).astype(np.float64)
    om_vit, om_prob = _prepare_xort_om_blocks_np(
        h_diag, orig_prefix=orig_prefix, k_dim=k_dim, n_g128=n_g128
    )

    rms_w = np.sqrt(np.sum((wg_f64 * wg_f64) * om_prob, axis=-1, keepdims=True))
    rms_e = np.sqrt(np.mean(wg_f64 * wg_f64, axis=-1, keepdims=True))
    sc_rms = np.maximum(np.maximum(rms_w, 1e-4 * rms_e), 1e-12)

    if n_alpha == 1:
        eff_alphas = DEFAULT_XORT_ALPHA_GRID_1A
    elif n_alpha == 2:
        eff_alphas = DEFAULT_XORT_ALPHA_GRID_2A
    else:
        eff_alphas = tuple(float(a) for a in np.linspace(0.68, 0.96, n_alpha))

    best_err: np.ndarray | None = None
    best_codes = np.zeros((n_blocks, XORT_GROUP_SIZE), dtype=np.uint8)
    best_bnd = np.zeros((n_blocks,), dtype=np.uint32)
    best_sc_f16 = np.zeros((n_blocks,), dtype=np.float16)

    for alpha in eff_alphas:
        wn_f32 = ((wg_f64 / sc_rms) * float(alpha)).astype(np.float32)
        rec_f32, cod_np, bnd_np = viterbi_encode_xor_trellis_np(
            wn_f32,
            om_vit,
            L=L,
            pal16=PAL16_FP4_NORM,
            normalize_omega=True,
        )
        z_raw = rec_f32.astype(np.float64) * PAL16_FP4_RMS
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
            best_codes = cod_np
            best_bnd = bnd_np
            best_sc_f16 = sc_f16
        else:
            diff = wg_f64 - w_hat
            err = np.sum((diff * diff) * om_prob, axis=-1)
            if best_err is None:
                best_err = err
                best_codes = cod_np.copy()
                best_bnd = bnd_np.copy()
                best_sc_f16 = sc_f16.copy()
            else:
                better = err < best_err
                if np.any(better):
                    best_err = np.where(better, err, best_err)
                    best_codes[better] = cod_np[better]
                    best_bnd[better] = bnd_np[better]
                    best_sc_f16[better] = sc_f16[better]

    packed_np, meta_np = pack_xort_g128_np(
        best_codes.reshape(*orig_prefix, n_g128, XORT_GROUP_SIZE),
        best_bnd.reshape(*orig_prefix, n_g128),
        best_sc_f16.reshape(*orig_prefix, n_g128),
        L=L,
    )
    packed_out = np.ascontiguousarray(packed_np, dtype=np.dtype("<u4"))
    meta_out = np.ascontiguousarray(meta_np, dtype=np.dtype("<u4"))
    if float(eden_beta) > 0.0:
        meta_out = apply_eden_scale_recalibration_np(
            w_arr, packed_out, meta_out, h_diag=h_diag, L=L, eden_beta=eden_beta
        )
    return packed_out, meta_out


# ---------------------------------------------------------------------------
# 3. Permutation & Router Invariance Verification
# ---------------------------------------------------------------------------


def verify_router_permutation_invariance(
    orig_w_f32: np.ndarray,
    orig_b_f32: np.ndarray | None,
    perm_w_f32: np.ndarray,
    perm_b_f32: np.ndarray | None,
    perm_new_to_old: Sequence[int],
    *,
    top_k: int = 4,
    num_probes: int = 16,
    seed: int = 20261211,
) -> float:
    """Verify bit-exact router permutation invariance (`max_abs_diff == 0.0`)."""
    e_cnt, h_dim = int(orig_w_f32.shape[0]), int(orig_w_f32.shape[1])
    perm = np.asarray(perm_new_to_old, dtype=np.int64)
    if perm.shape != (e_cnt,) or set(int(x) for x in perm.tolist()) != set(range(e_cnt)):
        raise ValueError(f"Invalid expert permutation for E={e_cnt}: {perm.tolist()}")

    rng = np.random.default_rng(seed)
    probes = rng.standard_normal((num_probes, h_dim), dtype=np.float32)

    orig_logits = probes @ orig_w_f32.T
    perm_logits = probes @ perm_w_f32.T
    if orig_b_f32 is not None:
        orig_logits = orig_logits + orig_b_f32[None, :]
    if perm_b_f32 is not None:
        perm_logits = perm_logits + perm_b_f32[None, :]

    # Reordered original logits indexed by perm_new_to_old MUST match perm_logits bit-for-bit.
    max_diff = float(np.max(np.abs(orig_logits[:, perm] - perm_logits)))
    if max_diff != 0.0:
        raise ValueError(
            f"Router permutation invariance failed: max_abs_diff={max_diff:.6e} (expected 0.0)"
        )

    # Also verify top-k expert sets map identically back to original expert IDs.
    k = min(int(top_k), e_cnt)
    orig_top = np.argsort(-orig_logits, axis=-1)[:, :k]
    perm_top = np.argsort(-perm_logits, axis=-1)[:, :k]
    mapped_top = perm[perm_top]
    for row in range(num_probes):
        if set(int(x) for x in orig_top[row]) != set(int(x) for x in mapped_top[row]):
            raise ValueError(f"Router top-k mapped expert ID mismatch on probe {row}")
    return max_diff


def _resolve_layer_permutations(
    *,
    num_layers: int,
    num_experts: int,
    preset: str,
    n_hot: int | Sequence[int],
    calibration: Mapping[str, Any] | None = None,
) -> tuple[list[int], list[list[int]]]:
    """Compute per-layer `(n_hot_per_layer, perm_new_to_old)` cleanly for uniform or mixed presets."""
    if preset == "uniform-xort":
        if isinstance(n_hot, int):
            if n_hot != 0:
                raise ValueError(
                    f"preset='uniform-xort' requires n_hot=0, got n_hot={n_hot}; "
                    "use preset='omx-xort' for mixed hot + XORT cold checkpoints."
                )
        elif any(int(x) != 0 for x in n_hot):
            raise ValueError("preset='uniform-xort' requires all n_hot == 0")
        ident = list(range(num_experts))
        return [0] * num_layers, [list(ident) for _ in range(num_layers)]

    # preset == "omx-xort"
    if isinstance(n_hot, int):
        n_hot_list = [int(n_hot)] * num_layers
    else:
        n_hot_list = [int(x) for x in n_hot]
        if len(n_hot_list) != num_layers:
            raise ValueError(f"len(n_hot)={len(n_hot_list)} != num_layers={num_layers}")

    for li, nh in enumerate(n_hot_list):
        if nh < 0 or nh > num_experts:
            raise ValueError(f"Layer {li}: n_hot={nh} out of range [0, {num_experts}]")

    perms: list[list[int]] = []
    explicit_perms = calibration.get("perm_new_to_old") if calibration else None
    traffic = None
    traffic_key: str | None = None
    if calibration and explicit_perms is None:
        for k in ("traffic_counts", "pi_counts", "pi_probs", "expert_scores"):
            if k in calibration and calibration[k] is not None:
                traffic = np.asarray(calibration[k], dtype=np.float64)
                traffic_key = k
                break

    exp_dist_raw = calibration.get("expert_distortion") if calibration else None
    if explicit_perms is None and exp_dist_raw is not None:
        exp_dist = np.asarray(exp_dist_raw, dtype=np.float64)
        if exp_dist.shape != (num_layers, num_experts):
            raise ValueError(
                f"Calibration expert_distortion shape {exp_dist.shape} != {(num_layers, num_experts)}"
            )
        if not np.all(np.isfinite(exp_dist)) or np.any(exp_dist < 0.0):
            raise ValueError("Calibration expert_distortion must be finite and non-negative")
        if traffic is not None:
            if traffic.shape != (num_layers, num_experts):
                raise ValueError(
                    f"Calibration traffic shape {traffic.shape} != {(num_layers, num_experts)}"
                )
            pi_arr = traffic
        else:
            pi_arr = np.ones((num_layers, num_experts), dtype=np.float64)
        assert calibration is not None
        kl_raw = calibration.get("kl_frozen_layer")
        if kl_raw is not None:
            kl_layer = np.asarray(kl_raw, dtype=np.float64)
            if kl_layer.shape != (num_layers,):
                raise ValueError(
                    f"Calibration kl_frozen_layer shape {kl_layer.shape} != {(num_layers,)}"
                )
        else:
            kl_layer = np.maximum(np.mean(exp_dist, axis=1), 1e-12)
        from fast_shared.mixed_bit_calibrator import allocate_moe_zipf_kkt  # noqa: PLC0415

        alloc = allocate_moe_zipf_kkt(
            pi_arr,
            kl_layer,
            exp_dist,
            total_hot_slots=sum(n_hot_list),
            budget_regime=str(calibration.get("budget_regime", "storage")),
            pi_gamma=float(calibration.get("pi_gamma", 1.0)),
            impute_unvisited=str(calibration.get("impute_unvisited", "median")),
        )
        is_scalar_n_hot = isinstance(n_hot, (int, np.integer)) and not isinstance(n_hot, bool)
        if is_scalar_n_hot and kl_raw is not None:
            return (
                [int(x) for x in alloc["n_hot"].tolist()],
                [[int(e) for e in row] for row in alloc["new_to_old"].tolist()],
            )
        scores = alloc["scores"]
        for li in range(num_layers):
            perms.append(sorted(range(num_experts), key=lambda e: (-float(scores[li, e]), e)))
        return n_hot_list, perms

    if (
        explicit_perms is None
        and traffic is not None
        and traffic_key != "expert_scores"
        and any(nh > 0 for nh in n_hot_list)
    ):
        warnings.warn(
            "Frequency-only MoE n_hot ranking without calibration['expert_distortion'] or "
            "calibration['expert_scores'] ignores joint (gate, up, down) sensitivity "
            "(arXiv:2610.20826v1); pass expert_distortion for Zipf-KKT ranking.",
            UserWarning,
            stacklevel=2,
        )

    for li in range(num_layers):
        if explicit_perms is not None:
            p = [int(x) for x in explicit_perms[li]]
            if len(p) != num_experts or set(p) != set(range(num_experts)):
                raise ValueError(f"Layer {li}: invalid perm_new_to_old in calibration")
            perms.append(p)
        elif traffic is not None:
            if traffic.shape != (num_layers, num_experts):
                raise ValueError(
                    f"Calibration traffic shape {traffic.shape} != {(num_layers, num_experts)}"
                )
            # Stable descending sort by traffic -> hottest experts occupy [0, n_hot[li])
            order = sorted(range(num_experts), key=lambda e: (-float(traffic[li, e]), e))
            perms.append(order)
        else:
            perms.append(list(range(num_experts)))
    return n_hot_list, perms


# ---------------------------------------------------------------------------
# 4. Report & Layer Packing Helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PackGptOssReport:
    """Summary receipt returned by :func:`pack_gpt_oss_checkpoint`."""

    source: str
    output_dir: str
    preset: str
    num_layers: int
    num_experts: int
    xort_L: int
    n_alpha: int
    hot_format: str
    n_hot_per_layer: list[int]
    embed_quant: str
    lm_head_quant: str
    attn_quant: str
    output_shards: list[str]
    output_total_bytes: int
    layers_packed_this_run: list[int]
    layers_resumed: list[int]
    streamed_remote_shards: int
    streamed_bytes_downloaded: int
    streamed_bytes_unlinked: int
    router_max_perm_diff: float
    all_routers_bf16: bool
    manifest_path: str
    config_path: str
    hot_mxfp4_preserved_bit_exact_layers: int = 0
    eden_beta: float = DEFAULT_EDEN_BETA
    cascaded_repack: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "output_dir": self.output_dir,
            "preset": self.preset,
            "num_layers": self.num_layers,
            "num_experts": self.num_experts,
            "xort_L": self.xort_L,
            "n_alpha": self.n_alpha,
            "eden_beta": self.eden_beta,
            "hot_format": self.hot_format,
            "n_hot_per_layer": list(self.n_hot_per_layer),
            "embed_quant": self.embed_quant,
            "lm_head_quant": self.lm_head_quant,
            "attn_quant": self.attn_quant,
            "output_shards": list(self.output_shards),
            "output_total_bytes": self.output_total_bytes,
            "layers_packed_this_run": list(self.layers_packed_this_run),
            "layers_resumed": list(self.layers_resumed),
            "streamed_remote_shards": self.streamed_remote_shards,
            "streamed_bytes_downloaded": self.streamed_bytes_downloaded,
            "streamed_bytes_unlinked": self.streamed_bytes_unlinked,
            "router_max_perm_diff": self.router_max_perm_diff,
            "all_routers_bf16": self.all_routers_bf16,
            "manifest_path": self.manifest_path,
            "config_path": self.config_path,
            "hot_mxfp4_preserved_bit_exact_layers": self.hot_mxfp4_preserved_bit_exact_layers,
            "cascaded_repack": dict(self.cascaded_repack),
            "extra": dict(self.extra),
        }


def _to_wire_tuple(rt: RawTensor) -> tuple[str, tuple[int, ...], bytes]:
    return rt.dtype, rt.shape, rt.to_bytes()


def _to_bf16_wire_tuple(rt: RawTensor) -> tuple[str, tuple[int, ...], bytes]:
    if rt.dtype == "BF16":
        return "BF16", rt.shape, rt.to_bytes()
    return "BF16", rt.shape, np_f32_to_bf16_bytes(rt.to_float32())


def _bucket_for_key(key: str) -> tuple[str, int | None]:
    """Return `('layer', layer_idx)` for decoder layer keys, or `('non_layer', None)`."""
    m = _LAYER_KEY_RE.match(key)
    if m is not None:
        return "layer", int(m.group("layer"))
    return "non_layer", None


def _read_tensor_from_bucket(
    key: str,
    *,
    staged: dict[str, RawTensor],
    locs: Mapping[str, TensorLocation],
    fp_cache: dict[Path, Any] | None = None,
) -> RawTensor:
    if key in staged:
        return staged.pop(key)
    return read_tensor_np(locs[key], fp_cache=fp_cache)


def _pack_linear_matrix_mode(
    stem: str,
    *,
    mode: str,
    available_keys: set[str],
    get_rt: Callable[[str], RawTensor],
    out_tensors: dict[str, tuple[str, tuple[int, ...], bytes]],
    group_size: int = DEFAULT_AFFINE_GROUP_SIZE,
    row_chunk: int = DEFAULT_AFFINE_ROW_CHUNK,
) -> None:
    """Pack a single 2D matrix (`embed_tokens`, `lm_head`, or attention projection) under `mode`.

    Streams `bf16`, `q4`, and `q8` conversions in bounded `row_chunk` slices (default `4096`)
    so full `(201088, 2880)` Q8/Q4/BF16 matrices never materialize a full float32 intermediate.
    """
    if int(row_chunk) <= 0:
        raise ValueError(f"row_chunk must be positive, got {row_chunk}")
    w_key = f"{stem}.weight"
    s_key = f"{stem}.scales"
    b_key = f"{stem}.biases"
    bias_key = f"{stem}.bias"

    has_quant = s_key in available_keys
    if bias_key in available_keys:
        out_tensors[bias_key] = _to_bf16_wire_tuple(get_rt(bias_key))

    if mode == "keep":
        out_tensors[w_key] = _to_wire_tuple(get_rt(w_key))
        if has_quant:
            out_tensors[s_key] = _to_wire_tuple(get_rt(s_key))
            if b_key in available_keys:
                out_tensors[b_key] = _to_wire_tuple(get_rt(b_key))
        return

    step = int(row_chunk)

    if mode == "bf16":
        if not has_quant:
            w_rt = get_rt(w_key)
            if w_rt.dtype == "BF16" or len(w_rt.shape) < 2:
                out_tensors[w_key] = _to_bf16_wire_tuple(w_rt)
                return
            prefix = tuple(int(d) for d in w_rt.shape[:-1])
            in_f = int(w_rt.shape[-1])
            n_rows = int(math.prod(prefix))
            w_2d = _raw_float_array_2d(w_rt, n_rows, in_f)
            w_dtype = w_rt.dtype
            out_u16 = np.empty((n_rows, in_f), dtype=np.dtype("<u2"))
            for r0 in range(0, n_rows, step):
                r1 = min(n_rows, r0 + step)
                out_u16[r0:r1] = f32_to_bf16_u16(
                    _raw_slice_to_f32(w_2d[r0:r1], dtype=w_dtype)
                ).astype(np.dtype("<u2"), copy=False)
            del w_rt, w_2d
            out_tensors[w_key] = ("BF16", (*prefix, in_f), out_u16.tobytes(order="C"))
            del out_u16
            return

        w_rt = get_rt(w_key)
        s_rt = get_rt(s_key)
        if b_key in available_keys:
            b_rt = get_rt(b_key)
            w_arr = np.ascontiguousarray(w_rt.array, dtype=np.uint32)
            prefix = tuple(int(d) for d in w_arr.shape[:-1])
            w_cols = int(w_arr.shape[-1])
            s_shape = tuple(int(d) for d in s_rt.shape)
            b_shape = tuple(int(d) for d in b_rt.shape)
            if s_shape[:-1] != prefix or b_shape != s_shape:
                raise ValueError(
                    f"Incompatible affine shapes: weight={w_arr.shape}, scales={s_shape}, biases={b_shape}"
                )
            s_cols = int(s_shape[-1])
            src_bits, src_gs = _infer_affine_bits_group_size(w_arr.shape, s_shape)
            in_f = s_cols * src_gs
            n_rows = int(math.prod(prefix))
            w_2d = w_arr.reshape(n_rows, w_cols)
            s_2d = _raw_float_array_2d(s_rt, n_rows, s_cols)
            b_2d = _raw_float_array_2d(b_rt, n_rows, s_cols)
            s_dtype, b_dtype = s_rt.dtype, b_rt.dtype
            out_u16 = np.empty((n_rows, in_f), dtype=np.dtype("<u2"))
            if n_rows > 0:
                chunk_f32 = np.empty((min(step, n_rows), in_f), dtype=np.float32)
                tmp_u32 = (
                    np.empty((min(step, n_rows), w_cols), dtype=np.uint32)
                    if src_bits in (2, 4, 8)
                    else None
                )
                for r0 in range(0, n_rows, step):
                    r1 = min(n_rows, r0 + step)
                    m = r1 - r0
                    _dequantize_affine_chunk_into(
                        w_2d[r0:r1],
                        _raw_slice_to_f32(s_2d[r0:r1], dtype=s_dtype),
                        _raw_slice_to_f32(b_2d[r0:r1], dtype=b_dtype),
                        chunk_f32[:m],
                        bits=src_bits,
                        group_size=src_gs,
                        tmp_u32=tmp_u32,
                    )
                    out_u16[r0:r1] = f32_to_bf16_u16(chunk_f32[:m]).astype(np.dtype("<u2"), copy=False)
                del chunk_f32, tmp_u32
            del w_rt, s_rt, b_rt, w_arr, w_2d, s_2d, b_2d
            out_tensors[w_key] = ("BF16", (*prefix, in_f), out_u16.tobytes(order="C"))
            del out_u16
            return

        if s_rt.dtype == "U8":
            w_arr = np.ascontiguousarray(w_rt.array, dtype=np.uint32)
            s_arr = np.ascontiguousarray(s_rt.array, dtype=np.uint8)
            if w_arr.ndim < 2 or s_arr.shape[:-1] != w_arr.shape[:-1]:
                raise ValueError(f"Incompatible MXFP4 shapes: weight={w_arr.shape}, scales={s_arr.shape}")
            prefix = tuple(int(d) for d in w_arr.shape[:-1])
            w_cols = int(w_arr.shape[-1])
            s_cols = int(s_arr.shape[-1])
            in_f = w_cols * 8
            n_rows = int(math.prod(prefix))
            w_2d = w_arr.reshape(n_rows, w_cols)
            s_2d = s_arr.reshape(n_rows, s_cols)
            out_u16 = np.empty((n_rows, in_f), dtype=np.dtype("<u2"))
            for r0 in range(0, n_rows, step):
                r1 = min(n_rows, r0 + step)
                wf_c = dequantize_mxfp4_np(w_2d[r0:r1], s_2d[r0:r1])
                out_u16[r0:r1] = f32_to_bf16_u16(wf_c).astype(np.dtype("<u2"), copy=False)
                del wf_c
            del w_rt, s_rt, w_arr, s_arr, w_2d, s_2d
            out_tensors[w_key] = ("BF16", (*prefix, in_f), out_u16.tobytes(order="C"))
            del out_u16
            return

        raise ValueError(f"Unsupported quantized source format for {stem}")

    if mode in ("q4", "q8"):
        bits = 4 if mode == "q4" else 8
        w_rt = get_rt(w_key)
        s_rt: RawTensor | None = None
        b_rt: RawTensor | None = None
        src_kind = "dense"
        src_bits = 0
        src_gs = 0
        w_2d: np.ndarray
        s_2d_opt: np.ndarray | None = None
        b_2d_opt: np.ndarray | None = None
        s_dtype = ""
        b_dtype = ""
        w_dtype = w_rt.dtype

        if has_quant:
            s_rt = get_rt(s_key)
            if b_key in available_keys:
                b_rt = get_rt(b_key)
                w_arr = np.ascontiguousarray(w_rt.array, dtype=np.uint32)
                if w_arr.ndim < 2:
                    raise ValueError(f"Expected >=2D matrix for affine quantization, got shape {w_arr.shape}")
                prefix = tuple(int(d) for d in w_arr.shape[:-1])
                w_cols = int(w_arr.shape[-1])
                s_shape = tuple(int(d) for d in s_rt.shape)
                b_shape = tuple(int(d) for d in b_rt.shape)
                if s_shape[:-1] != prefix or b_shape != s_shape:
                    raise ValueError(
                        f"Incompatible affine shapes: weight={w_arr.shape}, scales={s_shape}, biases={b_shape}"
                    )
                s_cols = int(s_shape[-1])
                src_bits, src_gs = _infer_affine_bits_group_size(w_arr.shape, s_shape)
                in_f = s_cols * src_gs
                n_rows = int(math.prod(prefix))
                w_2d = w_arr.reshape(n_rows, w_cols)
                s_2d_opt = _raw_float_array_2d(s_rt, n_rows, s_cols)
                b_2d_opt = _raw_float_array_2d(b_rt, n_rows, s_cols)
                s_dtype, b_dtype = s_rt.dtype, b_rt.dtype
                src_kind = "affine"
                del w_arr
            elif s_rt.dtype == "U8":
                w_arr = np.ascontiguousarray(w_rt.array, dtype=np.uint32)
                s_arr = np.ascontiguousarray(s_rt.array, dtype=np.uint8)
                if w_arr.ndim < 2 or s_arr.shape[:-1] != w_arr.shape[:-1]:
                    raise ValueError(
                        f"Incompatible MXFP4 shapes: weight={w_arr.shape}, scales={s_arr.shape}"
                    )
                prefix = tuple(int(d) for d in w_arr.shape[:-1])
                w_cols = int(w_arr.shape[-1])
                s_cols = int(s_arr.shape[-1])
                in_f = w_cols * 8
                n_rows = int(math.prod(prefix))
                w_2d = w_arr.reshape(n_rows, w_cols)
                s_2d_opt = s_arr.reshape(n_rows, s_cols)
                src_kind = "mxfp4"
                del w_arr, s_arr
            else:
                raise ValueError(f"Unsupported quantized source format for {stem}")
        else:
            if len(w_rt.shape) < 2:
                raise ValueError(f"Expected >=2D matrix for affine quantization, got shape {w_rt.shape}")
            prefix = tuple(int(d) for d in w_rt.shape[:-1])
            in_f = int(w_rt.shape[-1])
            n_rows = int(math.prod(prefix))
            w_2d = _raw_float_array_2d(w_rt, n_rows, in_f)

        if in_f % group_size != 0 or (in_f * bits) % 32 != 0:
            raise ValueError(f"in_f={in_f} incompatible with bits={bits}, group_size={group_size}")

        n_groups = in_f // group_size
        packed_cols = (in_f * bits) // 32
        packed_out = np.empty((n_rows, packed_cols), dtype=np.dtype("<u4"))
        scales_out = np.empty((n_rows, n_groups), dtype=np.dtype("<u2"))
        biases_out = np.empty((n_rows, n_groups), dtype=np.dtype("<u2"))

        if n_rows > 0:
            chunk_f32: np.ndarray | None = (
                np.empty((min(step, n_rows), in_f), dtype=np.float32) if src_kind == "affine" else None
            )
            tmp_u32: np.ndarray | None = (
                np.empty((min(step, n_rows), int(w_2d.shape[1])), dtype=np.uint32)
                if (src_kind == "affine" and src_bits in (2, 4, 8))
                else None
            )
            for r0 in range(0, n_rows, step):
                r1 = min(n_rows, r0 + step)
                m = r1 - r0
                if src_kind == "affine":
                    assert chunk_f32 is not None and s_2d_opt is not None and b_2d_opt is not None
                    wf_view = chunk_f32[:m]
                    _dequantize_affine_chunk_into(
                        w_2d[r0:r1],
                        _raw_slice_to_f32(s_2d_opt[r0:r1], dtype=s_dtype),
                        _raw_slice_to_f32(b_2d_opt[r0:r1], dtype=b_dtype),
                        wf_view,
                        bits=src_bits,
                        group_size=src_gs,
                        tmp_u32=tmp_u32,
                    )
                elif src_kind == "mxfp4":
                    assert s_2d_opt is not None
                    wf_view = dequantize_mxfp4_np(w_2d[r0:r1], s_2d_opt[r0:r1])
                else:
                    wf_view = _raw_slice_to_f32(w_2d[r0:r1], dtype=w_dtype)

                _quantize_affine_chunk_into(
                    wf_view,
                    packed_out[r0:r1],
                    scales_out[r0:r1],
                    biases_out[r0:r1],
                    bits=bits,
                    group_size=group_size,
                )
                if src_kind != "affine":
                    del wf_view
            del chunk_f32, tmp_u32

        del w_rt, s_rt, b_rt, w_2d, s_2d_opt, b_2d_opt
        out_tensors[w_key] = ("U32", (*prefix, packed_cols), packed_out.tobytes(order="C"))
        del packed_out
        out_tensors[s_key] = ("BF16", (*prefix, n_groups), scales_out.tobytes(order="C"))
        del scales_out
        out_tensors[b_key] = ("BF16", (*prefix, n_groups), biases_out.tobytes(order="C"))
        del biases_out
        return

    raise ValueError(f"Unsupported matrix quant mode={mode!r}")


def _pack_non_layer_bucket(
    *,
    keys: set[str],
    get_rt: Callable[[str], RawTensor],
    embed_quant: str,
    lm_head_quant: str,
    group_size: int = DEFAULT_AFFINE_GROUP_SIZE,
) -> dict[str, tuple[str, tuple[int, ...], bytes]]:
    """Pack non-layer checkpoint tensors (`embed_tokens`, `norm`, `lm_head`, misc)."""
    out: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
    handled: set[str] = set()

    for stem, mode in (
        ("model.embed_tokens", embed_quant),
        ("embed_tokens", embed_quant),
        ("lm_head", lm_head_quant),
        ("model.lm_head", lm_head_quant),
    ):
        if f"{stem}.weight" in keys:
            _pack_linear_matrix_mode(
                stem,
                mode=mode,
                available_keys=keys,
                get_rt=get_rt,
                out_tensors=out,
                group_size=group_size,
            )
            for suf in (".weight", ".scales", ".biases", ".bias"):
                handled.add(f"{stem}{suf}")

    for k in sorted(keys):
        if k in handled:
            continue
        rt = get_rt(k)
        if rt.dtype in ("BF16", "F16", "F32", "F64") and k.endswith(".weight"):
            out[k] = _to_bf16_wire_tuple(rt)
        else:
            out[k] = _to_wire_tuple(rt)
    return out


def _detect_expert_source_layout(prefix: str, keys: set[str]) -> tuple[str, str]:
    """Return `(layout, format)` where layout in `('split', 'fused')`, format in `('mxfp4', 'dense')`.

    Fails closed if affine `.biases` tensors are present alongside `.scales` (non-MXFP4 quantized
    source) or if `.scales` are inconsistent across gate/up/down projections.
    """
    exp = f"{prefix}mlp.experts."
    if f"{exp}gate_proj.weight" in keys and f"{exp}up_proj.weight" in keys:
        has_g_s = f"{exp}gate_proj.scales" in keys
        has_u_s = f"{exp}up_proj.scales" in keys
        has_d_s = f"{exp}down_proj.scales" in keys
        has_any_b = any(
            f"{exp}{p}.biases" in keys for p in ("gate_proj", "up_proj", "down_proj")
        )
        if has_any_b:
            raise ValueError(
                f"Layer prefix {prefix!r}: affine-quantized expert `.biases` detected alongside `.scales`; "
                "fast_gpt_oss.packager expects native MXFP4 or dense float source experts."
            )
        if has_g_s or has_u_s or has_d_s:
            if not (has_g_s and has_u_s and has_d_s):
                raise ValueError(
                    f"Layer prefix {prefix!r}: inconsistent MXFP4 expert scales "
                    f"(gate={has_g_s}, up={has_u_s}, down={has_d_s})"
                )
            return "split", "mxfp4"
        return "split", "dense"
    if f"{exp}gate_up_proj.weight" in keys:
        has_gu_s = f"{exp}gate_up_proj.scales" in keys
        has_d_s = f"{exp}down_proj.scales" in keys
        has_any_b = (f"{exp}gate_up_proj.biases" in keys) or (f"{exp}down_proj.biases" in keys)
        if has_any_b:
            raise ValueError(
                f"Layer prefix {prefix!r}: affine-quantized expert `.biases` detected alongside `.scales`; "
                "fast_gpt_oss.packager expects native MXFP4 or dense float source experts."
            )
        if has_gu_s or has_d_s:
            if not (has_gu_s and has_d_s):
                raise ValueError(
                    f"Layer prefix {prefix!r}: inconsistent MXFP4 expert scales "
                    f"(gate_up={has_gu_s}, down={has_d_s})"
                )
            return "fused", "mxfp4"
        return "fused", "dense"
    raise ValueError(
        f"Layer prefix {prefix!r}: missing MoE expert weights "
        f"(expected {exp}gate_proj.weight+{exp}up_proj.weight or {exp}gate_up_proj.weight)"
    )


def _pack_single_layer_bucket(
    *,
    layer_idx: int,
    keys: set[str],
    get_rt: Callable[[str], RawTensor],
    num_experts: int,
    top_k: int,
    n_hot: int,
    hot_format: str,
    perm_new_to_old: Sequence[int],
    xort_L: int,
    n_alpha: int,
    eden_beta: float,
    attn_quant: str,
    allow_quantized_router: bool,
    expert_chunk: int,
    h_diag_gu: np.ndarray | None = None,
    h_diag_dn: np.ndarray | None = None,
    hessian_gu: np.ndarray | None = None,
    hessian_dn: np.ndarray | None = None,
    ldlq_direction: str | None = None,
    force_cpu: bool = False,
    allow_lossy_hot_repack: bool = False,
) -> tuple[dict[str, tuple[str, tuple[int, ...], bytes]], float, bool, dict[str, Any]]:
    """Pack one decoder layer into unified `oMX-XORT` wire tensors with bounded RAM.

    Returns `(out_tensors, router_perm_max_abs_diff, hot_mxfp4_preserved_bit_exact, repack_info)`.
    """
    sample_key = next(iter(keys))
    m = _LAYER_KEY_RE.match(sample_key)
    prefix = f"{m.group('prefix')}layers.{layer_idx}." if m else f"model.layers.{layer_idx}."
    out: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
    handled: set[str] = set()

    # 1. Norms & attention sinks
    for norm_name in ("input_layernorm.weight", "post_attention_layernorm.weight"):
        nk = prefix + norm_name
        if nk in keys:
            out[nk] = _to_bf16_wire_tuple(get_rt(nk))
            handled.add(nk)
    sinks_k = prefix + "self_attn.sinks"
    if sinks_k in keys:
        out[sinks_k] = _to_wire_tuple(get_rt(sinks_k))
        handled.add(sinks_k)

    # 2. Attention projections (BF16 preserved verbatim or kept)
    for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
        stem = f"{prefix}self_attn.{proj}"
        if f"{stem}.weight" in keys:
            _pack_linear_matrix_mode(
                stem,
                mode=attn_quant,
                available_keys=keys,
                get_rt=get_rt,
                out_tensors=out,
            )
            for suf in (".weight", ".scales", ".biases", ".bias"):
                handled.add(f"{stem}{suf}")

    # 3. Router (`mlp.router`): fail-closed precision floor + exact BF16 row permutation!
    r_stem = f"{prefix}mlp.router"
    rw_k = f"{r_stem}.weight"
    rb_k = f"{r_stem}.bias"
    rs_k = f"{r_stem}.scales"
    rbi_k = f"{r_stem}.biases"
    if rw_k not in keys:
        raise ValueError(f"Missing MoE router weight {rw_k!r}")
    for rk in (rw_k, rb_k, rs_k, rbi_k):
        handled.add(rk)

    r_is_quant = rs_k in keys
    if r_is_quant and not allow_quantized_router:
        raise ValueError(
            f"Quantized MoE router detected at {rw_k!r}; refusing to pack quantized router "
            "(3 dB/bit router tie-cliff, dead-ends-registry.md:L39). Use a pristine BF16-router "
            f"source such as {DEFAULT_120B_SOURCE_REPO!r}, or pass allow_quantized_router=True."
        )

    perm_idx = np.asarray(perm_new_to_old, dtype=np.int64)
    is_identity_perm = np.array_equal(perm_idx, np.arange(num_experts, dtype=np.int64))

    if r_is_quant:
        rw_rt_q = get_rt(rw_k)
        rs_rt_q = get_rt(rs_k)
        if rbi_k in keys:
            rw_orig_f32 = dequantize_affine_u32_np(rw_rt_q, rs_rt_q, get_rt(rbi_k))
        elif rs_rt_q.dtype == "U8":
            rw_orig_f32 = dequantize_mxfp4_np(rw_rt_q.array, rs_rt_q.array)
        else:
            raise ValueError(
                f"Quantized MoE router at {rw_k!r} is missing affine biases tensor {rbi_k!r} "
                f"and scales dtype={rs_rt_q.dtype!r} is not MXFP4 U8."
            )
        rw_orig_u16 = f32_to_bf16_u16(rw_orig_f32)
        rw_orig_f32 = bf16_u16_to_f32(rw_orig_u16)
    else:
        rw_rt = get_rt(rw_k)
        rw_orig_u16 = rw_rt.to_bf16_u16()
        rw_orig_f32 = bf16_u16_to_f32(rw_orig_u16)

    if rw_orig_u16.shape[0] != num_experts:
        raise ValueError(
            f"Layer {layer_idx}: router rows {rw_orig_u16.shape[0]} != num_experts={num_experts}"
        )

    rw_perm_u16 = rw_orig_u16 if is_identity_perm else np.ascontiguousarray(rw_orig_u16[perm_idx])
    rw_perm_f32 = bf16_u16_to_f32(rw_perm_u16)
    out[rw_k] = (
        "BF16",
        tuple(int(d) for d in rw_perm_u16.shape),
        np.ascontiguousarray(rw_perm_u16, dtype=np.dtype("<u2")).tobytes(order="C"),
    )

    rb_orig_f32: np.ndarray | None = None
    rb_perm_f32: np.ndarray | None = None
    if rb_k in keys:
        rb_orig_u16 = get_rt(rb_k).to_bf16_u16()
        rb_orig_f32 = bf16_u16_to_f32(rb_orig_u16)
        rb_perm_u16 = rb_orig_u16 if is_identity_perm else np.ascontiguousarray(rb_orig_u16[perm_idx])
        rb_perm_f32 = bf16_u16_to_f32(rb_perm_u16)
        out[rb_k] = (
            "BF16",
            tuple(int(d) for d in rb_perm_u16.shape),
            np.ascontiguousarray(rb_perm_u16, dtype=np.dtype("<u2")).tobytes(order="C"),
        )

    router_max_diff = verify_router_permutation_invariance(
        rw_orig_f32,
        rb_orig_f32,
        rw_perm_f32,
        rb_perm_f32,
        perm_new_to_old,
        top_k=top_k,
        seed=20261211 + layer_idx,
    )

    # 4. MoE Expert Weights & Biases (unified oMX-XORT ABI, split `[gate; up]` layout)
    exp = f"{prefix}mlp.experts."
    layout, src_fmt = _detect_expert_source_layout(prefix, keys)
    for k in list(keys):
        if k.startswith(exp):
            handled.add(k)

    # Expert biases (permuted into split `[gate; up]` and `down_proj` BF16)
    if layout == "split":
        if f"{exp}gate_proj.bias" in keys and f"{exp}up_proj.bias" in keys:
            gb = get_rt(f"{exp}gate_proj.bias").to_bf16_u16()
            ub = get_rt(f"{exp}up_proj.bias").to_bf16_u16()
            gub = np.concatenate([gb, ub], axis=1)
            gub_perm = gub if is_identity_perm else np.ascontiguousarray(gub[perm_idx])
            out[f"{exp}gate_up_proj.bias"] = (
                "BF16",
                tuple(int(d) for d in gub_perm.shape),
                np.ascontiguousarray(gub_perm, dtype=np.dtype("<u2")).tobytes(order="C"),
            )
    else:
        if f"{exp}gate_up_proj.bias" in keys:
            gub = get_rt(f"{exp}gate_up_proj.bias").to_bf16_u16()
            gub_perm = gub if is_identity_perm else np.ascontiguousarray(gub[perm_idx])
            out[f"{exp}gate_up_proj.bias"] = (
                "BF16",
                tuple(int(d) for d in gub_perm.shape),
                np.ascontiguousarray(gub_perm, dtype=np.dtype("<u2")).tobytes(order="C"),
            )

    if f"{exp}down_proj.bias" in keys:
        dnb = get_rt(f"{exp}down_proj.bias").to_bf16_u16()
        dnb_perm = dnb if is_identity_perm else np.ascontiguousarray(dnb[perm_idx])
        out[f"{exp}down_proj.bias"] = (
            "BF16",
            tuple(int(d) for d in dnb_perm.shape),
            np.ascontiguousarray(dnb_perm, dtype=np.dtype("<u2")).tobytes(order="C"),
        )

    # Load raw source expert tensors (MXFP4 is ~0.5 B/param -> ~0.85 GiB/proj on 120B)
    hot_mxfp4_exact = False
    hot_orig_ids = perm_idx[:n_hot]
    cold_orig_ids = perm_idx[n_hot:]
    e_cold = int(cold_orig_ids.shape[0])

    gu_w_src_u32: np.ndarray | None = None
    gu_s_src_u8: np.ndarray | None = None
    dn_w_src_u32: np.ndarray | None = None
    dn_s_src_u8: np.ndarray | None = None
    gu_src_f32: np.ndarray | None = None
    dn_src_f32: np.ndarray | None = None

    def _pack_hot_xort3(get_chunk_f32: Callable[[np.ndarray, bool], np.ndarray], gu_n: int, gu_k: int, dn_n: int, dn_k: int) -> None:
        from fast_shared.xort3_metal import XORT3_G128_PACKED_WORDS  # noqa: PLC0415

        def _prep_layer_hessian(h_raw: np.ndarray | None, proj: str, k_dim: int) -> np.ndarray | None:
            if h_raw is None:
                return None
            h_arr = np.asarray(h_raw)
            expected_2d = (k_dim, k_dim)
            expected_3d = (num_experts, k_dim, k_dim)
            if h_arr.shape not in (expected_2d, expected_3d):
                raise ValueError(
                    f"Layer {layer_idx} {proj} Hessian shape must be {expected_2d} or {expected_3d}, "
                    f"got {h_arr.shape}"
                )
            return h_arr

        h_gu_arr = _prep_layer_hessian(hessian_gu, "gate_up_proj", gu_k)
        h_dn_arr = _prep_layer_hessian(hessian_dn, "down_proj", dn_k)

        gu_ng = (gu_k + XORT_GROUP_SIZE - 1) // XORT_GROUP_SIZE
        dn_ng = (dn_k + XORT_GROUP_SIZE - 1) // XORT_GROUP_SIZE
        h_gu_p = np.empty((n_hot, gu_n, gu_ng * XORT3_G128_PACKED_WORDS), dtype=np.dtype("<u4"))
        h_gu_m = np.empty((n_hot, gu_n, gu_ng), dtype=np.dtype("<u4"))
        h_dn_p = np.empty((n_hot, dn_n, dn_ng * XORT3_G128_PACKED_WORDS), dtype=np.dtype("<u4"))
        h_dn_m = np.empty((n_hot, dn_n, dn_ng), dtype=np.dtype("<u4"))
        step_h = max(1, int(expert_chunk))
        for start in range(0, n_hot, step_h):
            end = min(n_hot, start + step_h)
            c_ids = hot_orig_ids[start:end]
            h_gu_c = (h_gu_arr[c_ids] if h_gu_arr.ndim == 3 else h_gu_arr) if h_gu_arr is not None else None
            h_dn_c = (h_dn_arr[c_ids] if h_dn_arr.ndim == 3 else h_dn_arr) if h_dn_arr is not None else None
            hd_gu_c = (
                None
                if h_gu_c is not None
                else ((h_diag_gu[c_ids] if h_diag_gu.ndim == 2 else h_diag_gu) if h_diag_gu is not None else None)
            )
            hd_dn_c = (
                None
                if h_dn_c is not None
                else ((h_diag_dn[c_ids] if h_diag_dn.ndim == 2 else h_diag_dn) if h_diag_dn is not None else None)
            )
            gp, gm = _quantize_xort3_chunk_np(
                get_chunk_f32(c_ids, True),
                H=h_gu_c,
                h_diag=hd_gu_c,
                ldlq_direction=ldlq_direction,
                n_alpha=n_alpha,
                force_cpu=force_cpu,
            )
            dp, dm = _quantize_xort3_chunk_np(
                get_chunk_f32(c_ids, False),
                H=h_dn_c,
                h_diag=hd_dn_c,
                ldlq_direction=ldlq_direction,
                n_alpha=n_alpha,
                force_cpu=force_cpu,
            )
            h_gu_p[start:end], h_gu_m[start:end] = gp, gm
            h_dn_p[start:end], h_dn_m[start:end] = dp, dm
        out[f"{exp}gate_up_proj.hot_weight"] = ("U32", tuple(int(d) for d in h_gu_p.shape), h_gu_p.tobytes(order="C"))
        out[f"{exp}gate_up_proj.hot_scales"] = ("U32", tuple(int(d) for d in h_gu_m.shape), h_gu_m.tobytes(order="C"))
        out[f"{exp}down_proj.hot_weight"] = ("U32", tuple(int(d) for d in h_dn_p.shape), h_dn_p.tobytes(order="C"))
        out[f"{exp}down_proj.hot_scales"] = ("U32", tuple(int(d) for d in h_dn_m.shape), h_dn_m.tobytes(order="C"))

    if src_fmt == "mxfp4":
        if layout == "split":
            gw_u32 = np.ascontiguousarray(get_rt(f"{exp}gate_proj.weight").array, dtype=np.uint32)
            gs_u8 = np.ascontiguousarray(get_rt(f"{exp}gate_proj.scales").array, dtype=np.uint8)
            uw_u32 = np.ascontiguousarray(get_rt(f"{exp}up_proj.weight").array, dtype=np.uint32)
            us_u8 = np.ascontiguousarray(get_rt(f"{exp}up_proj.scales").array, dtype=np.uint8)
            gu_w_src_u32 = np.concatenate([gw_u32, uw_u32], axis=1)
            gu_s_src_u8 = np.concatenate([gs_u8, us_u8], axis=1)
            del gw_u32, gs_u8, uw_u32, us_u8
        else:
            gu_w_src_u32 = np.ascontiguousarray(get_rt(f"{exp}gate_up_proj.weight").array, dtype=np.uint32)
            gu_s_src_u8 = np.ascontiguousarray(get_rt(f"{exp}gate_up_proj.scales").array, dtype=np.uint8)
        dn_w_src_u32 = np.ascontiguousarray(get_rt(f"{exp}down_proj.weight").array, dtype=np.uint32)
        dn_s_src_u8 = np.ascontiguousarray(get_rt(f"{exp}down_proj.scales").array, dtype=np.uint8)

        gu_n_dim = int(gu_w_src_u32.shape[1])
        gu_k_dim = int(gu_w_src_u32.shape[2]) * 8
        dn_n_dim = int(dn_w_src_u32.shape[1])
        dn_k_dim = int(dn_w_src_u32.shape[2]) * 8

        # Hot experts [0, n_hot)
        if n_hot > 0:
            if hot_format == "mxfp4":
                # Zero double-quantization: copy raw packed MXFP4 words & E8M0 scales bit-exact!
                hot_gu_w = np.ascontiguousarray(gu_w_src_u32[hot_orig_ids], dtype=np.dtype("<u4"))
                hot_gu_s = np.ascontiguousarray(gu_s_src_u8[hot_orig_ids], dtype=np.dtype("<u1"))
                hot_dn_w = np.ascontiguousarray(dn_w_src_u32[hot_orig_ids], dtype=np.dtype("<u4"))
                hot_dn_s = np.ascontiguousarray(dn_s_src_u8[hot_orig_ids], dtype=np.dtype("<u1"))
                out[f"{exp}gate_up_proj.hot_weight"] = ("U32", tuple(int(d) for d in hot_gu_w.shape), hot_gu_w.tobytes(order="C"))
                out[f"{exp}gate_up_proj.hot_scales"] = ("U8", tuple(int(d) for d in hot_gu_s.shape), hot_gu_s.tobytes(order="C"))
                out[f"{exp}down_proj.hot_weight"] = ("U32", tuple(int(d) for d in hot_dn_w.shape), hot_dn_w.tobytes(order="C"))
                out[f"{exp}down_proj.hot_scales"] = ("U8", tuple(int(d) for d in hot_dn_s.shape), hot_dn_s.tobytes(order="C"))
                del hot_gu_w, hot_gu_s, hot_dn_w, hot_dn_s
                hot_mxfp4_exact = True
            elif hot_format == "affine_q4_g64":
                if not allow_lossy_hot_repack:
                    raise ValueError(
                        f"Layer {layer_idx}: refusing lossy cascaded hot-expert repack MXFP4 -> affine_q4_g64 "
                        "(+161%-164% excess MSE / -4.22 dB while increasing size 4.25 -> 4.50 bpw; "
                        "fs-bgpy / Paper 10 Thm 7(i)). Use hot_format='mxfp4' (bit-exact zero double-quantization) "
                        "or a dense BF16 source, or pass allow_lossy_hot_repack=True to opt in explicitly."
                    )
                h_gu_w, h_gu_s, h_gu_b = quantize_affine_u32_np(
                    dequantize_mxfp4_np(gu_w_src_u32[hot_orig_ids], gu_s_src_u8[hot_orig_ids]),
                    bits=4,
                    group_size=64,
                )
                h_dn_w, h_dn_s, h_dn_b = quantize_affine_u32_np(
                    dequantize_mxfp4_np(dn_w_src_u32[hot_orig_ids], dn_s_src_u8[hot_orig_ids]),
                    bits=4,
                    group_size=64,
                )
                out[f"{exp}gate_up_proj.hot_weight"] = _to_wire_tuple(h_gu_w)
                out[f"{exp}gate_up_proj.hot_scales"] = _to_wire_tuple(h_gu_s)
                out[f"{exp}gate_up_proj.hot_biases"] = _to_wire_tuple(h_gu_b)
                out[f"{exp}down_proj.hot_weight"] = _to_wire_tuple(h_dn_w)
                out[f"{exp}down_proj.hot_scales"] = _to_wire_tuple(h_dn_s)
                out[f"{exp}down_proj.hot_biases"] = _to_wire_tuple(h_dn_b)
                del h_gu_w, h_gu_s, h_gu_b, h_dn_w, h_dn_s, h_dn_b
            elif hot_format == "xort3_g128":
                if not allow_lossy_hot_repack:
                    raise ValueError(
                        f"Layer {layer_idx}: refusing lossy cascaded hot-expert repack MXFP4 -> xort3_g128 "
                        "(fs-6h8e / fs-bgpy). Use hot_format='mxfp4' (bit-exact zero double-quantization) "
                        "or a dense BF16 source, or pass allow_lossy_hot_repack=True strictly for ablations."
                    )
                assert gu_w_src_u32 is not None and gu_s_src_u8 is not None
                assert dn_w_src_u32 is not None and dn_s_src_u8 is not None
                _pack_hot_xort3(
                    lambda c_ids, is_gu: dequantize_mxfp4_np(
                        (gu_w_src_u32 if is_gu else dn_w_src_u32)[c_ids],
                        (gu_s_src_u8 if is_gu else dn_s_src_u8)[c_ids],
                    ),
                    gu_n_dim,
                    gu_k_dim,
                    dn_n_dim,
                    dn_k_dim,
                )
            else:
                raise ValueError(
                    f"n_hot={n_hot} > 0 requires hot_format in ('mxfp4', 'affine_q4_g64', 'xort3_g128'), got {hot_format!r}"
                )
    else:
        # Dense float source experts
        if layout == "split":
            gw_f32 = get_rt(f"{exp}gate_proj.weight").to_float32()
            uw_f32 = get_rt(f"{exp}up_proj.weight").to_float32()
            gu_src_f32 = np.concatenate([gw_f32, uw_f32], axis=1)
            del gw_f32, uw_f32
        else:
            gu_src_f32 = get_rt(f"{exp}gate_up_proj.weight").to_float32()
        dn_src_f32 = get_rt(f"{exp}down_proj.weight").to_float32()

        gu_n_dim, gu_k_dim = int(gu_src_f32.shape[1]), int(gu_src_f32.shape[2])
        dn_n_dim, dn_k_dim = int(dn_src_f32.shape[1]), int(dn_src_f32.shape[2])

        if n_hot > 0:
            if hot_format == "mxfp4":
                h_gu_w, h_gu_s = quantize_mxfp4_np(np.ascontiguousarray(gu_src_f32[hot_orig_ids], dtype=np.float32))
                h_dn_w, h_dn_s = quantize_mxfp4_np(np.ascontiguousarray(dn_src_f32[hot_orig_ids], dtype=np.float32))
                out[f"{exp}gate_up_proj.hot_weight"] = _to_wire_tuple(h_gu_w)
                out[f"{exp}gate_up_proj.hot_scales"] = _to_wire_tuple(h_gu_s)
                out[f"{exp}down_proj.hot_weight"] = _to_wire_tuple(h_dn_w)
                out[f"{exp}down_proj.hot_scales"] = _to_wire_tuple(h_dn_s)
                del h_gu_w, h_gu_s, h_dn_w, h_dn_s
            elif hot_format == "affine_q4_g64":
                h_gu_w, h_gu_s, h_gu_b = quantize_affine_u32_np(
                    np.ascontiguousarray(gu_src_f32[hot_orig_ids], dtype=np.float32), bits=4, group_size=64
                )
                h_dn_w, h_dn_s, h_dn_b = quantize_affine_u32_np(
                    np.ascontiguousarray(dn_src_f32[hot_orig_ids], dtype=np.float32), bits=4, group_size=64
                )
                out[f"{exp}gate_up_proj.hot_weight"] = _to_wire_tuple(h_gu_w)
                out[f"{exp}gate_up_proj.hot_scales"] = _to_wire_tuple(h_gu_s)
                out[f"{exp}gate_up_proj.hot_biases"] = _to_wire_tuple(h_gu_b)
                out[f"{exp}down_proj.hot_weight"] = _to_wire_tuple(h_dn_w)
                out[f"{exp}down_proj.hot_scales"] = _to_wire_tuple(h_dn_s)
                out[f"{exp}down_proj.hot_biases"] = _to_wire_tuple(h_dn_b)
                del h_gu_w, h_gu_s, h_gu_b, h_dn_w, h_dn_s, h_dn_b
            elif hot_format == "xort3_g128":
                assert gu_src_f32 is not None and dn_src_f32 is not None
                _pack_hot_xort3(
                    lambda c_ids, is_gu: np.ascontiguousarray((gu_src_f32 if is_gu else dn_src_f32)[c_ids], dtype=np.float32),
                    gu_n_dim,
                    gu_k_dim,
                    dn_n_dim,
                    dn_k_dim,
                )
            else:
                raise ValueError(
                    f"n_hot={n_hot} > 0 requires hot_format in ('mxfp4', 'affine_q4_g64', 'xort3_g128'), got {hot_format!r}"
                )

    # Cold experts [n_hot, E) encoded in bounded-RAM chunks -> `xort_g128_v1`
    if e_cold > 0:
        gu_ng = (gu_k_dim + XORT_GROUP_SIZE - 1) // XORT_GROUP_SIZE
        dn_ng = (dn_k_dim + XORT_GROUP_SIZE - 1) // XORT_GROUP_SIZE
        gu_packed = np.empty((e_cold, gu_n_dim, gu_ng * XORT_G128_PACKED_WORDS), dtype=np.dtype("<u4"))
        gu_meta = np.empty((e_cold, gu_n_dim, gu_ng), dtype=np.dtype("<u4"))
        dn_packed = np.empty((e_cold, dn_n_dim, dn_ng * XORT_G128_PACKED_WORDS), dtype=np.dtype("<u4"))
        dn_meta = np.empty((e_cold, dn_n_dim, dn_ng), dtype=np.dtype("<u4"))

        step = max(1, int(expert_chunk))
        for start in range(0, e_cold, step):
            end = min(e_cold, start + step)
            chunk_orig_ids = cold_orig_ids[start:end]

            if src_fmt == "mxfp4":
                assert gu_w_src_u32 is not None and gu_s_src_u8 is not None
                w_gu_c = dequantize_mxfp4_np(gu_w_src_u32[chunk_orig_ids], gu_s_src_u8[chunk_orig_ids])
            else:
                assert gu_src_f32 is not None
                w_gu_c = np.ascontiguousarray(gu_src_f32[chunk_orig_ids], dtype=np.float32)
            hd_gu_c = None
            if h_diag_gu is not None:
                hd_gu_c = h_diag_gu[chunk_orig_ids] if h_diag_gu.ndim == 2 else h_diag_gu
            gp, gm = _quantize_xort_chunk_np(
                w_gu_c,
                h_diag=hd_gu_c,
                L=xort_L,
                n_alpha=n_alpha,
                eden_beta=eden_beta,
                force_cpu=force_cpu,
            )
            gu_packed[start:end] = gp
            gu_meta[start:end] = gm
            del w_gu_c, gp, gm

            if src_fmt == "mxfp4":
                assert dn_w_src_u32 is not None and dn_s_src_u8 is not None
                w_dn_c = dequantize_mxfp4_np(dn_w_src_u32[chunk_orig_ids], dn_s_src_u8[chunk_orig_ids])
            else:
                assert dn_src_f32 is not None
                w_dn_c = np.ascontiguousarray(dn_src_f32[chunk_orig_ids], dtype=np.float32)
            hd_dn_c = None
            if h_diag_dn is not None:
                hd_dn_c = h_diag_dn[chunk_orig_ids] if h_diag_dn.ndim == 2 else h_diag_dn
            dp, dm = _quantize_xort_chunk_np(
                w_dn_c,
                h_diag=hd_dn_c,
                L=xort_L,
                n_alpha=n_alpha,
                eden_beta=eden_beta,
                force_cpu=force_cpu,
            )
            dn_packed[start:end] = dp
            dn_meta[start:end] = dm
            del w_dn_c, dp, dm

        # Release source expert arrays BEFORE `.tobytes()` serializes wire payloads (keeps peak RSS < 6 GiB on 120B).
        gu_w_src_u32 = gu_s_src_u8 = dn_w_src_u32 = dn_s_src_u8 = None
        gu_src_f32 = dn_src_f32 = None

        out[f"{exp}gate_up_proj.xort_packed"] = ("U32", tuple(int(d) for d in gu_packed.shape), gu_packed.tobytes(order="C"))
        del gu_packed
        out[f"{exp}gate_up_proj.xort_meta"] = ("U32", tuple(int(d) for d in gu_meta.shape), gu_meta.tobytes(order="C"))
        del gu_meta
        out[f"{exp}down_proj.xort_packed"] = ("U32", tuple(int(d) for d in dn_packed.shape), dn_packed.tobytes(order="C"))
        del dn_packed
        out[f"{exp}down_proj.xort_meta"] = ("U32", tuple(int(d) for d in dn_meta.shape), dn_meta.tobytes(order="C"))
        del dn_meta
    else:
        gu_w_src_u32 = gu_s_src_u8 = dn_w_src_u32 = dn_s_src_u8 = None
        gu_src_f32 = dn_src_f32 = None

    # Copy any unhandled residual layer tensors verbatim
    for k in sorted(keys):
        if k in handled:
            continue
        out[k] = _to_wire_tuple(get_rt(k))

    repack_info: dict[str, Any] = {
        "src_expert_format": src_fmt,
        "hot_affine_q4_cascaded": bool(src_fmt == "mxfp4" and n_hot > 0 and hot_format == "affine_q4_g64"),
        "hot_xort3_cascaded": bool(src_fmt == "mxfp4" and n_hot > 0 and hot_format == "xort3_g128"),
        "cold_xort_cascaded": bool(src_fmt == "mxfp4" and e_cold > 0),
    }
    return out, router_max_diff, hot_mxfp4_exact, repack_info


# ---------------------------------------------------------------------------
# 5. Main Resumable / Streaming Packager Entrypoint
# ---------------------------------------------------------------------------


def _build_pack_options(
    *,
    preset: str,
    xort_L: int,
    n_alpha: int,
    eden_beta: float,
    hot_format: str,
    n_hot_per_layer: list[int],
    embed_quant: str,
    lm_head_quant: str,
    attn_quant: str,
    allow_quantized_router: bool,
    allow_lossy_hot_repack: bool,
    perms_sha256: str,
    h_diag_sha256: str | None,
) -> dict[str, Any]:
    return {
        "preset": str(preset),
        "xort_L": int(xort_L),
        "n_alpha": int(n_alpha),
        "eden_beta": float(eden_beta),
        "hot_format": str(hot_format),
        "n_hot_per_layer": [int(x) for x in n_hot_per_layer],
        "embed_quant": str(embed_quant),
        "lm_head_quant": str(lm_head_quant),
        "attn_quant": str(attn_quant),
        "allow_quantized_router": bool(allow_quantized_router),
        "allow_lossy_hot_repack": bool(allow_lossy_hot_repack),
        "perms_sha256": str(perms_sha256),
        "h_diag_sha256": h_diag_sha256,
    }


def _write_json_atomic(path: Path, payload_obj: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    text = json.dumps(payload_obj, indent=2) + "\n"
    try:
        with tmp.open("w", encoding="utf-8") as fp:
            fp.write(text)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
    return path


def _extract_layer_h_diag(
    h_diag_map: Mapping[str, np.ndarray] | None,
    layer_idx: int,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    if not h_diag_map:
        return None, None
    gu_candidates = (
        f"layers.{layer_idx}.mlp.experts.gate_up_proj",
        f"model.layers.{layer_idx}.mlp.experts.gate_up_proj",
        f"L{layer_idx}_gu",
        f"l{layer_idx}_gu",
    )
    dn_candidates = (
        f"layers.{layer_idx}.mlp.experts.down_proj",
        f"model.layers.{layer_idx}.mlp.experts.down_proj",
        f"L{layer_idx}_dn",
        f"l{layer_idx}_dn",
    )
    gu = next((h_diag_map[k] for k in gu_candidates if k in h_diag_map), None)
    dn = next((h_diag_map[k] for k in dn_candidates if k in h_diag_map), None)
    return gu, dn


def pack_gpt_oss_checkpoint(
    source: str | Path,
    output_dir: str | Path,
    *,
    preset: str = DEFAULT_PRESET,
    xort_L: int = DEFAULT_XORT_L,
    n_alpha: int = DEFAULT_XORT_N_ALPHA,
    eden_beta: float = DEFAULT_EDEN_BETA,
    n_hot: int | Sequence[int] = 0,
    hot_format: str | None = None,
    embed_quant: str = "bf16",
    lm_head_quant: str = "bf16",
    attn_quant: str = "bf16",
    allow_quantized_router: bool = False,
    allow_lossy_hot_repack: bool = False,
    stream_hf_shards: bool = False,
    revision: str = "main",
    base_url: str | None = None,
    url_map: Mapping[str, str] | None = None,
    hf_token: str | None = None,
    temp_parent: str | Path | None = None,
    resume: bool = False,
    calibration: Mapping[str, Any] | None = None,
    h_diag_npz: str | Path | None = None,
    hessian_map: Mapping[str, np.ndarray] | None = None,
    ldlq_direction: str | None = None,
    expert_chunk: int = DEFAULT_EXPERT_ENCODE_CHUNK,
    force_cpu: bool = False,
    on_layer_done: Callable[[int, PackShardRecord], None] | None = None,
) -> PackGptOssReport:
    """Pack a local or streamed HF `gpt-oss` checkpoint into an `oMX-XORT` / `uniform-xort` directory."""
    if preset not in VALID_PRESETS:
        raise ValueError(f"Unsupported preset={preset!r}; expected one of {VALID_PRESETS}")
    if xort_L not in XORT_VALID_DEPTHS:
        raise ValueError(f"Unsupported xort_L={xort_L}; expected one of {XORT_VALID_DEPTHS}")
    if not math.isfinite(float(eden_beta)) or float(eden_beta) < 0.0:
        raise ValueError(f"eden_beta must be finite and >= 0.0, got {eden_beta}")
    if embed_quant not in VALID_EMBED_HEAD_QUANTS:
        raise ValueError(f"Unsupported embed_quant={embed_quant!r}; expected one of {VALID_EMBED_HEAD_QUANTS}")
    if lm_head_quant not in VALID_EMBED_HEAD_QUANTS:
        raise ValueError(f"Unsupported lm_head_quant={lm_head_quant!r}; expected one of {VALID_EMBED_HEAD_QUANTS}")
    if attn_quant not in VALID_ATTN_QUANTS:
        raise ValueError(f"Unsupported attn_quant={attn_quant!r}; expected one of {VALID_ATTN_QUANTS}")

    if preset == "uniform-xort":
        eff_hot_format = normalize_hot_format("none" if hot_format is None else hot_format)
        if eff_hot_format != "none":
            raise ValueError(
                f"preset='uniform-xort' requires hot_format='none', got {hot_format!r}"
            )
    else:
        eff_hot_format = normalize_hot_format("mxfp4" if hot_format is None else hot_format)

    def _check_xort3_ldlq_hot_format(fmt: str) -> None:
        if (hessian_map is not None or ldlq_direction is not None) and fmt != "xort3_g128":
            raise ValueError(
                "hessian_map and ldlq_direction are only supported when hot_format='xort3_g128' "
                f"with at least one hot expert, got hot_format={fmt!r}"
            )

    _check_xort3_ldlq_hot_format(eff_hot_format)
    if preset == "omx-xort" and (hessian_map is not None or ldlq_direction is not None):
        if isinstance(n_hot, (int, np.integer)) and not isinstance(n_hot, bool):
            all_zero_hot = int(n_hot) == 0
        elif isinstance(n_hot, Sequence) and not isinstance(n_hot, (str, bytes)):
            all_zero_hot = bool(n_hot) and all(
                isinstance(x, (int, np.integer)) and not isinstance(x, bool) and int(x) == 0
                for x in n_hot
            )
        else:
            all_zero_hot = False
        if all_zero_hot:
            _check_xort3_ldlq_hot_format("none")

    eff_ldlq_dir: str | None = None
    if ldlq_direction is not None:
        from fast_shared.xort3_metal import _validate_ldlq_direction  # noqa: PLC0415

        eff_ldlq_dir = _validate_ldlq_direction(ldlq_direction)

    hessian_sha256: str | None = None
    if hessian_map:
        import struct  # noqa: PLC0415

        h_hash = hashlib.sha256()
        for hk in sorted(hessian_map, key=str):
            raw_val = hessian_map[hk]
            if raw_val is None:
                raise ValueError(f"hessian_map[{hk!r}] must not be None")
            h_arr = np.ascontiguousarray(raw_val)
            if h_arr.dtype.hasobject or not np.issubdtype(h_arr.dtype, np.floating):
                raise ValueError(
                    f"hessian_map[{hk!r}] must be a floating-point array, got dtype {h_arr.dtype}"
                )
            kb = str(hk).encode("utf-8")
            db = h_arr.dtype.str.encode("ascii")
            sb = repr(tuple(int(d) for d in h_arr.shape)).encode("ascii")
            h_hash.update(struct.pack("<QQQ", len(kb), len(db), len(sb)))
            h_hash.update(kb)
            h_hash.update(db)
            h_hash.update(sb)
            if h_arr.nbytes:
                h_hash.update(memoryview(h_arr).cast("B"))
        hessian_sha256 = h_hash.hexdigest()

    odir = Path(output_dir).expanduser().resolve()
    if not resume:
        odir.mkdir(parents=True, exist_ok=True)

    # Optional diagonal Hessian / curvature map for XORT encoding
    h_diag_map: dict[str, np.ndarray] | None = None
    h_diag_sha256: str | None = None
    if h_diag_npz is not None:
        hp = Path(h_diag_npz).expanduser().resolve()
        h_diag_sha256 = hashlib.sha256(hp.read_bytes()).hexdigest()
        with np.load(hp) as zf:
            h_diag_map = {str(k): np.asarray(zf[k]) for k in zf.files}

    # Acquire source config + weight_map (local directory vs DirectHttpShardStreamer)
    streamer: DirectHttpShardStreamer | None = None
    source_dir: Path | None = None
    source_id_str = str(source)
    streamed_shards = 0
    streamed_down = 0
    streamed_unlinked = 0
    extra_telemetry: dict[str, Any] = {}

    try:
        if stream_hf_shards:
            streamer = DirectHttpShardStreamer(
                repo_id=None if (base_url or url_map) else source_id_str,
                revision=revision,
                base_url=base_url,
                url_map=url_map,
                token=hf_token,
                temp_parent=temp_parent,
            )
            cfg_bytes = streamer.fetch_bytes("config.json")
            raw_config = json.loads(cfg_bytes.decode("utf-8"))
            try:
                idx_obj = streamer.fetch_json("model.safetensors.index.json")
                weight_map = {str(k): str(v) for k, v in idx_obj["weight_map"].items()}
            except urllib.error.HTTPError as exc:
                if exc.code != 404:
                    raise
                # Single-shard remote checkpoint fallback (`model.safetensors`)
                weight_map = {}
        else:
            source_dir = Path(source).expanduser().resolve()
            cfg_path = source_dir / "config.json"
            if not cfg_path.is_file():
                raise FileNotFoundError(f"Missing config.json in source={source_dir}")
            cfg_bytes = cfg_path.read_bytes()
            raw_config = json.loads(cfg_bytes.decode("utf-8"))

        config_sha256 = hashlib.sha256(cfg_bytes).hexdigest()
        num_layers = int(raw_config.get("num_hidden_layers", 24))
        num_experts = int(raw_config.get("num_local_experts", 32))
        top_k = int(raw_config.get("num_experts_per_tok", 4))

        n_hot_per_layer, perms_new_to_old = _resolve_layer_permutations(
            num_layers=num_layers,
            num_experts=num_experts,
            preset=preset,
            n_hot=n_hot,
            calibration=calibration,
        )
        if preset == "omx-xort" and all(nh == 0 for nh in n_hot_per_layer):
            eff_hot_format = "none"
        _check_xort3_ldlq_hot_format(eff_hot_format)

        perms_sha256 = hashlib.sha256(
            json.dumps(perms_new_to_old, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

        pack_options = _build_pack_options(
            preset=preset,
            xort_L=xort_L,
            n_alpha=n_alpha,
            eden_beta=float(eden_beta),
            hot_format=eff_hot_format,
            n_hot_per_layer=n_hot_per_layer,
            embed_quant=embed_quant,
            lm_head_quant=lm_head_quant,
            attn_quant=attn_quant,
            allow_quantized_router=allow_quantized_router,
            allow_lossy_hot_repack=allow_lossy_hot_repack,
            perms_sha256=perms_sha256,
            h_diag_sha256=h_diag_sha256,
        )
        if hessian_sha256 is not None:
            pack_options["hessian_sha256"] = hessian_sha256
        if eff_ldlq_dir is not None:
            pack_options["ldlq_direction"] = eff_ldlq_dir

        # Resume validation BEFORE mutating `odir` (fail closed on ANY option/source/preset/hash mismatch!)
        if resume:
            manifest = load_and_validate_pack_manifest_for_resume(
                odir,
                expected_preset=preset,
                expected_source_repo=source_id_str,
                expected_source_revision=revision,
                expected_config_sha256=config_sha256,
                expected_num_layers=num_layers,
                expected_pack_options=pack_options,
            )
            layers_resumed = sorted(manifest.completed_layers.keys())
        else:
            manifest = PackManifest(
                schema_version=PACK_MANIFEST_SCHEMA_VERSION,
                preset=preset,
                source_repo=source_id_str,
                source_revision=revision,
                config_sha256=config_sha256,
                num_layers=num_layers,
                pack_options=pack_options,
            )
            save_pack_manifest_atomic(odir, manifest)
            layers_resumed = []

        # Copy optional tokenizer/chat aux files only AFTER resume validation succeeds (never mutates odir on failed resume)
        if stream_hf_shards:
            assert streamer is not None
            for aux_name in _OPTIONAL_AUX_FILES:
                dst_aux = odir / aux_name
                if dst_aux.exists():
                    continue
                try:
                    data = streamer.fetch_bytes(aux_name)
                    dst_aux.write_bytes(data)
                except urllib.error.HTTPError as exc:
                    if exc.code == 404:
                        continue
                    raise
        else:
            assert source_dir is not None
            for aux_name in _OPTIONAL_AUX_FILES:
                src_aux = source_dir / aux_name
                dst_aux = odir / aux_name
                if src_aux.is_file() and not dst_aux.exists():
                    shutil.copy2(src_aux, dst_aux)

        layers_packed_this_run: list[int] = []
        max_router_perm_diff = 0.0
        hot_mxfp4_exact_layers = 0
        hot_affine_q4_cascaded_layers = 0
        hot_xort3_cascaded_layers = 0
        cold_xort_cascaded_layers = 0
        src_expert_formats: set[str] = set()

        shard_metadata = {
            "format": "omx_xort_v1",
            "preset": preset,
            "xort_L": str(xort_L),
            "eden_beta": f"{float(eden_beta):.6g}",
            "hot_format": eff_hot_format,
        }

        def _commit_non_layer(
            keys_set: set[str],
            get_rt: Callable[[str], RawTensor],
        ) -> None:
            if "non_layer" in manifest.completed_aux:
                return
            out_t = _pack_non_layer_bucket(
                keys=keys_set,
                get_rt=get_rt,
                embed_quant=embed_quant,
                lm_head_quant=lm_head_quant,
            )
            sname = "model-nonlayer.safetensors"
            fbytes, sha = write_safetensors_raw_atomic(odir / sname, out_t, metadata=shard_metadata)
            payload_bytes = sum(len(v[2]) for v in out_t.values())
            manifest.completed_aux["non_layer"] = PackShardRecord(
                shard_file=sname,
                byte_size=fbytes,
                sha256=sha,
                tensor_keys=sorted(out_t.keys()),
                tensor_payload_bytes=payload_bytes,
            )
            save_pack_manifest_atomic(odir, manifest)

        def _commit_layer(
            li: int,
            keys_set: set[str],
            get_rt: Callable[[str], RawTensor],
        ) -> None:
            nonlocal max_router_perm_diff, hot_mxfp4_exact_layers
            nonlocal hot_affine_q4_cascaded_layers, hot_xort3_cascaded_layers, cold_xort_cascaded_layers
            if li in manifest.completed_layers:
                return
            hd_gu, hd_dn = _extract_layer_h_diag(h_diag_map, li)
            h_gu, h_dn = _extract_layer_h_diag(hessian_map, li)
            out_t, r_diff, mxfp4_exact, repack_info = _pack_single_layer_bucket(
                layer_idx=li,
                keys=keys_set,
                get_rt=get_rt,
                num_experts=num_experts,
                top_k=top_k,
                n_hot=n_hot_per_layer[li],
                hot_format=eff_hot_format,
                perm_new_to_old=perms_new_to_old[li],
                xort_L=xort_L,
                n_alpha=n_alpha,
                eden_beta=float(eden_beta),
                attn_quant=attn_quant,
                allow_quantized_router=allow_quantized_router,
                expert_chunk=expert_chunk,
                h_diag_gu=hd_gu,
                h_diag_dn=hd_dn,
                hessian_gu=h_gu,
                hessian_dn=h_dn,
                ldlq_direction=eff_ldlq_dir,
                force_cpu=force_cpu,
                allow_lossy_hot_repack=allow_lossy_hot_repack,
            )
            max_router_perm_diff = max(max_router_perm_diff, r_diff)
            if mxfp4_exact:
                hot_mxfp4_exact_layers += 1
            src_expert_formats.add(str(repack_info["src_expert_format"]))
            if repack_info["hot_affine_q4_cascaded"]:
                hot_affine_q4_cascaded_layers += 1
            if repack_info.get("hot_xort3_cascaded"):
                hot_xort3_cascaded_layers += 1
            if repack_info["cold_xort_cascaded"]:
                cold_xort_cascaded_layers += 1

            sname = f"model-layer-{li:05d}.safetensors"
            fbytes, sha = write_safetensors_raw_atomic(odir / sname, out_t, metadata=shard_metadata)
            payload_bytes = sum(len(v[2]) for v in out_t.values())
            rec = PackShardRecord(
                shard_file=sname,
                byte_size=fbytes,
                sha256=sha,
                tensor_keys=sorted(out_t.keys()),
                tensor_payload_bytes=payload_bytes,
            )
            manifest.completed_layers[li] = rec
            save_pack_manifest_atomic(odir, manifest)
            layers_packed_this_run.append(li)
            del out_t
            gc.collect()
            if on_layer_done is not None:
                on_layer_done(li, rec)

        if not stream_hf_shards:
            assert source_dir is not None
            locations, _meta = scan_checkpoint_tensors(source_dir)
            non_layer_keys: set[str] = set()
            layer_keys: dict[int, set[str]] = defaultdict(set)
            for k in locations:
                bkind, bi = _bucket_for_key(k)
                if bkind == "layer" and bi is not None:
                    layer_keys[bi].add(k)
                else:
                    non_layer_keys.add(k)

            if non_layer_keys and "non_layer" not in manifest.completed_aux:
                _commit_non_layer(
                    non_layer_keys,
                    lambda k: read_tensor_np(locations[k]),
                )

            for li in range(num_layers):
                if li in manifest.completed_layers:
                    continue
                if li not in layer_keys:
                    raise ValueError(f"Source checkpoint missing tensors for layer {li}")
                _commit_layer(
                    li,
                    layer_keys[li],
                    lambda k: read_tensor_np(locations[k]),
                )
        else:
            assert streamer is not None
            if not weight_map:
                # Single remote shard (`model.safetensors`)
                with streamer.stream_shard("model.safetensors") as sp:
                    locs, _ = scan_safetensors_file(sp)
                    non_layer_keys = set()
                    layer_keys = defaultdict(set)
                    for k in locs:
                        bkind, bi = _bucket_for_key(k)
                        if bkind == "layer" and bi is not None:
                            layer_keys[bi].add(k)
                        else:
                            non_layer_keys.add(k)
                    if non_layer_keys and "non_layer" not in manifest.completed_aux:
                        _commit_non_layer(non_layer_keys, lambda k: read_tensor_np(locs[k]))
                    for li in range(num_layers):
                        if li in manifest.completed_layers:
                            continue
                        if li not in layer_keys:
                            raise ValueError(f"Remote shard missing tensors for layer {li}")
                        _commit_layer(li, layer_keys[li], lambda k: read_tensor_np(locs[k]))
            else:
                # Multi-shard streaming: sort shard filenames strictly (`model-00001..model-00013`)
                # instead of `weight_map` encounter order so lexicographical index keys (`layers.10..19`)
                # never pin multiple cross-shard layers in `staged_tensors`!
                seen_s: set[str] = set()
                bucket_keys: dict[tuple[str, int | None], set[str]] = defaultdict(set)
                bucket_shards: dict[tuple[str, int | None], set[str]] = defaultdict(set)
                shard_buckets: dict[str, set[tuple[str, int | None]]] = defaultdict(set)

                for k, sname in weight_map.items():
                    seen_s.add(sname)
                    b = _bucket_for_key(k)
                    bucket_keys[b].add(k)
                    bucket_shards[b].add(sname)
                    shard_buckets[sname].add(b)
                shard_order = sorted(seen_s)

                def _bucket_already_done(b: tuple[str, int | None]) -> bool:
                    if b[0] == "non_layer":
                        return "non_layer" in manifest.completed_aux
                    assert b[1] is not None
                    return b[1] in manifest.completed_layers

                # Ephemeral staging strictly for buckets that span >1 shard
                staged_tensors: dict[tuple[str, int | None], dict[str, RawTensor]] = defaultdict(dict)
                remaining_shards: dict[tuple[str, int | None], set[str]] = {
                    b: set(ss) for b, ss in bucket_shards.items()
                }
                max_staged_buckets = 0

                for sname in shard_order:
                    needed_buckets = [b for b in shard_buckets[sname] if not _bucket_already_done(b)]
                    if not needed_buckets:
                        continue
                    with streamer.stream_shard(sname) as sp:
                        locs, _ = scan_safetensors_file(sp)
                        for b in sorted(needed_buckets, key=lambda x: (0 if x[0] == "non_layer" else 1, x[1] or -1)):
                            remaining_shards[b].discard(sname)
                            if not remaining_shards[b]:
                                # Final shard for bucket `b`: pack immediately reading remaining keys from `sp`!
                                st_map = staged_tensors.pop(b, {})

                                def _get_rt(k: str, _st: dict[str, RawTensor] = st_map, _locs: dict[str, TensorLocation] = locs) -> RawTensor:
                                    return _read_tensor_from_bucket(k, staged=_st, locs=_locs)

                                if b[0] == "non_layer":
                                    _commit_non_layer(bucket_keys[b], _get_rt)
                                else:
                                    assert b[1] is not None
                                    _commit_layer(b[1], bucket_keys[b], _get_rt)
                                st_map.clear()
                                del st_map
                                gc.collect()
                            else:
                                # Boundary bucket spans a later shard: stage ONLY this bucket's keys from `sp`
                                for k in bucket_keys[b]:
                                    if k in locs:
                                        staged_tensors[b][k] = read_tensor_np(locs[k])
                                max_staged_buckets = max(max_staged_buckets, len(staged_tensors))

                extra_telemetry["shard_order"] = list(shard_order)
                extra_telemetry["max_staged_buckets"] = int(max_staged_buckets)

            streamed_shards = streamer.files_streamed
            streamed_down = streamer.total_bytes_downloaded
            streamed_unlinked = streamer.total_bytes_unlinked

        # Verify all layers are present before finalizing index + config.json
        missing_layers = [li for li in range(num_layers) if li not in manifest.completed_layers]
        if missing_layers:
            raise ValueError(f"Incomplete pack: missing layers {missing_layers}")

        # Build final `model.safetensors.index.json` across non-layer + all layer shards
        weight_map_out: dict[str, str] = {}
        output_shards: list[str] = []
        total_payload_bytes = 0

        if "non_layer" in manifest.completed_aux:
            aux_rec = manifest.completed_aux["non_layer"]
            output_shards.append(aux_rec.shard_file)
            total_payload_bytes += int(aux_rec.tensor_payload_bytes)
            for k in aux_rec.tensor_keys:
                weight_map_out[k] = aux_rec.shard_file

        for li in range(num_layers):
            rec = manifest.completed_layers[li]
            output_shards.append(rec.shard_file)
            total_payload_bytes += int(rec.tensor_payload_bytes)
            for k in rec.tensor_keys:
                weight_map_out[k] = rec.shard_file

        write_safetensors_index(odir, weight_map_out, total_bytes=total_payload_bytes)

        # Stamp cascaded-repack warning & collinearity telemetry (fs-bgpy / Paper 10 Thm 7(i))
        transitions: list[str] = []
        if hot_affine_q4_cascaded_layers > 0:
            transitions.append("mxfp4->affine_q4_g64")
        if hot_xort3_cascaded_layers > 0:
            transitions.append("mxfp4->xort3_g128_v1")
        if cold_xort_cascaded_layers > 0:
            transitions.append("mxfp4->xort_g128_v1")
        is_cascaded_repack = bool(transitions)
        shared_e2m1_palette = cold_xort_cascaded_layers > 0
        collinearity_risk = (
            "critical"
            if hot_affine_q4_cascaded_layers > 0
            else ("high" if (cold_xort_cascaded_layers > 0 or hot_xort3_cascaded_layers > 0) else "none")
        )
        cascaded_warning: str | None = None
        if is_cascaded_repack:
            parts: list[str] = []
            if hot_affine_q4_cascaded_layers > 0:
                parts.append(
                    f"MXFP4->affine_q4_g64 on {hot_affine_q4_cascaded_layers} layer(s) "
                    "(+161%-164% excess MSE / -4.22 dB and +0.25 bpw bloat)"
                )
            if hot_xort3_cascaded_layers > 0:
                parts.append(
                    f"MXFP4->xort3_g128_v1 on {hot_xort3_cascaded_layers} layer(s) "
                    "(cascaded lossy hot-expert repack; do not use for quality claims)"
                )
            if cold_xort_cascaded_layers > 0:
                parts.append(
                    f"MXFP4->xort_g128_v1 on {cold_xort_cascaded_layers} layer(s) "
                    "(shared E2M1/PAL16_FP4 palette positive collinearity rho_H~+0.108, +11.7% excess H-MSE)"
                )
            cascaded_warning = (
                "Cascaded lossy repack detected ("
                + "; ".join(parts)
                + "; Paper 10 Thm 7(i)). Prefer a dense BF16 source checkpoint when available."
            )
            warnings.warn(cascaded_warning, UserWarning, stacklevel=2)

        cascaded_repack_meta: dict[str, Any] = {
            "is_cascaded_repack": is_cascaded_repack,
            "source_expert_format": (
                sorted(src_expert_formats)[0]
                if len(src_expert_formats) == 1
                else ("mixed" if len(src_expert_formats) > 1 else "unknown")
            ),
            "transitions": transitions,
            "cold_xort_cascaded_layers": int(cold_xort_cascaded_layers),
            "hot_affine_q4_cascaded_layers": int(hot_affine_q4_cascaded_layers),
            "hot_xort3_cascaded_layers": int(hot_xort3_cascaded_layers),
            "hot_mxfp4_preserved_bit_exact_layers": int(hot_mxfp4_exact_layers),
            "allow_lossy_hot_repack": bool(allow_lossy_hot_repack),
            "collinearity_check": {
                "shared_e2m1_palette": bool(shared_e2m1_palette),
                "expected_rho_h_sign": (
                    "positive"
                    if shared_e2m1_palette
                    else ("negative_or_mixed" if hot_affine_q4_cascaded_layers > 0 else "none")
                ),
                "reference_rho_h": 0.1082 if shared_e2m1_palette else 0.0,
                "collinearity_risk": collinearity_risk,
            },
            "warning": cascaded_warning,
        }
        extra_telemetry["cascaded_repack"] = cascaded_repack_meta

        # Write updated `config.json` atomically, stripping stale source quantization metadata
        out_cfg = dict(raw_config)
        out_cfg.pop("quantization", None)
        out_cfg.pop("quantization_config", None)
        out_cfg["omx_xort"] = {
            "format": "omx_xort_v1",
            "preset": preset,
            "xort_L": int(xort_L),
            "eden_beta": float(eden_beta),
            "xort_group_size": XORT_GROUP_SIZE,
            "hot_format": eff_hot_format,
            "n_hot_per_layer": [int(x) for x in n_hot_per_layer],
            "gu_layout": "split",
            "act": "clamped_swiglu",
            "router_dtype": "bf16",
            "embed_quant": embed_quant,
            "lm_head_quant": lm_head_quant,
            "attn_quant": attn_quant,
            "source_repo": source_id_str,
            "source_revision": revision,
            "perm_new_to_old": perms_new_to_old if any(nh > 0 for nh in n_hot_per_layer) else None,
            "cascaded_repack": cascaded_repack_meta,
        }
        cfg_out_path = _write_json_atomic(odir / "config.json", out_cfg)

        manifest.finalized = True
        manifest_path = save_pack_manifest_atomic(odir, manifest)

        return PackGptOssReport(
            source=source_id_str,
            output_dir=str(odir),
            preset=preset,
            num_layers=num_layers,
            num_experts=num_experts,
            xort_L=int(xort_L),
            n_alpha=int(n_alpha),
            hot_format=eff_hot_format,
            n_hot_per_layer=list(n_hot_per_layer),
            embed_quant=embed_quant,
            lm_head_quant=lm_head_quant,
            attn_quant=attn_quant,
            output_shards=output_shards,
            output_total_bytes=total_payload_bytes,
            layers_packed_this_run=layers_packed_this_run,
            layers_resumed=layers_resumed,
            streamed_remote_shards=streamed_shards,
            streamed_bytes_downloaded=streamed_down,
            streamed_bytes_unlinked=streamed_unlinked,
            router_max_perm_diff=max_router_perm_diff,
            all_routers_bf16=True,
            manifest_path=str(manifest_path),
            config_path=str(cfg_out_path),
            hot_mxfp4_preserved_bit_exact_layers=hot_mxfp4_exact_layers,
            eden_beta=float(eden_beta),
            cascaded_repack=cascaded_repack_meta,
            extra=extra_telemetry,
        )
    finally:
        if streamer is not None:
            streamer.close()


# ---------------------------------------------------------------------------
# 6. Runtime Loader Bridge Helper (Packed Layer -> `moe_xort_mixed_metal` ABI)
# ---------------------------------------------------------------------------


def extract_packed_layer_moe_spec(
    layer_tensors: Mapping[str, RawTensor],
    omx_cfg: Mapping[str, Any],
    layer_idx: int,
    *,
    prefix: str = "model.",
) -> dict[str, Any]:
    """Extract pure-NumPy `oMX-XORT` MoE arrays for `layer_idx` matching `moe_xort_mixed_metal` ABI."""
    exp = f"{prefix}layers.{layer_idx}.mlp.experts."
    n_hot = int(omx_cfg["n_hot_per_layer"][layer_idx])
    hot_format = str(omx_cfg.get("hot_format", "none"))
    xort_L = int(omx_cfg.get("xort_L", DEFAULT_XORT_L))

    spec: dict[str, Any] = {
        "n_hot": n_hot,
        "hot_format": hot_format,
        "L": xort_L,
        "act": str(omx_cfg.get("act", "clamped_swiglu")),
        "gu_layout": str(omx_cfg.get("gu_layout", "split")),
        "gu_xort_packed": layer_tensors[f"{exp}gate_up_proj.xort_packed"].array if f"{exp}gate_up_proj.xort_packed" in layer_tensors else None,
        "gu_xort_meta": layer_tensors[f"{exp}gate_up_proj.xort_meta"].array if f"{exp}gate_up_proj.xort_meta" in layer_tensors else None,
        "dn_xort_packed": layer_tensors[f"{exp}down_proj.xort_packed"].array if f"{exp}down_proj.xort_packed" in layer_tensors else None,
        "dn_xort_meta": layer_tensors[f"{exp}down_proj.xort_meta"].array if f"{exp}down_proj.xort_meta" in layer_tensors else None,
        "gu_w_hot": layer_tensors[f"{exp}gate_up_proj.hot_weight"].array if f"{exp}gate_up_proj.hot_weight" in layer_tensors else None,
        "gu_s_hot": layer_tensors[f"{exp}gate_up_proj.hot_scales"].array if f"{exp}gate_up_proj.hot_scales" in layer_tensors else None,
        "gu_b_hot": layer_tensors[f"{exp}gate_up_proj.hot_biases"].array if f"{exp}gate_up_proj.hot_biases" in layer_tensors else None,
        "dn_w_hot": layer_tensors[f"{exp}down_proj.hot_weight"].array if f"{exp}down_proj.hot_weight" in layer_tensors else None,
        "dn_s_hot": layer_tensors[f"{exp}down_proj.hot_scales"].array if f"{exp}down_proj.hot_scales" in layer_tensors else None,
        "dn_b_hot": layer_tensors[f"{exp}down_proj.hot_biases"].array if f"{exp}down_proj.hot_biases" in layer_tensors else None,
        "gu_bias": layer_tensors[f"{exp}gate_up_proj.bias"].to_float32() if f"{exp}gate_up_proj.bias" in layer_tensors else None,
        "dn_bias": layer_tensors[f"{exp}down_proj.bias"].to_float32() if f"{exp}down_proj.bias" in layer_tensors else None,
        "router_weight_f32": layer_tensors[f"{prefix}layers.{layer_idx}.mlp.router.weight"].to_float32(),
        "router_bias_f32": (
            layer_tensors[f"{prefix}layers.{layer_idx}.mlp.router.bias"].to_float32()
            if f"{prefix}layers.{layer_idx}.mlp.router.bias" in layer_tensors
            else None
        ),
    }
    return spec


# ---------------------------------------------------------------------------
# 7. CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Pack gpt-oss (20B / 120B) checkpoints into uniform-xort or mixed oMX-XORT format."
    )
    p.add_argument(
        "--source",
        default=DEFAULT_120B_SOURCE_REPO,
        help=f"Local checkpoint directory or HF repo ID (default: {DEFAULT_120B_SOURCE_REPO})",
    )
    p.add_argument("--output", required=True, help="Output directory for packed checkpoint.")
    p.add_argument("--preset", choices=VALID_PRESETS, default=DEFAULT_PRESET)
    p.add_argument("--xort-L", type=int, choices=XORT_VALID_DEPTHS, default=DEFAULT_XORT_L)
    p.add_argument("--n-alpha", type=int, default=DEFAULT_XORT_N_ALPHA)
    p.add_argument(
        "--eden-beta",
        type=float,
        default=DEFAULT_EDEN_BETA,
        help="Capped-SwiGLU EDEN scale recalibration exponent (default: 1.0; 0.0 disables).",
    )
    p.add_argument("--n-hot", type=int, default=0)
    p.add_argument("--hot-format", choices=("none", "mxfp4", "affine_q4_g64", "xort3_g128"), default=None)
    p.add_argument(
        "--allow-lossy-hot-repack",
        action="store_true",
        help="Explicitly allow lossy MXFP4 -> affine_q4_g64 hot-expert double-quantization.",
    )
    p.add_argument("--embed-quant", choices=VALID_EMBED_HEAD_QUANTS, default="bf16")
    p.add_argument("--lm-head-quant", choices=VALID_EMBED_HEAD_QUANTS, default="bf16")
    p.add_argument("--attn-quant", choices=VALID_ATTN_QUANTS, default="bf16")
    p.add_argument("--stream-hf-shards", action="store_true")
    p.add_argument("--revision", default="main")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--calibration-json", default=None)
    p.add_argument("--h-diag-npz", default=None)
    p.add_argument("--expert-chunk", type=int, default=DEFAULT_EXPERT_ENCODE_CHUNK)
    p.add_argument("--allow-quantized-router", action="store_true")
    p.add_argument("--force-cpu", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    cal = None
    if args.calibration_json:
        cal = json.loads(Path(args.calibration_json).read_text(encoding="utf-8"))
    report = pack_gpt_oss_checkpoint(
        args.source,
        args.output,
        preset=args.preset,
        xort_L=args.xort_L,
        n_alpha=args.n_alpha,
        eden_beta=args.eden_beta,
        n_hot=args.n_hot,
        hot_format=args.hot_format,
        allow_lossy_hot_repack=args.allow_lossy_hot_repack,
        embed_quant=args.embed_quant,
        lm_head_quant=args.lm_head_quant,
        attn_quant=args.attn_quant,
        allow_quantized_router=args.allow_quantized_router,
        stream_hf_shards=args.stream_hf_shards,
        revision=args.revision,
        resume=args.resume,
        calibration=cal,
        h_diag_npz=args.h_diag_npz,
        expert_chunk=args.expert_chunk,
        force_cpu=args.force_cpu,
    )
    print(json.dumps(report.to_dict(), indent=2))
    return 0


__all__ = [
    "DEFAULT_120B_SOURCE_REPO",
    "DEFAULT_20B_SOURCE_REPO",
    "DEFAULT_AFFINE_GROUP_SIZE",
    "DEFAULT_AFFINE_ROW_CHUNK",
    "DEFAULT_EDEN_BETA",
    "DEFAULT_EDEN_MIN_COS",
    "DEFAULT_EDEN_ROW_CHUNK",
    "DEFAULT_EXPERT_ENCODE_CHUNK",
    "DEFAULT_PRESET",
    "DEFAULT_XORT_L",
    "DEFAULT_XORT_N_ALPHA",
    "PACK_MANIFEST_FILENAME",
    "PackGptOssReport",
    "VALID_ATTN_QUANTS",
    "VALID_EMBED_HEAD_QUANTS",
    "VALID_PRESETS",
    "apply_eden_scale_recalibration_np",
    "build_arg_parser",
    "dequantize_affine_u32_np",
    "extract_packed_layer_moe_spec",
    "main",
    "pack_gpt_oss_checkpoint",
    "quantize_affine_u32_np",
    "quantize_mxfp4_np",
    "verify_router_permutation_invariance",
]


if __name__ == "__main__":
    raise SystemExit(main())
