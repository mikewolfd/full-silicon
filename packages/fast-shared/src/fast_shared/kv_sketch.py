"""Gather attention directly from live key and value tensors."""

from __future__ import annotations
from collections.abc import Sequence
from functools import lru_cache
import math
import os
from typing import Any, Literal
import mlx.core as mx
import numpy as np


_METAL_ADDRSPACE_HELPERS: str = """
inline const device ulong4* _as_u64x4(const device ulong* p) { return (const device ulong4*)p; }
inline const constant ulong4* _as_u64x4(const constant ulong* p) { return (const constant ulong4*)p; }
inline const device uint4* _as_u32x4(const device uint* p) { return (const device uint4*)p; }
inline const constant uint4* _as_u32x4(const constant uint* p) { return (const constant uint4*)p; }
inline const device half4* _as_f16x4(const device half* p) { return (const device half4*)p; }
inline const constant half4* _as_f16x4(const constant half* p) { return (const constant half4*)p; }
inline const device float2* _as_f32x2(const device float* p) { return (const device float2*)p; }
inline const constant float2* _as_f32x2(const constant float* p) { return (const constant float2*)p; }
inline const device float4* _as_f32x4(const device float* p) { return (const device float4*)p; }
inline const constant float4* _as_f32x4(const constant float* p) { return (const constant float4*)p; }
inline const device bfloat4* _as_bf4(const device bfloat* p) { return (const device bfloat4*)p; }
inline const constant bfloat4* _as_bf4(const constant bfloat* p) { return (const constant bfloat4*)p; }
inline const device vec<int8_t, 4>* _as_i8x4(const device int8_t* p) { return (const device vec<int8_t, 4>*)p; }
inline const constant vec<int8_t, 4>* _as_i8x4(const constant int8_t* p) { return (const constant vec<int8_t, 4>*)p; }
"""


def _reject_bool_scalar(value: Any, *, name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer, got bool ({value!r})")
    if isinstance(value, mx.array):
        if value.dtype == mx.bool_:
            raise TypeError(f"{name} must be an integer, got mx.bool_")
        if not mx.issubdtype(value.dtype, mx.integer):
            raise TypeError(f"{name} must be an integer, got {value.dtype}")
        if value.size != 1:
            raise ValueError(f"{name} must be a scalar integer, got shape {tuple(value.shape)}")
        mx.eval(value)  # guard: allow-eval
        return int(value.item())
    if isinstance(value, (int, np.integer)):
        return int(value)
    raise TypeError(f"{name} must be an integer, got {type(value).__name__}")


def _validate_slot(slot: Any, batch_size: int, *, name: str = "slot") -> int:
    s = _reject_bool_scalar(slot, name=name)
    if s < 0 or s >= int(batch_size):
        raise IndexError(f"{name}={s} out of bounds for batch_size={batch_size}")
    return s


def _validate_slot_idx(
    slot_idx: Any,
    b_act: int,
    batch_size: int,
    *,
    allow_duplicates: bool,
    name: str = "slot_idx",
) -> list[int]:
    if slot_idx is None:
        if b_act > int(batch_size):
            raise IndexError(f"Default {name} range(0..{b_act - 1}) out of bounds for batch_size={batch_size}")
        return list(range(b_act))
    if isinstance(slot_idx, mx.array):
        if slot_idx.dtype == mx.bool_ or not mx.issubdtype(slot_idx.dtype, mx.integer):
            raise TypeError(f"{name} must contain integers, got {slot_idx.dtype}")
        mx.eval(slot_idx)  # guard: allow-eval
        raw_list = np.asarray(slot_idx).reshape(-1).tolist()
    elif isinstance(slot_idx, np.ndarray):
        if slot_idx.dtype == np.bool_ or not np.issubdtype(slot_idx.dtype, np.integer):
            raise TypeError(f"{name} must contain integers, got numpy dtype {slot_idx.dtype}")
        raw_list = slot_idx.reshape(-1).tolist()
    else:
        raw_list = list(slot_idx)
    if len(raw_list) != b_act:
        raise ValueError(f"{name} length {len(raw_list)} != batch size {b_act}")
    slots = [_validate_slot(item, batch_size, name=name) for item in raw_list]
    if not allow_duplicates and len(set(slots)) != len(slots):
        raise ValueError(f"{name} contains duplicate slots: {slots}")
    return slots


def _validate_batched_survivors(survivors_i32: mx.array, b_act: int, h_kv: int, h_q: int) -> None:
    if survivors_i32.ndim != 3:
        raise ValueError(f"survivors_i32 must be 3D [B_act, H_surv, K], got shape {tuple(survivors_i32.shape)}")
    if int(survivors_i32.shape[0]) != b_act:
        raise ValueError(f"survivors_i32 batch dim {int(survivors_i32.shape[0])} != q batch dim {b_act}")
    h_surv = int(survivors_i32.shape[1])
    if h_surv not in (1, h_kv, h_q):
        raise ValueError(f"survivors_i32 head dim {h_surv} must be in (1, H_kv={h_kv}, H_q={h_q})")


def zero_copy_gather_disabled() -> bool:
    """Explicit rollback kill-switch via `FAST_SILICON_DISABLE_ZERO_COPY_GATHER=1`."""
    return os.environ.get("FAST_SILICON_DISABLE_ZERO_COPY_GATHER", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def can_use_sparse_gather_4d(
    q: mx.array,
    k_4d: mx.array,
    v_4d: mx.array,
    survivors: mx.array,
    *,
    layout: Literal["th", "ht"],
) -> bool:
    """Strict runtime guard before dispatching 4D zero-copy sparse-gather Metal kernel."""
    if zero_copy_gather_disabled():
        return False
    if not mx.metal.is_available() or mx.default_device().type != mx.DeviceType.gpu:
        return False
    if q.dtype != mx.bfloat16 or k_4d.dtype != mx.bfloat16 or v_4d.dtype != mx.bfloat16:
        return False
    if q.ndim != 2 or k_4d.ndim != 4 or v_4d.ndim != 4 or survivors.ndim != 2:
        return False
    head_dim = int(q.shape[1])
    if head_dim not in (128, 256, 512):
        return False
    if int(k_4d.shape[3]) != head_dim or int(v_4d.shape[3]) != head_dim:
        return False
    h_kv = int(k_4d.shape[2]) if layout == "th" else int(k_4d.shape[1])
    h_q = int(q.shape[0])
    if h_kv <= 0 or h_q % h_kv != 0:
        return False
    if int(survivors.shape[0]) not in (1, h_kv, h_q) or int(survivors.shape[1]) <= 0:
        return False
    return True


def can_use_sparse_gather_4d_quant_ht(
    q: mx.array,
    k_q: tuple[mx.array, mx.array, mx.array],
    v_q: tuple[mx.array, mx.array, mx.array],
    survivors: mx.array,
    *,
    bits: int,
    group_size: int = 64,
) -> bool:
    """Strict runtime guard for zero-copy 4D quantized `layout='ht'` sparse-gather FlashDecoding."""
    if zero_copy_gather_disabled():
        return False
    if not mx.metal.is_available() or mx.default_device().type != mx.DeviceType.gpu:
        return False
    if bits not in (4, 8) or int(group_size) != 64:
        return False
    if q.dtype != mx.bfloat16 or q.ndim != 2 or int(q.shape[1]) != 256 or survivors.ndim != 2:
        return False
    if not (isinstance(k_q, (tuple, list)) and isinstance(v_q, (tuple, list)) and len(k_q) == 3 and len(v_q) == 3):
        return False
    kw, ks, kb = k_q
    vw, vs, vb = v_q
    if kw.ndim != 4 or vw.ndim != 4 or ks.ndim != 4 or kb.ndim != 4 or vs.ndim != 4 or vb.ndim != 4:
        return False
    pack_d = 64 if bits == 8 else 32
    if kw.dtype != mx.uint32 or vw.dtype != mx.uint32:
        return False
    if int(kw.shape[3]) != pack_d or int(vw.shape[3]) != pack_d:
        return False
    if int(ks.shape[3]) != 4 or int(kb.shape[3]) != 4 or int(vs.shape[3]) != 4 or int(vb.shape[3]) != 4:
        return False
    h_kv = int(kw.shape[1])
    h_q = int(q.shape[0])
    if h_kv <= 0 or h_q % h_kv != 0:
        return False
    if int(survivors.shape[0]) not in (1, h_kv, h_q) or int(survivors.shape[1]) <= 0:
        return False
    return True


def can_use_sparse_gather_4d_kvi8_th(
    q: mx.array,
    k_i8_4d: mx.array,
    k_s_3d: mx.array,
    v_i8_4d: mx.array,
    v_s_3d: mx.array,
    survivors: mx.array,
) -> bool:
    """Strict runtime guard for zero-copy 4D `fast-gemma4` symmetric `kv_i8` (`D=512`, `TH`) FlashDecoding."""
    if zero_copy_gather_disabled():
        return False
    if not mx.metal.is_available() or mx.default_device().type != mx.DeviceType.gpu:
        return False
    if q.dtype != mx.bfloat16 or q.ndim != 2 or int(q.shape[1]) != 512 or survivors.ndim != 2:
        return False
    if k_i8_4d.dtype != mx.int8 or v_i8_4d.dtype != mx.int8:
        return False
    if k_i8_4d.ndim != 4 or v_i8_4d.ndim != 4 or k_s_3d.ndim != 3 or v_s_3d.ndim != 3:
        return False
    if k_i8_4d.shape != v_i8_4d.shape or k_s_3d.shape != v_s_3d.shape:
        return False
    if int(k_i8_4d.shape[3]) != 512 or k_s_3d.shape != k_i8_4d.shape[:3]:
        return False
    if k_s_3d.dtype not in (mx.float16, mx.bfloat16, mx.float32) or v_s_3d.dtype not in (
        mx.float16,
        mx.bfloat16,
        mx.float32,
    ):
        return False
    h_kv = int(k_i8_4d.shape[2])
    h_q = int(q.shape[0])
    if h_kv <= 0 or h_q % h_kv != 0:
        return False
    if int(survivors.shape[0]) not in (1, h_kv, h_q) or int(survivors.shape[1]) <= 0:
        return False
    return True


def can_use_qsa_zero_copy_block_gather(
    q_4d_or_2d: mx.array,
    k_4d: mx.array,
    v_4d: mx.array,
    blocks: mx.array,
    *,
    ratio: int = 4,
) -> bool:
    """Strict runtime guard for direct QSA block-native 4D zero-copy FlashDecoding."""
    if zero_copy_gather_disabled():
        return False
    if not mx.metal.is_available() or mx.default_device().type != mx.DeviceType.gpu:
        return False
    if q_4d_or_2d.dtype != mx.bfloat16 or k_4d.dtype != mx.bfloat16 or v_4d.dtype != mx.bfloat16:
        return False
    if k_4d.ndim != 4 or v_4d.ndim != 4:
        return False
    head_dim = int(k_4d.shape[3])
    if head_dim != 256 or int(v_4d.shape[3]) != 256 or int(ratio) < 1 or int(ratio) > 16:
        return False
    h_kv = int(k_4d.shape[2])
    h_q = int(q_4d_or_2d.shape[1]) if q_4d_or_2d.ndim == 4 else int(q_4d_or_2d.shape[0])
    if h_kv <= 0 or h_q % h_kv != 0:
        return False
    if blocks.size == 0:
        return False
    return True


def can_use_qsa_zero_copy_block_gather_batched(
    q_4d_or_3d: mx.array,
    k_bank: mx.array | tuple[mx.array, mx.array, mx.array],
    v_bank: mx.array | tuple[mx.array, mx.array, mx.array],
    blocks: mx.array,
    *,
    ratio: int = 4,
    group_size: int = 64,
) -> bool:
    """Runtime guard for batched (`B >= 1`) & quantized (`BF16`/`Q8 g64`/`Q4 g64`) 4D QSA gather."""
    if zero_copy_gather_disabled():
        return False
    if not mx.metal.is_available() or mx.default_device().type != mx.DeviceType.gpu:
        return False
    if q_4d_or_3d.dtype != mx.bfloat16 or int(ratio) < 1 or int(ratio) > 16:
        return False
    if q_4d_or_3d.ndim not in (3, 4) or int(q_4d_or_3d.shape[-1]) != 256:
        return False
    if blocks.size == 0:
        return False
    is_q_k = isinstance(k_bank, (tuple, list))
    is_q_v = isinstance(v_bank, (tuple, list))
    if is_q_k != is_q_v:
        return False
    if is_q_k:
        assert isinstance(k_bank, (tuple, list)) and isinstance(v_bank, (tuple, list))
        if len(k_bank) != 3 or len(v_bank) != 3 or int(group_size) != 64:
            return False
        kw, ks, kb = k_bank
        vw, vs, vb = v_bank
        if kw.ndim != 4 or vw.ndim != 4 or kw.dtype != mx.uint32 or vw.dtype != mx.uint32:
            return False
        if int(kw.shape[3]) not in (32, 64) or kw.shape != vw.shape:
            return False
        if ks.shape != kb.shape or vs.shape != vb.shape or ks.shape != vs.shape or int(ks.shape[3]) != 4:
            return False
        if ks.dtype not in (mx.bfloat16, mx.float16) or vs.dtype not in (mx.bfloat16, mx.float16):
            return False
        h_kv = int(kw.shape[2])
    else:
        assert not isinstance(k_bank, (tuple, list)) and not isinstance(v_bank, (tuple, list))
        if k_bank.ndim != 4 or v_bank.ndim != 4:
            return False
        if k_bank.dtype != mx.bfloat16 or v_bank.dtype != mx.bfloat16:
            return False
        if int(k_bank.shape[3]) != 256 or int(v_bank.shape[3]) != 256:
            return False
        h_kv = int(k_bank.shape[2])
    h_q = int(q_4d_or_3d.shape[1])
    if h_kv <= 0 or h_q % h_kv != 0:
        return False
    return True


@lru_cache(maxsize=16)
def _build_splitk_reduce_kernel(head_dim: int, num_splits: int):
    """Single-launch Metal Split-K reduction replacing 8 MLX ops/layer (`[H_q, D]` bf16)."""
    assert head_dim in (128, 256, 512)
    elems = head_dim // 32
    source = f"""
    constexpr uint NUM_SPLITS = {num_splits}u;
    constexpr uint HEAD_DIM = {head_dim}u;
    constexpr uint ELEMS = {elems}u;
    const uint lane = thread_index_in_simdgroup;
    const uint q_h = threadgroup_position_in_grid.y;
    const uint d0 = lane * ELEMS;

    const size_t base_ml = size_t(q_h) * NUM_SPLITS;
    float m_all = -1e30f;
    #pragma unroll
    for (uint s = 0u; s < NUM_SPLITS; ++s) {{
        if (l_part[base_ml + s] > 0.0f) {{
            m_all = metal::max(m_all, m_part[base_ml + s]);
        }}
    }}

    float w_s[NUM_SPLITS];
    float l_tot = 0.0f;
    #pragma unroll
    for (uint s = 0u; s < NUM_SPLITS; ++s) {{
        float ls = l_part[base_ml + s];
        float ws = (ls > 0.0f) ? metal::exp(m_part[base_ml + s] - m_all) : 0.0f;
        w_s[s] = ws;
        l_tot += ls * ws;
    }}
    float inv_l = (l_tot > 1e-12f) ? (1.0f / l_tot) : 0.0f;

    float acc[ELEMS];
    #pragma unroll
    for (uint i = 0u; i < ELEMS; ++i) acc[i] = 0.0f;
    #pragma unroll
    for (uint s = 0u; s < NUM_SPLITS; ++s) {{
        float ws = w_s[s];
        if (ws == 0.0f) continue;
        const size_t ob = (base_ml + s) * HEAD_DIM + d0;
        #pragma unroll
        for (uint i = 0u; i < ELEMS; ++i) {{
            acc[i] = metal::fma(o_part[ob + i], ws, acc[i]);
        }}
    }}

    const size_t out_b = size_t(q_h) * HEAD_DIM + d0;
    #pragma unroll
    for (uint i = 0u; i < ELEMS; ++i) {{
        out[out_b + i] = bfloat(acc[i] * inv_l);
    }}
    """
    return mx.fast.metal_kernel(
        name=f"fast_shared_splitk_reduce_d{head_dim}_sp{num_splits}",
        input_names=["o_part", "m_part", "l_part"],
        output_names=["out"],
        source=source,
    )


def splitk_reduce_metal(
    o_part: mx.array, m_part: mx.array, l_part: mx.array, *, head_dim: int, num_splits: int
) -> mx.array:
    h_q = int(o_part.shape[0])
    kern = _build_splitk_reduce_kernel(head_dim, num_splits)
    (out,) = kern(
        inputs=[o_part, m_part, l_part],
        output_shapes=[(h_q, head_dim)],
        output_dtypes=[mx.bfloat16],
        grid=(32, h_q, 1),
        threadgroup=(32, 1, 1),
    )
    return out


@lru_cache(maxsize=32)
def _build_sparse_gather_sdpa_4d_kernel(
    head_dim: int,
    gqa_ratio: int,
    layout: Literal["th", "ht"],
    num_splits: int = 4,
):
    """Unified zero-copy 4D Split-K BF16 FlashDecoding Metal kernel (`TH` & `HT`, `D in {128, 256}`)."""
    assert head_dim in (128, 256)
    assert layout in ("th", "ht")
    elems = head_dim // 32
    scale = 1.0 / math.sqrt(float(head_dim))
    if layout == "th":
        addr_code = f"""
        const size_t L_CAP = size_t(K_shape[1]);
        const size_t H_KV = size_t(K_shape[2]);
        const size_t slot_base = size_t(slot_id) * L_CAP * H_KV * {head_dim}u;
        """
        tok_addr = f"slot_base + (size_t(tok_i) * H_KV + size_t(kv_h)) * {head_dim}u + d0"
    else:
        addr_code = f"""
        const size_t H_KV = size_t(K_shape[1]);
        const size_t L_CAP = size_t(K_shape[2]);
        const size_t slot_h_base = (size_t(slot_id) * H_KV + size_t(kv_h)) * L_CAP * {head_dim}u;
        """
        tok_addr = f"slot_h_base + size_t(tok_i) * {head_dim}u + d0"

    source = f"""
    constexpr uint GQA = {gqa_ratio}u;
    constexpr uint NUM_SPLITS = {num_splits}u;
    constexpr uint HEAD_DIM = {head_dim}u;
    constexpr uint ELEMS = {elems}u;
    constexpr float SCALE = {scale:.10f}f;

    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint split_id = threadgroup_position_in_grid.y;
    const uint q_h = threadgroup_position_in_grid.z;
    const uint kv_h = q_h / GQA;
    const uint surv_rows = survivors_shape[0];
    const uint surv_h = (surv_rows == 1u) ? 0u : ((surv_rows == Q_shape[0]) ? q_h : kv_h);
    const uint slot_id = uint(cfg[0]);
    const uint top_k = survivors_shape[1];
    const uint d0 = lane * ELEMS;
{addr_code}

    float q_reg[ELEMS];
    const uint q_base = q_h * HEAD_DIM + d0;
    #pragma unroll
    for (uint i = 0; i < ELEMS; ++i) q_reg[i] = float(Q[q_base + i]);

    const uint chunk = (top_k + NUM_SPLITS - 1u) / NUM_SPLITS;
    const uint j_start = split_id * chunk;
    const uint j_end = min(j_start + chunk, top_k);

    float m_val = -1e30f;
    float l_val = 0.0f;
    float o_reg[ELEMS];
    #pragma unroll
    for (uint i = 0; i < ELEMS; ++i) o_reg[i] = 0.0f;

    const uint surv_base = surv_h * top_k;
    for (uint j = j_start + sg; j < j_end; j += 8u) {{
        const int tok_i = int(survivors[surv_base + j]);
        if (tok_i < 0) continue;
        const size_t tok_base = {tok_addr};

        float psum = 0.0f;
        #pragma unroll
        for (uint i = 0; i < ELEMS; ++i) {{
            psum = metal::fma(q_reg[i], float(K[tok_base + i]), psum);
        }}
        float score = simd_sum(psum) * SCALE;

        float m_new = metal::max(m_val, score);
        float alpha = (l_val > 0.0f) ? metal::exp(m_val - m_new) : 0.0f;
        float p = metal::exp(score - m_new);
        l_val = metal::fma(l_val, alpha, p);
        m_val = m_new;

        #pragma unroll
        for (uint i = 0; i < ELEMS; ++i) {{
            o_reg[i] = metal::fma(o_reg[i], alpha, p * float(V[tok_base + i]));
        }}
    }}

    threadgroup float sh_m[8];
    threadgroup float sh_l[8];
    threadgroup float sh_o[8 * HEAD_DIM];
    if (lane == 0u) {{
        sh_m[sg] = m_val;
        sh_l[sg] = l_val;
    }}
    #pragma unroll
    for (uint i = 0; i < ELEMS; ++i) {{
        sh_o[sg * HEAD_DIM + d0 + i] = o_reg[i];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {{
        float m_all = -1e30f;
        #pragma unroll
        for (uint s = 0; s < 8u; ++s) {{
            if (sh_l[s] > 0.0f) m_all = metal::max(m_all, sh_m[s]);
        }}
        float l_all = 0.0f;
        float w_sg[8];
        #pragma unroll
        for (uint s = 0; s < 8u; ++s) {{
            float w = (sh_l[s] > 0.0f) ? metal::exp(sh_m[s] - m_all) : 0.0f;
            w_sg[s] = w;
            l_all += sh_l[s] * w;
        }}

        const uint out_slot = q_h * NUM_SPLITS + split_id;
        if (lane == 0u) {{
            m_out[out_slot] = m_all;
            l_out[out_slot] = l_all;
        }}
        const uint o_base = out_slot * HEAD_DIM + d0;
        #pragma unroll
        for (uint i = 0; i < ELEMS; ++i) {{
            float acc = 0.0f;
            #pragma unroll
            for (uint s = 0; s < 8u; ++s) {{
                acc = metal::fma(sh_o[s * HEAD_DIM + d0 + i], w_sg[s], acc);
            }}
            o_out[o_base + i] = acc;
        }}
    }}
    """
    return mx.fast.metal_kernel(
        name=f"fast_shared_sparse_gather_4d_{layout}_d{head_dim}_gqa{gqa_ratio}_sp{num_splits}",
        input_names=["Q", "K", "V", "survivors", "cfg"],
        output_names=["o_out", "m_out", "l_out"],
        source=source,
    )


def sparse_gather_sdpa_4d_metal(
    q_bf16: mx.array,
    k_4d_bf16: mx.array,
    v_4d_bf16: mx.array,
    survivors_i32: mx.array,
    *,
    layout: Literal["th", "ht"] = "th",
    slot_id: int = 0,
    slot_ids: mx.array | Sequence[int] | None = None,
    num_splits: int = 4,
    scale: float | None = None,
    k_prefix_bf16: mx.array | None = None,
    v_prefix_bf16: mx.array | None = None,
) -> mx.array:
    """Zero-copy 4D Split-K BF16 FlashDecoding (`[H_q, D]` or batched `[B, H_q, D]`, `D in {128, 256, 512}`)."""
    if (k_prefix_bf16 is None) != (v_prefix_bf16 is None):
        raise ValueError("k_prefix_bf16 and v_prefix_bf16 must either both be provided or both be None.")
    if q_bf16.ndim == 3 or slot_ids is not None or k_prefix_bf16 is not None:
        q3 = q_bf16[None, ...] if q_bf16.ndim == 2 else q_bf16
        s3 = survivors_i32[None, ...] if survivors_i32.ndim == 2 else survivors_i32
        eff_slots = (
            [_reject_bool_scalar(slot_id, name="slot_id")]
            if (slot_ids is None and q_bf16.ndim == 2)
            else slot_ids
        )
        out = sparse_gather_sdpa_4d_batched_metal(
            q3,
            k_4d_bf16,
            v_4d_bf16,
            s3,
            layout=layout,
            slot_ids=eff_slots,
            num_splits=num_splits,
            scale=scale,
            k_prefix_bf16=k_prefix_bf16,
            v_prefix_bf16=v_prefix_bf16,
        )
        return out[0] if q_bf16.ndim == 2 else out
    sid = _validate_slot(slot_id, int(k_4d_bf16.shape[0]), name="slot_id")
    h_q, head_dim = int(q_bf16.shape[0]), int(q_bf16.shape[1])
    if head_dim == 512:
        eff_scale = (1.0 / math.sqrt(512.0)) if scale is None else float(scale)
        return sparse_gather_sdpa_4d_d512_bf16_metal(
            q_bf16,
            k_4d_bf16,
            v_4d_bf16,
            survivors_i32,
            layout=layout,
            slot_id=sid,
            scale=eff_scale,
            num_splits=num_splits,
        )
    h_kv = int(k_4d_bf16.shape[2]) if layout == "th" else int(k_4d_bf16.shape[1])
    gqa = h_q // h_kv
    kern = _build_sparse_gather_sdpa_4d_kernel(head_dim, gqa, layout, num_splits)
    cfg = mx.array([sid], dtype=mx.uint32)
    o_part, m_part, l_part = kern(  # guard: allow-fp32
        inputs=[
            mx.contiguous(q_bf16),
            k_4d_bf16,
            v_4d_bf16,
            mx.contiguous(survivors_i32.astype(mx.int32)),
            cfg,
        ],
        output_shapes=[(h_q, num_splits, head_dim), (h_q, num_splits), (h_q, num_splits)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
        grid=(32, 8 * num_splits, h_q),
        threadgroup=(32, 8, 1),
    )
    return splitk_reduce_metal(o_part, m_part, l_part, head_dim=head_dim, num_splits=num_splits)


@lru_cache(maxsize=32)
def _build_sparse_gather_sdpa_4d_quant_ht_kernel(
    gqa_ratio: int,
    bits: Literal[8, 4],
    num_splits: int = 4,
):

    assert bits in (8, 4)
    scale = 1.0 / math.sqrt(256.0)
    if bits == 8:
        stride_decls = """
    const size_t H_KV  = size_t(Kw_shape[1]);
    const size_t L_CAP = size_t(Kw_shape[2]);
    const uint grp = lane >> 3;
    const size_t slot_h = size_t(slot_id) * H_KV + size_t(kv_h);
    const size_t w_base_h = slot_h * L_CAP * 64u + lane * 2u;
    const size_t s_base_h = slot_h * L_CAP * 4u + grp;
        """
        load_k_dot = """
        const size_t w_off = w_base_h + size_t(tok_i) * 64u;
        const size_t s_off = s_base_h + size_t(tok_i) * 4u;
        const float ks = float(Ks[s_off]);
        const float kb = float(Kb[s_off]);
        const uint w0 = Kw[w_off + 0u];
        const uint w1 = Kw[w_off + 1u];
        float psum = 0.0f;
        psum = metal::fma(q_reg[0], metal::fma(float( w0        & 0xFFu), ks, kb), psum);
        psum = metal::fma(q_reg[1], metal::fma(float((w0 >>  8) & 0xFFu), ks, kb), psum);
        psum = metal::fma(q_reg[2], metal::fma(float((w0 >> 16) & 0xFFu), ks, kb), psum);
        psum = metal::fma(q_reg[3], metal::fma(float((w0 >> 24) & 0xFFu), ks, kb), psum);
        psum = metal::fma(q_reg[4], metal::fma(float( w1        & 0xFFu), ks, kb), psum);
        psum = metal::fma(q_reg[5], metal::fma(float((w1 >>  8) & 0xFFu), ks, kb), psum);
        psum = metal::fma(q_reg[6], metal::fma(float((w1 >> 16) & 0xFFu), ks, kb), psum);
        psum = metal::fma(q_reg[7], metal::fma(float((w1 >> 24) & 0xFFu), ks, kb), psum);
        """
        acc_v = """
        const float vs = float(Vs[s_off]);
        const float vb = float(Vb[s_off]);
        const uint vw0 = Vw[w_off + 0u];
        const uint vw1 = Vw[w_off + 1u];
        o_reg[0] = metal::fma(o_reg[0], alpha, p * metal::fma(float( vw0        & 0xFFu), vs, vb));
        o_reg[1] = metal::fma(o_reg[1], alpha, p * metal::fma(float((vw0 >>  8) & 0xFFu), vs, vb));
        o_reg[2] = metal::fma(o_reg[2], alpha, p * metal::fma(float((vw0 >> 16) & 0xFFu), vs, vb));
        o_reg[3] = metal::fma(o_reg[3], alpha, p * metal::fma(float((vw0 >> 24) & 0xFFu), vs, vb));
        o_reg[4] = metal::fma(o_reg[4], alpha, p * metal::fma(float( vw1        & 0xFFu), vs, vb));
        o_reg[5] = metal::fma(o_reg[5], alpha, p * metal::fma(float((vw1 >>  8) & 0xFFu), vs, vb));
        o_reg[6] = metal::fma(o_reg[6], alpha, p * metal::fma(float((vw1 >> 16) & 0xFFu), vs, vb));
        o_reg[7] = metal::fma(o_reg[7], alpha, p * metal::fma(float((vw1 >> 24) & 0xFFu), vs, vb));
        """
    else:
        stride_decls = """
    const size_t H_KV  = size_t(Kw_shape[1]);
    const size_t L_CAP = size_t(Kw_shape[2]);
    const uint grp = lane >> 3;
    const size_t slot_h = size_t(slot_id) * H_KV + size_t(kv_h);
    const size_t w_base_h = slot_h * L_CAP * 32u + lane;
    const size_t s_base_h = slot_h * L_CAP * 4u + grp;
        """
        load_k_dot = """
        const size_t w_off = w_base_h + size_t(tok_i) * 32u;
        const size_t s_off = s_base_h + size_t(tok_i) * 4u;
        const float ks = float(Ks[s_off]);
        const float kb = float(Kb[s_off]);
        const uint kw = Kw[w_off];
        float psum = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            float kf = metal::fma(float((kw >> (i * 4u)) & 0xFu), ks, kb);
            psum = metal::fma(q_reg[i], kf, psum);
        }
        """
        acc_v = """
        const float vs = float(Vs[s_off]);
        const float vb = float(Vb[s_off]);
        const uint vw = Vw[w_off];
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            float vf = metal::fma(float((vw >> (i * 4u)) & 0xFu), vs, vb);
            o_reg[i] = metal::fma(o_reg[i], alpha, p * vf);
        }
        """

    source = f"""
    constexpr uint GQA = {gqa_ratio}u;
    constexpr uint NUM_SPLITS = {num_splits}u;
    constexpr float SCALE = {scale:.10f}f;

    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint split_id = threadgroup_position_in_grid.y;
    const uint q_h = threadgroup_position_in_grid.z;
    const uint kv_h = q_h / GQA;
    const uint surv_rows = survivors_shape[0];
    const uint surv_h = (surv_rows == 1u) ? 0u : ((surv_rows == Q_shape[0]) ? q_h : kv_h);
    const uint slot_id = uint(cfg[0]);
    const uint top_k = survivors_shape[1];
    const uint d0 = lane * 8u;
    {stride_decls}

    float q_reg[8];
    const uint q_base = q_h * 256u + d0;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) q_reg[i] = float(Q[q_base + i]);

    const uint chunk = (top_k + NUM_SPLITS - 1u) / NUM_SPLITS;
    const uint j_start = split_id * chunk;
    const uint j_end = min(j_start + chunk, top_k);

    float m_val = -1e30f;
    float l_val = 0.0f;
    float o_reg[8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};

    const uint surv_base = surv_h * top_k;
    for (uint j = j_start + sg; j < j_end; j += 8u) {{
        const int tok_i = int(survivors[surv_base + j]);
        if (tok_i < 0) continue;
        {load_k_dot}
        float score = simd_sum(psum) * SCALE;

        float m_new = metal::max(m_val, score);
        float alpha = (l_val > 0.0f) ? metal::exp(m_val - m_new) : 0.0f;
        float p = metal::exp(score - m_new);
        l_val = metal::fma(l_val, alpha, p);
        m_val = m_new;
        {acc_v}
    }}

    threadgroup float sh_m[8];
    threadgroup float sh_l[8];
    threadgroup float sh_o[8 * 256];
    if (lane == 0u) {{
        sh_m[sg] = m_val;
        sh_l[sg] = l_val;
    }}
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {{
        sh_o[sg * 256u + d0 + i] = o_reg[i];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {{
        float m_all = -1e30f;
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {{
            if (sh_l[s] > 0.0f) m_all = metal::max(m_all, sh_m[s]);
        }}
        float l_all = 0.0f;
        float w_sg[8];
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {{
            float w = (sh_l[s] > 0.0f) ? metal::exp(sh_m[s] - m_all) : 0.0f;
            w_sg[s] = w;
            l_all += sh_l[s] * w;
        }}
        const uint out_slot = q_h * NUM_SPLITS + split_id;
        if (lane == 0u) {{
            m_out[out_slot] = m_all;
            l_out[out_slot] = l_all;
        }}
        const uint o_base = out_slot * 256u + d0;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {{
            float acc = 0.0f;
            #pragma unroll
            for (uint s = 0u; s < 8u; ++s) {{
                acc = metal::fma(sh_o[s * 256u + d0 + i], w_sg[s], acc);
            }}
            o_out[o_base + i] = acc;
        }}
    }}
    """
    return mx.fast.metal_kernel(
        name=f"fast_shared_sparse_gather_4d_ht_q{bits}_gqa{gqa_ratio}_sp{num_splits}",
        input_names=["Q", "Kw", "Ks", "Kb", "Vw", "Vs", "Vb", "survivors", "cfg"],
        output_names=["o_out", "m_out", "l_out"],
        source=source,
    )


def sparse_gather_sdpa_4d_quant_ht_metal(
    q_bf16: mx.array,
    k_q: tuple[mx.array, mx.array, mx.array],
    v_q: tuple[mx.array, mx.array, mx.array],
    survivors_i32: mx.array,
    *,
    bits: Literal[8, 4],
    slot_id: int = 0,
    num_splits: int = 4,
) -> mx.array:
    """Zero-copy 4D Split-K quantized (`Q8`/`Q4` g64) `layout='ht'` FlashDecoding -> `[H_q, 256]` bf16."""
    h_q = int(q_bf16.shape[0])
    h_kv = int(k_q[0].shape[1])
    gqa = h_q // h_kv
    kern = _build_sparse_gather_sdpa_4d_quant_ht_kernel(gqa, bits, num_splits)
    cfg = mx.array([int(slot_id)], dtype=mx.uint32)
    o_part, m_part, l_part = kern(  # guard: allow-fp32
        inputs=[
            mx.contiguous(q_bf16),
            k_q[0],
            k_q[1],
            k_q[2],
            v_q[0],
            v_q[1],
            v_q[2],
            mx.contiguous(survivors_i32.astype(mx.int32)),
            cfg,
        ],
        output_shapes=[(h_q, num_splits, 256), (h_q, num_splits), (h_q, num_splits)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
        grid=(32, 8 * num_splits, h_q),
        threadgroup=(32, 8, 1),
    )
    return splitk_reduce_metal(o_part, m_part, l_part, head_dim=256, num_splits=num_splits)


@lru_cache(maxsize=16)
def _build_sparse_gather_sdpa_4d_th_qsa_blocks_kernel(
    gqa_ratio: int, ratio: int = 4, num_splits: int = 8
):
    """Direct block-native 4D zero-copy QSA FlashDecoding (`[B_slots, L_cap, H_kv, 256]`).

    Consumes `selection.blocks` `[N_b]` + `tail_cfg = [tail_start, key_len, slot_id, pad_offset]`
    directly — skipping all 7 `QSASelection.indices()` launches and eliminating the 41.9 MB/tok
    temporary gather copy in `fast-qwen4/qsa.py:_sparse`.
    """
    scale = 1.0 / math.sqrt(256.0)
    source = f"""
    constexpr uint GQA = {gqa_ratio}u;
    constexpr uint RATIO = {ratio}u;
    constexpr uint NUM_SPLITS = {num_splits}u;
    constexpr float SCALE = {scale:.10f}f;

    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint split_id = threadgroup_position_in_grid.y;
    const uint q_h = threadgroup_position_in_grid.z;
    const uint kv_h = q_h / GQA;

    const size_t L_CAP = size_t(K_shape[1]);
    const size_t H_KV = size_t(K_shape[2]);
    const uint n_blocks = blocks_shape[0];
    const uint t_start = uint(tail_cfg[0]);
    const uint t_end   = uint(tail_cfg[1]);
    const uint slot_id = uint(tail_cfg[2]);
    const uint pad_off = uint(tail_cfg[3]);
    const size_t slot_base = size_t(slot_id) * L_CAP * H_KV * 256u;
    const uint d0 = lane * 8u;

    float q_reg[8];
    const uint q_base = q_h * 256u + d0;
    #pragma unroll
    for (uint i = 0; i < 8u; ++i) q_reg[i] = float(Q[q_base + i]);

    const uint chunk = (n_blocks + NUM_SPLITS - 1u) / NUM_SPLITS;
    const uint b_start = split_id * chunk;
    const uint b_end = min(b_start + chunk, n_blocks);

    float m_val = -1e30f;
    float l_val = 0.0f;
    float o_reg[8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};

    for (uint bi = b_start + sg; bi < b_end; bi += 8u) {{
        const int blk_id = blocks[bi];
        if (blk_id < 0) continue;
        const uint tok0 = pad_off + uint(blk_id) * RATIO;
        #pragma unroll
        for (uint r = 0u; r < RATIO; ++r) {{
            const size_t tok_base = slot_base + (size_t(tok0 + r) * H_KV + kv_h) * 256u + d0;
            float psum = 0.0f;
            #pragma unroll
            for (uint i = 0; i < 8u; ++i) {{
                psum = metal::fma(q_reg[i], float(K[tok_base + i]), psum);
            }}
            float score = simd_sum(psum) * SCALE;

            float m_new = metal::max(m_val, score);
            float alpha = (l_val > 0.0f) ? metal::exp(m_val - m_new) : 0.0f;
            float p = metal::exp(score - m_new);
            l_val = metal::fma(l_val, alpha, p);
            m_val = m_new;

            #pragma unroll
            for (uint i = 0; i < 8u; ++i) {{
                o_reg[i] = metal::fma(o_reg[i], alpha, p * float(V[tok_base + i]));
            }}
        }}
    }}

    if (split_id == 0u && sg == 0u) {{
        for (uint tok = t_start; tok < t_end; ++tok) {{
            const size_t tok_base = slot_base + (size_t(tok) * H_KV + kv_h) * 256u + d0;
            float psum = 0.0f;
            #pragma unroll
            for (uint i = 0; i < 8u; ++i) {{
                psum = metal::fma(q_reg[i], float(K[tok_base + i]), psum);
            }}
            float score = simd_sum(psum) * SCALE;

            float m_new = metal::max(m_val, score);
            float alpha = (l_val > 0.0f) ? metal::exp(m_val - m_new) : 0.0f;
            float p = metal::exp(score - m_new);
            l_val = metal::fma(l_val, alpha, p);
            m_val = m_new;

            #pragma unroll
            for (uint i = 0; i < 8u; ++i) {{
                o_reg[i] = metal::fma(o_reg[i], alpha, p * float(V[tok_base + i]));
            }}
        }}
    }}

    threadgroup float sh_m[8];
    threadgroup float sh_l[8];
    threadgroup float sh_o[8 * 256];
    if (lane == 0u) {{
        sh_m[sg] = m_val;
        sh_l[sg] = l_val;
    }}
    #pragma unroll
    for (uint i = 0; i < 8u; ++i) {{
        sh_o[sg * 256u + d0 + i] = o_reg[i];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {{
        float m_all = -1e30f;
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {{
            if (sh_l[s] > 0.0f) m_all = metal::max(m_all, sh_m[s]);
        }}
        float l_all = 0.0f;
        float w_sg[8];
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {{
            float w = (sh_l[s] > 0.0f) ? metal::exp(sh_m[s] - m_all) : 0.0f;
            w_sg[s] = w;
            l_all += sh_l[s] * w;
        }}

        const uint out_slot = q_h * NUM_SPLITS + split_id;
        if (lane == 0u) {{
            m_out[out_slot] = m_all;
            l_out[out_slot] = l_all;
        }}
        const uint o_base = out_slot * 256u + d0;
        #pragma unroll
        for (uint i = 0; i < 8u; ++i) {{
            float acc = 0.0f;
            #pragma unroll
            for (uint s = 0u; s < 8u; ++s) {{
                acc = metal::fma(sh_o[s * 256u + d0 + i], w_sg[s], acc);
            }}
            o_out[o_base + i] = acc;
        }}
    }}
    """
    return mx.fast.metal_kernel(
        name=f"fast_shared_sparse_gather_4d_th_qsa_blk_gqa{gqa_ratio}_r{ratio}_sp{num_splits}",
        input_names=["Q", "K", "V", "blocks", "tail_cfg"],
        output_names=["o_out", "m_out", "l_out"],
        source=source,
    )


def sparse_gather_sdpa_4d_th_qsa_blocks_metal(
    q_bf16: mx.array,
    k_4d_bf16: mx.array,
    v_4d_bf16: mx.array,
    blocks_1d_i32: mx.array,
    *,
    tail_start: int,
    key_len: int,
    ratio: int = 4,
    slot_id: int = 0,
    pad_offset: int = 0,
    num_splits: int = 8,
) -> mx.array:
    """Direct block-native 4D zero-copy FlashDecoding (`[H_q, 256]` bf16) for `fast-qwen4` QSA."""
    h_q = int(q_bf16.shape[0])
    h_kv = int(k_4d_bf16.shape[2])
    gqa = h_q // h_kv
    kern = _build_sparse_gather_sdpa_4d_th_qsa_blocks_kernel(gqa, int(ratio), int(num_splits))
    tail_cfg = mx.array(
        [int(tail_start), int(key_len), int(slot_id), int(pad_offset)], dtype=mx.uint32
    )
    o_part, m_part, l_part = kern(  # guard: allow-fp32
        inputs=[
            mx.contiguous(q_bf16),
            k_4d_bf16,
            v_4d_bf16,
            mx.contiguous(blocks_1d_i32.astype(mx.int32)),
            tail_cfg,
        ],
        output_shapes=[(h_q, num_splits, 256), (h_q, num_splits), (h_q, num_splits)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
        grid=(32, 8 * num_splits, h_q),
        threadgroup=(32, 8, 1),
    )
    return splitk_reduce_metal(o_part, m_part, l_part, head_dim=256, num_splits=num_splits)


@lru_cache(maxsize=64)
def _build_sparse_gather_sdpa_4d_th_qsa_blocks_batched_kernel(
    gqa_ratio: int,
    ratio: int = 4,
    num_splits: int = 8,
    bits: Literal[16, 8, 4] = 16,
    has_bf16_window: bool = False,
):


    assert bits in (16, 8, 4)
    use_win = bool(has_bf16_window and bits in (4, 8))
    scale = 1.0 / math.sqrt(256.0)

    if bits == 16:
        in_names = ["Q", "K", "V", "blocks", "slot_ids", "pad_offs", "tail_starts", "key_lens"]
        stride_decls = """
    const size_t L_CAP = size_t(K_shape[1]);
    const size_t H_KV  = size_t(K_shape[2]);
    const size_t slot_base = size_t(slot_id) * L_CAP * H_KV * 256u;
        """
        load_k_and_dot = """
            const size_t tok_base = slot_base + (size_t(tok_pos) * H_KV + kv_h) * 256u + d0;
            float psum = 0.0f;
            #pragma unroll
            for (uint i = 0; i < 8u; ++i) {
                psum = metal::fma(q_reg[i], float(K[tok_base + i]), psum);
            }
        """
        acc_v = """
            #pragma unroll
            for (uint i = 0; i < 8u; ++i) {
                o_reg[i] = metal::fma(o_reg[i], alpha, p * float(V[tok_base + i]));
            }
        """
    elif bits == 8:
        in_names = [
            "Q", "Kw", "Ks", "Kb", "Vw", "Vs", "Vb",
            "blocks", "slot_ids", "pad_offs", "tail_starts", "key_lens",
        ]
        stride_decls = """
    const size_t L_CAP = size_t(Kw_shape[1]);
    const size_t H_KV  = size_t(Kw_shape[2]);
    const uint grp = lane >> 3;
    const size_t w_slot_base = size_t(slot_id) * L_CAP * H_KV * 64u;
    const size_t s_slot_base = size_t(slot_id) * L_CAP * H_KV * 4u;
        """
        q_load_k = """
            const size_t t_idx = size_t(tok_pos) * H_KV + kv_h;
            w_base = w_slot_base + t_idx * 64u + lane * 2u;
            s_idx  = s_slot_base + t_idx * 4u + grp;
            const float ks = float(Ks[s_idx]);
            const float kb = float(Kb[s_idx]);
            const uint w0 = Kw[w_base + 0u];
            const uint w1 = Kw[w_base + 1u];
            psum = metal::fma(q_reg[0], metal::fma(float( w0        & 0xFFu), ks, kb), psum);
            psum = metal::fma(q_reg[1], metal::fma(float((w0 >>  8) & 0xFFu), ks, kb), psum);
            psum = metal::fma(q_reg[2], metal::fma(float((w0 >> 16) & 0xFFu), ks, kb), psum);
            psum = metal::fma(q_reg[3], metal::fma(float((w0 >> 24) & 0xFFu), ks, kb), psum);
            psum = metal::fma(q_reg[4], metal::fma(float( w1        & 0xFFu), ks, kb), psum);
            psum = metal::fma(q_reg[5], metal::fma(float((w1 >>  8) & 0xFFu), ks, kb), psum);
            psum = metal::fma(q_reg[6], metal::fma(float((w1 >> 16) & 0xFFu), ks, kb), psum);
            psum = metal::fma(q_reg[7], metal::fma(float((w1 >> 24) & 0xFFu), ks, kb), psum);
        """
        q_acc_v = """
            const float vs = float(Vs[s_idx]);
            const float vb = float(Vb[s_idx]);
            const uint vw0 = Vw[w_base + 0u];
            const uint vw1 = Vw[w_base + 1u];
            o_reg[0] = metal::fma(o_reg[0], alpha, p * metal::fma(float( vw0        & 0xFFu), vs, vb));
            o_reg[1] = metal::fma(o_reg[1], alpha, p * metal::fma(float((vw0 >>  8) & 0xFFu), vs, vb));
            o_reg[2] = metal::fma(o_reg[2], alpha, p * metal::fma(float((vw0 >> 16) & 0xFFu), vs, vb));
            o_reg[3] = metal::fma(o_reg[3], alpha, p * metal::fma(float((vw0 >> 24) & 0xFFu), vs, vb));
            o_reg[4] = metal::fma(o_reg[4], alpha, p * metal::fma(float( vw1        & 0xFFu), vs, vb));
            o_reg[5] = metal::fma(o_reg[5], alpha, p * metal::fma(float((vw1 >>  8) & 0xFFu), vs, vb));
            o_reg[6] = metal::fma(o_reg[6], alpha, p * metal::fma(float((vw1 >> 16) & 0xFFu), vs, vb));
            o_reg[7] = metal::fma(o_reg[7], alpha, p * metal::fma(float((vw1 >> 24) & 0xFFu), vs, vb));
        """
        if not use_win:
            load_k_and_dot = "float psum = 0.0f; size_t w_base = 0u; size_t s_idx = 0u;" + q_load_k
            acc_v = q_acc_v
    else:
        in_names = [
            "Q", "Kw", "Ks", "Kb", "Vw", "Vs", "Vb",
            "blocks", "slot_ids", "pad_offs", "tail_starts", "key_lens",
        ]
        stride_decls = """
    const size_t L_CAP = size_t(Kw_shape[1]);
    const size_t H_KV  = size_t(Kw_shape[2]);
    const uint grp = lane >> 3;
    const size_t w_slot_base = size_t(slot_id) * L_CAP * H_KV * 32u;
    const size_t s_slot_base = size_t(slot_id) * L_CAP * H_KV * 4u;
        """
        q_load_k = """
            const size_t t_idx = size_t(tok_pos) * H_KV + kv_h;
            w_idx = w_slot_base + t_idx * 32u + lane;
            s_idx = s_slot_base + t_idx * 4u + grp;
            const float ks = float(Ks[s_idx]);
            const float kb = float(Kb[s_idx]);
            const uint kw = Kw[w_idx];
            #pragma unroll
            for (uint i = 0; i < 8u; ++i) {
                float kf = metal::fma(float((kw >> (i * 4u)) & 0xFu), ks, kb);
                psum = metal::fma(q_reg[i], kf, psum);
            }
        """
        q_acc_v = """
            const float vs = float(Vs[s_idx]);
            const float vb = float(Vb[s_idx]);
            const uint vw = Vw[w_idx];
            #pragma unroll
            for (uint i = 0; i < 8u; ++i) {
                float vf = metal::fma(float((vw >> (i * 4u)) & 0xFu), vs, vb);
                o_reg[i] = metal::fma(o_reg[i], alpha, p * vf);
            }
        """
        if not use_win:
            load_k_and_dot = "float psum = 0.0f; size_t w_idx = 0u; size_t s_idx = 0u;" + q_load_k
            acc_v = q_acc_v

    win_decls = ""
    skip_tok = ""
    if use_win:
        # Stage 1 (`has_bf16_window=True`) keeps ZERO BF16 buffer bindings or BF16 registers in the
        # 2048-token Q4 loop (zero register spill / full occupancy!). It simply skips the <=40
        # Sink+Hot positions, which Stage 2 (`_build_splitk_reduce_qsa_bf16_win_kernel`) evaluates
        # in exact BF16 and fuses inline with Split-K reduction in the same 2-launch schedule!
        in_names = in_names + ["sink_lens", "hot_starts", "hot_ends"]
        win_decls = """
    const uint sink_end_tok  = pad_off + uint(sink_lens[b_idx]);
    const uint hot_start_tok = uint(hot_starts[b_idx]);
    const uint hot_end_tok   = uint(hot_ends[b_idx]);
    const bool has_hot_rng   = (hot_end_tok > hot_start_tok);
        """
        skip_tok = "if ((tok_pos < sink_end_tok) || (has_hot_rng && (tok_pos >= hot_start_tok) && (tok_pos < hot_end_tok))) continue;"
        skip_blk = "if ((tok0 + RATIO <= sink_end_tok) || (has_hot_rng && (tok0 >= hot_start_tok) && (tok0 + RATIO <= hot_end_tok))) continue;"
        idx_decl = "size_t w_base = 0u; size_t s_idx = 0u;" if bits == 8 else "size_t w_idx = 0u; size_t s_idx = 0u;"
        load_k_and_dot = f"float psum = 0.0f; {idx_decl}\n{q_load_k}"
        acc_v = q_acc_v
    else:
        skip_blk = ""

    source = f"""
    constexpr uint GQA = {gqa_ratio}u;
    constexpr uint RATIO = {ratio}u;
    constexpr uint NUM_SPLITS = {num_splits}u;
    constexpr float SCALE = {scale:.10f}f;

    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint split_id = threadgroup_position_in_grid.y;
    const uint bh = threadgroup_position_in_grid.z;
    const uint H_Q = uint(Q_shape[1]);
    const uint b_idx = bh / H_Q;
    const uint q_h = bh % H_Q;
    const uint kv_h = q_h / GQA;

    const uint slot_id = uint(slot_ids[b_idx]);
    const uint pad_off = uint(pad_offs[b_idx]);
    const uint t_start = uint(tail_starts[b_idx]);
    const uint t_end   = uint(key_lens[b_idx]);
    const uint n_blocks = uint(blocks_shape[1]);
    const size_t blk_row = size_t(b_idx) * n_blocks;
    const uint d0 = lane * 8u;
    {stride_decls}
    {win_decls}

    float q_reg[8];
    const size_t q_base = size_t(bh) * 256u + d0;
    #pragma unroll
    for (uint i = 0; i < 8u; ++i) q_reg[i] = float(Q[q_base + i]);

    const uint chunk = (n_blocks + NUM_SPLITS - 1u) / NUM_SPLITS;
    const uint b_start = split_id * chunk;
    const uint b_end = min(b_start + chunk, n_blocks);

    float m_val = -1e30f;
    float l_val = 0.0f;
    float o_reg[8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};

    for (uint bi = b_start + sg; bi < b_end; bi += 8u) {{
        const int blk_id = blocks[blk_row + bi];
        if (blk_id < 0) continue;
        const uint tok0 = pad_off + uint(blk_id) * RATIO;
        {skip_blk}
        #pragma unroll
        for (uint r = 0u; r < RATIO; ++r) {{
            const uint tok_pos = tok0 + r;
            {skip_tok}
            {load_k_and_dot}
            float score = simd_sum(psum) * SCALE;
            float m_new = metal::max(m_val, score);
            float alpha = (l_val > 0.0f) ? metal::exp(m_val - m_new) : 0.0f;
            float p = metal::exp(score - m_new);
            l_val = metal::fma(l_val, alpha, p);
            m_val = m_new;
            {acc_v}
        }}
    }}

    if (split_id == 0u && sg == 0u) {{
        for (uint tok_pos = t_start; tok_pos < t_end; ++tok_pos) {{
            {skip_tok}
            {load_k_and_dot}
            float score = simd_sum(psum) * SCALE;
            float m_new = metal::max(m_val, score);
            float alpha = (l_val > 0.0f) ? metal::exp(m_val - m_new) : 0.0f;
            float p = metal::exp(score - m_new);
            l_val = metal::fma(l_val, alpha, p);
            m_val = m_new;
            {acc_v}
        }}
    }}

    threadgroup float sh_m[8];
    threadgroup float sh_l[8];
    threadgroup float sh_o[8 * 256];
    if (lane == 0u) {{
        sh_m[sg] = m_val;
        sh_l[sg] = l_val;
    }}
    #pragma unroll
    for (uint i = 0; i < 8u; ++i) {{
        sh_o[sg * 256u + d0 + i] = o_reg[i];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {{
        float m_all = -1e30f;
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {{
            if (sh_l[s] > 0.0f) m_all = metal::max(m_all, sh_m[s]);
        }}
        float l_all = 0.0f;
        float w_sg[8];
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {{
            float w = (sh_l[s] > 0.0f) ? metal::exp(sh_m[s] - m_all) : 0.0f;
            w_sg[s] = w;
            l_all += sh_l[s] * w;
        }}
        const uint out_slot = bh * NUM_SPLITS + split_id;
        if (lane == 0u) {{
            m_out[out_slot] = m_all;
            l_out[out_slot] = l_all;
        }}
        const size_t o_base = size_t(out_slot) * 256u + d0;
        #pragma unroll
        for (uint i = 0; i < 8u; ++i) {{
            float acc = 0.0f;
            #pragma unroll
            for (uint s = 0u; s < 8u; ++s) {{
                acc = metal::fma(sh_o[s * 256u + d0 + i], w_sg[s], acc);
            }}
            o_out[o_base + i] = acc;
        }}
    }}
    """
    win_tag = "_win" if use_win else ""
    return mx.fast.metal_kernel(
        name=f"fast_shared_sparse_gather_4d_th_qsa_batched_b{bits}_gqa{gqa_ratio}_r{ratio}_sp{num_splits}{win_tag}",
        input_names=in_names,
        output_names=["o_out", "m_out", "l_out"],
        source=source,
    )


@lru_cache(maxsize=64)
def _build_splitk_reduce_qsa_bf16_win_kernel(
    gqa_ratio: int,
    ratio: int = 4,
    num_splits: int = 8,
    return_lse: bool = False,
):
    """Fused Stage-2 Split-K reducer + exact BF16 Sink8+Hot32 window attention (`simd_ballot`, 0 extra launches)."""
    scale = 1.0 / math.sqrt(256.0)
    out_names = ["out", "lse_out"] if return_lse else ["out"]
    lse_store = (
        """
    if (lane == 0u) {
        lse_out[bh] = (l_all > 0.0f) ? ((m_all + metal::log(l_all)) * 1.4426950408889634f) : -1e38f;
    }
        """
        if return_lse
        else ""
    )
    source = f"""
    constexpr uint GQA = {gqa_ratio}u;
    constexpr uint RATIO = {ratio}u;
    constexpr uint NUM_SPLITS = {num_splits}u;
    constexpr float SCALE = {scale:.10f}f;

    const uint lane = thread_index_in_simdgroup;
    const uint sg   = simdgroup_index_in_threadgroup;
    const uint bh   = threadgroup_position_in_grid.z;
    const uint H_Q  = uint(Q_shape[1]);
    const uint b_idx = bh / H_Q;
    const uint q_h   = bh % H_Q;
    const uint kv_h  = q_h / GQA;
    const uint d0    = lane * 8u;

    const uint slot_id       = uint(slot_ids[b_idx]);
    const uint pad_off       = uint(pad_offs[b_idx]);
    const uint t_start       = uint(tail_starts[b_idx]);
    const uint t_end         = uint(key_lens[b_idx]);
    const uint sink_end_tok  = pad_off + uint(sink_lens[b_idx]);
    const uint hot_start_tok = uint(hot_starts[b_idx]);
    const uint hot_end_tok   = uint(hot_ends[b_idx]);
    const bool has_hot_rng   = (hot_end_tok > hot_start_tok);

    const uint n_blocks   = uint(blocks_shape[1]);
    const size_t blk_row  = size_t(b_idx) * n_blocks;
    const size_t H_KV     = size_t(KSink_shape[2]);
    const uint N_SINKS_CAP = uint(KSink_shape[1]);
    const uint N_HOT_CAP   = uint(KHot_shape[1]);
    const uint hot_mask    = N_HOT_CAP - 1u;
    const bool hot_pow2    = (N_HOT_CAP > 0u) && ((N_HOT_CAP & hot_mask) == 0u);
    const size_t sink_slot_base = size_t(slot_id) * size_t(N_SINKS_CAP) * H_KV * 256u + size_t(kv_h) * 256u + d0;
    const size_t hot_slot_base  = size_t(slot_id) * size_t(N_HOT_CAP)   * H_KV * 256u + size_t(kv_h) * 256u + d0;

    float q_reg[8];
    const size_t q_base = size_t(bh) * 256u + d0;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) q_reg[i] = float(Q[q_base + i]);

    float m_win = -1e30f;
    float l_win = 0.0f;
    float o_win[8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};

    // 4-SIMD interleaved scan via simd_ballot: consecutive hot/sink blocks spread evenly across all 4 SGs!
    for (uint base = 0u; base < n_blocks; base += 128u) {{
        const uint bi = base + lane * 4u + sg;
        const int blk_id = (bi < n_blocks) ? blocks[blk_row + bi] : -1;
        const uint tok0 = (blk_id >= 0) ? (pad_off + uint(blk_id) * RATIO) : 0u;
        const bool hit = (blk_id >= 0) && (
            (tok0 < sink_end_tok)
            || (has_hot_rng && ((tok0 + RATIO) > hot_start_tok) && (tok0 < hot_end_tok))
        );
        uint mask = uint(simd_vote::vote_t(simd_ballot(hit)));
        while (mask != 0u) {{
            const uint src_lane = metal::ctz(mask);
            mask &= (mask - 1u);
            const uint hit_tok0 = simd_broadcast(tok0, ushort(src_lane));
            for (uint r = 0u; r < RATIO; ++r) {{
                const uint tok_pos = hit_tok0 + r;
                const bool is_sink = (tok_pos < sink_end_tok);
                const bool is_hot  = (!is_sink) && has_hot_rng && (tok_pos >= hot_start_tok) && (tok_pos < hot_end_tok);
                if (!is_sink && !is_hot) continue;
                float psum = 0.0f;
                if (is_sink) {{
                    const size_t bf_base = sink_slot_base + size_t(tok_pos - pad_off) * H_KV * 256u;
                    #pragma unroll
                    for (uint i = 0u; i < 8u; ++i) psum = metal::fma(q_reg[i], float(KSink[bf_base + i]), psum);
                    const float score = simd_sum(psum) * SCALE;
                    const float m_new = metal::max(m_win, score);
                    const float alpha = (l_win > 0.0f) ? metal::exp(m_win - m_new) : 0.0f;
                    const float p = metal::exp(score - m_new);
                    l_win = metal::fma(l_win, alpha, p);
                    m_win = m_new;
                    #pragma unroll
                    for (uint i = 0u; i < 8u; ++i) o_win[i] = metal::fma(o_win[i], alpha, p * float(VSink[bf_base + i]));
                }} else {{
                    const uint h_col = hot_pow2 ? (tok_pos & hot_mask) : (tok_pos % N_HOT_CAP);
                    const size_t bf_base = hot_slot_base + size_t(h_col) * H_KV * 256u;
                    #pragma unroll
                    for (uint i = 0u; i < 8u; ++i) psum = metal::fma(q_reg[i], float(KHot[bf_base + i]), psum);
                    const float score = simd_sum(psum) * SCALE;
                    const float m_new = metal::max(m_win, score);
                    const float alpha = (l_win > 0.0f) ? metal::exp(m_win - m_new) : 0.0f;
                    const float p = metal::exp(score - m_new);
                    l_win = metal::fma(l_win, alpha, p);
                    m_win = m_new;
                    #pragma unroll
                    for (uint i = 0u; i < 8u; ++i) o_win[i] = metal::fma(o_win[i], alpha, p * float(VHot[bf_base + i]));
                }}
            }}
        }}
    }}

    // Handle causal tail [t_start, t_end) tokens in sg == 0
    if (sg == 0u) {{
        for (uint tok_pos = t_start; tok_pos < t_end; ++tok_pos) {{
            const bool is_sink = (tok_pos < sink_end_tok) && (tok_pos >= pad_off);
            const bool is_hot  = (!is_sink) && has_hot_rng && (tok_pos >= hot_start_tok) && (tok_pos < hot_end_tok);
            if (!is_sink && !is_hot) continue;
            float psum = 0.0f;
            if (is_sink) {{
                const size_t bf_base = sink_slot_base + size_t(tok_pos - pad_off) * H_KV * 256u;
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) psum = metal::fma(q_reg[i], float(KSink[bf_base + i]), psum);
                const float score = simd_sum(psum) * SCALE;
                const float m_new = metal::max(m_win, score);
                const float alpha = (l_win > 0.0f) ? metal::exp(m_win - m_new) : 0.0f;
                const float p = metal::exp(score - m_new);
                l_win = metal::fma(l_win, alpha, p);
                m_win = m_new;
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) o_win[i] = metal::fma(o_win[i], alpha, p * float(VSink[bf_base + i]));
            }} else {{
                const uint h_col = hot_pow2 ? (tok_pos & hot_mask) : (tok_pos % N_HOT_CAP);
                const size_t bf_base = hot_slot_base + size_t(h_col) * H_KV * 256u;
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) psum = metal::fma(q_reg[i], float(KHot[bf_base + i]), psum);
                const float score = simd_sum(psum) * SCALE;
                const float m_new = metal::max(m_win, score);
                const float alpha = (l_win > 0.0f) ? metal::exp(m_win - m_new) : 0.0f;
                const float p = metal::exp(score - m_new);
                l_win = metal::fma(l_win, alpha, p);
                m_win = m_new;
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) o_win[i] = metal::fma(o_win[i], alpha, p * float(VHot[bf_base + i]));
            }}
        }}
    }}

    threadgroup float sh_m[4];
    threadgroup float sh_l[4];
    threadgroup float sh_o[4 * 256];
    if (lane == 0u) {{
        sh_m[sg] = m_win;
        sh_l[sg] = l_win;
    }}
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) sh_o[sg * 256u + d0 + i] = o_win[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {{
        const uint s_base = bh * NUM_SPLITS;
        float m_all = -1e30f;
        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) {{
            if (sh_l[g] > 0.0f) m_all = metal::max(m_all, sh_m[g]);
        }}
        #pragma unroll
        for (uint s = 0u; s < NUM_SPLITS; ++s) {{
            if (l_part[s_base + s] > 0.0f) m_all = metal::max(m_all, m_part[s_base + s]);
        }}
        float l_all = 0.0f;
        float w_g[4];
        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) {{
            float wg = (sh_l[g] > 0.0f) ? metal::exp(sh_m[g] - m_all) : 0.0f;
            w_g[g] = wg;
            l_all += sh_l[g] * wg;
        }}
        float w_sp[NUM_SPLITS];
        #pragma unroll
        for (uint s = 0u; s < NUM_SPLITS; ++s) {{
            float l_s = l_part[s_base + s];
            float w_s = (l_s > 0.0f) ? metal::exp(m_part[s_base + s] - m_all) : 0.0f;
            w_sp[s] = w_s;
            l_all += l_s * w_s;
        }}
        const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        const size_t out_base = size_t(bh) * 256u + d0;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {{
            float acc = 0.0f;
            #pragma unroll
            for (uint g = 0u; g < 4u; ++g) {{
                acc = metal::fma(sh_o[g * 256u + d0 + i], w_g[g], acc);
            }}
            #pragma unroll
            for (uint s = 0u; s < NUM_SPLITS; ++s) {{
                acc = metal::fma(o_part[size_t(s_base + s) * 256u + d0 + i], w_sp[s], acc);
            }}
            out[out_base + i] = bfloat16_t(acc * inv_l);
        }}
        {lse_store}
    }}
    """
    lse_tag = "_lse" if return_lse else ""
    return mx.fast.metal_kernel(
        name=f"fast_shared_splitk_reduce_qsa_win_gqa{gqa_ratio}_r{ratio}_sp{num_splits}{lse_tag}",
        input_names=[
            "o_part", "m_part", "l_part",
            "Q", "KSink", "VSink", "KHot", "VHot",
            "blocks", "slot_ids", "pad_offs", "tail_starts", "key_lens",
            "sink_lens", "hot_starts", "hot_ends",
        ],
        output_names=out_names,
        source=source,
    )


def sparse_gather_sdpa_4d_th_qsa_blocks_batched_metal(
    q_b_hq_256: mx.array,
    k_bank: mx.array | tuple[mx.array, mx.array, mx.array],
    v_bank: mx.array | tuple[mx.array, mx.array, mx.array],
    blocks_b_nb: mx.array,
    slot_ids: mx.array,
    pad_offs: mx.array,
    tail_starts: mx.array,
    key_lens: mx.array,
    *,
    bits: Literal[16, 8, 4] | None = None,
    ratio: int = 4,
    num_splits: int = 8,
    use_quarot: bool = False,
    k_sink_bf16: mx.array | None = None,
    v_sink_bf16: mx.array | None = None,
    k_hot_bf16: mx.array | None = None,
    v_hot_bf16: mx.array | None = None,
    sink_lens: mx.array | None = None,
    hot_starts: mx.array | None = None,
    hot_ends: mx.array | None = None,
    return_lse: bool = False,
    q_already_rotated: bool = False,
) -> mx.array | tuple[mx.array, mx.array]:
    """Batched (`B_active >= 1`) & quantized (`BF16`/`Q8 g64`/`Q4-QuaRot g64`) 4D zero-copy QSA gather."""
    b_act, h_q = int(q_b_hq_256.shape[0]), int(q_b_hq_256.shape[1])
    is_quant = isinstance(k_bank, (tuple, list))
    if bits is None:
        if not is_quant:
            eff_bits: Literal[16, 8, 4] = 16
        else:
            assert isinstance(k_bank, (tuple, list))
            eff_bits = 4 if int(k_bank[0].shape[3]) == 32 else 8
    else:
        eff_bits = bits

    use_win = bool(
        is_quant
        and eff_bits in (4, 8)
        and (
            (k_sink_bf16 is not None and v_sink_bf16 is not None and sink_lens is not None)
            or (k_hot_bf16 is not None and v_hot_bf16 is not None and hot_starts is not None and hot_ends is not None)
        )
    )

    if use_quarot and not q_already_rotated:
        from .kv_quant import get_hadamard_bank  # noqa: PLC0415

        q_in = get_hadamard_bank(256).transform(q_b_hq_256, inverse=False)
    else:
        q_in = q_b_hq_256
    q_c = mx.contiguous(q_in)
    h_kv = int(k_bank[0].shape[2]) if is_quant else int(k_bank.shape[2])  # type: ignore[index,union-attr]
    gqa = h_q // h_kv
    kern = _build_sparse_gather_sdpa_4d_th_qsa_blocks_batched_kernel(
        gqa,
        ratio=int(ratio),
        num_splits=int(num_splits),
        bits=eff_bits,
        has_bf16_window=use_win,
    )
    blks_i32 = mx.contiguous(blocks_b_nb.astype(mx.int32))
    s_u32 = slot_ids.astype(mx.uint32)
    p_u32 = pad_offs.astype(mx.uint32)
    ts_u32 = tail_starts.astype(mx.uint32)
    kl_u32 = key_lens.astype(mx.uint32)
    if eff_bits == 16:
        assert not is_quant and not isinstance(v_bank, (tuple, list))
        inputs = [q_c, k_bank, v_bank, blks_i32, s_u32, p_u32, ts_u32, kl_u32]
    else:
        assert is_quant and isinstance(k_bank, (tuple, list)) and isinstance(v_bank, (tuple, list))
        inputs = [
            q_c,
            k_bank[0], k_bank[1], k_bank[2],
            v_bank[0], v_bank[1], v_bank[2],
            blks_i32, s_u32, p_u32, ts_u32, kl_u32,
        ]
        if use_win:
            has_sk = k_sink_bf16 is not None and v_sink_bf16 is not None and int(k_sink_bf16.shape[1]) > 0
            has_ht = k_hot_bf16 is not None and v_hot_bf16 is not None and int(k_hot_bf16.shape[1]) > 0
            dummy_w = None if (has_sk and has_ht) else mx.zeros((1, 1, h_kv, 256), dtype=q_c.dtype)
            need_zero_b = not (has_sk and sink_lens is not None and has_ht and hot_starts is not None and hot_ends is not None)
            zero_b = mx.zeros((b_act,), dtype=mx.uint32) if need_zero_b else None
            ks_w = k_sink_bf16 if has_sk else dummy_w
            vs_w = v_sink_bf16 if has_sk else dummy_w
            kh_w = k_hot_bf16 if has_ht else dummy_w
            vh_w = v_hot_bf16 if has_ht else dummy_w
            sl_u32 = (
                (sink_lens if sink_lens.dtype == mx.uint32 else sink_lens.astype(mx.uint32))
                if (has_sk and sink_lens is not None)
                else zero_b
            )
            hs_u32 = (
                (hot_starts if hot_starts.dtype == mx.uint32 else hot_starts.astype(mx.uint32))
                if (has_ht and hot_starts is not None)
                else zero_b
            )
            he_u32 = (
                (hot_ends if hot_ends.dtype == mx.uint32 else hot_ends.astype(mx.uint32))
                if (has_ht and hot_ends is not None)
                else zero_b
            )
            assert ks_w is not None and vs_w is not None and kh_w is not None and vh_w is not None
            assert sl_u32 is not None and hs_u32 is not None and he_u32 is not None
            # Stage 1 ONLY takes (sl_u32, hs_u32, he_u32) to skip window tokens with zero BF16 register spill!
            inputs.extend([sl_u32, hs_u32, he_u32])
    bh = b_act * h_q
    o_part, m_part, l_part = kern(  # guard: allow-fp32
        inputs=inputs,
        output_shapes=[(bh, num_splits, 256), (bh, num_splits), (bh, num_splits)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
        grid=(32, 8 * num_splits, bh),
        threadgroup=(32, 8, 1),
    )
    if use_win:
        red_kern = _build_splitk_reduce_qsa_bf16_win_kernel(
            gqa,
            ratio=int(ratio),
            num_splits=int(num_splits),
            return_lse=return_lse,
        )
        red_out_shapes = [(bh, 256), (bh,)] if return_lse else [(bh, 256)]
        red_out_dtypes = [mx.bfloat16, mx.float32] if return_lse else [mx.bfloat16]  # guard: allow-fp32
        red_res = red_kern(
            inputs=[
                o_part, m_part, l_part,
                q_c, ks_w, vs_w, kh_w, vh_w,
                blks_i32, s_u32, p_u32, ts_u32, kl_u32,
                sl_u32, hs_u32, he_u32,
            ],
            output_shapes=red_out_shapes,
            output_dtypes=red_out_dtypes,
            grid=(32, 4, bh),
            threadgroup=(32, 4, 1),
        )
        out = red_res[0].reshape(b_act, h_q, 256)
        if return_lse:
            lse_log2 = red_res[1].reshape(b_act, h_q, 1, 1)
            return out, lse_log2
    else:
        out = splitk_reduce_metal(o_part, m_part, l_part, head_dim=256, num_splits=num_splits).reshape(b_act, h_q, 256)
        if return_lse:
            neg_big = mx.array(-1e30, dtype=mx.float32)  # guard: allow-fp32
            m_valid = mx.where(l_part > 0.0, m_part, neg_big)
            m_all = mx.max(m_valid, axis=-1, keepdims=True)
            w = mx.where(l_part > 0.0, mx.exp(m_part - m_all), mx.array(0.0, dtype=mx.float32))  # guard: allow-fp32
            l_all = mx.sum(l_part * w, axis=-1, keepdims=True)
            eps_f = mx.array(1e-38, dtype=mx.float32)  # guard: allow-fp32
            lse_log2 = mx.where(
                l_all > 0.0,
                (m_all + mx.log(mx.maximum(l_all, eps_f))) * 1.4426950408889634,
                mx.array(-1e38, dtype=mx.float32),  # guard: allow-fp32
            ).reshape(b_act, h_q, 1, 1)
            return out, lse_log2
    if use_quarot and not q_already_rotated:
        from .kv_quant import get_hadamard_bank  # noqa: PLC0415

        out = get_hadamard_bank(256).transform(out, inverse=True)
    return out


@lru_cache(maxsize=64)
def _build_sparse_gather_sdpa_4d_batched_kernel(
    head_dim: int,
    gqa_ratio: int,
    layout: Literal["th", "ht"],
    scale: float,
    num_splits: int = 4,
    has_prefix: bool = False,
):
    """Batched 4D (`B_act >= 1`) zero-copy BF16 sparse-gather FlashDecoding (`D in {128,256,512}`, optional `1x` prefix)."""
    assert head_dim in (128, 256, 512)
    assert layout in ("th", "ht")
    elems = head_dim // 32
    n_sg = 4 if head_dim == 512 else 8
    in_names = ["Q", "K", "V", "survivors", "slot_ids"]
    if has_prefix:
        in_names.extend(["K_pre", "V_pre"])

    if layout == "th":
        addr_code = f"""
    const size_t L_CAP = size_t(K_shape[1]);
    const size_t H_KV = size_t(K_shape[2]);
    const size_t slot_base = size_t(slot_id) * L_CAP * H_KV * {head_dim}u;
        """
        tok_addr_suf = f"slot_base + (size_t(suf_t) * H_KV + size_t(kv_h)) * {head_dim}u + d0"
        pre_addr_decl = f"const size_t L_PRE = size_t(K_pre_shape[1]);" if has_prefix else ""
        tok_addr_pre = f"(size_t(tok_u) * H_KV + size_t(kv_h)) * {head_dim}u + d0"
    else:
        addr_code = f"""
    const size_t H_KV = size_t(K_shape[1]);
    const size_t L_CAP = size_t(K_shape[2]);
    const size_t slot_h_base = (size_t(slot_id) * H_KV + size_t(kv_h)) * L_CAP * {head_dim}u;
        """
        tok_addr_suf = f"slot_h_base + size_t(suf_t) * {head_dim}u + d0"
        pre_addr_decl = (
            f"const size_t L_PRE = size_t(K_pre_shape[2]);\n"
            f"    const size_t pre_h_base = size_t(kv_h) * L_PRE * {head_dim}u + d0;"
            if has_prefix
            else ""
        )
        tok_addr_pre = f"pre_h_base + size_t(tok_u) * {head_dim}u"

    if has_prefix:
        kv_loop_body = f"""
        const uint tok_u = uint(tok_i);
        float psum = 0.0f;
        float v_tmp[ELEMS];
        if (tok_u < uint(L_PRE)) {{
            const size_t pb = {tok_addr_pre};
            #pragma unroll
            for (uint i = 0u; i < ELEMS; ++i) {{
                psum = metal::fma(q_reg[i], float(K_pre[pb + i]), psum);
                v_tmp[i] = float(V_pre[pb + i]);
            }}
        }} else {{
            const uint suf_t = tok_u - uint(L_PRE);
            if (suf_t >= uint(L_CAP)) continue;
            const size_t tb = {tok_addr_suf};
            #pragma unroll
            for (uint i = 0u; i < ELEMS; ++i) {{
                psum = metal::fma(q_reg[i], float(K[tb + i]), psum);
                v_tmp[i] = float(V[tb + i]);
            }}
        }}
        float score = simd_sum(psum) * SCALE;
        float m_new = metal::max(m_val, score);
        float alpha = (l_val > 0.0f) ? metal::exp(m_val - m_new) : 0.0f;
        float p = metal::exp(score - m_new);
        l_val = metal::fma(l_val, alpha, p);
        m_val = m_new;
        #pragma unroll
        for (uint i = 0u; i < ELEMS; ++i) {{
            o_reg[i] = metal::fma(o_reg[i], alpha, p * v_tmp[i]);
        }}
        """
    else:
        kv_loop_body = f"""
        const uint suf_t = uint(tok_i);
        if (suf_t >= uint(L_CAP)) continue;
        const size_t tb = {tok_addr_suf};
        float psum = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < ELEMS; ++i) {{
            psum = metal::fma(q_reg[i], float(K[tb + i]), psum);
        }}
        float score = simd_sum(psum) * SCALE;
        float m_new = metal::max(m_val, score);
        float alpha = (l_val > 0.0f) ? metal::exp(m_val - m_new) : 0.0f;
        float p = metal::exp(score - m_new);
        l_val = metal::fma(l_val, alpha, p);
        m_val = m_new;
        #pragma unroll
        for (uint i = 0u; i < ELEMS; ++i) {{
            o_reg[i] = metal::fma(o_reg[i], alpha, p * float(V[tb + i]));
        }}
        """

    source = f"""
    constexpr uint GQA = {gqa_ratio}u;
    constexpr uint NUM_SPLITS = {num_splits}u;
    constexpr uint HEAD_DIM = {head_dim}u;
    constexpr uint ELEMS = {elems}u;
    constexpr uint N_SG = {n_sg}u;
    constexpr float SCALE = {scale:.10f}f;

    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint split_id = threadgroup_position_in_grid.y;
    const uint bh = threadgroup_position_in_grid.z;
    const uint H_Q = uint(Q_shape[1]);
    const uint bi = bh / H_Q;
    const uint q_h = bh % H_Q;
    const uint kv_h = q_h / GQA;
    const uint slot_id = uint(slot_ids[bi]);
    const uint surv_rows = uint(survivors_shape[1]);
    const uint top_k = uint(survivors_shape[2]);
    const uint surv_h = (surv_rows == 1u) ? 0u : ((surv_rows == H_Q) ? q_h : kv_h);
    const uint d0 = lane * ELEMS;
{addr_code}
    {pre_addr_decl}

    float q_reg[ELEMS];
    const size_t q_base = size_t(bh) * HEAD_DIM + d0;
    #pragma unroll
    for (uint i = 0u; i < ELEMS; ++i) q_reg[i] = float(Q[q_base + i]);

    const uint chunk = (top_k + NUM_SPLITS - 1u) / NUM_SPLITS;
    const uint j_start = split_id * chunk;
    const uint j_end = min(j_start + chunk, top_k);

    float m_val = -1e30f;
    float l_val = 0.0f;
    float o_reg[ELEMS];
    #pragma unroll
    for (uint i = 0u; i < ELEMS; ++i) o_reg[i] = 0.0f;

    const size_t surv_base = (size_t(bi) * surv_rows + surv_h) * top_k;
    for (uint j = j_start + sg; j < j_end; j += N_SG) {{
        const int tok_i = int(survivors[surv_base + j]);
        if (tok_i < 0) continue;
{kv_loop_body}
    }}

    threadgroup float sh_m[N_SG];
    threadgroup float sh_l[N_SG];
    threadgroup float sh_o[N_SG * HEAD_DIM];
    if (lane == 0u) {{
        sh_m[sg] = m_val;
        sh_l[sg] = l_val;
    }}
    #pragma unroll
    for (uint i = 0u; i < ELEMS; ++i) sh_o[sg * HEAD_DIM + d0 + i] = o_reg[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {{
        float m_all = -1e30f;
        #pragma unroll
        for (uint s = 0u; s < N_SG; ++s) {{
            if (sh_l[s] > 0.0f) m_all = metal::max(m_all, sh_m[s]);
        }}
        float l_all = 0.0f;
        float w_sg[N_SG];
        #pragma unroll
        for (uint s = 0u; s < N_SG; ++s) {{
            float w = (sh_l[s] > 0.0f) ? metal::exp(sh_m[s] - m_all) : 0.0f;
            w_sg[s] = w;
            l_all += sh_l[s] * w;
        }}
        const size_t out_slot = size_t(bh) * NUM_SPLITS + split_id;
        if (lane == 0u) {{
            m_out[out_slot] = m_all;
            l_out[out_slot] = l_all;
        }}
        const size_t o_base = out_slot * HEAD_DIM + d0;
        #pragma unroll
        for (uint i = 0u; i < ELEMS; ++i) {{
            float acc = 0.0f;
            #pragma unroll
            for (uint s = 0u; s < N_SG; ++s) acc = metal::fma(sh_o[s * HEAD_DIM + d0 + i], w_sg[s], acc);
            o_out[o_base + i] = acc;
        }}
    }}
    """
    sc_tag = f"sc{int(round(scale * 1_000_000))}"
    pre_tag = "_pre" if has_prefix else ""
    return mx.fast.metal_kernel(
        name=f"fast_shared_sg4d_batched_bf16_{layout}_d{head_dim}_gqa{gqa_ratio}_{sc_tag}_sp{num_splits}{pre_tag}",
        input_names=in_names,
        output_names=["o_out", "m_out", "l_out"],
        source=source,
    )


def sparse_gather_sdpa_4d_batched_metal(
    q_bf16: mx.array,
    k_4d_bf16: mx.array,
    v_4d_bf16: mx.array,
    survivors_i32: mx.array,
    *,
    layout: Literal["th", "ht"] = "ht",
    slot_ids: mx.array | Sequence[int] | None = None,
    num_splits: int = 4,
    scale: float | None = None,
    k_prefix_bf16: mx.array | None = None,
    v_prefix_bf16: mx.array | None = None,
) -> mx.array:
    """Batched 4D (`B_act >= 1`) zero-copy Split-K BF16 FlashDecoding (`[B_act, H_q, D]`) with optional `1x` prefix."""
    if (k_prefix_bf16 is None) != (v_prefix_bf16 is None):
        raise ValueError("k_prefix_bf16 and v_prefix_bf16 must either both be provided or both be None.")
    b_act, h_q, head_dim = int(q_bf16.shape[0]), int(q_bf16.shape[1]), int(q_bf16.shape[2])
    b_slots = int(k_4d_bf16.shape[0])
    h_kv = int(k_4d_bf16.shape[2]) if layout == "th" else int(k_4d_bf16.shape[1])
    _validate_batched_survivors(survivors_i32, b_act, h_kv, h_q)
    slots = _validate_slot_idx(slot_ids, b_act, b_slots, allow_duplicates=True, name="slot_ids")
    has_pre = k_prefix_bf16 is not None and v_prefix_bf16 is not None
    kp4: mx.array | None = None
    vp4: mx.array | None = None
    if has_pre:
        assert k_prefix_bf16 is not None and v_prefix_bf16 is not None
        kp4 = k_prefix_bf16[None, ...] if k_prefix_bf16.ndim == 3 else k_prefix_bf16
        vp4 = v_prefix_bf16[None, ...] if v_prefix_bf16.ndim == 3 else v_prefix_bf16
        if tuple(kp4.shape) != tuple(vp4.shape):
            raise ValueError(f"k_prefix_bf16 shape {tuple(kp4.shape)} != v_prefix_bf16 shape {tuple(vp4.shape)}")
    if b_act == 0 or int(survivors_i32.shape[-1]) == 0:
        return mx.zeros((b_act, h_q, head_dim), dtype=q_bf16.dtype)
    gqa = h_q // h_kv
    eff_scale = (1.0 / math.sqrt(float(head_dim))) if scale is None else float(scale)
    kern = _build_sparse_gather_sdpa_4d_batched_kernel(head_dim, gqa, layout, eff_scale, num_splits, has_pre)
    s_u32 = mx.array(slots, dtype=mx.uint32)
    inputs: list[mx.array] = [
        mx.contiguous(q_bf16),
        k_4d_bf16,
        v_4d_bf16,
        mx.contiguous(survivors_i32.astype(mx.int32)),
        s_u32,
    ]
    if has_pre:
        assert kp4 is not None and vp4 is not None
        inputs.extend([mx.contiguous(kp4), mx.contiguous(vp4)])
    n_sg = 4 if head_dim == 512 else 8
    bh = b_act * h_q
    o_part, m_part, l_part = kern(  # guard: allow-fp32
        inputs=inputs,
        output_shapes=[(bh, num_splits, head_dim), (bh, num_splits), (bh, num_splits)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
        grid=(32, n_sg * num_splits, bh),
        threadgroup=(32, n_sg, 1),
    )
    return splitk_reduce_metal(o_part, m_part, l_part, head_dim=head_dim, num_splits=num_splits).reshape(
        b_act, h_q, head_dim
    )


@lru_cache(maxsize=64)
def _build_sparse_gather_sdpa_4d_quant_ht_batched_kernel(
    head_dim: int,
    gqa_ratio: int,
    bits: Literal[8, 4],
    scale: float,
    num_splits: int = 4,
    has_prefix: bool = False,
):
    """Batched 4D (`B_act >= 1`) quantized `Q8`/`Q4-QuaRot` (`g=64`) `HT` FlashDecoding (`D in {128, 256}`)."""
    assert head_dim in (128, 256)
    assert bits in (8, 4)
    elems = head_dim // 32
    n_groups = head_dim // 64
    in_names = ["Q", "Kw", "Ks", "Kb", "Vw", "Vs", "Vb", "survivors", "slot_ids"]
    if has_prefix:
        in_names.extend(["K_pre", "V_pre"])

    if head_dim == 256 and bits == 8:
        stride_decls = """
    const size_t H_KV  = size_t(Kw_shape[1]);
    const size_t L_CAP = size_t(Kw_shape[2]);
    const uint grp = lane >> 3;
    const size_t slot_h = size_t(slot_id) * H_KV + size_t(kv_h);
    const size_t w_base_h = slot_h * L_CAP * 64u + lane * 2u;
    const size_t s_base_h = slot_h * L_CAP * 4u + grp;
        """
        load_quant_kv = """
        const size_t w_off = w_base_h + size_t(suf_t) * 64u;
        const size_t s_off = s_base_h + size_t(suf_t) * 4u;
        const float ks = float(Ks[s_off]);
        const float kb = float(Kb[s_off]);
        const uint w0 = Kw[w_off + 0u];
        const uint w1 = Kw[w_off + 1u];
        psum = metal::fma(q_reg[0], metal::fma(float( w0        & 0xFFu), ks, kb), psum);
        psum = metal::fma(q_reg[1], metal::fma(float((w0 >>  8) & 0xFFu), ks, kb), psum);
        psum = metal::fma(q_reg[2], metal::fma(float((w0 >> 16) & 0xFFu), ks, kb), psum);
        psum = metal::fma(q_reg[3], metal::fma(float((w0 >> 24) & 0xFFu), ks, kb), psum);
        psum = metal::fma(q_reg[4], metal::fma(float( w1        & 0xFFu), ks, kb), psum);
        psum = metal::fma(q_reg[5], metal::fma(float((w1 >>  8) & 0xFFu), ks, kb), psum);
        psum = metal::fma(q_reg[6], metal::fma(float((w1 >> 16) & 0xFFu), ks, kb), psum);
        psum = metal::fma(q_reg[7], metal::fma(float((w1 >> 24) & 0xFFu), ks, kb), psum);
        const float vs = float(Vs[s_off]);
        const float vb = float(Vb[s_off]);
        const uint vw0 = Vw[w_off + 0u];
        const uint vw1 = Vw[w_off + 1u];
        v_tmp[0] = metal::fma(float( vw0        & 0xFFu), vs, vb);
        v_tmp[1] = metal::fma(float((vw0 >>  8) & 0xFFu), vs, vb);
        v_tmp[2] = metal::fma(float((vw0 >> 16) & 0xFFu), vs, vb);
        v_tmp[3] = metal::fma(float((vw0 >> 24) & 0xFFu), vs, vb);
        v_tmp[4] = metal::fma(float( vw1        & 0xFFu), vs, vb);
        v_tmp[5] = metal::fma(float((vw1 >>  8) & 0xFFu), vs, vb);
        v_tmp[6] = metal::fma(float((vw1 >> 16) & 0xFFu), vs, vb);
        v_tmp[7] = metal::fma(float((vw1 >> 24) & 0xFFu), vs, vb);
        """
    elif head_dim == 256 and bits == 4:
        stride_decls = """
    const size_t H_KV  = size_t(Kw_shape[1]);
    const size_t L_CAP = size_t(Kw_shape[2]);
    const uint grp = lane >> 3;
    const size_t slot_h = size_t(slot_id) * H_KV + size_t(kv_h);
    const size_t w_base_h = slot_h * L_CAP * 32u + lane;
    const size_t s_base_h = slot_h * L_CAP * 4u + grp;
        """
        load_quant_kv = """
        const size_t w_off = w_base_h + size_t(suf_t) * 32u;
        const size_t s_off = s_base_h + size_t(suf_t) * 4u;
        const float ks = float(Ks[s_off]);
        const float kb = float(Kb[s_off]);
        const uint kw = Kw[w_off];
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            psum = metal::fma(q_reg[i], metal::fma(float((kw >> (i * 4u)) & 0xFu), ks, kb), psum);
        }
        const float vs = float(Vs[s_off]);
        const float vb = float(Vb[s_off]);
        const uint vw = Vw[w_off];
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            v_tmp[i] = metal::fma(float((vw >> (i * 4u)) & 0xFu), vs, vb);
        }
        """
    elif head_dim == 128 and bits == 8:
        stride_decls = """
    const size_t H_KV  = size_t(Kw_shape[1]);
    const size_t L_CAP = size_t(Kw_shape[2]);
    const uint grp = lane >> 4;
    const size_t slot_h = size_t(slot_id) * H_KV + size_t(kv_h);
    const size_t w_base_h = slot_h * L_CAP * 32u + lane;
    const size_t s_base_h = slot_h * L_CAP * 2u + grp;
        """
        load_quant_kv = """
        const size_t w_off = w_base_h + size_t(suf_t) * 32u;
        const size_t s_off = s_base_h + size_t(suf_t) * 2u;
        const float ks = float(Ks[s_off]);
        const float kb = float(Kb[s_off]);
        const uint w0 = Kw[w_off];
        psum = metal::fma(q_reg[0], metal::fma(float( w0        & 0xFFu), ks, kb), psum);
        psum = metal::fma(q_reg[1], metal::fma(float((w0 >>  8) & 0xFFu), ks, kb), psum);
        psum = metal::fma(q_reg[2], metal::fma(float((w0 >> 16) & 0xFFu), ks, kb), psum);
        psum = metal::fma(q_reg[3], metal::fma(float((w0 >> 24) & 0xFFu), ks, kb), psum);
        const float vs = float(Vs[s_off]);
        const float vb = float(Vb[s_off]);
        const uint vw0 = Vw[w_off];
        v_tmp[0] = metal::fma(float( vw0        & 0xFFu), vs, vb);
        v_tmp[1] = metal::fma(float((vw0 >>  8) & 0xFFu), vs, vb);
        v_tmp[2] = metal::fma(float((vw0 >> 16) & 0xFFu), vs, vb);
        v_tmp[3] = metal::fma(float((vw0 >> 24) & 0xFFu), vs, vb);
        """
    else:
        stride_decls = """
    const size_t H_KV  = size_t(Kw_shape[1]);
    const size_t L_CAP = size_t(Kw_shape[2]);
    const uint grp = lane >> 4;
    const uint nib_shift = (lane & 1u) * 16u;
    const size_t slot_h = size_t(slot_id) * H_KV + size_t(kv_h);
    const size_t w_base_h = slot_h * L_CAP * 16u + (lane >> 1);
    const size_t s_base_h = slot_h * L_CAP * 2u + grp;
        """
        load_quant_kv = """
        const size_t w_off = w_base_h + size_t(suf_t) * 16u;
        const size_t s_off = s_base_h + size_t(suf_t) * 2u;
        const float ks = float(Ks[s_off]);
        const float kb = float(Kb[s_off]);
        const uint kw = Kw[w_off] >> nib_shift;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            psum = metal::fma(q_reg[i], metal::fma(float((kw >> (i * 4u)) & 0xFu), ks, kb), psum);
        }
        const float vs = float(Vs[s_off]);
        const float vb = float(Vb[s_off]);
        const uint vw = Vw[w_off] >> nib_shift;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            v_tmp[i] = metal::fma(float((vw >> (i * 4u)) & 0xFu), vs, vb);
        }
        """

    pre_decl = (
        f"const size_t L_PRE = size_t(K_pre_shape[2]);\n"
        f"    const size_t pre_h_base = size_t(kv_h) * L_PRE * {head_dim}u + d0;"
        if has_prefix
        else ""
    )
    if has_prefix:
        load_branch = f"""
        const uint tok_u = uint(tok_i);
        float psum = 0.0f;
        float v_tmp[ELEMS];
        if (tok_u < uint(L_PRE)) {{
            const size_t pb = pre_h_base + size_t(tok_u) * HEAD_DIM;
            #pragma unroll
            for (uint i = 0u; i < ELEMS; ++i) {{
                psum = metal::fma(q_reg[i], float(K_pre[pb + i]), psum);
                v_tmp[i] = float(V_pre[pb + i]);
            }}
        }} else {{
            const uint suf_t = tok_u - uint(L_PRE);
            if (suf_t >= uint(L_CAP)) continue;
{load_quant_kv}
        }}
        """
    else:
        load_branch = f"""
        const uint suf_t = uint(tok_i);
        if (suf_t >= uint(L_CAP)) continue;
        float psum = 0.0f;
        float v_tmp[ELEMS];
{load_quant_kv}
        """

    source = f"""
    constexpr uint GQA = {gqa_ratio}u;
    constexpr uint NUM_SPLITS = {num_splits}u;
    constexpr uint HEAD_DIM = {head_dim}u;
    constexpr uint ELEMS = {elems}u;
    constexpr float SCALE = {scale:.10f}f;

    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint split_id = threadgroup_position_in_grid.y;
    const uint bh = threadgroup_position_in_grid.z;
    const uint H_Q = uint(Q_shape[1]);
    const uint bi = bh / H_Q;
    const uint q_h = bh % H_Q;
    const uint kv_h = q_h / GQA;
    const uint slot_id = uint(slot_ids[bi]);
    const uint surv_rows = uint(survivors_shape[1]);
    const uint top_k = uint(survivors_shape[2]);
    const uint surv_h = (surv_rows == 1u) ? 0u : ((surv_rows == H_Q) ? q_h : kv_h);
    const uint d0 = lane * ELEMS;
{stride_decls}
    {pre_decl}

    float q_reg[ELEMS];
    const size_t q_base = size_t(bh) * HEAD_DIM + d0;
    #pragma unroll
    for (uint i = 0u; i < ELEMS; ++i) q_reg[i] = float(Q[q_base + i]);

    const uint chunk = (top_k + NUM_SPLITS - 1u) / NUM_SPLITS;
    const uint j_start = split_id * chunk;
    const uint j_end = min(j_start + chunk, top_k);

    float m_val = -1e30f;
    float l_val = 0.0f;
    float o_reg[ELEMS];
    #pragma unroll
    for (uint i = 0u; i < ELEMS; ++i) o_reg[i] = 0.0f;

    const size_t surv_base = (size_t(bi) * surv_rows + surv_h) * top_k;
    for (uint j = j_start + sg; j < j_end; j += 8u) {{
        const int tok_i = int(survivors[surv_base + j]);
        if (tok_i < 0) continue;
{load_branch}
        float score = simd_sum(psum) * SCALE;
        float m_new = metal::max(m_val, score);
        float alpha = (l_val > 0.0f) ? metal::exp(m_val - m_new) : 0.0f;
        float p = metal::exp(score - m_new);
        l_val = metal::fma(l_val, alpha, p);
        m_val = m_new;
        #pragma unroll
        for (uint i = 0u; i < ELEMS; ++i) o_reg[i] = metal::fma(o_reg[i], alpha, p * v_tmp[i]);
    }}

    threadgroup float sh_m[8];
    threadgroup float sh_l[8];
    threadgroup float sh_o[8 * HEAD_DIM];
    if (lane == 0u) {{
        sh_m[sg] = m_val;
        sh_l[sg] = l_val;
    }}
    #pragma unroll
    for (uint i = 0u; i < ELEMS; ++i) sh_o[sg * HEAD_DIM + d0 + i] = o_reg[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {{
        float m_all = -1e30f;
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {{
            if (sh_l[s] > 0.0f) m_all = metal::max(m_all, sh_m[s]);
        }}
        float l_all = 0.0f;
        float w_sg[8];
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {{
            float w = (sh_l[s] > 0.0f) ? metal::exp(sh_m[s] - m_all) : 0.0f;
            w_sg[s] = w;
            l_all += sh_l[s] * w;
        }}
        const size_t out_slot = size_t(bh) * NUM_SPLITS + split_id;
        if (lane == 0u) {{
            m_out[out_slot] = m_all;
            l_out[out_slot] = l_all;
        }}
        const size_t o_base = out_slot * HEAD_DIM + d0;
        #pragma unroll
        for (uint i = 0u; i < ELEMS; ++i) {{
            float acc = 0.0f;
            #pragma unroll
            for (uint s = 0u; s < 8u; ++s) acc = metal::fma(sh_o[s * HEAD_DIM + d0 + i], w_sg[s], acc);
            o_out[o_base + i] = acc;
        }}
    }}
    """
    sc_tag = f"sc{int(round(scale * 1_000_000))}"
    pre_tag = "_pre" if has_prefix else ""
    return mx.fast.metal_kernel(
        name=f"fast_shared_sg4d_batched_ht_q{bits}_d{head_dim}_gqa{gqa_ratio}_{sc_tag}_sp{num_splits}{pre_tag}",
        input_names=in_names,
        output_names=["o_out", "m_out", "l_out"],
        source=source,
    )


def sparse_gather_sdpa_4d_quant_ht_batched_metal(
    q_bf16: mx.array,
    k_q: tuple[mx.array, mx.array, mx.array],
    v_q: tuple[mx.array, mx.array, mx.array],
    survivors_i32: mx.array,
    *,
    bits: Literal[8, 4],
    slot_ids: mx.array | Sequence[int] | None = None,
    num_splits: int = 4,
    scale: float | None = None,
    use_quarot: bool = False,
    q_already_rotated: bool = False,
    return_rotated: bool = False,
    k_prefix_bf16: mx.array | None = None,
    v_prefix_bf16: mx.array | None = None,
    prefix_rotated: bool = False,
) -> mx.array:
    """Batched 4D quantized (`Q8`/`Q4-QuaRot` g64) `HT` FlashDecoding (`[B_act, H_q, D]`), preserving shared-`H` invariant."""
    if (k_prefix_bf16 is None) != (v_prefix_bf16 is None):
        raise ValueError("k_prefix_bf16 and v_prefix_bf16 must either both be provided or both be None.")
    b_act, h_q, head_dim = int(q_bf16.shape[0]), int(q_bf16.shape[1]), int(q_bf16.shape[2])
    b_slots, h_kv = int(k_q[0].shape[0]), int(k_q[0].shape[1])
    _validate_batched_survivors(survivors_i32, b_act, h_kv, h_q)
    slots = _validate_slot_idx(slot_ids, b_act, b_slots, allow_duplicates=True, name="slot_ids")
    has_pre = k_prefix_bf16 is not None and v_prefix_bf16 is not None
    kp4: mx.array | None = None
    vp4: mx.array | None = None
    if has_pre:
        assert k_prefix_bf16 is not None and v_prefix_bf16 is not None
        kp4 = k_prefix_bf16[None, ...] if k_prefix_bf16.ndim == 3 else k_prefix_bf16
        vp4 = v_prefix_bf16[None, ...] if v_prefix_bf16.ndim == 3 else v_prefix_bf16
        if tuple(kp4.shape) != tuple(vp4.shape):
            raise ValueError(f"k_prefix_bf16 shape {tuple(kp4.shape)} != v_prefix_bf16 shape {tuple(vp4.shape)}")
    if b_act == 0 or int(survivors_i32.shape[-1]) == 0:
        return mx.zeros((b_act, h_q, head_dim), dtype=q_bf16.dtype)
    gqa = h_q // h_kv
    eff_scale = (1.0 / math.sqrt(float(head_dim))) if scale is None else float(scale)

    bank = None
    if use_quarot:
        from .kv_quant import get_hadamard_bank  # noqa: PLC0415

        bank = get_hadamard_bank(head_dim)
        q_in = q_bf16 if q_already_rotated else bank.transform(q_bf16, inverse=False)
    else:
        q_in = q_bf16

    s_u32 = mx.array(slots, dtype=mx.uint32)
    inputs: list[mx.array] = [
        mx.contiguous(q_in),
        k_q[0], k_q[1], k_q[2],
        v_q[0], v_q[1], v_q[2],
        mx.contiguous(survivors_i32.astype(mx.int32)),
        s_u32,
    ]
    if has_pre:
        assert kp4 is not None and vp4 is not None
        if use_quarot and not prefix_rotated:
            assert bank is not None
            kp4 = bank.transform(kp4, inverse=False)
            vp4 = bank.transform(vp4, inverse=False)
        inputs.extend([mx.contiguous(kp4), mx.contiguous(vp4)])

    kern = _build_sparse_gather_sdpa_4d_quant_ht_batched_kernel(
        head_dim, gqa, bits, eff_scale, num_splits, has_pre
    )
    bh = b_act * h_q
    o_part, m_part, l_part = kern(  # guard: allow-fp32
        inputs=inputs,
        output_shapes=[(bh, num_splits, head_dim), (bh, num_splits), (bh, num_splits)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
        grid=(32, 8 * num_splits, bh),
        threadgroup=(32, 8, 1),
    )
    out = splitk_reduce_metal(o_part, m_part, l_part, head_dim=head_dim, num_splits=num_splits).reshape(
        b_act, h_q, head_dim
    )
    if use_quarot and not return_rotated:
        assert bank is not None
        out = bank.transform(out, inverse=True)
    return out


HEAD_DIM_512 = 512


@lru_cache(maxsize=32)
def _build_sparse_gather_sdpa_4d_d512_bf16_kernel(
    gqa_ratio: int,
    layout: Literal["th", "ht"],
    scale: float,
    num_splits: int = 4,
    n_sg: int = 4,
):

    assert layout in ("th", "ht")
    assert n_sg in (4, 8)
    single_pass = num_splits == 1
    if layout == "th":
        addr_code = """
        const size_t L_CAP = size_t(K_shape[1]);
        const size_t H_KV = size_t(K_shape[2]);
        const size_t slot_base = size_t(slot_id) * L_CAP * H_KV * 512u;
        """
        tok_addr = "slot_base + (size_t(tok_i) * H_KV + size_t(kv_h)) * 512u + d0"
    else:
        addr_code = """
        const size_t H_KV = size_t(K_shape[1]);
        const size_t L_CAP = size_t(K_shape[2]);
        const size_t slot_h_base = (size_t(slot_id) * H_KV + size_t(kv_h)) * L_CAP * 512u;
        """
        tok_addr = "slot_h_base + size_t(tok_i) * 512u + d0"

    if single_pass:
        out_names = ["out"]
        epilogue_store = """
        float inv_l = (l_all > 1e-12f) ? (1.0f / l_all) : 0.0f;
        const size_t o_base = size_t(q_h) * 512u + d0;
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            const uint base_d = d0 + r * 4u;
            float a0 = o_reg[r].x * w_sg[0];
            float a1 = o_reg[r].y * w_sg[0];
            float a2 = o_reg[r].z * w_sg[0];
            float a3 = o_reg[r].w * w_sg[0];
            #pragma unroll
            for (uint s = 1u; s < N_SG; ++s) {
                const uint off = (s - 1u) * 512u + base_d;
                a0 = metal::fma(sh_o[off + 0u], w_sg[s], a0);
                a1 = metal::fma(sh_o[off + 1u], w_sg[s], a1);
                a2 = metal::fma(sh_o[off + 2u], w_sg[s], a2);
                a3 = metal::fma(sh_o[off + 3u], w_sg[s], a3);
            }
            out[o_base + r * 4u + 0u] = bfloat(a0 * inv_l);
            out[o_base + r * 4u + 1u] = bfloat(a1 * inv_l);
            out[o_base + r * 4u + 2u] = bfloat(a2 * inv_l);
            out[o_base + r * 4u + 3u] = bfloat(a3 * inv_l);
        }
        """
    else:
        out_names = ["o_out", "m_out", "l_out"]
        epilogue_store = """
        const uint out_slot = q_h * NUM_SPLITS + split_id;
        if (lane == 0u) {
            m_out[out_slot] = m_all;
            l_out[out_slot] = l_all;
        }
        const size_t o_base = size_t(out_slot) * 512u + d0;
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            const uint base_d = d0 + r * 4u;
            float a0 = o_reg[r].x * w_sg[0];
            float a1 = o_reg[r].y * w_sg[0];
            float a2 = o_reg[r].z * w_sg[0];
            float a3 = o_reg[r].w * w_sg[0];
            #pragma unroll
            for (uint s = 1u; s < N_SG; ++s) {
                const uint off = (s - 1u) * 512u + base_d;
                a0 = metal::fma(sh_o[off + 0u], w_sg[s], a0);
                a1 = metal::fma(sh_o[off + 1u], w_sg[s], a1);
                a2 = metal::fma(sh_o[off + 2u], w_sg[s], a2);
                a3 = metal::fma(sh_o[off + 3u], w_sg[s], a3);
            }
            o_out[o_base + r * 4u + 0u] = a0;
            o_out[o_base + r * 4u + 1u] = a1;
            o_out[o_base + r * 4u + 2u] = a2;
            o_out[o_base + r * 4u + 3u] = a3;
        }
        """

    source = f"""
    constexpr uint GQA = {gqa_ratio}u;
    constexpr uint NUM_SPLITS = {num_splits}u;
    constexpr uint N_SG = {n_sg}u;
    constexpr float SCALE = {scale:.10f}f;

    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint split_id = threadgroup_position_in_grid.y;
    const uint q_h = threadgroup_position_in_grid.z;
    const uint kv_h = q_h / GQA;
    const uint surv_rows = survivors_shape[0];
    const uint surv_h = (surv_rows == 1u) ? 0u : ((surv_rows == Q_shape[0]) ? q_h : kv_h);
    const uint slot_id = uint(cfg[0]);
    const uint top_k = survivors_shape[1];
    const uint d0 = lane * 16u;
{addr_code}

    float4 q_reg[4];
    auto qp = _as_bf4(Q + size_t(q_h) * 512u + d0);
    #pragma unroll
    for (uint r = 0; r < 4u; ++r) {{
        bfloat4 qv = qp[r];
        q_reg[r] = float4(float(qv[0]), float(qv[1]), float(qv[2]), float(qv[3]));
    }}

    const uint chunk = (top_k + NUM_SPLITS - 1u) / NUM_SPLITS;
    const uint j_start = split_id * chunk;
    const uint j_end = min(j_start + chunk, top_k);

    float m_val = -1e30f;
    float l_val = 0.0f;
    float4 o_reg[4] = {{float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)}};

    const uint surv_base = surv_h * top_k;
    for (uint j = j_start + sg; j < j_end; j += N_SG) {{
        const int tok_i = int(survivors[surv_base + j]);
        if (tok_i < 0) continue;
        const size_t tok_base = {tok_addr};
        auto kp = _as_bf4(K + tok_base);
        auto vp = _as_bf4(V + tok_base);

        float4 p4 = float4(0.0f);
        float4 vv[4];
        #pragma unroll
        for (uint r = 0; r < 4u; ++r) {{
            bfloat4 kv = kp[r];
            bfloat4 vraw = vp[r];
            float4 kf = float4(float(kv[0]), float(kv[1]), float(kv[2]), float(kv[3]));
            vv[r] = float4(float(vraw[0]), float(vraw[1]), float(vraw[2]), float(vraw[3]));
            p4 = metal::fma(q_reg[r], kf, p4);
        }}
        float score = simd_sum(p4.x + p4.y + p4.z + p4.w) * SCALE;

        float m_new = metal::max(m_val, score);
        float alpha = (l_val > 0.0f) ? metal::exp(m_val - m_new) : 0.0f;
        float p = metal::exp(score - m_new);
        l_val = metal::fma(l_val, alpha, p);
        m_val = m_new;

        #pragma unroll
        for (uint r = 0; r < 4u; ++r) {{
            o_reg[r] = metal::fma(o_reg[r], alpha, p * vv[r]);
        }}
    }}

    threadgroup float sh_m[N_SG];
    threadgroup float sh_l[N_SG];
    threadgroup float sh_o[(N_SG - 1u) * 512u];
    if (lane == 0u) {{
        sh_m[sg] = m_val;
        sh_l[sg] = l_val;
    }}
    if (sg > 0u) {{
        const uint dst_sg = (sg - 1u) * 512u + d0;
        #pragma unroll
        for (uint r = 0; r < 4u; ++r) {{
            sh_o[dst_sg + r * 4u + 0u] = o_reg[r].x;
            sh_o[dst_sg + r * 4u + 1u] = o_reg[r].y;
            sh_o[dst_sg + r * 4u + 2u] = o_reg[r].z;
            sh_o[dst_sg + r * 4u + 3u] = o_reg[r].w;
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {{
        float m_all = -1e30f;
        #pragma unroll
        for (uint s = 0; s < N_SG; ++s) {{
            if (sh_l[s] > 0.0f) m_all = metal::max(m_all, sh_m[s]);
        }}
        float l_all = 0.0f;
        float w_sg[N_SG];
        #pragma unroll
        for (uint s = 0; s < N_SG; ++s) {{
            float w = (sh_l[s] > 0.0f) ? metal::exp(sh_m[s] - m_all) : 0.0f;
            w_sg[s] = w;
            l_all += sh_l[s] * w;
        }}
{epilogue_store}
    }}
    """
    sc_tag = "sc1" if abs(scale - 1.0) < 1e-6 else f"sc{int(round(scale * 1_000_000))}"
    return mx.fast.metal_kernel(
        name=f"fast_shared_sg4d_bf16_{layout}_d512_gqa{gqa_ratio}_{sc_tag}_sp{num_splits}_sg{n_sg}",
        input_names=["Q", "K", "V", "survivors", "cfg"],
        output_names=out_names,
        header=_METAL_ADDRSPACE_HELPERS,
        source=source,
    )


def sparse_gather_sdpa_4d_d512_bf16_metal(
    q_bf16: mx.array,
    k_4d_bf16: mx.array,
    v_4d_bf16: mx.array,
    survivors_i32: mx.array,
    *,
    layout: Literal["th", "ht"] = "th",
    slot_id: int = 0,
    scale: float = 1.0,
    num_splits: int = 4,
    n_sg: int = 4,
) -> mx.array:

    h_q = int(q_bf16.shape[0])
    h_kv = int(k_4d_bf16.shape[2]) if layout == "th" else int(k_4d_bf16.shape[1])
    gqa = h_q // h_kv
    kern = _build_sparse_gather_sdpa_4d_d512_bf16_kernel(gqa, layout, float(scale), num_splits, n_sg)
    cfg = mx.array([int(slot_id)], dtype=mx.uint32)
    inputs = [mx.contiguous(q_bf16), k_4d_bf16, v_4d_bf16, mx.contiguous(survivors_i32.astype(mx.int32)), cfg]
    if num_splits == 1:
        (out,) = kern(
            inputs=inputs,
            output_shapes=[(h_q, HEAD_DIM_512)],
            output_dtypes=[mx.bfloat16],
            grid=(32, n_sg, h_q),
            threadgroup=(32, n_sg, 1),
        )
        return out
    o_part, m_part, l_part = kern(  # guard: allow-fp32
        inputs=inputs,
        output_shapes=[(h_q, num_splits, HEAD_DIM_512), (h_q, num_splits), (h_q, num_splits)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
        grid=(32, n_sg * num_splits, h_q),
        threadgroup=(32, n_sg, 1),
    )
    return splitk_reduce_metal(o_part, m_part, l_part, head_dim=HEAD_DIM_512, num_splits=num_splits)


@lru_cache(maxsize=32)
def _build_sparse_gather_sdpa_4d_d512_kvi8_th_kernel(
    gqa_ratio: int,
    scale: float,
    num_splits: int = 4,
    n_sg: int = 4,
    qh_per_tg: int = 2,
):

    assert n_sg in (4, 8)
    assert qh_per_tg in (1, 2)
    assert gqa_ratio % qh_per_tg == 0
    single_pass = num_splits == 1

    if qh_per_tg == 1:
        q_load = """
    float4 q0[4];
    auto qp0 = _as_bf4(Q + size_t(q_h0) * 512u + d0);
    #pragma unroll
    for (uint r = 0; r < 4u; ++r) {
        bfloat4 qv = qp0[r];
        q0[r] = float4(float(qv[0]), float(qv[1]), float(qv[2]), float(qv[3]));
    }
    float m0 = -1e30f, l0 = 0.0f;
    float4 o0[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
        """
        loop_body = """
        float4 p0 = float4(0.0f);
        float4 vv[4];
        #pragma unroll
        for (uint r = 0; r < 4u; ++r) {
            vec<int8_t, 4> kv = kp[r];
            vec<int8_t, 4> vr = vp[r];
            float4 kf = float4(float(kv[0]), float(kv[1]), float(kv[2]), float(kv[3]));
            vv[r] = float4(float(vr[0]), float(vr[1]), float(vr[2]), float(vr[3]));
            p0 = metal::fma(q0[r], kf, p0);
        }
        float sc0 = simd_sum(p0.x + p0.y + p0.z + p0.w) * ksc * SCALE;
        float mn0 = metal::max(m0, sc0);
        float a0 = (l0 > 0.0f) ? metal::exp(m0 - mn0) : 0.0f;
        float e0 = metal::exp(sc0 - mn0);
        l0 = metal::fma(l0, a0, e0);
        m0 = mn0;
        float pv0 = e0 * vsc;
        #pragma unroll
        for (uint r = 0; r < 4u; ++r) o0[r] = metal::fma(o0[r], a0, pv0 * vv[r]);
        """
        sh_decl = """
    threadgroup float sh_m0[N_SG], sh_l0[N_SG];
    threadgroup float sh_o0[(N_SG - 1u) * 512u];
    if (lane == 0u) { sh_m0[sg] = m0; sh_l0[sg] = l0; }
    if (sg > 0u) {
        const uint dst0 = (sg - 1u) * 512u + d0;
        #pragma unroll
        for (uint r = 0; r < 4u; ++r) {
            sh_o0[dst0 + r * 4u + 0u] = o0[r].x;
            sh_o0[dst0 + r * 4u + 1u] = o0[r].y;
            sh_o0[dst0 + r * 4u + 2u] = o0[r].z;
            sh_o0[dst0 + r * 4u + 3u] = o0[r].w;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
        """
        if single_pass:
            out_names = ["out"]
            reduce_code = """
    if (sg == 0u) {
        float ma = -1e30f;
        #pragma unroll
        for (uint s = 0; s < N_SG; ++s) if (sh_l0[s] > 0.0f) ma = metal::max(ma, sh_m0[s]);
        float la = 0.0f, w[N_SG];
        #pragma unroll
        for (uint s = 0; s < N_SG; ++s) {
            float ws = (sh_l0[s] > 0.0f) ? metal::exp(sh_m0[s] - ma) : 0.0f;
            w[s] = ws; la += sh_l0[s] * ws;
        }
        float il = (la > 1e-12f) ? (1.0f / la) : 0.0f;
        const size_t ob = size_t(q_h0) * 512u + d0;
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            const uint base_d = d0 + r * 4u;
            float a0 = o0[r].x * w[0];
            float a1 = o0[r].y * w[0];
            float a2 = o0[r].z * w[0];
            float a3 = o0[r].w * w[0];
            #pragma unroll
            for (uint s = 1u; s < N_SG; ++s) {
                const uint off = (s - 1u) * 512u + base_d;
                a0 = metal::fma(sh_o0[off + 0u], w[s], a0);
                a1 = metal::fma(sh_o0[off + 1u], w[s], a1);
                a2 = metal::fma(sh_o0[off + 2u], w[s], a2);
                a3 = metal::fma(sh_o0[off + 3u], w[s], a3);
            }
            out[ob + r * 4u + 0u] = bfloat(a0 * il);
            out[ob + r * 4u + 1u] = bfloat(a1 * il);
            out[ob + r * 4u + 2u] = bfloat(a2 * il);
            out[ob + r * 4u + 3u] = bfloat(a3 * il);
        }
    }
            """
        else:
            out_names = ["o_out", "m_out", "l_out"]
            reduce_code = """
    if (sg == 0u) {
        float ma = -1e30f;
        #pragma unroll
        for (uint s = 0; s < N_SG; ++s) if (sh_l0[s] > 0.0f) ma = metal::max(ma, sh_m0[s]);
        float la = 0.0f, w[N_SG];
        #pragma unroll
        for (uint s = 0; s < N_SG; ++s) {
            float ws = (sh_l0[s] > 0.0f) ? metal::exp(sh_m0[s] - ma) : 0.0f;
            w[s] = ws; la += sh_l0[s] * ws;
        }
        const uint os = q_h0 * NUM_SPLITS + split_id;
        if (lane == 0u) { m_out[os] = ma; l_out[os] = la; }
        const size_t ob = size_t(os) * 512u + d0;
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            const uint base_d = d0 + r * 4u;
            float a0 = o0[r].x * w[0];
            float a1 = o0[r].y * w[0];
            float a2 = o0[r].z * w[0];
            float a3 = o0[r].w * w[0];
            #pragma unroll
            for (uint s = 1u; s < N_SG; ++s) {
                const uint off = (s - 1u) * 512u + base_d;
                a0 = metal::fma(sh_o0[off + 0u], w[s], a0);
                a1 = metal::fma(sh_o0[off + 1u], w[s], a1);
                a2 = metal::fma(sh_o0[off + 2u], w[s], a2);
                a3 = metal::fma(sh_o0[off + 3u], w[s], a3);
            }
            o_out[ob + r * 4u + 0u] = a0;
            o_out[ob + r * 4u + 1u] = a1;
            o_out[ob + r * 4u + 2u] = a2;
            o_out[ob + r * 4u + 3u] = a3;
        }
    }
            """
    else:
        assert n_sg == 4, "qh_per_tg=2 requires n_sg=4 to fit 16 KB TG SRAM"
        q_load = """
    bfloat4 q0[4], q1[4];
    auto qp0 = _as_bf4(Q + size_t(q_h0) * 512u + d0);
    auto qp1 = _as_bf4(Q + size_t(q_h0 + 1u) * 512u + d0);
    #pragma unroll
    for (uint r = 0; r < 4u; ++r) {
        q0[r] = qp0[r];
        q1[r] = qp1[r];
    }
    float m0 = -1e30f, l0 = 0.0f, m1 = -1e30f, l1 = 0.0f;
    float4 o0[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
    float4 o1[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
        """
        loop_body = """
        float4 p0 = float4(0.0f), p1 = float4(0.0f);
        vec<int8_t, 4> vr[4];
        #pragma unroll
        for (uint r = 0; r < 4u; ++r) {
            vec<int8_t, 4> kv = kp[r];
            vr[r] = vp[r];
            float4 kf = float4(float(kv[0]), float(kv[1]), float(kv[2]), float(kv[3]));
            float4 qf0 = float4(float(q0[r][0]), float(q0[r][1]), float(q0[r][2]), float(q0[r][3]));
            float4 qf1 = float4(float(q1[r][0]), float(q1[r][1]), float(q1[r][2]), float(q1[r][3]));
            p0 = metal::fma(qf0, kf, p0);
            p1 = metal::fma(qf1, kf, p1);
        }
        float sc0 = simd_sum(p0.x + p0.y + p0.z + p0.w) * ksc * SCALE;
        float sc1 = simd_sum(p1.x + p1.y + p1.z + p1.w) * ksc * SCALE;
        float mn0 = metal::max(m0, sc0), mn1 = metal::max(m1, sc1);
        float a0 = (l0 > 0.0f) ? metal::exp(m0 - mn0) : 0.0f;
        float a1 = (l1 > 0.0f) ? metal::exp(m1 - mn1) : 0.0f;
        float e0 = metal::exp(sc0 - mn0), e1 = metal::exp(sc1 - mn1);
        l0 = metal::fma(l0, a0, e0); m0 = mn0;
        l1 = metal::fma(l1, a1, e1); m1 = mn1;
        float pv0 = e0 * vsc, pv1 = e1 * vsc;
        #pragma unroll
        for (uint r = 0; r < 4u; ++r) {
            float4 vrf = float4(float(vr[r][0]), float(vr[r][1]), float(vr[r][2]), float(vr[r][3]));
            o0[r] = metal::fma(o0[r], a0, pv0 * vrf);
            o1[r] = metal::fma(o1[r], a1, pv1 * vrf);
        }
        """
        sh_decl = """
    threadgroup float sh_m[2][N_SG], sh_l[2][N_SG];
    threadgroup float sh_o[2][(N_SG - 1u) * 512u];
    if (lane == 0u) {
        sh_m[0][sg] = m0; sh_l[0][sg] = l0;
        sh_m[1][sg] = m1; sh_l[1][sg] = l1;
    }
    if (sg != 0u) {
        const uint dst0 = (sg - 1u) * 512u + d0;
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            sh_o[0][dst0 + r * 4u + 0u] = o0[r].x;
            sh_o[0][dst0 + r * 4u + 1u] = o0[r].y;
            sh_o[0][dst0 + r * 4u + 2u] = o0[r].z;
            sh_o[0][dst0 + r * 4u + 3u] = o0[r].w;
        }
    }
    if (sg != 1u) {
        const uint dst1 = ((sg == 0u) ? 0u : (sg - 1u)) * 512u + d0;
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            sh_o[1][dst1 + r * 4u + 0u] = o1[r].x;
            sh_o[1][dst1 + r * 4u + 1u] = o1[r].y;
            sh_o[1][dst1 + r * 4u + 2u] = o1[r].z;
            sh_o[1][dst1 + r * 4u + 3u] = o1[r].w;
        }
    }
    float4 o_keep0 = (sg == 0u) ? o0[0] : o1[0];
    float4 o_keep1 = (sg == 0u) ? o0[1] : o1[1];
    float4 o_keep2 = (sg == 0u) ? o0[2] : o1[2];
    float4 o_keep3 = (sg == 0u) ? o0[3] : o1[3];
    threadgroup_barrier(mem_flags::mem_threadgroup);
        """
        if single_pass:
            out_names = ["out"]
            reduce_code = """
    if (sg < 2u) {
        uint hh = sg;
        float ma = -1e30f;
        #pragma unroll
        for (uint s = 0; s < N_SG; ++s) if (sh_l[hh][s] > 0.0f) ma = metal::max(ma, sh_m[hh][s]);
        float w0 = (sh_l[hh][0] > 0.0f) ? metal::exp(sh_m[hh][0] - ma) : 0.0f;
        float w1 = (sh_l[hh][1] > 0.0f) ? metal::exp(sh_m[hh][1] - ma) : 0.0f;
        float w2 = (sh_l[hh][2] > 0.0f) ? metal::exp(sh_m[hh][2] - ma) : 0.0f;
        float w3 = (sh_l[hh][3] > 0.0f) ? metal::exp(sh_m[hh][3] - ma) : 0.0f;
        float la = sh_l[hh][0] * w0 + sh_l[hh][1] * w1 + sh_l[hh][2] * w2 + sh_l[hh][3] * w3;
        const float w_self = (hh == 0u) ? w0 : w1;
        const float w_s0   = (hh == 0u) ? w1 : w0;
        const float w_s1   = w2;
        const float w_s2   = w3;
        float il = (la > 1e-12f) ? (1.0f / la) : 0.0f;
        const size_t ob = size_t(q_h0 + hh) * 512u + d0;
        const float4 ok[4] = {o_keep0, o_keep1, o_keep2, o_keep3};
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            const float4 own = ok[r];
            const uint base_d = d0 + r * 4u;
            float a0 = metal::fma(sh_o[hh][2u * 512u + base_d + 0u], w_s2, metal::fma(sh_o[hh][1u * 512u + base_d + 0u], w_s1, metal::fma(sh_o[hh][base_d + 0u], w_s0, own.x * w_self)));
            float a1 = metal::fma(sh_o[hh][2u * 512u + base_d + 1u], w_s2, metal::fma(sh_o[hh][1u * 512u + base_d + 1u], w_s1, metal::fma(sh_o[hh][base_d + 1u], w_s0, own.y * w_self)));
            float a2 = metal::fma(sh_o[hh][2u * 512u + base_d + 2u], w_s2, metal::fma(sh_o[hh][1u * 512u + base_d + 2u], w_s1, metal::fma(sh_o[hh][base_d + 2u], w_s0, own.z * w_self)));
            float a3 = metal::fma(sh_o[hh][2u * 512u + base_d + 3u], w_s2, metal::fma(sh_o[hh][1u * 512u + base_d + 3u], w_s1, metal::fma(sh_o[hh][base_d + 3u], w_s0, own.w * w_self)));
            out[ob + r * 4u + 0u] = bfloat(a0 * il);
            out[ob + r * 4u + 1u] = bfloat(a1 * il);
            out[ob + r * 4u + 2u] = bfloat(a2 * il);
            out[ob + r * 4u + 3u] = bfloat(a3 * il);
        }
    }
            """
        else:
            out_names = ["o_out", "m_out", "l_out"]
            reduce_code = """
    if (sg < 2u) {
        uint hh = sg;
        float ma = -1e30f;
        #pragma unroll
        for (uint s = 0; s < N_SG; ++s) if (sh_l[hh][s] > 0.0f) ma = metal::max(ma, sh_m[hh][s]);
        float w0 = (sh_l[hh][0] > 0.0f) ? metal::exp(sh_m[hh][0] - ma) : 0.0f;
        float w1 = (sh_l[hh][1] > 0.0f) ? metal::exp(sh_m[hh][1] - ma) : 0.0f;
        float w2 = (sh_l[hh][2] > 0.0f) ? metal::exp(sh_m[hh][2] - ma) : 0.0f;
        float w3 = (sh_l[hh][3] > 0.0f) ? metal::exp(sh_m[hh][3] - ma) : 0.0f;
        float la = sh_l[hh][0] * w0 + sh_l[hh][1] * w1 + sh_l[hh][2] * w2 + sh_l[hh][3] * w3;
        const float w_self = (hh == 0u) ? w0 : w1;
        const float w_s0   = (hh == 0u) ? w1 : w0;
        const float w_s1   = w2;
        const float w_s2   = w3;
        const uint os = (q_h0 + hh) * NUM_SPLITS + split_id;
        if (lane == 0u) { m_out[os] = ma; l_out[os] = la; }
        const size_t ob = size_t(os) * 512u + d0;
        const float4 ok[4] = {o_keep0, o_keep1, o_keep2, o_keep3};
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            const float4 own = ok[r];
            const uint base_d = d0 + r * 4u;
            o_out[ob + r * 4u + 0u] = metal::fma(sh_o[hh][2u * 512u + base_d + 0u], w_s2, metal::fma(sh_o[hh][1u * 512u + base_d + 0u], w_s1, metal::fma(sh_o[hh][base_d + 0u], w_s0, own.x * w_self)));
            o_out[ob + r * 4u + 1u] = metal::fma(sh_o[hh][2u * 512u + base_d + 1u], w_s2, metal::fma(sh_o[hh][1u * 512u + base_d + 1u], w_s1, metal::fma(sh_o[hh][base_d + 1u], w_s0, own.y * w_self)));
            o_out[ob + r * 4u + 2u] = metal::fma(sh_o[hh][2u * 512u + base_d + 2u], w_s2, metal::fma(sh_o[hh][1u * 512u + base_d + 2u], w_s1, metal::fma(sh_o[hh][base_d + 2u], w_s0, own.z * w_self)));
            o_out[ob + r * 4u + 3u] = metal::fma(sh_o[hh][2u * 512u + base_d + 3u], w_s2, metal::fma(sh_o[hh][1u * 512u + base_d + 3u], w_s1, metal::fma(sh_o[hh][base_d + 3u], w_s0, own.w * w_self)));
        }
    }
            """

    source = f"""
    constexpr uint GQA = {gqa_ratio}u;
    constexpr uint NUM_SPLITS = {num_splits}u;
    constexpr uint N_SG = {n_sg}u;
    constexpr uint QH_PER_TG = {qh_per_tg}u;
    constexpr float SCALE = {scale:.10f}f;

    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint split_id = threadgroup_position_in_grid.y;
    const uint q_h0 = threadgroup_position_in_grid.z * QH_PER_TG;
    const uint kv_h = q_h0 / GQA;
    const uint surv_rows = survivors_shape[0];
    const uint surv_h = (surv_rows == 1u) ? 0u : ((surv_rows == Q_shape[0]) ? q_h0 : kv_h);
    const uint slot_id = uint(cfg[0]);
    const uint top_k = survivors_shape[1];
    const uint d0 = lane * 16u;

    const size_t L_CAP = size_t(K_shape[1]);
    const size_t H_KV = size_t(K_shape[2]);
    const size_t slot_tok_base = size_t(slot_id) * L_CAP * H_KV;
{q_load}

    const uint chunk = (top_k + NUM_SPLITS - 1u) / NUM_SPLITS;
    const uint j_start = split_id * chunk;
    const uint j_end = min(j_start + chunk, top_k);
    const uint surv_base = surv_h * top_k;

    for (uint j = j_start + sg; j < j_end; j += N_SG) {{
        const int tok_i = int(survivors[surv_base + j]);
        if (tok_i < 0) continue;
        const size_t th_idx = slot_tok_base + size_t(tok_i) * H_KV + size_t(kv_h);
        const float ksc = float(K_s[th_idx]);
        const float vsc = float(V_s[th_idx]);
        const size_t vec_off = th_idx * 512u + d0;
        auto kp = _as_i8x4(K + vec_off);
        auto vp = _as_i8x4(V + vec_off);
{loop_body}
    }}
{sh_decl}
{reduce_code}
    """
    sc_tag = "sc1" if abs(scale - 1.0) < 1e-6 else f"sc{int(round(scale * 1_000_000))}"
    return mx.fast.metal_kernel(
        name=f"fast_shared_sg4d_kvi8_th_d512_gqa{gqa_ratio}_{sc_tag}_sp{num_splits}_sg{n_sg}_qh{qh_per_tg}",
        input_names=["Q", "K", "K_s", "V", "V_s", "survivors", "cfg"],
        output_names=out_names,
        header=_METAL_ADDRSPACE_HELPERS,
        source=source,
    )


def sparse_gather_sdpa_4d_d512_kvi8_th_metal(
    q_bf16: mx.array,
    k_i8_4d: mx.array,
    k_s_3d: mx.array,
    v_i8_4d: mx.array,
    v_s_3d: mx.array,
    survivors_i32: mx.array,
    *,
    slot_id: int = 0,
    scale: float = 1.0,
    num_splits: int = 4,
    n_sg: int = 4,
    qh_per_tg: int = 2,
) -> mx.array:

    h_q = int(q_bf16.shape[0])
    h_kv = int(k_i8_4d.shape[2])
    gqa = h_q // h_kv
    eff_qh = qh_per_tg if (gqa % qh_per_tg == 0 and int(survivors_i32.shape[0]) != h_q) else 1
    eff_sg = 4 if eff_qh == 2 else n_sg
    kern = _build_sparse_gather_sdpa_4d_d512_kvi8_th_kernel(gqa, float(scale), num_splits, eff_sg, eff_qh)
    cfg = mx.array([int(slot_id)], dtype=mx.uint32)
    inputs = [
        mx.contiguous(q_bf16),
        k_i8_4d,
        k_s_3d,
        v_i8_4d,
        v_s_3d,
        mx.contiguous(survivors_i32.astype(mx.int32)),
        cfg,
    ]
    n_z = h_q // eff_qh
    if num_splits == 1:
        (out,) = kern(
            inputs=inputs,
            output_shapes=[(h_q, HEAD_DIM_512)],
            output_dtypes=[mx.bfloat16],
            grid=(32, eff_sg, n_z),
            threadgroup=(32, eff_sg, 1),
        )
        return out
    o_part, m_part, l_part = kern(  # guard: allow-fp32
        inputs=inputs,
        output_shapes=[(h_q, num_splits, HEAD_DIM_512), (h_q, num_splits), (h_q, num_splits)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
        grid=(32, eff_sg * num_splits, n_z),
        threadgroup=(32, eff_sg, 1),
    )
    return splitk_reduce_metal(o_part, m_part, l_part, head_dim=HEAD_DIM_512, num_splits=num_splits)


@lru_cache(maxsize=64)
def _build_sparse_gather_sdpa_4d_d512_kvi8_th_batched_kernel(
    gqa_ratio: int,
    scale: float,
    num_splits: int = 4,
    n_sg: int = 4,
    has_prefix: bool = False,
):
    """Batched 4D (`B_act >= 1`) symmetric `kv_i8` `TH` `D=512` FlashDecoding with optional `1x` BF16 shared prefix."""
    assert n_sg in (4, 8)
    in_names = ["Q", "K", "K_s", "V", "V_s", "survivors", "slot_ids"]
    if has_prefix:
        in_names.extend(["K_pre", "V_pre"])
        pre_decl = "const size_t L_PRE = size_t(K_pre_shape[1]);"
        loop_load = """
        const uint tok_u = uint(tok_i);
        float4 p0 = float4(0.0f);
        float4 vv[4];
        float ksc = 1.0f;
        float vsc = 1.0f;
        if (tok_u < uint(L_PRE)) {
            const size_t p_off = (size_t(tok_u) * H_KV + size_t(kv_h)) * 512u + d0;
            auto kp = _as_bf4(K_pre + p_off);
            auto vp = _as_bf4(V_pre + p_off);
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                bfloat4 kv = kp[r];
                bfloat4 vr = vp[r];
                float4 kf = float4(float(kv[0]), float(kv[1]), float(kv[2]), float(kv[3]));
                float4 qf = float4(float(q0[r][0]), float(q0[r][1]), float(q0[r][2]), float(q0[r][3]));
                vv[r] = float4(float(vr[0]), float(vr[1]), float(vr[2]), float(vr[3]));
                p0 = metal::fma(qf, kf, p0);
            }
        } else {
            const uint suf_t = tok_u - uint(L_PRE);
            if (suf_t >= uint(L_CAP)) continue;
            const size_t th_idx = slot_tok_base + size_t(suf_t) * H_KV + size_t(kv_h);
            ksc = float(K_s[th_idx]);
            vsc = float(V_s[th_idx]);
            const size_t vec_off = th_idx * 512u + d0;
            auto kp = _as_i8x4(K + vec_off);
            auto vp = _as_i8x4(V + vec_off);
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                vec<int8_t, 4> kv = kp[r];
                vec<int8_t, 4> vr = vp[r];
                float4 kf = float4(float(kv[0]), float(kv[1]), float(kv[2]), float(kv[3]));
                float4 qf = float4(float(q0[r][0]), float(q0[r][1]), float(q0[r][2]), float(q0[r][3]));
                vv[r] = float4(float(vr[0]), float(vr[1]), float(vr[2]), float(vr[3]));
                p0 = metal::fma(qf, kf, p0);
            }
        }
        """
    else:
        pre_decl = ""
        loop_load = """
        const uint suf_t = uint(tok_i);
        if (suf_t >= uint(L_CAP)) continue;
        const size_t th_idx = slot_tok_base + size_t(suf_t) * H_KV + size_t(kv_h);
        const float ksc = float(K_s[th_idx]);
        const float vsc = float(V_s[th_idx]);
        const size_t vec_off = th_idx * 512u + d0;
        auto kp = _as_i8x4(K + vec_off);
        auto vp = _as_i8x4(V + vec_off);
        float4 p0 = float4(0.0f);
        float4 vv[4];
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            vec<int8_t, 4> kv = kp[r];
            vec<int8_t, 4> vr = vp[r];
            float4 kf = float4(float(kv[0]), float(kv[1]), float(kv[2]), float(kv[3]));
            float4 qf = float4(float(q0[r][0]), float(q0[r][1]), float(q0[r][2]), float(q0[r][3]));
            vv[r] = float4(float(vr[0]), float(vr[1]), float(vr[2]), float(vr[3]));
            p0 = metal::fma(qf, kf, p0);
        }
        """

    source = f"""
    constexpr uint GQA = {gqa_ratio}u;
    constexpr uint NUM_SPLITS = {num_splits}u;
    constexpr uint N_SG = {n_sg}u;
    constexpr float SCALE = {scale:.10f}f;

    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint split_id = threadgroup_position_in_grid.y;
    const uint bh = threadgroup_position_in_grid.z;
    const uint H_Q = uint(Q_shape[1]);
    const uint bi = bh / H_Q;
    const uint q_h = bh % H_Q;
    const uint kv_h = q_h / GQA;
    const uint slot_id = uint(slot_ids[bi]);
    const uint surv_rows = uint(survivors_shape[1]);
    const uint top_k = uint(survivors_shape[2]);
    const uint surv_h = (surv_rows == 1u) ? 0u : ((surv_rows == H_Q) ? q_h : kv_h);
    const uint d0 = lane * 16u;

    const size_t L_CAP = size_t(K_shape[1]);
    const size_t H_KV = size_t(K_shape[2]);
    const size_t slot_tok_base = size_t(slot_id) * L_CAP * H_KV;
    {pre_decl}

    bfloat4 q0[4];
    auto qp0 = _as_bf4(Q + size_t(bh) * 512u + d0);
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {{
        q0[r] = qp0[r];
    }}

    const uint chunk = (top_k + NUM_SPLITS - 1u) / NUM_SPLITS;
    const uint j_start = split_id * chunk;
    const uint j_end = min(j_start + chunk, top_k);
    const size_t surv_base = (size_t(bi) * surv_rows + surv_h) * top_k;

    float m0 = -1e30f, l0 = 0.0f;
    float4 o0[4] = {{float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)}};

    for (uint j = j_start + sg; j < j_end; j += N_SG) {{
        const int tok_i = int(survivors[surv_base + j]);
        if (tok_i < 0) continue;
{loop_load}
        float sc0 = simd_sum(p0.x + p0.y + p0.z + p0.w) * ksc * SCALE;
        float mn0 = metal::max(m0, sc0);
        float a0 = (l0 > 0.0f) ? metal::exp(m0 - mn0) : 0.0f;
        float e0 = metal::exp(sc0 - mn0);
        l0 = metal::fma(l0, a0, e0);
        m0 = mn0;
        float pv0 = e0 * vsc;
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) o0[r] = metal::fma(o0[r], a0, pv0 * vv[r]);
    }}

    threadgroup float sh_m[N_SG], sh_l[N_SG];
    threadgroup float sh_o[(N_SG - 1u) * 512u];
    if (lane == 0u) {{ sh_m[sg] = m0; sh_l[sg] = l0; }}
    if (sg > 0u) {{
        const uint dst0 = (sg - 1u) * 512u + d0;
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {{
            sh_o[dst0 + r * 4u + 0u] = o0[r].x;
            sh_o[dst0 + r * 4u + 1u] = o0[r].y;
            sh_o[dst0 + r * 4u + 2u] = o0[r].z;
            sh_o[dst0 + r * 4u + 3u] = o0[r].w;
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {{
        float ma = -1e30f;
        #pragma unroll
        for (uint s = 0u; s < N_SG; ++s) if (sh_l[s] > 0.0f) ma = metal::max(ma, sh_m[s]);
        float la = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < N_SG; ++s) {{
            float ws = (sh_l[s] > 0.0f) ? metal::exp(sh_m[s] - ma) : 0.0f;
            if (lane == 0u) sh_m[s] = ws;
            la += sh_l[s] * ws;
        }}
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const size_t os = size_t(bh) * NUM_SPLITS + split_id;
        if (lane == 0u) {{ m_out[os] = ma; l_out[os] = la; }}
        const size_t ob = os * 512u + d0;
        const float w0 = sh_m[0];
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {{
            const uint base_d = d0 + r * 4u;
            float a0 = o0[r].x * w0;
            float a1 = o0[r].y * w0;
            float a2 = o0[r].z * w0;
            float a3 = o0[r].w * w0;
            #pragma unroll
            for (uint s = 1u; s < N_SG; ++s) {{
                const float ws = sh_m[s];
                const uint off = (s - 1u) * 512u + base_d;
                a0 = metal::fma(sh_o[off + 0u], ws, a0);
                a1 = metal::fma(sh_o[off + 1u], ws, a1);
                a2 = metal::fma(sh_o[off + 2u], ws, a2);
                a3 = metal::fma(sh_o[off + 3u], ws, a3);
            }}
            o_out[ob + r * 4u + 0u] = a0;
            o_out[ob + r * 4u + 1u] = a1;
            o_out[ob + r * 4u + 2u] = a2;
            o_out[ob + r * 4u + 3u] = a3;
        }}
    }}
    """
    sc_tag = "sc1" if abs(scale - 1.0) < 1e-6 else f"sc{int(round(scale * 1_000_000))}"
    pre_tag = "_pre" if has_prefix else ""
    return mx.fast.metal_kernel(
        name=f"fast_shared_sg4d_batched_kvi8_th_d512_gqa{gqa_ratio}_{sc_tag}_sp{num_splits}_sg{n_sg}{pre_tag}",
        input_names=in_names,
        output_names=["o_out", "m_out", "l_out"],
        header=_METAL_ADDRSPACE_HELPERS,
        source=source,
    )


def sparse_gather_sdpa_4d_d512_kvi8_th_batched_metal(
    q_bf16: mx.array,
    k_i8_4d: mx.array,
    k_s_3d: mx.array,
    v_i8_4d: mx.array,
    v_s_3d: mx.array,
    survivors_i32: mx.array,
    *,
    slot_ids: mx.array | Sequence[int] | None = None,
    scale: float = 1.0,
    num_splits: int = 4,
    n_sg: int = 4,
    k_prefix_bf16: mx.array | None = None,
    v_prefix_bf16: mx.array | None = None,
) -> mx.array:
    """Batched 4D (`B_act >= 1`) symmetric `kv_i8` `TH` `D=512` FlashDecoding (`[B_act, H_q, 512]` bf16)."""
    if (k_prefix_bf16 is None) != (v_prefix_bf16 is None):
        raise ValueError("k_prefix_bf16 and v_prefix_bf16 must either both be provided or both be None.")
    b_act, h_q = int(q_bf16.shape[0]), int(q_bf16.shape[1])
    b_slots, h_kv = int(k_i8_4d.shape[0]), int(k_i8_4d.shape[2])
    _validate_batched_survivors(survivors_i32, b_act, h_kv, h_q)
    slots = _validate_slot_idx(slot_ids, b_act, b_slots, allow_duplicates=True, name="slot_ids")
    has_pre = k_prefix_bf16 is not None and v_prefix_bf16 is not None
    kp4: mx.array | None = None
    vp4: mx.array | None = None
    if has_pre:
        assert k_prefix_bf16 is not None and v_prefix_bf16 is not None
        kp4 = k_prefix_bf16[None, ...] if k_prefix_bf16.ndim == 3 else k_prefix_bf16
        vp4 = v_prefix_bf16[None, ...] if v_prefix_bf16.ndim == 3 else v_prefix_bf16
        if tuple(kp4.shape) != tuple(vp4.shape):
            raise ValueError(f"k_prefix_bf16 shape {tuple(kp4.shape)} != v_prefix_bf16 shape {tuple(vp4.shape)}")
    if b_act == 0 or int(survivors_i32.shape[-1]) == 0:
        return mx.zeros((b_act, h_q, HEAD_DIM_512), dtype=q_bf16.dtype)
    gqa = h_q // h_kv
    kern = _build_sparse_gather_sdpa_4d_d512_kvi8_th_batched_kernel(gqa, float(scale), num_splits, n_sg, has_pre)
    s_u32 = mx.array(slots, dtype=mx.uint32)
    inputs: list[mx.array] = [
        mx.contiguous(q_bf16),
        k_i8_4d, k_s_3d, v_i8_4d, v_s_3d,
        mx.contiguous(survivors_i32.astype(mx.int32)),
        s_u32,
    ]
    if has_pre:
        assert kp4 is not None and vp4 is not None
        inputs.extend([mx.contiguous(kp4), mx.contiguous(vp4)])
    bh = b_act * h_q
    o_part, m_part, l_part = kern(  # guard: allow-fp32
        inputs=inputs,
        output_shapes=[(bh, num_splits, HEAD_DIM_512), (bh, num_splits), (bh, num_splits)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
        grid=(32, n_sg * num_splits, bh),
        threadgroup=(32, n_sg, 1),
    )
    return splitk_reduce_metal(o_part, m_part, l_part, head_dim=HEAD_DIM_512, num_splits=num_splits).reshape(
        b_act, h_q, HEAD_DIM_512
    )
