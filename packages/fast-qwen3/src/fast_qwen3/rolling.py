"""Continuous-batching rolling slot caches and decode loop for `FastQwen3Model` (`M4` / `M5+`)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import os
import sys
import threading
import time
from typing import Any, Literal

import mlx.core as mx
import numpy as np

from fast_shared.gdn_cache import RollingDeltaSlotCache as _SharedRollingDeltaSlotCache
from fast_shared.sparse_kv import (
    SparseKvLayerGroup,
    SparseKvPagePool,
    SparseKvSlotBuffer,
    SparsePrefixPagesChunk,
    _FAST_INT_SEQ_TYPES,
    _IS_ALL_EXACT_INTS,
    defer_pending_zero_flushes,
    planes_all_hit_writable_window,
    probe_sparse_kv_capabilities,
    prune_pending_zero_targets,
    recommended_sparse_kv_budget_bytes,
    release_sparse_shared_pins,
    require_strict_int,
    restore_sparse_slot_ranges_locked,
    rollback_sparse_targets,
    snapshot_sparse_targets,
    validate_and_normalize_sparse_args,
    validate_use_placement_sparse,
)
from fast_shared.grammar import (
    GrammarHelper,
    _effective_rollback_cap,
    apply_loop_breaker_penalties_1d,
    compute_loop_breaker_penalties,
    consume_tokens_non_poisoning,
    detect_catastrophic_token_loop,
    grammar_is_clean_stop,
    resolve_grammar_termination,
    rollback_matcher_exact,
    safe_argmax_1d,
    supports_deep_copy,
    supports_zero_clone_rollback,
)
from fast_shared.hw_check import should_force_fused_d256_sdpa
from fast_shared.kv_quant import _bf16_sdpa_with_lse, get_hadamard_bank, kv_dequant_eval_disabled
from fast_shared._kv_decode_metal import merge_attention_lse_log2, should_use_hydragen_prefix_split
from fast_shared.pld_drafter import filter_drafts_with_grammar
from fast_shared.suffix_drafter import CascadeRouterState, SessionSuffixTree

from .gdn_kernels import (
    GDN_BLK32_STATE_MODES,
    fused_gdn_pre_recurrence,
    fused_gdn_pre_recurrence_varlen,
    gdn_delta_update_slot_indexed,
    gdn_delta_update_slot_indexed_varlen,
    gdn_layer_state_mode,
    normalize_gdn_state_mode,
    resolve_gdn_state_mode,
)
from .kernels import apply_partial_rope_trig, fused_sigmoid_attn_gate
from .model import (
    _EXACT_VERIFY_MODE,
    DeltaSlotCache,
    FastQwen3Model,
    GrowingKVCache,
    _apply_maybe_exact_group,
    _apply_maybe_exact_linear,
    _use_gdn_metal_override,
    exact_gdn_order,
    exact_verify_context,
)
from .mtp_drafter import (
    CASCADE_SUFFIX_MIN_MATCH_LEN,
    DENSE_QWEN3_C_TGT,
    DENSE_SUFFIX_MAX_DRAFT_K,
    Qwen3MtpCatchupController,
    _fn_accepts_kwarg,
    _preserve_whitespace_guard,
    draft_suffix_candidates_qwen3,
    recommended_draft_k,
    resolve_qwen3_mtp_step_cost,
    resolve_session_survival_table_qwen3,
    verify_draft_sequence_b1,
)


_FLASH_DECODE_1PASS_SRC = """
    constexpr int kGqa = N_Q / N_KV;
    constexpr int kElemsPerLane = HD / 32;
    constexpr int kTileT = 8;
    constexpr int kThreads = kGqa * 32;

    uint tid = thread_index_in_threadgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;

    uint blk = threadgroup_position_in_grid.z;
    uint s_q = params[1];
    uint q_i = blk % s_q;
    uint tmp = blk / s_q;
    uint h_kv = tmp % N_KV;
    uint b_idx = tmp / N_KV;
    uint h_q = h_kv * kGqa + sg;

    int vlen = valid_lens[b_idx];
    int k_limit = (s_q == 1) ? vlen : min(vlen, vlen - int(s_q) + int(q_i) + 1);
    size_t q_off = (((size_t(b_idx) * N_Q + h_q) * s_q + q_i) * HD) + lane * kElemsPerLane;

    if (k_limit <= 0) {
      #pragma unroll
      for (int j = 0; j < kElemsPerLane; ++j) {
        out[q_off + j] = T(0.0f);
      }
      return;
    }

    float scale = scale_arr[0];
    float q_reg[kElemsPerLane];
    #pragma unroll
    for (int j = 0; j < kElemsPerLane; ++j) {
      q_reg[j] = float(q[q_off + j]) * scale;
    }

    threadgroup T sh_k[kTileT * HD];
    threadgroup T sh_v[kTileT * HD];

    uint slot_b = uint(slot_ids[b_idx]);
    uint cap = params[0];
    size_t kv_slot_base = size_t(slot_b) * size_t(cap) * N_KV * HD + size_t(h_kv) * HD;
    size_t kv_t_stride = size_t(N_KV) * HD;

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float o_acc[kElemsPerLane];
    #pragma unroll
    for (int j = 0; j < kElemsPerLane; ++j) {
      o_acc[j] = 0.0f;
    }

    for (int t_base = 0; t_base < k_limit; t_base += kTileT) {
      int n_rows = min(kTileT, k_limit - t_base);
      int total_elems = n_rows * HD;
      for (int idx = int(tid) * 2; idx < total_elems; idx += kThreads * 2) {
        int r = idx / HD;
        int d = idx - r * HD;
        size_t g_off = kv_slot_base + size_t(t_base + r) * kv_t_stride + d;
        sh_k[idx + 0] = k_buf[g_off + 0];
        sh_k[idx + 1] = k_buf[g_off + 1];
        sh_v[idx + 0] = v_buf[g_off + 0];
        sh_v[idx + 1] = v_buf[g_off + 1];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      int d0 = int(lane) * kElemsPerLane;
      for (int r = 0; r < n_rows; ++r) {
        const threadgroup T* kr = sh_k + r * HD + d0;
        const threadgroup T* vr = sh_v + r * HD + d0;
        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < kElemsPerLane; ++j) {
          dot += q_reg[j] * float(kr[j]);
        }
        dot += simd_shuffle_xor(dot, 1);
        dot += simd_shuffle_xor(dot, 2);
        dot += simd_shuffle_xor(dot, 4);
        dot += simd_shuffle_xor(dot, 8);
        dot += simd_shuffle_xor(dot, 16);

        float m_new = max(m_i, dot);
        float alpha = (m_i == -INFINITY) ? 0.0f : metal::exp(m_i - m_new);
        float p = metal::exp(dot - m_new);
        l_i = l_i * alpha + p;
        #pragma unroll
        for (int j = 0; j < kElemsPerLane; ++j) {
          o_acc[j] = o_acc[j] * alpha + p * float(vr[j]);
        }
        m_i = m_new;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    #pragma unroll
    for (int j = 0; j < kElemsPerLane; ++j) {
      out[q_off + j] = T(o_acc[j] * inv_l);
    }
"""

_FLASH_DECODE_SPLIT_P1_SRC = """
    constexpr int kGqa = N_Q / N_KV;
    constexpr int kElemsPerLane = HD / 32;
    constexpr int kTileT = 8;
    constexpr int kThreads = kGqa * 32;

    uint tid = thread_index_in_threadgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;

    uint split_id = threadgroup_position_in_grid.y;
    uint blk = threadgroup_position_in_grid.z;
    uint cap = params[0];
    uint s_q = params[1];
    uint split_len = params[2];
    uint n_splits = params[3];

    uint q_i = blk % s_q;
    uint tmp = blk / s_q;
    uint h_kv = tmp % N_KV;
    uint b_idx = tmp / N_KV;
    uint h_q = h_kv * kGqa + sg;

    int vlen = valid_lens[b_idx];
    int k_limit = (s_q == 1) ? vlen : min(vlen, vlen - int(s_q) + int(q_i) + 1);
    int t_start = int(split_id * split_len);
    int t_end = min(k_limit, t_start + int(split_len));

    size_t ml_base = ((((size_t(b_idx) * N_Q + h_q) * s_q + q_i) * n_splits + split_id) * 2);
    size_t po_base = ((((size_t(b_idx) * N_Q + h_q) * s_q + q_i) * n_splits + split_id) * HD) + lane * kElemsPerLane;

    if (t_start >= t_end) {
      if (lane == 0) {
        ml_part[ml_base + 0] = -INFINITY;
        ml_part[ml_base + 1] = 0.0f;
      }
      #pragma unroll
      for (int j = 0; j < kElemsPerLane; ++j) {
        o_part[po_base + j] = 0.0f;
      }
      return;
    }

    size_t q_off = (((size_t(b_idx) * N_Q + h_q) * s_q + q_i) * HD) + lane * kElemsPerLane;
    float scale = scale_arr[0];
    float q_reg[kElemsPerLane];
    #pragma unroll
    for (int j = 0; j < kElemsPerLane; ++j) {
      q_reg[j] = float(q[q_off + j]) * scale;
    }

    threadgroup T sh_k[kTileT * HD];
    threadgroup T sh_v[kTileT * HD];

    uint slot_b = uint(slot_ids[b_idx]);
    size_t kv_slot_base = size_t(slot_b) * size_t(cap) * N_KV * HD + size_t(h_kv) * HD;
    size_t kv_t_stride = size_t(N_KV) * HD;

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float o_acc[kElemsPerLane];
    #pragma unroll
    for (int j = 0; j < kElemsPerLane; ++j) {
      o_acc[j] = 0.0f;
    }

    for (int t_base = t_start; t_base < t_end; t_base += kTileT) {
      int n_rows = min(kTileT, t_end - t_base);
      int total_elems = n_rows * HD;
      for (int idx = int(tid) * 2; idx < total_elems; idx += kThreads * 2) {
        int r = idx / HD;
        int d = idx - r * HD;
        size_t g_off = kv_slot_base + size_t(t_base + r) * kv_t_stride + d;
        sh_k[idx + 0] = k_buf[g_off + 0];
        sh_k[idx + 1] = k_buf[g_off + 1];
        sh_v[idx + 0] = v_buf[g_off + 0];
        sh_v[idx + 1] = v_buf[g_off + 1];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      int d0 = int(lane) * kElemsPerLane;
      for (int r = 0; r < n_rows; ++r) {
        const threadgroup T* kr = sh_k + r * HD + d0;
        const threadgroup T* vr = sh_v + r * HD + d0;
        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < kElemsPerLane; ++j) {
          dot += q_reg[j] * float(kr[j]);
        }
        dot += simd_shuffle_xor(dot, 1);
        dot += simd_shuffle_xor(dot, 2);
        dot += simd_shuffle_xor(dot, 4);
        dot += simd_shuffle_xor(dot, 8);
        dot += simd_shuffle_xor(dot, 16);

        float m_new = max(m_i, dot);
        float alpha = (m_i == -INFINITY) ? 0.0f : metal::exp(m_i - m_new);
        float p = metal::exp(dot - m_new);
        l_i = l_i * alpha + p;
        #pragma unroll
        for (int j = 0; j < kElemsPerLane; ++j) {
          o_acc[j] = o_acc[j] * alpha + p * float(vr[j]);
        }
        m_i = m_new;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane == 0) {
      ml_part[ml_base + 0] = m_i;
      ml_part[ml_base + 1] = l_i;
    }
    float inv_ls = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    #pragma unroll
    for (int j = 0; j < kElemsPerLane; ++j) {
      o_part[po_base + j] = o_acc[j] * inv_ls;
    }
"""

_FLASH_DECODE_SPLIT_P2_SRC = """
    constexpr int kElemsPerLane = HD / 32;
    uint lane = thread_index_in_simdgroup;
    uint blk = threadgroup_position_in_grid.z;
    uint s_q = params[1];
    uint n_splits = params[3];

    uint q_i = blk % s_q;
    uint tmp = blk / s_q;
    uint h_q = tmp % N_Q;
    uint b_idx = tmp / N_Q;

    size_t head_base = ((size_t(b_idx) * N_Q + h_q) * s_q + q_i);
    size_t ml_head = head_base * n_splits * 2;
    size_t po_head = head_base * n_splits * HD + lane * kElemsPerLane;

    float m_max = -INFINITY;
    for (uint s = 0; s < n_splits; ++s) {
      float ls = ml_part[ml_head + s * 2 + 1];
      if (ls > 0.0f) {
        m_max = max(m_max, ml_part[ml_head + s * 2 + 0]);
      }
    }

    size_t out_off = head_base * HD + lane * kElemsPerLane;
    if (m_max == -INFINITY) {
      #pragma unroll
      for (int j = 0; j < kElemsPerLane; ++j) {
        out[out_off + j] = T(0.0f);
      }
      return;
    }

    float l_tot = 0.0f;
    float o_acc[kElemsPerLane];
    #pragma unroll
    for (int j = 0; j < kElemsPerLane; ++j) {
      o_acc[j] = 0.0f;
    }

    for (uint s = 0; s < n_splits; ++s) {
      float ls = ml_part[ml_head + s * 2 + 1];
      if (ls > 0.0f) {
        float ms = ml_part[ml_head + s * 2 + 0];
        float sw = ls * metal::exp(ms - m_max);
        l_tot += sw;
        size_t s_off = po_head + size_t(s) * HD;
        #pragma unroll
        for (int j = 0; j < kElemsPerLane; ++j) {
          o_acc[j] += o_part[s_off + j] * sw;
        }
      }
    }

    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    #pragma unroll
    for (int j = 0; j < kElemsPerLane; ++j) {
      out[out_off + j] = T(o_acc[j] * inv_l);
    }
"""

_FLASH_DECODE_KERNELS: dict[str, Any] = {}
_FD_SCALE_CACHE: dict[float, mx.array] = {}
_FD_PARAMS_CACHE: dict[tuple[int, int, int, int], mx.array] = {}


def _get_flash_decode_kernels() -> dict[str, Any]:
    """Lazily compile Metal Flash-Decode kernels (1-pass + split-K pass1/pass2)."""
    if not _FLASH_DECODE_KERNELS:
        _FLASH_DECODE_KERNELS["1pass"] = mx.fast.metal_kernel(
            name="fast_qwen3_flash_decode_1pass",
            input_names=["q", "k_buf", "v_buf", "slot_ids", "valid_lens", "params", "scale_arr"],
            output_names=["out"],
            source=_FLASH_DECODE_1PASS_SRC,
        )
        _FLASH_DECODE_KERNELS["split_p1"] = mx.fast.metal_kernel(
            name="fast_qwen3_flash_decode_split_p1",
            input_names=["q", "k_buf", "v_buf", "slot_ids", "valid_lens", "params", "scale_arr"],
            output_names=["o_part", "ml_part"],
            source=_FLASH_DECODE_SPLIT_P1_SRC,
        )
        _FLASH_DECODE_KERNELS["split_p2"] = mx.fast.metal_kernel(
            name="fast_qwen3_flash_decode_split_p2",
            input_names=["o_part", "ml_part", "params"],
            output_names=["out"],
            source=_FLASH_DECODE_SPLIT_P2_SRC,
        )
    return _FLASH_DECODE_KERNELS


def _get_fd_scale_arr(scale: float) -> mx.array:
    arr = _FD_SCALE_CACHE.get(scale)
    if arr is None:
        arr = mx.array([scale], dtype=mx.float32)  # guard: allow-fp32
        if len(_FD_SCALE_CACHE) < 32:
            _FD_SCALE_CACHE[scale] = arr
    return arr


def _get_fd_params_arr(cap: int, s_q: int, split_len: int, n_splits: int) -> mx.array:
    key = (cap, s_q, split_len, n_splits)
    arr = _FD_PARAMS_CACHE.get(key)
    if arr is None:
        arr = mx.array([cap, s_q, split_len, n_splits], dtype=mx.uint32)
        if len(_FD_PARAMS_CACHE) < 256:
            _FD_PARAMS_CACHE[key] = arr
    return arr


def _can_use_flash_decode_metal(dt: mx.Dtype, n_q: int, n_kv: int, hd: int, s_q: int = 1) -> bool:
    if s_q <= 0 or s_q > 8:
        return False
    if not (mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu):
        return False
    if dt not in (mx.bfloat16, mx.float16):
        return False
    if hd < 32 or (hd % 32) != 0 or (hd % 2) != 0 or (2 * 8 * hd * 2) > 28672:
        return False
    if n_kv <= 0 or (n_q % n_kv) != 0 or (n_q // n_kv) > 32:
        return False
    return True


def attend_rolling_flash_decode(
    q: mx.array,
    k_buf: mx.array,
    v_buf: mx.array,
    slot_ids: mx.array,
    valid_lens: mx.array,
    *,
    scale: float,
    max_valid: int,
    force_splits: int | None = None,
    use_kernel: bool = True,
) -> mx.array:
    """Zero-copy slot-indexed Flash-Decode SDPA with dynamic Split-K and CPU/MLX fallback."""
    b_act, n_q, s_q, hd = (int(d) for d in q.shape)
    cap = int(k_buf.shape[1])
    n_kv = int(k_buf.shape[2])
    if max_valid <= 0 or b_act == 0:
        return mx.zeros_like(q)

    dt = q.dtype
    slot_idx = slot_ids.astype(mx.int32) if slot_ids.dtype != mx.int32 else slot_ids
    valid_arr = valid_lens.astype(mx.int32) if valid_lens.dtype != mx.int32 else valid_lens
    if not (
        use_kernel
        and _can_use_flash_decode_metal(dt, n_q, n_kv, hd, s_q=s_q)
        and k_buf.dtype == dt
        and v_buf.dtype == dt
    ):
        eff_max = min(cap, int(max_valid))
        if eff_max <= 0:
            return mx.zeros_like(q)
        k_b = mx.take(k_buf[:, :eff_max, :, :], slot_idx, axis=0).transpose(0, 2, 1, 3)
        v_b = mx.take(v_buf[:, :eff_max, :, :], slot_idx, axis=0).transpose(0, 2, 1, 3)
        k_pos = mx.arange(eff_max, dtype=mx.int32)[None, None, None, :]
        if s_q == 1:
            allow = k_pos < valid_arr[:, None, None, None]
        else:
            q_pos = (valid_arr - s_q)[:, None, None, None] + mx.arange(s_q, dtype=mx.int32)[None, None, :, None]
            allow = (k_pos < valid_arr[:, None, None, None]) & (k_pos <= q_pos)
        row_has_valid = mx.any(allow, axis=-1, keepdims=True)
        # For empty/all-masked query rows (valid_len == 0 or s_q > valid_len prefix), expose pos 0 for finite softmax then zero row.
        safe_allow = mx.where(row_has_valid, allow, k_pos == 0)
        mask_dt = mx.where(
            safe_allow,
            mx.array(0.0, dtype=dt),
            mx.array(-float("inf"), dtype=dt),
        )
        raw_out = mx.fast.scaled_dot_product_attention(q, k_b, v_b, scale=float(scale), mask=mask_dt)
        return mx.where(row_has_valid, raw_out, mx.zeros_like(raw_out))

    qc = mx.contiguous(q)
    gqa = n_q // n_kv
    tg_threads = gqa * 32
    total_blks = b_act * n_kv * s_q
    scale_arr = _get_fd_scale_arr(float(scale))
    kerns = _get_flash_decode_kernels()

    if force_splits is not None:
        n_splits = max(1, int(force_splits))
    elif max_valid < 256 or total_blks >= 64:
        n_splits = 1
    else:
        target_tgs = 80
        want = max(1, (target_tgs + total_blks - 1) // total_blks)
        max_by_len = max(1, max_valid // 64)
        n_splits = min(16, want, max_by_len)

    if n_splits <= 1:
        params = _get_fd_params_arr(cap, s_q, max_valid, 1)
        (out,) = kerns["1pass"](
            inputs=[qc, k_buf, v_buf, slot_idx, valid_arr, params, scale_arr],
            template=[("T", dt), ("N_Q", n_q), ("N_KV", n_kv), ("HD", hd)],
            grid=(tg_threads, 1, total_blks),
            threadgroup=(tg_threads, 1, 1),
            output_shapes=[qc.shape],
            output_dtypes=[dt],
        )
        return out

    split_len = max(64, ((max_valid + n_splits - 1) // n_splits + 7) // 8 * 8)
    n_splits_eff = max(1, (max_valid + split_len - 1) // split_len)
    params = _get_fd_params_arr(cap, s_q, split_len, n_splits_eff)
    o_part, ml_part = kerns["split_p1"](  # guard: allow-fp32
        inputs=[qc, k_buf, v_buf, slot_idx, valid_arr, params, scale_arr],
        template=[("T", dt), ("N_Q", n_q), ("N_KV", n_kv), ("HD", hd)],
        grid=(tg_threads, n_splits_eff, total_blks),
        threadgroup=(tg_threads, 1, 1),
        output_shapes=[(b_act, n_q, s_q, n_splits_eff, hd), (b_act, n_q, s_q, n_splits_eff, 2)],
        output_dtypes=[mx.float32, mx.float32],  # guard: allow-fp32
    )
    (out,) = kerns["split_p2"](
        inputs=[o_part, ml_part, params],
        template=[("T", dt), ("N_Q", n_q), ("N_KV", n_kv), ("HD", hd)],
        grid=(32, 1, b_act * n_q * s_q),
        threadgroup=(32, 1, 1),
        output_shapes=[qc.shape],
        output_dtypes=[dt],
    )
    return out

_HYDRAGEN_DECODE_P1_SRC = """
    uint lane = thread_index_in_simdgroup;
    uint sim = simdgroup_index_in_threadgroup;
    uint tx = thread_index_in_threadgroup;
    uint part = threadgroup_position_in_grid.x;
    uint h = threadgroup_position_in_grid.y;
    uint first = threadgroup_position_in_grid.z * ROWS;
    uint row = first + (sim >> 2);
    uint cap = params[0];
    uint start = params[1];
    uint span = params[2];
    uint num = params[3];
    uint planar = params[4];
    uint b_act = params[5];
    uint b_slots = params[6];
    uint max_k = params[7];
    bool active_row = (row < b_act);
    int raw_slot = (planar || !active_row) ? 0 : slot_ids[row];
    bool row_valid_slot = active_row && (planar || (raw_slot >= 0 && uint(raw_slot) < b_slots));
    int row_vlim = row_valid_slot ? min(valid_lens[row], int(max_k)) : 0;
    uint load_slot = 0u;
    int tg_vlim = 0;
    #pragma unroll
    for (uint r = 0u; r < uint(ROWS); ++r) {
      uint rr = first + r;
      if (rr < b_act) {
        int rs = planar ? 0 : slot_ids[rr];
        if (planar || (rs >= 0 && uint(rs) < b_slots)) {
          int rv = min(valid_lens[rr], int(max_k));
          if (rv > tg_vlim) {
            tg_vlim = rv;
            if (!planar) load_slot = uint(rs);
          }
        }
      }
    }
    uint idx = row * 16u + h * 4u + (sim & 3u);
    uint qoff = idx * 256u + lane * 8u;
    uint outid = idx * num + part;
    uint base = part * span;
    uint tg_u = uint(max(tg_vlim, 0));
    uint end_u = (base < tg_u) ? (base + min(span, tg_u - base)) : 0u;
    int end = int(end_u);
    if (int(base) >= end) {
      if (active_row) {
        if (lane == 0u) logs[outid] = -1e38f;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
          out[size_t(outid) * 256u + size_t(lane) * 8u + j] = 0.0f;
        }
      }
      return;
    }
    uint pitch = planar ? 256u : 1024u;
    size_t kbase = planar
        ? (size_t(h) * size_t(cap) + size_t(start)) * 256u
        : (size_t(load_slot) * size_t(cap) + size_t(start)) * 1024u + size_t(h) * 256u;
    float scale = scale_arr[0];
    float qr[8];
    float acc[8];
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
      qr[j] = row_valid_slot ? (float(q[size_t(qoff) + j]) * scale) : 0.0f;
      acc[j] = 0.0f;
    }
    threadgroup T ks[2048];
    threadgroup T vs[2048];
    float m = -1e38f;
    float l = 0.0f;
    for (int t = int(base); t < end; t += 8) {
      int n = min(8, end - t);
      for (int off = int(tx) * 4; off < n * 256; off += ROWS * 128 * 4) {
        size_t src = kbase + size_t(t + (off >> 8)) * size_t(pitch) + size_t(off & 255);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
          ks[off + j] = k_buf[src + j];
          vs[off + j] = v_buf[src + j];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (row_valid_slot && t < row_vlim) {
        int row_n = min(n, row_vlim - t);
        for (int i = 0; i < row_n; ++i) {
          int k0 = i * 256 + int(lane) * 8;
          float score = 0.0f;
          #pragma unroll
          for (uint j = 0u; j < 8u; ++j) {
            score += qr[j] * float(ks[k0 + j]);
          }
          score = simd_sum(score) * 1.4426950408889634f;
          float nm = max(m, score);
          float a = metal::exp2(m - nm);
          float w = metal::exp2(score - nm);
          #pragma unroll
          for (uint j = 0u; j < 8u; ++j) {
            acc[j] = acc[j] * a + w * float(vs[k0 + j]);
          }
          l = l * a + w;
          m = nm;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (active_row) {
      bool bad_nan = ((as_type<uint>(l) & 0x7FFFFFFFu) > 0x7F800000u)
          || ((as_type<uint>(m) & 0x7FFFFFFFu) > 0x7F800000u);
      float qnan = as_type<float>(0x7FC00000u);
      if (lane == 0u) {
        logs[outid] = bad_nan ? qnan : ((l > 0.0f) ? (m + metal::log2(l)) : -1e38f);
      }
      float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
      size_t oo = size_t(outid) * 256u + size_t(lane) * 8u;
      #pragma unroll
      for (uint j = 0u; j < 8u; ++j) {
        out[oo + j] = bad_nan ? qnan : (acc[j] * inv_l);
      }
    }
"""

_HYDRAGEN_DECODE_P2_SRC = """
    uint h = threadgroup_position_in_grid.x;
    uint lane = thread_index_in_threadgroup;
    uint n = params[3];
    size_t begin = size_t(h) * size_t(n);
    float m = -1e38f;
    bool any_nan = false;
    for (uint s = 0u; s < n; ++s) {
      float z = logs[begin + s];
      if ((as_type<uint>(z) & 0x7FFFFFFFu) > 0x7F800000u) {
        any_nan = true;
      } else if (z > -1e37f) {
        m = max(m, z);
      }
    }
    if (any_nan) {
      float qnan = as_type<float>(0x7FC00000u);
      if (lane == 0u) lse[h] = qnan;
      size_t oo = size_t(h) * 256u + size_t(lane) * 8u;
      #pragma unroll
      for (uint j = 0u; j < 8u; ++j) {
        out[oo + j] = qnan;
      }
      return;
    }
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float l = 0.0f;
    for (uint s = 0u; s < n; ++s) {
      float z = logs[begin + s];
      if (z > -1e37f) {
        float a = metal::exp2(z - m);
        l += a;
        size_t po = (begin + s) * 256u + size_t(lane) * 8u;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
          acc[j] += a * parts[po + j];
        }
      }
    }
    if (lane == 0u) {
      lse[h] = (l > 0.0f) ? (m + metal::log2(l)) : -1e38f;
    }
    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    size_t oo = size_t(h) * 256u + size_t(lane) * 8u;
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
      out[oo + j] = acc[j] * inv_l;
    }
"""

_HYDRAGEN_DECODE_KERNELS: dict[str, Any] = {}
_HYDRAGEN_PARAMS_CACHE: dict[tuple[int, int, int, int, int, int, int, int], mx.array] = {}


def _get_hydragen_decode_kernels() -> dict[str, Any]:
    """Lazily compile zero-spill 4-slot/TG D=256 GQA=4 Metal Hydragen P1+P2 kernels."""
    if not _HYDRAGEN_DECODE_KERNELS:
        _HYDRAGEN_DECODE_KERNELS["p1"] = mx.fast.metal_kernel(
            name="fast_qwen3_hydragen_p1",
            input_names=["q", "k_buf", "v_buf", "slot_ids", "valid_lens", "params", "scale_arr"],
            output_names=["out", "logs"],
            source=_HYDRAGEN_DECODE_P1_SRC,
            ensure_row_contiguous=True,
        )
        _HYDRAGEN_DECODE_KERNELS["p2"] = mx.fast.metal_kernel(
            name="fast_qwen3_hydragen_p2",
            input_names=["parts", "logs", "params"],
            output_names=["out", "lse"],
            source=_HYDRAGEN_DECODE_P2_SRC,
            ensure_row_contiguous=True,
        )
    return _HYDRAGEN_DECODE_KERNELS


def _get_hydragen_params_arr(
    cap: int,
    start: int,
    span: int,
    num: int,
    planar: bool,
    b_act: int,
    b_slots: int,
    max_k: int,
) -> mx.array:
    key = (
        int(cap),
        int(start),
        int(span),
        int(num),
        int(bool(planar)),
        int(b_act),
        int(b_slots),
        int(max_k),
    )
    arr = _HYDRAGEN_PARAMS_CACHE.get(key)
    if arr is None:
        arr = mx.array(list(key), dtype=mx.uint32)
        if len(_HYDRAGEN_PARAMS_CACHE) < 512:
            _HYDRAGEN_PARAMS_CACHE[key] = arr
    return arr


def _use_hydragen_decode_override() -> bool:
    raw = os.environ.get("FAST_QWEN3_HYDRAGEN", "1").strip().lower()
    return raw not in ("0", "false", "off", "no")


def _can_use_hydragen_decode_metal(
    dt: mx.Dtype,
    b_act: int,
    n_q: int,
    n_kv: int,
    hd: int,
    *,
    s_q: int = 1,
) -> bool:
    """Return True iff the specialized 4-slot/TG D=256 GQA=4 Metal Hydragen kernel applies."""
    return (
        mx.metal.is_available()
        and mx.default_device().type == mx.DeviceType.gpu
        and dt == mx.bfloat16
        and int(b_act) >= 2
        and int(n_q) == 16
        and int(n_kv) == 4
        and int(hd) == 256
        and int(s_q) == 1
    )


def attend_hydragen_prefix_or_suffix(
    q: mx.array,
    k_buf: mx.array,
    v_buf: mx.array,
    slot_ids: mx.array,
    valid_lens: mx.array,
    max_valid: int,
    *,
    scale: float,
    start: int = 0,
    rows: int = 4,
    planar: bool = False,
    return_lse: bool = False,
    span_override: int | None = None,
) -> mx.array | tuple[mx.array, mx.array]:
    """Run zero-copy D=256 GQA=4 Metal Hydragen P1 (+ P2 join_splits) keeping FP32 intermediates.

    Supports `rows=4` (4-slot/TG shared prefix, including `b_act % 4 != 0` tail groups and per-row
    `valid_lens[row]` / `slot_ids[row]` bounds guarding; when `rows=4` and `planar=False`, all valid
    slots within each 4-row group must alias identical physical KV pages over `[start, start + max_valid)`)
    and `rows=1` (per-slot private suffix). Intermediate partial outputs and base-2 LSE stay strictly
    in `mx.float32` until after `merge_attention_lse_log2` (`fs-a0y6` Part A1).
    """
    if q.ndim != 4:
        raise ValueError(f"Expected 4D q (B, 16, 1, 256), got shape {tuple(int(d) for d in q.shape)}")
    b_act, n_q, s_q, hd = (int(d) for d in q.shape)
    if b_act < 1 or n_q != 16 or s_q != 1 or hd != 256:
        raise ValueError(f"Hydragen Metal kernel requires (B>=1, 16, 1, 256), got {(b_act, n_q, s_q, hd)}")
    if rows not in (1, 4):
        raise ValueError(f"Hydragen Metal kernel requires rows in (1, 4), got {rows}")
    dt = q.dtype
    if dt != mx.bfloat16 or k_buf.dtype != mx.bfloat16 or v_buf.dtype != mx.bfloat16:
        raise ValueError(f"Hydragen Metal kernel requires bfloat16 Q/K/V, got {(dt, k_buf.dtype, v_buf.dtype)}")
    if k_buf.ndim != 4 or v_buf.ndim != 4 or k_buf.shape != v_buf.shape:
        raise ValueError(
            "Hydragen Metal kernel requires matching 4D k_buf/v_buf, "
            f"got {tuple(int(d) for d in k_buf.shape)} vs {tuple(int(d) for d in v_buf.shape)}"
        )
    if int(k_buf.shape[0]) < 1 or int(k_buf.shape[3]) != 256:
        raise ValueError(
            f"Hydragen Metal kernel requires non-empty k_buf with head_dim==256, got {tuple(int(d) for d in k_buf.shape)}"
        )
    if planar and int(k_buf.shape[0]) != 1:
        raise ValueError(
            f"Hydragen Metal kernel with planar=True requires k_buf.shape[0]==1, got {tuple(int(d) for d in k_buf.shape)}"
        )
    if valid_lens.ndim != 1 or int(valid_lens.shape[0]) != b_act:
        raise ValueError(
            f"Hydragen Metal kernel requires 1D valid_lens of length {b_act}, "
            f"got shape {tuple(int(d) for d in valid_lens.shape)}"
        )
    if not planar and (slot_ids.ndim != 1 or int(slot_ids.shape[0]) != b_act):
        raise ValueError(
            f"Hydragen Metal kernel requires 1D slot_ids of length {b_act}, "
            f"got shape {tuple(int(d) for d in slot_ids.shape)}"
        )
    kv_heads = int(k_buf.shape[1]) if planar else int(k_buf.shape[2])
    v_heads = int(v_buf.shape[1]) if planar else int(v_buf.shape[2])
    if kv_heads != 4 or v_heads != 4:
        raise ValueError(f"Hydragen Metal kernel requires n_kv==4, got k={kv_heads}, v={v_heads}")
    cap = int(k_buf.shape[2]) if planar else int(k_buf.shape[1])
    eff_start = int(start)
    eff_max = int(max_valid)
    if eff_start < 0 or eff_start > cap or eff_max <= 0 or eff_max > cap - eff_start:
        raise ValueError(f"Invalid Hydragen range start={eff_start}, max_valid={eff_max}, cap={cap}")

    slot_idx = slot_ids.astype(mx.int32) if slot_ids.dtype != mx.int32 else slot_ids
    valid_arr = valid_lens.astype(mx.int32) if valid_lens.dtype != mx.int32 else valid_lens
    qc = mx.contiguous(q)
    scale_arr = _get_fd_scale_arr(float(scale))
    kerns = _get_hydragen_decode_kernels()

    if span_override is not None:
        span = min(max(eff_max, 8), max(8, int(span_override)))
    elif rows == 4 or (eff_max > 512 and b_act < 16):
        span = 256
    else:
        span = eff_max
    n_splits = (eff_max + span - 1) // span
    params = _get_hydragen_params_arr(
        cap, eff_start, span, n_splits, planar, b_act, int(k_buf.shape[0]), eff_max
    )
    threads = 128 * rows
    grid_z = (b_act + rows - 1) // rows

    pieces, logs = kerns["p1"](  # guard: allow-fp32
        inputs=[qc, k_buf, v_buf, slot_idx, valid_arr, params, scale_arr],
        template=[("T", dt), ("ROWS", rows)],
        grid=(threads * n_splits, 4, grid_z),
        threadgroup=(threads, 1, 1),
        output_shapes=[(b_act, 16, n_splits, 256), (b_act, 16, n_splits, 1)],
        output_dtypes=[mx.float32, mx.float32],  # guard: allow-fp32
    )
    if n_splits > 1:
        pieces, logs = kerns["p2"](  # guard: allow-fp32
            inputs=[pieces, logs, params],
            grid=(32 * b_act * 16, 1, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[qc.shape, (b_act, 16, 1, 1)],
            output_dtypes=[mx.float32, mx.float32],  # guard: allow-fp32
        )
    if return_lse:
        return pieces, logs
    return pieces.astype(dt)


class RollingKVCache:
    """Preallocated `(B_slots, Cap, n_kv, hd)` BF16 KV slot buffer (contiguous or Metal 4 Placement Sparse)."""

    def __init__(
        self,
        b_slots: int,
        cap: int,
        n_kv: int,
        head_dim: int,
        *,
        sparse_pool: SparseKvPagePool | None = None,
    ) -> None:
        self.b_slots = int(b_slots)
        self.cap = int(cap)
        self.n_kv = int(n_kv)
        self.head_dim = int(head_dim)
        self._sparse_slot: SparseKvSlotBuffer | None = None
        if sparse_pool is not None:
            slot_buf = SparseKvSlotBuffer(
                sparse_pool,
                b_slots=self.b_slots,
                cap=self.cap,
                n_kv=self.n_kv,
                head_dim=self.head_dim,
                dtype_name="bfloat16",
            )
            self._sparse_slot = slot_buf
            self.cap = slot_buf.cap_aligned
            self.k_buf: mx.array = slot_buf.k_buf
            self.v_buf: mx.array = slot_buf.v_buf
        else:
            self.k_buf = mx.zeros(
                (self.b_slots, self.cap, self.n_kv, self.head_dim), dtype=mx.bfloat16
            )
            self.v_buf = mx.zeros(
                (self.b_slots, self.cap, self.n_kv, self.head_dim), dtype=mx.bfloat16
            )
        self._shared_k: mx.array | None = None
        self._shared_v: mx.array | None = None
        self._shared_len: int = 0
        self._hydragen_decode_calls: int = 0

    @property
    def is_placement_sparse(self) -> bool:
        return self._sparse_slot is not None

    @property
    def shared_prefix_len(self) -> int:
        return self._shared_len

    @property
    def total_cap(self) -> int:
        return self._shared_len + self.cap

    def shared_prefix_nbytes(self) -> int:
        if self._shared_k is None or self._shared_v is None:
            return 0
        return int(self._shared_k.nbytes + self._shared_v.nbytes)

    def local_kv_nbytes(self) -> int:
        if self._sparse_slot is not None:
            return self._sparse_slot.physical_mapped_bytes()
        if self.k_buf is None or self.v_buf is None:
            return 0
        return int(self.k_buf.nbytes + self.v_buf.nbytes)

    def virtual_kv_nbytes(self) -> int:
        if self._sparse_slot is not None:
            return self._sparse_slot.virtual_reserved_bytes
        if self.k_buf is None or self.v_buf is None:
            return 0
        return int(self.k_buf.nbytes + self.v_buf.nbytes)

    def apply_alias_fence(self) -> bool:
        """Apply pending lazy `MTLSharedEvent` alias fence if this layer is placement-sparse."""
        if self._sparse_slot is None:
            return False
        fenced = self._sparse_slot.apply_alias_fence_if_needed()
        if fenced:
            self.k_buf = self._sparse_slot.k_buf
            self.v_buf = self._sparse_slot.v_buf
        return fenced

    def alias_prefix_from_slot(
        self,
        src_slot: int,
        dst_slot: int,
        n_tokens: int,
        *,
        deferred_fence: bool = False,
    ) -> int:
        """Zero-copy alias `src_slot`'s first `n_tokens` physical pages onto `dst_slot`."""
        if self._sparse_slot is None:
            raise RuntimeError("alias_prefix_from_slot requires a placement-sparse RollingKVCache")
        n_aliased = self._sparse_slot.alias_prefix_from_slot(
            src_slot, dst_slot, n_tokens, deferred_fence=deferred_fence
        )
        self.k_buf = self._sparse_slot.k_buf
        self.v_buf = self._sparse_slot.v_buf
        return n_aliased

    def export_prefix_pages(
        self, slot_id: int, start_tok: int, end_tok: int
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Retain and return `(k_phys_pages, v_phys_pages)` for page-aligned `[start_tok, end_tok)`."""
        if self._sparse_slot is None:
            raise RuntimeError("export_prefix_pages requires a placement-sparse RollingKVCache")
        return self._sparse_slot.export_prefix_pages(slot_id, start_tok, end_tok)

    def attach_aliased_prefix_pages(
        self,
        slot_id: int,
        start_tok: int,
        k_phys_pages: Sequence[int],
        v_phys_pages: Sequence[int],
        *,
        deferred_fence: bool = False,
    ) -> int:
        """Zero-copy map retained physical pages into `slot_id` starting at page-aligned `start_tok`."""
        if self._sparse_slot is None:
            raise RuntimeError("attach_aliased_prefix_pages requires a placement-sparse RollingKVCache")
        n_tok = self._sparse_slot.map_aliased_pages(
            slot_id, start_tok, k_phys_pages, v_phys_pages, deferred_fence=deferred_fence
        )
        self.k_buf = self._sparse_slot.k_buf
        self.v_buf = self._sparse_slot.v_buf
        return n_tok

    def close(self) -> None:
        slot = self._sparse_slot
        self._sparse_slot = None
        # Clear wrapped MLX array references so C++ SparseKvContext refcount drops to 0 immediately.
        self.k_buf = None  # type: ignore[assignment]
        self.v_buf = None  # type: ignore[assignment]
        self._shared_k = None
        self._shared_v = None
        self._shared_len = 0
        if slot is not None:
            slot.close()

    def attach_shared_prefix(self, k_1_h_l_d: mx.array, v_1_h_l_d: mx.array) -> int:
        """Attach `[1, n_kv, L_sys, hd]` BF16 shared prefix zero-copy across all `b_slots`."""
        if int(k_1_h_l_d.shape[0]) != 1 or int(v_1_h_l_d.shape[0]) != 1:
            raise ValueError(f"Shared prefix must have batch size 1, got {k_1_h_l_d.shape}")
        l_sys = int(k_1_h_l_d.shape[2])
        if l_sys <= 0:
            self.detach_shared_prefix()
            return 0
        self._shared_k = mx.contiguous(k_1_h_l_d.astype(mx.bfloat16))
        self._shared_v = mx.contiguous(v_1_h_l_d.astype(mx.bfloat16))
        self._shared_len = l_sys
        return l_sys

    def detach_shared_prefix(self) -> None:
        self._shared_k = None
        self._shared_v = None
        self._shared_len = 0

    def reset_slots(
        self,
        slot_ids: mx.array | Sequence[int],
        *,
        deferred_fence: bool = False,
    ) -> None:
        """Reset KV buffers for `slot_ids` (unmapping physical pages when placement-sparse)."""
        if self._sparse_slot is not None:
            sids = (
                [int(x) for x in slot_ids.tolist()]
                if isinstance(slot_ids, mx.array)
                else [int(x) for x in slot_ids]
            )
            if sids:
                self._sparse_slot.reset_slots(sids, deferred_fence=deferred_fence)
            return
        idx = slot_ids if isinstance(slot_ids, mx.array) else mx.array(slot_ids, dtype=mx.int32)
        n = int(idx.size)
        if n == 0:
            return
        z = mx.zeros((n, self.cap, self.n_kv, self.head_dim), dtype=mx.bfloat16)
        self.k_buf[idx] = z
        self.v_buf[idx] = z

    def scatter_prefill(
        self,
        slot_id: int,
        k_1_h_s_d: mx.array,
        v_1_h_s_d: mx.array,
        start_pos: int = 0,
        *,
        already_mapped: bool = False,
    ) -> None:
        """Scatter single-slot prefill `(1, n_kv, s, hd)` into `(B_slots, Cap, n_kv, hd)` in-place."""
        sid = int(slot_id)
        s0 = int(start_pos) - self._shared_len
        s_len = int(k_1_h_s_d.shape[2])
        end_pos = s0 + s_len
        if s0 < 0 or end_pos > self.cap:
            raise ValueError(
                f"KV prefill range [{start_pos}, {start_pos + s_len}) out of bounds for "
                f"shared_len={self._shared_len}, Cap={self.cap}"
            )
        if s_len == 0:
            return
        if self._sparse_slot is not None:
            self._sparse_slot.scatter_prefill(
                [sid],
                k_1_h_s_d.astype(mx.bfloat16),
                v_1_h_s_d.astype(mx.bfloat16),
                start_pos=s0,
                slot_ids_arr=mx.array([sid], dtype=mx.int32),
                already_mapped=already_mapped,
            )
            self.k_buf = self._sparse_slot.k_buf
            self.v_buf = self._sparse_slot.v_buf
            return
        self.k_buf[sid, s0:end_pos] = k_1_h_s_d[0].transpose(1, 0, 2).astype(mx.bfloat16)
        self.v_buf[sid, s0:end_pos] = v_1_h_s_d[0].transpose(1, 0, 2).astype(mx.bfloat16)

    def scatter_prefill_batch(
        self,
        slot_ids: mx.array | Sequence[int],
        k_b_h_s_d: mx.array,
        v_b_h_s_d: mx.array,
        start_pos: int = 0,
        *,
        slot_ids_host: Sequence[int] | None = None,
        already_mapped: bool = False,
        valid_lens_arr: mx.array | None = None,
    ) -> None:
        """Scatter batched prefill `(b_act, n_kv, s, hd)` starting at `start_pos` across `slot_ids`."""
        s0 = int(start_pos) - self._shared_len
        s_len = int(k_b_h_s_d.shape[2])
        end_pos = s0 + s_len
        if s0 < 0 or end_pos > self.cap:
            raise ValueError(
                f"KV batch prefill range [{start_pos}, {start_pos + s_len}) out of bounds for "
                f"shared_len={self._shared_len}, Cap={self.cap}"
            )
        if s_len == 0:
            return
        slot_idx = slot_ids if isinstance(slot_ids, mx.array) else mx.array(slot_ids, dtype=mx.int32)
        if self._sparse_slot is not None:
            if slot_ids_host is not None:
                sids_host = [int(x) for x in slot_ids_host]
            elif isinstance(slot_ids, mx.array):
                sids_host = (
                    list(range(int(k_b_h_s_d.shape[0])))
                    if already_mapped
                    else [int(x) for x in slot_ids.tolist()]
                )
            else:
                sids_host = [int(x) for x in slot_ids]
            self._sparse_slot.scatter_prefill(
                sids_host,
                k_b_h_s_d.astype(mx.bfloat16),
                v_b_h_s_d.astype(mx.bfloat16),
                start_pos=s0,
                slot_ids_arr=slot_idx,
                already_mapped=already_mapped,
                valid_lens_arr=valid_lens_arr,
            )
            self.k_buf = self._sparse_slot.k_buf
            self.v_buf = self._sparse_slot.v_buf
            return
        pos_idx = s0 + mx.arange(s_len, dtype=mx.int32)
        self.k_buf[slot_idx[:, None], pos_idx[None, :]] = k_b_h_s_d.transpose(0, 2, 1, 3).astype(mx.bfloat16)
        self.v_buf[slot_idx[:, None], pos_idx[None, :]] = v_b_h_s_d.transpose(0, 2, 1, 3).astype(mx.bfloat16)

    def scatter_decode_step(
        self,
        slot_ids: mx.array | Sequence[int],
        positions: mx.array | Sequence[int],
        k_b_h_1_d: mx.array,
        v_b_h_1_d: mx.array,
        *,
        slot_ids_host: Sequence[int] | None = None,
        positions_host: Sequence[int] | None = None,
        already_mapped: bool = False,
    ) -> None:
        """In-place scatter of `(b_act, n_kv, 1, hd)` (or `s>=1`) at per-slot `positions`."""
        slot_idx = slot_ids if isinstance(slot_ids, mx.array) else mx.array(slot_ids, dtype=mx.int32)
        pos_idx = positions if isinstance(positions, mx.array) else mx.array(positions, dtype=mx.int32)
        if self._shared_len > 0:
            pos_idx = pos_idx - self._shared_len
        s_len = int(k_b_h_1_d.shape[2])
        if self._sparse_slot is not None:
            if s_len == 0:
                return
            if slot_ids_host is not None:
                sids_host = [int(x) for x in slot_ids_host]
            elif isinstance(slot_ids, mx.array):
                sids_host = (
                    list(range(int(k_b_h_1_d.shape[0])))
                    if already_mapped
                    else [int(x) for x in slot_ids.tolist()]
                )
            else:
                sids_host = [int(x) for x in slot_ids]
            if positions_host is not None:
                pos_host = [int(p) - self._shared_len for p in positions_host]
            elif isinstance(positions, mx.array):
                pos_host = (
                    [0] * len(sids_host)
                    if already_mapped
                    else [int(p) for p in pos_idx.tolist()]
                )
            else:
                pos_host = [int(p) - self._shared_len for p in positions]
            self._sparse_slot.scatter_decode(
                sids_host,
                pos_host,
                k_b_h_1_d.astype(mx.bfloat16),
                v_b_h_1_d.astype(mx.bfloat16),
                slot_ids_arr=slot_idx,
                pos_ids_arr=pos_idx,
                already_mapped=already_mapped,
            )
            self.k_buf = self._sparse_slot.k_buf
            self.v_buf = self._sparse_slot.v_buf
            return
        if s_len == 1:
            self.k_buf[slot_idx, pos_idx] = k_b_h_1_d[:, :, 0, :].astype(mx.bfloat16)
            self.v_buf[slot_idx, pos_idx] = v_b_h_1_d[:, :, 0, :].astype(mx.bfloat16)
            return
        pos_2d = pos_idx[:, None] + mx.arange(s_len, dtype=mx.int32)[None, :]
        self.k_buf[slot_idx[:, None], pos_2d] = k_b_h_1_d.transpose(0, 2, 1, 3).astype(mx.bfloat16)
        self.v_buf[slot_idx[:, None], pos_2d] = v_b_h_1_d.transpose(0, 2, 1, 3).astype(mx.bfloat16)

    def _run_sdpa(
        self,
        q: mx.array,
        k: mx.array,
        v: mx.array,
        *,
        scale: float,
        mask: str | mx.array | None,
        use_apple10_force_fused: bool,
    ) -> mx.array:
        if use_apple10_force_fused:
            dev = mx.default_device()
            h_q = int(q.shape[1])
            h_kv = max(1, int(k.shape[1]))
            if should_force_fused_d256_sdpa(
                int(q.shape[2]),
                max(1, h_q // h_kv),
                int(q.shape[-1]),
                device_gen=True,
                dtype=q.dtype,
                is_gpu=(getattr(dev, "type", dev) == mx.DeviceType.gpu),
            ):
                return mx.fast.scaled_dot_product_attention(
                    q, k, v, scale=scale, mask=mask, force_fused=True
                )
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)

    def attend_slot_single(
        self,
        slot_id: int,
        q_1_h_s_d: mx.array,
        cur_len: int,
        scale: float,
        use_apple10_force_fused: bool = False,
    ) -> mx.array:
        """Single-doc SDPA `(1, n_q, s, hd)` against `(1, n_kv, cur_len, hd)`."""
        if self._sparse_slot is not None and self._sparse_slot._needs_alias_fence:
            self.apply_alias_fence()
        sid = int(slot_id)
        clen = int(cur_len)
        eff_mask: str | None = None if int(q_1_h_s_d.shape[2]) == 1 else "causal"
        if self._shared_len > 0:
            assert self._shared_k is not None and self._shared_v is not None
            loc_len = max(0, clen - self._shared_len)
            if loc_len == 0:
                k_1 = self._shared_k[:, :, :clen, :]
                v_1 = self._shared_v[:, :, :clen, :]
                return self._run_sdpa(
                    q_1_h_s_d, k_1, v_1, scale=scale, mask=eff_mask, use_apple10_force_fused=use_apple10_force_fused
                )
            k_loc = self.k_buf[sid : sid + 1, :loc_len, :, :].transpose(0, 2, 1, 3)
            v_loc = self.v_buf[sid : sid + 1, :loc_len, :, :].transpose(0, 2, 1, 3)
            if int(q_1_h_s_d.shape[2]) <= 8:
                o_pre, lse_pre = _bf16_sdpa_with_lse(
                    q_1_h_s_d, self._shared_k, self._shared_v, scale=scale, mask=None
                )
                o_loc, lse_loc = _bf16_sdpa_with_lse(
                    q_1_h_s_d, k_loc, v_loc, scale=scale, mask=eff_mask
                )
                return merge_attention_lse_log2(o_pre, lse_pre, o_loc, lse_loc, out_dtype=q_1_h_s_d.dtype)
            k_1 = mx.concatenate([self._shared_k, k_loc], axis=2)
            v_1 = mx.concatenate([self._shared_v, v_loc], axis=2)
            return self._run_sdpa(
                q_1_h_s_d, k_1, v_1, scale=scale, mask=eff_mask, use_apple10_force_fused=use_apple10_force_fused
            )
        k_1 = self.k_buf[sid : sid + 1, :clen, :, :].transpose(0, 2, 1, 3)
        v_1 = self.v_buf[sid : sid + 1, :clen, :, :].transpose(0, 2, 1, 3)
        return self._run_sdpa(
            q_1_h_s_d,
            k_1,
            v_1,
            scale=scale,
            mask=eff_mask,
            use_apple10_force_fused=use_apple10_force_fused,
        )

    def attend_prefill_batch(
        self,
        slot_ids: mx.array | Sequence[int],
        q_b_h_s_d: mx.array,
        cur_len: int,
        scale: float,
        use_apple10_force_fused: bool = False,
    ) -> mx.array:
        """Batched causal prefill SDPA `(b_act, n_q, s, hd)` against `(b_act, n_kv, cur_len, hd)`."""
        if self._sparse_slot is not None and self._sparse_slot._needs_alias_fence:
            self.apply_alias_fence()
        slot_idx = slot_ids if isinstance(slot_ids, mx.array) else mx.array(slot_ids, dtype=mx.int32)
        clen = int(cur_len)
        eff_mask: str | None = None if int(q_b_h_s_d.shape[2]) == 1 else "causal"
        if self._shared_len > 0:
            assert self._shared_k is not None and self._shared_v is not None
            loc_len = max(0, clen - self._shared_len)
            b_act = int(q_b_h_s_d.shape[0])
            if loc_len == 0:
                o_pre, _ = _bf16_sdpa_with_lse(
                    q_b_h_s_d,
                    self._shared_k[:, :, :clen, :],
                    self._shared_v[:, :, :clen, :],
                    scale=scale,
                    mask=eff_mask,
                )
                return o_pre
            # Zero-copy 2-pass Hydragen LSE merge over 1x shared prefix + local suffix (with B*needed chunk guard)
            if b_act > 1 and (not kv_dequant_eval_disabled()) and b_act * clen >= 8192:
                row_bytes = max(1, 2 * self.n_kv * clen * self.head_dim * 2)
                b_chunk = max(1, (32 * 1024 * 1024) // row_bytes)
                outs: list[mx.array] = []
                for b0 in range(0, b_act, b_chunk):
                    b1 = min(b_act, b0 + b_chunk)
                    sub_idx = slot_idx[b0:b1]
                    k_b = mx.take(self.k_buf[:, :loc_len, :, :], sub_idx, axis=0).transpose(0, 2, 1, 3)
                    v_b = mx.take(self.v_buf[:, :loc_len, :, :], sub_idx, axis=0).transpose(0, 2, 1, 3)
                    o_pre, lse_pre = _bf16_sdpa_with_lse(
                        q_b_h_s_d[b0:b1], self._shared_k, self._shared_v, scale=scale, mask=None
                    )
                    o_loc, lse_loc = _bf16_sdpa_with_lse(
                        q_b_h_s_d[b0:b1], k_b, v_b, scale=scale, mask=eff_mask
                    )
                    out_ch = merge_attention_lse_log2(o_pre, lse_pre, o_loc, lse_loc, out_dtype=q_b_h_s_d.dtype)
                    del k_b, v_b
                    mx.eval(out_ch)  # guard: allow-eval
                    outs.append(out_ch)
                return mx.concatenate(outs, axis=0)
            k_b = mx.take(self.k_buf[:, :loc_len, :, :], slot_idx, axis=0).transpose(0, 2, 1, 3)
            v_b = mx.take(self.v_buf[:, :loc_len, :, :], slot_idx, axis=0).transpose(0, 2, 1, 3)
            o_pre, lse_pre = _bf16_sdpa_with_lse(q_b_h_s_d, self._shared_k, self._shared_v, scale=scale, mask=None)
            o_loc, lse_loc = _bf16_sdpa_with_lse(q_b_h_s_d, k_b, v_b, scale=scale, mask=eff_mask)
            return merge_attention_lse_log2(o_pre, lse_pre, o_loc, lse_loc, out_dtype=q_b_h_s_d.dtype)
        k_b = mx.take(self.k_buf[:, :clen, :, :], slot_idx, axis=0).transpose(0, 2, 1, 3)
        v_b = mx.take(self.v_buf[:, :clen, :, :], slot_idx, axis=0).transpose(0, 2, 1, 3)
        return self._run_sdpa(
            q_b_h_s_d,
            k_b,
            v_b,
            scale=scale,
            mask=eff_mask,
            use_apple10_force_fused=use_apple10_force_fused,
        )

    def attend_rolling_decode(
        self,
        q_b_h_1_d: mx.array,
        slot_ids: mx.array | Sequence[int],
        valid_lens: mx.array | Sequence[int],
        scale: float,
        use_apple10_force_fused: bool = False,
        *,
        max_valid: int | None = None,
        slot_ids_host: Sequence[int] | None = None,
        min_valid: int | None = None,
        use_hydragen: bool | None = None,
    ) -> mx.array:
        """Gather active KV slices up to `max_valid` and attend with a valid/causal mask matching `q_b_h_1_d.dtype`."""
        if self._sparse_slot is not None and not self._sparse_slot._closed:
            if self._sparse_slot._needs_alias_fence:
                self.apply_alias_fence()
            if self.k_buf is not self._sparse_slot.k_buf:
                self.k_buf = self._sparse_slot.k_buf
            if self.v_buf is not self._sparse_slot.v_buf:
                self.v_buf = self._sparse_slot.v_buf
        slot_idx = slot_ids if isinstance(slot_ids, mx.array) else mx.array(slot_ids, dtype=mx.int32)
        eff_slots_host = (
            slot_ids_host
            if slot_ids_host is not None
            else (None if isinstance(slot_ids, mx.array) else slot_ids)
        )
        if max_valid is not None:
            eff_max = int(max_valid)
            if isinstance(valid_lens, mx.array):
                valid_arr = valid_lens.astype(mx.int32) if valid_lens.dtype != mx.int32 else valid_lens
                eff_min = int(min_valid) if min_valid is not None else None
            else:
                v_vals = [int(v) for v in valid_lens]
                host_min = min(v_vals, default=0)
                eff_min = min(int(min_valid), host_min) if min_valid is not None else host_min
                valid_arr = mx.array(v_vals, dtype=mx.int32)
        elif isinstance(valid_lens, mx.array):
            valid_arr = valid_lens.astype(mx.int32) if valid_lens.dtype != mx.int32 else valid_lens
            if int(valid_arr.size) > 0:
                v_vals = [int(v) for v in valid_arr.tolist()]
                eff_max = max(v_vals)
                host_min = min(v_vals)
                eff_min = min(int(min_valid), host_min) if min_valid is not None else host_min
            else:
                eff_max = 0
                eff_min = min(int(min_valid), 0) if min_valid is not None else 0
        else:
            v_vals = [int(v) for v in valid_lens]
            eff_max = max(v_vals, default=0)
            host_min = min(v_vals, default=0)
            eff_min = min(int(min_valid), host_min) if min_valid is not None else host_min
            valid_arr = mx.array(v_vals, dtype=mx.int32)

        if eff_max <= 0:
            return mx.zeros_like(q_b_h_1_d)
        if eff_max > self.total_cap:
            raise ValueError(f"max_valid={eff_max} exceeds total_cap={self.total_cap}")

        b_act = int(q_b_h_1_d.shape[0])
        n_q = int(q_b_h_1_d.shape[1])
        s_q_cur = int(q_b_h_1_d.shape[2])
        allow_hydragen = _use_hydragen_decode_override() if use_hydragen is None else bool(use_hydragen)
        hydragen_shape_ok = (
            allow_hydragen
            and _can_use_hydragen_decode_metal(
                q_b_h_1_d.dtype, b_act, n_q, self.n_kv, self.head_dim, s_q=s_q_cur
            )
            and (self._sparse_slot is None or not self._sparse_slot._head_major)
            and self.k_buf.dtype == mx.bfloat16
            and self.v_buf.dtype == mx.bfloat16
            and int(self.k_buf.shape[2]) == 4
            and int(self.v_buf.shape[2]) == 4
        )

        if self._shared_len > 0:
            assert self._shared_k is not None and self._shared_v is not None
            n_pre = self._shared_len
            if (
                hydragen_shape_ok
                and eff_min is not None
                and eff_min >= n_pre
                and eff_max >= n_pre
                and self._shared_k.shape == self._shared_v.shape
                and int(self._shared_k.shape[0]) == 1
                and int(self._shared_k.shape[1]) == 4
                and int(self._shared_k.shape[2]) >= n_pre
                and int(self._shared_k.shape[3]) == 256
                and self._shared_k.dtype == mx.bfloat16
                and self._shared_v.dtype == mx.bfloat16
                and should_use_hydragen_prefix_split(b_act, n_pre, aliased=False)
            ):
                op, lp = attend_hydragen_prefix_or_suffix(
                    q_b_h_1_d,
                    self._shared_k,
                    self._shared_v,
                    slot_idx,
                    valid_arr,
                    n_pre,
                    scale=float(scale),
                    start=0,
                    rows=4,
                    planar=True,
                    return_lse=True,
                )
                self._hydragen_decode_calls += 1
                loc_max = max(0, eff_max - n_pre)
                if loc_max == 0:
                    return op.astype(q_b_h_1_d.dtype)
                loc_valid = mx.maximum(valid_arr - n_pre, 0)
                ol, ll = attend_hydragen_prefix_or_suffix(
                    q_b_h_1_d,
                    self.k_buf,
                    self.v_buf,
                    slot_idx,
                    loc_valid,
                    loc_max,
                    scale=float(scale),
                    start=0,
                    rows=1,
                    planar=False,
                    return_lse=True,
                )
                return merge_attention_lse_log2(op, lp, ol, ll, out_dtype=q_b_h_1_d.dtype)

            loc_max = max(0, eff_max - n_pre)
            need_pre_mask = eff_min is None or eff_min < n_pre + s_q_cur - 1

            def _build_pre_mask(v_sub: mx.array) -> mx.array:
                pre_pos = mx.arange(n_pre, dtype=mx.int32)[None, None, None, :]
                if s_q_cur == 1:
                    return pre_pos < v_sub[:, None, None, None]
                q_pos_pre = (v_sub - s_q_cur)[:, None, None, None] + mx.arange(
                    s_q_cur, dtype=mx.int32
                )[None, None, :, None]
                return (pre_pos < v_sub[:, None, None, None]) & (pre_pos <= q_pos_pre)

            if loc_max == 0:
                pre_mask = _build_pre_mask(valid_arr) if need_pre_mask else None
                o_pre, _ = _bf16_sdpa_with_lse(
                    q_b_h_1_d, self._shared_k, self._shared_v, scale=scale, mask=pre_mask
                )
                return o_pre
            b_q = b_act
            loc_valid = mx.maximum(valid_arr - n_pre, 0)
            k_pos = mx.arange(loc_max, dtype=mx.int32)[None, None, None, :]
            # Bound transient local-KV materialization on large batches / packed-varlen steps (mirrors attend_prefill_batch).
            if b_q > 1 and (not kv_dequant_eval_disabled()) and b_q * loc_max >= 8192:
                row_bytes = max(1, 2 * self.n_kv * loc_max * self.head_dim * 2)
                b_chunk = max(1, (32 * 1024 * 1024) // row_bytes)
                if b_chunk < b_q:
                    outs: list[mx.array] = []
                    for b0 in range(0, b_q, b_chunk):
                        b1 = min(b_q, b0 + b_chunk)
                        sub_idx = slot_idx[b0:b1]
                        sub_valid = loc_valid[b0:b1]
                        sub_q = q_b_h_1_d[b0:b1]
                        sub_pre_mask = _build_pre_mask(valid_arr[b0:b1]) if need_pre_mask else None
                        k_b = mx.take(self.k_buf[:, :loc_max, :, :], sub_idx, axis=0).transpose(0, 2, 1, 3)
                        v_b = mx.take(self.v_buf[:, :loc_max, :, :], sub_idx, axis=0).transpose(0, 2, 1, 3)
                        if s_q_cur == 1:
                            allow_loc = k_pos < sub_valid[:, None, None, None]
                        else:
                            q_pos = (sub_valid - s_q_cur)[:, None, None, None] + mx.arange(
                                s_q_cur, dtype=mx.int32
                            )[None, None, :, None]
                            allow_loc = (k_pos < sub_valid[:, None, None, None]) & (k_pos <= q_pos)
                        o_pre_c, lse_pre_c = _bf16_sdpa_with_lse(
                            sub_q, self._shared_k, self._shared_v, scale=scale, mask=sub_pre_mask
                        )
                        o_loc_c, lse_loc_c = _bf16_sdpa_with_lse(
                            sub_q, k_b, v_b, scale=scale, mask=allow_loc
                        )
                        out_ch = merge_attention_lse_log2(
                            o_pre_c, lse_pre_c, o_loc_c, lse_loc_c, out_dtype=q_b_h_1_d.dtype
                        )
                        del k_b, v_b
                        mx.eval(out_ch)  # guard: allow-eval
                        outs.append(out_ch)
                    return mx.concatenate(outs, axis=0)
            pre_mask = _build_pre_mask(valid_arr) if need_pre_mask else None
            o_pre, lse_pre = _bf16_sdpa_with_lse(
                q_b_h_1_d, self._shared_k, self._shared_v, scale=scale, mask=pre_mask
            )
            k_b = mx.take(self.k_buf[:, :loc_max, :, :], slot_idx, axis=0).transpose(0, 2, 1, 3)
            v_b = mx.take(self.v_buf[:, :loc_max, :, :], slot_idx, axis=0).transpose(0, 2, 1, 3)
            if s_q_cur == 1:
                allow_loc = k_pos < loc_valid[:, None, None, None]
            else:
                q_pos = (loc_valid - s_q_cur)[:, None, None, None] + mx.arange(
                    s_q_cur, dtype=mx.int32
                )[None, None, :, None]
                allow_loc = (k_pos < loc_valid[:, None, None, None]) & (k_pos <= q_pos)
            o_loc, lse_loc = _bf16_sdpa_with_lse(q_b_h_1_d, k_b, v_b, scale=scale, mask=allow_loc)
            return merge_attention_lse_log2(o_pre, lse_pre, o_loc, lse_loc, out_dtype=q_b_h_1_d.dtype)

        if (
            hydragen_shape_ok
            and self._sparse_slot is not None
            and eff_slots_host is not None
            and len(eff_slots_host) == b_act
            and eff_min is not None
            and eff_min > 0
        ):
            n_aliased = self._sparse_slot.common_aliased_prefix_tokens(eff_slots_host)
            n_pre = min(n_aliased, eff_min, eff_max)
            if should_use_hydragen_prefix_split(b_act, n_pre, aliased=True):
                op, lp = attend_hydragen_prefix_or_suffix(
                    q_b_h_1_d,
                    self.k_buf,
                    self.v_buf,
                    slot_idx,
                    valid_arr,
                    n_pre,
                    scale=float(scale),
                    start=0,
                    rows=4,
                    planar=False,
                    return_lse=True,
                )
                self._hydragen_decode_calls += 1
                loc_max = max(0, eff_max - n_pre)
                if loc_max == 0:
                    return op.astype(q_b_h_1_d.dtype)
                loc_valid = mx.maximum(valid_arr - n_pre, 0)
                ol, ll = attend_hydragen_prefix_or_suffix(
                    q_b_h_1_d,
                    self.k_buf,
                    self.v_buf,
                    slot_idx,
                    loc_valid,
                    loc_max,
                    scale=float(scale),
                    start=n_pre,
                    rows=1,
                    planar=False,
                    return_lse=True,
                )
                return merge_attention_lse_log2(op, lp, ol, ll, out_dtype=q_b_h_1_d.dtype)

        if (
            _can_use_flash_decode_metal(q_b_h_1_d.dtype, n_q, self.n_kv, self.head_dim, s_q=s_q_cur)
            and self.k_buf.dtype == q_b_h_1_d.dtype
            and self.v_buf.dtype == q_b_h_1_d.dtype
        ):
            return attend_rolling_flash_decode(
                q_b_h_1_d,
                self.k_buf,
                self.v_buf,
                slot_idx,
                valid_arr,
                scale=float(scale),
                max_valid=eff_max,
            )

        k_b = mx.take(self.k_buf[:, :eff_max, :, :], slot_idx, axis=0).transpose(0, 2, 1, 3)
        v_b = mx.take(self.v_buf[:, :eff_max, :, :], slot_idx, axis=0).transpose(0, 2, 1, 3)

        s_q = int(q_b_h_1_d.shape[2])
        k_pos = mx.arange(eff_max, dtype=mx.int32)[None, None, None, :]
        if s_q == 1:
            allow = k_pos < valid_arr[:, None, None, None]
        else:
            q_pos = (valid_arr - s_q)[:, None, None, None] + mx.arange(s_q, dtype=mx.int32)[None, None, :, None]
            allow = (k_pos < valid_arr[:, None, None, None]) & (k_pos <= q_pos)

        row_has_valid = mx.any(allow, axis=-1, keepdims=True)
        # For empty/all-masked query rows (valid_len == 0 or s_q > valid_len prefix), expose pos 0 for finite softmax then zero row.
        safe_allow = mx.where(row_has_valid, allow, k_pos == 0)
        mask_dtype = q_b_h_1_d.dtype
        # Keep SDPA mask strictly in Q/KV float dtype (never bool/int) to satisfy fast-ir-guard --strict-bool-mask.
        mask_dt = mx.where(
            safe_allow,
            mx.array(0.0, dtype=mask_dtype),
            mx.array(-float("inf"), dtype=mask_dtype),
        )
        raw_out = self._run_sdpa(
            q_b_h_1_d,
            k_b,
            v_b,
            scale=scale,
            mask=mask_dt,
            use_apple10_force_fused=use_apple10_force_fused,
        )
        return mx.where(row_has_valid, raw_out, mx.zeros_like(raw_out))

    def extract_b1_cache(
        self,
        slot_id: int,
        valid_len: int,
        *,
        kv_step: int | None = None,
    ) -> GrowingKVCache:
        """Extract one slot's active BF16 KV state into a detached `B=1` `GrowingKVCache`."""
        if self._sparse_slot is not None and self._sparse_slot._needs_alias_fence:
            self.apply_alias_fence()
        sid = int(slot_id)
        if not (0 <= sid < self.b_slots):
            raise ValueError(f"slot_id={sid} out of bounds for b_slots={self.b_slots}")
        vlen = int(valid_len)
        if vlen < 0 or vlen > self.total_cap:
            raise ValueError(f"valid_len={vlen} out of bounds for total_cap={self.total_cap}")

        eff_step = max(64, int(kv_step) if kv_step is not None else max(vlen + 64, 256))
        gc = GrowingKVCache(step=eff_step, kv_i8="bf16")
        if self._shared_len > 0:
            assert self._shared_k is not None and self._shared_v is not None
            if vlen <= self._shared_len:
                if vlen > 0:
                    gc._shared_prefix_bf16 = (
                        mx.contiguous(self._shared_k[:, :, :vlen, :]),
                        mx.contiguous(self._shared_v[:, :, :vlen, :]),
                    )
            else:
                gc._shared_prefix_bf16 = (self._shared_k, self._shared_v)
                loc_len = vlen - self._shared_len
                k_loc = mx.contiguous(self.k_buf[sid : sid + 1, :loc_len, :, :].transpose(0, 2, 1, 3))
                v_loc = mx.contiguous(self.v_buf[sid : sid + 1, :loc_len, :, :].transpose(0, 2, 1, 3))
                gc._write_bf16(k_loc, v_loc)
        elif vlen > 0:
            k_1 = mx.contiguous(self.k_buf[sid : sid + 1, :vlen, :, :].transpose(0, 2, 1, 3))
            v_1 = mx.contiguous(self.v_buf[sid : sid + 1, :vlen, :, :].transpose(0, 2, 1, 3))
            gc._write_bf16(k_1, v_1)
        return gc


class RollingDeltaSlotCache(_SharedRollingDeltaSlotCache):
    """Qwen3 rolling adapter over `fast_shared.gdn_cache.RollingDeltaSlotCache` (`conv_k` -> `conv_depth`, Qwen3 `DeltaSlotCache`)."""

    def __init__(
        self,
        b_slots: int,
        conv_k: int,
        d_conv: int,
        num_v_heads: int,
        head_v_dim: int,
        head_k_dim: int,
        *,
        gdn_state_mode: str = "auto",
        layer_idx: int = 1,
        replay_window: int | None = None,
        resting_snapshot_codec: bool | str = "auto",
    ) -> None:
        resolved_mode = resolve_gdn_state_mode(
            gdn_state_mode,
            batch_size=int(b_slots),
            head_k_dim=int(head_k_dim),
        )
        super().__init__(
            int(b_slots),
            max(0, int(conv_k) - 1),
            int(d_conv),
            int(num_v_heads),
            int(head_v_dim),
            int(head_k_dim),
            state_mode=resolved_mode,
            conv_dtype=mx.bfloat16,
            replay_window=replay_window,
            layer_idx=layer_idx,
            resting_snapshot_codec=resting_snapshot_codec,
            cache_cls=DeltaSlotCache,
        )


def _full_attn_step(
    layer: Any,
    kv_cache: RollingKVCache,
    x_in: mx.array,
    *,
    cos_a: mx.array | None,
    sin_a: mx.array | None,
    rope_offset: int,
    slot_ids: mx.array | Sequence[int],
    positions: mx.array | Sequence[int] | None,
    valid_lens: mx.array | Sequence[int] | None,
    is_prefill: bool,
    prefill_start: int = 0,
    prefill_cur_len: int = 0,
    max_valid: int | None = None,
    min_valid: int | None = None,
    slot_ids_host: Sequence[int] | None = None,
    positions_host: Sequence[int] | None = None,
    sparse_already_mapped: bool = False,
    prefill_valid_lens: mx.array | None = None,
) -> mx.array:
    """Shared `FullAttentionLayer` forward reusing existing `model` weights with zero duplication."""
    sa = layer.self_attn
    b_act, s_len, _ = (int(d) for d in x_in.shape)
    parts = _apply_maybe_exact_group(sa.qkvg_group, x_in)
    q = sa.q_norm(parts["q"].reshape(b_act, s_len, sa.num_q_heads, sa.head_dim)).transpose(0, 2, 1, 3)
    k = sa.k_norm(parts["k"].reshape(b_act, s_len, sa.num_kv_heads, sa.head_dim)).transpose(0, 2, 1, 3)
    v = parts["v"].reshape(b_act, s_len, sa.num_kv_heads, sa.head_dim).transpose(0, 2, 1, 3)
    gate = parts["gate"]

    if cos_a is not None and sin_a is not None:
        q = apply_partial_rope_trig(q, cos_a, sin_a, sa.rot_dims)
        k = apply_partial_rope_trig(k, cos_a, sin_a, sa.rot_dims)
    else:
        qk = sa.rope(mx.concatenate([q, k], axis=1), offset=int(rope_offset))
        q, k = mx.split(qk, [sa.num_q_heads], axis=1)

    if is_prefill:
        if b_act == 1:
            sid = (
                int(slot_ids_host[0])
                if slot_ids_host is not None
                else (int(slot_ids[0]) if not isinstance(slot_ids, mx.array) else int(slot_ids.item()))
            )
            kv_cache.scatter_prefill(
                sid, k, v, start_pos=prefill_start, already_mapped=sparse_already_mapped
            )
            attn_out = kv_cache.attend_slot_single(
                sid,
                q,
                cur_len=prefill_cur_len,
                scale=sa.scale,
                use_apple10_force_fused=sa._use_apple10_force_fused,
            )
        else:
            kv_cache.scatter_prefill_batch(
                slot_ids,
                k,
                v,
                start_pos=prefill_start,
                slot_ids_host=slot_ids_host,
                already_mapped=sparse_already_mapped,
                valid_lens_arr=prefill_valid_lens,
            )
            attn_out = kv_cache.attend_prefill_batch(
                slot_ids,
                q,
                cur_len=prefill_cur_len,
                scale=sa.scale,
                use_apple10_force_fused=sa._use_apple10_force_fused,
            )
    else:
        assert positions is not None and valid_lens is not None
        kv_cache.scatter_decode_step(
            slot_ids,
            positions,
            k,
            v,
            slot_ids_host=slot_ids_host,
            positions_host=positions_host,
            already_mapped=sparse_already_mapped,
        )
        if b_act == 1 and s_len == 1:
            sid = int(slot_ids[0]) if not isinstance(slot_ids, mx.array) else int(slot_ids.item())
            vlen_0 = (
                int(max_valid)
                if max_valid is not None
                else (int(valid_lens[0]) if not isinstance(valid_lens, mx.array) else int(valid_lens.item()))
            )
            attn_out = kv_cache.attend_slot_single(
                sid,
                q,
                cur_len=vlen_0,
                scale=sa.scale,
                use_apple10_force_fused=sa._use_apple10_force_fused,
            )
        elif b_act == 1 and s_len > 1 and bool(_EXACT_VERIFY_MODE.get()):
            sid = int(slot_ids[0]) if not isinstance(slot_ids, mx.array) else int(slot_ids.item())
            pos0 = (
                int(positions[0]) if not isinstance(positions, mx.array) else int(positions[0].item())
            )
            step_outs: list[mx.array] = []
            for j in range(s_len):
                step_outs.append(
                    kv_cache.attend_slot_single(
                        sid,
                        q[:, :, j : j + 1, :],
                        cur_len=pos0 + j + 1,
                        scale=sa.scale,
                        use_apple10_force_fused=sa._use_apple10_force_fused,
                    )
                )
            attn_out = mx.concatenate(step_outs, axis=2)
        else:
            attn_out = kv_cache.attend_rolling_decode(
                q,
                slot_ids,
                valid_lens,
                scale=sa.scale,
                use_apple10_force_fused=sa._use_apple10_force_fused,
                max_valid=max_valid,
                slot_ids_host=slot_ids_host,
                min_valid=min_valid,
            )

    attn_flat = attn_out.transpose(0, 2, 1, 3).reshape(b_act, s_len, sa.q_dim)
    gated = fused_sigmoid_attn_gate(attn_flat, gate)
    res = _apply_maybe_exact_linear(sa.o_proj, gated)
    if sa._o_lora is not None:
        la_t, lb_t, sc = sa._o_lora
        res = res + (mx.matmul(mx.matmul(gated.astype(mx.bfloat16), la_t), lb_t) * sc).astype(res.dtype)
    return res


def _estimate_qwen3_model_and_runtime_bytes(
    model: Any, *, b_slots: int, gdn_state_mode: str
) -> int | None:
    """Estimate resident Qwen3 model weights + GDN slot state + runtime headroom without syncing.

    Returns `None` (fail-closed signal for `recommended_sparse_kv_budget_bytes`) when model
    parameter bytes cannot be measured (missing/empty/failing `model.parameters()`) rather than
    silently coercing unknown model weight footprint to `0 B`.
    """
    seen: set[int] = set()
    seen_c: set[int] = set()
    weight_bytes = 0
    params_fn = getattr(model, "parameters", None)
    if callable(params_fn):
        try:
            root_params = params_fn()
        except Exception:
            root_params = None
        stack: list[Any] = [root_params]
        while stack:
            obj = stack.pop()
            if obj is None:
                continue
            if isinstance(obj, mx.array):
                oid = id(obj)
                if oid not in seen:
                    seen.add(oid)
                    weight_bytes += int(obj.nbytes)
            elif isinstance(obj, Mapping):
                cid = id(obj)
                if cid not in seen_c:
                    seen_c.add(cid)
                    stack.extend(obj.values())
            elif isinstance(obj, (list, tuple)):
                cid = id(obj)
                if cid not in seen_c:
                    seen_c.add(cid)
                    stack.extend(obj)
    cold_wired_bytes = 0
    seen_cold: set[int] = set()
    for cold_attr in ("_cold_lm_head", "lm_head"):
        cold_obj = getattr(model, cold_attr, None)
        if cold_obj is None:
            continue
        cid = id(cold_obj)
        if cid in seen_cold:
            continue
        seen_cold.add(cid)
        try:
            wb = getattr(cold_obj, "wired_bytes", None)
        except Exception:
            wb = None
        if (
            wb is not None
            and not isinstance(wb, (bool, np.bool_))
            and isinstance(wb, (int, np.integer))
            and int(wb) > 0
        ):
            already = 0
            seen_already: set[int] = set()
            seen_cold_c: set[int] = set()
            cstack: list[Any] = []
            cold_dict = getattr(cold_obj, "__dict__", None)
            if isinstance(cold_dict, Mapping):
                cstack.extend(cold_dict.values())
            cold_params = getattr(cold_obj, "parameters", None)
            if callable(cold_params):
                try:
                    cstack.append(cold_params())
                except Exception:
                    pass
            while cstack:
                pobj = cstack.pop()
                if pobj is None:
                    continue
                if isinstance(pobj, mx.array):
                    aid = id(pobj)
                    if aid in seen and aid not in seen_already:
                        seen_already.add(aid)
                        already += int(pobj.nbytes)
                elif isinstance(pobj, Mapping):
                    pcid = id(pobj)
                    if pcid not in seen_cold_c:
                        seen_cold_c.add(pcid)
                        cstack.extend(pobj.values())
                elif isinstance(pobj, (list, tuple)):
                    pcid = id(pobj)
                    if pcid not in seen_cold_c:
                        seen_cold_c.add(pcid)
                        cstack.extend(pobj)
            cold_wired_bytes += max(0, int(wb) - already)
        else:
            # Resident nn.Module (`nn.Linear`/`nn.QuantizedLinear`) stored on `_cold_lm_head`
            # is excluded from `model.parameters()` because MLX omits `_`-prefixed attributes.
            cold_params = getattr(cold_obj, "parameters", None)
            if callable(cold_params):
                try:
                    croot = cold_params()
                except Exception:
                    croot = None
                cstack_mod: list[Any] = [croot]
                seen_cold_mc: set[int] = set()
                while cstack_mod:
                    pobj = cstack_mod.pop()
                    if pobj is None:
                        continue
                    if isinstance(pobj, mx.array):
                        aid = id(pobj)
                        if aid not in seen:
                            seen.add(aid)
                            cold_wired_bytes += int(pobj.nbytes)
                    elif isinstance(pobj, Mapping):
                        pcid = id(pobj)
                        if pcid not in seen_cold_mc:
                            seen_cold_mc.add(pcid)
                            cstack_mod.extend(pobj.values())
                    elif isinstance(pobj, (list, tuple)):
                        pcid = id(pobj)
                        if pcid not in seen_cold_mc:
                            seen_cold_mc.add(pcid)
                            cstack_mod.extend(pobj)
    total_weight_bytes = weight_bytes + cold_wired_bytes
    if total_weight_bytes <= 0:
        return None
    gdn_bytes = 0
    for li, layer in enumerate(getattr(model, "layers", ()) or ()):
        if getattr(layer, "is_linear", False):
            la = getattr(layer, "linear_attn", None)
            if la is not None:
                conv_d = max(0, int(getattr(la, "conv_k", 4)) - 1)
                conv_dim = int(getattr(la, "conv_dim", 0))
                nv = int(getattr(la, "num_v_heads", 0))
                hv = int(getattr(la, "head_v_dim", 0))
                hk = int(getattr(la, "head_k_dim", 0))
                lmode = gdn_layer_state_mode(gdn_state_mode, li)
                rec_bpe = 1 if lmode in GDN_BLK32_STATE_MODES else 4
                gdn_bytes += int(b_slots) * (conv_d * conv_dim * 2 + nv * hv * hk * rec_bpe)
    runtime_headroom = (512 << 20) if total_weight_bytes >= (256 << 20) else (64 << 20)
    return total_weight_bytes + gdn_bytes + runtime_headroom


class RollingHybridCache:
    """Hybrid persistent slot cache (`3/4` `RollingDeltaSlotCache` + `1/4` `RollingKVCache`) for `FastQwen3Model`."""

    def __init__(
        self,
        model: FastQwen3Model,
        *,
        b_slots: int,
        cap: int,
        gdn_state_mode: str = "auto",
        shared_prefix_cache: Sequence[DeltaSlotCache | GrowingKVCache] | None = None,
        use_placement_sparse: bool | Literal["auto"] = False,
        sparse_kv_budget_bytes: int | None = None,
        sparse_pool: SparseKvPagePool | None = None,
        wired_limit_bytes: int | None = None,
    ) -> None:
        eff_sparse = validate_use_placement_sparse(use_placement_sparse)
        self.model = model
        self.b_slots = int(b_slots)
        self.cap = int(cap)
        self.gdn_state_mode: str = resolve_gdn_state_mode(
            gdn_state_mode,
            batch_size=self.b_slots,
            head_k_dim=int(model.cfg.linear_key_head_dim),
        )
        shared_pfx_len = 0
        if shared_prefix_cache is not None:
            for entry in shared_prefix_cache:
                if isinstance(entry, GrowingKVCache) and entry.offset > 0:
                    shared_pfx_len = int(entry.offset)
                    break
        local_kv_cap = max(1, self.cap - shared_pfx_len) if shared_pfx_len > 0 else self.cap
        self.shared_prefix_len: int = shared_pfx_len

        self.sparse_pool: SparseKvPagePool | None = None
        self._owns_sparse_pool: bool = False
        self._sparse_requested: bool | Literal["auto"] = eff_sparse
        self.sparse_fallback_reason: str | None = None
        self._closed: bool = False
        self._sparse_group_cache: (
            tuple[
                SparseKvPagePool | None,
                list[RollingDeltaSlotCache | RollingKVCache],
                tuple[tuple[RollingKVCache, SparseKvSlotBuffer], ...],
                SparseKvLayerGroup | None,
                int | None,
            ]
            | None
        ) = None
        self.layer_caches: list[RollingDeltaSlotCache | RollingKVCache] = []

        if sparse_pool is not None:
            self.sparse_pool = sparse_pool
        elif eff_sparse is True or eff_sparse == "auto":
            caps = probe_sparse_kv_capabilities()
            if caps.available:
                full_layers = [ly for ly in model.layers if not ly.is_linear]
                if full_layers:
                    sa0 = full_layers[0].self_attn
                    try:
                        if sparse_kv_budget_bytes is not None:
                            eff_budget = int(sparse_kv_budget_bytes)
                        else:
                            model_rt_bytes = _estimate_qwen3_model_and_runtime_bytes(
                                model,
                                b_slots=self.b_slots,
                                gdn_state_mode=self.gdn_state_mode,
                            )
                            eff_wired = wired_limit_bytes
                            if eff_wired is None:
                                for attr in (
                                    "effective_wired_limit_bytes",
                                    "_applied_wired_limit",
                                    "wired_limit_bytes",
                                ):
                                    cand = getattr(model, attr, None)
                                    if (
                                        cand is not None
                                        and not isinstance(cand, (bool, np.bool_))
                                        and isinstance(cand, (int, np.integer))
                                        and int(cand) > 0
                                    ):
                                        eff_wired = int(cand)
                                        break
                            eff_budget = recommended_sparse_kv_budget_bytes(
                                n_full_layers=len(full_layers),
                                b_slots=self.b_slots,
                                cap=local_kv_cap,
                                n_kv=int(sa0.num_kv_heads),
                                head_dim=int(sa0.head_dim),
                                model_and_runtime_bytes=model_rt_bytes,
                                wired_limit_bytes=eff_wired,
                            )
                        self.sparse_pool = SparseKvPagePool(budget_bytes=eff_budget)
                        self._owns_sparse_pool = True
                    except MemoryError as exc:
                        if eff_sparse is True:
                            raise
                        self.sparse_pool = None
                        self._owns_sparse_pool = False
                        self.sparse_fallback_reason = (
                            f"placement-sparse budget fallback to dense: {exc}"
                        )
            elif eff_sparse is True:
                raise RuntimeError(
                    f"use_placement_sparse=True requested on RollingHybridCache, "
                    f"but Metal 4 Placement Sparse is unavailable: {caps.reason}"
                )
            else:
                self.sparse_fallback_reason = f"placement-sparse unavailable: {caps.reason}"

        try:
            for layer_idx, layer in enumerate(model.layers):
                if layer.is_linear:
                    la = layer.linear_attn
                    self.layer_caches.append(
                        RollingDeltaSlotCache(
                            self.b_slots,
                            la.conv_k,
                            la.conv_dim,
                            la.num_v_heads,
                            la.head_v_dim,
                            la.head_k_dim,
                            gdn_state_mode=gdn_layer_state_mode(self.gdn_state_mode, layer_idx),
                            layer_idx=layer_idx,
                        )
                    )
                else:
                    sa = layer.self_attn
                    rk = RollingKVCache(
                        self.b_slots,
                        local_kv_cap,
                        sa.num_kv_heads,
                        sa.head_dim,
                        sparse_pool=self.sparse_pool,
                    )
                    if shared_prefix_cache is not None and shared_pfx_len > 0:
                        src = shared_prefix_cache[layer_idx]
                        if isinstance(src, GrowingKVCache) and src.offset == shared_pfx_len:
                            if src._qcache is not None:
                                k_dq, v_dq = src._qcache.fetch_dequantized(out_dtype=mx.bfloat16)
                                if bool(getattr(src, "use_quarot", False) or getattr(src._qcache, "use_quarot", False)):
                                    bank = get_hadamard_bank(int(k_dq.shape[-1]))
                                    k_dq = bank.transform(k_dq, inverse=True)
                                    v_dq = bank.transform(v_dq, inverse=True)
                                rk.attach_shared_prefix(k_dq, v_dq)
                            elif src._shared_prefix_bf16 is not None:
                                kp, vp = src._shared_prefix_bf16
                                if src._offset > 0 and src.keys is not None and src.values is not None:
                                    kp = mx.concatenate([kp, src.keys[:, :, : src._offset, :]], axis=2)
                                    vp = mx.concatenate([vp, src.values[:, :, : src._offset, :]], axis=2)
                                rk.attach_shared_prefix(kp, vp)
                            elif src.keys is not None and src.values is not None:
                                rk.attach_shared_prefix(
                                    src.keys[:, :, :shared_pfx_len, :],
                                    src.values[:, :, :shared_pfx_len, :],
                                )
                    self.layer_caches.append(rk)
        except BaseException:
            self.close()
            raise

        self.slot_pos: list[int] = [0] * self.b_slots
        self.slot_valid_len: list[int] = [0] * self.b_slots
        self.cur_h: mx.array = mx.zeros((self.b_slots, int(model.cfg.hidden_size)), dtype=mx.bfloat16)

    def state_arrays(self) -> list[mx.array]:
        """Return all persistent mutable slot-state arrays for O(1) graph-depth evaluation."""
        arrs: list[mx.array] = []
        for entry in self.layer_caches:
            if isinstance(entry, RollingDeltaSlotCache):
                arrs.append(entry.conv_state)
                if entry.rec_codes is not None and entry.rec_scales is not None:
                    arrs.extend(entry._blk32_pools())
                elif entry.rec_state is not None:
                    arrs.append(entry.rec_state)
                if entry.replay_ring is not None and entry.replay_ring.has_pending:
                    arrs.extend(entry.replay_ring.arrays())
            elif entry.k_buf is not None and entry.v_buf is not None:
                arrs.extend((entry.k_buf, entry.v_buf))
        return arrs

    @property
    def is_placement_sparse(self) -> bool:
        return self.sparse_pool is not None

    def _invalidate_sparse_layer_group_cache(self) -> None:
        cached = getattr(self, "_sparse_group_cache", None)
        if cached is not None and cached[3] is not None:
            cached[3]._invalidate_cache()
        self._sparse_group_cache = None

    def _get_sparse_layer_group(
        self,
    ) -> tuple[
        tuple[tuple[RollingKVCache, SparseKvSlotBuffer], ...],
        SparseKvLayerGroup | None,
        int | None,
    ]:
        """Return cached `(kv_slot_pairs, group, uniform_shared_prefix_len)` across full-attn layers."""
        pool = self.sparse_pool
        cached = getattr(self, "_sparse_group_cache", None)
        if cached is not None and cached[0] is pool and self.layer_caches == cached[1]:
            pairs, grp, uniform_sh = cached[2], cached[3], cached[4]
            if uniform_sh is not None:
                for entry, slot in pairs:
                    if entry._sparse_slot is not slot or entry._shared_len != uniform_sh:
                        break
                else:
                    return pairs, grp, uniform_sh
            else:
                first_sh = pairs[0][0]._shared_len if pairs else 0
                all_equal_sh = True
                for entry, slot in pairs:
                    if entry._sparse_slot is not slot:
                        break
                    if entry._shared_len != first_sh:
                        all_equal_sh = False
                else:
                    if not all_equal_sh:
                        return pairs, grp, None

        pairs_list: list[tuple[RollingKVCache, SparseKvSlotBuffer]] = []
        slots_list: list[SparseKvSlotBuffer] = []
        shared_lens: set[int] = set()
        for entry in self.layer_caches:
            if isinstance(entry, RollingKVCache) and entry._sparse_slot is not None:
                pairs_list.append((entry, entry._sparse_slot))
                slots_list.append(entry._sparse_slot)
                shared_lens.add(entry._shared_len)
        pairs_t = tuple(pairs_list)
        if not slots_list:
            grp_out: SparseKvLayerGroup | None = None
            uniform_sh_out: int | None = 0
        elif len(shared_lens) == 1:
            grp_out = SparseKvLayerGroup(slots_list)
            uniform_sh_out = next(iter(shared_lens))
        else:
            grp_out = None
            uniform_sh_out = None
        self._sparse_group_cache = (
            pool,
            list(self.layer_caches),
            pairs_t,
            grp_out,
            uniform_sh_out,
        )
        return pairs_t, grp_out, uniform_sh_out

    def ensure_sparse_pages_for_step(
        self,
        slot_ids_host: Sequence[int],
        start_positions_host: Sequence[int],
        s_len: int | Sequence[int],
    ) -> int:
        """Batch-map missing sparse KV pages (and GPU-CoW any shared pages) across all full-attn layers."""
        pool = self.sparse_pool
        if pool is None:
            return 0
        if getattr(self, "_closed", False):
            raise RuntimeError("RollingHybridCache is closed")
        if pool.closed:
            self._invalidate_sparse_layer_group_cache()
            pool._require_open()
        pairs, grp, uniform_sh = self._get_sparse_layer_group()
        if not pairs:
            validate_and_normalize_sparse_args(slot_ids_host, start_positions_host, s_len)
            return 0

        if grp is not None and uniform_sh is not None:
            if uniform_sh == 0:
                loc_pos: Sequence[int] = start_positions_host
            elif isinstance(start_positions_host, (str, bytes, bytearray)):
                raise TypeError(
                    f"start_positions must be a sequence of ints, got {type(start_positions_host).__name__}"
                )
            elif type(start_positions_host) in _FAST_INT_SEQ_TYPES and _IS_ALL_EXACT_INTS(
                map(type, start_positions_host)
            ):
                loc_pos = [p - uniform_sh for p in start_positions_host]
            else:
                loc_pos = [
                    require_strict_int(p, "start_positions") - uniform_sh
                    for p in start_positions_host
                ]
            cow_before = pool.cow_copies_total
            alias_before = pool.alias_fences_total
            failed = False
            total_new = 0
            try:
                total_new = grp.ensure_mapped_batch_for_write(
                    slot_ids_host, loc_pos, s_len, deferred_fence=False
                )
            except BaseException:
                failed = True
                raise
            finally:
                if (
                    total_new > 0
                    or pool.cow_copies_total != cow_before
                    or pool.alias_fences_total != alias_before
                    or failed
                ):
                    for entry, slot in pairs:
                        if entry.k_buf is not slot.k_buf:
                            entry.k_buf = slot.k_buf
                        if entry.v_buf is not slot.v_buf:
                            entry.v_buf = slot.v_buf
            return total_new

        # Fallback for heterogeneous per-layer `shared_prefix_len` across full-attention layers.
        if (
            type(slot_ids_host) in _FAST_INT_SEQ_TYPES
            and slot_ids_host
            and type(start_positions_host) in _FAST_INT_SEQ_TYPES
            and _IS_ALL_EXACT_INTS(map(type, start_positions_host))
            and all(
                planes_all_hit_writable_window(
                    (slot,),
                    slot_ids_host,
                    [p - entry._shared_len for p in start_positions_host],
                    s_len,
                )
                for entry, slot in pairs
            )
        ):
            return 0
        norm_slots, norm_starts, norm_spans = validate_and_normalize_sparse_args(
            slot_ids_host, start_positions_host, s_len
        )
        for _, slot in pairs:
            if slot._closed:
                raise RuntimeError("SparseKvSlotBuffer is closed")
        if not norm_slots:
            return 0
        if (type(norm_spans) is int and norm_spans <= 0) or (
            type(norm_spans) is not int and not any(sl > 0 for sl in norm_spans)
        ):
            return 0

        pre_u_all: list[tuple[SparseKvSlotBuffer, list[tuple[int, int]]]] = []
        pre_d_all: list[tuple[SparseKvSlotBuffer, list[tuple[int, int]]]] = []
        pre_s_all: list[
            tuple[SparseKvSlotBuffer, list[tuple[int, int, int | None, int | None]]]
        ] = []
        per_layer_pos: list[tuple[RollingKVCache, SparseKvSlotBuffer, list[int]]] = []
        try:
            for entry, slot in pairs:
                lp = [p - entry._shared_len for p in norm_starts]
                per_layer_pos.append((entry, slot, lp))
                pu, pd, ps = snapshot_sparse_targets(
                    (slot,), norm_slots, lp, norm_spans, pin_shared=True
                )
                pre_u_all.extend(pu)
                pre_d_all.extend(pd)
                pre_s_all.extend(ps)
        except BaseException:
            release_sparse_shared_pins(pre_s_all)
            raise
        cow_before = pool.cow_copies_total
        alias_before = pool.alias_fences_total
        total_new = 0
        failed = False
        try:
            with defer_pending_zero_flushes((pool,)):
                for entry, slot, lp in per_layer_pos:
                    total_new += slot.ensure_mapped_batch_for_write(
                        norm_slots, lp, norm_spans, deferred_fence=True
                    )
                    entry.k_buf = slot.k_buf
                    entry.v_buf = slot.v_buf
        except BaseException:
            failed = True
            raise
        finally:
            try:
                if failed:
                    prune_pending_zero_targets(pre_u_all)
                try:
                    with pool._lock:
                        if not pool.closed and (total_new > 0 or pool.has_uncommitted_fence):
                            pool.commit_map_fence()
                except Exception:
                    if not failed:
                        failed = True
                        raise
                except BaseException:
                    failed = True
                    raise
            finally:
                try:
                    if failed and not pool.closed:
                        try:
                            rollback_sparse_targets(pre_u_all, pre_d_all, pre_shared=pre_s_all)
                        except Exception:
                            pass
                finally:
                    release_sparse_shared_pins(pre_s_all)
                if (
                    total_new > 0
                    or pool.cow_copies_total != cow_before
                    or pool.alias_fences_total != alias_before
                    or failed
                ):
                    for entry, slot in pairs:
                        if entry.k_buf is not slot.k_buf:
                            entry.k_buf = slot.k_buf
                        if entry.v_buf is not slot.v_buf:
                            entry.v_buf = slot.v_buf
        return total_new

    def export_sparse_prefix_chunk(
        self, slot_id: int, start_tok: int, end_tok: int
    ) -> SparsePrefixPagesChunk:
        """Retain and export a zero-copy `SparsePrefixPagesChunk` across all full-attention layers."""
        if self.sparse_pool is None:
            raise RuntimeError("export_sparse_prefix_chunk requires placement-sparse RollingHybridCache")
        layer_pages: dict[int, tuple[tuple[int, ...], tuple[int, ...]]] = {}
        try:
            for li, entry in enumerate(self.layer_caches):
                if isinstance(entry, RollingKVCache) and entry._sparse_slot is not None:
                    s0 = int(start_tok) - entry.shared_prefix_len
                    s1 = int(end_tok) - entry.shared_prefix_len
                    layer_pages[li] = entry.export_prefix_pages(slot_id, s0, s1)
        except BaseException:
            if not self.sparse_pool.closed:
                for kp, vp in layer_pages.values():
                    self.sparse_pool.release_pages(kp)
                    self.sparse_pool.release_pages(vp)
            raise
        return SparsePrefixPagesChunk(
            self.sparse_pool,
            n_tokens=int(end_tok) - int(start_tok),
            layer_pages=layer_pages,
        )

    def alias_sparse_prefix_chunks(
        self,
        slot_id: int,
        chunks: Sequence[SparsePrefixPagesChunk],
        *,
        start_tok: int = 0,
    ) -> int:
        """Zero-copy alias a sequence of `SparsePrefixPagesChunk`s into `slot_id` with 1 map fence + alias fences."""
        pool = self.sparse_pool
        if pool is None:
            raise RuntimeError("alias_sparse_prefix_chunks requires placement-sparse RollingHybridCache")
        if getattr(self, "_closed", False):
            raise RuntimeError("RollingHybridCache is closed")
        if pool.closed:
            self._invalidate_sparse_layer_group_cache()
            pool._require_open()
        sid = require_strict_int(slot_id, "slot_id")
        if not (0 <= sid < self.b_slots):
            raise ValueError(f"slot_id={sid} out of bounds for b_slots={self.b_slots}")
        start_t = require_strict_int(start_tok, "start_tok")
        if start_t < self.shared_prefix_len:
            raise ValueError(
                f"start_tok={start_t} precedes shared_prefix_len={self.shared_prefix_len}"
            )
        if not chunks:
            return 0
        expected_layers_ordered = [
            li
            for li, entry in enumerate(self.layer_caches)
            if isinstance(entry, RollingKVCache) and entry._sparse_slot is not None
        ]
        expected_layers = set(expected_layers_ordered)
        total_tok = 0
        for ch in chunks:
            if not isinstance(ch, SparsePrefixPagesChunk):
                raise TypeError(f"Expected SparsePrefixPagesChunk, got {type(ch).__name__}")
            if ch.released:
                raise RuntimeError("Cannot alias from an already-released SparsePrefixPagesChunk")
            if ch.pool is not pool:
                raise RuntimeError(
                    "Refusing cross-pool SparsePrefixPagesChunk aliasing: chunk belongs to a different SparseKvPagePool"
                )
            if set(ch.layer_pages.keys()) != expected_layers:
                raise RuntimeError(
                    f"SparsePrefixPagesChunk layer mismatch: chunk has {sorted(ch.layer_pages.keys())}, "
                    f"cache requires {sorted(expected_layers)}"
                )
            total_tok += int(ch.n_tokens)
        if start_t + total_tok > self.cap:
            raise ValueError(
                f"Aliased prefix range [{start_t}, {start_t + total_tok}) exceeds cap={self.cap}"
            )

        with pool._lock:
            if getattr(self, "_closed", False):
                raise RuntimeError("RollingHybridCache is closed")
            pool._require_open()
            # Upfront atomic validation across ALL chunks & ALL layers before mutating any page table.
            layer_ranges: dict[int, tuple[RollingKVCache, SparseKvSlotBuffer, int, int]] = {}
            plan: list[tuple[int, RollingKVCache, int, list[int], list[int]]] = []
            cur_tok = start_t
            for ch in chunks:
                ch_tok = int(ch.n_tokens)
                for li in expected_layers_ordered:
                    entry = self.layer_caches[li]
                    assert isinstance(entry, RollingKVCache) and entry._sparse_slot is not None
                    slot = entry._sparse_slot
                    if slot._closed:
                        raise RuntimeError("SparseKvSlotBuffer is closed")
                    slot._check_slot(sid)
                    kp_raw, vp_raw = ch.layer_pages[li]
                    k_list = [int(p) for p in kp_raw]
                    v_list = [int(p) for p in vp_raw]
                    n_pages = len(k_list)
                    if len(v_list) != (0 if slot.single_buffer else n_pages):
                        raise ValueError("k_phys_pages and v_phys_pages length mismatch")
                    if n_pages % slot._pages_per_group:
                        raise ValueError("Aliasing requires complete groups of head pages")
                    loc_s0 = cur_tok - entry.shared_prefix_len
                    if loc_s0 < 0 or (loc_s0 % slot.toks_per_page) != 0:
                        raise ValueError(
                            f"Aliased prefix start_tok={loc_s0} must be a non-negative multiple of "
                            f"toks_per_page={slot.toks_per_page}"
                        )
                    p0 = (loc_s0 // slot.toks_per_page) * slot._pages_per_group
                    p1 = p0 + n_pages
                    if p1 > slot.pages_per_slot:
                        raise ValueError(
                            f"Aliased page range [{p0}, {p1}) exceeds pages_per_slot={slot.pages_per_slot}"
                        )
                    for p in k_list:
                        if p < 0 or p >= pool.max_phys_pages or pool._refcounts[p] <= 0:
                            raise ValueError(f"Cannot retain unallocated physical page {p}")
                    for p in v_list:
                        if p < 0 or p >= pool.max_phys_pages or pool._refcounts[p] <= 0:
                            raise ValueError(f"Cannot retain unallocated physical page {p}")
                    if n_pages > 0:
                        plan.append((li, entry, loc_s0, k_list, v_list))
                        prev_rng = layer_ranges.get(li)
                        if prev_rng is None:
                            layer_ranges[li] = (entry, slot, p0, p1)
                        else:
                            layer_ranges[li] = (
                                entry,
                                slot,
                                min(prev_rng[2], p0),
                                max(prev_rng[3], p1),
                            )
                cur_tok += ch_tok

            if not plan:
                self.slot_pos[sid] = cur_tok
                self.slot_valid_len[sid] = cur_tok
                return cur_tok - start_t

            # Snapshot prior mappings and pin old physical pages for atomic multi-layer rollback.
            prior_by_layer: dict[
                int,
                tuple[
                    SparseKvSlotBuffer, int, int, list[int | None], list[int | None], set[int]
                ],
            ] = {}
            old_hold: list[int] = []
            for li in expected_layers_ordered:
                rng = layer_ranges.get(li)
                if rng is None:
                    continue
                _, slot, p0, p1 = rng
                old_k = list(slot._slot_k_pages[sid][p0:p1])
                old_v = list(slot._slot_v_pages[sid][p0:p1])
                old_def = {lp for lp in range(p0, p1) if lp in slot._slot_deferred_pages[sid]}
                for p in old_k:
                    if p is not None:
                        old_hold.append(p)
                for p in old_v:
                    if p is not None:
                        old_hold.append(p)
                prior_by_layer[li] = (slot, p0, p1, old_k, old_v, old_def)
            if old_hold:
                pool._retain_pages_locked(old_hold, bump_epoch=False)

            dst_has_old = any(
                sum(slot.slot_mapped_pages(sid)) > 0
                for _, slot, _, _ in layer_ranges.values()
            )
            has_unsched = any(
                slot._needs_zero_unmap_fence() for _, slot, _, _ in layer_ranges.values()
            )
            mutated_layers: dict[int, RollingKVCache] = {}
            try:
                if dst_has_old or has_unsched:
                    pool.begin_unmap_fence()
                for li, entry, loc_s0, k_list, v_list in plan:
                    mutated_layers[li] = entry
                    entry.attach_aliased_prefix_pages(
                        sid, loc_s0, k_list, v_list, deferred_fence=True
                    )
                if not pool.closed and (
                    mutated_layers or dst_has_old or has_unsched or pool.has_uncommitted_fence
                ):
                    pool.commit_map_fence()
                for entry in mutated_layers.values():
                    entry.apply_alias_fence()
            except BaseException:
                try:
                    if not pool.closed and pool.has_uncommitted_fence:
                        try:
                            pool.commit_map_fence()
                        except Exception:
                            pass
                finally:
                    if mutated_layers and not pool.closed:
                        mut_prior = [prior_by_layer[li] for li in mutated_layers if li in prior_by_layer]
                        try:
                            restore_sparse_slot_ranges_locked(pool, sid, mut_prior)
                        except Exception:
                            pass
                        for entry in mutated_layers.values():
                            if entry._sparse_slot is not None:
                                entry.k_buf = entry._sparse_slot.k_buf
                                entry.v_buf = entry._sparse_slot.v_buf
                    self._invalidate_sparse_layer_group_cache()
                raise
            finally:
                if old_hold and not pool.closed:
                    pool._release_pages_locked(old_hold, flush_slabs=True)

        self.slot_pos[sid] = cur_tok
        self.slot_valid_len[sid] = cur_tok
        return cur_tok - start_t

    def alias_prefix_from_slot(self, src_slot: int, dst_slot: int, n_tokens: int) -> int:
        """Zero-copy alias `src_slot`'s first `n_tokens` KV pages onto `dst_slot` across all full-attn layers."""
        pool = self.sparse_pool
        if pool is None:
            raise RuntimeError("alias_prefix_from_slot requires placement-sparse RollingHybridCache")
        if getattr(self, "_closed", False):
            raise RuntimeError("RollingHybridCache is closed")
        if pool.closed:
            self._invalidate_sparse_layer_group_cache()
            pool._require_open()
        s_src = require_strict_int(src_slot, "src_slot")
        s_dst = require_strict_int(dst_slot, "dst_slot")
        n_tok = require_strict_int(n_tokens, "n_tokens")
        if not (0 <= s_src < self.b_slots):
            raise ValueError(f"src_slot={s_src} out of bounds for b_slots={self.b_slots}")
        if not (0 <= s_dst < self.b_slots):
            raise ValueError(f"dst_slot={s_dst} out of bounds for b_slots={self.b_slots}")
        if n_tok <= 0:
            return 0

        with pool._lock:
            if getattr(self, "_closed", False):
                raise RuntimeError("RollingHybridCache is closed")
            pool._require_open()
            # Validate ALL layers up front before mutating any layer page table.
            targets: list[tuple[RollingKVCache, SparseKvSlotBuffer, int, int]] = []
            for entry in self.layer_caches:
                if isinstance(entry, RollingKVCache) and entry._sparse_slot is not None:
                    slot = entry._sparse_slot
                    if slot._closed:
                        raise RuntimeError("SparseKvSlotBuffer is closed")
                    slot._check_slot(s_src)
                    slot._check_slot(s_dst)
                    loc_n = n_tok - entry.shared_prefix_len
                    if loc_n <= 0:
                        continue
                    if (loc_n % slot.toks_per_page) != 0:
                        raise ValueError(
                            f"n_tokens={loc_n} must be a multiple of toks_per_page={slot.toks_per_page} "
                            "for zero-copy aliasing"
                        )
                    n_pages = (loc_n // slot.toks_per_page) * slot._pages_per_group
                    if n_pages > slot.pages_per_slot:
                        raise ValueError(
                            f"n_tokens={loc_n} exceeds cap_aligned={slot.cap_aligned}"
                        )
                    k_src = slot._slot_k_pages[s_src][:n_pages]
                    v_src = [] if slot.single_buffer else slot._slot_v_pages[s_src][:n_pages]
                    dset = slot._slot_deferred_pages[s_src]
                    if (
                        any(p is None for p in k_src)
                        or any(p is None for p in v_src)
                        or (dset and any(lp in dset for lp in range(n_pages)))
                    ):
                        raise ValueError(
                            f"src_slot={s_src} does not have all {n_pages} prefix pages mapped"
                        )
                    targets.append((entry, slot, loc_n, n_pages))

            if not targets:
                return 0

            # Snapshot prior destination mappings & pin old pages for atomic multi-layer rollback.
            prior_state: list[
                tuple[
                    SparseKvSlotBuffer, int, int, list[int | None], list[int | None], set[int]
                ]
            ] = []
            old_hold: list[int] = []
            for _, slot, _, n_pages in targets:
                old_k = list(slot._slot_k_pages[s_dst][:n_pages])
                old_v = list(slot._slot_v_pages[s_dst][:n_pages])
                old_def = {lp for lp in range(n_pages) if lp in slot._slot_deferred_pages[s_dst]}
                for p in old_k:
                    if p is not None:
                        old_hold.append(p)
                for p in old_v:
                    if p is not None:
                        old_hold.append(p)
                prior_state.append((slot, 0, n_pages, old_k, old_v, old_def))
            if old_hold:
                pool._retain_pages_locked(old_hold, bump_epoch=False)

            dst_has_old = any(
                sum(slot.slot_mapped_pages(s_dst)) > 0 for _, slot, _, _ in targets
            )
            has_unsched = any(slot._needs_zero_unmap_fence() for _, slot, _, _ in targets)
            mutated: list[RollingKVCache] = []
            aliased = 0
            try:
                if dst_has_old or has_unsched:
                    pool.begin_unmap_fence()
                for entry, _, loc_n, _ in targets:
                    mutated.append(entry)
                    aliased = entry.alias_prefix_from_slot(
                        s_src, s_dst, loc_n, deferred_fence=True
                    )
                if not pool.closed and (
                    mutated or dst_has_old or has_unsched or pool.has_uncommitted_fence
                ):
                    pool.commit_map_fence()
                for entry in mutated:
                    entry.apply_alias_fence()
            except BaseException:
                try:
                    if not pool.closed and pool.has_uncommitted_fence:
                        try:
                            pool.commit_map_fence()
                        except Exception:
                            pass
                finally:
                    if mutated and not pool.closed:
                        try:
                            restore_sparse_slot_ranges_locked(pool, s_dst, prior_state[: len(mutated)])
                        except Exception:
                            pass
                        for entry in mutated:
                            if entry._sparse_slot is not None:
                                entry.k_buf = entry._sparse_slot.k_buf
                                entry.v_buf = entry._sparse_slot.v_buf
                    self._invalidate_sparse_layer_group_cache()
                raise
            finally:
                if old_hold and not pool.closed:
                    pool._release_pages_locked(old_hold, flush_slabs=True)

        total_aliased = aliased + self.shared_prefix_len if aliased > 0 else 0
        if total_aliased > 0:
            self.slot_pos[s_dst] = total_aliased
            self.slot_valid_len[s_dst] = total_aliased
        return total_aliased

    def sparse_kv_stats(self) -> dict[str, Any]:
        """Return placement-sparse vs contiguous KV footprint and pool telemetry."""
        kv_layers = [e for e in self.layer_caches if isinstance(e, RollingKVCache)]
        phys_bytes = sum(e.local_kv_nbytes() for e in kv_layers)
        virt_bytes = sum(e.virtual_kv_nbytes() for e in kv_layers)
        red_pct = (1.0 - phys_bytes / virt_bytes) * 100.0 if virt_bytes > 0 else 0.0
        out: dict[str, Any] = {
            "enabled": self.sparse_pool is not None,
            "full_attn_layers": len(kv_layers),
            "physical_mapped_bytes": phys_bytes,
            "virtual_reserved_bytes": virt_bytes,
            "ram_reduction_pct": round(red_pct, 2),
        }
        if self.sparse_pool is not None and not self.sparse_pool.closed:
            out["pool"] = self.sparse_pool.stats()
        return out

    def close(self) -> None:
        """Release all placement-sparse virtual buffers and owned physical heap."""
        self._closed = True
        self._invalidate_sparse_layer_group_cache()
        pool = self.sparse_pool
        same_thread = (
            pool is None
            or pool.gpu_thread_id is None
            or threading.get_ident() == pool.gpu_thread_id
        )
        first_err: BaseException | None = None
        try:
            if self._owns_sparse_pool and pool is not None:
                # The pool drains all layers together on its GPU thread. Off-thread,
                # native arrays retain the context until in-flight work releases it.
                try:
                    pool.close()
                except BaseException as exc:
                    first_err = exc
            elif pool is not None and same_thread and not pool.closed and not sys.is_finalizing():
                sparse_slots = [
                    entry._sparse_slot
                    for entry in self.layer_caches
                    if isinstance(entry, RollingKVCache)
                    and entry._sparse_slot is not None
                    and not entry._sparse_slot._closed
                ]
                if sparse_slots:
                    try:
                        pool.drain_slot_buffers_for_close(sparse_slots, sync_final=True)
                    except BaseException as exc:
                        pool.close_drain_ok = False
                        if pool.close_drain_error is None:
                            pool.close_drain_error = f"{type(exc).__name__}: {exc}"
                        if not isinstance(exc, Exception) and first_err is None:
                            first_err = exc
            for entry in self.layer_caches:
                if isinstance(entry, RollingKVCache):
                    try:
                        entry.close()
                    except BaseException as exc:
                        if first_err is None:
                            first_err = exc
        finally:
            if self._owns_sparse_pool and pool is not None and not pool.closed:
                try:
                    pool.close()
                except BaseException as exc:
                    if first_err is None:
                        first_err = exc
        if first_err is not None:
            raise first_err

    def __enter__(self) -> RollingHybridCache:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def reset_slots(self, slot_ids: Sequence[int]) -> None:
        """Reset linear + KV + metadata state for `slot_ids`."""
        if not slot_ids:
            return
        sids = [int(s) for s in slot_ids]
        idx = mx.array(sids, dtype=mx.int32)
        pool = self.sparse_pool
        if pool is not None:
            cached = getattr(self, "_sparse_group_cache", None)
            if cached is not None and cached[3] is not None:
                cached[3]._invalidate_cache()
            with pool._lock:
                if not pool.closed:
                    kv_has_mapped = any(
                        isinstance(entry, RollingKVCache)
                        and entry._sparse_slot is not None
                        and entry._sparse_slot.needs_unmap_on_reset(sids)
                        for entry in self.layer_caches
                    )
                    had_fence = pool.has_uncommitted_fence
                    if kv_has_mapped:
                        pool.begin_unmap_fence()
                    reset_failed = False
                    try:
                        for entry in self.layer_caches:
                            if isinstance(entry, RollingKVCache):
                                entry.reset_slots(sids, deferred_fence=True)
                            else:
                                entry.reset_slots(idx)
                    except BaseException:
                        reset_failed = True
                        raise
                    finally:
                        if not pool.closed and (
                            kv_has_mapped or (not had_fence and pool.has_uncommitted_fence)
                        ):
                            try:
                                pool.commit_map_fence()
                            except Exception:
                                if not reset_failed:
                                    raise
                else:
                    for entry in self.layer_caches:
                        if isinstance(entry, RollingKVCache):
                            entry.reset_slots(sids, deferred_fence=False)
                        else:
                            entry.reset_slots(idx)
        else:
            for entry in self.layer_caches:
                entry.reset_slots(idx)
        for si in sids:
            self.slot_pos[si] = 0
            self.slot_valid_len[si] = 0
        self.cur_h[idx] = mx.zeros((len(sids), int(self.cur_h.shape[1])), dtype=self.cur_h.dtype)

    def restore_slot_from_hybrid_cache(
        self,
        slot_id: int,
        cache_list: Sequence[DeltaSlotCache | GrowingKVCache],
    ) -> int:
        """Atomically validate, wave-map sparse KV, and copy a `B=1` `[DeltaSlotCache | GrowingKVCache]` into `slot_id`."""
        sid = require_strict_int(slot_id, "slot_id")
        if not (0 <= sid < self.b_slots):
            raise ValueError(f"slot_id={sid} out of bounds for b_slots={self.b_slots}")
        if getattr(self, "_closed", False):
            raise RuntimeError("RollingHybridCache is closed")
        if len(cache_list) != len(self.layer_caches):
            raise ValueError(
                f"cache_list length {len(cache_list)} does not match layer count {len(self.layer_caches)}"
            )

        # Phase 1: Upfront validation & slice extraction (zero mutations on error).
        restored_len = 0
        gdn_ops: list[tuple[RollingDeltaSlotCache, DeltaSlotCache]] = []
        kv_ops: list[tuple[RollingKVCache, mx.array, mx.array, int, int]] = []
        for dst, src in zip(self.layer_caches, cache_list):
            if isinstance(dst, RollingDeltaSlotCache):
                if not isinstance(src, DeltaSlotCache):
                    raise TypeError(f"Expected DeltaSlotCache, got {type(src)}")
                gdn_ops.append((dst, src))
            elif isinstance(dst, RollingKVCache):
                if not isinstance(src, GrowingKVCache):
                    raise TypeError(f"Expected GrowingKVCache, got {type(src)}")
                if dst._sparse_slot is not None:
                    if dst._sparse_slot._closed:
                        raise RuntimeError("SparseKvSlotBuffer is closed")
                    if dst._sparse_slot.pool.closed:
                        dst._sparse_slot.pool._require_open()
                off = int(src.offset)
                restored_len = max(restored_len, off)
                sh = dst.shared_prefix_len
                if off > 0 and sh == off:
                    # Zero-copy shared prefix already attached in 1x memory (`fs-8pru`) — skip per-slot KV copy!
                    continue
                if off > sh:
                    s0 = sh - dst._shared_len
                    s_len = off - sh
                    if s0 < 0 or s0 + s_len > dst.cap:
                        raise ValueError(
                            f"KV prefill range [{sh}, {off}) out of bounds for "
                            f"shared_len={dst._shared_len}, Cap={dst.cap}"
                        )
                    k_sl: mx.array | None = None
                    v_sl: mx.array | None = None
                    if src._qcache is not None:
                        k_dq, v_dq = src._qcache.fetch_dequantized(out_dtype=mx.bfloat16)
                        if bool(getattr(src, "use_quarot", False) or getattr(src._qcache, "use_quarot", False)):
                            bank = get_hadamard_bank(int(k_dq.shape[-1]))
                            k_dq = bank.transform(k_dq, inverse=True)
                            v_dq = bank.transform(v_dq, inverse=True)
                        k_sl = k_dq[:, :, sh:off, :]
                        v_sl = v_dq[:, :, sh:off, :]
                    elif src._shared_prefix_bf16 is not None:
                        kp, vp = src._shared_prefix_bf16
                        if src._offset > 0 and src.keys is not None and src.values is not None:
                            kp = mx.concatenate([kp, src.keys[:, :, : src._offset, :]], axis=2)
                            vp = mx.concatenate([vp, src.values[:, :, : src._offset, :]], axis=2)
                        k_sl = kp[:, :, sh:off, :]
                        v_sl = vp[:, :, sh:off, :]
                    elif src.keys is not None and src.values is not None:
                        k_sl = src.keys[:, :, sh:off, :]
                        v_sl = src.values[:, :, sh:off, :]
                    if k_sl is not None and v_sl is not None:
                        want_shape = (1, dst.n_kv, s_len, dst.head_dim)
                        if tuple(int(x) for x in k_sl.shape) != want_shape or tuple(int(x) for x in v_sl.shape) != want_shape:
                            raise ValueError(
                                f"KV slice shape mismatch: got K={tuple(k_sl.shape)}, V={tuple(v_sl.shape)}, expected {want_shape}"
                            )
                        kv_ops.append((dst, k_sl, v_sl, sh, s_len))

        # Phase 2: Snapshot pre-existing GDN, dense KV, and sparse page targets before any mutation.
        prev_slot_pos = int(self.slot_pos[sid])
        prev_slot_valid_len = int(self.slot_valid_len[sid])
        idx = mx.array([sid], dtype=mx.int32)

        prev_gdn_states: list[
            tuple[RollingDeltaSlotCache, mx.array, mx.array | tuple[mx.array, ...] | None]
        ] = []
        for dst, _ in gdn_ops:
            conv_prev = mx.contiguous(dst.conv_state[sid : sid + 1])
            if dst.state_mode in GDN_BLK32_STATE_MODES:
                rec_prev: mx.array | tuple[mx.array, ...] | None = tuple(
                    mx.contiguous(p[sid : sid + 1]) for p in dst._blk32_pools()
                )
            elif dst.rec_state is not None:
                rec_prev = mx.contiguous(dst.rec_state[sid : sid + 1])
            else:
                rec_prev = None
            prev_gdn_states.append((dst, conv_prev, rec_prev))

        prev_dense_kv: list[tuple[RollingKVCache, int, int, mx.array, mx.array]] = []
        prev_sparse_private_kv: list[tuple[RollingKVCache, int, int, mx.array, mx.array]] = []
        sparse_kv_ops: list[tuple[RollingKVCache, SparseKvSlotBuffer, int, int, int]] = []
        for dst, _k_sl, _v_sl, sh, s_len in kv_ops:
            s0 = sh - dst._shared_len
            if dst._sparse_slot is None:
                prev_dense_kv.append(
                    (
                        dst,
                        s0,
                        s_len,
                        mx.contiguous(dst.k_buf[sid, s0 : s0 + s_len]),
                        mx.contiguous(dst.v_buf[sid, s0 : s0 + s_len]),
                    )
                )
            else:
                sparse_kv_ops.append((dst, dst._sparse_slot, sh, s0, s_len))
                prev_loc_len = min(dst.cap, max(0, prev_slot_valid_len - dst._shared_len))
                ov_hi = min(prev_loc_len, s0 + s_len)
                if ov_hi > s0:
                    if dst._sparse_slot._needs_alias_fence:
                        dst.apply_alias_fence()
                    k_prev_sp = mx.contiguous(dst.k_buf[sid, s0:ov_hi])
                    v_prev_sp = mx.contiguous(dst.v_buf[sid, s0:ov_hi])
                    mx.eval(k_prev_sp, v_prev_sp)  # guard: allow-eval
                    prev_sparse_private_kv.append((dst, s0, ov_hi - s0, k_prev_sp, v_prev_sp))

        pre_unmapped: list[tuple[SparseKvSlotBuffer, list[tuple[int, int]]]] = []
        pre_deferred: list[tuple[SparseKvSlotBuffer, list[tuple[int, int]]]] = []
        pre_shared: list[
            tuple[SparseKvSlotBuffer, list[tuple[int, int, int | None, int | None]]]
        ] = []
        touched_pools: list[SparseKvPagePool] = []
        seen_pool_ids: set[int] = set()
        mutated_kv_ids: set[int] = set()
        mutated_gdn_indices: list[int] = []
        try:
            for _dst, slot, _sh, s0, s_len in sparse_kv_ops:
                pid = id(slot.pool)
                if pid not in seen_pool_ids:
                    seen_pool_ids.add(pid)
                    touched_pools.append(slot.pool)
                pu, pd, ps = snapshot_sparse_targets(
                    (slot,), (sid,), (s0,), s_len, pin_shared=True
                )
                pre_unmapped.extend(pu)
                pre_deferred.extend(pd)
                pre_shared.extend(ps)

            # Wave-hoist sparse KV mapping across all sparse layers in ONE fence before any scatter or GDN write.
            if sparse_kv_ops:
                pairs, grp, uniform_sh = self._get_sparse_layer_group()
                same_group = (
                    grp is not None
                    and uniform_sh is not None
                    and len(sparse_kv_ops) == len(pairs)
                    and {id(d) for d, _, _, _, _ in sparse_kv_ops} == {id(e) for e, _ in pairs}
                    and len({(sh_i, sl_i) for _, _, sh_i, _, sl_i in sparse_kv_ops}) == 1
                )
                if same_group:
                    self.ensure_sparse_pages_for_step(
                        (sid,), (sparse_kv_ops[0][2],), sparse_kv_ops[0][4]
                    )
                else:
                    pool_new: dict[int, int] = {id(p): 0 for p in touched_pools}
                    with defer_pending_zero_flushes(touched_pools):
                        for dst, slot, _sh, s0, s_len in sparse_kv_ops:
                            added = slot.ensure_mapped_batch_for_write(
                                (sid,), (s0,), s_len, deferred_fence=True
                            )
                            dst.k_buf = slot.k_buf
                            dst.v_buf = slot.v_buf
                            if added > 0:
                                pool_new[id(slot.pool)] += added
                    for p in touched_pools:
                        with p._lock:
                            if not p.closed and (pool_new[id(p)] > 0 or p.has_uncommitted_fence):
                                p.commit_map_fence()

            for dst, k_sl, v_sl, sh, _s_len in kv_ops:
                mutated_kv_ids.add(id(dst))
                dst.scatter_prefill(
                    sid,
                    k_sl,
                    v_sl,
                    start_pos=sh,
                    already_mapped=(dst._sparse_slot is not None),
                )

            for g_idx, (dst, src) in enumerate(gdn_ops):
                mutated_gdn_indices.append(g_idx)
                dst.scatter_from_subcache(idx, src)

            self.slot_pos[sid] = restored_len
            self.slot_valid_len[sid] = restored_len
            return restored_len
        except BaseException:
            if pre_unmapped:
                try:
                    prune_pending_zero_targets(pre_unmapped)
                except Exception:
                    pass
            for p in touched_pools:
                try:
                    with p._lock:
                        if not p.closed and p.has_uncommitted_fence:
                            p.commit_map_fence()
                except Exception:
                    pass
            if pre_unmapped or pre_deferred or pre_shared:
                try:
                    rollback_sparse_targets(pre_unmapped, pre_deferred, pre_shared=pre_shared)
                except Exception:
                    pass
            if sparse_kv_ops:
                self._invalidate_sparse_layer_group_cache()
                for dst, slot, _, _, _ in sparse_kv_ops:
                    try:
                        if not slot._closed:
                            slot.apply_alias_fence_if_needed()
                            dst.k_buf = slot.k_buf
                            dst.v_buf = slot.v_buf
                    except Exception:
                        pass
            for dst, s0, ov_len, k_prev, v_prev in prev_sparse_private_kv:
                if id(dst) not in mutated_kv_ids or dst._sparse_slot is None:
                    continue
                slot = dst._sparse_slot
                if slot._closed or slot.pool.closed:
                    continue
                try:
                    tpp = slot.toks_per_page
                    ppg = slot._pages_per_group
                    g0 = s0 // tpp
                    g1 = (s0 + ov_len - 1) // tpp + 1
                    priv_ranges: list[tuple[int, int]] = []
                    with slot.pool._lock:
                        if slot.pool.closed or slot._closed:
                            continue
                        rc = slot.pool._refcounts
                        k_row = slot._slot_k_pages[sid]
                        v_row = slot._slot_v_pages[sid]
                        for g in range(g0, g1):
                            lp_lo = g * ppg
                            lp_hi = (g + 1) * ppg
                            kp_g = k_row[lp_lo:lp_hi]
                            vp_g = [] if slot.single_buffer else v_row[lp_lo:lp_hi]
                            if all(p is not None and rc[p] == 1 for p in kp_g) and all(
                                p is not None and rc[p] == 1 for p in vp_g
                            ):
                                t_lo = max(s0, g * tpp)
                                t_hi = min(s0 + ov_len, (g + 1) * tpp)
                                priv_ranges.append((t_lo, t_hi))
                    for t_lo, t_hi in priv_ranges:
                        rel_lo = t_lo - s0
                        rel_hi = t_hi - s0
                        dst.scatter_prefill(
                            sid,
                            k_prev[rel_lo:rel_hi].transpose(1, 0, 2)[None],
                            v_prev[rel_lo:rel_hi].transpose(1, 0, 2)[None],
                            start_pos=t_lo + dst._shared_len,
                            already_mapped=True,
                        )
                except Exception:
                    pass
            for dst, s0, s_len, k_prev, v_prev in prev_dense_kv:
                if id(dst) not in mutated_kv_ids:
                    continue
                try:
                    dst.k_buf[sid, s0 : s0 + s_len] = k_prev
                    dst.v_buf[sid, s0 : s0 + s_len] = v_prev
                except Exception:
                    pass
            for g_idx in reversed(mutated_gdn_indices):
                dst, conv_prev, rec_prev = prev_gdn_states[g_idx]
                try:
                    dst.conv_state[idx] = conv_prev
                    if rec_prev is not None:
                        dst.write_slots(idx, rec_prev)
                except Exception:
                    pass
            self.slot_pos[sid] = prev_slot_pos
            self.slot_valid_len[sid] = prev_slot_valid_len
            raise
        finally:
            if pre_shared:
                release_sparse_shared_pins(pre_shared)

    def extract_b1_cache(
        self,
        slot_id: int,
        *,
        b1_cap: int | None = None,
    ) -> list[DeltaSlotCache | GrowingKVCache]:
        """Extract one slot's active hybrid state (`0.0 ULP` GDN + BF16 KV) into a detached `B=1` cache list."""
        sid = int(slot_id)
        if not (0 <= sid < self.b_slots):
            raise ValueError(f"slot_id={sid} out of bounds for b_slots={self.b_slots}")
        vlen = int(self.slot_valid_len[sid])
        eff_step = max(64, int(b1_cap) if b1_cap is not None else max(vlen + 64, 256))
        out: list[DeltaSlotCache | GrowingKVCache] = []
        for entry in self.layer_caches:
            if isinstance(entry, RollingDeltaSlotCache):
                out.append(entry.extract_b1_cache(sid, cache_cls=DeltaSlotCache))
            else:
                out.append(entry.extract_b1_cache(sid, vlen, kv_step=eff_step))
        return out

    def _prefill_single_chunked(
        self,
        slot_id: int,
        prompt_ids: Sequence[int],
        *,
        start_pos: int,
        prefill_chunk_size: int,
    ) -> mx.array:
        sid = int(slot_id)
        total_len = len(prompt_ids)
        if start_pos >= total_len:
            raise ValueError(f"start_pos={start_pos} must be < len(prompt_ids)={total_len}")
        if total_len > self.cap:
            raise ValueError(f"Prompt length {total_len} exceeds Cap={self.cap}")

        last_h_1d: mx.array | None = None
        slot_idx = mx.array([sid], dtype=mx.int32)
        for c0 in range(int(start_pos), total_len, max(1, int(prefill_chunk_size))):
            c1 = min(total_len, c0 + max(1, int(prefill_chunk_size)))
            if self.sparse_pool is not None:
                self.ensure_sparse_pages_for_step([sid], [c0], c1 - c0)
            chunk_ids = [int(t) for t in prompt_ids[c0:c1]]
            h = self.model.embed_tokens(mx.array([chunk_ids], dtype=mx.int32))
            for layer, entry in zip(self.model.layers, self.layer_caches):
                if layer.is_linear:
                    assert isinstance(entry, RollingDeltaSlotCache)
                    sub_c = entry.slice_for_slots(slot_idx)
                    h = h + layer.linear_attn(layer.input_layernorm(h), sub_c)
                    entry.scatter_from_subcache(slot_idx, sub_c)
                else:
                    assert isinstance(entry, RollingKVCache)
                    h = h + _full_attn_step(
                        layer,
                        entry,
                        layer.input_layernorm(h),
                        cos_a=None,
                        sin_a=None,
                        rope_offset=c0,
                        slot_ids=[sid],
                        positions=None,
                        valid_lens=None,
                        is_prefill=True,
                        prefill_start=c0,
                        prefill_cur_len=c1,
                        slot_ids_host=[sid],
                        sparse_already_mapped=(self.sparse_pool is not None),
                    )
                h = h + layer.mlp(layer.post_attention_layernorm(h))

            if c1 == total_len:
                last_h_1d = self.model.norm(h[:, -1:, :])[0, 0]
                mx.eval(last_h_1d, *self.state_arrays())  # guard: allow-eval
            else:
                mx.eval(*self.state_arrays())  # guard: allow-eval

        assert last_h_1d is not None
        self.slot_pos[sid] = total_len
        self.slot_valid_len[sid] = total_len
        self.cur_h[slot_idx] = last_h_1d[None, :].astype(self.cur_h.dtype)
        return last_h_1d

    def _prefill_cohort_same_start(
        self,
        slot_ids: Sequence[int],
        prompts: Sequence[Sequence[int]],
        *,
        start_pos: int,
        prefill_chunk_size: int,
    ) -> mx.array:
        k_slots = len(slot_ids)
        if k_slots == 1:
            h1 = self._prefill_single_chunked(
                slot_ids[0],
                prompts[0],
                start_pos=start_pos,
                prefill_chunk_size=prefill_chunk_size,
            )
            return h1[None, :]

        lens = [len(p) for p in prompts]
        max_len = max(lens)
        if max_len > self.cap:
            raise ValueError(f"Prompt length {max_len} exceeds Cap={self.cap}")
        chunk_sz = max(1, int(prefill_chunk_size))
        captured_h: list[mx.array | None] = [None] * k_slots
        pad_id = int(prompts[0][-1]) if prompts[0] else 0

        for c0 in range(int(start_pos), max_len, chunk_sz):
            c1 = min(max_len, c0 + chunk_sz)
            act_rows = [r for r in range(k_slots) if lens[r] > c0]
            if not act_rows:
                break
            if len(act_rows) == 1:
                r0 = act_rows[0]
                captured_h[r0] = self._prefill_single_chunked(
                    slot_ids[r0],
                    prompts[r0],
                    start_pos=c0,
                    prefill_chunk_size=chunk_sz,
                )
                continue

            act_slots = [int(slot_ids[r]) for r in act_rows]
            act_lens = [lens[r] for r in act_rows]
            s_c = c1 - c0
            min_rem = min(ln - c0 for ln in act_lens)
            chunk_has_pad = c1 > (c0 + min_rem)

            padded_chunk = [
                [int(t) for t in prompts[r][c0 : min(lens[r], c1)]]
                + [pad_id] * max(0, s_c - max(0, min(lens[r], c1) - c0))
                for r in act_rows
            ]
            if chunk_has_pad:
                v_np = np.zeros((len(act_rows), s_c, 1), dtype=np.float32)
                rem_lens: list[int] = []
                for idx_a, ln in enumerate(act_lens):
                    rl = max(0, min(ln - c0, s_c))
                    v_np[idx_a, :rl, 0] = 1.0
                    rem_lens.append(rl)
                v_scale: mx.array | None = mx.array(v_np, dtype=mx.bfloat16)
                v_lens: mx.array | None = mx.array(rem_lens, dtype=mx.int32)
            else:
                v_scale = None
                v_lens = None

            slot_idx = mx.array(act_slots, dtype=mx.int32)
            if self.sparse_pool is not None:
                self.ensure_sparse_pages_for_step(
                    act_slots,
                    [c0] * len(act_slots),
                    rem_lens if chunk_has_pad else s_c,
                )
            h = self.model.embed_tokens(mx.array(padded_chunk, dtype=mx.int32))
            for layer, entry in zip(self.model.layers, self.layer_caches):
                if layer.is_linear:
                    assert isinstance(entry, RollingDeltaSlotCache)
                    sub_c = entry.slice_for_slots(slot_idx)
                    h = h + layer.linear_attn(
                        layer.input_layernorm(h),
                        sub_c,
                        valid_token_scale=v_scale,
                        valid_lengths=v_lens,
                    )
                    entry.scatter_from_subcache(slot_idx, sub_c)
                else:
                    assert isinstance(entry, RollingKVCache)
                    h = h + _full_attn_step(
                        layer,
                        entry,
                        layer.input_layernorm(h),
                        cos_a=None,
                        sin_a=None,
                        rope_offset=c0,
                        slot_ids=slot_idx,
                        positions=None,
                        valid_lens=None,
                        is_prefill=True,
                        prefill_start=c0,
                        prefill_cur_len=c1,
                        slot_ids_host=act_slots,
                        sparse_already_mapped=(self.sparse_pool is not None),
                        prefill_valid_lens=v_lens,
                    )
                h = h + layer.mlp(layer.post_attention_layernorm(h))

            h_normed = self.model.norm(h)
            to_eval: list[mx.array] = list(self.state_arrays())
            for r in act_rows:
                last_p = lens[r] - 1
                if c0 <= last_p < c1:
                    row_a = act_rows.index(r)
                    h_r = h_normed[row_a, last_p - c0, :]
                    captured_h[r] = h_r
                    to_eval.append(h_r)
            mx.eval(*to_eval)  # guard: allow-eval

        out_list: list[mx.array] = []
        for r, s in enumerate(slot_ids):
            si = int(s)
            hr = captured_h[r]
            assert hr is not None
            self.slot_pos[si] = lens[r]
            self.slot_valid_len[si] = lens[r]
            out_list.append(hr)
        out_h = mx.stack(out_list, axis=0)
        self.cur_h[mx.array(slot_ids, dtype=mx.int32)] = out_h.astype(self.cur_h.dtype)
        return out_h

    def prefill_slots(
        self,
        slot_ids: Sequence[int],
        prompts: Sequence[Sequence[int]],
        *,
        start_positions: Sequence[int] | None = None,
        prefill_chunk_size: int = 512,
    ) -> mx.array:
        """Prefill one or more newly admitted prompts into `slot_ids` (chunked at `prefill_chunk_size`)."""
        if not slot_ids:
            return mx.zeros((0, int(self.model.cfg.hidden_size)), dtype=mx.bfloat16)
        if len(slot_ids) != len(prompts):
            raise ValueError(f"slot_ids len {len(slot_ids)} != prompts len {len(prompts)}")

        starts = [0] * len(slot_ids) if start_positions is None else [int(x) for x in start_positions]
        cold_slots = [int(s) for s, st in zip(slot_ids, starts) if st == 0]
        if cold_slots:
            self.reset_slots(cold_slots)

        if len(set(starts)) == 1:
            return self._prefill_cohort_same_start(
                slot_ids,
                prompts,
                start_pos=starts[0],
                prefill_chunk_size=prefill_chunk_size,
            )

        by_start: dict[int, list[int]] = defaultdict(list)
        for idx, st in enumerate(starts):
            by_start[st].append(idx)

        out_rows: list[mx.array | None] = [None] * len(slot_ids)
        for st, grp_indices in by_start.items():
            grp_h = self._prefill_cohort_same_start(
                [slot_ids[i] for i in grp_indices],
                [prompts[i] for i in grp_indices],
                start_pos=st,
                prefill_chunk_size=prefill_chunk_size,
            )
            for pos_g, orig_idx in enumerate(grp_indices):
                out_rows[orig_idx] = grp_h[pos_g]
        return mx.stack([r for r in out_rows if r is not None], axis=0)


def forward_hidden_rolling(
    model: FastQwen3Model,
    cache: RollingHybridCache,
    token_ids: mx.array,
    slot_ids: Sequence[int] | mx.array,
    positions: Sequence[int] | mx.array,
    valid_lens: Sequence[int] | mx.array,
    *,
    max_valid: int | None = None,
    exact_order: bool | None = None,
) -> mx.array:
    """Run 1 batched rolling decode step (or uniform `s_len > 1` chunk drain) across active `slot_ids`."""
    toks_2d = token_ids[:, None] if token_ids.ndim == 1 else token_ids
    slot_idx = slot_ids if isinstance(slot_ids, mx.array) else mx.array(slot_ids, dtype=mx.int32)
    pos_arr = positions if isinstance(positions, mx.array) else mx.array(positions, dtype=mx.int32)
    valid_arr = valid_lens if isinstance(valid_lens, mx.array) else mx.array(valid_lens, dtype=mx.int32)

    if max_valid is None:
        if isinstance(valid_lens, mx.array):
            if int(valid_arr.size) > 0:
                valid_vals = [int(v) for v in valid_arr.tolist()]
                eff_min_valid: int | None = min(valid_vals)
                eff_max_valid = max(valid_vals)
            else:
                eff_min_valid = 0
                eff_max_valid = 0
        else:
            valid_vals = [int(v) for v in valid_lens]
            eff_min_valid = min(valid_vals, default=0)
            eff_max_valid = max(valid_vals, default=0)
    else:
        eff_min_valid = (
            min((int(v) for v in valid_lens), default=0)
            if not isinstance(valid_lens, mx.array)
            else None
        )
        eff_max_valid = int(max_valid)

    b_act = int(toks_2d.shape[0])
    s_len = int(toks_2d.shape[1])
    h = model.embed_tokens(toks_2d)
    is_b1_single = b_act == 1 and s_len == 1
    is_b1_exact_multi = b_act == 1 and s_len > 1 and bool(_EXACT_VERIFY_MODE.get())
    if is_b1_single or is_b1_exact_multi:
        cos_a, sin_a = None, None
        b1_rope_offset = (
            int(positions[0]) if not isinstance(positions, mx.array) else int(pos_arr[0].item())
        )
    else:
        b1_rope_offset = 0
        if s_len == 1:
            pos_2d = pos_arr[:, None]
        else:
            pos_2d = pos_arr[:, None] + mx.arange(s_len, dtype=mx.int32)[None, :]
        cos_a, sin_a = model.precompute_rope_trig(pos_2d)

    env_metal = _use_gdn_metal_override()
    use_slot_gdn = bool(
        mx.metal.is_available()
        and mx.default_device().type == mx.DeviceType.gpu
        and s_len == 1
    )
    active_list = (
        [int(x) for x in slot_ids]
        if not isinstance(slot_ids, mx.array)
        else [int(x) for x in slot_idx.tolist()]
    )
    pos_host: list[int] | None = None
    sparse_mapped = False
    if getattr(cache, "sparse_pool", None) is not None:
        pos_host = (
            [int(p) for p in positions]
            if not isinstance(positions, mx.array)
            else [int(p) for p in pos_arr.tolist()]
        )
        cache.ensure_sparse_pages_for_step(active_list, pos_host, s_len)
        sparse_mapped = True

    for layer, entry in zip(model.layers, cache.layer_caches):
        if layer.is_linear:
            assert isinstance(entry, RollingDeltaSlotCache)
            la = layer.linear_attn
            # fp32 slots also take the fused slot-indexed kernel. Before, fp32 fell to `slice_for_slots` +
            # `scatter_from_subcache` (two full-state copies per layer per step: rolling decode took 2.3x the int8
            # time on 4B B=32, peak 17.4 GB). `FAST_QWEN3_USE_GDN_METAL=0` restores the old path.
            use_gdn_kernel = (
                entry.state_mode in GDN_BLK32_STATE_MODES
                or (entry.state_mode in ("bf16", "fp32") and env_metal is not False)
                or (env_metal is True)
            )
            # Route sole-slot `b_act == 1` steps on production modes (`fp32`, `bf16`, `int8_ef4`, or explicit
            # `exact_order=True`) through `GatedDeltaLayer(..., exact_order=True)` so `b1_mtp_handoff=False`
            # stays `0.0 ULP` bit-exact with `continue_qwen3_b1_from_rolling`, while preserving legacy `int8_blk32`.
            b1_route_exact_gdn = bool(
                is_b1_single and (exact_order is True or entry.state_mode != "int8_blk32")
            )
            can_fused_gdn = bool(
                use_slot_gdn
                and (not b1_route_exact_gdn)
                and use_gdn_kernel
                and entry.conv_depth == 3
                and la.conv_k == 4
                and la.head_k_dim == la.head_v_dim
                and la.head_k_dim >= 32
                and (la.head_k_dim % 32) == 0
                and h.dtype in (mx.bfloat16, mx.float16)
            )
            if can_fused_gdn:
                if entry.replay_ring is not None and entry.replay_ring.has_pending:
                    entry.flush_replay_ring()
                is_contig_full = (
                    b_act == entry.b_slots and active_list == list(range(entry.b_slots))
                )
                ins = la.in_group(layer.input_layernorm(h))
                qkv = ins["qkv"]
                z = ins["z"].reshape(b_act, 1, la.num_v_heads, la.head_v_dim)
                b_gate = ins["b"]
                a_gate = ins["a"]
                cw_raw = la.conv1d.weight
                cached_id = getattr(la, "_conv_w_2d_src_id", None)
                cw_2d = getattr(la, "_conv_w_2d_cached", None)
                if cw_2d is None or cached_id != id(cw_raw):
                    cw_2d = mx.contiguous(cw_raw[:, :, 0])
                    la._conv_w_2d_cached = cw_2d
                    la._conv_w_2d_src_id = id(cw_raw)

                q_g, k_g, v_g, g_g, beta_g, cs_new = fused_gdn_pre_recurrence(
                    qkv,
                    entry.conv_state,
                    slot_idx,
                    cw_2d,
                    a_gate,
                    b_gate,
                    la.A_log,
                    la.dt_bias,
                    hk=la.num_k_heads,
                    hv=la.num_v_heads,
                    head_dim=la.head_k_dim,
                    inv_scale=la._inv_scale,
                    rms_eps=la._rms_eps,
                )
                y_g, rec_new = gdn_delta_update_slot_indexed(
                    q_g,
                    k_g,
                    v_g,
                    g_g,
                    beta_g,
                    slot_idx,
                    codes_pool=entry.rec_codes,
                    scales_pool=entry.rec_scales,
                    ef_pool=entry.rec_ef,
                    state_pool=entry.rec_state,
                    state_mode=entry.state_mode,
                )
                if is_contig_full:
                    entry.conv_state = cs_new.astype(entry.conv_state.dtype)
                    if isinstance(rec_new, tuple):
                        entry.rec_codes, entry.rec_scales = rec_new[0], rec_new[1]
                        if len(rec_new) > 2:
                            entry.rec_ef = rec_new[2]
                    else:
                        entry.rec_state = rec_new
                else:
                    entry.conv_state[slot_idx] = cs_new.astype(entry.conv_state.dtype)
                    entry.write_slots(slot_idx, rec_new)

                normed = la.norm(y_g, z).reshape(b_act, 1, la.value_dim)
                delta = la.out_proj(normed)
                if la._out_lora is not None:
                    la_t, lb_t, sc = la._out_lora
                    delta = delta + (
                        mx.matmul(mx.matmul(normed.astype(mx.bfloat16), la_t), lb_t) * sc
                    ).astype(delta.dtype)
                h = h + delta
            else:
                sub_c = entry.slice_for_slots(slot_idx)
                eff_ex = (
                    True
                    if ((is_b1_single or is_b1_exact_multi) and exact_order is None)
                    else exact_order
                )
                h = h + layer.linear_attn(layer.input_layernorm(h), sub_c, exact_order=eff_ex)
                entry.scatter_from_subcache(slot_idx, sub_c)
        else:
            assert isinstance(entry, RollingKVCache)
            h = h + _full_attn_step(
                layer,
                entry,
                layer.input_layernorm(h),
                cos_a=cos_a,
                sin_a=sin_a,
                rope_offset=b1_rope_offset,
                slot_ids=slot_idx,
                positions=pos_arr,
                valid_lens=valid_arr,
                is_prefill=False,
                max_valid=eff_max_valid,
                min_valid=eff_min_valid,
                slot_ids_host=active_list,
                positions_host=pos_host,
                sparse_already_mapped=sparse_mapped,
            )
        h = h + layer.mlp(layer.post_attention_layernorm(h))

    return model.norm(h)


# Default max packed-varlen FF tokens per active slot (`fs-fbt4`: verified at k_max=32
# vs T=1 on Base M5 n=150 ABBA; Stage-0 k_max=32 vs 16 matched step counts).
_DEFAULT_ROLLING_FF_COALESCE_MAX = 32


def _resolve_rolling_ff_coalesce_max(ff_coalesce_max_tokens: int | None) -> int:
    if ff_coalesce_max_tokens is not None:
        if isinstance(ff_coalesce_max_tokens, bool) or not isinstance(ff_coalesce_max_tokens, int):
            raise ValueError(
                f"ff_coalesce_max_tokens must be an integer or None, got {ff_coalesce_max_tokens!r}"
            )
        return max(1, int(ff_coalesce_max_tokens))
    raw = os.environ.get("FAST_QWEN3_ROLLING_FF_COALESCE_MAX", "").strip()
    if not raw:
        return _DEFAULT_ROLLING_FF_COALESCE_MAX
    try:
        return max(1, int(raw))
    except ValueError as exc:
        raise ValueError(
            f"FAST_QWEN3_ROLLING_FF_COALESCE_MAX must be an integer, got {raw!r}"
        ) from exc


def _resolve_rolling_ff_coalesce_budget(
    ff_coalesce_token_budget: int | None,
    *,
    eff_b_slots: int,
) -> int:
    default_budget = max(128, 2 * max(1, int(eff_b_slots)))
    if ff_coalesce_token_budget is not None:
        if isinstance(ff_coalesce_token_budget, bool) or not isinstance(ff_coalesce_token_budget, int):
            raise ValueError(
                f"ff_coalesce_token_budget must be an integer or None, got {ff_coalesce_token_budget!r}"
            )
        return max(1, int(ff_coalesce_token_budget))
    raw = os.environ.get("FAST_QWEN3_ROLLING_FF_COALESCE_BUDGET", "").strip()
    if not raw:
        return default_budget
    try:
        return max(1, int(raw))
    except ValueError as exc:
        raise ValueError(
            f"FAST_QWEN3_ROLLING_FF_COALESCE_BUDGET must be an integer, got {raw!r}"
        ) from exc


def forward_hidden_rolling_varlen(
    model: FastQwen3Model,
    cache: RollingHybridCache,
    flat_token_ids: mx.array | Sequence[int],
    slot_ids: Sequence[int],
    step_lens: Sequence[int],
    start_positions: Sequence[int],
    *,
    max_valid: int | None = None,
    exact_order: bool | None = None,
) -> mx.array:
    """Run 1 zero-pad packed-varlen rolling decode step across `slot_ids` with per-slot `step_lens >= 1`.

    Packs all valid queued tokens `[tid] + mid_ff` across active slots into a contiguous `(1, N_valid, H)`
    stream so embeddings, RMSNorms, RoPE, linear projections, MLPs, Full-Attention KV scatter/attend, and
    slot-indexed GDN pre-recurrence/recurrence execute with zero pad tokens. Returns post-`model.norm`
    hidden states `(b_act, H)` at each active slot's final ingested token.
    """
    active_list = [int(s) for s in slot_ids]
    lens_list = [int(l) for l in step_lens]
    pos_host = [int(p) for p in start_positions]
    b_act = len(active_list)
    if len(lens_list) != b_act or len(pos_host) != b_act:
        raise ValueError(
            f"Mismatched varlen lengths: slot_ids={b_act}, step_lens={len(lens_list)}, "
            f"start_positions={len(pos_host)}"
        )
    if b_act == 0:
        return mx.zeros((0, int(model.cfg.hidden_size)), dtype=mx.bfloat16)

    seen_slots: set[int] = set()
    shared_min_pos = int(getattr(cache, "shared_prefix_len", 0) or 0)
    cache_cap = int(cache.cap)
    cache_b_slots = int(cache.b_slots)
    cu_seqlens_list: list[int] = [0]
    tok_row_list: list[int] = []
    tok_off_list: list[int] = []
    flat_slots_list: list[int] = []
    flat_pos_list: list[int] = []
    flat_valid_list: list[int] = []
    last_idx_list: list[int] = []
    max_seq_len = 0
    for r in range(b_act):
        lr = lens_list[r]
        if lr <= 0:
            raise ValueError(f"step_lens[{r}] must be >= 1, got {lr}")
        if lr > max_seq_len:
            max_seq_len = lr
        sid = active_list[r]
        if sid < 0 or sid >= cache_b_slots:
            raise ValueError(f"slot_ids[{r}]={sid} out of bounds for b_slots={cache_b_slots}")
        if sid in seen_slots:
            raise ValueError(f"slot_ids must be unique, duplicate slot {sid}")
        seen_slots.add(sid)
        p0 = pos_host[r]
        if p0 < shared_min_pos:
            raise ValueError(
                f"start_positions[{r}]={p0} < shared_prefix_len={shared_min_pos}"
            )
        if p0 + lr > cache_cap:
            raise ValueError(
                f"Slot {sid} varlen range [{p0}, {p0 + lr}) exceeds Cap={cache_cap}"
            )
        for j in range(lr):
            tok_row_list.append(r)
            tok_off_list.append(j)
            flat_slots_list.append(sid)
            pj = p0 + j
            flat_pos_list.append(pj)
            flat_valid_list.append(pj + 1)
        cu_next = cu_seqlens_list[-1] + lr
        cu_seqlens_list.append(cu_next)
        last_idx_list.append(cu_next - 1)

    n_tok = cu_seqlens_list[-1]
    toks_1d = (
        flat_token_ids.astype(mx.int32).reshape(-1)
        if isinstance(flat_token_ids, mx.array)
        else mx.array(flat_token_ids, dtype=mx.int32)
    )
    if int(toks_1d.shape[0]) != n_tok:
        raise ValueError(f"flat_token_ids length {int(toks_1d.shape[0])} != sum(step_lens)={n_tok}")

    req_max_valid = max(flat_valid_list)
    if max_valid is None:
        eff_max_valid = req_max_valid
    else:
        eff_max_valid = int(max_valid)
        if eff_max_valid < req_max_valid:
            raise ValueError(
                f"max_valid={eff_max_valid} < max required valid length {req_max_valid}"
            )
    slot_idx = mx.array(active_list, dtype=mx.int32)
    cu_arr = mx.array(cu_seqlens_list, dtype=mx.int32)
    tok_row_arr = mx.array(tok_row_list, dtype=mx.int32)
    tok_off_arr = mx.array(tok_off_list, dtype=mx.int32)
    flat_slot_arr = mx.array(flat_slots_list, dtype=mx.int32)
    flat_pos_arr = mx.array(flat_pos_list, dtype=mx.int32)
    flat_valid_arr = mx.array(flat_valid_list, dtype=mx.int32)
    last_idx_arr = mx.array(last_idx_list, dtype=mx.int32)

    sparse_mapped = False
    if getattr(cache, "sparse_pool", None) is not None:
        cache.ensure_sparse_pages_for_step(active_list, pos_host, lens_list)
        sparse_mapped = True

    h = model.embed_tokens(toks_1d[None, :])
    is_b1_exact = b_act == 1 and bool(_EXACT_VERIFY_MODE.get())
    if is_b1_exact:
        cos_a, sin_a = None, None
        b1_rope_offset = int(pos_host[0])
    else:
        cos_a, sin_a = model.precompute_rope_trig(flat_pos_arr[None, :])
        b1_rope_offset = 0

    env_metal = _use_gdn_metal_override()
    use_slot_gdn = bool(
        mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu
    )

    for layer, entry in zip(model.layers, cache.layer_caches):
        if layer.is_linear:
            assert isinstance(entry, RollingDeltaSlotCache)
            la = layer.linear_attn
            use_gdn_kernel = (
                entry.state_mode in GDN_BLK32_STATE_MODES
                or (entry.state_mode in ("bf16", "fp32") and env_metal is not False)
                or (env_metal is True)
            )
            b1_route_exact_gdn = bool(
                b_act == 1 and (exact_order is True or entry.state_mode != "int8_blk32")
            )
            can_fused_gdn = bool(
                use_slot_gdn
                and (not b1_route_exact_gdn)
                and use_gdn_kernel
                and entry.conv_depth == 3
                and la.conv_k == 4
                and la.head_k_dim == la.head_v_dim
                and la.head_k_dim >= 32
                and (la.head_k_dim % 32) == 0
                and h.dtype in (mx.bfloat16, mx.float16)
            )
            if can_fused_gdn:
                if entry.replay_ring is not None and entry.replay_ring.has_pending:
                    entry.flush_replay_ring()
                is_contig_full = (
                    b_act == entry.b_slots and active_list == list(range(entry.b_slots))
                )
                ins = la.in_group(layer.input_layernorm(h))
                qkv_2d = ins["qkv"][0]
                z = ins["z"].reshape(1, n_tok, la.num_v_heads, la.head_v_dim)
                b_2d = ins["b"][0]
                a_2d = ins["a"][0]
                cw_raw = la.conv1d.weight
                cached_id = getattr(la, "_conv_w_2d_src_id", None)
                cw_2d = getattr(la, "_conv_w_2d_cached", None)
                if cw_2d is None or cached_id != id(cw_raw):
                    cw_2d = mx.contiguous(cw_raw[:, :, 0])
                    la._conv_w_2d_cached = cw_2d
                    la._conv_w_2d_src_id = id(cw_raw)

                q_g, k_g, v_g, g_g, beta_g, cs_new = fused_gdn_pre_recurrence_varlen(
                    qkv_2d,
                    entry.conv_state,
                    slot_idx,
                    cu_arr,
                    tok_row_arr,
                    tok_off_arr,
                    cw_2d,
                    a_2d,
                    b_2d,
                    la.A_log,
                    la.dt_bias,
                    hk=la.num_k_heads,
                    hv=la.num_v_heads,
                    head_dim=la.head_k_dim,
                    inv_scale=la._inv_scale,
                    rms_eps=la._rms_eps,
                    conv_w_contiguous=True,
                    all_nonempty=True,
                )
                y_g, rec_new = gdn_delta_update_slot_indexed_varlen(
                    q_g,
                    k_g,
                    v_g,
                    g_g,
                    beta_g,
                    slot_idx,
                    cu_arr,
                    max_seq_len=max_seq_len,
                    codes_pool=entry.rec_codes,
                    scales_pool=entry.rec_scales,
                    ef_pool=entry.rec_ef,
                    state_pool=entry.rec_state,
                    state_mode=entry.state_mode,
                    exact_order=bool(exact_order is True),
                )
                if is_contig_full:
                    entry.conv_state = cs_new.astype(entry.conv_state.dtype)
                    if isinstance(rec_new, tuple):
                        entry.rec_codes, entry.rec_scales = rec_new[0], rec_new[1]
                        if len(rec_new) > 2:
                            entry.rec_ef = rec_new[2]
                    else:
                        entry.rec_state = rec_new
                else:
                    entry.conv_state[slot_idx] = cs_new.astype(entry.conv_state.dtype)
                    entry.write_slots(slot_idx, rec_new)

                normed = la.norm(y_g[None], z).reshape(1, n_tok, la.value_dim)
                delta = la.out_proj(normed)
                if la._out_lora is not None:
                    la_t, lb_t, sc = la._out_lora
                    delta = delta + (
                        mx.matmul(mx.matmul(normed.astype(mx.bfloat16), la_t), lb_t) * sc
                    ).astype(delta.dtype)
                h = h + delta
            else:
                x_norm = layer.input_layernorm(h)
                eff_ex = True if (b_act == 1 and exact_order is None) else exact_order
                out_parts: list[mx.array] = []
                for r, sid in enumerate(active_list):
                    s0, s1 = cu_seqlens_list[r], cu_seqlens_list[r + 1]
                    sub_c = entry.slice_for_slots([sid])
                    out_r = layer.linear_attn(x_norm[:, s0:s1, :], sub_c, exact_order=eff_ex)
                    entry.scatter_from_subcache([sid], sub_c)
                    out_parts.append(out_r)
                h = h + (out_parts[0] if len(out_parts) == 1 else mx.concatenate(out_parts, axis=1))
        else:
            assert isinstance(entry, RollingKVCache)
            sa = layer.self_attn
            x_in = layer.input_layernorm(h)
            parts = _apply_maybe_exact_group(sa.qkvg_group, x_in)
            q = sa.q_norm(parts["q"].reshape(1, n_tok, sa.num_q_heads, sa.head_dim)).transpose(0, 2, 1, 3)
            k = sa.k_norm(parts["k"].reshape(1, n_tok, sa.num_kv_heads, sa.head_dim)).transpose(0, 2, 1, 3)
            v = parts["v"].reshape(1, n_tok, sa.num_kv_heads, sa.head_dim).transpose(0, 2, 1, 3)
            gate = parts["gate"]
            if is_b1_exact:
                qk = sa.rope(mx.concatenate([q, k], axis=1), offset=b1_rope_offset)
                q, k = mx.split(qk, [sa.num_q_heads], axis=1)
            else:
                assert cos_a is not None and sin_a is not None
                q = apply_partial_rope_trig(q, cos_a, sin_a, sa.rot_dims)
                k = apply_partial_rope_trig(k, cos_a, sin_a, sa.rot_dims)

            q_tok = q[0].transpose(1, 0, 2)[:, :, None, :]
            k_tok = k[0].transpose(1, 0, 2)[:, :, None, :]
            v_tok = v[0].transpose(1, 0, 2)[:, :, None, :]
            entry.scatter_decode_step(
                flat_slot_arr,
                flat_pos_arr,
                k_tok,
                v_tok,
                slot_ids_host=flat_slots_list,
                positions_host=flat_pos_list,
                already_mapped=sparse_mapped,
            )
            if is_b1_exact:
                sid0 = active_list[0]
                step_outs = [
                    entry.attend_slot_single(
                        sid0,
                        q_tok[j : j + 1],
                        cur_len=flat_valid_list[j],
                        scale=sa.scale,
                        use_apple10_force_fused=sa._use_apple10_force_fused,
                    )
                    for j in range(n_tok)
                ]
                attn_tok = mx.concatenate(step_outs, axis=0)
            else:
                attn_tok = entry.attend_rolling_decode(
                    q_tok,
                    flat_slot_arr,
                    flat_valid_arr,
                    scale=sa.scale,
                    use_apple10_force_fused=sa._use_apple10_force_fused,
                    max_valid=eff_max_valid,
                    min_valid=min(flat_valid_list),
                )
            attn_flat = attn_tok[:, :, 0, :].reshape(1, n_tok, sa.q_dim)
            gated = fused_sigmoid_attn_gate(attn_flat, gate)
            res = _apply_maybe_exact_linear(sa.o_proj, gated)
            if sa._o_lora is not None:
                la_t, lb_t, sc = sa._o_lora
                res = res + (
                    mx.matmul(mx.matmul(gated.astype(mx.bfloat16), la_t), lb_t) * sc
                ).astype(res.dtype)
            h = h + res
        h = h + layer.mlp(layer.post_attention_layernorm(h))

    h_last = mx.take(h[0], last_idx_arr, axis=0)
    return model.norm(h_last)


def _fold_upfront_ff(
    prompt_ids: Sequence[int],
    gram: GrammarHelper | None,
    stop_token_ids: frozenset[int],
    max_tokens: int,
) -> tuple[Any | None, list[int], list[int], bool, bool]:
    """Fold deterministic `upfront_ff` into prefill; return `(matcher, prefill_ids, ans_ids, done, hit_max)`."""
    matcher = gram.new_matcher() if gram is not None else None
    up_clean: list[int] = []
    hit_stop_up = False
    if matcher is not None and gram is not None and gram.upfront_ff:
        for t in gram.upfront_ff:
            ti = int(t)
            if ti in stop_token_ids:
                hit_stop_up = True
                break
            up_clean.append(ti)

    if len(up_clean) >= max_tokens:
        cap_ff = up_clean[:max_tokens]
        term_up = resolve_grammar_termination(
            matcher,
            emitted_len=len(up_clean),
            max_tokens=max_tokens,
            hit_eos=hit_stop_up,
        )
        return matcher, list(prompt_ids), cap_ff, True, (term_up != "stop")

    if hit_stop_up or (matcher is not None and matcher.is_stopped()):
        term_up = resolve_grammar_termination(
            matcher,
            emitted_len=len(up_clean),
            max_tokens=max_tokens,
            hit_eos=hit_stop_up,
        )
        return matcher, list(prompt_ids), up_clean, True, (term_up != "stop")

    return matcher, list(prompt_ids) + up_clean, list(up_clean), False, False


@dataclass
class Qwen3B1HandoffState:
    """Detached sole-slot state handed from `run_qwen3_decode_rolling` to a `B=1` continuation loop."""

    doc_index: int
    slot_id: int
    cache: list[DeltaSlotCache | GrowingKVCache]
    cur_h_1d: mx.array
    prompt_ids: list[int]
    prefill_ids: list[int]
    answer_ids: list[int]
    pending_token: int
    remaining_tokens: int
    max_tokens: int
    position: int
    grammar: GrammarHelper | None
    matcher: Any | None
    schema_obj: dict[str, Any] | None
    mtp_drafter: Any | None = None
    suffix_drafter: SessionSuffixTree | None = None


def _collect_b1_cache_arrays(cache: Sequence[DeltaSlotCache | GrowingKVCache]) -> list[mx.array]:
    arrs: list[mx.array] = []
    for entry in cache:
        if isinstance(entry, DeltaSlotCache):
            if entry.conv_state is not None:
                arrs.append(entry.conv_state)
            if entry.rec_codes is not None and entry.rec_scales is not None:
                arrs.append(entry.rec_codes)
                arrs.append(entry.rec_scales)
                if entry.rec_ef is not None:
                    arrs.append(entry.rec_ef)
            elif entry._rec_state is not None:
                arrs.append(entry._rec_state)
        elif isinstance(entry, GrowingKVCache):
            if entry._shared_prefix_bf16 is not None:
                arrs.extend(entry._shared_prefix_bf16)
            if entry.keys is not None and entry.values is not None:
                arrs.append(entry.keys)
                arrs.append(entry.values)
    return arrs


def continue_qwen3_b1_from_rolling(
    model: FastQwen3Model,
    tokenizer: Any,
    state: Qwen3B1HandoffState,
    finalize_item_fn: Callable[..., Any],
    select_tokens_fn: Callable[..., tuple[dict[int, int], dict[int, dict[str, float] | None], int]],
    *,
    select_from_logits_fn: Callable[..., tuple[int, dict[str, float] | None, bool]] | None = None,
    new_to_old: np.ndarray | None = None,
    new_to_old_mx: mx.array | None = None,
    mtp_drafter: Any | None = None,
    suffix_drafter: SessionSuffixTree | None = None,
    preserve_session: bool = False,
    allow_ff_jump: bool = False,
    ignore_eos: bool = False,
    deterministic: bool = False,
) -> tuple[Any, dict[str, Any]]:
    """Continue a sole surviving rolling slot at `B=1` using `SessionSuffixTree` / `Qwen3MtpDrafter` with `exact_gdn_order=True`."""
    eff_det = bool(deterministic) or bool(getattr(model, "_deterministic_dispatch", False))
    eff_ignore_eos = bool(ignore_eos and state.grammar is None and state.schema_obj is None)
    stop_token_ids: frozenset[int] = (
        frozenset() if eff_ignore_eos else frozenset(int(t) for t in tokenizer.stop_token_ids)
    )
    eff_max_tokens = max(0, int(state.max_tokens))
    cache = state.cache
    gram = state.grammar
    matcher = state.matcher
    answer_ids = list(state.answer_ids)
    history_ids = list(state.prompt_ids) + list(answer_ids)
    pending_tokens: list[int] = [int(state.pending_token)]
    cur_h_1d = state.cur_h_1d
    mtp_pos = int(state.position)

    eff_mtp = mtp_drafter if mtp_drafter is not None else state.mtp_drafter
    eff_suffix = None if eff_det else (suffix_drafter if suffix_drafter is not None else state.suffix_drafter)
    is_moe = bool(getattr(getattr(model, "cfg", None), "is_moe", False))
    matcher_rollback_ok = bool(
        matcher is None or supports_zero_clone_rollback(matcher) or supports_deep_copy(matcher)
    )
    use_native_mtp = bool(eff_mtp is not None and (not is_moe) and matcher_rollback_ok)
    use_suffix = bool(eff_suffix is not None and (not is_moe) and matcher_rollback_ok)
    use_spec = bool(use_native_mtp or use_suffix)
    used_mtp_flag = use_native_mtp
    used_suffix_flag = use_suffix

    if new_to_old is None:
        vremap = getattr(model, "vocab_remap", None)
        if vremap is not None and getattr(vremap, "new_to_old", None) is not None:
            new_to_old = np.asarray(vremap.new_to_old, dtype=np.int32)
        else:
            new_to_old = np.arange(int(getattr(model, "vocab_n", model.cfg.vocab_size)), dtype=np.int32)
    old_to_new = (
        model.vocab_remap.old_to_new
        if getattr(model, "vocab_remap", None) is not None
        else None
    )
    if new_to_old_mx is None and getattr(model, "vocab_remap", None) is not None:
        new_to_old_mx = mx.array(new_to_old, dtype=mx.int32)
    n_vocab_eff = int(len(new_to_old))
    vocab_size_full = int(getattr(model, "vocab_n", model.cfg.vocab_size))

    def _decode_fn(ids: Sequence[int]) -> str:
        return str(tokenizer.decode(list(ids), skip_special_tokens=False))

    mtp_cache = eff_mtp.make_cache() if (use_native_mtp and eff_mtp is not None) else None
    mtp_breaker = (
        eff_mtp.make_circuit_breaker(
            has_grammar=(matcher is not None),
            single_submission=True,
        )
        if (
            not eff_det
            and use_native_mtp
            and eff_mtp is not None
            and hasattr(eff_mtp, "make_circuit_breaker")
        )
        else None
    )
    mtp_catchup = (
        Qwen3MtpCatchupController(eff_mtp, model, mtp_cache, exact_verify=eff_det)
        if (use_native_mtp and eff_mtp is not None and mtp_cache is not None)
        else None
    )
    router = CascadeRouterState(hysteresis_k0=1, mtp_breaker=mtp_breaker)
    # Dense B=1 straggler handoff only (`is_moe=True` and `B > 1` batched decode stay strictly disabled).
    survival_table = (
        None
        if (eff_det or is_moe or not use_suffix)
        else resolve_session_survival_table_qwen3(
            eff_suffix,
            preserve_session=preserve_session,
        )
    )
    suffix_cost_curve = DENSE_QWEN3_C_TGT
    mtp_step_cost = resolve_qwen3_mtp_step_cost(
        model,
        is_moe=is_moe,
        has_grammar=(matcher is not None),
    )
    suffix_yielded_to_mtp = 0
    max_suffix_lq_observed = 0
    draft_k = recommended_draft_k(1, has_grammar=(gram is not None)) if use_native_mtp else 0
    has_shared_pfx = any(
        isinstance(c, GrowingKVCache) and getattr(c, "_shared_prefix_bf16", None) is not None
        for c in cache
    )
    eff_suffix_max_k = min(DENSE_SUFFIX_MAX_DRAFT_K, 7) if has_shared_pfx else DENSE_SUFFIX_MAX_DRAFT_K
    eff_suffix_min_match_len = CASCADE_SUFFIX_MIN_MATCH_LEN if use_native_mtp else 2
    ewma_suffix_p = 0.85
    fh_has_keep_from_col = _fn_accepts_kwarg(model.forward_hidden, "keep_from_col")

    llm_steps = 0
    ff_tokens_added = 0
    mask_fallbacks = 0
    loop_aborts = 0
    spec_verify_calls = 0
    total_draft_proposed = 0
    total_draft_accepted = 0
    hit_max_flag = False
    stopped = bool(len(answer_ids) >= eff_max_tokens or (matcher is not None and matcher.is_stopped()))
    if stopped:
        hit_max_flag = (
            resolve_grammar_termination(
                matcher,
                emitted_len=len(answer_ids),
                max_tokens=eff_max_tokens,
                hit_eos=False,
            )
            != "stop"
        )

    def _consume_single_tok(tid: int) -> None:
        nonlocal ff_tokens_added, loop_aborts, hit_max_flag, stopped, pending_tokens
        if tid < 0 or tid in stop_token_ids:
            if matcher is not None or tid < 0:
                hit_max_flag = (
                    resolve_grammar_termination(
                        matcher,
                        emitted_len=len(answer_ids),
                        max_tokens=eff_max_tokens,
                        hit_eos=(tid in stop_token_ids),
                    )
                    != "stop"
                )
            stopped = True
            pending_tokens = []
            return
        answer_ids.append(tid)
        history_ids.append(tid)
        if use_suffix and eff_suffix is not None:
            eff_suffix.commit_tokens([tid])
        if (not eff_ignore_eos) and len(answer_ids) >= 16 and (len(answer_ids) % 8 == 0):
            if detect_catastrophic_token_loop(answer_ids, decode_fn=_decode_fn) is not None:
                loop_aborts += 1
                stopped = True
                pending_tokens = []
                return
        if matcher is not None:
            vsz_r1 = int(getattr(getattr(gram, "ltok", None), "vocab_size", 0) or 0) or None
            if not consume_tokens_non_poisoning(
                matcher, [tid], allow_guard_fail_open=True, vocab_size=vsz_r1
            ):
                hit_max_flag = (
                    resolve_grammar_termination(
                        matcher,
                        emitted_len=len(answer_ids),
                        max_tokens=eff_max_tokens,
                        hit_eos=False,
                        consume_ok=False,
                    )
                    != "stop"
                )
                stopped = True
                pending_tokens = []
                return
            if matcher.is_stopped():
                hit_max_flag = (
                    resolve_grammar_termination(
                        matcher,
                        emitted_len=len(answer_ids),
                        max_tokens=eff_max_tokens,
                        hit_eos=False,
                    )
                    != "stop"
                )
                stopped = True
                pending_tokens = []
                return
            if len(answer_ids) >= eff_max_tokens:
                hit_max_flag = True
                stopped = True
                pending_tokens = []
                return
            ff_clean: list[int] = []
            stopped_by_ff = False
            for ft in matcher.compute_ff_tokens():
                fti = int(ft)
                if fti in stop_token_ids:
                    stopped_by_ff = True
                    break
                if len(answer_ids) + len(ff_clean) >= eff_max_tokens:
                    break
                ff_clean.append(fti)
            ff_consume_ok = True
            if ff_clean:
                if consume_tokens_non_poisoning(
                    matcher, ff_clean, allow_guard_fail_open=True, vocab_size=vsz_r1
                ):
                    answer_ids.extend(ff_clean)
                    history_ids.extend(ff_clean)
                    if use_suffix and eff_suffix is not None:
                        eff_suffix.commit_tokens(ff_clean)
                    ff_tokens_added += len(ff_clean)
                else:
                    ff_consume_ok = False
                    ff_clean = []
            if stopped_by_ff or matcher.is_stopped():
                hit_max_flag = (
                    resolve_grammar_termination(
                        matcher,
                        emitted_len=len(answer_ids),
                        max_tokens=eff_max_tokens,
                        hit_eos=stopped_by_ff,
                        consume_ok=ff_consume_ok,
                    )
                    != "stop"
                )
                stopped = True
                pending_tokens = []
                return
            if len(answer_ids) >= eff_max_tokens:
                hit_max_flag = True
                stopped = True
                pending_tokens = []
                return
            pending_tokens = [tid] + ff_clean
            return
        if len(answer_ids) >= eff_max_tokens:
            hit_max_flag = True
            stopped = True
            pending_tokens = []
            return
        pending_tokens = [tid]

    try:
        if use_suffix and eff_suffix is not None:
            if not preserve_session:
                eff_suffix.reset_session()
            eff_suffix.begin_request(history_ids)

        with exact_gdn_order(True):
            while not stopped and pending_tokens:
                rem_room = eff_max_tokens - len(answer_ids)
                if rem_room <= 0:
                    hit_max_flag = True
                    stopped = True
                    break

                if use_spec and len(pending_tokens) == 1 and rem_room >= 2:
                    last_tok = pending_tokens[0]
                    rem_draft_room = rem_room - 1
                    pen_near = (
                        compute_loop_breaker_penalties(
                            answer_ids,
                            window=96,
                            min_prior_hits=3,
                            base_penalty=8.0,
                            stop_token_ids=stop_token_ids,
                            decode_fn=_decode_fn,
                        )
                        if use_native_mtp
                        else {}
                    )

                    cap_k_mtp = min(draft_k, rem_draft_room) if use_native_mtp else 0
                    step_router_snap = (
                        router._last_spec_route,
                        router.transitions_suffix_to_mtp,
                        router.transitions_mtp_to_suffix,
                    )
                    suffix_drafts: list[int] = []
                    suffix_match_len = 0
                    suffix_top_share = 0.0
                    yielded_cur = False
                    if use_suffix and eff_suffix is not None and not pen_near:
                        suffix_cap_k = min(eff_suffix_max_k, rem_draft_room)
                        if suffix_cap_k >= 1:
                            min_rate_mtp: float | None = None
                            if (
                                survival_table is not None
                                and use_native_mtp
                                and mtp_catchup is not None
                                and eff_mtp is not None
                                and cap_k_mtp >= 1
                                and (router.consec_suffix_misses + 1) >= router.hysteresis_k0
                            ):
                                min_rate_mtp = router.live_mtp_rate(
                                    suffix_cost_curve,
                                    draft_step_cost=mtp_step_cost,
                                    k_mtp=cap_k_mtp,
                                    base_rows=1,
                                )
                            suffix_drafts, suffix_match_len, suffix_top_share, yielded_cur = (
                                draft_suffix_candidates_qwen3(
                                    eff_suffix,
                                    history_ids,
                                    cap_k=suffix_cap_k,
                                    is_moe=is_moe,
                                    min_match_len=eff_suffix_min_match_len,
                                    max_draft_k=eff_suffix_max_k,
                                    ewma_suffix_p=ewma_suffix_p,
                                    base_rows=1,
                                    matcher=matcher,
                                    stop_ids=stop_token_ids,
                                    gram=gram,
                                    vocab_size=vocab_size_full,
                                    new_to_old=new_to_old,
                                    old_to_new=old_to_new,
                                    strict_ff_boundary=True,
                                    survival_table=survival_table,
                                    min_rate=min_rate_mtp,
                                    cost_curve=suffix_cost_curve,
                                    return_meta=True,
                                )
                            )

                    route = router.choose_route(
                        suffix_drafts,
                        has_mtp=bool(use_native_mtp and mtp_catchup is not None and eff_mtp is not None),
                        seed_valid=True,
                        safe_k_mtp=max(0, cap_k_mtp),
                    )

                    if route in ("suffix", "mtp"):
                        is_suffix_route = route == "suffix"
                        drafts: list[int] = []
                        mtp_draft_base_off = 0
                        mtp_round_active = False
                        if is_suffix_route:
                            drafts = list(suffix_drafts)
                        else:
                            assert eff_mtp is not None and mtp_cache is not None and mtp_catchup is not None
                            mtp_round_active = True
                            mtp_draft_base_off = mtp_catchup.begin_round()
                            if not pen_near:
                                d_tok_mx = mx.array([[last_tok]], dtype=mx.int32)
                                d_prev_h = cur_h_1d[None, None, :]
                                step_arrs: list[tuple[mx.array, mx.array]] = []
                                for _ in range(cap_k_mtp):
                                    dh = eff_mtp.forward_hidden(d_tok_mx, d_prev_h, model, mtp_cache)
                                    dl = model.project_logits(dh)
                                    dl_row = dl[0, 0, :n_vocab_eff] if int(dl.shape[-1]) > n_vocab_eff else dl[0, 0]
                                    idx_m = mx.argmax(dl_row, axis=-1)
                                    has_nan_m = mx.any(mx.isnan(dl_row))
                                    nxt_m = (
                                        new_to_old_mx[idx_m] if new_to_old_mx is not None else idx_m
                                    ).astype(mx.int32)
                                    step_arrs.append((nxt_m, has_nan_m))
                                    d_tok_mx = nxt_m.reshape(1, 1)
                                    d_prev_h = dh
                                mx.eval(*[arr for pair in step_arrs for arr in pair])  # guard: allow-eval
                                for nxt_m, has_nan_m in step_arrs:
                                    if bool(np.asarray(has_nan_m).item()):  # guard: allow-sync
                                        break
                                    d_next = int(np.asarray(nxt_m).item())  # guard: allow-sync
                                    drafts.append(d_next)
                                    if d_next in stop_token_ids:
                                        break
                            else:
                                d_tok = last_tok
                                d_prev_h = cur_h_1d[None, None, :]
                                for _ in range(cap_k_mtp):
                                    dh = eff_mtp.forward_hidden(
                                        mx.array([[d_tok]], dtype=mx.int32), d_prev_h, model, mtp_cache
                                    )
                                    dl = model.project_logits(dh)
                                    mx.eval(dh, dl)  # guard: allow-eval
                                    dl_np = np.asarray(dl[0, 0].astype(mx.float32))  # guard: allow-sync
                                    if dl_np.shape[-1] > n_vocab_eff:
                                        dl_np = dl_np[:n_vocab_eff]
                                    d_pen = compute_loop_breaker_penalties(
                                        answer_ids + drafts,
                                        window=96,
                                        min_prior_hits=4,
                                        base_penalty=8.0,
                                        stop_token_ids=stop_token_ids,
                                        decode_fn=_decode_fn,
                                    )
                                    if d_pen:
                                        dl_np, d_idx = apply_loop_breaker_penalties_1d(dl_np, d_pen, old_to_new)
                                    else:
                                        d_idx = safe_argmax_1d(dl_np)
                                    if d_idx < 0 or d_idx >= n_vocab_eff:
                                        break
                                    d_next = int(new_to_old[d_idx])  # guard: allow-sync
                                    drafts.append(d_next)
                                    if d_next in stop_token_ids:
                                        break
                                    d_tok = d_next
                                    d_prev_h = dh

                            if matcher is not None and drafts:
                                with _preserve_whitespace_guard(matcher):
                                    drafts = filter_drafts_with_grammar(
                                        drafts,
                                        matcher,
                                        stop_token_ids,
                                        json_gram=gram,
                                        vocab_size=vocab_size_full,
                                        new_to_old=new_to_old,
                                        old_to_new=old_to_new,
                                    )

                        if (
                            drafts
                            and matcher is not None
                            and not supports_zero_clone_rollback(matcher, len(drafts))
                            and not supports_deep_copy(matcher)
                        ):
                            drafts = drafts[: _effective_rollback_cap(matcher, len(drafts))]

                        if not drafts:
                            if mtp_round_active and mtp_cache is not None and mtp_catchup is not None:
                                mtp_cache.rewind_to(mtp_draft_base_off)
                                mtp_catchup.clear_round_checkpoint()
                                mtp_round_active = False
                            (
                                router._last_spec_route,
                                router.transitions_suffix_to_mtp,
                                router.transitions_mtp_to_suffix,
                            ) = step_router_snap
                        else:
                            use_zc_spec = (
                                matcher is not None and supports_zero_clone_rollback(matcher, len(drafts))
                            )
                            spec_matcher = (
                                matcher
                                if use_zc_spec
                                else (matcher.deep_copy() if matcher is not None else None)
                            )
                            spec_consumed = 0
                            round_mask_fb = 0

                            def _pick_greedy_gpu(
                                step_idx: int,
                                top1_idx: int,
                                _stats: tuple[float, float, float, float] | tuple[float, float, float] | None,
                                lazy_logits_fn: Callable[[], np.ndarray],
                            ) -> int:
                                nonlocal round_mask_fb, spec_consumed
                                hist_slice = answer_ids + drafts[:step_idx]
                                if select_from_logits_fn is None:
                                    h1d = getattr(lazy_logits_fn, "hidden_1d", None)
                                    assert h1d is not None
                                    tids_s, _, fb_s = select_tokens_fn(
                                        h1d[None, :],
                                        [0],
                                        1,
                                        matchers=[spec_matcher],
                                        grammars=[gram if spec_matcher is not None else None],
                                        recent_tokens_by_row=[hist_slice],
                                        rngs=[None],
                                        temperature=0.0,
                                        top_p=1.0,
                                        repeat_penalty=True,
                                        collect_telemetry=False,
                                    )
                                    round_mask_fb += int(fb_s)
                                    t_out = int(tids_s[0])
                                else:
                                    cand_ok = False
                                    t_out = -1
                                    if 0 <= top1_idx < n_vocab_eff:
                                        cand_tid = int(new_to_old[top1_idx])  # guard: allow-sync
                                        is_pen = False
                                        if cand_tid not in stop_token_ids:
                                            min_hits = 5 if spec_matcher is not None else 4
                                            pen = compute_loop_breaker_penalties(
                                                hist_slice,
                                                window=96,
                                                min_prior_hits=min_hits,
                                                base_penalty=8.0,
                                                stop_token_ids=stop_token_ids,
                                                decode_fn=_decode_fn,
                                            )
                                            is_pen = bool(pen and cand_tid in pen)
                                        if (not is_pen) and (
                                            spec_matcher is None
                                            or bool(spec_matcher.validate_tokens([cand_tid]))
                                        ):
                                            t_out = cand_tid
                                            cand_ok = True
                                    if not cand_ok:
                                        step_logits = lazy_logits_fn()
                                        t_out, _, was_masked = select_from_logits_fn(
                                            step_logits,
                                            full_hidden_1d=getattr(lazy_logits_fn, "hidden_1d", None),
                                            matcher=spec_matcher,
                                            gram=(gram if spec_matcher is not None else None),
                                            recent_tokens=hist_slice,
                                            temperature=0.0,
                                            repeat_penalty=True,
                                            collect_telemetry=False,
                                        )
                                        if was_masked:
                                            round_mask_fb += 1
                                if (
                                    step_idx < len(drafts)
                                    and t_out >= 0
                                    and t_out == int(drafts[step_idx])
                                    and t_out not in stop_token_ids
                                    and spec_matcher is not None
                                ):
                                    vsz_rsp = int(getattr(getattr(gram, "ltok", None), "vocab_size", 0) or 0) or None
                                    if not consume_tokens_non_poisoning(
                                        spec_matcher,
                                        [t_out],
                                        allow_guard_fail_open=True,
                                        vocab_size=vsz_rsp,
                                    ):
                                        raise RuntimeError(
                                            f"Speculative grammar matcher failed to consume verified token {t_out}"
                                        )
                                    if use_zc_spec:
                                        spec_consumed += 1
                                return t_out

                            with _preserve_whitespace_guard(matcher, enabled=use_zc_spec):
                                try:
                                    emitted, acc_h, n_drafts_matched = verify_draft_sequence_b1(
                                        model,
                                        cache,
                                        last_tok,
                                        drafts,
                                        pick_token_gpu_fn=_pick_greedy_gpu,
                                        stop_token_ids=stop_token_ids,
                                        vocab_limit=(
                                            n_vocab_eff if getattr(model, "vocab_remap", None) is None else None
                                        ),
                                        exact_order=True,
                                        exact_verify=True,
                                    )
                                finally:
                                    if use_zc_spec and spec_consumed > 0 and matcher is not None:
                                        rollback_matcher_exact(matcher, spec_consumed)

                            llm_steps += 1
                            spec_verify_calls += 1
                            total_draft_proposed += len(drafts)
                            total_draft_accepted += n_drafts_matched
                            mask_fallbacks += round_mask_fb

                            staged_suffix: list[int] = []
                            round_next_pending: list[int] = []
                            for idx_e, etok in enumerate(emitted):
                                last_e = idx_e == (len(emitted) - 1)
                                if etok < 0 or etok in stop_token_ids:
                                    if matcher is not None or etok < 0:
                                        hit_max_flag = (
                                            resolve_grammar_termination(
                                                matcher,
                                                emitted_len=len(answer_ids),
                                                max_tokens=eff_max_tokens,
                                                hit_eos=(etok in stop_token_ids),
                                            )
                                            != "stop"
                                        )
                                    stopped = True
                                    round_next_pending = []
                                    break
                                if len(answer_ids) >= eff_max_tokens:
                                    hit_max_flag = True
                                    stopped = True
                                    round_next_pending = []
                                    break
                                answer_ids.append(etok)
                                history_ids.append(etok)
                                staged_suffix.append(etok)
                                if (not eff_ignore_eos) and len(answer_ids) >= 16 and (len(answer_ids) % 8 == 0):
                                    if detect_catastrophic_token_loop(answer_ids, decode_fn=_decode_fn) is not None:
                                        loop_aborts += 1
                                        stopped = True
                                        round_next_pending = []
                                        break
                                if matcher is not None:
                                    vsz_re = int(getattr(getattr(gram, "ltok", None), "vocab_size", 0) or 0) or None
                                    if not consume_tokens_non_poisoning(
                                        matcher, [etok], allow_guard_fail_open=True, vocab_size=vsz_re
                                    ):
                                        hit_max_flag = (
                                            resolve_grammar_termination(
                                                matcher,
                                                emitted_len=len(answer_ids),
                                                max_tokens=eff_max_tokens,
                                                hit_eos=False,
                                                consume_ok=False,
                                            )
                                            != "stop"
                                        )
                                        stopped = True
                                        round_next_pending = []
                                        break
                                    if matcher.is_stopped():
                                        hit_max_flag = (
                                            resolve_grammar_termination(
                                                matcher,
                                                emitted_len=len(answer_ids),
                                                max_tokens=eff_max_tokens,
                                                hit_eos=False,
                                            )
                                            != "stop"
                                        )
                                        stopped = True
                                        round_next_pending = []
                                        break
                                    if last_e:
                                        if len(answer_ids) >= eff_max_tokens:
                                            hit_max_flag = True
                                            stopped = True
                                            round_next_pending = []
                                            break
                                        ff_clean: list[int] = []
                                        stopped_by_ff = False
                                        for ft in matcher.compute_ff_tokens():
                                            fti = int(ft)
                                            if fti in stop_token_ids:
                                                stopped_by_ff = True
                                                break
                                            if len(answer_ids) + len(ff_clean) >= eff_max_tokens:
                                                break
                                            ff_clean.append(fti)
                                        ff_consume_ok = True
                                        if ff_clean:
                                            if consume_tokens_non_poisoning(
                                                matcher, ff_clean, allow_guard_fail_open=True, vocab_size=vsz_re
                                            ):
                                                answer_ids.extend(ff_clean)
                                                history_ids.extend(ff_clean)
                                                staged_suffix.extend(ff_clean)
                                                ff_tokens_added += len(ff_clean)
                                            else:
                                                ff_consume_ok = False
                                                ff_clean = []
                                        if stopped_by_ff or matcher.is_stopped():
                                            hit_max_flag = (
                                                resolve_grammar_termination(
                                                    matcher,
                                                    emitted_len=len(answer_ids),
                                                    max_tokens=eff_max_tokens,
                                                    hit_eos=stopped_by_ff,
                                                    consume_ok=ff_consume_ok,
                                                )
                                                != "stop"
                                            )
                                            stopped = True
                                            round_next_pending = []
                                            break
                                        if len(answer_ids) >= eff_max_tokens:
                                            hit_max_flag = True
                                            stopped = True
                                            round_next_pending = []
                                            break
                                        round_next_pending = [etok] + ff_clean
                                    else:
                                        round_next_pending = [etok]
                                else:
                                    if len(answer_ids) >= eff_max_tokens:
                                        hit_max_flag = True
                                        stopped = True
                                        round_next_pending = []
                                        break
                                    round_next_pending = [etok]

                            if use_suffix and eff_suffix is not None and staged_suffix:
                                eff_suffix.commit_tokens(staged_suffix)

                            prev_h_for_mtp = cur_h_1d
                            cur_h_1d = acc_h[0, -1]
                            if is_suffix_route:
                                max_suffix_lq_observed = max(max_suffix_lq_observed, 1 + len(drafts))
                                if (
                                    use_native_mtp
                                    and mtp_catchup is not None
                                    and not stopped
                                    and not (mtp_breaker is not None and mtp_breaker.tripped)
                                ):
                                    committed_inputs = [last_tok] + [int(d) for d in drafts[:n_drafts_matched]]
                                    h_pairs = [prev_h_for_mtp[None, None, :]] + [
                                        acc_h[:, i : i + 1, :] for i in range(n_drafts_matched)
                                    ]
                                    mtp_catchup.enqueue_pairs(committed_inputs, h_pairs, start_pos=mtp_pos)
                                ewma_suffix_p = 0.70 * ewma_suffix_p + 0.30 * (
                                    float(n_drafts_matched) / float(max(1, len(drafts)))
                                )
                                if survival_table is not None:
                                    survival_table.update(
                                        suffix_match_len,
                                        suffix_top_share,
                                        len(drafts),
                                        n_drafts_matched,
                                    )
                                router.record_suffix(len(drafts), n_drafts_matched, eff_suffix)
                            else:
                                assert mtp_catchup is not None
                                accepted_h_list = [acc_h[:, i : i + 1, :] for i in range(n_drafts_matched)]
                                mtp_catchup.commit_after_mtp_verify(
                                    mtp_draft_base_off,
                                    drafts[:n_drafts_matched],
                                    accepted_h_list,
                                    start_pos=mtp_pos + 1,
                                    stopped=stopped,
                                )
                                if yielded_cur:
                                    suffix_yielded_to_mtp += 1
                                router.record_mtp(
                                    len(drafts),
                                    n_drafts_matched,
                                    observe_breaker=False,
                                    k_cfg=(draft_k if draft_k >= 1 else None),
                                )
                                if mtp_breaker is not None and use_native_mtp:
                                    tripped = mtp_breaker.observe(
                                        len(drafts),
                                        n_drafts_matched,
                                        allow_trip=bool(not stopped and len(answer_ids) < eff_max_tokens),
                                    )
                                    if tripped:
                                        use_native_mtp = False
                                        if use_suffix:
                                            eff_suffix_min_match_len = 2
                                        else:
                                            use_spec = False

                            mtp_pos += 1 + n_drafts_matched
                            pending_tokens = round_next_pending
                            continue

                # Standard K=0 or multi-token FF step (holding exact_gdn_order=True)
                k0_span = list(pending_tokens)
                k_span = len(k0_span)
                prev_h_k0 = cur_h_1d
                all_h_k0: mx.array | None = None
                if k_span == 1:
                    sh = model.forward_hidden(
                        mx.array([k0_span], dtype=mx.int32),
                        cache,
                        exact_order=True,
                    )
                    llm_steps += 1
                    all_h_k0 = sh
                    last_h = sh[:, -1:, :]
                elif use_native_mtp and mtp_catchup is not None:
                    parts_h: list[mx.array] = []
                    with exact_verify_context(True):
                        for pos_sp in range(0, k_span, 8):
                            chunk = k0_span[pos_sp : pos_sp + 8]
                            ch_h = model.forward_hidden(
                                mx.array([chunk], dtype=mx.int32),
                                cache,
                                exact_order=True,
                            )
                            llm_steps += 1
                            parts_h.append(ch_h)
                    all_h_k0 = parts_h[0] if len(parts_h) == 1 else mx.concatenate(parts_h, axis=1)
                    last_h = all_h_k0[:, -1:, :]
                else:
                    with exact_verify_context(True):
                        for pos_sp in range(0, k_span, 8):
                            chunk = k0_span[pos_sp : pos_sp + 8]
                            k_c = len(chunk)
                            chunk_arr = mx.array([chunk], dtype=mx.int32)
                            if fh_has_keep_from_col and (allow_ff_jump or k_c > 1):
                                sh = model.forward_hidden(
                                    chunk_arr,
                                    cache,
                                    exact_order=True,
                                    keep_from_col=k_c - 1,
                                )
                            else:
                                sh = model.forward_hidden(chunk_arr, cache, exact_order=True)
                            llm_steps += 1
                            last_h = sh[:, -1:, :]

                h_2d = last_h[:, 0, :]
                cur_h_1d = h_2d[0]
                if (
                    use_native_mtp
                    and mtp_catchup is not None
                    and all_h_k0 is not None
                    and not (mtp_breaker is not None and mtp_breaker.tripped)
                ):
                    h_pairs = [prev_h_k0[None, None, :]] + [
                        all_h_k0[:, j - 1 : j, :] for j in range(1, k_span)
                    ]
                    mtp_catchup.enqueue_pairs(k0_span, h_pairs, start_pos=mtp_pos)
                mtp_pos += k_span

                tids_step, _, step_fb = select_tokens_fn(
                    h_2d,
                    [0],
                    1,
                    matchers=[matcher],
                    grammars=[gram],
                    recent_tokens_by_row=[answer_ids],
                    rngs=[None],
                    temperature=0.0,
                    top_p=1.0,
                    repeat_penalty=True,
                    collect_telemetry=False,
                )
                mask_fallbacks += int(step_fb)
                _consume_single_tok(int(tids_step[0]))
    finally:
        if use_suffix and eff_suffix is not None and not preserve_session:
            eff_suffix.reset_session()

    fin_kw: dict[str, Any] = {}
    if eff_ignore_eos and _fn_accepts_kwarg(finalize_item_fn, "ignore_eos"):
        fin_kw["ignore_eos"] = True
    item = finalize_item_fn(
        prompt_tokens=len(state.prompt_ids),
        answer_ids=answer_ids,
        reasoning_text=None,
        hit_max_tokens=hit_max_flag,
        schema_obj=state.schema_obj,
        telemetry=None,
        **fin_kw,
    )
    return item, {
        "llm_steps": llm_steps,
        "ff_tokens": ff_tokens_added,
        "mask_fallbacks": mask_fallbacks,
        "loop_aborts": loop_aborts,
        "used_mtp": used_mtp_flag,
        "used_suffix": used_suffix_flag,
        "spec_verify_calls": spec_verify_calls,
        "total_draft_proposed": total_draft_proposed,
        "total_draft_accepted": total_draft_accepted,
        "suffix_rounds": int(router.suffix_verify_calls),
        "mtp_rounds": int(router.mtp_verify_calls),
        "max_suffix_lq_observed": int(max_suffix_lq_observed),
        "suffix_yielded_to_mtp": int(suffix_yielded_to_mtp),
        "suffix_survival_state_bytes": (
            int(survival_table.state_bytes()) if survival_table is not None else 0
        ),
    }


def run_qwen3_decode_rolling(
    model: FastQwen3Model,
    tokenizer: Any,
    encoded_prompts: Sequence[Sequence[int]],
    grammars: Sequence[GrammarHelper | None],
    schema_objs: Sequence[dict[str, Any] | None],
    finalize_item_fn: Callable[..., Any],
    select_tokens_fn: Callable[..., tuple[dict[int, int], dict[int, dict[str, float] | None], int]],
    B_slots: int = 16,
    Cap: int | None = None,
    max_tokens: int = 512,
    temperature: float = 0.0,
    top_p: float = 1.0,
    slot_seeds: Sequence[int | None] | None = None,
    gdn_state_mode: str = "auto",
    collect_telemetry: bool = False,
    prefill_chunk_size: int = 512,
    prefix_restore_fn: Callable[..., int] | None = None,
    admit_token_budget: int | None = 4096,
    shared_prefix_cache: Sequence[DeltaSlotCache | GrowingKVCache] | None = None,
    refill_min: int | None = None,
    tail_ff_max_b: int = 2,
    b1_handoff_fn: Callable[..., Any] | None = None,
    mtp_drafter: Any | None = None,
    suffix_drafter: Any | None = None,
    b1_mtp_handoff: bool = True,
    ignore_eos: bool = False,
    use_placement_sparse: bool | Literal["auto"] = False,
    sparse_kv_budget_bytes: int | None = None,
    wired_limit_bytes: int | None = None,
    deterministic: bool = False,
    ff_coalesce_max_tokens: int | None = None,
    ff_coalesce_token_budget: int | None = None,
) -> tuple[list[Any], dict[str, Any]]:
    """Continuous-batching rolling slot decoder with length-sorted admission, FF coalescing, tail FF drain, and B=1 straggler handoff."""
    eff_det = bool(deterministic) or bool(getattr(model, "_deterministic_dispatch", False))
    if eff_det:
        suffix_drafter = None
    use_placement_sparse = validate_use_placement_sparse(use_placement_sparse)
    eff_ff_coalesce_max = _resolve_rolling_ff_coalesce_max(ff_coalesce_max_tokens)
    # Validate ff_coalesce_token_budget / env eagerly before early returns.
    _resolve_rolling_ff_coalesce_budget(ff_coalesce_token_budget, eff_b_slots=max(1, int(B_slots)))
    if gdn_state_mode is None or str(gdn_state_mode).strip().lower() in ("", "auto"):
        norm_gdn_mode = "auto"
    else:
        norm_gdn_mode = normalize_gdn_state_mode(str(gdn_state_mode))
    gdn_state_mode = norm_gdn_mode
    n_docs = len(encoded_prompts)
    if n_docs == 0:
        return [], {
            "b_slots": 0,
            "cap": 0,
            "gdn_state_mode": gdn_state_mode,
            "prefill_sec": 0.0,
            "decode_sec": 0.0,
            "llm_steps": 0,
            "refills": 0,
            "ff_tokens": 0,
            "mask_fallbacks": 0,
            "loop_aborts": 0,
            "b1_handoffs": 0,
            "b1_mtp_handoffs": 0,
            "b1_suffix_handoffs": 0,
            "tail_drains": 0,
            "tail_drained_tokens": 0,
            "ff_coalesced_steps": 0,
            "ff_coalesced_tokens": 0,
            "spec_verify_calls": 0,
            "total_draft_proposed": 0,
            "total_draft_accepted": 0,
            "suffix_rounds": 0,
            "mtp_rounds": 0,
            "max_suffix_lq_observed": 0,
            "suffix_yielded_to_mtp": 0,
            "suffix_survival_state_bytes": 0,
        }
    if len(grammars) != n_docs or len(schema_objs) != n_docs:
        raise ValueError(
            f"Mismatched lengths: prompts={n_docs}, grammars={len(grammars)}, schema_objs={len(schema_objs)}"
        )

    stop_token_ids: frozenset[int] = frozenset(int(t) for t in tokenizer.stop_token_ids)
    eff_max_tokens = max(0, int(max_tokens))
    doc_ignore_eos: list[bool] = [
        bool(ignore_eos and grammars[d] is None and schema_objs[d] is None) for d in range(n_docs)
    ]
    fin_accepts_ignore_eos = bool(any(doc_ignore_eos) and _fn_accepts_kwarg(finalize_item_fn, "ignore_eos"))

    results: list[Any | None] = [None] * n_docs
    matchers: list[Any | None] = [None] * n_docs
    prefill_ids_by_doc: list[list[int]] = [[] for _ in range(n_docs)]
    ans_ids: list[list[int]] = [[] for _ in range(n_docs)]
    tels: list[list[dict[str, float]] | None] = [
        ([] if collect_telemetry else None) for _ in range(n_docs)
    ]
    hit_max: list[bool] = [False] * n_docs
    rngs: list[np.random.Generator | None] = [
        np.random.default_rng(int(slot_seeds[i]))
        if (slot_seeds is not None and slot_seeds[i] is not None)
        else (np.random.default_rng(i) if eff_det else None)
        for i in range(n_docs)
    ]

    ff_tokens_count = 0
    pending: list[int] = []
    for d in range(n_docs):
        if eff_max_tokens <= 0:
            g_d = grammars[d]
            if g_d is None:
                hm_zero = False
            else:
                up_zero = [
                    int(t)
                    for t in (getattr(g_d, "upfront_ff", None) or ())
                    if int(t) not in stop_token_ids
                ]
                if up_zero:
                    hm_zero = True
                else:
                    try:
                        m0 = g_d.new_matcher(consume_upfront=False)
                    except TypeError:
                        m0 = g_d.new_matcher()
                    hm_zero = not grammar_is_clean_stop(m0)
            results[d] = finalize_item_fn(
                prompt_tokens=len(encoded_prompts[d]),
                answer_ids=[],
                reasoning_text=None,
                hit_max_tokens=hm_zero,
                schema_obj=schema_objs[d],
                telemetry=tels[d],
            )
            continue
        m_d, pf_d, ans_d, done_d, hm_d = _fold_upfront_ff(
            encoded_prompts[d], grammars[d], stop_token_ids, eff_max_tokens
        )
        matchers[d] = m_d
        prefill_ids_by_doc[d] = pf_d
        ans_ids[d] = ans_d
        hit_max[d] = hm_d
        ff_tokens_count += len(ans_d)
        if done_d:
            results[d] = finalize_item_fn(
                prompt_tokens=len(encoded_prompts[d]),
                answer_ids=ans_d,
                reasoning_text=None,
                hit_max_tokens=hm_d,
                schema_obj=schema_objs[d],
                telemetry=tels[d],
            )
        else:
            pending.append(d)

    if not pending:
        return [r for r in results if r is not None], {
            "b_slots": 0,
            "cap": 0,
            "gdn_state_mode": gdn_state_mode,
            "prefill_sec": 0.0,
            "decode_sec": 0.0,
            "llm_steps": 0,
            "refills": 0,
            "ff_tokens": ff_tokens_count,
            "mask_fallbacks": 0,
            "loop_aborts": 0,
            "b1_handoffs": 0,
            "b1_mtp_handoffs": 0,
            "b1_suffix_handoffs": 0,
            "tail_drains": 0,
            "tail_drained_tokens": 0,
            "ff_coalesced_steps": 0,
            "ff_coalesced_tokens": 0,
            "spec_verify_calls": 0,
            "total_draft_proposed": 0,
            "total_draft_accepted": 0,
            "suffix_rounds": 0,
            "mtp_rounds": 0,
            "max_suffix_lq_observed": 0,
            "suffix_yielded_to_mtp": 0,
            "suffix_survival_state_bytes": 0,
        }

    # Sort pending admission queue by input length (longest first for tight cohorts and bounded tail).
    pending.sort(key=lambda d: (-len(prefill_ids_by_doc[d]), d))

    max_pf = max(len(prefill_ids_by_doc[d]) for d in pending)
    eff_cap = max(128, max_pf + eff_max_tokens + 16) if Cap is None else int(Cap)
    if max_pf > eff_cap:
        raise ValueError(f"Max prefill length {max_pf} exceeds Cap={eff_cap}")

    eff_b_slots = max(1, min(int(B_slots), len(pending)))
    rolling_cache = RollingHybridCache(
        model,
        b_slots=eff_b_slots,
        cap=eff_cap,
        gdn_state_mode=gdn_state_mode,
        shared_prefix_cache=shared_prefix_cache,
        use_placement_sparse=use_placement_sparse,
        sparse_kv_budget_bytes=sparse_kv_budget_bytes,
        wired_limit_bytes=wired_limit_bytes,
    )
    sparse_kv_snapshot: dict[str, Any] | None = None

    slot_doc: list[int] = [-1] * eff_b_slots
    slot_queue: list[list[int]] = [[] for _ in range(eff_b_slots)]
    free_slots: list[int] = list(range(eff_b_slots))

    prefill_sec = 0.0
    decode_sec = 0.0
    llm_steps = 0
    refills = 0
    admit_cohorts = 0
    mask_fallbacks = 0
    loop_aborts = 0
    b1_handoffs = 0
    b1_mtp_handoffs = 0
    b1_suffix_handoffs = 0
    tail_drains = 0
    tail_drained_tokens = 0
    ff_coalesced_steps = 0
    ff_coalesced_tokens = 0
    spec_verify_calls = 0
    total_draft_proposed = 0
    total_draft_accepted = 0
    suffix_rounds = 0
    mtp_rounds = 0
    max_suffix_lq_observed = 0
    suffix_yielded_to_mtp = 0
    suffix_survival_state_bytes = 0
    eff_tail_ff_max_b = max(0, int(tail_ff_max_b))
    eff_ff_coalesce_budget = _resolve_rolling_ff_coalesce_budget(
        ff_coalesce_token_budget, eff_b_slots=eff_b_slots
    )
    max_ff_drain_chunk = 8
    is_moe_model = bool(getattr(getattr(model, "cfg", None), "is_moe", False))

    def _decode_fn(ids: Sequence[int]) -> str:
        return str(tokenizer.decode(list(ids), skip_special_tokens=False))

    def _finish_slot(slot_id: int, *, hit_max_flag: bool) -> None:
        d = slot_doc[slot_id]
        fin_kw: dict[str, Any] = {"ignore_eos": True} if (fin_accepts_ignore_eos and doc_ignore_eos[d]) else {}
        results[d] = finalize_item_fn(
            prompt_tokens=len(encoded_prompts[d]),
            answer_ids=ans_ids[d],
            reasoning_text=None,
            hit_max_tokens=hit_max_flag,
            schema_obj=schema_objs[d],
            telemetry=tels[d],
            **fin_kw,
        )
        slot_doc[slot_id] = -1
        slot_queue[slot_id].clear()
        if rolling_cache.is_placement_sparse:
            rolling_cache.reset_slots([slot_id])
        free_slots.append(slot_id)

    def _consume_picked_token(slot_id: int, tid: int, tel: dict[str, float] | None) -> None:
        nonlocal ff_tokens_count, loop_aborts
        d = slot_doc[slot_id]
        m = matchers[d]
        ig_d = doc_ignore_eos[d]
        if tel is not None and tels[d] is not None:
            tels[d].append(tel)  # type: ignore[union-attr]
        if (not ig_d) and tid in stop_token_ids:
            hm_eos = (
                resolve_grammar_termination(
                    m,
                    emitted_len=len(ans_ids[d]),
                    max_tokens=eff_max_tokens,
                    hit_eos=True,
                )
                != "stop"
                if m is not None
                else False
            )
            _finish_slot(slot_id, hit_max_flag=hm_eos)
            return

        ans_ids[d].append(tid)
        if (not ig_d) and len(ans_ids[d]) >= 16 and (len(ans_ids[d]) % 8 == 0):
            if detect_catastrophic_token_loop(ans_ids[d], decode_fn=_decode_fn) is not None:
                loop_aborts += 1
                _finish_slot(slot_id, hit_max_flag=False)
                return

        if m is not None:
            vsz_sl = int(getattr(getattr(grammars[d], "ltok", None), "vocab_size", 0) or 0) or None
            if not consume_tokens_non_poisoning(
                m, [tid], allow_guard_fail_open=True, vocab_size=vsz_sl
            ):
                hm = (
                    resolve_grammar_termination(
                        m,
                        emitted_len=len(ans_ids[d]),
                        max_tokens=eff_max_tokens,
                        hit_eos=False,
                        consume_ok=False,
                    )
                    != "stop"
                )
                _finish_slot(slot_id, hit_max_flag=hm)
                return
            if m.is_stopped():
                hm = (
                    resolve_grammar_termination(
                        m,
                        emitted_len=len(ans_ids[d]),
                        max_tokens=eff_max_tokens,
                        hit_eos=False,
                    )
                    != "stop"
                )
                _finish_slot(slot_id, hit_max_flag=hm)
                return
            if len(ans_ids[d]) >= eff_max_tokens:
                _finish_slot(slot_id, hit_max_flag=True)
                return
            ff_clean: list[int] = []
            stopped_by_ff = False
            for ft in m.compute_ff_tokens():
                fti = int(ft)
                if fti in stop_token_ids:
                    stopped_by_ff = True
                    break
                if len(ans_ids[d]) + len(ff_clean) >= eff_max_tokens:
                    break
                ff_clean.append(fti)
            ff_consume_ok = True
            if ff_clean:
                if consume_tokens_non_poisoning(
                    m, ff_clean, allow_guard_fail_open=True, vocab_size=vsz_sl
                ):
                    ans_ids[d].extend(ff_clean)
                    ff_tokens_count += len(ff_clean)
                else:
                    ff_consume_ok = False
                    ff_clean = []
            if stopped_by_ff or m.is_stopped():
                hm = (
                    resolve_grammar_termination(
                        m,
                        emitted_len=len(ans_ids[d]),
                        max_tokens=eff_max_tokens,
                        hit_eos=stopped_by_ff,
                        consume_ok=ff_consume_ok,
                    )
                    != "stop"
                )
                _finish_slot(slot_id, hit_max_flag=hm)
                return
            if len(ans_ids[d]) >= eff_max_tokens:
                _finish_slot(slot_id, hit_max_flag=True)
                return
            slot_queue[slot_id] = [tid] + ff_clean
            return

        if len(ans_ids[d]) >= eff_max_tokens:
            _finish_slot(slot_id, hit_max_flag=True)
            return
        slot_queue[slot_id] = [tid]

    def _admit_docs(doc_ids: list[int], target_slots: list[int]) -> None:
        nonlocal prefill_sec, decode_sec, llm_steps, mask_fallbacks, admit_cohorts
        tp0 = time.perf_counter()
        starts: list[int] | None = None
        if prefix_restore_fn is not None:
            starts = []
            accepts_doc_idx = bool(getattr(prefix_restore_fn, "_accepts_doc_idx", False))
            for d_i, s_i in zip(doc_ids, target_slots):
                if accepts_doc_idx:
                    st = int(prefix_restore_fn(prefill_ids_by_doc[d_i], rolling_cache, s_i, doc_idx=d_i))
                else:
                    st = int(prefix_restore_fn(prefill_ids_by_doc[d_i], rolling_cache, s_i))
                if st >= len(prefill_ids_by_doc[d_i]):
                    st = max(0, len(prefill_ids_by_doc[d_i]) - 1)
                starts.append(st)

        for d_i, s_i in zip(doc_ids, target_slots):
            slot_doc[s_i] = d_i
            slot_queue[s_i].clear()

        # Admit in micro-cohorts of <= `admit_token_budget` live prompt tokens: per-token prefill cost is flat
        # from 512 to 8,192 live tokens on 4B (M5), while GDN prefill transients grow ~0.37 MB per live token,
        # so one all-slots cohort at B=64 ran out of GPU memory. `None` keeps the single-cohort behaviour.
        groups: list[list[int]] = []
        if admit_token_budget is None or len(doc_ids) <= 1:
            groups = [list(range(len(doc_ids)))]
        else:
            cur: list[int] = []
            cur_tok = 0
            for r, d_i in enumerate(doc_ids):
                n_tok = len(prefill_ids_by_doc[d_i]) - (starts[r] if starts is not None else 0)
                if cur and cur_tok + n_tok > int(admit_token_budget):
                    groups.append(cur)
                    cur, cur_tok = [], 0
                cur.append(r)
                cur_tok += n_tok
            if cur:
                groups.append(cur)
        h_parts: list[mx.array] = []
        for g in groups:
            h_parts.append(
                rolling_cache.prefill_slots(
                    [target_slots[r] for r in g],
                    [prefill_ids_by_doc[doc_ids[r]] for r in g],
                    start_positions=([starts[r] for r in g] if starts is not None else None),
                    prefill_chunk_size=prefill_chunk_size,
                )
            )
        h_admit = h_parts[0] if len(h_parts) == 1 else mx.concatenate(h_parts, axis=0)
        admit_cohorts += len(groups)
        prefill_sec += time.perf_counter() - tp0
        llm_steps += 1

        td0 = time.perf_counter()
        k_adm = len(target_slots)
        tids, tels_adm, fb = select_tokens_fn(
            h_admit,
            list(range(k_adm)),
            k_adm,
            matchers=[matchers[d_i] for d_i in doc_ids],
            grammars=[grammars[d_i] for d_i in doc_ids],
            recent_tokens_by_row=[ans_ids[d_i] for d_i in doc_ids],
            rngs=[rngs[d_i] for d_i in doc_ids],
            temperature=float(temperature),
            top_p=float(top_p),
            repeat_penalty=True,
            collect_telemetry=collect_telemetry,
        )
        mask_fallbacks += int(fb)
        for r, s_i in enumerate(target_slots):
            _consume_picked_token(s_i, int(tids[r]), tels_adm[r])
        decode_sec += time.perf_counter() - td0

    # Initial wave fill + rolling decode loop guarded by try/finally so sparse pools never leak.
    try:
        init_k = min(len(free_slots), len(pending))
        init_docs = pending[:init_k]
        del pending[:init_k]
        init_slots = free_slots[:init_k]
        del free_slots[:init_k]
        _admit_docs(init_docs, init_slots)

        has_async_eval = callable(getattr(mx, "async_eval", None))
        eff_refill_min = (
            max(1, eff_b_slots // 4)
            if refill_min is None
            else max(1, min(eff_b_slots, int(refill_min)))
        )

        while True:
            active_slots = [s for s in range(eff_b_slots) if slot_doc[s] >= 0]
            if pending and free_slots:
                if (
                    not active_slots
                    or len(free_slots) >= eff_refill_min
                    or len(pending) <= len(free_slots)
                ):
                    k_refill = min(len(free_slots), len(pending))
                    r_docs = pending[:k_refill]
                    del pending[:k_refill]
                    r_slots = free_slots[:k_refill]
                    del free_slots[:k_refill]
                    _admit_docs(r_docs, r_slots)
                    refills += 1
                    active_slots = [s for s in range(eff_b_slots) if slot_doc[s] >= 0]

            if not active_slots:
                if not pending:
                    break
                continue

            b1_handoff_base = bool(
                b1_mtp_handoff
                and not pending
                and len(active_slots) == 1
                and float(temperature) <= 0.0
                and not collect_telemetry
                and (
                    b1_handoff_fn is not None
                    or ((not is_moe_model) and (mtp_drafter is not None or suffix_drafter is not None))
                )
            )
            b1_handoff_eligible = False
            if b1_handoff_base:
                s_chk = active_slots[0]
                d_chk = slot_doc[s_chk]
                m_chk = matchers[d_chk]
                b1_handoff_eligible = bool(
                    (eff_max_tokens - len(ans_ids[d_chk])) > 1
                    and (
                        b1_handoff_fn is not None
                        or m_chk is None
                        or supports_zero_clone_rollback(m_chk)
                        or supports_deep_copy(m_chk)
                    )
                )
            # Tail forced-token chunk drain (`tail_ff_max_b=2`):
            # When steady-state FF coalescing (`eff_ff_coalesce_max > 1`) is active, single-sweep
            # `forward_hidden_rolling_varlen` consumes `[tid] + mid_ff` and samples in one pass
            # (strictly fewer steps than pre-draining and leaving 1 token behind), so only run the
            # legacy pre-drain when coalescing is disabled (`eff_ff_coalesce_max <= 1`) or to drain
            # a sole slot down to 1 pending token right before `b1_mtp_handoff`.
            if (
                not pending
                and eff_tail_ff_max_b > 0
                and 0 < len(active_slots) <= eff_tail_ff_max_b
                and (eff_ff_coalesce_max <= 1 or b1_handoff_eligible)
            ):
                while True:
                    drain_slots = [s for s in active_slots if len(slot_queue[s]) >= 3]
                    if not drain_slots:
                        break
                    td_drain0 = time.perf_counter()
                    k_drain = min(
                        max_ff_drain_chunk,
                        *(len(slot_queue[s]) - 1 for s in drain_slots),
                    )
                    drain_toks: list[list[int]] = []
                    drain_pos: list[int] = []
                    drain_valid: list[int] = []
                    drain_max_v = 0
                    for s in drain_slots:
                        chunk = slot_queue[s][:k_drain]
                        del slot_queue[s][:k_drain]
                        pos_s = rolling_cache.slot_pos[s]
                        vlen_s = rolling_cache.slot_valid_len[s] + k_drain
                        if vlen_s > eff_cap:
                            raise ValueError(f"Slot {s} decode length {vlen_s} exceeds Cap={eff_cap}")
                        drain_toks.append(chunk)
                        drain_pos.append(pos_s)
                        drain_valid.append(vlen_s)
                        rolling_cache.slot_pos[s] = pos_s + k_drain
                        rolling_cache.slot_valid_len[s] = vlen_s
                        if vlen_s > drain_max_v:
                            drain_max_v = vlen_s
                    drain_ctx = (
                        exact_verify_context(True)
                        if (float(temperature) <= 0.0 and len(drain_slots) == 1 and not is_moe_model)
                        else None
                    )
                    if drain_ctx is not None:
                        with drain_ctx:
                            sh_drain = forward_hidden_rolling(
                                model,
                                rolling_cache,
                                mx.array(drain_toks, dtype=mx.int32),
                                drain_slots,
                                drain_pos,
                                drain_valid,
                                max_valid=drain_max_v,
                                exact_order=True,
                            )
                    else:
                        sh_drain = forward_hidden_rolling(
                            model,
                            rolling_cache,
                            mx.array(drain_toks, dtype=mx.int32),
                            drain_slots,
                            drain_pos,
                            drain_valid,
                            max_valid=drain_max_v,
                            exact_order=(True if float(temperature) <= 0.0 else None),
                        )
                    llm_steps += 1
                    tail_drains += 1
                    tail_drained_tokens += k_drain * len(drain_slots)
                    rolling_cache.cur_h[mx.array(drain_slots, dtype=mx.int32)] = sh_drain[:, -1, :].astype(
                        rolling_cache.cur_h.dtype
                    )
                    if has_async_eval:
                        mx.async_eval(*rolling_cache.state_arrays(), rolling_cache.cur_h)  # guard: allow-eval
                    else:
                        mx.eval(*rolling_cache.state_arrays(), rolling_cache.cur_h)  # guard: allow-eval
                    decode_sec += time.perf_counter() - td_drain0

            # Sole-slot B=1 straggler handoff (`fs-p75t` Part A, mirroring `fast-qwen4/rolling.py:1717-1757`).
            if b1_handoff_eligible:
                s_sole = active_slots[0]
                d_sole = slot_doc[s_sole]
                rem_sole = eff_max_tokens - len(ans_ids[d_sole])
                m_sole = matchers[d_sole]
                m_rollback_ok = bool(
                    b1_handoff_fn is not None
                    or m_sole is None
                    or supports_zero_clone_rollback(m_sole)
                    or supports_deep_copy(m_sole)
                )
                if rem_sole > 1 and len(slot_queue[s_sole]) == 1 and m_rollback_ok:
                    td_h0 = time.perf_counter()
                    b1_cache = rolling_cache.extract_b1_cache(s_sole, b1_cap=eff_cap)
                    cur_h_b1 = mx.contiguous(rolling_cache.cur_h[s_sole])
                    b1_arrs = _collect_b1_cache_arrays(b1_cache)
                    mx.eval(cur_h_b1, *b1_arrs)  # guard: allow-eval
                    # Release the multi-slot rolling banks before B=1 speculative continuation (0 extra peak RAM).
                    if rolling_cache.is_placement_sparse:
                        sparse_kv_snapshot = rolling_cache.sparse_kv_stats()
                    rolling_cache.close()
                    rolling_cache.layer_caches.clear()
                    handoff_state = Qwen3B1HandoffState(
                        doc_index=d_sole,
                        slot_id=s_sole,
                        cache=b1_cache,
                        cur_h_1d=cur_h_b1,
                        prompt_ids=list(encoded_prompts[d_sole]),
                        prefill_ids=list(prefill_ids_by_doc[d_sole]),
                        answer_ids=list(ans_ids[d_sole]),
                        pending_token=int(slot_queue[s_sole][0]),
                        remaining_tokens=rem_sole,
                        max_tokens=eff_max_tokens,
                        position=int(rolling_cache.slot_pos[s_sole]),
                        grammar=grammars[d_sole],
                        matcher=m_sole,
                        schema_obj=schema_objs[d_sole],
                        mtp_drafter=mtp_drafter,
                        suffix_drafter=suffix_drafter,
                    )
                    slot_doc[s_sole] = -1
                    slot_queue[s_sole].clear()
                    free_slots.append(s_sole)

                    if b1_handoff_fn is not None:
                        ho_res = b1_handoff_fn(handoff_state)
                    else:
                        ho_res = continue_qwen3_b1_from_rolling(
                            model,
                            tokenizer,
                            handoff_state,
                            finalize_item_fn,
                            select_tokens_fn,
                            mtp_drafter=mtp_drafter,
                            suffix_drafter=suffix_drafter,
                            ignore_eos=doc_ignore_eos[d_sole],
                            deterministic=eff_det,
                        )

                    if isinstance(ho_res, tuple) and len(ho_res) == 2 and isinstance(ho_res[1], dict):
                        ho_item, ho_meta = ho_res
                    else:
                        ho_item = ho_res
                        ho_meta = {
                            "used_mtp": bool(mtp_drafter is not None),
                            "used_suffix": bool(suffix_drafter is not None),
                        }

                    results[d_sole] = ho_item
                    b1_handoffs += 1
                    if ho_meta.get("used_mtp"):
                        b1_mtp_handoffs += 1
                    if ho_meta.get("used_suffix"):
                        b1_suffix_handoffs += 1
                    llm_steps += int(ho_meta.get("llm_steps", 0) or 0)
                    ff_tokens_count += int(ho_meta.get("ff_tokens", 0) or 0)
                    mask_fallbacks += int(ho_meta.get("mask_fallbacks", 0) or 0)
                    loop_aborts += int(ho_meta.get("loop_aborts", 0) or 0)
                    spec_verify_calls += int(ho_meta.get("spec_verify_calls", 0) or 0)
                    total_draft_proposed += int(ho_meta.get("total_draft_proposed", 0) or 0)
                    total_draft_accepted += int(ho_meta.get("total_draft_accepted", 0) or 0)
                    suffix_rounds += int(ho_meta.get("suffix_rounds", 0) or 0)
                    mtp_rounds += int(ho_meta.get("mtp_rounds", 0) or 0)
                    max_suffix_lq_observed = max(
                        max_suffix_lq_observed,
                        int(ho_meta.get("max_suffix_lq_observed", 0) or 0),
                    )
                    suffix_yielded_to_mtp += int(ho_meta.get("suffix_yielded_to_mtp", 0) or 0)
                    suffix_survival_state_bytes = max(
                        suffix_survival_state_bytes,
                        int(ho_meta.get("suffix_survival_state_bytes", 0) or 0),
                    )
                    decode_sec += time.perf_counter() - td_h0
                    break

            td0 = time.perf_counter()
            b1_exact_step = bool(
                len(active_slots) == 1 and float(temperature) <= 0.0 and not is_moe_model
            )
            step_ff_cap = min(eff_ff_coalesce_max, 16) if b1_exact_step else eff_ff_coalesce_max
            step_lens: list[int] = []
            max_step_len = 1
            for s in active_slots:
                rem_cap = eff_cap - rolling_cache.slot_valid_len[s]
                if rem_cap < 1:
                    raise ValueError(
                        f"Slot {s} decode length {rolling_cache.slot_valid_len[s] + 1} exceeds Cap={eff_cap}"
                    )
                q_len = len(slot_queue[s])
                if q_len < 1:
                    raise RuntimeError(f"Active slot {s} has empty slot_queue")
                take_r = min(q_len, step_ff_cap, rem_cap)
                step_lens.append(take_r)
                if take_r > max_step_len:
                    max_step_len = take_r

            if max_step_len > 1:
                tot_tok = sum(step_lens)
                if tot_tok > eff_ff_coalesce_budget:
                    b_act_cur = len(step_lens)
                    while tot_tok > eff_ff_coalesce_budget:
                        best_r = -1
                        best_l = 1
                        for r_i in range(b_act_cur):
                            if step_lens[r_i] > best_l:
                                best_l = step_lens[r_i]
                                best_r = r_i
                        if best_r < 0:
                            break
                        step_lens[best_r] -= 1
                        tot_tok -= 1
                    max_step_len = max(step_lens)

            step_pos: list[int] = []
            need_rows: list[int] = []
            max_v = 0
            if max_step_len == 1:
                step_toks: list[int] = []
                step_valid: list[int] = []
                for r, s in enumerate(active_slots):
                    tok = slot_queue[s].pop(0)
                    pos_s = rolling_cache.slot_pos[s]
                    vlen_s = rolling_cache.slot_valid_len[s] + 1
                    step_toks.append(tok)
                    step_pos.append(pos_s)
                    step_valid.append(vlen_s)
                    rolling_cache.slot_pos[s] = pos_s + 1
                    rolling_cache.slot_valid_len[s] = vlen_s
                    if vlen_s > max_v:
                        max_v = vlen_s
                    if not slot_queue[s]:
                        need_rows.append(r)

                sh = forward_hidden_rolling(
                    model,
                    rolling_cache,
                    mx.array(step_toks, dtype=mx.int32)[:, None],
                    active_slots,
                    step_pos,
                    step_valid,
                    max_valid=max_v,
                )
                llm_steps += 1
                h_2d = sh[:, 0, :]
            else:
                flat_toks: list[int] = []
                for r, s in enumerate(active_slots):
                    lr = step_lens[r]
                    chunk_toks = slot_queue[s][:lr]
                    del slot_queue[s][:lr]
                    pos_s = rolling_cache.slot_pos[s]
                    vlen_s = rolling_cache.slot_valid_len[s] + lr
                    flat_toks.extend(chunk_toks)
                    step_pos.append(pos_s)
                    rolling_cache.slot_pos[s] = pos_s + lr
                    rolling_cache.slot_valid_len[s] = vlen_s
                    if vlen_s > max_v:
                        max_v = vlen_s
                    if not slot_queue[s]:
                        need_rows.append(r)

                if b1_exact_step:
                    with exact_verify_context(True):
                        h_2d = forward_hidden_rolling_varlen(
                            model,
                            rolling_cache,
                            flat_toks,
                            active_slots,
                            step_lens,
                            step_pos,
                            max_valid=max_v,
                            exact_order=True,
                        )
                else:
                    h_2d = forward_hidden_rolling_varlen(
                        model,
                        rolling_cache,
                        flat_toks,
                        active_slots,
                        step_lens,
                        step_pos,
                        max_valid=max_v,
                    )
                llm_steps += 1
                ff_coalesced_steps += 1
                ff_coalesced_tokens += len(flat_toks) - len(active_slots)

            rolling_cache.cur_h[mx.array(active_slots, dtype=mx.int32)] = h_2d.astype(rolling_cache.cur_h.dtype)

            if has_async_eval:
                mx.async_eval(*rolling_cache.state_arrays())  # guard: allow-eval

            tids_step, tels_step, step_fb = select_tokens_fn(
                h_2d,
                need_rows,
                len(active_slots),
                matchers=[matchers[slot_doc[s]] for s in active_slots],
                grammars=[grammars[slot_doc[s]] for s in active_slots],
                recent_tokens_by_row=[ans_ids[slot_doc[s]] for s in active_slots],
                rngs=[rngs[slot_doc[s]] for s in active_slots],
                temperature=float(temperature),
                top_p=float(top_p),
                repeat_penalty=True,
                collect_telemetry=collect_telemetry,
            )
            if not has_async_eval:
                mx.eval(*rolling_cache.state_arrays())  # guard: allow-eval

            mask_fallbacks += int(step_fb)
            for r in need_rows:
                _consume_picked_token(active_slots[r], int(tids_step[r]), tels_step[r])
            decode_sec += time.perf_counter() - td0

        if rolling_cache.is_placement_sparse and sparse_kv_snapshot is None:
            sparse_kv_snapshot = rolling_cache.sparse_kv_stats()
    finally:
        rolling_cache.close()

    final_items = [r for r in results if r is not None]
    stats: dict[str, Any] = {
        "b_slots": eff_b_slots,
        "cap": eff_cap,
        "gdn_state_mode": rolling_cache.gdn_state_mode,
        "prefill_sec": round(prefill_sec, 4),
        "decode_sec": round(decode_sec, 4),
        "llm_steps": llm_steps,
        "refills": refills,
        "refill_min": eff_refill_min,
        "admit_cohorts": admit_cohorts,
        "admit_token_budget": admit_token_budget,
        "ff_tokens": ff_tokens_count,
        "mask_fallbacks": mask_fallbacks,
        "loop_aborts": loop_aborts,
        "b1_handoffs": b1_handoffs,
        "b1_mtp_handoffs": b1_mtp_handoffs,
        "b1_suffix_handoffs": b1_suffix_handoffs,
        "tail_drains": tail_drains,
        "tail_drained_tokens": tail_drained_tokens,
        "ff_coalesced_steps": ff_coalesced_steps,
        "ff_coalesced_tokens": ff_coalesced_tokens,
        "spec_verify_calls": spec_verify_calls,
        "total_draft_proposed": total_draft_proposed,
        "total_draft_accepted": total_draft_accepted,
        "suffix_rounds": suffix_rounds,
        "mtp_rounds": mtp_rounds,
        "max_suffix_lq_observed": max_suffix_lq_observed,
        "suffix_yielded_to_mtp": suffix_yielded_to_mtp,
        "suffix_survival_state_bytes": suffix_survival_state_bytes,
    }
    if sparse_kv_snapshot is not None:
        stats["sparse_kv"] = sparse_kv_snapshot
    return final_items, stats


__all__ = [
    "Qwen3B1HandoffState",
    "RollingDeltaSlotCache",
    "RollingHybridCache",
    "RollingKVCache",
    "_can_use_flash_decode_metal",
    "attend_hydragen_prefix_or_suffix",
    "attend_rolling_flash_decode",
    "continue_qwen3_b1_from_rolling",
    "forward_hidden_rolling",
    "forward_hidden_rolling_varlen",
    "run_qwen3_decode_rolling",
]
