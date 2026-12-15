"""Continuous-batching rolling slot caches and decode loop for `FastQwen3Model` (`M4` / `M5+`)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import threading
import time
from typing import Any, Literal

import mlx.core as mx
import numpy as np

from fast_shared.gdn_cache import RollingDeltaSlotCache as _SharedRollingDeltaSlotCache
from fast_shared.sparse_kv import (
    SparseKvPagePool,
    SparseKvSlotBuffer,
    SparsePrefixPagesChunk,
    probe_sparse_kv_capabilities,
    recommended_sparse_kv_budget_bytes,
    validate_use_placement_sparse,
)
from fast_shared.grammar import (
    GrammarHelper,
    _effective_rollback_cap,
    apply_loop_breaker_penalties_1d,
    compute_loop_breaker_penalties,
    consume_tokens_non_poisoning,
    detect_catastrophic_token_loop,
    rollback_matcher_exact,
    safe_argmax_1d,
    supports_deep_copy,
    supports_zero_clone_rollback,
)
from fast_shared.hw_check import should_force_fused_d256_sdpa
from fast_shared.kv_quant import _bf16_sdpa_with_lse, get_hadamard_bank, kv_dequant_eval_disabled
from fast_shared._kv_decode_metal import merge_attention_lse_log2
from fast_shared.pld_drafter import filter_drafts_with_grammar
from fast_shared.suffix_drafter import CascadeRouterState, SessionSuffixTree

from .gdn_kernels import (
    GDN_BLK32_STATE_MODES,
    fused_gdn_pre_recurrence,
    gdn_delta_update_slot_indexed,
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
    DENSE_SUFFIX_MAX_DRAFT_K,
    Qwen3MtpCatchupController,
    _fn_accepts_kwarg,
    _preserve_whitespace_guard,
    draft_suffix_candidates_qwen3,
    recommended_draft_k,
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
        o_part[po_base + j] = T(0.0f);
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
      o_part[po_base + j] = T(o_acc[j] * inv_ls);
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
          o_acc[j] += float(o_part[s_off + j]) * sw;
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
        output_dtypes=[dt, mx.float32],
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
    ) -> mx.array:
        """Gather active KV slices up to `max_valid` and attend with a valid/causal mask matching `q_b_h_1_d.dtype`."""
        if self._sparse_slot is not None and self._sparse_slot._needs_alias_fence:
            self.apply_alias_fence()
        slot_idx = slot_ids if isinstance(slot_ids, mx.array) else mx.array(slot_ids, dtype=mx.int32)
        if max_valid is not None:
            eff_max = int(max_valid)
            valid_arr = valid_lens if isinstance(valid_lens, mx.array) else mx.array(valid_lens, dtype=mx.int32)
        elif isinstance(valid_lens, mx.array):
            valid_arr = valid_lens.astype(mx.int32)
            eff_max = int(mx.max(valid_arr).item()) if int(valid_arr.size) > 0 else 0
        else:
            eff_max = max((int(v) for v in valid_lens), default=0)
            valid_arr = mx.array(valid_lens, dtype=mx.int32)

        if eff_max <= 0:
            return mx.zeros_like(q_b_h_1_d)
        if eff_max > self.total_cap:
            raise ValueError(f"max_valid={eff_max} exceeds total_cap={self.total_cap}")

        if self._shared_len > 0:
            assert self._shared_k is not None and self._shared_v is not None
            loc_max = max(0, eff_max - self._shared_len)
            o_pre, lse_pre = _bf16_sdpa_with_lse(q_b_h_1_d, self._shared_k, self._shared_v, scale=scale, mask=None)
            if loc_max == 0:
                return o_pre
            loc_valid = mx.maximum(valid_arr - self._shared_len, 0)
            k_b = mx.take(self.k_buf[:, :loc_max, :, :], slot_idx, axis=0).transpose(0, 2, 1, 3)
            v_b = mx.take(self.v_buf[:, :loc_max, :, :], slot_idx, axis=0).transpose(0, 2, 1, 3)
            s_q = int(q_b_h_1_d.shape[2])
            k_pos = mx.arange(loc_max, dtype=mx.int32)[None, None, None, :]
            if s_q == 1:
                allow_loc = k_pos < loc_valid[:, None, None, None]
            else:
                q_pos = (loc_valid - s_q)[:, None, None, None] + mx.arange(s_q, dtype=mx.int32)[None, None, :, None]
                allow_loc = (k_pos < loc_valid[:, None, None, None]) & (k_pos <= q_pos)
            o_loc, lse_loc = _bf16_sdpa_with_lse(q_b_h_1_d, k_b, v_b, scale=scale, mask=allow_loc)
            return merge_attention_lse_log2(o_pre, lse_pre, o_loc, lse_loc, out_dtype=q_b_h_1_d.dtype)

        n_q = int(q_b_h_1_d.shape[1])
        s_q_cur = int(q_b_h_1_d.shape[2])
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
) -> int:
    """Estimate resident Qwen3 model weights + GDN slot state + runtime headroom without syncing."""
    seen: set[int] = set()
    seen_c: set[int] = set()
    weight_bytes = 0
    params_fn = getattr(model, "parameters", None)
    if callable(params_fn):
        stack: list[Any] = [params_fn()]
        while stack:
            obj = stack.pop()
            if obj is None:
                continue
            if isinstance(obj, mx.array):
                oid = id(obj)
                if oid not in seen:
                    seen.add(oid)
                    weight_bytes += int(obj.nbytes)
            elif isinstance(obj, dict):
                cid = id(obj)
                if cid not in seen_c:
                    seen_c.add(cid)
                    stack.extend(obj.values())
            elif isinstance(obj, (list, tuple)):
                cid = id(obj)
                if cid not in seen_c:
                    seen_c.add(cid)
                    stack.extend(obj)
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
    runtime_headroom = (512 << 20) if weight_bytes >= (256 << 20) else (64 << 20)
    return weight_bytes + gdn_bytes + runtime_headroom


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
        self.layer_caches: list[RollingDeltaSlotCache | RollingKVCache] = []

        if sparse_pool is not None:
            self.sparse_pool = sparse_pool
        elif eff_sparse is True or eff_sparse == "auto":
            caps = probe_sparse_kv_capabilities()
            if caps.available:
                full_layers = [ly for ly in model.layers if not ly.is_linear]
                if full_layers:
                    sa0 = full_layers[0].self_attn
                    if sparse_kv_budget_bytes is not None:
                        eff_budget = int(sparse_kv_budget_bytes)
                    else:
                        model_rt_bytes = _estimate_qwen3_model_and_runtime_bytes(
                            model,
                            b_slots=self.b_slots,
                            gdn_state_mode=self.gdn_state_mode,
                        )
                        eff_budget = recommended_sparse_kv_budget_bytes(
                            n_full_layers=len(full_layers),
                            b_slots=self.b_slots,
                            cap=local_kv_cap,
                            n_kv=int(sa0.num_kv_heads),
                            head_dim=int(sa0.head_dim),
                            model_and_runtime_bytes=model_rt_bytes,
                        )
                    self.sparse_pool = SparseKvPagePool(budget_bytes=eff_budget)
                    self._owns_sparse_pool = True
            elif eff_sparse is True:
                raise RuntimeError(
                    f"use_placement_sparse=True requested on RollingHybridCache, "
                    f"but Metal 4 Placement Sparse is unavailable: {caps.reason}"
                )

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

    def ensure_sparse_pages_for_step(
        self,
        slot_ids_host: Sequence[int],
        start_positions_host: Sequence[int],
        s_len: int | Sequence[int],
    ) -> int:
        """Batch-map missing sparse KV pages (and GPU-CoW any shared pages) across all full-attn layers."""
        if self.sparse_pool is None or not slot_ids_host:
            return 0
        if isinstance(s_len, int) and s_len <= 0:
            return 0
        total_new = 0
        try:
            for entry in self.layer_caches:
                if isinstance(entry, RollingKVCache) and entry._sparse_slot is not None:
                    loc_pos = [int(p) - entry.shared_prefix_len for p in start_positions_host]
                    total_new += entry._sparse_slot.ensure_mapped_batch_for_write(
                        slot_ids_host, loc_pos, s_len, deferred_fence=True
                    )
                    # Sync k_buf/v_buf in case GPU CoW replaced them with alias-fenced arrays.
                    entry.k_buf = entry._sparse_slot.k_buf
                    entry.v_buf = entry._sparse_slot.v_buf
        finally:
            if total_new > 0 or self.sparse_pool.has_uncommitted_fence:
                self.sparse_pool.commit_map_fence()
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
        except Exception:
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
        if self.sparse_pool is None:
            raise RuntimeError("alias_sparse_prefix_chunks requires placement-sparse RollingHybridCache")
        if not chunks:
            return 0
        sid = int(slot_id)
        if not (0 <= sid < self.b_slots):
            raise ValueError(f"slot_id={sid} out of bounds for b_slots={self.b_slots}")
        cur_tok = int(start_tok)
        if cur_tok < self.shared_prefix_len:
            raise ValueError(
                f"start_tok={cur_tok} precedes shared_prefix_len={self.shared_prefix_len}"
            )
        expected_layers = {
            li
            for li, entry in enumerate(self.layer_caches)
            if isinstance(entry, RollingKVCache) and entry._sparse_slot is not None
        }
        total_tok = 0
        for ch in chunks:
            if not isinstance(ch, SparsePrefixPagesChunk):
                raise TypeError(f"Expected SparsePrefixPagesChunk, got {type(ch).__name__}")
            if ch.released:
                raise RuntimeError("Cannot alias from an already-released SparsePrefixPagesChunk")
            if ch.pool is not self.sparse_pool:
                raise RuntimeError(
                    "Refusing cross-pool SparsePrefixPagesChunk aliasing: chunk belongs to a different SparseKvPagePool"
                )
            if set(ch.layer_pages.keys()) != expected_layers:
                raise RuntimeError(
                    f"SparsePrefixPagesChunk layer mismatch: chunk has {sorted(ch.layer_pages.keys())}, "
                    f"cache requires {sorted(expected_layers)}"
                )
            total_tok += int(ch.n_tokens)
        if cur_tok + total_tok > self.cap:
            raise ValueError(
                f"Aliased prefix range [{cur_tok}, {cur_tok + total_tok}) exceeds cap={self.cap}"
            )

        need_unmap_fence = any(
            isinstance(entry, RollingKVCache)
            and entry._sparse_slot is not None
            and sum(entry._sparse_slot.slot_mapped_pages(sid)) > 0
            for entry in self.layer_caches
        )
        if need_unmap_fence:
            self.sparse_pool.begin_unmap_fence()
        touched_layers: list[RollingKVCache] = []
        try:
            for ch in chunks:
                for li in sorted(expected_layers):
                    kp, vp = ch.layer_pages[li]
                    entry = self.layer_caches[li]
                    assert isinstance(entry, RollingKVCache) and entry._sparse_slot is not None
                    entry.attach_aliased_prefix_pages(
                        sid, cur_tok - entry.shared_prefix_len, kp, vp, deferred_fence=True
                    )
                    if entry not in touched_layers:
                        touched_layers.append(entry)
                cur_tok += int(ch.n_tokens)
        finally:
            if touched_layers or need_unmap_fence:
                self.sparse_pool.commit_map_fence()
            for entry in touched_layers:
                entry.apply_alias_fence()
        self.slot_pos[sid] = cur_tok
        self.slot_valid_len[sid] = cur_tok
        return cur_tok - int(start_tok)

    def alias_prefix_from_slot(self, src_slot: int, dst_slot: int, n_tokens: int) -> int:
        """Zero-copy alias `src_slot`'s first `n_tokens` KV pages onto `dst_slot` across all full-attn layers."""
        if self.sparse_pool is None:
            raise RuntimeError("alias_prefix_from_slot requires placement-sparse RollingHybridCache")
        if n_tokens <= 0:
            return 0
        s_dst = int(dst_slot)
        if not (0 <= s_dst < self.b_slots):
            raise ValueError(f"dst_slot={s_dst} out of bounds for b_slots={self.b_slots}")
        need_unmap_fence = any(
            isinstance(entry, RollingKVCache)
            and entry._sparse_slot is not None
            and sum(entry._sparse_slot.slot_mapped_pages(s_dst)) > 0
            for entry in self.layer_caches
        )
        if need_unmap_fence:
            self.sparse_pool.begin_unmap_fence()
        touched: list[RollingKVCache] = []
        aliased = 0
        try:
            for entry in self.layer_caches:
                if isinstance(entry, RollingKVCache) and entry._sparse_slot is not None:
                    loc_n = int(n_tokens) - entry.shared_prefix_len
                    if loc_n > 0:
                        aliased = entry.alias_prefix_from_slot(
                            src_slot, s_dst, loc_n, deferred_fence=True
                        )
                        touched.append(entry)
        finally:
            if touched or need_unmap_fence:
                self.sparse_pool.commit_map_fence()
            for entry in touched:
                entry.apply_alias_fence()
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
        pool = self.sparse_pool
        same_thread = (
            pool is None
            or pool.gpu_thread_id is None
            or threading.get_ident() == pool.gpu_thread_id
        )
        if self._owns_sparse_pool and pool is not None and not same_thread:
            # Close the owned pool first so off-thread slot closes do not touch MLX's
            # CommandEncoder or drop slabs prematurely; ctx->slabs remains retained
            # until the last wrapped mx.array held by an in-flight CB runs skv_release_ctx.
            pool.close()
        for entry in self.layer_caches:
            if isinstance(entry, RollingKVCache):
                entry.close()
        if self._owns_sparse_pool and pool is not None:
            pool.close()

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
        if self.sparse_pool is not None:
            kv_has_mapped = any(
                isinstance(entry, RollingKVCache)
                and entry._sparse_slot is not None
                and any(sum(entry._sparse_slot.slot_mapped_pages(s)) > 0 for s in sids)
                for entry in self.layer_caches
            )
            if kv_has_mapped:
                self.sparse_pool.begin_unmap_fence()
            try:
                for entry in self.layer_caches:
                    if isinstance(entry, RollingKVCache):
                        entry.reset_slots(sids, deferred_fence=True)
                    else:
                        entry.reset_slots(idx)
            finally:
                if kv_has_mapped or self.sparse_pool.has_uncommitted_fence:
                    self.sparse_pool.commit_map_fence()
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
        """Copy a `B=1` `[DeltaSlotCache | GrowingKVCache]` into `slot_id` and return restored token count."""
        sid = int(slot_id)
        restored_len = 0
        idx = mx.array([sid], dtype=mx.int32)
        for dst, src in zip(self.layer_caches, cache_list):
            if isinstance(dst, RollingDeltaSlotCache):
                if not isinstance(src, DeltaSlotCache):
                    raise TypeError(f"Expected DeltaSlotCache, got {type(src)}")
                dst.scatter_from_subcache(idx, src)
            elif isinstance(dst, RollingKVCache):
                if not isinstance(src, GrowingKVCache):
                    raise TypeError(f"Expected GrowingKVCache, got {type(src)}")
                off = int(src.offset)
                restored_len = max(restored_len, off)
                sh = dst.shared_prefix_len
                if off > 0 and sh == off:
                    # Zero-copy shared prefix already attached in 1x memory (`fs-8pru`) — skip per-slot KV copy!
                    continue
                if off > sh:
                    if src._qcache is not None:
                        k_dq, v_dq = src._qcache.fetch_dequantized(out_dtype=mx.bfloat16)
                        if bool(getattr(src, "use_quarot", False) or getattr(src._qcache, "use_quarot", False)):
                            bank = get_hadamard_bank(int(k_dq.shape[-1]))
                            k_dq = bank.transform(k_dq, inverse=True)
                            v_dq = bank.transform(v_dq, inverse=True)
                        dst.scatter_prefill(sid, k_dq[:, :, sh:off, :], v_dq[:, :, sh:off, :], start_pos=sh)
                    elif src._shared_prefix_bf16 is not None:
                        kp, vp = src._shared_prefix_bf16
                        if src._offset > 0 and src.keys is not None and src.values is not None:
                            kp = mx.concatenate([kp, src.keys[:, :, : src._offset, :]], axis=2)
                            vp = mx.concatenate([vp, src.values[:, :, : src._offset, :]], axis=2)
                        dst.scatter_prefill(sid, kp[:, :, sh:off, :], vp[:, :, sh:off, :], start_pos=sh)
                    elif src.keys is not None and src.values is not None:
                        dst.scatter_prefill(sid, src.keys[:, :, sh:off, :], src.values[:, :, sh:off, :], start_pos=sh)
        self.slot_pos[sid] = restored_len
        self.slot_valid_len[sid] = restored_len
        return restored_len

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
            eff_max_valid = int(mx.max(valid_arr).item()) if int(valid_arr.size) > 0 else 0
        else:
            eff_max_valid = max((int(v) for v in valid_lens), default=0)
    else:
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
                slot_ids_host=active_list,
                positions_host=pos_host,
                sparse_already_mapped=sparse_mapped,
            )
        h = h + layer.mlp(layer.post_attention_layernorm(h))

    return model.norm(h)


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
        is_done_ok = len(up_clean) == max_tokens and (
            hit_stop_up or (matcher is not None and matcher.is_stopped() and matcher.is_accepting())
        )
        return matcher, list(prompt_ids), cap_ff, True, (not is_done_ok)

    if hit_stop_up or (matcher is not None and matcher.is_stopped()):
        return matcher, list(prompt_ids), up_clean, True, False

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
) -> tuple[Any, dict[str, Any]]:
    """Continue a sole surviving rolling slot at `B=1` using `SessionSuffixTree` / `Qwen3MtpDrafter` with `exact_gdn_order=True`."""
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
    eff_suffix = suffix_drafter if suffix_drafter is not None else state.suffix_drafter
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
        if (use_native_mtp and eff_mtp is not None and hasattr(eff_mtp, "make_circuit_breaker"))
        else None
    )
    mtp_catchup = (
        Qwen3MtpCatchupController(eff_mtp, model, mtp_cache)
        if (use_native_mtp and eff_mtp is not None and mtp_cache is not None)
        else None
    )
    router = CascadeRouterState(hysteresis_k0=1, mtp_breaker=mtp_breaker)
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

    def _consume_single_tok(tid: int) -> None:
        nonlocal ff_tokens_added, loop_aborts, hit_max_flag, stopped, pending_tokens
        if tid < 0 or tid in stop_token_ids:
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
                stopped = True
                pending_tokens = []
                return
            if matcher.is_stopped():
                is_ok = bool(matcher.is_accepting())
                hit_max_flag = bool(len(answer_ids) >= eff_max_tokens and not is_ok)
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
                    ff_clean = []
            if stopped_by_ff or matcher.is_stopped():
                is_ok = bool(matcher.is_accepting())
                hit_max_flag = bool(len(answer_ids) >= eff_max_tokens and not is_ok)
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

                    suffix_drafts: list[int] = []
                    if use_suffix and eff_suffix is not None and not pen_near:
                        suffix_cap_k = min(eff_suffix_max_k, rem_draft_room)
                        if suffix_cap_k >= 1:
                            suffix_drafts = draft_suffix_candidates_qwen3(
                                eff_suffix,
                                history_ids,
                                cap_k=suffix_cap_k,
                                is_moe=False,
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
                            )

                    cap_k_mtp = min(draft_k, rem_draft_room) if use_native_mtp else 0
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
                                _stats: tuple[float, float, float] | None,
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
                                        stopped = True
                                        round_next_pending = []
                                        break
                                    if matcher.is_stopped():
                                        is_ok = bool(matcher.is_accepting())
                                        hit_max_flag = bool(len(answer_ids) >= eff_max_tokens and not is_ok)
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
                                        if ff_clean:
                                            if consume_tokens_non_poisoning(
                                                matcher, ff_clean, allow_guard_fail_open=True, vocab_size=vsz_re
                                            ):
                                                answer_ids.extend(ff_clean)
                                                history_ids.extend(ff_clean)
                                                staged_suffix.extend(ff_clean)
                                                ff_tokens_added += len(ff_clean)
                                            else:
                                                ff_clean = []
                                        if stopped_by_ff or matcher.is_stopped():
                                            is_ok = bool(matcher.is_accepting())
                                            hit_max_flag = bool(len(answer_ids) >= eff_max_tokens and not is_ok)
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
                                router.record_mtp(len(drafts), n_drafts_matched, observe_breaker=False)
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
) -> tuple[list[Any], dict[str, Any]]:
    """Continuous-batching rolling slot decoder with length-sorted admission, FF folding, tail FF drain, and B=1 straggler handoff."""
    use_placement_sparse = validate_use_placement_sparse(use_placement_sparse)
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
            "spec_verify_calls": 0,
            "total_draft_proposed": 0,
            "total_draft_accepted": 0,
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
        np.random.default_rng(int(slot_seeds[i])) if (slot_seeds is not None and slot_seeds[i] is not None) else None
        for i in range(n_docs)
    ]

    ff_tokens_count = 0
    pending: list[int] = []
    for d in range(n_docs):
        if eff_max_tokens <= 0:
            m0 = grammars[d].new_matcher() if grammars[d] is not None else None
            done_ok = bool(m0 is not None and m0.is_stopped() and m0.is_accepting())
            results[d] = finalize_item_fn(
                prompt_tokens=len(encoded_prompts[d]),
                answer_ids=[],
                reasoning_text=None,
                hit_max_tokens=(not done_ok if grammars[d] is not None else False),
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
            "spec_verify_calls": 0,
            "total_draft_proposed": 0,
            "total_draft_accepted": 0,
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
    spec_verify_calls = 0
    total_draft_proposed = 0
    total_draft_accepted = 0
    eff_tail_ff_max_b = max(0, int(tail_ff_max_b))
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
            _finish_slot(slot_id, hit_max_flag=False)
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
                _finish_slot(slot_id, hit_max_flag=False)
                return
            if m.is_stopped():
                is_ok = bool(m.is_accepting())
                hm = bool(len(ans_ids[d]) >= eff_max_tokens and not is_ok)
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
            if ff_clean:
                if consume_tokens_non_poisoning(
                    m, ff_clean, allow_guard_fail_open=True, vocab_size=vsz_sl
                ):
                    ans_ids[d].extend(ff_clean)
                    ff_tokens_count += len(ff_clean)
                else:
                    ff_clean = []
            if stopped_by_ff or m.is_stopped():
                is_ok = bool(m.is_accepting())
                hm = bool(len(ans_ids[d]) >= eff_max_tokens and not is_ok)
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
            for d_i, s_i in zip(doc_ids, target_slots):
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

            # Tail forced-token chunk drain (`tail_ff_max_b=2`): drain queued FF spans in uniform chunks
            # (leaving 1 final token for sampling) instead of stepping 1 forced token per dense step.
            if (
                not pending
                and eff_tail_ff_max_b > 0
                and 0 < len(active_slots) <= eff_tail_ff_max_b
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
            if (
                b1_mtp_handoff
                and not pending
                and len(active_slots) == 1
                and float(temperature) <= 0.0
                and not collect_telemetry
                and (
                    b1_handoff_fn is not None
                    or ((not is_moe_model) and (mtp_drafter is not None or suffix_drafter is not None))
                )
            ):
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
                    decode_sec += time.perf_counter() - td_h0
                    break

            td0 = time.perf_counter()
            step_toks: list[int] = []
            step_pos: list[int] = []
            step_valid: list[int] = []
            need_rows: list[int] = []
            max_v = 0
            for r, s in enumerate(active_slots):
                tok = slot_queue[s].pop(0)
                pos_s = rolling_cache.slot_pos[s]
                vlen_s = rolling_cache.slot_valid_len[s] + 1
                if vlen_s > eff_cap:
                    raise ValueError(f"Slot {s} decode length {vlen_s} exceeds Cap={eff_cap}")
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
        "spec_verify_calls": spec_verify_calls,
        "total_draft_proposed": total_draft_proposed,
        "total_draft_accepted": total_draft_accepted,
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
    "attend_rolling_flash_decode",
    "continue_qwen3_b1_from_rolling",
    "forward_hidden_rolling",
    "run_qwen3_decode_rolling",
]
