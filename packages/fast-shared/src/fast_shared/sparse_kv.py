"""Metal 4 placement sparse buffers for MLX KV caches.

Set FAST_SILICON_SPARSE_KV_CACHE_DIR to override the native extension cache.
Read active slices through a GPU copy. Direct CPU access to sparse arrays is unsafe.
Page allocation, mapping and release run on the owning MLX thread.
"""


from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import importlib.machinery
import importlib.util
import operator
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import sysconfig
import tempfile
import threading
from typing import Any, Literal, Protocol
import weakref

SPARSE_PAGE_SIZE_BYTES: int = 16 * 1024  # MTLSparsePageSize16 = 16 KiB
DEFAULT_SLAB_PAGES: int = 1024  # 16 MiB per growable/shrinkable MTLHeapTypePlacement slab
_COW_STAGING_PAGES: int = 64  # 1 MiB virtual staging buffer (0 B physical RAM)
_GIB: int = 1 << 30
_DECIMAL_GB: int = 1_000_000_000
STANDARD_UMA_BUCKETS_GB: tuple[int, ...] = (8, 16, 24, 36, 48)
DEFAULT_UMA_POLICY_FRACTION: float = 0.78
_IS_ALL_EXACT_INTS = frozenset((int,)).issuperset
_FAST_INT_SEQ_TYPES = (list, tuple, range)
SPARSE_KV_DTYPE_BYTES: dict[str, int] = {
    "bfloat16": 2,
    "float16": 2,
    "int8": 1,
    "uint8": 1,
    "uint32": 4,
}
VALID_SPARSE_KV_DTYPES: frozenset[str] = frozenset(SPARSE_KV_DTYPE_BYTES.keys())
VALID_SPARSE_KV_LAYOUTS: frozenset[str] = frozenset({"b_t_h_d", "b_h_t_d"})

# ---------------------------------------------------------------------------
# Embedded Zero-Spill Metal 3 Kernels (verified 0 B spill on AGX Apple9/Apple10)
# ---------------------------------------------------------------------------
# Uses byte-addressed vectorized copies (`uint4` 16 B / `uint2` 8 B / `uint` 4 B /
# `ushort` 2 B / `uchar` 1 B) supporting `bfloat16`, `float16`, `int8`, `uint8`, and
# `uint32` across both `b_t_h_d` and `b_h_t_d` destination layouts, optional
# `[B, T, H, D]` source layout (`src_is_bthd`), and single-buffer (`k_eq_v`) mode, plus
# `ulong` (8-byte coalesced copy) for 16 KiB Copy-on-Write page cloning, with explicit
# GPU-side slot & position bounds guards and 0 B stack spill / 0 B TG SRAM.
# Audited via `spill_guard.py` (`_collect_fast_shared_sparse_kv`).
SPARSE_SCATTER_MSL_SOURCE: str = r"""
#include <metal_stdlib>
using namespace metal;

struct ScatterPrefillParams {
  uint b_slots;
  uint b_act;
  uint s_len;
  uint n_kv;
  uint head_bytes;
  uint cap;
  uint start_pos;
  uint has_valid_lens;
  uint vec_shift;
  uint flags;
};

struct ScatterDecodeParams {
  uint b_slots;
  uint b_act;
  uint s_len;
  uint n_kv;
  uint head_bytes;
  uint cap;
  uint vec_shift;
  uint flags;
};

struct CopyPagesParams {
  uint n_pages;
  uint src_vpages_limit;
  uint page_u64s;
};

kernel void skv_ext_scatter_prefill_u16_v4(
    device uchar* k_dst [[buffer(0)]],
    device uchar* v_dst [[buffer(1)]],
    device const uchar* k_src [[buffer(2)]],
    device const uchar* v_src [[buffer(3)]],
    device const int* slot_ids [[buffer(4)]],
    device const int* valid_lens [[buffer(5)]],
    constant ScatterPrefillParams& p [[buffer(6)]],
    uint idx [[thread_position_in_grid]]) {
  uint vecs_per_head = p.head_bytes >> p.vec_shift;
  uint vecs_per_tok = p.n_kv * vecs_per_head;
  if (vecs_per_head == 0u || vecs_per_tok == 0u || p.s_len == 0u) return;
  uint total_vecs = p.b_act * p.s_len * vecs_per_tok;
  if (idx >= total_vecs) return;
  uint tok_idx = idx / vecs_per_tok;
  uint vec_in_tok = idx - tok_idx * vecs_per_tok;
  uint b = tok_idx / p.s_len;
  uint t = tok_idx - b * p.s_len;
  if (p.has_valid_lens != 0u) {
    int vl = valid_lens[b];
    if (vl <= 0 || t >= (uint)vl) return;
  }
  uint slot = (uint)slot_ids[b];
  if (slot >= p.b_slots || p.start_pos >= p.cap || t >= p.cap - p.start_pos) return;
  uint pos = p.start_pos + t;
  uint h = vec_in_tok / vecs_per_head;
  uint vec_in_head = vec_in_tok - h * vecs_per_head;
  size_t byte_in_head = (size_t)vec_in_head << p.vec_shift;
  size_t hb = (size_t)p.head_bytes;
  size_t row_bytes = (size_t)p.n_kv * hb;
  size_t src_off = ((p.flags & 1u) != 0u)
      ? (((size_t)b * p.s_len + t) * row_bytes + (size_t)h * hb + byte_in_head)
      : ((((size_t)b * p.n_kv + h) * p.s_len + t) * hb + byte_in_head);
  size_t dst_off = ((p.flags & 2u) != 0u)
      ? ((((size_t)slot * p.n_kv + h) * p.cap + pos) * hb + byte_in_head)
      : (((size_t)slot * p.cap + pos) * row_bytes + (size_t)h * hb + byte_in_head);
  bool dual = ((p.flags & 4u) == 0u);
  if (p.vec_shift == 4u) {
    *(device uint4*)(k_dst + dst_off) = *(device const uint4*)(k_src + src_off);
    if (dual) *(device uint4*)(v_dst + dst_off) = *(device const uint4*)(v_src + src_off);
  } else if (p.vec_shift == 3u) {
    *(device uint2*)(k_dst + dst_off) = *(device const uint2*)(k_src + src_off);
    if (dual) *(device uint2*)(v_dst + dst_off) = *(device const uint2*)(v_src + src_off);
  } else if (p.vec_shift == 2u) {
    *(device uint*)(k_dst + dst_off) = *(device const uint*)(k_src + src_off);
    if (dual) *(device uint*)(v_dst + dst_off) = *(device const uint*)(v_src + src_off);
  } else if (p.vec_shift == 1u) {
    *(device ushort*)(k_dst + dst_off) = *(device const ushort*)(k_src + src_off);
    if (dual) *(device ushort*)(v_dst + dst_off) = *(device const ushort*)(v_src + src_off);
  } else {
    k_dst[dst_off] = k_src[src_off];
    if (dual) v_dst[dst_off] = v_src[src_off];
  }
}

kernel void skv_ext_scatter_decode_u16_v4(
    device uchar* k_dst [[buffer(0)]],
    device uchar* v_dst [[buffer(1)]],
    device const uchar* k_src [[buffer(2)]],
    device const uchar* v_src [[buffer(3)]],
    device const int* slot_ids [[buffer(4)]],
    device const int* pos_ids [[buffer(5)]],
    constant ScatterDecodeParams& p [[buffer(6)]],
    uint idx [[thread_position_in_grid]]) {
  uint vecs_per_head = p.head_bytes >> p.vec_shift;
  uint vecs_per_tok = p.n_kv * vecs_per_head;
  if (vecs_per_head == 0u || vecs_per_tok == 0u || p.s_len == 0u) return;
  uint total_vecs = p.b_act * p.s_len * vecs_per_tok;
  if (idx >= total_vecs) return;
  uint tok_idx = idx / vecs_per_tok;
  uint vec_in_tok = idx - tok_idx * vecs_per_tok;
  uint b = tok_idx / p.s_len;
  uint t = tok_idx - b * p.s_len;
  uint slot = (uint)slot_ids[b];
  int raw_pos = pos_ids[b];
  if (raw_pos < 0 || slot >= p.b_slots || (uint)raw_pos >= p.cap || t >= p.cap - (uint)raw_pos) return;
  uint pos = (uint)raw_pos + t;
  uint h = vec_in_tok / vecs_per_head;
  uint vec_in_head = vec_in_tok - h * vecs_per_head;
  size_t byte_in_head = (size_t)vec_in_head << p.vec_shift;
  size_t hb = (size_t)p.head_bytes;
  size_t row_bytes = (size_t)p.n_kv * hb;
  size_t src_off = ((p.flags & 1u) != 0u)
      ? (((size_t)b * p.s_len + t) * row_bytes + (size_t)h * hb + byte_in_head)
      : ((((size_t)b * p.n_kv + h) * p.s_len + t) * hb + byte_in_head);
  size_t dst_off = ((p.flags & 2u) != 0u)
      ? ((((size_t)slot * p.n_kv + h) * p.cap + pos) * hb + byte_in_head)
      : (((size_t)slot * p.cap + pos) * row_bytes + (size_t)h * hb + byte_in_head);
  bool dual = ((p.flags & 4u) == 0u);
  if (p.vec_shift == 4u) {
    *(device uint4*)(k_dst + dst_off) = *(device const uint4*)(k_src + src_off);
    if (dual) *(device uint4*)(v_dst + dst_off) = *(device const uint4*)(v_src + src_off);
  } else if (p.vec_shift == 3u) {
    *(device uint2*)(k_dst + dst_off) = *(device const uint2*)(k_src + src_off);
    if (dual) *(device uint2*)(v_dst + dst_off) = *(device const uint2*)(v_src + src_off);
  } else if (p.vec_shift == 2u) {
    *(device uint*)(k_dst + dst_off) = *(device const uint*)(k_src + src_off);
    if (dual) *(device uint*)(v_dst + dst_off) = *(device const uint*)(v_src + src_off);
  } else if (p.vec_shift == 1u) {
    *(device ushort*)(k_dst + dst_off) = *(device const ushort*)(k_src + src_off);
    if (dual) *(device ushort*)(v_dst + dst_off) = *(device const ushort*)(v_src + src_off);
  } else {
    k_dst[dst_off] = k_src[src_off];
    if (dual) v_dst[dst_off] = v_src[src_off];
  }
}

kernel void skv_ext_copy_pages_u64(
    device ulong* dst_staging [[buffer(0)]],
    device const ulong* src_buf [[buffer(1)]],
    device const uint* src_vpages [[buffer(2)]],
    constant CopyPagesParams& p [[buffer(3)]],
    uint idx [[thread_position_in_grid]]) {
  uint total = p.n_pages * p.page_u64s;
  if (idx >= total) return;
  uint page_i = idx / p.page_u64s;
  uint word_i = idx - page_i * p.page_u64s;
  uint svp = src_vpages[page_i];
  if (svp >= p.src_vpages_limit) return;
  size_t src_off = (size_t)svp * p.page_u64s + word_i;
  size_t dst_off = (size_t)page_i * p.page_u64s + word_i;
  dst_staging[dst_off] = src_buf[src_off];
}
"""

_MLX_STREAM_SHIM_H: str = r"""
#pragma once
#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

// Pure C ABI boundary separating MLX C++ (metal-cpp) from ObjC++ <Metal/Metal.h>.
void* skv_mlx_get_mtl_device(void);
void  skv_mlx_synchronize_gpu(void);

typedef void (*skv_mlx_stream_cb_t)(void* enc_handle, void* user);
void  skv_mlx_enqueue_gpu(skv_mlx_stream_cb_t fn, void* user);

void  skv_mlx_enc_end_encoding(void* enc_handle);
void* skv_mlx_enc_get_cb(void* enc_handle);
void  skv_mlx_enc_commit(void* enc_handle);
void  skv_mlx_enc_barrier(void* enc_handle);

#ifdef __cplusplus
}
#endif
"""

_MLX_STREAM_SHIM_CPP: str = r"""
#include "mlx_stream_shim.h"

#include "mlx/backend/metal/device.h"
#include "mlx/device.h"
#include "mlx/stream.h"

extern "C" {

void* skv_mlx_get_mtl_device(void) {
  auto& dev = mlx::core::metal::device(mlx::core::Device::gpu);
  return static_cast<void*>(dev.mtl_device());
}

void skv_mlx_synchronize_gpu(void) {
  mlx::core::synchronize(mlx::core::default_stream(mlx::core::Device::gpu));
}

void skv_mlx_enqueue_gpu(skv_mlx_stream_cb_t fn, void* user) {
  // MLX 0.32.x eval_impl() executes gpu::eval() directly on the caller thread, using
  // get_command_encoder(s) (global on main thread, thread_local on worker threads).
  auto s = mlx::core::default_stream(mlx::core::Device::gpu);
  auto& enc = mlx::core::metal::get_command_encoder(s);
  fn(static_cast<void*>(&enc), user);
}

void skv_mlx_enc_end_encoding(void* enc_handle) {
  auto* enc = static_cast<mlx::core::metal::CommandEncoder*>(enc_handle);
  enc->end_encoding(false);
}

void* skv_mlx_enc_get_cb(void* enc_handle) {
  auto* enc = static_cast<mlx::core::metal::CommandEncoder*>(enc_handle);
  return static_cast<void*>(enc->get_command_buffer());
}

void skv_mlx_enc_commit(void* enc_handle) {
  auto* enc = static_cast<mlx::core::metal::CommandEncoder*>(enc_handle);
  enc->commit();
}

void skv_mlx_enc_barrier(void* enc_handle) {
  auto* enc = static_cast<mlx::core::metal::CommandEncoder*>(enc_handle);
  enc->barrier();
}

}  // extern "C"
"""

_SPARSE_KV_BRIDGE_MM: str = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <CoreFoundation/CoreFoundation.h>

#include "mlx_stream_shim.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

constexpr uint64_t kCowStagingPages = 64;

struct SparseKvContext {
  std::atomic<int64_t> refcount{1};
  std::mutex mu;

  id<MTLDevice> dev = nil;
  bool same_as_default_device = false;
  bool supports_placement_sparse = false;
  uint64_t page_size_bytes = 0;
  uint64_t max_phys_pages = 0;
  uint64_t slab_pages = 0;

  id<MTL4CommandQueue> q4 = nil;
  id<MTLSharedEvent> ev_map = nil;
  id<MTLSharedEvent> ev_use = nil;
  id<MTLSharedEvent> ev_alias = nil;

  // Lazy growable/shrinkable MTLHeapTypePlacement slabs (0 B physical allocated at init!).
  std::vector<id<MTLHeap>> slabs;
  std::vector<uint64_t> slab_cap_pages;
  // Async deferred slab reclamation ordered strictly by ev_map completion value.
  std::vector<std::pair<uint64_t, id<MTLHeap>>> pending_slab_reclaims;

  // 1 MiB virtual staging buffer (0 B physical RAM) for GPU Copy-on-Write page cloning.
  id<MTLBuffer> cow_staging_buf = nil;

  std::atomic<uint64_t> map_seq{0};
  std::atomic<uint64_t> use_seq{0};
  std::atomic<uint64_t> alias_seq{0};
  // True while deferred q4 sparse ops or begin_unmap_fence waits have not yet been signaled to ev_map.
  bool has_uncommitted_q4_ops = false;

  std::vector<id<MTLBuffer>> vbufs;
  std::vector<uint64_t> vbuf_pages;
  std::vector<int32_t> free_buf_ids;
};

struct EventOp {
  CFTypeRef shared_ev_ref;
  uint64_t value;
  bool is_signal;
  bool commit_after;
  bool wait_after_commit;
  bool* out_ok;
};

static void mlx_stream_event_cb(void* enc_handle, void* user) {
  auto* op = static_cast<EventOp*>(user);
  bool ok = false;
  @autoreleasepool {
    skv_mlx_enc_end_encoding(enc_handle);
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)skv_mlx_enc_get_cb(enc_handle);
    id<MTLSharedEvent> ev = (__bridge id<MTLSharedEvent>)op->shared_ev_ref;
    if (cb && ev) {
      if (op->is_signal) {
        [cb encodeSignalEvent:ev value:op->value];
        if (op->commit_after) {
          skv_mlx_enc_commit(enc_handle);
          if (op->wait_after_commit) {
            id<MTLCommandBuffer> cb2 = (__bridge id<MTLCommandBuffer>)skv_mlx_enc_get_cb(enc_handle);
            if (cb2) {
              [cb2 encodeWaitForEvent:ev value:op->value];
              ok = true;
            }
          } else {
            ok = true;
          }
        } else {
          ok = true;
        }
      } else {
        [cb encodeWaitForEvent:ev value:op->value];
        ok = true;
      }
    }
    if (op->shared_ev_ref) {
      CFRelease(op->shared_ev_ref);
    }
  }
  if (op->out_ok) {
    *(op->out_ok) = ok;
  }
  delete op;
}

static void mlx_stream_commit_cb(void* enc_handle, void* /*user*/) {
  @autoreleasepool {
    skv_mlx_enc_end_encoding(enc_handle);
    skv_mlx_enc_commit(enc_handle);
  }
}

static void sweep_pending_reclaims_locked(SparseKvContext* ctx) {
  if (!ctx || !ctx->ev_map || ctx->pending_slab_reclaims.empty()) return;
  uint64_t completed = ctx->ev_map.signaledValue;
  auto it = ctx->pending_slab_reclaims.begin();
  while (it != ctx->pending_slab_reclaims.end()) {
    if (completed >= it->first) {
      it->second = nil;
      it = ctx->pending_slab_reclaims.erase(it);
    } else {
      ++it;
    }
  }
}

static id<MTLHeap> ensure_slab_locked(SparseKvContext* ctx, uint64_t slab_id) {
  if (slab_id >= ctx->slabs.size()) return nil;
  if (ctx->slabs[slab_id] != nil) return ctx->slabs[slab_id];
  // Invariant #2: MTLHeapTypePlacement + MTLStorageModePrivate + MTLSparsePageSize16
  MTLHeapDescriptor* hd = [MTLHeapDescriptor new];
  hd.type = MTLHeapTypePlacement;
  hd.storageMode = MTLStorageModePrivate;
  hd.size = static_cast<NSUInteger>(ctx->slab_cap_pages[slab_id] * ctx->page_size_bytes);
  hd.maxCompatiblePlacementSparsePageSize = MTLSparsePageSize16;
  id<MTLHeap> h = [ctx->dev newHeapWithDescriptor:hd];
  if (!h) return nil;
  ctx->slabs[slab_id] = h;
  return h;
}

static int32_t map_pages_to_buffer_locked(SparseKvContext* ctx,
                                          id<MTLBuffer> buf,
                                          uint64_t vpages_limit,
                                          const uint64_t* virt_pages,
                                          const uint64_t* phys_pages,
                                          uint64_t count) {
  sweep_pending_reclaims_locked(ctx);
  // Group ops by slab_id so each MTL4CommandQueue batch targets one MTLHeapTypePlacement slab.
  std::unordered_map<uint64_t, std::vector<MTL4UpdateSparseBufferMappingOperation>> by_slab;
  for (uint64_t i = 0; i < count; ++i) {
    if (virt_pages[i] >= vpages_limit) return -4;
    if (phys_pages[i] >= ctx->max_phys_pages) return -5;
    uint64_t slab_id = phys_pages[i] / ctx->slab_pages;
    uint64_t slab_off = phys_pages[i] % ctx->slab_pages;
    MTL4UpdateSparseBufferMappingOperation op;
    op.mode = MTLSparseTextureMappingModeMap;
    op.bufferRange = NSMakeRange(static_cast<NSUInteger>(virt_pages[i]), 1);
    op.heapOffset = static_cast<NSUInteger>(slab_off);
    by_slab[slab_id].push_back(op);
  }
  // Ensure all required slabs materialize before submitting any mapping op (atomic on OOM).
  for (const auto& kv : by_slab) {
    if (!ensure_slab_locked(ctx, kv.first)) {
      return -6;
    }
  }
  for (auto& kv : by_slab) {
    id<MTLHeap> h = ctx->slabs[kv.first];
    [ctx->q4 updateBufferMappings:buf
                             heap:h
                       operations:kv.second.data()
                            count:static_cast<NSUInteger>(kv.second.size())];
  }
  return 0;
}

// Caller must hold ctx->mu across use_seq allocation, MLX signalEvent+commit, and q4 waitForEvent
// so concurrent callers never invert event ordering, and aborts with -7 if cb == nil.
static int32_t begin_unmap_fence_locked(SparseKvContext* ctx) {
  if (!ctx->q4 || !ctx->ev_use) return -2;
  sweep_pending_reclaims_locked(ctx);
  uint64_t uval = ctx->use_seq.fetch_add(1, std::memory_order_acq_rel) + 1;
  bool ok = false;
  auto* sig_op = new EventOp{
      CFRetain((__bridge CFTypeRef)ctx->ev_use),
      uval,
      /*is_signal=*/true,
      /*commit_after=*/true,
      /*wait_after_commit=*/false,
      &ok,
  };
  skv_mlx_enqueue_gpu(mlx_stream_event_cb, sig_op);
  if (!ok) {
    return -7;
  }
  [ctx->q4 waitForEvent:ctx->ev_use value:uval];
  ctx->has_uncommitted_q4_ops = true;
  return 0;
}

}  // namespace

extern "C" {

void* skv_create(uint64_t max_phys_pages, uint64_t slab_pages) {
  @autoreleasepool {
    auto* ctx = new SparseKvContext();
    void* raw_dev = skv_mlx_get_mtl_device();
    if (!raw_dev) {
      delete ctx;
      return nullptr;
    }
    ctx->dev = (__bridge id<MTLDevice>)raw_dev;
    id<MTLDevice> sys_dev = MTLCreateSystemDefaultDevice();
    ctx->same_as_default_device = (ctx->dev == sys_dev);
    if (@available(macOS 26.4, *)) {
      ctx->supports_placement_sparse = (bool)[ctx->dev supportsPlacementSparse];
    } else {
      ctx->supports_placement_sparse = false;
    }
    if (!ctx->supports_placement_sparse) {
      return static_cast<void*>(ctx);
    }
    ctx->page_size_bytes = [ctx->dev sparseTileSizeInBytesForSparsePageSize:MTLSparsePageSize16];
    ctx->max_phys_pages = max_phys_pages;
    if (max_phys_pages == 0) {
      // Zero-allocation capability probe mode.
      return static_cast<void*>(ctx);
    }

    uint64_t eff_slab = (slab_pages == 0 || slab_pages > max_phys_pages) ? max_phys_pages : slab_pages;
    ctx->slab_pages = eff_slab;
    uint64_t num_slabs = (max_phys_pages + eff_slab - 1) / eff_slab;
    ctx->slabs.assign(static_cast<size_t>(num_slabs), nil);
    ctx->slab_cap_pages.resize(static_cast<size_t>(num_slabs), 0);
    for (uint64_t s = 0; s < num_slabs; ++s) {
      uint64_t rem = max_phys_pages - s * eff_slab;
      ctx->slab_cap_pages[static_cast<size_t>(s)] = std::min(eff_slab, rem);
    }

    ctx->q4 = [ctx->dev newMTL4CommandQueue];
    ctx->ev_map = [ctx->dev newSharedEvent];
    ctx->ev_use = [ctx->dev newSharedEvent];
    ctx->ev_alias = [ctx->dev newSharedEvent];
    if (!ctx->q4 || !ctx->ev_map || !ctx->ev_use || !ctx->ev_alias) {
      delete ctx;
      return nullptr;
    }

    // Virtual-only CoW staging buffer (1 MiB VA, 0 B physical RAM).
    ctx->cow_staging_buf = [ctx->dev newBufferWithLength:static_cast<NSUInteger>(kCowStagingPages * ctx->page_size_bytes)
                                                options:MTLResourceStorageModePrivate
                                placementSparsePageSize:MTLSparsePageSize16];
    if (!ctx->cow_staging_buf) {
      delete ctx;
      return nullptr;
    }
    return static_cast<void*>(ctx);
  }
}

void skv_retain_ctx(void* ctx_ptr) {
  if (!ctx_ptr) return;
  static_cast<SparseKvContext*>(ctx_ptr)->refcount.fetch_add(1, std::memory_order_acq_rel);
}

void skv_release_ctx(void* ctx_ptr) {
  if (!ctx_ptr) return;
  auto* ctx = static_cast<SparseKvContext*>(ctx_ptr);
  if (ctx->refcount.fetch_sub(1, std::memory_order_acq_rel) == 1) {
    @autoreleasepool {
      ctx->vbufs.clear();
      ctx->vbuf_pages.clear();
      ctx->free_buf_ids.clear();
      ctx->cow_staging_buf = nil;
      ctx->pending_slab_reclaims.clear();
      ctx->slabs.clear();
      ctx->slab_cap_pages.clear();
      ctx->q4 = nil;
      ctx->ev_map = nil;
      ctx->ev_use = nil;
      ctx->ev_alias = nil;
      delete ctx;
    }
  }
}

void skv_destroy(void* ctx_ptr) {
  if (!ctx_ptr) return;
  auto* ctx = static_cast<SparseKvContext*>(ctx_ptr);
  if (ctx->max_phys_pages > 0) {
    skv_mlx_synchronize_gpu();
  }
  skv_release_ctx(ctx_ptr);
}

void skv_destroy_nosync(void* ctx_ptr) {
  if (!ctx_ptr) return;
  skv_release_ctx(ctx_ptr);
}

int32_t skv_supports_placement_sparse(void* ctx_ptr) {
  if (!ctx_ptr) return 0;
  return static_cast<SparseKvContext*>(ctx_ptr)->supports_placement_sparse ? 1 : 0;
}

int32_t skv_same_as_default_device(void* ctx_ptr) {
  if (!ctx_ptr) return 0;
  return static_cast<SparseKvContext*>(ctx_ptr)->same_as_default_device ? 1 : 0;
}

uint64_t skv_page_size_bytes(void* ctx_ptr) {
  if (!ctx_ptr) return 0;
  return static_cast<SparseKvContext*>(ctx_ptr)->page_size_bytes;
}

uint64_t skv_max_phys_pages(void* ctx_ptr) {
  if (!ctx_ptr) return 0;
  return static_cast<SparseKvContext*>(ctx_ptr)->max_phys_pages;
}

uint64_t skv_heap_size_bytes(void* ctx_ptr) {
  if (!ctx_ptr) return 0;
  auto* ctx = static_cast<SparseKvContext*>(ctx_ptr);
  std::lock_guard<std::mutex> lock(ctx->mu);
  sweep_pending_reclaims_locked(ctx);
  uint64_t total = 0;
  for (id<MTLHeap> h : ctx->slabs) {
    if (h != nil) total += static_cast<uint64_t>(h.size);
  }
  for (const auto& pr : ctx->pending_slab_reclaims) {
    if (pr.second != nil) total += static_cast<uint64_t>(pr.second.size);
  }
  return total;
}

uint64_t skv_allocated_slab_count(void* ctx_ptr) {
  if (!ctx_ptr) return 0;
  auto* ctx = static_cast<SparseKvContext*>(ctx_ptr);
  std::lock_guard<std::mutex> lock(ctx->mu);
  sweep_pending_reclaims_locked(ctx);
  uint64_t cnt = 0;
  for (id<MTLHeap> h : ctx->slabs) {
    if (h != nil) ++cnt;
  }
  return cnt;
}

int32_t skv_release_slab(void* ctx_ptr, uint64_t slab_id, int32_t sync_reclaim) {
  if (!ctx_ptr) return -1;
  @autoreleasepool {
    auto* ctx = static_cast<SparseKvContext*>(ctx_ptr);
    id<MTLHeap> detached = nil;
    uint64_t target_mval = 0;
    {
      std::lock_guard<std::mutex> lock(ctx->mu);
      sweep_pending_reclaims_locked(ctx);
      if (slab_id >= ctx->slabs.size()) return -2;
      detached = ctx->slabs[static_cast<size_t>(slab_id)];
      target_mval = ctx->map_seq.load(std::memory_order_acquire);
      if (detached != nil && ctx->has_uncommitted_q4_ops && sync_reclaim) {
        // Refuse to wait on an unsignaled map_seq + 1 or detach while deferred q4 unmaps are uncommitted.
        return -9;
      }
      ctx->slabs[static_cast<size_t>(slab_id)] = nil;
      if (detached != nil && !sync_reclaim) {
        if (!ctx->has_uncommitted_q4_ops && ctx->ev_map && ctx->ev_map.signaledValue >= target_mval) {
          detached = nil;
        } else {
          uint64_t wait_val = ctx->has_uncommitted_q4_ops ? (target_mval + 1) : target_mval;
          ctx->pending_slab_reclaims.emplace_back(wait_val, detached);
          detached = nil;
        }
        return 0;
      }
    }
    if (detached != nil && sync_reclaim) {
      if (ctx->ev_map && target_mval > 0) {
        if (![ctx->ev_map waitUntilSignaledValue:target_mval timeoutMS:5000]) {
          std::lock_guard<std::mutex> lock(ctx->mu);
          ctx->pending_slab_reclaims.emplace_back(target_mval, detached);
          detached = nil;
          return -8;
        }
      }
      detached = nil;
    }
    return 0;
  }
}

int32_t skv_sweep_reclaims(void* ctx_ptr, int32_t sync_wait) {
  if (!ctx_ptr) return -1;
  @autoreleasepool {
    auto* ctx = static_cast<SparseKvContext*>(ctx_ptr);
    if (sync_wait) {
      uint64_t target = ctx->map_seq.load(std::memory_order_acquire);
      if (ctx->ev_map && target > 0) {
        [ctx->ev_map waitUntilSignaledValue:target timeoutMS:5000];
      }
    }
    std::lock_guard<std::mutex> lock(ctx->mu);
    sweep_pending_reclaims_locked(ctx);
    return static_cast<int32_t>(ctx->pending_slab_reclaims.size());
  }
}

int32_t skv_alloc_virtual_buffer(void* ctx_ptr,
                                 uint64_t n_pages,
                                 uint64_t* out_allocated_size,
                                 uint64_t* out_raw_ptr) {
  if (!ctx_ptr || n_pages == 0) return -1;
  @autoreleasepool {
    auto* ctx = static_cast<SparseKvContext*>(ctx_ptr);
    if (!ctx->supports_placement_sparse || !ctx->q4) return -2;
    // Invariant #1: MTLResourceStorageModePrivate + MTLSparsePageSize16
    NSUInteger length = static_cast<NSUInteger>(n_pages * ctx->page_size_bytes);
    id<MTLBuffer> buf = [ctx->dev newBufferWithLength:length
                                              options:MTLResourceStorageModePrivate
                              placementSparsePageSize:MTLSparsePageSize16];
    if (!buf) return -3;
    if (out_allocated_size) *out_allocated_size = static_cast<uint64_t>(buf.allocatedSize);
    if (out_raw_ptr) *out_raw_ptr = reinterpret_cast<uint64_t>((__bridge void*)buf);
    std::lock_guard<std::mutex> lock(ctx->mu);
    if (!ctx->free_buf_ids.empty()) {
      int32_t id = ctx->free_buf_ids.back();
      ctx->free_buf_ids.pop_back();
      ctx->vbufs[id] = buf;
      ctx->vbuf_pages[id] = n_pages;
      return id;
    }
    int32_t id = static_cast<int32_t>(ctx->vbufs.size());
    ctx->vbufs.push_back(buf);
    ctx->vbuf_pages.push_back(n_pages);
    return id;
  }
}

uint64_t skv_get_buffer_pages(void* ctx_ptr, int32_t buf_id) {
  if (!ctx_ptr || buf_id < 0) return 0;
  auto* ctx = static_cast<SparseKvContext*>(ctx_ptr);
  std::lock_guard<std::mutex> lock(ctx->mu);
  if (static_cast<size_t>(buf_id) >= ctx->vbuf_pages.size()) return 0;
  return ctx->vbuf_pages[buf_id];
}

int32_t skv_release_virtual_buffer(void* ctx_ptr, int32_t buf_id) {
  if (!ctx_ptr || buf_id < 0) return -1;
  @autoreleasepool {
    auto* ctx = static_cast<SparseKvContext*>(ctx_ptr);
    std::lock_guard<std::mutex> lock(ctx->mu);
    if (static_cast<size_t>(buf_id) >= ctx->vbufs.size()) return -2;
    if (ctx->vbufs[buf_id] != nil) {
      ctx->vbufs[buf_id] = nil;
      ctx->vbuf_pages[buf_id] = 0;
      ctx->free_buf_ids.push_back(buf_id);
    }
    return 0;
  }
}

int32_t skv_map_pages(void* ctx_ptr,
                      int32_t buf_id,
                      const uint64_t* virt_pages,
                      const uint64_t* phys_pages,
                      uint64_t count,
                      int32_t sync_mode) {
  if (!ctx_ptr || !virt_pages || !phys_pages || count == 0) return -1;
  @autoreleasepool {
    auto* ctx = static_cast<SparseKvContext*>(ctx_ptr);
    if (sync_mode == 1) {
      skv_mlx_synchronize_gpu();
    }

    uint64_t mval = 0;
    {
      std::lock_guard<std::mutex> lock(ctx->mu);
      if (buf_id < 0 || static_cast<size_t>(buf_id) >= ctx->vbufs.size()) return -2;
      id<MTLBuffer> buf = ctx->vbufs[buf_id];
      uint64_t vpages_limit = ctx->vbuf_pages[buf_id];
      if (!buf || !ctx->q4) return -2;

      int32_t mrc = map_pages_to_buffer_locked(ctx, buf, vpages_limit, virt_pages, phys_pages, count);
      if (mrc != 0) return mrc;

      if (sync_mode == 2) {
        ctx->has_uncommitted_q4_ops = true;
        return 0;
      }
      mval = ctx->map_seq.fetch_add(1, std::memory_order_acq_rel) + 1;
      [ctx->q4 signalEvent:ctx->ev_map value:mval];
      ctx->has_uncommitted_q4_ops = false;
    }

    bool ok = false;
    auto* op = new EventOp{
        CFRetain((__bridge CFTypeRef)ctx->ev_map),
        mval,
        /*is_signal=*/false,
        /*commit_after=*/false,
        /*wait_after_commit=*/false,
        &ok,
    };
    skv_mlx_enqueue_gpu(mlx_stream_event_cb, op);
    if (!ok) return -7;

    if (sync_mode == 1) {
      skv_mlx_enqueue_gpu(mlx_stream_commit_cb, nullptr);
      skv_mlx_synchronize_gpu();
    }
    return 0;
  }
}

int32_t skv_commit_map_fence(void* ctx_ptr) {
  if (!ctx_ptr) return -1;
  @autoreleasepool {
    auto* ctx = static_cast<SparseKvContext*>(ctx_ptr);
    if (!ctx->q4 || !ctx->ev_map) return -2;
    uint64_t mval = 0;
    {
      std::lock_guard<std::mutex> lock(ctx->mu);
      sweep_pending_reclaims_locked(ctx);
      mval = ctx->map_seq.fetch_add(1, std::memory_order_acq_rel) + 1;
      [ctx->q4 signalEvent:ctx->ev_map value:mval];
      ctx->has_uncommitted_q4_ops = false;
    }
    bool ok = false;
    auto* op = new EventOp{
        CFRetain((__bridge CFTypeRef)ctx->ev_map),
        mval,
        /*is_signal=*/false,
        /*commit_after=*/false,
        /*wait_after_commit=*/false,
        &ok,
    };
    skv_mlx_enqueue_gpu(mlx_stream_event_cb, op);
    return ok ? 0 : -7;
  }
}

int32_t skv_begin_unmap_fence(void* ctx_ptr) {
  if (!ctx_ptr) return -1;
  @autoreleasepool {
    auto* ctx = static_cast<SparseKvContext*>(ctx_ptr);
    if (!ctx->q4 || !ctx->ev_use) return -2;
    std::lock_guard<std::mutex> lock(ctx->mu);
    return begin_unmap_fence_locked(ctx);
  }
}

int32_t skv_unmap_pages(void* ctx_ptr,
                        int32_t buf_id,
                        const uint64_t* virt_pages,
                        uint64_t count,
                        int32_t sync_mode) {
  if (!ctx_ptr || !virt_pages || count == 0) return -1;
  if (sync_mode != 0 && sync_mode != 1 && sync_mode != 2) return -1;
  if (buf_id < 0) return -2;
  @autoreleasepool {
    auto* ctx = static_cast<SparseKvContext*>(ctx_ptr);
    if (sync_mode == 1) {
      {
        std::lock_guard<std::mutex> lock(ctx->mu);
        if (static_cast<size_t>(buf_id) >= ctx->vbufs.size()) return -2;
        id<MTLBuffer> buf = ctx->vbufs[buf_id];
        uint64_t vpages_limit = ctx->vbuf_pages[buf_id];
        if (!buf || !ctx->q4 || !ctx->ev_map) return -2;
        for (uint64_t i = 0; i < count; ++i) {
          if (virt_pages[i] >= vpages_limit) return -4;
        }
      }
      skv_mlx_synchronize_gpu();
    }

    uint64_t mval = 0;
    {
      std::lock_guard<std::mutex> lock(ctx->mu);
      if (static_cast<size_t>(buf_id) >= ctx->vbufs.size()) return -2;
      id<MTLBuffer> buf = ctx->vbufs[buf_id];
      uint64_t vpages_limit = ctx->vbuf_pages[buf_id];
      if (!buf || !ctx->q4) return -2;
      if (sync_mode == 0 && !ctx->ev_use) return -2;
      if (sync_mode != 2 && !ctx->ev_map) return -2;

      std::vector<MTL4UpdateSparseBufferMappingOperation> ops(count);
      for (uint64_t i = 0; i < count; ++i) {
        if (virt_pages[i] >= vpages_limit) return -4;
        ops[i].mode = MTLSparseTextureMappingModeUnmap;
        ops[i].bufferRange = NSMakeRange(static_cast<NSUInteger>(virt_pages[i]), 1);
        ops[i].heapOffset = 0;
      }
      // Validate buf_id and all virt_pages BEFORE emitting the unmap fence under ctx->mu
      // so invalid inputs never commit an MLX CB or strand an uncommitted waitForEvent on q4.
      if (sync_mode == 0) {
        int32_t brc = begin_unmap_fence_locked(ctx);
        if (brc != 0) return brc;
      }
      // Metal 4 allows heap:nil strictly for Unmap operations (multi-slab safe).
      [ctx->q4 updateBufferMappings:buf
                               heap:nil
                         operations:ops.data()
                              count:static_cast<NSUInteger>(count)];
      if (sync_mode == 2) {
        ctx->has_uncommitted_q4_ops = true;
        return 0;
      }
      mval = ctx->map_seq.fetch_add(1, std::memory_order_acq_rel) + 1;
      [ctx->q4 signalEvent:ctx->ev_map value:mval];
      ctx->has_uncommitted_q4_ops = false;
    }

    bool ok = false;
    auto* wait_op = new EventOp{
        CFRetain((__bridge CFTypeRef)ctx->ev_map),
        mval,
        /*is_signal=*/false,
        /*commit_after=*/false,
        /*wait_after_commit=*/false,
        &ok,
    };
    skv_mlx_enqueue_gpu(mlx_stream_event_cb, wait_op);
    if (!ok) return -7;

    if (sync_mode == 1) {
      skv_mlx_enqueue_gpu(mlx_stream_commit_cb, nullptr);
      skv_mlx_synchronize_gpu();
    }
    return 0;
  }
}

int32_t skv_cow_map_staging(void* ctx_ptr, const uint64_t* dst_phys_pages, uint64_t count) {
  if (!ctx_ptr || !dst_phys_pages || count == 0 || count > kCowStagingPages) return -1;
  @autoreleasepool {
    auto* ctx = static_cast<SparseKvContext*>(ctx_ptr);
    std::vector<uint64_t> vp(count);
    for (uint64_t i = 0; i < count; ++i) vp[i] = i;
    uint64_t mval = 0;
    {
      std::lock_guard<std::mutex> lock(ctx->mu);
      if (!ctx->cow_staging_buf || !ctx->q4 || !ctx->ev_map) return -2;
      int32_t mrc = map_pages_to_buffer_locked(
          ctx, ctx->cow_staging_buf, kCowStagingPages, vp.data(), dst_phys_pages, count);
      if (mrc != 0) return mrc;
      mval = ctx->map_seq.fetch_add(1, std::memory_order_acq_rel) + 1;
      [ctx->q4 signalEvent:ctx->ev_map value:mval];
      ctx->has_uncommitted_q4_ops = false;
    }
    // Wait on ev_map so GPU-MMU page-table updates for cow_staging_buf are 100% committed
    // before SparseKvCowCopyPrimitive runs (eliminates Apple9 back-to-back remap race).
    if (![ctx->ev_map waitUntilSignaledValue:mval timeoutMS:5000]) {
      return -8;
    }
    return 0;
  }
}

int32_t skv_cow_unmap_staging(void* ctx_ptr, uint64_t count) {
  if (!ctx_ptr || count == 0 || count > kCowStagingPages) return -1;
  @autoreleasepool {
    auto* ctx = static_cast<SparseKvContext*>(ctx_ptr);
    uint64_t mval = 0;
    {
      std::lock_guard<std::mutex> lock(ctx->mu);
      if (!ctx->cow_staging_buf || !ctx->q4 || !ctx->ev_map) return -2;
      std::vector<MTL4UpdateSparseBufferMappingOperation> unmap_ops(count);
      for (uint64_t i = 0; i < count; ++i) {
        unmap_ops[i].mode = MTLSparseTextureMappingModeUnmap;
        unmap_ops[i].bufferRange = NSMakeRange(static_cast<NSUInteger>(i), 1);
        unmap_ops[i].heapOffset = 0;
      }
      [ctx->q4 updateBufferMappings:ctx->cow_staging_buf
                               heap:nil
                         operations:unmap_ops.data()
                              count:static_cast<NSUInteger>(count)];
      mval = ctx->map_seq.fetch_add(1, std::memory_order_acq_rel) + 1;
      [ctx->q4 signalEvent:ctx->ev_map value:mval];
      ctx->has_uncommitted_q4_ops = false;
    }
    if (![ctx->ev_map waitUntilSignaledValue:mval timeoutMS:5000]) {
      return -8;
    }
    return 0;
  }
}

int32_t skv_cow_unmap_and_remap(void* ctx_ptr,
                                int32_t buf_id,
                                const uint64_t* src_vpages,
                                const uint64_t* dst_phys_pages,
                                uint64_t count) {
  if (!ctx_ptr || !src_vpages || !dst_phys_pages || count == 0 || count > kCowStagingPages) return -1;
  @autoreleasepool {
    auto* ctx = static_cast<SparseKvContext*>(ctx_ptr);
    uint64_t mval = 0;
    int32_t mrc = 0;
    bool signaled = false;
    {
      std::lock_guard<std::mutex> lock(ctx->mu);
      if (buf_id < 0 || static_cast<size_t>(buf_id) >= ctx->vbufs.size()) return -2;
      id<MTLBuffer> buf = ctx->vbufs[buf_id];
      uint64_t vpages_limit = ctx->vbuf_pages[buf_id];
      if (!buf || !ctx->cow_staging_buf || !ctx->q4 || !ctx->ev_map) return -2;

      std::vector<MTL4UpdateSparseBufferMappingOperation> unmap_ops(count);
      for (uint64_t i = 0; i < count; ++i) {
        unmap_ops[i].mode = MTLSparseTextureMappingModeUnmap;
        unmap_ops[i].bufferRange = NSMakeRange(static_cast<NSUInteger>(i), 1);
        unmap_ops[i].heapOffset = 0;
      }
      [ctx->q4 updateBufferMappings:ctx->cow_staging_buf
                               heap:nil
                         operations:unmap_ops.data()
                              count:static_cast<NSUInteger>(count)];

      mrc = map_pages_to_buffer_locked(
          ctx, buf, vpages_limit, src_vpages, dst_phys_pages, count);

      // Always signal ev_map (even on mrc != 0) so the staging unmap is committed and drained.
      mval = ctx->map_seq.fetch_add(1, std::memory_order_acq_rel) + 1;
      [ctx->q4 signalEvent:ctx->ev_map value:mval];
      ctx->has_uncommitted_q4_ops = false;
      signaled = true;
    }
    if (signaled && ![ctx->ev_map waitUntilSignaledValue:mval timeoutMS:5000]) {
      return (mrc != 0) ? mrc : -8;
    }
    return mrc;
  }
}

void* skv_retain_cow_staging_ptr(void* ctx_ptr) {
  if (!ctx_ptr) return nullptr;
  auto* ctx = static_cast<SparseKvContext*>(ctx_ptr);
  std::lock_guard<std::mutex> lock(ctx->mu);
  if (!ctx->cow_staging_buf) return nullptr;
  return const_cast<void*>(CFRetain((__bridge CFTypeRef)ctx->cow_staging_buf));
}

// Invariant #3: Separate-CB MTLSharedEvent cross-alias coherency fence on MLX's stream.
int32_t skv_alias_fence(void* ctx_ptr) {
  if (!ctx_ptr) return -1;
  @autoreleasepool {
    auto* ctx = static_cast<SparseKvContext*>(ctx_ptr);
    if (!ctx->ev_alias) return -2;
    uint64_t aval = ctx->alias_seq.fetch_add(1, std::memory_order_acq_rel) + 1;
    bool ok = false;
    auto* op = new EventOp{
        CFRetain((__bridge CFTypeRef)ctx->ev_alias),
        aval,
        /*is_signal=*/true,
        /*commit_after=*/true,
        /*wait_after_commit=*/true,
        &ok,
    };
    skv_mlx_enqueue_gpu(mlx_stream_event_cb, op);
    return ok ? 0 : -7;
  }
}

// Invariant #3: Lazy same-CB MTLSharedEvent fence safe inside MLX Primitive::eval_gpu()
// (never commits early while gpu::eval() still holds orig_cb for addCompletedHandler).
void skv_alias_fence_on_encoder(void* ctx_ptr, void* enc_handle) {
  if (!ctx_ptr || !enc_handle) return;
  @autoreleasepool {
    auto* ctx = static_cast<SparseKvContext*>(ctx_ptr);
    if (!ctx->ev_alias) return;
    uint64_t aval = ctx->alias_seq.fetch_add(1, std::memory_order_acq_rel) + 1;
    skv_mlx_enc_end_encoding(enc_handle);
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)skv_mlx_enc_get_cb(enc_handle);
    if (cb) {
      [cb encodeSignalEvent:ctx->ev_alias value:aval];
      [cb encodeWaitForEvent:ctx->ev_alias value:aval];
    }
  }
}

void* skv_retain_buffer_ptr(void* ctx_ptr, int32_t buf_id) {
  if (!ctx_ptr || buf_id < 0) return nullptr;
  auto* ctx = static_cast<SparseKvContext*>(ctx_ptr);
  std::lock_guard<std::mutex> lock(ctx->mu);
  if (static_cast<size_t>(buf_id) >= ctx->vbufs.size()) return nullptr;
  id<MTLBuffer> buf = ctx->vbufs[buf_id];
  if (!buf) return nullptr;
  return const_cast<void*>(CFRetain((__bridge CFTypeRef)buf));
}

void skv_release_retained_ptr(void* cf_ref) {
  if (cf_ref) {
    CFRelease(static_cast<CFTypeRef>(cf_ref));
  }
}

}  // extern "C"
"""

_EXT_CPP_TEMPLATE: str = r"""
#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include "mlx/allocator.h"
#include "mlx/array.h"
#include "mlx/backend/metal/device.h"
#include "mlx/device.h"
#include "mlx/dtype.h"
#include "mlx/ops.h"
#include "mlx/primitives.h"
#include "mlx/stream.h"

#include "mlx_stream_shim.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace nb = nanobind;
namespace mx = mlx::core;

extern "C" {
void*    skv_create(uint64_t max_phys_pages, uint64_t slab_pages);
void     skv_retain_ctx(void* ctx_ptr);
void     skv_release_ctx(void* ctx_ptr);
void     skv_destroy(void* ctx_ptr);
void     skv_destroy_nosync(void* ctx_ptr);
int32_t  skv_supports_placement_sparse(void* ctx_ptr);
int32_t  skv_same_as_default_device(void* ctx_ptr);
uint64_t skv_page_size_bytes(void* ctx_ptr);
uint64_t skv_max_phys_pages(void* ctx_ptr);
uint64_t skv_heap_size_bytes(void* ctx_ptr);
uint64_t skv_allocated_slab_count(void* ctx_ptr);
int32_t  skv_release_slab(void* ctx_ptr, uint64_t slab_id, int32_t sync_reclaim);
int32_t  skv_sweep_reclaims(void* ctx_ptr, int32_t sync_wait);
int32_t  skv_alloc_virtual_buffer(void* ctx_ptr, uint64_t n_pages, uint64_t* out_alloc_sz, uint64_t* out_raw_ptr);
uint64_t skv_get_buffer_pages(void* ctx_ptr, int32_t buf_id);
int32_t  skv_release_virtual_buffer(void* ctx_ptr, int32_t buf_id);
int32_t  skv_map_pages(void* ctx_ptr, int32_t buf_id, const uint64_t* vp, const uint64_t* pp, uint64_t count, int32_t sync_mode);
int32_t  skv_commit_map_fence(void* ctx_ptr);
int32_t  skv_begin_unmap_fence(void* ctx_ptr);
int32_t  skv_unmap_pages(void* ctx_ptr, int32_t buf_id, const uint64_t* vp, uint64_t count, int32_t sync_mode);
int32_t  skv_cow_map_staging(void* ctx_ptr, const uint64_t* dst_phys_pages, uint64_t count);
int32_t  skv_cow_unmap_staging(void* ctx_ptr, uint64_t count);
int32_t  skv_cow_unmap_and_remap(void* ctx_ptr, int32_t buf_id, const uint64_t* src_vpages, const uint64_t* dst_phys_pages, uint64_t count);
void*    skv_retain_cow_staging_ptr(void* ctx_ptr);
int32_t  skv_alias_fence(void* ctx_ptr);
void     skv_alias_fence_on_encoder(void* ctx_ptr, void* enc_handle);
void*    skv_retain_buffer_ptr(void* ctx_ptr, int32_t buf_id);
void     skv_release_retained_ptr(void* cf_ref);
}

namespace {

std::atomic<int64_t> g_live_sparse_arrays{0};
constexpr uint64_t kCowStagingPages = 64;

const char* kSparseScatterMetalSrc = R"MSL(__SPARSE_SCATTER_MSL__)MSL";

struct ScatterPrefillParams {
  uint32_t b_slots;
  uint32_t b_act;
  uint32_t s_len;
  uint32_t n_kv;
  uint32_t head_bytes;
  uint32_t cap;
  uint32_t start_pos;
  uint32_t has_valid_lens;
  uint32_t vec_shift;
  uint32_t flags;
};

struct ScatterDecodeParams {
  uint32_t b_slots;
  uint32_t b_act;
  uint32_t s_len;
  uint32_t n_kv;
  uint32_t head_bytes;
  uint32_t cap;
  uint32_t vec_shift;
  uint32_t flags;
};

struct CopyPagesParams {
  uint32_t n_pages;
  uint32_t src_vpages_limit;
  uint32_t page_u64s;
};

MTL::Library* get_scatter_lib(mx::metal::Device& d) {
  return d.get_library("skv_ext_scatter_bytes_v3_lib", []() { return std::string(kSparseScatterMetalSrc); });
}

bool is_supported_scatter_dtype(mx::Dtype dt) {
  return dt == mx::bfloat16 || dt == mx::float16 || dt == mx::int8 || dt == mx::uint8 || dt == mx::uint32;
}

uint32_t choose_scatter_vec_shift(uint64_t head_bytes,
                                  const mx::array& k_dst,
                                  const mx::array& k_src,
                                  const mx::array* v_dst,
                                  const mx::array* v_src) {
  uint64_t align_bits = head_bytes;
  align_bits |= static_cast<uint64_t>(k_dst.offset());
  align_bits |= static_cast<uint64_t>(k_src.offset());
  if (v_dst != nullptr) {
    align_bits |= static_cast<uint64_t>(v_dst->offset());
  }
  if (v_src != nullptr) {
    align_bits |= static_cast<uint64_t>(v_src->offset());
  }
  if ((align_bits & 15ull) == 0ull) return 4u;
  if ((align_bits & 7ull) == 0ull) return 3u;
  if ((align_bits & 3ull) == 0ull) return 2u;
  if ((align_bits & 1ull) == 0ull) return 1u;
  return 0u;
}

// MLX may only resolve the strides of a lazy view at evaluation. Validate both
// materialized destinations before sharing either buffer or encoding a write.
void validate_scatter_destinations(const mx::array& k, const mx::array* v) {
  if (!k.flags().row_contiguous) {
    throw std::invalid_argument("sparse KV scatter requires row-contiguous k_dst");
  }
  if (v && !v->flags().row_contiguous) {
    throw std::invalid_argument("sparse KV scatter requires row-contiguous v_dst");
  }
}

void validate_scatter_kv_shapes(const mx::array& k_dst,
                                const std::optional<mx::array>& v_dst,
                                const mx::array& k_src,
                                const std::optional<mx::array>& v_src,
                                const mx::array& slot_ids,
                                bool src_is_bthd,
                                bool dst_is_bhtd,
                                bool single_buffer) {
  if (k_dst.ndim() != 4 || k_src.ndim() != 4) {
    throw std::invalid_argument("sparse KV scatter expects 4D dst and src tensors");
  }
  validate_scatter_destinations(k_dst, v_dst ? &*v_dst : nullptr);
  if (!is_supported_scatter_dtype(k_dst.dtype())) {
    throw std::invalid_argument(
        "sparse KV scatter expects bfloat16, float16, int8, uint8, or uint32 dst");
  }
  if (k_src.dtype() != k_dst.dtype()) {
    throw std::invalid_argument("sparse KV scatter dtype mismatch between dst and src");
  }
  if (single_buffer) {
    if (v_dst.has_value() || v_src.has_value()) {
      throw std::invalid_argument("sparse KV scatter with single_buffer=True does not accept v_dst or v_src");
    }
  } else {
    if (!v_dst.has_value() || !v_src.has_value()) {
      throw std::invalid_argument("sparse KV scatter with single_buffer=False requires v_dst and v_src");
    }
    if (v_dst->ndim() != 4 || v_src->ndim() != 4) {
      throw std::invalid_argument("sparse KV scatter expects 4D v_dst and v_src");
    }
    if (v_dst->dtype() != k_dst.dtype() || v_src->dtype() != k_dst.dtype()) {
      throw std::invalid_argument("sparse KV scatter dtype mismatch between K and V");
    }
    if (k_dst.shape() != v_dst->shape() || k_src.shape() != v_src->shape()) {
      throw std::invalid_argument("sparse KV scatter K/V shape mismatch");
    }
  }
  int32_t b_slots = k_dst.shape(0);
  int32_t dst_n_kv = dst_is_bhtd ? k_dst.shape(1) : k_dst.shape(2);
  int32_t cap = dst_is_bhtd ? k_dst.shape(2) : k_dst.shape(1);
  int32_t dst_hd = k_dst.shape(3);

  int32_t b_act = k_src.shape(0);
  int32_t src_n_kv = src_is_bthd ? k_src.shape(2) : k_src.shape(1);
  int32_t src_hd = k_src.shape(3);

  if (b_slots <= 0 || cap <= 0 || dst_n_kv <= 0 || dst_hd <= 0) {
    throw std::invalid_argument("sparse KV scatter requires positive dst dimensions");
  }
  if (src_n_kv != dst_n_kv || src_hd != dst_hd) {
    throw std::invalid_argument("sparse KV scatter n_kv or head_dim mismatch");
  }
  uint64_t head_bytes = static_cast<uint64_t>(dst_hd) * static_cast<uint64_t>(k_dst.itemsize());
  if (head_bytes == 0 || head_bytes > static_cast<uint64_t>(UINT32_MAX)) {
    throw std::invalid_argument("sparse KV scatter head_bytes out of uint32 range");
  }
  if (static_cast<size_t>(slot_ids.size()) != static_cast<size_t>(b_act)) {
    throw std::invalid_argument("sparse KV scatter slot_ids length mismatch");
  }
}

class SparseKvScatterPrefillPrimitive : public mx::Primitive {
 public:
  explicit SparseKvScatterPrefillPrimitive(mx::Stream s,
                                           uint32_t start_pos,
                                           bool has_valid_lens,
                                           bool src_is_bthd,
                                           bool dst_is_bhtd,
                                           bool single_buffer)
      : mx::Primitive(s),
        start_pos_(start_pos),
        has_valid_lens_(has_valid_lens),
        src_is_bthd_(src_is_bthd),
        dst_is_bhtd_(dst_is_bhtd),
        single_buffer_(single_buffer) {}

  void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("SparseKvScatterPrefillPrimitive requires GPU stream");
  }

  void eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
    const auto& k_dst = inputs[0];
    const mx::array* v_dst = single_buffer_ ? nullptr : &inputs[1];
    const auto& k_src = single_buffer_ ? inputs[1] : inputs[2];
    const mx::array* v_src = single_buffer_ ? nullptr : &inputs[3];
    const auto& slot_ids = single_buffer_ ? inputs[2] : inputs[4];
    const auto& valid_lens = single_buffer_ ? inputs[3] : inputs[5];

    validate_scatter_destinations(k_dst, v_dst);
    outputs[0].copy_shared_buffer(k_dst);
    if (!single_buffer_) {
      outputs[1].copy_shared_buffer(*v_dst);
    }

    uint32_t b_slots = static_cast<uint32_t>(k_dst.shape(0));
    uint32_t b_act = static_cast<uint32_t>(k_src.shape(0));
    uint32_t n_kv = static_cast<uint32_t>(src_is_bthd_ ? k_src.shape(2) : k_src.shape(1));
    uint32_t s_len = static_cast<uint32_t>(src_is_bthd_ ? k_src.shape(1) : k_src.shape(2));
    uint32_t hd = static_cast<uint32_t>(k_src.shape(3));
    uint32_t cap = static_cast<uint32_t>(dst_is_bhtd_ ? k_dst.shape(2) : k_dst.shape(1));
    if (b_act == 0 || s_len == 0) return;

    uint64_t head_bytes64 = static_cast<uint64_t>(hd) * static_cast<uint64_t>(k_dst.itemsize());
    uint32_t head_bytes = static_cast<uint32_t>(head_bytes64);
    uint32_t vec_shift = choose_scatter_vec_shift(head_bytes64, k_dst, k_src, v_dst, v_src);
    uint64_t vecs_per_tok = static_cast<uint64_t>(n_kv) * (head_bytes64 >> vec_shift);
    uint64_t total_vecs64 = static_cast<uint64_t>(b_act) * static_cast<uint64_t>(s_len) * vecs_per_tok;
    if (total_vecs64 > static_cast<uint64_t>(UINT32_MAX)) {
      throw std::overflow_error("SparseKvScatterPrefillPrimitive thread count exceeds uint32");
    }
    uint32_t total_vecs = static_cast<uint32_t>(total_vecs64);
    uint32_t flags = (src_is_bthd_ ? 1u : 0u) | (dst_is_bhtd_ ? 2u : 0u) | (single_buffer_ ? 4u : 0u);
    ScatterPrefillParams p{
        b_slots, b_act, s_len, n_kv, head_bytes, cap, start_pos_, has_valid_lens_ ? 1u : 0u, vec_shift, flags};

    auto& dev = mx::metal::device(stream().device);
    auto* lib = get_scatter_lib(dev);
    auto* pso = dev.get_kernel("skv_ext_scatter_prefill_u16_v4", lib);
    auto& enc = mx::metal::get_command_encoder(stream());
    enc.set_compute_pipeline_state(pso);
    enc.set_output_array(outputs[0], 0);
    enc.set_output_array(single_buffer_ ? outputs[0] : outputs[1], 1);
    enc.set_input_array(k_src, 2);
    enc.set_input_array(single_buffer_ ? k_src : *v_src, 3);
    enc.set_input_array(slot_ids, 4);
    enc.set_input_array(valid_lens, 5);
    enc.set_bytes(p, 6);
    uint32_t tg = std::min(256u, std::max(1u, total_vecs));
    enc.dispatch_threads(MTL::Size(total_vecs, 1, 1), MTL::Size(tg, 1, 1));
  }

  const char* name() const override { return "SparseKvScatterPrefill"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const SparseKvScatterPrefillPrimitive*>(&other);
    return o != nullptr && o->start_pos_ == start_pos_ && o->has_valid_lens_ == has_valid_lens_ &&
           o->src_is_bthd_ == src_is_bthd_ && o->dst_is_bhtd_ == dst_is_bhtd_ &&
           o->single_buffer_ == single_buffer_;
  }
  std::vector<mx::Shape> output_shapes(const std::vector<mx::array>& inputs) override {
    if (single_buffer_) {
      return {inputs[0].shape()};
    }
    return {inputs[0].shape(), inputs[1].shape()};
  }

 private:
  uint32_t start_pos_;
  bool has_valid_lens_;
  bool src_is_bthd_;
  bool dst_is_bhtd_;
  bool single_buffer_;
};

class SparseKvScatterDecodePrimitive : public mx::Primitive {
 public:
  explicit SparseKvScatterDecodePrimitive(mx::Stream s,
                                          bool src_is_bthd,
                                          bool dst_is_bhtd,
                                          bool single_buffer)
      : mx::Primitive(s),
        src_is_bthd_(src_is_bthd),
        dst_is_bhtd_(dst_is_bhtd),
        single_buffer_(single_buffer) {}

  void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("SparseKvScatterDecodePrimitive requires GPU stream");
  }

  void eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
    const auto& k_dst = inputs[0];
    const mx::array* v_dst = single_buffer_ ? nullptr : &inputs[1];
    const auto& k_src = single_buffer_ ? inputs[1] : inputs[2];
    const mx::array* v_src = single_buffer_ ? nullptr : &inputs[3];
    const auto& slot_ids = single_buffer_ ? inputs[2] : inputs[4];
    const auto& pos_ids = single_buffer_ ? inputs[3] : inputs[5];

    validate_scatter_destinations(k_dst, v_dst);
    outputs[0].copy_shared_buffer(k_dst);
    if (!single_buffer_) {
      outputs[1].copy_shared_buffer(*v_dst);
    }

    uint32_t b_slots = static_cast<uint32_t>(k_dst.shape(0));
    uint32_t b_act = static_cast<uint32_t>(k_src.shape(0));
    uint32_t n_kv = static_cast<uint32_t>(src_is_bthd_ ? k_src.shape(2) : k_src.shape(1));
    uint32_t s_len = static_cast<uint32_t>(src_is_bthd_ ? k_src.shape(1) : k_src.shape(2));
    uint32_t hd = static_cast<uint32_t>(k_src.shape(3));
    uint32_t cap = static_cast<uint32_t>(dst_is_bhtd_ ? k_dst.shape(2) : k_dst.shape(1));
    if (b_act == 0 || s_len == 0) return;

    uint64_t head_bytes64 = static_cast<uint64_t>(hd) * static_cast<uint64_t>(k_dst.itemsize());
    uint32_t head_bytes = static_cast<uint32_t>(head_bytes64);
    uint32_t vec_shift = choose_scatter_vec_shift(head_bytes64, k_dst, k_src, v_dst, v_src);
    uint64_t vecs_per_tok = static_cast<uint64_t>(n_kv) * (head_bytes64 >> vec_shift);
    uint64_t total_vecs64 = static_cast<uint64_t>(b_act) * static_cast<uint64_t>(s_len) * vecs_per_tok;
    if (total_vecs64 > static_cast<uint64_t>(UINT32_MAX)) {
      throw std::overflow_error("SparseKvScatterDecodePrimitive thread count exceeds uint32");
    }
    uint32_t total_vecs = static_cast<uint32_t>(total_vecs64);
    uint32_t flags = (src_is_bthd_ ? 1u : 0u) | (dst_is_bhtd_ ? 2u : 0u) | (single_buffer_ ? 4u : 0u);
    ScatterDecodeParams p{b_slots, b_act, s_len, n_kv, head_bytes, cap, vec_shift, flags};

    auto& dev = mx::metal::device(stream().device);
    auto* lib = get_scatter_lib(dev);
    auto* pso = dev.get_kernel("skv_ext_scatter_decode_u16_v4", lib);
    auto& enc = mx::metal::get_command_encoder(stream());
    enc.set_compute_pipeline_state(pso);
    enc.set_output_array(outputs[0], 0);
    enc.set_output_array(single_buffer_ ? outputs[0] : outputs[1], 1);
    enc.set_input_array(k_src, 2);
    enc.set_input_array(single_buffer_ ? k_src : *v_src, 3);
    enc.set_input_array(slot_ids, 4);
    enc.set_input_array(pos_ids, 5);
    enc.set_bytes(p, 6);
    uint32_t tg = std::min(256u, std::max(1u, total_vecs));
    enc.dispatch_threads(MTL::Size(total_vecs, 1, 1), MTL::Size(tg, 1, 1));
  }

  const char* name() const override { return "SparseKvScatterDecode"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const SparseKvScatterDecodePrimitive*>(&other);
    return o != nullptr && o->src_is_bthd_ == src_is_bthd_ && o->dst_is_bhtd_ == dst_is_bhtd_ &&
           o->single_buffer_ == single_buffer_;
  }
  std::vector<mx::Shape> output_shapes(const std::vector<mx::array>& inputs) override {
    if (single_buffer_) {
      return {inputs[0].shape()};
    }
    return {inputs[0].shape(), inputs[1].shape()};
  }

 private:
  bool src_is_bthd_;
  bool dst_is_bhtd_;
  bool single_buffer_;
};

class SparseKvCowCopyPrimitive : public mx::Primitive {
 public:
  explicit SparseKvCowCopyPrimitive(mx::Stream s, uint32_t n_pages, uint32_t src_vpages_limit, uint32_t page_u64s)
      : mx::Primitive(s), n_pages_(n_pages), src_vpages_limit_(src_vpages_limit), page_u64s_(page_u64s) {}

  void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("SparseKvCowCopyPrimitive requires GPU stream");
  }

  void eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
    const auto& staging = inputs[0];
    const auto& src_buf = inputs[1];
    const auto& vpages = inputs[2];
    outputs[0].copy_shared_buffer(staging);
    if (n_pages_ == 0) return;

    uint32_t total = n_pages_ * page_u64s_;
    CopyPagesParams p{n_pages_, src_vpages_limit_, page_u64s_};
    auto& dev = mx::metal::device(stream().device);
    auto* lib = get_scatter_lib(dev);
    auto* pso = dev.get_kernel("skv_ext_copy_pages_u64", lib);
    auto& enc = mx::metal::get_command_encoder(stream());
    enc.set_compute_pipeline_state(pso);
    enc.set_output_array(outputs[0], 0);
    enc.set_input_array(src_buf, 1);
    enc.set_input_array(vpages, 2);
    enc.set_bytes(p, 3);
    uint32_t tg = std::min(256u, std::max(1u, total));
    enc.dispatch_threads(MTL::Size(total, 1, 1), MTL::Size(tg, 1, 1));
  }

  const char* name() const override { return "SparseKvCowCopy"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const SparseKvCowCopyPrimitive*>(&other);
    return o != nullptr && o->n_pages_ == n_pages_ && o->src_vpages_limit_ == src_vpages_limit_ &&
           o->page_u64s_ == page_u64s_;
  }
  std::vector<mx::Shape> output_shapes(const std::vector<mx::array>& inputs) override {
    return {inputs[0].shape()};
  }

 private:
  uint32_t n_pages_;
  uint32_t src_vpages_limit_;
  uint32_t page_u64s_;
};

class SparseKvAliasFencePrimitive : public mx::Primitive {
 public:
  explicit SparseKvAliasFencePrimitive(mx::Stream s, void* ctx_ptr)
      : mx::Primitive(s), ctx_ptr_(ctx_ptr) {
    skv_retain_ctx(ctx_ptr_);
  }

  ~SparseKvAliasFencePrimitive() override {
    skv_release_ctx(ctx_ptr_);
  }

  void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("SparseKvAliasFencePrimitive requires GPU stream");
  }

  void eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
    for (size_t i = 0; i < inputs.size(); ++i) {
      outputs[i].copy_shared_buffer(inputs[i]);
    }
    auto& enc = mx::metal::get_command_encoder(stream());
    skv_alias_fence_on_encoder(ctx_ptr_, static_cast<void*>(&enc));
  }

  const char* name() const override { return "SparseKvAliasFence"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const SparseKvAliasFencePrimitive*>(&other);
    return o != nullptr && o->ctx_ptr_ == ctx_ptr_;
  }
  std::vector<mx::Shape> output_shapes(const std::vector<mx::array>& inputs) override {
    std::vector<mx::Shape> out;
    out.reserve(inputs.size());
    for (const auto& a : inputs) out.push_back(a.shape());
    return out;
  }

 private:
  void* ctx_ptr_;
};

mx::Dtype parse_dtype(const std::string& s) {
  if (s == "bfloat16") return mx::bfloat16;
  if (s == "float16") return mx::float16;
  if (s == "float32") return mx::float32;
  if (s == "int8") return mx::int8;
  if (s == "uint8") return mx::uint8;
  if (s == "uint32") return mx::uint32;
  if (s == "int32") return mx::int32;
  throw std::invalid_argument("Unsupported dtype: " + s);
}

void check_map_rc(const char* fn, int32_t rc) {
  if (rc == 0) return;
  if (rc == -4) throw std::invalid_argument(std::string(fn) + ": virtual page index out of bounds");
  if (rc == -5) throw std::invalid_argument(std::string(fn) + ": physical page index out of bounds");
  if (rc == -6) throw std::runtime_error(std::string(fn) + ": Metal heap slab allocation failed (OOM)");
  if (rc == -7) throw std::runtime_error(std::string(fn) + ": MLX GPU command buffer unavailable on current thread");
  if (rc == -8) throw std::runtime_error(std::string(fn) + ": Metal 4 sparse mapping event timed out");
  if (rc == -9) throw std::runtime_error(std::string(fn) + ": cannot synchronously reclaim slab while deferred Metal 4 mapping ops are uncommitted");
  throw std::runtime_error(std::string(fn) + " failed with code " + std::to_string(rc));
}

}  // namespace

NB_MODULE(_fast_sparse_kv_ext, m) {
  m.doc() = "Zero-fork Metal 4 Placement Sparse (MTLSparsePageSize16) <-> Stock MLX bridge";

  m.def("create_ctx", [](uint64_t max_phys_pages, uint64_t slab_pages) -> uintptr_t {
    void* ctx = skv_create(max_phys_pages, slab_pages);
    if (!ctx) throw std::runtime_error("skv_create failed");
    return reinterpret_cast<uintptr_t>(ctx);
  }, nb::arg("max_phys_pages"), nb::arg("slab_pages") = 1024);

  m.def("destroy_ctx", [](uintptr_t ctx_ptr) {
    skv_destroy(reinterpret_cast<void*>(ctx_ptr));
  });

  m.def("destroy_ctx_nosync", [](uintptr_t ctx_ptr) {
    skv_destroy_nosync(reinterpret_cast<void*>(ctx_ptr));
  });

  m.def("supports_placement_sparse", [](uintptr_t ctx_ptr) -> bool {
    return skv_supports_placement_sparse(reinterpret_cast<void*>(ctx_ptr)) != 0;
  });

  m.def("same_as_default_device", [](uintptr_t ctx_ptr) -> bool {
    return skv_same_as_default_device(reinterpret_cast<void*>(ctx_ptr)) != 0;
  });

  m.def("page_size_bytes", [](uintptr_t ctx_ptr) -> uint64_t {
    return skv_page_size_bytes(reinterpret_cast<void*>(ctx_ptr));
  });

  m.def("heap_size_bytes", [](uintptr_t ctx_ptr) -> uint64_t {
    return skv_heap_size_bytes(reinterpret_cast<void*>(ctx_ptr));
  });

  m.def("allocated_slab_count", [](uintptr_t ctx_ptr) -> uint64_t {
    return skv_allocated_slab_count(reinterpret_cast<void*>(ctx_ptr));
  });

  m.def("release_slab", [](uintptr_t ctx_ptr, uint64_t slab_id, bool sync_reclaim) {
    int32_t rc = skv_release_slab(reinterpret_cast<void*>(ctx_ptr), slab_id, sync_reclaim ? 1 : 0);
    check_map_rc("skv_release_slab", rc);
  });

  m.def("sweep_reclaims", [](uintptr_t ctx_ptr, bool sync_wait) -> int32_t {
    return skv_sweep_reclaims(reinterpret_cast<void*>(ctx_ptr), sync_wait ? 1 : 0);
  });

  m.def("live_sparse_arrays", []() -> int64_t {
    return g_live_sparse_arrays.load(std::memory_order_acquire);
  });

  m.def("alloc_virtual_buffer", [](uintptr_t ctx_ptr, uint64_t n_pages) -> std::tuple<int32_t, uint64_t, uint64_t> {
    uint64_t alloc_sz = 0, raw_ptr = 0;
    int32_t bid = skv_alloc_virtual_buffer(reinterpret_cast<void*>(ctx_ptr), n_pages, &alloc_sz, &raw_ptr);
    if (bid < 0) throw std::runtime_error("skv_alloc_virtual_buffer failed: " + std::to_string(bid));
    return {bid, alloc_sz, raw_ptr};
  });

  m.def("release_virtual_buffer", [](uintptr_t ctx_ptr, int32_t buf_id) {
    int32_t rc = skv_release_virtual_buffer(reinterpret_cast<void*>(ctx_ptr), buf_id);
    if (rc != 0) throw std::runtime_error("skv_release_virtual_buffer failed: " + std::to_string(rc));
  });

  m.def("map_pages", [](uintptr_t ctx_ptr, int32_t buf_id,
                        const std::vector<uint64_t>& vp, const std::vector<uint64_t>& pp,
                        int32_t sync_mode) {
    if (vp.size() != pp.size()) throw std::invalid_argument("vp and pp length mismatch");
    if (vp.empty()) return;
    int32_t rc = skv_map_pages(reinterpret_cast<void*>(ctx_ptr), buf_id, vp.data(), pp.data(), vp.size(), sync_mode);
    check_map_rc("skv_map_pages", rc);
  });

  m.def("commit_map_fence", [](uintptr_t ctx_ptr) {
    int32_t rc = skv_commit_map_fence(reinterpret_cast<void*>(ctx_ptr));
    check_map_rc("skv_commit_map_fence", rc);
  });

  m.def("begin_unmap_fence", [](uintptr_t ctx_ptr) {
    int32_t rc = skv_begin_unmap_fence(reinterpret_cast<void*>(ctx_ptr));
    check_map_rc("skv_begin_unmap_fence", rc);
  });

  m.def("unmap_pages", [](uintptr_t ctx_ptr, int32_t buf_id,
                          const std::vector<uint64_t>& vp, int32_t sync_mode) {
    if (vp.empty()) return;
    if (buf_id < 0) check_map_rc("skv_unmap_pages", -2);
    int32_t rc = skv_unmap_pages(reinterpret_cast<void*>(ctx_ptr), buf_id, vp.data(), vp.size(), sync_mode);
    check_map_rc("skv_unmap_pages", rc);
  });

  m.def("cow_copy_and_remap", [](uintptr_t ctx_ptr, int32_t buf_id,
                                 const mx::array& src_arr,
                                 const std::vector<uint64_t>& src_vpages,
                                 const std::vector<uint64_t>& dst_phys_pages,
                                 const std::vector<uint64_t>& old_phys_pages) {
    if (src_vpages.size() != dst_phys_pages.size()) {
      throw std::invalid_argument("cow_copy_and_remap vpages/phys length mismatch");
    }
    if (!old_phys_pages.empty() && old_phys_pages.size() != src_vpages.size()) {
      throw std::invalid_argument("cow_copy_and_remap vpages/old_phys length mismatch");
    }
    if (src_vpages.empty()) return;
    void* raw_ctx = reinterpret_cast<void*>(ctx_ptr);
    uint64_t page_sz = skv_page_size_bytes(raw_ctx);
    uint64_t vpages_limit = skv_get_buffer_pages(raw_ctx, buf_id);
    uint64_t max_phys = skv_max_phys_pages(raw_ctx);
    if (page_sz == 0 || (page_sz % 8) != 0 || vpages_limit == 0 || max_phys == 0) {
      throw std::runtime_error("cow_copy_and_remap invalid context or buffer");
    }
    // Validate ALL indices upfront before mutating any mapping or launching any GPU copy.
    for (size_t i = 0; i < src_vpages.size(); ++i) {
      if (src_vpages[i] >= vpages_limit) {
        throw std::invalid_argument("cow_copy_and_remap virtual page out of bounds");
      }
      if (dst_phys_pages[i] >= max_phys) {
        throw std::invalid_argument("cow_copy_and_remap destination physical page out of bounds");
      }
      if (!old_phys_pages.empty() && old_phys_pages[i] >= max_phys) {
        throw std::invalid_argument("cow_copy_and_remap old physical page out of bounds");
      }
    }
    // Materialize and synchronize any pending GPU writes into old shared pages before CoW cloning.
    mx::array src_eval = src_arr;
    src_eval.eval();
    skv_mlx_synchronize_gpu();

    auto s = mx::default_stream(mx::Device::gpu);
    uint32_t page_u64s = static_cast<uint32_t>(page_sz / 8);

    void* staging_retained = skv_retain_cow_staging_ptr(raw_ctx);
    if (!staging_retained) throw std::runtime_error("skv_retain_cow_staging_ptr failed");
    skv_retain_ctx(raw_ctx);
    g_live_sparse_arrays.fetch_add(1, std::memory_order_acq_rel);
    mx::allocator::Buffer sbuf(staging_retained);
    mx::allocator::Data sdata(sbuf, [staging_retained, raw_ctx](mx::allocator::Buffer) {
      g_live_sparse_arrays.fetch_sub(1, std::memory_order_acq_rel);
      skv_release_retained_ptr(staging_retained);
      skv_release_ctx(raw_ctx);
    });
    mx::array staging_arr(
        std::move(sdata),
        mx::Shape({static_cast<int32_t>(kCowStagingPages * page_u64s)}),
        mx::uint64);

    struct StagingUnmapGuard {
      void* ctx;
      size_t staged_n = 0;
      void unmap_now() noexcept {
        if (staged_n > 0) {
          size_t cnt = staged_n;
          staged_n = 0;
          try {
            skv_mlx_synchronize_gpu();
            skv_cow_unmap_staging(ctx, cnt);
          } catch (...) {
          }
        }
      }
      ~StagingUnmapGuard() { unmap_now(); }
    } staging_guard{raw_ctx, 0};

    size_t remapped_count = 0;
    try {
      for (size_t off = 0; off < src_vpages.size(); off += kCowStagingPages) {
        size_t n = std::min(static_cast<size_t>(kCowStagingPages), src_vpages.size() - off);
        std::vector<uint32_t> vp32(n);
        for (size_t i = 0; i < n; ++i) {
          vp32[i] = static_cast<uint32_t>(src_vpages[off + i]);
        }
        int32_t rc = skv_cow_map_staging(raw_ctx, dst_phys_pages.data() + off, n);
        if (rc == 0) {
          staging_guard.staged_n = n;
        }
        check_map_rc("skv_cow_map_staging", rc);

        mx::array vp_arr(vp32.data(), mx::Shape({static_cast<int32_t>(n)}), mx::uint32);
        auto prim = std::make_shared<SparseKvCowCopyPrimitive>(
            s, static_cast<uint32_t>(n), static_cast<uint32_t>(vpages_limit), page_u64s);
        auto outs = mx::array::make_arrays(
            {staging_arr.shape()}, {staging_arr.dtype()}, prim, {staging_arr, src_eval, vp_arr});
        outs[0].eval();
        // Ensure GPU copy into cow_staging_buf has 100% completed & flushed before unmap+remap!
        skv_mlx_synchronize_gpu();

        rc = skv_cow_unmap_and_remap(
            raw_ctx, buf_id, src_vpages.data() + off, dst_phys_pages.data() + off, n);
        if (rc == 0) {
          staging_guard.staged_n = 0;
          remapped_count += n;
        } else if (rc == -8) {
          staging_guard.staged_n = 0;
        }
        check_map_rc("skv_cow_unmap_and_remap", rc);
      }
      int32_t frc = skv_alias_fence(raw_ctx);
      check_map_rc("skv_alias_fence(cow)", frc);
    } catch (...) {
      staging_guard.unmap_now();
      if (remapped_count > 0) {
        if (!old_phys_pages.empty()) {
          skv_map_pages(raw_ctx, buf_id, src_vpages.data(), old_phys_pages.data(), remapped_count, 1);
        } else {
          skv_unmap_pages(raw_ctx, buf_id, src_vpages.data(), remapped_count, 1);
        }
      }
      throw;
    }
  }, nb::arg("ctx_ptr"), nb::arg("buf_id"), nb::arg("src_arr"),
     nb::arg("src_vpages"), nb::arg("dst_phys_pages"),
     nb::arg("old_phys_pages") = std::vector<uint64_t>{});

  m.def("wrap_sparse_buffer", [](uintptr_t ctx_ptr, int32_t buf_id,
                                 const std::vector<int32_t>& shape_vec,
                                 const std::string& dtype_str) -> mx::array {
    void* raw_ctx = reinterpret_cast<void*>(ctx_ptr);
    mx::Dtype dt = parse_dtype(dtype_str);
    uint64_t n_elems = 1;
    for (int32_t d : shape_vec) {
      if (d < 0) throw std::invalid_argument("wrap_sparse_buffer negative dimension");
      n_elems *= static_cast<uint64_t>(d);
    }
    uint64_t byte_len = n_elems * static_cast<uint64_t>(dt.size());
    uint64_t cap_bytes = skv_get_buffer_pages(raw_ctx, buf_id) * skv_page_size_bytes(raw_ctx);
    if (cap_bytes == 0 || byte_len > cap_bytes) {
      throw std::invalid_argument(
          "wrap_sparse_buffer shape bytes (" + std::to_string(byte_len) +
          ") exceed virtual buffer capacity (" + std::to_string(cap_bytes) + ")");
    }
    void* retained = skv_retain_buffer_ptr(raw_ctx, buf_id);
    if (!retained) throw std::runtime_error("skv_retain_buffer_ptr failed");
    // Retain ctx so backing MTLHeap slabs strictly outlive every wrapped mx::array view.
    skv_retain_ctx(raw_ctx);
    g_live_sparse_arrays.fetch_add(1, std::memory_order_acq_rel);
    mx::allocator::Buffer buf(retained);
    mx::allocator::Data data(buf, [retained, raw_ctx](mx::allocator::Buffer) {
      g_live_sparse_arrays.fetch_sub(1, std::memory_order_acq_rel);
      skv_release_retained_ptr(retained);
      skv_release_ctx(raw_ctx);
    });
    mx::Shape shape(shape_vec.begin(), shape_vec.end());
    return mx::array(std::move(data), std::move(shape), dt);
  });

  m.def("array_buffer_ptr", [](const mx::array& a) -> uint64_t {
    if (a.status() == mx::array::Status::unscheduled) {
      mx::array copy_a = a;
      copy_a.eval();
      return reinterpret_cast<uint64_t>(copy_a.buffer().ptr());
    }
    return reinterpret_cast<uint64_t>(a.buffer().ptr());
  });

  m.def("scatter_prefill", [](const mx::array& k_dst,
                              std::optional<mx::array> v_dst,
                              const mx::array& k_src,
                              std::optional<mx::array> v_src,
                              const mx::array& slot_ids,
                              uint32_t start_pos,
                              std::optional<mx::array> valid_lens,
                              bool src_is_bthd,
                              bool dst_is_bhtd,
                              bool single_buffer) -> std::tuple<mx::array, std::optional<mx::array>> {
    validate_scatter_kv_shapes(
        k_dst, v_dst, k_src, v_src, slot_ids, src_is_bthd, dst_is_bhtd, single_buffer);
    uint64_t cap = static_cast<uint64_t>(dst_is_bhtd ? k_dst.shape(2) : k_dst.shape(1));
    uint64_t s_len = static_cast<uint64_t>(src_is_bthd ? k_src.shape(1) : k_src.shape(2));
    if (static_cast<uint64_t>(start_pos) + s_len > cap) {
      throw std::invalid_argument("scatter_prefill start_pos + s_len exceeds dst cap");
    }
    auto s = mx::default_stream(mx::Device::gpu);
    auto ks = mx::contiguous(k_src, false, s);
    auto sids = mx::contiguous(slot_ids.dtype() == mx::int32 ? slot_ids : mx::astype(slot_ids, mx::int32, s), false, s);
    bool has_vl = valid_lens.has_value();
    mx::array vl_arr = sids;
    if (has_vl) {
      const auto& v_in = valid_lens.value();
      if (static_cast<size_t>(v_in.size()) != static_cast<size_t>(k_src.shape(0))) {
        throw std::invalid_argument("scatter_prefill valid_lens length mismatch");
      }
      vl_arr = mx::contiguous(v_in.dtype() == mx::int32 ? v_in : mx::astype(v_in, mx::int32, s), false, s);
    }
    auto prim = std::make_shared<SparseKvScatterPrefillPrimitive>(
        s, start_pos, has_vl, src_is_bthd, dst_is_bhtd, single_buffer);
    if (single_buffer) {
      auto outs = mx::array::make_arrays(
          {k_dst.shape()},
          {k_dst.dtype()},
          prim,
          {k_dst, ks, sids, vl_arr});
      return {outs[0], std::nullopt};
    }
    auto vs = mx::contiguous(v_src.value(), false, s);
    auto outs = mx::array::make_arrays(
        {k_dst.shape(), v_dst->shape()},
        {k_dst.dtype(), v_dst->dtype()},
        prim,
        {k_dst, v_dst.value(), ks, vs, sids, vl_arr});
    return {outs[0], outs[1]};
  }, nb::arg("k_dst"), nb::arg("v_dst"), nb::arg("k_src"), nb::arg("v_src"),
     nb::arg("slot_ids"), nb::arg("start_pos"), nb::arg("valid_lens") = std::nullopt,
     nb::arg("src_is_bthd") = false, nb::arg("dst_is_bhtd") = false,
     nb::arg("single_buffer") = false);

  m.def("scatter_decode", [](const mx::array& k_dst,
                             std::optional<mx::array> v_dst,
                             const mx::array& k_src,
                             std::optional<mx::array> v_src,
                             const mx::array& slot_ids,
                             const mx::array& pos_ids,
                             bool src_is_bthd,
                             bool dst_is_bhtd,
                             bool single_buffer) -> std::tuple<mx::array, std::optional<mx::array>> {
    validate_scatter_kv_shapes(
        k_dst, v_dst, k_src, v_src, slot_ids, src_is_bthd, dst_is_bhtd, single_buffer);
    if (static_cast<size_t>(pos_ids.size()) != static_cast<size_t>(k_src.shape(0))) {
      throw std::invalid_argument("sparse KV scatter_decode pos_ids length mismatch");
    }
    auto s = mx::default_stream(mx::Device::gpu);
    auto ks = mx::contiguous(k_src, false, s);
    auto sids = mx::contiguous(slot_ids.dtype() == mx::int32 ? slot_ids : mx::astype(slot_ids, mx::int32, s), false, s);
    auto pids = mx::contiguous(pos_ids.dtype() == mx::int32 ? pos_ids : mx::astype(pos_ids, mx::int32, s), false, s);
    auto prim = std::make_shared<SparseKvScatterDecodePrimitive>(
        s, src_is_bthd, dst_is_bhtd, single_buffer);
    if (single_buffer) {
      auto outs = mx::array::make_arrays(
          {k_dst.shape()},
          {k_dst.dtype()},
          prim,
          {k_dst, ks, sids, pids});
      return {outs[0], std::nullopt};
    }
    auto vs = mx::contiguous(v_src.value(), false, s);
    auto outs = mx::array::make_arrays(
        {k_dst.shape(), v_dst->shape()},
        {k_dst.dtype(), v_dst->dtype()},
        prim,
        {k_dst, v_dst.value(), ks, vs, sids, pids});
    return {outs[0], outs[1]};
  }, nb::arg("k_dst"), nb::arg("v_dst"), nb::arg("k_src"), nb::arg("v_src"),
     nb::arg("slot_ids"), nb::arg("pos_ids"),
     nb::arg("src_is_bthd") = false, nb::arg("dst_is_bhtd") = false,
     nb::arg("single_buffer") = false);

  m.def("alias_fence", [](uintptr_t ctx_ptr, const mx::array& a, const mx::array& b) -> std::tuple<mx::array, mx::array> {
    auto s = mx::default_stream(mx::Device::gpu);
    auto prim = std::make_shared<SparseKvAliasFencePrimitive>(s, reinterpret_cast<void*>(ctx_ptr));
    auto outs = mx::array::make_arrays(
        {a.shape(), b.shape()},
        {a.dtype(), b.dtype()},
        prim,
        {a, b});
    return {outs[0], outs[1]};
  });

  m.def("alias_fence_eager", [](uintptr_t ctx_ptr) {
    int32_t rc = skv_alias_fence(reinterpret_cast<void*>(ctx_ptr));
    check_map_rc("skv_alias_fence", rc);
  });
}
"""


# ---------------------------------------------------------------------------
# Strict Option Validation & Capabilities / On-Demand Native Build
# ---------------------------------------------------------------------------


def validate_use_placement_sparse(value: Any) -> bool | Literal["auto"]:
    """Strictly validate `use_placement_sparse` in `{False, True, 'auto'}` (fail closed)."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm == "auto":
            return "auto"
    raise ValueError(
        f"use_placement_sparse must be False, True, or 'auto', got {value!r}"
    )


@dataclass(frozen=True)
class SparseKvCapabilities:
    """Hardware & build capabilities for Metal 4 Placement Sparse KV caches."""

    available: bool
    platform: str
    supports_placement_sparse: bool
    same_as_default_device: bool
    page_size_bytes: int
    mlx_version: str | None
    reason: str


class _SparseNativeBackend(Protocol):
    """Protocol implemented by `_fast_sparse_kv_ext` and pure-CPU test mocks."""

    def create_ctx(self, max_phys_pages: int, slab_pages: int = DEFAULT_SLAB_PAGES) -> int: ...
    def destroy_ctx(self, ctx_ptr: int) -> None: ...
    def destroy_ctx_nosync(self, ctx_ptr: int) -> None: ...
    def supports_placement_sparse(self, ctx_ptr: int) -> bool: ...
    def same_as_default_device(self, ctx_ptr: int) -> bool: ...
    def page_size_bytes(self, ctx_ptr: int) -> int: ...
    def heap_size_bytes(self, ctx_ptr: int) -> int: ...
    def allocated_slab_count(self, ctx_ptr: int) -> int: ...
    def release_slab(self, ctx_ptr: int, slab_id: int, sync_reclaim: bool) -> None: ...
    def sweep_reclaims(self, ctx_ptr: int, sync_wait: bool) -> int: ...
    def alloc_virtual_buffer(self, ctx_ptr: int, n_pages: int) -> tuple[int, int, int]: ...
    def release_virtual_buffer(self, ctx_ptr: int, buf_id: int) -> None: ...
    def map_pages(
        self, ctx_ptr: int, buf_id: int, vp: Sequence[int], pp: Sequence[int], sync_mode: int
    ) -> None: ...
    def commit_map_fence(self, ctx_ptr: int) -> None: ...
    def begin_unmap_fence(self, ctx_ptr: int) -> None: ...
    def unmap_pages(self, ctx_ptr: int, buf_id: int, vp: Sequence[int], sync_mode: int) -> None: ...
    def cow_copy_and_remap(
        self,
        ctx_ptr: int,
        buf_id: int,
        src_arr: Any,
        src_vpages: Sequence[int],
        dst_phys_pages: Sequence[int],
        old_phys_pages: Sequence[int] = (),
    ) -> None: ...
    def wrap_sparse_buffer(
        self, ctx_ptr: int, buf_id: int, shape: Sequence[int], dtype_name: str
    ) -> Any: ...
    def scatter_prefill(
        self,
        k_dst: Any,
        v_dst: Any,
        k_src: Any,
        v_src: Any,
        slot_ids: Any,
        start_pos: int,
        valid_lens: Any | None = None,
        *, src_is_bthd: bool = False, dst_is_bhtd: bool = False, single_buffer: bool = False,
    ) -> tuple[Any, Any]: ...
    def scatter_decode(
        self, k_dst: Any, v_dst: Any, k_src: Any, v_src: Any, slot_ids: Any, pos_ids: Any,
        *, src_is_bthd: bool = False, dst_is_bhtd: bool = False, single_buffer: bool = False,
    ) -> tuple[Any, Any]: ...
    def alias_fence(self, ctx_ptr: int, a: Any, b: Any) -> tuple[Any, Any]: ...
    def alias_fence_eager(self, ctx_ptr: int) -> None: ...


_BUILD_LOCK = threading.Lock()
_CACHED_EXT: Any | None = None
_CACHED_EXT_ERR: str | None = None
_CACHED_CAPS: SparseKvCapabilities | None = None


def _cache_root() -> Path:
    env_dir = os.environ.get("FAST_SILICON_SPARSE_KV_CACHE_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    return Path.home() / ".cache" / "fast-silicon" / "sparse_kv"


def _is_valid_nanobind_dir(path: Path) -> bool:
    return (
        (path / "include" / "nanobind" / "nanobind.h").is_file()
        and (path / "src" / "nb_combined.cpp").is_file()
        and (path / "ext" / "robin_map" / "include" / "tsl" / "robin_hash.h").is_file()
    )


def _mlx_nanobind_abi_version(mlx_core_so: Path) -> int | None:
    """Extract `v<N>` from `mlx.core`'s embedded `nanobind_system_..._v<N>` ABI tag."""
    try:
        blob = mlx_core_so.read_bytes()
    except OSError:
        return None
    m = re.search(rb"nanobind_[A-Za-z0-9_]+_v(\d+)\b", blob)
    if not m:
        return None
    return int(m.group(1))


def _nanobind_headers_abi_version(nb_dir: Path) -> int | None:
    hdr = nb_dir / "src" / "nb_internals.h"
    if not hdr.is_file():
        return None
    try:
        text = hdr.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    m = re.search(r"#\s*define\s+NB_INTERNALS_VERSION\s+(\d+)", text)
    return int(m.group(1)) if m else None


def _discover_nanobind_dir(*, target_abi: int | None = None) -> tuple[Path | None, list[int]]:
    """Locate offline nanobind headers matching `target_abi`, returning `(match, mismatched_abis)`."""
    candidates: list[Path] = []
    env_nb = os.environ.get("FAST_SILICON_NANOBIND_DIR", "").strip()
    if env_nb:
        p = Path(env_nb).expanduser()
        candidates.extend((p, p / "nanobind"))

    spec = importlib.util.find_spec("nanobind")
    if spec is not None and spec.submodule_search_locations:
        for loc in spec.submodule_search_locations:
            candidates.append(Path(loc))

    cache_nb = _cache_root() / "nanobind"
    candidates.extend((cache_nb, cache_nb / "nanobind"))

    for uv_cache in (
        Path.home() / ".cache" / "uv",
        Path.home() / "Library" / "Caches" / "uv",
    ):
        if uv_cache.is_dir():
            for hdr in sorted(uv_cache.glob("archive-v0/*/nanobind/include/nanobind/nanobind.h")):
                candidates.append(hdr.parent.parent.parent)

    mismatched: list[int] = []
    seen: set[Path] = set()
    for cand in candidates:
        try:
            rcand = cand.resolve()
        except OSError:
            continue
        if rcand in seen or not _is_valid_nanobind_dir(rcand):
            continue
        seen.add(rcand)
        hdr_abi = _nanobind_headers_abi_version(rcand)
        if target_abi is not None and hdr_abi is not None and hdr_abi != target_abi:
            mismatched.append(hdr_abi)
            continue
        return rcand, mismatched
    return None, mismatched


def _load_or_build_native_ext() -> tuple[Any | None, str]:
    """Load cached `_fast_sparse_kv_ext` or compile it on demand against stock MLX (zero MLX fork)."""
    global _CACHED_EXT, _CACHED_EXT_ERR
    if _CACHED_EXT is not None:
        return _CACHED_EXT, "ok"
    if _CACHED_EXT_ERR is not None:
        return None, _CACHED_EXT_ERR

    with _BUILD_LOCK:
        if _CACHED_EXT is not None:
            return _CACHED_EXT, "ok"
        if _CACHED_EXT_ERR is not None:
            return None, _CACHED_EXT_ERR

        if sys.platform != "darwin" or platform.machine() != "arm64":
            _CACHED_EXT_ERR = f"placement sparse requires macOS arm64 (found {sys.platform}/{platform.machine()})"
            return None, _CACHED_EXT_ERR

        try:
            import mlx.core as mx
        except Exception as exc:
            _CACHED_EXT_ERR = f"mlx.core unavailable: {exc}"
            return None, _CACHED_EXT_ERR

        if not (mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu):
            _CACHED_EXT_ERR = "MLX Metal GPU device unavailable"
            return None, _CACHED_EXT_ERR

        mlx_core_so = Path(mx.__file__).resolve()
        mlx_root = mlx_core_so.parent
        mlx_inc = mlx_root / "include"
        mlx_metal_cpp = mlx_inc / "metal_cpp"
        mlx_lib = mlx_root / "lib"
        if not (mlx_inc / "mlx" / "array.h").is_file() or not (mlx_lib / "libmlx.dylib").is_file():
            _CACHED_EXT_ERR = "installed MLX package does not expose C++ headers or libmlx.dylib"
            return None, _CACHED_EXT_ERR

        mlx_nb_ver = _mlx_nanobind_abi_version(mlx_core_so)
        ext_cpp = _EXT_CPP_TEMPLATE.replace("__SPARSE_SCATTER_MSL__", SPARSE_SCATTER_MSL_SOURCE)
        py_inc = sysconfig.get_path("include")
        ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
        mlx_ver = str(getattr(mx, "__version__", "unknown"))

        # Include `str(mlx_lib)` (for `-Wl,-rpath`) and `mlx_nb_ver`, NOT `hdr_nb_ver`,
        # so an already-compiled cached `.so` loads cleanly with ZERO nanobind env vars!
        hasher = hashlib.sha256()
        for part in (
            _MLX_STREAM_SHIM_H,
            _MLX_STREAM_SHIM_CPP,
            _SPARSE_KV_BRIDGE_MM,
            ext_cpp,
            mlx_ver,
            str(mlx_lib),
            sys.version,
            str(mlx_nb_ver),
            ext_suffix,
        ):
            hasher.update(part.encode("utf-8"))
            hasher.update(b"\0")
        build_key = hasher.hexdigest()[:16]

        cache_dir = _cache_root() / f"build_{build_key}"
        so_path = cache_dir / f"_fast_sparse_kv_ext{ext_suffix}"

        # Check pre-built cache BEFORE requiring nanobind build headers!
        if not so_path.is_file():
            nb_dir, mismatched_abis = _discover_nanobind_dir(target_abi=mlx_nb_ver)
            if nb_dir is None:
                if mismatched_abis:
                    _CACHED_EXT_ERR = (
                        f"nanobind ABI mismatch: mlx.core uses internals v{mlx_nb_ver}, "
                        f"discovered headers only had v{sorted(set(mismatched_abis))}"
                    )
                else:
                    _CACHED_EXT_ERR = (
                        "nanobind build headers not found (cold-cache bootstrap requires "
                        f"nanobind matching MLX ABI v{mlx_nb_ver}, e.g. `nanobind==3.1.0` for v22 "
                        "on macOS arm64, or setting FAST_SILICON_NANOBIND_DIR; subsequent runs "
                        "load the cached `.so` with no nanobind env var)"
                    )
                return None, _CACHED_EXT_ERR

            cache_dir.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=str(cache_dir), prefix="tmp_build_") as tmp_s:
                tmp_dir = Path(tmp_s)
                (tmp_dir / "mlx_stream_shim.h").write_text(_MLX_STREAM_SHIM_H, encoding="utf-8")
                (tmp_dir / "mlx_stream_shim.cpp").write_text(_MLX_STREAM_SHIM_CPP, encoding="utf-8")
                (tmp_dir / "sparse_kv_bridge.mm").write_text(_SPARSE_KV_BRIDGE_MM, encoding="utf-8")
                (tmp_dir / "_fast_sparse_kv_ext.cpp").write_text(ext_cpp, encoding="utf-8")

                nb_inc = nb_dir / "include"
                nb_robin = nb_dir / "ext" / "robin_map" / "include"
                nb_src = nb_dir / "src" / "nb_combined.cpp"

                cmds = [
                    [
                        "clang++",
                        "-std=c++20",
                        "-O2",
                        "-fPIC",
                        "-c",
                        str(tmp_dir / "mlx_stream_shim.cpp"),
                        f"-I{mlx_inc}",
                        f"-I{mlx_metal_cpp}",
                        "-o",
                        str(tmp_dir / "mlx_stream_shim.o"),
                    ],
                    [
                        "clang++",
                        "-std=c++20",
                        "-O2",
                        "-fPIC",
                        "-fobjc-arc",
                        "-ObjC++",
                        "-c",
                        str(tmp_dir / "sparse_kv_bridge.mm"),
                        f"-I{tmp_dir}",
                        "-o",
                        str(tmp_dir / "sparse_kv_bridge.o"),
                    ],
                    [
                        "clang++",
                        "-std=c++20",
                        "-O2",
                        "-fPIC",
                        "-fvisibility=hidden",
                        "-DNB_DOMAIN=mlx",
                        "-DNB_STATIC",
                        "-c",
                        str(nb_src),
                        f"-I{nb_inc}",
                        f"-I{nb_robin}",
                        f"-I{py_inc}",
                        "-o",
                        str(tmp_dir / "nb_combined.o"),
                    ],
                    [
                        "clang++",
                        "-std=c++20",
                        "-O2",
                        "-fPIC",
                        "-fvisibility=hidden",
                        "-DNB_DOMAIN=mlx",
                        "-DNB_STATIC",
                        "-c",
                        str(tmp_dir / "_fast_sparse_kv_ext.cpp"),
                        f"-I{nb_inc}",
                        f"-I{nb_robin}",
                        f"-I{py_inc}",
                        f"-I{mlx_inc}",
                        f"-I{mlx_metal_cpp}",
                        f"-I{tmp_dir}",
                        "-o",
                        str(tmp_dir / "_fast_sparse_kv_ext.o"),
                    ],
                    [
                        "clang++",
                        "-bundle",
                        "-undefined",
                        "dynamic_lookup",
                        str(tmp_dir / "_fast_sparse_kv_ext.o"),
                        str(tmp_dir / "nb_combined.o"),
                        str(tmp_dir / "mlx_stream_shim.o"),
                        str(tmp_dir / "sparse_kv_bridge.o"),
                        f"-L{mlx_lib}",
                        "-lmlx",
                        f"-Wl,-rpath,{mlx_lib}",
                        "-framework",
                        "Metal",
                        "-framework",
                        "Foundation",
                        "-framework",
                        "CoreFoundation",
                        "-o",
                        str(tmp_dir / so_path.name),
                    ],
                ]
                for cmd in cmds:
                    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
                    if proc.returncode != 0:
                        err_tail = (proc.stderr or proc.stdout or "").strip()[-800:]
                        _CACHED_EXT_ERR = f"native sparse_kv build failed ({cmd[0]}): {err_tail}"
                        return None, _CACHED_EXT_ERR

                os.replace(tmp_dir / so_path.name, so_path)

        try:
            loader = importlib.machinery.ExtensionFileLoader("_fast_sparse_kv_ext", str(so_path))
            spec = importlib.util.spec_from_loader("_fast_sparse_kv_ext", loader)
            if spec is None:
                _CACHED_EXT_ERR = f"failed to create module spec for {so_path}"
                return None, _CACHED_EXT_ERR
            mod = importlib.util.module_from_spec(spec)
            loader.exec_module(mod)
        except Exception as exc:
            _CACHED_EXT_ERR = f"failed to load _fast_sparse_kv_ext: {exc}"
            return None, _CACHED_EXT_ERR

        _CACHED_EXT = mod
        return mod, "ok"


def reset_sparse_kv_probe_cache() -> None:
    """Clear cached capability/extension probe state (primarily for tests)."""
    global _CACHED_EXT, _CACHED_EXT_ERR, _CACHED_CAPS
    with _BUILD_LOCK:
        _CACHED_EXT = None
        _CACHED_EXT_ERR = None
        _CACHED_CAPS = None


def live_sparse_array_count() -> int:
    """Return number of live wrapped sparse `mx.array` handles (0 if native ext not loaded)."""
    ext = _CACHED_EXT
    if ext is None:
        return 0
    return int(ext.live_sparse_arrays())


def probe_sparse_kv_capabilities(*, force_refresh: bool = False) -> SparseKvCapabilities:
    """Probe whether Metal 4 Placement Sparse (`MTLSparsePageSize16`) KV caching is usable."""
    global _CACHED_CAPS
    if not force_refresh and _CACHED_CAPS is not None:
        return _CACHED_CAPS

    plat = f"{sys.platform}/{platform.machine()}"
    if force_refresh:
        reset_sparse_kv_probe_cache()

    ext, reason = _load_or_build_native_ext()
    if ext is None:
        caps = SparseKvCapabilities(
            available=False,
            platform=plat,
            supports_placement_sparse=False,
            same_as_default_device=False,
            page_size_bytes=0,
            mlx_version=None,
            reason=reason,
        )
        _CACHED_CAPS = caps
        return caps

    import mlx.core as mx

    mlx_ver = str(getattr(mx, "__version__", "unknown"))
    ctx = ext.create_ctx(0, 0)
    try:
        supported = bool(ext.supports_placement_sparse(ctx))
        same_dev = bool(ext.same_as_default_device(ctx))
        page_sz = int(ext.page_size_bytes(ctx)) if supported else 0
    finally:
        ext.destroy_ctx_nosync(ctx)

    ok = bool(supported and page_sz == SPARSE_PAGE_SIZE_BYTES)
    caps_reason = (
        "ok"
        if ok
        else (
            "MTLDevice does not support placement sparse (requires macOS 26.4+ & Apple9+/Apple10+)"
            if not supported
            else f"unexpected sparse page size {page_sz} != {SPARSE_PAGE_SIZE_BYTES}"
        )
    )
    caps = SparseKvCapabilities(
        available=ok,
        platform=plat,
        supports_placement_sparse=supported,
        same_as_default_device=same_dev,
        page_size_bytes=page_sz,
        mlx_version=mlx_ver,
        reason=caps_reason,
    )
    _CACHED_CAPS = caps
    return caps


def is_sparse_kv_available() -> bool:
    """Return True iff Metal 4 `MTLSparsePageSize16` placement-sparse KV caching is available."""
    return probe_sparse_kv_capabilities().available


# ---------------------------------------------------------------------------
# Growable-Slab Physical Page Pool, Zero-Copy Prefix Handle, & Slot Buffer
# ---------------------------------------------------------------------------


def compute_sparse_kv_geometry(
    cap: int,
    n_kv: int,
    head_dim: int,
    *,
    dtype_bytes: int = 2,
    page_size_bytes: int = SPARSE_PAGE_SIZE_BYTES,
) -> tuple[int, int, int, int]:
    """Compute `(tok_bytes, toks_per_page, cap_aligned, pages_per_slot)` for exact page alignment."""
    if cap <= 0 or n_kv <= 0 or head_dim <= 0 or dtype_bytes <= 0:
        raise ValueError(
            f"Positive geometry required, got cap={cap}, n_kv={n_kv}, head_dim={head_dim}, dtype_bytes={dtype_bytes}"
        )
    tok_bytes = int(n_kv) * int(head_dim) * int(dtype_bytes)
    if page_size_bytes <= 0 or (page_size_bytes % tok_bytes) != 0:
        raise ValueError(
            f"token byte stride ({tok_bytes} B = n_kv={n_kv} * hd={head_dim} * {dtype_bytes}) "
            f"must evenly divide sparse page size ({page_size_bytes} B)"
        )
    toks_per_page = int(page_size_bytes) // tok_bytes
    pages_per_slot = (int(cap) + toks_per_page - 1) // toks_per_page
    cap_aligned = pages_per_slot * toks_per_page
    return tok_bytes, toks_per_page, cap_aligned, pages_per_slot


def _as_strict_int(value: Any, label: str) -> int:
    """Convert an exact integer (including `operator.index` types like `np.int64`) to `int`.

    Rejects `bool`, `np.bool_`, `float`, and `str` with `ValueError` without importing `numpy`.
    """
    if isinstance(value, bool):
        raise ValueError(f"{label} must be an int, got {value!r}")
    try:
        return int(operator.index(value))
    except TypeError as exc:
        raise ValueError(f"{label} must be an int, got {value!r}") from exc


class SparseKvPagePool:
    """Growable/shrinkable slabbed `MTLHeapTypePlacement` (`MTLSparsePageSize16`) page pool.

    Allocates `0 B` of physical Metal heap at construction, lazily materializing `slab_pages`
    (default `1024` pages = `16 MiB`) placement heaps on demand and automatically releasing
    empty slabs back to XNU once all pages in a slab drop to `refcount == 0`.
    """

    @staticmethod
    def _validate_low_watermark(value: int | None) -> int | None:
        if value is None:
            return None
        wm = _as_strict_int(value, "deferred_unmap_low_watermark")
        if wm < 0:
            raise ValueError(f"deferred_unmap_low_watermark must be non-negative, got {wm}")
        return wm

    def __init__(
        self,
        *,
        max_phys_pages: int | None = None,
        budget_bytes: int | None = None,
        slab_pages: int = DEFAULT_SLAB_PAGES,
        keep_warm_slabs: int = 0,
        deferred_unmap_low_watermark: int | None = None,
        page_size_bytes: int = SPARSE_PAGE_SIZE_BYTES,
        backend: _SparseNativeBackend | None = None,
    ) -> None:
        if page_size_bytes <= 0 or (page_size_bytes % 4096) != 0:
            raise ValueError(f"page_size_bytes must be a positive multiple of 4096, got {page_size_bytes}")
        if max_phys_pages is None and budget_bytes is None:
            raise ValueError("Specify either `max_phys_pages` or `budget_bytes`")
        if max_phys_pages is None:
            assert budget_bytes is not None
            if int(budget_bytes) < page_size_bytes:
                raise ValueError(f"budget_bytes={budget_bytes} must be >= {page_size_bytes}")
            eff_pages = int(budget_bytes) // int(page_size_bytes)
        else:
            eff_pages = int(max_phys_pages)
        if eff_pages <= 0:
            raise ValueError(f"max_phys_pages must be positive, got {eff_pages}")
        if int(slab_pages) <= 0:
            raise ValueError(f"slab_pages must be positive, got {slab_pages}")
        eff_slab_pages = min(int(slab_pages), eff_pages)

        if backend is None:
            caps = probe_sparse_kv_capabilities()
            if not caps.available:
                raise RuntimeError(f"Placement sparse KV unavailable: {caps.reason}")
            ext, err = _load_or_build_native_ext()
            if ext is None:
                raise RuntimeError(f"Placement sparse native backend unavailable: {err}")
            self._backend: _SparseNativeBackend = ext
            self.page_size_bytes: int = caps.page_size_bytes
            self._enforce_thread_affinity: bool = True
        else:
            self._backend = backend
            self.page_size_bytes = int(page_size_bytes)
            self._enforce_thread_affinity = True

        self.max_phys_pages: int = eff_pages
        self.slab_pages: int = eff_slab_pages
        self.num_slabs: int = (eff_pages + eff_slab_pages - 1) // eff_slab_pages
        self.keep_warm_slabs: int = max(0, int(keep_warm_slabs))
        self._deferred_unmap_low_watermark: int | None = self._validate_low_watermark(
            deferred_unmap_low_watermark
        )

        self._ctx: int = int(self._backend.create_ctx(self.max_phys_pages, self.slab_pages))
        if not self._backend.supports_placement_sparse(self._ctx):
            self._backend.destroy_ctx_nosync(self._ctx)
            self._ctx = 0
            raise RuntimeError("Metal device does not support placement sparse buffers")

        actual_page_sz = int(self._backend.page_size_bytes(self._ctx))
        if actual_page_sz > 0:
            self.page_size_bytes = actual_page_sz

        self._lock = threading.RLock()
        self._closed: bool = False
        self._gpu_thread_id: int | None = None
        self._has_uncommitted_fence: bool = False
        self._retired_cross_thread: list[tuple[int, int, list[int], list[int], list[int]]] = []
        # Monotonic counter bumped whenever any physical page transitions refcount 1 -> 2
        # via an unattributed retain (e.g. direct `retain_pages` / `map_aliased_pages`) or on
        # `close()`, invalidating cached O(1) writable windows across attached slot buffers.
        self._retain_epoch: int = 0
        self._vbuf_pages: dict[int, int] = {}
        self._slot_buffers: weakref.WeakSet[SparseKvSlotBuffer] = weakref.WeakSet()
        self._deferred_pages: int = 0

        # Per-slab LIFO free lists for tight slab packing (avoids fragmenting across slabs).
        self._slab_free: list[list[int]] = []
        self._slab_live_counts: list[int] = [0] * self.num_slabs
        self._slab_materialized: list[bool] = [False] * self.num_slabs
        for s in range(self.num_slabs):
            lo = s * self.slab_pages
            hi = min(self.max_phys_pages, lo + self.slab_pages)
            self._slab_free.append(list(range(hi - 1, lo - 1, -1)))

        self._refcounts: list[int] = [0] * self.max_phys_pages
        self._allocated_pages: int = 0
        self._aliased_pages: int = 0
        self._peak_allocated_pages: int = 0
        self._pending_empty_slabs: set[int] = set()

        self.map_calls: int = 0
        self.unmap_calls: int = 0
        self.pages_mapped_total: int = 0
        self.pages_unmapped_total: int = 0
        self.alias_ops_total: int = 0
        self.alias_fences_total: int = 0
        self.cow_copies_total: int = 0
        self.oom_rejections: int = 0
        self.slabs_reclaimed_total: int = 0
        self.deferred_unmap_skips_total: int = 0
        self.deferred_unmap_reclaims_total: int = 0

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def heap_budget_bytes(self) -> int:
        return self.max_phys_pages * self.page_size_bytes

    @property
    def allocated_heap_bytes(self) -> int:
        with self._lock:
            if self._closed or self._ctx == 0:
                return 0
            return int(self._backend.heap_size_bytes(self._ctx))

    @property
    def allocated_slab_count(self) -> int:
        with self._lock:
            if self._closed or self._ctx == 0:
                return 0
            return int(self._backend.allocated_slab_count(self._ctx))

    @property
    def allocated_phys_pages(self) -> int:
        with self._lock:
            return self._allocated_pages

    @property
    def free_phys_pages(self) -> int:
        with self._lock:
            return self.max_phys_pages - self._allocated_pages

    @property
    def physical_mapped_bytes(self) -> int:
        with self._lock:
            return self._allocated_pages * self.page_size_bytes

    @property
    def gpu_thread_id(self) -> int | None:
        return self._gpu_thread_id

    @property
    def has_uncommitted_fence(self) -> bool:
        with self._lock:
            return self._has_uncommitted_fence

    @property
    def pending_cross_thread_retirements(self) -> int:
        with self._lock:
            return len(self._retired_cross_thread)

    @property
    def deferred_phys_pages(self) -> int:
        """Physical pages currently kept mapped on reset slots pending reuse or reclamation."""
        with self._lock:
            return self._deferred_pages

    @property
    def deferred_unmap_low_watermark(self) -> int | None:
        """Minimum `free_phys_pages` required to defer unmapping `refcount == 1` pages on reset (`None` disables)."""
        with self._lock:
            return self._deferred_unmap_low_watermark

    @deferred_unmap_low_watermark.setter
    def deferred_unmap_low_watermark(self, value: int | None) -> None:
        wm = self._validate_low_watermark(value)
        with self._lock:
            self._deferred_unmap_low_watermark = wm

    def _register_slot_buffer(self, sb: SparseKvSlotBuffer) -> None:
        with self._lock:
            if not self._closed:
                self._slot_buffers.add(sb)

    def _unregister_slot_buffer(self, sb: SparseKvSlotBuffer) -> None:
        with self._lock:
            self._slot_buffers.discard(sb)

    def _validate_vbuf_pages_locked(
        self, fn_name: str, buf_id: int, virt_pages: Sequence[int]
    ) -> tuple[int, list[int]]:
        bid = _as_strict_int(buf_id, f"{fn_name}: virtual buffer id")
        limit = self._vbuf_pages.get(bid)
        if limit is None:
            raise ValueError(f"{fn_name}: invalid or released virtual buffer id {bid}")
        v_list: list[int] = []
        for raw_v in virt_pages:
            v = _as_strict_int(raw_v, f"{fn_name}: virtual page index")
            if v < 0 or v >= limit:
                raise ValueError(
                    f"{fn_name}: virtual page index {v} out of bounds for buffer {bid} (limit={limit})"
                )
            v_list.append(v)
        return bid, v_list

    def _require_open(self) -> None:
        if self._closed or self._ctx == 0:
            raise RuntimeError("SparseKvPagePool is closed")

    def _check_gpu_thread(self, op_name: str) -> None:
        """Bind to the owning MLX GPU thread on first GPU op and reject cross-thread calls."""
        if not self._enforce_thread_affinity:
            return
        cur = threading.get_ident()
        if self._gpu_thread_id is None:
            self._gpu_thread_id = cur
            return
        if cur != self._gpu_thread_id:
            raise RuntimeError(
                f"SparseKvPagePool.{op_name} called from thread {cur}, but pool is bound to "
                f"MLX GPU thread {self._gpu_thread_id}; MLX Metal CommandEncoders are thread-local"
            )

    def _flush_empty_slabs_locked(self, *, sync: bool = False) -> int:
        """Release materialized slabs whose live page count dropped to 0."""
        if not self._pending_empty_slabs or self._closed or self._ctx == 0:
            return 0
        # Never release warm slabs above keep_warm_slabs threshold unless sync=True explicit trim.
        reclaimed = 0
        cands = sorted(self._pending_empty_slabs, reverse=True)
        mat_empty = [s for s in cands if self._slab_live_counts[s] == 0 and self._slab_materialized[s]]
        keep_n = 0 if sync else self.keep_warm_slabs
        to_drop = mat_empty[keep_n:] if len(mat_empty) > keep_n else []
        for s in cands:
            if self._slab_live_counts[s] > 0 or not self._slab_materialized[s]:
                self._pending_empty_slabs.discard(s)
        for s in to_drop:
            self._backend.release_slab(self._ctx, s, bool(sync))
            self._slab_materialized[s] = False
            self._pending_empty_slabs.discard(s)
            self.slabs_reclaimed_total += 1
            reclaimed += 1
        return reclaimed

    def _reclaim_deferred_from_buffers_locked(
        self,
        targets: Sequence[tuple[SparseKvSlotBuffer, Sequence[int] | None]],
        *,
        target_free_pages: int | None,
        deferred_fence: bool,
        flush_slabs: bool = True,
    ) -> int:
        """Unmap and release deferred-unmap K/V page pairs with one batched unmap fence."""
        if self._closed or self._ctx == 0 or self._deferred_pages <= 0:
            return 0
        need_free: int | None = None
        if target_free_pages is not None:
            cur_free = self.max_phys_pages - self._allocated_pages
            if cur_free >= int(target_free_pages):
                return 0
            need_free = int(target_free_pages) - cur_free

        plan: list[tuple[SparseKvSlotBuffer, list[tuple[int, int]], list[int], list[int]]] = []
        seen_keys: set[tuple[int, int, int]] = set()
        expected_free = 0
        refcounts = self._refcounts
        done = False
        for sb, slot_ids in targets:
            if done or sb._closed or sb._deferred_page_pairs <= 0:
                continue
            sb_id = id(sb)
            sids = range(sb.b_slots) if slot_ids is None else slot_ids
            sb_pairs: list[tuple[int, int]] = []
            k_vpages: list[int] = []
            v_vpages: list[int] = []
            for sid in sids:
                dset = sb._slot_deferred_pages[sid]
                if not dset:
                    continue
                k_row = sb._slot_k_pages[sid]
                v_row = sb._slot_v_pages[sid]
                # Reclaim higher-offset tail pages first so lower prefix offsets stay warm for reuse.
                for lp in sorted(dset, reverse=True):
                    key = (sb_id, sid, lp)
                    if key in seen_keys:
                        continue
                    seen_keys.add(key)
                    kp = k_row[lp]
                    vp = v_row[lp]
                    vpage = sb._virt_page(sid, lp)
                    sb_pairs.append((sid, lp))
                    if kp is not None:
                        k_vpages.append(vpage)
                        if need_free is not None and refcounts[kp] == 1:
                            expected_free += 1
                    if vp is not None:
                        v_vpages.append(vpage)
                        if need_free is not None and refcounts[vp] == 1:
                            expected_free += 1
                    if need_free is not None and expected_free >= need_free:
                        done = True
                        break
                if done:
                    break
            if sb_pairs:
                if k_vpages:
                    self._validate_vbuf_pages_locked("reclaim_deferred_pages", sb._k_buf_id, k_vpages)
                if v_vpages:
                    self._validate_vbuf_pages_locked("reclaim_deferred_pages", sb._v_buf_id, v_vpages)
                plan.append((sb, sb_pairs, k_vpages, v_vpages))

        if not plan:
            return 0

        self._check_gpu_thread("reclaim_deferred_pages")
        need_gpu_unmap = any(kvp or vvp for _, _, kvp, vvp in plan)
        if need_gpu_unmap:
            self._backend.begin_unmap_fence(self._ctx)
            self._has_uncommitted_fence = True

        all_rel: list[int] = []
        reclaimed_unmapped = 0
        try:
            for sb, sb_pairs, k_vpages, v_vpages in plan:
                if k_vpages:
                    self._backend.unmap_pages(self._ctx, sb._k_buf_id, k_vpages, 2)
                    self._has_uncommitted_fence = True
                    self.unmap_calls += 1
                    self.pages_unmapped_total += len(k_vpages)
                for sid, lp in sb_pairs:
                    kp = sb._slot_k_pages[sid][lp]
                    if kp is not None:
                        sb._slot_k_pages[sid][lp] = None
                        sb._mapped_k_count -= 1
                        all_rel.append(kp)
                        reclaimed_unmapped += 1
                        if lp in sb._slot_deferred_pages[sid]:
                            self._deferred_pages = max(0, self._deferred_pages - 1)
                    sb._invalidate_slot_range(sid, lp, lp + 1)
                if v_vpages:
                    self._backend.unmap_pages(self._ctx, sb._v_buf_id, v_vpages, 2)
                    self._has_uncommitted_fence = True
                    self.unmap_calls += 1
                    self.pages_unmapped_total += len(v_vpages)
                for sid, lp in sb_pairs:
                    vp = sb._slot_v_pages[sid][lp]
                    if vp is not None:
                        sb._slot_v_pages[sid][lp] = None
                        sb._mapped_v_count -= 1
                        all_rel.append(vp)
                        reclaimed_unmapped += 1
                        if lp in sb._slot_deferred_pages[sid]:
                            self._deferred_pages = max(0, self._deferred_pages - 1)
                    if sb._slot_k_pages[sid][lp] is None and sb._slot_v_pages[sid][lp] is None:
                        dset = sb._slot_deferred_pages[sid]
                        if lp in dset:
                            dset.remove(lp)
                            sb._deferred_page_pairs = max(0, sb._deferred_page_pairs - 1)
        finally:
            if reclaimed_unmapped:
                self.deferred_unmap_reclaims_total += reclaimed_unmapped
            if need_gpu_unmap and not deferred_fence and self._has_uncommitted_fence:
                self._backend.commit_map_fence(self._ctx)
                self._has_uncommitted_fence = False
            if all_rel:
                freed = self._release_pages_locked(all_rel, flush_slabs=flush_slabs)
            else:
                freed = 0
        return freed

    def reclaim_deferred_pages(
        self,
        *,
        target_free_pages: int | None = None,
        deferred_fence: bool = False,
    ) -> int:
        """Unmap and release deferred-unmap pages across attached slot buffers (returns freed pages).

        When `target_free_pages` is `None`, reclaims all deferred pages (e.g. on idle or shrink).
        When set, stops once `free_phys_pages >= target_free_pages` (reclaiming tail pages first).
        Must run on the owning GPU thread when deferred pages are present.
        """
        eff_target: int | None = None
        if target_free_pages is not None:
            eff_target = _as_strict_int(target_free_pages, "target_free_pages")
            if eff_target < 0:
                raise ValueError(f"target_free_pages must be non-negative, got {eff_target}")
        with self._lock:
            if self._closed or self._ctx == 0 or self._deferred_pages <= 0:
                return 0
            return self._reclaim_deferred_from_buffers_locked(
                [(sb, None) for sb in list(self._slot_buffers)],
                target_free_pages=eff_target,
                deferred_fence=deferred_fence,
                flush_slabs=True,
            )

    def _reclaim_deferred_for_alloc_locked(self, needed_pages: int) -> None:
        if self._deferred_pages <= 0:
            return
        if self._gpu_thread_id is not None and threading.get_ident() != self._gpu_thread_id:
            return
        avail = self.max_phys_pages - self._allocated_pages
        low_wm = self._deferred_unmap_low_watermark
        target = needed_pages if low_wm is None else max(needed_pages, needed_pages + low_wm)
        if avail >= target:
            return
        # Defer slab flushing until after `_alloc_from_slabs_locked` (or before OOM) so a
        # just-emptied slab is immediately reused without `MTLHeap` release/recreate churn.
        self._reclaim_deferred_from_buffers_locked(
            [(sb, None) for sb in list(self._slot_buffers)],
            target_free_pages=min(target, self.max_phys_pages),
            deferred_fence=self._has_uncommitted_fence,
            flush_slabs=False,
        )

    def trim_empty_slabs(self, *, sync: bool = True, reclaim_deferred: bool = True) -> int:
        """Reclaim deferred-unmap pages (when safe/requested) and empty `MTLHeap` slabs back to XNU."""
        with self._lock:
            if self._closed or self._ctx == 0:
                return 0
            if sync:
                self._check_gpu_thread("trim_empty_slabs")
                if self._has_uncommitted_fence:
                    self._backend.commit_map_fence(self._ctx)
                    self._has_uncommitted_fence = False
                self._drain_retired_if_safe_locked()
                if reclaim_deferred and self._deferred_pages > 0:
                    self._reclaim_deferred_from_buffers_locked(
                        [(sb, None) for sb in list(self._slot_buffers)],
                        target_free_pages=None,
                        deferred_fence=False,
                        flush_slabs=False,
                    )
            elif self._has_uncommitted_fence:
                return 0
            elif reclaim_deferred and self._deferred_pages > 0 and (
                self._gpu_thread_id is None or threading.get_ident() == self._gpu_thread_id
            ):
                self._reclaim_deferred_from_buffers_locked(
                    [(sb, None) for sb in list(self._slot_buffers)],
                    target_free_pages=None,
                    deferred_fence=False,
                    flush_slabs=False,
                )
            for s in range(self.num_slabs):
                if self._slab_materialized[s] and self._slab_live_counts[s] == 0:
                    self._pending_empty_slabs.add(s)
            reclaimed = self._flush_empty_slabs_locked(sync=sync)
            self._backend.sweep_reclaims(self._ctx, bool(sync))
            return reclaimed

    def page_refcount(self, phys_page: int) -> int:
        with self._lock:
            p = int(phys_page)
            if p < 0 or p >= self.max_phys_pages:
                raise ValueError(f"phys_page={p} out of range [0, {self.max_phys_pages})")
            return self._refcounts[p]

    def _alloc_from_slabs_locked(self, n: int) -> list[int]:
        """Internal locked page allocator: packs materialized slabs first before growing new slabs."""
        out: list[int] = []
        rem = n

        def _take_from_slab(s: int) -> None:
            nonlocal rem
            fl = self._slab_free[s]
            while fl and rem > 0:
                p = fl.pop()
                self._refcounts[p] = 1
                self._slab_live_counts[s] += 1
                self._pending_empty_slabs.discard(s)
                out.append(p)
                rem -= 1

        # Pass 1: pack already-materialized slabs first (avoids unnecessary slab fragmentation).
        for s in range(self.num_slabs):
            if rem == 0:
                break
            if self._slab_materialized[s]:
                _take_from_slab(s)
        # Pass 2: materialize fresh slabs on demand.
        for s in range(self.num_slabs):
            if rem == 0:
                break
            if not self._slab_materialized[s] and self._slab_free[s]:
                self._slab_materialized[s] = True
                _take_from_slab(s)

        self._allocated_pages += n
        if self._allocated_pages > self._peak_allocated_pages:
            self._peak_allocated_pages = self._allocated_pages
        return out

    def alloc_pages(self, count: int) -> list[int]:
        """Atomically allocate `count` fresh physical pages (`refcount = 1`), packing active slabs first."""
        n = int(count)
        if n < 0:
            raise ValueError(f"count must be non-negative, got {n}")
        if n == 0:
            return []
        with self._lock:
            self._require_open()
            self._drain_retired_if_safe_locked()
            self._reclaim_deferred_for_alloc_locked(n)
            avail = self.max_phys_pages - self._allocated_pages
            if avail < n:
                if self._pending_empty_slabs and not self._has_uncommitted_fence:
                    self._flush_empty_slabs_locked(sync=False)
                self.oom_rejections += 1
                hint = (
                    f" ({self._deferred_pages} deferred pages await GPU-thread reclaim)"
                    if self._deferred_pages > 0
                    else ""
                )
                raise MemoryError(
                    f"SparseKvPagePool OOM: requested {n} pages ({n * self.page_size_bytes} B), "
                    f"only {avail} free of {self.max_phys_pages}{hint}"
                )
            out = self._alloc_from_slabs_locked(n)
            if self._pending_empty_slabs and not self._has_uncommitted_fence:
                self._flush_empty_slabs_locked(sync=False)
            return out

    def alloc_kv_pages(self, n_pairs: int) -> tuple[list[int], list[int]]:
        """Atomically allocate `n_pairs` K pages and `n_pairs` V pages under a single lock acquisition."""
        n = int(n_pairs)
        if n < 0:
            raise ValueError(f"n_pairs must be non-negative, got {n}")
        if n == 0:
            return [], []
        with self._lock:
            self._require_open()
            self._drain_retired_if_safe_locked()
            self._reclaim_deferred_for_alloc_locked(2 * n)
            avail = self.max_phys_pages - self._allocated_pages
            if avail < 2 * n:
                if self._pending_empty_slabs and not self._has_uncommitted_fence:
                    self._flush_empty_slabs_locked(sync=False)
                self.oom_rejections += 1
                hint = (
                    f" ({self._deferred_pages} deferred pages await GPU-thread reclaim)"
                    if self._deferred_pages > 0
                    else ""
                )
                raise MemoryError(
                    f"SparseKvPagePool OOM: requested {2 * n} pages ({2 * n * self.page_size_bytes} B), "
                    f"only {avail} free of {self.max_phys_pages}{hint}"
                )
            k_phys = self._alloc_from_slabs_locked(n)
            v_phys = self._alloc_from_slabs_locked(n)
            if self._pending_empty_slabs and not self._has_uncommitted_fence:
                self._flush_empty_slabs_locked(sync=False)
            return k_phys, v_phys

    def _retain_pages_locked(self, phys_pages: Sequence[int], *, bump_epoch: bool = True) -> None:
        if not phys_pages:
            return
        self._require_open()
        norm = [int(p) for p in phys_pages]
        for p in norm:
            if p < 0 or p >= self.max_phys_pages or self._refcounts[p] <= 0:
                raise ValueError(f"Cannot retain unallocated physical page {p}")
        newly_aliased = False
        for p in norm:
            prev = self._refcounts[p]
            self._refcounts[p] = prev + 1
            if prev == 1:
                self._aliased_pages += 1
                newly_aliased = True
        if bump_epoch and newly_aliased:
            self._retain_epoch += 1

    def retain_pages(self, phys_pages: Sequence[int]) -> None:
        """Increment refcounts on live physical pages (for zero-copy slot or PrefixTree aliasing)."""
        if not phys_pages:
            return
        with self._lock:
            self._retain_pages_locked(phys_pages, bump_epoch=True)

    def _release_pages_locked(self, phys_pages: Sequence[int], *, flush_slabs: bool = True) -> int:
        if not phys_pages:
            return 0
        counts = Counter(int(p) for p in phys_pages)
        freed = 0
        for p, cnt in counts.items():
            if p < 0 or p >= self.max_phys_pages or self._refcounts[p] < cnt:
                cur = self._refcounts[p] if 0 <= p < self.max_phys_pages else "oob"
                raise ValueError(
                    f"Cannot release physical page {p} {cnt}x with refcount {cur}"
                )
        for p, cnt in counts.items():
            prev = self._refcounts[p]
            nxt = prev - cnt
            self._refcounts[p] = nxt
            if prev >= 2 and nxt <= 1:
                self._aliased_pages = max(0, self._aliased_pages - 1)
            if nxt == 0:
                self._allocated_pages = max(0, self._allocated_pages - 1)
                s = p // self.slab_pages
                self._slab_free[s].append(p)
                self._slab_live_counts[s] = max(0, self._slab_live_counts[s] - 1)
                if self._slab_live_counts[s] == 0 and self._slab_materialized[s]:
                    self._pending_empty_slabs.add(s)
                freed += 1
        if (
            flush_slabs
            and self._pending_empty_slabs
            and not self._has_uncommitted_fence
            and not self._closed
            and self._ctx != 0
        ):
            self._flush_empty_slabs_locked(sync=False)
        return freed

    def release_pages(self, phys_pages: Sequence[int]) -> int:
        """Decrement refcounts on physical pages; return number of pages reclaimed to free list.

        Thread-safe (pure Python refcount accounting; empty slabs are queued and reclaimed
        safely without touching another thread's MLX `CommandEncoder`). While a deferred
        Metal 4 fence is open (`_has_uncommitted_fence`), empty slabs stay pending until
        `commit_map_fence()` (or a non-deferred mapping op) signals `ev_map`.
        """
        if not phys_pages:
            return 0
        with self._lock:
            return self._release_pages_locked(phys_pages, flush_slabs=True)

    def retire_slot_buffer_cross_thread(
        self,
        k_buf_id: int,
        v_buf_id: int,
        k_vpages: list[int],
        v_vpages: list[int],
        rel_pages: list[int],
    ) -> None:
        """Queue an off-thread closed slot buffer for fenced unmap and release on the GPU thread."""
        with self._lock:
            if self._closed or self._ctx == 0:
                return
            self._retired_cross_thread.append(
                (int(k_buf_id), int(v_buf_id), k_vpages, v_vpages, rel_pages)
            )

    def _drain_retired_locked(self) -> int:
        items = self._retired_cross_thread
        if not items or self._closed or self._ctx == 0:
            return 0
        self._retired_cross_thread = []
        need_fence = any(kvp or vvp for _, _, kvp, vvp, _ in items)
        if need_fence:
            self._backend.begin_unmap_fence(self._ctx)
            self._has_uncommitted_fence = True
        try:
            for k_bid, v_bid, kvp, vvp, _ in items:
                if kvp:
                    self._backend.unmap_pages(self._ctx, k_bid, kvp, 2)
                    self._has_uncommitted_fence = True
                    self.unmap_calls += 1
                    self.pages_unmapped_total += len(kvp)
                if vvp:
                    self._backend.unmap_pages(self._ctx, v_bid, vvp, 2)
                    self._has_uncommitted_fence = True
                    self.unmap_calls += 1
                    self.pages_unmapped_total += len(vvp)
        finally:
            if need_fence and self._has_uncommitted_fence:
                self._backend.commit_map_fence(self._ctx)
                self._has_uncommitted_fence = False
        freed = 0
        for k_bid, v_bid, _, _, rel in items:
            if rel:
                freed += self.release_pages(rel)
            self.release_virtual_buffer(k_bid)
            if v_bid >= 0:
                self.release_virtual_buffer(v_bid)
        if self._pending_empty_slabs and not self._has_uncommitted_fence:
            self._flush_empty_slabs_locked(sync=False)
        return freed

    def _drain_retired_if_safe_locked(self) -> int:
        if (
            not self._retired_cross_thread
            or self._closed
            or self._ctx == 0
            or self._has_uncommitted_fence
            or self._gpu_thread_id is None
            or threading.get_ident() != self._gpu_thread_id
        ):
            return 0
        return self._drain_retired_locked()

    def drain_retired_cross_thread(self) -> int:
        """Drain off-thread closed slot buffers on the owning GPU thread with an unmap fence."""
        with self._lock:
            if self._closed or self._ctx == 0 or not self._retired_cross_thread:
                return 0
            self._check_gpu_thread("drain_retired_cross_thread")
            if self._has_uncommitted_fence:
                self._backend.commit_map_fence(self._ctx)
                self._has_uncommitted_fence = False
            return self._drain_retired_locked()

    def alloc_virtual_buffer(self, n_pages: int) -> tuple[int, int, int]:
        with self._lock:
            self._require_open()
            n = int(n_pages)
            bid, alloc_sz, raw_ptr = self._backend.alloc_virtual_buffer(self._ctx, n)
            self._vbuf_pages[int(bid)] = n
            return bid, alloc_sz, raw_ptr

    def release_virtual_buffer(self, buf_id: int) -> None:
        with self._lock:
            if self._closed or self._ctx == 0:
                return
            bid = int(buf_id)
            self._backend.release_virtual_buffer(self._ctx, bid)
            self._vbuf_pages.pop(bid, None)

    def wrap_virtual_buffer(
        self, buf_id: int, shape: Sequence[int], dtype_name: str = "bfloat16"
    ) -> Any:
        with self._lock:
            self._require_open()
            return self._backend.wrap_sparse_buffer(
                self._ctx, int(buf_id), [int(d) for d in shape], str(dtype_name)
            )

    def map_pages(
        self,
        buf_id: int,
        virt_pages: Sequence[int],
        phys_pages: Sequence[int],
        *,
        deferred_fence: bool = False,
    ) -> None:
        if not virt_pages:
            return
        with self._lock:
            self._require_open()
            self._check_gpu_thread("map_pages")
            sync_mode = 2 if deferred_fence else 0
            self._backend.map_pages(
                self._ctx,
                int(buf_id),
                [int(v) for v in virt_pages],
                [int(p) for p in phys_pages],
                sync_mode,
            )
            self.map_calls += 1
            self.pages_mapped_total += len(virt_pages)
            self._has_uncommitted_fence = bool(deferred_fence)
            if not deferred_fence and self._pending_empty_slabs:
                self._flush_empty_slabs_locked(sync=False)

    def commit_map_fence(self) -> None:
        with self._lock:
            self._require_open()
            self._check_gpu_thread("commit_map_fence")
            self._backend.commit_map_fence(self._ctx)
            self._has_uncommitted_fence = False
            if self._pending_empty_slabs and not self._closed and self._ctx != 0:
                self._flush_empty_slabs_locked(sync=False)

    def begin_unmap_fence(self) -> None:
        with self._lock:
            self._require_open()
            self._check_gpu_thread("begin_unmap_fence")
            self._drain_retired_if_safe_locked()
            self._backend.begin_unmap_fence(self._ctx)
            self._has_uncommitted_fence = True

    def unmap_pages(
        self,
        buf_id: int,
        virt_pages: Sequence[int],
        *,
        deferred_fence: bool = False,
    ) -> None:
        if not virt_pages:
            return
        with self._lock:
            self._require_open()
            self._check_gpu_thread("unmap_pages")
            bid, v_list = self._validate_vbuf_pages_locked("unmap_pages", buf_id, virt_pages)
            sync_mode = 2 if deferred_fence else 0
            self._backend.unmap_pages(self._ctx, bid, v_list, sync_mode)
            self.unmap_calls += 1
            self.pages_unmapped_total += len(v_list)
            self._has_uncommitted_fence = bool(deferred_fence)
            if not deferred_fence and self._pending_empty_slabs:
                self._flush_empty_slabs_locked(sync=False)

    def cow_copy_and_remap(
        self,
        buf_id: int,
        src_arr: Any,
        src_vpages: Sequence[int],
        dst_phys_pages: Sequence[int],
        *,
        old_phys_pages: Sequence[int] = (),
    ) -> None:
        """GPU-clone shared physical pages at `src_vpages` onto `dst_phys_pages` and remap."""
        if not src_vpages:
            return
        with self._lock:
            self._require_open()
            self._check_gpu_thread("cow_copy_and_remap")
            self._backend.cow_copy_and_remap(
                self._ctx,
                int(buf_id),
                src_arr,
                [int(v) for v in src_vpages],
                [int(p) for p in dst_phys_pages],
                [int(p) for p in old_phys_pages],
            )
            self._has_uncommitted_fence = False
            self.cow_copies_total += len(src_vpages)
            self.alias_fences_total += 1
            if self._pending_empty_slabs and not self._closed and self._ctx != 0:
                self._flush_empty_slabs_locked(sync=False)

    def scatter_prefill(
        self,
        k_dst: Any,
        v_dst: Any,
        k_src: Any,
        v_src: Any,
        slot_ids: Any,
        start_pos: int,
        *,
        valid_lens: Any | None = None,
        src_is_bthd: bool = False,
        dst_is_bhtd: bool = False,
        single_buffer: bool = False,
    ) -> tuple[Any, Any]:
        with self._lock:
            self._require_open()
            self._check_gpu_thread("scatter_prefill")
        if src_is_bthd or dst_is_bhtd or single_buffer:
            return self._backend.scatter_prefill(
                k_dst, v_dst, k_src, v_src, slot_ids, int(start_pos), valid_lens,
                src_is_bthd=src_is_bthd, dst_is_bhtd=dst_is_bhtd, single_buffer=single_buffer,
            )
        if valid_lens is None:
            return self._backend.scatter_prefill(k_dst, v_dst, k_src, v_src, slot_ids, int(start_pos))
        return self._backend.scatter_prefill(
            k_dst, v_dst, k_src, v_src, slot_ids, int(start_pos), valid_lens
        )

    def scatter_decode(
        self,
        k_dst: Any,
        v_dst: Any,
        k_src: Any,
        v_src: Any,
        slot_ids: Any,
        pos_ids: Any,
        *,
        src_is_bthd: bool = False,
        dst_is_bhtd: bool = False,
        single_buffer: bool = False,
    ) -> tuple[Any, Any]:
        with self._lock:
            self._require_open()
            self._check_gpu_thread("scatter_decode")
        if src_is_bthd or dst_is_bhtd or single_buffer:
            return self._backend.scatter_decode(
                k_dst, v_dst, k_src, v_src, slot_ids, pos_ids,
                src_is_bthd=src_is_bthd, dst_is_bhtd=dst_is_bhtd, single_buffer=single_buffer,
            )
        return self._backend.scatter_decode(k_dst, v_dst, k_src, v_src, slot_ids, pos_ids)

    def alias_fence_arrays(self, k_buf: Any, v_buf: Any) -> tuple[Any, Any]:
        """Insert a lazy GPU-side `MTLSharedEvent` coherency fence (Invariant #3, zero CPU wait)."""
        with self._lock:
            self._require_open()
            self._check_gpu_thread("alias_fence_arrays")
            self.alias_fences_total += 1
            ctx = self._ctx
        return self._backend.alias_fence(ctx, k_buf, v_buf)

    def alias_fence_eager(self) -> None:
        """Insert an eager separate-command-buffer `MTLSharedEvent` fence on MLX's stream."""
        with self._lock:
            self._require_open()
            self._check_gpu_thread("alias_fence_eager")
            self.alias_fences_total += 1
            self._backend.alias_fence_eager(self._ctx)

    def stats(self) -> dict[str, int | float]:
        with self._lock:
            alloc_heap_b = int(self._backend.heap_size_bytes(self._ctx)) if (not self._closed and self._ctx) else 0
            alloc_slabs = int(self._backend.allocated_slab_count(self._ctx)) if (not self._closed and self._ctx) else 0
            return {
                "page_size_bytes": self.page_size_bytes,
                "slab_pages": self.slab_pages,
                "num_slabs": self.num_slabs,
                "allocated_slabs": alloc_slabs,
                "allocated_heap_bytes": alloc_heap_b,
                "slabs_reclaimed_total": self.slabs_reclaimed_total,
                "max_phys_pages": self.max_phys_pages,
                "allocated_phys_pages": self._allocated_pages,
                "peak_allocated_phys_pages": self._peak_allocated_pages,
                "free_phys_pages": self.max_phys_pages - self._allocated_pages,
                "aliased_phys_pages": self._aliased_pages,
                "physical_mapped_bytes": self._allocated_pages * self.page_size_bytes,
                "peak_physical_mapped_bytes": self._peak_allocated_pages * self.page_size_bytes,
                "heap_budget_bytes": self.heap_budget_bytes,
                "utilization": (self._allocated_pages / self.max_phys_pages) if self.max_phys_pages > 0 else 0.0,
                "map_calls": self.map_calls,
                "unmap_calls": self.unmap_calls,
                "pages_mapped_total": self.pages_mapped_total,
                "pages_unmapped_total": self.pages_unmapped_total,
                "alias_ops_total": self.alias_ops_total,
                "alias_fences_total": self.alias_fences_total,
                "cow_copies_total": self.cow_copies_total,
                "oom_rejections": self.oom_rejections,
                "deferred_phys_pages": self._deferred_pages,
                "deferred_unmap_low_watermark": (
                    -1 if self._deferred_unmap_low_watermark is None else self._deferred_unmap_low_watermark
                ),
                "deferred_unmap_skips_total": self.deferred_unmap_skips_total,
                "deferred_unmap_reclaims_total": self.deferred_unmap_reclaims_total,
            }

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._retain_epoch += 1
            self._retired_cross_thread.clear()
            self._vbuf_pages.clear()
            self._slot_buffers.clear()
            self._deferred_pages = 0
            ctx = self._ctx
            self._ctx = 0
            same_thread = (
                self._gpu_thread_id is None or threading.get_ident() == self._gpu_thread_id
            )
        if ctx != 0:
            if same_thread and not sys.is_finalizing():
                self._backend.destroy_ctx(ctx)
            else:
                self._backend.destroy_ctx_nosync(ctx)

    def __del__(self) -> None:
        try:
            ctx = getattr(self, "_ctx", 0)
            if not getattr(self, "_closed", True) and ctx != 0:
                self._closed = True
                self._ctx = 0
                self._backend.destroy_ctx_nosync(ctx)
        except Exception:
            pass

    def __enter__(self) -> SparseKvPagePool:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


class SparsePrefixPagesChunk:
    """Zero-copy `PrefixTree` chunk payload holding retained `SparseKvPagePool` physical page IDs.

    Exposes `.nbytes` for `PrefixTree` RAM-budget accounting and idempotent `.release()`
    invoked automatically on `PrefixTree` eviction, rollback, session reclamation, or `clear()`.
    Ephemeral GPU page IDs are marked `_is_ephemeral_gpu_pages = True` so `PrefixTree` never
    attempts to serialize them to `PrefixDiskStore`.
    """

    _is_ephemeral_gpu_pages: bool = True

    def __init__(
        self,
        pool: SparseKvPagePool,
        *,
        n_tokens: int,
        layer_pages: dict[int, tuple[tuple[int, ...], tuple[int, ...]]],
    ) -> None:
        self._pool: SparseKvPagePool | None = pool
        self.n_tokens: int = int(n_tokens)
        self.layer_pages: dict[int, tuple[tuple[int, ...], tuple[int, ...]]] = {
            int(li): (tuple(int(p) for p in kp), tuple(int(p) for p in vp))
            for li, (kp, vp) in layer_pages.items()
        }
        total_pages = sum(len(kp) + len(vp) for kp, vp in self.layer_pages.values())
        self._nbytes: int = total_pages * int(pool.page_size_bytes)
        self._released: bool = False
        self._lock = threading.Lock()

    @property
    def nbytes(self) -> int:
        return self._nbytes

    @property
    def released(self) -> bool:
        return self._released

    @property
    def pool(self) -> SparseKvPagePool | None:
        return self._pool

    def release(self) -> int:
        """Idempotently release retained physical pages back to the owning `SparseKvPagePool`."""
        with self._lock:
            if self._released:
                return 0
            self._released = True
            pool = self._pool
            self._pool = None
            pages: list[int] = []
            for kp, vp in self.layer_pages.values():
                pages.extend(kp)
                pages.extend(vp)
        if pool is None or pool.closed or not pages:
            return 0
        return pool.release_pages(pages)

    def __del__(self) -> None:
        try:
            if not getattr(self, "_released", True):
                self.release()
        except Exception:
            pass


class SparseKvSlotBuffer:
    """Per-layer sparse KV slots, either paired or a single array supplied as K.

    Head-major slots page-align each head. Their page table groups pages for the
    same token range together, so prefix export, reuse and CoW cover every head.

    Backends `RollingKVCache` with zero-copy wrapped `MTLResourceStorageModePrivate` +
    `MTLSparsePageSize16` buffers, on-demand slabbed page mapping, refcounted cross-slot and
    `PrefixTree` aliasing, mandatory `MTLSharedEvent` alias fencing, and transparent GPU
    Copy-on-Write when writing into shared aliased pages (`refcount > 1`).
    """

    def __init__(
        self,
        pool: SparseKvPagePool,
        *,
        b_slots: int,
        cap: int,
        n_kv: int,
        head_dim: int,
        dtype_name: str = "bfloat16",
        layout: Literal["b_t_h_d", "b_h_t_d"] = "b_t_h_d",
        single_buffer: bool = False,
    ) -> None:
        if layout not in VALID_SPARSE_KV_LAYOUTS:
            raise ValueError(f"Unsupported sparse KV layout: {layout!r}")
        if b_slots <= 0 or n_kv <= 0:
            raise ValueError("b_slots and n_kv must be positive")
        if dtype_name not in VALID_SPARSE_KV_DTYPES:
            raise ValueError(f"Unsupported sparse KV dtype_name: {dtype_name!r}")
        self.pool = pool
        self.b_slots = int(b_slots)
        self.requested_cap = int(cap)
        self.n_kv = int(n_kv)
        self.head_dim = int(head_dim)
        self.dtype_name: str = dtype_name
        self.dtype_bytes = SPARSE_KV_DTYPE_BYTES[dtype_name]
        self.layout = layout
        self.single_buffer = single_buffer
        self._buffer_count = 1 if single_buffer else 2
        self._head_major = layout == "b_h_t_d"
        self._pages_per_group = self.n_kv if self._head_major else 1
        # Writable windows use token groups, regardless of the physical head stride.
        stride, self.toks_per_page, self.cap_aligned, self._groups_per_slot = compute_sparse_kv_geometry(
            self.requested_cap, 1 if self._head_major else self.n_kv, self.head_dim,
            dtype_bytes=self.dtype_bytes, page_size_bytes=pool.page_size_bytes,
        )
        self.tok_bytes = stride * self._pages_per_group
        self.pages_per_slot = self._groups_per_slot * self._pages_per_group
        self.total_virt_pages = self.b_slots * self.pages_per_slot
        axes = (self.n_kv, self.cap_aligned) if self._head_major else (self.cap_aligned, self.n_kv)
        shape = (self.b_slots, *axes, self.head_dim)

        self._closed: bool = True
        self._k_buf_id: int = -1
        self._v_buf_id: int = -1
        self.k_buf: Any = None
        self.v_buf: Any = None
        self._slot_k_pages: list[list[int | None]] = []
        self._slot_v_pages: list[list[int | None]] = []
        self._slot_deferred_pages: list[set[int]] = []
        self._deferred_page_pairs: int = 0
        # Per-slot O(1) contiguous writable mapped page window `[lo, hi)`:
        # for every `lp` with `lo <= lp < hi`, both K and V at `(sid, lp)` are mapped,
        # active (not deferred-unmap), and strictly private (`refcount == 1`), provided
        # `self._seen_retain_epoch == self.pool._retain_epoch` and `not self._closed`.
        n_win = max(0, self.b_slots)
        self._slot_writable_page_lo: list[int] = [0] * n_win
        self._slot_mapped_page_hi: list[int] = [0] * n_win
        self._window_version: int = 0
        self._seen_retain_epoch: int = pool._retain_epoch
        self._mapped_k_count: int = 0
        self._mapped_v_count: int = 0
        self._needs_alias_fence: bool = False

        self._k_buf_id, self._k_virt_alloc_bytes, self._k_raw_ptr = pool.alloc_virtual_buffer(
            self.total_virt_pages
        )
        self._v_virt_alloc_bytes = 0
        try:
            if not single_buffer:
                self._v_buf_id, self._v_virt_alloc_bytes, self._v_raw_ptr = pool.alloc_virtual_buffer(
                    self.total_virt_pages
                )
            self.k_buf = pool.wrap_virtual_buffer(self._k_buf_id, shape, dtype_name=dtype_name)
            if not single_buffer:
                self.v_buf = pool.wrap_virtual_buffer(self._v_buf_id, shape, dtype_name=dtype_name)
        except Exception:
            self.k_buf = self.v_buf = None
            pool.release_virtual_buffer(self._k_buf_id)
            if self._v_buf_id >= 0:
                pool.release_virtual_buffer(self._v_buf_id)
            self._k_buf_id = self._v_buf_id = -1
            raise

        self._slot_k_pages = [[None] * self.pages_per_slot for _ in range(self.b_slots)]
        self._slot_v_pages = [[None] * self.pages_per_slot for _ in range(self.b_slots)]
        self._slot_deferred_pages = [set() for _ in range(self.b_slots)]
        self._seen_retain_epoch = pool._retain_epoch
        self._closed = False
        pool._register_slot_buffer(self)

    @property
    def virtual_reserved_bytes(self) -> int:
        return self._buffer_count * self.total_virt_pages * self.pool.page_size_bytes

    @property
    def virtual_allocated_bytes(self) -> int:
        return self._k_virt_alloc_bytes + self._v_virt_alloc_bytes

    def physical_mapped_bytes(self, *, deduplicate_aliases: bool = True) -> int:
        """Return physical bytes mapped by this layer (deduplicating aliased physical pages by default)."""
        if deduplicate_aliases:
            uniq: set[int] = set()
            for row in self._slot_k_pages:
                for p in row:
                    if p is not None:
                        uniq.add(p)
            for row in self._slot_v_pages:
                for p in row:
                    if p is not None:
                        uniq.add(p)
            return len(uniq) * self.pool.page_size_bytes
        return (self._mapped_k_count + self._mapped_v_count) * self.pool.page_size_bytes

    def _count_deferred_phys_pages(self) -> int:
        if self._deferred_page_pairs <= 0:
            return 0
        total = 0
        for sid, dset in enumerate(self._slot_deferred_pages):
            if not dset:
                continue
            k_row = self._slot_k_pages[sid]
            v_row = self._slot_v_pages[sid]
            for lp in dset:
                if k_row[lp] is not None:
                    total += 1
                if v_row[lp] is not None:
                    total += 1
        return total

    @property
    def deferred_page_pairs(self) -> int:
        return self._deferred_page_pairs

    @property
    def deferred_phys_pages(self) -> int:
        return self._count_deferred_phys_pages()

    def slot_mapped_pages(self, slot_id: int) -> tuple[int, int]:
        """Return physically mapped `(k_pages, v_pages)` for `slot_id` (including deferred-unmap pages)."""
        sid = self._check_slot(slot_id)
        nk = sum(1 for p in self._slot_k_pages[sid] if p is not None)
        nv = sum(1 for p in self._slot_v_pages[sid] if p is not None)
        return nk, nv

    def slot_deferred_pages(self, slot_id: int) -> tuple[int, int]:
        """Return `(k_pages, v_pages)` currently kept mapped on `slot_id` via deferred unmap."""
        sid = self._check_slot(slot_id)
        dset = self._slot_deferred_pages[sid] if sid < len(self._slot_deferred_pages) else None
        if not dset:
            return 0, 0
        k_row = self._slot_k_pages[sid]
        v_row = self._slot_v_pages[sid]
        dk = sum(1 for lp in dset if k_row[lp] is not None)
        dv = sum(1 for lp in dset if v_row[lp] is not None)
        return dk, dv

    def slot_active_pages(self, slot_id: int) -> tuple[int, int]:
        """Return active (non-deferred) mapped `(k_pages, v_pages)` for `slot_id`."""
        nk, nv = self.slot_mapped_pages(slot_id)
        dk, dv = self.slot_deferred_pages(slot_id)
        return max(0, nk - dk), max(0, nv - dv)

    def _invalidate_all_windows(self) -> None:
        n_win = max(0, self.b_slots)
        self._slot_writable_page_lo = [0] * n_win
        self._slot_mapped_page_hi = [0] * n_win
        self._window_version += 1

    def _invalidate_slot_window(self, sid: int) -> None:
        if self._slot_writable_page_lo[sid] != 0 or self._slot_mapped_page_hi[sid] != 0:
            self._slot_writable_page_lo[sid] = 0
            self._slot_mapped_page_hi[sid] = 0
            self._window_version += 1

    def _invalidate_slot_range(self, sid: int, p0: int, p1: int) -> None:
        if p1 <= p0:
            return
        # Losing even one physical page invalidates its entire token group.
        p0 //= self._pages_per_group
        p1 = (p1 - 1) // self._pages_per_group + 1
        lo = self._slot_writable_page_lo[sid]
        hi = self._slot_mapped_page_hi[sid]
        if lo == hi or p1 <= lo or p0 >= hi:
            return
        if p0 <= lo:
            if p1 >= hi:
                self._slot_writable_page_lo[sid] = 0
                self._slot_mapped_page_hi[sid] = 0
            else:
                self._slot_writable_page_lo[sid] = p1
        elif p1 >= hi:
            self._slot_mapped_page_hi[sid] = p0
        else:
            # Interior invalidation splits [lo, hi); keep higher contiguous tail [p1, hi) for append decode.
            self._slot_writable_page_lo[sid] = p1
        self._window_version += 1

    def _record_writable_span(self, sid: int, p0: int, p1: int) -> None:
        if p1 <= p0:
            return
        lo = self._slot_writable_page_lo[sid]
        hi = self._slot_mapped_page_hi[sid]
        if lo == hi or p1 < lo or p0 > hi:
            if lo != p0 or hi != p1:
                self._slot_writable_page_lo[sid] = p0
                self._slot_mapped_page_hi[sid] = p1
                self._window_version += 1
        else:
            changed = False
            if p0 < lo:
                self._slot_writable_page_lo[sid] = p0
                changed = True
            if p1 > hi:
                self._slot_mapped_page_hi[sid] = p1
                changed = True
            if changed:
                self._window_version += 1

    def _check_slot(self, slot_id: int) -> int:
        sid = int(slot_id)
        if sid < 0 or sid >= self.b_slots:
            raise ValueError(f"slot_id={sid} out of bounds for b_slots={self.b_slots}")
        return sid

    def _virt_page(self, slot_id: int, local_page: int) -> int:
        if self._head_major:
            group, head = divmod(local_page, self.n_kv)
            local_page = head * self._groups_per_slot + group
        return slot_id * self.pages_per_slot + local_page

    def _cow_clone_shared_pages(self, cow_entries: Sequence[tuple[int, int]]) -> int:
        """Clone shared (`refcount > 1`) K/V pages onto fresh private pages via GPU CoW."""
        if not cow_entries:
            return 0
        # Ensure any pending alias fence completes before reading old shared pages.
        self.apply_alias_fence_if_needed()

        k_vpages: list[int] = []
        k_old: list[int] = []
        k_locs: list[tuple[int, int]] = []
        v_vpages: list[int] = []
        v_old: list[int] = []
        v_locs: list[tuple[int, int]] = []

        with self.pool._lock:
            refcounts = self.pool._refcounts
            for sid, lp in cow_entries:
                kp = self._slot_k_pages[sid][lp]
                vp = self._slot_v_pages[sid][lp]
                if kp is not None and refcounts[kp] > 1:
                    k_vpages.append(self._virt_page(sid, lp))
                    k_old.append(kp)
                    k_locs.append((sid, lp))
                if vp is not None and refcounts[vp] > 1:
                    v_vpages.append(self._virt_page(sid, lp))
                    v_old.append(vp)
                    v_locs.append((sid, lp))

        total_need = len(k_vpages) + len(v_vpages)
        if total_need == 0:
            return 0

        fresh = self.pool.alloc_pages(total_need)
        k_new = fresh[: len(k_vpages)]
        v_new = fresh[len(k_vpages) :]

        k_remapped = False
        try:
            if k_vpages:
                self.pool.cow_copy_and_remap(
                    self._k_buf_id, self.k_buf, k_vpages, k_new, old_phys_pages=k_old
                )
                k_remapped = True
            if v_vpages:
                self.pool.cow_copy_and_remap(
                    self._v_buf_id, self.v_buf, v_vpages, v_new, old_phys_pages=v_old
                )
        except Exception:
            for sid, lp in cow_entries:
                self._invalidate_slot_range(sid, lp, lp + 1)
            if k_remapped and k_vpages:
                try:
                    self.pool.map_pages(self._k_buf_id, k_vpages, k_old, deferred_fence=False)
                except Exception:
                    pass
            self.pool.release_pages(fresh)
            raise

        for (sid, lp), npg in zip(k_locs, k_new):
            self._slot_k_pages[sid][lp] = npg
        for (sid, lp), npg in zip(v_locs, v_new):
            self._slot_v_pages[sid][lp] = npg

        self.pool.release_pages(k_old + v_old)
        # Invariant #3: C++ `cow_copy_and_remap` already emitted a separate-CB `MTLSharedEvent`
        # alias fence on the caller thread's `CommandEncoder` after remapping the private pages.
        self._needs_alias_fence = False
        return total_need

    def ensure_mapped_for_write(
        self,
        slot_id: int,
        start_tok: int,
        end_tok: int,
        *,
        deferred_fence: bool = False,
    ) -> int:
        """Map missing pages and GPU-CoW any shared aliased pages covering `[start_tok, end_tok)`.

        Returns the number of newly mapped K/V page pairs (excluding CoW clones, which already
        committed their own remap fence).
        """
        return self.ensure_mapped_batch_for_write(
            [slot_id],
            [start_tok],
            int(end_tok) - int(start_tok),
            deferred_fence=deferred_fence,
        )

    def ensure_mapped_batch_for_write(
        self,
        slot_ids: Sequence[int],
        start_positions: Sequence[int],
        s_len: int | Sequence[int],
        *,
        deferred_fence: bool = False,
    ) -> int:
        """Batch-map missing pages and GPU-CoW any shared pages for per-slot write spans.

        Fast-path hits avoid `pool._lock` by checking each slot's verified `[lo, hi)` private
        writable window and `pool._retain_epoch`; callers must not race unsynchronized concurrent
        `retain_pages()` on a `refcount == 1` slot page or `close()` against an active GPU write.
        """
        n_slots = len(slot_ids)
        if n_slots == 0:
            return 0
        # Lock-free O(1)-per-slot fast path (no list/set/dict allocations). Requires exact Python
        # `int` elements in standard `(list, tuple, range)` sequences before checking bounds or
        # adding `end_off`, so fixed-width `np.integer` (NEP 50 wrap), `bool`, and `float` fall
        # back to the slow path. Checked in C via `_IS_ALL_EXACT_INTS` + `min`/`max` (after
        # verifying all elements are exact `int`) to avoid per-element Python `type()` call overhead.
        if type(s_len) is int and len(start_positions) == n_slots:
            if s_len <= 0:
                return 0
            if (
                self._seen_retain_epoch == self.pool._retain_epoch
                and type(slot_ids) in _FAST_INT_SEQ_TYPES
                and type(start_positions) in _FAST_INT_SEQ_TYPES
                and _IS_ALL_EXACT_INTS(map(type, slot_ids))
                and _IS_ALL_EXACT_INTS(map(type, start_positions))
                and 0 <= min(slot_ids)
                and max(slot_ids) < self.b_slots
            ):
                win_lo = self._slot_writable_page_lo
                win_hi = self._slot_mapped_page_hi
                tpp = self.toks_per_page
                if s_len == 1:
                    for raw_sid, raw_pos in zip(slot_ids, start_positions):
                        if not (win_lo[raw_sid] <= (raw_pos // tpp) < win_hi[raw_sid]):
                            break
                    else:
                        return 0
                else:
                    end_off = s_len - 1
                    for raw_sid, raw_pos in zip(slot_ids, start_positions):
                        if not (
                            win_lo[raw_sid]
                            <= (raw_pos // tpp)
                            <= ((raw_pos + end_off) // tpp)
                            < win_hi[raw_sid]
                        ):
                            break
                    else:
                        return 0

        if len(start_positions) != n_slots:
            raise ValueError("slot_ids and start_positions length mismatch")
        if isinstance(s_len, int):
            if s_len <= 0:
                return 0
            per_slot_lens: Sequence[int] = [int(s_len)] * n_slots
        else:
            per_slot_lens = [int(x) for x in s_len]
            if len(per_slot_lens) != n_slots:
                raise ValueError("slot_ids and s_len length mismatch")

        with self.pool._lock:
            if self._closed:
                raise RuntimeError("SparseKvSlotBuffer is closed")
            self.pool._require_open()
            pool_epoch = self.pool._retain_epoch
            if self._seen_retain_epoch != pool_epoch:
                self._invalidate_all_windows()
                self._seen_retain_epoch = pool_epoch

            refcounts = self.pool._refcounts
            has_deferred = self._deferred_page_pairs > 0
            need_entries: list[tuple[int, int]] = []
            seen_need: set[tuple[int, int]] = set()
            cow_entries: list[tuple[int, int]] = []
            seen_cow: set[tuple[int, int]] = set()
            reactivate_entries: list[tuple[int, int]] = []
            seen_reactivate: set[tuple[int, int]] = set()
            verified_spans: list[tuple[int, int, int]] = []

            for raw_sid, raw_pos, sl in zip(slot_ids, start_positions, per_slot_lens):
                if sl <= 0:
                    continue
                sid = self._check_slot(raw_sid)
                s0 = int(raw_pos)
                s1 = s0 + sl
                if s0 < 0 or s1 > self.cap_aligned:
                    raise ValueError(f"Token write range [{s0}, {s1}) out of bounds for cap={self.cap_aligned}")
                p0 = s0 // self.toks_per_page
                p1 = (s1 - 1) // self.toks_per_page + 1
                verified_spans.append((sid, p0, p1))
                p0 *= self._pages_per_group
                p1 *= self._pages_per_group
                k_row = self._slot_k_pages[sid]
                v_row = self._slot_v_pages[sid]
                dset = self._slot_deferred_pages[sid] if has_deferred else None
                for lp in range(p0, p1):
                    kp = k_row[lp]
                    vp = v_row[lp]
                    if kp is None or (not self.single_buffer and vp is None):
                        if not self.single_buffer and (kp is None) != (vp is None):
                            raise RuntimeError(f"Corrupted K/V sparse page symmetry at slot={sid} page={lp}")
                        key = (sid, lp)
                        if key not in seen_need:
                            seen_need.add(key)
                            need_entries.append(key)
                    else:
                        if dset is not None and lp in dset:
                            key = (sid, lp)
                            if key not in seen_reactivate:
                                seen_reactivate.add(key)
                                reactivate_entries.append(key)
                        if refcounts[kp] > 1 or (vp is not None and refcounts[vp] > 1):
                            key = (sid, lp)
                            if key not in seen_cow:
                                seen_cow.add(key)
                                cow_entries.append(key)

            # Detach pages being reactivated BEFORE CoW / allocation so pressure-triggered
            # `reclaim_deferred_pages()` cannot unmap them mid-batch; restore on failure.
            if reactivate_entries:
                for sid, lp in reactivate_entries:
                    self._slot_deferred_pages[sid].remove(lp)
                n_react = len(reactivate_entries)
                self._deferred_page_pairs -= n_react
                self.pool._deferred_pages = max(0, self.pool._deferred_pages - self._buffer_count * n_react)

            try:
                if cow_entries:
                    self._cow_clone_shared_pages(cow_entries)

                n_new = len(need_entries)
                if n_new > 0:
                    if self.single_buffer:
                        k_phys, v_phys = self.pool.alloc_pages(n_new), []
                    else:
                        k_phys, v_phys = self.pool.alloc_kv_pages(n_new)
                    v_pages = [self._virt_page(sid, lp) for sid, lp in need_entries]

                    k_mapped = False
                    try:
                        self.pool.map_pages(
                            self._k_buf_id, v_pages, k_phys, deferred_fence=deferred_fence or not self.single_buffer
                        )
                        k_mapped = True
                        if not self.single_buffer:
                            self.pool.map_pages(self._v_buf_id, v_pages, v_phys, deferred_fence=deferred_fence)
                    except Exception:
                        if k_mapped:
                            try:
                                self.pool.unmap_pages(self._k_buf_id, v_pages, deferred_fence=False)
                            except Exception:
                                pass
                        self.pool.release_pages(k_phys + v_phys)
                        raise

                    for i, (sid, lp) in enumerate(need_entries):
                        self._slot_k_pages[sid][lp] = k_phys[i]
                        if not self.single_buffer:
                            self._slot_v_pages[sid][lp] = v_phys[i]
                    self._mapped_k_count += n_new
                    self._mapped_v_count += len(v_phys)
            except Exception:
                if reactivate_entries:
                    for sid, lp in reactivate_entries:
                        self._slot_deferred_pages[sid].add(lp)
                    n_react = len(reactivate_entries)
                    self._deferred_page_pairs += n_react
                    self.pool._deferred_pages += self._buffer_count * n_react
                raise

            if self.pool._retain_epoch == pool_epoch and not self._closed:
                for sid, p0, p1 in verified_spans:
                    self._record_writable_span(sid, p0, p1)
            else:
                self._invalidate_all_windows()
                self._seen_retain_epoch = -1
            return n_new

    def apply_alias_fence_if_needed(self) -> bool:
        """Emit lazy `MTLSharedEvent` alias fence on `(k_buf, v_buf)` if aliasing occurred."""
        if not self._needs_alias_fence:
            return False
        if self.single_buffer:
            self.k_buf, _ = self.pool.alias_fence_arrays(self.k_buf, self.k_buf)
        else:
            self.k_buf, self.v_buf = self.pool.alias_fence_arrays(self.k_buf, self.v_buf)
        self._needs_alias_fence = False
        return True

    def _map_aliased_pages(
        self,
        slot_id: int,
        start_tok: int,
        k_phys_pages: Sequence[int],
        v_phys_pages: Sequence[int],
        *,
        deferred_fence: bool = False,
        bump_epoch: bool = True,
    ) -> int:
        sid = self._check_slot(slot_id)
        s0 = int(start_tok)
        if s0 < 0 or (s0 % self.toks_per_page) != 0:
            raise ValueError(
                f"Aliased prefix start_tok={s0} must be a non-negative multiple of toks_per_page={self.toks_per_page}"
            )
        n_pages = len(k_phys_pages)
        if len(v_phys_pages) != (0 if self.single_buffer else n_pages):
            raise ValueError("k_phys_pages and v_phys_pages length mismatch")
        if n_pages % self._pages_per_group:
            raise ValueError("Aliasing requires complete groups of head pages")
        if n_pages == 0:
            return 0
        p0 = (s0 // self.toks_per_page) * self._pages_per_group
        p1 = p0 + n_pages
        if p1 > self.pages_per_slot:
            raise ValueError(f"Aliased page range [{p0}, {p1}) exceeds pages_per_slot={self.pages_per_slot}")

        k_list = [int(p) for p in k_phys_pages]
        v_list = [int(p) for p in v_phys_pages]
        with self.pool._lock:
            if self._closed:
                raise RuntimeError("SparseKvSlotBuffer is closed")
            prev_epoch = self.pool._retain_epoch
            # Retain BEFORE mapping / releasing old pages so self-aliasing never drops refcount to 0.
            self.pool._retain_pages_locked(k_list, bump_epoch=bump_epoch)
            try:
                self.pool._retain_pages_locked(v_list, bump_epoch=bump_epoch)
            except Exception:
                self.pool._release_pages_locked(k_list, flush_slabs=True)
                if self.pool._retain_epoch != prev_epoch:
                    self._invalidate_all_windows()
                    self._seen_retain_epoch = self.pool._retain_epoch
                raise

            # Invalidate destination writable window (and all windows in `self` if an unattributed
            # retain bumped `pool._retain_epoch`) BEFORE mutating page-table mappings.
            if self.pool._retain_epoch != prev_epoch:
                self._invalidate_all_windows()
                self._seen_retain_epoch = self.pool._retain_epoch
            else:
                self._invalidate_slot_range(sid, p0, p1)

            k_row = self._slot_k_pages[sid]
            v_row = self._slot_v_pages[sid]
            old_k_pairs: list[tuple[int, int]] = []
            old_pages: list[int] = []
            old_k_cnt = 0
            old_v_cnt = 0
            for lp in range(p0, p1):
                if k_row[lp] is not None:
                    old_k_pairs.append((self._virt_page(sid, lp), int(k_row[lp])))  # type: ignore[arg-type]
                    old_pages.append(int(k_row[lp]))  # type: ignore[arg-type]
                    old_k_cnt += 1
                if v_row[lp] is not None:
                    old_pages.append(int(v_row[lp]))  # type: ignore[arg-type]
                    old_v_cnt += 1

            v_pages = [self._virt_page(sid, lp) for lp in range(p0, p1)]
            if old_pages and not deferred_fence:
                self.pool.begin_unmap_fence()
            k_mapped = False
            try:
                self.pool.map_pages(
                    self._k_buf_id, v_pages, k_list, deferred_fence=deferred_fence or not self.single_buffer
                )
                k_mapped = True
                if not self.single_buffer:
                    self.pool.map_pages(self._v_buf_id, v_pages, v_list, deferred_fence=deferred_fence)
            except Exception:
                if k_mapped:
                    try:
                        # Roll back K mappings cleanly (restore old pages where present, else unmap).
                        if old_k_pairs:
                            self.pool.map_pages(
                                self._k_buf_id,
                                [vp for vp, _ in old_k_pairs],
                                [pp for _, pp in old_k_pairs],
                                deferred_fence=True,
                            )
                        unmapped_k = [vp for vp in v_pages if vp not in {x for x, _ in old_k_pairs}]
                        if unmapped_k:
                            self.pool.unmap_pages(self._k_buf_id, unmapped_k, deferred_fence=True)
                        self.pool.commit_map_fence()
                    except Exception:
                        pass
                self.pool.release_pages(k_list)
                self.pool.release_pages(v_list)
                raise

            # Mutate metadata ONLY after both K & V mappings succeed.
            dset = self._slot_deferred_pages[sid]
            cleared_deferred = 0
            cleared_deferred_pages = 0
            for offset, lp in enumerate(range(p0, p1)):
                if lp in dset:
                    if k_row[lp] is not None:
                        cleared_deferred_pages += 1
                    if v_row[lp] is not None:
                        cleared_deferred_pages += 1
                    dset.remove(lp)
                    cleared_deferred += 1
                k_row[lp] = k_list[offset]
                if not self.single_buffer:
                    v_row[lp] = v_list[offset]
            if cleared_deferred:
                self._deferred_page_pairs = max(0, self._deferred_page_pairs - cleared_deferred)
            if cleared_deferred_pages:
                self.pool._deferred_pages = max(0, self.pool._deferred_pages - cleared_deferred_pages)
            self._mapped_k_count += n_pages - old_k_cnt
            self._mapped_v_count += len(v_list) - old_v_cnt
            if old_pages:
                self.pool.release_pages(old_pages)

            self.pool.alias_ops_total += 1
            self._needs_alias_fence = True
            if not deferred_fence:
                self.apply_alias_fence_if_needed()
            return (n_pages // self._pages_per_group) * self.toks_per_page

    def map_aliased_pages(
        self,
        slot_id: int,
        start_tok: int,
        k_phys_pages: Sequence[int],
        v_phys_pages: Sequence[int],
        *,
        deferred_fence: bool = False,
    ) -> int:
        """Zero-copy map existing physical pages into `slot_id` starting at page-aligned `start_tok`."""
        return self._map_aliased_pages(
            slot_id,
            start_tok,
            k_phys_pages,
            v_phys_pages,
            deferred_fence=deferred_fence,
            bump_epoch=True,
        )

    def alias_mapped_slot(self, src: SparseKvSlotBuffer, src_slot: int, dst_slot: int) -> None:
        """Share active page groups when compacting rows into a new, empty slot."""
        if (
            self.pool is not src.pool or self.layout != src.layout or self.dtype_name != src.dtype_name
            or self.n_kv != src.n_kv or self.head_dim != src.head_dim
            or self.single_buffer != src.single_buffer or self.cap_aligned != src.cap_aligned
        ):
            raise ValueError("Aliased slots must have identical geometry and pool")
        sid = src._check_slot(src_slot)
        dst = self._check_slot(dst_slot)
        group = self._pages_per_group
        with self.pool._lock:
            if self._closed or src._closed:
                raise RuntimeError("SparseKvSlotBuffer is closed")
            if any(self.slot_mapped_pages(dst)):
                raise ValueError("Alias destination must be empty")
            # Keep logical holes. Quantized decode may populate only a subset of each row.
            active = [
                page is not None and i not in src._slot_deferred_pages[sid]
                for i, page in enumerate(src._slot_k_pages[sid])
            ]
            begin = None
            for i, mapped in enumerate(active + [False]):
                if mapped and begin is None:
                    begin = i
                if not mapped and begin is not None:
                    start = (begin // group) * self.toks_per_page
                    end = (i // group) * self.toks_per_page
                    if begin % group or i % group:
                        raise ValueError("Partial head group in alias source")
                    kp, vp = src.export_prefix_pages(sid, start, end)
                    try:
                        self.map_aliased_pages(dst, start, kp, vp)
                    finally:
                        self.pool.release_pages(kp + vp)
                    begin = None

    def alias_prefix_from_slot(
        self,
        src_slot: int,
        dst_slot: int,
        n_tokens: int,
        *,
        deferred_fence: bool = False,
    ) -> int:
        """Zero-copy alias `src_slot`'s first `n_tokens` physical pages onto `dst_slot` (Invariant #3)."""
        s_src = self._check_slot(src_slot)
        s_dst = self._check_slot(dst_slot)
        n_tok = int(n_tokens)
        if n_tok <= 0:
            return 0
        if (n_tok % self.toks_per_page) != 0:
            raise ValueError(
                f"n_tokens={n_tok} must be a multiple of toks_per_page={self.toks_per_page} for zero-copy aliasing"
            )
        n_pages = (n_tok // self.toks_per_page) * self._pages_per_group
        if n_pages > self.pages_per_slot:
            raise ValueError(f"n_tokens={n_tok} exceeds cap_aligned={self.cap_aligned}")
        with self.pool._lock:
            if self._closed:
                raise RuntimeError("SparseKvSlotBuffer is closed")
            k_src = self._slot_k_pages[s_src][:n_pages]
            v_src = [] if self.single_buffer else self._slot_v_pages[s_src][:n_pages]
            dset = self._slot_deferred_pages[s_src]
            if (
                any(p is None for p in k_src)
                or any(p is None for p in v_src)
                or (dset and any(lp in dset for lp in range(n_pages)))
            ):
                raise ValueError(f"src_slot={s_src} does not have all {n_pages} prefix pages mapped")
            # Invalidate `s_src`'s exported prefix window before retaining; any page currently at
            # `refcount == 1` is uniquely owned by `(self, s_src, lp)`, so `bump_epoch=False`
            # keeps unrelated slots' O(1) writable windows intact without sacrificing soundness.
            self._invalidate_slot_range(s_src, 0, n_pages)
            return self._map_aliased_pages(
                s_dst,
                0,
                [int(p) for p in k_src],  # type: ignore[arg-type]
                [int(p) for p in v_src],  # type: ignore[arg-type]
                deferred_fence=deferred_fence,
                bump_epoch=False,
            )

    def export_prefix_pages(
        self, slot_id: int, start_tok: int, end_tok: int
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Retain and return `(k_phys_pages, v_phys_pages)` for page-aligned `[start_tok, end_tok)`."""
        sid = self._check_slot(slot_id)
        s0 = int(start_tok)
        s1 = int(end_tok)
        if s0 < 0 or s1 <= s0 or s1 > self.cap_aligned:
            raise ValueError(f"Prefix export range [{s0}, {s1}) out of bounds for cap={self.cap_aligned}")
        if (s0 % self.toks_per_page) != 0 or (s1 % self.toks_per_page) != 0:
            raise ValueError(
                f"Prefix export range [{s0}, {s1}) must align to toks_per_page={self.toks_per_page}"
            )
        p0 = (s0 // self.toks_per_page) * self._pages_per_group
        p1 = (s1 // self.toks_per_page) * self._pages_per_group
        with self.pool._lock:
            if self._closed:
                raise RuntimeError("SparseKvSlotBuffer is closed")
            k_raw = self._slot_k_pages[sid][p0:p1]
            v_raw = [] if self.single_buffer else self._slot_v_pages[sid][p0:p1]
            dset = self._slot_deferred_pages[sid]
            if (
                any(p is None for p in k_raw)
                or any(p is None for p in v_raw)
                or (dset and any(lp in dset for lp in range(p0, p1)))
            ):
                raise ValueError(f"slot={sid} range [{s0}, {s1}) contains unmapped sparse pages")
            k_phys = tuple(int(p) for p in k_raw)  # type: ignore[arg-type]
            v_phys = tuple(int(p) for p in v_raw)  # type: ignore[arg-type]
            self._invalidate_slot_range(sid, p0, p1)
            self.pool._retain_pages_locked(k_phys, bump_epoch=False)
            try:
                self.pool._retain_pages_locked(v_phys, bump_epoch=False)
            except Exception:
                self.pool._release_pages_locked(k_phys, flush_slabs=True)
                raise
            return k_phys, v_phys

    def scatter_prefill(
        self,
        slot_ids_host: Sequence[int],
        k_src: Any,
        v_src: Any,
        *,
        start_pos: int,
        slot_ids_arr: Any,
        valid_lens_host: Sequence[int] | None = None,
        valid_lens_arr: Any | None = None,
        already_mapped: bool = False,
        src_is_bthd: bool = False,
    ) -> None:
        if self.single_buffer != (v_src is None):
            raise ValueError("v_src must be absent exactly when single_buffer=True")
        s_len = int(k_src.shape[1 if src_is_bthd else 2])
        if s_len == 0 or not slot_ids_host:
            return
        if valid_lens_host is not None and valid_lens_arr is None:
            # A shortened mapping also requires the matching mask on the GPU.
            import mlx.core as mx

            valid_lens_arr = mx.array(valid_lens_host, dtype=mx.int32)
        if not already_mapped:
            eff_lens: int | Sequence[int] = valid_lens_host if valid_lens_host is not None else s_len
            self.ensure_mapped_batch_for_write(
                slot_ids_host, [int(start_pos)] * len(slot_ids_host), eff_lens, deferred_fence=False
            )
        self.k_buf, self.v_buf = self.pool.scatter_prefill(
            self.k_buf,
            self.v_buf,
            k_src,
            v_src,
            slot_ids_arr,
            int(start_pos),
            valid_lens=valid_lens_arr,
            src_is_bthd=src_is_bthd, dst_is_bhtd=self._head_major, single_buffer=self.single_buffer,
        )

    def scatter_decode(
        self,
        slot_ids_host: Sequence[int],
        positions_host: Sequence[int],
        k_src: Any,
        v_src: Any,
        *,
        slot_ids_arr: Any,
        pos_ids_arr: Any,
        already_mapped: bool = False,
        src_is_bthd: bool = False,
    ) -> None:
        if self.single_buffer != (v_src is None):
            raise ValueError("v_src must be absent exactly when single_buffer=True")
        s_len = int(k_src.shape[1 if src_is_bthd else 2])
        if s_len == 0 or not slot_ids_host:
            return
        if not already_mapped:
            self.ensure_mapped_batch_for_write(
                slot_ids_host, positions_host, s_len, deferred_fence=False
            )
        self.k_buf, self.v_buf = self.pool.scatter_decode(
            self.k_buf, self.v_buf, k_src, v_src, slot_ids_arr, pos_ids_arr,
            src_is_bthd=src_is_bthd, dst_is_bhtd=self._head_major, single_buffer=self.single_buffer,
        )

    def needs_unmap_on_reset(self, slot_ids: Sequence[int]) -> bool:
        """Return True iff `reset_slots(slot_ids)` will unmap at least one page under current policy."""
        if not slot_ids or self._closed or self.pool._closed:
            return False
        sids = list(dict.fromkeys(self._check_slot(raw_sid) for raw_sid in slot_ids))
        with self.pool._lock:
            if self._closed or self.pool._closed:
                return False
            low_wm = self.pool._deferred_unmap_low_watermark
            defer_ok = (low_wm is not None) and (
                (self.pool.max_phys_pages - self.pool._allocated_pages) >= low_wm
            )
            refcounts = self.pool._refcounts
            for sid in sids:
                k_row = self._slot_k_pages[sid]
                v_row = self._slot_v_pages[sid]
                for lp in range(self.pages_per_slot):
                    kp = k_row[lp]
                    vp = v_row[lp]
                    if kp is not None or vp is not None:
                        if not defer_ok:
                            return True
                        if kp is None or refcounts[kp] > 1 or (
                            not self.single_buffer and (vp is None or refcounts[vp] > 1)
                        ):
                            return True
            return False

    def reclaim_deferred_pages(
        self,
        slot_ids: Sequence[int] | None = None,
        *,
        deferred_fence: bool = False,
    ) -> int:
        """Unmap and release deferred-unmap pages on `slot_ids` (or all slots) without touching active pages."""
        if self._closed or self._deferred_page_pairs <= 0:
            return 0
        sids = (
            None
            if slot_ids is None
            else list(dict.fromkeys(self._check_slot(raw_sid) for raw_sid in slot_ids))
        )
        if sids is not None and not sids:
            return 0
        with self.pool._lock:
            return self.pool._reclaim_deferred_from_buffers_locked(
                [(self, sids)],
                target_free_pages=None,
                deferred_fence=deferred_fence,
                flush_slabs=True,
            )

    def reset_slots(
        self,
        slot_ids: Sequence[int],
        *,
        deferred_fence: bool = False,
        force_unmap: bool = False,
    ) -> int:
        """Reset `slot_ids`, deferring unaliased (`refcount == 1`) unmaps above the pool watermark.

        Aliased pages (`refcount > 1`) are ALWAYS unmapped immediately. When `force_unmap=False`,
        `pool.deferred_unmap_low_watermark` is set, and `pool.free_phys_pages >= low_watermark`,
        unaliased K/V pairs stay physically mapped on the slot as logically invalidated deferred
        pages (excluded from writable windows, `export_prefix_pages`, and `alias_prefix_from_slot`),
        avoiding `begin_unmap_fence` command-buffer splits until reused by a future write or
        reclaimed on pressure, `reclaim_deferred_pages()`, `trim_empty_slabs()`, or `close()`.
        Deferred pages are not zero-filled on reuse, matching the pool's existing unzeroed
        `MTLHeap` page-reuse contract (readers must only consume `[0, valid_len)`).
        """
        if not slot_ids or self._closed:
            return 0
        sids = list(dict.fromkeys(self._check_slot(raw_sid) for raw_sid in slot_ids))
        with self.pool._lock:
            if self._closed:
                return 0
            self.pool._require_open()
            if self.pool._gpu_thread_id is not None and threading.get_ident() != self.pool._gpu_thread_id:
                self.pool._check_gpu_thread("reset_slots")
            low_wm = self.pool._deferred_unmap_low_watermark
            defer_ok = (
                (not force_unmap)
                and (low_wm is not None)
                and ((self.pool.max_phys_pages - self.pool._allocated_pages) >= low_wm)
            )
            refcounts = self.pool._refcounts
            k_vpages: list[int] = []
            v_vpages: list[int] = []
            rel_pages: list[int] = []
            newly_deferred = 0
            removed_deferred = 0
            removed_deferred_pages = 0

            for sid in sids:
                self._invalidate_slot_window(sid)
                k_row = self._slot_k_pages[sid]
                v_row = self._slot_v_pages[sid]
                dset = self._slot_deferred_pages[sid]
                for lp in range(self.pages_per_slot):
                    kp = k_row[lp]
                    vp = v_row[lp]
                    if kp is None and vp is None:
                        if lp in dset:
                            dset.remove(lp)
                            removed_deferred += 1
                        continue
                    is_deferred = lp in dset
                    is_shared = (
                        kp is None
                        or refcounts[kp] > 1
                        or (not self.single_buffer and (vp is None or refcounts[vp] > 1))
                    )
                    if defer_ok and not is_shared:
                        if not is_deferred:
                            dset.add(lp)
                            newly_deferred += 1
                    else:
                        if is_deferred:
                            if kp is not None:
                                removed_deferred_pages += 1
                            if vp is not None:
                                removed_deferred_pages += 1
                            dset.remove(lp)
                            removed_deferred += 1
                        if kp is not None:
                            k_vpages.append(self._virt_page(sid, lp))
                            rel_pages.append(kp)
                            k_row[lp] = None
                            self._mapped_k_count -= 1
                        if vp is not None:
                            v_vpages.append(self._virt_page(sid, lp))
                            rel_pages.append(vp)
                            v_row[lp] = None
                            self._mapped_v_count -= 1

            delta_pairs = newly_deferred - removed_deferred
            if delta_pairs:
                self._deferred_page_pairs = max(0, self._deferred_page_pairs + delta_pairs)
            delta_pages = self._buffer_count * newly_deferred - removed_deferred_pages
            if delta_pages:
                self.pool._deferred_pages = max(0, self.pool._deferred_pages + delta_pages)
            if newly_deferred:
                self.pool.deferred_unmap_skips_total += self._buffer_count * newly_deferred

            if not k_vpages and not v_vpages:
                return 0

            if not deferred_fence:
                self.pool.begin_unmap_fence()
            try:
                if k_vpages:
                    self.pool.unmap_pages(self._k_buf_id, k_vpages, deferred_fence=True)
                if v_vpages:
                    self.pool.unmap_pages(self._v_buf_id, v_vpages, deferred_fence=True)
            finally:
                if not deferred_fence:
                    self.pool.commit_map_fence()

            return self.pool.release_pages(rel_pages)

    def close(self) -> None:
        if self._closed:
            return
        with self.pool._lock:
            if self._closed:
                return
            self._closed = True
            self._invalidate_all_windows()
            self.k_buf = None
            self.v_buf = None
            if not self.pool.closed:
                same_thread = (
                    self.pool.gpu_thread_id is None
                    or threading.get_ident() == self.pool.gpu_thread_id
                )
                if same_thread and not sys.is_finalizing():
                    # Re-enable temporarily so reset_slots can unmap active + deferred pages cleanly.
                    self._closed = False
                    try:
                        self.reset_slots(
                            list(range(self.b_slots)), deferred_fence=False, force_unmap=True
                        )
                    finally:
                        self._closed = True
                        self._invalidate_all_windows()
                        if self._deferred_page_pairs:
                            rem_def = self._count_deferred_phys_pages()
                            self.pool._deferred_pages = max(0, self.pool._deferred_pages - rem_def)
                            self._deferred_page_pairs = 0
                        for dset in self._slot_deferred_pages:
                            dset.clear()
                        self.pool._unregister_slot_buffer(self)
                    if self._k_buf_id >= 0:
                        self.pool.release_virtual_buffer(self._k_buf_id)
                    if self._v_buf_id >= 0:
                        self.pool.release_virtual_buffer(self._v_buf_id)
                else:
                    # Cross-thread or interpreter shutdown: never release pages or virtual buffers
                    # without an unmap fence on the owning GPU thread; clear slot metadata and
                    # enqueue retirement for fenced drainage on the owning GPU thread.
                    rem_def = self._count_deferred_phys_pages()
                    k_vpages: list[int] = []
                    v_vpages: list[int] = []
                    rel: list[int] = []
                    for sid in range(self.b_slots):
                        for lp in range(self.pages_per_slot):
                            kp = self._slot_k_pages[sid][lp]
                            vp = self._slot_v_pages[sid][lp]
                            if kp is not None:
                                k_vpages.append(self._virt_page(sid, lp))
                                rel.append(kp)
                                self._slot_k_pages[sid][lp] = None
                            if vp is not None:
                                v_vpages.append(self._virt_page(sid, lp))
                                rel.append(vp)
                                self._slot_v_pages[sid][lp] = None
                    if rem_def:
                        self.pool._deferred_pages = max(0, self.pool._deferred_pages - rem_def)
                    self._deferred_page_pairs = 0
                    for dset in self._slot_deferred_pages:
                        dset.clear()
                    self._mapped_k_count = 0
                    self._mapped_v_count = 0
                    self.pool._unregister_slot_buffer(self)
                    if not sys.is_finalizing() and (self._k_buf_id >= 0 or self._v_buf_id >= 0):
                        self.pool.retire_slot_buffer_cross_thread(
                            self._k_buf_id, self._v_buf_id, k_vpages, v_vpages, rel
                        )
            else:
                self._deferred_page_pairs = 0
                for dset in self._slot_deferred_pages:
                    dset.clear()
                self._mapped_k_count = 0
                self._mapped_v_count = 0

    def __del__(self) -> None:
        try:
            if not getattr(self, "_closed", True):
                self.close()
        except Exception:
            pass


class SparseKvLayerGroup:
    """Optional multi-layer hoisted writable-window coordinator for `SparseKvSlotBuffer` layers.

    When all layers share the same `pool`, `b_slots`, `toks_per_page`, and `cap_aligned`,
    maintains the intersected writable window `[max_l lo_l, min_l hi_l)` keyed by
    `pool._retain_epoch` and each layer's `_window_version`. On steady-state decode hits,
    checks all layers in a single pass with zero `RLock` acquisitions and zero allocations.
    Direct per-layer mutations (reset, alias, export, close) bump `_window_version` and
    transparently fall back to per-layer verification; heterogeneous layer groups also
    delegate safely per layer.
    """

    def __init__(self, layers: Sequence[SparseKvSlotBuffer]) -> None:
        self.layers: tuple[SparseKvSlotBuffer, ...] = tuple(layers)
        self._cached_retain_epoch: int = -1
        self._layer_ver_pairs: tuple[tuple[SparseKvSlotBuffer, int], ...] = ()
        if not self.layers:
            self.pool: SparseKvPagePool | None = None
            self.b_slots: int = 0
            self.toks_per_page: int = 0
            self.pages_per_slot: int = 0
            self._hoistable: bool = False
            self._slot_writable_page_lo: list[int] = []
            self._slot_mapped_page_hi: list[int] = []
            return

        first = self.layers[0]
        same_pool = all(layer.pool is first.pool for layer in self.layers)
        self.pool = first.pool if same_pool else None
        self.b_slots = first.b_slots
        self.toks_per_page = first.toks_per_page
        self.pages_per_slot = first.pages_per_slot
        self._hoistable = bool(
            same_pool
            and all(
                layer.b_slots == first.b_slots
                and layer.toks_per_page == first.toks_per_page
                and layer.cap_aligned == first.cap_aligned
                for layer in self.layers
            )
        )
        n_win = max(0, self.b_slots) if self._hoistable else 0
        self._slot_writable_page_lo = [0] * n_win
        self._slot_mapped_page_hi = [0] * n_win

    @property
    def is_hoistable(self) -> bool:
        return self._hoistable

    def _invalidate_cache(self) -> None:
        self._cached_retain_epoch = -1
        if self._slot_writable_page_lo:
            n_win = len(self._slot_writable_page_lo)
            self._slot_writable_page_lo = [0] * n_win
            self._slot_mapped_page_hi = [0] * n_win

    def _refresh_windows(self) -> None:
        pool = self.pool
        if not self._hoistable or pool is None or pool.closed:
            self._invalidate_cache()
            return
        with pool._lock:
            epoch = pool._retain_epoch
            layers = self.layers
            for layer in layers:
                if layer._closed or layer._seen_retain_epoch != epoch:
                    self._invalidate_cache()
                    return
            b_slots = self.b_slots
            g_lo = [0] * b_slots
            g_hi = [0] * b_slots
            pps = self.pages_per_slot
            for sid in range(b_slots):
                lo = 0
                hi = pps
                for layer in layers:
                    llo = layer._slot_writable_page_lo[sid]
                    lhi = layer._slot_mapped_page_hi[sid]
                    if llo > lo:
                        lo = llo
                    if lhi < hi:
                        hi = lhi
                if lo < hi:
                    g_lo[sid] = lo
                    g_hi[sid] = hi
            self._slot_writable_page_lo = g_lo
            self._slot_mapped_page_hi = g_hi
            self._layer_ver_pairs = tuple((layer, layer._window_version) for layer in layers)
            self._cached_retain_epoch = epoch

    def ensure_mapped_batch_for_write(
        self,
        slot_ids: Sequence[int],
        start_positions: Sequence[int],
        s_len: int | Sequence[int],
        *,
        deferred_fence: bool = False,
    ) -> int:
        """Hoisted multi-layer `ensure_mapped_batch_for_write` with a single batched map fence.

        Fast-path hits avoid `pool._lock` by checking the intersected `[lo, hi)` window,
        `pool._retain_epoch`, and each layer's `_window_version`; callers must not race
        unsynchronized concurrent `retain_pages()` on a `refcount == 1` slot page or `close()`
        against an active GPU write.
        """
        layers = self.layers
        n_slots = len(slot_ids)
        if not layers or n_slots == 0:
            return 0
        if type(s_len) is int and len(start_positions) == n_slots:
            if s_len <= 0:
                return 0
            if (
                self._hoistable
                and self.pool is not None
                and self._cached_retain_epoch == self.pool._retain_epoch
                and type(slot_ids) in _FAST_INT_SEQ_TYPES
                and type(start_positions) in _FAST_INT_SEQ_TYPES
                and _IS_ALL_EXACT_INTS(map(type, slot_ids))
                and _IS_ALL_EXACT_INTS(map(type, start_positions))
                and 0 <= min(slot_ids)
                and max(slot_ids) < self.b_slots
            ):
                for layer, ver in self._layer_ver_pairs:
                    if layer._window_version != ver:
                        break
                else:
                    win_lo = self._slot_writable_page_lo
                    win_hi = self._slot_mapped_page_hi
                    tpp = self.toks_per_page
                    if s_len == 1:
                        for raw_sid, raw_pos in zip(slot_ids, start_positions):
                            if not (win_lo[raw_sid] <= (raw_pos // tpp) < win_hi[raw_sid]):
                                break
                        else:
                            return 0
                    else:
                        end_off = s_len - 1
                        for raw_sid, raw_pos in zip(slot_ids, start_positions):
                            if not (
                                win_lo[raw_sid]
                                <= (raw_pos // tpp)
                                <= ((raw_pos + end_off) // tpp)
                                < win_hi[raw_sid]
                            ):
                                break
                        else:
                            return 0

        self._invalidate_cache()
        pool = self.pool
        total_new = 0
        if pool is not None:
            try:
                for layer in layers:
                    total_new += layer.ensure_mapped_batch_for_write(
                        slot_ids, start_positions, s_len, deferred_fence=True
                    )
            finally:
                if not deferred_fence and not pool.closed and (total_new > 0 or pool.has_uncommitted_fence):
                    pool.commit_map_fence()
            self._refresh_windows()
            return total_new

        for layer in layers:
            total_new += layer.ensure_mapped_batch_for_write(
                slot_ids, start_positions, s_len, deferred_fence=deferred_fence
            )
        return total_new

    def _unique_layers(self) -> list[SparseKvSlotBuffer]:
        seen: set[int] = set()
        out: list[SparseKvSlotBuffer] = []
        for layer in self.layers:
            lid = id(layer)
            if lid not in seen:
                seen.add(lid)
                out.append(layer)
        return out

    def reset_slots(
        self,
        slot_ids: Sequence[int],
        *,
        deferred_fence: bool = False,
        force_unmap: bool = False,
    ) -> int:
        """Reset `slot_ids` across all layers with one batched unmap fence only when needed."""
        if not self.layers or not slot_ids:
            return 0
        self._invalidate_cache()
        unique_layers = self._unique_layers()
        sids = list(dict.fromkeys(int(s) for s in slot_ids))
        pool = self.pool
        if pool is not None and not pool.closed:
            with pool._lock:
                for layer in unique_layers:
                    if not layer._closed:
                        for s in sids:
                            layer._check_slot(s)
                if force_unmap:
                    need_fence = any(
                        (not layer._closed) and any(sum(layer.slot_mapped_pages(s)) > 0 for s in sids)
                        for layer in unique_layers
                    )
                else:
                    need_fence = any(layer.needs_unmap_on_reset(sids) for layer in unique_layers)
                had_fence = pool.has_uncommitted_fence
                if need_fence and not deferred_fence:
                    pool.begin_unmap_fence()
                freed = 0
                try:
                    for layer in unique_layers:
                        freed += layer.reset_slots(
                            sids, deferred_fence=True, force_unmap=force_unmap
                        )
                finally:
                    if not deferred_fence and (need_fence or (not had_fence and pool.has_uncommitted_fence)):
                        pool.commit_map_fence()
                return freed
        for layer in unique_layers:
            if not layer._closed:
                for s in sids:
                    layer._check_slot(s)
        return sum(
            layer.reset_slots(sids, deferred_fence=deferred_fence, force_unmap=force_unmap)
            for layer in unique_layers
        )

    def reclaim_deferred_pages(
        self,
        slot_ids: Sequence[int] | None = None,
        *,
        deferred_fence: bool = False,
    ) -> int:
        """Reclaim deferred-unmap pages across all layers with one batched unmap fence."""
        if not self.layers:
            return 0
        unique_layers = self._unique_layers()
        pool = self.pool
        if pool is not None and not pool.closed:
            with pool._lock:
                targets: list[tuple[SparseKvSlotBuffer, Sequence[int] | None]] = []
                for layer in unique_layers:
                    if layer._closed or layer._deferred_page_pairs <= 0:
                        continue
                    sids = (
                        None
                        if slot_ids is None
                        else list(dict.fromkeys(layer._check_slot(s) for s in slot_ids))
                    )
                    targets.append((layer, sids))
                if not targets:
                    return 0
                return pool._reclaim_deferred_from_buffers_locked(
                    targets,
                    target_free_pages=None,
                    deferred_fence=deferred_fence,
                    flush_slabs=True,
                )
        return sum(
            layer.reclaim_deferred_pages(slot_ids, deferred_fence=deferred_fence)
            for layer in unique_layers
        )


# ---------------------------------------------------------------------------
# UMA Bucket & Memory Savings Estimator (Exact Decimal 8/16/24/36/48 GB)
# ---------------------------------------------------------------------------


def _decimal_uma_cap_bytes(bucket_gb: int, policy_fraction: float) -> int:
    """Exact integer decimal UMA cap (`bucket_gb * 1_000_000_000 * bps // 10_000`)."""
    bps = round(float(policy_fraction) * 10_000)
    return (int(bucket_gb) * _DECIMAL_GB * bps) // 10_000


def _host_decimal_bucket_gb(host_ram_bytes: int) -> int:
    """Map macOS `hw.memsize` (binary GiB) to its conservative decimal GB bucket (e.g. 24 GiB -> 24 GB)."""
    if host_ram_bytes <= 0:
        return 0
    return max(1, round(int(host_ram_bytes) / _GIB))


def recommended_sparse_kv_budget_bytes(
    *,
    n_full_layers: int,
    b_slots: int,
    cap: int,
    n_kv: int,
    head_dim: int,
    dtype_bytes: int = 2,
    host_ram_bytes: int | None = None,
    uma_policy_fraction: float = DEFAULT_UMA_POLICY_FRACTION,
    model_and_runtime_bytes: int = 0,
) -> int:
    """Compute a safe `SparseKvPagePool` physical heap ceiling bounded by exact decimal UMA headroom.

    Because `SparseKvPagePool` allocates `16 MiB` placement slabs lazily on demand (`0 B` at
    init), this value is a hard upper ceiling rather than an upfront allocation. Never overrides
    tight UMA headroom with an artificial minimum floor.
    """
    _, _, _, pages_per_slot = compute_sparse_kv_geometry(
        cap, n_kv, head_dim, dtype_bytes=dtype_bytes
    )
    full_virtual_bytes = 2 * int(n_full_layers) * int(b_slots) * pages_per_slot * SPARSE_PAGE_SIZE_BYTES
    if host_ram_bytes is None:
        try:
            from fast_shared.hw_check import host_phys_memory_bytes

            host_ram_bytes = int(host_phys_memory_bytes())
        except Exception:
            host_ram_bytes = 0
    if host_ram_bytes > 0:
        bucket_gb = _host_decimal_bucket_gb(int(host_ram_bytes))
        uma_cap = _decimal_uma_cap_bytes(bucket_gb, uma_policy_fraction)
        avail_for_kv = uma_cap - int(model_and_runtime_bytes)
        if avail_for_kv < 2 * max(1, int(n_full_layers)) * SPARSE_PAGE_SIZE_BYTES:
            raise MemoryError(
                f"Insufficient UMA headroom under {uma_policy_fraction * 100:.0f}% decimal {bucket_gb} GB cap "
                f"({uma_cap} B) after model+runtime ({model_and_runtime_bytes} B)"
            )
        cap_budget = min(full_virtual_bytes, avail_for_kv)
    else:
        cap_budget = full_virtual_bytes
    min_pages = max(2 * int(n_full_layers), 2)
    pages = max(min_pages, cap_budget // SPARSE_PAGE_SIZE_BYTES)
    return pages * SPARSE_PAGE_SIZE_BYTES


def estimate_sparse_kv_uma_bucket_fit(
    *,
    n_full_layers: int,
    b_slots: int,
    cap: int,
    avg_seq_len: int,
    n_kv: int,
    head_dim: int,
    shared_prefix_len: int = 0,
    dtype_bytes: int = 2,
    model_weight_bytes: int = 0,
    runtime_overhead_bytes: int = 0,
    buckets_gb: Sequence[int] = STANDARD_UMA_BUCKETS_GB,
    uma_policy_fraction: float = DEFAULT_UMA_POLICY_FRACTION,
) -> dict[str, Any]:
    """Compute contiguous vs placement-sparse KV footprints and `8/16/24/36/48 GB` UMA bucket fit.

    Uses exact integer decimal gigabytes (`1 GB = 10^9 B`) at `uma_policy_fraction` (default `0.78`)
    matching the repository profiling standard, and exact requested `cap` for contiguous KV bytes.
    """
    tok_bytes, toks_per_page, cap_aligned, _ = compute_sparse_kv_geometry(
        cap, n_kv, head_dim, dtype_bytes=dtype_bytes
    )
    eff_avg = max(0, min(int(avg_seq_len), cap_aligned))
    eff_shared = max(0, min(int(shared_prefix_len), eff_avg))
    aligned_shared_pages = eff_shared // toks_per_page
    avg_pages = (eff_avg + toks_per_page - 1) // toks_per_page if eff_avg > 0 else 0
    unique_tail_pages = max(0, avg_pages - aligned_shared_pages)

    contig_kv_bytes = 2 * int(n_full_layers) * int(b_slots) * int(cap) * tok_bytes
    sparse_kv_bytes = 2 * int(n_full_layers) * int(b_slots) * avg_pages * SPARSE_PAGE_SIZE_BYTES
    if b_slots > 0 and aligned_shared_pages > 0:
        sparse_aliased_kv_bytes = (
            2
            * int(n_full_layers)
            * (aligned_shared_pages + int(b_slots) * unique_tail_pages)
            * SPARSE_PAGE_SIZE_BYTES
        )
    else:
        sparse_aliased_kv_bytes = sparse_kv_bytes

    base_bytes = int(model_weight_bytes) + int(runtime_overhead_bytes)
    contig_total = base_bytes + contig_kv_bytes
    sparse_total = base_bytes + sparse_kv_bytes
    aliased_total = base_bytes + sparse_aliased_kv_bytes

    bucket_rows: list[dict[str, Any]] = []
    for gb in buckets_gb:
        cap_b = _decimal_uma_cap_bytes(int(gb), uma_policy_fraction)
        bucket_rows.append(
            {
                "bucket_gb": int(gb),
                "policy_cap_bytes": cap_b,
                "policy_cap_gib": round(cap_b / _GIB, 3),
                "contiguous_fits": contig_total <= cap_b,
                "sparse_fits": sparse_total <= cap_b,
                "sparse_aliased_fits": aliased_total <= cap_b,
                "contiguous_headroom_mib": round((cap_b - contig_total) / (1 << 20), 2),
                "sparse_headroom_mib": round((cap_b - sparse_total) / (1 << 20), 2),
                "sparse_aliased_headroom_mib": round((cap_b - aliased_total) / (1 << 20), 2),
            }
        )

    red_sparse = (1.0 - sparse_kv_bytes / contig_kv_bytes) * 100.0 if contig_kv_bytes > 0 else 0.0
    red_aliased = (
        (1.0 - sparse_aliased_kv_bytes / contig_kv_bytes) * 100.0 if contig_kv_bytes > 0 else 0.0
    )
    return {
        "page_size_bytes": SPARSE_PAGE_SIZE_BYTES,
        "toks_per_page": toks_per_page,
        "cap_requested": int(cap),
        "cap_aligned": cap_aligned,
        "contiguous_kv_bytes": contig_kv_bytes,
        "sparse_kv_bytes": sparse_kv_bytes,
        "sparse_aliased_kv_bytes": sparse_aliased_kv_bytes,
        "sparse_kv_reduction_pct": round(red_sparse, 2),
        "sparse_aliased_kv_reduction_pct": round(red_aliased, 2),
        "contiguous_total_bytes": contig_total,
        "sparse_total_bytes": sparse_total,
        "sparse_aliased_total_bytes": aliased_total,
        "uma_policy_fraction": float(uma_policy_fraction),
        "buckets": bucket_rows,
    }


__all__ = [
    "SPARSE_KV_DTYPE_BYTES",
    "VALID_SPARSE_KV_DTYPES",
    "VALID_SPARSE_KV_LAYOUTS",
    "DEFAULT_SLAB_PAGES",
    "DEFAULT_UMA_POLICY_FRACTION",
    "SPARSE_PAGE_SIZE_BYTES",
    "SPARSE_SCATTER_MSL_SOURCE",
    "STANDARD_UMA_BUCKETS_GB",
    "SparseKvCapabilities",
    "SparseKvLayerGroup",
    "SparseKvPagePool",
    "SparseKvSlotBuffer",
    "SparsePrefixPagesChunk",
    "compute_sparse_kv_geometry",
    "estimate_sparse_kv_uma_bucket_fit",
    "is_sparse_kv_available",
    "live_sparse_array_count",
    "probe_sparse_kv_capabilities",
    "recommended_sparse_kv_budget_bytes",
    "reset_sparse_kv_probe_cache",
    "validate_use_placement_sparse",
]
