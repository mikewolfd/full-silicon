"""Metal 4 Placement Sparse Buffers (``MTLSparsePageSize16``) <-> Stock MLX zero-copy KV bridge.

Provides hardware GPU-MMU virtual-memory KV caches (``vAttention``-style) and zero-copy
cross-slot / ``PrefixTree`` prefix aliasing on Apple Silicon Macs running macOS 26.4+
(``[MTLDevice supportsPlacementSparse]``), using strictly public stock MLX C++ extension
APIs (zero MLX fork, zero private struct hacks, zero runtime ``nanobind`` dependency).

Hardware invariants enforced by this module (see ``fs-h681``):
  1. Virtual sparse buffers strictly use ``MTLResourceStorageModePrivate`` +
     ``MTLSparsePageSize16`` (16 KiB pages). Direct CPU ``.item()`` / ``np.asarray()``
     on wrapped sparse arrays is forbidden; readbacks must GPU-copy active slices first.
  2. Physical backing pools allocate lazy, growable/shrinkable ``MTLHeapTypePlacement``
     slabs (default ``16 MiB`` = ``1024`` pages per slab, ``MTLStorageModePrivate`` +
     ``maxCompatiblePlacementSparsePageSize = MTLSparsePageSize16``) on demand up to an
     exact decimal ``78%`` UMA ceiling, reclaiming empty slabs automatically via
     ``MTLSharedEvent``-ordered deferred release (zero upfront monolithic allocation!).
  3. ``MTL4CommandQueue`` is scoped strictly to sparse page mapping/unmapping +
     ``MTLSharedEvent`` synchronization with MLX's Metal 3 command stream (never converting
     MLX compute loops into ``MTL4CommandAllocator`` + explicit barriers). Cross-alias
     coherency between distinct virtual slots or buffers aliasing the same physical page
     ALWAYS emits an ``MTLSharedEvent`` fence (``SparseKvAliasFencePrimitive`` /
     ``alias_fence_eager``) — ``MTLBarrierScopeBuffers`` alone is insufficient on Apple GPU.
  4. Readers (``attend_rolling_flash_decode``, bounded slices) read strictly within mapped
     ``[0, valid_len)`` ranges, and writes targeting shared aliased pages (``refcount > 1``)
     transparently execute GPU Copy-on-Write (``skv_ext_copy_pages_u64``) onto fresh private
     pages so shared prefixes can never be corrupted or crash on partial-page boundaries.
     Padded cohort prefill maps only per-slot active ``rem_lens`` pages and enforces GPU-side
     ``valid_lens`` guards on scatter so unmapped pad positions are never written; any masked
     reads across unmapped tail lanes rely on Metal's defined zero-read semantics for
     unmapped placement-sparse pages.
  5. Thread affinity: MLX 0.32.x stores Metal ``CommandEncoder`` per thread in
     ``thread_local`` storage; ``SparseKvPagePool`` binds to its owning GPU execution thread
     and fails closed on cross-thread Metal stream mutations instead of encoding onto a
     wrong thread's empty command queue. Off-thread ``SparseKvSlotBuffer.close()`` queues
     retired buffers and pages for fenced unmap/reclamation on the owning GPU thread.

Cold-cache native extension bootstrap:
  - MLX 0.32.4/0.32.5 links ``nanobind`` internals ABI ``v22`` (``nanobind==3.1.0``).
  - Once compiled into ``$HOME/.cache/fast-silicon/sparse_kv/build_<hash>/`` (or
    ``FAST_SILICON_CACHE_DIR``), subsequent processes load the cached ``.so`` with zero
    ``nanobind`` environment variables or runtime dependency.
  - On a cold cache without ``nanobind`` installed, install ``nanobind==3.1.0`` (macOS arm64)
    or point ``FAST_SILICON_NANOBIND_DIR`` at a directory containing ``nanobind`` headers
    matching MLX's ``NB_INTERNALS_VERSION`` before the first call.

Pure-CPU & Linux safety:
  - Importing this module does NOT import ``mlx`` and does NOT touch Metal.
  - ``SparseKvPagePool``, ``SparseKvSlotBuffer``, ``SparsePrefixPagesChunk``, and
    ``estimate_sparse_kv_uma_bucket_fit`` support injectable mock backends for pure-CPU
    unit testing and Linux CI.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import importlib.machinery
import importlib.util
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

SPARSE_PAGE_SIZE_BYTES: int = 16 * 1024  # MTLSparsePageSize16 = 16 KiB
DEFAULT_SLAB_PAGES: int = 1024  # 16 MiB per growable/shrinkable MTLHeapTypePlacement slab
_COW_STAGING_PAGES: int = 64  # 1 MiB virtual staging buffer (0 B physical RAM)
_GIB: int = 1 << 30
_DECIMAL_GB: int = 1_000_000_000
STANDARD_UMA_BUCKETS_GB: tuple[int, ...] = (8, 16, 24, 36, 48)
DEFAULT_UMA_POLICY_FRACTION: float = 0.78

# ---------------------------------------------------------------------------
# Embedded Zero-Spill Metal 3 Kernels (verified 0 B spill on AGX Apple9/Apple10)
# ---------------------------------------------------------------------------
# Uses `ushort4` (8-byte vectorized bit-exact copy) for BF16/FP16 scatter and
# `ulong` (8-byte coalesced copy) for 16 KiB Copy-on-Write page cloning, with
# explicit GPU-side slot & position bounds guards and 0 B stack spill / 0 B TG SRAM.
# NOTE: Compiled directly via `MTLDevice newLibraryWithSource:` (not `mx.fast.metal_kernel`),
# so all 3 entry points are audited via `compile_and_inspect_msl` in
# `packages/fast-shared/tests/test_sparse_kv_cpu.py::test_sparse_scatter_and_cow_msl_zero_spill_on_macos`
# (pending registration in `spill_guard.py`).
SPARSE_SCATTER_MSL_SOURCE: str = r"""
#include <metal_stdlib>
using namespace metal;

struct ScatterPrefillParams {
  uint b_slots;
  uint b_act;
  uint s_len;
  uint n_kv;
  uint hd;
  uint cap;
  uint start_pos;
  uint has_valid_lens;
};

struct ScatterDecodeParams {
  uint b_slots;
  uint b_act;
  uint s_len;
  uint n_kv;
  uint hd;
  uint cap;
};

struct CopyPagesParams {
  uint n_pages;
  uint src_vpages_limit;
  uint page_u64s;
};

kernel void skv_ext_scatter_prefill_u16_v4(
    device ushort* k_dst [[buffer(0)]],
    device ushort* v_dst [[buffer(1)]],
    device const ushort* k_src [[buffer(2)]],
    device const ushort* v_src [[buffer(3)]],
    device const int* slot_ids [[buffer(4)]],
    device const int* valid_lens [[buffer(5)]],
    constant ScatterPrefillParams& p [[buffer(6)]],
    uint idx [[thread_position_in_grid]]) {
  uint row_elems = p.n_kv * p.hd;
  uint vecs_per_tok = row_elems >> 2;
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
  uint elem_in_tok = vec_in_tok << 2;
  uint h = elem_in_tok / p.hd;
  uint d = elem_in_tok - h * p.hd;
  size_t src_off = ((((size_t)b * p.n_kv + h) * p.s_len + t) * p.hd + d);
  size_t dst_off = (((size_t)slot * p.cap + pos) * row_elems + elem_in_tok);
  *(device ushort4*)(k_dst + dst_off) = *(device const ushort4*)(k_src + src_off);
  *(device ushort4*)(v_dst + dst_off) = *(device const ushort4*)(v_src + src_off);
}

kernel void skv_ext_scatter_decode_u16_v4(
    device ushort* k_dst [[buffer(0)]],
    device ushort* v_dst [[buffer(1)]],
    device const ushort* k_src [[buffer(2)]],
    device const ushort* v_src [[buffer(3)]],
    device const int* slot_ids [[buffer(4)]],
    device const int* pos_ids [[buffer(5)]],
    constant ScatterDecodeParams& p [[buffer(6)]],
    uint idx [[thread_position_in_grid]]) {
  uint row_elems = p.n_kv * p.hd;
  uint vecs_per_tok = row_elems >> 2;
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
  uint elem_in_tok = vec_in_tok << 2;
  uint h = elem_in_tok / p.hd;
  uint d = elem_in_tok - h * p.hd;
  size_t src_off = ((((size_t)b * p.n_kv + h) * p.s_len + t) * p.hd + d);
  size_t dst_off = (((size_t)slot * p.cap + pos) * row_elems + elem_in_tok);
  *(device ushort4*)(k_dst + dst_off) = *(device const ushort4*)(k_src + src_off);
  *(device ushort4*)(v_dst + dst_off) = *(device const ushort4*)(v_src + src_off);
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

// Holds ctx->mu across use_seq allocation, MLX signalEvent+commit, and q4 waitForEvent
// so concurrent callers never invert event ordering, and aborts with -7 if cb == nil.
int32_t skv_begin_unmap_fence(void* ctx_ptr) {
  if (!ctx_ptr) return -1;
  @autoreleasepool {
    auto* ctx = static_cast<SparseKvContext*>(ctx_ptr);
    if (!ctx->q4 || !ctx->ev_use) return -2;
    std::lock_guard<std::mutex> lock(ctx->mu);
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
}

int32_t skv_unmap_pages(void* ctx_ptr,
                        int32_t buf_id,
                        const uint64_t* virt_pages,
                        uint64_t count,
                        int32_t sync_mode) {
  if (!ctx_ptr || !virt_pages || count == 0) return -1;
  @autoreleasepool {
    auto* ctx = static_cast<SparseKvContext*>(ctx_ptr);
    if (sync_mode == 1) {
      skv_mlx_synchronize_gpu();
    } else if (sync_mode == 0) {
      int32_t brc = skv_begin_unmap_fence(ctx_ptr);
      if (brc != 0) return brc;
    }

    uint64_t mval = 0;
    {
      std::lock_guard<std::mutex> lock(ctx->mu);
      if (buf_id < 0 || static_cast<size_t>(buf_id) >= ctx->vbufs.size()) return -2;
      id<MTLBuffer> buf = ctx->vbufs[buf_id];
      uint64_t vpages_limit = ctx->vbuf_pages[buf_id];
      if (!buf || !ctx->q4) return -2;

      std::vector<MTL4UpdateSparseBufferMappingOperation> ops(count);
      for (uint64_t i = 0; i < count; ++i) {
        if (virt_pages[i] >= vpages_limit) return -4;
        ops[i].mode = MTLSparseTextureMappingModeUnmap;
        ops[i].bufferRange = NSMakeRange(static_cast<NSUInteger>(virt_pages[i]), 1);
        ops[i].heapOffset = 0;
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
  uint32_t hd;
  uint32_t cap;
  uint32_t start_pos;
  uint32_t has_valid_lens;
};

struct ScatterDecodeParams {
  uint32_t b_slots;
  uint32_t b_act;
  uint32_t s_len;
  uint32_t n_kv;
  uint32_t hd;
  uint32_t cap;
};

struct CopyPagesParams {
  uint32_t n_pages;
  uint32_t src_vpages_limit;
  uint32_t page_u64s;
};

MTL::Library* get_scatter_lib(mx::metal::Device& d) {
  return d.get_library("skv_ext_scatter_u16_v2_lib", []() { return std::string(kSparseScatterMetalSrc); });
}

void validate_u16_kv_shapes(const mx::array& k_dst,
                            const mx::array& v_dst,
                            const mx::array& k_src,
                            const mx::array& v_src,
                            const mx::array& slot_ids) {
  if (k_dst.ndim() != 4 || v_dst.ndim() != 4 || k_src.ndim() != 4 || v_src.ndim() != 4) {
    throw std::invalid_argument("sparse KV scatter expects 4D k_dst, v_dst, k_src, v_src");
  }
  if (!k_dst.flags().row_contiguous || !v_dst.flags().row_contiguous) {
    throw std::invalid_argument("sparse KV scatter requires row-contiguous k_dst and v_dst");
  }
  if (k_dst.dtype() != mx::bfloat16 && k_dst.dtype() != mx::float16) {
    throw std::invalid_argument("sparse KV scatter expects bfloat16 or float16 dst");
  }
  if (v_dst.dtype() != k_dst.dtype() || k_src.dtype() != k_dst.dtype() || v_src.dtype() != k_dst.dtype()) {
    throw std::invalid_argument("sparse KV scatter dtype mismatch between dst and src");
  }
  if (k_dst.shape() != v_dst.shape() || k_src.shape() != v_src.shape()) {
    throw std::invalid_argument("sparse KV scatter K/V shape mismatch");
  }
  if (k_src.shape(1) != k_dst.shape(2) || k_src.shape(3) != k_dst.shape(3)) {
    throw std::invalid_argument("sparse KV scatter n_kv or head_dim mismatch");
  }
  if ((k_src.shape(3) % 4) != 0) {
    throw std::invalid_argument("sparse KV scatter requires head_dim divisible by 4");
  }
  if (static_cast<size_t>(slot_ids.size()) != static_cast<size_t>(k_src.shape(0))) {
    throw std::invalid_argument("sparse KV scatter slot_ids length mismatch");
  }
}

class SparseKvScatterPrefillPrimitive : public mx::Primitive {
 public:
  explicit SparseKvScatterPrefillPrimitive(mx::Stream s, uint32_t start_pos, bool has_valid_lens)
      : mx::Primitive(s), start_pos_(start_pos), has_valid_lens_(has_valid_lens) {}

  void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("SparseKvScatterPrefillPrimitive requires GPU stream");
  }

  void eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
    const auto& k_dst = inputs[0];
    const auto& v_dst = inputs[1];
    const auto& k_src = inputs[2];
    const auto& v_src = inputs[3];
    const auto& slot_ids = inputs[4];
    const auto& valid_lens = inputs[5];

    outputs[0].copy_shared_buffer(k_dst);
    outputs[1].copy_shared_buffer(v_dst);

    uint32_t b_slots = static_cast<uint32_t>(k_dst.shape(0));
    uint32_t b_act = static_cast<uint32_t>(k_src.shape(0));
    uint32_t n_kv = static_cast<uint32_t>(k_src.shape(1));
    uint32_t s_len = static_cast<uint32_t>(k_src.shape(2));
    uint32_t hd = static_cast<uint32_t>(k_src.shape(3));
    uint32_t cap = static_cast<uint32_t>(k_dst.shape(1));
    if (b_act == 0 || s_len == 0) return;

    uint32_t total_vecs = b_act * s_len * ((n_kv * hd) >> 2);
    ScatterPrefillParams p{b_slots, b_act, s_len, n_kv, hd, cap, start_pos_, has_valid_lens_ ? 1u : 0u};

    auto& dev = mx::metal::device(stream().device);
    auto* lib = get_scatter_lib(dev);
    auto* pso = dev.get_kernel("skv_ext_scatter_prefill_u16_v4", lib);
    auto& enc = mx::metal::get_command_encoder(stream());
    enc.set_compute_pipeline_state(pso);
    enc.set_output_array(outputs[0], 0);
    enc.set_output_array(outputs[1], 1);
    enc.set_input_array(k_src, 2);
    enc.set_input_array(v_src, 3);
    enc.set_input_array(slot_ids, 4);
    enc.set_input_array(valid_lens, 5);
    enc.set_bytes(p, 6);
    uint32_t tg = std::min(256u, std::max(1u, total_vecs));
    enc.dispatch_threads(MTL::Size(total_vecs, 1, 1), MTL::Size(tg, 1, 1));
  }

  const char* name() const override { return "SparseKvScatterPrefill"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const SparseKvScatterPrefillPrimitive*>(&other);
    return o != nullptr && o->start_pos_ == start_pos_ && o->has_valid_lens_ == has_valid_lens_;
  }
  std::vector<mx::Shape> output_shapes(const std::vector<mx::array>& inputs) override {
    return {inputs[0].shape(), inputs[1].shape()};
  }

 private:
  uint32_t start_pos_;
  bool has_valid_lens_;
};

class SparseKvScatterDecodePrimitive : public mx::Primitive {
 public:
  explicit SparseKvScatterDecodePrimitive(mx::Stream s) : mx::Primitive(s) {}

  void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("SparseKvScatterDecodePrimitive requires GPU stream");
  }

  void eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
    const auto& k_dst = inputs[0];
    const auto& v_dst = inputs[1];
    const auto& k_src = inputs[2];
    const auto& v_src = inputs[3];
    const auto& slot_ids = inputs[4];
    const auto& pos_ids = inputs[5];

    outputs[0].copy_shared_buffer(k_dst);
    outputs[1].copy_shared_buffer(v_dst);

    uint32_t b_slots = static_cast<uint32_t>(k_dst.shape(0));
    uint32_t b_act = static_cast<uint32_t>(k_src.shape(0));
    uint32_t n_kv = static_cast<uint32_t>(k_src.shape(1));
    uint32_t s_len = static_cast<uint32_t>(k_src.shape(2));
    uint32_t hd = static_cast<uint32_t>(k_src.shape(3));
    uint32_t cap = static_cast<uint32_t>(k_dst.shape(1));
    if (b_act == 0 || s_len == 0) return;

    uint32_t total_vecs = b_act * s_len * ((n_kv * hd) >> 2);
    ScatterDecodeParams p{b_slots, b_act, s_len, n_kv, hd, cap};

    auto& dev = mx::metal::device(stream().device);
    auto* lib = get_scatter_lib(dev);
    auto* pso = dev.get_kernel("skv_ext_scatter_decode_u16_v4", lib);
    auto& enc = mx::metal::get_command_encoder(stream());
    enc.set_compute_pipeline_state(pso);
    enc.set_output_array(outputs[0], 0);
    enc.set_output_array(outputs[1], 1);
    enc.set_input_array(k_src, 2);
    enc.set_input_array(v_src, 3);
    enc.set_input_array(slot_ids, 4);
    enc.set_input_array(pos_ids, 5);
    enc.set_bytes(p, 6);
    uint32_t tg = std::min(256u, std::max(1u, total_vecs));
    enc.dispatch_threads(MTL::Size(total_vecs, 1, 1), MTL::Size(tg, 1, 1));
  }

  const char* name() const override { return "SparseKvScatterDecode"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    return dynamic_cast<const SparseKvScatterDecodePrimitive*>(&other) != nullptr;
  }
  std::vector<mx::Shape> output_shapes(const std::vector<mx::array>& inputs) override {
    return {inputs[0].shape(), inputs[1].shape()};
  }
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

  m.def("scatter_prefill", [](const mx::array& k_dst, const mx::array& v_dst,
                              const mx::array& k_src, const mx::array& v_src,
                              const mx::array& slot_ids, uint32_t start_pos,
                              std::optional<mx::array> valid_lens) -> std::tuple<mx::array, mx::array> {
    validate_u16_kv_shapes(k_dst, v_dst, k_src, v_src, slot_ids);
    uint64_t cap = static_cast<uint64_t>(k_dst.shape(1));
    uint64_t s_len = static_cast<uint64_t>(k_src.shape(2));
    if (static_cast<uint64_t>(start_pos) + s_len > cap) {
      throw std::invalid_argument("scatter_prefill start_pos + s_len exceeds dst cap");
    }
    auto s = mx::default_stream(mx::Device::gpu);
    auto ks = mx::contiguous(k_src, false, s);
    auto vs = mx::contiguous(v_src, false, s);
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
    auto prim = std::make_shared<SparseKvScatterPrefillPrimitive>(s, start_pos, has_vl);
    auto outs = mx::array::make_arrays(
        {k_dst.shape(), v_dst.shape()},
        {k_dst.dtype(), v_dst.dtype()},
        prim,
        {k_dst, v_dst, ks, vs, sids, vl_arr});
    return {outs[0], outs[1]};
  }, nb::arg("k_dst"), nb::arg("v_dst"), nb::arg("k_src"), nb::arg("v_src"),
     nb::arg("slot_ids"), nb::arg("start_pos"), nb::arg("valid_lens") = std::nullopt);

  m.def("scatter_decode", [](const mx::array& k_dst, const mx::array& v_dst,
                             const mx::array& k_src, const mx::array& v_src,
                             const mx::array& slot_ids, const mx::array& pos_ids) -> std::tuple<mx::array, mx::array> {
    validate_u16_kv_shapes(k_dst, v_dst, k_src, v_src, slot_ids);
    if (static_cast<size_t>(pos_ids.size()) != static_cast<size_t>(k_src.shape(0))) {
      throw std::invalid_argument("sparse KV scatter_decode pos_ids length mismatch");
    }
    auto s = mx::default_stream(mx::Device::gpu);
    auto ks = mx::contiguous(k_src, false, s);
    auto vs = mx::contiguous(v_src, false, s);
    auto sids = mx::contiguous(slot_ids.dtype() == mx::int32 ? slot_ids : mx::astype(slot_ids, mx::int32, s), false, s);
    auto pids = mx::contiguous(pos_ids.dtype() == mx::int32 ? pos_ids : mx::astype(pos_ids, mx::int32, s), false, s);
    auto prim = std::make_shared<SparseKvScatterDecodePrimitive>(s);
    auto outs = mx::array::make_arrays(
        {k_dst.shape(), v_dst.shape()},
        {k_dst.dtype(), v_dst.dtype()},
        prim,
        {k_dst, v_dst, ks, vs, sids, pids});
    return {outs[0], outs[1]};
  });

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
    ) -> tuple[Any, Any]: ...
    def scatter_decode(
        self, k_dst: Any, v_dst: Any, k_src: Any, v_src: Any, slot_ids: Any, pos_ids: Any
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


class SparseKvPagePool:
    """Growable/shrinkable slabbed `MTLHeapTypePlacement` (`MTLSparsePageSize16`) page pool.

    Allocates `0 B` of physical Metal heap at construction, lazily materializing `slab_pages`
    (default `1024` pages = `16 MiB`) placement heaps on demand and automatically releasing
    empty slabs back to XNU once all pages in a slab drop to `refcount == 0`.
    """

    def __init__(
        self,
        *,
        max_phys_pages: int | None = None,
        budget_bytes: int | None = None,
        slab_pages: int = DEFAULT_SLAB_PAGES,
        keep_warm_slabs: int = 0,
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

    def trim_empty_slabs(self, *, sync: bool = True) -> int:
        """Reclaim all currently empty materialized `MTLHeap` slabs back to XNU."""
        with self._lock:
            if self._closed or self._ctx == 0:
                return 0
            if sync:
                self._check_gpu_thread("trim_empty_slabs")
                if self._has_uncommitted_fence:
                    self._backend.commit_map_fence(self._ctx)
                    self._has_uncommitted_fence = False
                self._drain_retired_if_safe_locked()
            elif self._has_uncommitted_fence:
                return 0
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
            avail = self.max_phys_pages - self._allocated_pages
            if avail < n:
                self.oom_rejections += 1
                raise MemoryError(
                    f"SparseKvPagePool OOM: requested {n} pages ({n * self.page_size_bytes} B), "
                    f"only {avail} free of {self.max_phys_pages}"
                )
            return self._alloc_from_slabs_locked(n)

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
            avail = self.max_phys_pages - self._allocated_pages
            if avail < 2 * n:
                self.oom_rejections += 1
                raise MemoryError(
                    f"SparseKvPagePool OOM: requested {2 * n} pages ({2 * n * self.page_size_bytes} B), "
                    f"only {avail} free of {self.max_phys_pages}"
                )
            k_phys = self._alloc_from_slabs_locked(n)
            v_phys = self._alloc_from_slabs_locked(n)
            return k_phys, v_phys

    def retain_pages(self, phys_pages: Sequence[int]) -> None:
        """Increment refcounts on live physical pages (for zero-copy slot or PrefixTree aliasing)."""
        if not phys_pages:
            return
        with self._lock:
            self._require_open()
            norm = [int(p) for p in phys_pages]
            for p in norm:
                if p < 0 or p >= self.max_phys_pages or self._refcounts[p] <= 0:
                    raise ValueError(f"Cannot retain unallocated physical page {p}")
            for p in norm:
                prev = self._refcounts[p]
                self._refcounts[p] = prev + 1
                if prev == 1:
                    self._aliased_pages += 1

    def release_pages(self, phys_pages: Sequence[int]) -> int:
        """Decrement refcounts on physical pages; return number of pages reclaimed to free list.

        Thread-safe (pure Python refcount accounting; empty slabs are queued and reclaimed
        safely without touching another thread's MLX `CommandEncoder`). While a deferred
        Metal 4 fence is open (`_has_uncommitted_fence`), empty slabs stay pending until
        `commit_map_fence()` (or a non-deferred mapping op) signals `ev_map`.
        """
        if not phys_pages:
            return 0
        counts = Counter(int(p) for p in phys_pages)
        freed = 0
        with self._lock:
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
                self._pending_empty_slabs
                and not self._has_uncommitted_fence
                and not self._closed
                and self._ctx != 0
            ):
                self._flush_empty_slabs_locked(sync=False)
        return freed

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
            return self._backend.alloc_virtual_buffer(self._ctx, int(n_pages))

    def release_virtual_buffer(self, buf_id: int) -> None:
        with self._lock:
            if self._closed or self._ctx == 0:
                return
            self._backend.release_virtual_buffer(self._ctx, int(buf_id))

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
            sync_mode = 2 if deferred_fence else 0
            self._backend.unmap_pages(self._ctx, int(buf_id), [int(v) for v in virt_pages], sync_mode)
            self.unmap_calls += 1
            self.pages_unmapped_total += len(virt_pages)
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
    ) -> tuple[Any, Any]:
        with self._lock:
            self._require_open()
            self._check_gpu_thread("scatter_prefill")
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
    ) -> tuple[Any, Any]:
        with self._lock:
            self._require_open()
            self._check_gpu_thread("scatter_decode")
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
            }

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._retired_cross_thread.clear()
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
    """Per-layer placement-sparse `(B_slots, Cap_aligned, n_kv, head_dim)` KV slot pair.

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
        dtype_name: Literal["bfloat16", "float16"] = "bfloat16",
    ) -> None:
        if dtype_name not in ("bfloat16", "float16"):
            raise ValueError(f"Unsupported sparse KV dtype_name: {dtype_name!r}")
        self.pool = pool
        self.b_slots = int(b_slots)
        self.requested_cap = int(cap)
        self.n_kv = int(n_kv)
        self.head_dim = int(head_dim)
        self.dtype_name: str = dtype_name
        self.dtype_bytes: int = 2

        self.tok_bytes, self.toks_per_page, self.cap_aligned, self.pages_per_slot = (
            compute_sparse_kv_geometry(
                self.requested_cap,
                self.n_kv,
                self.head_dim,
                dtype_bytes=self.dtype_bytes,
                page_size_bytes=pool.page_size_bytes,
            )
        )
        self.total_virt_pages: int = self.b_slots * self.pages_per_slot
        shape = (self.b_slots, self.cap_aligned, self.n_kv, self.head_dim)

        self._closed: bool = True
        self._k_buf_id: int = -1
        self._v_buf_id: int = -1
        self.k_buf: Any = None
        self.v_buf: Any = None
        self._slot_k_pages: list[list[int | None]] = []
        self._slot_v_pages: list[list[int | None]] = []
        self._mapped_k_count: int = 0
        self._mapped_v_count: int = 0
        self._needs_alias_fence: bool = False

        self._k_buf_id, self._k_virt_alloc_bytes, self._k_raw_ptr = pool.alloc_virtual_buffer(
            self.total_virt_pages
        )
        try:
            self._v_buf_id, self._v_virt_alloc_bytes, self._v_raw_ptr = pool.alloc_virtual_buffer(
                self.total_virt_pages
            )
        except Exception:
            pool.release_virtual_buffer(self._k_buf_id)
            self._k_buf_id = -1
            raise

        try:
            self.k_buf = pool.wrap_virtual_buffer(self._k_buf_id, shape, dtype_name=dtype_name)
            self.v_buf = pool.wrap_virtual_buffer(self._v_buf_id, shape, dtype_name=dtype_name)
        except Exception:
            self.k_buf = None
            self.v_buf = None
            pool.release_virtual_buffer(self._k_buf_id)
            pool.release_virtual_buffer(self._v_buf_id)
            self._k_buf_id = -1
            self._v_buf_id = -1
            raise

        self._slot_k_pages = [[None] * self.pages_per_slot for _ in range(self.b_slots)]
        self._slot_v_pages = [[None] * self.pages_per_slot for _ in range(self.b_slots)]
        self._closed = False

    @property
    def virtual_reserved_bytes(self) -> int:
        return 2 * self.total_virt_pages * self.pool.page_size_bytes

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

    def slot_mapped_pages(self, slot_id: int) -> tuple[int, int]:
        sid = self._check_slot(slot_id)
        nk = sum(1 for p in self._slot_k_pages[sid] if p is not None)
        nv = sum(1 for p in self._slot_v_pages[sid] if p is not None)
        return nk, nv

    def _check_slot(self, slot_id: int) -> int:
        sid = int(slot_id)
        if sid < 0 or sid >= self.b_slots:
            raise ValueError(f"slot_id={sid} out of bounds for b_slots={self.b_slots}")
        return sid

    def _virt_page(self, slot_id: int, local_page: int) -> int:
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

        for sid, lp in cow_entries:
            kp = self._slot_k_pages[sid][lp]
            vp = self._slot_v_pages[sid][lp]
            if kp is not None and self.pool.page_refcount(kp) > 1:
                k_vpages.append(self._virt_page(sid, lp))
                k_old.append(kp)
                k_locs.append((sid, lp))
            if vp is not None and self.pool.page_refcount(vp) > 1:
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
        """Batch-map missing pages and GPU-CoW any shared pages for per-slot write spans."""
        if not slot_ids:
            return 0
        if len(slot_ids) != len(start_positions):
            raise ValueError("slot_ids and start_positions length mismatch")
        if isinstance(s_len, int):
            if s_len <= 0:
                return 0
            per_slot_lens = [int(s_len)] * len(slot_ids)
        else:
            per_slot_lens = [int(x) for x in s_len]
            if len(per_slot_lens) != len(slot_ids):
                raise ValueError("slot_ids and s_len length mismatch")

        need_entries: list[tuple[int, int]] = []
        seen_need: set[tuple[int, int]] = set()
        cow_entries: list[tuple[int, int]] = []
        seen_cow: set[tuple[int, int]] = set()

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
            k_row = self._slot_k_pages[sid]
            v_row = self._slot_v_pages[sid]
            for lp in range(p0, p1):
                kp = k_row[lp]
                vp = v_row[lp]
                if kp is None or vp is None:
                    if (kp is None) != (vp is None):
                        raise RuntimeError(f"Corrupted K/V sparse page symmetry at slot={sid} page={lp}")
                    key = (sid, lp)
                    if key not in seen_need:
                        seen_need.add(key)
                        need_entries.append(key)
                else:
                    if self.pool.page_refcount(kp) > 1 or self.pool.page_refcount(vp) > 1:
                        key = (sid, lp)
                        if key not in seen_cow:
                            seen_cow.add(key)
                            cow_entries.append(key)

        if cow_entries:
            self._cow_clone_shared_pages(cow_entries)

        if not need_entries:
            return 0

        n_new = len(need_entries)
        k_phys, v_phys = self.pool.alloc_kv_pages(n_new)
        v_pages = [self._virt_page(sid, lp) for sid, lp in need_entries]

        k_mapped = False
        try:
            self.pool.map_pages(self._k_buf_id, v_pages, k_phys, deferred_fence=True)
            k_mapped = True
            self.pool.map_pages(self._v_buf_id, v_pages, v_phys, deferred_fence=deferred_fence)
        except Exception:
            if k_mapped:
                try:
                    self.pool.unmap_pages(self._k_buf_id, v_pages, deferred_fence=False)
                except Exception:
                    pass
            self.pool.release_pages(k_phys + v_phys)
            raise

        for (sid, lp), kp, vp in zip(need_entries, k_phys, v_phys):
            self._slot_k_pages[sid][lp] = kp
            self._slot_v_pages[sid][lp] = vp
        self._mapped_k_count += n_new
        self._mapped_v_count += n_new
        return n_new

    def apply_alias_fence_if_needed(self) -> bool:
        """Emit lazy `MTLSharedEvent` alias fence on `(k_buf, v_buf)` if aliasing occurred."""
        if not self._needs_alias_fence:
            return False
        self.k_buf, self.v_buf = self.pool.alias_fence_arrays(self.k_buf, self.v_buf)
        self._needs_alias_fence = False
        return True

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
        sid = self._check_slot(slot_id)
        s0 = int(start_tok)
        if s0 < 0 or (s0 % self.toks_per_page) != 0:
            raise ValueError(
                f"Aliased prefix start_tok={s0} must be a non-negative multiple of toks_per_page={self.toks_per_page}"
            )
        n_pages = len(k_phys_pages)
        if n_pages != len(v_phys_pages):
            raise ValueError("k_phys_pages and v_phys_pages length mismatch")
        if n_pages == 0:
            return 0
        p0 = s0 // self.toks_per_page
        p1 = p0 + n_pages
        if p1 > self.pages_per_slot:
            raise ValueError(f"Aliased page range [{p0}, {p1}) exceeds pages_per_slot={self.pages_per_slot}")

        k_list = [int(p) for p in k_phys_pages]
        v_list = [int(p) for p in v_phys_pages]
        # Retain BEFORE mapping / releasing old pages so self-aliasing never drops refcount to 0.
        self.pool.retain_pages(k_list)
        try:
            self.pool.retain_pages(v_list)
        except Exception:
            self.pool.release_pages(k_list)
            raise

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
            self.pool.map_pages(self._k_buf_id, v_pages, k_list, deferred_fence=True)
            k_mapped = True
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
        for offset, lp in enumerate(range(p0, p1)):
            k_row[lp] = k_list[offset]
            v_row[lp] = v_list[offset]
        self._mapped_k_count += n_pages - old_k_cnt
        self._mapped_v_count += n_pages - old_v_cnt
        if old_pages:
            self.pool.release_pages(old_pages)

        self.pool.alias_ops_total += 1
        self._needs_alias_fence = True
        if not deferred_fence:
            self.apply_alias_fence_if_needed()
        return n_pages * self.toks_per_page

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
        n_pages = n_tok // self.toks_per_page
        if n_pages > self.pages_per_slot:
            raise ValueError(f"n_tokens={n_tok} exceeds cap_aligned={self.cap_aligned}")
        k_src = self._slot_k_pages[s_src][:n_pages]
        v_src = self._slot_v_pages[s_src][:n_pages]
        if any(p is None for p in k_src) or any(p is None for p in v_src):
            raise ValueError(f"src_slot={s_src} does not have all {n_pages} prefix pages mapped")
        return self.map_aliased_pages(
            s_dst,
            0,
            [int(p) for p in k_src],  # type: ignore[arg-type]
            [int(p) for p in v_src],  # type: ignore[arg-type]
            deferred_fence=deferred_fence,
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
        p0 = s0 // self.toks_per_page
        p1 = s1 // self.toks_per_page
        k_raw = self._slot_k_pages[sid][p0:p1]
        v_raw = self._slot_v_pages[sid][p0:p1]
        if any(p is None for p in k_raw) or any(p is None for p in v_raw):
            raise ValueError(f"slot={sid} range [{s0}, {s1}) contains unmapped sparse pages")
        k_phys = tuple(int(p) for p in k_raw)  # type: ignore[arg-type]
        v_phys = tuple(int(p) for p in v_raw)  # type: ignore[arg-type]
        self.pool.retain_pages(k_phys)
        try:
            self.pool.retain_pages(v_phys)
        except Exception:
            self.pool.release_pages(k_phys)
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
    ) -> None:
        s_len = int(k_src.shape[2])
        if s_len == 0 or not slot_ids_host:
            return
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
    ) -> None:
        s_len = int(k_src.shape[2])
        if s_len == 0 or not slot_ids_host:
            return
        if not already_mapped:
            self.ensure_mapped_batch_for_write(
                slot_ids_host, positions_host, s_len, deferred_fence=False
            )
        self.k_buf, self.v_buf = self.pool.scatter_decode(
            self.k_buf, self.v_buf, k_src, v_src, slot_ids_arr, pos_ids_arr
        )

    def reset_slots(self, slot_ids: Sequence[int], *, deferred_fence: bool = False) -> int:
        """Unmap all physical pages held by `slot_ids` and release their pool refcounts."""
        if not slot_ids or self._closed:
            return 0
        k_vpages: list[int] = []
        v_vpages: list[int] = []
        rel_pages: list[int] = []
        for raw_sid in slot_ids:
            sid = self._check_slot(raw_sid)
            k_row = self._slot_k_pages[sid]
            v_row = self._slot_v_pages[sid]
            for lp in range(self.pages_per_slot):
                kp = k_row[lp]
                vp = v_row[lp]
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
        self._closed = True
        self.k_buf = None
        self.v_buf = None
        if not self.pool.closed:
            same_thread = (
                self.pool.gpu_thread_id is None
                or threading.get_ident() == self.pool.gpu_thread_id
            )
            if same_thread and not sys.is_finalizing():
                # Re-enable temporarily so reset_slots can unmap cleanly on the owning GPU thread.
                self._closed = False
                try:
                    self.reset_slots(list(range(self.b_slots)), deferred_fence=False)
                finally:
                    self._closed = True
                if self._k_buf_id >= 0:
                    self.pool.release_virtual_buffer(self._k_buf_id)
                if self._v_buf_id >= 0:
                    self.pool.release_virtual_buffer(self._v_buf_id)
            else:
                # Cross-thread or interpreter shutdown: never release pages or virtual buffers
                # without an unmap fence on the owning GPU thread; clear slot metadata and
                # enqueue retirement for fenced drainage on the owning GPU thread.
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
                self._mapped_k_count = 0
                self._mapped_v_count = 0
                if not sys.is_finalizing() and (self._k_buf_id >= 0 or self._v_buf_id >= 0):
                    self.pool.retire_slot_buffer_cross_thread(
                        self._k_buf_id, self._v_buf_id, k_vpages, v_vpages, rel
                    )

    def __del__(self) -> None:
        try:
            if not getattr(self, "_closed", True):
                self.close()
        except Exception:
            pass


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
    "DEFAULT_SLAB_PAGES",
    "DEFAULT_UMA_POLICY_FRACTION",
    "SPARSE_PAGE_SIZE_BYTES",
    "SPARSE_SCATTER_MSL_SOURCE",
    "STANDARD_UMA_BUCKETS_GB",
    "SparseKvCapabilities",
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
