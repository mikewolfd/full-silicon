"""Portable C++17 JIT native kernels for `vpack_ivf.py` (`IVFPQ4DIndex` & `IVFMaxSimIndex`).

Zero `mlx` imports; supports Apple Silicon ARM64 NEON + Accelerate AMX + GCD,
x86_64 AVX2 + `std::thread`, and portable C++17 scalar + `std::thread` fallback.

Kernels packaged here:
  1. `ivf_soar_batch_topk` & `ivf_soar_score_slot_exact_f32`:
     IVF-PQ4D 6-bit FastScan supporting optional per-list additive `mu_c` bias
     (zero-SGEMM collinear cluster-mean residuals), SOAR pre-polish `slot_vec_idx`
     deduplication, optional `allow_vidx_bitset` block-skipping, exact zero-norm
     doc sentinel, `NaN`-safe query handling, and deterministic `(-score, doc_id)`
     tie-breaking even under large exact ties.
  2. `ivf_count_allowed_per_list`:
     Fast per-list allowed-entry counter over vector-index bitsets (for SOAR
     filtered cardinality planning).
  3. `warp_select_route_batch`:
     Generational-stamp 16-byte single-cache-line sparse-accumulator `WARP_SELECT`
     routing with dynamic `m_i = sim[nprobe]` missing-token imputation, native
     `allow_bitset` filtering + backfill, and deterministic `(-score, doc_id)` ties.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import threading
from typing import TYPE_CHECKING

from fast_search.backends.cpu import (
    CpuBackendMode,
    _compiler_fingerprint,
    _default_cache_dir,
    _find_cxx_compiler,
    cpu_compile_flags,
    detect_cpu_isa,
    resolve_cpu_backend,
)

if TYPE_CHECKING:
    import numpy as np

_NATIVE_LIB_LOCK = threading.Lock()
_NATIVE_LIB_CACHE: dict[tuple[str, str], ctypes.CDLL | None] = {}

_VPACK_IVF_NATIVE_CPP = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__APPLE__)
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK 1
#endif
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#endif

#if !defined(FS_IVF_FORCE_SCALAR) && (defined(__aarch64__) || defined(_M_ARM64))
#include <arm_neon.h>
#define FS_IVF_ARM64 1
#else
#define FS_IVF_ARM64 0
#endif

#if !defined(FS_IVF_FORCE_SCALAR) && !FS_IVF_ARM64 && defined(__AVX2__)
#include <immintrin.h>
#define FS_IVF_AVX2 1
#else
#define FS_IVF_AVX2 0
#endif

namespace {

static inline int ivf_min(int a, int b) { return a < b ? a : b; }
static inline int ivf_max(int a, int b) { return a > b ? a : b; }

static int detect_workers(int max_threads, int hard_cap = 64) {
    if (max_threads > 0) return ivf_max(1, ivf_min(max_threads, hard_cap));
    const char* env = std::getenv("OMP_NUM_THREADS");
    if (env && *env) {
        int v = std::atoi(env);
        if (v > 0) return ivf_max(1, ivf_min(v, hard_cap));
    }
    unsigned hc = std::thread::hardware_concurrency();
    int hw = hc > 0 ? static_cast<int>(hc) : 1;
    return ivf_max(1, ivf_min(hw, hard_cap));
}

template <typename Fn>
static void parallel_for_chunks(int n_tasks, Fn&& fn) {
    if (n_tasks <= 1) {
        if (n_tasks == 1) fn(0);
        return;
    }
#if defined(__APPLE__)
    struct Ctx {
        Fn* fp;
    } ctx{&fn};
    dispatch_apply_f(
        static_cast<size_t>(n_tasks),
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
        &ctx,
        [](void* raw, size_t idx) { (*static_cast<Ctx*>(raw)->fp)(static_cast<int>(idx)); }
    );
#else
    std::vector<std::thread> threads;
    threads.reserve(static_cast<size_t>(n_tasks - 1));
    for (int t = 1; t < n_tasks; ++t) {
        threads.emplace_back([&fn, t]() { fn(t); });
    }
    fn(0);
    for (auto& th : threads) th.join();
#endif
}

static inline bool bitset_allows(const uint64_t* __restrict__ bs, int bs_words, int32_t idx) {
    if (idx < 0) return false;
    const int w = idx >> 6;
    if (w >= bs_words) return false;
    return ((bs[w] >> (idx & 63)) & 1ULL) != 0ULL;
}

static inline float fp16_bits_to_f32(uint16_t h) {
#if FS_IVF_ARM64 && (defined(__ARM_FP16_FORMAT_IEEE) || defined(__FLT16_MANT_DIG__))
    __fp16 f;
    std::memcpy(&f, &h, sizeof(h));
    return static_cast<float>(f);
#else
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03FFu;
            out = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float res;
    std::memcpy(&res, &out, sizeof(res));
    return res;
#endif
}

// ============================================================================
// 1. SOAR + Per-List mu_c IVF-PQ4D FastScan Kernel
// ============================================================================

struct ScoreSlot {
    float score;
    int32_t slot;
    int64_t doc_id;
};

static inline bool is_better_slot(
    float sc_a, int64_t did_a, int32_t s_a,
    float sc_b, int64_t did_b, int32_t s_b
) {
    if (sc_a != sc_b) return sc_a > sc_b;
    if (did_a != did_b) return did_a < did_b;
    return s_a < s_b;
}

struct HitWorseFirst {
    inline bool operator()(const ScoreSlot& a, const ScoreSlot& b) const {
        return is_better_slot(a.score, a.doc_id, a.slot, b.score, b.doc_id, b.slot);
    }
};

struct HitBetterFirst {
    inline bool operator()(const ScoreSlot& a, const ScoreSlot& b) const {
        return is_better_slot(a.score, a.doc_id, a.slot, b.score, b.doc_id, b.slot);
    }
};

struct FlatTopK {
    ScoreSlot* data;
    int size;
    int cap;
    float thresh;

    inline void init(ScoreSlot* ptr, int k) {
        data = ptr;
        size = 0;
        cap = k;
        thresh = -1e30f;
    }

    inline void push(float score, int32_t slot, int64_t doc_id) {
        if (cap <= 0 || std::isnan(score)) return;
        if (size < cap) {
            data[size++] = ScoreSlot{score, slot, doc_id};
            std::push_heap(data, data + size, HitWorseFirst{});
            if (size == cap) thresh = data[0].score;
        } else if (is_better_slot(score, doc_id, slot, data[0].score, data[0].doc_id, data[0].slot)) {
            std::pop_heap(data, data + size, HitWorseFirst{});
            data[size - 1] = ScoreSlot{score, slot, doc_id};
            std::push_heap(data, data + size, HitWorseFirst{});
            thresh = data[0].score;
        }
    }
};

#if defined(__clang__)
#pragma clang fp contract(off)
#endif
static void build_pq4d_luts_u8_single(
    const float* __restrict__ qr,
    const float* __restrict__ codebook_f32,
    int D,
    int has_scale_bias,
    int q_max_int,
    uint8_t* __restrict__ dst_u8,
    float* __restrict__ out_scale,
    float* __restrict__ out_bias,
    float* __restrict__ out_f32_lut
) {
    const int G = D / 4;
    alignas(64) float cb0[16], cb1[16], cb2[16], cb3[16], cb_hn2[16];
    bool cb_nonfinite = false;
    for (int c = 0; c < 16; ++c) {
        cb0[c] = codebook_f32[c * 4 + 0];
        cb1[c] = codebook_f32[c * 4 + 1];
        cb2[c] = codebook_f32[c * 4 + 2];
        cb3[c] = codebook_f32[c * 4 + 3];
        cb_hn2[c] = has_scale_bias ? 0.0f : (0.5f * (cb0[c]*cb0[c] + cb1[c]*cb1[c] + cb2[c]*cb2[c] + cb3[c]*cb3[c]));
        if (!std::isfinite(cb0[c]) || !std::isfinite(cb1[c]) || !std::isfinite(cb2[c]) || !std::isfinite(cb3[c])) {
            cb_nonfinite = true;
        }
    }
    bool q_nonfinite = cb_nonfinite;
    if (!q_nonfinite) {
        for (int d = 0; d < D; ++d) {
            if (!std::isfinite(qr[d])) { q_nonfinite = true; break; }
        }
    }
    std::vector<float> local_t;
    float* t_buf = out_f32_lut;
    if (!t_buf) {
        local_t.resize(static_cast<size_t>(G) * 16);
        t_buf = local_t.data();
    }
    if (q_nonfinite) {
        *out_scale = std::nanf("");
        *out_bias = std::nanf("");
        std::memset(dst_u8, 0, static_cast<size_t>(G) * 16);
        if (out_f32_lut) {
            const float nanv = std::nanf("");
            for (size_t i = 0; i < static_cast<size_t>(G) * 16; ++i) t_buf[i] = nanv;
        }
        return;
    }

    std::vector<float> mins(static_cast<size_t>(G));
    double sum_min = 0.0;
    float max_span = 0.0f;
    const float qmax_f = static_cast<float>(q_max_int);

#if FS_IVF_ARM64
    const float32x4_t c0_0=vld1q_f32(cb0+0), c0_1=vld1q_f32(cb0+4), c0_2=vld1q_f32(cb0+8), c0_3=vld1q_f32(cb0+12);
    const float32x4_t c1_0=vld1q_f32(cb1+0), c1_1=vld1q_f32(cb1+4), c1_2=vld1q_f32(cb1+8), c1_3=vld1q_f32(cb1+12);
    const float32x4_t c2_0=vld1q_f32(cb2+0), c2_1=vld1q_f32(cb2+4), c2_2=vld1q_f32(cb2+8), c2_3=vld1q_f32(cb2+12);
    const float32x4_t c3_0=vld1q_f32(cb3+0), c3_1=vld1q_f32(cb3+4), c3_2=vld1q_f32(cb3+8), c3_3=vld1q_f32(cb3+12);
    const float32x4_t hn_0=vld1q_f32(cb_hn2+0), hn_1=vld1q_f32(cb_hn2+4), hn_2=vld1q_f32(cb_hn2+8), hn_3=vld1q_f32(cb_hn2+12);
    for (int g = 0; g < G; ++g) {
        float32x4_t q0=vdupq_n_f32(qr[g*4+0]), q1=vdupq_n_f32(qr[g*4+1]), q2=vdupq_n_f32(qr[g*4+2]), q3=vdupq_n_f32(qr[g*4+3]);
        float32x4_t v0 = vsubq_f32(vaddq_f32(vaddq_f32(vaddq_f32(vmulq_f32(q0, c0_0), vmulq_f32(q1, c1_0)), vmulq_f32(q2, c2_0)), vmulq_f32(q3, c3_0)), hn_0);
        float32x4_t v1 = vsubq_f32(vaddq_f32(vaddq_f32(vaddq_f32(vmulq_f32(q0, c0_1), vmulq_f32(q1, c1_1)), vmulq_f32(q2, c2_1)), vmulq_f32(q3, c3_1)), hn_1);
        float32x4_t v2 = vsubq_f32(vaddq_f32(vaddq_f32(vaddq_f32(vmulq_f32(q0, c0_2), vmulq_f32(q1, c1_2)), vmulq_f32(q2, c2_2)), vmulq_f32(q3, c3_2)), hn_2);
        float32x4_t v3 = vsubq_f32(vaddq_f32(vaddq_f32(vaddq_f32(vmulq_f32(q0, c0_3), vmulq_f32(q1, c1_3)), vmulq_f32(q2, c2_3)), vmulq_f32(q3, c3_3)), hn_3);
        float* tg = t_buf + static_cast<size_t>(g) * 16;
        vst1q_f32(tg+0, v0); vst1q_f32(tg+4, v1); vst1q_f32(tg+8, v2); vst1q_f32(tg+12, v3);
        float mn = vminvq_f32(vminq_f32(vminq_f32(v0, v1), vminq_f32(v2, v3)));
        float mx = vmaxvq_f32(vmaxq_f32(vmaxq_f32(v0, v1), vmaxq_f32(v2, v3)));
        mins[g] = mn; sum_min += static_cast<double>(mn);
        float span = mx - mn; if (span > max_span) max_span = span;
    }
#else
    for (int g = 0; g < G; ++g) {
        const float q0=qr[g*4+0], q1=qr[g*4+1], q2=qr[g*4+2], q3=qr[g*4+3];
        float* tg = t_buf + static_cast<size_t>(g) * 16;
        float mn = 1e30f, mx = -1e30f;
        for (int c = 0; c < 16; ++c) {
            float v = (((q0*cb0[c] + q1*cb1[c]) + q2*cb2[c]) + q3*cb3[c]) - cb_hn2[c];
            tg[c] = v; if (v < mn) mn = v; if (v > mx) mx = v;
        }
        mins[g] = mn; sum_min += static_cast<double>(mn);
        float span = mx - mn; if (span > max_span) max_span = span;
    }
#endif

    if (!std::isfinite(max_span) || !std::isfinite(sum_min)) {
        *out_scale = std::nanf("");
        *out_bias = std::nanf("");
        std::memset(dst_u8, 0, static_cast<size_t>(G) * 16);
        if (out_f32_lut) {
            const float nanv = std::nanf("");
            for (size_t i = 0; i < static_cast<size_t>(G) * 16; ++i) t_buf[i] = nanv;
        }
        return;
    }
    const float sc = (max_span > 1e-12f) ? (max_span / qmax_f) : 0.0f;
    const float inv_sc = (max_span > 1e-12f) ? (qmax_f / max_span) : 0.0f;
    *out_scale = sc;
    *out_bias = static_cast<float>(sum_min);

#if FS_IVF_ARM64
    const float32x4_t v_inv = vdupq_n_f32(inv_sc);
    const float32x4_t v_zero = vdupq_n_f32(0.0f);
    const float32x4_t v_qmax = vdupq_n_f32(qmax_f);
    for (int g = 0; g < G; ++g) {
        const float32x4_t v_mn = vdupq_n_f32(mins[g]);
        const float* tg = t_buf + static_cast<size_t>(g) * 16;
        auto q4 = [&](int off) -> uint32x4_t {
            float32x4_t x = vmulq_f32(vsubq_f32(vld1q_f32(tg + off), v_mn), v_inv);
            return vcvtnq_u32_f32(vmaxq_f32(v_zero, vminq_f32(v_qmax, x)));
        };
        uint16x8_t p01 = vcombine_u16(vmovn_u32(q4(0)), vmovn_u32(q4(4)));
        uint16x8_t p23 = vcombine_u16(vmovn_u32(q4(8)), vmovn_u32(q4(12)));
        vst1q_u8(dst_u8 + static_cast<size_t>(g) * 16, vcombine_u8(vmovn_u16(p01), vmovn_u16(p23)));
    }
#else
    for (int g = 0; g < G; ++g) {
        const float mn = mins[g];
        const float* tg = t_buf + static_cast<size_t>(g) * 16;
        uint8_t* dg = dst_u8 + static_cast<size_t>(g) * 16;
        for (int c = 0; c < 16; ++c) {
            int iv = static_cast<int>(std::lrintf((tg[c] - mn) * inv_sc));
            dg[c] = static_cast<uint8_t>(ivf_max(0, ivf_min(q_max_int, iv)));
        }
    }
#endif
}
#if defined(__clang__)
#pragma clang fp contract(on)
#endif

static __attribute__((noinline)) void pq4d_blk64_1q_lut6_2u_kernel(
    const uint8_t* __restrict__ blk0,
    const uint8_t* __restrict__ blk1,
    const uint8_t* __restrict__ lq,
    int n_bytes,
    uint16_t* __restrict__ out64
) {
#if FS_IVF_ARM64
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    uint16x8_t a0=vdupq_n_u16(0), a1=vdupq_n_u16(0), a2=vdupq_n_u16(0), a3=vdupq_n_u16(0);
    uint16x8_t b0=vdupq_n_u16(0), b1=vdupq_n_u16(0), b2=vdupq_n_u16(0), b3=vdupq_n_u16(0);
    int m = 0;
    for (; m + 2 <= n_bytes; m += 2) {
        const size_t o0 = static_cast<size_t>(m) * 32, o1 = static_cast<size_t>(m + 1) * 32;
        uint8x16_t ll0 = vld1q_u8(lq + o0), lh0 = vld1q_u8(lq + o0 + 16);
        uint8x16_t x0 = vld1q_u8(blk0 + o0), x1 = vld1q_u8(blk0 + o0 + 16);
        uint8x16_t x2 = vld1q_u8(blk1 + o0), x3 = vld1q_u8(blk1 + o0 + 16);
        uint8x16_t s0 = vaddq_u8(vqtbl1q_u8(ll0, vandq_u8(x0, m0f)), vqtbl1q_u8(lh0, vshrq_n_u8(x0, 4)));
        uint8x16_t s1 = vaddq_u8(vqtbl1q_u8(ll0, vandq_u8(x1, m0f)), vqtbl1q_u8(lh0, vshrq_n_u8(x1, 4)));
        uint8x16_t s2 = vaddq_u8(vqtbl1q_u8(ll0, vandq_u8(x2, m0f)), vqtbl1q_u8(lh0, vshrq_n_u8(x2, 4)));
        uint8x16_t s3 = vaddq_u8(vqtbl1q_u8(ll0, vandq_u8(x3, m0f)), vqtbl1q_u8(lh0, vshrq_n_u8(x3, 4)));

        uint8x16_t ll1 = vld1q_u8(lq + o1), lh1 = vld1q_u8(lq + o1 + 16);
        x0 = vld1q_u8(blk0 + o1); x1 = vld1q_u8(blk0 + o1 + 16);
        x2 = vld1q_u8(blk1 + o1); x3 = vld1q_u8(blk1 + o1 + 16);
        s0 = vaddq_u8(s0, vaddq_u8(vqtbl1q_u8(ll1, vandq_u8(x0, m0f)), vqtbl1q_u8(lh1, vshrq_n_u8(x0, 4))));
        s1 = vaddq_u8(s1, vaddq_u8(vqtbl1q_u8(ll1, vandq_u8(x1, m0f)), vqtbl1q_u8(lh1, vshrq_n_u8(x1, 4))));
        s2 = vaddq_u8(s2, vaddq_u8(vqtbl1q_u8(ll1, vandq_u8(x2, m0f)), vqtbl1q_u8(lh1, vshrq_n_u8(x2, 4))));
        s3 = vaddq_u8(s3, vaddq_u8(vqtbl1q_u8(ll1, vandq_u8(x3, m0f)), vqtbl1q_u8(lh1, vshrq_n_u8(x3, 4))));

        a0=vaddw_u8(a0,vget_low_u8(s0)); a1=vaddw_high_u8(a1,s0);
        a2=vaddw_u8(a2,vget_low_u8(s1)); a3=vaddw_high_u8(a3,s1);
        b0=vaddw_u8(b0,vget_low_u8(s2)); b1=vaddw_high_u8(b1,s2);
        b2=vaddw_u8(b2,vget_low_u8(s3)); b3=vaddw_high_u8(b3,s3);
    }
    if (m < n_bytes) {
        const size_t off = static_cast<size_t>(m) * 32;
        uint8x16_t ll = vld1q_u8(lq + off), lh = vld1q_u8(lq + off + 16);
        uint8x16_t x0 = vld1q_u8(blk0 + off), x1 = vld1q_u8(blk0 + off + 16);
        uint8x16_t x2 = vld1q_u8(blk1 + off), x3 = vld1q_u8(blk1 + off + 16);
        uint8x16_t s0 = vaddq_u8(vqtbl1q_u8(ll, vandq_u8(x0, m0f)), vqtbl1q_u8(lh, vshrq_n_u8(x0, 4)));
        uint8x16_t s1 = vaddq_u8(vqtbl1q_u8(ll, vandq_u8(x1, m0f)), vqtbl1q_u8(lh, vshrq_n_u8(x1, 4)));
        uint8x16_t s2 = vaddq_u8(vqtbl1q_u8(ll, vandq_u8(x2, m0f)), vqtbl1q_u8(lh, vshrq_n_u8(x2, 4)));
        uint8x16_t s3 = vaddq_u8(vqtbl1q_u8(ll, vandq_u8(x3, m0f)), vqtbl1q_u8(lh, vshrq_n_u8(x3, 4)));
        a0=vaddw_u8(a0,vget_low_u8(s0)); a1=vaddw_high_u8(a1,s0);
        a2=vaddw_u8(a2,vget_low_u8(s1)); a3=vaddw_high_u8(a3,s1);
        b0=vaddw_u8(b0,vget_low_u8(s2)); b1=vaddw_high_u8(b1,s2);
        b2=vaddw_u8(b2,vget_low_u8(s3)); b3=vaddw_high_u8(b3,s3);
    }
    vst1q_u16(out64+0, a0);  vst1q_u16(out64+8, a1);  vst1q_u16(out64+16, a2); vst1q_u16(out64+24, a3);
    vst1q_u16(out64+32, b0); vst1q_u16(out64+40, b1); vst1q_u16(out64+48, b2); vst1q_u16(out64+56, b3);
#elif FS_IVF_AVX2
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i zero = _mm256_setzero_si256();
    __m256i a_lo = zero, a_hi = zero, b_lo = zero, b_hi = zero;
    int m = 0;
    for (; m + 2 <= n_bytes; m += 2) {
        const size_t o0 = static_cast<size_t>(m) * 32, o1 = o0 + 32;
        const __m256i ll0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lq + o0)));
        const __m256i lh0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lq + o0 + 16)));
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk0 + o0));
        const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk1 + o0));
        __m256i sa = _mm256_add_epi8(
            _mm256_shuffle_epi8(ll0, _mm256_and_si256(x0, m0f)),
            _mm256_shuffle_epi8(lh0, _mm256_and_si256(_mm256_srli_epi16(x0, 4), m0f))
        );
        __m256i sb = _mm256_add_epi8(
            _mm256_shuffle_epi8(ll0, _mm256_and_si256(y0, m0f)),
            _mm256_shuffle_epi8(lh0, _mm256_and_si256(_mm256_srli_epi16(y0, 4), m0f))
        );
        const __m256i ll1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lq + o1)));
        const __m256i lh1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lq + o1 + 16)));
        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk0 + o1));
        const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk1 + o1));
        sa = _mm256_add_epi8(sa, _mm256_add_epi8(
            _mm256_shuffle_epi8(ll1, _mm256_and_si256(x1, m0f)),
            _mm256_shuffle_epi8(lh1, _mm256_and_si256(_mm256_srli_epi16(x1, 4), m0f))
        ));
        sb = _mm256_add_epi8(sb, _mm256_add_epi8(
            _mm256_shuffle_epi8(ll1, _mm256_and_si256(y1, m0f)),
            _mm256_shuffle_epi8(lh1, _mm256_and_si256(_mm256_srli_epi16(y1, 4), m0f))
        ));
        a_lo = _mm256_add_epi16(a_lo, _mm256_unpacklo_epi8(sa, zero));
        a_hi = _mm256_add_epi16(a_hi, _mm256_unpackhi_epi8(sa, zero));
        b_lo = _mm256_add_epi16(b_lo, _mm256_unpacklo_epi8(sb, zero));
        b_hi = _mm256_add_epi16(b_hi, _mm256_unpackhi_epi8(sb, zero));
    }
    if (m < n_bytes) {
        const size_t o0 = static_cast<size_t>(m) * 32;
        const __m256i ll0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lq + o0)));
        const __m256i lh0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lq + o0 + 16)));
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk0 + o0));
        const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk1 + o0));
        const __m256i sa = _mm256_add_epi8(
            _mm256_shuffle_epi8(ll0, _mm256_and_si256(x0, m0f)),
            _mm256_shuffle_epi8(lh0, _mm256_and_si256(_mm256_srli_epi16(x0, 4), m0f))
        );
        const __m256i sb = _mm256_add_epi8(
            _mm256_shuffle_epi8(ll0, _mm256_and_si256(y0, m0f)),
            _mm256_shuffle_epi8(lh0, _mm256_and_si256(_mm256_srli_epi16(y0, 4), m0f))
        );
        a_lo = _mm256_add_epi16(a_lo, _mm256_unpacklo_epi8(sa, zero));
        a_hi = _mm256_add_epi16(a_hi, _mm256_unpackhi_epi8(sa, zero));
        b_lo = _mm256_add_epi16(b_lo, _mm256_unpacklo_epi8(sb, zero));
        b_hi = _mm256_add_epi16(b_hi, _mm256_unpackhi_epi8(sb, zero));
    }
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out64 +  0), _mm256_castsi256_si128(a_lo));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out64 +  8), _mm256_castsi256_si128(a_hi));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out64 + 16), _mm256_extracti128_si256(a_lo, 1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out64 + 24), _mm256_extracti128_si256(a_hi, 1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out64 + 32), _mm256_castsi256_si128(b_lo));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out64 + 40), _mm256_castsi256_si128(b_hi));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out64 + 48), _mm256_extracti128_si256(b_lo, 1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out64 + 56), _mm256_extracti128_si256(b_hi, 1));
#else
    std::memset(out64, 0, 64 * sizeof(uint16_t));
    for (int m = 0; m < n_bytes; ++m) {
        const size_t off = static_cast<size_t>(m) * 32;
        const uint8_t* ll = lq + off;
        const uint8_t* lh = ll + 16;
        for (int j = 0; j < 32; ++j) {
            uint8_t c0 = blk0[off + j], c1 = blk1[off + j];
            out64[j] += static_cast<uint16_t>(ll[c0 & 0x0Fu]) + static_cast<uint16_t>(lh[c0 >> 4]);
            out64[32 + j] += static_cast<uint16_t>(ll[c1 & 0x0Fu]) + static_cast<uint16_t>(lh[c1 >> 4]);
        }
    }
#endif
}

static __attribute__((noinline)) void pq4d_blk32_1q_lut6_kernel(
    const uint8_t* __restrict__ blk,
    const uint8_t* __restrict__ lq,
    int n_bytes,
    uint16_t* __restrict__ out32
) {
#if FS_IVF_ARM64
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    uint16x8_t a0=vdupq_n_u16(0), a1=vdupq_n_u16(0), a2=vdupq_n_u16(0), a3=vdupq_n_u16(0);
    for (int m = 0; m < n_bytes; ++m) {
        const size_t off = static_cast<size_t>(m) * 32;
        uint8x16_t ll = vld1q_u8(lq + off), lh = vld1q_u8(lq + off + 16);
        uint8x16_t x0 = vld1q_u8(blk + off), x1 = vld1q_u8(blk + off + 16);
        uint8x16_t s0 = vaddq_u8(vqtbl1q_u8(ll, vandq_u8(x0, m0f)), vqtbl1q_u8(lh, vshrq_n_u8(x0, 4)));
        uint8x16_t s1 = vaddq_u8(vqtbl1q_u8(ll, vandq_u8(x1, m0f)), vqtbl1q_u8(lh, vshrq_n_u8(x1, 4)));
        a0=vaddw_u8(a0,vget_low_u8(s0)); a1=vaddw_high_u8(a1,s0);
        a2=vaddw_u8(a2,vget_low_u8(s1)); a3=vaddw_high_u8(a3,s1);
    }
    vst1q_u16(out32+0, a0); vst1q_u16(out32+8, a1); vst1q_u16(out32+16, a2); vst1q_u16(out32+24, a3);
#elif FS_IVF_AVX2
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i zero = _mm256_setzero_si256();
    __m256i a_lo = zero, a_hi = zero;
    int m = 0;
    for (; m + 2 <= n_bytes; m += 2) {
        const size_t o0 = static_cast<size_t>(m) * 32, o1 = o0 + 32;
        const __m256i ll0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lq + o0)));
        const __m256i lh0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lq + o0 + 16)));
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + o0));
        __m256i sa = _mm256_add_epi8(
            _mm256_shuffle_epi8(ll0, _mm256_and_si256(x0, m0f)),
            _mm256_shuffle_epi8(lh0, _mm256_and_si256(_mm256_srli_epi16(x0, 4), m0f))
        );
        const __m256i ll1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lq + o1)));
        const __m256i lh1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lq + o1 + 16)));
        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + o1));
        sa = _mm256_add_epi8(sa, _mm256_add_epi8(
            _mm256_shuffle_epi8(ll1, _mm256_and_si256(x1, m0f)),
            _mm256_shuffle_epi8(lh1, _mm256_and_si256(_mm256_srli_epi16(x1, 4), m0f))
        ));
        a_lo = _mm256_add_epi16(a_lo, _mm256_unpacklo_epi8(sa, zero));
        a_hi = _mm256_add_epi16(a_hi, _mm256_unpackhi_epi8(sa, zero));
    }
    if (m < n_bytes) {
        const size_t o0 = static_cast<size_t>(m) * 32;
        const __m256i ll0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lq + o0)));
        const __m256i lh0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lq + o0 + 16)));
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + o0));
        const __m256i sa = _mm256_add_epi8(
            _mm256_shuffle_epi8(ll0, _mm256_and_si256(x0, m0f)),
            _mm256_shuffle_epi8(lh0, _mm256_and_si256(_mm256_srli_epi16(x0, 4), m0f))
        );
        a_lo = _mm256_add_epi16(a_lo, _mm256_unpacklo_epi8(sa, zero));
        a_hi = _mm256_add_epi16(a_hi, _mm256_unpackhi_epi8(sa, zero));
    }
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out32 +  0), _mm256_castsi256_si128(a_lo));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out32 +  8), _mm256_castsi256_si128(a_hi));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out32 + 16), _mm256_extracti128_si256(a_lo, 1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out32 + 24), _mm256_extracti128_si256(a_hi, 1));
#else
    std::memset(out32, 0, 32 * sizeof(uint16_t));
    for (int m = 0; m < n_bytes; ++m) {
        const size_t off = static_cast<size_t>(m) * 32;
        const uint8_t* ll = lq + off;
        const uint8_t* lh = ll + 16;
        for (int j = 0; j < 32; ++j) {
            uint8_t c0 = blk[off + j];
            out32[j] += static_cast<uint16_t>(ll[c0 & 0x0Fu]) + static_cast<uint16_t>(lh[c0 >> 4]);
        }
    }
#endif
}

static inline float pq4d_finalize_u16buf_to_f32_max(
    const uint16_t* __restrict__ sums16, int valid,
    float lut_scale, float lut_bias, float list_bias,
    const uint16_t* __restrict__ sb_u16, int d_base, float* __restrict__ out_f32
) {
    int j = 0;
    float mx = -1e30f;
    const bool q_bad = std::isnan(list_bias) || std::isnan(lut_scale);
    const float z_val = q_bad ? std::nanf("") : 0.0f;
#if FS_IVF_ARM64 && (defined(__ARM_FP16_FORMAT_IEEE) || defined(__FLT16_MANT_DIG__))
    const float32x4_t v_sc = vdupq_n_f32(lut_scale);
    const float32x4_t v_bi = vdupq_n_f32(lut_bias);
    const float32x4_t v_qc = vdupq_n_f32(list_bias);
    const float32x4_t v_z = vdupq_n_f32(0.0f);
    const float32x4_t v_zout = vdupq_n_f32(z_val);
    float32x4_t vmx = vdupq_n_f32(-1e30f);
    for (; j + 8 <= valid; j += 8) {
        uint16x8_t a = vld1q_u16(sums16 + j);
        float32x4_t r0 = vmlaq_f32(v_bi, vcvtq_f32_u32(vmovl_u16(vget_low_u16(a))), v_sc);
        float32x4_t r1 = vmlaq_f32(v_bi, vcvtq_f32_u32(vmovl_high_u16(a)), v_sc);
        float16x4x2_t sb0 = vld2_f16(reinterpret_cast<const __fp16*>(sb_u16 + static_cast<size_t>(d_base + j) * 2));
        float16x4x2_t sb1 = vld2_f16(reinterpret_cast<const __fp16*>(sb_u16 + static_cast<size_t>(d_base + j + 4) * 2));
        float32x4_t b0 = vcvt_f32_f16(sb0.val[1]);
        float32x4_t b1 = vcvt_f32_f16(sb1.val[1]);
        float32x4_t s0 = vbslq_f32(vcgtq_f32(b0, v_z), v_zout, vmlaq_f32(vaddq_f32(v_qc, b0), r0, vcvt_f32_f16(sb0.val[0])));
        float32x4_t s1 = vbslq_f32(vcgtq_f32(b1, v_z), v_zout, vmlaq_f32(vaddq_f32(v_qc, b1), r1, vcvt_f32_f16(sb1.val[0])));
        vst1q_f32(out_f32 + j, s0);
        vst1q_f32(out_f32 + j + 4, s1);
        vmx = vmaxq_f32(vmx, vmaxq_f32(s0, s1));
    }
    if (j > 0) mx = vmaxvq_f32(vmx);
#endif
    for (; j < valid; ++j) {
        const float bd = fp16_bits_to_f32(sb_u16[static_cast<size_t>(d_base + j) * 2 + 1]);
        float s;
        if (bd > 0.0f) {
            s = z_val;
        } else {
            float raw = lut_bias + static_cast<float>(sums16[j]) * lut_scale;
            s = (list_bias + bd) + raw * fp16_bits_to_f32(sb_u16[static_cast<size_t>(d_base + j) * 2 + 0]);
        }
        out_f32[j] = s;
        if (std::isnan(s) || s > mx) mx = s;
    }
    return q_bad ? std::nanf("") : mx;
}

template <bool AssumeFinite>
static inline float pq4d_finalize_u16buf_to_f32_max_delta_rad(
    const uint16_t* __restrict__ sums16, int valid,
    float lut_scale, float lut_bias, float list_bias, float q_dot_c,
    const uint16_t* __restrict__ sb_u16, int d_base, float* __restrict__ out_f32
) {
    int j = 0;
    float mx = -1e30f;
    const bool q_bad = AssumeFinite
        ? false
        : (std::isnan(lut_scale) || !std::isfinite(list_bias) || !std::isfinite(q_dot_c));
    if constexpr (!AssumeFinite) {
        if (q_bad) {
            const float qnan = std::nanf("");
            for (int k = 0; k < valid; ++k) out_f32[k] = qnan;
            return qnan;
        }
    }
    const float z_val = 0.0f;
#if FS_IVF_ARM64 && (defined(__ARM_FP16_FORMAT_IEEE) || defined(__FLT16_MANT_DIG__))
    const float32x4_t v_sc = vdupq_n_f32(lut_scale);
    const float32x4_t v_bi = vdupq_n_f32(lut_bias);
    const float32x4_t v_qc = vdupq_n_f32(list_bias);
    const float32x4_t v_qdc = vdupq_n_f32(q_dot_c);
    const float32x4_t v_z = vdupq_n_f32(4.0f);
    const float32x4_t v_pad = vdupq_n_f32(-4.0f);
    const float32x4_t v_pad_out = vdupq_n_f32(-1e30f);
    float32x4_t vmx = vdupq_n_f32(-1e30f);
    for (; j + 8 <= valid; j += 8) {
        uint16x8_t a = vld1q_u16(sums16 + j);
        float32x4_t r0 = vmlaq_f32(v_bi, vcvtq_f32_u32(vmovl_u16(vget_low_u16(a))), v_sc);
        float32x4_t r1 = vmlaq_f32(v_bi, vcvtq_f32_u32(vmovl_high_u16(a)), v_sc);
        float16x4x2_t sb0 = vld2_f16(reinterpret_cast<const __fp16*>(sb_u16 + static_cast<size_t>(d_base + j) * 2));
        float16x4x2_t sb1 = vld2_f16(reinterpret_cast<const __fp16*>(sb_u16 + static_cast<size_t>(d_base + j + 4) * 2));
        float32x4_t b0 = vcvt_f32_f16(sb0.val[1]);
        float32x4_t b1 = vcvt_f32_f16(sb1.val[1]);
        float32x4_t raw0 = vmlaq_f32(vmlaq_f32(v_qc, b0, v_qdc), r0, vcvt_f32_f16(sb0.val[0]));
        float32x4_t raw1 = vmlaq_f32(vmlaq_f32(v_qc, b1, v_qdc), r1, vcvt_f32_f16(sb1.val[0]));
        float32x4_t s0 = vreinterpretq_f32_u32(vbicq_u32(vreinterpretq_u32_f32(raw0), vcgeq_f32(b0, v_z)));
        float32x4_t s1 = vreinterpretq_f32_u32(vbicq_u32(vreinterpretq_u32_f32(raw1), vcgeq_f32(b1, v_z)));
        s0 = vbslq_f32(vcltq_f32(b0, v_pad), v_pad_out, s0);
        s1 = vbslq_f32(vcltq_f32(b1, v_pad), v_pad_out, s1);
        vst1q_f32(out_f32 + j, s0);
        vst1q_f32(out_f32 + j + 4, s1);
        vmx = vmaxq_f32(vmx, vmaxq_f32(s0, s1));
    }
    if (j > 0) mx = vmaxvq_f32(vmx);
#endif
    for (; j < valid; ++j) {
        const float bd = fp16_bits_to_f32(sb_u16[static_cast<size_t>(d_base + j) * 2 + 1]);
        float s;
        if (bd < -4.0f) {
            s = -1e30f;
        } else if (bd >= 4.0f) {
            s = z_val;
        } else {
            float raw = lut_bias + static_cast<float>(sums16[j]) * lut_scale;
            s = (list_bias + bd * q_dot_c) + raw * fp16_bits_to_f32(sb_u16[static_cast<size_t>(d_base + j) * 2 + 0]);
        }
        out_f32[j] = s;
        if (std::isnan(s) || s > mx) mx = s;
    }
    return mx;
}

static __attribute__((noinline)) void pq4d_push_f32_to_heap(
    const float* __restrict__ sc,
    int valid,
    int d_base,
    uint32_t lane_mask,
    const int64_t* __restrict__ slot_doc_ids,
    FlatTopK& heap
) {
    if (lane_mask == 0xFFFFFFFFu) {
        for (int j = 0; j < valid; ++j) {
            if (heap.size < heap.cap || sc[j] >= heap.thresh) {
                const int32_t s = d_base + j;
                const int64_t did = slot_doc_ids ? slot_doc_ids[s] : static_cast<int64_t>(s);
                if (slot_doc_ids && did < 0) continue;
                heap.push(sc[j], s, did);
            }
        }
    } else {
        for (int j = 0; j < valid; ++j) {
            if (((lane_mask >> j) & 1u) == 0u) continue;
            if (heap.size < heap.cap || sc[j] >= heap.thresh) {
                const int32_t s = d_base + j;
                const int64_t did = slot_doc_ids ? slot_doc_ids[s] : static_cast<int64_t>(s);
                if (slot_doc_ids && did < 0) continue;
                heap.push(sc[j], s, did);
            }
        }
    }
}

static inline void pq4d_push_u16buf_topk(
    const uint16_t* __restrict__ sums16, int valid,
    float lut_scale, float lut_bias, float list_bias,
    uint32_t lane_mask,
    const uint16_t* __restrict__ sb_u16,
    const int64_t* __restrict__ slot_doc_ids,
    int d_base, FlatTopK& heap
) {
    if (lane_mask == 0u || std::isnan(list_bias) || std::isnan(lut_scale)) return;
    alignas(32) float sc[32];
    const float bmax = pq4d_finalize_u16buf_to_f32_max(
        sums16, valid, lut_scale, lut_bias, list_bias, sb_u16, d_base, sc
    );
    if (heap.size < heap.cap || bmax >= heap.thresh) {
        pq4d_push_f32_to_heap(sc, valid, d_base, lane_mask, slot_doc_ids, heap);
    }
}

static inline void pq4d_push_u16buf_topk_delta_rad(
    const uint16_t* __restrict__ sums16, int valid,
    float lut_scale, float lut_bias, float list_bias, float q_dot_c,
    uint32_t lane_mask,
    const uint16_t* __restrict__ sb_u16,
    const int64_t* __restrict__ slot_doc_ids,
    int d_base, FlatTopK& heap
) {
    if (lane_mask == 0u) return;
    alignas(32) float sc[32];
    const float bmax = pq4d_finalize_u16buf_to_f32_max_delta_rad<true>(
        sums16, valid, lut_scale, lut_bias, list_bias, q_dot_c, sb_u16, d_base, sc
    );
    if (heap.size < heap.cap || bmax >= heap.thresh) {
        pq4d_push_f32_to_heap(sc, valid, d_base, lane_mask, slot_doc_ids, heap);
    }
}

template <bool UseDeltaRad>
static __attribute__((always_inline)) inline float pq4d_exact_doc_score_f32_t(
    const uint8_t* __restrict__ packed_blocks,
    int slot_id,
    int n_bytes,
    const float* __restrict__ f32_lut_q,
    float list_bias,
    float q_dot_c,
    const uint16_t* __restrict__ sb_u16
) {
    const int blk = slot_id >> 5;
    const int lane = slot_id & 31;
    const uint8_t* bp = packed_blocks + static_cast<size_t>(blk) * static_cast<size_t>(n_bytes) * 32 + lane;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int m = 0;
    for (; m + 4 <= n_bytes; m += 4) {
        const uint8_t b0 = bp[static_cast<size_t>(m + 0) * 32];
        const uint8_t b1 = bp[static_cast<size_t>(m + 1) * 32];
        const uint8_t b2 = bp[static_cast<size_t>(m + 2) * 32];
        const uint8_t b3 = bp[static_cast<size_t>(m + 3) * 32];
        const float* l0 = f32_lut_q + static_cast<size_t>(m) * 32;
        s0 += l0[0 + (b0 & 0x0Fu)] + l0[16 + (b0 >> 4)];
        s1 += l0[32 + (b1 & 0x0Fu)] + l0[48 + (b1 >> 4)];
        s2 += l0[64 + (b2 & 0x0Fu)] + l0[80 + (b2 >> 4)];
        s3 += l0[96 + (b3 & 0x0Fu)] + l0[112 + (b3 >> 4)];
    }
    for (; m < n_bytes; ++m) {
        const uint8_t b = bp[static_cast<size_t>(m) * 32];
        const float* l0 = f32_lut_q + static_cast<size_t>(m) * 32;
        s0 += l0[b & 0x0Fu] + l0[16 + (b >> 4)];
    }
    const float sum = (s0 + s1) + (s2 + s3);
    const float bd = fp16_bits_to_f32(sb_u16[static_cast<size_t>(slot_id) * 2 + 1]);
    if constexpr (UseDeltaRad) {
        if (bd < -4.0f) {
            return (!std::isfinite(list_bias) || !std::isfinite(q_dot_c) || std::isnan(sum)) ? std::nanf("") : -1e30f;
        }
        if (bd >= 4.0f) {
            return (!std::isfinite(list_bias) || !std::isfinite(q_dot_c) || std::isnan(sum)) ? std::nanf("") : 0.0f;
        }
        if (!std::isfinite(list_bias) || !std::isfinite(q_dot_c)) return std::nanf("");
        return (list_bias + bd * q_dot_c) + sum * fp16_bits_to_f32(sb_u16[static_cast<size_t>(slot_id) * 2 + 0]);
    } else {
        (void)q_dot_c;
        if (bd > 0.0f) {
            return (std::isnan(list_bias) || std::isnan(sum)) ? std::nanf("") : 0.0f;
        }
        return (list_bias + bd) + sum * fp16_bits_to_f32(sb_u16[static_cast<size_t>(slot_id) * 2 + 0]);
    }
}

static void scan_blocks_slice(
    const uint8_t* __restrict__ packed_blocks,
    const uint16_t* __restrict__ sb_u16,
    const int64_t* __restrict__ slot_doc_ids,
    const uint8_t* __restrict__ lut_q,
    float l_sc, float l_bi,
    const int32_t* __restrict__ blks,
    const float* __restrict__ lbs,
    const uint32_t* __restrict__ masks,
    int bi0, int bi1,
    int N_slots, int n_bytes,
    FlatTopK& heap
) {
    const size_t blk_stride = static_cast<size_t>(n_bytes) * 32;
    alignas(32) uint16_t sums64[64];
    int bi = bi0;
    for (; bi + 2 <= bi1; bi += 2) {
        const int blk0 = blks[bi];
        const int blk1 = blks[bi + 1];
        pq4d_blk64_1q_lut6_2u_kernel(
            packed_blocks + static_cast<size_t>(blk0) * blk_stride,
            packed_blocks + static_cast<size_t>(blk1) * blk_stride,
            lut_q, n_bytes, sums64
        );
        const int d0 = blk0 * 32;
        const int d1 = blk1 * 32;
        const uint32_t m0 = masks ? masks[bi] : 0xFFFFFFFFu;
        const uint32_t m1 = masks ? masks[bi + 1] : 0xFFFFFFFFu;
        pq4d_push_u16buf_topk(sums64,      ivf_min(32, N_slots - d0), l_sc, l_bi, lbs[bi],     m0, sb_u16, slot_doc_ids, d0, heap);
        pq4d_push_u16buf_topk(sums64 + 32, ivf_min(32, N_slots - d1), l_sc, l_bi, lbs[bi + 1], m1, sb_u16, slot_doc_ids, d1, heap);
    }
    for (; bi < bi1; ++bi) {
        const int blk = blks[bi];
        pq4d_blk32_1q_lut6_kernel(
            packed_blocks + static_cast<size_t>(blk) * blk_stride,
            lut_q, n_bytes, sums64
        );
        const int d0 = blk * 32;
        const uint32_t m0 = masks ? masks[bi] : 0xFFFFFFFFu;
        pq4d_push_u16buf_topk(sums64, ivf_min(32, N_slots - d0), l_sc, l_bi, lbs[bi], m0, sb_u16, slot_doc_ids, d0, heap);
    }
}

struct BlockBias {
    float lb;
    float qdc;
};

template <bool HasValids>
static void scan_blocks_slice_delta_rad_t(
    const uint8_t* __restrict__ packed_blocks,
    const uint16_t* __restrict__ sb_u16,
    const int64_t* __restrict__ slot_doc_ids,
    const uint8_t* __restrict__ lut_q,
    float l_sc, float l_bi,
    const int32_t* __restrict__ blks,
    const BlockBias* __restrict__ bbs,
    const uint8_t* __restrict__ valids,
    const uint32_t* __restrict__ masks,
    int bi0, int bi1,
    int N_slots, int n_bytes,
    FlatTopK& heap
) {
    const size_t blk_stride = static_cast<size_t>(n_bytes) * 32;
    alignas(32) uint16_t sums64[64];
    int bi = bi0;
    for (; bi + 2 <= bi1; bi += 2) {
        const int blk0 = blks[bi];
        const int blk1 = blks[bi + 1];
        pq4d_blk64_1q_lut6_2u_kernel(
            packed_blocks + static_cast<size_t>(blk0) * blk_stride,
            packed_blocks + static_cast<size_t>(blk1) * blk_stride,
            lut_q, n_bytes, sums64
        );
        const int d0 = blk0 * 32;
        const int d1 = blk1 * 32;
        const int v0 = HasValids ? static_cast<int>(valids[bi]) : ivf_min(32, N_slots - d0);
        const int v1 = HasValids ? static_cast<int>(valids[bi + 1]) : ivf_min(32, N_slots - d1);
        const uint32_t m0 = masks ? masks[bi] : 0xFFFFFFFFu;
        const uint32_t m1 = masks ? masks[bi + 1] : 0xFFFFFFFFu;
        pq4d_push_u16buf_topk_delta_rad(
            sums64, v0, l_sc, l_bi, bbs[bi].lb, bbs[bi].qdc, m0, sb_u16, slot_doc_ids, d0, heap
        );
        pq4d_push_u16buf_topk_delta_rad(
            sums64 + 32, v1, l_sc, l_bi, bbs[bi + 1].lb, bbs[bi + 1].qdc, m1, sb_u16, slot_doc_ids, d1, heap
        );
    }
    for (; bi < bi1; ++bi) {
        const int blk = blks[bi];
        pq4d_blk32_1q_lut6_kernel(
            packed_blocks + static_cast<size_t>(blk) * blk_stride,
            lut_q, n_bytes, sums64
        );
        const int d0 = blk * 32;
        const int v0 = HasValids ? static_cast<int>(valids[bi]) : ivf_min(32, N_slots - d0);
        const uint32_t m0 = masks ? masks[bi] : 0xFFFFFFFFu;
        pq4d_push_u16buf_topk_delta_rad(
            sums64, v0, l_sc, l_bi, bbs[bi].lb, bbs[bi].qdc, m0, sb_u16, slot_doc_ids, d0, heap
        );
    }
}

struct DocScoreHit {
    float score;
    int64_t doc_id;
    int32_t slot;
    int32_t vidx;
};

static inline bool doc_hit_better(const DocScoreHit& a, const DocScoreHit& b) {
    if (a.score != b.score) return a.score > b.score;
    if (a.doc_id != b.doc_id) return a.doc_id < b.doc_id;
    return a.slot < b.slot;
}

template <bool UseDeltaRad>
static void finalize_query_candidates_t(
    std::vector<ScoreSlot>& merged,
    const uint8_t* __restrict__ packed_blocks,
    const uint16_t* __restrict__ sb_u16,
    const float* __restrict__ f32_lut_q,
    const float* __restrict__ lb_row,
    const float* __restrict__ qdc_row,
    const float* __restrict__ mu_c_norms,
    float qc_default,
    const int32_t* __restrict__ block_to_list,
    const int32_t* __restrict__ slot_vec_idx,
    const int64_t* __restrict__ slot_doc_ids,
    int n_bytes,
    int top_k,
    int eff_over,
    int polish_extra,
    int dedup_vidx,
    int32_t* __restrict__ out_idx,
    float* __restrict__ out_sc
) {
    if (merged.empty()) {
        for (int k = 0; k < top_k; ++k) { out_idx[k] = -1; out_sc[k] = -1e30f; }
        return;
    }
    if (static_cast<int>(merged.size()) > eff_over) {
        std::nth_element(merged.begin(), merged.begin() + eff_over, merged.end(), HitBetterFirst{});
        merged.resize(static_cast<size_t>(eff_over));
    }

    auto resolve_lb_qdc = [&](int32_t s, float& out_lb, float& out_qdc) {
        const int cid = block_to_list ? block_to_list[s >> 5] : -1;
        if constexpr (UseDeltaRad) {
            out_qdc = (qdc_row && cid >= 0) ? qdc_row[cid] : 1.0f;
            if (mu_c_norms && qdc_row && cid >= 0) {
                out_lb = out_qdc * mu_c_norms[cid];
            } else if (lb_row && cid >= 0) {
                out_lb = lb_row[cid];
            } else {
                out_lb = qc_default;
            }
        } else {
            out_qdc = 1.0f;
            out_lb = (lb_row && cid >= 0) ? lb_row[cid] : qc_default;
        }
    };

    if (dedup_vidx && slot_vec_idx != nullptr) {
        std::sort(merged.begin(), merged.end(), HitBetterFirst{});
        const int polish_cap = top_k + polish_extra;
        size_t ht_cap = 64;
        while (ht_cap < merged.size() * 4) ht_cap <<= 1;
        int32_t stack_ht[2048];
        std::vector<int32_t> heap_ht;
        int32_t* ht = stack_ht;
        if (ht_cap <= 2048) {
            std::memset(stack_ht, 0xFF, ht_cap * sizeof(int32_t));
        } else {
            heap_ht.assign(ht_cap, -1);
            ht = heap_ht.data();
        }
        const uint32_t ht_mask = static_cast<uint32_t>(ht_cap - 1);

        std::vector<DocScoreHit> uniq;
        uniq.reserve(static_cast<size_t>(ivf_min(polish_cap, static_cast<int>(merged.size()))));
        for (const auto& it : merged) {
            if (static_cast<int>(uniq.size()) >= polish_cap) break;
            if (std::isnan(it.score)) continue;
            const int32_t s = it.slot;
            const int32_t v = slot_vec_idx[s];
            if (v < 0) continue;
            const int64_t did = slot_doc_ids ? slot_doc_ids[s] : static_cast<int64_t>(v);
            if (slot_doc_ids && did < 0) continue;
            uint32_t pos = (static_cast<uint32_t>(v) * 2654435761u) & ht_mask;
            bool seen = false;
            while (ht[pos] != -1) {
                if (ht[pos] == v) { seen = true; break; }
                pos = (pos + 1u) & ht_mask;
            }
            if (seen) continue;
            ht[pos] = v;
            float sc_final = it.score;
            if (polish_extra > 0 && f32_lut_q != nullptr) {
                float lb, qdc;
                resolve_lb_qdc(s, lb, qdc);
                sc_final = pq4d_exact_doc_score_f32_t<UseDeltaRad>(
                    packed_blocks, s, n_bytes, f32_lut_q, lb, qdc, sb_u16
                );
                if (std::isnan(sc_final)) continue;
            }
            uniq.push_back(DocScoreHit{sc_final, did, s, v});
        }
        const int n_fill = ivf_min(top_k, static_cast<int>(uniq.size()));
        if (static_cast<int>(uniq.size()) > n_fill) {
            std::nth_element(uniq.begin(), uniq.begin() + n_fill, uniq.end(), doc_hit_better);
        }
        std::sort(uniq.begin(), uniq.begin() + n_fill, doc_hit_better);
        for (int k = 0; k < n_fill; ++k) {
            out_idx[k] = uniq[k].vidx;
            out_sc[k] = uniq[k].score;
        }
        for (int k = n_fill; k < top_k; ++k) { out_idx[k] = -1; out_sc[k] = -1e30f; }
        return;
    }

    if (polish_extra > 0 && f32_lut_q != nullptr) {
        for (auto& item : merged) {
            float lb, qdc;
            resolve_lb_qdc(item.slot, lb, qdc);
            item.score = pq4d_exact_doc_score_f32_t<UseDeltaRad>(
                packed_blocks, item.slot, n_bytes, f32_lut_q, lb, qdc, sb_u16
            );
        }
    }

    std::vector<DocScoreHit> valid;
    valid.reserve(merged.size());
    for (const auto& it : merged) {
        if (std::isnan(it.score)) continue;
        const int32_t s = it.slot;
        const int32_t v = slot_vec_idx ? slot_vec_idx[s] : s;
        const int64_t did = slot_doc_ids ? slot_doc_ids[s] : static_cast<int64_t>(v);
        if (slot_doc_ids && did < 0) continue;
        if (slot_vec_idx && v < 0) continue;
        valid.push_back(DocScoreHit{it.score, did, s, v});
    }
    const int n_fill = ivf_min(top_k, static_cast<int>(valid.size()));
    if (static_cast<int>(valid.size()) > n_fill) {
        std::nth_element(valid.begin(), valid.begin() + n_fill, valid.end(), doc_hit_better);
    }
    std::sort(valid.begin(), valid.begin() + n_fill, doc_hit_better);
    for (int k = 0; k < n_fill; ++k) {
        out_idx[k] = slot_vec_idx ? valid[k].vidx : valid[k].slot;
        out_sc[k] = valid[k].score;
    }
    for (int k = n_fill; k < top_k; ++k) { out_idx[k] = -1; out_sc[k] = -1e30f; }
}

// ============================================================================
// 2. WARP_SELECT Generational-Stamp Sparse Accumulator Routing (Part A)
// ============================================================================

struct alignas(16) WarpDocState {
    uint32_t q_stamp;
    float score;
    uint32_t t_stamp;
    float t_best;
};

struct WarpRouteScratch {
    std::vector<WarpDocState> docs;
    std::vector<int32_t> touched;
    std::vector<int32_t> c_idx;
    uint32_t q_gen = 0;
    uint32_t t_gen = 0;

    void ensure(int n_docs, int nlist) {
        if (static_cast<int>(docs.size()) < n_docs) {
            docs.assign(static_cast<size_t>(n_docs), WarpDocState{0u, 0.0f, 0u, 0.0f});
            q_gen = 0;
            t_gen = 0;
        }
        if (static_cast<int>(c_idx.size()) < nlist) c_idx.resize(static_cast<size_t>(nlist));
        const size_t min_cap = static_cast<size_t>(ivf_min(n_docs, 4096));
        if (touched.capacity() < min_cap) touched.reserve(min_cap);
    }

    inline uint32_t next_q_gen() {
        if (++q_gen == 0u) {
            for (auto& s : docs) s.q_stamp = 0u;
            q_gen = 1u;
        }
        return q_gen;
    }

    inline uint32_t next_t_gen() {
        if (++t_gen == 0u) {
            for (auto& s : docs) s.t_stamp = 0u;
            t_gen = 1u;
        }
        return t_gen;
    }
};

constexpr int kWarpPoolSlots = 32;
static WarpRouteScratch g_warp_pool[kWarpPoolSlots];
static std::vector<float> g_warp_sims_buf;
static std::mutex g_warp_mutex;

static inline float select_top_centroids_safe(
    const float* __restrict__ sim_row,
    int nlist,
    int eff_nprobe,
    int impute_mode,
    int32_t* __restrict__ c_idx
) {
    for (int c = 0; c < nlist; ++c) c_idx[c] = c;
    auto desc_cmp = [sim_row](int32_t a, int32_t b) {
        const float sa = sim_row[a], sb = sim_row[b];
        const bool na = std::isnan(sa), nb = std::isnan(sb);
        if (na != nb) return !na;
        if (na) return a < b;
        if (sa != sb) return sa > sb;
        return a < b;
    };
    if (eff_nprobe < nlist) {
        std::nth_element(c_idx, c_idx + eff_nprobe, c_idx + nlist, desc_cmp);
        std::sort(c_idx, c_idx + eff_nprobe, desc_cmp);
    } else {
        std::sort(c_idx, c_idx + nlist, desc_cmp);
    }
    if (impute_mode == 1) {
        if (eff_nprobe < nlist) {
            const float mv = sim_row[c_idx[eff_nprobe]];
            return std::isnan(mv) ? -2.0f : mv;
        }
        return -2.0f;
    }
    float mn = 1e30f;
    bool has_fin = false;
    for (int c = 0; c < nlist; ++c) {
        const float v = sim_row[c];
        if (!std::isnan(v) && (!has_fin || v < mn)) {
            mn = v;
            has_fin = true;
        }
    }
    return has_fin ? (mn - 1e-4f) : -2.0f;
}

} // namespace

extern "C" {

void ivf_soar_batch_topk(
    const float* __restrict__ q_c_rot,
    const float* __restrict__ q_const,
    const float* __restrict__ list_biases_f32,
    const float* __restrict__ codebook_f32,
    const uint8_t* __restrict__ packed_blocks,
    const uint16_t* __restrict__ scale_bias_u16,
    const int32_t* __restrict__ probed_lists,
    const int32_t* __restrict__ list_block_offsets,
    const int32_t* __restrict__ block_to_list,
    const int32_t* __restrict__ slot_vec_idx,
    const int64_t* __restrict__ slot_doc_ids,
    const uint64_t* __restrict__ allow_vidx_bitset,
    int vidx_bs_words,
    int Q, int N_slots, int D, int nlist, int nprobe,
    int top_k,
    int polish_extra,
    int dedup_vidx,
    int max_threads,
    int32_t* __restrict__ out_indices,
    float* __restrict__ out_scores
) {
    if (Q <= 0 || top_k <= 0) return;
    auto fill_empty_row = [&](int qi) {
        int32_t* oi = out_indices + static_cast<size_t>(qi) * top_k;
        float* os = out_scores + static_cast<size_t>(qi) * top_k;
        for (int k = 0; k < top_k; ++k) { oi[k] = -1; os[k] = -1e30f; }
    };
    if (N_slots <= 0 || D <= 0 || (D % 8) != 0 || nlist <= 0 || nprobe <= 0) {
        for (int qi = 0; qi < Q; ++qi) fill_empty_row(qi);
        return;
    }

    const int G = D / 4;
    const int n_bytes = D / 8;
    const size_t lut_stride = static_cast<size_t>(G) * 16;
    const int workers = detect_workers(max_threads);
    const bool has_filter = (allow_vidx_bitset != nullptr && slot_vec_idx != nullptr);

    auto run_single_query = [&](int qi, int inner_workers) {
        std::vector<int32_t> local_blks;
        std::vector<float> local_lb;
        std::vector<uint32_t> local_masks;
        local_blks.reserve(static_cast<size_t>(nprobe) * 8);
        local_lb.reserve(static_cast<size_t>(nprobe) * 8);
        if (has_filter) local_masks.reserve(static_cast<size_t>(nprobe) * 8);

        const int32_t* plist = probed_lists + static_cast<size_t>(qi) * nprobe;
        const float qc_default = q_const[qi];
        const float* lb_row = list_biases_f32 ? (list_biases_f32 + static_cast<size_t>(qi) * nlist) : nullptr;
        for (int pi = 0; pi < nprobe; ++pi) {
            const int cid = plist[pi];
            if (cid < 0 || cid >= nlist) continue;
            const int b0 = list_block_offsets[cid];
            const int b1 = list_block_offsets[cid + 1];
            const float lb = lb_row ? lb_row[cid] : qc_default;
            if (!has_filter) {
                for (int b = b0; b < b1; ++b) {
                    local_blks.push_back(b);
                    local_lb.push_back(lb);
                }
            } else {
                for (int b = b0; b < b1; ++b) {
                    const int d0 = b * 32;
                    const int valid = ivf_min(32, N_slots - d0);
                    uint32_t m = 0u;
                    const int32_t* sv = slot_vec_idx + d0;
                    for (int j = 0; j < valid; ++j) {
                        const int32_t v = sv[j];
                        if (v >= 0 && bitset_allows(allow_vidx_bitset, vidx_bs_words, v)) {
                            m |= (1u << j);
                        }
                    }
                    if (m != 0u) {
                        local_blks.push_back(b);
                        local_lb.push_back(lb);
                        local_masks.push_back(m);
                    }
                }
            }
        }
        const int n_pb = static_cast<int>(local_blks.size());
        if (n_pb <= 0) {
            fill_empty_row(qi);
            return;
        }

        const int sub_slots = n_pb * 32;
        const int eff_k = ivf_min(top_k, sub_slots);
        const int base_over = dedup_vidx ? (2 * (eff_k + polish_extra)) : (eff_k + polish_extra);
        const int eff_over = ivf_min(sub_slots, ivf_max(eff_k, base_over));

        std::vector<uint8_t> lut_u8(lut_stride);
        std::vector<float> lut_f32;
        if (polish_extra > 0) lut_f32.resize(lut_stride);
        float l_sc = 0.0f, l_bi = 0.0f;
        build_pq4d_luts_u8_single(
            q_c_rot + static_cast<size_t>(qi) * D,
            codebook_f32, D, 1, 63,
            lut_u8.data(), &l_sc, &l_bi,
            polish_extra > 0 ? lut_f32.data() : nullptr
        );

        int32_t* oi = out_indices + static_cast<size_t>(qi) * top_k;
        float* os = out_scores + static_cast<size_t>(qi) * top_k;
        if (std::isnan(l_sc)) {
            fill_empty_row(qi);
            return;
        }

        const uint32_t* masks_ptr = has_filter ? local_masks.data() : nullptr;
        const int n_inner = (inner_workers <= 1 || n_pb < 32) ? 1 : ivf_min(inner_workers, ivf_max(1, n_pb / 16));
        if (n_inner == 1) {
            std::vector<ScoreSlot> buf(static_cast<size_t>(eff_over));
            FlatTopK heap;
            heap.init(buf.data(), eff_over);
            scan_blocks_slice(
                packed_blocks, scale_bias_u16, slot_doc_ids, lut_u8.data(), l_sc, l_bi,
                local_blks.data(), local_lb.data(), masks_ptr, 0, n_pb, N_slots, n_bytes, heap
            );
            buf.resize(static_cast<size_t>(heap.size));
            finalize_query_candidates_t<false>(
                buf, packed_blocks, scale_bias_u16,
                polish_extra > 0 ? lut_f32.data() : nullptr,
                lb_row, nullptr, nullptr, qc_default, block_to_list, slot_vec_idx, slot_doc_ids,
                n_bytes, top_k, eff_over, polish_extra, dedup_vidx, oi, os
            );
        } else {
            std::vector<ScoreSlot> flat_heaps(static_cast<size_t>(n_inner) * eff_over);
            std::vector<int> h_sizes(static_cast<size_t>(n_inner), 0);
            parallel_for_chunks(n_inner, [&](int tid) {
                const int bi0 = (tid * n_pb) / n_inner;
                const int bi1 = ((tid + 1) * n_pb) / n_inner;
                FlatTopK heap;
                heap.init(flat_heaps.data() + static_cast<size_t>(tid) * eff_over, eff_over);
                if (bi0 < bi1) {
                    scan_blocks_slice(
                        packed_blocks, scale_bias_u16, slot_doc_ids, lut_u8.data(), l_sc, l_bi,
                        local_blks.data(), local_lb.data(), masks_ptr, bi0, bi1, N_slots, n_bytes, heap
                    );
                }
                h_sizes[tid] = heap.size;
            });
            std::vector<ScoreSlot> merged;
            merged.reserve(static_cast<size_t>(n_inner) * eff_over);
            for (int tid = 0; tid < n_inner; ++tid) {
                const ScoreSlot* src = flat_heaps.data() + static_cast<size_t>(tid) * eff_over;
                merged.insert(merged.end(), src, src + h_sizes[tid]);
            }
            finalize_query_candidates_t<false>(
                merged, packed_blocks, scale_bias_u16,
                polish_extra > 0 ? lut_f32.data() : nullptr,
                lb_row, nullptr, nullptr, qc_default, block_to_list, slot_vec_idx, slot_doc_ids,
                n_bytes, top_k, eff_over, polish_extra, dedup_vidx, oi, os
            );
        }
    };

    if (Q == 1 || workers <= 1) {
        const int iw = (Q == 1) ? workers : 1;
        for (int qi = 0; qi < Q; ++qi) run_single_query(qi, iw);
        return;
    }

    const int n_tasks = ivf_min(workers, Q);
    parallel_for_chunks(n_tasks, [&](int tid) {
        const int q0 = (tid * Q) / n_tasks;
        const int q1 = ((tid + 1) * Q) / n_tasks;
        for (int qi = q0; qi < q1; ++qi) run_single_query(qi, 1);
    });
}

void ivf_soar_batch_topk_delta_rad(
    const float* __restrict__ q_c_rot,
    const float* __restrict__ q_const,
    const float* __restrict__ list_biases_f32,
    const float* __restrict__ q_dot_c_f32,
    const float* __restrict__ mu_c_norms_f32,
    const float* __restrict__ codebook_f32,
    const uint8_t* __restrict__ packed_blocks,
    const uint16_t* __restrict__ scale_bias_u16,
    const int32_t* __restrict__ probed_lists,
    const int32_t* __restrict__ list_block_offsets,
    const int32_t* __restrict__ list_sizes,
    const int32_t* __restrict__ block_to_list,
    const int32_t* __restrict__ slot_vec_idx,
    const int64_t* __restrict__ slot_doc_ids,
    const uint64_t* __restrict__ allow_vidx_bitset,
    int vidx_bs_words,
    int Q, int N_slots, int D, int nlist, int nprobe,
    int top_k,
    int polish_extra,
    int dedup_vidx,
    int max_threads,
    int32_t* __restrict__ out_indices,
    float* __restrict__ out_scores
) {
    if (Q <= 0 || top_k <= 0) return;
    auto fill_empty_row = [&](int qi) {
        int32_t* oi = out_indices + static_cast<size_t>(qi) * top_k;
        float* os = out_scores + static_cast<size_t>(qi) * top_k;
        for (int k = 0; k < top_k; ++k) { oi[k] = -1; os[k] = -1e30f; }
    };
    if (N_slots <= 0 || D <= 0 || (D % 8) != 0 || nlist <= 0 || nprobe <= 0) {
        for (int qi = 0; qi < Q; ++qi) fill_empty_row(qi);
        return;
    }

    const int G = D / 4;
    const int n_bytes = D / 8;
    const size_t lut_stride = static_cast<size_t>(G) * 16;
    const int workers = detect_workers(max_threads);
    const bool has_filter = (allow_vidx_bitset != nullptr && slot_vec_idx != nullptr);
    const bool has_lsz = (list_sizes != nullptr);

    auto run_single_query = [&](int qi, int inner_workers) {
        const int32_t* plist = probed_lists + static_cast<size_t>(qi) * nprobe;
        const float qc_default = q_const[qi];
        const float* lb_row = list_biases_f32 ? (list_biases_f32 + static_cast<size_t>(qi) * nlist) : nullptr;
        const float* qdc_row = q_dot_c_f32 ? (q_dot_c_f32 + static_cast<size_t>(qi) * nlist) : nullptr;

        int cap_blks = 0;
        for (int pi = 0; pi < nprobe; ++pi) {
            const int cid = plist[pi];
            if (cid < 0 || cid >= nlist) continue;
            const int b0 = list_block_offsets[cid];
            const int b1 = list_block_offsets[cid + 1];
            const int b_end = has_lsz ? ivf_min(b1, b0 + ((list_sizes[cid] + 31) >> 5)) : b1;
            if (b_end > b0) cap_blks += (b_end - b0);
        }
        if (cap_blks <= 0) {
            fill_empty_row(qi);
            return;
        }

        constexpr int kStackBlks = 512;
        int32_t stack_blks[kStackBlks];
        BlockBias stack_bb[kStackBlks];
        std::vector<int32_t> heap_blks;
        std::vector<BlockBias> heap_bb;
        int32_t* blks_ptr = stack_blks;
        BlockBias* bb_ptr = stack_bb;
        if (cap_blks > kStackBlks) {
            heap_blks.resize(static_cast<size_t>(cap_blks));
            heap_bb.resize(static_cast<size_t>(cap_blks));
            blks_ptr = heap_blks.data();
            bb_ptr = heap_bb.data();
        }
        std::vector<uint8_t> local_valids;
        std::vector<uint32_t> local_masks;
        if (has_lsz) local_valids.reserve(static_cast<size_t>(cap_blks));
        if (has_filter) local_masks.reserve(static_cast<size_t>(cap_blks));

        int n_pb = 0;
        for (int pi = 0; pi < nprobe; ++pi) {
            const int cid = plist[pi];
            if (cid < 0 || cid >= nlist) continue;
            const float qdc = qdc_row ? qdc_row[cid] : 1.0f;
            const float lb = (mu_c_norms_f32 && qdc_row)
                ? (qdc * mu_c_norms_f32[cid])
                : (lb_row ? lb_row[cid] : qc_default);
            if (!std::isfinite(lb) || !std::isfinite(qdc)) continue;
            const int b0 = list_block_offsets[cid];
            const int b1 = list_block_offsets[cid + 1];
            const int lsz = has_lsz ? list_sizes[cid] : -1;
            const int b_end = has_lsz ? ivf_min(b1, b0 + ((lsz + 31) >> 5)) : b1;
            const BlockBias bb{lb, qdc};
            if (!has_filter) {
                if (!has_lsz) {
                    for (int b = b0; b < b_end; ++b) {
                        blks_ptr[n_pb] = b;
                        bb_ptr[n_pb] = bb;
                        ++n_pb;
                    }
                } else {
                    for (int b = b0; b < b_end; ++b) {
                        const int d0 = b * 32;
                        const int rem = ivf_min(N_slots - d0, lsz - ((b - b0) << 5));
                        if (rem <= 0) continue;
                        blks_ptr[n_pb] = b;
                        bb_ptr[n_pb] = bb;
                        local_valids.push_back(static_cast<uint8_t>(ivf_min(32, rem)));
                        ++n_pb;
                    }
                }
            } else {
                for (int b = b0; b < b_end; ++b) {
                    const int d0 = b * 32;
                    const int valid = has_lsz
                        ? ivf_min(32, ivf_min(N_slots - d0, lsz - ((b - b0) << 5)))
                        : ivf_min(32, N_slots - d0);
                    if (valid <= 0) continue;
                    uint32_t m = 0u;
                    const int32_t* sv = slot_vec_idx + d0;
                    for (int j = 0; j < valid; ++j) {
                        const int32_t v = sv[j];
                        if (v >= 0 && bitset_allows(allow_vidx_bitset, vidx_bs_words, v)) {
                            m |= (1u << j);
                        }
                    }
                    if (m != 0u) {
                        blks_ptr[n_pb] = b;
                        bb_ptr[n_pb] = bb;
                        if (has_lsz) local_valids.push_back(static_cast<uint8_t>(valid));
                        local_masks.push_back(m);
                        ++n_pb;
                    }
                }
            }
        }
        if (n_pb <= 0) {
            fill_empty_row(qi);
            return;
        }

        const int sub_slots = n_pb * 32;
        const int eff_k = ivf_min(top_k, sub_slots);
        const int base_over = dedup_vidx ? (2 * (eff_k + polish_extra)) : (eff_k + polish_extra);
        const int eff_over = ivf_min(sub_slots, ivf_max(eff_k, base_over));

        std::vector<uint8_t> lut_u8(lut_stride);
        std::vector<float> lut_f32;
        if (polish_extra > 0) lut_f32.resize(lut_stride);
        float l_sc = 0.0f, l_bi = 0.0f;
        build_pq4d_luts_u8_single(
            q_c_rot + static_cast<size_t>(qi) * D,
            codebook_f32, D, 1, 63,
            lut_u8.data(), &l_sc, &l_bi,
            polish_extra > 0 ? lut_f32.data() : nullptr
        );

        int32_t* oi = out_indices + static_cast<size_t>(qi) * top_k;
        float* os = out_scores + static_cast<size_t>(qi) * top_k;
        if (std::isnan(l_sc)) {
            fill_empty_row(qi);
            return;
        }

        const uint8_t* valids_ptr = has_lsz ? local_valids.data() : nullptr;
        const uint32_t* masks_ptr = has_filter ? local_masks.data() : nullptr;
        const int n_inner = (inner_workers <= 1 || n_pb < 32) ? 1 : ivf_min(inner_workers, ivf_max(1, n_pb / 16));
        auto dispatch_scan = [&](int bi0, int bi1, FlatTopK& heap) {
            if (has_lsz) {
                scan_blocks_slice_delta_rad_t<true>(
                    packed_blocks, scale_bias_u16, slot_doc_ids, lut_u8.data(), l_sc, l_bi,
                    blks_ptr, bb_ptr, valids_ptr, masks_ptr, bi0, bi1, N_slots, n_bytes, heap
                );
            } else {
                scan_blocks_slice_delta_rad_t<false>(
                    packed_blocks, scale_bias_u16, slot_doc_ids, lut_u8.data(), l_sc, l_bi,
                    blks_ptr, bb_ptr, nullptr, masks_ptr, bi0, bi1, N_slots, n_bytes, heap
                );
            }
        };

        if (n_inner == 1) {
            std::vector<ScoreSlot> buf(static_cast<size_t>(eff_over));
            FlatTopK heap;
            heap.init(buf.data(), eff_over);
            dispatch_scan(0, n_pb, heap);
            buf.resize(static_cast<size_t>(heap.size));
            finalize_query_candidates_t<true>(
                buf, packed_blocks, scale_bias_u16,
                polish_extra > 0 ? lut_f32.data() : nullptr,
                lb_row, qdc_row, mu_c_norms_f32, qc_default, block_to_list, slot_vec_idx, slot_doc_ids,
                n_bytes, top_k, eff_over, polish_extra, dedup_vidx, oi, os
            );
        } else {
            std::vector<ScoreSlot> flat_heaps(static_cast<size_t>(n_inner) * eff_over);
            std::vector<int> h_sizes(static_cast<size_t>(n_inner), 0);
            parallel_for_chunks(n_inner, [&](int tid) {
                const int bi0 = (tid * n_pb) / n_inner;
                const int bi1 = ((tid + 1) * n_pb) / n_inner;
                FlatTopK heap;
                heap.init(flat_heaps.data() + static_cast<size_t>(tid) * eff_over, eff_over);
                if (bi0 < bi1) {
                    dispatch_scan(bi0, bi1, heap);
                }
                h_sizes[tid] = heap.size;
            });
            std::vector<ScoreSlot> merged;
            merged.reserve(static_cast<size_t>(n_inner) * eff_over);
            for (int tid = 0; tid < n_inner; ++tid) {
                const ScoreSlot* src = flat_heaps.data() + static_cast<size_t>(tid) * eff_over;
                merged.insert(merged.end(), src, src + h_sizes[tid]);
            }
            finalize_query_candidates_t<true>(
                merged, packed_blocks, scale_bias_u16,
                polish_extra > 0 ? lut_f32.data() : nullptr,
                lb_row, qdc_row, mu_c_norms_f32, qc_default, block_to_list, slot_vec_idx, slot_doc_ids,
                n_bytes, top_k, eff_over, polish_extra, dedup_vidx, oi, os
            );
        }
    };

    if (Q == 1 || workers <= 1) {
        const int iw = (Q == 1) ? workers : 1;
        for (int qi = 0; qi < Q; ++qi) run_single_query(qi, iw);
        return;
    }

    const int n_tasks = ivf_min(workers, Q);
    parallel_for_chunks(n_tasks, [&](int tid) {
        const int q0 = (tid * Q) / n_tasks;
        const int q1 = ((tid + 1) * Q) / n_tasks;
        for (int qi = q0; qi < q1; ++qi) run_single_query(qi, 1);
    });
}

float ivf_soar_score_slot_exact_f32(
    const float* __restrict__ q_c_rot,
    float list_bias,
    const float* __restrict__ codebook_f32,
    const uint8_t* __restrict__ packed_blocks,
    const uint16_t* __restrict__ scale_bias_u16,
    int D,
    int slot_id
) {
    const int G = D / 4;
    const int n_bytes = D / 8;
    std::vector<uint8_t> dummy_u8(static_cast<size_t>(G) * 16);
    std::vector<float> lut_f32(static_cast<size_t>(G) * 16);
    float l_sc = 0.0f, l_bi = 0.0f;
    build_pq4d_luts_u8_single(q_c_rot, codebook_f32, D, 1, 63, dummy_u8.data(), &l_sc, &l_bi, lut_f32.data());
    return pq4d_exact_doc_score_f32_t<false>(packed_blocks, slot_id, n_bytes, lut_f32.data(), list_bias, 1.0f, scale_bias_u16);
}

float ivf_soar_score_slot_exact_f32_delta_rad(
    const float* __restrict__ q_c_rot,
    float list_bias,
    float q_dot_c,
    const float* __restrict__ codebook_f32,
    const uint8_t* __restrict__ packed_blocks,
    const uint16_t* __restrict__ scale_bias_u16,
    int D,
    int slot_id
) {
    const int G = D / 4;
    const int n_bytes = D / 8;
    std::vector<uint8_t> dummy_u8(static_cast<size_t>(G) * 16);
    std::vector<float> lut_f32(static_cast<size_t>(G) * 16);
    float l_sc = 0.0f, l_bi = 0.0f;
    build_pq4d_luts_u8_single(q_c_rot, codebook_f32, D, 1, 63, dummy_u8.data(), &l_sc, &l_bi, lut_f32.data());
    return pq4d_exact_doc_score_f32_t<true>(packed_blocks, slot_id, n_bytes, lut_f32.data(), list_bias, q_dot_c, scale_bias_u16);
}

float ivf_pq4d_finalize_delta_rad_f32(
    const uint16_t* __restrict__ sums16, int valid,
    float lut_scale, float lut_bias, float list_bias, float q_dot_c,
    const uint16_t* __restrict__ sb_u16, int d_base, float* __restrict__ out_f32
) {
    return pq4d_finalize_u16buf_to_f32_max_delta_rad<false>(
        sums16, valid, lut_scale, lut_bias, list_bias, q_dot_c, sb_u16, d_base, out_f32
    );
}

void ivf_count_allowed_per_list(
    const uint64_t* __restrict__ allow_vidx_bitset,
    int vidx_bs_words,
    const int32_t* __restrict__ slot_vec_idx,
    const int32_t* __restrict__ list_block_offsets,
    const int32_t* __restrict__ list_sizes,
    int nlist,
    int32_t* __restrict__ out_list_pop,
    int32_t* __restrict__ out_list_active_blocks
) {
    if (nlist <= 0 || !allow_vidx_bitset || !slot_vec_idx) return;
    for (int cid = 0; cid < nlist; ++cid) {
        const int sz = list_sizes[cid];
        if (sz <= 0) {
            out_list_pop[cid] = 0;
            if (out_list_active_blocks) out_list_active_blocks[cid] = 0;
            continue;
        }
        const int b0 = list_block_offsets[cid];
        const int s0 = b0 * 32;
        const int n_blk = (sz + 31) >> 5;
        int32_t pop = 0;
        int32_t act_blk = 0;
        for (int b = 0; b < n_blk; ++b) {
            const int base = s0 + (b << 5);
            const int valid = ivf_min(32, sz - (b << 5));
            int32_t b_pop = 0;
            for (int j = 0; j < valid; ++j) {
                const int32_t v = slot_vec_idx[base + j];
                if (v >= 0 && bitset_allows(allow_vidx_bitset, vidx_bs_words, v)) {
                    ++b_pop;
                }
            }
            pop += b_pop;
            if (b_pop > 0) ++act_blk;
        }
        out_list_pop[cid] = pop;
        if (out_list_active_blocks) out_list_active_blocks[cid] = act_blk;
    }
}

void warp_select_route_batch(
    const float* __restrict__ q_norm,
    const float* __restrict__ centroids_f32,
    const float* __restrict__ q_c_sims_in,
    const int32_t* __restrict__ c_doc_offs,
    const int32_t* __restrict__ c_doc_ids,
    const int64_t* __restrict__ ext_doc_ids,
    int N_q,
    int Q_toks,
    int D,
    int nlist,
    int N_docs,
    int nprobe,
    int cand_budget,
    int impute_mode,
    const uint64_t* __restrict__ allow_bitset,
    int bs_words,
    const int32_t* __restrict__ allowed_docs,
    int n_allowed,
    int max_threads,
    int32_t* __restrict__ out_cand_ids,
    int32_t* __restrict__ out_cand_counts
) {
    if (N_q <= 0 || cand_budget <= 0) return;
    if (N_docs <= 0 || nlist <= 0) {
        for (int qi = 0; qi < N_q; ++qi) {
            int32_t* row = out_cand_ids + static_cast<size_t>(qi) * cand_budget;
            for (int j = 0; j < cand_budget; ++j) row[j] = -1;
            out_cand_counts[qi] = 0;
        }
        return;
    }

    const int eff_nprobe = ivf_min(ivf_max(1, nprobe), nlist);
    const int tot_qt = N_q * Q_toks;

    std::lock_guard<std::mutex> pool_lk(g_warp_mutex);

    const float* q_c_sims = q_c_sims_in;
    if (q_c_sims == nullptr && tot_qt > 0) {
        const size_t need = static_cast<size_t>(tot_qt) * static_cast<size_t>(nlist);
        if (g_warp_sims_buf.size() < need) g_warp_sims_buf.resize(need);
#if defined(__APPLE__)
        cblas_sgemm(
            CblasRowMajor, CblasNoTrans, CblasTrans,
            tot_qt, nlist, D,
            1.0f, q_norm, D,
            centroids_f32, D,
            0.0f, g_warp_sims_buf.data(), nlist
        );
#else
        for (int r = 0; r < tot_qt; ++r) {
            const float* qr = q_norm + static_cast<size_t>(r) * D;
            float* out = g_warp_sims_buf.data() + static_cast<size_t>(r) * nlist;
            for (int c = 0; c < nlist; ++c) {
                const float* cc = centroids_f32 + static_cast<size_t>(c) * D;
                float s = 0.0f;
                for (int d = 0; d < D; ++d) s += qr[d] * cc[d];
                out[c] = s;
            }
        }
#endif
        q_c_sims = g_warp_sims_buf.data();
    }

    const int workers = detect_workers(max_threads, kWarpPoolSlots);
    const int n_tasks = ivf_min(workers, N_q);
    for (int t = 0; t < n_tasks; ++t) g_warp_pool[t].ensure(N_docs, nlist);

    parallel_for_chunks(n_tasks, [&](int tid) {
        WarpRouteScratch& ws = g_warp_pool[tid];
        WarpDocState* __restrict__ docs = ws.docs.data();
        int32_t* __restrict__ c_idx = ws.c_idx.data();
        const int q0 = (tid * N_q) / n_tasks;
        const int q1 = ((tid + 1) * N_q) / n_tasks;

        auto better_doc = [docs, ext_doc_ids](int32_t a, int32_t b) {
            const float sa = docs[a].score, sb = docs[b].score;
            const bool na = std::isnan(sa), nb = std::isnan(sb);
            if (na != nb) return !na;
            if (!na && sa != sb) return sa > sb;
            if (ext_doc_ids != nullptr) {
                const int64_t ea = ext_doc_ids[a], eb = ext_doc_ids[b];
                if (ea != eb) return ea < eb;
            }
            return a < b;
        };

        for (int qi = q0; qi < q1; ++qi) {
            const uint32_t q_gen = ws.next_q_gen();
            ws.touched.clear();

            for (int ti = 0; ti < Q_toks; ++ti) {
                const float* sim_row = q_c_sims + (static_cast<size_t>(qi) * Q_toks + ti) * nlist;
                const float m_i = select_top_centroids_safe(sim_row, nlist, eff_nprobe, impute_mode, c_idx);
                const uint32_t t_gen = ws.next_t_gen();

                for (int r = 0; r < eff_nprobe; ++r) {
                    const int cid = c_idx[r];
                    const int p0 = c_doc_offs[cid];
                    const int p1 = c_doc_offs[cid + 1];
                    if (p1 <= p0) continue;
                    const float sv = sim_row[cid];
                    if (std::isnan(sv)) continue;
                    float delta = sv - m_i;
                    if (std::isnan(delta)) continue;
                    if (delta <= 0.0f) {
                        if (impute_mode == 1) delta = 1e-7f;
                        else continue;
                    }
                    for (int p = p0; p < p1; ++p) {
                        const int32_t d = c_doc_ids[p];
                        if (d < 0 || d >= N_docs) continue;
                        if (allow_bitset && !bitset_allows(allow_bitset, bs_words, d)) continue;
                        WarpDocState& st = docs[d];
                        if (st.t_stamp == t_gen) continue;
                        st.t_stamp = t_gen;
                        if (st.q_stamp != q_gen) {
                            st.q_stamp = q_gen;
                            st.score = delta;
                            ws.touched.push_back(d);
                        } else {
                            st.score += delta;
                        }
                    }
                }
            }

            if (allow_bitset != nullptr && allowed_docs != nullptr) {
                const int target = ivf_min(cand_budget, n_allowed);
                if (static_cast<int>(ws.touched.size()) < target) {
                    for (int i = 0; i < n_allowed && static_cast<int>(ws.touched.size()) < target; ++i) {
                        const int32_t d = allowed_docs[i];
                        if (d >= 0 && d < N_docs && docs[d].q_stamp != q_gen) {
                            docs[d].q_stamp = q_gen;
                            docs[d].score = 0.0f;
                            ws.touched.push_back(d);
                        }
                    }
                }
            }

            const int n_touch = static_cast<int>(ws.touched.size());
            const int take = ivf_min(cand_budget, n_touch);
            if (n_touch > take) {
                std::nth_element(
                    ws.touched.begin(), ws.touched.begin() + take, ws.touched.end(), better_doc
                );
            }
            int32_t* out_row = out_cand_ids + static_cast<size_t>(qi) * cand_budget;
            if (take > 0) {
                std::memcpy(out_row, ws.touched.data(), static_cast<size_t>(take) * sizeof(int32_t));
                std::sort(out_row, out_row + take);
            }
            for (int j = take; j < cand_budget; ++j) out_row[j] = -1;
            out_cand_counts[qi] = take;
        }
    });
}

} // extern "C"
"""


def _configure_ivf_native_signatures(lib: ctypes.CDLL) -> ctypes.CDLL:
    vp = ctypes.c_void_p
    i32 = ctypes.c_int
    f32 = ctypes.c_float

    lib.ivf_soar_batch_topk.argtypes = [
        vp,   # q_c_rot
        vp,   # q_const
        vp,   # list_biases_f32 (or 0)
        vp,   # codebook_f32
        vp,   # packed_blocks
        vp,   # scale_bias_u16
        vp,   # probed_lists
        vp,   # list_block_offsets
        vp,   # block_to_list (or 0)
        vp,   # slot_vec_idx (or 0)
        vp,   # slot_doc_ids (or 0)
        vp,   # allow_vidx_bitset (or 0)
        i32,  # vidx_bs_words
        i32,  # Q
        i32,  # N_slots
        i32,  # D
        i32,  # nlist
        i32,  # nprobe
        i32,  # top_k
        i32,  # polish_extra
        i32,  # dedup_vidx
        i32,  # max_threads
        vp,   # out_indices
        vp,   # out_scores
    ]
    lib.ivf_soar_batch_topk.restype = None

    lib.ivf_soar_batch_topk_delta_rad.argtypes = [
        vp,   # q_c_rot
        vp,   # q_const
        vp,   # list_biases_f32 (or 0 when mu_c_norms_f32 is given)
        vp,   # q_dot_c_f32 (or 0)
        vp,   # mu_c_norms_f32 (or 0)
        vp,   # codebook_f32
        vp,   # packed_blocks
        vp,   # scale_bias_u16
        vp,   # probed_lists
        vp,   # list_block_offsets
        vp,   # list_sizes (or 0)
        vp,   # block_to_list (or 0)
        vp,   # slot_vec_idx (or 0)
        vp,   # slot_doc_ids (or 0)
        vp,   # allow_vidx_bitset (or 0)
        i32,  # vidx_bs_words
        i32,  # Q
        i32,  # N_slots
        i32,  # D
        i32,  # nlist
        i32,  # nprobe
        i32,  # top_k
        i32,  # polish_extra
        i32,  # dedup_vidx
        i32,  # max_threads
        vp,   # out_indices
        vp,   # out_scores
    ]
    lib.ivf_soar_batch_topk_delta_rad.restype = None

    lib.ivf_soar_score_slot_exact_f32.argtypes = [
        vp,   # q_c_rot
        f32,  # list_bias
        vp,   # codebook_f32
        vp,   # packed_blocks
        vp,   # scale_bias_u16
        i32,  # D
        i32,  # slot_id
    ]
    lib.ivf_soar_score_slot_exact_f32.restype = f32

    lib.ivf_soar_score_slot_exact_f32_delta_rad.argtypes = [
        vp,   # q_c_rot
        f32,  # list_bias
        f32,  # q_dot_c
        vp,   # codebook_f32
        vp,   # packed_blocks
        vp,   # scale_bias_u16
        i32,  # D
        i32,  # slot_id
    ]
    lib.ivf_soar_score_slot_exact_f32_delta_rad.restype = f32

    lib.ivf_pq4d_finalize_delta_rad_f32.argtypes = [
        vp,   # sums16
        i32,  # valid
        f32,  # lut_scale
        f32,  # lut_bias
        f32,  # list_bias
        f32,  # q_dot_c
        vp,   # sb_u16
        i32,  # d_base
        vp,   # out_f32
    ]
    lib.ivf_pq4d_finalize_delta_rad_f32.restype = f32

    lib.ivf_count_allowed_per_list.argtypes = [
        vp,   # allow_vidx_bitset
        i32,  # vidx_bs_words
        vp,   # slot_vec_idx
        vp,   # list_block_offsets
        vp,   # list_sizes
        i32,  # nlist
        vp,   # out_list_pop
        vp,   # out_list_active_blocks (or 0)
    ]
    lib.ivf_count_allowed_per_list.restype = None

    lib.warp_select_route_batch.argtypes = [
        vp,   # q_norm
        vp,   # centroids_f32
        vp,   # q_c_sims_in (or 0)
        vp,   # c_doc_offs
        vp,   # c_doc_ids
        vp,   # ext_doc_ids (or 0)
        i32,  # N_q
        i32,  # Q_toks
        i32,  # D
        i32,  # nlist
        i32,  # N_docs
        i32,  # nprobe
        i32,  # cand_budget
        i32,  # impute_mode
        vp,   # allow_bitset (or 0)
        i32,  # bs_words
        vp,   # allowed_docs (or 0)
        i32,  # n_allowed
        i32,  # max_threads
        vp,   # out_cand_ids
        vp,   # out_cand_counts
    ]
    lib.warp_select_route_batch.restype = None
    return lib


def get_ivf_native_lib(
    *,
    cpu_backend: CpuBackendMode = "auto",
    cache_dir: Path | str | None = None,
) -> tuple[str, ctypes.CDLL | None]:
    """Return `(resolved_backend, ctypes.CDLL | None)` for the cached C++17 IVF native library."""
    isa = detect_cpu_isa()
    mode = resolve_cpu_backend(cpu_backend, isa_info=isa)
    if mode == "numpy":
        return mode, None

    resolved_cache = _default_cache_dir(cache_dir)
    cache_key = (mode, str(resolved_cache))
    with _NATIVE_LIB_LOCK:
        if cache_key in _NATIVE_LIB_CACHE:
            return mode, _NATIVE_LIB_CACHE[cache_key]

        cxx_path = _find_cxx_compiler()
        if not cxx_path:
            _NATIVE_LIB_CACHE[cache_key] = None
            return mode, None

        sys_name = platform.system()
        arch_name = platform.machine().lower()
        flags = cpu_compile_flags(
            mode,
            shared=True,
            system=sys_name,
            arch=arch_name,
            isa_info=isa,
        )
        if sys_name == "Darwin":
            flags = [*flags, "-framework", "Accelerate"]
        if mode == "portable_cpp":
            flags = [*flags, "-DFS_IVF_FORCE_SCALAR=1"]

        compiler_tag, compiler_abi = _compiler_fingerprint(cxx_path)
        digest = hashlib.sha256(
            f"vpack_ivf_native|{mode}|{sys_name}|{arch_name}|{compiler_abi}|{' '.join(flags)}|{_VPACK_IVF_NATIVE_CPP}".encode(
                "utf-8"
            )
        ).hexdigest()[:12]
        resolved_cache.mkdir(parents=True, exist_ok=True)
        ext = ".dylib" if sys_name == "Darwin" else ".so"
        sys_tag = sys_name.lower()
        lib_path = resolved_cache / f"libfast_vpack_ivf_native_{mode}_{sys_tag}_{arch_name}_{compiler_tag}_{digest}{ext}"

        try:
            if not lib_path.is_file():
                with tempfile.NamedTemporaryFile(
                    mode="w", suffix=".cpp", dir=str(resolved_cache), delete=False, encoding="utf-8"
                ) as tf:
                    tf.write(_VPACK_IVF_NATIVE_CPP)
                    src_path = Path(tf.name)
                tmp_lib = resolved_cache / f".tmp_ivf_native_{os.getpid()}_{threading.get_ident()}_{digest}{ext}"
                link_id_flags = (
                    [f"-Wl,-install_name,{lib_path}"]
                    if sys_name == "Darwin"
                    else ([f"-Wl,-soname,{lib_path.name}"] if sys_name == "Linux" else [])
                )
                try:
                    subprocess.run(
                        [cxx_path, *flags, *link_id_flags, str(src_path), "-o", str(tmp_lib)],
                        check=True,
                        capture_output=True,
                        timeout=120,
                    )
                    os.replace(tmp_lib, lib_path)
                finally:
                    src_path.unlink(missing_ok=True)
                    tmp_lib.unlink(missing_ok=True)
            lib = _configure_ivf_native_signatures(ctypes.CDLL(str(lib_path)))
        except (OSError, subprocess.SubprocessError):
            lib = None

        _NATIVE_LIB_CACHE[cache_key] = lib
        return mode, lib


def ivf_soar_batch_topk_fast(
    q_c_rot: "np.ndarray",
    q_const: "np.ndarray",
    codebook_f32: "np.ndarray",
    packed_blocks: "np.ndarray",
    scale_bias_f16: "np.ndarray",
    probed_lists: "np.ndarray",
    list_block_offsets: "np.ndarray",
    *,
    list_biases_f32: "np.ndarray | None" = None,
    q_dot_c_f32: "np.ndarray | None" = None,
    mu_c_norms_f32: "np.ndarray | None" = None,
    list_sizes: "np.ndarray | None" = None,
    radial_comp: bool = False,
    block_to_list: "np.ndarray | None" = None,
    slot_vec_idx: "np.ndarray | None" = None,
    slot_doc_ids: "np.ndarray | None" = None,
    allow_vidx_bitset: "np.ndarray | None" = None,
    top_k: int = 10,
    polish_extra: int = 48,
    dedup_vidx: bool = False,
    cpu_backend: CpuBackendMode = "auto",
    max_threads: int = 0,
) -> tuple["np.ndarray", "np.ndarray"] | None:
    """Run native C++17 SOAR / per-list `mu_c` IVF-PQ4D FastScan Top-K (`None` if C++ unavailable).

    When `radial_comp=True` (`fs-uwa1`), adds the zero-byte radial error compensation term
    `(q @ c_hat) * delta_rad` stored in FP16 `scale_bias_f16[:, 1]` with zero-norm sentinel
    `sb[:, 0] == 0.0, sb[:, 1] >= 4.0`, and computes `list_bias = q_dot_c * mu_c_norms[cid]`
    inline over only the probed lists when `mu_c_norms_f32` and `q_dot_c_f32` are supplied.
    """
    import numpy as np

    _, lib = get_ivf_native_lib(cpu_backend=cpu_backend)
    if lib is None:
        return None

    qr = np.ascontiguousarray(q_c_rot, dtype=np.float32)
    if qr.ndim == 1:
        qr = qr[None, :]
    qc = np.ascontiguousarray(np.atleast_1d(q_const), dtype=np.float32)
    cb = np.ascontiguousarray(codebook_f32, dtype=np.float32)
    pb = np.ascontiguousarray(packed_blocks, dtype=np.uint8)
    sb = np.ascontiguousarray(scale_bias_f16, dtype=np.float16)
    sb_u16 = sb.view(np.uint16)
    pl = np.ascontiguousarray(probed_lists, dtype=np.int32)
    if pl.ndim == 1:
        pl = pl[None, :]
    lbo = np.ascontiguousarray(list_block_offsets, dtype=np.int32)

    q_n, dim = int(qr.shape[0]), int(qr.shape[1])
    n_slots = int(sb.shape[0])
    nlist = int(lbo.size) - 1
    nprobe = int(pl.shape[1])

    lb_arr = np.ascontiguousarray(list_biases_f32, dtype=np.float32) if list_biases_f32 is not None else None
    qdc_arr = np.ascontiguousarray(q_dot_c_f32, dtype=np.float32) if q_dot_c_f32 is not None else None
    muc_arr = np.ascontiguousarray(mu_c_norms_f32, dtype=np.float32) if mu_c_norms_f32 is not None else None
    lsz_arr = np.ascontiguousarray(list_sizes, dtype=np.int32) if list_sizes is not None else None
    b2l_arr = np.ascontiguousarray(block_to_list, dtype=np.int32) if block_to_list is not None else None
    sv_arr = np.ascontiguousarray(slot_vec_idx, dtype=np.int32) if slot_vec_idx is not None else None
    sd_arr = np.ascontiguousarray(slot_doc_ids, dtype=np.int64) if slot_doc_ids is not None else None
    bs_arr = np.ascontiguousarray(allow_vidx_bitset, dtype=np.uint64) if allow_vidx_bitset is not None else None

    out_i = np.empty((q_n, int(top_k)), dtype=np.int32)
    out_s = np.empty((q_n, int(top_k)), dtype=np.float32)
    if radial_comp:
        lib.ivf_soar_batch_topk_delta_rad(
            qr.ctypes.data,
            qc.ctypes.data,
            int(lb_arr.ctypes.data) if lb_arr is not None else 0,
            int(qdc_arr.ctypes.data) if qdc_arr is not None else 0,
            int(muc_arr.ctypes.data) if muc_arr is not None else 0,
            cb.ctypes.data,
            pb.ctypes.data,
            sb_u16.ctypes.data,
            pl.ctypes.data,
            lbo.ctypes.data,
            int(lsz_arr.ctypes.data) if lsz_arr is not None else 0,
            int(b2l_arr.ctypes.data) if b2l_arr is not None else 0,
            int(sv_arr.ctypes.data) if sv_arr is not None else 0,
            int(sd_arr.ctypes.data) if sd_arr is not None else 0,
            int(bs_arr.ctypes.data) if bs_arr is not None else 0,
            int(bs_arr.size) if bs_arr is not None else 0,
            q_n,
            n_slots,
            dim,
            nlist,
            nprobe,
            int(top_k),
            int(polish_extra),
            1 if dedup_vidx else 0,
            int(max_threads),
            out_i.ctypes.data,
            out_s.ctypes.data,
        )
    else:
        lib.ivf_soar_batch_topk(
            qr.ctypes.data,
            qc.ctypes.data,
            int(lb_arr.ctypes.data) if lb_arr is not None else 0,
            cb.ctypes.data,
            pb.ctypes.data,
            sb_u16.ctypes.data,
            pl.ctypes.data,
            lbo.ctypes.data,
            int(b2l_arr.ctypes.data) if b2l_arr is not None else 0,
            int(sv_arr.ctypes.data) if sv_arr is not None else 0,
            int(sd_arr.ctypes.data) if sd_arr is not None else 0,
            int(bs_arr.ctypes.data) if bs_arr is not None else 0,
            int(bs_arr.size) if bs_arr is not None else 0,
            q_n,
            n_slots,
            dim,
            nlist,
            nprobe,
            int(top_k),
            int(polish_extra),
            1 if dedup_vidx else 0,
            int(max_threads),
            out_i.ctypes.data,
            out_s.ctypes.data,
        )
    _keep = (sb_u16, lb_arr, qdc_arr, muc_arr, lsz_arr, b2l_arr, sv_arr, sd_arr, bs_arr)
    del _keep
    return out_i, out_s


def ivf_soar_score_slot_exact_f32_fast(
    q_c_rot_1d: "np.ndarray",
    list_bias: float,
    codebook_f32: "np.ndarray",
    packed_blocks: "np.ndarray",
    scale_bias_f16: "np.ndarray",
    slot_id: int,
    *,
    q_dot_c: float | None = None,
    radial_comp: bool = False,
    cpu_backend: CpuBackendMode = "auto",
) -> float | None:
    """Exact single-slot FP32 PQ4D score verification helper (`None` if C++ unavailable)."""
    import numpy as np

    _, lib = get_ivf_native_lib(cpu_backend=cpu_backend)
    if lib is None:
        return None
    qr = np.ascontiguousarray(q_c_rot_1d, dtype=np.float32).reshape(-1)
    cb = np.ascontiguousarray(codebook_f32, dtype=np.float32)
    pb = np.ascontiguousarray(packed_blocks, dtype=np.uint8)
    sb_u16 = np.ascontiguousarray(scale_bias_f16, dtype=np.float16).view(np.uint16)
    if radial_comp or q_dot_c is not None:
        eff_qdc = 1.0 if q_dot_c is None else float(q_dot_c)
        res = float(
            lib.ivf_soar_score_slot_exact_f32_delta_rad(
                qr.ctypes.data,
                ctypes.c_float(float(list_bias)),
                ctypes.c_float(eff_qdc),
                cb.ctypes.data,
                pb.ctypes.data,
                sb_u16.ctypes.data,
                int(qr.size),
                int(slot_id),
            )
        )
    else:
        res = float(
            lib.ivf_soar_score_slot_exact_f32(
                qr.ctypes.data,
                ctypes.c_float(float(list_bias)),
                cb.ctypes.data,
                pb.ctypes.data,
                sb_u16.ctypes.data,
                int(qr.size),
                int(slot_id),
            )
        )
    del sb_u16
    return res


def ivf_count_allowed_per_list_fast(
    allow_vidx_bitset: "np.ndarray",
    slot_vec_idx: "np.ndarray",
    list_block_offsets: "np.ndarray",
    list_sizes: "np.ndarray",
    *,
    cpu_backend: CpuBackendMode = "auto",
) -> tuple["np.ndarray", "np.ndarray"] | None:
    """Count `(list_pop, list_active_blocks)` per list over a vector-index bitset (`None` if C++ unavailable)."""
    import numpy as np

    _, lib = get_ivf_native_lib(cpu_backend=cpu_backend)
    if lib is None:
        return None
    nlist = int(list_sizes.shape[0])
    out_pop = np.zeros((nlist,), dtype=np.int32)
    out_act = np.zeros((nlist,), dtype=np.int32)
    if nlist == 0:
        return out_pop, out_act
    bs = np.ascontiguousarray(allow_vidx_bitset, dtype=np.uint64)
    sv = np.ascontiguousarray(slot_vec_idx, dtype=np.int32)
    lbo = np.ascontiguousarray(list_block_offsets, dtype=np.int32)
    lsz = np.ascontiguousarray(list_sizes, dtype=np.int32)
    lib.ivf_count_allowed_per_list(
        bs.ctypes.data,
        int(bs.size),
        sv.ctypes.data,
        lbo.ctypes.data,
        lsz.ctypes.data,
        nlist,
        out_pop.ctypes.data,
        out_act.ctypes.data,
    )
    del bs, sv, lbo, lsz
    return out_pop, out_act


def warp_select_route_batch_fast(
    q_normed: "np.ndarray",
    centroids_f32: "np.ndarray",
    c_doc_offs: "np.ndarray",
    c_doc_ids: "np.ndarray",
    *,
    num_docs: int,
    nprobe: int,
    cand_budget: int,
    impute_mode: int = 1,
    ext_doc_ids: "np.ndarray | None" = None,
    allow_bitset: "np.ndarray | None" = None,
    allowed_docs: "np.ndarray | None" = None,
    q_c_sims: "np.ndarray | None" = None,
    cpu_backend: CpuBackendMode = "auto",
    max_threads: int = 0,
) -> tuple["np.ndarray", "np.ndarray"] | None:
    """Run C++17 generational-stamp `WARP_SELECT` routing (`None` if C++ unavailable)."""
    import numpy as np

    _, lib = get_ivf_native_lib(cpu_backend=cpu_backend)
    if lib is None:
        return None

    q_arr = np.ascontiguousarray(q_normed, dtype=np.float32)
    if q_arr.ndim == 2:
        q_arr = q_arr[None, :, :]
    n_q, q_toks, dim = int(q_arr.shape[0]), int(q_arr.shape[1]), int(q_arr.shape[2])
    cent = np.ascontiguousarray(centroids_f32, dtype=np.float32)
    nlist = int(cent.shape[0])
    offs = np.ascontiguousarray(c_doc_offs, dtype=np.int32)
    docs = np.ascontiguousarray(c_doc_ids, dtype=np.int32)

    # On non-macOS (Linux), compute coarse q @ centroids^T via NumPy BLAS (OpenBLAS/MKL)
    # so we never fall back to a scalar triple-loop; on macOS, C++ calls Accelerate AMX cblas_sgemm.
    sims_arr: np.ndarray | None = None
    if q_c_sims is not None:
        sims_arr = np.ascontiguousarray(q_c_sims, dtype=np.float32)
    elif sys.platform != "darwin" and n_q > 0 and q_toks > 0 and nlist > 0:
        sims_arr = np.ascontiguousarray(q_arr.reshape(n_q * q_toks, dim) @ cent.T, dtype=np.float32)

    ext_arr = np.ascontiguousarray(ext_doc_ids, dtype=np.int64) if ext_doc_ids is not None else None
    bs_arr = np.ascontiguousarray(allow_bitset, dtype=np.uint64) if allow_bitset is not None else None
    ad_arr = np.ascontiguousarray(allowed_docs, dtype=np.int32) if allowed_docs is not None else None

    out_cands = np.full((n_q, int(cand_budget)), -1, dtype=np.int32)
    out_counts = np.zeros((n_q,), dtype=np.int32)
    lib.warp_select_route_batch(
        q_arr.ctypes.data,
        cent.ctypes.data,
        int(sims_arr.ctypes.data) if sims_arr is not None else 0,
        offs.ctypes.data,
        docs.ctypes.data,
        int(ext_arr.ctypes.data) if ext_arr is not None else 0,
        n_q,
        q_toks,
        dim,
        nlist,
        int(num_docs),
        int(nprobe),
        int(cand_budget),
        int(impute_mode),
        int(bs_arr.ctypes.data) if bs_arr is not None else 0,
        int(bs_arr.size) if bs_arr is not None else 0,
        int(ad_arr.ctypes.data) if ad_arr is not None else 0,
        int(ad_arr.size) if ad_arr is not None else 0,
        int(max_threads),
        out_cands.ctypes.data,
        out_counts.ctypes.data,
    )
    del sims_arr, ext_arr, bs_arr, ad_arr
    return out_cands, out_counts


__all__ = [
    "get_ivf_native_lib",
    "ivf_count_allowed_per_list_fast",
    "ivf_soar_batch_topk_fast",
    "ivf_soar_score_slot_exact_f32_fast",
    "warp_select_route_batch_fast",
]
