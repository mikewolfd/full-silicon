"""Portable C++17 JIT error-calibrated adaptive ``z * sigma`` re-scoring & uncached NVMe disk prefetch.

Promotes the verified Stage-0 winners for ``fs-gwr8``:
  - **Part B (Uncached NVMe / Cold-Mmap ``rerank.f16``):** ``AdaptiveDiskRerankStore`` and
    ``adaptive_disk_fp16_rerank_fast`` with macOS ``F_NOCACHE`` / Linux ``posix_fadvise`` +
    ``pread`` using a **cross-query pooled NVMe I/O wave engine** across worker threads (eliminating
    the ``B=4`` single-thread straggler), plus cold ``mmap + MADV_WILLNEED`` batched prefetch.
  - **Part A (In-RAM High-``R`` & ``D >= 512`` MaxSim):**
    - ``adaptive_packed10_rerank_fast`` (``pq4d_c16`` + ``Packed10``, ``64 < R <= 384``, ``B >= 2``)
    - ``adaptive_grouped9_rerank_fast`` (``pq4d_c16`` + ``Grouped9``, ``64 < R <= 256``, ``B >= 8``)
    - ``adaptive_maxsim_fp16_rerank_fast`` (``pq4d_c16`` + FP16 MaxSim, ``D >= 512``, ``64 < R <= 128``, ``B >= 1``)

Framing note (Kill-List #30):
  Adaptive ``z * sigma`` stopping is a **calibrated probabilistic early-exit** method (calibrated
  empirically on held-out queries using per-vector residual norm ``sigma_i = ||x - s * d_hat|| / sqrt(D - 1)``
  and query-orthogonal projection ``q_perp``). It is NOT a deterministic worst-case exactness
  guarantee; when ``rescore_width_z=None`` (default), all search paths remain 100% deterministic
  fixed-``R`` reranking.
"""

from __future__ import annotations

import contextlib
import ctypes
import math
import mmap
import os
from pathlib import Path
import stat
import subprocess
import tempfile
import threading
from typing import Any, Literal

import numpy as np

from fast_search.codecs.common import DEFAULT_FWHT_SEED, _cached_fwht_signs, fwht128x2, l2_normalize_f32, validate_v3_dim
from fast_search.codecs.grouped9 import Grouped9
from fast_search.codecs.packed10 import Packed10, sorted_topk
from fast_search.codecs.pq4d import compute_pq4d_residual_sigma, quantize_sigma_u8
from fast_search.backends.cpu import (
    CpuBackendMode,
    _COMMON_RUNTIME_CPP,
    _compile_shared_kernel,
    detect_cpu_isa,
    fp16_maxsim_rerank_candidates_fast,
    rerank_dense_fp16_candidates_fast,
    resolve_cpu_backend,
)

# Stage-0 empirically verified scope-guard bounds (fs-gwr8)
DEFAULT_ADAPTIVE_RESCORE_Z: float = 3.25
ADAPTIVE_MIN_R_INRAM: int = 65
ADAPTIVE_PACKED10_MIN_BATCH: int = 2
ADAPTIVE_PACKED10_MAX_R: int = 384
ADAPTIVE_GROUPED9_MIN_BATCH: int = 8
ADAPTIVE_GROUPED9_MAX_R: int = 256
ADAPTIVE_MAXSIM_MIN_DIM: int = 512
ADAPTIVE_MAXSIM_MAX_R: int = 128
ADAPTIVE_DISK_DEFAULT_R_MAX: int = 256

DiskRerankMode = Literal["nocache_pread", "mmap_madvise"]

_LIB_CACHE: dict[str, ctypes.CDLL | None] = {}
_LIB_LOCK = threading.Lock()


_ADAPTIVE_RESCORE_CPP_HEAD = r"""
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#if defined(__aarch64__) && !defined(FS_FORCE_SCALAR)
#include <arm_neon.h>
#define FS_AR_ARM64 1
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) || (defined(__APPLE__) && (defined(__ARM_FP16_FORMAT_IEEE) || defined(__FLT16_MANT_DIG__)))
#define FS_AR_NEON_FP16 1
#else
#define FS_AR_NEON_FP16 0
#endif
#else
#define FS_AR_ARM64 0
#define FS_AR_NEON_FP16 0
#endif

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(FS_FORCE_SCALAR) && defined(FS_ENABLE_AVX2) && FS_ENABLE_AVX2
#include <immintrin.h>
#define FS_AR_AVX2 1
#if defined(FS_ENABLE_F16C) && FS_ENABLE_F16C
#define FS_AR_F16C 1
#else
#define FS_AR_F16C 0
#endif
#if defined(FS_ENABLE_FMA) && FS_ENABLE_FMA
#define FS_AR_FMA 1
#else
#define FS_AR_FMA 0
#endif
#else
#define FS_AR_AVX2 0
#define FS_AR_F16C 0
#define FS_AR_FMA 0
#endif

#if defined(__APPLE__)
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#elif defined(__unix__) || defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif
"""


_ADAPTIVE_RESCORE_CPP_BODY = r"""
namespace {

#if (defined(__clang__) || (defined(__GNUC__) && __GNUC__ >= 9)) && !defined(FS_FORCE_SCALAR)
#define FS_AR_HAS_VEC_EXT 1
using F4 = float __attribute__((vector_size(16)));
using I4 = int32_t __attribute__((vector_size(16)));
using C4 = int8_t __attribute__((vector_size(4)));
#else
#define FS_AR_HAS_VEC_EXT 0
#endif

static inline float ar_fp16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            const float v = static_cast<float>(mant) * 0x1p-24f;
            return (sign != 0u) ? -v : v;
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

static inline float ar_fp16_pos_scale(uint16_t v) {
    const uint32_t exp = v >> 10;
    if (exp == 0u) return static_cast<float>(v & 1023u) * 0x1p-24f;
    const uint32_t bits = ((exp + 112u) << 23) | ((static_cast<uint32_t>(v) & 1023u) << 13);
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

struct ScoreId {
    float score;
    int32_t id;
};

static inline bool better_score_id(const ScoreId& a, const ScoreId& b) {
    if (a.score != b.score) return a.score > b.score;
    return a.id < b.id;
}

struct WorseScoreId {
    bool operator()(const ScoreId& a, const ScoreId& b) const {
        return better_score_id(a, b);
    }
};

struct TopKTracker {
    int k = 0;
    int size = 0;
    int min_idx = 0;
    float tau = -1e30f;
    int32_t tau_id = std::numeric_limits<int32_t>::max();
    bool use_heap = false;
    ScoreId stack_items[64];
    std::vector<ScoreId> heap_items;
    ScoreId* items = nullptr;

    void init(int top_k) {
        k = std::max(0, top_k);
        size = 0;
        min_idx = 0;
        tau = -1e30f;
        tau_id = std::numeric_limits<int32_t>::max();
        use_heap = (k > 32);
        if (k <= 64) {
            items = stack_items;
        } else {
            heap_items.resize(static_cast<size_t>(k));
            items = heap_items.data();
        }
    }

    inline void recompute_min() {
        int mi = 0;
        for (int i = 1; i < size; ++i) {
            if (better_score_id(items[mi], items[i])) {
                mi = i;
            }
        }
        min_idx = mi;
        tau = items[mi].score;
        tau_id = items[mi].id;
    }

    inline void push(float score, int32_t id) {
        if (k <= 0 || !std::isfinite(score)) return;
        const ScoreId cand{score, id};
        if (!use_heap) {
            if (size < k) {
                items[size++] = cand;
                if (size == k) recompute_min();
                return;
            }
            if (better_score_id(cand, items[min_idx])) {
                items[min_idx] = cand;
                recompute_min();
            }
            return;
        }
        if (size < k) {
            items[size++] = cand;
            std::push_heap(items, items + size, WorseScoreId{});
            if (size == k) {
                tau = items[0].score;
                tau_id = items[0].id;
            }
            return;
        }
        if (better_score_id(cand, items[0])) {
            std::pop_heap(items, items + size, WorseScoreId{});
            items[size - 1] = cand;
            std::push_heap(items, items + size, WorseScoreId{});
            tau = items[0].score;
            tau_id = items[0].id;
        }
    }

    inline bool is_full() const { return k > 0 && size >= k; }

    void finalize(int req_k, int32_t* out_ids, float* out_scores) {
        if (req_k <= 0) return;
        if (size > 1) {
            std::sort(items, items + size, better_score_id);
        }
        const int eff = std::min(size, req_k);
        for (int i = 0; i < eff; ++i) {
            out_ids[i] = items[i].id;
            out_scores[i] = items[i].score;
        }
        for (int i = eff; i < req_k; ++i) {
            out_ids[i] = -1;
            out_scores[i] = -1e30f;
        }
    }
};

template <typename T, int StackN = 1024>
struct SmallBuf {
    T stack_data[StackN];
    std::vector<T> heap_data;
    T* ptr;

    explicit SmallBuf(int n) {
        if (n <= StackN) {
            ptr = stack_data;
        } else {
            heap_data.resize(static_cast<size_t>(n));
            ptr = heap_data.data();
        }
    }
    T* data() { return ptr; }
};

static inline void compute_bounds(
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ cand_est,
    int R_max,
    int N_docs,
    const uint8_t* __restrict__ sigma_u8,
    float sigma_scale,
    const uint16_t* __restrict__ sb_f16,
    float q_norm,
    float q_const,
    float z,
    int use_q_perp,
    int32_t* __restrict__ v_ids,
    float* __restrict__ ub,
    float* __restrict__ suffix_max,
    int& out_nv
) {
    int nv = 0;
    const float pos_inf = std::numeric_limits<float>::infinity();
    const bool z_inf = std::isinf(z) && (z > 0.0f);
    const float z_scale = z * sigma_scale;
    const float q_sq = q_norm * q_norm;
    const float q_perp_floor = 0.04f * q_sq;
    for (int r = 0; r < R_max; ++r) {
        const int32_t id = cand_ids[r];
        if (id < 0 || id >= N_docs) continue;
        v_ids[nv] = id;
        const float est = cand_est[r];
        if (sigma_u8 == nullptr || !std::isfinite(est) || !std::isfinite(q_norm) || z_inf) {
            ub[nv] = pos_inf;
            ++nv;
            continue;
        }
        const float sig_u = static_cast<float>(sigma_u8[id]);
        float err = 0.0f;
        if (sig_u > 0.0f && sigma_scale > 0.0f && z > 0.0f) {
            float q_eff = q_norm;
            if (use_q_perp && sb_f16 != nullptr) {
                const float b_ex = ar_fp16_to_f32(sb_f16[static_cast<size_t>(id) * 2u + 1u]);
                if (b_ex < 0.0f) {
                    const float x_n2 = std::max(-2.0f * b_ex, 1e-6f);
                    const float t_hat = est - q_const - b_ex;
                    const float qp_sq = std::max(q_sq - (t_hat * t_hat) / x_n2, q_perp_floor);
                    q_eff = std::sqrt(qp_sq);
                }
            }
            err = (z_scale * q_eff) * sig_u;
        }
        const float u = est + err;
        ub[nv] = std::isnan(u) ? pos_inf : u;
        ++nv;
    }
    out_nv = nv;
    if (nv > 0) {
        float sm = ub[nv - 1];
        suffix_max[nv - 1] = sm;
        for (int i = nv - 2; i >= 0; --i) {
            if (ub[i] > sm) sm = ub[i];
            suffix_max[i] = sm;
        }
    }
}

// =========================================================================
// Inner dot products matching production _vpack_packed10.py & _vpack_grouped9.py
// =========================================================================

static inline float packed10_dot_1(
    const float* __restrict__ query,
    const int8_t* __restrict__ high,
    const uint8_t* __restrict__ low,
    const uint16_t* __restrict__ scales,
    int dim,
    int32_t id
) {
    const int8_t* h = high + static_cast<size_t>(id) * static_cast<size_t>(dim);
    const uint8_t* l = low + static_cast<size_t>(id) * static_cast<size_t>(dim / 4);
#if FS_AR_HAS_VEC_EXT
    F4 sum = {};
    for (int d = 0; d < dim; d += 4) {
        F4 q;
        C4 top;
        std::memcpy(&q, query + d, sizeof(q));
        std::memcpy(&top, h + d, sizeof(top));
        const int bottom = l[d / 4];
        const I4 bits = I4{bottom, bottom, bottom, bottom} >> I4{0, 2, 4, 6};
        const I4 values = __builtin_convertvector(top, I4) * 4 + (bits & 3);
        sum += q * __builtin_convertvector(values, F4);
    }
    return (sum[0] + sum[1] + sum[2] + sum[3]) * ar_fp16_pos_scale(scales[id]);
#else
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int d = 0; d < dim; d += 4) {
        const int bottom = static_cast<int>(l[d / 4]);
        s0 += query[d + 0] * static_cast<float>(static_cast<int>(h[d + 0]) * 4 + (bottom & 3));
        s1 += query[d + 1] * static_cast<float>(static_cast<int>(h[d + 1]) * 4 + ((bottom >> 2) & 3));
        s2 += query[d + 2] * static_cast<float>(static_cast<int>(h[d + 2]) * 4 + ((bottom >> 4) & 3));
        s3 += query[d + 3] * static_cast<float>(static_cast<int>(h[d + 3]) * 4 + ((bottom >> 6) & 3));
    }
    return (s0 + s1 + s2 + s3) * ar_fp16_pos_scale(scales[id]);
#endif
}

static inline float grouped9_dot_1(
    const float* __restrict__ q,
    const int8_t* __restrict__ high,
    const uint8_t* __restrict__ low,
    const uint16_t* __restrict__ scales,
    int dim,
    int32_t doc
) {
    const size_t base = static_cast<size_t>(doc) * static_cast<size_t>(dim);
#if FS_AR_HAS_VEC_EXT
    F4 sum = {};
    for (int start = 0; start < dim; start += 16) {
        F4 subtotal = {};
        for (int off = 0; off < 16; off += 4) {
            const int d = start + off;
            F4 query;
            C4 top;
            std::memcpy(&query, q + d, sizeof(query));
            std::memcpy(&top, high + base + static_cast<size_t>(d), sizeof(top));
            const int nibble = low[(base + static_cast<size_t>(d)) / 8u] >> (off & 4);
            const I4 bottom = I4{nibble, nibble, nibble, nibble} >> I4{0, 1, 2, 3};
            const I4 values = __builtin_convertvector(top, I4) * 2 + (bottom & 1);
            subtotal += query * __builtin_convertvector(values, F4);
        }
        sum += subtotal * ar_fp16_pos_scale(scales[(base + static_cast<size_t>(start)) / 16u]);
    }
    return (sum[0] + sum[1]) + (sum[2] + sum[3]);
#else
    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    for (int start = 0; start < dim; start += 16) {
        float st0 = 0.0f, st1 = 0.0f, st2 = 0.0f, st3 = 0.0f;
        for (int off = 0; off < 16; off += 4) {
            const int d = start + off;
            const int nibble = static_cast<int>(low[(base + static_cast<size_t>(d)) / 8u]) >> (off & 4);
            st0 += q[d + 0] * static_cast<float>(static_cast<int>(high[base + static_cast<size_t>(d + 0)]) * 2 + (nibble & 1));
            st1 += q[d + 1] * static_cast<float>(static_cast<int>(high[base + static_cast<size_t>(d + 1)]) * 2 + ((nibble >> 1) & 1));
            st2 += q[d + 2] * static_cast<float>(static_cast<int>(high[base + static_cast<size_t>(d + 2)]) * 2 + ((nibble >> 2) & 1));
            st3 += q[d + 3] * static_cast<float>(static_cast<int>(high[base + static_cast<size_t>(d + 3)]) * 2 + ((nibble >> 3) & 1));
        }
        const float sc = ar_fp16_pos_scale(scales[(base + static_cast<size_t>(start)) / 16u]);
        sum0 += st0 * sc;
        sum1 += st1 * sc;
        sum2 += st2 * sc;
        sum3 += st3 * sc;
    }
    return (sum0 + sum1) + (sum2 + sum3);
#endif
}

#if FS_AR_AVX2
static inline __m256 ar_fmadd_ps256(__m256 a, __m256 b, __m256 c) {
#if FS_AR_FMA
    return _mm256_fmadd_ps(a, b, c);
#else
    return _mm256_add_ps(_mm256_mul_ps(a, b), c);
#endif
}

static inline float ar_hsum256_ps(__m256 v) {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, shuf);
    shuf = _mm_movehl_ps(shuf, s);
    s = _mm_add_ss(s, shuf);
    return _mm_cvtss_f32(s);
}
#endif

static inline float dot_f16_1q_1d(const float* __restrict__ q0, const uint16_t* __restrict__ d0, int D) {
    int k = 0;
#if FS_AR_NEON_FP16
    float32x4_t c0 = vdupq_n_f32(0.0f);
    float32x4_t c1 = vdupq_n_f32(0.0f);
    for (; k + 8 <= D; k += 8) {
        const float16x8_t v0 = vreinterpretq_f16_u16(vld1q_u16(d0 + k));
        c0 = vfmaq_f32(c0, vld1q_f32(q0 + k), vcvt_f32_f16(vget_low_f16(v0)));
        c1 = vfmaq_f32(c1, vld1q_f32(q0 + k + 4), vcvt_f32_f16(vget_high_f16(v0)));
    }
    float acc = vaddvq_f32(vaddq_f32(c0, c1));
#elif FS_AR_AVX2 && FS_AR_F16C
    __m256 c0 = _mm256_setzero_ps();
    for (; k + 8 <= D; k += 8) {
        const __m256 dv = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(d0 + k)));
        const __m256 qv = _mm256_loadu_ps(q0 + k);
        c0 = ar_fmadd_ps256(qv, dv, c0);
    }
    float acc = ar_hsum256_ps(c0);
#else
    float acc = 0.0f;
#endif
    for (; k < D; ++k) acc += q0[k] * ar_fp16_to_f32(d0[k]);
    return acc;
}

static inline void dot_f16_1q_4d(
    const float* __restrict__ q0,
    const uint16_t* __restrict__ d0,
    const uint16_t* __restrict__ d1,
    const uint16_t* __restrict__ d2,
    const uint16_t* __restrict__ d3,
    int D,
    float* __restrict__ out4
) {
#if FS_AR_NEON_FP16
    float32x4_t c0l = vdupq_n_f32(0.0f), c0h = vdupq_n_f32(0.0f);
    float32x4_t c1l = vdupq_n_f32(0.0f), c1h = vdupq_n_f32(0.0f);
    float32x4_t c2l = vdupq_n_f32(0.0f), c2h = vdupq_n_f32(0.0f);
    float32x4_t c3l = vdupq_n_f32(0.0f), c3h = vdupq_n_f32(0.0f);
    int k = 0;
    for (; k + 8 <= D; k += 8) {
        const float16x8_t v0 = vreinterpretq_f16_u16(vld1q_u16(d0 + k));
        const float16x8_t v1 = vreinterpretq_f16_u16(vld1q_u16(d1 + k));
        const float16x8_t v2 = vreinterpretq_f16_u16(vld1q_u16(d2 + k));
        const float16x8_t v3 = vreinterpretq_f16_u16(vld1q_u16(d3 + k));
        const float32x4_t ql = vld1q_f32(q0 + k);
        const float32x4_t qh = vld1q_f32(q0 + k + 4);
        c0l = vfmaq_f32(c0l, ql, vcvt_f32_f16(vget_low_f16(v0)));
        c1l = vfmaq_f32(c1l, ql, vcvt_f32_f16(vget_low_f16(v1)));
        c2l = vfmaq_f32(c2l, ql, vcvt_f32_f16(vget_low_f16(v2)));
        c3l = vfmaq_f32(c3l, ql, vcvt_f32_f16(vget_low_f16(v3)));
        c0h = vfmaq_f32(c0h, qh, vcvt_f32_f16(vget_high_f16(v0)));
        c1h = vfmaq_f32(c1h, qh, vcvt_f32_f16(vget_high_f16(v1)));
        c2h = vfmaq_f32(c2h, qh, vcvt_f32_f16(vget_high_f16(v2)));
        c3h = vfmaq_f32(c3h, qh, vcvt_f32_f16(vget_high_f16(v3)));
    }
    float r0 = vaddvq_f32(vaddq_f32(c0l, c0h));
    float r1 = vaddvq_f32(vaddq_f32(c1l, c1h));
    float r2 = vaddvq_f32(vaddq_f32(c2l, c2h));
    float r3 = vaddvq_f32(vaddq_f32(c3l, c3h));
    for (; k < D; ++k) {
        const float qv = q0[k];
        r0 += qv * ar_fp16_to_f32(d0[k]);
        r1 += qv * ar_fp16_to_f32(d1[k]);
        r2 += qv * ar_fp16_to_f32(d2[k]);
        r3 += qv * ar_fp16_to_f32(d3[k]);
    }
    out4[0] = r0; out4[1] = r1; out4[2] = r2; out4[3] = r3;
#elif FS_AR_AVX2 && FS_AR_F16C
    __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps();
    __m256 c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
    int k = 0;
    for (; k + 8 <= D; k += 8) {
        const __m256 qv = _mm256_loadu_ps(q0 + k);
        c0 = ar_fmadd_ps256(qv, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(d0 + k))), c0);
        c1 = ar_fmadd_ps256(qv, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(d1 + k))), c1);
        c2 = ar_fmadd_ps256(qv, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(d2 + k))), c2);
        c3 = ar_fmadd_ps256(qv, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(d3 + k))), c3);
    }
    float r0 = ar_hsum256_ps(c0), r1 = ar_hsum256_ps(c1);
    float r2 = ar_hsum256_ps(c2), r3 = ar_hsum256_ps(c3);
    for (; k < D; ++k) {
        const float qv = q0[k];
        r0 += qv * ar_fp16_to_f32(d0[k]);
        r1 += qv * ar_fp16_to_f32(d1[k]);
        r2 += qv * ar_fp16_to_f32(d2[k]);
        r3 += qv * ar_fp16_to_f32(d3[k]);
    }
    out4[0] = r0; out4[1] = r1; out4[2] = r2; out4[3] = r3;
#else
    out4[0] = dot_f16_1q_1d(q0, d0, D);
    out4[1] = dot_f16_1q_1d(q0, d1, D);
    out4[2] = dot_f16_1q_1d(q0, d2, D);
    out4[3] = dot_f16_1q_1d(q0, d3, D);
#endif
}

template <typename BatchScorer>
static void run_adaptive_dense_query(
    const int32_t* __restrict__ v_ids,
    const float* __restrict__ ub,
    const float* __restrict__ suffix_max,
    int nv,
    int top_k,
    int wave0,
    int wave_step,
    int skip_inside,
    bool allow_parallel_wave,
    int workers,
    BatchScorer&& score_batch,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_scores,
    int32_t& out_evals,
    int32_t& out_r_stop
) {
    TopKTracker tk;
    tk.init(top_k);
    if (nv <= 0 || top_k <= 0) {
        tk.finalize(top_k, out_ids, out_scores);
        out_evals = 0;
        out_r_stop = 0;
        return;
    }

    const int w0 = std::min(nv, std::max(top_k, std::max(1, wave0)));
    const int ws = std::max(4, wave_step);
    SmallBuf<int32_t, 256> batch_ids(ws);
    SmallBuf<float, 256> batch_sc(std::max(w0, ws));

    score_batch(v_ids, w0, batch_sc.data(), allow_parallel_wave && workers > 1 && w0 >= 16, workers);
    for (int i = 0; i < w0; ++i) {
        tk.push(batch_sc.data()[i], v_ids[i]);
    }
    int evals = w0;
    int pos = w0;

    while (pos < nv) {
        if (tk.is_full() && suffix_max[pos] < tk.tau) {
            break;
        }
        int bcnt = 0;
        const float tau = tk.tau;
        const bool full = tk.is_full();
        while (pos < nv && bcnt < ws) {
            if (full && suffix_max[pos] < tau) {
                break;
            }
            if (!skip_inside || !full || ub[pos] >= tau) {
                batch_ids.data()[bcnt++] = v_ids[pos];
            }
            ++pos;
        }
        if (bcnt == 0) break;
        score_batch(batch_ids.data(), bcnt, batch_sc.data(), allow_parallel_wave && workers > 1 && bcnt >= 16, workers);
        for (int i = 0; i < bcnt; ++i) {
            tk.push(batch_sc.data()[i], batch_ids.data()[i]);
        }
        evals += bcnt;
    }

    tk.finalize(top_k, out_ids, out_scores);
    out_evals = evals;
    out_r_stop = pos;
}

using CblasSgemmFn = void (*)(int, int, int, int, int, int, float, const float*, int, const float*, int, float, float*, int);

static CblasSgemmFn get_cblas_sgemm() {
#if defined(__APPLE__) && !defined(FS_FORCE_SCALAR)
    static const CblasSgemmFn fn = []() -> CblasSgemmFn {
        void* h = dlopen("/System/Library/Frameworks/Accelerate.framework/Accelerate", RTLD_LAZY | RTLD_LOCAL);
        return h ? reinterpret_cast<CblasSgemmFn>(dlsym(h, "cblas_sgemm")) : nullptr;
    }();
    return fn;
#else
    return nullptr;
#endif
}

static inline void cvt_f16_to_f32_row(const uint16_t* __restrict__ src, float* __restrict__ dst, int D) {
    int k = 0;
#if FS_AR_NEON_FP16
    for (; k + 8 <= D; k += 8) {
        const float16x8_t v = vreinterpretq_f16_u16(vld1q_u16(src + k));
        vst1q_f32(dst + k, vcvt_f32_f16(vget_low_f16(v)));
        vst1q_f32(dst + k + 4, vcvt_f32_f16(vget_high_f16(v)));
    }
#elif FS_AR_AVX2 && FS_AR_F16C
    for (; k + 8 <= D; k += 8) {
        _mm256_storeu_ps(dst + k, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + k))));
    }
#endif
    for (; k < D; ++k) dst[k] = ar_fp16_to_f32(src[k]);
}

static inline float row_slice_max(const float* ptr, int len) {
    const float neg_inf = -std::numeric_limits<float>::infinity();
    int i = 0;
    float m = neg_inf;
#if FS_AR_ARM64
    if (len >= 4) {
        float32x4_t mv = vld1q_f32(ptr);
        i = 4;
        for (; i + 4 <= len; i += 4) {
            mv = vmaxq_f32(mv, vld1q_f32(ptr + i));
        }
        m = vmaxvq_f32(mv);
    }
#endif
    for (; i < len; ++i) {
        const float v = ptr[i];
        if (std::isnan(v) || v > m) m = v;
    }
    return m;
}

static void score_maxsim_doc_batch(
    const float* __restrict__ q_f32,
    const uint16_t* __restrict__ rr_f16,
    const int32_t* __restrict__ doc_offsets,
    const int32_t* __restrict__ doc_ids,
    int count,
    int Q_toks,
    int D,
    std::vector<float>& panel,
    std::vector<float>& sc_buf,
    float* __restrict__ out_scores
) {
    if (count <= 0) return;
    CblasSgemmFn sgemm = get_cblas_sgemm();
    constexpr size_t kMaxPanelBytes = 256ULL * 1024ULL;
    const int max_panel_rows = std::max(16, static_cast<int>(kMaxPanelBytes / (static_cast<size_t>(D) * sizeof(float))));
    const int panel_cap = std::min(512, max_panel_rows);

    if (sgemm != nullptr && Q_toks >= 4 && D >= 32 && D <= 2048) {
        int b_idx[256];
        int b_off[256];
        int b_len[256];
        int i = 0;
        while (i < count) {
            int nb = 0;
            int m_toks = 0;
            while (i < count && nb < 256) {
                const int32_t d = doc_ids[i];
                const int j0 = doc_offsets[d];
                const int j1 = doc_offsets[d + 1];
                const int len = j1 - j0;
                if (len <= 0) {
                    out_scores[i] = -1e30f;
                    ++i;
                    continue;
                }
                if (nb > 0 && m_toks + len > panel_cap) break;
                if (len > panel_cap) {
                    float tot = 0.0f;
                    for (int qt = 0; qt < Q_toks; ++qt) {
                        const float* qr = q_f32 + static_cast<size_t>(qt) * static_cast<size_t>(D);
                        float mx = -std::numeric_limits<float>::infinity();
                        for (int j = j0; j < j1; ++j) {
                            const float s = dot_f16_1q_1d(qr, rr_f16 + static_cast<size_t>(j) * static_cast<size_t>(D), D);
                            if (std::isnan(s) || s > mx) mx = s;
                        }
                        tot += mx;
                    }
                    out_scores[i] = tot;
                    ++i;
                    continue;
                }
                b_idx[nb] = i;
                b_off[nb] = m_toks;
                b_len[nb] = len;
                m_toks += len;
                ++nb;
                ++i;
            }
            if (nb == 0) continue;
            const size_t need_p = static_cast<size_t>(m_toks) * static_cast<size_t>(D);
            if (panel.size() < need_p) panel.resize(need_p);
            const size_t need_s = static_cast<size_t>(Q_toks) * static_cast<size_t>(m_toks);
            if (sc_buf.size() < need_s) sc_buf.resize(need_s);
            for (int bi = 0; bi < nb; ++bi) {
                const int32_t d = doc_ids[b_idx[bi]];
                const int j0 = doc_offsets[d];
                const int len = b_len[bi];
                const int off = b_off[bi];
                for (int t = 0; t < len; ++t) {
                    cvt_f16_to_f32_row(
                        rr_f16 + static_cast<size_t>(j0 + t) * static_cast<size_t>(D),
                        panel.data() + static_cast<size_t>(off + t) * static_cast<size_t>(D),
                        D
                    );
                }
            }
            // CblasRowMajor=101, CblasNoTrans=111, CblasTrans=112
            sgemm(101, 111, 112, Q_toks, m_toks, D, 1.0f, q_f32, D, panel.data(), D, 0.0f, sc_buf.data(), m_toks);
            for (int bi = 0; bi < nb; ++bi) out_scores[b_idx[bi]] = 0.0f;
            for (int qt = 0; qt < Q_toks; ++qt) {
                const float* rp = sc_buf.data() + static_cast<size_t>(qt) * static_cast<size_t>(m_toks);
                for (int bi = 0; bi < nb; ++bi) {
                    out_scores[b_idx[bi]] += row_slice_max(rp + b_off[bi], b_len[bi]);
                }
            }
        }
        return;
    }

    for (int i = 0; i < count; ++i) {
        const int32_t d = doc_ids[i];
        const int j0 = doc_offsets[d];
        const int j1 = doc_offsets[d + 1];
        if (j1 <= j0) {
            out_scores[i] = -1e30f;
            continue;
        }
        float tot = 0.0f;
        for (int qt = 0; qt < Q_toks; ++qt) {
            const float* qr = q_f32 + static_cast<size_t>(qt) * static_cast<size_t>(D);
            float mx = -std::numeric_limits<float>::infinity();
            for (int j = j0; j < j1; ++j) {
                const float s = dot_f16_1q_1d(qr, rr_f16 + static_cast<size_t>(j) * static_cast<size_t>(D), D);
                if (std::isnan(s) || s > mx) mx = s;
            }
            tot += mx;
        }
        out_scores[i] = tot;
    }
}

// =========================================================================
// Cross-Query Pooled NVMe pread & Cold-Mmap Wave Primitives (fixes B=4 straggler)
// =========================================================================

struct PooledDiskReq {
    int64_t page_off;
    uint32_t in_page_off;
    int32_t qi;
    int32_t slot_idx;
};

struct PooledPageTask {
    int64_t page_off;
    size_t read_len;
    int r0;
    int r1;
};

static inline void execute_pooled_disk_wave(
    int fd,
    const float* __restrict__ queries,
    int D,
    size_t row_bytes,
    int workers,
    int sort_offsets,
    std::vector<PooledDiskReq>& reqs,
    std::vector<PooledPageTask>& tasks,
    std::vector<float>& wave_scores,
    std::vector<int32_t>& pread_counts
) {
    const int n_reqs = static_cast<int>(reqs.size());
    if (n_reqs <= 0) return;

    if (sort_offsets && n_reqs > 1) {
        std::sort(reqs.begin(), reqs.end(), [](const PooledDiskReq& a, const PooledDiskReq& b) {
            if (a.page_off != b.page_off) return a.page_off < b.page_off;
            if (a.in_page_off != b.in_page_off) return a.in_page_off < b.in_page_off;
            if (a.qi != b.qi) return a.qi < b.qi;
            return a.slot_idx < b.slot_idx;
        });
    }

    tasks.clear();
    const size_t min_read = ((row_bytes + 4095u) / 4096u) * 4096u;
    constexpr int64_t kMaxCoalesceBytes = 32768LL;
    if (sort_offsets) {
        int i = 0;
        while (i < n_reqs) {
            const int64_t p0 = reqs[static_cast<size_t>(i)].page_off;
            const int r0 = i;
            const int64_t end_byte = p0 + static_cast<int64_t>(reqs[static_cast<size_t>(i)].in_page_off) + static_cast<int64_t>(row_bytes);
            int64_t end_page = (end_byte + 4095LL) & ~4095LL;
            ++i;
            while (i < n_reqs) {
                const int64_t np = reqs[static_cast<size_t>(i)].page_off;
                const int64_t nb = np + static_cast<int64_t>(reqs[static_cast<size_t>(i)].in_page_off) + static_cast<int64_t>(row_bytes);
                const int64_t next_end_page = (nb + 4095LL) & ~4095LL;
                // Merge rows fully inside end_page OR sharing an overlapping page (non-4KB data_offset),
                // without ever coalescing across unreferenced page gaps.
                if (nb <= end_page) {
                    ++i;
                } else if (np < end_page && (next_end_page - p0) <= kMaxCoalesceBytes) {
                    end_page = next_end_page;
                    ++i;
                } else {
                    break;
                }
            }
            const size_t rlen = std::max(min_read, static_cast<size_t>(end_page - p0));
            tasks.push_back(PooledPageTask{p0, rlen, r0, i});
            pread_counts[static_cast<size_t>(reqs[static_cast<size_t>(r0)].qi)] += 1;
        }
    } else {
        tasks.reserve(static_cast<size_t>(n_reqs));
        for (int i = 0; i < n_reqs; ++i) {
            const int64_t p0 = reqs[static_cast<size_t>(i)].page_off;
            const int64_t end_byte = p0 + static_cast<int64_t>(reqs[static_cast<size_t>(i)].in_page_off) + static_cast<int64_t>(row_bytes);
            const int64_t end_page = (end_byte + 4095LL) & ~4095LL;
            const size_t rlen = std::max(min_read, static_cast<size_t>(end_page - p0));
            tasks.push_back(PooledPageTask{p0, rlen, i, i + 1});
            pread_counts[static_cast<size_t>(reqs[static_cast<size_t>(i)].qi)] += 1;
        }
    }

    const int n_tasks = static_cast<int>(tasks.size());
#if defined(__linux__)
    if (sort_offsets && n_tasks > 1) {
        for (int ti = 0; ti < n_tasks; ++ti) {
            ::posix_fadvise(fd, static_cast<off_t>(tasks[static_cast<size_t>(ti)].page_off),
                            static_cast<off_t>(tasks[static_cast<size_t>(ti)].read_len), POSIX_FADV_WILLNEED);
        }
    }
#endif

    const size_t d_stride = static_cast<size_t>(D);
    auto run_task = [&](int ti) {
        const PooledPageTask& t = tasks[static_cast<size_t>(ti)];
        alignas(4096) uint8_t stack_buf[16384];
        std::vector<uint8_t> heap_buf;
        uint8_t* buf = stack_buf;
        if (t.read_len > sizeof(stack_buf)) {
            heap_buf.resize(t.read_len);
            buf = heap_buf.data();
        }
        size_t done = 0;
        while (done < t.read_len) {
            const ssize_t n = ::pread(
                fd,
                buf + done,
                t.read_len - done,
                static_cast<off_t>(t.page_off + static_cast<int64_t>(done))
            );
            if (n < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (n == 0) break;
            done += static_cast<size_t>(n);
        }
        for (int ri = t.r0; ri < t.r1; ++ri) {
            const PooledDiskReq& req = reqs[static_cast<size_t>(ri)];
            const size_t rel = static_cast<size_t>((req.page_off - t.page_off) + static_cast<int64_t>(req.in_page_off));
            if (rel + row_bytes <= done) {
                const uint16_t* row_ptr = reinterpret_cast<const uint16_t*>(buf + rel);
                const float* qr = queries + static_cast<size_t>(req.qi) * d_stride;
                wave_scores[static_cast<size_t>(req.slot_idx)] = dot_f16_1q_1d(qr, row_ptr, D);
            } else {
                wave_scores[static_cast<size_t>(req.slot_idx)] = -1e30f;
            }
        }
#if defined(__linux__)
        (void)::posix_fadvise(
            fd, static_cast<off_t>(t.page_off), static_cast<off_t>(t.read_len), POSIX_FADV_DONTNEED
        );
#endif
    };

    if (workers > 1 && n_tasks > 1) {
        const int nt = std::min(workers, n_tasks);
        std::atomic<int> next_t{0};
        parallel_for_chunks(nt, [&](int) {
            while (true) {
                const int ti = next_t.fetch_add(1, std::memory_order_relaxed);
                if (ti >= n_tasks) break;
                run_task(ti);
            }
        });
    } else {
        for (int ti = 0; ti < n_tasks; ++ti) run_task(ti);
    }
}

struct DiskQueryWaveState {
    TopKTracker tk;
    int nv = 0;
    int pos = 0;
    int evals = 0;
    int wave_start = 0;
    int wave_end = 0;
    bool active = false;
    bool first_wave = true;
};

static inline size_t ar_os_page_size() {
#if defined(__APPLE__) || defined(__unix__)
    const long ps = ::sysconf(_SC_PAGESIZE);
    if (ps >= 4096 && ((ps & (ps - 1)) == 0)) return static_cast<size_t>(ps);
#endif
    return 4096u;
}

} // namespace

extern "C" {

// =========================================================================
// 1. Packed10 Adaptive Top-K
// =========================================================================
__attribute__((visibility("default")))
void fs_ar_adaptive_packed10_topk(
    const float* queries,
    const int32_t* cand_ids,
    const float* cand_est,
    const int8_t* high,
    const uint8_t* low,
    const uint16_t* scales,
    const uint8_t* sigma_u8,
    float sigma_scale,
    const uint16_t* sb_f16,
    const float* q_norm,
    const float* q_const,
    float z,
    int use_q_perp,
    int wave0,
    int wave_step,
    int skip_inside,
    int Q, int R_max, int D, int N_docs, int top_k, int max_threads,
    int32_t* out_ids,
    float* out_scores,
    int32_t* out_evals,
    int32_t* out_r_stop
) {
    if (Q <= 0 || top_k <= 0) return;
    const int workers = detect_worker_threads(max_threads);
    auto run_one = [&](int qi, bool par_wave) {
        const float* qr = queries + static_cast<size_t>(qi) * static_cast<size_t>(D);
        SmallBuf<int32_t> v_ids(std::max(1, R_max));
        SmallBuf<float> ub(std::max(1, R_max));
        SmallBuf<float> sm(std::max(1, R_max));
        int nv = 0;
        if (R_max > 0 && N_docs > 0) {
            compute_bounds(
                cand_ids + static_cast<size_t>(qi) * static_cast<size_t>(R_max),
                cand_est + static_cast<size_t>(qi) * static_cast<size_t>(R_max),
                R_max, N_docs, sigma_u8, sigma_scale, sb_f16,
                q_norm[qi], q_const ? q_const[qi] : 0.0f, z, use_q_perp,
                v_ids.data(), ub.data(), sm.data(), nv
            );
        }
        auto scorer = [&](const int32_t* ids, int cnt, float* dst, bool do_par, int w) {
            if (do_par) {
                const int nt = std::min(w, cnt);
                parallel_for_chunks(nt, [&](int t) {
                    const int i0 = (cnt * t) / nt;
                    const int i1 = (cnt * (t + 1)) / nt;
                    for (int i = i0; i < i1; ++i) {
                        dst[i] = packed10_dot_1(qr, high, low, scales, D, ids[i]);
                    }
                });
            } else {
                for (int i = 0; i < cnt; ++i) {
                    dst[i] = packed10_dot_1(qr, high, low, scales, D, ids[i]);
                }
            }
        };
        int32_t ev = 0, rstop = 0;
        run_adaptive_dense_query(
            v_ids.data(), ub.data(), sm.data(), nv, top_k, wave0, wave_step, skip_inside,
            par_wave, workers, scorer,
            out_ids + static_cast<size_t>(qi) * static_cast<size_t>(top_k),
            out_scores + static_cast<size_t>(qi) * static_cast<size_t>(top_k),
            ev, rstop
        );
        if (out_evals) out_evals[qi] = ev;
        if (out_r_stop) out_r_stop[qi] = rstop;
    };

    if (Q == 1) {
        run_one(0, true);
    } else if (workers > 1) {
        std::atomic<int> next_q{0};
        const int nt = std::min(workers, Q);
        parallel_for_chunks(nt, [&](int) {
            while (true) {
                const int qi = next_q.fetch_add(1, std::memory_order_relaxed);
                if (qi >= Q) break;
                run_one(qi, false);
            }
        });
    } else {
        for (int qi = 0; qi < Q; ++qi) run_one(qi, false);
    }
}

// =========================================================================
// 2. Grouped9 Adaptive Top-K
// =========================================================================
__attribute__((visibility("default")))
void fs_ar_adaptive_grouped9_topk(
    const float* queries,
    const int32_t* cand_ids,
    const float* cand_est,
    const int8_t* high,
    const uint8_t* low,
    const uint16_t* scales,
    const uint8_t* sigma_u8,
    float sigma_scale,
    const uint16_t* sb_f16,
    const float* q_norm,
    const float* q_const,
    float z,
    int use_q_perp,
    int wave0,
    int wave_step,
    int skip_inside,
    int Q, int R_max, int D, int N_docs, int top_k, int max_threads,
    int32_t* out_ids,
    float* out_scores,
    int32_t* out_evals,
    int32_t* out_r_stop
) {
    if (Q <= 0 || top_k <= 0) return;
    const int workers = detect_worker_threads(max_threads);
    auto run_one = [&](int qi, bool par_wave) {
        const float* qr = queries + static_cast<size_t>(qi) * static_cast<size_t>(D);
        SmallBuf<int32_t> v_ids(std::max(1, R_max));
        SmallBuf<float> ub(std::max(1, R_max));
        SmallBuf<float> sm(std::max(1, R_max));
        int nv = 0;
        if (R_max > 0 && N_docs > 0) {
            compute_bounds(
                cand_ids + static_cast<size_t>(qi) * static_cast<size_t>(R_max),
                cand_est + static_cast<size_t>(qi) * static_cast<size_t>(R_max),
                R_max, N_docs, sigma_u8, sigma_scale, sb_f16,
                q_norm[qi], q_const ? q_const[qi] : 0.0f, z, use_q_perp,
                v_ids.data(), ub.data(), sm.data(), nv
            );
        }
        auto scorer = [&](const int32_t* ids, int cnt, float* dst, bool do_par, int w) {
            if (do_par) {
                const int nt = std::min(w, cnt);
                parallel_for_chunks(nt, [&](int t) {
                    const int i0 = (cnt * t) / nt;
                    const int i1 = (cnt * (t + 1)) / nt;
                    for (int i = i0; i < i1; ++i) {
                        dst[i] = grouped9_dot_1(qr, high, low, scales, D, ids[i]);
                    }
                });
            } else {
                for (int i = 0; i < cnt; ++i) {
                    dst[i] = grouped9_dot_1(qr, high, low, scales, D, ids[i]);
                }
            }
        };
        int32_t ev = 0, rstop = 0;
        run_adaptive_dense_query(
            v_ids.data(), ub.data(), sm.data(), nv, top_k, wave0, wave_step, skip_inside,
            par_wave, workers, scorer,
            out_ids + static_cast<size_t>(qi) * static_cast<size_t>(top_k),
            out_scores + static_cast<size_t>(qi) * static_cast<size_t>(top_k),
            ev, rstop
        );
        if (out_evals) out_evals[qi] = ev;
        if (out_r_stop) out_r_stop[qi] = rstop;
    };

    if (Q == 1) {
        run_one(0, true);
    } else if (workers > 1) {
        std::atomic<int> next_q{0};
        const int nt = std::min(workers, Q);
        parallel_for_chunks(nt, [&](int) {
            while (true) {
                const int qi = next_q.fetch_add(1, std::memory_order_relaxed);
                if (qi >= Q) break;
                run_one(qi, false);
            }
        });
    } else {
        for (int qi = 0; qi < Q; ++qi) run_one(qi, false);
    }
}

// =========================================================================
// 3. Dense FP16 In-RAM Adaptive Top-K
// =========================================================================
__attribute__((visibility("default")))
void fs_ar_adaptive_dense_fp16_topk(
    const float* queries,
    const int32_t* cand_ids,
    const float* cand_est,
    const uint16_t* rr_f16,
    const uint8_t* sigma_u8,
    float sigma_scale,
    const uint16_t* sb_f16,
    const float* q_norm,
    const float* q_const,
    float z,
    int use_q_perp,
    int wave0,
    int wave_step,
    int skip_inside,
    int Q, int R_max, int D, int N_docs, int top_k, int max_threads,
    int32_t* out_ids,
    float* out_scores,
    int32_t* out_evals,
    int32_t* out_r_stop
) {
    if (Q <= 0 || top_k <= 0) return;
    const int workers = detect_worker_threads(max_threads);
    const size_t d_stride = static_cast<size_t>(D);
    auto score_slice = [&](const float* qr, const int32_t* ids, int cnt, float* dst) {
        int i = 0;
        for (; i + 4 <= cnt; i += 4) {
#if defined(__GNUC__) || defined(__clang__)
            if (i + 8 <= cnt) {
                __builtin_prefetch(rr_f16 + static_cast<size_t>(ids[i + 4]) * d_stride, 0, 0);
                __builtin_prefetch(rr_f16 + static_cast<size_t>(ids[i + 5]) * d_stride, 0, 0);
                __builtin_prefetch(rr_f16 + static_cast<size_t>(ids[i + 6]) * d_stride, 0, 0);
                __builtin_prefetch(rr_f16 + static_cast<size_t>(ids[i + 7]) * d_stride, 0, 0);
            }
#endif
            dot_f16_1q_4d(
                qr,
                rr_f16 + static_cast<size_t>(ids[i + 0]) * d_stride,
                rr_f16 + static_cast<size_t>(ids[i + 1]) * d_stride,
                rr_f16 + static_cast<size_t>(ids[i + 2]) * d_stride,
                rr_f16 + static_cast<size_t>(ids[i + 3]) * d_stride,
                D, dst + i
            );
        }
        for (; i < cnt; ++i) {
            dst[i] = dot_f16_1q_1d(qr, rr_f16 + static_cast<size_t>(ids[i]) * d_stride, D);
        }
    };

    auto run_one = [&](int qi, bool par_wave) {
        const float* qr = queries + static_cast<size_t>(qi) * d_stride;
        SmallBuf<int32_t> v_ids(std::max(1, R_max));
        SmallBuf<float> ub(std::max(1, R_max));
        SmallBuf<float> sm(std::max(1, R_max));
        int nv = 0;
        if (R_max > 0 && N_docs > 0) {
            compute_bounds(
                cand_ids + static_cast<size_t>(qi) * static_cast<size_t>(R_max),
                cand_est + static_cast<size_t>(qi) * static_cast<size_t>(R_max),
                R_max, N_docs, sigma_u8, sigma_scale, sb_f16,
                q_norm[qi], q_const ? q_const[qi] : 0.0f, z, use_q_perp,
                v_ids.data(), ub.data(), sm.data(), nv
            );
        }
        auto scorer = [&](const int32_t* ids, int cnt, float* dst, bool do_par, int w) {
            if (do_par && cnt >= 32) {
                const int nt = std::min(w, cnt / 8);
                parallel_for_chunks(nt, [&](int t) {
                    const int i0 = (cnt * t) / nt;
                    const int i1 = (cnt * (t + 1)) / nt;
                    score_slice(qr, ids + i0, i1 - i0, dst + i0);
                });
            } else {
                score_slice(qr, ids, cnt, dst);
            }
        };
        int32_t ev = 0, rstop = 0;
        run_adaptive_dense_query(
            v_ids.data(), ub.data(), sm.data(), nv, top_k, wave0, wave_step, skip_inside,
            par_wave, workers, scorer,
            out_ids + static_cast<size_t>(qi) * static_cast<size_t>(top_k),
            out_scores + static_cast<size_t>(qi) * static_cast<size_t>(top_k),
            ev, rstop
        );
        if (out_evals) out_evals[qi] = ev;
        if (out_r_stop) out_r_stop[qi] = rstop;
    };

    if (Q == 1) {
        run_one(0, true);
    } else if (workers > 1) {
        std::atomic<int> next_q{0};
        const int nt = std::min(workers, Q);
        parallel_for_chunks(nt, [&](int) {
            while (true) {
                const int qi = next_q.fetch_add(1, std::memory_order_relaxed);
                if (qi >= Q) break;
                run_one(qi, false);
            }
        });
    } else {
        for (int qi = 0; qi < Q; ++qi) run_one(qi, false);
    }
}

// =========================================================================
// 4. MaxSim FP16 Adaptive Top-K (AMX cblas_sgemm waves + portable fallback)
// =========================================================================
__attribute__((visibility("default")))
void fs_ar_adaptive_maxsim_fp16_topk(
    const float* queries,
    const int32_t* cand_ids,
    const float* cand_est,
    const uint16_t* rr_f16,
    const int32_t* doc_offsets,
    const uint8_t* doc_sigma_u8,
    float sigma_scale,
    const float* q_l2_scale,
    float z,
    int wave0,
    int wave_step,
    int skip_inside,
    int N_q, int Q_toks, int R_max, int D, int N_docs, int top_k, int max_threads,
    int32_t* out_ids,
    float* out_scores,
    int32_t* out_evals,
    int32_t* out_r_stop
) {
    if (N_q <= 0 || top_k <= 0) return;
    const int workers = detect_worker_threads(max_threads);
    const size_t q_stride = static_cast<size_t>(Q_toks) * static_cast<size_t>(D);

    auto run_one = [&](int qi) {
        const float* qr = queries + static_cast<size_t>(qi) * q_stride;
        SmallBuf<int32_t> v_ids(std::max(1, R_max));
        SmallBuf<float> ub(std::max(1, R_max));
        SmallBuf<float> sm(std::max(1, R_max));
        std::vector<float> panel;
        std::vector<float> sc_buf;
        int nv = 0;
        if (R_max > 0 && N_docs > 0) {
            compute_bounds(
                cand_ids + static_cast<size_t>(qi) * static_cast<size_t>(R_max),
                cand_est + static_cast<size_t>(qi) * static_cast<size_t>(R_max),
                R_max, N_docs, doc_sigma_u8, sigma_scale, nullptr,
                q_l2_scale[qi], 0.0f, z, 0,
                v_ids.data(), ub.data(), sm.data(), nv
            );
        }
        auto scorer = [&](const int32_t* ids, int cnt, float* dst, bool, int) {
            score_maxsim_doc_batch(qr, rr_f16, doc_offsets, ids, cnt, Q_toks, D, panel, sc_buf, dst);
        };
        int32_t ev = 0, rstop = 0;
        run_adaptive_dense_query(
            v_ids.data(), ub.data(), sm.data(), nv, top_k, wave0, wave_step, skip_inside,
            false, 1, scorer,
            out_ids + static_cast<size_t>(qi) * static_cast<size_t>(top_k),
            out_scores + static_cast<size_t>(qi) * static_cast<size_t>(top_k),
            ev, rstop
        );
        if (out_evals) out_evals[qi] = ev;
        if (out_r_stop) out_r_stop[qi] = rstop;
    };

    if (N_q == 1 || workers == 1) {
        for (int qi = 0; qi < N_q; ++qi) run_one(qi);
    } else {
        std::atomic<int> next_q{0};
        const int nt = std::min(workers, N_q);
        parallel_for_chunks(nt, [&](int) {
            while (true) {
                const int qi = next_q.fetch_add(1, std::memory_order_relaxed);
                if (qi >= N_q) break;
                run_one(qi);
            }
        });
    }
}

// =========================================================================
// 5. Part B: Uncached F_NOCACHE / Cross-Query Pooled NVMe & Cold-Mmap rerank.f16
// =========================================================================
__attribute__((visibility("default")))
int fs_ar_disk_configure_nocache(int fd) {
    if (fd < 0) return -1;
#if defined(__APPLE__)
    if (::fcntl(fd, F_NOCACHE, 1) < 0) {
        return -2;
    }
    (void)::fcntl(fd, F_RDAHEAD, 0);
    return 0;
#elif defined(__linux__)
    (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
    return 0;
#else
    return 0;
#endif
}

__attribute__((visibility("default")))
int fs_ar_disk_open_nocache(const char* path) {
    if (path == nullptr) return -1;
    const int fd = ::open(path, O_RDONLY);
    if (fd < 0) return -1;
    const int rc = fs_ar_disk_configure_nocache(fd);
    if (rc < 0) {
        ::close(fd);
        return rc;
    }
    return fd;
}

__attribute__((visibility("default")))
void fs_ar_disk_close(int fd) {
    if (fd >= 0) ::close(fd);
}

__attribute__((visibility("default")))
void fs_ar_disk_fixed_pread_topk(
    int fd,
    int64_t data_offset,
    const float* queries,
    const int32_t* cand_ids,
    int Q, int R, int D, int N_docs, int top_k,
    int batch_chunk,
    int max_threads,
    int sort_offsets,
    int32_t* out_ids,
    float* out_scores,
    int32_t* out_preads
) {
    if (Q <= 0 || top_k <= 0) return;
    if (R <= 0 || N_docs <= 0) {
        for (int qi = 0; qi < Q; ++qi) {
            for (int k = 0; k < top_k; ++k) {
                out_ids[static_cast<size_t>(qi) * static_cast<size_t>(top_k) + static_cast<size_t>(k)] = -1;
                out_scores[static_cast<size_t>(qi) * static_cast<size_t>(top_k) + static_cast<size_t>(k)] = -1e30f;
            }
            if (out_preads) out_preads[qi] = 0;
        }
        return;
    }

    const int workers = detect_worker_threads(max_threads);
    const int bstep = std::max(1, batch_chunk);
    const size_t row_bytes = static_cast<size_t>(D) * sizeof(uint16_t);
    const int super_q = 64;

    std::vector<PooledDiskReq> reqs;
    std::vector<PooledPageTask> tasks;
    std::vector<int32_t> wave_doc_ids;
    std::vector<float> wave_scores;
    std::vector<int32_t> pread_counts(static_cast<size_t>(Q), 0);

    for (int qb = 0; qb < Q; qb += super_q) {
        const int qe = std::min(qb + super_q, Q);
        const int sq = qe - qb;
        std::vector<TopKTracker> trackers(static_cast<size_t>(sq));
        std::vector<int> q_pos(static_cast<size_t>(sq), 0);
        std::vector<int> q_wstart(static_cast<size_t>(sq), 0);
        std::vector<int> q_wend(static_cast<size_t>(sq), 0);
        for (int li = 0; li < sq; ++li) trackers[static_cast<size_t>(li)].init(top_k);

        while (true) {
            reqs.clear();
            wave_doc_ids.clear();
            for (int li = 0; li < sq; ++li) {
                const int qi = qb + li;
                const int32_t* crow = cand_ids + static_cast<size_t>(qi) * static_cast<size_t>(R);
                q_wstart[static_cast<size_t>(li)] = static_cast<int>(wave_doc_ids.size());
                int pos = q_pos[static_cast<size_t>(li)];
                int bcnt = 0;
                while (pos < R && bcnt < bstep) {
                    const int32_t id = crow[pos++];
                    if (id >= 0 && id < N_docs) {
                        const int slot = static_cast<int>(wave_doc_ids.size());
                        const int64_t byte_off = data_offset + static_cast<int64_t>(id) * static_cast<int64_t>(row_bytes);
                        const int64_t page_off = byte_off & ~4095LL;
                        reqs.push_back(PooledDiskReq{page_off, static_cast<uint32_t>(byte_off - page_off), qi, slot});
                        wave_doc_ids.push_back(id);
                        ++bcnt;
                    }
                }
                q_pos[static_cast<size_t>(li)] = pos;
                q_wend[static_cast<size_t>(li)] = static_cast<int>(wave_doc_ids.size());
            }
            if (reqs.empty()) break;

            wave_scores.resize(wave_doc_ids.size());
            execute_pooled_disk_wave(fd, queries, D, row_bytes, workers, sort_offsets, reqs, tasks, wave_scores, pread_counts);
            for (int li = 0; li < sq; ++li) {
                const int s0 = q_wstart[static_cast<size_t>(li)];
                const int s1 = q_wend[static_cast<size_t>(li)];
                for (int s = s0; s < s1; ++s) {
                    trackers[static_cast<size_t>(li)].push(wave_scores[static_cast<size_t>(s)], wave_doc_ids[static_cast<size_t>(s)]);
                }
            }
        }

        for (int li = 0; li < sq; ++li) {
            const int qi = qb + li;
            trackers[static_cast<size_t>(li)].finalize(
                top_k,
                out_ids + static_cast<size_t>(qi) * static_cast<size_t>(top_k),
                out_scores + static_cast<size_t>(qi) * static_cast<size_t>(top_k)
            );
            if (out_preads) out_preads[qi] = pread_counts[static_cast<size_t>(qi)];
        }
    }
}

__attribute__((visibility("default")))
void fs_ar_disk_adaptive_pread_topk(
    int fd,
    int64_t data_offset,
    const float* queries,
    const int32_t* cand_ids,
    const float* cand_est,
    const uint8_t* sigma_u8,
    float sigma_scale,
    const uint16_t* sb_f16,
    const float* q_norm,
    const float* q_const,
    float z,
    int use_q_perp,
    int wave0,
    int wave_step,
    int skip_inside,
    int max_threads,
    int sort_offsets,
    int Q, int R_max, int D, int N_docs, int top_k,
    int32_t* out_ids,
    float* out_scores,
    int32_t* out_evals,
    int32_t* out_r_stop,
    int32_t* out_preads
) {
    if (Q <= 0 || top_k <= 0) return;
    if (R_max <= 0 || N_docs <= 0) {
        for (int qi = 0; qi < Q; ++qi) {
            for (int k = 0; k < top_k; ++k) {
                out_ids[static_cast<size_t>(qi) * static_cast<size_t>(top_k) + static_cast<size_t>(k)] = -1;
                out_scores[static_cast<size_t>(qi) * static_cast<size_t>(top_k) + static_cast<size_t>(k)] = -1e30f;
            }
            if (out_evals) out_evals[qi] = 0;
            if (out_r_stop) out_r_stop[qi] = 0;
            if (out_preads) out_preads[qi] = 0;
        }
        return;
    }

    const int workers = detect_worker_threads(max_threads);
    const size_t row_bytes = static_cast<size_t>(D) * sizeof(uint16_t);
    const int w0_base = std::max(top_k, std::max(1, wave0));
    const int ws = std::max(4, wave_step);
    const int super_q = 64;

    std::vector<PooledDiskReq> reqs;
    std::vector<PooledPageTask> tasks;
    std::vector<int32_t> wave_doc_ids;
    std::vector<float> wave_scores;
    std::vector<int32_t> pread_counts(static_cast<size_t>(Q), 0);

    for (int qb = 0; qb < Q; qb += super_q) {
        const int qe = std::min(qb + super_q, Q);
        const int sq = qe - qb;
        const size_t r_stride = static_cast<size_t>(R_max);
        std::vector<int32_t> all_v_ids(static_cast<size_t>(sq) * r_stride);
        std::vector<float> all_ub(static_cast<size_t>(sq) * r_stride);
        std::vector<float> all_sm(static_cast<size_t>(sq) * r_stride);
        std::vector<DiskQueryWaveState> states(static_cast<size_t>(sq));

        for (int li = 0; li < sq; ++li) {
            const int qi = qb + li;
            auto& st = states[static_cast<size_t>(li)];
            st.tk.init(top_k);
            compute_bounds(
                cand_ids + static_cast<size_t>(qi) * r_stride,
                cand_est + static_cast<size_t>(qi) * r_stride,
                R_max, N_docs, sigma_u8, sigma_scale, sb_f16,
                q_norm[qi], q_const ? q_const[qi] : 0.0f, z, use_q_perp,
                all_v_ids.data() + static_cast<size_t>(li) * r_stride,
                all_ub.data() + static_cast<size_t>(li) * r_stride,
                all_sm.data() + static_cast<size_t>(li) * r_stride,
                st.nv
            );
            st.active = (st.nv > 0);
        }

        while (true) {
            reqs.clear();
            wave_doc_ids.clear();
            for (int li = 0; li < sq; ++li) {
                auto& st = states[static_cast<size_t>(li)];
                st.wave_start = static_cast<int>(wave_doc_ids.size());
                st.wave_end = st.wave_start;
                if (!st.active) continue;

                const int qi = qb + li;
                const int32_t* v_ids = all_v_ids.data() + static_cast<size_t>(li) * r_stride;
                const float* ub = all_ub.data() + static_cast<size_t>(li) * r_stride;
                const float* sm = all_sm.data() + static_cast<size_t>(li) * r_stride;

                if (st.first_wave) {
                    const int take = std::min(st.nv - st.pos, w0_base);
                    for (int i = 0; i < take; ++i) {
                        const int32_t id = v_ids[st.pos + i];
                        const int slot = static_cast<int>(wave_doc_ids.size());
                        const int64_t byte_off = data_offset + static_cast<int64_t>(id) * static_cast<int64_t>(row_bytes);
                        const int64_t page_off = byte_off & ~4095LL;
                        reqs.push_back(PooledDiskReq{page_off, static_cast<uint32_t>(byte_off - page_off), qi, slot});
                        wave_doc_ids.push_back(id);
                    }
                    st.pos += take;
                    st.first_wave = false;
                } else {
                    if (st.pos >= st.nv || (st.tk.is_full() && sm[st.pos] < st.tk.tau)) {
                        st.active = false;
                        continue;
                    }
                    const float tau = st.tk.tau;
                    const bool full = st.tk.is_full();
                    int bcnt = 0;
                    while (st.pos < st.nv && bcnt < ws) {
                        if (full && sm[st.pos] < tau) {
                            st.active = false;
                            break;
                        }
                        if (!skip_inside || !full || ub[st.pos] >= tau) {
                            const int32_t id = v_ids[st.pos];
                            const int slot = static_cast<int>(wave_doc_ids.size());
                            const int64_t byte_off = data_offset + static_cast<int64_t>(id) * static_cast<int64_t>(row_bytes);
                            const int64_t page_off = byte_off & ~4095LL;
                            reqs.push_back(PooledDiskReq{page_off, static_cast<uint32_t>(byte_off - page_off), qi, slot});
                            wave_doc_ids.push_back(id);
                            ++bcnt;
                        }
                        ++st.pos;
                    }
                    if (bcnt == 0) {
                        st.active = false;
                    }
                }
                st.wave_end = static_cast<int>(wave_doc_ids.size());
            }

            if (reqs.empty()) break;

            wave_scores.resize(wave_doc_ids.size());
            execute_pooled_disk_wave(fd, queries, D, row_bytes, workers, sort_offsets, reqs, tasks, wave_scores, pread_counts);

            for (int li = 0; li < sq; ++li) {
                auto& st = states[static_cast<size_t>(li)];
                for (int s = st.wave_start; s < st.wave_end; ++s) {
                    st.tk.push(wave_scores[static_cast<size_t>(s)], wave_doc_ids[static_cast<size_t>(s)]);
                }
                st.evals += (st.wave_end - st.wave_start);
                if (st.pos >= st.nv) st.active = false;
            }
        }

        for (int li = 0; li < sq; ++li) {
            const int qi = qb + li;
            auto& st = states[static_cast<size_t>(li)];
            st.tk.finalize(
                top_k,
                out_ids + static_cast<size_t>(qi) * static_cast<size_t>(top_k),
                out_scores + static_cast<size_t>(qi) * static_cast<size_t>(top_k)
            );
            if (out_evals) out_evals[qi] = st.evals;
            if (out_r_stop) out_r_stop[qi] = st.pos;
            if (out_preads) out_preads[qi] = pread_counts[static_cast<size_t>(qi)];
        }
    }
}

__attribute__((visibility("default")))
void fs_ar_mmap_madvise_adaptive_topk(
    const uint16_t* rr_f16_mmap,
    const float* queries,
    const int32_t* cand_ids,
    const float* cand_est,
    const uint8_t* sigma_u8,
    float sigma_scale,
    const uint16_t* sb_f16,
    const float* q_norm,
    const float* q_const,
    float z,
    int use_q_perp,
    int wave0,
    int wave_step,
    int skip_inside,
    int use_madvise,
    int Q, int R_max, int D, int N_docs, int top_k, int max_threads,
    int32_t* out_ids,
    float* out_scores,
    int32_t* out_evals,
    int32_t* out_r_stop
) {
    if (Q <= 0 || top_k <= 0) return;
    if (R_max <= 0 || N_docs <= 0) {
        for (int qi = 0; qi < Q; ++qi) {
            for (int k = 0; k < top_k; ++k) {
                out_ids[static_cast<size_t>(qi) * static_cast<size_t>(top_k) + static_cast<size_t>(k)] = -1;
                out_scores[static_cast<size_t>(qi) * static_cast<size_t>(top_k) + static_cast<size_t>(k)] = -1e30f;
            }
            if (out_evals) out_evals[qi] = 0;
            if (out_r_stop) out_r_stop[qi] = 0;
        }
        return;
    }

    const int workers = detect_worker_threads(max_threads);
    const size_t d_stride = static_cast<size_t>(D);
    const size_t row_bytes = d_stride * sizeof(uint16_t);
    const size_t page_sz = ar_os_page_size();
    const uintptr_t page_mask = ~(static_cast<uintptr_t>(page_sz) - 1u);
    const int w0_base = std::max(top_k, std::max(1, wave0));
    const int ws = std::max(4, wave_step);
    const int super_q = 64;

    struct MmapReq {
        int32_t qi;
        int32_t doc_id;
        int32_t slot_idx;
    };
    std::vector<MmapReq> wave_reqs;
    std::vector<float> wave_scores;

    for (int qb = 0; qb < Q; qb += super_q) {
        const int qe = std::min(qb + super_q, Q);
        const int sq = qe - qb;
        const size_t r_stride = static_cast<size_t>(R_max);
        std::vector<int32_t> all_v_ids(static_cast<size_t>(sq) * r_stride);
        std::vector<float> all_ub(static_cast<size_t>(sq) * r_stride);
        std::vector<float> all_sm(static_cast<size_t>(sq) * r_stride);
        std::vector<DiskQueryWaveState> states(static_cast<size_t>(sq));

        for (int li = 0; li < sq; ++li) {
            const int qi = qb + li;
            auto& st = states[static_cast<size_t>(li)];
            st.tk.init(top_k);
            compute_bounds(
                cand_ids + static_cast<size_t>(qi) * r_stride,
                cand_est + static_cast<size_t>(qi) * r_stride,
                R_max, N_docs, sigma_u8, sigma_scale, sb_f16,
                q_norm[qi], q_const ? q_const[qi] : 0.0f, z, use_q_perp,
                all_v_ids.data() + static_cast<size_t>(li) * r_stride,
                all_ub.data() + static_cast<size_t>(li) * r_stride,
                all_sm.data() + static_cast<size_t>(li) * r_stride,
                st.nv
            );
            st.active = (st.nv > 0);
        }

        while (true) {
            wave_reqs.clear();
            for (int li = 0; li < sq; ++li) {
                auto& st = states[static_cast<size_t>(li)];
                st.wave_start = static_cast<int>(wave_reqs.size());
                st.wave_end = st.wave_start;
                if (!st.active) continue;

                const int qi = qb + li;
                const int32_t* v_ids = all_v_ids.data() + static_cast<size_t>(li) * r_stride;
                const float* ub = all_ub.data() + static_cast<size_t>(li) * r_stride;
                const float* sm = all_sm.data() + static_cast<size_t>(li) * r_stride;

                if (st.first_wave) {
                    const int take = std::min(st.nv - st.pos, w0_base);
                    for (int i = 0; i < take; ++i) {
                        const int slot = static_cast<int>(wave_reqs.size());
                        wave_reqs.push_back(MmapReq{qi, v_ids[st.pos + i], slot});
                    }
                    st.pos += take;
                    st.first_wave = false;
                } else {
                    if (st.pos >= st.nv || (st.tk.is_full() && sm[st.pos] < st.tk.tau)) {
                        st.active = false;
                        continue;
                    }
                    const float tau = st.tk.tau;
                    const bool full = st.tk.is_full();
                    int bcnt = 0;
                    while (st.pos < st.nv && bcnt < ws) {
                        if (full && sm[st.pos] < tau) {
                            st.active = false;
                            break;
                        }
                        if (!skip_inside || !full || ub[st.pos] >= tau) {
                            const int slot = static_cast<int>(wave_reqs.size());
                            wave_reqs.push_back(MmapReq{qi, v_ids[st.pos], slot});
                            ++bcnt;
                        }
                        ++st.pos;
                    }
                    if (bcnt == 0) st.active = false;
                }
                st.wave_end = static_cast<int>(wave_reqs.size());
            }

            const int n_reqs = static_cast<int>(wave_reqs.size());
            if (n_reqs == 0) break;

#if defined(__APPLE__) || defined(__unix__)
            if (use_madvise) {
                std::vector<std::pair<uintptr_t, uintptr_t>> spans;
                spans.reserve(static_cast<size_t>(n_reqs));
                for (int i = 0; i < n_reqs; ++i) {
                    const uintptr_t addr = reinterpret_cast<uintptr_t>(
                        rr_f16_mmap + static_cast<size_t>(wave_reqs[static_cast<size_t>(i)].doc_id) * d_stride
                    );
                    const uintptr_t page = addr & page_mask;
                    const uintptr_t end_p = page + (((addr - page) + row_bytes + page_sz - 1u) / page_sz) * page_sz;
                    spans.emplace_back(page, end_p);
                }
                std::sort(spans.begin(), spans.end());
                size_t si = 0;
                while (si < spans.size()) {
                    const uintptr_t p0 = spans[si].first;
                    uintptr_t p1 = spans[si].second;
                    ++si;
                    while (si < spans.size() && spans[si].first <= p1) {
                        if (spans[si].second > p1) p1 = spans[si].second;
                        ++si;
                    }
                    (void)::madvise(reinterpret_cast<void*>(p0), static_cast<size_t>(p1 - p0), MADV_WILLNEED);
                }
            }
#else
            (void)use_madvise;
            (void)row_bytes;
            (void)page_sz;
            (void)page_mask;
#endif

            wave_scores.resize(static_cast<size_t>(n_reqs));
            auto score_range = [&](int i0, int i1) {
                int i = i0;
                while (i < i1) {
                    const int32_t q_cur = wave_reqs[static_cast<size_t>(i)].qi;
                    const float* qr = queries + static_cast<size_t>(q_cur) * d_stride;
                    if (
                        i + 4 <= i1
                        && wave_reqs[static_cast<size_t>(i + 1)].qi == q_cur
                        && wave_reqs[static_cast<size_t>(i + 2)].qi == q_cur
                        && wave_reqs[static_cast<size_t>(i + 3)].qi == q_cur
                    ) {
                        float tmp4[4];
                        dot_f16_1q_4d(
                            qr,
                            rr_f16_mmap + static_cast<size_t>(wave_reqs[static_cast<size_t>(i + 0)].doc_id) * d_stride,
                            rr_f16_mmap + static_cast<size_t>(wave_reqs[static_cast<size_t>(i + 1)].doc_id) * d_stride,
                            rr_f16_mmap + static_cast<size_t>(wave_reqs[static_cast<size_t>(i + 2)].doc_id) * d_stride,
                            rr_f16_mmap + static_cast<size_t>(wave_reqs[static_cast<size_t>(i + 3)].doc_id) * d_stride,
                            D, tmp4
                        );
                        wave_scores[static_cast<size_t>(wave_reqs[static_cast<size_t>(i + 0)].slot_idx)] = tmp4[0];
                        wave_scores[static_cast<size_t>(wave_reqs[static_cast<size_t>(i + 1)].slot_idx)] = tmp4[1];
                        wave_scores[static_cast<size_t>(wave_reqs[static_cast<size_t>(i + 2)].slot_idx)] = tmp4[2];
                        wave_scores[static_cast<size_t>(wave_reqs[static_cast<size_t>(i + 3)].slot_idx)] = tmp4[3];
                        i += 4;
                    } else {
                        const MmapReq& r = wave_reqs[static_cast<size_t>(i)];
                        wave_scores[static_cast<size_t>(r.slot_idx)] = dot_f16_1q_1d(
                            qr,
                            rr_f16_mmap + static_cast<size_t>(r.doc_id) * d_stride,
                            D
                        );
                        ++i;
                    }
                }
            };
            if (workers > 1 && n_reqs >= 8) {
                const int nt = std::min(workers, n_reqs);
                parallel_for_chunks(nt, [&](int t) {
                    score_range((n_reqs * t) / nt, (n_reqs * (t + 1)) / nt);
                });
            } else {
                score_range(0, n_reqs);
            }

            for (int li = 0; li < sq; ++li) {
                auto& st = states[static_cast<size_t>(li)];
                for (int s = st.wave_start; s < st.wave_end; ++s) {
                    st.tk.push(wave_scores[static_cast<size_t>(s)], wave_reqs[static_cast<size_t>(s)].doc_id);
                }
                st.evals += (st.wave_end - st.wave_start);
                if (st.pos >= st.nv) st.active = false;
            }
        }

        for (int li = 0; li < sq; ++li) {
            const int qi = qb + li;
            auto& st = states[static_cast<size_t>(li)];
            st.tk.finalize(
                top_k,
                out_ids + static_cast<size_t>(qi) * static_cast<size_t>(top_k),
                out_scores + static_cast<size_t>(qi) * static_cast<size_t>(top_k)
            );
            if (out_evals) out_evals[qi] = st.evals;
            if (out_r_stop) out_r_stop[qi] = st.pos;
        }
    }
}

} // extern "C"
"""

_ADAPTIVE_RESCORE_CPP_SOURCE = (
    _ADAPTIVE_RESCORE_CPP_HEAD + _COMMON_RUNTIME_CPP + _ADAPTIVE_RESCORE_CPP_BODY
)


def _bind_adaptive_rescore_argtypes(lib: ctypes.CDLL) -> ctypes.CDLL:
    c_vp = ctypes.c_void_p
    c_i = ctypes.c_int
    c_i64 = ctypes.c_int64
    c_f = ctypes.c_float

    lib.fs_ar_adaptive_packed10_topk.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_f, c_vp, c_vp, c_vp,
        c_f, c_i, c_i, c_i, c_i,
        c_i, c_i, c_i, c_i, c_i, c_i,
        c_vp, c_vp, c_vp, c_vp,
    ]
    lib.fs_ar_adaptive_packed10_topk.restype = None

    lib.fs_ar_adaptive_grouped9_topk.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_f, c_vp, c_vp, c_vp,
        c_f, c_i, c_i, c_i, c_i,
        c_i, c_i, c_i, c_i, c_i, c_i,
        c_vp, c_vp, c_vp, c_vp,
    ]
    lib.fs_ar_adaptive_grouped9_topk.restype = None

    lib.fs_ar_adaptive_dense_fp16_topk.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_vp, c_f, c_vp, c_vp, c_vp,
        c_f, c_i, c_i, c_i, c_i,
        c_i, c_i, c_i, c_i, c_i, c_i,
        c_vp, c_vp, c_vp, c_vp,
    ]
    lib.fs_ar_adaptive_dense_fp16_topk.restype = None

    lib.fs_ar_adaptive_maxsim_fp16_topk.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_f, c_vp,
        c_f, c_i, c_i, c_i,
        c_i, c_i, c_i, c_i, c_i, c_i, c_i,
        c_vp, c_vp, c_vp, c_vp,
    ]
    lib.fs_ar_adaptive_maxsim_fp16_topk.restype = None

    lib.fs_ar_disk_configure_nocache.argtypes = [c_i]
    lib.fs_ar_disk_configure_nocache.restype = c_i

    lib.fs_ar_disk_open_nocache.argtypes = [ctypes.c_char_p]
    lib.fs_ar_disk_open_nocache.restype = c_i

    lib.fs_ar_disk_close.argtypes = [c_i]
    lib.fs_ar_disk_close.restype = None

    lib.fs_ar_disk_fixed_pread_topk.argtypes = [
        c_i, c_i64, c_vp, c_vp,
        c_i, c_i, c_i, c_i, c_i,
        c_i, c_i, c_i,
        c_vp, c_vp, c_vp,
    ]
    lib.fs_ar_disk_fixed_pread_topk.restype = None

    lib.fs_ar_disk_adaptive_pread_topk.argtypes = [
        c_i, c_i64, c_vp, c_vp, c_vp, c_vp, c_f, c_vp, c_vp, c_vp,
        c_f, c_i, c_i, c_i, c_i,
        c_i, c_i,
        c_i, c_i, c_i, c_i, c_i,
        c_vp, c_vp, c_vp, c_vp, c_vp,
    ]
    lib.fs_ar_disk_adaptive_pread_topk.restype = None

    lib.fs_ar_mmap_madvise_adaptive_topk.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_vp, c_f, c_vp, c_vp, c_vp,
        c_f, c_i, c_i, c_i, c_i, c_i,
        c_i, c_i, c_i, c_i, c_i, c_i,
        c_vp, c_vp, c_vp, c_vp,
    ]
    lib.fs_ar_mmap_madvise_adaptive_topk.restype = None
    return lib


def get_adaptive_rescore_lib(
    cpu_backend: CpuBackendMode = "auto",
    *,
    use_neon: bool = True,
) -> tuple[str, ctypes.CDLL | None]:
    """Return ``(resolved_backend, loaded_cdll_or_none)`` for adaptive ``z * sigma`` re-scoring."""
    isa_info = detect_cpu_isa()
    resolved = resolve_cpu_backend(cpu_backend, use_neon=use_neon, isa_info=isa_info)
    if resolved == "numpy":
        return "numpy", None

    candidates = [resolved] if resolved == "portable_cpp" else [resolved, "portable_cpp"]
    for cand in candidates:
        cached = _LIB_CACHE.get(cand)
        if cached is not None:
            return cand, cached
        with _LIB_LOCK:
            if cand in _LIB_CACHE:
                cached = _LIB_CACHE[cand]
                if cached is not None:
                    return cand, cached
                continue
        extra_flags = ["-ffp-contract=off"] if cand == "avx2" else None
        try:
            lib = _compile_shared_kernel(
                "vpack_adaptive_rescore",
                _ADAPTIVE_RESCORE_CPP_SOURCE,
                cand,
                isa_info=isa_info,
                extra_flags=extra_flags,
            )
            bound = _bind_adaptive_rescore_argtypes(lib) if lib is not None else None
        except (OSError, subprocess.SubprocessError):
            bound = None
        with _LIB_LOCK:
            _LIB_CACHE[cand] = bound
        if bound is not None:
            return cand, bound
    return "numpy", None


def validate_rescore_width_z(rescore_width_z: float | None) -> float | None:
    """Validate optional probabilistic ``z * sigma`` width parameter (``None`` disables adaptive stopping)."""
    if rescore_width_z is None:
        return None
    if isinstance(rescore_width_z, (bool, np.bool_)) or not isinstance(
        rescore_width_z, (int, float, np.floating, np.integer)
    ):
        raise ValueError(f"rescore_width_z must be a non-negative float or None, got {rescore_width_z!r}")
    val = float(rescore_width_z)
    if math.isnan(val) or val < 0.0:
        raise ValueError(f"rescore_width_z must be >= 0.0 (or None), got {rescore_width_z!r}")
    return val


def is_adaptive_rescore_eligible(
    *,
    regime: Literal["packed10", "grouped9", "maxsim_fp16", "dense_fp16", "disk_fp16"],
    codec: str = "pq4d_c16",
    batch_size: int,
    r_max: int,
    k: int,
    dim: int,
    force_adaptive: bool = False,
) -> bool:
    """Enforce Stage-0 ``fs-gwr8`` KILL scope guards for calibrated probabilistic ``z * sigma`` re-scoring.

    Returns ``True`` only when the request falls inside a verified winning regime (or when
    ``force_adaptive=True`` is explicitly requested for calibration/testing). Excluded regimes
    (``gw1b_fwht``/non-``pq4d_c16`` in-RAM, ``R <= 64``, ``D < 512`` MaxSim, ``B < 2`` on
    ``Packed10``, ``B < 8`` on ``Grouped9``, or ``R > R_max`` crossover bounds) return ``False``
    so callers cleanly fall back to exact fixed-``R`` reranking.
    """
    if r_max <= 0 or k <= 0 or batch_size <= 0:
        return False
    if force_adaptive:
        return r_max > k or regime == "disk_fp16"
    if regime == "disk_fp16":
        return r_max > k
    if codec != "pq4d_c16":
        return False
    if r_max < ADAPTIVE_MIN_R_INRAM or r_max <= k:
        return False
    if regime == "packed10":
        return batch_size >= ADAPTIVE_PACKED10_MIN_BATCH and r_max <= ADAPTIVE_PACKED10_MAX_R
    if regime == "grouped9":
        return batch_size >= ADAPTIVE_GROUPED9_MIN_BATCH and r_max <= ADAPTIVE_GROUPED9_MAX_R
    if regime == "maxsim_fp16":
        return dim >= ADAPTIVE_MAXSIM_MIN_DIM and r_max <= ADAPTIVE_MAXSIM_MAX_R
    # In-RAM dense FP16 was not promoted over fixed-R NEON; require force_adaptive=True or disk_fp16.
    return False


def compute_pq4d_sigma_u8(
    vectors: np.ndarray,
    codebook_f32: np.ndarray,
    codes_u32: np.ndarray,
    scale_bias_f16: np.ndarray | None = None,
    *,
    mu_f32: np.ndarray | None = None,
    r1_f32: np.ndarray | None = None,
    r2_f32: np.ndarray | None = None,
    fwht_seed: int = DEFAULT_FWHT_SEED,
    already_rotated: bool = False,
    normalize: bool = True,
    doc_offsets: np.ndarray | None = None,
    chunk_vecs: int = 4096,
) -> tuple[np.ndarray, float]:
    """Compute ``1 B/vec`` (or ``1 B/doc`` when ``doc_offsets`` is given) ceil-quantized ``sigma_u8``.

    Computes ``sigma_i = ||x_i - s_unb_i * d_hat_i||_2 / sqrt(D - 1)`` in bounded-RAM chunks
    (``< 0.08%`` index overhead) and conservatively ceil-quantizes into ``(sigma_u8, sigma_scale)``
    for calibrated probabilistic ``z * sigma`` early-exit rescoring (NOT deterministic worst-case).
    """
    arr = np.asarray(vectors)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D vectors [N, D], got shape {arr.shape}")
    n_vecs, dim = int(arr.shape[0]), validate_v3_dim(int(arr.shape[1]))
    offs: np.ndarray | None = None
    if doc_offsets is not None:
        offs = np.ascontiguousarray(doc_offsets, dtype=np.int32)
        if offs.ndim != 1 or offs.size < 1 or int(offs[0]) != 0 or int(offs[-1]) != n_vecs:
            raise ValueError(f"Invalid doc_offsets for N={n_vecs}: shape={offs.shape}")
    if n_vecs == 0:
        out_len = max(0, int(offs.size) - 1) if offs is not None else 0
        return np.zeros((out_len,), dtype=np.uint8), 0.0

    if already_rotated:
        sigma_f32 = compute_pq4d_residual_sigma(
            arr, codebook_f32, codes_u32, scale_bias_f16, chunk_vecs=chunk_vecs
        )
    else:
        if mu_f32 is None:
            raise ValueError("mu_f32 is required when already_rotated=False")
        mu = np.ascontiguousarray(mu_f32, dtype=np.float32)
        if mu.shape != (dim,):
            raise ValueError(f"mu_f32 must have shape ({dim},), got {mu.shape}")
        if r1_f32 is None or r2_f32 is None:
            r1, r2 = _cached_fwht_signs(dim, int(fwht_seed))
        else:
            r1 = np.ascontiguousarray(r1_f32, dtype=np.float32)
            r2 = np.ascontiguousarray(r2_f32, dtype=np.float32)
        sigma_f32 = np.empty((n_vecs,), dtype=np.float32)
        max_chunk = max(256, (16 << 20) // max(dim * 8, 1))
        step = max(256, min(n_vecs, int(chunk_vecs), max_chunk))
        for st in range(0, n_vecs, step):
            ed = min(st + step, n_vecs)
            blk = np.asarray(arr[st:ed], dtype=np.float32)
            if normalize:
                blk = l2_normalize_f32(blk)
            x_rot = fwht128x2(blk - mu[None, :], r1, r2)
            sb_chunk = scale_bias_f16[st:ed] if scale_bias_f16 is not None else None
            sigma_f32[st:ed] = compute_pq4d_residual_sigma(
                x_rot, codebook_f32, codes_u32[st:ed], sb_chunk, chunk_vecs=step
            )

    if offs is not None:
        n_docs = max(0, int(offs.size) - 1)
        doc_sigma = np.zeros((n_docs,), dtype=np.float32)
        lengths = offs[1:] - offs[:-1]
        non_empty = lengths > 0
        if bool(np.any(non_empty)):
            doc_sigma[non_empty] = np.maximum.reduceat(sigma_f32, offs[:-1][non_empty])
        return quantize_sigma_u8(doc_sigma)
    return quantize_sigma_u8(sigma_f32)


def _numpy_adaptive_topk_reference(
    cand_ids: np.ndarray,
    cand_est: np.ndarray,
    sigma_u8: np.ndarray | None,
    sigma_scale: float,
    sb_f16: np.ndarray | None,
    q_norm: np.ndarray,
    q_const: np.ndarray | None,
    *,
    n_docs: int,
    k: int,
    z: float,
    use_q_perp: bool,
    wave0: int,
    wave_step: int,
    skip_inside: bool,
    score_fn: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy reference implementation of wave-based calibrated probabilistic ``z * sigma`` early-exit."""
    q_n = int(cand_ids.shape[0])
    out_i = np.full((q_n, k), -1, dtype=np.int32)
    out_s = np.full((q_n, k), np.float32(-1e30), dtype=np.float32)
    out_ev = np.zeros((q_n,), dtype=np.int32)
    out_rs = np.zeros((q_n,), dtype=np.int32)
    w0_base = max(k, max(1, int(wave0)))
    ws = max(4, int(wave_step))
    z_f = float(z)
    sig_s = float(sigma_scale)
    sb_b = sb_f16[:, 1].astype(np.float32) if sb_f16 is not None else None

    for qi in range(q_n):
        c_row = cand_ids[qi]
        e_row = cand_est[qi]
        valid = (c_row >= 0) & (c_row < n_docs)
        v_ids = c_row[valid].astype(np.int32, copy=False)
        v_est = e_row[valid].astype(np.float32, copy=False)
        nv = int(v_ids.size)
        if nv == 0:
            continue
        qn = float(q_norm[qi])
        qc = float(q_const[qi]) if q_const is not None else 0.0
        q_sq = qn * qn
        qp_floor = 0.04 * q_sq

        ub = np.empty((nv,), dtype=np.float32)
        for i in range(nv):
            est = float(v_est[i])
            if sigma_u8 is None or not math.isfinite(est) or not math.isfinite(qn) or math.isinf(z_f):
                ub[i] = np.float32(np.inf)
                continue
            sig_u = float(sigma_u8[int(v_ids[i])])
            err = 0.0
            if sig_u > 0.0 and sig_s > 0.0 and z_f > 0.0:
                q_eff = qn
                if use_q_perp and sb_b is not None:
                    b_ex = float(sb_b[int(v_ids[i])])
                    if b_ex < 0.0:
                        x_n2 = max(-2.0 * b_ex, 1e-6)
                        t_hat = est - qc - b_ex
                        q_eff = math.sqrt(max(q_sq - (t_hat * t_hat) / x_n2, qp_floor))
                err = (z_f * sig_s * q_eff) * sig_u
            u = est + err
            ub[i] = np.float32(np.inf if math.isnan(u) else u)
        suffix_max = np.maximum.accumulate(ub[::-1])[::-1]

        best: list[tuple[float, int]] = []

        def _push_batch(b_ids: np.ndarray, b_sc: np.ndarray) -> None:
            for d_i, s_i in zip(b_ids.tolist(), b_sc.tolist(), strict=True):
                if math.isfinite(s_i):
                    best.append((float(s_i), int(d_i)))
            if len(best) > k:
                best.sort(key=lambda item: (-item[0], item[1]))
                del best[k:]
            elif len(best) == k:
                best.sort(key=lambda item: (-item[0], item[1]))

        w0 = min(nv, w0_base)
        _push_batch(v_ids[:w0], score_fn(qi, v_ids[:w0]))
        v_ids_list = v_ids.tolist()
        ub_list = ub.tolist()
        sm_list = suffix_max.tolist()
        evals = w0
        pos = w0
        while pos < nv:
            full = len(best) >= k
            tau = best[-1][0] if full else -1e30
            if full and sm_list[pos] < tau:
                break
            batch_list: list[int] = []
            while pos < nv and len(batch_list) < ws:
                if full and sm_list[pos] < tau:
                    break
                if (not skip_inside) or (not full) or ub_list[pos] >= tau:
                    batch_list.append(v_ids_list[pos])
                pos += 1
            if not batch_list:
                break
            b_arr = np.asarray(batch_list, dtype=np.int32)
            _push_batch(b_arr, score_fn(qi, b_arr))
            evals += len(batch_list)

        best.sort(key=lambda item: (-item[0], item[1]))
        eff = min(len(best), k)
        for i in range(eff):
            out_i[qi, i] = best[i][1]
            out_s[qi, i] = np.float32(best[i][0])
        out_ev[qi] = evals
        out_rs[qi] = pos
    return out_i, out_s, out_ev, out_rs


def _validate_sigma_scale(sigma_scale: float) -> float:
    if isinstance(sigma_scale, (bool, np.bool_)) or not isinstance(
        sigma_scale, (int, float, np.floating, np.integer)
    ):
        raise ValueError(f"sigma_scale must be a finite non-negative float, got {sigma_scale!r}")
    val = float(sigma_scale)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"sigma_scale must be finite and >= 0.0, got {sigma_scale!r}")
    return val


def _validate_query_aux_1d(arr: np.ndarray, q_n: int, name: str) -> np.ndarray:
    out = np.ascontiguousarray(arr, dtype=np.float32)
    if out.shape != (q_n,):
        raise ValueError(f"{name} must have shape ({q_n},), got {out.shape}")
    return out


def _validate_sb_opt(sb: np.ndarray | None, n_docs: int) -> np.ndarray | None:
    if sb is None:
        return None
    out = np.ascontiguousarray(sb, dtype=np.float16)
    if out.shape != (n_docs, 2):
        raise ValueError(f"scale_bias_f16 must have shape ({n_docs}, 2), got {out.shape}")
    return out


def _default_wave_params(batch_size: int, wave0: int | None, wave_step: int | None, *, maxsim: bool = False) -> tuple[int, int]:
    if maxsim:
        return (16 if wave0 is None else int(wave0)), (8 if wave_step is None else int(wave_step))
    w0 = (32 if batch_size == 1 else 16) if wave0 is None else int(wave0)
    ws = (64 if batch_size == 1 else 8) if wave_step is None else int(wave_step)
    return w0, ws


def adaptive_packed10_rerank_fast(
    queries: np.ndarray,
    cand_ids: np.ndarray,
    cand_est: np.ndarray,
    packed: Packed10,
    sigma_u8: np.ndarray | None,
    sigma_scale: float,
    *,
    q_norm: np.ndarray,
    q_const: np.ndarray | None = None,
    scale_bias_f16: np.ndarray | None = None,
    k: int = 10,
    z: float = DEFAULT_ADAPTIVE_RESCORE_Z,
    codec: str = "pq4d_c16",
    use_q_perp: bool = True,
    wave0: int | None = None,
    wave_step: int | None = None,
    skip_inside: bool = True,
    force_adaptive: bool = False,
    cpu_backend: CpuBackendMode = "auto",
    max_threads: int = 0,
    return_stats: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Calibrated probabilistic ``z * sigma`` adaptive ``Packed10`` Stage-2 reranker (``fs-gwr8`` Part A).

    Promoted for ``pq4d_c16`` + ``Packed10`` with ``64 < R_max <= 384`` and ``B >= 2`` (``z=3.25``).
    This is a calibrated probabilistic early-exit method (NOT a deterministic worst-case guarantee).
    When outside the promoted scope and ``force_adaptive=False``, cleanly falls back to exact fixed-``R``
    ``Packed10.topk``.
    """
    z_val = validate_rescore_width_z(z)
    assert z_val is not None
    q_f32 = np.ascontiguousarray(queries, dtype=np.float32)
    c_ids = np.ascontiguousarray(cand_ids, dtype=np.int32)
    c_est = np.ascontiguousarray(cand_est, dtype=np.float32)
    if q_f32.ndim != 2 or c_ids.ndim != 2 or c_est.shape != c_ids.shape or q_f32.shape[0] != c_ids.shape[0]:
        raise ValueError("queries [Q, D], cand_ids [Q, R], and cand_est [Q, R] must have matching shapes")
    q_n, dim = int(q_f32.shape[0]), int(q_f32.shape[1])
    r_max = int(c_ids.shape[1])
    n_docs = int(packed.high.shape[0])
    if dim != int(packed.high.shape[1]):
        raise ValueError(f"Query dim {dim} != Packed10 dim {packed.high.shape[1]}")
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")

    eligible = is_adaptive_rescore_eligible(
        regime="packed10",
        codec=codec,
        batch_size=q_n,
        r_max=r_max,
        k=k,
        dim=dim,
        force_adaptive=force_adaptive,
    )
    if not eligible or n_docs == 0 or q_n == 0 or r_max == 0:
        out_i, out_s = packed.topk(q_f32, c_ids, k, mx=None, backend=cpu_backend, max_threads=max_threads)
        if return_stats:
            ev = np.full((q_n,), min(r_max, n_docs), dtype=np.int32)
            return out_i, out_s, {"used_adaptive": False, "backend": str(cpu_backend), "evals": ev, "r_stop": ev.copy()}
        return out_i, out_s

    sig_scale_f = _validate_sigma_scale(sigma_scale)
    qn_f32 = _validate_query_aux_1d(q_norm, q_n, "q_norm")
    qc_f32 = _validate_query_aux_1d(q_const, q_n, "q_const") if q_const is not None else None
    sig_u8_c = np.ascontiguousarray(sigma_u8, dtype=np.uint8) if sigma_u8 is not None else None
    if sig_u8_c is not None and sig_u8_c.shape != (n_docs,):
        raise ValueError(f"sigma_u8 must have shape ({n_docs},), got {sig_u8_c.shape}")
    sb_c = _validate_sb_opt(scale_bias_f16, n_docs)
    w0, ws = _default_wave_params(q_n, wave0, wave_step, maxsim=False)

    backend, lib = get_adaptive_rescore_lib(cpu_backend=cpu_backend)
    if lib is not None:
        out_i = np.empty((q_n, k), dtype=np.int32)
        out_s = np.empty((q_n, k), dtype=np.float32)
        out_ev = np.empty((q_n,), dtype=np.int32)
        out_rs = np.empty((q_n,), dtype=np.int32)
        lib.fs_ar_adaptive_packed10_topk(
            q_f32.ctypes.data,
            c_ids.ctypes.data,
            c_est.ctypes.data,
            packed.high.ctypes.data,
            packed.low.ctypes.data,
            packed.scales.view(np.uint16).ctypes.data,
            sig_u8_c.ctypes.data if sig_u8_c is not None else 0,
            sig_scale_f,
            sb_c.view(np.uint16).ctypes.data if sb_c is not None else 0,
            qn_f32.ctypes.data,
            qc_f32.ctypes.data if qc_f32 is not None else 0,
            float(z_val),
            int(bool(use_q_perp)),
            int(w0),
            int(ws),
            int(bool(skip_inside)),
            q_n, r_max, dim, n_docs, int(k), int(max_threads),
            out_i.ctypes.data, out_s.ctypes.data, out_ev.ctypes.data, out_rs.ctypes.data,
        )
        if return_stats:
            return out_i, out_s, {"used_adaptive": True, "backend": backend, "evals": out_ev, "r_stop": out_rs}
        return out_i, out_s

    out_i, out_s, out_ev, out_rs = _numpy_adaptive_topk_reference(
        c_ids, c_est, sig_u8_c, sigma_scale, sb_c, qn_f32, qc_f32,
        n_docs=n_docs, k=k, z=z_val, use_q_perp=use_q_perp, wave0=w0, wave_step=ws, skip_inside=skip_inside,
        score_fn=lambda qi, ids: packed.fallback_dot(q_f32[qi], ids),
    )
    if return_stats:
        return out_i, out_s, {"used_adaptive": True, "backend": "numpy", "evals": out_ev, "r_stop": out_rs}
    return out_i, out_s


def adaptive_grouped9_rerank_fast(
    queries: np.ndarray,
    cand_ids: np.ndarray,
    cand_est: np.ndarray,
    grouped: Grouped9,
    sigma_u8: np.ndarray | None,
    sigma_scale: float,
    *,
    q_norm: np.ndarray,
    q_const: np.ndarray | None = None,
    scale_bias_f16: np.ndarray | None = None,
    k: int = 10,
    z: float = DEFAULT_ADAPTIVE_RESCORE_Z,
    codec: str = "pq4d_c16",
    use_q_perp: bool = True,
    wave0: int | None = None,
    wave_step: int | None = None,
    skip_inside: bool = True,
    force_adaptive: bool = False,
    cpu_backend: CpuBackendMode = "auto",
    max_threads: int = 0,
    return_stats: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Calibrated probabilistic ``z * sigma`` adaptive ``Grouped9`` Stage-2 reranker (``fs-gwr8`` Part A).

    Promoted for ``pq4d_c16`` + ``Grouped9`` (``filtered_fast``) with ``64 < R_max <= 256`` and
    ``B >= 8`` (``z=3.25``). This is a calibrated probabilistic early-exit method (NOT a deterministic
    worst-case guarantee). When outside the promoted scope and ``force_adaptive=False``, cleanly
    falls back to exact fixed-``R`` ``Grouped9.topk``.
    """
    z_val = validate_rescore_width_z(z)
    assert z_val is not None
    q_f32 = np.ascontiguousarray(queries, dtype=np.float32)
    c_ids = np.ascontiguousarray(cand_ids, dtype=np.int32)
    c_est = np.ascontiguousarray(cand_est, dtype=np.float32)
    if q_f32.ndim != 2 or c_ids.ndim != 2 or c_est.shape != c_ids.shape or q_f32.shape[0] != c_ids.shape[0]:
        raise ValueError("queries [Q, D], cand_ids [Q, R], and cand_est [Q, R] must have matching shapes")
    q_n, dim = int(q_f32.shape[0]), int(q_f32.shape[1])
    r_max = int(c_ids.shape[1])
    n_docs = int(grouped.high.shape[0])
    if dim != int(grouped.high.shape[1]):
        raise ValueError(f"Query dim {dim} != Grouped9 dim {grouped.high.shape[1]}")
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")

    eligible = is_adaptive_rescore_eligible(
        regime="grouped9",
        codec=codec,
        batch_size=q_n,
        r_max=r_max,
        k=k,
        dim=dim,
        force_adaptive=force_adaptive,
    )
    if not eligible or n_docs == 0 or q_n == 0 or r_max == 0:
        out_i, out_s = grouped.topk(q_f32, c_ids, k, mx=None, backend=cpu_backend, max_threads=max_threads)
        if return_stats:
            ev = np.full((q_n,), min(r_max, n_docs), dtype=np.int32)
            return out_i, out_s, {"used_adaptive": False, "backend": str(cpu_backend), "evals": ev, "r_stop": ev.copy()}
        return out_i, out_s

    sig_scale_f = _validate_sigma_scale(sigma_scale)
    qn_f32 = _validate_query_aux_1d(q_norm, q_n, "q_norm")
    qc_f32 = _validate_query_aux_1d(q_const, q_n, "q_const") if q_const is not None else None
    sig_u8_c = np.ascontiguousarray(sigma_u8, dtype=np.uint8) if sigma_u8 is not None else None
    if sig_u8_c is not None and sig_u8_c.shape != (n_docs,):
        raise ValueError(f"sigma_u8 must have shape ({n_docs},), got {sig_u8_c.shape}")
    sb_c = _validate_sb_opt(scale_bias_f16, n_docs)
    w0, ws = _default_wave_params(q_n, wave0, wave_step, maxsim=False)

    backend, lib = get_adaptive_rescore_lib(cpu_backend=cpu_backend)
    if lib is not None:
        out_i = np.empty((q_n, k), dtype=np.int32)
        out_s = np.empty((q_n, k), dtype=np.float32)
        out_ev = np.empty((q_n,), dtype=np.int32)
        out_rs = np.empty((q_n,), dtype=np.int32)
        lib.fs_ar_adaptive_grouped9_topk(
            q_f32.ctypes.data,
            c_ids.ctypes.data,
            c_est.ctypes.data,
            grouped.high.ctypes.data,
            grouped.low.ctypes.data,
            grouped.scales.view(np.uint16).ctypes.data,
            sig_u8_c.ctypes.data if sig_u8_c is not None else 0,
            sig_scale_f,
            sb_c.view(np.uint16).ctypes.data if sb_c is not None else 0,
            qn_f32.ctypes.data,
            qc_f32.ctypes.data if qc_f32 is not None else 0,
            float(z_val),
            int(bool(use_q_perp)),
            int(w0),
            int(ws),
            int(bool(skip_inside)),
            q_n, r_max, dim, n_docs, int(k), int(max_threads),
            out_i.ctypes.data, out_s.ctypes.data, out_ev.ctypes.data, out_rs.ctypes.data,
        )
        if return_stats:
            return out_i, out_s, {"used_adaptive": True, "backend": backend, "evals": out_ev, "r_stop": out_rs}
        return out_i, out_s

    out_i, out_s, out_ev, out_rs = _numpy_adaptive_topk_reference(
        c_ids, c_est, sig_u8_c, sigma_scale, sb_c, qn_f32, qc_f32,
        n_docs=n_docs, k=k, z=z_val, use_q_perp=use_q_perp, wave0=w0, wave_step=ws, skip_inside=skip_inside,
        score_fn=lambda qi, ids: grouped.fallback_dot(q_f32[qi], ids),
    )
    if return_stats:
        return out_i, out_s, {"used_adaptive": True, "backend": "numpy", "evals": out_ev, "r_stop": out_rs}
    return out_i, out_s


def adaptive_maxsim_fp16_rerank_fast(
    queries: np.ndarray,
    cand_ids: np.ndarray,
    cand_est: np.ndarray,
    rr_f16: np.ndarray,
    doc_offsets: np.ndarray,
    doc_sigma_u8: np.ndarray | None,
    sigma_scale: float,
    *,
    q_l2_scale: np.ndarray,
    k: int = 10,
    z: float = 2.5,
    codec: str = "pq4d_c16",
    wave0: int | None = None,
    wave_step: int | None = None,
    skip_inside: bool = True,
    force_adaptive: bool = False,
    cpu_backend: CpuBackendMode = "auto",
    max_threads: int = 0,
    return_stats: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Calibrated probabilistic ``z * sigma`` adaptive FP16 MaxSim reranker (``fs-gwr8`` Part A).

    Promoted for ``pq4d_c16`` + FP16 MaxSim with ``D >= 512``, ``64 < R_max <= 128``, across all
    ``B >= 1`` (using ``1 B/doc`` max-token ``doc_sigma_u8`` and AMX ``cblas_sgemm`` waves on macOS
    with portable SIMD/scalar fallback). This is a calibrated probabilistic early-exit method (NOT a
    deterministic worst-case guarantee). Excluded regimes (e.g. ``D < 512``, ``R <= 64``, non-PQ4D)
    cleanly fall back to exact fixed-``R`` ``fp16_maxsim_rerank_candidates_fast`` when
    ``force_adaptive=False``.
    """
    z_val = validate_rescore_width_z(z)
    assert z_val is not None
    q_f32 = np.ascontiguousarray(queries, dtype=np.float32)
    c_ids = np.ascontiguousarray(cand_ids, dtype=np.int32)
    c_est = np.ascontiguousarray(cand_est, dtype=np.float32)
    rr = np.ascontiguousarray(rr_f16, dtype=np.float16)
    offs = np.ascontiguousarray(doc_offsets, dtype=np.int32)
    if q_f32.ndim != 3 or c_ids.ndim != 2 or c_est.shape != c_ids.shape or q_f32.shape[0] != c_ids.shape[0]:
        raise ValueError("queries [N_q, Q_toks, D], cand_ids [N_q, R], and cand_est [N_q, R] must match")
    n_q, q_toks, dim = int(q_f32.shape[0]), int(q_f32.shape[1]), int(q_f32.shape[2])
    r_max = int(c_ids.shape[1])
    n_docs = max(0, int(offs.size) - 1)
    if rr.ndim != 2 or int(rr.shape[1]) != dim:
        raise ValueError(f"rr_f16 shape {rr.shape} incompatible with query dim {dim}")
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")

    eligible = is_adaptive_rescore_eligible(
        regime="maxsim_fp16",
        codec=codec,
        batch_size=n_q,
        r_max=r_max,
        k=k,
        dim=dim,
        force_adaptive=force_adaptive,
    )
    if not eligible or n_docs == 0 or n_q == 0 or r_max == 0:
        out_i = np.full((n_q, k), -1, dtype=np.int32)
        out_s = np.full((n_q, k), np.float32(-1e30), dtype=np.float32)
        if n_q > 0 and n_docs > 0 and r_max > 0:
            sc_all = fp16_maxsim_rerank_candidates_fast(
                q_f32, rr, offs, c_ids, cpu_backend=cpu_backend, max_threads=max_threads
            )
            out_i, out_s = sorted_topk(c_ids, sc_all, k, n_docs)
        if return_stats:
            ev = np.full((n_q,), min(r_max, n_docs), dtype=np.int32)
            return out_i, out_s, {"used_adaptive": False, "backend": str(cpu_backend), "evals": ev, "r_stop": ev.copy()}
        return out_i, out_s

    sig_scale_f = _validate_sigma_scale(sigma_scale)
    ql2_f32 = _validate_query_aux_1d(q_l2_scale, n_q, "q_l2_scale")
    sig_u8_c = np.ascontiguousarray(doc_sigma_u8, dtype=np.uint8) if doc_sigma_u8 is not None else None
    if sig_u8_c is not None and sig_u8_c.shape != (n_docs,):
        raise ValueError(f"doc_sigma_u8 must have shape ({n_docs},), got {sig_u8_c.shape}")
    w0, ws = _default_wave_params(n_q, wave0, wave_step, maxsim=True)

    backend, lib = get_adaptive_rescore_lib(cpu_backend=cpu_backend)
    if lib is not None:
        out_i = np.empty((n_q, k), dtype=np.int32)
        out_s = np.empty((n_q, k), dtype=np.float32)
        out_ev = np.empty((n_q,), dtype=np.int32)
        out_rs = np.empty((n_q,), dtype=np.int32)
        lib.fs_ar_adaptive_maxsim_fp16_topk(
            q_f32.ctypes.data,
            c_ids.ctypes.data,
            c_est.ctypes.data,
            rr.view(np.uint16).ctypes.data if rr.size else 0,
            offs.ctypes.data,
            sig_u8_c.ctypes.data if sig_u8_c is not None else 0,
            sig_scale_f,
            ql2_f32.ctypes.data,
            float(z_val),
            int(w0),
            int(ws),
            int(bool(skip_inside)),
            n_q, q_toks, r_max, dim, n_docs, int(k), int(max_threads),
            out_i.ctypes.data, out_s.ctypes.data, out_ev.ctypes.data, out_rs.ctypes.data,
        )
        if return_stats:
            return out_i, out_s, {"used_adaptive": True, "backend": backend, "evals": out_ev, "r_stop": out_rs}
        return out_i, out_s

    def _score_ms_np(qi: int, doc_ids: np.ndarray) -> np.ndarray:
        sc = np.empty((len(doc_ids),), dtype=np.float32)
        q_mat = q_f32[qi]
        for idx_i, d in enumerate(doc_ids.tolist()):
            j0, j1 = int(offs[d]), int(offs[d + 1])
            if j1 <= j0:
                sc[idx_i] = np.float32(-1e30)
            elif q_toks == 0:
                sc[idx_i] = np.float32(0.0)
            else:
                toks = rr[j0:j1].astype(np.float32)
                sims = q_mat @ toks.T
                sc[idx_i] = np.float32(np.sum(np.max(sims, axis=1), dtype=np.float32))
        return sc

    out_i, out_s, out_ev, out_rs = _numpy_adaptive_topk_reference(
        c_ids, c_est, sig_u8_c, sigma_scale, None, ql2_f32, None,
        n_docs=n_docs, k=k, z=z_val, use_q_perp=False, wave0=w0, wave_step=ws, skip_inside=skip_inside,
        score_fn=_score_ms_np,
    )
    if return_stats:
        return out_i, out_s, {"used_adaptive": True, "backend": "numpy", "evals": out_ev, "r_stop": out_rs}
    return out_i, out_s


def adaptive_dense_fp16_rerank_fast(
    queries: np.ndarray,
    cand_ids: np.ndarray,
    cand_est: np.ndarray,
    rr_f16: np.ndarray,
    sigma_u8: np.ndarray | None,
    sigma_scale: float,
    *,
    q_norm: np.ndarray,
    q_const: np.ndarray | None = None,
    scale_bias_f16: np.ndarray | None = None,
    k: int = 10,
    z: float = DEFAULT_ADAPTIVE_RESCORE_Z,
    codec: str = "pq4d_c16",
    use_q_perp: bool = True,
    use_madvise: bool = False,
    wave0: int | None = None,
    wave_step: int | None = None,
    skip_inside: bool = True,
    force_adaptive: bool = False,
    cpu_backend: CpuBackendMode = "auto",
    max_threads: int = 0,
    return_stats: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Calibrated probabilistic ``z * sigma`` adaptive dense FP16 reranker (cold-mmap ``MADV_WILLNEED`` or opt-in RAM).

    For cold-mmap stores (``use_madvise=True``), active across all ``B >= 1`` when ``R_max > k``
    using cross-query wave ``MADV_WILLNEED`` prefetch. For in-RAM FP16 (``use_madvise=False``),
    requires ``force_adaptive=True`` (otherwise falls back to exact fixed-``R``
    ``rerank_dense_fp16_candidates_fast``). This is a calibrated probabilistic early-exit method
    (NOT a deterministic worst-case guarantee).
    """
    z_val = validate_rescore_width_z(z)
    assert z_val is not None
    q_f32 = np.ascontiguousarray(queries, dtype=np.float32)
    c_ids = np.ascontiguousarray(cand_ids, dtype=np.int32)
    c_est = np.ascontiguousarray(cand_est, dtype=np.float32)
    rr = np.ascontiguousarray(rr_f16, dtype=np.float16)
    if q_f32.ndim != 2 or c_ids.ndim != 2 or c_est.shape != c_ids.shape or q_f32.shape[0] != c_ids.shape[0]:
        raise ValueError("queries [Q, D], cand_ids [Q, R], and cand_est [Q, R] must have matching shapes")
    q_n, dim = int(q_f32.shape[0]), int(q_f32.shape[1])
    r_max = int(c_ids.shape[1])
    n_docs = int(rr.shape[0])
    if rr.ndim != 2 or int(rr.shape[1]) != dim:
        raise ValueError(f"rr_f16 shape {rr.shape} incompatible with query dim {dim}")
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")

    regime: Literal["disk_fp16", "dense_fp16"] = "disk_fp16" if use_madvise else "dense_fp16"
    eligible = is_adaptive_rescore_eligible(
        regime=regime,
        codec=codec,
        batch_size=q_n,
        r_max=r_max,
        k=k,
        dim=dim,
        force_adaptive=force_adaptive,
    )
    if not eligible or n_docs == 0 or q_n == 0 or r_max == 0:
        out_i, out_s = rerank_dense_fp16_candidates_fast(
            q_f32, rr, c_ids, k=k, cpu_backend=cpu_backend, max_threads=max_threads
        )
        if return_stats:
            ev = np.full((q_n,), min(r_max, n_docs), dtype=np.int32)
            return out_i, out_s, {"used_adaptive": False, "backend": str(cpu_backend), "evals": ev, "r_stop": ev.copy()}
        return out_i, out_s

    sig_scale_f = _validate_sigma_scale(sigma_scale)
    qn_f32 = _validate_query_aux_1d(q_norm, q_n, "q_norm")
    qc_f32 = _validate_query_aux_1d(q_const, q_n, "q_const") if q_const is not None else None
    sig_u8_c = np.ascontiguousarray(sigma_u8, dtype=np.uint8) if sigma_u8 is not None else None
    if sig_u8_c is not None and sig_u8_c.shape != (n_docs,):
        raise ValueError(f"sigma_u8 must have shape ({n_docs},), got {sig_u8_c.shape}")
    sb_c = _validate_sb_opt(scale_bias_f16, n_docs)
    w0 = (24 if q_n == 1 else 16) if wave0 is None else int(wave0)
    ws = 16 if wave_step is None else int(wave_step)

    backend, lib = get_adaptive_rescore_lib(cpu_backend=cpu_backend)
    if lib is not None:
        out_i = np.empty((q_n, k), dtype=np.int32)
        out_s = np.empty((q_n, k), dtype=np.float32)
        out_ev = np.empty((q_n,), dtype=np.int32)
        out_rs = np.empty((q_n,), dtype=np.int32)
        if use_madvise:
            lib.fs_ar_mmap_madvise_adaptive_topk(
                rr.view(np.uint16).ctypes.data,
                q_f32.ctypes.data,
                c_ids.ctypes.data,
                c_est.ctypes.data,
                sig_u8_c.ctypes.data if sig_u8_c is not None else 0,
                sig_scale_f,
                sb_c.view(np.uint16).ctypes.data if sb_c is not None else 0,
                qn_f32.ctypes.data,
                qc_f32.ctypes.data if qc_f32 is not None else 0,
                float(z_val),
                int(bool(use_q_perp)),
                int(w0),
                int(ws),
                int(bool(skip_inside)),
                1,
                q_n, r_max, dim, n_docs, int(k), int(max_threads),
                out_i.ctypes.data, out_s.ctypes.data, out_ev.ctypes.data, out_rs.ctypes.data,
            )
        else:
            lib.fs_ar_adaptive_dense_fp16_topk(
                q_f32.ctypes.data,
                c_ids.ctypes.data,
                c_est.ctypes.data,
                rr.view(np.uint16).ctypes.data,
                sig_u8_c.ctypes.data if sig_u8_c is not None else 0,
                sig_scale_f,
                sb_c.view(np.uint16).ctypes.data if sb_c is not None else 0,
                qn_f32.ctypes.data,
                qc_f32.ctypes.data if qc_f32 is not None else 0,
                float(z_val),
                int(bool(use_q_perp)),
                int(w0),
                int(ws),
                int(bool(skip_inside)),
                q_n, r_max, dim, n_docs, int(k), int(max_threads),
                out_i.ctypes.data, out_s.ctypes.data, out_ev.ctypes.data, out_rs.ctypes.data,
            )
        if return_stats:
            return out_i, out_s, {"used_adaptive": True, "backend": backend, "evals": out_ev, "r_stop": out_rs}
        return out_i, out_s

    out_i, out_s, out_ev, out_rs = _numpy_adaptive_topk_reference(
        c_ids, c_est, sig_u8_c, sigma_scale, sb_c, qn_f32, qc_f32,
        n_docs=n_docs, k=k, z=z_val, use_q_perp=use_q_perp, wave0=w0, wave_step=ws, skip_inside=skip_inside,
        score_fn=lambda qi, ids: (rr[ids].astype(np.float32) @ q_f32[qi]).astype(np.float32),
    )
    if return_stats:
        return out_i, out_s, {"used_adaptive": True, "backend": "numpy", "evals": out_ev, "r_stop": out_rs}
    return out_i, out_s


def close_handles(*handles: Any) -> None:
    """Close ``handles`` in order, closing every one even when an earlier close raises.

    ``None`` and plain ``bytes`` are skipped, ``memoryview`` entries are released and anything else
    is ``.close()``d. Every handle must be idempotent to close and own its descriptor (file objects,
    ``mmap``s, readers), never a raw ``int`` fd: callers keep their references until this returns, so
    an interrupted teardown can simply be retried, and an abandoned one is reclaimed by GC.
    ``BufferError`` from a ``memoryview`` or ``mmap`` with a live external export is ignored: the
    export keeps that mapping valid and its private descriptor is freed when the export is dropped.
    Any other exception, including ``KeyboardInterrupt``, is re-raised after the remaining handles
    are closed (the first one wins). The mmap readers across ``fast_search`` share this helper; it
    lives in this low-level module because ``vpack`` and ``ivf`` already load it and the text/sparse
    readers can import it without a cycle.
    """
    first: BaseException | None = None
    for handle in handles:
        if handle is None or isinstance(handle, bytes):
            continue
        try:
            if isinstance(handle, memoryview):
                handle.release()
            else:
                handle.close()
        except BaseException as exc:  # noqa: BLE001 - re-raised below after the remaining closes
            if isinstance(exc, BufferError) and isinstance(handle, (memoryview, mmap.mmap)):
                continue
            if first is None:
                first = exc
    if first is not None:
        try:
            raise first
        finally:
            first = None  # break the frame <-> traceback cycle that would pin closed handles


class AdaptiveDiskRerankStore:
    """Uncached NVMe ``F_NOCACHE`` / cold-mmap ``rerank.f16`` store with cross-query pooled wave I/O.

    Promotes ``fs-gwr8`` Part B for disk-backed FP16 reranking across all batch widths
    (``B=1, 2, 4, 8, 16``). Uses a cross-query pooled NVMe I/O wave engine so active worker threads
    coalesce shared 4 KB pages across queries and immediately converge onto tail straggler queries
    once sibling queries finish early.

    Adaptive ``z * sigma`` stopping is a **calibrated probabilistic early-exit** heuristic (NOT a
    deterministic worst-case exactness guarantee); call ``rerank_fixed`` for exact fixed-``R`` disk
    reranking.
    """

    def __init__(
        self,
        path: Path | str,
        *,
        dim: int,
        num_vectors: int | None = None,
        data_offset: int = 0,
        mode: DiskRerankMode = "nocache_pread",
        cpu_backend: CpuBackendMode = "auto",
    ) -> None:
        if mode not in ("nocache_pread", "mmap_madvise"):
            raise ValueError(f"mode must be 'nocache_pread' or 'mmap_madvise', got {mode!r}")
        if int(dim) <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        if int(data_offset) < 0:
            raise ValueError(f"data_offset must be non-negative, got {data_offset}")

        raw_path = Path(path).expanduser()
        if raw_path.is_symlink():
            raise ValueError(f"Disk rerank store path must not be a symlink: {path}")
        resolved = raw_path.resolve(strict=True)
        st = resolved.stat()
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Disk rerank store path is not a regular file: {resolved}")

        row_bytes = int(dim) * 2
        avail = int(st.st_size) - int(data_offset)
        if avail < 0:
            raise ValueError(f"data_offset={data_offset} exceeds file size {st.st_size}")
        if num_vectors is None:
            if avail % row_bytes != 0:
                raise ValueError(
                    f"File payload size {avail} is not a multiple of row_bytes={row_bytes} (dim={dim})"
                )
            eff_n = avail // row_bytes
        else:
            eff_n = int(num_vectors)
            if eff_n < 0 or eff_n * row_bytes > avail:
                raise ValueError(
                    f"num_vectors={eff_n} requires {eff_n * row_bytes} bytes, only {avail} bytes available"
                )

        self.path: Path = resolved
        self.dim: int = int(dim)
        self.num_vectors: int = eff_n
        self.data_offset: int = int(data_offset)
        self.mode: DiskRerankMode = mode
        self.cpu_backend: CpuBackendMode = cpu_backend
        self.is_nocache: bool = False
        self._fd: int = -1  # borrowed from ``_fd_file`` for ``pread`` and the native wave engine
        self._fd_file: Any | None = None
        self._file: Any | None = None
        self._mm: mmap.mmap | None = None
        self._mm_view: np.ndarray | None = None
        self._closed: bool = False

        try:
            if mode == "nocache_pread":
                # Resolve the native backend before opening, then open directly into an owning
                # FileIO before applying native cache hints: builtin open() assigns FileIO.fd
                # inside C with no Python window between open(2) and ownership transfer, so any
                # interrupt at c_call/c_return leaves 0 leaked fds.
                _, lib = get_adaptive_rescore_lib(cpu_backend=cpu_backend)
                self._fd_file = open(resolved, "rb", buffering=0)
                self._fd = self._fd_file.fileno()
                if lib is not None and int(lib.fs_ar_disk_configure_nocache(self._fd)) == 0:
                    self.is_nocache = os.uname().sysname == "Darwin"
                else:
                    self.is_nocache = False
            else:
                self._file = resolved.open("rb")
                if eff_n > 0:
                    self._mm = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
                    madv = getattr(mmap, "MADV_RANDOM", None)
                    if madv is not None and hasattr(self._mm, "madvise"):
                        with contextlib.suppress(OSError, ValueError):
                            self._mm.madvise(madv)
                    self._mm_view = np.frombuffer(
                        self._mm,
                        dtype=np.float16,
                        count=eff_n * self.dim,
                        offset=self.data_offset,
                    ).reshape(eff_n, self.dim)
                else:
                    self._mm_view = np.empty((0, self.dim), dtype=np.float16)
        except BaseException:
            self.close()
            raise

    @classmethod
    def write_fp16(
        cls,
        path: Path | str,
        vectors: np.ndarray,
        *,
        normalize: bool = False,
        nocache: bool = True,
        chunk_rows: int = 16384,
    ) -> tuple[Path, int, int]:
        """Atomically write a raw FP16 ``[N, D]`` rerank file (using ``F_NOCACHE`` on macOS when requested)."""
        arr = np.asarray(vectors)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D array [N, D], got shape {arr.shape}")
        n_vecs, dim = int(arr.shape[0]), int(arr.shape[1])
        target = Path(path).expanduser().resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
        tmp_path = Path(tmp_name)
        try:
            if nocache:
                try:
                    import fcntl

                    f_nocache = getattr(fcntl, "F_NOCACHE", None)
                    if f_nocache is not None:
                        fcntl.fcntl(tmp_fd, f_nocache, 1)
                except (ImportError, OSError):
                    pass
            step = max(256, int(chunk_rows))
            for st in range(0, n_vecs, step):
                ed = min(st + step, n_vecs)
                blk = np.asarray(arr[st:ed], dtype=np.float32) if normalize else arr[st:ed]
                if normalize:
                    blk = l2_normalize_f32(blk)
                payload = np.ascontiguousarray(blk, dtype=np.float16).tobytes()
                mv = memoryview(payload)
                written = 0
                while written < len(payload):
                    n_wr = os.write(tmp_fd, mv[written:])
                    if n_wr <= 0:
                        raise OSError(f"Short write to {tmp_path}")
                    written += n_wr
            os.fsync(tmp_fd)
            os.close(tmp_fd)
            tmp_fd = -1
            os.replace(tmp_path, target)
            return target, n_vecs, dim
        except BaseException:
            if tmp_fd >= 0:
                with contextlib.suppress(OSError):
                    os.close(tmp_fd)
            tmp_path.unlink(missing_ok=True)
            raise

    def close(self) -> None:
        """Close the store; idempotent, and safe to retry after an interrupted close."""
        self._closed = True  # refuse reads first; the handles stay owned until they are closed
        self._fd = -1
        self._mm_view = None
        close_handles(
            getattr(self, "_mm", None),
            getattr(self, "_file", None),
            getattr(self, "_fd_file", None),
        )
        self._mm = self._file = self._fd_file = None

    def __enter__(self) -> AdaptiveDiskRerankStore:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()

    def _ensure_open(self) -> None:
        if self._closed:
            raise ValueError("AdaptiveDiskRerankStore is closed")

    def _read_rows_python(self, ids: np.ndarray) -> np.ndarray:
        row_bytes = self.dim * 2
        out = np.empty((len(ids), self.dim), dtype=np.float16)
        for i, doc_id in enumerate(ids.tolist()):
            off = self.data_offset + int(doc_id) * row_bytes
            raw = os.pread(self._fd, row_bytes, off)
            if len(raw) < row_bytes:
                out[i] = np.float16(0.0)
            else:
                out[i] = np.frombuffer(raw, dtype=np.float16, count=self.dim)
        return out

    def rerank_fixed(
        self,
        queries: np.ndarray,
        cand_ids: np.ndarray,
        *,
        k: int = 10,
        batch_chunk: int = 32,
        sort_offsets: bool = True,
        max_threads: int = 0,
        cpu_backend: CpuBackendMode | None = None,
        return_stats: bool = False,
    ) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Exact fixed-``R`` disk FP16 reranker using cross-query pooled NVMe ``pread`` or mmap."""
        self._ensure_open()
        q_f32 = np.ascontiguousarray(queries, dtype=np.float32)
        c_ids = np.ascontiguousarray(cand_ids, dtype=np.int32)
        if q_f32.ndim != 2 or c_ids.ndim != 2 or q_f32.shape[0] != c_ids.shape[0] or int(q_f32.shape[1]) != self.dim:
            raise ValueError(f"Expected queries [Q, {self.dim}] and cand_ids [Q, R]")
        if k <= 0:
            raise ValueError(f"k must be positive, got {k}")
        q_n, r_max = int(c_ids.shape[0]), int(c_ids.shape[1])
        eff_backend = self.cpu_backend if cpu_backend is None else cpu_backend
        if self.num_vectors == 0 or q_n == 0 or r_max == 0:
            out_i = np.full((q_n, k), -1, dtype=np.int32)
            out_s = np.full((q_n, k), np.float32(-1e30), dtype=np.float32)
            if return_stats:
                return out_i, out_s, {
                    "used_adaptive": False,
                    "backend": str(eff_backend),
                    "preads": np.zeros((q_n,), dtype=np.int32),
                }
            return out_i, out_s

        if self.mode == "mmap_madvise":
            assert self._mm_view is not None
            out_i, out_s = rerank_dense_fp16_candidates_fast(
                q_f32, self._mm_view, c_ids, k=k, cpu_backend=eff_backend, max_threads=max_threads
            )
            if return_stats:
                return out_i, out_s, {
                    "used_adaptive": False,
                    "backend": str(eff_backend),
                    "preads": np.zeros((q_n,), dtype=np.int32),
                }
            return out_i, out_s

        backend, lib = get_adaptive_rescore_lib(cpu_backend=eff_backend)
        if lib is not None:
            out_i = np.empty((q_n, k), dtype=np.int32)
            out_s = np.empty((q_n, k), dtype=np.float32)
            out_p = np.empty((q_n,), dtype=np.int32)
            lib.fs_ar_disk_fixed_pread_topk(
                int(self._fd),
                int(self.data_offset),
                q_f32.ctypes.data,
                c_ids.ctypes.data,
                q_n, r_max, self.dim, self.num_vectors, int(k),
                int(batch_chunk), int(max_threads), int(bool(sort_offsets)),
                out_i.ctypes.data, out_s.ctypes.data, out_p.ctypes.data,
            )
            if return_stats:
                return out_i, out_s, {"used_adaptive": False, "backend": backend, "preads": out_p}
            return out_i, out_s

        # Pure-Python pread fallback
        scores = np.full((q_n, r_max), -np.inf, dtype=np.float32)
        preads = np.zeros((q_n,), dtype=np.int32)
        for qi in range(q_n):
            valid = (c_ids[qi] >= 0) & (c_ids[qi] < self.num_vectors)
            v_ids = c_ids[qi, valid]
            if v_ids.size > 0:
                rows = self._read_rows_python(v_ids).astype(np.float32)
                scores[qi, valid] = rows @ q_f32[qi]
                preads[qi] = int(v_ids.size)
        out_i, out_s = sorted_topk(c_ids, scores, k, self.num_vectors)
        if return_stats:
            return out_i, out_s, {"used_adaptive": False, "backend": "numpy", "preads": preads}
        return out_i, out_s

    def rerank_adaptive(
        self,
        queries: np.ndarray,
        cand_ids: np.ndarray,
        cand_est: np.ndarray,
        sigma_u8: np.ndarray | None,
        sigma_scale: float,
        *,
        q_norm: np.ndarray,
        q_const: np.ndarray | None = None,
        scale_bias_f16: np.ndarray | None = None,
        k: int = 10,
        z: float = DEFAULT_ADAPTIVE_RESCORE_Z,
        use_q_perp: bool = True,
        wave0: int | None = None,
        wave_step: int = 16,
        skip_inside: bool = True,
        sort_offsets: bool = True,
        max_threads: int = 0,
        cpu_backend: CpuBackendMode | None = None,
        return_stats: bool = False,
    ) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Calibrated probabilistic ``z * sigma`` adaptive disk FP16 reranker with cross-query pooled NVMe I/O.

        Note (Kill-List #30): adaptive ``z * sigma`` early-exit is calibrated probabilistic stopping,
        NOT a deterministic worst-case exactness guarantee.
        """
        self._ensure_open()
        z_val = validate_rescore_width_z(z)
        assert z_val is not None
        q_f32 = np.ascontiguousarray(queries, dtype=np.float32)
        c_ids = np.ascontiguousarray(cand_ids, dtype=np.int32)
        c_est = np.ascontiguousarray(cand_est, dtype=np.float32)
        if (
            q_f32.ndim != 2
            or c_ids.ndim != 2
            or c_est.shape != c_ids.shape
            or q_f32.shape[0] != c_ids.shape[0]
            or int(q_f32.shape[1]) != self.dim
        ):
            raise ValueError(f"Expected queries [Q, {self.dim}], cand_ids [Q, R], cand_est [Q, R]")
        if k <= 0:
            raise ValueError(f"k must be positive, got {k}")
        q_n, r_max = int(c_ids.shape[0]), int(c_ids.shape[1])
        eff_backend = self.cpu_backend if cpu_backend is None else cpu_backend
        if self.num_vectors == 0 or q_n == 0 or r_max == 0:
            out_i = np.full((q_n, k), -1, dtype=np.int32)
            out_s = np.full((q_n, k), np.float32(-1e30), dtype=np.float32)
            if return_stats:
                z0 = np.zeros((q_n,), dtype=np.int32)
                return out_i, out_s, {
                    "used_adaptive": False,
                    "backend": str(eff_backend),
                    "evals": z0,
                    "r_stop": z0.copy(),
                    "preads": z0.copy(),
                }
            return out_i, out_s

        if self.mode == "mmap_madvise":
            assert self._mm_view is not None
            return adaptive_dense_fp16_rerank_fast(
                q_f32, c_ids, c_est, self._mm_view, sigma_u8, sigma_scale,
                q_norm=q_norm, q_const=q_const, scale_bias_f16=scale_bias_f16,
                k=k, z=z_val, use_q_perp=use_q_perp, use_madvise=True,
                wave0=wave0, wave_step=wave_step, skip_inside=skip_inside,
                force_adaptive=True, cpu_backend=eff_backend, max_threads=max_threads,
                return_stats=return_stats,
            )

        sig_scale_f = _validate_sigma_scale(sigma_scale)
        qn_f32 = _validate_query_aux_1d(q_norm, q_n, "q_norm")
        qc_f32 = _validate_query_aux_1d(q_const, q_n, "q_const") if q_const is not None else None
        sig_u8_c = np.ascontiguousarray(sigma_u8, dtype=np.uint8) if sigma_u8 is not None else None
        if sig_u8_c is not None and sig_u8_c.shape != (self.num_vectors,):
            raise ValueError(f"sigma_u8 must have shape ({self.num_vectors},), got {sig_u8_c.shape}")
        sb_c = _validate_sb_opt(scale_bias_f16, self.num_vectors)
        w0 = (24 if q_n == 1 else 16) if wave0 is None else int(wave0)
        ws = max(4, int(wave_step))

        backend, lib = get_adaptive_rescore_lib(cpu_backend=eff_backend)
        if lib is not None:
            out_i = np.empty((q_n, k), dtype=np.int32)
            out_s = np.empty((q_n, k), dtype=np.float32)
            out_ev = np.empty((q_n,), dtype=np.int32)
            out_rs = np.empty((q_n,), dtype=np.int32)
            out_pr = np.empty((q_n,), dtype=np.int32)
            lib.fs_ar_disk_adaptive_pread_topk(
                int(self._fd),
                int(self.data_offset),
                q_f32.ctypes.data,
                c_ids.ctypes.data,
                c_est.ctypes.data,
                sig_u8_c.ctypes.data if sig_u8_c is not None else 0,
                sig_scale_f,
                sb_c.view(np.uint16).ctypes.data if sb_c is not None else 0,
                qn_f32.ctypes.data,
                qc_f32.ctypes.data if qc_f32 is not None else 0,
                float(z_val),
                int(bool(use_q_perp)),
                int(w0),
                int(ws),
                int(bool(skip_inside)),
                int(max_threads),
                int(bool(sort_offsets)),
                q_n, r_max, self.dim, self.num_vectors, int(k),
                out_i.ctypes.data, out_s.ctypes.data, out_ev.ctypes.data, out_rs.ctypes.data, out_pr.ctypes.data,
            )
            if return_stats:
                return out_i, out_s, {
                    "used_adaptive": True,
                    "backend": backend,
                    "evals": out_ev,
                    "r_stop": out_rs,
                    "preads": out_pr,
                }
            return out_i, out_s

        out_i, out_s, out_ev, out_rs = _numpy_adaptive_topk_reference(
            c_ids, c_est, sig_u8_c, sigma_scale, sb_c, qn_f32, qc_f32,
            n_docs=self.num_vectors, k=k, z=z_val, use_q_perp=use_q_perp, wave0=w0, wave_step=ws, skip_inside=skip_inside,
            score_fn=lambda qi, ids: (self._read_rows_python(ids).astype(np.float32) @ q_f32[qi]).astype(np.float32),
        )
        if return_stats:
            return out_i, out_s, {
                "used_adaptive": True,
                "backend": "numpy",
                "evals": out_ev,
                "r_stop": out_rs,
                "preads": out_ev.copy(),
            }
        return out_i, out_s


def adaptive_disk_fp16_rerank_fast(
    store_or_path: AdaptiveDiskRerankStore | Path | str | np.ndarray,
    queries: np.ndarray,
    cand_ids: np.ndarray,
    cand_est: np.ndarray,
    sigma_u8: np.ndarray | None,
    sigma_scale: float,
    *,
    q_norm: np.ndarray,
    q_const: np.ndarray | None = None,
    scale_bias_f16: np.ndarray | None = None,
    k: int = 10,
    z: float = DEFAULT_ADAPTIVE_RESCORE_Z,
    data_offset: int = 0,
    num_vectors: int | None = None,
    mode: DiskRerankMode = "nocache_pread",
    use_q_perp: bool = True,
    wave0: int | None = None,
    wave_step: int = 16,
    skip_inside: bool = True,
    sort_offsets: bool = True,
    max_threads: int = 0,
    cpu_backend: CpuBackendMode = "auto",
    return_stats: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Run calibrated probabilistic ``z * sigma`` adaptive FP16 reranking on disk or cold mmap (``fs-gwr8`` Part B).

    Accepts an open ``AdaptiveDiskRerankStore``, a file ``Path | str`` to a raw FP16 rerank file
    (opened transiently with ``mode='nocache_pread'`` or ``'mmap_madvise'``), or a cold mmap-backed
    ``np.ndarray`` (routed through ``MADV_WILLNEED`` wave prefetch).

    Note (Kill-List #30): adaptive ``z * sigma`` early-exit is calibrated probabilistic stopping,
    NOT a deterministic worst-case exactness guarantee.
    """
    if isinstance(store_or_path, AdaptiveDiskRerankStore):
        return store_or_path.rerank_adaptive(
            queries, cand_ids, cand_est, sigma_u8, sigma_scale,
            q_norm=q_norm, q_const=q_const, scale_bias_f16=scale_bias_f16,
            k=k, z=z, use_q_perp=use_q_perp, wave0=wave0, wave_step=wave_step,
            skip_inside=skip_inside, sort_offsets=sort_offsets,
            max_threads=max_threads, cpu_backend=cpu_backend, return_stats=return_stats,
        )
    if isinstance(store_or_path, np.ndarray):
        return adaptive_dense_fp16_rerank_fast(
            queries, cand_ids, cand_est, store_or_path, sigma_u8, sigma_scale,
            q_norm=q_norm, q_const=q_const, scale_bias_f16=scale_bias_f16,
            k=k, z=z, use_q_perp=use_q_perp, use_madvise=True,
            wave0=wave0, wave_step=wave_step, skip_inside=skip_inside,
            force_adaptive=True, cpu_backend=cpu_backend, max_threads=max_threads,
            return_stats=return_stats,
        )
    q_arr = np.asarray(queries, dtype=np.float32)
    if q_arr.ndim != 2:
        raise ValueError(f"Expected 2D queries [Q, D], got shape {q_arr.shape}")
    with AdaptiveDiskRerankStore(
        store_or_path,
        dim=int(q_arr.shape[1]),
        num_vectors=num_vectors,
        data_offset=data_offset,
        mode=mode,
        cpu_backend=cpu_backend,
    ) as store:
        return store.rerank_adaptive(
            q_arr, cand_ids, cand_est, sigma_u8, sigma_scale,
            q_norm=q_norm, q_const=q_const, scale_bias_f16=scale_bias_f16,
            k=k, z=z, use_q_perp=use_q_perp, wave0=wave0, wave_step=wave_step,
            skip_inside=skip_inside, sort_offsets=sort_offsets,
            max_threads=max_threads, cpu_backend=cpu_backend, return_stats=return_stats,
        )


__all__ = [
    "ADAPTIVE_DISK_DEFAULT_R_MAX",
    "ADAPTIVE_GROUPED9_MAX_R",
    "ADAPTIVE_GROUPED9_MIN_BATCH",
    "ADAPTIVE_MAXSIM_MAX_R",
    "ADAPTIVE_MAXSIM_MIN_DIM",
    "ADAPTIVE_MIN_R_INRAM",
    "ADAPTIVE_PACKED10_MAX_R",
    "ADAPTIVE_PACKED10_MIN_BATCH",
    "DEFAULT_ADAPTIVE_RESCORE_Z",
    "AdaptiveDiskRerankStore",
    "DiskRerankMode",
    "adaptive_dense_fp16_rerank_fast",
    "adaptive_disk_fp16_rerank_fast",
    "adaptive_grouped9_rerank_fast",
    "adaptive_maxsim_fp16_rerank_fast",
    "adaptive_packed10_rerank_fast",
    "close_handles",
    "compute_pq4d_sigma_u8",
    "get_adaptive_rescore_lib",
    "is_adaptive_rescore_eligible",
    "quantize_sigma_u8",
    "validate_rescore_width_z",
]
