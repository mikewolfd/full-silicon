"""Zero-PyTorch, zero-MLX C++17 / Apple Accelerate CPU runtime for SPARSEUP-v2 (ModernBERT SPLADE).

Supports:
  - FP32 prepacked Accelerate AMX execution (high-speed exact CPU profile, ~10-14 ms/query).
  - Live tile-unpacked Conway-Sloane E8-3b (62.3 MB), E8-hetero (52.7 MB), and E8-2b wc1_c (43.6 MB)
    execution with per-tensor bit widths, zero full-weight materialization, fused tiled decoder
    sparse tail (zero `[L, 50370]` logit allocation), and `< 120 MB` total process RSS.
  - Thread-safe per-handle workspace (zero global mutable scratch).
  - Portable C++17 fallback on non-Apple platforms (Linux x86_64/ARM64 CI).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import threading
import uuid
from typing import Any, Literal, Mapping, Sequence

import numpy as np
from safetensors import safe_open
from tokenizers import Tokenizer

from fast_search.backends.cpu import (
    _compiler_fingerprint,
    _default_cache_dir,
    _find_cxx_compiler,
    detect_cpu_isa,
)

# Per-tensor storage kind codes shared with C++ runtime
MAT_FP32: int = 0
MAT_FP16: int = 1
MAT_E8_2B_WC1C: int = 2
MAT_E8_3B: int = 3

SparseUpServingMode = Literal["latency", "concurrent"]
DEFAULT_SPARSEUP_CPU_SERVING_MODE: SparseUpServingMode = "latency"


def default_sparseup_cpu_threads(
    serving_mode: SparseUpServingMode = DEFAULT_SPARSEUP_CPU_SERVING_MODE,
    *,
    cpu_count: int | None = None,
    system: str | None = None,
) -> int:
    """Choose the empirically optimal CPU thread count for SPARSEUP-v2.

    - ``"concurrent"``: ``1`` OpenMP thread per request so multiple HTTP/batch workers share
      one read-only engine instance with linear core scaling and zero barrier contention.
    - ``"latency"`` (default): ``4`` threads on 8+ vCPU Linux VMs (leaving half the vCPUs free
      for hypervisor & sibling services, avoiding spin-starvation p95 spikes) and ``min(4, cpus)``
      on macOS Apple Silicon / smaller hosts.
    """
    if serving_mode not in ("latency", "concurrent"):
        raise ValueError(f"Unsupported serving_mode={serving_mode!r}; expected 'latency' or 'concurrent'")
    if serving_mode == "concurrent":
        return 1
    cpus = max(1, int(cpu_count if cpu_count is not None else (os.cpu_count() or 4)))
    eff_sys = system or platform.system()
    if eff_sys == "Linux":
        return max(1, min(4, cpus // 2 if cpus >= 4 else cpus))
    return max(1, min(4, cpus))


def resolve_sparseup_weights_path(
    model_dir: str | Path,
    weights_path: str | Path | None = None,
    *,
    profile: str = "e8_3b",
) -> Path:
    """Resolve checkpoint path, preferring a packed ``e8_3b`` file in ``model_dir`` when present."""
    if weights_path is not None:
        return Path(weights_path)
    base = Path(model_dir)
    for name in (
        f"sparseup_{profile}.safetensors",
        f"sparseup_{profile}_ldlq.safetensors",
        "model.safetensors",
    ):
        cand = base / name
        if cand.exists():
            return cand
    return base / "model.safetensors"

_SPARSEUP_CPU_CPP = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <thread>
#include <vector>

#if defined(__APPLE__) && !defined(SPARSEUP_DISABLE_ACCELERATE)
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#define SPARSEUP_HAVE_ACCELERATE 1
#else
#define SPARSEUP_HAVE_ACCELERATE 0
#endif
#if defined(SPARSEUP_USE_OPENBLAS)
#include <cblas.h>
extern "C" void openblas_set_num_threads(int num_threads);
#define SPARSEUP_HAVE_OPENBLAS 1
#else
#define SPARSEUP_HAVE_OPENBLAS 0
#endif
#if defined(_OPENMP)
#include <omp.h>
#endif
#if defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace {

static inline float fp16_to_f32(uint16_t h) {
#if defined(__APPLE__) && defined(__aarch64__)
    __fp16 v;
    std::memcpy(&v, &h, sizeof(v));
    return static_cast<float>(v);
#elif (defined(__x86_64__) || defined(_M_X64)) && defined(__F16C__)
    return _cvtsh_ss(h);
#else
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
#endif
}

static inline float simd_dot_f32(const float* a, const float* b, int K) {
    int k = 0;
#if defined(__AVX512F__)
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    for (; k + 32 <= K; k += 32) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + k), _mm512_loadu_ps(b + k), acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + k + 16), _mm512_loadu_ps(b + k + 16), acc1);
    }
    acc0 = _mm512_add_ps(acc0, acc1);
    for (; k + 16 <= K; k += 16) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + k), _mm512_loadu_ps(b + k), acc0);
    }
    float sum = _mm512_reduce_add_ps(acc0);
#elif defined(__AVX2__) && defined(__FMA__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (; k + 16 <= K; k += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k), _mm256_loadu_ps(b + k), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k + 8), _mm256_loadu_ps(b + k + 8), acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    for (; k + 8 <= K; k += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k), _mm256_loadu_ps(b + k), acc0);
    }
    __m128 hi = _mm256_extractf128_ps(acc0, 1);
    __m128 lo = _mm256_castps256_ps128(acc0);
    __m128 s4 = _mm_add_ps(lo, hi);
    __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    float sum = _mm_cvtss_f32(s1);
#elif defined(__aarch64__)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (; k + 8 <= K; k += 8) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + k), vld1q_f32(b + k));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + k + 4), vld1q_f32(b + k + 4));
    }
    acc0 = vaddq_f32(acc0, acc1);
    for (; k + 4 <= K; k += 4) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + k), vld1q_f32(b + k));
    }
    float sum = vaddvq_f32(acc0);
#else
    float sum = 0.0f;
#endif
    for (; k < K; ++k) sum += a[k] * b[k];
    return sum;
}

static inline void sgemm_nt_single_thread(int M, int N, int K, const float* A, int lda, const float* B, int ldb, float* C, int ldc) {
#if SPARSEUP_HAVE_ACCELERATE || SPARSEUP_HAVE_OPENBLAS
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, M, N, K, 1.0f, A, lda, B, ldb, 0.0f, C, ldc);
#else
    // 4-row M-blocked SIMD FMA: reuses each weight row B[j] across 4 query tokens in registers!
    int i = 0;
    for (; i + 4 <= M; i += 4) {
        const float* a0 = A + static_cast<size_t>(i + 0) * lda;
        const float* a1 = A + static_cast<size_t>(i + 1) * lda;
        const float* a2 = A + static_cast<size_t>(i + 2) * lda;
        const float* a3 = A + static_cast<size_t>(i + 3) * lda;
        float* c0 = C + static_cast<size_t>(i + 0) * ldc;
        float* c1 = C + static_cast<size_t>(i + 1) * ldc;
        float* c2 = C + static_cast<size_t>(i + 2) * ldc;
        float* c3 = C + static_cast<size_t>(i + 3) * ldc;
        for (int j = 0; j < N; ++j) {
            const float* bj = B + static_cast<size_t>(j) * ldb;
            int k = 0;
#if defined(__AVX512F__)
            __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
            __m512 s2 = _mm512_setzero_ps(), s3 = _mm512_setzero_ps();
            for (; k + 16 <= K; k += 16) {
                __m512 vb = _mm512_loadu_ps(bj + k);
                s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a0 + k), vb, s0);
                s1 = _mm512_fmadd_ps(_mm512_loadu_ps(a1 + k), vb, s1);
                s2 = _mm512_fmadd_ps(_mm512_loadu_ps(a2 + k), vb, s2);
                s3 = _mm512_fmadd_ps(_mm512_loadu_ps(a3 + k), vb, s3);
            }
            float r0 = _mm512_reduce_add_ps(s0), r1 = _mm512_reduce_add_ps(s1);
            float r2 = _mm512_reduce_add_ps(s2), r3 = _mm512_reduce_add_ps(s3);
#elif defined(__AVX2__) && defined(__FMA__)
            __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
            __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
            for (; k + 8 <= K; k += 8) {
                __m256 vb = _mm256_loadu_ps(bj + k);
                s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a0 + k), vb, s0);
                s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a1 + k), vb, s1);
                s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a2 + k), vb, s2);
                s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a3 + k), vb, s3);
            }
            auto hsum256 = [](__m256 v) -> float {
                __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
                __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
                return _mm_cvtss_f32(_mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1)));
            };
            float r0 = hsum256(s0), r1 = hsum256(s1), r2 = hsum256(s2), r3 = hsum256(s3);
#elif defined(__aarch64__)
            float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
            float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
            for (; k + 4 <= K; k += 4) {
                float32x4_t vb = vld1q_f32(bj + k);
                s0 = vfmaq_f32(s0, vld1q_f32(a0 + k), vb);
                s1 = vfmaq_f32(s1, vld1q_f32(a1 + k), vb);
                s2 = vfmaq_f32(s2, vld1q_f32(a2 + k), vb);
                s3 = vfmaq_f32(s3, vld1q_f32(a3 + k), vb);
            }
            float r0 = vaddvq_f32(s0), r1 = vaddvq_f32(s1), r2 = vaddvq_f32(s2), r3 = vaddvq_f32(s3);
#else
            float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
#endif
            for (; k < K; ++k) {
                float bv = bj[k];
                r0 += a0[k] * bv; r1 += a1[k] * bv; r2 += a2[k] * bv; r3 += a3[k] * bv;
            }
            c0[j] = r0; c1[j] = r1; c2[j] = r2; c3[j] = r3;
        }
    }
    for (; i < M; ++i) {
        const float* ai = A + static_cast<size_t>(i) * lda;
        float* ci = C + static_cast<size_t>(i) * ldc;
        for (int j = 0; j < N; ++j) ci[j] = simd_dot_f32(ai, B + static_cast<size_t>(j) * ldb, K);
    }
#endif
}

static inline void sgemm_nt(int M, int N, int K, const float* A, int lda, const float* B, int ldb, float* C, int ldc, int num_threads = 1) {
#if SPARSEUP_HAVE_ACCELERATE
    (void)num_threads;
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, M, N, K, 1.0f, A, lda, B, ldb, 0.0f, C, ldc);
#elif defined(_OPENMP)
    int nt = std::max(1, std::min(num_threads, N >= 64 ? num_threads : 1));
    if (nt == 1) {
        sgemm_nt_single_thread(M, N, K, A, lda, B, ldb, C, ldc);
        return;
    }
    #pragma omp parallel num_threads(nt)
    {
        int tid = omp_get_thread_num();
        int nth = omp_get_num_threads();
        int j0 = (N * tid) / nth;
        int j1 = (N * (tid + 1)) / nth;
        if (j1 > j0) {
            sgemm_nt_single_thread(M, j1 - j0, K, A, lda, B + static_cast<size_t>(j0) * ldb, ldb, C + j0, ldc);
        }
    }
#elif SPARSEUP_HAVE_OPENBLAS
    (void)num_threads;
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, M, N, K, 1.0f, A, lda, B, ldb, 0.0f, C, ldc);
#else
    int nt = std::max(1, std::min(num_threads, N >= 64 ? num_threads : 1));
    if (nt == 1) {
        sgemm_nt_single_thread(M, N, K, A, lda, B, ldb, C, ldc);
    } else {
        std::vector<std::thread> ths;
        ths.reserve(static_cast<size_t>(nt - 1));
        for (int t = 1; t < nt; ++t) {
            int j0 = (N * t) / nt, j1 = (N * (t + 1)) / nt;
            ths.emplace_back([&, j0, j1]() {
                sgemm_nt_single_thread(M, j1 - j0, K, A, lda, B + static_cast<size_t>(j0) * ldb, ldb, C + j0, ldc);
            });
        }
        int j1_0 = N / nt;
        sgemm_nt_single_thread(M, j1_0, K, A, lda, B, ldb, C, ldc);
        for (auto& th : ths) th.join();
    }
#endif
}

static inline void sgemm_nn_single_thread(int M, int N, int K, float alpha, const float* A, int lda, const float* B, int ldb, float* C, int ldc) {
#if SPARSEUP_HAVE_ACCELERATE || SPARSEUP_HAVE_OPENBLAS
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, N, K, alpha, A, lda, B, ldb, 0.0f, C, ldc);
#else
    for (int i = 0; i < M; ++i) {
        const float* ai = A + static_cast<size_t>(i) * lda;
        float* ci = C + static_cast<size_t>(i) * ldc;
        for (int j = 0; j < N; ++j) ci[j] = 0.0f;
        for (int k = 0; k < K; ++k) {
            float a_val = alpha * ai[k];
            const float* bk = B + static_cast<size_t>(k) * ldb;
            int j = 0;
#if defined(__AVX512F__)
            __m512 va = _mm512_set1_ps(a_val);
            for (; j + 16 <= N; j += 16) {
                _mm512_storeu_ps(ci + j, _mm512_fmadd_ps(va, _mm512_loadu_ps(bk + j), _mm512_loadu_ps(ci + j)));
            }
#elif defined(__AVX2__) && defined(__FMA__)
            __m256 va = _mm256_set1_ps(a_val);
            for (; j + 8 <= N; j += 8) {
                _mm256_storeu_ps(ci + j, _mm256_fmadd_ps(va, _mm256_loadu_ps(bk + j), _mm256_loadu_ps(ci + j)));
            }
#elif defined(__aarch64__)
            float32x4_t va = vdupq_n_f32(a_val);
            for (; j + 4 <= N; j += 4) {
                vst1q_f32(ci + j, vfmaq_f32(vld1q_f32(ci + j), va, vld1q_f32(bk + j)));
            }
#endif
            for (; j < N; ++j) ci[j] += a_val * bk[j];
        }
    }
#endif
}

static inline void sgemm_nn(int M, int N, int K, float alpha, const float* A, int lda, const float* B, int ldb, float* C, int ldc, int num_threads = 1) {
#if SPARSEUP_HAVE_ACCELERATE
    (void)num_threads;
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, N, K, alpha, A, lda, B, ldb, 0.0f, C, ldc);
#elif defined(_OPENMP)
    int nt = std::max(1, std::min(num_threads, N >= 64 ? num_threads : 1));
    if (nt == 1) {
        sgemm_nn_single_thread(M, N, K, alpha, A, lda, B, ldb, C, ldc);
        return;
    }
    #pragma omp parallel num_threads(nt)
    {
        int tid = omp_get_thread_num();
        int nth = omp_get_num_threads();
        int j0 = (N * tid) / nth;
        int j1 = (N * (tid + 1)) / nth;
        if (j1 > j0) {
            sgemm_nn_single_thread(M, j1 - j0, K, alpha, A, lda, B + j0, ldb, C + j0, ldc);
        }
    }
#elif SPARSEUP_HAVE_OPENBLAS
    (void)num_threads;
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, N, K, alpha, A, lda, B, ldb, 0.0f, C, ldc);
#else
    int nt = std::max(1, std::min(num_threads, N >= 64 ? num_threads : 1));
    if (nt == 1) {
        sgemm_nn_single_thread(M, N, K, alpha, A, lda, B, ldb, C, ldc);
    } else {
        std::vector<std::thread> ths;
        ths.reserve(static_cast<size_t>(nt - 1));
        for (int t = 1; t < nt; ++t) {
            int j0 = (N * t) / nt, j1 = (N * (t + 1)) / nt;
            ths.emplace_back([&, j0, j1]() {
                sgemm_nn_single_thread(M, j1 - j0, K, alpha, A, lda, B + j0, ldb, C + j0, ldc);
            });
        }
        sgemm_nn_single_thread(M, N / nt, K, alpha, A, lda, B, ldb, C, ldc);
        for (auto& th : ths) th.join();
    }
#endif
}

// Orthogonal block-64 Fast Walsh-Hadamard Transform (self-inverse: H64 * H64 = I)
static inline void fwht64_inplace_row(float* row, int K) {
    constexpr float kScale = 0.125f;  // 1 / sqrt(64)
    for (int base = 0; base < K; base += 64) {
        float* v = row + base;
        for (int len = 1; len < 64; len <<= 1) {
            int step = len << 1;
            for (int i = 0; i < 64; i += step) {
                int j = 0;
#if defined(__AVX512F__)
                for (; j + 16 <= len; j += 16) {
                    __m512 a = _mm512_loadu_ps(v + i + j);
                    __m512 b = _mm512_loadu_ps(v + i + j + len);
                    _mm512_storeu_ps(v + i + j, _mm512_add_ps(a, b));
                    _mm512_storeu_ps(v + i + j + len, _mm512_sub_ps(a, b));
                }
#elif defined(__AVX2__)
                for (; j + 8 <= len; j += 8) {
                    __m256 a = _mm256_loadu_ps(v + i + j);
                    __m256 b = _mm256_loadu_ps(v + i + j + len);
                    _mm256_storeu_ps(v + i + j, _mm256_add_ps(a, b));
                    _mm256_storeu_ps(v + i + j + len, _mm256_sub_ps(a, b));
                }
#elif defined(__aarch64__)
                for (; j + 4 <= len; j += 4) {
                    float32x4_t a = vld1q_f32(v + i + j);
                    float32x4_t b = vld1q_f32(v + i + j + len);
                    vst1q_f32(v + i + j, vaddq_f32(a, b));
                    vst1q_f32(v + i + j + len, vsubq_f32(a, b));
                }
#endif
                for (; j < len; ++j) {
                    float a = v[i + j];
                    float b = v[i + j + len];
                    v[i + j] = a + b;
                    v[i + j + len] = a - b;
                }
            }
        }
        int i = 0;
#if defined(__AVX512F__)
        __m512 vs = _mm512_set1_ps(kScale);
        for (; i < 64; i += 16) _mm512_storeu_ps(v + i, _mm512_mul_ps(_mm512_loadu_ps(v + i), vs));
#elif defined(__AVX2__)
        __m256 vs = _mm256_set1_ps(kScale);
        for (; i < 64; i += 8) _mm256_storeu_ps(v + i, _mm256_mul_ps(_mm256_loadu_ps(v + i), vs));
#elif defined(__aarch64__)
        float32x4_t vs = vdupq_n_f32(kScale);
        for (; i < 64; i += 4) vst1q_f32(v + i, vmulq_f32(vld1q_f32(v + i), vs));
#else
        for (; i < 64; ++i) v[i] *= kScale;
#endif
    }
}

static inline void fwht64_copy(const float* src, float* dst, int rows, int K) {
    std::memcpy(dst, src, static_cast<size_t>(rows) * K * sizeof(float));
    for (int r = 0; r < rows; ++r) {
        fwht64_inplace_row(dst + static_cast<size_t>(r) * K, K);
    }
}

// Exact bit-for-bit match to fast_shared.e8_lattice.dequantize_e8_np(..., bits=2, compand_mode='wc1_c')
static inline void unpack_e8_2b_wc1c_rows(
    const uint32_t* codes,
    const uint16_t* scales,
    float* out,
    int row_start,
    int num_rows,
    int K
) {
    static constexpr float kLv0[4] = {-1.78125f, -0.78125f, -0.03125f, 0.96875f};
    const int ng = K >> 6;          // K / 64
    const int words_per_row = K >> 4;  // K / 16 (4 uint32 per g64)
#if defined(__AVX2__) && defined(__FMA__)
    const __m256 v_lut = _mm256_setr_ps(-1.78125f, -0.78125f, -0.03125f, 0.96875f, 0.0f, 0.0f, 0.0f, 0.0f);
    const __m256i v_sh2 = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 13);
    const __m256i v_msk2 = _mm256_setr_epi32(3, 3, 3, 3, 3, 3, 3, 2);
    const __m256i v_lane7 = _mm256_setr_epi32(0, 0, 0, 0, 0, 0, 0, 1);
#endif
    for (int r = 0; r < num_rows; ++r) {
        const uint32_t* cr = codes + static_cast<size_t>(row_start + r) * words_per_row;
        const uint16_t* sr = scales + static_cast<size_t>(row_start + r) * ng;
        float* dst = out + static_cast<size_t>(r) * K;
        for (int g = 0; g < ng; ++g) {
            const float sc = fp16_to_f32(sr[g]);
            const uint32_t* cg = cr + g * 4;
            float* dg = dst + g * 64;
            for (int w = 0; w < 4; ++w) {
                uint32_t word = cg[w];
                for (int half = 0; half < 2; ++half) {
                    uint32_t code = (half == 0) ? (word & 0xFFFFu) : (word >> 16);
                    float* d8 = dg + (w * 2 + half) * 8;
                    uint32_t u0 = code & 3u;
                    uint32_t u1 = (code >> 2) & 3u;
                    uint32_t u2 = (code >> 4) & 3u;
                    uint32_t u3 = (code >> 6) & 3u;
                    uint32_t u4 = (code >> 8) & 3u;
                    uint32_t u5 = (code >> 10) & 3u;
                    uint32_t u6 = (code >> 12) & 3u;
                    uint32_t p7 = (u0 + u1 + u2 + u3 + u4 + u5 + u6) & 1u;
                    uint32_t u7 = (((code >> 14) & 1u) << 1) | p7;
                    float co = ((code >> 15) & 1u) ? 0.5f : 0.0f;
#if defined(__AVX512F__)
                    const __m512 v_lut = _mm512_setr_ps(
                        -1.78125f, -0.78125f, -0.03125f, 0.96875f,
                        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f
                    );
                    if (half == 0) {
                        uint32_t c0 = word & 0xFFFFu;
                        uint32_t c1 = word >> 16;
                        uint32_t a0 = c0 & 3u, a1 = (c0 >> 2) & 3u, a2 = (c0 >> 4) & 3u, a3 = (c0 >> 6) & 3u;
                        uint32_t a4 = (c0 >> 8) & 3u, a5 = (c0 >> 10) & 3u, a6 = (c0 >> 12) & 3u;
                        uint32_t a7 = (((c0 >> 14) & 1u) << 1) | ((a0 + a1 + a2 + a3 + a4 + a5 + a6) & 1u);
                        uint32_t b0 = c1 & 3u, b1 = (c1 >> 2) & 3u, b2 = (c1 >> 4) & 3u, b3 = (c1 >> 6) & 3u;
                        uint32_t b4 = (c1 >> 8) & 3u, b5 = (c1 >> 10) & 3u, b6 = (c1 >> 12) & 3u;
                        uint32_t b7 = (((c1 >> 14) & 1u) << 1) | ((b0 + b1 + b2 + b3 + b4 + b5 + b6) & 1u);
                        __m512i idx16 = _mm512_setr_epi32(
                            static_cast<int>(a0), static_cast<int>(a1), static_cast<int>(a2), static_cast<int>(a3),
                            static_cast<int>(a4), static_cast<int>(a5), static_cast<int>(a6), static_cast<int>(a7),
                            static_cast<int>(b0), static_cast<int>(b1), static_cast<int>(b2), static_cast<int>(b3),
                            static_cast<int>(b4), static_cast<int>(b5), static_cast<int>(b6), static_cast<int>(b7)
                        );
                        float co0 = ((c0 >> 15) & 1u) ? (0.5f * sc) : 0.0f;
                        float co1 = ((c1 >> 15) & 1u) ? (0.5f * sc) : 0.0f;
                        __m512 v_co = _mm512_setr_ps(co0, co0, co0, co0, co0, co0, co0, co0, co1, co1, co1, co1, co1, co1, co1, co1);
                        __m512 vals = _mm512_permutexvar_ps(idx16, v_lut);
                        _mm512_storeu_ps(dg + w * 16, _mm512_fmadd_ps(vals, _mm512_set1_ps(sc), v_co));
                    }
                    continue;
#elif defined(__AVX2__) && defined(__FMA__)
                    // Pure vectorized AVX2 E8-2b wc1_c unpack: 1 POPCNT parity + 1 srlv + 1 permute + 1 fmadd!
                    int p7_b = __builtin_parity(code & 0x1555u);
                    __m256i idx8 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(code)), v_sh2), v_msk2);
                    idx8 = _mm256_or_si256(idx8, _mm256_and_si256(_mm256_set1_epi32(p7_b), v_lane7));
                    __m256 vals = _mm256_permutevar8x32_ps(v_lut, idx8);
                    _mm256_storeu_ps(d8, _mm256_fmadd_ps(vals, _mm256_set1_ps(sc), _mm256_set1_ps(co * sc)));
                    (void)u0; (void)u1; (void)u2; (void)u3; (void)u4; (void)u5; (void)u6; (void)u7; (void)p7;
#elif defined(__aarch64__)
                    float32x4_t v_sc = vdupq_n_f32(sc);
                    float32x4_t v_co = vdupq_n_f32(co * sc);
                    float lo_vals[4] = {kLv0[u0], kLv0[u1], kLv0[u2], kLv0[u3]};
                    float hi_vals[4] = {kLv0[u4], kLv0[u5], kLv0[u6], kLv0[u7]};
                    vst1q_f32(d8, vfmaq_f32(v_co, vld1q_f32(lo_vals), v_sc));
                    vst1q_f32(d8 + 4, vfmaq_f32(v_co, vld1q_f32(hi_vals), v_sc));
#else
                    d8[0] = (kLv0[u0] + co) * sc;
                    d8[1] = (kLv0[u1] + co) * sc;
                    d8[2] = (kLv0[u2] + co) * sc;
                    d8[3] = (kLv0[u3] + co) * sc;
                    d8[4] = (kLv0[u4] + co) * sc;
                    d8[5] = (kLv0[u5] + co) * sc;
                    d8[6] = (kLv0[u6] + co) * sc;
                    d8[7] = (kLv0[u7] + co) * sc;
#endif
                }
            }
        }
    }
}

// Exact bit-for-bit match to fast_shared.e8_lattice.dequantize_e8_np(..., bits=3, compand_mode='none')
static inline void unpack_e8_3b_rows(
    const uint32_t* codes,
    const uint16_t* scales,
    float* out,
    int row_start,
    int num_rows,
    int K
) {
    const int ng = K >> 6;              // K / 64
    const int words_per_row = ng * 6;   // 6 uint32 per g64 (2 triples of 3 uint32 -> 8 x 24b codes)
#if defined(__AVX2__) && defined(__FMA__)
    const __m256i v_sh3 = _mm256_setr_epi32(0, 3, 6, 9, 12, 15, 18, 20);
    const __m256i v_msk3 = _mm256_setr_epi32(7, 7, 7, 7, 7, 7, 7, 6);
    const __m256i v_lane7 = _mm256_setr_epi32(0, 0, 0, 0, 0, 0, 0, 1);
#endif
    for (int r = 0; r < num_rows; ++r) {
        const uint32_t* cr = codes + static_cast<size_t>(row_start + r) * words_per_row;
        const uint16_t* sr = scales + static_cast<size_t>(row_start + r) * ng;
        float* dst = out + static_cast<size_t>(r) * K;
        for (int g = 0; g < ng; ++g) {
            const float sc = fp16_to_f32(sr[g]);
            const uint32_t* cg = cr + g * 6;
            float* dg = dst + g * 64;
            for (int tr = 0; tr < 2; ++tr) {
                uint32_t w0 = cg[tr * 3 + 0];
                uint32_t w1 = cg[tr * 3 + 1];
                uint32_t w2 = cg[tr * 3 + 2];
                uint32_t c4[4] = {
                    w0 & 0xFFFFFFu,
                    (w0 >> 24) | ((w1 & 0xFFFFu) << 8),
                    (w1 >> 16) | ((w2 & 0xFFu) << 16),
                    w2 >> 8
                };
                for (int q = 0; q < 4; ++q) {
                    uint32_t code = c4[q];
                    float* d8 = dg + (tr * 4 + q) * 8;
                    uint32_t u0 = code & 7u;
                    uint32_t u1 = (code >> 3) & 7u;
                    uint32_t u2 = (code >> 6) & 7u;
                    uint32_t u3 = (code >> 9) & 7u;
                    uint32_t u4 = (code >> 12) & 7u;
                    uint32_t u5 = (code >> 15) & 7u;
                    uint32_t u6 = (code >> 18) & 7u;
                    uint32_t p7 = (u0 + u1 + u2 + u3 + u4 + u5 + u6) & 1u;
                    uint32_t u7 = (((code >> 21) & 3u) << 1) | p7;
                    float sh = ((code >> 23) & 1u) ? -3.25f : -3.75f;
#if defined(__AVX512F__)
                    if ((q & 1) == 0) {
                        uint32_t c0 = c4[q], c1 = c4[q + 1];
                        uint32_t a0 = c0 & 7u, a1 = (c0 >> 3) & 7u, a2 = (c0 >> 6) & 7u, a3 = (c0 >> 9) & 7u;
                        uint32_t a4 = (c0 >> 12) & 7u, a5 = (c0 >> 15) & 7u, a6 = (c0 >> 18) & 7u;
                        uint32_t a7 = (((c0 >> 21) & 3u) << 1) | ((a0 + a1 + a2 + a3 + a4 + a5 + a6) & 1u);
                        uint32_t b0 = c1 & 7u, b1 = (c1 >> 3) & 7u, b2 = (c1 >> 6) & 7u, b3 = (c1 >> 9) & 7u;
                        uint32_t b4 = (c1 >> 12) & 7u, b5 = (c1 >> 15) & 7u, b6 = (c1 >> 18) & 7u;
                        uint32_t b7 = (((c1 >> 21) & 3u) << 1) | ((b0 + b1 + b2 + b3 + b4 + b5 + b6) & 1u);
                        __m512i u16 = _mm512_setr_epi32(
                            static_cast<int>(a0), static_cast<int>(a1), static_cast<int>(a2), static_cast<int>(a3),
                            static_cast<int>(a4), static_cast<int>(a5), static_cast<int>(a6), static_cast<int>(a7),
                            static_cast<int>(b0), static_cast<int>(b1), static_cast<int>(b2), static_cast<int>(b3),
                            static_cast<int>(b4), static_cast<int>(b5), static_cast<int>(b6), static_cast<int>(b7)
                        );
                        float sh0 = (((c0 >> 23) & 1u) ? -3.25f : -3.75f) * sc;
                        float sh1 = (((c1 >> 23) & 1u) ? -3.25f : -3.75f) * sc;
                        __m512 v_sh = _mm512_setr_ps(sh0, sh0, sh0, sh0, sh0, sh0, sh0, sh0, sh1, sh1, sh1, sh1, sh1, sh1, sh1, sh1);
                        _mm512_storeu_ps(d8, _mm512_fmadd_ps(_mm512_cvtepi32_ps(u16), _mm512_set1_ps(sc), v_sh));
                    }
                    continue;
#elif defined(__AVX2__) && defined(__FMA__)
                    // Pure vectorized AVX2 E8-3b unpack: 1 POPCNT parity + 1 srlv + 1 cvt + 1 fmadd!
                    int p7_b = __builtin_parity(code & 0x049249u);
                    __m256i u8 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(code)), v_sh3), v_msk3);
                    u8 = _mm256_or_si256(u8, _mm256_and_si256(_mm256_set1_epi32(p7_b), v_lane7));
                    _mm256_storeu_ps(d8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(u8), _mm256_set1_ps(sc), _mm256_set1_ps(sh * sc)));
                    (void)u0; (void)u1; (void)u2; (void)u3; (void)u4; (void)u5; (void)u6; (void)u7; (void)p7;
#elif defined(__aarch64__)
                    float32x4_t v_sc = vdupq_n_f32(sc);
                    float32x4_t v_sh = vdupq_n_f32(sh * sc);
                    uint32_t lo_u[4] = {u0, u1, u2, u3};
                    uint32_t hi_u[4] = {u4, u5, u6, u7};
                    vst1q_f32(d8, vfmaq_f32(v_sh, vcvtq_f32_u32(vld1q_u32(lo_u)), v_sc));
                    vst1q_f32(d8 + 4, vfmaq_f32(v_sh, vcvtq_f32_u32(vld1q_u32(hi_u)), v_sc));
#else
                    d8[0] = (static_cast<float>(u0) + sh) * sc;
                    d8[1] = (static_cast<float>(u1) + sh) * sc;
                    d8[2] = (static_cast<float>(u2) + sh) * sc;
                    d8[3] = (static_cast<float>(u3) + sh) * sc;
                    d8[4] = (static_cast<float>(u4) + sh) * sc;
                    d8[5] = (static_cast<float>(u5) + sh) * sc;
                    d8[6] = (static_cast<float>(u6) + sh) * sc;
                    d8[7] = (static_cast<float>(u7) + sh) * sc;
#endif
                }
            }
        }
    }
}

static inline void unpack_fp16_rows(const uint16_t* w16, float* out, int row_start, int num_rows, int K) {
    const uint16_t* src = w16 + static_cast<size_t>(row_start) * K;
    const size_t total = static_cast<size_t>(num_rows) * K;
    for (size_t i = 0; i < total; ++i) out[i] = fp16_to_f32(src[i]);
}

struct MatrixView {
    int kind;  // 0=FP32 (row-major NxK), 1=FP16, 2=E8_2B_WC1C, 3=E8_3B, 4=FP32_TRANSPOSED (KxN)
    int N;
    int K;
    const void* data;    // float* (FP32), uint16_t* (FP16), uint32_t* (E8 codes)
    const uint16_t* scales;  // FP16 scales for E8
};

struct UnpackJob {
    const MatrixView* mat;
    float* buf;
    int base_row;
    int width;
    int num_threads;
};

static void unpack_worker(void* ptr, size_t tid) {
    auto* job = static_cast<UnpackJob*>(ptr);
    int r0 = (job->width * static_cast<int>(tid)) / job->num_threads;
    int r1 = (job->width * static_cast<int>(tid + 1)) / job->num_threads;
    if (r1 <= r0) return;
    int cnt = r1 - r0;
    float* dst = job->buf + static_cast<size_t>(r0) * job->mat->K;
    int src_row = job->base_row + r0;
    if (job->mat->kind == 2) {
        unpack_e8_2b_wc1c_rows(static_cast<const uint32_t*>(job->mat->data), job->mat->scales, dst, src_row, cnt, job->mat->K);
    } else if (job->mat->kind == 3) {
        unpack_e8_3b_rows(static_cast<const uint32_t*>(job->mat->data), job->mat->scales, dst, src_row, cnt, job->mat->K);
    } else if (job->mat->kind == 1) {
        unpack_fp16_rows(static_cast<const uint16_t*>(job->mat->data), dst, src_row, cnt, job->mat->K);
    }
}

static void parallel_unpack(const MatrixView& mat, float* buf, int base_row, int width, int num_threads) {
    int nt = std::max(1, std::min(num_threads, width >= 64 ? num_threads : 1));
    UnpackJob job{&mat, buf, base_row, width, nt};
    if (nt == 1) {
        unpack_worker(&job, 0);
        return;
    }
#if SPARSEUP_HAVE_ACCELERATE
    dispatch_apply_f(static_cast<size_t>(nt), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &job, unpack_worker);
#else
    std::vector<std::thread> threads;
    threads.reserve(static_cast<size_t>(nt - 1));
    for (int t = 1; t < nt; ++t) threads.emplace_back(unpack_worker, &job, static_cast<size_t>(t));
    unpack_worker(&job, 0);
    for (auto& th : threads) th.join();
#endif
}

static inline void unpack_mat_rows(const MatrixView& mat, float* dst, int row_start, int cnt) {
    if (mat.kind == 2) {
        unpack_e8_2b_wc1c_rows(static_cast<const uint32_t*>(mat.data), mat.scales, dst, row_start, cnt, mat.K);
    } else if (mat.kind == 3) {
        unpack_e8_3b_rows(static_cast<const uint32_t*>(mat.data), mat.scales, dst, row_start, cnt, mat.K);
    } else if (mat.kind == 1) {
        unpack_fp16_rows(static_cast<const uint16_t*>(mat.data), dst, row_start, cnt, mat.K);
    }
}

static void linear_forward(
    const MatrixView& mat,
    const float* x,
    float* y,
    float* x_rot_buf,
    float* tile_buf,
    int tile_floats,
    int M,
    int num_threads
) {
    const int N = mat.N;
    const int K = mat.K;
    if (mat.kind == 0) {
        sgemm_nt(M, N, K, x, K, static_cast<const float*>(mat.data), K, y, N, num_threads);
        return;
    }
    if (mat.kind == 4) {
        sgemm_nn(M, N, K, 1.0f, x, K, static_cast<const float*>(mat.data), N, y, N, num_threads);
        return;
    }
    const float* x_in = x;
    if (mat.kind == 2 || mat.kind == 3) {
        fwht64_copy(x, x_rot_buf, M, K);
        x_in = x_rot_buf;
    }
#if defined(_OPENMP) && !SPARSEUP_HAVE_ACCELERATE
    // Fused per-thread L2-resident 64-row unpack + single-threaded BLAS/SIMD SGEMM:
    // zero pthread_create syscalls, zero per-layer mmap/munmap TLB shootdowns, zero OpenBLAS contention!
    constexpr int kStrip = 64;
    const int num_strips = (N + kStrip - 1) / kStrip;
    const int nt = std::max(1, std::min(num_threads, num_strips));
    const size_t strip_floats = static_cast<size_t>(kStrip) * K;
    const bool use_shared_slices = (static_cast<size_t>(nt) * strip_floats <= static_cast<size_t>(tile_floats));
    #pragma omp parallel num_threads(nt)
    {
        int tid = omp_get_thread_num();
        std::vector<float> fallback_tile;
        float* my_tile = nullptr;
        if (use_shared_slices) {
            my_tile = tile_buf + static_cast<size_t>(tid) * strip_floats;
        } else {
            fallback_tile.resize(strip_floats);
            my_tile = fallback_tile.data();
        }
        #pragma omp for schedule(static)
        for (int s = 0; s < num_strips; ++s) {
            int first = s * kStrip;
            int width = std::min(N - first, kStrip);
            unpack_mat_rows(mat, my_tile, first, width);
            sgemm_nt_single_thread(M, width, K, x_in, K, my_tile, K, y + first, N);
        }
    }
#else
    int tile_rows = std::max(64, (tile_floats / K / 64) * 64);
    for (int first = 0; first < N; first += tile_rows) {
        int width = std::min(N - first, tile_rows);
        parallel_unpack(mat, tile_buf, first, width, num_threads);
        sgemm_nt(M, width, K, x_in, K, tile_buf, K, y + first, N, num_threads);
    }
#endif
}

static void layer_norm_no_bias(const float* x, const float* w, float* out, int M, int D, float eps) {
    for (int i = 0; i < M; ++i) {
        const float* xi = x + static_cast<size_t>(i) * D;
        float* oi = out + static_cast<size_t>(i) * D;
        double sum = 0.0;
        for (int j = 0; j < D; ++j) sum += static_cast<double>(xi[j]);
        float mean = static_cast<float>(sum / static_cast<double>(D));
        double vsum = 0.0;
        for (int j = 0; j < D; ++j) {
            float d = xi[j] - mean;
            vsum += static_cast<double>(d) * static_cast<double>(d);
        }
        float inv_std = 1.0f / std::sqrt(static_cast<float>(vsum / static_cast<double>(D)) + eps);
        for (int j = 0; j < D; ++j) {
            oi[j] = (xi[j] - mean) * inv_std * w[j];
        }
    }
}

static inline float exact_gelu(float x) {
    constexpr float kInvSqrt2 = 0.70710678118654752440f;
    return 0.5f * x * (1.0f + std::erff(x * kInvSqrt2));
}

struct LayerWeights {
    const float* attn_norm;  // nullptr for layer 0
    MatrixView wqkv;
    MatrixView attn_wo;
    const float* mlp_norm;
    MatrixView mlp_wi;
    MatrixView mlp_wo;
    int is_full_attn;
};

struct SparseUpModel {
    int num_layers;
    int hidden_size;
    int num_heads;
    int head_dim;
    int intermediate_size;
    int vocab_size;
    int local_half_window;
    float norm_eps;
    float global_theta;
    float local_theta;
    float logit_shift;
    float inv_logit_sigma;
    int position_top_k;
    int num_threads;

    MatrixView tok_embeddings;
    const float* emb_norm;
    std::vector<LayerWeights> layers;
    const float* final_norm;
    MatrixView head_dense;
    const float* head_norm;
    const float* decoder_bias;
    const int32_t* vocab_fold_index;
};

}  // namespace

extern "C" {

const char* sparseup_cpu_isa_name() {
#if defined(__AVX512F__)
    return "avx512";
#elif defined(__AVX2__) && defined(__FMA__)
    return "avx2_fma";
#elif defined(__aarch64__)
    return "neon";
#else
    return "portable";
#endif
}

const char* sparseup_cpu_blas_name() {
#if SPARSEUP_HAVE_ACCELERATE
    return "accelerate";
#elif SPARSEUP_HAVE_OPENBLAS
    return "openblas";
#else
    return "simd_builtin";
#endif
}

void* sparseup_cpu_model_create(
    int num_layers,
    int hidden_size,
    int num_heads,
    int intermediate_size,
    int vocab_size,
    int local_attention,
    float norm_eps,
    float global_theta,
    float local_theta,
    float logit_shift,
    float logit_sigma,
    int position_top_k,
    int num_threads,
    // Embeddings + final + head + decoder
    int emb_kind, const void* emb_data, const uint16_t* emb_scales,
    const float* emb_norm,
    const float* final_norm,
    int hd_kind, const void* hd_data, const uint16_t* hd_scales,
    const float* head_norm,
    const float* decoder_bias,
    const int32_t* vocab_fold_index,
    // Per-layer arrays (length num_layers)
    const int* layer_is_full,
    const void* const* attn_norms,
    const int* wqkv_kinds, const void* const* wqkv_datas, const void* const* wqkv_scales,
    const int* awo_kinds, const void* const* awo_datas, const void* const* awo_scales,
    const void* const* mlp_norms,
    const int* mwi_kinds, const void* const* mwi_datas, const void* const* mwi_scales,
    const int* mwo_kinds, const void* const* mwo_datas, const void* const* mwo_scales
) {
    auto* m = new (std::nothrow) SparseUpModel();
    if (!m) return nullptr;
    m->num_layers = num_layers;
    m->hidden_size = hidden_size;
    m->num_heads = num_heads;
    m->head_dim = hidden_size / num_heads;
    m->intermediate_size = intermediate_size;
    m->vocab_size = vocab_size;
    m->local_half_window = local_attention / 2;
    m->norm_eps = norm_eps;
    m->global_theta = global_theta;
    m->local_theta = local_theta;
    m->logit_shift = logit_shift;
    m->inv_logit_sigma = 1.0f / logit_sigma;
    m->position_top_k = position_top_k;
    m->num_threads = std::max(1, num_threads);
#if SPARSEUP_HAVE_OPENBLAS && defined(_OPENMP)
    // OpenMP owns outer parallelism over L2-resident row strips; keep inner BLAS 1-thread to prevent contention!
    openblas_set_num_threads(1);
#endif

    m->tok_embeddings = MatrixView{emb_kind, vocab_size, hidden_size, emb_data, emb_scales};
    m->emb_norm = emb_norm;
    m->final_norm = final_norm;
    m->head_dense = MatrixView{hd_kind, hidden_size, hidden_size, hd_data, hd_scales};
    m->head_norm = head_norm;
    m->decoder_bias = decoder_bias;
    m->vocab_fold_index = vocab_fold_index;

    m->layers.resize(static_cast<size_t>(num_layers));
    for (int li = 0; li < num_layers; ++li) {
        LayerWeights& lw = m->layers[static_cast<size_t>(li)];
        lw.is_full_attn = layer_is_full[li];
        lw.attn_norm = static_cast<const float*>(attn_norms[li]);
        lw.wqkv = MatrixView{wqkv_kinds[li], hidden_size * 3, hidden_size, wqkv_datas[li], static_cast<const uint16_t*>(wqkv_scales[li])};
        lw.attn_wo = MatrixView{awo_kinds[li], hidden_size, hidden_size, awo_datas[li], static_cast<const uint16_t*>(awo_scales[li])};
        lw.mlp_norm = static_cast<const float*>(mlp_norms[li]);
        lw.mlp_wi = MatrixView{mwi_kinds[li], intermediate_size * 2, hidden_size, mwi_datas[li], static_cast<const uint16_t*>(mwi_scales[li])};
        lw.mlp_wo = MatrixView{mwo_kinds[li], hidden_size, intermediate_size, mwo_datas[li], static_cast<const uint16_t*>(mwo_scales[li])};
    }
    return static_cast<void*>(m);
}

void sparseup_cpu_model_destroy(void* handle) {
    delete static_cast<SparseUpModel*>(handle);
}

// Forward pass for one unpadded sequence (length L) returning capped canonical sparse terms.
// Returns number of emitted sparse terms (<= max_terms).
int sparseup_cpu_encode_single(
    const void* handle,
    const int32_t* token_ids,
    const int32_t* pool_mask,
    int L,
    int max_terms,
    int32_t* out_term_ids,
    float* out_term_weights
) {
    const auto* m = static_cast<const SparseUpModel*>(handle);
    if (!m || L <= 0 || max_terms <= 0) return 0;

    const int D = m->hidden_size;
    const int H = m->num_heads;
    const int HD = m->head_dim;
    const int INTER = m->intermediate_size;
    const int V = m->vocab_size;

    // Thread-safe reusable tile buffer (zero per-query 4 MiB mmap/munmap page faults!)
    const int kTileFloats = std::max(1048576, m->num_threads * 64 * std::max(D, INTER));
    thread_local std::vector<float> tile_buf;
    if (static_cast<int>(tile_buf.size()) < kTileFloats) {
        tile_buf.resize(static_cast<size_t>(kTileFloats));
    }
    std::vector<float> h(static_cast<size_t>(L) * D);
    std::vector<float> norm_buf(static_cast<size_t>(L) * D);
    std::vector<float> x_rot_buf(static_cast<size_t>(L) * std::max(D, INTER));
    std::vector<float> qkv_buf(static_cast<size_t>(L) * 3 * D);
    std::vector<float> q_h(static_cast<size_t>(L) * HD);
    std::vector<float> k_h(static_cast<size_t>(L) * HD);
    std::vector<float> v_h(static_cast<size_t>(L) * HD);
    std::vector<float> attn_scores(static_cast<size_t>(L) * L);
    std::vector<float> attn_out_h(static_cast<size_t>(L) * HD);
    std::vector<float> attn_concat(static_cast<size_t>(L) * D);
    std::vector<float> proj_buf(static_cast<size_t>(L) * D);
    std::vector<float> wi_buf(static_cast<size_t>(L) * 2 * INTER);
    std::vector<float> act_buf(static_cast<size_t>(L) * INTER);

    // 1. Embedding lookup (unpacks ONLY the L token rows!)
    for (int t = 0; t < L; ++t) {
        int tid = token_ids[t];
        if (tid < 0 || tid >= V) tid = 0;
        float* dst = h.data() + static_cast<size_t>(t) * D;
        if (m->tok_embeddings.kind == 0) {
            std::memcpy(dst, static_cast<const float*>(m->tok_embeddings.data) + static_cast<size_t>(tid) * D, static_cast<size_t>(D) * sizeof(float));
        } else if (m->tok_embeddings.kind == 1) {
            unpack_fp16_rows(static_cast<const uint16_t*>(m->tok_embeddings.data), dst, tid, 1, D);
        } else if (m->tok_embeddings.kind == 2) {
            unpack_e8_2b_wc1c_rows(static_cast<const uint32_t*>(m->tok_embeddings.data), m->tok_embeddings.scales, dst, tid, 1, D);
            fwht64_inplace_row(dst, D);
        } else {
            unpack_e8_3b_rows(static_cast<const uint32_t*>(m->tok_embeddings.data), m->tok_embeddings.scales, dst, tid, 1, D);
            fwht64_inplace_row(dst, D);
        }
    }
    layer_norm_no_bias(h.data(), m->emb_norm, h.data(), L, D, m->norm_eps);

    // Precompute RoPE cos/sin for global and local thetas (length L, half = HD / 2)
    const int half_hd = HD / 2;
    std::vector<float> g_cos(static_cast<size_t>(L) * half_hd), g_sin(static_cast<size_t>(L) * half_hd);
    std::vector<float> l_cos(static_cast<size_t>(L) * half_hd), l_sin(static_cast<size_t>(L) * half_hd);
    for (int j = 0; j < half_hd; ++j) {
        double g_inv = 1.0 / std::pow(static_cast<double>(m->global_theta), static_cast<double>(2 * j) / static_cast<double>(HD));
        double l_inv = 1.0 / std::pow(static_cast<double>(m->local_theta), static_cast<double>(2 * j) / static_cast<double>(HD));
        for (int pos = 0; pos < L; ++pos) {
            double gf = static_cast<double>(pos) * g_inv;
            double lf = static_cast<double>(pos) * l_inv;
            g_cos[static_cast<size_t>(pos) * half_hd + j] = static_cast<float>(std::cos(gf));
            g_sin[static_cast<size_t>(pos) * half_hd + j] = static_cast<float>(std::sin(gf));
            l_cos[static_cast<size_t>(pos) * half_hd + j] = static_cast<float>(std::cos(lf));
            l_sin[static_cast<size_t>(pos) * half_hd + j] = static_cast<float>(std::sin(lf));
        }
    }
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));

    // 2. 22 ModernBERT encoder layers
    for (int li = 0; li < m->num_layers; ++li) {
        const LayerWeights& lw = m->layers[static_cast<size_t>(li)];
        const float* x_attn = h.data();
        if (lw.attn_norm != nullptr) {
            layer_norm_no_bias(h.data(), lw.attn_norm, norm_buf.data(), L, D, m->norm_eps);
            x_attn = norm_buf.data();
        }
        linear_forward(lw.wqkv, x_attn, qkv_buf.data(), x_rot_buf.data(), tile_buf.data(), kTileFloats, L, m->num_threads);

        const float* rcos = lw.is_full_attn ? g_cos.data() : l_cos.data();
        const float* rsin = lw.is_full_attn ? g_sin.data() : l_sin.data();

        // Multi-head attention with NeoX RoPE and exact global / bidirectional sliding-window mask
        for (int head = 0; head < H; ++head) {
            for (int pos = 0; pos < L; ++pos) {
                const float* base = qkv_buf.data() + static_cast<size_t>(pos) * 3 * D;
                const float* qp = base + head * HD;
                const float* kp = base + D + head * HD;
                const float* vp = base + 2 * D + head * HD;
                float* qd = q_h.data() + static_cast<size_t>(pos) * HD;
                float* kd = k_h.data() + static_cast<size_t>(pos) * HD;
                float* vd = v_h.data() + static_cast<size_t>(pos) * HD;
                const float* cp = rcos + static_cast<size_t>(pos) * half_hd;
                const float* sp = rsin + static_cast<size_t>(pos) * half_hd;
                for (int j = 0; j < half_hd; ++j) {
                    float q0 = qp[j], q1 = qp[j + half_hd];
                    float k0 = kp[j], k1 = kp[j + half_hd];
                    float c = cp[j], s = sp[j];
                    qd[j] = q0 * c - q1 * s;
                    qd[j + half_hd] = q1 * c + q0 * s;
                    kd[j] = k0 * c - k1 * s;
                    kd[j + half_hd] = k1 * c + k0 * s;
                }
                std::memcpy(vd, vp, static_cast<size_t>(HD) * sizeof(float));
            }
            sgemm_nt(L, L, HD, q_h.data(), HD, k_h.data(), HD, attn_scores.data(), L);
            for (int i = 0; i < L; ++i) {
                float* row = attn_scores.data() + static_cast<size_t>(i) * L;
                int j_lo = lw.is_full_attn ? 0 : std::max(0, i - m->local_half_window);
                int j_hi = lw.is_full_attn ? L : std::min(L, i + m->local_half_window + 1);
                float mx_v = -std::numeric_limits<float>::infinity();
                for (int j = j_lo; j < j_hi; ++j) {
                    float s = row[j] * attn_scale;
                    row[j] = s;
                    if (s > mx_v) mx_v = s;
                }
                float sum_e = 0.0f;
                for (int j = 0; j < j_lo; ++j) row[j] = 0.0f;
                for (int j = j_lo; j < j_hi; ++j) {
                    float e = std::exp(row[j] - mx_v);
                    row[j] = e;
                    sum_e += e;
                }
                for (int j = j_hi; j < L; ++j) row[j] = 0.0f;
                float inv_sum = 1.0f / sum_e;
                for (int j = j_lo; j < j_hi; ++j) row[j] *= inv_sum;
            }
            sgemm_nn(L, HD, L, 1.0f, attn_scores.data(), L, v_h.data(), HD, attn_out_h.data(), HD);
            for (int pos = 0; pos < L; ++pos) {
                std::memcpy(
                    attn_concat.data() + static_cast<size_t>(pos) * D + head * HD,
                    attn_out_h.data() + static_cast<size_t>(pos) * HD,
                    static_cast<size_t>(HD) * sizeof(float)
                );
            }
        }
        linear_forward(lw.attn_wo, attn_concat.data(), proj_buf.data(), x_rot_buf.data(), tile_buf.data(), kTileFloats, L, m->num_threads);
        for (size_t i = 0; i < static_cast<size_t>(L) * D; ++i) h[i] += proj_buf[i];

        // MLP (GeGLU)
        layer_norm_no_bias(h.data(), lw.mlp_norm, norm_buf.data(), L, D, m->norm_eps);
        linear_forward(lw.mlp_wi, norm_buf.data(), wi_buf.data(), x_rot_buf.data(), tile_buf.data(), kTileFloats, L, m->num_threads);
        for (int pos = 0; pos < L; ++pos) {
            const float* inp = wi_buf.data() + static_cast<size_t>(pos) * 2 * INTER;
            const float* gate = inp + INTER;
            float* dst = act_buf.data() + static_cast<size_t>(pos) * INTER;
            for (int j = 0; j < INTER; ++j) dst[j] = exact_gelu(inp[j]) * gate[j];
        }
        linear_forward(lw.mlp_wo, act_buf.data(), proj_buf.data(), x_rot_buf.data(), tile_buf.data(), kTileFloats, L, m->num_threads);
        for (size_t i = 0; i < static_cast<size_t>(L) * D; ++i) h[i] += proj_buf[i];
    }

    // 3. Final norm + compact ONLY pooled positions (pool_mask != 0) before head & 50,370-way decoder!
    layer_norm_no_bias(h.data(), m->final_norm, norm_buf.data(), L, D, m->norm_eps);
    int n_valid = 0;
    std::vector<float> h_valid;
    h_valid.reserve(static_cast<size_t>(L) * D);
    for (int pos = 0; pos < L; ++pos) {
        if (pool_mask[pos] != 0) {
            const float* row = norm_buf.data() + static_cast<size_t>(pos) * D;
            h_valid.insert(h_valid.end(), row, row + D);
            ++n_valid;
        }
    }
    if (n_valid == 0) return 0;

    std::vector<float> head_out(static_cast<size_t>(n_valid) * D);
    linear_forward(m->head_dense, h_valid.data(), head_out.data(), x_rot_buf.data(), tile_buf.data(), kTileFloats, n_valid, m->num_threads);
    for (size_t i = 0; i < head_out.size(); ++i) head_out[i] = exact_gelu(head_out[i]);
    layer_norm_no_bias(head_out.data(), m->head_norm, head_out.data(), n_valid, D, m->norm_eps);

    // 4. Fused tiled 50,370-way decoder + sparse threshold scan (ZERO [n_valid, 50370] allocation!)
    const float* dec_x = head_out.data();
    if (m->tok_embeddings.kind == 2 || m->tok_embeddings.kind == 3) {
        fwht64_copy(head_out.data(), x_rot_buf.data(), n_valid, D);
        dec_x = x_rot_buf.data();
    }
    std::vector<std::vector<std::pair<int32_t, float>>> pos_hits(static_cast<size_t>(n_valid));
    const float shift = m->logit_shift;
    const float inv_sig = m->inv_logit_sigma;

#if defined(_OPENMP) && !SPARSEUP_HAVE_ACCELERATE
    // Fused per-thread L2-hot 64-row decoder unpack + SGEMM + threshold scan (zero L2 spill, zero lock contention!)
    constexpr int kDecStrip = 64;
    const int num_dec_strips = (V + kDecStrip - 1) / kDecStrip;
    const int dec_nt = std::max(1, std::min(m->num_threads, num_dec_strips));
    std::vector<std::vector<std::vector<std::pair<int32_t, float>>>> tl_hits(
        static_cast<size_t>(dec_nt),
        std::vector<std::vector<std::pair<int32_t, float>>>(static_cast<size_t>(n_valid))
    );
    float* const dec_tile_ptr = tile_buf.data();
    #pragma omp parallel num_threads(dec_nt)
    {
        int tid = omp_get_thread_num();
        auto& my_hits = tl_hits[static_cast<size_t>(tid)];
        float* my_tile = dec_tile_ptr + static_cast<size_t>(tid) * kDecStrip * D;
        std::vector<float> local_logits(static_cast<size_t>(n_valid) * kDecStrip);
        #pragma omp for schedule(static)
        for (int s = 0; s < num_dec_strips; ++s) {
            int first = s * kDecStrip;
            int width = std::min(V - first, kDecStrip);
            if (m->tok_embeddings.kind == 0) {
                const float* w_ptr = static_cast<const float*>(m->tok_embeddings.data) + static_cast<size_t>(first) * D;
                sgemm_nt_single_thread(n_valid, width, D, dec_x, D, w_ptr, D, local_logits.data(), width);
            } else {
                unpack_mat_rows(m->tok_embeddings, my_tile, first, width);
                sgemm_nt_single_thread(n_valid, width, D, dec_x, D, my_tile, D, local_logits.data(), width);
            }
            const float* bias = m->decoder_bias + first;
            for (int r = 0; r < n_valid; ++r) {
                const float* row = local_logits.data() + static_cast<size_t>(r) * width;
                auto& hits = my_hits[static_cast<size_t>(r)];
                for (int c = 0; c < width; ++c) {
                    float logit = row[c] + bias[c];
                    if (logit > shift) {
                        hits.emplace_back(m->vocab_fold_index[first + c], std::log1p((logit - shift) * inv_sig));
                    }
                }
            }
        }
    }
    for (int t = 0; t < dec_nt; ++t) {
        for (int r = 0; r < n_valid; ++r) {
            auto& src = tl_hits[static_cast<size_t>(t)][static_cast<size_t>(r)];
            pos_hits[static_cast<size_t>(r)].insert(pos_hits[static_cast<size_t>(r)].end(), src.begin(), src.end());
        }
    }
#else
    const int tile_rows = std::max(64, (kTileFloats / D / 64) * 64);
    std::vector<float> tile_logits(static_cast<size_t>(n_valid) * tile_rows);
    for (int first = 0; first < V; first += tile_rows) {
        int width = std::min(V - first, tile_rows);
        if (m->tok_embeddings.kind == 0) {
            const float* w_ptr = static_cast<const float*>(m->tok_embeddings.data) + static_cast<size_t>(first) * D;
            sgemm_nt(n_valid, width, D, dec_x, D, w_ptr, D, tile_logits.data(), width, m->num_threads);
        } else {
            parallel_unpack(m->tok_embeddings, tile_buf.data(), first, width, m->num_threads);
            sgemm_nt(n_valid, width, D, dec_x, D, tile_buf.data(), D, tile_logits.data(), width, m->num_threads);
        }
        const float* bias = m->decoder_bias + first;
        for (int r = 0; r < n_valid; ++r) {
            const float* row = tile_logits.data() + static_cast<size_t>(r) * width;
            auto& hits = pos_hits[static_cast<size_t>(r)];
            for (int c = 0; c < width; ++c) {
                float logit = row[c] + bias[c];
                if (logit > shift) {
                    float w = std::log1p((logit - shift) * inv_sig);
                    hits.emplace_back(m->vocab_fold_index[first + c], w);
                }
            }
        }
    }
#endif

    // 5. Per-position top-k gating (keeping ties) + max-pool + vocab fold + cap to max_terms
    const int top_k = m->position_top_k;
    std::vector<float> pooled(static_cast<size_t>(V), 0.0f);
    std::vector<int32_t> touched;
    touched.reserve(256);

    for (int r = 0; r < n_valid; ++r) {
        auto& hits = pos_hits[static_cast<size_t>(r)];
        if (hits.empty()) continue;
        float cutoff = 0.0f;
        if (static_cast<int>(hits.size()) > top_k) {
            std::nth_element(
                hits.begin(),
                hits.begin() + (top_k - 1),
                hits.end(),
                [](const auto& a, const auto& b) { return a.second > b.second; }
            );
            cutoff = hits[static_cast<size_t>(top_k - 1)].second;
        }
        for (const auto& kv : hits) {
            if (kv.second >= cutoff && kv.second > 0.0f) {
                int32_t tid = kv.first;
                if (pooled[static_cast<size_t>(tid)] == 0.0f) touched.push_back(tid);
                if (kv.second > pooled[static_cast<size_t>(tid)]) pooled[static_cast<size_t>(tid)] = kv.second;
            }
        }
    }

    std::vector<std::pair<int32_t, float>> final_terms;
    final_terms.reserve(touched.size());
    for (int32_t tid : touched) final_terms.emplace_back(tid, pooled[static_cast<size_t>(tid)]);
    if (static_cast<int>(final_terms.size()) > max_terms) {
        std::sort(final_terms.begin(), final_terms.end(), [](const auto& a, const auto& b) {
            if (a.second != b.second) return a.second > b.second;
            return a.first < b.first;
        });
        final_terms.resize(static_cast<size_t>(max_terms));
    }
    std::sort(final_terms.begin(), final_terms.end(), [](const auto& a, const auto& b) {
        return a.first < b.first;
    });

    const int n_out = static_cast<int>(final_terms.size());
    for (int i = 0; i < n_out; ++i) {
        out_term_ids[i] = final_terms[static_cast<size_t>(i)].first;
        out_term_weights[i] = final_terms[static_cast<size_t>(i)].second;
    }
    return n_out;
}

}  // extern "C"
"""

_LIB_LOCK = threading.RLock()
_LIB_CACHE: dict[str, ctypes.CDLL] = {}
_OPENBLAS_PROBE_CACHE: dict[str, bool] = {}
_OPENMP_PROBE_CACHE: dict[str, bool] = {}


def _probe_openmp(cxx: str) -> bool:
    if platform.system() != "Linux":
        return False
    with _LIB_LOCK:
        cached = _OPENMP_PROBE_CACHE.get(cxx)
        if cached is not None:
            return cached
        probe_src = "#include <omp.h>\nint main(){return omp_get_max_threads() < 1;}\n"
        try:
            cache_dir = _default_cache_dir()
            cache_dir.mkdir(parents=True, exist_ok=True)
            tok = f"{os.getpid()}.{uuid.uuid4().hex[:8]}"
            src_p = cache_dir / f".probe_openmp_sp_{tok}.cpp"
            out_p = cache_dir / f".probe_openmp_sp_{tok}.out"
            try:
                src_p.write_text(probe_src, encoding="utf-8")
                proc = subprocess.run(
                    [cxx, "-std=c++17", "-O1", "-fopenmp", str(src_p), "-fopenmp", "-o", str(out_p)],
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                )
                ok = proc.returncode == 0
            finally:
                src_p.unlink(missing_ok=True)
                out_p.unlink(missing_ok=True)
        except Exception:
            ok = False
        _OPENMP_PROBE_CACHE[cxx] = ok
        return ok


def _probe_openblas(cxx: str) -> bool:
    if platform.system() != "Linux":
        return False
    with _LIB_LOCK:
        cached = _OPENBLAS_PROBE_CACHE.get(cxx)
        if cached is not None:
            return cached
        probe_src = (
            "#include <cblas.h>\n"
            "int main(){float a=1,b=1,c=0;"
            "cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,1,1,1,1.0f,&a,1,&b,1,0.0f,&c,1);return 0;}\n"
        )
        try:
            cache_dir = _default_cache_dir()
            cache_dir.mkdir(parents=True, exist_ok=True)
            tok = f"{os.getpid()}.{uuid.uuid4().hex[:8]}"
            src_p = cache_dir / f".probe_openblas_sp_{tok}.cpp"
            out_p = cache_dir / f".probe_openblas_sp_{tok}.out"
            try:
                src_p.write_text(probe_src, encoding="utf-8")
                proc = subprocess.run(
                    [cxx, "-std=c++17", "-O1", str(src_p), "-lopenblas", "-o", str(out_p)],
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                )
                ok = proc.returncode == 0
            finally:
                src_p.unlink(missing_ok=True)
                out_p.unlink(missing_ok=True)
        except Exception:
            ok = False
        _OPENBLAS_PROBE_CACHE[cxx] = ok
        return ok


def build_sparseup_cpu_shared_lib(
    *,
    system: str | None = None,
    arch: str | None = None,
    isa_override: str | None = None,
    disable_accelerate: bool = False,
    use_openblas: bool | None = None,
    load: bool = True,
) -> tuple[Path, ctypes.CDLL | None]:
    """Compile (cached) the multi-ISA ARM64 NEON / x86_64 AVX2 / AVX-512F SPARSEUP-v2 CPU library."""
    cxx = _find_cxx_compiler()
    if cxx is None:
        raise RuntimeError("No C++17 compiler found for sparseup_cpu")
    eff_sys = system or platform.system()
    eff_arch = (arch or platform.machine()).lower()
    eff_disable_acc = bool(disable_accelerate) or (eff_sys != "Darwin")
    if use_openblas is None:
        eff_openblas = (eff_sys == "Linux") and _probe_openblas(cxx)
    else:
        eff_openblas = bool(use_openblas) and eff_disable_acc and (eff_sys != "Darwin")

    flags: list[str] = ["-std=c++17", "-O3", "-ffp-contract=off"]
    link_flags: list[str] = []
    if eff_sys == "Darwin":
        darwin_arch = "arm64" if eff_arch in ("arm64", "aarch64") else ("x86_64" if eff_arch in ("x86_64", "amd64") else eff_arch)
        flags += ["-dynamiclib", "-arch", darwin_arch]
        if eff_disable_acc:
            flags.append("-DSPARSEUP_DISABLE_ACCELERATE=1")
        else:
            flags.append("-DACCELERATE_NEW_LAPACK")
            link_flags += ["-framework", "Accelerate"]
    else:
        eff_openmp = (eff_sys == "Linux") and _probe_openmp(cxx)
        flags += ["-shared", "-fPIC", "-pthread"]
        if eff_openmp:
            flags.append("-fopenmp")
        if eff_openblas:
            flags.append("-DSPARSEUP_USE_OPENBLAS=1")
            link_flags.append("-lopenblas")
        else:
            flags.append("-DSPARSEUP_DISABLE_ACCELERATE=1")
        if eff_openmp:
            link_flags.append("-fopenmp")
        link_flags.append("-pthread")

    if eff_arch in ("x86_64", "amd64"):
        if isa_override == "avx512":
            flags += ["-mavx512f", "-mavx512bw", "-mavx512vl", "-mfma", "-mf16c", "-mpopcnt"]
        elif isa_override == "avx2":
            flags += ["-mavx2", "-mfma", "-mf16c", "-mpopcnt"]
        elif isa_override is None and eff_arch == platform.machine().lower():
            isa = detect_cpu_isa()
            if isa.get("x86_avx512f") and isa.get("x86_avx512bw") and isa.get("x86_avx512vl") and isa.get("x86_xcr0_avx512"):
                flags += ["-mavx512f", "-mavx512bw", "-mavx512vl", "-mfma", "-mf16c", "-mpopcnt"]
            elif isa.get("x86_avx2") and isa.get("x86_fma") and isa.get("x86_xcr0_avx"):
                flags += ["-mavx2", "-mfma", "-mpopcnt"]
                if isa.get("x86_f16c"):
                    flags.append("-mf16c")

    fp = _compiler_fingerprint(cxx)
    digest = hashlib.sha256(
        (_SPARSEUP_CPU_CPP + "|" + repr((fp, eff_sys, eff_arch, flags, link_flags))).encode()
    ).hexdigest()[:16]
    with _LIB_LOCK:
        if load and digest in _LIB_CACHE:
            return _default_cache_dir() / f"libsparseup_cpu_{eff_arch}_{digest}{'.dylib' if eff_sys == 'Darwin' else '.so'}", _LIB_CACHE[digest]
        cache_dir = _default_cache_dir()
        cache_dir.mkdir(parents=True, exist_ok=True)
        ext = ".dylib" if eff_sys == "Darwin" else ".so"
        src_path = cache_dir / f"sparseup_cpu_{digest}.cpp"
        lib_path = cache_dir / f"libsparseup_cpu_{eff_arch}_{digest}{ext}"
        if not lib_path.exists():
            src_path.write_text(_SPARSEUP_CPU_CPP)
            tmp_path = cache_dir / f"libsparseup_cpu_{eff_arch}_{digest}.{threading.get_ident()}.tmp{ext}"
            subprocess.run([cxx, *flags, str(src_path), *link_flags, "-o", str(tmp_path)], check=True)
            tmp_path.replace(lib_path)
        if not load:
            return lib_path, None

        if eff_sys == "Linux" and "OMP_WAIT_POLICY" not in os.environ:
            os.environ.setdefault("GOMP_SPINCOUNT", "5000")
        lib = ctypes.CDLL(str(lib_path))
        lib.sparseup_cpu_isa_name.argtypes = []
        lib.sparseup_cpu_isa_name.restype = ctypes.c_char_p
        lib.sparseup_cpu_blas_name.argtypes = []
        lib.sparseup_cpu_blas_name.restype = ctypes.c_char_p
        lib.sparseup_cpu_model_create.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.sparseup_cpu_model_create.restype = ctypes.c_void_p
        lib.sparseup_cpu_model_destroy.argtypes = [ctypes.c_void_p]
        lib.sparseup_cpu_model_destroy.restype = None
        lib.sparseup_cpu_encode_single.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        lib.sparseup_cpu_encode_single.restype = ctypes.c_int
        _LIB_CACHE[digest] = lib
        return lib_path, lib


def get_sparseup_cpu_lib(*, use_openblas: bool | None = None) -> ctypes.CDLL:
    """Compile (once, cached) and return the zero-PyTorch SPARSEUP-v2 C++17 shared library."""
    _, lib = build_sparseup_cpu_shared_lib(use_openblas=use_openblas, load=True)
    assert lib is not None
    return lib


class SparseUpCpuEngine:
    """Standalone zero-PyTorch, zero-MLX CPU runtime for SPARSEUP-v2 (FP32 or packed E8-3b/hetero/2b)."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        weights_path: str | Path | None = None,
        profile: str = "e8_3b",
        num_threads: int | None = None,
        serving_mode: SparseUpServingMode = DEFAULT_SPARSEUP_CPU_SERVING_MODE,
        use_openblas: bool | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.weights_path = resolve_sparseup_weights_path(
            self.model_dir, weights_path, profile=profile
        )
        self.serving_mode: SparseUpServingMode = serving_mode
        self.num_threads: int = (
            max(1, int(num_threads))
            if num_threads is not None
            else default_sparseup_cpu_threads(serving_mode=serving_mode)
        )
        self.config = json.loads((self.model_dir / "config.json").read_text())
        self.tokenizer = Tokenizer.from_file(str(self.model_dir / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()

        self.num_layers = int(self.config["num_hidden_layers"])
        self.hidden_size = int(self.config["hidden_size"])
        self.num_heads = int(self.config["num_attention_heads"])
        self.intermediate_size = int(self.config["intermediate_size"])
        self.vocab_size = int(self.config["vocab_size"])
        self.local_attention = int(self.config["local_attention"])
        self.norm_eps = float(self.config["norm_eps"])
        self.layer_types = list(self.config["layer_types"])
        self.global_theta = float(self.config["rope_parameters"]["full_attention"]["rope_theta"])
        self.local_theta = float(self.config["rope_parameters"]["sliding_attention"]["rope_theta"])
        self.logit_shift = float(self.config["logit_shift"])
        self.logit_sigma = float(self.config["logit_sigma"])
        self.position_top_k = int(self.config["position_top_k"])
        self.query_prefix = str(self.config["query_prefix"])
        self.document_prefix = str(self.config["document_prefix"])
        self.add_prefix_space = bool(self.config["add_prefix_space"])
        self.query_max_length = int(self.config["query_max_length"])
        self.doc_max_length = int(self.config["doc_max_length"])

        self._lib = get_sparseup_cpu_lib(use_openblas=use_openblas)
        self.isa_name: str = self._lib.sparseup_cpu_isa_name().decode("utf-8")
        self.blas_name: str = self._lib.sparseup_cpu_blas_name().decode("utf-8")
        self._keepalive: list[np.ndarray] = []
        self._handle: int | None = None

        with safe_open(str(self.weights_path), framework="numpy") as f:
            meta = f.metadata() or {}
            tensor_bits_map: dict[str, int] = json.loads(meta["tensor_bits"]) if "tensor_bits" in meta else {}
            default_bits = int(meta["bits"]) if "bits" in meta else 32
            self.profile: str = str(meta.get("profile", "fp32"))
            keys = set(f.keys())

            def get_f32(name: str) -> np.ndarray:
                arr = np.ascontiguousarray(f.get_tensor(name), dtype=np.float32)
                self._keepalive.append(arr)
                return arr

            def get_mat(name: str, *, allow_transpose_fp32: bool = False) -> tuple[int, int, int]:
                if f"{name}.codes" in keys:
                    bits = int(tensor_bits_map.get(name, default_bits))
                    codes = np.ascontiguousarray(f.get_tensor(f"{name}.codes"), dtype=np.uint32)
                    scales = np.ascontiguousarray(f.get_tensor(f"{name}.scales"), dtype=np.float16).view(np.uint16)
                    if codes.ndim == 3:
                        codes = np.ascontiguousarray(codes[0])
                    if scales.ndim == 3:
                        scales = np.ascontiguousarray(scales[0])
                    self._keepalive.extend([codes, scales])
                    kind = MAT_E8_2B_WC1C if bits == 2 else MAT_E8_3B
                    return kind, codes.ctypes.data, scales.ctypes.data
                raw = f.get_tensor(name)
                if raw.dtype == np.float16:
                    arr16 = np.ascontiguousarray(raw, dtype=np.float16).view(np.uint16)
                    self._keepalive.append(arr16)
                    return MAT_FP16, arr16.ctypes.data, 0
                if allow_transpose_fp32:
                    arr32_t = np.ascontiguousarray(raw.astype(np.float32, copy=False).T)
                    self._keepalive.append(arr32_t)
                    return 4, arr32_t.ctypes.data, 0
                arr32 = np.ascontiguousarray(raw, dtype=np.float32)
                self._keepalive.append(arr32)
                return MAT_FP32, arr32.ctypes.data, 0

            emb_kind, emb_ptr, emb_sc = get_mat("model.embeddings.tok_embeddings.weight", allow_transpose_fp32=False)
            emb_norm = get_f32("model.embeddings.norm.weight")
            final_norm = get_f32("model.final_norm.weight")
            hd_kind, hd_ptr, hd_sc = get_mat("head.dense.weight", allow_transpose_fp32=True)
            head_norm = get_f32("head.norm.weight")
            dec_bias = get_f32("decoder.bias")
            fold_idx = np.ascontiguousarray(f.get_tensor("vocab_fold_index"), dtype=np.int32)
            self._keepalive.append(fold_idx)

            layer_is_full = (ctypes.c_int * self.num_layers)(
                *(1 if lt == "full_attention" else 0 for lt in self.layer_types)
            )
            attn_norms = (ctypes.c_void_p * self.num_layers)()
            mlp_norms = (ctypes.c_void_p * self.num_layers)()
            wqkv_k = (ctypes.c_int * self.num_layers)()
            wqkv_d = (ctypes.c_void_p * self.num_layers)()
            wqkv_s = (ctypes.c_void_p * self.num_layers)()
            awo_k = (ctypes.c_int * self.num_layers)()
            awo_d = (ctypes.c_void_p * self.num_layers)()
            awo_s = (ctypes.c_void_p * self.num_layers)()
            mwi_k = (ctypes.c_int * self.num_layers)()
            mwi_d = (ctypes.c_void_p * self.num_layers)()
            mwi_s = (ctypes.c_void_p * self.num_layers)()
            mwo_k = (ctypes.c_int * self.num_layers)()
            mwo_d = (ctypes.c_void_p * self.num_layers)()
            mwo_s = (ctypes.c_void_p * self.num_layers)()

            for li in range(self.num_layers):
                pref = f"model.layers.{li}"
                an_key = f"{pref}.attn_norm.weight"
                attn_norms[li] = get_f32(an_key).ctypes.data if an_key in keys else 0
                mlp_norms[li] = get_f32(f"{pref}.mlp_norm.weight").ctypes.data
                wqkv_k[li], wqkv_d[li], wqkv_s[li] = get_mat(f"{pref}.attn.Wqkv.weight", allow_transpose_fp32=True)
                awo_k[li], awo_d[li], awo_s[li] = get_mat(f"{pref}.attn.Wo.weight", allow_transpose_fp32=True)
                mwi_k[li], mwi_d[li], mwi_s[li] = get_mat(f"{pref}.mlp.Wi.weight", allow_transpose_fp32=True)
                mwo_k[li], mwo_d[li], mwo_s[li] = get_mat(f"{pref}.mlp.Wo.weight", allow_transpose_fp32=True)

        self.weight_bytes = int(sum(arr.nbytes for arr in self._keepalive))
        handle = self._lib.sparseup_cpu_model_create(
            self.num_layers,
            self.hidden_size,
            self.num_heads,
            self.intermediate_size,
            self.vocab_size,
            self.local_attention,
            self.norm_eps,
            self.global_theta,
            self.local_theta,
            self.logit_shift,
            self.logit_sigma,
            self.position_top_k,
            int(self.num_threads),
            emb_kind, emb_ptr, emb_sc,
            emb_norm.ctypes.data,
            final_norm.ctypes.data,
            hd_kind, hd_ptr, hd_sc,
            head_norm.ctypes.data,
            dec_bias.ctypes.data,
            fold_idx.ctypes.data,
            layer_is_full, attn_norms,
            wqkv_k, wqkv_d, wqkv_s,
            awo_k, awo_d, awo_s,
            mlp_norms,
            mwi_k, mwi_d, mwi_s,
            mwo_k, mwo_d, mwo_s,
        )
        if not handle:
            raise RuntimeError("Failed to allocate SparseUpCpuEngine native handle")
        self._handle = int(handle)

    def close(self) -> None:
        if self._handle is not None:
            self._lib.sparseup_cpu_model_destroy(self._handle)
            self._handle = None
            self._keepalive.clear()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _tokenize_single(self, text: str, kind: str, max_length: int | None) -> tuple[np.ndarray, np.ndarray]:
        prefix = self.query_prefix if kind == "query" else self.document_prefix
        max_len = max_length or (self.query_max_length if kind == "query" else self.doc_max_length)
        prepped = prefix + (text if (not self.add_prefix_space or text.startswith(" ")) else " " + text)
        enc = self.tokenizer.encode(prepped)
        n = min(len(enc.ids), max_len)
        ids = np.asarray(enc.ids[:n], dtype=np.int32)
        pool = np.ones(n, dtype=np.int32)
        plen = len(prefix)
        if plen:
            offs = enc.offsets[:n]
            specs = enc.special_tokens_mask[:n]
            for ti in range(n):
                if offs[ti][0] < plen and specs[ti] == 0:
                    pool[ti] = 0
        return np.ascontiguousarray(ids), np.ascontiguousarray(pool)

    def _encode_one(
        self, text: str, *, kind: str, cap: int, max_length: int | None
    ) -> list[tuple[int, float]]:
        ids, pool = self._tokenize_single(text, kind=kind, max_length=max_length)
        out_ids = np.empty(cap, dtype=np.int32)
        out_wts = np.empty(cap, dtype=np.float32)
        n_out = int(
            self._lib.sparseup_cpu_encode_single(
                self._handle,
                ids.ctypes.data,
                pool.ctypes.data,
                int(ids.shape[0]),
                cap,
                out_ids.ctypes.data,
                out_wts.ctypes.data,
            )
        )
        return [(int(out_ids[i]), float(out_wts[i])) for i in range(n_out)]

    def encode_sparse(
        self,
        texts: Sequence[str],
        *,
        kind: str = "query",
        max_terms: int | None = None,
        max_length: int | None = None,
        max_workers: int | None = None,
    ) -> list[list[tuple[int, float]]]:
        if self._handle is None:
            raise RuntimeError("SparseUpCpuEngine has been closed")
        cap = int(max_terms) if max_terms is not None else (64 if kind == "query" else 256)
        n_texts = len(texts)
        if n_texts == 0:
            return []
        if max_workers is None:
            workers = (
                min(n_texts, max(1, os.cpu_count() or 4))
                if (self.serving_mode == "concurrent" and self.num_threads == 1 and n_texts > 1)
                else 1
            )
        else:
            workers = max(1, min(int(max_workers), n_texts))
        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                return list(
                    ex.map(
                        lambda t: self._encode_one(t, kind=kind, cap=cap, max_length=max_length),
                        texts,
                    )
                )
        out_ids = np.empty(cap, dtype=np.int32)
        out_wts = np.empty(cap, dtype=np.float32)
        results: list[list[tuple[int, float]]] = []
        for text in texts:
            ids, pool = self._tokenize_single(text, kind=kind, max_length=max_length)
            n_out = int(
                self._lib.sparseup_cpu_encode_single(
                    self._handle,
                    ids.ctypes.data,
                    pool.ctypes.data,
                    int(ids.shape[0]),
                    cap,
                    out_ids.ctypes.data,
                    out_wts.ctypes.data,
                )
            )
            results.append(
                [(int(out_ids[i]), float(out_wts[i])) for i in range(n_out)]
            )
        return results

    def encode_queries(
        self, texts: Sequence[str], *, max_terms: int = 64, max_workers: int | None = None
    ) -> list[list[tuple[int, float]]]:
        return self.encode_sparse(texts, kind="query", max_terms=max_terms, max_workers=max_workers)

    def encode_documents(
        self, texts: Sequence[str], *, max_terms: int = 256, max_workers: int | None = None
    ) -> list[list[tuple[int, float]]]:
        return self.encode_sparse(texts, kind="document", max_terms=max_terms, max_workers=max_workers)


__all__ = [
    "DEFAULT_SPARSEUP_CPU_SERVING_MODE",
    "MAT_E8_2B_WC1C",
    "MAT_E8_3B",
    "MAT_FP16",
    "MAT_FP32",
    "SparseUpCpuEngine",
    "SparseUpServingMode",
    "build_sparseup_cpu_shared_lib",
    "default_sparseup_cpu_threads",
    "get_sparseup_cpu_lib",
    "resolve_sparseup_weights_path",
]
