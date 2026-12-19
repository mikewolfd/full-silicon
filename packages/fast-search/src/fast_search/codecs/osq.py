"""Pure-CPU FWHT Asymmetric/Symmetric Odd Scalar Quantization codecs (`osq_2b` & `osq_4b`).

Standalone, zero-MLX implementation of the `fs-m6ie` FWHT scalar quantization codecs:

1. `osq_2b` (`260 B/vec` @ `D=1024`, identical byte budget to `e8_2b`, zero k-means/CVP):
   - Exact 2-pass block-128 randomized orthogonal FWHT (`fwht128x2`) on centered unit vectors.
   - Gaussian-optimal clip `1.493 * sigma` onto the odd symmetric 2-bit grid `{-3, -1, +1, +3}`.
   - Exact unbiased per-vector `(scale, bias)` stored in `float16` (`4 B/vec`), with the
     standard `.vpack v3` zero-norm sentinel `(scale=0.0, bias=+1.0)`.
   - 32-vector transposed 2D-pair FastScan layout (`[n_blocks, D // 4, 32] uint8`) scored via
     4-query-tiled ARM NEON `vqtbl1q_u8` 7-bit LUT FastScan (+ optional exact FP32 polish),
     portable multi-core C++17 fallback, and pure-NumPy reference fallback.

2. `osq_4b` (`516 B/vec` @ `D=1024`, `95.55%` R@10 zero-rerank `R=0`, `99.97%` at `R=16`):
   - Gaussian-optimal clip `2.514 * sigma` onto the odd symmetric 4-bit grid `{-15, -13, ..., +15}`.
   - Exact unbiased per-vector `(scale, bias)` in `float16` (`4 B/vec`) + zero-norm sentinel.
   - 32-dim lane-aligned packed nibbles (`[N, D // 2] uint8`) scored via 4-query-tiled ARM NEON
     `vdotq_s32` SDOT (zero shuffle, zero subtraction inside inner loop), portable multi-core
     C++17 int32 SDOT fallback (bit-exact with NEON), and pure-NumPy fallback.
"""

from __future__ import annotations

from collections.abc import Sequence
import ctypes
from dataclasses import dataclass, field
from functools import cache
import math
import subprocess
from typing import Literal

import numpy as np

from fast_search.backends import cpu as _ck
from fast_search.codecs.common import (
    DEFAULT_FWHT_SEED,
    QUANT_MODE_ECSQ_4B,
    QUANT_MODE_NTQ_4B,
    QUANT_MODE_OSQ_UNIFORM,
    QueryConeProjMode,
    ROT_MODE_FUSED_PCA_ROT,
    ROT_MODE_FWHT128X2,
    ROT_MODE_H12_PALEY_FWHT,
    ROT_MODE_Q3_FWHT,
    VALID_QUERY_CONE_PROJ_MODES,
    _cached_fwht_signs,
    _cached_sgha_signs,
    _is_power_of_two,
    apply_query_cone_scale_cpu,
    compute_query_cone_proj_cpu,
    fwht128x2,
    l2_normalize_f32,
    rotate_factorized_q3,
    rotate_paley_h12,
    rotate_v3_vectors,
    snake3_permutation,
    validate_quant_mode,
    validate_query_cone_proj,
    validate_rot_mode,
    validate_v3_dim,
)
from fast_search.backends.cpu import CpuBackendMode, rerank_dense_fp16_candidates_fast
from fast_search.index import _resolve_allow_filter, validate_vector_space

OsqCodec = Literal["osq_2b", "osq_4b"]
VALID_OSQ_CODECS: frozenset[str] = frozenset({"osq_2b", "osq_4b"})
PcaRotationMode = Literal["auto", "paley_h12", "q3_snake3", "fwht128x2", "qr"]

OSQ_2B_DEFAULT_CLIP_SIGMA: float = 1.493
OSQ_4B_DEFAULT_CLIP_SIGMA: float = 2.514
ECSQ_4B_DEFAULT_STEP_SIGMA: float = 0.65
ECSQ_4B_DEFAULT_DEADZONE_MULT: float = 1.05
ECSQ_4B_MAX_LEVEL: int = 7
_OSQ_ENCODE_CHUNK_ROWS: int = 16384

# Exact 16-level symmetric conditional-normal Lloyd-Max codebook for NTQ-4b (`quantMode=1`, `fs-sh6e` Tier S0).
# Monotonic code ordering 0..15 preserves MSB sign bit (bit 3: 0=neg, 1=pos) identical to `osq_4b`.
_NTQ_4B_POS_CENTROIDS_F64: tuple[float, ...] = (
    0.128395,
    0.388048,
    0.656759,
    0.942341,
    1.256231,
    1.618047,
    2.069018,
    2.732590,
)
_NTQ_4B_POS_EDGES_F64: tuple[float, ...] = (
    0.258222,
    0.522404,
    0.799550,
    1.099286,
    1.437139,
    1.843532,
    2.400804,
)
NTQ_4B_CENTROIDS_F32: np.ndarray = np.asarray(
    (*(-v for v in reversed(_NTQ_4B_POS_CENTROIDS_F64)), *_NTQ_4B_POS_CENTROIDS_F64),
    dtype=np.float32,
)
NTQ_4B_CENTROIDS_F32.setflags(write=False)
NTQ_4B_EDGES_F32: np.ndarray = np.asarray(
    (*(-v for v in reversed(_NTQ_4B_POS_EDGES_F64)), 0.0, *_NTQ_4B_POS_EDGES_F64),
    dtype=np.float32,
)
NTQ_4B_EDGES_F32.setflags(write=False)
# Optimal int8 LUT (m=104 -> 20.272 dB vs 20.276 dB exact FP64, zero int32 overflow in vdotq_s32).
NTQ_4B_CENTROIDS_I8: np.ndarray = np.asarray(
    [-104, -79, -62, -48, -36, -25, -15, -5, 5, 15, 25, 36, 48, 62, 79, 104],
    dtype=np.int8,
)
NTQ_4B_CENTROIDS_I8.setflags(write=False)
NTQ_4B_I8_SCALE: float = float(_NTQ_4B_POS_CENTROIDS_F64[-1] / 104.0)


# ---------------------------------------------------------------------------
# 1. C++17 ARM NEON + Portable Scalar Multi-Core Kernels
# ---------------------------------------------------------------------------

_OSQ_CPP_SOURCE = r"""
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__aarch64__) && defined(FS_ENABLE_DOTPROD) && FS_ENABLE_DOTPROD && !defined(FS_OSQ_PORTABLE)
#define FS_OSQ_USE_NEON 1
#include <arm_neon.h>
#else
#define FS_OSQ_USE_NEON 0
#endif

// AArch64 GCC 12 advertises IEEE binary16 but only accepts __fp16 in C++.
#if FS_OSQ_USE_NEON && defined(__GNUC__) && !defined(__clang__) && defined(__ARM_FP16_FORMAT_IEEE)
using OsqArmFloat16 = __fp16;
#define FS_OSQ_HW_FP16 1
#elif FS_OSQ_USE_NEON && (defined(__ARM_FP16_FORMAT_IEEE) || defined(__FLT16_MANT_DIG__))
using OsqArmFloat16 = _Float16;
#define FS_OSQ_HW_FP16 1
#else
#define FS_OSQ_HW_FP16 0
#endif

namespace {

static constexpr uint64_t kOsqSlcBytes = 16ULL * 1024ULL * 1024ULL;
static constexpr int kOsqDocTile = 256;
static constexpr int kOsqBlkTile = 8;  // 8 * 32 = 256 docs for OSQ-2b FastScan
static constexpr uint64_t kOsqMaxDocShardHeapElems = (1ULL << 18);  // 262,144 ScoreId (2 MiB)

// IEEE-754 binary16 -> binary32 conversion preserving normal, subnormal, signed zero, Inf, and NaN.
static inline float osq_fp16_to_f32(uint16_t bits) {
#if FS_OSQ_HW_FP16
    OsqArmFloat16 h;
    std::memcpy(&h, &bits, sizeof(h));
    return static_cast<float>(h);
#else
    const uint32_t sign = (static_cast<uint32_t>(bits) & 0x8000u) << 16;
    const uint32_t exp = (static_cast<uint32_t>(bits) >> 10) & 0x1Fu;
    const uint32_t mant = static_cast<uint32_t>(bits) & 0x03FFu;
    uint32_t fbits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            fbits = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            fbits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        fbits = sign | 0x7F800000u | (mant << 13);
        if (mant != 0u) fbits |= 0x00400000u;  // quiet NaN
    } else {
        fbits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &fbits, sizeof(out));
    return out;
#endif
}

static inline bool osq_query_is_bad(const float* q_row, int D, float q_const) {
    if (std::isnan(q_const)) return true;
    for (int d = 0; d < D; ++d) {
        if (!std::isfinite(q_row[d])) return true;
    }
    return false;
}

static inline bool osq_bit_allowed(const uint64_t* bs, int bs_words, int idx) {
    if (bs == nullptr) return true;
    const int w = idx >> 6;
    if (w < 0 || w >= bs_words) return false;
    return ((bs[w] >> (idx & 63)) & 1ULL) != 0ULL;
}

static inline uint32_t osq_block32_mask(const uint64_t* bs, int bs_words, int blk, int valid) {
    uint32_t valid_mask = (valid >= 32) ? 0xFFFFFFFFu : ((valid <= 0) ? 0u : ((1u << valid) - 1u));
    if (bs == nullptr) return valid_mask;
    const int w = blk >> 1;
    if (w < 0 || w >= bs_words) return 0u;
    const uint32_t half = static_cast<uint32_t>((bs[w] >> ((blk & 1) * 32)) & 0xFFFFFFFFULL);
    return half & valid_mask;
}

struct OsqScoreId {
    float score;
    int32_t id;
};

static inline bool osq_hit_better(float sa, int32_t ia, float sb, int32_t ib) {
    const bool na = std::isnan(sa);
    const bool nb = std::isnan(sb);
    if (na != nb) return !na;
    if (na) return ia < ib;
    if (sa != sb) return sa > sb;
    return ia < ib;
}

static inline bool osq_sid_better(const OsqScoreId& a, const OsqScoreId& b) {
    return osq_hit_better(a.score, a.id, b.score, b.id);
}

struct OsqMinTopK {
    OsqScoreId* buf;
    int cap;
    int size;
    float thresh;

    void init(OsqScoreId* b, int k) {
        buf = b;
        cap = k;
        size = 0;
        thresh = -std::numeric_limits<float>::infinity();
    }

    inline void push(float sc, int32_t id) {
        if (cap <= 0 || std::isnan(sc)) return;
        if (size < cap) {
            buf[size++] = OsqScoreId{sc, id};
            if (size == cap) {
                for (int i = cap / 2 - 1; i >= 0; --i) sift_down(i);
                thresh = buf[0].score;
            }
            return;
        }
        if (sc < thresh || (sc == thresh && id >= buf[0].id)) return;
        buf[0] = OsqScoreId{sc, id};
        sift_down(0);
        thresh = buf[0].score;
    }

    inline void sift_down(int idx) {
        while (true) {
            const int l = 2 * idx + 1;
            if (l >= cap) break;
            const int r = l + 1;
            int w = l;
            if (r < cap && osq_sid_better(buf[l], buf[r])) w = r;
            if (!osq_sid_better(buf[idx], buf[w])) break;
            std::swap(buf[idx], buf[w]);
            idx = w;
        }
    }

    void finalize(int32_t* oi, float* os, int out_k) const {
        const int take = std::min(size, out_k);
        std::sort(buf, buf + size, osq_sid_better);
        for (int i = 0; i < take; ++i) {
            oi[i] = buf[i].id;
            os[i] = buf[i].score;
        }
        for (int i = take; i < out_k; ++i) {
            oi[i] = -1;
            os[i] = -1e30f;
        }
    }
};

// Build exact FP32 [M, 16] LUT for 2D odd-grid subvectors {-3, -1, +1, +3}^2
static inline void build_osq_2b_f32_lut(const float* qr, int M, float* out_lut) {
    static constexpr float lev[4] = {-3.0f, -1.0f, 1.0f, 3.0f};
    for (int m = 0; m < M; ++m) {
        const float qa = qr[2 * m];
        const float qb = qr[2 * m + 1];
        float* dst = out_lut + static_cast<size_t>(m) * 16;
        for (int b = 0; b < 4; ++b) {
            const float vb = qb * lev[b];
            const int base = b << 2;
            dst[base + 0] = qa * (-3.0f) + vb;
            dst[base + 1] = qa * (-1.0f) + vb;
            dst[base + 2] = qa * ( 1.0f) + vb;
            dst[base + 3] = qa * ( 3.0f) + vb;
        }
    }
}

// Compute exact FP32 OSQ-2b dot(q_rot, u_doc) for one document `doc_id` from packed FastScan blocks.
static inline float eval_osq_2b_exact_doc(
    const float* lut_f32,
    const uint8_t* blk_packed,
    int M_pairs,
    int doc_id
) {
    const int blk = doc_id >> 5;
    const int lane = doc_id & 31;
    const uint8_t* bp = blk_packed + static_cast<size_t>(blk) * static_cast<size_t>(M_pairs) * 32 + lane;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int mp = 0; mp < M_pairs; ++mp) {
        const uint8_t byte_val = bp[static_cast<size_t>(mp) * 32];
        acc0 += lut_f32[static_cast<size_t>(2 * mp) * 16 + (byte_val & 0x0Fu)];
        acc1 += lut_f32[static_cast<size_t>(2 * mp + 1) * 16 + (byte_val >> 4)];
    }
    return acc0 + acc1;
}

static inline float finalize_osq_doc_score(
    float q_const,
    float dot_val,
    uint16_t sc_bits,
    uint16_t bi_bits,
    bool q_bad
) {
    if (q_bad) return std::numeric_limits<float>::quiet_NaN();
    const float sc = osq_fp16_to_f32(sc_bits);
    const float bi = osq_fp16_to_f32(bi_bits);
    if (std::isnan(sc) || std::isnan(bi)) return std::numeric_limits<float>::quiet_NaN();
    if (bi > 0.0f) return 0.0f;
    return q_const + dot_val * sc + bi;
}

// Accumulate 32-vector block sums for ONE query from 7-bit LUT (handles any D >= 4 with zero uint16 overflow).
static inline void osq_2b_fastscan_block_1q(
    const uint8_t* __restrict__ bp,
    const uint8_t* __restrict__ lut_q,
    int M_pairs,
    uint32_t out_acc[32]
) {
#if FS_OSQ_USE_NEON
    const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
    if (M_pairs <= 256) {
        uint16x8_t a0 = vdupq_n_u16(0), a1 = vdupq_n_u16(0);
        uint16x8_t a2 = vdupq_n_u16(0), a3 = vdupq_n_u16(0);
        for (int mp = 0; mp < M_pairs; ++mp) {
            const uint8x16_t lut_lo = vld1q_u8(lut_q + static_cast<size_t>(2 * mp) * 16);
            const uint8x16_t lut_hi = vld1q_u8(lut_q + static_cast<size_t>(2 * mp + 1) * 16);
            const uint8x16_t c_lo = vld1q_u8(bp + static_cast<size_t>(mp) * 32 + 0);
            const uint8x16_t c_hi = vld1q_u8(bp + static_cast<size_t>(mp) * 32 + 16);
            const uint8x16_t s01 = vaddq_u8(
                vqtbl1q_u8(lut_lo, vandq_u8(c_lo, mask0f)),
                vqtbl1q_u8(lut_hi, vshrq_n_u8(c_lo, 4))
            );
            const uint8x16_t s23 = vaddq_u8(
                vqtbl1q_u8(lut_lo, vandq_u8(c_hi, mask0f)),
                vqtbl1q_u8(lut_hi, vshrq_n_u8(c_hi, 4))
            );
            a0 = vaddw_u8(a0, vget_low_u8(s01));
            a1 = vaddw_high_u8(a1, s01);
            a2 = vaddw_u8(a2, vget_low_u8(s23));
            a3 = vaddw_high_u8(a3, s23);
        }
        alignas(16) uint16_t tmp[32];
        vst1q_u16(tmp + 0, a0);
        vst1q_u16(tmp + 8, a1);
        vst1q_u16(tmp + 16, a2);
        vst1q_u16(tmp + 24, a3);
        for (int j = 0; j < 32; ++j) out_acc[j] = static_cast<uint32_t>(tmp[j]);
        return;
    }
    for (int j = 0; j < 32; ++j) out_acc[j] = 0u;
    for (int mp0 = 0; mp0 < M_pairs; mp0 += 256) {
        const int mp1 = std::min(M_pairs, mp0 + 256);
        uint16x8_t a0 = vdupq_n_u16(0), a1 = vdupq_n_u16(0);
        uint16x8_t a2 = vdupq_n_u16(0), a3 = vdupq_n_u16(0);
        for (int mp = mp0; mp < mp1; ++mp) {
            const uint8x16_t lut_lo = vld1q_u8(lut_q + static_cast<size_t>(2 * mp) * 16);
            const uint8x16_t lut_hi = vld1q_u8(lut_q + static_cast<size_t>(2 * mp + 1) * 16);
            const uint8x16_t c_lo = vld1q_u8(bp + static_cast<size_t>(mp) * 32 + 0);
            const uint8x16_t c_hi = vld1q_u8(bp + static_cast<size_t>(mp) * 32 + 16);
            const uint8x16_t s01 = vaddq_u8(
                vqtbl1q_u8(lut_lo, vandq_u8(c_lo, mask0f)),
                vqtbl1q_u8(lut_hi, vshrq_n_u8(c_lo, 4))
            );
            const uint8x16_t s23 = vaddq_u8(
                vqtbl1q_u8(lut_lo, vandq_u8(c_hi, mask0f)),
                vqtbl1q_u8(lut_hi, vshrq_n_u8(c_hi, 4))
            );
            a0 = vaddw_u8(a0, vget_low_u8(s01));
            a1 = vaddw_high_u8(a1, s01);
            a2 = vaddw_u8(a2, vget_low_u8(s23));
            a3 = vaddw_high_u8(a3, s23);
        }
        alignas(16) uint16_t tmp[32];
        vst1q_u16(tmp + 0, a0);
        vst1q_u16(tmp + 8, a1);
        vst1q_u16(tmp + 16, a2);
        vst1q_u16(tmp + 24, a3);
        for (int j = 0; j < 32; ++j) out_acc[j] += static_cast<uint32_t>(tmp[j]);
    }
#else
    for (int j = 0; j < 32; ++j) out_acc[j] = 0u;
    for (int mp = 0; mp < M_pairs; ++mp) {
        const uint8_t* lut_lo = lut_q + static_cast<size_t>(2 * mp) * 16;
        const uint8_t* lut_hi = lut_q + static_cast<size_t>(2 * mp + 1) * 16;
        const uint8_t* row = bp + static_cast<size_t>(mp) * 32;
        for (int j = 0; j < 32; ++j) {
            const uint8_t c = row[j];
            out_acc[j] += static_cast<uint32_t>(lut_lo[c & 0x0Fu]) + static_cast<uint32_t>(lut_hi[c >> 4]);
        }
    }
#endif
}

// 2-query-tiled 32-vector block sums (shares every code block load across 2 queries for Q=2,3 and Q%4>=2 tails).
static inline void osq_2b_fastscan_block_2q(
    const uint8_t* __restrict__ bp,
    const uint8_t* __restrict__ lq0,
    const uint8_t* __restrict__ lq1,
    int M_pairs,
    uint32_t out_acc[2][32]
) {
#if FS_OSQ_USE_NEON
    const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
    if (M_pairs <= 256) {
        uint16x8_t a0_0 = vdupq_n_u16(0), a0_1 = vdupq_n_u16(0), a0_2 = vdupq_n_u16(0), a0_3 = vdupq_n_u16(0);
        uint16x8_t a1_0 = vdupq_n_u16(0), a1_1 = vdupq_n_u16(0), a1_2 = vdupq_n_u16(0), a1_3 = vdupq_n_u16(0);

        for (int mp = 0; mp < M_pairs; ++mp) {
            const uint8x16_t c_lo = vld1q_u8(bp + static_cast<size_t>(mp) * 32 + 0);
            const uint8x16_t c_hi = vld1q_u8(bp + static_cast<size_t>(mp) * 32 + 16);
            const uint8x16_t i_ll = vandq_u8(c_lo, mask0f);
            const uint8x16_t i_lh = vshrq_n_u8(c_lo, 4);
            const uint8x16_t i_hl = vandq_u8(c_hi, mask0f);
            const uint8x16_t i_hh = vshrq_n_u8(c_hi, 4);
            const size_t lo_off = static_cast<size_t>(2 * mp) * 16;
            const size_t hi_off = static_cast<size_t>(2 * mp + 1) * 16;

            {
                const uint8x16_t ll = vld1q_u8(lq0 + lo_off), lh = vld1q_u8(lq0 + hi_off);
                const uint8x16_t s01 = vaddq_u8(vqtbl1q_u8(ll, i_ll), vqtbl1q_u8(lh, i_lh));
                const uint8x16_t s23 = vaddq_u8(vqtbl1q_u8(ll, i_hl), vqtbl1q_u8(lh, i_hh));
                a0_0 = vaddw_u8(a0_0, vget_low_u8(s01)); a0_1 = vaddw_high_u8(a0_1, s01);
                a0_2 = vaddw_u8(a0_2, vget_low_u8(s23)); a0_3 = vaddw_high_u8(a0_3, s23);
            }
            {
                const uint8x16_t ll = vld1q_u8(lq1 + lo_off), lh = vld1q_u8(lq1 + hi_off);
                const uint8x16_t s01 = vaddq_u8(vqtbl1q_u8(ll, i_ll), vqtbl1q_u8(lh, i_lh));
                const uint8x16_t s23 = vaddq_u8(vqtbl1q_u8(ll, i_hl), vqtbl1q_u8(lh, i_hh));
                a1_0 = vaddw_u8(a1_0, vget_low_u8(s01)); a1_1 = vaddw_high_u8(a1_1, s01);
                a1_2 = vaddw_u8(a1_2, vget_low_u8(s23)); a1_3 = vaddw_high_u8(a1_3, s23);
            }
        }
        alignas(16) uint16_t tmp[2][32];
        vst1q_u16(tmp[0] + 0, a0_0); vst1q_u16(tmp[0] + 8, a0_1); vst1q_u16(tmp[0] + 16, a0_2); vst1q_u16(tmp[0] + 24, a0_3);
        vst1q_u16(tmp[1] + 0, a1_0); vst1q_u16(tmp[1] + 8, a1_1); vst1q_u16(tmp[1] + 16, a1_2); vst1q_u16(tmp[1] + 24, a1_3);
        for (int u = 0; u < 2; ++u) {
            for (int j = 0; j < 32; ++j) out_acc[u][j] = static_cast<uint32_t>(tmp[u][j]);
        }
        return;
    }
    osq_2b_fastscan_block_1q(bp, lq0, M_pairs, out_acc[0]);
    osq_2b_fastscan_block_1q(bp, lq1, M_pairs, out_acc[1]);
#else
    for (int u = 0; u < 2; ++u) {
        for (int j = 0; j < 32; ++j) out_acc[u][j] = 0u;
    }
    const uint8_t* lqs[2] = {lq0, lq1};
    for (int mp = 0; mp < M_pairs; ++mp) {
        const uint8_t* row = bp + static_cast<size_t>(mp) * 32;
        const size_t lo_off = static_cast<size_t>(2 * mp) * 16;
        const size_t hi_off = static_cast<size_t>(2 * mp + 1) * 16;
        for (int u = 0; u < 2; ++u) {
            const uint8_t* ll = lqs[u] + lo_off;
            const uint8_t* lh = lqs[u] + hi_off;
            for (int j = 0; j < 32; ++j) {
                const uint8_t c = row[j];
                out_acc[u][j] += static_cast<uint32_t>(ll[c & 0x0Fu]) + static_cast<uint32_t>(lh[c >> 4]);
            }
        }
    }
#endif
}

// 4-query-tiled 32-vector block sums (shares every 8 KiB code block load across 4 queries -> 4x DRAM reuse).
static inline void osq_2b_fastscan_block_4q(
    const uint8_t* __restrict__ bp,
    const uint8_t* __restrict__ lq0,
    const uint8_t* __restrict__ lq1,
    const uint8_t* __restrict__ lq2,
    const uint8_t* __restrict__ lq3,
    int M_pairs,
    uint32_t out_acc[4][32]
) {
#if FS_OSQ_USE_NEON
    const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
    if (M_pairs <= 256) {
        uint16x8_t a0_0 = vdupq_n_u16(0), a0_1 = vdupq_n_u16(0), a0_2 = vdupq_n_u16(0), a0_3 = vdupq_n_u16(0);
        uint16x8_t a1_0 = vdupq_n_u16(0), a1_1 = vdupq_n_u16(0), a1_2 = vdupq_n_u16(0), a1_3 = vdupq_n_u16(0);
        uint16x8_t a2_0 = vdupq_n_u16(0), a2_1 = vdupq_n_u16(0), a2_2 = vdupq_n_u16(0), a2_3 = vdupq_n_u16(0);
        uint16x8_t a3_0 = vdupq_n_u16(0), a3_1 = vdupq_n_u16(0), a3_2 = vdupq_n_u16(0), a3_3 = vdupq_n_u16(0);

        for (int mp = 0; mp < M_pairs; ++mp) {
            const uint8x16_t c_lo = vld1q_u8(bp + static_cast<size_t>(mp) * 32 + 0);
            const uint8x16_t c_hi = vld1q_u8(bp + static_cast<size_t>(mp) * 32 + 16);
            const uint8x16_t i_ll = vandq_u8(c_lo, mask0f);
            const uint8x16_t i_lh = vshrq_n_u8(c_lo, 4);
            const uint8x16_t i_hl = vandq_u8(c_hi, mask0f);
            const uint8x16_t i_hh = vshrq_n_u8(c_hi, 4);
            const size_t lo_off = static_cast<size_t>(2 * mp) * 16;
            const size_t hi_off = static_cast<size_t>(2 * mp + 1) * 16;

            {
                const uint8x16_t ll = vld1q_u8(lq0 + lo_off), lh = vld1q_u8(lq0 + hi_off);
                const uint8x16_t s01 = vaddq_u8(vqtbl1q_u8(ll, i_ll), vqtbl1q_u8(lh, i_lh));
                const uint8x16_t s23 = vaddq_u8(vqtbl1q_u8(ll, i_hl), vqtbl1q_u8(lh, i_hh));
                a0_0 = vaddw_u8(a0_0, vget_low_u8(s01)); a0_1 = vaddw_high_u8(a0_1, s01);
                a0_2 = vaddw_u8(a0_2, vget_low_u8(s23)); a0_3 = vaddw_high_u8(a0_3, s23);
            }
            {
                const uint8x16_t ll = vld1q_u8(lq1 + lo_off), lh = vld1q_u8(lq1 + hi_off);
                const uint8x16_t s01 = vaddq_u8(vqtbl1q_u8(ll, i_ll), vqtbl1q_u8(lh, i_lh));
                const uint8x16_t s23 = vaddq_u8(vqtbl1q_u8(ll, i_hl), vqtbl1q_u8(lh, i_hh));
                a1_0 = vaddw_u8(a1_0, vget_low_u8(s01)); a1_1 = vaddw_high_u8(a1_1, s01);
                a1_2 = vaddw_u8(a1_2, vget_low_u8(s23)); a1_3 = vaddw_high_u8(a1_3, s23);
            }
            {
                const uint8x16_t ll = vld1q_u8(lq2 + lo_off), lh = vld1q_u8(lq2 + hi_off);
                const uint8x16_t s01 = vaddq_u8(vqtbl1q_u8(ll, i_ll), vqtbl1q_u8(lh, i_lh));
                const uint8x16_t s23 = vaddq_u8(vqtbl1q_u8(ll, i_hl), vqtbl1q_u8(lh, i_hh));
                a2_0 = vaddw_u8(a2_0, vget_low_u8(s01)); a2_1 = vaddw_high_u8(a2_1, s01);
                a2_2 = vaddw_u8(a2_2, vget_low_u8(s23)); a2_3 = vaddw_high_u8(a2_3, s23);
            }
            {
                const uint8x16_t ll = vld1q_u8(lq3 + lo_off), lh = vld1q_u8(lq3 + hi_off);
                const uint8x16_t s01 = vaddq_u8(vqtbl1q_u8(ll, i_ll), vqtbl1q_u8(lh, i_lh));
                const uint8x16_t s23 = vaddq_u8(vqtbl1q_u8(ll, i_hl), vqtbl1q_u8(lh, i_hh));
                a3_0 = vaddw_u8(a3_0, vget_low_u8(s01)); a3_1 = vaddw_high_u8(a3_1, s01);
                a3_2 = vaddw_u8(a3_2, vget_low_u8(s23)); a3_3 = vaddw_high_u8(a3_3, s23);
            }
        }
        alignas(16) uint16_t tmp[4][32];
        vst1q_u16(tmp[0] + 0, a0_0); vst1q_u16(tmp[0] + 8, a0_1); vst1q_u16(tmp[0] + 16, a0_2); vst1q_u16(tmp[0] + 24, a0_3);
        vst1q_u16(tmp[1] + 0, a1_0); vst1q_u16(tmp[1] + 8, a1_1); vst1q_u16(tmp[1] + 16, a1_2); vst1q_u16(tmp[1] + 24, a1_3);
        vst1q_u16(tmp[2] + 0, a2_0); vst1q_u16(tmp[2] + 8, a2_1); vst1q_u16(tmp[2] + 16, a2_2); vst1q_u16(tmp[2] + 24, a2_3);
        vst1q_u16(tmp[3] + 0, a3_0); vst1q_u16(tmp[3] + 8, a3_1); vst1q_u16(tmp[3] + 16, a3_2); vst1q_u16(tmp[3] + 24, a3_3);
        for (int u = 0; u < 4; ++u) {
            for (int j = 0; j < 32; ++j) out_acc[u][j] = static_cast<uint32_t>(tmp[u][j]);
        }
        return;
    }
    osq_2b_fastscan_block_1q(bp, lq0, M_pairs, out_acc[0]);
    osq_2b_fastscan_block_1q(bp, lq1, M_pairs, out_acc[1]);
    osq_2b_fastscan_block_1q(bp, lq2, M_pairs, out_acc[2]);
    osq_2b_fastscan_block_1q(bp, lq3, M_pairs, out_acc[3]);
#else
    for (int u = 0; u < 4; ++u) {
        for (int j = 0; j < 32; ++j) out_acc[u][j] = 0u;
    }
    const uint8_t* lqs[4] = {lq0, lq1, lq2, lq3};
    for (int mp = 0; mp < M_pairs; ++mp) {
        const uint8_t* row = bp + static_cast<size_t>(mp) * 32;
        const size_t lo_off = static_cast<size_t>(2 * mp) * 16;
        const size_t hi_off = static_cast<size_t>(2 * mp + 1) * 16;
        for (int u = 0; u < 4; ++u) {
            const uint8_t* ll = lqs[u] + lo_off;
            const uint8_t* lh = lqs[u] + hi_off;
            for (int j = 0; j < 32; ++j) {
                const uint8_t c = row[j];
                out_acc[u][j] += static_cast<uint32_t>(ll[c & 0x0Fu]) + static_cast<uint32_t>(lh[c >> 4]);
            }
        }
    }
#endif
}

// Compute exact int32 dot(q_i8, c_4b) for one doc (32-dim lane-aligned [N, D/2] layout).
static inline int32_t osq_4b_dot_1q(
    const int8_t* __restrict__ q0,
    const uint8_t* __restrict__ cp,
    int n_chunks32
) {
#if FS_OSQ_USE_NEON
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
    int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0);
    for (int c = 0; c < n_chunks32; ++c) {
        const uint8x16_t raw = vld1q_u8(cp + static_cast<size_t>(c) * 16);
        const int off = c * 32;
        a0 = vdotq_s32(a0, vreinterpretq_s8_u8(vandq_u8(raw, m0f)), vld1q_s8(q0 + off));
        a1 = vdotq_s32(a1, vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), vld1q_s8(q0 + off + 16));
    }
    return vaddvq_s32(vaddq_s32(a0, a1));
#else
    int32_t acc = 0;
    for (int c = 0; c < n_chunks32; ++c) {
        const uint8_t* rp = cp + static_cast<size_t>(c) * 16;
        const int8_t* ql = q0 + static_cast<size_t>(c) * 32;
        const int8_t* qh = ql + 16;
        for (int lane = 0; lane < 16; ++lane) {
            const uint8_t b = rp[lane];
            acc += static_cast<int32_t>(b & 0x0Fu) * static_cast<int32_t>(ql[lane]);
            acc += static_cast<int32_t>(b >> 4) * static_cast<int32_t>(qh[lane]);
        }
    }
    return acc;
#endif
}

static inline void osq_4b_dot_2q(
    const int8_t* __restrict__ q0,
    const int8_t* __restrict__ q1,
    const uint8_t* __restrict__ cp,
    int n_chunks32,
    int32_t out_dots[2]
) {
#if FS_OSQ_USE_NEON
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
    int32x4_t a0l = vdupq_n_s32(0), a0h = vdupq_n_s32(0);
    int32x4_t a1l = vdupq_n_s32(0), a1h = vdupq_n_s32(0);
    for (int c = 0; c < n_chunks32; ++c) {
        const uint8x16_t raw = vld1q_u8(cp + static_cast<size_t>(c) * 16);
        const int8x16_t d0 = vreinterpretq_s8_u8(vandq_u8(raw, m0f));
        const int8x16_t d1 = vreinterpretq_s8_u8(vshrq_n_u8(raw, 4));
        const int off = c * 32;
        a0l = vdotq_s32(a0l, d0, vld1q_s8(q0 + off));
        a0h = vdotq_s32(a0h, d1, vld1q_s8(q0 + off + 16));
        a1l = vdotq_s32(a1l, d0, vld1q_s8(q1 + off));
        a1h = vdotq_s32(a1h, d1, vld1q_s8(q1 + off + 16));
    }
    out_dots[0] = vaddvq_s32(vaddq_s32(a0l, a0h));
    out_dots[1] = vaddvq_s32(vaddq_s32(a1l, a1h));
#else
    int32_t d0 = 0, d1 = 0;
    for (int c = 0; c < n_chunks32; ++c) {
        const uint8_t* rp = cp + static_cast<size_t>(c) * 16;
        const int off = c * 32;
        for (int lane = 0; lane < 16; ++lane) {
            const uint8_t b = rp[lane];
            const int32_t lo = static_cast<int32_t>(b & 0x0Fu);
            const int32_t hi = static_cast<int32_t>(b >> 4);
            d0 += lo * static_cast<int32_t>(q0[off + lane]) + hi * static_cast<int32_t>(q0[off + 16 + lane]);
            d1 += lo * static_cast<int32_t>(q1[off + lane]) + hi * static_cast<int32_t>(q1[off + 16 + lane]);
        }
    }
    out_dots[0] = d0;
    out_dots[1] = d1;
#endif
}

// 8-accumulator SDOT dot_4q (independent lo/hi accumulators break RAW vdotq_s32 chains; bit-exact int32 sum).
static inline void osq_4b_dot_4q(
    const int8_t* __restrict__ q0,
    const int8_t* __restrict__ q1,
    const int8_t* __restrict__ q2,
    const int8_t* __restrict__ q3,
    const uint8_t* __restrict__ cp,
    int n_chunks32,
    int32_t out_dots[4]
) {
#if FS_OSQ_USE_NEON
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
    int32x4_t a0l = vdupq_n_s32(0), a0h = vdupq_n_s32(0);
    int32x4_t a1l = vdupq_n_s32(0), a1h = vdupq_n_s32(0);
    int32x4_t a2l = vdupq_n_s32(0), a2h = vdupq_n_s32(0);
    int32x4_t a3l = vdupq_n_s32(0), a3h = vdupq_n_s32(0);
    for (int c = 0; c < n_chunks32; ++c) {
        const uint8x16_t raw = vld1q_u8(cp + static_cast<size_t>(c) * 16);
        const int8x16_t d0 = vreinterpretq_s8_u8(vandq_u8(raw, m0f));
        const int8x16_t d1 = vreinterpretq_s8_u8(vshrq_n_u8(raw, 4));
        const int off = c * 32;
        a0l = vdotq_s32(a0l, d0, vld1q_s8(q0 + off));
        a0h = vdotq_s32(a0h, d1, vld1q_s8(q0 + off + 16));
        a1l = vdotq_s32(a1l, d0, vld1q_s8(q1 + off));
        a1h = vdotq_s32(a1h, d1, vld1q_s8(q1 + off + 16));
        a2l = vdotq_s32(a2l, d0, vld1q_s8(q2 + off));
        a2h = vdotq_s32(a2h, d1, vld1q_s8(q2 + off + 16));
        a3l = vdotq_s32(a3l, d0, vld1q_s8(q3 + off));
        a3h = vdotq_s32(a3h, d1, vld1q_s8(q3 + off + 16));
    }
    out_dots[0] = vaddvq_s32(vaddq_s32(a0l, a0h));
    out_dots[1] = vaddvq_s32(vaddq_s32(a1l, a1h));
    out_dots[2] = vaddvq_s32(vaddq_s32(a2l, a2h));
    out_dots[3] = vaddvq_s32(vaddq_s32(a3l, a3h));
#else
    int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    for (int c = 0; c < n_chunks32; ++c) {
        const uint8_t* rp = cp + static_cast<size_t>(c) * 16;
        const int off = c * 32;
        for (int lane = 0; lane < 16; ++lane) {
            const uint8_t b = rp[lane];
            const int32_t lo = static_cast<int32_t>(b & 0x0Fu);
            const int32_t hi = static_cast<int32_t>(b >> 4);
            d0 += lo * static_cast<int32_t>(q0[off + lane]) + hi * static_cast<int32_t>(q0[off + 16 + lane]);
            d1 += lo * static_cast<int32_t>(q1[off + lane]) + hi * static_cast<int32_t>(q1[off + 16 + lane]);
            d2 += lo * static_cast<int32_t>(q2[off + lane]) + hi * static_cast<int32_t>(q2[off + 16 + lane]);
            d3 += lo * static_cast<int32_t>(q3[off + lane]) + hi * static_cast<int32_t>(q3[off + 16 + lane]);
        }
    }
    out_dots[0] = d0;
    out_dots[1] = d1;
    out_dots[2] = d2;
    out_dots[3] = d3;
#endif
}

// Compute exact int32 dot(q_i8, lut_i8[c_4b]) for one doc (NTQ-4b single-register vqtbl1q_s8 + vdotq_s32).
static inline int32_t ntq_4b_dot_1q(
    const int8_t* __restrict__ q0,
    const uint8_t* __restrict__ cp,
    const int8_t* __restrict__ lut_i8,
    int n_chunks32
) {
#if FS_OSQ_USE_NEON
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
    const int8x16_t lut = vld1q_s8(lut_i8);
    int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0);
    for (int c = 0; c < n_chunks32; ++c) {
        const uint8x16_t raw = vld1q_u8(cp + static_cast<size_t>(c) * 16);
        const int8x16_t d0 = vqtbl1q_s8(lut, vandq_u8(raw, m0f));
        const int8x16_t d1 = vqtbl1q_s8(lut, vshrq_n_u8(raw, 4));
        const int off = c * 32;
        a0 = vdotq_s32(a0, d0, vld1q_s8(q0 + off));
        a1 = vdotq_s32(a1, d1, vld1q_s8(q0 + off + 16));
    }
    return vaddvq_s32(vaddq_s32(a0, a1));
#else
    int32_t acc = 0;
    for (int c = 0; c < n_chunks32; ++c) {
        const uint8_t* rp = cp + static_cast<size_t>(c) * 16;
        const int8_t* ql = q0 + static_cast<size_t>(c) * 32;
        const int8_t* qh = ql + 16;
        for (int lane = 0; lane < 16; ++lane) {
            const uint8_t b = rp[lane];
            acc += static_cast<int32_t>(lut_i8[b & 0x0Fu]) * static_cast<int32_t>(ql[lane]);
            acc += static_cast<int32_t>(lut_i8[b >> 4]) * static_cast<int32_t>(qh[lane]);
        }
    }
    return acc;
#endif
}

static inline void ntq_4b_dot_2q(
    const int8_t* __restrict__ q0,
    const int8_t* __restrict__ q1,
    const uint8_t* __restrict__ cp,
    const int8_t* __restrict__ lut_i8,
    int n_chunks32,
    int32_t out_dots[2]
) {
#if FS_OSQ_USE_NEON
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
    const int8x16_t lut = vld1q_s8(lut_i8);
    int32x4_t a0l = vdupq_n_s32(0), a0h = vdupq_n_s32(0);
    int32x4_t a1l = vdupq_n_s32(0), a1h = vdupq_n_s32(0);
    for (int c = 0; c < n_chunks32; ++c) {
        const uint8x16_t raw = vld1q_u8(cp + static_cast<size_t>(c) * 16);
        const int8x16_t d0 = vqtbl1q_s8(lut, vandq_u8(raw, m0f));
        const int8x16_t d1 = vqtbl1q_s8(lut, vshrq_n_u8(raw, 4));
        const int off = c * 32;
        a0l = vdotq_s32(a0l, d0, vld1q_s8(q0 + off));
        a0h = vdotq_s32(a0h, d1, vld1q_s8(q0 + off + 16));
        a1l = vdotq_s32(a1l, d0, vld1q_s8(q1 + off));
        a1h = vdotq_s32(a1h, d1, vld1q_s8(q1 + off + 16));
    }
    out_dots[0] = vaddvq_s32(vaddq_s32(a0l, a0h));
    out_dots[1] = vaddvq_s32(vaddq_s32(a1l, a1h));
#else
    int32_t d0 = 0, d1 = 0;
    for (int c = 0; c < n_chunks32; ++c) {
        const uint8_t* rp = cp + static_cast<size_t>(c) * 16;
        const int off = c * 32;
        for (int lane = 0; lane < 16; ++lane) {
            const uint8_t b = rp[lane];
            const int32_t lo = static_cast<int32_t>(lut_i8[b & 0x0Fu]);
            const int32_t hi = static_cast<int32_t>(lut_i8[b >> 4]);
            d0 += lo * static_cast<int32_t>(q0[off + lane]) + hi * static_cast<int32_t>(q0[off + 16 + lane]);
            d1 += lo * static_cast<int32_t>(q1[off + lane]) + hi * static_cast<int32_t>(q1[off + 16 + lane]);
        }
    }
    out_dots[0] = d0;
    out_dots[1] = d1;
#endif
}

// 8-accumulator SDOT ntq_4b_dot_4q (independent lo/hi accumulators break RAW vdotq_s32 chains; bit-exact int32 sum).
static inline void ntq_4b_dot_4q(
    const int8_t* __restrict__ q0,
    const int8_t* __restrict__ q1,
    const int8_t* __restrict__ q2,
    const int8_t* __restrict__ q3,
    const uint8_t* __restrict__ cp,
    const int8_t* __restrict__ lut_i8,
    int n_chunks32,
    int32_t out_dots[4]
) {
#if FS_OSQ_USE_NEON
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
    const int8x16_t lut = vld1q_s8(lut_i8);
    int32x4_t a0l = vdupq_n_s32(0), a0h = vdupq_n_s32(0);
    int32x4_t a1l = vdupq_n_s32(0), a1h = vdupq_n_s32(0);
    int32x4_t a2l = vdupq_n_s32(0), a2h = vdupq_n_s32(0);
    int32x4_t a3l = vdupq_n_s32(0), a3h = vdupq_n_s32(0);
    for (int c = 0; c < n_chunks32; ++c) {
        const uint8x16_t raw = vld1q_u8(cp + static_cast<size_t>(c) * 16);
        const int8x16_t d0 = vqtbl1q_s8(lut, vandq_u8(raw, m0f));
        const int8x16_t d1 = vqtbl1q_s8(lut, vshrq_n_u8(raw, 4));
        const int off = c * 32;
        a0l = vdotq_s32(a0l, d0, vld1q_s8(q0 + off));
        a0h = vdotq_s32(a0h, d1, vld1q_s8(q0 + off + 16));
        a1l = vdotq_s32(a1l, d0, vld1q_s8(q1 + off));
        a1h = vdotq_s32(a1h, d1, vld1q_s8(q1 + off + 16));
        a2l = vdotq_s32(a2l, d0, vld1q_s8(q2 + off));
        a2h = vdotq_s32(a2h, d1, vld1q_s8(q2 + off + 16));
        a3l = vdotq_s32(a3l, d0, vld1q_s8(q3 + off));
        a3h = vdotq_s32(a3h, d1, vld1q_s8(q3 + off + 16));
    }
    out_dots[0] = vaddvq_s32(vaddq_s32(a0l, a0h));
    out_dots[1] = vaddvq_s32(vaddq_s32(a1l, a1h));
    out_dots[2] = vaddvq_s32(vaddq_s32(a2l, a2h));
    out_dots[3] = vaddvq_s32(vaddq_s32(a3l, a3h));
#else
    int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    for (int c = 0; c < n_chunks32; ++c) {
        const uint8_t* rp = cp + static_cast<size_t>(c) * 16;
        const int off = c * 32;
        for (int lane = 0; lane < 16; ++lane) {
            const uint8_t b = rp[lane];
            const int32_t lo = static_cast<int32_t>(lut_i8[b & 0x0Fu]);
            const int32_t hi = static_cast<int32_t>(lut_i8[b >> 4]);
            d0 += lo * static_cast<int32_t>(q0[off + lane]) + hi * static_cast<int32_t>(q0[off + 16 + lane]);
            d1 += lo * static_cast<int32_t>(q1[off + lane]) + hi * static_cast<int32_t>(q1[off + 16 + lane]);
            d2 += lo * static_cast<int32_t>(q2[off + lane]) + hi * static_cast<int32_t>(q2[off + 16 + lane]);
            d3 += lo * static_cast<int32_t>(q3[off + lane]) + hi * static_cast<int32_t>(q3[off + 16 + lane]);
        }
    }
    out_dots[0] = d0;
    out_dots[1] = d1;
    out_dots[2] = d2;
    out_dots[3] = d3;
#endif
}

// Structured `.vpack v3` rotations (`fs-tae7`): unscaled Sylvester butterflies plus one final scale.
// Only IEEE add/sub/mul in a fixed order, so every ISA and thread count produces the same bits.
static inline void osq_fwht_unscaled(float* __restrict__ a, int n) {
    int h = 1;
    if (n >= 4) {
        // Stages h=1 and h=2 fused per group of 4 (same operations and order as two radix-2 passes).
        for (int i = 0; i < n; i += 4) {
            const float s01 = a[i] + a[i + 1];
            const float d01 = a[i] - a[i + 1];
            const float s23 = a[i + 2] + a[i + 3];
            const float d23 = a[i + 2] - a[i + 3];
            a[i] = s01 + s23;
            a[i + 1] = d01 + d23;
            a[i + 2] = s01 - s23;
            a[i + 3] = d01 - d23;
        }
        h = 4;
    }
    for (; h < n; h <<= 1) {
        for (int i = 0; i < n; i += h << 1) {
            float* __restrict__ lo = a + i;
            float* __restrict__ hi = a + i + h;
            for (int j = 0; j < h; ++j) {
                const float u = lo[j];
                const float v = hi[j];
                lo[j] = u + v;
                hi[j] = u - v;
            }
        }
    }
}

// Signed Paley `H_12` (`QR mod 11 = {1, 3, 4, 5, 9}`), identical to `_paley_h12_unscaled_np`.
static constexpr bool osq_paley_plus(int r, int c) {
    if (r == 0 || c == 0) return true;
    const int t = ((c - r) % 11 + 11) % 11;
    return t == 1 || t == 3 || t == 4 || t == 5 || t == 9;
}

struct OsqPaleySigns {
    bool plus[12][12];
    constexpr OsqPaleySigns() : plus{} {
        for (int r = 0; r < 12; ++r) {
            for (int c = 0; c < 12; ++c) plus[r][c] = osq_paley_plus(r, c);
        }
    }
};
static constexpr OsqPaleySigns kOsqPaley{};

// Mix the 12 blocks of one row in place: out_i = scale * sum_k H12[i][k] * y_k, in k order, W columns at a time.
template <int W>
static inline void osq_paley_h12_mix(float* __restrict__ row, int m, float scale) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    float buf[12][W];
    float acc[W];
    for (int j0 = 0; j0 < m; j0 += W) {
        for (int k = 0; k < 12; ++k) {
            for (int j = 0; j < W; ++j) buf[k][j] = row[k * m + j0 + j];
        }
        for (int i = 0; i < 12; ++i) {
            for (int j = 0; j < W; ++j) acc[j] = buf[0][j];
            for (int k = 1; k < 12; ++k) {
                if (kOsqPaley.plus[i][k]) {
                    for (int j = 0; j < W; ++j) acc[j] += buf[k][j];
                } else {
                    for (int j = 0; j < W; ++j) acc[j] -= buf[k][j];
                }
            }
            for (int j = 0; j < W; ++j) {
                const float v = acc[j] * scale;
                row[i * m + j0 + j] = v + 0.0f;  // canonicalize -0.0 for the zero-norm sentinel
            }
        }
    }
}

// Householder `Q_3 = I_3 - (2/3) 11^T` across the 3 blocks, after the per-block `1/sqrt(m)` scale.
static inline void osq_q3_mix(float* __restrict__ row, int m, float inv_sqrt_m) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const float c = static_cast<float>(-2.0 / 3.0);
    for (int j = 0; j < m; ++j) {
        const float y0 = row[j] * inv_sqrt_m;
        const float y1 = row[m + j] * inv_sqrt_m;
        const float y2 = row[2 * m + j] * inv_sqrt_m;
        const float s = ((y0 + y1) + y2) * c;
        row[j] = (y0 + s) + 0.0f;
        row[m + j] = (y1 + s) + 0.0f;
        row[2 * m + j] = (y2 + s) + 0.0f;
    }
}

}  // namespace

extern "C" {

// Exact FP32 OSQ-2b dense score matrix [Q, N].
__attribute__((visibility("default"))) void fast_osq_2b_score_dense(
    const float* __restrict__ q_rot,
    const float* __restrict__ q_const,
    const uint8_t* __restrict__ blk_packed,
    const uint16_t* __restrict__ sb_f16,
    int Q, int N, int D, int max_threads,
    const uint64_t* __restrict__ allow_bitset, int bitset_words,
    float* __restrict__ out_scores
) {
    if (Q <= 0 || N <= 0) return;
    const int M = D / 2;
    const int M_pairs = D / 4;
    const int n_blocks = (N + 31) / 32;
    const int workers = detect_worker_threads(max_threads);

    std::vector<uint8_t> q_bad(static_cast<size_t>(Q), 0u);
    std::vector<float> luts(static_cast<size_t>(Q) * static_cast<size_t>(M) * 16);
    for (int qi = 0; qi < Q; ++qi) {
        const float* qr = q_rot + static_cast<size_t>(qi) * D;
        if (osq_query_is_bad(qr, D, q_const[qi])) {
            q_bad[qi] = 1u;
        } else {
            build_osq_2b_f32_lut(qr, M, luts.data() + static_cast<size_t>(qi) * static_cast<size_t>(M) * 16);
        }
    }

    auto score_q_block = [&](int qi, int b) {
        float* dst = out_scores + static_cast<size_t>(qi) * N;
        const int d0 = b * 32;
        const int lim = std::min(32, N - d0);
        const uint32_t mask = osq_block32_mask(allow_bitset, bitset_words, b, lim);
        if (mask == 0u) {
            for (int j = 0; j < lim; ++j) dst[d0 + j] = -1e30f;
            return;
        }
        if (q_bad[qi]) {
            const float qnan = std::numeric_limits<float>::quiet_NaN();
            for (int j = 0; j < lim; ++j) {
                dst[d0 + j] = ((mask >> j) & 1u) ? qnan : -1e30f;
            }
            return;
        }
        const float* lut_q = luts.data() + static_cast<size_t>(qi) * static_cast<size_t>(M) * 16;
        const uint8_t* bp = blk_packed + static_cast<size_t>(b) * static_cast<size_t>(M_pairs) * 32;
        float acc[32] = {};
        for (int mp = 0; mp < M_pairs; ++mp) {
            const float* ll = lut_q + static_cast<size_t>(2 * mp) * 16;
            const float* lh = lut_q + static_cast<size_t>(2 * mp + 1) * 16;
            const uint8_t* row = bp + static_cast<size_t>(mp) * 32;
            for (int j = 0; j < lim; ++j) {
                const uint8_t c = row[j];
                acc[j] += ll[c & 0x0Fu] + lh[c >> 4];
            }
        }
        const float qc = q_const[qi];
        for (int j = 0; j < lim; ++j) {
            if (((mask >> j) & 1u) == 0u) {
                dst[d0 + j] = -1e30f;
                continue;
            }
            const int id = d0 + j;
            dst[id] = finalize_osq_doc_score(
                qc, acc[j],
                sb_f16[static_cast<size_t>(id) * 2 + 0],
                sb_f16[static_cast<size_t>(id) * 2 + 1],
                false
            );
        }
    };

    const int n_doc_tasks = std::min(workers, std::max(1, n_blocks / 8));
    if (workers > 1 && (Q >= workers || Q > n_doc_tasks)) {
        const int n_tasks = std::min(workers, Q);
        parallel_for_chunks(n_tasks, [&](int tid) {
            const int q0 = (tid * Q) / n_tasks;
            const int q1 = ((tid + 1) * Q) / n_tasks;
            for (int qi = q0; qi < q1; ++qi) {
                for (int b = 0; b < n_blocks; ++b) score_q_block(qi, b);
            }
        });
    } else {
        parallel_for_chunks(n_doc_tasks, [&](int tid) {
            const int b0 = (tid * n_blocks) / n_doc_tasks;
            const int b1 = ((tid + 1) * n_blocks) / n_doc_tasks;
            for (int qi = 0; qi < Q; ++qi) {
                for (int b = b0; b < b1; ++b) score_q_block(qi, b);
            }
        });
    }
}

// 4-query-tiled 2D-pair vqtbl1q_u8 OSQ-2b FastScan Top-K + optional exact FP32 polish + allow_bitset block skipping.
__attribute__((visibility("default"))) void fast_osq_2b_topk_fastscan(
    const float* __restrict__ q_rot,
    const float* __restrict__ q_const,
    const uint8_t* __restrict__ blk_packed,
    const uint16_t* __restrict__ sb_f16,
    int Q, int N, int D, int top_k, int polish_extra, int max_threads,
    const uint64_t* __restrict__ allow_bitset, int bitset_words,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_scores
) {
    if (Q <= 0 || top_k <= 0) return;
    auto fill_empty = [&]() {
        for (int qi = 0; qi < Q; ++qi) {
            for (int k = 0; k < top_k; ++k) {
                out_ids[static_cast<size_t>(qi) * top_k + k] = -1;
                out_scores[static_cast<size_t>(qi) * top_k + k] = -1e30f;
            }
        }
    };
    if (N <= 0) {
        fill_empty();
        return;
    }

    const int M = D / 2;
    const int M_pairs = D / 4;
    const int n_blocks = (N + 31) / 32;
    const int workers = detect_worker_threads(max_threads);
    const int eff_k = std::min(top_k, N);
    const bool do_polish = (polish_extra > 0);
    const int heap_cap = do_polish ? std::min(N, eff_k + polish_extra) : eff_k;

    // Pre-filter active 32-doc blocks when allow_bitset is supplied (O(1) empty-block skip!).
    const bool has_filter = (allow_bitset != nullptr);
    std::vector<int32_t> active_blks;
    std::vector<uint32_t> active_masks;
    int scan_blocks = n_blocks;
    if (has_filter) {
        active_blks.reserve(static_cast<size_t>(n_blocks));
        active_masks.reserve(static_cast<size_t>(n_blocks));
        for (int b = 0; b < n_blocks; ++b) {
            const int lim = std::min(32, N - b * 32);
            const uint32_t mask = osq_block32_mask(allow_bitset, bitset_words, b, lim);
            if (mask == 0u) continue;
            active_blks.push_back(b);
            active_masks.push_back(mask);
        }
        scan_blocks = static_cast<int>(active_blks.size());
        if (scan_blocks == 0) {
            fill_empty();
            return;
        }
    }

    // Build 7-bit quantized LUTs [Q, M, 16] (+ optional exact FP32 LUTs for Stage-1b polish).
    std::vector<uint8_t> luts(static_cast<size_t>(Q) * static_cast<size_t>(M) * 16, 0u);
    std::vector<float> f32_luts;
    if (do_polish) f32_luts.resize(static_cast<size_t>(Q) * static_cast<size_t>(M) * 16, 0.0f);
    std::vector<float> lut_scale(static_cast<size_t>(Q), 0.0f);
    std::vector<float> lut_bias(static_cast<size_t>(Q), 0.0f);
    std::vector<uint8_t> q_bad(static_cast<size_t>(Q), 0u);

    std::vector<float> tmp_lut(static_cast<size_t>(M) * 16);
    std::vector<float> smin(static_cast<size_t>(M));
    for (int qi = 0; qi < Q; ++qi) {
        const float* qr = q_rot + static_cast<size_t>(qi) * D;
        if (osq_query_is_bad(qr, D, q_const[qi])) {
            q_bad[qi] = 1u;
            continue;
        }
        float* cur_f32 = do_polish
            ? (f32_luts.data() + static_cast<size_t>(qi) * static_cast<size_t>(M) * 16)
            : tmp_lut.data();
        build_osq_2b_f32_lut(qr, M, cur_f32);

        float sum_min = 0.0f;
        float max_span = 0.0f;
        for (int m = 0; m < M; ++m) {
            const float* row = cur_f32 + static_cast<size_t>(m) * 16;
            float mn = row[0], mx = row[0];
            for (int j = 1; j < 16; ++j) {
                if (row[j] < mn) mn = row[j];
                if (row[j] > mx) mx = row[j];
            }
            smin[m] = mn;
            sum_min += mn;
            const float sp = mx - mn;
            if (sp > max_span) max_span = sp;
        }
        const float eff_span = (max_span > 1e-12f) ? max_span : 1.0f;
        const float sc = (max_span > 1e-12f) ? (eff_span / 127.0f) : 0.0f;
        const float inv_sc = (max_span > 1e-12f) ? (127.0f / eff_span) : 0.0f;
        lut_scale[qi] = sc;
        lut_bias[qi] = sum_min;
        uint8_t* dst = luts.data() + static_cast<size_t>(qi) * static_cast<size_t>(M) * 16;
        for (int m = 0; m < M; ++m) {
            const float mn = smin[m];
            const float* row = cur_f32 + static_cast<size_t>(m) * 16;
            for (int j = 0; j < 16; ++j) {
                const int qv = static_cast<int>(std::lround((row[j] - mn) * inv_sc));
                dst[static_cast<size_t>(m) * 16 + j] = static_cast<uint8_t>(std::max(0, std::min(127, qv)));
            }
        }
    }

    auto finalize_query_heap = [&](int qi, OsqMinTopK& h) {
        int32_t* oi = out_ids + static_cast<size_t>(qi) * top_k;
        float* os = out_scores + static_cast<size_t>(qi) * top_k;
        if (q_bad[qi] || h.size == 0) {
            for (int k = 0; k < top_k; ++k) {
                oi[k] = -1;
                os[k] = -1e30f;
            }
            return;
        }
        if (do_polish) {
            const float* lut_f = f32_luts.data() + static_cast<size_t>(qi) * static_cast<size_t>(M) * 16;
            const float qc = q_const[qi];
            int write_pos = 0;
            for (int i = 0; i < h.size; ++i) {
                const int32_t doc_id = h.buf[i].id;
                const float exact_dot = eval_osq_2b_exact_doc(lut_f, blk_packed, M_pairs, doc_id);
                const float exact_sc = finalize_osq_doc_score(
                    qc, exact_dot,
                    sb_f16[static_cast<size_t>(doc_id) * 2 + 0],
                    sb_f16[static_cast<size_t>(doc_id) * 2 + 1],
                    false
                );
                if (!std::isnan(exact_sc)) {
                    h.buf[write_pos++] = OsqScoreId{exact_sc, doc_id};
                }
            }
            h.size = write_pos;
        }
        h.finalize(oi, os, top_k);
    };

    auto push_block_scores_1q = [&](int qi, int b, uint32_t mask, const uint32_t acc[32], OsqMinTopK& h) {
        if (q_bad[qi]) return;
        const int d0 = b * 32;
        const int lim = std::min(32, N - d0);
        const float lsc = lut_scale[qi];
        const float lbi = lut_bias[qi];
        const float qc = q_const[qi];
        if (!has_filter) {
            for (int j = 0; j < lim; ++j) {
                const int id = d0 + j;
                const float sc = osq_fp16_to_f32(sb_f16[static_cast<size_t>(id) * 2 + 0]);
                const float bi = osq_fp16_to_f32(sb_f16[static_cast<size_t>(id) * 2 + 1]);
                if (std::isnan(sc) || std::isnan(bi)) continue;
                const float tot = (bi > 0.0f) ? 0.0f : (qc + (lbi + lsc * static_cast<float>(acc[j])) * sc + bi);
                if (h.size < h.cap || tot >= h.thresh) h.push(tot, id);
            }
        } else {
            uint32_t m = mask;
            while (m != 0u) {
                const int j = __builtin_ctz(m);
                m &= (m - 1u);
                const int id = d0 + j;
                const float sc = osq_fp16_to_f32(sb_f16[static_cast<size_t>(id) * 2 + 0]);
                const float bi = osq_fp16_to_f32(sb_f16[static_cast<size_t>(id) * 2 + 1]);
                if (std::isnan(sc) || std::isnan(bi)) continue;
                const float tot = (bi > 0.0f) ? 0.0f : (qc + (lbi + lsc * static_cast<float>(acc[j])) * sc + bi);
                if (h.size < h.cap || tot >= h.thresh) h.push(tot, id);
            }
        }
    };

    auto eval_q_slice_blocks = [&](int q0, int q1, int sb0, int sb1, OsqMinTopK* heaps_q0, uint32_t acc4[4][32]) {
        int qi = q0;
        for (; qi + 4 <= q1; qi += 4) {
            const int lq = qi - q0;
            const bool bad0 = q_bad[qi + 0] != 0u;
            const bool bad1 = q_bad[qi + 1] != 0u;
            const bool bad2 = q_bad[qi + 2] != 0u;
            const bool bad3 = q_bad[qi + 3] != 0u;
            if (bad0 && bad1 && bad2 && bad3) continue;
            const uint8_t* lq0 = luts.data() + static_cast<size_t>(qi + 0) * static_cast<size_t>(M) * 16;
            const uint8_t* lq1 = luts.data() + static_cast<size_t>(qi + 1) * static_cast<size_t>(M) * 16;
            const uint8_t* lq2 = luts.data() + static_cast<size_t>(qi + 2) * static_cast<size_t>(M) * 16;
            const uint8_t* lq3 = luts.data() + static_cast<size_t>(qi + 3) * static_cast<size_t>(M) * 16;
            const float lsc0 = lut_scale[qi + 0], lbi0 = lut_bias[qi + 0], qco0 = q_const[qi + 0];
            const float lsc1 = lut_scale[qi + 1], lbi1 = lut_bias[qi + 1], qco1 = q_const[qi + 1];
            const float lsc2 = lut_scale[qi + 2], lbi2 = lut_bias[qi + 2], qco2 = q_const[qi + 2];
            const float lsc3 = lut_scale[qi + 3], lbi3 = lut_bias[qi + 3], qco3 = q_const[qi + 3];
            OsqMinTopK h0 = heaps_q0[lq + 0];
            OsqMinTopK h1 = heaps_q0[lq + 1];
            OsqMinTopK h2 = heaps_q0[lq + 2];
            OsqMinTopK h3 = heaps_q0[lq + 3];

            for (int sb_i = sb0; sb_i < sb1; ++sb_i) {
                const int b = has_filter ? active_blks[sb_i] : sb_i;
                const uint8_t* bp = blk_packed + static_cast<size_t>(b) * static_cast<size_t>(M_pairs) * 32;
                if (sb_i + 1 < sb1) {
                    const int nb = has_filter ? active_blks[sb_i + 1] : (sb_i + 1);
                    __builtin_prefetch(blk_packed + static_cast<size_t>(nb) * static_cast<size_t>(M_pairs) * 32, 0, 0);
                }
                osq_2b_fastscan_block_4q(bp, lq0, lq1, lq2, lq3, M_pairs, acc4);

                const int d0 = b * 32;
                const int lim = std::min(32, N - d0);
                if (!has_filter) {
                    for (int j = 0; j < lim; ++j) {
                        const int id = d0 + j;
                        const float sc = osq_fp16_to_f32(sb_f16[static_cast<size_t>(id) * 2 + 0]);
                        const float bi = osq_fp16_to_f32(sb_f16[static_cast<size_t>(id) * 2 + 1]);
                        if (std::isnan(sc) || std::isnan(bi)) continue;
                        const bool zdoc = (bi > 0.0f);
                        if (!bad0) {
                            const float t0 = zdoc ? 0.0f : (qco0 + (lbi0 + lsc0 * static_cast<float>(acc4[0][j])) * sc + bi);
                            if (h0.size < h0.cap || t0 >= h0.thresh) h0.push(t0, id);
                        }
                        if (!bad1) {
                            const float t1 = zdoc ? 0.0f : (qco1 + (lbi1 + lsc1 * static_cast<float>(acc4[1][j])) * sc + bi);
                            if (h1.size < h1.cap || t1 >= h1.thresh) h1.push(t1, id);
                        }
                        if (!bad2) {
                            const float t2 = zdoc ? 0.0f : (qco2 + (lbi2 + lsc2 * static_cast<float>(acc4[2][j])) * sc + bi);
                            if (h2.size < h2.cap || t2 >= h2.thresh) h2.push(t2, id);
                        }
                        if (!bad3) {
                            const float t3 = zdoc ? 0.0f : (qco3 + (lbi3 + lsc3 * static_cast<float>(acc4[3][j])) * sc + bi);
                            if (h3.size < h3.cap || t3 >= h3.thresh) h3.push(t3, id);
                        }
                    }
                } else {
                    uint32_t m = active_masks[sb_i];
                    while (m != 0u) {
                        const int j = __builtin_ctz(m);
                        m &= (m - 1u);
                        const int id = d0 + j;
                        const float sc = osq_fp16_to_f32(sb_f16[static_cast<size_t>(id) * 2 + 0]);
                        const float bi = osq_fp16_to_f32(sb_f16[static_cast<size_t>(id) * 2 + 1]);
                        if (std::isnan(sc) || std::isnan(bi)) continue;
                        const bool zdoc = (bi > 0.0f);
                        if (!bad0) {
                            const float t0 = zdoc ? 0.0f : (qco0 + (lbi0 + lsc0 * static_cast<float>(acc4[0][j])) * sc + bi);
                            if (h0.size < h0.cap || t0 >= h0.thresh) h0.push(t0, id);
                        }
                        if (!bad1) {
                            const float t1 = zdoc ? 0.0f : (qco1 + (lbi1 + lsc1 * static_cast<float>(acc4[1][j])) * sc + bi);
                            if (h1.size < h1.cap || t1 >= h1.thresh) h1.push(t1, id);
                        }
                        if (!bad2) {
                            const float t2 = zdoc ? 0.0f : (qco2 + (lbi2 + lsc2 * static_cast<float>(acc4[2][j])) * sc + bi);
                            if (h2.size < h2.cap || t2 >= h2.thresh) h2.push(t2, id);
                        }
                        if (!bad3) {
                            const float t3 = zdoc ? 0.0f : (qco3 + (lbi3 + lsc3 * static_cast<float>(acc4[3][j])) * sc + bi);
                            if (h3.size < h3.cap || t3 >= h3.thresh) h3.push(t3, id);
                        }
                    }
                }
            }
            heaps_q0[lq + 0] = h0;
            heaps_q0[lq + 1] = h1;
            heaps_q0[lq + 2] = h2;
            heaps_q0[lq + 3] = h3;
        }
        for (; qi + 2 <= q1; qi += 2) {
            const int lq = qi - q0;
            const bool bad0 = q_bad[qi + 0] != 0u;
            const bool bad1 = q_bad[qi + 1] != 0u;
            if (bad0 && bad1) continue;
            const uint8_t* lq0 = luts.data() + static_cast<size_t>(qi + 0) * static_cast<size_t>(M) * 16;
            const uint8_t* lq1 = luts.data() + static_cast<size_t>(qi + 1) * static_cast<size_t>(M) * 16;
            const float lsc0 = lut_scale[qi + 0], lbi0 = lut_bias[qi + 0], qco0 = q_const[qi + 0];
            const float lsc1 = lut_scale[qi + 1], lbi1 = lut_bias[qi + 1], qco1 = q_const[qi + 1];
            OsqMinTopK h0 = heaps_q0[lq + 0];
            OsqMinTopK h1 = heaps_q0[lq + 1];
            uint32_t acc2[2][32];

            for (int sb_i = sb0; sb_i < sb1; ++sb_i) {
                const int b = has_filter ? active_blks[sb_i] : sb_i;
                const uint8_t* bp = blk_packed + static_cast<size_t>(b) * static_cast<size_t>(M_pairs) * 32;
                if (sb_i + 1 < sb1) {
                    const int nb = has_filter ? active_blks[sb_i + 1] : (sb_i + 1);
                    __builtin_prefetch(blk_packed + static_cast<size_t>(nb) * static_cast<size_t>(M_pairs) * 32, 0, 0);
                }
                osq_2b_fastscan_block_2q(bp, lq0, lq1, M_pairs, acc2);

                const int d0 = b * 32;
                const int lim = std::min(32, N - d0);
                if (!has_filter) {
                    for (int j = 0; j < lim; ++j) {
                        const int id = d0 + j;
                        const float sc = osq_fp16_to_f32(sb_f16[static_cast<size_t>(id) * 2 + 0]);
                        const float bi = osq_fp16_to_f32(sb_f16[static_cast<size_t>(id) * 2 + 1]);
                        if (std::isnan(sc) || std::isnan(bi)) continue;
                        const bool zdoc = (bi > 0.0f);
                        if (!bad0) {
                            const float t0 = zdoc ? 0.0f : (qco0 + (lbi0 + lsc0 * static_cast<float>(acc2[0][j])) * sc + bi);
                            if (h0.size < h0.cap || t0 >= h0.thresh) h0.push(t0, id);
                        }
                        if (!bad1) {
                            const float t1 = zdoc ? 0.0f : (qco1 + (lbi1 + lsc1 * static_cast<float>(acc2[1][j])) * sc + bi);
                            if (h1.size < h1.cap || t1 >= h1.thresh) h1.push(t1, id);
                        }
                    }
                } else {
                    uint32_t m = active_masks[sb_i];
                    while (m != 0u) {
                        const int j = __builtin_ctz(m);
                        m &= (m - 1u);
                        const int id = d0 + j;
                        const float sc = osq_fp16_to_f32(sb_f16[static_cast<size_t>(id) * 2 + 0]);
                        const float bi = osq_fp16_to_f32(sb_f16[static_cast<size_t>(id) * 2 + 1]);
                        if (std::isnan(sc) || std::isnan(bi)) continue;
                        const bool zdoc = (bi > 0.0f);
                        if (!bad0) {
                            const float t0 = zdoc ? 0.0f : (qco0 + (lbi0 + lsc0 * static_cast<float>(acc2[0][j])) * sc + bi);
                            if (h0.size < h0.cap || t0 >= h0.thresh) h0.push(t0, id);
                        }
                        if (!bad1) {
                            const float t1 = zdoc ? 0.0f : (qco1 + (lbi1 + lsc1 * static_cast<float>(acc2[1][j])) * sc + bi);
                            if (h1.size < h1.cap || t1 >= h1.thresh) h1.push(t1, id);
                        }
                    }
                }
            }
            heaps_q0[lq + 0] = h0;
            heaps_q0[lq + 1] = h1;
        }
        for (; qi < q1; ++qi) {
            if (q_bad[qi]) continue;
            OsqMinTopK h = heaps_q0[qi - q0];
            const uint8_t* lut_q = luts.data() + static_cast<size_t>(qi) * static_cast<size_t>(M) * 16;
            for (int sb_i = sb0; sb_i < sb1; ++sb_i) {
                const int b = has_filter ? active_blks[sb_i] : sb_i;
                const uint8_t* bp = blk_packed + static_cast<size_t>(b) * static_cast<size_t>(M_pairs) * 32;
                if (sb_i + 1 < sb1) {
                    const int nb = has_filter ? active_blks[sb_i + 1] : (sb_i + 1);
                    __builtin_prefetch(blk_packed + static_cast<size_t>(nb) * static_cast<size_t>(M_pairs) * 32, 0, 0);
                }
                osq_2b_fastscan_block_1q(bp, lut_q, M_pairs, acc4[0]);
                push_block_scores_1q(qi, b, has_filter ? active_masks[sb_i] : 0xFFFFFFFFu, acc4[0], h);
            }
            heaps_q0[qi - q0] = h;
        }
    };

    const int n_qgroups = (Q + 3) / 4;
    const int n_doc_tasks = std::min(workers, std::max(1, scan_blocks / 16));
    const uint64_t corpus_bytes = static_cast<uint64_t>(scan_blocks) * static_cast<uint64_t>(M_pairs) * 32ULL;
    const bool exceeds_slc = (corpus_bytes > kOsqSlcBytes);
    const bool heap_merge_ok = (
        static_cast<uint64_t>(n_doc_tasks) * static_cast<uint64_t>(Q) * static_cast<uint64_t>(heap_cap)
        <= kOsqMaxDocShardHeapElems
    );
    const bool use_qgroup_par = (
        workers > 1
        && ((n_qgroups >= workers && (!exceeds_slc || !heap_merge_ok || n_qgroups > workers * 2))
            || (n_doc_tasks < workers && n_qgroups > n_doc_tasks))
    );

    if (use_qgroup_par) {
        const int n_tasks = std::min(workers, n_qgroups);
        parallel_for_chunks(n_tasks, [&](int tid) {
            const int g0 = (tid * n_qgroups) / n_tasks;
            const int g1 = ((tid + 1) * n_qgroups) / n_tasks;
            const int q0 = g0 * 4;
            const int q1 = std::min(Q, g1 * 4);
            const int q_cnt = q1 - q0;
            if (q_cnt <= 0) return;
            uint32_t acc4[4][32];
            if (exceeds_slc && q_cnt > 4) {
                std::vector<OsqScoreId> hbuf(static_cast<size_t>(q_cnt) * heap_cap);
                std::vector<OsqMinTopK> hs(static_cast<size_t>(q_cnt));
                for (int u = 0; u < q_cnt; ++u) hs[u].init(hbuf.data() + static_cast<size_t>(u) * heap_cap, heap_cap);
                for (int t0 = 0; t0 < scan_blocks; t0 += kOsqBlkTile) {
                    const int t1 = std::min(scan_blocks, t0 + kOsqBlkTile);
                    eval_q_slice_blocks(q0, q1, t0, t1, hs.data(), acc4);
                }
                for (int u = 0; u < q_cnt; ++u) finalize_query_heap(q0 + u, hs[u]);
            } else {
                std::vector<OsqScoreId> hbuf(static_cast<size_t>(4) * heap_cap);
                for (int g = g0; g < g1; ++g) {
                    const int qb = g * 4;
                    const int qc_cnt = std::min(4, Q - qb);
                    OsqMinTopK hs[4];
                    for (int u = 0; u < qc_cnt; ++u) hs[u].init(hbuf.data() + static_cast<size_t>(u) * heap_cap, heap_cap);
                    eval_q_slice_blocks(qb, qb + qc_cnt, 0, scan_blocks, hs, acc4);
                    for (int u = 0; u < qc_cnt; ++u) finalize_query_heap(qb + u, hs[u]);
                }
            }
        });
        return;
    }

    // Doc-sharded across all workers (keeps all workers busy when n_qgroups < workers, and
    // tiles blocks into L2-resident strips when corpus exceeds 16 MiB SLC).
    const uint64_t shard_bytes = corpus_bytes / static_cast<uint64_t>(std::max(1, n_doc_tasks));
    const bool use_l2_tile = exceeds_slc && (Q > 4) && (n_qgroups >= workers || shard_bytes > kOsqSlcBytes);
    std::vector<OsqScoreId> flat_h(static_cast<size_t>(n_doc_tasks) * static_cast<size_t>(Q) * heap_cap);
    std::vector<int> flat_sz(static_cast<size_t>(n_doc_tasks) * static_cast<size_t>(Q), 0);
    parallel_for_chunks(n_doc_tasks, [&](int tid) {
        const int sb0 = (tid * scan_blocks) / n_doc_tasks;
        const int sb1 = ((tid + 1) * scan_blocks) / n_doc_tasks;
        uint32_t acc4[4][32];
        OsqMinTopK small_hs[4];
        std::vector<OsqMinTopK> dyn_hs;
        OsqMinTopK* hs = small_hs;
        if (Q > 4) {
            dyn_hs.resize(static_cast<size_t>(Q));
            hs = dyn_hs.data();
        }
        for (int qi = 0; qi < Q; ++qi) {
            hs[qi].init(flat_h.data() + (static_cast<size_t>(tid) * Q + qi) * heap_cap, heap_cap);
        }
        if (use_l2_tile) {
            for (int t0 = sb0; t0 < sb1; t0 += kOsqBlkTile) {
                const int t1 = std::min(sb1, t0 + kOsqBlkTile);
                eval_q_slice_blocks(0, Q, t0, t1, hs, acc4);
            }
        } else {
            eval_q_slice_blocks(0, Q, sb0, sb1, hs, acc4);
        }
        for (int qi = 0; qi < Q; ++qi) flat_sz[static_cast<size_t>(tid) * Q + qi] = hs[qi].size;
    });

    std::vector<OsqScoreId> m_buf(static_cast<size_t>(heap_cap));
    for (int qi = 0; qi < Q; ++qi) {
        OsqMinTopK mh;
        mh.init(m_buf.data(), heap_cap);
        for (int t = 0; t < n_doc_tasks; ++t) {
            const OsqScoreId* src = flat_h.data() + (static_cast<size_t>(t) * Q + qi) * heap_cap;
            const int sz = flat_sz[static_cast<size_t>(t) * Q + qi];
            for (int j = 0; j < sz; ++j) mh.push(src[j].score, src[j].id);
        }
        finalize_query_heap(qi, mh);
    }
}

// OSQ-4b SDOT dense score matrix [Q, N] (bit-exact int32 dot product across NEON & portable C++).
__attribute__((visibility("default"))) void fast_osq_4b_score_dense(
    const int8_t* __restrict__ q_i8,
    const float* __restrict__ q_scale,
    const float* __restrict__ q_sum_i8,
    const float* __restrict__ q_const,
    const uint8_t* __restrict__ q_bad,
    const uint8_t* __restrict__ codes_4b,
    const uint16_t* __restrict__ sb_f16,
    int Q, int N, int D, int max_threads,
    const uint64_t* __restrict__ allow_bitset, int bitset_words,
    float* __restrict__ out_scores
) {
    if (Q <= 0 || N <= 0) return;
    const int row_bytes = D / 2;
    const int n_chunks32 = D / 32;
    const int workers = detect_worker_threads(max_threads);

    auto score_q_range = [&](int q0, int q1, int d0, int d1) {
        int qi = q0;
        for (; qi + 4 <= q1; qi += 4) {
            const int8_t* p0 = q_i8 + static_cast<size_t>(qi + 0) * D;
            const int8_t* p1 = q_i8 + static_cast<size_t>(qi + 1) * D;
            const int8_t* p2 = q_i8 + static_cast<size_t>(qi + 2) * D;
            const int8_t* p3 = q_i8 + static_cast<size_t>(qi + 3) * D;
            const float qs0 = 2.0f * q_scale[qi + 0], qs1 = 2.0f * q_scale[qi + 1];
            const float qs2 = 2.0f * q_scale[qi + 2], qs3 = 2.0f * q_scale[qi + 3];
            const float qsub0 = q_sum_i8[qi + 0], qsub1 = q_sum_i8[qi + 1];
            const float qsub2 = q_sum_i8[qi + 2], qsub3 = q_sum_i8[qi + 3];
            const float qc0 = q_const[qi + 0], qc1 = q_const[qi + 1];
            const float qc2 = q_const[qi + 2], qc3 = q_const[qi + 3];
            const bool b0 = q_bad[qi + 0] != 0u, b1 = q_bad[qi + 1] != 0u;
            const bool b2 = q_bad[qi + 2] != 0u, b3 = q_bad[qi + 3] != 0u;
            float* o0 = out_scores + static_cast<size_t>(qi + 0) * N;
            float* o1 = out_scores + static_cast<size_t>(qi + 1) * N;
            float* o2 = out_scores + static_cast<size_t>(qi + 2) * N;
            float* o3 = out_scores + static_cast<size_t>(qi + 3) * N;

            for (int n = d0; n < d1; ++n) {
                if (!osq_bit_allowed(allow_bitset, bitset_words, n)) {
                    o0[n] = -1e30f; o1[n] = -1e30f; o2[n] = -1e30f; o3[n] = -1e30f;
                    continue;
                }
                const uint8_t* cp = codes_4b + static_cast<size_t>(n) * row_bytes;
                if (n + 2 < d1) __builtin_prefetch(codes_4b + static_cast<size_t>(n + 2) * row_bytes, 0, 0);
                int32_t dots[4];
                osq_4b_dot_4q(p0, p1, p2, p3, cp, n_chunks32, dots);
                const uint16_t sc_b = sb_f16[static_cast<size_t>(n) * 2 + 0];
                const uint16_t bi_b = sb_f16[static_cast<size_t>(n) * 2 + 1];
                o0[n] = finalize_osq_doc_score(qc0, static_cast<float>(dots[0]) * qs0 - qsub0, sc_b, bi_b, b0);
                o1[n] = finalize_osq_doc_score(qc1, static_cast<float>(dots[1]) * qs1 - qsub1, sc_b, bi_b, b1);
                o2[n] = finalize_osq_doc_score(qc2, static_cast<float>(dots[2]) * qs2 - qsub2, sc_b, bi_b, b2);
                o3[n] = finalize_osq_doc_score(qc3, static_cast<float>(dots[3]) * qs3 - qsub3, sc_b, bi_b, b3);
            }
        }
        for (; qi + 2 <= q1; qi += 2) {
            const int8_t* p0 = q_i8 + static_cast<size_t>(qi + 0) * D;
            const int8_t* p1 = q_i8 + static_cast<size_t>(qi + 1) * D;
            const float qs0 = 2.0f * q_scale[qi + 0], qs1 = 2.0f * q_scale[qi + 1];
            const float qsub0 = q_sum_i8[qi + 0], qsub1 = q_sum_i8[qi + 1];
            const float qc0 = q_const[qi + 0], qc1 = q_const[qi + 1];
            const bool b0 = q_bad[qi + 0] != 0u, b1 = q_bad[qi + 1] != 0u;
            float* o0 = out_scores + static_cast<size_t>(qi + 0) * N;
            float* o1 = out_scores + static_cast<size_t>(qi + 1) * N;

            for (int n = d0; n < d1; ++n) {
                if (!osq_bit_allowed(allow_bitset, bitset_words, n)) {
                    o0[n] = -1e30f; o1[n] = -1e30f;
                    continue;
                }
                const uint8_t* cp = codes_4b + static_cast<size_t>(n) * row_bytes;
                if (n + 2 < d1) __builtin_prefetch(codes_4b + static_cast<size_t>(n + 2) * row_bytes, 0, 0);
                int32_t dots[2];
                osq_4b_dot_2q(p0, p1, cp, n_chunks32, dots);
                const uint16_t sc_b = sb_f16[static_cast<size_t>(n) * 2 + 0];
                const uint16_t bi_b = sb_f16[static_cast<size_t>(n) * 2 + 1];
                o0[n] = finalize_osq_doc_score(qc0, static_cast<float>(dots[0]) * qs0 - qsub0, sc_b, bi_b, b0);
                o1[n] = finalize_osq_doc_score(qc1, static_cast<float>(dots[1]) * qs1 - qsub1, sc_b, bi_b, b1);
            }
        }
        for (; qi < q1; ++qi) {
            const int8_t* p0 = q_i8 + static_cast<size_t>(qi) * D;
            const float qs0 = 2.0f * q_scale[qi];
            const float qsub0 = q_sum_i8[qi];
            const float qc0 = q_const[qi];
            const bool b0 = q_bad[qi] != 0u;
            float* o0 = out_scores + static_cast<size_t>(qi) * N;
            for (int n = d0; n < d1; ++n) {
                if (!osq_bit_allowed(allow_bitset, bitset_words, n)) {
                    o0[n] = -1e30f;
                    continue;
                }
                const uint8_t* cp = codes_4b + static_cast<size_t>(n) * row_bytes;
                if (n + 2 < d1) __builtin_prefetch(codes_4b + static_cast<size_t>(n + 2) * row_bytes, 0, 0);
                const int32_t dot = b0 ? 0 : osq_4b_dot_1q(p0, cp, n_chunks32);
                o0[n] = finalize_osq_doc_score(
                    qc0, static_cast<float>(dot) * qs0 - qsub0,
                    sb_f16[static_cast<size_t>(n) * 2 + 0],
                    sb_f16[static_cast<size_t>(n) * 2 + 1],
                    b0
                );
            }
        }
    };

    const int n_qgroups = (Q + 3) / 4;
    const int n_doc_tasks = std::min(workers, std::max(1, N / 1024));
    const uint64_t corpus_bytes = static_cast<uint64_t>(N) * static_cast<uint64_t>(row_bytes);
    const bool exceeds_slc = (corpus_bytes > kOsqSlcBytes);
    const bool use_qgroup_par = (
        workers > 1
        && ((n_qgroups >= workers && !exceeds_slc)
            || (n_doc_tasks < workers && n_qgroups > n_doc_tasks))
    );

    if (use_qgroup_par) {
        const int n_tasks = std::min(workers, n_qgroups);
        parallel_for_chunks(n_tasks, [&](int tid) {
            const int g0 = (tid * n_qgroups) / n_tasks;
            const int g1 = ((tid + 1) * n_qgroups) / n_tasks;
            score_q_range(g0 * 4, std::min(Q, g1 * 4), 0, N);
        });
    } else {
        const uint64_t shard_bytes = corpus_bytes / static_cast<uint64_t>(std::max(1, n_doc_tasks));
        const bool use_l2_tile = exceeds_slc && (Q > 4) && (n_qgroups >= workers || shard_bytes > kOsqSlcBytes);
        parallel_for_chunks(n_doc_tasks, [&](int tid) {
            const int raw_d0 = static_cast<int>((static_cast<int64_t>(tid) * N) / n_doc_tasks);
            const int raw_d1 = static_cast<int>((static_cast<int64_t>(tid + 1) * N) / n_doc_tasks);
            const int d0 = (tid == 0) ? 0 : (raw_d0 & ~15);
            const int d1 = (tid + 1 == n_doc_tasks) ? N : (raw_d1 & ~15);
            if (d0 >= d1) return;
            if (use_l2_tile) {
                for (int t0 = d0; t0 < d1; t0 += kOsqDocTile) {
                    const int t1 = std::min(d1, t0 + kOsqDocTile);
                    score_q_range(0, Q, t0, t1);
                }
            } else {
                score_q_range(0, Q, d0, d1);
            }
        });
    }
}

// 4-query-tiled NEON vdotq_s32 / portable SDOT OSQ-4b Top-K + allow_bitset 64-doc word skipping.
__attribute__((visibility("default"))) void fast_osq_4b_topk_sdot(
    const int8_t* __restrict__ q_i8,
    const float* __restrict__ q_scale,
    const float* __restrict__ q_sum_i8,
    const float* __restrict__ q_const,
    const uint8_t* __restrict__ q_bad,
    const uint8_t* __restrict__ codes_4b,
    const uint16_t* __restrict__ sb_f16,
    int Q, int N, int D, int top_k, int max_threads,
    const uint64_t* __restrict__ allow_bitset, int bitset_words,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_scores
) {
    if (Q <= 0 || top_k <= 0) return;
    auto fill_empty = [&]() {
        for (int qi = 0; qi < Q; ++qi) {
            for (int k = 0; k < top_k; ++k) {
                out_ids[static_cast<size_t>(qi) * top_k + k] = -1;
                out_scores[static_cast<size_t>(qi) * top_k + k] = -1e30f;
            }
        }
    };
    if (N <= 0) {
        fill_empty();
        return;
    }

    const int row_bytes = D / 2;
    const int n_chunks32 = D / 32;
    const int workers = detect_worker_threads(max_threads);
    const bool has_filter = (allow_bitset != nullptr);

    // Pre-collect allowed doc IDs when allow_bitset is supplied so sparse filters skip 64-doc zero words in O(1).
    std::vector<int32_t> active_ids;
    int scan_n = N;
    if (has_filter) {
        const int max_words = std::min(bitset_words, (N + 63) / 64);
        for (int w = 0; w < max_words; ++w) {
            uint64_t word = allow_bitset[w];
            if (word == 0ULL) continue;
            const int base = w * 64;
            while (word != 0ULL) {
                const int bit = __builtin_ctzll(word);
                word &= (word - 1ULL);
                const int id = base + bit;
                if (id < N) active_ids.push_back(id);
            }
        }
        scan_n = static_cast<int>(active_ids.size());
        if (scan_n == 0) {
            fill_empty();
            return;
        }
    }

    auto eval_q_slice_docs = [&](int q0, int q1, int i0, int i1, OsqMinTopK* heaps_q0) {
        int qi = q0;
        for (; qi + 4 <= q1; qi += 4) {
            const int lq = qi - q0;
            const bool b0 = q_bad[qi + 0] != 0u, b1 = q_bad[qi + 1] != 0u;
            const bool b2 = q_bad[qi + 2] != 0u, b3 = q_bad[qi + 3] != 0u;
            if (b0 && b1 && b2 && b3) continue;
            const int8_t* p0 = q_i8 + static_cast<size_t>(qi + 0) * D;
            const int8_t* p1 = q_i8 + static_cast<size_t>(qi + 1) * D;
            const int8_t* p2 = q_i8 + static_cast<size_t>(qi + 2) * D;
            const int8_t* p3 = q_i8 + static_cast<size_t>(qi + 3) * D;
            const float qs0 = 2.0f * q_scale[qi + 0], qs1 = 2.0f * q_scale[qi + 1];
            const float qs2 = 2.0f * q_scale[qi + 2], qs3 = 2.0f * q_scale[qi + 3];
            const float qsub0 = q_sum_i8[qi + 0], qsub1 = q_sum_i8[qi + 1];
            const float qsub2 = q_sum_i8[qi + 2], qsub3 = q_sum_i8[qi + 3];
            const float qc0 = q_const[qi + 0], qc1 = q_const[qi + 1];
            const float qc2 = q_const[qi + 2], qc3 = q_const[qi + 3];
            OsqMinTopK h0 = heaps_q0[lq + 0];
            OsqMinTopK h1 = heaps_q0[lq + 1];
            OsqMinTopK h2 = heaps_q0[lq + 2];
            OsqMinTopK h3 = heaps_q0[lq + 3];

            for (int idx = i0; idx < i1; ++idx) {
                const int n = has_filter ? active_ids[idx] : idx;
                const uint8_t* cp = codes_4b + static_cast<size_t>(n) * row_bytes;
                if (idx + 2 < i1) {
                    const int nn = has_filter ? active_ids[idx + 2] : (idx + 2);
                    __builtin_prefetch(codes_4b + static_cast<size_t>(nn) * row_bytes, 0, 0);
                }
                const float sc = osq_fp16_to_f32(sb_f16[static_cast<size_t>(n) * 2 + 0]);
                const float bi = osq_fp16_to_f32(sb_f16[static_cast<size_t>(n) * 2 + 1]);
                if (std::isnan(sc) || std::isnan(bi)) continue;
                if (bi > 0.0f) {
                    if (!b0 && (h0.size < h0.cap || 0.0f >= h0.thresh)) h0.push(0.0f, n);
                    if (!b1 && (h1.size < h1.cap || 0.0f >= h1.thresh)) h1.push(0.0f, n);
                    if (!b2 && (h2.size < h2.cap || 0.0f >= h2.thresh)) h2.push(0.0f, n);
                    if (!b3 && (h3.size < h3.cap || 0.0f >= h3.thresh)) h3.push(0.0f, n);
                    continue;
                }
                int32_t dots[4];
                osq_4b_dot_4q(p0, p1, p2, p3, cp, n_chunks32, dots);
                if (!b0) {
                    const float s0 = qc0 + (static_cast<float>(dots[0]) * qs0 - qsub0) * sc + bi;
                    if (h0.size < h0.cap || s0 >= h0.thresh) h0.push(s0, n);
                }
                if (!b1) {
                    const float s1 = qc1 + (static_cast<float>(dots[1]) * qs1 - qsub1) * sc + bi;
                    if (h1.size < h1.cap || s1 >= h1.thresh) h1.push(s1, n);
                }
                if (!b2) {
                    const float s2 = qc2 + (static_cast<float>(dots[2]) * qs2 - qsub2) * sc + bi;
                    if (h2.size < h2.cap || s2 >= h2.thresh) h2.push(s2, n);
                }
                if (!b3) {
                    const float s3 = qc3 + (static_cast<float>(dots[3]) * qs3 - qsub3) * sc + bi;
                    if (h3.size < h3.cap || s3 >= h3.thresh) h3.push(s3, n);
                }
            }
            heaps_q0[lq + 0] = h0;
            heaps_q0[lq + 1] = h1;
            heaps_q0[lq + 2] = h2;
            heaps_q0[lq + 3] = h3;
        }
        for (; qi + 2 <= q1; qi += 2) {
            const int lq = qi - q0;
            const bool b0 = q_bad[qi + 0] != 0u, b1 = q_bad[qi + 1] != 0u;
            if (b0 && b1) continue;
            const int8_t* p0 = q_i8 + static_cast<size_t>(qi + 0) * D;
            const int8_t* p1 = q_i8 + static_cast<size_t>(qi + 1) * D;
            const float qs0 = 2.0f * q_scale[qi + 0], qs1 = 2.0f * q_scale[qi + 1];
            const float qsub0 = q_sum_i8[qi + 0], qsub1 = q_sum_i8[qi + 1];
            const float qc0 = q_const[qi + 0], qc1 = q_const[qi + 1];
            OsqMinTopK h0 = heaps_q0[lq + 0];
            OsqMinTopK h1 = heaps_q0[lq + 1];

            for (int idx = i0; idx < i1; ++idx) {
                const int n = has_filter ? active_ids[idx] : idx;
                const uint8_t* cp = codes_4b + static_cast<size_t>(n) * row_bytes;
                if (idx + 2 < i1) {
                    const int nn = has_filter ? active_ids[idx + 2] : (idx + 2);
                    __builtin_prefetch(codes_4b + static_cast<size_t>(nn) * row_bytes, 0, 0);
                }
                const float sc = osq_fp16_to_f32(sb_f16[static_cast<size_t>(n) * 2 + 0]);
                const float bi = osq_fp16_to_f32(sb_f16[static_cast<size_t>(n) * 2 + 1]);
                if (std::isnan(sc) || std::isnan(bi)) continue;
                if (bi > 0.0f) {
                    if (!b0 && (h0.size < h0.cap || 0.0f >= h0.thresh)) h0.push(0.0f, n);
                    if (!b1 && (h1.size < h1.cap || 0.0f >= h1.thresh)) h1.push(0.0f, n);
                    continue;
                }
                int32_t dots[2];
                osq_4b_dot_2q(p0, p1, cp, n_chunks32, dots);
                if (!b0) {
                    const float s0 = qc0 + (static_cast<float>(dots[0]) * qs0 - qsub0) * sc + bi;
                    if (h0.size < h0.cap || s0 >= h0.thresh) h0.push(s0, n);
                }
                if (!b1) {
                    const float s1 = qc1 + (static_cast<float>(dots[1]) * qs1 - qsub1) * sc + bi;
                    if (h1.size < h1.cap || s1 >= h1.thresh) h1.push(s1, n);
                }
            }
            heaps_q0[lq + 0] = h0;
            heaps_q0[lq + 1] = h1;
        }
        for (; qi < q1; ++qi) {
            if (q_bad[qi]) continue;
            OsqMinTopK h = heaps_q0[qi - q0];
            const int8_t* p0 = q_i8 + static_cast<size_t>(qi) * D;
            const float qs0 = 2.0f * q_scale[qi], qsub0 = q_sum_i8[qi], qc0 = q_const[qi];
            for (int idx = i0; idx < i1; ++idx) {
                const int n = has_filter ? active_ids[idx] : idx;
                if (idx + 2 < i1) {
                    const int nn = has_filter ? active_ids[idx + 2] : (idx + 2);
                    __builtin_prefetch(codes_4b + static_cast<size_t>(nn) * row_bytes, 0, 0);
                }
                const float sc = osq_fp16_to_f32(sb_f16[static_cast<size_t>(n) * 2 + 0]);
                const float bi = osq_fp16_to_f32(sb_f16[static_cast<size_t>(n) * 2 + 1]);
                if (std::isnan(sc) || std::isnan(bi)) continue;
                float s0 = 0.0f;
                if (bi <= 0.0f) {
                    const int32_t dot = osq_4b_dot_1q(p0, codes_4b + static_cast<size_t>(n) * row_bytes, n_chunks32);
                    s0 = qc0 + (static_cast<float>(dot) * qs0 - qsub0) * sc + bi;
                }
                if (h.size < h.cap || s0 >= h.thresh) h.push(s0, n);
            }
            heaps_q0[qi - q0] = h;
        }
    };

    const int n_qgroups = (Q + 3) / 4;
    const int n_doc_tasks = std::min(workers, std::max(1, scan_n / 2048));
    const uint64_t corpus_bytes = static_cast<uint64_t>(scan_n) * static_cast<uint64_t>(row_bytes);
    const bool exceeds_slc = (corpus_bytes > kOsqSlcBytes);
    const bool heap_merge_ok = (
        static_cast<uint64_t>(n_doc_tasks) * static_cast<uint64_t>(Q) * static_cast<uint64_t>(top_k)
        <= kOsqMaxDocShardHeapElems
    );
    const bool use_qgroup_par = (
        workers > 1
        && ((n_qgroups >= workers && (!exceeds_slc || !heap_merge_ok || n_qgroups > workers * 2))
            || (n_doc_tasks < workers && n_qgroups > n_doc_tasks))
    );

    if (use_qgroup_par) {
        const int n_tasks = std::min(workers, n_qgroups);
        parallel_for_chunks(n_tasks, [&](int tid) {
            const int g0 = (tid * n_qgroups) / n_tasks;
            const int g1 = ((tid + 1) * n_qgroups) / n_tasks;
            const int q0 = g0 * 4;
            const int q1 = std::min(Q, g1 * 4);
            const int q_cnt = q1 - q0;
            if (q_cnt <= 0) return;
            if (exceeds_slc && q_cnt > 4) {
                std::vector<OsqScoreId> hbuf(static_cast<size_t>(q_cnt) * top_k);
                std::vector<OsqMinTopK> heaps(static_cast<size_t>(q_cnt));
                for (int u = 0; u < q_cnt; ++u) heaps[u].init(hbuf.data() + static_cast<size_t>(u) * top_k, top_k);
                for (int t0 = 0; t0 < scan_n; t0 += kOsqDocTile) {
                    const int t1 = std::min(scan_n, t0 + kOsqDocTile);
                    eval_q_slice_docs(q0, q1, t0, t1, heaps.data());
                }
                for (int u = 0; u < q_cnt; ++u) {
                    heaps[u].finalize(
                        out_ids + static_cast<size_t>(q0 + u) * top_k,
                        out_scores + static_cast<size_t>(q0 + u) * top_k,
                        top_k
                    );
                }
            } else {
                std::vector<OsqScoreId> hbuf(static_cast<size_t>(4) * top_k);
                for (int g = g0; g < g1; ++g) {
                    const int qb = g * 4;
                    const int qc = std::min(4, Q - qb);
                    OsqMinTopK heaps[4];
                    for (int u = 0; u < qc; ++u) heaps[u].init(hbuf.data() + static_cast<size_t>(u) * top_k, top_k);
                    eval_q_slice_docs(qb, qb + qc, 0, scan_n, heaps);
                    for (int u = 0; u < qc; ++u) {
                        heaps[u].finalize(
                            out_ids + static_cast<size_t>(qb + u) * top_k,
                            out_scores + static_cast<size_t>(qb + u) * top_k,
                            top_k
                        );
                    }
                }
            }
        });
        return;
    }

    // Doc-sharded across all workers: eliminates B=4/B=8 worker starvation and tiles into
    // L2-resident 256-doc strips strictly when corpus exceeds 16 MiB SLC.
    const uint64_t shard_bytes = corpus_bytes / static_cast<uint64_t>(std::max(1, n_doc_tasks));
    const bool use_l2_tile = exceeds_slc && (Q > 4) && (n_qgroups >= workers || shard_bytes > kOsqSlcBytes);
    std::vector<OsqScoreId> flat_h(static_cast<size_t>(n_doc_tasks) * static_cast<size_t>(Q) * top_k);
    std::vector<int> flat_sz(static_cast<size_t>(n_doc_tasks) * static_cast<size_t>(Q), 0);
    parallel_for_chunks(n_doc_tasks, [&](int tid) {
        const int i0 = static_cast<int>((static_cast<int64_t>(tid) * scan_n) / n_doc_tasks);
        const int i1 = static_cast<int>((static_cast<int64_t>(tid + 1) * scan_n) / n_doc_tasks);
        OsqMinTopK small_hs[4];
        std::vector<OsqMinTopK> dyn_hs;
        OsqMinTopK* hs = small_hs;
        if (Q > 4) {
            dyn_hs.resize(static_cast<size_t>(Q));
            hs = dyn_hs.data();
        }
        for (int qi = 0; qi < Q; ++qi) {
            hs[qi].init(flat_h.data() + (static_cast<size_t>(tid) * Q + qi) * top_k, top_k);
        }
        if (use_l2_tile) {
            for (int t0 = i0; t0 < i1; t0 += kOsqDocTile) {
                const int t1 = std::min(i1, t0 + kOsqDocTile);
                eval_q_slice_docs(0, Q, t0, t1, hs);
            }
        } else {
            eval_q_slice_docs(0, Q, i0, i1, hs);
        }
        for (int qi = 0; qi < Q; ++qi) flat_sz[static_cast<size_t>(tid) * Q + qi] = hs[qi].size;
    });

    std::vector<OsqScoreId> m_buf(static_cast<size_t>(top_k));
    for (int qi = 0; qi < Q; ++qi) {
        OsqMinTopK mh;
        mh.init(m_buf.data(), top_k);
        for (int t = 0; t < n_doc_tasks; ++t) {
            const OsqScoreId* src = flat_h.data() + (static_cast<size_t>(t) * Q + qi) * top_k;
            const int sz = flat_sz[static_cast<size_t>(t) * Q + qi];
            for (int j = 0; j < sz; ++j) mh.push(src[j].score, src[j].id);
        }
        mh.finalize(out_ids + static_cast<size_t>(qi) * top_k, out_scores + static_cast<size_t>(qi) * top_k, top_k);
    }
}

// NTQ-4b 16-entry symmetric LUT + SDOT dense score matrix [Q, N] (bit-exact across NEON & portable C++).
__attribute__((visibility("default"))) void fast_ntq_4b_score_dense(
    const int8_t* __restrict__ q_i8,
    const float* __restrict__ q_lut_scale,
    const float* __restrict__ q_const,
    const uint8_t* __restrict__ q_bad,
    const uint8_t* __restrict__ codes_4b,
    const uint16_t* __restrict__ sb_f16,
    const int8_t* __restrict__ lut_i8,
    int Q, int N, int D, int max_threads,
    const uint64_t* __restrict__ allow_bitset, int bitset_words,
    float* __restrict__ out_scores
) {
    if (Q <= 0 || N <= 0) return;
    const int row_bytes = D / 2;
    const int n_chunks32 = D / 32;
    const int workers = detect_worker_threads(max_threads);

    auto score_q_range = [&](int q0, int q1, int d0, int d1) {
        int qi = q0;
        for (; qi + 4 <= q1; qi += 4) {
            const int8_t* p0 = q_i8 + static_cast<size_t>(qi + 0) * D;
            const int8_t* p1 = q_i8 + static_cast<size_t>(qi + 1) * D;
            const int8_t* p2 = q_i8 + static_cast<size_t>(qi + 2) * D;
            const int8_t* p3 = q_i8 + static_cast<size_t>(qi + 3) * D;
            const float qs0 = q_lut_scale[qi + 0], qs1 = q_lut_scale[qi + 1];
            const float qs2 = q_lut_scale[qi + 2], qs3 = q_lut_scale[qi + 3];
            const float qc0 = q_const[qi + 0], qc1 = q_const[qi + 1];
            const float qc2 = q_const[qi + 2], qc3 = q_const[qi + 3];
            const bool b0 = q_bad[qi + 0] != 0u, b1 = q_bad[qi + 1] != 0u;
            const bool b2 = q_bad[qi + 2] != 0u, b3 = q_bad[qi + 3] != 0u;
            float* o0 = out_scores + static_cast<size_t>(qi + 0) * N;
            float* o1 = out_scores + static_cast<size_t>(qi + 1) * N;
            float* o2 = out_scores + static_cast<size_t>(qi + 2) * N;
            float* o3 = out_scores + static_cast<size_t>(qi + 3) * N;

            for (int n = d0; n < d1; ++n) {
                if (!osq_bit_allowed(allow_bitset, bitset_words, n)) {
                    o0[n] = -1e30f; o1[n] = -1e30f; o2[n] = -1e30f; o3[n] = -1e30f;
                    continue;
                }
                const uint8_t* cp = codes_4b + static_cast<size_t>(n) * row_bytes;
                if (n + 2 < d1) __builtin_prefetch(codes_4b + static_cast<size_t>(n + 2) * row_bytes, 0, 0);
                int32_t dots[4];
                ntq_4b_dot_4q(p0, p1, p2, p3, cp, lut_i8, n_chunks32, dots);
                const uint16_t sc_b = sb_f16[static_cast<size_t>(n) * 2 + 0];
                const uint16_t bi_b = sb_f16[static_cast<size_t>(n) * 2 + 1];
                o0[n] = finalize_osq_doc_score(qc0, static_cast<float>(dots[0]) * qs0, sc_b, bi_b, b0);
                o1[n] = finalize_osq_doc_score(qc1, static_cast<float>(dots[1]) * qs1, sc_b, bi_b, b1);
                o2[n] = finalize_osq_doc_score(qc2, static_cast<float>(dots[2]) * qs2, sc_b, bi_b, b2);
                o3[n] = finalize_osq_doc_score(qc3, static_cast<float>(dots[3]) * qs3, sc_b, bi_b, b3);
            }
        }
        for (; qi + 2 <= q1; qi += 2) {
            const int8_t* p0 = q_i8 + static_cast<size_t>(qi + 0) * D;
            const int8_t* p1 = q_i8 + static_cast<size_t>(qi + 1) * D;
            const float qs0 = q_lut_scale[qi + 0], qs1 = q_lut_scale[qi + 1];
            const float qc0 = q_const[qi + 0], qc1 = q_const[qi + 1];
            const bool b0 = q_bad[qi + 0] != 0u, b1 = q_bad[qi + 1] != 0u;
            float* o0 = out_scores + static_cast<size_t>(qi + 0) * N;
            float* o1 = out_scores + static_cast<size_t>(qi + 1) * N;

            for (int n = d0; n < d1; ++n) {
                if (!osq_bit_allowed(allow_bitset, bitset_words, n)) {
                    o0[n] = -1e30f; o1[n] = -1e30f;
                    continue;
                }
                const uint8_t* cp = codes_4b + static_cast<size_t>(n) * row_bytes;
                if (n + 2 < d1) __builtin_prefetch(codes_4b + static_cast<size_t>(n + 2) * row_bytes, 0, 0);
                int32_t dots[2];
                ntq_4b_dot_2q(p0, p1, cp, lut_i8, n_chunks32, dots);
                const uint16_t sc_b = sb_f16[static_cast<size_t>(n) * 2 + 0];
                const uint16_t bi_b = sb_f16[static_cast<size_t>(n) * 2 + 1];
                o0[n] = finalize_osq_doc_score(qc0, static_cast<float>(dots[0]) * qs0, sc_b, bi_b, b0);
                o1[n] = finalize_osq_doc_score(qc1, static_cast<float>(dots[1]) * qs1, sc_b, bi_b, b1);
            }
        }
        for (; qi < q1; ++qi) {
            const int8_t* p0 = q_i8 + static_cast<size_t>(qi) * D;
            const float qs0 = q_lut_scale[qi];
            const float qc0 = q_const[qi];
            const bool b0 = q_bad[qi] != 0u;
            float* o0 = out_scores + static_cast<size_t>(qi) * N;
            for (int n = d0; n < d1; ++n) {
                if (!osq_bit_allowed(allow_bitset, bitset_words, n)) {
                    o0[n] = -1e30f;
                    continue;
                }
                const uint8_t* cp = codes_4b + static_cast<size_t>(n) * row_bytes;
                if (n + 2 < d1) __builtin_prefetch(codes_4b + static_cast<size_t>(n + 2) * row_bytes, 0, 0);
                const int32_t dot = b0 ? 0 : ntq_4b_dot_1q(p0, cp, lut_i8, n_chunks32);
                o0[n] = finalize_osq_doc_score(
                    qc0, static_cast<float>(dot) * qs0,
                    sb_f16[static_cast<size_t>(n) * 2 + 0],
                    sb_f16[static_cast<size_t>(n) * 2 + 1],
                    b0
                );
            }
        }
    };

    const int n_qgroups = (Q + 3) / 4;
    const int n_doc_tasks = std::min(workers, std::max(1, N / 1024));
    const uint64_t corpus_bytes = static_cast<uint64_t>(N) * static_cast<uint64_t>(row_bytes);
    const bool exceeds_slc = (corpus_bytes > kOsqSlcBytes);
    const bool use_qgroup_par = (
        workers > 1
        && ((n_qgroups >= workers && !exceeds_slc)
            || (n_doc_tasks < workers && n_qgroups > n_doc_tasks))
    );

    if (use_qgroup_par) {
        const int n_tasks = std::min(workers, n_qgroups);
        parallel_for_chunks(n_tasks, [&](int tid) {
            const int g0 = (tid * n_qgroups) / n_tasks;
            const int g1 = ((tid + 1) * n_qgroups) / n_tasks;
            score_q_range(g0 * 4, std::min(Q, g1 * 4), 0, N);
        });
    } else {
        const uint64_t shard_bytes = corpus_bytes / static_cast<uint64_t>(std::max(1, n_doc_tasks));
        const bool use_l2_tile = exceeds_slc && (Q > 4) && (n_qgroups >= workers || shard_bytes > kOsqSlcBytes);
        parallel_for_chunks(n_doc_tasks, [&](int tid) {
            const int raw_d0 = static_cast<int>((static_cast<int64_t>(tid) * N) / n_doc_tasks);
            const int raw_d1 = static_cast<int>((static_cast<int64_t>(tid + 1) * N) / n_doc_tasks);
            const int d0 = (tid == 0) ? 0 : (raw_d0 & ~15);
            const int d1 = (tid + 1 == n_doc_tasks) ? N : (raw_d1 & ~15);
            if (d0 >= d1) return;
            if (use_l2_tile) {
                for (int t0 = d0; t0 < d1; t0 += kOsqDocTile) {
                    const int t1 = std::min(d1, t0 + kOsqDocTile);
                    score_q_range(0, Q, t0, t1);
                }
            } else {
                score_q_range(0, Q, d0, d1);
            }
        });
    }
}

// 4-query-tiled NEON vqtbl1q_s8 + vdotq_s32 / portable NTQ-4b Top-K + allow_bitset 64-doc word skipping.
__attribute__((visibility("default"))) void fast_ntq_4b_topk_sdot(
    const int8_t* __restrict__ q_i8,
    const float* __restrict__ q_lut_scale,
    const float* __restrict__ q_const,
    const uint8_t* __restrict__ q_bad,
    const uint8_t* __restrict__ codes_4b,
    const uint16_t* __restrict__ sb_f16,
    const int8_t* __restrict__ lut_i8,
    int Q, int N, int D, int top_k, int max_threads,
    const uint64_t* __restrict__ allow_bitset, int bitset_words,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_scores
) {
    if (Q <= 0 || top_k <= 0) return;
    auto fill_empty = [&]() {
        for (int qi = 0; qi < Q; ++qi) {
            for (int k = 0; k < top_k; ++k) {
                out_ids[static_cast<size_t>(qi) * top_k + k] = -1;
                out_scores[static_cast<size_t>(qi) * top_k + k] = -1e30f;
            }
        }
    };
    if (N <= 0) {
        fill_empty();
        return;
    }

    const int row_bytes = D / 2;
    const int n_chunks32 = D / 32;
    const int workers = detect_worker_threads(max_threads);
    const bool has_filter = (allow_bitset != nullptr);

    std::vector<int32_t> active_ids;
    int scan_n = N;
    if (has_filter) {
        const int max_words = std::min(bitset_words, (N + 63) / 64);
        for (int w = 0; w < max_words; ++w) {
            uint64_t word = allow_bitset[w];
            if (word == 0ULL) continue;
            const int base = w * 64;
            while (word != 0ULL) {
                const int bit = __builtin_ctzll(word);
                word &= (word - 1ULL);
                const int id = base + bit;
                if (id < N) active_ids.push_back(id);
            }
        }
        scan_n = static_cast<int>(active_ids.size());
        if (scan_n == 0) {
            fill_empty();
            return;
        }
    }

    auto eval_q_slice_docs = [&](int q0, int q1, int i0, int i1, OsqMinTopK* heaps_q0) {
        int qi = q0;
        for (; qi + 4 <= q1; qi += 4) {
            const int lq = qi - q0;
            const bool b0 = q_bad[qi + 0] != 0u, b1 = q_bad[qi + 1] != 0u;
            const bool b2 = q_bad[qi + 2] != 0u, b3 = q_bad[qi + 3] != 0u;
            if (b0 && b1 && b2 && b3) continue;
            const int8_t* p0 = q_i8 + static_cast<size_t>(qi + 0) * D;
            const int8_t* p1 = q_i8 + static_cast<size_t>(qi + 1) * D;
            const int8_t* p2 = q_i8 + static_cast<size_t>(qi + 2) * D;
            const int8_t* p3 = q_i8 + static_cast<size_t>(qi + 3) * D;
            const float qs0 = q_lut_scale[qi + 0], qs1 = q_lut_scale[qi + 1];
            const float qs2 = q_lut_scale[qi + 2], qs3 = q_lut_scale[qi + 3];
            const float qc0 = q_const[qi + 0], qc1 = q_const[qi + 1];
            const float qc2 = q_const[qi + 2], qc3 = q_const[qi + 3];
            OsqMinTopK h0 = heaps_q0[lq + 0];
            OsqMinTopK h1 = heaps_q0[lq + 1];
            OsqMinTopK h2 = heaps_q0[lq + 2];
            OsqMinTopK h3 = heaps_q0[lq + 3];

            for (int idx = i0; idx < i1; ++idx) {
                const int n = has_filter ? active_ids[idx] : idx;
                const uint8_t* cp = codes_4b + static_cast<size_t>(n) * row_bytes;
                if (idx + 2 < i1) {
                    const int nn = has_filter ? active_ids[idx + 2] : (idx + 2);
                    __builtin_prefetch(codes_4b + static_cast<size_t>(nn) * row_bytes, 0, 0);
                }
                const float sc = osq_fp16_to_f32(sb_f16[static_cast<size_t>(n) * 2 + 0]);
                const float bi = osq_fp16_to_f32(sb_f16[static_cast<size_t>(n) * 2 + 1]);
                if (std::isnan(sc) || std::isnan(bi)) continue;
                if (bi > 0.0f) {
                    if (!b0 && (h0.size < h0.cap || 0.0f >= h0.thresh)) h0.push(0.0f, n);
                    if (!b1 && (h1.size < h1.cap || 0.0f >= h1.thresh)) h1.push(0.0f, n);
                    if (!b2 && (h2.size < h2.cap || 0.0f >= h2.thresh)) h2.push(0.0f, n);
                    if (!b3 && (h3.size < h3.cap || 0.0f >= h3.thresh)) h3.push(0.0f, n);
                    continue;
                }
                int32_t dots[4];
                ntq_4b_dot_4q(p0, p1, p2, p3, cp, lut_i8, n_chunks32, dots);
                if (!b0) {
                    const float s0 = qc0 + (static_cast<float>(dots[0]) * qs0) * sc + bi;
                    if (h0.size < h0.cap || s0 >= h0.thresh) h0.push(s0, n);
                }
                if (!b1) {
                    const float s1 = qc1 + (static_cast<float>(dots[1]) * qs1) * sc + bi;
                    if (h1.size < h1.cap || s1 >= h1.thresh) h1.push(s1, n);
                }
                if (!b2) {
                    const float s2 = qc2 + (static_cast<float>(dots[2]) * qs2) * sc + bi;
                    if (h2.size < h2.cap || s2 >= h2.thresh) h2.push(s2, n);
                }
                if (!b3) {
                    const float s3 = qc3 + (static_cast<float>(dots[3]) * qs3) * sc + bi;
                    if (h3.size < h3.cap || s3 >= h3.thresh) h3.push(s3, n);
                }
            }
            heaps_q0[lq + 0] = h0;
            heaps_q0[lq + 1] = h1;
            heaps_q0[lq + 2] = h2;
            heaps_q0[lq + 3] = h3;
        }
        for (; qi + 2 <= q1; qi += 2) {
            const int lq = qi - q0;
            const bool b0 = q_bad[qi + 0] != 0u, b1 = q_bad[qi + 1] != 0u;
            if (b0 && b1) continue;
            const int8_t* p0 = q_i8 + static_cast<size_t>(qi + 0) * D;
            const int8_t* p1 = q_i8 + static_cast<size_t>(qi + 1) * D;
            const float qs0 = q_lut_scale[qi + 0], qs1 = q_lut_scale[qi + 1];
            const float qc0 = q_const[qi + 0], qc1 = q_const[qi + 1];
            OsqMinTopK h0 = heaps_q0[lq + 0];
            OsqMinTopK h1 = heaps_q0[lq + 1];

            for (int idx = i0; idx < i1; ++idx) {
                const int n = has_filter ? active_ids[idx] : idx;
                const uint8_t* cp = codes_4b + static_cast<size_t>(n) * row_bytes;
                if (idx + 2 < i1) {
                    const int nn = has_filter ? active_ids[idx + 2] : (idx + 2);
                    __builtin_prefetch(codes_4b + static_cast<size_t>(nn) * row_bytes, 0, 0);
                }
                const float sc = osq_fp16_to_f32(sb_f16[static_cast<size_t>(n) * 2 + 0]);
                const float bi = osq_fp16_to_f32(sb_f16[static_cast<size_t>(n) * 2 + 1]);
                if (std::isnan(sc) || std::isnan(bi)) continue;
                if (bi > 0.0f) {
                    if (!b0 && (h0.size < h0.cap || 0.0f >= h0.thresh)) h0.push(0.0f, n);
                    if (!b1 && (h1.size < h1.cap || 0.0f >= h1.thresh)) h1.push(0.0f, n);
                    continue;
                }
                int32_t dots[2];
                ntq_4b_dot_2q(p0, p1, cp, lut_i8, n_chunks32, dots);
                if (!b0) {
                    const float s0 = qc0 + (static_cast<float>(dots[0]) * qs0) * sc + bi;
                    if (h0.size < h0.cap || s0 >= h0.thresh) h0.push(s0, n);
                }
                if (!b1) {
                    const float s1 = qc1 + (static_cast<float>(dots[1]) * qs1) * sc + bi;
                    if (h1.size < h1.cap || s1 >= h1.thresh) h1.push(s1, n);
                }
            }
            heaps_q0[lq + 0] = h0;
            heaps_q0[lq + 1] = h1;
        }
        for (; qi < q1; ++qi) {
            if (q_bad[qi]) continue;
            OsqMinTopK h = heaps_q0[qi - q0];
            const int8_t* p0 = q_i8 + static_cast<size_t>(qi) * D;
            const float qs0 = q_lut_scale[qi], qc0 = q_const[qi];
            for (int idx = i0; idx < i1; ++idx) {
                const int n = has_filter ? active_ids[idx] : idx;
                if (idx + 2 < i1) {
                    const int nn = has_filter ? active_ids[idx + 2] : (idx + 2);
                    __builtin_prefetch(codes_4b + static_cast<size_t>(nn) * row_bytes, 0, 0);
                }
                const float sc = osq_fp16_to_f32(sb_f16[static_cast<size_t>(n) * 2 + 0]);
                const float bi = osq_fp16_to_f32(sb_f16[static_cast<size_t>(n) * 2 + 1]);
                if (std::isnan(sc) || std::isnan(bi)) continue;
                float s0 = 0.0f;
                if (bi <= 0.0f) {
                    const int32_t dot = ntq_4b_dot_1q(p0, codes_4b + static_cast<size_t>(n) * row_bytes, lut_i8, n_chunks32);
                    s0 = qc0 + (static_cast<float>(dot) * qs0) * sc + bi;
                }
                if (h.size < h.cap || s0 >= h.thresh) h.push(s0, n);
            }
            heaps_q0[qi - q0] = h;
        }
    };

    const int n_qgroups = (Q + 3) / 4;
    const int n_doc_tasks = std::min(workers, std::max(1, scan_n / 2048));
    const uint64_t corpus_bytes = static_cast<uint64_t>(scan_n) * static_cast<uint64_t>(row_bytes);
    const bool exceeds_slc = (corpus_bytes > kOsqSlcBytes);
    const bool heap_merge_ok = (
        static_cast<uint64_t>(n_doc_tasks) * static_cast<uint64_t>(Q) * static_cast<uint64_t>(top_k)
        <= kOsqMaxDocShardHeapElems
    );
    const bool use_qgroup_par = (
        workers > 1
        && ((n_qgroups >= workers && (!exceeds_slc || !heap_merge_ok || n_qgroups > workers * 2))
            || (n_doc_tasks < workers && n_qgroups > n_doc_tasks))
    );

    if (use_qgroup_par) {
        const int n_tasks = std::min(workers, n_qgroups);
        parallel_for_chunks(n_tasks, [&](int tid) {
            const int g0 = (tid * n_qgroups) / n_tasks;
            const int g1 = ((tid + 1) * n_qgroups) / n_tasks;
            const int q0 = g0 * 4;
            const int q1 = std::min(Q, g1 * 4);
            const int q_cnt = q1 - q0;
            if (q_cnt <= 0) return;
            if (exceeds_slc && q_cnt > 4) {
                std::vector<OsqScoreId> hbuf(static_cast<size_t>(q_cnt) * top_k);
                std::vector<OsqMinTopK> heaps(static_cast<size_t>(q_cnt));
                for (int u = 0; u < q_cnt; ++u) heaps[u].init(hbuf.data() + static_cast<size_t>(u) * top_k, top_k);
                for (int t0 = 0; t0 < scan_n; t0 += kOsqDocTile) {
                    const int t1 = std::min(scan_n, t0 + kOsqDocTile);
                    eval_q_slice_docs(q0, q1, t0, t1, heaps.data());
                }
                for (int u = 0; u < q_cnt; ++u) {
                    heaps[u].finalize(
                        out_ids + static_cast<size_t>(q0 + u) * top_k,
                        out_scores + static_cast<size_t>(q0 + u) * top_k,
                        top_k
                    );
                }
            } else {
                std::vector<OsqScoreId> hbuf(static_cast<size_t>(4) * top_k);
                for (int g = g0; g < g1; ++g) {
                    const int qb = g * 4;
                    const int qc = std::min(4, Q - qb);
                    OsqMinTopK heaps[4];
                    for (int u = 0; u < qc; ++u) heaps[u].init(hbuf.data() + static_cast<size_t>(u) * top_k, top_k);
                    eval_q_slice_docs(qb, qb + qc, 0, scan_n, heaps);
                    for (int u = 0; u < qc; ++u) {
                        heaps[u].finalize(
                            out_ids + static_cast<size_t>(qb + u) * top_k,
                            out_scores + static_cast<size_t>(qb + u) * top_k,
                            top_k
                        );
                    }
                }
            }
        });
        return;
    }

    const uint64_t shard_bytes = corpus_bytes / static_cast<uint64_t>(std::max(1, n_doc_tasks));
    const bool use_l2_tile = exceeds_slc && (Q > 4) && (n_qgroups >= workers || shard_bytes > kOsqSlcBytes);
    std::vector<OsqScoreId> flat_h(static_cast<size_t>(n_doc_tasks) * static_cast<size_t>(Q) * top_k);
    std::vector<int> flat_sz(static_cast<size_t>(n_doc_tasks) * static_cast<size_t>(Q), 0);
    parallel_for_chunks(n_doc_tasks, [&](int tid) {
        const int i0 = static_cast<int>((static_cast<int64_t>(tid) * scan_n) / n_doc_tasks);
        const int i1 = static_cast<int>((static_cast<int64_t>(tid + 1) * scan_n) / n_doc_tasks);
        OsqMinTopK small_hs[4];
        std::vector<OsqMinTopK> dyn_hs;
        OsqMinTopK* hs = small_hs;
        if (Q > 4) {
            dyn_hs.resize(static_cast<size_t>(Q));
            hs = dyn_hs.data();
        }
        for (int qi = 0; qi < Q; ++qi) {
            hs[qi].init(flat_h.data() + (static_cast<size_t>(tid) * Q + qi) * top_k, top_k);
        }
        if (use_l2_tile) {
            for (int t0 = i0; t0 < i1; t0 += kOsqDocTile) {
                const int t1 = std::min(i1, t0 + kOsqDocTile);
                eval_q_slice_docs(0, Q, t0, t1, hs);
            }
        } else {
            eval_q_slice_docs(0, Q, i0, i1, hs);
        }
        for (int qi = 0; qi < Q; ++qi) flat_sz[static_cast<size_t>(tid) * Q + qi] = hs[qi].size;
    });

    std::vector<OsqScoreId> m_buf(static_cast<size_t>(top_k));
    for (int qi = 0; qi < Q; ++qi) {
        OsqMinTopK mh;
        mh.init(m_buf.data(), top_k);
        for (int t = 0; t < n_doc_tasks; ++t) {
            const OsqScoreId* src = flat_h.data() + (static_cast<size_t>(t) * Q + qi) * top_k;
            const int sz = flat_sz[static_cast<size_t>(t) * Q + qi];
            for (int j = 0; j < sz; ++j) mh.push(src[j].score, src[j].id);
        }
        mh.finalize(out_ids + static_cast<size_t>(qi) * top_k, out_scores + static_cast<size_t>(qi) * top_k, top_k);
    }
}

// `rotMode=1` (`Q_3 x H_{D/3}`) or `rotMode=2` (Paley `H_12 x H_{D/12}`) over `[n_rows, D]` rows with
// SGHAQuant signs. Returns 0 on success, 1 on non-finite input (fail closed), 2 on unsupported shape.
__attribute__((visibility("default"))) int fast_osq_rotate_v3(
    const float* __restrict__ x,
    const float* __restrict__ signs,
    int n_rows, int D, int rot_mode, int max_threads,
    float* __restrict__ out
) {
    if (n_rows <= 0) return 0;
    int k = 0;
    if (rot_mode == 1 && D > 0 && D % 32 == 0 && D % 3 == 0) {
        k = 3;
    } else if (rot_mode == 2 && D > 0 && D % 96 == 0) {
        k = 12;
    } else {
        return 2;
    }
    const int m = D / k;
    if ((m & (m - 1)) != 0 || (k == 12 && m < 8)) return 2;
    const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(k == 12 ? D : m)));
    std::atomic<int> bad{0};
    auto rotate_rows = [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const float* __restrict__ src = x + static_cast<size_t>(r) * D;
            float* __restrict__ dst = out + static_cast<size_t>(r) * D;
            bool finite = true;
            for (int i = 0; i < D; ++i) {
                finite = finite && std::isfinite(src[i]);
                dst[i] = src[i] * signs[i];
            }
            if (!finite) {
                bad.store(1, std::memory_order_relaxed);
                continue;
            }
            for (int b = 0; b < k; ++b) osq_fwht_unscaled(dst + static_cast<size_t>(b) * m, m);
            if (k == 12) {
                if (m % 16 == 0) {
                    osq_paley_h12_mix<16>(dst, m, scale);
                } else {
                    osq_paley_h12_mix<8>(dst, m, scale);
                }
            } else {
                osq_q3_mix(dst, m, scale);
            }
        }
    };
    const int workers = detect_worker_threads(max_threads);
    const size_t work = static_cast<size_t>(n_rows) * static_cast<size_t>(D);
    const int n_tasks = (workers > 1 && work >= (static_cast<size_t>(1) << 18)) ? std::min(workers, n_rows) : 1;
    if (n_tasks <= 1) {
        rotate_rows(0, n_rows);
    } else {
        parallel_for_chunks(n_tasks, [&](int tid) {
            rotate_rows(
                static_cast<int>((static_cast<long long>(tid) * n_rows) / n_tasks),
                static_cast<int>((static_cast<long long>(tid + 1) * n_rows) / n_tasks)
            );
        });
    }
    return bad.load(std::memory_order_relaxed) ? 1 : 0;
}

}  // extern "C"
"""


def _resolve_osq_kernel_mode(cpu_backend: CpuBackendMode) -> str:
    """Map requested `cpu_backend` to `'neon'`, `'portable_cpp'`, or `'numpy'`."""
    mode = _ck.resolve_cpu_backend(cpu_backend)
    if mode == "numpy":
        return "numpy"
    if mode in ("neon", "neon_i8mm"):
        return "neon"
    return "portable_cpp"


@cache
def _load_osq_native_lib(kernel_mode: str) -> ctypes.CDLL | None:
    if kernel_mode == "numpy":
        return None
    extra = ["-DFS_OSQ_PORTABLE=1"] if kernel_mode == "portable_cpp" else None
    try:
        lib = _ck._compile_shared_kernel(
            "vpack_osq",
            _ck._COMMON_RUNTIME_CPP + _OSQ_CPP_SOURCE,
            kernel_mode,
            extra_flags=extra,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if lib is None:
        return None

    vp, ci = ctypes.c_void_p, ctypes.c_int
    lib.fast_osq_2b_score_dense.argtypes = [vp, vp, vp, vp, ci, ci, ci, ci, vp, ci, vp]
    lib.fast_osq_2b_score_dense.restype = None

    lib.fast_osq_2b_topk_fastscan.argtypes = [vp, vp, vp, vp, ci, ci, ci, ci, ci, ci, vp, ci, vp, vp]
    lib.fast_osq_2b_topk_fastscan.restype = None

    lib.fast_osq_4b_score_dense.argtypes = [vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, vp, ci, vp]
    lib.fast_osq_4b_score_dense.restype = None

    lib.fast_osq_4b_topk_sdot.argtypes = [vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, vp, ci, vp, vp]
    lib.fast_osq_4b_topk_sdot.restype = None

    lib.fast_ntq_4b_score_dense.argtypes = [vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, vp, ci, vp]
    lib.fast_ntq_4b_score_dense.restype = None

    lib.fast_ntq_4b_topk_sdot.argtypes = [vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, vp, ci, vp, vp]
    lib.fast_ntq_4b_topk_sdot.restype = None

    lib.fast_osq_rotate_v3.argtypes = [vp, vp, ci, ci, ci, ci, vp]
    lib.fast_osq_rotate_v3.restype = ci
    return lib


_STRUCTURED_ROT_FN_NAMES: dict[int, str] = {
    ROT_MODE_Q3_FWHT: "rotate_factorized_q3",
    ROT_MODE_H12_PALEY_FWHT: "rotate_paley_h12",
}


def _rotate_osq_rows(
    x: np.ndarray,
    *,
    rot_mode: int,
    seed: int,
    r1: np.ndarray | None,
    r2: np.ndarray | None,
    signs: np.ndarray | None,
    cpu_backend: CpuBackendMode = "auto",
    max_threads: int = 0,
) -> np.ndarray:
    """Rotate `[M, D]` query rows for OSQ search.

    Structured modes (`1`, `2`) use the native kernel when it compiles; it differs from the NumPy
    reference only by FP32 summation order. `fwht128x2`, `fused_pca_rot`, `cpu_backend="numpy"` and
    hosts without a compiler keep `rotate_v3_vectors`. Encoding always uses `rotate_v3_vectors` so a
    rebuild reproduces the same archive bytes as before (`fs-tae7`: a native encode flipped ~1e-6 of
    codes and reordered one real FiQA top-10).
    """
    rm = validate_rot_mode(rot_mode)
    fn_name = _STRUCTURED_ROT_FN_NAMES.get(rm)
    arr = np.ascontiguousarray(x, dtype=np.float32)
    if fn_name is not None and arr.ndim == 2:
        lib = _load_osq_native_lib(_resolve_osq_kernel_mode(cpu_backend))
        if lib is not None:
            n_rows, d = int(arr.shape[0]), int(arr.shape[1])
            validate_v3_dim(d, rot_mode=rm)
            s = _cached_sgha_signs(d, int(seed))
            if signs is not None and signs is not s:
                s = np.ascontiguousarray(signs, dtype=np.float32)
                if s.shape != (d,):
                    raise ValueError(f"signs must be 1D of length {d}, got shape {s.shape}")
                if not bool(np.all(np.isfinite(s))):
                    raise ValueError("signs contains non-finite values (NaN or Inf)")
            out = np.empty_like(arr)
            if n_rows == 0:
                return out
            rc = lib.fast_osq_rotate_v3(
                arr.__array_interface__["data"][0],
                s.__array_interface__["data"][0],
                n_rows,
                d,
                rm,
                int(max_threads),
                out.__array_interface__["data"][0],
            )
            if rc == 1:
                raise ValueError(f"{fn_name} received non-finite input (NaN or Inf)")
            if rc != 0:
                raise ValueError(f"{fn_name} rejected dim {d} for rot_mode={rm}")
            return out
    return rotate_v3_vectors(arr, rot_mode=rm, seed=seed, r1=r1, r2=r2, signs=signs)


# ---------------------------------------------------------------------------
# 2. Bit-Packing, Unpacking & Encoding Helpers (`osq_2b` & `osq_4b`)
# ---------------------------------------------------------------------------


def _validate_clip_sigma(clip_sigma: float) -> float:
    if isinstance(clip_sigma, (bool, np.bool_)) or not isinstance(
        clip_sigma, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"clip_sigma must be a finite positive float, got {clip_sigma!r}")
    val = float(clip_sigma)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"clip_sigma must be finite and > 0, got {clip_sigma!r}")
    return val


def _validate_zero_mask(zero_mask: np.ndarray | None, n_vecs: int) -> np.ndarray | None:
    if zero_mask is None:
        return None
    zm = np.asarray(zero_mask)
    if zm.dtype != np.bool_ or zm.ndim != 1 or int(zm.shape[0]) != n_vecs:
        raise ValueError(
            f"zero_mask must be a 1D bool array of length {n_vecs}, got shape={zm.shape}, dtype={zm.dtype}"
        )
    return zm


def pack_osq_2b_fastscan_blocks(codes_u8: np.ndarray) -> np.ndarray:
    """Pack `[N, D]` 2-bit codes in `{0..3}` into 32-vector transposed FastScan blocks `[n_blocks, D // 4, 32]`."""
    c = np.asarray(codes_u8, dtype=np.uint8)
    if c.ndim != 2:
        raise ValueError(f"codes_u8 must be 2D [N, D], got shape {c.shape}")
    n, d = int(c.shape[0]), int(c.shape[1])
    if d <= 0 or (d % 4) != 0:
        raise ValueError(f"osq_2b requires dim > 0 divisible by 4, got {d}")
    if n == 0:
        return np.empty((0, d // 4, 32), dtype=np.uint8)
    n_blocks = (n + 31) // 32
    pad_n = n_blocks * 32
    if pad_n > n:
        padded = np.zeros((pad_n, d), dtype=np.uint8)
        padded[:n] = c & np.uint8(3)
    else:
        padded = c & np.uint8(3)
    nibs = padded[:, 0::2] | (padded[:, 1::2] << np.uint8(2))
    b_rows = nibs[:, 0::2] | (nibs[:, 1::2] << np.uint8(4))
    blk = b_rows.reshape(n_blocks, 32, d // 4).transpose(0, 2, 1)
    return np.ascontiguousarray(blk, dtype=np.uint8)


def unpack_osq_2b_fastscan_blocks(blk_packed: np.ndarray, num_vectors: int) -> np.ndarray:
    """Exact NumPy inverse of `pack_osq_2b_fastscan_blocks` -> `[num_vectors, D]` uint8 in `{0..3}`."""
    pb = np.asarray(blk_packed, dtype=np.uint8)
    if pb.ndim != 3 or int(pb.shape[2]) != 32:
        raise ValueError(f"blk_packed must have shape [n_blocks, D // 4, 32], got {pb.shape}")
    n_blocks, m_pairs = int(pb.shape[0]), int(pb.shape[1])
    dim = m_pairs * 4
    n = int(num_vectors)
    if n < 0 or n > n_blocks * 32:
        raise ValueError(f"num_vectors={n} exceeds packed capacity {n_blocks * 32}")
    if n == 0:
        return np.empty((0, dim), dtype=np.uint8)
    rows = pb.transpose(0, 2, 1).reshape(n_blocks * 32, m_pairs)[:n]
    lo_nib = rows & np.uint8(0x0F)
    hi_nib = rows >> np.uint8(4)
    out = np.empty((n, dim), dtype=np.uint8)
    out[:, 0::4] = lo_nib & np.uint8(3)
    out[:, 1::4] = (lo_nib >> np.uint8(2)) & np.uint8(3)
    out[:, 2::4] = hi_nib & np.uint8(3)
    out[:, 3::4] = (hi_nib >> np.uint8(2)) & np.uint8(3)
    return out


def pack_osq_4b_sdot_codes(codes_u8: np.ndarray) -> np.ndarray:
    """Pack `[N, D]` 4-bit codes in `{0..15}` into 32-dim lane-aligned `[N, D // 2]` uint8 for zero-shuffle SDOT."""
    c = np.asarray(codes_u8, dtype=np.uint8)
    if c.ndim != 2:
        raise ValueError(f"codes_u8 must be 2D [N, D], got shape {c.shape}")
    n, d = int(c.shape[0]), int(c.shape[1])
    if d <= 0 or (d % 32) != 0:
        raise ValueError(f"osq_4b requires dim > 0 divisible by 32, got {d}")
    if n == 0:
        return np.empty((0, d // 2), dtype=np.uint8)
    c4 = (c & np.uint8(0x0F)).reshape(n, d // 32, 2, 16)
    packed = c4[:, :, 0, :] | (c4[:, :, 1, :] << np.uint8(4))
    return np.ascontiguousarray(packed.reshape(n, d // 2), dtype=np.uint8)


def unpack_osq_4b_sdot_codes(codes_4b: np.ndarray) -> np.ndarray:
    """Exact NumPy inverse of `pack_osq_4b_sdot_codes` -> `[N, D]` uint8 in `{0..15}`."""
    pk = np.asarray(codes_4b, dtype=np.uint8)
    if pk.ndim != 2:
        raise ValueError(f"codes_4b must be 2D [N, D // 2], got shape {pk.shape}")
    n, row_bytes = int(pk.shape[0]), int(pk.shape[1])
    if row_bytes <= 0 or (row_bytes % 16) != 0:
        raise ValueError(f"codes_4b row width must be positive and divisible by 16, got {row_bytes}")
    dim = row_bytes * 2
    if n == 0:
        return np.empty((0, dim), dtype=np.uint8)
    chunks = pk.reshape(n, row_bytes // 16, 16)
    out = np.empty((n, row_bytes // 16, 2, 16), dtype=np.uint8)
    out[:, :, 0, :] = chunks & np.uint8(0x0F)
    out[:, :, 1, :] = chunks >> np.uint8(4)
    return np.ascontiguousarray(out.reshape(n, dim), dtype=np.uint8)


def _finalize_scale_bias_chunk(
    x64: np.ndarray,
    x_sq: np.ndarray,
    u64: np.ndarray,
    *,
    unbiased: bool,
    full_norm_sq: np.ndarray | None = None,
) -> np.ndarray:
    """Compute exact per-vector FP16 `(scale, bias)` (`-0.5 * ||d_c||^2`, using full-D norm if PCA-projected)."""
    u_sq = np.sum(u64 * u64, axis=1)
    dot_xu = np.sum(x64 * u64, axis=1)
    s_mmse = np.where(u_sq > 1e-12, dot_xu / np.maximum(u_sq, 1e-12), 0.0)
    if unbiased:
        min_dot = np.maximum(1e-6 * np.sqrt(np.maximum(x_sq * u_sq, 0.0)), 1e-12)
        s_raw = np.where(
            (x_sq > 1e-12) & (dot_xu > min_dot),
            np.minimum(x_sq / np.maximum(dot_xu, 1e-12), 65504.0),
            np.clip(s_mmse, 0.0, 65504.0),
        )
    else:
        s_raw = np.clip(s_mmse, 0.0, 65504.0)
    norm_sq_for_bias = x_sq if full_norm_sq is None else np.asarray(full_norm_sq, dtype=np.float64)
    sb = np.empty((x64.shape[0], 2), dtype=np.float16)
    sb[:, 0] = s_raw.astype(np.float16)
    sb[:, 1] = np.clip(-0.5 * norm_sq_for_bias, -65504.0, 0.0).astype(np.float16)
    return sb


def _quantize_osq_odd_chunk(
    x_chunk: np.ndarray,
    *,
    bits: int,
    clip_sigma: float,
    unbiased: bool,
    full_norm_sq: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Quantize `[M, D]` rotated centered float32 rows onto symmetric odd grid `2*q - L`."""
    levels_max = float((1 << bits) - 1)  # 3.0 for 2-bit, 15.0 for 4-bit
    x64 = x_chunk.astype(np.float64, copy=False)
    x_sq = np.sum(x64 * x64, axis=1)
    sig = np.sqrt(x_sq / float(x_chunk.shape[1])).astype(np.float32)[:, None]
    step = np.maximum((np.float32(clip_sigma) * sig) / np.float32(levels_max), np.float32(1e-12))
    q_idx = np.clip(
        np.floor((x_chunk / step + np.float32(levels_max)) * np.float32(0.5) + np.float32(0.5)),
        0.0,
        levels_max,
    ).astype(np.uint8)
    u64 = 2.0 * q_idx.astype(np.float64) - levels_max
    sb = _finalize_scale_bias_chunk(x64, x_sq, u64, unbiased=unbiased, full_norm_sq=full_norm_sq)
    return q_idx, sb


def _quantize_ntq_4b_chunk(
    x_chunk: np.ndarray,
    *,
    unbiased: bool,
    full_norm_sq: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Quantize `[M, D]` rotated centered float32 rows via conditional-normal 16-level Lloyd-Max (`quantMode=1`)."""
    x64 = x_chunk.astype(np.float64, copy=False)
    x_sq = np.sum(x64 * x64, axis=1)
    sig = np.maximum(np.sqrt(x_sq / float(x_chunk.shape[1])).astype(np.float32), np.float32(1e-12))[:, None]
    q_idx = np.searchsorted(NTQ_4B_EDGES_F32, x_chunk / sig).astype(np.uint8)
    u64 = NTQ_4B_CENTROIDS_F32[q_idx].astype(np.float64)
    sb = _finalize_scale_bias_chunk(x64, x_sq, u64, unbiased=unbiased, full_norm_sq=full_norm_sq)
    return q_idx, sb


def _quantize_ecsq_4b_chunk(
    x_chunk: np.ndarray,
    *,
    step_sigma: float = ECSQ_4B_DEFAULT_STEP_SIGMA,
    deadzone_mult: float = ECSQ_4B_DEFAULT_DEADZONE_MULT,
    unbiased: bool = True,
    full_norm_sq: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Quantize `[M, D]` rows with dead-zone entropy-constrained scalar quantizer (`quantMode=2`).

    Produces unsigned 4-bit codes `k = q + 8 in [1..15]` (`k = 8` is the dead-zone `0` mode)
    reconstructing directly as `u(k) = k - 8 in [-7..+7]` for zero-LUT SDOT scoring.
    """
    x64 = x_chunk.astype(np.float64, copy=False)
    x_sq = np.sum(x64 * x64, axis=1)
    sig = np.maximum(np.sqrt(x_sq / float(x_chunk.shape[1])).astype(np.float32), np.float32(1e-12))[:, None]
    delta = sig * np.float32(step_sigma)
    ax = np.abs(x_chunk)
    dz = np.float32(0.5 * deadzone_mult) * delta
    mag = np.where(ax < dz, np.float32(0.0), np.floor((ax - dz) / delta) + np.float32(1.0))
    mag = np.clip(mag, np.float32(0.0), np.float32(ECSQ_4B_MAX_LEVEL)).astype(np.int16)
    q_signed = (np.sign(x_chunk).astype(np.int16) * mag).astype(np.int16)
    q_idx = (q_signed + np.int16(8)).astype(np.uint8)
    u64 = q_signed.astype(np.float64)
    sb = _finalize_scale_bias_chunk(x64, x_sq, u64, unbiased=unbiased, full_norm_sq=full_norm_sq)
    return q_idx, sb


def _make_deterministic_ortho(dim: int, seed: int) -> np.ndarray:
    """Deterministic Haar-orthogonal matrix via QR factorization (for generic `dim % 32 == 0` PCA targets)."""
    rng = np.random.default_rng(int(seed))
    a = rng.standard_normal((dim, dim)).astype(np.float64)
    q, r = np.linalg.qr(a)
    diag_sign = np.sign(np.diag(r))
    diag_sign[diag_sign == 0.0] = 1.0
    return np.ascontiguousarray((q * diag_sign[None, :]).astype(np.float32), dtype=np.float32)


def fit_pca_rot_matrix(
    vectors_unit: np.ndarray,
    mu_in: np.ndarray,
    output_dim: int,
    *,
    zero_mask: np.ndarray | None = None,
    pca_rotation: PcaRotationMode = "auto",
    seed: int = DEFAULT_FWHT_SEED,
    sample_rows: int = 25000,
) -> np.ndarray:
    """Fit fused global orthogonal PCA-Rotation matrix `W_k = V_k H_k` as `float16[inputDim, outputDim]`.

    Eliminates sorted-PCA block-RMS skew at 0 B / 0% runtime cost by folding deterministic signed
    Paley `H_12`, `Q_3 + snake3`, `fwht128x2`, or QR orthogonal rotation directly into `V_k`.
    """
    arr = np.asarray(vectors_unit, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"vectors_unit must be 2D [N, inputDim], got shape {arr.shape}")
    n_vecs, input_dim = int(arr.shape[0]), int(arr.shape[1])
    k = validate_v3_dim(output_dim, rot_mode=ROT_MODE_FUSED_PCA_ROT, has_pca=True)
    if k > input_dim:
        raise ValueError(f"pca_dim={k} cannot exceed input_dim={input_dim}")
    if pca_rotation not in ("auto", "paley_h12", "q3_snake3", "fwht128x2", "qr"):
        raise ValueError(f"Unsupported pca_rotation {pca_rotation!r}")

    zm = _validate_zero_mask(zero_mask, n_vecs)
    nz_idx = np.arange(n_vecs, dtype=np.int64) if zm is None else np.flatnonzero(~zm)
    if nz_idx.size == 0:
        v_k = np.eye(input_dim, k, dtype=np.float32)
    else:
        if nz_idx.size > int(sample_rows):
            pick = np.linspace(0, nz_idx.size - 1, int(sample_rows), dtype=np.int64)
            nz_idx = nz_idx[pick]
        samp = np.asarray(arr[nz_idx], dtype=np.float64) - np.asarray(mu_in, dtype=np.float64)[None, :]
        cov = (samp.T @ samp) / float(max(1, samp.shape[0]))
        _, eigvecs = np.linalg.eigh(cov)
        v_k64 = eigvecs[:, ::-1][:, :k].copy()
        # Canonicalize column signs deterministically across BLAS/LAPACK backends.
        max_rows = np.argmax(np.abs(v_k64), axis=0)
        col_signs = np.where(v_k64[max_rows, np.arange(k)] < 0.0, -1.0, 1.0)
        v_k = np.ascontiguousarray((v_k64 * col_signs[None, :]).astype(np.float32), dtype=np.float32)

    eff_rot = pca_rotation
    if eff_rot == "auto":
        if k % 96 == 0 and (k // 12) >= 8 and _is_power_of_two(k // 12):
            eff_rot = "paley_h12"
        elif k % 128 == 0:
            eff_rot = "fwht128x2"
        else:
            eff_rot = "qr"

    if eff_rot == "paley_h12":
        w_k = rotate_paley_h12(v_k, seed=int(seed))
    elif eff_rot == "q3_snake3":
        perm = snake3_permutation(k)
        w_k = rotate_factorized_q3(np.ascontiguousarray(v_k[:, perm]), seed=int(seed))
    elif eff_rot == "fwht128x2":
        w_k = fwht128x2(v_k, seed=int(seed))
    else:
        w_k = np.ascontiguousarray(v_k @ _make_deterministic_ortho(k, int(seed)), dtype=np.float32)
    return np.ascontiguousarray(w_k.astype(np.float16), dtype=np.float16)


def encode_osq_2b(
    d_centered_rot: np.ndarray,
    *,
    clip_sigma: float = OSQ_2B_DEFAULT_CLIP_SIGMA,
    unbiased: bool = True,
    zero_mask: np.ndarray | None = None,
    rot_mode: int = ROT_MODE_FWHT128X2,
    has_pca: bool = False,
    full_norm_sq: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode `(N, D)` rotated centered vectors into `osq_2b` FastScan blocks + FP16 `(scale, bias)`.

    Returns `(blk_packed [n_blocks, D // 4, 32] uint8, scale_bias_f16 [N, 2] float16)` (`260 B/vec` @ `D=1024`).
    Rows marked True in `zero_mask` receive the `.vpack v3` zero-norm sentinel `(scale=0.0, bias=+1.0)`.
    """
    arr = np.asarray(d_centered_rot, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array [N, D], got shape {arr.shape}")
    n_vecs, dim = int(arr.shape[0]), validate_v3_dim(int(arr.shape[1]), rot_mode=rot_mode, has_pca=has_pca)
    cs = _validate_clip_sigma(clip_sigma)
    zm = _validate_zero_mask(zero_mask, n_vecs)
    fn2 = None
    if full_norm_sq is not None:
        fn2 = np.asarray(full_norm_sq, dtype=np.float64)
        if fn2.ndim != 1 or int(fn2.shape[0]) != n_vecs:
            raise ValueError(f"full_norm_sq must be 1D of length {n_vecs}, got shape {fn2.shape}")
    if n_vecs == 0:
        return np.empty((0, dim // 4, 32), dtype=np.uint8), np.empty((0, 2), dtype=np.float16)

    n_blocks = (n_vecs + 31) // 32
    blk_out = np.empty((n_blocks, dim // 4, 32), dtype=np.uint8)
    sb_out = np.empty((n_vecs, 2), dtype=np.float16)
    # Chunk on multiples of 32 vectors so every chunk maps to whole 32-vector FastScan blocks.
    chunk_rows = (_OSQ_ENCODE_CHUNK_ROWS // 32) * 32
    for st in range(0, n_vecs, chunk_rows):
        ed = min(st + chunk_rows, n_vecs)
        fn2_sub = fn2[st:ed] if fn2 is not None else None
        q_idx, sb = _quantize_osq_odd_chunk(
            arr[st:ed], bits=2, clip_sigma=cs, unbiased=unbiased, full_norm_sq=fn2_sub
        )
        if zm is not None:
            zm_sub = zm[st:ed]
            if bool(np.any(zm_sub)):
                q_idx[zm_sub] = np.uint8(0)
                sb[zm_sub, 0] = np.float16(0.0)
                sb[zm_sub, 1] = np.float16(1.0)
        b0 = st // 32
        b1 = (ed + 31) // 32
        blk_out[b0:b1] = pack_osq_2b_fastscan_blocks(q_idx)
        sb_out[st:ed] = sb
    return blk_out, sb_out


def encode_osq_4b(
    d_centered_rot: np.ndarray,
    *,
    clip_sigma: float = OSQ_4B_DEFAULT_CLIP_SIGMA,
    unbiased: bool = True,
    zero_mask: np.ndarray | None = None,
    rot_mode: int = ROT_MODE_FWHT128X2,
    has_pca: bool = False,
    quant_mode: int = QUANT_MODE_OSQ_UNIFORM,
    full_norm_sq: np.ndarray | None = None,
    ecsq_step_sigma: float = ECSQ_4B_DEFAULT_STEP_SIGMA,
    ecsq_deadzone_mult: float = ECSQ_4B_DEFAULT_DEADZONE_MULT,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode `(N, D)` rotated centered vectors into wire-aligned 2-nibble `osq_4b` / `ntq_4b` / `ecsq_4b` codes.

    Returns `(codes_4b [N, D // 2] uint8, scale_bias_f16 [N, 2] float16)` (`516 B/vec` @ `D=1024`).
    Rows marked True in `zero_mask` receive the `.vpack v3` zero-norm sentinel `(scale=0.0, bias=+1.0)`.
    """
    arr = np.asarray(d_centered_rot, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array [N, D], got shape {arr.shape}")
    qm = validate_quant_mode(quant_mode)
    n_vecs, dim = int(arr.shape[0]), validate_v3_dim(int(arr.shape[1]), rot_mode=rot_mode, has_pca=has_pca)
    cs = _validate_clip_sigma(clip_sigma)
    zm = _validate_zero_mask(zero_mask, n_vecs)
    fn2 = None
    if full_norm_sq is not None:
        fn2 = np.asarray(full_norm_sq, dtype=np.float64)
        if fn2.ndim != 1 or int(fn2.shape[0]) != n_vecs:
            raise ValueError(f"full_norm_sq must be 1D of length {n_vecs}, got shape {fn2.shape}")
    if qm == QUANT_MODE_ECSQ_4B:
        ecsq_step_sigma = _validate_clip_sigma(ecsq_step_sigma)
        ecsq_deadzone_mult = _validate_clip_sigma(ecsq_deadzone_mult)
    if n_vecs == 0:
        return np.empty((0, dim // 2), dtype=np.uint8), np.empty((0, 2), dtype=np.float16)

    codes_out = np.empty((n_vecs, dim // 2), dtype=np.uint8)
    sb_out = np.empty((n_vecs, 2), dtype=np.float16)
    zero_code = np.uint8(8) if qm == QUANT_MODE_ECSQ_4B else np.uint8(0)
    for st in range(0, n_vecs, _OSQ_ENCODE_CHUNK_ROWS):
        ed = min(st + _OSQ_ENCODE_CHUNK_ROWS, n_vecs)
        fn2_sub = fn2[st:ed] if fn2 is not None else None
        if qm == QUANT_MODE_OSQ_UNIFORM:
            q_idx, sb = _quantize_osq_odd_chunk(
                arr[st:ed], bits=4, clip_sigma=cs, unbiased=unbiased, full_norm_sq=fn2_sub
            )
        elif qm == QUANT_MODE_NTQ_4B:
            q_idx, sb = _quantize_ntq_4b_chunk(arr[st:ed], unbiased=unbiased, full_norm_sq=fn2_sub)
        else:
            q_idx, sb = _quantize_ecsq_4b_chunk(
                arr[st:ed],
                step_sigma=ecsq_step_sigma,
                deadzone_mult=ecsq_deadzone_mult,
                unbiased=unbiased,
                full_norm_sq=fn2_sub,
            )
        if zm is not None:
            zm_sub = zm[st:ed]
            if bool(np.any(zm_sub)):
                q_idx[zm_sub] = zero_code
                sb[zm_sub, 0] = np.float16(0.0)
                sb[zm_sub, 1] = np.float16(1.0)
        codes_out[st:ed] = pack_osq_4b_sdot_codes(q_idx)
        sb_out[st:ed] = sb
    return codes_out, sb_out


def quantize_osq_query_i8(
    q_c_rot: np.ndarray,
    *,
    bits: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Quantize `[Q, D]` rotated queries to symmetric `int8` for NEON `vdotq_s32` / portable SDOT.

    Returns `(q_i8 [Q, D] int8, q_scale [Q] f32, q_sum_i8 [Q] f32, q_bad [Q] uint8)`.
    """
    if bits not in (2, 4):
        raise ValueError(f"bits must be 2 or 4, got {bits!r}")
    qr = np.ascontiguousarray(q_c_rot, dtype=np.float32)
    if qr.ndim != 2:
        raise ValueError(f"q_c_rot must be 2D [Q, D], got shape {qr.shape}")
    q_n, dim = int(qr.shape[0]), int(qr.shape[1])
    if q_n == 0:
        return (
            np.empty((0, dim), dtype=np.int8),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.uint8),
        )
    levels_max = float((1 << bits) - 1)
    q_bad_bool = ~np.all(np.isfinite(qr), axis=-1)
    q_safe = np.where(q_bad_bool[:, None], np.float32(0.0), qr)
    q_absmax = np.max(np.abs(q_safe), axis=-1)
    q_scale = np.where(q_absmax > np.float32(1e-12), q_absmax / np.float32(127.0), np.float32(0.0)).astype(
        np.float32
    )
    safe_scale = np.where(q_scale > np.float32(0.0), q_scale, np.float32(1.0))
    q_i8 = np.where(
        q_scale[:, None] > np.float32(0.0),
        np.clip(np.rint(q_safe / safe_scale[:, None]), -127.0, 127.0),
        np.float32(0.0),
    ).astype(np.int8)
    q_sum = (
        np.float32(levels_max) * np.sum(q_i8.astype(np.int32), axis=-1).astype(np.float32) * q_scale
    ).astype(np.float32)
    return (
        np.ascontiguousarray(q_i8, dtype=np.int8),
        np.ascontiguousarray(q_scale, dtype=np.float32),
        np.ascontiguousarray(q_sum, dtype=np.float32),
        np.ascontiguousarray(q_bad_bool.astype(np.uint8), dtype=np.uint8),
    )


# ---------------------------------------------------------------------------
# 3. Public Scoring & Top-K APIs (`osq_2b` & `osq_4b`)
# ---------------------------------------------------------------------------


def _validate_queries_and_const(
    q_c_rot: np.ndarray,
    q_const: np.ndarray,
    *,
    expected_dim: int,
) -> tuple[np.ndarray, np.ndarray, bool]:
    qr = np.ascontiguousarray(q_c_rot, dtype=np.float32)
    was_1d = qr.ndim == 1
    if was_1d:
        qr = qr[None, :]
    if qr.ndim != 2:
        raise ValueError(f"q_c_rot must be 1D or 2D, got shape {qr.shape}")
    if int(qr.shape[1]) != expected_dim:
        raise ValueError(f"q_c_rot dim {int(qr.shape[1])} != index dim {expected_dim}")
    qc = np.ascontiguousarray(np.atleast_1d(q_const), dtype=np.float32)
    if qc.size != int(qr.shape[0]):
        raise ValueError(f"q_const size {qc.size} != Q={int(qr.shape[0])}")
    return qr, qc, was_1d


def _select_topk_from_scores_np(
    scores: np.ndarray,
    cand_ids: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic `(-score, id)` Top-K selection with NaN exclusion matching C++ `OsqMinTopK`."""
    q_n = int(scores.shape[0])
    out_i = np.full((q_n, k), -1, dtype=np.int32)
    out_s = np.full((q_n, k), -1e30, dtype=np.float32)
    if cand_ids.size == 0:
        return out_i, out_s
    for qi in range(q_n):
        row = scores[qi]
        valid = np.flatnonzero(~np.isnan(row))
        if valid.size == 0:
            continue
        v_ids = cand_ids[valid]
        v_sc = row[valid]
        take = min(int(k), int(v_ids.size))
        order = np.lexsort((v_ids, -v_sc))[:take]
        out_i[qi, :take] = v_ids[order]
        out_s[qi, :take] = v_sc[order]
    return out_i, out_s


def _score_osq_2b_numpy_ref(
    qr: np.ndarray,
    qc: np.ndarray,
    blk_packed: np.ndarray,
    sb_f16: np.ndarray,
    n_docs: int,
    allow_bitset: np.ndarray | None,
) -> np.ndarray:
    q_n = int(qr.shape[0])
    q_bad = (~np.all(np.isfinite(qr), axis=-1)) | np.isnan(qc)
    allowed_mask = _ck._unpack_allow_bitset_mask(allow_bitset, n_docs)
    codes_u8 = unpack_osq_2b_fastscan_blocks(blk_packed, n_docs)
    u_f32 = (2.0 * codes_u8.astype(np.float32) - np.float32(3.0)).astype(np.float32)
    scales = sb_f16[:, 0].astype(np.float32)
    biases = sb_f16[:, 1].astype(np.float32)
    zero_m = biases > np.float32(0.0)
    doc_nan = np.isnan(scales) | np.isnan(biases)

    # Compute dot products on safe finite queries to prevent spurious runtime warnings.
    q_safe = np.where(q_bad[:, None], np.float32(0.0), qr)
    dots = q_safe @ u_f32.T
    out = np.ascontiguousarray(qc[:, None] + dots * scales[None, :] + biases[None, :], dtype=np.float32)
    if bool(np.any(zero_m)):
        out[:, zero_m] = np.float32(0.0)
    if bool(np.any(doc_nan)):
        out[:, doc_nan] = np.float32(np.nan)
    if bool(np.any(q_bad)):
        out[q_bad, :] = np.float32(np.nan)
    if allowed_mask is not None:
        out[:, ~allowed_mask] = np.float32(-1e30)
    return out


def score_osq_2b_cpu(
    q_c_rot: np.ndarray,
    q_const: np.ndarray,
    blk_packed: np.ndarray,
    scale_bias_f16: np.ndarray,
    *,
    num_vectors: int | None = None,
    allow_bitset: np.ndarray | None = None,
    cpu_backend: CpuBackendMode = "auto",
    max_threads: int = 0,
) -> np.ndarray:
    """Score `[Q, N]` (or `[N]` for 1D query) exact FP32 similarities over `osq_2b` FastScan blocks."""
    pb = np.ascontiguousarray(blk_packed, dtype=np.uint8)
    sb = np.ascontiguousarray(scale_bias_f16, dtype=np.float16)
    if pb.ndim != 3 or int(pb.shape[2]) != 32:
        raise ValueError(f"blk_packed must have shape [n_blocks, D // 4, 32], got {pb.shape}")
    dim = int(pb.shape[1]) * 4
    if dim <= 0:
        raise ValueError(f"Invalid blk_packed width for osq_2b: {pb.shape}")
    n_docs = int(sb.shape[0]) if num_vectors is None else int(num_vectors)
    if sb.ndim != 2 or sb.shape != (n_docs, 2):
        raise ValueError(f"scale_bias_f16 must have shape ({n_docs}, 2), got {sb.shape}")
    if n_docs > int(pb.shape[0]) * 32:
        raise ValueError(f"num_vectors={n_docs} exceeds blk_packed capacity {int(pb.shape[0]) * 32}")

    qr, qc, was_1d = _validate_queries_and_const(q_c_rot, q_const, expected_dim=dim)
    q_n = int(qr.shape[0])
    if q_n == 0 or n_docs == 0:
        empty = np.empty((q_n, n_docs), dtype=np.float32)
        return empty[0] if was_1d else empty

    bs_arr, bs_ptr, bs_words = _ck._prepare_allow_bitset(allow_bitset, n_docs)
    if allow_bitset is not None and bs_words == 0:
        full = np.full((q_n, n_docs), np.float32(-1e30), dtype=np.float32)
        return full[0] if was_1d else full

    kmode = _resolve_osq_kernel_mode(cpu_backend)
    lib = _load_osq_native_lib(kmode)
    if lib is not None:
        sb_u16 = sb.view(np.uint16)
        out = np.empty((q_n, n_docs), dtype=np.float32)
        lib.fast_osq_2b_score_dense(
            qr.ctypes.data,
            qc.ctypes.data,
            pb.ctypes.data,
            sb_u16.ctypes.data,
            int(q_n),
            int(n_docs),
            int(dim),
            int(max_threads),
            bs_ptr,
            int(bs_words),
            out.ctypes.data,
        )
        del bs_arr
        return out[0] if was_1d else out

    del bs_arr
    out = _score_osq_2b_numpy_ref(qr, qc, pb, sb, n_docs, allow_bitset)
    return out[0] if was_1d else out


def topk_osq_2b_fastscan(
    q_c_rot: np.ndarray,
    q_const: np.ndarray,
    blk_packed: np.ndarray,
    scale_bias_f16: np.ndarray,
    *,
    num_vectors: int | None = None,
    k: int = 10,
    polish_extra: int = 32,
    allow_bitset: np.ndarray | None = None,
    cpu_backend: CpuBackendMode = "auto",
    max_threads: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """4-query-tiled 2D-pair `vqtbl1q_u8` FastScan Top-K for `osq_2b` returning `(indices, scores)`.

    When `polish_extra > 0` (default `32`), recomputes exact FP32 `osq_2b` scores on the top
    `min(N, k + polish_extra)` Stage-1a survivors for exact tie-breaking and `<= 1e-4` parity
    with `score_osq_2b_cpu`. Set `polish_extra=0` for pure raw 7-bit LUT FastScan scores.
    """
    if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)) or int(k) <= 0:
        raise ValueError(f"k must be a positive integer, got {k!r}")
    if (
        isinstance(polish_extra, (bool, np.bool_))
        or not isinstance(polish_extra, (int, np.integer))
        or int(polish_extra) < 0
    ):
        raise ValueError(f"polish_extra must be a non-negative integer, got {polish_extra!r}")
    eff_k = int(k)
    eff_polish = int(polish_extra)

    pb = np.ascontiguousarray(blk_packed, dtype=np.uint8)
    sb = np.ascontiguousarray(scale_bias_f16, dtype=np.float16)
    if pb.ndim != 3 or int(pb.shape[2]) != 32:
        raise ValueError(f"blk_packed must have shape [n_blocks, D // 4, 32], got {pb.shape}")
    dim = int(pb.shape[1]) * 4
    if dim <= 0:
        raise ValueError(f"Invalid blk_packed width for osq_2b: {pb.shape}")
    n_docs = int(sb.shape[0]) if num_vectors is None else int(num_vectors)
    if sb.ndim != 2 or sb.shape != (n_docs, 2):
        raise ValueError(f"scale_bias_f16 must have shape ({n_docs}, 2), got {sb.shape}")
    if n_docs > int(pb.shape[0]) * 32:
        raise ValueError(f"num_vectors={n_docs} exceeds blk_packed capacity {int(pb.shape[0]) * 32}")

    qr, qc, was_1d = _validate_queries_and_const(q_c_rot, q_const, expected_dim=dim)
    q_n = int(qr.shape[0])
    bs_arr, bs_ptr, bs_words = _ck._prepare_allow_bitset(allow_bitset, n_docs)

    if q_n == 0 or n_docs == 0 or (allow_bitset is not None and bs_words == 0):
        del bs_arr
        ei = np.full((q_n, eff_k), -1, dtype=np.int32)
        es = np.full((q_n, eff_k), -1e30, dtype=np.float32)
        return (ei[0], es[0]) if was_1d else (ei, es)

    kmode = _resolve_osq_kernel_mode(cpu_backend)
    lib = _load_osq_native_lib(kmode)
    if lib is not None:
        sb_u16 = sb.view(np.uint16)
        out_i = np.empty((q_n, eff_k), dtype=np.int32)
        out_s = np.empty((q_n, eff_k), dtype=np.float32)
        lib.fast_osq_2b_topk_fastscan(
            qr.ctypes.data,
            qc.ctypes.data,
            pb.ctypes.data,
            sb_u16.ctypes.data,
            int(q_n),
            int(n_docs),
            int(dim),
            eff_k,
            eff_polish,
            int(max_threads),
            bs_ptr,
            int(bs_words),
            out_i.ctypes.data,
            out_s.ctypes.data,
        )
        del bs_arr
        return (out_i[0], out_s[0]) if was_1d else (out_i, out_s)

    del bs_arr
    allowed_mask = _ck._unpack_allow_bitset_mask(allow_bitset, n_docs)
    cand_ids = (
        np.arange(n_docs, dtype=np.int32)
        if allowed_mask is None
        else np.flatnonzero(allowed_mask).astype(np.int32)
    )
    if cand_ids.size == 0:
        ei = np.full((q_n, eff_k), -1, dtype=np.int32)
        es = np.full((q_n, eff_k), -1e30, dtype=np.float32)
        return (ei[0], es[0]) if was_1d else (ei, es)
    full_scores = _score_osq_2b_numpy_ref(qr, qc, pb, sb, n_docs, None)
    sub_scores = full_scores[:, cand_ids]
    out_i, out_s = _select_topk_from_scores_np(sub_scores, cand_ids, eff_k)
    return (out_i[0], out_s[0]) if was_1d else (out_i, out_s)


def _score_osq_4b_numpy_ref(
    qr: np.ndarray,
    qc: np.ndarray,
    codes_4b: np.ndarray,
    sb_f16: np.ndarray,
    *,
    allow_bitset: np.ndarray | None,
    quantize_query_i8: bool,
    quant_mode: int = QUANT_MODE_OSQ_UNIFORM,
) -> np.ndarray:
    qm = validate_quant_mode(quant_mode)
    n_docs = int(codes_4b.shape[0])
    q_bad = (~np.all(np.isfinite(qr), axis=-1)) | np.isnan(qc)
    allowed_mask = _ck._unpack_allow_bitset_mask(allow_bitset, n_docs)
    codes_u8 = unpack_osq_4b_sdot_codes(codes_4b)
    scales = sb_f16[:, 0].astype(np.float32)
    biases = sb_f16[:, 1].astype(np.float32)
    zero_m = biases > np.float32(0.0)
    doc_nan = np.isnan(scales) | np.isnan(biases)

    if quantize_query_i8:
        q_i8, q_sc, q_sum, _ = quantize_osq_query_i8(qr, bits=4)
        if qm == QUANT_MODE_OSQ_UNIFORM:
            # Exact int32 dot product matching NEON vdotq_s32 and portable C++ bit-for-bit!
            dots_i32 = q_i8.astype(np.int32) @ codes_u8.astype(np.int32).T
            ip_f32 = dots_i32.astype(np.float32) * (np.float32(2.0) * q_sc[:, None]) - q_sum[:, None]
        elif qm == QUANT_MODE_NTQ_4B:
            # Exact int32 LUT dot product matching NEON vqtbl1q_s8 + vdotq_s32 bit-for-bit!
            lut_vals = NTQ_4B_CENTROIDS_I8[codes_u8].astype(np.int32)
            dots_i32 = q_i8.astype(np.int32) @ lut_vals.T
            ip_f32 = dots_i32.astype(np.float32) * (q_sc[:, None] * np.float32(NTQ_4B_I8_SCALE))
        else:
            # ECSQ-4b (`u = k - 8`): exact int32 dot product matching zero-LUT SDOT bit-for-bit!
            dots_i32 = q_i8.astype(np.int32) @ codes_u8.astype(np.int32).T
            q_sum8 = (np.float32(8.0) * np.sum(q_i8.astype(np.int32), axis=-1).astype(np.float32) * q_sc).astype(
                np.float32
            )
            ip_f32 = dots_i32.astype(np.float32) * q_sc[:, None] - q_sum8[:, None]
    else:
        q_safe = np.where(q_bad[:, None], np.float32(0.0), qr)
        if qm == QUANT_MODE_OSQ_UNIFORM:
            u_f32 = (2.0 * codes_u8.astype(np.float32) - np.float32(15.0)).astype(np.float32)
        elif qm == QUANT_MODE_NTQ_4B:
            u_f32 = NTQ_4B_CENTROIDS_F32[codes_u8]
        else:
            u_f32 = (codes_u8.astype(np.float32) - np.float32(8.0)).astype(np.float32)
        ip_f32 = q_safe @ u_f32.T

    out = np.ascontiguousarray(qc[:, None] + ip_f32 * scales[None, :] + biases[None, :], dtype=np.float32)
    if bool(np.any(zero_m)):
        out[:, zero_m] = np.float32(0.0)
    if bool(np.any(doc_nan)):
        out[:, doc_nan] = np.float32(np.nan)
    if bool(np.any(q_bad)):
        out[q_bad, :] = np.float32(np.nan)
    if allowed_mask is not None:
        out[:, ~allowed_mask] = np.float32(-1e30)
    return out


def score_osq_4b_cpu(
    q_c_rot: np.ndarray,
    q_const: np.ndarray,
    codes_4b: np.ndarray,
    scale_bias_f16: np.ndarray,
    *,
    allow_bitset: np.ndarray | None = None,
    quantize_query_i8: bool = True,
    quant_mode: int = QUANT_MODE_OSQ_UNIFORM,
    cpu_backend: CpuBackendMode = "auto",
    max_threads: int = 0,
) -> np.ndarray:
    """Score `[Q, N]` (or `[N]` for 1D query) similarities over `osq_4b` / `ntq_4b` / `ecsq_4b` packed codes."""
    qm = validate_quant_mode(quant_mode)
    cd = np.ascontiguousarray(codes_4b, dtype=np.uint8)
    sb = np.ascontiguousarray(scale_bias_f16, dtype=np.float16)
    if cd.ndim != 2 or int(cd.shape[1]) <= 0 or (int(cd.shape[1]) % 16) != 0:
        raise ValueError(f"codes_4b must have shape [N, D // 2] with (D // 2) % 16 == 0, got {cd.shape}")
    n_docs, dim = int(cd.shape[0]), int(cd.shape[1]) * 2
    if sb.ndim != 2 or sb.shape != (n_docs, 2):
        raise ValueError(f"scale_bias_f16 must have shape ({n_docs}, 2), got {sb.shape}")

    qr, qc, was_1d = _validate_queries_and_const(q_c_rot, q_const, expected_dim=dim)
    q_n = int(qr.shape[0])
    if q_n == 0 or n_docs == 0:
        empty = np.empty((q_n, n_docs), dtype=np.float32)
        return empty[0] if was_1d else empty

    bs_arr, bs_ptr, bs_words = _ck._prepare_allow_bitset(allow_bitset, n_docs)
    if allow_bitset is not None and bs_words == 0:
        del bs_arr
        full = np.full((q_n, n_docs), np.float32(-1e30), dtype=np.float32)
        return full[0] if was_1d else full

    kmode = _resolve_osq_kernel_mode(cpu_backend)
    lib = _load_osq_native_lib(kmode) if quantize_query_i8 else None
    if lib is not None:
        q_i8, q_sc, q_sum, q_bad = quantize_osq_query_i8(qr, bits=4)
        q_bad = np.ascontiguousarray((q_bad != 0) | np.isnan(qc), dtype=np.uint8)
        sb_u16 = sb.view(np.uint16)
        out = np.empty((q_n, n_docs), dtype=np.float32)
        if qm == QUANT_MODE_NTQ_4B:
            q_lut_sc = np.ascontiguousarray(q_sc * np.float32(NTQ_4B_I8_SCALE), dtype=np.float32)
            lib.fast_ntq_4b_score_dense(
                q_i8.ctypes.data,
                q_lut_sc.ctypes.data,
                qc.ctypes.data,
                q_bad.ctypes.data,
                cd.ctypes.data,
                sb_u16.ctypes.data,
                NTQ_4B_CENTROIDS_I8.ctypes.data,
                int(q_n),
                int(n_docs),
                int(dim),
                int(max_threads),
                bs_ptr,
                int(bs_words),
                out.ctypes.data,
            )
        else:
            if qm == QUANT_MODE_ECSQ_4B:
                # Reuse zero-LUT SDOT kernel (`2.0 * (0.5 * q_sc) == q_sc`, exact exponent shift in IEEE-754).
                q_sc_eff = np.ascontiguousarray(q_sc * np.float32(0.5), dtype=np.float32)
                q_sum_eff = np.ascontiguousarray(
                    np.float32(8.0) * np.sum(q_i8.astype(np.int32), axis=-1).astype(np.float32) * q_sc,
                    dtype=np.float32,
                )
            else:
                q_sc_eff, q_sum_eff = q_sc, q_sum
            lib.fast_osq_4b_score_dense(
                q_i8.ctypes.data,
                q_sc_eff.ctypes.data,
                q_sum_eff.ctypes.data,
                qc.ctypes.data,
                q_bad.ctypes.data,
                cd.ctypes.data,
                sb_u16.ctypes.data,
                int(q_n),
                int(n_docs),
                int(dim),
                int(max_threads),
                bs_ptr,
                int(bs_words),
                out.ctypes.data,
            )
        del bs_arr
        return out[0] if was_1d else out

    del bs_arr
    out = _score_osq_4b_numpy_ref(
        qr, qc, cd, sb, allow_bitset=allow_bitset, quantize_query_i8=quantize_query_i8, quant_mode=qm
    )
    return out[0] if was_1d else out


def topk_osq_4b_fast(
    q_c_rot: np.ndarray,
    q_const: np.ndarray,
    codes_4b: np.ndarray,
    scale_bias_f16: np.ndarray,
    *,
    k: int = 10,
    allow_bitset: np.ndarray | None = None,
    quantize_query_i8: bool = True,
    quant_mode: int = QUANT_MODE_OSQ_UNIFORM,
    cpu_backend: CpuBackendMode = "auto",
    max_threads: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """4-query-tiled ARM NEON SDOT Top-K for `osq_4b` / `ntq_4b` / `ecsq_4b` returning `(indices, scores)`."""
    qm = validate_quant_mode(quant_mode)
    if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)) or int(k) <= 0:
        raise ValueError(f"k must be a positive integer, got {k!r}")
    eff_k = int(k)

    cd = np.ascontiguousarray(codes_4b, dtype=np.uint8)
    sb = np.ascontiguousarray(scale_bias_f16, dtype=np.float16)
    if cd.ndim != 2 or int(cd.shape[1]) <= 0 or (int(cd.shape[1]) % 16) != 0:
        raise ValueError(f"codes_4b must have shape [N, D // 2] with (D // 2) % 16 == 0, got {cd.shape}")
    n_docs, dim = int(cd.shape[0]), int(cd.shape[1]) * 2
    if sb.ndim != 2 or sb.shape != (n_docs, 2):
        raise ValueError(f"scale_bias_f16 must have shape ({n_docs}, 2), got {sb.shape}")

    qr, qc, was_1d = _validate_queries_and_const(q_c_rot, q_const, expected_dim=dim)
    q_n = int(qr.shape[0])
    bs_arr, bs_ptr, bs_words = _ck._prepare_allow_bitset(allow_bitset, n_docs)

    if q_n == 0 or n_docs == 0 or (allow_bitset is not None and bs_words == 0):
        del bs_arr
        ei = np.full((q_n, eff_k), -1, dtype=np.int32)
        es = np.full((q_n, eff_k), -1e30, dtype=np.float32)
        return (ei[0], es[0]) if was_1d else (ei, es)

    kmode = _resolve_osq_kernel_mode(cpu_backend)
    lib = _load_osq_native_lib(kmode) if quantize_query_i8 else None
    if lib is not None:
        q_i8, q_sc, q_sum, q_bad = quantize_osq_query_i8(qr, bits=4)
        q_bad = np.ascontiguousarray((q_bad != 0) | np.isnan(qc), dtype=np.uint8)
        sb_u16 = sb.view(np.uint16)
        out_i = np.empty((q_n, eff_k), dtype=np.int32)
        out_s = np.empty((q_n, eff_k), dtype=np.float32)
        if qm == QUANT_MODE_NTQ_4B:
            q_lut_sc = np.ascontiguousarray(q_sc * np.float32(NTQ_4B_I8_SCALE), dtype=np.float32)
            lib.fast_ntq_4b_topk_sdot(
                q_i8.ctypes.data,
                q_lut_sc.ctypes.data,
                qc.ctypes.data,
                q_bad.ctypes.data,
                cd.ctypes.data,
                sb_u16.ctypes.data,
                NTQ_4B_CENTROIDS_I8.ctypes.data,
                int(q_n),
                int(n_docs),
                int(dim),
                eff_k,
                int(max_threads),
                bs_ptr,
                int(bs_words),
                out_i.ctypes.data,
                out_s.ctypes.data,
            )
        else:
            if qm == QUANT_MODE_ECSQ_4B:
                q_sc_eff = np.ascontiguousarray(q_sc * np.float32(0.5), dtype=np.float32)
                q_sum_eff = np.ascontiguousarray(
                    np.float32(8.0) * np.sum(q_i8.astype(np.int32), axis=-1).astype(np.float32) * q_sc,
                    dtype=np.float32,
                )
            else:
                q_sc_eff, q_sum_eff = q_sc, q_sum
            lib.fast_osq_4b_topk_sdot(
                q_i8.ctypes.data,
                q_sc_eff.ctypes.data,
                q_sum_eff.ctypes.data,
                qc.ctypes.data,
                q_bad.ctypes.data,
                cd.ctypes.data,
                sb_u16.ctypes.data,
                int(q_n),
                int(n_docs),
                int(dim),
                eff_k,
                int(max_threads),
                bs_ptr,
                int(bs_words),
                out_i.ctypes.data,
                out_s.ctypes.data,
            )
        del bs_arr
        return (out_i[0], out_s[0]) if was_1d else (out_i, out_s)

    del bs_arr
    allowed_mask = _ck._unpack_allow_bitset_mask(allow_bitset, n_docs)
    cand_ids = (
        np.arange(n_docs, dtype=np.int32)
        if allowed_mask is None
        else np.flatnonzero(allowed_mask).astype(np.int32)
    )
    if cand_ids.size == 0:
        ei = np.full((q_n, eff_k), -1, dtype=np.int32)
        es = np.full((q_n, eff_k), -1e30, dtype=np.float32)
        return (ei[0], es[0]) if was_1d else (ei, es)
    sub_scores = _score_osq_4b_numpy_ref(
        qr,
        qc,
        np.ascontiguousarray(cd[cand_ids], dtype=np.uint8),
        np.ascontiguousarray(sb[cand_ids], dtype=np.float16),
        allow_bitset=None,
        quantize_query_i8=quantize_query_i8,
        quant_mode=qm,
    )
    out_i, out_s = _select_topk_from_scores_np(sub_scores, cand_ids, eff_k)
    return (out_i[0], out_s[0]) if was_1d else (out_i, out_s)


# ---------------------------------------------------------------------------
# 4. Lightweight Pure-CPU `OsqIndex` Convenience Class
# ---------------------------------------------------------------------------


def _prepare_osq_queries_cpu(
    queries: np.ndarray,
    mu_f32: np.ndarray,
    r1_f32: np.ndarray | None,
    r2_f32: np.ndarray | None,
    *,
    rot_mode: int = ROT_MODE_FWHT128X2,
    fwht_seed: int = DEFAULT_FWHT_SEED,
    sgha_signs: np.ndarray | None = None,
    pca_mean_f32: np.ndarray | None = None,
    pca_proj_f32: np.ndarray | None = None,
    query_cone_proj: QueryConeProjMode = "auto",
    mu_n2: float | None = None,
    cpu_backend: CpuBackendMode = "auto",
    max_threads: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool, np.ndarray, bool]:
    """L2-normalize, center (with optional `alpha*(q)` cone projection), optionally PCA-project, and rotate."""
    mode = validate_query_cone_proj(query_cone_proj)
    has_pca = pca_mean_f32 is not None and pca_proj_f32 is not None
    expected_in_dim = int(pca_mean_f32.shape[0]) if has_pca else int(mu_f32.shape[0])
    out_dim = int(mu_f32.shape[0])
    raw = np.asarray(queries, dtype=np.float32)
    was_1d = raw.ndim == 1
    if was_1d:
        raw = raw[None, :]
    if raw.ndim != 2:
        raise ValueError(f"queries must be 1D [D] or 2D [Q, D], got shape {raw.shape}")
    if int(raw.shape[1]) != expected_in_dim:
        raise ValueError(f"query dim {int(raw.shape[1])} != index dim {expected_in_dim}")
    if int(raw.shape[0]) == 0:
        return (
            np.empty((0, expected_in_dim), dtype=np.float32),
            np.empty((0, out_dim), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            was_1d,
            np.empty((0,), dtype=np.float32),
            False,
        )

    # Preserve non-finite queries so NaN propagates cleanly instead of being masked by l2_normalize_f32.
    q_bad = ~np.all(np.isfinite(raw), axis=-1)
    has_bad = bool(q_bad.any())
    q_safe = np.where(q_bad[:, None], np.float32(0.0), raw) if has_bad else raw
    q_norm_safe = l2_normalize_f32(q_safe)
    if has_bad:
        q_norm = q_norm_safe.copy()
        q_norm[q_bad, :] = np.float32(np.nan)
    else:
        q_norm = q_norm_safe

    center_mu = pca_mean_f32 if has_pca else mu_f32
    assert center_mu is not None
    q_scaled, q_const_ovr, a_safe, active, any_active = compute_query_cone_proj_cpu(
        q_norm, center_mu, query_cone_proj=mode, mu_n2=mu_n2
    )
    if not any_active:
        q_c = q_norm_safe - center_mu[None, :]
        q_sq = (q_c * q_c).sum(axis=-1, dtype=np.float32)
        q_raw_sq = (q_norm_safe * q_norm_safe).sum(axis=-1, dtype=np.float32)
        offset = np.where(q_raw_sq < np.float32(1e-12), np.float32(0.5), np.float32(1.0))
        q_const = (offset - np.float32(0.5) * q_sq).astype(np.float32)
    else:
        assert q_const_ovr is not None
        q_in = np.where(q_bad[:, None], np.float32(0.0), q_scaled) if has_bad else q_scaled
        q_c = q_in - center_mu[None, :]
        if bool(active.all()):
            q_const = q_const_ovr
        else:
            q_sq = (q_c * q_c).sum(axis=-1, dtype=np.float32)
            q_raw_sq = (q_norm_safe * q_norm_safe).sum(axis=-1, dtype=np.float32)
            offset = np.where(q_raw_sq < np.float32(1e-12), np.float32(0.5), np.float32(1.0))
            q_const_stock = (offset - np.float32(0.5) * q_sq).astype(np.float32)
            q_const = np.where(active, q_const_ovr, q_const_stock).astype(np.float32)

    q_in = q_c
    if has_pca:
        assert pca_proj_f32 is not None
        q_in = np.ascontiguousarray(q_c @ pca_proj_f32, dtype=np.float32)
    if has_pca and rot_mode == ROT_MODE_FUSED_PCA_ROT:
        q_rot = q_in
    else:
        q_rot = _rotate_osq_rows(
            q_in,
            rot_mode=rot_mode,
            seed=fwht_seed,
            r1=r1_f32,
            r2=r2_f32,
            signs=sgha_signs,
            cpu_backend=cpu_backend,
            max_threads=max_threads,
        )

    if has_bad:
        q_rot[q_bad, :] = np.float32(np.nan)
        q_const[q_bad] = np.float32(np.nan)
    return q_norm, q_rot, q_const, was_1d, a_safe, any_active


@dataclass
class OsqIndex:
    """Pure-CPU Odd-Scalar-Quantization dense vector index (`osq_2b` & `osq_4b`).

    Supports canonical `.vpack v3` rotations (`rotMode in {0, 1, 2, 4}`), optional fused global
    `PCA-Rot` (`pca_mean_f32` + `pca_proj_f16` with exact full-D bias), and 4-bit quantizers
    (`quantMode`: `0=osq_uniform`, `1=ntq_4b`, `2=ecsq_4b`).
    """

    codec: OsqCodec
    dim: int
    num_vectors: int
    fwht_seed: int
    clip_sigma: float
    unbiased: bool
    mu_f32: np.ndarray
    codes_packed: np.ndarray
    scale_bias_f16: np.ndarray
    rerank_fp16: np.ndarray | None = None
    cpu_backend: CpuBackendMode = "auto"
    max_threads: int = 0
    rot_mode: int = ROT_MODE_FWHT128X2
    quant_mode: int = QUANT_MODE_OSQ_UNIFORM
    pca_mean_f32: np.ndarray | None = None
    pca_proj_f16: np.ndarray | None = None
    vector_space: str | None = None
    _stored_depth: int | None = field(default=None, init=False, repr=False)
    _r1_f32: np.ndarray | None = field(default=None, init=False, repr=False)
    _r2_f32: np.ndarray | None = field(default=None, init=False, repr=False)
    _sgha_signs: np.ndarray | None = field(default=None, init=False, repr=False)
    _pca_proj_f32: np.ndarray | None = field(default=None, init=False, repr=False)
    _mu_n2_key: tuple[int, int, int] | None = field(default=None, init=False, repr=False)
    _mu_n2_f64: float = field(default=0.0, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.codec not in VALID_OSQ_CODECS:
            raise ValueError(f"Unsupported OSQ codec {self.codec!r}; expected one of {sorted(VALID_OSQ_CODECS)}")
        self.rot_mode = validate_rot_mode(self.rot_mode)
        self.quant_mode = validate_quant_mode(self.quant_mode)
        if self.codec == "osq_2b" and self.quant_mode != QUANT_MODE_OSQ_UNIFORM:
            raise ValueError(f"osq_2b only supports quant_mode=0 (osq_uniform), got {self.quant_mode}")
        if (self.pca_mean_f32 is None) != (self.pca_proj_f16 is None):
            raise ValueError("pca_mean_f32 and pca_proj_f16 must both be set or both be None")
        has_pca = self.pca_proj_f16 is not None
        if self.rot_mode == ROT_MODE_FUSED_PCA_ROT and not has_pca:
            raise ValueError("rot_mode=4 (fused_pca_rot) requires pca_mean_f32 and pca_proj_f16")
        self.dim = validate_v3_dim(self.dim, rot_mode=self.rot_mode, has_pca=has_pca)
        self.clip_sigma = _validate_clip_sigma(self.clip_sigma)
        self.fwht_seed = int(self.fwht_seed)
        if has_pca:
            assert self.pca_mean_f32 is not None and self.pca_proj_f16 is not None
            if self.pca_mean_f32.ndim != 1:
                raise ValueError(f"pca_mean_f32 must be 1D [inputDim], got shape {self.pca_mean_f32.shape}")
            in_d = int(self.pca_mean_f32.shape[0])
            if self.pca_proj_f16.ndim != 2 or self.pca_proj_f16.shape != (in_d, self.dim):
                raise ValueError(
                    f"pca_proj_f16 must have shape ({in_d}, {self.dim}), got {self.pca_proj_f16.shape}"
                )
            self._pca_proj_f32 = np.ascontiguousarray(self.pca_proj_f16.astype(np.float32), dtype=np.float32)
        if self.vector_space is not None:
            self.vector_space = validate_vector_space(self.vector_space, dim=self.input_dim)
        if self.rot_mode == ROT_MODE_FWHT128X2:
            if self.dim % 128 != 0:
                raise ValueError(f"rot_mode=0 (fwht128x2) requires dim % 128 == 0, got {self.dim}")
            self._r1_f32, self._r2_f32 = _cached_fwht_signs(self.dim, self.fwht_seed)
        elif self.rot_mode in (ROT_MODE_Q3_FWHT, ROT_MODE_H12_PALEY_FWHT):
            self._sgha_signs = _cached_sgha_signs(self.dim, self.fwht_seed)

    @property
    def has_pca(self) -> bool:
        return self.pca_proj_f16 is not None

    @property
    def input_dim(self) -> int:
        if self.pca_mean_f32 is not None:
            return int(self.pca_mean_f32.shape[0])
        return self.dim

    @property
    def num_docs(self) -> int:
        return self.num_vectors

    @property
    def is_multi_vector(self) -> bool:
        return False

    @property
    def osq_code_layout(self) -> Literal["fastscan_32", "nibble_packed"]:
        return "fastscan_32" if self.codec == "osq_2b" else "nibble_packed"

    @property
    def default_rerank_top_r(self) -> int:
        if self._stored_depth is not None:
            return self._stored_depth
        if self.rerank_fp16 is None:
            return 10
        return 32 if self.codec == "osq_2b" else 16

    def release_views(self) -> None:
        """Release all mmap-backed array views so parent `VPackV3MmapHandle.close()` unmaps cleanly."""
        self.mu_f32 = None  # type: ignore[assignment]
        self.codes_packed = None  # type: ignore[assignment]
        self.scale_bias_f16 = None  # type: ignore[assignment]
        self.rerank_fp16 = None
        self.pca_mean_f32 = None
        self.pca_proj_f16 = None
        self._pca_proj_f32 = None
        self._mu_n2_key = None

    def _mu_n2(self) -> float:
        mu = self.pca_mean_f32 if self.pca_mean_f32 is not None else self.mu_f32
        key = (id(mu), int(mu.ctypes.data), int(mu.size))
        if self._mu_n2_key != key:
            self._mu_n2_f64 = float(np.dot(mu.astype(np.float64), mu.astype(np.float64)))
            self._mu_n2_key = key
        return self._mu_n2_f64

    @property
    def bytes_per_vec(self) -> int:
        """Primary Stage-1 compressed bytes per vector (`260` for `osq_2b`, `516` for `osq_4b` at `D=1024`)."""
        code_bytes = self.dim // 4 if self.codec == "osq_2b" else self.dim // 2
        return code_bytes + 4

    @property
    def total_nbytes(self) -> int:
        """Total in-RAM byte footprint of codes, metadata, mean, optional PCA tables, and optional FP16 rerank store."""
        total = int(self.mu_f32.nbytes + self.codes_packed.nbytes + self.scale_bias_f16.nbytes)
        if self.pca_mean_f32 is not None:
            total += int(self.pca_mean_f32.nbytes)
        if self.pca_proj_f16 is not None:
            total += int(self.pca_proj_f16.nbytes)
        if self.rerank_fp16 is not None:
            total += int(self.rerank_fp16.nbytes)
        return total

    @classmethod
    def build(
        cls,
        vectors: np.ndarray,
        *,
        codec: OsqCodec = "osq_2b",
        fwht_seed: int = DEFAULT_FWHT_SEED,
        clip_sigma: float | None = None,
        unbiased: bool = True,
        include_rerank_fp16: bool | None = None,
        cpu_backend: CpuBackendMode = "auto",
        max_threads: int = 0,
        rot_mode: int | None = None,
        quant_mode: int = QUANT_MODE_OSQ_UNIFORM,
        pca_dim: int | None = None,
        pca_rotation: PcaRotationMode = "auto",
        pca_sample_rows: int = 25000,
        ecsq_step_sigma: float = ECSQ_4B_DEFAULT_STEP_SIGMA,
        ecsq_deadzone_mult: float = ECSQ_4B_DEFAULT_DEADZONE_MULT,
        vector_space: str | None = None,
    ) -> OsqIndex:
        """Build a pure-CPU `OsqIndex` from `[N, D]` float vectors (with optional PCA-Rot, Q3/H12, NTQ/ECSQ)."""
        if codec not in VALID_OSQ_CODECS:
            raise ValueError(f"Unsupported OSQ codec {codec!r}; expected one of {sorted(VALID_OSQ_CODECS)}")
        qm = validate_quant_mode(quant_mode)
        if codec == "osq_2b" and qm != QUANT_MODE_OSQ_UNIFORM:
            raise ValueError(f"osq_2b only supports quant_mode=0 (osq_uniform), got {qm}")
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"vectors must be 2D [N, D], got shape {arr.shape}")
        n_vecs, in_dim = int(arr.shape[0]), int(arr.shape[1])
        has_pca = pca_dim is not None
        eff_rot_mode = validate_rot_mode(
            (ROT_MODE_FUSED_PCA_ROT if has_pca else ROT_MODE_FWHT128X2) if rot_mode is None else rot_mode
        )
        if eff_rot_mode == ROT_MODE_FUSED_PCA_ROT and not has_pca:
            raise ValueError("rot_mode=4 (fused_pca_rot) requires pca_dim to be specified")
        if has_pca:
            dim = validate_v3_dim(int(pca_dim), rot_mode=eff_rot_mode, has_pca=True)
            if dim > in_dim:
                raise ValueError(f"pca_dim={dim} cannot exceed input_dim={in_dim}")
        else:
            dim = validate_v3_dim(in_dim, rot_mode=eff_rot_mode, has_pca=False)

        eff_vs = validate_vector_space(vector_space, dim=in_dim) if vector_space is not None else None
        eff_clip = (
            OSQ_2B_DEFAULT_CLIP_SIGMA if codec == "osq_2b" else OSQ_4B_DEFAULT_CLIP_SIGMA
        ) if clip_sigma is None else _validate_clip_sigma(clip_sigma)
        eff_rerank = (codec == "osq_2b") if include_rerank_fp16 is None else bool(include_rerank_fp16)

        if n_vecs == 0:
            mu_f32 = np.zeros((dim,), dtype=np.float32)
            pca_mean_f32 = np.zeros((in_dim,), dtype=np.float32) if has_pca else None
            pca_proj_f16 = (
                fit_pca_rot_matrix(
                    np.empty((0, in_dim), dtype=np.float32),
                    np.zeros((in_dim,), dtype=np.float32),
                    dim,
                    pca_rotation=pca_rotation,
                    seed=int(fwht_seed),
                )
                if has_pca
                else None
            )
            codes_packed = (
                np.empty((0, dim // 4, 32), dtype=np.uint8)
                if codec == "osq_2b"
                else np.empty((0, dim // 2), dtype=np.uint8)
            )
            sb_f16 = np.empty((0, 2), dtype=np.float16)
            rr = np.empty((0, in_dim), dtype=np.float16) if eff_rerank else None
            return cls(
                codec=codec,
                dim=dim,
                num_vectors=0,
                fwht_seed=int(fwht_seed),
                clip_sigma=eff_clip,
                unbiased=bool(unbiased),
                mu_f32=mu_f32,
                codes_packed=codes_packed,
                scale_bias_f16=sb_f16,
                rerank_fp16=rr,
                cpu_backend=cpu_backend,
                max_threads=int(max_threads),
                rot_mode=eff_rot_mode,
                quant_mode=qm,
                pca_mean_f32=pca_mean_f32,
                pca_proj_f16=pca_proj_f16,
                vector_space=eff_vs,
            )

        normed = l2_normalize_f32(arr)
        zero_mask = np.linalg.norm(normed, axis=-1) < np.float32(1e-6)
        has_zero = bool(np.any(zero_mask))
        if has_zero:
            normed[zero_mask] = np.float32(0.0)

        if not has_zero:
            in_mean = np.ascontiguousarray(
                np.mean(normed, axis=0, dtype=np.float64).astype(np.float32), dtype=np.float32
            )
        elif bool(np.any(~zero_mask)):
            in_mean = np.ascontiguousarray(
                np.mean(normed[~zero_mask], axis=0, dtype=np.float64).astype(np.float32),
                dtype=np.float32,
            )
        else:
            in_mean = np.zeros((in_dim,), dtype=np.float32)

        pca_mean_f32: np.ndarray | None = None
        pca_proj_f16: np.ndarray | None = None
        w_eff_f32: np.ndarray | None = None
        if has_pca:
            pca_mean_f32 = in_mean
            pca_proj_f16 = fit_pca_rot_matrix(
                normed,
                pca_mean_f32,
                dim,
                zero_mask=zero_mask if has_zero else None,
                pca_rotation=pca_rotation,
                seed=int(fwht_seed),
                sample_rows=pca_sample_rows,
            )
            # Use exact FP16-quantized projection matrix during build for bit-exact train/serve parity!
            w_eff_f32 = np.ascontiguousarray(pca_proj_f16.astype(np.float32), dtype=np.float32)
            mu_f32 = np.zeros((dim,), dtype=np.float32)
        else:
            mu_f32 = in_mean

        r1, r2 = (
            _cached_fwht_signs(dim, int(fwht_seed))
            if eff_rot_mode == ROT_MODE_FWHT128X2
            else (None, None)
        )
        sgha_s = (
            _cached_sgha_signs(dim, int(fwht_seed))
            if eff_rot_mode in (ROT_MODE_Q3_FWHT, ROT_MODE_H12_PALEY_FWHT)
            else None
        )

        chunk_rows = (_OSQ_ENCODE_CHUNK_ROWS // 32) * 32
        sb_f16 = np.empty((n_vecs, 2), dtype=np.float16)
        if codec == "osq_2b":
            n_blocks = (n_vecs + 31) // 32
            codes_packed = np.empty((n_blocks, dim // 4, 32), dtype=np.uint8)
        else:
            codes_packed = np.empty((n_vecs, dim // 2), dtype=np.uint8)

        for st in range(0, n_vecs, chunk_rows):
            ed = min(st + chunk_rows, n_vecs)
            zm_sub = zero_mask[st:ed] if has_zero else None
            if has_pca:
                assert pca_mean_f32 is not None and w_eff_f32 is not None
                d_c_full = normed[st:ed] - pca_mean_f32[None, :]
                full_n2 = np.sum(d_c_full.astype(np.float64) ** 2, axis=1)
                d_proj = np.ascontiguousarray(d_c_full @ w_eff_f32, dtype=np.float32)
                if eff_rot_mode == ROT_MODE_FUSED_PCA_ROT:
                    d_rot = d_proj
                else:
                    d_rot = rotate_v3_vectors(
                        d_proj, rot_mode=eff_rot_mode, seed=int(fwht_seed), r1=r1, r2=r2, signs=sgha_s
                    )
            else:
                full_n2 = None
                d_rot = rotate_v3_vectors(
                    normed[st:ed] - mu_f32[None, :],
                    rot_mode=eff_rot_mode,
                    seed=int(fwht_seed),
                    r1=r1,
                    r2=r2,
                    signs=sgha_s,
                )

            if codec == "osq_2b":
                blk_c, sb_c = encode_osq_2b(
                    d_rot,
                    clip_sigma=eff_clip,
                    unbiased=bool(unbiased),
                    zero_mask=zm_sub,
                    rot_mode=eff_rot_mode,
                    has_pca=has_pca,
                    full_norm_sq=full_n2,
                )
                codes_packed[st // 32 : (ed + 31) // 32] = blk_c
            else:
                cd_c, sb_c = encode_osq_4b(
                    d_rot,
                    clip_sigma=eff_clip,
                    unbiased=bool(unbiased),
                    zero_mask=zm_sub,
                    rot_mode=eff_rot_mode,
                    has_pca=has_pca,
                    quant_mode=qm,
                    full_norm_sq=full_n2,
                    ecsq_step_sigma=ecsq_step_sigma,
                    ecsq_deadzone_mult=ecsq_deadzone_mult,
                )
                codes_packed[st:ed] = cd_c
            sb_f16[st:ed] = sb_c

        rr = np.ascontiguousarray(normed.astype(np.float16), dtype=np.float16) if eff_rerank else None
        return cls(
            codec=codec,
            dim=dim,
            num_vectors=n_vecs,
            fwht_seed=int(fwht_seed),
            clip_sigma=eff_clip,
            unbiased=bool(unbiased),
            mu_f32=mu_f32,
            codes_packed=codes_packed,
            scale_bias_f16=sb_f16,
            rerank_fp16=rr,
            cpu_backend=cpu_backend,
            max_threads=int(max_threads),
            rot_mode=eff_rot_mode,
            quant_mode=qm,
            pca_mean_f32=pca_mean_f32,
            pca_proj_f16=pca_proj_f16,
            vector_space=eff_vs,
        )

    def _resolve_filter_bitset(
        self,
        allow_ids: Sequence[int] | set[int] | frozenset[int] | np.ndarray | None,
        allow_mask: np.ndarray | None,
        allow_bitset: np.ndarray | None,
    ) -> np.ndarray | None:
        if allow_bitset is not None:
            if allow_ids is not None or allow_mask is not None:
                raise ValueError("Specify at most one of allow_bitset, allow_ids, or allow_mask")
            return allow_bitset
        words, _ = _resolve_allow_filter(allow_ids, allow_mask, self.num_vectors)
        return words

    def score_all(
        self,
        queries: np.ndarray,
        *,
        allow_ids: Sequence[int] | set[int] | frozenset[int] | np.ndarray | None = None,
        allow_mask: np.ndarray | None = None,
        allow_bitset: np.ndarray | None = None,
        quantize_query_i8: bool = True,
        cpu_backend: CpuBackendMode | None = None,
        max_threads: int | None = None,
        query_cone_proj: QueryConeProjMode = "auto",
        use_metal: bool | Literal["auto"] | None = False,
    ) -> np.ndarray:
        """Compute full `[Q, N]` (or `[N]`) Stage-1 OSQ scores for `queries`."""
        if use_metal is True:
            raise ValueError("OsqIndex is pure-CPU; pass use_metal=False or 'auto'")
        mode = validate_query_cone_proj(query_cone_proj)
        backend = self.cpu_backend if cpu_backend is None else cpu_backend
        threads = self.max_threads if max_threads is None else int(max_threads)
        _, q_rot, q_const, was_1d, a_safe, any_active = _prepare_osq_queries_cpu(
            queries,
            self.mu_f32,
            self._r1_f32,
            self._r2_f32,
            rot_mode=self.rot_mode,
            fwht_seed=self.fwht_seed,
            sgha_signs=self._sgha_signs,
            pca_mean_f32=self.pca_mean_f32,
            pca_proj_f32=self._pca_proj_f32,
            query_cone_proj=mode,
            mu_n2=self._mu_n2(),
            cpu_backend=backend,
            max_threads=threads,
        )
        bs = self._resolve_filter_bitset(allow_ids, allow_mask, allow_bitset)
        if self.codec == "osq_2b":
            sc = score_osq_2b_cpu(
                q_rot,
                q_const,
                self.codes_packed,
                self.scale_bias_f16,
                num_vectors=self.num_vectors,
                allow_bitset=bs,
                cpu_backend=backend,
                max_threads=threads,
            )
        else:
            sc = score_osq_4b_cpu(
                q_rot,
                q_const,
                self.codes_packed,
                self.scale_bias_f16,
                allow_bitset=bs,
                quantize_query_i8=quantize_query_i8,
                quant_mode=self.quant_mode,
                cpu_backend=backend,
                max_threads=threads,
            )
        sc = apply_query_cone_scale_cpu(sc, a_safe, any_active)
        return sc[0] if was_1d else sc

    score_dense = score_all

    def search_dense(
        self,
        queries: np.ndarray,
        k: int = 10,
        *,
        rerank_top_r: int | None = None,
        use_rerank: bool | None = None,
        polish_extra: int = 32,
        allow_ids: Sequence[int] | set[int] | frozenset[int] | np.ndarray | None = None,
        allow_mask: np.ndarray | None = None,
        allow_bitset: np.ndarray | None = None,
        quantize_query_i8: bool = True,
        cpu_backend: CpuBackendMode | None = None,
        max_threads: int | None = None,
        query_cone_proj: QueryConeProjMode = "auto",
        use_metal: bool | Literal["auto"] | None = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Search dense OSQ index returning `(indices, scores)` sorted by descending score then ascending ID."""
        if use_metal is True:
            raise ValueError("OsqIndex is pure-CPU; pass use_metal=False or 'auto'")
        mode = validate_query_cone_proj(query_cone_proj)
        if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)) or int(k) <= 0:
            raise ValueError(f"k must be a positive integer, got {k!r}")
        eff_k = int(k)
        if rerank_top_r is not None:
            if (
                isinstance(rerank_top_r, (bool, np.bool_))
                or not isinstance(rerank_top_r, (int, np.integer))
                or int(rerank_top_r) < 0
            ):
                raise ValueError(f"rerank_top_r must be a non-negative integer or None, got {rerank_top_r!r}")

        backend = self.cpu_backend if cpu_backend is None else cpu_backend
        threads = self.max_threads if max_threads is None else int(max_threads)
        q_norm, q_rot, q_const, was_1d, a_safe, any_active = _prepare_osq_queries_cpu(
            queries,
            self.mu_f32,
            self._r1_f32,
            self._r2_f32,
            rot_mode=self.rot_mode,
            fwht_seed=self.fwht_seed,
            sgha_signs=self._sgha_signs,
            pca_mean_f32=self.pca_mean_f32,
            pca_proj_f32=self._pca_proj_f32,
            query_cone_proj=mode,
            mu_n2=self._mu_n2(),
            cpu_backend=backend,
            max_threads=threads,
        )
        bs = self._resolve_filter_bitset(allow_ids, allow_mask, allow_bitset)

        want_rerank = (
            (self.rerank_fp16 is not None and (rerank_top_r is None or int(rerank_top_r) > 0))
            if use_rerank is None
            else bool(use_rerank)
        )
        if want_rerank and self.rerank_fp16 is None:
            raise ValueError("use_rerank=True requested, but OsqIndex was built with include_rerank_fp16=False")

        if want_rerank:
            default_r = 32 if self.codec == "osq_2b" else 16
            stage1_k = max(eff_k, default_r if rerank_top_r is None else int(rerank_top_r))
        else:
            stage1_k = eff_k

        if self.codec == "osq_2b":
            cand_ids, cand_scores = topk_osq_2b_fastscan(
                q_rot,
                q_const,
                self.codes_packed,
                self.scale_bias_f16,
                num_vectors=self.num_vectors,
                k=stage1_k,
                polish_extra=polish_extra,
                allow_bitset=bs,
                cpu_backend=backend,
                max_threads=threads,
            )
        else:
            cand_ids, cand_scores = topk_osq_4b_fast(
                q_rot,
                q_const,
                self.codes_packed,
                self.scale_bias_f16,
                k=stage1_k,
                allow_bitset=bs,
                quantize_query_i8=quantize_query_i8,
                quant_mode=self.quant_mode,
                cpu_backend=backend,
                max_threads=threads,
            )

        if want_rerank:
            assert self.rerank_fp16 is not None
            top_ids, top_scores = rerank_dense_fp16_candidates_fast(
                q_norm,
                self.rerank_fp16,
                cand_ids,
                k=eff_k,
                cpu_backend=backend,
                max_threads=threads,
            )
        else:
            top_ids, top_scores = cand_ids, apply_query_cone_scale_cpu(cand_scores, a_safe, any_active)

        return (top_ids[0], top_scores[0]) if was_1d else (top_ids, top_scores)

    search = search_dense


__all__ = [
    "ECSQ_4B_DEFAULT_DEADZONE_MULT",
    "ECSQ_4B_DEFAULT_STEP_SIGMA",
    "ECSQ_4B_MAX_LEVEL",
    "NTQ_4B_CENTROIDS_F32",
    "NTQ_4B_CENTROIDS_I8",
    "NTQ_4B_EDGES_F32",
    "NTQ_4B_I8_SCALE",
    "OSQ_2B_DEFAULT_CLIP_SIGMA",
    "OSQ_4B_DEFAULT_CLIP_SIGMA",
    "OsqCodec",
    "OsqIndex",
    "PcaRotationMode",
    "QueryConeProjMode",
    "VALID_OSQ_CODECS",
    "VALID_QUERY_CONE_PROJ_MODES",
    "encode_osq_2b",
    "encode_osq_4b",
    "fit_pca_rot_matrix",
    "pack_osq_2b_fastscan_blocks",
    "pack_osq_4b_sdot_codes",
    "quantize_osq_query_i8",
    "score_osq_2b_cpu",
    "score_osq_4b_cpu",
    "topk_osq_2b_fastscan",
    "topk_osq_4b_fast",
    "unpack_osq_2b_fastscan_blocks",
    "unpack_osq_4b_sdot_codes",
    "validate_query_cone_proj",
]
