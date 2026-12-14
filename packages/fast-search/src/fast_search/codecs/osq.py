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
from dataclasses import dataclass
from functools import cache
import math
import subprocess
from typing import Literal

import numpy as np

from fast_search.backends import cpu as _ck
from fast_search.codecs.common import (
    DEFAULT_FWHT_SEED,
    QueryConeProjMode,
    VALID_QUERY_CONE_PROJ_MODES,
    _cached_fwht_signs,
    apply_query_cone_scale_cpu,
    compute_query_cone_proj_cpu,
    fwht128x2,
    l2_normalize_f32,
    validate_query_cone_proj,
    validate_v3_dim,
)
from fast_search.backends.cpu import CpuBackendMode, rerank_dense_fp16_candidates_fast
from fast_search.index import _resolve_allow_filter

OsqCodec = Literal["osq_2b", "osq_4b"]
VALID_OSQ_CODECS: frozenset[str] = frozenset({"osq_2b", "osq_4b"})

OSQ_2B_DEFAULT_CLIP_SIGMA: float = 1.493
OSQ_4B_DEFAULT_CLIP_SIGMA: float = 2.514
_OSQ_ENCODE_CHUNK_ROWS: int = 16384


# ---------------------------------------------------------------------------
# 1. C++17 ARM NEON + Portable Scalar Multi-Core Kernels
# ---------------------------------------------------------------------------

_OSQ_CPP_SOURCE = r"""
#include <algorithm>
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

namespace {

// Portable IEEE-754 binary16 -> binary32 conversion preserving normal, subnormal, signed zero, Inf, and NaN.
static inline float osq_fp16_to_f32(uint16_t bits) {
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
    int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0);
    int32x4_t a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
    for (int c = 0; c < n_chunks32; ++c) {
        const uint8x16_t raw = vld1q_u8(cp + static_cast<size_t>(c) * 16);
        const int8x16_t d0 = vreinterpretq_s8_u8(vandq_u8(raw, m0f));
        const int8x16_t d1 = vreinterpretq_s8_u8(vshrq_n_u8(raw, 4));
        const int off = c * 32;
        a0 = vdotq_s32(a0, d0, vld1q_s8(q0 + off));
        a0 = vdotq_s32(a0, d1, vld1q_s8(q0 + off + 16));
        a1 = vdotq_s32(a1, d0, vld1q_s8(q1 + off));
        a1 = vdotq_s32(a1, d1, vld1q_s8(q1 + off + 16));
        a2 = vdotq_s32(a2, d0, vld1q_s8(q2 + off));
        a2 = vdotq_s32(a2, d1, vld1q_s8(q2 + off + 16));
        a3 = vdotq_s32(a3, d0, vld1q_s8(q3 + off));
        a3 = vdotq_s32(a3, d1, vld1q_s8(q3 + off + 16));
    }
    out_dots[0] = vaddvq_s32(a0);
    out_dots[1] = vaddvq_s32(a1);
    out_dots[2] = vaddvq_s32(a2);
    out_dots[3] = vaddvq_s32(a3);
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

    if (Q >= 2 && workers > 1) {
        const int n_tasks = std::min(workers, Q);
        parallel_for_chunks(n_tasks, [&](int tid) {
            const int q0 = (tid * Q) / n_tasks;
            const int q1 = ((tid + 1) * Q) / n_tasks;
            for (int qi = q0; qi < q1; ++qi) {
                for (int b = 0; b < n_blocks; ++b) score_q_block(qi, b);
            }
        });
    } else {
        const int n_tasks = std::min(workers, std::max(1, n_blocks / 8));
        parallel_for_chunks(n_tasks, [&](int tid) {
            const int b0 = (tid * n_blocks) / n_tasks;
            const int b1 = ((tid + 1) * n_blocks) / n_tasks;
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

    if (Q >= 4 && workers > 1) {
        const int n_qgroups = (Q + 3) / 4;
        const int n_tasks = std::min(workers, n_qgroups);
        parallel_for_chunks(n_tasks, [&](int tid) {
            const int g0 = (tid * n_qgroups) / n_tasks;
            const int g1 = ((tid + 1) * n_qgroups) / n_tasks;
            std::vector<OsqScoreId> hbuf(static_cast<size_t>(4) * heap_cap);
            uint32_t acc4[4][32];
            for (int g = g0; g < g1; ++g) {
                const int qb = g * 4;
                const int qc_cnt = std::min(4, Q - qb);
                OsqMinTopK hs[4];
                for (int u = 0; u < qc_cnt; ++u) hs[u].init(hbuf.data() + static_cast<size_t>(u) * heap_cap, heap_cap);

                if (qc_cnt == 4) {
                    const uint8_t* lq0 = luts.data() + static_cast<size_t>(qb + 0) * static_cast<size_t>(M) * 16;
                    const uint8_t* lq1 = luts.data() + static_cast<size_t>(qb + 1) * static_cast<size_t>(M) * 16;
                    const uint8_t* lq2 = luts.data() + static_cast<size_t>(qb + 2) * static_cast<size_t>(M) * 16;
                    const uint8_t* lq3 = luts.data() + static_cast<size_t>(qb + 3) * static_cast<size_t>(M) * 16;
                    const float lsc0 = lut_scale[qb + 0], lbi0 = lut_bias[qb + 0], qco0 = q_const[qb + 0];
                    const float lsc1 = lut_scale[qb + 1], lbi1 = lut_bias[qb + 1], qco1 = q_const[qb + 1];
                    const float lsc2 = lut_scale[qb + 2], lbi2 = lut_bias[qb + 2], qco2 = q_const[qb + 2];
                    const float lsc3 = lut_scale[qb + 3], lbi3 = lut_bias[qb + 3], qco3 = q_const[qb + 3];
                    const bool bad0 = q_bad[qb + 0] != 0u;
                    const bool bad1 = q_bad[qb + 1] != 0u;
                    const bool bad2 = q_bad[qb + 2] != 0u;
                    const bool bad3 = q_bad[qb + 3] != 0u;

                    if (!(bad0 && bad1 && bad2 && bad3)) {
                        for (int sb_i = 0; sb_i < scan_blocks; ++sb_i) {
                            const int b = has_filter ? active_blks[sb_i] : sb_i;
                            const uint8_t* bp = blk_packed + static_cast<size_t>(b) * static_cast<size_t>(M_pairs) * 32;
                            if (sb_i + 1 < scan_blocks) {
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
                                        if (hs[0].size < hs[0].cap || t0 >= hs[0].thresh) hs[0].push(t0, id);
                                    }
                                    if (!bad1) {
                                        const float t1 = zdoc ? 0.0f : (qco1 + (lbi1 + lsc1 * static_cast<float>(acc4[1][j])) * sc + bi);
                                        if (hs[1].size < hs[1].cap || t1 >= hs[1].thresh) hs[1].push(t1, id);
                                    }
                                    if (!bad2) {
                                        const float t2 = zdoc ? 0.0f : (qco2 + (lbi2 + lsc2 * static_cast<float>(acc4[2][j])) * sc + bi);
                                        if (hs[2].size < hs[2].cap || t2 >= hs[2].thresh) hs[2].push(t2, id);
                                    }
                                    if (!bad3) {
                                        const float t3 = zdoc ? 0.0f : (qco3 + (lbi3 + lsc3 * static_cast<float>(acc4[3][j])) * sc + bi);
                                        if (hs[3].size < hs[3].cap || t3 >= hs[3].thresh) hs[3].push(t3, id);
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
                                        if (hs[0].size < hs[0].cap || t0 >= hs[0].thresh) hs[0].push(t0, id);
                                    }
                                    if (!bad1) {
                                        const float t1 = zdoc ? 0.0f : (qco1 + (lbi1 + lsc1 * static_cast<float>(acc4[1][j])) * sc + bi);
                                        if (hs[1].size < hs[1].cap || t1 >= hs[1].thresh) hs[1].push(t1, id);
                                    }
                                    if (!bad2) {
                                        const float t2 = zdoc ? 0.0f : (qco2 + (lbi2 + lsc2 * static_cast<float>(acc4[2][j])) * sc + bi);
                                        if (hs[2].size < hs[2].cap || t2 >= hs[2].thresh) hs[2].push(t2, id);
                                    }
                                    if (!bad3) {
                                        const float t3 = zdoc ? 0.0f : (qco3 + (lbi3 + lsc3 * static_cast<float>(acc4[3][j])) * sc + bi);
                                        if (hs[3].size < hs[3].cap || t3 >= hs[3].thresh) hs[3].push(t3, id);
                                    }
                                }
                            }
                        }
                    }
                } else {
                    for (int u = 0; u < qc_cnt; ++u) {
                        const int qi = qb + u;
                        if (q_bad[qi]) continue;
                        const uint8_t* lut_q = luts.data() + static_cast<size_t>(qi) * static_cast<size_t>(M) * 16;
                        for (int sb_i = 0; sb_i < scan_blocks; ++sb_i) {
                            const int b = has_filter ? active_blks[sb_i] : sb_i;
                            const uint8_t* bp = blk_packed + static_cast<size_t>(b) * static_cast<size_t>(M_pairs) * 32;
                            osq_2b_fastscan_block_1q(bp, lut_q, M_pairs, acc4[0]);
                            push_block_scores_1q(qi, b, has_filter ? active_masks[sb_i] : 0xFFFFFFFFu, acc4[0], hs[u]);
                        }
                    }
                }
                for (int u = 0; u < qc_cnt; ++u) finalize_query_heap(qb + u, hs[u]);
            }
        });
        return;
    }

    // Small Q (e.g. B=1..3 or single-threaded): parallelize across active 32-doc blocks!
    const int n_tasks = std::min(workers, std::max(1, scan_blocks / 16));
    std::vector<OsqScoreId> flat_h(static_cast<size_t>(n_tasks) * static_cast<size_t>(Q) * heap_cap);
    std::vector<int> flat_sz(static_cast<size_t>(n_tasks) * static_cast<size_t>(Q), 0);
    parallel_for_chunks(n_tasks, [&](int tid) {
        const int sb0 = (tid * scan_blocks) / n_tasks;
        const int sb1 = ((tid + 1) * scan_blocks) / n_tasks;
        uint32_t acc[32];
        for (int qi = 0; qi < Q; ++qi) {
            if (q_bad[qi]) {
                flat_sz[static_cast<size_t>(tid) * Q + qi] = 0;
                continue;
            }
            OsqMinTopK h;
            h.init(flat_h.data() + (static_cast<size_t>(tid) * Q + qi) * heap_cap, heap_cap);
            const uint8_t* lut_q = luts.data() + static_cast<size_t>(qi) * static_cast<size_t>(M) * 16;
            for (int sb_i = sb0; sb_i < sb1; ++sb_i) {
                const int b = has_filter ? active_blks[sb_i] : sb_i;
                const uint8_t* bp = blk_packed + static_cast<size_t>(b) * static_cast<size_t>(M_pairs) * 32;
                if (sb_i + 1 < sb1) {
                    const int nb = has_filter ? active_blks[sb_i + 1] : (sb_i + 1);
                    __builtin_prefetch(blk_packed + static_cast<size_t>(nb) * static_cast<size_t>(M_pairs) * 32, 0, 0);
                }
                osq_2b_fastscan_block_1q(bp, lut_q, M_pairs, acc);
                push_block_scores_1q(qi, b, has_filter ? active_masks[sb_i] : 0xFFFFFFFFu, acc, h);
            }
            flat_sz[static_cast<size_t>(tid) * Q + qi] = h.size;
        }
    });

    std::vector<OsqScoreId> m_buf(static_cast<size_t>(heap_cap));
    for (int qi = 0; qi < Q; ++qi) {
        OsqMinTopK mh;
        mh.init(m_buf.data(), heap_cap);
        for (int t = 0; t < n_tasks; ++t) {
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

    if (Q >= 4 && workers > 1) {
        const int n_qgroups = (Q + 3) / 4;
        const int n_tasks = std::min(workers, n_qgroups);
        parallel_for_chunks(n_tasks, [&](int tid) {
            const int g0 = (tid * n_qgroups) / n_tasks;
            const int g1 = ((tid + 1) * n_qgroups) / n_tasks;
            score_q_range(g0 * 4, std::min(Q, g1 * 4), 0, N);
        });
    } else {
        const int n_tasks = std::min(workers, std::max(1, N / 1024));
        parallel_for_chunks(n_tasks, [&](int tid) {
            const int d0 = static_cast<int>((static_cast<int64_t>(tid) * N) / n_tasks);
            const int d1 = static_cast<int>((static_cast<int64_t>(tid + 1) * N) / n_tasks);
            score_q_range(0, Q, d0, d1);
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

    if (Q >= 4 && workers > 1) {
        const int n_qgroups = (Q + 3) / 4;
        const int n_tasks = std::min(workers, n_qgroups);
        parallel_for_chunks(n_tasks, [&](int tid) {
            const int g0 = (tid * n_qgroups) / n_tasks;
            const int g1 = ((tid + 1) * n_qgroups) / n_tasks;
            std::vector<OsqScoreId> hbuf(static_cast<size_t>(4) * top_k);
            for (int g = g0; g < g1; ++g) {
                const int qb = g * 4;
                const int qc = std::min(4, Q - qb);
                OsqMinTopK heaps[4];
                for (int u = 0; u < qc; ++u) heaps[u].init(hbuf.data() + static_cast<size_t>(u) * top_k, top_k);

                if (qc == 4) {
                    const int8_t* p0 = q_i8 + static_cast<size_t>(qb + 0) * D;
                    const int8_t* p1 = q_i8 + static_cast<size_t>(qb + 1) * D;
                    const int8_t* p2 = q_i8 + static_cast<size_t>(qb + 2) * D;
                    const int8_t* p3 = q_i8 + static_cast<size_t>(qb + 3) * D;
                    const float qs0 = 2.0f * q_scale[qb + 0], qs1 = 2.0f * q_scale[qb + 1];
                    const float qs2 = 2.0f * q_scale[qb + 2], qs3 = 2.0f * q_scale[qb + 3];
                    const float qsub0 = q_sum_i8[qb + 0], qsub1 = q_sum_i8[qb + 1];
                    const float qsub2 = q_sum_i8[qb + 2], qsub3 = q_sum_i8[qb + 3];
                    const float qc0 = q_const[qb + 0], qc1 = q_const[qb + 1];
                    const float qc2 = q_const[qb + 2], qc3 = q_const[qb + 3];
                    const bool b0 = q_bad[qb + 0] != 0u, b1 = q_bad[qb + 1] != 0u;
                    const bool b2 = q_bad[qb + 2] != 0u, b3 = q_bad[qb + 3] != 0u;

                    if (!(b0 && b1 && b2 && b3)) {
                        for (int idx = 0; idx < scan_n; ++idx) {
                            const int n = has_filter ? active_ids[idx] : idx;
                            const uint8_t* cp = codes_4b + static_cast<size_t>(n) * row_bytes;
                            if (idx + 2 < scan_n) {
                                const int nn = has_filter ? active_ids[idx + 2] : (idx + 2);
                                __builtin_prefetch(codes_4b + static_cast<size_t>(nn) * row_bytes, 0, 0);
                            }
                            const float sc = osq_fp16_to_f32(sb_f16[static_cast<size_t>(n) * 2 + 0]);
                            const float bi = osq_fp16_to_f32(sb_f16[static_cast<size_t>(n) * 2 + 1]);
                            if (std::isnan(sc) || std::isnan(bi)) continue;
                            if (bi > 0.0f) {
                                if (!b0 && (heaps[0].size < heaps[0].cap || 0.0f >= heaps[0].thresh)) heaps[0].push(0.0f, n);
                                if (!b1 && (heaps[1].size < heaps[1].cap || 0.0f >= heaps[1].thresh)) heaps[1].push(0.0f, n);
                                if (!b2 && (heaps[2].size < heaps[2].cap || 0.0f >= heaps[2].thresh)) heaps[2].push(0.0f, n);
                                if (!b3 && (heaps[3].size < heaps[3].cap || 0.0f >= heaps[3].thresh)) heaps[3].push(0.0f, n);
                                continue;
                            }
                            int32_t dots[4];
                            osq_4b_dot_4q(p0, p1, p2, p3, cp, n_chunks32, dots);
                            if (!b0) {
                                const float s0 = qc0 + (static_cast<float>(dots[0]) * qs0 - qsub0) * sc + bi;
                                if (heaps[0].size < heaps[0].cap || s0 >= heaps[0].thresh) heaps[0].push(s0, n);
                            }
                            if (!b1) {
                                const float s1 = qc1 + (static_cast<float>(dots[1]) * qs1 - qsub1) * sc + bi;
                                if (heaps[1].size < heaps[1].cap || s1 >= heaps[1].thresh) heaps[1].push(s1, n);
                            }
                            if (!b2) {
                                const float s2 = qc2 + (static_cast<float>(dots[2]) * qs2 - qsub2) * sc + bi;
                                if (heaps[2].size < heaps[2].cap || s2 >= heaps[2].thresh) heaps[2].push(s2, n);
                            }
                            if (!b3) {
                                const float s3 = qc3 + (static_cast<float>(dots[3]) * qs3 - qsub3) * sc + bi;
                                if (heaps[3].size < heaps[3].cap || s3 >= heaps[3].thresh) heaps[3].push(s3, n);
                            }
                        }
                    }
                } else {
                    for (int u = 0; u < qc; ++u) {
                        const int qi = qb + u;
                        if (q_bad[qi]) continue;
                        const int8_t* p0 = q_i8 + static_cast<size_t>(qi) * D;
                        const float qs0 = 2.0f * q_scale[qi], qsub0 = q_sum_i8[qi], qc0 = q_const[qi];
                        for (int idx = 0; idx < scan_n; ++idx) {
                            const int n = has_filter ? active_ids[idx] : idx;
                            const float sc = osq_fp16_to_f32(sb_f16[static_cast<size_t>(n) * 2 + 0]);
                            const float bi = osq_fp16_to_f32(sb_f16[static_cast<size_t>(n) * 2 + 1]);
                            if (std::isnan(sc) || std::isnan(bi)) continue;
                            float s0 = 0.0f;
                            if (bi <= 0.0f) {
                                const int32_t dot = osq_4b_dot_1q(p0, codes_4b + static_cast<size_t>(n) * row_bytes, n_chunks32);
                                s0 = qc0 + (static_cast<float>(dot) * qs0 - qsub0) * sc + bi;
                            }
                            if (heaps[u].size < heaps[u].cap || s0 >= heaps[u].thresh) heaps[u].push(s0, n);
                        }
                    }
                }
                for (int u = 0; u < qc; ++u) {
                    heaps[u].finalize(
                        out_ids + static_cast<size_t>(qb + u) * top_k,
                        out_scores + static_cast<size_t>(qb + u) * top_k,
                        top_k
                    );
                }
            }
        });
        return;
    }

    // Small Q: parallelize across active docs!
    const int n_tasks = std::min(workers, std::max(1, scan_n / 2048));
    std::vector<OsqScoreId> flat_h(static_cast<size_t>(n_tasks) * static_cast<size_t>(Q) * top_k);
    std::vector<int> flat_sz(static_cast<size_t>(n_tasks) * static_cast<size_t>(Q), 0);
    parallel_for_chunks(n_tasks, [&](int tid) {
        const int i0 = static_cast<int>((static_cast<int64_t>(tid) * scan_n) / n_tasks);
        const int i1 = static_cast<int>((static_cast<int64_t>(tid + 1) * scan_n) / n_tasks);
        for (int qi = 0; qi < Q; ++qi) {
            if (q_bad[qi]) {
                flat_sz[static_cast<size_t>(tid) * Q + qi] = 0;
                continue;
            }
            OsqMinTopK h;
            h.init(flat_h.data() + (static_cast<size_t>(tid) * Q + qi) * top_k, top_k);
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
            flat_sz[static_cast<size_t>(tid) * Q + qi] = h.size;
        }
    });

    std::vector<OsqScoreId> m_buf(static_cast<size_t>(top_k));
    for (int qi = 0; qi < Q; ++qi) {
        OsqMinTopK mh;
        mh.init(m_buf.data(), top_k);
        for (int t = 0; t < n_tasks; ++t) {
            const OsqScoreId* src = flat_h.data() + (static_cast<size_t>(t) * Q + qi) * top_k;
            const int sz = flat_sz[static_cast<size_t>(t) * Q + qi];
            for (int j = 0; j < sz; ++j) mh.push(src[j].score, src[j].id);
        }
        mh.finalize(out_ids + static_cast<size_t>(qi) * top_k, out_scores + static_cast<size_t>(qi) * top_k, top_k);
    }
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
    return lib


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


def _quantize_osq_odd_chunk(
    x_chunk: np.ndarray,
    *,
    bits: int,
    clip_sigma: float,
    unbiased: bool,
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
    sb = np.empty((x_chunk.shape[0], 2), dtype=np.float16)
    sb[:, 0] = s_raw.astype(np.float16)
    sb[:, 1] = np.clip(-0.5 * x_sq, -65504.0, 0.0).astype(np.float16)
    return q_idx, sb


def encode_osq_2b(
    d_centered_rot: np.ndarray,
    *,
    clip_sigma: float = OSQ_2B_DEFAULT_CLIP_SIGMA,
    unbiased: bool = True,
    zero_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode `(N, D)` FWHT-rotated centered vectors into `osq_2b` FastScan blocks + FP16 `(scale, bias)`.

    Returns `(blk_packed [n_blocks, D // 4, 32] uint8, scale_bias_f16 [N, 2] float16)` (`260 B/vec` @ `D=1024`).
    Rows marked True in `zero_mask` receive the `.vpack v3` zero-norm sentinel `(scale=0.0, bias=+1.0)`.
    """
    arr = np.asarray(d_centered_rot, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array [N, D], got shape {arr.shape}")
    n_vecs, dim = int(arr.shape[0]), validate_v3_dim(int(arr.shape[1]))
    cs = _validate_clip_sigma(clip_sigma)
    zm = _validate_zero_mask(zero_mask, n_vecs)
    if n_vecs == 0:
        return np.empty((0, dim // 4, 32), dtype=np.uint8), np.empty((0, 2), dtype=np.float16)

    n_blocks = (n_vecs + 31) // 32
    blk_out = np.empty((n_blocks, dim // 4, 32), dtype=np.uint8)
    sb_out = np.empty((n_vecs, 2), dtype=np.float16)
    # Chunk on multiples of 32 vectors so every chunk maps to whole 32-vector FastScan blocks.
    chunk_rows = (_OSQ_ENCODE_CHUNK_ROWS // 32) * 32
    for st in range(0, n_vecs, chunk_rows):
        ed = min(st + chunk_rows, n_vecs)
        q_idx, sb = _quantize_osq_odd_chunk(arr[st:ed], bits=2, clip_sigma=cs, unbiased=unbiased)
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
) -> tuple[np.ndarray, np.ndarray]:
    """Encode `(N, D)` FWHT-rotated centered vectors into `osq_4b` SDOT codes + FP16 `(scale, bias)`.

    Returns `(codes_4b [N, D // 2] uint8, scale_bias_f16 [N, 2] float16)` (`516 B/vec` @ `D=1024`).
    Rows marked True in `zero_mask` receive the `.vpack v3` zero-norm sentinel `(scale=0.0, bias=+1.0)`.
    """
    arr = np.asarray(d_centered_rot, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array [N, D], got shape {arr.shape}")
    n_vecs, dim = int(arr.shape[0]), validate_v3_dim(int(arr.shape[1]))
    cs = _validate_clip_sigma(clip_sigma)
    zm = _validate_zero_mask(zero_mask, n_vecs)
    if n_vecs == 0:
        return np.empty((0, dim // 2), dtype=np.uint8), np.empty((0, 2), dtype=np.float16)

    codes_out = np.empty((n_vecs, dim // 2), dtype=np.uint8)
    sb_out = np.empty((n_vecs, 2), dtype=np.float16)
    for st in range(0, n_vecs, _OSQ_ENCODE_CHUNK_ROWS):
        ed = min(st + _OSQ_ENCODE_CHUNK_ROWS, n_vecs)
        q_idx, sb = _quantize_osq_odd_chunk(arr[st:ed], bits=4, clip_sigma=cs, unbiased=unbiased)
        if zm is not None:
            zm_sub = zm[st:ed]
            if bool(np.any(zm_sub)):
                q_idx[zm_sub] = np.uint8(0)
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
) -> np.ndarray:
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
        # Exact int32 dot product matching NEON vdotq_s32 and portable C++ bit-for-bit!
        dots_i32 = q_i8.astype(np.int32) @ codes_u8.astype(np.int32).T
        ip_f32 = dots_i32.astype(np.float32) * (np.float32(2.0) * q_sc[:, None]) - q_sum[:, None]
    else:
        q_safe = np.where(q_bad[:, None], np.float32(0.0), qr)
        u_f32 = (2.0 * codes_u8.astype(np.float32) - np.float32(15.0)).astype(np.float32)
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
    cpu_backend: CpuBackendMode = "auto",
    max_threads: int = 0,
) -> np.ndarray:
    """Score `[Q, N]` (or `[N]` for 1D query) similarities over `osq_4b` packed SDOT codes."""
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
        lib.fast_osq_4b_score_dense(
            q_i8.ctypes.data,
            q_sc.ctypes.data,
            q_sum.ctypes.data,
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
        qr, qc, cd, sb, allow_bitset=allow_bitset, quantize_query_i8=quantize_query_i8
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
    cpu_backend: CpuBackendMode = "auto",
    max_threads: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """4-query-tiled ARM NEON `vdotq_s32` SDOT Top-K for `osq_4b` returning `(indices, scores)`."""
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
        lib.fast_osq_4b_topk_sdot(
            q_i8.ctypes.data,
            q_sc.ctypes.data,
            q_sum.ctypes.data,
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
    )
    out_i, out_s = _select_topk_from_scores_np(sub_scores, cand_ids, eff_k)
    return (out_i[0], out_s[0]) if was_1d else (out_i, out_s)


# ---------------------------------------------------------------------------
# 4. Lightweight Pure-CPU `OsqIndex` Convenience Class
# ---------------------------------------------------------------------------


def _prepare_osq_queries_cpu(
    queries: np.ndarray,
    mu_f32: np.ndarray,
    r1_f32: np.ndarray,
    r2_f32: np.ndarray,
    *,
    query_cone_proj: QueryConeProjMode = "auto",
    mu_n2: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool, np.ndarray, bool]:
    """L2-normalize, center (with optional `alpha*(q)` cone projection), FWHT-rotate, and compute sphere constants."""
    mode = validate_query_cone_proj(query_cone_proj)
    raw = np.asarray(queries, dtype=np.float32)
    was_1d = raw.ndim == 1
    if was_1d:
        raw = raw[None, :]
    if raw.ndim != 2:
        raise ValueError(f"queries must be 1D [D] or 2D [Q, D], got shape {raw.shape}")
    if int(raw.shape[1]) != int(mu_f32.shape[0]):
        raise ValueError(f"query dim {int(raw.shape[1])} != index dim {int(mu_f32.shape[0])}")
    if int(raw.shape[0]) == 0:
        d = int(mu_f32.shape[0])
        return (
            np.empty((0, d), dtype=np.float32),
            np.empty((0, d), dtype=np.float32),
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

    q_scaled, q_const_ovr, a_safe, active, any_active = compute_query_cone_proj_cpu(
        q_norm, mu_f32, query_cone_proj=mode, mu_n2=mu_n2
    )
    if not any_active:
        q_c = q_norm_safe - mu_f32[None, :]
        q_rot = fwht128x2(q_c, r1_f32, r2_f32)
        q_sq = (q_c * q_c).sum(axis=-1, dtype=np.float32)
        q_raw_sq = (q_norm_safe * q_norm_safe).sum(axis=-1, dtype=np.float32)
        offset = np.where(q_raw_sq < np.float32(1e-12), np.float32(0.5), np.float32(1.0))
        q_const = (offset - np.float32(0.5) * q_sq).astype(np.float32)
    else:
        assert q_const_ovr is not None
        q_in = np.where(q_bad[:, None], np.float32(0.0), q_scaled) if has_bad else q_scaled
        q_c = q_in - mu_f32[None, :]
        q_rot = fwht128x2(q_c, r1_f32, r2_f32)
        if bool(active.all()):
            q_const = q_const_ovr
        else:
            q_sq = (q_c * q_c).sum(axis=-1, dtype=np.float32)
            q_raw_sq = (q_norm_safe * q_norm_safe).sum(axis=-1, dtype=np.float32)
            offset = np.where(q_raw_sq < np.float32(1e-12), np.float32(0.5), np.float32(1.0))
            q_const_stock = (offset - np.float32(0.5) * q_sq).astype(np.float32)
            q_const = np.where(active, q_const_ovr, q_const_stock).astype(np.float32)

    if has_bad:
        q_rot[q_bad, :] = np.float32(np.nan)
        q_const[q_bad] = np.float32(np.nan)
    return q_norm, q_rot, q_const, was_1d, a_safe, any_active


@dataclass
class OsqIndex:
    """Pure-CPU FWHT Odd-Scalar-Quantization dense vector index (`osq_2b` & `osq_4b`).

    `osq_2b` (`260 B/vec` @ `D=1024`) pairs 4-query-tiled `vqtbl1q_u8` FastScan with optional
    FP16 reranking (`R=32 -> 99.85%` R@10). `osq_4b` (`516 B/vec` @ `D=1024`) pairs 4-query-tiled
    `vdotq_s32` SDOT for zero-rerank `R=0` (`95.55%` R@10) or `R=16` (`99.97%` R@10) search.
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

    def __post_init__(self) -> None:
        if self.codec not in VALID_OSQ_CODECS:
            raise ValueError(f"Unsupported OSQ codec {self.codec!r}; expected one of {sorted(VALID_OSQ_CODECS)}")
        self.dim = validate_v3_dim(self.dim)
        self.clip_sigma = _validate_clip_sigma(self.clip_sigma)
        self._r1_f32, self._r2_f32 = _cached_fwht_signs(self.dim, int(self.fwht_seed))
        self._mu_n2_key: tuple[int, int, int] | None = None
        self._mu_n2_f64: float = 0.0

    def _mu_n2(self) -> float:
        mu = self.mu_f32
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
        """Total in-RAM byte footprint of codes, metadata, mean, and optional FP16 rerank store."""
        total = int(self.mu_f32.nbytes + self.codes_packed.nbytes + self.scale_bias_f16.nbytes)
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
    ) -> OsqIndex:
        """Build a pure-CPU `OsqIndex` from `[N, D]` float vectors (`D > 0` divisible by 128)."""
        if codec not in VALID_OSQ_CODECS:
            raise ValueError(f"Unsupported OSQ codec {codec!r}; expected one of {sorted(VALID_OSQ_CODECS)}")
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"vectors must be 2D [N, D], got shape {arr.shape}")
        n_vecs, dim = int(arr.shape[0]), validate_v3_dim(int(arr.shape[1]))
        eff_clip = (
            OSQ_2B_DEFAULT_CLIP_SIGMA if codec == "osq_2b" else OSQ_4B_DEFAULT_CLIP_SIGMA
        ) if clip_sigma is None else _validate_clip_sigma(clip_sigma)
        eff_rerank = (codec == "osq_2b") if include_rerank_fp16 is None else bool(include_rerank_fp16)

        if n_vecs == 0:
            mu_f32 = np.zeros((dim,), dtype=np.float32)
            codes_packed = (
                np.empty((0, dim // 4, 32), dtype=np.uint8)
                if codec == "osq_2b"
                else np.empty((0, dim // 2), dtype=np.uint8)
            )
            sb_f16 = np.empty((0, 2), dtype=np.float16)
            rr = np.empty((0, dim), dtype=np.float16) if eff_rerank else None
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
            )

        normed = l2_normalize_f32(arr)
        zero_mask = np.linalg.norm(normed, axis=-1) < np.float32(1e-6)
        has_zero = bool(np.any(zero_mask))
        if has_zero:
            normed[zero_mask] = np.float32(0.0)

        if not has_zero:
            mu_f32 = np.ascontiguousarray(
                np.mean(normed, axis=0, dtype=np.float64).astype(np.float32), dtype=np.float32
            )
        elif bool(np.any(~zero_mask)):
            mu_f32 = np.ascontiguousarray(
                np.mean(normed[~zero_mask], axis=0, dtype=np.float64).astype(np.float32),
                dtype=np.float32,
            )
        else:
            mu_f32 = np.zeros((dim,), dtype=np.float32)

        r1, r2 = _cached_fwht_signs(dim, int(fwht_seed))
        chunk_rows = (_OSQ_ENCODE_CHUNK_ROWS // 32) * 32
        sb_f16 = np.empty((n_vecs, 2), dtype=np.float16)
        if codec == "osq_2b":
            n_blocks = (n_vecs + 31) // 32
            codes_packed = np.empty((n_blocks, dim // 4, 32), dtype=np.uint8)
        else:
            codes_packed = np.empty((n_vecs, dim // 2), dtype=np.uint8)

        for st in range(0, n_vecs, chunk_rows):
            ed = min(st + chunk_rows, n_vecs)
            d_rot = fwht128x2(normed[st:ed] - mu_f32[None, :], r1, r2)
            zm_sub = zero_mask[st:ed] if has_zero else None
            if codec == "osq_2b":
                blk_c, sb_c = encode_osq_2b(
                    d_rot, clip_sigma=eff_clip, unbiased=bool(unbiased), zero_mask=zm_sub
                )
                codes_packed[st // 32 : (ed + 31) // 32] = blk_c
            else:
                cd_c, sb_c = encode_osq_4b(
                    d_rot, clip_sigma=eff_clip, unbiased=bool(unbiased), zero_mask=zm_sub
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
    ) -> np.ndarray:
        """Compute full `[Q, N]` (or `[N]`) Stage-1 OSQ scores for `queries`."""
        mode = validate_query_cone_proj(query_cone_proj)
        _, q_rot, q_const, was_1d, a_safe, any_active = _prepare_osq_queries_cpu(
            queries, self.mu_f32, self._r1_f32, self._r2_f32, query_cone_proj=mode, mu_n2=self._mu_n2()
        )
        bs = self._resolve_filter_bitset(allow_ids, allow_mask, allow_bitset)
        backend = self.cpu_backend if cpu_backend is None else cpu_backend
        threads = self.max_threads if max_threads is None else int(max_threads)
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
                cpu_backend=backend,
                max_threads=threads,
            )
        sc = apply_query_cone_scale_cpu(sc, a_safe, any_active)
        return sc[0] if was_1d else sc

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
    ) -> tuple[np.ndarray, np.ndarray]:
        """Search dense OSQ index returning `(indices, scores)` sorted by descending score then ascending ID."""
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

        q_norm, q_rot, q_const, was_1d, a_safe, any_active = _prepare_osq_queries_cpu(
            queries, self.mu_f32, self._r1_f32, self._r2_f32, query_cone_proj=mode, mu_n2=self._mu_n2()
        )
        bs = self._resolve_filter_bitset(allow_ids, allow_mask, allow_bitset)
        backend = self.cpu_backend if cpu_backend is None else cpu_backend
        threads = self.max_threads if max_threads is None else int(max_threads)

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
    "OSQ_2B_DEFAULT_CLIP_SIGMA",
    "OSQ_4B_DEFAULT_CLIP_SIGMA",
    "OsqCodec",
    "OsqIndex",
    "QueryConeProjMode",
    "VALID_OSQ_CODECS",
    "VALID_QUERY_CONE_PROJ_MODES",
    "encode_osq_2b",
    "encode_osq_4b",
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
