"""LLM-specific CPU C++17 SIMD kernels (LoomKV BF16 prefix codec & Qwen4/Gemma4 PLE cache)."""

from __future__ import annotations

import ctypes

import numpy as np

from fast_search.backends.isa import (
    CpuBackendMode,
    _COMMON_RUNTIME_CPP,
    get_or_compile_kernel,
)

_LOOMKV_CPP_HEAD = r"""
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#if (defined(__aarch64__) || defined(_M_ARM64)) && (!defined(FS_ENABLE_DOTPROD) || FS_ENABLE_DOTPROD)
#include <arm_neon.h>
#define FS_LOOMKV_NEON 1
#else
#define FS_LOOMKV_NEON 0
#endif
"""

_LOOMKV_CPP_BODY = r"""
namespace {

constexpr uint32_t kLoomContainerHeaderBytes = 16u;
constexpr uint32_t kLoomChunkHeaderBytes = 16u;
constexpr uint32_t kLoomBlockElems = 128u;
constexpr uint32_t kLoomBlockCodeBytes = 48u;  // 128 * 3 / 8
constexpr uint32_t kLoomDefaultChunkElems = 32768u;
constexpr uint64_t kLoomMaxElems = 0x7FFFFFFFULL;
constexpr uint64_t kLoomMaxChunks = (1ULL << 24);

struct LoomContainerHeader {
    uint8_t magic[4];
    uint8_t version;
    uint8_t mode;
    uint16_t flags;
    uint32_t total_elems;
    uint32_t chunk_elems;
};
static_assert(sizeof(LoomContainerHeader) == kLoomContainerHeaderBytes, "LoomContainerHeader must be 16 bytes");

struct LoomChunkHeader {
    uint32_t n_elems;
    uint32_t n_escapes;
    uint8_t mode;
    uint8_t lut[7];
};
static_assert(sizeof(LoomChunkHeader) == kLoomChunkHeaderBytes, "LoomChunkHeader must be 16 bytes");

static inline uint64_t loomkv_max_chunk_bytes_u64(uint32_t n_elems) {
    const uint64_t n_blocks = static_cast<uint64_t>(n_elems) / kLoomBlockElems;
    const uint64_t tail_elems = static_cast<uint64_t>(n_elems) % kLoomBlockElems;
    return static_cast<uint64_t>(kLoomChunkHeaderBytes)
         + n_blocks * (static_cast<uint64_t>(kLoomBlockElems) + kLoomBlockCodeBytes + kLoomBlockElems)
         + tail_elems * 2ULL;
}

static inline uint32_t loomkv_read_u32(const uint8_t* ptr) {
    uint32_t v = 0u;
    std::memcpy(&v, ptr, sizeof(v));
    return v;
}

static inline void loomkv_write_u32(uint8_t* ptr, uint32_t v) {
    std::memcpy(ptr, &v, sizeof(v));
}

static void loomkv_rank(const uint32_t* hist, int k, uint8_t* lut_out) {
    uint16_t order[256];
    for (uint16_t i = 0u; i < 256u; ++i) order[i] = i;
    std::partial_sort(order, order + k, order + 256, [&](uint16_t a, uint16_t b) {
        if (hist[a] != hist[b]) return hist[a] > hist[b];
        return a < b;
    });
    for (int i = 0; i < k; ++i) {
        lut_out[i] = static_cast<uint8_t>(order[i]);
    }
}

static void loomkv_build_top7_lut(
    const uint16_t* src,
    uint32_t n_elems,
    uint8_t mode,
    uint32_t hist_stride,
    uint8_t lut_out[7]
) {
    uint32_t hist[256] = {0};
    // Exact page histograms avoid changing the boundary rank of rare exponents.
    uint32_t stride = hist_stride;
    if (stride == 0u) {
        stride = (n_elems > 8192u) ? 9u : 1u;
    }
    if (mode == 0u) {
        for (uint64_t i = 0u; i < n_elems; i += stride) {
            hist[src[i] >> 8]++;
        }
    } else {
        for (uint64_t i = 0u; i < n_elems; i += stride) {
            hist[(src[i] >> 7) & 0xFFu]++;
        }
    }
    loomkv_rank(hist, 7, lut_out);
}

#if FS_LOOMKV_NEON

static inline void loomkv_split_u16x16_neon(
    const uint16_t* src,
    uint8_t mode,
    uint8x16_t& lo_out,
    uint8x16_t& hi_out
) {
    if (mode == 0u) {
        const uint8x16x2_t pair = vld2q_u8(reinterpret_cast<const uint8_t*>(src));
        lo_out = pair.val[0];
        hi_out = pair.val[1];
    } else {
        const uint16x8_t a = vld1q_u16(src);
        const uint16x8_t b = vld1q_u16(src + 8);
        const uint16x8_t ra = vorrq_u16(vshlq_n_u16(a, 1), vshrq_n_u16(a, 15));
        const uint16x8_t rb = vorrq_u16(vshlq_n_u16(b, 1), vshrq_n_u16(b, 15));
        const uint8x16_t ba = vreinterpretq_u8_u16(ra);
        const uint8x16_t bb = vreinterpretq_u8_u16(rb);
        lo_out = vuzp1q_u8(ba, bb);
        hi_out = vuzp2q_u8(ba, bb);
    }
}

static inline void loomkv_merge_u16x16_neon(
    uint16_t* dst,
    uint8_t mode,
    uint8x16_t lo_in,
    uint8x16_t hi_in
) {
    if (mode == 0u) {
        uint8x16x2_t pair;
        pair.val[0] = lo_in;
        pair.val[1] = hi_in;
        vst2q_u8(reinterpret_cast<uint8_t*>(dst), pair);
    } else {
        const uint8x16_t ba = vzip1q_u8(lo_in, hi_in);
        const uint8x16_t bb = vzip2q_u8(lo_in, hi_in);
        const uint16x8_t ra = vreinterpretq_u16_u8(ba);
        const uint16x8_t rb = vreinterpretq_u16_u8(bb);
        const uint16x8_t a = vorrq_u16(vshrq_n_u16(ra, 1), vshlq_n_u16(ra, 15));
        const uint16x8_t b = vorrq_u16(vshrq_n_u16(rb, 1), vshlq_n_u16(rb, 15));
        vst1q_u16(dst, a);
        vst1q_u16(dst + 8, b);
    }
}

static inline uint8x16_t loomkv_encode_hi16_neon(
    uint8x16_t hi,
    const uint8x16_t lut_v[7],
    const uint8x16_t code_v[7],
    uint8x16_t v7
) {
    uint8x16_t c = v7;
    c = vbslq_u8(vceqq_u8(hi, lut_v[0]), code_v[0], c);
    c = vbslq_u8(vceqq_u8(hi, lut_v[1]), code_v[1], c);
    c = vbslq_u8(vceqq_u8(hi, lut_v[2]), code_v[2], c);
    c = vbslq_u8(vceqq_u8(hi, lut_v[3]), code_v[3], c);
    c = vbslq_u8(vceqq_u8(hi, lut_v[4]), code_v[4], c);
    c = vbslq_u8(vceqq_u8(hi, lut_v[5]), code_v[5], c);
    c = vbslq_u8(vceqq_u8(hi, lut_v[6]), code_v[6], c);
    return c;
}

static inline uint16_t loomkv_movemask_u8_neon(uint8x16_t cmp) {
    static constexpr uint8_t kBitWeights[16] = {
        1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u,
        1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u
    };
    const uint8x16_t bits = vandq_u8(cmp, vld1q_u8(kBitWeights));
    const uint8_t lo = vaddv_u8(vget_low_u8(bits));
    const uint8_t hi = vaddv_u8(vget_high_u8(bits));
    return static_cast<uint16_t>(lo) | (static_cast<uint16_t>(hi) << 8);
}

static inline uint32_t loomkv_append_escapes_16_neon(
    uint8x16_t c,
    uint8x16_t hi,
    uint8x16_t v7,
    uint8_t* esc_out
) {
    if (__builtin_expect(vmaxvq_u8(c) < 7u, 1)) {
        return 0u;
    }
    const uint16_t mask = loomkv_movemask_u8_neon(vceqq_u8(c, v7));
    alignas(16) uint8_t h_arr[16];
    vst1q_u8(h_arr, hi);
    uint32_t m = mask;
    uint32_t cnt = 0u;
    while (m != 0u) {
        const int lane = __builtin_ctz(m);
        esc_out[cnt++] = h_arr[lane];
        m &= (m - 1u);
    }
    return cnt;
}

static inline uint8x16_t loomkv_patch_escapes_16_neon(
    uint8x16_t c,
    uint8x16_t hi,
    uint8x16_t v7,
    const uint8_t*& esc_ptr,
    const uint8_t* esc_end,
    bool& ok
) {
    if (__builtin_expect(vmaxvq_u8(c) < 7u, 1)) {
        return hi;
    }
    const uint16_t mask = loomkv_movemask_u8_neon(vceqq_u8(c, v7));
    const size_t cnt = static_cast<size_t>(__builtin_popcount(mask));
    if (__builtin_expect(static_cast<size_t>(esc_end - esc_ptr) < cnt, 0)) {
        ok = false;
        return hi;
    }
    alignas(16) uint8_t h_arr[16];
    vst1q_u8(h_arr, hi);
    uint32_t m = mask;
    while (m != 0u) {
        const int lane = __builtin_ctz(m);
        h_arr[lane] = *esc_ptr++;
        m &= (m - 1u);
    }
    return vld1q_u8(h_arr);
}

#else

static inline void loomkv_split_u16_scalar(uint16_t x, uint8_t mode, uint8_t& lo_out, uint8_t& hi_out) {
    if (mode == 0u) {
        lo_out = static_cast<uint8_t>(x & 0xFFu);
        hi_out = static_cast<uint8_t>(x >> 8);
    } else {
        const uint16_t r = static_cast<uint16_t>((x << 1) | (x >> 15));
        lo_out = static_cast<uint8_t>(r & 0xFFu);
        hi_out = static_cast<uint8_t>(r >> 8);
    }
}

static inline uint16_t loomkv_merge_u16_scalar(uint8_t lo_in, uint8_t hi_in, uint8_t mode) {
    const uint16_t r = static_cast<uint16_t>(lo_in) | (static_cast<uint16_t>(hi_in) << 8);
    if (mode == 0u) {
        return r;
    }
    return static_cast<uint16_t>((r >> 1) | (r << 15));
}

#endif

static uint32_t loomkv_encode_chunk_impl(
    const uint16_t* src,
    uint32_t n_elems,
    uint8_t mode,
    uint32_t hist_stride,
    uint8_t* dst,
    uint64_t dst_cap,
    const uint8_t* prepared_lut
) {
    if (mode > 1u) return 0u;
    const uint64_t max_needed = loomkv_max_chunk_bytes_u64(n_elems);
    if (dst_cap < max_needed) {
        return 0u;
    }
    const uint32_t n_blocks = n_elems / kLoomBlockElems;
    const uint32_t tail_elems = n_elems % kLoomBlockElems;
    const uint64_t lo_bytes = static_cast<uint64_t>(n_blocks) * kLoomBlockElems;
    const uint64_t code_bytes = static_cast<uint64_t>(n_blocks) * kLoomBlockCodeBytes;
    const uint64_t tail_bytes = static_cast<uint64_t>(tail_elems) * 2ULL;

    uint8_t lut[7];
    if (prepared_lut) std::memcpy(lut, prepared_lut, 7);
    else loomkv_build_top7_lut(src, n_elems, mode, hist_stride, lut);

    uint8_t* lo_ptr = dst + kLoomChunkHeaderBytes;
    uint8_t* code_ptr = lo_ptr + lo_bytes;
    uint8_t* esc_base = code_ptr + code_bytes;
    uint32_t n_escapes = 0u;

#if FS_LOOMKV_NEON
    uint8x16_t lut_v[7];
    uint8x16_t code_v[7];
    for (int i = 0; i < 7; ++i) {
        lut_v[i] = vdupq_n_u8(lut[i]);
        code_v[i] = vdupq_n_u8(static_cast<uint8_t>(i));
    }
    const uint8x16_t v7 = vdupq_n_u8(7u);
    const uint8x16_t mask1 = vdupq_n_u8(1u);
    const uint8x16_t mask3 = vdupq_n_u8(3u);

    for (uint32_t blk = 0u; blk < n_blocks; ++blk) {
        const uint16_t* bsrc = src + static_cast<size_t>(blk) * kLoomBlockElems;
        uint8_t* blo = lo_ptr + static_cast<size_t>(blk) * kLoomBlockElems;
        uint8_t* bcode = code_ptr + static_cast<size_t>(blk) * kLoomBlockCodeBytes;

        uint8x16_t lo[8], hi[8], c[8];
        for (int g = 0; g < 8; ++g) {
            loomkv_split_u16x16_neon(bsrc + g * 16, mode, lo[g], hi[g]);
            vst1q_u8(blo + g * 16, lo[g]);
            c[g] = loomkv_encode_hi16_neon(hi[g], lut_v, code_v, v7);
            n_escapes += loomkv_append_escapes_16_neon(c[g], hi[g], v7, esc_base + n_escapes);
        }

        const uint8x16_t p0 = vorrq_u8(
            vorrq_u8(c[0], vshlq_n_u8(c[1], 3)),
            vshlq_n_u8(vandq_u8(c[2], mask3), 6));
        const uint8x16_t p1 = vorrq_u8(
            vorrq_u8(vshrq_n_u8(c[2], 2), vshlq_n_u8(c[3], 1)),
            vorrq_u8(vshlq_n_u8(c[4], 4), vshlq_n_u8(vandq_u8(c[5], mask1), 7)));
        const uint8x16_t p2 = vorrq_u8(
            vorrq_u8(vshrq_n_u8(c[5], 1), vshlq_n_u8(c[6], 2)),
            vshlq_n_u8(c[7], 5));

        vst1q_u8(bcode + 0, p0);
        vst1q_u8(bcode + 16, p1);
        vst1q_u8(bcode + 32, p2);
    }
#else
    uint8_t inv_lut[256];
    std::memset(inv_lut, 7, sizeof(inv_lut));
    for (uint8_t i = 0u; i < 7u; ++i) {
        inv_lut[lut[i]] = i;
    }

    for (uint32_t blk = 0u; blk < n_blocks; ++blk) {
        const uint16_t* bsrc = src + static_cast<size_t>(blk) * kLoomBlockElems;
        uint8_t* blo = lo_ptr + static_cast<size_t>(blk) * kLoomBlockElems;
        uint8_t* bcode = code_ptr + static_cast<size_t>(blk) * kLoomBlockCodeBytes;

        uint8_t codes[8][16];
        for (int g = 0; g < 8; ++g) {
            for (int lane = 0; lane < 16; ++lane) {
                uint8_t lo_b = 0u, hi_b = 0u;
                loomkv_split_u16_scalar(bsrc[g * 16 + lane], mode, lo_b, hi_b);
                blo[g * 16 + lane] = lo_b;
                const uint8_t cd = inv_lut[hi_b];
                codes[g][lane] = cd;
                if (cd == 7u) {
                    esc_base[n_escapes++] = hi_b;
                }
            }
        }
        for (int lane = 0; lane < 16; ++lane) {
            const uint8_t c0 = codes[0][lane];
            const uint8_t c1 = codes[1][lane];
            const uint8_t c2 = codes[2][lane];
            const uint8_t c3 = codes[3][lane];
            const uint8_t c4 = codes[4][lane];
            const uint8_t c5 = codes[5][lane];
            const uint8_t c6 = codes[6][lane];
            const uint8_t c7 = codes[7][lane];
            bcode[0 + lane] = static_cast<uint8_t>(c0 | (c1 << 3) | ((c2 & 3u) << 6));
            bcode[16 + lane] = static_cast<uint8_t>((c2 >> 2) | (c3 << 1) | (c4 << 4) | ((c5 & 1u) << 7));
            bcode[32 + lane] = static_cast<uint8_t>((c5 >> 1) | (c6 << 2) | (c7 << 5));
        }
    }
#endif

    uint8_t* tail_dst = esc_base + n_escapes;
    if (tail_elems > 0u) {
        std::memcpy(tail_dst, src + static_cast<size_t>(n_blocks) * kLoomBlockElems, static_cast<size_t>(tail_bytes));
    }

    LoomChunkHeader hdr;
    hdr.n_elems = n_elems;
    hdr.n_escapes = n_escapes;
    hdr.mode = mode;
    std::memcpy(hdr.lut, lut, 7);
    std::memcpy(dst, &hdr, kLoomChunkHeaderBytes);

    const uint64_t total_out = static_cast<uint64_t>(kLoomChunkHeaderBytes) + lo_bytes + code_bytes + n_escapes + tail_bytes;
    return static_cast<uint32_t>(total_out);
}

static int loomkv_decode_chunk_impl(
    const uint8_t* src,
    uint64_t src_bytes,
    uint16_t* dst,
    uint32_t expected_elems,
    uint8_t expected_mode
) {
    if (src_bytes < kLoomChunkHeaderBytes) {
        return -1;
    }
    LoomChunkHeader hdr;
    std::memcpy(&hdr, src, kLoomChunkHeaderBytes);
    if (hdr.mode != expected_mode || hdr.mode > 1u) {
        return -5;
    }
    if (hdr.n_elems != expected_elems) {
        return -2;
    }
    const uint64_t n_blocks = static_cast<uint64_t>(hdr.n_elems) / kLoomBlockElems;
    const uint64_t tail_elems = static_cast<uint64_t>(hdr.n_elems) % kLoomBlockElems;
    const uint64_t lo_bytes = n_blocks * kLoomBlockElems;
    const uint64_t code_bytes = n_blocks * kLoomBlockCodeBytes;
    const uint64_t tail_bytes = tail_elems * 2ULL;
    if (static_cast<uint64_t>(hdr.n_escapes) > lo_bytes) {
        return -6;
    }
    const uint64_t total_expected =
        static_cast<uint64_t>(kLoomChunkHeaderBytes) + lo_bytes + code_bytes + static_cast<uint64_t>(hdr.n_escapes) + tail_bytes;
    if (src_bytes != total_expected) {
        return -3;
    }

    const uint8_t* lo_ptr = src + kLoomChunkHeaderBytes;
    const uint8_t* code_ptr = lo_ptr + lo_bytes;
    const uint8_t* esc_ptr = code_ptr + code_bytes;
    const uint8_t* esc_end = esc_ptr + hdr.n_escapes;
    const uint8_t mode = hdr.mode;

#if FS_LOOMKV_NEON
    alignas(16) uint8_t lut16[16] = {0};
    std::memcpy(lut16, hdr.lut, 7);
    const uint8x16_t lut_tbl = vld1q_u8(lut16);
    const uint8x16_t mask7 = vdupq_n_u8(7u);
    const uint8x16_t mask1 = vdupq_n_u8(1u);
    const uint8x16_t mask3 = vdupq_n_u8(3u);

    for (uint64_t blk = 0ULL; blk < n_blocks; ++blk) {
        const uint8_t* blo = lo_ptr + static_cast<size_t>(blk) * kLoomBlockElems;
        const uint8_t* bcode = code_ptr + static_cast<size_t>(blk) * kLoomBlockCodeBytes;
        uint16_t* bdst = dst + static_cast<size_t>(blk) * kLoomBlockElems;

        const uint8x16_t p0 = vld1q_u8(bcode + 0);
        const uint8x16_t p1 = vld1q_u8(bcode + 16);
        const uint8x16_t p2 = vld1q_u8(bcode + 32);

        const uint8x16_t c0 = vandq_u8(p0, mask7);
        const uint8x16_t c1 = vandq_u8(vshrq_n_u8(p0, 3), mask7);
        const uint8x16_t c2 = vorrq_u8(vshrq_n_u8(p0, 6), vshlq_n_u8(vandq_u8(p1, mask1), 2));
        const uint8x16_t c3 = vandq_u8(vshrq_n_u8(p1, 1), mask7);
        const uint8x16_t c4 = vandq_u8(vshrq_n_u8(p1, 4), mask7);
        const uint8x16_t c5 = vorrq_u8(vshrq_n_u8(p1, 7), vshlq_n_u8(vandq_u8(p2, mask3), 1));
        const uint8x16_t c6 = vandq_u8(vshrq_n_u8(p2, 2), mask7);
        const uint8x16_t c7 = vshrq_n_u8(p2, 5);

        uint8x16_t h0 = vqtbl1q_u8(lut_tbl, c0);
        uint8x16_t h1 = vqtbl1q_u8(lut_tbl, c1);
        uint8x16_t h2 = vqtbl1q_u8(lut_tbl, c2);
        uint8x16_t h3 = vqtbl1q_u8(lut_tbl, c3);
        uint8x16_t h4 = vqtbl1q_u8(lut_tbl, c4);
        uint8x16_t h5 = vqtbl1q_u8(lut_tbl, c5);
        uint8x16_t h6 = vqtbl1q_u8(lut_tbl, c6);
        uint8x16_t h7 = vqtbl1q_u8(lut_tbl, c7);

        const uint8x16_t mall = vmaxq_u8(
            vmaxq_u8(vmaxq_u8(c0, c1), vmaxq_u8(c2, c3)),
            vmaxq_u8(vmaxq_u8(c4, c5), vmaxq_u8(c6, c7)));
        if (__builtin_expect(vmaxvq_u8(mall) == 7u, 0)) {
            bool ok = true;
            h0 = loomkv_patch_escapes_16_neon(c0, h0, mask7, esc_ptr, esc_end, ok);
            h1 = loomkv_patch_escapes_16_neon(c1, h1, mask7, esc_ptr, esc_end, ok);
            h2 = loomkv_patch_escapes_16_neon(c2, h2, mask7, esc_ptr, esc_end, ok);
            h3 = loomkv_patch_escapes_16_neon(c3, h3, mask7, esc_ptr, esc_end, ok);
            h4 = loomkv_patch_escapes_16_neon(c4, h4, mask7, esc_ptr, esc_end, ok);
            h5 = loomkv_patch_escapes_16_neon(c5, h5, mask7, esc_ptr, esc_end, ok);
            h6 = loomkv_patch_escapes_16_neon(c6, h6, mask7, esc_ptr, esc_end, ok);
            h7 = loomkv_patch_escapes_16_neon(c7, h7, mask7, esc_ptr, esc_end, ok);
            if (__builtin_expect(!ok, 0)) {
                return -7;
            }
        }

        loomkv_merge_u16x16_neon(bdst + 0, mode, vld1q_u8(blo + 0), h0);
        loomkv_merge_u16x16_neon(bdst + 16, mode, vld1q_u8(blo + 16), h1);
        loomkv_merge_u16x16_neon(bdst + 32, mode, vld1q_u8(blo + 32), h2);
        loomkv_merge_u16x16_neon(bdst + 48, mode, vld1q_u8(blo + 48), h3);
        loomkv_merge_u16x16_neon(bdst + 64, mode, vld1q_u8(blo + 64), h4);
        loomkv_merge_u16x16_neon(bdst + 80, mode, vld1q_u8(blo + 80), h5);
        loomkv_merge_u16x16_neon(bdst + 96, mode, vld1q_u8(blo + 96), h6);
        loomkv_merge_u16x16_neon(bdst + 112, mode, vld1q_u8(blo + 112), h7);
    }
#else
    for (uint64_t blk = 0ULL; blk < n_blocks; ++blk) {
        const uint8_t* blo = lo_ptr + static_cast<size_t>(blk) * kLoomBlockElems;
        const uint8_t* bcode = code_ptr + static_cast<size_t>(blk) * kLoomBlockCodeBytes;
        uint16_t* bdst = dst + static_cast<size_t>(blk) * kLoomBlockElems;

        uint8_t codes[8][16];
        for (int lane = 0; lane < 16; ++lane) {
            const uint8_t p0 = bcode[0 + lane];
            const uint8_t p1 = bcode[16 + lane];
            const uint8_t p2 = bcode[32 + lane];
            codes[0][lane] = static_cast<uint8_t>(p0 & 7u);
            codes[1][lane] = static_cast<uint8_t>((p0 >> 3) & 7u);
            codes[2][lane] = static_cast<uint8_t>((p0 >> 6) | ((p1 & 1u) << 2));
            codes[3][lane] = static_cast<uint8_t>((p1 >> 1) & 7u);
            codes[4][lane] = static_cast<uint8_t>((p1 >> 4) & 7u);
            codes[5][lane] = static_cast<uint8_t>((p1 >> 7) | ((p2 & 3u) << 1));
            codes[6][lane] = static_cast<uint8_t>((p2 >> 2) & 7u);
            codes[7][lane] = static_cast<uint8_t>(p2 >> 5);
        }
        for (int g = 0; g < 8; ++g) {
            for (int lane = 0; lane < 16; ++lane) {
                const uint8_t cd = codes[g][lane];
                uint8_t hi_b;
                if (cd == 7u) {
                    if (__builtin_expect(esc_ptr >= esc_end, 0)) {
                        return -7;
                    }
                    hi_b = *esc_ptr++;
                } else {
                    hi_b = hdr.lut[cd];
                }
                const int idx = g * 16 + lane;
                bdst[idx] = loomkv_merge_u16_scalar(blo[idx], hi_b, mode);
            }
        }
    }
#endif

    if (esc_ptr != esc_end) {
        return -4;
    }
    if (tail_elems > 0ULL) {
        std::memcpy(dst + static_cast<size_t>(n_blocks) * kLoomBlockElems, esc_end, static_cast<size_t>(tail_bytes));
    }
    return 0;
}

// LMKV v2 (little endian): v1-sized header, 16 exponent bytes, cumulative
// uint32 escape counts at internal boundaries, chunks, 64-bit check word.
// The initial count is zero and the final count follows from the byte length.
// Each chunk holds n sign/mantissa bytes, ceil(n/2) low-nibble-first codes,
// then sorted (uint16 local position, uint8 exponent) triples. All 16 codes
// are dense; an escape writes code zero and patches the exponent after lookup.
static uint64_t loomkv_check_word(const uint8_t* p, uint64_t bytes) {
    // Vectorizable unsigned word sum catches every single-bit change. The
    // enclosing disk section independently checks CRC32, including ordering.
    uint64_t sum = 0;
    for (uint64_t i = 0; i < bytes / 8; ++i) {
        uint64_t word;
        std::memcpy(&word, p + i * 8, 8);
        sum += word;
    }
    uint64_t tail = 0;
    std::memcpy(&tail, p + (bytes & ~7ULL), bytes % 8);
    return sum + tail;
}

static inline uint64_t t16_dense_bytes(uint64_t n) {
    return n + (n + 1) / 2;
}

static int t16_decode_chunk(const uint8_t* sm, uint32_t n, uint32_t count,
                            const uint8_t* lut, uint16_t* out) {
    const uint8_t* codes = sm + n;
    uint32_t i = 0;
#if FS_LOOMKV_NEON
    const uint8x16_t table = vld1q_u8(lut);
    for (; i + 32 <= n; i += 32) {
        const uint8x16_t pair = vld1q_u8(codes + i / 2);
        const uint8x16x2_t idx = vzipq_u8(vandq_u8(pair, vdupq_n_u8(15)), vshrq_n_u8(pair, 4));
        for (int h = 0; h < 2; ++h) {
            const uint8x16_t e = vqtbl1q_u8(table, idx.val[h]);
            const uint8x16_t s = vld1q_u8(sm + i + 16 * h);
            const uint8x16_t lo = vsliq_n_u8(s, e, 7);
            const uint8x16_t hi = vsriq_n_u8(s, e, 1);
            const uint8x16x2_t words = vzipq_u8(lo, hi);
            vst1q_u16(out + i + 16 * h, vreinterpretq_u16_u8(words.val[0]));
            vst1q_u16(out + i + 16 * h + 8, vreinterpretq_u16_u8(words.val[1]));
        }
    }
#endif
    for (; i < n; ++i) {
        const uint8_t code = (codes[i / 2] >> (4 * (i & 1))) & 15;
        out[i] = ((sm[i] & 128) << 8) | (lut[code] << 7) | (sm[i] & 127);
    }
    if ((n & 1) && (codes[n / 2] & 0xf0)) return -21;
    const uint8_t* esc = sm + t16_dense_bytes(n);
    uint32_t next = 0;
    for (uint32_t j = 0; j < count; ++j, esc += 3) {
        const uint32_t pos = esc[0] | (esc[1] << 8);
        if (pos < next || pos >= n) return -22;
        next = pos + 1;
        out[pos] = (out[pos] & 0x807f) | (esc[2] << 7);
    }
    return 0;
}

static int loomkv_threads(uint64_t n, uint32_t chunks, int limit) {
    if (n < 65536 || chunks <= 1 || limit == 1) return 1;
    const int workers = limit > 0 ? detect_worker_threads(limit) : std::min(8, detect_worker_threads(0));
    return std::min(workers, static_cast<int>(chunks));
}

static int t16_decode(const uint8_t* src, uint64_t bytes, uint16_t* out,
                      uint32_t n, uint32_t ce, int limit) {
    const uint32_t chunks = (uint64_t(n) + ce - 1) / ce;
    const uint64_t base = 32ULL + (chunks ? 4ULL * (chunks - 1) : 0);
    if (chunks > kLoomMaxChunks || bytes < base + 8 || (n && !out)) return -17;
    const uint8_t* dir = src + 32;
    const uint64_t dense = (n / ce) * t16_dense_bytes(ce) + t16_dense_bytes(n % ce);
    if (bytes < base + dense + 8) return -18;
    const uint64_t sparse = bytes - base - dense - 8;
    if (sparse % 3 || sparse / 3 > n) return -18;
    const uint32_t total = sparse / 3;
    uint64_t check;
    std::memcpy(&check, src + bytes - 8, 8);
    if (check != loomkv_check_word(src, bytes - 8)) return -19;
    const int nt = loomkv_threads(n, chunks, limit);
    std::atomic<int> error{0};
    parallel_for_chunks(nt, [&](int tid) {
        for (uint32_t c = uint64_t(chunks) * tid / nt; c < uint64_t(chunks) * (tid + 1) / nt; ++c) {
            const uint32_t start = c * ce, len = std::min(ce, n - start);
            const uint32_t first = c ? loomkv_read_u32(dir + (c - 1) * 4) : 0;
            const uint32_t last = c + 1 == chunks ? total : loomkv_read_u32(dir + c * 4);
            if (first > last || last > total || last - first > len) {
                error.store(-20);
                return;
            }
            const uint8_t* sm = src + base + c * t16_dense_bytes(ce) + 3ULL * first;
            const int rc = t16_decode_chunk(sm, len, last - first, src + 16, out + start);
            if (rc) { error.store(rc); return; }
        }
    });
    return error.load();
}

} // namespace

extern "C" {

// An exact histogram is required even on cache hits: a low escape rate alone
// does not establish which side of the storage crossover this blob occupies.
void fast_cpu_loomkv_plan(const uint16_t* src, uint32_t n, uint8_t* lut, bool cached,
                          uint32_t* misses, uint32_t ce, uint8_t* chunk_luts) {
    uint32_t hist[256] = {};
    misses[0] = 0;
    if (chunk_luts && ce) {
        // v1 uses one Top-7 per chunk. Count its actual dictionaries rather
        // than treating a mixture of narrow chunks as a broad distribution.
        for (uint32_t start = 0; start < n; start += ce, chunk_luts += 7) {
            const uint32_t len = std::min(ce, n - start);
            uint32_t local[256] = {};
            for (uint32_t i = 0; i < len; ++i) ++local[(src[start + i] >> 7) & 255];
            for (int i = 0; i < 256; ++i) hist[i] += local[i];
            loomkv_rank(local, 7, chunk_luts);
            misses[0] += len;
            for (int i = 0; i < 7; ++i) misses[0] -= local[chunk_luts[i]];
        }
    } else {
        for (uint32_t i = 0; i < n; ++i) ++hist[(src[i] >> 7) & 255];
    }
    if (cached) {
        bool seen[256] = {};
        uint32_t miss = n, weakest = n;
        for (int i = 0; i < 16; ++i) {
            if (seen[lut[i]]) { cached = false; break; }
            seen[lut[i]] = true;
            miss -= hist[lut[i]];
            weakest = std::min(weakest, hist[lut[i]]);
        }
        // Also invalidate below the drift limit if a new symbol displaced
        // the least frequent entry. Otherwise the crossover could be wrong.
        if (50ULL * miss > n) cached = false;
        for (int i = 0; i < 256 && cached; ++i)
            if (!seen[i] && hist[i] > weakest) cached = false;
    }
    if (!cached) loomkv_rank(hist, 16, lut);
    misses[1] = n;
    for (int i = 0; i < 16; ++i) misses[1] -= hist[lut[i]];
}

int fast_cpu_loomkv_t16_encode(const uint16_t* src, uint32_t n, uint32_t ce,
                               const uint8_t* lut, uint8_t* dst, uint64_t cap) {
    if (!ce || ce > 65536 || n > kLoomMaxElems || !dst || !lut || (n && !src)) return -1;
    const uint32_t chunks = (uint64_t(n) + ce - 1) / ce;
    const uint64_t base = 32ULL + (chunks ? 4ULL * (chunks - 1) : 0);
    if (chunks > kLoomMaxChunks || cap < base + 8) return -2;
    LoomContainerHeader hdr{{'L','M','K','V'}, 2, 1, 0, n, ce};
    std::memcpy(dst, &hdr, 16);
    std::memcpy(dst + 16, lut, 16);
    uint8_t codes[256];
    std::memset(codes, 0xff, sizeof(codes));
    for (uint8_t i = 0; i < 16; ++i) codes[lut[i]] = i;
    uint32_t escapes = 0;
    uint64_t off = base;
    for (uint32_t c = 0; c < chunks; ++c) {
        const uint32_t start = c * ce, len = std::min(ce, n - start);
        if (off + t16_dense_bytes(len) > cap - 8) return -3;
        uint8_t* sm = dst + off;
        uint8_t* nib = sm + len;
        off += t16_dense_bytes(len);
        for (uint32_t i = 0; i < len; ++i) {
            const uint16_t word = src[start + i];
            sm[i] = ((word >> 8) & 128) | (word & 127);
            const uint8_t exp = (word >> 7) & 255;
            uint8_t code = codes[exp];
            if (code == 0xff) {
                if (off + 3 > cap - 8) return -4;
                dst[off++] = uint8_t(i);
                dst[off++] = uint8_t(i >> 8);
                dst[off++] = exp;
                ++escapes;
                code = 0;
            }
            if (i & 1) nib[i / 2] |= code << 4;
            else nib[i / 2] = code;
        }
        if (c + 1 < chunks) loomkv_write_u32(dst + 32 + c * 4, escapes);
    }
    if (off != cap - 8) return -5;
    const uint64_t check = loomkv_check_word(dst, off);
    std::memcpy(dst + off, &check, 8);
    return 0;
}


int fast_cpu_loomkv_isa_id(void) {
    return FS_LOOMKV_NEON;
}

uint64_t fast_cpu_loomkv_max_encoded_bytes(uint64_t total_elems, uint32_t chunk_elems) {
    if (total_elems == 0ULL) {
        return static_cast<uint64_t>(kLoomContainerHeaderBytes);
    }
    if (total_elems > kLoomMaxElems) {
        return 0ULL;
    }
    const uint32_t ce = (chunk_elems == 0u) ? kLoomDefaultChunkElems : chunk_elems;
    const uint64_t n_chunks = (total_elems - 1ULL) / static_cast<uint64_t>(ce) + 1ULL;
    if (n_chunks > kLoomMaxChunks) {
        return 0ULL;
    }
    const uint64_t full_chunks = total_elems / static_cast<uint64_t>(ce);
    const uint32_t rem_elems = static_cast<uint32_t>(total_elems % static_cast<uint64_t>(ce));
    uint64_t total = static_cast<uint64_t>(kLoomContainerHeaderBytes) + (n_chunks + 1ULL) * 4ULL;
    total += full_chunks * loomkv_max_chunk_bytes_u64(ce);
    if (rem_elems > 0u) {
        total += loomkv_max_chunk_bytes_u64(rem_elems);
    }
    return total;
}

int fast_cpu_loomkv_inspect_header(
    const uint8_t* src,
    uint64_t src_bytes,
    uint32_t* out_total_elems,
    uint8_t* out_mode,
    uint32_t* out_chunk_elems
) {
    if (src == nullptr || src_bytes < kLoomContainerHeaderBytes) {
        return -10;
    }
    LoomContainerHeader hdr;
    std::memcpy(&hdr, src, kLoomContainerHeaderBytes);
    if (hdr.magic[0] != 'L' || hdr.magic[1] != 'M' || hdr.magic[2] != 'K' || hdr.magic[3] != 'V') {
        return -11;
    }
    if (hdr.flags != 0u || hdr.total_elems > kLoomMaxElems || hdr.total_elems > src_bytes) return -12;
    if (hdr.version == 2u) {
        if (hdr.mode != 1u || !hdr.chunk_elems || hdr.chunk_elems > 65536 || src_bytes < 40) return -12;
    } else if (hdr.version != 1u || hdr.mode > 1u) {
        return -12;
    }
    if (hdr.total_elems > 0u && hdr.chunk_elems == 0u) {
        return -13;
    }
    if (out_total_elems != nullptr) *out_total_elems = hdr.total_elems;
    if (out_mode != nullptr) *out_mode = hdr.mode;
    if (out_chunk_elems != nullptr) *out_chunk_elems = hdr.chunk_elems;
    return 0;
}

uint64_t fast_cpu_loomkv_encode_planned(
    const uint16_t* src,
    uint64_t total_elems,
    uint8_t mode,
    uint32_t chunk_elems,
    uint32_t hist_stride,
    int max_threads,
    uint8_t* dst,
    uint64_t dst_cap,
    const uint8_t* chunk_luts
) {
    if (mode > 1u || dst == nullptr || total_elems > kLoomMaxElems) {
        return 0ULL;
    }
    if (total_elems == 0ULL) {
        if (dst_cap < kLoomContainerHeaderBytes) return 0ULL;
        LoomContainerHeader hdr;
        hdr.magic[0] = 'L'; hdr.magic[1] = 'M'; hdr.magic[2] = 'K'; hdr.magic[3] = 'V';
        hdr.version = 1u;
        hdr.mode = mode;
        hdr.flags = 0u;
        hdr.total_elems = 0u;
        hdr.chunk_elems = 0u;
        std::memcpy(dst, &hdr, kLoomContainerHeaderBytes);
        return static_cast<uint64_t>(kLoomContainerHeaderBytes);
    }
    if (src == nullptr) {
        return 0ULL;
    }
    const uint32_t ce = (chunk_elems == 0u) ? kLoomDefaultChunkElems : chunk_elems;
    const uint64_t needed_cap = fast_cpu_loomkv_max_encoded_bytes(total_elems, ce);
    if (needed_cap == 0ULL || dst_cap < needed_cap) {
        return 0ULL;
    }

    const uint32_t n_chunks = static_cast<uint32_t>((total_elems - 1ULL) / static_cast<uint64_t>(ce) + 1ULL);
    const uint64_t payload_base = static_cast<uint64_t>(kLoomContainerHeaderBytes) + (static_cast<uint64_t>(n_chunks) + 1ULL) * 4ULL;

    const int nt = loomkv_threads(total_elems, n_chunks, max_threads);

    std::vector<uint32_t> chunk_lens(n_chunks, 0u);
    std::vector<uint32_t> w_start(static_cast<size_t>(nt), 0u);
    std::vector<uint32_t> w_end(static_cast<size_t>(nt), 0u);
    std::vector<uint64_t> w_slot(static_cast<size_t>(nt), 0ULL);
    std::vector<uint64_t> w_cap(static_cast<size_t>(nt), 0ULL);
    std::vector<uint64_t> w_written(static_cast<size_t>(nt), 0ULL);

    uint64_t slot_cursor = 0ULL;
    for (int t = 0; t < nt; ++t) {
        const uint32_t cs = static_cast<uint32_t>((static_cast<uint64_t>(n_chunks) * static_cast<uint64_t>(t)) / static_cast<uint64_t>(nt));
        const uint32_t ce_idx = static_cast<uint32_t>((static_cast<uint64_t>(n_chunks) * static_cast<uint64_t>(t + 1)) / static_cast<uint64_t>(nt));
        w_start[static_cast<size_t>(t)] = cs;
        w_end[static_cast<size_t>(t)] = ce_idx;
        w_slot[static_cast<size_t>(t)] = slot_cursor;
        uint64_t cap = 0ULL;
        for (uint32_t c = cs; c < ce_idx; ++c) {
            const uint64_t elem_off = static_cast<uint64_t>(c) * static_cast<uint64_t>(ce);
            const uint32_t c_elems = static_cast<uint32_t>(std::min<uint64_t>(ce, total_elems - elem_off));
            cap += loomkv_max_chunk_bytes_u64(c_elems);
        }
        w_cap[static_cast<size_t>(t)] = cap;
        slot_cursor += cap;
    }

    std::atomic<int> err_flag{0};
    parallel_for_chunks(nt, [&](int tid) {
        const uint32_t cs = w_start[static_cast<size_t>(tid)];
        const uint32_t ce_idx = w_end[static_cast<size_t>(tid)];
        uint8_t* out_cur = dst + payload_base + w_slot[static_cast<size_t>(tid)];
        uint64_t rem_cap = w_cap[static_cast<size_t>(tid)];
        uint64_t written = 0ULL;
        for (uint32_t c = cs; c < ce_idx; ++c) {
            const uint64_t elem_off = static_cast<uint64_t>(c) * static_cast<uint64_t>(ce);
            const uint32_t c_elems = static_cast<uint32_t>(std::min<uint64_t>(ce, total_elems - elem_off));
            const uint32_t clen = loomkv_encode_chunk_impl(
                src + elem_off, c_elems, mode, hist_stride, out_cur, rem_cap,
                chunk_luts ? chunk_luts + 7 * c : nullptr);
            if (clen == 0u || static_cast<uint64_t>(clen) > rem_cap) {
                err_flag.store(1, std::memory_order_relaxed);
                return;
            }
            chunk_lens[c] = clen;
            out_cur += clen;
            rem_cap -= clen;
            written += clen;
        }
        w_written[static_cast<size_t>(tid)] = written;
    });

    if (err_flag.load(std::memory_order_relaxed) != 0) {
        return 0ULL;
    }

    uint64_t cur_off = w_written[0];
    for (int t = 1; t < nt; ++t) {
        const uint64_t ww = w_written[static_cast<size_t>(t)];
        if (ww > 0ULL) {
            const uint64_t src_off = w_slot[static_cast<size_t>(t)];
            if (cur_off != src_off) {
                std::memmove(dst + payload_base + cur_off, dst + payload_base + src_off, static_cast<size_t>(ww));
            }
            cur_off += ww;
        }
    }

    if (cur_off > 0xFFFFFFFFULL) {
        return 0ULL;
    }

    uint32_t running = 0u;
    uint8_t* dir_ptr = dst + kLoomContainerHeaderBytes;
    for (uint32_t c = 0u; c < n_chunks; ++c) {
        loomkv_write_u32(dir_ptr + static_cast<size_t>(c) * 4u, running);
        running += chunk_lens[c];
    }
    loomkv_write_u32(dir_ptr + static_cast<size_t>(n_chunks) * 4u, running);

    LoomContainerHeader hdr;
    hdr.magic[0] = 'L'; hdr.magic[1] = 'M'; hdr.magic[2] = 'K'; hdr.magic[3] = 'V';
    hdr.version = 1u;
    hdr.mode = mode;
    hdr.flags = 0u;
    hdr.total_elems = static_cast<uint32_t>(total_elems);
    hdr.chunk_elems = ce;
    std::memcpy(dst, &hdr, kLoomContainerHeaderBytes);

    return payload_base + cur_off;
}

uint64_t fast_cpu_loomkv_encode_u16(const uint16_t* src, uint64_t total_elems, uint8_t mode,
        uint32_t chunk_elems, uint32_t hist_stride, int max_threads, uint8_t* dst, uint64_t dst_cap) {
    return fast_cpu_loomkv_encode_planned(src, total_elems, mode, chunk_elems, hist_stride,
                                          max_threads, dst, dst_cap, nullptr);
}

int fast_cpu_loomkv_decode_u16(
    const uint8_t* src,
    uint64_t src_bytes,
    uint16_t* dst,
    uint64_t dst_elems,
    int max_threads
) {
    uint32_t total_elems = 0u;
    uint8_t mode = 0u;
    uint32_t ce = 0u;
    const int hrc = fast_cpu_loomkv_inspect_header(src, src_bytes, &total_elems, &mode, &ce);
    if (hrc != 0) {
        return hrc;
    }
    if (static_cast<uint64_t>(total_elems) != dst_elems) {
        return -2;
    }
    if (src[4] == 2) return t16_decode(src, src_bytes, dst, total_elems, ce, max_threads);
    if (total_elems == 0u) {
        return (src_bytes == kLoomContainerHeaderBytes) ? 0 : -14;
    }
    if (dst == nullptr) {
        return -1;
    }
    const uint64_t n_chunks_u64 = (static_cast<uint64_t>(total_elems) - 1ULL) / static_cast<uint64_t>(ce) + 1ULL;
    if (n_chunks_u64 > kLoomMaxChunks) {
        return -13;
    }
    const uint32_t n_chunks = static_cast<uint32_t>(n_chunks_u64);
    const uint64_t payload_base = static_cast<uint64_t>(kLoomContainerHeaderBytes) + (n_chunks_u64 + 1ULL) * 4ULL;
    if (src_bytes < payload_base) {
        return -14;
    }
    const uint64_t payload_bytes = src_bytes - payload_base;
    const uint8_t* dir_ptr = src + kLoomContainerHeaderBytes;

    uint32_t prev_off = loomkv_read_u32(dir_ptr);
    if (prev_off != 0u) {
        return -15;
    }
    for (uint32_t c = 1u; c <= n_chunks; ++c) {
        const uint32_t cur_off = loomkv_read_u32(dir_ptr + static_cast<size_t>(c) * 4u);
        if (cur_off < prev_off) {
            return -15;
        }
        prev_off = cur_off;
    }
    if (static_cast<uint64_t>(prev_off) != payload_bytes) {
        return -16;
    }

    const uint8_t* payload_ptr = src + payload_base;
    const int nt = loomkv_threads(total_elems, n_chunks, max_threads);

    std::atomic<int> first_err{0};
    parallel_for_chunks(nt, [&](int tid) {
        const uint32_t cs = static_cast<uint32_t>((static_cast<uint64_t>(n_chunks) * static_cast<uint64_t>(tid)) / static_cast<uint64_t>(nt));
        const uint32_t ce_idx = static_cast<uint32_t>((static_cast<uint64_t>(n_chunks) * static_cast<uint64_t>(tid + 1)) / static_cast<uint64_t>(nt));
        for (uint32_t c = cs; c < ce_idx; ++c) {
            if (__builtin_expect(first_err.load(std::memory_order_relaxed) != 0, 0)) {
                return;
            }
            const uint32_t off0 = loomkv_read_u32(dir_ptr + static_cast<size_t>(c) * 4u);
            const uint32_t off1 = loomkv_read_u32(dir_ptr + static_cast<size_t>(c + 1u) * 4u);
            const uint64_t elem_off = static_cast<uint64_t>(c) * static_cast<uint64_t>(ce);
            const uint32_t c_elems = static_cast<uint32_t>(std::min<uint64_t>(ce, static_cast<uint64_t>(total_elems) - elem_off));
            const int rc = loomkv_decode_chunk_impl(
                payload_ptr + off0,
                static_cast<uint64_t>(off1 - off0),
                dst + elem_off,
                c_elems,
                mode
            );
            if (__builtin_expect(rc != 0, 0)) {
                int expected = 0;
                first_err.compare_exchange_strong(expected, rc, std::memory_order_relaxed);
                return;
            }
        }
    });
    return first_err.load(std::memory_order_relaxed);
}

} // extern "C"
"""

_LOOMKV_CPP_SOURCE = _LOOMKV_CPP_HEAD + _COMMON_RUNTIME_CPP + _LOOMKV_CPP_BODY

_PLE_FAST_CPP_SOURCE = r"""
#include <cstdint>
#include <cstring>

#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

static inline uint64_t ple_splitmix64(uint64_t v) {
    v += 0x9E3779B97F4A7C15ULL;
    v = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ULL;
    v = (v ^ (v >> 27)) * 0x94D049BB133111EBULL;
    return v ^ (v >> 31);
}

static inline float ple_bf16_to_f32(uint16_t h) {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t ple_f32_to_bf16_rne(float x) {
    uint32_t bits;
    std::memcpy(&bits, &x, sizeof(bits));
    uint16_t upper = static_cast<uint16_t>(bits >> 16);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>(upper | 0x0040u);
    }
    uint32_t rounded = bits + 0x7FFFu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>(rounded >> 16);
}

extern "C" {

int64_t fast_cpu_ple_cache_probe(
    const int64_t* row_ids,
    int64_t n,
    uint32_t* tags,
    uint8_t* age,
    const uint8_t* payload,
    int64_t sets,
    int64_t row_stride,
    uint8_t* out_raw,
    int64_t* miss_pos_out,
    int64_t* hits_out
) {
    int64_t hits = 0;
    int64_t misses = 0;
    const uint64_t u_sets = static_cast<uint64_t>(sets);
    const size_t stride = static_cast<size_t>(row_stride);
    for (int64_t i = 0; i < n; ++i) {
        const uint64_t rid = static_cast<uint64_t>(row_ids[i]);
        const uint64_t s = ple_splitmix64(rid) % u_sets;
        const uint32_t tag = static_cast<uint32_t>(rid);
        const uint32_t* row_tags = tags + s * 4;
        int way = -1;
        if (row_tags[0] == tag) way = 0;
        else if (row_tags[1] == tag) way = 1;
        else if (row_tags[2] == tag) way = 2;
        else if (row_tags[3] == tag) way = 3;
        if (way >= 0) {
            std::memcpy(
                out_raw + static_cast<size_t>(i) * stride,
                payload + (s * 4 + static_cast<uint64_t>(way)) * stride,
                stride
            );
            uint8_t* row_age = age + s * 4;
            const uint8_t old = row_age[way];
            if (old != 0) {
                for (int k = 0; k < 4; ++k) {
                    if (row_age[k] < old) {
                        row_age[k] = static_cast<uint8_t>(row_age[k] + 1);
                    }
                }
                row_age[way] = 0;
            }
            ++hits;
        } else {
            miss_pos_out[misses++] = i;
        }
    }
    if (hits_out != nullptr) {
        *hits_out = hits;
    }
    return misses;
}

void fast_cpu_ple_cache_insert(
    const int64_t* row_ids,
    const uint8_t* raw_rows,
    int64_t n,
    uint32_t* tags,
    uint8_t* age,
    uint8_t* payload,
    int64_t sets,
    int64_t row_stride,
    int64_t* inserts_out,
    int64_t* evictions_out
) {
    int64_t inserts = 0;
    int64_t evictions = 0;
    const uint64_t u_sets = static_cast<uint64_t>(sets);
    const size_t stride = static_cast<size_t>(row_stride);
    constexpr uint32_t kEmpty = 0xFFFFFFFFu;
    for (int64_t i = 0; i < n; ++i) {
        const uint64_t rid = static_cast<uint64_t>(row_ids[i]);
        const uint64_t s = ple_splitmix64(rid) % u_sets;
        const uint32_t tag = static_cast<uint32_t>(rid);
        uint32_t* row_tags = tags + s * 4;
        uint8_t* row_age = age + s * 4;
        int w = -1;
        for (int cand = 0; cand < 4; ++cand) {
            if (row_tags[cand] == tag) {
                w = cand;
                break;
            }
        }
        if (w >= 0) {
            const uint8_t old = row_age[w];
            if (old != 0) {
                for (int k = 0; k < 4; ++k) {
                    if (row_age[k] < old) {
                        row_age[k] = static_cast<uint8_t>(row_age[k] + 1);
                    }
                }
                row_age[w] = 0;
            }
            std::memcpy(
                payload + (s * 4 + static_cast<uint64_t>(w)) * stride,
                raw_rows + static_cast<size_t>(i) * stride,
                stride
            );
            continue;
        }
        for (int cand = 0; cand < 4; ++cand) {
            if (row_tags[cand] == kEmpty) {
                w = cand;
                break;
            }
        }
        if (w < 0) {
            w = 0;
            uint8_t best_age = row_age[0];
            for (int cand = 1; cand < 4; ++cand) {
                if (row_age[cand] > best_age) {
                    best_age = row_age[cand];
                    w = cand;
                }
            }
            ++evictions;
        }
        const uint8_t old = row_age[w];
        for (int k = 0; k < 4; ++k) {
            if (row_age[k] < old) {
                row_age[k] = static_cast<uint8_t>(row_age[k] + 1);
            }
        }
        row_age[w] = 0;
        row_tags[w] = tag;
        std::memcpy(
            payload + (s * 4 + static_cast<uint64_t>(w)) * stride,
            raw_rows + static_cast<size_t>(i) * stride,
            stride
        );
        ++inserts;
    }
    if (inserts_out != nullptr) {
        *inserts_out = inserts;
    }
    if (evictions_out != nullptr) {
        *evictions_out = evictions;
    }
}

#if defined(__clang__)
#pragma clang fp contract(off)
#endif
void fast_cpu_ple_q4_g32_to_bf16(
    const uint8_t* raw,
    int64_t n_rows,
    int64_t row_width,
    int32_t has_scale,
    float weight_scale,
    uint16_t* out_bf16
) {
    const int64_t n_groups = row_width >> 5;
    const size_t w_bytes = static_cast<size_t>(row_width >> 1);
    const size_t sb_bytes = static_cast<size_t>(n_groups * 2);
    const size_t row_stride = w_bytes + sb_bytes * 2;
    for (int64_t r = 0; r < n_rows; ++r) {
        const uint8_t* row_ptr = raw + static_cast<size_t>(r) * row_stride;
        const uint8_t* s_ptr = row_ptr + w_bytes;
        const uint8_t* b_ptr = s_ptr + sb_bytes;
        uint16_t* dst = out_bf16 + static_cast<size_t>(r) * static_cast<size_t>(row_width);
        for (int64_t g = 0; g < n_groups; ++g) {
            uint16_t s_u16, b_u16;
            std::memcpy(&s_u16, s_ptr + static_cast<size_t>(g) * 2, 2);
            std::memcpy(&b_u16, b_ptr + static_cast<size_t>(g) * 2, 2);
            const float sc = ple_bf16_to_f32(s_u16);
            const float bi = ple_bf16_to_f32(b_u16);
            const uint8_t* gw = row_ptr + static_cast<size_t>(g) * 16;
            uint16_t* gdst = dst + static_cast<size_t>(g) * 32;
            for (int w = 0; w < 4; ++w) {
                uint32_t word;
                std::memcpy(&word, gw + static_cast<size_t>(w) * 4, 4);
                for (int nib = 0; nib < 8; ++nib) {
                    const float code = static_cast<float>((word >> (nib * 4)) & 0xFu);
                    const float prod = code * sc;
                    const float val = prod + bi;
                    uint16_t h = ple_f32_to_bf16_rne(val);
                    if (has_scale) {
                        h = ple_f32_to_bf16_rne(ple_bf16_to_f32(h) * weight_scale);
                    }
                    gdst[w * 8 + nib] = h;
                }
            }
        }
    }
}

} // extern "C"
"""


def _bind_loomkv_argtypes(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.fast_cpu_loomkv_plan.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_bool, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_void_p,
    ]
    lib.fast_cpu_loomkv_plan.restype = None
    lib.fast_cpu_loomkv_t16_encode.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64,
    ]
    lib.fast_cpu_loomkv_t16_encode.restype = ctypes.c_int
    lib.fast_cpu_loomkv_isa_id.argtypes = []
    lib.fast_cpu_loomkv_isa_id.restype = ctypes.c_int
    lib.fast_cpu_loomkv_max_encoded_bytes.argtypes = [ctypes.c_uint64, ctypes.c_uint32]
    lib.fast_cpu_loomkv_max_encoded_bytes.restype = ctypes.c_uint64
    lib.fast_cpu_loomkv_inspect_header.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.fast_cpu_loomkv_inspect_header.restype = ctypes.c_int
    lib.fast_cpu_loomkv_encode_u16.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint8,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_uint64,
    ]
    lib.fast_cpu_loomkv_encode_u16.restype = ctypes.c_uint64
    lib.fast_cpu_loomkv_encode_planned.argtypes = [*lib.fast_cpu_loomkv_encode_u16.argtypes, ctypes.c_void_p]
    lib.fast_cpu_loomkv_encode_planned.restype = ctypes.c_uint64
    lib.fast_cpu_loomkv_decode_u16.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_int,
    ]
    lib.fast_cpu_loomkv_decode_u16.restype = ctypes.c_int
    return lib


def _bind_ple_fast_argtypes(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.fast_cpu_ple_cache_probe.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int64),
    ]
    lib.fast_cpu_ple_cache_probe.restype = ctypes.c_int64
    lib.fast_cpu_ple_cache_insert.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
    ]
    lib.fast_cpu_ple_cache_insert.restype = None
    lib.fast_cpu_ple_q4_g32_to_bf16.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_float,
        ctypes.c_void_p,
    ]
    lib.fast_cpu_ple_q4_g32_to_bf16.restype = None
    return lib




LOOMKV_MODE_HIBYTE: int = 0
LOOMKV_MODE_EXP8: int = 1
LOOMKV_DEFAULT_CHUNK_ELEMS: int = 32768
LOOMKV_DEFAULT_HIST_STRIDE: int = 0


def get_cpu_loomkv_lib(
    cpu_backend: CpuBackendMode = "auto",
    *,
    use_neon: bool = True,
) -> tuple[str, ctypes.CDLL | None]:
    """Return `(resolved_backend, loaded_cdll_or_none)` for LoomKV bit-exact BF16 SIMD codec."""
    return get_or_compile_kernel(
        "loomkv",
        _LOOMKV_CPP_SOURCE,
        _bind_loomkv_argtypes,
        cpu_backend=cpu_backend,
        use_neon=use_neon,
    )


def get_cpu_ple_fast_lib(
    cpu_backend: CpuBackendMode = "auto",
    *,
    use_neon: bool = True,
) -> tuple[str, ctypes.CDLL | None]:
    """Return `(resolved_backend, loaded_cdll_or_none)` for 0.0 ULP PLE 4-way cache + Q4_g32 dequant."""
    return get_or_compile_kernel(
        "ple_fast",
        _PLE_FAST_CPP_SOURCE,
        _bind_ple_fast_argtypes,
        cpu_backend=cpu_backend,
        use_neon=use_neon,
    )


def ple_cache_probe_cpu(
    unique_rows: "np.ndarray",
    tags: "np.ndarray",
    age: "np.ndarray",
    payload: "np.ndarray",
    out_raw: "np.ndarray",
    *,
    cpu_backend: CpuBackendMode = "auto",
) -> tuple["np.ndarray", int] | None:
    """Native C++17 4-way set-associative PLE cache probe; returns `(miss_pos, hits)` or None."""
    import numpy as np

    _, lib = get_cpu_ple_fast_lib(cpu_backend=cpu_backend)
    if lib is None:
        return None
    n = int(unique_rows.size)
    sets = int(tags.shape[0])
    stride = int(payload.shape[2])
    rows_c = np.ascontiguousarray(unique_rows, dtype=np.int64)
    if (
        not tags.flags.c_contiguous
        or not age.flags.c_contiguous
        or not payload.flags.c_contiguous
        or not out_raw.flags.c_contiguous
    ):
        return None
    miss_pos = np.empty((n,), dtype=np.int64)
    hits_c = ctypes.c_int64(0)
    n_miss = int(
        lib.fast_cpu_ple_cache_probe(
            rows_c.ctypes.data,
            n,
            tags.ctypes.data,
            age.ctypes.data,
            payload.ctypes.data,
            sets,
            stride,
            out_raw.ctypes.data,
            miss_pos.ctypes.data,
            ctypes.byref(hits_c),
        )
    )
    return miss_pos[:n_miss].astype(np.intp, copy=False), int(hits_c.value)


def ple_cache_insert_cpu(
    row_ids: "np.ndarray",
    raw_rows: "np.ndarray",
    tags: "np.ndarray",
    age: "np.ndarray",
    payload: "np.ndarray",
    *,
    cpu_backend: CpuBackendMode = "auto",
) -> tuple[int, int] | None:
    """Native C++17 4-way set-associative PLE cache insert; returns `(inserts, evictions)` or None."""
    import numpy as np

    _, lib = get_cpu_ple_fast_lib(cpu_backend=cpu_backend)
    if lib is None:
        return None
    n = int(row_ids.size)
    sets = int(tags.shape[0])
    stride = int(payload.shape[2])
    rows_c = np.ascontiguousarray(row_ids, dtype=np.int64)
    raw_c = np.ascontiguousarray(raw_rows, dtype=np.uint8)
    if (
        not tags.flags.c_contiguous
        or not age.flags.c_contiguous
        or not payload.flags.c_contiguous
    ):
        return None
    ins_c = ctypes.c_int64(0)
    ev_c = ctypes.c_int64(0)
    lib.fast_cpu_ple_cache_insert(
        rows_c.ctypes.data,
        raw_c.ctypes.data,
        n,
        tags.ctypes.data,
        age.ctypes.data,
        payload.ctypes.data,
        sets,
        stride,
        ctypes.byref(ins_c),
        ctypes.byref(ev_c),
    )
    return int(ins_c.value), int(ev_c.value)


def ple_q4_g32_to_bf16_cpu(
    raw: "np.ndarray",
    *,
    row_width: int,
    weight_scale: float | None = None,
    cpu_backend: CpuBackendMode = "auto",
) -> "np.ndarray | None":
    """Native C++17 0.0-ULP Q4_g32 packed-row -> BF16 uint16 dequantizer."""
    import numpy as np

    _, lib = get_cpu_ple_fast_lib(cpu_backend=cpu_backend)
    if lib is None or row_width <= 0 or (row_width % 32) != 0:
        return None
    raw_c = np.ascontiguousarray(raw, dtype=np.uint8)
    n_rows = int(raw_c.shape[0])
    out = np.empty((n_rows, int(row_width)), dtype=np.uint16)
    has_scale = 1 if weight_scale is not None else 0
    scale_f = float(weight_scale) if weight_scale is not None else 1.0
    lib.fast_cpu_ple_q4_g32_to_bf16(
        raw_c.ctypes.data,
        n_rows,
        int(row_width),
        has_scale,
        scale_f,
        out.ctypes.data,
    )
    return out


def loomkv_available(
    *,
    cpu_backend: CpuBackendMode = "auto",
    use_neon: bool = True,
) -> bool:
    """Return True iff the native C++17 LoomKV BF16 codec library is available for `cpu_backend`."""
    _, lib = get_cpu_loomkv_lib(cpu_backend=cpu_backend, use_neon=use_neon)
    return lib is not None


def _loomkv_plan(
    lib: ctypes.CDLL, words: np.ndarray, cached: bytes | None, ce: int, chunk_luts: np.ndarray | None,
) -> tuple[bytes, int, int]:
    """Return an exact ranked codebook and the two escape counts for one blob."""
    if cached is not None and len(cached) != 16:
        raise ValueError("LoomKV codebook must contain 16 bytes")
    lut = (ctypes.c_ubyte * 16).from_buffer_copy(cached or bytes(16))
    misses = (ctypes.c_uint32 * 2)()
    lib.fast_cpu_loomkv_plan(
        words.ctypes.data, words.size, lut, cached is not None, misses, ce,
        chunk_luts.ctypes.data if chunk_luts is not None else None,
    )
    return bytes(lut), misses[0], misses[1]


def loomkv_bf16_encode_u16(
    src_u16: "np.ndarray | memoryview | bytes | bytearray",
    *,
    mode: int = LOOMKV_MODE_EXP8,
    codec: str = "loomkv_exp8_v1",
    codebook: bytearray | None = None,
    chunk_elems: int = LOOMKV_DEFAULT_CHUNK_ELEMS,
    hist_stride: int = LOOMKV_DEFAULT_HIST_STRIDE,
    max_threads: int = 0,
    cpu_backend: CpuBackendMode = "auto",
    use_neon: bool = True,
) -> "np.ndarray":
    """Encode BF16 words losslessly. Default to v1 for existing callers.

    ``auto`` compares exact exponent escape counts. ``loomkv_t16_v2`` pins
    the fast dense decoder even when the Top-7 representation would be smaller.
    An optional mutable codebook receives the validated dictionary for reuse.
    Every v2 blob carries its own dictionary, so reads never depend on the cache.
    """
    import numpy as np

    if int(mode) not in (LOOMKV_MODE_HIBYTE, LOOMKV_MODE_EXP8):
        raise ValueError(f"Unsupported LoomKV mode {mode!r}; expected 0 (hibyte) or 1 (exp8_rot1)")
    ce = int(chunk_elems)
    if ce < 0 or ce > 0xFFFFFFFF:
        raise ValueError(f"chunk_elems out of uint32 range: {chunk_elems}")
    hs = int(hist_stride)
    if hs < 0 or hs > 0xFFFFFFFF:
        raise ValueError(f"hist_stride out of uint32 range: {hist_stride}")

    if isinstance(src_u16, np.ndarray):
        if src_u16.dtype == np.uint16:
            arr_u16 = np.ascontiguousarray(src_u16.reshape(-1), dtype=np.uint16)
        elif src_u16.dtype == np.uint8:
            arr_u8 = np.ascontiguousarray(src_u16.reshape(-1), dtype=np.uint8)
            if (int(arr_u8.size) % 2) != 0:
                raise ValueError(f"BF16 byte buffer must have even length, got {arr_u8.size}")
            arr_u16 = arr_u8.view(np.uint16)
        else:
            raise ValueError(f"loomkv_bf16_encode_u16 expects uint16 or uint8 ndarray, got {src_u16.dtype}")
    else:
        raw_u8 = np.frombuffer(src_u16, dtype=np.uint8)
        if (int(raw_u8.size) % 2) != 0:
            raise ValueError(f"BF16 byte buffer must have even length, got {raw_u8.size}")
        arr_u16 = raw_u8.view(np.uint16)

    _, lib = get_cpu_loomkv_lib(cpu_backend=cpu_backend, use_neon=use_neon)
    if lib is None:
        raise RuntimeError("Native C++17 LoomKV codec is unavailable for the requested cpu_backend")

    n_elems = int(arr_u16.size)
    chunk_luts = None
    if codec != "loomkv_exp8_v1":
        if codec not in ("auto", "loomkv_t16_v2") or mode != LOOMKV_MODE_EXP8:
            raise ValueError(f"Unsupported LoomKV codec/mode: {codec!r}/{mode}")
        ce = ce or LOOMKV_DEFAULT_CHUNK_ELEMS
        chunks, tail = divmod(n_elems, ce)
        count = chunks + bool(tail)
        if n_elems > 0x7FFFFFFF or ce > 65536 or count > 1 << 24:
            raise ValueError("LoomKV v2 requires at most 65536 elements per chunk and 2^24 chunks")
        if codec == "auto":
            chunk_luts = np.empty((count, 7), dtype=np.uint8)
        lut, esc7, esc16 = _loomkv_plan(lib, arr_u16, bytes(codebook) if codebook else None, ce, chunk_luts)
        if codebook is not None:
            codebook[:] = lut
        # Compare integer counts, not rounded probabilities. Ties stay v1.
        if codec == "loomkv_t16_v2" or 8 * (esc7 - 3 * esc16) > n_elems:
            nibbles = chunks * ((ce + 1) // 2) + (tail + 1) // 2
            size = 40 + 4 * max(0, count - 1) + n_elems + nibbles + 3 * esc16
            dst = np.empty(size, dtype=np.uint8)
            rc = lib.fast_cpu_loomkv_t16_encode(arr_u16.ctypes.data, n_elems, ce, lut, dst.ctypes.data, size)
            if rc:
                raise ValueError(f"LoomKV v2 encode failed (rc={rc})")
            return dst
    max_cap = int(lib.fast_cpu_loomkv_max_encoded_bytes(n_elems, ce))
    if max_cap <= 0:
        raise ValueError(f"LoomKV container limit exceeded for n_elems={n_elems}, chunk_elems={ce}")

    dst = np.empty((max_cap,), dtype=np.uint8)
    src_ptr = int(arr_u16.ctypes.data) if n_elems > 0 else 0
    written = int(
        lib.fast_cpu_loomkv_encode_planned(
            src_ptr,
            n_elems,
            int(mode),
            ce,
            hs,
            int(max_threads),
            int(dst.ctypes.data),
            max_cap,
            chunk_luts.ctypes.data if chunk_luts is not None else None,
        )
    )
    if written <= 0 or written > max_cap:
        raise RuntimeError(f"LoomKV encode failed (written={written}, max_cap={max_cap})")
    return dst[:written].copy()


def loomkv_bf16_decode_u16(
    encoded_u8: "np.ndarray | memoryview | bytes | bytearray",
    *,
    expected_elems: int | None = None,
    out: "np.ndarray | None" = None,
    max_threads: int = 0,
    cpu_backend: CpuBackendMode = "auto",
    use_neon: bool = True,
) -> "np.ndarray":
    """Decode a bit-exact `0.0 ULP` LoomKV `uint8` container into a contiguous 1D `uint16` BF16 array."""
    import numpy as np

    if isinstance(encoded_u8, np.ndarray):
        src_u8 = np.ascontiguousarray(encoded_u8.reshape(-1), dtype=np.uint8)
    else:
        src_u8 = np.frombuffer(encoded_u8, dtype=np.uint8)

    _, lib = get_cpu_loomkv_lib(cpu_backend=cpu_backend, use_neon=use_neon)
    if lib is None:
        raise RuntimeError("Native C++17 LoomKV codec is unavailable for the requested cpu_backend")

    src_bytes = int(src_u8.size)
    src_ptr = int(src_u8.ctypes.data) if src_bytes > 0 else 0

    if expected_elems is None:
        tot = ctypes.c_uint32(0)
        mod = ctypes.c_uint8(0)
        ce = ctypes.c_uint32(0)
        hrc = int(
            lib.fast_cpu_loomkv_inspect_header(
                src_ptr,
                src_bytes,
                ctypes.byref(tot),
                ctypes.byref(mod),
                ctypes.byref(ce),
            )
        )
        if hrc != 0:
            raise ValueError(f"Invalid LoomKV container header (rc={hrc})")
        n_elems = int(tot.value)
    else:
        n_elems = int(expected_elems)
        if n_elems < 0:
            raise ValueError(f"expected_elems must be non-negative, got {expected_elems}")

    if n_elems > src_bytes or n_elems > 0x7FFFFFFF:
        raise ValueError("Invalid LoomKV decoded size")
    if out is not None:
        if not isinstance(out, np.ndarray) or not out.flags.c_contiguous or not out.flags.writeable:
            raise ValueError("out must be a writeable C-contiguous numpy.ndarray")
        if out.dtype == np.uint16:
            if int(out.size) != n_elems:
                raise ValueError(f"out uint16 size {out.size} != expected {n_elems}")
            dst_u16 = out if out.ndim == 1 else out.reshape(-1)
        elif out.dtype == np.uint8:
            if int(out.size) != n_elems * 2:
                raise ValueError(f"out uint8 size {out.size} != expected {n_elems * 2}")
            dst_u16 = out.reshape(-1).view(np.uint16)
        else:
            raise ValueError(f"out must have dtype uint16 or uint8, got {out.dtype}")
    else:
        dst_u16 = np.empty((n_elems,), dtype=np.uint16)

    if out is not None and np.shares_memory(src_u8, dst_u16):
        raise ValueError("LoomKV input and output may not overlap")
    dst_ptr = int(dst_u16.ctypes.data) if n_elems > 0 else 0
    rc = int(
        lib.fast_cpu_loomkv_decode_u16(
            src_ptr,
            src_bytes,
            dst_ptr,
            n_elems,
            int(max_threads),
        )
    )
    if rc != 0:
        raise ValueError(f"LoomKV decode failed (rc={rc})")
    return dst_u16


__all__ = [
    "LOOMKV_DEFAULT_CHUNK_ELEMS",
    "LOOMKV_DEFAULT_HIST_STRIDE",
    "LOOMKV_MODE_EXP8",
    "LOOMKV_MODE_HIBYTE",
    "get_cpu_loomkv_lib",
    "get_cpu_ple_fast_lib",
    "loomkv_available",
    "loomkv_bf16_decode_u16",
    "loomkv_bf16_encode_u16",
    "ple_cache_insert_cpu",
    "ple_cache_probe_cpu",
    "ple_q4_g32_to_bf16_cpu",
]
