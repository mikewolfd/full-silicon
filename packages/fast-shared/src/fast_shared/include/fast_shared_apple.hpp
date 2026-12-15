#pragma once

#include <Accelerate/Accelerate.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#ifdef __OBJC__
#import <CoreML/CoreML.h>
#endif

namespace fast_shared {

enum class ComputeMode : int {
    kCpuAndNeuralEngine = 0,
    kCpuOnly = 1,
    kAll = 2,
};

inline double now_sec() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

inline void l2_normalize_f32(const float* src, float* dst, int dim) {
    float n2 = 0.0f;
    vDSP_svesq(src, 1, &n2, static_cast<vDSP_Length>(dim));
    float inv = 1.0f / std::sqrt(std::max(n2, 1e-24f));
    vDSP_vsmul(src, 1, &inv, dst, 1, static_cast<vDSP_Length>(dim));
}

#if defined(__aarch64__)
// Transpose an 8x8 tile of 16-bit elements into 8 strided rows at `dst`.
inline void transpose_u16_8x8_store(
    uint16x8_t r0,
    uint16x8_t r1,
    uint16x8_t r2,
    uint16x8_t r3,
    uint16x8_t r4,
    uint16x8_t r5,
    uint16x8_t r6,
    uint16x8_t r7,
    uint16_t* __restrict__ dst,
    size_t dst_stride
) {
    const uint16x8x2_t a0 = vtrnq_u16(r0, r1);
    const uint16x8x2_t a1 = vtrnq_u16(r2, r3);
    const uint16x8x2_t a2 = vtrnq_u16(r4, r5);
    const uint16x8x2_t a3 = vtrnq_u16(r6, r7);

    const uint32x4x2_t b0 = vtrnq_u32(vreinterpretq_u32_u16(a0.val[0]), vreinterpretq_u32_u16(a1.val[0]));
    const uint32x4x2_t b1 = vtrnq_u32(vreinterpretq_u32_u16(a0.val[1]), vreinterpretq_u32_u16(a1.val[1]));
    const uint32x4x2_t b2 = vtrnq_u32(vreinterpretq_u32_u16(a2.val[0]), vreinterpretq_u32_u16(a3.val[0]));
    const uint32x4x2_t b3 = vtrnq_u32(vreinterpretq_u32_u16(a2.val[1]), vreinterpretq_u32_u16(a3.val[1]));

    const uint64x2_t col0 = vtrn1q_u64(vreinterpretq_u64_u32(b0.val[0]), vreinterpretq_u64_u32(b2.val[0]));
    const uint64x2_t col4 = vtrn2q_u64(vreinterpretq_u64_u32(b0.val[0]), vreinterpretq_u64_u32(b2.val[0]));
    const uint64x2_t col1 = vtrn1q_u64(vreinterpretq_u64_u32(b1.val[0]), vreinterpretq_u64_u32(b3.val[0]));
    const uint64x2_t col5 = vtrn2q_u64(vreinterpretq_u64_u32(b1.val[0]), vreinterpretq_u64_u32(b3.val[0]));
    const uint64x2_t col2 = vtrn1q_u64(vreinterpretq_u64_u32(b0.val[1]), vreinterpretq_u64_u32(b2.val[1]));
    const uint64x2_t col6 = vtrn2q_u64(vreinterpretq_u64_u32(b0.val[1]), vreinterpretq_u64_u32(b2.val[1]));
    const uint64x2_t col3 = vtrn1q_u64(vreinterpretq_u64_u32(b1.val[1]), vreinterpretq_u64_u32(b3.val[1]));
    const uint64x2_t col7 = vtrn2q_u64(vreinterpretq_u64_u32(b1.val[1]), vreinterpretq_u64_u32(b3.val[1]));

    vst1q_u16(dst + 0 * dst_stride, vreinterpretq_u16_u64(col0));
    vst1q_u16(dst + 1 * dst_stride, vreinterpretq_u16_u64(col1));
    vst1q_u16(dst + 2 * dst_stride, vreinterpretq_u16_u64(col2));
    vst1q_u16(dst + 3 * dst_stride, vreinterpretq_u16_u64(col3));
    vst1q_u16(dst + 4 * dst_stride, vreinterpretq_u16_u64(col4));
    vst1q_u16(dst + 5 * dst_stride, vreinterpretq_u16_u64(col5));
    vst1q_u16(dst + 6 * dst_stride, vreinterpretq_u16_u64(col6));
    vst1q_u16(dst + 7 * dst_stride, vreinterpretq_u16_u64(col7));
}
#endif

// Transpose an 8-row strip `src[8, cols]` (row stride `src_stride`) into `dst[cols, 8]`
// (row stride `dst_stride`). Ideal for <= 6 KiB L1-resident streaming tiles.
inline void transpose_u16_8rows(
    const uint16_t* __restrict__ src,
    size_t src_stride,
    int cols,
    uint16_t* __restrict__ dst,
    size_t dst_stride
) {
    if (!src || !dst || cols <= 0) return;
    int c = 0;
#if defined(__aarch64__)
    const uint16_t* s0 = src + 0 * src_stride;
    const uint16_t* s1 = src + 1 * src_stride;
    const uint16_t* s2 = src + 2 * src_stride;
    const uint16_t* s3 = src + 3 * src_stride;
    const uint16_t* s4 = src + 4 * src_stride;
    const uint16_t* s5 = src + 5 * src_stride;
    const uint16_t* s6 = src + 6 * src_stride;
    const uint16_t* s7 = src + 7 * src_stride;
    for (; c + 8 <= cols; c += 8) {
        transpose_u16_8x8_store(
            vld1q_u16(s0 + c),
            vld1q_u16(s1 + c),
            vld1q_u16(s2 + c),
            vld1q_u16(s3 + c),
            vld1q_u16(s4 + c),
            vld1q_u16(s5 + c),
            vld1q_u16(s6 + c),
            vld1q_u16(s7 + c),
            dst + static_cast<size_t>(c) * dst_stride,
            dst_stride
        );
    }
#endif
    for (; c < cols; ++c) {
        uint16_t* dc = dst + static_cast<size_t>(c) * dst_stride;
        for (int r = 0; r < 8; ++r) {
            dc[r] = src[static_cast<size_t>(r) * src_stride + static_cast<size_t>(c)];
        }
    }
}

// Transpose `[rows, cols]` (`src`, row stride `src_stride`) into `[cols, rows]` (`dst`, row stride `dst_stride`).
inline void transpose_u16_2d(
    const uint16_t* __restrict__ src,
    size_t src_stride,
    uint16_t* __restrict__ dst,
    size_t dst_stride,
    int rows,
    int cols
) {
    if (!src || !dst || rows <= 0 || cols <= 0) return;
    int r = 0;
#if defined(__aarch64__)
    for (; r + 8 <= rows; r += 8) {
        transpose_u16_8rows(
            src + static_cast<size_t>(r) * src_stride,
            src_stride,
            cols,
            dst + static_cast<size_t>(r),
            dst_stride
        );
    }
#endif
    for (; r < rows; ++r) {
        const uint16_t* sr = src + static_cast<size_t>(r) * src_stride;
        for (int c = 0; c < cols; ++c) {
            dst[static_cast<size_t>(c) * dst_stride + static_cast<size_t>(r)] = sr[c];
        }
    }
}

// Vectorized IEEE 754 binary16 -> float32 conversion (0 ULP bit-exact).
inline void cvt_f16_to_f32(const uint16_t* __restrict__ src, float* __restrict__ dst, int count) {
    if (!src || !dst || count <= 0) return;
    int i = 0;
#if defined(__aarch64__)
    for (; i + 8 <= count; i += 8) {
        const float16x8_t h8 = vreinterpretq_f16_u16(vld1q_u16(src + i));
        vst1q_f32(dst + i, vcvt_f32_f16(vget_low_f16(h8)));
        vst1q_f32(dst + i + 4, vcvt_f32_f16(vget_high_f16(h8)));
    }
    for (; i + 4 <= count; i += 4) {
        const float16x4_t h4 = vreinterpret_f16_u16(vld1_u16(src + i));
        vst1q_f32(dst + i, vcvt_f32_f16(h4));
    }
#endif
    for (; i < count; ++i) {
        _Float16 h;
        std::memcpy(&h, src + i, sizeof(h));
        dst[i] = static_cast<float>(h);
    }
}

#ifdef __OBJC__
inline MLComputeUnits resolve_compute_units(ComputeMode mode) {
    switch (mode) {
        case ComputeMode::kCpuOnly:
            return MLComputeUnitsCPUOnly;
        case ComputeMode::kCpuAndNeuralEngine:
            return MLComputeUnitsCPUAndNeuralEngine;
        case ComputeMode::kAll:
        default:
            return MLComputeUnitsAll;
    }
}
#endif

}  // namespace fast_shared
