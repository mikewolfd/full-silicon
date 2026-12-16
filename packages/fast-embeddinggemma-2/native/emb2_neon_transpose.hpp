#pragma once
#include <arm_neon.h>
#include <cstddef>
#include <cstdint>

#include "fast_shared_apple.hpp"

namespace emb2 {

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
    uint16_t* dst,
    size_t dst_stride
) {
    fast_shared::transpose_u16_8x8_store(r0, r1, r2, r3, r4, r5, r6, r7, dst, dst_stride);
}

// Untile CoreML NCHW [1, 512, 1, S] output into row-major [S, 512] FP16 buffer.
inline void transpose_512xS_to_Sx512_u16(const uint16_t* src, uint16_t* dst, int S) {
    if (S <= 0 || !src || !dst) return;
    const size_t s_stride = static_cast<size_t>(S);
    int l = 0;
    for (; l + 8 <= S; l += 8) {
        for (int d = 0; d < 512; d += 8) {
            const uint16_t* sp = src + static_cast<size_t>(d) * s_stride + l;
            fast_shared::transpose_u16_8x8_store(
                vld1q_u16(sp + 0 * s_stride),
                vld1q_u16(sp + 1 * s_stride),
                vld1q_u16(sp + 2 * s_stride),
                vld1q_u16(sp + 3 * s_stride),
                vld1q_u16(sp + 4 * s_stride),
                vld1q_u16(sp + 5 * s_stride),
                vld1q_u16(sp + 6 * s_stride),
                vld1q_u16(sp + 7 * s_stride),
                dst + static_cast<size_t>(l) * 512 + d,
                512
            );
        }
    }
    for (; l < S; ++l) {
        uint16_t* dp = dst + static_cast<size_t>(l) * 512;
        for (int d = 0; d < 512; ++d) {
            dp[d] = src[static_cast<size_t>(d) * s_stride + l];
        }
    }
}

}  // namespace emb2
