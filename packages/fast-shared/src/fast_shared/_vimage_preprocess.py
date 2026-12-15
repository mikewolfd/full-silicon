"""Shared native macOS Accelerate `vImage` / `CVPixelBuffer` preprocessing layer (zero MLX, clean PIL fallback).

Provides a single lazily compiled Objective-C++ shared library on Darwin (`arm64`/`x86_64`) powering:
- `fs-u5ae`: Keys-bicubic (`a = -0.5`) & HQ Lanczos RGB resize -> Planar-F32 CHW (fused affine norm),
  RGB888 uint8 resize, and direct Qwen3-VL patchification.
  Uses unified bottom-edge alignment (`srcOffsetToROI_Y = 0, yTranslate = (sh - th) * sy + 1/128`) valid for
  both upscaling and downscaling (`56.0-70.6 dB` PSNR vs Pillow BICUBIC).
- `fs-yc0j`: Exact Pillow-compatible Rec.601 `RGB -> Gray` (`0` LSB diff), strided NEON ink-bbox scan
  (`0` px drift), full 3-channel dynamic-LUT faded archival equalization + gamma-1.12, `vImageRotate`
  HQ deskew (`+rad` CCW matching `PIL.Image.rotate`), and IOSurface-backed 64-byte-aligned `32BGRA`
  `CVPixelBuffer` (`sRGB` color space) recognition via `VNImageRequestHandler.initWithCVPixelBuffer:options:`.

On non-Darwin platforms (Linux x86_64/ARM64) or when `FAST_SILICON_DISABLE_VIMAGE=1` is set, every entry
point cleanly returns `None` / `False` so callers fall back to Pillow/NumPy with zero errors.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import threading
import uuid
from typing import Any, Sequence

try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - non-POSIX platforms
    _fcntl = None

import numpy as np

_VIMAGE_OBJCPP_SRC = r"""
#import <Accelerate/Accelerate.h>
#import <CoreGraphics/CoreGraphics.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <Vision/Vision.h>
#import <dispatch/dispatch.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

struct AlignedFilterBuf {
    void* ptr = nullptr;
    ~AlignedFilterBuf() { if (ptr) std::free(ptr); }
    bool alloc(size_t bytes) {
        if (ptr) { std::free(ptr); ptr = nullptr; }
        const size_t sz = (bytes == 0u) ? 64u : ((bytes + 63u) & ~63u);
        return posix_memalign(&ptr, 64u, sz) == 0 && ptr != nullptr;
    }
};

static int effective_stripe_threads(int h) {
    if (h < 256) return 1;
    const char* env = std::getenv("VECLIB_MAXIMUM_THREADS");
    if (!env || env[0] == '\0') env = std::getenv("OMP_NUM_THREADS");
    if (env && env[0] != '\0') {
        int v = std::atoi(env);
        if (v >= 1) return std::min(v, 4);
    }
    return 4;
}

// Keys cubic resampling kernel (a = -0.5), matching Pillow Resampling.BICUBIC.
static void keys_bicubic_kernel(const float* arg, float* out, unsigned long count, void* /*userData*/) {
    float sum = 0.0f;
    for (unsigned long i = 0; i < count; ++i) {
        const float x = fabsf(arg[i]);
        float w = 0.0f;
        if (x < 1.0f) {
            w = ((1.5f * x - 2.5f) * x) * x + 1.0f;
        } else if (x < 2.0f) {
            w = ((-0.5f * x + 2.5f) * x - 4.0f) * x + 2.0f;
        }
        out[i] = w;
        sum += w;
    }
    if (sum != 0.0f) {
        const float inv = 1.0f / sum;
        for (unsigned long i = 0; i < count; ++i) {
            out[i] *= inv;
        }
    }
}

// Triangle (tent) resampling kernel (support = 1.0), matching Pillow Resampling.BILINEAR
// anti-aliased widened downsampling (avoids Moire aliasing of un-antialiased 2x2 scale).
static void triangle_bilinear_kernel(const float* arg, float* out, unsigned long count, void* /*userData*/) {
    float sum = 0.0f;
    for (unsigned long i = 0; i < count; ++i) {
        const float x = fabsf(arg[i]);
        const float w = (x < 1.0f) ? (1.0f - x) : 0.0f;
        out[i] = w;
        sum += w;
    }
    if (sum != 0.0f) {
        const float inv = 1.0f / sum;
        for (unsigned long i = 0; i < count; ++i) {
            out[i] *= inv;
        }
    }
}

static int resize_planar8_channel(
    const vImage_Buffer& src,
    vImage_Buffer& dst,
    vImage_Buffer& mid,
    ResamplingFilter filt_x,
    ResamplingFilter filt_y,
    float y_trans,
    int sw,
    int sh,
    int tw,
    int th,
    int mode
) {
    if (sw == tw && sh == th) {
        if (src.rowBytes == dst.rowBytes) {
            std::memcpy(dst.data, src.data, (size_t)sh * src.rowBytes);
        } else {
            for (int y = 0; y < sh; ++y) {
                std::memcpy((uint8_t*)dst.data + (size_t)y * dst.rowBytes,
                            (const uint8_t*)src.data + (size_t)y * src.rowBytes,
                            (size_t)sw);
            }
        }
        return 0;
    }
    if (mode == 1) {
        vImage_Error err = vImageScale_Planar8(&src, &dst, nullptr, kvImageHighQualityResampling);
        return (err == kvImageNoError) ? 0 : (int)err;
    }
    if (sw != tw && sh != th) {
        vImage_Error e1 = vImageHorizontalShear_Planar8(
            &src, &mid, 0, 0, 0.0f, 0.0f, filt_x, 255, kvImageEdgeExtend);
        if (e1 != kvImageNoError) return (int)e1;
        vImage_Error e2 = vImageVerticalShear_Planar8(
            &mid, &dst, 0, 0, y_trans, 0.0f, filt_y, 255, kvImageEdgeExtend);
        return (e2 == kvImageNoError) ? 0 : (int)e2;
    }
    if (sw != tw) {
        vImage_Error e1 = vImageHorizontalShear_Planar8(
            &src, &dst, 0, 0, 0.0f, 0.0f, filt_x, 255, kvImageEdgeExtend);
        return (e1 == kvImageNoError) ? 0 : (int)e1;
    }
    vImage_Error e2 = vImageVerticalShear_Planar8(
        &src, &dst, 0, 0, y_trans, 0.0f, filt_y, 255, kvImageEdgeExtend);
    return (e2 == kvImageNoError) ? 0 : (int)e2;
}

static int resize_rgb_planar_core(
    const uint8_t* src_rgb,
    int sw,
    int sh,
    int tw,
    int th,
    int mode,
    std::vector<uint8_t>& dR,
    std::vector<uint8_t>& dG,
    std::vector<uint8_t>& dB
) {
    if (!src_rgb || sw <= 0 || sh <= 0 || tw <= 0 || th <= 0) return -1;
    const size_t s_px = (size_t)sw * (size_t)sh;
    const size_t d_px = (size_t)tw * (size_t)th;
    dR.resize(d_px);
    dG.resize(d_px);
    dB.resize(d_px);

    vImage_Buffer v_rgb = {
        const_cast<uint8_t*>(src_rgb),
        (vImagePixelCount)sh,
        (vImagePixelCount)sw,
        (size_t)sw * 3u
    };

    if (sw == tw && sh == th) {
        vImage_Buffer vdR = { dR.data(), (vImagePixelCount)th, (vImagePixelCount)tw, (size_t)tw };
        vImage_Buffer vdG = { dG.data(), (vImagePixelCount)th, (vImagePixelCount)tw, (size_t)tw };
        vImage_Buffer vdB = { dB.data(), (vImagePixelCount)th, (vImagePixelCount)tw, (size_t)tw };
        vImage_Error e = vImageConvert_RGB888toPlanar8(&v_rgb, &vdR, &vdG, &vdB, kvImageNoFlags);
        return (e == kvImageNoError) ? 0 : (int)e;
    }

    std::vector<uint8_t> sR(s_px), sG(s_px), sB(s_px);
    vImage_Buffer vsR = { sR.data(), (vImagePixelCount)sh, (vImagePixelCount)sw, (size_t)sw };
    vImage_Buffer vsG = { sG.data(), (vImagePixelCount)sh, (vImagePixelCount)sw, (size_t)sw };
    vImage_Buffer vsB = { sB.data(), (vImagePixelCount)sh, (vImagePixelCount)sw, (size_t)sw };
    vImage_Error ce = vImageConvert_RGB888toPlanar8(&v_rgb, &vsR, &vsG, &vsB, kvImageNoFlags);
    if (ce != kvImageNoError) return (int)ce;

    vImage_Buffer vdR = { dR.data(), (vImagePixelCount)th, (vImagePixelCount)tw, (size_t)tw };
    vImage_Buffer vdG = { dG.data(), (vImagePixelCount)th, (vImagePixelCount)tw, (size_t)tw };
    vImage_Buffer vdB = { dB.data(), (vImagePixelCount)th, (vImagePixelCount)tw, (size_t)tw };

    std::vector<uint8_t> mid_buf;
    vImage_Buffer v_mid = { nullptr, 0, 0, 0 };
    AlignedFilterBuf fbuf_x, fbuf_y;
    ResamplingFilter filt_x = nullptr;
    ResamplingFilter filt_y = nullptr;
    float y_trans = 0.0f;

    if (mode == 0) {
        const float sx = (float)tw / (float)sw;
        const float sy = (float)th / (float)sh;
        const float kw = 2.0f;
        if (sw != tw) {
            const size_t fsz_x = vImageGetResamplingFilterSize(sx, keys_bicubic_kernel, kw, kvImageNoFlags);
            if (fsz_x == 0 || !fbuf_x.alloc(fsz_x)) return -2;
            filt_x = (ResamplingFilter)fbuf_x.ptr;
            vImage_Error fx = vImageNewResamplingFilterForFunctionUsingBuffer(
                filt_x, sx, keys_bicubic_kernel, kw, nullptr, kvImageNoFlags);
            if (fx != kvImageNoError) return (int)fx;
        }
        if (sh != th) {
            const size_t fsz_y = vImageGetResamplingFilterSize(sy, keys_bicubic_kernel, kw, kvImageNoFlags);
            if (fsz_y == 0 || !fbuf_y.alloc(fsz_y)) return -3;
            filt_y = (ResamplingFilter)fbuf_y.ptr;
            vImage_Error fy = vImageNewResamplingFilterForFunctionUsingBuffer(
                filt_y, sy, keys_bicubic_kernel, kw, nullptr, kvImageNoFlags);
            if (fy != kvImageNoError) return (int)fy;
            // Unified bottom-edge alignment valid for BOTH upscaling and downscaling, plus
            // +1/128 px half-bin centering matching Pillow's rounded phase lookup (vs vImage's
            // 64-bin bottom-up floor truncation, lifting PSNR +1.4..+4.3 dB across all shapes).
            y_trans = (float)((double)(sh - th) * ((double)th / (double)sh) + (1.0 / 128.0));
        }
        if (sw != tw && sh != th) {
            mid_buf.resize((size_t)sh * (size_t)tw);
            v_mid = { mid_buf.data(), (vImagePixelCount)sh, (vImagePixelCount)tw, (size_t)tw };
        }
    }

    int rc = resize_planar8_channel(vsR, vdR, v_mid, filt_x, filt_y, y_trans, sw, sh, tw, th, mode);
    if (rc != 0) return rc;
    rc = resize_planar8_channel(vsG, vdG, v_mid, filt_x, filt_y, y_trans, sw, sh, tw, th, mode);
    if (rc != 0) return rc;
    rc = resize_planar8_channel(vsB, vdB, v_mid, filt_x, filt_y, y_trans, sw, sh, tw, th, mode);
    return rc;
}

static inline uint8_t rec601_u8_scalar(uint8_t r, uint8_t g, uint8_t b) {
    // Exact Pillow Image.convert("L") integer Rec.601 luma (0 LSB diff).
    return (uint8_t)((19595u * (uint32_t)r + 38470u * (uint32_t)g + 7471u * (uint32_t)b + 32768u) >> 16);
}

static void rgb888_to_gray_rec601_slice(const uint8_t* src_rgb, size_t n, uint8_t* dst_gray) {
    size_t i = 0;
#if defined(__aarch64__)
    const uint16x8_t wr = vdupq_n_u16(19595u);
    const uint16x8_t wg = vdupq_n_u16(38470u);
    const uint16x8_t wb = vdupq_n_u16(7471u);
    const uint32x4_t half = vdupq_n_u32(32768u);
    for (; i + 16 <= n; i += 16) {
        const uint8x16x3_t rgb = vld3q_u8(src_rgb + i * 3u);
        const uint16x8_t r_lo = vmovl_u8(vget_low_u8(rgb.val[0]));
        const uint16x8_t g_lo = vmovl_u8(vget_low_u8(rgb.val[1]));
        const uint16x8_t b_lo = vmovl_u8(vget_low_u8(rgb.val[2]));
        const uint16x8_t r_hi = vmovl_u8(vget_high_u8(rgb.val[0]));
        const uint16x8_t g_hi = vmovl_u8(vget_high_u8(rgb.val[1]));
        const uint16x8_t b_hi = vmovl_u8(vget_high_u8(rgb.val[2]));

        uint32x4_t a0 = vmlal_u16(half, vget_low_u16(r_lo), vget_low_u16(wr));
        a0 = vmlal_u16(a0, vget_low_u16(g_lo), vget_low_u16(wg));
        a0 = vmlal_u16(a0, vget_low_u16(b_lo), vget_low_u16(wb));

        uint32x4_t a1 = vmlal_u16(half, vget_high_u16(r_lo), vget_low_u16(wr));
        a1 = vmlal_u16(a1, vget_high_u16(g_lo), vget_low_u16(wg));
        a1 = vmlal_u16(a1, vget_high_u16(b_lo), vget_low_u16(wb));

        uint32x4_t a2 = vmlal_u16(half, vget_low_u16(r_hi), vget_low_u16(wr));
        a2 = vmlal_u16(a2, vget_low_u16(g_hi), vget_low_u16(wg));
        a2 = vmlal_u16(a2, vget_low_u16(b_hi), vget_low_u16(wb));

        uint32x4_t a3 = vmlal_u16(half, vget_high_u16(r_hi), vget_low_u16(wr));
        a3 = vmlal_u16(a3, vget_high_u16(g_hi), vget_low_u16(wg));
        a3 = vmlal_u16(a3, vget_high_u16(b_hi), vget_low_u16(wb));

        const uint16x8_t y_lo = vcombine_u16(vshrn_n_u32(a0, 16), vshrn_n_u32(a1, 16));
        const uint16x8_t y_hi = vcombine_u16(vshrn_n_u32(a2, 16), vshrn_n_u32(a3, 16));
        vst1q_u8(dst_gray + i, vcombine_u8(vmovn_u16(y_lo), vmovn_u16(y_hi)));
    }
#endif
    for (; i < n; ++i) {
        const uint8_t* p = src_rgb + i * 3u;
        dst_gray[i] = rec601_u8_scalar(p[0], p[1], p[2]);
    }
}

static void rgb888_to_gray_rec601_impl(const uint8_t* src_rgb, int w, int h, uint8_t* dst_gray) {
    const int n_thr = ((size_t)w * (size_t)h >= 262144u) ? effective_stripe_threads(h) : 1;
    if (n_thr <= 1) {
        rgb888_to_gray_rec601_slice(src_rgb, (size_t)w * (size_t)h, dst_gray);
        return;
    }
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply((size_t)n_thr, q, ^(size_t t) {
        const int y0 = (int)((size_t)h * t / (size_t)n_thr);
        const int y1 = (int)((size_t)h * (t + 1u) / (size_t)n_thr);
        const size_t off = (size_t)y0 * (size_t)w;
        const size_t cnt = (size_t)(y1 - y0) * (size_t)w;
        rgb888_to_gray_rec601_slice(src_rgb + off * 3u, cnt, dst_gray + off);
    });
}

template <typename DarkFn>
static inline bool has_dark_8nbr(int fx, int fy, int sw, int sh, DarkFn&& is_dark_full) {
    const int y0 = std::max(0, fy - 1);
    const int y1 = std::min(sh - 1, fy + 1);
    const int x0 = std::max(0, fx - 1);
    const int x1 = std::min(sw - 1, fx + 1);
    for (int ny = y0; ny <= y1; ++ny) {
        for (int nx = x0; nx <= x1; ++nx) {
            if (nx == fx && ny == fy) continue;
            if (is_dark_full(nx, ny)) return true;
        }
    }
    return false;
}

template <typename DarkFn>
static void peel_supported_ink_bbox(
    int sw,
    int sh,
    int sub_w,
    int sub_h,
    int stride,
    const std::vector<int32_t>& row_minx,
    const std::vector<int32_t>& row_maxx,
    const std::vector<int32_t>& row_cnt,
    DarkFn&& is_dark_full,
    int32_t* out_5i
) {
    auto row_has_supported = [&](int sy) -> bool {
        if (row_cnt[sy] <= 0) return false;
        const int fy = sy * stride;
        const int x_lo = row_minx[sy];
        const int x_hi = row_maxx[sy];
        for (int sx = x_lo; sx <= x_hi; ++sx) {
            const int fx = sx * stride;
            if (is_dark_full(fx, fy) && has_dark_8nbr(fx, fy, sw, sh, is_dark_full)) {
                return true;
            }
        }
        return false;
    };

    int top_sub = -1;
    for (int sy = 0; sy < sub_h; ++sy) {
        if (row_has_supported(sy)) {
            top_sub = sy;
            break;
        }
    }
    if (top_sub < 0) {
        out_5i[0] = 0;
        out_5i[1] = 0;
        out_5i[2] = -1;
        out_5i[3] = -1;
        out_5i[4] = 0;
        return;
    }

    int bot_sub = top_sub;
    for (int sy = sub_h - 1; sy > top_sub; --sy) {
        if (row_has_supported(sy)) {
            bot_sub = sy;
            break;
        }
    }

    int best_left = sub_w;
    int best_right = -1;
    int64_t raw_box_cnt = 0;
    for (int sy = top_sub; sy <= bot_sub; ++sy) {
        if (row_cnt[sy] <= 0) continue;
        raw_box_cnt += row_cnt[sy];
        const int fy = sy * stride;
        const int r_lo = row_minx[sy];
        const int r_hi = row_maxx[sy];
        if (r_lo < best_left) {
            const int lim = std::min(r_hi, best_left - 1);
            for (int sx = r_lo; sx <= lim; ++sx) {
                const int fx = sx * stride;
                if (is_dark_full(fx, fy) && has_dark_8nbr(fx, fy, sw, sh, is_dark_full)) {
                    best_left = sx;
                    break;
                }
            }
        }
        if (r_hi > best_right) {
            const int lim = std::max(r_lo, best_right + 1);
            for (int sx = r_hi; sx >= lim; --sx) {
                const int fx = sx * stride;
                if (is_dark_full(fx, fy) && has_dark_8nbr(fx, fy, sw, sh, is_dark_full)) {
                    best_right = sx;
                    break;
                }
            }
        }
    }

    if (best_left > best_right) {
        out_5i[0] = 0;
        out_5i[1] = 0;
        out_5i[2] = -1;
        out_5i[3] = -1;
        out_5i[4] = 0;
        return;
    }

    int64_t eff_cnt = raw_box_cnt;
    if (raw_box_cnt >= 16) {
        int32_t sup_hits = 0;
        for (int sy = top_sub; sy <= bot_sub && sup_hits < 16; ++sy) {
            if (row_cnt[sy] <= 0) continue;
            const int x_lo = std::max(best_left, row_minx[sy]);
            const int x_hi = std::min(best_right, row_maxx[sy]);
            const int fy = sy * stride;
            for (int sx = x_lo; sx <= x_hi; ++sx) {
                const int fx = sx * stride;
                if (is_dark_full(fx, fy) && has_dark_8nbr(fx, fy, sw, sh, is_dark_full)) {
                    if (++sup_hits >= 16) break;
                }
            }
        }
        if (sup_hits < 16) {
            eff_cnt = sup_hits;
        }
    }

    out_5i[0] = best_left;
    out_5i[1] = top_sub;
    out_5i[2] = best_right;
    out_5i[3] = bot_sub;
    out_5i[4] = (int32_t)std::min<int64_t>(eff_cnt, INT32_MAX);
}

}  // namespace

extern "C" {

int fs_vimage_resize_rgb_to_chw_f32(
    const uint8_t* src_rgb,
    int sw,
    int sh,
    float* dst_chw_f32,
    int tw,
    int th,
    float mean0,
    float mean1,
    float mean2,
    float inv_std0,
    float inv_std1,
    float inv_std2,
    int mode
) {
    try {
        if (!dst_chw_f32) return -1;
        std::vector<uint8_t> dR, dG, dB;
        int rc = resize_rgb_planar_core(src_rgb, sw, sh, tw, th, mode, dR, dG, dB);
        if (rc != 0) return rc;

        const size_t plane = (size_t)tw * (size_t)th;
        vImage_Buffer vdR = { dR.data(), (vImagePixelCount)th, (vImagePixelCount)tw, (size_t)tw };
        vImage_Buffer vdG = { dG.data(), (vImagePixelCount)th, (vImagePixelCount)tw, (size_t)tw };
        vImage_Buffer vdB = { dB.data(), (vImagePixelCount)th, (vImagePixelCount)tw, (size_t)tw };

        vImage_Buffer vfR = { dst_chw_f32 + 0 * plane, (vImagePixelCount)th, (vImagePixelCount)tw, (size_t)tw * sizeof(float) };
        vImage_Buffer vfG = { dst_chw_f32 + 1 * plane, (vImagePixelCount)th, (vImagePixelCount)tw, (size_t)tw * sizeof(float) };
        vImage_Buffer vfB = { dst_chw_f32 + 2 * plane, (vImagePixelCount)th, (vImagePixelCount)tw, (size_t)tw * sizeof(float) };

        const float min0 = -mean0 * inv_std0, max0 = (1.0f - mean0) * inv_std0;
        const float min1 = -mean1 * inv_std1, max1 = (1.0f - mean1) * inv_std1;
        const float min2 = -mean2 * inv_std2, max2 = (1.0f - mean2) * inv_std2;

        vImage_Error e0 = vImageConvert_Planar8toPlanarF(&vdR, &vfR, max0, min0, kvImageNoFlags);
        vImage_Error e1 = vImageConvert_Planar8toPlanarF(&vdG, &vfG, max1, min1, kvImageNoFlags);
        vImage_Error e2 = vImageConvert_Planar8toPlanarF(&vdB, &vfB, max2, min2, kvImageNoFlags);
        if (e0 != kvImageNoError || e1 != kvImageNoError || e2 != kvImageNoError) return -4;
        return 0;
    } catch (...) {
        return -99;
    }
}

int fs_vimage_resize_rgb_to_u8(
    const uint8_t* src_rgb,
    int sw,
    int sh,
    uint8_t* dst_rgb,
    int tw,
    int th,
    int mode
) {
    try {
        if (!dst_rgb) return -1;
        std::vector<uint8_t> dR, dG, dB;
        int rc = resize_rgb_planar_core(src_rgb, sw, sh, tw, th, mode, dR, dG, dB);
        if (rc != 0) return rc;

        vImage_Buffer vdR = { dR.data(), (vImagePixelCount)th, (vImagePixelCount)tw, (size_t)tw };
        vImage_Buffer vdG = { dG.data(), (vImagePixelCount)th, (vImagePixelCount)tw, (size_t)tw };
        vImage_Buffer vdB = { dB.data(), (vImagePixelCount)th, (vImagePixelCount)tw, (size_t)tw };
        vImage_Buffer v_dst = { dst_rgb, (vImagePixelCount)th, (vImagePixelCount)tw, (size_t)tw * 3u };
        vImage_Error e = vImageConvert_Planar8toRGB888(&vdR, &vdG, &vdB, &v_dst, kvImageNoFlags);
        return (e == kvImageNoError) ? 0 : (int)e;
    } catch (...) {
        return -99;
    }
}

int fs_vimage_resize_rgb_to_qwen_patches_f32(
    const uint8_t* src_rgb,
    int sw,
    int sh,
    float* dst_patches_f32,
    int tw,
    int th,
    int ps,
    int ms,
    int tps,
    float mean0,
    float mean1,
    float mean2,
    float inv_std0,
    float inv_std1,
    float inv_std2,
    int mode
) {
    try {
        if (!dst_patches_f32 || ps <= 0 || ms <= 0 || tps <= 0) return -1;
        if ((tw % (ps * ms)) != 0 || (th % (ps * ms)) != 0) return -2;

        const size_t plane = (size_t)tw * (size_t)th;
        std::vector<float> chw(3u * plane);
        int rc = fs_vimage_resize_rgb_to_chw_f32(
            src_rgb, sw, sh, chw.data(), tw, th,
            mean0, mean1, mean2, inv_std0, inv_std1, inv_std2, mode);
        if (rc != 0) return rc;

        const int gh_m = th / (ps * ms);
        const int gw_m = tw / (ps * ms);
        const size_t row_bytes = (size_t)ps * sizeof(float);
        float* out = dst_patches_f32;
        const float* planes[3] = { chw.data(), chw.data() + plane, chw.data() + 2u * plane };

        for (int by = 0; by < gh_m; ++by) {
            for (int bx = 0; bx < gw_m; ++bx) {
                for (int my = 0; my < ms; ++my) {
                    const size_t y0 = (size_t)(by * ms + my) * (size_t)ps;
                    for (int mx_i = 0; mx_i < ms; ++mx_i) {
                        const size_t x0 = (size_t)(bx * ms + mx_i) * (size_t)ps;
                        for (int c = 0; c < 3; ++c) {
                            const float* pbase = planes[c] + y0 * (size_t)tw + x0;
                            float* c_first = out;
                            for (int py = 0; py < ps; ++py) {
                                std::memcpy(out, pbase + (size_t)py * (size_t)tw, row_bytes);
                                out += ps;
                            }
                            const size_t patch_floats = (size_t)ps * (size_t)ps;
                            for (int t = 1; t < tps; ++t) {
                                std::memcpy(out, c_first, patch_floats * sizeof(float));
                                out += patch_floats;
                            }
                        }
                    }
                }
            }
        }
        return 0;
    } catch (...) {
        return -99;
    }
}

int fs_vimage_rgb_to_gray_rec601(
    const uint8_t* src_rgb,
    int sw,
    int sh,
    uint8_t* dst_gray
) {
    try {
        if (!src_rgb || !dst_gray || sw <= 0 || sh <= 0) return -1;
        rgb888_to_gray_rec601_impl(src_rgb, sw, sh, dst_gray);
        return 0;
    } catch (...) {
        return -99;
    }
}

int fs_vimage_rgb_to_small_gray(
    const uint8_t* src_rgb,
    int sw,
    int sh,
    uint8_t* dst_gray,
    int tw,
    int th
) {
    try {
        if (!src_rgb || !dst_gray || sw <= 0 || sh <= 0 || tw <= 0 || th <= 0) return -1;
        if (sw == tw && sh == th) {
            rgb888_to_gray_rec601_impl(src_rgb, sw, sh, dst_gray);
            return 0;
        }
        std::vector<uint8_t> gray((size_t)sw * (size_t)sh);
        rgb888_to_gray_rec601_impl(src_rgb, sw, sh, gray.data());
        vImage_Buffer b_s = { gray.data(), (vImagePixelCount)sh, (vImagePixelCount)sw, (size_t)sw };
        vImage_Buffer b_d = { dst_gray,    (vImagePixelCount)th, (vImagePixelCount)tw, (size_t)tw };

        const float sx = (float)tw / (float)sw;
        const float sy = (float)th / (float)sh;
        const float kw = 1.0f;
        AlignedFilterBuf fbuf_x, fbuf_y;
        ResamplingFilter filt_x = nullptr;
        ResamplingFilter filt_y = nullptr;
        float y_trans = 0.0f;
        if (sw != tw) {
            const size_t fsz_x = vImageGetResamplingFilterSize(sx, triangle_bilinear_kernel, kw, kvImageNoFlags);
            if (fsz_x == 0 || !fbuf_x.alloc(fsz_x)) return -2;
            filt_x = (ResamplingFilter)fbuf_x.ptr;
            vImage_Error fx = vImageNewResamplingFilterForFunctionUsingBuffer(
                filt_x, sx, triangle_bilinear_kernel, kw, nullptr, kvImageNoFlags);
            if (fx != kvImageNoError) return (int)fx;
        }
        if (sh != th) {
            const size_t fsz_y = vImageGetResamplingFilterSize(sy, triangle_bilinear_kernel, kw, kvImageNoFlags);
            if (fsz_y == 0 || !fbuf_y.alloc(fsz_y)) return -3;
            filt_y = (ResamplingFilter)fbuf_y.ptr;
            vImage_Error fy = vImageNewResamplingFilterForFunctionUsingBuffer(
                filt_y, sy, triangle_bilinear_kernel, kw, nullptr, kvImageNoFlags);
            if (fy != kvImageNoError) return (int)fy;
            y_trans = (float)((double)(sh - th) * ((double)th / (double)sh) + (1.0 / 128.0));
        }
        std::vector<uint8_t> mid_buf;
        vImage_Buffer b_mid = { nullptr, 0, 0, 0 };
        if (sw != tw && sh != th) {
            mid_buf.resize((size_t)sh * (size_t)tw);
            b_mid = { mid_buf.data(), (vImagePixelCount)sh, (vImagePixelCount)tw, (size_t)tw };
        }
        return resize_planar8_channel(b_s, b_d, b_mid, filt_x, filt_y, y_trans, sw, sh, tw, th, 0);
    } catch (...) {
        return -99;
    }
}

int fs_vimage_detect_ink_bbox_gray(
    const uint8_t* src_gray,
    int sw,
    int sh,
    int white_threshold,
    int stride,
    int32_t* out_5i
) {
    try {
    if (!src_gray || !out_5i || sw <= 0 || sh <= 0 || stride < 1) return -1;
    const uint32_t thr = (uint32_t)std::clamp(white_threshold, 0, 256);
    const int sub_h = (int)(((size_t)sh + (size_t)stride - 1u) / (size_t)stride);
    const int sub_w = (int)(((size_t)sw + (size_t)stride - 1u) / (size_t)stride);
    const int n_thr = (sub_h >= 256) ? effective_stripe_threads(sub_h) : 1;

    std::vector<int32_t> row_minx((size_t)sub_h, sub_w);
    std::vector<int32_t> row_maxx((size_t)sub_h, -1);
    std::vector<int32_t> row_cnt((size_t)sub_h, 0);
    int32_t* row_minx_p = row_minx.data();
    int32_t* row_maxx_p = row_maxx.data();
    int32_t* row_cnt_p = row_cnt.data();

    auto scan_range = [&](int sy0, int sy1) {
#if defined(__aarch64__)
        const uint8x16_t vthr = vdupq_n_u8((uint8_t)std::min<uint32_t>(thr, 255u));
#endif
        for (int sy = sy0; sy < sy1; ++sy) {
            const uint8_t* row = src_gray + ((size_t)sy * (size_t)stride) * (size_t)sw;
            int r_minx = sub_w, r_maxx = -1;
            int32_t r_cnt = 0;
            int sx = 0;
#if defined(__aarch64__)
            if (stride == 2) {
                for (; sx + 16 <= sub_w && ((size_t)sx * 2u + 32u) <= (size_t)sw; sx += 16) {
                    const uint8x16x2_t pair = vld2q_u8(row + ((size_t)sx * 2u));
                    const uint8x16_t fg = (thr >= 256u) ? vdupq_n_u8(0xFFu) : vcltq_u8(pair.val[0], vthr);
                    if (vmaxvq_u8(fg) != 0) {
                        alignas(16) uint8_t m[16];
                        vst1q_u8(m, fg);
                        for (int k = 0; k < 16; ++k) {
                            if (m[k]) {
                                const int cx = sx + k;
                                if (cx < r_minx) r_minx = cx;
                                r_maxx = cx;
                                r_cnt++;
                            }
                        }
                    }
                }
            } else if (stride == 1) {
                for (; sx + 16 <= sub_w; sx += 16) {
                    const uint8x16_t v = vld1q_u8(row + sx);
                    const uint8x16_t fg = (thr >= 256u) ? vdupq_n_u8(0xFFu) : vcltq_u8(v, vthr);
                    if (vmaxvq_u8(fg) != 0) {
                        alignas(16) uint8_t m[16];
                        vst1q_u8(m, fg);
                        for (int k = 0; k < 16; ++k) {
                            if (m[k]) {
                                const int cx = sx + k;
                                if (cx < r_minx) r_minx = cx;
                                r_maxx = cx;
                                r_cnt++;
                            }
                        }
                    }
                }
            }
#endif
            for (; sx < sub_w; ++sx) {
                if ((uint32_t)row[(size_t)sx * (size_t)stride] < thr) {
                    if (sx < r_minx) r_minx = sx;
                    r_maxx = sx;
                    r_cnt++;
                }
            }
            if (r_cnt > 0) {
                row_minx_p[sy] = r_minx;
                row_maxx_p[sy] = r_maxx;
                row_cnt_p[sy] = r_cnt;
            }
        }
    };

    if (n_thr <= 1) {
        scan_range(0, sub_h);
    } else {
        dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
        dispatch_apply((size_t)n_thr, q, ^(size_t t) {
            const int y0 = (int)((size_t)sub_h * t / (size_t)n_thr);
            const int y1 = (int)((size_t)sub_h * (t + 1u) / (size_t)n_thr);
            scan_range(y0, y1);
        });
    }

    auto is_dark_full = [src_gray, sw, thr](int fx, int fy) -> bool {
        return (uint32_t)src_gray[(size_t)fy * (size_t)sw + (size_t)fx] < thr;
    };
    peel_supported_ink_bbox(sw, sh, sub_w, sub_h, stride, row_minx, row_maxx, row_cnt, is_dark_full, out_5i);
    return 0;
    } catch (...) {
        return -99;
    }
}

int fs_vimage_detect_ink_bbox(
    const uint8_t* src_rgb,
    int sw,
    int sh,
    int white_threshold,
    int stride,
    int32_t* out_5i
) {
    try {
    if (!src_rgb || !out_5i || sw <= 0 || sh <= 0 || stride < 1) return -1;
    const uint32_t thr = (uint32_t)std::clamp(white_threshold, 0, 256);
    const int sub_h = (int)(((size_t)sh + (size_t)stride - 1u) / (size_t)stride);
    const int sub_w = (int)(((size_t)sw + (size_t)stride - 1u) / (size_t)stride);
    const int n_thr = (sub_h >= 256) ? effective_stripe_threads(sub_h) : 1;

    std::vector<int32_t> row_minx((size_t)sub_h, sub_w);
    std::vector<int32_t> row_maxx((size_t)sub_h, -1);
    std::vector<int32_t> row_cnt((size_t)sub_h, 0);
    int32_t* row_minx_p = row_minx.data();
    int32_t* row_maxx_p = row_maxx.data();
    int32_t* row_cnt_p = row_cnt.data();

    auto scan_range = [&](int sy0, int sy1) {
#if defined(__aarch64__)
        const uint16x8_t wr = vdupq_n_u16(19595u);
        const uint16x8_t wg = vdupq_n_u16(38470u);
        const uint16x8_t wb = vdupq_n_u16(7471u);
        const uint32x4_t half = vdupq_n_u32(32768u);
        const uint8x16_t vthr = vdupq_n_u8((uint8_t)std::min<uint32_t>(thr, 255u));
#endif
        for (int sy = sy0; sy < sy1; ++sy) {
            const uint8_t* row = src_rgb + ((size_t)sy * (size_t)stride) * (size_t)sw * 3u;
            int row_min_x = sub_w, row_max_x = -1;
            int32_t r_cnt = 0;
            int sx = 0;
#if defined(__aarch64__)
            if (stride == 2) {
                for (; sx + 16 <= sub_w && ((size_t)sx * 2u + 32u) <= (size_t)sw; sx += 16) {
                    const uint8_t* p = row + ((size_t)sx * 2u) * 3u;
                    const uint8x16x3_t a = vld3q_u8(p);
                    const uint8x16x3_t b = vld3q_u8(p + 48);
                    const uint8x16_t r = vuzp1q_u8(a.val[0], b.val[0]);
                    const uint8x16_t g = vuzp1q_u8(a.val[1], b.val[1]);
                    const uint8x16_t bl = vuzp1q_u8(a.val[2], b.val[2]);

                    const uint16x8_t r_lo = vmovl_u8(vget_low_u8(r));
                    const uint16x8_t g_lo = vmovl_u8(vget_low_u8(g));
                    const uint16x8_t b_lo = vmovl_u8(vget_low_u8(bl));
                    const uint16x8_t r_hi = vmovl_u8(vget_high_u8(r));
                    const uint16x8_t g_hi = vmovl_u8(vget_high_u8(g));
                    const uint16x8_t b_hi = vmovl_u8(vget_high_u8(bl));

                    uint32x4_t s0 = vmlal_u16(half, vget_low_u16(r_lo), vget_low_u16(wr));
                    s0 = vmlal_u16(s0, vget_low_u16(g_lo), vget_low_u16(wg));
                    s0 = vmlal_u16(s0, vget_low_u16(b_lo), vget_low_u16(wb));

                    uint32x4_t s1 = vmlal_u16(half, vget_high_u16(r_lo), vget_low_u16(wr));
                    s1 = vmlal_u16(s1, vget_high_u16(g_lo), vget_low_u16(wg));
                    s1 = vmlal_u16(s1, vget_high_u16(b_lo), vget_low_u16(wb));

                    uint32x4_t s2 = vmlal_u16(half, vget_low_u16(r_hi), vget_low_u16(wr));
                    s2 = vmlal_u16(s2, vget_low_u16(g_hi), vget_low_u16(wg));
                    s2 = vmlal_u16(s2, vget_low_u16(b_hi), vget_low_u16(wb));

                    uint32x4_t s3 = vmlal_u16(half, vget_high_u16(r_hi), vget_low_u16(wr));
                    s3 = vmlal_u16(s3, vget_high_u16(g_hi), vget_low_u16(wg));
                    s3 = vmlal_u16(s3, vget_high_u16(b_hi), vget_low_u16(wb));

                    const uint8x16_t luma = vcombine_u8(
                        vmovn_u16(vcombine_u16(vshrn_n_u32(s0, 16), vshrn_n_u32(s1, 16))),
                        vmovn_u16(vcombine_u16(vshrn_n_u32(s2, 16), vshrn_n_u32(s3, 16))));
                    const uint8x16_t fg = (thr >= 256u) ? vdupq_n_u8(0xFFu) : vcltq_u8(luma, vthr);
                    if (vmaxvq_u8(fg) != 0) {
                        alignas(16) uint8_t m[16];
                        vst1q_u8(m, fg);
                        for (int k = 0; k < 16; ++k) {
                            if (m[k]) {
                                const int cx = sx + k;
                                if (cx < row_min_x) row_min_x = cx;
                                row_max_x = cx;
                                r_cnt++;
                            }
                        }
                    }
                }
            } else if (stride == 1) {
                for (; sx + 16 <= sub_w; sx += 16) {
                    const uint8_t* p = row + (size_t)sx * 3u;
                    const uint8x16x3_t rgb = vld3q_u8(p);
                    const uint16x8_t r_lo = vmovl_u8(vget_low_u8(rgb.val[0]));
                    const uint16x8_t g_lo = vmovl_u8(vget_low_u8(rgb.val[1]));
                    const uint16x8_t b_lo = vmovl_u8(vget_low_u8(rgb.val[2]));
                    const uint16x8_t r_hi = vmovl_u8(vget_high_u8(rgb.val[0]));
                    const uint16x8_t g_hi = vmovl_u8(vget_high_u8(rgb.val[1]));
                    const uint16x8_t b_hi = vmovl_u8(vget_high_u8(rgb.val[2]));

                    uint32x4_t s0 = vmlal_u16(half, vget_low_u16(r_lo), vget_low_u16(wr));
                    s0 = vmlal_u16(s0, vget_low_u16(g_lo), vget_low_u16(wg));
                    s0 = vmlal_u16(s0, vget_low_u16(b_lo), vget_low_u16(wb));

                    uint32x4_t s1 = vmlal_u16(half, vget_high_u16(r_lo), vget_low_u16(wr));
                    s1 = vmlal_u16(s1, vget_high_u16(g_lo), vget_low_u16(wg));
                    s1 = vmlal_u16(s1, vget_high_u16(b_lo), vget_low_u16(wb));

                    uint32x4_t s2 = vmlal_u16(half, vget_low_u16(r_hi), vget_low_u16(wr));
                    s2 = vmlal_u16(s2, vget_low_u16(g_hi), vget_low_u16(wg));
                    s2 = vmlal_u16(s2, vget_low_u16(b_hi), vget_low_u16(wb));

                    uint32x4_t s3 = vmlal_u16(half, vget_high_u16(r_hi), vget_low_u16(wr));
                    s3 = vmlal_u16(s3, vget_high_u16(g_hi), vget_low_u16(wg));
                    s3 = vmlal_u16(s3, vget_high_u16(b_hi), vget_low_u16(wb));

                    const uint8x16_t luma = vcombine_u8(
                        vmovn_u16(vcombine_u16(vshrn_n_u32(s0, 16), vshrn_n_u32(s1, 16))),
                        vmovn_u16(vcombine_u16(vshrn_n_u32(s2, 16), vshrn_n_u32(s3, 16))));
                    const uint8x16_t fg = (thr >= 256u) ? vdupq_n_u8(0xFFu) : vcltq_u8(luma, vthr);
                    if (vmaxvq_u8(fg) != 0) {
                        alignas(16) uint8_t m[16];
                        vst1q_u8(m, fg);
                        for (int k = 0; k < 16; ++k) {
                            if (m[k]) {
                                const int cx = sx + k;
                                if (cx < row_min_x) row_min_x = cx;
                                row_max_x = cx;
                                r_cnt++;
                            }
                        }
                    }
                }
            }
#endif
            for (; sx < sub_w; ++sx) {
                const uint8_t* p = row + ((size_t)sx * (size_t)stride) * 3u;
                if ((uint32_t)rec601_u8_scalar(p[0], p[1], p[2]) < thr) {
                    if (sx < row_min_x) row_min_x = sx;
                    row_max_x = sx;
                    r_cnt++;
                }
            }
            if (r_cnt > 0) {
                row_minx_p[sy] = row_min_x;
                row_maxx_p[sy] = row_max_x;
                row_cnt_p[sy] = r_cnt;
            }
        }
    };

    if (n_thr <= 1) {
        scan_range(0, sub_h);
    } else {
        dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
        dispatch_apply((size_t)n_thr, q, ^(size_t t) {
            const int y0 = (int)((size_t)sub_h * t / (size_t)n_thr);
            const int y1 = (int)((size_t)sub_h * (t + 1u) / (size_t)n_thr);
            scan_range(y0, y1);
        });
    }

    auto is_dark_full = [src_rgb, sw, thr](int fx, int fy) -> bool {
        const uint8_t* p = src_rgb + ((size_t)fy * (size_t)sw + (size_t)fx) * 3u;
        return (uint32_t)rec601_u8_scalar(p[0], p[1], p[2]) < thr;
    };
    peel_supported_ink_bbox(sw, sh, sub_w, sub_h, stride, row_minx, row_maxx, row_cnt, is_dark_full, out_5i);
    return 0;
    } catch (...) {
        return -99;
    }
}

int fs_vimage_normalize_faded_rgb(
    const uint8_t* src_rgb,
    int w,
    int h,
    uint8_t* dst_rgb,
    float white_target,
    int do_illum_eq
) {
    try {
    if (!src_rgb || !dst_rgb || w <= 0 || h <= 0) return -1;
    const size_t npix = (size_t)w * (size_t)h;
    const uint8_t* eq_ptr = src_rgb;

    if (do_illum_eq) {
        const int bg_w = std::max(32, (int)lround((double)w * (256.0 / (double)std::max(w, h))));
        const int bg_h = std::max(32, (int)lround((double)h * (256.0 / (double)std::max(w, h))));
        std::vector<uint8_t> gray(npix);
        rgb888_to_gray_rec601_impl(src_rgb, w, h, gray.data());

        std::vector<uint8_t> small_g((size_t)bg_w * (size_t)bg_h);
        std::vector<uint8_t> env_tmp((size_t)bg_w * (size_t)bg_h);
        std::vector<uint8_t> env_sm((size_t)bg_w * (size_t)bg_h);
        std::vector<uint8_t> env_full(npix);

        // Strictly non-negative box/area downscale (zero ringing overshoot before MaxFilter!).
        for (int y = 0; y < bg_h; ++y) {
            const int sy0 = (int)((int64_t)y * h / bg_h);
            const int sy1 = std::max(sy0 + 1, (int)((int64_t)(y + 1) * h / bg_h));
            uint8_t* dst_row = small_g.data() + (size_t)y * (size_t)bg_w;
            for (int x = 0; x < bg_w; ++x) {
                const int sx0 = (int)((int64_t)x * w / bg_w);
                const int sx1 = std::max(sx0 + 1, (int)((int64_t)(x + 1) * w / bg_w));
                uint32_t acc = 0;
                uint32_t cnt = 0;
                for (int sy = sy0; sy < sy1; ++sy) {
                    const uint8_t* g_row = gray.data() + (size_t)sy * (size_t)w;
                    for (int sx = sx0; sx < sx1; ++sx) {
                        acc += g_row[sx];
                        cnt++;
                    }
                }
                dst_row[x] = (uint8_t)((acc + (cnt >> 1)) / cnt);
            }
        }

        vImage_Buffer b_small    = { small_g.data(),  (vImagePixelCount)bg_h, (vImagePixelCount)bg_w, (size_t)bg_w };
        vImage_Buffer b_env_tmp  = { env_tmp.data(),  (vImagePixelCount)bg_h, (vImagePixelCount)bg_w, (size_t)bg_w };
        vImage_Buffer b_env_sm   = { env_sm.data(),   (vImagePixelCount)bg_h, (vImagePixelCount)bg_w, (size_t)bg_w };
        vImage_Buffer b_env_full = { env_full.data(), (vImagePixelCount)h,    (vImagePixelCount)w,    (size_t)w };

        vImage_Error ve = vImageMax_Planar8(&b_small, &b_env_tmp, nullptr, 0, 0, 15, 15, kvImageEdgeExtend);
        if (ve != kvImageNoError) return (int)ve;
        ve = vImageBoxConvolve_Planar8(&b_env_tmp, &b_env_sm, nullptr, 0, 0, 17, 17, 255, kvImageEdgeExtend);
        if (ve != kvImageNoError) return (int)ve;
        ve = vImageBoxConvolve_Planar8(&b_env_sm, &b_env_tmp, nullptr, 0, 0, 17, 17, 255, kvImageEdgeExtend);
        if (ve != kvImageNoError) return (int)ve;
        ve = vImageBoxConvolve_Planar8(&b_env_tmp, &b_env_sm, nullptr, 0, 0, 17, 17, 255, kvImageEdgeExtend);
        if (ve != kvImageNoError) return (int)ve;
        ve = vImageScale_Planar8(&b_env_sm, &b_env_full, nullptr, kvImageHighQualityResampling);
        if (ve != kvImageNoError) return (int)ve;

        uint16_t gain_q7[256];
        for (int i = 0; i < 256; ++i) {
            float g = white_target / std::max((float)i, 105.0f);
            g = std::min(2.20f, std::max(0.85f, g));
            gain_q7[i] = (uint16_t)lroundf(g * 128.0f);
        }

        const uint8_t* bgp = env_full.data();
        const int n_thr = (npix >= 262144u) ? effective_stripe_threads(h) : 1;
        auto gain_slice = [&](size_t i0, size_t i1) {
            size_t i = i0;
#if defined(__aarch64__)
            for (; i + 16 <= i1; i += 16) {
                alignas(16) uint16_t g_arr[16];
                for (int k = 0; k < 16; ++k) g_arr[k] = gain_q7[bgp[i + (size_t)k]];
                const uint16x8_t g_lo = vld1q_u16(g_arr);
                const uint16x8_t g_hi = vld1q_u16(g_arr + 8);
                const uint8x16x3_t rgb = vld3q_u8(src_rgb + i * 3u);
                uint8x16x3_t out_rgb;
                for (int c = 0; c < 3; ++c) {
                    const uint16x8_t lo = vrshrq_n_u16(vmulq_u16(vmovl_u8(vget_low_u8(rgb.val[c])), g_lo), 7);
                    const uint16x8_t hi = vrshrq_n_u16(vmulq_u16(vmovl_u8(vget_high_u8(rgb.val[c])), g_hi), 7);
                    out_rgb.val[c] = vcombine_u8(vqmovn_u16(lo), vqmovn_u16(hi));
                }
                vst3q_u8(dst_rgb + i * 3u, out_rgb);
            }
#endif
            for (; i < i1; ++i) {
                const uint32_t g = gain_q7[bgp[i]];
                const uint8_t* s = src_rgb + i * 3u;
                uint8_t* d = dst_rgb + i * 3u;
                d[0] = (uint8_t)std::min<uint32_t>(255u, ((uint32_t)s[0] * g + 64u) >> 7);
                d[1] = (uint8_t)std::min<uint32_t>(255u, ((uint32_t)s[1] * g + 64u) >> 7);
                d[2] = (uint8_t)std::min<uint32_t>(255u, ((uint32_t)s[2] * g + 64u) >> 7);
            }
        };
        if (n_thr <= 1) {
            gain_slice(0, npix);
        } else {
            dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
            dispatch_apply((size_t)n_thr, q, ^(size_t t) {
                const size_t i0 = npix * t / (size_t)n_thr;
                const size_t i1 = npix * (t + 1u) / (size_t)n_thr;
                gain_slice(i0, i1);
            });
        }
        eq_ptr = dst_rgb;
    }

    const int step = std::max(1, std::max(h, w) / 256);
    uint32_t hist[256] = {0};
    uint32_t n_sub = 0;
    for (int y = 0; y < h; y += step) {
        const uint8_t* row = eq_ptr + (size_t)y * (size_t)w * 3u;
        for (int x = 0; x < w; x += step) {
            const uint8_t* p = row + (size_t)x * 3u;
            hist[rec601_u8_scalar(p[0], p[1], p[2])]++;
            n_sub++;
        }
    }
    auto pct_from_hist = [&](double frac) -> float {
        const double target = frac * (double)(n_sub > 0 ? n_sub - 1 : 0);
        uint32_t acc = 0;
        for (int i = 0; i < 256; ++i) {
            acc += hist[i];
            if ((double)acc > target) return (float)i;
        }
        return 255.0f;
    };
    const float lo = pct_from_hist(0.003);
    const float hi = pct_from_hist(0.960);
    const float hi_eff = std::max(210.0f, hi);
    const float lo_eff = std::max(12.0f, std::min(lo, hi_eff - 32.0f));
    const float inv_span = 1.0f / std::max(1.0f, hi_eff - lo_eff);

    uint8_t dyn_lut[256];
    for (int i = 0; i < 256; ++i) {
        const float n01 = std::min(1.0f, std::max(0.0f, ((float)i - lo_eff) * inv_span));
        dyn_lut[i] = (uint8_t)std::min(255, std::max(0, (int)lroundf(powf(n01, 1.12f) * 255.0f)));
    }

    vImage_Buffer b_in  = { const_cast<uint8_t*>(eq_ptr), (vImagePixelCount)h, (vImagePixelCount)((size_t)w * 3u), (size_t)w * 3u };
    vImage_Buffer b_out = { dst_rgb,                      (vImagePixelCount)h, (vImagePixelCount)((size_t)w * 3u), (size_t)w * 3u };
    vImage_Error le = vImageTableLookUp_Planar8(&b_in, &b_out, dyn_lut, kvImageNoFlags);
    return (le == kvImageNoError) ? 0 : (int)le;
    } catch (...) {
        return -99;
    }
}

int fs_vimage_rotate_rgb(
    const uint8_t* src_rgb,
    int sw,
    int sh,
    uint8_t* dst_rgb,
    int tw,
    int th,
    float angle_rad,
    uint8_t fill_r,
    uint8_t fill_g,
    uint8_t fill_b
) {
    try {
        if (!src_rgb || !dst_rgb || sw <= 0 || sh <= 0 || tw <= 0 || th <= 0) return -1;
        std::vector<uint8_t> s_rgba((size_t)sw * (size_t)sh * 4u);
        std::vector<uint8_t> d_rgba((size_t)tw * (size_t)th * 4u);
        vImage_Buffer v_src  = { const_cast<uint8_t*>(src_rgb), (vImagePixelCount)sh, (vImagePixelCount)sw, (size_t)sw * 3u };
        vImage_Buffer v_s4   = { s_rgba.data(),                 (vImagePixelCount)sh, (vImagePixelCount)sw, (size_t)sw * 4u };
        vImage_Buffer v_d4   = { d_rgba.data(),                 (vImagePixelCount)th, (vImagePixelCount)tw, (size_t)tw * 4u };
        vImage_Buffer v_dst  = { dst_rgb,                       (vImagePixelCount)th, (vImagePixelCount)tw, (size_t)tw * 3u };
        vImage_Error c0 = vImageConvert_RGB888toRGBA8888(&v_src, nullptr, 255, &v_s4, false, kvImageNoFlags);
        if (c0 != kvImageNoError) return (int)c0;
        Pixel_8888 bg = { fill_r, fill_g, fill_b, 255 };
        vImage_Error re = vImageRotate_ARGB8888(
            &v_s4, &v_d4, nullptr, angle_rad, bg, kvImageHighQualityResampling | kvImageBackgroundColorFill);
        if (re != kvImageNoError) return (int)re;
        vImage_Error ce = vImageConvert_RGBA8888toRGB888(&v_d4, &v_dst, kvImageNoFlags);
        return (ce == kvImageNoError) ? 0 : (int)ce;
    } catch (...) {
        return -99;
    }
}

int fs_vision_recognize_cvpb_rgb_json(
    const uint8_t* src_rgb,
    int w,
    int h,
    int level_fast,
    int use_lang_corr,
    const char* languages_csv,
    char** out_json_utf8,
    int* out_revision
) {
    try {
    if (!src_rgb || !out_json_utf8 || w <= 0 || h <= 0) return -1;
    *out_json_utf8 = nullptr;
    @autoreleasepool {
        CVPixelBufferRef pb = nullptr;
        int rc = 0;
        @try {
            // IOSurface-backed 64-byte-aligned 32BGRA with explicit sRGB color space:
            // routes directly into Apple Vision's hardware GPU/ANE scaler (avoiding
            // non-IOSurface odd-width CPU fallback divergence) with zero CGImage cache bloat.
            NSDictionary* attrs = @{
                (__bridge id)kCVPixelBufferIOSurfacePropertiesKey: @{},
                (__bridge id)kCVPixelBufferBytesPerRowAlignmentKey: @(64),
            };
            CVReturn cr = CVPixelBufferCreate(
                kCFAllocatorDefault, (size_t)w, (size_t)h, kCVPixelFormatType_32BGRA,
                (__bridge CFDictionaryRef)attrs, &pb);
            if (cr != kCVReturnSuccess || !pb) {
                return -10 - (int)cr;
            }
            CVReturn lcr = CVPixelBufferLockBaseAddress(pb, 0);
            if (lcr != kCVReturnSuccess) {
                return -15 - (int)lcr;
            }
            vImage_Buffer v_src = { const_cast<uint8_t*>(src_rgb), (vImagePixelCount)h, (vImagePixelCount)w, (size_t)w * 3u };
            vImage_Buffer v_dst = { CVPixelBufferGetBaseAddress(pb), (vImagePixelCount)h, (vImagePixelCount)w, CVPixelBufferGetBytesPerRow(pb) };
            vImage_Error ce = vImageConvert_RGB888toBGRA8888(&v_src, nullptr, 255, &v_dst, false, kvImageNoFlags);
            CVPixelBufferUnlockBaseAddress(pb, 0);
            if (ce != kvImageNoError) {
                return (int)ce;
            }
            CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
            if (cs) {
                CVBufferSetAttachment(pb, kCVImageBufferCGColorSpaceKey, cs, kCVAttachmentMode_ShouldPropagate);
                CGColorSpaceRelease(cs);
            }

            VNImageRequestHandler* handler = [[VNImageRequestHandler alloc] initWithCVPixelBuffer:pb options:@{}];
            VNRecognizeTextRequest* req = [[VNRecognizeTextRequest alloc] init];
            req.recognitionLevel = level_fast ? VNRequestTextRecognitionLevelFast : VNRequestTextRecognitionLevelAccurate;
            NSMutableArray<NSString*>* langs = [NSMutableArray array];
            if (languages_csv && languages_csv[0] != '\0') {
                NSString* csv = [NSString stringWithUTF8String:languages_csv];
                for (NSString* part in [csv componentsSeparatedByString:@","]) {
                    NSString* tr = [part stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
                    if ([tr length] > 0) [langs addObject:tr];
                }
            }
            if ([langs count] == 0) [langs addObject:@"en-US"];
            req.recognitionLanguages = langs;
            req.usesLanguageCorrection = use_lang_corr ? YES : NO;
            if (out_revision) *out_revision = (int)req.revision;

            NSError* err = nil;
            BOOL ok = [handler performRequests:@[ req ] error:&err];
            if (!ok || err) {
                rc = -20;
            } else {
                NSArray<VNRecognizedTextObservation*>* results = req.results;
                NSMutableArray* rows = [NSMutableArray arrayWithCapacity:[results count]];
                const double fw = (double)w;
                const double fh = (double)h;
                for (VNRecognizedTextObservation* obs in results) {
                    VNRecognizedText* top = [[obs topCandidates:1] firstObject];
                    if (!top) continue;
                    CGRect box = obs.boundingBox;
                    CGPoint tl = obs.topLeft;
                    CGPoint tr = obs.topRight;
                    [rows addObject:@[
                        top.string ?: @"",
                        @((double)top.confidence),
                        @[@((double)box.origin.x), @((double)box.origin.y), @((double)box.size.width), @((double)box.size.height)],
                        @[@(((double)tr.x - (double)tl.x) * fw), @(((double)tr.y - (double)tl.y) * fh)],
                    ]];
                }
                NSError* jerr = nil;
                NSData* jdata = [NSJSONSerialization dataWithJSONObject:rows options:0 error:&jerr];
                if (!jdata || jerr) {
                    rc = -21;
                } else {
                    const size_t n = [jdata length];
                    char* out = (char*)std::malloc(n + 1u);
                    if (!out) {
                        rc = -22;
                    } else {
                        std::memcpy(out, [jdata bytes], n);
                        out[n] = '\0';
                        *out_json_utf8 = out;
                    }
                }
            }
            handler = nil;
            req = nil;
        } @catch (NSException*) {
            rc = -98;
        } @finally {
            if (pb) CVPixelBufferRelease(pb);
        }
        return rc;
    }
    } catch (...) {
        return -99;
    }
}

void fs_vimage_free_str(char* p) {
    if (p) std::free(p);
}

}  // extern "C"
"""

_LIB_LOCK = threading.Lock()
_LIB_ATTEMPTED = False
_LIB_HANDLE: ctypes.CDLL | None = None


def _is_vimage_disabled() -> bool:
    val = os.environ.get("FAST_SILICON_DISABLE_VIMAGE", "").strip().lower()
    return val in ("1", "true", "yes", "on")


def _cache_dir() -> Path:
    env_dir = os.environ.get("FAST_SILICON_CACHE_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser() / "native"
    return Path.home() / ".cache" / "fast-silicon" / "native"


def _bind_signatures(lib: ctypes.CDLL) -> ctypes.CDLL:
    u8p = ctypes.POINTER(ctypes.c_uint8)
    f32p = ctypes.POINTER(ctypes.c_float)
    i32p = ctypes.POINTER(ctypes.c_int32)

    lib.fs_vimage_resize_rgb_to_chw_f32.argtypes = [
        u8p, ctypes.c_int, ctypes.c_int,
        f32p, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_int,
    ]
    lib.fs_vimage_resize_rgb_to_chw_f32.restype = ctypes.c_int

    lib.fs_vimage_resize_rgb_to_u8.argtypes = [
        u8p, ctypes.c_int, ctypes.c_int,
        u8p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int,
    ]
    lib.fs_vimage_resize_rgb_to_u8.restype = ctypes.c_int

    lib.fs_vimage_resize_rgb_to_qwen_patches_f32.argtypes = [
        u8p, ctypes.c_int, ctypes.c_int,
        f32p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_int,
    ]
    lib.fs_vimage_resize_rgb_to_qwen_patches_f32.restype = ctypes.c_int

    lib.fs_vimage_rgb_to_gray_rec601.argtypes = [u8p, ctypes.c_int, ctypes.c_int, u8p]
    lib.fs_vimage_rgb_to_gray_rec601.restype = ctypes.c_int

    lib.fs_vimage_rgb_to_small_gray.argtypes = [
        u8p, ctypes.c_int, ctypes.c_int, u8p, ctypes.c_int, ctypes.c_int
    ]
    lib.fs_vimage_rgb_to_small_gray.restype = ctypes.c_int

    lib.fs_vimage_detect_ink_bbox_gray.argtypes = [
        u8p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, i32p
    ]
    lib.fs_vimage_detect_ink_bbox_gray.restype = ctypes.c_int

    lib.fs_vimage_detect_ink_bbox.argtypes = [
        u8p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, i32p
    ]
    lib.fs_vimage_detect_ink_bbox.restype = ctypes.c_int

    lib.fs_vimage_normalize_faded_rgb.argtypes = [
        u8p, ctypes.c_int, ctypes.c_int, u8p, ctypes.c_float, ctypes.c_int
    ]
    lib.fs_vimage_normalize_faded_rgb.restype = ctypes.c_int

    lib.fs_vimage_rotate_rgb.argtypes = [
        u8p, ctypes.c_int, ctypes.c_int,
        u8p, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8,
    ]
    lib.fs_vimage_rotate_rgb.restype = ctypes.c_int

    lib.fs_vision_recognize_cvpb_rgb_json.argtypes = [
        u8p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int),
    ]
    lib.fs_vision_recognize_cvpb_rgb_json.restype = ctypes.c_int

    lib.fs_vimage_free_str.argtypes = [ctypes.c_void_p]
    lib.fs_vimage_free_str.restype = None
    return lib


def _get_lib() -> ctypes.CDLL | None:
    global _LIB_ATTEMPTED, _LIB_HANDLE
    if _is_vimage_disabled() or platform.system() != "Darwin":
        return None
    if _LIB_HANDLE is not None:
        return _LIB_HANDLE
    if _LIB_ATTEMPTED:
        return None
    with _LIB_LOCK:
        if _LIB_HANDLE is not None:
            return _LIB_HANDLE
        if _LIB_ATTEMPTED:
            return None
        _LIB_ATTEMPTED = True
        try:
            src_hash = hashlib.sha256(_VIMAGE_OBJCPP_SRC.encode("utf-8")).hexdigest()[:12]
            arch = platform.machine() or "arm64"
            mac_major = (platform.mac_ver()[0].split(".")[0] or "0").strip()
            cdir = _cache_dir()
            cdir.mkdir(parents=True, exist_ok=True)
            final_dylib = cdir / f"libfs_vimage_preprocess_{arch}_mac{mac_major}_{src_hash}.dylib"
            if not final_dylib.is_file():
                lock_path = cdir / f"libfs_vimage_preprocess_{arch}_mac{mac_major}_{src_hash}.lock"
                lock_fh = open(lock_path, "w", encoding="utf-8")
                try:
                    if _fcntl is not None:
                        _fcntl.flock(lock_fh.fileno(), _fcntl.LOCK_EX)
                    if not final_dylib.is_file():
                        uid = f"{os.getpid()}_{uuid.uuid4().hex[:8]}"
                        tmp_mm = cdir / f"fs_vimage_preprocess_{uid}.mm"
                        tmp_dylib = cdir / f"libfs_vimage_preprocess_{uid}.dylib"
                        try:
                            tmp_mm.write_text(_VIMAGE_OBJCPP_SRC, encoding="utf-8")
                            cmd = [
                                "xcrun", "clang++", "-O3", "-std=c++17", "-shared", "-fPIC", "-fobjc-arc",
                                "-framework", "Accelerate",
                                "-framework", "Foundation",
                                "-framework", "CoreGraphics",
                                "-framework", "CoreVideo",
                                "-framework", "Vision",
                                str(tmp_mm), "-o", str(tmp_dylib),
                            ]
                            res = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
                            if res.returncode != 0 or not tmp_dylib.is_file():
                                return None
                            os.replace(tmp_dylib, final_dylib)
                        finally:
                            tmp_mm.unlink(missing_ok=True)
                            tmp_dylib.unlink(missing_ok=True)
                finally:
                    if _fcntl is not None:
                        try:
                            _fcntl.flock(lock_fh.fileno(), _fcntl.LOCK_UN)
                        except OSError:
                            pass
                    lock_fh.close()
            _LIB_HANDLE = _bind_signatures(ctypes.CDLL(str(final_dylib)))
        except Exception:
            _LIB_HANDLE = None
        return _LIB_HANDLE


def vimage_available() -> bool:
    """Return True iff the native Darwin Accelerate `vImage` / `CVPixelBuffer` library is ready."""
    return _get_lib() is not None


def _as_rgb_u8_view(rgb_buf: np.ndarray | bytes | bytearray | memoryview, w: int, h: int) -> np.ndarray | None:
    if isinstance(rgb_buf, np.ndarray):
        if rgb_buf.dtype != np.uint8:
            return None
        if rgb_buf.ndim == 3 and rgb_buf.shape == (h, w, 3):
            return np.ascontiguousarray(rgb_buf)
        if rgb_buf.ndim == 1 and rgb_buf.size == w * h * 3:
            return np.ascontiguousarray(rgb_buf)
        return None
    if isinstance(rgb_buf, memoryview):
        if not rgb_buf.c_contiguous:
            rgb_buf = bytes(rgb_buf)
    if len(rgb_buf) != w * h * 3:
        return None
    return np.frombuffer(rgb_buf, dtype=np.uint8)


def vimage_resize_rgb_to_chw_f32(
    rgb_u8: np.ndarray | bytes | bytearray | memoryview,
    src_w: int,
    src_h: int,
    dst_w: int,
    dst_h: int,
    *,
    mean: Sequence[float] = (0.0, 0.0, 0.0),
    std: Sequence[float] = (1.0, 1.0, 1.0),
    mode: str = "keys_bicubic",
) -> np.ndarray | None:
    """Resize RGB888 to `(3, dst_h, dst_w)` float32 CHW with fused `(x/255 - mean)/std`."""
    lib = _get_lib()
    if lib is None or src_w <= 0 or src_h <= 0 or dst_w <= 0 or dst_h <= 0:
        return None
    arr = _as_rgb_u8_view(rgb_u8, int(src_w), int(src_h))
    if arr is None:
        return None
    mode_id = 1 if mode == "lanczos" else 0
    out = np.empty((3, int(dst_h), int(dst_w)), dtype=np.float32)
    u8p = ctypes.POINTER(ctypes.c_uint8)
    f32p = ctypes.POINTER(ctypes.c_float)
    rc = lib.fs_vimage_resize_rgb_to_chw_f32(
        arr.ctypes.data_as(u8p), int(src_w), int(src_h),
        out.ctypes.data_as(f32p), int(dst_w), int(dst_h),
        float(mean[0]), float(mean[1]), float(mean[2]),
        1.0 / float(std[0]), 1.0 / float(std[1]), 1.0 / float(std[2]),
        mode_id,
    )
    return out if rc == 0 else None


def vimage_resize_rgb_to_u8(
    rgb_u8: np.ndarray | bytes | bytearray | memoryview,
    src_w: int,
    src_h: int,
    dst_w: int,
    dst_h: int,
    *,
    mode: str = "keys_bicubic",
) -> np.ndarray | None:
    """Resize RGB888 to `(dst_h, dst_w, 3)` uint8 using Keys-bicubic (`mode='keys_bicubic'`) or HQ Lanczos."""
    lib = _get_lib()
    if lib is None or src_w <= 0 or src_h <= 0 or dst_w <= 0 or dst_h <= 0:
        return None
    arr = _as_rgb_u8_view(rgb_u8, int(src_w), int(src_h))
    if arr is None:
        return None
    mode_id = 1 if mode == "lanczos" else 0
    out = np.empty((int(dst_h), int(dst_w), 3), dtype=np.uint8)
    u8p = ctypes.POINTER(ctypes.c_uint8)
    rc = lib.fs_vimage_resize_rgb_to_u8(
        arr.ctypes.data_as(u8p), int(src_w), int(src_h),
        out.ctypes.data_as(u8p), int(dst_w), int(dst_h),
        mode_id,
    )
    return out if rc == 0 else None


def vimage_resize_rgb_to_qwen_patches_f32(
    rgb_u8: np.ndarray | bytes | bytearray | memoryview,
    src_w: int,
    src_h: int,
    dst_w: int,
    dst_h: int,
    *,
    patch_size: int = 16,
    merge_size: int = 2,
    temporal_patch_size: int = 2,
    mean: Sequence[float] = (0.5, 0.5, 0.5),
    std: Sequence[float] = (0.5, 0.5, 0.5),
    mode: str = "keys_bicubic",
) -> np.ndarray | None:
    """Resize RGB888 and pack directly into Qwen3-VL `(N_patches, 3 * tps * ps * ps)` float32."""
    lib = _get_lib()
    if lib is None or src_w <= 0 or src_h <= 0 or dst_w <= 0 or dst_h <= 0:
        return None
    ps, ms, tps = int(patch_size), int(merge_size), int(temporal_patch_size)
    if (dst_w % (ps * ms)) != 0 or (dst_h % (ps * ms)) != 0:
        return None
    arr = _as_rgb_u8_view(rgb_u8, int(src_w), int(src_h))
    if arr is None:
        return None
    mode_id = 1 if mode == "lanczos" else 0
    gh, gw = int(dst_h) // ps, int(dst_w) // ps
    out = np.empty((gh * gw, 3 * tps * ps * ps), dtype=np.float32)
    u8p = ctypes.POINTER(ctypes.c_uint8)
    f32p = ctypes.POINTER(ctypes.c_float)
    rc = lib.fs_vimage_resize_rgb_to_qwen_patches_f32(
        arr.ctypes.data_as(u8p), int(src_w), int(src_h),
        out.ctypes.data_as(f32p), int(dst_w), int(dst_h),
        ps, ms, tps,
        float(mean[0]), float(mean[1]), float(mean[2]),
        1.0 / float(std[0]), 1.0 / float(std[1]), 1.0 / float(std[2]),
        mode_id,
    )
    return out if rc == 0 else None


def vimage_rgb_to_gray_rec601(
    rgb_u8: np.ndarray | bytes | bytearray | memoryview,
    width: int,
    height: int,
) -> np.ndarray | None:
    """Convert contiguous RGB888 to exact Pillow Rec.601 `(height, width)` uint8 grayscale (`0` LSB diff)."""
    lib = _get_lib()
    if lib is None or width <= 0 or height <= 0:
        return None
    arr = _as_rgb_u8_view(rgb_u8, int(width), int(height))
    if arr is None:
        return None
    out = np.empty((int(height), int(width)), dtype=np.uint8)
    u8p = ctypes.POINTER(ctypes.c_uint8)
    rc = lib.fs_vimage_rgb_to_gray_rec601(
        arr.ctypes.data_as(u8p), int(width), int(height), out.ctypes.data_as(u8p)
    )
    return out if rc == 0 else None


def vimage_rgb_to_small_gray(
    rgb_u8: np.ndarray | bytes | bytearray | memoryview,
    src_w: int,
    src_h: int,
    dst_w: int,
    dst_h: int,
) -> np.ndarray | None:
    """Convert RGB888 to Rec.601 gray and bilinear-downscale to `(dst_h, dst_w)` uint8 in one native call."""
    lib = _get_lib()
    if lib is None or src_w <= 0 or src_h <= 0 or dst_w <= 0 or dst_h <= 0:
        return None
    arr = _as_rgb_u8_view(rgb_u8, int(src_w), int(src_h))
    if arr is None:
        return None
    out = np.empty((int(dst_h), int(dst_w)), dtype=np.uint8)
    u8p = ctypes.POINTER(ctypes.c_uint8)
    rc = lib.fs_vimage_rgb_to_small_gray(
        arr.ctypes.data_as(u8p), int(src_w), int(src_h),
        out.ctypes.data_as(u8p), int(dst_w), int(dst_h),
    )
    return out if rc == 0 else None


def vimage_detect_ink_bbox_rgb(
    rgb_u8: np.ndarray | bytes | bytearray | memoryview,
    width: int,
    height: int,
    *,
    white_threshold: int = 246,
    stride: int = 2,
) -> tuple[int, int, int, int, int] | None:
    """Scan RGB888 at `stride` returning `(min_x_sub, min_y_sub, max_x_sub, max_y_sub, fg_count)`."""
    lib = _get_lib()
    if lib is None or width <= 0 or height <= 0:
        return None
    arr = _as_rgb_u8_view(rgb_u8, int(width), int(height))
    if arr is None:
        return None
    out5 = (ctypes.c_int32 * 5)()
    u8p = ctypes.POINTER(ctypes.c_uint8)
    rc = lib.fs_vimage_detect_ink_bbox(
        arr.ctypes.data_as(u8p), int(width), int(height),
        int(white_threshold), max(1, int(stride)), out5,
    )
    if rc != 0:
        return None
    return (int(out5[0]), int(out5[1]), int(out5[2]), int(out5[3]), int(out5[4]))


def vimage_detect_ink_bbox_gray(
    gray_u8: np.ndarray | bytes | bytearray | memoryview,
    width: int,
    height: int,
    *,
    white_threshold: int = 246,
    stride: int = 2,
) -> tuple[int, int, int, int, int] | None:
    """Scan Gray8 at `stride` returning `(min_x_sub, min_y_sub, max_x_sub, max_y_sub, fg_count)`."""
    lib = _get_lib()
    if lib is None or width <= 0 or height <= 0:
        return None
    if isinstance(gray_u8, np.ndarray):
        if gray_u8.dtype != np.uint8:
            return None
        arr = np.ascontiguousarray(gray_u8)
        if arr.size != int(width) * int(height):
            return None
    else:
        buf = bytes(gray_u8) if (isinstance(gray_u8, memoryview) and not gray_u8.c_contiguous) else gray_u8
        if len(buf) != int(width) * int(height):
            return None
        arr = np.frombuffer(buf, dtype=np.uint8)
    out5 = (ctypes.c_int32 * 5)()
    u8p = ctypes.POINTER(ctypes.c_uint8)
    rc = lib.fs_vimage_detect_ink_bbox_gray(
        arr.ctypes.data_as(u8p), int(width), int(height),
        int(white_threshold), max(1, int(stride)), out5,
    )
    if rc != 0:
        return None
    return (int(out5[0]), int(out5[1]), int(out5[2]), int(out5[3]), int(out5[4]))


def vimage_normalize_faded_rgb(
    rgb_u8: np.ndarray,
    *,
    white_target: float = 248.0,
    do_illum_eq: bool = True,
) -> np.ndarray | None:
    """Run full 3-channel faded archival equalization + dynamic gamma-1.12 LUT via Accelerate `vImage`+NEON."""
    lib = _get_lib()
    if lib is None or rgb_u8.ndim != 3 or rgb_u8.shape[2] != 3 or rgb_u8.dtype != np.uint8:
        return None
    h, w = int(rgb_u8.shape[0]), int(rgb_u8.shape[1])
    arr = np.ascontiguousarray(rgb_u8)
    out = np.empty((h, w, 3), dtype=np.uint8)
    u8p = ctypes.POINTER(ctypes.c_uint8)
    rc = lib.fs_vimage_normalize_faded_rgb(
        arr.ctypes.data_as(u8p), w, h, out.ctypes.data_as(u8p),
        float(white_target), 1 if do_illum_eq else 0,
    )
    return out if rc == 0 else None


def pil_rotate_expand_size(width: int, height: int, angle_deg_ccw: float) -> tuple[int, int]:
    """Compute exact `PIL.Image.rotate(angle_deg_ccw, expand=True)` output `(out_w, out_h)`."""
    w, h = int(width), int(height)
    ang = -math.radians(float(angle_deg_ccw) % 360.0)
    ca = round(math.cos(ang), 15)
    sa = round(math.sin(ang), 15)
    cx, cy = w / 2.0, h / 2.0
    m2 = ca * (-cx) + sa * (-cy) + cx
    m5 = -sa * (-cx) + ca * (-cy) + cy
    xx = (m2, ca * w + m2, ca * w + sa * h + m2, sa * h + m2)
    yy = (m5, -sa * w + m5, -sa * w + ca * h + m5, ca * h + m5)
    return (
        max(1, math.ceil(max(xx)) - math.floor(min(xx))),
        max(1, math.ceil(max(yy)) - math.floor(min(yy))),
    )


def vimage_rotate_rgb(
    rgb_u8: np.ndarray,
    angle_deg_ccw: float,
    *,
    expand: bool = True,
    fill_rgb: tuple[int, int, int] = (255, 255, 255),
) -> np.ndarray | None:
    """Rotate RGB888 counter-clockwise by `angle_deg_ccw` via `vImageRotate_ARGB8888` HQ (`MAE <= 2/255`)."""
    lib = _get_lib()
    if lib is None or rgb_u8.ndim != 3 or rgb_u8.shape[2] != 3 or rgb_u8.dtype != np.uint8:
        return None
    sh, sw = int(rgb_u8.shape[0]), int(rgb_u8.shape[1])
    tw, th = pil_rotate_expand_size(sw, sh, angle_deg_ccw) if expand else (sw, sh)
    arr = np.ascontiguousarray(rgb_u8)
    out = np.empty((th, tw, 3), dtype=np.uint8)
    u8p = ctypes.POINTER(ctypes.c_uint8)
    rc = lib.fs_vimage_rotate_rgb(
        arr.ctypes.data_as(u8p), sw, sh,
        out.ctypes.data_as(u8p), tw, th,
        float(math.radians(float(angle_deg_ccw))),
        int(fill_rgb[0]) & 0xFF, int(fill_rgb[1]) & 0xFF, int(fill_rgb[2]) & 0xFF,
    )
    return out if rc == 0 else None


def vimage_vision_recognize_rgb_cvpb(
    rgb_buf: bytes | bytearray | memoryview | np.ndarray,
    width: int,
    height: int,
    *,
    level_fast: bool = False,
    use_language_correction: bool = True,
    languages: Sequence[str] = ("en-US",),
) -> tuple[list[tuple[str, float, list[float]]], list[tuple[float, float]], int] | None:
    """Run Apple Vision `VNRecognizeTextRequest` via IOSurface-backed 64B-aligned `32BGRA` `CVPixelBuffer` (`sRGB`).

    Eliminates per-page TIFF encoding and avoids CoreGraphics image-cache bloat across multi-worker
    Vision pools while routing through Apple Vision's native hardware IOSurface GPU/ANE scaler.
    """
    lib = _get_lib()
    if lib is None or width <= 0 or height <= 0:
        return None
    arr = _as_rgb_u8_view(rgb_buf, int(width), int(height))
    if arr is None:
        return None
    u8p = ctypes.POINTER(ctypes.c_uint8)
    out_ptr = ctypes.c_void_p()
    rev = ctypes.c_int(0)
    langs_csv = ",".join(str(x) for x in languages).encode("utf-8")
    rc = lib.fs_vision_recognize_cvpb_rgb_json(
        arr.ctypes.data_as(u8p), int(width), int(height),
        1 if level_fast else 0,
        1 if use_language_correction else 0,
        langs_csv,
        ctypes.byref(out_ptr),
        ctypes.byref(rev),
    )
    if rc != 0 or not out_ptr.value:
        if out_ptr.value:
            lib.fs_vimage_free_str(out_ptr)
        return None
    try:
        raw = ctypes.string_at(out_ptr.value).decode("utf-8")
    finally:
        lib.fs_vimage_free_str(out_ptr)
    rows: list[Any] = json.loads(raw)
    dets: list[tuple[str, float, list[float]]] = []
    vecs: list[tuple[float, float]] = []
    for row in rows:
        txt, conf, box, vec = row
        dets.append((str(txt), float(conf), [float(v) for v in box]))
        vecs.append((float(vec[0]), float(vec[1])))
    return dets, vecs, int(rev.value)


__all__ = [
    "pil_rotate_expand_size",
    "vimage_available",
    "vimage_detect_ink_bbox_gray",
    "vimage_detect_ink_bbox_rgb",
    "vimage_normalize_faded_rgb",
    "vimage_resize_rgb_to_chw_f32",
    "vimage_resize_rgb_to_qwen_patches_f32",
    "vimage_resize_rgb_to_u8",
    "vimage_rgb_to_gray_rec601",
    "vimage_rgb_to_small_gray",
    "vimage_rotate_rgb",
    "vimage_vision_recognize_rgb_cvpb",
]
