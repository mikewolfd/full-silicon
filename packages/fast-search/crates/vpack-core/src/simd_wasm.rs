//! Safari-safe `wasm32-simd128` kernels with portable scalar fallbacks.
//!
//! Uses strictly baseline WebAssembly SIMD (`+simd128,-relaxed-simd`) verified
//! clean under `wasm-opt -Oz --enable-simd --disable-relaxed-simd` so Safari
//! `16.4+` and iOS `16.4+` run at full vector speed without relaxed-SIMD traps.
//!
//! All `unsafe` `v128_load` / `v128_store` pointer operations are isolated
//! inside `wasm_impl` behind hoisted slice-length `assert!` checks guarded by
//! `feature = "wasm-simd"` and `#[deny(unsafe_code)]`.

// Rust guideline compliant 2026-02-21

use crate::fp16::f16_bits_to_f32;

/// Number of elements per overflow-free `int8` `i32x4_dot_i16x8` accumulation tile.
///
/// Max tile sum: `256 * 32767 * 127 = 1,065,320,704 < 2^31 - 1` (2.01x margin).
pub const INT8_DOT_TILE: usize = 256;

#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    feature = "wasm-simd"
))]
mod wasm_impl {
    use core::arch::wasm32::{
        f32x4_add, f32x4_extract_lane, f32x4_mul, f32x4_splat, i8x16_swizzle,
        i16x8_extend_high_i8x16, i16x8_extend_low_i8x16, i16x8_splat, i16x8_sub, i32x4_add,
        i32x4_dot_i16x8, i32x4_extract_lane, i32x4_splat, u8x16_add, u8x16_popcnt, u8x16_shr,
        u8x16_splat, u16x8_add, u16x8_extadd_pairwise_u8x16, u16x8_extend_high_u8x16,
        u16x8_extend_low_u8x16, u16x8_splat, u32x4_add, u32x4_extadd_pairwise_u16x8,
        u32x4_extend_high_u16x8, u32x4_extend_low_u16x8, u32x4_extract_lane, u32x4_splat, v128,
        v128_and, v128_load, v128_store, v128_xor,
    };

    /// Loads 16 unaligned bytes from `ptr.add(elem_offset)`.
    ///
    /// # Safety
    /// Caller must ensure at least 16 readable bytes starting at `ptr.add(elem_offset)`.
    #[inline(always)]
    #[expect(
        clippy::inline_always,
        reason = "hot SIMD128 unaligned load primitive must inline under opt-level=z"
    )]
    #[expect(
        unsafe_code,
        reason = "wasm32 v128_load is unaligned and bounds are hoisted above every inner loop"
    )]
    unsafe fn load_v128_at<T>(ptr: *const T, elem_offset: usize) -> v128 {
        // SAFETY: Caller has validated slice bounds covering `elem_offset` plus 16 bytes.
        unsafe { v128_load(ptr.add(elem_offset).cast::<v128>()) }
    }

    /// Stores 16 unaligned bytes to `ptr.add(elem_offset)`.
    ///
    /// # Safety
    /// Caller must ensure at least 16 writable bytes starting at `ptr.add(elem_offset)`.
    #[inline(always)]
    #[expect(
        clippy::inline_always,
        reason = "hot SIMD128 unaligned store primitive must inline under opt-level=z"
    )]
    #[expect(
        unsafe_code,
        reason = "wasm32 v128_store is unaligned and bounds are hoisted above caller"
    )]
    unsafe fn store_v128_at<T>(ptr: *mut T, elem_offset: usize, val: v128) {
        // SAFETY: Caller has validated mutable slice bounds covering `elem_offset` plus 16 bytes.
        unsafe { v128_store(ptr.add(elem_offset).cast::<v128>(), val) }
    }

    #[inline(always)]
    #[expect(
        clippy::inline_always,
        reason = "4-lane horizontal sum must inline under opt-level=z"
    )]
    fn hsum_i32x4(v: v128) -> i32 {
        i32x4_extract_lane::<0>(v)
            + i32x4_extract_lane::<1>(v)
            + i32x4_extract_lane::<2>(v)
            + i32x4_extract_lane::<3>(v)
    }

    #[inline(always)]
    #[expect(
        clippy::inline_always,
        reason = "4-lane horizontal sum must inline under opt-level=z"
    )]
    fn hsum_u32x4(v: v128) -> u32 {
        u32x4_extract_lane::<0>(v)
            + u32x4_extract_lane::<1>(v)
            + u32x4_extract_lane::<2>(v)
            + u32x4_extract_lane::<3>(v)
    }

    #[inline(always)]
    #[expect(
        clippy::inline_always,
        reason = "4-lane horizontal sum must inline under opt-level=z"
    )]
    fn hsum_f32x4(v: v128) -> f32 {
        (f32x4_extract_lane::<0>(v) + f32x4_extract_lane::<1>(v))
            + (f32x4_extract_lane::<2>(v) + f32x4_extract_lane::<3>(v))
    }

    /// Computes exact `i32` dot product for 32D-chunked `osq_4b` / `ecsq_4b`.
    #[inline]
    pub fn osq_4b_dot_i8(q_i8: &[i8], codes: &[u8]) -> i32 {
        let n_chunks = codes.len() / 16;
        assert!(q_i8.len() / 32 >= n_chunks, "osq_4b q_i8 too short");
        let mask0f = u8x16_splat(0x0F);
        let mut a0 = i32x4_splat(0);
        let mut a1 = i32x4_splat(0);
        let cp = codes.as_ptr();
        let qp = q_i8.as_ptr();
        for c in 0..n_chunks {
            #[expect(
                unsafe_code,
                reason = "bounds validated before loop: c < n_chunks covers 16 code bytes and 32 query bytes"
            )]
            // SAFETY: `codes.len() >= n_chunks * 16` and `q_i8.len() >= n_chunks * 32`.
            let (raw, qlo, qhi) = unsafe {
                (
                    load_v128_at(cp, c * 16),
                    load_v128_at(qp, c * 32),
                    load_v128_at(qp, c * 32 + 16),
                )
            };
            let lo = v128_and(raw, mask0f);
            let hi = u8x16_shr(raw, 4);
            a0 = i32x4_add(
                a0,
                i32x4_dot_i16x8(u16x8_extend_low_u8x16(lo), i16x8_extend_low_i8x16(qlo)),
            );
            a0 = i32x4_add(
                a0,
                i32x4_dot_i16x8(u16x8_extend_high_u8x16(lo), i16x8_extend_high_i8x16(qlo)),
            );
            a1 = i32x4_add(
                a1,
                i32x4_dot_i16x8(u16x8_extend_low_u8x16(hi), i16x8_extend_low_i8x16(qhi)),
            );
            a1 = i32x4_add(
                a1,
                i32x4_dot_i16x8(u16x8_extend_high_u8x16(hi), i16x8_extend_high_i8x16(qhi)),
            );
        }
        hsum_i32x4(i32x4_add(a0, a1))
    }

    /// Computes exact `i32` dot product for 1 row of `osq_4b` / `ecsq_4b` against pre-extended `q_i16`.
    #[inline]
    pub fn osq_4b_dot_i16(q_i16: &[i16], codes: &[u8]) -> i32 {
        let n_chunks = codes.len() / 16;
        assert!(q_i16.len() / 32 >= n_chunks, "osq_4b q_i16 too short");
        let mask0f = u8x16_splat(0x0F);
        let mut a0 = i32x4_splat(0);
        let mut a1 = i32x4_splat(0);
        let cp = codes.as_ptr();
        let qp = q_i16.as_ptr();
        for c in 0..n_chunks {
            let qb = c * 32;
            #[expect(
                unsafe_code,
                reason = "bounds validated before loop: c < n_chunks covers 16 code bytes and 32 i16 query elems"
            )]
            // SAFETY: `codes.len() >= n_chunks * 16` and `q_i16.len() >= n_chunks * 32`.
            let (raw, q0, q1, q2, q3) = unsafe {
                (
                    load_v128_at(cp, c * 16),
                    load_v128_at(qp, qb),
                    load_v128_at(qp, qb + 8),
                    load_v128_at(qp, qb + 16),
                    load_v128_at(qp, qb + 24),
                )
            };
            let lo = v128_and(raw, mask0f);
            let hi = u8x16_shr(raw, 4);
            a0 = i32x4_add(a0, i32x4_dot_i16x8(u16x8_extend_low_u8x16(lo), q0));
            a1 = i32x4_add(a1, i32x4_dot_i16x8(u16x8_extend_high_u8x16(lo), q1));
            a0 = i32x4_add(a0, i32x4_dot_i16x8(u16x8_extend_low_u8x16(hi), q2));
            a1 = i32x4_add(a1, i32x4_dot_i16x8(u16x8_extend_high_u8x16(hi), q3));
        }
        hsum_i32x4(i32x4_add(a0, a1))
    }

    /// Computes exact `i32` dot products for 4 `osq_4b` / `ecsq_4b` doc rows sharing pre-extended `q_i16`.
    #[inline]
    #[expect(
        clippy::too_many_lines,
        reason = "unrolled 4-row OSQ-4b SIMD128 kernel keeps q_i16 registers live across 4 docs"
    )]
    pub fn osq_4b_dot_i16_4rows(
        q_i16: &[i16],
        r0: &[u8],
        r1: &[u8],
        r2: &[u8],
        r3: &[u8],
    ) -> [i32; 4] {
        let n_chunks = r0.len() / 16;
        let need_b = n_chunks * 16;
        assert!(
            q_i16.len() / 32 >= n_chunks
                && r1.len() >= need_b
                && r2.len() >= need_b
                && r3.len() >= need_b,
            "osq_4b_dot_i16_4rows slice too short"
        );
        let mask0f = u8x16_splat(0x0F);
        let mut a0 = i32x4_splat(0);
        let mut a1 = i32x4_splat(0);
        let mut a2 = i32x4_splat(0);
        let mut a3 = i32x4_splat(0);
        let qp = q_i16.as_ptr();
        let p0 = r0.as_ptr();
        let p1 = r1.as_ptr();
        let p2 = r2.as_ptr();
        let p3 = r3.as_ptr();

        for c in 0..n_chunks {
            let cb = c * 16;
            let qb = c * 32;
            #[expect(
                unsafe_code,
                reason = "bounds validated before loop for q_i16 and all four doc rows"
            )]
            // SAFETY: All 4 doc rows have >= `n_chunks * 16` bytes and `q_i16` has >= `n_chunks * 32` elements.
            let (q0, q1, q2, q3, d0, d1, d2, d3) = unsafe {
                (
                    load_v128_at(qp, qb),
                    load_v128_at(qp, qb + 8),
                    load_v128_at(qp, qb + 16),
                    load_v128_at(qp, qb + 24),
                    load_v128_at(p0, cb),
                    load_v128_at(p1, cb),
                    load_v128_at(p2, cb),
                    load_v128_at(p3, cb),
                )
            };

            let lo0 = v128_and(d0, mask0f);
            let hi0 = u8x16_shr(d0, 4);
            a0 = i32x4_add(
                a0,
                i32x4_add(
                    i32x4_dot_i16x8(u16x8_extend_low_u8x16(lo0), q0),
                    i32x4_dot_i16x8(u16x8_extend_high_u8x16(lo0), q1),
                ),
            );
            a0 = i32x4_add(
                a0,
                i32x4_add(
                    i32x4_dot_i16x8(u16x8_extend_low_u8x16(hi0), q2),
                    i32x4_dot_i16x8(u16x8_extend_high_u8x16(hi0), q3),
                ),
            );

            let lo1 = v128_and(d1, mask0f);
            let hi1 = u8x16_shr(d1, 4);
            a1 = i32x4_add(
                a1,
                i32x4_add(
                    i32x4_dot_i16x8(u16x8_extend_low_u8x16(lo1), q0),
                    i32x4_dot_i16x8(u16x8_extend_high_u8x16(lo1), q1),
                ),
            );
            a1 = i32x4_add(
                a1,
                i32x4_add(
                    i32x4_dot_i16x8(u16x8_extend_low_u8x16(hi1), q2),
                    i32x4_dot_i16x8(u16x8_extend_high_u8x16(hi1), q3),
                ),
            );

            let lo2 = v128_and(d2, mask0f);
            let hi2 = u8x16_shr(d2, 4);
            a2 = i32x4_add(
                a2,
                i32x4_add(
                    i32x4_dot_i16x8(u16x8_extend_low_u8x16(lo2), q0),
                    i32x4_dot_i16x8(u16x8_extend_high_u8x16(lo2), q1),
                ),
            );
            a2 = i32x4_add(
                a2,
                i32x4_add(
                    i32x4_dot_i16x8(u16x8_extend_low_u8x16(hi2), q2),
                    i32x4_dot_i16x8(u16x8_extend_high_u8x16(hi2), q3),
                ),
            );

            let lo3 = v128_and(d3, mask0f);
            let hi3 = u8x16_shr(d3, 4);
            a3 = i32x4_add(
                a3,
                i32x4_add(
                    i32x4_dot_i16x8(u16x8_extend_low_u8x16(lo3), q0),
                    i32x4_dot_i16x8(u16x8_extend_high_u8x16(lo3), q1),
                ),
            );
            a3 = i32x4_add(
                a3,
                i32x4_add(
                    i32x4_dot_i16x8(u16x8_extend_low_u8x16(hi3), q2),
                    i32x4_dot_i16x8(u16x8_extend_high_u8x16(hi3), q3),
                ),
            );
        }
        [
            hsum_i32x4(a0),
            hsum_i32x4(a1),
            hsum_i32x4(a2),
            hsum_i32x4(a3),
        ]
    }

    /// Computes exact `i32` dot product for 32D-chunked `ntq_4b` using `i8x16.swizzle`.
    #[inline]
    pub fn ntq_4b_dot_i8(q_i8: &[i8], codes: &[u8], lut_i8: &[i8; 16]) -> i32 {
        let n_chunks = codes.len() / 16;
        assert!(q_i8.len() / 32 >= n_chunks, "ntq_4b q_i8 too short");
        let mask0f = u8x16_splat(0x0F);
        #[expect(unsafe_code, reason = "lut_i8 has exact fixed length 16 bytes")]
        // SAFETY: `lut_i8` is `[i8; 16]`, always 16 readable bytes.
        let lut = unsafe { load_v128_at(lut_i8.as_ptr(), 0) };
        let mut a0 = i32x4_splat(0);
        let mut a1 = i32x4_splat(0);
        let cp = codes.as_ptr();
        let qp = q_i8.as_ptr();
        for c in 0..n_chunks {
            #[expect(
                unsafe_code,
                reason = "bounds validated before loop: c < n_chunks covers 16 code bytes and 32 query bytes"
            )]
            // SAFETY: `codes.len() >= n_chunks * 16` and `q_i8.len() >= n_chunks * 32`.
            let (raw, qlo, qhi) = unsafe {
                (
                    load_v128_at(cp, c * 16),
                    load_v128_at(qp, c * 32),
                    load_v128_at(qp, c * 32 + 16),
                )
            };
            let d0 = i8x16_swizzle(lut, v128_and(raw, mask0f));
            let d1 = i8x16_swizzle(lut, u8x16_shr(raw, 4));
            a0 = i32x4_add(
                a0,
                i32x4_dot_i16x8(i16x8_extend_low_i8x16(d0), i16x8_extend_low_i8x16(qlo)),
            );
            a0 = i32x4_add(
                a0,
                i32x4_dot_i16x8(i16x8_extend_high_i8x16(d0), i16x8_extend_high_i8x16(qlo)),
            );
            a1 = i32x4_add(
                a1,
                i32x4_dot_i16x8(i16x8_extend_low_i8x16(d1), i16x8_extend_low_i8x16(qhi)),
            );
            a1 = i32x4_add(
                a1,
                i32x4_dot_i16x8(i16x8_extend_high_i8x16(d1), i16x8_extend_high_i8x16(qhi)),
            );
        }
        hsum_i32x4(i32x4_add(a0, a1))
    }

    #[inline(always)]
    #[expect(
        clippy::inline_always,
        reason = "FastScan block epilogue must inline into block accumulator under opt-level=z"
    )]
    fn add_u16x8_acc_to_u32_32(
        a0: v128,
        a1: v128,
        a2: v128,
        a3: v128,
        first_tile: bool,
        out_acc: &mut [u32; 32],
    ) {
        let p = out_acc.as_mut_ptr();
        #[expect(
            unsafe_code,
            reason = "out_acc is fixed-size [u32; 32] covering 8 consecutive 16-byte stores"
        )]
        // SAFETY: `out_acc` has exact length 32 u32s (128 bytes); offsets 0..28 step 4 stay in bounds.
        unsafe {
            if first_tile {
                store_v128_at(p, 0, u32x4_extend_low_u16x8(a0));
                store_v128_at(p, 4, u32x4_extend_high_u16x8(a0));
                store_v128_at(p, 8, u32x4_extend_low_u16x8(a1));
                store_v128_at(p, 12, u32x4_extend_high_u16x8(a1));
                store_v128_at(p, 16, u32x4_extend_low_u16x8(a2));
                store_v128_at(p, 20, u32x4_extend_high_u16x8(a2));
                store_v128_at(p, 24, u32x4_extend_low_u16x8(a3));
                store_v128_at(p, 28, u32x4_extend_high_u16x8(a3));
            } else {
                store_v128_at(
                    p,
                    0,
                    u32x4_add(load_v128_at(p, 0), u32x4_extend_low_u16x8(a0)),
                );
                store_v128_at(
                    p,
                    4,
                    u32x4_add(load_v128_at(p, 4), u32x4_extend_high_u16x8(a0)),
                );
                store_v128_at(
                    p,
                    8,
                    u32x4_add(load_v128_at(p, 8), u32x4_extend_low_u16x8(a1)),
                );
                store_v128_at(
                    p,
                    12,
                    u32x4_add(load_v128_at(p, 12), u32x4_extend_high_u16x8(a1)),
                );
                store_v128_at(
                    p,
                    16,
                    u32x4_add(load_v128_at(p, 16), u32x4_extend_low_u16x8(a2)),
                );
                store_v128_at(
                    p,
                    20,
                    u32x4_add(load_v128_at(p, 20), u32x4_extend_high_u16x8(a2)),
                );
                store_v128_at(
                    p,
                    24,
                    u32x4_add(load_v128_at(p, 24), u32x4_extend_low_u16x8(a3)),
                );
                store_v128_at(
                    p,
                    28,
                    u32x4_add(load_v128_at(p, 28), u32x4_extend_high_u16x8(a3)),
                );
            }
        }
    }

    /// Accumulates 32-vector `FastScan` LUT block sums (`osq_2b` 7-bit LUT) using `i8x16.swizzle`.
    #[inline]
    pub fn fastscan_block32_u8(bp: &[u8], lut_q: &[u8], n_pairs: usize, out_acc: &mut [u32; 32]) {
        if n_pairs == 0 {
            out_acc.fill(0);
            return;
        }
        assert!(
            bp.len() / 32 >= n_pairs && lut_q.len() / 32 >= n_pairs,
            "fastscan_block32_u8 slice too short"
        );
        let mask0f = u8x16_splat(0x0F);
        let bp_ptr = bp.as_ptr();
        let lut_ptr = lut_q.as_ptr();
        let mut p0 = 0usize;
        while p0 < n_pairs {
            let p1 = (p0 + 256).min(n_pairs);
            let mut a0 = u16x8_splat(0);
            let mut a1 = u16x8_splat(0);
            let mut a2 = u16x8_splat(0);
            let mut a3 = u16x8_splat(0);
            for mp in p0..p1 {
                let off = mp * 32;
                #[expect(
                    unsafe_code,
                    reason = "bounds validated before loop: mp < n_pairs covers 32 bytes in bp and lut_q"
                )]
                // SAFETY: `bp.len() >= n_pairs * 32` and `lut_q.len() >= n_pairs * 32`.
                let (lut_lo, lut_hi, c_lo, c_hi) = unsafe {
                    (
                        load_v128_at(lut_ptr, off),
                        load_v128_at(lut_ptr, off + 16),
                        load_v128_at(bp_ptr, off),
                        load_v128_at(bp_ptr, off + 16),
                    )
                };
                let s01 = u8x16_add(
                    i8x16_swizzle(lut_lo, v128_and(c_lo, mask0f)),
                    i8x16_swizzle(lut_hi, u8x16_shr(c_lo, 4)),
                );
                let s23 = u8x16_add(
                    i8x16_swizzle(lut_lo, v128_and(c_hi, mask0f)),
                    i8x16_swizzle(lut_hi, u8x16_shr(c_hi, 4)),
                );
                a0 = u16x8_add(a0, u16x8_extend_low_u8x16(s01));
                a1 = u16x8_add(a1, u16x8_extend_high_u8x16(s01));
                a2 = u16x8_add(a2, u16x8_extend_low_u8x16(s23));
                a3 = u16x8_add(a3, u16x8_extend_high_u8x16(s23));
            }
            add_u16x8_acc_to_u32_32(a0, a1, a2, a3, p0 == 0, out_acc);
            p0 = p1;
        }
    }

    /// Accumulates 32-vector `FastScan` 6-bit LUT block sums (`QMAX <= 63`, e.g., `pq4d_c16`).
    ///
    /// Pairs 2 subvector bytes (`4` LUT lookups <= `252 <= 255`) in `u8x16` before
    /// widening to `u16x8`, cutting widening ops in half with zero overflow.
    #[inline]
    #[expect(
        clippy::similar_names,
        reason = "paired LUT/code register names follow low/high lane indexing"
    )]
    pub fn fastscan_block32_u8_lut6(
        bp: &[u8],
        lut_q: &[u8],
        n_pairs: usize,
        out_acc: &mut [u32; 32],
    ) {
        if n_pairs == 0 {
            out_acc.fill(0);
            return;
        }
        assert!(
            bp.len() / 32 >= n_pairs && lut_q.len() / 32 >= n_pairs,
            "fastscan_block32_u8_lut6 slice too short"
        );
        let mask0f = u8x16_splat(0x0F);
        let bp_ptr = bp.as_ptr();
        let lut_ptr = lut_q.as_ptr();
        let mut p0 = 0usize;
        while p0 < n_pairs {
            let p1 = (p0 + 512).min(n_pairs);
            let mut a0 = u16x8_splat(0);
            let mut a1 = u16x8_splat(0);
            let mut a2 = u16x8_splat(0);
            let mut a3 = u16x8_splat(0);
            let mut mp = p0;
            while mp + 2 <= p1 {
                let off0 = mp * 32;
                let off1 = off0 + 32;
                #[expect(
                    unsafe_code,
                    reason = "bounds validated before loop: mp + 1 < n_pairs covers 64 bytes in bp and lut_q"
                )]
                // SAFETY: `bp.len() >= n_pairs * 32` and `lut_q.len() >= n_pairs * 32`.
                let (l0a, l0b, c0a, c0b, l1a, l1b, c1a, c1b) = unsafe {
                    (
                        load_v128_at(lut_ptr, off0),
                        load_v128_at(lut_ptr, off0 + 16),
                        load_v128_at(bp_ptr, off0),
                        load_v128_at(bp_ptr, off0 + 16),
                        load_v128_at(lut_ptr, off1),
                        load_v128_at(lut_ptr, off1 + 16),
                        load_v128_at(bp_ptr, off1),
                        load_v128_at(bp_ptr, off1 + 16),
                    )
                };
                let s01 = u8x16_add(
                    u8x16_add(
                        i8x16_swizzle(l0a, v128_and(c0a, mask0f)),
                        i8x16_swizzle(l0b, u8x16_shr(c0a, 4)),
                    ),
                    u8x16_add(
                        i8x16_swizzle(l1a, v128_and(c1a, mask0f)),
                        i8x16_swizzle(l1b, u8x16_shr(c1a, 4)),
                    ),
                );
                let s23 = u8x16_add(
                    u8x16_add(
                        i8x16_swizzle(l0a, v128_and(c0b, mask0f)),
                        i8x16_swizzle(l0b, u8x16_shr(c0b, 4)),
                    ),
                    u8x16_add(
                        i8x16_swizzle(l1a, v128_and(c1b, mask0f)),
                        i8x16_swizzle(l1b, u8x16_shr(c1b, 4)),
                    ),
                );
                a0 = u16x8_add(a0, u16x8_extend_low_u8x16(s01));
                a1 = u16x8_add(a1, u16x8_extend_high_u8x16(s01));
                a2 = u16x8_add(a2, u16x8_extend_low_u8x16(s23));
                a3 = u16x8_add(a3, u16x8_extend_high_u8x16(s23));
                mp += 2;
            }
            if mp < p1 {
                let off = mp * 32;
                #[expect(
                    unsafe_code,
                    reason = "bounds validated before loop: mp < n_pairs covers 32 bytes in bp and lut_q"
                )]
                // SAFETY: `bp.len() >= n_pairs * 32` and `lut_q.len() >= n_pairs * 32`.
                let (lut_lo, lut_hi, c_lo, c_hi) = unsafe {
                    (
                        load_v128_at(lut_ptr, off),
                        load_v128_at(lut_ptr, off + 16),
                        load_v128_at(bp_ptr, off),
                        load_v128_at(bp_ptr, off + 16),
                    )
                };
                let s01 = u8x16_add(
                    i8x16_swizzle(lut_lo, v128_and(c_lo, mask0f)),
                    i8x16_swizzle(lut_hi, u8x16_shr(c_lo, 4)),
                );
                let s23 = u8x16_add(
                    i8x16_swizzle(lut_lo, v128_and(c_hi, mask0f)),
                    i8x16_swizzle(lut_hi, u8x16_shr(c_hi, 4)),
                );
                a0 = u16x8_add(a0, u16x8_extend_low_u8x16(s01));
                a1 = u16x8_add(a1, u16x8_extend_high_u8x16(s01));
                a2 = u16x8_add(a2, u16x8_extend_low_u8x16(s23));
                a3 = u16x8_add(a3, u16x8_extend_high_u8x16(s23));
            }
            add_u16x8_acc_to_u32_32(a0, a1, a2, a3, p0 == 0, out_acc);
            p0 = p1;
        }
    }

    /// Computes Hamming distance (`popcnt(a ^ b)`) over `u32` word slices via `u8x16.popcnt`.
    #[inline]
    pub fn xor_popcnt_u32(a: &[u32], b: &[u32]) -> u32 {
        let n = a.len().min(b.len());
        let chunks = n / 4;
        let mut acc = u32x4_splat(0);
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        for c in 0..chunks {
            #[expect(
                unsafe_code,
                reason = "bounds bounded by chunks = min(a.len(), b.len()) / 4"
            )]
            // SAFETY: `c * 4 + 4 <= n <= min(a.len(), b.len())`.
            let (va, vb) = unsafe { (load_v128_at(ap, c * 4), load_v128_at(bp, c * 4)) };
            let p8 = u8x16_popcnt(v128_xor(va, vb));
            let p16 = u16x8_extadd_pairwise_u8x16(p8);
            acc = u32x4_add(acc, u32x4_extadd_pairwise_u16x8(p16));
        }
        let mut total = hsum_u32x4(acc);
        for i in (chunks * 4)..n {
            total += (a[i] ^ b[i]).count_ones();
        }
        total
    }

    /// Computes Hamming distances for 4 doc rows against one query word slice simultaneously.
    #[inline]
    #[expect(
        clippy::similar_names,
        clippy::too_many_lines,
        reason = "unrolled 256D fast path plus general 4-doc popcnt SIMD128 kernel"
    )]
    pub fn xor_popcnt_u32_4docs(
        q: &[u32],
        d0: &[u32],
        d1: &[u32],
        d2: &[u32],
        d3: &[u32],
    ) -> [u32; 4] {
        let n = q.len();
        assert!(
            d0.len() >= n && d1.len() >= n && d2.len() >= n && d3.len() >= n,
            "xor_popcnt_u32_4docs slice too short"
        );
        let qp = q.as_ptr();
        let p0 = d0.as_ptr();
        let p1 = d1.as_ptr();
        let p2 = d2.as_ptr();
        let p3 = d3.as_ptr();
        if n == 8 {
            #[expect(
                unsafe_code,
                reason = "bounds validated above: n == 8 covers offsets 0 and 4 (32 bytes) in all 5 slices"
            )]
            // SAFETY: All five slices have length >= 8 u32s (32 bytes).
            let (qa, qb, d0a, d0b, d1a, d1b, d2a, d2b, d3a, d3b) = unsafe {
                (
                    load_v128_at(qp, 0),
                    load_v128_at(qp, 4),
                    load_v128_at(p0, 0),
                    load_v128_at(p0, 4),
                    load_v128_at(p1, 0),
                    load_v128_at(p1, 4),
                    load_v128_at(p2, 0),
                    load_v128_at(p2, 4),
                    load_v128_at(p3, 0),
                    load_v128_at(p3, 4),
                )
            };
            let s0 = u16x8_extadd_pairwise_u8x16(u8x16_add(
                u8x16_popcnt(v128_xor(qa, d0a)),
                u8x16_popcnt(v128_xor(qb, d0b)),
            ));
            let s1 = u16x8_extadd_pairwise_u8x16(u8x16_add(
                u8x16_popcnt(v128_xor(qa, d1a)),
                u8x16_popcnt(v128_xor(qb, d1b)),
            ));
            let s2 = u16x8_extadd_pairwise_u8x16(u8x16_add(
                u8x16_popcnt(v128_xor(qa, d2a)),
                u8x16_popcnt(v128_xor(qb, d2b)),
            ));
            let s3 = u16x8_extadd_pairwise_u8x16(u8x16_add(
                u8x16_popcnt(v128_xor(qa, d3a)),
                u8x16_popcnt(v128_xor(qb, d3b)),
            ));
            return [
                hsum_u32x4(u32x4_extadd_pairwise_u16x8(s0)),
                hsum_u32x4(u32x4_extadd_pairwise_u16x8(s1)),
                hsum_u32x4(u32x4_extadd_pairwise_u16x8(s2)),
                hsum_u32x4(u32x4_extadd_pairwise_u16x8(s3)),
            ];
        }
        let chunks = n / 4;
        let mut a0 = u32x4_splat(0);
        let mut a1 = u32x4_splat(0);
        let mut a2 = u32x4_splat(0);
        let mut a3 = u32x4_splat(0);
        for c in 0..chunks {
            let off = c * 4;
            #[expect(
                unsafe_code,
                reason = "bounds validated before loop for q and all four doc slices"
            )]
            // SAFETY: `off + 4 <= n` and all five slices have length >= `n`.
            let (vq, v0, v1, v2, v3) = unsafe {
                (
                    load_v128_at(qp, off),
                    load_v128_at(p0, off),
                    load_v128_at(p1, off),
                    load_v128_at(p2, off),
                    load_v128_at(p3, off),
                )
            };
            a0 = u32x4_add(
                a0,
                u32x4_extadd_pairwise_u16x8(u16x8_extadd_pairwise_u8x16(u8x16_popcnt(v128_xor(
                    vq, v0,
                )))),
            );
            a1 = u32x4_add(
                a1,
                u32x4_extadd_pairwise_u16x8(u16x8_extadd_pairwise_u8x16(u8x16_popcnt(v128_xor(
                    vq, v1,
                )))),
            );
            a2 = u32x4_add(
                a2,
                u32x4_extadd_pairwise_u16x8(u16x8_extadd_pairwise_u8x16(u8x16_popcnt(v128_xor(
                    vq, v2,
                )))),
            );
            a3 = u32x4_add(
                a3,
                u32x4_extadd_pairwise_u16x8(u16x8_extadd_pairwise_u8x16(u8x16_popcnt(v128_xor(
                    vq, v3,
                )))),
            );
        }
        let mut res = [
            hsum_u32x4(a0),
            hsum_u32x4(a1),
            hsum_u32x4(a2),
            hsum_u32x4(a3),
        ];
        for i in (chunks * 4)..n {
            let qi = q[i];
            res[0] += (qi ^ d0[i]).count_ones();
            res[1] += (qi ^ d1[i]).count_ones();
            res[2] += (qi ^ d2[i]).count_ones();
            res[3] += (qi ^ d3[i]).count_ones();
        }
        res
    }

    /// Computes 4-plane `RaBitQ` XOR popcount simultaneously for one document row.
    #[inline]
    pub fn xor_popcnt_4planes_u32(
        doc: &[u32],
        q0: &[u32],
        q1: &[u32],
        q2: &[u32],
        q3: &[u32],
    ) -> [u32; 4] {
        xor_popcnt_u32_4docs(doc, q0, q1, q2, q3)
    }

    /// Computes 4 tokens x 2 weight rows of overflow-free tiled `i16 x i8 -> i64` dot products.
    ///
    /// Keeps peak live `v128` registers at 19 (8 accumulators + 8 `x` halves + 3 `w` regs),
    /// avoiding NEON register spills in V8 `TurboFan` while cutting weight loads and `i16x8.extend`
    /// operations by `4x`.
    #[inline]
    #[expect(
        clippy::similar_names,
        clippy::too_many_lines,
        reason = "4x2 register-tiled SIMD128 micro-kernel uses standard low/high lane names"
    )]
    pub fn dot_i16_i8_4tok_2rows_tiled(x_rows: [&[i16]; 4], w_rows: [&[i8]; 2]) -> [[i64; 2]; 4] {
        let cols = x_rows[0].len();
        assert!(
            x_rows[1].len() >= cols
                && x_rows[2].len() >= cols
                && x_rows[3].len() >= cols
                && w_rows[0].len() >= cols
                && w_rows[1].len() >= cols,
            "dot_i16_i8_4tok_2rows_tiled slice too short"
        );
        let mut tot = [[0i64; 2]; 4];
        let xp0 = x_rows[0].as_ptr();
        let xp1 = x_rows[1].as_ptr();
        let xp2 = x_rows[2].as_ptr();
        let xp3 = x_rows[3].as_ptr();
        let wp0 = w_rows[0].as_ptr();
        let wp1 = w_rows[1].as_ptr();

        let mut k0 = 0usize;
        while k0 < cols {
            let k1 = (k0 + super::INT8_DOT_TILE).min(cols);
            let mut c00 = i32x4_splat(0);
            let mut c01 = i32x4_splat(0);
            let mut c10 = i32x4_splat(0);
            let mut c11 = i32x4_splat(0);
            let mut c20 = i32x4_splat(0);
            let mut c21 = i32x4_splat(0);
            let mut c30 = i32x4_splat(0);
            let mut c31 = i32x4_splat(0);

            let mut k = k0;
            while k + 16 <= k1 {
                #[expect(
                    unsafe_code,
                    reason = "bounds validated before loop: k + 16 <= cols for all x and w rows"
                )]
                // SAFETY: All 4 `x_rows` and 2 `w_rows` have >= `cols` elements and `k + 16 <= cols`.
                let (x0l, x0h, x1l, x1h, x2l, x2h, x3l, x3h, w0) = unsafe {
                    (
                        load_v128_at(xp0, k),
                        load_v128_at(xp0, k + 8),
                        load_v128_at(xp1, k),
                        load_v128_at(xp1, k + 8),
                        load_v128_at(xp2, k),
                        load_v128_at(xp2, k + 8),
                        load_v128_at(xp3, k),
                        load_v128_at(xp3, k + 8),
                        load_v128_at(wp0, k),
                    )
                };

                let w0l = i16x8_extend_low_i8x16(w0);
                let w0h = i16x8_extend_high_i8x16(w0);
                c00 = i32x4_add(
                    c00,
                    i32x4_add(i32x4_dot_i16x8(x0l, w0l), i32x4_dot_i16x8(x0h, w0h)),
                );
                c10 = i32x4_add(
                    c10,
                    i32x4_add(i32x4_dot_i16x8(x1l, w0l), i32x4_dot_i16x8(x1h, w0h)),
                );
                c20 = i32x4_add(
                    c20,
                    i32x4_add(i32x4_dot_i16x8(x2l, w0l), i32x4_dot_i16x8(x2h, w0h)),
                );
                c30 = i32x4_add(
                    c30,
                    i32x4_add(i32x4_dot_i16x8(x3l, w0l), i32x4_dot_i16x8(x3h, w0h)),
                );

                #[expect(
                    unsafe_code,
                    reason = "bounds validated before loop: k + 16 <= cols for w1"
                )]
                // SAFETY: `w_rows[1].len() >= cols` and `k + 16 <= cols`.
                let w1 = unsafe { load_v128_at(wp1, k) };
                let w1l = i16x8_extend_low_i8x16(w1);
                let w1h = i16x8_extend_high_i8x16(w1);
                c01 = i32x4_add(
                    c01,
                    i32x4_add(i32x4_dot_i16x8(x0l, w1l), i32x4_dot_i16x8(x0h, w1h)),
                );
                c11 = i32x4_add(
                    c11,
                    i32x4_add(i32x4_dot_i16x8(x1l, w1l), i32x4_dot_i16x8(x1h, w1h)),
                );
                c21 = i32x4_add(
                    c21,
                    i32x4_add(i32x4_dot_i16x8(x2l, w1l), i32x4_dot_i16x8(x2h, w1h)),
                );
                c31 = i32x4_add(
                    c31,
                    i32x4_add(i32x4_dot_i16x8(x3l, w1l), i32x4_dot_i16x8(x3h, w1h)),
                );

                k += 16;
            }

            let mut s = [
                [hsum_i32x4(c00), hsum_i32x4(c01)],
                [hsum_i32x4(c10), hsum_i32x4(c11)],
                [hsum_i32x4(c20), hsum_i32x4(c21)],
                [hsum_i32x4(c30), hsum_i32x4(c31)],
            ];
            while k < k1 {
                let wv0 = i32::from(w_rows[0][k]);
                let wv1 = i32::from(w_rows[1][k]);
                for (st, xr) in s.iter_mut().zip(x_rows.iter()) {
                    let xv = i32::from(xr[k]);
                    st[0] += xv * wv0;
                    st[1] += xv * wv1;
                }
                k += 1;
            }
            for (tt, st) in tot.iter_mut().zip(s.iter()) {
                tt[0] += i64::from(st[0]);
                tt[1] += i64::from(st[1]);
            }
            k0 = k1;
        }
        tot
    }

    /// Computes 4 rows of overflow-free tiled `i16 x i8 -> i64` dot products simultaneously.
    #[inline]
    pub fn dot_i16_i8_4rows_tiled(
        x_i16: &[i16],
        w0: &[i8],
        w1: &[i8],
        w2: &[i8],
        w3: &[i8],
    ) -> [i64; 4] {
        let cols = x_i16.len();
        assert!(
            w0.len() >= cols && w1.len() >= cols && w2.len() >= cols && w3.len() >= cols,
            "dot_i16_i8_4rows_tiled slice too short"
        );
        let mut t0 = 0i64;
        let mut t1 = 0i64;
        let mut t2 = 0i64;
        let mut t3 = 0i64;
        let xp = x_i16.as_ptr();
        let p0 = w0.as_ptr();
        let p1 = w1.as_ptr();
        let p2 = w2.as_ptr();
        let p3 = w3.as_ptr();
        let mut k0 = 0usize;
        while k0 < cols {
            let k1 = (k0 + super::INT8_DOT_TILE).min(cols);
            let mut a0 = i32x4_splat(0);
            let mut a1 = i32x4_splat(0);
            let mut a2 = i32x4_splat(0);
            let mut a3 = i32x4_splat(0);
            let mut k = k0;
            while k + 16 <= k1 {
                #[expect(
                    unsafe_code,
                    reason = "bounds validated before loop: k + 16 <= cols for x and w0..w3"
                )]
                // SAFETY: `x_i16` and `w0..w3` all have length >= `cols`, and `k + 16 <= cols`.
                let (x_lo, x_hi, v0, v1, v2, v3) = unsafe {
                    (
                        load_v128_at(xp, k),
                        load_v128_at(xp, k + 8),
                        load_v128_at(p0, k),
                        load_v128_at(p1, k),
                        load_v128_at(p2, k),
                        load_v128_at(p3, k),
                    )
                };
                a0 = i32x4_add(
                    a0,
                    i32x4_add(
                        i32x4_dot_i16x8(x_lo, i16x8_extend_low_i8x16(v0)),
                        i32x4_dot_i16x8(x_hi, i16x8_extend_high_i8x16(v0)),
                    ),
                );
                a1 = i32x4_add(
                    a1,
                    i32x4_add(
                        i32x4_dot_i16x8(x_lo, i16x8_extend_low_i8x16(v1)),
                        i32x4_dot_i16x8(x_hi, i16x8_extend_high_i8x16(v1)),
                    ),
                );
                a2 = i32x4_add(
                    a2,
                    i32x4_add(
                        i32x4_dot_i16x8(x_lo, i16x8_extend_low_i8x16(v2)),
                        i32x4_dot_i16x8(x_hi, i16x8_extend_high_i8x16(v2)),
                    ),
                );
                a3 = i32x4_add(
                    a3,
                    i32x4_add(
                        i32x4_dot_i16x8(x_lo, i16x8_extend_low_i8x16(v3)),
                        i32x4_dot_i16x8(x_hi, i16x8_extend_high_i8x16(v3)),
                    ),
                );
                k += 16;
            }
            let mut s0 = hsum_i32x4(a0);
            let mut s1 = hsum_i32x4(a1);
            let mut s2 = hsum_i32x4(a2);
            let mut s3 = hsum_i32x4(a3);
            while k < k1 {
                let xv = i32::from(x_i16[k]);
                s0 += xv * i32::from(w0[k]);
                s1 += xv * i32::from(w1[k]);
                s2 += xv * i32::from(w2[k]);
                s3 += xv * i32::from(w3[k]);
                k += 1;
            }
            t0 += i64::from(s0);
            t1 += i64::from(s1);
            t2 += i64::from(s2);
            t3 += i64::from(s3);
            k0 = k1;
        }
        [t0, t1, t2, t3]
    }

    /// Computes a single row of overflow-free tiled `i16 x i8 -> i64` dot product.
    #[inline]
    pub fn dot_i16_i8_tiled(x_i16: &[i16], w: &[i8]) -> i64 {
        let cols = x_i16.len();
        assert!(w.len() >= cols, "dot_i16_i8_tiled slice too short");
        let mut total = 0i64;
        let xp = x_i16.as_ptr();
        let wp = w.as_ptr();
        let mut k0 = 0usize;
        while k0 < cols {
            let k1 = (k0 + super::INT8_DOT_TILE).min(cols);
            let mut acc = i32x4_splat(0);
            let mut k = k0;
            while k + 16 <= k1 {
                #[expect(unsafe_code, reason = "bounds validated before loop: k + 16 <= cols")]
                // SAFETY: `x_i16` and `w` have length >= `cols`, and `k + 16 <= cols`.
                let (x_lo, x_hi, v) = unsafe {
                    (
                        load_v128_at(xp, k),
                        load_v128_at(xp, k + 8),
                        load_v128_at(wp, k),
                    )
                };
                acc = i32x4_add(
                    acc,
                    i32x4_add(
                        i32x4_dot_i16x8(x_lo, i16x8_extend_low_i8x16(v)),
                        i32x4_dot_i16x8(x_hi, i16x8_extend_high_i8x16(v)),
                    ),
                );
                k += 16;
            }
            let mut s = hsum_i32x4(acc);
            while k < k1 {
                s += i32::from(x_i16[k]) * i32::from(w[k]);
                k += 1;
            }
            total += i64::from(s);
            k0 = k1;
        }
        total
    }

    /// Computes one 64-element `split32_pair` `int4_g64` group dot product against 15-bit `x_i16[0..64]`.
    #[inline]
    pub fn dot_i16_int4_group64(x_g: &[i16], w_g32: &[u8]) -> i32 {
        assert!(
            x_g.len() >= 64 && w_g32.len() >= 32,
            "dot_i16_int4_group64 slice too short"
        );
        let mask0f = u8x16_splat(0x0F);
        let bias8 = i16x8_splat(8);
        let xp = x_g.as_ptr();
        let wp = w_g32.as_ptr();
        #[expect(
            unsafe_code,
            reason = "bounds validated above: x_g.len() >= 64 and w_g32.len() >= 32"
        )]
        // SAFETY: `x_g` has >= 64 i16s and `w_g32` has >= 32 u8s.
        let (b0, b1, x0, x1, x2, x3, x4, x5, x6, x7) = unsafe {
            (
                load_v128_at(wp, 0),
                load_v128_at(wp, 16),
                load_v128_at(xp, 0),
                load_v128_at(xp, 8),
                load_v128_at(xp, 16),
                load_v128_at(xp, 24),
                load_v128_at(xp, 32),
                load_v128_at(xp, 40),
                load_v128_at(xp, 48),
                load_v128_at(xp, 56),
            )
        };

        let lo0 = v128_and(b0, mask0f);
        let hi0 = u8x16_shr(b0, 4);
        let lo1 = v128_and(b1, mask0f);
        let hi1 = u8x16_shr(b1, 4);

        let mut acc0 = i32x4_dot_i16x8(x0, i16x8_sub(u16x8_extend_low_u8x16(lo0), bias8));
        let mut acc1 = i32x4_dot_i16x8(x1, i16x8_sub(u16x8_extend_high_u8x16(lo0), bias8));
        acc0 = i32x4_add(
            acc0,
            i32x4_dot_i16x8(x2, i16x8_sub(u16x8_extend_low_u8x16(lo1), bias8)),
        );
        acc1 = i32x4_add(
            acc1,
            i32x4_dot_i16x8(x3, i16x8_sub(u16x8_extend_high_u8x16(lo1), bias8)),
        );
        acc0 = i32x4_add(
            acc0,
            i32x4_dot_i16x8(x4, i16x8_sub(u16x8_extend_low_u8x16(hi0), bias8)),
        );
        acc1 = i32x4_add(
            acc1,
            i32x4_dot_i16x8(x5, i16x8_sub(u16x8_extend_high_u8x16(hi0), bias8)),
        );
        acc0 = i32x4_add(
            acc0,
            i32x4_dot_i16x8(x6, i16x8_sub(u16x8_extend_low_u8x16(hi1), bias8)),
        );
        acc1 = i32x4_add(
            acc1,
            i32x4_dot_i16x8(x7, i16x8_sub(u16x8_extend_high_u8x16(hi1), bias8)),
        );
        hsum_i32x4(i32x4_add(acc0, acc1))
    }

    /// Computes 4 rows of `int4_g64` (`split32_pair`) matrix-vector product, sharing `x_i16` loads.
    #[inline]
    #[expect(
        clippy::cast_precision_loss,
        reason = "64-element group dot is <= 1.68e7, exact in f32 mantissa"
    )]
    pub fn dot_i16_int4_g64_4rows(
        x_i16: &[i16],
        x_scale: f32,
        w_rows: [&[u8]; 4],
        s_rows: [&[f32]; 4],
    ) -> [f32; 4] {
        let ng = x_i16.len() / 64;
        assert!(
            w_rows[0].len() / 32 >= ng
                && w_rows[1].len() / 32 >= ng
                && w_rows[2].len() / 32 >= ng
                && w_rows[3].len() / 32 >= ng
                && s_rows[0].len() >= ng
                && s_rows[1].len() >= ng
                && s_rows[2].len() >= ng
                && s_rows[3].len() >= ng,
            "dot_i16_int4_g64_4rows slice too short"
        );
        let mask0f = u8x16_splat(0x0F);
        let bias8 = i16x8_splat(8);
        let xp = x_i16.as_ptr();
        let mut y = [0.0_f32; 4];

        for gi in 0..ng {
            let xoff = gi * 64;
            #[expect(
                unsafe_code,
                reason = "bounds validated before loop: gi < ng covers 64 i16s"
            )]
            // SAFETY: `x_i16.len() >= ng * 64` and `gi < ng`.
            let (x0, x1, x2, x3, x4, x5, x6, x7) = unsafe {
                (
                    load_v128_at(xp, xoff),
                    load_v128_at(xp, xoff + 8),
                    load_v128_at(xp, xoff + 16),
                    load_v128_at(xp, xoff + 24),
                    load_v128_at(xp, xoff + 32),
                    load_v128_at(xp, xoff + 40),
                    load_v128_at(xp, xoff + 48),
                    load_v128_at(xp, xoff + 56),
                )
            };
            let woff = gi * 32;

            for r in 0..4 {
                let wp = w_rows[r].as_ptr();
                #[expect(
                    unsafe_code,
                    reason = "bounds validated before loop: gi < ng covers 32 weight bytes"
                )]
                // SAFETY: `w_rows[r].len() >= ng * 32` and `gi < ng`.
                let (b0, b1) = unsafe { (load_v128_at(wp, woff), load_v128_at(wp, woff + 16)) };
                let lo0 = v128_and(b0, mask0f);
                let hi0 = u8x16_shr(b0, 4);
                let lo1 = v128_and(b1, mask0f);
                let hi1 = u8x16_shr(b1, 4);

                let mut a0 = i32x4_dot_i16x8(x0, i16x8_sub(u16x8_extend_low_u8x16(lo0), bias8));
                let mut a1 = i32x4_dot_i16x8(x1, i16x8_sub(u16x8_extend_high_u8x16(lo0), bias8));
                a0 = i32x4_add(
                    a0,
                    i32x4_dot_i16x8(x2, i16x8_sub(u16x8_extend_low_u8x16(lo1), bias8)),
                );
                a1 = i32x4_add(
                    a1,
                    i32x4_dot_i16x8(x3, i16x8_sub(u16x8_extend_high_u8x16(lo1), bias8)),
                );
                a0 = i32x4_add(
                    a0,
                    i32x4_dot_i16x8(x4, i16x8_sub(u16x8_extend_low_u8x16(hi0), bias8)),
                );
                a1 = i32x4_add(
                    a1,
                    i32x4_dot_i16x8(x5, i16x8_sub(u16x8_extend_high_u8x16(hi0), bias8)),
                );
                a0 = i32x4_add(
                    a0,
                    i32x4_dot_i16x8(x6, i16x8_sub(u16x8_extend_low_u8x16(hi1), bias8)),
                );
                a1 = i32x4_add(
                    a1,
                    i32x4_dot_i16x8(x7, i16x8_sub(u16x8_extend_high_u8x16(hi1), bias8)),
                );
                let g_dot = hsum_i32x4(i32x4_add(a0, a1));
                y[r] += (g_dot as f32) * (x_scale * s_rows[r][gi]);
            }
        }
        y
    }

    /// Computes `f32` dot product using `f32x4` SIMD lanes.
    #[inline]
    pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        let mut s0 = f32x4_splat(0.0);
        let mut s1 = f32x4_splat(0.0);
        let mut i = 0usize;
        while i + 8 <= n {
            #[expect(
                unsafe_code,
                reason = "bounds checked by i + 8 <= n <= min(a.len(), b.len())"
            )]
            // SAFETY: `i + 8 <= n <= min(a.len(), b.len())`.
            let (a0, b0, a1, b1) = unsafe {
                (
                    load_v128_at(ap, i),
                    load_v128_at(bp, i),
                    load_v128_at(ap, i + 4),
                    load_v128_at(bp, i + 4),
                )
            };
            s0 = f32x4_add(s0, f32x4_mul(a0, b0));
            s1 = f32x4_add(s1, f32x4_mul(a1, b1));
            i += 8;
        }
        let mut acc = hsum_f32x4(f32x4_add(s0, s1));
        while i < n {
            acc += a[i] * b[i];
            i += 1;
        }
        acc
    }
}

/// Computes exact `i32` dot product for 32D-chunked `osq_4b` / `ecsq_4b`.
#[must_use]
#[inline]
pub fn osq_4b_dot_i8(q_i8: &[i8], codes: &[u8]) -> i32 {
    #[cfg(all(
        target_arch = "wasm32",
        target_feature = "simd128",
        feature = "wasm-simd"
    ))]
    {
        wasm_impl::osq_4b_dot_i8(q_i8, codes)
    }
    #[cfg(not(all(
        target_arch = "wasm32",
        target_feature = "simd128",
        feature = "wasm-simd"
    )))]
    {
        let n_chunks = codes.len() / 16;
        let mut acc = 0i32;
        for c in 0..n_chunks {
            let rp = &codes[c * 16..(c + 1) * 16];
            let ql = &q_i8[c * 32..c * 32 + 16];
            let qh = &q_i8[c * 32 + 16..c * 32 + 32];
            for lane in 0..16 {
                let b = rp[lane];
                acc += i32::from(b & 0x0F) * i32::from(ql[lane]);
                acc += i32::from(b >> 4) * i32::from(qh[lane]);
            }
        }
        acc
    }
}

/// Computes exact `i32` dot product for 1 row of `osq_4b` / `ecsq_4b` against pre-extended `q_i16`.
#[must_use]
#[inline]
pub fn osq_4b_dot_i16(q_i16: &[i16], codes: &[u8]) -> i32 {
    #[cfg(feature = "native-simd")]
    if let Some(result) = crate::native::osq4(q_i16, codes) {
        return result;
    }
    #[cfg(all(
        target_arch = "wasm32",
        target_feature = "simd128",
        feature = "wasm-simd"
    ))]
    {
        wasm_impl::osq_4b_dot_i16(q_i16, codes)
    }
    #[cfg(not(all(
        target_arch = "wasm32",
        target_feature = "simd128",
        feature = "wasm-simd"
    )))]
    {
        let n_chunks = codes.len() / 16;
        let mut acc = 0i32;
        for c in 0..n_chunks {
            let rp = &codes[c * 16..(c + 1) * 16];
            let ql = &q_i16[c * 32..c * 32 + 16];
            let qh = &q_i16[c * 32 + 16..c * 32 + 32];
            for lane in 0..16 {
                let b = rp[lane];
                acc += i32::from(b & 0x0F) * i32::from(ql[lane]);
                acc += i32::from(b >> 4) * i32::from(qh[lane]);
            }
        }
        acc
    }
}

/// Computes exact `i32` dot products for 4 `osq_4b` / `ecsq_4b` doc rows sharing pre-extended `q_i16`.
#[must_use]
#[inline]
pub fn osq_4b_dot_i16_4rows(q_i16: &[i16], r0: &[u8], r1: &[u8], r2: &[u8], r3: &[u8]) -> [i32; 4] {
    #[cfg(all(
        target_arch = "wasm32",
        target_feature = "simd128",
        feature = "wasm-simd"
    ))]
    {
        wasm_impl::osq_4b_dot_i16_4rows(q_i16, r0, r1, r2, r3)
    }
    #[cfg(not(all(
        target_arch = "wasm32",
        target_feature = "simd128",
        feature = "wasm-simd"
    )))]
    {
        [
            osq_4b_dot_i16(q_i16, r0),
            osq_4b_dot_i16(q_i16, r1),
            osq_4b_dot_i16(q_i16, r2),
            osq_4b_dot_i16(q_i16, r3),
        ]
    }
}

/// Computes exact `i32` dot product for 32D-chunked `ntq_4b` using a 16-entry `i8` LUT.
#[must_use]
#[inline]
pub fn ntq_4b_dot_i8(q_i8: &[i8], codes: &[u8], lut_i8: &[i8; 16]) -> i32 {
    #[cfg(all(
        target_arch = "wasm32",
        target_feature = "simd128",
        feature = "wasm-simd"
    ))]
    {
        wasm_impl::ntq_4b_dot_i8(q_i8, codes, lut_i8)
    }
    #[cfg(not(all(
        target_arch = "wasm32",
        target_feature = "simd128",
        feature = "wasm-simd"
    )))]
    {
        let n_chunks = codes.len() / 16;
        let mut acc = 0i32;
        for c in 0..n_chunks {
            let rp = &codes[c * 16..(c + 1) * 16];
            let ql = &q_i8[c * 32..c * 32 + 16];
            let qh = &q_i8[c * 32 + 16..c * 32 + 32];
            for lane in 0..16 {
                let b = rp[lane];
                acc += i32::from(lut_i8[usize::from(b & 0x0F)]) * i32::from(ql[lane]);
                acc += i32::from(lut_i8[usize::from(b >> 4)]) * i32::from(qh[lane]);
            }
        }
        acc
    }
}

/// Accumulates 32-vector `FastScan` LUT block sums for `osq_2b` (7-bit LUT).
#[inline]
pub fn fastscan_block32_u8(bp: &[u8], lut_q: &[u8], n_pairs: usize, out_acc: &mut [u32; 32]) {
    #[cfg(feature = "native-simd")]
    if let Some(result) = crate::native::fastscan(bp, lut_q, n_pairs) {
        *out_acc = result;
        return;
    }
    #[cfg(all(
        target_arch = "wasm32",
        target_feature = "simd128",
        feature = "wasm-simd"
    ))]
    {
        wasm_impl::fastscan_block32_u8(bp, lut_q, n_pairs, out_acc);
    }
    #[cfg(not(all(
        target_arch = "wasm32",
        target_feature = "simd128",
        feature = "wasm-simd"
    )))]
    {
        out_acc.fill(0);
        for mp in 0..n_pairs {
            let lut_lo = &lut_q[(2 * mp) * 16..(2 * mp + 1) * 16];
            let lut_hi = &lut_q[(2 * mp + 1) * 16..(2 * mp + 2) * 16];
            let row = &bp[mp * 32..(mp + 1) * 32];
            for j in 0..32 {
                let c = row[j];
                out_acc[j] += u32::from(lut_lo[usize::from(c & 0x0F)])
                    + u32::from(lut_hi[usize::from(c >> 4)]);
            }
        }
    }
}

/// Accumulates 32-vector `FastScan` 6-bit LUT block sums (`QMAX <= 63`, e.g., `pq4d_c16`).
#[inline]
pub fn fastscan_block32_u8_lut6(bp: &[u8], lut_q: &[u8], n_pairs: usize, out_acc: &mut [u32; 32]) {
    #[cfg(all(
        target_arch = "wasm32",
        target_feature = "simd128",
        feature = "wasm-simd"
    ))]
    {
        wasm_impl::fastscan_block32_u8_lut6(bp, lut_q, n_pairs, out_acc);
    }
    #[cfg(not(all(
        target_arch = "wasm32",
        target_feature = "simd128",
        feature = "wasm-simd"
    )))]
    {
        fastscan_block32_u8(bp, lut_q, n_pairs, out_acc);
    }
}

/// Computes `sum(popcnt(a[i] ^ b[i]))` over `u32` word slices.
#[must_use]
#[inline]
pub fn xor_popcnt_u32(a: &[u32], b: &[u32]) -> u32 {
    #[cfg(all(
        target_arch = "wasm32",
        target_feature = "simd128",
        feature = "wasm-simd"
    ))]
    {
        wasm_impl::xor_popcnt_u32(a, b)
    }
    #[cfg(not(all(
        target_arch = "wasm32",
        target_feature = "simd128",
        feature = "wasm-simd"
    )))]
    {
        let mut total = 0u32;
        for (&x, &y) in a.iter().zip(b.iter()) {
            total += (x ^ y).count_ones();
        }
        total
    }
}

/// Computes Hamming distances for 4 doc rows against one query word slice simultaneously.
#[must_use]
#[inline]
pub fn xor_popcnt_u32_4docs(q: &[u32], d0: &[u32], d1: &[u32], d2: &[u32], d3: &[u32]) -> [u32; 4] {
    #[cfg(all(
        target_arch = "wasm32",
        target_feature = "simd128",
        feature = "wasm-simd"
    ))]
    {
        wasm_impl::xor_popcnt_u32_4docs(q, d0, d1, d2, d3)
    }
    #[cfg(not(all(
        target_arch = "wasm32",
        target_feature = "simd128",
        feature = "wasm-simd"
    )))]
    {
        let mut h = [0u32; 4];
        for i in 0..q.len() {
            let qi = q[i];
            h[0] += (qi ^ d0[i]).count_ones();
            h[1] += (qi ^ d1[i]).count_ones();
            h[2] += (qi ^ d2[i]).count_ones();
            h[3] += (qi ^ d3[i]).count_ones();
        }
        h
    }
}

/// Computes 4-plane `RaBitQ` XOR popcount simultaneously for one document word slice.
#[must_use]
#[inline]
pub fn xor_popcnt_4planes_u32(
    doc: &[u32],
    q0: &[u32],
    q1: &[u32],
    q2: &[u32],
    q3: &[u32],
) -> [u32; 4] {
    #[cfg(all(
        target_arch = "wasm32",
        target_feature = "simd128",
        feature = "wasm-simd"
    ))]
    {
        wasm_impl::xor_popcnt_4planes_u32(doc, q0, q1, q2, q3)
    }
    #[cfg(not(all(
        target_arch = "wasm32",
        target_feature = "simd128",
        feature = "wasm-simd"
    )))]
    {
        xor_popcnt_u32_4docs(doc, q0, q1, q2, q3)
    }
}

/// Computes 4 tokens x 2 weight rows of overflow-free `<= 256`-element tiled `i16 x i8 -> i64` dots.
#[must_use]
#[inline]
pub fn dot_i16_i8_4tok_2rows_tiled(x_rows: [&[i16]; 4], w_rows: [&[i8]; 2]) -> [[i64; 2]; 4] {
    #[cfg(all(
        target_arch = "wasm32",
        target_feature = "simd128",
        feature = "wasm-simd"
    ))]
    {
        wasm_impl::dot_i16_i8_4tok_2rows_tiled(x_rows, w_rows)
    }
    #[cfg(not(all(
        target_arch = "wasm32",
        target_feature = "simd128",
        feature = "wasm-simd"
    )))]
    {
        [
            [
                dot_i16_i8_tiled(x_rows[0], w_rows[0]),
                dot_i16_i8_tiled(x_rows[0], w_rows[1]),
            ],
            [
                dot_i16_i8_tiled(x_rows[1], w_rows[0]),
                dot_i16_i8_tiled(x_rows[1], w_rows[1]),
            ],
            [
                dot_i16_i8_tiled(x_rows[2], w_rows[0]),
                dot_i16_i8_tiled(x_rows[2], w_rows[1]),
            ],
            [
                dot_i16_i8_tiled(x_rows[3], w_rows[0]),
                dot_i16_i8_tiled(x_rows[3], w_rows[1]),
            ],
        ]
    }
}

/// Computes 4 rows of overflow-free `<= 256`-element tiled `i16 x i8 -> i64` dot products.
#[must_use]
#[inline]
pub fn dot_i16_i8_4rows_tiled(
    x_i16: &[i16],
    w0: &[i8],
    w1: &[i8],
    w2: &[i8],
    w3: &[i8],
) -> [i64; 4] {
    #[cfg(all(
        target_arch = "wasm32",
        target_feature = "simd128",
        feature = "wasm-simd"
    ))]
    {
        wasm_impl::dot_i16_i8_4rows_tiled(x_i16, w0, w1, w2, w3)
    }
    #[cfg(not(all(
        target_arch = "wasm32",
        target_feature = "simd128",
        feature = "wasm-simd"
    )))]
    {
        let cols = x_i16.len();
        let mut totals = [0i64; 4];
        let mut k0 = 0usize;
        while k0 < cols {
            let k1 = (k0 + INT8_DOT_TILE).min(cols);
            let mut s0 = 0i32;
            let mut s1 = 0i32;
            let mut s2 = 0i32;
            let mut s3 = 0i32;
            for k in k0..k1 {
                let xv = i32::from(x_i16[k]);
                s0 += xv * i32::from(w0[k]);
                s1 += xv * i32::from(w1[k]);
                s2 += xv * i32::from(w2[k]);
                s3 += xv * i32::from(w3[k]);
            }
            totals[0] += i64::from(s0);
            totals[1] += i64::from(s1);
            totals[2] += i64::from(s2);
            totals[3] += i64::from(s3);
            k0 = k1;
        }
        totals
    }
}

/// Computes a single row of overflow-free `<= 256`-element tiled `i16 x i8 -> i64` dot product.
#[must_use]
#[inline]
pub fn dot_i16_i8_tiled(x_i16: &[i16], w: &[i8]) -> i64 {
    #[cfg(all(
        target_arch = "wasm32",
        target_feature = "simd128",
        feature = "wasm-simd"
    ))]
    {
        wasm_impl::dot_i16_i8_tiled(x_i16, w)
    }
    #[cfg(not(all(
        target_arch = "wasm32",
        target_feature = "simd128",
        feature = "wasm-simd"
    )))]
    {
        let cols = x_i16.len();
        let mut total = 0i64;
        let mut k0 = 0usize;
        while k0 < cols {
            let k1 = (k0 + INT8_DOT_TILE).min(cols);
            let mut s = 0i32;
            for k in k0..k1 {
                s += i32::from(x_i16[k]) * i32::from(w[k]);
            }
            total += i64::from(s);
            k0 = k1;
        }
        total
    }
}

/// Computes one 64-element `split32_pair` `int4_g64` group dot product against 15-bit `x_i16`.
#[must_use]
#[inline]
pub fn dot_i16_int4_group64(x_g: &[i16], w_g32: &[u8]) -> i32 {
    #[cfg(all(
        target_arch = "wasm32",
        target_feature = "simd128",
        feature = "wasm-simd"
    ))]
    {
        wasm_impl::dot_i16_int4_group64(x_g, w_g32)
    }
    #[cfg(not(all(
        target_arch = "wasm32",
        target_feature = "simd128",
        feature = "wasm-simd"
    )))]
    {
        let mut acc = 0i32;
        for j in 0..32 {
            let b = w_g32[j];
            let lo = i32::from(b & 0x0F) - 8;
            let hi = i32::from(b >> 4) - 8;
            acc += i32::from(x_g[j]) * lo + i32::from(x_g[j + 32]) * hi;
        }
        acc
    }
}

/// Computes 4 rows of `int4_g64` (`split32_pair`) matrix-vector product against 15-bit `x_i16`.
#[must_use]
#[inline]
pub fn dot_i16_int4_g64_4rows(
    x_i16: &[i16],
    x_scale: f32,
    w_rows: [&[u8]; 4],
    s_rows: [&[f32]; 4],
) -> [f32; 4] {
    #[cfg(all(
        target_arch = "wasm32",
        target_feature = "simd128",
        feature = "wasm-simd"
    ))]
    {
        wasm_impl::dot_i16_int4_g64_4rows(x_i16, x_scale, w_rows, s_rows)
    }
    #[cfg(not(all(
        target_arch = "wasm32",
        target_feature = "simd128",
        feature = "wasm-simd"
    )))]
    {
        let ng = x_i16.len() / 64;
        let mut y = [0.0_f32; 4];
        for gi in 0..ng {
            let xg = &x_i16[gi * 64..(gi + 1) * 64];
            let woff = gi * 32;
            for r in 0..4 {
                let gd = dot_i16_int4_group64(xg, &w_rows[r][woff..woff + 32]);
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "64-element group dot is <= 1.68e7, exact in f32 mantissa"
                )]
                let gd_f32 = gd as f32;
                y[r] += gd_f32 * (x_scale * s_rows[r][gi]);
            }
        }
        y
    }
}

/// Computes the inner product of two equal-length `f32` slices.
#[must_use]
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(all(
        target_arch = "wasm32",
        target_feature = "simd128",
        feature = "wasm-simd"
    ))]
    {
        wasm_impl::dot_f32(a, b)
    }
    #[cfg(not(all(
        target_arch = "wasm32",
        target_feature = "simd128",
        feature = "wasm-simd"
    )))]
    {
        let n = a.len().min(b.len());
        let mut s0 = 0.0_f32;
        let mut s1 = 0.0_f32;
        let mut s2 = 0.0_f32;
        let mut s3 = 0.0_f32;
        let mut i = 0usize;
        while i + 4 <= n {
            s0 += a[i] * b[i];
            s1 += a[i + 1] * b[i + 1];
            s2 += a[i + 2] * b[i + 2];
            s3 += a[i + 3] * b[i + 3];
            i += 4;
        }
        let mut acc = (s0 + s1) + (s2 + s3);
        while i < n {
            acc += a[i] * b[i];
            i += 1;
        }
        acc
    }
}

/// Computes the inner product of an `f32` query slice against IEEE-754 `f16` bits.
#[must_use]
#[inline]
pub fn dot_f32_f16(q: &[f32], doc_f16_bits: &[u16]) -> f32 {
    #[cfg(feature = "native-simd")]
    if let Some(result) = crate::native::fp16(q, doc_f16_bits) {
        return result;
    }
    let n = q.len().min(doc_f16_bits.len());
    let mut s0 = 0.0_f32;
    let mut s1 = 0.0_f32;
    let mut s2 = 0.0_f32;
    let mut s3 = 0.0_f32;
    let mut i = 0usize;
    while i + 4 <= n {
        s0 += q[i] * f16_bits_to_f32(doc_f16_bits[i]);
        s1 += q[i + 1] * f16_bits_to_f32(doc_f16_bits[i + 1]);
        s2 += q[i + 2] * f16_bits_to_f32(doc_f16_bits[i + 2]);
        s3 += q[i + 3] * f16_bits_to_f32(doc_f16_bits[i + 3]);
        i += 4;
    }
    let mut acc = (s0 + s1) + (s2 + s3);
    while i < n {
        acc += q[i] * f16_bits_to_f32(doc_f16_bits[i]);
        i += 1;
    }
    acc
}
