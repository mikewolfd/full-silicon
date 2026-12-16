//! Optional desktop kernels. Feature checks precede every target-specific entry.
//! All loads use bounds-checked slices. Unsupported CPUs use the existing scalar code.
#![allow(
    unsafe_code,
    reason = "calls to runtime-checked target_feature functions"
)]

use core::cell::Cell;

std::thread_local! {
    static SCALAR: Cell<bool> = const { Cell::new(false) };
}

/// Run a reference search without desktop SIMD, scoped to the calling thread.
pub fn with_scalar<T>(f: impl FnOnce() -> T) -> T {
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            SCALAR.set(self.0);
        }
    }
    let _reset = Reset(SCALAR.replace(true));
    f()
}

/// Active desktop instruction set.
#[must_use]
pub fn backend() -> &'static str {
    if !SCALAR.get() {
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("neon") {
            return "neon";
        }
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            return "avx2";
        }
    }
    "scalar"
}

// The macro keeps the unsafe boundary identical for all five kernels.
macro_rules! dispatch {
    ($name:ident($($arg:ident: $ty:ty),*) -> $ret:ty) => {
        pub(crate) fn $name($($arg: $ty),*) -> Option<$ret> {
            #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
            if backend() != "scalar" {
                // SAFETY: backend checks the target feature required by kernels::$name.
                return Some(unsafe { kernels::$name($($arg),*) });
            }
            #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
            let _ = ($($arg),*);
            None
        }
    };
}

dispatch!(osq4(q: &[i16], codes: &[u8]) -> i32);
dispatch!(fastscan(bp: &[u8], lut: &[u8], pairs: usize) -> [u32;32]);
dispatch!(fp16(q: &[f32], bits: &[u16]) -> f32);
dispatch!(packed10(q: &[f32], high: &[u8], low: &[u8]) -> f32);
dispatch!(grouped9(q: &[f32], high: &[u8], low: &[u8], scales: &[u8]) -> f32);

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
mod kernels {
    use crate::fp16::f16_bits_to_f32;
    use bytemuck::cast;
    #[cfg(target_arch = "aarch64")]
    use core::arch::aarch64::{
        vaddl_high_u8, vaddl_u8, vaddq_u16, vaddvq_s32, vandq_u8, vdupq_n_s32, vdupq_n_u8,
        vdupq_n_u16, vget_low_s8, vget_low_s16, vget_low_u8, vmlal_high_s16, vmlal_s16,
        vmovl_high_s8, vmovl_s8, vqtbl1q_u8, vreinterpretq_s8_u8, vshrq_n_u8,
    };
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::{
        _mm256_add_epi16, _mm256_add_epi32, _mm256_and_si256, _mm256_broadcastsi128_si256,
        _mm256_castsi256_si128, _mm256_cvtepu8_epi16, _mm256_extracti128_si256, _mm256_madd_epi16,
        _mm256_set1_epi8, _mm256_set1_epi16, _mm256_setzero_si256, _mm256_shuffle_epi8,
        _mm256_srli_epi16,
    };

    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
    pub(super) fn osq4(q: &[i16], codes: &[u8]) -> i32 {
        #[cfg(target_arch = "aarch64")]
        {
            let mut sum = vdupq_n_s32(0);
            for (c, x) in codes.chunks_exact(16).zip(q.chunks_exact(32)) {
                let v = cast(*c.first_chunk::<16>().unwrap());
                for (bytes, block) in [vandq_u8(v, vdupq_n_u8(15)), vshrq_n_u8::<4>(v)]
                    .into_iter()
                    .zip(x.chunks_exact(16))
                {
                    let w = vreinterpretq_s8_u8(bytes);
                    for (a, b) in [vmovl_s8(vget_low_s8(w)), vmovl_high_s8(w)]
                        .into_iter()
                        .zip(block.chunks_exact(8))
                    {
                        let y = cast(*b.first_chunk::<8>().unwrap());
                        sum = vmlal_s16(sum, vget_low_s16(a), vget_low_s16(y));
                        sum = vmlal_high_s16(sum, a, y);
                    }
                }
            }
            vaddvq_s32(sum)
        }
        #[cfg(target_arch = "x86_64")]
        {
            let mut sum = _mm256_setzero_si256();
            for (c, x) in codes.chunks_exact(16).zip(q.chunks_exact(32)) {
                let v = _mm256_cvtepu8_epi16(cast(*c.first_chunk::<16>().unwrap()));
                let lo = _mm256_and_si256(v, _mm256_set1_epi16(15));
                let hi = _mm256_srli_epi16::<4>(v);
                sum = _mm256_add_epi32(
                    sum,
                    _mm256_madd_epi16(lo, cast(*x.first_chunk::<16>().unwrap())),
                );
                sum = _mm256_add_epi32(
                    sum,
                    _mm256_madd_epi16(hi, cast(*x.last_chunk::<16>().unwrap())),
                );
            }
            cast::<_, [i32; 8]>(sum).into_iter().sum()
        }
    }

    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
    pub(super) fn fastscan(bp: &[u8], lut: &[u8], pairs: usize) -> [u32; 32] {
        // Each lookup contributes at most 255. Flush before u16 overflow.
        let mut out = [0u32; 32];
        for (rows, tables) in bp[..pairs * 32]
            .chunks(128 * 32)
            .zip(lut[..pairs * 32].chunks(128 * 32))
        {
            #[cfg(target_arch = "aarch64")]
            {
                let mut sums = [vdupq_n_u16(0); 4];
                for (r, t) in rows.chunks_exact(32).zip(tables.chunks_exact(32)) {
                    let lo = cast(*t.first_chunk::<16>().unwrap());
                    let hi = cast(*t.last_chunk::<16>().unwrap());
                    for (s, chunk) in sums.chunks_exact_mut(2).zip(r.chunks_exact(16)) {
                        let v = cast(*chunk.first_chunk::<16>().unwrap());
                        let a = vqtbl1q_u8(lo, vandq_u8(v, vdupq_n_u8(15)));
                        let b = vqtbl1q_u8(hi, vshrq_n_u8::<4>(v));
                        s[0] = vaddq_u16(s[0], vaddl_u8(vget_low_u8(a), vget_low_u8(b)));
                        s[1] = vaddq_u16(s[1], vaddl_high_u8(a, b));
                    }
                }
                for (dst, x) in out.iter_mut().zip(cast::<_, [u16; 32]>(sums)) {
                    *dst += u32::from(x);
                }
            }
            #[cfg(target_arch = "x86_64")]
            {
                let mut sums = [_mm256_setzero_si256(); 2];
                for (r, t) in rows.chunks_exact(32).zip(tables.chunks_exact(32)) {
                    let lo = _mm256_broadcastsi128_si256(cast(*t.first_chunk::<16>().unwrap()));
                    let hi = _mm256_broadcastsi128_si256(cast(*t.last_chunk::<16>().unwrap()));
                    let v = cast(*r.first_chunk::<32>().unwrap());
                    let mask = _mm256_set1_epi8(15);
                    let a = _mm256_shuffle_epi8(lo, _mm256_and_si256(v, mask));
                    let b =
                        _mm256_shuffle_epi8(hi, _mm256_and_si256(_mm256_srli_epi16::<4>(v), mask));
                    for x in [a, b] {
                        sums[0] = _mm256_add_epi16(
                            sums[0],
                            _mm256_cvtepu8_epi16(_mm256_castsi256_si128(x)),
                        );
                        sums[1] = _mm256_add_epi16(
                            sums[1],
                            _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(x)),
                        );
                    }
                }
                for (dst, x) in out.iter_mut().zip(cast::<_, [u16; 32]>(sums)) {
                    *dst += u32::from(x);
                }
            }
        }
        out
    }

    // Preserve the scalar reduction tree, including the order of the eight Grouped9 pairs.
    #[cfg(target_arch = "aarch64")]
    use core::arch::aarch64::{float32x4_t as F4, vaddq_f32 as add, vmulq_f32 as mul};
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::{__m128 as F4, _mm_add_ps as add, _mm_mul_ps as mul};

    fn reduce(v: [f32; 4]) -> f32 {
        (v[0] + v[1]) + (v[2] + v[3])
    }

    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
    pub(super) fn fp16(q: &[f32], bits: &[u16]) -> f32 {
        let n = q.len().min(bits.len());
        let mut sum: F4 = cast([0f32; 4]);
        for (a, b) in q.chunks_exact(4).zip(bits.chunks_exact(4)) {
            let doc = b.first_chunk::<4>().unwrap().map(f16_bits_to_f32);
            sum = add(sum, mul(cast(*a.first_chunk::<4>().unwrap()), cast(doc)));
        }
        let mut result = reduce(cast(sum));
        for i in (n / 4 * 4)..n {
            result += q[i] * f16_bits_to_f32(bits[i]);
        }
        result
    }

    fn unpack<const BITS: usize>(high: &[u8], low: u8) -> [f32; 4] {
        core::array::from_fn(|i| {
            let h = i16::from(i8::from_ne_bytes([high[i]]));
            let l = i16::from((low >> (BITS * i)) & ((1 << BITS) - 1));
            f32::from((h << BITS) + l)
        })
    }

    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
    pub(super) fn packed10(q: &[f32], high: &[u8], low: &[u8]) -> f32 {
        let mut sum: F4 = cast([0f32; 4]);
        for ((x, h), &l) in q.chunks_exact(4).zip(high.chunks_exact(4)).zip(low) {
            sum = add(
                sum,
                mul(
                    cast(*x.first_chunk::<4>().unwrap()),
                    cast(unpack::<2>(h, l)),
                ),
            );
        }
        reduce(cast(sum))
    }

    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
    pub(super) fn grouped9(q: &[f32], high: &[u8], low: &[u8], scales: &[u8]) -> f32 {
        let mut total = 0f32;
        for (g, scale) in scales.chunks_exact(2).enumerate() {
            let mut sub = 0f32;
            for i in [0, 4] {
                let d = g * 16 + i;
                let a = mul(
                    cast(*q[d..].first_chunk::<4>().unwrap()),
                    cast(unpack::<1>(&high[d..], low[2 * g] >> i)),
                );
                let b = mul(
                    cast(*q[d + 8..].first_chunk::<4>().unwrap()),
                    cast(unpack::<1>(&high[d + 8..], low[2 * g + 1] >> i)),
                );
                for x in cast::<_, [f32; 4]>(add(a, b)) {
                    sub += x;
                }
            }
            total += sub * f16_bits_to_f32(u16::from_le_bytes([scale[0], scale[1]]));
        }
        total
    }
}

#[cfg(test)]
mod tests {
    use super::{backend, with_scalar};
    use crate::simd_wasm::{dot_f32_f16, fastscan_block32_u8, osq_4b_dot_i16};

    #[test]
    fn dispatch_and_tails() {
        let detected = backend();
        std::println!("desktop backend: {detected}");
        let q = [0.25; 15];
        let bits = [0x3800; 15];
        let mut acc = [0; 32];
        fastscan_block32_u8(&[0xff; 32 * 129], &[255; 32 * 129], 129, &mut acc);
        assert_eq!(acc, [129 * 510; 32]);
        assert_eq!(osq_4b_dot_i16(&[1; 32], &[0x42; 16]), 96);
        assert_eq!(dot_f32_f16(&q, &bits).to_bits(), 1.875_f32.to_bits());
        with_scalar(|| {
            assert_eq!(backend(), "scalar");
            fastscan_block32_u8(&[0xff; 32 * 129], &[255; 32 * 129], 129, &mut acc);
        });
        assert_eq!(acc, [129 * 510; 32]);
        assert_eq!(backend(), detected);
    }
}
