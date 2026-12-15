//! Portable IEEE-754 binary16 conversion helpers for `vpack-core`.
//!
//! Implements bit-exact `f16` (`u16`) to `f32` decoding and round-to-nearest-even
//! `f32` to `f16` encoding with zero external dependencies and full `#![no_std]`
//! compatibility.

// Rust guideline compliant 2026-02-21

/// IEEE-754 binary16 sign-bit mask (bit 15).
const F16_SIGN_MASK: u32 = 0x8000;
/// IEEE-754 binary16 exponent field mask after shifting right by 10 bits.
const F16_EXP_MASK: u32 = 0x001F;
/// IEEE-754 binary16 10-bit significand mask.
const F16_MANT_MASK: u32 = 0x03FF;
/// Implicit leading bit of a normalized binary16 significand (`1 << 10`).
const F16_IMPLICIT_BIT: u32 = 0x0400;
/// Bias difference between IEEE-754 binary32 (127) and binary16 (15).
const F32_TO_F16_EXP_BIAS_DELTA: u32 = 112;
/// Binary32 infinity bit pattern (`exp = 255, mant = 0`).
const F32_INF_BITS: u32 = 0x7F80_0000;
/// Binary32 quiet-NaN bit (`1 << 22`).
const F32_QNAN_BIT: u32 = 0x0040_0000;
/// Binary16 exponent value reserved for infinity and `NaN`.
const F16_EXP_INF_NAN: u32 = 31;

/// Converts raw IEEE-754 binary16 bits into `f32`.
///
/// Preserves normals, subnormals, signed zero, infinities, and quiet `NaN`
/// identically to the C++ `osq_fp16_to_f32` oracle.
///
/// # Examples
/// ```
/// use vpack_core::fp16::{f16_bits_to_f32, f32_to_f16_bits};
///
/// assert_eq!(f16_bits_to_f32(f32_to_f16_bits(1.5)), 1.5);
/// assert_eq!(f16_bits_to_f32(0x3C00), 1.0);
/// ```
#[must_use]
#[inline]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let raw = u32::from(bits);
    let sign = (raw & F16_SIGN_MASK) << 16;
    let exp = (raw >> 10) & F16_EXP_MASK;
    let mant = raw & F16_MANT_MASK;

    let fbits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            // Subnormal binary16 starts at 2^-14; binary32 bias is 127, so 127 - 14 = 113.
            let mut e: u32 = 113;
            while (m & F16_IMPLICIT_BIT) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= F16_MANT_MASK;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == F16_EXP_INF_NAN {
        let mut inf_nan = sign | F32_INF_BITS | (mant << 13);
        if mant != 0 {
            inf_nan |= F32_QNAN_BIT;
        }
        inf_nan
    } else {
        sign | ((exp + F32_TO_F16_EXP_BIAS_DELTA) << 23) | (mant << 13)
    };
    f32::from_bits(fbits)
}

/// Encodes `f32` into IEEE-754 binary16 bits using round-to-nearest-even.
///
/// Handles normals, subnormals, overflow to infinity, signed zero, and quiet
/// `NaN` consistently with `NumPy` `np.float16`.
///
/// # Examples
/// ```
/// use vpack_core::fp16::f32_to_f16_bits;
///
/// assert_eq!(f32_to_f16_bits(0.0), 0x0000);
/// assert_eq!(f32_to_f16_bits(-0.0), 0x8000);
/// assert_eq!(f32_to_f16_bits(1.0), 0x3C00);
/// ```
#[must_use]
pub fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & F16_SIGN_MASK) as u16;
    let exp = (bits >> 23) & 0xFF;
    let mant = bits & 0x007F_FFFF;

    if exp == 0xFF {
        if mant == 0 {
            return sign | 0x7C00;
        }
        let payload = ((mant >> 13) as u16) | 0x0200;
        return sign | 0x7C00 | payload;
    }

    // Rebias exponent from binary32 (127) to binary16 (15).
    // Smallest positive binary16 subnormal is 2^-24; the rounding midpoint is 2^-25,
    // so only exponents strictly below -25 unconditionally underflow to signed zero.
    let unbiased_exp = i32::try_from(exp).unwrap_or(0) - 127;
    if unbiased_exp > 15 {
        return sign | 0x7C00;
    }
    if unbiased_exp < -25 {
        return sign;
    }

    if unbiased_exp < -14 {
        // Subnormal binary16 value: shift full 24-bit significand right.
        let full_mant = mant | 0x0080_0000;
        let shift = u32::try_from(-14 - unbiased_exp).unwrap_or(0) + 13;
        let half_lsb = 1u32 << (shift - 1);
        let mask = (1u32 << shift) - 1;
        let mut sub = full_mant >> shift;
        let rem = full_mant & mask;
        if rem > half_lsb || (rem == half_lsb && (sub & 1) != 0) {
            sub += 1;
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "subnormal mantissa fits within the 10-bit binary16 significand"
        )]
        return sign | (sub as u16);
    }

    let mut f16_exp = u32::try_from(unbiased_exp + 15).unwrap_or(0);
    let mut f16_mant = mant >> 13;
    let rem = mant & 0x1FFF;
    // Halfway rounding point for 13 discarded mantissa bits (`1 << 12 = 0x1000`).
    if rem > 0x1000 || (rem == 0x1000 && (f16_mant & 1) != 0) {
        f16_mant += 1;
        if f16_mant == F16_IMPLICIT_BIT {
            f16_mant = 0;
            f16_exp += 1;
            if f16_exp >= F16_EXP_INF_NAN {
                return sign | 0x7C00;
            }
        }
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "f16_exp < 31 and f16_mant < 1024 fit cleanly in u16 bitfields"
    )]
    let encoded = sign | ((f16_exp as u16) << 10) | (f16_mant as u16);
    encoded
}

#[cfg(test)]
mod tests {
    use super::{f16_bits_to_f32, f32_to_f16_bits};

    #[test]
    fn roundtrip_special_and_normal_values() {
        assert_eq!(f32_to_f16_bits(0.0), 0x0000);
        assert_eq!(f32_to_f16_bits(-0.0), 0x8000);
        assert!(f16_bits_to_f32(0x8000).is_sign_negative());
        assert_eq!(f32_to_f16_bits(1.0), 0x3C00);
        assert_eq!(f32_to_f16_bits(-1.0), 0xBC00);
        assert_eq!(f32_to_f16_bits(65_504.0), 0x7BFF);
        assert_eq!(f16_bits_to_f32(0x7BFF).to_bits(), 65_504.0_f32.to_bits());
        assert_eq!(f32_to_f16_bits(100_000.0), 0x7C00);
        assert!(f16_bits_to_f32(0x7C00).is_infinite());
        assert!(f16_bits_to_f32(0x7E00).is_nan());
        assert!(f16_bits_to_f32(f32_to_f16_bits(f32::NAN)).is_nan());

        // Exhaustive finite binary16 -> f32 -> binary16 roundtrip.
        for bits in 0u16..=u16::MAX {
            let exp = (bits >> 10) & 0x1F;
            let mant = bits & 0x03FF;
            if exp == 31 && mant != 0 {
                assert!(f16_bits_to_f32(bits).is_nan());
                continue;
            }
            let f = f16_bits_to_f32(bits);
            assert_eq!(
                f32_to_f16_bits(f),
                bits,
                "mismatch on f16 bits 0x{bits:04x}"
            );
        }
    }

    #[test]
    fn subnormal_rne_boundary_matches_ieee754() {
        // 2^-25 is exact halfway between 0 and smallest subnormal 2^-24 (0x0001): tie-to-even -> 0x0000.
        let half_min_sub = f32::from_bits((127 - 25) << 23);
        assert_eq!(f32_to_f16_bits(half_min_sub), 0x0000);
        assert_eq!(f32_to_f16_bits(-half_min_sub), 0x8000);

        // Strictly above 2^-25 (1 ULP above, and 1.5 * 2^-25) must round up to 0x0001 / 0x8001.
        let just_above = f32::from_bits(((127 - 25) << 23) | 1);
        assert_eq!(f32_to_f16_bits(just_above), 0x0001);
        assert_eq!(f32_to_f16_bits(-just_above), 0x8001);

        let one_point_five_e_m25 = 1.5_f32 * half_min_sub;
        assert_eq!(f32_to_f16_bits(one_point_five_e_m25), 0x0001);
        assert_eq!(f32_to_f16_bits(-one_point_five_e_m25), 0x8001);

        // Smallest subnormal 2^-24 exact -> 0x0001.
        let min_sub = f32::from_bits((127 - 24) << 23);
        assert_eq!(f32_to_f16_bits(min_sub), 0x0001);
        assert_eq!(f32_to_f16_bits(-min_sub), 0x8001);

        // Subnormal overflow carry into smallest normal 2^-14 (0x0400).
        let just_below_normal = f32::from_bits(((127 - 15) << 23) | 0x007F_FFFF);
        assert_eq!(f32_to_f16_bits(just_below_normal), 0x0400);
    }
}
