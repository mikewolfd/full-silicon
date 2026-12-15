//! Portable `#![no_std]` floating-point math helpers for `vpack-core`.
//!
//! Provides high-accuracy `sqrt`, `ln`, `log10`, `exp`, `tanh`, `erf`, `sin`,
//! `cos`, `powf`, `floor`, `ceil`, and IEEE-754 ties-to-even rounding (`rint`)
//! without pulling in `std` or external math crates.

// Rust guideline compliant 2026-02-21

use core::f64::consts::{FRAC_PI_2, LN_2, LN_10, PI};

/// Square root of 2 in `f64` for range reduction of `ln`.
const SQRT_2_F64: f64 = core::f64::consts::SQRT_2;
/// `2 / pi` used for trigonometric quadrant reduction.
const FRAC_2_PI_F64: f64 = core::f64::consts::FRAC_2_PI;

const LN_COEFFS: [f64; 8] = [
    1.0 / 15.0,
    1.0 / 13.0,
    1.0 / 11.0,
    1.0 / 9.0,
    1.0 / 7.0,
    1.0 / 5.0,
    1.0 / 3.0,
    1.0,
];
const EXP_COEFFS: [f64; 12] = [
    1.0 / 39_916_800.0,
    1.0 / 3_628_800.0,
    1.0 / 362_880.0,
    1.0 / 40_320.0,
    1.0 / 5_040.0,
    1.0 / 720.0,
    1.0 / 120.0,
    1.0 / 24.0,
    1.0 / 6.0,
    0.5,
    1.0,
    1.0,
];
const SIN_COEFFS: [f64; 7] = [
    1.0 / 6_227_020_800.0,
    -1.0 / 39_916_800.0,
    1.0 / 362_880.0,
    -1.0 / 5_040.0,
    1.0 / 120.0,
    -1.0 / 6.0,
    1.0,
];
const COS_COEFFS: [f64; 8] = [
    -1.0 / 87_178_291_200.0,
    1.0 / 479_001_600.0,
    -1.0 / 3_628_800.0,
    1.0 / 40_320.0,
    -1.0 / 720.0,
    1.0 / 24.0,
    -0.5,
    1.0,
];

/// Evaluates a polynomial via Horner's method (`coeffs` ordered highest degree to constant).
#[inline]
fn horner_f64(x: f64, coeffs_desc: &[f64]) -> f64 {
    let mut acc = 0.0_f64;
    for &c in coeffs_desc {
        acc = acc * x + c;
    }
    acc
}

/// Computes `sqrt(x)` in `f64` to `< 1 ULP` without `std`.
#[must_use]
pub fn sqrt_f64(x: f64) -> f64 {
    if x < 0.0 || x.is_nan() {
        return f64::NAN;
    }
    if x == 0.0 || x.is_infinite() {
        return x;
    }
    // Handle subnormals by scaling up by 2^54 before exponent halving.
    let (scaled, scale_out) = if x < f64::from_bits(0x0010_0000_0000_0000) {
        (
            x * f64::from_bits((1023 + 54) << 52),
            f64::from_bits((1023 - 27) << 52),
        )
    } else {
        (x, 1.0)
    };
    let init_bits = (scaled.to_bits() >> 1) + (0x3FF_u64 << 51);
    let mut y = f64::from_bits(init_bits);
    for _ in 0..7 {
        y = 0.5 * (y + scaled / y);
    }
    y * scale_out
}

/// Computes `sqrt(x)` in `f32` to `< 0.5 ULP` without `std`.
#[must_use]
#[inline]
pub fn sqrt_f32(x: f32) -> f32 {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::{f32x4_extract_lane, f32x4_splat, f32x4_sqrt};
        f32x4_extract_lane::<0>(f32x4_sqrt(f32x4_splat(x)))
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        if x < 0.0 || x.is_nan() {
            return f32::NAN;
        }
        if x == 0.0 || x.is_infinite() {
            return x;
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "f64 sqrt rounded back to f32 provides full binary32 precision"
        )]
        {
            sqrt_f64(f64::from(x)) as f32
        }
    }
}

/// Computes the natural logarithm `ln(x)` in `f64` to `< 1e-14` relative error.
#[must_use]
pub fn ln_f64(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x.is_infinite() {
        return f64::INFINITY;
    }
    let mut val = x;
    let mut exp_bias_shift: i32 = 0;
    // Normalize subnormals into the normal range.
    if val < f64::from_bits(0x0010_0000_0000_0000) {
        val *= f64::from_bits((1023 + 54) << 52);
        exp_bias_shift -= 54;
    }
    let bits = val.to_bits();
    let raw_exp = i32::try_from((bits >> 52) & 0x7FF).unwrap_or(0);
    let mut k = raw_exp - 1023 + exp_bias_shift;
    // Extract mantissa m in [1.0, 2.0).
    let mut m = f64::from_bits((bits & 0x000F_FFFF_FFFF_FFFF) | (1023_u64 << 52));
    if m > SQRT_2_F64 {
        m *= 0.5;
        k += 1;
    }
    // Now m is in [sqrt(0.5), sqrt(2)], so |t| = |(m - 1)/(m + 1)| <= 0.1716.
    let t = (m - 1.0) / (m + 1.0);
    let t2 = t * t;
    // 2 * t * (1 + t^2/3 + t^4/5 + ... + t^14/15) converges to < 1e-15 on |t| <= 0.172.
    let poly = horner_f64(t2, &LN_COEFFS);
    2.0 * t * poly + f64::from(k) * LN_2
}

/// Computes `ln(1 + x)` in `f64` accurately for small and large `x > -1`.
#[must_use]
#[expect(
    clippy::float_cmp,
    reason = "exact singularity at x == -1.0 returns -infinity"
)]
pub fn ln_1p_f64(x: f64) -> f64 {
    if x.is_nan() || x < -1.0 {
        return f64::NAN;
    }
    if x == -1.0 {
        return f64::NEG_INFINITY;
    }
    if x.is_infinite() {
        return f64::INFINITY;
    }
    if x.abs() < 1e-4 {
        // Direct alternating series avoids catastrophic cancellation near 0.
        let x2 = x * x;
        return x - 0.5 * x2 + (1.0 / 3.0) * x2 * x - 0.25 * x2 * x2 + 0.2 * x2 * x2 * x;
    }
    ln_f64(1.0 + x)
}

/// Computes base-10 logarithm `log10(x)` in `f64`.
#[must_use]
pub fn log10_f64(x: f64) -> f64 {
    ln_f64(x) / LN_10
}

/// Computes `exp(x)` in `f64` to `< 1e-14` relative error.
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "clamped exponent k in [-1022, 1023] fits cleanly in i32"
)]
pub fn exp_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x > 709.782_712_893_384 {
        return f64::INFINITY;
    }
    if x < -745.133_219_101_941_2 {
        return 0.0;
    }
    let kf = round_ties_even_f64(x / LN_2);
    let k = kf as i32;
    let r = x - kf * LN_2;
    // Degree-11 Horner polynomial for exp(r) on |r| <= ln(2)/2 (~0.3466) -> < 1e-15 error.
    let poly = horner_f64(r, &EXP_COEFFS);
    scale_pow2_f64(poly, k)
}

/// Multiplies `val` by `2^k` handling full normal and subnormal `f64` range.
#[inline]
fn scale_pow2_f64(mut val: f64, mut k: i32) -> f64 {
    while k > 1023 {
        val *= f64::from_bits(2046_u64 << 52);
        k -= 1023;
    }
    while k < -1022 {
        val *= f64::from_bits(1_u64 << 52);
        k += 1022;
    }
    let biased = u64::try_from(k + 1023).unwrap_or(0);
    val * f64::from_bits(biased << 52)
}

/// Computes `base.powf(exp)` for `base > 0.0` in `f64`.
#[must_use]
pub fn pow_pos_f64(base: f64, exp: f64) -> f64 {
    if exp == 0.0 {
        return 1.0;
    }
    exp_f64(exp * ln_f64(base))
}

/// Computes `(sin(x), cos(x))` in `f64` to `< 1e-13` error for bounded angles.
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "quadrant index is reduced modulo 4 after clamping to finite angles"
)]
pub fn sin_cos_f64(x: f64) -> (f64, f64) {
    if !x.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    let kf = round_ties_even_f64(x * FRAC_2_PI_F64);
    let rem = x - kf * FRAC_PI_2;
    let r2 = rem * rem;
    // On |rem| <= pi/4 (~0.7854), degree-13 sin and degree-14 cos hit < 1e-15 error.
    let sin_val = rem * horner_f64(r2, &SIN_COEFFS);
    let cos_val = horner_f64(r2, &COS_COEFFS);
    let quad = (kf as i64).rem_euclid(4);
    match quad {
        0 => (sin_val, cos_val),
        1 => (cos_val, -sin_val),
        2 => (-sin_val, -cos_val),
        _ => (-cos_val, sin_val),
    }
}

/// Computes `cos(x)` in `f32` via `f64` quadrant reduction.
#[must_use]
#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "f64 cosine rounded once to f32 matches standard libm cosf"
)]
pub fn cos_f32(x: f32) -> f32 {
    sin_cos_f64(f64::from(x)).1 as f32
}

/// Computes `tanh(x)` in `f32`.
#[must_use]
#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "tanh output is strictly bounded in [-1.0, 1.0]"
)]
pub fn tanh_f32(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    if x >= 10.0 {
        return 1.0;
    }
    if x <= -10.0 {
        return -1.0;
    }
    let e2 = exp_f64(2.0 * f64::from(x));
    ((e2 - 1.0) / (e2 + 1.0)) as f32
}

/// Computes `erf(x)` in `f64` to `< 3e-15` without `std`.
///
/// Uses Kummer's all-positive series for `|x| <= 2.2` (zero catastrophic
/// cancellation) and Laplace's continued fraction for `erfc(|x|)` on `|x| > 2.2`.
#[must_use]
pub fn erf_f64(x: f64) -> f64 {
    const TWO_OVER_SQRT_PI: f64 = core::f64::consts::FRAC_2_SQRT_PI;
    const INV_SQRT_PI: f64 = 0.5_f64 * core::f64::consts::FRAC_2_SQRT_PI;
    if x.is_nan() {
        return f64::NAN;
    }
    let sign = if x < 0.0 { -1.0_f64 } else { 1.0_f64 };
    let ax = x.abs();
    if ax >= 6.0 {
        return sign;
    }
    let x2 = ax * ax;
    if ax <= 2.2 {
        let two_x2 = 2.0 * x2;
        let mut term = 1.0_f64;
        let mut sum = 1.0_f64;
        let mut denom = 3.0_f64;
        for _ in 1..36 {
            term *= two_x2 / denom;
            sum += term;
            if term < 1e-16 * sum {
                break;
            }
            denom += 2.0;
        }
        sign * (TWO_OVER_SQRT_PI * ax * exp_f64(-x2) * sum)
    } else {
        let mut cf = 0.0_f64;
        let mut k = 28_i32;
        while k >= 1 {
            cf = (0.5 * f64::from(k)) / (ax + cf);
            k -= 1;
        }
        let erfc_val = (INV_SQRT_PI * exp_f64(-x2)) / (ax + cf);
        sign * (1.0 - erfc_val)
    }
}

/// Computes `exp(x)` in `f32` to `< 2 ULPs` without `std` or `f64` loops.
#[must_use]
#[inline]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "clamped exponent k in [-126, 127] biases cleanly into IEEE-754 binary32 exponent"
)]
pub fn exp_f32(x: f32) -> f32 {
    const LN_2_HI: f32 = 0.693_145_75_f32;
    const LN_2_LO: f32 = 1.428_606_8e-6_f32;
    const INV_LN_2: f32 = core::f32::consts::LOG2_E;
    if x.is_nan() {
        return f32::NAN;
    }
    if x > 88.722_84_f32 {
        return f32::INFINITY;
    }
    if x < -87.336_55_f32 {
        return 0.0_f32;
    }
    let kf = round_ties_even_f32(x * INV_LN_2);
    let k = (kf as i32).clamp(-126, 127);
    let r = (x - kf * LN_2_HI) - kf * LN_2_LO;
    // Degree-6 Horner on |r| <= ln(2)/2 has max error ~1.2e-7 (< 1 ULP in f32).
    let poly = 1.0_f32
        + r * (1.0_f32
            + r * (0.5_f32
                + r * (0.166_666_67_f32
                    + r * (0.041_666_668_f32
                        + r * (0.008_333_334_f32 + r * 0.001_388_888_9_f32)))));
    let pow2 = f32::from_bits(((k + 127) as u32) << 23);
    poly * pow2
}

/// Computes `erf(x)` in `f32` to `<= 1.5e-7` absolute error (Abramowitz & Stegun 7.1.26).
#[must_use]
#[inline]
pub fn erf_f32(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    let ax = x.abs();
    if ax >= 5.5_f32 {
        return if x.is_sign_negative() {
            -1.0_f32
        } else {
            1.0_f32
        };
    }
    let t = 1.0_f32 / (1.0_f32 + 0.327_591_1_f32 * ax);
    let poly = t
        * (0.254_829_6_f32
            + t * (-0.284_496_72_f32
                + t * (1.421_413_8_f32 + t * (-1.453_152_1_f32 + t * 1.061_405_4_f32))));
    let y = 1.0_f32 - poly * exp_f32(-ax * ax);
    if x.is_sign_negative() { -y } else { y }
}

/// Computes exact `GELU(x) = 0.5 * x * (1 + erf(x / sqrt(2)))` in `f32`.
#[must_use]
#[inline]
pub fn gelu_f32(x: f32) -> f32 {
    0.5_f32 * x * (1.0_f32 + erf_f32(x * core::f32::consts::FRAC_1_SQRT_2))
}

/// Computes `SiLU(x) = x / (1 + exp(-x))` in `f32`.
#[must_use]
#[inline]
pub fn silu_f32(x: f32) -> f32 {
    x / (1.0_f32 + exp_f32(-x))
}

/// Rounds `x` to the nearest integer with ties to even (IEEE-754 `rint` / `NumPy` `np.rint`).
#[must_use]
#[inline]
pub fn round_ties_even_f32(x: f32) -> f32 {
    if !x.is_finite() || x.abs() >= 8_388_608.0 {
        return x;
    }
    // Adding and subtracting 2^23 forces IEEE-754 round-to-nearest-even in hardware.
    let magic = if x.is_sign_negative() {
        -8_388_608.0_f32
    } else {
        8_388_608.0_f32
    };
    let rounded = (x + magic) - magic;
    if rounded == 0.0 {
        return if x.is_sign_negative() { -0.0 } else { 0.0 };
    }
    rounded
}

/// Rounds `x` to the nearest integer with ties to even in `f64`.
#[must_use]
#[inline]
pub fn round_ties_even_f64(x: f64) -> f64 {
    if !x.is_finite() || x.abs() >= 4_503_599_627_370_496.0 {
        return x;
    }
    let magic = if x.is_sign_negative() {
        -4_503_599_627_370_496.0_f64
    } else {
        4_503_599_627_370_496.0_f64
    };
    let rounded = (x + magic) - magic;
    if rounded == 0.0 {
        return if x.is_sign_negative() { -0.0 } else { 0.0 };
    }
    rounded
}

/// Rounds `x` to nearest integer with ties away from zero (matching C++ `std::lround`).
#[must_use]
#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "caller clamps or guarantees bounded integer range matching std::lround"
)]
pub fn lround_f32(x: f32) -> i32 {
    if !x.is_finite() {
        return 0;
    }
    if x >= 0.0 {
        (x + 0.5_f32) as i32
    } else {
        (x - 0.5_f32) as i32
    }
}

/// Computes `floor(x)` in `f32` without `std`.
#[must_use]
#[inline]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "values with |x| < 2^23 have exact i32 truncations"
)]
pub fn floor_f32(x: f32) -> f32 {
    if !x.is_finite() || x.abs() >= 8_388_608.0 {
        return x;
    }
    let t = (x as i32) as f32;
    if x < t { t - 1.0 } else { t }
}

/// Computes `ceil(x)` in `f64` for non-negative finite values without `std`.
#[must_use]
#[inline]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "non-negative bounded values fit cleanly in u64"
)]
pub fn ceil_nonneg_to_usize(x: f64) -> usize {
    if !x.is_finite() || x <= 0.0 {
        return 0;
    }
    let t = x as u64;
    let res = if x > (t as f64) {
        t.saturating_add(1)
    } else {
        t
    };
    usize::try_from(res).unwrap_or(usize::MAX)
}

/// Computes `pi` as `f64` (re-exported convenience constant).
pub const PI_F64: f64 = PI;

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::{
        cos_f32, erf_f32, exp_f64, floor_f32, gelu_f32, ln_1p_f64, ln_f64, log10_f64, pow_pos_f64,
        round_ties_even_f32, silu_f32, sin_cos_f64, sqrt_f32, sqrt_f64, tanh_f32,
    };

    #[test]
    fn math_matches_std_high_precision() {
        for &v in &[0.0_f64, 1e-310, 1e-20, 0.25, 1.0, 2.0, 3.7, 100.0, 1e12] {
            let a = sqrt_f64(v);
            let b = v.sqrt();
            assert!(
                (a - b).abs() <= b.abs() * 1e-14 + 1e-320,
                "sqrt({v}): {a} vs {b}"
            );
        }
        assert!((sqrt_f32(128.0) - 128.0_f32.sqrt()).abs() <= 1e-6);

        for &v in &[
            1e-100_f64, 1e-6, 0.5, 0.9999, 1.0, 1.0001, 2.0, 10.0, 1024.0, 1e9,
        ] {
            let a = ln_f64(v);
            let b = v.ln();
            assert!(
                (a - b).abs() <= 1e-13 * b.abs().max(1.0),
                "ln({v}): {a} vs {b}"
            );
            let la = log10_f64(v);
            let lb = v.log10();
            assert!((la - lb).abs() <= 1e-13 * lb.abs().max(1.0));
        }
        for &v in &[-0.5_f64, -1e-5, 0.0, 1e-6, 0.5, 50.0, 1000.0] {
            let a = ln_1p_f64(v);
            let b = v.ln_1p();
            assert!((a - b).abs() <= 1e-12 * b.abs().max(1.0));
        }
        for &v in &[-40.0_f64, -10.0, -1.0, -0.1, 0.0, 0.1, 1.0, 10.0, 40.0] {
            let a = exp_f64(v);
            let b = v.exp();
            assert!((a - b).abs() <= b * 1e-13 + 1e-300, "exp({v}): {a} vs {b}");
        }
        for &v in &[-10.0_f64, -3.0, -1.0, 0.0, 0.5, 1.5, 2.7, 100.0] {
            let (sa, ca) = sin_cos_f64(v);
            let (sb, cb) = v.sin_cos();
            assert!((sa - sb).abs() <= 1e-12, "sin({v}): {sa} vs {sb}");
            assert!((ca - cb).abs() <= 1e-12, "cos({v}): {ca} vs {cb}");
        }
        assert!((cos_f32(1.234) - 1.234_f32.cos()).abs() <= 1e-6);
        assert!((pow_pos_f64(10_000.0, -0.25) - 10_000.0_f64.powf(-0.25)).abs() <= 1e-13);
        for &v in &[-5.0_f32, -1.5, -0.5, 0.0, 0.5, 1.5, 5.0] {
            assert!((tanh_f32(v) - v.tanh()).abs() <= 1e-6);
            assert!((silu_f32(v) - (v / (1.0 + (-v).exp()))).abs() <= 1e-6);
        }
        // Check erf at key points.
        assert!((erf_f32(0.0) - 0.0).abs() <= 1e-6);
        assert!((erf_f32(1.0) - 0.842_700_8).abs() <= 2e-7);
        assert!((erf_f32(-1.0) + 0.842_700_8).abs() <= 2e-7);
        assert!((gelu_f32(1.0) - 0.841_344_7).abs() <= 1e-6);

        // Banker's rounding (ties to even).
        assert!((round_ties_even_f32(0.5) - 0.0).abs() == 0.0);
        assert!((round_ties_even_f32(1.5) - 2.0).abs() == 0.0);
        assert!((round_ties_even_f32(2.5) - 2.0).abs() == 0.0);
        assert!((round_ties_even_f32(-1.5) + 2.0).abs() == 0.0);
        assert!((floor_f32(-1.2) + 2.0).abs() == 0.0);
        assert!((floor_f32(1.9) - 1.0).abs() == 0.0);
    }
}
