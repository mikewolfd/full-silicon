//! Bit-exact `NumPy` PCG64 signs, `fwht128x2`, and `SGHAQuant` `Q_3`/`H_12` rotations.
//!
//! Implements:
//! - Exact `NumPy` `SeedSequence` + `PCG64` Rademacher sign generation matching
//!   `fast_search.codecs.common._cached_fwht_signs` bit-for-bit across all seeds.
//! - Legacy 2-pass block-128 randomized orthogonal FWHT (`rotMode = 0`).
//! - `SGHAQuant` `S`-signed 16-register minimax Householder `Q_3 = I_3 - (2/3) 11^T`
//!   x `H_n` (`rotMode = 1`, `fs-tae7`).
//! - `SGHAQuant` `S`-signed 5-op QR-circulant Paley `H_12` x `H_{d/12}` (`rotMode = 2`,
//!   `fs-tae7`), strictly preserving reserved `rotMode = 3` fail-closed.

// Rust guideline compliant 2026-02-21

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use crate::error::VpackError;

/// Default `.vpack v3` FWHT seed matching `fast_search.codecs.common.DEFAULT_FWHT_SEED`.
pub const DEFAULT_FWHT_SEED: u64 = 2026;

/// `NumPy` `SeedSequence` initial mixing constant (`INIT_A`).
const SEED_SEQ_INIT_A: u32 = 0x43b0_d7e5;
/// `NumPy` `SeedSequence` mixing multiplier (`MULT_A`).
const SEED_SEQ_MULT_A: u32 = 0x931e_8875;
/// `NumPy` `SeedSequence` output generation initial constant (`INIT_B`).
const SEED_SEQ_INIT_B: u32 = 0x8b51_f9dd;
/// `NumPy` `SeedSequence` output generation multiplier (`MULT_B`).
const SEED_SEQ_MULT_B: u32 = 0x58f3_8ded;
/// `NumPy` `SeedSequence` left mix multiplier (`MIX_MULT_L`).
const SEED_SEQ_MIX_MULT_L: u32 = 0xca01_f9dd;
/// `NumPy` `SeedSequence` right mix multiplier (`MIX_MULT_R`).
const SEED_SEQ_MIX_MULT_R: u32 = 0x4973_f715;
/// `NumPy` `SeedSequence` xorshift width (`XSHIFT`).
const SEED_SEQ_XSHIFT: u32 = 16;

/// PCG-XSL-RR-128/64 canonical 128-bit LCG multiplier from Melissa O'Neill / `NumPy`.
const PCG128_MULT: u128 = (2_549_297_995_355_413_924_u128 << 64) | 4_865_540_595_714_422_341_u128;

/// Exact Householder coefficient `-2/3` for `Q_3 = I_3 - (2/3) 11^T`.
const NEG_TWO_THIRDS: f32 = -2.0_f32 / 3.0_f32;

/// Stack scratch limit for zero-heap-allocation `fwht128x2` interleave up to 4096D.
const FWHT_STACK_SCRATCH_CAP: usize = 4096;

/// Paley `H_12` quadratic residues modulo 11 (`{1^2, 2^2, 3^2, 4^2, 5^2} mod 11`).
const PALEY_QR_MOD11: [usize; 5] = [1, 3, 4, 5, 9];

/// Paley `H_12^T` quadratic non-residues modulo 11 (`11 - qr`, exact transpose offsets).
const PALEY_QNR_MOD11: [usize; 5] = [2, 6, 7, 8, 10];

/// Canonical `.vpack v3` rotation-mode enum frozen in Wave 0 (`fs-tae7` / `fs-mnvu`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum RotMode {
    /// Legacy 2-pass block-128 randomized orthogonal FWHT (`dim % 128 == 0`).
    Fwht128x2 = 0,
    /// `SGHAQuant` `S`-signed `Q_3 = I_3 - (2/3) 11^T` x `H_{dim/3}` (`dim = 3 * 2^k`).
    Q3Fwht = 1,
    /// `SGHAQuant` `S`-signed 5-op QR-circulant Paley `H_12` x `H_{dim/12}` (`dim = 12 * 2^k`).
    H12PaleyFwht = 2,
    /// Reserved slot `3` (`rht128_1pass`, dropped per `fs-oagn` / `fs-tae7`; never reuse).
    ReservedRht128OnePass = 3,
    /// Offline rotation folded into `pcaProjection` matrix `W_k = V_k H_k` (zero runtime FWHT).
    FusedPcaRot = 4,
}

impl RotMode {
    /// Parses a `.vpack v3` integer `rotMode` header field, rejecting reserved slot `3`.
    ///
    /// # Errors
    /// Returns an unsupported `VpackError` for reserved `rotMode = 3`, or an
    /// invalid-format `VpackError` for any value outside `0..=4`.
    pub fn from_u64(raw: u64) -> Result<Self, VpackError> {
        match raw {
            0 => Ok(Self::Fwht128x2),
            1 => Ok(Self::Q3Fwht),
            2 => Ok(Self::H12PaleyFwht),
            3 => Err(VpackError::unsupported(
                "rotMode=3 (rht128_1pass) is permanently reserved and unsupported",
            )),
            4 => Ok(Self::FusedPcaRot),
            other => Err(VpackError::invalid_format(format!(
                "unknown vpack v3 rotMode {other}; expected one of 0, 1, 2, 4"
            ))),
        }
    }

    /// Returns the wire integer discriminant for `.vpack v3` JSON headers.
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

/// Validates a `.vpack v3` vector dimension against `rot_mode` and PCA projection rules.
///
/// Enforces Wave 0 frozen rules:
/// - `rotMode = 0` (`fwht128x2`): `dim > 0 && dim % 128 == 0` (even when `pcaProjection` is present).
/// - `rotMode in {1, 2, 4}`: `dim > 0 && dim % 32 == 0`.
/// - `rotMode = 1`: `dim % 3 == 0` and `dim / 3` is a power of two (`>= 16`).
/// - `rotMode = 2`: `dim % 96 == 0` and `dim / 12` is a power of two (`>= 8`).
/// - `rotMode = 3`: rejected fail-closed as permanently reserved.
/// - `rotMode = 4`: requires `has_pca_projection == true`.
///
/// # Errors
/// Returns a dimension-mismatch or unsupported `VpackError` when `dim` violates
/// the rules for `rot_mode`.
pub fn validate_v3_dim(
    dim: usize,
    rot_mode: RotMode,
    has_pca_projection: bool,
) -> Result<usize, VpackError> {
    if dim == 0 {
        return Err(VpackError::dim_mismatch(
            "vpack v3 dimension must be strictly positive",
        ));
    }
    match rot_mode {
        RotMode::ReservedRht128OnePass => Err(VpackError::unsupported(
            "rotMode=3 (rht128_1pass) is permanently reserved and cannot be used",
        )),
        RotMode::Fwht128x2 => {
            if dim % 128 != 0 {
                return Err(VpackError::dim_mismatch(format!(
                    "vpack v3 rotMode=0 (fwht128x2) requires dim % 128 == 0, got {dim}"
                )));
            }
            Ok(dim)
        }
        RotMode::Q3Fwht => {
            if dim % 32 != 0 || dim % 3 != 0 {
                return Err(VpackError::dim_mismatch(format!(
                    "vpack v3 rotMode=1 (q3_fwht) requires dim divisible by 32 and 3, got {dim}"
                )));
            }
            let n = dim / 3;
            if n < 16 || !n.is_power_of_two() {
                return Err(VpackError::dim_mismatch(format!(
                    "vpack v3 rotMode=1 (q3_fwht) requires dim/3 to be a power of 2 >= 16, got {n} (dim={dim})"
                )));
            }
            Ok(dim)
        }
        RotMode::H12PaleyFwht => {
            if dim % 96 != 0 {
                return Err(VpackError::dim_mismatch(format!(
                    "vpack v3 rotMode=2 (h12_paley_fwht) requires dim % 96 == 0, got {dim}"
                )));
            }
            let m = dim / 12;
            if m < 8 || !m.is_power_of_two() {
                return Err(VpackError::dim_mismatch(format!(
                    "vpack v3 rotMode=2 (h12_paley_fwht) requires dim/12 to be a power of 2 >= 8, got {m} (dim={dim})"
                )));
            }
            Ok(dim)
        }
        RotMode::FusedPcaRot => {
            if !has_pca_projection {
                return Err(VpackError::invalid_format(
                    "vpack v3 rotMode=4 (fused_pca_rot) requires pcaProjection header",
                ));
            }
            if dim % 32 != 0 {
                return Err(VpackError::dim_mismatch(format!(
                    "vpack v3 rotMode=4 (fused_pca_rot) requires dim % 32 == 0, got {dim}"
                )));
            }
            Ok(dim)
        }
    }
}

/// Bit-exact replica of `NumPy`'s `SeedSequence(seed)` + `PCG64` bit generator.
///
/// Reproduces `np.random.default_rng(seed).choice([-1.0, 1.0], size=(dim,))`
/// with exact bit-for-bit parity across all non-negative 64-bit seeds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NumpyPcg64 {
    state: u128,
    inc: u128,
    has_uint32: bool,
    uinteger: u32,
}

impl NumpyPcg64 {
    /// Seeds a `PCG64` generator identically to `np.random.default_rng(seed)`.
    ///
    /// # Examples
    /// ```
    /// use vpack_core::fwht::NumpyPcg64;
    ///
    /// let mut rng = NumpyPcg64::from_seed(2026);
    /// assert_eq!(rng.next_u64(), 0x2dce_ac04_da12_f9aa);
    /// ```
    #[must_use]
    pub fn from_seed(seed: u64) -> Self {
        let words = seed_sequence_generate_u64_4(seed);
        let initstate = (u128::from(words[0]) << 64) | u128::from(words[1]);
        let initseq = (u128::from(words[2]) << 64) | u128::from(words[3]);
        let inc = (initseq << 1) | 1;

        let mut rng = Self {
            state: 0,
            inc,
            has_uint32: false,
            uinteger: 0,
        };
        rng.step();
        rng.state = rng.state.wrapping_add(initstate);
        rng.step();
        rng
    }

    #[inline]
    fn step(&mut self) {
        self.state = self.state.wrapping_mul(PCG128_MULT).wrapping_add(self.inc);
    }

    /// Advances the PCG64 state and returns the next raw `u64` output.
    #[must_use]
    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "PCG-XSL-RR-128/64 intentionally XORs the high and low 64-bit halves"
    )]
    pub fn next_u64(&mut self) -> u64 {
        self.step();
        let x = ((self.state >> 64) as u64) ^ (self.state as u64);
        let rot = (self.state >> 122) as u32;
        x.rotate_right(rot)
    }

    /// Returns the next buffered `u32` matching `NumPy`'s `pcg64_next32`.
    #[must_use]
    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "pcg64_next32 intentionally returns the low 32 bits first and caches the high 32 bits"
    )]
    pub fn next_u32(&mut self) -> u32 {
        if self.has_uint32 {
            self.has_uint32 = false;
            return self.uinteger;
        }
        let next = self.next_u64();
        self.has_uint32 = true;
        self.uinteger = (next >> 32) as u32;
        next as u32
    }

    /// Draws `len` Rademacher signs in `{-1.0_f32, +1.0_f32}` matching
    /// `rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(len,))`.
    ///
    /// `NumPy`'s `random_bounded_uint64(off=0, rng=1)` invokes Lemire's 32-bit
    /// bounded draw `(next_u32() as u64 * 2) >> 32`, which equals bit 31 of
    /// `next_u32()`.
    #[must_use]
    pub fn next_rademacher_signs(&mut self, len: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            let bit = self.next_u32() >> 31;
            out.push(if bit != 0 { 1.0_f32 } else { -1.0_f32 });
        }
        out
    }
}

fn seed_sequence_generate_u64_4(seed: u64) -> [u64; 4] {
    let mut entropy = [0u32; 2];
    let entropy_len = if let Ok(low) = u32::try_from(seed) {
        entropy[0] = low;
        1
    } else {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "splitting u64 seed into little-endian u32 word pair"
        )]
        {
            entropy[0] = seed as u32;
            entropy[1] = (seed >> 32) as u32;
        };
        2
    };

    let mut hash_const = SEED_SEQ_INIT_A;
    let mut hashmix = |mut value: u32| -> u32 {
        value ^= hash_const;
        hash_const = hash_const.wrapping_mul(SEED_SEQ_MULT_A);
        value = value.wrapping_mul(hash_const);
        value ^ (value >> SEED_SEQ_XSHIFT)
    };
    let mix = |x: u32, y: u32| -> u32 {
        let result = SEED_SEQ_MIX_MULT_L
            .wrapping_mul(x)
            .wrapping_sub(SEED_SEQ_MIX_MULT_R.wrapping_mul(y));
        result ^ (result >> SEED_SEQ_XSHIFT)
    };

    let mut pool = [0u32; 4];
    for (i, slot) in pool.iter_mut().enumerate() {
        let word = if i < entropy_len { entropy[i] } else { 0 };
        *slot = hashmix(word);
    }
    for i_src in 0..4 {
        for i_dst in 0..4 {
            if i_src != i_dst {
                let mixed = hashmix(pool[i_src]);
                pool[i_dst] = mix(pool[i_dst], mixed);
            }
        }
    }

    let mut out_u32 = [0u32; 8];
    let mut gen_const = SEED_SEQ_INIT_B;
    for (i, slot) in out_u32.iter_mut().enumerate() {
        let mut val = pool[i % 4] ^ gen_const;
        gen_const = gen_const.wrapping_mul(SEED_SEQ_MULT_B);
        val = val.wrapping_mul(gen_const);
        *slot = val ^ (val >> SEED_SEQ_XSHIFT);
    }

    [
        u64::from(out_u32[0]) | (u64::from(out_u32[1]) << 32),
        u64::from(out_u32[2]) | (u64::from(out_u32[3]) << 32),
        u64::from(out_u32[4]) | (u64::from(out_u32[5]) << 32),
        u64::from(out_u32[6]) | (u64::from(out_u32[7]) << 32),
    ]
}

/// Generates deterministic `(r1, r2)` Rademacher sign vectors for `fwht128x2`.
///
/// Matches `fast_search.codecs.common.make_fwht_signs(dim, seed)` bit-for-bit.
///
/// # Errors
/// Returns a dimension-mismatch `VpackError` if `dim == 0` or `dim % 128 != 0`.
pub fn make_fwht_signs(dim: usize, seed: u64) -> Result<(Vec<f32>, Vec<f32>), VpackError> {
    validate_v3_dim(dim, RotMode::Fwht128x2, false)?;
    let mut rng = NumpyPcg64::from_seed(seed);
    let r1 = rng.next_rademacher_signs(dim);
    let r2 = rng.next_rademacher_signs(dim);
    Ok((r1, r2))
}

/// Generates deterministic `SGHAQuant` diagonal signs `S` in `{-1.0, +1.0}^dim`.
///
/// Matches `np.random.default_rng(seed).choice([-1.0, 1.0], size=(dim,))` used
/// by `rotMode = 1` (`q3_fwht`) and `rotMode = 2` (`h12_paley_fwht`).
///
/// # Errors
/// Returns a dimension-mismatch `VpackError` if `dim == 0` or `dim % 32 != 0`.
pub fn make_rotation_signs(dim: usize, seed: u64) -> Result<Vec<f32>, VpackError> {
    if dim == 0 || dim % 32 != 0 {
        return Err(VpackError::dim_mismatch(format!(
            "rotation signs require dim > 0 divisible by 32, got {dim}"
        )));
    }
    let mut rng = NumpyPcg64::from_seed(seed);
    Ok(rng.next_rademacher_signs(dim))
}

/// Portable `#![no_std]` IEEE-754 `f64` square root (exact to `< 1 ULP`).
#[must_use]
fn sqrt_f64_no_std(x: f64) -> f64 {
    if x <= 0.0 || !x.is_finite() {
        return if x == 0.0 { 0.0 } else { f64::NAN };
    }
    // Initial approximation via biased exponent halving (within ~3% for all normals).
    let init_bits = (x.to_bits() >> 1) + (0x3FF_u64 << 51);
    let mut y = f64::from_bits(init_bits);
    for _ in 0..7 {
        y = 0.5 * (y + x / y);
    }
    y
}

#[inline]
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "dimension sizes (<= 65536) are exact in f64; inverse sqrt is cast once to f32"
)]
fn inv_sqrt_f32(n: usize) -> f32 {
    (1.0_f64 / sqrt_f64_no_std(n as f64)) as f32
}

/// Applies an unscaled in-place power-of-two Sylvester FWHT to `buf`.
#[inline]
fn fwht_unscaled_in_place(buf: &mut [f32]) {
    let n = buf.len();
    debug_assert!(n.is_power_of_two());
    let mut h = 1usize;
    while h < n {
        let step = h << 1;
        for chunk in buf.chunks_exact_mut(step) {
            let (lo, hi) = chunk.split_at_mut(h);
            for (a, b) in lo.iter_mut().zip(hi.iter_mut()) {
                let u = *a;
                let v = *b;
                *a = u + v;
                *b = u - v;
            }
        }
        h = step;
    }
}

/// Validates batch buffer dimensions and rejects non-finite inputs fail-closed.
fn check_batch_io_and_finite(
    input: &[f32],
    out: &[f32],
    dim: usize,
    op_name: &str,
) -> Result<usize, VpackError> {
    if input.len() != out.len() {
        return Err(VpackError::invalid_argument(format!(
            "{op_name}: input len {} != out len {}",
            input.len(),
            out.len()
        )));
    }
    if input.len() % dim != 0 {
        return Err(VpackError::dim_mismatch(format!(
            "{op_name}: input len {} is not divisible by dim={dim}",
            input.len()
        )));
    }
    if input.iter().any(|v| !v.is_finite()) {
        return Err(VpackError::non_finite(format!(
            "{op_name}: non-finite input (NaN/Inf) rejected fail-closed"
        )));
    }
    Ok(input.len() / dim)
}

fn check_signs_finite(signs: &[f32], dim: usize, name: &str) -> Result<(), VpackError> {
    if signs.len() != dim {
        return Err(VpackError::dim_mismatch(format!(
            "{name} length {} != dim={dim}",
            signs.len()
        )));
    }
    if signs.iter().any(|v| !v.is_finite()) {
        return Err(VpackError::non_finite(format!(
            "{name} contains non-finite values"
        )));
    }
    Ok(())
}

#[inline]
fn is_zero_row(row: &[f32]) -> bool {
    row.iter().all(|&v| v == 0.0)
}

/// Applies legacy 2-pass block-128 randomized orthogonal FWHT (`rotMode = 0`)
/// using precomputed `(r1, r2)` signs.
///
/// Computes `U(x) = H_128 @ diag(r2) @ P_interleave @ H_128 @ diag(r1) @ x`
/// across a flat `[B, dim]` row-major batch. Zero-norm rows map to exact `+0.0`.
///
/// # Errors
/// Returns an error if `dim` is not a positive multiple of `128`, buffers or
/// sign vectors have mismatched lengths, or any value is `NaN`/`Inf`.
pub fn fwht128x2_with_signs(
    input: &[f32],
    dim: usize,
    r1: &[f32],
    r2: &[f32],
    out: &mut [f32],
) -> Result<(), VpackError> {
    fwht128x2_impl(input, dim, r1, r2, out, fwht_unscaled_in_place)
}

// The sparse NumPy reference multiplies by the unscaled Hadamard matrix
// in row order. Butterfly reassociation can reverse near ties before top-k.
pub(crate) fn h128_row_order(block: &mut [f32]) {
    let mut out = [0.0_f32; 128];
    for (i, &value) in block.iter().enumerate() {
        for (j, dst) in out.iter_mut().enumerate() {
            let sign = ((i & j).count_ones() & 1) << 31;
            *dst += f32::from_bits(value.to_bits() ^ sign);
        }
    }
    block.copy_from_slice(&out);
}

pub(crate) fn fwht128x2_impl(
    input: &[f32],
    dim: usize,
    r1: &[f32],
    r2: &[f32],
    out: &mut [f32],
    transform: impl Fn(&mut [f32]),
) -> Result<(), VpackError> {
    validate_v3_dim(dim, RotMode::Fwht128x2, false)?;
    check_signs_finite(r1, dim, "r1")?;
    check_signs_finite(r2, dim, "r2")?;
    let batch = check_batch_io_and_finite(input, out, dim, "fwht128x2")?;
    if batch == 0 {
        return Ok(());
    }

    let n_blk = dim / 128;
    let inv_s = inv_sqrt_f32(128);
    let mut stack_buf = [0.0_f32; FWHT_STACK_SCRATCH_CAP];
    let mut heap_buf = if dim > FWHT_STACK_SCRATCH_CAP {
        vec![0.0_f32; dim]
    } else {
        Vec::new()
    };
    let tmp: &mut [f32] = if dim <= FWHT_STACK_SCRATCH_CAP {
        &mut stack_buf[..dim]
    } else {
        &mut heap_buf[..dim]
    };

    for b in 0..batch {
        let src = &input[b * dim..(b + 1) * dim];
        let dst = &mut out[b * dim..(b + 1) * dim];
        if is_zero_row(src) {
            dst.fill(0.0);
            continue;
        }
        // Pass 1: diag(r1) -> H_128 / sqrt(128)
        for ((t, &x), &s) in tmp.iter_mut().zip(src.iter()).zip(r1.iter()) {
            *t = x * s;
        }
        for blk in tmp.chunks_exact_mut(128) {
            transform(blk);
            for v in blk.iter_mut() {
                *v *= inv_s;
            }
        }
        // Interleave [n_blk, 128] -> [128, n_blk] and fuse diag(r2)
        for j in 0..128 {
            for k in 0..n_blk {
                let dst_idx = j * n_blk + k;
                dst[dst_idx] = tmp[k * 128 + j] * r2[dst_idx];
            }
        }
        // Pass 2: H_128 / sqrt(128)
        for blk in dst.chunks_exact_mut(128) {
            transform(blk);
            for v in blk.iter_mut() {
                *v *= inv_s;
            }
        }
    }
    Ok(())
}

/// Applies legacy 2-pass block-128 randomized orthogonal FWHT (`rotMode = 0`)
/// using deterministic PCG64 signs derived from `seed`.
///
/// # Errors
/// Returns an error on invalid dimension, mismatched lengths, or non-finite inputs.
pub fn fwht128x2(input: &[f32], dim: usize, seed: u64) -> Result<Vec<f32>, VpackError> {
    let (r1, r2) = make_fwht_signs(dim, seed)?;
    let mut out = vec![0.0_f32; input.len()];
    fwht128x2_with_signs(input, dim, &r1, &r2, &mut out)?;
    Ok(out)
}

/// Applies the exact orthogonal inverse `U^T(z)` of [`fwht128x2_with_signs`].
///
/// # Errors
/// Returns an error on invalid dimension, mismatched lengths, or non-finite inputs.
pub fn fwht128x2_inverse_with_signs(
    input: &[f32],
    dim: usize,
    r1: &[f32],
    r2: &[f32],
    out: &mut [f32],
) -> Result<(), VpackError> {
    validate_v3_dim(dim, RotMode::Fwht128x2, false)?;
    check_signs_finite(r1, dim, "r1")?;
    check_signs_finite(r2, dim, "r2")?;
    let batch = check_batch_io_and_finite(input, out, dim, "fwht128x2_inverse")?;
    if batch == 0 {
        return Ok(());
    }

    let n_blk = dim / 128;
    let inv_s = inv_sqrt_f32(128);
    let mut stack_buf = [0.0_f32; FWHT_STACK_SCRATCH_CAP];
    let mut heap_buf = if dim > FWHT_STACK_SCRATCH_CAP {
        vec![0.0_f32; dim]
    } else {
        Vec::new()
    };
    let tmp: &mut [f32] = if dim <= FWHT_STACK_SCRATCH_CAP {
        &mut stack_buf[..dim]
    } else {
        &mut heap_buf[..dim]
    };

    for b in 0..batch {
        let src = &input[b * dim..(b + 1) * dim];
        let dst = &mut out[b * dim..(b + 1) * dim];
        if is_zero_row(src) {
            dst.fill(0.0);
            continue;
        }
        tmp.copy_from_slice(src);
        for blk in tmp.chunks_exact_mut(128) {
            fwht_unscaled_in_place(blk);
            for v in blk.iter_mut() {
                *v *= inv_s;
            }
        }
        for (t, &s) in tmp.iter_mut().zip(r2.iter()) {
            *t *= s;
        }
        // Un-interleave [128, n_blk] -> [n_blk, 128]
        for j in 0..128 {
            for k in 0..n_blk {
                dst[k * 128 + j] = tmp[j * n_blk + k];
            }
        }
        for blk in dst.chunks_exact_mut(128) {
            fwht_unscaled_in_place(blk);
            for v in blk.iter_mut() {
                *v *= inv_s;
            }
        }
        for (d, &s) in dst.iter_mut().zip(r1.iter()) {
            *d *= s;
        }
    }
    Ok(())
}

/// Applies `SGHAQuant` `S`-signed 16-reg minimax `Q_3 = I_3 - (2/3) 11^T` x `H_n`
/// (`rotMode = 1`, `fs-tae7`) with zero heap allocation in the batch loop.
///
/// Validates `dim = 3 * n` with `n` a power of two `>= 8`, rejects `NaN`/`Inf`
/// fail-closed, and maps zero-norm rows to exact `+0.0`.
///
/// # Errors
/// Returns an error if `dim` does not satisfy `Q_3` factorization rules, lengths
/// disagree, or any element of `input` or `signs` is non-finite.
pub fn rotate_q3_fwht_with_signs(
    input: &[f32],
    dim: usize,
    signs: &[f32],
    out: &mut [f32],
) -> Result<(), VpackError> {
    if dim == 0 || dim % 3 != 0 || !(dim / 3).is_power_of_two() || (dim / 3) < 8 {
        return Err(VpackError::dim_mismatch(format!(
            "rotate_q3_fwht requires dim = 3 * 2^k with 2^k >= 8, got {dim}"
        )));
    }
    check_signs_finite(signs, dim, "signs")?;
    let batch = check_batch_io_and_finite(input, out, dim, "rotate_q3_fwht")?;
    if batch == 0 {
        return Ok(());
    }

    let n = dim / 3;
    let inv_sqrt_n = inv_sqrt_f32(n);

    for b in 0..batch {
        let src = &input[b * dim..(b + 1) * dim];
        let dst = &mut out[b * dim..(b + 1) * dim];
        if is_zero_row(src) {
            dst.fill(0.0);
            continue;
        }
        // Step 1: Fused SGHAQuant diagonal signs + 3 independent normalized FWHT_n blocks.
        for ((d_val, &x_val), &s_val) in dst.iter_mut().zip(src.iter()).zip(signs.iter()) {
            *d_val = x_val * s_val;
        }
        for blk in dst.chunks_exact_mut(n) {
            fwht_unscaled_in_place(blk);
            for v in blk.iter_mut() {
                *v *= inv_sqrt_n;
            }
        }
        // Step 2: Apply orthogonal Householder Q_3 across the 3 blocks in-place.
        let (b0, rest) = dst.split_at_mut(n);
        let (b1, b2) = rest.split_at_mut(n);
        for ((v0, v1), v2) in b0.iter_mut().zip(b1.iter_mut()).zip(b2.iter_mut()) {
            let shift = (*v0 + *v1 + *v2) * NEG_TWO_THIRDS;
            *v0 += shift;
            *v1 += shift;
            *v2 += shift;
        }
    }
    Ok(())
}

/// Applies `SGHAQuant` `S`-signed `Q_3` x `H_n` (`rotMode = 1`) using PCG64 signs from `seed`.
///
/// # Errors
/// Returns an error if `dim` is invalid or any input element is non-finite.
pub fn rotate_q3_fwht(
    input: &[f32],
    dim: usize,
    seed: u64,
    out: &mut [f32],
) -> Result<(), VpackError> {
    validate_v3_dim(dim, RotMode::Q3Fwht, false)?;
    let signs = make_rotation_signs(dim, seed)?;
    rotate_q3_fwht_with_signs(input, dim, &signs, out)
}

/// Applies the exact orthogonal inverse `(Q_3 x H_n) S` -> `S (H_n x Q_3)` (`Q_3` is symmetric).
///
/// # Errors
/// Returns an error on invalid dimension, mismatched lengths, or non-finite inputs.
pub fn rotate_q3_fwht_inverse_with_signs(
    input: &[f32],
    dim: usize,
    signs: &[f32],
    out: &mut [f32],
) -> Result<(), VpackError> {
    if dim == 0 || dim % 3 != 0 || !(dim / 3).is_power_of_two() || (dim / 3) < 8 {
        return Err(VpackError::dim_mismatch(format!(
            "rotate_q3_fwht_inverse requires dim = 3 * 2^k with 2^k >= 8, got {dim}"
        )));
    }
    check_signs_finite(signs, dim, "signs")?;
    let batch = check_batch_io_and_finite(input, out, dim, "rotate_q3_fwht_inverse")?;
    if batch == 0 {
        return Ok(());
    }

    let n = dim / 3;
    let inv_sqrt_n = inv_sqrt_f32(n);

    for b in 0..batch {
        let src = &input[b * dim..(b + 1) * dim];
        let dst = &mut out[b * dim..(b + 1) * dim];
        if is_zero_row(src) {
            dst.fill(0.0);
            continue;
        }
        dst.copy_from_slice(src);
        let (b0, rest) = dst.split_at_mut(n);
        let (b1, b2) = rest.split_at_mut(n);
        for ((v0, v1), v2) in b0.iter_mut().zip(b1.iter_mut()).zip(b2.iter_mut()) {
            let shift = (*v0 + *v1 + *v2) * NEG_TWO_THIRDS;
            *v0 += shift;
            *v1 += shift;
            *v2 += shift;
        }
        for blk in dst.chunks_exact_mut(n) {
            fwht_unscaled_in_place(blk);
            for v in blk.iter_mut() {
                *v *= inv_sqrt_n;
            }
        }
        for (d_val, &s_val) in dst.iter_mut().zip(signs.iter()) {
            *d_val *= s_val;
        }
    }
    Ok(())
}

/// Applies `SGHAQuant` `S`-signed 5-op QR-circulant Paley `H_12` x `H_{dim/12}`
/// (`rotMode = 2`, `fs-tae7`) with zero heap allocation in the batch loop.
///
/// Validates `dim = 12 * m` with `m` a power of two `>= 8` (`96, 192, 384, 768, 1536, ...`),
/// rejects `NaN`/`Inf` fail-closed, and maps zero-norm rows to exact `+0.0`.
///
/// # Errors
/// Returns an error if `dim` does not satisfy Paley `H_12` rules, lengths
/// disagree, or any element of `input` or `signs` is non-finite.
pub fn rotate_h12_paley_fwht_with_signs(
    input: &[f32],
    dim: usize,
    signs: &[f32],
    out: &mut [f32],
) -> Result<(), VpackError> {
    if dim == 0 || dim % 12 != 0 || !(dim / 12).is_power_of_two() || (dim / 12) < 8 {
        return Err(VpackError::dim_mismatch(format!(
            "rotate_h12_paley_fwht requires dim = 12 * 2^k with 2^k >= 8, got {dim}"
        )));
    }
    check_signs_finite(signs, dim, "signs")?;
    let batch = check_batch_io_and_finite(input, out, dim, "rotate_h12_paley_fwht")?;
    if batch == 0 {
        return Ok(());
    }

    let m = dim / 12;
    let inv_sqrt_d = inv_sqrt_f32(dim);

    for b in 0..batch {
        let src = &input[b * dim..(b + 1) * dim];
        let dst = &mut out[b * dim..(b + 1) * dim];
        if is_zero_row(src) {
            dst.fill(0.0);
            continue;
        }
        // Step 1: Fused SGHAQuant diagonal signs + 12 independent FWHT_m blocks scaled by 1/sqrt(d).
        for ((d_val, &x_val), &s_val) in dst.iter_mut().zip(src.iter()).zip(signs.iter()) {
            *d_val = x_val * s_val;
        }
        for blk in dst.chunks_exact_mut(m) {
            fwht_unscaled_in_place(blk);
            for v in blk.iter_mut() {
                *v *= inv_sqrt_d;
            }
        }
        // Step 2: 5-op Legendre QR-circulant Paley H_12 across the 12 blocks.
        apply_paley_h12_blocks(dst, m, &PALEY_QR_MOD11);
    }
    Ok(())
}

/// Applies `SGHAQuant` `S`-signed Paley `H_12` x `H_{dim/12}` (`rotMode = 2`)
/// using deterministic PCG64 signs from `seed`.
///
/// # Errors
/// Returns an error if `dim` is invalid or any input element is non-finite.
pub fn rotate_h12_paley_fwht(
    input: &[f32],
    dim: usize,
    seed: u64,
    out: &mut [f32],
) -> Result<(), VpackError> {
    validate_v3_dim(dim, RotMode::H12PaleyFwht, false)?;
    let signs = make_rotation_signs(dim, seed)?;
    rotate_h12_paley_fwht_with_signs(input, dim, &signs, out)
}

/// Applies the exact orthogonal inverse `(H_12^T / sqrt(12))` x `(H_m / sqrt(m))` -> `S`.
///
/// # Errors
/// Returns an error on invalid dimension, mismatched lengths, or non-finite inputs.
pub fn rotate_h12_paley_fwht_inverse_with_signs(
    input: &[f32],
    dim: usize,
    signs: &[f32],
    out: &mut [f32],
) -> Result<(), VpackError> {
    if dim == 0 || dim % 12 != 0 || !(dim / 12).is_power_of_two() || (dim / 12) < 8 {
        return Err(VpackError::dim_mismatch(format!(
            "rotate_h12_paley_fwht_inverse requires dim = 12 * 2^k with 2^k >= 8, got {dim}"
        )));
    }
    check_signs_finite(signs, dim, "signs")?;
    let batch = check_batch_io_and_finite(input, out, dim, "rotate_h12_paley_fwht_inverse")?;
    if batch == 0 {
        return Ok(());
    }

    let m = dim / 12;
    let inv_sqrt_d = inv_sqrt_f32(dim);

    for b in 0..batch {
        let src = &input[b * dim..(b + 1) * dim];
        let dst = &mut out[b * dim..(b + 1) * dim];
        if is_zero_row(src) {
            dst.fill(0.0);
            continue;
        }
        dst.copy_from_slice(src);
        // Step 1: Paley H_12^T using quadratic non-residues mod 11.
        apply_paley_h12_blocks(dst, m, &PALEY_QNR_MOD11);
        // Step 2: 12 FWHT_m blocks scaled by 1/sqrt(d), then undo diagonal signs S.
        for blk in dst.chunks_exact_mut(m) {
            fwht_unscaled_in_place(blk);
            for v in blk.iter_mut() {
                *v *= inv_sqrt_d;
            }
        }
        for (d_val, &s_val) in dst.iter_mut().zip(signs.iter()) {
            *d_val *= s_val;
        }
    }
    Ok(())
}

/// Applies unnormalized Paley `H_12` (with `PALEY_QR_MOD11`) or `H_12^T` (with
/// `PALEY_QNR_MOD11`) across 12 contiguous length-`m` blocks in `dst`.
#[inline]
fn apply_paley_h12_blocks(dst: &mut [f32], m: usize, offsets: &[usize; 5]) {
    for j in 0..m {
        let v0 = dst[j];
        let mut w = [0.0_f32; 11];
        for (k, slot) in w.iter_mut().enumerate() {
            *slot = dst[(k + 1) * m + j];
        }
        // Pairwise tree reduction matches the NEON sum order for tight FP64 parity.
        let s11 = (((w[0] + w[1]) + (w[2] + w[3])) + ((w[4] + w[5]) + (w[6] + w[7])))
            + ((w[8] + w[9]) + w[10]);
        dst[j] = v0 + s11;
        let base = v0 - s11;
        for r in 0..11 {
            let pos = (w[(r + offsets[0]) % 11] + w[(r + offsets[1]) % 11])
                + ((w[(r + offsets[2]) % 11] + w[(r + offsets[3]) % 11])
                    + w[(r + offsets[4]) % 11]);
            dst[(r + 1) * m + j] = 2.0_f32 * pos + base;
        }
    }
}

/// Dispatches forward vector rotation according to the canonical [`RotMode`].
///
/// # Errors
/// Returns an error for reserved `rotMode = 3`, `rotMode = 4` (which is fused
/// into the PCA projection matvec rather than applied as a standalone FWHT),
/// invalid dimensions, or non-finite inputs.
pub fn rotate_vectors(
    mode: RotMode,
    input: &[f32],
    dim: usize,
    seed: u64,
    out: &mut [f32],
) -> Result<(), VpackError> {
    match mode {
        RotMode::Fwht128x2 => {
            let (r1, r2) = make_fwht_signs(dim, seed)?;
            fwht128x2_with_signs(input, dim, &r1, &r2, out)
        }
        RotMode::Q3Fwht => rotate_q3_fwht(input, dim, seed, out),
        RotMode::H12PaleyFwht => rotate_h12_paley_fwht(input, dim, seed, out),
        RotMode::ReservedRht128OnePass => Err(VpackError::unsupported(
            "rotMode=3 (rht128_1pass) is permanently reserved and unsupported",
        )),
        RotMode::FusedPcaRot => Err(VpackError::invalid_argument(
            "rotMode=4 (fused_pca_rot) is folded into pcaProjection and has no standalone FWHT",
        )),
    }
}

const fn assert_send_sync<T: Send + Sync>() {}
const _: () = assert_send_sync::<RotMode>();
const _: () = assert_send_sync::<NumpyPcg64>();

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;

    use super::{
        DEFAULT_FWHT_SEED, NumpyPcg64, PALEY_QR_MOD11, RotMode, fwht128x2,
        fwht128x2_inverse_with_signs, make_fwht_signs, make_rotation_signs,
        rotate_h12_paley_fwht_inverse_with_signs, rotate_h12_paley_fwht_with_signs,
        rotate_q3_fwht_inverse_with_signs, rotate_q3_fwht_with_signs, sqrt_f64_no_std,
        validate_v3_dim,
    };

    fn fwht_f64_ref(buf: &mut [f64]) {
        let n = buf.len();
        let mut h = 1;
        while h < n {
            let step = h << 1;
            for chunk in buf.chunks_exact_mut(step) {
                let (lo, hi) = chunk.split_at_mut(h);
                for (a, b) in lo.iter_mut().zip(hi.iter_mut()) {
                    let u = *a;
                    let v = *b;
                    *a = u + v;
                    *b = u - v;
                }
            }
            h = step;
        }
    }

    #[expect(clippy::cast_precision_loss, reason = "small test dimension <= 1536")]
    fn q3_f64_ref(row: &[f32], signs: &[f32]) -> Vec<f64> {
        let d = row.len();
        let n = d / 3;
        let inv_sqrt_n = 1.0_f64 / sqrt_f64_no_std(n as f64);
        let mut y: Vec<f64> = row
            .iter()
            .zip(signs.iter())
            .map(|(&x, &s)| f64::from(x) * f64::from(s))
            .collect();
        for blk in y.chunks_exact_mut(n) {
            fwht_f64_ref(blk);
            for v in blk.iter_mut() {
                *v *= inv_sqrt_n;
            }
        }
        let mut out = vec![0.0_f64; d];
        for j in 0..n {
            let v0 = y[j];
            let v1 = y[n + j];
            let v2 = y[2 * n + j];
            let shift = (-2.0_f64 / 3.0_f64) * (v0 + v1 + v2);
            out[j] = v0 + shift;
            out[n + j] = v1 + shift;
            out[2 * n + j] = v2 + shift;
        }
        out
    }

    #[expect(clippy::cast_precision_loss, reason = "small test dimension <= 1536")]
    fn h12_f64_ref(row: &[f32], signs: &[f32]) -> Vec<f64> {
        let d = row.len();
        let m = d / 12;
        let inv_sqrt_d = 1.0_f64 / sqrt_f64_no_std(d as f64);
        let mut y: Vec<f64> = row
            .iter()
            .zip(signs.iter())
            .map(|(&x, &s)| f64::from(x) * f64::from(s))
            .collect();
        for blk in y.chunks_exact_mut(m) {
            fwht_f64_ref(blk);
            for v in blk.iter_mut() {
                *v *= inv_sqrt_d;
            }
        }
        let mut out = vec![0.0_f64; d];
        for j in 0..m {
            let v0 = y[j];
            let mut s11 = 0.0_f64;
            for k in 0..11 {
                s11 += y[(k + 1) * m + j];
            }
            out[j] = v0 + s11;
            for r in 0..11 {
                let mut acc = v0;
                for c in 0..11 {
                    let diff = (c + 11 - r) % 11;
                    let h = if PALEY_QR_MOD11.contains(&diff) {
                        1.0_f64
                    } else {
                        -1.0_f64
                    };
                    acc += h * y[(c + 1) * m + j];
                }
                out[(r + 1) * m + j] = acc;
            }
        }
        out
    }

    #[test]
    fn numpy_pcg64_exact_seed_and_signs_parity() {
        // Golden NumPy 2.x PCG64 outputs verified directly against `np.random.default_rng`.
        let cases: &[(u64, u64, [f32; 16])] = &[
            (
                0,
                0xa30f_ebcf_d9c2_825f,
                [
                    1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
                    1.0, 1.0,
                ],
            ),
            (
                1,
                0x8306_bdf3_7922_e4ff,
                [
                    -1.0, 1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, -1.0, -1.0, 1.0,
                    -1.0, -1.0,
                ],
            ),
            (
                42,
                0xc621_fbcd_16d9_2688,
                [
                    -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0,
                    1.0, 1.0,
                ],
            ),
            (
                2026,
                0x2dce_ac04_da12_f9aa,
                [
                    1.0, -1.0, -1.0, 1.0, -1.0, -1.0, -1.0, -1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0,
                    1.0, -1.0,
                ],
            ),
        ];

        for &(seed, expected_raw0, expected_signs) in cases {
            let mut raw_rng = NumpyPcg64::from_seed(seed);
            assert_eq!(
                raw_rng.next_u64(),
                expected_raw0,
                "raw0 mismatch seed={seed}"
            );

            let mut sign_rng = NumpyPcg64::from_seed(seed);
            let signs = sign_rng.next_rademacher_signs(16);
            assert_eq!(
                signs.as_slice(),
                expected_signs.as_slice(),
                "signs seed={seed}"
            );
        }
    }

    #[test]
    fn fwht128x2_orthogonality_and_inverse() {
        for &dim in &[128usize, 384, 512, 768, 1024, 1536] {
            let (r1, r2) = make_fwht_signs(dim, DEFAULT_FWHT_SEED).expect("signs");
            let mut x = Vec::with_capacity(2 * dim);
            for i in 0..(2 * dim) {
                #[expect(clippy::cast_precision_loss, reason = "small test index")]
                let v = ((i * 17 + 3) % 29) as f32 * 0.03 - 0.4;
                x.push(v);
            }
            let y = fwht128x2(&x, dim, DEFAULT_FWHT_SEED).expect("fwht");
            let mut rec = vec![0.0_f32; x.len()];
            fwht128x2_inverse_with_signs(&y, dim, &r1, &r2, &mut rec).expect("inv");
            let mut max_err = 0.0_f32;
            for (&a, &b) in x.iter().zip(rec.iter()) {
                max_err = max_err.max((a - b).abs());
            }
            assert!(max_err <= 2e-6, "fwht128x2 inv err {max_err} for dim={dim}");
        }
    }

    #[test]
    fn q3_and_paley_h12_fp64_parity_across_dims_and_batches() {
        let dims = [96usize, 192, 384, 768, 1536];
        let batches = [1usize, 2, 4, 8, 16, 64];

        for &dim in &dims {
            let signs = make_rotation_signs(dim, DEFAULT_FWHT_SEED).expect("signs");
            for &batch in &batches {
                let mut x = vec![0.0_f32; batch * dim];
                for b in 0..batch {
                    let mut norm2 = 0.0_f64;
                    for j in 0..dim {
                        // Deterministic pseudo-random unit-norm test vectors.
                        let idx = b * dim + j;
                        #[expect(clippy::cast_precision_loss, reason = "small test index")]
                        let raw = (((idx.wrapping_mul(2_654_435_761) >> 16) & 0x3FF) as f64)
                            * (1.0 / 512.0)
                            - 1.0;
                        norm2 += raw * raw;
                        #[expect(clippy::cast_possible_truncation, reason = "test input f32")]
                        {
                            x[idx] = raw as f32;
                        }
                    }
                    let inv = 1.0 / sqrt_f64_no_std(norm2);
                    for j in 0..dim {
                        #[expect(clippy::cast_possible_truncation, reason = "test input f32")]
                        {
                            x[b * dim + j] = (f64::from(x[b * dim + j]) * inv) as f32;
                        }
                    }
                }

                // Q3 forward parity + exact inverse.
                let mut out_q3 = vec![0.0_f32; batch * dim];
                rotate_q3_fwht_with_signs(&x, dim, &signs, &mut out_q3).expect("q3");
                let mut rec_q3 = vec![0.0_f32; batch * dim];
                rotate_q3_fwht_inverse_with_signs(&out_q3, dim, &signs, &mut rec_q3)
                    .expect("q3 inv");

                // Paley H12 forward parity + exact inverse.
                let mut out_h12 = vec![0.0_f32; batch * dim];
                rotate_h12_paley_fwht_with_signs(&x, dim, &signs, &mut out_h12).expect("h12");
                let mut rec_h12 = vec![0.0_f32; batch * dim];
                rotate_h12_paley_fwht_inverse_with_signs(&out_h12, dim, &signs, &mut rec_h12)
                    .expect("h12 inv");

                let mut max_q3_err = 0.0_f64;
                let mut max_h12_err = 0.0_f64;
                let mut max_q3_inv = 0.0_f32;
                let mut max_h12_inv = 0.0_f32;
                for b in 0..batch {
                    let row = &x[b * dim..(b + 1) * dim];
                    let expected_q3 = q3_f64_ref(row, &signs);
                    let expected_h12 = h12_f64_ref(row, &signs);
                    for j in 0..dim {
                        let e_q3 = (f64::from(out_q3[b * dim + j]) - expected_q3[j]).abs();
                        let e_h12 = (f64::from(out_h12[b * dim + j]) - expected_h12[j]).abs();
                        max_q3_err = max_q3_err.max(e_q3);
                        max_h12_err = max_h12_err.max(e_h12);
                        max_q3_inv = max_q3_inv.max((rec_q3[b * dim + j] - row[j]).abs());
                        max_h12_inv = max_h12_inv.max((rec_h12[b * dim + j] - row[j]).abs());
                    }
                }
                assert!(
                    max_q3_err <= 2e-6,
                    "Q3 parity failed for d={dim} B={batch}: {max_q3_err}"
                );
                assert!(
                    max_h12_err <= 2e-6,
                    "H12 parity failed for d={dim} B={batch}: {max_h12_err}"
                );
                assert!(
                    max_q3_inv <= 2e-6,
                    "Q3 inverse failed for d={dim} B={batch}: {max_q3_inv}"
                );
                assert!(
                    max_h12_inv <= 2e-6,
                    "H12 inverse failed for d={dim} B={batch}: {max_h12_inv}"
                );
            }
        }
    }

    #[test]
    fn zero_norm_exact_zero_and_non_finite_fail_closed() {
        let dim = 192;
        let signs = make_rotation_signs(dim, DEFAULT_FWHT_SEED).expect("signs");
        let zero = vec![0.0_f32; dim];
        let mut out = vec![123.0_f32; dim];

        rotate_q3_fwht_with_signs(&zero, dim, &signs, &mut out).expect("q3 zero");
        assert!(out.iter().all(|&v| v == 0.0 && v.is_sign_positive()));

        out.fill(-9.0);
        rotate_h12_paley_fwht_with_signs(&zero, dim, &signs, &mut out).expect("h12 zero");
        assert!(out.iter().all(|&v| v == 0.0 && v.is_sign_positive()));

        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut bad_in = vec![0.1_f32; dim];
            bad_in[17] = bad;
            let mut guard = vec![42.0_f32; dim];
            let err_q3 = rotate_q3_fwht_with_signs(&bad_in, dim, &signs, &mut guard).unwrap_err();
            assert!(err_q3.is_non_finite());
            assert!(guard.iter().all(|v| v.to_bits() == 42.0_f32.to_bits()));

            let err_h12 =
                rotate_h12_paley_fwht_with_signs(&bad_in, dim, &signs, &mut guard).unwrap_err();
            assert!(err_h12.is_non_finite());
            assert!(guard.iter().all(|v| v.to_bits() == 42.0_f32.to_bits()));
        }

        // Reserved rotMode=3 must always fail closed.
        assert!(RotMode::from_u64(3).unwrap_err().is_unsupported());
        assert!(
            validate_v3_dim(128, RotMode::ReservedRht128OnePass, false)
                .unwrap_err()
                .is_unsupported()
        );
    }
}
