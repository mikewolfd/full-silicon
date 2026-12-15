//! Optional Tier-0 `StaRSE` 1-bit MSB-first static dense encoder (`--features starse`).
//!
//! Gated behind the opt-in `starse` Cargo feature so default `vpack-core.wasm`
//! omits killed H4 `StaRSE` code while retaining full bit-exact `.fsq1` parity
//! for verification and opt-in builds.

// Rust guideline compliant 2026-02-21

use alloc::format;
use alloc::vec::Vec;

use crate::error::VpackError;
use crate::format::fsq1::Fsq1View;
use crate::format::view::AlignedBytes;
use crate::fp16::f16_bits_to_f32;
use crate::math::sqrt_f32;

/// Owned Tier-0 `StaRSE` 1-bit static dense encoder (`starse_signs_u8` + `starse_norms_f16`).
#[derive(Debug, Clone)]
pub struct StarseEncoder {
    vocab_size: usize,
    dim: usize,
    l2_normalize_output: bool,
    scale_inv_sqrt_dim: bool,
    signs_u8: Vec<u8>,
    norms_f32: Vec<f32>,
    vocab_remap: Option<Vec<u32>>,
}

impl StarseEncoder {
    /// Parses a `.fsq1` buffer containing a `"starse"` capability section.
    ///
    /// # Errors
    /// Returns a `VpackError` if the `.fsq1` container lacks a valid `"starse"` descriptor.
    pub fn from_fsq1_bytes(bytes: &[u8]) -> Result<Self, VpackError> {
        let aligned = AlignedBytes::from_slice(bytes);
        let view = Fsq1View::parse(aligned.as_bytes())?;
        let scfg = view.header().starse.as_ref().ok_or_else(|| {
            VpackError::invalid_format(".fsq1 container missing 'starse' descriptor")
        })?;

        let signs_u8 = view.section_bytes(&scfg.signs_section)?.to_vec();
        let norm_bits = view.section_f16_bits(&scfg.norms_section, scfg.vocab_size)?;
        let norms_f32: Vec<f32> = norm_bits.iter().map(|&b| f16_bits_to_f32(b)).collect();

        let vocab_remap = if let Some(ref rname) = scfg.vocab_remap_section {
            let sp = view.header().sections.get(rname).ok_or_else(|| {
                VpackError::invalid_format(format!("missing starse remap section '{rname}'"))
            })?;
            if sp.nbytes % 4 != 0 {
                return Err(VpackError::bounds(
                    "starse vocab_remap_u32 length not divisible by 4",
                ));
            }
            Some(view.section_u32(rname, sp.nbytes / 4)?.to_vec())
        } else {
            None
        };

        Ok(Self {
            vocab_size: scfg.vocab_size,
            dim: scfg.dim,
            l2_normalize_output: view.header().l2_normalize_output,
            scale_inv_sqrt_dim: scfg.scale_inv_sqrt_dim,
            signs_u8,
            norms_f32,
            vocab_remap,
        })
    }

    /// Returns output embedding dimension.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Returns vocabulary row count.
    #[must_use]
    pub const fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Encodes `token_ids` into `out_vec[..self.dim]` in FP32 with exact zero-norm safety.
    ///
    /// Returns the number of output dimensions written (`self.dim`).
    ///
    /// # Errors
    /// Returns a bounds `VpackError` if `out_vec.len() < self.dim`.
    pub fn encode_ids(&self, token_ids: &[u32], out_vec: &mut [f32]) -> Result<usize, VpackError> {
        if out_vec.len() < self.dim {
            return Err(VpackError::bounds(format!(
                "StarseEncoder output slice len {} < dim {}",
                out_vec.len(),
                self.dim
            )));
        }
        let out = &mut out_vec[..self.dim];
        out.fill(0.0_f32);
        let row_bytes = self.dim / 8;

        for &raw_tid in token_ids {
            let tid = if let Some(ref remap) = self.vocab_remap {
                match remap.get(raw_tid as usize) {
                    Some(&mapped) => mapped as usize,
                    None => continue,
                }
            } else {
                raw_tid as usize
            };
            if tid >= self.vocab_size {
                continue;
            }
            let w = self.norms_f32[tid];
            if w == 0.0_f32 || !w.is_finite() {
                continue;
            }
            let row = &self.signs_u8[tid * row_bytes..(tid + 1) * row_bytes];
            for (bi, &byte) in row.iter().enumerate() {
                let d0 = bi * 8;
                for bit in 0..8 {
                    let sign = if ((byte >> (7 - bit)) & 1) != 0 {
                        w
                    } else {
                        -w
                    };
                    out[d0 + bit] += sign;
                }
            }
        }

        if self.scale_inv_sqrt_dim {
            #[expect(
                clippy::cast_precision_loss,
                reason = "dim <= 4096 fits exactly in f32"
            )]
            let s = 1.0_f32 / sqrt_f32(self.dim as f32);
            for v in out.iter_mut() {
                *v *= s;
            }
        }

        if self.l2_normalize_output {
            let mut sq = 0.0_f32;
            for &v in out.iter() {
                sq += v * v;
            }
            let norm = sqrt_f32(sq);
            if norm > 1e-12_f32 {
                let inv = 1.0_f32 / norm;
                for v in out.iter_mut() {
                    *v *= inv;
                }
            } else {
                out.fill(0.0_f32);
            }
        }

        Ok(self.dim)
    }
}
