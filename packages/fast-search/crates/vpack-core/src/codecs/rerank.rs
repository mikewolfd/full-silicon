//! Stage-2 exact and packed dense rerankers (`FP16`, `Packed10`, `Grouped9`).
//!
//! Matches `fast_search.codecs.packed10`, `fast_search.codecs.grouped9`, and
//! `vpack.js` FP16 rerank with deterministic `(-score, id)` ordering and zero
//! `unsafe` code.

// Rust guideline compliant 2026-02-21

use alloc::format;
use alloc::vec::Vec;

use crate::error::VpackError;
use crate::format::vpack_v3::PackedRerankPrecision;
use crate::fp16::f16_bits_to_f32;
use crate::simd_wasm::dot_f32_f16;
use crate::topk::{UNFILLED_SENTINEL_ID, UNFILLED_SENTINEL_SCORE, is_better_hit};

/// Validated zero-copy view over `Packed10` (`rerank_p10`) byte planes.
#[derive(Debug, Clone, Copy)]
pub struct Packed10View<'a> {
    n_vecs: usize,
    dim: usize,
    high_bytes: &'a [u8],
    low_bytes: &'a [u8],
    scale_bytes: &'a [u8],
}

impl<'a> Packed10View<'a> {
    /// Parses a contiguous `Packed10` payload (`high[N, D]`, `low[N, D/4]`, `scales_f16[N]`).
    ///
    /// # Errors
    /// Returns a `VpackError` if `dim` is not divisible by 4 or byte length mismatches.
    pub fn from_bytes(bytes: &'a [u8], n_vecs: usize, dim: usize) -> Result<Self, VpackError> {
        if dim == 0 || dim % 4 != 0 {
            return Err(VpackError::dim_mismatch(format!(
                "Packed10 requires dim > 0 divisible by 4, got {dim}"
            )));
        }
        let high_len = n_vecs
            .checked_mul(dim)
            .ok_or_else(|| VpackError::bounds("Packed10 high plane length overflow"))?;
        let low_len = n_vecs
            .checked_mul(dim / 4)
            .ok_or_else(|| VpackError::bounds("Packed10 low plane length overflow"))?;
        let scale_len = n_vecs
            .checked_mul(2)
            .ok_or_else(|| VpackError::bounds("Packed10 scale plane length overflow"))?;
        let total = high_len
            .checked_add(low_len)
            .and_then(|v| v.checked_add(scale_len))
            .ok_or_else(|| VpackError::bounds("Packed10 total length overflow"))?;
        if bytes.len() != total {
            return Err(VpackError::bounds(format!(
                "Packed10 byte length {} != expected {total} (n={n_vecs}, dim={dim})",
                bytes.len()
            )));
        }
        let high_bytes = &bytes[..high_len];
        let low_bytes = &bytes[high_len..high_len + low_len];
        let scale_bytes = &bytes[high_len + low_len..];
        Ok(Self {
            n_vecs,
            dim,
            high_bytes,
            low_bytes,
            scale_bytes,
        })
    }

    /// Computes the Stage-2 `Packed10` inner product between `q_norm` and vector `vidx`.
    ///
    /// Returns `f32::NEG_INFINITY` for out-of-range `vidx`.
    #[must_use]
    pub fn score_row(&self, q_norm: &[f32], vidx: usize) -> f32 {
        if vidx >= self.n_vecs || q_norm.len() < self.dim {
            return f32::NEG_INFINITY;
        }
        let h_row = &self.high_bytes[vidx * self.dim..(vidx + 1) * self.dim];
        let low_stride = self.dim / 4;
        let l_row = &self.low_bytes[vidx * low_stride..(vidx + 1) * low_stride];
        let s_off = vidx * 2;
        let scale_bits = u16::from_le_bytes([self.scale_bytes[s_off], self.scale_bytes[s_off + 1]]);
        let scale = f16_bits_to_f32(scale_bits);

        #[cfg(feature = "native-simd")]
        if let Some(dot) = crate::native::packed10(q_norm, h_row, l_row) {
            return dot * scale;
        }
        let mut acc0 = 0.0_f32;
        let mut acc1 = 0.0_f32;
        let mut acc2 = 0.0_f32;
        let mut acc3 = 0.0_f32;

        for (j, &lb) in l_row.iter().enumerate() {
            let d = j * 4;
            let v0 = i32::from(i8::from_ne_bytes([h_row[d]])) * 4 + i32::from(lb & 3);
            let v1 = i32::from(i8::from_ne_bytes([h_row[d + 1]])) * 4 + i32::from((lb >> 2) & 3);
            let v2 = i32::from(i8::from_ne_bytes([h_row[d + 2]])) * 4 + i32::from((lb >> 4) & 3);
            let v3 = i32::from(i8::from_ne_bytes([h_row[d + 3]])) * 4 + i32::from((lb >> 6) & 3);
            #[expect(
                clippy::cast_precision_loss,
                reason = "10-bit integer [-511, 511] fits exactly in f32 mantissa"
            )]
            {
                acc0 += q_norm[d] * (v0 as f32);
                acc1 += q_norm[d + 1] * (v1 as f32);
                acc2 += q_norm[d + 2] * (v2 as f32);
                acc3 += q_norm[d + 3] * (v3 as f32);
            }
        }
        ((acc0 + acc1) + (acc2 + acc3)) * scale
    }

    /// Returns the number of stored vectors.
    #[must_use]
    pub const fn num_vectors(&self) -> usize {
        self.n_vecs
    }

    /// Returns the vector dimensionality.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }
}

/// Validated zero-copy view over `Grouped9` (`rerank_g9`) byte planes.
#[derive(Debug, Clone, Copy)]
pub struct Grouped9View<'a> {
    n_vecs: usize,
    dim: usize,
    high_bytes: &'a [u8],
    low_bytes: &'a [u8],
    scale_bytes: &'a [u8],
}

impl<'a> Grouped9View<'a> {
    /// Parses a contiguous `Grouped9` payload (`high[N, D]`, `low[N, D/8]`, `scales_f16[N, D/16]`).
    ///
    /// # Errors
    /// Returns a `VpackError` if `dim` is not divisible by 16 or byte length mismatches.
    pub fn from_bytes(bytes: &'a [u8], n_vecs: usize, dim: usize) -> Result<Self, VpackError> {
        if dim == 0 || dim % 16 != 0 {
            return Err(VpackError::dim_mismatch(format!(
                "Grouped9 requires dim > 0 divisible by 16, got {dim}"
            )));
        }
        let high_len = n_vecs
            .checked_mul(dim)
            .ok_or_else(|| VpackError::bounds("Grouped9 high plane length overflow"))?;
        let low_len = n_vecs
            .checked_mul(dim / 8)
            .ok_or_else(|| VpackError::bounds("Grouped9 low plane length overflow"))?;
        let scale_len = n_vecs
            .checked_mul(2 * (dim / 16))
            .ok_or_else(|| VpackError::bounds("Grouped9 scale plane length overflow"))?;
        let total = high_len
            .checked_add(low_len)
            .and_then(|v| v.checked_add(scale_len))
            .ok_or_else(|| VpackError::bounds("Grouped9 total length overflow"))?;
        if bytes.len() != total {
            return Err(VpackError::bounds(format!(
                "Grouped9 byte length {} != expected {total} (n={n_vecs}, dim={dim})",
                bytes.len()
            )));
        }
        let high_bytes = &bytes[..high_len];
        let low_bytes = &bytes[high_len..high_len + low_len];
        let scale_bytes = &bytes[high_len + low_len..];
        Ok(Self {
            n_vecs,
            dim,
            high_bytes,
            low_bytes,
            scale_bytes,
        })
    }

    /// Computes the Stage-2 `Grouped9` inner product between `q_norm` and vector `vidx`.
    ///
    /// Returns `f32::NEG_INFINITY` for out-of-range `vidx`.
    #[must_use]
    pub fn score_row(&self, q_norm: &[f32], vidx: usize) -> f32 {
        if vidx >= self.n_vecs || q_norm.len() < self.dim {
            return f32::NEG_INFINITY;
        }
        let h_row = &self.high_bytes[vidx * self.dim..(vidx + 1) * self.dim];
        let low_stride = self.dim / 8;
        let l_row = &self.low_bytes[vidx * low_stride..(vidx + 1) * low_stride];
        let n_groups = self.dim / 16;
        let s_row = &self.scale_bytes[vidx * n_groups * 2..(vidx + 1) * n_groups * 2];

        #[cfg(feature = "native-simd")]
        if let Some(dot) = crate::native::grouped9(q_norm, h_row, l_row, s_row) {
            return dot;
        }
        let mut total = 0.0_f32;
        for g in 0..n_groups {
            let d_base = g * 16;
            let b0 = l_row[g * 2];
            let b1 = l_row[g * 2 + 1];
            let scale_bits = u16::from_le_bytes([s_row[g * 2], s_row[g * 2 + 1]]);
            let scale = f16_bits_to_f32(scale_bits);

            let mut sub = 0.0_f32;
            for bit in 0..8 {
                let d0 = d_base + bit;
                let v0 = i32::from(i8::from_ne_bytes([h_row[d0]])) * 2 + i32::from((b0 >> bit) & 1);
                let d1 = d_base + 8 + bit;
                let v1 = i32::from(i8::from_ne_bytes([h_row[d1]])) * 2 + i32::from((b1 >> bit) & 1);
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "9-bit integer [-255, 255] fits exactly in f32 mantissa"
                )]
                {
                    sub += q_norm[d0] * (v0 as f32) + q_norm[d1] * (v1 as f32);
                }
            }
            total += sub * scale;
        }
        total
    }

    /// Returns the number of stored vectors.
    #[must_use]
    pub const fn num_vectors(&self) -> usize {
        self.n_vecs
    }

    /// Returns the vector dimensionality.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }
}

/// Borrowed Stage-2 reranker payload (`FP16`, `Packed10`, or `Grouped9`).
#[derive(Debug, Clone, Copy)]
pub enum RerankView<'a> {
    /// Raw little-endian `float16[N, input_dim]` vectors.
    Fp16 {
        /// Row-major `u16` IEEE-754 binary16 matrix (`[n_vecs * dim]`).
        bits: &'a [u16],
        /// Number of vectors.
        n_vecs: usize,
        /// Vector dimension (`input_dim`).
        dim: usize,
    },
    /// Raw unaligned `float16` bytes (`2 * N * input_dim` bytes).
    Fp16Bytes {
        /// Row-major little-endian `float16` byte buffer.
        bytes: &'a [u8],
        /// Number of vectors.
        n_vecs: usize,
        /// Vector dimension (`input_dim`).
        dim: usize,
    },
    /// 10-bit per-row packed refinement (`rerank_p10`).
    Packed10(Packed10View<'a>),
    /// 9-bit per-16D-group refinement (`rerank_g9`).
    Grouped9(Grouped9View<'a>),
}

impl<'a> RerankView<'a> {
    /// Builds a `RerankView` from a packed-precision byte payload (`Packed10` or `Grouped9`).
    ///
    /// # Errors
    /// Returns a `VpackError` on dimension or byte-length mismatch.
    pub fn from_packed_bytes(
        precision: PackedRerankPrecision,
        bytes: &'a [u8],
        n_vecs: usize,
        dim: usize,
    ) -> Result<Self, VpackError> {
        match precision {
            PackedRerankPrecision::Packed10 => Ok(Self::Packed10(Packed10View::from_bytes(
                bytes, n_vecs, dim,
            )?)),
            PackedRerankPrecision::Grouped9 => Ok(Self::Grouped9(Grouped9View::from_bytes(
                bytes, n_vecs, dim,
            )?)),
        }
    }

    /// Computes the Stage-2 inner product for candidate vector `vidx`.
    #[must_use]
    pub fn score_row(&self, q_norm: &[f32], vidx: usize) -> f32 {
        match *self {
            Self::Fp16 { bits, n_vecs, dim } => {
                if vidx >= n_vecs || q_norm.len() < dim {
                    return f32::NEG_INFINITY;
                }
                let row = &bits[vidx * dim..(vidx + 1) * dim];
                dot_f32_f16(&q_norm[..dim], row)
            }
            Self::Fp16Bytes { bytes, n_vecs, dim } => {
                if vidx >= n_vecs || q_norm.len() < dim {
                    return f32::NEG_INFINITY;
                }
                let row_bytes = &bytes[vidx * dim * 2..(vidx + 1) * dim * 2];
                let mut acc = 0.0_f32;
                for d in 0..dim {
                    let bits = u16::from_le_bytes([row_bytes[d * 2], row_bytes[d * 2 + 1]]);
                    acc += q_norm[d] * f16_bits_to_f32(bits);
                }
                acc
            }
            Self::Packed10(v) => v.score_row(q_norm, vidx),
            Self::Grouped9(v) => v.score_row(q_norm, vidx),
        }
    }

    /// Reranks `cand_ids` against `q_norm` and writes the top `top_k` sorted hits.
    ///
    /// Preserves exact `(-score, id)` tie breaking and fills unfilled slots with
    /// `(-1, -1e30f32)`. Returns the number of valid hits written (`<= top_k`).
    pub fn rerank_topk(
        &self,
        q_norm: &[f32],
        cand_ids: &[i32],
        top_k: usize,
        out_ids: &mut [i32],
        out_scores: &mut [f32],
    ) -> usize {
        let k = top_k.min(out_ids.len()).min(out_scores.len());
        if k == 0 {
            return 0;
        }
        let mut scored: Vec<(f32, i32)> = Vec::with_capacity(cand_ids.len());
        for &cid in cand_ids {
            if cid < 0 {
                continue;
            }
            let Ok(vidx) = usize::try_from(cid) else {
                continue;
            };
            let s = self.score_row(q_norm, vidx);
            if s.is_finite() {
                scored.push((s, cid));
            }
        }
        scored.sort_unstable_by(|a, b| {
            if is_better_hit(a.0, a.1, b.0, b.1) {
                core::cmp::Ordering::Less
            } else if is_better_hit(b.0, b.1, a.0, a.1) {
                core::cmp::Ordering::Greater
            } else {
                core::cmp::Ordering::Equal
            }
        });
        let valid = scored.len().min(k);
        for i in 0..valid {
            out_scores[i] = scored[i].0;
            out_ids[i] = scored[i].1;
        }
        for i in valid..k {
            out_ids[i] = UNFILLED_SENTINEL_ID;
            out_scores[i] = UNFILLED_SENTINEL_SCORE;
        }
        valid
    }
}
