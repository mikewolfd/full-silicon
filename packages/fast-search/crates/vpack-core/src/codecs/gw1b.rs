//! Goemans-Williamson 1-bit (`gw1b_fwht`) `1bQ` and 4-bit `RaBitQ` (`4bQ`) scorers.
//!
//! Matches `fast_search.codecs.gw1b` and `examples/vpack-webgpu/vpack.js` to
//! `<= 2e-6`, supporting both `1bQ` (`cos(ham * pi / D)`) and zero-rebuild `4bQ`
//! asymmetric bitplane popcount with `alpha*(q)` cone projection.

// Rust guideline compliant 2026-02-21

use alloc::vec;
use alloc::vec::Vec;

use crate::codecs::cone::scale_cone_score;
use crate::error::VpackError;
use crate::fp16::f16_bits_to_f32;
use crate::math::{PI_F64, cos_f32, floor_f32, sqrt_f32};
use crate::simd_wasm::{xor_popcnt_4planes_u32, xor_popcnt_u32, xor_popcnt_u32_4docs};
use crate::topk::{AllowBitset, MinTopK, UNFILLED_SENTINEL_SCORE, fill_non_finite_topk};

/// Query quantization mode for `gw1b_fwht` (`1bQ` symmetric vs `4bQ` asymmetric `RaBitQ`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Gw1bQueryMode {
    /// Classic 1-bit Goemans-Williamson sign query (`cos(ham * pi / D)`).
    OneBitQ,
    /// Default 4-bit asymmetric `RaBitQ` bitplane popcount (`+1..+4 pp` accuracy at zero rebuild).
    #[default]
    FourBitQ,
}

/// Packs sign bits (`x >= 0.0`) of `q_rot` (`dim % 32 == 0`) into little-endian `u32` words.
#[must_use]
pub fn pack_sign_bits_u32(q_rot: &[f32]) -> Vec<u32> {
    let n_words = q_rot.len() / 32;
    let mut words = vec![0u32; n_words];
    for (wi, dst) in words.iter_mut().enumerate() {
        let mut w = 0u32;
        let base = wi * 32;
        for bit in 0..32 {
            if q_rot[base + bit] >= 0.0_f32 {
                w |= 1u32 << bit;
            }
        }
        *dst = w;
    }
    words
}

/// Quantizes `q_rot` (`dim % 32 == 0`) into 4 `RaBitQ` bitplanes (`[4 * (dim / 32)]`) + `delta`.
///
/// Matches `fast_search.codecs.gw1b.quantize_query_4bit_planes_cpu` bit-for-bit.
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "clamped grid level in [0.0, 15.0] fits cleanly in u8"
)]
pub fn quantize_query_4bit_planes(q_rot: &[f32]) -> (Vec<u32>, f32) {
    let n_words = q_rot.len() / 32;
    let mut q_max = 0.0_f32;
    for &v in q_rot {
        let av = v.abs();
        if av > q_max {
            q_max = av;
        }
    }
    let delta = if q_max >= 1e-12_f32 {
        q_max / 15.0_f32
    } else {
        0.0_f32
    };
    let mut planes = vec![0u32; 4 * n_words];
    if delta <= 0.0_f32 {
        return (planes, 0.0_f32);
    }
    let safe_delta = delta.max(1e-12_f32);
    for wi in 0..n_words {
        let mut p0 = 0u32;
        let mut p1 = 0u32;
        let mut p2 = 0u32;
        let mut p3 = 0u32;
        let base = wi * 32;
        for bit in 0..32 {
            let scaled = floor_f32((q_rot[base + bit] / safe_delta + 15.0_f32) * 0.5_f32 + 0.5_f32);
            let k = scaled.clamp(0.0_f32, 15.0_f32) as u8;
            let mask = 1u32 << bit;
            if (k & 1) != 0 {
                p0 |= mask;
            }
            if (k & 2) != 0 {
                p1 |= mask;
            }
            if (k & 4) != 0 {
                p2 |= mask;
            }
            if (k & 8) != 0 {
                p3 |= mask;
            }
        }
        planes[wi] = p0;
        planes[n_words + wi] = p1;
        planes[2 * n_words + wi] = p2;
        planes[3 * n_words + wi] = p3;
    }
    (planes, delta)
}

/// Computes dense `gw1b_fwht` `1bQ` scores `[num_vectors]` matching `vpack.js` and Python (`<= 2e-6`).
///
/// # Errors
/// Returns a bounds `VpackError` if `out_scores` is shorter than `num_vectors`.
#[expect(
    clippy::too_many_arguments,
    reason = "zero-copy scorer takes validated vpack v3 slices directly"
)]
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "dimension and hamming counts fit cleanly in f32/f64"
)]
pub fn score_gw1b_1bq_dense(
    q_rot: &[f32],
    q_norm: f32,
    q_const: f32,
    a_safe: f32,
    cone_active: bool,
    codes_u32: &[u32],
    norms_f16: &[u16],
    num_vectors: usize,
    allow: Option<AllowBitset<'_>>,
    out_scores: &mut [f32],
) -> Result<(), VpackError> {
    if out_scores.len() < num_vectors {
        return Err(VpackError::bounds(
            "gw1b out_scores shorter than num_vectors",
        ));
    }
    let dim = q_rot.len();
    let n_words = dim / 32;
    let q_bad = !q_const.is_finite() || !q_norm.is_finite() || q_rot.iter().any(|v| !v.is_finite());
    let q_bits = if q_bad {
        Vec::new()
    } else {
        pack_sign_bits_u32(q_rot)
    };
    let pi_over_d = (PI_F64 / (dim as f64)) as f32;
    let mut cos_lut = vec![0.0_f32; dim + 1];
    for (h, slot) in cos_lut.iter_mut().enumerate() {
        *slot = cos_f32((h as f32) * pi_over_d);
    }

    for doc_id in 0..num_vectors {
        if let Some(bs) = allow
            && !bs.is_allowed(doc_id)
        {
            out_scores[doc_id] = UNFILLED_SENTINEL_SCORE;
            continue;
        }
        if q_bad {
            out_scores[doc_id] = f32::NAN;
            continue;
        }
        let d_rn = f16_bits_to_f32(norms_f16[doc_id]);
        if d_rn.is_nan() {
            out_scores[doc_id] = f32::NAN;
            continue;
        }
        if d_rn < 0.0_f32 {
            out_scores[doc_id] = 0.0_f32;
            continue;
        }
        let d_words = &codes_u32[doc_id * n_words..(doc_id + 1) * n_words];
        let ham = xor_popcnt_u32(d_words, &q_bits) as usize;
        let raw = q_const + q_norm * d_rn * cos_lut[ham] - 0.5_f32 * d_rn * d_rn;
        out_scores[doc_id] = scale_cone_score(raw, a_safe, cone_active);
    }
    Ok(())
}

/// Computes dense `gw1b_fwht` `4bQ` `RaBitQ` scores `[num_vectors]` matching `gw1b_4bq_score_dense_cpu`.
///
/// # Errors
/// Returns a bounds `VpackError` if `out_scores` is shorter than `num_vectors`.
#[expect(
    clippy::too_many_arguments,
    reason = "zero-copy scorer takes validated vpack v3 slices directly"
)]
#[expect(
    clippy::cast_precision_loss,
    reason = "dimension and signed RaBitQ accumulator fit cleanly in f32"
)]
pub fn score_gw1b_4bq_dense(
    q_rot: &[f32],
    q_const: f32,
    a_safe: f32,
    cone_active: bool,
    codes_u32: &[u32],
    norms_f16: &[u16],
    num_vectors: usize,
    allow: Option<AllowBitset<'_>>,
    out_scores: &mut [f32],
) -> Result<(), VpackError> {
    if out_scores.len() < num_vectors {
        return Err(VpackError::bounds(
            "gw1b 4bQ out_scores shorter than num_vectors",
        ));
    }
    let dim = q_rot.len();
    let n_words = dim / 32;
    let q_bad = !q_const.is_finite() || q_rot.iter().any(|v| !v.is_finite());
    let (planes, q_delta) = if q_bad {
        (Vec::new(), f32::NAN)
    } else {
        quantize_query_4bit_planes(q_rot)
    };
    let scale_c = sqrt_f32(core::f32::consts::FRAC_PI_2) / sqrt_f32(dim as f32);
    let q_sc = scale_c * q_delta;
    let d_i32 = i32::try_from(dim).unwrap_or(0);

    for doc_id in 0..num_vectors {
        if let Some(bs) = allow
            && !bs.is_allowed(doc_id)
        {
            out_scores[doc_id] = UNFILLED_SENTINEL_SCORE;
            continue;
        }
        if q_bad {
            out_scores[doc_id] = f32::NAN;
            continue;
        }
        let d_rn = f16_bits_to_f32(norms_f16[doc_id]);
        if d_rn.is_nan() {
            out_scores[doc_id] = f32::NAN;
            continue;
        }
        if d_rn < 0.0_f32 {
            out_scores[doc_id] = 0.0_f32;
            continue;
        }
        let d_words = &codes_u32[doc_id * n_words..(doc_id + 1) * n_words];
        let [h0, h1, h2, h3] = xor_popcnt_4planes_u32(
            d_words,
            &planes[0..n_words],
            &planes[n_words..2 * n_words],
            &planes[2 * n_words..3 * n_words],
            &planes[3 * n_words..4 * n_words],
        );
        let acc = (d_i32 - 2 * i32::try_from(h0).unwrap_or(0))
            + 2 * (d_i32 - 2 * i32::try_from(h1).unwrap_or(0))
            + 4 * (d_i32 - 2 * i32::try_from(h2).unwrap_or(0))
            + 8 * (d_i32 - 2 * i32::try_from(h3).unwrap_or(0));
        let raw = q_const + (q_sc * (acc as f32) * d_rn) - 0.5_f32 * d_rn * d_rn;
        out_scores[doc_id] = scale_cone_score(raw, a_safe, cone_active);
    }
    Ok(())
}

/// Runs `gw1b_fwht` Top-K search (`use_4bq = true` for `4bQ` `RaBitQ`, `false` for `1bQ`).
///
/// # Errors
/// Returns a bounds `VpackError` if output slices are shorter than `top_k`.
#[expect(
    clippy::too_many_arguments,
    reason = "zero-copy Top-K scorer takes validated vpack v3 slices directly"
)]
pub fn topk_gw1b(
    q_rot: &[f32],
    q_norm: f32,
    q_const: f32,
    a_safe: f32,
    cone_active: bool,
    use_4bq: bool,
    codes_u32: &[u32],
    norms_f16: &[u16],
    num_vectors: usize,
    top_k: usize,
    allow: Option<AllowBitset<'_>>,
    out_ids: &mut [i32],
    out_scores: &mut [f32],
) -> Result<usize, VpackError> {
    if out_ids.len() < top_k || out_scores.len() < top_k {
        return Err(VpackError::bounds(
            "gw1b topk output slice smaller than top_k",
        ));
    }
    if top_k == 0 {
        return Ok(0);
    }
    let q_bad = !q_const.is_finite() || !q_norm.is_finite() || q_rot.iter().any(|v| !v.is_finite());
    if num_vectors == 0 || q_bad {
        fill_non_finite_topk(&mut out_ids[..top_k], &mut out_scores[..top_k])?;
        return Ok(0);
    }
    let norms_f32: Vec<f32> = norms_f16[..num_vectors]
        .iter()
        .map(|&b| f16_bits_to_f32(b))
        .collect();
    topk_gw1b_f32_norms(
        q_rot,
        q_norm,
        q_const,
        a_safe,
        cone_active,
        use_4bq,
        codes_u32,
        &norms_f32,
        num_vectors,
        top_k,
        allow,
        out_ids,
        out_scores,
    )
}

/// Runs `gw1b_fwht` Top-K search using pre-decoded `f32` norms (`cos_lut` + 4-doc SIMD popcnt).
///
/// # Errors
/// Returns a bounds `VpackError` if output slices are shorter than `top_k`.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "zero-copy Top-K scorer takes validated vpack v3 slices directly"
)]
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "dimension and popcnt accumulators fit cleanly in f32/f64"
)]
pub fn topk_gw1b_f32_norms(
    q_rot: &[f32],
    q_norm: f32,
    q_const: f32,
    a_safe: f32,
    cone_active: bool,
    use_4bq: bool,
    codes_u32: &[u32],
    norms_f32: &[f32],
    num_vectors: usize,
    top_k: usize,
    allow: Option<AllowBitset<'_>>,
    out_ids: &mut [i32],
    out_scores: &mut [f32],
) -> Result<usize, VpackError> {
    if out_ids.len() < top_k || out_scores.len() < top_k {
        return Err(VpackError::bounds(
            "gw1b topk output slice smaller than top_k",
        ));
    }
    if top_k == 0 {
        return Ok(0);
    }
    let dim = q_rot.len();
    let n_words = dim / 32;
    let q_bad = !q_const.is_finite() || !q_norm.is_finite() || q_rot.iter().any(|v| !v.is_finite());
    if num_vectors == 0 || q_bad {
        fill_non_finite_topk(&mut out_ids[..top_k], &mut out_scores[..top_k])?;
        return Ok(0);
    }

    let mut heap = MinTopK::new(top_k.min(num_vectors));
    if use_4bq {
        let (planes, q_delta) = quantize_query_4bit_planes(q_rot);
        let q_sc = (sqrt_f32(core::f32::consts::FRAC_PI_2) / sqrt_f32(dim as f32)) * q_delta;
        let d_i32 = i32::try_from(dim).unwrap_or(0);
        let p0 = &planes[0..n_words];
        let p1 = &planes[n_words..2 * n_words];
        let p2 = &planes[2 * n_words..3 * n_words];
        let p3 = &planes[3 * n_words..4 * n_words];
        for doc_id in 0..num_vectors {
            if let Some(bs) = allow
                && !bs.is_allowed(doc_id)
            {
                continue;
            }
            let d_rn = norms_f32[doc_id];
            if d_rn.is_nan() {
                continue;
            }
            let raw = if d_rn < 0.0_f32 {
                0.0_f32
            } else {
                let d_words = &codes_u32[doc_id * n_words..(doc_id + 1) * n_words];
                let [h0, h1, h2, h3] = xor_popcnt_4planes_u32(d_words, p0, p1, p2, p3);
                let acc = (d_i32 - 2 * i32::try_from(h0).unwrap_or(0))
                    + 2 * (d_i32 - 2 * i32::try_from(h1).unwrap_or(0))
                    + 4 * (d_i32 - 2 * i32::try_from(h2).unwrap_or(0))
                    + 8 * (d_i32 - 2 * i32::try_from(h3).unwrap_or(0));
                q_const + (q_sc * (acc as f32) * d_rn) - 0.5_f32 * d_rn * d_rn
            };
            if heap.len() < heap.capacity() || raw >= heap.threshold() {
                heap.push(raw, i32::try_from(doc_id).unwrap_or(i32::MAX));
            }
        }
    } else {
        let q_bits = pack_sign_bits_u32(q_rot);
        let pi_over_d = (PI_F64 / (dim as f64)) as f32;
        let mut cos_lut = vec![0.0_f32; dim + 1];
        for (h, slot) in cos_lut.iter_mut().enumerate() {
            *slot = q_norm * cos_f32((h as f32) * pi_over_d);
        }

        let mut doc_id = 0usize;
        if allow.is_none() {
            while doc_id + 4 <= num_vectors {
                let b0 = doc_id * n_words;
                let h4 = xor_popcnt_u32_4docs(
                    &q_bits,
                    &codes_u32[b0..b0 + n_words],
                    &codes_u32[b0 + n_words..b0 + 2 * n_words],
                    &codes_u32[b0 + 2 * n_words..b0 + 3 * n_words],
                    &codes_u32[b0 + 3 * n_words..b0 + 4 * n_words],
                );
                for j in 0..4 {
                    let id = doc_id + j;
                    let d_rn = norms_f32[id];
                    if d_rn.is_nan() {
                        continue;
                    }
                    let raw = if d_rn < 0.0_f32 {
                        0.0_f32
                    } else {
                        q_const + d_rn * (cos_lut[h4[j] as usize] - 0.5_f32 * d_rn)
                    };
                    if heap.len() < heap.capacity() || raw >= heap.threshold() {
                        heap.push(raw, i32::try_from(id).unwrap_or(i32::MAX));
                    }
                }
                doc_id += 4;
            }
        }
        while doc_id < num_vectors {
            if let Some(bs) = allow
                && !bs.is_allowed(doc_id)
            {
                doc_id += 1;
                continue;
            }
            let d_rn = norms_f32[doc_id];
            if !d_rn.is_nan() {
                let raw = if d_rn < 0.0_f32 {
                    0.0_f32
                } else {
                    let d_words = &codes_u32[doc_id * n_words..(doc_id + 1) * n_words];
                    let ham = xor_popcnt_u32(d_words, &q_bits) as usize;
                    q_const + d_rn * (cos_lut[ham] - 0.5_f32 * d_rn)
                };
                if heap.len() < heap.capacity() || raw >= heap.threshold() {
                    heap.push(raw, i32::try_from(doc_id).unwrap_or(i32::MAX));
                }
            }
            doc_id += 1;
        }
    }
    let cnt = heap.len().min(top_k);
    heap.finalize_into(&mut out_ids[..top_k], &mut out_scores[..top_k])?;
    if cone_active {
        for sc in &mut out_scores[..cnt] {
            *sc = scale_cone_score(*sc, a_safe, true);
        }
    }
    Ok(cnt)
}
