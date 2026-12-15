//! Odd Scalar Quantization (`osq_2b`, `osq_4b`, `ntq_4b`, `ecsq_4b`) scorers.
//!
//! Matches `fast_search.codecs.osq` bit-for-bit on `quantMode = 0` (`OSQ-4b`),
//! `quantMode = 1` (`NTQ-4b`, 16-entry `i8x16.swizzle` LUT), `quantMode = 2`
//! (`ECSQ-4b`, `u(k) = k - 8`), and `osq_2b` 32-vector `FastScan` + exact FP32
//! polish, honoring the `.vpack v3` zero-norm sentinel (`bias > 0.0 -> 0.0`)
//! while preserving interior `d == mu` rows (`(0.0, -0.0)`).

// Rust guideline compliant 2026-02-21

use alloc::vec;
use alloc::vec::Vec;

use crate::codecs::cone::scale_cone_score;
use crate::error::VpackError;
use crate::format::vpack_v3::QuantMode;
use crate::fp16::f16_bits_to_f32;
use crate::math::{lround_f32, round_ties_even_f32};
use crate::simd_wasm::{
    fastscan_block32_u8, ntq_4b_dot_i8, osq_4b_dot_i8, osq_4b_dot_i16, osq_4b_dot_i16_4rows,
};
use crate::topk::{
    AllowBitset, MinTopK, ScoreId, UNFILLED_SENTINEL_ID, UNFILLED_SENTINEL_SCORE,
    fill_non_finite_topk, is_better_hit,
};

/// Exact 16-entry `i8` conditional-normal Lloyd-Max LUT for `NTQ-4b` (`quantMode = 1`).
pub const NTQ_4B_CENTROIDS_I8: [i8; 16] = [
    -104, -79, -62, -48, -36, -25, -15, -5, 5, 15, 25, 36, 48, 62, 79, 104,
];

/// Exact FP32 scale multiplying `NTQ_4B_CENTROIDS_I8` (`2.732590 / 104.0`).
pub const NTQ_4B_I8_SCALE: f32 = 0.026_274_904_f32;

/// Exact FP32 conditional-normal centroids for `NTQ-4b` reference scoring.
pub const NTQ_4B_CENTROIDS_F32: [f32; 16] = [
    -2.732_59_f32,
    -2.069_018,
    -1.618_047,
    -1.256_231,
    -0.942_341,
    -0.656_759,
    -0.388_048,
    -0.128_395,
    0.128_395,
    0.388_048,
    0.656_759,
    0.942_341,
    1.256_231,
    1.618_047,
    2.069_018,
    2.732_59,
];

/// Quantized symmetric `i8` query representation for `osq_4b` / `ntq_4b` / `ecsq_4b`.
#[derive(Debug, Clone)]
pub struct QuantizedOsqQuery {
    /// Symmetric `i8` coordinates in `[-127, 127]`.
    pub q_i8: Vec<i8>,
    /// Per-query scale `absmax / 127.0` (`0.0` for zero queries).
    pub q_scale: f32,
    /// Sum of `q_i8` elements as `i32`.
    pub q_sum_i32: i32,
    /// True if any input coordinate was non-finite.
    pub is_bad: bool,
}

/// Quantizes a rotated query row `[dim]` to symmetric `i8` matching `quantize_osq_query_i8`.
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "clamped values in [-127.0, 127.0] fit losslessly in i8"
)]
pub fn quantize_osq_query_i8(q_rot: &[f32]) -> QuantizedOsqQuery {
    let mut absmax = 0.0_f32;
    for &v in q_rot {
        if !v.is_finite() {
            return QuantizedOsqQuery {
                q_i8: vec![0i8; q_rot.len()],
                q_scale: 0.0,
                q_sum_i32: 0,
                is_bad: true,
            };
        }
        let av = v.abs();
        if av > absmax {
            absmax = av;
        }
    }
    let q_scale = if absmax > 1e-12_f32 {
        absmax / 127.0_f32
    } else {
        0.0_f32
    };
    let mut q_i8 = vec![0i8; q_rot.len()];
    let mut q_sum_i32 = 0i32;
    if q_scale > 0.0_f32 {
        let inv = 1.0_f32 / q_scale;
        for (dst, &v) in q_i8.iter_mut().zip(q_rot.iter()) {
            let qv = round_ties_even_f32(v * inv).clamp(-127.0_f32, 127.0_f32) as i8;
            *dst = qv;
            q_sum_i32 += i32::from(qv);
        }
    }
    QuantizedOsqQuery {
        q_i8,
        q_scale,
        q_sum_i32,
        is_bad: false,
    }
}

/// Finalizes one OSQ document score, honoring zero-norm sentinels (`bias > 0.0 -> 0.0`).
#[inline]
#[must_use]
pub fn finalize_osq_score(q_const: f32, dot_val: f32, sc_bits: u16, bi_bits: u16) -> f32 {
    let sc = f16_bits_to_f32(sc_bits);
    let bi = f16_bits_to_f32(bi_bits);
    if sc.is_nan() || bi.is_nan() {
        return f32::NAN;
    }
    if bi > 0.0_f32 {
        return 0.0_f32;
    }
    q_const + dot_val * sc + bi
}

/// Builds exact FP32 `[dim / 2, 16]` LUT for 2D odd-grid `osq_2b` subvectors `{-3,-1,+1,+3}^2`.
#[must_use]
pub fn build_osq_2b_f32_lut(q_rot: &[f32]) -> Vec<f32> {
    const LEV: [f32; 4] = [-3.0, -1.0, 1.0, 3.0];
    let m = q_rot.len() / 2;
    let mut out = vec![0.0_f32; m * 16];
    for mi in 0..m {
        let qa = q_rot[2 * mi];
        let qb = q_rot[2 * mi + 1];
        let dst = &mut out[mi * 16..(mi + 1) * 16];
        for (b, &lb) in LEV.iter().enumerate() {
            let vb = qb * lb;
            let base = b << 2;
            dst[base] = qa * (-3.0) + vb;
            dst[base + 1] = -qa + vb;
            dst[base + 2] = qa + vb;
            dst[base + 3] = qa * 3.0 + vb;
        }
    }
    out
}

/// Evaluates exact FP32 `osq_2b` `dot(q_rot, u_doc)` for one document inside `fastscan_32` blocks.
#[must_use]
#[inline]
pub fn eval_osq_2b_exact_doc(
    lut_f32: &[f32],
    blk_packed: &[u8],
    m_pairs: usize,
    doc_id: usize,
) -> f32 {
    let blk = doc_id >> 5;
    let lane = doc_id & 31;
    let base = blk * m_pairs * 32 + lane;
    let mut acc0 = 0.0_f32;
    let mut acc1 = 0.0_f32;
    for mp in 0..m_pairs {
        let byte_val = blk_packed[base + mp * 32];
        acc0 += lut_f32[(2 * mp) * 16 + usize::from(byte_val & 0x0F)];
        acc1 += lut_f32[(2 * mp + 1) * 16 + usize::from(byte_val >> 4)];
    }
    acc0 + acc1
}

/// Computes exact FP32 dense scores `[num_vectors]` for `osq_2b` (`fastscan_32`).
///
/// # Errors
/// Returns a dimension or bounds `VpackError` when input slices disagree.
#[expect(
    clippy::too_many_arguments,
    reason = "zero-copy dense scorer takes validated vpack v3 slices directly"
)]
pub fn score_osq_2b_dense(
    q_rot: &[f32],
    q_const: f32,
    a_safe: f32,
    cone_active: bool,
    blk_packed: &[u8],
    scale_bias_f16: &[u16],
    num_vectors: usize,
    allow: Option<AllowBitset<'_>>,
    out_scores: &mut [f32],
) -> Result<(), VpackError> {
    if out_scores.len() < num_vectors {
        return Err(VpackError::bounds(
            "osq_2b out_scores shorter than num_vectors",
        ));
    }
    if num_vectors == 0 {
        return Ok(());
    }
    let dim = q_rot.len();
    let m_pairs = dim / 4;
    let n_blocks = num_vectors.div_ceil(32);
    let q_bad = !q_const.is_finite() || q_rot.iter().any(|v| !v.is_finite());
    let lut_f32 = if q_bad {
        Vec::new()
    } else {
        build_osq_2b_f32_lut(q_rot)
    };

    for b in 0..n_blocks {
        let d0 = b * 32;
        let lim = 32.min(num_vectors - d0);
        if q_bad {
            for j in 0..lim {
                let id = d0 + j;
                out_scores[id] = if allow.is_none_or(|bs| bs.is_allowed(id)) {
                    f32::NAN
                } else {
                    UNFILLED_SENTINEL_SCORE
                };
            }
            continue;
        }
        let bp = &blk_packed[b * m_pairs * 32..(b + 1) * m_pairs * 32];
        let mut acc = [0.0_f32; 32];
        for mp in 0..m_pairs {
            let ll = &lut_f32[(2 * mp) * 16..(2 * mp + 1) * 16];
            let lh = &lut_f32[(2 * mp + 1) * 16..(2 * mp + 2) * 16];
            let row = &bp[mp * 32..(mp + 1) * 32];
            for j in 0..lim {
                let c = row[j];
                acc[j] += ll[usize::from(c & 0x0F)] + lh[usize::from(c >> 4)];
            }
        }
        for (j, &acc_val) in acc.iter().enumerate().take(lim) {
            let id = d0 + j;
            if let Some(bs) = allow
                && !bs.is_allowed(id)
            {
                out_scores[id] = UNFILLED_SENTINEL_SCORE;
                continue;
            }
            let raw = finalize_osq_score(
                q_const,
                acc_val,
                scale_bias_f16[id * 2],
                scale_bias_f16[id * 2 + 1],
            );
            out_scores[id] = scale_cone_score(raw, a_safe, cone_active);
        }
    }
    Ok(())
}

/// Runs `osq_2b` 7-bit LUT `FastScan` Top-K with optional exact FP32 polish (`polish_extra`).
///
/// # Errors
/// Returns a `VpackError` if output slices have mismatched lengths.
#[expect(
    clippy::too_many_arguments,
    reason = "low-level zero-copy scorer takes validated vpack v3 slices directly"
)]
pub fn topk_osq_2b_fastscan(
    q_rot: &[f32],
    q_const: f32,
    a_safe: f32,
    cone_active: bool,
    blk_packed: &[u8],
    scale_bias_f16: &[u16],
    num_vectors: usize,
    top_k: usize,
    polish_extra: usize,
    allow: Option<AllowBitset<'_>>,
    out_ids: &mut [i32],
    out_scores: &mut [f32],
) -> Result<usize, VpackError> {
    if out_ids.len() < top_k || out_scores.len() < top_k {
        return Err(VpackError::bounds(
            "osq_2b topk output slice smaller than top_k",
        ));
    }
    if top_k == 0 {
        return Ok(0);
    }
    let q_bad = !q_const.is_finite() || q_rot.iter().any(|v| !v.is_finite());
    if num_vectors == 0 || q_bad {
        fill_non_finite_topk(&mut out_ids[..top_k], &mut out_scores[..top_k])?;
        return Ok(0);
    }
    let sb_f32: Vec<f32> = scale_bias_f16[..num_vectors * 2]
        .iter()
        .map(|&b| f16_bits_to_f32(b))
        .collect();
    topk_osq_2b_fastscan_f32_sb(
        q_rot,
        q_const,
        a_safe,
        cone_active,
        blk_packed,
        &sb_f32,
        num_vectors,
        top_k,
        polish_extra,
        allow,
        out_ids,
        out_scores,
    )
}

/// Runs `osq_2b` 7-bit LUT `FastScan` Top-K with pre-decoded `scale_bias_f32`.
///
/// # Errors
/// Returns a `VpackError` if output slices have mismatched lengths.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "low-level zero-copy scorer takes validated vpack v3 slices directly"
)]
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "7-bit LUT sums and quantized entries fit cleanly in f32 and u8"
)]
pub fn topk_osq_2b_fastscan_f32_sb(
    q_rot: &[f32],
    q_const: f32,
    a_safe: f32,
    cone_active: bool,
    blk_packed: &[u8],
    scale_bias_f32: &[f32],
    num_vectors: usize,
    top_k: usize,
    polish_extra: usize,
    allow: Option<AllowBitset<'_>>,
    out_ids: &mut [i32],
    out_scores: &mut [f32],
) -> Result<usize, VpackError> {
    if out_ids.len() < top_k || out_scores.len() < top_k {
        return Err(VpackError::bounds(
            "osq_2b topk output slice smaller than top_k",
        ));
    }
    if top_k == 0 {
        return Ok(0);
    }
    let q_bad = !q_const.is_finite() || q_rot.iter().any(|v| !v.is_finite());
    if num_vectors == 0 || q_bad {
        fill_non_finite_topk(&mut out_ids[..top_k], &mut out_scores[..top_k])?;
        return Ok(0);
    }

    let dim = q_rot.len();
    let m = dim / 2;
    let m_pairs = dim / 4;
    let n_blocks = num_vectors.div_ceil(32);
    let eff_k = top_k.min(num_vectors);
    let do_polish = polish_extra > 0;
    let heap_cap = if do_polish {
        num_vectors.min(eff_k + polish_extra)
    } else {
        eff_k
    };

    let lut_f32 = build_osq_2b_f32_lut(q_rot);
    let mut smin = vec![0.0_f32; m];
    let mut sum_min = 0.0_f32;
    let mut max_span = 0.0_f32;
    for mi in 0..m {
        let row = &lut_f32[mi * 16..(mi + 1) * 16];
        let mut mn = row[0];
        let mut mx = row[0];
        for &v in &row[1..] {
            if v < mn {
                mn = v;
            }
            if v > mx {
                mx = v;
            }
        }
        smin[mi] = mn;
        sum_min += mn;
        let sp = mx - mn;
        if sp > max_span {
            max_span = sp;
        }
    }
    let eff_span = if max_span > 1e-12_f32 {
        max_span
    } else {
        1.0_f32
    };
    let lsc = if max_span > 1e-12_f32 {
        eff_span / 127.0_f32
    } else {
        0.0_f32
    };
    let inv_sc = if max_span > 1e-12_f32 {
        127.0_f32 / eff_span
    } else {
        0.0_f32
    };
    let lbi = sum_min;

    let mut lut_q = vec![0u8; m * 16];
    for mi in 0..m {
        let mn = smin[mi];
        let src = &lut_f32[mi * 16..(mi + 1) * 16];
        let dst = &mut lut_q[mi * 16..(mi + 1) * 16];
        for j in 0..16 {
            let qv = lround_f32((src[j] - mn) * inv_sc).clamp(0, 127);
            dst[j] = qv as u8;
        }
    }

    let mut heap = MinTopK::new(heap_cap);
    let mut acc = [0u32; 32];
    for b in 0..n_blocks {
        let d0 = b * 32;
        let lim = 32.min(num_vectors - d0);
        if let Some(bs) = allow {
            let w_idx = b >> 1;
            let shift = (b & 1) * 32;
            let half = ((bs.words()[w_idx] >> shift) & 0xFFFF_FFFF) as u32;
            let valid_mask = if lim == 32 {
                u32::MAX
            } else {
                (1u32 << lim) - 1
            };
            if (half & valid_mask) == 0 {
                continue;
            }
        }
        let bp = &blk_packed[b * m_pairs * 32..(b + 1) * m_pairs * 32];
        fastscan_block32_u8(bp, &lut_q, m_pairs, &mut acc);
        let sb_blk = &scale_bias_f32[d0 * 2..(d0 + lim) * 2];
        for (j, &acc_val) in acc.iter().enumerate().take(lim) {
            let id = d0 + j;
            if let Some(bs) = allow
                && !bs.is_allowed(id)
            {
                continue;
            }
            let sc = sb_blk[j * 2];
            let bi = sb_blk[j * 2 + 1];
            if sc.is_nan() || bi.is_nan() {
                continue;
            }
            let tot = if bi > 0.0_f32 {
                0.0_f32
            } else {
                q_const + (lbi + lsc * (acc_val as f32)) * sc + bi
            };
            if heap.len() < heap.capacity() || tot >= heap.threshold() {
                heap.push(tot, i32::try_from(id).unwrap_or(i32::MAX));
            }
        }
    }

    let mut cands = heap.into_sorted_vec();
    if do_polish {
        let mut polished = Vec::with_capacity(cands.len());
        for cand in cands {
            let doc_id = usize::try_from(cand.id).unwrap_or(0);
            let dot = eval_osq_2b_exact_doc(&lut_f32, blk_packed, m_pairs, doc_id);
            let sc = scale_bias_f32[doc_id * 2];
            let bi = scale_bias_f32[doc_id * 2 + 1];
            let exact = if sc.is_nan() || bi.is_nan() {
                f32::NAN
            } else if bi > 0.0_f32 {
                0.0_f32
            } else {
                q_const + dot * sc + bi
            };
            if !exact.is_nan() {
                polished.push(ScoreId::new(
                    scale_cone_score(exact, a_safe, cone_active),
                    cand.id,
                ));
            }
        }
        polished.sort_unstable_by(|a, b| {
            if is_better_hit(a.score, a.id, b.score, b.id) {
                core::cmp::Ordering::Less
            } else if is_better_hit(b.score, b.id, a.score, a.id) {
                core::cmp::Ordering::Greater
            } else {
                core::cmp::Ordering::Equal
            }
        });
        cands = polished;
    } else if cone_active {
        for cand in &mut cands {
            cand.score = scale_cone_score(cand.score, a_safe, true);
        }
    }

    let take = cands.len().min(top_k);
    for i in 0..take {
        out_ids[i] = cands[i].id;
        out_scores[i] = cands[i].score;
    }
    for i in take..top_k {
        out_ids[i] = UNFILLED_SENTINEL_ID;
        out_scores[i] = UNFILLED_SENTINEL_SCORE;
    }
    Ok(take)
}

/// Evaluates one `osq_4b` / `ntq_4b` / `ecsq_4b` document score using `i8` SIMD dot product.
#[inline]
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    reason = "int32 dot product over <= 4096D 4-bit codes is well within f32 dynamic range"
)]
pub fn eval_osq_4b_doc_i8(
    q: &QuantizedOsqQuery,
    q_const: f32,
    quant_mode: QuantMode,
    row_codes: &[u8],
    sc_bits: u16,
    bi_bits: u16,
) -> f32 {
    let ip_f32 = match quant_mode {
        QuantMode::OsqUniform => {
            let dot = osq_4b_dot_i8(&q.q_i8, row_codes);
            let q_sum = 15.0_f32 * (q.q_sum_i32 as f32) * q.q_scale;
            (dot as f32) * (2.0_f32 * q.q_scale) - q_sum
        }
        QuantMode::Ntq4b => {
            let dot = ntq_4b_dot_i8(&q.q_i8, row_codes, &NTQ_4B_CENTROIDS_I8);
            (dot as f32) * (q.q_scale * NTQ_4B_I8_SCALE)
        }
        QuantMode::Ecsq4b => {
            let dot = osq_4b_dot_i8(&q.q_i8, row_codes);
            let q_sum8 = 8.0_f32 * (q.q_sum_i32 as f32) * q.q_scale;
            (dot as f32) * q.q_scale - q_sum8
        }
    };
    finalize_osq_score(q_const, ip_f32, sc_bits, bi_bits)
}

/// Evaluates one `osq_4b` / `ntq_4b` / `ecsq_4b` document score in exact FP32 (reference path).
#[inline]
#[must_use]
pub fn eval_osq_4b_doc_f32(
    q_rot: &[f32],
    q_const: f32,
    quant_mode: QuantMode,
    row_codes: &[u8],
    sc_bits: u16,
    bi_bits: u16,
) -> f32 {
    let n_chunks = row_codes.len() / 16;
    let mut dot = 0.0_f32;
    for c in 0..n_chunks {
        let rp = &row_codes[c * 16..(c + 1) * 16];
        let ql = &q_rot[c * 32..c * 32 + 16];
        let qh = &q_rot[c * 32 + 16..c * 32 + 32];
        for lane in 0..16 {
            let b = rp[lane];
            let lo = usize::from(b & 0x0F);
            let hi = usize::from(b >> 4);
            let (ul, uh) = match quant_mode {
                QuantMode::OsqUniform => (
                    2.0_f32 * f32::from(b & 0x0F) - 15.0_f32,
                    2.0_f32 * f32::from(b >> 4) - 15.0_f32,
                ),
                QuantMode::Ntq4b => (NTQ_4B_CENTROIDS_F32[lo], NTQ_4B_CENTROIDS_F32[hi]),
                QuantMode::Ecsq4b => (f32::from(b & 0x0F) - 8.0_f32, f32::from(b >> 4) - 8.0_f32),
            };
            dot += ql[lane] * ul + qh[lane] * uh;
        }
    }
    finalize_osq_score(q_const, dot, sc_bits, bi_bits)
}

/// Computes full dense scores `[num_vectors]` for `osq_4b` / `ntq_4b` / `ecsq_4b`.
///
/// # Errors
/// Returns a bounds `VpackError` if `out_scores` is shorter than `num_vectors`.
#[expect(
    clippy::too_many_arguments,
    reason = "dense scorer takes validated zero-copy vpack v3 slices directly"
)]
pub fn score_osq_4b_dense(
    q_rot: &[f32],
    q_const: f32,
    a_safe: f32,
    cone_active: bool,
    quant_mode: QuantMode,
    quantize_i8: bool,
    codes_4b: &[u8],
    scale_bias_f16: &[u16],
    num_vectors: usize,
    allow: Option<AllowBitset<'_>>,
    out_scores: &mut [f32],
) -> Result<(), VpackError> {
    if out_scores.len() < num_vectors {
        return Err(VpackError::bounds(
            "osq_4b out_scores shorter than num_vectors",
        ));
    }
    let row_bytes = q_rot.len() / 2;
    let q_q8 = quantize_osq_query_i8(q_rot);
    let q_bad = q_q8.is_bad || !q_const.is_finite();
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
        let code_row = &codes_4b[doc_id * row_bytes..(doc_id + 1) * row_bytes];
        let raw_score = if quantize_i8 {
            eval_osq_4b_doc_i8(
                &q_q8,
                q_const,
                quant_mode,
                code_row,
                scale_bias_f16[doc_id * 2],
                scale_bias_f16[doc_id * 2 + 1],
            )
        } else {
            eval_osq_4b_doc_f32(
                q_rot,
                q_const,
                quant_mode,
                code_row,
                scale_bias_f16[doc_id * 2],
                scale_bias_f16[doc_id * 2 + 1],
            )
        };
        out_scores[doc_id] = scale_cone_score(raw_score, a_safe, cone_active);
    }
    Ok(())
}

/// Runs `osq_4b` / `ntq_4b` / `ecsq_4b` `i8` SIMD Top-K search.
///
/// # Errors
/// Returns a bounds `VpackError` if output slices are shorter than `top_k`.
#[expect(
    clippy::too_many_arguments,
    reason = "zero-copy Top-K scorer takes validated vpack v3 slices directly"
)]
pub fn topk_osq_4b(
    q_rot: &[f32],
    q_const: f32,
    a_safe: f32,
    cone_active: bool,
    quant_mode: QuantMode,
    codes_4b: &[u8],
    scale_bias_f16: &[u16],
    num_vectors: usize,
    top_k: usize,
    allow: Option<AllowBitset<'_>>,
    out_ids: &mut [i32],
    out_scores: &mut [f32],
) -> Result<usize, VpackError> {
    if out_ids.len() < top_k || out_scores.len() < top_k {
        return Err(VpackError::bounds(
            "osq_4b topk output slice smaller than top_k",
        ));
    }
    if top_k == 0 {
        return Ok(0);
    }
    if num_vectors == 0 || !q_const.is_finite() || q_rot.iter().any(|v| !v.is_finite()) {
        fill_non_finite_topk(&mut out_ids[..top_k], &mut out_scores[..top_k])?;
        return Ok(0);
    }
    let sb_f32: Vec<f32> = scale_bias_f16[..num_vectors * 2]
        .iter()
        .map(|&b| f16_bits_to_f32(b))
        .collect();
    topk_osq_4b_f32_sb(
        q_rot,
        q_const,
        a_safe,
        cone_active,
        quant_mode,
        codes_4b,
        &sb_f32,
        num_vectors,
        top_k,
        allow,
        out_ids,
        out_scores,
    )
}

/// Runs `osq_4b` / `ntq_4b` / `ecsq_4b` 4-row pre-extended `i16` SIMD Top-K using `scale_bias_f32`.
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
    reason = "int32 dot product over <= 4096D 4-bit codes fits cleanly in f32"
)]
pub fn topk_osq_4b_f32_sb(
    q_rot: &[f32],
    q_const: f32,
    a_safe: f32,
    cone_active: bool,
    quant_mode: QuantMode,
    codes_4b: &[u8],
    scale_bias_f32: &[f32],
    num_vectors: usize,
    top_k: usize,
    allow: Option<AllowBitset<'_>>,
    out_ids: &mut [i32],
    out_scores: &mut [f32],
) -> Result<usize, VpackError> {
    if out_ids.len() < top_k || out_scores.len() < top_k {
        return Err(VpackError::bounds(
            "osq_4b topk output slice smaller than top_k",
        ));
    }
    if top_k == 0 {
        return Ok(0);
    }
    let q_q8 = quantize_osq_query_i8(q_rot);
    if num_vectors == 0 || q_q8.is_bad || !q_const.is_finite() {
        fill_non_finite_topk(&mut out_ids[..top_k], &mut out_scores[..top_k])?;
        return Ok(0);
    }

    let row_bytes = q_rot.len() / 2;
    let q_sum_osq = 15.0_f32 * (q_q8.q_sum_i32 as f32) * q_q8.q_scale;
    let q_sum_ecsq = 8.0_f32 * (q_q8.q_sum_i32 as f32) * q_q8.q_scale;
    let q_2sc = 2.0_f32 * q_q8.q_scale;
    let q_ntq_sc = q_q8.q_scale * NTQ_4B_I8_SCALE;

    let mut heap = MinTopK::new(top_k.min(num_vectors));
    if quant_mode == QuantMode::Ntq4b {
        for doc_id in 0..num_vectors {
            if let Some(bs) = allow
                && !bs.is_allowed(doc_id)
            {
                continue;
            }
            let code_row = &codes_4b[doc_id * row_bytes..(doc_id + 1) * row_bytes];
            let ip_f32 =
                (ntq_4b_dot_i8(&q_q8.q_i8, code_row, &NTQ_4B_CENTROIDS_I8) as f32) * q_ntq_sc;
            let sc = scale_bias_f32[doc_id * 2];
            let bi = scale_bias_f32[doc_id * 2 + 1];
            if sc.is_nan() || bi.is_nan() {
                continue;
            }
            let raw_score = if bi > 0.0_f32 {
                0.0_f32
            } else {
                q_const + ip_f32 * sc + bi
            };
            if heap.len() < heap.capacity() || raw_score >= heap.threshold() {
                heap.push(raw_score, i32::try_from(doc_id).unwrap_or(i32::MAX));
            }
        }
    } else {
        let q_i16: Vec<i16> = q_q8.q_i8.iter().map(|&v| i16::from(v)).collect();
        let (mul_sc, sub_bias) = if quant_mode == QuantMode::OsqUniform {
            (q_2sc, q_sum_osq)
        } else {
            (q_q8.q_scale, q_sum_ecsq)
        };
        let mut doc_id = 0usize;
        if allow.is_none() {
            while doc_id + 4 <= num_vectors {
                let b0 = doc_id * row_bytes;
                let dots = osq_4b_dot_i16_4rows(
                    &q_i16,
                    &codes_4b[b0..b0 + row_bytes],
                    &codes_4b[b0 + row_bytes..b0 + 2 * row_bytes],
                    &codes_4b[b0 + 2 * row_bytes..b0 + 3 * row_bytes],
                    &codes_4b[b0 + 3 * row_bytes..b0 + 4 * row_bytes],
                );
                let sb_base = doc_id * 2;
                for j in 0..4 {
                    let sc = scale_bias_f32[sb_base + j * 2];
                    let bi = scale_bias_f32[sb_base + j * 2 + 1];
                    if sc.is_nan() || bi.is_nan() {
                        continue;
                    }
                    let raw_score = if bi > 0.0_f32 {
                        0.0_f32
                    } else {
                        q_const + ((dots[j] as f32) * mul_sc - sub_bias) * sc + bi
                    };
                    if heap.len() < heap.capacity() || raw_score >= heap.threshold() {
                        heap.push(raw_score, i32::try_from(doc_id + j).unwrap_or(i32::MAX));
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
            let code_row = &codes_4b[doc_id * row_bytes..(doc_id + 1) * row_bytes];
            let dot = osq_4b_dot_i16(&q_i16, code_row);
            let sc = scale_bias_f32[doc_id * 2];
            let bi = scale_bias_f32[doc_id * 2 + 1];
            if !sc.is_nan() && !bi.is_nan() {
                let raw_score = if bi > 0.0_f32 {
                    0.0_f32
                } else {
                    q_const + ((dot as f32) * mul_sc - sub_bias) * sc + bi
                };
                if heap.len() < heap.capacity() || raw_score >= heap.threshold() {
                    heap.push(raw_score, i32::try_from(doc_id).unwrap_or(i32::MAX));
                }
            }
            doc_id += 1;
        }
    }
    let count = heap.len().min(top_k);
    heap.finalize_into(&mut out_ids[..top_k], &mut out_scores[..top_k])?;
    if cone_active {
        for sc in &mut out_scores[..count] {
            *sc = scale_cone_score(*sc, a_safe, true);
        }
    }
    Ok(count)
}
