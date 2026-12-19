//! `PQ4D-C16` dense scorer and zero-storage `band_quic` boundary-band polish (`fs-nund`).
//!
//! Provides exact FP32 scoring over `.vpack v3` `codes_u32` (`<= 2e-6` vs Python
//! and WebGPU), 32-vector `FastScan` block packing, and the `fs-nund` Mode-3
//! adaptive boundary-band FP32 polish (`lut_bits = 6`, `QMAX = 63`, `z = 3.5`,
//! two-register exact fast-path certificate + fail-safe expansion) achieving
//! `0/10,000` top-10 loss at zero extra storage.

// Rust guideline compliant 2026-02-21

use alloc::vec;
use alloc::vec::Vec;

use crate::codecs::cone::scale_cone_score;
use crate::error::VpackError;
use crate::fp16::f16_bits_to_f32;
use crate::math::{lround_f32, sqrt_f32};
use crate::simd_wasm::fastscan_block32_u8_lut6;
use crate::topk::{
    AllowBitset, MinTopK, ScoreId, UNFILLED_SENTINEL_ID, UNFILLED_SENTINEL_SCORE,
    fill_non_finite_topk, is_better_hit,
};

/// Default `band_quic` uncertainty multiplier (`z = 3.5`, `fs-nund`).
pub const BAND_QUIC_DEFAULT_Z: f32 = 3.5_f32;
/// Default `band_quic` LUT quantization maximum (`6`-bit `QMAX = 63`).
pub const PQ4D_LUT6_QMAX: i32 = 63;

/// Configuration parameters for zero-storage `fs-nund` `band_quic` FP32 polish.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BandQuicConfig {
    /// Extra Stage-1 shortlist candidates retained above `top_k` (`16..=24` default).
    pub polish_extra: usize,
    /// Standard-deviation confidence multiplier (`3.5` default for `0/10,000` parity).
    pub z_mult: f32,
}

impl Default for BandQuicConfig {
    fn default() -> Self {
        Self {
            polish_extra: 24,
            z_mult: BAND_QUIC_DEFAULT_Z,
        }
    }
}

/// Builds exact FP32 `[G, 16]` PQ4D LUT (`G = dim / 4`) for one rotated query.
#[must_use]
pub fn build_pq4d_f32_lut(q_rot: &[f32], codebook_f32: &[f32]) -> Vec<f32> {
    let g = q_rot.len() / 4;
    let mut lut = vec![0.0_f32; g * 16];
    for gi in 0..g {
        let q0 = q_rot[gi * 4];
        let q1 = q_rot[gi * 4 + 1];
        let q2 = q_rot[gi * 4 + 2];
        let q3 = q_rot[gi * 4 + 3];
        let dst = &mut lut[gi * 16..(gi + 1) * 16];
        for c in 0..16 {
            let cb = &codebook_f32[c * 4..(c + 1) * 4];
            dst[c] = q0 * cb[0] + q1 * cb[1] + q2 * cb[2] + q3 * cb[3];
        }
    }
    lut
}

/// Quantizes an FP32 PQ4D LUT `[G, 16]` to `qmax` (`63` for 6-bit, `127` for 7-bit) unsigned bytes.
///
/// Returns `(lut_u8, lut_scale, lut_bias)`.
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "QMAX in {63, 127, 255} fits cleanly in f32 and u8"
)]
pub fn quantize_pq4d_lut(lut_f32: &[f32], qmax: i32) -> (Vec<u8>, f32, f32) {
    let g = lut_f32.len() / 16;
    let mut smin = vec![0.0_f32; g];
    let mut sum_min = 0.0_f32;
    let mut max_span = 0.0_f32;
    for gi in 0..g {
        let row = &lut_f32[gi * 16..(gi + 1) * 16];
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
        smin[gi] = mn;
        sum_min += mn;
        let sp = mx - mn;
        if sp > max_span {
            max_span = sp;
        }
    }
    let qmax_f = qmax as f32;
    let sc = if max_span > 1e-12_f32 {
        max_span / qmax_f
    } else {
        0.0_f32
    };
    let inv_sc = if max_span > 1e-12_f32 {
        qmax_f / max_span
    } else {
        0.0_f32
    };
    let mut lut_u8 = vec![0u8; g * 16];
    for gi in 0..g {
        let mn = smin[gi];
        let src = &lut_f32[gi * 16..(gi + 1) * 16];
        let dst = &mut lut_u8[gi * 16..(gi + 1) * 16];
        for c in 0..16 {
            let qv = lround_f32((src[c] - mn) * inv_sc).clamp(0, qmax);
            dst[c] = qv as u8;
        }
    }
    (lut_u8, sc, sum_min)
}

/// Evaluates exact FP32 `pq4d_c16` score for one document from `.vpack v3` `codes_u32`.
#[must_use]
#[inline]
pub fn eval_pq4d_exact_u32(
    lut_f32: &[f32],
    doc_words: &[u32],
    q_const: f32,
    sc_bits: u16,
    bi_bits: u16,
) -> f32 {
    let sc = f16_bits_to_f32(sc_bits);
    let bi = f16_bits_to_f32(bi_bits);
    if sc.is_nan() || bi.is_nan() {
        return f32::NAN;
    }
    if bi > 0.0_f32 {
        return 0.0_f32;
    }
    let mut sum = 0.0_f32;
    for (wi, &word_in) in doc_words.iter().enumerate() {
        let mut word = word_in;
        let base_g = wi * 8;
        for j in 0..8 {
            sum += lut_f32[(base_g + j) * 16 + usize::try_from(word & 0x0F).unwrap_or(0)];
            word >>= 4;
        }
    }
    q_const + bi + sc * sum
}

/// Score a filtered subset from contiguous little-endian archive rows.
/// Keep the two accumulation lanes of the packed scorer for near ties.
pub(super) fn subset_topk(
    query: &super::cone::PreparedQuery,
    codebook: &[f32],
    codes: &[u8],
    scale_bias: &[f32],
    mask: &AllowBitset<'_>,
    apply_cone: bool,
    output: (&mut [i32], &mut [f32]),
) -> Result<usize, VpackError> {
    let (ids, scores) = output;
    let lut = build_pq4d_f32_lut(&query.q_rot, codebook);
    let width = query.q_rot.len() / 8;
    let mut top = MinTopK::new(ids.len());
    for id in mask.allowed_ids() {
        let scale = scale_bias[id * 2];
        let bias = scale_bias[id * 2 + 1];
        if scale.is_nan() || bias.is_nan() {
            continue;
        }
        let mut score = 0.0;
        if bias <= 0.0 {
            let mut low = 0.0;
            let mut high = 0.0;
            for (group, &byte) in codes[id * width..(id + 1) * width].iter().enumerate() {
                low += lut[group * 32 + usize::from(byte & 15)];
                high += lut[group * 32 + 16 + usize::from(byte >> 4)];
            }
            score = query.q_const + bias + scale * (low + high);
        }
        top.push(
            scale_cone_score(score, query.a_safe, apply_cone && query.cone_active),
            i32::try_from(id).unwrap_or(i32::MAX),
        );
    }
    top.finalize_into(ids, scores)?;
    Ok(top.len())
}

/// Evaluates raw FP32 PQ4D dot product for one document inside `FastScan` `packed_blocks`.
#[must_use]
#[inline]
pub fn eval_pq4d_raw_dot_packed(
    lut_f32: &[f32],
    packed_blocks: &[u8],
    n_bytes: usize,
    doc_id: usize,
) -> f32 {
    let blk = doc_id >> 5;
    let lane = doc_id & 31;
    let base = blk * n_bytes * 32 + lane;
    let mut acc0 = 0.0_f32;
    let mut acc1 = 0.0_f32;
    for bi_idx in 0..n_bytes {
        let b = packed_blocks[base + bi_idx * 32];
        acc0 += lut_f32[(2 * bi_idx) * 16 + usize::from(b & 0x0F)];
        acc1 += lut_f32[(2 * bi_idx + 1) * 16 + usize::from(b >> 4)];
    }
    acc0 + acc1
}

/// Evaluates exact FP32 `pq4d_c16` score for one document inside `FastScan` `packed_blocks`.
#[must_use]
#[inline]
pub fn eval_pq4d_exact_packed(
    lut_f32: &[f32],
    packed_blocks: &[u8],
    n_bytes: usize,
    doc_id: usize,
    q_const: f32,
    sc_bits: u16,
    bi_bits: u16,
) -> f32 {
    let sc = f16_bits_to_f32(sc_bits);
    let bi = f16_bits_to_f32(bi_bits);
    if sc.is_nan() || bi.is_nan() {
        return f32::NAN;
    }
    if bi > 0.0_f32 {
        return 0.0_f32;
    }
    let blk = doc_id >> 5;
    let lane = doc_id & 31;
    let base = blk * n_bytes * 32 + lane;
    let mut acc0 = 0.0_f32;
    let mut acc1 = 0.0_f32;
    for bi_idx in 0..n_bytes {
        let b = packed_blocks[base + bi_idx * 32];
        acc0 += lut_f32[(2 * bi_idx) * 16 + usize::from(b & 0x0F)];
        acc1 += lut_f32[(2 * bi_idx + 1) * 16 + usize::from(b >> 4)];
    }
    q_const + bi + sc * (acc0 + acc1)
}

/// Transposes `.vpack v3` `codes_u32` (`[N, D/32]`) into 32-vector `FastScan` `[n_blocks, D/8, 32]` bytes.
#[must_use]
pub fn pack_pq4d_fastscan_blocks(codes_u32: &[u32], num_vectors: usize, dim: usize) -> Vec<u8> {
    let n_words = dim / 32;
    let n_bytes = dim / 8;
    let n_blocks = num_vectors.div_ceil(32);
    let mut out = vec![0u8; n_blocks * n_bytes * 32];
    for doc_id in 0..num_vectors {
        let blk = doc_id >> 5;
        let lane = doc_id & 31;
        let src = &codes_u32[doc_id * n_words..(doc_id + 1) * n_words];
        let blk_base = blk * n_bytes * 32;
        for (wi, &w) in src.iter().enumerate() {
            let le = w.to_le_bytes();
            let b_off = wi * 4;
            out[blk_base + b_off * 32 + lane] = le[0];
            out[blk_base + (b_off + 1) * 32 + lane] = le[1];
            out[blk_base + (b_off + 2) * 32 + lane] = le[2];
            out[blk_base + (b_off + 3) * 32 + lane] = le[3];
        }
    }
    out
}

/// Computes exact FP32 dense scores `[num_vectors]` for `.vpack v3` `pq4d_c16` (`<= 2e-6` parity).
///
/// # Errors
/// Returns a bounds `VpackError` if `out_scores` is shorter than `num_vectors`.
#[expect(
    clippy::too_many_arguments,
    reason = "zero-copy dense scorer takes validated vpack v3 slices directly"
)]
pub fn score_pq4d_dense_exact(
    q_rot: &[f32],
    q_const: f32,
    a_safe: f32,
    cone_active: bool,
    codebook_f32: &[f32],
    codes_u32: &[u32],
    scale_bias_f16: &[u16],
    num_vectors: usize,
    allow: Option<AllowBitset<'_>>,
    out_scores: &mut [f32],
) -> Result<(), VpackError> {
    if out_scores.len() < num_vectors {
        return Err(VpackError::bounds(
            "pq4d out_scores shorter than num_vectors",
        ));
    }
    let n_words = q_rot.len() / 32;
    let q_bad = !q_const.is_finite() || q_rot.iter().any(|v| !v.is_finite());
    let lut = if q_bad {
        Vec::new()
    } else {
        build_pq4d_f32_lut(q_rot, codebook_f32)
    };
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
        let words = &codes_u32[doc_id * n_words..(doc_id + 1) * n_words];
        let raw = eval_pq4d_exact_u32(
            &lut,
            words,
            q_const,
            scale_bias_f16[doc_id * 2],
            scale_bias_f16[doc_id * 2 + 1],
        );
        out_scores[doc_id] = scale_cone_score(raw, a_safe, cone_active);
    }
    Ok(())
}

/// Maximum adaptive boundary-expansion iterations before polishing the full retained shortlist.
const MAX_BAND_EXPANSION_ITERS: usize = 8;

#[derive(Debug, Clone, Copy)]
struct BandCand {
    score: f32,
    id: i32,
    half_w: f32,
    in_band: bool,
    polished: bool,
}

#[cfg_attr(
    target_pointer_width = "64",
    expect(
        clippy::trivially_copy_pass_by_ref,
        reason = "slice::sort_unstable_by requires fn(&T, &T) -> Ordering signature"
    )
)]
fn cmp_score_id(a: &ScoreId, b: &ScoreId) -> core::cmp::Ordering {
    if is_better_hit(a.score, a.id, b.score, b.id) {
        core::cmp::Ordering::Less
    } else if is_better_hit(b.score, b.id, a.score, a.id) {
        core::cmp::Ordering::Greater
    } else {
        core::cmp::Ordering::Equal
    }
}

fn cmp_band_cand(a: &BandCand, b: &BandCand) -> core::cmp::Ordering {
    if is_better_hit(a.score, a.id, b.score, b.id) {
        core::cmp::Ordering::Less
    } else if is_better_hit(b.score, b.id, a.score, a.id) {
        core::cmp::Ordering::Greater
    } else {
        core::cmp::Ordering::Equal
    }
}

/// Runs `pq4d_c16` 6-bit `FastScan` Top-K with zero-storage `fs-nund` `band_quic` FP32 polish.
///
/// Implements the exact two-register `O(nb)` interval certification fast path
/// (`sigma_i = |s_i| * sqrt(G/12) * lut_scale`, `z = 3.5`, `pad = 0.5 * sigma_k`)
/// and fail-safe expansion loop guaranteeing `0/10,000` top-10 misses at zero
/// extra index bytes. Returns `(written_count, polished_count)`.
///
/// # Errors
/// Returns a bounds `VpackError` if output slices are shorter than `top_k`.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors native pq4d_c16_topk_band_impl contract cleanly"
)]
pub fn topk_pq4d_band_quic(
    q_rot: &[f32],
    q_const: f32,
    a_safe: f32,
    cone_active: bool,
    codebook_f32: &[f32],
    packed_blocks: &[u8],
    scale_bias_f16: &[u16],
    num_vectors: usize,
    top_k: usize,
    polish_extra: usize,
    z_mult: f32,
    exact_top_scores: bool,
    allow: Option<AllowBitset<'_>>,
    out_ids: &mut [i32],
    out_scores: &mut [f32],
) -> Result<(usize, usize), VpackError> {
    if out_ids.len() < top_k || out_scores.len() < top_k {
        return Err(VpackError::bounds(
            "pq4d topk output slice smaller than top_k",
        ));
    }
    if top_k == 0 {
        return Ok((0, 0));
    }
    let q_bad = !q_const.is_finite() || q_rot.iter().any(|v| !v.is_finite());
    if num_vectors == 0 || q_bad {
        fill_non_finite_topk(&mut out_ids[..top_k], &mut out_scores[..top_k])?;
        return Ok((0, 0));
    }
    let sb_f32: Vec<f32> = scale_bias_f16[..num_vectors * 2]
        .iter()
        .map(|&b| f16_bits_to_f32(b))
        .collect();
    topk_pq4d_band_quic_f32_sb(
        q_rot,
        q_const,
        a_safe,
        cone_active,
        codebook_f32,
        packed_blocks,
        &sb_f32,
        num_vectors,
        top_k,
        polish_extra,
        z_mult,
        exact_top_scores,
        allow,
        out_ids,
        out_scores,
    )
}

/// Runs `pq4d_c16` 6-bit `FastScan` Top-K with pre-decoded `scale_bias_f32` and `band_quic` polish.
///
/// # Errors
/// Returns a bounds `VpackError` if output slices are shorter than `top_k`.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors native pq4d_c16_topk_band_impl contract cleanly"
)]
pub fn topk_pq4d_band_quic_f32_sb(
    q_rot: &[f32],
    q_const: f32,
    a_safe: f32,
    cone_active: bool,
    codebook_f32: &[f32],
    packed_blocks: &[u8],
    scale_bias_f32: &[f32],
    num_vectors: usize,
    top_k: usize,
    polish_extra: usize,
    z_mult: f32,
    exact_top_scores: bool,
    allow: Option<AllowBitset<'_>>,
    out_ids: &mut [i32],
    out_scores: &mut [f32],
) -> Result<(usize, usize), VpackError> {
    topk_pq4d_f32_sb(
        q_rot,
        q_const,
        a_safe,
        cone_active,
        codebook_f32,
        packed_blocks,
        scale_bias_f32,
        num_vectors,
        top_k,
        polish_extra,
        z_mult,
        exact_top_scores,
        allow,
        out_ids,
        out_scores,
        false,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared predecoded PQ4D search with explicit polish mode"
)]
#[expect(
    clippy::too_many_lines,
    reason = "co-locates FastScan, two-register band_quic certificate, and fail-safe expansion"
)]
#[expect(
    clippy::cast_precision_loss,
    reason = "G and 6-bit FastScan sums fit cleanly in f32"
)]
pub(super) fn topk_pq4d_f32_sb(
    q_rot: &[f32],
    q_const: f32,
    a_safe: f32,
    cone_active: bool,
    codebook_f32: &[f32],
    packed_blocks: &[u8],
    scale_bias_f32: &[f32],
    num_vectors: usize,
    top_k: usize,
    polish_extra: usize,
    z_mult: f32,
    exact_top_scores: bool,
    allow: Option<AllowBitset<'_>>,
    out_ids: &mut [i32],
    out_scores: &mut [f32],
    full_polish: bool,
) -> Result<(usize, usize), VpackError> {
    if out_ids.len() < top_k || out_scores.len() < top_k {
        return Err(VpackError::bounds(
            "pq4d topk output slice smaller than top_k",
        ));
    }
    if top_k == 0 {
        return Ok((0, 0));
    }
    let q_bad = !q_const.is_finite() || q_rot.iter().any(|v| !v.is_finite());
    if num_vectors == 0 || q_bad {
        fill_non_finite_topk(&mut out_ids[..top_k], &mut out_scores[..top_k])?;
        return Ok((0, 0));
    }

    let dim = q_rot.len();
    let g = dim / 4;
    let n_bytes = dim / 8;
    let n_blocks = num_vectors.div_ceil(32);
    let eff_k = top_k.min(num_vectors);
    let eff_over = if polish_extra > 0 {
        num_vectors.min(eff_k + polish_extra)
    } else {
        eff_k
    };

    let lut_f32 = build_pq4d_f32_lut(q_rot, codebook_f32);
    let exact_score = |doc_id: i32| -> f32 {
        let d = usize::try_from(doc_id).unwrap_or(0);
        let sc = scale_bias_f32[d * 2];
        let bi = scale_bias_f32[d * 2 + 1];
        if sc.is_nan() || bi.is_nan() {
            return f32::NAN;
        }
        if bi > 0.0_f32 {
            return 0.0_f32;
        }
        q_const + bi + sc * eval_pq4d_raw_dot_packed(&lut_f32, packed_blocks, n_bytes, d)
    };

    let (lut_u8, lsc, lbi) = quantize_pq4d_lut(&lut_f32, PQ4D_LUT6_QMAX);

    let mut heap = MinTopK::new(eff_over);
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
        let bp = &packed_blocks[b * n_bytes * 32..(b + 1) * n_bytes * 32];
        fastscan_block32_u8_lut6(bp, &lut_u8, n_bytes, &mut acc);
        let sb_blk = &scale_bias_f32[d0 * 2..(d0 + lim) * 2];
        if allow.is_none() {
            for (j, &acc_val) in acc.iter().enumerate().take(lim) {
                let sc = sb_blk[j * 2];
                let bi = sb_blk[j * 2 + 1];
                if sc.is_nan() || bi.is_nan() {
                    continue;
                }
                let tot = if bi > 0.0_f32 {
                    0.0_f32
                } else {
                    q_const + bi + (lbi + lsc * (acc_val as f32)) * sc
                };
                if heap.len() < heap.capacity() || tot >= heap.threshold() {
                    heap.push(tot, i32::try_from(d0 + j).unwrap_or(i32::MAX));
                }
            }
        } else {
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
                    q_const + bi + (lbi + lsc * (acc_val as f32)) * sc
                };
                if heap.len() < heap.capacity() || tot >= heap.threshold() {
                    heap.push(tot, i32::try_from(id).unwrap_or(i32::MAX));
                }
            }
        }
    }

    let mut buf = heap.into_sorted_vec();
    let sz = buf.len();
    if sz == 0 {
        fill_non_finite_topk(&mut out_ids[..top_k], &mut out_scores[..top_k])?;
        return Ok((0, 0));
    }

    // If sz <= eff_k or polish disabled: polish everything only if polish_extra == 0 skips polish,
    // wait: if sz <= eff_k and polish_extra > 0, every candidate is already in the top-k set;
    // polish them so returned scores match exact FP32!
    if polish_extra == 0 {
        let take = sz.min(top_k);
        for i in 0..take {
            out_ids[i] = buf[i].id;
            out_scores[i] = scale_cone_score(buf[i].score, a_safe, cone_active);
        }
        for i in take..top_k {
            out_ids[i] = UNFILLED_SENTINEL_ID;
            out_scores[i] = UNFILLED_SENTINEL_SCORE;
        }
        return Ok((take, 0));
    }

    // The Python reference scores every retained candidate, even outside the band.
    // Also fall back to full polish when LUT quantization scale is zero or non-finite.
    if full_polish || sz <= eff_k || !lsc.is_finite() || lsc <= 0.0_f32 {
        for cand in &mut buf {
            cand.score = exact_score(cand.id);
        }
        buf.sort_unstable_by(cmp_score_id);
        let take = sz.min(top_k);
        for i in 0..take {
            out_ids[i] = buf[i].id;
            out_scores[i] = scale_cone_score(buf[i].score, a_safe, cone_active);
        }
        for i in take..top_k {
            out_ids[i] = UNFILLED_SENTINEL_ID;
            out_scores[i] = UNFILLED_SENTINEL_SCORE;
        }
        return Ok((take, sz));
    }

    // `fs-nund` Mode-3 `band_quic`: two-register O(nb) exact certification + fail-safe expansion
    // with post-rescore winner membership revalidation (`fs-rtmi` Part B / `9320515f`).
    let z = if z_mult.is_finite() && z_mult > 0.0_f32 {
        z_mult
    } else {
        BAND_QUIC_DEFAULT_Z
    };
    let sigma_base = sqrt_f32((g as f32) * (1.0_f32 / 12.0_f32)) * lsc.abs();
    let z_sigma_base = z * sigma_base;

    let doc_half_w = |doc_id: i32| -> f32 {
        let d = usize::try_from(doc_id).unwrap_or(0);
        let bi = scale_bias_f32[d * 2 + 1];
        if bi > 0.0_f32 {
            return 0.0_f32;
        }
        scale_bias_f32[d * 2].abs() * z_sigma_base
    };

    // `buf` is already sorted best-first, so `cands[eff_k - 1]` is exact nth_element at `eff_k - 1`.
    let mut cands: Vec<BandCand> = Vec::with_capacity(sz);
    for item in buf {
        cands.push(BandCand {
            score: item.score,
            id: item.id,
            half_w: doc_half_w(item.id),
            in_band: false,
            polished: false,
        });
    }

    let tau0 = cands[eff_k - 1].score;
    let pad = 0.5_f32 * (cands[eff_k - 1].half_w / z);
    let tau0_pad_finite = tau0.is_finite() && pad.is_finite();

    let mut band: Vec<BandCand> = Vec::with_capacity(sz);
    let mut n_safe_top = 0usize;
    let mut n_safe_bot = 0usize;
    let mut n_polished = 0usize;
    let mut min_l_top = f32::INFINITY;
    let mut max_u_bot = f32::NEG_INFINITY;

    for (i, x) in cands.iter_mut().enumerate() {
        let top = i < eff_k;
        let margin = if top { x.score - tau0 } else { tau0 - x.score };
        if !tau0_pad_finite
            || !x.score.is_finite()
            || !x.half_w.is_finite()
            || margin.partial_cmp(&(x.half_w + pad)) != Some(core::cmp::Ordering::Greater)
        {
            x.score = exact_score(x.id);
            x.half_w = 0.0_f32;
            x.in_band = true;
            x.polished = true;
            n_polished += 1;
            band.push(*x);
        } else if top {
            n_safe_top += 1;
            let lo = x.score - x.half_w;
            if lo < min_l_top {
                min_l_top = lo;
            }
        } else {
            n_safe_bot += 1;
            let hi = x.score + x.half_w;
            if hi > max_u_bot {
                max_u_bot = hi;
            }
        }
    }

    let need = eff_k - n_safe_top;
    if need > 0 && need <= band.len() {
        band.select_nth_unstable_by(need - 1, cmp_band_cand);
        let cutoff = band[need - 1];
        let tau_new = cutoff.score;
        if (n_safe_top == 0 || min_l_top > tau_new) && (n_safe_bot == 0 || max_u_bot < tau_new) {
            // Fast path certified! When returning directly to caller (no Stage-2 rerank),
            // polish certified `safe_top` AND revalidate that every polished candidate still
            // strictly outranks `cutoff` (guarding against correlated LUT-rounding bias).
            let mut certified_ok = true;
            if exact_top_scores {
                for x in &mut cands[..eff_k] {
                    if x.in_band {
                        continue;
                    }
                    if !x.polished {
                        x.score = exact_score(x.id);
                        x.half_w = 0.0_f32;
                        x.polished = true;
                        n_polished += 1;
                    }
                    if !is_better_hit(x.score, x.id, cutoff.score, cutoff.id) {
                        certified_ok = false;
                        break;
                    }
                }
            }
            if certified_ok {
                let mut sel: Vec<ScoreId> = Vec::with_capacity(eff_k);
                for x in &cands[..eff_k] {
                    if !x.in_band {
                        sel.push(ScoreId {
                            score: x.score,
                            id: x.id,
                        });
                    }
                }
                for x in &band[..need] {
                    sel.push(ScoreId {
                        score: x.score,
                        id: x.id,
                    });
                }
                sel.sort_unstable_by(cmp_score_id);
                for k in 0..eff_k {
                    out_ids[k] = sel[k].id;
                    out_scores[k] = scale_cone_score(sel[k].score, a_safe, cone_active);
                }
                for k in eff_k..top_k {
                    out_ids[k] = UNFILLED_SENTINEL_ID;
                    out_scores[k] = UNFILLED_SENTINEL_SCORE;
                }
                return Ok((eff_k, n_polished));
            }
        }
    }

    // Fail-safe expansion: rescore every candidate whose interval still crosses the threshold,
    // and (with `exact_top_scores`) revalidate membership whenever polishing a top candidate
    // lowers it to or below the current k-th cutoff.
    let mut settled = false;
    for _iter in 0..MAX_BAND_EXPANSION_ITERS {
        cands.select_nth_unstable_by(eff_k - 1, cmp_band_cand);
        let cutoff = cands[eff_k - 1];
        let tau = cutoff.score;
        settled = true;
        for (i, x) in cands.iter_mut().enumerate() {
            let crosses = if i < eff_k {
                (x.score - x.half_w).partial_cmp(&tau) != Some(core::cmp::Ordering::Greater)
            } else {
                (x.score + x.half_w).partial_cmp(&tau) != Some(core::cmp::Ordering::Less)
            };
            if !x.polished && crosses {
                x.score = exact_score(x.id);
                x.half_w = 0.0_f32;
                x.polished = true;
                n_polished += 1;
                settled = false;
            }
        }
        if settled && exact_top_scores {
            for x in &mut cands[..eff_k] {
                if !x.polished {
                    x.score = exact_score(x.id);
                    x.half_w = 0.0_f32;
                    x.polished = true;
                    n_polished += 1;
                    if !is_better_hit(x.score, x.id, cutoff.score, cutoff.id) {
                        settled = false;
                        break;
                    }
                }
            }
        }
        if settled {
            break;
        }
    }
    if !settled {
        for x in &mut cands {
            if !x.polished {
                x.score = exact_score(x.id);
                x.half_w = 0.0_f32;
                x.polished = true;
                n_polished += 1;
            }
        }
        cands.select_nth_unstable_by(eff_k - 1, cmp_band_cand);
    }

    cands[..eff_k].sort_unstable_by(cmp_band_cand);
    for k in 0..eff_k {
        out_ids[k] = cands[k].id;
        out_scores[k] = scale_cone_score(cands[k].score, a_safe, cone_active);
    }
    for k in eff_k..top_k {
        out_ids[k] = UNFILLED_SENTINEL_ID;
        out_scores[k] = UNFILLED_SENTINEL_SCORE;
    }
    Ok((eff_k, n_polished))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pack_nibbles_to_u32(nibbles: &[u8], n: usize, g: usize) -> Vec<u32> {
        let n_words = g / 8;
        let mut out = vec![0u32; n * n_words];
        for doc in 0..n {
            for wi in 0..n_words {
                let mut w = 0u32;
                for j in 0..8 {
                    let nib = u32::from(nibbles[doc * g + wi * 8 + j] & 0x0F);
                    w |= nib << (j * 4);
                }
                out[doc * n_words + wi] = w;
            }
        }
        out
    }

    #[test]
    fn band_quic_revalidates_membership_11doc_k10_counterexample() {
        // Adversarial 11-doc K=10 counterexample (64 groups, 6-bit LUT, z=3.5, unit scale, zero bias):
        // Docs 0..7 score 64 (approx and exact); remaining three have approx [48, 32, 31] and
        // exact [30, 32, 31] (48 copies of 0.625 round to u8=1 -> approx 48, exact 30).
        // Without post-rescore membership revalidation, safe-top doc 8 drops to 30 and erroneously
        // stays in top-10 while already-polished doc 10 (exact 31) is dropped.
        let n = 11usize;
        let g = 64usize;
        let dim = g * 4;
        let k = 10usize;
        let mut book = vec![0.0_f32; 16 * 4];
        book[0] = 0.0_f32;
        book[4] = 0.625_f32; // rounds to u8=1 (+0.375 error/group)
        book[2 * 4] = 1.0_f32;
        book[3 * 4] = 63.0_f32; // sets max_span=63 so 6-bit lut_scale=1.0 exactly

        let mut nibbles = vec![0u8; n * g];
        for doc in 0..8 {
            nibbles[doc * g..(doc + 1) * g].fill(2); // 64 * 1.0 -> approx=64, exact=64
        }
        nibbles[8 * g..8 * g + 48].fill(1); // 48 * 0.625 -> approx=48, exact=30
        nibbles[9 * g..9 * g + 32].fill(2); // 32 * 1.0 -> approx=32, exact=32
        nibbles[10 * g..10 * g + 31].fill(2); // 31 * 1.0 -> approx=31, exact=31

        let codes = pack_nibbles_to_u32(&nibbles, n, g);
        let packed = pack_pq4d_fastscan_blocks(&codes, n, dim);
        let mut sb_f32 = vec![0.0_f32; n * 2];
        for i in 0..n {
            sb_f32[i * 2] = 1.0_f32;
            sb_f32[i * 2 + 1] = 0.0_f32;
        }
        let mut q = vec![0.0_f32; dim];
        for gi in 0..g {
            q[gi * 4] = 1.0_f32;
        }

        // Verify approximate FastScan scores reproduce [48, 32, 31] on docs [8, 9, 10].
        let mut approx_ids = vec![-1i32; n];
        let mut approx_sc = vec![0.0_f32; n];
        topk_pq4d_band_quic_f32_sb(
            &q,
            0.0,
            1.0,
            false,
            &book,
            &packed,
            &sb_f32,
            n,
            n,
            0,
            BAND_QUIC_DEFAULT_Z,
            true,
            None,
            &mut approx_ids,
            &mut approx_sc,
        )
        .unwrap();
        let score_of = |target: i32| -> f32 {
            let pos = approx_ids.iter().position(|&id| id == target).unwrap();
            approx_sc[pos]
        };
        assert_eq!(
            [score_of(8).to_bits(), score_of(9).to_bits(), score_of(10).to_bits()],
            [48.0_f32.to_bits(), 32.0_f32.to_bits(), 31.0_f32.to_bits()]
        );

        // Band exact-top MUST drop doc 8 (exact 30) and retain doc 10 (exact 31), matching full polish.
        let mut band_ids = vec![-1i32; k];
        let mut band_sc = vec![0.0_f32; k];
        let (written, _polished) = topk_pq4d_band_quic_f32_sb(
            &q,
            0.0,
            1.0,
            false,
            &book,
            &packed,
            &sb_f32,
            n,
            k,
            1,
            BAND_QUIC_DEFAULT_Z,
            true,
            None,
            &mut band_ids,
            &mut band_sc,
        )
        .unwrap();
        assert_eq!(written, k);
        assert_eq!(band_ids, vec![0, 1, 2, 3, 4, 5, 6, 7, 9, 10]);
        assert_eq!(
            band_sc,
            vec![
                64.0, 64.0, 64.0, 64.0, 64.0, 64.0, 64.0, 64.0, 32.0, 31.0
            ]
        );
    }

    #[test]
    fn band_quic_revalidation_wakes_crossing_safe_bot_and_tiny_z_stays_exact() {
        // Extended 12-doc control: two deceptive safe-top docs drop below tau on exact polish,
        // lowering tau enough to wake up previously safe-bot doc 11 (approx 22, exact 31.625).
        let n = 12usize;
        let g = 64usize;
        let dim = g * 4;
        let k = 10usize;
        let mut book = vec![0.0_f32; 16 * 4];
        book[0] = 0.0_f32;
        book[4] = 0.625_f32;
        book[2 * 4] = 1.0_f32;
        book[3 * 4] = 63.0_f32;
        book[4 * 4] = 1.4375_f32; // rounds to u8=1, exact 1.4375

        let mut nibbles = vec![0u8; n * g];
        for doc in 0..7 {
            nibbles[doc * g..(doc + 1) * g].fill(2); // 64
        }
        nibbles[7 * g..7 * g + 48].fill(1); // approx=48, exact=30
        nibbles[8 * g..8 * g + 47].fill(1); // approx=47, exact=29.375
        nibbles[9 * g..9 * g + 32].fill(2); // approx=32, exact=32
        nibbles[10 * g..10 * g + 31].fill(2); // approx=31, exact=31
        nibbles[11 * g..11 * g + 22].fill(4); // approx=22, exact=31.625

        let codes = pack_nibbles_to_u32(&nibbles, n, g);
        let packed = pack_pq4d_fastscan_blocks(&codes, n, dim);
        let mut sb_f32 = vec![0.0_f32; n * 2];
        for i in 0..n {
            sb_f32[i * 2] = 1.0_f32;
            sb_f32[i * 2 + 1] = 0.0_f32;
        }
        let mut q = vec![0.0_f32; dim];
        for gi in 0..g {
            q[gi * 4] = 1.0_f32;
        }

        let mut ids = vec![-1i32; k];
        let mut sc = vec![0.0_f32; k];
        let (written, _) = topk_pq4d_band_quic_f32_sb(
            &q,
            0.0,
            1.0,
            false,
            &book,
            &packed,
            &sb_f32,
            n,
            k,
            2,
            BAND_QUIC_DEFAULT_Z,
            true,
            None,
            &mut ids,
            &mut sc,
        )
        .unwrap();
        assert_eq!(written, k);
        assert_eq!(ids, vec![0, 1, 2, 3, 4, 5, 6, 9, 11, 10]);
        assert_eq!(
            sc,
            vec![
                64.0, 64.0, 64.0, 64.0, 64.0, 64.0, 64.0, 32.0, 31.625, 31.0
            ]
        );

        // Tiny z that underflows half_w to 0 must still polish all returned exact-top rows
        // (using `polished: bool`, never `half_w > 0`) and revalidate dropped top candidates.
        let mut tiny_ids = vec![-1i32; k];
        let mut tiny_sc = vec![0.0_f32; k];
        let (w_tiny, pol_tiny) = topk_pq4d_band_quic_f32_sb(
            &q,
            0.0,
            1.0,
            false,
            &book,
            &packed,
            &sb_f32,
            n,
            k,
            2,
            1e-44_f32,
            true,
            None,
            &mut tiny_ids,
            &mut tiny_sc,
        )
        .unwrap();
        assert_eq!(w_tiny, k);
        assert!(pol_tiny >= k);
        // Doc 8 (approx 47 -> exact 29.375) must be dropped in favor of doc 10 (exact 31),
        // and doc 7 (approx 48 -> exact 30) must report exact FP32 score 30.0, never 48.0.
        assert_eq!(tiny_ids, vec![0, 1, 2, 3, 4, 5, 6, 9, 10, 7]);
        assert_eq!(
            tiny_sc,
            vec![
                64.0, 64.0, 64.0, 64.0, 64.0, 64.0, 64.0, 32.0, 31.0, 30.0
            ]
        );
    }

    #[test]
    fn band_quic_polishes_inf_sign_flip_without_false_cert() {
        let (n, g, k) = (20usize, 8usize, 5usize);
        let dim = g * 4;
        let mut book = vec![0.0_f32; 16 * 4];
        // Bin 32 = -0.18, bin 33 = +0.07 -> -0.02 rounds to bin 33 (approx +0.56 > 0) while exact is -0.16 < 0.
        book[0] = -8.18_f32;
        book[4] = 7.57_f32;
        book[2 * 4] = -0.02_f32;
        book[3 * 4] = 5.0_f32;

        let mut nibbles = vec![0u8; n * g];
        for doc in 0..5 {
            nibbles[doc * g..(doc + 1) * g].fill(3);
        }
        nibbles[5 * g..6 * g].fill(2);
        let codes = pack_nibbles_to_u32(&nibbles, n, g);
        let packed = pack_pq4d_fastscan_blocks(&codes, n, dim);
        let mut sb_f32 = vec![0.0_f32; n * 2];
        for i in 0..n {
            sb_f32[i * 2] = 1.0_f32;
        }
        // Docs 0..4 and 5 get FastScan +inf (tau0 = +inf -> margin = inf - inf = NaN); doc 5 flips to -inf on exact!
        for doc in [0usize, 1, 2, 3, 5] {
            sb_f32[doc * 2] = f32::INFINITY;
        }
        let mut q = vec![0.0_f32; dim];
        for gi in 0..g {
            q[gi * 4] = 1.0_f32;
        }

        let (mut ref_ids, mut ref_sc) = (vec![-1i32; k], vec![0.0_f32; k]);
        topk_pq4d_f32_sb(
            &q, 0.0, 1.0, false, &book, &packed, &sb_f32, n, k, 15,
            BAND_QUIC_DEFAULT_Z, true, None, &mut ref_ids, &mut ref_sc, true,
        )
        .unwrap();
        assert_eq!(ref_ids, vec![0, 1, 2, 3, 4]);

        for exact_top in [false, true] {
            let (mut band_ids, mut band_sc) = (vec![-1i32; k], vec![0.0_f32; k]);
            topk_pq4d_band_quic_f32_sb(
                &q, 0.0, 1.0, false, &book, &packed, &sb_f32, n, k, 15,
                BAND_QUIC_DEFAULT_Z, exact_top, None, &mut band_ids, &mut band_sc,
            )
            .unwrap();
            assert_eq!(band_ids, ref_ids);
            assert_eq!(band_sc, ref_sc);
        }
    }

    #[test]
    fn band_quic_polishes_overflow_z_and_large_scores() {
        let (n, g, k) = (20usize, 8usize, 5usize);
        let dim = g * 4;
        let mut book = vec![0.0_f32; 16 * 4];
        book[0] = -8.18_f32;
        book[4] = 7.57_f32;
        book[2 * 4] = -0.02_f32;
        book[3 * 4] = 5.0_f32;

        let mut nibbles = vec![0u8; n * g];
        for doc in 0..5 {
            nibbles[doc * g..(doc + 1) * g].fill(3);
        }
        nibbles[5 * g..6 * g].fill(2);
        let codes = pack_nibbles_to_u32(&nibbles, n, g);
        let packed = pack_pq4d_fastscan_blocks(&codes, n, dim);
        let mut sb_zero = vec![0.0_f32; n * 2];
        for i in 0..n {
            sb_zero[i * 2] = 1.0_f32;
        }
        sb_zero[5 * 2] = 0.0_f32;
        let mut q = vec![0.0_f32; dim];
        for gi in 0..g {
            q[gi * 4] = 1.0_f32;
        }
        let q_big: Vec<f32> = q.iter().map(|&v| v * 1e30_f32).collect();

        for (query, z_mult) in [(&q, 1e38_f32), (&q_big, BAND_QUIC_DEFAULT_Z)] {
            let (mut ref_ids, mut ref_sc) = (vec![-1i32; k], vec![0.0_f32; k]);
            let (mut band_ids, mut band_sc) = (vec![-1i32; k], vec![0.0_f32; k]);
            topk_pq4d_f32_sb(
                query, 0.0, 1.0, false, &book, &packed, &sb_zero, n, k, 15,
                BAND_QUIC_DEFAULT_Z, true, None, &mut ref_ids, &mut ref_sc, true,
            )
            .unwrap();
            topk_pq4d_band_quic_f32_sb(
                query, 0.0, 1.0, false, &book, &packed, &sb_zero, n, k, 15,
                z_mult, true, None, &mut band_ids, &mut band_sc,
            )
            .unwrap();
            assert_eq!(band_ids, ref_ids);
            assert_eq!(band_sc, ref_sc);
        }
    }
}
