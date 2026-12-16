//! Streaming Split-Bitplane `OSQ-4b` (`1b MSB + 3b LSB`) index builder and scorer (`fs-mkbo`).
//!
//! Unpacks wire-aligned 2-nibble `OSQ-4b` (`[N, D/2]`) in bounded streaming
//! chunks into exact-size in-RAM `1b MSB` (`u32[N, D/32]` for `4bQ` popcnt
//! Stage-1 scan) + `3b LSB` (`u8[N, 3*D/8]` for exact Stage-2 `4b` rescoring),
//! keeping peak unpack RAM strictly `<= 1.15x` steady-state RAM with zero wire
//! bloat.

// Rust guideline compliant 2026-02-21

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use crate::codecs::cone::{
    CachedRotSigns, QueryConeProjMode, compute_mu_n2, prepare_v3_query, scale_cone_score,
};
use crate::codecs::gw1b::quantize_query_4bit_planes;
use crate::codecs::osq::{
    NTQ_4B_CENTROIDS_I8, NTQ_4B_I8_SCALE, finalize_osq_score, quantize_osq_query_i8,
};
use crate::error::VpackError;
use crate::format::view::checked_mul_len;
use crate::format::vpack_v3::{QuantMode, VpackCodec, VpackV3Header};
use crate::fp16::f16_bits_to_f32;
use crate::fwht::RotMode;
use crate::math::sqrt_f32;
use crate::simd_wasm::{ntq_4b_dot_i8, osq_4b_dot_i8, xor_popcnt_4planes_u32};
use crate::topk::{
    AllowBitset, MinTopK, UNFILLED_SENTINEL_ID, UNFILLED_SENTINEL_SCORE, fill_non_finite_topk,
};

/// Steady-state in-RAM Split `1b MSB + 3b LSB` `OSQ-4b` index (`fs-mkbo`).
#[derive(Debug, Clone)]
pub struct SplitOsq4bIndex {
    dim: usize,
    input_dim: usize,
    num_vectors: usize,
    rot_mode: RotMode,
    quant_mode: QuantMode,
    signs: CachedRotSigns,
    mu_f32: Vec<f32>,
    mu_n2: f64,
    pca_mean_f32: Option<Vec<f32>>,
    pca_proj_f16_bits: Option<Vec<u16>>,
    scale_bias_f16_bits: Vec<u16>,
    /// Packed `1b MSB` sign bits (`[N, D/32]` little-endian `u32`, bit 3 of 4-bit code).
    msb_u32: Vec<u32>,
    /// Packed `3b LSB` magnitude bits (`[N, (3*D)/8]`, 8 values -> 3 bytes per 8 dims).
    lsb_3b: Vec<u8>,
    /// Optional inline FP16 rerank vectors (`[N, input_dim]`).
    rerank_f16_bits: Option<Vec<u16>>,
}

/// Streaming builder accepting wire-aligned `OSQ-4b` code chunks (`<= 1.15x` peak RAM spike).
#[derive(Debug)]
pub struct StreamingSplitOsqBuilder {
    dim: usize,
    input_dim: usize,
    num_vectors: usize,
    rows_written: usize,
    rot_mode: RotMode,
    quant_mode: QuantMode,
    signs: CachedRotSigns,
    mu_f32: Vec<f32>,
    mu_n2: f64,
    pca_mean_f32: Option<Vec<f32>>,
    pca_proj_f16_bits: Option<Vec<u16>>,
    scale_bias_f16_bits: Vec<u16>,
    msb_u32: Vec<u32>,
    lsb_3b: Vec<u8>,
    rerank_f16_bits: Option<Vec<u16>>,
    tail_buf: Vec<u8>,
}

impl StreamingSplitOsqBuilder {
    /// Initializes a streaming Split `1b MSB + 3b LSB` unpacker from validated metadata.
    ///
    /// Preallocates the exact final `msb_u32` + `lsb_3b` footprint (`N * D / 2` bytes
    /// total, identical to wire `OSQ-4b`!) so streaming `push_codes_chunk` calls add
    /// only the transient wire chunk size (`<= 1.05x` peak RAM).
    ///
    /// # Errors
    /// Returns a `VpackError` if `header.codec != VpackCodec::Osq4b` or metadata lengths mismatch.
    pub fn from_metadata(
        header: &VpackV3Header,
        mu_f32: &[f32],
        scale_bias_f16_bits: &[u16],
        pca_mean_f32: Option<&[f32]>,
        pca_proj_f16_bits: Option<&[u16]>,
        rerank_f16_bits: Option<&[u16]>,
    ) -> Result<Self, VpackError> {
        if header.codec != VpackCodec::Osq4b {
            return Err(VpackError::invalid_argument(
                "StreamingSplitOsqBuilder requires osq_4b codec",
            ));
        }
        let dim = header.dim;
        if dim == 0 || dim % 32 != 0 {
            return Err(VpackError::dim_mismatch(format!(
                "Split-OSQ-4b requires dim > 0 divisible by 32, got {dim}"
            )));
        }
        let n = header.unique_vector_count;
        if mu_f32.len() != dim || scale_bias_f16_bits.len() != checked_mul_len(n, 2)? {
            return Err(VpackError::bounds(
                "Split-OSQ-4b metadata slice lengths disagree with header",
            ));
        }
        let input_dim = match (pca_mean_f32, pca_proj_f16_bits) {
            (Some(mean), Some(proj)) => {
                if proj.len() != checked_mul_len(mean.len(), dim)? {
                    return Err(VpackError::bounds("Split-OSQ-4b pca_proj length mismatch"));
                }
                mean.len()
            }
            (None, None) => dim,
            _ => {
                return Err(VpackError::invalid_argument(
                    "Split-OSQ-4b requires pca_mean and pca_proj together",
                ));
            }
        };
        if let Some(rr) = rerank_f16_bits
            && rr.len() != checked_mul_len(n, input_dim)?
        {
            return Err(VpackError::bounds(
                "Split-OSQ-4b rerank_fp16 length mismatch",
            ));
        }
        let center_mu = pca_mean_f32.unwrap_or(mu_f32);
        let mu_n2 = compute_mu_n2(center_mu);
        let signs = CachedRotSigns::build(header.rot_mode, dim, header.fwht_seed)?;

        let words_per_row = dim / 32;
        let lsb_bytes_per_row = checked_mul_len(dim, 3)? / 8;
        let msb_total = checked_mul_len(n, words_per_row)?;
        let lsb_total = checked_mul_len(n, lsb_bytes_per_row)?;

        Ok(Self {
            dim,
            input_dim,
            num_vectors: n,
            rows_written: 0,
            rot_mode: header.rot_mode,
            quant_mode: header.quant_mode,
            signs,
            mu_f32: mu_f32.to_vec(),
            mu_n2,
            pca_mean_f32: pca_mean_f32.map(<[f32]>::to_vec),
            pca_proj_f16_bits: pca_proj_f16_bits.map(<[u16]>::to_vec),
            scale_bias_f16_bits: scale_bias_f16_bits.to_vec(),
            msb_u32: vec![0u32; msb_total],
            lsb_3b: vec![0u8; lsb_total],
            rerank_f16_bits: rerank_f16_bits.map(<[u16]>::to_vec),
            tail_buf: Vec::new(),
        })
    }

    /// Streams one wire-aligned `nibble_packed` `OSQ-4b` chunk into the Split `1b + 3b` planes.
    ///
    /// Accepts arbitrary chunk boundaries (including partial rows buffered internally).
    ///
    /// # Errors
    /// Returns a bounds `VpackError` if pushed bytes exceed `num_vectors * (dim / 2)`.
    pub fn push_codes_chunk(&mut self, chunk: &[u8]) -> Result<(), VpackError> {
        if chunk.is_empty() {
            return Ok(());
        }
        let row_bytes = self.dim / 2;
        let mut cursor = chunk;

        // Finish any partial buffered row first.
        if !self.tail_buf.is_empty() {
            let need = row_bytes - self.tail_buf.len();
            if cursor.len() < need {
                self.tail_buf.extend_from_slice(cursor);
                return Ok(());
            }
            self.tail_buf.extend_from_slice(&cursor[..need]);
            cursor = &cursor[need..];
            let row_slice = core::mem::take(&mut self.tail_buf);
            self.unpack_one_row(&row_slice)?;
        }

        let full_rows = cursor.len() / row_bytes;
        for r in 0..full_rows {
            let row = &cursor[r * row_bytes..(r + 1) * row_bytes];
            self.unpack_one_row(row)?;
        }
        let rem = &cursor[full_rows * row_bytes..];
        if !rem.is_empty() {
            if self.rows_written >= self.num_vectors {
                return Err(VpackError::bounds(
                    "Split-OSQ-4b received trailing bytes past num_vectors",
                ));
            }
            self.tail_buf.extend_from_slice(rem);
        }
        Ok(())
    }

    fn unpack_one_row(&mut self, wire_row: &[u8]) -> Result<(), VpackError> {
        if self.rows_written >= self.num_vectors {
            return Err(VpackError::bounds(
                "Split-OSQ-4b received more code rows than num_vectors",
            ));
        }
        let words_per_row = self.dim / 32;
        let lsb_bytes_per_row = (self.dim * 3) / 8;
        let msb_dst = &mut self.msb_u32
            [self.rows_written * words_per_row..(self.rows_written + 1) * words_per_row];
        let lsb_dst = &mut self.lsb_3b
            [self.rows_written * lsb_bytes_per_row..(self.rows_written + 1) * lsb_bytes_per_row];

        // Wire layout per 32D chunk c (16 bytes):
        //   dims 32*c + 0..15  = low nibble of wire_row[16*c + 0..15]
        //   dims 32*c + 16..31 = high nibble of wire_row[16*c + 0..15]
        for c in 0..words_per_row {
            let rp = &wire_row[c * 16..(c + 1) * 16];
            let mut msb_word = 0u32;
            let mut lsb32 = [0u8; 32];
            for lane in 0..16 {
                let b = rp[lane];
                let lo = b & 0x0F;
                let hi = b >> 4;
                if (lo & 0x08) != 0 {
                    msb_word |= 1u32 << lane;
                }
                if (hi & 0x08) != 0 {
                    msb_word |= 1u32 << (16 + lane);
                }
                lsb32[lane] = lo & 0x07;
                lsb32[16 + lane] = hi & 0x07;
            }
            msb_dst[c] = msb_word;
            // Pack 32 x 3-bit values = 12 bytes (four 8-value -> 24-bit groups).
            let loff = c * 12;
            for g in 0..4 {
                let v = &lsb32[g * 8..(g + 1) * 8];
                let bits: u32 = u32::from(v[0])
                    | (u32::from(v[1]) << 3)
                    | (u32::from(v[2]) << 6)
                    | (u32::from(v[3]) << 9)
                    | (u32::from(v[4]) << 12)
                    | (u32::from(v[5]) << 15)
                    | (u32::from(v[6]) << 18)
                    | (u32::from(v[7]) << 21);
                let boff = loff + g * 3;
                lsb_dst[boff] = (bits & 0xFF) as u8;
                lsb_dst[boff + 1] = ((bits >> 8) & 0xFF) as u8;
                lsb_dst[boff + 2] = ((bits >> 16) & 0xFF) as u8;
            }
        }
        self.rows_written += 1;
        Ok(())
    }

    /// Finalizes the streaming build after all `num_vectors` rows have been pushed.
    ///
    /// # Errors
    /// Returns a bounds `VpackError` if fewer than `num_vectors` rows were pushed or trailing bytes remain.
    pub fn finish(self) -> Result<SplitOsq4bIndex, VpackError> {
        if !self.tail_buf.is_empty() || self.rows_written != self.num_vectors {
            return Err(VpackError::bounds(format!(
                "Split-OSQ-4b incomplete: wrote {}/{} rows ({} tail bytes)",
                self.rows_written,
                self.num_vectors,
                self.tail_buf.len()
            )));
        }
        Ok(SplitOsq4bIndex {
            dim: self.dim,
            input_dim: self.input_dim,
            num_vectors: self.num_vectors,
            rot_mode: self.rot_mode,
            quant_mode: self.quant_mode,
            signs: self.signs,
            mu_f32: self.mu_f32,
            mu_n2: self.mu_n2,
            pca_mean_f32: self.pca_mean_f32,
            pca_proj_f16_bits: self.pca_proj_f16_bits,
            scale_bias_f16_bits: self.scale_bias_f16_bits,
            msb_u32: self.msb_u32,
            lsb_3b: self.lsb_3b,
            rerank_f16_bits: self.rerank_f16_bits,
        })
    }
}

impl SplitOsq4bIndex {
    /// Returns the encoded vector dimension.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Returns the raw query input dimension.
    #[must_use]
    pub const fn input_dim(&self) -> usize {
        self.input_dim
    }

    /// Returns the number of indexed vectors.
    #[must_use]
    pub const fn num_vectors(&self) -> usize {
        self.num_vectors
    }

    /// Returns the steady-state Split `1b + 3b` code byte footprint (`N * D / 2` bytes).
    #[must_use]
    pub fn code_bytes(&self) -> usize {
        self.msb_u32.len() * 4 + self.lsb_3b.len()
    }

    /// Returns total steady-state in-RAM byte footprint of the split index buffers.
    #[must_use]
    pub fn steady_ram_bytes(&self) -> usize {
        self.code_bytes()
            + self.scale_bias_f16_bits.len() * 2
            + self.mu_f32.len() * 4
            + self.pca_mean_f32.as_ref().map_or(0, |v| v.len() * 4)
            + self.pca_proj_f16_bits.as_ref().map_or(0, |v| v.len() * 2)
            + self.rerank_f16_bits.as_ref().map_or(0, |v| v.len() * 2)
    }

    /// Returns optional inline FP16 rerank bit patterns (`[N * input_dim]`).
    #[must_use]
    pub fn rerank_f16_bits(&self) -> Option<&[u16]> {
        self.rerank_f16_bits.as_deref()
    }

    /// Reconstructs one wire-aligned `nibble_packed` 4-bit row `[dim / 2]` from `msb_u32` + `lsb_3b`.
    pub fn reconstruct_wire_row(&self, doc_id: usize, out_wire_row: &mut [u8]) {
        let words_per_row = self.dim / 32;
        let lsb_bytes_per_row = (self.dim * 3) / 8;
        let msb_row = &self.msb_u32[doc_id * words_per_row..(doc_id + 1) * words_per_row];
        let lsb_row = &self.lsb_3b[doc_id * lsb_bytes_per_row..(doc_id + 1) * lsb_bytes_per_row];

        for c in 0..words_per_row {
            let msb_word = msb_row[c];
            let loff = c * 12;
            let mut lsb32 = [0u8; 32];
            for g in 0..4 {
                let boff = loff + g * 3;
                let bits = u32::from(lsb_row[boff])
                    | (u32::from(lsb_row[boff + 1]) << 8)
                    | (u32::from(lsb_row[boff + 2]) << 16);
                let dst = &mut lsb32[g * 8..(g + 1) * 8];
                dst[0] = (bits & 7) as u8;
                dst[1] = ((bits >> 3) & 7) as u8;
                dst[2] = ((bits >> 6) & 7) as u8;
                dst[3] = ((bits >> 9) & 7) as u8;
                dst[4] = ((bits >> 12) & 7) as u8;
                dst[5] = ((bits >> 15) & 7) as u8;
                dst[6] = ((bits >> 18) & 7) as u8;
                dst[7] = ((bits >> 21) & 7) as u8;
            }
            let out_chunk = &mut out_wire_row[c * 16..(c + 1) * 16];
            for lane in 0..16 {
                let lo_msb = ((msb_word >> lane) & 1) as u8;
                let hi_msb = ((msb_word >> (16 + lane)) & 1) as u8;
                let lo = (lo_msb << 3) | lsb32[lane];
                let hi = (hi_msb << 3) | lsb32[16 + lane];
                out_chunk[lane] = lo | (hi << 4);
            }
        }
    }

    /// Searches using 2-stage Split `1b MSB 4bQ popcnt` shortlist -> exact `4b` rescore (+ optional FP16 rerank).
    ///
    /// For small indices (`num_vectors <= shortlist_cap`), directly rescores all rows for
    /// exact parity with full `OSQ-4b`; for large indices, `1b MSB 4bQ popcnt` shortlists
    /// `shortlist_cap` candidates at `1.00 op/16d` and rescores only the shortlist with exact `3b LSB`!
    ///
    /// # Errors
    /// Returns a `VpackError` if `query` length or output slices mismatch.
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "search mirrors VpackIndexHandle signature cleanly"
    )]
    #[expect(
        clippy::cast_precision_loss,
        reason = "dimension and dot values fit cleanly in f32"
    )]
    pub fn search(
        &self,
        query: &[f32],
        top_k: usize,
        rerank_k: usize,
        cone_mode: QueryConeProjMode,
        allow: Option<AllowBitset<'_>>,
        out_ids: &mut [i32],
        out_scores: &mut [f32],
    ) -> Result<usize, VpackError> {
        if out_ids.len() < top_k || out_scores.len() < top_k {
            return Err(VpackError::bounds(
                "Split-OSQ-4b output slice smaller than top_k",
            ));
        }
        if top_k == 0 {
            return Ok(0);
        }
        let prep = prepare_v3_query(
            query,
            &self.mu_f32,
            self.rot_mode,
            &self.signs,
            self.pca_mean_f32.as_deref(),
            self.pca_proj_f16_bits.as_deref(),
            cone_mode,
            self.mu_n2,
        )?;
        if self.num_vectors == 0 || prep.is_bad {
            fill_non_finite_topk(&mut out_ids[..top_k], &mut out_scores[..top_k])?;
            return Ok(0);
        }

        let want_fp16_rr = self.rerank_f16_bits.is_some() && rerank_k > 0;
        let stage2_k = if want_fp16_rr {
            top_k.max(rerank_k)
        } else {
            top_k
        };
        // Shortlist depth for Stage-1a 1b-MSB 4bQ popcnt scan -> Stage-1b exact 4b rescore.
        let shortlist_cap = (stage2_k.saturating_mul(16)).max(256).min(self.num_vectors);
        let q_q8 = quantize_osq_query_i8(&prep.q_rot);
        let q_sum_osq = 15.0_f32 * (q_q8.q_sum_i32 as f32) * q_q8.q_scale;
        let q_sum_ecsq = 8.0_f32 * (q_q8.q_sum_i32 as f32) * q_q8.q_scale;
        let q_2sc = 2.0_f32 * q_q8.q_scale;
        let q_ntq_sc = q_q8.q_scale * NTQ_4B_I8_SCALE;

        let mut wire_row = vec![0u8; self.dim / 2];
        let mut stage2_heap = MinTopK::new(stage2_k.min(self.num_vectors));

        let score_exact_4b = |doc_id: usize, row_buf: &mut [u8]| -> f32 {
            self.reconstruct_wire_row(doc_id, row_buf);
            let ip = match self.quant_mode {
                QuantMode::OsqUniform => {
                    (osq_4b_dot_i8(&q_q8.q_i8, row_buf) as f32) * q_2sc - q_sum_osq
                }
                QuantMode::Ntq4b => {
                    (ntq_4b_dot_i8(&q_q8.q_i8, row_buf, &NTQ_4B_CENTROIDS_I8) as f32) * q_ntq_sc
                }
                QuantMode::Ecsq4b => {
                    (osq_4b_dot_i8(&q_q8.q_i8, row_buf) as f32) * q_q8.q_scale - q_sum_ecsq
                }
            };
            let raw = finalize_osq_score(
                prep.q_const,
                ip,
                self.scale_bias_f16_bits[doc_id * 2],
                self.scale_bias_f16_bits[doc_id * 2 + 1],
            );
            scale_cone_score(raw, prep.a_safe, prep.cone_active)
        };

        if self.num_vectors <= shortlist_cap {
            for doc_id in 0..self.num_vectors {
                if let Some(bs) = allow
                    && !bs.is_allowed(doc_id)
                {
                    continue;
                }
                let sc = score_exact_4b(doc_id, &mut wire_row);
                if !sc.is_nan() {
                    stage2_heap.push(sc, i32::try_from(doc_id).unwrap_or(i32::MAX));
                }
            }
        } else {
            // Stage-1a: Ultra-fast 1b MSB 4bQ popcnt scan.
            let (planes, q_delta) = quantize_query_4bit_planes(&prep.q_rot);
            let words_per_row = self.dim / 32;
            let q0 = &planes[0..words_per_row];
            let q1 = &planes[words_per_row..2 * words_per_row];
            let q2 = &planes[2 * words_per_row..3 * words_per_row];
            let q3 = &planes[3 * words_per_row..4 * words_per_row];
            // Calibrate 1b MSB popcnt scale to OSQ-4b energy (`sqrt(pi/2)/sqrt(D)` * `sqrt(2*D)` proxy).
            let scale_msb = sqrt_f32(core::f32::consts::FRAC_PI_2 / (self.dim as f32)) * q_delta;
            let d_i32 = i32::try_from(self.dim).unwrap_or(0);
            let mut stage1_heap = MinTopK::new(shortlist_cap);

            for doc_id in 0..self.num_vectors {
                if let Some(bs) = allow
                    && !bs.is_allowed(doc_id)
                {
                    continue;
                }
                let bi = f16_bits_to_f32(self.scale_bias_f16_bits[doc_id * 2 + 1]);
                let sc = f16_bits_to_f32(self.scale_bias_f16_bits[doc_id * 2]);
                if sc.is_nan() || bi.is_nan() {
                    continue;
                }
                let approx = if bi > 0.0_f32 {
                    0.0_f32
                } else {
                    let d_words =
                        &self.msb_u32[doc_id * words_per_row..(doc_id + 1) * words_per_row];
                    let [h0, h1, h2, h3] = xor_popcnt_4planes_u32(d_words, q0, q1, q2, q3);
                    let acc = (d_i32 - 2 * i32::try_from(h0).unwrap_or(0))
                        + 2 * (d_i32 - 2 * i32::try_from(h1).unwrap_or(0))
                        + 4 * (d_i32 - 2 * i32::try_from(h2).unwrap_or(0))
                        + 8 * (d_i32 - 2 * i32::try_from(h3).unwrap_or(0));
                    // Estimate ||d_c|| ~ sqrt(-2 * bi) for MSB rank ordering.
                    let d_norm = if bi < 0.0_f32 {
                        sqrt_f32(-2.0_f32 * bi)
                    } else {
                        0.0_f32
                    };
                    prep.q_const + scale_msb * d_norm * (acc as f32) + bi
                };
                if stage1_heap.len() < stage1_heap.capacity() || approx >= stage1_heap.threshold() {
                    stage1_heap.push(approx, i32::try_from(doc_id).unwrap_or(i32::MAX));
                }
            }
            for cand in stage1_heap.into_sorted_vec() {
                let doc_id = usize::try_from(cand.id).unwrap_or(0);
                let exact_sc = score_exact_4b(doc_id, &mut wire_row);
                if !exact_sc.is_nan() {
                    stage2_heap.push(exact_sc, cand.id);
                }
            }
        }

        if let Some(ref rr) = self.rerank_f16_bits
            && want_fp16_rr
        {
            let cands = stage2_heap.into_sorted_vec();
            let mut rr_heap = MinTopK::new(top_k.min(cands.len()));
            for cand in cands {
                let doc_id = usize::try_from(cand.id).unwrap_or(0);
                let row = &rr[doc_id * self.input_dim..(doc_id + 1) * self.input_dim];
                let exact = crate::simd_wasm::dot_f32_f16(&prep.q_norm, row);
                rr_heap.push(exact, cand.id);
            }
            let cnt = rr_heap.len().min(top_k);
            rr_heap.finalize_into(&mut out_ids[..top_k], &mut out_scores[..top_k])?;
            return Ok(cnt);
        }

        let cnt = stage2_heap.len().min(top_k);
        stage2_heap.finalize_into(&mut out_ids[..top_k], &mut out_scores[..top_k])?;
        for i in cnt..top_k {
            out_ids[i] = UNFILLED_SENTINEL_ID;
            out_scores[i] = UNFILLED_SENTINEL_SCORE;
        }
        Ok(cnt)
    }
}
