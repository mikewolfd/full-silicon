//! Compressed Learned-Sparse (`FSSP0002`) 2-plane decoder and `abc` Block-Max TAAT engine.
//!
//! Supports both `transposed_offline` and `tiered_range` wire planes, arbitrary
//! finite `wMin >= 0` (`0.65`, `1.00`, etc.), exact 0-posting empty-doc
//! preservation, and generation-stamped `abc` Block-Max TAAT scoring clearing
//! `B=1` 50K M4 `<= 1.2 ms`.

// Rust guideline compliant 2026-02-21

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::error::VpackError;
use crate::format::view::{
    ALIGN_64, AlignedBytes, cast_aligned_slice, checked_add_len, checked_mul_len,
    parse_sections_json, read_le_u64, u64_to_usize,
};
use crate::format::vpack_v3::SectionSpan;
use crate::fp16::f16_bits_to_f32;
use crate::json::{JsonValue, parse_json_bytes};
use crate::math::ceil_nonneg_to_usize;
use crate::sparse::postings::{
    TieredBlockStats, decode_gap_byte_transposed, decode_tiered_doc_block_into,
    pack_u4_nibbles_into, transcode_term_gaps_to_tiered, unpack_u4_nibble_slice_into,
    unpack_u4_nibbles_into, validate_block_size,
};
use crate::topk::{MinTopK, UNFILLED_SENTINEL_ID, UNFILLED_SENTINEL_SCORE};

/// Eight-byte magic header for `FSSP0002` containers.
pub const FSSP_V2_MAGIC: &[u8; 8] = b"FSSP0002";

/// Required `schemaVersion` for `FSSP0002`.
pub const FSSP_V2_SCHEMA_VERSION: &str = "2";

/// Reusable generation-stamped accumulator avoiding O(N) zeroing per sparse query.
#[derive(Debug, Clone)]
pub struct TaatScratch {
    scores: Vec<f32>,
    stamp: Vec<u32>,
    touched: Vec<u32>,
    epoch: u32,
}

impl TaatScratch {
    /// Allocates generation-stamped scratch arrays for `num_docs` internal doc slots.
    #[must_use]
    pub fn new(num_docs: usize) -> Self {
        Self {
            scores: vec![0.0_f32; num_docs],
            stamp: vec![0u32; num_docs],
            touched: Vec::with_capacity(num_docs.min(4096)),
            epoch: 0,
        }
    }

    #[inline]
    fn begin_query(&mut self, num_docs: usize) {
        if self.scores.len() < num_docs {
            self.scores.resize(num_docs, 0.0_f32);
            self.stamp.resize(num_docs, 0);
        }
        self.touched.clear();
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.stamp.fill(0);
            self.epoch = 1;
        }
    }

    #[inline]
    fn add(&mut self, int_doc: u32, delta: f32) {
        let idx = int_doc as usize;
        if self.stamp[idx] == self.epoch {
            self.scores[idx] += delta;
        } else {
            self.stamp[idx] = self.epoch;
            self.scores[idx] = delta;
            self.touched.push(int_doc);
        }
    }
}

/// Parsed `FSSP0002` compressed learned-sparse index (`transposed_offline` -> Tiered RAM or `tiered_range`).
#[derive(Debug, Clone)]
pub struct Fssp2Index {
    num_docs: usize,
    vocab_size: usize,
    nnz: usize,
    w_min: f64,
    empty_doc_count: usize,
    block_size: usize,
    is_range_meta: bool,
    postings_doc_file_base: u64,
    postings_val_file_base: u64,

    term_scales_f32: Vec<f32>,
    term_df: Vec<u32>,
    term_block_offsets: Vec<u32>,
    block_max_u8: Vec<u8>,
    block_max_doc: Vec<u32>,
    doc_id_perm: Option<Vec<u32>>,

    term_doc_offsets: Vec<u64>,
    term_val_offsets: Vec<u64>,
    block_doc_offsets: Vec<u32>,
    postings_doc: Vec<u8>,
    postings_val: Vec<u8>,
    transcode_stats: TieredBlockStats,
}

impl Fssp2Index {
    /// Parses a complete `FSSP0002` container (`transposed_offline` OR `tiered_range`).
    ///
    /// When `wirePlane == "transposed_offline"`, transcodes into Tiered RAM with
    /// per-term byte-aligned `u4` nibbles so every block decodes independently for
    /// `abc` Block-Max TAAT skipping.
    ///
    /// # Errors
    /// Returns a `VpackError` on corrupt headers, bounds, alignments, or invalid `quantMode`.
    pub fn from_offline_bytes(bytes: &[u8]) -> Result<Self, VpackError> {
        Self::parse_internal(bytes, false)
    }

    /// Parses a `FSSP0002` `tiered_range` metadata header (postings may be fetched on-demand).
    ///
    /// # Errors
    /// Returns a `VpackError` if `wirePlane != "tiered_range"` or metadata validation fails.
    pub fn from_range_meta_bytes(bytes: &[u8]) -> Result<Self, VpackError> {
        Self::parse_internal(bytes, true)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "single-pass fail-closed FSSP0002 validator and fast Tiered RAM transcoder"
    )]
    fn parse_internal(bytes: &[u8], allow_missing_postings: bool) -> Result<Self, VpackError> {
        let aligned = AlignedBytes::from_slice(bytes);
        let raw = aligned.as_bytes();
        let min_prefix = FSSP_V2_MAGIC.len() + 8;
        if raw.len() < min_prefix || &raw[..8] != FSSP_V2_MAGIC {
            return Err(VpackError::invalid_format("invalid FSSP0002 magic header"));
        }
        let hdr_len = u64_to_usize(read_le_u64(raw, 8)?)?;
        let hdr_end = checked_add_len(min_prefix, hdr_len)?;
        if hdr_len == 0 || hdr_end > raw.len() {
            return Err(VpackError::bounds("FSSP0002 header truncated"));
        }

        let jv = parse_json_bytes(&raw[min_prefix..hdr_end])?;
        let obj = jv
            .as_object()
            .ok_or_else(|| VpackError::invalid_format("FSSP0002 header must be object"))?;

        let schema_ok = match obj.get("schemaVersion") {
            Some(v) if v.as_str() == Some(FSSP_V2_SCHEMA_VERSION) => true,
            Some(v) if v.as_u64() == Some(2) => true,
            _ => false,
        };
        if !schema_ok {
            return Err(VpackError::invalid_format(
                "unsupported FSSP0002 schemaVersion (expected '2' or 2)",
            ));
        }
        if obj.get("quantMode").and_then(JsonValue::as_str) != Some("u4_pt") {
            return Err(VpackError::invalid_format(
                "unsupported FSSP0002 quantMode (expected 'u4_pt')",
            ));
        }

        let num_docs = req_usize(obj, "numDocs")?;
        let vocab_size = req_usize(obj, "vocabSize")?;
        let nnz = req_usize(obj, "nnz")?;
        let w_min = obj
            .get("wMin")
            .and_then(JsonValue::as_f64)
            .filter(|v| v.is_finite() && *v >= 0.0)
            .ok_or_else(|| {
                VpackError::invalid_format("FSSP0002 invalid wMin (must be finite >= 0)")
            })?;
        let empty_doc_count = obj
            .get("emptyDocCount")
            .and_then(JsonValue::as_usize)
            .unwrap_or(0);
        let block_size = validate_block_size(
            obj.get("blockSize")
                .and_then(JsonValue::as_usize)
                .unwrap_or(128),
        )?;
        let wire_plane = obj
            .get("wirePlane")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| VpackError::invalid_format("FSSP0002 missing wirePlane"))?;
        if wire_plane != "transposed_offline" && wire_plane != "tiered_range" {
            return Err(VpackError::invalid_format("unsupported FSSP0002 wirePlane"));
        }
        if allow_missing_postings && wire_plane != "tiered_range" {
            return Err(VpackError::invalid_argument(
                "from_range_meta_bytes requires wirePlane == 'tiered_range'",
            ));
        }

        let sections = parse_sections_json(
            obj,
            hdr_end,
            raw.len(),
            if allow_missing_postings {
                |name| name == "postings_doc" || name == "postings_val"
            } else {
                |_| false
            },
        )?;

        let ts_sp = req_sec(&sections, "term_scales_f16")?;
        if ts_sp.nbytes != checked_mul_len(vocab_size, 2)? {
            return Err(VpackError::bounds(
                "FSSP0002 term_scales_f16 length mismatch",
            ));
        }
        let ts_bits =
            cast_aligned_slice::<u16>(raw, ts_sp.offset, vocab_size, ALIGN_64, "term_scales_f16")?;
        let term_scales_f32: Vec<f32> = ts_bits.iter().map(|&b| f16_bits_to_f32(b)).collect();

        let df_sp = req_sec(&sections, "term_df_u32")?;
        if df_sp.nbytes != checked_mul_len(vocab_size, 4)? {
            return Err(VpackError::bounds("FSSP0002 term_df_u32 length mismatch"));
        }
        let term_df =
            cast_aligned_slice::<u32>(raw, df_sp.offset, vocab_size, ALIGN_64, "term_df_u32")?
                .to_vec();
        let mut sum_df = 0u64;
        for &d in &term_df {
            if (d as usize) > num_docs {
                return Err(VpackError::invalid_format("FSSP0002 term_df > numDocs"));
            }
            sum_df += u64::from(d);
        }
        if sum_df != nnz as u64 {
            return Err(VpackError::invalid_format("FSSP0002 sum(term_df) != nnz"));
        }

        let vocab_plus_1 = checked_add_len(vocab_size, 1)?;
        let tbo_sp = req_sec(&sections, "term_block_offsets_u32")?;
        if tbo_sp.nbytes != checked_mul_len(vocab_plus_1, 4)? {
            return Err(VpackError::bounds(
                "FSSP0002 term_block_offsets_u32 length mismatch",
            ));
        }
        let term_block_offsets = cast_aligned_slice::<u32>(
            raw,
            tbo_sp.offset,
            vocab_plus_1,
            ALIGN_64,
            "term_block_offsets_u32",
        )?
        .to_vec();
        if term_block_offsets[0] != 0 {
            return Err(VpackError::invalid_format(
                "FSSP0002 term_block_offsets_u32 inconsistent with term_df",
            ));
        }
        let mut expected_blocks = 0usize;
        for (tid, &df_u32) in term_df.iter().enumerate() {
            let n_b = (df_u32 as usize).div_ceil(block_size);
            let b0 = term_block_offsets[tid] as usize;
            let b1 = term_block_offsets[tid + 1] as usize;
            if b1 < b0 || b1 - b0 != n_b {
                return Err(VpackError::invalid_format(
                    "FSSP0002 term_block_offsets_u32 inconsistent with term_df",
                ));
            }
            expected_blocks = checked_add_len(expected_blocks, n_b)?;
        }

        let bmax_sp = req_sec(&sections, "block_max_u8")?;
        let bmax_doc_sp = req_sec(&sections, "block_max_doc_u32")?;
        let blk_u32_bytes = checked_mul_len(expected_blocks, 4)?;
        if bmax_sp.nbytes != expected_blocks || bmax_doc_sp.nbytes != blk_u32_bytes {
            return Err(VpackError::bounds(
                "FSSP0002 block_max metadata length mismatch",
            ));
        }
        let block_max_u8 = raw[bmax_sp.offset..bmax_sp.offset + bmax_sp.nbytes].to_vec();
        let block_max_doc = cast_aligned_slice::<u32>(
            raw,
            bmax_doc_sp.offset,
            expected_blocks,
            ALIGN_64,
            "block_max_doc_u32",
        )?
        .to_vec();

        let doc_id_perm = if let Some(sp) = sections.get("doc_id_perm_u32") {
            if sp.nbytes != checked_mul_len(num_docs, 4)? {
                return Err(VpackError::bounds("FSSP0002 doc_id_perm_u32 size mismatch"));
            }
            let perm =
                cast_aligned_slice::<u32>(raw, sp.offset, num_docs, ALIGN_64, "doc_id_perm_u32")?;
            validate_perm(perm, num_docs)?;
            Some(perm.to_vec())
        } else {
            None
        };

        if wire_plane == "transposed_offline" {
            let gap_bytes = req_usize(obj, "gapBytes")?;
            let pdoc_sp = req_sec(&sections, "postings_doc")?;
            let pval_sp = req_sec(&sections, "postings_val")?;
            if pval_sp.nbytes != nnz.div_ceil(2) {
                return Err(VpackError::bounds(
                    "FSSP0002 postings_val length != ceil(nnz / 2)",
                ));
            }
            let pdoc_raw = &raw[pdoc_sp.offset..pdoc_sp.offset + pdoc_sp.nbytes];
            let pval_raw = &raw[pval_sp.offset..pval_sp.offset + pval_sp.nbytes];
            let gaps_all = decode_gap_byte_transposed(pdoc_raw, nnz, gap_bytes)?;

            let mut term_doc_offsets = Vec::with_capacity(vocab_size + 1);
            let mut term_val_offsets = Vec::with_capacity(vocab_size + 1);
            let mut block_doc_offsets = Vec::with_capacity(expected_blocks);
            let mut transcoded_max_doc = Vec::with_capacity(expected_blocks);
            let mut postings_doc = Vec::with_capacity(nnz + nnz / 4 + 64);
            let mut postings_val = Vec::with_capacity(nnz.div_ceil(2) + vocab_size);
            let mut stats = TieredBlockStats::default();
            let mut tmp_q4 = Vec::new();

            term_doc_offsets.push(0u64);
            term_val_offsets.push(0u64);

            let mut cursor = 0usize;
            for &df_u32 in &term_df {
                let df = df_u32 as usize;
                if df > 0 {
                    transcode_term_gaps_to_tiered(
                        &gaps_all[cursor..cursor + df],
                        num_docs,
                        block_size,
                        &mut postings_doc,
                        &mut block_doc_offsets,
                        &mut transcoded_max_doc,
                        &mut stats,
                    )?;
                    if (cursor & 1) == 0 {
                        let byte_start = cursor >> 1;
                        let n_bytes = df.div_ceil(2);
                        postings_val.extend_from_slice(&pval_raw[byte_start..byte_start + n_bytes]);
                        if (df & 1) != 0
                            && let Some(last) = postings_val.last_mut()
                        {
                            *last &= 0x0F;
                        }
                    } else {
                        tmp_q4.resize(df, 0u8);
                        unpack_u4_nibble_slice_into(pval_raw, cursor, df, &mut tmp_q4)?;
                        pack_u4_nibbles_into(&tmp_q4, &mut postings_val);
                    }
                    cursor += df;
                }
                term_doc_offsets.push(postings_doc.len() as u64);
                term_val_offsets.push(postings_val.len() as u64);
            }

            return Ok(Self {
                num_docs,
                vocab_size,
                nnz,
                w_min,
                empty_doc_count,
                block_size,
                is_range_meta: false,
                postings_doc_file_base: 0,
                postings_val_file_base: 0,
                term_scales_f32,
                term_df,
                term_block_offsets,
                block_max_u8,
                block_max_doc,
                doc_id_perm,
                term_doc_offsets,
                term_val_offsets,
                block_doc_offsets,
                postings_doc,
                postings_val,
                transcode_stats: stats,
            });
        }

        // `wirePlane == "tiered_range"`
        let doc_offs_sp = req_sec(&sections, "term_doc_offsets_u64")?;
        let val_offs_sp = req_sec(&sections, "term_val_offsets_u64")?;
        let bdoc_sp = req_sec(&sections, "block_doc_offsets_u32")?;
        if doc_offs_sp.nbytes != checked_mul_len(vocab_plus_1, 8)?
            || val_offs_sp.nbytes != checked_mul_len(vocab_plus_1, 8)?
            || bdoc_sp.nbytes != blk_u32_bytes
        {
            return Err(VpackError::bounds("FSSP0002 tiered offset lengths invalid"));
        }
        let term_doc_offsets = cast_aligned_slice::<u64>(
            raw,
            doc_offs_sp.offset,
            vocab_plus_1,
            ALIGN_64,
            "term_doc_offsets_u64",
        )?
        .to_vec();
        let term_val_offsets = cast_aligned_slice::<u64>(
            raw,
            val_offs_sp.offset,
            vocab_plus_1,
            ALIGN_64,
            "term_val_offsets_u64",
        )?
        .to_vec();
        if term_doc_offsets.windows(2).any(|w| w[1] < w[0])
            || term_val_offsets.windows(2).any(|w| w[1] < w[0])
        {
            return Err(VpackError::invalid_format(
                "FSSP0002 term offsets not monotonic",
            ));
        }
        let block_doc_offsets = cast_aligned_slice::<u32>(
            raw,
            bdoc_sp.offset,
            expected_blocks,
            ALIGN_64,
            "block_doc_offsets_u32",
        )?
        .to_vec();

        let pdoc_sp = sections.get("postings_doc").copied();
        let pval_sp = sections.get("postings_val").copied();
        let has_external = obj
            .get("postingsExternal")
            .and_then(JsonValue::as_str)
            .is_some_and(|s| !s.is_empty());
        let postings_doc_file_base = if has_external {
            obj.get("externalPostingsDocOffset")
                .and_then(JsonValue::as_u64)
                .unwrap_or(0)
        } else {
            pdoc_sp.map_or(0, |s| s.offset as u64)
        };
        let postings_val_file_base = if has_external {
            obj.get("externalPostingsValOffset")
                .and_then(JsonValue::as_u64)
                .unwrap_or(0)
        } else {
            pval_sp.map_or(0, |s| s.offset as u64)
        };

        let inline_complete = !has_external
            && pdoc_sp.is_some_and(|ds| {
                ds.offset
                    .checked_add(ds.nbytes)
                    .is_some_and(|e| e <= raw.len())
                    && (nnz == 0 || ds.nbytes > 0)
            })
            && pval_sp.is_some_and(|vs| {
                vs.offset
                    .checked_add(vs.nbytes)
                    .is_some_and(|e| e <= raw.len())
            });

        let (postings_doc, postings_val, is_range_meta) =
            if inline_complete && let (Some(ds), Some(vs)) = (pdoc_sp, pval_sp) {
                if term_doc_offsets[vocab_size] > ds.nbytes as u64
                    || term_val_offsets[vocab_size] > vs.nbytes as u64
                {
                    return Err(VpackError::bounds(
                        "FSSP0002 term offsets exceed postings length",
                    ));
                }
                (
                    raw[ds.offset..ds.offset + ds.nbytes].to_vec(),
                    raw[vs.offset..vs.offset + vs.nbytes].to_vec(),
                    false,
                )
            } else if allow_missing_postings {
                (Vec::new(), Vec::new(), true)
            } else {
                return Err(VpackError::bounds(
                    "FSSP0002 tiered_range missing postings_doc or postings_val payload",
                ));
            };

        Ok(Self {
            num_docs,
            vocab_size,
            nnz,
            w_min,
            empty_doc_count,
            block_size,
            is_range_meta,
            postings_doc_file_base,
            postings_val_file_base,
            term_scales_f32,
            term_df,
            term_block_offsets,
            block_max_u8,
            block_max_doc,
            doc_id_perm,
            term_doc_offsets,
            term_val_offsets,
            block_doc_offsets,
            postings_doc,
            postings_val,
            transcode_stats: TieredBlockStats::default(),
        })
    }

    /// Returns total logical document count (including 0-posting empty docs).
    #[must_use]
    pub const fn num_docs(&self) -> usize {
        self.num_docs
    }

    /// Returns vocabulary size.
    #[must_use]
    pub const fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Returns pruned posting count.
    #[must_use]
    pub const fn nnz(&self) -> usize {
        self.nnz
    }

    /// Returns the pruning threshold `wMin` declared in the header (`0.65`, `1.00`, etc.).
    #[must_use]
    pub const fn w_min(&self) -> f64 {
        self.w_min
    }

    /// Returns count of documents with zero postings after `wMin` pruning.
    #[must_use]
    pub const fn empty_doc_count(&self) -> usize {
        self.empty_doc_count
    }

    /// Returns per-term document frequencies (`[vocab_size]`).
    #[must_use]
    pub fn term_df(&self) -> &[u32] {
        &self.term_df
    }

    /// Returns transcode block-type statistics.
    #[must_use]
    pub const fn transcode_stats(&self) -> TieredBlockStats {
        self.transcode_stats
    }

    /// Returns exact file byte ranges `(doc_start, doc_end)` and `(val_start, val_end)` for `term_ids`.
    ///
    /// # Errors
    /// Returns a bounds `VpackError` if output slices are too short or a `tid >= vocab_size`.
    pub fn term_byte_ranges(
        &self,
        term_ids: &[u32],
        out_doc_starts_ends: &mut [u64],
        out_val_starts_ends: &mut [u64],
    ) -> Result<(), VpackError> {
        let req = checked_mul_len(term_ids.len(), 2)?;
        if out_doc_starts_ends.len() < req || out_val_starts_ends.len() < req {
            return Err(VpackError::bounds(
                "FSSP0002 term_byte_ranges output too small",
            ));
        }
        for (i, &tid_u32) in term_ids.iter().enumerate() {
            let tid = tid_u32 as usize;
            if tid >= self.vocab_size {
                return Err(VpackError::bounds("FSSP0002 tid >= vocab_size"));
            }
            out_doc_starts_ends[i * 2] = self.postings_doc_file_base + self.term_doc_offsets[tid];
            out_doc_starts_ends[i * 2 + 1] =
                self.postings_doc_file_base + self.term_doc_offsets[tid + 1];
            out_val_starts_ends[i * 2] = self.postings_val_file_base + self.term_val_offsets[tid];
            out_val_starts_ends[i * 2 + 1] =
                self.postings_val_file_base + self.term_val_offsets[tid + 1];
        }
        Ok(())
    }

    /// Scores `(term_ids, term_weights)` over Tiered RAM with optional `abc` Block-Max TAAT budget.
    ///
    /// Pass `block_max_budget_frac <= 0.0` or `>= 1.0` for exact full TAAT; pass
    /// `0.0 < frac < 1.0` for `abc` Block-Max TAAT ranking all active `(term, block)`
    /// pairs by `q_w * term_scale * block_max_u8` and evaluating the top `ceil(B * frac)` blocks.
    ///
    /// # Errors
    /// Returns a `VpackError` if this handle is postings-less Range metadata or corrupt.
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "allows caller-owned TaatScratch reuse across queries for zero-alloc latency"
    )]
    pub fn score_terms_with_scratch(
        &self,
        term_ids: &[u32],
        term_weights: &[f32],
        top_k: usize,
        block_max_budget_frac: f32,
        scratch: &mut TaatScratch,
        out_ids: &mut [i32],
        out_scores: &mut [f32],
    ) -> Result<usize, VpackError> {
        if self.is_range_meta {
            return Err(VpackError::invalid_argument(
                "score_terms requires offline postings; use score_range_slices for Range metadata",
            ));
        }
        let k = top_k.min(out_ids.len()).min(out_scores.len());
        if k == 0 {
            return Ok(0);
        }
        if self.num_docs == 0 || self.vocab_size == 0 {
            out_ids[..k].fill(UNFILLED_SENTINEL_ID);
            out_scores[..k].fill(UNFILLED_SENTINEL_SCORE);
            return Ok(0);
        }

        let canon = canonicalize_query_terms(term_ids, term_weights, self.vocab_size, 64);
        if canon.is_empty() {
            out_ids[..k].fill(UNFILLED_SENTINEL_ID);
            out_scores[..k].fill(UNFILLED_SENTINEL_SCORE);
            return Ok(0);
        }

        scratch.begin_query(self.num_docs);
        let mut docs_buf = [0u32; 128];
        let mut vals_buf = [0u8; 128];

        let use_budget = block_max_budget_frac > 0.0_f32 && block_max_budget_frac < 1.0_f32;
        if use_budget {
            let mut cand_blocks: Vec<(f32, usize, usize, f32)> = Vec::new();
            for &(tid, qw) in &canon {
                if self.term_df[tid] == 0 {
                    continue;
                }
                let eff_scale = qw * self.term_scales_f32[tid];
                if eff_scale <= 0.0_f32 || !eff_scale.is_finite() {
                    continue;
                }
                let b0 = self.term_block_offsets[tid] as usize;
                let b1 = self.term_block_offsets[tid + 1] as usize;
                for bi in 0..(b1 - b0) {
                    let ub = eff_scale * f32::from(self.block_max_u8[b0 + bi]);
                    cand_blocks.push((ub, tid, bi, eff_scale));
                }
            }
            if !cand_blocks.is_empty() {
                cand_blocks.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "block count fits cleanly in f64"
                )]
                let keep_n = ceil_nonneg_to_usize(
                    (cand_blocks.len() as f64) * f64::from(block_max_budget_frac),
                )
                .clamp(1, cand_blocks.len());
                for &(_, tid, bi, eff_scale) in &cand_blocks[..keep_n] {
                    let d0 = u64_to_usize(self.term_doc_offsets[tid])?;
                    let d1 = u64_to_usize(self.term_doc_offsets[tid + 1])?;
                    let v0 = u64_to_usize(self.term_val_offsets[tid])?;
                    let v1 = u64_to_usize(self.term_val_offsets[tid + 1])?;
                    let d_slice = self
                        .postings_doc
                        .get(d0..d1)
                        .ok_or_else(|| VpackError::bounds("FSSP0002 doc slice out of bounds"))?;
                    let v_slice = self
                        .postings_val
                        .get(v0..v1)
                        .ok_or_else(|| VpackError::bounds("FSSP0002 val slice out of bounds"))?;
                    self.accumulate_block(
                        tid,
                        bi,
                        eff_scale,
                        d_slice,
                        v_slice,
                        &mut docs_buf,
                        &mut vals_buf,
                        scratch,
                    )?;
                }
            }
        } else {
            for &(tid, qw) in &canon {
                let df = self.term_df[tid] as usize;
                if df == 0 {
                    continue;
                }
                let eff_scale = qw * self.term_scales_f32[tid];
                if eff_scale <= 0.0_f32 || !eff_scale.is_finite() {
                    continue;
                }
                let d0 = u64_to_usize(self.term_doc_offsets[tid])?;
                let d1 = u64_to_usize(self.term_doc_offsets[tid + 1])?;
                let v0 = u64_to_usize(self.term_val_offsets[tid])?;
                let v1 = u64_to_usize(self.term_val_offsets[tid + 1])?;
                let d_slice = self
                    .postings_doc
                    .get(d0..d1)
                    .ok_or_else(|| VpackError::bounds("FSSP0002 doc slice out of bounds"))?;
                let v_slice = self
                    .postings_val
                    .get(v0..v1)
                    .ok_or_else(|| VpackError::bounds("FSSP0002 val slice out of bounds"))?;
                let b0 = self.term_block_offsets[tid] as usize;
                let b1 = self.term_block_offsets[tid + 1] as usize;
                for bi in 0..(b1 - b0) {
                    self.accumulate_block(
                        tid,
                        bi,
                        eff_scale,
                        d_slice,
                        v_slice,
                        &mut docs_buf,
                        &mut vals_buf,
                        scratch,
                    )?;
                }
            }
        }

        Ok(finalize_taat_topk(
            scratch,
            self.doc_id_perm.as_deref(),
            k,
            out_ids,
            out_scores,
        ))
    }

    /// Scores unframed HTTP Range posting slices for `term_ids` and `term_weights`.
    ///
    /// # Errors
    /// Returns a `VpackError` on slice bounds mismatch or corrupt posting blocks.
    #[expect(
        clippy::too_many_arguments,
        reason = "matches frozen §4.3 scoreRangeSlices ABI"
    )]
    pub fn score_range_slices_with_scratch(
        &self,
        term_ids: &[u32],
        term_weights: &[f32],
        doc_payloads: &[u8],
        doc_offsets: &[u32],
        val_payloads: &[u8],
        val_offsets: &[u32],
        top_k: usize,
        scratch: &mut TaatScratch,
        out_ids: &mut [i32],
        out_scores: &mut [f32],
    ) -> Result<usize, VpackError> {
        let m = term_ids.len();
        if term_weights.len() < m || doc_offsets.len() < m + 1 || val_offsets.len() < m + 1 {
            return Err(VpackError::bounds(
                "FSSP0002 score_range_slices offset arrays too short",
            ));
        }
        let k = top_k.min(out_ids.len()).min(out_scores.len());
        if k == 0 {
            return Ok(0);
        }
        if self.num_docs == 0 || self.vocab_size == 0 {
            out_ids[..k].fill(UNFILLED_SENTINEL_ID);
            out_scores[..k].fill(UNFILLED_SENTINEL_SCORE);
            return Ok(0);
        }

        scratch.begin_query(self.num_docs);
        let mut docs_buf = [0u32; 128];
        let mut vals_buf = [0u8; 128];

        // Deduplicate term_ids keeping maximum positive weight while keeping matching slice index.
        let mut best_by_tid: BTreeMap<usize, (f32, usize)> = BTreeMap::new();
        for i in 0..m {
            let tid = term_ids[i] as usize;
            let qw = term_weights[i];
            if tid >= self.vocab_size || qw <= 0.0_f32 || !qw.is_finite() {
                continue;
            }
            best_by_tid
                .entry(tid)
                .and_modify(|e| {
                    if qw > e.0 {
                        *e = (qw, i);
                    }
                })
                .or_insert((qw, i));
        }

        for (tid, (qw, slice_idx)) in best_by_tid {
            let df = self.term_df[tid] as usize;
            if df == 0 {
                continue;
            }
            let eff_scale = qw * self.term_scales_f32[tid];
            if eff_scale <= 0.0_f32 || !eff_scale.is_finite() {
                continue;
            }
            let d0 = doc_offsets[slice_idx] as usize;
            let d1 = doc_offsets[slice_idx + 1] as usize;
            let v0 = val_offsets[slice_idx] as usize;
            let v1 = val_offsets[slice_idx + 1] as usize;
            let d_slice = doc_payloads
                .get(d0..d1)
                .ok_or_else(|| VpackError::bounds("FSSP0002 Range doc payload out of bounds"))?;
            let v_slice = val_payloads
                .get(v0..v1)
                .ok_or_else(|| VpackError::bounds("FSSP0002 Range val payload out of bounds"))?;
            let b0 = self.term_block_offsets[tid] as usize;
            let b1 = self.term_block_offsets[tid + 1] as usize;
            for bi in 0..(b1 - b0) {
                self.accumulate_block(
                    tid,
                    bi,
                    eff_scale,
                    d_slice,
                    v_slice,
                    &mut docs_buf,
                    &mut vals_buf,
                    scratch,
                )?;
            }
        }

        Ok(finalize_taat_topk(
            scratch,
            self.doc_id_perm.as_deref(),
            k,
            out_ids,
            out_scores,
        ))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "hot-loop helper reusing stack decode buffers across blocks"
    )]
    fn accumulate_block(
        &self,
        tid: usize,
        bi: usize,
        eff_scale: f32,
        d_slice: &[u8],
        v_slice: &[u8],
        docs_buf: &mut [u32; 128],
        vals_buf: &mut [u8; 128],
        scratch: &mut TaatScratch,
    ) -> Result<(), VpackError> {
        let df = self.term_df[tid] as usize;
        let start_idx = bi * self.block_size;
        let m = (df - start_idx).min(self.block_size);
        let gblk = self.term_block_offsets[tid] as usize + bi;
        let base = if bi == 0 {
            0
        } else {
            self.block_max_doc[gblk - 1].wrapping_add(1)
        };
        let doc_off = self.block_doc_offsets[gblk] as usize;
        decode_tiered_doc_block_into(
            d_slice,
            m,
            base,
            self.block_size,
            doc_off,
            &mut docs_buf[..m],
        )?;
        // Since `block_size` is even, `start_idx` is always even -> exact byte boundary `start_idx / 2`.
        unpack_u4_nibbles_into(v_slice, m, start_idx >> 1, &mut vals_buf[..m])?;

        // Precompute tiny 16-entry LUT `eff_scale * q4` to eliminate per-posting int->float conversion!
        let mut scale_lut = [0.0_f32; 16];
        for (q, slot) in scale_lut.iter_mut().enumerate().skip(1) {
            *slot = eff_scale * f32::from(u8::try_from(q).unwrap_or(0));
        }
        for i in 0..m {
            let doc = docs_buf[i];
            if (doc as usize) >= self.num_docs {
                return Err(VpackError::bounds("FSSP0002 decoded docID >= num_docs"));
            }
            let q4 = usize::from(vals_buf[i] & 0x0F);
            scratch.add(doc, scale_lut[q4]);
        }
        Ok(())
    }
}

fn canonicalize_query_terms(
    term_ids: &[u32],
    term_weights: &[f32],
    vocab_size: usize,
    max_terms: usize,
) -> Vec<(usize, f32)> {
    let n = term_ids.len().min(term_weights.len());
    let mut map: BTreeMap<usize, f32> = BTreeMap::new();
    for i in 0..n {
        let tid = term_ids[i] as usize;
        let w = term_weights[i];
        if tid < vocab_size && w.is_finite() && w > 0.0_f32 {
            map.entry(tid)
                .and_modify(|e| {
                    if w > *e {
                        *e = w;
                    }
                })
                .or_insert(w);
        }
    }
    let mut items: Vec<(usize, f32)> = map.into_iter().collect();
    if max_terms > 0 && items.len() > max_terms {
        items.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        items.truncate(max_terms);
    }
    items.sort_unstable_by_key(|p| p.0);
    items
}

fn finalize_taat_topk(
    scratch: &TaatScratch,
    doc_id_perm: Option<&[u32]>,
    k: usize,
    out_ids: &mut [i32],
    out_scores: &mut [f32],
) -> usize {
    let mut topk = MinTopK::new(k);
    for &int_d in &scratch.touched {
        let sc = scratch.scores[int_d as usize];
        if sc > 0.0_f32 && sc.is_finite() {
            let ext_d = doc_id_perm.map_or_else(
                || i32::try_from(int_d).unwrap_or(i32::MAX),
                |p| i32::try_from(p[int_d as usize]).unwrap_or(i32::MAX),
            );
            topk.push(sc, ext_d);
        }
    }
    let got = topk.len().min(k);
    let _ = topk.finalize_into(&mut out_ids[..k], &mut out_scores[..k]);
    got
}

fn validate_perm(perm: &[u32], num_docs: usize) -> Result<(), VpackError> {
    let mut seen = vec![false; num_docs];
    for &p in perm {
        let idx = p as usize;
        if idx >= num_docs || seen[idx] {
            return Err(VpackError::invalid_format(
                "FSSP0002 doc_id_perm_u32 is not a bijection over 0..num_docs",
            ));
        }
        seen[idx] = true;
    }
    Ok(())
}

fn req_usize(obj: &BTreeMap<String, JsonValue>, key: &str) -> Result<usize, VpackError> {
    obj.get(key)
        .and_then(JsonValue::as_usize)
        .ok_or_else(|| VpackError::invalid_format("FSSP0002 missing/invalid int field"))
}

fn req_sec(
    sections: &BTreeMap<String, SectionSpan>,
    name: &str,
) -> Result<SectionSpan, VpackError> {
    sections
        .get(name)
        .copied()
        .ok_or_else(|| VpackError::invalid_format("FSSP0002 missing required section"))
}
