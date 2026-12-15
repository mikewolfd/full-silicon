//! Lossless 2-Plane RGP BM25 (`FSBM0002`) transcoder, `MaxScore` scorer, and Range decoder.
//!
//! Matches `fast_search.bm25_wire.FSBM2Index` to exact `0.0000` nDCG parity
//! across both `transposed_offline` (fast `< 5 ms` @ 57.6K transcode to Tiered
//! RAM) and `tiered_range` (unframed HTTP Range slices), with zero `regex` crate
//! and exact `doclen_overflow_u32` / `tf_overflow_u32` / `all_tf_eq_1` handling.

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
use crate::json::{JsonValue, parse_json_bytes};
use crate::math::ln_1p_f64;
use crate::sparse::postings::{
    TieredBlockStats, decode_tiered_doc_block_into, decode_tiered_tf_block_into,
    encode_tiered_doc_block, encode_tiered_tf_block_m1, set_bit_flag, unpack_bit_flag,
    validate_block_size,
};
use crate::topk::{MinTopK, UNFILLED_SENTINEL_ID, UNFILLED_SENTINEL_SCORE, is_better_hit};

/// Eight-byte magic header for `FSBM0002` containers.
pub const FSBM_V2_MAGIC: &[u8; 8] = b"FSBM0002";

/// Required `schemaVersion` for `FSBM0002`.
pub const FSBM_V2_SCHEMA_VERSION: &str = "2";

/// Compact open-addressing hash table mapping UTF-8 lexical term slices to `u32` IDs.
#[derive(Debug, Clone)]
struct CompactVocabMap {
    /// Flat UTF-8 byte arena storing all vocabulary strings.
    vocab_utf8: Vec<u8>,
    /// Offsets `[vocab_size + 1]` into `vocab_utf8`.
    vocab_offsets: Vec<u32>,
    /// Open-addressing hash slots (`u32::MAX` = empty, else `tid`).
    slots: Vec<u32>,
    mask: usize,
}

impl CompactVocabMap {
    fn build(vocab_offsets: &[u32], vocab_utf8: &[u8]) -> Result<Self, VpackError> {
        if vocab_offsets.is_empty() {
            return Ok(Self {
                vocab_utf8: Vec::new(),
                vocab_offsets: vec![0],
                slots: vec![u32::MAX; 8],
                mask: 7,
            });
        }
        let v = vocab_offsets.len() - 1;
        if vocab_offsets[0] != 0 || (vocab_offsets[v] as usize) > vocab_utf8.len() {
            return Err(VpackError::bounds(
                "FSBM0002 vocab_offsets_u32 out of bounds",
            ));
        }
        if vocab_offsets.windows(2).any(|w| w[1] < w[0]) {
            return Err(VpackError::invalid_format(
                "FSBM0002 vocab_offsets_u32 not monotonic",
            ));
        }
        let cap = (v.saturating_mul(2).max(8)).next_power_of_two();
        let mask = cap - 1;
        let mut slots = vec![u32::MAX; cap];
        for tid in 0..v {
            let s0 = vocab_offsets[tid] as usize;
            let s1 = vocab_offsets[tid + 1] as usize;
            let key = &vocab_utf8[s0..s1];
            #[expect(
                clippy::cast_possible_truncation,
                reason = "FNV-1a hash is masked to power-of-two table capacity"
            )]
            let mut idx = (fnv1a_hash(key) as usize) & mask;
            while slots[idx] != u32::MAX {
                idx = (idx + 1) & mask;
            }
            #[expect(
                clippy::cast_possible_truncation,
                reason = "vocab size validated against u32 offsets"
            )]
            {
                slots[idx] = tid as u32;
            }
        }
        Ok(Self {
            vocab_utf8: vocab_utf8.to_vec(),
            vocab_offsets: vocab_offsets.to_vec(),
            slots,
            mask,
        })
    }

    #[inline]
    fn get(&self, term: &[u8]) -> Option<usize> {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "FNV-1a hash is masked to power-of-two table capacity"
        )]
        let mut idx = (fnv1a_hash(term) as usize) & self.mask;
        loop {
            let entry = self.slots[idx];
            if entry == u32::MAX {
                return None;
            }
            let tid = entry as usize;
            let s0 = self.vocab_offsets[tid] as usize;
            let s1 = self.vocab_offsets[tid + 1] as usize;
            if &self.vocab_utf8[s0..s1] == term {
                return Some(tid);
            }
            idx = (idx + 1) & self.mask;
        }
    }
}

#[inline]
fn fnv1a_hash(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3_u64);
    }
    h
}

/// Tokenizes `text` into alphanumeric lexical tokens matching Python `re.findall(r"[^\W_]+", ...)`.
///
/// Zero `regex` crate; honors `lowercase` and `min_token_len` using Rust's built-in
/// Unicode `char::is_alphanumeric` (which matches Python `\w` excluding `_` and marks).
#[must_use]
pub fn tokenize_lexical(text: &str, lowercase: bool, min_token_len: usize) -> Vec<String> {
    if text.is_empty() {
        return Vec::new();
    }
    let eff_min = min_token_len.max(1);
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut cur_chars = 0usize;

    for ch in text.chars() {
        if is_lexical_word_char(ch) {
            if lowercase {
                for lc in ch.to_lowercase() {
                    cur.push(lc);
                    cur_chars += 1;
                }
            } else {
                cur.push(ch);
                cur_chars += 1;
            }
        } else if !cur.is_empty() {
            if cur_chars >= eff_min {
                out.push(core::mem::take(&mut cur));
            } else {
                cur.clear();
            }
            cur_chars = 0;
        }
    }
    if !cur.is_empty() && cur_chars >= eff_min {
        out.push(cur);
    }
    out
}

#[inline]
fn is_lexical_word_char(ch: char) -> bool {
    // Python `[^\W_]` matches Unicode alphanumeric characters (letters + numbers) excluding '_'.
    ch != '_' && ch.is_alphanumeric()
}

/// Exact BM25 IDF matching Python `bm25_wire.py` (`f32(ln(1 + (N - df + 0.5) / (df + 0.5)))`).
#[inline]
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "matches exact float64->float32 IDF formula in fast_search.bm25_wire"
)]
pub fn compute_bm25_idf_f32(num_docs: usize, df: u32) -> f32 {
    if df == 0 || num_docs == 0 {
        return 0.0_f32;
    }
    let n = num_docs as f64;
    let d = f64::from(df);
    ln_1p_f64((n - d + 0.5_f64) / (d + 0.5_f64)) as f32
}

/// Exact BM25 single-posting contribution in `f32`.
#[inline]
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    reason = "exact f32 arithmetic matching fast_search.bm25_wire._compute_bm25_posting_scores_f32"
)]
pub fn bm25_posting_score_f32(idf: f32, tf: u32, dl_norm: f32, k1: f32) -> f32 {
    let tf_f = tf as f32;
    let denom = tf_f + k1 * dl_norm;
    if denom <= 0.0_f32 {
        0.0_f32
    } else {
        idf * ((tf_f * (k1 + 1.0_f32)) / denom)
    }
}

/// Parsed `FSBM0002` Tiered RAM or Range metadata engine.
#[derive(Debug, Clone)]
pub struct Fsbm2Index {
    num_docs: usize,
    vocab_size: usize,
    nnz: usize,
    k1: f32,
    b: f32,
    avgdl: f32,
    lowercase: bool,
    min_token_len: usize,
    block_size: usize,
    /// `true` when loaded from `tiered_range` metadata (postings may be absent until Range GET).
    is_range_meta: bool,
    /// Absolute file base offset of `postings_doc` (for `term_byte_ranges`).
    postings_doc_file_base: u64,
    /// Absolute file base offset of `postings_tf` (for `term_byte_ranges`).
    postings_tf_file_base: u64,

    term_df: Vec<u32>,
    idf: Vec<f32>,
    dl_norm: Vec<f32>,
    k1_dl: Vec<f32>,
    doc_id_perm: Option<Vec<u32>>,
    vocab_map: CompactVocabMap,

    /// Tiered RAM / Range block tables (always populated after `from_offline_bytes` or `from_range_meta_bytes`).
    term_doc_offsets: Vec<u64>,
    term_tf_offsets: Vec<u64>,
    term_block_offsets: Vec<u32>,
    block_doc_offsets: Vec<u32>,
    block_tf_offsets: Vec<u32>,
    block_max_doc: Vec<u32>,
    block_max_score: Vec<f32>,
    block_all_tf_eq_1_bits: Vec<u8>,
    postings_doc: Vec<u8>,
    postings_tf: Vec<u8>,
    /// Block-type counts observed when transcoding offline -> Tiered RAM.
    transcode_stats: TieredBlockStats,
}

impl Fsbm2Index {
    /// Parses a complete `FSBM0002` container (`transposed_offline` OR `tiered_range`).
    ///
    /// When `wirePlane == "transposed_offline"`, transcodes directly into compact
    /// Tiered RAM (`VByte / OptPFD / min(EF128, OptPFD128)` + `OptPFD(tf-1)` +
    /// `all_tf_eq_1` + `block_max_score_f32`) in `< 5 ms` at 57.6K scale.
    ///
    /// # Errors
    /// Returns a `VpackError` on corrupt headers, bounds, alignment, or overflow tables.
    pub fn from_offline_bytes(bytes: &[u8]) -> Result<Self, VpackError> {
        Self::parse_internal(bytes, false)
    }

    /// Parses a `FSBM0002` `tiered_range` metadata header (postings sections may be omitted/unloaded).
    ///
    /// # Errors
    /// Returns a `VpackError` if `wirePlane != "tiered_range"` or metadata sections are invalid.
    pub fn from_range_meta_bytes(bytes: &[u8]) -> Result<Self, VpackError> {
        Self::parse_internal(bytes, true)
    }

    #[expect(
        clippy::too_many_lines,
        clippy::cast_possible_truncation,
        reason = "single-pass fail-closed FSBM0002 validator and fast Tiered RAM transcoder"
    )]
    fn parse_internal(bytes: &[u8], allow_missing_postings: bool) -> Result<Self, VpackError> {
        let aligned = AlignedBytes::from_slice(bytes);
        let raw = aligned.as_bytes();
        let min_prefix = FSBM_V2_MAGIC.len() + 8;
        if raw.len() < min_prefix || &raw[..8] != FSBM_V2_MAGIC {
            return Err(VpackError::invalid_format("invalid FSBM0002 magic header"));
        }
        let hdr_len = u64_to_usize(read_le_u64(raw, 8)?)?;
        let hdr_end = checked_add_len(min_prefix, hdr_len)?;
        if hdr_len == 0 || hdr_end > raw.len() {
            return Err(VpackError::bounds("FSBM0002 header truncated"));
        }

        let jv = parse_json_bytes(&raw[min_prefix..hdr_end])?;
        let obj = jv
            .as_object()
            .ok_or_else(|| VpackError::invalid_format("FSBM0002 header must be object"))?;

        let schema_ok = match obj.get("schemaVersion") {
            Some(v) if v.as_str() == Some(FSBM_V2_SCHEMA_VERSION) => true,
            Some(v) if v.as_u64() == Some(2) => true,
            _ => false,
        };
        if !schema_ok {
            return Err(VpackError::invalid_format(
                "unsupported FSBM0002 schemaVersion (expected '2' or 2)",
            ));
        }

        let num_docs = req_usize(obj, "numDocs")?;
        let vocab_size = req_usize(obj, "vocabSize")?;
        let nnz = req_usize(obj, "nnz")?;
        let k1 = req_f64(obj, "k1")? as f32;
        let b = req_f64(obj, "b")? as f32;
        let avgdl = req_f64(obj, "avgdl")? as f32;
        if !k1.is_finite()
            || k1 < 0.0_f32
            || !b.is_finite()
            || !(0.0_f32..=1.0_f32).contains(&b)
            || !avgdl.is_finite()
            || avgdl < 0.0_f32
        {
            return Err(VpackError::invalid_format("FSBM0002 invalid BM25 params"));
        }
        let lowercase = obj
            .get("lowercase")
            .and_then(JsonValue::as_bool)
            .unwrap_or(true);
        let min_token_len = obj
            .get("minTokenLen")
            .and_then(JsonValue::as_usize)
            .unwrap_or(1);
        let block_size = validate_block_size(
            obj.get("blockSize")
                .and_then(JsonValue::as_usize)
                .unwrap_or(128),
        )?;
        let wire_plane = obj
            .get("wirePlane")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| VpackError::invalid_format("FSBM0002 missing wirePlane"))?;
        if wire_plane != "transposed_offline" && wire_plane != "tiered_range" {
            return Err(VpackError::invalid_format("unsupported FSBM0002 wirePlane"));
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
                |name| name == "postings_doc" || name == "postings_tf"
            } else {
                |_| false
            },
        )?;

        let term_df_sp = req_sec(&sections, "term_df_u32")?;
        if term_df_sp.nbytes != checked_mul_len(vocab_size, 4)? {
            return Err(VpackError::bounds("FSBM0002 term_df_u32 size mismatch"));
        }
        let term_df =
            cast_aligned_slice::<u32>(raw, term_df_sp.offset, vocab_size, ALIGN_64, "term_df_u32")?
                .to_vec();
        let mut sum_df = 0u64;
        for &d in &term_df {
            if (d as usize) > num_docs {
                return Err(VpackError::invalid_format("FSBM0002 term_df > numDocs"));
            }
            sum_df += u64::from(d);
        }
        if sum_df != nnz as u64 {
            return Err(VpackError::invalid_format("FSBM0002 sum(term_df) != nnz"));
        }

        let dl_sp = req_sec(&sections, "doclen_u16")?;
        if dl_sp.nbytes != checked_mul_len(num_docs, 2)? {
            return Err(VpackError::bounds("FSBM0002 doclen_u16 size mismatch"));
        }
        let dl_u16 =
            cast_aligned_slice::<u16>(raw, dl_sp.offset, num_docs, ALIGN_64, "doclen_u16")?;
        let dl_over = if let Some(sp) = sections.get("doclen_overflow_u32") {
            if sp.nbytes % 4 != 0 {
                return Err(VpackError::bounds(
                    "FSBM0002 doclen_overflow_u32 size invalid",
                ));
            }
            Some(cast_aligned_slice::<u32>(
                raw,
                sp.offset,
                sp.nbytes / 4,
                ALIGN_64,
                "doclen_overflow_u32",
            )?)
        } else {
            None
        };
        let doclen_u32 = unpack_u16_with_overflow(dl_u16, dl_over)?;

        let doc_id_perm = if let Some(sp) = sections.get("doc_id_perm_u32") {
            if sp.nbytes != checked_mul_len(num_docs, 4)? {
                return Err(VpackError::bounds("FSBM0002 doc_id_perm_u32 size mismatch"));
            }
            let perm =
                cast_aligned_slice::<u32>(raw, sp.offset, num_docs, ALIGN_64, "doc_id_perm_u32")?;
            validate_perm(perm, num_docs)?;
            Some(perm.to_vec())
        } else {
            None
        };

        let vocab_plus_1 = checked_add_len(vocab_size, 1)?;
        let voffs_sp = req_sec(&sections, "vocab_offsets_u32")?;
        if voffs_sp.nbytes != checked_mul_len(vocab_plus_1, 4)? {
            return Err(VpackError::bounds(
                "FSBM0002 vocab_offsets_u32 size mismatch",
            ));
        }
        let vocab_offs = cast_aligned_slice::<u32>(
            raw,
            voffs_sp.offset,
            vocab_plus_1,
            ALIGN_64,
            "vocab_offsets_u32",
        )?;
        let vutf8_sp = req_sec(&sections, "vocab_utf8")?;
        let vocab_utf8 = &raw[vutf8_sp.offset..vutf8_sp.offset + vutf8_sp.nbytes];
        let vocab_map = CompactVocabMap::build(vocab_offs, vocab_utf8)?;

        // Precompute exact float32 IDF and dl_norm tables.
        let mut idf = vec![0.0_f32; vocab_size];
        for (dst, &df) in idf.iter_mut().zip(term_df.iter()) {
            *dst = compute_bm25_idf_f32(num_docs, df);
        }
        let mut dl_norm = vec![1.0_f32; num_docs];
        if avgdl > 0.0_f32 {
            let one_minus_b = 1.0_f32 - b;
            for (dst, &dl) in dl_norm.iter_mut().zip(doclen_u32.iter()) {
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "matches exact float32 dl_norm formula in bm25_wire.py"
                )]
                {
                    *dst = one_minus_b + b * ((dl as f32) / avgdl);
                }
            }
        }

        let k1_dl: Vec<f32> = dl_norm.iter().map(|&dn| k1 * dn).collect();

        if wire_plane == "transposed_offline" {
            let gap_bytes = req_usize(obj, "gapBytes")?;
            if !(1..=4).contains(&gap_bytes) {
                return Err(VpackError::invalid_format("FSBM0002 gapBytes not in 1..=4"));
            }
            let pdoc_sp = req_sec(&sections, "postings_doc")?;
            let ptf_sp = req_sec(&sections, "postings_tf")?;
            if pdoc_sp.nbytes != checked_mul_len(nnz, gap_bytes)? {
                return Err(VpackError::bounds(
                    "FSBM0002 postings_doc length != nnz * gapBytes",
                ));
            }
            if ptf_sp.nbytes != nnz {
                return Err(VpackError::bounds("FSBM0002 postings_tf length != nnz"));
            }
            let pdoc_raw = &raw[pdoc_sp.offset..pdoc_sp.offset + pdoc_sp.nbytes];
            let ptf_raw = &raw[ptf_sp.offset..ptf_sp.offset + ptf_sp.nbytes];
            let tf_over = if let Some(sp) = sections.get("tf_overflow_u32") {
                if sp.nbytes % 4 != 0 {
                    return Err(VpackError::bounds("FSBM0002 tf_overflow_u32 size invalid"));
                }
                Some(cast_aligned_slice::<u32>(
                    raw,
                    sp.offset,
                    sp.nbytes / 4,
                    ALIGN_64,
                    "tf_overflow_u32",
                )?)
            } else {
                None
            };
            let tf_ov = tf_over.unwrap_or(&[]);
            let mut tf_ov_idx = 0usize;

            // Fast zero-temp-alloc single-pass transcode to Tiered RAM!
            let total_blocks: usize = term_df
                .iter()
                .map(|&d| (d as usize).div_ceil(block_size))
                .sum();
            let mut term_doc_offsets = Vec::with_capacity(vocab_size + 1);
            let mut term_tf_offsets = Vec::with_capacity(vocab_size + 1);
            let mut term_block_offsets = Vec::with_capacity(vocab_size + 1);
            let mut block_doc_offsets = Vec::with_capacity(total_blocks);
            let mut block_tf_offsets = Vec::with_capacity(total_blocks);
            let mut block_max_doc = Vec::with_capacity(total_blocks);
            let mut block_max_score = Vec::with_capacity(total_blocks);
            let mut block_all_tf_eq_1_bits = vec![0u8; total_blocks.div_ceil(8)];
            let mut postings_doc = Vec::with_capacity(nnz + nnz / 4 + 64);
            let mut postings_tf = Vec::with_capacity(nnz / 4 + 64);
            let mut stats = TieredBlockStats::default();

            term_doc_offsets.push(0u64);
            term_tf_offsets.push(0u64);
            term_block_offsets.push(0u32);

            let k1_plus_1 = k1 + 1.0_f32;
            let p0 = &pdoc_raw[..nnz];
            let p1 = if gap_bytes >= 2 {
                &pdoc_raw[nnz..2 * nnz]
            } else {
                &[]
            };
            let p2 = if gap_bytes >= 3 {
                &pdoc_raw[2 * nnz..3 * nnz]
            } else {
                &[]
            };
            let p3 = if gap_bytes == 4 {
                &pdoc_raw[3 * nnz..]
            } else {
                &[]
            };

            let mut blk_docs = [0u32; 128];
            let mut blk_gaps = [0u32; 128];
            let mut blk_tf_m1 = [0u32; 128];
            let mut cursor = 0usize;
            for tid in 0..vocab_size {
                let df = term_df[tid] as usize;
                let term_doc_base = postings_doc.len();
                let term_tf_base = postings_tf.len();
                let blk_start = block_doc_offsets.len();
                let idf_k1p1 = idf[tid] * k1_plus_1;

                let mut prev_doc = 0u32;
                let mut base = 0u32;
                let mut s = 0usize;
                let mut bi = 0usize;
                while s < df {
                    let m = (df - s).min(block_size);
                    let gbase = cursor + s;
                    let doc_rel =
                        u32::try_from(postings_doc.len() - term_doc_base).unwrap_or(u32::MAX);
                    let tf_rel =
                        u32::try_from(postings_tf.len() - term_tf_base).unwrap_or(u32::MAX);
                    block_doc_offsets.push(doc_rel);
                    block_tf_offsets.push(tf_rel);

                    // Decode block gaps directly from transposed planes into stack arrays.
                    match gap_bytes {
                        1 => {
                            for (i, dst) in blk_gaps.iter_mut().enumerate().take(m) {
                                *dst = u32::from(p0[gbase + i]);
                            }
                        }
                        2 => {
                            for (i, dst) in blk_gaps.iter_mut().enumerate().take(m) {
                                let gpos = gbase + i;
                                *dst = u32::from(p0[gpos]) | (u32::from(p1[gpos]) << 8);
                            }
                        }
                        3 => {
                            for (i, dst) in blk_gaps.iter_mut().enumerate().take(m) {
                                let gpos = gbase + i;
                                *dst = u32::from(p0[gpos])
                                    | (u32::from(p1[gpos]) << 8)
                                    | (u32::from(p2[gpos]) << 16);
                            }
                        }
                        _ => {
                            for (i, dst) in blk_gaps.iter_mut().enumerate().take(m) {
                                let gpos = gbase + i;
                                *dst = u32::from(p0[gpos])
                                    | (u32::from(p1[gpos]) << 8)
                                    | (u32::from(p2[gpos]) << 16)
                                    | (u32::from(p3[gpos]) << 24);
                            }
                        }
                    }

                    // Reconstruct block docIDs + adjust block-local first gap in one pass (checked).
                    if s == 0 {
                        let d0 = blk_gaps[0];
                        if (d0 as usize) >= num_docs {
                            return Err(VpackError::bounds("FSBM0002 docID >= numDocs"));
                        }
                        blk_docs[0] = d0;
                        prev_doc = d0;
                    } else {
                        let d0 = prev_doc
                            .checked_add(1)
                            .and_then(|v| v.checked_add(blk_gaps[0]))
                            .ok_or_else(|| VpackError::bounds("FSBM0002 docID overflow"))?;
                        if (d0 as usize) >= num_docs {
                            return Err(VpackError::bounds("FSBM0002 docID >= numDocs"));
                        }
                        blk_docs[0] = d0;
                        blk_gaps[0] = d0 - base;
                        prev_doc = d0;
                    }
                    for i in 1..m {
                        prev_doc = prev_doc
                            .checked_add(1)
                            .and_then(|v| v.checked_add(blk_gaps[i]))
                            .ok_or_else(|| VpackError::bounds("FSBM0002 docID overflow"))?;
                        if (prev_doc as usize) >= num_docs {
                            return Err(VpackError::bounds("FSBM0002 docID >= numDocs"));
                        }
                        blk_docs[i] = prev_doc;
                    }
                    block_max_doc.push(prev_doc);
                    encode_tiered_doc_block(
                        &blk_docs[..m],
                        &blk_gaps[..m],
                        base,
                        block_size,
                        &mut postings_doc,
                        &mut stats,
                    );

                    // Decode TF bytes & check all_tf_eq_1 in one tight stack scan.
                    let tf_slice = &ptf_raw[gbase..gbase + m];
                    let mut all1 = true;
                    for (i, &tb) in tf_slice.iter().enumerate() {
                        if tb != 0 {
                            all1 = false;
                            if tb == 255 {
                                if tf_ov_idx >= tf_ov.len() {
                                    return Err(VpackError::bounds(
                                        "FSBM0002 tf_overflow_u32 shorter than escape count",
                                    ));
                                }
                                blk_tf_m1[i] = tf_ov[tf_ov_idx];
                                tf_ov_idx += 1;
                            } else {
                                blk_tf_m1[i] = u32::from(tb);
                            }
                        } else {
                            blk_tf_m1[i] = 0;
                        }
                    }

                    let bmax = if all1 {
                        set_bit_flag(&mut block_all_tf_eq_1_bits, blk_start + bi);
                        let mut min_kd = f32::INFINITY;
                        for &d in &blk_docs[..m] {
                            let kd = k1_dl.get(d as usize).copied().unwrap_or(k1);
                            if kd < min_kd {
                                min_kd = kd;
                            }
                        }
                        if min_kd.is_finite() {
                            idf_k1p1 / (1.0_f32 + min_kd)
                        } else {
                            0.0_f32
                        }
                    } else {
                        let _ = encode_tiered_tf_block_m1(&blk_tf_m1[..m], &mut postings_tf);
                        let mut min_kd_tf1 = f32::INFINITY;
                        let mut best_hi = 0.0_f32;
                        for i in 0..m {
                            let d = blk_docs[i];
                            let tf_m1 = blk_tf_m1[i];
                            let kd = k1_dl.get(d as usize).copied().unwrap_or(k1);
                            if tf_m1 == 0 {
                                if kd < min_kd_tf1 {
                                    min_kd_tf1 = kd;
                                }
                            } else {
                                #[expect(
                                    clippy::cast_precision_loss,
                                    reason = "term frequencies fit cleanly in f32 matching bm25_wire.py"
                                )]
                                let tf_f = tf_m1.wrapping_add(1) as f32;
                                let sc = (idf_k1p1 * tf_f) / (tf_f + kd);
                                if sc > best_hi {
                                    best_hi = sc;
                                }
                            }
                        }
                        if min_kd_tf1.is_finite() {
                            best_hi.max(idf_k1p1 / (1.0_f32 + min_kd_tf1))
                        } else {
                            best_hi
                        }
                    };
                    block_max_score.push(bmax);

                    s += m;
                    if s < df {
                        base = prev_doc
                            .checked_add(1)
                            .ok_or_else(|| VpackError::bounds("FSBM0002 block base overflow"))?;
                    }
                    bi += 1;
                }
                cursor += df;

                term_doc_offsets.push(postings_doc.len() as u64);
                term_tf_offsets.push(postings_tf.len() as u64);
                term_block_offsets.push(block_doc_offsets.len() as u32);
            }
            if tf_ov_idx != tf_ov.len() {
                return Err(VpackError::invalid_format(
                    "FSBM0002 tf_overflow_u32 count mismatch",
                ));
            }

            return Ok(Self {
                num_docs,
                vocab_size,
                nnz,
                k1,
                b,
                avgdl,
                lowercase,
                min_token_len,
                block_size,
                is_range_meta: false,
                postings_doc_file_base: 0,
                postings_tf_file_base: 0,
                term_df,
                idf,
                dl_norm,
                k1_dl,
                doc_id_perm,
                vocab_map,
                term_doc_offsets,
                term_tf_offsets,
                term_block_offsets,
                block_doc_offsets,
                block_tf_offsets,
                block_max_doc,
                block_max_score,
                block_all_tf_eq_1_bits,
                postings_doc,
                postings_tf,
                transcode_stats: stats,
            });
        }

        // `wirePlane == "tiered_range"`
        let doc_offs_sp = req_sec(&sections, "term_doc_offsets_u64")?;
        let tf_offs_sp = req_sec(&sections, "term_tf_offsets_u64")?;
        let blk_offs_sp = req_sec(&sections, "term_block_offsets_u32")?;
        if doc_offs_sp.nbytes != checked_mul_len(vocab_plus_1, 8)?
            || tf_offs_sp.nbytes != checked_mul_len(vocab_plus_1, 8)?
            || blk_offs_sp.nbytes != checked_mul_len(vocab_plus_1, 4)?
        {
            return Err(VpackError::bounds(
                "FSBM0002 tiered term offset lengths invalid",
            ));
        }
        let term_doc_offsets = cast_aligned_slice::<u64>(
            raw,
            doc_offs_sp.offset,
            vocab_plus_1,
            ALIGN_64,
            "term_doc_offsets_u64",
        )?
        .to_vec();
        let term_tf_offsets = cast_aligned_slice::<u64>(
            raw,
            tf_offs_sp.offset,
            vocab_plus_1,
            ALIGN_64,
            "term_tf_offsets_u64",
        )?
        .to_vec();
        let term_block_offsets = cast_aligned_slice::<u32>(
            raw,
            blk_offs_sp.offset,
            vocab_plus_1,
            ALIGN_64,
            "term_block_offsets_u32",
        )?
        .to_vec();

        if term_doc_offsets.windows(2).any(|w| w[1] < w[0])
            || term_tf_offsets.windows(2).any(|w| w[1] < w[0])
        {
            return Err(VpackError::invalid_format(
                "FSBM0002 term offsets not monotonic",
            ));
        }

        if term_block_offsets[0] != 0 {
            return Err(VpackError::invalid_format(
                "FSBM0002 term_block_offsets_u32 inconsistent with term_df",
            ));
        }
        let mut expected_blocks = 0usize;
        for (tid, &df_u32) in term_df.iter().enumerate() {
            let n_b = (df_u32 as usize).div_ceil(block_size);
            let b0 = term_block_offsets[tid] as usize;
            let b1 = term_block_offsets[tid + 1] as usize;
            if b1 < b0 || b1 - b0 != n_b {
                return Err(VpackError::invalid_format(
                    "FSBM0002 term_block_offsets_u32 inconsistent with term_df",
                ));
            }
            expected_blocks = checked_add_len(expected_blocks, n_b)?;
        }

        let bdoc_sp = req_sec(&sections, "block_doc_offsets_u32")?;
        let btf_sp = req_sec(&sections, "block_tf_offsets_u32")?;
        let bmax_doc_sp = req_sec(&sections, "block_max_doc_u32")?;
        let bmax_sc_sp = req_sec(&sections, "block_max_score_f32")?;
        let all1_sp = req_sec(&sections, "block_all_tf_eq_1_bits")?;

        let blk_u32_bytes = checked_mul_len(expected_blocks, 4)?;
        if bdoc_sp.nbytes != blk_u32_bytes
            || btf_sp.nbytes != blk_u32_bytes
            || bmax_doc_sp.nbytes != blk_u32_bytes
            || bmax_sc_sp.nbytes != blk_u32_bytes
            || all1_sp.nbytes < expected_blocks.div_ceil(8)
        {
            return Err(VpackError::bounds(
                "FSBM0002 tiered block metadata length mismatch",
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
        let block_tf_offsets = cast_aligned_slice::<u32>(
            raw,
            btf_sp.offset,
            expected_blocks,
            ALIGN_64,
            "block_tf_offsets_u32",
        )?
        .to_vec();
        let block_max_doc = cast_aligned_slice::<u32>(
            raw,
            bmax_doc_sp.offset,
            expected_blocks,
            ALIGN_64,
            "block_max_doc_u32",
        )?
        .to_vec();
        let block_max_score = cast_aligned_slice::<f32>(
            raw,
            bmax_sc_sp.offset,
            expected_blocks,
            ALIGN_64,
            "block_max_score_f32",
        )?
        .to_vec();
        if block_max_score
            .iter()
            .any(|&s| !s.is_finite() || s < 0.0_f32)
        {
            return Err(VpackError::invalid_format(
                "FSBM0002 invalid block_max_score",
            ));
        }
        let block_all_tf_eq_1_bits = raw[all1_sp.offset..all1_sp.offset + all1_sp.nbytes].to_vec();

        let pdoc_sp = sections.get("postings_doc").copied();
        let ptf_sp = sections.get("postings_tf").copied();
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
        let postings_tf_file_base = if has_external {
            obj.get("externalPostingsValOffset")
                .and_then(JsonValue::as_u64)
                .unwrap_or(0)
        } else {
            ptf_sp.map_or(0, |s| s.offset as u64)
        };

        let inline_complete = !has_external
            && pdoc_sp.is_some_and(|ds| {
                ds.offset
                    .checked_add(ds.nbytes)
                    .is_some_and(|e| e <= raw.len())
                    && (nnz == 0 || ds.nbytes > 0)
            })
            && ptf_sp.is_some_and(|ts| {
                ts.offset
                    .checked_add(ts.nbytes)
                    .is_some_and(|e| e <= raw.len())
            });

        let (postings_doc, postings_tf, is_range_meta) =
            if inline_complete && let (Some(ds), Some(ts)) = (pdoc_sp, ptf_sp) {
                if term_doc_offsets[vocab_size] > ds.nbytes as u64
                    || term_tf_offsets[vocab_size] > ts.nbytes as u64
                {
                    return Err(VpackError::bounds(
                        "FSBM0002 term offsets exceed postings length",
                    ));
                }
                (
                    raw[ds.offset..ds.offset + ds.nbytes].to_vec(),
                    raw[ts.offset..ts.offset + ts.nbytes].to_vec(),
                    false,
                )
            } else if allow_missing_postings {
                (Vec::new(), Vec::new(), true)
            } else {
                return Err(VpackError::bounds(
                    "FSBM0002 tiered_range missing postings_doc or postings_tf payload",
                ));
            };

        Ok(Self {
            num_docs,
            vocab_size,
            nnz,
            k1,
            b,
            avgdl,
            lowercase,
            min_token_len,
            block_size,
            is_range_meta,
            postings_doc_file_base,
            postings_tf_file_base,
            term_df,
            idf,
            dl_norm,
            k1_dl,
            doc_id_perm,
            vocab_map,
            term_doc_offsets,
            term_tf_offsets,
            term_block_offsets,
            block_doc_offsets,
            block_tf_offsets,
            block_max_doc,
            block_max_score,
            block_all_tf_eq_1_bits,
            postings_doc,
            postings_tf,
            transcode_stats: TieredBlockStats::default(),
        })
    }

    /// Returns total logical document count.
    #[must_use]
    pub const fn num_docs(&self) -> usize {
        self.num_docs
    }

    /// Returns vocabulary size.
    #[must_use]
    pub const fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Returns total posting count.
    #[must_use]
    pub const fn nnz(&self) -> usize {
        self.nnz
    }

    /// Returns BM25 `k1` saturation parameter.
    #[must_use]
    pub const fn k1(&self) -> f32 {
        self.k1
    }

    /// Returns BM25 `b` length-normalization parameter.
    #[must_use]
    pub const fn b(&self) -> f32 {
        self.b
    }

    /// Returns average document length `avgdl`.
    #[must_use]
    pub const fn avgdl(&self) -> f32 {
        self.avgdl
    }

    /// Returns block-type statistics collected during offline transcoding.
    #[must_use]
    pub const fn transcode_stats(&self) -> TieredBlockStats {
        self.transcode_stats
    }

    /// Returns Tiered RAM posting byte footprint (`postings_doc + postings_tf`).
    #[must_use]
    pub fn tiered_postings_bytes(&self) -> usize {
        self.postings_doc.len() + self.postings_tf.len()
    }

    /// Tokenizes a query string and resolves deduplicated `(term_id, query_tf)` pairs.
    #[must_use]
    pub fn plan_query_terms(&self, query: &str, max_terms: usize) -> Vec<(u32, f32)> {
        let toks = tokenize_lexical(query, self.lowercase, self.min_token_len);
        if toks.is_empty() {
            return Vec::new();
        }
        let mut counts: BTreeMap<u32, u32> = BTreeMap::new();
        for tok in &toks {
            if let Some(tid) = self.vocab_map.get(tok.as_bytes())
                && self.term_df[tid] > 0
                && let Ok(tid_u32) = u32::try_from(tid)
            {
                *counts.entry(tid_u32).or_insert(0) += 1;
            }
        }
        let mut pairs: Vec<(u32, f32)> = counts
            .into_iter()
            .map(|(tid, c)| {
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "query term frequency fits exactly in f32"
                )]
                (tid, c as f32)
            })
            .collect();
        if max_terms > 0 && pairs.len() > max_terms {
            // Retain highest-IDF query terms when capped.
            pairs.sort_unstable_by(|a, b| {
                let ia = self.idf[a.0 as usize] * a.1;
                let ib = self.idf[b.0 as usize] * b.1;
                ib.total_cmp(&ia).then_with(|| a.0.cmp(&b.0))
            });
            pairs.truncate(max_terms);
            pairs.sort_unstable_by_key(|p| p.0);
        }
        pairs
    }

    /// Returns exact file byte ranges `(doc_start, doc_end)` and `(tf_start, tf_end)` for `term_ids`.
    ///
    /// Writes `2 * term_ids.len()` `u64` entries into each output slice (`[start0, end0, ...]`).
    ///
    /// # Errors
    /// Returns a bounds `VpackError` if output slices are too short or a `tid >= vocab_size`.
    pub fn term_byte_ranges(
        &self,
        term_ids: &[u32],
        out_doc_starts_ends: &mut [u64],
        out_tf_starts_ends: &mut [u64],
    ) -> Result<(), VpackError> {
        let req = checked_mul_len(term_ids.len(), 2)?;
        if out_doc_starts_ends.len() < req || out_tf_starts_ends.len() < req {
            return Err(VpackError::bounds(
                "term_byte_ranges output buffers too small",
            ));
        }
        for (i, &tid_u32) in term_ids.iter().enumerate() {
            let tid = tid_u32 as usize;
            if tid >= self.vocab_size {
                return Err(VpackError::bounds("term_byte_ranges tid >= vocab_size"));
            }
            out_doc_starts_ends[i * 2] = self.postings_doc_file_base + self.term_doc_offsets[tid];
            out_doc_starts_ends[i * 2 + 1] =
                self.postings_doc_file_base + self.term_doc_offsets[tid + 1];
            out_tf_starts_ends[i * 2] = self.postings_tf_file_base + self.term_tf_offsets[tid];
            out_tf_starts_ends[i * 2 + 1] =
                self.postings_tf_file_base + self.term_tf_offsets[tid + 1];
        }
        Ok(())
    }

    /// Scores `query` in-memory using exact BM25 `MaxScore` block skipping over Tiered RAM.
    ///
    /// Matches `FSBM2Index.search(..., positive_only=False)` to exact `0.0000` parity:
    /// when fewer than `top_k` documents have positive score, fills remaining slots
    /// with the smallest unscored external docIDs at score `0.0`.
    ///
    /// # Errors
    /// Returns a `VpackError` if this instance was loaded as postings-less Range metadata
    /// or if a posting block is corrupt.
    pub fn score_query(
        &self,
        query: &str,
        top_k: usize,
        out_ids: &mut [i32],
        out_scores: &mut [f32],
    ) -> Result<usize, VpackError> {
        if self.is_range_meta {
            return Err(VpackError::invalid_argument(
                "score_query requires offline postings; use score_range_slices for Range metadata",
            ));
        }
        let k = top_k.min(out_ids.len()).min(out_scores.len());
        if k == 0 {
            return Ok(0);
        }
        if self.num_docs == 0 {
            out_ids[..k].fill(UNFILLED_SENTINEL_ID);
            out_scores[..k].fill(UNFILLED_SENTINEL_SCORE);
            return Ok(0);
        }
        let mut stack_terms = [(0u32, 0.0_f32); 32];
        if let Some(n_terms) = self.plan_query_terms_ascii_fast(query, &mut stack_terms) {
            return self.score_tiered_terms_exact(&stack_terms[..n_terms], k, out_ids, out_scores);
        }
        let q_terms = self.plan_query_terms(query, 0);
        self.score_tiered_terms_exact(&q_terms, k, out_ids, out_scores)
    }

    /// Zero-allocation fast query tokenizer for ASCII queries (`<= 32` unique terms, `<= 64` bytes/term).
    fn plan_query_terms_ascii_fast(
        &self,
        query: &str,
        out: &mut [(u32, f32); 32],
    ) -> Option<usize> {
        if !query.is_ascii() {
            return None;
        }
        let eff_min = self.min_token_len.max(1);
        let bytes = query.as_bytes();
        let mut n = 0usize;
        let mut i = 0usize;
        let mut lower_buf = [0u8; 64];
        while i < bytes.len() {
            while i < bytes.len() && !bytes[i].is_ascii_alphanumeric() {
                i += 1;
            }
            let start = i;
            while i < bytes.len() && bytes[i].is_ascii_alphanumeric() {
                i += 1;
            }
            let len = i - start;
            if len < eff_min {
                continue;
            }
            let key: &[u8] = if self.lowercase {
                if len > lower_buf.len() {
                    return None;
                }
                for (dst, &src) in lower_buf[..len].iter_mut().zip(&bytes[start..i]) {
                    *dst = src.to_ascii_lowercase();
                }
                &lower_buf[..len]
            } else {
                &bytes[start..i]
            };
            if let Some(tid) = self.vocab_map.get(key)
                && self.term_df[tid] > 0
                && let Ok(tid_u32) = u32::try_from(tid)
            {
                let mut found = false;
                for slot in &mut out[..n] {
                    if slot.0 == tid_u32 {
                        slot.1 += 1.0_f32;
                        found = true;
                        break;
                    }
                }
                if !found {
                    if n >= out.len() {
                        return None;
                    }
                    out[n] = (tid_u32, 1.0_f32);
                    n += 1;
                }
            }
        }
        Some(n)
    }

    /// Scores unframed HTTP Range posting slices for `term_ids` and `term_weights` (`query_tf`).
    ///
    /// # Errors
    /// Returns a `VpackError` on slice bounds mismatch or corrupt posting blocks.
    #[expect(
        clippy::too_many_arguments,
        reason = "matches frozen §4.3 scoreRangeSlices ABI"
    )]
    pub fn score_range_slices(
        &self,
        term_ids: &[u32],
        term_weights: &[f32],
        doc_payloads: &[u8],
        doc_offsets: &[u32],
        tf_payloads: &[u8],
        tf_offsets: &[u32],
        top_k: usize,
        out_ids: &mut [i32],
        out_scores: &mut [f32],
    ) -> Result<usize, VpackError> {
        let m = term_ids.len();
        if term_weights.len() < m || doc_offsets.len() < m + 1 || tf_offsets.len() < m + 1 {
            return Err(VpackError::bounds(
                "score_range_slices offset arrays too short",
            ));
        }
        let k = top_k.min(out_ids.len()).min(out_scores.len());
        if k == 0 {
            return Ok(0);
        }
        if self.num_docs == 0 {
            out_ids[..k].fill(UNFILLED_SENTINEL_ID);
            out_scores[..k].fill(UNFILLED_SENTINEL_SCORE);
            return Ok(0);
        }

        let mut lists: Vec<TermCursor<'_>> = Vec::with_capacity(m);
        for i in 0..m {
            let tid = term_ids[i] as usize;
            let q_mult = term_weights[i];
            if tid >= self.vocab_size || q_mult <= 0.0_f32 || !q_mult.is_finite() {
                continue;
            }
            let df = self.term_df[tid] as usize;
            if df == 0 {
                continue;
            }
            let d0 = doc_offsets[i] as usize;
            let d1 = doc_offsets[i + 1] as usize;
            let t0 = tf_offsets[i] as usize;
            let t1 = tf_offsets[i + 1] as usize;
            let d_slice = doc_payloads
                .get(d0..d1)
                .ok_or_else(|| VpackError::bounds("BM25 Range doc payload slice out of bounds"))?;
            let t_slice = tf_payloads
                .get(t0..t1)
                .ok_or_else(|| VpackError::bounds("BM25 Range tf payload slice out of bounds"))?;
            let blk0 = self.term_block_offsets[tid] as usize;
            let blk1 = self.term_block_offsets[tid + 1] as usize;
            let max_score = self.block_max_score[blk0..blk1]
                .iter()
                .copied()
                .fold(0.0_f32, f32::max)
                * q_mult;
            lists.push(TermCursor::new(
                tid,
                df,
                self.idf[tid],
                q_mult,
                max_score,
                blk0,
                blk1 - blk0,
                d_slice,
                t_slice,
                self.block_size,
            ));
        }

        self.run_maxscore_daat(&mut lists, k, out_ids, out_scores)
    }

    fn score_tiered_terms_exact(
        &self,
        q_terms: &[(u32, f32)],
        k: usize,
        out_ids: &mut [i32],
        out_scores: &mut [f32],
    ) -> Result<usize, VpackError> {
        let mut lists: Vec<TermCursor<'_>> = Vec::with_capacity(q_terms.len());
        for &(tid_u32, q_mult) in q_terms {
            let tid = tid_u32 as usize;
            if tid >= self.vocab_size || q_mult <= 0.0_f32 || !q_mult.is_finite() {
                continue;
            }
            let df = self.term_df[tid] as usize;
            if df == 0 {
                continue;
            }
            let d0 = u64_to_usize(self.term_doc_offsets[tid])?;
            let d1 = u64_to_usize(self.term_doc_offsets[tid + 1])?;
            let t0 = u64_to_usize(self.term_tf_offsets[tid])?;
            let t1 = u64_to_usize(self.term_tf_offsets[tid + 1])?;
            let d_slice = self
                .postings_doc
                .get(d0..d1)
                .ok_or_else(|| VpackError::bounds("BM25 doc slice out of bounds"))?;
            let t_slice = self
                .postings_tf
                .get(t0..t1)
                .ok_or_else(|| VpackError::bounds("BM25 tf slice out of bounds"))?;
            let blk0 = self.term_block_offsets[tid] as usize;
            let blk1 = self.term_block_offsets[tid + 1] as usize;
            let max_score = self.block_max_score[blk0..blk1]
                .iter()
                .copied()
                .fold(0.0_f32, f32::max)
                * q_mult;
            lists.push(TermCursor::new(
                tid,
                df,
                self.idf[tid],
                q_mult,
                max_score,
                blk0,
                blk1 - blk0,
                d_slice,
                t_slice,
                self.block_size,
            ));
        }
        self.run_maxscore_daat(&mut lists, k, out_ids, out_scores)
    }

    /// Exact lossless Block-Max `MaxScore` DAAT engine (`0.0000` parity vs exhaustive scoring).
    #[expect(
        clippy::too_many_lines,
        clippy::float_cmp,
        reason = "exact lossless MaxScore DAAT loop with q_mult == 1.0 fast path and zero-fill parity"
    )]
    fn run_maxscore_daat(
        &self,
        lists: &mut [TermCursor<'_>],
        k: usize,
        out_ids: &mut [i32],
        out_scores: &mut [f32],
    ) -> Result<usize, VpackError> {
        // Tiny epsilon guard against f32 addition rounding on exact upper bounds.
        const UB_EPS: f32 = 1e-5_f32;
        if lists.is_empty() {
            return Ok(fill_zero_score_docs(
                self.num_docs,
                k,
                &[],
                out_ids,
                out_scores,
            ));
        }

        // Single-term fast path: exact Block-Max skip over blocks whose upper bound < threshold!
        if lists.len() == 1 {
            let cur = &mut lists[0];
            let mut topk = MinTopK::new(k);
            let mut docs_buf = [0u32; 128];
            let mut tfs_buf = [0u32; 128];
            let idf_t = cur.idf;
            let q_mult = cur.q_mult;
            let k1 = self.k1;
            let perm = self.doc_id_perm.as_deref();

            let mut base = 0u32;
            for bi in 0..cur.n_blocks {
                let gblk = cur.blk0 + bi;
                let bmax = self.block_max_score[gblk] * q_mult;
                let max_d = self.block_max_doc[gblk];
                // Safe strict-inequality skip with f32 rounding guard: if block upper bound + eps
                // is below the heap threshold, NO doc in this block can enter top-k.
                if topk.len() == k && bmax + UB_EPS < topk.threshold() {
                    base = max_d.wrapping_add(1);
                    continue;
                }
                let start_idx = bi * self.block_size;
                let m = (cur.df - start_idx).min(self.block_size);
                let doc_off = self.block_doc_offsets[gblk] as usize;
                let tf_off = self.block_tf_offsets[gblk] as usize;
                let all1 = unpack_bit_flag(&self.block_all_tf_eq_1_bits, gblk);
                decode_tiered_doc_block_into(
                    cur.doc_bytes,
                    m,
                    base,
                    self.block_size,
                    doc_off,
                    &mut docs_buf[..m],
                )?;
                decode_tiered_tf_block_into(cur.tf_bytes, m, all1, tf_off, &mut tfs_buf[..m])?;
                for i in 0..m {
                    let int_d = docs_buf[i] as usize;
                    if int_d >= self.num_docs {
                        return Err(VpackError::bounds("BM25 decoded docID >= num_docs"));
                    }
                    let raw_sc = bm25_posting_score_f32(idf_t, tfs_buf[i], self.dl_norm[int_d], k1);
                    let sc = if q_mult == 1.0_f32 {
                        raw_sc
                    } else {
                        q_mult * raw_sc
                    };
                    let ext_d = perm.map_or_else(
                        || i32::try_from(int_d).unwrap_or(i32::MAX),
                        |p| i32::try_from(p[int_d]).unwrap_or(i32::MAX),
                    );
                    topk.push(sc, ext_d);
                }
                base = max_d.wrapping_add(1);
            }
            let got = topk.len().min(k);
            topk.finalize_into(&mut out_ids[..k], &mut out_scores[..k])?;
            if got < k {
                return Ok(complete_with_zero_docs(
                    self.num_docs,
                    k,
                    got,
                    out_ids,
                    out_scores,
                ));
            }
            return Ok(got);
        }

        // Multi-term exact MaxScore DAAT: sort terms ascending by max_score.
        lists.sort_unstable_by(|a, b| {
            a.max_score
                .total_cmp(&b.max_score)
                .then_with(|| a.tid.cmp(&b.tid))
        });

        let n_terms = lists.len();
        let mut prefix_ub = vec![0.0_f32; n_terms + 1];
        for i in 0..n_terms {
            prefix_ub[i + 1] = prefix_ub[i] + lists[i].max_score;
        }

        // Prime first block of every cursor (docIDs only; TF blocks decode lazily on hit!).
        for cur in lists.iter_mut() {
            cur.load_block(
                0,
                self.num_docs,
                &self.block_doc_offsets,
                &self.block_max_doc,
                &self.block_all_tf_eq_1_bits,
            )?;
        }

        let mut topk = MinTopK::new(k);
        let mut first_essential = 0usize;
        let k1_plus_1 = self.k1 + 1.0_f32;
        let perm = self.doc_id_perm.as_deref();

        loop {
            // Advance essential partition when heap is full.
            if topk.len() == k {
                let thr = topk.threshold();
                while first_essential < n_terms && prefix_ub[first_essential + 1] + UB_EPS < thr {
                    first_essential += 1;
                }
                if first_essential >= n_terms {
                    break;
                }
            }

            // Find minimum current internal docID across essential lists `[first_essential..n_terms)`.
            let mut pivot_doc = u32::MAX;
            for cur in &lists[first_essential..n_terms] {
                if cur.cur_doc < pivot_doc {
                    pivot_doc = cur.cur_doc;
                }
            }
            if pivot_doc == u32::MAX {
                break;
            }

            // Score all essential lists sitting on `pivot_doc` and advance them.
            let pivot_idx = pivot_doc as usize;
            if pivot_idx >= self.num_docs {
                return Err(VpackError::bounds("BM25 decoded docID >= num_docs"));
            }
            let mut acc = 0.0_f32;
            let kd = self.k1_dl[pivot_idx];
            for cur in &mut lists[first_essential..n_terms] {
                if cur.cur_doc == pivot_doc {
                    let tf = cur.cur_tf(&self.block_tf_offsets)?;
                    #[expect(
                        clippy::cast_precision_loss,
                        reason = "exact f32 BM25 scoring matching Python oracle"
                    )]
                    let raw = if tf == 1 {
                        cur.idf * (k1_plus_1 / (1.0_f32 + kd))
                    } else {
                        let tf_f = tf as f32;
                        cur.idf * ((tf_f * k1_plus_1) / (tf_f + kd))
                    };
                    acc += if cur.q_mult == 1.0_f32 {
                        raw
                    } else {
                        cur.q_mult * raw
                    };
                    cur.advance_one(
                        self.num_docs,
                        &self.block_doc_offsets,
                        &self.block_max_doc,
                        &self.block_all_tf_eq_1_bits,
                    )?;
                }
            }

            // Evaluate non-essential lists only if `acc + remaining_ub >= threshold`.
            let thr = if topk.len() == k {
                topk.threshold()
            } else {
                f32::NEG_INFINITY
            };
            let mut can_enter = acc + prefix_ub[first_essential] + UB_EPS >= thr;
            if can_enter && first_essential > 0 {
                for j in (0..first_essential).rev() {
                    if acc + prefix_ub[j + 1] + UB_EPS < thr {
                        can_enter = false;
                        break;
                    }
                    let cur = &mut lists[j];
                    cur.seek_geq(
                        pivot_doc,
                        self.num_docs,
                        &self.block_doc_offsets,
                        &self.block_max_doc,
                        &self.block_all_tf_eq_1_bits,
                    )?;
                    if cur.cur_doc == pivot_doc {
                        let tf = cur.cur_tf(&self.block_tf_offsets)?;
                        #[expect(
                            clippy::cast_precision_loss,
                            reason = "exact f32 BM25 scoring matching Python oracle"
                        )]
                        let raw = if tf == 1 {
                            cur.idf * (k1_plus_1 / (1.0_f32 + kd))
                        } else {
                            let tf_f = tf as f32;
                            cur.idf * ((tf_f * k1_plus_1) / (tf_f + kd))
                        };
                        acc += if cur.q_mult == 1.0_f32 {
                            raw
                        } else {
                            cur.q_mult * raw
                        };
                    }
                }
            }

            if can_enter {
                let ext_d = perm.map_or_else(
                    || i32::try_from(pivot_doc).unwrap_or(i32::MAX),
                    |p| i32::try_from(p[pivot_idx]).unwrap_or(i32::MAX),
                );
                topk.push(acc, ext_d);
            }
        }

        let got = topk.len().min(k);
        topk.finalize_into(&mut out_ids[..k], &mut out_scores[..k])?;
        if got < k {
            return Ok(complete_with_zero_docs(
                self.num_docs,
                k,
                got,
                out_ids,
                out_scores,
            ));
        }
        Ok(got)
    }
}

/// Block-buffered posting cursor for exact `MaxScore` DAAT evaluation.
struct TermCursor<'a> {
    tid: usize,
    df: usize,
    idf: f32,
    q_mult: f32,
    max_score: f32,
    blk0: usize,
    n_blocks: usize,
    block_size: usize,
    doc_bytes: &'a [u8],
    tf_bytes: &'a [u8],

    cur_blk: usize,
    blk_len: usize,
    pos_in_blk: usize,
    cur_all_tf_eq_1: bool,
    tf_decoded: bool,
    cur_doc: u32,
    docs_buf: [u32; 128],
    tfs_buf: [u32; 128],
}

impl<'a> TermCursor<'a> {
    #[expect(
        clippy::too_many_arguments,
        reason = "internal cursor constructor avoiding nested metadata wrapper allocation"
    )]
    fn new(
        tid: usize,
        df: usize,
        idf: f32,
        q_mult: f32,
        max_score: f32,
        blk0: usize,
        n_blocks: usize,
        doc_bytes: &'a [u8],
        tf_bytes: &'a [u8],
        block_size: usize,
    ) -> Self {
        Self {
            tid,
            df,
            idf,
            q_mult,
            max_score,
            blk0,
            n_blocks,
            block_size,
            doc_bytes,
            tf_bytes,
            cur_blk: usize::MAX,
            blk_len: 0,
            pos_in_blk: 0,
            cur_all_tf_eq_1: false,
            tf_decoded: false,
            cur_doc: u32::MAX,
            docs_buf: [0u32; 128],
            tfs_buf: [0u32; 128],
        }
    }

    fn load_block(
        &mut self,
        bi: usize,
        num_docs: usize,
        block_doc_offsets: &[u32],
        block_max_doc: &[u32],
        block_all_tf_eq_1_bits: &[u8],
    ) -> Result<(), VpackError> {
        if bi >= self.n_blocks {
            self.cur_blk = self.n_blocks;
            self.blk_len = 0;
            self.pos_in_blk = 0;
            self.cur_all_tf_eq_1 = false;
            self.tf_decoded = false;
            self.cur_doc = u32::MAX;
            return Ok(());
        }
        let gblk = self.blk0 + bi;
        let base = if bi == 0 {
            0
        } else {
            block_max_doc[gblk - 1].wrapping_add(1)
        };
        let start_idx = bi * self.block_size;
        let m = (self.df - start_idx).min(self.block_size);
        let doc_off = block_doc_offsets[gblk] as usize;
        decode_tiered_doc_block_into(
            self.doc_bytes,
            m,
            base,
            self.block_size,
            doc_off,
            &mut self.docs_buf[..m],
        )?;
        for &d in &self.docs_buf[..m] {
            if (d as usize) >= num_docs {
                return Err(VpackError::bounds("BM25 decoded docID >= num_docs"));
            }
        }
        self.cur_all_tf_eq_1 = unpack_bit_flag(block_all_tf_eq_1_bits, gblk);
        self.tf_decoded = self.cur_all_tf_eq_1;

        self.cur_blk = bi;
        self.blk_len = m;
        self.pos_in_blk = 0;
        self.cur_doc = self.docs_buf[0];
        Ok(())
    }

    #[inline]
    fn cur_tf(&mut self, block_tf_offsets: &[u32]) -> Result<u32, VpackError> {
        if self.cur_all_tf_eq_1 {
            return Ok(1);
        }
        if !self.tf_decoded {
            let tf_off = block_tf_offsets[self.blk0 + self.cur_blk] as usize;
            decode_tiered_tf_block_into(
                self.tf_bytes,
                self.blk_len,
                false,
                tf_off,
                &mut self.tfs_buf[..self.blk_len],
            )?;
            self.tf_decoded = true;
        }
        Ok(self.tfs_buf[self.pos_in_blk])
    }

    #[inline]
    fn advance_one(
        &mut self,
        num_docs: usize,
        block_doc_offsets: &[u32],
        block_max_doc: &[u32],
        block_all_tf_eq_1_bits: &[u8],
    ) -> Result<(), VpackError> {
        self.pos_in_blk += 1;
        if self.pos_in_blk < self.blk_len {
            self.cur_doc = self.docs_buf[self.pos_in_blk];
            Ok(())
        } else {
            self.load_block(
                self.cur_blk + 1,
                num_docs,
                block_doc_offsets,
                block_max_doc,
                block_all_tf_eq_1_bits,
            )
        }
    }

    fn seek_geq(
        &mut self,
        target: u32,
        num_docs: usize,
        block_doc_offsets: &[u32],
        block_max_doc: &[u32],
        block_all_tf_eq_1_bits: &[u8],
    ) -> Result<(), VpackError> {
        if self.cur_doc >= target || self.cur_blk >= self.n_blocks {
            return Ok(());
        }
        // Skip whole blocks whose max_doc < target without decoding!
        if block_max_doc[self.blk0 + self.cur_blk] < target {
            let mut lo = self.cur_blk + 1;
            let mut hi = self.n_blocks;
            while lo < hi {
                let mid = lo + ((hi - lo) >> 1);
                if block_max_doc[self.blk0 + mid] < target {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            self.load_block(
                lo,
                num_docs,
                block_doc_offsets,
                block_max_doc,
                block_all_tf_eq_1_bits,
            )?;
            if self.cur_doc >= target || self.cur_blk >= self.n_blocks {
                return Ok(());
            }
        }
        // Binary search inside the decoded block.
        let slice = &self.docs_buf[self.pos_in_blk..self.blk_len];
        let rel = slice.partition_point(|&d| d < target);
        self.pos_in_blk += rel;
        if self.pos_in_blk < self.blk_len {
            self.cur_doc = self.docs_buf[self.pos_in_blk];
        } else {
            self.load_block(
                self.cur_blk + 1,
                num_docs,
                block_doc_offsets,
                block_max_doc,
                block_all_tf_eq_1_bits,
            )?;
        }
        Ok(())
    }
}

/// Completes a partial positive Top-K result with lowest unscored external docIDs at score `0.0`.
fn complete_with_zero_docs(
    num_docs: usize,
    k: usize,
    got: usize,
    out_ids: &mut [i32],
    out_scores: &mut [f32],
) -> usize {
    let existing = &out_ids[..got].to_vec();
    let mut filled = got;
    let mut cand = 0usize;
    while filled < k && cand < num_docs {
        let cid = i32::try_from(cand).unwrap_or(i32::MAX);
        if !existing.contains(&cid) {
            out_ids[filled] = cid;
            out_scores[filled] = 0.0_f32;
            filled += 1;
        }
        cand += 1;
    }
    // Keep canonical `(-score, id)` ordering across positive + zero-score entries.
    let mut pairs: Vec<(f32, i32)> = (0..filled).map(|i| (out_scores[i], out_ids[i])).collect();
    pairs.sort_unstable_by(|a, b| {
        if is_better_hit(a.0, a.1, b.0, b.1) {
            core::cmp::Ordering::Less
        } else if is_better_hit(b.0, b.1, a.0, a.1) {
            core::cmp::Ordering::Greater
        } else {
            core::cmp::Ordering::Equal
        }
    });
    for i in 0..filled {
        out_scores[i] = pairs[i].0;
        out_ids[i] = pairs[i].1;
    }
    for i in filled..k {
        out_ids[i] = UNFILLED_SENTINEL_ID;
        out_scores[i] = UNFILLED_SENTINEL_SCORE;
    }
    filled
}

fn fill_zero_score_docs(
    num_docs: usize,
    k: usize,
    exclude: &[i32],
    out_ids: &mut [i32],
    out_scores: &mut [f32],
) -> usize {
    let mut filled = 0usize;
    let mut cand = 0usize;
    while filled < k && cand < num_docs {
        let cid = i32::try_from(cand).unwrap_or(i32::MAX);
        if !exclude.contains(&cid) {
            out_ids[filled] = cid;
            out_scores[filled] = 0.0_f32;
            filled += 1;
        }
        cand += 1;
    }
    for i in filled..k {
        out_ids[i] = UNFILLED_SENTINEL_ID;
        out_scores[i] = UNFILLED_SENTINEL_SCORE;
    }
    filled
}

fn unpack_u16_with_overflow(
    base: &[u16],
    overflow: Option<&[u32]>,
) -> Result<Vec<u32>, VpackError> {
    let mut out = Vec::with_capacity(base.len());
    let mut ov_idx = 0usize;
    let ov = overflow.unwrap_or(&[]);
    for &v in base {
        if v == 65535 {
            if ov_idx >= ov.len() {
                return Err(VpackError::bounds(
                    "FSBM0002 doclen_overflow_u32 shorter than escape count",
                ));
            }
            out.push(ov[ov_idx]);
            ov_idx += 1;
        } else {
            out.push(u32::from(v));
        }
    }
    if ov_idx != ov.len() {
        return Err(VpackError::invalid_format(
            "FSBM0002 doclen_overflow_u32 count mismatch",
        ));
    }
    Ok(out)
}

fn validate_perm(perm: &[u32], num_docs: usize) -> Result<(), VpackError> {
    let mut seen = vec![false; num_docs];
    for &p in perm {
        let idx = p as usize;
        if idx >= num_docs || seen[idx] {
            return Err(VpackError::invalid_format(
                "doc_id_perm_u32 is not a bijection over 0..num_docs",
            ));
        }
        seen[idx] = true;
    }
    Ok(())
}

fn req_usize(obj: &BTreeMap<String, JsonValue>, key: &str) -> Result<usize, VpackError> {
    obj.get(key)
        .and_then(JsonValue::as_usize)
        .ok_or_else(|| VpackError::invalid_format("FSBM0002 missing/invalid int field"))
}

fn req_f64(obj: &BTreeMap<String, JsonValue>, key: &str) -> Result<f64, VpackError> {
    obj.get(key)
        .and_then(JsonValue::as_f64)
        .filter(|v| v.is_finite())
        .ok_or_else(|| VpackError::invalid_format("FSBM0002 missing/invalid float field"))
}

fn req_sec(
    sections: &BTreeMap<String, SectionSpan>,
    name: &str,
) -> Result<SectionSpan, VpackError> {
    sections
        .get(name)
        .copied()
        .ok_or_else(|| VpackError::invalid_format("FSBM0002 missing required section"))
}
