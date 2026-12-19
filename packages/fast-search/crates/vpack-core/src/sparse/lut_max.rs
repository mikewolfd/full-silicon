//! Tier-0 `SPARSEUP-Doc` query encoder and SAFE-QE `FSLUT001` `StaticLutExpander` (`max`-only).
//!
//! Enforces ALL 5 `fs-qtsb` SAFE-QE anti-drift and Block-Max guards with zero
//! `regex` crate:
//! 1. `agg == "max"` strictly enforced (fails closed on `"sum"` or unknown values).
//! 2. Index-vocab grounding (`0 <= tid < vocab_size` and `term_df[tid] > 0`).
//! 3. `0 < maxDfRatio <= 0.05` Block-Max DF-ratio cap.
//! 4. `0 <= maxExpTerms <= 8` expansion breadth cap without evicting original terms.
//! 5. `0.60 <= wOrig <= 1.0` original-query weight floor + exact identifier pass-through DFA.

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
use crate::sparse::tokenizer_bpe::ImplicitMergeBpe;

/// Eight-byte magic header for `FSLUT001` containers.
pub const FSLUT_V1_MAGIC: &[u8; 8] = b"FSLUT001";

/// Required `schemaVersion` for `FSLUT001`.
pub const FSLUT_V1_SCHEMA_VERSION: &str = "1";

/// SAFE-QE maximum permitted expansion DF ratio (`5%`).
pub const SAFE_QE_MAX_DF_RATIO: f64 = 0.05;

/// SAFE-QE maximum permitted expansion term breadth (`8`).
pub const SAFE_QE_MAX_EXP_TERMS: usize = 8;

/// SAFE-QE minimum permitted original-query weight mass floor (`0.60`).
pub const SAFE_QE_MIN_W_ORIG: f64 = 0.60;

/// Sorted default English stopwords matching `fast_search.sparse_v2.DEFAULT_ENGLISH_STOPWORDS`.
const DEFAULT_STOPWORDS: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by", "can", "could", "did",
    "do", "does", "doing", "for", "from", "had", "has", "have", "having", "he", "her", "here",
    "hers", "him", "his", "how", "i", "if", "in", "into", "is", "it", "its", "just", "me", "more",
    "most", "my", "no", "not", "of", "on", "or", "our", "out", "over", "own", "s", "same", "she",
    "should", "so", "some", "such", "t", "than", "that", "the", "their", "them", "then", "there",
    "these", "they", "this", "those", "through", "to", "too", "under", "up", "very", "was", "we",
    "were", "what", "when", "where", "which", "while", "who", "whom", "why", "will", "with",
    "would", "you", "your",
];

/// Zero-regex SAFE-QE exact numeric/code/ID pass-through sentinel (`fs-qtsb`).
///
/// Mirrors all 8 branches of `fast_search.sparse_v2.is_exact_identifier_query`,
/// including parenthesized codes (`401(k)`, `501(c)(3)`), UUIDs, hex literals,
/// hyphenated IDs (`RFC-9110`, `FS-U9VA`, `IRA-2026`), `snake_case`, and `foo::bar`.
#[must_use]
pub fn is_exact_identifier_query(query: &str) -> bool {
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return true;
    }
    let mut compact_buf = String::new();
    for raw in trimmed.split_whitespace() {
        let tok = strip_outer_punct(raw);
        if tok.is_empty() {
            continue;
        }
        if is_code_id_token(tok) {
            continue;
        }
        compact_buf.clear();
        for ch in raw.chars() {
            if ch != '(' && ch != ')' {
                compact_buf.push(ch);
            }
        }
        let compact = strip_outer_brackets(&compact_buf);
        if is_code_id_token(compact) {
            continue;
        }
        return false;
    }
    true
}

fn strip_outer_punct(s: &str) -> &str {
    s.trim_matches(|c: char| {
        matches!(
            c,
            '(' | ')' | '[' | ']' | '{' | '}' | '.' | ',' | ';' | '?' | '!' | '"' | '\''
        )
    })
}

fn strip_outer_brackets(s: &str) -> &str {
    s.trim_matches(|c: char| {
        matches!(
            c,
            '[' | ']' | '{' | '}' | '.' | ',' | ';' | '?' | '!' | '"' | '\''
        )
    })
}

#[inline]
fn is_word_ascii(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

#[expect(
    clippy::too_many_lines,
    reason = "8-branch zero-regex identifier recognizer matching sparse_v2._CODE_ID_TOKEN_RE"
)]
fn is_code_id_token(tok: &str) -> bool {
    let b = tok.as_bytes();
    if b.is_empty() {
        return false;
    }

    // 1. `[+-]?\d[\d.,:/_-]*$` (pure numbers, dates, SSNs, versions, ratios)
    {
        let mut p = 0usize;
        if b[0] == b'+' || b[0] == b'-' {
            p = 1;
        }
        if p < b.len()
            && b[p].is_ascii_digit()
            && b[p + 1..].iter().all(|&c| {
                c.is_ascii_digit() || matches!(c, b'.' | b',' | b':' | b'/' | b'_' | b'-')
            })
        {
            return true;
        }
    }

    // 2. `0[xX][0-9a-fA-F]+$` (hex literals)
    if b.len() >= 3
        && b[0] == b'0'
        && (b[1] == b'x' || b[1] == b'X')
        && b[2..].iter().all(u8::is_ascii_hexdigit)
    {
        return true;
    }

    // 3. UUID: 8-4-4-4-12 hex
    if b.len() == 36
        && b[8] == b'-'
        && b[13] == b'-'
        && b[18] == b'-'
        && b[23] == b'-'
        && b.iter()
            .enumerate()
            .all(|(i, &c)| matches!(i, 8 | 13 | 18 | 23) || c.is_ascii_hexdigit())
    {
        return true;
    }

    // 4. `[A-Za-z]{1,6}[-_:]\d[\w.-]*$` (RFC-9110, FS-1234, ISO-8601, K-1)
    {
        let mut p = 0usize;
        while p < b.len() && p < 6 && b[p].is_ascii_alphabetic() {
            p += 1;
        }
        if (1..=6).contains(&p)
            && p + 2 <= b.len()
            && matches!(b[p], b'-' | b'_' | b':')
            && b[p + 1].is_ascii_digit()
            && b[p + 2..]
                .iter()
                .all(|&c| is_word_ascii(c) || c == b'.' || c == b'-')
        {
            return true;
        }
    }

    // 5. `\d+[A-Za-z]+(?:[-_]\w+)*$` (401k, 1099-MISC, 529b)
    {
        let mut p = 0usize;
        while p < b.len() && b[p].is_ascii_digit() {
            p += 1;
        }
        if p > 0 {
            let alpha_start = p;
            while p < b.len() && b[p].is_ascii_alphabetic() {
                p += 1;
            }
            if p > alpha_start {
                let mut ok = true;
                while p < b.len() {
                    if !matches!(b[p], b'-' | b'_') {
                        ok = false;
                        break;
                    }
                    p += 1;
                    let seg_start = p;
                    while p < b.len() && is_word_ascii(b[p]) {
                        p += 1;
                    }
                    if p == seg_start {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    return true;
                }
            }
        }
    }

    // 6. `[A-Za-z0-9]+(?:_[A-Za-z0-9]+)+$` (snake_case)
    if b.contains(&b'_') && !b.starts_with(b"_") && !b.ends_with(b"_") {
        let mut ok = true;
        let mut seg_len = 0usize;
        for &c in b {
            if c == b'_' {
                if seg_len == 0 {
                    ok = false;
                    break;
                }
                seg_len = 0;
            } else if c.is_ascii_alphanumeric() {
                seg_len += 1;
            } else {
                ok = false;
                break;
            }
        }
        if ok && seg_len > 0 {
            return true;
        }
    }

    // 7. `[A-Za-z0-9_]+(?:::[A-Za-z0-9_]+)+$` (C++/Rust qualified symbols)
    if tok.contains("::") {
        let mut parts = tok.split("::");
        let mut count = 0usize;
        let mut ok = true;
        for part in &mut parts {
            count += 1;
            if part.is_empty() || !part.as_bytes().iter().all(|&c| is_word_ascii(c)) {
                ok = false;
                break;
            }
        }
        if ok && count >= 2 {
            return true;
        }
    }

    // 8. `[A-Z]{2,5}-[A-Z0-9]{2,8}$` (FS-U9VA, IRA-2026)
    if let Some(dash) = b.iter().position(|&c| c == b'-') {
        let left = &b[..dash];
        let right = &b[dash + 1..];
        if (2..=5).contains(&left.len())
            && (2..=8).contains(&right.len())
            && left.iter().all(u8::is_ascii_uppercase)
            && right
                .iter()
                .all(|&c| c.is_ascii_uppercase() || c.is_ascii_digit())
        {
            return true;
        }
    }

    false
}

/// Inference-free Tier-0 `SPARSEUP-Doc` query encoder (`0 MB` neural weights).
#[derive(Debug, Clone)]
pub struct SparseUpDocEncoder {
    vocab_size: usize,
    term_mean_dw_u8: Option<Vec<u8>>,
    mean_dw_scale: f32,
    term_df: Option<Vec<u32>>,
    num_docs: usize,
    stop_mask: Vec<bool>,
}

impl SparseUpDocEncoder {
    /// Initializes a `SPARSEUP-Doc` encoder from corpus `mean_dw_u8`, scale, and `term_df`.
    ///
    /// # Errors
    /// Returns a bounds `VpackError` if `mean_dw_u8` or `term_df` length disagrees with `bpe.vocab_size()`.
    pub fn new(
        bpe: &ImplicitMergeBpe,
        mean_dw_u8: Option<&[u8]>,
        mean_dw_scale: f32,
        term_df: Option<&[u32]>,
        num_docs: usize,
    ) -> Result<Self, VpackError> {
        let vocab_size = bpe.vocab_size();
        if let Some(arr) = mean_dw_u8
            && arr.len() != vocab_size
        {
            return Err(VpackError::bounds("term_mean_dw_u8 len != vocab_size"));
        }
        if let Some(df) = term_df
            && df.len() != vocab_size
        {
            return Err(VpackError::bounds("term_df len != vocab_size"));
        }

        let mut stop_mask = vec![false; vocab_size];
        for (tid, slot) in stop_mask.iter_mut().enumerate() {
            let raw = bpe.decode_token_bytes(u32::try_from(tid).unwrap_or(u32::MAX));
            *slot = is_stop_or_punct_bytes(raw);
        }

        Ok(Self {
            vocab_size,
            term_mean_dw_u8: mean_dw_u8.map(<[u8]>::to_vec),
            mean_dw_scale,
            term_df: term_df.map(<[u32]>::to_vec),
            num_docs,
            stop_mask,
        })
    }

    /// Encodes a query into canonical sorted `(term_id, weight)` pairs.
    #[must_use]
    pub fn encode_query(
        &self,
        bpe: &ImplicitMergeBpe,
        query: &str,
        max_terms: usize,
    ) -> Vec<(u32, f32)> {
        let trimmed = query.trim();
        if trimmed.is_empty() {
            return Vec::new();
        }
        let folded = bpe.encode_query_terms(trimmed, true, None);
        if folded.is_empty() {
            return Vec::new();
        }

        let mut kept: BTreeMap<u32, f32> = BTreeMap::new();
        let mut fallback: BTreeMap<u32, f32> = BTreeMap::new();

        for tid in folded {
            let idx = tid as usize;
            if idx >= self.vocab_size {
                continue;
            }
            if let Some(ref df) = self.term_df
                && df[idx] == 0
            {
                continue;
            }
            let mut w = self.weight_for(idx);
            if !w.is_finite() || w <= 0.0_f32 {
                w = 1.0_f32;
            }
            fallback
                .entry(tid)
                .and_modify(|e| {
                    if w > *e {
                        *e = w;
                    }
                })
                .or_insert(w);
            if self.stop_mask[idx] {
                continue;
            }
            kept.entry(tid)
                .and_modify(|e| {
                    if w > *e {
                        *e = w;
                    }
                })
                .or_insert(w);
        }

        let chosen = if kept.is_empty() { fallback } else { kept };
        canonicalize_pairs(chosen, max_terms)
    }

    /// Returns total corpus document count configured for this encoder.
    #[must_use]
    pub const fn num_docs(&self) -> usize {
        self.num_docs
    }

    #[inline]
    fn weight_for(&self, idx: usize) -> f32 {
        match &self.term_mean_dw_u8 {
            None => 1.0_f32,
            Some(arr) => {
                let q = arr[idx];
                if q == 0 {
                    0.0_f32
                } else {
                    f32::from(q) * self.mean_dw_scale
                }
            }
        }
    }
}

/// Fail-closed SAFE-QE `FSLUT001` static `LUT-max` query expander (`max`-only).
#[derive(Debug, Clone)]
pub struct StaticLutExpander {
    vocab_size: usize,
    num_docs: usize,
    weight_scale: f64,
    max_df_ratio: f64,
    max_exp_terms: usize,
    w_orig: f64,
    term_df: Vec<u32>,
    lut_offsets: Vec<u32>,
    lut_tids: Vec<u32>,
    lut_weights_u8: Vec<u8>,
}

impl StaticLutExpander {
    /// Parses a standalone 64-byte-aligned `FSLUT001` binary container.
    ///
    /// Fails closed if `agg != "max"`, `maxDfRatio` is outside `(0, 0.05]`,
    /// `maxExpTerms > 8`, or `wOrig` is outside `[0.60, 1.0]`.
    ///
    /// # Errors
    /// Parses and validates a standalone `FSLUT001` or wrapped `.fsq1` (`tier0_lut_max`) buffer.
    ///
    /// # Errors
    /// Returns a `VpackError` on any schema, SAFE-QE guard, or bounds violation.
    #[expect(
        clippy::too_many_lines,
        reason = "single-pass fail-closed FSLUT001/FSQ00001 container and SAFE-QE guard validator"
    )]
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, VpackError> {
        let aligned = AlignedBytes::from_slice(bytes);
        let raw = aligned.as_bytes();
        let min_prefix = FSLUT_V1_MAGIC.len() + 8;
        if raw.len() < min_prefix {
            return Err(VpackError::invalid_format("FSLUT001 buffer truncated"));
        }
        let is_fsq1_wrapper = &raw[..8] == b"FSQ00001";
        if &raw[..8] != FSLUT_V1_MAGIC && !is_fsq1_wrapper {
            return Err(VpackError::invalid_format("invalid FSLUT001 magic header"));
        }
        let hdr_len = u64_to_usize(read_le_u64(raw, 8)?)?;
        let hdr_end = checked_add_len(min_prefix, hdr_len)?;
        if hdr_len == 0 || hdr_end > raw.len() {
            return Err(VpackError::bounds("FSLUT001 header truncated"));
        }

        let jv = parse_json_bytes(&raw[min_prefix..hdr_end])?;
        let root_obj = jv
            .as_object()
            .ok_or_else(|| VpackError::invalid_format("FSLUT001 header must be object"))?;

        let schema_ok = match root_obj.get("schemaVersion") {
            Some(v) if v.as_str() == Some(FSLUT_V1_SCHEMA_VERSION) => true,
            Some(v) if v.as_u64() == Some(1) => true,
            _ => false,
        };
        if !schema_ok {
            return Err(VpackError::invalid_format(
                "unsupported FSLUT001 schemaVersion (expected '1' or 1)",
            ));
        }

        let obj = if is_fsq1_wrapper {
            root_obj
                .get("lutMax")
                .and_then(JsonValue::as_object)
                .ok_or_else(|| {
                    VpackError::invalid_format("FSQ00001 wrapper missing 'lutMax' object")
                })?
        } else {
            root_obj
        };

        // Guard 0: `agg == "max"` ONLY!
        let agg = obj.get("agg").and_then(JsonValue::as_str).unwrap_or("");
        if agg != "max" {
            return Err(VpackError::invalid_format(
                "SAFE-QE guard violation: FSLUT001 requires agg='max'",
            ));
        }

        let vocab_size = req_usize(obj, "vocabSize")?;
        let num_docs = req_usize(obj, "numDocs")?;
        let tid_bytes = obj
            .get("tidBytes")
            .and_then(JsonValue::as_usize)
            .unwrap_or(2);
        if tid_bytes != 2 && tid_bytes != 4 {
            return Err(VpackError::invalid_format("unsupported FSLUT001 tidBytes"));
        }

        let weight_scale = req_f64(obj, "weightScale")?;
        if weight_scale < 0.0 {
            return Err(VpackError::invalid_format(
                "FSLUT001 weightScale must be >= 0",
            ));
        }

        let max_df_ratio = obj
            .get("maxDfRatio")
            .and_then(JsonValue::as_f64)
            .unwrap_or(SAFE_QE_MAX_DF_RATIO);
        if !max_df_ratio.is_finite() || max_df_ratio <= 0.0 || max_df_ratio > SAFE_QE_MAX_DF_RATIO {
            return Err(VpackError::invalid_format(
                "SAFE-QE guard violation: maxDfRatio outside (0, 0.05]",
            ));
        }

        let max_exp_terms = obj
            .get("maxExpTerms")
            .and_then(JsonValue::as_usize)
            .unwrap_or(SAFE_QE_MAX_EXP_TERMS);
        if max_exp_terms > SAFE_QE_MAX_EXP_TERMS {
            return Err(VpackError::invalid_format(
                "SAFE-QE guard violation: maxExpTerms > 8",
            ));
        }

        let w_orig = obj.get("wOrig").and_then(JsonValue::as_f64).unwrap_or(0.70);
        if !w_orig.is_finite() || !(SAFE_QE_MIN_W_ORIG..=1.0).contains(&w_orig) {
            return Err(VpackError::invalid_format(
                "SAFE-QE guard violation: wOrig outside [0.60, 1.0]",
            ));
        }

        let sections = parse_sections_json(root_obj, hdr_end, raw.len(), |_| false)?;

        let df_sp = sections
            .get("term_df_u32")
            .or_else(|| sections.get("lut_term_df_u32"))
            .copied()
            .ok_or_else(|| VpackError::invalid_format("FSLUT001 missing term_df_u32 section"))?;
        let off_sp = req_sec(&sections, "lut_offsets_u32")?;
        let tid_sp = req_sec(&sections, "lut_tids")?;
        let wt_sp = req_sec(&sections, "lut_weights_u8")?;

        let vocab_plus_1 = checked_add_len(vocab_size, 1)?;
        if df_sp.nbytes != checked_mul_len(vocab_size, 4)?
            || off_sp.nbytes != checked_mul_len(vocab_plus_1, 4)?
        {
            return Err(VpackError::bounds(
                "FSLUT001 term_df or lut_offsets length mismatch",
            ));
        }
        let term_df =
            cast_aligned_slice::<u32>(raw, df_sp.offset, vocab_size, ALIGN_64, "term_df_u32")?
                .to_vec();
        let lut_offsets = cast_aligned_slice::<u32>(
            raw,
            off_sp.offset,
            vocab_plus_1,
            ALIGN_64,
            "lut_offsets_u32",
        )?
        .to_vec();

        if lut_offsets[0] != 0 || lut_offsets.windows(2).any(|w| w[1] < w[0]) {
            return Err(VpackError::invalid_format(
                "FSLUT001 lut_offsets_u32 not monotonic",
            ));
        }
        let n_ent = lut_offsets[vocab_size] as usize;
        if tid_sp.nbytes != checked_mul_len(n_ent, tid_bytes)? || wt_sp.nbytes != n_ent {
            return Err(VpackError::bounds(
                "FSLUT001 payload size disagrees with lut_offsets[-1]",
            ));
        }

        let lut_tids: Vec<u32> = if tid_bytes == 2 {
            cast_aligned_slice::<u16>(raw, tid_sp.offset, n_ent, ALIGN_64, "lut_tids")?
                .iter()
                .map(|&v| u32::from(v))
                .collect()
        } else {
            cast_aligned_slice::<u32>(raw, tid_sp.offset, n_ent, ALIGN_64, "lut_tids")?.to_vec()
        };
        for &tid in &lut_tids {
            if (tid as usize) >= vocab_size {
                return Err(VpackError::bounds("FSLUT001 lut_tids entry >= vocabSize"));
            }
        }
        let lut_weights_u8 = raw[wt_sp.offset..wt_sp.offset + wt_sp.nbytes].to_vec();

        Ok(Self {
            vocab_size,
            num_docs,
            weight_scale,
            max_df_ratio,
            max_exp_terms,
            w_orig,
            term_df,
            lut_offsets,
            lut_tids,
            lut_weights_u8,
        })
    }

    /// Expands `base_terms` with `LUT-max` subject to ALL 5 `fs-qtsb` SAFE-QE guards.
    ///
    /// Returns canonical sorted `(term_id, weight)` pairs without ever evicting original terms.
    #[must_use]
    #[expect(
        clippy::cast_precision_loss,
        reason = "num_docs fits cleanly in f64 for SAFE-QE DF ratio guard"
    )]
    pub fn expand(
        &self,
        query: &str,
        base_terms: &[(u32, f32)],
        max_terms: usize,
    ) -> Vec<(u32, f32)> {
        let mut orig_map: BTreeMap<u32, f64> = BTreeMap::new();
        for &(tid, w) in base_terms {
            if (tid as usize) < self.vocab_size && w.is_finite() && w > 0.0_f32 {
                let wf = f64::from(w);
                orig_map
                    .entry(tid)
                    .and_modify(|e| {
                        if wf > *e {
                            *e = wf;
                        }
                    })
                    .or_insert(wf);
            }
        }
        if orig_map.is_empty() || query.trim().is_empty() {
            return canonicalize_f64_pairs(orig_map);
        }
        // Guard 5: exact identifier pass-through.
        if is_exact_identifier_query(query) || self.max_exp_terms == 0 || self.w_orig >= 1.0 {
            return canonicalize_f64_pairs(orig_map);
        }

        let exp_cap = if max_terms == 0 {
            self.max_exp_terms
        } else {
            self.max_exp_terms
                .min(max_terms.saturating_sub(orig_map.len()))
        };
        if exp_cap == 0 {
            return canonicalize_f64_pairs(orig_map);
        }
        let max_df_abs = self.max_df_ratio * (self.num_docs as f64);

        // `max` aggregation ONLY across query tokens!
        let mut exp_pool: BTreeMap<u32, f64> = BTreeMap::new();
        for (&src_tid, &src_w) in &orig_map {
            let s0 = self.lut_offsets[src_tid as usize] as usize;
            let s1 = self.lut_offsets[src_tid as usize + 1] as usize;
            let src_scale = src_w.min(1.0_f64);
            for pos in s0..s1 {
                let exp_tid = self.lut_tids[pos];
                if (exp_tid as usize) >= self.vocab_size || orig_map.contains_key(&exp_tid) {
                    continue;
                }
                let df = self.term_df[exp_tid as usize];
                if df == 0 || f64::from(df) > max_df_abs {
                    continue;
                }
                let ew = f64::from(self.lut_weights_u8[pos]) * self.weight_scale * src_scale;
                if ew <= 0.0 {
                    continue;
                }
                exp_pool
                    .entry(exp_tid)
                    .and_modify(|e| {
                        if ew > *e {
                            *e = ew;
                        }
                    })
                    .or_insert(ew);
            }
        }

        if exp_pool.is_empty() {
            return canonicalize_f64_pairs(orig_map);
        }

        // Guard 3: Breadth cap `max_exp_terms <= 8` without evicting original terms.
        let mut top_exp: Vec<(u32, f64)> = exp_pool.into_iter().collect();
        top_exp.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        top_exp.truncate(exp_cap);

        // Guard 4: Original-query weight floor `orig_mass / (orig_mass + exp_mass) >= w_orig`.
        let orig_mass: f64 = orig_map.values().sum();
        let exp_mass: f64 = top_exp.iter().map(|&(_, w)| w).sum();
        let max_exp_mass = orig_mass * ((1.0 - self.w_orig) / self.w_orig);
        let scale_exp = if exp_mass > max_exp_mass && exp_mass > 0.0 {
            max_exp_mass / exp_mass
        } else {
            1.0
        };

        let mut merged = orig_map;
        for (tid, ew) in top_exp {
            let wf = ew * scale_exp;
            if wf > 0.0 {
                merged.insert(tid, wf);
            }
        }
        canonicalize_f64_pairs(merged)
    }
}

fn is_stop_or_punct_bytes(raw: &[u8]) -> bool {
    if raw.is_empty() {
        return true;
    }
    let Ok(s) = core::str::from_utf8(raw) else {
        return true;
    };
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return true;
    }
    let lower = trimmed.to_lowercase();
    if DEFAULT_STOPWORDS.binary_search(&lower.as_str()).is_ok() {
        return true;
    }
    !lower.chars().any(char::is_alphanumeric)
}

fn canonicalize_pairs(map: BTreeMap<u32, f32>, max_terms: usize) -> Vec<(u32, f32)> {
    let mut items: Vec<(u32, f32)> = map.into_iter().collect();
    if max_terms > 0 && items.len() > max_terms {
        items.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        items.truncate(max_terms);
    }
    items.sort_unstable_by_key(|p| p.0);
    items
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "final sparse weights are rounded from f64 to f32"
)]
fn canonicalize_f64_pairs(map: BTreeMap<u32, f64>) -> Vec<(u32, f32)> {
    // `BTreeMap` already iterates in ascending `term_id` order and never evicts entries.
    map.into_iter().map(|(tid, w)| (tid, w as f32)).collect()
}

fn req_usize(obj: &BTreeMap<String, JsonValue>, key: &str) -> Result<usize, VpackError> {
    obj.get(key)
        .and_then(JsonValue::as_usize)
        .ok_or_else(|| VpackError::invalid_format("FSLUT001 missing/invalid int field"))
}

fn req_f64(obj: &BTreeMap<String, JsonValue>, key: &str) -> Result<f64, VpackError> {
    obj.get(key)
        .and_then(JsonValue::as_f64)
        .filter(|v| v.is_finite())
        .ok_or_else(|| VpackError::invalid_format("FSLUT001 missing/invalid float field"))
}

fn req_sec(
    sections: &BTreeMap<String, SectionSpan>,
    name: &str,
) -> Result<SectionSpan, VpackError> {
    sections
        .get(name)
        .copied()
        .ok_or_else(|| VpackError::invalid_format("FSLUT001 missing section"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_expander(vocab_size: usize) -> StaticLutExpander {
        let term_df = vec![5u32; vocab_size];
        let mut lut_offsets = vec![0u32; vocab_size + 1];
        let mut lut_tids = Vec::new();
        let mut lut_weights_u8 = Vec::new();
        // Source term 0 expands to high-weight candidate terms 90, 91, 92.
        for (tid, w) in [(90u32, 255u8), (91u32, 200u8), (92u32, 150u8)] {
            lut_tids.push(tid);
            lut_weights_u8.push(w);
        }
        for slot in &mut lut_offsets[1..] {
            *slot = 3;
        }
        StaticLutExpander {
            vocab_size,
            num_docs: 1000,
            weight_scale: 0.02,
            max_df_ratio: SAFE_QE_MAX_DF_RATIO,
            max_exp_terms: SAFE_QE_MAX_EXP_TERMS,
            w_orig: 0.70,
            term_df,
            lut_offsets,
            lut_tids,
            lut_weights_u8,
        }
    }

    #[test]
    fn expand_never_evicts_original_terms_when_exceeding_max_terms() {
        let lut = sample_expander(128);
        // 80 uniform-weight original terms (reproduces >64-term NanoArguAna eviction bug).
        let base: Vec<(u32, f32)> = (0u32..80).map(|t| (t, 1.0_f32)).collect();

        // Prose query with max_terms=64 must preserve all 80 original (tid, weight) pairs verbatim.
        let out_prose = lut.expand("long argumentation query about policy", &base, 64);
        assert_eq!(out_prose, base);

        // Long exact-ID query with max_terms=64 must also preserve all 80 pairs verbatim.
        let out_id = lut.expand("RFC-1000 RFC-1001 RFC-1002", &base, 64);
        assert_eq!(out_id, base);

        // Unbounded max_terms=0 preserves all 80 originals and adds all 3 valid expansions.
        let out_unbounded = lut.expand("long argumentation query about policy", &base, 0);
        assert_eq!(out_unbounded.len(), 83);
        assert_eq!(&out_unbounded[..80], base.as_slice());
        assert_eq!(out_unbounded[80].0, 90);
        assert_eq!(out_unbounded[81].0, 91);
        assert_eq!(out_unbounded[82].0, 92);

        // Tight max_terms with low-weight originals preserves all originals and fills remaining budget
        // with top-weighted expansions only.
        let low_orig = vec![(0u32, 0.05_f32), (1u32, 0.02_f32), (2u32, 0.01_f32)];
        let out_tight = lut.expand("bond yield", &low_orig, 4);
        assert_eq!(out_tight.len(), 4);
        assert_eq!(&out_tight[..3], low_orig.as_slice());
        assert_eq!(out_tight[3].0, 90);

        // max_terms smaller than len(low_orig) still preserves all original terms verbatim.
        let out_smaller = lut.expand("bond yield", &low_orig, 2);
        assert_eq!(out_smaller, low_orig);
    }
}
