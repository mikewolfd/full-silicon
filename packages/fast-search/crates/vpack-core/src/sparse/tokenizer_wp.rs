//! Zero-regex `#![no_std]` compact binary `WordPiece` tokenizer (`FSWP0001` & `.fsq1` embedded).
//!
//! Matches BERT/BGE `BasicTokenizer` + greedy longest-match-first `WordPiece`
//! (`##` continuing subwords, lowercase, accent stripping, punctuation & CJK
//! splitting, `maxInputCharsPerWord`, `[CLS]`/`[SEP]`/`[UNK]`, and optional
//! `queryPrefix`).

// Rust guideline compliant 2026-02-21

use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;

use crate::error::VpackError;
use crate::format::view::{
    ALIGN_64, AlignedBytes, cast_aligned_slice, checked_add_len, checked_mul_len,
    parse_sections_json, read_le_u64, u64_to_usize,
};
use crate::json::{JsonValue, parse_json_bytes};

/// Eight-byte magic header for standalone `FSWP0001` `WordPiece` containers.
pub const FSWP_V1_MAGIC: &[u8; 8] = b"FSWP0001";

/// Required `schemaVersion` for `FSWP0001`.
pub const FSWP_V1_SCHEMA_VERSION: &str = "1";

/// Configuration parameters for `WordPiece` tokenization.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WordPieceConfig {
    /// Lowercase input tokens before matching (default `true` for BGE uncased).
    pub do_lower_case: bool,
    /// Strip Latin-1 diacritics and Unicode combining marks (default `true` when lowercasing).
    pub strip_accents: bool,
    /// Subword continuation prefix (default `"##"`).
    pub continuing_subword_prefix: String,
    /// Maximum characters per basic word before emitting `unk_token_id` (default `100`).
    pub max_input_chars_per_word: usize,
    /// `[CLS]` token ID (default `101`).
    pub cls_token_id: u32,
    /// `[SEP]` token ID (default `102`).
    pub sep_token_id: u32,
    /// `[PAD]` token ID (default `0`).
    pub pad_token_id: u32,
    /// `[UNK]` token ID (default `100`).
    pub unk_token_id: u32,
    /// Maximum output sequence length (`0` = unbounded).
    pub max_seq_len: usize,
    /// Whether `encode_query` wraps output with `[CLS] ... [SEP]`.
    pub add_special_tokens: bool,
    /// Optional query prefix prepended before tokenizing.
    pub query_prefix: String,
}

impl Default for WordPieceConfig {
    fn default() -> Self {
        Self {
            do_lower_case: true,
            strip_accents: true,
            continuing_subword_prefix: "##".to_string(),
            max_input_chars_per_word: 100,
            cls_token_id: 101,
            sep_token_id: 102,
            pad_token_id: 0,
            unk_token_id: 100,
            max_seq_len: 512,
            add_special_tokens: true,
            query_prefix: String::new(),
        }
    }
}

/// Compact zero-regex `#![no_std]` `WordPiece` tokenizer (`FSWP0001` or `.fsq1` embedded).
#[derive(Debug, Clone)]
pub struct WordPieceTokenizer {
    cfg: WordPieceConfig,
    vocab_size: usize,
    vocab_utf8: Vec<u8>,
    vocab_offsets: Vec<u32>,
    slots: Vec<u32>,
    mask: usize,
}

impl WordPieceTokenizer {
    /// Builds a `WordPieceTokenizer` directly from flat `vocab_offsets_u32` and `vocab_utf8` slices.
    ///
    /// Used both by standalone `FSWP0001` containers and embedded `.fsq1` sections.
    ///
    /// # Errors
    /// Returns a `VpackError` if `vocab_offsets` is empty, non-monotonic, or out of bounds.
    pub fn from_raw_vocab(
        vocab_offsets: &[u32],
        vocab_utf8: &[u8],
        cfg: WordPieceConfig,
    ) -> Result<Self, VpackError> {
        if vocab_offsets.is_empty() {
            return Err(VpackError::invalid_format(
                "WordPiece vocab_offsets_u32 must have length >= 1",
            ));
        }
        let vocab_size = vocab_offsets.len() - 1;
        if vocab_offsets[0] != 0 || (vocab_offsets[vocab_size] as usize) > vocab_utf8.len() {
            return Err(VpackError::bounds(
                "WordPiece vocab_offsets_u32 out of bounds",
            ));
        }
        if vocab_offsets.windows(2).any(|w| w[1] < w[0]) {
            return Err(VpackError::invalid_format(
                "WordPiece vocab_offsets_u32 not monotonic",
            ));
        }

        let cap = (vocab_size.saturating_mul(2).max(16)).next_power_of_two();
        let mask = cap - 1;
        let mut slots = vec![u32::MAX; cap];
        for tid in 0..vocab_size {
            let s0 = vocab_offsets[tid] as usize;
            let s1 = vocab_offsets[tid + 1] as usize;
            let tok = &vocab_utf8[s0..s1];
            #[expect(
                clippy::cast_possible_truncation,
                reason = "FNV-1a hash is masked to power-of-two table capacity"
            )]
            let mut slot = (fnv1a(tok) as usize) & mask;
            while slots[slot] != u32::MAX {
                let existing = slots[slot] as usize;
                let eo0 = vocab_offsets[existing] as usize;
                let eo1 = vocab_offsets[existing + 1] as usize;
                if &vocab_utf8[eo0..eo1] == tok {
                    break;
                }
                slot = (slot + 1) & mask;
            }
            if slots[slot] == u32::MAX {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "vocab size validated against u32 offsets"
                )]
                {
                    slots[slot] = tid as u32;
                }
            }
        }

        Ok(Self {
            cfg,
            vocab_size,
            vocab_utf8: vocab_utf8.to_vec(),
            vocab_offsets: vocab_offsets.to_vec(),
            slots,
            mask,
        })
    }

    /// Parses a standalone 64-byte-aligned `FSWP0001` container buffer.
    ///
    /// # Errors
    /// Returns a `VpackError` if the magic header, JSON schema, alignments, or bounds fail.
    #[expect(
        clippy::too_many_lines,
        reason = "single-pass fail-closed FSWP0001 header and section validator"
    )]
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, VpackError> {
        let aligned = AlignedBytes::from_slice(bytes);
        let raw = aligned.as_bytes();
        let min_prefix = FSWP_V1_MAGIC.len() + 8;
        if raw.len() < min_prefix || &raw[..8] != FSWP_V1_MAGIC {
            return Err(VpackError::invalid_format("invalid FSWP0001 magic header"));
        }
        let hdr_len = u64_to_usize(read_le_u64(raw, 8)?)?;
        let hdr_end = checked_add_len(min_prefix, hdr_len)?;
        if hdr_len == 0 || hdr_end > raw.len() {
            return Err(VpackError::bounds("FSWP0001 header truncated"));
        }

        let jv = parse_json_bytes(&raw[min_prefix..hdr_end])?;
        let obj = jv
            .as_object()
            .ok_or_else(|| VpackError::invalid_format("FSWP0001 header must be object"))?;
        let schema_ok = match obj.get("schemaVersion") {
            Some(v) if v.as_str() == Some(FSWP_V1_SCHEMA_VERSION) => true,
            Some(v) if v.as_u64() == Some(1) => true,
            _ => false,
        };
        if !schema_ok {
            return Err(VpackError::invalid_format(
                "unsupported FSWP0001 schemaVersion (expected '1' or 1)",
            ));
        }

        let vocab_size = obj
            .get("vocabSize")
            .and_then(JsonValue::as_usize)
            .ok_or_else(|| VpackError::invalid_format("FSWP0001 missing vocabSize"))?;

        let do_lower_case = obj
            .get("doLowerCase")
            .and_then(JsonValue::as_bool)
            .unwrap_or(true);
        let strip_accents = obj
            .get("stripAccents")
            .and_then(JsonValue::as_bool)
            .unwrap_or(do_lower_case);
        let continuing_subword_prefix = obj
            .get("continuingSubwordPrefix")
            .and_then(JsonValue::as_str)
            .unwrap_or("##")
            .to_string();
        let max_input_chars_per_word = obj
            .get("maxInputCharsPerWord")
            .and_then(JsonValue::as_usize)
            .unwrap_or(100);
        let cls_token_id = opt_u32(obj, "clsTokenId").unwrap_or(101);
        let sep_token_id = opt_u32(obj, "sepTokenId").unwrap_or(102);
        let pad_token_id = opt_u32(obj, "padTokenId").unwrap_or(0);
        let unk_token_id = opt_u32(obj, "unkTokenId").unwrap_or(100);
        let max_seq_len = obj
            .get("maxSeqLen")
            .and_then(JsonValue::as_usize)
            .unwrap_or(512);
        let add_special_tokens = obj
            .get("addSpecialTokens")
            .and_then(JsonValue::as_bool)
            .unwrap_or(true);
        let query_prefix = obj
            .get("queryPrefix")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_string();

        let sections = parse_sections_json(obj, hdr_end, raw.len(), |_| false)?;

        let voffs_sp = sections
            .get("vocab_offsets_u32")
            .ok_or_else(|| VpackError::invalid_format("FSWP0001 missing vocab_offsets_u32"))?;
        let vutf8_sp = sections
            .get("vocab_utf8")
            .ok_or_else(|| VpackError::invalid_format("FSWP0001 missing vocab_utf8"))?;
        let vocab_plus_1 = checked_add_len(vocab_size, 1)?;
        if voffs_sp.nbytes != checked_mul_len(vocab_plus_1, 4)? {
            return Err(VpackError::bounds(
                "FSWP0001 vocab_offsets_u32 length mismatch",
            ));
        }
        let offsets = cast_aligned_slice::<u32>(
            raw,
            voffs_sp.offset,
            vocab_plus_1,
            ALIGN_64,
            "vocab_offsets_u32",
        )?;
        let utf8 = &raw[vutf8_sp.offset..vutf8_sp.offset + vutf8_sp.nbytes];

        Self::from_raw_vocab(
            offsets,
            utf8,
            WordPieceConfig {
                do_lower_case,
                strip_accents,
                continuing_subword_prefix,
                max_input_chars_per_word,
                cls_token_id,
                sep_token_id,
                pad_token_id,
                unk_token_id,
                max_seq_len,
                add_special_tokens,
                query_prefix,
            },
        )
    }

    /// Returns vocabulary size.
    #[must_use]
    pub const fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Returns configuration metadata.
    #[must_use]
    pub const fn config(&self) -> &WordPieceConfig {
        &self.cfg
    }

    /// Looks up exact UTF-8 token bytes in the vocabulary hash table.
    #[inline]
    #[must_use]
    pub fn token_to_id(&self, token: &[u8]) -> Option<u32> {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "FNV-1a hash is masked to power-of-two table capacity"
        )]
        let mut slot = (fnv1a(token) as usize) & self.mask;
        loop {
            let entry = self.slots[slot];
            if entry == u32::MAX {
                return None;
            }
            let tid = entry as usize;
            let s0 = self.vocab_offsets[tid] as usize;
            let s1 = self.vocab_offsets[tid + 1] as usize;
            if &self.vocab_utf8[s0..s1] == token {
                return Some(entry);
            }
            slot = (slot + 1) & self.mask;
        }
    }

    /// Returns raw UTF-8 token bytes for `tid` (empty if out of range).
    #[inline]
    #[must_use]
    pub fn decode_token_bytes(&self, tid: u32) -> &[u8] {
        let idx = tid as usize;
        if idx >= self.vocab_size {
            return &[];
        }
        let s0 = self.vocab_offsets[idx] as usize;
        let s1 = self.vocab_offsets[idx + 1] as usize;
        &self.vocab_utf8[s0..s1]
    }

    /// Tokenizes `text` into `WordPiece` IDs, honoring `add_special_tokens` and `max_seq_len`.
    #[must_use]
    pub fn encode(&self, text: &str, add_special_tokens: bool, max_seq_len: usize) -> Vec<u32> {
        let mut ids = Vec::with_capacity(32);
        if add_special_tokens {
            ids.push(self.cfg.cls_token_id);
        }
        let max_body = if max_seq_len > 0 {
            if add_special_tokens {
                max_seq_len.saturating_sub(2)
            } else {
                max_seq_len
            }
        } else {
            usize::MAX
        };

        let mut body_count = 0usize;
        let mut word_buf = String::with_capacity(64);
        let mut cand_buf = Vec::with_capacity(64);

        for basic_tok in self.basic_tokenize(text, &mut word_buf) {
            if body_count >= max_body {
                break;
            }
            let char_count = basic_tok.chars().count();
            if char_count == 0 {
                continue;
            }
            if char_count > self.cfg.max_input_chars_per_word {
                ids.push(self.cfg.unk_token_id);
                body_count += 1;
                continue;
            }

            let mut sub_ids: Vec<u32> = Vec::new();
            let mut is_bad = false;
            let mut start = 0usize;
            let tok_len = basic_tok.len();
            let prefix_bytes = self.cfg.continuing_subword_prefix.as_bytes();

            while start < tok_len {
                let mut end = tok_len;
                let mut cur_substr: Option<u32> = None;
                while start < end {
                    let slice = &basic_tok.as_bytes()[start..end];
                    let found = if start > 0 {
                        cand_buf.clear();
                        cand_buf.extend_from_slice(prefix_bytes);
                        cand_buf.extend_from_slice(slice);
                        self.token_to_id(&cand_buf)
                    } else {
                        self.token_to_id(slice)
                    };
                    if let Some(tid) = found {
                        cur_substr = Some(tid);
                        break;
                    }
                    // Step back one UTF-8 scalar value.
                    let prev_ch = basic_tok[start..end].chars().next_back();
                    match prev_ch {
                        Some(c) => end -= c.len_utf8(),
                        None => break,
                    }
                }
                if let Some(tid) = cur_substr {
                    sub_ids.push(tid);
                    start = end;
                } else {
                    is_bad = true;
                    break;
                }
            }

            if is_bad {
                ids.push(self.cfg.unk_token_id);
                body_count += 1;
            } else {
                for tid in sub_ids {
                    if body_count >= max_body {
                        break;
                    }
                    ids.push(tid);
                    body_count += 1;
                }
            }
        }

        if add_special_tokens && (max_seq_len == 0 || ids.len() < max_seq_len) {
            ids.push(self.cfg.sep_token_id);
        }
        ids
    }

    /// Encodes a query using the configured `query_prefix`, `add_special_tokens`, and `max_seq_len`.
    ///
    /// Empty or whitespace-only queries return an empty token slice so encoders emit
    /// the exact zero-norm sentinel (`[0.0; outputDim]`) rather than encoding a bare prefix.
    #[must_use]
    pub fn encode_query(&self, query: &str) -> Vec<u32> {
        if query.trim().is_empty() {
            return Vec::new();
        }
        if self.cfg.query_prefix.is_empty() {
            self.encode(query, self.cfg.add_special_tokens, self.cfg.max_seq_len)
        } else {
            let mut full = String::with_capacity(self.cfg.query_prefix.len() + query.len());
            full.push_str(&self.cfg.query_prefix);
            full.push_str(query);
            self.encode(&full, self.cfg.add_special_tokens, self.cfg.max_seq_len)
        }
    }

    fn basic_tokenize(&self, text: &str, norm_buf: &mut String) -> Vec<String> {
        norm_buf.clear();
        for ch in text.chars() {
            // Skip NUL, U+FFFD, and non-whitespace control chars matching BERT `_clean_text`.
            let cp = ch as u32;
            if cp == 0 || cp == 0xFFFD || is_bert_control(ch) {
                continue;
            }
            if is_bert_whitespace(ch) {
                norm_buf.push(' ');
                continue;
            }
            if is_cjk_char(cp) {
                norm_buf.push(' ');
                norm_buf.push(ch);
                norm_buf.push(' ');
                continue;
            }
            if self.cfg.do_lower_case {
                for lc in ch.to_lowercase() {
                    if self.cfg.strip_accents {
                        push_stripped_accent(lc, norm_buf);
                    } else {
                        norm_buf.push(lc);
                    }
                }
            } else if self.cfg.strip_accents {
                push_stripped_accent(ch, norm_buf);
            } else {
                norm_buf.push(ch);
            }
        }

        let mut tokens = Vec::new();
        for ws_tok in norm_buf.split_ascii_whitespace() {
            let mut cur = String::new();
            for ch in ws_tok.chars() {
                if is_bert_punctuation(ch) {
                    if !cur.is_empty() {
                        tokens.push(core::mem::take(&mut cur));
                    }
                    let mut p = String::with_capacity(ch.len_utf8());
                    p.push(ch);
                    tokens.push(p);
                } else {
                    cur.push(ch);
                }
            }
            if !cur.is_empty() {
                tokens.push(cur);
            }
        }
        tokens
    }
}

#[inline]
fn is_bert_whitespace(ch: char) -> bool {
    matches!(ch, ' ' | '\t' | '\n' | '\r') || ch.is_whitespace()
}

#[inline]
fn is_bert_control(ch: char) -> bool {
    if matches!(ch, '\t' | '\n' | '\r') {
        return false;
    }
    ch.is_control()
}

#[inline]
fn is_bert_punctuation(ch: char) -> bool {
    let cp = ch as u32;
    if (0x21..=0x2F).contains(&cp)
        || (0x3A..=0x40).contains(&cp)
        || (0x5B..=0x60).contains(&cp)
        || (0x7B..=0x7E).contains(&cp)
    {
        return true;
    }
    // Common Unicode punctuation blocks (General Punctuation, Latin-1 punctuation, CJK punctuation).
    matches!(
        cp,
        0x00A1
            | 0x00A7
            | 0x00AB
            | 0x00B6
            | 0x00B7
            | 0x00BB
            | 0x00BF
            | 0x2010..=0x2027
            | 0x2030..=0x205E
            | 0x3001..=0x3003
            | 0x3008..=0x301F
            | 0xFF01..=0xFF0F
            | 0xFF1A..=0xFF20
            | 0xFF3B..=0xFF40
            | 0xFF5B..=0xFF65
    )
}

#[inline]
fn is_cjk_char(cp: u32) -> bool {
    (0x4E00..=0x9FFF).contains(&cp)
        || (0x3400..=0x4DBF).contains(&cp)
        || (0x20000..=0x2A6DF).contains(&cp)
        || (0x2A700..=0x2B73F).contains(&cp)
        || (0x2B740..=0x2B81F).contains(&cp)
        || (0x2B820..=0x2CEAF).contains(&cp)
        || (0xF900..=0xFAFF).contains(&cp)
        || (0x2F800..=0x2FA1F).contains(&cp)
}

#[inline]
fn push_stripped_accent(ch: char, out: &mut String) {
    // Drop Unicode combining diacritical marks (Mn range U+0300..=U+036F).
    if matches!(ch, '\u{0300}'..='\u{036F}') {
        return;
    }
    let mapped = match ch {
        '\u{00E0}'..='\u{00E5}' => 'a',
        '\u{00E7}' => 'c',
        '\u{00E8}'..='\u{00EB}' => 'e',
        '\u{00EC}'..='\u{00EF}' => 'i',
        '\u{00F1}' => 'n',
        '\u{00F2}'..='\u{00F6}' => 'o',
        '\u{00F9}'..='\u{00FC}' => 'u',
        '\u{00FD}' | '\u{00FF}' => 'y',
        '\u{00C0}'..='\u{00C5}' => 'A',
        '\u{00C7}' => 'C',
        '\u{00C8}'..='\u{00CB}' => 'E',
        '\u{00CC}'..='\u{00CF}' => 'I',
        '\u{00D1}' => 'N',
        '\u{00D2}'..='\u{00D6}' => 'O',
        '\u{00D9}'..='\u{00DC}' => 'U',
        '\u{00DD}' => 'Y',
        other => other,
    };
    out.push(mapped);
}

#[inline]
fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3_u64);
    }
    h
}

fn opt_u32(obj: &BTreeMap<String, JsonValue>, key: &str) -> Option<u32> {
    obj.get(key)
        .and_then(JsonValue::as_u64)
        .and_then(|v| u32::try_from(v).ok())
}
