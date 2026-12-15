//! Zero-regex `#![no_std]` implicit-merge binary BPE tokenizer (`FSBPE001`).
//!
//! Matches `fast_search.sparse_v2.ImplicitMergeBPE` bit-for-bit, including exact
//! Unicode `White_Space` (excluding `0x1C..=0x1F`) GPT-2 `ByteLevel` pre-tokenization
//! DFA, special/normal added-token splitting, Latin-1 NFC composition, and compact
//! diff-coded `vocab_fold_diff`.

// Rust guideline compliant 2026-02-21

use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;

use crate::error::VpackError;
use crate::format::view::{
    checked_add_len, checked_mul_len, parse_sections_json, read_le_u64, u64_to_usize,
};
use crate::json::{JsonValue, parse_json_bytes};
use crate::sparse::postings::decode_vbyte_into;

/// Eight-byte magic header for `FSBPE001` containers.
pub const FSBPE_V1_MAGIC: &[u8; 8] = b"FSBPE001";

/// Required `schemaVersion` for `FSBPE001`.
pub const FSBPE_V1_SCHEMA_VERSION: &str = "1";

/// Exact Unicode `White_Space` predicate excluding ASCII C0 separators `0x1C..=0x1F`.
#[inline]
#[must_use]
pub fn is_bpe_whitespace(ch: char) -> bool {
    !matches!(ch, '\u{001C}'..='\u{001F}') && ch.is_whitespace()
}

/// Zero-regex UTF-8 state machine matching GPT-2 `ByteLevel` pre-tokenization.
///
/// Equivalent to:
/// `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`
#[must_use]
pub fn gpt2_bytelevel_pretokenize_dfa(text: &str) -> Vec<&str> {
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut out = Vec::new();
    let mut i = 0usize;

    while i < n {
        let rest = &text[i..];
        let mut chars = rest.char_indices();
        let Some((_, ch)) = chars.next() else {
            break;
        };
        let ch_len = ch.len_utf8();

        // 1. English contractions: 's, 't, 'm, 'd, 're, 've, 'll.
        if ch == '\'' && i + 1 < n {
            let b1 = bytes[i + 1];
            if matches!(b1, b's' | b't' | b'm' | b'd') {
                out.push(&text[i..i + 2]);
                i += 2;
                continue;
            }
            if i + 2 < n {
                let two = &bytes[i + 1..i + 3];
                if two == b"re" || two == b"ve" || two == b"ll" {
                    out.push(&text[i..i + 3]);
                    i += 3;
                    continue;
                }
            }
        }

        // 2. Optional single ASCII space followed by letter / number / non-ws-alnum run.
        if ch == ' ' && i + 1 < n {
            let next_rest = &text[i + 1..];
            if let Some(nxt) = next_rest.chars().next() {
                if is_unicode_letter(nxt) {
                    let end = i + 1 + scan_while(next_rest, is_unicode_letter);
                    out.push(&text[i..end]);
                    i = end;
                    continue;
                }
                if is_unicode_number(nxt) {
                    let end = i + 1 + scan_while(next_rest, is_unicode_number);
                    out.push(&text[i..end]);
                    i = end;
                    continue;
                }
                if !is_bpe_whitespace(nxt) {
                    let end = i + 1 + scan_while(next_rest, is_bpe_other);
                    out.push(&text[i..end]);
                    i = end;
                    continue;
                }
            }
        }

        // 3. Unspaced letter / number / punctuation run.
        if is_unicode_letter(ch) {
            let end = i + scan_while(rest, is_unicode_letter);
            out.push(&text[i..end]);
            i = end;
            continue;
        }
        if is_unicode_number(ch) {
            let end = i + scan_while(rest, is_unicode_number);
            out.push(&text[i..end]);
            i = end;
            continue;
        }
        if !is_bpe_whitespace(ch) {
            let end = i + scan_while(rest, is_bpe_other);
            out.push(&text[i..end]);
            i = end;
            continue;
        }

        // 4. Whitespace: `\s+(?!\S) | \s+`.
        let mut end = i + ch_len;
        let mut last_ws_start = i;
        let mut ws_count = 1usize;
        for (rel_off, c) in text[end..].char_indices() {
            if is_bpe_whitespace(c) {
                last_ws_start = end + rel_off;
                ws_count += 1;
            } else {
                end += rel_off;
                break;
            }
            if end + rel_off + c.len_utf8() == n {
                end = n;
            }
        }
        if end < n && ws_count > 1 {
            out.push(&text[i..last_ws_start]);
            i = last_ws_start;
        } else {
            out.push(&text[i..end]);
            i = end;
        }
    }

    out
}

#[inline]
fn is_unicode_letter(ch: char) -> bool {
    ch.is_alphabetic()
}

#[inline]
fn is_unicode_number(ch: char) -> bool {
    ch.is_numeric() && !ch.is_alphabetic()
}

#[inline]
fn is_bpe_other(ch: char) -> bool {
    !is_bpe_whitespace(ch) && !is_unicode_letter(ch) && !is_unicode_number(ch)
}

#[inline]
fn scan_while(s: &str, pred: fn(char) -> bool) -> usize {
    for (idx, ch) in s.char_indices() {
        if !pred(ch) {
            return idx;
        }
    }
    s.len()
}

/// Composes common Latin-1 NFD combining sequences (`base + combining accent`) into NFC.
fn normalize_latin_nfc(input: &str) -> String {
    // Fast path: pure ASCII or no combining marks in U+0300..=U+036F -> zero work.
    let mut needs_nfc = false;
    for ch in input.chars() {
        if matches!(ch, '\u{0300}'..='\u{036F}') {
            needs_nfc = true;
            break;
        }
    }
    if !needs_nfc {
        return input.to_string();
    }

    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars().peekable();
    while let Some(base) = chars.next() {
        if let Some(&comb) = chars.peek()
            && let Some(composed) = compose_latin1_pair(base, comb)
        {
            chars.next();
            out.push(composed);
            continue;
        }
        out.push(base);
    }
    out
}

fn compose_latin1_pair(base: char, comb: char) -> Option<char> {
    let composed = match (base, comb) {
        ('A', '\u{0300}') => '\u{00C0}',
        ('A', '\u{0301}') => '\u{00C1}',
        ('A', '\u{0302}') => '\u{00C2}',
        ('A', '\u{0303}') => '\u{00C3}',
        ('A', '\u{0308}') => '\u{00C4}',
        ('A', '\u{030A}') => '\u{00C5}',
        ('C', '\u{0327}') => '\u{00C7}',
        ('E', '\u{0300}') => '\u{00C8}',
        ('E', '\u{0301}') => '\u{00C9}',
        ('E', '\u{0302}') => '\u{00CA}',
        ('E', '\u{0308}') => '\u{00CB}',
        ('I', '\u{0300}') => '\u{00CC}',
        ('I', '\u{0301}') => '\u{00CD}',
        ('I', '\u{0302}') => '\u{00CE}',
        ('I', '\u{0308}') => '\u{00CF}',
        ('N', '\u{0303}') => '\u{00D1}',
        ('O', '\u{0300}') => '\u{00D2}',
        ('O', '\u{0301}') => '\u{00D3}',
        ('O', '\u{0302}') => '\u{00D4}',
        ('O', '\u{0303}') => '\u{00D5}',
        ('O', '\u{0308}') => '\u{00D6}',
        ('U', '\u{0300}') => '\u{00D9}',
        ('U', '\u{0301}') => '\u{00DA}',
        ('U', '\u{0302}') => '\u{00DB}',
        ('U', '\u{0308}') => '\u{00DC}',
        ('Y', '\u{0301}') => '\u{00DD}',
        ('a', '\u{0300}') => '\u{00E0}',
        ('a', '\u{0301}') => '\u{00E1}',
        ('a', '\u{0302}') => '\u{00E2}',
        ('a', '\u{0303}') => '\u{00E3}',
        ('a', '\u{0308}') => '\u{00E4}',
        ('a', '\u{030A}') => '\u{00E5}',
        ('c', '\u{0327}') => '\u{00E7}',
        ('e', '\u{0300}') => '\u{00E8}',
        ('e', '\u{0301}') => '\u{00E9}',
        ('e', '\u{0302}') => '\u{00EA}',
        ('e', '\u{0308}') => '\u{00EB}',
        ('i', '\u{0300}') => '\u{00EC}',
        ('i', '\u{0301}') => '\u{00ED}',
        ('i', '\u{0302}') => '\u{00EE}',
        ('i', '\u{0308}') => '\u{00EF}',
        ('n', '\u{0303}') => '\u{00F1}',
        ('o', '\u{0300}') => '\u{00F2}',
        ('o', '\u{0301}') => '\u{00F3}',
        ('o', '\u{0302}') => '\u{00F4}',
        ('o', '\u{0303}') => '\u{00F5}',
        ('o', '\u{0308}') => '\u{00F6}',
        ('u', '\u{0300}') => '\u{00F9}',
        ('u', '\u{0301}') => '\u{00FA}',
        ('u', '\u{0302}') => '\u{00FB}',
        ('u', '\u{0308}') => '\u{00FC}',
        ('y', '\u{0301}') => '\u{00FD}',
        ('y', '\u{0308}') => '\u{00FF}',
        _ => return None,
    };
    Some(composed)
}

/// Added special or normal token specification stored in `FSBPE001`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AddedTokenSpec {
    /// Vocabulary token ID.
    pub token_id: u32,
    /// Exact UTF-8 token content string.
    pub content: String,
    /// `true` for special tokens matched before normalization.
    pub special: bool,
    /// `true` if normalized flag was set in `HuggingFace` metadata.
    pub normalized: bool,
}

/// Compact flat-arena open-addressing byte-slice -> `u32` token ID table.
#[derive(Debug, Clone)]
struct FlatBytesToId {
    arena: Vec<u8>,
    /// Per-entry `(offset, len, tid)` stored only for non-empty slots? Even tighter:
    /// `entries` stores `(offset: u32, len: u16, tid: u32)`.
    offsets: Vec<u32>,
    lens: Vec<u16>,
    tids: Vec<u32>,
    slots: Vec<u32>,
    mask: usize,
}

impl FlatBytesToId {
    fn new(expected_entries: usize, arena_bytes: usize) -> Self {
        let cap = (expected_entries.saturating_mul(2).max(16)).next_power_of_two();
        Self {
            arena: Vec::with_capacity(arena_bytes),
            offsets: Vec::with_capacity(expected_entries),
            lens: Vec::with_capacity(expected_entries),
            tids: Vec::with_capacity(expected_entries),
            slots: vec![u32::MAX; cap],
            mask: cap - 1,
        }
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "vocab size < 2^32, token len < 65536, and hash is masked to table cap"
    )]
    fn insert(&mut self, key: &[u8], tid: u32) {
        let entry_idx = self.tids.len() as u32;
        let off = self.arena.len() as u32;
        self.arena.extend_from_slice(key);
        self.offsets.push(off);
        self.lens.push(key.len() as u16);
        self.tids.push(tid);

        let mut slot = (fnv1a(key) as usize) & self.mask;
        while self.slots[slot] != u32::MAX {
            let existing = self.slots[slot] as usize;
            let eo = self.offsets[existing] as usize;
            let el = usize::from(self.lens[existing]);
            if &self.arena[eo..eo + el] == key {
                self.tids[existing] = tid;
                return;
            }
            slot = (slot + 1) & self.mask;
        }
        self.slots[slot] = entry_idx;
    }

    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "hash is masked to power-of-two table capacity"
    )]
    fn get(&self, key: &[u8]) -> Option<u32> {
        let mut slot = (fnv1a(key) as usize) & self.mask;
        loop {
            let entry = self.slots[slot];
            if entry == u32::MAX {
                return None;
            }
            let e = entry as usize;
            let eo = self.offsets[e] as usize;
            let el = usize::from(self.lens[e]);
            if &self.arena[eo..eo + el] == key {
                return Some(self.tids[e]);
            }
            slot = (slot + 1) & self.mask;
        }
    }

    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "hash is masked to power-of-two table capacity"
    )]
    fn get_concat(&self, left: &[u8], right: &[u8]) -> Option<u32> {
        let hash = fnv1a_pair(left, right);
        let mut slot = (hash as usize) & self.mask;
        let target_len = left.len() + right.len();
        loop {
            let entry = self.slots[slot];
            if entry == u32::MAX {
                return None;
            }
            let idx = entry as usize;
            let elem_len = usize::from(self.lens[idx]);
            if elem_len == target_len {
                let elem_off = self.offsets[idx] as usize;
                let slice = &self.arena[elem_off..elem_off + elem_len];
                if &slice[..left.len()] == left && &slice[left.len()..] == right {
                    return Some(self.tids[idx]);
                }
            }
            slot = (slot + 1) & self.mask;
        }
    }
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

#[inline]
fn fnv1a_pair(a: &[u8], b: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for &x in a {
        h ^= u64::from(x);
        h = h.wrapping_mul(0x0000_0100_0000_01b3_u64);
    }
    for &x in b {
        h ^= u64::from(x);
        h = h.wrapping_mul(0x0000_0100_0000_01b3_u64);
    }
    h
}

/// Zero-dependency `#![no_std]` Implicit-Merge Binary BPE tokenizer (`FSBPE001`).
#[derive(Debug, Clone)]
pub struct ImplicitMergeBpe {
    vocab_size: usize,
    merge_start_id: u32,
    merge_end_id: u32,
    cls_token_id: u32,
    sep_token_id: u32,
    pad_token_id: u32,
    unk_token_id: u32,
    add_prefix_space: bool,
    query_prefix: String,
    document_prefix: String,
    vocab_fold_index: Option<Vec<u32>>,
    /// Direct byte lookup `single_byte_ids[b] = tid` (`u32::MAX` if unmapped).
    single_byte_ids: [u32; 256],
    bytes_to_id: FlatBytesToId,
    /// Reverse table: flat arena + `(offset, len)` per `tid` (`0..vocab_size`).
    id_to_arena: Vec<u8>,
    id_to_off: Vec<u32>,
    id_to_len: Vec<u16>,
    /// Special added tokens grouped by first char, sorted `(-len, tid)`.
    special_by_first: BTreeMap<char, Vec<(String, u32)>>,
    /// Normal added tokens grouped by first char, sorted `(-len, tid)`.
    normal_by_first: BTreeMap<char, Vec<(String, u32)>>,
}

impl ImplicitMergeBpe {
    /// Parses a 64-byte-aligned `FSBPE001` container buffer.
    ///
    /// # Errors
    /// Returns a `VpackError` if the magic header, JSON fields, section bounds,
    /// merge counts, or `vocab_fold_diff` stream fail validation.
    #[expect(
        clippy::too_many_lines,
        clippy::cast_possible_truncation,
        reason = "single-pass fail-closed FSBPE001 parser with validated u32 vocab indices"
    )]
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, VpackError> {
        let min_prefix = FSBPE_V1_MAGIC.len() + 8;
        if bytes.len() < min_prefix || &bytes[..8] != FSBPE_V1_MAGIC {
            return Err(VpackError::invalid_format("invalid FSBPE001 magic header"));
        }
        let hdr_len = u64_to_usize(read_le_u64(bytes, 8)?)?;
        let hdr_end = checked_add_len(min_prefix, hdr_len)?;
        if hdr_len == 0 || hdr_end > bytes.len() {
            return Err(VpackError::bounds("FSBPE001 header truncated"));
        }

        let jv = parse_json_bytes(&bytes[min_prefix..hdr_end])?;
        let obj = jv
            .as_object()
            .ok_or_else(|| VpackError::invalid_format("FSBPE001 header must be object"))?;

        let schema_ok = match obj.get("schemaVersion") {
            Some(v) if v.as_str() == Some(FSBPE_V1_SCHEMA_VERSION) => true,
            Some(v) if v.as_u64() == Some(1) => true,
            _ => false,
        };
        if !schema_ok {
            return Err(VpackError::invalid_format(
                "unsupported FSBPE001 schemaVersion (expected '1' or 1)",
            ));
        }

        let vocab_size = req_usize(obj, "vocabSize")?;
        let single_byte_start_id = u32::try_from(req_usize(obj, "singleByteStartId")?)
            .ok()
            .ok_or_else(|| VpackError::bounds("FSBPE001 singleByteStartId overflow"))?;
        let merge_start_id = u32::try_from(req_usize(obj, "mergeStartId")?)
            .ok()
            .ok_or_else(|| VpackError::bounds("FSBPE001 mergeStartId overflow"))?;
        let merge_count = req_usize(obj, "mergeCount")?;
        let merge_enc = obj
            .get("mergeEncoding")
            .and_then(JsonValue::as_str)
            .unwrap_or("nul_delim");
        if merge_enc != "nul_delim" && merge_enc != "vbyte_len" {
            return Err(VpackError::invalid_format(
                "unsupported FSBPE001 mergeEncoding",
            ));
        }

        let cls_token_id = opt_u32(obj, "clsTokenId").unwrap_or(50281);
        let sep_token_id = opt_u32(obj, "sepTokenId").unwrap_or(50282);
        let pad_token_id = opt_u32(obj, "padTokenId").unwrap_or(50283);
        let unk_token_id = opt_u32(obj, "unkTokenId").unwrap_or(50280);
        let add_prefix_space = obj
            .get("addPrefixSpace")
            .and_then(JsonValue::as_bool)
            .unwrap_or(true);
        let query_prefix = obj
            .get("queryPrefix")
            .and_then(JsonValue::as_str)
            .unwrap_or("[Q]")
            .to_string();
        let document_prefix = obj
            .get("documentPrefix")
            .and_then(JsonValue::as_str)
            .unwrap_or("[D]")
            .to_string();

        let sections = parse_sections_json(obj, hdr_end, bytes.len(), |_| false)?;

        let get_sec = |name: &str| -> Result<&[u8], VpackError> {
            let sp = sections
                .get(name)
                .ok_or_else(|| VpackError::invalid_format("FSBPE001 missing section"))?;
            Ok(&bytes[sp.offset..sp.offset + sp.nbytes])
        };

        let single_bytes = get_sec("single_bytes")?;
        if single_bytes.len() > 256 {
            return Err(VpackError::bounds("FSBPE001 single_bytes > 256"));
        }
        if let Some(sb_cnt) = obj.get("singleByteCount").and_then(JsonValue::as_usize)
            && single_bytes.len() != sb_cnt
        {
            return Err(VpackError::bounds(
                "FSBPE001 single_bytes length != singleByteCount",
            ));
        }

        let merge_raw = get_sec("merge_bytes")?;
        let lens_raw = if merge_count > 0 && merge_enc == "vbyte_len" {
            let lr = get_sec("merge_lens_vbyte")?;
            if merge_count > lr.len() {
                return Err(VpackError::bounds(
                    "FSBPE001 mergeCount > merge_lens_vbyte len",
                ));
            }
            Some(lr)
        } else {
            if merge_count > merge_raw.len().saturating_add(1) {
                return Err(VpackError::bounds("FSBPE001 mergeCount > merge_bytes len"));
            }
            None
        };

        let added_raw = get_sec("added_tokens")?;
        if added_raw.len() < 4 {
            return Err(VpackError::bounds("FSBPE001 truncated added_tokens"));
        }
        let n_added =
            u32::from_le_bytes([added_raw[0], added_raw[1], added_raw[2], added_raw[3]]) as usize;
        if n_added > (added_raw.len() - 4) / 7 {
            return Err(VpackError::bounds("FSBPE001 added_tokens count > payload"));
        }
        let max_vocab = single_bytes
            .len()
            .saturating_add(merge_count)
            .saturating_add(n_added)
            .saturating_add(4096)
            .min(1_048_576);
        if vocab_size > max_vocab {
            return Err(VpackError::bounds("FSBPE001 vocabSize exceeds bound"));
        }

        let mut bytes_to_id = FlatBytesToId::new(
            checked_add_len(checked_add_len(single_bytes.len(), merge_count)?, 16)?,
            checked_add_len(checked_add_len(single_bytes.len(), merge_raw.len())?, 64)?,
        );
        let mut single_byte_ids = [u32::MAX; 256];
        let mut id_to_arena = Vec::with_capacity(
            single_bytes
                .len()
                .saturating_add(merge_raw.len())
                .saturating_add(256),
        );
        let mut id_to_off = vec![0u32; vocab_size];
        let mut id_to_len = vec![0u16; vocab_size];

        let mut register_id_bytes = |tid: u32, slice: &[u8]| {
            let idx = tid as usize;
            if idx < vocab_size {
                id_to_off[idx] = id_to_arena.len() as u32;
                id_to_len[idx] = slice.len() as u16;
                id_to_arena.extend_from_slice(slice);
            }
        };

        for (i, &bval) in single_bytes.iter().enumerate() {
            let tid = single_byte_start_id
                .checked_add(i as u32)
                .ok_or_else(|| VpackError::bounds("FSBPE001 single_byte tid overflow"))?;
            single_byte_ids[usize::from(bval)] = tid;
            bytes_to_id.insert(&[bval], tid);
            register_id_bytes(tid, &[bval]);
        }

        if merge_count > 0 {
            if merge_enc == "nul_delim" {
                let mut count = 0usize;
                for piece in merge_raw.split(|&b| b == 0) {
                    if count >= merge_count {
                        return Err(VpackError::invalid_format("FSBPE001 excess merge pieces"));
                    }
                    if piece.len() > usize::from(u16::MAX) {
                        return Err(VpackError::bounds("FSBPE001 merge piece > u16::MAX"));
                    }
                    let tid = merge_start_id
                        .checked_add(count as u32)
                        .ok_or_else(|| VpackError::bounds("FSBPE001 merge tid overflow"))?;
                    bytes_to_id.insert(piece, tid);
                    register_id_bytes(tid, piece);
                    count += 1;
                }
                if count != merge_count {
                    return Err(VpackError::invalid_format(
                        "FSBPE001 merge_bytes NUL split count mismatch",
                    ));
                }
            } else {
                let lr = lens_raw.unwrap_or(&[]);
                let mut lens = vec![0u32; merge_count];
                decode_vbyte_into(lr, merge_count, 0, &mut lens)?;
                let mut pos = 0usize;
                for (i, &ln) in lens.iter().enumerate() {
                    let ln_u = ln as usize;
                    if ln_u > usize::from(u16::MAX) {
                        return Err(VpackError::bounds("FSBPE001 merge piece > u16::MAX"));
                    }
                    let end = checked_add_len(pos, ln_u)?;
                    let piece = merge_raw.get(pos..end).ok_or_else(|| {
                        VpackError::bounds("FSBPE001 truncated merge_bytes payload")
                    })?;
                    let tid = merge_start_id
                        .checked_add(i as u32)
                        .ok_or_else(|| VpackError::bounds("FSBPE001 merge tid overflow"))?;
                    bytes_to_id.insert(piece, tid);
                    register_id_bytes(tid, piece);
                    pos = end;
                }
            }
        }

        let mut pos = 4usize;
        let mut special_by_first: BTreeMap<char, Vec<(String, u32)>> = BTreeMap::new();
        let mut normal_by_first: BTreeMap<char, Vec<(String, u32)>> = BTreeMap::new();
        for _ in 0..n_added {
            let hdr_end_e = checked_add_len(pos, 7)?;
            if hdr_end_e > added_raw.len() {
                return Err(VpackError::bounds("FSBPE001 truncated added_tokens entry"));
            }
            let tid = u32::from_le_bytes([
                added_raw[pos],
                added_raw[pos + 1],
                added_raw[pos + 2],
                added_raw[pos + 3],
            ]);
            let flags = added_raw[pos + 4];
            let clen = u16::from_le_bytes([added_raw[pos + 5], added_raw[pos + 6]]) as usize;
            pos = hdr_end_e;
            let content_end = checked_add_len(pos, clen)?;
            let raw_c = added_raw
                .get(pos..content_end)
                .ok_or_else(|| VpackError::bounds("FSBPE001 truncated added_tokens content"))?;
            pos = content_end;
            let content = core::str::from_utf8(raw_c)
                .ok()
                .ok_or_else(|| VpackError::invalid_format("invalid UTF-8 in added_tokens"))?
                .to_string();
            register_id_bytes(tid, raw_c);
            if let Some(first) = content.chars().next() {
                let target = if (flags & 1) != 0 {
                    &mut special_by_first
                } else {
                    &mut normal_by_first
                };
                target.entry(first).or_default().push((content, tid));
            }
        }
        for bucket in special_by_first
            .values_mut()
            .chain(normal_by_first.values_mut())
        {
            bucket.sort_unstable_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));
        }

        let vocab_fold_index = sections
            .contains_key("vocab_fold_diff")
            .then(|| {
                let fold = decode_vocab_fold_diff(get_sec("vocab_fold_diff")?)?;
                if fold.len() > max_vocab {
                    return Err(VpackError::bounds("FSBPE001 vocab_fold_diff > vocab bound"));
                }
                Ok(fold)
            })
            .transpose()?;

        let merge_end_id = if merge_count == 0 {
            merge_start_id.saturating_sub(1)
        } else {
            merge_start_id
                .checked_add((merge_count - 1) as u32)
                .ok_or_else(|| VpackError::bounds("FSBPE001 merge_end_id overflow"))?
        };

        Ok(Self {
            vocab_size,
            merge_start_id,
            merge_end_id,
            cls_token_id,
            sep_token_id,
            pad_token_id,
            unk_token_id,
            add_prefix_space,
            query_prefix,
            document_prefix,
            vocab_fold_index,
            single_byte_ids,
            bytes_to_id,
            id_to_arena,
            id_to_off,
            id_to_len,
            special_by_first,
            normal_by_first,
        })
    }

    /// Returns total vocabulary size.
    #[must_use]
    pub const fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Returns CLS token ID.
    #[must_use]
    pub const fn cls_token_id(&self) -> u32 {
        self.cls_token_id
    }

    /// Returns SEP token ID.
    #[must_use]
    pub const fn sep_token_id(&self) -> u32 {
        self.sep_token_id
    }

    /// Returns PAD token ID.
    #[must_use]
    pub const fn pad_token_id(&self) -> u32 {
        self.pad_token_id
    }

    /// Returns UNK token ID.
    #[must_use]
    pub const fn unk_token_id(&self) -> u32 {
        self.unk_token_id
    }

    /// Returns the query prefix configured in the tokenizer header.
    #[must_use]
    pub fn query_prefix(&self) -> &str {
        &self.query_prefix
    }

    /// Returns the document prefix configured in the tokenizer header.
    #[must_use]
    pub fn document_prefix(&self) -> &str {
        &self.document_prefix
    }

    /// Returns whether `addPrefixSpace` is enabled by default for query encoding.
    #[must_use]
    pub const fn add_prefix_space(&self) -> bool {
        self.add_prefix_space
    }

    /// Maps `tid` through `vocab_fold_index` (identity when absent or out of range).
    #[inline]
    #[must_use]
    pub fn fold_token_id(&self, tid: u32) -> u32 {
        if let Some(ref fold) = self.vocab_fold_index
            && let Some(&mapped) = fold.get(tid as usize)
        {
            return mapped;
        }
        tid
    }

    /// Returns the raw UTF-8/byte slice for `tid` (empty if unmapped).
    #[inline]
    #[must_use]
    pub fn decode_token_bytes(&self, tid: u32) -> &[u8] {
        let idx = tid as usize;
        if idx >= self.vocab_size {
            return &[];
        }
        let off = self.id_to_off[idx] as usize;
        let len = usize::from(self.id_to_len[idx]);
        &self.id_to_arena[off..off + len]
    }

    /// Encodes `text` bit-identically to `ModernBERT` `tokenizers.Tokenizer`.
    #[must_use]
    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Vec<u32> {
        let mut ids = Vec::with_capacity(text.len() / 3 + 4);
        if add_special_tokens {
            ids.push(self.cls_token_id);
        }
        for seg in split_added(text, &self.special_by_first) {
            match seg {
                AddedSeg::Matched(tid) => ids.push(tid),
                AddedSeg::Text(raw_seg) => {
                    let norm = normalize_latin_nfc(raw_seg);
                    for sub in split_added(&norm, &self.normal_by_first) {
                        match sub {
                            AddedSeg::Matched(tid) => ids.push(tid),
                            AddedSeg::Text(plain) => {
                                for piece in gpt2_bytelevel_pretokenize_dfa(plain) {
                                    self.bpe_piece_into(piece.as_bytes(), &mut ids);
                                }
                            }
                        }
                    }
                }
            }
        }
        if add_special_tokens {
            ids.push(self.sep_token_id);
        }
        ids
    }

    /// Encodes a query matching SPARSEUP-v2 (`add_prefix_space` + optional `vocab_fold_index`).
    #[must_use]
    pub fn encode_query_terms(
        &self,
        text: &str,
        apply_fold: bool,
        add_prefix_space: Option<bool>,
    ) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }
        let use_space = add_prefix_space.unwrap_or(self.add_prefix_space);
        let raw_ids = if use_space && !text.starts_with(' ') {
            let mut prefixed = String::with_capacity(text.len() + 1);
            prefixed.push(' ');
            prefixed.push_str(text);
            self.encode(&prefixed, false)
        } else {
            self.encode(text, false)
        };
        if apply_fold && self.vocab_fold_index.is_some() {
            raw_ids.into_iter().map(|t| self.fold_token_id(t)).collect()
        } else {
            raw_ids
        }
    }

    fn bpe_piece_into(&self, piece: &[u8], out: &mut Vec<u32>) {
        let n = piece.len();
        if n == 0 {
            return;
        }
        if n == 1 {
            let tid = self.single_byte_ids[usize::from(piece[0])];
            out.push(if tid == u32::MAX {
                self.unk_token_id
            } else {
                tid
            });
            return;
        }
        // Track current sub-spans `[start, end)` inside `piece` with zero inner allocations!
        let mut spans: Vec<(usize, usize)> = Vec::with_capacity(n);
        for i in 0..n {
            spans.push((i, i + 1));
        }

        let lo_m = self.merge_start_id;
        let hi_m = self.merge_end_id;

        while spans.len() > 1 {
            let mut best_tid = u32::MAX;
            let mut best_i = usize::MAX;
            for i in 0..(spans.len() - 1) {
                let a = &piece[spans[i].0..spans[i].1];
                let b = &piece[spans[i + 1].0..spans[i + 1].1];
                if let Some(tid) = self.bytes_to_id.get_concat(a, b)
                    && tid >= lo_m
                    && tid <= hi_m
                    && tid < best_tid
                {
                    best_tid = tid;
                    best_i = i;
                }
            }
            if best_i == usize::MAX {
                break;
            }
            let merged_end = spans[best_i + 1].1;
            spans[best_i].1 = merged_end;
            spans.remove(best_i + 1);
        }

        for (s, e) in spans {
            let slice = &piece[s..e];
            if slice.len() == 1 {
                let tid = self.single_byte_ids[usize::from(slice[0])];
                out.push(if tid == u32::MAX {
                    self.unk_token_id
                } else {
                    tid
                });
            } else {
                out.push(self.bytes_to_id.get(slice).unwrap_or(self.unk_token_id));
            }
        }
    }
}

enum AddedSeg<'a> {
    Matched(u32),
    Text(&'a str),
}

fn split_added<'a>(
    text: &'a str,
    by_first: &BTreeMap<char, Vec<(String, u32)>>,
) -> Vec<AddedSeg<'a>> {
    if text.is_empty() {
        return Vec::new();
    }
    if by_first.is_empty() {
        return vec![AddedSeg::Text(text)];
    }
    let mut out = Vec::new();
    let mut text_start = 0usize;
    let mut i = 0usize;
    let n = text.len();
    while i < n {
        let rest = &text[i..];
        let Some(ch) = rest.chars().next() else {
            break;
        };
        let mut matched: Option<(usize, u32)> = None;
        if let Some(cands) = by_first.get(&ch) {
            for (pat, tid) in cands {
                if rest.starts_with(pat.as_str()) {
                    matched = Some((pat.len(), *tid));
                    break;
                }
            }
        }
        if let Some((mlen, tid)) = matched {
            if i > text_start {
                out.push(AddedSeg::Text(&text[text_start..i]));
            }
            out.push(AddedSeg::Matched(tid));
            i += mlen;
            text_start = i;
        } else {
            i += ch.len_utf8();
        }
    }
    if text_start < n {
        out.push(AddedSeg::Text(&text[text_start..n]));
    }
    out
}

/// Decodes a diff-coded `vocab_fold_diff` section into `Vec<u32>`.
///
/// # Errors
/// Returns a `VpackError` if the header, `VByte` stream, or destination arrays are truncated/corrupt.
pub fn decode_vocab_fold_diff(raw: &[u8]) -> Result<Vec<u32>, VpackError> {
    if raw.len() < 12 {
        return Err(VpackError::bounds("truncated vocab_fold_diff header"));
    }
    let v_size = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as usize;
    let n_diffs = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]) as usize;
    let src_vb_len = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize;

    let dst_bytes = checked_mul_len(n_diffs, 2)?;
    let expected_len = checked_add_len(checked_add_len(12, src_vb_len)?, dst_bytes)?;
    if expected_len != raw.len() || n_diffs > src_vb_len || n_diffs > v_size || v_size > 1_048_576 {
        return Err(VpackError::bounds("corrupt vocab_fold_diff header/bounds"));
    }

    let mut out: Vec<u32> = (0..u32::try_from(v_size).unwrap_or(u32::MAX)).collect();
    if n_diffs == 0 {
        return Ok(out);
    }
    let mut deltas = vec![0u32; n_diffs];
    let end_pos = decode_vbyte_into(raw, n_diffs, 12, &mut deltas)?;
    if end_pos - 12 != src_vb_len {
        return Err(VpackError::invalid_format(
            "corrupt vocab_fold_diff src_deltas byte length",
        ));
    }
    let dst_lo = &raw[end_pos..end_pos + n_diffs];
    let dst_hi = &raw[end_pos + n_diffs..end_pos + 2 * n_diffs];
    let mut src = 0u64;
    for i in 0..n_diffs {
        src += u64::from(deltas[i]);
        let dst = u32::from(dst_lo[i]) | (u32::from(dst_hi[i]) << 8);
        let src_idx = u64_to_usize(src)?;
        if src_idx >= v_size {
            return Err(VpackError::bounds(
                "vocab_fold_diff source index out of range",
            ));
        }
        out[src_idx] = dst;
    }
    Ok(out)
}

fn req_usize(obj: &BTreeMap<String, JsonValue>, key: &str) -> Result<usize, VpackError> {
    obj.get(key)
        .and_then(JsonValue::as_usize)
        .ok_or_else(|| VpackError::invalid_format("FSBPE001 missing/invalid int field"))
}

fn opt_u32(obj: &BTreeMap<String, JsonValue>, key: &str) -> Option<u32> {
    obj.get(key)
        .and_then(JsonValue::as_u64)
        .and_then(|v| u32::try_from(v).ok())
}
