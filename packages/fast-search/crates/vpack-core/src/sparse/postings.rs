//! Bit-exact posting-list codecs shared by `FSBM0002` and `FSSP0002`.
//!
//! Implements `VByte` (LEB128), `OptPFD` (including the `(b=31, hi_code=3, n_exc=0)`
//! raw-32 escape), `EF128`, Gap-Byte-Transposed planes, packed `u4` nibbles,
//! and fast O(1)/histogram Tiered RAM transcoding for `< 5 ms` 57.6K `FiQA` startup.

// Rust guideline compliant 2026-02-21

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use crate::error::VpackError;
use crate::format::view::{checked_add_len, checked_mul_len};

/// Default tiered posting block size (`128` postings).
pub const DEFAULT_BLOCK_SIZE: usize = 128;

/// Block-type counts collected during Tiered RAM encoding.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TieredBlockStats {
    /// Full blocks encoded with `EF128`.
    pub ef128: usize,
    /// Full blocks encoded with `OptPFD128`.
    pub optpfd128: usize,
    /// Partial blocks (`16 <= m < block_size`) encoded with `OptPFD`.
    pub optpfd_partial: usize,
    /// Small blocks (`m < 16`) encoded with LEB128 `VByte`.
    pub vbyte: usize,
}

/// Validates that `block_size` is an even integer in `16..=128`.
///
/// # Errors
/// Returns an invalid-format `VpackError` if `block_size` violates the frozen contract.
pub fn validate_block_size(block_size: usize) -> Result<usize, VpackError> {
    if !(16..=128).contains(&block_size) || (block_size & 1) != 0 {
        return Err(VpackError::invalid_format(format!(
            "blockSize must be an even integer in 16..=128, got {block_size}"
        )));
    }
    Ok(block_size)
}

/// Returns LSB-first bit `idx` from a packed bitset slice.
#[inline]
#[must_use]
pub fn unpack_bit_flag(bits: &[u8], idx: usize) -> bool {
    bits.get(idx >> 3)
        .is_some_and(|&byte| ((byte >> (idx & 7)) & 1) != 0)
}

/// Sets LSB-first bit `idx` inside a mutable packed bitset slice.
#[inline]
pub fn set_bit_flag(bits: &mut [u8], idx: usize) {
    if let Some(byte) = bits.get_mut(idx >> 3) {
        *byte |= 1u8 << (idx & 7);
    }
}

/// Appends LEB128 7-bit `VByte` encodings of `vals` to `out`.
pub fn encode_vbyte_into(vals: &[u32], out: &mut Vec<u8>) {
    for &raw in vals {
        let mut v = raw;
        while v >= 0x80 {
            out.push(((v & 0x7F) as u8) | 0x80);
            v >>= 7;
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "remaining value v < 0x80 fits in 7 bits"
        )]
        out.push(v as u8);
    }
}

/// Decodes `count` LEB128 `VByte` `u32` integers from `buf[offset..]` into `out[..count]`.
///
/// Returns the byte offset immediately after the last decoded integer.
///
/// # Errors
/// Returns a bounds or invalid-format `VpackError` if truncated or shift exceeds 35 bits.
pub fn decode_vbyte_into(
    buf: &[u8],
    count: usize,
    offset: usize,
    out: &mut [u32],
) -> Result<usize, VpackError> {
    if out.len() < count {
        return Err(VpackError::bounds(
            "decode_vbyte_into output buffer too small",
        ));
    }
    let mut pos = offset;
    let n = buf.len();
    for slot in out.iter_mut().take(count) {
        let mut val = 0u32;
        let mut shift = 0u32;
        loop {
            if pos >= n {
                return Err(VpackError::bounds("truncated VByte stream"));
            }
            let b = buf[pos];
            pos += 1;
            val |= u32::from(b & 0x7F).wrapping_shl(shift);
            if (b & 0x80) == 0 {
                break;
            }
            shift += 7;
            if shift > 35 {
                return Err(VpackError::invalid_format(
                    "corrupt VByte stream (>35-bit shift)",
                ));
            }
        }
        *slot = val;
    }
    Ok(pos)
}

/// Packs `vals` at exact `bitwidth` bits per element (LSB-first little-endian) into `out`.
pub fn pack_fixed_bits_le_into(vals: &[u32], bitwidth: u8, out: &mut Vec<u8>) {
    let m = vals.len();
    if m == 0 || bitwidth == 0 {
        return;
    }
    let bw = usize::from(bitwidth);
    match bitwidth {
        8 => {
            out.reserve(m);
            for &v in vals {
                out.push((v & 0xFF) as u8);
            }
            return;
        }
        16 => {
            out.reserve(m * 2);
            for &v in vals {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "16-bit packing explicitly retains the lower 16 bits"
                )]
                let lo = v as u16;
                out.extend_from_slice(&lo.to_le_bytes());
            }
            return;
        }
        32 => {
            out.reserve(m * 4);
            for &v in vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
            return;
        }
        4 if (m & 1) == 0 => {
            out.reserve(m / 2);
            for pair in vals.chunks_exact(2) {
                out.push(((pair[0] & 0x0F) as u8) | (((pair[1] & 0x0F) as u8) << 4));
            }
            return;
        }
        _ => {}
    }

    let n_bytes = (m * bw).div_ceil(8);
    let mask = if bitwidth == 32 {
        u64::from(u32::MAX)
    } else {
        (1u64 << bw) - 1
    };
    if n_bytes <= 512 {
        let mut stack_buf = [0u8; 512];
        let mut out_idx = 0usize;
        let mut bit_buf = 0u64;
        let mut bit_cnt = 0usize;
        for &v in vals {
            bit_buf |= (u64::from(v) & mask) << bit_cnt;
            bit_cnt += bw;
            while bit_cnt >= 8 {
                stack_buf[out_idx] = (bit_buf & 0xFF) as u8;
                out_idx += 1;
                bit_buf >>= 8;
                bit_cnt -= 8;
            }
        }
        if bit_cnt > 0 {
            stack_buf[out_idx] = (bit_buf & 0xFF) as u8;
            out_idx += 1;
        }
        out.extend_from_slice(&stack_buf[..out_idx]);
        return;
    }
    out.reserve(n_bytes);
    let mut bit_buf = 0u64;
    let mut bit_cnt = 0usize;
    for &v in vals {
        bit_buf |= (u64::from(v) & mask) << bit_cnt;
        bit_cnt += bw;
        while bit_cnt >= 8 {
            out.push((bit_buf & 0xFF) as u8);
            bit_buf >>= 8;
            bit_cnt -= 8;
        }
    }
    if bit_cnt > 0 {
        out.push((bit_buf & 0xFF) as u8);
    }
}

/// Unpacks `count` LSB-first `bitwidth`-bit unsigned integers from `buf[offset..]` into `out`.
///
/// # Errors
/// Returns a bounds `VpackError` if `buf` is truncated or `out.len() < count`.
pub fn unpack_fixed_bits_le_into(
    buf: &[u8],
    count: usize,
    bitwidth: u8,
    offset: usize,
    out: &mut [u32],
) -> Result<usize, VpackError> {
    if out.len() < count {
        return Err(VpackError::bounds(
            "unpack_fixed_bits_le_into output too small",
        ));
    }
    if bitwidth > 32 {
        return Err(VpackError::invalid_format("bitwidth > 32"));
    }
    if count == 0 || bitwidth == 0 {
        out[..count].fill(0);
        return Ok(offset);
    }
    let bw = usize::from(bitwidth);
    let n_bytes = checked_mul_len(count, bw)?.div_ceil(8);
    let end = checked_add_len(offset, n_bytes)?;
    let raw = buf
        .get(offset..end)
        .ok_or_else(|| VpackError::bounds("truncated bit-packed block"))?;

    match bitwidth {
        8 => {
            for (dst, &b) in out[..count].iter_mut().zip(raw.iter()) {
                *dst = u32::from(b);
            }
            return Ok(end);
        }
        16 => {
            for (dst, chunk) in out[..count].iter_mut().zip(raw.chunks_exact(2)) {
                *dst = u32::from(u16::from_le_bytes([chunk[0], chunk[1]]));
            }
            return Ok(end);
        }
        32 => {
            for (dst, chunk) in out[..count].iter_mut().zip(raw.chunks_exact(4)) {
                *dst = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
            return Ok(end);
        }
        4 if (count & 1) == 0 => {
            for (pair, &b) in out[..count].chunks_exact_mut(2).zip(raw.iter()) {
                pair[0] = u32::from(b & 0x0F);
                pair[1] = u32::from(b >> 4);
            }
            return Ok(end);
        }
        _ => {}
    }

    let mask = (1u64 << bw) - 1;
    let mut bit_buf = 0u64;
    let mut bit_cnt = 0usize;
    let mut byte_idx = 0usize;
    for slot in out.iter_mut().take(count) {
        while bit_cnt < bw {
            bit_buf |= u64::from(raw[byte_idx]) << bit_cnt;
            byte_idx += 1;
            bit_cnt += 8;
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "bw < 32 so (bit_buf & mask) always fits in u32"
        )]
        let unpacked = (bit_buf & mask) as u32;
        *slot = unpacked;
        bit_buf >>= bw;
        bit_cnt -= bw;
    }
    Ok(end)
}

/// Optimal `OptPFD` parameter selection result computed in O(m) without allocating.
#[derive(Debug, Clone, Copy)]
struct OptPfdPlan {
    best_b: u8,
    best_hi_bytes: u8,
    best_n_exc: u8,
    total_bytes: usize,
}

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "OptPFD parameters b <= 32, hi_bytes <= 4, n_exc <= 127 all fit in u8"
)]
fn plan_optpfd(vals: &[u32]) -> OptPfdPlan {
    let m = vals.len();
    let mut mx = 0u32;
    let mut hist = [0u16; 33];
    for &v in vals {
        if v > mx {
            mx = v;
        }
        let bw = (32 - v.leading_zeros()) as usize;
        hist[bw] += 1;
    }
    if mx == 0 {
        return OptPfdPlan {
            best_b: 0,
            best_hi_bytes: 0,
            best_n_exc: 0,
            total_bytes: 2,
        };
    }

    let max_b = (32 - mx.leading_zeros()) as u8;
    let mut best_b = max_b;
    let mut best_hi_bytes = 0u8;
    let mut best_n_exc = 0u8;
    let mut best_bytes = if max_b == 32 {
        2 + m * 4
    } else {
        2 + (m * usize::from(max_b)).div_ceil(8)
    };

    // Suffix sum of counts with bw > b.
    let mut suffix = [0usize; 34];
    for b in (0..=32).rev() {
        suffix[b] = suffix[b + 1] + usize::from(hist[b]);
    }

    let max_exc = (m / 4).min(127);
    let b_limit = usize::from(max_b).min(32);
    for b in 0..b_limit {
        let n_exc = suffix[b + 1];
        if n_exc == 0 || n_exc > max_exc {
            continue;
        }
        let hi_bytes = (usize::from(max_b) - b).div_ceil(8);
        if hi_bytes > 4 {
            continue;
        }
        let cand_bytes = 2 + (m * b).div_ceil(8) + n_exc * (1 + hi_bytes);
        if cand_bytes < best_bytes {
            best_bytes = cand_bytes;
            best_b = b as u8;
            best_hi_bytes = hi_bytes as u8;
            best_n_exc = n_exc as u8;
        }
    }

    OptPfdPlan {
        best_b,
        best_hi_bytes,
        best_n_exc,
        total_bytes: best_bytes,
    }
}

/// Emits an `OptPFD` block (`1 <= vals.len() <= 128`) directly into `out`.
#[inline]
fn emit_optpfd_with_plan(vals: &[u32], plan: OptPfdPlan, out: &mut Vec<u8>) {
    if plan.best_b == 0 && plan.best_n_exc == 0 {
        out.push(0);
        out.push(0);
        return;
    }
    if plan.best_b == 32 {
        out.push((3 << 5) | 31);
        out.push(0);
        pack_fixed_bits_le_into(vals, 32, out);
        return;
    }
    if plan.best_n_exc == 0 {
        out.push(plan.best_b & 0x1F);
        out.push(0);
        pack_fixed_bits_le_into(vals, plan.best_b, out);
        return;
    }

    let hi_code = plan.best_hi_bytes - 1;
    out.push(((hi_code & 0x03) << 5) | (plan.best_b & 0x1F));
    out.push(plan.best_n_exc);

    let b = plan.best_b;
    if b > 0 {
        let lo_mask = (1u32 << b) - 1;
        let mut lo_buf = [0u32; 128];
        for (dst, &v) in lo_buf[..vals.len()].iter_mut().zip(vals.iter()) {
            *dst = v & lo_mask;
        }
        pack_fixed_bits_le_into(&lo_buf[..vals.len()], b, out);
    }

    let threshold = if b == 0 { 0u32 } else { (1u32 << b) - 1 };
    let mut exc_pos = [0u8; 128];
    let mut exc_vals = [0u32; 128];
    let mut n_exc = 0usize;
    for (idx, &v) in vals.iter().enumerate() {
        if v > threshold {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "OptPFD block length <= 128 so slot index fits in u8"
            )]
            let slot_u8 = idx as u8;
            exc_pos[n_exc] = slot_u8;
            exc_vals[n_exc] = v >> b;
            n_exc += 1;
        }
    }
    out.extend_from_slice(&exc_pos[..n_exc]);
    let hb = usize::from(plan.best_hi_bytes);
    for &hv in &exc_vals[..n_exc] {
        let bytes = hv.to_le_bytes();
        out.extend_from_slice(&bytes[..hb]);
    }
}

/// Encodes `vals` (`1..=128`) as an `OptPFD` block directly into `out`.
pub fn encode_optpfd_block_into(vals: &[u32], out: &mut Vec<u8>) {
    let plan = plan_optpfd(vals);
    emit_optpfd_with_plan(vals, plan, out);
}

/// Decodes an `OptPFD` block of `count` (`1..=128`) `u32` values into `out[..count]`.
///
/// # Errors
/// Returns a `VpackError` if the header is invalid or the payload is truncated.
pub fn decode_optpfd_block_into(
    buf: &[u8],
    count: usize,
    offset: usize,
    out: &mut [u32],
) -> Result<usize, VpackError> {
    if out.len() < count {
        return Err(VpackError::bounds(
            "decode_optpfd_block_into output too small",
        ));
    }
    let mut pos = checked_add_len(offset, 2)?;
    if pos > buf.len() {
        return Err(VpackError::bounds("truncated OptPFD block header"));
    }
    let b0 = buf[offset];
    let n_exc = usize::from(buf[offset + 1]);
    if (b0 & 0x80) != 0 {
        return Err(VpackError::invalid_format("invalid OptPFD header"));
    }
    let hi_code = (b0 >> 5) & 0x03;
    let b = b0 & 0x1F;

    if b == 31 && hi_code == 3 && n_exc == 0 {
        return unpack_fixed_bits_le_into(buf, count, 32, pos, out);
    }

    pos = unpack_fixed_bits_le_into(buf, count, b, pos, out)?;
    if n_exc > 0 {
        let hi_bytes = usize::from(hi_code) + 1;
        let exc_len = checked_mul_len(n_exc, 1 + hi_bytes)?;
        let exc_end = checked_add_len(pos, exc_len)?;
        if exc_end > buf.len() {
            return Err(VpackError::bounds("truncated OptPFD exceptions"));
        }
        let exc_positions = &buf[pos..pos + n_exc];
        pos += n_exc;
        for &slot_u8 in exc_positions {
            let slot = usize::from(slot_u8);
            if slot >= count {
                return Err(VpackError::invalid_format(
                    "OptPFD exception slot out of range",
                ));
            }
            let mut hv = 0u32;
            for k in 0..hi_bytes {
                hv |= u32::from(buf[pos + k]) << (8 * k);
            }
            pos += hi_bytes;
            out[slot] |= hv.wrapping_shl(u32::from(b));
        }
    }
    Ok(pos)
}

/// Computes exact `EF128` byte size and `(lo_b, hi_nbytes)` in O(1) from `u_span`.
#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "lo_b <= 32 and hi_last <= 2*m <= 256 fit in u8 and usize"
)]
fn plan_ef128(m: usize, u_span: u64) -> (u8, usize, usize) {
    let m_u64 = m as u64;
    let lo_b: u8 = if u_span < m_u64 {
        0
    } else {
        let q = u_span / m_u64;
        (63 - q.leading_zeros()) as u8
    };
    let hi_last = (u_span >> u32::from(lo_b)) as usize;
    let hi_total_bits = m + hi_last + 1;
    let hi_nbytes = hi_total_bits.div_ceil(8);
    let lo_bytes = (m * usize::from(lo_b)).div_ceil(8);
    (lo_b, hi_nbytes, 2 + hi_nbytes + lo_bytes)
}

/// Emits an `EF128` block of strictly increasing `doc_ids >= base` directly into `out`.
#[expect(
    clippy::cast_possible_truncation,
    reason = "hi_nbytes <= 48 fits in u8 and hv <= 256 fits in usize"
)]
fn emit_ef128_with_plan(doc_ids: &[u32], base: u32, lo_b: u8, hi_nbytes: usize, out: &mut Vec<u8>) {
    out.push(0x80 | (lo_b & 0x3F));
    out.push(hi_nbytes as u8);
    let hi_start = out.len();
    out.resize(hi_start + hi_nbytes, 0u8);

    let base_u64 = u64::from(base);
    let lo_mask = if lo_b == 0 {
        0u64
    } else {
        (1u64 << u32::from(lo_b)) - 1
    };
    let mut lo_vals = [0u32; 128];
    for (k, &doc) in doc_ids.iter().enumerate() {
        let rel = u64::from(doc) - base_u64;
        let hv = (rel >> u32::from(lo_b)) as usize;
        let bit_pos = k + hv;
        out[hi_start + (bit_pos >> 3)] |= 1u8 << (bit_pos & 7);
        if lo_b > 0 {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "lo_b <= 32 so (rel & lo_mask) fits in u32"
            )]
            {
                lo_vals[k] = (rel & lo_mask) as u32;
            }
        }
    }
    if lo_b > 0 {
        pack_fixed_bits_le_into(&lo_vals[..doc_ids.len()], lo_b, out);
    }
}

/// Decodes an `EF128` block of `count` strictly increasing docIDs relative to `base`.
///
/// # Errors
/// Returns a `VpackError` if the header, unary bitmap, or lower bits are corrupt/truncated.
pub fn decode_ef128_block_into(
    buf: &[u8],
    count: usize,
    base: u32,
    offset: usize,
    out: &mut [u32],
) -> Result<usize, VpackError> {
    if count > 128 {
        return Err(VpackError::invalid_format("EF128 count > 128"));
    }
    if out.len() < count {
        return Err(VpackError::bounds(
            "decode_ef128_block_into output too small",
        ));
    }
    let pos = checked_add_len(offset, 2)?;
    if pos > buf.len() {
        return Err(VpackError::bounds("truncated EF128 block header"));
    }
    let b0 = buf[offset];
    if (b0 & 0x80) == 0 {
        return Err(VpackError::invalid_format("invalid EF128 header"));
    }
    let lo_b = b0 & 0x3F;
    if lo_b > 32 {
        return Err(VpackError::invalid_format("EF128 lo_b > 32"));
    }
    let hi_nbytes = usize::from(buf[offset + 1]);
    let hi_end = checked_add_len(pos, hi_nbytes)?;
    if hi_end > buf.len() {
        return Err(VpackError::bounds("truncated EF128 upper unary bitmap"));
    }
    let hi_slice = &buf[pos..hi_end];
    let mut lo_vals = [0u32; 128];
    let end_pos = unpack_fixed_bits_le_into(buf, count, lo_b, hi_end, &mut lo_vals[..count])?;

    let mut k = 0usize;
    let base_u64 = u64::from(base);
    for (byte_idx, &raw_b) in hi_slice.iter().enumerate() {
        let mut b = raw_b;
        while b != 0 {
            let bit_in_byte = b.trailing_zeros() as usize;
            let bit_pos = (byte_idx << 3) + bit_in_byte;
            let hi_v = (bit_pos - k) as u64;
            let val = base_u64
                .checked_add((hi_v << u32::from(lo_b)) | u64::from(lo_vals[k]))
                .ok_or_else(|| VpackError::bounds("EF128 docID overflow"))?;
            let doc_u32 = u32::try_from(val)
                .ok()
                .ok_or_else(|| VpackError::bounds("EF128 docID > u32::MAX"))?;
            out[k] = doc_u32;
            k += 1;
            if k == count {
                return Ok(end_pos);
            }
            b &= b - 1;
        }
    }
    Err(VpackError::invalid_format("corrupt EF128 block"))
}

/// Decodes one tiered docID block (`VByte`, `OptPFD`, or `EF128`) into `out[..count]`.
///
/// # Errors
/// Returns a `VpackError` if the encoded block is malformed or truncated.
pub fn decode_tiered_doc_block_into(
    buf: &[u8],
    count: usize,
    base: u32,
    block_size: usize,
    offset: usize,
    out: &mut [u32],
) -> Result<usize, VpackError> {
    if count > 128 {
        return Err(VpackError::invalid_format("block count > 128"));
    }
    if out.len() < count {
        return Err(VpackError::bounds(
            "decode_tiered_doc_block_into output too small",
        ));
    }
    if count == 0 {
        return Ok(offset);
    }
    if count < 16 {
        let mut gaps = [0u32; 16];
        let next = decode_vbyte_into(buf, count, offset, &mut gaps[..count])?;
        gaps_to_docs_checked_into(&gaps[..count], base, &mut out[..count])?;
        return Ok(next);
    }
    if offset >= buf.len() {
        return Err(VpackError::bounds("truncated tiered doc block"));
    }
    if count == block_size && (buf[offset] & 0x80) != 0 {
        decode_ef128_block_into(buf, count, base, offset, out)
    } else {
        let mut gaps = [0u32; 128];
        let next = decode_optpfd_block_into(buf, count, offset, &mut gaps[..count])?;
        gaps_to_docs_checked_into(&gaps[..count], base, &mut out[..count])?;
        Ok(next)
    }
}

/// Decodes one tiered BM25 `tf` block (`all_tf_eq_1` fast path, `VByte`, or `OptPFD` `+1`).
///
/// # Errors
/// Returns a `VpackError` if the encoded payload is malformed or truncated.
pub fn decode_tiered_tf_block_into(
    buf: &[u8],
    count: usize,
    all_tf_eq_1: bool,
    offset: usize,
    out: &mut [u32],
) -> Result<usize, VpackError> {
    if out.len() < count {
        return Err(VpackError::bounds(
            "decode_tiered_tf_block_into output too small",
        ));
    }
    if count == 0 {
        return Ok(offset);
    }
    if all_tf_eq_1 {
        out[..count].fill(1);
        return Ok(offset);
    }
    let next = if count < 16 {
        decode_vbyte_into(buf, count, offset, &mut out[..count])?
    } else {
        decode_optpfd_block_into(buf, count, offset, &mut out[..count])?
    };
    for v in &mut out[..count] {
        *v = v.wrapping_add(1);
    }
    Ok(next)
}

/// Reconstructs strictly increasing docIDs from d-gaps minus 1 starting from `base`.
#[inline]
pub fn gaps_to_docs_into(gaps: &[u32], base: u32, out: &mut [u32]) {
    if gaps.is_empty() {
        return;
    }
    let mut cur = base.wrapping_add(gaps[0]);
    out[0] = cur;
    for i in 1..gaps.len() {
        cur = cur.wrapping_add(1).wrapping_add(gaps[i]);
        out[i] = cur;
    }
}

/// Overflow-checked docID reconstruction from d-gaps minus 1 starting from `base`.
#[inline]
fn gaps_to_docs_checked_into(gaps: &[u32], base: u32, out: &mut [u32]) -> Result<(), VpackError> {
    if gaps.is_empty() {
        return Ok(());
    }
    let mut cur = base
        .checked_add(gaps[0])
        .ok_or_else(|| VpackError::bounds("docID gap overflow"))?;
    out[0] = cur;
    for i in 1..gaps.len() {
        cur = cur
            .checked_add(1)
            .and_then(|v| v.checked_add(gaps[i]))
            .ok_or_else(|| VpackError::bounds("docID gap overflow"))?;
        out[i] = cur;
    }
    Ok(())
}

/// Decodes `nnz` gaps from `gap_bytes` contiguous transposed byte planes.
///
/// # Errors
/// Returns a `VpackError` if `gap_bytes` is not in `1..=4` or `buf.len() != nnz * gap_bytes`.
pub fn decode_gap_byte_transposed(
    buf: &[u8],
    nnz: usize,
    gap_bytes: usize,
) -> Result<Vec<u32>, VpackError> {
    if nnz == 0 {
        return Ok(Vec::new());
    }
    if !(1..=4).contains(&gap_bytes) {
        return Err(VpackError::invalid_format(format!(
            "gapBytes must be in 1..=4, got {gap_bytes}"
        )));
    }
    let expected = nnz
        .checked_mul(gap_bytes)
        .ok_or_else(|| VpackError::bounds("transposed gap plane length overflow"))?;
    if buf.len() != expected {
        return Err(VpackError::bounds(format!(
            "transposed gap plane length {} != nnz * gapBytes ({expected})",
            buf.len()
        )));
    }
    let mut out = vec![0u32; nnz];
    match gap_bytes {
        1 => {
            for (dst, &b0) in out.iter_mut().zip(buf.iter()) {
                *dst = u32::from(b0);
            }
        }
        2 => {
            let p0 = &buf[..nnz];
            let p1 = &buf[nnz..];
            for i in 0..nnz {
                out[i] = u32::from(p0[i]) | (u32::from(p1[i]) << 8);
            }
        }
        3 => {
            let p0 = &buf[..nnz];
            let p1 = &buf[nnz..2 * nnz];
            let p2 = &buf[2 * nnz..];
            for i in 0..nnz {
                out[i] = u32::from(p0[i]) | (u32::from(p1[i]) << 8) | (u32::from(p2[i]) << 16);
            }
        }
        4 => {
            let p0 = &buf[..nnz];
            let p1 = &buf[nnz..2 * nnz];
            let p2 = &buf[2 * nnz..3 * nnz];
            let p3 = &buf[3 * nnz..];
            for i in 0..nnz {
                out[i] = u32::from(p0[i])
                    | (u32::from(p1[i]) << 8)
                    | (u32::from(p2[i]) << 16)
                    | (u32::from(p3[i]) << 24);
            }
        }
        _ => unreachable!(),
    }
    Ok(out)
}

/// Encodes one block (`1..=128`) of docIDs/gaps into `doc_stream` (`VByte`, `OptPFD`, or `EF128`).
#[inline]
pub fn encode_tiered_doc_block(
    blk_docs: &[u32],
    blk_gaps: &[u32],
    base: u32,
    block_size: usize,
    doc_stream: &mut Vec<u8>,
    stats: &mut TieredBlockStats,
) {
    let m = blk_gaps.len();
    if m == 0 {
        return;
    }
    if m < 16 {
        encode_vbyte_into(blk_gaps, doc_stream);
        stats.vbyte += 1;
    } else if m == block_size {
        let pfd_plan = plan_optpfd(blk_gaps);
        let u_span = u64::from(blk_docs[m - 1]) - u64::from(base);
        let (lo_b, hi_nbytes, ef_bytes) = plan_ef128(m, u_span);
        if ef_bytes <= pfd_plan.total_bytes {
            emit_ef128_with_plan(blk_docs, base, lo_b, hi_nbytes, doc_stream);
            stats.ef128 += 1;
        } else {
            emit_optpfd_with_plan(blk_gaps, pfd_plan, doc_stream);
            stats.optpfd128 += 1;
        }
    } else {
        encode_optpfd_block_into(blk_gaps, doc_stream);
        stats.optpfd_partial += 1;
    }
}

/// Fast single-pass Tiered RAM encoder for one term's posting gaps (`gaps_in_term`, length `df`).
///
/// Computes exact `EF128` vs `OptPFD128` byte cost analytically without encoding
/// the losing candidate, appending directly to shared flat `doc_stream`, `block_doc_offsets`,
/// and `block_max_docs`. Validates every reconstructed docID `< num_docs` using checked addition.
///
/// # Errors
/// Returns a bounds `VpackError` if any reconstructed docID overflows `u32` or reaches `num_docs`.
pub fn transcode_term_gaps_to_tiered(
    gaps: &[u32],
    num_docs: usize,
    block_size: usize,
    doc_stream: &mut Vec<u8>,
    block_doc_offsets: &mut Vec<u32>,
    block_max_docs: &mut Vec<u32>,
    stats: &mut TieredBlockStats,
) -> Result<(), VpackError> {
    let df = gaps.len();
    if df == 0 {
        return Ok(());
    }
    let term_base_off = doc_stream.len();
    let mut prev_doc = 0u32;
    let mut base = 0u32;
    let mut blk_docs = [0u32; 128];
    let mut blk_gaps = [0u32; 128];

    let mut s = 0usize;
    while s < df {
        let m = (df - s).min(block_size);
        let rel_off = u32::try_from(doc_stream.len() - term_base_off).unwrap_or(u32::MAX);
        block_doc_offsets.push(rel_off);

        // Reconstruct block docIDs and block-local gaps in one stack pass (overflow-checked).
        if s == 0 {
            let d0 = gaps[0];
            if (d0 as usize) >= num_docs {
                return Err(VpackError::bounds("transcoded docID >= num_docs"));
            }
            blk_docs[0] = d0;
            blk_gaps[0] = d0;
            prev_doc = d0;
        } else {
            let d0 = prev_doc
                .checked_add(1)
                .and_then(|v| v.checked_add(gaps[s]))
                .ok_or_else(|| VpackError::bounds("transcoded docID overflow"))?;
            if (d0 as usize) >= num_docs {
                return Err(VpackError::bounds("transcoded docID >= num_docs"));
            }
            blk_docs[0] = d0;
            blk_gaps[0] = d0 - base;
            prev_doc = d0;
        }
        for i in 1..m {
            let g = gaps[s + i];
            prev_doc = prev_doc
                .checked_add(1)
                .and_then(|v| v.checked_add(g))
                .ok_or_else(|| VpackError::bounds("transcoded docID overflow"))?;
            if (prev_doc as usize) >= num_docs {
                return Err(VpackError::bounds("transcoded docID >= num_docs"));
            }
            blk_docs[i] = prev_doc;
            blk_gaps[i] = g;
        }
        block_max_docs.push(prev_doc);
        encode_tiered_doc_block(
            &blk_docs[..m],
            &blk_gaps[..m],
            base,
            block_size,
            doc_stream,
            stats,
        );

        s += m;
        if s < df {
            base = prev_doc
                .checked_add(1)
                .ok_or_else(|| VpackError::bounds("transcoded block base overflow"))?;
        }
    }
    Ok(())
}

/// Encodes one block (`1..=128`) of BM25 `tf - 1` values into `tf_stream`, returning `all_tf_eq_1`.
pub fn encode_tiered_tf_block_m1(tf_m1: &[u32], tf_stream: &mut Vec<u8>) -> bool {
    if tf_m1.iter().all(|&v| v == 0) {
        return true;
    }
    if tf_m1.len() < 16 {
        encode_vbyte_into(tf_m1, tf_stream);
    } else {
        encode_optpfd_block_into(tf_m1, tf_stream);
    }
    false
}

/// Unpacks `count` 4-bit unsigned nibbles starting at byte-aligned `offset` into `out[..count]`.
///
/// # Errors
/// Returns a bounds `VpackError` if `buf` is truncated or `out.len() < count`.
pub fn unpack_u4_nibbles_into(
    buf: &[u8],
    count: usize,
    offset: usize,
    out: &mut [u8],
) -> Result<(), VpackError> {
    if out.len() < count {
        return Err(VpackError::bounds(
            "unpack_u4_nibbles_into output too small",
        ));
    }
    if count == 0 {
        return Ok(());
    }
    let n_bytes = count.div_ceil(2);
    let end = offset
        .checked_add(n_bytes)
        .ok_or_else(|| VpackError::bounds("u4 nibble offset overflow"))?;
    let raw = buf
        .get(offset..end)
        .ok_or_else(|| VpackError::bounds("truncated u4 nibble slice"))?;

    let pairs = count / 2;
    for i in 0..pairs {
        let b = raw[i];
        out[i * 2] = b & 0x0F;
        out[i * 2 + 1] = b >> 4;
    }
    if (count & 1) != 0 {
        out[count - 1] = raw[pairs] & 0x0F;
    }
    Ok(())
}

/// Unpacks `count` 4-bit nibbles from a continuous nibble stream starting at element `start_idx`.
///
/// # Errors
/// Returns a bounds `VpackError` if `buf` is truncated or `out.len() < count`.
pub fn unpack_u4_nibble_slice_into(
    buf: &[u8],
    start_idx: usize,
    count: usize,
    out: &mut [u8],
) -> Result<(), VpackError> {
    if out.len() < count {
        return Err(VpackError::bounds(
            "unpack_u4_nibble_slice_into output too small",
        ));
    }
    if count == 0 {
        return Ok(());
    }
    let end_idx = start_idx
        .checked_add(count)
        .ok_or_else(|| VpackError::bounds("u4 nibble end_idx overflow"))?;
    let byte_end = end_idx.div_ceil(2);
    if byte_end > buf.len() {
        return Err(VpackError::bounds("truncated continuous u4 nibble stream"));
    }
    if (start_idx & 1) == 0 {
        return unpack_u4_nibbles_into(buf, count, start_idx >> 1, out);
    }
    let mut byte_idx = start_idx >> 1;
    out[0] = buf[byte_idx] >> 4;
    byte_idx += 1;
    let rem = count - 1;
    let pairs = rem / 2;
    for i in 0..pairs {
        let b = buf[byte_idx + i];
        out[1 + i * 2] = b & 0x0F;
        out[1 + i * 2 + 1] = b >> 4;
    }
    if (rem & 1) != 0 {
        out[count - 1] = buf[byte_idx + pairs] & 0x0F;
    }
    Ok(())
}

/// Packs `vals` (`0..=15`) into per-term byte-aligned 4-bit nibbles inside `out`.
pub fn pack_u4_nibbles_into(vals: &[u8], out: &mut Vec<u8>) {
    let pairs = vals.len() / 2;
    out.reserve(vals.len().div_ceil(2));
    for i in 0..pairs {
        out.push((vals[i * 2] & 0x0F) | ((vals[i * 2 + 1] & 0x0F) << 4));
    }
    if (vals.len() & 1) != 0 {
        out.push(vals[vals.len() - 1] & 0x0F);
    }
}
