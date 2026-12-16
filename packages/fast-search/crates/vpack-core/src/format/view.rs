//! Safe, `bytemuck`-validated zero-copy typed slice casting and alignment utilities.
//!
//! Enforces strict bounds, alignment, little-endian representation, and pairwise
//! non-overlapping byte intervals using zero `unsafe` code.

// Rust guideline compliant 2026-02-21

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use bytemuck::Pod;

use crate::error::VpackError;
use crate::format::vpack_v3::SectionSpan;
use crate::json::JsonValue;

/// Canonical 64-byte binary section alignment for `.vpack v3` and `ivf_mmap_v1`.
pub const ALIGN_64: usize = 64;

/// Eight-byte-aligned owned byte buffer suitable for zero-copy typed views.
///
/// Backed by `Vec<u64>` so its byte slice is always aligned for `u16`, `u32`,
/// `i32`, `f32`, and `i64` zero-copy casting without any `unsafe` code.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AlignedBytes {
    words: Vec<u64>,
    len: usize,
}

impl AlignedBytes {
    /// Copies `bytes` into an 8-byte-aligned buffer.
    #[must_use]
    pub fn from_slice(bytes: &[u8]) -> Self {
        let n_words = bytes.len().div_ceil(8);
        let mut words = vec![0u64; n_words];
        let dst: &mut [u8] = bytemuck::cast_slice_mut(&mut words);
        dst[..bytes.len()].copy_from_slice(bytes);
        Self {
            words,
            len: bytes.len(),
        }
    }

    /// Returns the valid byte slice backed by 8-byte-aligned storage.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        let raw: &[u8] = bytemuck::cast_slice(&self.words);
        &raw[..self.len]
    }

    /// Returns the logical byte length.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when the buffer holds zero bytes.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl AsRef<[u8]> for AlignedBytes {
    fn as_ref(&self) -> &[u8] {
        self.as_bytes()
    }
}

/// Rounds `value` up to the next multiple of `align` (must be a power of two).
#[must_use]
pub const fn align_up(value: usize, align: usize) -> Option<usize> {
    if align == 0 || !align.is_power_of_two() {
        return None;
    }
    let mask = align - 1;
    match value.checked_add(mask) {
        Some(v) => Some(v & !mask),
        None => None,
    }
}

#[cold]
#[inline(never)]
fn overflow_bounds_err() -> VpackError {
    VpackError::bounds("length/offset overflow")
}

/// Multiplies two `usize` values, returning a bounds `VpackError` on overflow.
#[inline(never)]
pub(crate) fn checked_mul_len(a: usize, b: usize) -> Result<usize, VpackError> {
    a.checked_mul(b).ok_or_else(overflow_bounds_err)
}

/// Adds two `usize` values, returning a bounds `VpackError` on overflow.
#[inline(never)]
pub(crate) fn checked_add_len(a: usize, b: usize) -> Result<usize, VpackError> {
    a.checked_add(b).ok_or_else(overflow_bounds_err)
}

/// Converts a `u64` byte offset into `usize`, returning a bounds `VpackError` on overflow.
#[inline(never)]
pub(crate) fn u64_to_usize(v: u64) -> Result<usize, VpackError> {
    usize::try_from(v).ok().ok_or_else(overflow_bounds_err)
}

/// Parses and validates a container's `"sections"` JSON object into 64-byte-aligned spans.
#[inline(never)]
pub(crate) fn parse_sections_json(
    obj: &BTreeMap<String, JsonValue>,
    hdr_end: usize,
    buf_len: usize,
    allow_oob_section: fn(&str) -> bool,
) -> Result<BTreeMap<String, SectionSpan>, VpackError> {
    let sections_obj = obj
        .get("sections")
        .and_then(JsonValue::as_object)
        .ok_or_else(|| VpackError::invalid_format("missing sections"))?;
    let mut sections = BTreeMap::new();
    let mut intervals: Vec<(usize, usize, &str)> = Vec::with_capacity(sections_obj.len());
    for (name, val) in sections_obj {
        let so = val
            .as_object()
            .ok_or_else(|| VpackError::invalid_format("section entry must be object"))?;
        let offset = so
            .get("offset")
            .and_then(JsonValue::as_usize)
            .ok_or_else(|| VpackError::invalid_format("invalid section offset"))?;
        let nbytes = so
            .get("nbytes")
            .and_then(JsonValue::as_usize)
            .ok_or_else(|| VpackError::invalid_format("invalid section nbytes"))?;
        if offset < hdr_end {
            return Err(VpackError::bounds("section overlaps header"));
        }
        if offset % ALIGN_64 != 0 {
            return Err(VpackError::alignment("section not 64-byte aligned"));
        }
        let end = checked_add_len(offset, nbytes)?;
        if !allow_oob_section(name.as_str()) && end > buf_len {
            return Err(VpackError::bounds("section exceeds buffer"));
        }
        if nbytes > 0 {
            intervals.push((offset, end, name.as_str()));
        }
        sections.insert(name.clone(), SectionSpan { offset, nbytes });
    }
    validate_non_overlapping(&mut intervals)?;
    Ok(sections)
}

/// Casts `bytes[offset..offset + count * size_of::<T>()]` into a zero-copy `&[T]`.
///
/// Validates offset alignment against `min_align`, overflow-safe byte bounds,
/// little-endian host representation, and pointer alignment via `bytemuck`.
///
/// # Errors
/// Returns an alignment, bounds, or unsupported `VpackError` if validation fails.
pub fn cast_aligned_slice<'a, T: Pod>(
    bytes: &'a [u8],
    offset: usize,
    count: usize,
    min_align: usize,
    section_name: &str,
) -> Result<&'a [T], VpackError> {
    #[cfg(not(target_endian = "little"))]
    {
        let _ = (bytes, offset, count, min_align, section_name);
        return Err(VpackError::unsupported(
            "zero-copy little-endian slice views require a little-endian target",
        ));
    }

    #[cfg(target_endian = "little")]
    {
        let elem_align = align_of::<T>();
        let req_align = min_align.max(elem_align);
        if req_align > 1 && offset % req_align != 0 {
            return Err(VpackError::alignment(format!(
                "section '{section_name}' offset {offset} is not {req_align}-byte aligned"
            )));
        }
        let nbytes = count.checked_mul(size_of::<T>()).ok_or_else(|| {
            VpackError::bounds(format!("section '{section_name}' byte length overflow"))
        })?;
        let end = offset.checked_add(nbytes).ok_or_else(|| {
            VpackError::bounds(format!("section '{section_name}' end offset overflow"))
        })?;
        let slice = bytes.get(offset..end).ok_or_else(|| {
            VpackError::bounds(format!(
                "section '{section_name}' [{offset}, {end}) exceeds buffer length {}",
                bytes.len()
            ))
        })?;
        bytemuck::try_cast_slice::<u8, T>(slice).map_err(|err| {
            VpackError::alignment(format!(
                "section '{section_name}' failed zero-copy cast (align={elem_align}): {err}"
            ))
        })
    }
}

/// Reads a little-endian `u64` from `bytes[offset..offset + 8]`.
///
/// # Errors
/// Returns a bounds `VpackError` if fewer than 8 bytes remain at `offset`.
pub fn read_le_u64(bytes: &[u8], offset: usize) -> Result<u64, VpackError> {
    let end = offset
        .checked_add(8)
        .ok_or_else(|| VpackError::bounds("u64 read offset overflow"))?;
    let slice = bytes
        .get(offset..end)
        .ok_or_else(|| VpackError::bounds("truncated u64 header field"))?;
    let arr: [u8; 8] = slice
        .try_into()
        .map_err(|err| VpackError::bounds(format!("truncated u64 header field: {err}")))?;
    Ok(u64::from_le_bytes(arr))
}

/// Verifies that all non-empty `(start, end, name)` byte intervals are pairwise disjoint.
///
/// # Errors
/// Returns an overlap `VpackError` identifying the first colliding pair.
pub fn validate_non_overlapping(intervals: &mut [(usize, usize, &str)]) -> Result<(), VpackError> {
    intervals.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(b.2)));
    for pair in intervals.windows(2) {
        let (prev_start, prev_end, prev_name) = pair[0];
        let (curr_start, curr_end, curr_name) = pair[1];
        if curr_start < prev_end {
            return Err(VpackError::overlap(format!(
                "sections '{prev_name}' [{prev_start}, {prev_end}) and '{curr_name}' [{curr_start}, {curr_end}) overlap"
            )));
        }
    }
    Ok(())
}

const fn assert_send_sync<T: Send + Sync>() {}
const _: () = assert_send_sync::<AlignedBytes>();
