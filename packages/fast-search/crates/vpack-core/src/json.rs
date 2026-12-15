//! Minimal bounds-checked `#![no_std]` JSON parser and canonical writer.
//!
//! Replaces `serde_json` in `vpack-core` so browser WASM builds remain compact.
//! Supports RFC 8259 JSON objects, arrays, strings (with `\uXXXX` surrogate
//! pairs), exact `i64` integers, finite `f64` floats, booleans, and `null`,
//! rejecting duplicate object keys and deeply nested inputs (`MAX_DEPTH = 32`).

// Rust guideline compliant 2026-02-21

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write as _;

use crate::error::VpackError;

/// Maximum JSON container nesting depth allowed to prevent stack overflow.
const MAX_JSON_DEPTH: usize = 32;

/// Parsed JSON value stored without external serialization crates.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    /// JSON `null`.
    Null,
    /// JSON boolean (`true` or `false`).
    Bool(bool),
    /// Exact signed 64-bit integer (no decimal point or exponent).
    Int(i64),
    /// Exact unsigned 64-bit integer (used losslessly for values in `(i64::MAX..=u64::MAX]`).
    Uint(u64),
    /// Finite IEEE-754 floating-point number.
    Float(f64),
    /// Decoded UTF-8 string.
    String(String),
    /// Ordered JSON array.
    Array(Vec<Self>),
    /// Sorted-key JSON object (`BTreeMap` preserves canonical key order).
    Object(BTreeMap<String, Self>),
}

impl JsonValue {
    /// Returns the inner map when this value is a JSON object.
    #[must_use]
    pub const fn as_object(&self) -> Option<&BTreeMap<String, Self>> {
        match self {
            Self::Object(map) => Some(map),
            _ => None,
        }
    }

    /// Returns the inner slice when this value is a JSON array.
    #[must_use]
    pub fn as_array(&self) -> Option<&[Self]> {
        match self {
            Self::Array(items) => Some(items.as_slice()),
            _ => None,
        }
    }

    /// Returns the inner string slice when this value is a JSON string.
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// Returns the boolean value when this value is a JSON boolean.
    #[must_use]
    pub const fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// Returns the exact integer when this value is a JSON integer fitting in `i64`.
    #[must_use]
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int(n) => Some(*n),
            Self::Uint(u) => i64::try_from(*u).ok(),
            _ => None,
        }
    }

    /// Returns the non-negative integer as `u64` when this value is a JSON integer in `0..=u64::MAX`.
    #[must_use]
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Int(n) => u64::try_from(*n).ok(),
            Self::Uint(u) => Some(*u),
            _ => None,
        }
    }

    /// Returns the non-negative integer as `usize` when it fits on the current target.
    #[must_use]
    pub fn as_usize(&self) -> Option<usize> {
        self.as_u64().and_then(|v| usize::try_from(v).ok())
    }

    /// Returns a finite `f64` from either a JSON integer or JSON float.
    #[must_use]
    #[expect(
        clippy::cast_precision_loss,
        reason = "JSON integers coerced to f64 follow IEEE-754 floating-point semantics"
    )]
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Int(n) => Some(*n as f64),
            Self::Uint(u) => Some(*u as f64),
            Self::Float(v) if v.is_finite() => Some(*v),
            _ => None,
        }
    }

    /// Returns `true` when this value is JSON `null`.
    #[must_use]
    pub const fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }
}

/// Parses a strict UTF-8 JSON document from `bytes`.
///
/// # Errors
/// Returns an invalid-format `VpackError` if `bytes` is not valid UTF-8,
/// contains syntax errors, trailing tokens, duplicate object keys, non-finite
/// numbers, or exceeds `MAX_JSON_DEPTH`.
pub fn parse_json_bytes(bytes: &[u8]) -> Result<JsonValue, VpackError> {
    let text = core::str::from_utf8(bytes)
        .map_err(|err| VpackError::invalid_format(format!("invalid UTF-8 in JSON: {err}")))?;
    parse_json_str(text)
}

/// Parses a strict JSON document from `input`.
///
/// # Errors
/// Returns an invalid-format `VpackError` on any RFC 8259 syntax violation,
/// duplicate object key, trailing tokens, or nesting deeper than `32`.
pub fn parse_json_str(input: &str) -> Result<JsonValue, VpackError> {
    let mut parser = Parser {
        src: input.as_bytes(),
        pos: 0,
    };
    parser.skip_ws();
    let value = parser.parse_value(0)?;
    parser.skip_ws();
    if parser.pos != parser.src.len() {
        return Err(VpackError::invalid_format(format!(
            "unexpected trailing byte at offset {}",
            parser.pos
        )));
    }
    Ok(value)
}

/// Serializes `value` as compact canonical JSON matching Python
/// `json.dumps(obj, sort_keys=True, separators=(",", ":"))`.
///
/// # Errors
/// Returns a non-finite `VpackError` if any `JsonValue::Float` is `NaN` or `Inf`.
pub fn write_canonical_json(value: &JsonValue) -> Result<String, VpackError> {
    let mut out = String::new();
    write_value(value, &mut out)?;
    Ok(out)
}

struct Parser<'a> {
    src: &'a [u8],
    pos: usize,
}

impl Parser<'_> {
    fn peek(&self) -> Option<u8> {
        self.src.get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonValue, VpackError> {
        if depth > MAX_JSON_DEPTH {
            return Err(VpackError::invalid_format(
                "JSON nesting exceeds maximum allowed depth",
            ));
        }
        self.skip_ws();
        let Some(b) = self.peek() else {
            return Err(VpackError::invalid_format("unexpected end of JSON input"));
        };
        match b {
            b'{' => self.parse_object(depth + 1),
            b'[' => self.parse_array(depth + 1),
            b'"' => self.parse_string().map(JsonValue::String),
            b't' => self.expect_literal(b"true", JsonValue::Bool(true)),
            b'f' => self.expect_literal(b"false", JsonValue::Bool(false)),
            b'n' => self.expect_literal(b"null", JsonValue::Null),
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => Err(VpackError::invalid_format(format!(
                "unexpected JSON token byte 0x{b:02x} at offset {}",
                self.pos
            ))),
        }
    }

    fn expect_literal(&mut self, lit: &[u8], value: JsonValue) -> Result<JsonValue, VpackError> {
        if self.src.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(value)
        } else {
            Err(VpackError::invalid_format(format!(
                "invalid JSON literal at offset {}",
                self.pos
            )))
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<JsonValue, VpackError> {
        self.pos += 1; // '{'
        self.skip_ws();
        let mut map = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(VpackError::invalid_format(format!(
                    "expected string key in JSON object at offset {}",
                    self.pos
                )));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(VpackError::invalid_format(format!(
                    "expected ':' after object key at offset {}",
                    self.pos
                )));
            }
            self.pos += 1;
            let val = self.parse_value(depth)?;
            if map.insert(key, val).is_some() {
                return Err(VpackError::invalid_format(
                    "duplicate key in JSON object header",
                ));
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(map));
                }
                _ => {
                    return Err(VpackError::invalid_format(format!(
                        "expected ',' or '}}' in JSON object at offset {}",
                        self.pos
                    )));
                }
            }
        }
    }

    fn parse_array(&mut self, depth: usize) -> Result<JsonValue, VpackError> {
        self.pos += 1; // '['
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            let val = self.parse_value(depth)?;
            items.push(val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => {
                    return Err(VpackError::invalid_format(format!(
                        "expected ',' or ']' in JSON array at offset {}",
                        self.pos
                    )));
                }
            }
        }
    }

    fn parse_string(&mut self) -> Result<String, VpackError> {
        self.pos += 1; // opening '"'
        let mut out = String::new();
        let mut chunk_start = self.pos;
        while let Some(b) = self.peek() {
            match b {
                b'"' => {
                    if chunk_start < self.pos {
                        let slice = core::str::from_utf8(&self.src[chunk_start..self.pos])
                            .map_err(|err| {
                                VpackError::invalid_format(format!(
                                    "invalid UTF-8 in string: {err}"
                                ))
                            })?;
                        out.push_str(slice);
                    }
                    self.pos += 1;
                    return Ok(out);
                }
                b'\\' => {
                    if chunk_start < self.pos {
                        let slice = core::str::from_utf8(&self.src[chunk_start..self.pos])
                            .map_err(|err| {
                                VpackError::invalid_format(format!(
                                    "invalid UTF-8 in string: {err}"
                                ))
                            })?;
                        out.push_str(slice);
                    }
                    self.pos += 1;
                    self.parse_escape(&mut out)?;
                    chunk_start = self.pos;
                }
                0x00..=0x1F => {
                    return Err(VpackError::invalid_format(format!(
                        "unescaped control character 0x{b:02x} in JSON string"
                    )));
                }
                _ => {
                    self.pos += 1;
                }
            }
        }
        Err(VpackError::invalid_format("unterminated JSON string"))
    }

    fn parse_escape(&mut self, out: &mut String) -> Result<(), VpackError> {
        let Some(esc) = self.peek() else {
            return Err(VpackError::invalid_format("unterminated JSON escape"));
        };
        self.pos += 1;
        match esc {
            b'"' => out.push('"'),
            b'\\' => out.push('\\'),
            b'/' => out.push('/'),
            b'b' => out.push('\u{0008}'),
            b'f' => out.push('\u{000C}'),
            b'n' => out.push('\n'),
            b'r' => out.push('\r'),
            b't' => out.push('\t'),
            b'u' => {
                let code = self.parse_hex4()?;
                if (0xD800..=0xDBFF).contains(&code) {
                    if self.src.get(self.pos..self.pos + 2) != Some(b"\\u") {
                        return Err(VpackError::invalid_format(
                            "unpaired UTF-16 high surrogate in JSON string",
                        ));
                    }
                    self.pos += 2;
                    let low = self.parse_hex4()?;
                    if !(0xDC00..=0xDFFF).contains(&low) {
                        return Err(VpackError::invalid_format(
                            "invalid UTF-16 low surrogate in JSON string",
                        ));
                    }
                    let combined =
                        0x10000 + ((u32::from(code) - 0xD800) << 10) + (u32::from(low) - 0xDC00);
                    let ch = char::from_u32(combined).ok_or_else(|| {
                        VpackError::invalid_format("invalid Unicode scalar in surrogate pair")
                    })?;
                    out.push(ch);
                } else {
                    let ch = char::from_u32(u32::from(code)).ok_or_else(|| {
                        VpackError::invalid_format("invalid Unicode scalar escape in JSON")
                    })?;
                    out.push(ch);
                }
            }
            _ => {
                return Err(VpackError::invalid_format(format!(
                    "unsupported JSON escape '\\{}'",
                    char::from(esc)
                )));
            }
        }
        Ok(())
    }

    fn parse_hex4(&mut self) -> Result<u16, VpackError> {
        let Some(bytes) = self.src.get(self.pos..self.pos + 4) else {
            return Err(VpackError::invalid_format("truncated \\uXXXX escape"));
        };
        self.pos += 4;
        let mut val = 0u16;
        for &b in bytes {
            let nibble = match b {
                b'0'..=b'9' => u16::from(b - b'0'),
                b'a'..=b'f' => u16::from(b - b'a' + 10),
                b'A'..=b'F' => u16::from(b - b'A' + 10),
                _ => {
                    return Err(VpackError::invalid_format(
                        "non-hex digit in \\uXXXX escape",
                    ));
                }
            };
            val = (val << 4) | nibble;
        }
        Ok(val)
    }

    fn parse_number(&mut self) -> Result<JsonValue, VpackError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
                if matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(VpackError::invalid_format(
                        "leading zero in JSON number is invalid",
                    ));
                }
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => {
                return Err(VpackError::invalid_format("expected digit in JSON number"));
            }
        }

        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(VpackError::invalid_format(
                    "expected fractional digit in JSON number",
                ));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(VpackError::invalid_format(
                    "expected exponent digit in JSON number",
                ));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }

        let slice = core::str::from_utf8(&self.src[start..self.pos]).map_err(|err| {
            VpackError::invalid_format(format!("invalid UTF-8 in JSON number: {err}"))
        })?;
        if !is_float {
            if let Ok(i) = slice.parse::<i64>() {
                return Ok(JsonValue::Int(i));
            }
            if !slice.starts_with('-')
                && let Ok(u) = slice.parse::<u64>()
            {
                return Ok(JsonValue::Uint(u));
            }
        }
        let f = parse_f64_json(slice)?;
        if !f.is_finite() {
            return Err(VpackError::non_finite(format!(
                "JSON number '{slice}' is not finite"
            )));
        }
        Ok(JsonValue::Float(f))
    }
}

/// Compact `#![no_std]` JSON float parser avoiding `core::num::dec2flt` bloat on `wasm32`.
#[cfg(any(target_arch = "wasm32", test))]
#[expect(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    reason = "self-contained zero-bloat decimal float parser with O(1) exponent bounds"
)]
fn parse_f64_compact(slice: &str) -> Result<f64, VpackError> {
    const POW10_EXACT: [f64; 23] = [
        1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16,
        1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
    ];
    let bytes = slice.as_bytes();
    if bytes.is_empty() {
        return Err(VpackError::invalid_format("empty JSON number"));
    }
    let mut pos = 0usize;
    let neg = if bytes[pos] == b'-' {
        pos += 1;
        true
    } else {
        false
    };
    let mut mant: u64 = 0;
    let mut sig_digits = 0usize;
    let mut dec_exp: i32 = 0;

    while pos < bytes.len() && bytes[pos].is_ascii_digit() {
        let d = u64::from(bytes[pos] - b'0');
        if sig_digits < 19 {
            if mant != 0 || d != 0 {
                mant = mant * 10 + d;
                sig_digits += 1;
            }
        } else {
            dec_exp = dec_exp.saturating_add(1);
        }
        pos += 1;
    }
    if pos < bytes.len() && bytes[pos] == b'.' {
        pos += 1;
        while pos < bytes.len() && bytes[pos].is_ascii_digit() {
            let d = u64::from(bytes[pos] - b'0');
            if sig_digits < 19 {
                if mant != 0 || d != 0 {
                    mant = mant * 10 + d;
                    sig_digits += 1;
                }
                dec_exp = dec_exp.saturating_sub(1);
            }
            pos += 1;
        }
    }
    if pos < bytes.len() && (bytes[pos] == b'e' || bytes[pos] == b'E') {
        pos += 1;
        let exp_neg = if pos < bytes.len() && bytes[pos] == b'-' {
            pos += 1;
            true
        } else {
            if pos < bytes.len() && bytes[pos] == b'+' {
                pos += 1;
            }
            false
        };
        let mut e_val: i32 = 0;
        while pos < bytes.len() && bytes[pos].is_ascii_digit() {
            e_val = e_val
                .saturating_mul(10)
                .saturating_add(i32::from(bytes[pos] - b'0'));
            pos += 1;
        }
        dec_exp = if exp_neg {
            dec_exp.saturating_sub(e_val)
        } else {
            dec_exp.saturating_add(e_val)
        };
    }
    if pos != bytes.len() {
        return Err(VpackError::invalid_format("trailing bytes in JSON float"));
    }
    if mant == 0 {
        return Ok(if neg { -0.0 } else { 0.0 });
    }
    if dec_exp > 309 {
        return Ok(if neg {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        });
    }
    if dec_exp < -350 {
        return Ok(if neg { -0.0 } else { 0.0 });
    }
    let mut val = mant as f64;
    if dec_exp > 0 {
        let mut e = dec_exp;
        while e >= 22 {
            val *= POW10_EXACT[22];
            e -= 22;
        }
        val *= POW10_EXACT[usize::try_from(e).unwrap_or(0)];
    } else if dec_exp < 0 {
        let mut e = dec_exp.saturating_neg();
        while e >= 22 {
            val /= POW10_EXACT[22];
            e -= 22;
        }
        val /= POW10_EXACT[usize::try_from(e).unwrap_or(0)];
    }
    Ok(if neg { -val } else { val })
}

#[cfg(target_arch = "wasm32")]
fn parse_f64_json(slice: &str) -> Result<f64, VpackError> {
    parse_f64_compact(slice)
}

#[cfg(not(target_arch = "wasm32"))]
fn parse_f64_json(slice: &str) -> Result<f64, VpackError> {
    slice
        .parse::<f64>()
        .map_err(|err| VpackError::invalid_format(format!("invalid JSON number '{slice}': {err}")))
}

/// Compact `#![no_std]` JSON float serializer avoiding `core::num::flt2dec` (`dragon`/`grisu`) on `wasm32`.
#[cfg(any(target_arch = "wasm32", test))]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "normalized scaled mantissa fits cleanly in u64"
)]
fn write_f64_compact(norm: f64, out: &mut String) {
    if norm == 0.0 {
        out.push_str("0.0");
        return;
    }
    let mut v = norm;
    if v < 0.0 {
        out.push('-');
        v = -v;
    }
    if (0.1..1e15).contains(&v) {
        let int_part = v as u64;
        let frac = v - (int_part as f64);
        let scaled = (frac * 1_000_000_000.0 + 0.5) as u64;
        if scaled >= 1_000_000_000 {
            let _ = write!(out, "{}.0", int_part + 1);
            return;
        }
        let _ = write!(out, "{int_part}.");
        if scaled == 0 {
            out.push('0');
            return;
        }
        let mut digits = [b'0'; 9];
        let mut rem = scaled;
        let mut i = 9usize;
        while i > 0 {
            i -= 1;
            digits[i] = b'0' + (rem % 10) as u8;
            rem /= 10;
        }
        let mut end = 9usize;
        while end > 1 && digits[end - 1] == b'0' {
            end -= 1;
        }
        for &ch in &digits[..end] {
            out.push(ch as char);
        }
    } else {
        let mut exp: i32 = 0;
        while v >= 10.0 {
            v /= 10.0;
            exp += 1;
        }
        while v < 1.0 && v > 0.0 {
            v *= 10.0;
            exp -= 1;
        }
        let scaled = (v * 1_000_000_000.0 + 0.5) as u64;
        let lead = scaled / 1_000_000_000;
        let frac = scaled % 1_000_000_000;
        let _ = write!(out, "{lead}.");
        if frac == 0 {
            out.push('0');
        } else {
            let mut digits = [b'0'; 9];
            let mut rem = frac;
            let mut i = 9usize;
            while i > 0 {
                i -= 1;
                digits[i] = b'0' + (rem % 10) as u8;
                rem /= 10;
            }
            let mut end = 9usize;
            while end > 1 && digits[end - 1] == b'0' {
                end -= 1;
            }
            for &ch in &digits[..end] {
                out.push(ch as char);
            }
        }
        let _ = write!(out, "e{exp}");
    }
}

fn write_value(value: &JsonValue, out: &mut String) -> Result<(), VpackError> {
    match value {
        JsonValue::Null => out.push_str("null"),
        JsonValue::Bool(true) => out.push_str("true"),
        JsonValue::Bool(false) => out.push_str("false"),
        JsonValue::Int(n) => {
            let _ = write!(out, "{n}");
        }
        JsonValue::Uint(u) => {
            let _ = write!(out, "{u}");
        }
        JsonValue::Float(v) => {
            if !v.is_finite() {
                return Err(VpackError::non_finite(
                    "cannot serialize non-finite float into JSON",
                ));
            }
            let norm = if *v == 0.0 { 0.0 } else { *v };
            #[cfg(target_arch = "wasm32")]
            write_f64_compact(norm, out);
            #[cfg(not(target_arch = "wasm32"))]
            {
                let start = out.len();
                let _ = write!(out, "{norm}");
                // Match Python float JSON rendering: always include a decimal point when neither '.' nor 'e' appears.
                if !out[start..].contains(['.', 'e', 'E']) {
                    out.push_str(".0");
                }
            }
        }
        JsonValue::String(s) => write_escaped_string(s, out),
        JsonValue::Array(items) => {
            out.push('[');
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                write_value(item, out)?;
            }
            out.push(']');
        }
        JsonValue::Object(map) => {
            out.push('{');
            for (idx, (k, v)) in map.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                write_escaped_string(k, out);
                out.push(':');
                write_value(v, out)?;
            }
            out.push('}');
        }
    }
    Ok(())
}

fn write_escaped_string(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{000C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

#[cfg(test)]
mod tests {
    use super::{JsonValue, parse_json_str, write_canonical_json};

    #[test]
    fn roundtrip_canonical_sorted_json() {
        let raw = r#"{"z":1,"a":"hi\n\"\\","flag":true,"nil":null,"arr":[1,2.5,-3],"nested":{"b":0,"a":1.0}}"#;
        let parsed = parse_json_str(raw).expect("valid json");
        let serialized = write_canonical_json(&parsed).expect("serialize");
        assert_eq!(
            serialized,
            r#"{"a":"hi\n\"\\","arr":[1,2.5,-3],"flag":true,"nested":{"a":1.0,"b":0},"nil":null,"z":1}"#
        );
        let reparsed = parse_json_str(&serialized).expect("reparse");
        assert_eq!(parsed, reparsed);
    }

    #[test]
    fn rejects_duplicate_keys_and_trailing_garbage() {
        let _ = parse_json_str(r#"{"a":1,"a":2}"#).unwrap_err();
        let _ = parse_json_str(r#"{"a":1} trailing"#).unwrap_err();
        let _ = parse_json_str(r#"{"a":01}"#).unwrap_err();
        let _ = write_canonical_json(&JsonValue::Float(f64::NAN)).unwrap_err();
    }

    #[test]
    fn lossless_u64_above_i64_max_roundtrip() {
        let high = (1u64 << 63) + 42;
        for &val in &[high, u64::MAX] {
            let json = alloc::format!(r#"{{"fwhtSeed":{val}}}"#);
            let parsed = parse_json_str(&json).expect("parse high u64");
            let obj = parsed.as_object().expect("object");
            assert_eq!(obj["fwhtSeed"], JsonValue::Uint(val));
            assert_eq!(obj["fwhtSeed"].as_u64(), Some(val));
            assert_eq!(obj["fwhtSeed"].as_i64(), None);
            let canonical = write_canonical_json(&parsed).expect("serialize high u64");
            assert_eq!(canonical, json);
        }
    }

    #[test]
    fn compact_f64_parse_and_format_match_ieee() {
        for &s in &[
            "0.0",
            "-0.0",
            "1e-12",
            "0.014992907468010398",
            "10000.0",
            "1.5",
            "0.75",
            "139.103515625",
            "3.0737899828190896e-05",
            "-1.25e6",
        ] {
            let a = super::parse_f64_compact(s).expect("parse compact");
            let b: f64 = s.parse().expect("parse std");
            assert!((a - b).abs() <= b.abs() * 1e-14 + 1e-300, "{s}: {a} vs {b}");
            let mut rendered = alloc::string::String::new();
            super::write_f64_compact(if a == 0.0 { 0.0 } else { a }, &mut rendered);
            let reparsed = super::parse_f64_compact(&rendered).expect("reparse compact");
            assert!(
                (reparsed - a).abs() <= a.abs() * 1e-8 + 1e-15,
                "{s} -> {rendered} -> {reparsed}"
            );
        }
        // Extreme exponents short-circuit in O(1) without DoS loops.
        assert!(
            super::parse_f64_compact("1e2000000000")
                .expect("huge pos exp")
                .is_infinite()
        );
        let neg_inf = super::parse_f64_compact("-1e2000000000").expect("huge neg exp");
        assert!(neg_inf.is_infinite() && neg_inf.is_sign_negative());
        let pos_z = super::parse_f64_compact("1e-2000000000").expect("tiny pos exp");
        assert_eq!(pos_z.to_bits(), 0.0_f64.to_bits());
        let neg_z = super::parse_f64_compact("-1e-2000000000").expect("tiny neg exp");
        assert_eq!(neg_z.to_bits(), (-0.0_f64).to_bits());
        let _err = parse_json_str(r#"{"x":1e2000000000}"#).unwrap_err();
    }
}
