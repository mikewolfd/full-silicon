//! Canonical error types for `vpack-core` parsing, validation, and transforms.
//!
//! Errors follow a single canonical struct (`VpackError`) with an opaque
//! internal kind, human-readable message, classification predicates (`is_*`),
//! and optional `std::backtrace::Backtrace` capture when the `std` feature is
//! enabled.

// Rust guideline compliant 2026-02-21

use alloc::borrow::Cow;
use core::fmt::{self, Debug, Display, Formatter};

/// Internal failure classification kept private for forward compatibility.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ErrorKind {
    InvalidFormat,
    InvalidArgument,
    DimensionMismatch,
    NonFinite,
    Alignment,
    Bounds,
    Overlap,
    Unsupported,
    #[cfg_attr(
        not(any(feature = "std", feature = "test-util")),
        expect(
            dead_code,
            reason = "ErrorKind::Io stays present so public is_io() is invariant across additive features"
        )
    )]
    Io,
}

/// Canonical error returned by all fallible `vpack-core` operations.
///
/// Use the `is_*` predicates to branch on failure classes without coupling to
/// an exhaustive enum.
pub struct VpackError {
    kind: ErrorKind,
    message: Cow<'static, str>,
    #[cfg(feature = "std")]
    backtrace: std::backtrace::Backtrace,
}

impl VpackError {
    #[cold]
    #[inline(never)]
    fn from_cow(kind: ErrorKind, message: Cow<'static, str>) -> Self {
        Self {
            kind,
            message,
            #[cfg(feature = "std")]
            backtrace: std::backtrace::Backtrace::capture(),
        }
    }

    pub(crate) fn invalid_format(message: impl Into<Cow<'static, str>>) -> Self {
        Self::from_cow(ErrorKind::InvalidFormat, message.into())
    }

    pub(crate) fn invalid_argument(message: impl Into<Cow<'static, str>>) -> Self {
        Self::from_cow(ErrorKind::InvalidArgument, message.into())
    }

    pub(crate) fn dim_mismatch(message: impl Into<Cow<'static, str>>) -> Self {
        Self::from_cow(ErrorKind::DimensionMismatch, message.into())
    }

    pub(crate) fn non_finite(message: impl Into<Cow<'static, str>>) -> Self {
        Self::from_cow(ErrorKind::NonFinite, message.into())
    }

    pub(crate) fn alignment(message: impl Into<Cow<'static, str>>) -> Self {
        Self::from_cow(ErrorKind::Alignment, message.into())
    }

    pub(crate) fn bounds(message: impl Into<Cow<'static, str>>) -> Self {
        Self::from_cow(ErrorKind::Bounds, message.into())
    }

    pub(crate) fn overlap(message: impl Into<Cow<'static, str>>) -> Self {
        Self::from_cow(ErrorKind::Overlap, message.into())
    }

    pub(crate) fn unsupported(message: impl Into<Cow<'static, str>>) -> Self {
        Self::from_cow(ErrorKind::Unsupported, message.into())
    }

    #[cfg(any(feature = "std", feature = "test-util"))]
    pub(crate) fn io(message: impl Into<Cow<'static, str>>) -> Self {
        Self::from_cow(ErrorKind::Io, message.into())
    }

    /// Returns the diagnostic message describing why the operation failed.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }

    /// Returns `true` when the container header or payload format is malformed.
    #[must_use]
    pub const fn is_invalid_format(&self) -> bool {
        matches!(self.kind, ErrorKind::InvalidFormat)
    }

    /// Returns `true` when caller-supplied parameters violate a precondition.
    #[must_use]
    pub const fn is_invalid_argument(&self) -> bool {
        matches!(self.kind, ErrorKind::InvalidArgument)
    }

    /// Returns `true` when vector dimensions violate codec or rotation rules.
    #[must_use]
    pub const fn is_dim_mismatch(&self) -> bool {
        matches!(self.kind, ErrorKind::DimensionMismatch)
    }

    /// Returns `true` when a `NaN` or `Inf` value was rejected fail-closed.
    #[must_use]
    pub const fn is_non_finite(&self) -> bool {
        matches!(self.kind, ErrorKind::NonFinite)
    }

    /// Returns `true` when a binary section or buffer fails alignment checks.
    #[must_use]
    pub const fn is_alignment(&self) -> bool {
        matches!(self.kind, ErrorKind::Alignment)
    }

    /// Returns `true` when a section or offset exceeds buffer bounds.
    #[must_use]
    pub const fn is_bounds(&self) -> bool {
        matches!(self.kind, ErrorKind::Bounds)
    }

    /// Returns `true` when two declared binary sections overlap.
    #[must_use]
    pub const fn is_overlap(&self) -> bool {
        matches!(self.kind, ErrorKind::Overlap)
    }

    /// Returns `true` when a reserved or unsupported mode was encountered.
    #[must_use]
    pub const fn is_unsupported(&self) -> bool {
        matches!(self.kind, ErrorKind::Unsupported)
    }

    /// Returns `true` when an underlying I/O or mock I/O operation failed.
    #[must_use]
    pub const fn is_io(&self) -> bool {
        matches!(self.kind, ErrorKind::Io)
    }

    /// Returns the captured backtrace when the `std` feature is enabled.
    #[cfg(feature = "std")]
    pub const fn backtrace(&self) -> &std::backtrace::Backtrace {
        &self.backtrace
    }
}

impl Debug for VpackError {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("VpackError")
            .field("kind", &self.kind)
            .field("message", &self.message)
            .finish_non_exhaustive()
    }
}

impl Display for VpackError {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}: {}", self.kind, self.message)?;
        #[cfg(feature = "std")]
        {
            if self.backtrace.status() == std::backtrace::BacktraceStatus::Captured {
                write!(f, "\n{}", self.backtrace)?;
            }
        }
        Ok(())
    }
}

impl core::error::Error for VpackError {}

#[cfg(feature = "std")]
impl From<std::io::Error> for VpackError {
    fn from(err: std::io::Error) -> Self {
        Self::io(alloc::format!("I/O error: {err}"))
    }
}

const fn assert_send_sync<T: Send + Sync>() {}
const _: () = assert_send_sync::<VpackError>();
