//! Mockable I/O abstraction for safe file reading and fault-injection testing.
//!
//! Encapsulates filesystem access behind a private backend enum so callers can
//! test truncated reads, symlink rejection, and I/O failures deterministically
//! when the `test-util` feature is enabled.

// Rust guideline compliant 2026-02-21

use alloc::vec::Vec;

use crate::error::VpackError;

#[cfg(feature = "test-util")]
use alloc::collections::BTreeMap;
#[cfg(feature = "test-util")]
use alloc::format;
#[cfg(feature = "test-util")]
use alloc::string::String;
#[cfg(feature = "test-util")]
use alloc::sync::Arc;

/// Mockable file reader for loading `.vpack v3` and `ivf_mmap_v1` artifacts.
#[derive(Debug, Clone)]
pub struct IoReader {
    backend: IoBackend,
}

#[derive(Debug, Clone)]
enum IoBackend {
    #[cfg(feature = "std")]
    Native,
    #[cfg(feature = "test-util")]
    Mock(MockIoCtrl),
    Unavailable,
}

impl IoReader {
    /// Creates a no-op reader that fails closed with an unsupported error on reads.
    ///
    /// Available across all feature combinations (including `#![no_std]`) so
    /// callers can construct a placeholder reader without enabling `std`.
    #[must_use]
    pub const fn new_unavailable() -> Self {
        Self {
            backend: IoBackend::Unavailable,
        }
    }

    /// Creates a native filesystem reader (requires the `std` feature).
    #[cfg(feature = "std")]
    #[must_use]
    pub const fn new_native() -> Self {
        Self {
            backend: IoBackend::Native,
        }
    }

    /// Creates a mocked reader backed by an in-memory file map and fault table.
    #[cfg(feature = "test-util")]
    #[must_use]
    pub const fn new_mocked(ctrl: MockIoCtrl) -> Self {
        Self {
            backend: IoBackend::Mock(ctrl),
        }
    }

    /// Reads the entire regular file at `key_or_path`, rejecting symlinks.
    ///
    /// # Errors
    /// Returns an I/O or invalid-argument `VpackError` if the target is a
    /// symlink, is not a regular file, does not exist, or fails to read.
    pub fn read_all(&self, key_or_path: impl AsRef<str>) -> Result<Vec<u8>, VpackError> {
        let path_str = key_or_path.as_ref();
        match &self.backend {
            #[cfg(feature = "std")]
            IoBackend::Native => read_regular_file_native(std::path::Path::new(path_str)),
            #[cfg(feature = "test-util")]
            IoBackend::Mock(ctrl) => ctrl.read_all(path_str),
            IoBackend::Unavailable => {
                let _ = path_str;
                Err(VpackError::unsupported(
                    "I/O backend unavailable; use `new_native` (`std`) or `new_mocked` (`test-util`)",
                ))
            }
        }
    }
}

/// Reads a regular file safely via `std::fs`, rejecting symlinks and directories.
///
/// # Errors
/// Returns a `VpackError` if `path` is a symlink, not a regular file, or fails
/// to open or read.
#[cfg(feature = "std")]
pub fn read_regular_file_native(path: impl AsRef<std::path::Path>) -> Result<Vec<u8>, VpackError> {
    let p = path.as_ref();
    let meta = std::fs::symlink_metadata(p)?;
    if meta.file_type().is_symlink() {
        return Err(VpackError::invalid_argument(
            "container path must not be a symlink",
        ));
    }
    if !meta.file_type().is_file() {
        return Err(VpackError::invalid_argument(
            "container path must be a regular file",
        ));
    }
    Ok(std::fs::read(p)?)
}

/// Fault-injection modes supported by [`MockIoCtrl`].
#[cfg(feature = "test-util")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MockIoFault {
    /// Simulate a symlink-rejection failure.
    Symlink,
    /// Simulate an underlying OS read error (`EIO`).
    ReadError,
    /// Return a truncated prefix of `bytes` elements.
    TruncateTo(usize),
}

/// Immutable, thread-safe mock I/O fixture store for deterministic unit testing.
#[cfg(feature = "test-util")]
#[derive(Debug, Clone)]
pub struct MockIoCtrl {
    inner: Arc<MockIoState>,
}

#[cfg(feature = "test-util")]
#[derive(Debug)]
struct MockIoState {
    files: BTreeMap<String, Vec<u8>>,
    faults: BTreeMap<String, MockIoFault>,
}

#[cfg(feature = "test-util")]
impl MockIoCtrl {
    /// Starts a builder for a [`MockIoCtrl`] fixture store.
    #[must_use]
    pub fn builder() -> MockIoCtrlBuilder {
        MockIoCtrlBuilder {
            files: BTreeMap::new(),
            faults: BTreeMap::new(),
        }
    }

    fn read_all(&self, key: &str) -> Result<Vec<u8>, VpackError> {
        if let Some(fault) = self.inner.faults.get(key) {
            match *fault {
                MockIoFault::Symlink => {
                    return Err(VpackError::invalid_argument(
                        "mock container path rejected as symlink",
                    ));
                }
                MockIoFault::ReadError => {
                    return Err(VpackError::io(format!("mock EIO reading '{key}'")));
                }
                MockIoFault::TruncateTo(limit) => {
                    let bytes =
                        self.inner.files.get(key).ok_or_else(|| {
                            VpackError::io(format!("mock file '{key}' not found"))
                        })?;
                    let take = limit.min(bytes.len());
                    return Ok(bytes[..take].to_vec());
                }
            }
        }
        self.inner
            .files
            .get(key)
            .cloned()
            .ok_or_else(|| VpackError::io(format!("mock file '{key}' not found")))
    }
}

/// Builder for [`MockIoCtrl`] test fixtures.
#[cfg(feature = "test-util")]
#[derive(Debug, Clone)]
pub struct MockIoCtrlBuilder {
    files: BTreeMap<String, Vec<u8>>,
    faults: BTreeMap<String, MockIoFault>,
}

#[cfg(feature = "test-util")]
impl MockIoCtrlBuilder {
    /// Registers an in-memory file payload under `key`.
    #[must_use]
    pub fn file(mut self, key: impl Into<String>, bytes: Vec<u8>) -> Self {
        self.files.insert(key.into(), bytes);
        self
    }

    /// Registers a deterministic fault for reads targeting `key`.
    #[must_use]
    pub fn fault(mut self, key: impl Into<String>, fault: MockIoFault) -> Self {
        self.faults.insert(key.into(), fault);
        self
    }

    /// Finalizes the immutable [`MockIoCtrl`] handle.
    #[must_use]
    pub fn build(self) -> MockIoCtrl {
        MockIoCtrl {
            inner: Arc::new(MockIoState {
                files: self.files,
                faults: self.faults,
            }),
        }
    }
}

const fn assert_send_sync<T: Send + Sync>() {}
const _: () = assert_send_sync::<IoReader>();
#[cfg(feature = "test-util")]
const _: () = assert_send_sync::<MockIoCtrl>();
