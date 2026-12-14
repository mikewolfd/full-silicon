//! Zero-copy binary container parsers and writers for `.vpack v3` and `ivf_mmap_v1`.
//!
//! All section offsets, byte lengths, alignments, and pairwise non-overlap
//! invariants are verified fail-closed before exposing any typed slice view.

// Rust guideline compliant 2026-02-21

pub mod ivf_mmap;
pub mod view;
pub mod vpack_v3;
