//! Pure-Rust zero-copy `.vpack v3` & `ivf_mmap_v1` retrieval core.
//!
//! `vpack-core` compiles as `#![no_std]` with `alloc` and `#![forbid(unsafe_code)]`,
//! sharing one memory-safe, bit-exact container and rotation core across native
//! CPU, Python wheels, C FFI, and Safari-safe browser WASM targets.
//!
//! # Capabilities
//! - Zero-copy, bounds- and alignment-validated `.vpack v3` (`RFVP0001`) parser
//!   and writer supporting legacy codecs (`gw1b_fwht`, `pq4d_c16`, `e8_2b`,
//!   `l5_r4`, `e8q_c4`) and Wave-0 frozen `osq_2b`/`osq_4b`, `rotMode`,
//!   `quantMode`, and `pcaProjection` with zero `serde_json` dependency.
//! - Zero-copy `ivf_mmap_v1` (`FSIVFPQ1` / `FSIVFMS1`) shard reader and writer.
//! - Bit-exact `NumPy` `SeedSequence` + `PCG64` Rademacher signs, legacy
//!   `fwht128x2`, and `fs-tae7` `SGHAQuant` `S`-signed `Q_3` (`rotMode = 1`) and
//!   5-op QR-circulant Paley `H_12` (`rotMode = 2`) rotations.
//! - Deterministic `MinTopK` (`(-score, id)` tie-breaking, `NaN` skipping) and
//!   little-endian `u64` `AllowBitset` filtering.

// Rust guideline compliant 2026-02-21
#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

#[cfg(feature = "std")]
extern crate std;

pub mod error;
pub mod format;
pub mod fp16;
pub mod fwht;
pub mod io;
pub mod json;
pub mod sha256;
pub mod topk;

#[doc(inline)]
pub use error::VpackError;
#[doc(inline)]
pub use format::ivf_mmap::{
    IVF_MAXSIM_MAGIC, IVF_PQ4D_MAGIC, IVF_SCHEMA_VERSION, IvfDtype, IvfMaxSimManifest,
    IvfMaxSimView, IvfPq4dManifest, IvfPq4dView, IvfSectionMeta, ShardSectionInput, WrittenShard,
    write_aligned_shard, write_ivf_maxsim_manifest_json, write_ivf_pq4d_manifest_json,
};
#[doc(inline)]
pub use format::view::{ALIGN_64, AlignedBytes};
#[doc(inline)]
pub use format::vpack_v3::{
    L5CompandMode, MISSING_VIDX, OSQ_2B_DEFAULT_CLIP_SIGMA, OSQ_4B_DEFAULT_CLIP_SIGMA,
    OsqCodeLayout, PackedRerankPrecision, PcaProjectionHeader, QuantMode, RidLayout, SectionSpan,
    VPACK_V3_MAGIC, VPACK_V3_SCHEMA_VERSION, VpackCodec, VpackV3Header, VpackV3View,
    VpackV3WriteSpec, write_vpack_v3,
};
#[doc(inline)]
pub use fwht::{
    DEFAULT_FWHT_SEED, NumpyPcg64, RotMode, fwht128x2, fwht128x2_inverse_with_signs,
    fwht128x2_with_signs, make_fwht_signs, make_rotation_signs, rotate_h12_paley_fwht,
    rotate_h12_paley_fwht_inverse_with_signs, rotate_h12_paley_fwht_with_signs, rotate_q3_fwht,
    rotate_q3_fwht_inverse_with_signs, rotate_q3_fwht_with_signs, rotate_vectors, validate_v3_dim,
};
#[doc(inline)]
pub use io::IoReader;
#[doc(inline)]
pub use topk::{
    AllowBitset, MinTopK, OwnedAllowBitset, ScoreId, UNFILLED_SENTINEL_ID, UNFILLED_SENTINEL_SCORE,
    fill_non_finite_topk, is_better_hit,
};
