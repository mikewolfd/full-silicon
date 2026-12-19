//! Pure-Rust zero-copy `.vpack v3`, `ivf_mmap_v1`, `FSBM0002`, `FSSP0002`, and `.fsq1` retrieval core.
//!
//! `vpack-core` compiles as `#![no_std]` with `alloc` and `#![forbid(unsafe_code)]`
//! by default (and `#![deny(unsafe_code)]` with optional SIMD features to isolate
//! bounds-checked `wasm32` `v128_load` intrinsics), sharing one memory-safe,
//! bit-exact container, dense/sparse scorer, tokenizer, and Tier-1 query encoder
//! core across native CPU and Safari-safe browser WASM targets.

// Rust guideline compliant 2026-02-21
#![no_std]
#![cfg_attr(
    not(any(feature = "wasm-simd", feature = "native-simd")),
    forbid(unsafe_code)
)]
#![cfg_attr(any(feature = "wasm-simd", feature = "native-simd"), deny(unsafe_code))]

extern crate alloc;

#[cfg(feature = "std")]
extern crate std;

pub mod codecs;
pub mod encoder;
pub mod error;
pub mod format;
pub mod fp16;
pub mod fwht;
pub mod io;
pub mod json;
pub mod math;
#[cfg(feature = "native-simd")]
pub mod native;
pub mod sha256;
pub mod simd_wasm;
pub mod sparse;
pub mod topk;

#[doc(inline)]
pub use codecs::cone::{CachedRotSigns, PreparedQuery, QueryConeProjMode};
#[doc(inline)]
pub use codecs::gw1b::Gw1bQueryMode;
#[doc(inline)]
pub use codecs::index::VpackIndex;
#[doc(inline)]
pub use codecs::ivf_rslm::{
    IVF_RSLM_MAGIC, IVF_RSLM_SCHEMA_VERSION, IvfRslmEngine, IvfRslmHeader, IvfRslmMetaView,
    compute_auto_nprobe,
};
#[doc(inline)]
pub use codecs::pq4d::BandQuicConfig;
#[doc(inline)]
pub use codecs::rerank::{Grouped9View, Packed10View, RerankView};
#[doc(inline)]
pub use codecs::split_osq::{SplitOsq4bIndex, StreamingSplitOsqBuilder};
#[cfg(feature = "starse")]
#[doc(inline)]
pub use encoder::starse::StarseEncoder;
#[cfg(feature = "query-enc")]
#[doc(inline)]
pub use encoder::transformer::Tier1Encoder;
#[doc(inline)]
pub use error::VpackError;
#[doc(inline)]
pub use format::fsq1::{
    FSQ1_MAGIC, FSQ1_SCHEMA_VERSION, Fsq1FfnMode, Fsq1HeadType, Fsq1Header, Fsq1NormPlacement,
    Fsq1NormType, Fsq1PoolMode, Fsq1PosType, Fsq1Quant, Fsq1StarseHeader, Fsq1TensorDesc,
    Fsq1TokenizerHeader, Fsq1TokenizerKind, Fsq1TransformerHeader, Fsq1View,
};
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
pub use sparse::bm25::{FSBM_V2_MAGIC, Fsbm2Index, tokenize_lexical};
#[doc(inline)]
pub use sparse::fssp2::{FSSP_V2_MAGIC, Fssp2Index, TaatScratch};
#[doc(inline)]
pub use sparse::fusion::fuse_tmm_cc;
#[doc(inline)]
pub use sparse::lut_max::{
    FSLUT_V1_MAGIC, SparseUpDocEncoder, StaticLutExpander, is_exact_identifier_query,
};
#[doc(inline)]
pub use sparse::tokenizer_bpe::{FSBPE_V1_MAGIC, ImplicitMergeBpe, gpt2_bytelevel_pretokenize_dfa};
#[doc(inline)]
pub use sparse::tokenizer_wp::{FSWP_V1_MAGIC, WordPieceConfig, WordPieceTokenizer};
#[doc(inline)]
pub use topk::{
    AllowBitset, MinTopK, OwnedAllowBitset, ScoreId, UNFILLED_SENTINEL_ID, UNFILLED_SENTINEL_SCORE,
    fill_non_finite_topk, is_better_hit,
};
