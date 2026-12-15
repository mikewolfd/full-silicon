//! Zero-copy `.vpack v3` (`RFVP0001`) container parser and writer.
//!
//! Supports all legacy `.vpack v3` codecs (`gw1b_fwht`, `pq4d_c16`, `e8_2b`,
//! `l5_r4`, `e8q_c4`) plus Wave-0 frozen additions: `osq_2b`, `osq_4b`,
//! canonical `rotMode`, `quantMode`, optional `pcaProjection`, and `dim % 32 == 0`
//! validation for structured rotations and projected spaces.

// Rust guideline compliant 2026-02-21

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::error::VpackError;
use crate::format::view::{
    ALIGN_64, AlignedBytes, align_up, cast_aligned_slice, read_le_u64, validate_non_overlapping,
};
use crate::fwht::{DEFAULT_FWHT_SEED, RotMode, validate_v3_dim};
use crate::json::{JsonValue, parse_json_bytes, write_canonical_json};
use crate::sha256::is_valid_prefixed_sha256;

/// Eight-byte `.vpack v3` magic header (`RFVP0001`).
pub const VPACK_V3_MAGIC: &[u8; 8] = b"RFVP0001";

/// Required `.vpack v3` `schemaVersion` string.
pub const VPACK_V3_SCHEMA_VERSION: &str = "3";

/// Sentinel missing vector index in `rid_to_vidx_u32` (`0xFFFFFFFF`).
pub const MISSING_VIDX: u32 = 0xFFFF_FFFF;

/// Default clip sigma for `osq_2b` matching `fast_search.codecs.osq.OSQ_2B_DEFAULT_CLIP_SIGMA`.
pub const OSQ_2B_DEFAULT_CLIP_SIGMA: f64 = 1.493;

/// Default clip sigma for `osq_4b` matching `fast_search.codecs.osq.OSQ_4B_DEFAULT_CLIP_SIGMA`.
pub const OSQ_4B_DEFAULT_CLIP_SIGMA: f64 = 2.514;

/// Number of `u32` words per 128D block for `l5_r4` (`11` words = `2.75 bpw`).
const L5_R4_WORDS_PER_128D: usize = 11;

/// Maximum header offset fixpoint iterations matching Python `write_vpack_v3`.
const HEADER_FIXPOINT_MAX_ITERS: usize = 8;

/// Supported `.vpack v3` codec identifiers (legacy + Wave-0 frozen OSQ codecs).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum VpackCodec {
    /// 1-bit sign-quantized FWHT (`codes_u32 [N, D/32]`, `norms_f16 [N]`).
    Gw1bFwht,
    /// 4D product quantization (`codes_u32 [N, D/32]`, `codebook_f32 [16, 4]`).
    Pq4dC16,
    /// Conway-Sloane E8 2.0-bit lattice (`codes_u32 [N, D/16]`, `scale_bias_f16 [N, 2]`).
    E8_2b,
    /// 32D L5-R4 lattice (`codes_u32 [N, 11*(D/128)]`, `scale_bias_f16 [N, 2]`).
    L5R4,
    /// Dense-only E8Q-C4 (`codes_u32 [N, D/64]`, `scale_bias_f16 [N, 2]`).
    E8qC4,
    /// Wave-0 frozen 2-bit odd scalar quantization (`codes [n_blocks, D/4, 32]`).
    Osq2b,
    /// Wave-0 frozen 4-bit odd scalar quantization (`codes [N, D/2]`).
    Osq4b,
}

impl VpackCodec {
    /// Parses a `.vpack v3` codec string identifier.
    ///
    /// # Errors
    /// Returns an invalid-format `VpackError` for unrecognized codec names.
    pub fn from_str_name(name: &str) -> Result<Self, VpackError> {
        match name {
            "gw1b_fwht" => Ok(Self::Gw1bFwht),
            "pq4d_c16" => Ok(Self::Pq4dC16),
            "e8_2b" => Ok(Self::E8_2b),
            "l5_r4" => Ok(Self::L5R4),
            "e8q_c4" => Ok(Self::E8qC4),
            "osq_2b" => Ok(Self::Osq2b),
            "osq_4b" => Ok(Self::Osq4b),
            other => Err(VpackError::invalid_format(format!(
                "unsupported vpack v3 codec '{other}'"
            ))),
        }
    }

    /// Returns the canonical wire name for JSON headers.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Gw1bFwht => "gw1b_fwht",
            Self::Pq4dC16 => "pq4d_c16",
            Self::E8_2b => "e8_2b",
            Self::L5R4 => "l5_r4",
            Self::E8qC4 => "e8q_c4",
            Self::Osq2b => "osq_2b",
            Self::Osq4b => "osq_4b",
        }
    }

    /// Returns `true` for the Wave-0 OSQ byte-packed codecs (`osq_2b`, `osq_4b`).
    #[must_use]
    pub const fn is_osq(self) -> bool {
        matches!(self, Self::Osq2b | Self::Osq4b)
    }
}

/// Canonical `.vpack v3` quantizer mode enum frozen in Wave 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
#[non_exhaustive]
pub enum QuantMode {
    /// Default odd-integer uniform Lloyd-Max / clipped OSQ.
    #[default]
    OsqUniform = 0,
    /// Unbiased conditional-normal 16-entry LUT at 4 b/dim (`fs-sh6e` Tier S0).
    Ntq4b = 1,
    /// Dead-zone entropy-constrained scalar quantizer (`fs-mkbo`).
    Ecsq4b = 2,
}

impl QuantMode {
    /// Parses a `.vpack v3` integer `quantMode` header field.
    ///
    /// # Errors
    /// Returns an invalid-format `VpackError` for values outside `0..=2`.
    pub fn from_u64(raw: u64) -> Result<Self, VpackError> {
        match raw {
            0 => Ok(Self::OsqUniform),
            1 => Ok(Self::Ntq4b),
            2 => Ok(Self::Ecsq4b),
            other => Err(VpackError::invalid_format(format!(
                "unknown vpack v3 quantMode {other}; expected one of 0, 1, 2"
            ))),
        }
    }

    /// Returns the wire integer discriminant.
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

/// OSQ binary code section layout declared by `osqCodeLayout`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OsqCodeLayout {
    /// 32-vector transposed `FastScan` blocks (`uint8[n_blocks, dim/4, 32]`) for `osq_2b`.
    Fastscan32,
    /// Wire-aligned 2-nibbles-per-byte layout (`uint8[n_vecs, dim/2]`) for `osq_4b`.
    NibblePacked,
}

impl OsqCodeLayout {
    /// Parses an `osqCodeLayout` string.
    ///
    /// # Errors
    /// Returns an invalid-format `VpackError` for unsupported layouts.
    pub fn from_str_name(name: &str) -> Result<Self, VpackError> {
        match name {
            "fastscan_32" => Ok(Self::Fastscan32),
            "nibble_packed" => Ok(Self::NibblePacked),
            other => Err(VpackError::invalid_format(format!(
                "unsupported osqCodeLayout '{other}'"
            ))),
        }
    }

    /// Returns the wire string name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fastscan32 => "fastscan_32",
            Self::NibblePacked => "nibble_packed",
        }
    }
}

/// Resource-ID storage layout declared by `ridLayout`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum RidLayout {
    /// Stores explicit `rid_offsets_u32`, `rids_u32`, and `rid_to_vidx_u32`.
    #[default]
    Explicit,
    /// Omits redundant `rids_u32` (and `rid_to_vidx_u32` when dense/non-empty).
    Identity,
}

impl RidLayout {
    /// Parses a `ridLayout` string.
    ///
    /// # Errors
    /// Returns an invalid-format `VpackError` for unknown layouts.
    pub fn from_str_name(name: &str) -> Result<Self, VpackError> {
        match name {
            "explicit" => Ok(Self::Explicit),
            "identity" => Ok(Self::Identity),
            other => Err(VpackError::invalid_format(format!(
                "unknown vpack v3 ridLayout '{other}'"
            ))),
        }
    }

    /// Returns the wire string name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Explicit => "explicit",
            Self::Identity => "identity",
        }
    }
}

/// Optional `l5_r4` companding mode declared by `l5CompandMode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum L5CompandMode {
    /// Uncompanded L5-R4.
    #[default]
    None,
    /// `dg_55_75` piecewise companding LUT.
    Dg55_75,
    /// `dg_65_75` piecewise companding LUT.
    Dg65_75,
}

impl L5CompandMode {
    /// Parses a `l5CompandMode` string matching Python `VALID_L5_R4_COMPAND_MODES`.
    ///
    /// # Errors
    /// Returns an invalid-format `VpackError` for unrecognized values.
    pub fn from_str_name(name: &str) -> Result<Self, VpackError> {
        match name {
            "none" => Ok(Self::None),
            "dg_55_75" => Ok(Self::Dg55_75),
            "dg_65_75" => Ok(Self::Dg65_75),
            other => Err(VpackError::invalid_format(format!(
                "unsupported l5CompandMode '{other}'"
            ))),
        }
    }

    /// Returns the wire string name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Dg55_75 => "dg_55_75",
            Self::Dg65_75 => "dg_65_75",
        }
    }
}

/// Packed Stage-2 refinement precision (`packed10` or `grouped9`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PackedRerankPrecision {
    /// 10-bit per-row packed refinement (`rerank_p10`).
    Packed10,
    /// 9-bit per-16D-group refinement (`rerank_g9`).
    Grouped9,
}

impl PackedRerankPrecision {
    /// Parses a `rerankPrecision` value.
    ///
    /// # Errors
    /// Returns an invalid-format `VpackError` for unknown precisions.
    pub fn from_str_name(name: &str) -> Result<Self, VpackError> {
        match name {
            "packed10" => Ok(Self::Packed10),
            "grouped9" => Ok(Self::Grouped9),
            other => Err(VpackError::invalid_format(format!(
                "unknown vpack rerankPrecision '{other}'"
            ))),
        }
    }

    /// Returns the section name (`rerank_p10` or `rerank_g9`).
    #[must_use]
    pub const fn section_name(self) -> &'static str {
        match self {
            Self::Packed10 => "rerank_p10",
            Self::Grouped9 => "rerank_g9",
        }
    }

    /// Returns the header SHA-256 digest key.
    #[must_use]
    pub const fn digest_key(self) -> &'static str {
        match self {
            Self::Packed10 => "packed10Sha256",
            Self::Grouped9 => "grouped9Sha256",
        }
    }

    /// Returns the sidecar filename suffix.
    #[must_use]
    pub const fn suffix(self) -> &'static str {
        match self {
            Self::Packed10 => "p10",
            Self::Grouped9 => "g9",
        }
    }

    /// Returns the exact bytes per vector row for `dim`.
    #[must_use]
    pub const fn bytes_per_row(self, dim: usize) -> usize {
        match self {
            Self::Packed10 => dim + dim / 4 + 2,
            Self::Grouped9 => dim + dim / 8 + 2 * (dim / 16),
        }
    }
}

/// Optional `pcaProjection` metadata frozen in Wave 0 (`fs-mkbo`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PcaProjectionHeader {
    /// Input embedding dimension before projection (e.g., `384`).
    pub input_dim: usize,
    /// Projected vector dimension matching `dimensions` (e.g., `192`).
    pub output_dim: usize,
    /// Section name storing `float32[input_dim]` corpus mean (default `"pca_mean_f32"`).
    pub mean_section: String,
    /// Section name storing `float16[input_dim, output_dim]` fused projection matrix (default `"pca_proj_f16"`).
    pub matrix_section: String,
    /// Confirms `scale_bias_f16[:, 1]` includes exact full-`input_dim` centered bias.
    pub full_norm_bias_included: bool,
}

/// Validated byte span for a named binary section inside `.vpack v3`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SectionSpan {
    /// Byte offset from the start of the container.
    pub offset: usize,
    /// Byte length declared in the JSON header.
    pub nbytes: usize,
}

/// Parsed and validated `.vpack v3` header metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct VpackV3Header {
    /// Codec identifier (`gw1b_fwht`, `pq4d_c16`, `e8_2b`, `l5_r4`, `e8q_c4`, `osq_2b`, `osq_4b`).
    pub codec: VpackCodec,
    /// Encoded vector dimension (`dimensions`).
    pub dim: usize,
    /// Total encoded vectors (`uniqueVectorCount`).
    pub unique_vector_count: usize,
    /// Total logical documents (`docCount`).
    pub doc_count: usize,
    /// Total mapped resource IDs (`mappedResourceCount`).
    pub mapped_resource_count: usize,
    /// Maximum mapped resource ID (`maxRid`).
    pub max_rid: usize,
    /// Deterministic FWHT / rotation seed (`fwhtSeed`).
    pub fwht_seed: u64,
    /// Canonical rotation mode (`rotMode`, default `0 = Fwht128x2`).
    pub rot_mode: RotMode,
    /// Canonical quantizer mode (`quantMode`, default `0 = OsqUniform`).
    pub quant_mode: QuantMode,
    /// RID storage layout (`explicit` or `identity`).
    pub rid_layout: RidLayout,
    /// Whether this container stores multi-vector documents (`doc_offsets_i32`).
    pub multi_vector: bool,
    /// Optional `l5_r4` companding mode.
    pub l5_compand_mode: L5CompandMode,
    /// Optional `vectorSpace` tag.
    pub vector_space: Option<String>,
    /// Optional `clipSigma` parameter for OSQ codecs.
    pub clip_sigma: Option<f64>,
    /// Optional `unbiased` flag for OSQ codecs (default `true` for OSQ).
    pub unbiased: bool,
    /// Optional `osqCodeLayout` for `osq_2b`/`osq_4b`.
    pub osq_code_layout: Option<OsqCodeLayout>,
    /// Optional `pcaProjection` metadata.
    pub pca_projection: Option<PcaProjectionHeader>,
    /// Optional `sigmaScale` when `sigma_u8` is present.
    pub sigma_scale: Option<f64>,
    /// Whether inline FP16 rerank vectors are stored inside the container.
    pub has_rerank_fp16: bool,
    /// Optional external rerank sidecar filename (basename only).
    pub rerank_sidecar: Option<String>,
    /// Optional external rerank sidecar SHA-256 digest.
    pub rerank_sidecar_sha256: Option<String>,
    /// Optional packed refinement precision (`packed10` or `grouped9`).
    pub rerank_precision: Option<PackedRerankPrecision>,
    /// Optional packed refinement digest (`packed10Sha256` / `grouped9Sha256`).
    pub packed_rerank_digest: Option<String>,
    /// Default Stage-2 rerank depth (`defaultRerankTopR`), if specified.
    pub default_rerank_top_r: Option<usize>,
    /// Validated byte spans for every declared section.
    pub sections: BTreeMap<String, SectionSpan>,
}

/// Zero-copy validated view over a `.vpack v3` (`RFVP0001`) byte buffer.
///
/// All magic bytes, JSON fields, section offsets, alignments, lengths, and
/// pairwise non-overlap invariants are verified in [`VpackV3View::parse`]
/// before returning `Ok`.
#[derive(Debug, Clone)]
pub struct VpackV3View<'a> {
    raw: &'a [u8],
    header: VpackV3Header,
    mu_f32: &'a [f32],
    codes_u32: Option<&'a [u32]>,
    codes_u8: Option<&'a [u8]>,
    norms_f16_bits: Option<&'a [u16]>,
    codebook_f32: Option<&'a [f32]>,
    scale_bias_f16_bits: Option<&'a [u16]>,
    doc_offsets_i32: Option<&'a [i32]>,
    rid_offsets_u32: &'a [u32],
    rids_u32: &'a [u32],
    rid_to_vidx_u32: &'a [u32],
    rerank_f16_bits: Option<&'a [u16]>,
    packed_rerank_bytes: Option<&'a [u8]>,
    sigma_u8: Option<&'a [u8]>,
    pca_mean_f32: Option<&'a [f32]>,
    pca_proj_f16_bits: Option<&'a [u16]>,
}

impl<'a> VpackV3View<'a> {
    /// Parses and validates a `.vpack v3` container in-place with zero copies.
    ///
    /// # Errors
    /// Returns a descriptive `VpackError` if the magic header, JSON schema,
    /// dimension/rotation rules, section bounds/alignments, section overlap
    /// sweep, or array monotonicity invariants fail.
    #[expect(
        clippy::too_many_lines,
        reason = "single-pass fail-closed container validator keeping all invariants co-located"
    )]
    pub fn parse(bytes: &'a [u8]) -> Result<Self, VpackError> {
        let min_prefix = VPACK_V3_MAGIC.len() + 8;
        if bytes.len() < min_prefix {
            return Err(VpackError::invalid_format(format!(
                "vpack v3 buffer truncated ({} bytes < {min_prefix})",
                bytes.len()
            )));
        }
        if &bytes[..8] != VPACK_V3_MAGIC {
            return Err(VpackError::invalid_format("invalid vpack v3 magic header"));
        }

        let header_len_u64 = read_le_u64(bytes, 8)?;
        let header_len = usize::try_from(header_len_u64).map_err(|err| {
            VpackError::bounds(format!("vpack v3 header_len exceeds usize: {err}"))
        })?;
        let header_end = min_prefix
            .checked_add(header_len)
            .ok_or_else(|| VpackError::bounds("vpack v3 header_end overflow"))?;
        if header_len == 0 || header_end > bytes.len() {
            return Err(VpackError::bounds(format!(
                "invalid vpack v3 header_len={header_len} for buffer size {}",
                bytes.len()
            )));
        }

        let json_val = parse_json_bytes(&bytes[min_prefix..header_end])?;
        let obj = json_val
            .as_object()
            .ok_or_else(|| VpackError::invalid_format("vpack v3 JSON header must be an object"))?;

        if obj.get("schemaVersion").and_then(JsonValue::as_str) != Some(VPACK_V3_SCHEMA_VERSION) {
            return Err(VpackError::invalid_format(
                "unsupported vpack v3 schemaVersion (expected \"3\")",
            ));
        }

        let codec_field = match obj.get("codec") {
            None => None,
            Some(v) => Some(v.as_str().ok_or_else(|| {
                VpackError::invalid_format("vpack v3 'codec' field must be a string")
            })?),
        };
        let mode_field = match obj.get("mode") {
            None => None,
            Some(v) => Some(v.as_str().ok_or_else(|| {
                VpackError::invalid_format("vpack v3 'mode' field must be a string")
            })?),
        };
        let codec_raw = match (codec_field, mode_field) {
            (Some(c), Some(m)) if c != m => {
                return Err(VpackError::invalid_format(format!(
                    "inconsistent codec '{c}' and mode '{m}' in vpack v3 header"
                )));
            }
            (Some(c), _) => c,
            (None, Some(m)) => m,
            (None, None) => {
                return Err(VpackError::invalid_format(
                    "missing vpack v3 'codec' or 'mode' field",
                ));
            }
        };
        let codec = VpackCodec::from_str_name(codec_raw)?;

        let rot_mode = match obj.get("rotMode") {
            None => RotMode::Fwht128x2,
            Some(v) => {
                let raw = v.as_u64().ok_or_else(|| {
                    VpackError::invalid_format("vpack v3 rotMode must be a non-negative integer")
                })?;
                RotMode::from_u64(raw)?
            }
        };

        let quant_mode = match obj.get("quantMode") {
            None => QuantMode::OsqUniform,
            Some(v) => {
                let raw = v.as_u64().ok_or_else(|| {
                    VpackError::invalid_format("vpack v3 quantMode must be a non-negative integer")
                })?;
                QuantMode::from_u64(raw)?
            }
        };

        if codec == VpackCodec::Osq2b && quant_mode != QuantMode::OsqUniform {
            return Err(VpackError::invalid_format(format!(
                "osq_2b requires quantMode=0 (osq_uniform), got {}",
                quant_mode.as_u8()
            )));
        }
        let pca_projection = parse_pca_header(obj)?;
        let dim = req_usize(obj, "dimensions", 1)?;
        validate_v3_dim(dim, rot_mode, pca_projection.is_some())?;
        if let Some(ref pca) = pca_projection
            && pca.output_dim != dim
        {
            return Err(VpackError::dim_mismatch(format!(
                "pcaProjection.outputDim ({}) != dimensions ({dim})",
                pca.output_dim
            )));
        }

        let n_vecs = req_usize(obj, "uniqueVectorCount", 0)?;
        let n_docs = if obj.contains_key("docCount") {
            req_usize(obj, "docCount", 0)?
        } else {
            n_vecs
        };
        let multi_vector_flag = match obj.get("multiVector") {
            None => None,
            Some(v) => Some(v.as_bool().ok_or_else(|| {
                VpackError::invalid_format("vpack v3 multiVector must be a boolean")
            })?),
        };
        if (codec == VpackCodec::E8qC4 || codec.is_osq())
            && (multi_vector_flag == Some(true) || n_docs != n_vecs)
        {
            return Err(VpackError::invalid_format(format!(
                "{} requires dense single-vector documents (multiVector=false, docCount==uniqueVectorCount)",
                codec.as_str()
            )));
        }

        let mapped_count = req_usize(obj, "mappedResourceCount", 0)?;
        let max_rid = req_usize(obj, "maxRid", 0)?;
        let n_clusters = if obj.contains_key("nClusters") {
            req_usize(obj, "nClusters", 0)?
        } else {
            0
        };
        if n_clusters != 0 {
            return Err(VpackError::unsupported(format!(
                "vpack v3 requires nClusters == 0, got {n_clusters}"
            )));
        }
        let fwht_seed = match obj.get("fwhtSeed") {
            None => DEFAULT_FWHT_SEED,
            Some(v) => v.as_u64().ok_or_else(|| {
                VpackError::invalid_format("vpack v3 fwhtSeed must be a non-negative integer")
            })?,
        };

        let vector_space = match obj.get("vectorSpace") {
            None => None,
            Some(v) => {
                let s = v.as_str().ok_or_else(|| {
                    VpackError::invalid_format("vpack v3 vectorSpace must be a non-empty string")
                })?;
                if s.trim().is_empty() {
                    return Err(VpackError::invalid_format(
                        "vpack v3 vectorSpace must be non-empty",
                    ));
                }
                Some(s.to_string())
            }
        };

        let l5_compand_mode = match obj.get("l5CompandMode") {
            None => L5CompandMode::None,
            Some(v) => {
                let raw = v.as_str().ok_or_else(|| {
                    VpackError::invalid_format("vpack v3 l5CompandMode must be a string")
                })?;
                let parsed = L5CompandMode::from_str_name(raw)?;
                if codec != VpackCodec::L5R4 && parsed != L5CompandMode::None {
                    return Err(VpackError::invalid_format(
                        "non-none l5CompandMode is only valid for l5_r4 codec",
                    ));
                }
                parsed
            }
        };

        let (clip_sigma, unbiased, osq_code_layout) = parse_osq_header_fields(obj, codec)?;

        let secs_obj = obj
            .get("sections")
            .and_then(JsonValue::as_object)
            .ok_or_else(|| {
                VpackError::invalid_format("vpack v3 header 'sections' must be an object")
            })?;

        let mut section_spans: BTreeMap<String, SectionSpan> = BTreeMap::new();
        let mut checked_names: BTreeSet<String> = BTreeSet::new();
        let mut intervals: Vec<(usize, usize, &str)> = Vec::new();

        // Pre-parse every declared section entry so bounds are known up front.
        for (sec_name, meta_val) in secs_obj {
            let meta = meta_val.as_object().ok_or_else(|| {
                VpackError::invalid_format(format!("vpack v3 section '{sec_name}' must be object"))
            })?;
            let offset = req_usize(meta, "offset", 0)?;
            let nbytes = req_usize(meta, "nbytes", 0)?;
            if offset < header_end {
                return Err(VpackError::bounds(format!(
                    "vpack v3 section '{sec_name}' offset {offset} overlaps header_end {header_end}"
                )));
            }
            let end = offset.checked_add(nbytes).ok_or_else(|| {
                VpackError::bounds(format!("vpack v3 section '{sec_name}' end overflow"))
            })?;
            if end > bytes.len() {
                return Err(VpackError::bounds(format!(
                    "vpack v3 section '{sec_name}' [{offset}, {end}) exceeds file len {}",
                    bytes.len()
                )));
            }
            section_spans.insert(sec_name.clone(), SectionSpan { offset, nbytes });
            if nbytes > 0 {
                intervals.push((offset, end, sec_name.as_str()));
            }
        }

        // Reject any overlapping byte intervals across ALL declared sections first.
        validate_non_overlapping(&mut intervals)?;

        let min_sec_align = if codec.is_osq() { ALIGN_64 } else { 1 };
        let mut require_section = |name: &str,
                                   expected_bytes: usize,
                                   dtype_align: usize|
         -> Result<SectionSpan, VpackError> {
            let span = section_spans.get(name).copied().ok_or_else(|| {
                VpackError::invalid_format(format!("vpack v3 missing required section '{name}'"))
            })?;
            if !checked_names.insert(name.to_string()) {
                return Err(VpackError::overlap(format!(
                    "vpack v3 section '{name}' is aliased across multiple logical roles"
                )));
            }
            if span.nbytes < expected_bytes {
                return Err(VpackError::bounds(format!(
                    "vpack v3 section '{name}' nbytes={} < expected={expected_bytes}",
                    span.nbytes
                )));
            }
            let align = dtype_align.max(min_sec_align);
            if align > 1 && span.offset % align != 0 {
                return Err(VpackError::alignment(format!(
                    "vpack v3 section '{name}' offset {} is not {align}-byte aligned",
                    span.offset
                )));
            }
            Ok(span)
        };

        // 1. Mean vector mu_f32
        let mu_span = require_section("mu_f32", checked_mul(dim, 4, "mu_f32")?, 4)?;
        let mu_f32 = cast_aligned_slice::<f32>(bytes, mu_span.offset, dim, 4, "mu_f32")?;
        if mu_f32.iter().any(|v| !v.is_finite()) {
            return Err(VpackError::non_finite(
                "vpack v3 mu_f32 contains non-finite values",
            ));
        }

        // 2. Optional PCA projection sections
        let (pca_mean_f32, pca_proj_f16_bits) = if let Some(ref pca) = pca_projection {
            let mean_bytes = checked_mul(pca.input_dim, 4, &pca.mean_section)?;
            let mean_span = require_section(&pca.mean_section, mean_bytes, 4)?;
            let mean_slice = cast_aligned_slice::<f32>(
                bytes,
                mean_span.offset,
                pca.input_dim,
                4,
                &pca.mean_section,
            )?;
            if mean_slice.iter().any(|v| !v.is_finite()) {
                return Err(VpackError::non_finite(
                    "vpack v3 pcaProjection mean section contains non-finite values",
                ));
            }
            let mat_elems = checked_mul(pca.input_dim, pca.output_dim, &pca.matrix_section)?;
            let mat_bytes = checked_mul(mat_elems, 2, &pca.matrix_section)?;
            let mat_span = require_section(&pca.matrix_section, mat_bytes, 2)?;
            let mat_slice = cast_aligned_slice::<u16>(
                bytes,
                mat_span.offset,
                mat_elems,
                2,
                &pca.matrix_section,
            )?;
            (Some(mean_slice), Some(mat_slice))
        } else {
            (None, None)
        };

        // 3. RID layout & offsets
        let rid_layout = match obj.get("ridLayout") {
            None => RidLayout::Explicit,
            Some(v) => {
                let s = v.as_str().ok_or_else(|| {
                    VpackError::invalid_format("vpack v3 ridLayout must be a string")
                })?;
                RidLayout::from_str_name(s)?
            }
        };
        let rid_offs_count = n_docs
            .checked_add(1)
            .ok_or_else(|| VpackError::bounds("docCount + 1 overflow"))?;
        let rid_offs_span = require_section(
            "rid_offsets_u32",
            checked_mul(rid_offs_count, 4, "rid_offsets_u32")?,
            4,
        )?;
        let has_spans = section_spans.contains_key("doc_offsets_i32");
        let dense_identity = rid_layout == RidLayout::Identity && n_docs > 0 && !has_spans;
        if rid_layout == RidLayout::Identity {
            let expected_max_rid = n_docs.saturating_sub(1);
            if mapped_count != n_docs
                || max_rid != expected_max_rid
                || multi_vector_flag != Some(has_spans)
                || (!has_spans && n_docs != n_vecs)
            {
                return Err(VpackError::invalid_format(
                    "inconsistent identity RID counts or document layout",
                ));
            }
            if section_spans.contains_key("rids_u32")
                || (dense_identity && section_spans.contains_key("rid_to_vidx_u32"))
            {
                return Err(VpackError::invalid_format(
                    "identity RID layout declares redundant RID sections",
                ));
            }
        }
        let rids_span = if rid_layout == RidLayout::Identity {
            rid_offs_span
        } else {
            require_section("rids_u32", checked_mul(mapped_count, 4, "rids_u32")?, 4)?
        };

        // 4. Codec-specific code and metadata sections
        let mut codes_u32: Option<&'a [u32]> = None;
        let mut codes_u8: Option<&'a [u8]> = None;
        let mut norms_f16_bits: Option<&'a [u16]> = None;
        let mut codebook_f32: Option<&'a [f32]> = None;
        let mut scale_bias_f16_bits: Option<&'a [u16]> = None;

        match codec {
            VpackCodec::Gw1bFwht => {
                let words = dim / 32;
                let total_words = checked_mul(n_vecs, words, "codes_u32")?;
                let sp =
                    require_section("codes_u32", checked_mul(total_words, 4, "codes_u32")?, 4)?;
                codes_u32 = Some(cast_aligned_slice::<u32>(
                    bytes,
                    sp.offset,
                    total_words,
                    4,
                    "codes_u32",
                )?);
                let nsp = require_section("norms_f16", checked_mul(n_vecs, 2, "norms_f16")?, 2)?;
                norms_f16_bits = Some(cast_aligned_slice::<u16>(
                    bytes,
                    nsp.offset,
                    n_vecs,
                    2,
                    "norms_f16",
                )?);
            }
            VpackCodec::Pq4dC16 => {
                let words = dim / 32;
                let total_words = checked_mul(n_vecs, words, "codes_u32")?;
                let sp =
                    require_section("codes_u32", checked_mul(total_words, 4, "codes_u32")?, 4)?;
                codes_u32 = Some(cast_aligned_slice::<u32>(
                    bytes,
                    sp.offset,
                    total_words,
                    4,
                    "codes_u32",
                )?);
                let cb_span = require_section("codebook_f32", 16 * 4 * 4, 4)?;
                let cb = cast_aligned_slice::<f32>(bytes, cb_span.offset, 64, 4, "codebook_f32")?;
                if cb.iter().any(|v| !v.is_finite()) {
                    return Err(VpackError::non_finite(
                        "vpack v3 codebook_f32 contains non-finite values",
                    ));
                }
                codebook_f32 = Some(cb);
                if section_spans.contains_key("scale_bias_f16") {
                    let sb_elems = checked_mul(n_vecs, 2, "scale_bias_f16")?;
                    let sb_span = require_section(
                        "scale_bias_f16",
                        checked_mul(sb_elems, 2, "scale_bias_f16")?,
                        2,
                    )?;
                    scale_bias_f16_bits = Some(cast_aligned_slice::<u16>(
                        bytes,
                        sb_span.offset,
                        sb_elems,
                        2,
                        "scale_bias_f16",
                    )?);
                }
            }
            VpackCodec::L5R4 => {
                if dim % 128 != 0 {
                    return Err(VpackError::dim_mismatch(format!(
                        "l5_r4 requires dim % 128 == 0, got {dim}"
                    )));
                }
                let words = (dim / 128) * L5_R4_WORDS_PER_128D;
                let total_words = checked_mul(n_vecs, words, "codes_u32")?;
                let sp =
                    require_section("codes_u32", checked_mul(total_words, 4, "codes_u32")?, 4)?;
                codes_u32 = Some(cast_aligned_slice::<u32>(
                    bytes,
                    sp.offset,
                    total_words,
                    4,
                    "codes_u32",
                )?);
                let sb_elems = checked_mul(n_vecs, 2, "scale_bias_f16")?;
                let sb_span = require_section(
                    "scale_bias_f16",
                    checked_mul(sb_elems, 2, "scale_bias_f16")?,
                    2,
                )?;
                scale_bias_f16_bits = Some(cast_aligned_slice::<u16>(
                    bytes,
                    sb_span.offset,
                    sb_elems,
                    2,
                    "scale_bias_f16",
                )?);
            }
            VpackCodec::E8_2b | VpackCodec::E8qC4 => {
                let word_divisor = if codec == VpackCodec::E8qC4 { 64 } else { 16 };
                if dim % word_divisor != 0 {
                    return Err(VpackError::dim_mismatch(format!(
                        "{} requires dim % {word_divisor} == 0, got {dim}",
                        codec.as_str()
                    )));
                }
                let words = dim / word_divisor;
                let total_words = checked_mul(n_vecs, words, "codes_u32")?;
                let expected_code_bytes = checked_mul(total_words, 4, "codes_u32")?;
                let sp = require_section("codes_u32", expected_code_bytes, 4)?;
                let sb_elems = checked_mul(n_vecs, 2, "scale_bias_f16")?;
                let expected_sb_bytes = checked_mul(sb_elems, 2, "scale_bias_f16")?;
                let sb_span = require_section("scale_bias_f16", expected_sb_bytes, 2)?;
                if codec == VpackCodec::E8qC4
                    && (sp.nbytes != expected_code_bytes
                        || sb_span.nbytes != expected_sb_bytes
                        || section_spans.contains_key("norms_f16")
                        || section_spans.contains_key("codebook_f32"))
                {
                    return Err(VpackError::invalid_format(
                        "e8q_c4 file has incompatible packed codes or metadata",
                    ));
                }
                codes_u32 = Some(cast_aligned_slice::<u32>(
                    bytes,
                    sp.offset,
                    total_words,
                    4,
                    "codes_u32",
                )?);
                scale_bias_f16_bits = Some(cast_aligned_slice::<u16>(
                    bytes,
                    sb_span.offset,
                    sb_elems,
                    2,
                    "scale_bias_f16",
                )?);
            }
            VpackCodec::Osq2b => {
                let n_blocks = n_vecs.div_ceil(32);
                let block_bytes = checked_mul(dim / 4, 32, "codes")?;
                let expected_bytes = checked_mul(n_blocks, block_bytes, "codes")?;
                let sp = require_section("codes", expected_bytes, 1)?;
                codes_u8 = Some(&bytes[sp.offset..sp.offset + expected_bytes]);
                let sb_elems = checked_mul(n_vecs, 2, "scale_bias_f16")?;
                let sb_span = require_section(
                    "scale_bias_f16",
                    checked_mul(sb_elems, 2, "scale_bias_f16")?,
                    2,
                )?;
                scale_bias_f16_bits = Some(cast_aligned_slice::<u16>(
                    bytes,
                    sb_span.offset,
                    sb_elems,
                    2,
                    "scale_bias_f16",
                )?);
            }
            VpackCodec::Osq4b => {
                let expected_bytes = checked_mul(n_vecs, dim / 2, "codes")?;
                let sp = require_section("codes", expected_bytes, 1)?;
                codes_u8 = Some(&bytes[sp.offset..sp.offset + expected_bytes]);
                let sb_elems = checked_mul(n_vecs, 2, "scale_bias_f16")?;
                let sb_span = require_section(
                    "scale_bias_f16",
                    checked_mul(sb_elems, 2, "scale_bias_f16")?,
                    2,
                )?;
                scale_bias_f16_bits = Some(cast_aligned_slice::<u16>(
                    bytes,
                    sb_span.offset,
                    sb_elems,
                    2,
                    "scale_bias_f16",
                )?);
            }
        }

        // 5. Optional doc_offsets_i32
        let doc_offs_span = if has_spans {
            if codec == VpackCodec::E8qC4 || codec.is_osq() {
                return Err(VpackError::invalid_format(format!(
                    "{} supports dense single-vector indexes only (doc_offsets_i32 disallowed)",
                    codec.as_str()
                )));
            }
            Some(require_section(
                "doc_offsets_i32",
                checked_mul(rid_offs_count, 4, "doc_offsets_i32")?,
                4,
            )?)
        } else {
            None
        };

        let share_spans = rid_layout == RidLayout::Identity
            && n_docs > 0
            && doc_offs_span.is_some()
            && !section_spans.contains_key("rid_to_vidx_u32");
        let rid_to_vidx_span = if dense_identity {
            rid_offs_span
        } else if let Some(dsp) = doc_offs_span.filter(|_| share_spans) {
            dsp
        } else {
            let count = max_rid
                .checked_add(1)
                .ok_or_else(|| VpackError::bounds("maxRid + 1 overflow"))?;
            require_section(
                "rid_to_vidx_u32",
                checked_mul(count, 4, "rid_to_vidx_u32")?,
                4,
            )?
        };

        // 6. Optional inline FP16 rerank ("rerank_f16" legacy or "rerank_fp16" Wave-0 OSQ).
        // When `pcaProjection` is present, Stage-2 rerank stores full `inputDim` vectors.
        let has_rr_legacy = section_spans.contains_key("rerank_f16");
        let has_rr_osq = section_spans.contains_key("rerank_fp16");
        if has_rr_legacy && has_rr_osq {
            return Err(VpackError::invalid_format(
                "vpack v3 declares both rerank_f16 and rerank_fp16 sections",
            ));
        }
        let rerank_f16_bits = if has_rr_legacy || has_rr_osq {
            let sec_name = if has_rr_legacy {
                "rerank_f16"
            } else {
                "rerank_fp16"
            };
            let rr_dim = pca_projection.as_ref().map_or(dim, |p| p.input_dim);
            let elems = checked_mul(n_vecs, rr_dim, sec_name)?;
            let expected_bytes = checked_mul(elems, 2, sec_name)?;
            let sp = require_section(sec_name, expected_bytes, 2)?;
            if sp.nbytes != expected_bytes {
                return Err(VpackError::invalid_format(format!(
                    "vpack v3 section '{sec_name}' length {} != expected {expected_bytes}",
                    sp.nbytes
                )));
            }
            Some(cast_aligned_slice::<u16>(
                bytes, sp.offset, elems, 2, sec_name,
            )?)
        } else {
            None
        };

        // 7. Optional sigma_u8 + sigmaScale
        let (sigma_u8, sigma_scale) = if section_spans.contains_key("sigma_u8") {
            if codec.is_osq() {
                return Err(VpackError::invalid_format(format!(
                    "{} does not support sigma_u8 section",
                    codec.as_str()
                )));
            }
            let sp = require_section("sigma_u8", n_docs, 1)?;
            if sp.nbytes != n_docs {
                return Err(VpackError::invalid_format(format!(
                    "sigma_u8 length {} != docCount {n_docs}",
                    sp.nbytes
                )));
            }
            let sc = obj
                .get("sigmaScale")
                .and_then(JsonValue::as_f64)
                .filter(|v| v.is_finite() && *v >= 0.0)
                .ok_or_else(|| {
                    VpackError::invalid_format("sigmaScale must be a finite float >= 0.0")
                })?;
            (Some(&bytes[sp.offset..sp.offset + n_docs]), Some(sc))
        } else {
            (None, None)
        };

        // 8. Optional packed10 / grouped9 refinement validation
        let rerank_sidecar = parse_optional_sidecar_name(obj)?;
        let rerank_sidecar_sha256 = match obj.get("rerankSidecarSha256") {
            None | Some(JsonValue::Null) => None,
            Some(v) => Some(
                v.as_str()
                    .ok_or_else(|| {
                        VpackError::invalid_format("rerankSidecarSha256 must be a string or null")
                    })?
                    .to_string(),
            ),
        };
        let has_rerank_fp16_explicit = match obj.get("hasRerankFp16") {
            None => None,
            Some(v) => Some(v.as_bool().ok_or_else(|| {
                VpackError::invalid_format("vpack v3 hasRerankFp16 must be a boolean")
            })?),
        };

        let (rerank_precision, packed_rerank_digest, packed_rerank_bytes) =
            parse_packed_refinement(
                obj,
                bytes,
                &section_spans,
                &mut require_section,
                codec,
                dim,
                n_vecs,
                n_docs,
                has_spans,
                multi_vector_flag,
                rerank_f16_bits.is_some(),
                has_rerank_fp16_explicit,
                rerank_sidecar.as_deref(),
                rerank_sidecar_sha256.as_deref(),
            )?;

        // 9. Bind & validate RID arrays and doc_offsets monotonicity
        let rid_offsets_u32 = cast_aligned_slice::<u32>(
            bytes,
            rid_offs_span.offset,
            rid_offs_count,
            4,
            "rid_offsets_u32",
        )?;
        let rids_u32 =
            cast_aligned_slice::<u32>(bytes, rids_span.offset, mapped_count, 4, "rids_u32")?;
        let rid_to_vidx_u32 = cast_aligned_slice::<u32>(
            bytes,
            rid_to_vidx_span.offset,
            max_rid + 1,
            4,
            "rid_to_vidx_u32",
        )?;

        if rid_offsets_u32[0] != 0
            || usize::try_from(rid_offsets_u32[n_docs]).ok() != Some(mapped_count)
        {
            return Err(VpackError::invalid_format(
                "vpack v3 rid_offsets_u32 endpoints invalid",
            ));
        }
        if rid_layout == RidLayout::Identity {
            if rid_offsets_u32.windows(2).any(|w| w[1] <= w[0]) {
                return Err(VpackError::invalid_format(
                    "identity RID offsets must strictly increase by 1",
                ));
            }
            if n_docs == 0 && rid_to_vidx_u32[0] != MISSING_VIDX {
                return Err(VpackError::invalid_format(
                    "invalid empty identity RID mapping",
                ));
            }
        } else if rid_offsets_u32.windows(2).any(|w| w[1] < w[0]) {
            return Err(VpackError::invalid_format(
                "vpack v3 rid_offsets_u32 must be monotonically non-decreasing",
            ));
        }

        let doc_offsets_i32 = if let Some(dsp) = doc_offs_span {
            let view =
                cast_aligned_slice::<i32>(bytes, dsp.offset, rid_offs_count, 4, "doc_offsets_i32")?;
            if view[0] != 0
                || usize::try_from(view[n_docs]).ok() != Some(n_vecs)
                || view.windows(2).any(|w| w[1] < w[0])
            {
                return Err(VpackError::invalid_format(
                    "vpack v3 doc_offsets_i32 endpoints or monotonicity invalid",
                ));
            }
            if share_spans && view.windows(2).any(|w| w[1] == w[0]) {
                return Err(VpackError::invalid_format(
                    "empty documents require an explicit identity RID reverse map",
                ));
            } else if rid_layout == RidLayout::Identity && !share_spans {
                for d_idx in 0..n_docs {
                    let start = view[d_idx];
                    let end = view[d_idx + 1];
                    let expected = if end == start {
                        MISSING_VIDX
                    } else {
                        u32::try_from(start).unwrap_or(MISSING_VIDX)
                    };
                    if rid_to_vidx_u32[d_idx] != expected {
                        return Err(VpackError::invalid_format(
                            "identity RID reverse map disagrees with document spans",
                        ));
                    }
                }
            }
            Some(view)
        } else {
            None
        };

        let default_rerank_top_r = match obj.get("defaultRerankTopR") {
            None | Some(JsonValue::Null) => None,
            Some(v) => Some(v.as_usize().filter(|&x| x > 0).ok_or_else(|| {
                VpackError::invalid_format("defaultRerankTopR must be a positive integer")
            })?),
        };

        let _ = checked_names;
        let header = VpackV3Header {
            codec,
            dim,
            unique_vector_count: n_vecs,
            doc_count: n_docs,
            mapped_resource_count: mapped_count,
            max_rid,
            fwht_seed,
            rot_mode,
            quant_mode,
            rid_layout,
            multi_vector: has_spans,
            l5_compand_mode,
            vector_space,
            clip_sigma,
            unbiased,
            osq_code_layout,
            pca_projection,
            sigma_scale,
            has_rerank_fp16: rerank_f16_bits.is_some(),
            rerank_sidecar,
            rerank_sidecar_sha256,
            rerank_precision,
            packed_rerank_digest,
            default_rerank_top_r,
            sections: section_spans,
        };

        Ok(Self {
            raw: bytes,
            header,
            mu_f32,
            codes_u32,
            codes_u8,
            norms_f16_bits,
            codebook_f32,
            scale_bias_f16_bits,
            doc_offsets_i32,
            rid_offsets_u32,
            rids_u32,
            rid_to_vidx_u32,
            rerank_f16_bits,
            packed_rerank_bytes,
            sigma_u8,
            pca_mean_f32,
            pca_proj_f16_bits,
        })
    }

    /// Returns parsed container header metadata.
    #[must_use]
    pub const fn header(&self) -> &VpackV3Header {
        &self.header
    }

    /// Returns the zero-copy `mu_f32` mean vector slice (`[dim]`).
    #[must_use]
    pub const fn mu_f32(&self) -> &'a [f32] {
        self.mu_f32
    }

    /// Returns the zero-copy `codes_u32` slice for legacy `u32`-word codecs.
    #[must_use]
    pub const fn codes_u32(&self) -> Option<&'a [u32]> {
        self.codes_u32
    }

    /// Returns the zero-copy `codes` byte slice for `osq_2b` and `osq_4b`.
    #[must_use]
    pub const fn codes_u8(&self) -> Option<&'a [u8]> {
        self.codes_u8
    }

    /// Returns the zero-copy `norms_f16` bit slice (`[uniqueVectorCount]`) for `gw1b_fwht`.
    #[must_use]
    pub const fn norms_f16_bits(&self) -> Option<&'a [u16]> {
        self.norms_f16_bits
    }

    /// Returns the zero-copy `codebook_f32` slice (`[16 * 4]`) for `pq4d_c16`.
    #[must_use]
    pub const fn codebook_f32(&self) -> Option<&'a [f32]> {
        self.codebook_f32
    }

    /// Returns the zero-copy `scale_bias_f16` bit slice (`[uniqueVectorCount * 2]`).
    #[must_use]
    pub const fn scale_bias_f16_bits(&self) -> Option<&'a [u16]> {
        self.scale_bias_f16_bits
    }

    /// Returns the zero-copy `doc_offsets_i32` slice (`[docCount + 1]`) for multi-vector packs.
    #[must_use]
    pub const fn doc_offsets_i32(&self) -> Option<&'a [i32]> {
        self.doc_offsets_i32
    }

    /// Returns the zero-copy `rid_offsets_u32` slice (`[docCount + 1]`).
    #[must_use]
    pub const fn rid_offsets_u32(&self) -> &'a [u32] {
        self.rid_offsets_u32
    }

    /// Returns the zero-copy `rids_u32` slice (`[mappedResourceCount]`).
    #[must_use]
    pub const fn rids_u32(&self) -> &'a [u32] {
        self.rids_u32
    }

    /// Returns the zero-copy `rid_to_vidx_u32` slice (`[maxRid + 1]`).
    #[must_use]
    pub const fn rid_to_vidx_u32(&self) -> &'a [u32] {
        self.rid_to_vidx_u32
    }

    /// Returns inline FP16 rerank bits (`[uniqueVectorCount * pcaProjection.inputDim]` when
    /// `pcaProjection` is present, otherwise `[uniqueVectorCount * dim]`), if present.
    #[must_use]
    pub const fn rerank_f16_bits(&self) -> Option<&'a [u16]> {
        self.rerank_f16_bits
    }

    /// Returns inline `packed10` or `grouped9` bytes, if present.
    #[must_use]
    pub const fn packed_rerank_bytes(&self) -> Option<&'a [u8]> {
        self.packed_rerank_bytes
    }

    /// Returns the optional `sigma_u8` residual scale slice (`[docCount]`).
    #[must_use]
    pub const fn sigma_u8(&self) -> Option<&'a [u8]> {
        self.sigma_u8
    }

    /// Returns the zero-copy PCA corpus mean vector (`float32[inputDim]`), if present.
    #[must_use]
    pub const fn pca_mean_f32(&self) -> Option<&'a [f32]> {
        self.pca_mean_f32
    }

    /// Returns the zero-copy PCA projection matrix (`float16[inputDim * outputDim]`), if present.
    #[must_use]
    pub const fn pca_proj_f16_bits(&self) -> Option<&'a [u16]> {
        self.pca_proj_f16_bits
    }

    /// Returns raw bytes of any declared section by `name`.
    #[must_use]
    pub fn section_bytes(&self, name: &str) -> Option<&'a [u8]> {
        let span = self.header.sections.get(name)?;
        self.raw.get(span.offset..span.offset + span.nbytes)
    }
}

/// Specification for serializing a valid 64-byte-aligned `.vpack v3` container.
#[derive(Debug, Clone)]
pub struct VpackV3WriteSpec<'a> {
    /// Target codec.
    pub codec: VpackCodec,
    /// Encoded vector dimension.
    pub dim: usize,
    /// Number of encoded vectors.
    pub unique_vector_count: usize,
    /// Number of logical documents (defaults to `unique_vector_count` when dense).
    pub doc_count: usize,
    /// FWHT / rotation seed (default `2026`).
    pub fwht_seed: u64,
    /// Canonical rotation mode (default `RotMode::Fwht128x2`).
    pub rot_mode: RotMode,
    /// Canonical quantizer mode (default `QuantMode::OsqUniform`).
    pub quant_mode: QuantMode,
    /// RID storage layout (`explicit` or `identity`).
    pub rid_layout: RidLayout,
    /// Optional `l5_r4` companding mode.
    pub l5_compand_mode: L5CompandMode,
    /// Optional `vectorSpace` tag.
    pub vector_space: Option<&'a str>,
    /// Optional OSQ `clipSigma` override.
    pub clip_sigma: Option<f64>,
    /// OSQ `unbiased` flag (default `true`).
    pub unbiased: bool,
    /// Optional `pcaProjection` metadata and section payloads.
    pub pca_projection: Option<(&'a PcaProjectionHeader, &'a [f32], &'a [u16])>,
    /// Required `mu_f32` vector (`[dim]`).
    pub mu_f32: &'a [f32],
    /// Required `codes_u32` for legacy codecs (`None` for `osq_2b`/`osq_4b`).
    pub codes_u32: Option<&'a [u32]>,
    /// Required `codes` byte slice for `osq_2b`/`osq_4b` (`None` for legacy codecs).
    pub codes_u8: Option<&'a [u8]>,
    /// Required `norms_f16` bits for `gw1b_fwht`.
    pub norms_f16_bits: Option<&'a [u16]>,
    /// Required `codebook_f32` (`[64]`) for `pq4d_c16`.
    pub codebook_f32: Option<&'a [f32]>,
    /// `scale_bias_f16` bits (`[unique_vector_count * 2]`).
    pub scale_bias_f16_bits: Option<&'a [u16]>,
    /// Optional multi-vector `doc_offsets_i32` (`[doc_count + 1]`).
    pub doc_offsets_i32: Option<&'a [i32]>,
    /// Optional inline FP16 rerank bits (`[unique_vector_count * pca_projection.input_dim]`
    /// when `pca_projection` is present, otherwise `[unique_vector_count * dim]`).
    pub rerank_f16_bits: Option<&'a [u16]>,
    /// Optional `sigma_u8` (`[doc_count]`) and `sigmaScale`.
    pub sigma_u8: Option<(&'a [u8], f64)>,
    /// Optional default rerank depth (`defaultRerankTopR`).
    pub default_rerank_top_r: Option<usize>,
    /// Model identifier metadata string.
    pub model_id: &'a str,
    /// Pack identifier metadata string.
    pub pack_id: &'a str,
    /// UTC ISO-8601 build timestamp (`builtAt`).
    pub built_at: &'a str,
}

/// Writes a 64-byte-aligned `.vpack v3` (`RFVP0001`) container into an aligned byte buffer.
///
/// Converges the canonical sorted-key JSON header offsets via fixpoint iteration
/// (up to 8 iterations) identically to Python `write_vpack_v3`, then validates
/// the generated container by parsing it back before returning.
///
/// # Errors
/// Returns a `VpackError` if any dimension, codec, rotation mode, slice length,
/// or finiteness invariant is violated.
#[expect(
    clippy::too_many_lines,
    reason = "complete .vpack v3 serializer covering legacy + Wave-0 OSQ/PCA/rotation schemas"
)]
pub fn write_vpack_v3(spec: &VpackV3WriteSpec<'_>) -> Result<AlignedBytes, VpackError> {
    let has_pca = spec.pca_projection.is_some();
    validate_v3_dim(spec.dim, spec.rot_mode, has_pca)?;
    if spec.mu_f32.len() != spec.dim || spec.mu_f32.iter().any(|v| !v.is_finite()) {
        return Err(VpackError::invalid_argument(
            "mu_f32 must be finite and have length == dim",
        ));
    }

    let n_vecs = spec.unique_vector_count;
    let n_docs = spec.doc_count;
    let multi = spec.doc_offsets_i32.is_some();
    if !multi && n_docs != n_vecs {
        return Err(VpackError::invalid_argument(
            "dense container requires doc_count == unique_vector_count",
        ));
    }
    if spec.codec == VpackCodec::Osq2b && spec.quant_mode != QuantMode::OsqUniform {
        return Err(VpackError::invalid_argument(
            "osq_2b requires quant_mode == OsqUniform",
        ));
    }
    if (spec.codec == VpackCodec::E8qC4 || spec.codec.is_osq()) && multi {
        return Err(VpackError::invalid_argument(format!(
            "{} supports dense containers only",
            spec.codec.as_str()
        )));
    }
    if spec.codec.is_osq() && spec.sigma_u8.is_some() {
        return Err(VpackError::invalid_argument(format!(
            "{} does not support sigma_u8",
            spec.codec.as_str()
        )));
    }

    // Build ordered section payloads matching Python `write_vpack_v3` ordering.
    let mut section_order: Vec<(String, Vec<u8>)> = Vec::new();
    let mut seen_sections: BTreeSet<String> = BTreeSet::new();
    let mut push_section = |name: String, payload: Vec<u8>| -> Result<(), VpackError> {
        if !seen_sections.insert(name.clone()) {
            return Err(VpackError::overlap(format!(
                "duplicate vpack v3 section name '{name}'"
            )));
        }
        section_order.push((name, payload));
        Ok(())
    };
    push_section("mu_f32".to_string(), slice_to_le_bytes_f32(spec.mu_f32))?;

    if let Some((pca_hdr, pca_mean, pca_proj)) = spec.pca_projection {
        if pca_hdr.output_dim != spec.dim
            || pca_hdr.input_dim == 0
            || pca_hdr.output_dim > pca_hdr.input_dim
        {
            return Err(VpackError::dim_mismatch(
                "pcaProjection requires 0 < output_dim <= input_dim and output_dim == dim",
            ));
        }
        if !pca_hdr.full_norm_bias_included {
            return Err(VpackError::invalid_argument(
                "pcaProjection requires fullNormBiasIncluded == true",
            ));
        }
        if pca_hdr.mean_section.is_empty() || pca_hdr.matrix_section.is_empty() {
            return Err(VpackError::invalid_argument(
                "pcaProjection section names must be non-empty",
            ));
        }
        if pca_hdr.mean_section == pca_hdr.matrix_section {
            return Err(VpackError::overlap(
                "pcaProjection meanSection and matrixSection must be distinct",
            ));
        }
        if pca_mean.len() != pca_hdr.input_dim || pca_mean.iter().any(|v| !v.is_finite()) {
            return Err(VpackError::invalid_argument(
                "pcaProjection mean must be finite with length input_dim",
            ));
        }
        let expected_proj = checked_mul(pca_hdr.input_dim, pca_hdr.output_dim, "pca_proj")?;
        if pca_proj.len() != expected_proj {
            return Err(VpackError::invalid_argument(
                "pcaProjection matrix length mismatch",
            ));
        }
        push_section(
            pca_hdr.mean_section.clone(),
            slice_to_le_bytes_f32(pca_mean),
        )?;
        push_section(
            pca_hdr.matrix_section.clone(),
            slice_to_le_bytes_u16(pca_proj),
        )?;
    }

    let expected_sb_elems = checked_mul(n_vecs, 2, "scale_bias_f16")?;
    match spec.codec {
        VpackCodec::Gw1bFwht => {
            if spec.dim % 32 != 0 {
                return Err(VpackError::dim_mismatch("gw1b_fwht requires dim % 32 == 0"));
            }
            let codes = spec
                .codes_u32
                .ok_or_else(|| VpackError::invalid_argument("gw1b_fwht requires codes_u32"))?;
            let norms = spec
                .norms_f16_bits
                .ok_or_else(|| VpackError::invalid_argument("gw1b_fwht requires norms_f16"))?;
            let expected_codes = checked_mul(n_vecs, spec.dim / 32, "codes_u32")?;
            if codes.len() != expected_codes || norms.len() != n_vecs {
                return Err(VpackError::invalid_argument(
                    "gw1b_fwht array length mismatch",
                ));
            }
            push_section("codes_u32".to_string(), slice_to_le_bytes_u32(codes))?;
            push_section("norms_f16".to_string(), slice_to_le_bytes_u16(norms))?;
        }
        VpackCodec::Pq4dC16 => {
            if spec.dim % 32 != 0 {
                return Err(VpackError::dim_mismatch("pq4d_c16 requires dim % 32 == 0"));
            }
            let codes = spec
                .codes_u32
                .ok_or_else(|| VpackError::invalid_argument("pq4d_c16 requires codes_u32"))?;
            let cb = spec
                .codebook_f32
                .ok_or_else(|| VpackError::invalid_argument("pq4d_c16 requires codebook_f32"))?;
            let expected_codes = checked_mul(n_vecs, spec.dim / 32, "codes_u32")?;
            if codes.len() != expected_codes || cb.len() != 64 || cb.iter().any(|v| !v.is_finite())
            {
                return Err(VpackError::invalid_argument(
                    "pq4d_c16 codes/codebook invalid",
                ));
            }
            push_section("codes_u32".to_string(), slice_to_le_bytes_u32(codes))?;
            push_section("codebook_f32".to_string(), slice_to_le_bytes_f32(cb))?;
            if let Some(sb) = spec.scale_bias_f16_bits {
                if sb.len() != expected_sb_elems {
                    return Err(VpackError::invalid_argument(
                        "scale_bias_f16 length mismatch",
                    ));
                }
                push_section("scale_bias_f16".to_string(), slice_to_le_bytes_u16(sb))?;
            }
        }
        VpackCodec::L5R4 | VpackCodec::E8_2b | VpackCodec::E8qC4 => {
            let codes = spec
                .codes_u32
                .ok_or_else(|| VpackError::invalid_argument("codec requires codes_u32"))?;
            let sb = spec
                .scale_bias_f16_bits
                .ok_or_else(|| VpackError::invalid_argument("codec requires scale_bias_f16"))?;
            let words_per_vec = match spec.codec {
                VpackCodec::L5R4 => {
                    if spec.dim % 128 != 0 {
                        return Err(VpackError::dim_mismatch("l5_r4 requires dim % 128 == 0"));
                    }
                    checked_mul(spec.dim / 128, L5_R4_WORDS_PER_128D, "l5_r4 words")?
                }
                VpackCodec::E8_2b => {
                    if spec.dim % 16 != 0 {
                        return Err(VpackError::dim_mismatch("e8_2b requires dim % 16 == 0"));
                    }
                    spec.dim / 16
                }
                VpackCodec::E8qC4 => {
                    if spec.dim % 64 != 0 {
                        return Err(VpackError::dim_mismatch("e8q_c4 requires dim % 64 == 0"));
                    }
                    spec.dim / 64
                }
                _ => unreachable!(),
            };
            let expected_codes = checked_mul(n_vecs, words_per_vec, "codes_u32")?;
            if codes.len() != expected_codes || sb.len() != expected_sb_elems {
                return Err(VpackError::invalid_argument(
                    "codes/scale_bias length mismatch",
                ));
            }
            push_section("codes_u32".to_string(), slice_to_le_bytes_u32(codes))?;
            push_section("scale_bias_f16".to_string(), slice_to_le_bytes_u16(sb))?;
        }
        VpackCodec::Osq2b | VpackCodec::Osq4b => {
            let codes = spec
                .codes_u8
                .ok_or_else(|| VpackError::invalid_argument("OSQ codec requires codes_u8"))?;
            let sb = spec
                .scale_bias_f16_bits
                .ok_or_else(|| VpackError::invalid_argument("OSQ codec requires scale_bias_f16"))?;
            let expected_bytes = if spec.codec == VpackCodec::Osq2b {
                let blk_bytes = checked_mul(spec.dim / 4, 32, "osq_2b block bytes")?;
                checked_mul(n_vecs.div_ceil(32), blk_bytes, "osq_2b codes")?
            } else {
                checked_mul(n_vecs, spec.dim / 2, "osq_4b codes")?
            };
            if codes.len() != expected_bytes || sb.len() != expected_sb_elems {
                return Err(VpackError::invalid_argument(
                    "OSQ codes/scale_bias length mismatch",
                ));
            }
            push_section("codes".to_string(), codes.to_vec())?;
            push_section("scale_bias_f16".to_string(), slice_to_le_bytes_u16(sb))?;
        }
    }

    if let Some(doc_offs) = spec.doc_offsets_i32 {
        let req_len = n_docs
            .checked_add(1)
            .ok_or_else(|| VpackError::bounds("doc_count + 1 overflow"))?;
        if doc_offs.len() != req_len
            || doc_offs[0] != 0
            || usize::try_from(doc_offs[n_docs]).ok() != Some(n_vecs)
            || doc_offs.windows(2).any(|w| w[1] < w[0])
        {
            return Err(VpackError::invalid_argument("invalid doc_offsets_i32"));
        }
        push_section(
            "doc_offsets_i32".to_string(),
            slice_to_le_bytes_i32(doc_offs),
        )?;
    }

    if let Some((sigma, sc)) = spec.sigma_u8 {
        if sigma.len() != n_docs || !sc.is_finite() || sc < 0.0 {
            return Err(VpackError::invalid_argument(
                "invalid sigma_u8 or sigmaScale",
            ));
        }
        push_section("sigma_u8".to_string(), sigma.to_vec())?;
    }

    if let Some(rr) = spec.rerank_f16_bits {
        let rr_dim = spec
            .pca_projection
            .map_or(spec.dim, |(pca_hdr, _, _)| pca_hdr.input_dim);
        let expected_rr = checked_mul(n_vecs, rr_dim, "rerank_f16")?;
        if rr.len() != expected_rr {
            return Err(VpackError::invalid_argument(
                "rerank_f16_bits length mismatch",
            ));
        }
        push_section("rerank_f16".to_string(), slice_to_le_bytes_u16(rr))?;
    }

    // Sequential default RIDs matching write_vpack_v3(rids_per_doc=None)
    let rid_offs_len = n_docs
        .checked_add(1)
        .ok_or_else(|| VpackError::bounds("doc_count + 1 overflow"))?;
    let mut rid_offsets = Vec::with_capacity(rid_offs_len);
    for i in 0..=n_docs {
        let v = u32::try_from(i)
            .map_err(|err| VpackError::bounds(format!("docCount exceeds u32 RID range: {err}")))?;
        rid_offsets.push(v);
    }
    let max_rid = n_docs.saturating_sub(1);
    push_section(
        "rid_offsets_u32".to_string(),
        slice_to_le_bytes_u32(&rid_offsets),
    )?;

    if spec.rid_layout == RidLayout::Explicit {
        push_section(
            "rids_u32".to_string(),
            slice_to_le_bytes_u32(&rid_offsets[..n_docs]),
        )?;
    }

    let rid_to_vidx_opt: Option<Vec<u32>> = if n_docs == 0 {
        Some(alloc::vec![MISSING_VIDX])
    } else if let Some(doc_offs) = spec.doc_offsets_i32 {
        let any_empty = doc_offs.windows(2).any(|w| w[1] == w[0]);
        if spec.rid_layout == RidLayout::Identity && !any_empty {
            None
        } else {
            let mut map = Vec::with_capacity(n_docs);
            for d_idx in 0..n_docs {
                if doc_offs[d_idx + 1] == doc_offs[d_idx] {
                    map.push(MISSING_VIDX);
                } else {
                    map.push(u32::try_from(doc_offs[d_idx]).unwrap_or(MISSING_VIDX));
                }
            }
            Some(map)
        }
    } else if spec.rid_layout == RidLayout::Identity {
        None
    } else {
        Some(rid_offsets[..n_docs].to_vec())
    };
    if let Some(ref map) = rid_to_vidx_opt {
        push_section("rid_to_vidx_u32".to_string(), slice_to_le_bytes_u32(map))?;
    }

    // Build base JSON header map
    let mut base = BTreeMap::new();
    base.insert(
        "recordType".to_string(),
        JsonValue::String("AtlasSemanticSidecar".to_string()),
    );
    base.insert(
        "schemaVersion".to_string(),
        JsonValue::String(VPACK_V3_SCHEMA_VERSION.to_string()),
    );
    base.insert(
        "packId".to_string(),
        JsonValue::String(spec.pack_id.to_string()),
    );
    base.insert(
        "packSha256".to_string(),
        JsonValue::String(format!("sha256:{}", "0".repeat(64))),
    );
    base.insert(
        "sourceManifestDigest".to_string(),
        JsonValue::String(format!("sha256:{}", "0".repeat(64))),
    );
    base.insert(
        "modelId".to_string(),
        JsonValue::String(spec.model_id.to_string()),
    );
    base.insert(
        "mode".to_string(),
        JsonValue::String(spec.codec.as_str().to_string()),
    );
    base.insert(
        "codec".to_string(),
        JsonValue::String(spec.codec.as_str().to_string()),
    );
    base.insert("dimensions".to_string(), JsonValue::Int(to_i64(spec.dim)?));
    base.insert(
        "uniqueVectorCount".to_string(),
        JsonValue::Int(to_i64(n_vecs)?),
    );
    base.insert("docCount".to_string(), JsonValue::Int(to_i64(n_docs)?));
    base.insert("multiVector".to_string(), JsonValue::Bool(multi));
    base.insert(
        "mappedResourceCount".to_string(),
        JsonValue::Int(to_i64(n_docs)?),
    );
    base.insert("maxRid".to_string(), JsonValue::Int(to_i64(max_rid)?));
    base.insert("nClusters".to_string(), JsonValue::Int(0));
    base.insert("fwhtSeed".to_string(), u64_to_json(spec.fwht_seed));
    base.insert(
        "hasRerankFp16".to_string(),
        JsonValue::Bool(spec.rerank_f16_bits.is_some()),
    );
    base.insert("rerankSidecar".to_string(), JsonValue::Null);
    base.insert("rerankSidecarSha256".to_string(), JsonValue::Null);
    base.insert(
        "builtAt".to_string(),
        JsonValue::String(spec.built_at.to_string()),
    );

    if let Some(top_r) = spec.default_rerank_top_r {
        base.insert(
            "defaultRerankTopR".to_string(),
            JsonValue::Int(to_i64(top_r)?),
        );
    }
    if spec.rid_layout == RidLayout::Identity {
        base.insert(
            "ridLayout".to_string(),
            JsonValue::String("identity".to_string()),
        );
    }
    if spec.rot_mode != RotMode::Fwht128x2 {
        base.insert(
            "rotMode".to_string(),
            JsonValue::Int(i64::from(spec.rot_mode.as_u8())),
        );
    }
    if spec.quant_mode != QuantMode::OsqUniform || spec.codec.is_osq() {
        base.insert(
            "quantMode".to_string(),
            JsonValue::Int(i64::from(spec.quant_mode.as_u8())),
        );
    }
    if spec.codec.is_osq() {
        let cs = spec
            .clip_sigma
            .unwrap_or(if spec.codec == VpackCodec::Osq2b {
                OSQ_2B_DEFAULT_CLIP_SIGMA
            } else {
                OSQ_4B_DEFAULT_CLIP_SIGMA
            });
        let layout = if spec.codec == VpackCodec::Osq2b {
            OsqCodeLayout::Fastscan32
        } else {
            OsqCodeLayout::NibblePacked
        };
        base.insert("clipSigma".to_string(), JsonValue::Float(cs));
        base.insert("unbiased".to_string(), JsonValue::Bool(spec.unbiased));
        base.insert(
            "osqCodeLayout".to_string(),
            JsonValue::String(layout.as_str().to_string()),
        );
    }
    if let Some((pca_hdr, _, _)) = spec.pca_projection {
        let mut pca_map = BTreeMap::new();
        pca_map.insert(
            "inputDim".to_string(),
            JsonValue::Int(to_i64(pca_hdr.input_dim)?),
        );
        pca_map.insert(
            "outputDim".to_string(),
            JsonValue::Int(to_i64(pca_hdr.output_dim)?),
        );
        pca_map.insert(
            "meanSection".to_string(),
            JsonValue::String(pca_hdr.mean_section.clone()),
        );
        pca_map.insert(
            "matrixSection".to_string(),
            JsonValue::String(pca_hdr.matrix_section.clone()),
        );
        pca_map.insert(
            "fullNormBiasIncluded".to_string(),
            JsonValue::Bool(pca_hdr.full_norm_bias_included),
        );
        base.insert("pcaProjection".to_string(), JsonValue::Object(pca_map));
    }
    if let Some(vs) = spec.vector_space {
        base.insert("vectorSpace".to_string(), JsonValue::String(vs.to_string()));
    }
    if spec.codec == VpackCodec::L5R4 && spec.l5_compand_mode != L5CompandMode::None {
        base.insert(
            "l5CompandMode".to_string(),
            JsonValue::String(spec.l5_compand_mode.as_str().to_string()),
        );
    }
    if let Some((_, sc)) = spec.sigma_u8 {
        base.insert("sigmaScale".to_string(), JsonValue::Float(sc));
    }

    // Converge 64B-aligned section offsets (matches Python write_vpack_v3 fixpoint loop)
    let mut sec_meta: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut header_bytes = Vec::new();
    let mut converged = false;
    for _ in 0..HEADER_FIXPOINT_MAX_ITERS {
        let mut secs_json = BTreeMap::new();
        for (name, &(off, nb)) in &sec_meta {
            let mut m = BTreeMap::new();
            m.insert("offset".to_string(), JsonValue::Int(to_i64(off)?));
            m.insert("nbytes".to_string(), JsonValue::Int(to_i64(nb)?));
            secs_json.insert(name.clone(), JsonValue::Object(m));
        }
        base.insert("sections".to_string(), JsonValue::Object(secs_json));
        header_bytes = write_canonical_json(&JsonValue::Object(base.clone()))?.into_bytes();

        let mut cursor = align_up(VPACK_V3_MAGIC.len() + 8 + header_bytes.len(), ALIGN_64)
            .ok_or_else(|| VpackError::bounds("vpack v3 header alignment overflow"))?;
        let mut new_meta = BTreeMap::new();
        for (name, payload) in &section_order {
            let off = align_up(cursor, ALIGN_64)
                .ok_or_else(|| VpackError::bounds("vpack v3 section offset overflow"))?;
            new_meta.insert(name.clone(), (off, payload.len()));
            cursor = off
                .checked_add(payload.len())
                .ok_or_else(|| VpackError::bounds("vpack v3 file size overflow"))?;
        }
        if new_meta == sec_meta {
            converged = true;
            break;
        }
        sec_meta = new_meta;
    }
    if !converged {
        return Err(VpackError::invalid_format(
            "vpack v3 header layout failed to converge within 8 iterations",
        ));
    }

    let header_prefix = VPACK_V3_MAGIC
        .len()
        .checked_add(8)
        .and_then(|n| n.checked_add(header_bytes.len()))
        .ok_or_else(|| VpackError::bounds("vpack v3 header prefix overflow"))?;
    let mut final_size = header_prefix;
    for &(off, nb) in sec_meta.values() {
        let end = off
            .checked_add(nb)
            .ok_or_else(|| VpackError::bounds("vpack v3 section end overflow"))?;
        if end > final_size {
            final_size = end;
        }
    }
    let mut out = Vec::with_capacity(final_size);
    out.extend_from_slice(VPACK_V3_MAGIC);
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    for (name, payload) in &section_order {
        let (off, _) = sec_meta[name];
        if off > out.len() {
            out.resize(off, 0u8);
        }
        out.extend_from_slice(payload);
    }

    let aligned = AlignedBytes::from_slice(&out);
    // Self-verify round-trip parse before returning.
    let _ = VpackV3View::parse(aligned.as_bytes())?;
    Ok(aligned)
}

fn parse_pca_header(
    obj: &BTreeMap<String, JsonValue>,
) -> Result<Option<PcaProjectionHeader>, VpackError> {
    let Some(val) = obj.get("pcaProjection") else {
        return Ok(None);
    };
    if val.is_null() {
        return Ok(None);
    }
    let map = val
        .as_object()
        .ok_or_else(|| VpackError::invalid_format("pcaProjection must be a JSON object"))?;
    let input_dim = req_usize(map, "inputDim", 1)?;
    let output_dim = req_usize(map, "outputDim", 1)?;
    if output_dim > input_dim {
        return Err(VpackError::dim_mismatch(format!(
            "pcaProjection.outputDim ({output_dim}) > inputDim ({input_dim})"
        )));
    }
    let mean_section = map
        .get("meanSection")
        .and_then(JsonValue::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| VpackError::invalid_format("pcaProjection.meanSection must be non-empty"))?
        .to_string();
    let matrix_section = map
        .get("matrixSection")
        .and_then(JsonValue::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| VpackError::invalid_format("pcaProjection.matrixSection must be non-empty"))?
        .to_string();
    if mean_section == matrix_section {
        return Err(VpackError::overlap(
            "pcaProjection.meanSection and matrixSection must be distinct",
        ));
    }
    let full_norm_bias_included = map
        .get("fullNormBiasIncluded")
        .and_then(JsonValue::as_bool)
        .ok_or_else(|| {
            VpackError::invalid_format("pcaProjection.fullNormBiasIncluded must be a boolean")
        })?;
    if !full_norm_bias_included {
        return Err(VpackError::invalid_format(
            "pcaProjection.fullNormBiasIncluded must be true",
        ));
    }
    Ok(Some(PcaProjectionHeader {
        input_dim,
        output_dim,
        mean_section,
        matrix_section,
        full_norm_bias_included,
    }))
}

fn parse_osq_header_fields(
    obj: &BTreeMap<String, JsonValue>,
    codec: VpackCodec,
) -> Result<(Option<f64>, bool, Option<OsqCodeLayout>), VpackError> {
    let clip_sigma = match obj.get("clipSigma") {
        None => {
            if codec == VpackCodec::Osq2b {
                Some(OSQ_2B_DEFAULT_CLIP_SIGMA)
            } else if codec == VpackCodec::Osq4b {
                Some(OSQ_4B_DEFAULT_CLIP_SIGMA)
            } else {
                None
            }
        }
        Some(v) => {
            let cs = v
                .as_f64()
                .filter(|x| x.is_finite() && *x > 0.0)
                .ok_or_else(|| {
                    VpackError::invalid_format("clipSigma must be a finite float > 0.0")
                })?;
            Some(cs)
        }
    };
    let unbiased = match obj.get("unbiased") {
        None => true,
        Some(v) => v
            .as_bool()
            .ok_or_else(|| VpackError::invalid_format("unbiased must be a boolean"))?,
    };
    let layout = match obj.get("osqCodeLayout") {
        None => {
            if codec.is_osq() {
                return Err(VpackError::invalid_format(format!(
                    "missing required osqCodeLayout for codec '{}'",
                    codec.as_str()
                )));
            }
            None
        }
        Some(v) => {
            let raw = v
                .as_str()
                .ok_or_else(|| VpackError::invalid_format("osqCodeLayout must be a string"))?;
            let parsed = OsqCodeLayout::from_str_name(raw)?;
            match (codec, parsed) {
                (VpackCodec::Osq2b, OsqCodeLayout::Fastscan32)
                | (VpackCodec::Osq4b, OsqCodeLayout::NibblePacked) => Some(parsed),
                _ => {
                    return Err(VpackError::invalid_format(format!(
                        "osqCodeLayout '{}' incompatible with codec '{}'",
                        parsed.as_str(),
                        codec.as_str()
                    )));
                }
            }
        }
    };
    Ok((clip_sigma, unbiased, layout))
}

fn parse_optional_sidecar_name(
    obj: &BTreeMap<String, JsonValue>,
) -> Result<Option<String>, VpackError> {
    let Some(val) = obj.get("rerankSidecar") else {
        return Ok(None);
    };
    if val.is_null() {
        return Ok(None);
    }
    let name = val
        .as_str()
        .ok_or_else(|| VpackError::invalid_format("rerankSidecar must be a string or null"))?;
    if name.is_empty()
        || name.trim() != name
        || name == "."
        || name == ".."
        || name.contains(['/', '\\', '\0'])
    {
        return Err(VpackError::invalid_format(format!(
            "invalid rerankSidecar basename '{name}'"
        )));
    }
    Ok(Some(name.to_string()))
}

type ParsedPackedRefinement<'a> = (
    Option<PackedRerankPrecision>,
    Option<String>,
    Option<&'a [u8]>,
);

#[expect(
    clippy::too_many_arguments,
    reason = "internal helper enforcing exact Python packed10/grouped9 cross-field invariants"
)]
fn parse_packed_refinement<'a, F>(
    obj: &BTreeMap<String, JsonValue>,
    bytes: &'a [u8],
    section_spans: &BTreeMap<String, SectionSpan>,
    require_section: &mut F,
    codec: VpackCodec,
    dim: usize,
    n_vecs: usize,
    n_docs: usize,
    has_spans: bool,
    multi_vector_flag: Option<bool>,
    has_inline_fp16: bool,
    has_rerank_fp16_explicit: Option<bool>,
    rerank_sidecar: Option<&str>,
    rerank_sidecar_sha256: Option<&str>,
) -> Result<ParsedPackedRefinement<'a>, VpackError>
where
    F: FnMut(&str, usize, usize) -> Result<SectionSpan, VpackError>,
{
    let precision = match obj.get("rerankPrecision") {
        None | Some(JsonValue::Null) => None,
        Some(v) => {
            let s = v
                .as_str()
                .ok_or_else(|| VpackError::invalid_format("rerankPrecision must be a string"))?;
            Some(PackedRerankPrecision::from_str_name(s)?)
        }
    };

    for candidate in [
        PackedRerankPrecision::Packed10,
        PackedRerankPrecision::Grouped9,
    ] {
        if precision != Some(candidate)
            && (section_spans.contains_key(candidate.section_name())
                || obj.contains_key(candidate.digest_key()))
        {
            return Err(VpackError::invalid_format(
                "inconsistent vpack packed refinement metadata",
            ));
        }
    }

    let Some(prec) = precision else {
        return Ok((None, None, None));
    };

    if codec != VpackCodec::Pq4dC16
        || (has_spans && prec != PackedRerankPrecision::Grouped9)
        || multi_vector_flag != Some(has_spans)
        || (!has_spans && n_docs != n_vecs)
        || has_inline_fp16
        || has_rerank_fp16_explicit != Some(false)
    {
        return Err(VpackError::invalid_format(
            "packed refinement requires compatible PQ4D metadata without FP16 refinement",
        ));
    }

    let digest = obj
        .get(prec.digest_key())
        .and_then(JsonValue::as_str)
        .filter(|s| is_valid_prefixed_sha256(s))
        .ok_or_else(|| VpackError::invalid_format("missing or invalid packed refinement digest"))?;

    let has_inline = section_spans.contains_key(prec.section_name());
    if has_inline == rerank_sidecar.is_some() {
        return Err(VpackError::invalid_format(
            "packed refinement requires exactly one inline or external payload",
        ));
    }

    if let Some(ext) = rerank_sidecar {
        let hex = digest.strip_prefix("sha256:").unwrap_or("");
        let expected_tail = format!(".{hex}.{}", prec.suffix());
        if !ext.ends_with(&expected_tail) || rerank_sidecar_sha256 != Some(digest) {
            return Err(VpackError::invalid_format(
                "invalid packed refinement sidecar identity",
            ));
        }
        return Ok((Some(prec), Some(digest.to_string()), None));
    }

    let expected_size = checked_mul(n_vecs, prec.bytes_per_row(dim), prec.section_name())?;
    let sp = require_section(prec.section_name(), expected_size, 2)?;
    if sp.nbytes != expected_size {
        return Err(VpackError::invalid_format(
            "incorrect packed refinement section length",
        ));
    }
    Ok((
        Some(prec),
        Some(digest.to_string()),
        Some(&bytes[sp.offset..sp.offset + expected_size]),
    ))
}

fn req_usize(
    map: &BTreeMap<String, JsonValue>,
    key: &str,
    min_val: usize,
) -> Result<usize, VpackError> {
    let val = map.get(key).and_then(JsonValue::as_usize).ok_or_else(|| {
        VpackError::invalid_format(format!(
            "vpack v3 field '{key}' must be an integer >= {min_val}"
        ))
    })?;
    if val < min_val {
        return Err(VpackError::invalid_format(format!(
            "vpack v3 field '{key}'={val} < {min_val}"
        )));
    }
    Ok(val)
}

fn checked_mul(a: usize, b: usize, label: &str) -> Result<usize, VpackError> {
    a.checked_mul(b)
        .ok_or_else(|| VpackError::bounds(format!("byte length overflow for '{label}'")))
}

fn to_i64(v: usize) -> Result<i64, VpackError> {
    i64::try_from(v).map_err(|err| VpackError::bounds(format!("integer exceeds i64 range: {err}")))
}

fn u64_to_json(v: u64) -> JsonValue {
    match i64::try_from(v) {
        Ok(n) => JsonValue::Int(n),
        Err(_) => JsonValue::Uint(v),
    }
}

fn slice_to_le_bytes_f32(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn slice_to_le_bytes_u32(vals: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn slice_to_le_bytes_i32(vals: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn slice_to_le_bytes_u16(vals: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

const fn assert_send_sync<T: Send + Sync>() {}
const _: () = assert_send_sync::<VpackV3Header>();
const _: () = assert_send_sync::<VpackV3View<'static>>();

#[cfg(test)]
mod tests {
    use alloc::string::ToString;
    use alloc::vec;

    use super::{
        L5CompandMode, OsqCodeLayout, PcaProjectionHeader, QuantMode, RidLayout, VpackCodec,
        VpackV3View, VpackV3WriteSpec, write_vpack_v3,
    };
    use crate::fwht::{DEFAULT_FWHT_SEED, RotMode};

    #[test]
    fn roundtrip_osq_4b_with_fused_pca_rot() {
        // Test OSQ-4b at 192D with rotMode=4 (fused_pca_rot) + pcaProjection (384 -> 192)
        let dim = 192;
        let in_dim = 384;
        let n_vecs = 5;
        let pca_hdr = PcaProjectionHeader {
            input_dim: in_dim,
            output_dim: dim,
            mean_section: "pca_mean_f32".to_string(),
            matrix_section: "pca_proj_f16".to_string(),
            full_norm_bias_included: true,
        };
        let pca_mean = vec![0.01_f32; in_dim];
        let pca_proj = vec![0x3C00_u16; in_dim * dim];
        let mu = vec![0.0_f32; dim];
        let codes = vec![0x5A_u8; n_vecs * (dim / 2)];
        let sb = vec![0x3C00_u16; n_vecs * 2];

        let spec = VpackV3WriteSpec {
            codec: VpackCodec::Osq4b,
            dim,
            unique_vector_count: n_vecs,
            doc_count: n_vecs,
            fwht_seed: DEFAULT_FWHT_SEED,
            rot_mode: RotMode::FusedPcaRot,
            quant_mode: QuantMode::Ecsq4b,
            rid_layout: RidLayout::Identity,
            l5_compand_mode: L5CompandMode::None,
            vector_space: Some("bge_small_192_pca"),
            clip_sigma: Some(2.514),
            unbiased: true,
            pca_projection: Some((&pca_hdr, &pca_mean, &pca_proj)),
            mu_f32: &mu,
            codes_u32: None,
            codes_u8: Some(&codes),
            norms_f16_bits: None,
            codebook_f32: None,
            scale_bias_f16_bits: Some(&sb),
            doc_offsets_i32: None,
            rerank_f16_bits: None,
            sigma_u8: None,
            default_rerank_top_r: Some(32),
            model_id: "bge-small",
            pack_id: "test-osq4b",
            built_at: "2026-12-14T00:00:00Z",
        };
        let buf = write_vpack_v3(&spec).expect("write osq4b");
        let view = VpackV3View::parse(buf.as_bytes()).expect("parse osq4b");
        assert_eq!(view.header().codec, VpackCodec::Osq4b);
        assert_eq!(view.header().rot_mode, RotMode::FusedPcaRot);
        assert_eq!(view.header().quant_mode, QuantMode::Ecsq4b);
        assert_eq!(
            view.header().osq_code_layout,
            Some(OsqCodeLayout::NibblePacked)
        );
        assert_eq!(view.codes_u8().expect("codes"), codes.as_slice());
        assert_eq!(view.pca_mean_f32().expect("pca mean"), pca_mean.as_slice());
        assert_eq!(
            view.pca_proj_f16_bits().expect("pca proj"),
            pca_proj.as_slice()
        );
        assert_eq!(view.rid_offsets_u32(), &[0, 1, 2, 3, 4, 5]);
        assert_eq!(view.rids_u32(), &[0, 1, 2, 3, 4]);
    }

    #[test]
    fn roundtrip_osq_2b_with_paley_h12() {
        // Test OSQ-2b at 384D with rotMode=2 (Paley H_12)
        let dim2 = 384;
        let n2 = 35; // 2 blocks of 32
        let mu2 = vec![0.0_f32; dim2];
        let codes2 = vec![0x33_u8; 2 * (dim2 / 4) * 32];
        let sb2 = vec![0x3C00_u16; n2 * 2];
        let spec2 = VpackV3WriteSpec {
            codec: VpackCodec::Osq2b,
            dim: dim2,
            unique_vector_count: n2,
            doc_count: n2,
            fwht_seed: DEFAULT_FWHT_SEED,
            rot_mode: RotMode::H12PaleyFwht,
            quant_mode: QuantMode::OsqUniform,
            rid_layout: RidLayout::Explicit,
            l5_compand_mode: L5CompandMode::None,
            vector_space: None,
            clip_sigma: None,
            unbiased: true,
            pca_projection: None,
            mu_f32: &mu2,
            codes_u32: None,
            codes_u8: Some(&codes2),
            norms_f16_bits: None,
            codebook_f32: None,
            scale_bias_f16_bits: Some(&sb2),
            doc_offsets_i32: None,
            rerank_f16_bits: None,
            sigma_u8: None,
            default_rerank_top_r: None,
            model_id: "test",
            pack_id: "test-osq2b",
            built_at: "2026-12-14T00:00:00Z",
        };
        let buf2 = write_vpack_v3(&spec2).expect("write osq2b");
        let view2 = VpackV3View::parse(buf2.as_bytes()).expect("parse osq2b");
        assert_eq!(view2.header().codec, VpackCodec::Osq2b);
        assert_eq!(view2.header().rot_mode, RotMode::H12PaleyFwht);
        assert_eq!(
            view2.header().osq_code_layout,
            Some(OsqCodeLayout::Fastscan32)
        );
        assert_eq!(view2.codes_u8().expect("codes"), codes2.as_slice());
    }

    #[test]
    fn rejects_overlapping_sections_and_reserved_rot_mode() {
        let mut bad_hdr = alloc::string::String::from(
            r#"{"codec":"gw1b_fwht","dimensions":128,"docCount":1,"fwhtSeed":2026,"mappedResourceCount":1,"maxRid":0,"mode":"gw1b_fwht","multiVector":false,"nClusters":0,"rotMode":0,"schemaVersion":"3","sections":{"codes_u32":{"nbytes":16,"offset":512},"mu_f32":{"nbytes":512,"offset":512},"norms_f16":{"nbytes":2,"offset":1088},"rid_offsets_u32":{"nbytes":8,"offset":1152},"rid_to_vidx_u32":{"nbytes":4,"offset":1216},"rids_u32":{"nbytes":4,"offset":1280}},"uniqueVectorCount":1}"#,
        );
        let mut raw = vec![0u8; 2048];
        raw[..8].copy_from_slice(b"RFVP0001");
        raw[8..16].copy_from_slice(&(bad_hdr.len() as u64).to_le_bytes());
        raw[16..16 + bad_hdr.len()].copy_from_slice(bad_hdr.as_bytes());
        let aligned = crate::format::view::AlignedBytes::from_slice(&raw);
        let err = VpackV3View::parse(aligned.as_bytes()).unwrap_err();
        assert!(err.is_overlap());

        // Replace rotMode:0 with rotMode:3 -> unsupported fail-closed.
        bad_hdr = bad_hdr.replace(r#""rotMode":0"#, r#""rotMode":3"#);
        let mut raw2 = vec![0u8; 2048];
        raw2[..8].copy_from_slice(b"RFVP0001");
        raw2[8..16].copy_from_slice(&(bad_hdr.len() as u64).to_le_bytes());
        raw2[16..16 + bad_hdr.len()].copy_from_slice(bad_hdr.as_bytes());
        let aligned2 = crate::format::view::AlignedBytes::from_slice(&raw2);
        let err2 = VpackV3View::parse(aligned2.as_bytes()).unwrap_err();
        assert!(err2.is_unsupported());
    }
}
