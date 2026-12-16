//! Sharded `IVF-RSLM` (`FSRSLM01`) metadata parser, auto-`nprobe`, and `delta_rad` cluster scanner.
//!
//! Implements Wave-2 `ivf_rslm.meta.bin` (`FSRSLM01`) parsing, `SereneDB`
//! auto-`nprobe` (`ceil(1.3 * log10(max(k, 10)) * sqrt(nlist))`), `fs-uwa1`
//! radial error compensation (`+(q @ c_hat) * delta_rad` with zero-norm sentinel
//! `sb[:, 0] == 0.0 && sb[:, 1] >= 4.0 -> 0.0`), and sub-block early stopping
//! for `osq_2b`, `osq_4b`, and `pq4d_c16` cluster payloads.

// Rust guideline compliant 2026-02-21

use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;

use crate::codecs::cone::{CachedRotSigns, l2_normalize_single};
use crate::codecs::osq::{
    NTQ_4B_CENTROIDS_I8, NTQ_4B_I8_SCALE, build_osq_2b_f32_lut, quantize_osq_query_i8,
};
use crate::codecs::pq4d::{build_pq4d_f32_lut, eval_pq4d_raw_dot_packed, quantize_pq4d_lut};
use crate::error::VpackError;
use crate::format::ivf_mmap::IvfPq4dView;
use crate::format::view::{
    ALIGN_64, AlignedBytes, align_up, cast_aligned_slice, checked_add_len, checked_mul_len,
    parse_sections_json, read_le_u64, u64_to_usize,
};
use crate::format::vpack_v3::{PcaProjectionHeader, QuantMode, SectionSpan, VpackCodec};
use crate::fp16::f16_bits_to_f32;
use crate::fwht::{
    DEFAULT_FWHT_SEED, RotMode, fwht128x2_with_signs, rotate_h12_paley_fwht_with_signs,
    rotate_q3_fwht_with_signs, validate_v3_dim,
};
use crate::json::{JsonValue, parse_json_bytes, write_canonical_json};
use crate::math::{ceil_nonneg_to_usize, log10_f64, sqrt_f64};
use crate::simd_wasm::{dot_f32, dot_f32_f16, fastscan_block32_u8, ntq_4b_dot_i8, osq_4b_dot_i8};
use crate::topk::{
    AllowBitset, MinTopK, UNFILLED_SENTINEL_ID, UNFILLED_SENTINEL_SCORE, fill_non_finite_topk,
    is_better_hit,
};

/// Eight-byte magic header for `ivf_rslm.meta.bin` (`FSRSLM01`).
pub const IVF_RSLM_MAGIC: &[u8; 8] = b"FSRSLM01";

/// Required `schemaVersion` for `FSRSLM01` metadata files.
pub const IVF_RSLM_SCHEMA_VERSION: &str = "1";

/// `fs-uwa1` zero-norm sentinel threshold stored in `slot_scale_bias_f16[:, 1]`.
pub const DELTA_RAD_ZERO_NORM_SENTINEL: f32 = 4.0_f32;

/// Default `SereneDB` auto-`nprobe` coefficient (`fs-kfdo` Part B).
pub const DEFAULT_AUTO_NPROBE_COEFF: f64 = 1.3_f64;

/// Computes `SereneDB` adaptive `nprobe = ceil(1.3 * log10(max(k, 10)) * sqrt(nlist))`.
///
/// Clamped to `[1, nlist]` (or `0` when `nlist == 0`), and additionally capped
/// by `max_nprobe` whenever `max_nprobe > 0`.
#[must_use]
pub fn compute_auto_nprobe(top_k: usize, nlist: usize, max_nprobe: usize) -> usize {
    if nlist == 0 {
        return 0;
    }
    let k_eff = top_k.max(10);
    #[expect(
        clippy::cast_precision_loss,
        reason = "top_k and nlist are index counts well within f64 exact integer range"
    )]
    let raw = DEFAULT_AUTO_NPROBE_COEFF * log10_f64(k_eff as f64) * sqrt_f64(nlist as f64);
    let mut np = ceil_nonneg_to_usize(raw).clamp(1, nlist);
    if max_nprobe > 0 {
        np = np.min(max_nprobe);
    }
    np
}

/// Applies `fs-uwa1` radial-compensated slot finalization with zero-norm sentinel protection.
///
/// When `radial_comp == true`, honors `sb0 == 0.0 && sb1 >= 4.0 -> 0.0` and
/// returns `(list_bias + coarse_sim * sb1) + sb0 * dot`.
/// When `radial_comp == false`, honors legacy `sb1 > 0.0 -> 0.0` and returns
/// `(list_bias + sb1) + sb0 * dot`.
#[inline]
#[must_use]
pub fn finalize_ivf_slot_score(
    dot: f32,
    sb0: f32,
    sb1: f32,
    list_bias: f32,
    coarse_sim: f32,
    radial_comp: bool,
) -> f32 {
    if radial_comp {
        if sb0 == 0.0_f32 && sb1 >= DELTA_RAD_ZERO_NORM_SENTINEL {
            return 0.0_f32;
        }
        (list_bias + coarse_sim * sb1) + sb0 * dot
    } else {
        if sb1 > 0.0_f32 {
            return 0.0_f32;
        }
        (list_bias + sb1) + sb0 * dot
    }
}

/// Centroid storage precision inside `FSRSLM01`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CentroidStorage<'a> {
    /// `float16[nlist, centroid_dim]` stored as little-endian `u16` bit patterns.
    F16(&'a [u16]),
    /// `float32[nlist, centroid_dim]`.
    F32(&'a [f32]),
}

/// Parsed metadata header for `ivf_rslm.meta.bin` (`FSRSLM01`).
#[derive(Debug, Clone, PartialEq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "mirrors frozen FSRSLM01 JSON boolean flags (residualMuC, radialComp, radialSort, pca centered/l2)"
)]
pub struct IvfRslmHeader {
    /// Encoded vector dimension inside cluster payloads.
    pub dim: usize,
    /// Query input dimension before optional PCA projection.
    pub input_dim: usize,
    /// Dimension of stored coarse centroids (`input_dim` or `dim`).
    pub centroid_dim: usize,
    /// Total documents indexed across all clusters.
    pub num_docs: usize,
    /// Number of IVF coarse clusters.
    pub nlist: usize,
    /// Cluster payload codec (`Osq2b`, `Osq4b`, or `Pq4dC16`).
    pub codec: VpackCodec,
    /// Canonical rotation mode (`0, 1, 2, 4`).
    pub rot_mode: RotMode,
    /// Canonical quantizer mode (`0, 1, 2`).
    pub quant_mode: QuantMode,
    /// Deterministic rotation seed.
    pub fwht_seed: u64,
    /// Whether per-list `mu_c` residual quantization is enabled.
    pub residual_mu_c: bool,
    /// Whether `fs-uwa1` radial error compensation (`delta_rad` in `sb[:, 1]`) is active.
    pub radial_comp: bool,
    /// Whether cluster rows are sorted in descending radial norm order.
    pub radial_sort: bool,
    /// Sub-block granularity (`32`).
    pub sub_block_size: usize,
    /// Optional PCA projection metadata.
    pub pca_projection: Option<PcaProjectionHeader>,
    /// Whether `pca_mean_f32` is subtracted before PCA matrix multiply (`true` default).
    pub pca_centered: bool,
    /// Whether PCA-projected query vectors are L2-normalized (`false` default).
    pub pca_l2_normalize: bool,
    /// Validated 64-byte-aligned binary sections.
    pub sections: BTreeMap<String, SectionSpan>,
}

/// Zero-copy validated view over `ivf_rslm.meta.bin` (`FSRSLM01`).
#[derive(Debug, Clone)]
pub struct IvfRslmMetaView<'a> {
    header: IvfRslmHeader,
    centroids: CentroidStorage<'a>,
    mu_f32: Option<&'a [f32]>,
    mu_c_norms_f32: &'a [f32],
    cluster_offsets_u64: &'a [u64],
    cluster_sizes_u32: &'a [u32],
    pca_mean_f32: Option<&'a [f32]>,
    pca_proj_f16_bits: Option<&'a [u16]>,
    codebook_f32: Option<&'a [f32]>,
}

impl<'a> IvfRslmMetaView<'a> {
    /// Parses and validates an `FSRSLM01` metadata container with zero copies.
    ///
    /// # Errors
    /// Returns a `VpackError` if the magic header, JSON schema, alignments,
    /// dimensions, bounds, monotonicity, or section non-overlap invariants fail.
    #[expect(
        clippy::too_many_lines,
        reason = "single-pass fail-closed container validator for FSRSLM01 metadata"
    )]
    pub fn parse(bytes: &'a [u8]) -> Result<Self, VpackError> {
        let min_prefix = IVF_RSLM_MAGIC.len() + 8;
        if bytes.len() < min_prefix {
            return Err(VpackError::invalid_format("FSRSLM01 buffer truncated"));
        }
        if &bytes[..8] != IVF_RSLM_MAGIC {
            return Err(VpackError::invalid_format("invalid FSRSLM01 magic header"));
        }
        let header_len = u64_to_usize(read_le_u64(bytes, 8)?)?;
        let header_end = checked_add_len(min_prefix, header_len)?;
        if header_len == 0 || header_end > bytes.len() {
            return Err(VpackError::bounds("FSRSLM01 header_len exceeds buffer"));
        }

        let json_val = parse_json_bytes(&bytes[min_prefix..header_end])?;
        let obj = json_val
            .as_object()
            .ok_or_else(|| VpackError::invalid_format("FSRSLM01 header must be a JSON object"))?;

        let schema_ok = match obj.get("schemaVersion") {
            Some(v) if v.as_str() == Some(IVF_RSLM_SCHEMA_VERSION) => true,
            Some(v) if v.as_u64() == Some(1) => true,
            _ => false,
        };
        if !schema_ok {
            return Err(VpackError::invalid_format(
                "unsupported FSRSLM01 schemaVersion (expected '1' or 1)",
            ));
        }

        let dim = req_usize(obj, "dim")?;
        let num_docs = req_usize(obj, "numDocs")?;
        let nlist = req_usize(obj, "nlist")?;
        if nlist == 0 {
            return Err(VpackError::invalid_format("FSRSLM01 nlist must be >= 1"));
        }
        let codec_str = obj
            .get("codec")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| VpackError::invalid_format("FSRSLM01 missing 'codec'"))?;
        let codec = VpackCodec::from_str_name(codec_str)?;
        if !matches!(
            codec,
            VpackCodec::Osq2b | VpackCodec::Osq4b | VpackCodec::Pq4dC16
        ) {
            return Err(VpackError::unsupported("FSRSLM01 unsupported codec"));
        }

        let rot_mode = match obj.get("rotMode") {
            None | Some(JsonValue::Null) => RotMode::Fwht128x2,
            Some(v) => RotMode::from_u64(
                v.as_u64()
                    .ok_or_else(|| VpackError::invalid_format("FSRSLM01 invalid rotMode"))?,
            )?,
        };
        let quant_mode = match obj.get("quantMode") {
            None | Some(JsonValue::Null) => QuantMode::OsqUniform,
            Some(v) => QuantMode::from_u64(
                v.as_u64()
                    .ok_or_else(|| VpackError::invalid_format("FSRSLM01 invalid quantMode"))?,
            )?,
        };
        let fwht_seed = match obj.get("fwhtSeed") {
            None | Some(JsonValue::Null) => DEFAULT_FWHT_SEED,
            Some(v) => v
                .as_u64()
                .ok_or_else(|| VpackError::invalid_format("FSRSLM01 invalid fwhtSeed"))?,
        };
        let residual_mu_c = opt_bool(obj, "residualMuC")?.unwrap_or(true);
        let radial_comp = opt_bool(obj, "radialComp")?.unwrap_or(true);
        let radial_sort = opt_bool(obj, "radialSort")?.unwrap_or(false);
        let sub_block_size = opt_usize(obj, "subBlockSize")?.unwrap_or(32);
        if sub_block_size == 0 || sub_block_size % 32 != 0 {
            return Err(VpackError::invalid_format("FSRSLM01 invalid subBlockSize"));
        }

        let (pca_projection, pca_centered, pca_l2_normalize) = match obj.get("pcaProjection") {
            None | Some(JsonValue::Null) => (None, true, false),
            Some(val) => {
                let po = val.as_object().ok_or_else(|| {
                    VpackError::invalid_format("FSRSLM01 pcaProjection must be an object")
                })?;
                let in_dim = req_usize(po, "inputDim")?;
                let out_dim = req_usize(po, "outputDim")?;
                if out_dim != dim {
                    return Err(VpackError::dim_mismatch(
                        "FSRSLM01 pcaProjection.outputDim != dim",
                    ));
                }
                let mean_section = po
                    .get("meanSection")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("pca_mean_f32")
                    .to_string();
                let matrix_section = po
                    .get("matrixSection")
                    .or_else(|| po.get("projSection"))
                    .and_then(JsonValue::as_str)
                    .unwrap_or("pca_proj_f16")
                    .to_string();
                let full_norm_bias_included = opt_bool(po, "fullNormBiasIncluded")?.unwrap_or(true);
                let centered = opt_bool(po, "centered")?.unwrap_or(true);
                let l2_norm = opt_bool(po, "l2Normalize")?.unwrap_or(false);
                (
                    Some(PcaProjectionHeader {
                        input_dim: in_dim,
                        output_dim: out_dim,
                        mean_section,
                        matrix_section,
                        full_norm_bias_included,
                    }),
                    centered,
                    l2_norm,
                )
            }
        };

        let input_dim = opt_usize(obj, "inputDim")?
            .unwrap_or_else(|| pca_projection.as_ref().map_or(dim, |p| p.input_dim));
        if let Some(ref pca) = pca_projection {
            if pca.input_dim != input_dim {
                return Err(VpackError::dim_mismatch(
                    "FSRSLM01 inputDim != pcaProjection.inputDim",
                ));
            }
        } else if input_dim != dim {
            return Err(VpackError::dim_mismatch(
                "FSRSLM01 inputDim != dim without pcaProjection",
            ));
        }

        if matches!(codec, VpackCodec::Osq2b | VpackCodec::Osq4b) {
            validate_v3_dim(dim, rot_mode, pca_projection.is_some())?;
        } else if dim == 0 || dim % 8 != 0 {
            return Err(VpackError::dim_mismatch(
                "FSRSLM01 pq4d_c16 dim must be divisible by 8",
            ));
        }

        let sections = parse_sections_json(obj, header_end, bytes.len(), |_| false)?;

        let (centroids, centroid_dim) = if let Some(sp) = sections.get("centroids_f16") {
            let cdim = infer_centroid_dim(sp.nbytes, nlist, 2, input_dim, dim)?;
            let c_elems = checked_mul_len(nlist, cdim)?;
            let slice =
                cast_aligned_slice::<u16>(bytes, sp.offset, c_elems, ALIGN_64, "centroids_f16")?;
            (CentroidStorage::F16(slice), cdim)
        } else if let Some(sp) = sections.get("centroids_f32") {
            let cdim = infer_centroid_dim(sp.nbytes, nlist, 4, input_dim, dim)?;
            let c_elems = checked_mul_len(nlist, cdim)?;
            let slice =
                cast_aligned_slice::<f32>(bytes, sp.offset, c_elems, ALIGN_64, "centroids_f32")?;
            (CentroidStorage::F32(slice), cdim)
        } else {
            return Err(VpackError::invalid_format(
                "FSRSLM01 requires either 'centroids_f16' or 'centroids_f32'",
            ));
        };

        let mu_f32 = if let Some(sp) = sections.get("mu_f32") {
            if sp.nbytes != checked_mul_len(dim, 4)? {
                return Err(VpackError::bounds("FSRSLM01 mu_f32 length mismatch"));
            }
            Some(cast_aligned_slice::<f32>(
                bytes, sp.offset, dim, ALIGN_64, "mu_f32",
            )?)
        } else {
            None
        };

        let mu_c_norms_sp = sections
            .get("mu_c_norms_f32")
            .ok_or_else(|| VpackError::invalid_format("FSRSLM01 missing 'mu_c_norms_f32'"))?;
        let nlist_u32_bytes = checked_mul_len(nlist, 4)?;
        if mu_c_norms_sp.nbytes != nlist_u32_bytes {
            return Err(VpackError::bounds(
                "FSRSLM01 mu_c_norms_f32 length mismatch",
            ));
        }
        let mu_c_norms_f32 = cast_aligned_slice::<f32>(
            bytes,
            mu_c_norms_sp.offset,
            nlist,
            ALIGN_64,
            "mu_c_norms_f32",
        )?;

        let nlist_plus_1 = checked_add_len(nlist, 1)?;
        let offsets_sp = sections
            .get("cluster_offsets_u64")
            .ok_or_else(|| VpackError::invalid_format("FSRSLM01 missing 'cluster_offsets_u64'"))?;
        if offsets_sp.nbytes != checked_mul_len(nlist_plus_1, 8)? {
            return Err(VpackError::bounds(
                "FSRSLM01 cluster_offsets_u64 length mismatch",
            ));
        }
        let cluster_offsets_u64 = cast_aligned_slice::<u64>(
            bytes,
            offsets_sp.offset,
            nlist_plus_1,
            ALIGN_64,
            "cluster_offsets_u64",
        )?;
        if cluster_offsets_u64.windows(2).any(|w| w[1] < w[0]) {
            return Err(VpackError::invalid_format(
                "FSRSLM01 cluster_offsets_u64 must be monotonically non-decreasing",
            ));
        }

        let sizes_sp = sections
            .get("cluster_sizes_u32")
            .ok_or_else(|| VpackError::invalid_format("FSRSLM01 missing 'cluster_sizes_u32'"))?;
        if sizes_sp.nbytes != nlist_u32_bytes {
            return Err(VpackError::bounds(
                "FSRSLM01 cluster_sizes_u32 length mismatch",
            ));
        }
        let cluster_sizes_u32 = cast_aligned_slice::<u32>(
            bytes,
            sizes_sp.offset,
            nlist,
            ALIGN_64,
            "cluster_sizes_u32",
        )?;

        let (pca_mean_f32, pca_proj_f16_bits) = if let Some(ref pca) = pca_projection {
            let m_sp = sections
                .get(&pca.mean_section)
                .ok_or_else(|| VpackError::invalid_format("FSRSLM01 missing PCA mean section"))?;
            let p_sp = sections
                .get(&pca.matrix_section)
                .ok_or_else(|| VpackError::invalid_format("FSRSLM01 missing PCA proj section"))?;
            let proj_elems = checked_mul_len(input_dim, dim)?;
            if m_sp.nbytes != checked_mul_len(input_dim, 4)?
                || p_sp.nbytes != checked_mul_len(proj_elems, 2)?
            {
                return Err(VpackError::bounds(
                    "FSRSLM01 PCA section byte lengths invalid",
                ));
            }
            (
                Some(cast_aligned_slice::<f32>(
                    bytes,
                    m_sp.offset,
                    input_dim,
                    ALIGN_64,
                    &pca.mean_section,
                )?),
                Some(cast_aligned_slice::<u16>(
                    bytes,
                    p_sp.offset,
                    proj_elems,
                    ALIGN_64,
                    &pca.matrix_section,
                )?),
            )
        } else {
            (None, None)
        };

        let codebook_f32 = if codec == VpackCodec::Pq4dC16 {
            let cb_sp = sections.get("codebook_f32").ok_or_else(|| {
                VpackError::invalid_format("FSRSLM01 pq4d_c16 missing codebook_f32")
            })?;
            if cb_sp.nbytes != 16 * 4 * 4 {
                return Err(VpackError::bounds("FSRSLM01 codebook_f32 must be 16x4 f32"));
            }
            Some(cast_aligned_slice::<f32>(
                bytes,
                cb_sp.offset,
                64,
                ALIGN_64,
                "codebook_f32",
            )?)
        } else {
            None
        };

        Ok(Self {
            header: IvfRslmHeader {
                dim,
                input_dim,
                centroid_dim,
                num_docs,
                nlist,
                codec,
                rot_mode,
                quant_mode,
                fwht_seed,
                residual_mu_c,
                radial_comp,
                radial_sort,
                sub_block_size,
                pca_projection,
                pca_centered,
                pca_l2_normalize,
                sections,
            },
            centroids,
            mu_f32,
            mu_c_norms_f32,
            cluster_offsets_u64,
            cluster_sizes_u32,
            pca_mean_f32,
            pca_proj_f16_bits,
            codebook_f32,
        })
    }

    /// Returns parsed metadata header.
    #[must_use]
    pub const fn header(&self) -> &IvfRslmHeader {
        &self.header
    }

    /// Returns cluster byte offset table (`[nlist + 1]`).
    #[must_use]
    pub const fn cluster_offsets_u64(&self) -> &'a [u64] {
        self.cluster_offsets_u64
    }

    /// Returns per-cluster vector counts (`[nlist]`).
    #[must_use]
    pub const fn cluster_sizes_u32(&self) -> &'a [u32] {
        self.cluster_sizes_u32
    }

    /// Returns per-cluster mean norms (`[nlist]`).
    #[must_use]
    pub const fn mu_c_norms_f32(&self) -> &'a [f32] {
        self.mu_c_norms_f32
    }

    /// Returns coarse centroid slice view.
    #[must_use]
    pub const fn centroids(&self) -> CentroidStorage<'a> {
        self.centroids
    }

    /// Returns optional `mu_f32` mean vector (`[dim]`).
    #[must_use]
    pub const fn mu_f32(&self) -> Option<&'a [f32]> {
        self.mu_f32
    }

    /// Returns optional PCA mean vector (`[input_dim]`).
    #[must_use]
    pub const fn pca_mean_f32(&self) -> Option<&'a [f32]> {
        self.pca_mean_f32
    }

    /// Returns optional PCA projection matrix (`[input_dim * dim]`).
    #[must_use]
    pub const fn pca_proj_f16_bits(&self) -> Option<&'a [u16]> {
        self.pca_proj_f16_bits
    }

    /// Returns optional `pq4d_c16` codebook (`[16 * 4]`).
    #[must_use]
    pub const fn codebook_f32(&self) -> Option<&'a [f32]> {
        self.codebook_f32
    }
}

/// Owned `IVF-RSLM` shard query engine suitable for WASM and native Range runners.
#[derive(Debug, Clone)]
pub struct IvfRslmEngine {
    raw: AlignedBytes,
    header: IvfRslmHeader,
    signs: CachedRotSigns,
}

impl IvfRslmEngine {
    /// Parses and takes aligned ownership of an `ivf_rslm.meta.bin` buffer.
    ///
    /// # Errors
    /// Returns a `VpackError` on invalid container format or rotation parameters.
    pub fn from_meta_bytes(bytes: &[u8]) -> Result<Self, VpackError> {
        let aligned = AlignedBytes::from_slice(bytes);
        let view = IvfRslmMetaView::parse(aligned.as_bytes())?;
        let header = view.header().clone();
        let signs = CachedRotSigns::build(header.rot_mode, header.dim, header.fwht_seed)?;
        Ok(Self {
            raw: aligned,
            header,
            signs,
        })
    }

    /// Borrows a zero-copy validated view of the underlying `FSRSLM01` metadata.
    ///
    /// # Panics
    /// Cannot panic because `from_meta_bytes` validated the immutable `AlignedBytes`.
    #[must_use]
    pub fn view(&self) -> IvfRslmMetaView<'_> {
        #[expect(
            clippy::expect_used,
            reason = "AlignedBytes was validated in IvfRslmEngine::from_meta_bytes"
        )]
        IvfRslmMetaView::parse(self.raw.as_bytes()).expect("pre-validated FSRSLM01")
    }

    /// Returns parsed metadata header.
    #[must_use]
    pub const fn header(&self) -> &IvfRslmHeader {
        &self.header
    }

    /// Returns canonical JSON metadata summary (`serde_json`-free).
    #[must_use]
    pub fn meta_json(&self) -> String {
        let h = &self.header;
        let mut map = BTreeMap::new();
        map.insert(
            "codec".to_string(),
            JsonValue::String(h.codec.as_str().to_string()),
        );
        map.insert("dim".to_string(), JsonValue::Uint(h.dim as u64));
        map.insert("inputDim".to_string(), JsonValue::Uint(h.input_dim as u64));
        map.insert("nlist".to_string(), JsonValue::Uint(h.nlist as u64));
        map.insert("numDocs".to_string(), JsonValue::Uint(h.num_docs as u64));
        map.insert(
            "quantMode".to_string(),
            JsonValue::Uint(u64::from(h.quant_mode.as_u8())),
        );
        map.insert("radialComp".to_string(), JsonValue::Bool(h.radial_comp));
        map.insert("radialSort".to_string(), JsonValue::Bool(h.radial_sort));
        map.insert("residualMuC".to_string(), JsonValue::Bool(h.residual_mu_c));
        map.insert(
            "rotMode".to_string(),
            JsonValue::Uint(u64::from(h.rot_mode.as_u8())),
        );
        map.insert(
            "schemaVersion".to_string(),
            JsonValue::String(IVF_RSLM_SCHEMA_VERSION.to_string()),
        );
        write_canonical_json(&JsonValue::Object(map)).unwrap_or_default()
    }

    /// Returns `[start0, end0, start1, end1, ...]` byte ranges in `ivf_rslm.clusters.bin` for `cluster_ids`.
    ///
    /// # Errors
    /// Returns a bounds `VpackError` if `out_starts_ends.len() < 2 * cluster_ids.len()` or a cluster ID is out of range.
    pub fn cluster_byte_ranges(
        &self,
        cluster_ids: &[u32],
        out_starts_ends: &mut [u64],
    ) -> Result<(), VpackError> {
        let req = checked_mul_len(cluster_ids.len(), 2)?;
        if out_starts_ends.len() < req {
            return Err(VpackError::bounds(
                "cluster_byte_ranges output buffer too small",
            ));
        }
        let view = self.view();
        let offsets = view.cluster_offsets_u64();
        let nlist = self.header.nlist;
        for (i, &cid_u32) in cluster_ids.iter().enumerate() {
            let cid = cid_u32 as usize;
            if cid >= nlist {
                return Err(VpackError::bounds("cluster_byte_ranges cid >= nlist"));
            }
            out_starts_ends[i * 2] = offsets[cid];
            out_starts_ends[i * 2 + 1] = offsets[cid + 1];
        }
        Ok(())
    }

    /// Selects the top coarse clusters to fetch for `query_f32`.
    ///
    /// Pass `nprobe_or_zero == 0` for `SereneDB` auto-`nprobe` (`fs-kfdo` Part B).
    /// Returns the number of selected clusters written to `out_cluster_ids` and `out_coarse_sims`.
    ///
    /// # Errors
    /// Returns a `VpackError` if `query_f32.len() != header.input_dim`.
    pub fn select_probes(
        &self,
        query_f32: &[f32],
        nprobe_or_zero: usize,
        top_k: usize,
        max_nprobe: usize,
        out_cluster_ids: &mut [u32],
        out_coarse_sims: &mut [f32],
    ) -> Result<usize, VpackError> {
        let h = &self.header;
        if query_f32.len() != h.input_dim && query_f32.len() != h.dim {
            return Err(VpackError::dim_mismatch("IVF-RSLM query length mismatch"));
        }
        let view = self.view();
        let (q_norm, is_bad) = l2_normalize_single(query_f32);
        if is_bad || q_norm.iter().all(|&v| v == 0.0_f32) {
            return Ok(0);
        }

        let target_nprobe = if nprobe_or_zero == 0 {
            compute_auto_nprobe(top_k, h.nlist, max_nprobe)
        } else {
            let mut np = nprobe_or_zero.min(h.nlist);
            if max_nprobe > 0 {
                np = np.min(max_nprobe);
            }
            np
        };
        let cap = target_nprobe
            .min(out_cluster_ids.len())
            .min(out_coarse_sims.len());
        if cap == 0 {
            return Ok(0);
        }

        // If query is already in centroid_dim space (e.g. 256D Tier-1 query), use directly;
        // otherwise project input_dim -> dim via PCA.
        let q_for_centroids = if q_norm.len() == h.centroid_dim {
            q_norm
        } else {
            self.project_query_no_rot(&q_norm, &view)
        };

        let mut heap = MinTopK::new(cap);
        let cdim = h.centroid_dim;
        match view.centroids() {
            CentroidStorage::F16(bits) => {
                for c in 0..h.nlist {
                    let row = &bits[c * cdim..(c + 1) * cdim];
                    let sim = dot_f32_f16(&q_for_centroids, row);
                    if let Ok(cid) = i32::try_from(c) {
                        heap.push(sim, cid);
                    }
                }
            }
            CentroidStorage::F32(floats) => {
                for c in 0..h.nlist {
                    let row = &floats[c * cdim..(c + 1) * cdim];
                    let sim = dot_f32(&q_for_centroids, row);
                    if let Ok(cid) = i32::try_from(c) {
                        heap.push(sim, cid);
                    }
                }
            }
        }

        let mut tmp_ids = vec![UNFILLED_SENTINEL_ID; cap];
        let mut tmp_scores = vec![UNFILLED_SENTINEL_SCORE; cap];
        let written = heap.len().min(cap);
        heap.finalize_into(&mut tmp_ids, &mut tmp_scores)?;
        let mut count = 0usize;
        for i in 0..written {
            if let Ok(cid) = u32::try_from(tmp_ids[i]) {
                out_cluster_ids[count] = cid;
                out_coarse_sims[count] = tmp_scores[i];
                count += 1;
            }
        }
        Ok(count)
    }

    /// Scans unframed cluster payloads fetched via HTTP Range for `cluster_ids`.
    ///
    /// Supports `osq_2b`, `osq_4b` (`quantMode = 0/1/2`), and `pq4d_c16`, applying
    /// per-list `mu_c` bias, `fs-uwa1` `+(q @ c_hat) * delta_rad`, zero-norm sentinel
    /// `sb[:, 0] == 0.0 && sb[:, 1] >= 4.0 -> 0.0`, and optional `radial_early_stop_frac`
    /// (`0.0 < frac < 1.0` scans the first `ceil(sz * frac)` radial-sorted rows per cluster).
    ///
    /// # Errors
    /// Returns a `VpackError` on dimension mismatch, invalid cluster ID, or malformed payload.
    #[expect(
        clippy::too_many_arguments,
        reason = "matches frozen §4.3 scanClusters ABI directly"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "dispatches osq_2b, osq_4b, and pq4d_c16 cluster blobs sharing one Top-K collector"
    )]
    pub fn scan_clusters(
        &self,
        query_f32: &[f32],
        cluster_ids: &[u32],
        coarse_sims: &[f32],
        payloads: &[u8],
        payload_offsets: &[u32],
        top_k: usize,
        radial_early_stop_frac: f32,
        out_ids: &mut [i32],
        out_scores: &mut [f32],
    ) -> Result<usize, VpackError> {
        let h = &self.header;
        if query_f32.len() != h.input_dim && query_f32.len() != h.dim {
            return Err(VpackError::dim_mismatch("IVF-RSLM query length mismatch"));
        }
        let n_probes = cluster_ids.len();
        if coarse_sims.len() < n_probes || payload_offsets.len() < n_probes + 1 {
            return Err(VpackError::bounds(
                "coarse_sims or payload_offsets shorter than cluster_ids",
            ));
        }
        let k = top_k.min(out_ids.len()).min(out_scores.len());
        if k == 0 {
            return Ok(0);
        }

        let (q_norm, is_bad) = l2_normalize_single(query_f32);
        if is_bad {
            fill_non_finite_topk(&mut out_ids[..k], &mut out_scores[..k])?;
            return Ok(0);
        }

        let view = self.view();
        let q_rot = self.prepare_cluster_q_rot(&q_norm, &view)?;
        let q_const_non_muc = if h.residual_mu_c {
            0.0_f32
        } else {
            let mut q_c_sq = 0.0_f32;
            let mu = view.mu_f32();
            for d in 0..h.dim {
                let m = mu.map_or(0.0_f32, |s| s[d]);
                let c = q_norm.get(d).copied().unwrap_or(0.0) - m;
                q_c_sq += c * c;
            }
            1.0_f32 - 0.5_f32 * q_c_sq
        };

        // Precompute query tables once across all probed clusters.
        let q_osq = (h.codec == VpackCodec::Osq4b).then(|| quantize_osq_query_i8(&q_rot));
        let pq_lut = if h.codec == VpackCodec::Pq4dC16 {
            let cb = view.codebook_f32().ok_or_else(|| {
                VpackError::invalid_format("missing pq4d codebook_f32 in FSRSLM01")
            })?;
            build_pq4d_f32_lut(&q_rot, cb)
        } else {
            Vec::new()
        };

        let mut osq2_lut_u8 = Vec::new();
        let mut osq2_scale = 0.0_f32;
        let mut osq2_bias = 0.0_f32;
        if h.codec == VpackCodec::Osq2b {
            let f32_lut = build_osq_2b_f32_lut(&q_rot);
            let m_sub = h.dim / 2;
            let mut smin = vec![0.0_f32; m_sub];
            let mut sum_min = 0.0_f32;
            let mut max_span = 0.0_f32;
            for mi in 0..m_sub {
                let row = &f32_lut[mi * 16..(mi + 1) * 16];
                let mut mn = row[0];
                let mut mx = row[0];
                for &v in &row[1..] {
                    if v < mn {
                        mn = v;
                    }
                    if v > mx {
                        mx = v;
                    }
                }
                smin[mi] = mn;
                sum_min += mn;
                let sp = mx - mn;
                if sp > max_span {
                    max_span = sp;
                }
            }
            osq2_scale = if max_span > 1e-12_f32 {
                max_span / 127.0_f32
            } else {
                0.0_f32
            };
            osq2_bias = sum_min;
            let inv = if max_span > 1e-12_f32 {
                127.0_f32 / max_span
            } else {
                0.0_f32
            };
            osq2_lut_u8.resize(m_sub * 16, 0u8);
            for mi in 0..m_sub {
                let mn = smin[mi];
                for c in 0..16 {
                    let v = (f32_lut[mi * 16 + c] - mn) * inv;
                    #[expect(
                        clippy::cast_possible_truncation,
                        clippy::cast_sign_loss,
                        reason = "value is clamped to [0.0, 127.0] before casting to u8"
                    )]
                    {
                        osq2_lut_u8[mi * 16 + c] = (v + 0.5_f32).clamp(0.0_f32, 127.0_f32) as u8;
                    }
                }
            }
        }

        // Deduplicate doc IDs across probes (supports SOAR spillover cleanly) via compact map.
        let mut best_by_doc: BTreeMap<i32, f32> = BTreeMap::new();
        let mu_c_norms = view.mu_c_norms_f32();
        let cluster_sizes = view.cluster_sizes_u32();

        for pi in 0..n_probes {
            let cid = cluster_ids[pi] as usize;
            if cid >= h.nlist {
                return Err(VpackError::bounds("IVF-RSLM probe cluster id >= nlist"));
            }
            let sz = cluster_sizes[cid] as usize;
            if sz == 0 {
                continue;
            }
            let start = payload_offsets[pi] as usize;
            let end = payload_offsets[pi + 1] as usize;
            let blob = payloads
                .get(start..end)
                .ok_or_else(|| VpackError::bounds("IVF-RSLM cluster payload slice OOB"))?;

            let coarse_sim = coarse_sims[pi];
            let list_bias = if h.residual_mu_c {
                coarse_sim * mu_c_norms[cid]
            } else {
                q_const_non_muc
            };
            if !list_bias.is_finite() || (h.radial_comp && !coarse_sim.is_finite()) {
                continue;
            }

            let (codes_bytes, sb_off, ids_off) = cluster_blob_layout(h.codec, h.dim, sz)?;
            let slot_bytes = checked_mul_len(sz, 4)?;
            let ids_end = checked_add_len(ids_off, slot_bytes)?;
            if blob.len() < ids_end {
                return Err(VpackError::bounds("IVF-RSLM cluster blob truncated"));
            }
            let codes = &blob[..codes_bytes];
            let sb_bytes = &blob[sb_off..checked_add_len(sb_off, slot_bytes)?];
            let ids_bytes = &blob[ids_off..ids_end];

            let scan_sz = if h.radial_sort
                && radial_early_stop_frac > 0.0_f32
                && radial_early_stop_frac < 1.0_f32
            {
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "cluster size fits cleanly in f64"
                )]
                let raw = (sz as f64) * f64::from(radial_early_stop_frac);
                ceil_nonneg_to_usize(raw).clamp(1, sz)
            } else {
                sz
            };

            match h.codec {
                VpackCodec::Osq4b => {
                    let row_bytes = h.dim / 2;
                    let q_q8 = q_osq
                        .as_ref()
                        .ok_or_else(|| VpackError::invalid_format("missing quantized OSQ query"))?;
                    #[expect(
                        clippy::cast_precision_loss,
                        reason = "OSQ-4b i32 dot and q_sum fit cleanly in f32"
                    )]
                    let (q_sum_osq, q_sum_ecsq) = (
                        15.0_f32 * (q_q8.q_sum_i32 as f32) * q_q8.q_scale,
                        8.0_f32 * (q_q8.q_sum_i32 as f32) * q_q8.q_scale,
                    );
                    let q_2sc = 2.0_f32 * q_q8.q_scale;
                    let q_ntq_sc = q_q8.q_scale * NTQ_4B_I8_SCALE;
                    for i in 0..scan_sz {
                        let doc_id = read_le_i32(ids_bytes, i * 4);
                        if doc_id < 0 {
                            continue;
                        }
                        let (sb0, sb1) = read_sb_pair(sb_bytes, i);
                        let row = &codes[i * row_bytes..(i + 1) * row_bytes];
                        let dot = match h.quant_mode {
                            QuantMode::OsqUniform => {
                                let d_i32 = osq_4b_dot_i8(&q_q8.q_i8, row);
                                #[expect(
                                    clippy::cast_precision_loss,
                                    reason = "OSQ-4b i32 dot fits within f32 range"
                                )]
                                {
                                    (d_i32 as f32) * q_2sc - q_sum_osq
                                }
                            }
                            QuantMode::Ntq4b => {
                                let d_i32 = ntq_4b_dot_i8(&q_q8.q_i8, row, &NTQ_4B_CENTROIDS_I8);
                                #[expect(
                                    clippy::cast_precision_loss,
                                    reason = "NTQ-4b i32 dot fits within f32 range"
                                )]
                                {
                                    (d_i32 as f32) * q_ntq_sc
                                }
                            }
                            QuantMode::Ecsq4b => {
                                let d_i32 = osq_4b_dot_i8(&q_q8.q_i8, row);
                                #[expect(
                                    clippy::cast_precision_loss,
                                    reason = "ECSQ-4b i32 dot fits within f32 range"
                                )]
                                {
                                    (d_i32 as f32) * q_q8.q_scale - q_sum_ecsq
                                }
                            }
                        };
                        let sc = finalize_ivf_slot_score(
                            dot,
                            sb0,
                            sb1,
                            list_bias,
                            coarse_sim,
                            h.radial_comp,
                        );
                        if sc.is_finite() {
                            best_by_doc
                                .entry(doc_id)
                                .and_modify(|e| {
                                    if sc > *e {
                                        *e = sc;
                                    }
                                })
                                .or_insert(sc);
                        }
                    }
                }
                VpackCodec::Osq2b => {
                    let n_pairs = h.dim / 4;
                    let n_blocks = scan_sz.div_ceil(32);
                    let mut acc32 = [0u32; 32];
                    for b in 0..n_blocks {
                        let block_slice = &codes[b * n_pairs * 32..(b + 1) * n_pairs * 32];
                        fastscan_block32_u8(block_slice, &osq2_lut_u8, n_pairs, &mut acc32);
                        let base = b * 32;
                        let lanes = (scan_sz - base).min(32);
                        for (lane, &raw_u32) in acc32.iter().enumerate().take(lanes) {
                            let i = base + lane;
                            let doc_id = read_le_i32(ids_bytes, i * 4);
                            if doc_id < 0 {
                                continue;
                            }
                            let (sb0, sb1) = read_sb_pair(sb_bytes, i);
                            #[expect(
                                clippy::cast_precision_loss,
                                reason = "7-bit FastScan block sum fits cleanly in f32"
                            )]
                            let dot = osq2_bias + (raw_u32 as f32) * osq2_scale;
                            let sc = finalize_ivf_slot_score(
                                dot,
                                sb0,
                                sb1,
                                list_bias,
                                coarse_sim,
                                h.radial_comp,
                            );
                            if sc.is_finite() {
                                best_by_doc
                                    .entry(doc_id)
                                    .and_modify(|e| {
                                        if sc > *e {
                                            *e = sc;
                                        }
                                    })
                                    .or_insert(sc);
                            }
                        }
                    }
                }
                VpackCodec::Pq4dC16 => {
                    let n_bytes = h.dim / 8;
                    for i in 0..scan_sz {
                        let doc_id = read_le_i32(ids_bytes, i * 4);
                        if doc_id < 0 {
                            continue;
                        }
                        let (sb0, sb1) = read_sb_pair(sb_bytes, i);
                        let dot = eval_pq4d_raw_dot_packed(&pq_lut, codes, n_bytes, i);
                        let sc = finalize_ivf_slot_score(
                            dot,
                            sb0,
                            sb1,
                            list_bias,
                            coarse_sim,
                            h.radial_comp,
                        );
                        if sc.is_finite() {
                            best_by_doc
                                .entry(doc_id)
                                .and_modify(|e| {
                                    if sc > *e {
                                        *e = sc;
                                    }
                                })
                                .or_insert(sc);
                        }
                    }
                }
                _ => {
                    return Err(VpackError::unsupported("unsupported IVF-RSLM codec"));
                }
            }
        }

        let mut heap = MinTopK::new(k);
        for (doc_id, sc) in best_by_doc {
            heap.push(sc, doc_id);
        }
        let written = heap.len().min(k);
        heap.finalize_into(&mut out_ids[..k], &mut out_scores[..k])?;
        Ok(written)
    }

    fn project_query_no_rot(&self, q_norm: &[f32], view: &IvfRslmMetaView<'_>) -> Vec<f32> {
        let h = &self.header;
        if q_norm.len() == h.dim {
            return q_norm.to_vec();
        }
        if let (Some(pca_mean), Some(pca_proj)) = (view.pca_mean_f32(), view.pca_proj_f16_bits()) {
            let mut out = vec![0.0_f32; h.dim];
            for (r, (&qv, &mv)) in q_norm.iter().zip(pca_mean.iter()).enumerate() {
                let c = if h.pca_centered { qv - mv } else { qv };
                if c == 0.0 {
                    continue;
                }
                let row_off = r * h.dim;
                for col in 0..h.dim {
                    out[col] += c * f16_bits_to_f32(pca_proj[row_off + col]);
                }
            }
            if h.pca_l2_normalize {
                let (normed, _) = l2_normalize_single(&out);
                return normed;
            }
            out
        } else {
            q_norm[..h.dim].to_vec()
        }
    }

    fn prepare_cluster_q_rot(
        &self,
        q_norm: &[f32],
        view: &IvfRslmMetaView<'_>,
    ) -> Result<Vec<f32>, VpackError> {
        let h = &self.header;
        let pre_rot = if q_norm.len() == h.dim {
            if h.residual_mu_c {
                q_norm.to_vec()
            } else if let Some(mu) = view.mu_f32() {
                q_norm.iter().zip(mu.iter()).map(|(&q, &m)| q - m).collect()
            } else {
                q_norm.to_vec()
            }
        } else if let (Some(pca_mean), Some(pca_proj)) =
            (view.pca_mean_f32(), view.pca_proj_f16_bits())
        {
            let mut out = vec![0.0_f32; h.dim];
            for (r, (&qv, &mv)) in q_norm.iter().zip(pca_mean.iter()).enumerate() {
                let c = if h.pca_centered && !h.residual_mu_c {
                    qv - mv
                } else {
                    qv
                };
                if c == 0.0 {
                    continue;
                }
                let row_off = r * h.dim;
                for col in 0..h.dim {
                    out[col] += c * f16_bits_to_f32(pca_proj[row_off + col]);
                }
            }
            if h.pca_l2_normalize {
                let (normed, _) = l2_normalize_single(&out);
                normed
            } else {
                out
            }
        } else if h.residual_mu_c {
            q_norm.to_vec()
        } else if let Some(mu) = view.mu_f32() {
            q_norm.iter().zip(mu.iter()).map(|(&q, &m)| q - m).collect()
        } else {
            q_norm.to_vec()
        };

        let mut q_rot = vec![0.0_f32; h.dim];
        match &self.signs {
            CachedRotSigns::Fwht128x2 { r1, r2 } => {
                fwht128x2_with_signs(&pre_rot, h.dim, r1, r2, &mut q_rot)?;
            }
            CachedRotSigns::Sgha(s) => match h.rot_mode {
                RotMode::Q3Fwht => rotate_q3_fwht_with_signs(&pre_rot, h.dim, s, &mut q_rot)?,
                RotMode::H12PaleyFwht => {
                    rotate_h12_paley_fwht_with_signs(&pre_rot, h.dim, s, &mut q_rot)?;
                }
                _ => {
                    return Err(VpackError::unsupported("mismatched SGHA rotation mode"));
                }
            },
            CachedRotSigns::FusedPcaRot => {
                q_rot = pre_rot;
            }
        }
        Ok(q_rot)
    }
}

/// Computes `(codes_nbytes, sb_offset, doc_ids_offset)` for one 64B-aligned `FSRSLM01` cluster blob.
///
/// # Errors
/// Returns a `VpackError` on arithmetic overflow or unsupported codec.
pub fn cluster_blob_layout(
    codec: VpackCodec,
    dim: usize,
    sz: usize,
) -> Result<(usize, usize, usize), VpackError> {
    let codes_nbytes = match codec {
        VpackCodec::Osq4b => sz
            .checked_mul(dim / 2)
            .ok_or_else(|| VpackError::bounds("osq_4b cluster codes size overflow"))?,
        VpackCodec::Osq2b => sz
            .div_ceil(32)
            .checked_mul(dim / 4)
            .and_then(|v| v.checked_mul(32))
            .ok_or_else(|| VpackError::bounds("osq_2b cluster codes size overflow"))?,
        VpackCodec::Pq4dC16 => sz
            .div_ceil(32)
            .checked_mul(dim / 8)
            .and_then(|v| v.checked_mul(32))
            .ok_or_else(|| VpackError::bounds("pq4d cluster codes size overflow"))?,
        _ => {
            return Err(VpackError::unsupported(
                "cluster_blob_layout only supports osq_2b, osq_4b, pq4d_c16",
            ));
        }
    };
    let sb_off = align_up(codes_nbytes, ALIGN_64)
        .ok_or_else(|| VpackError::bounds("cluster sb_off overflow"))?;
    let sb_len = sz
        .checked_mul(4)
        .ok_or_else(|| VpackError::bounds("cluster sb_len overflow"))?;
    let ids_off = align_up(
        sb_off
            .checked_add(sb_len)
            .ok_or_else(|| VpackError::bounds("cluster ids_off overflow"))?,
        ALIGN_64,
    )
    .ok_or_else(|| VpackError::bounds("cluster ids_off align overflow"))?;
    Ok((codes_nbytes, sb_off, ids_off))
}

/// Scores a single query against a local `IvfPq4dView` (`FSIVFPQ1`) with optional `fs-uwa1` `delta_rad`.
///
/// Supports both `nprobe == 0` (`SereneDB` auto-`nprobe`) and explicit `nprobe`,
/// `residualMuC` per-list biases, SOAR deduplication by `slot_vec_idx`, and
/// `radial_comp` (`delta_rad` in `slot_scale_bias_f16[:, 1]` with zero-norm sentinel).
///
/// # Errors
/// Returns a `VpackError` if `query_f32.len() != view.manifest().dim`.
#[expect(
    clippy::too_many_arguments,
    reason = "exposes full IVFPQ4D search controls including radial_comp and allow filter"
)]
#[expect(
    clippy::too_many_lines,
    reason = "complete single-query IVF-PQ4D probe + FastScan + exact polish routine"
)]
pub fn search_ivf_pq4d_view(
    view: &IvfPq4dView<'_>,
    query_f32: &[f32],
    nprobe_or_zero: usize,
    top_k: usize,
    radial_comp: bool,
    allow: Option<&AllowBitset<'_>>,
    out_ids: &mut [i32],
    out_scores: &mut [f32],
) -> Result<usize, VpackError> {
    let m = view.manifest();
    if query_f32.len() != m.dim {
        return Err(VpackError::dim_mismatch("IVFPQ4D query len != dim"));
    }
    let k = top_k.min(out_ids.len()).min(out_scores.len());
    if k == 0 || m.nlist == 0 {
        return Ok(0);
    }

    let (q_norm, is_bad) = l2_normalize_single(query_f32);
    if is_bad {
        fill_non_finite_topk(&mut out_ids[..k], &mut out_scores[..k])?;
        return Ok(0);
    }

    let nprobe = if nprobe_or_zero == 0 {
        compute_auto_nprobe(k, m.nlist, 0)
    } else {
        nprobe_or_zero.min(m.nlist)
    };

    // Coarse centroid selection.
    let centroids = view.centroids_f32();
    let mut coarse: Vec<(f32, usize)> = Vec::with_capacity(m.nlist);
    for c in 0..m.nlist {
        let sim = dot_f32(&q_norm, &centroids[c * m.dim..(c + 1) * m.dim]);
        if sim.is_finite() {
            coarse.push((sim, c));
        }
    }
    coarse.sort_unstable_by(|a, b| {
        let ai = i32::try_from(a.1).unwrap_or(i32::MAX);
        let bi = i32::try_from(b.1).unwrap_or(i32::MAX);
        if is_better_hit(a.0, ai, b.0, bi) {
            core::cmp::Ordering::Less
        } else if is_better_hit(b.0, bi, a.0, ai) {
            core::cmp::Ordering::Greater
        } else {
            core::cmp::Ordering::Equal
        }
    });
    coarse.truncate(nprobe);

    // Prepare rotated query.
    let (r1, r2) = crate::fwht::make_fwht_signs(m.dim, m.fwht_seed)?;
    let (pre_rot, q_const) = if m.residual_mu_c {
        (q_norm.clone(), 0.0_f32)
    } else {
        let mu = view.mu_f32();
        let mut q_c = vec![0.0_f32; m.dim];
        let mut sq = 0.0_f32;
        for d in 0..m.dim {
            let c = q_norm[d] - mu[d];
            q_c[d] = c;
            sq += c * c;
        }
        (q_c, 1.0_f32 - 0.5_f32 * sq)
    };
    let mut q_rot = vec![0.0_f32; m.dim];
    fwht128x2_with_signs(&pre_rot, m.dim, &r1, &r2, &mut q_rot)?;

    let f32_lut = build_pq4d_f32_lut(&q_rot, view.codebook_f32());
    let _qlut = quantize_pq4d_lut(&f32_lut, 63);

    let packed_blocks = view.packed_blocks();
    let b_offs = view.list_block_offsets();
    let l_sizes = view.list_sizes();
    let slot_vidx = view.slot_vec_idx();
    let slot_dids = view.slot_doc_ids();
    let slot_sb = view.slot_scale_bias_f16_bits();
    let mu_c_norms = view.mu_c_norms_f32();
    let n_bytes = m.dim / 8;

    let mut best_by_vidx: BTreeMap<i32, f32> = BTreeMap::new();
    for &(coarse_sim, cid) in &coarse {
        let sz = usize::try_from(l_sizes[cid]).unwrap_or(0);
        if sz == 0 {
            continue;
        }
        let s0 = usize::try_from(b_offs[cid]).unwrap_or(0) * 32;
        let list_bias = if m.residual_mu_c {
            coarse_sim * mu_c_norms.map_or(0.0_f32, |norms| norms[cid])
        } else {
            q_const
        };
        for local in 0..sz {
            let slot = s0 + local;
            let vi = slot_vidx[slot];
            let di = slot_dids[slot];
            if vi < 0 || di < 0 {
                continue;
            }
            if let Some(bs) = allow
                && usize::try_from(vi).ok().is_none_or(|u| !bs.is_allowed(u))
            {
                continue;
            }
            let sb0 = f16_bits_to_f32(slot_sb[slot * 2]);
            let sb1 = f16_bits_to_f32(slot_sb[slot * 2 + 1]);
            let dot = eval_pq4d_raw_dot_packed(&f32_lut, packed_blocks, n_bytes, slot);
            let sc = finalize_ivf_slot_score(dot, sb0, sb1, list_bias, coarse_sim, radial_comp);
            if sc.is_finite() {
                best_by_vidx
                    .entry(vi)
                    .and_modify(|e| {
                        if sc > *e {
                            *e = sc;
                        }
                    })
                    .or_insert(sc);
            }
        }
    }

    let mut heap = MinTopK::new(k);
    for (vi, sc) in best_by_vidx {
        heap.push(sc, vi);
    }
    let written = heap.len().min(k);
    heap.finalize_into(&mut out_ids[..k], &mut out_scores[..k])?;
    Ok(written)
}

fn infer_centroid_dim(
    nbytes: usize,
    nlist: usize,
    elem_bytes: usize,
    input_dim: usize,
    dim: usize,
) -> Result<usize, VpackError> {
    let in_bytes = nlist
        .checked_mul(input_dim)
        .and_then(|v| v.checked_mul(elem_bytes));
    let dim_bytes = nlist
        .checked_mul(dim)
        .and_then(|v| v.checked_mul(elem_bytes));
    if in_bytes == Some(nbytes) {
        Ok(input_dim)
    } else if dim_bytes == Some(nbytes) {
        Ok(dim)
    } else {
        Err(VpackError::bounds("FSRSLM01 centroids byte size mismatch"))
    }
}

#[inline]
fn read_le_i32(buf: &[u8], off: usize) -> i32 {
    i32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[inline]
fn read_sb_pair(sb_bytes: &[u8], idx: usize) -> (f32, f32) {
    let off = idx * 4;
    let b0 = u16::from_le_bytes([sb_bytes[off], sb_bytes[off + 1]]);
    let b1 = u16::from_le_bytes([sb_bytes[off + 2], sb_bytes[off + 3]]);
    (f16_bits_to_f32(b0), f16_bits_to_f32(b1))
}

fn req_usize(obj: &BTreeMap<String, JsonValue>, key: &str) -> Result<usize, VpackError> {
    obj.get(key)
        .and_then(JsonValue::as_usize)
        .ok_or_else(|| VpackError::invalid_format("FSRSLM01 missing/invalid int field"))
}

fn opt_usize(obj: &BTreeMap<String, JsonValue>, key: &str) -> Result<Option<usize>, VpackError> {
    match obj.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(v) => v
            .as_usize()
            .map(Some)
            .ok_or_else(|| VpackError::invalid_format("FSRSLM01 invalid integer field")),
    }
}

fn opt_bool(obj: &BTreeMap<String, JsonValue>, key: &str) -> Result<Option<bool>, VpackError> {
    match obj.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(v) => v
            .as_bool()
            .map(Some)
            .ok_or_else(|| VpackError::invalid_format("FSRSLM01 invalid boolean field")),
    }
}
