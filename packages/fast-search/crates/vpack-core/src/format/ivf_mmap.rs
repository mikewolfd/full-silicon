//! Zero-copy `ivf_mmap_v1` (`FSIVFPQ1` & `FSIVFMS1`) shard reader and writer.
//!
//! Matches Python `fast_search.ivf.IVFPQ4DIndex.{save_mmap,load_mmap}` and
//! `IVFMaxSimIndex.{save_mmap,load_mmap}` byte-for-byte with 64-byte-aligned
//! section validation, `NumPy` dtype string checking, and non-overlap sweeps.

// Rust guideline compliant 2026-02-21

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::error::VpackError;
use crate::format::view::{
    ALIGN_64, AlignedBytes, align_up, cast_aligned_slice, validate_non_overlapping,
};
use crate::json::{JsonValue, parse_json_bytes, write_canonical_json};

/// Eight-byte magic header for `ivf_pq4d_mmap_v1` binary shards (`FSIVFPQ1`).
pub const IVF_PQ4D_MAGIC: &[u8; 8] = b"FSIVFPQ1";

/// Eight-byte magic header for `ivf_maxsim_mmap_v1` binary shards (`FSIVFMS1`).
pub const IVF_MAXSIM_MAGIC: &[u8; 8] = b"FSIVFMS1";

/// Required `schemaVersion` for `ivf_mmap_v1` manifests.
pub const IVF_SCHEMA_VERSION: &str = "1";

/// Supported `NumPy` element dtypes inside `ivf_mmap_v1` sections.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IvfDtype {
    /// Unsigned 8-bit integer (`"|u1"`).
    U8,
    /// Little-endian IEEE-754 binary16 (`"<f2"`).
    F16,
    /// Little-endian 32-bit IEEE-754 float (`"<f4"`).
    F32,
    /// Little-endian signed 32-bit integer (`"<i4"`).
    I32,
    /// Little-endian unsigned 32-bit integer (`"<u4"`).
    U32,
    /// Little-endian signed 64-bit integer (`"<i8"`).
    I64,
}

impl IvfDtype {
    /// Parses a `NumPy` `dtype.str` descriptor (`|u1`, `<f2`, `<f4`, `<i4`, `<u4`, `<i8`).
    ///
    /// # Errors
    /// Returns an invalid-format `VpackError` for unsupported dtypes.
    pub fn from_numpy_str(s: &str) -> Result<Self, VpackError> {
        match s {
            "|u1" | "uint8" => Ok(Self::U8),
            "<f2" | "float16" => Ok(Self::F16),
            "<f4" | "float32" => Ok(Self::F32),
            "<i4" | "int32" => Ok(Self::I32),
            "<u4" | "uint32" => Ok(Self::U32),
            "<i8" | "int64" => Ok(Self::I64),
            other => Err(VpackError::invalid_format(format!(
                "unsupported IVF mmap section dtype '{other}'"
            ))),
        }
    }

    /// Returns the canonical `NumPy` `dtype.str` representation.
    #[must_use]
    pub const fn as_numpy_str(self) -> &'static str {
        match self {
            Self::U8 => "|u1",
            Self::F16 => "<f2",
            Self::F32 => "<f4",
            Self::I32 => "<i4",
            Self::U32 => "<u4",
            Self::I64 => "<i8",
        }
    }

    /// Returns the byte width of one element.
    #[must_use]
    pub const fn itemsize(self) -> usize {
        match self {
            Self::U8 => 1,
            Self::F16 => 2,
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::I64 => 8,
        }
    }
}

/// Validated metadata for one section in an `ivf_mmap_v1` binary shard.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IvfSectionMeta {
    /// 64-byte-aligned byte offset from start of shard.
    pub offset: usize,
    /// Exact byte count (`product(shape) * dtype.itemsize()`).
    pub nbytes: usize,
    /// Element dtype.
    pub dtype: IvfDtype,
    /// Tensor dimensions.
    pub shape: Vec<usize>,
}

impl IvfSectionMeta {
    /// Returns the total number of elements (`product(shape)`).
    #[must_use]
    pub fn element_count(&self) -> usize {
        self.shape.iter().copied().product()
    }
}

/// Parsed `ivf_pq4d_mmap_v1` manifest metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct IvfPq4dManifest {
    /// Total aligned byte length of `index.bin`.
    pub total_bytes: usize,
    /// Embedding dimension.
    pub dim: usize,
    /// Number of coarse IVF lists.
    pub nlist: usize,
    /// Default IVF list count.
    pub default_nlist: usize,
    /// Number of indexed vectors.
    pub num_vectors: usize,
    /// Total 32-vector `FastScan` blocks across all lists.
    pub total_blocks: usize,
    /// Deterministic FWHT seed.
    pub fwht_seed: u64,
    /// Optional `vectorSpace` tag.
    pub vector_space: Option<String>,
    /// Whether `doc_ids_i64` equals `0..num_vectors`.
    pub identity_doc_ids: bool,
    /// Whether per-list `mu_c` residual quantization is enabled.
    pub residual_mu_c: bool,
    /// SOAR spill penalty `lambda` (`0.0` when disabled).
    pub soar_lambda: f64,
    /// SOAR spill fraction (`0.0` when disabled).
    pub soar_spill_frac: f64,
    /// Whether SOAR spilling is enabled.
    pub soar_enabled: bool,
    /// Per-list tail slack blocks allocated for live appends.
    pub list_slack_blocks: usize,
    /// Validated `index.bin` section descriptors.
    pub sections: BTreeMap<String, IvfSectionMeta>,
    /// Optional `rerank.f16` shard section descriptors.
    pub rerank_sections: Option<BTreeMap<String, IvfSectionMeta>>,
}

/// Zero-copy validated view over an `ivf_pq4d_mmap_v1` (`FSIVFPQ1`) shard.
#[derive(Debug, Clone)]
pub struct IvfPq4dView<'a> {
    manifest: IvfPq4dManifest,
    centroids_f32: &'a [f32],
    mu_f32: &'a [f32],
    codebook_f32: &'a [f32],
    packed_blocks: &'a [u8],
    list_block_offsets: &'a [i32],
    list_sizes: &'a [i32],
    slot_doc_ids: &'a [i64],
    slot_vec_idx: &'a [i32],
    slot_scale_bias_f16_bits: &'a [u16],
    vec_to_slot: &'a [i32],
    doc_ids_i64: &'a [i64],
    mu_c_norms_f32: Option<&'a [f32]>,
    block_to_list: Option<&'a [i32]>,
    rerank_f16_bits: Option<&'a [u16]>,
}

impl<'a> IvfPq4dView<'a> {
    /// Parses and validates `manifest.json`, `index.bin`, and optional `rerank.f16`.
    ///
    /// # Errors
    /// Returns a `VpackError` if the manifest schema, `FSIVFPQ1` magic, 64-byte
    /// section alignments, dtypes, shapes, bounds, or non-overlap checks fail.
    #[expect(
        clippy::too_many_lines,
        reason = "single-pass fail-closed validator for all FSIVFPQ1 sections"
    )]
    pub fn parse(
        manifest_json: &[u8],
        index_bin: &'a [u8],
        rerank_bin: Option<&'a [u8]>,
    ) -> Result<Self, VpackError> {
        let json_val = parse_json_bytes(manifest_json)?;
        let obj = json_val
            .as_object()
            .ok_or_else(|| VpackError::invalid_format("IVF manifest must be a JSON object"))?;

        if obj.get("schemaVersion").and_then(JsonValue::as_str) != Some(IVF_SCHEMA_VERSION)
            || obj.get("format").and_then(JsonValue::as_str) != Some("ivf_pq4d_mmap_v1")
        {
            return Err(VpackError::invalid_format(
                "unsupported IVFPQ4DIndex manifest schemaVersion or format",
            ));
        }
        let alignment = req_usize(obj, "alignment")?;
        if alignment != ALIGN_64 {
            return Err(VpackError::alignment(format!(
                "IVF mmap alignment must be 64, got {alignment}"
            )));
        }

        let dim = req_usize(obj, "dim")?;
        if dim == 0 || dim % 8 != 0 {
            return Err(VpackError::dim_mismatch(format!(
                "IVFPQ4D dim must be positive and divisible by 8, got {dim}"
            )));
        }
        let nlist = req_usize(obj, "nlist")?;
        let default_nlist = opt_usize(obj, "defaultNlist", 1)?.unwrap_or_else(|| nlist.max(1));
        let num_vectors = req_usize(obj, "numVectors")?;
        let total_blocks = req_usize(obj, "totalBlocks")?;
        let total_bytes = req_usize(obj, "totalBytes")?;
        if total_bytes != index_bin.len() {
            return Err(VpackError::bounds(format!(
                "IVFPQ4D manifest totalBytes={total_bytes} != index.bin len {}",
                index_bin.len()
            )));
        }
        let fwht_seed = obj
            .get("fwhtSeed")
            .and_then(JsonValue::as_u64)
            .ok_or_else(|| VpackError::invalid_format("missing or invalid fwhtSeed"))?;
        let vector_space = opt_non_empty_str(obj, "vectorSpace")?;
        let identity_doc_ids = opt_bool(obj, "identityDocIds")?.unwrap_or(true);

        let total_slots = total_blocks
            .checked_mul(32)
            .ok_or_else(|| VpackError::bounds("totalBlocks * 32 overflow"))?;
        let nlist_plus_one = nlist
            .checked_add(1)
            .ok_or_else(|| VpackError::bounds("nlist + 1 overflow"))?;

        let sections_val = obj
            .get("sections")
            .and_then(JsonValue::as_object)
            .ok_or_else(|| VpackError::invalid_format("missing 'sections' in IVF manifest"))?;
        let sections = validate_aligned_shard(index_bin, *IVF_PQ4D_MAGIC, sections_val)?;

        let (rerank_sections, rerank_f16_bits) = match obj.get("rerankSections") {
            None | Some(JsonValue::Null) => (None, None),
            Some(rr_val) => {
                let rr_obj = rr_val.as_object().ok_or_else(|| {
                    VpackError::invalid_format("rerankSections must be an object or null")
                })?;
                if let Some(rr_bytes) = rerank_bin {
                    let rr_secs = validate_aligned_shard(rr_bytes, *IVF_PQ4D_MAGIC, rr_obj)?;
                    let rr_slice = if let Some(meta) = rr_secs.get("rerank_fp16") {
                        expect_dtype_and_shape(
                            meta,
                            IvfDtype::F16,
                            &[num_vectors, dim],
                            "rerank_fp16",
                        )?;
                        Some(cast_aligned_slice::<u16>(
                            rr_bytes,
                            meta.offset,
                            meta.element_count(),
                            ALIGN_64,
                            "rerank_fp16",
                        )?)
                    } else {
                        None
                    };
                    (Some(rr_secs), rr_slice)
                } else {
                    (None, None)
                }
            }
        };

        let centroids_f32 = bind_req_shaped::<f32>(
            index_bin,
            &sections,
            "centroids_f32",
            IvfDtype::F32,
            &[nlist, dim],
        )?;
        check_all_finite_f32(centroids_f32, "centroids_f32")?;
        let mu_f32 = bind_req_shaped::<f32>(index_bin, &sections, "mu_f32", IvfDtype::F32, &[dim])?;
        check_all_finite_f32(mu_f32, "mu_f32")?;
        let codebook_f32 = bind_req_shaped::<f32>(
            index_bin,
            &sections,
            "codebook_f32",
            IvfDtype::F32,
            &[16, 4],
        )?;
        check_all_finite_f32(codebook_f32, "codebook_f32")?;
        let packed_blocks = bind_req_shaped::<u8>(
            index_bin,
            &sections,
            "packed_blocks",
            IvfDtype::U8,
            &[total_blocks, dim / 8, 32],
        )?;
        let list_block_offsets = bind_req_shaped::<i32>(
            index_bin,
            &sections,
            "list_block_offsets",
            IvfDtype::I32,
            &[nlist_plus_one],
        )?;
        check_monotonic_offsets_i32(list_block_offsets, total_blocks, "list_block_offsets")?;
        let list_sizes =
            bind_req_shaped::<i32>(index_bin, &sections, "list_sizes", IvfDtype::I32, &[nlist])?;
        for (i, &sz) in list_sizes.iter().enumerate() {
            let cap_blocks = list_block_offsets[i + 1] - list_block_offsets[i];
            let cap_slots = i64::from(cap_blocks) * 32;
            if sz < 0 || i64::from(sz) > cap_slots {
                return Err(VpackError::invalid_format(format!(
                    "IVFPQ4D list_sizes[{i}]={sz} exceeds block capacity {cap_slots}"
                )));
            }
        }
        let slot_doc_ids = bind_req_shaped::<i64>(
            index_bin,
            &sections,
            "slot_doc_ids",
            IvfDtype::I64,
            &[total_slots],
        )?;
        let slot_vec_idx = bind_req_shaped::<i32>(
            index_bin,
            &sections,
            "slot_vec_idx",
            IvfDtype::I32,
            &[total_slots],
        )?;
        let slot_scale_bias_f16_bits = bind_req_shaped::<u16>(
            index_bin,
            &sections,
            "slot_scale_bias_f16",
            IvfDtype::F16,
            &[total_slots, 2],
        )?;
        let vec_to_slot = bind_req_shaped::<i32>(
            index_bin,
            &sections,
            "vec_to_slot",
            IvfDtype::I32,
            &[num_vectors],
        )?;
        let doc_ids_i64 = bind_req_shaped::<i64>(
            index_bin,
            &sections,
            "doc_ids_i64",
            IvfDtype::I64,
            &[num_vectors],
        )?;

        let mu_c_norms_f32 = sections
            .contains_key("mu_c_norms_f32")
            .then(|| {
                let s = bind_req_shaped::<f32>(
                    index_bin,
                    &sections,
                    "mu_c_norms_f32",
                    IvfDtype::F32,
                    &[nlist],
                )?;
                check_all_finite_f32(s, "mu_c_norms_f32")?;
                Ok::<_, VpackError>(s)
            })
            .transpose()?;
        let block_to_list = sections
            .contains_key("block_to_list")
            .then(|| {
                let s = bind_req_shaped::<i32>(
                    index_bin,
                    &sections,
                    "block_to_list",
                    IvfDtype::I32,
                    &[total_blocks],
                )?;
                for (bi, &li) in s.iter().enumerate() {
                    if li < 0 || usize::try_from(li).ok().is_none_or(|u| u >= nlist) {
                        return Err(VpackError::invalid_format(format!(
                            "IVFPQ4D block_to_list[{bi}]={li} out of range 0..{nlist}"
                        )));
                    }
                }
                Ok::<_, VpackError>(s)
            })
            .transpose()?;

        let residual_mu_c = opt_bool(obj, "residualMuC")?.unwrap_or(mu_c_norms_f32.is_some());
        let soar_lambda = opt_non_neg_f64(obj, "soarLambda")?.unwrap_or(0.0);
        let soar_spill_frac = opt_non_neg_f64(obj, "soarSpillFrac")?.unwrap_or(0.0);
        let soar_enabled =
            opt_bool(obj, "soarEnabled")?.unwrap_or(soar_spill_frac > 0.0 && nlist > 1);
        let list_slack_blocks = opt_usize(obj, "listSlackBlocks", 0)?.unwrap_or(0);

        let manifest = IvfPq4dManifest {
            total_bytes,
            dim,
            nlist,
            default_nlist,
            num_vectors,
            total_blocks,
            fwht_seed,
            vector_space,
            identity_doc_ids,
            residual_mu_c,
            soar_lambda,
            soar_spill_frac,
            soar_enabled,
            list_slack_blocks,
            sections,
            rerank_sections,
        };

        Ok(Self {
            manifest,
            centroids_f32,
            mu_f32,
            codebook_f32,
            packed_blocks,
            list_block_offsets,
            list_sizes,
            slot_doc_ids,
            slot_vec_idx,
            slot_scale_bias_f16_bits,
            vec_to_slot,
            doc_ids_i64,
            mu_c_norms_f32,
            block_to_list,
            rerank_f16_bits,
        })
    }

    /// Returns parsed manifest metadata.
    #[must_use]
    pub const fn manifest(&self) -> &IvfPq4dManifest {
        &self.manifest
    }

    /// Returns zero-copy coarse centroids (`[nlist, dim]`).
    #[must_use]
    pub const fn centroids_f32(&self) -> &'a [f32] {
        self.centroids_f32
    }

    /// Returns zero-copy global mean vector (`[dim]`).
    #[must_use]
    pub const fn mu_f32(&self) -> &'a [f32] {
        self.mu_f32
    }

    /// Returns zero-copy PQ4D codebook (`[16, 4]`).
    #[must_use]
    pub const fn codebook_f32(&self) -> &'a [f32] {
        self.codebook_f32
    }

    /// Returns zero-copy packed `FastScan` blocks (`[total_blocks, dim/8, 32]`).
    #[must_use]
    pub const fn packed_blocks(&self) -> &'a [u8] {
        self.packed_blocks
    }

    /// Returns zero-copy list block offsets (`[nlist + 1]`).
    #[must_use]
    pub const fn list_block_offsets(&self) -> &'a [i32] {
        self.list_block_offsets
    }

    /// Returns zero-copy per-list active vector counts (`[nlist]`).
    #[must_use]
    pub const fn list_sizes(&self) -> &'a [i32] {
        self.list_sizes
    }

    /// Returns zero-copy slot document IDs (`[total_blocks * 32]`).
    #[must_use]
    pub const fn slot_doc_ids(&self) -> &'a [i64] {
        self.slot_doc_ids
    }

    /// Returns zero-copy slot vector indices (`[total_blocks * 32]`).
    #[must_use]
    pub const fn slot_vec_idx(&self) -> &'a [i32] {
        self.slot_vec_idx
    }

    /// Returns zero-copy slot `(scale, bias)` FP16 bits (`[total_blocks * 32 * 2]`).
    #[must_use]
    pub const fn slot_scale_bias_f16_bits(&self) -> &'a [u16] {
        self.slot_scale_bias_f16_bits
    }

    /// Returns zero-copy `vec_to_slot` mapping (`[num_vectors]`).
    #[must_use]
    pub const fn vec_to_slot(&self) -> &'a [i32] {
        self.vec_to_slot
    }

    /// Returns zero-copy external `doc_ids_i64` (`[num_vectors]`).
    #[must_use]
    pub const fn doc_ids_i64(&self) -> &'a [i64] {
        self.doc_ids_i64
    }

    /// Returns optional per-list `mu_c` norms (`[nlist]`).
    #[must_use]
    pub const fn mu_c_norms_f32(&self) -> Option<&'a [f32]> {
        self.mu_c_norms_f32
    }

    /// Returns optional `block_to_list` mapping (`[total_blocks]`).
    #[must_use]
    pub const fn block_to_list(&self) -> Option<&'a [i32]> {
        self.block_to_list
    }

    /// Returns optional FP16 rerank vectors (`[num_vectors * dim]`).
    #[must_use]
    pub const fn rerank_f16_bits(&self) -> Option<&'a [u16]> {
        self.rerank_f16_bits
    }
}

/// Parsed `ivf_maxsim_mmap_v1` (`FSIVFMS1`) manifest metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IvfMaxSimManifest {
    /// Total aligned byte length of `index.bin`.
    pub total_bytes: usize,
    /// Token embedding dimension.
    pub dim: usize,
    /// Number of coarse IVF token centroids.
    pub nlist: usize,
    /// Default IVF list count.
    pub default_nlist: usize,
    /// Total documents.
    pub num_docs: usize,
    /// Total token vectors.
    pub num_tokens: usize,
    /// Deterministic FWHT seed.
    pub fwht_seed: u64,
    /// Optional `vectorSpace` tag.
    pub vector_space: Option<String>,
    /// Whether `doc_ids_i64` equals `0..num_docs`.
    pub identity_doc_ids: bool,
    /// Validated `index.bin` section descriptors.
    pub sections: BTreeMap<String, IvfSectionMeta>,
    /// Optional `rerank.f16` shard section descriptors.
    pub rerank_sections: Option<BTreeMap<String, IvfSectionMeta>>,
}

/// Zero-copy validated view over an `ivf_maxsim_mmap_v1` (`FSIVFMS1`) shard.
#[derive(Debug, Clone)]
pub struct IvfMaxSimView<'a> {
    manifest: IvfMaxSimManifest,
    centroids_f32: &'a [f32],
    mu_f32: &'a [f32],
    codebook_f32: &'a [f32],
    codes_u32: &'a [u32],
    scale_bias_f16_bits: &'a [u16],
    doc_offsets_i32: &'a [i32],
    doc_ids_i64: &'a [i64],
    centroid_doc_offsets_i32: &'a [i32],
    centroid_doc_ids_i32: &'a [i32],
    rerank_f16_bits: Option<&'a [u16]>,
}

impl<'a> IvfMaxSimView<'a> {
    /// Parses and validates `manifest.json`, `index.bin`, and optional `rerank.f16`.
    ///
    /// # Errors
    /// Returns a `VpackError` if the manifest schema, `FSIVFMS1` magic, 64-byte
    /// alignments, dtypes, shapes, bounds, or non-overlap checks fail.
    #[expect(
        clippy::too_many_lines,
        reason = "single-pass fail-closed validator for all FSIVFMS1 sections"
    )]
    pub fn parse(
        manifest_json: &[u8],
        index_bin: &'a [u8],
        rerank_bin: Option<&'a [u8]>,
    ) -> Result<Self, VpackError> {
        let json_val = parse_json_bytes(manifest_json)?;
        let obj = json_val.as_object().ok_or_else(|| {
            VpackError::invalid_format("IVFMaxSim manifest must be a JSON object")
        })?;

        if obj.get("schemaVersion").and_then(JsonValue::as_str) != Some(IVF_SCHEMA_VERSION)
            || obj.get("format").and_then(JsonValue::as_str) != Some("ivf_maxsim_mmap_v1")
        {
            return Err(VpackError::invalid_format(
                "unsupported IVFMaxSimIndex manifest schemaVersion or format",
            ));
        }
        let alignment = req_usize(obj, "alignment")?;
        if alignment != ALIGN_64 {
            return Err(VpackError::alignment(format!(
                "IVFMaxSim alignment must be 64, got {alignment}"
            )));
        }

        let dim = req_usize(obj, "dim")?;
        if dim == 0 || dim % 32 != 0 {
            return Err(VpackError::dim_mismatch(format!(
                "IVFMaxSim dim must be positive and divisible by 32, got {dim}"
            )));
        }
        let nlist = req_usize(obj, "nlist")?;
        let default_nlist = opt_usize(obj, "defaultNlist", 1)?.unwrap_or_else(|| nlist.max(1));
        let num_docs = req_usize(obj, "numDocs")?;
        let num_tokens = req_usize(obj, "numTokens")?;
        let total_bytes = req_usize(obj, "totalBytes")?;
        if total_bytes != index_bin.len() {
            return Err(VpackError::bounds(format!(
                "IVFMaxSim manifest totalBytes={total_bytes} != index.bin len {}",
                index_bin.len()
            )));
        }
        let fwht_seed = obj
            .get("fwhtSeed")
            .and_then(JsonValue::as_u64)
            .ok_or_else(|| VpackError::invalid_format("missing or invalid fwhtSeed"))?;
        let vector_space = opt_non_empty_str(obj, "vectorSpace")?;
        let identity_doc_ids = opt_bool(obj, "identityDocIds")?.unwrap_or(true);

        let num_docs_plus_one = num_docs
            .checked_add(1)
            .ok_or_else(|| VpackError::bounds("numDocs + 1 overflow"))?;
        let nlist_plus_one = nlist
            .checked_add(1)
            .ok_or_else(|| VpackError::bounds("nlist + 1 overflow"))?;

        let sections_val = obj
            .get("sections")
            .and_then(JsonValue::as_object)
            .ok_or_else(|| {
                VpackError::invalid_format("missing 'sections' in IVFMaxSim manifest")
            })?;
        let sections = validate_aligned_shard(index_bin, *IVF_MAXSIM_MAGIC, sections_val)?;

        let (rerank_sections, rerank_f16_bits) = match obj.get("rerankSections") {
            None | Some(JsonValue::Null) => (None, None),
            Some(rr_val) => {
                let rr_obj = rr_val.as_object().ok_or_else(|| {
                    VpackError::invalid_format("rerankSections must be an object or null")
                })?;
                if let Some(rr_bytes) = rerank_bin {
                    let rr_secs = validate_aligned_shard(rr_bytes, *IVF_MAXSIM_MAGIC, rr_obj)?;
                    let rr_slice = if let Some(meta) = rr_secs.get("rerank_fp16") {
                        expect_dtype_and_shape(
                            meta,
                            IvfDtype::F16,
                            &[num_tokens, dim],
                            "rerank_fp16",
                        )?;
                        Some(cast_aligned_slice::<u16>(
                            rr_bytes,
                            meta.offset,
                            meta.element_count(),
                            ALIGN_64,
                            "rerank_fp16",
                        )?)
                    } else {
                        None
                    };
                    (Some(rr_secs), rr_slice)
                } else {
                    (None, None)
                }
            }
        };

        let centroids_f32 = bind_req_shaped::<f32>(
            index_bin,
            &sections,
            "centroids_f32",
            IvfDtype::F32,
            &[nlist, dim],
        )?;
        check_all_finite_f32(centroids_f32, "centroids_f32")?;
        let mu_f32 = bind_req_shaped::<f32>(index_bin, &sections, "mu_f32", IvfDtype::F32, &[dim])?;
        check_all_finite_f32(mu_f32, "mu_f32")?;
        let codebook_f32 = bind_req_shaped::<f32>(
            index_bin,
            &sections,
            "codebook_f32",
            IvfDtype::F32,
            &[16, 4],
        )?;
        check_all_finite_f32(codebook_f32, "codebook_f32")?;
        let codes_u32 = bind_req_shaped::<u32>(
            index_bin,
            &sections,
            "codes_u32",
            IvfDtype::U32,
            &[num_tokens, dim / 32],
        )?;
        let scale_bias_f16_bits = bind_req_shaped::<u16>(
            index_bin,
            &sections,
            "scale_bias_f16",
            IvfDtype::F16,
            &[num_tokens, 2],
        )?;
        let doc_offsets_i32 = bind_req_shaped::<i32>(
            index_bin,
            &sections,
            "doc_offsets_i32",
            IvfDtype::I32,
            &[num_docs_plus_one],
        )?;
        check_monotonic_offsets_i32(doc_offsets_i32, num_tokens, "doc_offsets_i32")?;
        let doc_ids_i64 = bind_req_shaped::<i64>(
            index_bin,
            &sections,
            "doc_ids_i64",
            IvfDtype::I64,
            &[num_docs],
        )?;
        let centroid_doc_offsets_i32 = bind_req_shaped::<i32>(
            index_bin,
            &sections,
            "centroid_doc_offsets_i32",
            IvfDtype::I32,
            &[nlist_plus_one],
        )?;
        let cd_meta = sections.get("centroid_doc_ids_i32").ok_or_else(|| {
            VpackError::invalid_format("missing required IVF section 'centroid_doc_ids_i32'")
        })?;
        if cd_meta.shape.len() != 1 {
            return Err(VpackError::invalid_format(format!(
                "IVF section 'centroid_doc_ids_i32' must be 1D, got shape {:?}",
                cd_meta.shape
            )));
        }
        let cd_len = cd_meta.shape[0];
        check_monotonic_offsets_i32(centroid_doc_offsets_i32, cd_len, "centroid_doc_offsets_i32")?;
        let centroid_doc_ids_i32 = bind_req_shaped::<i32>(
            index_bin,
            &sections,
            "centroid_doc_ids_i32",
            IvfDtype::I32,
            &[cd_len],
        )?;

        let manifest = IvfMaxSimManifest {
            total_bytes,
            dim,
            nlist,
            default_nlist,
            num_docs,
            num_tokens,
            fwht_seed,
            vector_space,
            identity_doc_ids,
            sections,
            rerank_sections,
        };

        Ok(Self {
            manifest,
            centroids_f32,
            mu_f32,
            codebook_f32,
            codes_u32,
            scale_bias_f16_bits,
            doc_offsets_i32,
            doc_ids_i64,
            centroid_doc_offsets_i32,
            centroid_doc_ids_i32,
            rerank_f16_bits,
        })
    }

    /// Returns parsed manifest metadata.
    #[must_use]
    pub const fn manifest(&self) -> &IvfMaxSimManifest {
        &self.manifest
    }

    /// Returns zero-copy centroids (`[nlist, dim]`).
    #[must_use]
    pub const fn centroids_f32(&self) -> &'a [f32] {
        self.centroids_f32
    }

    /// Returns zero-copy mean vector (`[dim]`).
    #[must_use]
    pub const fn mu_f32(&self) -> &'a [f32] {
        self.mu_f32
    }

    /// Returns zero-copy PQ4D codebook (`[16, 4]`).
    #[must_use]
    pub const fn codebook_f32(&self) -> &'a [f32] {
        self.codebook_f32
    }

    /// Returns zero-copy token PQ4D codes (`[num_tokens, dim/32]`).
    #[must_use]
    pub const fn codes_u32(&self) -> &'a [u32] {
        self.codes_u32
    }

    /// Returns zero-copy token `(scale, bias)` FP16 bits (`[num_tokens * 2]`).
    #[must_use]
    pub const fn scale_bias_f16_bits(&self) -> &'a [u16] {
        self.scale_bias_f16_bits
    }

    /// Returns zero-copy `doc_offsets_i32` (`[num_docs + 1]`).
    #[must_use]
    pub const fn doc_offsets_i32(&self) -> &'a [i32] {
        self.doc_offsets_i32
    }

    /// Returns zero-copy external `doc_ids_i64` (`[num_docs]`).
    #[must_use]
    pub const fn doc_ids_i64(&self) -> &'a [i64] {
        self.doc_ids_i64
    }

    /// Returns zero-copy `centroid_doc_offsets_i32` (`[nlist + 1]`).
    #[must_use]
    pub const fn centroid_doc_offsets_i32(&self) -> &'a [i32] {
        self.centroid_doc_offsets_i32
    }

    /// Returns zero-copy `centroid_doc_ids_i32`.
    #[must_use]
    pub const fn centroid_doc_ids_i32(&self) -> &'a [i32] {
        self.centroid_doc_ids_i32
    }

    /// Returns optional FP16 token rerank vectors (`[num_tokens * dim]`).
    #[must_use]
    pub const fn rerank_f16_bits(&self) -> Option<&'a [u16]> {
        self.rerank_f16_bits
    }
}

/// Named array entry for writing 64-byte-aligned `ivf_mmap_v1` shards.
#[derive(Debug, Clone)]
pub struct ShardSectionInput<'a> {
    /// Section name inside `manifest.json`.
    pub name: &'a str,
    /// Element dtype.
    pub dtype: IvfDtype,
    /// Tensor dimensions.
    pub shape: &'a [usize],
    /// Raw little-endian byte payload matching `product(shape) * dtype.itemsize()`.
    pub data: &'a [u8],
}

/// Serialized 64-byte-aligned `ivf_mmap_v1` binary shard plus section metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WrittenShard {
    /// Aligned shard bytes (`magic.ljust(64, 0)` + 64B-aligned sections + 64B tail pad).
    pub bytes: AlignedBytes,
    /// Section metadata map ready for `manifest.json`.
    pub sections: BTreeMap<String, IvfSectionMeta>,
}

/// Writes a 64-byte-aligned binary shard matching Python `_write_aligned_shard` byte-for-byte.
///
/// # Errors
/// Returns a `VpackError` if any section payload length disagrees with `shape * dtype.itemsize()`.
pub fn write_aligned_shard(
    magic: &[u8; 8],
    sections_in: &[ShardSectionInput<'_>],
) -> Result<WrittenShard, VpackError> {
    let mut raw = Vec::new();
    raw.extend_from_slice(magic);
    raw.resize(ALIGN_64, 0u8);

    let mut sections_out = BTreeMap::new();
    for item in sections_in {
        if sections_out.contains_key(item.name) {
            return Err(VpackError::invalid_argument(format!(
                "duplicate IVF shard section name '{}'",
                item.name
            )));
        }
        let count: usize = item.shape.iter().try_fold(1usize, |acc, &d| {
            acc.checked_mul(d)
                .ok_or_else(|| VpackError::bounds("shard shape product overflow"))
        })?;
        let expected_bytes = count
            .checked_mul(item.dtype.itemsize())
            .ok_or_else(|| VpackError::bounds("shard section byte count overflow"))?;
        if item.data.len() != expected_bytes {
            return Err(VpackError::invalid_argument(format!(
                "shard section '{}' data len {} != expected {expected_bytes}",
                item.name,
                item.data.len()
            )));
        }
        let offset = align_up(raw.len(), ALIGN_64)
            .ok_or_else(|| VpackError::bounds("shard offset overflow"))?;
        raw.resize(offset, 0u8);
        raw.extend_from_slice(item.data);
        sections_out.insert(
            item.name.to_string(),
            IvfSectionMeta {
                offset,
                nbytes: item.data.len(),
                dtype: item.dtype,
                shape: item.shape.to_vec(),
            },
        );
    }

    let total_bytes = align_up(raw.len(), ALIGN_64)
        .ok_or_else(|| VpackError::bounds("shard total_bytes overflow"))?;
    raw.resize(total_bytes, 0u8);

    Ok(WrittenShard {
        bytes: AlignedBytes::from_slice(&raw),
        sections: sections_out,
    })
}

/// Serializes an `ivf_pq4d_mmap_v1` `manifest.json` matching Python `save_mmap`.
///
/// # Errors
/// Returns a `VpackError` if any metadata integer exceeds JSON `i64` or float is non-finite.
pub fn write_ivf_pq4d_manifest_json(manifest: &IvfPq4dManifest) -> Result<Vec<u8>, VpackError> {
    if !manifest.soar_lambda.is_finite() || manifest.soar_lambda < 0.0 {
        return Err(VpackError::invalid_argument(
            "soarLambda must be a finite float >= 0.0",
        ));
    }
    if !manifest.soar_spill_frac.is_finite() || manifest.soar_spill_frac < 0.0 {
        return Err(VpackError::invalid_argument(
            "soarSpillFrac must be a finite float >= 0.0",
        ));
    }
    let mut root = BTreeMap::new();
    root.insert(
        "schemaVersion".to_string(),
        JsonValue::String(IVF_SCHEMA_VERSION.to_string()),
    );
    root.insert(
        "format".to_string(),
        JsonValue::String("ivf_pq4d_mmap_v1".to_string()),
    );
    root.insert("alignment".to_string(), JsonValue::Int(64));
    root.insert(
        "totalBytes".to_string(),
        JsonValue::Int(to_i64(manifest.total_bytes)?),
    );
    root.insert("dim".to_string(), JsonValue::Int(to_i64(manifest.dim)?));
    root.insert("nlist".to_string(), JsonValue::Int(to_i64(manifest.nlist)?));
    root.insert(
        "defaultNlist".to_string(),
        JsonValue::Int(to_i64(manifest.default_nlist)?),
    );
    root.insert(
        "numVectors".to_string(),
        JsonValue::Int(to_i64(manifest.num_vectors)?),
    );
    root.insert(
        "totalBlocks".to_string(),
        JsonValue::Int(to_i64(manifest.total_blocks)?),
    );
    root.insert("fwhtSeed".to_string(), u64_to_json(manifest.fwht_seed));
    root.insert(
        "vectorSpace".to_string(),
        match &manifest.vector_space {
            Some(vs) => JsonValue::String(vs.clone()),
            None => JsonValue::Null,
        },
    );
    root.insert(
        "identityDocIds".to_string(),
        JsonValue::Bool(manifest.identity_doc_ids),
    );
    root.insert(
        "sections".to_string(),
        sections_to_json(&manifest.sections)?,
    );
    root.insert(
        "rerankSections".to_string(),
        match &manifest.rerank_sections {
            Some(rr) => sections_to_json(rr)?,
            None => JsonValue::Null,
        },
    );
    if manifest.residual_mu_c {
        root.insert("residualMuC".to_string(), JsonValue::Bool(true));
    }
    if manifest.soar_lambda > 0.0 {
        root.insert(
            "soarLambda".to_string(),
            JsonValue::Float(manifest.soar_lambda),
        );
    }
    if manifest.soar_spill_frac > 0.0 {
        root.insert(
            "soarSpillFrac".to_string(),
            JsonValue::Float(manifest.soar_spill_frac),
        );
    }
    if manifest.soar_enabled {
        root.insert("soarEnabled".to_string(), JsonValue::Bool(true));
    }
    if manifest.list_slack_blocks > 0 {
        root.insert(
            "listSlackBlocks".to_string(),
            JsonValue::Int(to_i64(manifest.list_slack_blocks)?),
        );
    }
    Ok(write_canonical_json(&JsonValue::Object(root))?.into_bytes())
}

/// Serializes an `ivf_maxsim_mmap_v1` `manifest.json` matching Python `save_mmap`.
///
/// # Errors
/// Returns a `VpackError` if any metadata integer exceeds JSON `i64`.
pub fn write_ivf_maxsim_manifest_json(manifest: &IvfMaxSimManifest) -> Result<Vec<u8>, VpackError> {
    let mut root = BTreeMap::new();
    root.insert(
        "schemaVersion".to_string(),
        JsonValue::String(IVF_SCHEMA_VERSION.to_string()),
    );
    root.insert(
        "format".to_string(),
        JsonValue::String("ivf_maxsim_mmap_v1".to_string()),
    );
    root.insert("alignment".to_string(), JsonValue::Int(64));
    root.insert(
        "totalBytes".to_string(),
        JsonValue::Int(to_i64(manifest.total_bytes)?),
    );
    root.insert("dim".to_string(), JsonValue::Int(to_i64(manifest.dim)?));
    root.insert("nlist".to_string(), JsonValue::Int(to_i64(manifest.nlist)?));
    root.insert(
        "defaultNlist".to_string(),
        JsonValue::Int(to_i64(manifest.default_nlist)?),
    );
    root.insert(
        "numDocs".to_string(),
        JsonValue::Int(to_i64(manifest.num_docs)?),
    );
    root.insert(
        "numTokens".to_string(),
        JsonValue::Int(to_i64(manifest.num_tokens)?),
    );
    root.insert("fwhtSeed".to_string(), u64_to_json(manifest.fwht_seed));
    root.insert(
        "vectorSpace".to_string(),
        match &manifest.vector_space {
            Some(vs) => JsonValue::String(vs.clone()),
            None => JsonValue::Null,
        },
    );
    root.insert(
        "identityDocIds".to_string(),
        JsonValue::Bool(manifest.identity_doc_ids),
    );
    root.insert(
        "sections".to_string(),
        sections_to_json(&manifest.sections)?,
    );
    root.insert(
        "rerankSections".to_string(),
        match &manifest.rerank_sections {
            Some(rr) => sections_to_json(rr)?,
            None => JsonValue::Null,
        },
    );
    Ok(write_canonical_json(&JsonValue::Object(root))?.into_bytes())
}

fn validate_aligned_shard(
    bin: &[u8],
    expected_magic: [u8; 8],
    sections_obj: &BTreeMap<String, JsonValue>,
) -> Result<BTreeMap<String, IvfSectionMeta>, VpackError> {
    if bin.len() < ALIGN_64 {
        return Err(VpackError::bounds(format!(
            "truncated IVF mmap shard ({} bytes < 64)",
            bin.len()
        )));
    }
    if bin[..8] != expected_magic {
        return Err(VpackError::invalid_format("invalid IVF mmap shard magic"));
    }

    let mut out = BTreeMap::new();
    let mut intervals: Vec<(usize, usize, &str)> = Vec::new();
    for (sec_name, meta_val) in sections_obj {
        let meta = meta_val.as_object().ok_or_else(|| {
            VpackError::invalid_format(format!("malformed IVF section '{sec_name}'"))
        })?;
        let offset = req_usize(meta, "offset")?;
        let nbytes = req_usize(meta, "nbytes")?;
        let dtype_str = meta
            .get("dtype")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| {
                VpackError::invalid_format(format!("missing dtype for section '{sec_name}'"))
            })?;
        let dtype = IvfDtype::from_numpy_str(dtype_str)?;
        let shape_arr = meta
            .get("shape")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| {
                VpackError::invalid_format(format!("missing shape for section '{sec_name}'"))
            })?;
        let mut shape = Vec::with_capacity(shape_arr.len());
        let mut count = 1usize;
        for dim_val in shape_arr {
            let d = dim_val.as_usize().ok_or_else(|| {
                VpackError::invalid_format(format!(
                    "invalid negative/non-int shape in '{sec_name}'"
                ))
            })?;
            shape.push(d);
            count = count.checked_mul(d).ok_or_else(|| {
                VpackError::bounds(format!("shape product overflow in '{sec_name}'"))
            })?;
        }
        if offset < ALIGN_64 || offset % ALIGN_64 != 0 {
            return Err(VpackError::alignment(format!(
                "IVF section '{sec_name}' offset {offset} is not 64-byte aligned"
            )));
        }
        let end = offset
            .checked_add(nbytes)
            .ok_or_else(|| VpackError::bounds(format!("IVF section '{sec_name}' end overflow")))?;
        if end > bin.len() {
            return Err(VpackError::bounds(format!(
                "IVF section '{sec_name}' [{offset}, {end}) exceeds shard len {}",
                bin.len()
            )));
        }
        let expected_nbytes = count
            .checked_mul(dtype.itemsize())
            .ok_or_else(|| VpackError::bounds(format!("byte size overflow in '{sec_name}'")))?;
        if expected_nbytes != nbytes {
            return Err(VpackError::invalid_format(format!(
                "IVF section '{sec_name}' nbytes={nbytes} != shape*itemsize={expected_nbytes}"
            )));
        }
        if nbytes > 0 {
            intervals.push((offset, end, sec_name.as_str()));
        }
        out.insert(
            sec_name.clone(),
            IvfSectionMeta {
                offset,
                nbytes,
                dtype,
                shape,
            },
        );
    }

    validate_non_overlapping(&mut intervals)?;
    Ok(out)
}

fn expect_dtype_and_shape(
    meta: &IvfSectionMeta,
    expected_dtype: IvfDtype,
    expected_shape: &[usize],
    name: &str,
) -> Result<(), VpackError> {
    if meta.dtype != expected_dtype {
        return Err(VpackError::invalid_format(format!(
            "IVF section '{name}' dtype '{}' != expected '{}'",
            meta.dtype.as_numpy_str(),
            expected_dtype.as_numpy_str()
        )));
    }
    if meta.shape.as_slice() != expected_shape {
        return Err(VpackError::dim_mismatch(format!(
            "IVF section '{name}' shape {:?} != expected {:?}",
            meta.shape, expected_shape
        )));
    }
    Ok(())
}

fn bind_req_shaped<'a, T: bytemuck::Pod>(
    bin: &'a [u8],
    sections: &BTreeMap<String, IvfSectionMeta>,
    name: &str,
    dtype: IvfDtype,
    expected_shape: &[usize],
) -> Result<&'a [T], VpackError> {
    let meta = sections.get(name).ok_or_else(|| {
        VpackError::invalid_format(format!("missing required IVF section '{name}'"))
    })?;
    expect_dtype_and_shape(meta, dtype, expected_shape, name)?;
    cast_aligned_slice::<T>(bin, meta.offset, meta.element_count(), ALIGN_64, name)
}

fn check_all_finite_f32(vals: &[f32], name: &str) -> Result<(), VpackError> {
    if vals.iter().any(|v| !v.is_finite()) {
        return Err(VpackError::non_finite(format!(
            "IVF section '{name}' contains non-finite values"
        )));
    }
    Ok(())
}

fn check_monotonic_offsets_i32(
    offsets: &[i32],
    expected_end: usize,
    name: &str,
) -> Result<(), VpackError> {
    if offsets.is_empty()
        || offsets[0] != 0
        || usize::try_from(*offsets.last().unwrap_or(&-1)).ok() != Some(expected_end)
        || offsets.windows(2).any(|w| w[1] < w[0])
    {
        return Err(VpackError::invalid_format(format!(
            "IVF section '{name}' endpoints or monotonicity invalid (expected 0..={expected_end})"
        )));
    }
    Ok(())
}

fn opt_bool(map: &BTreeMap<String, JsonValue>, key: &str) -> Result<Option<bool>, VpackError> {
    match map.get(key) {
        None => Ok(None),
        Some(v) => v
            .as_bool()
            .map(Some)
            .ok_or_else(|| VpackError::invalid_format(format!("IVF field '{key}' must be bool"))),
    }
}

fn opt_non_neg_f64(
    map: &BTreeMap<String, JsonValue>,
    key: &str,
) -> Result<Option<f64>, VpackError> {
    match map.get(key) {
        None => Ok(None),
        Some(v) => v
            .as_f64()
            .filter(|x| x.is_finite() && *x >= 0.0)
            .map(Some)
            .ok_or_else(|| {
                VpackError::invalid_format(format!("IVF field '{key}' must be finite float >= 0.0"))
            }),
    }
}

fn opt_usize(
    map: &BTreeMap<String, JsonValue>,
    key: &str,
    min_val: usize,
) -> Result<Option<usize>, VpackError> {
    match map.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(v) => v
            .as_usize()
            .filter(|&x| x >= min_val)
            .map(Some)
            .ok_or_else(|| {
                VpackError::invalid_format(format!(
                    "IVF field '{key}' must be an integer >= {min_val}"
                ))
            }),
    }
}

fn opt_non_empty_str(
    map: &BTreeMap<String, JsonValue>,
    key: &str,
) -> Result<Option<String>, VpackError> {
    match map.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(v) => {
            let s = v.as_str().ok_or_else(|| {
                VpackError::invalid_format(format!("IVF field '{key}' must be string or null"))
            })?;
            if s.trim().is_empty() {
                return Err(VpackError::invalid_format(format!(
                    "IVF field '{key}' must be non-empty when present"
                )));
            }
            Ok(Some(s.to_string()))
        }
    }
}

fn u64_to_json(v: u64) -> JsonValue {
    match i64::try_from(v) {
        Ok(n) => JsonValue::Int(n),
        Err(_) => JsonValue::Uint(v),
    }
}

fn sections_to_json(sections: &BTreeMap<String, IvfSectionMeta>) -> Result<JsonValue, VpackError> {
    let mut map = BTreeMap::new();
    for (name, meta) in sections {
        let mut obj = BTreeMap::new();
        obj.insert("offset".to_string(), JsonValue::Int(to_i64(meta.offset)?));
        obj.insert("nbytes".to_string(), JsonValue::Int(to_i64(meta.nbytes)?));
        obj.insert(
            "dtype".to_string(),
            JsonValue::String(meta.dtype.as_numpy_str().to_string()),
        );
        let mut shape_json = Vec::with_capacity(meta.shape.len());
        for &d in &meta.shape {
            shape_json.push(JsonValue::Int(to_i64(d)?));
        }
        obj.insert("shape".to_string(), JsonValue::Array(shape_json));
        map.insert(name.clone(), JsonValue::Object(obj));
    }
    Ok(JsonValue::Object(map))
}

fn req_usize(map: &BTreeMap<String, JsonValue>, key: &str) -> Result<usize, VpackError> {
    map.get(key)
        .and_then(JsonValue::as_usize)
        .ok_or_else(|| VpackError::invalid_format(format!("missing/invalid integer '{key}'")))
}

fn to_i64(v: usize) -> Result<i64, VpackError> {
    i64::try_from(v).map_err(|err| VpackError::bounds(format!("integer exceeds i64 range: {err}")))
}

const fn assert_send_sync<T: Send + Sync>() {}
const _: () = assert_send_sync::<IvfPq4dView<'static>>();
const _: () = assert_send_sync::<IvfMaxSimView<'static>>();

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::{
        IVF_MAXSIM_MAGIC, IVF_PQ4D_MAGIC, IvfDtype, IvfMaxSimManifest, IvfMaxSimView,
        IvfPq4dManifest, IvfPq4dView, ShardSectionInput, write_aligned_shard,
        write_ivf_maxsim_manifest_json, write_ivf_pq4d_manifest_json,
    };

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "integration test covering full PQ4D and MaxSim shard roundtrips"
    )]
    fn roundtrip_ivf_pq4d_and_maxsim_shards() {
        let dim = 128;
        let nlist = 2;
        let n_vecs = 4;
        let total_blocks = 2;
        let centroids = vec![0.1_f32; nlist * dim];
        let mu = vec![0.0_f32; dim];
        let codebook = vec![0.25_f32; 64];
        let packed_blocks = vec![7u8; total_blocks * (dim / 8) * 32];
        let list_block_offsets = [0i32, 1, 2];
        let list_sizes = [2i32, 2];
        let slot_doc_ids = vec![0i64; total_blocks * 32];
        let slot_vec_idx = vec![0i32; total_blocks * 32];
        let slot_sb = vec![0x3C00_u16; total_blocks * 32 * 2];
        let vec_to_slot = [0i32, 1, 32, 33];
        let doc_ids = [0i64, 1, 2, 3];

        let shard = write_aligned_shard(
            IVF_PQ4D_MAGIC,
            &[
                ShardSectionInput {
                    name: "centroids_f32",
                    dtype: IvfDtype::F32,
                    shape: &[nlist, dim],
                    data: bytemuck::cast_slice(&centroids),
                },
                ShardSectionInput {
                    name: "mu_f32",
                    dtype: IvfDtype::F32,
                    shape: &[dim],
                    data: bytemuck::cast_slice(&mu),
                },
                ShardSectionInput {
                    name: "codebook_f32",
                    dtype: IvfDtype::F32,
                    shape: &[16, 4],
                    data: bytemuck::cast_slice(&codebook),
                },
                ShardSectionInput {
                    name: "packed_blocks",
                    dtype: IvfDtype::U8,
                    shape: &[total_blocks, dim / 8, 32],
                    data: &packed_blocks,
                },
                ShardSectionInput {
                    name: "list_block_offsets",
                    dtype: IvfDtype::I32,
                    shape: &[nlist + 1],
                    data: bytemuck::cast_slice(&list_block_offsets),
                },
                ShardSectionInput {
                    name: "list_sizes",
                    dtype: IvfDtype::I32,
                    shape: &[nlist],
                    data: bytemuck::cast_slice(&list_sizes),
                },
                ShardSectionInput {
                    name: "slot_doc_ids",
                    dtype: IvfDtype::I64,
                    shape: &[total_blocks * 32],
                    data: bytemuck::cast_slice(&slot_doc_ids),
                },
                ShardSectionInput {
                    name: "slot_vec_idx",
                    dtype: IvfDtype::I32,
                    shape: &[total_blocks * 32],
                    data: bytemuck::cast_slice(&slot_vec_idx),
                },
                ShardSectionInput {
                    name: "slot_scale_bias_f16",
                    dtype: IvfDtype::F16,
                    shape: &[total_blocks * 32, 2],
                    data: bytemuck::cast_slice(&slot_sb),
                },
                ShardSectionInput {
                    name: "vec_to_slot",
                    dtype: IvfDtype::I32,
                    shape: &[n_vecs],
                    data: bytemuck::cast_slice(&vec_to_slot),
                },
                ShardSectionInput {
                    name: "doc_ids_i64",
                    dtype: IvfDtype::I64,
                    shape: &[n_vecs],
                    data: bytemuck::cast_slice(&doc_ids),
                },
            ],
        )
        .expect("write pq4d shard");

        let manifest = IvfPq4dManifest {
            total_bytes: shard.bytes.len(),
            dim,
            nlist,
            default_nlist: nlist,
            num_vectors: n_vecs,
            total_blocks,
            fwht_seed: 2026,
            vector_space: None,
            identity_doc_ids: true,
            residual_mu_c: false,
            soar_lambda: 0.0,
            soar_spill_frac: 0.0,
            soar_enabled: false,
            list_slack_blocks: 0,
            sections: shard.sections,
            rerank_sections: None,
        };
        let manifest_bytes = write_ivf_pq4d_manifest_json(&manifest).expect("manifest json");
        let view =
            IvfPq4dView::parse(&manifest_bytes, shard.bytes.as_bytes(), None).expect("parse");
        assert_eq!(view.doc_ids_i64(), &doc_ids);
        assert_eq!(view.list_sizes(), &list_sizes);
        assert_eq!(view.packed_blocks(), packed_blocks.as_slice());

        // MaxSim shard roundtrip
        let codes_u32 = vec![0xABCD_1234_u32; n_vecs * (dim / 32)];
        let sb_ms = vec![0x3C00_u16; n_vecs * 2];
        let doc_offs = [0i32, 2, 4];
        let doc_ids_ms = [0i64, 1];
        let cent_offs = [0i32, 1, 2];
        let cent_docs = [0i32, 1];
        let ms_shard = write_aligned_shard(
            IVF_MAXSIM_MAGIC,
            &[
                ShardSectionInput {
                    name: "centroids_f32",
                    dtype: IvfDtype::F32,
                    shape: &[nlist, dim],
                    data: bytemuck::cast_slice(&centroids),
                },
                ShardSectionInput {
                    name: "mu_f32",
                    dtype: IvfDtype::F32,
                    shape: &[dim],
                    data: bytemuck::cast_slice(&mu),
                },
                ShardSectionInput {
                    name: "codebook_f32",
                    dtype: IvfDtype::F32,
                    shape: &[16, 4],
                    data: bytemuck::cast_slice(&codebook),
                },
                ShardSectionInput {
                    name: "codes_u32",
                    dtype: IvfDtype::U32,
                    shape: &[n_vecs, dim / 32],
                    data: bytemuck::cast_slice(&codes_u32),
                },
                ShardSectionInput {
                    name: "scale_bias_f16",
                    dtype: IvfDtype::F16,
                    shape: &[n_vecs, 2],
                    data: bytemuck::cast_slice(&sb_ms),
                },
                ShardSectionInput {
                    name: "doc_offsets_i32",
                    dtype: IvfDtype::I32,
                    shape: &[3],
                    data: bytemuck::cast_slice(&doc_offs),
                },
                ShardSectionInput {
                    name: "doc_ids_i64",
                    dtype: IvfDtype::I64,
                    shape: &[2],
                    data: bytemuck::cast_slice(&doc_ids_ms),
                },
                ShardSectionInput {
                    name: "centroid_doc_offsets_i32",
                    dtype: IvfDtype::I32,
                    shape: &[nlist + 1],
                    data: bytemuck::cast_slice(&cent_offs),
                },
                ShardSectionInput {
                    name: "centroid_doc_ids_i32",
                    dtype: IvfDtype::I32,
                    shape: &[2],
                    data: bytemuck::cast_slice(&cent_docs),
                },
            ],
        )
        .expect("write maxsim shard");
        let ms_manifest = IvfMaxSimManifest {
            total_bytes: ms_shard.bytes.len(),
            dim,
            nlist,
            default_nlist: nlist,
            num_docs: 2,
            num_tokens: n_vecs,
            fwht_seed: 2026,
            vector_space: None,
            identity_doc_ids: true,
            sections: ms_shard.sections,
            rerank_sections: None,
        };
        let ms_manifest_bytes = write_ivf_maxsim_manifest_json(&ms_manifest).expect("ms manifest");
        let ms_view = IvfMaxSimView::parse(&ms_manifest_bytes, ms_shard.bytes.as_bytes(), None)
            .expect("parse");
        assert_eq!(ms_view.codes_u32(), codes_u32.as_slice());
        assert_eq!(ms_view.centroid_doc_ids_i32(), &cent_docs);
    }
}
