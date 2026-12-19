//! Unified owned `.vpack v3` + Split-OSQ-4b index engine for native and WASM callers.
//!
//! Binds validated `.vpack v3` containers (or streaming `SplitOsq4bIndex`
//! builds), optional external rerank sidecars (`FP16`, `Packed10`, `Grouped9`),
//! cached rotation signs, and `alpha*(q)` cone projection into one zero-overhead
//! search handle.

// Rust guideline compliant 2026-02-21

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;

use crate::codecs::cone::{
    CachedRotSigns, QueryConeProjMode, QueryMath, compute_mu_n2, prepare_v3_query_impl,
};
use crate::codecs::gw1b::{Gw1bQueryMode, topk_gw1b_f32_norms};
use crate::codecs::osq::{topk_osq_2b_fastscan_f32_sb, topk_osq_4b_f32_sb};
use crate::codecs::pq4d::{BandQuicConfig, pack_pq4d_fastscan_blocks, topk_pq4d_f32_sb};
use crate::codecs::rerank::{Grouped9View, Packed10View, RerankView};
use crate::codecs::split_osq::{SplitOsq4bIndex, StreamingSplitOsqBuilder};
use crate::error::VpackError;
use crate::format::view::{AlignedBytes, checked_add_len, checked_mul_len, read_le_u64};
use crate::format::vpack_v3::{
    PackedRerankPrecision, QuantMode, SectionSpan, VPACK_V3_MAGIC, VPACK_V3_SCHEMA_VERSION,
    VpackCodec, VpackV3Header, VpackV3View,
};
use crate::fp16::{f16_bits_to_f32, f32_to_f16_bits};
use crate::json::{JsonValue, write_canonical_json};
use crate::sha256::sha256_prefixed_hex;
use crate::topk::{
    AllowBitset, UNFILLED_SENTINEL_ID, UNFILLED_SENTINEL_SCORE, fill_non_finite_topk,
};

/// Owned external rerank sidecar payload validated against index `(N, input_dim)`.
#[derive(Debug, Clone)]
enum ExternalRerank {
    Fp16(AlignedBytes),
    Packed(PackedRerankPrecision, Vec<u8>),
}

/// Owned dense search index backed by `.vpack v3` bytes or Split `1b + 3b` `OSQ-4b`.
#[derive(Debug, Clone)]
pub struct VpackIndex {
    inner: VpackIndexKind,
    cone_mode: QueryConeProjMode,
    gw1b_mode: Gw1bQueryMode,
    python_shortlists: bool,
    band_quic_cfg: BandQuicConfig,
}

#[derive(Debug, Clone)]
#[expect(
    clippy::large_enum_variant,
    reason = "VpackIndex is constructed once per loaded index handle and avoids double indirection"
)]
enum VpackIndexKind {
    VpackV3 {
        raw: AlignedBytes,
        header: VpackV3Header,
        input_dim: usize,
        mu_f32: Vec<f32>,
        mu_n2: f64,
        signs: CachedRotSigns,
        codes_span: Option<SectionSpan>,
        scale_bias_f32: Vec<f32>,
        norms_f32: Vec<f32>,
        codebook_f32: Option<Vec<f32>>,
        pca_mean_f32: Option<Vec<f32>>,
        pca_proj_f16: Option<Vec<u16>>,
        rerank_f16_span: Option<SectionSpan>,
        packed_rerank_span: Option<SectionSpan>,
        pq4d_fastscan: Option<Vec<u8>>,
        external_rerank: Option<ExternalRerank>,
    },
    SplitOsq4b {
        index: SplitOsq4bIndex,
        external_rerank: Option<ExternalRerank>,
    },
}

fn round_query_fp16(query: &mut [f32]) {
    for x in query {
        *x = f16_bits_to_f32(f32_to_f16_bits(*x));
    }
}

impl VpackIndex {
    /// Parses a `.vpack v3` buffer and optional external rerank sidecar (`FP16`/`Packed10`/`Grouped9`).
    ///
    /// # Errors
    /// Returns a `VpackError` if container validation, refinement digest verification,
    /// rotation initialization, or sidecar sizing fails.
    pub fn from_vpack_bytes(
        vpack_bytes: &[u8],
        rerank_bytes: Option<&[u8]>,
    ) -> Result<Self, VpackError> {
        let raw = AlignedBytes::from_slice(vpack_bytes);
        let view = VpackV3View::parse(raw.as_bytes())?;
        let header = view.header().clone();
        // Check declared refinement bytes once on load. A sidecar may be omitted for stage-one search.
        if let Some(expected) = header.packed_rerank_digest.as_deref() {
            for payload in view.packed_rerank_bytes().into_iter().chain(rerank_bytes) {
                if sha256_prefixed_hex(payload) != expected {
                    return Err(VpackError::invalid_format(
                        "packed refinement digest mismatch",
                    ));
                }
            }
        } else if let (Some(expected), Some(payload)) =
            (header.rerank_sidecar_sha256.as_deref(), rerank_bytes)
        {
            if !sha256_prefixed_hex(payload).eq_ignore_ascii_case(expected.trim()) {
                return Err(VpackError::invalid_format("rerank sidecar digest mismatch"));
            }
        }
        let mu_f32 = view.mu_f32().to_vec();
        let pca_mean_f32 = view.pca_mean_f32().map(<[f32]>::to_vec);
        let pca_proj_f16 = view.pca_proj_f16_bits().map(<[u16]>::to_vec);
        let input_dim = pca_mean_f32.as_ref().map_or(header.dim, Vec::len);
        let center_mu = pca_mean_f32.as_deref().unwrap_or(&mu_f32);
        let mu_n2 = compute_mu_n2(center_mu);
        let signs = CachedRotSigns::build(header.rot_mode, header.dim, header.fwht_seed)?;

        let codes_span = header
            .sections
            .get("codes")
            .or_else(|| header.sections.get("codes_u32"))
            .copied();
        let scale_bias_f32 = view
            .scale_bias_f16_bits()
            .map(|bits| bits.iter().map(|&b| f16_bits_to_f32(b)).collect())
            .unwrap_or_default();
        let norms_f32 = view
            .norms_f16_bits()
            .map(|bits| bits.iter().map(|&b| f16_bits_to_f32(b)).collect())
            .unwrap_or_default();
        let codebook_f32 = view.codebook_f32().map(<[f32]>::to_vec);
        let rerank_f16_span = header
            .sections
            .get("rerank_f16")
            .or_else(|| header.sections.get("rerank_fp16"))
            .copied();
        let packed_rerank_span = header
            .rerank_precision
            .and_then(|prec| header.sections.get(prec.section_name()))
            .copied();

        let pq4d_fastscan = if header.codec == VpackCodec::Pq4dC16 {
            let codes = view
                .codes_u32()
                .ok_or_else(|| VpackError::invalid_format("pq4d_c16 missing codes_u32"))?;
            Some(pack_pq4d_fastscan_blocks(
                codes,
                header.unique_vector_count,
                header.dim,
            ))
        } else {
            None
        };

        let external_rerank = match rerank_bytes {
            None => None,
            Some(rb) => Some(validate_external_rerank(
                rb,
                header.unique_vector_count,
                input_dim,
                header.rerank_precision,
            )?),
        };

        Ok(Self {
            inner: VpackIndexKind::VpackV3 {
                raw,
                header,
                input_dim,
                mu_f32,
                mu_n2,
                signs,
                codes_span,
                scale_bias_f32,
                norms_f32,
                codebook_f32,
                pca_mean_f32,
                pca_proj_f16,
                rerank_f16_span,
                packed_rerank_span,
                pq4d_fastscan,
                external_rerank,
            },
            cone_mode: QueryConeProjMode::Auto,
            gw1b_mode: Gw1bQueryMode::FourBitQ,
            python_shortlists: false,
            band_quic_cfg: BandQuicConfig::default(),
        })
    }

    /// Wraps a finished [`SplitOsq4bIndex`] (`fs-mkbo`) into a unified [`VpackIndex`].
    #[must_use]
    pub fn from_split_osq4b(index: SplitOsq4bIndex) -> Self {
        Self {
            inner: VpackIndexKind::SplitOsq4b {
                index,
                external_rerank: None,
            },
            cone_mode: QueryConeProjMode::Auto,
            gw1b_mode: Gw1bQueryMode::FourBitQ,
            python_shortlists: false,
            band_quic_cfg: BandQuicConfig::default(),
        }
    }

    /// Starts a streaming Split `1b MSB + 3b LSB` `OSQ-4b` builder from `.vpack v3` header + metadata bytes.
    ///
    /// Expects `header_and_meta_bytes` to contain the `.vpack v3` prefix (`RFVP0001` + `<Q` JSON)
    /// and metadata sections (`mu_f32`, `scale_bias_f16`, optional `pca_mean_f32`/`pca_proj_f16`)
    /// preceding the `codes` section — OR a complete `.vpack v3` buffer (which also preserves
    /// any inline `rerank_fp16` section).
    ///
    /// # Errors
    /// Returns a `VpackError` if the header is invalid or the codec is not `osq_4b`.
    pub fn begin_streaming_split_osq(
        header_and_meta_bytes: &[u8],
    ) -> Result<StreamingSplitOsqBuilder, VpackError> {
        let aligned = AlignedBytes::from_slice(header_and_meta_bytes);
        let raw = aligned.as_bytes();
        // Fast path: if a full valid `.vpack v3` buffer was provided, parse directly.
        if let Ok(view) = VpackV3View::parse(raw) {
            let sb = view
                .scale_bias_f16_bits()
                .ok_or_else(|| VpackError::invalid_format("osq_4b missing scale_bias_f16"))?;
            return StreamingSplitOsqBuilder::from_metadata(
                view.header(),
                view.mu_f32(),
                sb,
                view.pca_mean_f32(),
                view.pca_proj_f16_bits(),
                view.rerank_f16_bits(),
            );
        }

        // Prefix-only path: parse JSON header and slice sections present before `codes`.
        parse_split_osq_prefix(raw)
    }

    /// Sets the `alpha*(q)` query cone projection mode (`Auto` or `Off`).
    pub const fn set_cone_mode(&mut self, mode: QueryConeProjMode) {
        self.cone_mode = mode;
    }

    /// Sets the `gw1b_fwht` query quantization mode (`FourBitQ` default or `OneBitQ`).
    pub const fn set_gw1b_mode(&mut self, mode: Gw1bQueryMode) {
        self.gw1b_mode = mode;
    }

    /// Match Python CPU scoring. Retain k + 32 OSQ-2b or k + 48 PQ4D
    /// candidates and compute their exact scores before selecting winners.
    pub const fn use_python_shortlists(&mut self) {
        self.python_shortlists = true;
    }

    /// Sets the `band_quic` boundary-band polish configuration for `pq4d_c16`.
    pub const fn set_band_quic_config(&mut self, cfg: BandQuicConfig) {
        self.band_quic_cfg = cfg;
    }

    /// Parsed archive metadata, absent for a streaming split index.
    #[must_use]
    pub const fn header(&self) -> Option<&VpackV3Header> {
        match &self.inner {
            VpackIndexKind::VpackV3 { header, .. } => Some(header),
            VpackIndexKind::SplitOsq4b { .. } => None,
        }
    }

    /// Returns the expected query input dimension.
    #[must_use]
    pub const fn input_dim(&self) -> usize {
        match &self.inner {
            VpackIndexKind::VpackV3 { input_dim, .. } => *input_dim,
            VpackIndexKind::SplitOsq4b { index, .. } => index.input_dim(),
        }
    }

    /// Returns the number of indexed vectors.
    #[must_use]
    pub const fn num_vectors(&self) -> usize {
        match &self.inner {
            VpackIndexKind::VpackV3 { header, .. } => header.unique_vector_count,
            VpackIndexKind::SplitOsq4b { index, .. } => index.num_vectors(),
        }
    }

    /// Returns canonical JSON metadata describing the loaded index.
    #[must_use]
    pub fn meta_json(&self) -> String {
        let mut map = BTreeMap::new();
        match &self.inner {
            VpackIndexKind::VpackV3 {
                header,
                input_dim,
                external_rerank,
                ..
            } => {
                map.insert(
                    "codec".to_string(),
                    JsonValue::String(header.codec.as_str().to_string()),
                );
                map.insert("dim".to_string(), JsonValue::Uint(header.dim as u64));
                map.insert("inputDim".to_string(), JsonValue::Uint(*input_dim as u64));
                map.insert(
                    "numVectors".to_string(),
                    JsonValue::Uint(header.unique_vector_count as u64),
                );
                map.insert(
                    "docCount".to_string(),
                    JsonValue::Uint(header.doc_count as u64),
                );
                map.insert(
                    "rotMode".to_string(),
                    JsonValue::Uint(u64::from(header.rot_mode.as_u8())),
                );
                map.insert(
                    "quantMode".to_string(),
                    JsonValue::Uint(u64::from(header.quant_mode.as_u8())),
                );
                map.insert(
                    "hasRerank".to_string(),
                    JsonValue::Bool(
                        header.has_rerank_fp16
                            || header.rerank_precision.is_some()
                            || external_rerank.is_some(),
                    ),
                );
                map.insert("splitOsq".to_string(), JsonValue::Bool(false));
            }
            VpackIndexKind::SplitOsq4b { index, .. } => {
                map.insert("codec".to_string(), JsonValue::String("osq_4b".to_string()));
                map.insert("dim".to_string(), JsonValue::Uint(index.dim() as u64));
                map.insert(
                    "inputDim".to_string(),
                    JsonValue::Uint(index.input_dim() as u64),
                );
                map.insert(
                    "numVectors".to_string(),
                    JsonValue::Uint(index.num_vectors() as u64),
                );
                map.insert(
                    "docCount".to_string(),
                    JsonValue::Uint(index.num_vectors() as u64),
                );
                map.insert("splitOsq".to_string(), JsonValue::Bool(true));
                map.insert(
                    "steadyRamBytes".to_string(),
                    JsonValue::Uint(index.steady_ram_bytes() as u64),
                );
            }
        }
        write_canonical_json(&JsonValue::Object(map)).unwrap_or_default()
    }

    /// Searches a single query vector and writes up to `top_k` hits into `out_ids` and `out_scores`.
    ///
    /// When `rerank_k > 0` and a Stage-2 rerank payload (`FP16`, `Packed10`, or
    /// `Grouped9`) is available, scans `max(top_k, rerank_k)` candidates in Stage 1
    /// and reranks them to `top_k`. Returns the count of valid hits written.
    ///
    /// # Errors
    /// Returns a `VpackError` on dimension mismatch or unsupported codec.
    #[expect(
        clippy::too_many_lines,
        reason = "dispatches all frozen vpack v3 codecs and optional Stage-2 rerank in one entrypoint"
    )]
    pub fn search(
        &self,
        query_f32: &[f32],
        top_k: usize,
        rerank_k: usize,
        allow: Option<&AllowBitset<'_>>,
        out_ids: &mut [i32],
        out_scores: &mut [f32],
    ) -> Result<usize, VpackError> {
        let k = top_k.min(out_ids.len()).min(out_scores.len());
        if k == 0 {
            return Ok(0);
        }

        match &self.inner {
            VpackIndexKind::SplitOsq4b {
                index,
                external_rerank,
            } => {
                if rerank_k == 0 || (index.rerank_f16_bits().is_none() && external_rerank.is_none())
                {
                    return index.search(
                        query_f32,
                        k,
                        0,
                        self.cone_mode,
                        allow.copied(),
                        out_ids,
                        out_scores,
                    );
                }
                if external_rerank.is_none() && index.rerank_f16_bits().is_some() {
                    return index.search(
                        query_f32,
                        k,
                        rerank_k,
                        self.cone_mode,
                        allow.copied(),
                        out_ids,
                        out_scores,
                    );
                }
                let rk = rerank_k.max(k);
                let mut cand_ids = vec![UNFILLED_SENTINEL_ID; rk];
                let mut cand_scores = vec![UNFILLED_SENTINEL_SCORE; rk];
                let got = index.search(
                    query_f32,
                    rk,
                    0,
                    self.cone_mode,
                    allow.copied(),
                    &mut cand_ids,
                    &mut cand_scores,
                )?;
                if got == 0 {
                    fill_non_finite_topk(&mut out_ids[..k], &mut out_scores[..k])?;
                    return Ok(0);
                }
                let (q_norm, is_bad) = crate::codecs::cone::l2_normalize_single(query_f32);
                if is_bad {
                    fill_non_finite_topk(&mut out_ids[..k], &mut out_scores[..k])?;
                    return Ok(0);
                }
                if let Some(rr) = resolve_split_rerank(index, external_rerank.as_ref())? {
                    return Ok(rr.rerank_topk(&q_norm, &cand_ids[..got], k, out_ids, out_scores));
                }
                let valid = got.min(k);
                out_ids[..valid].copy_from_slice(&cand_ids[..valid]);
                out_scores[..valid].copy_from_slice(&cand_scores[..valid]);
                for i in valid..k {
                    out_ids[i] = UNFILLED_SENTINEL_ID;
                    out_scores[i] = UNFILLED_SENTINEL_SCORE;
                }
                Ok(valid)
            }
            VpackIndexKind::VpackV3 {
                raw,
                header,
                input_dim,
                mu_f32,
                mu_n2,
                signs,
                codes_span,
                scale_bias_f32,
                norms_f32,
                codebook_f32,
                pca_mean_f32,
                pca_proj_f16,
                rerank_f16_span,
                packed_rerank_span,
                pq4d_fastscan,
                external_rerank,
            } => {
                let raw_bytes = raw.as_bytes();
                let rr_view = if rerank_k > 0 {
                    resolve_v3_rerank_cached(
                        raw_bytes,
                        header.rerank_precision,
                        *rerank_f16_span,
                        *packed_rerank_span,
                        external_rerank.as_ref(),
                        header.unique_vector_count,
                        *input_dim,
                    )?
                } else {
                    None
                };
                let do_rerank = rerank_k > 0 && rr_view.is_some();
                let stage1_k = if do_rerank { rerank_k.max(k) } else { k };

                let python_pq = self.python_shortlists && header.codec == VpackCodec::Pq4dC16;
                let round_fp16 = python_pq
                    && matches!(
                        rr_view,
                        Some(RerankView::Fp16 { .. } | RerankView::Fp16Bytes { .. })
                    );
                let math = if python_pq {
                    if let Some(mask) = allow {
                        if mask.n_items() != header.unique_vector_count {
                            return Err(VpackError::dim_mismatch("mask size differs from archive"));
                        }
                        let count = mask.count_allowed();
                        // The reranker needs every eligible row. Avoid rotation and search.
                        if let Some(rr) = rr_view
                            && count <= stage1_k
                        {
                            if query_f32.len() != *input_dim {
                                return Err(VpackError::dim_mismatch(
                                    "query length differs from input dimension",
                                ));
                            }
                            let (mut normalized, bad) = super::cone::normalize_numpy(query_f32);
                            if bad {
                                fill_non_finite_topk(&mut out_ids[..k], &mut out_scores[..k])?;
                                return Ok(0);
                            }
                            if round_fp16 {
                                round_query_fp16(&mut normalized);
                            }
                            let ids: Vec<_> = mask
                                .allowed_ids()
                                .filter_map(|id| i32::try_from(id).ok())
                                .collect();
                            return Ok(rr.rerank_topk(&normalized, &ids, k, out_ids, out_scores));
                        }
                        if count <= 2048 || count <= header.unique_vector_count / 4 {
                            QueryMath::PythonPqSparse
                        } else {
                            QueryMath::PythonPq
                        }
                    } else {
                        QueryMath::PythonPq
                    }
                } else {
                    QueryMath::Default
                };
                let mut pq = prepare_v3_query_impl(
                    query_f32,
                    mu_f32,
                    header.rot_mode,
                    signs,
                    pca_mean_f32.as_deref(),
                    pca_proj_f16.as_deref(),
                    self.cone_mode,
                    *mu_n2,
                    math,
                )?;
                if pq.is_bad {
                    fill_non_finite_topk(&mut out_ids[..k], &mut out_scores[..k])?;
                    return Ok(0);
                }

                let mut stage1_ids = vec![UNFILLED_SENTINEL_ID; stage1_k];
                let mut stage1_scores = vec![UNFILLED_SENTINEL_SCORE; stage1_k];
                let n_vecs = header.unique_vector_count;

                let got = match header.codec {
                    VpackCodec::Osq2b => {
                        let sp = codes_span
                            .ok_or_else(|| VpackError::invalid_format("osq_2b missing codes"))?;
                        let codes = &raw_bytes[sp.offset..sp.offset + sp.nbytes];
                        if scale_bias_f32.len() < n_vecs * 2 {
                            return Err(VpackError::invalid_format(
                                "osq_2b missing scale_bias_f16",
                            ));
                        }
                        topk_osq_2b_fastscan_f32_sb(
                            &pq.q_rot,
                            pq.q_const,
                            pq.a_safe,
                            pq.cone_active,
                            codes,
                            scale_bias_f32,
                            n_vecs,
                            stage1_k,
                            if self.python_shortlists { 32 } else { 24 },
                            allow.copied(),
                            &mut stage1_ids,
                            &mut stage1_scores,
                        )?
                    }
                    VpackCodec::Osq4b => {
                        let sp = codes_span
                            .ok_or_else(|| VpackError::invalid_format("osq_4b missing codes"))?;
                        let codes = &raw_bytes[sp.offset..sp.offset + sp.nbytes];
                        if scale_bias_f32.len() < n_vecs * 2 {
                            return Err(VpackError::invalid_format(
                                "osq_4b missing scale_bias_f16",
                            ));
                        }
                        topk_osq_4b_f32_sb(
                            &pq.q_rot,
                            pq.q_const,
                            pq.a_safe,
                            pq.cone_active,
                            header.quant_mode,
                            codes,
                            scale_bias_f32,
                            n_vecs,
                            stage1_k,
                            allow.copied(),
                            &mut stage1_ids,
                            &mut stage1_scores,
                        )?
                    }
                    VpackCodec::Pq4dC16 => {
                        let cb = codebook_f32.as_deref().ok_or_else(|| {
                            VpackError::invalid_format("pq4d_c16 missing codebook_f32")
                        })?;
                        if scale_bias_f32.len() < n_vecs * 2 {
                            return Err(VpackError::invalid_format(
                                "pq4d_c16 missing scale_bias_f16",
                            ));
                        }
                        if math == QueryMath::PythonPqSparse
                            && let Some(mask) = allow
                        {
                            let section = header
                                .sections
                                .get("codes_u32")
                                .ok_or_else(|| VpackError::invalid_format("missing PQ4D codes"))?;
                            super::pq4d::subset_topk(
                                &pq,
                                cb,
                                &raw_bytes[section.offset..section.offset + section.nbytes],
                                scale_bias_f32,
                                mask,
                                !do_rerank,
                                (&mut stage1_ids, &mut stage1_scores),
                            )?
                        } else {
                            let packed = pq4d_fastscan.as_deref().ok_or_else(|| {
                                VpackError::invalid_format("pq4d_c16 missing fastscan blocks")
                            })?;
                            let (written, _polished) = topk_pq4d_f32_sb(
                                &pq.q_rot,
                                pq.q_const,
                                pq.a_safe,
                                pq.cone_active,
                                cb,
                                packed,
                                scale_bias_f32,
                                n_vecs,
                                stage1_k,
                                if self.python_shortlists {
                                    48
                                } else {
                                    self.band_quic_cfg.polish_extra
                                },
                                self.band_quic_cfg.z_mult,
                                !do_rerank,
                                allow.copied(),
                                &mut stage1_ids,
                                &mut stage1_scores,
                                python_pq,
                            )?;
                            written
                        }
                    }
                    VpackCodec::Gw1bFwht => {
                        let sp = codes_span.ok_or_else(|| {
                            VpackError::invalid_format("gw1b_fwht missing codes_u32")
                        })?;
                        let codes: &[u32] =
                            bytemuck::cast_slice(&raw_bytes[sp.offset..sp.offset + sp.nbytes]);
                        if norms_f32.len() < n_vecs {
                            return Err(VpackError::invalid_format("gw1b_fwht missing norms_f16"));
                        }
                        topk_gw1b_f32_norms(
                            &pq.q_rot,
                            pq.q_c_norm,
                            pq.q_const,
                            pq.a_safe,
                            pq.cone_active,
                            self.gw1b_mode == Gw1bQueryMode::FourBitQ,
                            codes,
                            norms_f32,
                            n_vecs,
                            stage1_k,
                            allow.copied(),
                            &mut stage1_ids,
                            &mut stage1_scores,
                        )?
                    }
                    other => {
                        return Err(VpackError::unsupported(format!(
                            "codec '{}' search is not enabled in vpack-core WASM engine",
                            other.as_str()
                        )));
                    }
                };

                if let Some(rr) = rr_view.filter(|_| do_rerank) {
                    // Match CompressedVPackIndex only at the FP16 refinement boundary.
                    // Stage one, OSQ, packed refiners and non-Python callers retain f32.
                    if round_fp16 {
                        round_query_fp16(&mut pq.q_norm);
                    }
                    Ok(rr.rerank_topk(&pq.q_norm, &stage1_ids[..got], k, out_ids, out_scores))
                } else {
                    let valid = got.min(k);
                    out_ids[..valid].copy_from_slice(&stage1_ids[..valid]);
                    out_scores[..valid].copy_from_slice(&stage1_scores[..valid]);
                    for i in valid..k {
                        out_ids[i] = UNFILLED_SENTINEL_ID;
                        out_scores[i] = UNFILLED_SENTINEL_SCORE;
                    }
                    Ok(valid)
                }
            }
        }
    }

    /// Searches a batch of `batch_size` contiguous queries (`[batch_size, input_dim]`).
    ///
    /// Writes row-major `[batch_size, top_k]` outputs into `out_ids` and `out_scores`.
    /// Returns total valid hits across the batch.
    ///
    /// # Errors
    /// Returns a `VpackError` if slice lengths are insufficient or a query fails.
    pub fn search_batch(
        &self,
        queries_flat: &[f32],
        batch_size: usize,
        top_k: usize,
        rerank_k: usize,
        out_ids: &mut [i32],
        out_scores: &mut [f32],
    ) -> Result<usize, VpackError> {
        let in_dim = self.input_dim();
        let req_q = batch_size
            .checked_mul(in_dim)
            .ok_or_else(|| VpackError::bounds("search_batch query buffer overflow"))?;
        let req_out = batch_size
            .checked_mul(top_k)
            .ok_or_else(|| VpackError::bounds("search_batch output buffer overflow"))?;
        if queries_flat.len() < req_q || out_ids.len() < req_out || out_scores.len() < req_out {
            return Err(VpackError::bounds(
                "search_batch input or output slice too small",
            ));
        }
        let mut total = 0usize;
        for b in 0..batch_size {
            let q = &queries_flat[b * in_dim..(b + 1) * in_dim];
            let ids_row = &mut out_ids[b * top_k..(b + 1) * top_k];
            let sc_row = &mut out_scores[b * top_k..(b + 1) * top_k];
            total += self.search(q, top_k, rerank_k, None, ids_row, sc_row)?;
        }
        Ok(total)
    }
}

fn validate_external_rerank(
    bytes: &[u8],
    n_vecs: usize,
    input_dim: usize,
    hint: Option<PackedRerankPrecision>,
) -> Result<ExternalRerank, VpackError> {
    if let Some(prec) = hint
        && bytes.len() == n_vecs.saturating_mul(prec.bytes_per_row(input_dim))
    {
        match prec {
            PackedRerankPrecision::Packed10 => {
                let _ = Packed10View::from_bytes(bytes, n_vecs, input_dim)?;
            }
            PackedRerankPrecision::Grouped9 => {
                let _ = Grouped9View::from_bytes(bytes, n_vecs, input_dim)?;
            }
        }
        return Ok(ExternalRerank::Packed(prec, bytes.to_vec()));
    }
    let fp16_bytes = n_vecs
        .checked_mul(input_dim)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| VpackError::bounds("rerank_fp16 size overflow"))?;
    if bytes.len() == fp16_bytes {
        return Ok(ExternalRerank::Fp16(AlignedBytes::from_slice(bytes)));
    }
    if input_dim % 4 == 0
        && bytes.len()
            == n_vecs.saturating_mul(PackedRerankPrecision::Packed10.bytes_per_row(input_dim))
    {
        let _ = Packed10View::from_bytes(bytes, n_vecs, input_dim)?;
        return Ok(ExternalRerank::Packed(
            PackedRerankPrecision::Packed10,
            bytes.to_vec(),
        ));
    }
    if input_dim % 16 == 0
        && bytes.len()
            == n_vecs.saturating_mul(PackedRerankPrecision::Grouped9.bytes_per_row(input_dim))
    {
        let _ = Grouped9View::from_bytes(bytes, n_vecs, input_dim)?;
        return Ok(ExternalRerank::Packed(
            PackedRerankPrecision::Grouped9,
            bytes.to_vec(),
        ));
    }
    Err(VpackError::bounds(format!(
        "external rerank byte length {} matches neither FP16 ({fp16_bytes}), Packed10, nor Grouped9",
        bytes.len()
    )))
}

fn resolve_v3_rerank_cached<'a>(
    raw_bytes: &'a [u8],
    rerank_precision: Option<PackedRerankPrecision>,
    rerank_f16_span: Option<SectionSpan>,
    packed_rerank_span: Option<SectionSpan>,
    external: Option<&'a ExternalRerank>,
    n_vecs: usize,
    input_dim: usize,
) -> Result<Option<RerankView<'a>>, VpackError> {
    if let Some(ext) = external {
        return Ok(Some(match ext {
            ExternalRerank::Fp16(aligned) => {
                let bits = bytemuck::cast_slice::<u8, u16>(aligned.as_bytes());
                RerankView::Fp16 {
                    bits,
                    n_vecs,
                    dim: input_dim,
                }
            }
            ExternalRerank::Packed(prec, buf) => {
                RerankView::from_packed_bytes(*prec, buf, n_vecs, input_dim)?
            }
        }));
    }
    if let Some(sp) = rerank_f16_span {
        let bits = bytemuck::cast_slice::<u8, u16>(&raw_bytes[sp.offset..sp.offset + sp.nbytes]);
        return Ok(Some(RerankView::Fp16 {
            bits,
            n_vecs,
            dim: input_dim,
        }));
    }
    if let (Some(prec), Some(sp)) = (rerank_precision, packed_rerank_span) {
        let bytes = &raw_bytes[sp.offset..sp.offset + sp.nbytes];
        return Ok(Some(RerankView::from_packed_bytes(
            prec, bytes, n_vecs, input_dim,
        )?));
    }
    Ok(None)
}

fn resolve_split_rerank<'a>(
    index: &'a SplitOsq4bIndex,
    external: Option<&'a ExternalRerank>,
) -> Result<Option<RerankView<'a>>, VpackError> {
    let n_vecs = index.num_vectors();
    let input_dim = index.input_dim();
    if let Some(ext) = external {
        return Ok(Some(match ext {
            ExternalRerank::Fp16(aligned) => RerankView::Fp16 {
                bits: bytemuck::cast_slice::<u8, u16>(aligned.as_bytes()),
                n_vecs,
                dim: input_dim,
            },
            ExternalRerank::Packed(prec, buf) => {
                RerankView::from_packed_bytes(*prec, buf, n_vecs, input_dim)?
            }
        }));
    }
    if let Some(bits) = index.rerank_f16_bits() {
        return Ok(Some(RerankView::Fp16 {
            bits,
            n_vecs,
            dim: input_dim,
        }));
    }
    Ok(None)
}

/// Parses a streaming `.vpack v3` prefix buffer containing header + metadata sections without `codes`.
#[expect(
    clippy::too_many_lines,
    reason = "parses minimal streaming RFVP0001 metadata header without full codes section"
)]
fn parse_split_osq_prefix(raw: &[u8]) -> Result<StreamingSplitOsqBuilder, VpackError> {
    let min_prefix = VPACK_V3_MAGIC.len() + 8;
    if raw.len() < min_prefix || &raw[..8] != VPACK_V3_MAGIC {
        return Err(VpackError::invalid_format(
            "begin_streaming_split_osq requires RFVP0001 prefix",
        ));
    }
    let header_len = usize::try_from(read_le_u64(raw, 8)?)
        .map_err(|err| VpackError::bounds(format!("vpack header_len overflow: {err}")))?;
    let header_end = min_prefix
        .checked_add(header_len)
        .ok_or_else(|| VpackError::bounds("vpack header_end overflow"))?;
    if header_len == 0 || header_end > raw.len() {
        return Err(VpackError::bounds(
            "vpack header truncated in streaming prefix",
        ));
    }

    let jv = crate::json::parse_json_bytes(&raw[min_prefix..header_end])?;
    let obj = jv
        .as_object()
        .ok_or_else(|| VpackError::invalid_format("vpack header must be JSON object"))?;

    if obj.get("schemaVersion").and_then(JsonValue::as_str) != Some(VPACK_V3_SCHEMA_VERSION) {
        return Err(VpackError::invalid_format(
            "unsupported vpack v3 schemaVersion (expected \"3\")",
        ));
    }

    let codec_str = obj
        .get("codec")
        .and_then(JsonValue::as_str)
        .ok_or_else(|| VpackError::invalid_format("missing codec"))?;
    let codec = VpackCodec::from_str_name(codec_str)?;
    if codec != VpackCodec::Osq4b {
        return Err(VpackError::invalid_argument(
            "begin_streaming_split_osq requires codec == osq_4b",
        ));
    }
    if let Some(layout) = obj.get("osqCodeLayout").and_then(JsonValue::as_str)
        && layout != "nibble_packed"
    {
        return Err(VpackError::invalid_argument(
            "begin_streaming_split_osq requires osqCodeLayout == nibble_packed",
        ));
    }

    let dim = obj
        .get("dimensions")
        .and_then(JsonValue::as_usize)
        .ok_or_else(|| VpackError::invalid_format("missing dimensions"))?;
    let n_vecs = obj
        .get("uniqueVectorCount")
        .and_then(JsonValue::as_usize)
        .ok_or_else(|| VpackError::invalid_format("missing uniqueVectorCount"))?;
    let fwht_seed = obj
        .get("fwhtSeed")
        .and_then(JsonValue::as_u64)
        .unwrap_or(crate::fwht::DEFAULT_FWHT_SEED);
    let rot_mode = match obj.get("rotMode").and_then(JsonValue::as_u64) {
        Some(v) => crate::fwht::RotMode::from_u64(v)?,
        None => crate::fwht::RotMode::Fwht128x2,
    };
    let quant_mode = match obj.get("quantMode").and_then(JsonValue::as_u64) {
        Some(v) => QuantMode::from_u64(v)?,
        None => QuantMode::OsqUniform,
    };

    let sections = obj
        .get("sections")
        .and_then(JsonValue::as_object)
        .ok_or_else(|| VpackError::invalid_format("missing sections"))?;

    let get_sec = |name: &str| -> Result<(usize, usize), VpackError> {
        let so = sections
            .get(name)
            .and_then(JsonValue::as_object)
            .ok_or_else(|| VpackError::invalid_format(format!("missing section '{name}'")))?;
        let off = so
            .get("offset")
            .and_then(JsonValue::as_usize)
            .ok_or_else(|| VpackError::invalid_format("invalid section offset"))?;
        let len = so
            .get("nbytes")
            .and_then(JsonValue::as_usize)
            .ok_or_else(|| VpackError::invalid_format("invalid section nbytes"))?;
        let end = checked_add_len(off, len)?;
        if off < header_end || end > raw.len() {
            return Err(VpackError::bounds(format!(
                "section '{name}' out of prefix bounds"
            )));
        }
        Ok((off, len))
    };

    let (mu_off, mu_len) = get_sec("mu_f32")?;
    if mu_len != checked_mul_len(dim, 4)? {
        return Err(VpackError::bounds("mu_f32 size mismatch"));
    }
    let mu_f32 = crate::format::view::cast_aligned_slice::<f32>(raw, mu_off, dim, 4, "mu_f32")?;

    let (sb_off, sb_len) = get_sec("scale_bias_f16")?;
    let sb_elems = checked_mul_len(n_vecs, 2)?;
    if sb_len != checked_mul_len(n_vecs, 4)? {
        return Err(VpackError::bounds("scale_bias_f16 size mismatch"));
    }
    let sb_bits =
        crate::format::view::cast_aligned_slice::<u16>(raw, sb_off, sb_elems, 2, "scale_bias_f16")?;

    let (pca_mean, pca_proj) = if let Some(pca_val) =
        obj.get("pcaProjection").and_then(JsonValue::as_object)
    {
        let in_dim = pca_val
            .get("inputDim")
            .and_then(JsonValue::as_usize)
            .ok_or_else(|| VpackError::invalid_format("invalid pcaProjection.inputDim"))?;
        let m_name = pca_val
            .get("meanSection")
            .and_then(JsonValue::as_str)
            .unwrap_or("pca_mean_f32");
        let p_name = pca_val
            .get("matrixSection")
            .and_then(JsonValue::as_str)
            .unwrap_or("pca_proj_f16");
        let (mean_off, mean_len) = get_sec(m_name)?;
        let (proj_off, proj_len) = get_sec(p_name)?;
        let proj_elems = checked_mul_len(in_dim, dim)?;
        if mean_len != checked_mul_len(in_dim, 4)? || proj_len != checked_mul_len(proj_elems, 2)? {
            return Err(VpackError::bounds("PCA prefix section lengths invalid"));
        }
        (
            Some(crate::format::view::cast_aligned_slice::<f32>(
                raw, mean_off, in_dim, 4, m_name,
            )?),
            Some(crate::format::view::cast_aligned_slice::<u16>(
                raw, proj_off, proj_elems, 2, p_name,
            )?),
        )
    } else {
        (None, None)
    };

    let dummy_header = VpackV3Header {
        codec,
        dim,
        unique_vector_count: n_vecs,
        doc_count: n_vecs,
        mapped_resource_count: n_vecs,
        max_rid: n_vecs.saturating_sub(1),
        fwht_seed,
        rot_mode,
        quant_mode,
        rid_layout: crate::format::vpack_v3::RidLayout::Identity,
        multi_vector: false,
        l5_compand_mode: crate::format::vpack_v3::L5CompandMode::None,
        vector_space: None,
        clip_sigma: None,
        unbiased: true,
        osq_code_layout: Some(crate::format::vpack_v3::OsqCodeLayout::NibblePacked),
        pca_projection: None,
        sigma_scale: None,
        has_rerank_fp16: false,
        rerank_sidecar: None,
        rerank_sidecar_sha256: None,
        rerank_precision: None,
        packed_rerank_digest: None,
        default_rerank_top_r: None,
        sections: BTreeMap::new(),
    };

    StreamingSplitOsqBuilder::from_metadata(
        &dummy_header,
        mu_f32,
        sb_bits,
        pca_mean,
        pca_proj,
        None,
    )
}
