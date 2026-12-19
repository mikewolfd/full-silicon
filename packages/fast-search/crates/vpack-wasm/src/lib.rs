//! Safari-safe `wasm-bindgen` entrypoints for `vpack-core.wasm` (plus `sharded`/`offline` splits).
//!
//! All hot-path search and encoding methods write directly into caller-owned
//! JS typed arrays (`Int32Array`, `Float32Array`, `Uint32Array`, `BigUint64Array`)
//! to avoid per-query JSON serialization or heap churn.

// Rust guideline compliant 2026-02-21
#![forbid(unsafe_code)]

use wasm_bindgen::prelude::{JsValue, wasm_bindgen};

#[cfg(feature = "offline")]
use vpack_core::AllowBitset;
#[cfg(feature = "sharded")]
use vpack_core::IvfRslmEngine;
#[cfg(feature = "starse")]
use vpack_core::StarseEncoder;
#[cfg(feature = "offline")]
use vpack_core::codecs::cone::QueryConeProjMode;
#[cfg(feature = "offline")]
use vpack_core::codecs::gw1b::Gw1bQueryMode;
use vpack_core::{
    FSBM_V2_MAGIC, FSBPE_V1_MAGIC, FSSP_V2_MAGIC, FSWP_V1_MAGIC, Fsbm2Index, Fssp2Index,
    ImplicitMergeBpe, SparseUpDocEncoder, StaticLutExpander, TaatScratch, VpackError,
    WordPieceTokenizer, fuse_tmm_cc,
};
#[cfg(feature = "offline")]
use vpack_core::{StreamingSplitOsqBuilder, VpackIndex};

fn to_js_err(err: &VpackError) -> JsValue {
    JsValue::from_str(&err.to_string())
}

#[inline]
fn usize_to_u32(val: usize) -> u32 {
    u32::try_from(val).unwrap_or(u32::MAX)
}

/// Returns a comma-separated list of Cargo features compiled into this WASM module.
#[must_use]
#[wasm_bindgen(js_name = vpackWasmFeatures)]
pub fn vpack_wasm_features() -> String {
    let parts: &[&str] = &[
        #[cfg(feature = "sharded")]
        "sharded",
        #[cfg(feature = "offline")]
        "offline",
        #[cfg(feature = "starse")]
        "starse",
    ];
    parts.join(",")
}

/// Offline `.vpack v3` / Split `1b + 3b` `OSQ-4b` dense vector index handle.
#[cfg(feature = "offline")]
#[derive(Debug)]
#[wasm_bindgen]
pub struct VpackIndexHandle {
    inner: VpackIndex,
}

#[cfg(feature = "offline")]
#[wasm_bindgen]
impl VpackIndexHandle {
    /// Parses a `.vpack v3` container and optional external rerank sidecar (`FP16`/`Packed10`/`Grouped9`).
    ///
    /// # Errors
    /// Returns a JS error string if the `.vpack v3` buffer or rerank sidecar fails validation.
    #[expect(
        clippy::needless_pass_by_value,
        reason = "wasm-bindgen requires owned Option<Vec<u8>> for optional Uint8Array JS arguments"
    )]
    #[wasm_bindgen(js_name = fromVpackBytes)]
    pub fn from_vpack_bytes(
        vpack_bytes: &[u8],
        rerank_bytes: Option<Vec<u8>>,
    ) -> Result<Self, JsValue> {
        let inner = VpackIndex::from_vpack_bytes(vpack_bytes, rerank_bytes.as_deref())
            .map_err(|err| to_js_err(&err))?;
        Ok(Self { inner })
    }

    /// Starts streaming Split `1b MSB + 3b LSB` `OSQ-4b` unpacking (`<= 1.15x` peak RAM spike).
    ///
    /// # Errors
    /// Returns a JS error string if the `.vpack v3` metadata prefix is invalid or not `osq_4b`.
    #[wasm_bindgen(js_name = beginStreamingSplitOsq)]
    pub fn begin_streaming_split_osq(
        header_and_meta_bytes: &[u8],
    ) -> Result<StreamingSplitOsqBuilderHandle, JsValue> {
        let builder = VpackIndex::begin_streaming_split_osq(header_and_meta_bytes)
            .map_err(|err| to_js_err(&err))?;
        Ok(StreamingSplitOsqBuilderHandle {
            builder: Some(builder),
        })
    }

    /// Returns canonical JSON metadata describing the loaded dense index.
    #[must_use]
    #[wasm_bindgen(js_name = metaJson)]
    pub fn meta_json(&self) -> String {
        self.inner.meta_json()
    }

    /// Sets `gw1b_fwht` query quantization precision (`1` for `1bQ`, `4` for default `4bQ` `RaBitQ`).
    ///
    /// # Errors
    /// Returns a JS error string if `bits` is neither `1` nor `4`.
    #[wasm_bindgen(js_name = setGw1bQueryBits)]
    pub fn set_gw1b_query_bits(&mut self, bits: u32) -> Result<(), JsValue> {
        let mode = match bits {
            1 => Gw1bQueryMode::OneBitQ,
            4 => Gw1bQueryMode::FourBitQ,
            _ => {
                return Err(JsValue::from_str(
                    "setGw1bQueryBits expects 1 (1bQ) or 4 (4bQ)",
                ));
            }
        };
        self.inner.set_gw1b_mode(mode);
        Ok(())
    }

    /// Toggles zero-byte `alpha*(q)` query cone projection (`true` = auto, `false` = off).
    #[wasm_bindgen(js_name = setConeMode)]
    pub fn set_cone_mode(&mut self, auto: bool) {
        self.inner.set_cone_mode(if auto {
            QueryConeProjMode::Auto
        } else {
            QueryConeProjMode::Off
        });
    }

    /// Searches one query vector and writes up to `top_k` results into `out_ids` and `out_scores`.
    ///
    /// # Errors
    /// Returns a JS error string on dimension mismatch or invalid buffer sizes.
    #[wasm_bindgen(js_name = search)]
    pub fn search(
        &self,
        query_f32: &[f32],
        top_k: u32,
        rerank_k: u32,
        allow_bitset: Option<Vec<u32>>,
        out_ids: &mut [i32],
        out_scores: &mut [f32],
    ) -> Result<u32, JsValue> {
        let n_vecs = self.inner.num_vectors();
        let words_u64 = allow_bitset.map(|u32s| {
            let need = n_vecs.div_ceil(64);
            let mut out = vec![0u64; need.max(u32s.len().div_ceil(2))];
            for (i, pair) in u32s.chunks(2).enumerate() {
                let lo = u64::from(pair[0]);
                let hi = if pair.len() > 1 {
                    u64::from(pair[1])
                } else {
                    0u64
                };
                out[i] = lo | (hi << 32);
            }
            out
        });
        let allow = match words_u64.as_deref() {
            Some(w) => Some(AllowBitset::new(w, n_vecs).map_err(|err| to_js_err(&err))?),
            None => None,
        };
        let got = self
            .inner
            .search(
                query_f32,
                top_k as usize,
                rerank_k as usize,
                allow.as_ref(),
                out_ids,
                out_scores,
            )
            .map_err(|err| to_js_err(&err))?;
        Ok(usize_to_u32(got))
    }

    /// Searches `batch_size` flat queries `[batch_size, input_dim]` into row-major `[batch_size, top_k]`.
    ///
    /// # Errors
    /// Returns a JS error string on buffer or dimension mismatch.
    #[wasm_bindgen(js_name = searchBatch)]
    pub fn search_batch(
        &self,
        queries_flat_f32: &[f32],
        batch_size: u32,
        top_k: u32,
        rerank_k: u32,
        out_ids: &mut [i32],
        out_scores: &mut [f32],
    ) -> Result<u32, JsValue> {
        let got = self
            .inner
            .search_batch(
                queries_flat_f32,
                batch_size as usize,
                top_k as usize,
                rerank_k as usize,
                out_ids,
                out_scores,
            )
            .map_err(|err| to_js_err(&err))?;
        Ok(usize_to_u32(got))
    }
}

/// Streaming Split `1b MSB + 3b LSB` `OSQ-4b` builder handle (`fs-mkbo`).
#[cfg(feature = "offline")]
#[derive(Debug)]
#[wasm_bindgen(js_name = StreamingSplitOsqBuilder)]
pub struct StreamingSplitOsqBuilderHandle {
    builder: Option<StreamingSplitOsqBuilder>,
}

#[cfg(feature = "offline")]
#[wasm_bindgen(js_class = StreamingSplitOsqBuilder)]
impl StreamingSplitOsqBuilderHandle {
    /// Streams one wire-aligned `nibble_packed` `OSQ-4b` chunk into the Split bitplanes.
    ///
    /// # Errors
    /// Returns a JS error string if already finished or if chunk overflows vector count.
    #[wasm_bindgen(js_name = pushCodesChunk)]
    pub fn push_codes_chunk(&mut self, chunk: &[u8]) -> Result<(), JsValue> {
        let b = self
            .builder
            .as_mut()
            .ok_or_else(|| JsValue::from_str("StreamingSplitOsqBuilder already finished"))?;
        b.push_codes_chunk(chunk).map_err(|err| to_js_err(&err))
    }

    /// Finalizes the Split `1b + 3b` index and returns a ready [`VpackIndexHandle`].
    ///
    /// # Errors
    /// Returns a JS error string if fewer than `uniqueVectorCount` rows were streamed.
    #[wasm_bindgen(js_name = finish)]
    pub fn finish(&mut self) -> Result<VpackIndexHandle, JsValue> {
        let b = self
            .builder
            .take()
            .ok_or_else(|| JsValue::from_str("StreamingSplitOsqBuilder already finished"))?;
        let idx = b.finish().map_err(|err| to_js_err(&err))?;
        Ok(VpackIndexHandle {
            inner: VpackIndex::from_split_osq4b(idx),
        })
    }
}

/// Sharded `IVF-RSLM` (`FSRSLM01`) metadata & `delta_rad` cluster scanning handle.
#[cfg(feature = "sharded")]
#[derive(Debug)]
#[wasm_bindgen]
pub struct IvfRslmShardEngine {
    inner: IvfRslmEngine,
}

#[cfg(feature = "sharded")]
#[wasm_bindgen]
impl IvfRslmShardEngine {
    /// Parses `ivf_rslm.meta.bin` (`FSRSLM01`).
    ///
    /// # Errors
    /// Returns a JS error string on invalid `FSRSLM01` metadata.
    #[wasm_bindgen(js_name = fromMetaBytes)]
    pub fn from_meta_bytes(meta_bytes: &[u8]) -> Result<Self, JsValue> {
        let inner = IvfRslmEngine::from_meta_bytes(meta_bytes).map_err(|err| to_js_err(&err))?;
        Ok(Self { inner })
    }

    /// Returns canonical JSON metadata describing the loaded IVF-RSLM shard index.
    #[must_use]
    #[wasm_bindgen(js_name = metaJson)]
    pub fn meta_json(&self) -> String {
        self.inner.meta_json()
    }

    /// Writes `[start0, end0, start1, end1, ...]` byte ranges in `ivf_rslm.clusters.bin` for `cluster_ids`.
    ///
    /// # Errors
    /// Returns a JS error string if any cluster ID is out of range or `out_starts_ends` is too short.
    #[wasm_bindgen(js_name = clusterByteRanges)]
    pub fn cluster_byte_ranges(
        &self,
        cluster_ids: &[u32],
        out_starts_ends: &mut [u64],
    ) -> Result<(), JsValue> {
        self.inner
            .cluster_byte_ranges(cluster_ids, out_starts_ends)
            .map_err(|err| to_js_err(&err))
    }

    /// Selects coarse clusters to probe (`nprobe_or_zero == 0` enables `SereneDB` auto-`nprobe`).
    ///
    /// # Errors
    /// Returns a JS error string on query dimension mismatch.
    #[wasm_bindgen(js_name = selectProbes)]
    pub fn select_probes(
        &self,
        query_f32: &[f32],
        nprobe_or_zero_for_auto: u32,
        top_k: u32,
        max_nprobe: u32,
        out_cluster_ids: &mut [u32],
        out_coarse_sims: &mut [f32],
    ) -> Result<u32, JsValue> {
        let n = self
            .inner
            .select_probes(
                query_f32,
                nprobe_or_zero_for_auto as usize,
                top_k as usize,
                max_nprobe as usize,
                out_cluster_ids,
                out_coarse_sims,
            )
            .map_err(|err| to_js_err(&err))?;
        Ok(usize_to_u32(n))
    }

    /// Scans unframed Range cluster payloads with `fs-uwa1` `delta_rad` and optional radial early stop.
    ///
    /// # Errors
    /// Returns a JS error string on invalid cluster IDs or truncated cluster blobs.
    #[expect(
        clippy::too_many_arguments,
        reason = "matches frozen §4.3 scanClusters WASM ABI"
    )]
    #[wasm_bindgen(js_name = scanClusters)]
    pub fn scan_clusters(
        &self,
        query_f32: &[f32],
        cluster_ids: &[u32],
        coarse_sims: &[f32],
        payloads: &[u8],
        payload_offsets: &[u32],
        top_k: u32,
        radial_early_stop_frac: f32,
        out_ids: &mut [i32],
        out_scores: &mut [f32],
    ) -> Result<u32, JsValue> {
        let n = self
            .inner
            .scan_clusters(
                query_f32,
                cluster_ids,
                coarse_sims,
                payloads,
                payload_offsets,
                top_k as usize,
                radial_early_stop_frac,
                out_ids,
                out_scores,
            )
            .map_err(|err| to_js_err(&err))?;
        Ok(usize_to_u32(n))
    }
}

#[derive(Debug)]
enum SparseBackend {
    Bm25(Fsbm2Index),
    Fssp2(Fssp2Index, TaatScratch),
}

/// Unified 2-plane sparse retrieval handle magic-dispatching `FSSP0002` and `FSBM0002`.
#[derive(Debug)]
#[wasm_bindgen]
pub struct SparseEngineHandle {
    backend: SparseBackend,
}

#[wasm_bindgen]
impl SparseEngineHandle {
    /// Parses a complete offline `FSSP0002` or `FSBM0002` container into Tiered RAM.
    ///
    /// # Errors
    /// Returns a JS error string on unrecognized magic or corrupt container bytes.
    #[wasm_bindgen(js_name = fromOfflineBytes)]
    pub fn from_offline_bytes(container_bytes: &[u8]) -> Result<Self, JsValue> {
        if container_bytes.len() < 8 {
            return Err(JsValue::from_str("sparse container truncated (< 8 bytes)"));
        }
        let magic = &container_bytes[..8];
        if magic == FSBM_V2_MAGIC {
            let idx =
                Fsbm2Index::from_offline_bytes(container_bytes).map_err(|err| to_js_err(&err))?;
            Ok(Self {
                backend: SparseBackend::Bm25(idx),
            })
        } else if magic == FSSP_V2_MAGIC {
            let idx =
                Fssp2Index::from_offline_bytes(container_bytes).map_err(|err| to_js_err(&err))?;
            let scratch = TaatScratch::new(idx.num_docs());
            Ok(Self {
                backend: SparseBackend::Fssp2(idx, scratch),
            })
        } else {
            Err(JsValue::from_str(
                "unsupported sparse magic; expected FSBM0002 or FSSP0002",
            ))
        }
    }

    /// Parses a `tiered_range` `FSSP0002` or `FSBM0002` metadata header for HTTP Range scoring.
    ///
    /// # Errors
    /// Returns a JS error string on invalid magic or non-`tiered_range` wire plane.
    #[wasm_bindgen(js_name = fromRangeMetaBytes)]
    pub fn from_range_meta_bytes(meta_bytes: &[u8]) -> Result<Self, JsValue> {
        if meta_bytes.len() < 8 {
            return Err(JsValue::from_str(
                "sparse range metadata truncated (< 8 bytes)",
            ));
        }
        let magic = &meta_bytes[..8];
        if magic == FSBM_V2_MAGIC {
            let idx =
                Fsbm2Index::from_range_meta_bytes(meta_bytes).map_err(|err| to_js_err(&err))?;
            Ok(Self {
                backend: SparseBackend::Bm25(idx),
            })
        } else if magic == FSSP_V2_MAGIC {
            let idx =
                Fssp2Index::from_range_meta_bytes(meta_bytes).map_err(|err| to_js_err(&err))?;
            let scratch = TaatScratch::new(idx.num_docs());
            Ok(Self {
                backend: SparseBackend::Fssp2(idx, scratch),
            })
        } else {
            Err(JsValue::from_str(
                "unsupported sparse metadata magic; expected FSBM0002 or FSSP0002",
            ))
        }
    }

    /// Scores `(term_ids, term_weights)` on an offline `FSSP0002` index (`abc` Block-Max TAAT).
    ///
    /// # Errors
    /// Returns a JS error string if loaded backend is not `FSSP0002` or lacks postings.
    #[wasm_bindgen(js_name = scoreOfflineTerms)]
    pub fn score_offline_terms(
        &mut self,
        term_ids: &[u32],
        term_weights: &[f32],
        top_k: u32,
        block_max_budget_frac: f32,
        out_ids: &mut [i32],
        out_scores: &mut [f32],
    ) -> Result<u32, JsValue> {
        match &mut self.backend {
            SparseBackend::Fssp2(idx, scratch) => {
                let got = idx
                    .score_terms_with_scratch(
                        term_ids,
                        term_weights,
                        top_k as usize,
                        block_max_budget_frac,
                        scratch,
                        out_ids,
                        out_scores,
                    )
                    .map_err(|err| to_js_err(&err))?;
                Ok(usize_to_u32(got))
            }
            SparseBackend::Bm25(_) => Err(JsValue::from_str(
                "scoreOfflineTerms requires FSSP0002; use scoreOfflineBm25 for FSBM0002",
            )),
        }
    }

    /// Scores a raw lexical query string on an offline `FSBM0002` BM25 index (exact `0.0000` parity).
    ///
    /// # Errors
    /// Returns a JS error string if loaded backend is not `FSBM0002` or lacks postings.
    #[wasm_bindgen(js_name = scoreOfflineBm25)]
    pub fn score_offline_bm25(
        &self,
        query_text: &str,
        top_k: u32,
        out_ids: &mut [i32],
        out_scores: &mut [f32],
    ) -> Result<u32, JsValue> {
        match &self.backend {
            SparseBackend::Bm25(idx) => {
                let got = idx
                    .score_query(query_text, top_k as usize, out_ids, out_scores)
                    .map_err(|err| to_js_err(&err))?;
                Ok(usize_to_u32(got))
            }
            SparseBackend::Fssp2(..) => Err(JsValue::from_str(
                "scoreOfflineBm25 requires FSBM0002; use scoreOfflineTerms for FSSP0002",
            )),
        }
    }

    /// Tokenizes a lexical query for `FSBM0002` Range fetching, writing `(term_ids, query_tfs)`.
    ///
    /// # Errors
    /// Returns a JS error string if loaded backend is not `FSBM0002`.
    #[wasm_bindgen(js_name = planRangeTerms)]
    pub fn plan_range_terms(
        &self,
        query_text: &str,
        max_terms: u32,
        out_term_ids: &mut [u32],
        out_term_weights: &mut [f32],
    ) -> Result<u32, JsValue> {
        match &self.backend {
            SparseBackend::Bm25(idx) => {
                let pairs = idx.plan_query_terms(query_text, max_terms as usize);
                let n = pairs
                    .len()
                    .min(out_term_ids.len())
                    .min(out_term_weights.len());
                for i in 0..n {
                    out_term_ids[i] = pairs[i].0;
                    out_term_weights[i] = pairs[i].1;
                }
                Ok(usize_to_u32(n))
            }
            SparseBackend::Fssp2(..) => Err(JsValue::from_str(
                "planRangeTerms is for FSBM0002; use Tier0QueryHandle.encodeSparseQuery for FSSP0002",
            )),
        }
    }

    /// Writes exact `[start, end)` file byte ranges for `term_ids` into `BigUint64Array` buffers.
    ///
    /// # Errors
    /// Returns a JS error string if any `tid` is out of range or buffers are too small.
    #[wasm_bindgen(js_name = termByteRanges)]
    pub fn term_byte_ranges(
        &self,
        term_ids: &[u32],
        out_doc_starts_ends: &mut [u64],
        out_val_starts_ends: &mut [u64],
    ) -> Result<(), JsValue> {
        match &self.backend {
            SparseBackend::Bm25(idx) => idx
                .term_byte_ranges(term_ids, out_doc_starts_ends, out_val_starts_ends)
                .map_err(|err| to_js_err(&err)),
            SparseBackend::Fssp2(idx, _) => idx
                .term_byte_ranges(term_ids, out_doc_starts_ends, out_val_starts_ends)
                .map_err(|err| to_js_err(&err)),
        }
    }

    /// Scores unframed HTTP Range posting slices for `FSBM0002` or `FSSP0002`.
    ///
    /// # Errors
    /// Returns a JS error string on offset bounds mismatch or corrupt posting blocks.
    #[expect(
        clippy::too_many_arguments,
        reason = "matches frozen §4.3 scoreRangeSlices WASM ABI"
    )]
    #[wasm_bindgen(js_name = scoreRangeSlices)]
    pub fn score_range_slices(
        &mut self,
        term_ids: &[u32],
        term_weights: &[f32],
        doc_payloads: &[u8],
        doc_offsets: &[u32],
        val_payloads: &[u8],
        val_offsets: &[u32],
        top_k: u32,
        out_ids: &mut [i32],
        out_scores: &mut [f32],
    ) -> Result<u32, JsValue> {
        let got = match &mut self.backend {
            SparseBackend::Bm25(idx) => idx
                .score_range_slices(
                    term_ids,
                    term_weights,
                    doc_payloads,
                    doc_offsets,
                    val_payloads,
                    val_offsets,
                    top_k as usize,
                    out_ids,
                    out_scores,
                )
                .map_err(|err| to_js_err(&err))?,
            SparseBackend::Fssp2(idx, scratch) => idx
                .score_range_slices_with_scratch(
                    term_ids,
                    term_weights,
                    doc_payloads,
                    doc_offsets,
                    val_payloads,
                    val_offsets,
                    top_k as usize,
                    scratch,
                    out_ids,
                    out_scores,
                )
                .map_err(|err| to_js_err(&err))?,
        };
        Ok(usize_to_u32(got))
    }
}

#[derive(Debug)]
enum LoadedTokenizer {
    Bpe(Box<ImplicitMergeBpe>),
    WordPiece(WordPieceTokenizer),
}

/// Day-0 Tier-0 query encoder handle (`FSBPE001`/`FSWP0001`, `SPARSEUP-Doc`, SAFE-QE `FSLUT001`).
#[derive(Debug, Default)]
#[wasm_bindgen]
pub struct Tier0QueryHandle {
    tokenizer: Option<LoadedTokenizer>,
    sparse_doc: Option<SparseUpDocEncoder>,
    lut_max: Option<StaticLutExpander>,
    #[cfg(feature = "starse")]
    starse: Option<StarseEncoder>,
}

#[wasm_bindgen]
impl Tier0QueryHandle {
    /// Creates an empty Tier-0 query handle.
    #[must_use]
    #[wasm_bindgen(js_name = create)]
    pub fn create() -> Self {
        Self::default()
    }

    /// Loads a binary tokenizer (`FSBPE001` or `FSWP0001`) via magic dispatch.
    ///
    /// # Errors
    /// Returns a JS error string on unrecognized magic or invalid container.
    #[wasm_bindgen(js_name = loadTokenizerBytes)]
    pub fn load_tokenizer_bytes(&mut self, bytes: &[u8]) -> Result<(), JsValue> {
        if bytes.len() < 8 {
            return Err(JsValue::from_str("tokenizer bytes truncated (< 8 bytes)"));
        }
        let magic = &bytes[..8];
        if magic == FSBPE_V1_MAGIC {
            let bpe = ImplicitMergeBpe::from_bytes(bytes).map_err(|err| to_js_err(&err))?;
            let default_sparse =
                SparseUpDocEncoder::new(&bpe, None, 1.0, None, 0).map_err(|err| to_js_err(&err))?;
            self.tokenizer = Some(LoadedTokenizer::Bpe(Box::new(bpe)));
            self.sparse_doc = Some(default_sparse);
            Ok(())
        } else if magic == FSWP_V1_MAGIC {
            let wp = WordPieceTokenizer::from_bytes(bytes).map_err(|err| to_js_err(&err))?;
            self.tokenizer = Some(LoadedTokenizer::WordPiece(wp));
            self.sparse_doc = None;
            Ok(())
        } else {
            Err(JsValue::from_str(
                "unsupported tokenizer magic; expected FSBPE001 or FSWP0001",
            ))
        }
    }

    /// Loads static `SPARSEUP-Doc` corpus term weights (`mean_dw_u8 * scale`, `term_df_u32`).
    ///
    /// # Errors
    /// Returns a JS error string if no `FSBPE001` tokenizer is loaded or lengths mismatch.
    #[wasm_bindgen(js_name = loadSparseTermStats)]
    pub fn load_sparse_term_stats(
        &mut self,
        mean_dw_u8: &[u8],
        scale: f32,
        term_df_u32: &[u32],
        num_docs: u32,
    ) -> Result<(), JsValue> {
        let Some(LoadedTokenizer::Bpe(ref bpe)) = self.tokenizer else {
            return Err(JsValue::from_str(
                "loadSparseTermStats requires an FSBPE001 tokenizer loaded first",
            ));
        };
        let mean_opt = (!mean_dw_u8.is_empty()).then_some(mean_dw_u8);
        let df_opt = (!term_df_u32.is_empty()).then_some(term_df_u32);
        let enc = SparseUpDocEncoder::new(bpe, mean_opt, scale, df_opt, num_docs as usize)
            .map_err(|err| to_js_err(&err))?;
        self.sparse_doc = Some(enc);
        Ok(())
    }

    /// Loads a fail-closed SAFE-QE `FSLUT001` (`max`-only) static expansion table.
    ///
    /// # Errors
    /// Returns a JS error string if `agg != "max"` or any SAFE-QE guard fails.
    #[wasm_bindgen(js_name = loadLutMaxBytes)]
    pub fn load_lut_max_bytes(&mut self, fslut_bytes: &[u8]) -> Result<(), JsValue> {
        let lut = StaticLutExpander::from_bytes(fslut_bytes).map_err(|err| to_js_err(&err))?;
        self.lut_max = Some(lut);
        Ok(())
    }

    /// Tokenizes raw text using the loaded `FSBPE001` or `FSWP0001` tokenizer.
    ///
    /// # Errors
    /// Returns a JS error string if no tokenizer is loaded.
    #[wasm_bindgen(js_name = tokenizeText)]
    pub fn tokenize_text(
        &self,
        text: &str,
        add_special_tokens: bool,
        out_token_ids: &mut [u32],
    ) -> Result<u32, JsValue> {
        let ids = match &self.tokenizer {
            Some(LoadedTokenizer::Bpe(bpe)) => bpe.encode(text, add_special_tokens),
            Some(LoadedTokenizer::WordPiece(wp)) => wp.encode(text, add_special_tokens, 0),
            None => return Err(JsValue::from_str("no tokenizer loaded")),
        };
        let n = ids.len().min(out_token_ids.len());
        out_token_ids[..n].copy_from_slice(&ids[..n]);
        Ok(usize_to_u32(n))
    }

    /// Encodes a sparse query using `SPARSEUP-Doc` + optional SAFE-QE `LUT-max` expansion.
    ///
    /// # Errors
    /// Returns a JS error string if no `FSBPE001` tokenizer is loaded.
    #[wasm_bindgen(js_name = encodeSparseQuery)]
    pub fn encode_sparse_query(
        &self,
        text: &str,
        max_terms: u32,
        out_term_ids: &mut [u32],
        out_term_weights: &mut [f32],
    ) -> Result<u32, JsValue> {
        let Some(LoadedTokenizer::Bpe(ref bpe)) = self.tokenizer else {
            return Err(JsValue::from_str(
                "encodeSparseQuery requires an FSBPE001 tokenizer",
            ));
        };
        let Some(ref enc) = self.sparse_doc else {
            return Err(JsValue::from_str(
                "encodeSparseQuery requires an FSBPE001 tokenizer",
            ));
        };
        let out_cap = out_term_ids.len().min(out_term_weights.len());
        if out_cap == 0 {
            return Ok(0);
        }
        let req_cap = max_terms as usize;
        let eff_cap = if req_cap == 0 {
            out_cap
        } else {
            req_cap.min(out_cap)
        };
        let base = enc.encode_query(bpe, text, eff_cap);
        let final_terms = if let Some(ref lut) = self.lut_max {
            lut.expand(text, &base, eff_cap)
        } else {
            base
        };
        let n = final_terms.len().min(out_cap);
        for i in 0..n {
            out_term_ids[i] = final_terms[i].0;
            out_term_weights[i] = final_terms[i].1;
        }
        Ok(usize_to_u32(n))
    }

    /// Loads an opt-in Tier-0 `StaRSE` `.fsq1` container (only available with `--features starse`).
    ///
    /// # Errors
    /// Returns a JS error string if `.fsq1` parsing fails.
    #[cfg(feature = "starse")]
    #[wasm_bindgen(js_name = loadStarseFsq1Bytes)]
    pub fn load_starse_fsq1_bytes(&mut self, fsq1_bytes: &[u8]) -> Result<(), JsValue> {
        let enc = StarseEncoder::from_fsq1_bytes(fsq1_bytes).map_err(|err| to_js_err(&err))?;
        self.starse = Some(enc);
        Ok(())
    }

    /// Encodes `text` with the opt-in Tier-0 `StaRSE` encoder (only with `--features starse`).
    ///
    /// # Errors
    /// Returns a JS error string if tokenizer or `StaRSE` is not loaded.
    #[cfg(feature = "starse")]
    #[wasm_bindgen(js_name = encodeStarseDense)]
    pub fn encode_starse_dense(&self, text: &str, out_vec_f32: &mut [f32]) -> Result<u32, JsValue> {
        let enc = self
            .starse
            .as_ref()
            .ok_or_else(|| JsValue::from_str("StaRSE encoder not loaded"))?;
        let ids = match &self.tokenizer {
            Some(LoadedTokenizer::Bpe(bpe)) => bpe.encode(text, false),
            Some(LoadedTokenizer::WordPiece(wp)) => wp.encode(text, false, 0),
            None => return Err(JsValue::from_str("no tokenizer loaded for StaRSE")),
        };
        let dim = enc
            .encode_ids(&ids, out_vec_f32)
            .map_err(|err| to_js_err(&err))?;
        Ok(usize_to_u32(dim))
    }

    /// Immediately frees opt-in Tier-0 `StaRSE` tables upon Tier-1 readiness.
    #[cfg(feature = "starse")]
    #[wasm_bindgen(js_name = evictStarse)]
    pub fn evict_starse(&mut self) {
        self.starse = None;
    }
}

/// Fuses dense and sparse scored rankings via Theoretical-Min-Max Convex Combination (`TMM+CC`).
#[must_use]
#[expect(
    clippy::too_many_arguments,
    reason = "matches frozen §4.3 fuseTmmCc WASM ABI"
)]
#[wasm_bindgen(js_name = fuseTmmCc)]
pub fn fuse_tmm_cc_wasm(
    dense_ids: &[i32],
    dense_scores: &[f32],
    sparse_ids: &[i32],
    sparse_scores: &[f32],
    sparse_weight: f32,
    top_k: u32,
    out_ids: &mut [i32],
    out_scores: &mut [f32],
) -> u32 {
    usize_to_u32(fuse_tmm_cc(
        dense_ids,
        dense_scores,
        sparse_ids,
        sparse_scores,
        sparse_weight,
        top_k as usize,
        out_ids,
        out_scores,
    ))
}
