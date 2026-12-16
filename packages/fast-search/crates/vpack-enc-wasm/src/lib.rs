//! Lazy-loaded Safari-safe `wasm-bindgen` entrypoints for `vpack-enc.wasm`.
//!
//! Executes `.fsq1` (`FSQ00001`) Tier-1 Transformer query encoders with zero
//! ONNX Runtime (`ORT`) dependency, writing directly into caller-owned
//! `Float32Array` / `Uint32Array` buffers.

// Rust guideline compliant 2026-02-21
#![forbid(unsafe_code)]

use wasm_bindgen::prelude::{JsValue, wasm_bindgen};

use vpack_core::{Tier1Encoder, VpackError};

fn to_js_err(err: &VpackError) -> JsValue {
    JsValue::from_str(&err.to_string())
}

#[inline]
fn usize_to_u32(val: usize) -> u32 {
    u32::try_from(val).unwrap_or(u32::MAX)
}

/// Lazy-loaded Tier-1 `.fsq1` Transformer query encoder handle.
#[derive(Debug)]
#[wasm_bindgen]
pub struct Tier1EncoderHandle {
    inner: Tier1Encoder,
}

#[wasm_bindgen]
impl Tier1EncoderHandle {
    /// Parses a `.fsq1` container and optional external tokenizer (`FSBPE001` or `FSWP0001`).
    ///
    /// # Errors
    /// Returns a JS error string if `.fsq1` or tokenizer validation fails.
    #[expect(
        clippy::needless_pass_by_value,
        reason = "wasm-bindgen requires owned Option<Vec<u8>> for optional Uint8Array JS arguments"
    )]
    #[wasm_bindgen(js_name = fromFsq1Bytes)]
    pub fn from_fsq1_bytes(
        fsq1_bytes: &[u8],
        external_tokenizer_bytes: Option<Vec<u8>>,
    ) -> Result<Self, JsValue> {
        let inner = Tier1Encoder::from_fsq1_bytes(fsq1_bytes, external_tokenizer_bytes.as_deref())
            .map_err(|err| to_js_err(&err))?;
        Ok(Self { inner })
    }

    /// Returns canonical JSON metadata describing the loaded Tier-1 encoder.
    #[must_use]
    #[wasm_bindgen(js_name = metaJson)]
    pub fn meta_json(&self) -> String {
        self.inner.meta_json()
    }

    /// Tokenizes `text` into `out_token_ids` and returns the number of tokens written.
    ///
    /// # Errors
    /// Returns a JS error string if no tokenizer is embedded or provided.
    #[wasm_bindgen(js_name = tokenize)]
    pub fn tokenize(&self, text: &str, out_token_ids: &mut [u32]) -> Result<u32, JsValue> {
        let n = self
            .inner
            .tokenize(text, out_token_ids)
            .map_err(|err| to_js_err(&err))?;
        Ok(usize_to_u32(n))
    }

    /// Encodes a token ID sequence into `out_vec_f32` and returns `outputDim`.
    ///
    /// # Errors
    /// Returns a JS error string if `out_vec_f32.len() < outputDim`.
    #[wasm_bindgen(js_name = encodeIds)]
    pub fn encode_ids(
        &mut self,
        token_ids: &[u32],
        out_vec_f32: &mut [f32],
    ) -> Result<u32, JsValue> {
        let dim = self
            .inner
            .encode_ids(token_ids, out_vec_f32)
            .map_err(|err| to_js_err(&err))?;
        Ok(usize_to_u32(dim))
    }

    /// Tokenizes and encodes `text` into `out_vec_f32` and returns `outputDim`.
    ///
    /// # Errors
    /// Returns a JS error string if no tokenizer is loaded or output buffer is too small.
    #[wasm_bindgen(js_name = encodeText)]
    pub fn encode_text(&mut self, text: &str, out_vec_f32: &mut [f32]) -> Result<u32, JsValue> {
        let dim = self
            .inner
            .encode_text(text, out_vec_f32)
            .map_err(|err| to_js_err(&err))?;
        Ok(usize_to_u32(dim))
    }

    /// Encodes a batch of `batch_size` sequences `[batch_size, seq_len]` into `[batch_size, outputDim]`.
    ///
    /// # Errors
    /// Returns a JS error string on buffer size mismatch.
    #[wasm_bindgen(js_name = encodeBatchIds)]
    pub fn encode_batch_ids(
        &mut self,
        flat_ids: &[u32],
        seq_len: u32,
        batch_size: u32,
        out_vecs_f32: &mut [f32],
    ) -> Result<u32, JsValue> {
        let n = self
            .inner
            .encode_batch_ids(
                flat_ids,
                seq_len as usize,
                batch_size as usize,
                out_vecs_f32,
            )
            .map_err(|err| to_js_err(&err))?;
        Ok(usize_to_u32(n))
    }
}
