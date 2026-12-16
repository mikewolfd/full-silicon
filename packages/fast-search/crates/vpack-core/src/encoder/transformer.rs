//! Zero-ORT Tier-1 `.fsq1` Transformer query encoder (`INT8` & `INT4-g64` + `H_64`).
//!
//! Optimized for the Wave-1C H3 Champion (`bge_4l_h384_int8body_fact256_emb4`:
//! `4L H=384` INT8 body, factorized `256 -> 384` `INT4-g64` + `H_64` embeddings,
//! `cls_mean_gated` `residual_mlp -> 256D`, `FSWP0001` `WordPiece`) AND full
//! general `.fsq1` support (`swiglu_2_67h`, `rmsnorm`/`pre`, `rope`, `FSBPE001`,
//! `vocab_remap_u32`). Uses Safari-safe 15-bit `i16` `i32x4_dot_i16x8` SIMD
//! with zero `i32` overflow and `<= 1.64e-5` parity vs FP32.

// Rust guideline compliant 2026-02-21

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;

use crate::error::VpackError;
use crate::format::fsq1::{
    Fsq1FfnMode, Fsq1HeadType, Fsq1NormPlacement, Fsq1NormType, Fsq1PoolMode, Fsq1PosType,
    Fsq1Quant, Fsq1TensorDesc, Fsq1TokenizerKind, Fsq1TransformerHeader, Fsq1View,
};
use crate::format::view::{AlignedBytes, checked_add_len, checked_mul_len};
use crate::fp16::f16_bits_to_f32;
use crate::json::{JsonValue, write_canonical_json};
use crate::math::{
    exp_f64, gelu_f32, pow_pos_f64, round_ties_even_f32, silu_f32, sin_cos_f64, sqrt_f32, tanh_f32,
};
use crate::simd_wasm::{
    dot_f32, dot_i16_i8_4rows_tiled, dot_i16_i8_4tok_2rows_tiled, dot_i16_i8_tiled,
    dot_i16_int4_g64_4rows, dot_i16_int4_group64,
};
use crate::sparse::tokenizer_bpe::ImplicitMergeBpe;
use crate::sparse::tokenizer_wp::{WordPieceConfig, WordPieceTokenizer};

/// Block-64 orthonormal Walsh-Hadamard transform (`H_64 = H_64^T = H_64^-1`, in-place).
///
/// Requires `buf.len() % 64 == 0`.
pub fn hadamard64_in_place(buf: &mut [f32]) {
    const INV_8: f32 = 0.125_f32;
    for chunk in buf.chunks_exact_mut(64) {
        let mut step = 1usize;
        while step < 64 {
            let stride = step * 2;
            let mut base = 0usize;
            while base < 64 {
                for j in 0..step {
                    let a = chunk[base + j];
                    let b = chunk[base + j + step];
                    chunk[base + j] = a + b;
                    chunk[base + j + step] = a - b;
                }
                base += stride;
            }
            step = stride;
        }
        for v in chunk.iter_mut() {
            *v *= INV_8;
        }
    }
}

/// Owned quantized 2D weight matrix with pre-decoded FP32 scales and bias.
#[derive(Debug, Clone)]
struct LinearWeights {
    quant: Fsq1Quant,
    rows: usize,
    cols: usize,
    hadamard: bool,
    /// Raw `i8` bytes (for `Int8`) or `u8` `split32_pair` nibbles (for `Int4G64`).
    data_u8: Vec<u8>,
    /// Pre-decoded `f32` weights (used only when `quant == F16`).
    data_f32: Vec<f32>,
    /// Pre-decoded `f32` scales (`[rows]` for `Int8`, `[rows * (cols / 64)]` for `Int4G64`).
    scales_f32: Vec<f32>,
    /// Optional pre-decoded `f32` bias (`[rows]`).
    bias_f32: Option<Vec<f32>>,
}

impl LinearWeights {
    fn from_view_shape(
        view: &Fsq1View<'_>,
        name: &str,
        exp_rows: usize,
        exp_cols: usize,
    ) -> Result<Self, VpackError> {
        let desc = view.header().tensors.get(name).ok_or_else(|| {
            VpackError::invalid_format(format!(".fsq1 missing required tensor '{name}'"))
        })?;
        if desc.rows != exp_rows || desc.cols != exp_cols {
            return Err(VpackError::dim_mismatch(format!(
                ".fsq1 tensor '{name}' shape mismatch"
            )));
        }
        Self::from_desc(view, desc)
    }

    fn from_view_cols(
        view: &Fsq1View<'_>,
        name: &str,
        exp_rows: Option<usize>,
        exp_cols: usize,
    ) -> Result<Self, VpackError> {
        let desc = view.header().tensors.get(name).ok_or_else(|| {
            VpackError::invalid_format(format!(".fsq1 missing required tensor '{name}'"))
        })?;
        if desc.cols != exp_cols || exp_rows.is_some_and(|r| desc.rows != r) {
            return Err(VpackError::dim_mismatch(format!(
                ".fsq1 tensor '{name}' shape mismatch"
            )));
        }
        Self::from_desc(view, desc)
    }

    fn from_desc(view: &Fsq1View<'_>, desc: &Fsq1TensorDesc) -> Result<Self, VpackError> {
        let raw_data = view.section_bytes(&desc.data_section)?;
        let (data_u8, data_f32, scales_f32) = match desc.quant {
            Fsq1Quant::Int8 => {
                let sc_name = desc
                    .scales_section
                    .as_deref()
                    .ok_or_else(|| VpackError::invalid_format("int8 tensor missing scales"))?;
                let sc_bits = view.section_f16_bits(sc_name, desc.rows)?;
                let scales: Vec<f32> = sc_bits.iter().map(|&b| f16_bits_to_f32(b)).collect();
                (raw_data.to_vec(), Vec::new(), scales)
            }
            Fsq1Quant::Int4G64 => {
                let sc_name = desc
                    .scales_section
                    .as_deref()
                    .ok_or_else(|| VpackError::invalid_format("int4_g64 tensor missing scales"))?;
                let sc_bits = view.section_f16_bits(sc_name, desc.rows * (desc.cols / 64))?;
                let scales: Vec<f32> = sc_bits.iter().map(|&b| f16_bits_to_f32(b)).collect();
                (raw_data.to_vec(), Vec::new(), scales)
            }
            Fsq1Quant::F16 => {
                let bits = view.section_f16_bits(&desc.data_section, desc.rows * desc.cols)?;
                let floats: Vec<f32> = bits.iter().map(|&b| f16_bits_to_f32(b)).collect();
                (Vec::new(), floats, Vec::new())
            }
        };

        let bias_f32 = if let Some(ref b_name) = desc.bias_section {
            let b_bits = view.section_f16_bits(b_name, desc.rows)?;
            Some(b_bits.iter().map(|&b| f16_bits_to_f32(b)).collect())
        } else {
            None
        };

        Ok(Self {
            quant: desc.quant,
            rows: desc.rows,
            cols: desc.cols,
            hadamard: desc.hadamard,
            data_u8,
            data_f32,
            scales_f32,
            bias_f32,
        })
    }

    #[inline]
    fn needs_input_hadamard(&self) -> bool {
        self.hadamard && self.quant == Fsq1Quant::Int4G64
    }
}

/// Pre-decoded `LayerNorm` or `RMSNorm` parameters in `f32`.
#[derive(Debug, Clone)]
struct NormWeights {
    w_f32: Vec<f32>,
    b_f32: Option<Vec<f32>>,
}

impl NormWeights {
    fn from_view(
        view: &Fsq1View<'_>,
        prefix: &str,
        width: usize,
        norm_type: Fsq1NormType,
    ) -> Result<Self, VpackError> {
        let w_name = format!("{prefix}_w16");
        let w_bits = view.section_f16_bits(&w_name, width)?;
        let w_f32: Vec<f32> = w_bits.iter().map(|&b| f16_bits_to_f32(b)).collect();
        let b_f32 = if norm_type == Fsq1NormType::LayerNorm {
            let b_name = format!("{prefix}_b16");
            let b_bits = view.section_f16_bits(&b_name, width)?;
            Some(b_bits.iter().map(|&b| f16_bits_to_f32(b)).collect())
        } else {
            None
        };
        Ok(Self { w_f32, b_f32 })
    }
}

/// Pre-decoded per-layer Transformer FFN weights.
#[derive(Debug, Clone)]
enum LayerFfnWeights {
    Gelu {
        fc1: LinearWeights,
        fc2: LinearWeights,
    },
    Swiglu {
        gate_proj: LinearWeights,
        up_proj: LinearWeights,
        down_proj: LinearWeights,
    },
}

/// Pre-decoded single Transformer encoder layer weights.
#[derive(Debug, Clone)]
struct TransformerLayer {
    ln1: NormWeights,
    q_proj: LinearWeights,
    k_proj: LinearWeights,
    v_proj: LinearWeights,
    o_proj: LinearWeights,
    ln2: NormWeights,
    ffn: LayerFfnWeights,
}

/// Pre-decoded output projection head weights.
#[derive(Debug, Clone)]
#[cfg_attr(
    target_pointer_width = "64",
    expect(
        clippy::large_enum_variant,
        reason = "HeadWeights is stored once per Tier1Encoder instance"
    )
)]
enum HeadWeights {
    None,
    Linear {
        head_lin: LinearWeights,
    },
    ResidualMlp {
        head_lin: LinearWeights,
        res_fc1: LinearWeights,
        res_ln: NormWeights,
        res_fc2: LinearWeights,
    },
}

/// Loaded tokenizer bound to a [`Tier1Encoder`].
#[derive(Debug, Clone)]
#[expect(
    clippy::large_enum_variant,
    reason = "BoundTokenizer is stored once per Tier1Encoder instance"
)]
pub enum BoundTokenizer {
    /// `ModernBERT` implicit-merge BPE (`FSBPE001`).
    Bpe {
        /// Parsed `FSBPE001` tokenizer.
        inner: ImplicitMergeBpe,
        /// Add `[CLS]`/`[SEP]`.
        add_special_tokens: bool,
        /// Maximum output sequence length.
        max_seq_len: usize,
        /// Optional query prefix string.
        query_prefix: String,
    },
    /// BERT/BGE `WordPiece` (`FSWP0001` or embedded in `.fsq1`).
    WordPiece(WordPieceTokenizer),
}

impl BoundTokenizer {
    /// Tokenizes a query string into token IDs respecting `max_seq_len` and special tokens.
    #[must_use]
    pub fn tokenize(&self, text: &str) -> Vec<u32> {
        match self {
            Self::Bpe {
                inner,
                add_special_tokens,
                max_seq_len,
                query_prefix,
            } => {
                if text.trim().is_empty() {
                    return Vec::new();
                }
                let mut ids = if query_prefix.is_empty() {
                    inner.encode(text, *add_special_tokens)
                } else {
                    let mut full = String::with_capacity(query_prefix.len() + text.len());
                    full.push_str(query_prefix);
                    full.push_str(text);
                    inner.encode(&full, *add_special_tokens)
                };
                if *max_seq_len > 0 && ids.len() > *max_seq_len {
                    ids.truncate(*max_seq_len);
                    if *add_special_tokens && *max_seq_len >= 2 {
                        ids[*max_seq_len - 1] = inner.sep_token_id();
                    }
                }
                ids
            }
            Self::WordPiece(wp) => wp.encode_query(text),
        }
    }
}

/// Pre-quantized 15-bit `i16` activation matrix (`[S, K]`) + per-token scales (`[S]`).
#[derive(Debug, Default, Clone)]
struct QuantizedActs {
    seq_len: usize,
    cols: usize,
    q_i16: Vec<i16>,
    scales: Vec<f32>,
    rot_buf: Vec<f32>,
}

impl QuantizedActs {
    /// Quantizes `x` (`[seq_len, cols]`) to 15-bit `i16` (`[-32767, +32767]`), optionally applying `H_64`.
    fn prepare(&mut self, x: &[f32], seq_len: usize, cols: usize, apply_h64: bool) {
        self.seq_len = seq_len;
        self.cols = cols;
        self.q_i16.resize(seq_len * cols, 0i16);
        self.scales.resize(seq_len, 1e-12_f32);

        if apply_h64 {
            self.rot_buf.resize(seq_len * cols, 0.0_f32);
            self.rot_buf.copy_from_slice(&x[..seq_len * cols]);
            hadamard64_in_place(&mut self.rot_buf);
            quantize_rows_i16(
                &self.rot_buf,
                seq_len,
                cols,
                &mut self.q_i16,
                &mut self.scales,
            );
        } else {
            quantize_rows_i16(x, seq_len, cols, &mut self.q_i16, &mut self.scales);
        }
    }
}

fn quantize_rows_i16(
    src: &[f32],
    seq_len: usize,
    cols: usize,
    dst_i16: &mut [i16],
    dst_scales: &mut [f32],
) {
    for t in 0..seq_len {
        let row = &src[t * cols..(t + 1) * cols];
        let mut amax = 0.0_f32;
        for &v in row {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let scale = (amax / 32767.0_f32).max(1e-12_f32);
        let inv_scale = 1.0_f32 / scale;
        dst_scales[t] = scale;
        let q_row = &mut dst_i16[t * cols..(t + 1) * cols];
        for (dst, &v) in q_row.iter_mut().zip(row.iter()) {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "value is explicitly clamped to [-32767, 32767] before casting to i16"
            )]
            {
                *dst = round_ties_even_f32(v * inv_scale).clamp(-32767.0_f32, 32767.0_f32) as i16;
            }
        }
    }
}

/// Reusable scratch buffers keeping steady-state Tier-1 forward passes allocation-free.
#[derive(Debug, Default, Clone)]
struct ForwardScratch {
    x: Vec<f32>,
    emb_raw: Vec<f32>,
    norm_buf: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    ctx: Vec<f32>,
    attn_out: Vec<f32>,
    ffn_h1: Vec<f32>,
    ffn_h2: Vec<f32>,
    ffn_out: Vec<f32>,
    logits: Vec<f32>,
    pooled: Vec<f32>,
    res_buf: Vec<f32>,
    res_out: Vec<f32>,
    acts: QuantizedActs,
    acts_h64: QuantizedActs,
}

/// Owned Zero-ORT Tier-1 `.fsq1` Transformer query encoder.
#[derive(Debug, Clone)]
pub struct Tier1Encoder {
    model_id: String,
    output_dim: usize,
    l2_normalize_output: bool,
    cfg: Fsq1TransformerHeader,
    vocab_remap: Option<Vec<u32>>,
    word_emb: LinearWeights,
    emb_proj: Option<LinearWeights>,
    pos_emb_f32: Option<Vec<f32>>,
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
    emb_ln: Option<NormWeights>,
    layers: Vec<TransformerLayer>,
    final_ln: Option<NormWeights>,
    mean_gate_tanh: Option<Vec<f32>>,
    head: HeadWeights,
    tokenizer: Option<BoundTokenizer>,
    scratch: ForwardScratch,
}

impl Tier1Encoder {
    /// Parses a `.fsq1` container and optional external tokenizer (`FSBPE001` or `FSWP0001`).
    ///
    /// Pre-decodes all `f16` scales, biases, `LayerNorm`/`RMSNorm` parameters,
    /// positional embeddings, `tanh(mean_gate)`, and `RoPE` tables into `f32` once.
    ///
    /// # Errors
    /// Returns a `VpackError` if `.fsq1` validation or required tensor/tokenizer loading fails.
    #[expect(
        clippy::too_many_lines,
        reason = "single-pass constructor pre-decoding all Tier-1 transformer layers and tokenizer"
    )]
    pub fn from_fsq1_bytes(
        fsq1_bytes: &[u8],
        external_tokenizer_bytes: Option<&[u8]>,
    ) -> Result<Self, VpackError> {
        let aligned = AlignedBytes::from_slice(fsq1_bytes);
        let view = Fsq1View::parse(aligned.as_bytes())?;
        let hdr = view.header();
        let cfg = hdr
            .transformer
            .as_ref()
            .ok_or_else(|| {
                VpackError::invalid_format(".fsq1 container missing 'transformer' descriptor")
            })?
            .clone();

        let vocab_remap = cfg
            .has_vocab_remap
            .then(|| {
                view.section_u32("vocab_remap_u32", cfg.tokenizer_vocab_size)
                    .map(<[u32]>::to_vec)
            })
            .transpose()?;

        let word_emb =
            LinearWeights::from_view_shape(&view, "word_emb", cfg.vocab_size, cfg.embed_dim)?;
        let emb_proj = if cfg.has_emb_proj {
            Some(LinearWeights::from_view_shape(
                &view,
                "emb_proj",
                cfg.hidden_dim,
                cfg.embed_dim,
            )?)
        } else {
            if cfg.embed_dim != cfg.hidden_dim {
                return Err(VpackError::dim_mismatch(
                    ".fsq1 embedDim != hiddenDim without emb_proj",
                ));
            }
            None
        };

        let pos_emb_f32 = (cfg.pos_type == Fsq1PosType::Learned)
            .then(|| {
                let n = checked_mul_len(cfg.max_pos, cfg.hidden_dim)?;
                view.section_f16_bits("pos_emb_f16", n)
                    .map(|bits| bits.iter().map(|&b| f16_bits_to_f32(b)).collect())
            })
            .transpose()?;

        let (rope_cos, rope_sin) = if cfg.pos_type == Fsq1PosType::Rope {
            let theta = cfg.rope_theta.unwrap_or(10_000.0);
            precompute_rope_tables(cfg.max_pos, cfg.head_dim, theta)
        } else {
            (Vec::new(), Vec::new())
        };

        let emb_ln = view
            .has_section("emb_ln_w16")
            .then(|| NormWeights::from_view(&view, "emb_ln", cfg.hidden_dim, cfg.norm_type))
            .transpose()?;

        let mut layers = Vec::with_capacity(cfg.num_layers);
        for li in 0..cfg.num_layers {
            let lp = format!("layers.{li}");
            let h = cfg.hidden_dim;
            let f = cfg.ffn_dim;
            let ln1 = NormWeights::from_view(&view, &format!("{lp}.ln1"), h, cfg.norm_type)?;
            let q_proj = LinearWeights::from_view_shape(&view, &format!("{lp}.q_proj"), h, h)?;
            let k_proj = LinearWeights::from_view_shape(&view, &format!("{lp}.k_proj"), h, h)?;
            let v_proj = LinearWeights::from_view_shape(&view, &format!("{lp}.v_proj"), h, h)?;
            let o_proj = LinearWeights::from_view_shape(&view, &format!("{lp}.o_proj"), h, h)?;
            let ln2 = NormWeights::from_view(&view, &format!("{lp}.ln2"), h, cfg.norm_type)?;
            let ffn = match cfg.ffn_mode {
                Fsq1FfnMode::Gelu4h => LayerFfnWeights::Gelu {
                    fc1: LinearWeights::from_view_shape(&view, &format!("{lp}.fc1"), f, h)?,
                    fc2: LinearWeights::from_view_shape(&view, &format!("{lp}.fc2"), h, f)?,
                },
                Fsq1FfnMode::Swiglu2_67h => LayerFfnWeights::Swiglu {
                    gate_proj: LinearWeights::from_view_shape(
                        &view,
                        &format!("{lp}.gate_proj"),
                        f,
                        h,
                    )?,
                    up_proj: LinearWeights::from_view_shape(&view, &format!("{lp}.up_proj"), f, h)?,
                    down_proj: LinearWeights::from_view_shape(
                        &view,
                        &format!("{lp}.down_proj"),
                        h,
                        f,
                    )?,
                },
            };
            layers.push(TransformerLayer {
                ln1,
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                ln2,
                ffn,
            });
        }

        let final_ln = view
            .has_section("final_ln_w16")
            .then(|| NormWeights::from_view(&view, "final_ln", cfg.hidden_dim, cfg.norm_type))
            .transpose()?;

        let mean_gate_tanh = (cfg.pool_mode == Fsq1PoolMode::ClsMeanGated)
            .then(|| {
                view.section_f16_bits("mean_gate_f16", cfg.hidden_dim)
                    .map(|bits| bits.iter().map(|&b| tanh_f32(f16_bits_to_f32(b))).collect())
            })
            .transpose()?;

        let head = match cfg.head_type {
            Fsq1HeadType::None => {
                if hdr.output_dim > cfg.hidden_dim {
                    return Err(VpackError::dim_mismatch(
                        ".fsq1 outputDim > hiddenDim for headType='none'",
                    ));
                }
                HeadWeights::None
            }
            Fsq1HeadType::Linear => HeadWeights::Linear {
                head_lin: LinearWeights::from_view_shape(
                    &view,
                    "head_lin",
                    hdr.output_dim,
                    cfg.hidden_dim,
                )?,
            },
            Fsq1HeadType::ResidualMlp => {
                let head_lin = LinearWeights::from_view_shape(
                    &view,
                    "head_lin",
                    hdr.output_dim,
                    cfg.hidden_dim,
                )?;
                let exp_res_h = cfg.res_hidden_dim.filter(|&d| d > 0);
                let res_fc1 =
                    LinearWeights::from_view_cols(&view, "res_fc1", exp_res_h, cfg.hidden_dim)?;
                let res_ln = NormWeights::from_view(&view, "res_ln", res_fc1.rows, cfg.norm_type)?;
                let res_fc2 =
                    LinearWeights::from_view_shape(&view, "res_fc2", hdr.output_dim, res_fc1.rows)?;
                HeadWeights::ResidualMlp {
                    head_lin,
                    res_fc1,
                    res_ln,
                    res_fc2,
                }
            }
        };

        let tokenizer = load_bound_tokenizer(&view, external_tokenizer_bytes)?;

        Ok(Self {
            model_id: hdr.model_id.clone(),
            output_dim: hdr.output_dim,
            l2_normalize_output: hdr.l2_normalize_output,
            cfg,
            vocab_remap,
            word_emb,
            emb_proj,
            pos_emb_f32,
            rope_cos,
            rope_sin,
            emb_ln,
            layers,
            final_ln,
            mean_gate_tanh,
            head,
            tokenizer,
            scratch: ForwardScratch::default(),
        })
    }

    /// Returns output embedding dimension (e.g., `256`).
    #[must_use]
    pub const fn output_dim(&self) -> usize {
        self.output_dim
    }

    /// Returns the parsed Tier-1 transformer configuration.
    #[must_use]
    pub const fn config(&self) -> &Fsq1TransformerHeader {
        &self.cfg
    }

    /// Returns canonical JSON metadata describing the loaded Tier-1 encoder.
    #[must_use]
    pub fn meta_json(&self) -> String {
        let mut map = BTreeMap::new();
        map.insert(
            "modelId".to_string(),
            JsonValue::String(self.model_id.clone()),
        );
        map.insert(
            "outputDim".to_string(),
            JsonValue::Uint(self.output_dim as u64),
        );
        map.insert(
            "numLayers".to_string(),
            JsonValue::Uint(self.cfg.num_layers as u64),
        );
        map.insert(
            "hiddenDim".to_string(),
            JsonValue::Uint(self.cfg.hidden_dim as u64),
        );
        map.insert(
            "embedDim".to_string(),
            JsonValue::Uint(self.cfg.embed_dim as u64),
        );
        map.insert(
            "vocabSize".to_string(),
            JsonValue::Uint(self.cfg.vocab_size as u64),
        );
        map.insert(
            "maxPos".to_string(),
            JsonValue::Uint(self.cfg.max_pos as u64),
        );
        map.insert(
            "embQuant".to_string(),
            JsonValue::String(self.word_emb.quant.as_str().to_string()),
        );
        map.insert(
            "hasTokenizer".to_string(),
            JsonValue::Bool(self.tokenizer.is_some()),
        );
        write_canonical_json(&JsonValue::Object(map)).unwrap_or_default()
    }

    /// Tokenizes `text` into `out_token_ids` using the loaded embedded/external tokenizer.
    ///
    /// Returns the number of tokens written (`<= out_token_ids.len()`).
    ///
    /// # Errors
    /// Returns a `VpackError` if no tokenizer was embedded or supplied.
    pub fn tokenize(&self, text: &str, out_token_ids: &mut [u32]) -> Result<usize, VpackError> {
        let tok = self.tokenizer.as_ref().ok_or_else(|| {
            VpackError::invalid_argument(
                "Tier1Encoder has no embedded or external tokenizer loaded",
            )
        })?;
        let ids = tok.tokenize(text);
        let n = ids.len().min(out_token_ids.len());
        out_token_ids[..n].copy_from_slice(&ids[..n]);
        Ok(n)
    }

    /// Runs the full Tier-1 Transformer forward pass on `token_ids`, writing `out_vec[..output_dim]`.
    ///
    /// Returns `output_dim`. Empty `token_ids` produces exact `[0.0; output_dim]`.
    ///
    /// # Errors
    /// Returns a bounds `VpackError` if `out_vec.len() < output_dim`.
    #[expect(
        clippy::too_many_lines,
        reason = "allocation-free end-to-end Tier-1 forward pass reusing scratch buffers"
    )]
    pub fn encode_ids(
        &mut self,
        token_ids: &[u32],
        out_vec: &mut [f32],
    ) -> Result<usize, VpackError> {
        if out_vec.len() < self.output_dim {
            return Err(VpackError::bounds(format!(
                "Tier1Encoder output len {} < output_dim {}",
                out_vec.len(),
                self.output_dim
            )));
        }
        let out = &mut out_vec[..self.output_dim];
        if token_ids.is_empty() {
            out.fill(0.0_f32);
            return Ok(self.output_dim);
        }

        let seq_len = token_ids.len().min(self.cfg.max_pos);
        let h = self.cfg.hidden_dim;
        let e = self.cfg.embed_dim;
        let num_heads = self.cfg.num_heads;
        let head_dim = self.cfg.head_dim;
        let ffn_dim = self.cfg.ffn_dim;
        let norm_type = self.cfg.norm_type;
        let norm_eps = self.cfg.norm_eps;

        let sc = &mut self.scratch;
        sc.x.resize(seq_len * h, 0.0_f32);
        sc.norm_buf.resize(seq_len * h, 0.0_f32);
        sc.q.resize(seq_len * h, 0.0_f32);
        sc.k.resize(seq_len * h, 0.0_f32);
        sc.v.resize(seq_len * h, 0.0_f32);
        sc.ctx.resize(seq_len * h, 0.0_f32);
        sc.attn_out.resize(seq_len * h, 0.0_f32);
        sc.ffn_h1.resize(seq_len * ffn_dim, 0.0_f32);
        sc.ffn_out.resize(seq_len * h, 0.0_f32);
        sc.logits.resize(seq_len * seq_len, 0.0_f32);
        sc.pooled.resize(h, 0.0_f32);

        // 1. Token embedding lookup (+ optional remap + optional H_64 + optional emb_proj).
        if self.emb_proj.is_some() {
            sc.emb_raw.resize(seq_len * e, 0.0_f32);
            lookup_embeddings(
                &self.word_emb,
                self.vocab_remap.as_deref(),
                self.cfg.unk_row,
                &token_ids[..seq_len],
                &mut sc.emb_raw,
            );
            if let Some(ref proj) = self.emb_proj {
                run_linear_single(&sc.emb_raw, seq_len, proj, &mut sc.acts, &mut sc.x);
            }
        } else {
            lookup_embeddings(
                &self.word_emb,
                self.vocab_remap.as_deref(),
                self.cfg.unk_row,
                &token_ids[..seq_len],
                &mut sc.x,
            );
        }

        // Learned positional embeddings.
        if let Some(ref pos) = self.pos_emb_f32 {
            let n = seq_len * h;
            for (dst, &pv) in sc.x[..n].iter_mut().zip(pos[..n].iter()) {
                *dst += pv;
            }
        }

        // Optional embedding norm.
        if let Some(ref ln) = self.emb_ln {
            apply_norm_in_place(&mut sc.x, seq_len, h, ln, norm_type, norm_eps);
        }

        // 2. Transformer layers.
        #[expect(
            clippy::cast_precision_loss,
            reason = "head_dim <= 256 fits exactly in f32"
        )]
        let scale_attn = 1.0_f32 / sqrt_f32(head_dim as f32);

        for layer in &self.layers {
            let attn_in: &[f32] = if self.cfg.norm_placement == Fsq1NormPlacement::Pre {
                apply_norm_to(
                    &sc.x,
                    &mut sc.norm_buf,
                    seq_len,
                    h,
                    &layer.ln1,
                    norm_type,
                    norm_eps,
                );
                &sc.norm_buf
            } else {
                &sc.x
            };

            // Prepare quantized activations ONCE for shared Q/K/V projections!
            let need_plain = (!layer.q_proj.needs_input_hadamard()
                && layer.q_proj.quant != Fsq1Quant::F16)
                || (!layer.k_proj.needs_input_hadamard() && layer.k_proj.quant != Fsq1Quant::F16)
                || (!layer.v_proj.needs_input_hadamard() && layer.v_proj.quant != Fsq1Quant::F16);
            let need_h64 = layer.q_proj.needs_input_hadamard()
                || layer.k_proj.needs_input_hadamard()
                || layer.v_proj.needs_input_hadamard();
            if need_plain {
                sc.acts.prepare(attn_in, seq_len, h, false);
            }
            if need_h64 {
                sc.acts_h64.prepare(attn_in, seq_len, h, true);
            }

            run_linear_prequant(
                attn_in,
                seq_len,
                &layer.q_proj,
                &sc.acts,
                &sc.acts_h64,
                &mut sc.q,
            );
            run_linear_prequant(
                attn_in,
                seq_len,
                &layer.k_proj,
                &sc.acts,
                &sc.acts_h64,
                &mut sc.k,
            );
            run_linear_prequant(
                attn_in,
                seq_len,
                &layer.v_proj,
                &sc.acts,
                &sc.acts_h64,
                &mut sc.v,
            );

            if self.cfg.pos_type == Fsq1PosType::Rope {
                apply_rope_in_place(
                    &mut sc.q,
                    seq_len,
                    num_heads,
                    head_dim,
                    &self.rope_cos,
                    &self.rope_sin,
                );
                apply_rope_in_place(
                    &mut sc.k,
                    seq_len,
                    num_heads,
                    head_dim,
                    &self.rope_cos,
                    &self.rope_sin,
                );
            }

            // Multi-head bidirectional self-attention in FP32.
            sc.ctx.fill(0.0_f32);
            for hi in 0..num_heads {
                let h_off = hi * head_dim;
                for qi in 0..seq_len {
                    let q_slice = &sc.q[qi * h + h_off..qi * h + h_off + head_dim];
                    let row_logits = &mut sc.logits[qi * seq_len..(qi + 1) * seq_len];
                    let mut max_l = f32::NEG_INFINITY;
                    for (ki, logit_slot) in row_logits.iter_mut().enumerate() {
                        let k_slice = &sc.k[ki * h + h_off..ki * h + h_off + head_dim];
                        let l = dot_f32(q_slice, k_slice) * scale_attn;
                        *logit_slot = l;
                        if l > max_l {
                            max_l = l;
                        }
                    }
                    let mut sum_exp = 0.0_f64;
                    for logit_slot in row_logits.iter_mut() {
                        let e_val = exp_f64(f64::from(*logit_slot - max_l));
                        #[expect(
                            clippy::cast_possible_truncation,
                            reason = "softmax probabilities round from f64 to f32 matching Python reference"
                        )]
                        {
                            *logit_slot = e_val as f32;
                            sum_exp += e_val;
                        }
                    }
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "reciprocal softmax sum fits in f32"
                    )]
                    let inv_sum = (1.0_f64 / sum_exp) as f32;
                    for logit_slot in row_logits.iter_mut() {
                        *logit_slot *= inv_sum;
                    }

                    let ctx_row = &mut sc.ctx[qi * h + h_off..qi * h + h_off + head_dim];
                    for (ki, &p) in row_logits.iter().enumerate() {
                        let v_slice = &sc.v[ki * h + h_off..ki * h + h_off + head_dim];
                        for d in 0..head_dim {
                            ctx_row[d] += p * v_slice[d];
                        }
                    }
                }
            }

            run_linear_single(
                &sc.ctx,
                seq_len,
                &layer.o_proj,
                &mut sc.acts,
                &mut sc.attn_out,
            );

            let ffn_in: &[f32] = if self.cfg.norm_placement == Fsq1NormPlacement::Pre {
                for i in 0..seq_len * h {
                    sc.x[i] += sc.attn_out[i];
                }
                apply_norm_to(
                    &sc.x,
                    &mut sc.norm_buf,
                    seq_len,
                    h,
                    &layer.ln2,
                    norm_type,
                    norm_eps,
                );
                &sc.norm_buf
            } else {
                for i in 0..seq_len * h {
                    sc.x[i] += sc.attn_out[i];
                }
                apply_norm_in_place(&mut sc.x, seq_len, h, &layer.ln1, norm_type, norm_eps);
                &sc.x
            };

            match &layer.ffn {
                LayerFfnWeights::Gelu { fc1, fc2 } => {
                    run_linear_single(ffn_in, seq_len, fc1, &mut sc.acts, &mut sc.ffn_h1);
                    for v in &mut sc.ffn_h1[..seq_len * ffn_dim] {
                        *v = gelu_f32(*v);
                    }
                    run_linear_single(&sc.ffn_h1, seq_len, fc2, &mut sc.acts, &mut sc.ffn_out);
                }
                LayerFfnWeights::Swiglu {
                    gate_proj,
                    up_proj,
                    down_proj,
                } => {
                    sc.ffn_h2.resize(seq_len * ffn_dim, 0.0_f32);
                    let need_p = (!gate_proj.needs_input_hadamard()
                        && gate_proj.quant != Fsq1Quant::F16)
                        || (!up_proj.needs_input_hadamard() && up_proj.quant != Fsq1Quant::F16);
                    let need_h = gate_proj.needs_input_hadamard() || up_proj.needs_input_hadamard();
                    if need_p {
                        sc.acts.prepare(ffn_in, seq_len, h, false);
                    }
                    if need_h {
                        sc.acts_h64.prepare(ffn_in, seq_len, h, true);
                    }
                    run_linear_prequant(
                        ffn_in,
                        seq_len,
                        gate_proj,
                        &sc.acts,
                        &sc.acts_h64,
                        &mut sc.ffn_h1,
                    );
                    run_linear_prequant(
                        ffn_in,
                        seq_len,
                        up_proj,
                        &sc.acts,
                        &sc.acts_h64,
                        &mut sc.ffn_h2,
                    );
                    for i in 0..seq_len * ffn_dim {
                        sc.ffn_h1[i] = silu_f32(sc.ffn_h1[i]) * sc.ffn_h2[i];
                    }
                    run_linear_single(
                        &sc.ffn_h1,
                        seq_len,
                        down_proj,
                        &mut sc.acts,
                        &mut sc.ffn_out,
                    );
                }
            }

            if self.cfg.norm_placement == Fsq1NormPlacement::Pre {
                for i in 0..seq_len * h {
                    sc.x[i] += sc.ffn_out[i];
                }
            } else {
                for i in 0..seq_len * h {
                    sc.x[i] += sc.ffn_out[i];
                }
                apply_norm_in_place(&mut sc.x, seq_len, h, &layer.ln2, norm_type, norm_eps);
            }
        }

        if let Some(ref fln) = self.final_ln {
            apply_norm_in_place(&mut sc.x, seq_len, h, fln, norm_type, norm_eps);
        }

        // 3. Pooling -> `sc.pooled[..h]`.
        match self.cfg.pool_mode {
            Fsq1PoolMode::Mean => {
                mean_pool(&sc.x, seq_len, h, &mut sc.pooled);
            }
            Fsq1PoolMode::Cls => {
                sc.pooled.copy_from_slice(&sc.x[..h]);
            }
            Fsq1PoolMode::ClsMeanGated => {
                let mut cls_v = vec![0.0_f32; h];
                cls_v.copy_from_slice(&sc.x[..h]);
                l2_normalize_in_place(&mut cls_v);
                mean_pool(&sc.x, seq_len, h, &mut sc.pooled);
                l2_normalize_in_place(&mut sc.pooled);
                if let Some(ref gate_tanh) = self.mean_gate_tanh {
                    for d in 0..h {
                        sc.pooled[d] = cls_v[d] + gate_tanh[d] * sc.pooled[d];
                    }
                }
                l2_normalize_in_place(&mut sc.pooled);
            }
        }

        // 4. Projection Head -> `out[..output_dim]`.
        match &self.head {
            HeadWeights::None => {
                out.copy_from_slice(&sc.pooled[..self.output_dim]);
            }
            HeadWeights::Linear { head_lin } => {
                run_linear_single(&sc.pooled, 1, head_lin, &mut sc.acts, out);
            }
            HeadWeights::ResidualMlp {
                head_lin,
                res_fc1,
                res_ln,
                res_fc2,
            } => {
                let r_dim = res_fc1.rows;
                sc.res_buf.resize(r_dim, 0.0_f32);
                sc.res_out.resize(self.output_dim, 0.0_f32);
                run_linear_single(&sc.pooled, 1, head_lin, &mut sc.acts, out);
                run_linear_single(&sc.pooled, 1, res_fc1, &mut sc.acts, &mut sc.res_buf);
                apply_norm_in_place(&mut sc.res_buf, 1, r_dim, res_ln, norm_type, norm_eps);
                for v in &mut sc.res_buf[..r_dim] {
                    *v = gelu_f32(*v);
                }
                run_linear_single(&sc.res_buf, 1, res_fc2, &mut sc.acts, &mut sc.res_out);
                for (dst, &r_val) in out.iter_mut().zip(sc.res_out.iter()) {
                    *dst += r_val;
                }
            }
        }

        if self.l2_normalize_output {
            l2_normalize_in_place(out);
        }
        Ok(self.output_dim)
    }

    /// Tokenizes `text` and runs the Tier-1 Transformer forward pass into `out_vec`.
    ///
    /// # Errors
    /// Returns a `VpackError` if no tokenizer is bound or `out_vec.len() < output_dim`.
    pub fn encode_text(&mut self, text: &str, out_vec: &mut [f32]) -> Result<usize, VpackError> {
        let ids = {
            let tok = self.tokenizer.as_ref().ok_or_else(|| {
                VpackError::invalid_argument(
                    "Tier1Encoder::encode_text requires an embedded or external tokenizer",
                )
            })?;
            tok.tokenize(text)
        };
        self.encode_ids(&ids, out_vec)
    }

    /// Encodes a batch of `batch_size` padded/fixed-length token sequences (`[batch_size, seq_len]`).
    ///
    /// Writes `[batch_size, output_dim]` embeddings into `out_vecs` and returns `batch_size`.
    ///
    /// # Errors
    /// Returns a bounds `VpackError` if input or output buffers are too small.
    pub fn encode_batch_ids(
        &mut self,
        flat_ids: &[u32],
        seq_len: usize,
        batch_size: usize,
        out_vecs: &mut [f32],
    ) -> Result<usize, VpackError> {
        let req_in = batch_size
            .checked_mul(seq_len)
            .ok_or_else(|| VpackError::bounds("encode_batch_ids input size overflow"))?;
        let req_out = batch_size
            .checked_mul(self.output_dim)
            .ok_or_else(|| VpackError::bounds("encode_batch_ids output size overflow"))?;
        if flat_ids.len() < req_in || out_vecs.len() < req_out {
            return Err(VpackError::bounds("encode_batch_ids slice too small"));
        }
        let odim = self.output_dim;
        for b in 0..batch_size {
            let ids = &flat_ids[b * seq_len..(b + 1) * seq_len];
            let out_row = &mut out_vecs[b * odim..(b + 1) * odim];
            self.encode_ids(ids, out_row)?;
        }
        Ok(batch_size)
    }
}

fn load_bound_tokenizer(
    view: &Fsq1View<'_>,
    external_bytes: Option<&[u8]>,
) -> Result<Option<BoundTokenizer>, VpackError> {
    if let Some(ext) = external_bytes {
        if ext.len() >= 8 && &ext[..8] == crate::sparse::tokenizer_bpe::FSBPE_V1_MAGIC {
            let bpe = ImplicitMergeBpe::from_bytes(ext)?;
            let th = view.header().tokenizer.as_ref();
            return Ok(Some(BoundTokenizer::Bpe {
                add_special_tokens: th.is_none_or(|t| t.add_special_tokens),
                max_seq_len: th.map_or(128, |t| t.max_seq_len),
                query_prefix: th.map_or_else(String::new, |t| t.query_prefix.clone()),
                inner: bpe,
            }));
        }
        if ext.len() >= 8 && &ext[..8] == crate::sparse::tokenizer_wp::FSWP_V1_MAGIC {
            let wp = WordPieceTokenizer::from_bytes(ext)?;
            return Ok(Some(BoundTokenizer::WordPiece(wp)));
        }
        return Err(VpackError::invalid_format(
            "external tokenizer bytes must start with FSBPE001 or FSWP0001 magic",
        ));
    }

    let Some(th) = view.header().tokenizer.as_ref() else {
        return Ok(None);
    };
    match th.kind {
        Fsq1TokenizerKind::Fsbpe001 => {
            if let Some(ref sec) = th.embedded_section {
                let blob = view.section_bytes(sec)?;
                let bpe = ImplicitMergeBpe::from_bytes(blob)?;
                return Ok(Some(BoundTokenizer::Bpe {
                    inner: bpe,
                    add_special_tokens: th.add_special_tokens,
                    max_seq_len: th.max_seq_len,
                    query_prefix: th.query_prefix.clone(),
                }));
            }
            Ok(None)
        }
        Fsq1TokenizerKind::WordPiece => {
            if let (Some(off_sec), Some(utf8_sec)) =
                (&th.vocab_offsets_section, &th.vocab_utf8_section)
            {
                let offs = view.section_u32(off_sec, checked_add_len(th.vocab_size, 1)?)?;
                let utf8 = view.section_bytes(utf8_sec)?;
                let wp = WordPieceTokenizer::from_raw_vocab(
                    offs,
                    utf8,
                    WordPieceConfig {
                        do_lower_case: th.do_lower_case,
                        strip_accents: th.strip_accents,
                        continuing_subword_prefix: th.continuing_subword_prefix.clone(),
                        max_input_chars_per_word: th.max_input_chars_per_word,
                        cls_token_id: th.cls_token_id,
                        sep_token_id: th.sep_token_id,
                        pad_token_id: th.pad_token_id,
                        unk_token_id: th.unk_token_id,
                        max_seq_len: th.max_seq_len,
                        add_special_tokens: th.add_special_tokens,
                        query_prefix: th.query_prefix.clone(),
                    },
                )?;
                return Ok(Some(BoundTokenizer::WordPiece(wp)));
            }
            Ok(None)
        }
    }
}

fn lookup_embeddings(
    word_emb: &LinearWeights,
    vocab_remap: Option<&[u32]>,
    unk_row: u32,
    token_ids: &[u32],
    out: &mut [f32],
) {
    let v_sz = word_emb.rows;
    let e_dim = word_emb.cols;
    for (t, &raw_tid) in token_ids.iter().enumerate() {
        let mapped = if let Some(remap) = vocab_remap {
            remap.get(raw_tid as usize).copied().unwrap_or(unk_row)
        } else {
            raw_tid
        };
        let row_idx = (mapped as usize).min(v_sz.saturating_sub(1));
        let dst = &mut out[t * e_dim..(t + 1) * e_dim];
        match word_emb.quant {
            Fsq1Quant::Int8 => {
                let scale = word_emb.scales_f32[row_idx];
                let row = &word_emb.data_u8[row_idx * e_dim..(row_idx + 1) * e_dim];
                for (d, &b) in row.iter().enumerate() {
                    let q = i8::from_ne_bytes([b]);
                    dst[d] = f32::from(q) * scale;
                }
            }
            Fsq1Quant::Int4G64 => {
                let ng = e_dim / 64;
                let row_p = &word_emb.data_u8[row_idx * (e_dim / 2)..(row_idx + 1) * (e_dim / 2)];
                let row_s = &word_emb.scales_f32[row_idx * ng..(row_idx + 1) * ng];
                for (g, &s) in row_s.iter().enumerate() {
                    let p_off = g * 32;
                    let d_off = g * 64;
                    for j in 0..32 {
                        let byte = row_p[p_off + j];
                        let lo = i32::from(byte & 0x0F) - 8;
                        let hi = i32::from(byte >> 4) - 8;
                        #[expect(
                            clippy::cast_precision_loss,
                            reason = "int4 values [-8, 7] fit exactly in f32"
                        )]
                        {
                            dst[d_off + j] = (lo as f32) * s;
                            dst[d_off + 32 + j] = (hi as f32) * s;
                        }
                    }
                }
                if word_emb.hadamard {
                    hadamard64_in_place(dst);
                }
            }
            Fsq1Quant::F16 => {
                let row = &word_emb.data_f32[row_idx * e_dim..(row_idx + 1) * e_dim];
                dst.copy_from_slice(row);
            }
        }
    }
}

fn run_linear_single(
    x: &[f32],
    seq_len: usize,
    w: &LinearWeights,
    acts: &mut QuantizedActs,
    out: &mut [f32],
) {
    if w.quant == Fsq1Quant::F16 {
        run_linear_f16(x, seq_len, w, out);
        return;
    }
    acts.prepare(x, seq_len, w.cols, w.needs_input_hadamard());
    run_linear_from_quant(w, acts, out);
}

fn run_linear_prequant(
    x: &[f32],
    seq_len: usize,
    w: &LinearWeights,
    acts_plain: &QuantizedActs,
    acts_h64: &QuantizedActs,
    out: &mut [f32],
) {
    if w.quant == Fsq1Quant::F16 {
        run_linear_f16(x, seq_len, w, out);
        return;
    }
    let acts = if w.needs_input_hadamard() {
        acts_h64
    } else {
        acts_plain
    };
    run_linear_from_quant(w, acts, out);
}

fn run_linear_f16(x: &[f32], seq_len: usize, w: &LinearWeights, out: &mut [f32]) {
    let rows = w.rows;
    let cols = w.cols;
    for t in 0..seq_len {
        let x_row = &x[t * cols..(t + 1) * cols];
        let y_row = &mut out[t * rows..(t + 1) * rows];
        for r in 0..rows {
            let w_row = &w.data_f32[r * cols..(r + 1) * cols];
            let mut val = dot_f32(x_row, w_row);
            if let Some(ref b) = w.bias_f32 {
                val += b[r];
            }
            y_row[r] = val;
        }
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "4-row tiled INT8 and INT4-g64 SIMD linear dispatch"
)]
fn run_linear_from_quant(w: &LinearWeights, acts: &QuantizedActs, out: &mut [f32]) {
    let seq_len = acts.seq_len;
    let rows = w.rows;
    let cols = w.cols;
    let bias = w.bias_f32.as_deref();

    match w.quant {
        Fsq1Quant::Int8 => {
            let w_i8: &[i8] = bytemuck::cast_slice(&w.data_u8);
            let mut r = 0usize;
            if seq_len >= 4 {
                while r + 2 <= rows {
                    let wr0 = &w_i8[r * cols..(r + 1) * cols];
                    let wr1 = &w_i8[(r + 1) * cols..(r + 2) * cols];
                    let s0 = w.scales_f32[r];
                    let s1 = w.scales_f32[r + 1];
                    let b0 = bias.map_or(0.0_f32, |b| b[r]);
                    let b1 = bias.map_or(0.0_f32, |b| b[r + 1]);

                    let mut t = 0usize;
                    while t + 4 <= seq_len {
                        let xr0 = &acts.q_i16[t * cols..(t + 1) * cols];
                        let xr1 = &acts.q_i16[(t + 1) * cols..(t + 2) * cols];
                        let xr2 = &acts.q_i16[(t + 2) * cols..(t + 3) * cols];
                        let xr3 = &acts.q_i16[(t + 3) * cols..(t + 4) * cols];
                        let dots4 = dot_i16_i8_4tok_2rows_tiled([xr0, xr1, xr2, xr3], [wr0, wr1]);
                        #[expect(
                            clippy::cast_precision_loss,
                            reason = "i64 tile sum converts cleanly to f32 matching Python SIMD oracle"
                        )]
                        for (dt, dots) in dots4.iter().enumerate() {
                            let xs = acts.scales[t + dt];
                            let y_off = (t + dt) * rows + r;
                            out[y_off] = (dots[0] as f32) * xs * s0 + b0;
                            out[y_off + 1] = (dots[1] as f32) * xs * s1 + b1;
                        }
                        t += 4;
                    }
                    while t < seq_len {
                        let xr = &acts.q_i16[t * cols..(t + 1) * cols];
                        let xs = acts.scales[t];
                        let d0 = dot_i16_i8_tiled(xr, wr0);
                        let d1 = dot_i16_i8_tiled(xr, wr1);
                        let y_off = t * rows + r;
                        #[expect(
                            clippy::cast_precision_loss,
                            reason = "i64 tile sum converts cleanly to f32 matching Python SIMD oracle"
                        )]
                        let [f0, f1] = [d0 as f32, d1 as f32];
                        out[y_off] = f0 * xs * s0 + b0;
                        out[y_off + 1] = f1 * xs * s1 + b1;
                        t += 1;
                    }
                    r += 2;
                }
            } else {
                while r + 4 <= rows {
                    let wr0 = &w_i8[r * cols..(r + 1) * cols];
                    let wr1 = &w_i8[(r + 1) * cols..(r + 2) * cols];
                    let wr2 = &w_i8[(r + 2) * cols..(r + 3) * cols];
                    let wr3 = &w_i8[(r + 3) * cols..(r + 4) * cols];
                    let s0 = w.scales_f32[r];
                    let s1 = w.scales_f32[r + 1];
                    let s2 = w.scales_f32[r + 2];
                    let s3 = w.scales_f32[r + 3];
                    let b0 = bias.map_or(0.0_f32, |b| b[r]);
                    let b1 = bias.map_or(0.0_f32, |b| b[r + 1]);
                    let b2 = bias.map_or(0.0_f32, |b| b[r + 2]);
                    let b3 = bias.map_or(0.0_f32, |b| b[r + 3]);

                    for t in 0..seq_len {
                        let xr = &acts.q_i16[t * cols..(t + 1) * cols];
                        let xs = acts.scales[t];
                        let dots = dot_i16_i8_4rows_tiled(xr, wr0, wr1, wr2, wr3);
                        let y_off = t * rows + r;
                        #[expect(
                            clippy::cast_precision_loss,
                            reason = "i64 tile sum converts cleanly to f32 matching Python SIMD oracle"
                        )]
                        let [d0, d1, d2, d3] = [
                            dots[0] as f32,
                            dots[1] as f32,
                            dots[2] as f32,
                            dots[3] as f32,
                        ];
                        out[y_off] = d0 * xs * s0 + b0;
                        out[y_off + 1] = d1 * xs * s1 + b1;
                        out[y_off + 2] = d2 * xs * s2 + b2;
                        out[y_off + 3] = d3 * xs * s3 + b3;
                    }
                    r += 4;
                }
            }
            while r < rows {
                let wr = &w_i8[r * cols..(r + 1) * cols];
                let sr = w.scales_f32[r];
                let br = bias.map_or(0.0_f32, |b| b[r]);
                for t in 0..seq_len {
                    let xr = &acts.q_i16[t * cols..(t + 1) * cols];
                    let xs = acts.scales[t];
                    let d = dot_i16_i8_tiled(xr, wr);
                    #[expect(
                        clippy::cast_precision_loss,
                        reason = "i64 tile sum converts cleanly to f32"
                    )]
                    {
                        out[t * rows + r] = (d as f32) * xs * sr + br;
                    }
                }
                r += 1;
            }
        }
        Fsq1Quant::Int4G64 => {
            let ng = cols / 64;
            let row_bytes = cols / 2;
            let mut r = 0usize;
            while r + 4 <= rows {
                let pack0 = &w.data_u8[r * row_bytes..(r + 1) * row_bytes];
                let pack1 = &w.data_u8[(r + 1) * row_bytes..(r + 2) * row_bytes];
                let pack2 = &w.data_u8[(r + 2) * row_bytes..(r + 3) * row_bytes];
                let pack3 = &w.data_u8[(r + 3) * row_bytes..(r + 4) * row_bytes];
                let sc0 = &w.scales_f32[r * ng..(r + 1) * ng];
                let sc1 = &w.scales_f32[(r + 1) * ng..(r + 2) * ng];
                let sc2 = &w.scales_f32[(r + 2) * ng..(r + 3) * ng];
                let sc3 = &w.scales_f32[(r + 3) * ng..(r + 4) * ng];
                let b0 = bias.map_or(0.0_f32, |b| b[r]);
                let b1 = bias.map_or(0.0_f32, |b| b[r + 1]);
                let b2 = bias.map_or(0.0_f32, |b| b[r + 2]);
                let b3 = bias.map_or(0.0_f32, |b| b[r + 3]);

                for t in 0..seq_len {
                    let xr = &acts.q_i16[t * cols..(t + 1) * cols];
                    let xs = acts.scales[t];
                    let vals = dot_i16_int4_g64_4rows(
                        xr,
                        xs,
                        [pack0, pack1, pack2, pack3],
                        [sc0, sc1, sc2, sc3],
                    );
                    let y_off = t * rows + r;
                    out[y_off] = vals[0] + b0;
                    out[y_off + 1] = vals[1] + b1;
                    out[y_off + 2] = vals[2] + b2;
                    out[y_off + 3] = vals[3] + b3;
                }
                r += 4;
            }
            while r < rows {
                let wp = &w.data_u8[r * row_bytes..(r + 1) * row_bytes];
                let ws = &w.scales_f32[r * ng..(r + 1) * ng];
                let br = bias.map_or(0.0_f32, |b| b[r]);
                for t in 0..seq_len {
                    let xr = &acts.q_i16[t * cols..(t + 1) * cols];
                    let xs = acts.scales[t];
                    let mut acc = 0.0_f32;
                    for g in 0..ng {
                        let d_i32 = dot_i16_int4_group64(
                            &xr[g * 64..(g + 1) * 64],
                            &wp[g * 32..(g + 1) * 32],
                        );
                        #[expect(
                            clippy::cast_precision_loss,
                            reason = "group-64 i32 dot <= 16.7M fits cleanly in f32"
                        )]
                        {
                            acc += (d_i32 as f32) * (xs * ws[g]);
                        }
                    }
                    out[t * rows + r] = acc + br;
                }
                r += 1;
            }
        }
        Fsq1Quant::F16 => unreachable!(),
    }
}

fn apply_norm_in_place(
    buf: &mut [f32],
    seq_len: usize,
    width: usize,
    norm: &NormWeights,
    norm_type: Fsq1NormType,
    eps: f32,
) {
    #[expect(
        clippy::cast_precision_loss,
        reason = "hidden width <= 4096 fits exactly in f32"
    )]
    let w_f32 = width as f32;
    for t in 0..seq_len {
        let row = &mut buf[t * width..(t + 1) * width];
        match norm_type {
            Fsq1NormType::LayerNorm => {
                let mut sum = 0.0_f32;
                for &v in row.iter() {
                    sum += v;
                }
                let mean = sum / w_f32;
                let mut var = 0.0_f32;
                for &v in row.iter() {
                    let d = v - mean;
                    var += d * d;
                }
                let inv_std = 1.0_f32 / sqrt_f32(var / w_f32 + eps);
                let b = norm.b_f32.as_deref();
                for d in 0..width {
                    let y = (row[d] - mean) * inv_std * norm.w_f32[d];
                    row[d] = if let Some(bias) = b { y + bias[d] } else { y };
                }
            }
            Fsq1NormType::RmsNorm => {
                let mut sq = 0.0_f32;
                for &v in row.iter() {
                    sq += v * v;
                }
                let inv_rms = 1.0_f32 / sqrt_f32(sq / w_f32 + eps);
                for (dst, &w_val) in row.iter_mut().zip(norm.w_f32.iter()) {
                    *dst = *dst * inv_rms * w_val;
                }
            }
        }
    }
}

fn apply_norm_to(
    src: &[f32],
    dst: &mut [f32],
    seq_len: usize,
    width: usize,
    norm: &NormWeights,
    norm_type: Fsq1NormType,
    eps: f32,
) {
    dst[..seq_len * width].copy_from_slice(&src[..seq_len * width]);
    apply_norm_in_place(dst, seq_len, width, norm, norm_type, eps);
}

#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "RoPE frequencies are computed in f64 and cast to f32 matching Python reference"
)]
fn precompute_rope_tables(max_pos: usize, head_dim: usize, theta: f64) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let mut inv_freq = vec![0.0_f64; half];
    for (i, slot) in inv_freq.iter_mut().enumerate() {
        let exp = (2.0 * (i as f64)) / (head_dim as f64);
        *slot = 1.0 / pow_pos_f64(theta, exp);
    }
    let mut cos_tbl = vec![0.0_f32; max_pos * half];
    let mut sin_tbl = vec![0.0_f32; max_pos * half];
    for pos in 0..max_pos {
        let pf = pos as f64;
        for i in 0..half {
            let (s, c) = sin_cos_f64(pf * inv_freq[i]);
            cos_tbl[pos * half + i] = c as f32;
            sin_tbl[pos * half + i] = s as f32;
        }
    }
    (cos_tbl, sin_tbl)
}

fn apply_rope_in_place(
    x: &mut [f32],
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    cos_tbl: &[f32],
    sin_tbl: &[f32],
) {
    let half = head_dim / 2;
    let hidden = num_heads * head_dim;
    for pos in 0..seq_len {
        let cos = &cos_tbl[pos * half..(pos + 1) * half];
        let sin = &sin_tbl[pos * half..(pos + 1) * half];
        for hi in 0..num_heads {
            let off = pos * hidden + hi * head_dim;
            for i in 0..half {
                let x0 = x[off + i];
                let x1 = x[off + half + i];
                let c = cos[i];
                let s = sin[i];
                x[off + i] = x0 * c - x1 * s;
                x[off + half + i] = x0 * s + x1 * c;
            }
        }
    }
}

fn mean_pool(x: &[f32], seq_len: usize, width: usize, out: &mut [f32]) {
    out[..width].fill(0.0_f32);
    for t in 0..seq_len {
        let row = &x[t * width..(t + 1) * width];
        for d in 0..width {
            out[d] += row[d];
        }
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "seq_len <= 512 fits exactly in f32"
    )]
    let inv = 1.0_f32 / (seq_len as f32);
    for v in &mut out[..width] {
        *v *= inv;
    }
}

fn l2_normalize_in_place(v: &mut [f32]) {
    let mut sq = 0.0_f32;
    for &x in v.iter() {
        sq += x * x;
    }
    let norm = sqrt_f32(sq);
    if norm > 1e-12_f32 {
        let inv = 1.0_f32 / norm;
        for x in v.iter_mut() {
            *x *= inv;
        }
    } else {
        v.fill(0.0_f32);
    }
}
