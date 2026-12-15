//! Zero-copy `.fsq1` (`FSQ00001`) query-encoder weight-pack container parser.
//!
//! Validates the 64-byte-aligned container header, pairwise non-overlapping
//! sections, tokenizer descriptor (`fsbpe001` or `wordpiece`), optional Tier-0
//! `starse` / `lutMax` descriptors, and optional Tier-1 `transformer` +
//! per-tensor descriptors (`int8`, `int4_g64` `split32_pair`, `f16`) with zero
//! `serde_json` and zero `unsafe`.

// Rust guideline compliant 2026-02-21

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::error::VpackError;
use crate::format::view::{
    ALIGN_64, cast_aligned_slice, checked_add_len, checked_mul_len, parse_sections_json,
    read_le_u64, u64_to_usize,
};
use crate::format::vpack_v3::SectionSpan;
use crate::json::{JsonValue, parse_json_bytes};

/// Eight-byte magic header for `.fsq1` query-encoder weight packs (`FSQ00001`).
pub const FSQ1_MAGIC: &[u8; 8] = b"FSQ00001";

/// Required `schemaVersion` for `.fsq1`.
pub const FSQ1_SCHEMA_VERSION: &str = "1";

/// Weight quantization format for a 2D tensor inside `.fsq1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Fsq1Quant {
    /// Per-output-channel symmetric signed 8-bit (`i8[rows, cols]` + `<f2[rows]`).
    Int8,
    /// Group-64 symmetric signed 4-bit `split32_pair` (`u8[rows, cols/2]` + `<f2[rows, cols/64]`).
    Int4G64,
    /// Raw little-endian IEEE-754 binary16 (`<f2[rows, cols]`).
    F16,
}

impl Fsq1Quant {
    /// Parses a `.fsq1` tensor `"quant"` string.
    ///
    /// # Errors
    /// Returns an invalid-format `VpackError` for unsupported quantizer names.
    pub fn from_str_name(s: &str) -> Result<Self, VpackError> {
        match s {
            "int8" => Ok(Self::Int8),
            "int4_g64" => Ok(Self::Int4G64),
            "f16" => Ok(Self::F16),
            other => Err(VpackError::invalid_format(format!(
                "unsupported .fsq1 tensor quant '{other}'"
            ))),
        }
    }

    /// Returns the wire string name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Int8 => "int8",
            Self::Int4G64 => "int4_g64",
            Self::F16 => "f16",
        }
    }
}

/// FFN architecture variant inside a `.fsq1` Tier-1 transformer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Fsq1FfnMode {
    /// Standard 2-layer GELU MLP (`fc1`, `fc2`).
    Gelu4h,
    /// Gated `SiLU` `SwiGLU` MLP (`gate_proj`, `up_proj`, `down_proj`).
    Swiglu2_67h,
}

/// Normalization flavor inside a `.fsq1` Tier-1 transformer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Fsq1NormType {
    /// Standard `LayerNorm` (`w16` + `b16`).
    LayerNorm,
    /// Root-Mean-Square Norm (`w16` only).
    RmsNorm,
}

/// Residual normalization placement.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Fsq1NormPlacement {
    /// Pre-norm (`x + sublayer(norm(x))`).
    Pre,
    /// Post-norm (`norm(x + sublayer(x))`).
    Post,
}

/// Position encoding type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Fsq1PosType {
    /// Learned positional embedding matrix (`pos_emb_f16 [maxPos, hiddenDim]`).
    Learned,
    /// Rotary positional embedding (`neox_half`).
    Rope,
}

/// Sequence pooling mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Fsq1PoolMode {
    /// Unweighted mean over all sequence positions.
    Mean,
    /// Token-0 `[CLS]` representation.
    Cls,
    /// L2-normalized gated combination of `[CLS]` and mean (`mean_gate_f16`).
    ClsMeanGated,
}

/// Output projection head architecture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Fsq1HeadType {
    /// Identity (pooled hidden state is the output).
    None,
    /// Single linear projection (`head_lin`).
    Linear,
    /// Residual bottleneck MLP (`head_lin(p) + res_fc2(gelu(res_ln(res_fc1(p))))`).
    ResidualMlp,
}

/// Tokenizer kind declared inside `.fsq1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Fsq1TokenizerKind {
    /// `ModernBERT` implicit-merge BPE (`FSBPE001`).
    Fsbpe001,
    /// BERT/BGE `WordPiece` (`FSWP0001` or embedded `wp_vocab_offsets_u32` + `wp_vocab_utf8`).
    WordPiece,
}

/// Parsed `"tokenizer"` descriptor from `.fsq1`.
#[derive(Debug, Clone, PartialEq, Eq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "mirrors frozen .fsq1 JSON tokenizer descriptor fields 1:1"
)]
pub struct Fsq1TokenizerHeader {
    /// Tokenizer family (`fsbpe001` or `wordpiece`).
    pub kind: Fsq1TokenizerKind,
    /// Vocabulary size.
    pub vocab_size: usize,
    /// Maximum sequence length.
    pub max_seq_len: usize,
    /// `[CLS]` token ID.
    pub cls_token_id: u32,
    /// `[SEP]` token ID.
    pub sep_token_id: u32,
    /// `[PAD]` token ID.
    pub pad_token_id: u32,
    /// `[UNK]` token ID.
    pub unk_token_id: u32,
    /// Whether special tokens wrap text queries.
    pub add_special_tokens: bool,
    /// Whether special tokens are stripped for static Tier-0 encoders.
    pub strip_special_for_static: bool,
    /// Optional query prefix string.
    pub query_prefix: String,
    /// BPE `addPrefixSpace` option.
    pub add_prefix_space: bool,
    /// Optional embedded `FSBPE001` section name.
    pub embedded_section: Option<String>,
    /// `WordPiece` `doLowerCase` option.
    pub do_lower_case: bool,
    /// `WordPiece` `stripAccents` option.
    pub strip_accents: bool,
    /// `WordPiece` continuing subword prefix (`"##"`).
    pub continuing_subword_prefix: String,
    /// `WordPiece` max chars per word (`100`).
    pub max_input_chars_per_word: usize,
    /// Optional embedded `WordPiece` offsets section (`wp_vocab_offsets_u32`).
    pub vocab_offsets_section: Option<String>,
    /// Optional embedded `WordPiece` UTF-8 arena section (`wp_vocab_utf8`).
    pub vocab_utf8_section: Option<String>,
}

/// Parsed `"starse"` Tier-0 descriptor from `.fsq1`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fsq1StarseHeader {
    /// Static embedding table vocabulary size.
    pub vocab_size: usize,
    /// Output vector dimension (`dim % 64 == 0`).
    pub dim: usize,
    /// Whether to scale output by `1 / sqrt(dim)`.
    pub scale_inv_sqrt_dim: bool,
    /// Section name for `uint8[vocabSize, dim / 8]` MSB-first signs.
    pub signs_section: String,
    /// Section name for `<f2[vocabSize]` norms.
    pub norms_section: String,
    /// Optional `<u4` vocabulary remap section name.
    pub vocab_remap_section: Option<String>,
}

/// Parsed `"transformer"` Tier-1 descriptor from `.fsq1`.
#[derive(Debug, Clone, PartialEq)]
pub struct Fsq1TransformerHeader {
    /// Number of encoder layers (`1..=6`).
    pub num_layers: usize,
    /// Hidden width (`hidden_dim % 64 == 0`).
    pub hidden_dim: usize,
    /// Token embedding width (`embed_dim % 64 == 0`, `<= hidden_dim`).
    pub embed_dim: usize,
    /// Embedding table row count.
    pub vocab_size: usize,
    /// Tokenizer vocabulary size (may exceed `vocab_size` when remapped).
    pub tokenizer_vocab_size: usize,
    /// Number of attention heads (`num_heads * head_dim == hidden_dim`).
    pub num_heads: usize,
    /// Per-head dimension (`head_dim % 2 == 0`).
    pub head_dim: usize,
    /// FFN variant (`gelu_4h` or `swiglu_2_67h`).
    pub ffn_mode: Fsq1FfnMode,
    /// Intermediate FFN width.
    pub ffn_dim: usize,
    /// Normalization flavor (`layernorm` or `rmsnorm`).
    pub norm_type: Fsq1NormType,
    /// Residual normalization placement (`pre` or `post`).
    pub norm_placement: Fsq1NormPlacement,
    /// Normalization epsilon.
    pub norm_eps: f32,
    /// Position encoding mode (`learned` or `rope`).
    pub pos_type: Fsq1PosType,
    /// Maximum supported position index.
    pub max_pos: usize,
    /// Optional `RoPE` base theta (e.g., `10000.0`).
    pub rope_theta: Option<f64>,
    /// Sequence pooling mode.
    pub pool_mode: Fsq1PoolMode,
    /// Output head type (`none`, `linear`, `residual_mlp`).
    pub head_type: Fsq1HeadType,
    /// Optional residual MLP hidden width.
    pub res_hidden_dim: Option<usize>,
    /// Whether `emb_proj` projects `embed_dim -> hidden_dim`.
    pub has_emb_proj: bool,
    /// Whether `vocab_remap_u32` remaps tokenizer IDs to `[0..vocab_size)`.
    pub has_vocab_remap: bool,
    /// Fallback embedding row when a remapped ID is out of range.
    pub unk_row: u32,
}

/// Parsed per-tensor descriptor in `.fsq1` `"tensors"`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fsq1TensorDesc {
    /// Quantization format (`int8`, `int4_g64`, or `f16`).
    pub quant: Fsq1Quant,
    /// Matrix shape `[rows, cols]`.
    pub rows: usize,
    /// Matrix columns.
    pub cols: usize,
    /// Whether block-64 orthonormal Walsh-Hadamard `H_64` is applied along `cols`.
    pub hadamard: bool,
    /// Section name for quantized/FP16 weight data.
    pub data_section: String,
    /// Optional section name for `<f2` scales.
    pub scales_section: Option<String>,
    /// Optional section name for `<f2[rows]` bias.
    pub bias_section: Option<String>,
}

/// Parsed top-level `.fsq1` header metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct Fsq1Header {
    /// Model kind (`tier0_starse`, `tier0_lut_max`, `tier0_hybrid`, `tier1_transformer`).
    pub model_kind: String,
    /// Declared capability tags (`starse`, `lut_max`, `tier1`).
    pub capabilities: Vec<String>,
    /// Model identifier string.
    pub model_id: String,
    /// Output embedding dimension (e.g., `256`).
    pub output_dim: usize,
    /// Whether outputs are L2-normalized (zero-norm safe).
    pub l2_normalize_output: bool,
    /// Optional tokenizer descriptor.
    pub tokenizer: Option<Fsq1TokenizerHeader>,
    /// Optional Tier-0 `StaRSE` descriptor.
    pub starse: Option<Fsq1StarseHeader>,
    /// Optional Tier-1 `transformer` descriptor.
    pub transformer: Option<Fsq1TransformerHeader>,
    /// Named 2D tensor descriptors.
    pub tensors: BTreeMap<String, Fsq1TensorDesc>,
    /// Validated 64-byte-aligned binary sections.
    pub sections: BTreeMap<String, SectionSpan>,
}

/// Zero-copy validated view over a `.fsq1` (`FSQ00001`) byte buffer.
#[derive(Debug, Clone)]
pub struct Fsq1View<'a> {
    raw: &'a [u8],
    header: Fsq1Header,
}

impl<'a> Fsq1View<'a> {
    /// Parses and validates a `.fsq1` container in-place with zero copies.
    ///
    /// # Errors
    /// Returns a `VpackError` if magic, schema, alignment, bounds, overlap, or
    /// tensor descriptor invariants fail.
    pub fn parse(bytes: &'a [u8]) -> Result<Self, VpackError> {
        let min_prefix = FSQ1_MAGIC.len() + 8;
        if bytes.len() < min_prefix || &bytes[..8] != FSQ1_MAGIC {
            return Err(VpackError::invalid_format("invalid .fsq1 magic header"));
        }
        let hdr_len = u64_to_usize(read_le_u64(bytes, 8)?)?;
        let hdr_end = checked_add_len(min_prefix, hdr_len)?;
        if hdr_len == 0 || hdr_end > bytes.len() {
            return Err(VpackError::bounds(".fsq1 header truncated"));
        }

        let jv = parse_json_bytes(&bytes[min_prefix..hdr_end])?;
        let obj = jv
            .as_object()
            .ok_or_else(|| VpackError::invalid_format(".fsq1 header must be a JSON object"))?;

        let schema_ok = match obj.get("schemaVersion") {
            Some(v) if v.as_str() == Some(FSQ1_SCHEMA_VERSION) => true,
            Some(v) if v.as_u64() == Some(1) => true,
            _ => false,
        };
        if !schema_ok {
            return Err(VpackError::invalid_format(
                "unsupported .fsq1 schemaVersion (expected '1' or 1)",
            ));
        }

        let model_kind = req_str(obj, "modelKind")?.to_string();
        let model_id = obj
            .get("modelId")
            .and_then(JsonValue::as_str)
            .unwrap_or("unknown")
            .to_string();
        let output_dim = req_usize(obj, "outputDim")?;
        if output_dim == 0 {
            return Err(VpackError::dim_mismatch(".fsq1 outputDim must be > 0"));
        }
        let l2_normalize_output = obj
            .get("l2NormalizeOutput")
            .and_then(JsonValue::as_bool)
            .unwrap_or(true);

        let cap_arr = obj
            .get("capabilities")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| VpackError::invalid_format(".fsq1 missing capabilities array"))?;
        let mut capabilities = Vec::with_capacity(cap_arr.len());
        for item in cap_arr {
            let s = item
                .as_str()
                .ok_or_else(|| VpackError::invalid_format(".fsq1 capability must be string"))?;
            capabilities.push(s.to_string());
        }
        if capabilities.is_empty() {
            return Err(VpackError::invalid_format(
                ".fsq1 capabilities must be non-empty",
            ));
        }

        // Validate sections first.
        let sections = parse_sections_json(obj, hdr_end, bytes.len(), |_| false)?;

        // Parse optional tokenizer descriptor.
        let tokenizer = match obj.get("tokenizer") {
            None | Some(JsonValue::Null) => None,
            Some(v) => Some(parse_tokenizer_header(v)?),
        };

        // Parse optional starse descriptor (only compiled when opt-in `starse` feature is active).
        #[cfg(feature = "starse")]
        let starse = match obj.get("starse") {
            None | Some(JsonValue::Null) => None,
            Some(v) => Some(parse_starse_header(v, &sections)?),
        };
        #[cfg(not(feature = "starse"))]
        let starse = None;

        // Parse optional transformer descriptor.
        let transformer = match obj.get("transformer") {
            None | Some(JsonValue::Null) => None,
            Some(v) => Some(parse_transformer_header(v)?),
        };

        // Parse optional tensors map and validate section byte counts!
        let mut tensors = BTreeMap::new();
        if let Some(t_val) = obj.get("tensors")
            && !matches!(t_val, JsonValue::Null)
        {
            let t_obj = t_val
                .as_object()
                .ok_or_else(|| VpackError::invalid_format(".fsq1 tensors must be an object"))?;
            for (name, desc_val) in t_obj {
                let desc = parse_tensor_desc(name, desc_val, &sections)?;
                tensors.insert(name.clone(), desc);
            }
        }

        Ok(Self {
            raw: bytes,
            header: Fsq1Header {
                model_kind,
                capabilities,
                model_id,
                output_dim,
                l2_normalize_output,
                tokenizer,
                starse,
                transformer,
                tensors,
                sections,
            },
        })
    }

    /// Returns parsed `.fsq1` header metadata.
    #[must_use]
    pub const fn header(&self) -> &Fsq1Header {
        &self.header
    }

    /// Returns raw bytes of named section `name`.
    ///
    /// # Errors
    /// Returns an invalid-format `VpackError` if `name` is absent.
    pub fn section_bytes(&self, name: &str) -> Result<&'a [u8], VpackError> {
        let sp =
            self.header.sections.get(name).ok_or_else(|| {
                VpackError::invalid_format(format!(".fsq1 missing section '{name}'"))
            })?;
        Ok(&self.raw[sp.offset..sp.offset + sp.nbytes])
    }

    /// Returns a zero-copy little-endian `u16` (`<f2` bit pattern) slice for section `name`.
    ///
    /// # Errors
    /// Returns a `VpackError` if missing, unaligned, or element count disagrees with `expected_len`.
    pub fn section_f16_bits(
        &self,
        name: &str,
        expected_len: usize,
    ) -> Result<&'a [u16], VpackError> {
        let sp = self.header.sections.get(name).ok_or_else(|| {
            VpackError::invalid_format(format!(".fsq1 missing f16 section '{name}'"))
        })?;
        let exp_bytes = checked_mul_len(expected_len, 2)?;
        if sp.nbytes != exp_bytes {
            return Err(VpackError::bounds(format!(
                ".fsq1 f16 section '{name}' len {} != expected {exp_bytes}",
                sp.nbytes,
            )));
        }
        cast_aligned_slice::<u16>(self.raw, sp.offset, expected_len, ALIGN_64, name)
    }

    /// Returns a zero-copy little-endian `u32` slice for section `name`.
    ///
    /// # Errors
    /// Returns a `VpackError` if missing, unaligned, or element count disagrees with `expected_len`.
    pub fn section_u32(&self, name: &str, expected_len: usize) -> Result<&'a [u32], VpackError> {
        let sp = self.header.sections.get(name).ok_or_else(|| {
            VpackError::invalid_format(format!(".fsq1 missing u32 section '{name}'"))
        })?;
        let exp_bytes = checked_mul_len(expected_len, 4)?;
        if sp.nbytes != exp_bytes {
            return Err(VpackError::bounds(format!(
                ".fsq1 u32 section '{name}' len {} != expected {exp_bytes}",
                sp.nbytes,
            )));
        }
        cast_aligned_slice::<u32>(self.raw, sp.offset, expected_len, ALIGN_64, name)
    }

    /// Returns `true` if section `name` is declared in this `.fsq1` container.
    #[must_use]
    pub fn has_section(&self, name: &str) -> bool {
        self.header.sections.contains_key(name)
    }
}

fn parse_tokenizer_header(val: &JsonValue) -> Result<Fsq1TokenizerHeader, VpackError> {
    let obj = val
        .as_object()
        .ok_or_else(|| VpackError::invalid_format(".fsq1 tokenizer must be an object"))?;
    let kind_str = req_str(obj, "kind")?;
    let kind = match kind_str {
        "fsbpe001" => Fsq1TokenizerKind::Fsbpe001,
        "wordpiece" => Fsq1TokenizerKind::WordPiece,
        other => {
            return Err(VpackError::invalid_format(format!(
                "unsupported .fsq1 tokenizer kind '{other}'"
            )));
        }
    };
    let vocab_size = req_usize(obj, "vocabSize")?;
    let max_seq_len = obj
        .get("maxSeqLen")
        .and_then(JsonValue::as_usize)
        .unwrap_or(128);
    let cls_token_id = opt_u32(obj, "clsTokenId").unwrap_or(101);
    let sep_token_id = opt_u32(obj, "sepTokenId").unwrap_or(102);
    let pad_token_id = opt_u32(obj, "padTokenId").unwrap_or(0);
    let unk_token_id = opt_u32(obj, "unkTokenId").unwrap_or(100);
    let add_special_tokens = obj
        .get("addSpecialTokens")
        .and_then(JsonValue::as_bool)
        .unwrap_or(true);
    let strip_special_for_static = obj
        .get("stripSpecialForStatic")
        .and_then(JsonValue::as_bool)
        .unwrap_or(true);
    let query_prefix = obj
        .get("queryPrefix")
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .to_string();
    let add_prefix_space = obj
        .get("addPrefixSpace")
        .and_then(JsonValue::as_bool)
        .unwrap_or(true);
    let embedded_section = obj
        .get("embeddedSection")
        .and_then(JsonValue::as_str)
        .map(ToString::to_string);
    let do_lower_case = obj
        .get("doLowerCase")
        .and_then(JsonValue::as_bool)
        .unwrap_or(true);
    let strip_accents = obj
        .get("stripAccents")
        .and_then(JsonValue::as_bool)
        .unwrap_or(do_lower_case);
    let continuing_subword_prefix = obj
        .get("continuingSubwordPrefix")
        .and_then(JsonValue::as_str)
        .unwrap_or("##")
        .to_string();
    let max_input_chars_per_word = obj
        .get("maxInputCharsPerWord")
        .and_then(JsonValue::as_usize)
        .unwrap_or(100);
    let vocab_offsets_section = obj
        .get("vocabOffsetsSection")
        .and_then(JsonValue::as_str)
        .map(ToString::to_string);
    let vocab_utf8_section = obj
        .get("vocabUtf8Section")
        .and_then(JsonValue::as_str)
        .map(ToString::to_string);

    Ok(Fsq1TokenizerHeader {
        kind,
        vocab_size,
        max_seq_len,
        cls_token_id,
        sep_token_id,
        pad_token_id,
        unk_token_id,
        add_special_tokens,
        strip_special_for_static,
        query_prefix,
        add_prefix_space,
        embedded_section,
        do_lower_case,
        strip_accents,
        continuing_subword_prefix,
        max_input_chars_per_word,
        vocab_offsets_section,
        vocab_utf8_section,
    })
}

#[cfg(feature = "starse")]
fn parse_starse_header(
    val: &JsonValue,
    sections: &BTreeMap<String, SectionSpan>,
) -> Result<Fsq1StarseHeader, VpackError> {
    let obj = val
        .as_object()
        .ok_or_else(|| VpackError::invalid_format(".fsq1 starse must be an object"))?;
    let vocab_size = req_usize(obj, "vocabSize")?;
    if vocab_size == 0 {
        return Err(VpackError::dim_mismatch(".fsq1 starse vocabSize == 0"));
    }
    let dim = req_usize(obj, "dim")?;
    if dim == 0 || dim % 64 != 0 {
        return Err(VpackError::dim_mismatch(format!(
            ".fsq1 starse dim must be positive multiple of 64, got {dim}"
        )));
    }
    let bit_order = obj
        .get("bitOrder")
        .and_then(JsonValue::as_str)
        .unwrap_or("msb_first");
    if bit_order != "msb_first" {
        return Err(VpackError::invalid_format(format!(
            "unsupported .fsq1 starse bitOrder '{bit_order}' (expected 'msb_first')"
        )));
    }
    let scale_inv_sqrt_dim = obj
        .get("scaleInvSqrtDim")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);
    let signs_section = req_str(obj, "signsSection")?.to_string();
    let norms_section = req_str(obj, "normsSection")?.to_string();
    let vocab_remap_section = obj
        .get("vocabRemapSection")
        .and_then(JsonValue::as_str)
        .map(ToString::to_string);

    let s_sp = sections.get(&signs_section).ok_or_else(|| {
        VpackError::invalid_format(format!(".fsq1 missing starse signs '{signs_section}'"))
    })?;
    let n_sp = sections.get(&norms_section).ok_or_else(|| {
        VpackError::invalid_format(format!(".fsq1 missing starse norms '{norms_section}'"))
    })?;
    if s_sp.nbytes != checked_mul_len(vocab_size, dim / 8)?
        || n_sp.nbytes != checked_mul_len(vocab_size, 2)?
    {
        return Err(VpackError::bounds(".fsq1 starse section sizes mismatch"));
    }

    Ok(Fsq1StarseHeader {
        vocab_size,
        dim,
        scale_inv_sqrt_dim,
        signs_section,
        norms_section,
        vocab_remap_section,
    })
}

#[expect(
    clippy::too_many_lines,
    reason = "single-pass validator for all frozen .fsq1 transformer header keys"
)]
fn parse_transformer_header(val: &JsonValue) -> Result<Fsq1TransformerHeader, VpackError> {
    let obj = val
        .as_object()
        .ok_or_else(|| VpackError::invalid_format(".fsq1 transformer must be an object"))?;
    let num_layers = req_usize(obj, "numLayers")?;
    if !(1..=6).contains(&num_layers) {
        return Err(VpackError::invalid_format(format!(
            ".fsq1 numLayers={num_layers} outside supported 1..=6"
        )));
    }
    let hidden_dim = req_usize(obj, "hiddenDim")?;
    let embed_dim = req_usize(obj, "embedDim")?;
    if hidden_dim == 0 || hidden_dim % 64 != 0 || embed_dim == 0 || embed_dim % 64 != 0 {
        return Err(VpackError::dim_mismatch(format!(
            ".fsq1 hiddenDim={hidden_dim} and embedDim={embed_dim} must be positive multiples of 64"
        )));
    }
    let vocab_size = req_usize(obj, "vocabSize")?;
    if vocab_size == 0 {
        return Err(VpackError::dim_mismatch(".fsq1 vocabSize must be >= 1"));
    }
    let tokenizer_vocab_size = obj
        .get("tokenizerVocabSize")
        .and_then(JsonValue::as_usize)
        .unwrap_or(vocab_size);
    let num_heads = req_usize(obj, "numHeads")?;
    let head_dim = req_usize(obj, "headDim")?;
    if num_heads == 0
        || head_dim == 0
        || head_dim % 2 != 0
        || num_heads.checked_mul(head_dim) != Some(hidden_dim)
    {
        return Err(VpackError::dim_mismatch(format!(
            ".fsq1 invalid head layout: numHeads={num_heads}, headDim={head_dim}, hiddenDim={hidden_dim}"
        )));
    }
    let ffn_mode = match req_str(obj, "ffnMode")? {
        "gelu_4h" => Fsq1FfnMode::Gelu4h,
        "swiglu_2_67h" => Fsq1FfnMode::Swiglu2_67h,
        other => {
            return Err(VpackError::invalid_format(format!(
                "unsupported .fsq1 ffnMode '{other}'"
            )));
        }
    };
    let ffn_dim = req_usize(obj, "ffnDim")?;
    if ffn_dim == 0 || ffn_dim % 64 != 0 {
        return Err(VpackError::dim_mismatch(format!(
            ".fsq1 ffnDim={ffn_dim} must be positive multiple of 64"
        )));
    }
    let norm_type = match req_str(obj, "normType")? {
        "layernorm" => Fsq1NormType::LayerNorm,
        "rmsnorm" => Fsq1NormType::RmsNorm,
        other => {
            return Err(VpackError::invalid_format(format!(
                "unsupported .fsq1 normType '{other}'"
            )));
        }
    };
    let norm_placement = match req_str(obj, "normPlacement")? {
        "pre" => Fsq1NormPlacement::Pre,
        "post" => Fsq1NormPlacement::Post,
        other => {
            return Err(VpackError::invalid_format(format!(
                "unsupported .fsq1 normPlacement '{other}'"
            )));
        }
    };
    #[expect(
        clippy::cast_possible_truncation,
        reason = "normEps rounds from f64 JSON number to f32 and is validated finite > 0 after cast"
    )]
    let norm_eps = obj
        .get("normEps")
        .and_then(JsonValue::as_f64)
        .map(|v| v as f32)
        .filter(|v| v.is_finite() && *v > 0.0_f32)
        .ok_or_else(|| VpackError::invalid_format(".fsq1 invalid normEps"))?;

    let pos_type = match req_str(obj, "posType")? {
        "learned" => Fsq1PosType::Learned,
        "rope" => Fsq1PosType::Rope,
        other => {
            return Err(VpackError::invalid_format(format!(
                "unsupported .fsq1 posType '{other}'"
            )));
        }
    };
    let max_pos = req_usize(obj, "maxPos")?;
    if !(1..=8192).contains(&max_pos) {
        return Err(VpackError::invalid_format(
            ".fsq1 maxPos must be in 1..=8192",
        ));
    }
    let rope_theta = obj.get("ropeTheta").and_then(JsonValue::as_f64);
    if pos_type == Fsq1PosType::Rope && rope_theta.is_none_or(|t| !t.is_finite() || t <= 0.0) {
        return Err(VpackError::invalid_format(
            ".fsq1 posType='rope' requires positive finite ropeTheta",
        ));
    }

    let pool_mode = match req_str(obj, "poolMode")? {
        "mean" => Fsq1PoolMode::Mean,
        "cls" => Fsq1PoolMode::Cls,
        "cls_mean_gated" => Fsq1PoolMode::ClsMeanGated,
        other => {
            return Err(VpackError::invalid_format(format!(
                "unsupported .fsq1 poolMode '{other}'"
            )));
        }
    };
    let head_type = match req_str(obj, "headType")? {
        "none" => Fsq1HeadType::None,
        "linear" => Fsq1HeadType::Linear,
        "residual_mlp" => Fsq1HeadType::ResidualMlp,
        other => {
            return Err(VpackError::invalid_format(format!(
                "unsupported .fsq1 headType '{other}'"
            )));
        }
    };
    let res_hidden_dim = obj.get("resHiddenDim").and_then(JsonValue::as_usize);
    let has_emb_proj = obj
        .get("hasEmbProj")
        .and_then(JsonValue::as_bool)
        .unwrap_or(embed_dim != hidden_dim);
    let has_vocab_remap = obj
        .get("hasVocabRemap")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);
    let unk_row = opt_u32(obj, "unkRow").unwrap_or(0);

    Ok(Fsq1TransformerHeader {
        num_layers,
        hidden_dim,
        embed_dim,
        vocab_size,
        tokenizer_vocab_size,
        num_heads,
        head_dim,
        ffn_mode,
        ffn_dim,
        norm_type,
        norm_placement,
        norm_eps,
        pos_type,
        max_pos,
        rope_theta,
        pool_mode,
        head_type,
        res_hidden_dim,
        has_emb_proj,
        has_vocab_remap,
        unk_row,
    })
}

#[expect(
    clippy::too_many_lines,
    reason = "single-pass validator for int8, int4_g64, and f16 tensor descriptors"
)]
fn parse_tensor_desc(
    name: &str,
    val: &JsonValue,
    sections: &BTreeMap<String, SectionSpan>,
) -> Result<Fsq1TensorDesc, VpackError> {
    let obj = val.as_object().ok_or_else(|| {
        VpackError::invalid_format(format!(".fsq1 tensor '{name}' must be an object"))
    })?;
    let quant = Fsq1Quant::from_str_name(req_str(obj, "quant")?)?;
    let shape = obj
        .get("shape")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| {
            VpackError::invalid_format(format!(".fsq1 tensor '{name}' missing shape"))
        })?;
    if shape.len() != 2 {
        return Err(VpackError::invalid_format(format!(
            ".fsq1 tensor '{name}' shape must have rank 2"
        )));
    }
    let rows = shape[0]
        .as_usize()
        .ok_or_else(|| VpackError::invalid_format(format!(".fsq1 tensor '{name}' invalid rows")))?;
    let cols = shape[1]
        .as_usize()
        .ok_or_else(|| VpackError::invalid_format(format!(".fsq1 tensor '{name}' invalid cols")))?;
    if rows == 0 || cols == 0 {
        return Err(VpackError::dim_mismatch(format!(
            ".fsq1 tensor '{name}' requires rows > 0 and cols > 0"
        )));
    }
    let hadamard = obj
        .get("hadamard")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);
    let data_section = req_str(obj, "data")?.to_string();
    let scales_section = obj
        .get("scales")
        .and_then(JsonValue::as_str)
        .map(ToString::to_string);
    let bias_section = obj
        .get("bias")
        .and_then(JsonValue::as_str)
        .map(ToString::to_string);

    let data_sp = sections.get(&data_section).ok_or_else(|| {
        VpackError::invalid_format(format!(
            ".fsq1 tensor '{name}' missing data section '{data_section}'"
        ))
    })?;
    match quant {
        Fsq1Quant::Int8 => {
            if data_sp.nbytes != checked_mul_len(rows, cols)? {
                return Err(VpackError::bounds(format!(
                    ".fsq1 int8 tensor '{name}' data size mismatch"
                )));
            }
            let sc_name = scales_section.as_deref().ok_or_else(|| {
                VpackError::invalid_format(format!(".fsq1 int8 tensor '{name}' missing scales"))
            })?;
            let sc_sp = sections.get(sc_name).ok_or_else(|| {
                VpackError::invalid_format(format!(".fsq1 missing scale section '{sc_name}'"))
            })?;
            if sc_sp.nbytes != checked_mul_len(rows, 2)? {
                return Err(VpackError::bounds(format!(
                    ".fsq1 int8 tensor '{name}' scales size mismatch"
                )));
            }
        }
        Fsq1Quant::Int4G64 => {
            if cols % 64 != 0 {
                return Err(VpackError::dim_mismatch(format!(
                    ".fsq1 int4_g64 tensor '{name}' cols={cols} not divisible by 64"
                )));
            }
            if data_sp.nbytes != checked_mul_len(rows, cols / 2)? {
                return Err(VpackError::bounds(format!(
                    ".fsq1 int4_g64 tensor '{name}' data size mismatch"
                )));
            }
            let sc_name = scales_section.as_deref().ok_or_else(|| {
                VpackError::invalid_format(format!(".fsq1 int4_g64 tensor '{name}' missing scales"))
            })?;
            let sc_sp = sections.get(sc_name).ok_or_else(|| {
                VpackError::invalid_format(format!(".fsq1 missing scale section '{sc_name}'"))
            })?;
            let sc_elems = checked_mul_len(rows, cols / 64)?;
            if sc_sp.nbytes != checked_mul_len(sc_elems, 2)? {
                return Err(VpackError::bounds(format!(
                    ".fsq1 int4_g64 tensor '{name}' scales size mismatch"
                )));
            }
        }
        Fsq1Quant::F16 => {
            let elems = checked_mul_len(rows, cols)?;
            if data_sp.nbytes != checked_mul_len(elems, 2)? {
                return Err(VpackError::bounds(format!(
                    ".fsq1 f16 tensor '{name}' data size mismatch"
                )));
            }
        }
    }

    if let Some(ref b_name) = bias_section {
        let b_sp = sections.get(b_name).ok_or_else(|| {
            VpackError::invalid_format(format!(".fsq1 missing bias section '{b_name}'"))
        })?;
        if b_sp.nbytes != checked_mul_len(rows, 2)? {
            return Err(VpackError::bounds(format!(
                ".fsq1 tensor '{name}' bias size mismatch"
            )));
        }
    }

    Ok(Fsq1TensorDesc {
        quant,
        rows,
        cols,
        hadamard,
        data_section,
        scales_section,
        bias_section,
    })
}

fn req_str<'a>(obj: &'a BTreeMap<String, JsonValue>, key: &str) -> Result<&'a str, VpackError> {
    obj.get(key)
        .and_then(JsonValue::as_str)
        .ok_or_else(|| VpackError::invalid_format(format!(".fsq1 missing/invalid string '{key}'")))
}

fn req_usize(obj: &BTreeMap<String, JsonValue>, key: &str) -> Result<usize, VpackError> {
    obj.get(key)
        .and_then(JsonValue::as_usize)
        .ok_or_else(|| VpackError::invalid_format(format!(".fsq1 missing/invalid usize '{key}'")))
}

fn opt_u32(obj: &BTreeMap<String, JsonValue>, key: &str) -> Option<u32> {
    obj.get(key)
        .and_then(JsonValue::as_u64)
        .and_then(|v| u32::try_from(v).ok())
}
