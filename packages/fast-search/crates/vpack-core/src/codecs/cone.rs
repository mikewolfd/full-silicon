//! Zero-byte query-time orthogonal cone projection (`alpha*(q)`) and query preparation.
//!
//! Matches `fast_search.codecs.common.compute_query_cone_proj_cpu`,
//! `apply_query_cone_scale_cpu`, and `_prepare_osq_queries_cpu` bit-for-bit across
//! standard centering, fused `PCA-Rot`, and `RotMode in {0, 1, 2, 4}`.

// Rust guideline compliant 2026-02-21

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use crate::error::VpackError;
use crate::fp16::f16_bits_to_f32;
use crate::fwht::{
    RotMode, fwht128x2_with_signs, rotate_h12_paley_fwht_with_signs, rotate_q3_fwht_with_signs,
};
use crate::math::sqrt_f32;

/// Minimum `||mu||^2` required before cone projection activates (`fs-1e93`).
pub const QUERY_CONE_PROJ_MU_N2_MIN: f64 = 1e-4;
/// Deadband around `alpha = 1.0` where stock centering is kept untouched.
pub const QUERY_CONE_PROJ_DEADBAND: f64 = 0.05;
/// Lower clamp on `alpha*(q)`.
pub const QUERY_CONE_PROJ_ALPHA_MIN: f64 = 0.15;
/// Upper clamp on `alpha*(q)`.
pub const QUERY_CONE_PROJ_ALPHA_MAX: f64 = 2.0;
/// Sentinel threshold below which masked `-1e30` scores are never rescaled.
pub const CONE_SENTINEL_GUARD_F32: f32 = -1e29_f32;

/// Controls whether zero-byte query-time orthogonal cone projection is active.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum QueryConeProjMode {
    /// Automatically activates when `||mu||^2 > 1e-4` and `|alpha - 1.0| > 0.05`.
    #[default]
    Auto,
    /// Disables cone projection (stock unit-query centering).
    Off,
}

/// Prepared single query ready for Stage-1 compressed scoring and optional Stage-2 rerank.
#[derive(Debug, Clone)]
pub struct PreparedQuery {
    /// L2-normalized query in input space (`[input_dim]`; `NaN` if input was non-finite).
    pub q_norm: Vec<f32>,
    /// Centered, optionally PCA-projected and rotated query (`[dim]`).
    pub q_rot: Vec<f32>,
    /// Constant inner-product offset added to Stage-1 score before `a_safe` rescaling.
    pub q_const: f32,
    /// Centered Euclidean norm `||q_c||_2` (used by `gw1b_fwht` `1bQ`).
    pub q_c_norm: f32,
    /// Cone rescaling factor (`1.0` when inactive, else `clip(alpha_raw, 0.15, 2.0)`).
    pub a_safe: f32,
    /// Whether cone projection activated on this query.
    pub cone_active: bool,
    /// Whether the query contained any non-finite (`NaN`/`Inf`) entry.
    pub is_bad: bool,
}

/// Precomputed rotation sign tables cached once per index.
#[derive(Debug, Clone)]
pub enum CachedRotSigns {
    /// `rotMode = 0`: `(r1, r2)` Rademacher signs.
    Fwht128x2 {
        /// First-pass diagonal signs.
        r1: Vec<f32>,
        /// Second-pass diagonal signs.
        r2: Vec<f32>,
    },
    /// `rotMode = 1` (`Q_3`) or `rotMode = 2` (`Paley H_12`): single `SGHAQuant` sign vector.
    Sgha(Vec<f32>),
    /// `rotMode = 4`: rotation folded offline into `pca_proj_f16`.
    FusedPcaRot,
}

impl CachedRotSigns {
    /// Generates deterministic sign vectors for `(rot_mode, dim, seed)`.
    ///
    /// # Errors
    /// Returns a `VpackError` if `rot_mode` is reserved or `dim` violates rotation rules.
    pub fn build(rot_mode: RotMode, dim: usize, seed: u64) -> Result<Self, VpackError> {
        match rot_mode {
            RotMode::Fwht128x2 => {
                let (r1, r2) = crate::fwht::make_fwht_signs(dim, seed)?;
                Ok(Self::Fwht128x2 { r1, r2 })
            }
            RotMode::Q3Fwht | RotMode::H12PaleyFwht => {
                let s = crate::fwht::make_rotation_signs(dim, seed)?;
                Ok(Self::Sgha(s))
            }
            RotMode::FusedPcaRot => Ok(Self::FusedPcaRot),
            RotMode::ReservedRht128OnePass => Err(VpackError::unsupported(
                "rotMode=3 (rht128_1pass) is permanently reserved",
            )),
        }
    }
}

/// L2-normalizes `raw` in `f32`, preserving zero vectors (`||v|| <= 1e-12 -> 0.0`).
///
/// Returns `(q_norm, is_bad)`. When any entry of `raw` is non-finite, sets `is_bad = true`
/// and fills `q_norm` with `f32::NAN`.
#[must_use]
pub fn l2_normalize_single(raw: &[f32]) -> (Vec<f32>, bool) {
    let mut is_bad = false;
    let mut sq = 0.0_f32;
    for &v in raw {
        if !v.is_finite() {
            is_bad = true;
            break;
        }
        sq += v * v;
    }
    if is_bad {
        return (vec![f32::NAN; raw.len()], true);
    }
    let norm = sqrt_f32(sq);
    let mut out = vec![0.0_f32; raw.len()];
    if norm > 1e-12_f32 {
        let inv = 1.0_f32 / norm;
        for (dst, &v) in out.iter_mut().zip(raw.iter()) {
            *dst = v * inv;
        }
    }
    (out, false)
}

/// Computes `||mu||^2` in `f64` for cone-projection gating.
#[must_use]
pub fn compute_mu_n2(mu: &[f32]) -> f64 {
    let mut acc = 0.0_f64;
    for &v in mu {
        let vd = f64::from(v);
        acc += vd * vd;
    }
    acc
}

// Contiguous float32 reduction in eight lanes with pairwise merging, as in
// NumPy. A different sum or multiplying by the reciprocal can move an FP16 tie.
fn pairwise_sq(x: &[f32]) -> f32 {
    if x.len() > 128 {
        let mid = (x.len() / 2) & !7;
        return pairwise_sq(&x[..mid]) + pairwise_sq(&x[mid..]);
    }
    let mut sums = [0.0f32; 8];
    let mut blocks = x.chunks_exact(8);
    for block in &mut blocks {
        for (s, v) in sums.iter_mut().zip(block) {
            *s += v * v;
        }
    }
    let low = (sums[0] + sums[1]) + (sums[2] + sums[3]);
    let high = (sums[4] + sums[5]) + (sums[6] + sums[7]);
    let sum = low + high;
    blocks.remainder().iter().fold(sum, |s, v| s + v * v)
}

pub(super) fn normalize_numpy(x: &[f32]) -> (Vec<f32>, bool) {
    if x.iter().any(|v| !v.is_finite()) {
        return (vec![f32::NAN; x.len()], true);
    }
    // Finite inputs can overflow the squared norm. Division by infinity yields zero.
    let norm = sqrt_f32(pairwise_sq(x));
    if norm <= 1e-12 || norm.is_infinite() {
        return (vec![0.0; x.len()], false);
    }
    (x.iter().map(|v| v / norm).collect(), false)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum QueryMath {
    Default,
    PythonPq,
    PythonPqSparse,
}

/// Prepares a single raw query vector for `.vpack v3` Stage-1 scoring and Stage-2 rerank.
///
/// Mirrors `fast_search.codecs.osq._prepare_osq_queries_cpu` and `vpack.js::prepareQuery`:
/// L2-normalizes, applies optional `alpha*(q)` cone projection against `center_mu`,
/// optionally applies `pca_proj_f16` (`[input_dim, dim]`), and runs `rot_mode` rotation.
///
/// # Errors
/// Returns a dimension-mismatch or format `VpackError` if `query.len() != input_dim`.
#[expect(
    clippy::too_many_arguments,
    reason = "preserve the public query preparation API"
)]
pub fn prepare_v3_query(
    query: &[f32],
    mu_f32: &[f32],
    rot_mode: RotMode,
    signs: &CachedRotSigns,
    pca_mean_f32: Option<&[f32]>,
    pca_proj_f16_bits: Option<&[u16]>,
    cone_mode: QueryConeProjMode,
    mu_n2: f64,
) -> Result<PreparedQuery, VpackError> {
    prepare_v3_query_impl(
        query,
        mu_f32,
        rot_mode,
        signs,
        pca_mean_f32,
        pca_proj_f16_bits,
        cone_mode,
        mu_n2,
        QueryMath::Default,
    )
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "single query-prep entrypoint mirrors all frozen vpack v3 transform parameters"
)]
#[expect(
    clippy::cast_possible_truncation,
    reason = "cone parameters and q_const are intentionally rounded from f64 to f32 matching Python"
)]
pub(super) fn prepare_v3_query_impl(
    query: &[f32],
    mu_f32: &[f32],
    rot_mode: RotMode,
    signs: &CachedRotSigns,
    pca_mean_f32: Option<&[f32]>,
    pca_proj_f16_bits: Option<&[u16]>,
    cone_mode: QueryConeProjMode,
    mu_n2: f64,
    math: QueryMath,
) -> Result<PreparedQuery, VpackError> {
    let dim = mu_f32.len();
    let has_pca = pca_mean_f32.is_some() && pca_proj_f16_bits.is_some();
    let input_dim = pca_mean_f32.map_or(dim, <[f32]>::len);
    if query.len() != input_dim {
        return Err(VpackError::dim_mismatch(format!(
            "query length {} != expected input_dim {}",
            query.len(),
            input_dim
        )));
    }

    let (q_norm, is_bad) = if math == QueryMath::Default {
        l2_normalize_single(query)
    } else {
        normalize_numpy(query)
    };
    if is_bad {
        return Ok(PreparedQuery {
            q_norm,
            q_rot: vec![f32::NAN; dim],
            q_const: f32::NAN,
            q_c_norm: f32::NAN,
            a_safe: 1.0,
            cone_active: false,
            is_bad: true,
        });
    }

    let center_mu = pca_mean_f32.unwrap_or(mu_f32);
    let mut q_raw_sq = 0.0_f32;
    let mut q_dot_mu = 0.0_f64;
    for (&qn, &m) in q_norm.iter().zip(center_mu.iter()) {
        q_raw_sq += qn * qn;
        q_dot_mu += f64::from(qn) * f64::from(m);
    }

    let mut a_safe = 1.0_f32;
    let mut cone_active = false;
    let mut q_const_override: Option<f32> = None;

    if cone_mode == QueryConeProjMode::Auto
        && mu_n2.is_finite()
        && mu_n2 > QUERY_CONE_PROJ_MU_N2_MIN
        && q_raw_sq >= 1e-12_f32
    {
        let a_raw = q_dot_mu / mu_n2;
        if (a_raw - 1.0).abs() > QUERY_CONE_PROJ_DEADBAND {
            let a_clamped = a_raw.clamp(QUERY_CONE_PROJ_ALPHA_MIN, QUERY_CONE_PROJ_ALPHA_MAX);
            a_safe = a_clamped as f32;
            cone_active = true;
            let qc_val = q_dot_mu / f64::from(a_safe) + 0.5 * (1.0 - mu_n2);
            q_const_override = Some(qc_val as f32);
        }
    }

    let inv_a = if cone_active {
        1.0_f32 / a_safe
    } else {
        1.0_f32
    };
    let mut q_c = vec![0.0_f32; input_dim];
    let mut q_c_sq = 0.0_f32;
    for i in 0..input_dim {
        let qs = if cone_active {
            q_norm[i] * inv_a
        } else {
            q_norm[i]
        };
        let c = qs - center_mu[i];
        q_c[i] = c;
        q_c_sq += c * c;
    }

    let q_const = if let Some(ovr) = q_const_override {
        ovr
    } else {
        let offset = if q_raw_sq < 1e-12_f32 {
            0.5_f32
        } else {
            1.0_f32
        };
        offset - 0.5_f32 * q_c_sq
    };
    let q_c_norm = sqrt_f32(q_c_sq);

    let pre_rot = if has_pca {
        let proj = pca_proj_f16_bits.ok_or_else(|| {
            VpackError::invalid_format("pca_proj_f16 missing when pca_mean_f32 is present")
        })?;
        // q_c [input_dim] @ W [input_dim, dim]
        let mut out_proj = vec![0.0_f32; dim];
        for (r, &qv) in q_c.iter().enumerate() {
            if qv == 0.0 {
                continue;
            }
            let row_off = r * dim;
            for c in 0..dim {
                out_proj[c] += qv * f16_bits_to_f32(proj[row_off + c]);
            }
        }
        out_proj
    } else {
        q_c
    };

    let mut q_rot = vec![0.0_f32; dim];
    match (rot_mode, signs) {
        (RotMode::Fwht128x2, CachedRotSigns::Fwht128x2 { r1, r2 }) => {
            if math == QueryMath::PythonPqSparse {
                crate::fwht::fwht128x2_impl(
                    &pre_rot,
                    dim,
                    r1,
                    r2,
                    &mut q_rot,
                    crate::fwht::h128_row_order,
                )?;
            } else {
                fwht128x2_with_signs(&pre_rot, dim, r1, r2, &mut q_rot)?;
            }
        }
        (RotMode::Q3Fwht, CachedRotSigns::Sgha(s)) => {
            rotate_q3_fwht_with_signs(&pre_rot, dim, s, &mut q_rot)?;
        }
        (RotMode::H12PaleyFwht, CachedRotSigns::Sgha(s)) => {
            rotate_h12_paley_fwht_with_signs(&pre_rot, dim, s, &mut q_rot)?;
        }
        (RotMode::FusedPcaRot, CachedRotSigns::FusedPcaRot) => {
            q_rot.copy_from_slice(&pre_rot);
        }
        _ => {
            return Err(VpackError::invalid_argument(
                "CachedRotSigns variant does not match rot_mode",
            ));
        }
    }

    Ok(PreparedQuery {
        q_norm,
        q_rot,
        q_const,
        q_c_norm,
        a_safe,
        cone_active,
        is_bad: false,
    })
}

/// Applies `a_safe` rescaling to Stage-1 scores, preserving `-1e30` sentinels, `0.0`, and `NaN`.
#[inline]
pub fn apply_cone_scale_in_place(scores: &mut [f32], a_safe: f32, active: bool) {
    if !active {
        return;
    }
    for s in scores.iter_mut() {
        if *s > CONE_SENTINEL_GUARD_F32 {
            *s *= a_safe;
        }
    }
}

/// Scales a single Stage-1 score by `a_safe` while preserving `-1e30` sentinels and `NaN`.
#[must_use]
#[inline]
pub fn scale_cone_score(score: f32, a_safe: f32, active: bool) -> f32 {
    if !active || score <= CONE_SENTINEL_GUARD_F32 {
        score
    } else {
        score * a_safe
    }
}
