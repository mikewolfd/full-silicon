//! Score-aware Theoretical-Min-Max Convex Combination (`TMM+CC`) hybrid rank fusion.
//!
//! Matches `fast_search.hybrid.tmm_cc_fuse` bit-for-bit on 2-leg dense + sparse
//! rankings (`theoretical_mins = (None, Some(0.0))`, ignoring negative sentinel
//! IDs, deduplicating per leg by max score, and breaking ties by `(-score, id)`).

// Rust guideline compliant 2026-02-21

use alloc::collections::BTreeMap;
use alloc::vec::Vec;

use crate::topk::{UNFILLED_SENTINEL_ID, UNFILLED_SENTINEL_SCORE, is_better_hit};

/// Default numerical floor tolerance matching `fast_search.hybrid.tmm_cc_fuse(eps=1e-12)`.
pub const TMM_CC_EPS: f64 = 1e-12;

/// Fuses dense and sparse scored rankings using Theoretical-Min-Max Convex Combination (`TMM+CC`).
///
/// - `sparse_weight` is clamped to `[0.0, 1.0]`, giving dense weight `1.0 - sparse_weight`.
/// - Dense uses empirical min-max normalization (`tmin = None`).
/// - Sparse uses theoretical floor `0.0` (`m_s = min(0.0, min_s)`).
/// - Negative IDs (`< 0`) and non-finite scores are skipped; duplicates within one leg retain max score.
/// - Writes up to `top_k` sorted hits into `out_ids` / `out_scores` (unfilled slots set to `(-1, -1e30)`).
/// - Returns the number of valid fused hits written (`<= top_k`).
#[expect(
    clippy::too_many_arguments,
    reason = "matches frozen §4.3 fuseTmmCc WASM/JS typed-array ABI"
)]
#[expect(
    clippy::cast_possible_truncation,
    reason = "final fused scores are rounded from f64 to f32 matching WASM Float32Array output"
)]
pub fn fuse_tmm_cc(
    dense_ids: &[i32],
    dense_scores: &[f32],
    sparse_ids: &[i32],
    sparse_scores: &[f32],
    sparse_weight: f32,
    top_k: usize,
    out_ids: &mut [i32],
    out_scores: &mut [f32],
) -> usize {
    let k = top_k.min(out_ids.len()).min(out_scores.len());
    if k == 0 {
        return 0;
    }

    let w_sparse = if sparse_weight.is_finite() {
        f64::from(sparse_weight).clamp(0.0_f64, 1.0_f64)
    } else {
        0.25_f64
    };
    let w_dense = 1.0_f64 - w_sparse;

    let mut fused: BTreeMap<i32, f64> = BTreeMap::new();
    accumulate_leg(dense_ids, dense_scores, w_dense, None, &mut fused);
    accumulate_leg(
        sparse_ids,
        sparse_scores,
        w_sparse,
        Some(0.0_f64),
        &mut fused,
    );

    if fused.is_empty() {
        for i in 0..k {
            out_ids[i] = UNFILLED_SENTINEL_ID;
            out_scores[i] = UNFILLED_SENTINEL_SCORE;
        }
        return 0;
    }

    let mut ranked: Vec<(f64, i32)> = fused.into_iter().map(|(id, sc)| (sc, id)).collect();
    ranked.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    let valid = ranked.len().min(k);
    for i in 0..valid {
        out_scores[i] = ranked[i].0 as f32;
        out_ids[i] = ranked[i].1;
    }
    // Re-ensure deterministic f32 tie-break if two f64 scores collapsed to the same f32.
    if valid > 1 {
        let mut f32_pairs: Vec<(f32, i32)> =
            (0..valid).map(|i| (out_scores[i], out_ids[i])).collect();
        f32_pairs.sort_unstable_by(|a, b| {
            if is_better_hit(a.0, a.1, b.0, b.1) {
                core::cmp::Ordering::Less
            } else if is_better_hit(b.0, b.1, a.0, a.1) {
                core::cmp::Ordering::Greater
            } else {
                core::cmp::Ordering::Equal
            }
        });
        for i in 0..valid {
            out_scores[i] = f32_pairs[i].0;
            out_ids[i] = f32_pairs[i].1;
        }
    }
    for i in valid..k {
        out_ids[i] = UNFILLED_SENTINEL_ID;
        out_scores[i] = UNFILLED_SENTINEL_SCORE;
    }
    valid
}

fn accumulate_leg(
    ids: &[i32],
    scores: &[f32],
    weight: f64,
    tmin: Option<f64>,
    fused: &mut BTreeMap<i32, f64>,
) {
    let n = ids.len().min(scores.len());
    let mut dedup: BTreeMap<i32, f64> = BTreeMap::new();
    for i in 0..n {
        let id = ids[i];
        let sc = scores[i];
        if id < 0 || !sc.is_finite() {
            continue;
        }
        let sc64 = f64::from(sc);
        dedup
            .entry(id)
            .and_modify(|e| {
                if sc64 > *e {
                    *e = sc64;
                }
            })
            .or_insert(sc64);
    }
    if dedup.is_empty() {
        return;
    }

    let mut s_min = f64::INFINITY;
    let mut s_max = f64::NEG_INFINITY;
    for &v in dedup.values() {
        if v < s_min {
            s_min = v;
        }
        if v > s_max {
            s_max = v;
        }
    }
    let m_r = match tmin {
        None => s_min,
        Some(tm) => tm.min(s_min),
    };
    let span = s_max - m_r;

    if span <= TMM_CC_EPS || weight == 0.0_f64 {
        let contrib = if weight == 0.0_f64 {
            0.0_f64
        } else {
            let const_norm = match tmin {
                None => {
                    if s_max > 0.0_f64 {
                        1.0_f64
                    } else {
                        0.0_f64
                    }
                }
                Some(_) => {
                    if s_max > m_r {
                        1.0_f64
                    } else {
                        0.0_f64
                    }
                }
            };
            weight * const_norm
        };
        for &id in dedup.keys() {
            *fused.entry(id).or_insert(0.0_f64) += contrib;
        }
    } else {
        let scale = weight / span;
        for (&id, &sc) in &dedup {
            let val = ((sc - m_r) * scale).clamp(0.0_f64, weight);
            *fused.entry(id).or_insert(0.0_f64) += val;
        }
    }
}
