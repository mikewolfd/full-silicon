//! Deterministic Top-K min-heap and allow-filter bitset primitives.
//!
//! Matches the exact `fast-search` C++17 tie-breaking (`(-score, id)`),
//! `NaN`-skipping, unfilled-slot sentinel (`(-1, -1e30f32)`), and
//! little-endian `u64` filter bitset layout.

// Rust guideline compliant 2026-02-21

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use crate::error::VpackError;

/// Sentinel score written into unfilled Top-K slots and disallowed rows.
///
/// Matches C++ `topk_finalize` and `OsqMinTopK::finalize` across all codecs.
pub const UNFILLED_SENTINEL_SCORE: f32 = -1e30_f32;

/// Sentinel document ID written into unfilled Top-K slots and non-finite queries.
pub const UNFILLED_SENTINEL_ID: i32 = -1;

/// Scored document hit ordered by higher `score` then smaller `id`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScoreId {
    /// Similarity score (higher is better; `NaN` values are excluded from Top-K).
    pub score: f32,
    /// Document or vector identifier (smaller wins exact score ties).
    pub id: i32,
}

impl ScoreId {
    /// Creates a new `(score, id)` pair.
    #[must_use]
    pub const fn new(score: f32, id: i32) -> Self {
        Self { score, id }
    }
}

/// Returns `true` when `(score_a, id_a)` ranks strictly ahead of `(score_b, id_b)`.
///
/// Higher finite scores rank first; exact ties (including `-0.0 == +0.0`) break
/// deterministically by smaller `id`. Non-`NaN` always beats `NaN`.
///
/// # Examples
/// ```
/// use vpack_core::topk::is_better_hit;
///
/// assert!(is_better_hit(0.9, 5, 0.8, 1));
/// assert!(is_better_hit(0.5, 2, 0.5, 7));
/// assert!(!is_better_hit(f32::NAN, 0, -1e30, 9));
/// ```
#[must_use]
#[expect(
    clippy::float_cmp,
    reason = "deterministic Top-K requires exact IEEE-754 tie comparison (-0.0 == +0.0) before id tie-break"
)]
pub fn is_better_hit(score_a: f32, id_a: i32, score_b: f32, id_b: i32) -> bool {
    let na = score_a.is_nan();
    let nb = score_b.is_nan();
    if na != nb {
        return !na;
    }
    if na {
        return id_a < id_b;
    }
    if score_a != score_b {
        return score_a > score_b;
    }
    id_a < id_b
}

/// Deterministic bounded min-heap keeping the best `k` hits under `(-score, id)`.
///
/// The root at index `0` is always the *worst* hit currently admitted into the
/// Top-K set, enabling `O(1)` threshold rejection and `O(log k)` replacement.
#[derive(Debug, Clone)]
pub struct MinTopK {
    heap: Vec<ScoreId>,
    cap: usize,
    threshold: f32,
}

impl MinTopK {
    /// Creates an empty Top-K collector retaining at most `k` hits.
    #[must_use]
    pub fn new(k: usize) -> Self {
        Self {
            heap: Vec::with_capacity(k),
            cap: k,
            threshold: f32::NEG_INFINITY,
        }
    }

    /// Returns the maximum capacity `k` configured for this collector.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.cap
    }

    /// Returns the number of hits currently stored (`<= capacity()`).
    #[must_use]
    pub fn len(&self) -> usize {
        self.heap.len()
    }

    /// Returns `true` when no hits have been admitted yet.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.heap.is_empty()
    }

    /// Returns the current admission threshold score (`-inf` until full).
    #[must_use]
    pub const fn threshold(&self) -> f32 {
        self.threshold
    }

    /// Clears all admitted hits while preserving allocated buffer capacity.
    pub fn clear(&mut self) {
        self.heap.clear();
        self.threshold = f32::NEG_INFINITY;
    }

    /// Considers candidate `(score, id)` for Top-K admission.
    ///
    /// Ignores `NaN` scores and is a no-op when `capacity() == 0`.
    #[inline]
    #[expect(
        clippy::float_cmp,
        reason = "exact score equality triggers deterministic smaller-id tie-breaking"
    )]
    pub fn push(&mut self, score: f32, id: i32) {
        if self.cap == 0 || score.is_nan() {
            return;
        }
        if self.heap.len() < self.cap {
            self.heap.push(ScoreId::new(score, id));
            if self.heap.len() == self.cap {
                self.build_min_heap();
                self.threshold = self.heap[0].score;
            }
            return;
        }
        let root = self.heap[0];
        if score < self.threshold || (score == self.threshold && id >= root.id) {
            return;
        }
        self.heap[0] = ScoreId::new(score, id);
        self.sift_down(0);
        self.threshold = self.heap[0].score;
    }

    /// Sorts admitted hits best-first and writes `out_ids` and `out_scores`.
    ///
    /// Restores the internal min-heap invariant before returning so subsequent
    /// [`MinTopK::push`] calls continue to behave identically. Any unfilled
    /// tail slots beyond `self.len()` are populated with
    /// `(UNFILLED_SENTINEL_ID, UNFILLED_SENTINEL_SCORE)`.
    ///
    /// # Errors
    /// Returns an invalid-argument `VpackError` if `out_ids.len() != out_scores.len()`.
    pub fn finalize_into(
        &mut self,
        out_ids: &mut [i32],
        out_scores: &mut [f32],
    ) -> Result<(), VpackError> {
        if out_ids.len() != out_scores.len() {
            return Err(VpackError::invalid_argument(format!(
                "finalize_into length mismatch: out_ids={} vs out_scores={}",
                out_ids.len(),
                out_scores.len()
            )));
        }
        self.sort_best_first();
        let take = self.heap.len().min(out_ids.len());
        for i in 0..take {
            out_ids[i] = self.heap[i].id;
            out_scores[i] = self.heap[i].score;
        }
        for i in take..out_ids.len() {
            out_ids[i] = UNFILLED_SENTINEL_ID;
            out_scores[i] = UNFILLED_SENTINEL_SCORE;
        }
        if self.heap.len() == self.cap && self.cap > 0 {
            self.build_min_heap();
            self.threshold = self.heap[0].score;
        }
        Ok(())
    }

    /// Consumes this collector and returns all admitted hits sorted best-first.
    #[must_use]
    pub fn into_sorted_vec(mut self) -> Vec<ScoreId> {
        self.sort_best_first();
        self.heap
    }

    fn sort_best_first(&mut self) {
        self.heap.sort_unstable_by(|a, b| {
            if is_better_hit(a.score, a.id, b.score, b.id) {
                core::cmp::Ordering::Less
            } else if is_better_hit(b.score, b.id, a.score, a.id) {
                core::cmp::Ordering::Greater
            } else {
                core::cmp::Ordering::Equal
            }
        });
    }

    fn build_min_heap(&mut self) {
        let mut i = self.heap.len() / 2;
        while i > 0 {
            i -= 1;
            self.sift_down(i);
        }
    }

    fn sift_down(&mut self, mut idx: usize) {
        let len = self.heap.len();
        loop {
            let left = 2 * idx + 1;
            if left >= len {
                break;
            }
            let right = left + 1;
            // Pick the WORSE child so the root stays the worst admitted item.
            let mut worst = left;
            if right < len
                && is_better_hit(
                    self.heap[left].score,
                    self.heap[left].id,
                    self.heap[right].score,
                    self.heap[right].id,
                )
            {
                worst = right;
            }
            if !is_better_hit(
                self.heap[idx].score,
                self.heap[idx].id,
                self.heap[worst].score,
                self.heap[worst].id,
            ) {
                break;
            }
            self.heap.swap(idx, worst);
            idx = worst;
        }
    }
}

/// Fills output Top-K slices with sentinel values for a non-finite query row.
///
/// # Errors
/// Returns an invalid-argument `VpackError` if `out_ids.len() != out_scores.len()`.
pub fn fill_non_finite_topk(out_ids: &mut [i32], out_scores: &mut [f32]) -> Result<(), VpackError> {
    if out_ids.len() != out_scores.len() {
        return Err(VpackError::invalid_argument(format!(
            "fill_non_finite_topk length mismatch: out_ids={} vs out_scores={}",
            out_ids.len(),
            out_scores.len()
        )));
    }
    out_ids.fill(UNFILLED_SENTINEL_ID);
    out_scores.fill(UNFILLED_SENTINEL_SCORE);
    Ok(())
}

/// Borrowed view over a little-endian `u64` document allow-filter bitset.
///
/// Bit `i` is allowed iff `i < n_items` and `((words[i >> 6] >> (i & 63)) & 1) == 1`.
/// Out-of-range indices always return `false` so disallowed IDs never leak.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AllowBitset<'a> {
    words: &'a [u64],
    n_items: usize,
}

impl<'a> AllowBitset<'a> {
    /// Creates a validated bitset view covering `n_items` entries.
    ///
    /// # Errors
    /// Returns a bounds `VpackError` if `words.len() < n_items.div_ceil(64)`.
    pub fn new(words: &'a [u64], n_items: usize) -> Result<Self, VpackError> {
        let req_words = n_items.div_ceil(64);
        if words.len() < req_words {
            return Err(VpackError::bounds(format!(
                "allow_bitset has {} u64 words, need at least {req_words} for {n_items} items",
                words.len()
            )));
        }
        Ok(Self { words, n_items })
    }

    /// Returns the number of addressable items covered by this bitset.
    #[must_use]
    pub const fn n_items(&self) -> usize {
        self.n_items
    }

    /// Returns the underlying `u64` word slice.
    #[must_use]
    pub const fn words(&self) -> &'a [u64] {
        self.words
    }

    /// Returns `true` iff `idx < self.n_items()` and its bit is set.
    #[must_use]
    #[inline]
    pub fn is_allowed(&self, idx: usize) -> bool {
        if idx >= self.n_items {
            return false;
        }
        let word_idx = idx >> 6;
        let bit = idx & 63;
        ((self.words[word_idx] >> bit) & 1) != 0
    }

    /// Iterate set positions in ascending order, excluding slack and extra words.
    pub(crate) fn allowed_ids(&self) -> impl Iterator<Item = usize> + '_ {
        self.words[..self.n_items.div_ceil(64)]
            .iter()
            .enumerate()
            .flat_map(|(i, &word)| {
                let mut bits = word;
                core::iter::from_fn(move || {
                    if bits == 0 {
                        return None;
                    }
                    let id = i * 64 + bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    Some(id)
                })
            })
            .take_while(|&id| id < self.n_items)
    }

    /// Counts how many items in `0..self.n_items()` are allowed (masking trailing slack bits).
    #[must_use]
    pub fn count_allowed(&self) -> usize {
        if self.n_items == 0 {
            return 0;
        }
        let full_words = self.n_items / 64;
        let tail_bits = self.n_items % 64;
        let mut total = 0usize;
        for &w in &self.words[..full_words] {
            total += w.count_ones() as usize;
        }
        if tail_bits > 0 {
            let mask = (1u64 << tail_bits) - 1;
            total += (self.words[full_words] & mask).count_ones() as usize;
        }
        total
    }
}

/// Owned little-endian `u64` allow-filter bitset matching Python `pack_allow_bitset`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OwnedAllowBitset {
    words: Vec<u64>,
    n_items: usize,
}

impl OwnedAllowBitset {
    /// Creates an empty allow bitset (all bits cleared) covering `n_items` entries.
    #[must_use]
    pub fn empty(n_items: usize) -> Self {
        Self {
            words: vec![0u64; n_items.div_ceil(64)],
            n_items,
        }
    }

    /// Builds an allow bitset setting the bits for every ID in `allowed_ids`.
    ///
    /// # Errors
    /// Returns a bounds `VpackError` if any ID in `allowed_ids` is `>= n_items`.
    pub fn from_allowed_ids(allowed_ids: &[usize], n_items: usize) -> Result<Self, VpackError> {
        let mut bs = Self::empty(n_items);
        for &id in allowed_ids {
            if id >= n_items {
                return Err(VpackError::bounds(format!(
                    "allowed id {id} out of range for n_items={n_items}"
                )));
            }
            bs.words[id >> 6] |= 1u64 << (id & 63);
        }
        Ok(bs)
    }

    /// Borrows this owned bitset as an [`AllowBitset`] view.
    #[must_use]
    pub fn as_view(&self) -> AllowBitset<'_> {
        AllowBitset {
            words: &self.words,
            n_items: self.n_items,
        }
    }

    /// Returns the packed little-endian `u64` words.
    #[must_use]
    pub fn words(&self) -> &[u64] {
        &self.words
    }

    /// Returns `true` iff `idx < n_items` and its bit is set.
    #[must_use]
    pub fn is_allowed(&self, idx: usize) -> bool {
        self.as_view().is_allowed(idx)
    }
}

const fn assert_send_sync<T: Send + Sync>() {}
const _: () = assert_send_sync::<ScoreId>();
const _: () = assert_send_sync::<MinTopK>();
const _: () = assert_send_sync::<OwnedAllowBitset>();

#[cfg(test)]
mod tests {
    use super::{
        AllowBitset, MinTopK, OwnedAllowBitset, ScoreId, UNFILLED_SENTINEL_ID,
        UNFILLED_SENTINEL_SCORE, fill_non_finite_topk,
    };

    #[test]
    fn min_topk_deterministic_ties_and_nan_skip() {
        let mut tk = MinTopK::new(3);
        tk.push(0.5, 10);
        tk.push(f32::NAN, 0);
        tk.push(0.5, 2);
        tk.push(0.9, 7);
        tk.push(0.5, 5);
        tk.push(0.5, 1);
        tk.push(-0.1, 0);

        let mut ids = [0i32; 5];
        let mut scores = [0.0f32; 5];
        tk.finalize_into(&mut ids, &mut scores).expect("finalize");
        assert_eq!(ids, [7, 1, 2, UNFILLED_SENTINEL_ID, UNFILLED_SENTINEL_ID]);
        let expected_scores = [
            0.9_f32,
            0.5,
            0.5,
            UNFILLED_SENTINEL_SCORE,
            UNFILLED_SENTINEL_SCORE,
        ];
        assert_eq!(scores.map(f32::to_bits), expected_scores.map(f32::to_bits));
    }

    #[test]
    fn min_topk_zero_k_and_non_finite_fill() {
        let mut tk = MinTopK::new(0);
        tk.push(1.0, 0);
        assert!(tk.is_empty());
        assert_eq!(
            tk.into_sorted_vec(),
            alloc::vec![] as alloc::vec::Vec<ScoreId>
        );

        let mut ids = [1, 2];
        let mut scores = [3.0, 4.0];
        fill_non_finite_topk(&mut ids, &mut scores).expect("fill");
        assert_eq!(ids, [UNFILLED_SENTINEL_ID; 2]);
        assert_eq!(
            scores.map(f32::to_bits),
            [UNFILLED_SENTINEL_SCORE.to_bits(); 2]
        );
    }

    #[test]
    fn allow_bitset_masks_slack_and_rejects_oob() {
        let bs = OwnedAllowBitset::from_allowed_ids(&[0, 5, 63, 64, 69], 70).expect("build");
        assert_eq!(bs.words().len(), 2);
        assert!(bs.is_allowed(0));
        assert!(!bs.is_allowed(1));
        assert!(bs.is_allowed(63));
        assert!(bs.is_allowed(64));
        assert!(bs.is_allowed(69));
        assert!(!bs.is_allowed(70));
        assert!(!bs.is_allowed(127));
        assert_eq!(bs.as_view().count_allowed(), 5);

        // Trailing slack bits in the final word must never leak or inflate count.
        let dirty_words = [u64::MAX, u64::MAX];
        let view = AllowBitset::new(&dirty_words, 70).expect("view");
        assert_eq!(view.count_allowed(), 70);
        assert!(view.is_allowed(69));
        assert!(!view.is_allowed(70));
        let _ = AllowBitset::new(&[0u64], 65).unwrap_err();
    }

    #[test]
    fn min_topk_preserves_heap_invariant_across_finalize_then_push() {
        let mut tk = MinTopK::new(3);
        tk.push(1.0, 1);
        tk.push(2.0, 2);
        tk.push(3.0, 3);

        let mut ids = [0i32; 3];
        let mut scores = [0.0f32; 3];
        tk.finalize_into(&mut ids, &mut scores)
            .expect("first finalize");
        assert_eq!(ids, [3, 2, 1]);

        // Pushing a better hit after finalize_into must evict (1.0, 1), NOT (3.0, 3).
        tk.push(4.0, 4);
        tk.push(0.5, 0);
        tk.finalize_into(&mut ids, &mut scores)
            .expect("second finalize");
        assert_eq!(ids, [4, 3, 2]);
        assert_eq!(
            scores.map(f32::to_bits),
            [4.0_f32, 3.0, 2.0].map(f32::to_bits)
        );
    }
}
