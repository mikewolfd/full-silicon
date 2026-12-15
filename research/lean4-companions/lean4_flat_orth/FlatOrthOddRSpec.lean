/-
  FlatOrthOddRSpec.lean
  =====================
  Frozen specification for Theorem #1 (Part B — Universal Odd-r Minimax Stiefel Bound,
  Full-O(5) Strict > 1/2 Lower Bound, & Exact Rational O(5) Circulant Certificate):
    1. Universal Exact Odd-r Two-Vector Lower Bound:
       For every odd dimension `r = 2k + 1` (`k ≥ 1`), every pair of orthonormal vectors
       `u, v : Fin (2k + 1) → ℝ` with entry bound `M` satisfies:
         `4 ≤ (8 * k + 1) * M ^ 2`  and  `2 / Real.sqrt (8 * k + 1) ≤ M`.
    2. Strict improvement over Hadamard `1 / √(2k + 1)` for every `k ≥ 1`.
    3. Exact sharpness on the Stiefel manifold `V_2(ℝ^{2k+1})` for every `k ≥ 1`.
    4. Full-O(5) Strict Lower Bound:
       For EVERY `Q ∈ O(5)` (`Q * Qᵀ = 1 ∧ Qᵀ * Q = 1`), if `∀ i j, |Q i j| ≤ M`, then
       `(1 / 2 : ℝ) < M` (strictly beating both Hadamard `1/√5 ≈ 0.4472` and Stiefel `2/√17 ≈ 0.4851`).
    5. Exact Rational `O(5)` Circulant Witness `Q5_circ = circ(-6, 3, 2, 6, 6) / 11`:
       `Q5_circ ∈ O(5)` with exact coherence `6/11 ≈ 0.54545 < 3/5 = 0.600`.

  Matches `FlatOrthOddRProofs.lean` declaration-for-declaration up to `:=`.
-/

import Mathlib.Basic.Real.Basic
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Data.Matrix.Basic
import Mathlib.Data.Matrix.Mul
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.BigOperators.Fin

open scoped BigOperators Matrix

/-- Exact rational circulant orthogonal matrix `Q5_circ ∈ O(5)` with first row
    `(-6, 3, 2, 6, 6) / 11` achieving `max |Q5_circ i j| = 6/11 < 3/5`. -/
noncomputable def Q5_circ : Matrix (Fin 5) (Fin 5) ℝ :=
  fun i j =>
    match ((j.val + 5 - i.val) % 5) with
    | 0 => -(6 / 11 : ℝ)
    | 1 => (3 / 11 : ℝ)
    | 2 => (2 / 11 : ℝ)
    | 3 => (6 / 11 : ℝ)
    | _ => (6 / 11 : ℝ)

/-- Universal odd-`r` polynomial lower bound on `V_2(ℝ^{2k+1})`:
    for all `k ≥ 1` and orthonormal `u, v ∈ ℝ^{2k+1}` bounded by `M`, `4 ≤ (8k + 1) M^2`. -/
theorem minimax_two_orthonormal_odd_sq (k : ℕ) (hk : 1 ≤ k)
    (u v : Fin (2 * k + 1) → ℝ) (M : ℝ)
    (hu : ∑ j : Fin (2 * k + 1), u j ^ 2 = 1)
    (hv : ∑ j : Fin (2 * k + 1), v j ^ 2 = 1)
    (huv : ∑ j : Fin (2 * k + 1), u j * v j = 0)
    (huM : ∀ j : Fin (2 * k + 1), |u j| ≤ M)
    (hvM : ∀ j : Fin (2 * k + 1), |v j| ≤ M) :
    (4 : ℝ) ≤ (8 * (k : ℝ) + 1) * M ^ 2 := by sorry

/-- Universal odd-`r` coherence lower bound on `O(2k+1)`:
    `2 / √(8k + 1) ≤ M` for every `Q ∈ O(2k+1)` with `|Q i j| ≤ M`. -/
theorem minimax_flat_orth_odd_lower (k : ℕ) (hk : 1 ≤ k)
    (Q : Matrix (Fin (2 * k + 1)) (Fin (2 * k + 1)) ℝ) (M : ℝ)
    (hQ : Q * Qᵀ = 1)
    (hM : ∀ i j : Fin (2 * k + 1), |Q i j| ≤ M) :
    2 / Real.sqrt (8 * (k : ℝ) + 1) ≤ M := by sorry

/-- Strict improvement over the Hadamard bound `1 / √(2k+1)` for every odd `r = 2k + 1 ≥ 3`. -/
theorem odd_bound_strictly_beats_hadamard (k : ℕ) (hk : 1 ≤ k) :
    1 / Real.sqrt (2 * (k : ℝ) + 1) < 2 / Real.sqrt (8 * (k : ℝ) + 1) := by sorry

/-- Exact sharpness on the Stiefel manifold `V_2(ℝ^{2k+1})`:
    for every `k ≥ 1`, there exist orthonormal `u, v ∈ ℝ^{2k+1}` with max entry `2 / √(8k + 1)`. -/
theorem minimax_two_orthonormal_odd_attained (k : ℕ) (hk : 1 ≤ k) :
    ∃ u v : Fin (2 * k + 1) → ℝ,
      (∑ j : Fin (2 * k + 1), u j ^ 2 = 1) ∧
      (∑ j : Fin (2 * k + 1), v j ^ 2 = 1) ∧
      (∑ j : Fin (2 * k + 1), u j * v j = 0) ∧
      (∀ j : Fin (2 * k + 1), |u j| ≤ 2 / Real.sqrt (8 * (k : ℝ) + 1)) ∧
      (∀ j : Fin (2 * k + 1), |v j| ≤ 2 / Real.sqrt (8 * (k : ℝ) + 1)) := by sorry

/-- Full-`O(5)` strict lower bound: every `Q ∈ O(5)` (`Q * Qᵀ = 1 ∧ Qᵀ * Q = 1`) has
    coherence strictly greater than `1/2` (`(1 / 2 : ℝ) < M`). -/
theorem minimax_flat_orth_O5_strict_half (Q : Matrix (Fin 5) (Fin 5) ℝ) (M : ℝ)
    (hQr : Q * Qᵀ = 1)
    (hQc : Qᵀ * Q = 1)
    (hM : ∀ i j : Fin 5, |Q i j| ≤ M) :
    (1 / 2 : ℝ) < M := by sorry

/-- Exact rational `O(5)` upper bound witness: `Q5_circ` is orthogonal and has coherence `6/11`. -/
theorem Q5_circ_orthogonal_and_flat :
    Q5_circ * Q5_circᵀ = 1 ∧
    Q5_circᵀ * Q5_circ = 1 ∧
    (∀ i j : Fin 5, |Q5_circ i j| ≤ 6 / 11) ∧
    (∃ i j : Fin 5, |Q5_circ i j| = 6 / 11) := by sorry
