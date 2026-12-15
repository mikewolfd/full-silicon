/-
  FlatOrthGlobalSpec.lean
  =======================
  Frozen specification for Breakthrough 6a (fs-bfbm Item 6):
    1. Exact `(4, 1)` Sign-Split Stiefel Bound on `V_2(ℝ^5)`:
       For any orthonormal `u, v ∈ ℝ^5` with `|u_j|, |v_j| ≤ M` admitting a `(≤ 1, ≥ 4)`
       sign-product partition, `4 ≤ 13 * M^2` (`M ≥ 2 / √13 > 6/11`), plus exact sharpness witness.
    2. Exact Zero-Entry Obstruction on `O(5)`:
       Every `Q ∈ O(5)` having ANY zero entry satisfies `4 ≤ 13 * M^2` (strictly exceeding `6/11`).
    3. Exact Global Minimax Coherence of `O(5)`:
       For EVERY `Q ∈ O(5)` (`Q * Qᵀ = 1`, which implies `Qᵀ * Q = 1` for square matrices) with `∀ i j, |Q i j| ≤ M`,
         `(6 / 11 : ℝ) ≤ M`,
       closing the entire open interval `(1/2, 6/11]` left open in `FlatOrthOddRSpec.lean`.
    4. Exact Global Uniqueness on `O(5)`:
       Every `Q ∈ O(5)` attaining `∀ i j, |Q i j| ≤ 6 / 11` equals `Q5_circ` up to row/column
       permutations and row/column sign flips.
    5. Universal All-Odd-`r ≥ 5` Strict Stiefel-vs-Orthogonal Gap (`O(5), O(7), O(9), ...`):
       For EVERY `k ≥ 2` (`r = 2k + 1 ≥ 5`) and EVERY `Q ∈ O(2k + 1)` (`Q * Qᵀ = 1`) with
       `∀ i j, |Q i j| ≤ M`,
         `2 / Real.sqrt (8 * (k : ℝ) + 1) < M`,
       which combined with the `k = 1` (`O(3)`) attainment witness `Q3 = (3I_3 - 2J_3)/3` (`M = 2/3`,
       proved in `../lean4_flat_orth/FlatOrthO3Proofs.lean` and verified in `verify_bfbm_exact_q.py`)
       shows that for `k ≥ 1` (`r = 2k + 1 ≥ 3`), the Stiefel lower bound is attained in `O(2k+1)`
       if and only if `k = 1`.

  Matches `FlatOrthGlobalProofs.lean` declaration-for-declaration up to `:=`.
-/

import Mathlib.Basic.Real.Basic
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Data.Matrix.Basic
import Mathlib.Data.Matrix.Mul
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.GroupTheory.Perm.Basic

open scoped BigOperators Matrix

namespace BFBMFlatOrth

/-- Exact rational circulant orthogonal matrix `Q5_circ ∈ O(5)` with first row
    `(-6, 3, 2, 6, 6) / 11` achieving `max |Q5_circ i j| = 6/11`. -/
noncomputable def Q5_circ : Matrix (Fin 5) (Fin 5) ℝ :=
  fun i j =>
    match ((j.val + 5 - i.val) % 5) with
    | 0 => -(6 / 11 : ℝ)
    | 1 => (3 / 11 : ℝ)
    | 2 => (2 / 11 : ℝ)
    | 3 => (6 / 11 : ℝ)
    | _ => (6 / 11 : ℝ)

/-- Sharp `(4, 1)` sign-split bound on `V_2(ℝ^5)`: if two orthonormal vectors in `ℝ^5`
    have entry bound `M` and admit a partition `S ⊔ T = Fin 5` with `S.card ≤ 1` balancing
    `|u j| * |v j|`, then `4 ≤ 13 * M^2` (`M ≥ 2/√13 ≈ 0.5547 > 6/11`). -/
theorem minimax_two_orthonormal_five_41_split
    (u v : Fin 5 → ℝ) (M : ℝ)
    (S T : Finset (Fin 5))
    (hdisj : Disjoint S T)
    (hcov : S ∪ T = Finset.univ)
    (hScard : S.card ≤ 1)
    (hu : ∑ j : Fin 5, u j ^ 2 = 1)
    (hv : ∑ j : Fin 5, v j ^ 2 = 1)
    (huM : ∀ j : Fin 5, |u j| ≤ M)
    (hvM : ∀ j : Fin 5, |v j| ≤ M)
    (heq : ∑ j ∈ S, |u j| * |v j| = ∑ j ∈ T, |u j| * |v j|) :
    (4 : ℝ) ≤ 13 * M ^ 2 := by sorry

/-- Exact sharpness witness for the `(4, 1)` sign-split bound `2 / √13` on `V_2(ℝ^5)`. -/
theorem minimax_two_orthonormal_five_41_attained :
    ∃ u v : Fin 5 → ℝ,
      (∑ j : Fin 5, u j ^ 2 = 1) ∧
      (∑ j : Fin 5, v j ^ 2 = 1) ∧
      (∑ j : Fin 5, u j * v j = 0) ∧
      (∀ j : Fin 5, |u j| ≤ 2 / Real.sqrt 13) ∧
      (∀ j : Fin 5, |v j| ≤ 2 / Real.sqrt 13) ∧
      u 0 * v 0 < 0 ∧
      (∀ j : Fin 5, j ≠ 0 → 0 ≤ u j * v j) := by sorry

/-- Exact zero-entry obstruction on `O(5)`: any `Q ∈ O(5)` with a zero entry satisfies
    `4 ≤ 13 * M^2` (hence `6/11 < 2/√13 ≤ M`). -/
theorem o5_no_zero_below_two_div_sqrt13
    (Q : Matrix (Fin 5) (Fin 5) ℝ) (M : ℝ)
    (hQr : Q * Qᵀ = 1)
    (hM : ∀ i j : Fin 5, |Q i j| ≤ M)
    (i0 j0 : Fin 5) (h0 : Q i0 j0 = 0) :
    (4 : ℝ) ≤ 13 * M ^ 2 := by sorry

/-- **Global Minimax Coherence of `O(5)` (`μ*(O(5)) = 6/11`):**
    Every `Q ∈ O(5)` (`Q * Qᵀ = 1`) with `∀ i j, |Q i j| ≤ M` satisfies
    `(6 / 11 : ℝ) ≤ M`. -/
theorem minimax_flat_orth_O5_exact
    (Q : Matrix (Fin 5) (Fin 5) ℝ) (M : ℝ)
    (hQ : Q * Qᵀ = 1)
    (hM : ∀ i j : Fin 5, |Q i j| ≤ M) :
    (6 / 11 : ℝ) ≤ M := by sorry

/-- **Exact Rational Attainment on `O(5)`:** `Q5_circ ∈ O(5)` attains coherence `6/11`. -/
theorem Q5_circ_orthogonal_and_flat :
    Q5_circ * Q5_circᵀ = 1 ∧
    Q5_circᵀ * Q5_circ = 1 ∧
    (∀ i j : Fin 5, |Q5_circ i j| ≤ 6 / 11) ∧
    (∃ i j : Fin 5, |Q5_circ i j| = 6 / 11) := by sorry

/-- **Global Uniqueness on `O(5)`:** Every minimax-optimal `Q ∈ O(5)` (`|Q i j| ≤ 6/11`)
    equals `Q5_circ` up to row/column permutations and row/column sign flips. -/
theorem minimax_flat_orth_O5_unique
    (Q : Matrix (Fin 5) (Fin 5) ℝ)
    (hQ : Q * Qᵀ = 1)
    (hM : ∀ i j : Fin 5, |Q i j| ≤ 6 / 11) :
    ∃ (σ τ : Equiv.Perm (Fin 5)) (s t : Fin 5 → ℝ),
      (∀ i : Fin 5, s i = 1 ∨ s i = -1) ∧
      (∀ j : Fin 5, t j = 1 ∨ t j = -1) ∧
      ∀ i j : Fin 5, Q i j = s i * t j * Q5_circ (σ i) (τ j) := by sorry

/-- **Universal All-Odd-`r ≥ 5` Strict Stiefel-vs-Orthogonal Separation (`O(5), O(7), O(9), ...`):**
    For EVERY `k ≥ 2` (`r = 2k + 1 ≥ 5`) and EVERY `Q ∈ O(2k + 1)` (`Q * Qᵀ = 1`) with
    entry bound `M`, `2 / √(8k + 1) < M` strictly (whereas `k = 1`, `O(3)`, attains `2/3`). -/
theorem minimax_flat_orth_odd_strict_gt_stiefel
    (k : ℕ) (hk : 2 ≤ k)
    (Q : Matrix (Fin (2 * k + 1)) (Fin (2 * k + 1)) ℝ) (M : ℝ)
    (hQ : Q * Qᵀ = 1)
    (hM : ∀ i j : Fin (2 * k + 1), |Q i j| ≤ M) :
    2 / Real.sqrt (8 * (k : ℝ) + 1) < M := by sorry

end BFBMFlatOrth
