/-
  FlatOrthO3Spec.lean
  ===================
  Frozen specification for Theorem #1 (Part A):
  Exact Minimax Flat Orthogonal Coherence in O(3), Exact Uniqueness up to
  Signed Row/Column Permutations, Householder 1-Sum+1-FMA Operator Equivalence,
  and Optimal Zero-Pad Factorized Rotation R_{3, l} = (Q_3 ⊗ I_n)(I_3 ⊗ H_n) S.

  Matches `FlatOrthO3Proofs.lean` declaration-for-declaration up to `:=`.
-/

import Mathlib.Basic.Real.Basic
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Data.Matrix.Basic
import Mathlib.Data.Matrix.Mul
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.GroupTheory.Perm.Basic

open scoped BigOperators Matrix

/-- The canonical flat Householder orthogonal matrix `Q3 = I_3 - (2/3) 1 1^T`. -/
noncomputable def Q3 : Matrix (Fin 3) (Fin 3) ℝ :=
  fun i j => if i = j then (1 : ℝ) / 3 else -(2 / 3 : ℝ)

/-- Factorized Kronecker rotation `R = (Q ⊗ I_n)(I_3 ⊗ H) diag(S)` on `Fin 3 × Fin n`. -/
noncomputable def factorizedRot {n : ℕ}
    (Q : Matrix (Fin 3) (Fin 3) ℝ)
    (H : Matrix (Fin n) (Fin n) ℝ)
    (S : Fin 3 × Fin n → ℝ) :
    Matrix (Fin 3 × Fin n) (Fin 3 × Fin n) ℝ :=
  fun p q => Q p.1 q.1 * H p.2 q.2 * S q

/-- `Q3` is orthogonal (`Q3 * Q3ᵀ = 1 ∧ Q3ᵀ * Q3 = 1`). -/
theorem Q3_orthogonal : Q3 * Q3ᵀ = 1 ∧ Q3ᵀ * Q3 = 1 := by sorry

/-- `Q3` is symmetric (`Q3ᵀ = Q3`) and involutive (`Q3 * Q3 = 1`). -/
theorem Q3_symmetric_involutive : Q3ᵀ = Q3 ∧ Q3 * Q3 = 1 := by sorry

/-- Householder operator identity: `(Q3 *ᵥ x) i = x i - (2/3) * (x 0 + x 1 + x 2)`. -/
theorem Q3_householder_action (x : Fin 3 → ℝ) (i : Fin 3) :
    (Q3.mulVec x) i = x i - (2 / 3 : ℝ) * (x 0 + x 1 + x 2) := by sorry

/-- Entrywise coherence of `Q3` is at most `2/3` and attains `2/3`. -/
theorem Q3_entry_bound :
    (∀ i j : Fin 3, |Q3 i j| ≤ 2 / 3) ∧ (∃ i j : Fin 3, |Q3 i j| = 2 / 3) := by sorry

/-- Stronger Stiefel lower bound: any two orthonormal vectors in `ℝ^3` have max entry `≥ 2/3`. -/
theorem minimax_two_orthonormal_vec3 (u v : Fin 3 → ℝ) (M : ℝ)
    (hu : ∑ j : Fin 3, u j ^ 2 = 1)
    (hv : ∑ j : Fin 3, v j ^ 2 = 1)
    (huv : ∑ j : Fin 3, u j * v j = 0)
    (huM : ∀ j : Fin 3, |u j| ≤ M)
    (hvM : ∀ j : Fin 3, |v j| ≤ M) :
    (2 / 3 : ℝ) ≤ M := by sorry

/-- Exact minimax coherence lower bound on `O(3)`: every `Q` with `Q * Qᵀ = 1` has `max |Q_ij| ≥ 2/3`. -/
theorem minimax_flat_orth_O3 (Q : Matrix (Fin 3) (Fin 3) ℝ) (M : ℝ)
    (hQ : Q * Qᵀ = 1)
    (hM : ∀ i j : Fin 3, |Q i j| ≤ M) :
    (2 / 3 : ℝ) ≤ M := by sorry

/-- Existential form: every `Q ∈ O(3)` has at least one entry with `|Q i j| ≥ 2/3`. -/
theorem minimax_flat_orth_O3_exists_entry (Q : Matrix (Fin 3) (Fin 3) ℝ)
    (hQ : Q * Qᵀ = 1) :
    ∃ i j : Fin 3, (2 / 3 : ℝ) ≤ |Q i j| := by sorry

/-- Exact uniqueness: every minimax-optimal `Q ∈ O(3)` (`|Q i j| ≤ 2/3`) equals `Q3` up to
    row permutation and row/column sign flips. -/
theorem minimax_flat_orth_O3_unique (Q : Matrix (Fin 3) (Fin 3) ℝ)
    (hQ : Q * Qᵀ = 1)
    (hM : ∀ i j : Fin 3, |Q i j| ≤ 2 / 3) :
    ∃ (σ : Equiv.Perm (Fin 3)) (s t : Fin 3 → ℝ),
      (∀ i : Fin 3, s i = 1 ∨ s i = -1) ∧
      (∀ j : Fin 3, t j = 1 ∨ t j = -1) ∧
      ∀ i j : Fin 3, Q i j = s i * t j * Q3 (σ i) j := by sorry

/-- Factorized rotation orthogonality: if `Q * Qᵀ = 1`, `H * Hᵀ = 1`, and `S q ^ 2 = 1`,
    then `factorizedRot Q H S` is row-orthonormal (`R * Rᵀ = 1`). -/
theorem factorizedRot_orthogonal {n : ℕ}
    (Q : Matrix (Fin 3) (Fin 3) ℝ)
    (H : Matrix (Fin n) (Fin n) ℝ)
    (S : Fin 3 × Fin n → ℝ)
    (hQ : Q * Qᵀ = 1)
    (hH : H * Hᵀ = 1)
    (hS : ∀ q : Fin 3 × Fin n, S q ^ 2 = 1) :
    factorizedRot Q H S * (factorizedRot Q H S)ᵀ = 1 := by sorry

/-- Exact minimax coherence of zero-pad factorized rotations `R = (Q ⊗ I_n)(I_3 ⊗ H) diag(S)`
    over flat orthogonal `H` (`|H a b| = c`) and `±1` signs `S`:
    (1) lower bound `(2/3) * c ≤ M` for any `Q ∈ O(3)`,
    (2) upper bound `|R_{Q3, H, S} p q| ≤ (2/3) * c` attained by `Q3`. -/
theorem factorizedRot_minimax_coherence {n : ℕ} (hn : 0 < n)
    (H : Matrix (Fin n) (Fin n) ℝ)
    (S : Fin 3 × Fin n → ℝ)
    (c : ℝ) (hc : 0 ≤ c)
    (hH : ∀ a b : Fin n, |H a b| = c)
    (hS : ∀ q : Fin 3 × Fin n, |S q| = 1) :
    (∀ (Q : Matrix (Fin 3) (Fin 3) ℝ) (M : ℝ),
      Q * Qᵀ = 1 →
      (∀ p q : Fin 3 × Fin n, |factorizedRot Q H S p q| ≤ M) →
      (2 / 3 : ℝ) * c ≤ M) ∧
    (∀ p q : Fin 3 × Fin n, |factorizedRot Q3 H S p q| ≤ (2 / 3 : ℝ) * c) ∧
    (∃ p q : Fin 3 × Fin n, |factorizedRot Q3 H S p q| = (2 / 3 : ℝ) * c) := by sorry

/-- Exact `k`-sparse outlier peak-flattening bound for `factorizedRot Q3 H S`:
    if `x` is unit-norm and supported on `T : Finset (Fin 3 × Fin n)`, then every output
    coordinate satisfies `((R *ᵥ x) p)^2 ≤ (4/9) * c^2 * T.card`. -/
theorem factorizedRot_Q3_ksparse_peak_sq {n : ℕ}
    (H : Matrix (Fin n) (Fin n) ℝ)
    (S : Fin 3 × Fin n → ℝ)
    (c : ℝ) (hc : 0 ≤ c)
    (hH : ∀ a b : Fin n, |H a b| = c)
    (hS : ∀ q : Fin 3 × Fin n, |S q| = 1)
    (x : Fin 3 × Fin n → ℝ)
    (T : Finset (Fin 3 × Fin n))
    (hsupp : ∀ q, q ∉ T → x q = 0)
    (hnorm : ∑ q : Fin 3 × Fin n, x q ^ 2 = 1)
    (p : Fin 3 × Fin n) :
    ((factorizedRot Q3 H S).mulVec x p) ^ 2 ≤ (4 / 9 : ℝ) * c ^ 2 * (T.card : ℝ) := by sorry
