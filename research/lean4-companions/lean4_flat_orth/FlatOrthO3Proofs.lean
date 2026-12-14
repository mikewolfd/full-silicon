/-
  FlatOrthO3Proofs.lean
  ===============
  Pure-kernel Lean 4.36 machine-checked proofs for all 11 frozen theorems in
  `FlatOrthO3Spec.lean`:
    1. Orthogonality, symmetry, involution, Householder 1-sum+1-FMA identity, and exact
       entrywise coherence `2/3` of `Q3 = I_3 - (2/3) 1 1^T`.
    2. Stronger Stiefel lower bound (`minimax_two_orthonormal_vec3`): any two orthonormal
       vectors in `ℝ^3` have max entry magnitude `≥ 2/3`.
    3. Exact minimax flat orthogonal coherence on `O(3)`: `μ*(O(3)) = 2/3`.
    4. Exact uniqueness up to row permutation and row/column sign flips.
    5. Orthogonality, exact minimax coherence `(2/3) c`, and `k`-sparse outlier peak bound
       for zero-pad factorized rotations `R_{3, l} = (Q ⊗ I_n)(I_3 ⊗ H) diag(S)`.

  Zero `sorry`, zero `admit`, zero `native_decide`, zero custom axioms.
-/

import Mathlib.Basic.Real.Basic
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Data.Matrix.Basic
import Mathlib.Data.Matrix.Mul
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.GroupTheory.Perm.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FinCases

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

/-! ### Private Algebraic & Combinatorial Helpers -/

private lemma three_terms_sum_zero_abs_eq (p q r : ℝ) (h : p + q + r = 0) :
    |p| = |q| + |r| ∨ |q| = |p| + |r| ∨ |r| = |p| + |q| := by
  rcases le_or_gt 0 p with hp | hp <;>
  rcases le_or_gt 0 q with hq | hq <;>
  rcases le_or_gt 0 r with hr | hr
  · left; rw [abs_of_nonneg hp, abs_of_nonneg hq, abs_of_nonneg hr]; linarith
  · right; right; rw [abs_of_nonneg hp, abs_of_nonneg hq, abs_of_neg hr]; linarith
  · right; left; rw [abs_of_nonneg hp, abs_of_neg hq, abs_of_nonneg hr]; linarith
  · left; rw [abs_of_nonneg hp, abs_of_neg hq, abs_of_neg hr]; linarith
  · left; rw [abs_of_neg hp, abs_of_nonneg hq, abs_of_nonneg hr]; linarith
  · right; left; rw [abs_of_neg hp, abs_of_nonneg hq, abs_of_neg hr]; linarith
  · right; right; rw [abs_of_neg hp, abs_of_neg hq, abs_of_nonneg hr]; linarith
  · left; rw [abs_of_neg hp, abs_of_neg hq, abs_of_neg hr]; linarith

private lemma sq_le_sq_of_nonneg_le {a b : ℝ} (ha : 0 ≤ a) (hab : a ≤ b) : a ^ 2 ≤ b ^ 2 := by
  have hb : 0 ≤ b := le_trans ha hab
  have h1 : 0 ≤ (b - a) * (b + a) := mul_nonneg (sub_nonneg.mpr hab) (add_nonneg hb ha)
  linarith

private lemma lt_of_sq_lt_sq_nonneg {a b : ℝ} (_ha : 0 ≤ a) (hb : 0 ≤ b) (h : a ^ 2 < b ^ 2) :
    a < b := by
  by_contra hge
  push Not at hge
  have := sq_le_sq_of_nonneg_le hb hge
  linarith

private lemma le_of_sq_le_sq_nonneg {a b : ℝ} (_ha : 0 ≤ a) (hb : 0 ≤ b) (h : a ^ 2 ≤ b ^ 2) :
    a ≤ b := by
  by_contra hlt
  push Not at hlt
  have h1 : 0 < (a - b) * (a + b) := mul_pos (sub_pos.mpr hlt) (by linarith)
  linarith

/-- Pure polynomial core of the `2/3` coherence lower bound:
    zero square roots, zero trigonometry, explicit witness terms (fast O(1) `linarith`). -/
private lemma two_vec_core (x1 x2 x3 y1 y2 y3 M : ℝ)
    (hx1 : 0 ≤ x1) (hx2 : 0 ≤ x2) (hx3 : 0 ≤ x3)
    (hy1 : 0 ≤ y1) (hy2 : 0 ≤ y2) (hy3 : 0 ≤ y3)
    (hx1M : x1 ≤ M) (hx2M : x2 ≤ M) (hx3M : x3 ≤ M)
    (hy1M : y1 ≤ M) (hy2M : y2 ≤ M) (hy3M : y3 ≤ M)
    (hxn : x1 ^ 2 + x2 ^ 2 + x3 ^ 2 = 1)
    (hyn : y1 ^ 2 + y2 ^ 2 + y3 ^ 2 = 1)
    (heq : x1 * y1 = x2 * y2 + x3 * y3) :
    (2 / 3 : ℝ) ≤ M := by
  by_contra hlt
  push Not at hlt
  have hM0 : 0 ≤ M := le_trans hx1 hx1M
  have hx1sq : x1 ^ 2 ≤ M ^ 2 := sq_le_sq_of_nonneg_le hx1 hx1M
  have hx2sq : x2 ^ 2 ≤ M ^ 2 := sq_le_sq_of_nonneg_le hx2 hx2M
  have hx3sq : x3 ^ 2 ≤ M ^ 2 := sq_le_sq_of_nonneg_le hx3 hx3M
  have hy1sq : y1 ^ 2 ≤ M ^ 2 := sq_le_sq_of_nonneg_le hy1 hy1M
  have hMsq : M ^ 2 < 4 / 9 := by
    have h1 : 0 < (2 / 3 - M) * (2 / 3 + M) := mul_pos (by linarith) (by linarith)
    linarith
  have hMpos : 0 < M := by
    by_contra hle
    push Not at hle
    have hMz : M = 0 := le_antisymm hle hM0
    rw [hMz] at hx1sq hx2sq hx3sq
    linarith
  -- Show `x2 + x3 ≥ M` since `(x2 + x3)^2 ≥ x2^2 + x3^2 = 1 - x1^2 ≥ 1 - M^2 > M^2`
  have hx_ge : 0 ≤ x2 + x3 - M := by
    have hsq : M ^ 2 ≤ (x2 + x3) ^ 2 := by
      have h23 : 0 ≤ x2 * x3 := mul_nonneg hx2 hx3
      have hexp : (x2 + x3) ^ 2 = x2 ^ 2 + x3 ^ 2 + 2 * (x2 * x3) := by ring
      linarith
    have := le_of_sq_le_sq_nonneg hM0 (add_nonneg hx2 hx3) hsq
    linarith
  have hy_ge : 0 ≤ y2 + y3 - M := by
    have hsq : M ^ 2 ≤ (y2 + y3) ^ 2 := by
      have h23 : 0 ≤ y2 * y3 := mul_nonneg hy2 hy3
      have hexp : (y2 + y3) ^ 2 = y2 ^ 2 + y3 ^ 2 + 2 * (y2 * y3) := by ring
      linarith
    have := le_of_sq_le_sq_nonneg hM0 (add_nonneg hy2 hy3) hsq
    linarith
  -- Core Louvre identity: `(x2 + x3 - M)^2 = (1 - x1^2 - M^2) + 2*(M - x2)*(M - x3)`
  have hx_id : (x2 + x3 - M) ^ 2 = (1 - x1 ^ 2 - M ^ 2) + 2 * ((M - x2) * (M - x3)) := by
    have h1 : (x2 + x3 - M) ^ 2 - 2 * ((M - x2) * (M - x3)) = x2 ^ 2 + x3 ^ 2 - M ^ 2 := by ring
    linarith
  have hy_id : (y2 + y3 - M) ^ 2 = (1 - y1 ^ 2 - M ^ 2) + 2 * ((M - y2) * (M - y3)) := by
    have h1 : (y2 + y3 - M) ^ 2 - 2 * ((M - y2) * (M - y3)) = y2 ^ 2 + y3 ^ 2 - M ^ 2 := by ring
    linarith
  have hx_p : 0 ≤ (M - x2) * (M - x3) := mul_nonneg (sub_nonneg.mpr hx2M) (sub_nonneg.mpr hx3M)
  have hy_p : 0 ≤ (M - y2) * (M - y3) := mul_nonneg (sub_nonneg.mpr hy2M) (sub_nonneg.mpr hy3M)
  have hx_lb : (M / 2) ^ 2 < (x2 + x3 - M) ^ 2 := by
    have hq : (M / 2) ^ 2 = M ^ 2 / 4 := by ring
    linarith
  have hy_lb : (M / 2) ^ 2 < (y2 + y3 - M) ^ 2 := by
    have hq : (M / 2) ^ 2 = M ^ 2 / 4 := by ring
    linarith
  have hx_sum : 3 / 2 * M < x2 + x3 := by
    have := lt_of_sq_lt_sq_nonneg (by linarith) hx_ge hx_lb
    linarith
  have hy_sum : 3 / 2 * M < y2 + y3 := by
    have := lt_of_sq_lt_sq_nonneg (by linarith) hy_ge hy_lb
    linarith
  -- Cross-box inequality: `(M - x2)(M - y2) + (M - x3)(M - y3) ≥ 0`
  have hcross1 : 0 ≤ (M - x2) * (M - y2) := mul_nonneg (sub_nonneg.mpr hx2M) (sub_nonneg.mpr hy2M)
  have hcross2 : 0 ≤ (M - x3) * (M - y3) := mul_nonneg (sub_nonneg.mpr hx3M) (sub_nonneg.mpr hy3M)
  have hxy_lb : M * (x2 + x3) + M * (y2 + y3) - 2 * M ^ 2 ≤ x2 * y2 + x3 * y3 := by
    have h1 : (M - x2) * (M - y2) + (M - x3) * (M - y3) =
        2 * M ^ 2 - M * (x2 + x3) - M * (y2 + y3) + (x2 * y2 + x3 * y3) := by ring
    linarith
  have hM_mul_x : M * (3 / 2 * M) < M * (x2 + x3) := mul_lt_mul_of_pos_left hx_sum hMpos
  have hM_mul_y : M * (3 / 2 * M) < M * (y2 + y3) := mul_lt_mul_of_pos_left hy_sum hMpos
  have h1y1 : x1 * y1 ≤ M * M := mul_le_mul hx1M hy1M hy1 hM0
  have hsq1 : M * (3 / 2 * M) + M * (3 / 2 * M) - 2 * M ^ 2 = M * M := by ring
  linarith

/-- Sharp equality characterization at `M = 2/3` for the core system. -/
private lemma two_vec_core_eq (x1 x2 x3 y1 y2 y3 : ℝ)
    (hx1 : 0 ≤ x1) (hx2 : 0 ≤ x2) (hx3 : 0 ≤ x3)
    (hy1 : 0 ≤ y1) (hy2 : 0 ≤ y2) (hy3 : 0 ≤ y3)
    (hx1M : x1 ≤ 2 / 3) (hx2M : x2 ≤ 2 / 3) (hx3M : x3 ≤ 2 / 3)
    (hy1M : y1 ≤ 2 / 3) (hy2M : y2 ≤ 2 / 3) (hy3M : y3 ≤ 2 / 3)
    (hxn : x1 ^ 2 + x2 ^ 2 + x3 ^ 2 = 1)
    (hyn : y1 ^ 2 + y2 ^ 2 + y3 ^ 2 = 1)
    (heq : x1 * y1 = x2 * y2 + x3 * y3) :
    x1 = 2 / 3 ∧ y1 = 2 / 3 ∧
      ((x2 = 1 / 3 ∧ x3 = 2 / 3 ∧ y2 = 2 / 3 ∧ y3 = 1 / 3) ∨
       (x2 = 2 / 3 ∧ x3 = 1 / 3 ∧ y2 = 1 / 3 ∧ y3 = 2 / 3)) := by
  have hx1sq : x1 ^ 2 ≤ 4 / 9 := by
    have := sq_le_sq_of_nonneg_le hx1 hx1M; linarith
  have hy1sq : y1 ^ 2 ≤ 4 / 9 := by
    have := sq_le_sq_of_nonneg_le hy1 hy1M; linarith
  have hx_ge : 0 ≤ x2 + x3 - 2 / 3 := by
    have hsq : (2 / 3 : ℝ) ^ 2 ≤ (x2 + x3) ^ 2 := by
      have h23 : 0 ≤ x2 * x3 := mul_nonneg hx2 hx3
      have hexp : (x2 + x3) ^ 2 = x2 ^ 2 + x3 ^ 2 + 2 * (x2 * x3) := by ring
      linarith
    have := le_of_sq_le_sq_nonneg (by norm_num) (add_nonneg hx2 hx3) hsq
    linarith
  have hy_ge : 0 ≤ y2 + y3 - 2 / 3 := by
    have hsq : (2 / 3 : ℝ) ^ 2 ≤ (y2 + y3) ^ 2 := by
      have h23 : 0 ≤ y2 * y3 := mul_nonneg hy2 hy3
      have hexp : (y2 + y3) ^ 2 = y2 ^ 2 + y3 ^ 2 + 2 * (y2 * y3) := by ring
      linarith
    have := le_of_sq_le_sq_nonneg (by norm_num) (add_nonneg hy2 hy3) hsq
    linarith
  have hx_id : (x2 + x3 - 2 / 3) ^ 2 =
      (1 - x1 ^ 2 - 4 / 9) + 2 * ((2 / 3 - x2) * (2 / 3 - x3)) := by
    have h1 : (x2 + x3 - 2 / 3) ^ 2 - 2 * ((2 / 3 - x2) * (2 / 3 - x3)) =
        x2 ^ 2 + x3 ^ 2 - 4 / 9 := by ring
    linarith
  have hy_id : (y2 + y3 - 2 / 3) ^ 2 =
      (1 - y1 ^ 2 - 4 / 9) + 2 * ((2 / 3 - y2) * (2 / 3 - y3)) := by
    have h1 : (y2 + y3 - 2 / 3) ^ 2 - 2 * ((2 / 3 - y2) * (2 / 3 - y3)) =
        y2 ^ 2 + y3 ^ 2 - 4 / 9 := by ring
    linarith
  have hx_p : 0 ≤ (2 / 3 - x2) * (2 / 3 - x3) :=
    mul_nonneg (sub_nonneg.mpr hx2M) (sub_nonneg.mpr hx3M)
  have hy_p : 0 ≤ (2 / 3 - y2) * (2 / 3 - y3) :=
    mul_nonneg (sub_nonneg.mpr hy2M) (sub_nonneg.mpr hy3M)
  have hx_sq_ge : (1 / 3 : ℝ) ^ 2 ≤ (x2 + x3 - 2 / 3) ^ 2 := by linarith
  have hy_sq_ge : (1 / 3 : ℝ) ^ 2 ≤ (y2 + y3 - 2 / 3) ^ 2 := by linarith
  have hx_sum : 1 ≤ x2 + x3 := by
    have := le_of_sq_le_sq_nonneg (by norm_num) hx_ge hx_sq_ge; linarith
  have hy_sum : 1 ≤ y2 + y3 := by
    have := le_of_sq_le_sq_nonneg (by norm_num) hy_ge hy_sq_ge; linarith
  have hc1 : 0 ≤ (2 / 3 - x2) * (2 / 3 - y2) :=
    mul_nonneg (sub_nonneg.mpr hx2M) (sub_nonneg.mpr hy2M)
  have hc2 : 0 ≤ (2 / 3 - x3) * (2 / 3 - y3) :=
    mul_nonneg (sub_nonneg.mpr hx3M) (sub_nonneg.mpr hy3M)
  have hcross_id : (2 / 3 - x2) * (2 / 3 - y2) + (2 / 3 - x3) * (2 / 3 - y3) =
      8 / 9 - (2 / 3) * (x2 + x3) - (2 / 3) * (y2 + y3) + (x2 * y2 + x3 * y3) := by ring
  have h1y1 : x1 * y1 ≤ 4 / 9 := by
    have := mul_le_mul hx1M hy1M hy1 (by norm_num : (0 : ℝ) ≤ 2 / 3); linarith
  -- Squeeze all inequalities to equality!
  have hx_sum_eq : x2 + x3 = 1 := by linarith
  have hy_sum_eq : y2 + y3 = 1 := by linarith
  have h1y1_eq : x1 * y1 = 4 / 9 := by linarith
  have hx1_eq : x1 = 2 / 3 := by
    by_contra hne
    have hlt : x1 < 2 / 3 := lt_of_le_of_ne hx1M hne
    have hprod : x1 * y1 ≤ x1 * (2 / 3) := mul_le_mul_of_nonneg_left hy1M hx1
    linarith
  have hy1_eq : y1 = 2 / 3 := by rw [hx1_eq] at h1y1_eq; linarith
  have hprod_x : (2 / 3 - x2) * (2 / 3 - x3) = 0 := by
    rw [hx_sum_eq, hx1_eq] at hx_id; linarith
  have hcross1_eq : (2 / 3 - x2) * (2 / 3 - y2) = 0 := by linarith
  have hcross2_eq : (2 / 3 - x3) * (2 / 3 - y3) = 0 := by linarith
  refine ⟨hx1_eq, hy1_eq, ?_⟩
  rcases mul_eq_zero.mp hprod_x with hx2_eq | hx3_eq
  · right
    have hx2' : x2 = 2 / 3 := by linarith only [hx2_eq]
    have hx3' : x3 = 1 / 3 := by linarith only [hx_sum_eq, hx2']
    rw [hx3'] at hcross2_eq
    have hy3' : y3 = 2 / 3 := by linarith only [hcross2_eq]
    have hy2' : y2 = 1 / 3 := by linarith only [hy_sum_eq, hy3']
    exact ⟨hx2', hx3', hy2', hy3'⟩
  · left
    have hx3' : x3 = 2 / 3 := by linarith only [hx3_eq]
    have hx2' : x2 = 1 / 3 := by linarith only [hx_sum_eq, hx3']
    rw [hx2'] at hcross1_eq
    have hy2' : y2 = 2 / 3 := by linarith only [hcross1_eq]
    have hy3' : y3 = 1 / 3 := by linarith only [hy_sum_eq, hy2']
    exact ⟨hx2', hx3', hy2', hy3'⟩

private lemma row_dot_eq_of_orth (Q : Matrix (Fin 3) (Fin 3) ℝ) (hQ : Q * Qᵀ = 1)
    (i k : Fin 3) :
    ∑ j : Fin 3, Q i j * Q k j = if i = k then 1 else 0 := by
  have h := congr_fun (congr_fun hQ i) k
  simpa [Matrix.mul_apply, Matrix.transpose_apply, Matrix.one_apply] using h

private lemma row_norm_sq_of_orth (Q : Matrix (Fin 3) (Fin 3) ℝ) (hQ : Q * Qᵀ = 1) (i : Fin 3) :
    ∑ j : Fin 3, Q i j ^ 2 = 1 := by
  have h := row_dot_eq_of_orth Q hQ i i
  simp only [↓reduceIte] at h
  simpa [sq] using h

private lemma row_orth_of_orth (Q : Matrix (Fin 3) (Fin 3) ℝ) (hQ : Q * Qᵀ = 1)
    {i k : Fin 3} (hik : i ≠ k) :
    ∑ j : Fin 3, Q i j * Q k j = 0 := by
  have h := row_dot_eq_of_orth Q hQ i k
  simpa [hik] using h

private lemma pair_small_pos (u v : Fin 3 → ℝ)
    (hu : ∑ j : Fin 3, u j ^ 2 = 1)
    (hv : ∑ j : Fin 3, v j ^ 2 = 1)
    (huv : ∑ j : Fin 3, u j * v j = 0)
    (huM : ∀ j : Fin 3, |u j| ≤ 2 / 3)
    (hvM : ∀ j : Fin 3, |v j| ≤ 2 / 3) :
    ∃ a b : Fin 3, a ≠ b ∧
      (|u a| = 1 / 3 ∧ ∀ j : Fin 3, j ≠ a → |u j| = 2 / 3) ∧
      (|v b| = 1 / 3 ∧ ∀ j : Fin 3, j ≠ b → |v j| = 2 / 3) := by
  rw [Fin.sum_univ_three] at hu hv huv
  have hxn : |u 0| ^ 2 + |u 1| ^ 2 + |u 2| ^ 2 = 1 := by simpa [sq_abs] using hu
  have hyn : |v 0| ^ 2 + |v 1| ^ 2 + |v 2| ^ 2 = 1 := by simpa [sq_abs] using hv
  have hcases := three_terms_sum_zero_abs_eq (u 0 * v 0) (u 1 * v 1) (u 2 * v 2) huv
  simp only [abs_mul] at hcases
  rcases hcases with h0 | h1 | h2
  · have ⟨h0u, h0v, hrem⟩ :=
      two_vec_core_eq |u 0| |u 1| |u 2| |v 0| |v 1| |v 2|
        (abs_nonneg _) (abs_nonneg _) (abs_nonneg _)
        (abs_nonneg _) (abs_nonneg _) (abs_nonneg _)
        (huM 0) (huM 1) (huM 2) (hvM 0) (hvM 1) (hvM 2) hxn hyn h0
    rcases hrem with ⟨hu1, hu2, hv1, hv2⟩ | ⟨hu1, hu2, hv1, hv2⟩
    · refine ⟨1, 2, by decide, ⟨hu1, ?_⟩, ⟨hv2, ?_⟩⟩
      · intro j hj; fin_cases j; exact h0u; exact (hj rfl).elim; exact hu2
      · intro j hj; fin_cases j; exact h0v; exact hv1; exact (hj rfl).elim
    · refine ⟨2, 1, by decide, ⟨hu2, ?_⟩, ⟨hv1, ?_⟩⟩
      · intro j hj; fin_cases j; exact h0u; exact hu1; exact (hj rfl).elim
      · intro j hj; fin_cases j; exact h0v; exact (hj rfl).elim; exact hv2
  · have hxn' : |u 1| ^ 2 + |u 0| ^ 2 + |u 2| ^ 2 = 1 := by linarith
    have hyn' : |v 1| ^ 2 + |v 0| ^ 2 + |v 2| ^ 2 = 1 := by linarith
    have ⟨h1u, h1v, hrem⟩ :=
      two_vec_core_eq |u 1| |u 0| |u 2| |v 1| |v 0| |v 2|
        (abs_nonneg _) (abs_nonneg _) (abs_nonneg _)
        (abs_nonneg _) (abs_nonneg _) (abs_nonneg _)
        (huM 1) (huM 0) (huM 2) (hvM 1) (hvM 0) (hvM 2) hxn' hyn' h1
    rcases hrem with ⟨hu0, hu2, hv0, hv2⟩ | ⟨hu0, hu2, hv0, hv2⟩
    · refine ⟨0, 2, by decide, ⟨hu0, ?_⟩, ⟨hv2, ?_⟩⟩
      · intro j hj; fin_cases j; exact (hj rfl).elim; exact h1u; exact hu2
      · intro j hj; fin_cases j; exact hv0; exact h1v; exact (hj rfl).elim
    · refine ⟨2, 0, by decide, ⟨hu2, ?_⟩, ⟨hv0, ?_⟩⟩
      · intro j hj; fin_cases j; exact hu0; exact h1u; exact (hj rfl).elim
      · intro j hj; fin_cases j; exact (hj rfl).elim; exact h1v; exact hv2
  · have hxn' : |u 2| ^ 2 + |u 0| ^ 2 + |u 1| ^ 2 = 1 := by linarith
    have hyn' : |v 2| ^ 2 + |v 0| ^ 2 + |v 1| ^ 2 = 1 := by linarith
    have ⟨h2u, h2v, hrem⟩ :=
      two_vec_core_eq |u 2| |u 0| |u 1| |v 2| |v 0| |v 1|
        (abs_nonneg _) (abs_nonneg _) (abs_nonneg _)
        (abs_nonneg _) (abs_nonneg _) (abs_nonneg _)
        (huM 2) (huM 0) (huM 1) (hvM 2) (hvM 0) (hvM 1) hxn' hyn' h2
    rcases hrem with ⟨hu0, hu1, hv0, hv1⟩ | ⟨hu0, hu1, hv0, hv1⟩
    · refine ⟨0, 1, by decide, ⟨hu0, ?_⟩, ⟨hv1, ?_⟩⟩
      · intro j hj; fin_cases j; exact (hj rfl).elim; exact hu1; exact h2u
      · intro j hj; fin_cases j; exact hv0; exact (hj rfl).elim; exact h2v
    · refine ⟨1, 0, by decide, ⟨hu1, ?_⟩, ⟨hv0, ?_⟩⟩
      · intro j hj; fin_cases j; exact hu0; exact (hj rfl).elim; exact h2u
      · intro j hj; fin_cases j; exact (hj rfl).elim; exact hv1; exact h2v

private lemma abs_eq_pm (x c : ℝ) (h : |x| = c) : x = c ∨ x = -c := by
  rcases le_or_gt 0 x with hx | hx
  · left; rw [abs_of_nonneg hx] at h; exact h
  · right; rw [abs_of_neg hx] at h; linarith

private lemma fin3_exists_third (a b : Fin 3) (hab : a ≠ b) :
    ∃ c : Fin 3, c ≠ a ∧ c ≠ b := by
  fin_cases a <;> fin_cases b
  · exact (hab rfl).elim
  · exact ⟨2, by decide, by decide⟩
  · exact ⟨1, by decide, by decide⟩
  · exact ⟨2, by decide, by decide⟩
  · exact (hab rfl).elim
  · exact ⟨0, by decide, by decide⟩
  · exact ⟨1, by decide, by decide⟩
  · exact ⟨0, by decide, by decide⟩
  · exact (hab rfl).elim

private lemma fin3_trichotomy (a b c j : Fin 3)
    (hab : a ≠ b) (hac : a ≠ c) (hbc : b ≠ c) :
    j = a ∨ j = b ∨ j = c := by
  have ha : a.val < 3 := a.isLt
  have hb : b.val < 3 := b.isLt
  have hc : c.val < 3 := c.isLt
  have hj : j.val < 3 := j.isLt
  have h1 : a.val ≠ b.val := fun h => hab (Fin.ext h)
  have h2 : a.val ≠ c.val := fun h => hac (Fin.ext h)
  have h3 : b.val ≠ c.val := fun h => hbc (Fin.ext h)
  have hor : j.val = a.val ∨ j.val = b.val ∨ j.val = c.val := by omega
  rcases hor with h | h | h
  · left; exact Fin.ext h
  · right; left; exact Fin.ext h
  · right; right; exact Fin.ext h

private lemma fin3_sum_perm (a b c : Fin 3)
    (hab : a ≠ b) (hac : a ≠ c) (hbc : b ≠ c) (g : Fin 3 → ℝ) :
    (∑ j : Fin 3, g j) = g a + g b + g c := by
  have hS : (Finset.univ : Finset (Fin 3)) = {a, b, c} := by
    ext j
    simp only [Finset.mem_univ, Finset.mem_insert, Finset.mem_singleton, true_iff]
    exact fin3_trichotomy a b c j hab hac hbc
  rw [hS, Finset.sum_insert, Finset.sum_insert, Finset.sum_singleton]
  · ring
  · simp [hbc]
  · simp [hab, hac]

private lemma sum_mul_sq_le_card_mul_sum_sq {ι : Type*} (s : Finset ι) (a b : ι → ℝ) :
    (∑ i ∈ s, a i * b i) ^ 2 ≤ (∑ i ∈ s, a i ^ 2) * (∑ i ∈ s, b i ^ 2) := by
  have h0 : 0 ≤ ∑ i ∈ s, ∑ j ∈ s, (a i * b j - a j * b i) ^ 2 :=
    Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ => sq_nonneg _
  have hid : ∑ i ∈ s, ∑ j ∈ s, (a i * b j - a j * b i) ^ 2 =
      2 * ((∑ i ∈ s, a i ^ 2) * (∑ j ∈ s, b j ^ 2) - (∑ i ∈ s, a i * b i) ^ 2) := by
    have hexp : ∀ i ∈ s, ∑ j ∈ s, (a i * b j - a j * b i) ^ 2 =
        a i ^ 2 * (∑ j ∈ s, b j ^ 2) - 2 * (a i * b i) * (∑ j ∈ s, a j * b j) +
        b i ^ 2 * (∑ j ∈ s, a j ^ 2) := by
      intro i _
      calc ∑ j ∈ s, (a i * b j - a j * b i) ^ 2
          = ∑ j ∈ s, (a i ^ 2 * b j ^ 2 - 2 * (a i * b i) * (a j * b j) + b i ^ 2 * a j ^ 2) :=
            Finset.sum_congr rfl fun j _ => by ring
        _ = _ := by
            rw [Finset.sum_add_distrib, Finset.sum_sub_distrib,
                ← Finset.mul_sum, ← Finset.mul_sum, ← Finset.mul_sum]
    rw [Finset.sum_congr rfl hexp, Finset.sum_add_distrib, Finset.sum_sub_distrib,
        ← Finset.sum_mul, ← Finset.sum_mul, ← Finset.sum_mul, ← Finset.mul_sum]
    ring
  linarith

/-! ### Main Theorems (Exact Match to `FlatOrthO3Spec.lean`) -/

/-- `Q3` is orthogonal (`Q3 * Q3ᵀ = 1 ∧ Q3ᵀ * Q3 = 1`). -/
theorem Q3_orthogonal : Q3 * Q3ᵀ = 1 ∧ Q3ᵀ * Q3 = 1 := by
  constructor
  · ext i j
    fin_cases i <;> fin_cases j <;>
      simp [Q3, Matrix.mul_apply, Matrix.transpose_apply, Fin.sum_univ_three] <;>
      norm_num
  · ext i j
    fin_cases i <;> fin_cases j <;>
      simp [Q3, Matrix.mul_apply, Matrix.transpose_apply, Fin.sum_univ_three] <;>
      norm_num

/-- `Q3` is symmetric (`Q3ᵀ = Q3`) and involutive (`Q3 * Q3 = 1`). -/
theorem Q3_symmetric_involutive : Q3ᵀ = Q3 ∧ Q3 * Q3 = 1 := by
  have hsym : Q3ᵀ = Q3 := by
    ext i j
    fin_cases i <;> fin_cases j <;> simp [Q3, Matrix.transpose_apply]
  refine ⟨hsym, ?_⟩
  have h := Q3_orthogonal.1
  rwa [hsym] at h

/-- Householder operator identity: `(Q3 *ᵥ x) i = x i - (2/3) * (x 0 + x 1 + x 2)`. -/
theorem Q3_householder_action (x : Fin 3 → ℝ) (i : Fin 3) :
    (Q3.mulVec x) i = x i - (2 / 3 : ℝ) * (x 0 + x 1 + x 2) := by
  fin_cases i <;>
    simp [Q3, Matrix.mulVec, dotProduct, Fin.sum_univ_three] <;>
    ring

/-- Entrywise coherence of `Q3` is at most `2/3` and attains `2/3`. -/
theorem Q3_entry_bound :
    (∀ i j : Fin 3, |Q3 i j| ≤ 2 / 3) ∧ (∃ i j : Fin 3, |Q3 i j| = 2 / 3) := by
  constructor
  · intro i j
    fin_cases i <;> fin_cases j <;> simp [Q3] <;> norm_num
  · exact ⟨0, 1, by simp [Q3]; norm_num⟩

/-- Stronger Stiefel lower bound: any two orthonormal vectors in `ℝ^3` have max entry `≥ 2/3`. -/
theorem minimax_two_orthonormal_vec3 (u v : Fin 3 → ℝ) (M : ℝ)
    (hu : ∑ j : Fin 3, u j ^ 2 = 1)
    (hv : ∑ j : Fin 3, v j ^ 2 = 1)
    (huv : ∑ j : Fin 3, u j * v j = 0)
    (huM : ∀ j : Fin 3, |u j| ≤ M)
    (hvM : ∀ j : Fin 3, |v j| ≤ M) :
    (2 / 3 : ℝ) ≤ M := by
  rw [Fin.sum_univ_three] at hu hv huv
  have hxn : |u 0| ^ 2 + |u 1| ^ 2 + |u 2| ^ 2 = 1 := by simpa [sq_abs] using hu
  have hyn : |v 0| ^ 2 + |v 1| ^ 2 + |v 2| ^ 2 = 1 := by simpa [sq_abs] using hv
  have hcases := three_terms_sum_zero_abs_eq (u 0 * v 0) (u 1 * v 1) (u 2 * v 2) huv
  simp only [abs_mul] at hcases
  rcases hcases with h0 | h1 | h2
  · exact two_vec_core |u 0| |u 1| |u 2| |v 0| |v 1| |v 2| M
      (abs_nonneg _) (abs_nonneg _) (abs_nonneg _)
      (abs_nonneg _) (abs_nonneg _) (abs_nonneg _)
      (huM 0) (huM 1) (huM 2) (hvM 0) (hvM 1) (hvM 2) hxn hyn h0
  · exact two_vec_core |u 1| |u 0| |u 2| |v 1| |v 0| |v 2| M
      (abs_nonneg _) (abs_nonneg _) (abs_nonneg _)
      (abs_nonneg _) (abs_nonneg _) (abs_nonneg _)
      (huM 1) (huM 0) (huM 2) (hvM 1) (hvM 0) (hvM 2) (by linarith) (by linarith) h1
  · exact two_vec_core |u 2| |u 0| |u 1| |v 2| |v 0| |v 1| M
      (abs_nonneg _) (abs_nonneg _) (abs_nonneg _)
      (abs_nonneg _) (abs_nonneg _) (abs_nonneg _)
      (huM 2) (huM 0) (huM 1) (hvM 2) (hvM 0) (hvM 1) (by linarith) (by linarith) h2

/-- Exact minimax coherence lower bound on `O(3)`: every `Q` with `Q * Qᵀ = 1` has `max |Q_ij| ≥ 2/3`. -/
theorem minimax_flat_orth_O3 (Q : Matrix (Fin 3) (Fin 3) ℝ) (M : ℝ)
    (hQ : Q * Qᵀ = 1)
    (hM : ∀ i j : Fin 3, |Q i j| ≤ M) :
    (2 / 3 : ℝ) ≤ M :=
  minimax_two_orthonormal_vec3 (Q 0) (Q 1) M
    (row_norm_sq_of_orth Q hQ 0)
    (row_norm_sq_of_orth Q hQ 1)
    (row_orth_of_orth Q hQ (by decide))
    (hM 0) (hM 1)

/-- Existential form: every `Q ∈ O(3)` has at least one entry with `|Q i j| ≥ 2/3`. -/
theorem minimax_flat_orth_O3_exists_entry (Q : Matrix (Fin 3) (Fin 3) ℝ)
    (hQ : Q * Qᵀ = 1) :
    ∃ i j : Fin 3, (2 / 3 : ℝ) ≤ |Q i j| := by
  by_contra h
  push Not at h
  let M : ℝ :=
    max (max (max |Q 0 0| |Q 0 1|) (max |Q 0 2| |Q 1 0|))
      (max (max (max |Q 1 1| |Q 1 2|) (max |Q 2 0| |Q 2 1|)) |Q 2 2|)
  have hMlt : M < 2 / 3 := by
    simp only [M, max_lt_iff]
    exact ⟨⟨⟨h 0 0, h 0 1⟩, ⟨h 0 2, h 1 0⟩⟩, ⟨⟨⟨h 1 1, h 1 2⟩, ⟨h 2 0, h 2 1⟩⟩, h 2 2⟩⟩
  have hMle : ∀ i j : Fin 3, |Q i j| ≤ M := by
    intro i j
    fin_cases i <;> fin_cases j <;> simp only [M] <;>
      first
      | exact le_trans (le_max_left _ _) (le_trans (le_max_left _ _) (le_max_left _ _))
      | exact le_trans (le_max_right _ _) (le_trans (le_max_left _ _) (le_max_left _ _))
      | exact le_trans (le_max_left _ _) (le_trans (le_max_right _ _) (le_max_left _ _))
      | exact le_trans (le_max_right _ _) (le_trans (le_max_right _ _) (le_max_left _ _))
      | exact le_trans (le_max_left _ _) (le_trans (le_max_left _ _) (le_trans (le_max_left _ _) (le_max_right _ _)))
      | exact le_trans (le_max_right _ _) (le_trans (le_max_left _ _) (le_trans (le_max_left _ _) (le_max_right _ _)))
      | exact le_trans (le_max_left _ _) (le_trans (le_max_right _ _) (le_trans (le_max_left _ _) (le_max_right _ _)))
      | exact le_trans (le_max_right _ _) (le_trans (le_max_right _ _) (le_trans (le_max_left _ _) (le_max_right _ _)))
      | exact le_trans (le_max_right _ _) (le_max_right _ _)
  have hge := minimax_flat_orth_O3 Q M hQ hMle
  linarith

/-- Exact uniqueness: every minimax-optimal `Q ∈ O(3)` (`|Q i j| ≤ 2/3`) equals `Q3` up to
    row permutation and row/column sign flips. -/
theorem minimax_flat_orth_O3_unique (Q : Matrix (Fin 3) (Fin 3) ℝ)
    (hQ : Q * Qᵀ = 1)
    (hM : ∀ i j : Fin 3, |Q i j| ≤ 2 / 3) :
    ∃ (σ : Equiv.Perm (Fin 3)) (s t : Fin 3 → ℝ),
      (∀ i : Fin 3, s i = 1 ∨ s i = -1) ∧
      (∀ j : Fin 3, t j = 1 ∨ t j = -1) ∧
      ∀ i j : Fin 3, Q i j = s i * t j * Q3 (σ i) j := by
  obtain ⟨a0, a1, h01, ⟨ha0, ha0_oth⟩, ⟨ha1, ha1_oth⟩⟩ :=
    pair_small_pos (Q 0) (Q 1)
      (row_norm_sq_of_orth Q hQ 0) (row_norm_sq_of_orth Q hQ 1)
      (row_orth_of_orth Q hQ (by decide)) (hM 0) (hM 1)
  obtain ⟨a0', a2, h02', ⟨ha0', _⟩, ⟨ha2, ha2_oth⟩⟩ :=
    pair_small_pos (Q 0) (Q 2)
      (row_norm_sq_of_orth Q hQ 0) (row_norm_sq_of_orth Q hQ 2)
      (row_orth_of_orth Q hQ (by decide)) (hM 0) (hM 2)
  obtain ⟨a1', a2', h12', ⟨ha1', _⟩, ⟨ha2', _⟩⟩ :=
    pair_small_pos (Q 1) (Q 2)
      (row_norm_sq_of_orth Q hQ 1) (row_norm_sq_of_orth Q hQ 2)
      (row_orth_of_orth Q hQ (by decide)) (hM 1) (hM 2)
  have ha0_eq : a0' = a0 := by
    by_contra hne; have := ha0_oth a0' hne; linarith
  have ha1_eq : a1' = a1 := by
    by_contra hne; have := ha1_oth a1' hne; linarith
  have ha2_eq : a2' = a2 := by
    by_contra hne; have := ha2_oth a2' hne; linarith
  subst ha0_eq ha1_eq ha2_eq
  let f : Fin 3 → Fin 3 := fun i => if i = 0 then a0' else if i = 1 then a1' else a2'
  have hf_inj : Function.Injective f := by
    intro i k hik
    fin_cases i <;> fin_cases k <;> simp [f] at hik ⊢
    · exact (h01 hik).elim
    · exact (h02' hik).elim
    · exact (h01 hik.symm).elim
    · exact (h12' hik).elim
    · exact (h02' hik.symm).elim
    · exact (h12' hik.symm).elim
  let σ : Equiv.Perm (Fin 3) := Equiv.ofBijective f ((Finite.injective_iff_bijective).mp hf_inj)
  have hσ_small : ∀ i : Fin 3, |Q i (σ i)| = 1 / 3 := by
    intro i
    fin_cases i
    · simpa [σ, f] using ha0
    · simpa [σ, f] using ha1
    · simpa [σ, f] using ha2
  have hσ_big : ∀ i j : Fin 3, j ≠ σ i → |Q i j| = 2 / 3 := by
    intro i j hj
    fin_cases i
    · exact ha0_oth j (by simpa [σ, f] using hj)
    · exact ha1_oth j (by simpa [σ, f] using hj)
    · exact ha2_oth j (by simpa [σ, f] using hj)
  let t : Fin 3 → ℝ := fun j => if j = σ 0 then 3 * Q 0 j else -(3 / 2) * Q 0 j
  let s : Fin 3 → ℝ := fun i => 3 * Q i (σ i) * t (σ i)
  have ht_pm : ∀ j : Fin 3, t j = 1 ∨ t j = -1 := by
    intro j
    by_cases hj : j = σ 0
    · simp only [t, hj, ↓reduceIte]
      rcases abs_eq_pm (Q 0 (σ 0)) (1 / 3) (hσ_small 0) with h | h <;> [left; right] <;> linarith
    · simp only [t, hj, ↓reduceIte]
      rcases abs_eq_pm (Q 0 j) (2 / 3) (hσ_big 0 j hj) with h | h <;> [right; left] <;> linarith
  have ht_sq : ∀ j : Fin 3, t j ^ 2 = 1 := by
    intro j; rcases ht_pm j with h | h <;> rw [h] <;> norm_num
  have hs_pm : ∀ i : Fin 3, s i = 1 ∨ s i = -1 := by
    intro i
    have hq := abs_eq_pm (Q i (σ i)) (1 / 3) (hσ_small i)
    have ht := ht_pm (σ i)
    rcases hq with hq | hq <;> rcases ht with ht | ht <;> simp only [s, hq, ht] <;>
      [left; right; right; left] <;> norm_num
  have hs_sq : ∀ i : Fin 3, s i ^ 2 = 1 := by
    intro i; rcases hs_pm i with h | h <;> rw [h] <;> norm_num
  have hs0 : s 0 = 1 := by
    simp only [s, t, ↓reduceIte]
    rcases abs_eq_pm (Q 0 (σ 0)) (1 / 3) (hσ_small 0) with h | h <;> rw [h] <;> norm_num
  have hrow0 : ∀ j : Fin 3, s 0 * t j * Q 0 j = Q3 (σ 0) j := by
    intro j
    rw [hs0, one_mul]
    by_cases hj : j = σ 0
    · rw [hj]
      simp only [t, ↓reduceIte, Q3]
      rcases abs_eq_pm (Q 0 (σ 0)) (1 / 3) (hσ_small 0) with h | h <;> rw [h] <;> norm_num
    · have hne : σ 0 ≠ j := Ne.symm hj
      simp only [t, hj, hne, ↓reduceIte, Q3]
      rcases abs_eq_pm (Q 0 j) (2 / 3) (hσ_big 0 j hj) with h | h <;> rw [h] <;> norm_num
  have hdiag : ∀ i : Fin 3, s i * t (σ i) * Q i (σ i) = 1 / 3 := by
    intro i
    have h1 : s i * t (σ i) * Q i (σ i) = 3 * Q i (σ i) ^ 2 * t (σ i) ^ 2 := by
      simp only [s]; ring
    rw [h1, ht_sq]
    rcases abs_eq_pm (Q i (σ i)) (1 / 3) (hσ_small i) with h | h <;> rw [h] <;> norm_num
  have hR_eq : ∀ i j : Fin 3, s i * t j * Q i j = Q3 (σ i) j := by
    intro i
    by_cases hi0 : i = 0
    · subst hi0; exact hrow0
    · have hσi0 : σ i ≠ σ 0 := fun h => hi0 (σ.injective h)
      have horth : ∑ j : Fin 3, Q3 (σ 0) j * (s i * t j * Q i j) = 0 := by
        have hstep : ∑ j : Fin 3, Q3 (σ 0) j * (s i * t j * Q i j) =
            s 0 * s i * ∑ j : Fin 3, Q 0 j * Q i j := by
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun j _ => ?_
          rw [← hrow0 j]
          have ht2 := ht_sq j
          calc (s 0 * t j * Q 0 j) * (s i * t j * Q i j)
              = s 0 * s i * (Q 0 j * Q i j) * (t j ^ 2) := by ring
            _ = s 0 * s i * (Q 0 j * Q i j) := by rw [ht2, mul_one]
        rw [hstep, row_orth_of_orth Q hQ (Ne.symm hi0), mul_zero]
      obtain ⟨c, hc0, hci⟩ := fin3_exists_third (σ 0) (σ i) (Ne.symm hσi0)
      rw [fin3_sum_perm (σ 0) (σ i) c (Ne.symm hσi0) (Ne.symm hc0) (Ne.symm hci)] at horth
      have hq3_0 : Q3 (σ 0) (σ 0) = 1 / 3 := by simp [Q3]
      have hq3_i : Q3 (σ 0) (σ i) = -(2 / 3 : ℝ) := by simp [Q3, Ne.symm hσi0]
      have hq3_c : Q3 (σ 0) c = -(2 / 3 : ℝ) := by simp [Q3, Ne.symm hc0]
      rw [hq3_0, hq3_i, hq3_c, hdiag i] at horth
      have hr0_abs : |s i * t (σ 0) * Q i (σ 0)| = 2 / 3 := by
        rw [abs_mul, abs_mul, hσ_big i (σ 0) (Ne.symm hσi0)]
        have hs1 : |s i| = 1 := by rcases hs_pm i with h | h <;> rw [h] <;> norm_num
        have ht1 : |t (σ 0)| = 1 := by rcases ht_pm (σ 0) with h | h <;> rw [h] <;> norm_num
        rw [hs1, ht1]; norm_num
      have hrc_abs : |s i * t c * Q i c| = 2 / 3 := by
        rw [abs_mul, abs_mul, hσ_big i c hci]
        have hs1 : |s i| = 1 := by rcases hs_pm i with h | h <;> rw [h] <;> norm_num
        have ht1 : |t c| = 1 := by rcases ht_pm c with h | h <;> rw [h] <;> norm_num
        rw [hs1, ht1]; norm_num
      have hr0_eq : s i * t (σ 0) * Q i (σ 0) = -(2 / 3 : ℝ) := by
        rcases abs_eq_pm _ _ hr0_abs with h1 | h1 <;>
        rcases abs_eq_pm _ _ hrc_abs with h2 | h2 <;> linarith
      have hrc_eq : s i * t c * Q i c = -(2 / 3 : ℝ) := by
        rcases abs_eq_pm _ _ hr0_abs with h1 | h1 <;>
        rcases abs_eq_pm _ _ hrc_abs with h2 | h2 <;> linarith
      intro j
      rcases fin3_trichotomy (σ 0) (σ i) c j (Ne.symm hσi0) (Ne.symm hc0) (Ne.symm hci) with
        hj | hj | hj
      · rw [hj, hr0_eq]; simp [Q3, hσi0]
      · rw [hj, hdiag i]; simp [Q3]
      · rw [hj, hrc_eq]; simp [Q3, Ne.symm hci]
  refine ⟨σ, s, t, hs_pm, ht_pm, ?_⟩
  intro i j
  have h := hR_eq i j
  calc Q i j = (s i ^ 2) * (t j ^ 2) * Q i j := by rw [hs_sq i, ht_sq j]; ring
    _ = s i * t j * (s i * t j * Q i j) := by ring
    _ = s i * t j * Q3 (σ i) j := by rw [h]

/-- Factorized rotation orthogonality: if `Q * Qᵀ = 1`, `H * Hᵀ = 1`, and `S q ^ 2 = 1`,
    then `factorizedRot Q H S` is row-orthonormal (`R * Rᵀ = 1`). -/
theorem factorizedRot_orthogonal {n : ℕ}
    (Q : Matrix (Fin 3) (Fin 3) ℝ)
    (H : Matrix (Fin n) (Fin n) ℝ)
    (S : Fin 3 × Fin n → ℝ)
    (hQ : Q * Qᵀ = 1)
    (hH : H * Hᵀ = 1)
    (hS : ∀ q : Fin 3 × Fin n, S q ^ 2 = 1) :
    factorizedRot Q H S * (factorizedRot Q H S)ᵀ = 1 := by
  ext p r
  simp only [Matrix.mul_apply, Matrix.transpose_apply, factorizedRot, Matrix.one_apply]
  have hfact : ∀ q : Fin 3 × Fin n,
      (Q p.1 q.1 * H p.2 q.2 * S q) * (Q r.1 q.1 * H r.2 q.2 * S q) =
        (Q p.1 q.1 * Q r.1 q.1) * (H p.2 q.2 * H r.2 q.2) := by
    intro q
    calc (Q p.1 q.1 * H p.2 q.2 * S q) * (Q r.1 q.1 * H r.2 q.2 * S q)
        = (Q p.1 q.1 * Q r.1 q.1) * (H p.2 q.2 * H r.2 q.2) * (S q ^ 2) := by ring
      _ = (Q p.1 q.1 * Q r.1 q.1) * (H p.2 q.2 * H r.2 q.2) := by rw [hS q, mul_one]
  simp_rw [hfact]
  rw [Fintype.sum_prod_type]
  have hQpr : ∑ j : Fin 3, Q p.1 j * Q r.1 j = if p.1 = r.1 then 1 else 0 :=
    row_dot_eq_of_orth Q hQ p.1 r.1
  have hHpr : ∑ b : Fin n, H p.2 b * H r.2 b = if p.2 = r.2 then 1 else 0 := by
    have h := congr_fun (congr_fun hH p.2) r.2
    simpa [Matrix.mul_apply, Matrix.transpose_apply, Matrix.one_apply] using h
  calc ∑ j : Fin 3, ∑ b : Fin n, (Q p.1 j * Q r.1 j) * (H p.2 b * H r.2 b)
      = ∑ j : Fin 3, (Q p.1 j * Q r.1 j) * ∑ b : Fin n, H p.2 b * H r.2 b := by
          refine Finset.sum_congr rfl fun j _ => (Finset.mul_sum ..).symm
    _ = (∑ j : Fin 3, Q p.1 j * Q r.1 j) * (∑ b : Fin n, H p.2 b * H r.2 b) :=
          (Finset.sum_mul ..).symm
    _ = (if p.1 = r.1 then (1 : ℝ) else 0) * (if p.2 = r.2 then (1 : ℝ) else 0) := by
          rw [hQpr, hHpr]
    _ = if p = r then (1 : ℝ) else 0 := by
          rcases p with ⟨p1, p2⟩
          rcases r with ⟨r1, r2⟩
          by_cases h1 : p1 = r1 <;> by_cases h2 : p2 = r2 <;> simp [h1, h2]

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
    (∃ p q : Fin 3 × Fin n, |factorizedRot Q3 H S p q| = (2 / 3 : ℝ) * c) := by
  let a0 : Fin n := ⟨0, hn⟩
  refine ⟨?_, ?_, ?_⟩
  · intro Q M hQ hM
    obtain ⟨i, j, hij⟩ := minimax_flat_orth_O3_exists_entry Q hQ
    have hle := hM (i, a0) (j, a0)
    simp only [factorizedRot, abs_mul, hH a0 a0, hS (j, a0), mul_one] at hle
    have hmul : (2 / 3 : ℝ) * c ≤ |Q i j| * c := mul_le_mul_of_nonneg_right hij hc
    linarith
  · intro p q
    simp only [factorizedRot, abs_mul, hH p.2 q.2, hS q, mul_one]
    exact mul_le_mul_of_nonneg_right (Q3_entry_bound.1 p.1 q.1) hc
  · obtain ⟨i, j, hij⟩ := Q3_entry_bound.2
    refine ⟨(i, a0), (j, a0), ?_⟩
    simp only [factorizedRot, abs_mul, hij, hH a0 a0, hS (j, a0), mul_one]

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
    ((factorizedRot Q3 H S).mulVec x p) ^ 2 ≤ (4 / 9 : ℝ) * c ^ 2 * (T.card : ℝ) := by
  have hmul : (factorizedRot Q3 H S).mulVec x p =
      ∑ q ∈ T, factorizedRot Q3 H S p q * x q := by
    simp only [Matrix.mulVec, dotProduct]
    symm
    refine Finset.sum_subset (Finset.subset_univ T) ?_
    intro q _ hq
    rw [hsupp q hq, mul_zero]
  have hnormT : ∑ q ∈ T, x q ^ 2 = 1 := by
    rw [← hnorm]
    refine Finset.sum_subset (Finset.subset_univ T) ?_
    intro q _ hq
    rw [hsupp q hq]; norm_num
  have hcs := sum_mul_sq_le_card_mul_sum_sq T (fun q => factorizedRot Q3 H S p q) x
  rw [hnormT, mul_one] at hcs
  have hentry : ∀ q ∈ T, (factorizedRot Q3 H S p q) ^ 2 ≤ (4 / 9 : ℝ) * c ^ 2 := by
    intro q _
    have habs : |factorizedRot Q3 H S p q| ≤ (2 / 3 : ℝ) * c := by
      simp only [factorizedRot, abs_mul, hH p.2 q.2, hS q, mul_one]
      exact mul_le_mul_of_nonneg_right (Q3_entry_bound.1 p.1 q.1) hc
    have hsq : |factorizedRot Q3 H S p q| ^ 2 ≤ ((2 / 3 : ℝ) * c) ^ 2 :=
      pow_le_pow_left₀ (abs_nonneg _) habs 2
    rw [sq_abs] at hsq
    have hr : ((2 / 3 : ℝ) * c) ^ 2 = (4 / 9 : ℝ) * c ^ 2 := by ring
    linarith
  have hsum_bound : ∑ q ∈ T, (factorizedRot Q3 H S p q) ^ 2 ≤ (4 / 9 : ℝ) * c ^ 2 * (T.card : ℝ) := by
    calc ∑ q ∈ T, (factorizedRot Q3 H S p q) ^ 2
        ≤ ∑ _q ∈ T, ((4 / 9 : ℝ) * c ^ 2) := Finset.sum_le_sum hentry
      _ = (T.card : ℝ) * ((4 / 9 : ℝ) * c ^ 2) := by
            rw [Finset.sum_const, nsmul_eq_mul]
      _ = (4 / 9 : ℝ) * c ^ 2 * (T.card : ℝ) := by ring
  rw [hmul]
  exact le_trans hcs hsum_bound
