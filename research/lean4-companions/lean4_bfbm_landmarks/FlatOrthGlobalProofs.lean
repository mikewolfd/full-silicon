/-
  FlatOrthGlobalProofs.lean
  =========================
  Pure-kernel Lean 4.36 machine-checked proofs for all 7 frozen theorems in
  `FlatOrthGlobalSpec.lean` (fs-bfbm Item 6a):
    1. `minimax_two_orthonormal_five_41_split`: exact `(4, 1)` sign-split bound `4 ≤ 13 * M^2`
       on `V_2(ℝ^5)` via rearrangement + zero-sqrt polynomial SOS identity.
    2. `minimax_two_orthonormal_five_41_attained`: exact witness attaining `2 / √13`.
    3. `o5_no_zero_below_two_div_sqrt13`: zero-entry obstruction `4 ≤ 13 * M^2` on `O(5)` via
       4-row balanced-sign pigeonhole on 3 antipodal pairs.
    4. `minimax_flat_orth_O5_exact`: **EXACT GLOBAL MINIMAX COHERENCE `μ*(O(5)) = 6/11`**,
       closing the open interval `(1/2, 6/11]` completely via Star sign classification +
       elementary zero-sqrt two-curve dichotomy (`ε ≥ 2/11` row-sum bound vs. `ε < 2/11`
       two-column orthogonality bound).
    5. `Q5_circ_orthogonal_and_flat`: exact rational attainment by `Q5_circ ∈ O(5)`.
    6. `minimax_flat_orth_O5_unique`: **EXACT GLOBAL UNIQUENESS** of `Q5_circ` up to signed
       row and column permutations.
    7. `minimax_flat_orth_odd_strict_gt_stiefel`: **UNIVERSAL ALL-ODD-`r ≥ 5` STRICT GAP**
       `2 / √(8k + 1) < M` for EVERY `k ≥ 2` and EVERY `Q ∈ O(2k + 1)`, proved via exact
       equality rigidity `A^2 = (8k + 1) I`, determinant squareness, and idempotent projector
       trace integrality (`m ∣ 3`).

  Zero `sorry`, zero `admit`, zero `native_decide`, zero custom axioms.
-/

import Mathlib.Basic.Real.Basic
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Data.Matrix.Basic
import Mathlib.Data.Matrix.Mul
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.BigOperators.Field
import Mathlib.GroupTheory.Perm.Basic
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
import Mathlib.LinearAlgebra.Trace
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FieldSimp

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

/-! ### Part 0: Elementary Sorting & Rearrangement Helpers on `Fin 3` and `Fin 4` -/

private lemma fin4_cases : ∀ x : Fin 4, x = 0 ∨ x = 1 ∨ x = 2 ∨ x = 3 := by decide
private lemma fin5_cases : ∀ x : Fin 5, x = 0 ∨ x = 1 ∨ x = 2 ∨ x = 3 ∨ x = 4 := by decide

private lemma sq_le_sq_of_nonneg {a b : ℝ} (ha : 0 ≤ a) (hab : a ≤ b) : a ^ 2 ≤ b ^ 2 := by
  have hb : 0 ≤ b := le_trans ha hab
  nlinarith

private lemma lt_of_sq_lt_sq_nonneg {a b : ℝ} (hb : 0 ≤ b) (h : a ^ 2 < b ^ 2) : a < b := by
  by_contra hge
  push Not at hge
  have := sq_le_sq_of_nonneg hb hge
  linarith

private lemma finset_filter_card_add_not {α : Type*} [DecidableEq α] (s : Finset α)
    (p : α → Prop) [DecidablePred p] :
    (s.filter p).card + (s.filter (fun x => ¬ p x)).card = s.card := by
  have hdisj : Disjoint (s.filter p) (s.filter (fun x => ¬ p x)) :=
    Finset.disjoint_filter.mpr fun _ _ h1 h2 => h2 h1
  rw [← Finset.card_union_of_disjoint hdisj, Finset.filter_union_filter_not_eq]

/-- Swap two entries if out of order: any 3 reals can be sorted `a ≤ b ≤ c` preserving
    their sum and sum of squares. -/
private lemma sort3_exists (x0 x1 x2 : ℝ) :
    ∃ a b c : ℝ,
      a ≤ b ∧ b ≤ c ∧
      ({a, b, c} : Finset ℝ) = {x0, x1, x2} ∧
      a + b + c = x0 + x1 + x2 ∧
      a ^ 2 + b ^ 2 + c ^ 2 = x0 ^ 2 + x1 ^ 2 + x2 ^ 2 ∧
      (∀ L U : ℝ, (L ≤ x0 ∧ x0 ≤ U) → (L ≤ x1 ∧ x1 ≤ U) → (L ≤ x2 ∧ x2 ≤ U) →
        (L ≤ a ∧ a ≤ U) ∧ (L ≤ b ∧ b ≤ U) ∧ (L ≤ c ∧ c ≤ U)) := by
  rcases le_total x0 x1 with h01 | h10
  · rcases le_total x1 x2 with h12 | h21
    · exact ⟨x0, x1, x2, h01, h12, rfl, rfl, rfl, fun _ _ h0 h1 h2 => ⟨h0, h1, h2⟩⟩
    · rcases le_total x0 x2 with h02 | h20
      · refine ⟨x0, x2, x1, h02, h21, ?_, by ring, by ring, fun _ _ h0 h1 h2 => ⟨h0, h2, h1⟩⟩
        ext t; simp; tauto
      · refine ⟨x2, x0, x1, h20, h01, ?_, by ring, by ring, fun _ _ h0 h1 h2 => ⟨h2, h0, h1⟩⟩
        ext t; simp; tauto
  · rcases le_total x0 x2 with h02 | h20
    · refine ⟨x1, x0, x2, h10, h02, ?_, by ring, by ring, fun _ _ h0 h1 h2 => ⟨h1, h0, h2⟩⟩
      ext t; simp; tauto
    · rcases le_total x1 x2 with h12 | h21
      · refine ⟨x1, x2, x0, h12, h20, ?_, by ring, by ring, fun _ _ h0 h1 h2 => ⟨h1, h2, h0⟩⟩
        ext t; simp; tauto
      · refine ⟨x2, x1, x0, h21, h10, ?_, by ring, by ring, fun _ _ h0 h1 h2 => ⟨h2, h1, h0⟩⟩
        ext t; simp; tauto

/-- Exact rearrangement lower bound for 3-vectors: given `b, q : Fin 3 → ℝ`, there exist
    permutations `b0 ≤ b1 ≤ b2` of `b` and `q0 ≥ q1 ≥ q2` of `q` with
    `b0*q0 + b1*q1 + b2*q2 ≤ ∑ i, b i * q i`. -/
private lemma rearr3_min (b q : Fin 3 → ℝ) :
    ∃ (σ τ : Equiv.Perm (Fin 3)),
      b (σ 0) ≤ b (σ 1) ∧ b (σ 1) ≤ b (σ 2) ∧
      q (τ 2) ≤ q (τ 1) ∧ q (τ 1) ≤ q (τ 0) ∧
      b (σ 0) * q (τ 0) + b (σ 1) * q (τ 1) + b (σ 2) * q (τ 2) ≤
        ∑ i : Fin 3, b i * q i := by
  -- Helper: sort any `Fin 3 → ℝ` nondecreasingly by a permutation
  have hsort : ∀ f : Fin 3 → ℝ, ∃ π : Equiv.Perm (Fin 3),
      f (π 0) ≤ f (π 1) ∧ f (π 1) ≤ f (π 2) := by
    intro f
    rcases le_total (f 0) (f 1) with h01 | h10
    · rcases le_total (f 1) (f 2) with h12 | h21
      · exact ⟨1, h01, h12⟩
      · rcases le_total (f 0) (f 2) with h02 | h20
        · exact ⟨Equiv.swap 1 2,
            by simp [Equiv.swap_apply_def]; exact h02,
            by simp; exact h21⟩
        · exact ⟨Equiv.swap 0 2 * Equiv.swap 1 2,
            by simp [Equiv.swap_apply_def]; exact h20,
            by simp [Equiv.swap_apply_def]; exact h01⟩
    · rcases le_total (f 0) (f 2) with h02 | h20
      · exact ⟨Equiv.swap 0 1,
          by simp; exact h10,
          by simp [Equiv.swap_apply_def]; exact h02⟩
      · rcases le_total (f 1) (f 2) with h12 | h21
        · exact ⟨Equiv.swap 0 1 * Equiv.swap 1 2,
            by simp [Equiv.swap_apply_def]; exact h12,
            by simp [Equiv.swap_apply_def]; exact h20⟩
        · exact ⟨Equiv.swap 0 2,
            by simp [Equiv.swap_apply_def]; exact h21,
            by simp [Equiv.swap_apply_def]; exact h10⟩
  obtain ⟨σ, hσ01, hσ12⟩ := hsort b
  obtain ⟨τ0, hτ01, hτ12⟩ := hsort (fun i => -q i)
  let τ : Equiv.Perm (Fin 3) := τ0
  have hq01 : q (τ 1) ≤ q (τ 0) := by linarith
  have hq12 : q (τ 2) ≤ q (τ 1) := by linarith
  refine ⟨σ, τ, hσ01, hσ12, hq12, hq01, ?_⟩
  have hsum : ∑ i : Fin 3, b i * q i = ∑ i : Fin 3, b (σ i) * q (σ i) :=
    (Equiv.sum_comp σ (fun i => b i * q i)).symm
  rw [hsum, Fin.sum_univ_three]
  let ρ : Equiv.Perm (Fin 3) := τ.symm * σ
  have hqσ : ∀ i : Fin 3, q (σ i) = q (τ (ρ i)) := fun i => by simp [ρ]
  rw [hqσ 0, hqσ 1, hqσ 2]
  have hne01 : ρ 0 ≠ ρ 1 := fun h => by have := ρ.injective h; simp at this
  have hne02 : ρ 0 ≠ ρ 2 := fun h => by have := ρ.injective h; simp at this
  have hne12 : ρ 1 ≠ ρ 2 := fun h => by have := ρ.injective h; simp at this
  have h3 : ∀ x : Fin 3, x = 0 ∨ x = 1 ∨ x = 2 := by decide
  rcases h3 (ρ 0) with hp0 | hp0 | hp0 <;>
  rcases h3 (ρ 1) with hp1 | hp1 | hp1 <;>
  rcases h3 (ρ 2) with hp2 | hp2 | hp2 <;>
  simp only [hp0, hp1, hp2] at hne01 hne02 hne12 ⊢ <;>
    first
    | exact (hne01 rfl).elim | exact (hne02 rfl).elim | exact (hne12 rfl).elim
    | nlinarith only [hσ01, hσ12, hq01, hq12]

/-- Sort any `Fin 4 → ℝ` nonincreasingly via an explicit permutation `σ : Equiv.Perm (Fin 4)`. -/
private lemma sort4_perm_desc (f : Fin 4 → ℝ) :
    ∃ σ : Equiv.Perm (Fin 4),
      f (σ 3) ≤ f (σ 2) ∧ f (σ 2) ≤ f (σ 1) ∧ f (σ 1) ≤ f (σ 0) := by
  obtain ⟨i0, _, hi0⟩ := Finset.exists_max_image Finset.univ f Finset.univ_nonempty
  let π0 : Equiv.Perm (Fin 4) := Equiv.swap 0 i0
  let g : Fin 3 → ℝ := fun a => f (π0 a.succ)
  have hsort3 : ∃ τ : Equiv.Perm (Fin 3), g (τ 2) ≤ g (τ 1) ∧ g (τ 1) ≤ g (τ 0) := by
    rcases le_total (g 1) (g 0) with h01 | h10
    · rcases le_total (g 2) (g 1) with h12 | h21
      · exact ⟨1, h12, h01⟩
      · rcases le_total (g 2) (g 0) with h02 | h20
        · exact ⟨Equiv.swap 1 2,
            by simp; exact h21,
            by simp [Equiv.swap_apply_def]; exact h02⟩
        · exact ⟨Equiv.swap 0 2 * Equiv.swap 1 2,
            by simp [Equiv.swap_apply_def]; exact h01,
            by simp [Equiv.swap_apply_def]; exact h20⟩
    · rcases le_total (g 2) (g 0) with h02 | h20
      · exact ⟨Equiv.swap 0 1,
          by simp [Equiv.swap_apply_def]; exact h02,
          by simp; exact h10⟩
      · rcases le_total (g 2) (g 1) with h12 | h21
        · exact ⟨Equiv.swap 0 1 * Equiv.swap 1 2,
            by simp [Equiv.swap_apply_def]; exact h20,
            by simp [Equiv.swap_apply_def]; exact h12⟩
        · exact ⟨Equiv.swap 0 2,
            by simp [Equiv.swap_apply_def]; exact h10,
            by simp [Equiv.swap_apply_def]; exact h21⟩
  obtain ⟨τ, hτ21, hτ10⟩ := hsort3
  -- Lift `τ` to `Fin 4` fixing `0`
  let τ4 : Equiv.Perm (Fin 4) :=
    { toFun := fun j => if h : j = 0 then 0 else (τ (j.pred h)).succ
      invFun := fun j => if h : j = 0 then 0 else (τ.symm (j.pred h)).succ
      left_inv := fun j => by
        by_cases h : j = 0
        · simp [h]
        · simp [h]
      right_inv := fun j => by
        by_cases h : j = 0
        · simp [h]
        · simp [h] }
  refine ⟨π0 * τ4, ?_, ?_, ?_⟩
  · simpa [g, τ4] using hτ21
  · simpa [g, τ4] using hτ10
  · have h0 : (π0 * τ4) 0 = i0 := by simp [π0, τ4]
    rw [h0]
    exact hi0 _ (Finset.mem_univ _)

/-- Exact rearrangement lower bound on `Fin 4`: there exist permutations `σ, τ` sorting `x`
    descending and `y` ascending such that `∑ a, x (σ a) * y (τ a) ≤ ∑ a, x a * y a`. -/
private lemma rearr4_min (x y : Fin 4 → ℝ) :
    ∃ (σ τ : Equiv.Perm (Fin 4)),
      x (σ 3) ≤ x (σ 2) ∧ x (σ 2) ≤ x (σ 1) ∧ x (σ 1) ≤ x (σ 0) ∧
      y (τ 0) ≤ y (τ 1) ∧ y (τ 1) ≤ y (τ 2) ∧ y (τ 2) ≤ y (τ 3) ∧
      x (σ 0) * y (τ 0) + x (σ 1) * y (τ 1) + x (σ 2) * y (τ 2) + x (σ 3) * y (τ 3) ≤
        ∑ a : Fin 4, x a * y a := by
  obtain ⟨σ, hx32, hx21, hx10⟩ := sort4_perm_desc x
  obtain ⟨τ, hy32, hy21, hy10⟩ := sort4_perm_desc (fun a => -y a)
  have hy01 : y (τ 0) ≤ y (τ 1) := by linarith
  have hy12 : y (τ 1) ≤ y (τ 2) := by linarith
  have hy23 : y (τ 2) ≤ y (τ 3) := by linarith
  refine ⟨σ, τ, hx32, hx21, hx10, hy01, hy12, hy23, ?_⟩
  have hsum : ∑ a : Fin 4, x a * y a = ∑ a : Fin 4, x (σ a) * y (σ a) :=
    (Equiv.sum_comp σ (fun a => x a * y a)).symm
  rw [hsum, Fin.sum_univ_four]
  -- Minimize `∑ a, x (σ a) * y (π a)` over all `π : Equiv.Perm (Fin 4)` via adjacent swaps
  -- Directly verify by `nlinarith` on `ρ = τ⁻¹ * σ` (24 permutations, instant via `fin_cases`)!
  let ρ : Equiv.Perm (Fin 4) := τ.symm * σ
  have hyσ : ∀ a : Fin 4, y (σ a) = y (τ (ρ a)) := fun a => by simp [ρ]
  rw [hyσ 0, hyσ 1, hyσ 2, hyσ 3]
  -- Pairwise distinctness of `ρ 0, ρ 1, ρ 2, ρ 3`
  have h01 : ρ 0 ≠ ρ 1 := fun h => by have := ρ.injective h; simp at this
  have h02 : ρ 0 ≠ ρ 2 := fun h => by have := ρ.injective h; simp at this
  have h03 : ρ 0 ≠ ρ 3 := fun h => by have := ρ.injective h; simp at this
  have h12 : ρ 1 ≠ ρ 2 := fun h => by have := ρ.injective h; simp at this
  have h13 : ρ 1 ≠ ρ 3 := fun h => by have := ρ.injective h; simp at this
  have h23 : ρ 2 ≠ ρ 3 := fun h => by have := ρ.injective h; simp at this
  have h4 : ∀ x : Fin 4, x = 0 ∨ x = 1 ∨ x = 2 ∨ x = 3 := by decide
  rcases h4 (ρ 0) with hp0 | hp0 | hp0 | hp0 <;>
  rcases h4 (ρ 1) with hp1 | hp1 | hp1 | hp1 <;>
  rcases h4 (ρ 2) with hp2 | hp2 | hp2 | hp2 <;>
  rcases h4 (ρ 3) with hp3 | hp3 | hp3 | hp3 <;>
  simp only [hp0, hp1, hp2, hp3] at h01 h02 h03 h12 h13 h23 ⊢ <;>
    first
    | exact (h01 rfl).elim | exact (h02 rfl).elim | exact (h03 rfl).elim
    | exact (h12 rfl).elim | exact (h13 rfl).elim | exact (h23 rfl).elim
    | nlinarith only [hx32, hx21, hx10, hy01, hy12, hy23]

/-! ### Part 1: Exact `(4, 1)` Sign-Split Bound `4 ≤ 13 * M^2` on `V_2(ℝ^5)` -/

/-- Core 4-box inner-product lemma: if `x, y : Fin 4 → ℝ` lie in `[0, 1]` with
    `∑ x^2 > 9/4` and `∑ y^2 > 9/4`, then `∑ x_a * y_a > 1`. -/
private lemma four_box_dot_gt_one (x y : Fin 4 → ℝ)
    (hx0 : ∀ a, 0 ≤ x a) (hx1 : ∀ a, x a ≤ 1)
    (hy0 : ∀ a, 0 ≤ y a) (hy1 : ∀ a, y a ≤ 1)
    (hxs : (9 / 4 : ℝ) < ∑ a : Fin 4, x a ^ 2)
    (hys : (9 / 4 : ℝ) < ∑ a : Fin 4, y a ^ 2) :
    (1 : ℝ) < ∑ a : Fin 4, x a * y a := by
  obtain ⟨σ, τ, hx32, hx21, hx10, hy01, hy12, hy23, hrearr⟩ := rearr4_min x y
  have hxs' : (9 / 4 : ℝ) < x (σ 0) ^ 2 + x (σ 1) ^ 2 + x (σ 2) ^ 2 + x (σ 3) ^ 2 := by
    have heq : ∑ a : Fin 4, x a ^ 2 = ∑ a : Fin 4, x (σ a) ^ 2 :=
      (Equiv.sum_comp σ (fun a => x a ^ 2)).symm
    rw [heq, Fin.sum_univ_four] at hxs; exact hxs
  have hys' : (9 / 4 : ℝ) < y (τ 0) ^ 2 + y (τ 1) ^ 2 + y (τ 2) ^ 2 + y (τ 3) ^ 2 := by
    have heq : ∑ a : Fin 4, y a ^ 2 = ∑ a : Fin 4, y (τ a) ^ 2 :=
      (Equiv.sum_comp τ (fun a => y a ^ 2)).symm
    rw [heq, Fin.sum_univ_four] at hys; exact hys
  set a0 := x (σ 0); set a1 := x (σ 1); set a2 := x (σ 2); set a3 := x (σ 3)
  set b0 := y (τ 0); set b1 := y (τ 1); set b2 := y (τ 2); set b3 := y (τ 3)
  have ha0_nn : 0 ≤ a0 := hx0 _; have ha1_nn : 0 ≤ a1 := hx0 _
  have ha2_nn : 0 ≤ a2 := hx0 _; have ha3_nn : 0 ≤ a3 := hx0 _
  have hb0_nn : 0 ≤ b0 := hy0 _; have hb1_nn : 0 ≤ b1 := hy0 _
  have hb2_nn : 0 ≤ b2 := hy0 _; have hb3_nn : 0 ≤ b3 := hy0 _
  have ha0_le : a0 ≤ 1 := hx1 _; have ha1_le : a1 ≤ 1 := hx1 _
  have hb2_le : b2 ≤ 1 := hy1 _; have hb3_le : b3 ≤ 1 := hy1 _
  -- Lower bound `a2^2 + a3^2 > 5/4 - a1^2`, `b0^2 + b1^2 > 5/4 - b2^2`, and `p, q > 5/12`
  let p := a1 ^ 2
  let q := b2 ^ 2
  have ha0_sq : a0 ^ 2 ≤ 1 := by nlinarith only [ha0_nn, ha0_le]
  have hb3_sq : b3 ^ 2 ≤ 1 := by nlinarith only [hb3_nn, hb3_le]
  have hp_le : p ≤ 1 := by dsimp only [p]; nlinarith only [ha1_nn, ha1_le]
  have hq_le : q ≤ 1 := by dsimp only [q]; nlinarith only [hb2_nn, hb2_le]
  have ha23 : 5 / 4 - p < a2 ^ 2 + a3 ^ 2 := by dsimp only [p]; linarith
  have hb01 : 5 / 4 - q < b0 ^ 2 + b1 ^ 2 := by dsimp only [q]; linarith
  have ha2_sq : a2 ^ 2 ≤ p := by dsimp only [p]; nlinarith only [ha2_nn, hx21]
  have ha3_sq : a3 ^ 2 ≤ p := by dsimp only [p]; nlinarith only [ha3_nn, hx32, hx21]
  have hb1_sq : b1 ^ 2 ≤ q := by dsimp only [q]; nlinarith only [hb1_nn, hy12]
  have hb0_sq : b0 ^ 2 ≤ q := by dsimp only [q]; nlinarith only [hb0_nn, hy01, hy12]
  have hp_gt : 5 / 12 < p := by linarith
  have hq_gt : 5 / 12 < q := by linarith
  -- `∑ x * y ≥ A + B` where `A = a1 * (b0 + b1)`, `B = b2 * (a2 + a3)`
  let A := a1 * (b0 + b1)
  let B := b2 * (a2 + a3)
  have hAB_le : A + B ≤ a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3 := by
    have h1 : a1 * b0 ≤ a0 * b0 := mul_le_mul_of_nonneg_right hx10 hb0_nn
    have h2 : a3 * b2 ≤ a3 * b3 := mul_le_mul_of_nonneg_left hy23 ha3_nn
    dsimp only [A, B]; linarith
  have hA_nn : 0 ≤ A := by dsimp only [A]; positivity
  have hB_nn : 0 ≤ B := by dsimp only [B]; positivity
  have hA_sq : p * (5 / 4 - q) < A ^ 2 := by
    have h1 : b0 ^ 2 + b1 ^ 2 ≤ (b0 + b1) ^ 2 := by nlinarith only [hb0_nn, hb1_nn]
    have hp_pos : 0 < p := by linarith
    have hAeq : A ^ 2 = p * (b0 + b1) ^ 2 := by dsimp only [A, p]; ring
    rw [hAeq]
    exact mul_lt_mul_of_pos_left (lt_of_lt_of_le hb01 h1) hp_pos
  have hB_sq : q * (5 / 4 - p) < B ^ 2 := by
    have h1 : a2 ^ 2 + a3 ^ 2 ≤ (a2 + a3) ^ 2 := by nlinarith only [ha2_nn, ha3_nn]
    have hq_pos : 0 < q := by linarith
    have hBeq : B ^ 2 = q * (a2 + a3) ^ 2 := by dsimp only [B, q]; ring
    rw [hBeq]
    exact mul_lt_mul_of_pos_left (lt_of_lt_of_le ha23 h1) hq_pos
  -- Prove `1 < A + B` via the exact SOS identity (zero square roots!)
  have hAB_gt : 1 < A + B := by
    by_contra hle
    push Not at hle
    have hAB_sq : A ^ 2 + B ^ 2 + 2 * A * B ≤ 1 := by nlinarith only [hA_nn, hB_nn, hle]
    have h4AB : 4 * A ^ 2 * B ^ 2 ≤ (1 - (A ^ 2 + B ^ 2)) ^ 2 := by
      have h2ab_nn : 0 ≤ 2 * A * B := by positivity
      have h2ab_le : 2 * A * B ≤ 1 - (A ^ 2 + B ^ 2) := by linarith
      nlinarith only [h2ab_nn, h2ab_le]
    have hpq_pos1 : 0 < p * (5 / 4 - q) := mul_pos (by linarith) (by linarith)
    have hpq_pos2 : 0 < q * (5 / 4 - p) := mul_pos (by linarith) (by linarith)
    have hprod_lt : 4 * (p * (5 / 4 - q)) * (q * (5 / 4 - p)) < 4 * A ^ 2 * B ^ 2 := by
      have h1 := mul_lt_mul'' hA_sq hB_sq (le_of_lt hpq_pos1) (le_of_lt hpq_pos2)
      linarith
    have hrem_nn : 0 ≤ 1 - (A ^ 2 + B ^ 2) := by nlinarith only [hA_nn, hB_nn, hAB_sq]
    have hrem_lt : 1 - (A ^ 2 + B ^ 2) < 1 - (p * (5 / 4 - q) + q * (5 / 4 - p)) := by linarith
    have hrem_sq : (1 - (A ^ 2 + B ^ 2)) ^ 2 < (1 - (p * (5 / 4 - q) + q * (5 / 4 - p))) ^ 2 := by
      nlinarith only [hrem_nn, hrem_lt]
    -- Exact polynomial SOS identity:
    have hsos :
        4 * (p * (5 / 4 - q)) * (q * (5 / 4 - p)) -
          (1 - (p * (5 / 4 - q) + q * (5 / 4 - p))) ^ 2 =
        (1 - p) * (3 / 2 - 2 * (1 - p)) + (1 - q) * (3 / 2 - 2 * (1 - q)) +
          (7 / 16) * (p - q) ^ 2 := by ring
    have h1p : 0 ≤ (1 - p) * (3 / 2 - 2 * (1 - p)) := mul_nonneg (by linarith) (by linarith)
    have h1q : 0 ≤ (1 - q) * (3 / 2 - 2 * (1 - q)) := mul_nonneg (by linarith) (by linarith)
    have hsq : 0 ≤ (7 / 16 : ℝ) * (p - q) ^ 2 := by positivity
    linarith
  linarith

/-- Sharp `(4, 1)` sign-split bound on `V_2(ℝ^5)`. -/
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
    (4 : ℝ) ≤ 13 * M ^ 2 := by
  by_contra hlt
  push Not at hlt
  have hM0 : 0 ≤ M := le_trans (abs_nonneg (u 0)) (huM 0)
  have hMpos : 0 < M := by
    by_contra hle; push Not at hle
    have hMz : M = 0 := le_antisymm hle hM0
    have hz : ∑ j : Fin 5, u j ^ 2 = 0 := Finset.sum_eq_zero fun j _ => by
      have : |u j| = 0 := le_antisymm (by linarith [huM j]) (abs_nonneg _)
      rw [abs_eq_zero.mp this]; norm_num
    linarith
  have hMsq_pos : 0 < M ^ 2 := sq_pos_of_pos hMpos
  have hScard_cases : S.card = 0 ∨ S.card = 1 := by omega
  rcases hScard_cases with hS0 | hS1
  · -- `S = ∅`, so `T = univ` and `∑ |u j| * |v j| = 0`: disjoint supports on `Fin 5` force one `≤ 2`
    have hSempty : S = ∅ := Finset.card_eq_zero.mp hS0
    have hTuniv : T = Finset.univ := by rw [hSempty, Finset.empty_union] at hcov; exact hcov
    rw [hSempty, Finset.sum_empty, hTuniv] at heq
    have hprod0 : ∀ j : Fin 5, |u j| * |v j| = 0 := fun j =>
      (Finset.sum_eq_zero_iff_of_nonneg fun k _ => mul_nonneg (abs_nonneg _) (abs_nonneg _)).mp
        heq.symm j (Finset.mem_univ j)
    classical
    let Au := Finset.univ.filter (fun j : Fin 5 => u j ≠ 0)
    let Av := Finset.univ.filter (fun j : Fin 5 => v j ≠ 0)
    have hdisj_uv : Disjoint Au Av := Finset.disjoint_filter.mpr fun j _ h1 h2 => by
      have hp := hprod0 j
      rcases mul_eq_zero.mp hp with h | h
      · exact h1 (abs_eq_zero.mp h)
      · exact h2 (abs_eq_zero.mp h)
    have hcard_le : Au.card + Av.card ≤ 5 := by
      rw [← Finset.card_union_of_disjoint hdisj_uv]
      exact le_trans (Finset.card_le_univ _) (by simp)
    have hbound : ∀ (w : Fin 5 → ℝ), (∑ j : Fin 5, w j ^ 2 = 1) → (∀ j, |w j| ≤ M) →
        3 ≤ (Finset.univ.filter (fun j : Fin 5 => w j ≠ 0)).card := by
      intro w hw hwM
      by_contra hlt3; push Not at hlt3
      have hcard2 : ((Finset.univ.filter (fun j : Fin 5 => w j ≠ 0)).card : ℝ) ≤ 2 := by
        exact_mod_cast (show (Finset.univ.filter (fun j : Fin 5 => w j ≠ 0)).card ≤ 2 by omega)
      have hsum_eq : ∑ j : Fin 5, w j ^ 2 =
          ∑ j ∈ Finset.univ.filter (fun j : Fin 5 => w j ≠ 0), w j ^ 2 := by
        symm; refine Finset.sum_subset (Finset.filter_subset _ _) fun j _ hnot => ?_
        simp only [Finset.mem_filter, Finset.mem_univ, true_and, not_not] at hnot
        rw [hnot]; norm_num
      have hle2 : ∑ j ∈ Finset.univ.filter (fun j : Fin 5 => w j ≠ 0), w j ^ 2 ≤ 2 * M ^ 2 := by
        calc ∑ j ∈ Finset.univ.filter (fun j : Fin 5 => w j ≠ 0), w j ^ 2
            ≤ ∑ _j ∈ Finset.univ.filter (fun j : Fin 5 => w j ≠ 0), M ^ 2 :=
              Finset.sum_le_sum fun j _ => by have := sq_le_sq_of_nonneg (abs_nonneg _) (hwM j); rwa [sq_abs] at this
          _ = ((Finset.univ.filter (fun j : Fin 5 => w j ≠ 0)).card : ℝ) * M ^ 2 := by
              rw [Finset.sum_const, nsmul_eq_mul]
          _ ≤ 2 * M ^ 2 := by nlinarith
      linarith
    have h1 : 3 ≤ Au.card := hbound u hu huM
    have h2 : 3 ≤ Av.card := hbound v hv hvM
    omega
  · -- `S = {s0}`, `T = univ.erase s0`
    obtain ⟨s0, hSeq⟩ := Finset.card_eq_one.mp hS1
    have hTeq : T = Finset.univ.erase s0 := by
      ext j
      simp only [Finset.mem_erase, Finset.mem_univ, and_true]
      constructor
      · intro hjT hjeq
        subst hjeq
        exact Finset.disjoint_left.mp hdisj (by rw [hSeq]; exact Finset.mem_singleton_self _) hjT
      · intro hne
        have : j ∈ S ∪ T := by rw [hcov]; exact Finset.mem_univ j
        rcases Finset.mem_union.mp this with hjS | hjT
        · rw [hSeq, Finset.mem_singleton] at hjS; exact (hne hjS).elim
        · exact hjT
    let x : Fin 4 → ℝ := fun a => |u (s0.succAbove a)| / M
    let y : Fin 4 → ℝ := fun a => |v (s0.succAbove a)| / M
    have hx0 : ∀ a, 0 ≤ x a := fun a => div_nonneg (abs_nonneg _) (le_of_lt hMpos)
    have hy0 : ∀ a, 0 ≤ y a := fun a => div_nonneg (abs_nonneg _) (le_of_lt hMpos)
    have hx1 : ∀ a, x a ≤ 1 := fun a => (div_le_one hMpos).mpr (huM _)
    have hy1 : ∀ a, y a ≤ 1 := fun a => (div_le_one hMpos).mpr (hvM _)
    have hsum_er : ∀ f : Fin 5 → ℝ, ∑ j ∈ T, f j = ∑ a : Fin 4, f (s0.succAbove a) := by
      intro f
      have h1 := Fin.sum_univ_succAbove f s0
      have h2 := Finset.add_sum_erase Finset.univ f (Finset.mem_univ s0)
      rw [hTeq]; linarith
    have hxs : (9 / 4 : ℝ) < ∑ a : Fin 4, x a ^ 2 := by
      have h1 : ∑ a : Fin 4, u (s0.succAbove a) ^ 2 = 1 - u s0 ^ 2 := by
        have := Fin.sum_univ_succAbove (fun j => u j ^ 2) s0; linarith
      have hu0 : u s0 ^ 2 ≤ M ^ 2 := by
        have := sq_le_sq_of_nonneg (abs_nonneg _) (huM s0); rwa [sq_abs] at this
      have hpt : ∀ a : Fin 4, x a ^ 2 = u (s0.succAbove a) ^ 2 / M ^ 2 := fun a => by
        simp only [x, div_pow, sq_abs]
      simp_rw [hpt, ← Finset.sum_div, h1]
      rw [lt_div_iff₀ hMsq_pos]; linarith
    have hys : (9 / 4 : ℝ) < ∑ a : Fin 4, y a ^ 2 := by
      have h1 : ∑ a : Fin 4, v (s0.succAbove a) ^ 2 = 1 - v s0 ^ 2 := by
        have := Fin.sum_univ_succAbove (fun j => v j ^ 2) s0; linarith
      have hv0 : v s0 ^ 2 ≤ M ^ 2 := by
        have := sq_le_sq_of_nonneg (abs_nonneg _) (hvM s0); rwa [sq_abs] at this
      have hpt : ∀ a : Fin 4, y a ^ 2 = v (s0.succAbove a) ^ 2 / M ^ 2 := fun a => by
        simp only [y, div_pow, sq_abs]
      simp_rw [hpt, ← Finset.sum_div, h1]
      rw [lt_div_iff₀ hMsq_pos]; linarith
    have hdot_le : ∑ a : Fin 4, x a * y a ≤ 1 := by
      have hpt : ∀ a : Fin 4, x a * y a = (|u (s0.succAbove a)| * |v (s0.succAbove a)|) / M ^ 2 :=
        fun a => by simp only [x, y]; ring
      simp_rw [hpt, ← Finset.sum_div, ← hsum_er (fun j => |u j| * |v j|), ← heq, hSeq,
        Finset.sum_singleton]
      rw [div_le_one hMsq_pos]
      have := mul_le_mul (huM s0) (hvM s0) (abs_nonneg _) hM0
      nlinarith
    have hgt := four_box_dot_gt_one x y hx0 hx1 hy0 hy1 hxs hys
    linarith

/-- Exact sharpness witness for the `(4, 1)` sign-split bound `2 / √13` on `V_2(ℝ^5)`. -/
theorem minimax_two_orthonormal_five_41_attained :
    ∃ u v : Fin 5 → ℝ,
      (∑ j : Fin 5, u j ^ 2 = 1) ∧
      (∑ j : Fin 5, v j ^ 2 = 1) ∧
      (∑ j : Fin 5, u j * v j = 0) ∧
      (∀ j : Fin 5, |u j| ≤ 2 / Real.sqrt 13) ∧
      (∀ j : Fin 5, |v j| ≤ 2 / Real.sqrt 13) ∧
      u 0 * v 0 < 0 ∧
      (∀ j : Fin 5, j ≠ 0 → 0 ≤ u j * v j) := by
  set s : ℝ := Real.sqrt 13
  have hspos : 0 < s := Real.sqrt_pos.mpr (by norm_num)
  have hs2 : s ^ 2 = 13 := Real.sq_sqrt (by norm_num)
  let u : Fin 5 → ℝ := ![-(2 / s), 0, 2 / s, 2 / s, 1 / s]
  let v : Fin 5 → ℝ := ![2 / s, 2 / s, 0, 1 / s, 2 / s]
  refine ⟨u, v, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [Fin.sum_univ_five]; simp only [u, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
    field_simp [ne_of_gt hspos]; linarith [hs2]
  · rw [Fin.sum_univ_five]; simp only [v, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
    field_simp [ne_of_gt hspos]; linarith [hs2]
  · rw [Fin.sum_univ_five]; simp only [u, v, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]; ring
  · intro j
    rcases fin5_cases j with rfl | rfl | rfl | rfl | rfl <;>
      simp only [u, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
    · rw [abs_neg, abs_of_pos (div_pos two_pos hspos)]
    · rw [abs_zero]; exact div_nonneg (by norm_num) (le_of_lt hspos)
    · rw [abs_of_pos (div_pos two_pos hspos)]
    · rw [abs_of_pos (div_pos two_pos hspos)]
    · rw [abs_of_pos (div_pos one_pos hspos)]
      exact div_le_div_of_nonneg_right (by norm_num) (le_of_lt hspos)
  · intro j
    rcases fin5_cases j with rfl | rfl | rfl | rfl | rfl <;>
      simp only [v, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
    · rw [abs_of_pos (div_pos two_pos hspos)]
    · rw [abs_of_pos (div_pos two_pos hspos)]
    · rw [abs_zero]; exact div_nonneg (by norm_num) (le_of_lt hspos)
    · rw [abs_of_pos (div_pos one_pos hspos)]
      exact div_le_div_of_nonneg_right (by norm_num) (le_of_lt hspos)
    · rw [abs_of_pos (div_pos two_pos hspos)]
  · simp only [u, v, Matrix.cons_val_zero]
    have h1 : 0 < 2 / s := div_pos two_pos hspos
    nlinarith only [h1]
  · intro j hj
    rcases fin5_cases j with rfl | rfl | rfl | rfl | rfl
    · exact (hj rfl).elim
    · simp [u, v]
    · simp [u, v]
    · simp only [u, v, Matrix.cons_val]; positivity
    · simp only [u, v, Matrix.cons_val]; positivity

/-- Helper: whenever `13 * M^2 < 4`, any two orthonormal vectors in `ℝ^5` bounded by `M`
    have AT LEAST 2 strictly positive products and AT LEAST 2 strictly negative products. -/
private lemma five_orth_two_pos_two_neg (u v : Fin 5 → ℝ) (M : ℝ)
    (hu : ∑ j : Fin 5, u j ^ 2 = 1)
    (hv : ∑ j : Fin 5, v j ^ 2 = 1)
    (huv : ∑ j : Fin 5, u j * v j = 0)
    (huM : ∀ j : Fin 5, |u j| ≤ M)
    (hvM : ∀ j : Fin 5, |v j| ≤ M)
    (hM : 13 * M ^ 2 < 4) :
    2 ≤ (Finset.univ.filter (fun j : Fin 5 => 0 < u j * v j)).card ∧
    2 ≤ (Finset.univ.filter (fun j : Fin 5 => u j * v j < 0)).card := by
  classical
  constructor
  · by_contra hlt; push Not at hlt
    let S := Finset.univ.filter (fun j : Fin 5 => 0 < u j * v j)
    let T := Finset.univ.filter (fun j : Fin 5 => ¬ (0 < u j * v j))
    have hdisj : Disjoint S T := Finset.disjoint_filter.mpr fun _ _ h1 h2 => h2 h1
    have hcov : S ∪ T = Finset.univ := Finset.filter_union_filter_not_eq _ _
    have hS : ∑ j ∈ S, u j * v j = ∑ j ∈ S, |u j| * |v j| :=
      Finset.sum_congr rfl fun j hj => by
        rw [← abs_mul, abs_of_pos (Finset.mem_filter.mp hj).2]
    have hT : ∑ j ∈ T, u j * v j = - ∑ j ∈ T, |u j| * |v j| := by
      rw [← Finset.sum_neg_distrib]
      refine Finset.sum_congr rfl fun j hj => ?_
      have hle : u j * v j ≤ 0 := not_lt.mp (Finset.mem_filter.mp hj).2
      rw [← abs_mul, abs_of_nonpos hle, neg_neg]
    have heq : ∑ j ∈ S, |u j| * |v j| = ∑ j ∈ T, |u j| * |v j| := by
      have hsp : ∑ j ∈ S, u j * v j + ∑ j ∈ T, u j * v j = 0 := by
        rw [← Finset.sum_union hdisj, hcov]; exact huv
      linarith
    have hS1 : S.card ≤ 1 := by change S.card < 2 at hlt; omega
    have := minimax_two_orthonormal_five_41_split u v M S T hdisj hcov hS1 hu hv huM hvM heq
    linarith
  · by_contra hlt; push Not at hlt
    let S := Finset.univ.filter (fun j : Fin 5 => u j * v j < 0)
    let T := Finset.univ.filter (fun j : Fin 5 => ¬ (u j * v j < 0))
    have hdisj : Disjoint S T := Finset.disjoint_filter.mpr fun _ _ h1 h2 => h2 h1
    have hcov : S ∪ T = Finset.univ := Finset.filter_union_filter_not_eq _ _
    have hS : ∑ j ∈ S, u j * v j = - ∑ j ∈ S, |u j| * |v j| := by
      rw [← Finset.sum_neg_distrib]
      refine Finset.sum_congr rfl fun j hj => ?_
      rw [← abs_mul, abs_of_neg (Finset.mem_filter.mp hj).2, neg_neg]
    have hT : ∑ j ∈ T, u j * v j = ∑ j ∈ T, |u j| * |v j| :=
      Finset.sum_congr rfl fun j hj => by
        have hge : 0 ≤ u j * v j := not_lt.mp (Finset.mem_filter.mp hj).2
        rw [← abs_mul, abs_of_nonneg hge]
    have heq : ∑ j ∈ S, |u j| * |v j| = ∑ j ∈ T, |u j| * |v j| := by
      have hsp : ∑ j ∈ S, u j * v j + ∑ j ∈ T, u j * v j = 0 := by
        rw [← Finset.sum_union hdisj, hcov]; exact huv
      linarith
    have hS1 : S.card ≤ 1 := by change S.card < 2 at hlt; omega
    have := minimax_two_orthonormal_five_41_split u v M S T hdisj hcov hS1 hu hv huM hvM heq
    linarith

/-! ### Part 2: Exact Zero-Entry Obstruction `4 ≤ 13 * M^2` on `O(5)` -/

private lemma o5_row_dot (Q : Matrix (Fin 5) (Fin 5) ℝ) (hQ : Q * Qᵀ = 1) (i k : Fin 5) :
    ∑ j : Fin 5, Q i j * Q k j = if i = k then 1 else 0 := by
  have h := congr_fun (congr_fun hQ i) k
  simpa [Matrix.mul_apply, Matrix.transpose_apply, Matrix.one_apply] using h

private lemma o5_col_dot (Q : Matrix (Fin 5) (Fin 5) ℝ) (hQ : Q * Qᵀ = 1) (j l : Fin 5) :
    ∑ i : Fin 5, Q i j * Q i l = if j = l then 1 else 0 := by
  have hQc : Qᵀ * Q = 1 := mul_eq_one_comm.mp hQ
  have h := congr_fun (congr_fun hQc j) l
  simpa [Matrix.mul_apply, Matrix.transpose_apply, Matrix.one_apply] using h

/-- Exact zero-entry obstruction on `O(5)`: any `Q ∈ O(5)` with a zero entry satisfies
    `4 ≤ 13 * M^2` (hence `6/11 < 2/√13 ≤ M`). -/
theorem o5_no_zero_below_two_div_sqrt13
    (Q : Matrix (Fin 5) (Fin 5) ℝ) (M : ℝ)
    (hQr : Q * Qᵀ = 1)
    (hM : ∀ i j : Fin 5, |Q i j| ≤ M)
    (i0 j0 : Fin 5) (h0 : Q i0 j0 = 0) :
    (4 : ℝ) ≤ 13 * M ^ 2 := by
  by_contra hlt
  push Not at hlt
  classical
  -- Step 1: No other zero in row `i0` or col `j0` (since `3 * M^2 < 12/13 < 1`)
  have hrow_nz : ∀ j : Fin 5, j ≠ j0 → Q i0 j ≠ 0 := by
    intro j hj hzj
    have hnorm : ∑ k : Fin 5, Q i0 k ^ 2 = 1 := by
      have := o5_row_dot Q hQr i0 i0; simp only [↓reduceIte] at this; simpa [sq] using this
    have hle : ∑ k : Fin 5, Q i0 k ^ 2 ≤ 3 * M ^ 2 := by
      let S := (Finset.univ.erase j0).erase j
      have hcard : S.card = 3 := by
        rw [Finset.card_erase_of_mem (Finset.mem_erase.mpr ⟨hj, Finset.mem_univ _⟩),
            Finset.card_erase_of_mem (Finset.mem_univ _), Finset.card_univ, Fintype.card_fin]
      have hsub : ∑ k : Fin 5, Q i0 k ^ 2 = ∑ k ∈ S, Q i0 k ^ 2 := by
        symm; refine Finset.sum_subset (Finset.subset_univ _) fun k _ hk => ?_
        simp only [S, Finset.mem_erase, Finset.mem_univ, and_true, not_and, not_not] at hk
        by_cases hkj : k = j
        · rw [hkj, hzj]; norm_num
        · rw [hk hkj, h0]; norm_num
      rw [hsub]
      calc ∑ k ∈ S, Q i0 k ^ 2 ≤ ∑ _k ∈ S, M ^ 2 :=
            Finset.sum_le_sum fun k _ => by have := sq_le_sq_of_nonneg (abs_nonneg _) (hM i0 k); rwa [sq_abs] at this
        _ = (S.card : ℝ) * M ^ 2 := by rw [Finset.sum_const, nsmul_eq_mul]
        _ = 3 * M ^ 2 := by rw [hcard]; norm_num
    linarith
  have hcol_nz : ∀ i : Fin 5, i ≠ i0 → Q i j0 ≠ 0 := by
    intro i hi hzi
    have hnorm : ∑ r : Fin 5, Q r j0 ^ 2 = 1 := by
      have := o5_col_dot Q hQr j0 j0; simp only [↓reduceIte] at this; simpa [sq] using this
    have hle : ∑ r : Fin 5, Q r j0 ^ 2 ≤ 3 * M ^ 2 := by
      let S := (Finset.univ.erase i0).erase i
      have hcard : S.card = 3 := by
        rw [Finset.card_erase_of_mem (Finset.mem_erase.mpr ⟨hi, Finset.mem_univ _⟩),
            Finset.card_erase_of_mem (Finset.mem_univ _), Finset.card_univ, Fintype.card_fin]
      have hsub : ∑ r : Fin 5, Q r j0 ^ 2 = ∑ r ∈ S, Q r j0 ^ 2 := by
        symm; refine Finset.sum_subset (Finset.subset_univ _) fun r _ hr => ?_
        simp only [S, Finset.mem_erase, Finset.mem_univ, and_true, not_and, not_not] at hr
        by_cases hri : r = i
        · rw [hri, hzi]; norm_num
        · rw [hr hri, h0]; norm_num
      rw [hsub]
      calc ∑ r ∈ S, Q r j0 ^ 2 ≤ ∑ _r ∈ S, M ^ 2 :=
            Finset.sum_le_sum fun r _ => by have := sq_le_sq_of_nonneg (abs_nonneg _) (hM r j0); rwa [sq_abs] at this
        _ = (S.card : ℝ) * M ^ 2 := by rw [Finset.sum_const, nsmul_eq_mul]
        _ = 3 * M ^ 2 := by rw [hcard]; norm_num
    linarith
  -- Step 2: Sign-normalize row `i0` and col `j0` to be strictly positive outside `(i0, j0)`
  let s : Fin 5 → ℝ := fun i => if i = i0 then 1 else if 0 < Q i j0 then 1 else -1
  let t : Fin 5 → ℝ := fun j => if j = j0 then 1 else if 0 < Q i0 j then 1 else -1
  have hs_sq : ∀ i, s i ^ 2 = 1 := fun i => by
    simp only [s]; split_ifs <;> norm_num
  have ht_sq : ∀ j, t j ^ 2 = 1 := fun j => by
    simp only [t]; split_ifs <;> norm_num
  let R : Matrix (Fin 5) (Fin 5) ℝ := fun i j => s i * t j * Q i j
  have hR_M : ∀ i j, |R i j| ≤ M := fun i j => by
    simp only [R, abs_mul]
    have h1 : |s i| = 1 := by simp only [s]; split_ifs <;> norm_num
    have h2 : |t j| = 1 := by simp only [t]; split_ifs <;> norm_num
    rw [h1, h2, one_mul, one_mul]; exact hM i j
  have hR_rdot : ∀ i k : Fin 5, ∑ j : Fin 5, R i j * R k j = if i = k then 1 else 0 := by
    intro i k
    have h1 : ∑ j : Fin 5, R i j * R k j = s i * s k * ∑ j : Fin 5, Q i j * Q k j := by
      rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun j _ => ?_
      simp only [R]
      calc s i * t j * Q i j * (s k * t j * Q k j)
          = s i * s k * (Q i j * Q k j) * t j ^ 2 := by ring
        _ = s i * s k * (Q i j * Q k j) := by rw [ht_sq j, mul_one]
    rw [h1, o5_row_dot Q hQr i k]
    by_cases h : i = k
    · subst h; simp only [↓reduceIte, mul_one]; have := hs_sq i; linarith [show s i * s i = s i ^ 2 by ring]
    · simp [h]
  have hR_row0 : ∀ j, j ≠ j0 → 0 < R i0 j := by
    intro j hj; simp only [R, s, t, ↓reduceIte, hj, one_mul]
    split_ifs with hp
    · simpa using hp
    · have hlt' : Q i0 j < 0 := lt_of_le_of_ne (not_lt.mp hp) (hrow_nz j hj)
      linarith
  have hR_col0 : ∀ i, i ≠ i0 → 0 < R i j0 := by
    intro i hi; simp only [R, s, t, ↓reduceIte, hi, mul_one]
    split_ifs with hp
    · simpa using hp
    · have hlt' : Q i j0 < 0 := lt_of_le_of_ne (not_lt.mp hp) (hcol_nz i hi)
      linarith
  have hR_00 : R i0 j0 = 0 := by simp [R, h0]
  -- Step 3: Extract the `4×4` complement block `B a b := R (i0.succAbove a) (j0.succAbove b)`
  let B : Fin 4 → Fin 4 → ℝ := fun a b => R (i0.succAbove a) (j0.succAbove b)
  -- For every `a : Fin 4`, row `i0` and row `i0.succAbove a` give 2 pos and 2 neg entries in `B a`
  have hB_bal : ∀ a : Fin 4,
      (Finset.univ.filter (fun b : Fin 4 => 0 < B a b)).card = 2 ∧
      (Finset.univ.filter (fun b : Fin 4 => B a b < 0)).card = 2 ∧
      (∀ b : Fin 4, B a b ≠ 0) := by
    intro a
    have hne : i0 ≠ i0.succAbove a := (Fin.succAbove_ne i0 a).symm
    have h2 := five_orth_two_pos_two_neg (R i0) (R (i0.succAbove a)) M
      (by have := hR_rdot i0 i0; simp only [↓reduceIte] at this; simpa [sq] using this)
      (by have := hR_rdot (i0.succAbove a) (i0.succAbove a); simp only [↓reduceIte] at this; simpa [sq] using this)
      (by have := hR_rdot i0 (i0.succAbove a); simp only [hne, ↓reduceIte] at this; exact this)
      (hR_M i0) (hR_M (i0.succAbove a)) hlt
    have hpos_eq : (Finset.univ.filter (fun j : Fin 5 => 0 < R i0 j * R (i0.succAbove a) j)).card =
        (Finset.univ.filter (fun b : Fin 4 => 0 < B a b)).card := by
      refine Finset.card_bij (fun j _ => ?_) ?_ ?_ ?_
      · -- Map `j ≠ j0` back to `Fin 4`
        exact Classical.choose (Fin.exists_succAbove_eq (show j ≠ j0 by
          intro heq; subst heq; simp [hR_00] at ‹_›))
      · intro j hj
        have hjne : j ≠ j0 := by
          intro heq; subst heq; have := (Finset.mem_filter.mp hj).2; simp [hR_00] at this
        have hspec := Classical.choose_spec (Fin.exists_succAbove_eq hjne)
        simp only [Finset.mem_filter, Finset.mem_univ, true_and, B]
        rw [hspec]
        have hprod := (Finset.mem_filter.mp hj).2
        have hr0 := hR_row0 j hjne
        nlinarith
      · intro j1 hj1 j2 hj2 heq
        have hj1ne : j1 ≠ j0 := by intro h; subst h; have := (Finset.mem_filter.mp hj1).2; simp [hR_00] at this
        have hj2ne : j2 ≠ j0 := by intro h; subst h; have := (Finset.mem_filter.mp hj2).2; simp [hR_00] at this
        have hs1 := Classical.choose_spec (Fin.exists_succAbove_eq hj1ne)
        have hs2 := Classical.choose_spec (Fin.exists_succAbove_eq hj2ne)
        rw [← hs1, ← hs2, heq]
      · intro b hb
        refine ⟨j0.succAbove b, ?_, ?_⟩
        · simp only [Finset.mem_filter, Finset.mem_univ, true_and]
          exact mul_pos (hR_row0 _ (Fin.succAbove_ne j0 b)) (Finset.mem_filter.mp hb).2
        · have hs := Classical.choose_spec (Fin.exists_succAbove_eq (Fin.succAbove_ne j0 b))
          exact Fin.succAbove_right_injective hs
    have hneg_eq : (Finset.univ.filter (fun j : Fin 5 => R i0 j * R (i0.succAbove a) j < 0)).card =
        (Finset.univ.filter (fun b : Fin 4 => B a b < 0)).card := by
      refine Finset.card_bij (fun j _ => ?_) ?_ ?_ ?_
      · exact Classical.choose (Fin.exists_succAbove_eq (show j ≠ j0 by
          intro heq; subst heq; simp [hR_00] at ‹_›))
      · intro j hj
        have hjne : j ≠ j0 := by
          intro heq; subst heq; have := (Finset.mem_filter.mp hj).2; simp [hR_00] at this
        have hspec := Classical.choose_spec (Fin.exists_succAbove_eq hjne)
        simp only [Finset.mem_filter, Finset.mem_univ, true_and, B]
        rw [hspec]
        have hprod := (Finset.mem_filter.mp hj).2
        have hr0 := hR_row0 j hjne
        nlinarith
      · intro j1 hj1 j2 hj2 heq
        have hj1ne : j1 ≠ j0 := by intro h; subst h; have := (Finset.mem_filter.mp hj1).2; simp [hR_00] at this
        have hj2ne : j2 ≠ j0 := by intro h; subst h; have := (Finset.mem_filter.mp hj2).2; simp [hR_00] at this
        have hs1 := Classical.choose_spec (Fin.exists_succAbove_eq hj1ne)
        have hs2 := Classical.choose_spec (Fin.exists_succAbove_eq hj2ne)
        rw [← hs1, ← hs2, heq]
      · intro b hb
        refine ⟨j0.succAbove b, ?_, ?_⟩
        · simp only [Finset.mem_filter, Finset.mem_univ, true_and]
          exact mul_neg_of_pos_of_neg (hR_row0 _ (Fin.succAbove_ne j0 b)) (Finset.mem_filter.mp hb).2
        · have hs := Classical.choose_spec (Fin.exists_succAbove_eq (Fin.succAbove_ne j0 b))
          exact Fin.succAbove_right_injective hs
    have hdisj_pn : Disjoint (Finset.univ.filter (fun b : Fin 4 => 0 < B a b))
        (Finset.univ.filter (fun b : Fin 4 => B a b < 0)) :=
      Finset.disjoint_filter.mpr fun _ _ h1 h2 => by linarith
    have hsum_le4 : (Finset.univ.filter (fun b : Fin 4 => 0 < B a b)).card +
        (Finset.univ.filter (fun b : Fin 4 => B a b < 0)).card ≤ 4 := by
      rw [← Finset.card_union_of_disjoint hdisj_pn]
      exact le_trans (Finset.card_le_univ _) (by simp)
    have hp2 : (Finset.univ.filter (fun b : Fin 4 => 0 < B a b)).card = 2 := by omega
    have hn2 : (Finset.univ.filter (fun b : Fin 4 => B a b < 0)).card = 2 := by omega
    refine ⟨hp2, hn2, fun b hzb => ?_⟩
    have hunion : Finset.univ.filter (fun b : Fin 4 => 0 < B a b) ∪
        Finset.univ.filter (fun b : Fin 4 => B a b < 0) = Finset.univ :=
      Finset.eq_univ_of_card _ (by rw [Finset.card_union_of_disjoint hdisj_pn, hp2, hn2]; simp)
    have hmem : b ∈ Finset.univ.filter (fun b : Fin 4 => 0 < B a b) ∪
        Finset.univ.filter (fun b : Fin 4 => B a b < 0) := by rw [hunion]; exact Finset.mem_univ b
    rcases Finset.mem_union.mp hmem with h | h <;>
      have := (Finset.mem_filter.mp h).2 <;> linarith
  -- Step 4: Pigeonhole on the 3 antipodal balanced sign classes in `Fin 4 → Bool`!
  let sg : Fin 4 → Fin 4 → Bool := fun a b => decide (0 < B a b)
  -- For each `a : Fin 4`, there is a unique `k : Fin 3` with `sg a k.succ = sg a 0`
  have hpartner : ∀ a : Fin 4, ∃ k : Fin 3, sg a k.succ = sg a 0 ∧
      ∀ k' : Fin 3, sg a k'.succ = sg a 0 → k' = k := by
    intro a
    have hbal := (hB_bal a).1
    have hnz := (hB_bal a).2.2
    have hcnt_eq : (Finset.univ.filter (fun b : Fin 4 => sg a b = sg a 0)).card = 2 := by
      cases hs0 : sg a 0
      · have hfilt : Finset.univ.filter (fun b : Fin 4 => sg a b = false) =
            Finset.univ.filter (fun b : Fin 4 => B a b < 0) := by
          ext b; simp only [Finset.mem_filter, Finset.mem_univ, true_and, sg, decide_eq_false_iff_not, not_lt]
          exact ⟨fun h => lt_of_le_of_ne h (hnz b), le_of_lt⟩
        rw [hfilt]; exact (hB_bal a).2.1
      · have hfilt : Finset.univ.filter (fun b : Fin 4 => sg a b = true) =
            Finset.univ.filter (fun b : Fin 4 => 0 < B a b) := by
          ext b; simp [sg]
        rw [hfilt]; exact hbal
    have hsucc_cnt : (Finset.univ.filter (fun k : Fin 3 => sg a k.succ = sg a 0)).card = 1 := by
      have hbi : (Finset.univ.filter (fun b : Fin 4 => sg a b = sg a 0)).erase 0 =
          (Finset.univ.filter (fun k : Fin 3 => sg a k.succ = sg a 0)).map
            ⟨Fin.succ, Fin.succ_injective _⟩ := by
        ext b; simp only [Finset.mem_erase, Finset.mem_filter, Finset.mem_univ, true_and,
          Finset.mem_map, Function.Embedding.coeFn_mk]
        constructor
        · rintro ⟨hb0, hsg⟩
          exact ⟨b.pred hb0, by simpa using hsg, Fin.succ_pred b hb0⟩
        · rintro ⟨k, hsg, rfl⟩
          exact ⟨Fin.succ_ne_zero k, hsg⟩
      have h1 := congr_arg Finset.card hbi
      rw [Finset.card_erase_of_mem (by simp), hcnt_eq, Finset.card_map] at h1
      omega
    obtain ⟨k, hk⟩ := Finset.card_eq_one.mp hsucc_cnt
    refine ⟨k, ?_, fun k' hk' => ?_⟩
    · have : k ∈ Finset.univ.filter (fun m : Fin 3 => sg a m.succ = sg a 0) := by
        rw [hk]; exact Finset.mem_singleton_self k
      exact (Finset.mem_filter.mp this).2
    · have : k' ∈ ({k} : Finset (Fin 3)) := by rw [← hk]; simp [hk']
      exact Finset.mem_singleton.mp this
  let part : Fin 4 → Fin 3 := fun a => Classical.choose (hpartner a)
  have hpart_spec : ∀ a : Fin 4, sg a (part a).succ = sg a 0 ∧
      ∀ k' : Fin 3, sg a k'.succ = sg a 0 → k' = part a :=
    fun a => Classical.choose_spec (hpartner a)
  obtain ⟨a, b, hab, hpeq⟩ := Fintype.exists_ne_map_eq_of_card_lt part (by decide : Fintype.card (Fin 3) < Fintype.card (Fin 4))
  -- Rows `a` and `b` have IDENTICAL or OPPOSITE sign vectors `sg a, sg b`!
  have hall_same_or_opp : (∀ j : Fin 4, sg a j = sg b j) ∨ (∀ j : Fin 4, sg a j ≠ sg b j) := by
    by_cases h0eq : sg a 0 = sg b 0
    · left; intro j
      refine Fin.cases h0eq (fun k => ?_) j
      by_cases hk : k = part a
      · subst hk
        rw [(hpart_spec a).1, hpeq, (hpart_spec b).1, h0eq]
      · have h1 : sg a k.succ ≠ sg a 0 := fun h => hk ((hpart_spec a).2 k h)
        have h2 : sg b k.succ ≠ sg b 0 := fun h => hk (hpeq ▸ (hpart_spec b).2 k h)
        cases ha : sg a k.succ <;> cases hb : sg b k.succ <;> cases hc : sg a 0 <;> simp_all
    · right; intro j
      refine Fin.cases h0eq (fun k => ?_) j
      by_cases hk : k = part a
      · subst hk
        rw [(hpart_spec a).1, hpeq, (hpart_spec b).1]; exact h0eq
      · have h1 : sg a k.succ ≠ sg a 0 := fun h => hk ((hpart_spec a).2 k h)
        have h2 : sg b k.succ ≠ sg b 0 := fun h => hk (hpeq ▸ (hpart_spec b).2 k h)
        cases ha : sg a k.succ <;> cases hb : sg b k.succ <;> cases hc : sg a 0 <;> cases hd : sg b 0 <;> simp_all
  -- Contradicts `five_orth_two_pos_two_neg` on rows `i0.succAbove a` and `i0.succAbove b`!
  have hne_ab : i0.succAbove a ≠ i0.succAbove b := fun h => hab (Fin.succAbove_right_injective h)
  have h2ab := five_orth_two_pos_two_neg (R (i0.succAbove a)) (R (i0.succAbove b)) M
    (by have := hR_rdot (i0.succAbove a) (i0.succAbove a); simp only [↓reduceIte] at this; simpa [sq] using this)
    (by have := hR_rdot (i0.succAbove b) (i0.succAbove b); simp only [↓reduceIte] at this; simpa [sq] using this)
    (by have := hR_rdot (i0.succAbove a) (i0.succAbove b); simp only [hne_ab, ↓reduceIte] at this; exact this)
    (hR_M _) (hR_M _) hlt
  have hcol0_pos : 0 < R (i0.succAbove a) j0 * R (i0.succAbove b) j0 :=
    mul_pos (hR_col0 _ (Fin.succAbove_ne i0 a)) (hR_col0 _ (Fin.succAbove_ne i0 b))
  rcases hall_same_or_opp with hsame | hopp
  · -- All 5 products are `> 0`, contradicting `≥ 2` negative products!
    have hnoneg : Finset.univ.filter (fun j : Fin 5 => R (i0.succAbove a) j * R (i0.succAbove b) j < 0) = ∅ := by
      ext j; simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.notMem_empty, iff_false, not_lt]
      by_cases hj : j = j0
      · subst hj; exact le_of_lt hcol0_pos
      · obtain ⟨k, rfl⟩ := Fin.exists_succAbove_eq hj
        have hsk := hsame k
        change 0 ≤ B a k * B b k
        cases h1 : sg a k
        · have h2 : sg b k = false := h1 ▸ hsk.symm
          have ha_lt : B a k < 0 := lt_of_le_of_ne (not_lt.mp (of_decide_eq_false h1)) ((hB_bal a).2.2 k)
          have hb_lt : B b k < 0 := lt_of_le_of_ne (not_lt.mp (of_decide_eq_false h2)) ((hB_bal b).2.2 k)
          nlinarith
        · have h2 : sg b k = true := h1 ▸ hsk.symm
          have ha_gt : 0 < B a k := of_decide_eq_true h1
          have hb_gt : 0 < B b k := of_decide_eq_true h2
          nlinarith
    rw [hnoneg, Finset.card_empty] at h2ab
    omega
  · -- Only `j0` has positive product (`card ≤ 1`), contradicting `≥ 2` positive products!
    have honly : Finset.univ.filter (fun j : Fin 5 => 0 < R (i0.succAbove a) j * R (i0.succAbove b) j) ⊆ {j0} := by
      intro j hj
      simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hj
      simp only [Finset.mem_singleton]
      by_contra hjne
      obtain ⟨k, rfl⟩ := Fin.exists_succAbove_eq hjne
      have hsk := hopp k
      change 0 < B a k * B b k at hj
      cases h1 : sg a k
      · have h2 : sg b k = true := by cases hb : sg b k <;> simp_all
        have ha_lt : B a k < 0 := lt_of_le_of_ne (not_lt.mp (of_decide_eq_false h1)) ((hB_bal a).2.2 k)
        have hb_gt : 0 < B b k := of_decide_eq_true h2
        nlinarith
      · have h2 : sg b k = false := by cases hb : sg b k <;> simp_all
        have ha_gt : 0 < B a k := of_decide_eq_true h1
        have hb_lt : B b k < 0 := lt_of_le_of_ne (not_lt.mp (of_decide_eq_false h2)) ((hB_bal b).2.2 k)
        nlinarith
    have hle1 := Finset.card_le_card honly
    rw [Finset.card_singleton] at hle1
    omega

/-! ### Part 3: Star Classification & Exact Global Minimax `μ*(O(5)) = 6/11` + Uniqueness -/

/-- Erdős–Ko–Rado star lemma on `Fin 5`: 4 pairs in `Fin 5` pairwise intersecting in 1 element
    form a star centered at a unique `c` covering the other 4 elements bijectively. -/
private lemma star_of_four_pairs_fin5 (f : Fin 5 → Fin 5 → Bool)
    (_hf0 : ∀ j : Fin 5, f 0 j = true)
    (hcnt : ∀ i : Fin 5, i ≠ 0 → (Finset.univ.filter (fun j => f i j = false)).card = 2)
    (hpair : ∀ i k : Fin 5, i ≠ k →
      (Finset.univ.filter (fun j => f i j = f k j)).card = 2 ∨
      (Finset.univ.filter (fun j => f i j = f k j)).card = 3) :
    ∃ (c : Fin 5) (g : Equiv.Perm (Fin 5)),
      g 0 = c ∧
      (∀ i : Fin 5, i ≠ 0 → f i c = false) ∧
      (∀ i j : Fin 5, i ≠ 0 → (f i j = false ↔ (j = c ∨ j = g i))) := by
  let A : Fin 5 → Finset (Fin 5) := fun i => Finset.univ.filter (fun j => f i j = false)
  have hinter : ∀ i k : Fin 5, i ≠ 0 → k ≠ 0 → i ≠ k → (A i ∩ A k).card = 1 := by
    intro i k hi0 hk0 hik
    have hdisj : Disjoint (A i ∩ A k) ((A i ∪ A k)ᶜ) :=
      Finset.disjoint_left.mpr fun x hx1 hx2 => Finset.mem_compl.mp hx2 (Finset.inter_subset_union hx1)
    have hagree : Finset.univ.filter (fun j => f i j = f k j) = (A i ∩ A k) ∪ (A i ∪ A k)ᶜ := by
      ext j
      simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_union,
        Finset.mem_inter, Finset.mem_compl, A]
      cases hfi : f i j <;> cases hfk : f k j <;> simp
    have hcard_ag : (Finset.univ.filter (fun j => f i j = f k j)).card =
        (A i ∩ A k).card + (5 - (A i ∪ A k).card) := by
      rw [hagree, Finset.card_union_of_disjoint hdisj, Finset.card_compl, Fintype.card_fin]
    have hcard_un : (A i ∪ A k).card + (A i ∩ A k).card = 4 := by
      have := Finset.card_union_add_card_inter (A i) (A k)
      rw [hcnt i hi0, hcnt k hk0] at this; exact this
    have hp := hpair i k hik
    omega
  have h12 : (A 1 ∩ A 2).card = 1 := hinter 1 2 (by decide) (by decide) (by decide)
  obtain ⟨c, hc12⟩ := Finset.card_eq_one.mp h12
  have hcA1 : c ∈ A 1 := (Finset.mem_inter.mp (by rw [hc12]; exact Finset.mem_singleton_self c)).1
  have hcA2 : c ∈ A 2 := (Finset.mem_inter.mp (by rw [hc12]; exact Finset.mem_singleton_self c)).2
  have h_extract : ∀ i : Fin 5, i ≠ 0 → c ∈ A i →
      ∃ a : Fin 5, a ≠ c ∧ A i = {c, a} := by
    intro i hi hci
    have hc1 : (A i \ {c}).card = 1 := by
      rw [Finset.card_sdiff_of_subset (Finset.singleton_subset_iff.mpr hci), hcnt i hi, Finset.card_singleton]
    obtain ⟨a, ha⟩ := Finset.card_eq_one.mp hc1
    have hne : a ≠ c := by
      have : a ∈ A i \ {c} := by rw [ha]; exact Finset.mem_singleton_self a
      exact Finset.notMem_singleton.mp (Finset.mem_sdiff.mp this).2
    refine ⟨a, hne, ?_⟩
    ext x
    have hx : x ∈ A i \ {c} ↔ x = a := by rw [ha, Finset.mem_singleton]
    simp only [Finset.mem_sdiff, Finset.mem_singleton] at hx
    simp only [Finset.mem_insert, Finset.mem_singleton]
    by_cases hxc : x = c
    · subst hxc; simp [hci]
    · tauto
  obtain ⟨a1, ha1_ne, hA1⟩ := h_extract 1 (by decide) hcA1
  obtain ⟨a2, ha2_ne, hA2⟩ := h_extract 2 (by decide) hcA2
  have ha12 : a1 ≠ a2 := by
    intro heq; subst heq
    have : a1 ∈ A 1 ∩ A 2 := Finset.mem_inter.mpr (by rw [hA1, hA2]; simp)
    rw [hc12, Finset.mem_singleton] at this; exact ha1_ne this
  have hmiss : ∀ i : Fin 5, i ≠ 0 → i ≠ 1 → i ≠ 2 → c ∉ A i → A i = {a1, a2} := by
    intro i hi0 hi1 hi2 hcnot
    obtain ⟨x1, hx1⟩ := Finset.card_eq_one.mp (hinter i 1 hi0 (by decide) hi1)
    obtain ⟨x2, hx2⟩ := Finset.card_eq_one.mp (hinter i 2 hi0 (by decide) hi2)
    have h1in : x1 ∈ A i ∧ x1 ∈ A 1 := Finset.mem_inter.mp (by rw [hx1]; simp)
    have h2in : x2 ∈ A i ∧ x2 ∈ A 2 := Finset.mem_inter.mp (by rw [hx2]; simp)
    have hx1a : x1 = a1 := by
      rw [hA1, Finset.mem_insert, Finset.mem_singleton] at h1in
      rcases h1in.2 with rfl | rfl
      · exact (hcnot h1in.1).elim
      · rfl
    have hx2a : x2 = a2 := by
      rw [hA2, Finset.mem_insert, Finset.mem_singleton] at h2in
      rcases h2in.2 with rfl | rfl
      · exact (hcnot h2in.1).elim
      · rfl
    have hsub : ({a1, a2} : Finset (Fin 5)) ⊆ A i := by
      intro x hx; simp only [Finset.mem_insert, Finset.mem_singleton] at hx
      rcases hx with rfl | rfl <;> [exact hx1a ▸ h1in.1; exact hx2a ▸ h2in.1]
    exact (Finset.eq_of_subset_of_card_le hsub (by rw [hcnt i hi0, Finset.card_pair ha12])).symm
  have hcA3 : c ∈ A 3 := by
    by_contra hnot
    have h3eq := hmiss 3 (by decide) (by decide) (by decide) hnot
    have h34 := hinter 3 4 (by decide) (by decide) (by decide)
    by_cases hc4 : c ∈ A 4
    · obtain ⟨y, hy⟩ := Finset.card_eq_one.mp h34
      have hyin : y ∈ A 3 ∧ y ∈ A 4 := Finset.mem_inter.mp (by rw [hy]; simp)
      rw [h3eq, Finset.mem_insert, Finset.mem_singleton] at hyin
      rcases hyin.1 with hy_eq | hy_eq
      · have hle := Finset.card_le_card (show ({c, a1} : Finset (Fin 5)) ⊆ A 4 ∩ A 1 by
          intro x hx; simp only [Finset.mem_insert, Finset.mem_singleton] at hx
          rcases hx with rfl | rfl
          · exact Finset.mem_inter.mpr ⟨hc4, hcA1⟩
          · exact Finset.mem_inter.mpr ⟨hy_eq ▸ hyin.2, by rw [hA1]; simp⟩)
        rw [Finset.card_pair ha1_ne.symm, hinter 4 1 (by decide) (by decide) (by decide)] at hle; omega
      · have hle := Finset.card_le_card (show ({c, a2} : Finset (Fin 5)) ⊆ A 4 ∩ A 2 by
          intro x hx; simp only [Finset.mem_insert, Finset.mem_singleton] at hx
          rcases hx with rfl | rfl
          · exact Finset.mem_inter.mpr ⟨hc4, hcA2⟩
          · exact Finset.mem_inter.mpr ⟨hy_eq ▸ hyin.2, by rw [hA2]; simp⟩)
        rw [Finset.card_pair ha2_ne.symm, hinter 4 2 (by decide) (by decide) (by decide)] at hle; omega
    · have h4eq := hmiss 4 (by decide) (by decide) (by decide) hc4
      rw [h3eq, h4eq, Finset.inter_self, Finset.card_pair ha12] at h34; omega
  have hcA4 : c ∈ A 4 := by
    by_contra hnot
    have h4eq := hmiss 4 (by decide) (by decide) (by decide) hnot
    have h34 := hinter 3 4 (by decide) (by decide) (by decide)
    obtain ⟨y, hy⟩ := Finset.card_eq_one.mp h34
    have hyin : y ∈ A 3 ∧ y ∈ A 4 := Finset.mem_inter.mp (by rw [hy]; simp)
    rw [h4eq, Finset.mem_insert, Finset.mem_singleton] at hyin
    rcases hyin.2 with hy_eq | hy_eq
    · have hle := Finset.card_le_card (show ({c, a1} : Finset (Fin 5)) ⊆ A 3 ∩ A 1 by
        intro x hx; simp only [Finset.mem_insert, Finset.mem_singleton] at hx
        rcases hx with rfl | rfl
        · exact Finset.mem_inter.mpr ⟨hcA3, hcA1⟩
        · exact Finset.mem_inter.mpr ⟨hy_eq ▸ hyin.1, by rw [hA1]; simp⟩)
      rw [Finset.card_pair ha1_ne.symm, hinter 3 1 (by decide) (by decide) (by decide)] at hle; omega
    · have hle := Finset.card_le_card (show ({c, a2} : Finset (Fin 5)) ⊆ A 3 ∩ A 2 by
        intro x hx; simp only [Finset.mem_insert, Finset.mem_singleton] at hx
        rcases hx with rfl | rfl
        · exact Finset.mem_inter.mpr ⟨hcA3, hcA2⟩
        · exact Finset.mem_inter.mpr ⟨hy_eq ▸ hyin.1, by rw [hA2]; simp⟩)
      rw [Finset.card_pair ha2_ne.symm, hinter 3 2 (by decide) (by decide) (by decide)] at hle; omega
  obtain ⟨a3, _, hA3⟩ := h_extract 3 (by decide) hcA3
  obtain ⟨a4, _, hA4⟩ := h_extract 4 (by decide) hcA4
  let gf : Fin 5 → Fin 5 := fun i =>
    if i = 0 then c else if i = 1 then a1 else if i = 2 then a2 else if i = 3 then a3 else a4
  have hAi : ∀ m : Fin 5, m ≠ 0 → A m = {c, gf m} := fun m hm => by
    fin_cases m
    · exact (hm rfl).elim
    · simpa [gf] using hA1
    · simpa [gf] using hA2
    · simpa [gf] using hA3
    · simpa [gf] using hA4
  have hg_inj : Function.Injective gf := by
    intro i k hik
    have hne_c : ∀ m : Fin 5, m ≠ 0 → gf m ≠ c := fun m hm heq => by
      have hcard : (A m).card = 2 := hcnt m hm
      rw [hAi m hm, heq, Finset.pair_eq_singleton, Finset.card_singleton] at hcard; omega
    by_contra hne
    by_cases hi0 : i = 0
    · subst hi0; simp only [gf, ↓reduceIte] at hik; exact hne_c k (Ne.symm hne) hik.symm
    · by_cases hk0 : k = 0
      · subst hk0; simp only [gf, ↓reduceIte] at hik; exact hne_c i hi0 hik
      · have h1 := hinter i k hi0 hk0 hne
        rw [hAi i hi0, hAi k hk0, hik, Finset.inter_self, Finset.card_pair (hne_c k hk0).symm] at h1
        omega
  let g : Equiv.Perm (Fin 5) := Equiv.ofBijective gf (Finite.injective_iff_bijective.mp hg_inj)
  refine ⟨c, g, by simp [g, gf], ?_, ?_⟩
  · intro i hi
    have hmem : c ∈ A i := by rw [hAi i hi]; simp
    exact (Finset.mem_filter.mp hmem).2
  · intro i j hi
    have : j ∈ A i ↔ j = c ∨ j = g i := by rw [hAi i hi, Finset.mem_insert, Finset.mem_singleton]; rfl
    simpa [A] using this

/-- **Star Sign Classification for `O(5)` below `2/√13` (in particular for all `M ≤ 6/11`):**
    Any `Q ∈ O(5)` with `|Q i j| ≤ M` and `13 * M^2 < 4` is equivalent via row/column signs
    and column permutation to an orthogonal matrix `R ∈ O(5)` with `R i i < 0` and `R i j > 0`
    for all `i ≠ j`. -/
private lemma o5_star_reduction (Q : Matrix (Fin 5) (Fin 5) ℝ) (M : ℝ)
    (hQ : Q * Qᵀ = 1)
    (hM : ∀ i j : Fin 5, |Q i j| ≤ M)
    (hM13 : 13 * M ^ 2 < 4) :
    ∃ (g : Equiv.Perm (Fin 5)) (s t : Fin 5 → ℝ),
      (∀ i, s i = 1 ∨ s i = -1) ∧
      (∀ j, t j = 1 ∨ t j = -1) ∧
      let R : Matrix (Fin 5) (Fin 5) ℝ := fun i j => s i * t j * Q i (g j)
      R * Rᵀ = 1 ∧ Rᵀ * R = 1 ∧
      (∀ i j, |R i j| ≤ M) ∧
      (∀ i : Fin 5, R i i < 0) ∧
      (∀ i j : Fin 5, i ≠ j → 0 < R i j) := by
  classical
  have hnz : ∀ i j : Fin 5, Q i j ≠ 0 := fun i j h0 => by
    have := o5_no_zero_below_two_div_sqrt13 Q M hQ hM i j h0; linarith
  let t0 : Fin 5 → ℝ := fun j => if 0 < Q 0 j then 1 else -1
  let Q1 : Matrix (Fin 5) (Fin 5) ℝ := fun i j => t0 j * Q i j
  let s0 : Fin 5 → ℝ := fun i =>
    if (Finset.univ.filter (fun j => 0 < Q1 i j)).card ≥ 3 then 1 else -1
  let Q2 : Matrix (Fin 5) (Fin 5) ℝ := fun i j => s0 i * Q1 i j
  have ht0_pm : ∀ j, t0 j = 1 ∨ t0 j = -1 := fun j => by simp only [t0]; split_ifs <;> simp
  have hs0_pm : ∀ i, s0 i = 1 ∨ s0 i = -1 := fun i => by simp only [s0]; split_ifs <;> simp
  have ht0_sq : ∀ j, t0 j ^ 2 = 1 := fun j => by rcases ht0_pm j with h | h <;> rw [h] <;> norm_num
  have hs0_sq : ∀ i, s0 i ^ 2 = 1 := fun i => by rcases hs0_pm i with h | h <;> rw [h] <;> norm_num
  have hQ2_nz : ∀ i j, Q2 i j ≠ 0 := fun i j => by
    simp only [Q2, Q1]
    have h1 : s0 i ≠ 0 := by rcases hs0_pm i with h | h <;> rw [h] <;> norm_num
    have h2 : t0 j ≠ 0 := by rcases ht0_pm j with h | h <;> rw [h] <;> norm_num
    exact mul_ne_zero h1 (mul_ne_zero h2 (hnz i j))
  have hQ2_M : ∀ i j, |Q2 i j| ≤ M := fun i j => by
    simp only [Q2, Q1, abs_mul]
    have h1 : |s0 i| = 1 := by rcases hs0_pm i with h | h <;> rw [h] <;> norm_num
    have h2 : |t0 j| = 1 := by rcases ht0_pm j with h | h <;> rw [h] <;> norm_num
    rw [h1, h2, one_mul, one_mul]; exact hM i j
  have hQ2_rdot : ∀ i k : Fin 5, ∑ j : Fin 5, Q2 i j * Q2 k j = if i = k then 1 else 0 := by
    intro i k
    have h1 : ∑ j : Fin 5, Q2 i j * Q2 k j = s0 i * s0 k * ∑ j : Fin 5, Q i j * Q k j := by
      rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun j _ => ?_
      simp only [Q2, Q1]
      calc s0 i * (t0 j * Q i j) * (s0 k * (t0 j * Q k j))
          = s0 i * s0 k * (Q i j * Q k j) * t0 j ^ 2 := by ring
        _ = s0 i * s0 k * (Q i j * Q k j) := by rw [ht0_sq j, mul_one]
    rw [h1, o5_row_dot Q hQ i k]
    by_cases h : i = k
    · subst h; simp only [↓reduceIte, mul_one]; have := hs0_sq i; linarith [show s0 i * s0 i = s0 i ^ 2 by ring]
    · simp [h]
  let f : Fin 5 → Fin 5 → Bool := fun i j => decide (0 < Q2 i j)
  have hf_true : ∀ i j, f i j = true ↔ 0 < Q2 i j := fun i j => by simp [f]
  have hf_false : ∀ i j, f i j = false ↔ Q2 i j < 0 := fun i j => by
    simp only [f, decide_eq_false_iff_not, not_lt]
    exact ⟨fun h => lt_of_le_of_ne h (hQ2_nz i j), le_of_lt⟩
  have hpair : ∀ i k : Fin 5, i ≠ k →
      (Finset.univ.filter (fun j => f i j = f k j)).card = 2 ∨
      (Finset.univ.filter (fun j => f i j = f k j)).card = 3 := by
    intro i k hik
    have h2 := five_orth_two_pos_two_neg (Q2 i) (Q2 k) M
      (by have := hQ2_rdot i i; simp only [↓reduceIte] at this; simpa [sq] using this)
      (by have := hQ2_rdot k k; simp only [↓reduceIte] at this; simpa [sq] using this)
      (by have := hQ2_rdot i k; simp only [hik, ↓reduceIte] at this; exact this)
      (hQ2_M i) (hQ2_M k) hM13
    have hpos_eq : Finset.univ.filter (fun j => f i j = f k j) =
        Finset.univ.filter (fun j => 0 < Q2 i j * Q2 k j) := by
      ext j; simp only [Finset.mem_filter, Finset.mem_univ, true_and]
      cases h1 : f i j <;> cases h2' : f k j
      · simp; exact mul_pos_of_neg_of_neg ((hf_false i j).mp h1) ((hf_false k j).mp h2')
      · simp; exact le_of_lt (mul_neg_of_neg_of_pos ((hf_false i j).mp h1) ((hf_true k j).mp h2'))
      · simp; exact le_of_lt (mul_neg_of_pos_of_neg ((hf_true i j).mp h1) ((hf_false k j).mp h2'))
      · simp; exact mul_pos ((hf_true i j).mp h1) ((hf_true k j).mp h2')
    have hneg_eq : Finset.univ.filter (fun j => ¬ f i j = f k j) =
        Finset.univ.filter (fun j => Q2 i j * Q2 k j < 0) := by
      ext j; simp only [Finset.mem_filter, Finset.mem_univ, true_and]
      cases h1 : f i j <;> cases h2' : f k j
      · simp; exact le_of_lt (mul_pos_of_neg_of_neg ((hf_false i j).mp h1) ((hf_false k j).mp h2'))
      · simp; exact mul_neg_of_neg_of_pos ((hf_false i j).mp h1) ((hf_true k j).mp h2')
      · simp; exact mul_neg_of_pos_of_neg ((hf_true i j).mp h1) ((hf_false k j).mp h2')
      · simp; exact le_of_lt (mul_pos ((hf_true i j).mp h1) ((hf_true k j).mp h2'))
    have htot := finset_filter_card_add_not (Finset.univ : Finset (Fin 5)) (fun j => f i j = f k j)
    rw [Finset.card_univ, Fintype.card_fin, hpos_eq, hneg_eq] at htot
    rw [hpos_eq]; omega
  have hf0 : ∀ j : Fin 5, f 0 j = true := by
    intro j
    have hQ1_0 : ∀ k, 0 < Q1 0 k := fun k => by
      simp only [Q1, t0]; split_ifs with h
      · simpa using h
      · have := lt_of_le_of_ne (not_lt.mp h) (hnz 0 k); linarith
    have hs0_0 : s0 0 = 1 := by
      have hc : (Finset.univ.filter (fun k => 0 < Q1 0 k)).card = 5 := by
        rw [Finset.filter_true_of_mem (fun k _ => hQ1_0 k), Finset.card_univ, Fintype.card_fin]
      simp [s0, hc]
    rw [hf_true]; simp only [Q2, hs0_0, one_mul]; exact hQ1_0 j
  have hcnt : ∀ i : Fin 5, i ≠ 0 → (Finset.univ.filter (fun j => f i j = false)).card = 2 := by
    intro i hi
    have hpos3 : 3 ≤ (Finset.univ.filter (fun j => f i j = true)).card := by
      by_cases hc : (Finset.univ.filter (fun j => 0 < Q1 i j)).card ≥ 3
      · have hs : s0 i = 1 := by simp [s0, hc]
        have : Finset.univ.filter (fun j => f i j = true) = Finset.univ.filter (fun j => 0 < Q1 i j) := by
          ext j; simp [hf_true, Q2, hs]
        rw [this]; exact hc
      · have hs : s0 i = -1 := by simp [s0, hc]
        have hcomp : Finset.univ.filter (fun j => f i j = true) =
            Finset.univ.filter (fun j => ¬ (0 < Q1 i j)) := by
          ext j; simp only [Finset.mem_filter, Finset.mem_univ, true_and, hf_true, Q2, hs, neg_one_mul]
          have hq1nz : Q1 i j ≠ 0 := by
            simp only [Q1]
            have h2 : t0 j ≠ 0 := by rcases ht0_pm j with h | h <;> rw [h] <;> norm_num
            exact mul_ne_zero h2 (hnz i j)
          exact ⟨fun h => by linarith, fun h => by have := lt_of_le_of_ne (not_lt.mp h) hq1nz; linarith⟩
        have htot := finset_filter_card_add_not (Finset.univ : Finset (Fin 5)) (fun j => 0 < Q1 i j)
        rw [Finset.card_univ, Fintype.card_fin] at htot; rw [hcomp]; omega
    have hag := hpair 0 i (Ne.symm hi)
    have hageq : Finset.univ.filter (fun j => f 0 j = f i j) = Finset.univ.filter (fun j => f i j = true) := by
      ext j; simp only [Finset.mem_filter, Finset.mem_univ, true_and, hf0 j, eq_comm]
    rw [hageq] at hag
    have htot := finset_filter_card_add_not (Finset.univ : Finset (Fin 5)) (fun j => f i j = true)
    have hfls : Finset.univ.filter (fun j => ¬ f i j = true) = Finset.univ.filter (fun j => f i j = false) := by
      ext j; simp
    rw [hfls, Finset.card_univ, Fintype.card_fin] at htot
    omega
  obtain ⟨c, g, hg0, hc_neg, hstar⟩ := star_of_four_pairs_fin5 f hf0 hcnt hpair
  let tc : Fin 5 → ℝ := fun j => if j = c then -1 else 1
  let t' : Fin 5 → ℝ := fun j => tc (g j) * t0 (g j)
  let R : Matrix (Fin 5) (Fin 5) ℝ := fun i j => s0 i * t' j * Q i (g j)
  have hR_orth : R * Rᵀ = 1 := by
    ext i k
    simp only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.one_apply]
    have hpt : ∀ j : Fin 5,
        R i j * R k j = Q2 i (g j) * Q2 k (g j) := fun j => by
      have htc2 : tc (g j) ^ 2 = 1 := by simp only [tc]; split_ifs <;> norm_num
      simp only [R, t', Q2, Q1]
      calc s0 i * (tc (g j) * t0 (g j)) * Q i (g j) * (s0 k * (tc (g j) * t0 (g j)) * Q k (g j))
          = tc (g j) ^ 2 * (s0 i * (t0 (g j) * Q i (g j)) * (s0 k * (t0 (g j) * Q k (g j)))) := by ring
        _ = s0 i * (t0 (g j) * Q i (g j)) * (s0 k * (t0 (g j) * Q k (g j))) := by rw [htc2, one_mul]
    rw [Finset.sum_congr rfl fun j _ => hpt j]
    rw [Equiv.sum_comp g (fun j => Q2 i j * Q2 k j), hQ2_rdot i k]
  refine ⟨g, s0, t', hs0_pm, ?_, hR_orth, mul_eq_one_comm.mp hR_orth, ?_, ?_, ?_⟩
  · intro j
    have h1 : tc (g j) = 1 ∨ tc (g j) = -1 := by simp only [tc]; split_ifs <;> simp
    rcases h1 with h1 | h1 <;> rcases ht0_pm (g j) with h2 | h2 <;> simp [t', h1, h2]
  · intro i j
    dsimp only
    have h1 : |s0 i| = 1 := by rcases hs0_pm i with h | h <;> rw [h] <;> norm_num
    have h2 : |tc (g j)| = 1 := by simp only [tc]; split_ifs <;> norm_num
    have h3 : |t0 (g j)| = 1 := by rcases ht0_pm (g j) with h | h <;> rw [h] <;> norm_num
    simp only [t', abs_mul, h1, h2, h3, one_mul]; exact hM i (g j)
  · intro i
    dsimp only
    have hEq : s0 i * t' i * Q i (g i) = tc (g i) * Q2 i (g i) := by simp only [t', Q2, Q1]; ring
    rw [hEq]
    by_cases hi0 : i = 0
    · subst hi0; rw [hg0]; simp only [tc, ↓reduceIte, neg_one_mul]
      have := (hf_true 0 c).mp (hf0 c); linarith
    · have hne : g i ≠ c := fun h => hi0 (g.injective (by rw [h, hg0]))
      simp only [tc, hne, ↓reduceIte, one_mul]
      exact (hf_false i (g i)).mp ((hstar i (g i) hi0).mpr (Or.inr rfl))
  · intro i j hij
    dsimp only
    have hEq : s0 i * t' j * Q i (g j) = tc (g j) * Q2 i (g j) := by simp only [t', Q2, Q1]; ring
    rw [hEq]
    by_cases hi0 : i = 0
    · subst hi0
      have hne : g j ≠ c := fun h => hij (g.injective (by rw [hg0, h])).symm
      simp only [tc, hne, ↓reduceIte, one_mul]
      exact (hf_true 0 (g j)).mp (hf0 (g j))
    · by_cases hjc : g j = c
      · rw [hjc]; simp only [tc, ↓reduceIte, neg_one_mul]
        have := (hf_false i c).mp (hc_neg i hi0); linarith
      · simp only [tc, hjc, ↓reduceIte, one_mul]
        have hnotf : f i (g j) ≠ false := fun h => by
          rw [hstar i (g j) hi0] at h
          rcases h with h | h
          · exact hjc h
          · exact hij (g.injective h).symm
        have htr : f i (g j) = true := by cases hf : f i (g j) <;> simp_all
        exact (hf_true i (g j)).mp htr

/-- **Lemma A (Curve 1 — Single-Row Lower Bound when every off-diagonal entry is `≥ 2/11`):**
    If `0 ≤ d ≤ 6/11`, `2/11 ≤ x_k ≤ 6/11` (`k = 0..3`), and `d^2 + ∑ x_k^2 = 1`, then:
    (1) `1 ≤ x0 + x1 + x2 + x3 - d`,
    (2) Equality `x0 + x1 + x2 + x3 - d = 1` holds ONLY when `d = 6/11` and the sorted
        4-tuple of `(x0, x1, x2, x3)` is `(2/11, 3/11, 6/11, 6/11)`. -/
private lemma star_row_sum_ge_one (d : ℝ) (x : Fin 4 → ℝ)
    (hd0 : 0 ≤ d) (hdM : d ≤ 6 / 11)
    (hxlo : ∀ k : Fin 4, 2 / 11 ≤ x k)
    (hxhi : ∀ k : Fin 4, x k ≤ 6 / 11)
    (hnorm : d ^ 2 + ∑ k : Fin 4, x k ^ 2 = 1) :
    1 ≤ (∑ k : Fin 4, x k) - d ∧
    ((∑ k : Fin 4, x k) - d = 1 →
      d = 6 / 11 ∧
      ∃ σ : Equiv.Perm (Fin 4),
        x (σ 0) = 6 / 11 ∧ x (σ 1) = 6 / 11 ∧ x (σ 2) = 3 / 11 ∧ x (σ 3) = 2 / 11) := by
  obtain ⟨σ, hx32, hx21, hx10⟩ := sort4_perm_desc x
  have hsum_eq : ∑ k : Fin 4, x k = x (σ 0) + x (σ 1) + x (σ 2) + x (σ 3) := by
    rw [← Equiv.sum_comp σ x, Fin.sum_univ_four]
  have hsq_eq : ∑ k : Fin 4, x k ^ 2 =
      x (σ 0) ^ 2 + x (σ 1) ^ 2 + x (σ 2) ^ 2 + x (σ 3) ^ 2 := by
    rw [← Equiv.sum_comp σ (fun k => x k ^ 2), Fin.sum_univ_four]
  rw [hsum_eq]
  rw [hsq_eq] at hnorm
  set y4 := x (σ 0); set y3 := x (σ 1); set y2 := x (σ 2); set y1 := x (σ 3)
  have hy1_lo : 2 / 11 ≤ y1 := hxlo _; have hy2_lo : 2 / 11 ≤ y2 := hxlo _
  have hy3_lo : 2 / 11 ≤ y3 := hxlo _; have hy4_lo : 2 / 11 ≤ y4 := hxlo _
  have hy3_hi : y3 ≤ 6 / 11 := hxhi _; have hy4_hi : y4 ≤ 6 / 11 := hxhi _
  -- Slacks `a, b, c ≥ 0`
  let a := 6 / 11 - d
  let b := 6 / 11 - y3
  let c := 6 / 11 - y4
  have ha0 : 0 ≤ a := by dsimp only [a]; linarith
  have hb0 : 0 ≤ b := by dsimp only [b]; linarith
  have hc0 : 0 ≤ c := by dsimp only [c]; linarith
  have ha_le : a ≤ 6 / 11 := by dsimp only [a]; linarith
  -- Key 1-line bound `b + c < 3/11` from `(y3 + y4)^2 ≥ 3*y3^2 + y4^2 ≥ 1 - d^2 ≥ 85/121 > 81/121`!
  have hbc_lt : b + c < 3 / 11 := by
    have hd_sq : d ^ 2 ≤ (6 / 11 : ℝ) ^ 2 := by nlinarith only [hd0, hdM]
    have hy1_sq : y1 ^ 2 ≤ y3 ^ 2 := by nlinarith only [hy1_lo, hx32, hx21]
    have hy2_sq : y2 ^ 2 ≤ y3 ^ 2 := by nlinarith only [hy2_lo, hx21]
    have h1 : 85 / 121 ≤ 3 * y3 ^ 2 + y4 ^ 2 := by
      have h36 : (6 / 11 : ℝ) ^ 2 = 36 / 121 := by norm_num
      linarith
    have h2 : 3 * y3 ^ 2 + y4 ^ 2 ≤ (y3 + y4) ^ 2 := by nlinarith only [hy3_lo, hx10]
    have h3 : (9 / 11 : ℝ) ^ 2 < (y3 + y4) ^ 2 := by
      have h81 : (9 / 11 : ℝ) ^ 2 = 81 / 121 := by norm_num
      linarith
    have h4 : 9 / 11 < y3 + y4 := lt_of_sq_lt_sq_nonneg (by linarith) h3
    dsimp only [b, c]; linarith
  -- Key quadratic identity from `(y1 - 2/11)*(y2 - 2/11) ≥ 0`:
  have hprod_nn : 0 ≤ (y1 - 2 / 11) * (y2 - 2 / 11) :=
    mul_nonneg (by linarith) (by linarith)
  have hy12_ident : (y1 + y2 - 2 / 11) ^ 2 - (y1 ^ 2 + y2 ^ 2 - (2 / 11 : ℝ) ^ 2) =
      2 * ((y1 - 2 / 11) * (y2 - 2 / 11)) := by ring
  have hy12_sq : 1 - d ^ 2 - y3 ^ 2 - y4 ^ 2 - (2 / 11 : ℝ) ^ 2 ≤ (y1 + y2 - 2 / 11) ^ 2 := by
    linarith
  have hpoly :
      (1 - d ^ 2 - y3 ^ 2 - y4 ^ 2 - (2 / 11 : ℝ) ^ 2) - (1 + d - y3 - y4 - 2 / 11) ^ 2 =
      a * (18 / 11 - 2 * a + 2 * b + 2 * c) + (b + c) * (6 / 11 - 2 * (b + c)) + 2 * b * c := by
    dsimp only [a, b, c]; ring
  have hterm1 : 0 ≤ a * (18 / 11 - 2 * a + 2 * b + 2 * c) :=
    mul_nonneg ha0 (by linarith)
  have hterm2 : 0 ≤ (b + c) * (6 / 11 - 2 * (b + c)) :=
    mul_nonneg (by linarith) (by linarith)
  have hterm3 : 0 ≤ 2 * b * c := by positivity
  have hge1 : 1 ≤ y4 + y3 + y2 + y1 - d := by
    by_cases hneg : 1 + d - y3 - y4 - 2 / 11 ≤ 0
    · linarith
    · push Not at hneg
      have hsq_le : (1 + d - y3 - y4 - 2 / 11) ^ 2 ≤ (y1 + y2 - 2 / 11) ^ 2 := by linarith
      have hpos : 0 ≤ y1 + y2 - 2 / 11 := by linarith
      have hlin : 1 + d - y3 - y4 - 2 / 11 ≤ y1 + y2 - 2 / 11 := by nlinarith only [hneg, hpos, hsq_le]
      linarith
  refine ⟨hge1, fun heq => ?_⟩
  have hdiff0 : (y1 + y2 - 2 / 11) ^ 2 = (1 + d - y3 - y4 - 2 / 11) ^ 2 := by
    congr 1; linarith
  have ha_zero : a = 0 := by
    by_contra hne
    have hapos : 0 < a := lt_of_le_of_ne ha0 (Ne.symm hne)
    have : 0 < a * (18 / 11 - 2 * a + 2 * b + 2 * c) := mul_pos hapos (by linarith)
    linarith
  have hbc_zero : b + c = 0 := by
    by_contra hne
    have hbcpos : 0 < b + c := lt_of_le_of_ne (by linarith) (Ne.symm hne)
    have : 0 < (b + c) * (6 / 11 - 2 * (b + c)) := mul_pos hbcpos (by linarith)
    linarith
  have hd_eq : d = 6 / 11 := by dsimp only [a] at ha_zero; linarith
  have hy3_eq : y3 = 6 / 11 := by dsimp only [b, c] at hbc_zero hb0 hc0; linarith
  have hy4_eq : y4 = 6 / 11 := by dsimp only [b, c] at hbc_zero hb0 hc0; linarith
  have hprod0 : (y1 - 2 / 11) * (y2 - 2 / 11) = 0 := by linarith
  have hy1_eq : y1 = 2 / 11 := by
    rcases mul_eq_zero.mp hprod0 with h | h
    · linarith
    · linarith
  have hy2_eq : y2 = 3 / 11 := by
    have hsq : y2 ^ 2 = (3 / 11 : ℝ) ^ 2 := by
      rw [hd_eq, hy3_eq, hy4_eq, hy1_eq] at hnorm; linarith
    nlinarith only [hy2_lo, hsq]
  exact ⟨hd_eq, σ, hy4_eq, hy3_eq, hy2_eq, hy1_eq⟩

/-- **Lemma B (Curve 2 — Two-Column 3-Vector Orthogonality Contradiction for `ε < 2/11`):**
    If `0 ≤ ε < 2/11`, `b, q : Fin 3 → ℝ` lie in `[ε, 6/11]`, `∑ b^2 ≥ 1 - (6/11)^2 - ε^2`,
    and `∑ q^2 ≥ 1 - 2*(6/11)^2`, then `∑ b_k * q_k > (6/11)^2 + (6/11)*ε` strictly! -/
private lemma star_two_col_dot_gt (ε : ℝ) (b q : Fin 3 → ℝ)
    (hε0 : 0 ≤ ε) (hεlt : ε < 2 / 11)
    (hb_lo : ∀ k, ε ≤ b k) (hb_hi : ∀ k, b k ≤ 6 / 11)
    (hq_lo : ∀ k, ε ≤ q k) (hq_hi : ∀ k, q k ≤ 6 / 11)
    (hbn : 1 - (6 / 11 : ℝ) ^ 2 - ε ^ 2 ≤ ∑ k : Fin 3, b k ^ 2)
    (hqn : 1 - 2 * (6 / 11 : ℝ) ^ 2 ≤ ∑ k : Fin 3, q k ^ 2) :
    (6 / 11 : ℝ) ^ 2 + (6 / 11 : ℝ) * ε < ∑ k : Fin 3, b k * q k := by
  obtain ⟨σ, τ, hb01, hb12, hq21, hq10, hrearr⟩ := rearr3_min b q
  have hbn' : 1 - (6 / 11 : ℝ) ^ 2 - ε ^ 2 ≤ b (σ 0) ^ 2 + b (σ 1) ^ 2 + b (σ 2) ^ 2 := by
    have heq : ∑ k : Fin 3, b k ^ 2 = ∑ k : Fin 3, b (σ k) ^ 2 :=
      (Equiv.sum_comp σ (fun k => b k ^ 2)).symm
    rw [heq, Fin.sum_univ_three] at hbn; exact hbn
  have hqn' : 1 - 2 * (6 / 11 : ℝ) ^ 2 ≤ q (τ 0) ^ 2 + q (τ 1) ^ 2 + q (τ 2) ^ 2 := by
    have heq : ∑ k : Fin 3, q k ^ 2 = ∑ k : Fin 3, q (τ k) ^ 2 :=
      (Equiv.sum_comp τ (fun k => q k ^ 2)).symm
    rw [heq, Fin.sum_univ_three] at hqn; exact hqn
  set b1 := b (σ 0); set b2 := b (σ 1); set b3 := b (σ 2)
  set q1 := q (τ 0); set q2 := q (τ 1); set q3 := q (τ 2)
  have hb1_lo : ε ≤ b1 := hb_lo _; have hb2_hi : b2 ≤ 6 / 11 := hb_hi _; have hb3_hi : b3 ≤ 6 / 11 := hb_hi _
  have hq1_hi : q1 ≤ 6 / 11 := hq_hi _; have hq2_lo : ε ≤ q2 := hq_lo _; have hq3_lo : ε ≤ q3 := hq_lo _
  -- Lower bound `b2 > 9/22` (so `u = 6/11 - b2 < 3/22`, `3/11 - 2*u > 0`) and `q1 > 3/11`!
  have hε_sq : ε ^ 2 < (2 / 11 : ℝ) ^ 2 := by nlinarith only [hε0, hεlt]
  have hb3_sq : b3 ^ 2 ≤ (6 / 11 : ℝ) ^ 2 := by nlinarith only [hε0, hb1_lo, hb01, hb12, hb3_hi]
  have hb1_sq : b1 ^ 2 ≤ b2 ^ 2 := by nlinarith only [hε0, hb1_lo, hb01]
  have hK : 45 / 121 < 1 - 2 * (6 / 11 : ℝ) ^ 2 - ε ^ 2 := by
    have : (6 / 11 : ℝ) ^ 2 = 36 / 121 ∧ (2 / 11 : ℝ) ^ 2 = 4 / 121 := by norm_num
    linarith
  have hb2_gt : 9 / 22 < b2 := by
    have h1 : 45 / 121 < b1 ^ 2 + b2 ^ 2 := by linarith
    have h3 : (9 / 22 : ℝ) ^ 2 < b2 ^ 2 := by
      have : (9 / 22 : ℝ) ^ 2 = 81 / 484 := by norm_num
      linarith
    exact lt_of_sq_lt_sq_nonneg (by linarith) h3
  have hq1_gt : 3 / 11 < q1 := by
    have hq2_sq : q2 ^ 2 ≤ q1 ^ 2 := by nlinarith only [hε0, hq2_lo, hq10]
    have hq3_sq : q3 ^ 2 ≤ q1 ^ 2 := by nlinarith only [hε0, hq3_lo, hq21, hq10]
    have h1 : 49 / 121 ≤ q1 ^ 2 + q2 ^ 2 + q3 ^ 2 := by
      have : (6 / 11 : ℝ) ^ 2 = 36 / 121 := by norm_num
      linarith
    have h3 : (3 / 11 : ℝ) ^ 2 < q1 ^ 2 := by
      have : (3 / 11 : ℝ) ^ 2 = 9 / 121 := by norm_num
      linarith
    exact lt_of_sq_lt_sq_nonneg (by linarith) h3
  -- Zero-sqrt slope-1 lower bounds: `b1 > 9/11 - b2` and `q2 + q3 > ε + 9/11 - q1`!
  have hb1_gt : 9 / 11 - b2 < b1 := by
    have hdiff_id : b2 ^ 2 + (9 / 11 - b2) ^ 2 = 45 / 121 - 2 * (6 / 11 - b2) * (b2 - 3 / 11) := by ring
    have hprod_nn : 0 ≤ (6 / 11 - b2) * (b2 - 3 / 11) := mul_nonneg (by linarith) (by linarith)
    have h1 : (9 / 11 - b2) ^ 2 < b1 ^ 2 := by linarith
    exact lt_of_sq_lt_sq_nonneg (by linarith) h1
  have hq23_gt : ε + 9 / 11 - q1 < q2 + q3 := by
    have hprod_q : 0 ≤ (q2 - ε) * (q3 - ε) := mul_nonneg (by linarith) (by linarith)
    have h1 : q2 ^ 2 + q3 ^ 2 - ε ^ 2 ≤ (q2 + q3 - ε) ^ 2 := by
      have : (q2 + q3 - ε) ^ 2 - (q2 ^ 2 + q3 ^ 2 - ε ^ 2) = 2 * ((q2 - ε) * (q3 - ε)) := by ring
      linarith
    have hdiff_id : q1 ^ 2 + (9 / 11 - q1) ^ 2 = 45 / 121 - 2 * (6 / 11 - q1) * (q1 - 3 / 11) := by ring
    have hprod_q1 : 0 ≤ (6 / 11 - q1) * (q1 - 3 / 11) := mul_nonneg (by linarith) (by linarith)
    have h2 : (9 / 11 - q1) ^ 2 < (q2 + q3 - ε) ^ 2 := by
      have : (6 / 11 : ℝ) ^ 2 = 36 / 121 ∧ (2 / 11 : ℝ) ^ 2 = 4 / 121 := by norm_num
      linarith
    have h3 : 9 / 11 - q1 < q2 + q3 - ε := lt_of_sq_lt_sq_nonneg (by linarith) h2
    linarith
  -- Combine via `b1*q1 + b2*q2 + b3*q3 ≥ b1*q1 + b2*(q2 + q3)`!
  have hstep1 : b1 * q1 + b2 * (q2 + q3) ≤ b1 * q1 + b2 * q2 + b3 * q3 := by
    have : b2 * q3 ≤ b3 * q3 := mul_le_mul_of_nonneg_right hb12 (by linarith)
    linarith
  have hstep2 : q1 * (9 / 11 - b2) + b2 * (ε + 9 / 11 - q1) < b1 * q1 + b2 * (q2 + q3) := by
    have h1 : q1 * (9 / 11 - b2) < b1 * q1 := by
      have := mul_lt_mul_of_pos_right hb1_gt (by linarith : 0 < q1); linarith
    have h2 : b2 * (ε + 9 / 11 - q1) < b2 * (q2 + q3) :=
      mul_lt_mul_of_pos_left hq23_gt (by linarith)
    linarith
  let u := 6 / 11 - b2
  let v := 6 / 11 - q1
  have hident :
      q1 * (9 / 11 - b2) + b2 * (ε + 9 / 11 - q1) - ((6 / 11 : ℝ) ^ 2 + (6 / 11 : ℝ) * ε) =
      u * (3 / 11 - ε) + v * (3 / 11 - 2 * u) := by
    dsimp only [u, v]; ring
  have hu0 : 0 ≤ u := by dsimp only [u]; linarith
  have hv0 : 0 ≤ v := by dsimp only [v]; linarith
  have hge0 : 0 ≤ u * (3 / 11 - ε) + v * (3 / 11 - 2 * u) :=
    add_nonneg (mul_nonneg hu0 (by linarith)) (mul_nonneg hv0 (by dsimp only [u]; linarith))
  linarith

/-- Key Star-matrix theorem at `M ≤ 6/11`: every Star orthogonal matrix `R ∈ O(5)` with
    `|R i j| ≤ M ≤ 6/11` satisfies `M = 6/11` AND every row of `R` has diagonal `-6/11`
    and off-diagonal multiset `{6/11, 6/11, 3/11, 2/11}`. -/
private lemma star_o5_exact_and_multiset (R : Matrix (Fin 5) (Fin 5) ℝ) (M : ℝ)
    (hQr : R * Rᵀ = 1) (_hQc : Rᵀ * R = 1)
    (hM : ∀ i j : Fin 5, |R i j| ≤ M)
    (hMle : M ≤ 6 / 11)
    (hdiag : ∀ i : Fin 5, R i i < 0)
    (hoff : ∀ i j : Fin 5, i ≠ j → 0 < R i j) :
    M = 6 / 11 ∧
    (∀ i : Fin 5, R i i = -(6 / 11)) ∧
    (∀ i : Fin 5, ∃ σ : Equiv.Perm (Fin 4),
      R i (i.succAbove (σ 0)) = 6 / 11 ∧
      R i (i.succAbove (σ 1)) = 6 / 11 ∧
      R i (i.succAbove (σ 2)) = 3 / 11 ∧
      R i (i.succAbove (σ 3)) = 2 / 11) := by
  classical
  have hR_le : ∀ i j, |R i j| ≤ 6 / 11 := fun i j => le_trans (hM i j) hMle
  -- Pick `(i0, j0)` minimizing `R i j` over all off-diagonal pairs `i ≠ j`
  let offPairs : Finset (Fin 5 × Fin 5) := Finset.univ.filter (fun p => p.1 ≠ p.2)
  have hoff_ne : offPairs.Nonempty := ⟨(0, 1), by simp [offPairs]⟩
  obtain ⟨⟨i0, j0⟩, hmem0, hmin0⟩ :=
    Finset.exists_min_image offPairs (fun p => R p.1 p.2) hoff_ne
  have hi0j0 : i0 ≠ j0 := (Finset.mem_filter.mp hmem0).2
  set ε : ℝ := R i0 j0
  have hε_pos : 0 < ε := hoff i0 j0 hi0j0
  have hε_min : ∀ i j : Fin 5, i ≠ j → ε ≤ R i j := fun i j hij =>
    hmin0 (i, j) (Finset.mem_filter.mpr ⟨Finset.mem_univ _, hij⟩)
  -- Rule out `ε < 2/11` via Lemma B on columns `j0` and `i0`!
  have hε_ge : 2 / 11 ≤ ε := by
    by_contra hεlt; push Not at hεlt
    -- Extract the 3 row indices outside `{i0, j0}` via an embedding `Fin 3 ↪ Fin 5`
    let S3 : Finset (Fin 5) := (Finset.univ.erase i0).erase j0
    have hcard3 : S3.card = 3 := by
      dsimp only [S3]
      rw [Finset.card_erase_of_mem (Finset.mem_erase.mpr ⟨hi0j0.symm, Finset.mem_univ _⟩),
          Finset.card_erase_of_mem (Finset.mem_univ _), Finset.card_univ, Fintype.card_fin]
    have hcard_eq : Fintype.card S3 = 3 := by rw [Fintype.card_coe, hcard3]
    let e : Fin 3 ≃ S3 := (Fintype.equivFinOfCardEq hcard_eq).symm
    let idx : Fin 3 → Fin 5 := fun k => (e k).val
    have hidx_ne_i0 : ∀ k, idx k ≠ i0 := fun k =>
      (Finset.mem_erase.mp (Finset.mem_erase.mp (e k).property).2).1
    have hidx_ne_j0 : ∀ k, idx k ≠ j0 := fun k =>
      (Finset.mem_erase.mp (e k).property).1
    have hsplit5 : ∀ f : Fin 5 → ℝ,
        ∑ r : Fin 5, f r = f i0 + f j0 + ∑ k : Fin 3, f (idx k) := by
      intro f
      have h1 := Finset.add_sum_erase Finset.univ f (Finset.mem_univ i0)
      have h2 := Finset.add_sum_erase (Finset.univ.erase i0) f
        (Finset.mem_erase.mpr ⟨hi0j0.symm, Finset.mem_univ _⟩)
      have h3 : ∑ r ∈ S3, f r = ∑ k : Fin 3, f (idx k) := by
        rw [← Finset.sum_coe_sort S3 f]
        exact (Equiv.sum_comp e (fun x => f x.val)).symm
      dsimp only [S3] at h3; linarith
    let b : Fin 3 → ℝ := fun k => R (idx k) j0
    let q : Fin 3 → ℝ := fun k => R (idx k) i0
    have hb_lo : ∀ k, ε ≤ b k := fun k => hε_min (idx k) j0 (hidx_ne_j0 k)
    have hq_lo : ∀ k, ε ≤ q k := fun k => hε_min (idx k) i0 (hidx_ne_i0 k)
    have hb_hi : ∀ k, b k ≤ 6 / 11 := fun k => le_trans (le_abs_self _) (hR_le _ _)
    have hq_hi : ∀ k, q k ≤ 6 / 11 := fun k => le_trans (le_abs_self _) (hR_le _ _)
    have hcj0 : ∑ r : Fin 5, R r j0 ^ 2 = 1 := by
      have := o5_col_dot R hQr j0 j0; simp only [↓reduceIte] at this; simpa [sq] using this
    have hci0 : ∑ r : Fin 5, R r i0 ^ 2 = 1 := by
      have := o5_col_dot R hQr i0 i0; simp only [↓reduceIte] at this; simpa [sq] using this
    have hcorth : ∑ r : Fin 5, R r j0 * R r i0 = 0 := by
      have := o5_col_dot R hQr j0 i0; simp only [hi0j0.symm, ↓reduceIte] at this; exact this
    rw [hsplit5 (fun r => R r j0 ^ 2)] at hcj0
    rw [hsplit5 (fun r => R r i0 ^ 2)] at hci0
    rw [hsplit5 (fun r => R r j0 * R r i0)] at hcorth
    have hbn : 1 - (6 / 11 : ℝ) ^ 2 - ε ^ 2 ≤ ∑ k : Fin 3, b k ^ 2 := by
      have h1 : R j0 j0 ^ 2 ≤ (6 / 11 : ℝ) ^ 2 := by
        have := sq_le_sq_of_nonneg (abs_nonneg _) (hR_le j0 j0); rwa [sq_abs] at this
      change 1 - (6 / 11 : ℝ) ^ 2 - R i0 j0 ^ 2 ≤ ∑ k : Fin 3, R (idx k) j0 ^ 2
      linarith
    have hqn : 1 - 2 * (6 / 11 : ℝ) ^ 2 ≤ ∑ k : Fin 3, q k ^ 2 := by
      have h1 : R i0 i0 ^ 2 ≤ (6 / 11 : ℝ) ^ 2 := by
        have := sq_le_sq_of_nonneg (abs_nonneg _) (hR_le i0 i0); rwa [sq_abs] at this
      have h2 : R j0 i0 ^ 2 ≤ (6 / 11 : ℝ) ^ 2 := by
        have := sq_le_sq_of_nonneg (abs_nonneg _) (hR_le j0 i0); rwa [sq_abs] at this
      change 1 - 2 * (6 / 11 : ℝ) ^ 2 ≤ ∑ k : Fin 3, R (idx k) i0 ^ 2
      linarith
    have hgt := star_two_col_dot_gt ε b q (le_of_lt hε_pos) hεlt hb_lo hb_hi hq_lo hq_hi hbn hqn
    have hrhs_le : -(R i0 j0 * R i0 i0 + R j0 j0 * R j0 i0) ≤ (6 / 11 : ℝ) ^ 2 + (6 / 11 : ℝ) * ε := by
      have hd0 : -R i0 i0 ≤ 6 / 11 := by
        have := hR_le i0 i0; rwa [abs_of_neg (hdiag i0)] at this
      have hb0 : -R j0 j0 ≤ 6 / 11 := by
        have := hR_le j0 j0; rwa [abs_of_neg (hdiag j0)] at this
      have hq0_pos : 0 < R j0 i0 := hoff j0 i0 hi0j0.symm
      have hq0_le : R j0 i0 ≤ 6 / 11 := le_trans (le_abs_self _) (hR_le j0 i0)
      have hb0_pos : 0 < -R j0 j0 := by linarith [hdiag j0]
      nlinarith
    change (6 / 11 : ℝ) ^ 2 + (6 / 11 : ℝ) * ε < ∑ k : Fin 3, R (idx k) j0 * R (idx k) i0 at hgt
    linarith
  -- Now `ε ≥ 2/11`, so every off-diagonal entry is in `[2/11, 6/11]`! Apply Lemma A to every row!
  let u : Fin 5 → ℝ := fun i => ∑ j : Fin 5, R i j
  have hu_sq_sum : ∑ i : Fin 5, u i ^ 2 = 5 := by
    have h1 : ∑ i : Fin 5, u i ^ 2 = ∑ j : Fin 5, ∑ l : Fin 5, ∑ i : Fin 5, R i j * R i l := by
      calc ∑ i : Fin 5, u i ^ 2
          = ∑ i : Fin 5, (∑ j : Fin 5, R i j) * (∑ l : Fin 5, R i l) :=
            Finset.sum_congr rfl fun i _ => by simp only [u, sq]
        _ = ∑ i : Fin 5, ∑ j : Fin 5, ∑ l : Fin 5, R i j * R i l := by
            refine Finset.sum_congr rfl fun i _ => ?_
            rw [Finset.sum_mul]; refine Finset.sum_congr rfl fun j _ => Finset.mul_sum ..
        _ = ∑ j : Fin 5, ∑ i : Fin 5, ∑ l : Fin 5, R i j * R i l := Finset.sum_comm
        _ = ∑ j : Fin 5, ∑ l : Fin 5, ∑ i : Fin 5, R i j * R i l :=
            Finset.sum_congr rfl fun j _ => Finset.sum_comm
    rw [h1]
    simp_rw [o5_col_dot R hQr, Finset.sum_ite_eq]
    simp
  have hrow_res : ∀ i : Fin 5,
      1 ≤ u i ∧
      (u i = 1 → -R i i = 6 / 11 ∧
        ∃ σ : Equiv.Perm (Fin 4),
          R i (i.succAbove (σ 0)) = 6 / 11 ∧
          R i (i.succAbove (σ 1)) = 6 / 11 ∧
          R i (i.succAbove (σ 2)) = 3 / 11 ∧
          R i (i.succAbove (σ 3)) = 2 / 11) := by
    intro i
    have hni : (-R i i) ^ 2 + ∑ k : Fin 4, R i (i.succAbove k) ^ 2 = 1 := by
      have h1 := o5_row_dot R hQr i i; simp only [↓reduceIte] at h1
      have h2 := Fin.sum_univ_succAbove (fun j => R i j ^ 2) i
      have hsq : ∑ j : Fin 5, R i j ^ 2 = 1 := by simpa [sq] using h1
      linarith [show (-R i i) ^ 2 = R i i ^ 2 by ring]
    have hui : u i = (∑ k : Fin 4, R i (i.succAbove k)) - (-R i i) := by
      have := Fin.sum_univ_succAbove (fun j => R i j) i
      simp only [u]; linarith
    rw [hui]
    exact star_row_sum_ge_one (-R i i) (fun k => R i (i.succAbove k))
      (by linarith [hdiag i])
      (by have := hR_le i i; rwa [abs_of_neg (hdiag i)] at this)
      (fun k => le_trans hε_ge (hε_min i (i.succAbove k) (Fin.succAbove_ne i k).symm))
      (fun k => le_trans (le_abs_self _) (hR_le i (i.succAbove k)))
      hni
  have hu_eq1 : ∀ i : Fin 5, u i = 1 := by
    have hsq_ge : ∀ i : Fin 5, 1 ≤ u i ^ 2 := fun i => by have := (hrow_res i).1; nlinarith
    have hzero : ∑ i : Fin 5, (u i ^ 2 - 1) = 0 := by
      rw [Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul, Finset.card_univ, Fintype.card_fin]
      norm_num; linarith
    intro i
    have hi0 := (Finset.sum_eq_zero_iff_of_nonneg fun k _ => sub_nonneg.mpr (hsq_ge k)).mp
      hzero i (Finset.mem_univ i)
    have hge := (hrow_res i).1
    nlinarith
  have hdiag_eq : ∀ i : Fin 5, R i i = -(6 / 11) := fun i => by
    have := ((hrow_res i).2 (hu_eq1 i)).1; linarith
  have hM_eq : M = 6 / 11 := by
    have h1 := hM 0 0
    rw [hdiag_eq 0, abs_neg, abs_of_pos (by norm_num : (0 : ℝ) < 6 / 11)] at h1
    exact le_antisymm hMle h1
  exact ⟨hM_eq, hdiag_eq, fun i => ((hrow_res i).2 (hu_eq1 i)).2⟩

/-- **Global Minimax Coherence of `O(5)` (`μ*(O(5)) = 6/11`):**
    Every `Q ∈ O(5)` (`Q * Qᵀ = 1`) with `∀ i j, |Q i j| ≤ M` satisfies `(6 / 11 : ℝ) ≤ M`. -/
theorem minimax_flat_orth_O5_exact
    (Q : Matrix (Fin 5) (Fin 5) ℝ) (M : ℝ)
    (hQ : Q * Qᵀ = 1)
    (hM : ∀ i j : Fin 5, |Q i j| ≤ M) :
    (6 / 11 : ℝ) ≤ M := by
  by_contra hlt
  push Not at hlt
  have hM0 : 0 ≤ M := le_trans (abs_nonneg (Q 0 0)) (hM 0 0)
  have hM13 : 13 * M ^ 2 < 4 := by nlinarith
  obtain ⟨g, s, t, _, _, hRqr, hRqc, hRM, hdiag, hoff⟩ := o5_star_reduction Q M hQ hM hM13
  have hMeq := (star_o5_exact_and_multiset _ M hRqr hRqc hRM (le_of_lt hlt) hdiag hoff).1
  linarith

/-- **Exact Rational Attainment on `O(5)`:** `Q5_circ ∈ O(5)` attains coherence `6/11`. -/
theorem Q5_circ_orthogonal_and_flat :
    Q5_circ * Q5_circᵀ = 1 ∧
    Q5_circᵀ * Q5_circ = 1 ∧
    (∀ i j : Fin 5, |Q5_circ i j| ≤ 6 / 11) ∧
    (∃ i j : Fin 5, |Q5_circ i j| = 6 / 11) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · ext i j
    fin_cases i <;> fin_cases j <;>
      simp [Q5_circ, Matrix.mul_apply, Matrix.transpose_apply, Fin.sum_univ_five] <;>
      norm_num
  · ext i j
    fin_cases i <;> fin_cases j <;>
      simp [Q5_circ, Matrix.mul_apply, Matrix.transpose_apply, Fin.sum_univ_five] <;>
      norm_num
  · intro i j
    fin_cases i <;> fin_cases j <;> simp [Q5_circ] <;> norm_num
  · exact ⟨0, 0, by simp [Q5_circ]; norm_num⟩

/-! ### Part 4: Finite Classification Kernel & Global Uniqueness of `Q5_circ` -/

/-- Integer Star-row parameterized by the positions `(p3, p2)` of `3` and `2` in row `i`. -/
private def starRowInt (i p3 p2 j : Fin 5) : ℤ :=
  if j = i then -6 else if j = p3 then 3 else if j = p2 then 2 else 6

private def starDotInt (r1 r2 : Fin 5 → ℤ) : ℤ :=
  r1 0 * r2 0 + r1 1 * r2 1 + r1 2 * r2 2 + r1 3 * r2 3 + r1 4 * r2 4

private def validRowPair (i : Fin 5) (p : Fin 5 × Fin 5) : Bool :=
  decide (p.1 ≠ i ∧ p.2 ≠ i ∧ p.1 ≠ p.2 ∧
    starDotInt (starRowInt 0 1 2) (starRowInt i p.1 p.2) = 0)

private lemma validRowPair_1 : ∀ a b : Fin 5,
    validRowPair 1 (a, b) = true → (a, b) = (2, 3) ∨ (a, b) = (2, 4) := by decide
private lemma validRowPair_2 : ∀ a b : Fin 5,
    validRowPair 2 (a, b) = true → (a, b) = (3, 4) ∨ (a, b) = (4, 3) := by decide
private lemma validRowPair_3 : ∀ a b : Fin 5,
    validRowPair 3 (a, b) = true → (a, b) = (0, 1) ∨ (a, b) = (4, 0) := by decide
private lemma validRowPair_4 : ∀ a b : Fin 5,
    validRowPair 4 (a, b) = true → (a, b) = (0, 1) ∨ (a, b) = (3, 0) := by decide

/-- Pure-kernel classification of all orthogonal `5×5` integer Star matrices with
    row 0 = `(-6, 3, 2, 6, 6)`: ONLY `Q5_circ` and its `(3 4)`-conjugate exist!
    Reduces via `validRowPair_{1..4}` to `2^4 = 16` instantaneous kernel checks. -/
private lemma star_int_uniqueness_kernel
    (p1 p2 p3 p4 : Fin 5 × Fin 5)
    (hv1 : validRowPair 1 p1 = true)
    (hv2 : validRowPair 2 p2 = true)
    (hv3 : validRowPair 3 p3 = true)
    (hv4 : validRowPair 4 p4 = true)
    (h12 : starDotInt (starRowInt 1 p1.1 p1.2) (starRowInt 2 p2.1 p2.2) = 0)
    (h13 : starDotInt (starRowInt 1 p1.1 p1.2) (starRowInt 3 p3.1 p3.2) = 0)
    (h14 : starDotInt (starRowInt 1 p1.1 p1.2) (starRowInt 4 p4.1 p4.2) = 0)
    (h23 : starDotInt (starRowInt 2 p2.1 p2.2) (starRowInt 3 p3.1 p3.2) = 0)
    (h24 : starDotInt (starRowInt 2 p2.1 p2.2) (starRowInt 4 p4.1 p4.2) = 0)
    (h34 : starDotInt (starRowInt 3 p3.1 p3.2) (starRowInt 4 p4.1 p4.2) = 0) :
    (p1 = (2, 3) ∧ p2 = (3, 4) ∧ p3 = (4, 0) ∧ p4 = (0, 1)) ∨
    (p1 = (2, 4) ∧ p2 = (4, 3) ∧ p3 = (0, 1) ∧ p4 = (3, 0)) := by
  rcases p1 with ⟨a1, b1⟩; rcases p2 with ⟨a2, b2⟩
  rcases p3 with ⟨a3, b3⟩; rcases p4 with ⟨a4, b4⟩
  rcases validRowPair_1 a1 b1 hv1 with h1 | h1 <;>
  rcases validRowPair_2 a2 b2 hv2 with h2 | h2 <;>
  rcases validRowPair_3 a3 b3 hv3 with h3 | h3 <;>
  rcases validRowPair_4 a4 b4 hv4 with h4 | h4 <;>
  simp only [Prod.mk.injEq] at h1 h2 h3 h4 <;>
  obtain ⟨rfl, rfl⟩ := h1 <;> obtain ⟨rfl, rfl⟩ := h2 <;>
  obtain ⟨rfl, rfl⟩ := h3 <;> obtain ⟨rfl, rfl⟩ := h4 <;>
    first
    | exact Or.inl ⟨rfl, rfl, rfl, rfl⟩
    | exact Or.inr ⟨rfl, rfl, rfl, rfl⟩
    | (exfalso; revert h12 h13 h14 h23 h24 h34; decide)

/-- **Global Uniqueness on `O(5)`:** Every minimax-optimal `Q ∈ O(5)` (`|Q i j| ≤ 6/11`)
    equals `Q5_circ` up to row/column permutations and row/column sign flips. -/
theorem minimax_flat_orth_O5_unique
    (Q : Matrix (Fin 5) (Fin 5) ℝ)
    (hQ : Q * Qᵀ = 1)
    (hM : ∀ i j : Fin 5, |Q i j| ≤ 6 / 11) :
    ∃ (σ τ : Equiv.Perm (Fin 5)) (s t : Fin 5 → ℝ),
      (∀ i : Fin 5, s i = 1 ∨ s i = -1) ∧
      (∀ j : Fin 5, t j = 1 ∨ t j = -1) ∧
      ∀ i j : Fin 5, Q i j = s i * t j * Q5_circ (σ i) (τ j) := by
  have hM13 : 13 * (6 / 11 : ℝ) ^ 2 < 4 := by norm_num
  obtain ⟨g, s0, t0, hs0_pm, ht0_pm, hRqr, hRqc, hRM, hdiag, hoff⟩ :=
    o5_star_reduction Q (6 / 11) hQ hM hM13
  let R : Matrix (Fin 5) (Fin 5) ℝ := fun i j => s0 i * t0 j * Q i (g j)
  obtain ⟨_, hRdiag, hRrows⟩ :=
    star_o5_exact_and_multiset R (6 / 11) hRqr hRqc hRM le_rfl hdiag hoff
  -- Pick a permutation `π : Equiv.Perm (Fin 5)` sending `(0, 1, 2)` to `(0, pos3_row0, pos2_row0)`
  obtain ⟨σ0, h00, h01, h02, h03⟩ := hRrows 0
  let π : Equiv.Perm (Fin 5) :=
    { toFun := fun i =>
        match i.val with
        | 0 => 0
        | 1 => (0 : Fin 5).succAbove (σ0 2)
        | 2 => (0 : Fin 5).succAbove (σ0 3)
        | 3 => (0 : Fin 5).succAbove (σ0 0)
        | _ => (0 : Fin 5).succAbove (σ0 1)
      invFun := fun j =>
        if h : j = 0 then 0
        else match (σ0.symm (j.pred h)).val with
        | 2 => 1
        | 3 => 2
        | 0 => 3
        | _ => 4
      left_inv := fun i => by
        fin_cases i
        · simp
        · simp
        · simp
        · simp
        · simp
      right_inv := fun j => by
        by_cases hj : j = 0
        · simp [hj]
        · simp only [hj, ↓reduceDIte]
          have hσk : σ0 (σ0.symm (j.pred hj)) = j.pred hj := Equiv.apply_symm_apply σ0 _
          have hsucc : (0 : Fin 5).succAbove (j.pred hj) = j := by
            simp [Fin.succAbove, Fin.succ_pred]
          rcases fin4_cases (σ0.symm (j.pred hj)) with hk | hk | hk | hk <;>
            (rw [hk] at hσk ⊢; simp [hσk, hsucc]) }
  -- Conjugate `R` by `π`: `R1 i j := R (π i) (π j)` has row 0 = `(-6, 3, 2, 6, 6)/11`!
  let R1 : Matrix (Fin 5) (Fin 5) ℝ := fun i j => R (π i) (π j)
  have hR1_rdot : ∀ i k : Fin 5, ∑ j : Fin 5, R1 i j * R1 k j = if i = k then 1 else 0 := by
    intro i k
    have h1 := Equiv.sum_comp π (fun j => R (π i) j * R (π k) j)
    simpa [R1, o5_row_dot R hRqr (π i) (π k), π.injective.eq_iff] using h1
  -- Extract unique `(p3 i, p2 i)` for every row `i` of `R1`
  have hR1_row : ∀ i : Fin 5, ∃ p3 p2 : Fin 5,
      p3 ≠ i ∧ p2 ≠ i ∧ p3 ≠ p2 ∧
      ∀ j : Fin 5, R1 i j = (starRowInt i p3 p2 j : ℝ) / 11 := by
    intro i
    obtain ⟨σi, hi0, hi1, hi2, hi3⟩ := hRrows (π i)
    let p3 : Fin 5 := π.symm ((π i).succAbove (σi 2))
    let p2 : Fin 5 := π.symm ((π i).succAbove (σi 3))
    have hp3_ne : p3 ≠ i := fun h => by
      have := congr_arg π h; simp only [p3, Equiv.apply_symm_apply] at this
      exact Fin.succAbove_ne (π i) (σi 2) this
    have hp2_ne : p2 ≠ i := fun h => by
      have := congr_arg π h; simp only [p2, Equiv.apply_symm_apply] at this
      exact Fin.succAbove_ne (π i) (σi 3) this
    have hp32_ne : p3 ≠ p2 := fun h => by
      have h1 := congr_arg π h; simp only [p3, p2, Equiv.apply_symm_apply] at h1
      have h2 := σi.injective (Fin.succAbove_right_injective h1)
      simp at h2
    refine ⟨p3, p2, hp3_ne, hp2_ne, hp32_ne, fun j => ?_⟩
    by_cases hji : j = i
    · subst hji; simp only [R1, starRowInt, ↓reduceIte, hRdiag]; norm_num
    · have hne_π : π j ≠ π i := fun h => hji (π.injective h)
      obtain ⟨k, hk⟩ := Fin.exists_succAbove_eq hne_π
      let m : Fin 4 := σi.symm k
      have hkm : σi m = k := Equiv.apply_symm_apply σi k
      have hπj : π j = (π i).succAbove (σi m) := by rw [hkm, hk]
      have hR1j : R1 i j = R (π i) ((π i).succAbove (σi m)) := by simp only [R1, hπj]
      have hj_p3 : j = p3 ↔ m = 2 := by
        constructor
        · intro h; subst h; simp only [p3, Equiv.apply_symm_apply] at hπj
          exact σi.injective (Fin.succAbove_right_injective hπj.symm)
        · intro hm; apply π.injective; rw [hm] at hπj; simpa [p3] using hπj
      have hj_p2 : j = p2 ↔ m = 3 := by
        constructor
        · intro h; subst h; simp only [p2, Equiv.apply_symm_apply] at hπj
          exact σi.injective (Fin.succAbove_right_injective hπj.symm)
        · intro hm; apply π.injective; rw [hm] at hπj; simpa [p2] using hπj
      rw [hR1j]
      rcases fin4_cases m with hm | hm | hm | hm
      · have hn3 : j ≠ p3 := fun h => by have := hj_p3.mp h; rw [hm] at this; exact absurd this (by decide)
        have hn2 : j ≠ p2 := fun h => by have := hj_p2.mp h; rw [hm] at this; exact absurd this (by decide)
        simp only [starRowInt, hji, hn3, hn2, ↓reduceIte]; rw [hm, hi0]; norm_num
      · have hn3 : j ≠ p3 := fun h => by have := hj_p3.mp h; rw [hm] at this; exact absurd this (by decide)
        have hn2 : j ≠ p2 := fun h => by have := hj_p2.mp h; rw [hm] at this; exact absurd this (by decide)
        simp only [starRowInt, hji, hn3, hn2, ↓reduceIte]; rw [hm, hi1]; norm_num
      · have h3 : j = p3 := hj_p3.mpr hm
        simp only [starRowInt, h3, hp3_ne, ↓reduceIte]; rw [hm, hi2]; norm_num
      · have h2 : j = p2 := hj_p2.mpr hm
        simp only [starRowInt, h2, hp2_ne, hp32_ne.symm, ↓reduceIte]; rw [hm, hi3]; norm_num
  -- Row 0 of `R1` is explicitly `(starRowInt 0 1 2 j) / 11`
  have hR1_0 : ∀ j : Fin 5, R1 0 j = (starRowInt 0 1 2 j : ℝ) / 11 := fun j => by
    rcases fin5_cases j with rfl | rfl | rfl | rfl | rfl
    · change R 0 0 = ((-6 : ℤ) : ℝ) / 11; rw [hRdiag 0]; norm_num
    · change R 0 ((0 : Fin 5).succAbove (σ0 2)) = ((3 : ℤ) : ℝ) / 11; rw [h02]; norm_num
    · change R 0 ((0 : Fin 5).succAbove (σ0 3)) = ((2 : ℤ) : ℝ) / 11; rw [h03]; norm_num
    · change R 0 ((0 : Fin 5).succAbove (σ0 0)) = ((6 : ℤ) : ℝ) / 11; rw [h00]; norm_num
    · change R 0 ((0 : Fin 5).succAbove (σ0 1)) = ((6 : ℤ) : ℝ) / 11; rw [h01]; norm_num
  obtain ⟨p1a, p1b, hp1a, hp1b, hp1ab, hR1_1⟩ := hR1_row 1
  obtain ⟨p2a, p2b, hp2a, hp2b, hp2ab, hR1_2⟩ := hR1_row 2
  obtain ⟨p3a, p3b, hp3a, hp3b, hp3ab, hR1_3⟩ := hR1_row 3
  obtain ⟨p4a, p4b, hp4a, hp4b, hp4ab, hR1_4⟩ := hR1_row 4
  have hdot_int : ∀ (i k : Fin 5) (r1 r2 : Fin 5 → ℤ), i ≠ k →
      (∀ j, R1 i j = (r1 j : ℝ) / 11) → (∀ j, R1 k j = (r2 j : ℝ) / 11) →
      starDotInt r1 r2 = 0 := by
    intro i k r1 r2 hik h1 h2
    have hd := hR1_rdot i k; simp only [hik, ↓reduceIte] at hd
    rw [Fin.sum_univ_five] at hd
    simp_rw [h1, h2] at hd
    have hreal : (starDotInt r1 r2 : ℝ) = 0 := by
      simp only [starDotInt, Int.cast_add, Int.cast_mul]; linarith
    exact_mod_cast hreal
  have hv1 : validRowPair 1 (p1a, p1b) = true := by
    simp only [validRowPair, decide_eq_true_eq]
    exact ⟨hp1a, hp1b, hp1ab, hdot_int 0 1 _ _ (by decide) hR1_0 hR1_1⟩
  have hv2 : validRowPair 2 (p2a, p2b) = true := by
    simp only [validRowPair, decide_eq_true_eq]
    exact ⟨hp2a, hp2b, hp2ab, hdot_int 0 2 _ _ (by decide) hR1_0 hR1_2⟩
  have hv3 : validRowPair 3 (p3a, p3b) = true := by
    simp only [validRowPair, decide_eq_true_eq]
    exact ⟨hp3a, hp3b, hp3ab, hdot_int 0 3 _ _ (by decide) hR1_0 hR1_3⟩
  have hv4 : validRowPair 4 (p4a, p4b) = true := by
    simp only [validRowPair, decide_eq_true_eq]
    exact ⟨hp4a, hp4b, hp4ab, hdot_int 0 4 _ _ (by decide) hR1_0 hR1_4⟩
  have hclass := star_int_uniqueness_kernel (p1a, p1b) (p2a, p2b) (p3a, p3b) (p4a, p4b)
    hv1 hv2 hv3 hv4
    (hdot_int 1 2 _ _ (by decide) hR1_1 hR1_2)
    (hdot_int 1 3 _ _ (by decide) hR1_1 hR1_3)
    (hdot_int 1 4 _ _ (by decide) hR1_1 hR1_4)
    (hdot_int 2 3 _ _ (by decide) hR1_2 hR1_3)
    (hdot_int 2 4 _ _ (by decide) hR1_2 hR1_4)
    (hdot_int 3 4 _ _ (by decide) hR1_3 hR1_4)
  -- Express `Q` in terms of `R1`: `Q i j = s0 i * t0 (g.symm j) * R1 (π.symm i) (π.symm (g.symm j))`
  have hQ_from_R1 : ∀ i j : Fin 5,
      Q i j = s0 i * t0 (g.symm j) * R1 (π.symm i) (π.symm (g.symm j)) := fun i j => by
    have hR1_eq : R1 (π.symm i) (π.symm (g.symm j)) = s0 i * t0 (g.symm j) * Q i j := by
      simp [R1, R]
    have hs2 : s0 i ^ 2 = 1 := by rcases hs0_pm i with h | h <;> rw [h] <;> norm_num
    have ht2 : t0 (g.symm j) ^ 2 = 1 := by rcases ht0_pm (g.symm j) with h | h <;> rw [h] <;> norm_num
    rw [hR1_eq]
    symm
    calc s0 i * t0 (g.symm j) * (s0 i * t0 (g.symm j) * Q i j)
        = (s0 i ^ 2) * (t0 (g.symm j) ^ 2) * Q i j := by ring
      _ = Q i j := by rw [hs2, ht2]; ring
  have hfin5 : ∀ x : Fin 5, x = 0 ∨ x = 1 ∨ x = 2 ∨ x = 3 ∨ x = 4 := by decide
  rcases hclass with ⟨h1, h2, h3, h4⟩ | ⟨h1, h2, h3, h4⟩
  · -- Case 1: `R1 = Q5_circ` directly!
    have hp1a' : p1a = 2 := congr_arg Prod.fst h1; have hp1b' : p1b = 3 := congr_arg Prod.snd h1
    have hp2a' : p2a = 3 := congr_arg Prod.fst h2; have hp2b' : p2b = 4 := congr_arg Prod.snd h2
    have hp3a' : p3a = 4 := congr_arg Prod.fst h3; have hp3b' : p3b = 0 := congr_arg Prod.snd h3
    have hp4a' : p4a = 0 := congr_arg Prod.fst h4; have hp4b' : p4b = 1 := congr_arg Prod.snd h4
    have hR1_eq_Q5 : ∀ a b : Fin 5, R1 a b = Q5_circ a b := fun a b => by
      rcases hfin5 a with rfl | rfl | rfl | rfl | rfl
      · rw [hR1_0 b]; rcases hfin5 b with rfl | rfl | rfl | rfl | rfl <;> simp [starRowInt, Q5_circ, neg_div]
      · rw [hR1_1 b, hp1a', hp1b']; rcases hfin5 b with rfl | rfl | rfl | rfl | rfl <;> simp [starRowInt, Q5_circ, neg_div]
      · rw [hR1_2 b, hp2a', hp2b']; rcases hfin5 b with rfl | rfl | rfl | rfl | rfl <;> simp [starRowInt, Q5_circ, neg_div]
      · rw [hR1_3 b, hp3a', hp3b']; rcases hfin5 b with rfl | rfl | rfl | rfl | rfl <;> simp [starRowInt, Q5_circ, neg_div]
      · rw [hR1_4 b, hp4a', hp4b']; rcases hfin5 b with rfl | rfl | rfl | rfl | rfl <;> simp [starRowInt, Q5_circ, neg_div]
    refine ⟨π.symm, g.symm.trans π.symm, s0, fun j => t0 (g.symm j), hs0_pm, fun j => ht0_pm _, ?_⟩
    intro i j; rw [hQ_from_R1 i j, hR1_eq_Q5]; rfl
  · -- Case 2: `R1 a b = Q5_circ (swap 3 4 a) (swap 3 4 b)`!
    have hp1a' : p1a = 2 := congr_arg Prod.fst h1; have hp1b' : p1b = 4 := congr_arg Prod.snd h1
    have hp2a' : p2a = 4 := congr_arg Prod.fst h2; have hp2b' : p2b = 3 := congr_arg Prod.snd h2
    have hp3a' : p3a = 0 := congr_arg Prod.fst h3; have hp3b' : p3b = 1 := congr_arg Prod.snd h3
    have hp4a' : p4a = 3 := congr_arg Prod.fst h4; have hp4b' : p4b = 0 := congr_arg Prod.snd h4
    let sw : Equiv.Perm (Fin 5) := Equiv.swap 3 4
    have hR1_eq_Q5 : ∀ a b : Fin 5, R1 a b = Q5_circ (sw a) (sw b) := fun a b => by
      rcases hfin5 a with rfl | rfl | rfl | rfl | rfl
      · rw [hR1_0 b]; rcases hfin5 b with rfl | rfl | rfl | rfl | rfl <;> simp [starRowInt, Q5_circ, sw, Equiv.swap_apply_def, neg_div]
      · rw [hR1_1 b, hp1a', hp1b']; rcases hfin5 b with rfl | rfl | rfl | rfl | rfl <;> simp [starRowInt, Q5_circ, sw, Equiv.swap_apply_def, neg_div]
      · rw [hR1_2 b, hp2a', hp2b']; rcases hfin5 b with rfl | rfl | rfl | rfl | rfl <;> simp [starRowInt, Q5_circ, sw, Equiv.swap_apply_def, neg_div]
      · rw [hR1_3 b, hp3a', hp3b']; rcases hfin5 b with rfl | rfl | rfl | rfl | rfl <;> simp [starRowInt, Q5_circ, sw, Equiv.swap_apply_def, neg_div]
      · rw [hR1_4 b, hp4a', hp4b']; rcases hfin5 b with rfl | rfl | rfl | rfl | rfl <;> simp [starRowInt, Q5_circ, sw, Equiv.swap_apply_def, neg_div]
    refine ⟨π.symm.trans sw, (g.symm.trans π.symm).trans sw, s0, fun j => t0 (g.symm j),
      hs0_pm, fun j => ht0_pm _, ?_⟩
    intro i j; rw [hQ_from_R1 i j, hR1_eq_Q5]; rfl

/-! ### Part 5: Universal All-Odd-`r ≥ 5` Strict Stiefel-vs-Orthogonal Gap -/

/-- Exact Louvre slack equality rigidity on a `Finset T`:
    if `0 ≤ x j ≤ M` for all `j ∈ T`, then
    `(∑_T x_j^2) - (|T| - 1) * M^2 ≤ (M - ∑_T (M - x_j))^2`,
    and EQUALITY holds ONLY if at most one `j ∈ T` has `x j < M`. -/
private lemma louvre_finset_slack_rigid {ι : Type*} [DecidableEq ι] (T : Finset ι)
    (x : ι → ℝ) (M : ℝ) (hxM : ∀ j ∈ T, x j ≤ M) :
    (∑ j ∈ T, x j ^ 2) - ((T.card : ℝ) - 1) * M ^ 2 ≤
      (M - ((T.card : ℝ) * M - ∑ j ∈ T, x j)) ^ 2 ∧
    ((∑ j ∈ T, x j ^ 2) - ((T.card : ℝ) - 1) * M ^ 2 =
      (M - ((T.card : ℝ) * M - ∑ j ∈ T, x j)) ^ 2 →
      ∀ i ∈ T, ∀ j ∈ T, i ≠ j → x i = M ∨ x j = M) := by
  set d : ι → ℝ := fun j => M - x j
  have hd0 : ∀ j ∈ T, 0 ≤ d j := fun j hj => sub_nonneg.mpr (hxM j hj)
  have hsum_d : ∑ j ∈ T, d j = (T.card : ℝ) * M - ∑ j ∈ T, x j := by
    simp only [d, Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul]
  have hdiff : (∑ j ∈ T, d j) ^ 2 - ∑ j ∈ T, d j ^ 2 =
      ∑ i ∈ T, ∑ j ∈ T, (if i = j then (0 : ℝ) else d i * d j) := by
    rw [sq, Finset.sum_mul]
    have h1 : ∀ i ∈ T, d i * (∑ j ∈ T, d j) - d i ^ 2 =
        ∑ j ∈ T, (if i = j then (0 : ℝ) else d i * d j) := by
      intro i hi
      rw [Finset.mul_sum]
      have hite : ∀ j ∈ T, d i * d j =
          (if i = j then d i * d j else 0) + (if i = j then 0 else d i * d j) := by
        intro j _; by_cases h : i = j <;> simp [h]
      have hsp : ∑ j ∈ T, d i * d j =
          d i * d i + ∑ j ∈ T, (if i = j then (0 : ℝ) else d i * d j) := by
        rw [Finset.sum_congr rfl hite, Finset.sum_add_distrib]; simp [hi]
      linarith [show d i ^ 2 = d i * d i by ring]
    rw [← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl h1
  have hterm_nn : ∀ i ∈ T, ∀ j ∈ T, 0 ≤ (if i = j then (0 : ℝ) else d i * d j) := by
    intro i hi j hj; split_ifs
    · exact le_refl 0
    · exact mul_nonneg (hd0 i hi) (hd0 j hj)
  have hnonneg : 0 ≤ ∑ i ∈ T, ∑ j ∈ T, (if i = j then (0 : ℝ) else d i * d j) :=
    Finset.sum_nonneg fun i hi => Finset.sum_nonneg fun j hj => hterm_nn i hi j hj
  have hexp : ∑ j ∈ T, d j ^ 2 =
      (T.card : ℝ) * M ^ 2 - 2 * M * (∑ j ∈ T, x j) + ∑ j ∈ T, x j ^ 2 := by
    have hpt : ∀ j ∈ T, d j ^ 2 = M ^ 2 - 2 * M * x j + x j ^ 2 := fun j _ => by simp [d]; ring
    rw [Finset.sum_congr rfl hpt, Finset.sum_add_distrib, Finset.sum_sub_distrib,
        Finset.sum_const, nsmul_eq_mul, ← Finset.mul_sum]
  have hgoal : (M - ∑ j ∈ T, d j) ^ 2 - ((∑ j ∈ T, x j ^ 2) - ((T.card : ℝ) - 1) * M ^ 2) =
      (∑ j ∈ T, d j) ^ 2 - ∑ j ∈ T, d j ^ 2 := by
    rw [hsum_d, hexp]; ring
  rw [← hsum_d]
  refine ⟨by linarith, fun heq i hi j hj hij => ?_⟩
  have htot0 : ∑ a ∈ T, ∑ b ∈ T, (if a = b then (0 : ℝ) else d a * d b) = 0 := by linarith
  have hi0 : ∑ b ∈ T, (if i = b then (0 : ℝ) else d i * d b) = 0 :=
    (Finset.sum_eq_zero_iff_of_nonneg fun a ha => Finset.sum_nonneg fun b hb => hterm_nn a ha b hb).mp
      htot0 i hi
  have hij0 : (if i = j then (0 : ℝ) else d i * d j) = 0 :=
    (Finset.sum_eq_zero_iff_of_nonneg fun b hb => hterm_nn i hi b hb).mp hi0 j hj
  simp only [hij, ↓reduceIte] at hij0
  rcases mul_eq_zero.mp hij0 with h | h
  · left; simp only [d] at h; linarith
  · right; simp only [d] at h; linarith

/-- Rigidity at the Stiefel bound `4 = (8k + 1) * M^2` for any two orthonormal vectors `u, v ∈ ℝ^{2k+1}`:
    each vector has a unique coordinate of magnitude `M / 2` and all other `2k` coordinates of
    magnitude `M`, and their unique `M / 2` coordinates are DISTINCT. -/
private lemma odd_stiefel_pair_rigidity (k : ℕ) (_hk : 1 ≤ k)
    (u v : Fin (2 * k + 1) → ℝ) (M : ℝ)
    (hMpos : 0 < M)
    (hu : ∑ j : Fin (2 * k + 1), u j ^ 2 = 1)
    (hv : ∑ j : Fin (2 * k + 1), v j ^ 2 = 1)
    (huv : ∑ j : Fin (2 * k + 1), u j * v j = 0)
    (huM : ∀ j : Fin (2 * k + 1), |u j| ≤ M)
    (hvM : ∀ j : Fin (2 * k + 1), |v j| ≤ M)
    (hMle : (8 * (k : ℝ) + 1) * M ^ 2 ≤ 4) :
    (8 * (k : ℝ) + 1) * M ^ 2 = 4 ∧
    ∃ ju jv : Fin (2 * k + 1),
      ju ≠ jv ∧
      |u ju| = M / 2 ∧ (∀ j, j ≠ ju → |u j| = M) ∧
      |v jv| = M / 2 ∧ (∀ j, j ≠ jv → |v j| = M) := by
  classical
  -- Partition `Fin (2*k+1)` into `S` (`card ≤ k`) and `T` (`card ≥ k+1`) balancing `|u j| * |v j|`
  have hpart : ∀ (S T : Finset (Fin (2 * k + 1))),
      Disjoint S T → S ∪ T = Finset.univ → S.card ≤ k →
      ∑ j ∈ S, |u j| * |v j| = ∑ j ∈ T, |u j| * |v j| →
      (8 * (k : ℝ) + 1) * M ^ 2 = 4 ∧
      ∃ ju jv : Fin (2 * k + 1),
        ju ≠ jv ∧
        |u ju| = M / 2 ∧ (∀ j, j ≠ ju → |u j| = M) ∧
        |v jv| = M / 2 ∧ (∀ j, j ≠ jv → |v j| = M) := by
    intro S T hdisj hcov hScard heq
    set x : Fin (2 * k + 1) → ℝ := fun j => |u j|
    set y : Fin (2 * k + 1) → ℝ := fun j => |v j|
    have hxn : ∑ j, x j ^ 2 = 1 := by simpa [x, sq_abs] using hu
    have hyn : ∑ j, y j ^ 2 = 1 := by simpa [y, sq_abs] using hv
    have hcard_sum : S.card + T.card = 2 * k + 1 := by
      have := Finset.card_union_of_disjoint hdisj
      rw [hcov, Finset.card_univ, Fintype.card_fin] at this; omega
    have hS_real : (S.card : ℝ) ≤ (k : ℝ) := by exact_mod_cast hScard
    have hST_real : (S.card : ℝ) + (T.card : ℝ) = 2 * (k : ℝ) + 1 := by exact_mod_cast hcard_sum
    have hS_xsq : ∑ j ∈ S, x j ^ 2 ≤ (S.card : ℝ) * M ^ 2 := by
      calc ∑ j ∈ S, x j ^ 2 ≤ ∑ _j ∈ S, M ^ 2 :=
            Finset.sum_le_sum fun j _ => sq_le_sq_of_nonneg (abs_nonneg _) (huM j)
        _ = (S.card : ℝ) * M ^ 2 := by rw [Finset.sum_const, nsmul_eq_mul]
    have hS_ysq : ∑ j ∈ S, y j ^ 2 ≤ (S.card : ℝ) * M ^ 2 := by
      calc ∑ j ∈ S, y j ^ 2 ≤ ∑ _j ∈ S, M ^ 2 :=
            Finset.sum_le_sum fun j _ => sq_le_sq_of_nonneg (abs_nonneg _) (hvM j)
        _ = (S.card : ℝ) * M ^ 2 := by rw [Finset.sum_const, nsmul_eq_mul]
    have hT_xsq : 1 - (S.card : ℝ) * M ^ 2 ≤ ∑ j ∈ T, x j ^ 2 := by
      have : ∑ j ∈ S, x j ^ 2 + ∑ j ∈ T, x j ^ 2 = 1 := by rw [← Finset.sum_union hdisj, hcov]; exact hxn
      linarith
    have hT_ysq : 1 - (S.card : ℝ) * M ^ 2 ≤ ∑ j ∈ T, y j ^ 2 := by
      have : ∑ j ∈ S, y j ^ 2 + ∑ j ∈ T, y j ^ 2 = 1 := by rw [← Finset.sum_union hdisj, hcov]; exact hyn
      linarith
    have hsum_id : (S.card : ℝ) * M ^ 2 + ((T.card : ℝ) - 1) * M ^ 2 = 2 * (k : ℝ) * M ^ 2 := by
      have : (S.card : ℝ) + ((T.card : ℝ) - 1) = 2 * (k : ℝ) := by linarith
      rw [← add_mul, this]
    have hMx : ∑ j ∈ T, x j ^ 2 ≤ M * ∑ j ∈ T, x j := by
      rw [Finset.mul_sum]; refine Finset.sum_le_sum fun j _ => ?_
      have h1 := mul_le_mul_of_nonneg_right (huM j) (abs_nonneg (u j))
      change x j ^ 2 ≤ M * x j
      have hx2 : x j ^ 2 = x j * x j := sq (x j)
      change x j * x j ≤ M * x j at h1
      linarith
    have hMy : ∑ j ∈ T, y j ^ 2 ≤ M * ∑ j ∈ T, y j := by
      rw [Finset.mul_sum]; refine Finset.sum_le_sum fun j _ => ?_
      have h1 := mul_le_mul_of_nonneg_right (hvM j) (abs_nonneg (v j))
      change y j ^ 2 ≤ M * y j
      have hy2 : y j ^ 2 = y j * y j := sq (y j)
      change y j * y j ≤ M * y j at h1
      linarith
    have hgap : (M / 2) ^ 2 ≤ 1 - 2 * (k : ℝ) * M ^ 2 := by linarith [hMle]
    let dx := M - ((T.card : ℝ) * M - ∑ j ∈ T, x j)
    let dy := M - ((T.card : ℝ) * M - ∑ j ∈ T, y j)
    have hdx_nn : 0 ≤ dx := by
      have h1 : ((T.card : ℝ) - 1) * M ^ 2 ≤ M * ∑ j ∈ T, x j := by nlinarith only [hT_xsq, hsum_id, hgap, hMx]
      have h2 : M * dx = M * ∑ j ∈ T, x j - ((T.card : ℝ) - 1) * M ^ 2 := by dsimp only [dx]; ring
      nlinarith only [hMpos, h1, h2]
    have hdy_nn : 0 ≤ dy := by
      have h1 : ((T.card : ℝ) - 1) * M ^ 2 ≤ M * ∑ j ∈ T, y j := by nlinarith only [hT_ysq, hsum_id, hgap, hMy]
      have h2 : M * dy = M * ∑ j ∈ T, y j - ((T.card : ℝ) - 1) * M ^ 2 := by dsimp only [dy]; ring
      nlinarith only [hMpos, h1, h2]
    have hlx := louvre_finset_slack_rigid T x M (fun j _ => huM j)
    have hly := louvre_finset_slack_rigid T y M (fun j _ => hvM j)
    have hdx_sq : (M / 2) ^ 2 ≤ dx ^ 2 := by dsimp only [dx]; linarith [hgap, hsum_id, hT_xsq, hlx.1]
    have hdy_sq : (M / 2) ^ 2 ≤ dy ^ 2 := by dsimp only [dy]; linarith [hgap, hsum_id, hT_ysq, hly.1]
    have hdx_ge : M / 2 ≤ dx := by nlinarith only [hMpos, hdx_nn, hdx_sq]
    have hdy_ge : M / 2 ≤ dy := by nlinarith only [hMpos, hdy_nn, hdy_sq]
    have hcross : 0 ≤ ∑ j ∈ T, (M - x j) * (M - y j) :=
      Finset.sum_nonneg fun j _ => mul_nonneg (sub_nonneg.mpr (huM j)) (sub_nonneg.mpr (hvM j))
    have hcexp : ∑ j ∈ T, (M - x j) * (M - y j) =
        (T.card : ℝ) * M ^ 2 - M * (∑ j ∈ T, x j) - M * (∑ j ∈ T, y j) + ∑ j ∈ T, x j * y j := by
      have hpt : ∀ j ∈ T, (M - x j) * (M - y j) = M ^ 2 - M * x j - M * y j + x j * y j := fun j _ => by ring
      rw [Finset.sum_congr rfl hpt, Finset.sum_add_distrib, Finset.sum_sub_distrib,
          Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul, ← Finset.mul_sum, ← Finset.mul_sum]
    have hT_ident : ∑ j ∈ T, x j * y j =
        (∑ j ∈ T, (M - x j) * (M - y j)) + ((T.card : ℝ) - 2) * M ^ 2 + M * dx + M * dy := by
      dsimp only [dx, dy]; linarith [hcexp]
    have hMdx : M ^ 2 / 2 ≤ M * dx := by nlinarith only [hMpos, hdx_ge]
    have hMdy : M ^ 2 / 2 ≤ M * dy := by nlinarith only [hMpos, hdy_ge]
    have hS_xy : ∑ j ∈ S, x j * y j ≤ (S.card : ℝ) * M ^ 2 := by
      calc ∑ j ∈ S, x j * y j ≤ ∑ _j ∈ S, M ^ 2 :=
            Finset.sum_le_sum fun j _ => by
              have h1 := mul_le_mul (huM j) (hvM j) (abs_nonneg _) (le_of_lt hMpos)
              change x j * y j ≤ M ^ 2
              have hsq : M * M = M ^ 2 := (sq M).symm
              change x j * y j ≤ M * M at h1; linarith
        _ = (S.card : ℝ) * M ^ 2 := by rw [Finset.sum_const, nsmul_eq_mul]
    have hST_le : (S.card : ℝ) * M ^ 2 ≤ ((T.card : ℝ) - 1) * M ^ 2 := by
      have : (S.card : ℝ) ≤ (T.card : ℝ) - 1 := by linarith
      exact mul_le_mul_of_nonneg_right this (sq_nonneg M)
    -- Every single inequality in the chain MUST be an equality!
    have hcross_eq : ∑ j ∈ T, (M - x j) * (M - y j) = 0 := by linarith [heq, hS_xy, hST_le, hT_ident, hMdx, hMdy, hcross]
    have hMdx_eq : M * dx = M ^ 2 / 2 := by linarith [heq, hS_xy, hST_le, hT_ident, hMdx, hMdy, hcross]
    have hMdy_eq : M * dy = M ^ 2 / 2 := by linarith [heq, hS_xy, hST_le, hT_ident, hMdx, hMdy, hcross]
    have hdx_eq : dx = M / 2 := by nlinarith only [hMpos, hMdx_eq]
    have hdy_eq : dy = M / 2 := by nlinarith only [hMpos, hMdy_eq]
    have hdx_sq_eq : dx ^ 2 = (M / 2) ^ 2 := by rw [hdx_eq]
    have hdy_sq_eq : dy ^ 2 = (M / 2) ^ 2 := by rw [hdy_eq]
    have hMeq : (8 * (k : ℝ) + 1) * M ^ 2 = 4 := by
      have h1 : 1 - 2 * (k : ℝ) * M ^ 2 ≤ dx ^ 2 := by dsimp only [dx]; linarith [hsum_id, hT_xsq, hlx.1]
      linarith [hgap, hdx_sq_eq, h1]
    have hS_xsq_eq : ∑ j ∈ S, x j ^ 2 = (S.card : ℝ) * M ^ 2 := by
      have hsp : ∑ j ∈ S, x j ^ 2 + ∑ j ∈ T, x j ^ 2 = 1 := by rw [← Finset.sum_union hdisj, hcov]; exact hxn
      dsimp only [dx] at hdx_sq_eq; linarith [hS_xsq, hsp, hsum_id, hlx.1, hdx_sq_eq, hMeq]
    have hS_ysq_eq : ∑ j ∈ S, y j ^ 2 = (S.card : ℝ) * M ^ 2 := by
      have hsp : ∑ j ∈ S, y j ^ 2 + ∑ j ∈ T, y j ^ 2 = 1 := by rw [← Finset.sum_union hdisj, hcov]; exact hyn
      dsimp only [dy] at hdy_sq_eq; linarith [hS_ysq, hsp, hsum_id, hly.1, hdy_sq_eq, hMeq]
    have hlx_eq : (∑ j ∈ T, x j ^ 2) - ((T.card : ℝ) - 1) * M ^ 2 =
        (M - ((T.card : ℝ) * M - ∑ j ∈ T, x j)) ^ 2 := by
      dsimp only [dx] at hdx_sq_eq; linarith [hT_xsq, hsum_id, hMeq, hlx.1, hdx_sq_eq]
    have hly_eq : (∑ j ∈ T, y j ^ 2) - ((T.card : ℝ) - 1) * M ^ 2 =
        (M - ((T.card : ℝ) * M - ∑ j ∈ T, y j)) ^ 2 := by
      dsimp only [dy] at hdy_sq_eq; linarith [hT_ysq, hsum_id, hMeq, hly.1, hdy_sq_eq]
    -- On `S`, every entry has `x j = M` and `y j = M`
    have hxS : ∀ j ∈ S, x j = M := fun j hj => by
      have h0 : ∑ a ∈ S, (M ^ 2 - x a ^ 2) = 0 := by
        rw [Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul]; linarith
      have hj0 := (Finset.sum_eq_zero_iff_of_nonneg fun a _ =>
        sub_nonneg.mpr (sq_le_sq_of_nonneg (abs_nonneg _) (huM a))).mp h0 j hj
      have hxj0 : 0 ≤ x j := abs_nonneg _; nlinarith only [hMpos, hxj0, hj0]
    have hyS : ∀ j ∈ S, y j = M := fun j hj => by
      have h0 : ∑ a ∈ S, (M ^ 2 - y a ^ 2) = 0 := by
        rw [Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul]; linarith
      have hj0 := (Finset.sum_eq_zero_iff_of_nonneg fun a _ =>
        sub_nonneg.mpr (sq_le_sq_of_nonneg (abs_nonneg _) (hvM a))).mp h0 j hj
      have hyj0 : 0 ≤ y j := abs_nonneg _; nlinarith only [hMpos, hyj0, hj0]
    -- On `T`, `∑_T (M - x j) = M/2 > 0`, so SOME `ju ∈ T` has `x ju < M`; by Louvre rigidity, ALL other `j ∈ T` have `x j = M`!
    have hex_u : ∃ ju ∈ T, x ju < M := by
      by_contra hall; push Not at hall
      have hsumT : ∑ j ∈ T, x j = (T.card : ℝ) * M := by
        calc ∑ j ∈ T, x j = ∑ _j ∈ T, M := Finset.sum_congr rfl fun j hj => le_antisymm (huM j) (hall j hj)
          _ = (T.card : ℝ) * M := by rw [Finset.sum_const, nsmul_eq_mul]
      linarith
    have hex_v : ∃ jv ∈ T, y jv < M := by
      by_contra hall; push Not at hall
      have hsumT : ∑ j ∈ T, y j = (T.card : ℝ) * M := by
        calc ∑ j ∈ T, y j = ∑ _j ∈ T, M := Finset.sum_congr rfl fun j hj => le_antisymm (hvM j) (hall j hj)
          _ = (T.card : ℝ) * M := by rw [Finset.sum_const, nsmul_eq_mul]
      linarith
    obtain ⟨ju, hjuT, hju_lt⟩ := hex_u
    obtain ⟨jv, hjvT, hjv_lt⟩ := hex_v
    have hu_oth : ∀ j, j ≠ ju → x j = M := fun j hne => by
      have hmem : j ∈ S ∪ T := by rw [hcov]; exact Finset.mem_univ j
      rcases Finset.mem_union.mp hmem with hjS | hjT
      · exact hxS j hjS
      · rcases hlx.2 hlx_eq ju hjuT j hjT hne.symm with h | h
        · linarith
        · exact h
    have hv_oth : ∀ j, j ≠ jv → y j = M := fun j hne => by
      have hmem : j ∈ S ∪ T := by rw [hcov]; exact Finset.mem_univ j
      rcases Finset.mem_union.mp hmem with hjS | hjT
      · exact hyS j hjS
      · rcases hly.2 hly_eq jv hjvT j hjT hne.symm with h | h
        · linarith
        · exact h
    have hju_val : x ju = M / 2 := by
      have hsp := Finset.add_sum_erase T x hjuT
      have hrest : ∑ j ∈ T.erase ju, x j = ((T.card : ℝ) - 1) * M := by
        calc ∑ j ∈ T.erase ju, x j = ∑ _j ∈ T.erase ju, M :=
              Finset.sum_congr rfl fun j hj => hu_oth j (Finset.mem_erase.mp hj).1
          _ = ((T.erase ju).card : ℝ) * M := by rw [Finset.sum_const, nsmul_eq_mul]
          _ = ((T.card : ℝ) - 1) * M := by
              rw [Finset.card_erase_of_mem hjuT]
              have hTpos : 1 ≤ T.card := Finset.one_le_card.mpr ⟨ju, hjuT⟩
              rw [Nat.cast_sub hTpos]; norm_num
      linarith
    have hjv_val : y jv = M / 2 := by
      have hsp := Finset.add_sum_erase T y hjvT
      have hrest : ∑ j ∈ T.erase jv, y j = ((T.card : ℝ) - 1) * M := by
        calc ∑ j ∈ T.erase jv, y j = ∑ _j ∈ T.erase jv, M :=
              Finset.sum_congr rfl fun j hj => hv_oth j (Finset.mem_erase.mp hj).1
          _ = ((T.erase jv).card : ℝ) * M := by rw [Finset.sum_const, nsmul_eq_mul]
          _ = ((T.card : ℝ) - 1) * M := by
              rw [Finset.card_erase_of_mem hjvT]
              have hTpos : 1 ≤ T.card := Finset.one_le_card.mpr ⟨jv, hjvT⟩
              rw [Nat.cast_sub hTpos]; norm_num
      linarith
    have hj_ne : ju ≠ jv := by
      intro heq; subst heq
      have h0 := (Finset.sum_eq_zero_iff_of_nonneg fun j _ =>
        mul_nonneg (sub_nonneg.mpr (huM j)) (sub_nonneg.mpr (hvM j))).mp hcross_eq ju hjuT
      change (M - x ju) * (M - y ju) = 0 at h0
      rw [hju_val, hjv_val] at h0; nlinarith only [hMpos, h0]
    exact ⟨hMeq, ju, jv, hj_ne, hju_val, hu_oth, hjv_val, hv_oth⟩
  let P : Finset (Fin (2 * k + 1)) := Finset.univ.filter (fun j => 0 ≤ u j * v j)
  let N : Finset (Fin (2 * k + 1)) := Finset.univ.filter (fun j => ¬ (0 ≤ u j * v j))
  have hdisj : Disjoint P N := Finset.disjoint_filter.mpr fun _ _ h1 h2 => h2 h1
  have hcov : P ∪ N = Finset.univ := Finset.filter_union_filter_not_eq _ _
  have hsum_eq : ∑ j ∈ P, |u j| * |v j| = ∑ j ∈ N, |u j| * |v j| := by
    have hP : ∑ j ∈ P, u j * v j = ∑ j ∈ P, |u j| * |v j| :=
      Finset.sum_congr rfl fun j hj => by rw [← abs_mul, abs_of_nonneg (Finset.mem_filter.mp hj).2]
    have hN : ∑ j ∈ N, u j * v j = - ∑ j ∈ N, |u j| * |v j| := by
      rw [← Finset.sum_neg_distrib]
      exact Finset.sum_congr rfl fun j hj => by
        rw [← abs_mul, abs_of_neg (lt_of_not_ge (Finset.mem_filter.mp hj).2), neg_neg]
    have hsp : ∑ j ∈ P, u j * v j + ∑ j ∈ N, u j * v j = 0 := by
      rw [← Finset.sum_union hdisj, hcov]; exact huv
    linarith
  have hcards : P.card + N.card = 2 * k + 1 := by
    have := Finset.card_union_of_disjoint hdisj
    rw [hcov, Finset.card_univ, Fintype.card_fin] at this; exact this.symm
  by_cases hP : P.card ≤ k
  · exact hpart P N hdisj hcov hP hsum_eq
  · exact hpart N P hdisj.symm (by rw [Finset.union_comm]; exact hcov) (by omega) hsum_eq.symm

/-- Elementary divisibility helper: if `d^2 = n^(2*k + 1)` in `ℕ` with `n ≥ 1`, then `∃ m, n = m^2`. -/
private lemma nat_is_square_of_odd_pow_sq (n d k : ℕ) (hn : 1 ≤ n) (h : d ^ 2 = n ^ (2 * k + 1)) :
    ∃ m : ℕ, n = m ^ 2 := by
  have hpow : d ^ 2 = (n ^ k) ^ 2 * n := by
    rw [← pow_mul, mul_comm k 2, ← pow_succ]; exact h
  have hdvd_sq : (n ^ k) ^ 2 ∣ d ^ 2 := ⟨n, hpow⟩
  have hdvd : n ^ k ∣ d := (Nat.pow_dvd_pow_iff (by decide : 2 ≠ 0)).mp hdvd_sq
  obtain ⟨m, rfl⟩ := hdvd
  have hnk_pos : 0 < (n ^ k) ^ 2 := pow_pos (pow_pos (by omega) k) 2
  have hmul : (n ^ k) ^ 2 * m ^ 2 = (n ^ k) ^ 2 * n := by
    calc (n ^ k) ^ 2 * m ^ 2 = (n ^ k * m) ^ 2 := (mul_pow _ _ 2).symm
      _ = (n ^ k) ^ 2 * n := hpow
  exact ⟨m, (Nat.mul_left_cancel hnk_pos hmul).symm⟩

/-- **Universal All-Odd-`r ≥ 5` Strict Stiefel-vs-Orthogonal Separation (`O(5), O(7), O(9), ...`):**
    For EVERY `k ≥ 2` (`r = 2k + 1 ≥ 5`) and EVERY `Q ∈ O(2k + 1)` (`Q * Qᵀ = 1`) with
    entry bound `M`, `2 / √(8k + 1) < M` strictly. -/
theorem minimax_flat_orth_odd_strict_gt_stiefel
    (k : ℕ) (hk : 2 ≤ k)
    (Q : Matrix (Fin (2 * k + 1)) (Fin (2 * k + 1)) ℝ) (M : ℝ)
    (hQ : Q * Qᵀ = 1)
    (hM : ∀ i j : Fin (2 * k + 1), |Q i j| ≤ M) :
    2 / Real.sqrt (8 * (k : ℝ) + 1) < M := by
  classical
  by_contra hle
  push Not at hle
  have hkpos : (0 : ℝ) < 8 * (k : ℝ) + 1 := by positivity
  have hspos : 0 < Real.sqrt (8 * (k : ℝ) + 1) := Real.sqrt_pos.mpr hkpos
  have hM0 : 0 ≤ M := le_trans (abs_nonneg (Q ⟨0, by omega⟩ ⟨0, by omega⟩)) (hM _ _)
  have hMpos : 0 < M := by
    by_contra h0; push Not at h0
    have hMz : M = 0 := le_antisymm h0 hM0
    have hrow0 : ∑ j : Fin (2 * k + 1), Q ⟨0, by omega⟩ j ^ 2 = 1 := by
      have h := congr_fun (congr_fun hQ ⟨0, by omega⟩) ⟨0, by omega⟩
      simpa [Matrix.mul_apply, Matrix.transpose_apply, Matrix.one_apply, sq] using h
    have hz : ∑ j : Fin (2 * k + 1), Q ⟨0, by omega⟩ j ^ 2 = 0 :=
      Finset.sum_eq_zero fun j _ => by
        have : |Q ⟨0, by omega⟩ j| = 0 := le_antisymm (by linarith [hM ⟨0, by omega⟩ j]) (abs_nonneg _)
        rw [abs_eq_zero.mp this]; norm_num
    linarith
  have hMsq_le : (8 * (k : ℝ) + 1) * M ^ 2 ≤ 4 := by
    have h1 : M * Real.sqrt (8 * (k : ℝ) + 1) ≤ 2 := (le_div_iff₀ hspos).mp hle
    have h2 : (M * Real.sqrt (8 * (k : ℝ) + 1)) ^ 2 ≤ 2 ^ 2 :=
      sq_le_sq_of_nonneg (mul_nonneg hM0 (le_of_lt hspos)) h1
    rw [mul_pow, Real.sq_sqrt (le_of_lt hkpos)] at h2
    linarith
  have hrow_dot : ∀ i m : Fin (2 * k + 1),
      ∑ j : Fin (2 * k + 1), Q i j * Q m j = if i = m then 1 else 0 := fun i m => by
    have h := congr_fun (congr_fun hQ i) m
    simpa [Matrix.mul_apply, Matrix.transpose_apply, Matrix.one_apply] using h
  -- Step 1: Every row `i` has a unique small entry `g i` with `|Q i (g i)| = M/2` and all others `= M`!
  have hpair_rig : ∀ i m : Fin (2 * k + 1), i ≠ m →
      (8 * (k : ℝ) + 1) * M ^ 2 = 4 ∧
      ∃ ji jm : Fin (2 * k + 1),
        ji ≠ jm ∧
        |Q i ji| = M / 2 ∧ (∀ j, j ≠ ji → |Q i j| = M) ∧
        |Q m jm| = M / 2 ∧ (∀ j, j ≠ jm → |Q m j| = M) := fun i m him =>
    odd_stiefel_pair_rigidity k (by omega) (Q i) (Q m) M hMpos
      (by have := hrow_dot i i; simp only [↓reduceIte] at this; simpa [sq] using this)
      (by have := hrow_dot m m; simp only [↓reduceIte] at this; simpa [sq] using this)
      (by have := hrow_dot i m; simp only [him, ↓reduceIte] at this; exact this)
      (hM i) (hM m) hMsq_le
  have hrow_uniq : ∀ i : Fin (2 * k + 1),
      ∃ ji : Fin (2 * k + 1), |Q i ji| = M / 2 ∧ ∀ j, j ≠ ji → |Q i j| = M := by
    intro i
    let m : Fin (2 * k + 1) := if i.val = 0 then ⟨1, by omega⟩ else ⟨0, by omega⟩
    have him : i ≠ m := by
      intro h; have := congr_arg Fin.val h; by_cases h0 : i.val = 0 <;> simp [m, h0] at this
    obtain ⟨_, ji, _, _, h1, h2, _, _⟩ := hpair_rig i m him
    exact ⟨ji, h1, h2⟩
  let gf : Fin (2 * k + 1) → Fin (2 * k + 1) := fun i => Classical.choose (hrow_uniq i)
  have hgf_half : ∀ i, |Q i (gf i)| = M / 2 := fun i => (Classical.choose_spec (hrow_uniq i)).1
  have hgf_full : ∀ i j, j ≠ gf i → |Q i j| = M := fun i => (Classical.choose_spec (hrow_uniq i)).2
  have hgf_inj : Function.Injective gf := by
    intro i m hEq
    by_contra him
    obtain ⟨_, ji, jm, hjne, hji1, hji2, hjm1, hjm2⟩ := hpair_rig i m him
    have h1 : gf i = ji := by
      by_contra hne; have := hji2 (gf i) hne; rw [hgf_half i] at this; linarith
    have h2 : gf m = jm := by
      by_contra hne; have := hjm2 (gf m) hne; rw [hgf_half m] at this; linarith
    exact hjne (by rw [← h1, ← h2, hEq])
  let g : Equiv.Perm (Fin (2 * k + 1)) :=
    Equiv.ofBijective gf (Finite.injective_iff_bijective.mp hgf_inj)
  -- Step 2: Permute columns by `g` and normalize diagonal signs to `+1`!
  let rsign : Fin (2 * k + 1) → ℝ := fun i => if 0 < Q i (g i) then 1 else -1
  have hrs_sq : ∀ i, rsign i ^ 2 = 1 := fun i => by simp only [rsign]; split_ifs <;> norm_num
  let R : Matrix (Fin (2 * k + 1)) (Fin (2 * k + 1)) ℝ := fun i j => rsign i * Q i (g j)
  let S : Matrix (Fin (2 * k + 1)) (Fin (2 * k + 1)) ℤ :=
    fun i j => if 0 < R i j then 1 else -1
  have hR_rdot : ∀ i m : Fin (2 * k + 1),
      ∑ j : Fin (2 * k + 1), R i j * R m j = if i = m then 1 else 0 := by
    intro i m
    have h1 : ∑ j : Fin (2 * k + 1), R i j * R m j =
        rsign i * rsign m * ∑ j : Fin (2 * k + 1), Q i (g j) * Q m (g j) := by
      rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun j _ => by simp only [R]; ring
    rw [h1, Equiv.sum_comp g (fun j => Q i j * Q m j), hrow_dot i m]
    by_cases h : i = m
    · subst h; simp only [↓reduceIte, mul_one]; have := hrs_sq i; linarith [show rsign i * rsign i = rsign i ^ 2 by ring]
    · simp [h]
  have hS_diag : ∀ i, S i i = 1 := fun i => by
    have hpos : 0 < R i i := by
      simp only [R, rsign]
      split_ifs with h
      · simpa using h
      · have hne : Q i (g i) ≠ 0 := fun h0 => by
          have := hgf_half i; change |Q i (g i)| = M / 2 at this; rw [h0, abs_zero] at this; linarith
        have hlt : Q i (g i) < 0 := lt_of_le_of_ne (not_lt.mp h) hne
        linarith
    simp [S, hpos]
  have hR_eq_S : ∀ i j : Fin (2 * k + 1),
      R i j = (M / 2) * (if i = j then (1 : ℝ) else 2 * (S i j : ℝ)) := by
    intro i j
    have hRabs : |R i j| = |Q i (g j)| := by
      simp only [R, abs_mul]
      have : |rsign i| = 1 := by simp only [rsign]; split_ifs <;> norm_num
      rw [this, one_mul]
    by_cases hij : i = j
    · subst hij
      have hpos : 0 < R i i := by
        by_contra hle'
        have := hS_diag i; simp only [S, hle', ↓reduceIte] at this; omega
      have hab : |R i i| = M / 2 := by rw [hRabs]; exact hgf_half i
      rw [abs_of_pos hpos] at hab; simp [hab]
    · have hne : g j ≠ gf i := fun h => hij (g.injective h.symm)
      have hab : |R i j| = M := by rw [hRabs]; exact hgf_full i (g j) hne
      simp only [hij, ↓reduceIte, S]
      split_ifs with h
      · rw [abs_of_pos h] at hab; simp only [Int.cast_one]; linarith
      · have hlt : R i j < 0 := lt_of_le_of_ne (not_lt.mp h) (fun h0 => by rw [h0, abs_zero] at hab; linarith)
        rw [abs_of_neg hlt] at hab; simp only [Int.cast_neg, Int.cast_one]; linarith
  -- Step 3: Prove `S` is symmetric and `S * S = (2 * k : ℤ) • 1 + S`!
  have hS_pm : ∀ i j, S i j = 1 ∨ S i j = -1 := fun i j => by simp only [S]; split_ifs <;> simp
  have hS_sq_one : ∀ i j, S i j * S i j = 1 := fun i j => by
    rcases hS_pm i j with h | h <;> rw [h] <;> norm_num
  have hS_rel : ∀ i m : Fin (2 * k + 1), i ≠ m →
      2 * (∑ j : Fin (2 * k + 1), S i j * S m j) = S m i + S i m := by
    intro i m him
    have hd := hR_rdot i m; simp only [him, ↓reduceIte] at hd
    have hpt : ∀ j : Fin (2 * k + 1), R i j * R m j =
        (M / 2) ^ 2 * (4 * (S i j : ℝ) * (S m j : ℝ) -
          (if j = i then 2 * (S m i : ℝ) else 0) -
          (if j = m then 2 * (S i m : ℝ) else 0)) := fun j => by
      rw [hR_eq_S i j, hR_eq_S m j]
      by_cases hji : j = i
      · rw [hji]
        have hmi : m ≠ i := him.symm
        simp only [↓reduceIte, him, hmi, hS_diag i, Int.cast_one]; ring
      · by_cases hjm : j = m
        · rw [hjm]
          simp only [hjm ▸ hji, him, ↓reduceIte, hS_diag m, Int.cast_one]; ring
        · have hij : i ≠ j := Ne.symm hji
          have hmj : m ≠ j := Ne.symm hjm
          simp only [hij, hmj, hji, hjm, ↓reduceIte]; ring
    simp_rw [hpt, ← Finset.mul_sum] at hd
    have hM2_ne : (M / 2) ^ 2 ≠ 0 := by positivity
    have hsum0 : ∑ j : Fin (2 * k + 1), (4 * (S i j : ℝ) * (S m j : ℝ) -
        (if j = i then 2 * (S m i : ℝ) else 0) -
        (if j = m then 2 * (S i m : ℝ) else 0)) = 0 :=
      (mul_eq_zero.mp hd).resolve_left hM2_ne
    simp only [Finset.sum_sub_distrib, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte] at hsum0
    have hmul4 : ∑ j : Fin (2 * k + 1), 4 * (S i j : ℝ) * (S m j : ℝ) =
        4 * ∑ j : Fin (2 * k + 1), (S i j : ℝ) * (S m j : ℝ) := by
      rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun j _ => by ring
    rw [hmul4] at hsum0
    have hreal : ((2 * ∑ j : Fin (2 * k + 1), S i j * S m j : ℤ) : ℝ) =
        ((S m i + S i m : ℤ) : ℝ) := by
      push_cast; linarith
    exact_mod_cast hreal
  have hS_dot_odd : ∀ i m : Fin (2 * k + 1),
      (∑ j : Fin (2 * k + 1), S i j * S m j) % 2 = 1 := by
    intro i m
    have hmod : ∀ j : Fin (2 * k + 1), (S i j * S m j) % 2 = 1 := fun j => by
      rcases hS_pm i j with h1 | h1 <;> rcases hS_pm m j with h2 | h2 <;> rw [h1, h2] <;> decide
    have hsum_mod : (∑ j : Fin (2 * k + 1), S i j * S m j) % 2 =
        (∑ j : Fin (2 * k + 1), (S i j * S m j) % 2) % 2 := by
      rw [Finset.sum_int_mod]
    rw [hsum_mod]
    simp_rw [hmod]
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
    omega
  have hS_symm_and_sq : ∀ i m : Fin (2 * k + 1), i ≠ m →
      S m i = S i m ∧ ∑ j : Fin (2 * k + 1), S i j * S m j = S i m := by
    intro i m him
    have hrel := hS_rel i m him
    have hodd := hS_dot_odd i m
    rcases hS_pm m i with h1 | h1 <;> rcases hS_pm i m with h2 | h2 <;> rw [h1, h2] at hrel ⊢ <;> omega
  have hS_sq : S * S = (2 * (k : ℤ)) • (1 : Matrix (Fin (2 * k + 1)) (Fin (2 * k + 1)) ℤ) + S := by
    ext i m
    simp only [Matrix.mul_apply, Matrix.add_apply, Matrix.smul_apply, Matrix.one_apply, smul_eq_mul]
    by_cases him : i = m
    · subst him
      have hpt : ∀ j : Fin (2 * k + 1), S i j * S j i = 1 := fun j => by
        by_cases hji : j = i
        · rw [hji, hS_diag i]; norm_num
        · rw [(hS_symm_and_sq i j (Ne.symm hji)).1, hS_sq_one i j]
      simp_rw [hpt]
      simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one,
        ↓reduceIte, hS_diag i]
      omega
    · have hpt : ∀ j : Fin (2 * k + 1), S i j * S j m = S i j * S m j := fun j => by
        by_cases hjm : j = m
        · subst hjm; rfl
        · rw [(hS_symm_and_sq m j (Ne.symm hjm)).1]
      simp_rw [hpt]
      simp only [him, ↓reduceIte, mul_zero, zero_add]
      exact (hS_symm_and_sq i m him).2
  -- Step 4: Set `A := 2 • S - 1`: `A * A = (8*k + 1) • 1` and `A.trace = 2*k + 1`!
  let A : Matrix (Fin (2 * k + 1)) (Fin (2 * k + 1)) ℤ := (2 : ℤ) • S - 1
  have hA_sq : A * A = ((8 * (k : ℤ) + 1)) • (1 : Matrix (Fin (2 * k + 1)) (Fin (2 * k + 1)) ℤ) := by
    have hexp : A * A = (4 : ℤ) • (S * S) - (4 : ℤ) • S + 1 := by
      ext i j
      simp only [A, sub_mul, mul_sub, Matrix.smul_mul, Matrix.mul_smul, one_mul, mul_one,
        smul_smul, Matrix.sub_apply, Matrix.add_apply, Matrix.smul_apply, smul_eq_mul]
      ring
    rw [hexp, hS_sq]
    ext i j
    simp only [Matrix.add_apply, Matrix.sub_apply, Matrix.smul_apply, Matrix.one_apply, smul_eq_mul]
    split_ifs <;> ring
  have hA_tr : A.trace = (2 * (k : ℤ) + 1) := by
    simp only [Matrix.trace, Matrix.diag, A, Matrix.sub_apply, Matrix.smul_apply, Matrix.one_apply,
      ↓reduceIte, smul_eq_mul, hS_diag]
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    omega
  -- Step 5: Determinant forces `8*k + 1 = m^2`!
  have hdet_sq : (A.det) ^ 2 = (8 * (k : ℤ) + 1) ^ (2 * k + 1) := by
    have h1 := congr_arg Matrix.det hA_sq
    rw [Matrix.det_mul, Matrix.det_smul, Matrix.det_one, mul_one, Fintype.card_fin, ← sq] at h1
    exact h1
  have hdet_nat : (A.det.natAbs) ^ 2 = (8 * k + 1) ^ (2 * k + 1) := by
    have h2 : (((A.det.natAbs) ^ 2 : ℕ) : ℤ) = (((8 * k + 1) ^ (2 * k + 1) : ℕ) : ℤ) := by
      rw [Nat.cast_pow, Int.natAbs_sq, hdet_sq]; push_cast; rfl
    exact_mod_cast h2
  obtain ⟨m, hm_sq⟩ := nat_is_square_of_odd_pow_sq (8 * k + 1) A.det.natAbs k (by omega) hdet_nat
  have hm_ge4 : 4 ≤ m := by
    by_contra hlt4; push Not at hlt4
    have : m ^ 2 ≤ 9 := by nlinarith
    omega
  -- Step 6: Construct rational idempotent `P = (1 / (2*m)) • (A_ℚ + m • 1)` and apply `IsProj.trace`!
  let AQ : Matrix (Fin (2 * k + 1)) (Fin (2 * k + 1)) ℚ := A.map (Int.cast : ℤ → ℚ)
  have hAQ_sq : AQ * AQ = ((m : ℚ) ^ 2) • (1 : Matrix (Fin (2 * k + 1)) (Fin (2 * k + 1)) ℚ) := by
    have hmap : AQ * AQ = (A * A).map (Int.cast : ℤ → ℚ) := by
      ext i j; simp [AQ, Matrix.mul_apply, Int.cast_sum, Int.cast_mul]
    rw [hmap, hA_sq]
    ext i j
    simp only [Matrix.map_apply, Matrix.smul_apply, Matrix.one_apply, smul_eq_mul]
    split_ifs
    · have : ((8 * (k : ℤ) + 1 : ℤ) : ℚ) = (m : ℚ) ^ 2 := by
        have h1 : ((8 * k + 1 : ℕ) : ℚ) = ((m ^ 2 : ℕ) : ℚ) := by exact_mod_cast hm_sq
        push_cast at h1 ⊢; exact h1
      simpa using this
    · simp
  have hAQ_tr : AQ.trace = (2 * (k : ℚ) + 1) := by
    have h1 : AQ.trace = (A.trace : ℚ) := by
      simp [AQ, Matrix.trace, Matrix.diag, Int.cast_sum]
    rw [h1, hA_tr]; push_cast; ring
  have hm_ne : (m : ℚ) ≠ 0 := by positivity
  let P : Matrix (Fin (2 * k + 1)) (Fin (2 * k + 1)) ℚ :=
    ((1 : ℚ) / (2 * (m : ℚ))) • (AQ + (m : ℚ) • 1)
  have hP_idem : P * P = P := by
    have h1 : (AQ + (m : ℚ) • 1) * (AQ + (m : ℚ) • 1) = (2 * (m : ℚ)) • (AQ + (m : ℚ) • 1) := by
      rw [add_mul, mul_add, mul_add, hAQ_sq]
      simp only [Matrix.smul_mul, Matrix.mul_smul, one_mul, mul_one, smul_smul]
      ext i j; simp; ring
    simp only [P, Matrix.smul_mul, Matrix.mul_smul, h1, smul_smul]
    congr 1; field_simp [hm_ne]
  have hP_tr_eval : P.trace = ((m : ℚ) + 1) * (2 * (k : ℚ) + 1) / (2 * (m : ℚ)) := by
    have htr1 : (AQ + (m : ℚ) • (1 : Matrix (Fin (2 * k + 1)) (Fin (2 * k + 1)) ℚ)).trace =
        AQ.trace + (m : ℚ) * (2 * (k : ℚ) + 1) := by
      simp only [Matrix.trace_add, Matrix.trace_smul, Matrix.trace_one, Fintype.card_fin, smul_eq_mul]
      push_cast; ring
    simp only [P, Matrix.trace_smul, smul_eq_mul, htr1, hAQ_tr]
    ring
  -- `IsProj.trace` gives `P.trace = finrank (range P.toLin') ∈ ℕ`!
  have he_idem : IsIdempotentElem (Matrix.toLin' P) := by
    change Matrix.toLin' P ∘ₗ Matrix.toLin' P = Matrix.toLin' P
    rw [← Matrix.toLin'_mul, hP_idem]
  have hP_tr_nat : P.trace = (Module.finrank ℚ (LinearMap.range (Matrix.toLin' P)) : ℚ) := by
    rw [← Matrix.trace_toLin'_eq P]
    exact ((LinearMap.isProj_range_iff_isIdempotentElem (Matrix.toLin' P)).mpr he_idem).trace
  set rnk : ℕ := Module.finrank ℚ (LinearMap.range (Matrix.toLin' P))
  have heq_q : (2 * (m : ℚ)) * (rnk : ℚ) = ((m : ℚ) + 1) * (2 * (k : ℚ) + 1) := by
    have h := hP_tr_nat.symm.trans hP_tr_eval
    have h2m : (2 * (m : ℚ)) ≠ 0 := by positivity
    field_simp [h2m] at h
    linarith
  have heq_nat : 2 * m * rnk = (m + 1) * (2 * k + 1) := by
    exact_mod_cast (show ((2 * m * rnk : ℕ) : ℚ) = (((m + 1) * (2 * k + 1) : ℕ) : ℚ) by
      push_cast; exact heq_q)
  -- `m ∣ (m + 1) * (2*k + 1)` implies `m ∣ (2*k + 1)`, hence `m ∣ 4*(2*k + 1) - m^2 = 3`, contradicting `m ≥ 4`!
  have hm_dvd_prod : m ∣ (m + 1) * (2 * k + 1) := ⟨2 * rnk, by linarith⟩
  have hm_dvd_r : m ∣ (2 * k + 1) := by
    have h1 : (m + 1) * (2 * k + 1) = m * (2 * k + 1) + (2 * k + 1) := by ring
    rw [h1] at hm_dvd_prod
    exact (Nat.dvd_add_right ⟨2 * k + 1, rfl⟩).mp hm_dvd_prod
  have hm_dvd_3 : m ∣ 3 := by
    have h4 : m ∣ 4 * (2 * k + 1) := dvd_mul_of_dvd_right hm_dvd_r 4
    have hmsq : m ∣ m ^ 2 := ⟨m, by ring⟩
    have h3eq : 4 * (2 * k + 1) = m ^ 2 + 3 := by omega
    rw [h3eq] at h4
    exact (Nat.dvd_add_right hmsq).mp h4
  have hm_le3 : m ≤ 3 := Nat.le_of_dvd (by decide) hm_dvd_3
  omega

end BFBMFlatOrth
