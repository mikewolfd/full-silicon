/-
  FlatOrthOddRProofs.lean
  =================
  Pure-kernel Lean 4.36 machine-checked proofs for all 6 frozen theorems in
  `FlatOrthOddRSpec.lean`:
    1. Universal odd-r polynomial lower bound `4 ≤ (8k + 1) M^2` on `V_2(ℝ^{2k+1})`.
    2. Universal odd-r coherence lower bound `2 / √(8k + 1) ≤ M` on `O(2k+1)`.
    3. Strict dominance over Hadamard `1 / √(2k+1)` for every `k ≥ 1`.
    4. Exact sharpness witness attaining `2 / √(8k + 1)` on `V_2(ℝ^{2k+1})`.
    5. Full-O(5) strict lower bound `1/2 < M` via:
         - Zero-entry case: `4×4` zero-sum orthonormal-basis `L_1` lower bound (`18 ≤ 16` contradiction),
         - Nonzero-entry case: `(4,1)` sign-split impossibility (`7 M^2 < 2`), Erdős–Ko–Rado
           star classification of `5×5` `±1` matrices with all row inner products `∈ {-1, +1}`,
           and exact `‖Rᵀ 1_5‖₂² = 5` lower bound.
    6. Exact rational `Q5_circ = circ(-6, 3, 2, 6, 6) / 11 ∈ O(5)` with coherence `6/11`.

  Zero `sorry`, zero `admit`, zero `native_decide`, zero custom axioms.
-/

import Mathlib.Basic.Real.Basic
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Data.Matrix.Basic
import Mathlib.Data.Matrix.Mul
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FinCases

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

/-! ### Part 1: Universal Odd-r Stiefel Minimax Helpers -/

private lemma odd_sq_le_sq {a b : ℝ} (ha : 0 ≤ a) (hab : a ≤ b) : a ^ 2 ≤ b ^ 2 := by
  have hb : 0 ≤ b := le_trans ha hab
  have h1 : 0 ≤ (b - a) * (b + a) := mul_nonneg (sub_nonneg.mpr hab) (add_nonneg hb ha)
  linarith

private lemma odd_lt_of_sq_lt_sq {a b : ℝ} (hb : 0 ≤ b) (h : a ^ 2 < b ^ 2) : a < b := by
  by_contra hge
  push Not at hge
  have := odd_sq_le_sq hb hge
  linarith

private lemma finset_filter_card_add_not {α : Type*} [DecidableEq α] (s : Finset α)
    (p : α → Prop) [DecidablePred p] :
    (s.filter p).card + (s.filter (fun x => ¬ p x)).card = s.card := by
  have hdisj : Disjoint (s.filter p) (s.filter (fun x => ¬ p x)) :=
    Finset.disjoint_filter.mpr fun _ _ h1 h2 => h2 h1
  rw [← Finset.card_union_of_disjoint hdisj, Finset.filter_union_filter_not_eq]

private lemma sum_div_const {ι : Type*} (s : Finset ι) (f : ι → ℝ) (a : ℝ) :
    (∑ i ∈ s, f i / a) = (∑ i ∈ s, f i) / a := by
  simp_rw [div_eq_mul_inv, ← Finset.sum_mul]

/-- General Louvre sum-of-squares identity on any `Finset T`:
    if `0 ≤ x j ≤ M` for all `j ∈ T`, then letting `d = (T.card : ℝ) * M - ∑ j ∈ T, x j`,
    `(M - d)^2 ≥ (∑ j ∈ T, x j ^ 2) - ((T.card : ℝ) - 1) * M^2`. -/
private lemma louvre_finset_slack {ι : Type*} [DecidableEq ι] (T : Finset ι) (x : ι → ℝ) (M : ℝ)
    (hxM : ∀ j ∈ T, x j ≤ M) :
    (∑ j ∈ T, x j ^ 2) - ((T.card : ℝ) - 1) * M ^ 2 ≤
      (M - ((T.card : ℝ) * M - ∑ j ∈ T, x j)) ^ 2 := by
  set d : ι → ℝ := fun j => M - x j
  have hd_nonneg : ∀ j ∈ T, 0 ≤ d j := fun j hj => sub_nonneg.mpr (hxM j hj)
  have hsum_d : ∑ j ∈ T, d j = (T.card : ℝ) * M - ∑ j ∈ T, x j := by
    simp only [d, Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul]
  have hsq_le : ∑ j ∈ T, d j ^ 2 ≤ (∑ j ∈ T, d j) ^ 2 := by
    have hdiff : (∑ j ∈ T, d j) ^ 2 - ∑ j ∈ T, d j ^ 2 =
        ∑ i ∈ T, ∑ j ∈ T, (if i = j then (0 : ℝ) else d i * d j) := by
      rw [sq, Finset.sum_mul]
      have h1 : ∀ i ∈ T, d i * (∑ j ∈ T, d j) - d i ^ 2 =
          ∑ j ∈ T, (if i = j then (0 : ℝ) else d i * d j) := by
        intro i hi
        rw [Finset.mul_sum]
        have hsplit : ∑ j ∈ T, d i * d j =
            d i * d i + ∑ j ∈ T, (if i = j then (0 : ℝ) else d i * d j) := by
          have hite : ∀ j ∈ T, d i * d j =
              (if i = j then d i * d j else 0) + (if i = j then 0 else d i * d j) := by
            intro j _; by_cases h : i = j <;> simp [h]
          rw [Finset.sum_congr rfl hite, Finset.sum_add_distrib]
          simp [hi]
        linarith [show d i ^ 2 = d i * d i by ring]
      rw [← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl h1
    have hnonneg : 0 ≤ ∑ i ∈ T, ∑ j ∈ T, (if i = j then (0 : ℝ) else d i * d j) := by
      refine Finset.sum_nonneg fun i hi => Finset.sum_nonneg fun j hj => ?_
      by_cases h : i = j
      · simp [h]
      · simp [h]; exact mul_nonneg (hd_nonneg i hi) (hd_nonneg j hj)
    linarith
  have hexp : ∑ j ∈ T, d j ^ 2 =
      (T.card : ℝ) * M ^ 2 - 2 * M * (∑ j ∈ T, x j) + ∑ j ∈ T, x j ^ 2 := by
    have hpt : ∀ j ∈ T, d j ^ 2 = M ^ 2 - 2 * M * x j + x j ^ 2 := fun j _ => by simp [d]; ring
    rw [Finset.sum_congr rfl hpt, Finset.sum_add_distrib, Finset.sum_sub_distrib,
        Finset.sum_const, nsmul_eq_mul, ← Finset.mul_sum]
  have hgoal : (M - ∑ j ∈ T, d j) ^ 2 - ((∑ j ∈ T, x j ^ 2) - ((T.card : ℝ) - 1) * M ^ 2) =
      (∑ j ∈ T, d j) ^ 2 - ∑ j ∈ T, d j ^ 2 := by
    rw [hsum_d, hexp]; ring
  rw [← hsum_d]
  linarith

/-- Core partition contradiction for odd `r = 2k + 1`. -/
private lemma odd_partition_core (k : ℕ) (hk : 1 ≤ k)
    (x y : Fin (2 * k + 1) → ℝ) (M : ℝ)
    (S T : Finset (Fin (2 * k + 1)))
    (hdisj : Disjoint S T)
    (hcov : S ∪ T = Finset.univ)
    (hScard : S.card ≤ k)
    (hx0 : ∀ j, 0 ≤ x j) (hy0 : ∀ j, 0 ≤ y j)
    (hxM : ∀ j, x j ≤ M) (hyM : ∀ j, y j ≤ M)
    (hxn : ∑ j : Fin (2 * k + 1), x j ^ 2 = 1)
    (hyn : ∑ j : Fin (2 * k + 1), y j ^ 2 = 1)
    (heq : ∑ j ∈ S, x j * y j = ∑ j ∈ T, x j * y j) :
    (4 : ℝ) ≤ (8 * (k : ℝ) + 1) * M ^ 2 := by
  by_contra hlt
  push Not at hlt
  have hM0 : 0 ≤ M := le_trans (hx0 ⟨0, by omega⟩) (hxM ⟨0, by omega⟩)
  have hMpos : 0 < M := by
    by_contra hle
    push Not at hle
    have hMz : M = 0 := le_antisymm hle hM0
    have h0 : ∑ j : Fin (2 * k + 1), x j ^ 2 = 0 := by
      refine Finset.sum_eq_zero fun j _ => ?_
      have hxj : x j = 0 := le_antisymm (by linarith [hxM j]) (hx0 j)
      rw [hxj]; norm_num
    linarith
  have hcard_sum : S.card + T.card = 2 * k + 1 := by
    have h := Finset.card_union_of_disjoint hdisj
    rw [hcov, Finset.card_univ, Fintype.card_fin] at h
    omega
  have hk_real : (1 : ℝ) ≤ (k : ℝ) := by exact_mod_cast hk
  have hs_le_k : (S.card : ℝ) ≤ (k : ℝ) := by exact_mod_cast hScard
  have hst_real : (S.card : ℝ) + (T.card : ℝ) = 2 * (k : ℝ) + 1 := by exact_mod_cast hcard_sum
  have h2kM2 : 2 * (k : ℝ) * M ^ 2 < 1 := by
    have : 0 < M ^ 2 := sq_pos_of_pos hMpos
    nlinarith
  -- Split norms over `S` and `T`
  have hS_xsq : ∑ j ∈ S, x j ^ 2 ≤ (S.card : ℝ) * M ^ 2 := by
    calc ∑ j ∈ S, x j ^ 2 ≤ ∑ _j ∈ S, M ^ 2 :=
          Finset.sum_le_sum fun j _ => odd_sq_le_sq (hx0 j) (hxM j)
      _ = (S.card : ℝ) * M ^ 2 := by rw [Finset.sum_const, nsmul_eq_mul]
  have hS_ysq : ∑ j ∈ S, y j ^ 2 ≤ (S.card : ℝ) * M ^ 2 := by
    calc ∑ j ∈ S, y j ^ 2 ≤ ∑ _j ∈ S, M ^ 2 :=
          Finset.sum_le_sum fun j _ => odd_sq_le_sq (hy0 j) (hyM j)
      _ = (S.card : ℝ) * M ^ 2 := by rw [Finset.sum_const, nsmul_eq_mul]
  have hT_xsq : 1 - (S.card : ℝ) * M ^ 2 ≤ ∑ j ∈ T, x j ^ 2 := by
    have hsp : ∑ j ∈ S, x j ^ 2 + ∑ j ∈ T, x j ^ 2 = 1 := by
      rw [← Finset.sum_union hdisj, hcov]; exact hxn
    linarith
  have hT_ysq : 1 - (S.card : ℝ) * M ^ 2 ≤ ∑ j ∈ T, y j ^ 2 := by
    have hsp : ∑ j ∈ S, y j ^ 2 + ∑ j ∈ T, y j ^ 2 = 1 := by
      rw [← Finset.sum_union hdisj, hcov]; exact hyn
    linarith
  -- Show `M - d_x ≥ 0` and `M - d_y ≥ 0` via `M * ∑_T x_j ≥ ∑_T x_j^2 ≥ (T.card - 1) * M^2`
  have hMx : (∑ j ∈ T, x j ^ 2) ≤ M * ∑ j ∈ T, x j := by
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun j _ => ?_
    have := mul_le_mul_of_nonneg_right (hxM j) (hx0 j)
    linarith [show x j ^ 2 = x j * x j by ring]
  have hMy : (∑ j ∈ T, y j ^ 2) ≤ M * ∑ j ∈ T, y j := by
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun j _ => ?_
    have := mul_le_mul_of_nonneg_right (hyM j) (hy0 j)
    linarith [show y j ^ 2 = y j * y j by ring]
  have hAx_ge : ((T.card : ℝ) - 1) * M ^ 2 ≤ ∑ j ∈ T, x j ^ 2 := by
    have h1 : (S.card : ℝ) + ((T.card : ℝ) - 1) = 2 * (k : ℝ) := by linarith
    have h2 : (S.card : ℝ) * M ^ 2 + ((T.card : ℝ) - 1) * M ^ 2 = 2 * (k : ℝ) * M ^ 2 := by
      rw [← add_mul, h1]
    linarith
  have hAy_ge : ((T.card : ℝ) - 1) * M ^ 2 ≤ ∑ j ∈ T, y j ^ 2 := by
    have h1 : (S.card : ℝ) + ((T.card : ℝ) - 1) = 2 * (k : ℝ) := by linarith
    have h2 : (S.card : ℝ) * M ^ 2 + ((T.card : ℝ) - 1) * M ^ 2 = 2 * (k : ℝ) * M ^ 2 := by
      rw [← add_mul, h1]
    linarith
  have hdx_ge : 0 ≤ M - ((T.card : ℝ) * M - ∑ j ∈ T, x j) := by
    have h1 : ((T.card : ℝ) - 1) * M * M ≤ M * ∑ j ∈ T, x j := by nlinarith
    have h2 : ((T.card : ℝ) - 1) * M ≤ ∑ j ∈ T, x j := by
      by_contra hc; push Not at hc
      have := mul_lt_mul_of_pos_left hc hMpos
      nlinarith
    linarith
  have hdy_ge : 0 ≤ M - ((T.card : ℝ) * M - ∑ j ∈ T, y j) := by
    have h1 : ((T.card : ℝ) - 1) * M * M ≤ M * ∑ j ∈ T, y j := by nlinarith
    have h2 : ((T.card : ℝ) - 1) * M ≤ ∑ j ∈ T, y j := by
      by_contra hc; push Not at hc
      have := mul_lt_mul_of_pos_left hc hMpos
      nlinarith
    linarith
  -- Apply Louvre slack inequality on `T`
  have hlx := louvre_finset_slack T x M (fun j _ => hxM j)
  have hly := louvre_finset_slack T y M (fun j _ => hyM j)
  have hgap : (M / 2) ^ 2 < 1 - 2 * (k : ℝ) * M ^ 2 := by
    have hq : (M / 2) ^ 2 = M ^ 2 / 4 := by ring
    linarith
  have hsum_ident : (S.card : ℝ) * M ^ 2 + ((T.card : ℝ) - 1) * M ^ 2 = 2 * (k : ℝ) * M ^ 2 := by
    have h1 : (S.card : ℝ) + ((T.card : ℝ) - 1) = 2 * (k : ℝ) := by linarith
    rw [← add_mul, h1]
  have hdx_sq : (M / 2) ^ 2 < (M - ((T.card : ℝ) * M - ∑ j ∈ T, x j)) ^ 2 := by linarith
  have hdy_sq : (M / 2) ^ 2 < (M - ((T.card : ℝ) * M - ∑ j ∈ T, y j)) ^ 2 := by linarith
  have hdx_lt := odd_lt_of_sq_lt_sq hdx_ge hdx_sq
  have hdy_lt := odd_lt_of_sq_lt_sq hdy_ge hdy_sq
  have hsum_x_gt : ((T.card : ℝ) - 1 / 2) * M < ∑ j ∈ T, x j := by linarith
  have hsum_y_gt : ((T.card : ℝ) - 1 / 2) * M < ∑ j ∈ T, y j := by linarith
  -- Cross-box lower bound on `T`: `∑_T (M - x_j)(M - y_j) ≥ 0`
  have hcross : 0 ≤ ∑ j ∈ T, (M - x j) * (M - y j) :=
    Finset.sum_nonneg fun j _ => mul_nonneg (sub_nonneg.mpr (hxM j)) (sub_nonneg.mpr (hyM j))
  have hcross_exp : ∑ j ∈ T, (M - x j) * (M - y j) =
      (T.card : ℝ) * M ^ 2 - M * (∑ j ∈ T, x j) - M * (∑ j ∈ T, y j) + ∑ j ∈ T, x j * y j := by
    have hpt : ∀ j ∈ T, (M - x j) * (M - y j) = M ^ 2 - M * x j - M * y j + x j * y j :=
      fun j _ => by ring
    rw [Finset.sum_congr rfl hpt, Finset.sum_add_distrib, Finset.sum_sub_distrib,
        Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul, ← Finset.mul_sum, ← Finset.mul_sum]
  have hT_xy_gt : ((T.card : ℝ) - 1) * M ^ 2 < ∑ j ∈ T, x j * y j := by
    have h1 := mul_lt_mul_of_pos_left hsum_x_gt hMpos
    have h2 := mul_lt_mul_of_pos_left hsum_y_gt hMpos
    have h3 : M * (((T.card : ℝ) - 1 / 2) * M) + M * (((T.card : ℝ) - 1 / 2) * M) -
        (T.card : ℝ) * M ^ 2 = ((T.card : ℝ) - 1) * M ^ 2 := by ring
    linarith
  have hS_xy_le : ∑ j ∈ S, x j * y j ≤ (S.card : ℝ) * M ^ 2 := by
    calc ∑ j ∈ S, x j * y j ≤ ∑ _j ∈ S, M ^ 2 := by
          refine Finset.sum_le_sum fun j _ => ?_
          have := mul_le_mul (hxM j) (hyM j) (hy0 j) hM0
          linarith [show M ^ 2 = M * M by ring]
      _ = (S.card : ℝ) * M ^ 2 := by rw [Finset.sum_const, nsmul_eq_mul]
  -- Since `S.card ≤ k` and `S.card + T.card = 2k + 1`, we have `S.card ≤ T.card - 1`
  have hST_le : (S.card : ℝ) * M ^ 2 ≤ ((T.card : ℝ) - 1) * M ^ 2 := by
    have : (S.card : ℝ) ≤ (T.card : ℝ) - 1 := by linarith
    exact mul_le_mul_of_nonneg_right this (sq_nonneg M)
  linarith

/-- Universal odd-`r` polynomial lower bound on `V_2(ℝ^{2k+1})`:
    for all `k ≥ 1` and orthonormal `u, v ∈ ℝ^{2k+1}` bounded by `M`, `4 ≤ (8k + 1) M^2`. -/
theorem minimax_two_orthonormal_odd_sq (k : ℕ) (hk : 1 ≤ k)
    (u v : Fin (2 * k + 1) → ℝ) (M : ℝ)
    (hu : ∑ j : Fin (2 * k + 1), u j ^ 2 = 1)
    (hv : ∑ j : Fin (2 * k + 1), v j ^ 2 = 1)
    (huv : ∑ j : Fin (2 * k + 1), u j * v j = 0)
    (huM : ∀ j : Fin (2 * k + 1), |u j| ≤ M)
    (hvM : ∀ j : Fin (2 * k + 1), |v j| ≤ M) :
    (4 : ℝ) ≤ (8 * (k : ℝ) + 1) * M ^ 2 := by
  classical
  let P : Finset (Fin (2 * k + 1)) := Finset.univ.filter (fun j => 0 ≤ u j * v j)
  let N : Finset (Fin (2 * k + 1)) := Finset.univ.filter (fun j => ¬ (0 ≤ u j * v j))
  have hdisj : Disjoint P N := Finset.disjoint_filter.mpr fun _ _ h1 h2 => h2 h1
  have hcov : P ∪ N = Finset.univ := Finset.filter_union_filter_not_eq _ _
  have hP_eq : ∑ j ∈ P, u j * v j = ∑ j ∈ P, |u j| * |v j| := by
    refine Finset.sum_congr rfl fun j hj => ?_
    have hnn : 0 ≤ u j * v j := (Finset.mem_filter.mp hj).2
    rw [← abs_mul, abs_of_nonneg hnn]
  have hN_eq : ∑ j ∈ N, u j * v j = - ∑ j ∈ N, |u j| * |v j| := by
    rw [← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun j hj => ?_
    have hneg : u j * v j < 0 := lt_of_not_ge (Finset.mem_filter.mp hj).2
    rw [← abs_mul, abs_of_neg hneg, neg_neg]
  have hsum_eq : ∑ j ∈ P, |u j| * |v j| = ∑ j ∈ N, |u j| * |v j| := by
    have hsp : ∑ j ∈ P, u j * v j + ∑ j ∈ N, u j * v j = 0 := by
      rw [← Finset.sum_union hdisj, hcov]; exact huv
    linarith
  have hxn : ∑ j : Fin (2 * k + 1), |u j| ^ 2 = 1 := by simpa [sq_abs] using hu
  have hyn : ∑ j : Fin (2 * k + 1), |v j| ^ 2 = 1 := by simpa [sq_abs] using hv
  have hcards : P.card + N.card = 2 * k + 1 := by
    have h := Finset.card_union_of_disjoint hdisj
    rw [hcov, Finset.card_univ, Fintype.card_fin] at h
    exact h.symm
  by_cases hP : P.card ≤ k
  · exact odd_partition_core k hk (fun j => |u j|) (fun j => |v j|) M P N hdisj hcov hP
      (fun j => abs_nonneg _) (fun j => abs_nonneg _) huM hvM hxn hyn hsum_eq
  · have hN : N.card ≤ k := by omega
    exact odd_partition_core k hk (fun j => |u j|) (fun j => |v j|) M N P hdisj.symm
      (by rw [Finset.union_comm]; exact hcov) hN
      (fun j => abs_nonneg _) (fun j => abs_nonneg _) huM hvM hxn hyn hsum_eq.symm

/-- Universal odd-`r` coherence lower bound on `O(2k+1)`:
    `2 / √(8k + 1) ≤ M` for every `Q ∈ O(2k+1)` with `|Q i j| ≤ M`. -/
theorem minimax_flat_orth_odd_lower (k : ℕ) (hk : 1 ≤ k)
    (Q : Matrix (Fin (2 * k + 1)) (Fin (2 * k + 1)) ℝ) (M : ℝ)
    (hQ : Q * Qᵀ = 1)
    (hM : ∀ i j : Fin (2 * k + 1), |Q i j| ≤ M) :
    2 / Real.sqrt (8 * (k : ℝ) + 1) ≤ M := by
  let i0 : Fin (2 * k + 1) := ⟨0, by omega⟩
  let i1 : Fin (2 * k + 1) := ⟨1, by omega⟩
  have hne : i0 ≠ i1 := by intro h; have := congr_arg Fin.val h; simp [i0, i1] at this
  have hu : ∑ j : Fin (2 * k + 1), Q i0 j ^ 2 = 1 := by
    have h := congr_fun (congr_fun hQ i0) i0
    simpa [Matrix.mul_apply, Matrix.transpose_apply, Matrix.one_apply, sq] using h
  have hv : ∑ j : Fin (2 * k + 1), Q i1 j ^ 2 = 1 := by
    have h := congr_fun (congr_fun hQ i1) i1
    simpa [Matrix.mul_apply, Matrix.transpose_apply, Matrix.one_apply, sq] using h
  have huv : ∑ j : Fin (2 * k + 1), Q i0 j * Q i1 j = 0 := by
    have h := congr_fun (congr_fun hQ i0) i1
    simpa [Matrix.mul_apply, Matrix.transpose_apply, Matrix.one_apply, hne] using h
  have hsq := minimax_two_orthonormal_odd_sq k hk (Q i0) (Q i1) M hu hv huv (hM i0) (hM i1)
  have hM0 : 0 ≤ M := le_trans (abs_nonneg _) (hM i0 i0)
  have hk0 : (0 : ℝ) < 8 * (k : ℝ) + 1 := by positivity
  have hspos : 0 < Real.sqrt (8 * (k : ℝ) + 1) := Real.sqrt_pos.mpr hk0
  rw [div_le_iff₀ hspos]
  have hsq' : (2 : ℝ) ^ 2 ≤ (M * Real.sqrt (8 * (k : ℝ) + 1)) ^ 2 := by
    rw [mul_pow, Real.sq_sqrt (le_of_lt hk0)]
    linarith
  by_contra hlt
  push Not at hlt
  have hnn : 0 ≤ M * Real.sqrt (8 * (k : ℝ) + 1) := mul_nonneg hM0 (le_of_lt hspos)
  have h2 := odd_sq_le_sq hnn (le_of_lt hlt)
  have hstrict : (M * Real.sqrt (8 * (k : ℝ) + 1)) ^ 2 < 2 ^ 2 := by
    have hprod : 0 < (2 - M * Real.sqrt (8 * (k : ℝ) + 1)) * (2 + M * Real.sqrt (8 * (k : ℝ) + 1)) :=
      mul_pos (by linarith) (by linarith)
    linarith
  linarith

/-- Strict improvement over the Hadamard bound `1 / √(2k+1)` for every odd `r = 2k + 1 ≥ 3`. -/
theorem odd_bound_strictly_beats_hadamard (k : ℕ) (hk : 1 ≤ k) :
    1 / Real.sqrt (2 * (k : ℝ) + 1) < 2 / Real.sqrt (8 * (k : ℝ) + 1) := by
  have hk1 : (1 : ℝ) ≤ (k : ℝ) := by exact_mod_cast hk
  have h1 : (0 : ℝ) < 2 * (k : ℝ) + 1 := by linarith
  have h2 : (0 : ℝ) < 8 * (k : ℝ) + 1 := by linarith
  have hs1 : 0 < Real.sqrt (2 * (k : ℝ) + 1) := Real.sqrt_pos.mpr h1
  have hs2 : 0 < Real.sqrt (8 * (k : ℝ) + 1) := Real.sqrt_pos.mpr h2
  rw [div_lt_div_iff₀ hs1 hs2]
  have hsq : Real.sqrt (8 * (k : ℝ) + 1) ^ 2 < (2 * Real.sqrt (2 * (k : ℝ) + 1)) ^ 2 := by
    rw [mul_pow, Real.sq_sqrt (le_of_lt h2), Real.sq_sqrt (le_of_lt h1)]
    linarith
  have := odd_lt_of_sq_lt_sq (by positivity) hsq
  linarith

/-- Exact sharpness on the Stiefel manifold `V_2(ℝ^{2k+1})`:
    for every `k ≥ 1`, there exist orthonormal `u, v ∈ ℝ^{2k+1}` with max entry `2 / √(8k + 1)`. -/
theorem minimax_two_orthonormal_odd_attained (k : ℕ) (hk : 1 ≤ k) :
    ∃ u v : Fin (2 * k + 1) → ℝ,
      (∑ j : Fin (2 * k + 1), u j ^ 2 = 1) ∧
      (∑ j : Fin (2 * k + 1), v j ^ 2 = 1) ∧
      (∑ j : Fin (2 * k + 1), u j * v j = 0) ∧
      (∀ j : Fin (2 * k + 1), |u j| ≤ 2 / Real.sqrt (8 * (k : ℝ) + 1)) ∧
      (∀ j : Fin (2 * k + 1), |v j| ≤ 2 / Real.sqrt (8 * (k : ℝ) + 1)) := by
  set s : ℝ := Real.sqrt (8 * (k : ℝ) + 1)
  have hkpos : (0 : ℝ) < 8 * (k : ℝ) + 1 := by positivity
  have hspos : 0 < s := Real.sqrt_pos.mpr hkpos
  have hs2 : s ^ 2 = 8 * (k : ℝ) + 1 := Real.sq_sqrt (le_of_lt hkpos)
  let u : Fin (2 * k + 1) → ℝ := fun j => if j.val < 2 * k then 2 / s else 1 / s
  let v : Fin (2 * k + 1) → ℝ := fun j =>
    if j.val < k then -(2 / s) else if j.val = k then 1 / s else 2 / s
  -- Helper cardinality counts for `Fin (2*k+1)` subsets
  have hcard_lt2k : (Finset.univ.filter (fun j : Fin (2 * k + 1) => j.val < 2 * k)).card = 2 * k := by
    have h1 : Finset.univ.filter (fun j : Fin (2 * k + 1) => ¬ j.val < 2 * k) = {⟨2 * k, by omega⟩} := by
      ext j; simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_singleton, Fin.ext_iff]
      omega
    have hc := finset_filter_card_add_not (Finset.univ : Finset (Fin (2 * k + 1))) (fun j => j.val < 2 * k)
    rw [h1, Finset.card_singleton, Finset.card_univ, Fintype.card_fin] at hc
    omega
  have hcard_ltk : (Finset.univ.filter (fun j : Fin (2 * k + 1) => j.val < k)).card = k := by
    let emb : Fin k ↪ Fin (2 * k + 1) :=
      ⟨fun a => ⟨a.val, by omega⟩, fun a b h => Fin.ext (by injection h)⟩
    have hbij : (Finset.univ.filter (fun j : Fin (2 * k + 1) => j.val < k)) =
        (Finset.univ : Finset (Fin k)).map emb := by
      ext j
      simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_map, emb]
      constructor
      · intro hj; exact ⟨⟨j.val, hj⟩, Fin.ext rfl⟩
      · rintro ⟨a, rfl⟩; exact a.isLt
    rw [hbij, Finset.card_map, Finset.card_univ, Fintype.card_fin]
  have hcard_eqk : (Finset.univ.filter (fun j : Fin (2 * k + 1) => j.val = k)).card = 1 := by
    have h1 : Finset.univ.filter (fun j : Fin (2 * k + 1) => j.val = k) = {⟨k, by omega⟩} := by
      ext j; simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_singleton, Fin.ext_iff]
    rw [h1, Finset.card_singleton]
  have hcard_eq2k : (Finset.univ.filter (fun j : Fin (2 * k + 1) => j.val = 2 * k)).card = 1 := by
    have h1 : Finset.univ.filter (fun j : Fin (2 * k + 1) => j.val = 2 * k) = {⟨2 * k, by omega⟩} := by
      ext j; simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_singleton, Fin.ext_iff]
    rw [h1, Finset.card_singleton]
  refine ⟨u, v, ?_, ?_, ?_, ?_, ?_⟩
  · -- `∑ u j ^ 2 = 1`
    have hpt : ∀ j : Fin (2 * k + 1),
        u j ^ 2 = (if j.val < 2 * k then (4 / s ^ 2) else 0) +
                  (if j.val = 2 * k then (1 / s ^ 2) else 0) := by
      intro j
      by_cases h : j.val < 2 * k
      · have hne : j.val ≠ 2 * k := by omega
        simp [u, h, hne]; ring
      · have heq : j.val = 2 * k := by omega
        simp only [u, h, ↓reduceIte, zero_add]
        simp only [heq, ↓reduceIte]; ring
    simp_rw [hpt, Finset.sum_add_distrib, Finset.sum_ite, Finset.sum_const_zero, add_zero,
      Finset.sum_const, nsmul_eq_mul, hcard_lt2k, hcard_eq2k]
    push_cast
    have hsne : s ^ 2 ≠ 0 := by positivity
    field_simp [hsne]
    linarith
  · -- `∑ v j ^ 2 = 1`
    have hpt : ∀ j : Fin (2 * k + 1),
        v j ^ 2 = (4 / s ^ 2) - (if j.val = k then (3 / s ^ 2) else 0) := by
      intro j
      by_cases h1 : j.val < k
      · have hne : j.val ≠ k := by omega
        simp [v, h1, hne]; ring
      · by_cases h2 : j.val = k
        · simp [v, h2]; ring
        · simp [v, h1, h2]; ring
    simp_rw [hpt, Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul,
      Finset.card_univ, Fintype.card_fin, Finset.sum_ite, Finset.sum_const_zero, add_zero,
      Finset.sum_const, nsmul_eq_mul, hcard_eqk]
    push_cast
    have hsne : s ^ 2 ≠ 0 := by positivity
    field_simp [hsne]
    linarith
  · -- `∑ u j * v j = 0`
    have hpt : ∀ j : Fin (2 * k + 1),
        u j * v j = (4 / s ^ 2) -
                    (if j.val < k then (8 / s ^ 2) else 0) -
                    (if j.val = k then (2 / s ^ 2) else 0) -
                    (if j.val = 2 * k then (2 / s ^ 2) else 0) := by
      intro j
      by_cases h1 : j.val < k
      · have hlt2k : j.val < 2 * k := by omega
        have hnek : j.val ≠ k := by omega
        have hne2k : j.val ≠ 2 * k := by omega
        simp [u, v, h1, hlt2k, hnek, hne2k]; ring
      · by_cases h2 : j.val = k
        · have hlt2k : j.val < 2 * k := by omega
          have hne2k : j.val ≠ 2 * k := by omega
          simp only [u, v, h1, hlt2k, hne2k, ↓reduceIte]
          simp only [h2, ↓reduceIte]; ring
        · by_cases h3 : j.val < 2 * k
          · have hne2k : j.val ≠ 2 * k := by omega
            simp only [u, v, h1, h2, h3, hne2k, ↓reduceIte]; ring
          · have heq2k : j.val = 2 * k := by omega
            simp only [u, v, h1, h2, h3, ↓reduceIte]
            simp only [heq2k, ↓reduceIte]; ring
    simp_rw [hpt, Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul,
      Finset.card_univ, Fintype.card_fin, Finset.sum_ite, Finset.sum_const_zero, add_zero,
      Finset.sum_const, nsmul_eq_mul, hcard_ltk, hcard_eqk, hcard_eq2k]
    push_cast
    ring
  · intro j
    by_cases h : j.val < 2 * k
    · simp only [u, h, ↓reduceIte, abs_of_pos (div_pos two_pos hspos), le_refl]
    · simp only [u, h, ↓reduceIte, abs_of_pos (div_pos one_pos hspos)]
      exact div_le_div_of_nonneg_right (by norm_num) (le_of_lt hspos)
  · intro j
    by_cases h1 : j.val < k
    · simp only [v, h1, ↓reduceIte, abs_neg, abs_of_pos (div_pos two_pos hspos), le_refl]
    · by_cases h2 : j.val = k
      · simp only [v, h1, ↓reduceIte]
        simp only [h2, ↓reduceIte]
        rw [abs_of_pos (div_pos one_pos hspos)]
        exact div_le_div_of_nonneg_right (by norm_num) (le_of_lt hspos)
      · simp only [v, h1, h2, ↓reduceIte, abs_of_pos (div_pos two_pos hspos), le_refl]

/-! ### Part 2: Full-O(5) Strict `1/2 < M` Lower Bound Helpers -/

private lemma o5_row_dot (Q : Matrix (Fin 5) (Fin 5) ℝ) (hQ : Q * Qᵀ = 1) (i k : Fin 5) :
    ∑ j : Fin 5, Q i j * Q k j = if i = k then 1 else 0 := by
  have h := congr_fun (congr_fun hQ i) k
  simpa [Matrix.mul_apply, Matrix.transpose_apply, Matrix.one_apply] using h

private lemma o5_col_dot (Q : Matrix (Fin 5) (Fin 5) ℝ) (hQ : Qᵀ * Q = 1) (j l : Fin 5) :
    ∑ i : Fin 5, Q i j * Q i l = if j = l then 1 else 0 := by
  have h := congr_fun (congr_fun hQ j) l
  simpa [Matrix.mul_apply, Matrix.transpose_apply, Matrix.one_apply] using h

/-- For any zero-sum unit vector `w : Fin 4 → ℝ`, `(∑ b, |w b|)^2 ≥ 2`. -/
private lemma zero_sum_unit_fin4_l1_sq (w : Fin 4 → ℝ)
    (hsum : ∑ b : Fin 4, w b = 0)
    (hnorm : ∑ b : Fin 4, w b ^ 2 = 1) :
    (2 : ℝ) ≤ (∑ b : Fin 4, |w b|) ^ 2 := by
  let p : Fin 4 → ℝ := fun b => max (w b) 0
  let n : Fin 4 → ℝ := fun b => max (-w b) 0
  have hp0 : ∀ b, 0 ≤ p b := fun b => le_max_right _ _
  have hn0 : ∀ b, 0 ≤ n b := fun b => le_max_right _ _
  have hsub : ∀ b, w b = p b - n b := by
    intro b; simp only [p, n]
    rcases le_or_gt 0 (w b) with h | h
    · rw [max_eq_left h, max_eq_right (by linarith)]; ring
    · rw [max_eq_right (le_of_lt h), max_eq_left (by linarith)]; ring
  have hadd : ∀ b, |w b| = p b + n b := by
    intro b; simp only [p, n]
    rcases le_or_gt 0 (w b) with h | h
    · rw [abs_of_nonneg h, max_eq_left h, max_eq_right (by linarith)]; ring
    · rw [abs_of_neg h, max_eq_right (le_of_lt h), max_eq_left (by linarith)]; ring
  have hsq : ∀ b, w b ^ 2 = p b ^ 2 + n b ^ 2 := by
    intro b; simp only [p, n]
    rcases le_or_gt 0 (w b) with h | h
    · rw [max_eq_left h, max_eq_right (by linarith)]; ring
    · rw [max_eq_right (le_of_lt h), max_eq_left (by linarith)]; ring
  have hP_eq_N : ∑ b : Fin 4, p b = ∑ b : Fin 4, n b := by
    have h1 : ∑ b : Fin 4, w b = ∑ b : Fin 4, p b - ∑ b : Fin 4, n b := by
      simp_rw [hsub, Finset.sum_sub_distrib]
    linarith
  have hL : ∑ b : Fin 4, |w b| = 2 * ∑ b : Fin 4, p b := by
    simp_rw [hadd, Finset.sum_add_distrib]; linarith
  have hsq_le_sq_sum : ∀ f : Fin 4 → ℝ, (∀ b, 0 ≤ f b) →
      ∑ b : Fin 4, f b ^ 2 ≤ (∑ b : Fin 4, f b) ^ 2 := by
    intro f hf
    rw [Fin.sum_univ_four, Fin.sum_univ_four]
    have h01 := mul_nonneg (hf 0) (hf 1)
    have h02 := mul_nonneg (hf 0) (hf 2)
    have h03 := mul_nonneg (hf 0) (hf 3)
    have h12 := mul_nonneg (hf 1) (hf 2)
    have h13 := mul_nonneg (hf 1) (hf 3)
    have h23 := mul_nonneg (hf 2) (hf 3)
    nlinarith
  have hPsq := hsq_le_sq_sum p hp0
  have hNsq := hsq_le_sq_sum n hn0
  have h1 : 1 = ∑ b : Fin 4, p b ^ 2 + ∑ b : Fin 4, n b ^ 2 := by
    rw [← hnorm]; simp_rw [hsq, Finset.sum_add_distrib]
  rw [hL, hP_eq_N] at *
  nlinarith

/-- For any 3 reals `x, y, z`, `|x| + |y| + |z|` is bounded by the max of the 4 tetrahedral signs. -/
private lemma l1_le_max_tetra_signs (x y z C : ℝ)
    (h0 : |x + y + z| ≤ C)
    (h1 : |x - y - z| ≤ C)
    (h2 : |-x + y - z| ≤ C)
    (h3 : |-x - y + z| ≤ C) :
    |x| + |y| + |z| ≤ C := by
  rcases le_or_gt 0 x with hx | hx <;>
  rcases le_or_gt 0 y with hy | hy <;>
  rcases le_or_gt 0 z with hz | hz
  · rw [abs_of_nonneg hx, abs_of_nonneg hy, abs_of_nonneg hz]
    exact le_trans (le_abs_self _) h0
  · rw [abs_of_nonneg hx, abs_of_nonneg hy, abs_of_neg hz]
    have := neg_le_abs (-x - y + z); linarith
  · rw [abs_of_nonneg hx, abs_of_neg hy, abs_of_nonneg hz]
    have := neg_le_abs (-x + y - z); linarith
  · rw [abs_of_nonneg hx, abs_of_neg hy, abs_of_neg hz]
    exact le_trans (le_abs_self _) h1
  · rw [abs_of_neg hx, abs_of_nonneg hy, abs_of_nonneg hz]
    have := neg_le_abs (x - y - z); linarith
  · rw [abs_of_neg hx, abs_of_nonneg hy, abs_of_neg hz]
    exact le_trans (le_abs_self _) h2
  · rw [abs_of_neg hx, abs_of_neg hy, abs_of_nonneg hz]
    exact le_trans (le_abs_self _) h3
  · rw [abs_of_neg hx, abs_of_neg hy, abs_of_neg hz]
    have := neg_le_abs (x + y + z); linarith

/-- Case 1 of `O(5)` lower bound: no `Q ∈ O(5)` with `|Q i j| ≤ 1/2` can have a zero entry. -/
private lemma o5_no_zero_at_half (Q : Matrix (Fin 5) (Fin 5) ℝ)
    (hQr : Q * Qᵀ = 1) (hQc : Qᵀ * Q = 1)
    (hM : ∀ i j : Fin 5, |Q i j| ≤ 1 / 2)
    (i0 j0 : Fin 5) (h0 : Q i0 j0 = 0) : False := by
  -- Every `k ≠ j0` in row `i0` has `|Q i0 k| = 1/2`, and every `i ≠ i0` in col `j0` has `|Q i j0| = 1/2`
  have hrow_half : ∀ k : Fin 5, k ≠ j0 → |Q i0 k| = 1 / 2 := by
    intro k hk
    have hnorm : ∑ j : Fin 5, Q i0 j ^ 2 = 1 := by
      have h := o5_row_dot Q hQr i0 i0; simp only [↓reduceIte] at h; simpa [sq] using h
    have hrem : ∑ j ∈ (Finset.univ.erase j0), Q i0 j ^ 2 = 1 := by
      have := Finset.add_sum_erase Finset.univ (fun j => Q i0 j ^ 2) (Finset.mem_univ j0)
      rw [h0] at this; linarith
    have hle : ∀ j ∈ (Finset.univ.erase j0), Q i0 j ^ 2 ≤ 1 / 4 := by
      intro j _
      have := odd_sq_le_sq (abs_nonneg _) (hM i0 j)
      rw [sq_abs] at this; linarith
    have hcard : (Finset.univ.erase j0 : Finset (Fin 5)).card = 4 := by
      rw [Finset.card_erase_of_mem (Finset.mem_univ _), Finset.card_univ, Fintype.card_fin]
    have hsum_eq : ∑ j ∈ (Finset.univ.erase j0), (1 / 4 - Q i0 j ^ 2) = 0 := by
      rw [Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul, hcard]
      push_cast; linarith
    have hterm : 1 / 4 - Q i0 k ^ 2 = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg fun j hj => sub_nonneg.mpr (hle j hj)).mp hsum_eq
        k (Finset.mem_erase.mpr ⟨hk, Finset.mem_univ _⟩)
    have hsq : |Q i0 k| ^ 2 = (1 / 2 : ℝ) ^ 2 := by rw [sq_abs]; linarith
    have hpos : 0 ≤ |Q i0 k| := abs_nonneg _
    nlinarith
  have hcol_half : ∀ i : Fin 5, i ≠ i0 → |Q i j0| = 1 / 2 := by
    intro i hi
    have hnorm : ∑ r : Fin 5, Q r j0 ^ 2 = 1 := by
      have h := o5_col_dot Q hQc j0 j0; simp only [↓reduceIte] at h; simpa [sq] using h
    have hrem : ∑ r ∈ (Finset.univ.erase i0), Q r j0 ^ 2 = 1 := by
      have := Finset.add_sum_erase Finset.univ (fun r => Q r j0 ^ 2) (Finset.mem_univ i0)
      rw [h0] at this; linarith
    have hle : ∀ r ∈ (Finset.univ.erase i0), Q r j0 ^ 2 ≤ 1 / 4 := by
      intro r _
      have := odd_sq_le_sq (abs_nonneg _) (hM r j0)
      rw [sq_abs] at this; linarith
    have hcard : (Finset.univ.erase i0 : Finset (Fin 5)).card = 4 := by
      rw [Finset.card_erase_of_mem (Finset.mem_univ _), Finset.card_univ, Fintype.card_fin]
    have hsum_eq : ∑ r ∈ (Finset.univ.erase i0), (1 / 4 - Q r j0 ^ 2) = 0 := by
      rw [Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul, hcard]
      push_cast; linarith
    have hterm : 1 / 4 - Q i j0 ^ 2 = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg fun r hr => sub_nonneg.mpr (hle r hr)).mp hsum_eq
        i (Finset.mem_erase.mpr ⟨hi, Finset.mem_univ _⟩)
    have hsq : |Q i j0| ^ 2 = (1 / 2 : ℝ) ^ 2 := by rw [sq_abs]; linarith
    have hpos : 0 ≤ |Q i j0| := abs_nonneg _
    nlinarith
  -- Sign-normalize so row `i0` and col `j0` have `+1/2` outside `(i0, j0)`
  let s : Fin 5 → ℝ := fun i => if i = i0 then 1 else 2 * Q i j0
  let t : Fin 5 → ℝ := fun j => if j = j0 then 1 else 2 * Q i0 j
  have hs_sq : ∀ i : Fin 5, s i ^ 2 = 1 := by
    intro i; by_cases hi : i = i0
    · simp [s, hi]
    · simp only [s, hi, ↓reduceIte]
      have h := hcol_half i hi
      have h2 : Q i j0 ^ 2 = 1 / 4 := by rw [← sq_abs, h]; norm_num
      linarith [show (2 * Q i j0) ^ 2 = 4 * Q i j0 ^ 2 by ring]
  have ht_sq : ∀ j : Fin 5, t j ^ 2 = 1 := by
    intro j; by_cases hj : j = j0
    · simp [t, hj]
    · simp only [t, hj, ↓reduceIte]
      have h := hrow_half j hj
      have h2 : Q i0 j ^ 2 = 1 / 4 := by rw [← sq_abs, h]; norm_num
      linarith [show (2 * Q i0 j) ^ 2 = 4 * Q i0 j ^ 2 by ring]
  have hs_abs : ∀ i, |s i| = 1 := fun i => by
    have h := hs_sq i; have h0' := abs_nonneg (s i); rw [← sq_abs] at h; nlinarith
  have ht_abs : ∀ j, |t j| = 1 := fun j => by
    have h := ht_sq j; have h0' := abs_nonneg (t j); rw [← sq_abs] at h; nlinarith
  let R : Matrix (Fin 5) (Fin 5) ℝ := fun i j => s i * t j * Q i j
  have hR_bound : ∀ i j, |R i j| ≤ 1 / 2 := by
    intro i j; simp only [R, abs_mul, hs_abs, ht_abs, one_mul]; exact hM i j
  have hR_row0 : ∀ j, j ≠ j0 → R i0 j = 1 / 2 := by
    intro j hj
    have h := hrow_half j hj
    have h2 : Q i0 j ^ 2 = 1 / 4 := by rw [← sq_abs, h]; norm_num
    simp only [R, s, t, ↓reduceIte, hj, one_mul]
    linarith [show 2 * Q i0 j * Q i0 j = 2 * Q i0 j ^ 2 by ring]
  have hR_col0 : ∀ i, i ≠ i0 → R i j0 = 1 / 2 := by
    intro i hi
    have h := hcol_half i hi
    have h2 : Q i j0 ^ 2 = 1 / 4 := by rw [← sq_abs, h]; norm_num
    simp only [R, s, t, ↓reduceIte, hi, mul_one]
    linarith [show 2 * Q i j0 * Q i j0 = 2 * Q i j0 ^ 2 by ring]
  have hR_00 : R i0 j0 = 0 := by simp [R, h0]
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
  have hR_cdot : ∀ j l : Fin 5, ∑ i : Fin 5, R i j * R i l = if j = l then 1 else 0 := by
    intro j l
    have h1 : ∑ i : Fin 5, R i j * R i l = t j * t l * ∑ i : Fin 5, Q i j * Q i l := by
      rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun i _ => ?_
      simp only [R]
      calc s i * t j * Q i j * (s i * t l * Q i l)
          = t j * t l * (Q i j * Q i l) * s i ^ 2 := by ring
        _ = t j * t l * (Q i j * Q i l) := by rw [hs_sq i, mul_one]
    rw [h1, o5_col_dot Q hQc j l]
    by_cases h : j = l
    · subst h; simp only [↓reduceIte, mul_one]; have := ht_sq j; linarith [show t j * t j = t j ^ 2 by ring]
    · simp [h]
  -- Extract the `4×4` complement block `B a b := R (i0.succAbove a) (j0.succAbove b)`
  let B : Matrix (Fin 4) (Fin 4) ℝ := fun a b => R (i0.succAbove a) (j0.succAbove b)
  have hB_bound : ∀ a b, |B a b| ≤ 1 / 2 := fun a b => hR_bound _ _
  have hB_rsum : ∀ a : Fin 4, ∑ b : Fin 4, B a b = 0 := by
    intro a
    have hne : i0 ≠ i0.succAbove a := (Fin.succAbove_ne i0 a).symm
    have hd := hR_rdot i0 (i0.succAbove a)
    simp only [hne, ↓reduceIte] at hd
    rw [Fin.sum_univ_succAbove _ j0, hR_00, zero_mul, zero_add] at hd
    have hpt : ∀ b : Fin 4, R i0 (j0.succAbove b) * R (i0.succAbove a) (j0.succAbove b) =
        (1 / 2) * B a b := by
      intro b; rw [hR_row0 (j0.succAbove b) (Fin.succAbove_ne j0 b)]
    simp_rw [hpt, ← Finset.mul_sum] at hd
    linarith
  have hB_csum : ∀ b : Fin 4, ∑ a : Fin 4, B a b = 0 := by
    intro b
    have hne : j0 ≠ j0.succAbove b := (Fin.succAbove_ne j0 b).symm
    have hd := hR_cdot j0 (j0.succAbove b)
    simp only [hne, ↓reduceIte] at hd
    rw [Fin.sum_univ_succAbove _ i0, hR_00, zero_mul, zero_add] at hd
    have hpt : ∀ a : Fin 4, R (i0.succAbove a) j0 * R (i0.succAbove a) (j0.succAbove b) =
        (1 / 2) * B a b := by
      intro a; rw [hR_col0 (i0.succAbove a) (Fin.succAbove_ne i0 a)]
    simp_rw [hpt, ← Finset.mul_sum] at hd
    linarith
  have hB_rdot : ∀ a a' : Fin 4, ∑ b : Fin 4, B a b * B a' b = (if a = a' then 1 else 0) - 1 / 4 := by
    intro a a'
    have hd := hR_rdot (i0.succAbove a) (i0.succAbove a')
    rw [Fin.sum_univ_succAbove _ j0, hR_col0 _ (Fin.succAbove_ne i0 a),
        hR_col0 _ (Fin.succAbove_ne i0 a')] at hd
    have hinj : (i0.succAbove a = i0.succAbove a') ↔ (a = a') := (Fin.succAbove_right_injective).eq_iff
    simp only [hinj] at hd
    linarith
  -- Project `B` onto the 3 orthogonal tetrahedral basis vectors of `1_4^⊥`
  let w0 : Fin 4 → ℝ := fun b => (B 0 b + B 1 b - B 2 b - B 3 b) / 2
  let w1 : Fin 4 → ℝ := fun b => (B 0 b - B 1 b + B 2 b - B 3 b) / 2
  let w2 : Fin 4 → ℝ := fun b => (B 0 b - B 1 b - B 2 b + B 3 b) / 2
  -- Zero sums of `w0, w1, w2`
  have hw0_sum : ∑ b : Fin 4, w0 b = 0 := by
    simp only [w0, sum_div_const, Finset.sum_sub_distrib, Finset.sum_add_distrib, hB_rsum]
    norm_num
  have hw1_sum : ∑ b : Fin 4, w1 b = 0 := by
    simp only [w1, sum_div_const, Finset.sum_sub_distrib, Finset.sum_add_distrib, hB_rsum]
    norm_num
  have hw2_sum : ∑ b : Fin 4, w2 b = 0 := by
    simp only [w2, sum_div_const, Finset.sum_sub_distrib, Finset.sum_add_distrib, hB_rsum]
    norm_num
  -- Unit norms of `w0, w1, w2` using `hB_rdot`
  have hdot_eval : ∀ a a' : Fin 4, ∑ b : Fin 4, B a b * B a' b = if a = a' then 3 / 4 else -(1 / 4) := by
    intro a a'; rw [hB_rdot a a']; by_cases h : a = a'
    · simp [h]; norm_num
    · simp [h]
  have hw0_norm : ∑ b : Fin 4, w0 b ^ 2 = 1 := by
    have hpt : ∀ b : Fin 4, w0 b ^ 2 =
        (B 0 b * B 0 b + B 1 b * B 1 b + B 2 b * B 2 b + B 3 b * B 3 b +
         2 * (B 0 b * B 1 b) - 2 * (B 0 b * B 2 b) - 2 * (B 0 b * B 3 b) -
         2 * (B 1 b * B 2 b) - 2 * (B 1 b * B 3 b) + 2 * (B 2 b * B 3 b)) / 4 := by
      intro b; simp only [w0]; ring
    simp only [hpt, sum_div_const, Finset.sum_add_distrib, Finset.sum_sub_distrib,
      ← Finset.mul_sum, hdot_eval]
    norm_num
  have hw1_norm : ∑ b : Fin 4, w1 b ^ 2 = 1 := by
    have hpt : ∀ b : Fin 4, w1 b ^ 2 =
        (B 0 b * B 0 b + B 1 b * B 1 b + B 2 b * B 2 b + B 3 b * B 3 b -
         2 * (B 0 b * B 1 b) + 2 * (B 0 b * B 2 b) - 2 * (B 0 b * B 3 b) -
         2 * (B 1 b * B 2 b) + 2 * (B 1 b * B 3 b) - 2 * (B 2 b * B 3 b)) / 4 := by
      intro b; simp only [w1]; ring
    simp only [hpt, sum_div_const, Finset.sum_add_distrib, Finset.sum_sub_distrib,
      ← Finset.mul_sum, hdot_eval]
    norm_num
  have hw2_norm : ∑ b : Fin 4, w2 b ^ 2 = 1 := by
    have hpt : ∀ b : Fin 4, w2 b ^ 2 =
        (B 0 b * B 0 b + B 1 b * B 1 b + B 2 b * B 2 b + B 3 b * B 3 b -
         2 * (B 0 b * B 1 b) - 2 * (B 0 b * B 2 b) + 2 * (B 0 b * B 3 b) +
         2 * (B 1 b * B 2 b) - 2 * (B 1 b * B 3 b) - 2 * (B 2 b * B 3 b)) / 4 := by
      intro b; simp only [w2]; ring
    simp only [hpt, sum_div_const, Finset.sum_add_distrib, Finset.sum_sub_distrib,
      ← Finset.mul_sum, hdot_eval]
    norm_num
  -- Lower bound each `L_k = ∑ b, |w_k b|` by `L_k^2 ≥ 2`
  have hL0 := zero_sum_unit_fin4_l1_sq w0 hw0_sum hw0_norm
  have hL1 := zero_sum_unit_fin4_l1_sq w1 hw1_sum hw1_norm
  have hL2 := zero_sum_unit_fin4_l1_sq w2 hw2_sum hw2_norm
  -- Upper bound `|w0 b| + |w1 b| + |w2 b| ≤ 1` for every `b` via column sum `0`
  have hcol_l1 : ∀ b : Fin 4, |w0 b| + |w1 b| + |w2 b| ≤ 1 := by
    intro b
    have hcs := hB_csum b
    rw [Fin.sum_univ_four] at hcs
    have he0 : w0 b + w1 b + w2 b = 2 * B 0 b := by simp only [w0, w1, w2]; linarith
    have he1 : w0 b - w1 b - w2 b = 2 * B 1 b := by simp only [w0, w1, w2]; linarith
    have he2 : -w0 b + w1 b - w2 b = 2 * B 2 b := by simp only [w0, w1, w2]; linarith
    have he3 : -w0 b - w1 b + w2 b = 2 * B 3 b := by simp only [w0, w1, w2]; linarith
    refine l1_le_max_tetra_signs (w0 b) (w1 b) (w2 b) 1 ?_ ?_ ?_ ?_
    · rw [he0, abs_mul, abs_of_pos two_pos]; linarith [hB_bound 0 b]
    · rw [he1, abs_mul, abs_of_pos two_pos]; linarith [hB_bound 1 b]
    · rw [he2, abs_mul, abs_of_pos two_pos]; linarith [hB_bound 2 b]
    · rw [he3, abs_mul, abs_of_pos two_pos]; linarith [hB_bound 3 b]
  -- Sum over `b : Fin 4`: `L0 + L1 + L2 ≤ 4`, contradicting `L0^2, L1^2, L2^2 ≥ 2` (`18 ≤ 16`)!
  set L0 := ∑ b : Fin 4, |w0 b|
  set L1 := ∑ b : Fin 4, |w1 b|
  set L2 := ∑ b : Fin 4, |w2 b|
  have hLsum : L0 + L1 + L2 ≤ 4 := by
    calc L0 + L1 + L2 = ∑ b : Fin 4, (|w0 b| + |w1 b| + |w2 b|) := by
          simp only [L0, L1, L2, Finset.sum_add_distrib]
      _ ≤ ∑ _b : Fin 4, (1 : ℝ) := Finset.sum_le_sum fun b _ => hcol_l1 b
      _ = 4 := by norm_num
  have hL0p : 0 ≤ L0 := Finset.sum_nonneg fun _ _ => abs_nonneg _
  have hL1p : 0 ≤ L1 := Finset.sum_nonneg fun _ _ => abs_nonneg _
  have hL2p : 0 ≤ L2 := Finset.sum_nonneg fun _ _ => abs_nonneg _
  have hL01 : 2 ≤ L0 * L1 := by
    have hmul : (4 : ℝ) ≤ (L0 * L1) ^ 2 := by
      have : (L0 * L1) ^ 2 = L0 ^ 2 * L1 ^ 2 := by ring
      nlinarith
    by_contra hlt; push Not at hlt
    have hnn := mul_nonneg hL0p hL1p
    nlinarith
  have hL02 : 2 ≤ L0 * L2 := by
    have hmul : (4 : ℝ) ≤ (L0 * L2) ^ 2 := by
      have : (L0 * L2) ^ 2 = L0 ^ 2 * L2 ^ 2 := by ring
      nlinarith
    by_contra hlt; push Not at hlt
    have hnn := mul_nonneg hL0p hL2p
    nlinarith
  have hL12 : 2 ≤ L1 * L2 := by
    have hmul : (4 : ℝ) ≤ (L1 * L2) ^ 2 := by
      have : (L1 * L2) ^ 2 = L1 ^ 2 * L2 ^ 2 := by ring
      nlinarith
    by_contra hlt; push Not at hlt
    have hnn := mul_nonneg hL1p hL2p
    nlinarith
  nlinarith

/-- Finite combinatorial star lemma on 4 distinct 2-element subsets of `Fin 5`:
    if 4 rows `S 1..4 : Fin 5 → Bool` each have exactly 2 `false` entries and every pair
    has inner product `∈ {-1, +1}` (equivalently, their `false`-sets intersect in exactly 1 element),
    then all 4 `false`-sets share a single common column `c` and cover the other 4 columns bijectively. -/
private lemma star_of_four_pairs_fin5 (f : Fin 5 → Fin 5 → Bool)
    (_hf0 : ∀ j : Fin 5, f 0 j = true)
    (hcnt : ∀ i : Fin 5, i ≠ 0 → (Finset.univ.filter (fun j => f i j = false)).card = 2)
    (hpair : ∀ i k : Fin 5, i ≠ k →
      (Finset.univ.filter (fun j => f i j = f k j)).card = 2 ∨
      (Finset.univ.filter (fun j => f i j = f k j)).card = 3) :
    ∃ (c : Fin 5) (g : Fin 5 → Fin 5),
      Function.Injective g ∧
      (∀ j : Fin 5, ∃ i : Fin 5, g i = j) ∧
      (∀ i : Fin 5, i ≠ 0 → f i c = false) ∧
      (∀ i j : Fin 5, i ≠ 0 → (f i j = false ↔ (j = c ∨ j = g i))) ∧
      g 0 = c := by
  -- For `i ≠ 0`, let `A i := filter (f i j = false)`; card = 2.
  let A : Fin 5 → Finset (Fin 5) := fun i => Finset.univ.filter (fun j => f i j = false)
  -- For distinct `i, k ≠ 0`, `(A i ∩ A k).card = 1`!
  have hinter : ∀ i k : Fin 5, i ≠ 0 → k ≠ 0 → i ≠ k → (A i ∩ A k).card = 1 := by
    intro i k hi0 hk0 hik
    -- Count agreements: `j` agrees iff `(j ∈ A i ∧ j ∈ A k) ∨ (j ∉ A i ∧ j ∉ A k)`.
    -- Thus `#agree = 5 - #(A i Δ A k) = 5 - (#A i + #A k - 2 #(A i ∩ A k)) = 1 + 2 #(A i ∩ A k)`.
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
  -- Pick the unique common element `c ∈ A 1 ∩ A 2`
  have h12 : (A 1 ∩ A 2).card = 1 := hinter 1 2 (by decide) (by decide) (by decide)
  obtain ⟨c, hc12⟩ := Finset.card_eq_one.mp h12
  have hcA1 : c ∈ A 1 := (Finset.mem_inter.mp (by rw [hc12]; exact Finset.mem_singleton_self c)).1
  have hcA2 : c ∈ A 2 := (Finset.mem_inter.mp (by rw [hc12]; exact Finset.mem_singleton_self c)).2
  -- Extract the other elements `a1 ∈ A 1 \ {c}` and `a2 ∈ A 2 \ {c}`
  have ha1_card : (A 1 \ {c}).card = 1 := by
    rw [Finset.card_sdiff_of_subset (Finset.singleton_subset_iff.mpr hcA1), hcnt 1 (by decide), Finset.card_singleton]
  have ha2_card : (A 2 \ {c}).card = 1 := by
    rw [Finset.card_sdiff_of_subset (Finset.singleton_subset_iff.mpr hcA2), hcnt 2 (by decide), Finset.card_singleton]
  obtain ⟨a1, ha1_eq⟩ := Finset.card_eq_one.mp ha1_card
  obtain ⟨a2, ha2_eq⟩ := Finset.card_eq_one.mp ha2_card
  have hA1_eq : A 1 = {c, a1} := by
    ext x
    have hx : x ∈ A 1 \ {c} ↔ x = a1 := by rw [ha1_eq, Finset.mem_singleton]
    simp only [Finset.mem_sdiff, Finset.mem_singleton] at hx
    simp only [Finset.mem_insert, Finset.mem_singleton]
    by_cases hxc : x = c
    · subst hxc; simp [hcA1]
    · tauto
  have hA2_eq : A 2 = {c, a2} := by
    ext x
    have hx : x ∈ A 2 \ {c} ↔ x = a2 := by rw [ha2_eq, Finset.mem_singleton]
    simp only [Finset.mem_sdiff, Finset.mem_singleton] at hx
    simp only [Finset.mem_insert, Finset.mem_singleton]
    by_cases hxc : x = c
    · subst hxc; simp [hcA2]
    · tauto
  have ha1_ne_c : a1 ≠ c := by
    have : a1 ∈ A 1 \ {c} := by rw [ha1_eq]; exact Finset.mem_singleton_self a1
    exact (Finset.mem_sdiff.mp this).2 |> Finset.notMem_singleton.mp
  have ha2_ne_c : a2 ≠ c := by
    have : a2 ∈ A 2 \ {c} := by rw [ha2_eq]; exact Finset.mem_singleton_self a2
    exact (Finset.mem_sdiff.mp this).2 |> Finset.notMem_singleton.mp
  have ha1_ne_a2 : a1 ≠ a2 := by
    intro heq; subst heq
    have hmem : a1 ∈ A 1 ∩ A 2 := Finset.mem_inter.mpr (by rw [hA1_eq, hA2_eq]; simp)
    rw [hc12, Finset.mem_singleton] at hmem
    exact ha1_ne_c hmem
  -- Show BOTH `c ∈ A 3` and `c ∈ A 4` (if either missed `c`, it would be `{a1, a2}`, leaving no room for the other!)
  have hmiss_eq : ∀ i : Fin 5, i ≠ 0 → i ≠ 1 → i ≠ 2 → c ∉ A i → A i = {a1, a2} := by
    intro i hi0 hi1 hi2 hcnot
    have h1 := hinter i 1 hi0 (by decide) hi1
    have h2 := hinter i 2 hi0 (by decide) hi2
    obtain ⟨x1, hx1⟩ := Finset.card_eq_one.mp h1
    obtain ⟨x2, hx2⟩ := Finset.card_eq_one.mp h2
    have hx1_in : x1 ∈ A i ∧ x1 ∈ A 1 := Finset.mem_inter.mp (by rw [hx1]; exact Finset.mem_singleton_self x1)
    have hx2_in : x2 ∈ A i ∧ x2 ∈ A 2 := Finset.mem_inter.mp (by rw [hx2]; exact Finset.mem_singleton_self x2)
    have hx1_eq : x1 = a1 := by
      rw [hA1_eq, Finset.mem_insert, Finset.mem_singleton] at hx1_in
      rcases hx1_in.2 with rfl | rfl
      · exact (hcnot hx1_in.1).elim
      · rfl
    have hx2_eq : x2 = a2 := by
      rw [hA2_eq, Finset.mem_insert, Finset.mem_singleton] at hx2_in
      rcases hx2_in.2 with rfl | rfl
      · exact (hcnot hx2_in.1).elim
      · rfl
    rw [hx1_eq] at hx1_in
    rw [hx2_eq] at hx2_in
    have hsub : ({a1, a2} : Finset (Fin 5)) ⊆ A i := by
      intro x hx; simp only [Finset.mem_insert, Finset.mem_singleton] at hx
      rcases hx with rfl | rfl <;> [exact hx1_in.1; exact hx2_in.1]
    have hcard_pair : ({a1, a2} : Finset (Fin 5)).card = 2 := Finset.card_pair ha1_ne_a2
    exact (Finset.eq_of_subset_of_card_le hsub (by rw [hcnt i hi0, hcard_pair])).symm
  have hcA3 : c ∈ A 3 := by
    by_contra hnot
    have h3eq := hmiss_eq 3 (by decide) (by decide) (by decide) hnot
    have h34 := hinter 3 4 (by decide) (by decide) (by decide)
    by_cases hc4 : c ∈ A 4
    · obtain ⟨y, hy⟩ := Finset.card_eq_one.mp h34
      have hy_in : y ∈ A 3 ∧ y ∈ A 4 := Finset.mem_inter.mp (by rw [hy]; exact Finset.mem_singleton_self y)
      rw [h3eq, Finset.mem_insert, Finset.mem_singleton] at hy_in
      rcases hy_in.1 with hya | hya
      · rw [hya] at hy_in
        have hsub : ({c, a1} : Finset (Fin 5)) ⊆ A 4 ∩ A 1 := by
          intro x hx; simp only [Finset.mem_insert, Finset.mem_singleton] at hx
          rcases hx with rfl | rfl
          · exact Finset.mem_inter.mpr ⟨hc4, hcA1⟩
          · exact Finset.mem_inter.mpr ⟨hy_in.2, by rw [hA1_eq]; simp⟩
        have hle := Finset.card_le_card hsub
        rw [Finset.card_pair ha1_ne_c.symm, hinter 4 1 (by decide) (by decide) (by decide)] at hle
        omega
      · rw [hya] at hy_in
        have hsub : ({c, a2} : Finset (Fin 5)) ⊆ A 4 ∩ A 2 := by
          intro x hx; simp only [Finset.mem_insert, Finset.mem_singleton] at hx
          rcases hx with rfl | rfl
          · exact Finset.mem_inter.mpr ⟨hc4, hcA2⟩
          · exact Finset.mem_inter.mpr ⟨hy_in.2, by rw [hA2_eq]; simp⟩
        have hle := Finset.card_le_card hsub
        rw [Finset.card_pair ha2_ne_c.symm, hinter 4 2 (by decide) (by decide) (by decide)] at hle
        omega
    · have h4eq := hmiss_eq 4 (by decide) (by decide) (by decide) hc4
      rw [h3eq, h4eq, Finset.inter_self, Finset.card_pair ha1_ne_a2] at h34
      omega
  have hcA4 : c ∈ A 4 := by
    by_contra hnot
    have h4eq := hmiss_eq 4 (by decide) (by decide) (by decide) hnot
    have h34 := hinter 3 4 (by decide) (by decide) (by decide)
    obtain ⟨y, hy⟩ := Finset.card_eq_one.mp h34
    have hy_in : y ∈ A 3 ∧ y ∈ A 4 := Finset.mem_inter.mp (by rw [hy]; exact Finset.mem_singleton_self y)
    rw [h4eq, Finset.mem_insert, Finset.mem_singleton] at hy_in
    rcases hy_in.2 with hya | hya
    · rw [hya] at hy_in
      have hsub : ({c, a1} : Finset (Fin 5)) ⊆ A 3 ∩ A 1 := by
        intro x hx; simp only [Finset.mem_insert, Finset.mem_singleton] at hx
        rcases hx with rfl | rfl
        · exact Finset.mem_inter.mpr ⟨hcA3, hcA1⟩
        · exact Finset.mem_inter.mpr ⟨hy_in.1, by rw [hA1_eq]; simp⟩
      have hle := Finset.card_le_card hsub
      rw [Finset.card_pair ha1_ne_c.symm, hinter 3 1 (by decide) (by decide) (by decide)] at hle
      omega
    · rw [hya] at hy_in
      have hsub : ({c, a2} : Finset (Fin 5)) ⊆ A 3 ∩ A 2 := by
        intro x hx; simp only [Finset.mem_insert, Finset.mem_singleton] at hx
        rcases hx with rfl | rfl
        · exact Finset.mem_inter.mpr ⟨hcA3, hcA2⟩
        · exact Finset.mem_inter.mpr ⟨hy_in.1, by rw [hA2_eq]; simp⟩
      have hle := Finset.card_le_card hsub
      rw [Finset.card_pair ha2_ne_c.symm, hinter 3 2 (by decide) (by decide) (by decide)] at hle
      omega
  -- Now extract unique `a3 ∈ A 3 \ {c}` and `a4 ∈ A 4 \ {c}`
  have ha3_card : (A 3 \ {c}).card = 1 := by
    rw [Finset.card_sdiff_of_subset (Finset.singleton_subset_iff.mpr hcA3), hcnt 3 (by decide), Finset.card_singleton]
  have ha4_card : (A 4 \ {c}).card = 1 := by
    rw [Finset.card_sdiff_of_subset (Finset.singleton_subset_iff.mpr hcA4), hcnt 4 (by decide), Finset.card_singleton]
  obtain ⟨a3, ha3_eq⟩ := Finset.card_eq_one.mp ha3_card
  obtain ⟨a4, ha4_eq⟩ := Finset.card_eq_one.mp ha4_card
  have hA3_eq : A 3 = {c, a3} := by
    ext x
    have hx : x ∈ A 3 \ {c} ↔ x = a3 := by rw [ha3_eq, Finset.mem_singleton]
    simp only [Finset.mem_sdiff, Finset.mem_singleton] at hx
    simp only [Finset.mem_insert, Finset.mem_singleton]
    by_cases hxc : x = c
    · subst hxc; simp [hcA3]
    · tauto
  have hA4_eq : A 4 = {c, a4} := by
    ext x
    have hx : x ∈ A 4 \ {c} ↔ x = a4 := by rw [ha4_eq, Finset.mem_singleton]
    simp only [Finset.mem_sdiff, Finset.mem_singleton] at hx
    simp only [Finset.mem_insert, Finset.mem_singleton]
    by_cases hxc : x = c
    · subst hxc; simp [hcA4]
    · tauto
  let g : Fin 5 → Fin 5 := fun i =>
    if i = 0 then c else if i = 1 then a1 else if i = 2 then a2 else if i = 3 then a3 else a4
  have hg_inj : Function.Injective g := by
    intro i k hik
    have hAi : ∀ m : Fin 5, m ≠ 0 → A m = {c, g m} := by
      intro m hm; fin_cases m
      · exact (hm rfl).elim
      · simpa [g] using hA1_eq
      · simpa [g] using hA2_eq
      · simpa [g] using hA3_eq
      · simpa [g] using hA4_eq
    have hne_c : ∀ m : Fin 5, m ≠ 0 → g m ≠ c := by
      intro m hm
      have hcard : (A m).card = 2 := hcnt m hm
      rw [hAi m hm] at hcard
      intro heq; rw [heq, Finset.pair_eq_singleton, Finset.card_singleton] at hcard; omega
    by_contra hne
    by_cases hi0 : i = 0
    · subst hi0; simp only [g, ↓reduceIte] at hik
      exact hne_c k (Ne.symm hne) hik.symm
    · by_cases hk0 : k = 0
      · subst hk0; simp only [g, ↓reduceIte] at hik
        exact hne_c i hi0 hik
      · have h1 := hinter i k hi0 hk0 hne
        rw [hAi i hi0, hAi k hk0, hik, Finset.inter_self, Finset.card_pair (hne_c k hk0).symm] at h1
        omega
  have hg_surj : Function.Surjective g := (Finite.injective_iff_surjective).mp hg_inj
  refine ⟨c, g, hg_inj, hg_surj, ?_, ?_, by simp [g]⟩
  · intro i hi
    have hmem : c ∈ A i := by
      fin_cases i
      · exact (hi rfl).elim
      · exact hcA1
      · exact hcA2
      · exact hcA3
      · exact hcA4
    exact (Finset.mem_filter.mp hmem).2
  · intro i j hi
    have hAi : A i = {c, g i} := by
      fin_cases i
      · exact (hi rfl).elim
      · simpa [g] using hA1_eq
      · simpa [g] using hA2_eq
      · simpa [g] using hA3_eq
      · simpa [g] using hA4_eq
    have : j ∈ A i ↔ j = c ∨ j = g i := by rw [hAi, Finset.mem_insert, Finset.mem_singleton]
    simpa [A] using this

/-- Case 2 of `O(5)` lower bound: no `Q ∈ O(5)` with all entries nonzero and `|Q i j| ≤ M ≤ 1/2`. -/
private lemma o5_no_nonzero_le_half (Q : Matrix (Fin 5) (Fin 5) ℝ) (M : ℝ)
    (hQr : Q * Qᵀ = 1) (hQc : Qᵀ * Q = 1)
    (hM : ∀ i j : Fin 5, |Q i j| ≤ M)
    (hMle : M ≤ 1 / 2)
    (hnz : ∀ i j : Fin 5, Q i j ≠ 0) : False := by
  have hMpos : 0 < M := lt_of_lt_of_le (abs_pos.mpr (hnz 0 0)) (hM 0 0)
  -- Sign-normalize row 0 to all positive, then normalize rows 1..4 so each has at least 3 positive entries
  let t0 : Fin 5 → ℝ := fun j => if 0 < Q 0 j then 1 else -1
  have ht0_sq : ∀ j, t0 j ^ 2 = 1 := fun j => by by_cases h : 0 < Q 0 j <;> simp [t0, h]
  let Q1 : Matrix (Fin 5) (Fin 5) ℝ := fun i j => t0 j * Q i j
  let s0 : Fin 5 → ℝ := fun i =>
    if (Finset.univ.filter (fun j => 0 < Q1 i j)).card ≥ 3 then 1 else -1
  have hs0_sq : ∀ i, s0 i ^ 2 = 1 := fun i => by
    by_cases h : (Finset.univ.filter (fun j => 0 < Q1 i j)).card ≥ 3 <;> simp [s0, h]
  let Q2 : Matrix (Fin 5) (Fin 5) ℝ := fun i j => s0 i * Q1 i j
  have hQ2_nz : ∀ i j, Q2 i j ≠ 0 := by
    intro i j; simp only [Q2, Q1]
    have hsne : s0 i ≠ 0 := by intro h; have := hs0_sq i; rw [h] at this; norm_num at this
    have htne : t0 j ≠ 0 := by intro h; have := ht0_sq j; rw [h] at this; norm_num at this
    exact mul_ne_zero hsne (mul_ne_zero htne (hnz i j))
  have hQ2_abs : ∀ i j, |Q2 i j| = |Q i j| := by
    intro i j; simp only [Q2, Q1, abs_mul]
    have hs1 : |s0 i| = 1 := by have := hs0_sq i; have h0 := abs_nonneg (s0 i); rw [← sq_abs] at this; nlinarith
    have ht1 : |t0 j| = 1 := by have := ht0_sq j; have h0 := abs_nonneg (t0 j); rw [← sq_abs] at this; nlinarith
    rw [hs1, ht1, one_mul, one_mul]
  have hQ2_M : ∀ i j, |Q2 i j| ≤ M := fun i j => by rw [hQ2_abs]; exact hM i j
  have hQ2_rdot : ∀ i k : Fin 5, ∑ j : Fin 5, Q2 i j * Q2 k j = if i = k then 1 else 0 := by
    intro i k
    have h1 : ∑ j : Fin 5, Q2 i j * Q2 k j = s0 i * s0 k * ∑ j : Fin 5, Q i j * Q k j := by
      rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun j _ => ?_
      simp only [Q2, Q1]
      calc s0 i * (t0 j * Q i j) * (s0 k * (t0 j * Q k j))
          = s0 i * s0 k * (Q i j * Q k j) * t0 j ^ 2 := by ring
        _ = s0 i * s0 k * (Q i j * Q k j) := by rw [ht0_sq j, mul_one]
    rw [h1, o5_row_dot Q hQr i k]
    by_cases h : i = k
    · subst h; simp only [↓reduceIte, mul_one]; have := hs0_sq i; linarith [show s0 i * s0 i = s0 i ^ 2 by ring]
    · simp [h]
  have hQ2_cdot : ∀ j l : Fin 5, ∑ i : Fin 5, Q2 i j * Q2 i l = if j = l then 1 else 0 := by
    intro j l
    have h1 : ∑ i : Fin 5, Q2 i j * Q2 i l = t0 j * t0 l * ∑ i : Fin 5, Q i j * Q i l := by
      rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun i _ => ?_
      simp only [Q2, Q1]
      calc s0 i * (t0 j * Q i j) * (s0 i * (t0 l * Q i l))
          = t0 j * t0 l * (Q i j * Q i l) * s0 i ^ 2 := by ring
        _ = t0 j * t0 l * (Q i j * Q i l) := by rw [hs0_sq i, mul_one]
    rw [h1, o5_col_dot Q hQc j l]
    by_cases h : j = l
    · subst h; simp only [↓reduceIte, mul_one]; have := ht0_sq j; linarith [show t0 j * t0 j = t0 j ^ 2 by ring]
    · simp [h]
  -- Sign boolean matrix `f i j := decide (0 < Q2 i j)`
  classical
  let f : Fin 5 → Fin 5 → Bool := fun i j => decide (0 < Q2 i j)
  have hf_true : ∀ i j, f i j = true ↔ 0 < Q2 i j := fun i j => by simp [f]
  have hf_false : ∀ i j, f i j = false ↔ Q2 i j < 0 := by
    intro i j; simp only [f, decide_eq_false_iff_not, not_lt]
    exact ⟨fun h => lt_of_le_of_ne h (hQ2_nz i j), le_of_lt⟩
  -- Key no-(4,1)/no-(5,0) lemma: for any two distinct rows, `#agree ∈ {2, 3}`!
  have hno_split : ∀ i k : Fin 5, i ≠ k →
      (Finset.univ.filter (fun j => f i j = f k j)).card = 2 ∨
      (Finset.univ.filter (fun j => f i j = f k j)).card = 3 := by
    intro i k hik
    let P := Finset.univ.filter (fun j : Fin 5 => f i j = f k j)
    let N := Finset.univ.filter (fun j : Fin 5 => f i j ≠ f k j)
    have hdisj : Disjoint P N := Finset.disjoint_filter.mpr fun _ _ h1 h2 => h2 h1
    have hcov : P ∪ N = Finset.univ := Finset.filter_union_filter_not_eq _ _
    have hP_pos : ∀ j ∈ P, 0 < Q2 i j * Q2 k j := by
      intro j hj
      have h := (Finset.mem_filter.mp hj).2
      cases hfi : f i j
      · have hfk : f k j = false := hfi ▸ h.symm
        exact mul_pos_of_neg_of_neg ((hf_false i j).mp hfi) ((hf_false k j).mp hfk)
      · have hfk : f k j = true := hfi ▸ h.symm
        exact mul_pos ((hf_true i j).mp hfi) ((hf_true k j).mp hfk)
    have hN_neg : ∀ j ∈ N, Q2 i j * Q2 k j < 0 := by
      intro j hj
      have h := (Finset.mem_filter.mp hj).2
      cases hfi : f i j <;> cases hfk : f k j
      · exact (h (by rw [hfi, hfk])).elim
      · exact mul_neg_of_neg_of_pos ((hf_false i j).mp hfi) ((hf_true k j).mp hfk)
      · exact mul_neg_of_pos_of_neg ((hf_true i j).mp hfi) ((hf_false k j).mp hfk)
      · exact (h (by rw [hfi, hfk])).elim
    have hsum_eq : ∑ j ∈ P, |Q2 i j| * |Q2 k j| = ∑ j ∈ N, |Q2 i j| * |Q2 k j| := by
      have horth := hQ2_rdot i k; simp only [hik, ↓reduceIte] at horth
      have hsp : ∑ j ∈ P, Q2 i j * Q2 k j + ∑ j ∈ N, Q2 i j * Q2 k j = 0 := by
        rw [← Finset.sum_union hdisj, hcov]; exact horth
      have hP' : ∑ j ∈ P, Q2 i j * Q2 k j = ∑ j ∈ P, |Q2 i j| * |Q2 k j| :=
        Finset.sum_congr rfl fun j hj => by rw [← abs_mul, abs_of_pos (hP_pos j hj)]
      have hN' : ∑ j ∈ N, Q2 i j * Q2 k j = - ∑ j ∈ N, |Q2 i j| * |Q2 k j| := by
        rw [← Finset.sum_neg_distrib]
        exact Finset.sum_congr rfl fun j hj => by rw [← abs_mul, abs_of_neg (hN_neg j hj), neg_neg]
      linarith
    -- Show neither side can have `card ≤ 1` (since `4`-element side has `∑ |u||v| ≥ 2 - 6 M^2 > M^2`)
    have hside_ge2 : ∀ (S T : Finset (Fin 5)), Disjoint S T → S ∪ T = Finset.univ →
        ∑ j ∈ S, |Q2 i j| * |Q2 k j| = ∑ j ∈ T, |Q2 i j| * |Q2 k j| → 2 ≤ S.card := by
      intro S T hdj hcv heq
      by_contra hlt; push Not at hlt
      have hSle : S.card ≤ 1 := by omega
      have hTcard : T.card = 5 - S.card := by
        have := Finset.card_union_of_disjoint hdj; rw [hcv, Finset.card_univ, Fintype.card_fin] at this; omega
      have hS_xy : ∑ j ∈ S, |Q2 i j| * |Q2 k j| ≤ (S.card : ℝ) * M ^ 2 := by
        calc ∑ j ∈ S, |Q2 i j| * |Q2 k j| ≤ ∑ _j ∈ S, M ^ 2 := by
              refine Finset.sum_le_sum fun j _ => ?_
              have := mul_le_mul (hQ2_M i j) (hQ2_M k j) (abs_nonneg _) (le_of_lt hMpos)
              linarith [show M ^ 2 = M * M by ring]
          _ = (S.card : ℝ) * M ^ 2 := by rw [Finset.sum_const, nsmul_eq_mul]
      have hS_xsq : ∑ j ∈ S, Q2 i j ^ 2 ≤ (S.card : ℝ) * M ^ 2 := by
        calc ∑ j ∈ S, Q2 i j ^ 2 ≤ ∑ _j ∈ S, M ^ 2 := by
              refine Finset.sum_le_sum fun j _ => ?_
              have := odd_sq_le_sq (abs_nonneg _) (hQ2_M i j); rwa [sq_abs] at this
          _ = (S.card : ℝ) * M ^ 2 := by rw [Finset.sum_const, nsmul_eq_mul]
      have hS_ysq : ∑ j ∈ S, Q2 k j ^ 2 ≤ (S.card : ℝ) * M ^ 2 := by
        calc ∑ j ∈ S, Q2 k j ^ 2 ≤ ∑ _j ∈ S, M ^ 2 := by
              refine Finset.sum_le_sum fun j _ => ?_
              have := odd_sq_le_sq (abs_nonneg _) (hQ2_M k j); rwa [sq_abs] at this
          _ = (S.card : ℝ) * M ^ 2 := by rw [Finset.sum_const, nsmul_eq_mul]
      have hni : ∑ j : Fin 5, Q2 i j ^ 2 = 1 := by
        have h := hQ2_rdot i i; simp only [↓reduceIte] at h; simpa [sq] using h
      have hnk : ∑ j : Fin 5, Q2 k j ^ 2 = 1 := by
        have h := hQ2_rdot k k; simp only [↓reduceIte] at h; simpa [sq] using h
      have hT_xsq : 1 - (S.card : ℝ) * M ^ 2 ≤ ∑ j ∈ T, Q2 i j ^ 2 := by
        have : ∑ j ∈ S, Q2 i j ^ 2 + ∑ j ∈ T, Q2 i j ^ 2 = 1 := by rw [← Finset.sum_union hdj, hcv]; exact hni
        linarith
      have hT_ysq : 1 - (S.card : ℝ) * M ^ 2 ≤ ∑ j ∈ T, Q2 k j ^ 2 := by
        have : ∑ j ∈ S, Q2 k j ^ 2 + ∑ j ∈ T, Q2 k j ^ 2 = 1 := by rw [← Finset.sum_union hdj, hcv]; exact hnk
        linarith
      have hMx : ∑ j ∈ T, Q2 i j ^ 2 ≤ M * ∑ j ∈ T, |Q2 i j| := by
        rw [Finset.mul_sum]; refine Finset.sum_le_sum fun j _ => ?_
        have := mul_le_mul_of_nonneg_right (hQ2_M i j) (abs_nonneg (Q2 i j))
        rw [← sq, sq_abs] at this; linarith
      have hMy : ∑ j ∈ T, Q2 k j ^ 2 ≤ M * ∑ j ∈ T, |Q2 k j| := by
        rw [Finset.mul_sum]; refine Finset.sum_le_sum fun j _ => ?_
        have := mul_le_mul_of_nonneg_right (hQ2_M k j) (abs_nonneg (Q2 k j))
        rw [← sq, sq_abs] at this; linarith
      have hcross : 0 ≤ ∑ j ∈ T, (M - |Q2 i j|) * (M - |Q2 k j|) :=
        Finset.sum_nonneg fun j _ => mul_nonneg (sub_nonneg.mpr (hQ2_M i j)) (sub_nonneg.mpr (hQ2_M k j))
      have hcexp : ∑ j ∈ T, (M - |Q2 i j|) * (M - |Q2 k j|) =
          (T.card : ℝ) * M ^ 2 - M * (∑ j ∈ T, |Q2 i j|) - M * (∑ j ∈ T, |Q2 k j|) +
          ∑ j ∈ T, |Q2 i j| * |Q2 k j| := by
        have hpt : ∀ j ∈ T, (M - |Q2 i j|) * (M - |Q2 k j|) =
            M ^ 2 - M * |Q2 i j| - M * |Q2 k j| + |Q2 i j| * |Q2 k j| := fun j _ => by ring
        rw [Finset.sum_congr rfl hpt, Finset.sum_add_distrib, Finset.sum_sub_distrib,
            Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul, ← Finset.mul_sum, ← Finset.mul_sum]
      have hMsq : M ^ 2 ≤ 1 / 4 := by nlinarith
      have hS_real : (S.card : ℝ) ≤ 1 := by exact_mod_cast hSle
      have hT_real : (T.card : ℝ) = 5 - (S.card : ℝ) := by
        have : S.card + T.card = 5 := by omega
        have : (S.card : ℝ) + (T.card : ℝ) = 5 := by exact_mod_cast this
        linarith
      -- `2 - (2*S + T) M^2 ≤ ∑_T |u||v| = ∑_S |u||v| ≤ S M^2`, so `2 ≤ (3*S + T) M^2 = (5 + 2*S) M^2 ≤ 7 M^2 ≤ 7/4 < 2`!
      nlinarith
    have hP2 := hside_ge2 P N hdisj hcov hsum_eq
    have hN2 := hside_ge2 N P hdisj.symm (by rw [Finset.union_comm]; exact hcov) hsum_eq.symm
    have hPN : P.card + N.card = 5 := by
      have := Finset.card_union_of_disjoint hdisj; rw [hcov, Finset.card_univ, Fintype.card_fin] at this; exact this.symm
    change P.card = 2 ∨ P.card = 3
    omega
  -- Verify row 0 is all `true` and rows `1..4` have exactly 2 `false` entries
  have hf0 : ∀ j : Fin 5, f 0 j = true := by
    intro j
    have hQ1_0 : ∀ k, 0 < Q1 0 k := by
      intro k; simp only [Q1, t0]
      by_cases h : 0 < Q 0 k
      · simp [h]
      · have hneg : Q 0 k < 0 := lt_of_le_of_ne (not_lt.mp h) (hnz 0 k)
        simp [h]; linarith
    have hs0_0 : s0 0 = 1 := by
      have hcard : (Finset.univ.filter (fun k => 0 < Q1 0 k)).card = 5 := by
        rw [Finset.filter_true_of_mem (fun k _ => hQ1_0 k), Finset.card_univ, Fintype.card_fin]
      simp [s0, hcard]
    rw [hf_true]; simp only [Q2, hs0_0, one_mul]; exact hQ1_0 j
  have hcnt : ∀ i : Fin 5, i ≠ 0 → (Finset.univ.filter (fun j => f i j = false)).card = 2 := by
    intro i hi
    have hpos_ge3 : 3 ≤ (Finset.univ.filter (fun j => f i j = true)).card := by
      by_cases hc : (Finset.univ.filter (fun j => 0 < Q1 i j)).card ≥ 3
      · have hs : s0 i = 1 := by simp [s0, hc]
        have heq : Finset.univ.filter (fun j => f i j = true) = Finset.univ.filter (fun j => 0 < Q1 i j) := by
          ext j; simp [hf_true, Q2, hs]
        rw [heq]; exact hc
      · have hs : s0 i = -1 := by simp [s0, hc]
        have hcomp : Finset.univ.filter (fun j => f i j = true) =
            Finset.univ.filter (fun j => ¬ (0 < Q1 i j)) := by
          ext j
          simp only [Finset.mem_filter, Finset.mem_univ, true_and, hf_true, Q2, hs, neg_one_mul]
          have hq1nz : Q1 i j ≠ 0 := by
            simp only [Q1]
            have htne : t0 j ≠ 0 := by intro h; have := ht0_sq j; rw [h] at this; norm_num at this
            exact mul_ne_zero htne (hnz i j)
          constructor
          · intro h; linarith
          · intro h; have hle : Q1 i j ≤ 0 := not_lt.mp h
            have hlt : Q1 i j < 0 := lt_of_le_of_ne hle hq1nz; linarith
        have htot := finset_filter_card_add_not (Finset.univ : Finset (Fin 5)) (fun j => 0 < Q1 i j)
        rw [Finset.card_univ, Fintype.card_fin] at htot
        rw [hcomp]; omega
    have hag := hno_split 0 i (Ne.symm hi)
    have hag_eq : Finset.univ.filter (fun j => f 0 j = f i j) = Finset.univ.filter (fun j => f i j = true) := by
      ext j; simp only [Finset.mem_filter, Finset.mem_univ, true_and, hf0 j, eq_comm]
    rw [hag_eq] at hag
    have htot := finset_filter_card_add_not (Finset.univ : Finset (Fin 5)) (fun j => f i j = true)
    have hfls : Finset.univ.filter (fun j => ¬ f i j = true) = Finset.univ.filter (fun j => f i j = false) := by
      ext j; simp
    rw [hfls, Finset.card_univ, Fintype.card_fin] at htot
    omega
  -- Apply star theorem! Flip column `c` so EVERY column `j` has a unique negative entry at row `i_j`!
  obtain ⟨c, g, hg_inj, hg_surj, hc_neg, hstar, hg0⟩ := star_of_four_pairs_fin5 f hf0 hcnt hno_split
  let tc : Fin 5 → ℝ := fun j => if j = c then -1 else 1
  have htc_sq : ∀ j, tc j ^ 2 = 1 := fun j => by by_cases h : j = c <;> simp [tc, h]
  let R : Matrix (Fin 5) (Fin 5) ℝ := fun i j => tc j * Q2 i j
  have hR_abs : ∀ i j, |R i j| = |Q2 i j| := by
    intro i j; simp only [R, abs_mul]
    have h1 : |tc j| = 1 := by by_cases h : j = c <;> simp [tc, h]
    rw [h1, one_mul]
  have hR_M : ∀ i j, |R i j| ≤ M := fun i j => by rw [hR_abs]; exact hQ2_M i j
  have hR_nz : ∀ i j, R i j ≠ 0 := by
    intro i j; simp only [R]
    have htne : tc j ≠ 0 := by by_cases h : j = c <;> simp [tc, h]
    exact mul_ne_zero htne (hQ2_nz i j)
  have hR_rdot : ∀ i k : Fin 5, ∑ j : Fin 5, R i j * R k j = if i = k then 1 else 0 := by
    intro i k
    have h1 : ∑ j : Fin 5, R i j * R k j = ∑ j : Fin 5, Q2 i j * Q2 k j := by
      refine Finset.sum_congr rfl fun j _ => ?_
      simp only [R]
      calc tc j * Q2 i j * (tc j * Q2 k j) = (tc j ^ 2) * (Q2 i j * Q2 k j) := by ring
        _ = Q2 i j * Q2 k j := by rw [htc_sq j, one_mul]
    rw [h1, hQ2_rdot]
  have hR_cnorm : ∀ j : Fin 5, ∑ i : Fin 5, R i j ^ 2 = 1 := by
    intro j
    have h1 : ∑ i : Fin 5, R i j ^ 2 = tc j ^ 2 * ∑ i : Fin 5, Q2 i j ^ 2 := by
      rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun i _ => by simp only [R]; ring
    rw [h1, htc_sq j, one_mul]
    have h := hQ2_cdot j j; simp only [↓reduceIte] at h; simpa [sq] using h
  -- Exact sign property of `R`: `R i j < 0 ↔ j = g i`, `R i j > 0 ↔ j ≠ g i`!
  have hR_neg_iff : ∀ i j : Fin 5, R i j < 0 ↔ j = g i := by
    intro i j
    by_cases hi0 : i = 0
    · subst hi0
      rw [hg0]
      have hpos : 0 < Q2 0 j := (hf_true 0 j).mp (hf0 j)
      by_cases hjc : j = c
      · rw [hjc]; simp only [R, tc, ↓reduceIte, neg_one_mul, iff_true]
        have hposc : 0 < Q2 0 c := (hf_true 0 c).mp (hf0 c)
        linarith
      · simp only [R, tc, hjc, ↓reduceIte, one_mul, iff_false, not_lt]; linarith
    · by_cases hjc : j = c
      · rw [hjc]
        have hqneg : Q2 i c < 0 := (hf_false i c).mp (hc_neg i hi0)
        have hne : c ≠ g i := by
          intro hcg
          exact hi0 (hg_inj (by rw [hg0, hcg])).symm
        simp only [R, tc, ↓reduceIte, neg_one_mul, hne, iff_false, not_lt]
        linarith
      · simp only [R, tc, hjc, ↓reduceIte, one_mul]
        rw [← hf_false i j, hstar i j hi0]
        simp [hjc]
  -- Now evaluate `v j := ∑ i, R i j`: orthogonality gives `∑ j, v j ^ 2 = 5`!
  let v : Fin 5 → ℝ := fun j => ∑ i : Fin 5, R i j
  have hv_sq_sum : ∑ j : Fin 5, v j ^ 2 = 5 := by
    have h1 : ∑ j : Fin 5, v j ^ 2 = ∑ i : Fin 5, ∑ k : Fin 5, ∑ j : Fin 5, R i j * R k j := by
      calc ∑ j : Fin 5, v j ^ 2
          = ∑ j : Fin 5, (∑ i : Fin 5, R i j) * (∑ k : Fin 5, R k j) :=
            Finset.sum_congr rfl fun j _ => by simp only [v, sq]
        _ = ∑ j : Fin 5, ∑ i : Fin 5, ∑ k : Fin 5, R i j * R k j := by
            refine Finset.sum_congr rfl fun j _ => ?_
            rw [Finset.sum_mul]; refine Finset.sum_congr rfl fun i _ => Finset.mul_sum ..
        _ = ∑ i : Fin 5, ∑ j : Fin 5, ∑ k : Fin 5, R i j * R k j := Finset.sum_comm
        _ = ∑ i : Fin 5, ∑ k : Fin 5, ∑ j : Fin 5, R i j * R k j :=
            Finset.sum_congr rfl fun i _ => Finset.sum_comm
    rw [h1]
    simp_rw [hR_rdot, Finset.sum_ite_eq]
    simp
  -- Lower bound each `v j`!
  have hv_ge1 : ∀ j : Fin 5, 1 ≤ v j ∧ (M < 1 / 2 → 1 < v j) := by
    intro j
    obtain ⟨i_j, hi_j⟩ := hg_surj j
    have hneg_ij : R i_j j < 0 := (hR_neg_iff i_j j).mpr hi_j.symm
    have hpos_oth : ∀ i : Fin 5, i ≠ i_j → 0 < R i j := by
      intro i hi
      have hnotneg : ¬ (R i j < 0) := by
        rw [hR_neg_iff i j]; intro h
        exact hi (hg_inj (by rw [hi_j, ← h]))
      exact lt_of_le_of_ne (not_lt.mp hnotneg) (Ne.symm (hR_nz i j))
    have hv_split : v j = (∑ i ∈ Finset.univ.erase i_j, |R i j|) - |R i_j j| := by
      have hsp := Finset.add_sum_erase Finset.univ (fun i => R i j) (Finset.mem_univ i_j)
      have hsum_abs : ∑ i ∈ Finset.univ.erase i_j, R i j = ∑ i ∈ Finset.univ.erase i_j, |R i j| :=
        Finset.sum_congr rfl fun i hi => (abs_of_pos (hpos_oth i (Finset.mem_erase.mp hi).1)).symm
      rw [abs_of_neg hneg_ij, ← hsum_abs]; simp only [v]; linarith
    have hsum_sq_oth : ∑ i ∈ Finset.univ.erase i_j, R i j ^ 2 = 1 - R i_j j ^ 2 := by
      have hsp := Finset.add_sum_erase Finset.univ (fun i => R i j ^ 2) (Finset.mem_univ i_j)
      linarith [hR_cnorm j]
    have hM_sum : ∑ i ∈ Finset.univ.erase i_j, R i j ^ 2 ≤ M * ∑ i ∈ Finset.univ.erase i_j, |R i j| := by
      rw [Finset.mul_sum]; refine Finset.sum_le_sum fun i _ => ?_
      have := mul_le_mul_of_nonneg_right (hR_M i j) (abs_nonneg (R i j))
      rw [← sq, sq_abs] at this; linarith
    have hMv : 1 - 2 * M ^ 2 ≤ M * v j := by
      have h1 : R i_j j ^ 2 ≤ M ^ 2 := by
        have := odd_sq_le_sq (abs_nonneg _) (hR_M i_j j); rwa [sq_abs] at this
      have h2 : M * |R i_j j| ≤ M ^ 2 := by
        have := mul_le_mul_of_nonneg_left (hR_M i_j j) (le_of_lt hMpos); linarith [show M ^ 2 = M * M by ring]
      rw [hv_split, mul_sub]; linarith
    constructor
    · have h12M : M ≤ 1 - 2 * M ^ 2 := by nlinarith
      by_contra hlt; push Not at hlt
      have := mul_lt_mul_of_pos_left hlt hMpos; linarith
    · intro hMlt
      have h12M : M < 1 - 2 * M ^ 2 := by nlinarith
      by_contra hle; push Not at hle
      have := mul_le_mul_of_nonneg_left hle (le_of_lt hMpos); linarith
  -- Split `M < 1/2` vs `M = 1/2`!
  rcases lt_or_eq_of_le hMle with hMlt | rfl
  · have hstrict : 5 < ∑ j : Fin 5, v j ^ 2 := by
      have hpt : ∀ j : Fin 5, (1 : ℝ) < v j ^ 2 := fun j => by
        have h := (hv_ge1 j).2 hMlt; nlinarith
      calc (5 : ℝ) = ∑ _j : Fin 5, (1 : ℝ) := by norm_num
        _ < ∑ j : Fin 5, v j ^ 2 := Finset.sum_lt_sum_of_nonempty Finset.univ_nonempty (fun j _ => hpt j)
    linarith
  · -- At `M = 1/2`: `∑ v j ^ 2 = 5` and `v j ≥ 1` force `v 0 = 1`, which forces ALL 5 entries of col 0 to have `|R i 0| = 1/2`, so `∑ R i 0 ^ 2 = 5/4 ≠ 1`!
    have hv_sq_ge : ∀ j : Fin 5, 1 ≤ v j ^ 2 := fun j => by have := (hv_ge1 j).1; nlinarith
    have hv0_sq : v 0 ^ 2 = 1 := by
      have hzero : ∑ j : Fin 5, (v j ^ 2 - 1) = 0 := by
        rw [Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul, Finset.card_univ, Fintype.card_fin]
        norm_num; linarith
      have h0 := (Finset.sum_eq_zero_iff_of_nonneg fun j _ => sub_nonneg.mpr (hv_sq_ge j)).mp
        hzero 0 (Finset.mem_univ 0)
      linarith
    have hv0 : v 0 = 1 := by have := (hv_ge1 0).1; nlinarith
    obtain ⟨i0, hi0⟩ := hg_surj 0
    have hneg_i0 : R i0 0 < 0 := (hR_neg_iff i0 0).mpr hi0.symm
    have hpos_oth : ∀ i : Fin 5, i ≠ i0 → 0 < R i 0 := by
      intro i hi
      have hnotneg : ¬ (R i 0 < 0) := by
        rw [hR_neg_iff i 0]; intro h
        exact hi (hg_inj (by rw [hi0, ← h]))
      exact lt_of_le_of_ne (not_lt.mp hnotneg) (Ne.symm (hR_nz i 0))
    have hv_split : v 0 = (∑ i ∈ Finset.univ.erase i0, |R i 0|) - |R i0 0| := by
      have hsp := Finset.add_sum_erase Finset.univ (fun i => R i 0) (Finset.mem_univ i0)
      have hsum_abs : ∑ i ∈ Finset.univ.erase i0, R i 0 = ∑ i ∈ Finset.univ.erase i0, |R i 0| :=
        Finset.sum_congr rfl fun i hi => (abs_of_pos (hpos_oth i (Finset.mem_erase.mp hi).1)).symm
      rw [abs_of_neg hneg_i0, ← hsum_abs]; simp only [v]; linarith
    have hsum_sq_oth : ∑ i ∈ Finset.univ.erase i0, R i 0 ^ 2 = 1 - R i0 0 ^ 2 := by
      have hsp := Finset.add_sum_erase Finset.univ (fun i => R i 0 ^ 2) (Finset.mem_univ i0)
      linarith [hR_cnorm 0]
    have hgap_sum : ∑ i ∈ Finset.univ.erase i0, |R i 0| * (1 / 2 - |R i 0|) =
        (1 / 2) * (∑ i ∈ Finset.univ.erase i0, |R i 0|) - (1 - R i0 0 ^ 2) := by
      have hpt : ∀ i ∈ Finset.univ.erase i0,
          |R i 0| * (1 / 2 - |R i 0|) = (1 / 2) * |R i 0| - R i 0 ^ 2 := fun i _ => by
        rw [← sq_abs (R i 0)]; ring
      rw [Finset.sum_congr rfl hpt, Finset.sum_sub_distrib, ← Finset.mul_sum, hsum_sq_oth]
    have hgap_nonneg : ∀ i ∈ Finset.univ.erase i0, 0 ≤ |R i 0| * (1 / 2 - |R i 0|) :=
      fun i _ => mul_nonneg (abs_nonneg _) (sub_nonneg.mpr (hR_M i 0))
    have hgap_le0 : ∑ i ∈ Finset.univ.erase i0, |R i 0| * (1 / 2 - |R i 0|) ≤ 0 := by
      rw [hgap_sum]
      have h1 : |R i0 0| ≤ 1 / 2 := hR_M i0 0
      have h2 : R i0 0 ^ 2 ≤ 1 / 4 := by
        have := odd_sq_le_sq (abs_nonneg _) h1; rw [sq_abs] at this; linarith
      linarith
    have hgap_zero : ∑ i ∈ Finset.univ.erase i0, |R i 0| * (1 / 2 - |R i 0|) = 0 :=
      le_antisymm hgap_le0 (Finset.sum_nonneg hgap_nonneg)
    have hall_half : ∀ i ∈ Finset.univ.erase i0, |R i 0| = 1 / 2 := by
      intro i hi
      have hterm := (Finset.sum_eq_zero_iff_of_nonneg hgap_nonneg).mp hgap_zero i hi
      have hpos : 0 < |R i 0| := abs_pos.mpr (hR_nz i 0)
      rcases mul_eq_zero.mp hterm with h | h
      · linarith
      · linarith
    have hsum4 : ∑ i ∈ Finset.univ.erase i0, R i 0 ^ 2 = 1 := by
      have hpt : ∀ i ∈ Finset.univ.erase i0, R i 0 ^ 2 = 1 / 4 := fun i hi => by
        rw [← sq_abs, hall_half i hi]; norm_num
      rw [Finset.sum_congr rfl hpt, Finset.sum_const, nsmul_eq_mul,
          Finset.card_erase_of_mem (Finset.mem_univ _), Finset.card_univ, Fintype.card_fin]
      norm_num
    have h0_sq : R i0 0 ^ 2 = 0 := by linarith
    have h0_eq : R i0 0 = 0 := sq_eq_zero_iff.mp h0_sq
    exact hR_nz i0 0 h0_eq

/-- Full-`O(5)` strict lower bound: every `Q ∈ O(5)` (`Q * Qᵀ = 1 ∧ Qᵀ * Q = 1`) has
    coherence strictly greater than `1/2` (`(1 / 2 : ℝ) < M`). -/
theorem minimax_flat_orth_O5_strict_half (Q : Matrix (Fin 5) (Fin 5) ℝ) (M : ℝ)
    (hQr : Q * Qᵀ = 1)
    (hQc : Qᵀ * Q = 1)
    (hM : ∀ i j : Fin 5, |Q i j| ≤ M) :
    (1 / 2 : ℝ) < M := by
  by_contra hle
  push Not at hle
  by_cases hzero : ∃ i0 j0 : Fin 5, Q i0 j0 = 0
  · obtain ⟨i0, j0, h0⟩ := hzero
    exact o5_no_zero_at_half Q hQr hQc (fun i j => le_trans (hM i j) hle) i0 j0 h0
  · push Not at hzero
    exact o5_no_nonzero_le_half Q M hQr hQc hM hle hzero

/-! ### Part 3: Exact Rational `Q5_circ` (`6/11`) Upper-Bound Certificate -/

/-- Exact rational `O(5)` upper bound witness: `Q5_circ` is orthogonal and has coherence `6/11`. -/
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
