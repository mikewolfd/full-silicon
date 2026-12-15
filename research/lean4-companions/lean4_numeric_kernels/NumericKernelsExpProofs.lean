/-
  NumericKernelsExpProofs.lean
  =====================
  Machine-checked Mathlib `ExpLeaf` proofs for the 2 transcendental theorems in
  `NumericKernelsExpSpec.lean` (`U8.2(1)` `lse` `expm1` upper bound and `U8.2(3c)` finite
  `-M` mask leakage vs. exact `-∞` zero-mass immunity).

  Zero `sorry`, zero `admit`, zero `native_decide`, zero custom axioms.
-/

import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Data.Fintype.BigOperators

open scoped BigOperators

private lemma ratio_mono_of_bounds {a0 a b0 b : ℝ}
    (ha0 : 0 < a0) (hb : 0 < b) (ha : a0 ≤ a) (hb' : b ≤ b0) :
    a0 / (a0 + b0) ≤ a / (a + b) := by
  have ha_pos : 0 < a := lt_of_lt_of_le ha0 ha
  have hb0_pos : 0 < b0 := lt_of_lt_of_le hb hb'
  have hd1 : 0 < a0 + b0 := add_pos ha0 hb0_pos
  have hd2 : 0 < a + b := add_pos ha_pos hb
  rw [div_le_div_iff₀ hd1 hd2]
  have hcross : a0 * b ≤ a * b0 := by
    nlinarith
  linarith

theorem thm_u8_2_lse_expm1_upper_bound (ℓ ℓ_hat m_max ε_l : ℝ) (hε : 0 ≤ ε_l) :
    (Real.exp (ℓ - m_max) - Real.exp (ℓ_hat - m_max) =
      (Real.exp (ℓ - ℓ_hat) - 1) * Real.exp (ℓ_hat - m_max)) ∧
    (ℓ - ℓ_hat ≤ ε_l →
      Real.exp (ℓ - m_max) ≤ (1 + (Real.exp ε_l - 1)) * Real.exp (ℓ_hat - m_max) ∧
      Real.exp (ℓ - m_max) - Real.exp (ℓ_hat - m_max) ≤
        (Real.exp ε_l - 1) * max (Real.exp (ℓ_hat - m_max)) 1) ∧
    (|ℓ - ℓ_hat| ≤ ε_l →
      |Real.exp (ℓ - m_max) - Real.exp (ℓ_hat - m_max)| ≤
        (Real.exp ε_l - 1) * Real.exp (ℓ - m_max) ∧
      |Real.exp (ℓ - m_max) - Real.exp (ℓ_hat - m_max)| ≤
        (Real.exp ε_l - 1) * max (Real.exp (ℓ - m_max)) 1) := by
  have hZt_pos : 0 < Real.exp (ℓ - m_max) := Real.exp_pos _
  have hZh_pos : 0 < Real.exp (ℓ_hat - m_max) := Real.exp_pos _
  have hexpm1_nn : 0 ≤ Real.exp ε_l - 1 := by
    have : (1 : ℝ) ≤ Real.exp ε_l := Real.one_le_exp hε
    linarith
  have hid : Real.exp (ℓ - m_max) - Real.exp (ℓ_hat - m_max) =
      (Real.exp (ℓ - ℓ_hat) - 1) * Real.exp (ℓ_hat - m_max) := by
    have hsum : (ℓ - ℓ_hat) + (ℓ_hat - m_max) = ℓ - m_max := by ring
    rw [sub_mul, one_mul, ← Real.exp_add, hsum]
  refine ⟨hid, ?_, ?_⟩
  · intro hle
    have hexp_le : Real.exp (ℓ - ℓ_hat) ≤ Real.exp ε_l := Real.exp_le_exp.mpr hle
    have h1 : Real.exp (ℓ - m_max) - Real.exp (ℓ_hat - m_max) ≤
        (Real.exp ε_l - 1) * Real.exp (ℓ_hat - m_max) := by
      rw [hid]
      exact mul_le_mul_of_nonneg_right (by linarith) (le_of_lt hZh_pos)
    refine ⟨by linarith, ?_⟩
    have hmax : Real.exp (ℓ_hat - m_max) ≤ max (Real.exp (ℓ_hat - m_max)) 1 := le_max_left _ _
    have h2 : (Real.exp ε_l - 1) * Real.exp (ℓ_hat - m_max) ≤
        (Real.exp ε_l - 1) * max (Real.exp (ℓ_hat - m_max)) 1 :=
      mul_le_mul_of_nonneg_left hmax hexpm1_nn
    linarith
  · intro habs
    have hbound1 : |Real.exp (ℓ - m_max) - Real.exp (ℓ_hat - m_max)| ≤
        (Real.exp ε_l - 1) * Real.exp (ℓ - m_max) := by
      rw [abs_le] at habs
      by_cases hcmp : ℓ ≤ ℓ_hat
      · have hle_exp : Real.exp (ℓ - m_max) ≤ Real.exp (ℓ_hat - m_max) :=
          Real.exp_le_exp.mpr (by linarith)
        rw [abs_of_nonpos (by linarith)]
        have hid2 : Real.exp (ℓ_hat - m_max) - Real.exp (ℓ - m_max) =
            (Real.exp (ℓ_hat - ℓ) - 1) * Real.exp (ℓ - m_max) := by
          have hsum : (ℓ_hat - ℓ) + (ℓ - m_max) = ℓ_hat - m_max := by ring
          rw [sub_mul, one_mul, ← Real.exp_add, hsum]
        have hstep : Real.exp (ℓ_hat - ℓ) ≤ Real.exp ε_l :=
          Real.exp_le_exp.mpr (by linarith)
        have hneg : -(Real.exp (ℓ - m_max) - Real.exp (ℓ_hat - m_max)) =
            Real.exp (ℓ_hat - m_max) - Real.exp (ℓ - m_max) := by ring
        rw [hneg, hid2]
        exact mul_le_mul_of_nonneg_right (by linarith) (le_of_lt hZt_pos)
      · have hgt : ℓ_hat < ℓ := not_le.mp hcmp
        have hge_exp : Real.exp (ℓ_hat - m_max) ≤ Real.exp (ℓ - m_max) :=
          Real.exp_le_exp.mpr (by linarith)
        rw [abs_of_nonneg (by linarith)]
        have hid3 : Real.exp (ℓ - m_max) - Real.exp (ℓ_hat - m_max) =
            (1 - Real.exp (-(ℓ - ℓ_hat))) * Real.exp (ℓ - m_max) := by
          have hsum : -(ℓ - ℓ_hat) + (ℓ - m_max) = ℓ_hat - m_max := by ring
          rw [sub_mul, one_mul, ← Real.exp_add, hsum]
        have hge_neg : Real.exp (-ε_l) ≤ Real.exp (-(ℓ - ℓ_hat)) :=
          Real.exp_le_exp.mpr (by linarith)
        -- `1 - exp(-ε_l) ≤ exp(ε_l) - 1`, since `(exp(ε_l) - 1)^2 ≥ 0`
        have hsym : 1 - Real.exp (-ε_l) ≤ Real.exp ε_l - 1 := by
          have hepos : 0 < Real.exp ε_l := Real.exp_pos ε_l
          have hinv : Real.exp (-ε_l) * Real.exp ε_l = 1 := by
            rw [← Real.exp_add, neg_add_cancel, Real.exp_zero]
          have hsq : 0 ≤ (Real.exp ε_l - 1) ^ 2 := sq_nonneg _
          have hmul : (1 - Real.exp (-ε_l)) * Real.exp ε_l ≤ (Real.exp ε_l - 1) * Real.exp ε_l := by
            nlinarith
          exact le_of_mul_le_mul_right hmul hepos
        rw [hid3]
        exact mul_le_mul_of_nonneg_right (by linarith) (le_of_lt hZt_pos)
    refine ⟨hbound1, ?_⟩
    have hmax : Real.exp (ℓ - m_max) ≤ max (Real.exp (ℓ - m_max)) 1 := le_max_left _ _
    have h2 : (Real.exp ε_l - 1) * Real.exp (ℓ - m_max) ≤
        (Real.exp ε_l - 1) * max (Real.exp (ℓ - m_max)) 1 :=
      mul_le_mul_of_nonneg_left hmax hexpm1_nn
    linarith

theorem thm_u8_2_finite_mask_leakage_vs_neg_inf {N_mask N_vis : ℕ}
    (hNm : 0 < N_mask) (hNv : 0 < N_vis)
    (z_vis : Fin N_vis → ℝ) (z_max M : ℝ)
    (hvis : ∀ i : Fin N_vis, z_vis i ≤ z_max) :
    (0 < (N_mask : ℝ) * Real.exp (-M)) ∧
    (0 < ∑ i : Fin N_vis, Real.exp (z_vis i)) ∧
    (((N_mask : ℝ) * Real.exp (-M)) /
        ((N_mask : ℝ) * Real.exp (-M) + (N_vis : ℝ) * Real.exp z_max) ≤
      ((N_mask : ℝ) * Real.exp (-M)) /
        ((N_mask : ℝ) * Real.exp (-M) + ∑ i : Fin N_vis, Real.exp (z_vis i))) ∧
    (∀ (z_m : Fin N_mask → ℝ) (z_min_m : ℝ),
      (∀ j : Fin N_mask, z_min_m ≤ z_m j) →
      ((N_mask : ℝ) * Real.exp (z_min_m - M)) /
          ((N_mask : ℝ) * Real.exp (z_min_m - M) + (N_vis : ℝ) * Real.exp z_max) ≤
        (∑ j : Fin N_mask, Real.exp (z_m j - M)) /
          ((∑ j : Fin N_mask, Real.exp (z_m j - M)) + ∑ i : Fin N_vis, Real.exp (z_vis i))) ∧
    (z_max ≤ -M →
      (N_mask : ℝ) / ((N_mask : ℝ) + (N_vis : ℝ)) ≤
        ((N_mask : ℝ) * Real.exp (-M)) /
          ((N_mask : ℝ) * Real.exp (-M) + ∑ i : Fin N_vis, Real.exp (z_vis i))) ∧
    ((0 : ℝ) / (0 + ∑ i : Fin N_vis, Real.exp (z_vis i)) = 0) := by
  have hNmR : (0 : ℝ) < (N_mask : ℝ) := Nat.cast_pos.mpr hNm
  have hNvR : (0 : ℝ) < (N_vis : ℝ) := Nat.cast_pos.mpr hNv
  have hZm_pos : 0 < (N_mask : ℝ) * Real.exp (-M) := mul_pos hNmR (Real.exp_pos _)
  have hZv_pos : 0 < ∑ i : Fin N_vis, Real.exp (z_vis i) := by
    have hne : (Finset.univ : Finset (Fin N_vis)).Nonempty :=
      ⟨⟨0, hNv⟩, Finset.mem_univ _⟩
    exact Finset.sum_pos (fun i _ => Real.exp_pos (z_vis i)) hne
  have hZv_le : ∑ i : Fin N_vis, Real.exp (z_vis i) ≤ (N_vis : ℝ) * Real.exp z_max := by
    calc ∑ i : Fin N_vis, Real.exp (z_vis i)
        ≤ ∑ _i : Fin N_vis, Real.exp z_max :=
          Finset.sum_le_sum (fun i _ => Real.exp_le_exp.mpr (hvis i))
      _ = (N_vis : ℝ) * Real.exp z_max := by
          simp [Finset.sum_const, nsmul_eq_mul]
  have hrep : ((N_mask : ℝ) * Real.exp (-M)) /
        ((N_mask : ℝ) * Real.exp (-M) + (N_vis : ℝ) * Real.exp z_max) ≤
      ((N_mask : ℝ) * Real.exp (-M)) /
        ((N_mask : ℝ) * Real.exp (-M) + ∑ i : Fin N_vis, Real.exp (z_vis i)) :=
    ratio_mono_of_bounds hZm_pos hZv_pos (le_refl _) hZv_le
  refine ⟨hZm_pos, hZv_pos, hrep, ?_, ?_, ?_⟩
  · intro z_m z_min_m hm
    have ha0 : 0 < (N_mask : ℝ) * Real.exp (z_min_m - M) := mul_pos hNmR (Real.exp_pos _)
    have ha : (N_mask : ℝ) * Real.exp (z_min_m - M) ≤ ∑ j : Fin N_mask, Real.exp (z_m j - M) := by
      calc (N_mask : ℝ) * Real.exp (z_min_m - M)
          = ∑ _j : Fin N_mask, Real.exp (z_min_m - M) := by
            simp [Finset.sum_const, nsmul_eq_mul]
        _ ≤ ∑ j : Fin N_mask, Real.exp (z_m j - M) :=
            Finset.sum_le_sum (fun j _ => Real.exp_le_exp.mpr (by linarith [hm j]))
    exact ratio_mono_of_bounds ha0 hZv_pos ha hZv_le
  · intro hdom
    have hexp_le : Real.exp z_max ≤ Real.exp (-M) := Real.exp_le_exp.mpr hdom
    have hZv_le2 : ∑ i : Fin N_vis, Real.exp (z_vis i) ≤ (N_vis : ℝ) * Real.exp (-M) := by
      have : (N_vis : ℝ) * Real.exp z_max ≤ (N_vis : ℝ) * Real.exp (-M) :=
        mul_le_mul_of_nonneg_left hexp_le (le_of_lt hNvR)
      linarith
    have hmid : ((N_mask : ℝ) * Real.exp (-M)) /
        ((N_mask : ℝ) * Real.exp (-M) + (N_vis : ℝ) * Real.exp (-M)) =
        (N_mask : ℝ) / ((N_mask : ℝ) + (N_vis : ℝ)) := by
      have hene : Real.exp (-M) ≠ 0 := ne_of_gt (Real.exp_pos _)
      have hfac : (N_mask : ℝ) * Real.exp (-M) + (N_vis : ℝ) * Real.exp (-M) =
          ((N_mask : ℝ) + (N_vis : ℝ)) * Real.exp (-M) := by ring
      rw [hfac, mul_div_mul_right _ _ hene]
    rw [← hmid]
    exact ratio_mono_of_bounds hZm_pos hZv_pos (le_refl _) hZv_le2
  · simp
