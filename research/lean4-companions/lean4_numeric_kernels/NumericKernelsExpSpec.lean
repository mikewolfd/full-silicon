/-
  NumericKernelsExpSpec.lean
  ===================
  Frozen Mathlib `ExpLeaf` challenge specifications for Wave-3 Core-1 (`W3-Core-1`):
    - `U8.2(1)`: Masked-softmax `lse` `expm1(ε_l)` tail-mass upper bound & two-sided error bound.
    - `U8.2(3c)`: Finite additive/replacement `-M` mask attention-mass leakage lower bound
      vs. exact `-∞` (`0` mass) immunity.

  Matches `NumericKernelsExpProofs.lean` declaration-for-declaration up to `:=`.
-/

import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Data.Fintype.BigOperators

open scoped BigOperators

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
        (Real.exp ε_l - 1) * max (Real.exp (ℓ - m_max)) 1) := by sorry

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
    ((0 : ℝ) / (0 + ∑ i : Fin N_vis, Real.exp (z_vis i)) = 0) := by sorry
