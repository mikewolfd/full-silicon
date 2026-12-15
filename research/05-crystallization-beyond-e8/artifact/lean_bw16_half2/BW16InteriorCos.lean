import BW16InteriorCosIntervals
import Mathlib.Analysis.Calculus.Taylor
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds
import Mathlib.Tactic

namespace BW16Half2

private theorem cos_remainder {x : ℝ} (hx : 0 ≠ x) (n : ℕ) :
    ∃ y : ℝ, Real.cos x - ∑ i ∈ Finset.range (n+1),
        (i.factorial : ℝ)⁻¹ * x^i * iteratedDeriv i Real.cos 0 =
        iteratedDeriv (n+1) Real.cos y * x^(n+1) / (n+1).factorial := by
  obtain ⟨y, _, h⟩ := taylor_mean_remainder_lagrange_iteratedDeriv (n := n) hx
    (Real.contDiff_cos.contDiffOn)
  have hd (m : ℕ) : iteratedDerivWithin m Real.cos (Set.uIcc 0 x) 0 =
      iteratedDeriv m Real.cos 0 :=
    iteratedDerivWithin_eq_iteratedDeriv (uniqueDiffOn_uIcc hx) Real.contDiff_cos.contDiffAt
      Set.left_mem_uIcc
  exact ⟨y, by simpa only [taylor_within_apply, sub_zero, smul_eq_mul, hd] using h⟩

-- Taylor polynomials for the even expansion.

private theorem taylor4 (x : ℝ) : (1:ℝ)/2*x^2 + (-1:ℝ)/24*x^4 ≤ 1 - Real.cos x := by
  by_cases hx : 0 = x
  · subst x; norm_num
  obtain ⟨y, h⟩ := cos_remainder hx 3
  norm_num [Finset.sum_range_succ, Nat.factorial] at h
  have hp := mul_nonneg (sub_nonneg.mpr (Real.cos_le_one y)) (show 0 ≤ x^4 by positivity)
  ring_nf at hp h ⊢
  linarith only [h, hp]

private theorem taylor6 (x : ℝ) : 1 - Real.cos x ≤ (1:ℝ)/2*x^2 + (-1:ℝ)/24*x^4 + (1:ℝ)/720*x^6 := by
  by_cases hx : 0 = x
  · subst x; norm_num
  obtain ⟨y, h⟩ := cos_remainder hx 5
  norm_num [Finset.sum_range_succ, Nat.factorial] at h
  have hp := mul_nonneg (sub_nonneg.mpr (Real.cos_le_one y)) (show 0 ≤ x^6 by positivity)
  ring_nf at hp h ⊢
  linarith only [h, hp]

private theorem taylor16 (x : ℝ) : (1:ℝ)/2*x^2 + (-1:ℝ)/24*x^4 + (1:ℝ)/720*x^6 + (-1:ℝ)/40320*x^8 + (1:ℝ)/3628800*x^10 + (-1:ℝ)/479001600*x^12 + (1:ℝ)/87178291200*x^14 + (-1:ℝ)/20922789888000*x^16 ≤ 1 - Real.cos x := by
  by_cases hx : 0 = x
  · subst x; norm_num
  obtain ⟨y, h⟩ := cos_remainder hx 15
  norm_num [Finset.sum_range_succ, Nat.factorial] at h
  have hp := mul_nonneg (sub_nonneg.mpr (Real.cos_le_one y)) (show 0 ≤ x^16 by positivity)
  ring_nf at hp h ⊢
  linarith only [h, hp]

private theorem taylor18 (x : ℝ) : 1 - Real.cos x ≤ (1:ℝ)/2*x^2 + (-1:ℝ)/24*x^4 + (1:ℝ)/720*x^6 + (-1:ℝ)/40320*x^8 + (1:ℝ)/3628800*x^10 + (-1:ℝ)/479001600*x^12 + (1:ℝ)/87178291200*x^14 + (-1:ℝ)/20922789888000*x^16 + (1:ℝ)/6402373705728000*x^18 := by
  by_cases hx : 0 = x
  · subst x; norm_num
  obtain ⟨y, h⟩ := cos_remainder hx 17
  norm_num [Finset.sum_range_succ, Nat.factorial] at h
  have hp := mul_nonneg (sub_nonneg.mpr (Real.cos_le_one y)) (show 0 ≤ x^18 by positivity)
  ring_nf at hp h ⊢
  linarith only [h, hp]


theorem interior_taylor_lower (x : ℝ) :
    1/2*x^2 - 1/24*x^4 ≤ 1 - Real.cos x := by linarith only [taylor4 x]

theorem interior_taylor_upper (x : ℝ) :
    1 - Real.cos x ≤ 1/2*x^2 - 1/24*x^4 + 1/720*x^6 := by linarith only [taylor6 x]

private def gap8_lower : List ℚ :=
  [154853/1250000, -715397/30000000, 1/720, -1/40320, 1/3628800, -1/479001600, 1/87178291200, -1/20922789888000]

private theorem gap8_lower_checked : CosIntervals.check gap8_lower 0 32 12 = true := by
  decide +kernel

theorem interior_ann8_lower (x : ℝ) :
    470147/1250000*x^2 - 178201/10000000*x^4 ≤ 1 - Real.cos x := by
  have hz : 0 ≤ x^2 := sq_nonneg x
  by_cases h : x^2 ≤ 32
  · have hb := CosIntervals.sound gap8_lower 0 32 12 (x^2)
      (by simpa using hz) (by simpa using h) gap8_lower_checked
    norm_num [gap8_lower, CosIntervals.eval] at hb
    have hg := mul_nonneg hz hb
    linarith only [taylor16 x, hg]
  · have ht : 0 ≤ (178201/10000000 : ℝ)*x^2 - 470147/1250000 := by linarith
    have hh := mul_nonneg hz ht
    linarith only [hh, Real.cos_le_one x]

private def gap8_upper : List ℚ :=
  [101/100000, 150257/30000000, -29209/45000000, 1/40320, -1/3628800, 1/479001600, -1/87178291200, 1/20922789888000, -1/6402373705728000]

private theorem gap8_upper_checked : CosIntervals.check gap8_upper 0 49 12 = true := by
  decide +kernel

theorem interior_ann8_upper (x : ℝ) :
    1 - Real.cos x ≤ 50101/100000*x^2 - 366581/10000000*x^4 + 3699/5000000*x^6 := by
  have hz : 0 ≤ x^2 := sq_nonneg x
  by_cases h : x^2 ≤ 49
  · have hb := CosIntervals.sound gap8_upper 0 49 12 (x^2)
      (by simpa using hz) (by simpa using h) gap8_upper_checked
    norm_num [gap8_upper, CosIntervals.eval] at hb
    have hg := mul_nonneg hz hb
    linarith only [taylor18 x, hg]
  · have ht : 0 ≤ x^2 - 49 := by linarith
    have hh : 0 ≤ (215701221/10000000:ℝ) + 5593239/2500000*(x^2-49) + 28837/400000*(x^2-49)^2 + 3699/5000000*(x^2-49)^3 := by positivity
    linarith only [hh, Real.neg_one_le_cos x]

private def gap12_lower : List ℚ :=
  [2257799/10000000, -463639/15000000, 1/720, -1/40320, 1/3628800, -1/479001600, 1/87178291200, -1/20922789888000]

private theorem gap12_lower_checked : CosIntervals.check gap12_lower 0 32 12 = true := by
  decide +kernel

theorem interior_ann12_lower (x : ℝ) :
    2742201/10000000*x^2 - 53787/5000000*x^4 ≤ 1 - Real.cos x := by
  have hz : 0 ≤ x^2 := sq_nonneg x
  by_cases h : x^2 ≤ 32
  · have hb := CosIntervals.sound gap12_lower 0 32 12 (x^2)
      (by simpa using hz) (by simpa using h) gap12_lower_checked
    norm_num [gap12_lower, CosIntervals.eval] at hb
    have hg := mul_nonneg hz hb
    linarith only [taylor16 x, hg]
  · have ht : 0 ≤ (53787/5000000 : ℝ)*x^2 - 2742201/10000000 := by linarith
    have hh := mul_nonneg hz ht
    linarith only [hh, Real.cos_le_one x]

private def gap12_upper : List ℚ :=
  [101/100000, 17729/1875000, -38497/45000000, 1/40320, -1/3628800, 1/479001600, -1/87178291200, 1/20922789888000, -1/6402373705728000]

private theorem gap12_upper_checked : CosIntervals.check gap12_upper 0 49 12 = true := by
  decide +kernel

theorem interior_ann12_upper (x : ℝ) :
    1 - Real.cos x ≤ 50101/100000*x^2 - 5033/156250*x^4 + 2667/5000000*x^6 := by
  have hz : 0 ≤ x^2 := sq_nonneg x
  by_cases h : x^2 ≤ 49
  · have hb := CosIntervals.sound gap12_upper 0 49 12 (x^2)
      (by simpa using hz) (by simpa using h) gap12_upper_checked
    norm_num [gap12_upper, CosIntervals.eval] at hb
    have hg := mul_nonneg hz hb
    linarith only [taylor18 x, hg]
  · have ht : 0 ≤ x^2 - 49 := by linarith
    have hh : 0 ≤ (39821877/5000000:ℝ) + 5931963/5000000*(x^2-49) + 230993/5000000*(x^2-49)^2 + 2667/5000000*(x^2-49)^3 := by positivity
    linarith only [hh, Real.neg_one_le_cos x]

end BW16Half2
