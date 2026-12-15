module

public import Wave3AnalyticDefs
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds
import Mathlib.Analysis.Calculus.Deriv.Pow

@[expose] public section

/-!
# Wave3AnalyticProofs — Complete Proofs for Wave 3 Analytic Theorems (`fs-f0eq`)

Zero `sorry`, zero `admit`, zero `native_decide`, zero custom axioms.
-/

namespace Wave3Analytic

open scoped BigOperators

/-! =========================================================================
    GROUP 2 (`W3-11A`): Minimax 4-Dir Cauchy–Crofton `CC4_bool_xor` & Speckle
    ========================================================================= -/

private lemma sqrt2_bounds : (14142135 / 10000000 : ℝ) < Real.sqrt 2 ∧
    Real.sqrt 2 < (14142136 / 10000000 : ℝ) := by
  constructor
  · rw [Real.lt_sqrt (by norm_num)]; norm_num
  · rw [Real.sqrt_lt' (by norm_num)]; norm_num

private lemma sin_pi_div_eight_eq :
    Real.sin (Real.pi / 8) = Real.sqrt (2 - Real.sqrt 2) / 2 := by
  have hpos : 0 ≤ Real.sin (Real.pi / 8) :=
    Real.sin_nonneg_of_nonneg_of_le_pi (by positivity) (by linarith [Real.pi_pos])
  have hsq : Real.sin (Real.pi / 8) ^ 2 = (2 - Real.sqrt 2) / 4 := by
    have h1 := Real.sin_sq_add_cos_sq (Real.pi / 8)
    rw [Real.cos_pi_div_eight] at h1
    have hnn : 0 ≤ 2 + Real.sqrt 2 := by positivity
    have h2 : (Real.sqrt (2 + Real.sqrt 2) / 2) ^ 2 = (2 + Real.sqrt 2) / 4 := by
      rw [div_pow, Real.sq_sqrt hnn]; norm_num
    linarith
  have hsub : 0 ≤ 2 - Real.sqrt 2 := by linarith [sqrt2_bounds.2]
  have hrhs : (Real.sqrt (2 - Real.sqrt 2) / 2) ^ 2 = (2 - Real.sqrt 2) / 4 := by
    rw [div_pow, Real.sq_sqrt hsub]; norm_num
  nlinarith [Real.sqrt_nonneg (2 - Real.sqrt 2)]

private lemma cc4GMax_mul_cos_pi_div_eight :
    cc4GMax * Real.cos (Real.pi / 8) = cc4GMin := by
  rw [cc4GMax, cc4GMin, Real.cos_pi_div_eight]
  have h1 : 0 ≤ 2 + Real.sqrt 2 := by positivity
  have h2 : (4 + 2 * Real.sqrt 2 : ℝ) = 2 * (2 + Real.sqrt 2) := by ring
  rw [h2, Real.sqrt_mul (by norm_num : (0 : ℝ) ≤ 2)]
  calc
    Real.sqrt 2 * Real.sqrt (2 + Real.sqrt 2) * (Real.sqrt (2 + Real.sqrt 2) / 2)
        = Real.sqrt 2 * (Real.sqrt (2 + Real.sqrt 2) ^ 2) / 2 := by ring
    _ = Real.sqrt 2 * (2 + Real.sqrt 2) / 2 := by rw [Real.sq_sqrt h1]
    _ = Real.sqrt 2 + (Real.sqrt 2) ^ 2 / 2 := by ring
    _ = Real.sqrt 2 + 2 / 2 := by rw [Real.sq_sqrt (by norm_num)]
    _ = 1 + Real.sqrt 2 := by ring

private lemma cc4GMax_mul_sin_pi_div_eight :
    cc4GMax * Real.sin (Real.pi / 8) = 1 := by
  rw [cc4GMax, sin_pi_div_eight_eq]
  have h1 : 0 ≤ 2 + Real.sqrt 2 := by positivity
  have h2 : 0 ≤ 2 - Real.sqrt 2 := by linarith [sqrt2_bounds.2]
  have h3 : (4 + 2 * Real.sqrt 2 : ℝ) = 2 * (2 + Real.sqrt 2) := by ring
  rw [h3, Real.sqrt_mul (by norm_num : (0 : ℝ) ≤ 2)]
  calc
    Real.sqrt 2 * Real.sqrt (2 + Real.sqrt 2) * (Real.sqrt (2 - Real.sqrt 2) / 2)
        = Real.sqrt 2 * (Real.sqrt (2 + Real.sqrt 2) * Real.sqrt (2 - Real.sqrt 2)) / 2 := by ring
    _ = Real.sqrt 2 * Real.sqrt ((2 + Real.sqrt 2) * (2 - Real.sqrt 2)) / 2 := by
          rw [← Real.sqrt_mul h1]
    _ = Real.sqrt 2 * Real.sqrt (4 - (Real.sqrt 2) ^ 2) / 2 := by
          rw [show (2 + Real.sqrt 2) * (2 - Real.sqrt 2) = 4 - (Real.sqrt 2) ^ 2 by ring]
    _ = Real.sqrt 2 * Real.sqrt 2 / 2 := by
          rw [Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2)]; norm_num
    _ = (Real.sqrt 2) ^ 2 / 2 := by ring
    _ = 1 := by rw [Real.sq_sqrt (by norm_num)]; norm_num

private lemma cc4GMin_eq_trig :
    cc4GMin = 2 * Real.sqrt 2 * (Real.cos (Real.pi / 8)) ^ 2 := by
  rw [cc4GMin, Real.cos_pi_div_eight, div_pow, Real.sq_sqrt (by positivity : (0 : ℝ) ≤ 2 + Real.sqrt 2)]
  have hsq : (Real.sqrt 2) ^ 2 = 2 := Real.sq_sqrt (by norm_num)
  nlinarith

private lemma cc4GMax_eq_trig :
    cc4GMax = 2 * Real.sqrt 2 * Real.cos (Real.pi / 8) := by
  rw [cc4GMax, Real.cos_pi_div_eight]
  have h : (4 + 2 * Real.sqrt 2 : ℝ) = 2 * (2 + Real.sqrt 2) := by ring
  rw [h, Real.sqrt_mul (by norm_num : (0 : ℝ) ≤ 2)]
  ring

private lemma cos_pi_div_eight_pos : 0 < Real.cos (Real.pi / 8) := by
  rw [Real.cos_pi_div_eight]
  positivity

private lemma cc4GMin_pos : 0 < cc4GMin := by
  rw [cc4GMin]; positivity

private lemma cc4GMax_pos : 0 < cc4GMax := by
  rw [cc4GMax]; positivity

private lemma cc4Density_periodic (θ : ℝ) :
    cc4Density (θ + Real.pi / 4) = cc4Density θ := by
  unfold cc4Density
  have h1 : θ + Real.pi / 4 = (θ - Real.pi / 4) + Real.pi / 2 := by ring
  have h2 : θ + Real.pi / 4 - Real.pi / 4 = θ := by ring
  rw [h2, h1, Real.cos_add_pi_div_two, Real.sin_add_pi_div_two, abs_neg]
  ring

private lemma cc4Density_even (θ : ℝ) :
    cc4Density (-θ) = cc4Density θ := by
  unfold cc4Density
  have h1 : -θ - Real.pi / 4 = -(θ + Real.pi / 4) := by ring
  have h2 : θ + Real.pi / 4 = (θ - Real.pi / 4) + Real.pi / 2 := by ring
  rw [Real.cos_neg, Real.sin_neg, abs_neg, h1, Real.cos_neg, Real.sin_neg, abs_neg, h2,
    Real.cos_add_pi_div_two, Real.sin_add_pi_div_two, abs_neg]
  ring

private lemma cc4Density_add_int_mul_pi_div_four (k : ℤ) (θ : ℝ) :
    cc4Density (θ + (k : ℝ) * (Real.pi / 4)) = cc4Density θ := by
  induction k using Int.induction_on with
  | zero => simp
  | succ n ih =>
    have h : θ + (((n : ℤ) + 1 : ℤ) : ℝ) * (Real.pi / 4) =
        (θ + ((n : ℤ) : ℝ) * (Real.pi / 4)) + Real.pi / 4 := by push_cast; ring
    rw [h, cc4Density_periodic, ih]
  | pred n ih =>
    have h : θ + ((-(n : ℤ) - 1 : ℤ) : ℝ) * (Real.pi / 4) + Real.pi / 4 =
        θ + ((-(n : ℤ) : ℤ) : ℝ) * (Real.pi / 4) := by push_cast; ring
    rw [← cc4Density_periodic, h, ih]

private lemma cc4Density_on_Icc (φ : ℝ) (h0 : 0 ≤ φ) (h4 : φ ≤ Real.pi / 4) :
    cc4Density φ = cc4GMax * Real.cos (φ - Real.pi / 8) := by
  unfold cc4Density
  have hcos : 0 ≤ Real.cos φ :=
    Real.cos_nonneg_of_mem_Icc ⟨by linarith [Real.pi_pos], by linarith [Real.pi_pos]⟩
  have hsin : 0 ≤ Real.sin φ :=
    Real.sin_nonneg_of_nonneg_of_le_pi h0 (by linarith [Real.pi_pos])
  have hcos4 : 0 ≤ Real.cos (φ - Real.pi / 4) :=
    Real.cos_nonneg_of_mem_Icc ⟨by linarith [Real.pi_pos], by linarith [Real.pi_pos]⟩
  have hsin4 : Real.sin (φ - Real.pi / 4) ≤ 0 := by
    have : 0 ≤ Real.sin (Real.pi / 4 - φ) :=
      Real.sin_nonneg_of_nonneg_of_le_pi (by linarith) (by linarith [Real.pi_pos])
    have hneg : Real.sin (φ - Real.pi / 4) = -Real.sin (Real.pi / 4 - φ) := by
      rw [← Real.sin_neg]; congr 1; ring
    linarith
  rw [abs_of_nonneg hcos, abs_of_nonneg hsin, abs_of_nonneg hcos4, abs_of_nonpos hsin4]
  rw [Real.cos_sub, Real.sin_sub, Real.cos_pi_div_four, Real.sin_pi_div_four]
  have hsum : Real.cos φ + Real.sin φ +
      (Real.cos φ * (Real.sqrt 2 / 2) + Real.sin φ * (Real.sqrt 2 / 2)) +
      -(Real.sin φ * (Real.sqrt 2 / 2) - Real.cos φ * (Real.sqrt 2 / 2))
      = cc4GMin * Real.cos φ + 1 * Real.sin φ := by
    rw [cc4GMin]; ring
  rw [hsum, ← cc4GMax_mul_cos_pi_div_eight, ← cc4GMax_mul_sin_pi_div_eight, Real.cos_sub]
  ring

theorem thm_W3_11A_1_cc4_density_global_extrema :
    (∀ θ : ℝ, cc4Density (-θ) = cc4Density θ ∧ cc4Density (θ + Real.pi / 4) = cc4Density θ) ∧
    cc4GMin = 2 * Real.sqrt 2 * (Real.cos (Real.pi / 8)) ^ 2 ∧
    cc4GMax = 2 * Real.sqrt 2 * Real.cos (Real.pi / 8) ∧
    cc4GMax = cc4GMin / Real.cos (Real.pi / 8) ∧
    (∀ θ : ℝ, cc4GMin ≤ cc4Density θ ∧ cc4Density θ ≤ cc4GMax) ∧
    cc4Density 0 = cc4GMin ∧
    cc4Density (Real.pi / 4) = cc4GMin ∧
    cc4Density (Real.pi / 8) = cc4GMax := by
  have hdiv : cc4GMax = cc4GMin / Real.cos (Real.pi / 8) := by
    rw [eq_div_iff (ne_of_gt cos_pi_div_eight_pos), cc4GMax_mul_cos_pi_div_eight]
  refine ⟨fun θ => ⟨cc4Density_even θ, cc4Density_periodic θ⟩,
    cc4GMin_eq_trig, cc4GMax_eq_trig, hdiv, ?_, ?_, ?_, ?_⟩
  · intro θ
    have hpi4 : (0 : ℝ) < Real.pi / 4 := by positivity
    let k : ℤ := ⌊θ / (Real.pi / 4)⌋
    let φ : ℝ := θ - (k : ℝ) * (Real.pi / 4)
    have hφ0 : 0 ≤ φ := by
      have hk := Int.floor_le (θ / (Real.pi / 4))
      have hmul : (k : ℝ) * (Real.pi / 4) ≤ θ := by
        have := mul_le_mul_of_nonneg_right hk (le_of_lt hpi4)
        rwa [div_mul_cancel₀ _ (ne_of_gt hpi4)] at this
      show 0 ≤ θ - (k : ℝ) * (Real.pi / 4)
      linarith
    have hφ4 : φ ≤ Real.pi / 4 := by
      have hk := Int.lt_floor_add_one (θ / (Real.pi / 4))
      have hmul : θ < ((k : ℝ) + 1) * (Real.pi / 4) := by
        have := mul_lt_mul_of_pos_right hk hpi4
        rwa [div_mul_cancel₀ _ (ne_of_gt hpi4)] at this
      show θ - (k : ℝ) * (Real.pi / 4) ≤ Real.pi / 4
      linarith
    have heq : cc4Density θ = cc4Density φ := by
      have hθ : θ = φ + (k : ℝ) * (Real.pi / 4) := by ring
      rw [hθ, cc4Density_add_int_mul_pi_div_four]
    rw [heq, cc4Density_on_Icc φ hφ0 hφ4]
    constructor
    · rw [← cc4GMax_mul_cos_pi_div_eight]
      apply mul_le_mul_of_nonneg_left _ (le_of_lt cc4GMax_pos)
      have habs : |φ - Real.pi / 8| ≤ Real.pi / 8 := abs_le.mpr ⟨by linarith, by linarith⟩
      rw [← Real.cos_abs (φ - Real.pi / 8)]
      exact Real.cos_le_cos_of_nonneg_of_le_pi (abs_nonneg _) (by linarith [Real.pi_pos]) habs
    · calc cc4GMax * Real.cos (φ - Real.pi / 8)
          ≤ cc4GMax * 1 := mul_le_mul_of_nonneg_left (Real.cos_le_one _) (le_of_lt cc4GMax_pos)
        _ = cc4GMax := mul_one _
  · rw [cc4Density_on_Icc 0 (le_refl _) (by positivity), zero_sub, Real.cos_neg,
      cc4GMax_mul_cos_pi_div_eight]
  · rw [cc4Density_on_Icc (Real.pi / 4) (by positivity) (le_refl _)]
    have h : Real.pi / 4 - Real.pi / 8 = Real.pi / 8 := by ring
    rw [h, cc4GMax_mul_cos_pi_div_eight]
  · rw [cc4Density_on_Icc (Real.pi / 8) (by positivity) (by linarith [Real.pi_pos]),
      sub_self, Real.cos_zero, mul_one]

private lemma cc4MinimaxErr_eq_ratio :
    cc4MinimaxErr = (cc4GMax - cc4GMin) / (cc4GMax + cc4GMin) := by
  have h := cc4GMax_mul_cos_pi_div_eight
  have hgmax : 0 < cc4GMax := cc4GMax_pos
  have hc8 : 0 < Real.cos (Real.pi / 8) := cos_pi_div_eight_pos
  have hsum_pos : 0 < cc4GMax + cc4GMin := by linarith [cc4GMin_pos]
  rw [cc4MinimaxErr, div_eq_div_iff (by linarith) (ne_of_gt hsum_pos)]
  nlinarith

theorem thm_W3_11A_2_cc4_minimax_perim_and_stroke_constants :
    cc4CDeltaStar = (1 / cc4GMin + 1 / cc4GMax) / 2 ∧
    (∀ θ : ℝ, |cc4CPerimStar * cc4Density θ - 1| ≤ cc4MinimaxErr) ∧
    (∀ c : ℝ, c ≠ cc4CPerimStar → ∃ θ : ℝ, cc4MinimaxErr < |c * cc4Density θ - 1|) ∧
    (∀ θ : ℝ, |1 / (cc4CDeltaStar * cc4Density θ) - 1| ≤ cc4MinimaxErr) ∧
    (∀ c : ℝ, 0 < c → c ≠ cc4CDeltaStar →
      ∃ θ : ℝ, cc4MinimaxErr < |1 / (c * cc4Density θ) - 1|) := by
  have h_ext := thm_W3_11A_1_cc4_density_global_extrema
  have hgmin : 0 < cc4GMin := cc4GMin_pos
  have hgmax : 0 < cc4GMax := cc4GMax_pos
  have hc8 : 0 < Real.cos (Real.pi / 8) := cos_pi_div_eight_pos
  have hdelta_eq : cc4CDeltaStar = (1 / cc4GMin + 1 / cc4GMax) / 2 := by
    rw [cc4CDeltaStar, cc4GMin_eq_trig, cc4GMax_eq_trig]
    have hs2 : Real.sqrt 2 ≠ 0 := ne_of_gt (by positivity)
    have hc8ne : Real.cos (Real.pi / 8) ≠ 0 := ne_of_gt hc8
    field_simp; ring
  have hperim_lo : cc4CPerimStar * cc4GMin - 1 = -cc4MinimaxErr := by
    rw [cc4MinimaxErr_eq_ratio, cc4CPerimStar]
    have hs : cc4GMin + cc4GMax ≠ 0 := ne_of_gt (by linarith)
    have hs' : cc4GMax + cc4GMin ≠ 0 := ne_of_gt (by linarith)
    field_simp; ring
  have hperim_hi : cc4CPerimStar * cc4GMax - 1 = cc4MinimaxErr := by
    rw [cc4MinimaxErr_eq_ratio, cc4CPerimStar]
    have hs : cc4GMin + cc4GMax ≠ 0 := ne_of_gt (by linarith)
    have hs' : cc4GMax + cc4GMin ≠ 0 := ne_of_gt (by linarith)
    field_simp; ring
  have hcp_pos : 0 < cc4CPerimStar := by rw [cc4CPerimStar]; positivity
  have hcd_pos : 0 < cc4CDeltaStar := by rw [hdelta_eq]; positivity
  have hdelta_lo : 1 / (cc4CDeltaStar * cc4GMax) - 1 = -cc4MinimaxErr := by
    rw [hdelta_eq, cc4MinimaxErr_eq_ratio]
    have h1 : cc4GMin ≠ 0 := ne_of_gt hgmin
    have h2 : cc4GMax ≠ 0 := ne_of_gt hgmax
    have h3 : cc4GMax + cc4GMin ≠ 0 := ne_of_gt (by linarith)
    field_simp; ring
  have hdelta_hi : 1 / (cc4CDeltaStar * cc4GMin) - 1 = cc4MinimaxErr := by
    rw [hdelta_eq, cc4MinimaxErr_eq_ratio]
    have h1 : cc4GMin ≠ 0 := ne_of_gt hgmin
    have h2 : cc4GMax ≠ 0 := ne_of_gt hgmax
    have h3 : cc4GMax + cc4GMin ≠ 0 := ne_of_gt (by linarith)
    field_simp; ring
  refine ⟨hdelta_eq, ?_, ?_, ?_, ?_⟩
  · intro θ
    obtain ⟨hlo, hhi⟩ := h_ext.2.2.2.2.1 θ
    rw [abs_le]
    constructor <;> nlinarith
  · intro c hc
    rcases lt_or_gt_of_ne hc with hlt | hgt
    · refine ⟨0, ?_⟩
      rw [h_ext.2.2.2.2.2.1]
      have : c * cc4GMin - 1 < -cc4MinimaxErr := by nlinarith
      exact lt_of_lt_of_le (by linarith) (neg_le_abs _)
    · refine ⟨Real.pi / 8, ?_⟩
      rw [h_ext.2.2.2.2.2.2.2]
      have : cc4MinimaxErr < c * cc4GMax - 1 := by nlinarith
      exact lt_of_lt_of_le this (le_abs_self _)
  · intro θ
    obtain ⟨hlo, hhi⟩ := h_ext.2.2.2.2.1 θ
    have hden_pos : 0 < cc4CDeltaStar * cc4Density θ := mul_pos hcd_pos (by linarith)
    have h1 : 1 / (cc4CDeltaStar * cc4GMax) ≤ 1 / (cc4CDeltaStar * cc4Density θ) :=
      one_div_le_one_div_of_le hden_pos (mul_le_mul_of_nonneg_left hhi (le_of_lt hcd_pos))
    have h2 : 1 / (cc4CDeltaStar * cc4Density θ) ≤ 1 / (cc4CDeltaStar * cc4GMin) :=
      one_div_le_one_div_of_le (mul_pos hcd_pos hgmin)
        (mul_le_mul_of_nonneg_left hlo (le_of_lt hcd_pos))
    rw [abs_le]
    constructor <;> linarith
  · intro c hc_pos hc_ne
    rcases lt_or_gt_of_ne hc_ne with hlt | hgt
    · refine ⟨0, ?_⟩
      rw [h_ext.2.2.2.2.2.1]
      have : 1 / (cc4CDeltaStar * cc4GMin) < 1 / (c * cc4GMin) :=
        one_div_lt_one_div_of_lt (mul_pos hc_pos hgmin) (by nlinarith)
      exact lt_of_lt_of_le (by linarith) (le_abs_self _)
    · refine ⟨Real.pi / 8, ?_⟩
      rw [h_ext.2.2.2.2.2.2.2]
      have : 1 / (c * cc4GMax) < 1 / (cc4CDeltaStar * cc4GMax) :=
        one_div_lt_one_div_of_lt (mul_pos hcd_pos hgmax) (by nlinarith)
      exact lt_of_lt_of_le (by linarith) (neg_le_abs _)

theorem thm_W3_11A_3_cc4_numeric_brackets_and_p4_separation :
    ((397824 / 1000000 : ℝ) < cc4CPerimStar ∧ cc4CPerimStar < (397826 / 1000000 : ℝ)) ∧
    ((398448 / 1000000 : ℝ) < cc4CDeltaStar ∧ cc4CDeltaStar < (398449 / 1000000 : ℝ)) ∧
    (Real.pi / 8 < cc4CPerimStar ∧ cc4CPerimStar < cc4CDeltaStar) ∧
    cc4MinimaxErr < (4 / 100 : ℝ) ∧
    (∀ c : ℝ, ∃ θ : ℝ, 3 - 2 * Real.sqrt 2 ≤ |c * p4Density θ - 1|) ∧
    4 * cc4MinimaxErr < 3 - 2 * Real.sqrt 2 ∧
    (273 / 1000 : ℝ) < 1 / ((Real.pi / 4) * p4Density 0) - 1 := by
  obtain ⟨hs2_lo, hs2_hi⟩ := sqrt2_bounds
  have hgmin_lo : (24142135 / 10000000 : ℝ) < cc4GMin := by rw [cc4GMin]; linarith
  have hgmin_hi : cc4GMin < (24142136 / 10000000 : ℝ) := by rw [cc4GMin]; linarith
  have hgmax_lo : (26131259 / 10000000 : ℝ) < cc4GMax := by
    rw [cc4GMax, Real.lt_sqrt (by norm_num)]; linarith
  have hgmax_hi : cc4GMax < (26131260 / 10000000 : ℝ) := by
    rw [cc4GMax, Real.sqrt_lt' (by norm_num)]; linarith
  have hsum_pos : 0 < cc4GMin + cc4GMax := by linarith
  have hcp_lo : (397824 / 1000000 : ℝ) < cc4CPerimStar := by
    rw [cc4CPerimStar, lt_div_iff₀ hsum_pos]; linarith
  have hcp_hi : cc4CPerimStar < (397826 / 1000000 : ℝ) := by
    rw [cc4CPerimStar, div_lt_iff₀ hsum_pos]; linarith
  have hcd_eq := thm_W3_11A_2_cc4_minimax_perim_and_stroke_constants.1
  have hprod_pos : 0 < cc4GMin * cc4GMax := mul_pos cc4GMin_pos cc4GMax_pos
  have hcd_frac : cc4CDeltaStar = (cc4GMin + cc4GMax) / (2 * (cc4GMin * cc4GMax)) := by
    rw [hcd_eq]
    have h1 : cc4GMin ≠ 0 := ne_of_gt cc4GMin_pos
    have h2 : cc4GMax ≠ 0 := ne_of_gt cc4GMax_pos
    field_simp; ring
  have hcd_lo : (398448 / 1000000 : ℝ) < cc4CDeltaStar := by
    rw [hcd_frac, lt_div_iff₀ (by positivity : 0 < 2 * (cc4GMin * cc4GMax))]
    nlinarith
  have hcd_hi : cc4CDeltaStar < (398449 / 1000000 : ℝ) := by
    rw [hcd_frac, div_lt_iff₀ (by positivity : 0 < 2 * (cc4GMin * cc4GMax))]
    nlinarith
  have herr_lt : cc4MinimaxErr < (4 / 100 : ℝ) := by
    rw [cc4MinimaxErr_eq_ratio, div_lt_iff₀ (by linarith : 0 < cc4GMax + cc4GMin)]
    linarith
  refine ⟨⟨hcp_lo, hcp_hi⟩, ⟨hcd_lo, hcd_hi⟩, ⟨?_, ?_⟩, herr_lt, ?_, ?_, ?_⟩
  · linarith [Real.pi_lt_d6]
  · linarith
  · intro c
    have hp0 : p4Density 0 = 1 := by simp [p4Density]
    have hp4 : p4Density (Real.pi / 4) = Real.sqrt 2 := by
      rw [p4Density, Real.cos_pi_div_four, Real.sin_pi_div_four,
        abs_of_nonneg (by positivity : (0 : ℝ) ≤ Real.sqrt 2 / 2)]
      ring
    by_cases hc : c ≤ 2 / (1 + Real.sqrt 2)
    · refine ⟨0, ?_⟩
      rw [hp0, mul_one]
      have h1 : 1 - c ≥ 1 - 2 / (1 + Real.sqrt 2) := by linarith
      have h2 : 1 - 2 / (1 + Real.sqrt 2) = 3 - 2 * Real.sqrt 2 := by
        have hne : 1 + Real.sqrt 2 ≠ 0 := by positivity
        have hmul : (1 - 2 / (1 + Real.sqrt 2)) * (1 + Real.sqrt 2) =
            (3 - 2 * Real.sqrt 2) * (1 + Real.sqrt 2) := by
          have : 2 / (1 + Real.sqrt 2) * (1 + Real.sqrt 2) = 2 := div_mul_cancel₀ 2 hne
          nlinarith [Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2)]
        exact mul_right_cancel₀ hne hmul
      exact le_trans (by linarith) (neg_le_abs (c - 1))
    · push Not at hc
      refine ⟨Real.pi / 4, ?_⟩
      rw [hp4]
      have h2 : 2 / (1 + Real.sqrt 2) * Real.sqrt 2 - 1 = 3 - 2 * Real.sqrt 2 := by
        have hne : 1 + Real.sqrt 2 ≠ 0 := by positivity
        have hmul : (2 / (1 + Real.sqrt 2) * Real.sqrt 2 - 1) * (1 + Real.sqrt 2) =
            (3 - 2 * Real.sqrt 2) * (1 + Real.sqrt 2) := by
          have : 2 / (1 + Real.sqrt 2) * (1 + Real.sqrt 2) = 2 := div_mul_cancel₀ 2 hne
          nlinarith [Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2)]
        exact mul_right_cancel₀ hne hmul
      have hgt : 3 - 2 * Real.sqrt 2 < c * Real.sqrt 2 - 1 := by
        have := mul_lt_mul_of_pos_right hc (by positivity : (0 : ℝ) < Real.sqrt 2)
        linarith
      exact le_trans (le_of_lt hgt) (le_abs_self _)
  · linarith
  · have hp0 : p4Density 0 = 1 := by simp [p4Density]
    rw [hp0, mul_one]
    have hpi : 0 < Real.pi / 4 := by positivity
    rw [lt_sub_iff_add_lt, lt_div_iff₀ hpi]
    linarith [Real.pi_lt_d6]

private lemma tendsto_speckle_ratio (A P κ : ℝ) (hκ : 0 < κ) :
    Filter.Tendsto (fun m : ℝ => 2 * (A + m) / (P + κ * m)) Filter.atTop (nhds (2 / κ)) := by
  have hnum : Filter.Tendsto (fun m : ℝ => 2 * A / m + 2) Filter.atTop (nhds (0 + 2)) :=
    (tendsto_const_nhds.div_atTop Filter.tendsto_id).add tendsto_const_nhds
  have hden : Filter.Tendsto (fun m : ℝ => P / m + κ) Filter.atTop (nhds (0 + κ)) :=
    (tendsto_const_nhds.div_atTop Filter.tendsto_id).add tendsto_const_nhds
  have hq : Filter.Tendsto (fun m : ℝ => (2 * A / m + 2) / (P / m + κ))
      Filter.atTop (nhds ((0 + 2) / (0 + κ))) :=
    hnum.div hden (by linarith)
  simp only [zero_add] at hq
  refine hq.congr' ?_
  filter_upwards [Filter.eventually_gt_atTop (0 : ℝ)] with m hm
  have hmne : m ≠ 0 := ne_of_gt hm
  field_simp

theorem thm_W3_11A_4_salt_and_pepper_speckle_shift
    (A P P_cc4 c : ℝ) (hA : 0 < A) (hP : 0 < P) (hPcc4 : 0 < P_cc4) (hc : 0 < c) :
    speckleStrokeP4 A P 0 = 2 * A / P ∧
    speckleStrokeCC4 A P_cc4 c 0 = 2 * A / P_cc4 ∧
    (∀ m : ℝ, 0 < m →
      speckleStrokeP4 A P m - 2 * A / P =
        2 * m * (1 - 2 * (2 * A / P)) / (P + 4 * m)) ∧
    (∀ m : ℝ, 0 < m →
      speckleStrokeCC4 A P_cc4 c m - 2 * A / P_cc4 =
        2 * m * (1 - c * (2 + Real.sqrt 2) * (2 * A / P_cc4)) /
          (P_cc4 + c * (4 + 2 * Real.sqrt 2) * m)) ∧
    ((1 / 2 : ℝ) < 2 * A / P →
      (∀ m : ℝ, 0 < m → (1 / 2 : ℝ) < speckleStrokeP4 A P m ∧ speckleStrokeP4 A P m < 2 * A / P) ∧
      (∀ m₁ m₂ : ℝ, 0 < m₁ → m₁ < m₂ → speckleStrokeP4 A P m₂ < speckleStrokeP4 A P m₁)) ∧
    (2 / (c * (4 + 2 * Real.sqrt 2)) < 2 * A / P_cc4 →
      (∀ m : ℝ, 0 < m →
        2 / (c * (4 + 2 * Real.sqrt 2)) < speckleStrokeCC4 A P_cc4 c m ∧
        speckleStrokeCC4 A P_cc4 c m < 2 * A / P_cc4) ∧
      (∀ m₁ m₂ : ℝ, 0 < m₁ → m₁ < m₂ →
        speckleStrokeCC4 A P_cc4 c m₂ < speckleStrokeCC4 A P_cc4 c m₁)) ∧
    ((735 / 1000 : ℝ) < 2 / (cc4CDeltaStar * (4 + 2 * Real.sqrt 2)) ∧
      2 / (cc4CDeltaStar * (4 + 2 * Real.sqrt 2)) < (736 / 1000 : ℝ)) ∧
    Filter.Tendsto (speckleStrokeP4 A P) Filter.atTop (nhds (1 / 2 : ℝ)) ∧
    Filter.Tendsto (speckleStrokeCC4 A P_cc4 c) Filter.atTop
      (nhds (2 / (c * (4 + 2 * Real.sqrt 2)))) := by
  have _ := hA
  refine ⟨by simp [speckleStrokeP4], by simp [speckleStrokeCC4], ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro m hm
    unfold speckleStrokeP4
    have h1 : P ≠ 0 := ne_of_gt hP
    have h2 : P + 4 * m ≠ 0 := ne_of_gt (by linarith)
    field_simp; ring
  · intro m hm
    unfold speckleStrokeCC4
    have h1 : P_cc4 ≠ 0 := ne_of_gt hPcc4
    have h2 : P_cc4 + c * (4 + 2 * Real.sqrt 2) * m ≠ 0 := ne_of_gt (by positivity)
    field_simp; ring
  · intro hd0
    have hPA : P < 4 * A := by
      have := (lt_div_iff₀ hP).mp hd0
      linarith
    constructor
    · intro m hm
      unfold speckleStrokeP4
      have hden : 0 < P + 4 * m := by linarith
      constructor
      · rw [lt_div_iff₀ hden]; linarith
      · rw [div_lt_div_iff₀ hden hP]; nlinarith
    · intro m₁ m₂ hm₁ hm12
      unfold speckleStrokeP4
      have hd1 : 0 < P + 4 * m₁ := by linarith
      have hd2 : 0 < P + 4 * m₂ := by linarith
      rw [div_lt_div_iff₀ hd2 hd1]
      nlinarith
  · intro hd0
    set κ : ℝ := c * (4 + 2 * Real.sqrt 2)
    have hκ : 0 < κ := mul_pos hc (by positivity)
    have hcross : P_cc4 < κ * A := by
      have h := (div_lt_div_iff₀ hκ hPcc4).mp hd0
      linarith
    constructor
    · intro m hm
      unfold speckleStrokeCC4
      have hden : 0 < P_cc4 + κ * m := by nlinarith
      constructor
      · rw [div_lt_div_iff₀ hκ hden]; nlinarith
      · rw [div_lt_div_iff₀ hden hPcc4]; nlinarith
    · intro m₁ m₂ hm₁ hm12
      unfold speckleStrokeCC4
      have hd1 : 0 < P_cc4 + κ * m₁ := by nlinarith
      have hd2 : 0 < P_cc4 + κ * m₂ := by nlinarith
      rw [div_lt_div_iff₀ hd2 hd1]
      nlinarith
  · obtain ⟨hs2_lo, hs2_hi⟩ := sqrt2_bounds
    obtain ⟨hcd_lo, hcd_hi⟩ := thm_W3_11A_3_cc4_numeric_brackets_and_p4_separation.2.1
    have hden_pos : 0 < cc4CDeltaStar * (4 + 2 * Real.sqrt 2) := by
      have h1 : 0 < cc4CDeltaStar := by linarith
      positivity
    constructor
    · rw [lt_div_iff₀ hden_pos]; nlinarith
    · rw [div_lt_iff₀ hden_pos]; nlinarith
  · have hlim := tendsto_speckle_ratio A P 4 (by norm_num)
    norm_num at hlim
    exact hlim
  · exact tendsto_speckle_ratio A P_cc4 (c * (4 + 2 * Real.sqrt 2)) (mul_pos hc (by positivity))

/-! =========================================================================
    GROUP 3 (`W3-3A`): 3-Action vs. 2-Action `H-Treeverse` & `2D-MCKP`
    ========================================================================= -/

private lemma optMin_eq_some_elim {x y : Option ℕ} {v : ℕ} (h : optMin x y = some v) :
    x = some v ∨ y = some v := by
  cases x <;> cases y <;> simp [optMin] at h
  · right; exact congrArg some h
  · left; exact congrArg some h
  · rename_i a b
    rcases le_total a b with hab | hba
    · rw [min_eq_left hab] at h; left; exact congrArg some h
    · rw [min_eq_right hba] at h; right; exact congrArg some h

private lemma optMin_le_left {x y : Option ℕ} {a : ℕ} (hx : x = some a) :
    ∃ w, optMin x y = some w ∧ w ≤ a := by
  subst hx
  cases y with
  | none => exact ⟨a, rfl, le_refl _⟩
  | some b => exact ⟨min a b, rfl, min_le_left _ _⟩

private lemma optMin_le_right {x y : Option ℕ} {b : ℕ} (hy : y = some b) :
    ∃ w, optMin x y = some w ∧ w ≤ b := by
  subst hy
  cases x with
  | none => exact ⟨b, rfl, le_refl _⟩
  | some a => exact ⟨min a b, rfl, min_le_right _ _⟩

private lemma optMinRange_eq_some_elim (lo hi : ℕ)
    (g : (m : ℕ) → lo ≤ m → m < hi → Option ℕ) {v : ℕ}
    (h : optMinRange lo hi g = some v) :
    ∃ (m : ℕ) (h1 : lo ≤ m) (h2 : m < hi), g m h1 h2 = some v := by
  induction hi with
  | zero => simp [optMinRange] at h
  | succ hi' ih =>
    simp only [optMinRange] at h
    split_ifs at h with hlo
    · rcases optMin_eq_some_elim h with hleft | hright
      · obtain ⟨m, hm1, hm2, hgm⟩ := ih _ hleft
        exact ⟨m, hm1, Nat.lt_succ_of_lt hm2, hgm⟩
      · exact ⟨hi', hlo, Nat.lt_succ_self hi', hright⟩

private lemma optMinRange_le (lo hi : ℕ)
    (g : (m : ℕ) → lo ≤ m → m < hi → Option ℕ)
    (m : ℕ) (h1 : lo ≤ m) (h2 : m < hi) {v : ℕ} (hg : g m h1 h2 = some v) :
    ∃ w, optMinRange lo hi g = some w ∧ w ≤ v := by
  induction hi with
  | zero => omega
  | succ hi' ih =>
    have hlo : lo ≤ hi' := by omega
    simp only [optMinRange, hlo, ↓reduceDIte]
    rcases Nat.lt_or_eq_of_le (Nat.lt_succ_iff.mp h2) with hlt | rfl
    · obtain ⟨w0, hw0, hw0le⟩ := ih (fun k hk1 hk2 => g k hk1 (Nat.lt_succ_of_lt hk2)) hlt hg
      obtain ⟨w, hw, hwle⟩ := optMin_le_left hw0
      exact ⟨w, hw, le_trans hwle hw0le⟩
    · exact optMin_le_right hg

private lemma optAdd_eq_some_iff {x y : Option ℕ} {v : ℕ} :
    optAdd x y = some v ↔ ∃ a b, x = some a ∧ y = some b ∧ a + b = v := by
  cases x <;> cases y <;> simp [optAdd]

private lemma htreeverseDP_sound_and_opt_aux (f c a : ℕ → ℕ) :
    ∀ d l r M, r - l = d → l < r →
      (∀ opt : ℕ, htreeverseDP f c a l r M = some opt →
        ∃ S : Schedule3 l r, S.peakMem c a ≤ M ∧ S.recomputeCost f = opt) ∧
      (∀ S : Schedule3 l r, S.peakMem c a ≤ M →
        ∃ opt : ℕ, htreeverseDP f c a l r M = some opt ∧ opt ≤ S.recomputeCost f) := by
  intro d
  induction d using Nat.strong_induction_on with
  | ind d ih =>
    intro l r M hd hlr
    have hdp_eq : htreeverseDP f c a l r M =
        if h1 : l + 1 = r then
          if a l ≤ M then some 0 else none
        else
          let keepCand : Option ℕ :=
            if a l ≤ M then htreeverseDP f c a (l + 1) r (M - a l) else none
          let splitCand : Option ℕ :=
            optMinRange (l + 1) r (fun m _ _ =>
              if maxTape a l m ≤ M ∧ c m ≤ M then
                optAdd (some (sumRange f l m))
                  (optAdd (htreeverseDP f c a m r (M - c m))
                    (htreeverseDP f c a l m M))
              else none)
          optMin keepCand splitCand := by
      conv_lhs => rw [htreeverseDP]
      simp only [hlr, ↓reduceDIte]
    by_cases h1 : l + 1 = r
    · subst h1
      rw [hdp_eq]
      simp only [↓reduceDIte]
      constructor
      · intro opt hopt
        split_ifs at hopt with hal
        · cases hopt
          exact ⟨Schedule3.leaf l, hal, rfl⟩
      · intro S hS
        cases S with
        | leaf =>
          simp only [Schedule3.peakMem, Schedule3.recomputeCost] at hS ⊢
          simp only [hS, ↓reduceIte]
          exact ⟨0, rfl, le_refl _⟩
        | keep _ _ hbad _ => omega
        | split _ _ _ hlm hmr _ _ => omega
    · rw [hdp_eq]
      simp only [h1, ↓reduceDIte]
      have hlr2 : l + 1 < r := by omega
      constructor
      · intro opt hopt
        rcases optMin_eq_some_elim hopt with hkeep | hsplit
        · split_ifs at hkeep with hal
          · obtain ⟨sub, hsub_mem, hsub_cost⟩ :=
              (ih (r - (l + 1)) (by omega) (l + 1) r (M - a l) rfl hlr2).1 opt hkeep
            refine ⟨Schedule3.keep l r hlr2 sub, ?_, hsub_cost⟩
            simp only [Schedule3.peakMem]; omega
        · obtain ⟨m, hm1, hm2, hm_eq⟩ := optMinRange_eq_some_elim _ _ _ hsplit
          split_ifs at hm_eq with hmc
          · rw [optAdd_eq_some_iff] at hm_eq
            obtain ⟨s1, s23, hs1, hs23, htot⟩ := hm_eq
            cases hs1
            rw [optAdd_eq_some_iff] at hs23
            obtain ⟨vr, vl, hvr, hvl, hs23eq⟩ := hs23
            obtain ⟨Sr, hSr_mem, hSr_cost⟩ :=
              (ih (r - m) (by omega) m r (M - c m) rfl hm2).1 vr hvr
            obtain ⟨Sl, hSl_mem, hSl_cost⟩ :=
              (ih (m - l) (by omega) l m M rfl (by omega)).1 vl hvl
            refine ⟨Schedule3.split l m r (by omega) hm2 Sr Sl, ?_, ?_⟩
            · simp only [Schedule3.peakMem]
              exact max_le hmc.1 (max_le (by omega) hSl_mem)
            · simp only [Schedule3.recomputeCost, hSr_cost, hSl_cost]
              omega
      · intro S hS
        cases S with
        | leaf => omega
        | keep _ _ _ sub =>
          simp only [Schedule3.peakMem, Schedule3.recomputeCost] at hS ⊢
          have hal : a l ≤ M := by omega
          have hsub_mem : sub.peakMem c a ≤ M - a l := by omega
          obtain ⟨opt_sub, hopt_sub, hle_sub⟩ :=
            (ih (r - (l + 1)) (by omega) (l + 1) r (M - a l) rfl hlr2).2 sub hsub_mem
          have hkeep_eq : (if a l ≤ M then htreeverseDP f c a (l + 1) r (M - a l) else none) =
              some opt_sub := by simp only [hal, ↓reduceIte, hopt_sub]
          obtain ⟨w, hw, hwle⟩ := optMin_le_left hkeep_eq
          exact ⟨w, hw, le_trans hwle hle_sub⟩
        | split _ m _ hlm hmr right left =>
          simp only [Schedule3.peakMem, Schedule3.recomputeCost] at hS ⊢
          have hmt : maxTape a l m ≤ M := le_trans (le_max_left _ _) hS
          have hmr_all : max (c m + right.peakMem c a) (left.peakMem c a) ≤ M :=
            le_trans (le_max_right _ _) hS
          have hcm_r : c m + right.peakMem c a ≤ M := le_trans (le_max_left _ _) hmr_all
          have hcm : c m ≤ M := by omega
          have hr_mem : right.peakMem c a ≤ M - c m := by omega
          have hl_mem : left.peakMem c a ≤ M := le_trans (le_max_right _ _) hmr_all
          obtain ⟨vr, hvr, hvr_le⟩ :=
            (ih (r - m) (by omega) m r (M - c m) rfl hmr).2 right hr_mem
          obtain ⟨vl, hvl, hvl_le⟩ :=
            (ih (m - l) (by omega) l m M rfl hlm).2 left hl_mem
          have hm_val : (if maxTape a l m ≤ M ∧ c m ≤ M then
              optAdd (some (sumRange f l m))
                (optAdd (htreeverseDP f c a m r (M - c m)) (htreeverseDP f c a l m M))
            else none) = some (sumRange f l m + (vr + vl)) := by
            simp only [hmt, hcm, and_self, ↓reduceIte, hvr, hvl]; rfl
          obtain ⟨ws, hws, hws_le⟩ :=
            optMinRange_le (l + 1) r
              (fun k _ _ =>
                if maxTape a l k ≤ M ∧ c k ≤ M then
                  optAdd (some (sumRange f l k))
                    (optAdd (htreeverseDP f c a k r (M - c k))
                      (htreeverseDP f c a l k M))
                else none)
              m (by omega) hmr hm_val
          obtain ⟨w, hw, hwle⟩ := optMin_le_right hws
          exact ⟨w, hw, by omega⟩

theorem thm_W3_3A_1_htreeverse_dp_sound_and_optimal
    (f c a : ℕ → ℕ) (l r M : ℕ) (hlr : l < r) :
    (∀ opt : ℕ, htreeverseDP f c a l r M = some opt →
      ∃ S : Schedule3 l r, S.peakMem c a ≤ M ∧ S.recomputeCost f = opt) ∧
    (∀ S : Schedule3 l r, S.peakMem c a ≤ M →
      ∃ opt : ℕ, htreeverseDP f c a l r M = some opt ∧ opt ≤ S.recomputeCost f) ∧
    (htreeverseDP f c a l r M = none ↔ ∀ S : Schedule3 l r, M < S.peakMem c a) := by
  obtain ⟨hsound, hopt⟩ := htreeverseDP_sound_and_opt_aux f c a (r - l) l r M rfl hlr
  refine ⟨hsound, hopt, ?_⟩
  constructor
  · intro hnone S
    by_contra hle
    push Not at hle
    obtain ⟨opt, hsome, _⟩ := hopt S hle
    rw [hnone] at hsome
    cases hsome
  · intro hall
    cases hval : htreeverseDP f c a l r M with
    | none => rfl
    | some opt =>
      obtain ⟨S, hS, _⟩ := hsound opt hval
      exact absurd hS (not_le_of_gt (hall S))

theorem thm_W3_3A_2_two_action_recompute_floor
    (f : ℕ → ℕ) (l r : ℕ) (S : Schedule3 l r) (h2 : S.IsTwoAction) :
    sumRange f l (r - 1) ≤ S.recomputeCost f := by
  induction S with
  | leaf l =>
    simp [sumRange, Schedule3.recomputeCost]
  | keep _ _ _ _ =>
    exact False.elim h2
  | split l m r hlm hmr right left ih_r ih_l =>
    simp only [Schedule3.recomputeCost]
    have hr := ih_r h2.1
    have hsplit : sumRange f l (r - 1) = sumRange f l m + sumRange f m (r - 1) := by
      unfold sumRange
      exact (Finset.sum_Ico_consecutive f (by omega) (by omega)).symm
    omega

private lemma full_keep_schedule (f c a : ℕ → ℕ) :
    ∀ d l r, r - l = d → l < r →
      ∃ S : Schedule3 l r, S.peakMem c a = sumRange a l r ∧ S.recomputeCost f = 0 := by
  intro d
  induction d with
  | zero => intro l r hd hlr; omega
  | succ d ih =>
    intro l r hd hlr
    by_cases h1 : l + 1 = r
    · subst h1
      refine ⟨Schedule3.leaf l, ?_, rfl⟩
      simp [Schedule3.peakMem, sumRange]
    · have hlr2 : l + 1 < r := by omega
      obtain ⟨sub, hsub_mem, hsub_cost⟩ := ih (l + 1) r (by omega) hlr2
      refine ⟨Schedule3.keep l r hlr2 sub, ?_, hsub_cost⟩
      simp only [Schedule3.peakMem, hsub_mem, sumRange]
      have hcon : ∑ i ∈ Finset.Ico l r, a i =
          ∑ i ∈ Finset.Ico l (l + 1), a i + ∑ i ∈ Finset.Ico (l + 1) r, a i :=
        (Finset.sum_Ico_consecutive a (Nat.le_succ l) (by omega)).symm
      rw [hcon]
      simp

private lemma recomputeCost_eq_zero_imp_peakMem
    (f c a : ℕ → ℕ) {l r : ℕ} (S : Schedule3 l r)
    (hf : ∀ i, l ≤ i → i < r → 1 ≤ f i) (h0 : S.recomputeCost f = 0) :
    sumRange a l r ≤ S.peakMem c a := by
  induction S with
  | leaf l =>
    simp [Schedule3.peakMem, sumRange]
  | keep l r hlr sub ih =>
    simp only [Schedule3.recomputeCost] at h0
    have hsub := ih (fun i h1 h2 => hf i (by omega) h2) h0
    have hsplit : sumRange a l r = a l + sumRange a (l + 1) r := by
      unfold sumRange
      have hins : Finset.Ico l r = insert l (Finset.Ico (l + 1) r) := by
        ext i; simp only [Finset.mem_Ico, Finset.mem_insert]; omega
      rw [hins, Finset.sum_insert (by simp)]
    simp only [Schedule3.peakMem]
    omega
  | split l m r hlm hmr left right _ _ =>
    simp only [Schedule3.recomputeCost] at h0
    have hfl : 1 ≤ f l := hf l (le_refl l) (by omega)
    have hsum_pos : f l ≤ sumRange f l m := by
      unfold sumRange
      have h0in : l ∈ Finset.Ico l m := Finset.mem_Ico.mpr ⟨le_refl l, hlm⟩
      exact Finset.single_le_sum (f := f) (fun _ _ => Nat.zero_le _) h0in
    omega

theorem thm_W3_3A_3_three_action_vs_two_action_separation :
    (∀ (f c a : ℕ → ℕ) (l r M : ℕ), l < r → sumRange a l r ≤ M →
      ∃ S : Schedule3 l r, S.peakMem c a ≤ M ∧ S.recomputeCost f = 0) ∧
    (∀ K : ℕ, 1 ≤ K →
      32 < sumRange heteroA 0 4 ∧
      (∀ S2 : Schedule3 0 4, S2.IsTwoAction → 20 * K + 1 ≤ S2.recomputeCost (heteroF K)) ∧
      ∃ opt : ℕ, htreeverseDP (heteroF K) heteroC heteroA 0 4 32 = some opt ∧ opt = 1) := by
  constructor
  · intro f c a l r M hlr hsum
    obtain ⟨S, hmem, hcost⟩ := full_keep_schedule f c a (r - l) l r rfl hlr
    exact ⟨S, by omega, hcost⟩
  · intro K hK
    have hsum50 : sumRange heteroA 0 4 = 50 := by
      simp [sumRange, heteroA, Finset.sum_range_succ]
    refine ⟨by omega, ?_, ?_⟩
    · intro S2 h2
      have hfl := thm_W3_3A_2_two_action_recompute_floor (heteroF K) 0 4 S2 h2
      have hsum : sumRange (heteroF K) 0 3 = 20 * K + 1 := by
        simp [sumRange, heteroF, Finset.sum_range_succ]; omega
      rw [show (4 - 1 : ℕ) = 3 by rfl, hsum] at hfl
      exact hfl
    · let Swit : Schedule3 0 4 :=
        Schedule3.keep 0 4 (by omega)
          (Schedule3.split 1 2 4 (by omega) (by omega)
            (Schedule3.keep 2 4 (by omega) (Schedule3.leaf 3))
            (Schedule3.leaf 1))
      have hmem : Swit.peakMem heteroC heteroA ≤ 32 := by
        have hmt : maxTape heteroA 1 2 = 20 := by
          simp [maxTape, heteroA]
        simp [Swit, Schedule3.peakMem, hmt, heteroA, heteroC]
      have hcost : Swit.recomputeCost (heteroF K) = 1 := by
        simp [Swit, Schedule3.recomputeCost, sumRange, heteroF]
      obtain ⟨opt, hopt, hle⟩ :=
        (thm_W3_3A_1_htreeverse_dp_sound_and_optimal (heteroF K) heteroC heteroA 0 4 32 (by omega)).2.1
          Swit hmem
      have hopt_ne0 : opt ≠ 0 := by
        intro h0
        rw [h0] at hopt
        obtain ⟨S0, hS0mem, hS0cost⟩ :=
          (thm_W3_3A_1_htreeverse_dp_sound_and_optimal (heteroF K) heteroC heteroA 0 4 32 (by omega)).1
            0 hopt
        have hfpos : ∀ i, 0 ≤ i → i < 4 → 1 ≤ heteroF K i := by
          intro i _ hi
          interval_cases i <;> simp [heteroF] <;> omega
        have hlb := recomputeCost_eq_zero_imp_peakMem (heteroF K) heteroC heteroA S0 hfpos hS0cost
        omega
      exact ⟨opt, hopt, by omega⟩

theorem thm_W3_3A_4_mckp2d_partition_reduction_and_inapprox
    {n : ℕ} (hn : 1 ≤ n) (s : Fin n → ℕ) (B : ℕ) (hsum : ∑ i : Fin n, s i = 2 * B) :
    (∀ pen : ℕ, 2 ≤ pen →
      (PartitionYes s ↔
        ∃ x : Fin n → Fin 3,
          MCKP2DFeasible (partitionToMCKP2D n s B pen) x ∧
          MCKP2DCost (partitionToMCKP2D n s B pen) x ≤ n)) ∧
    (∀ ρ : ℝ, 1 ≤ ρ →
      let pen := Nat.ceil (ρ * (n : ℝ)) + 2
      let inst := partitionToMCKP2D n s B pen
      (∀ i j, 1 ≤ inst.cost i j) ∧
      (∃ x_feas : Fin n → Fin 3, MCKP2DFeasible inst x_feas) ∧
      (PartitionYes s → ∃ x : Fin n → Fin 3, MCKP2DFeasible inst x ∧ MCKP2DCost inst x = n) ∧
      (¬ PartitionYes s →
        ∀ x : Fin n → Fin 3, MCKP2DFeasible inst x → ρ * (n : ℝ) < (MCKP2DCost inst x : ℝ))) := by
  have hpart_to_sol : ∀ pen : ℕ, PartitionYes s →
      ∃ x : Fin n → Fin 3,
        MCKP2DFeasible (partitionToMCKP2D n s B pen) x ∧
        MCKP2DCost (partitionToMCKP2D n s B pen) x = n := by
    intro pen ⟨mask, hmask⟩
    let x : Fin n → Fin 3 := fun i => if mask i then ⟨0, by omega⟩ else ⟨1, by omega⟩
    refine ⟨x, ⟨?_, ?_⟩, ?_⟩
    · have hw : ∑ i : Fin n, (partitionToMCKP2D n s B pen).w i (x i) =
          ∑ i : Fin n, if mask i then s i else 0 := by
        apply Finset.sum_congr rfl; intro i _; by_cases hm : mask i <;> simp [x, hm, partitionToMCKP2D]
      simp only [partitionToMCKP2D] at hw ⊢
      change ∑ i : Fin n, (partitionToMCKP2D n s B pen).w i (x i) ≤ B
      simp only [partitionToMCKP2D]
      rw [hw]; omega
    · have hd : ∑ i : Fin n, (partitionToMCKP2D n s B pen).d i (x i) =
          ∑ i : Fin n, if mask i then 0 else s i := by
        apply Finset.sum_congr rfl; intro i _; by_cases hm : mask i <;> simp [x, hm, partitionToMCKP2D]
      have htot : (∑ i : Fin n, if mask i then s i else 0) +
          (∑ i : Fin n, if mask i then 0 else s i) = ∑ i : Fin n, s i := by
        rw [← Finset.sum_add_distrib]
        apply Finset.sum_congr rfl; intro i _; by_cases hm : mask i <;> simp [hm]
      change ∑ i : Fin n, (partitionToMCKP2D n s B pen).d i (x i) ≤ B
      rw [hd]; omega
    · have hc : ∑ i : Fin n, (partitionToMCKP2D n s B pen).cost i (x i) =
          ∑ _i : Fin n, (1 : ℕ) := by
        apply Finset.sum_congr rfl; intro i _; by_cases hm : mask i <;> simp [x, hm, partitionToMCKP2D]
      simp [MCKP2DCost, hc]
  have hno_drop_implies_part : ∀ pen : ℕ, ∀ x : Fin n → Fin 3,
      MCKP2DFeasible (partitionToMCKP2D n s B pen) x →
      (∀ i : Fin n, (x i).1 ≠ 2) → PartitionYes s := by
    intro pen x ⟨hW, hD⟩ hno2
    change ∑ i : Fin n, (partitionToMCKP2D n s B pen).w i (x i) ≤ B at hW
    change ∑ i : Fin n, (partitionToMCKP2D n s B pen).d i (x i) ≤ B at hD
    refine ⟨fun i => decide ((x i).1 = 0), ?_⟩
    have hwd : ∀ i : Fin n,
        (partitionToMCKP2D n s B pen).w i (x i) + (partitionToMCKP2D n s B pen).d i (x i) = s i := by
      intro i
      have hlt := (x i).2
      have hne := hno2 i
      match hxi : (x i).1 with
      | 0 => simp [partitionToMCKP2D, hxi]
      | 1 => simp [partitionToMCKP2D, hxi]
      | k + 2 => omega
    have hsum_wd : (∑ i : Fin n, (partitionToMCKP2D n s B pen).w i (x i)) +
        (∑ i : Fin n, (partitionToMCKP2D n s B pen).d i (x i)) = ∑ i : Fin n, s i := by
      rw [← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl (fun i _ => hwd i)
    have hw_eq : ∑ i : Fin n, (if decide ((x i).1 = 0) then s i else 0) =
        ∑ i : Fin n, (partitionToMCKP2D n s B pen).w i (x i) := by
      apply Finset.sum_congr rfl; intro i _
      match hxi : (x i).1 with
      | 0 => simp [partitionToMCKP2D, hxi]
      | k + 1 => simp [partitionToMCKP2D, hxi]
    rw [hw_eq]; omega
  have hdrop_cost_lb : ∀ pen : ℕ, 1 ≤ pen → ∀ x : Fin n → Fin 3,
      (∃ i0 : Fin n, (x i0).1 = 2) → (n - 1) + pen ≤ MCKP2DCost (partitionToMCKP2D n s B pen) x := by
    intro pen hpen x ⟨i0, hi0⟩
    unfold MCKP2DCost
    have h1 : ∀ i : Fin n, 1 ≤ (partitionToMCKP2D n s B pen).cost i (x i) := by
      intro i
      match hxi : (x i).1 with
      | 0 => simp [partitionToMCKP2D, hxi]
      | 1 => simp [partitionToMCKP2D, hxi]
      | k + 2 => simp [partitionToMCKP2D, hxi]; omega
    have hci0 : (partitionToMCKP2D n s B pen).cost i0 (x i0) = pen := by
      simp [partitionToMCKP2D, hi0]
    have hdecomp := Finset.add_sum_erase Finset.univ
      (fun i : Fin n => (partitionToMCKP2D n s B pen).cost i (x i)) (Finset.mem_univ i0)
    have herase : (Finset.univ.erase i0).card ≤
        ∑ i ∈ Finset.univ.erase i0, (partitionToMCKP2D n s B pen).cost i (x i) := by
      calc (Finset.univ.erase i0).card
          = ∑ _i ∈ Finset.univ.erase i0, 1 := by simp
        _ ≤ ∑ i ∈ Finset.univ.erase i0, (partitionToMCKP2D n s B pen).cost i (x i) :=
            Finset.sum_le_sum (fun i _ => h1 i)
    have hcard : (Finset.univ.erase i0).card = n - 1 := by
      simp [Finset.card_erase_of_mem]
    omega
  constructor
  · intro pen hpen
    constructor
    · intro hp
      obtain ⟨x, hf, hc⟩ := hpart_to_sol pen hp
      exact ⟨x, hf, by omega⟩
    · intro ⟨x, hf, hc⟩
      apply hno_drop_implies_part pen x hf
      intro i hi
      have hlb := hdrop_cost_lb pen (by omega) x ⟨i, hi⟩
      omega
  · intro ρ hρ
    dsimp only
    set pen : ℕ := Nat.ceil (ρ * (n : ℝ)) + 2
    refine ⟨?_, ?_, hpart_to_sol pen, ?_⟩
    · intro i j
      match hj : j.1 with
      | 0 => simp [partitionToMCKP2D, hj]
      | 1 => simp [partitionToMCKP2D, hj]
      | k + 2 => simp [partitionToMCKP2D, hj]; omega
    · refine ⟨fun _ => ⟨2, by omega⟩, ?_, ?_⟩ <;> simp [partitionToMCKP2D]
    · intro hno x hfeas
      have hdrop : ∃ i0 : Fin n, (x i0).1 = 2 := by
        by_contra hall
        push Not at hall
        exact hno (hno_drop_implies_part pen x hfeas hall)
      have hlb := hdrop_cost_lb pen (by omega) x hdrop
      have hceil : ρ * (n : ℝ) ≤ (Nat.ceil (ρ * (n : ℝ)) : ℝ) := Nat.le_ceil _
      have hlb_r : ((n - 1 + pen : ℕ) : ℝ) ≤ (MCKP2DCost (partitionToMCKP2D n s B pen) x : ℝ) := by
        exact_mod_cast hlb
      have hpen_r : (pen : ℝ) = (Nat.ceil (ρ * (n : ℝ)) : ℝ) + 2 := by
        simp [pen]
      have hn1_r : ((n - 1 + pen : ℕ) : ℝ) = ((n - 1 : ℕ) : ℝ) + (pen : ℝ) := by push_cast; rfl
      linarith

/-! =========================================================================
    GROUP 5 (`W3-5B`): Grammar-Masked Sparse Escape `|A_t|* = 64`
    ========================================================================= -/

private lemma activeTotalCount_eq_sum_seen {α : Type*} [DecidableEq α]
    (c : α → ℕ) (A : Finset α) :
    ∑ x ∈ activeSeenTypes c A, c x = activeTotalCount c A := by
  unfold activeSeenTypes activeTotalCount
  rw [Finset.sum_filter]
  apply Finset.sum_congr rfl
  intro x _
  by_cases h : 0 < c x
  · simp [h]
  · simp [h]; omega

private lemma activeSeenTypes_pos_of_total_pos {α : Type*} [DecidableEq α]
    (c : α → ℕ) (A : Finset α) (hn : 0 < activeTotalCount c A) :
    0 < (activeSeenTypes c A).card := by
  have hex : ∃ x ∈ A, c x ≠ 0 := by
    by_contra h
    push Not at h
    have hz : activeTotalCount c A = 0 := by
      unfold activeTotalCount
      exact Finset.sum_eq_zero h
    omega
  obtain ⟨x, hxA, hcx⟩ := hex
  exact Finset.card_pos.mpr ⟨x, Finset.mem_filter.mpr ⟨hxA, Nat.pos_of_ne_zero hcx⟩⟩

private lemma activeSeenTypes_eq_of_card_eq {α : Type*} [DecidableEq α]
    (c : α → ℕ) (A : Finset α) (huM : (activeSeenTypes c A).card = A.card) :
    ∀ x ∈ A, 0 < c x := by
  have heq : activeSeenTypes c A = A :=
    Finset.eq_of_subset_of_card_le (Finset.filter_subset _ _) (le_of_eq huM.symm)
  intro x hx
  rw [← heq] at hx
  exact (Finset.mem_filter.mp hx).2

private lemma filter_zero_card_real {α : Type*} [DecidableEq α]
    (c : α → ℕ) (A : Finset α) :
    ((A.filter (fun x => c x = 0)).card : ℝ) =
      (A.card : ℝ) - ((activeSeenTypes c A).card : ℝ) := by
  have hfilt : A.filter (fun x => c x = 0) = A.filter (fun x => ¬ 0 < c x) := by
    ext x; simp only [Finset.mem_filter]; constructor <;> intro h <;> exact ⟨h.1, by omega⟩
  rw [hfilt]
  have htot : (activeSeenTypes c A).card + (A.filter (fun x => ¬ 0 < c x)).card = A.card := by
    have h := Finset.sum_filter_add_sum_filter_not A (fun x => 0 < c x) (fun _ => (1 : ℕ))
    simpa [activeSeenTypes] using h
  have htot_r : ((activeSeenTypes c A).card : ℝ) +
      ((A.filter (fun x => ¬ 0 < c x)).card : ℝ) = (A.card : ℝ) := by
    exact_mod_cast htot
  linarith

private lemma sum_ssubset_lt_one {α : Type*} [DecidableEq α] {A V : Finset α}
    (hAV : A ⊂ V) (f : α → ℝ) (hsum : ∑ x ∈ V, f x = 1) (hpos : ∀ y ∈ V, 0 < f y) :
    ∑ x ∈ A, f x < 1 := by
  have hsub : A ⊆ V := hAV.subset
  have hsdiff : (V \ A).Nonempty := Finset.sdiff_nonempty.mpr hAV.not_subset
  have hsplit : (∑ y ∈ V \ A, f y) + (∑ x ∈ A, f x) = ∑ x ∈ V, f x := Finset.sum_sdiff hsub
  have hdiff_pos : 0 < ∑ y ∈ V \ A, f y :=
    Finset.sum_pos (fun y hy => hpos y (Finset.mem_sdiff.mp hy).1) hsdiff
  linarith

private lemma five_smoothers_conservation_and_pos
    {α : Type*} [DecidableEq α] (c : α → ℕ) (A : Finset α) (hA : 0 < A.card)
    (α₀ d θ : ℝ) (hα₀ : 0 < α₀) (hd0 : 0 < d) (hd1 : d < 1) (hθ : 0 < θ) :
    (∑ x ∈ A, ktProb c A x = 1 ∧ ∀ x ∈ A, 0 < ktProb c A x) ∧
    (∑ x ∈ A, dirProb α₀ c A x = 1 ∧ ∀ x ∈ A, 0 < dirProb α₀ c A x) ∧
    (∑ x ∈ A, ppmcProb c A x = 1 ∧ ∀ x ∈ A, 0 < ppmcProb c A x) ∧
    (∑ x ∈ A, hpypProb d θ c A x = 1 ∧ ∀ x ∈ A, 0 < hpypProb d θ c A x) ∧
    (∑ x ∈ A, hpypExclProb d θ c A x = 1 ∧ ∀ x ∈ A, 0 < hpypExclProb d θ c A x) := by
  have hM_pos : (0 : ℝ) < (A.card : ℝ) := Nat.cast_pos.mpr hA
  have hM_ne : (A.card : ℝ) ≠ 0 := ne_of_gt hM_pos
  set n : ℕ := activeTotalCount c A
  set S : Finset α := activeSeenTypes c A
  set u : ℕ := S.card
  refine ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩, ⟨?_, ?_⟩, ⟨?_, ?_⟩, ⟨?_, ?_⟩⟩
  · have hden : (0 : ℝ) < (n : ℝ) + (A.card : ℝ) / 2 := by positivity
    unfold ktProb
    rw [← Finset.sum_div, Finset.sum_add_distrib, Finset.sum_const, nsmul_eq_mul]
    have hcn : ∑ x ∈ A, (c x : ℝ) = (n : ℝ) := by simp [n, activeTotalCount]
    rw [hcn]
    have hne : (n : ℝ) + (A.card : ℝ) / 2 ≠ 0 := ne_of_gt hden
    dsimp only [n] at hne ⊢
    field_simp
  · intro x _; unfold ktProb; positivity
  · have hden : (0 : ℝ) < (n : ℝ) + α₀ := by positivity
    unfold dirProb
    rw [← Finset.sum_div, Finset.sum_add_distrib, Finset.sum_const, nsmul_eq_mul]
    have hcn : ∑ x ∈ A, (c x : ℝ) = (n : ℝ) := by simp [n, activeTotalCount]
    rw [hcn, mul_div_cancel₀ _ hM_ne, div_self (ne_of_gt hden)]
  · intro x _; unfold dirProb; positivity
  · unfold ppmcProb
    by_cases hn0 : n = 0
    · simp only [show activeTotalCount c A = 0 from hn0, ↓reduceIte]
      rw [Finset.sum_const, nsmul_eq_mul, mul_one_div, div_self hM_ne]
    · have hn_pos : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr (Nat.pos_of_ne_zero hn0)
      by_cases huM : u = A.card
      · simp only [show activeTotalCount c A ≠ 0 from hn0, ↓reduceIte,
          show (activeSeenTypes c A).card = A.card from huM]
        rw [← Finset.sum_div]
        have hcn : ∑ x ∈ A, (c x : ℝ) = (n : ℝ) := by simp [n, activeTotalCount]
        rw [hcn, div_self (ne_of_gt hn_pos)]
      · have hu_le : u ≤ A.card := Finset.card_le_card (Finset.filter_subset _ _)
        have hu_lt : u < A.card := lt_of_le_of_ne hu_le huM
        have hMu_pos : (0 : ℝ) < (A.card : ℝ) - (u : ℝ) := by
          have : (u : ℝ) < (A.card : ℝ) := Nat.cast_lt.mpr hu_lt; linarith
        have hsplit := (Finset.sum_filter_add_sum_filter_not A (fun x => 0 < c x)
          (fun x => if activeTotalCount c A = 0 then 1 / (A.card : ℝ)
            else if (activeSeenTypes c A).card = A.card then (c x : ℝ) / (activeTotalCount c A : ℝ)
            else if 0 < c x then (c x : ℝ) / ((activeTotalCount c A : ℝ) + ((activeSeenTypes c A).card : ℝ))
            else (((activeSeenTypes c A).card : ℝ) / ((activeTotalCount c A : ℝ) + ((activeSeenTypes c A).card : ℝ))) /
              ((A.card : ℝ) - ((activeSeenTypes c A).card : ℝ)))).symm
        rw [hsplit]
        have h1 : ∑ x ∈ A.filter (fun x => 0 < c x),
            (if activeTotalCount c A = 0 then 1 / (A.card : ℝ)
              else if (activeSeenTypes c A).card = A.card then (c x : ℝ) / (activeTotalCount c A : ℝ)
              else if 0 < c x then (c x : ℝ) / ((activeTotalCount c A : ℝ) + ((activeSeenTypes c A).card : ℝ))
              else (((activeSeenTypes c A).card : ℝ) / ((activeTotalCount c A : ℝ) + ((activeSeenTypes c A).card : ℝ))) /
                ((A.card : ℝ) - ((activeSeenTypes c A).card : ℝ))) =
            (n : ℝ) / ((n : ℝ) + (u : ℝ)) := by
          have hcongr : ∑ x ∈ A.filter (fun x => 0 < c x),
              (if activeTotalCount c A = 0 then 1 / (A.card : ℝ)
                else if (activeSeenTypes c A).card = A.card then (c x : ℝ) / (activeTotalCount c A : ℝ)
                else if 0 < c x then (c x : ℝ) / ((activeTotalCount c A : ℝ) + ((activeSeenTypes c A).card : ℝ))
                else (((activeSeenTypes c A).card : ℝ) / ((activeTotalCount c A : ℝ) + ((activeSeenTypes c A).card : ℝ))) /
                  ((A.card : ℝ) - ((activeSeenTypes c A).card : ℝ))) =
              ∑ x ∈ S, (c x : ℝ) / ((n : ℝ) + (u : ℝ)) := by
            apply Finset.sum_congr rfl
            intro x hx
            have hcx : 0 < c x := (Finset.mem_filter.mp hx).2
            simp [n, u, S, hn0, huM, hcx]
          rw [hcongr, ← Finset.sum_div]
          have hsumS : ∑ x ∈ S, (c x : ℝ) = (n : ℝ) := by
            have := activeTotalCount_eq_sum_seen c A
            exact_mod_cast this
          rw [hsumS]
        have h2 : ∑ x ∈ A.filter (fun x => ¬ 0 < c x),
            (if activeTotalCount c A = 0 then 1 / (A.card : ℝ)
              else if (activeSeenTypes c A).card = A.card then (c x : ℝ) / (activeTotalCount c A : ℝ)
              else if 0 < c x then (c x : ℝ) / ((activeTotalCount c A : ℝ) + ((activeSeenTypes c A).card : ℝ))
              else (((activeSeenTypes c A).card : ℝ) / ((activeTotalCount c A : ℝ) + ((activeSeenTypes c A).card : ℝ))) /
                ((A.card : ℝ) - ((activeSeenTypes c A).card : ℝ))) =
            (u : ℝ) / ((n : ℝ) + (u : ℝ)) := by
          have hcongr : ∑ x ∈ A.filter (fun x => ¬ 0 < c x),
              (if activeTotalCount c A = 0 then 1 / (A.card : ℝ)
                else if (activeSeenTypes c A).card = A.card then (c x : ℝ) / (activeTotalCount c A : ℝ)
                else if 0 < c x then (c x : ℝ) / ((activeTotalCount c A : ℝ) + ((activeSeenTypes c A).card : ℝ))
                else (((activeSeenTypes c A).card : ℝ) / ((activeTotalCount c A : ℝ) + ((activeSeenTypes c A).card : ℝ))) /
                  ((A.card : ℝ) - ((activeSeenTypes c A).card : ℝ))) =
              ∑ _x ∈ A.filter (fun x => ¬ 0 < c x),
                ((u : ℝ) / ((n : ℝ) + (u : ℝ))) / ((A.card : ℝ) - (u : ℝ)) := by
            apply Finset.sum_congr rfl
            intro x hx
            have hcx : ¬ 0 < c x := (Finset.mem_filter.mp hx).2
            simp [n, u, S, hn0, huM, hcx]
          rw [hcongr, Finset.sum_const, nsmul_eq_mul]
          have hcard : ((A.filter (fun x => ¬ 0 < c x)).card : ℝ) = (A.card : ℝ) - (u : ℝ) := by
            have htot : u + (A.filter (fun x => ¬ 0 < c x)).card = A.card := by
              have h := Finset.sum_filter_add_sum_filter_not A (fun x => 0 < c x) (fun _ => (1 : ℕ))
              simpa [u, S, activeSeenTypes] using h
            have htot_r : (u : ℝ) + ((A.filter (fun x => ¬ 0 < c x)).card : ℝ) = (A.card : ℝ) := by
              exact_mod_cast htot
            linarith
          rw [hcard, mul_div_cancel₀ _ (ne_of_gt hMu_pos)]
        rw [h1, h2, ← add_div, div_self (ne_of_gt (by positivity : (0 : ℝ) < (n : ℝ) + (u : ℝ)))]
  · intro x hx
    unfold ppmcProb
    by_cases hn0 : activeTotalCount c A = 0
    · simp only [hn0, ↓reduceIte]; positivity
    · simp only [hn0, ↓reduceIte]
      have hn_pos : 0 < activeTotalCount c A := Nat.pos_of_ne_zero hn0
      have hu_pos_nat : 0 < (activeSeenTypes c A).card := activeSeenTypes_pos_of_total_pos c A hn_pos
      have hu_pos : (0 : ℝ) < ((activeSeenTypes c A).card : ℝ) := Nat.cast_pos.mpr hu_pos_nat
      have hn_r : (0 : ℝ) < (activeTotalCount c A : ℝ) := Nat.cast_pos.mpr hn_pos
      by_cases huM : (activeSeenTypes c A).card = A.card
      · simp only [huM, ↓reduceIte]
        have hcx : (0 : ℝ) < (c x : ℝ) := Nat.cast_pos.mpr (activeSeenTypes_eq_of_card_eq c A huM x hx)
        positivity
      · simp only [huM, ↓reduceIte]
        by_cases hcx : 0 < c x
        · simp only [hcx, ↓reduceIte]
          have hcx_r : (0 : ℝ) < (c x : ℝ) := Nat.cast_pos.mpr hcx
          positivity
        · simp only [hcx, ↓reduceIte]
          have hu_le : (activeSeenTypes c A).card ≤ A.card := Finset.card_le_card (Finset.filter_subset _ _)
          have hu_lt : (activeSeenTypes c A).card < A.card := lt_of_le_of_ne hu_le huM
          have hMu : (0 : ℝ) < (A.card : ℝ) - ((activeSeenTypes c A).card : ℝ) := by
            have : ((activeSeenTypes c A).card : ℝ) < (A.card : ℝ) := Nat.cast_lt.mpr hu_lt; linarith
          positivity
  · unfold hpypProb
    have hden : (0 : ℝ) < (n : ℝ) + θ := by positivity
    rw [← Finset.sum_div, Finset.sum_add_distrib, Finset.sum_const, nsmul_eq_mul,
      mul_div_cancel₀ _ hM_ne]
    have h1 : ∑ x ∈ A, (if 0 < c x then (c x : ℝ) - d else 0) = (n : ℝ) - d * (u : ℝ) := by
      rw [← Finset.sum_filter]
      rw [Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul]
      have hsumS : ∑ x ∈ S, (c x : ℝ) = (n : ℝ) := by
        have := activeTotalCount_eq_sum_seen c A
        exact_mod_cast this
      change ∑ x ∈ S, (c x : ℝ) - (u : ℝ) * d = (n : ℝ) - d * (u : ℝ)
      rw [hsumS]; ring
    rw [h1]
    have : (n : ℝ) - d * (u : ℝ) + (θ + d * (u : ℝ)) = (n : ℝ) + θ := by ring
    rw [this, div_self (ne_of_gt hden)]
  · intro x _
    unfold hpypProb
    have hden : (0 : ℝ) < (n : ℝ) + θ := by positivity
    have hbase : (0 : ℝ) < (θ + d * (u : ℝ)) / (A.card : ℝ) := by positivity
    have hterm : (0 : ℝ) ≤ (if 0 < c x then (c x : ℝ) - d else 0) := by
      split_ifs with hcx
      · have : (1 : ℝ) ≤ (c x : ℝ) := by exact_mod_cast hcx
        linarith
      · exact le_refl 0
    exact div_pos (by linarith) hden
  · unfold hpypExclProb
    have hden : (0 : ℝ) < (n : ℝ) + θ := by positivity
    by_cases hn0 : n = 0
    · simp only [show activeTotalCount c A = 0 from hn0, ↓reduceIte]
      rw [Finset.sum_const, nsmul_eq_mul, mul_one_div, div_self hM_ne]
    · by_cases huM : u = A.card
      · simp only [show activeTotalCount c A ≠ 0 from hn0, ↓reduceIte,
          show (activeSeenTypes c A).card = A.card from huM]
        rw [← Finset.sum_div, Finset.sum_add_distrib, Finset.sum_sub_distrib,
          Finset.sum_const, Finset.sum_const, nsmul_eq_mul, nsmul_eq_mul,
          mul_div_cancel₀ _ hM_ne]
        have hcn : ∑ x ∈ A, (c x : ℝ) = (n : ℝ) := by simp [n, activeTotalCount]
        have huM_r : (A.card : ℝ) = (u : ℝ) := by exact_mod_cast huM.symm
        rw [hcn, huM_r]
        have : (n : ℝ) - (u : ℝ) * d + (θ + d * (u : ℝ)) = (n : ℝ) + θ := by ring
        rw [this, div_self (ne_of_gt hden)]
      · have hu_le : u ≤ A.card := Finset.card_le_card (Finset.filter_subset _ _)
        have hu_lt : u < A.card := lt_of_le_of_ne hu_le huM
        have hMu_pos : (0 : ℝ) < (A.card : ℝ) - (u : ℝ) := by
          have : (u : ℝ) < (A.card : ℝ) := Nat.cast_lt.mpr hu_lt; linarith
        have hsplit := (Finset.sum_filter_add_sum_filter_not A (fun x => 0 < c x)
          (fun x => if activeTotalCount c A = 0 then 1 / (A.card : ℝ)
            else if (activeSeenTypes c A).card = A.card then
              ((c x : ℝ) - d + (θ + d * ((activeSeenTypes c A).card : ℝ)) / (A.card : ℝ)) /
                ((activeTotalCount c A : ℝ) + θ)
            else if 0 < c x then ((c x : ℝ) - d) / ((activeTotalCount c A : ℝ) + θ)
            else ((θ + d * ((activeSeenTypes c A).card : ℝ)) / ((activeTotalCount c A : ℝ) + θ)) /
              ((A.card : ℝ) - ((activeSeenTypes c A).card : ℝ)))).symm
        rw [hsplit]
        have h1 : ∑ x ∈ A.filter (fun x => 0 < c x),
            (if activeTotalCount c A = 0 then 1 / (A.card : ℝ)
              else if (activeSeenTypes c A).card = A.card then
                ((c x : ℝ) - d + (θ + d * ((activeSeenTypes c A).card : ℝ)) / (A.card : ℝ)) /
                  ((activeTotalCount c A : ℝ) + θ)
              else if 0 < c x then ((c x : ℝ) - d) / ((activeTotalCount c A : ℝ) + θ)
              else ((θ + d * ((activeSeenTypes c A).card : ℝ)) / ((activeTotalCount c A : ℝ) + θ)) /
                ((A.card : ℝ) - ((activeSeenTypes c A).card : ℝ))) =
            ((n : ℝ) - d * (u : ℝ)) / ((n : ℝ) + θ) := by
          have hcongr : ∑ x ∈ A.filter (fun x => 0 < c x),
              (if activeTotalCount c A = 0 then 1 / (A.card : ℝ)
                else if (activeSeenTypes c A).card = A.card then
                  ((c x : ℝ) - d + (θ + d * ((activeSeenTypes c A).card : ℝ)) / (A.card : ℝ)) /
                    ((activeTotalCount c A : ℝ) + θ)
                else if 0 < c x then ((c x : ℝ) - d) / ((activeTotalCount c A : ℝ) + θ)
                else ((θ + d * ((activeSeenTypes c A).card : ℝ)) / ((activeTotalCount c A : ℝ) + θ)) /
                  ((A.card : ℝ) - ((activeSeenTypes c A).card : ℝ))) =
              ∑ x ∈ S, ((c x : ℝ) - d) / ((n : ℝ) + θ) := by
            apply Finset.sum_congr rfl
            intro x hx
            have hcx : 0 < c x := (Finset.mem_filter.mp hx).2
            simp [n, u, S, hn0, huM, hcx]
          rw [hcongr, ← Finset.sum_div, Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul]
          have hsumS : ∑ x ∈ S, (c x : ℝ) = (n : ℝ) := by
            have := activeTotalCount_eq_sum_seen c A
            exact_mod_cast this
          rw [hsumS]; ring
        have h2 : ∑ x ∈ A.filter (fun x => ¬ 0 < c x),
            (if activeTotalCount c A = 0 then 1 / (A.card : ℝ)
              else if (activeSeenTypes c A).card = A.card then
                ((c x : ℝ) - d + (θ + d * ((activeSeenTypes c A).card : ℝ)) / (A.card : ℝ)) /
                  ((activeTotalCount c A : ℝ) + θ)
              else if 0 < c x then ((c x : ℝ) - d) / ((activeTotalCount c A : ℝ) + θ)
              else ((θ + d * ((activeSeenTypes c A).card : ℝ)) / ((activeTotalCount c A : ℝ) + θ)) /
                ((A.card : ℝ) - ((activeSeenTypes c A).card : ℝ))) =
            (θ + d * (u : ℝ)) / ((n : ℝ) + θ) := by
          have hcongr : ∑ x ∈ A.filter (fun x => ¬ 0 < c x),
              (if activeTotalCount c A = 0 then 1 / (A.card : ℝ)
                else if (activeSeenTypes c A).card = A.card then
                  ((c x : ℝ) - d + (θ + d * ((activeSeenTypes c A).card : ℝ)) / (A.card : ℝ)) /
                    ((activeTotalCount c A : ℝ) + θ)
                else if 0 < c x then ((c x : ℝ) - d) / ((activeTotalCount c A : ℝ) + θ)
                else ((θ + d * ((activeSeenTypes c A).card : ℝ)) / ((activeTotalCount c A : ℝ) + θ)) /
                  ((A.card : ℝ) - ((activeSeenTypes c A).card : ℝ))) =
              ∑ _x ∈ A.filter (fun x => ¬ 0 < c x),
                ((θ + d * (u : ℝ)) / ((n : ℝ) + θ)) / ((A.card : ℝ) - (u : ℝ)) := by
            apply Finset.sum_congr rfl
            intro x hx
            have hcx : ¬ 0 < c x := (Finset.mem_filter.mp hx).2
            simp [n, u, S, hn0, huM, hcx]
          rw [hcongr, Finset.sum_const, nsmul_eq_mul]
          have hcard : ((A.filter (fun x => ¬ 0 < c x)).card : ℝ) = (A.card : ℝ) - (u : ℝ) := by
            have h := filter_zero_card_real c A
            have hfilt : A.filter (fun x => c x = 0) = A.filter (fun x => ¬ 0 < c x) := by
              ext x; simp only [Finset.mem_filter]; constructor <;> intro h <;> exact ⟨h.1, by omega⟩
            rw [← hfilt]; exact h
          rw [hcard, mul_div_cancel₀ _ (ne_of_gt hMu_pos)]
        rw [h1, h2, ← add_div]
        have : (n : ℝ) - d * (u : ℝ) + (θ + d * (u : ℝ)) = (n : ℝ) + θ := by ring
        rw [this, div_self (ne_of_gt hden)]
  · intro x hx
    unfold hpypExclProb
    have hden : (0 : ℝ) < (n : ℝ) + θ := by positivity
    by_cases hn0 : activeTotalCount c A = 0
    · simp only [hn0, ↓reduceIte]; positivity
    · simp only [hn0, ↓reduceIte]
      by_cases huM : (activeSeenTypes c A).card = A.card
      · simp only [huM, ↓reduceIte]
        have hcx1 : (1 : ℝ) ≤ (c x : ℝ) := by
          exact_mod_cast activeSeenTypes_eq_of_card_eq c A huM x hx
        have hbase : (0 : ℝ) < (θ + d * (A.card : ℝ)) / (A.card : ℝ) := by
          positivity
        exact div_pos (by linarith) hden
      · simp only [huM, ↓reduceIte]
        by_cases hcx : 0 < c x
        · simp only [hcx, ↓reduceIte]
          have hcx1 : (1 : ℝ) ≤ (c x : ℝ) := by exact_mod_cast hcx
          exact div_pos (by linarith) hden
        · simp only [hcx, ↓reduceIte]
          have hu_le : (activeSeenTypes c A).card ≤ A.card := Finset.card_le_card (Finset.filter_subset _ _)
          have hu_lt : (activeSeenTypes c A).card < A.card := lt_of_le_of_ne hu_le huM
          have hMu : (0 : ℝ) < (A.card : ℝ) - ((activeSeenTypes c A).card : ℝ) := by
            have : ((activeSeenTypes c A).card : ℝ) < (A.card : ℝ) := Nat.cast_lt.mpr hu_lt; linarith
          positivity

theorem thm_W3_5B_1_filtered_zero_leakage_and_unfiltered_violation
    {α : Type*} [DecidableEq α] (c : α → ℕ) (A : Finset α) (hA : 0 < A.card)
    (α₀ d θ : ℝ) (hα₀ : 0 < α₀) (hd0 : 0 < d) (hd1 : d < 1) (hθ : 0 < θ) :
    (∑ x ∈ A, ktProb c A x = 1 ∧ ∀ x ∈ A, 0 < ktProb c A x) ∧
    (∑ x ∈ A, dirProb α₀ c A x = 1 ∧ ∀ x ∈ A, 0 < dirProb α₀ c A x) ∧
    (∑ x ∈ A, ppmcProb c A x = 1 ∧ ∀ x ∈ A, 0 < ppmcProb c A x) ∧
    (∑ x ∈ A, hpypProb d θ c A x = 1 ∧ ∀ x ∈ A, 0 < hpypProb d θ c A x) ∧
    (∑ x ∈ A, hpypExclProb d θ c A x = 1 ∧ ∀ x ∈ A, 0 < hpypExclProb d θ c A x) ∧
    (∀ V : Finset α, A ⊂ V →
      ∑ x ∈ A, ktProb c V x < 1 ∧
      ∑ x ∈ A, dirProb α₀ c V x < 1 ∧
      ∑ x ∈ A, ppmcProb c V x < 1 ∧
      ∑ x ∈ A, hpypProb d θ c V x < 1 ∧
      ∑ x ∈ A, hpypExclProb d θ c V x < 1 ∧
      ∑ x ∈ A, dirProb α₀ c V x =
        ((activeTotalCount c A : ℝ) + α₀ * ((A.card : ℝ) / (V.card : ℝ))) /
          ((activeTotalCount c A : ℝ) + (∑ y ∈ V \ A, (c y : ℝ)) + α₀)) := by
  obtain ⟨hkt, hdir, hppmc, hhpyp, hexcl⟩ :=
    five_smoothers_conservation_and_pos c A hA α₀ d θ hα₀ hd0 hd1 hθ
  refine ⟨hkt, hdir, hppmc, hhpyp, hexcl, ?_⟩
  intro V hAV
  have hV : 0 < V.card := lt_trans hA (Finset.card_lt_card hAV)
  obtain ⟨⟨hktV, hktP⟩, ⟨hdirV, hdirP⟩, ⟨hppmcV, hppmcP⟩, ⟨hhpypV, hhpypP⟩, ⟨hexclV, hexclP⟩⟩ :=
    five_smoothers_conservation_and_pos c V hV α₀ d θ hα₀ hd0 hd1 hθ
  refine ⟨sum_ssubset_lt_one hAV _ hktV hktP,
    sum_ssubset_lt_one hAV _ hdirV hdirP,
    sum_ssubset_lt_one hAV _ hppmcV hppmcP,
    sum_ssubset_lt_one hAV _ hhpypV hhpypP,
    sum_ssubset_lt_one hAV _ hexclV hexclP, ?_⟩
  unfold dirProb
  rw [← Finset.sum_div, Finset.sum_add_distrib, Finset.sum_const, nsmul_eq_mul]
  have hcnA : ∑ x ∈ A, (c x : ℝ) = (activeTotalCount c A : ℝ) := by simp [activeTotalCount]
  have hcnV : (activeTotalCount c V : ℝ) = (activeTotalCount c A : ℝ) + ∑ y ∈ V \ A, (c y : ℝ) := by
    have hsplit : (∑ y ∈ V \ A, (c y : ℝ)) + (∑ x ∈ A, (c x : ℝ)) = ∑ x ∈ V, (c x : ℝ) :=
      Finset.sum_sdiff hAV.subset
    have hVsum : (activeTotalCount c V : ℝ) = ∑ x ∈ V, (c x : ℝ) := by simp [activeTotalCount]
    rw [hVsum, ← hsplit, hcnA]; ring
  rw [hcnA, hcnV]
  congr 1
  ring

theorem thm_W3_5B_2_dirichlet_vs_hpyp_novel_regret_separation
    {α : Type*} [DecidableEq α] (d θ : ℝ) (hd0 : 0 < d) (hd1 : d < 1) (hθ : 0 < θ) :
    (∀ (c : α → ℕ) (A : Finset α) (x : α),
      0 < A.card → x ∈ A → c x = 0 → 1 ≤ (activeSeenTypes c A).card →
      -Real.log (dirProb θ c A x) - (-Real.log (hpypProb d θ c A x)) =
        Real.log (1 + d * ((activeSeenTypes c A).card : ℝ) / θ) ∧
      0 < Real.log (1 + d * ((activeSeenTypes c A).card : ℝ) / θ)) ∧
    (∀ K : ℕ, 2 ≤ K →
      ((K - K / 2 : ℕ) : ℝ) * Real.log (1 + d * ((K / 2 : ℕ) : ℝ) / θ) ≤
        ∑ u ∈ Finset.Ico 1 K, Real.log (1 + d * (u : ℝ) / θ) ∧
      ((K - 1 : ℕ) : ℝ) * Real.log (1 + d / θ) ≤
        ∑ u ∈ Finset.Ico 1 K, Real.log (1 + d * (u : ℝ) / θ)) := by
  have _ := hd1
  constructor
  · intro c A x hA _hx hcx hu1
    have hM_pos : (0 : ℝ) < (A.card : ℝ) := Nat.cast_pos.mpr hA
    have hden_pos : (0 : ℝ) < (activeTotalCount c A : ℝ) + θ := by positivity
    have hu_pos : (0 : ℝ) < ((activeSeenTypes c A).card : ℝ) := Nat.cast_pos.mpr (by omega)
    have hdir : dirProb θ c A x = (θ / (A.card : ℝ)) / ((activeTotalCount c A : ℝ) + θ) := by
      simp [dirProb, hcx]
    have hhpyp : hpypProb d θ c A x =
        ((θ + d * ((activeSeenTypes c A).card : ℝ)) / (A.card : ℝ)) /
          ((activeTotalCount c A : ℝ) + θ) := by
      simp [hpypProb, hcx]
    have hdir_pos : 0 < dirProb θ c A x := by rw [hdir]; positivity
    have hhpyp_pos : 0 < hpypProb d θ c A x := by rw [hhpyp]; positivity
    have hratio : hpypProb d θ c A x / dirProb θ c A x =
        1 + d * ((activeSeenTypes c A).card : ℝ) / θ := by
      rw [hdir, hhpyp]
      have hMne : (A.card : ℝ) ≠ 0 := ne_of_gt hM_pos
      have hdne : (activeTotalCount c A : ℝ) + θ ≠ 0 := ne_of_gt hden_pos
      have hθne : θ ≠ 0 := ne_of_gt hθ
      field_simp
    have hlog_eq : -Real.log (dirProb θ c A x) - (-Real.log (hpypProb d θ c A x)) =
        Real.log (hpypProb d θ c A x / dirProb θ c A x) := by
      rw [Real.log_div (ne_of_gt hhpyp_pos) (ne_of_gt hdir_pos)]; ring
    rw [hlog_eq, hratio]
    refine ⟨rfl, Real.log_pos ?_⟩
    have : 0 < d * ((activeSeenTypes c A).card : ℝ) / θ := by positivity
    linarith
  · intro K hK
    have hterm_nn : ∀ u : ℕ, 0 ≤ Real.log (1 + d * (u : ℝ) / θ) := by
      intro u
      have hnonneg : 0 ≤ d * (u : ℝ) / θ := by positivity
      exact Real.log_nonneg (by linarith)
    constructor
    · have hsub : Finset.Ico (K / 2) K ⊆ Finset.Ico 1 K := by
        intro u hu
        rw [Finset.mem_Ico] at hu ⊢
        omega
      calc ((K - K / 2 : ℕ) : ℝ) * Real.log (1 + d * ((K / 2 : ℕ) : ℝ) / θ)
          = ∑ _u ∈ Finset.Ico (K / 2) K, Real.log (1 + d * ((K / 2 : ℕ) : ℝ) / θ) := by
            rw [Finset.sum_const, Nat.card_Ico, nsmul_eq_mul]
        _ ≤ ∑ u ∈ Finset.Ico (K / 2) K, Real.log (1 + d * (u : ℝ) / θ) := by
            apply Finset.sum_le_sum
            intro u hu
            have hu_ge : (K / 2 : ℕ) ≤ u := (Finset.mem_Ico.mp hu).1
            apply Real.log_le_log (by positivity)
            have : ((K / 2 : ℕ) : ℝ) ≤ (u : ℝ) := Nat.cast_le.mpr hu_ge
            have : d * ((K / 2 : ℕ) : ℝ) / θ ≤ d * (u : ℝ) / θ := by gcongr
            linarith
        _ ≤ ∑ u ∈ Finset.Ico 1 K, Real.log (1 + d * (u : ℝ) / θ) :=
            Finset.sum_le_sum_of_subset_of_nonneg hsub (fun u _ _ => hterm_nn u)
    · calc ((K - 1 : ℕ) : ℝ) * Real.log (1 + d / θ)
          = ∑ _u ∈ Finset.Ico 1 K, Real.log (1 + d / θ) := by
            rw [Finset.sum_const, Nat.card_Ico, nsmul_eq_mul]
        _ ≤ ∑ u ∈ Finset.Ico 1 K, Real.log (1 + d * (u : ℝ) / θ) := by
            apply Finset.sum_le_sum
            intro u hu
            have hu1 : 1 ≤ u := (Finset.mem_Ico.mp hu).1
            apply Real.log_le_log (by positivity)
            have : (1 : ℝ) ≤ (u : ℝ) := Nat.one_le_cast.mpr hu1
            have : d / θ ≤ d * (u : ℝ) / θ := by
              rw [div_le_div_iff_of_pos_right hθ]; nlinarith
            linarith

theorem thm_W3_5B_3_hpyp_vs_ppmc_heavy_hitter_and_escape_ceiling :
    (∀ d θ n u cx : ℝ, 0 < d → d < 1 → 0 < θ → 0 < n → 0 < u → 0 < cx →
      (cx / (n + u) < (cx - d) / (n + θ) ↔ d * (n + u) < cx * (u - θ))) ∧
    (∀ {α : Type*} [DecidableEq α] (d θ : ℝ) (c : α → ℕ) (A : Finset α) (x : α),
      0 < d → d < 1 → 0 < θ → 0 < A.card → x ∈ A → 0 < c x →
      (activeSeenTypes c A).card < A.card →
      d * ((activeTotalCount c A : ℝ) + ((activeSeenTypes c A).card : ℝ)) <
        (c x : ℝ) * (((activeSeenTypes c A).card : ℝ) - θ) →
      ppmcProb c A x < hpypProb d θ c A x) ∧
    (∀ {α : Type*} [DecidableEq α] (d θ : ℝ) (c : α → ℕ) (A : Finset α),
      0 < d → d < 1 → 0 < θ → 0 < activeTotalCount c A →
      (activeSeenTypes c A).card < A.card →
      ∑ x ∈ A.filter (fun x => c x = 0), ppmcProb c A x =
        ppmcEscape (activeTotalCount c A : ℝ) ((activeSeenTypes c A).card : ℝ) ∧
      ∑ x ∈ A.filter (fun x => c x = 0), hpypExclProb d θ c A x =
        hpypEscape d θ (activeTotalCount c A : ℝ) ((activeSeenTypes c A).card : ℝ)) ∧
    (∀ {α : Type*} [DecidableEq α] (c : α → ℕ) (A : Finset α),
      (activeSeenTypes c A).card ≤ activeTotalCount c A) ∧
    (∀ n u : ℝ, 0 < u → u ≤ n → ppmcEscape n u ≤ (1 / 2 : ℝ)) ∧
    (∀ d θ u : ℝ, (1 / 2 : ℝ) < d → d < 1 → 0 < θ → 0 < u →
      ppmcEscape u u = (1 / 2 : ℝ) ∧ (1 / 2 : ℝ) < d ∧ d < hpypEscape d θ u u) ∧
    (∀ p : ℝ, (1 / 2 : ℝ) < p → p < 1 → 0 < binaryKL p (1 / 2 : ℝ)) ∧
    (4 / 100 : ℝ) < binaryKL (13 / 20 : ℝ) (1 / 2 : ℝ) := by
  have hiff : ∀ d θ n u cx : ℝ, 0 < d → d < 1 → 0 < θ → 0 < n → 0 < u → 0 < cx →
      (cx / (n + u) < (cx - d) / (n + θ) ↔ d * (n + u) < cx * (u - θ)) := by
    intro d θ n u cx _ _ hθ hn hu _
    rw [div_lt_div_iff₀ (by linarith) (by linarith)]
    constructor <;> intro h <;> linarith
  refine ⟨hiff, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro α _ d θ c A x hd0 hd1 hθ hA hx hcx huM hcond
    have hn_pos : 0 < activeTotalCount c A := by
      unfold activeTotalCount
      exact lt_of_lt_of_le hcx (Finset.single_le_sum (fun _ _ => Nat.zero_le _) hx)
    have hu_pos : 0 < (activeSeenTypes c A).card :=
      Finset.card_pos.mpr ⟨x, Finset.mem_filter.mpr ⟨hx, hcx⟩⟩
    have hppmc : ppmcProb c A x =
        (c x : ℝ) / ((activeTotalCount c A : ℝ) + ((activeSeenTypes c A).card : ℝ)) := by
      unfold ppmcProb
      simp only [ne_of_gt hn_pos, ne_of_lt huM, hcx, ↓reduceIte]
    have h1 : ppmcProb c A x < ((c x : ℝ) - d) / ((activeTotalCount c A : ℝ) + θ) := by
      rw [hppmc]
      exact (hiff d θ _ _ _ hd0 hd1 hθ (Nat.cast_pos.mpr hn_pos)
        (Nat.cast_pos.mpr hu_pos) (Nat.cast_pos.mpr hcx)).mpr hcond
    have h2 : ((c x : ℝ) - d) / ((activeTotalCount c A : ℝ) + θ) < hpypProb d θ c A x := by
      unfold hpypProb
      simp only [hcx, ↓reduceIte]
      have hM : (0 : ℝ) < (A.card : ℝ) := Nat.cast_pos.mpr hA
      have hbase : (0 : ℝ) < (θ + d * ((activeSeenTypes c A).card : ℝ)) / (A.card : ℝ) := by
        positivity
      exact div_lt_div_of_pos_right (by linarith) (by positivity)
    exact lt_trans h1 h2
  · intro α _ d θ c A _ _ _ hn_pos huM
    have hMu_pos : (0 : ℝ) < (A.card : ℝ) - ((activeSeenTypes c A).card : ℝ) := by
      have : ((activeSeenTypes c A).card : ℝ) < (A.card : ℝ) := Nat.cast_lt.mpr huM
      linarith
    have hcard := filter_zero_card_real c A
    constructor
    · have hcongr : ∑ x ∈ A.filter (fun x => c x = 0), ppmcProb c A x =
          ∑ _x ∈ A.filter (fun x => c x = 0),
            ppmcEscape (activeTotalCount c A : ℝ) ((activeSeenTypes c A).card : ℝ) /
              ((A.card : ℝ) - ((activeSeenTypes c A).card : ℝ)) := by
        apply Finset.sum_congr rfl
        intro x hx
        have hcx : c x = 0 := (Finset.mem_filter.mp hx).2
        unfold ppmcProb ppmcEscape
        simp only [ne_of_gt hn_pos, ne_of_lt huM, hcx, lt_self_iff_false, ↓reduceIte]
      rw [hcongr, Finset.sum_const, nsmul_eq_mul, hcard, mul_div_cancel₀ _ (ne_of_gt hMu_pos)]
    · have hcongr : ∑ x ∈ A.filter (fun x => c x = 0), hpypExclProb d θ c A x =
          ∑ _x ∈ A.filter (fun x => c x = 0),
            hpypEscape d θ (activeTotalCount c A : ℝ) ((activeSeenTypes c A).card : ℝ) /
              ((A.card : ℝ) - ((activeSeenTypes c A).card : ℝ)) := by
        apply Finset.sum_congr rfl
        intro x hx
        have hcx : c x = 0 := (Finset.mem_filter.mp hx).2
        unfold hpypExclProb hpypEscape
        simp only [ne_of_gt hn_pos, ne_of_lt huM, hcx, lt_self_iff_false, ↓reduceIte]
      rw [hcongr, Finset.sum_const, nsmul_eq_mul, hcard, mul_div_cancel₀ _ (ne_of_gt hMu_pos)]
  · intro α _ c A
    rw [← activeTotalCount_eq_sum_seen c A]
    calc (activeSeenTypes c A).card
        = ∑ _x ∈ activeSeenTypes c A, 1 := by simp
      _ ≤ ∑ x ∈ activeSeenTypes c A, c x :=
          Finset.sum_le_sum (fun x hx => (Finset.mem_filter.mp hx).2)
  · intro n u hu hun
    unfold ppmcEscape
    rw [div_le_iff₀ (by linarith)]
    linarith
  · intro d θ u hd12 hd1 hθ hu
    refine ⟨?_, hd12, ?_⟩
    · unfold ppmcEscape
      have hne : u + u ≠ 0 := by linarith
      field_simp; ring
    · unfold hpypEscape
      rw [lt_div_iff₀ (by linarith)]
      nlinarith
  · intro p hp12 hp1
    unfold binaryKL
    have h1p : 0 < 1 - p := by linarith
    have hp : 0 < p := by linarith
    -- Strict Gibbs inequality via log x < x - 1 for x ≠ 1 applied to x = (1/2)/p and x = (1/2)/(1-p)
    have h1 : Real.log ((1 / 2 : ℝ) / p) < (1 / 2 : ℝ) / p - 1 := by
      apply Real.log_lt_sub_one_of_pos (by positivity)
      intro heq
      have : (1 / 2 : ℝ) = p := (div_eq_one_iff_eq (ne_of_gt hp)).mp heq
      linarith
    have h2 : Real.log ((1 / 2 : ℝ) / (1 - p)) < (1 / 2 : ℝ) / (1 - p) - 1 := by
      apply Real.log_lt_sub_one_of_pos (by positivity)
      intro heq
      have : (1 / 2 : ℝ) = 1 - p := (div_eq_one_iff_eq (ne_of_gt h1p)).mp heq
      linarith
    have hneg1 : Real.log (p / (1 / 2 : ℝ)) = -Real.log ((1 / 2 : ℝ) / p) := by
      rw [← Real.log_inv, inv_div]
    have hneg2 : Real.log ((1 - p) / (1 / 2 : ℝ)) = -Real.log ((1 / 2 : ℝ) / (1 - p)) := by
      rw [← Real.log_inv, inv_div]
    have hhalf : (1 - 1 / 2 : ℝ) = 1 / 2 := by norm_num
    rw [hhalf, hneg1, hneg2]
    have hm1 := mul_lt_mul_of_pos_left h1 hp
    have hm2 := mul_lt_mul_of_pos_left h2 h1p
    have hc1 : p * ((1 / 2 : ℝ) / p - 1) = 1 / 2 - p := by field_simp
    have hc2 : (1 - p) * ((1 / 2 : ℝ) / (1 - p) - 1) = 1 / 2 - (1 - p) := by field_simp
    linarith
  · unfold binaryKL
    have hhalf : (1 - 1 / 2 : ℝ) = 1 / 2 := by norm_num
    rw [hhalf]
    have hrewrite : (13 / 20 : ℝ) * Real.log ((13 / 20 : ℝ) / (1 / 2 : ℝ)) +
        (1 - 13 / 20 : ℝ) * Real.log ((1 - 13 / 20 : ℝ) / (1 / 2 : ℝ)) =
        Real.log (((13 / 10 : ℝ) ^ 13) * ((7 / 10 : ℝ) ^ 7)) / 20 := by
      rw [Real.log_mul (by positivity) (by positivity), Real.log_pow, Real.log_pow]
      norm_num; ring
    rw [hrewrite, lt_div_iff₀ (by norm_num : (0 : ℝ) < 20)]
    rw [← Real.exp_lt_exp, Real.exp_log (by positivity)]
    have h15 : Real.exp (1 / 5 : ℝ) ≤ 5 / 4 := by
      have h := Real.add_one_le_exp (-(1 / 5 : ℝ))
      rw [Real.exp_neg] at h
      have hpos : (0 : ℝ) < Real.exp (1 / 5 : ℝ) := Real.exp_pos _
      have h45 : (4 / 5 : ℝ) ≤ (Real.exp (1 / 5 : ℝ))⁻¹ := by linarith
      have hmul := mul_le_mul_of_nonneg_right h45 (le_of_lt hpos)
      rw [inv_mul_cancel₀ (ne_of_gt hpos)] at hmul
      linarith
    have hpow : Real.exp ((4 / 100 : ℝ) * 20) = (Real.exp (1 / 5 : ℝ)) ^ 4 := by
      rw [← Real.exp_nat_mul]; congr 1; norm_num
    rw [hpow]
    have h4 : (Real.exp (1 / 5 : ℝ)) ^ 4 ≤ (5 / 4 : ℝ) ^ 4 :=
      pow_le_pow_left₀ (le_of_lt (Real.exp_pos _)) h15 4
    exact lt_of_le_of_lt h4 (by norm_num)

theorem thm_W3_5B_4_sparse_escape_crossover_64_kt_vs_hpyp :
    (∀ {α : Type*} [DecidableEq α] (d θ : ℝ) (c : α → ℕ) (A : Finset α),
      0 < A.card → 0 < θ →
      ∑ x ∈ A.filter (fun x => c x = 0), ktProb c A x =
        ktEscape (activeTotalCount c A : ℝ) ((activeSeenTypes c A).card : ℝ) (A.card : ℝ) ∧
      ∑ x ∈ A.filter (fun x => c x = 0), hpypProb d θ c A x =
        hpypInterpUnseen d θ (activeTotalCount c A : ℝ) ((activeSeenTypes c A).card : ℝ)
          (A.card : ℝ)) ∧
    (∀ d θ n u M : ℝ, 0 < d → d < 1 → 0 < θ → 0 ≤ u → d * u < n → u ≤ M →
      (hpypEscape d θ n u < ktEscape n u M ↔ escapeCrossoverM d θ n u < M)) ∧
    (∀ d θ n u M : ℝ, 0 < d → d < 1 → 0 < θ → 0 ≤ u → d * u < n → u < M →
      (hpypInterpUnseen d θ n u M < ktEscape n u M ↔ escapeCrossoverMInterp d θ n u < M) ∧
      (0 < u → escapeCrossoverMInterp d θ n u < escapeCrossoverM d θ n u)) ∧
    (∀ n M : ℝ, 0 < n → 0 < M → ((1 / 2 : ℝ) < (M / 2) / (n + M / 2) ↔ 2 * n < M)) ∧
    ((64 : ℝ) < escapeCrossoverM (13 / 20 : ℝ) (1 / 2 : ℝ) 35 18 ∧
      escapeCrossoverM (13 / 20 : ℝ) (1 / 2 : ℝ) 35 18 < (65 : ℝ) ∧
      ktEscape 35 18 64 < hpypEscape (13 / 20 : ℝ) (1 / 2 : ℝ) 35 18 ∧
      hpypEscape (13 / 20 : ℝ) (1 / 2 : ℝ) 35 18 < ktEscape 35 18 65 ∧
      (36 : ℝ) < escapeCrossoverMInterp (13 / 20 : ℝ) (1 / 2 : ℝ) 35 18 ∧
      escapeCrossoverMInterp (13 / 20 : ℝ) (1 / 2 : ℝ) 35 18 < (37 : ℝ) ∧
      (64 : ℝ) < escapeCrossoverMInterp (13 / 20 : ℝ) (1 / 2 : ℝ) 40 27 ∧
      escapeCrossoverMInterp (13 / 20 : ℝ) (1 / 2 : ℝ) 40 27 < (65 : ℝ) ∧
      ktEscape 40 27 64 < hpypInterpUnseen (13 / 20 : ℝ) (1 / 2 : ℝ) 40 27 64 ∧
      hpypInterpUnseen (13 / 20 : ℝ) (1 / 2 : ℝ) 40 27 65 < ktEscape 40 27 65) ∧
    (∀ {α : Type*} [DecidableEq α] (d θ : ℝ) (c : α → ℕ) (A : Finset α) (x : α),
      0 < d → d < 1 → 0 < θ → 0 < A.card → x ∈ A → 0 < c x →
      ((c x : ℝ) - d) / ((activeTotalCount c A : ℝ) + θ) < hpypProb d θ c A x ∧
      Real.log (((c x : ℝ) - d) / ((activeTotalCount c A : ℝ) + θ)) -
        Real.log (((c x : ℝ) + 1 / 2) / ((activeTotalCount c A : ℝ) + (A.card : ℝ) / 2)) <
        (-Real.log (ktProb c A x)) - (-Real.log (hpypProb d θ c A x)) ∧
      (-Real.log (ktProb c A x)) - (-Real.log (hpypProb d θ c A x)) ≤
        Real.log ((2 * (activeTotalCount c A : ℝ) + (A.card : ℝ)) / (2 * (c x : ℝ) + 1))) ∧
    (∀ d θ n cx : ℝ, 0 < d → d < 1 → 0 < θ → 1 ≤ cx → cx ≤ n →
      (∀ M : ℝ, 1 ≤ M →
        Real.log ((cx - d) / (n + θ)) - Real.log ((cx + 1 / 2) / (n + M / 2)) =
          Real.log (((cx - d) * (2 * n + M)) / ((2 * cx + 1) * (n + θ)))) ∧
      (∀ R : ℝ, ∃ M₀ : ℝ, 1 ≤ M₀ ∧ ∀ M : ℝ, M₀ ≤ M →
        R < Real.log ((cx - d) / (n + θ)) - Real.log ((cx + 1 / 2) / (n + M / 2)))) := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro α _ d θ c A hA hθ
    have hM_pos : (0 : ℝ) < (A.card : ℝ) := Nat.cast_pos.mpr hA
    have hcard := filter_zero_card_real c A
    constructor
    · have hcongr : ∑ x ∈ A.filter (fun x => c x = 0), ktProb c A x =
          ∑ _x ∈ A.filter (fun x => c x = 0),
            (1 / 2 : ℝ) / ((activeTotalCount c A : ℝ) + (A.card : ℝ) / 2) := by
        apply Finset.sum_congr rfl
        intro x hx
        have hcx : c x = 0 := (Finset.mem_filter.mp hx).2
        unfold ktProb; simp [hcx]
      rw [hcongr, Finset.sum_const, nsmul_eq_mul, hcard]
      unfold ktEscape
      have hden1 : (activeTotalCount c A : ℝ) + (A.card : ℝ) / 2 ≠ 0 := by positivity
      have hden2 : 2 * (activeTotalCount c A : ℝ) + (A.card : ℝ) ≠ 0 := by positivity
      field_simp
    · have hcongr : ∑ x ∈ A.filter (fun x => c x = 0), hpypProb d θ c A x =
          ∑ _x ∈ A.filter (fun x => c x = 0),
            ((θ + d * ((activeSeenTypes c A).card : ℝ)) / (A.card : ℝ)) /
              ((activeTotalCount c A : ℝ) + θ) := by
        apply Finset.sum_congr rfl
        intro x hx
        have hcx : c x = 0 := (Finset.mem_filter.mp hx).2
        unfold hpypProb; simp [hcx]
      rw [hcongr, Finset.sum_const, nsmul_eq_mul, hcard]
      unfold hpypInterpUnseen hpypEscape
      have hMne : (A.card : ℝ) ≠ 0 := ne_of_gt hM_pos
      have hden : (activeTotalCount c A : ℝ) + θ ≠ 0 := by positivity
      field_simp
  · intro d θ n u M hd0 _ hθ hu hndu huM
    have hn_pos : 0 < n := by nlinarith
    have h2nM : 0 < 2 * n + M := by linarith
    have hnt : 0 < n + θ := by linarith
    have hdiff : 0 < n - d * u := by linarith
    unfold hpypEscape ktEscape escapeCrossoverM
    rw [div_lt_div_iff₀ hnt h2nM, div_lt_iff₀ hdiff]
    constructor <;> intro h <;> nlinarith
  · intro d θ n u M hd0 _ hθ hu hndu huM
    have hn_pos : 0 < n := by nlinarith
    have hM_pos : 0 < M := by linarith
    have hMu_pos : 0 < M - u := by linarith
    have h2nM : 0 < 2 * n + M := by linarith
    have hnt : 0 < n + θ := by linarith
    have hdiff : 0 < n - d * u := by linarith
    constructor
    · unfold hpypInterpUnseen hpypEscape ktEscape escapeCrossoverMInterp
      have hlhs : (M - u) / M * ((θ + d * u) / (n + θ)) =
          (M - u) * ((θ + d * u) / (M * (n + θ))) := by
        have hMne : M ≠ 0 := ne_of_gt hM_pos
        have hntne : n + θ ≠ 0 := ne_of_gt hnt
        field_simp
      have hrhs : (M - u) / (2 * n + M) = (M - u) * (1 / (2 * n + M)) := by ring
      rw [hlhs, hrhs, mul_lt_mul_iff_right₀ hMu_pos, div_lt_div_iff₀ (mul_pos hM_pos hnt) h2nM,
        div_lt_iff₀ hdiff]
      constructor <;> intro h <;> nlinarith
    · intro hu_pos
      unfold escapeCrossoverMInterp escapeCrossoverM
      apply div_lt_div_of_pos_right _ hdiff
      nlinarith
  · intro n M hn hM
    rw [lt_div_iff₀ (by linarith)]
    constructor <;> intro h <;> linarith
  · unfold escapeCrossoverM escapeCrossoverMInterp ktEscape hpypInterpUnseen hpypEscape
    norm_num
  · intro α _ d θ c A x hd0 hd1 hθ hA hx hcx
    have hM_pos : (0 : ℝ) < (A.card : ℝ) := Nat.cast_pos.mpr hA
    have hnt : (0 : ℝ) < (activeTotalCount c A : ℝ) + θ := by positivity
    have hcx1 : (1 : ℝ) ≤ (c x : ℝ) := by exact_mod_cast hcx
    have hlb_pos : 0 < ((c x : ℝ) - d) / ((activeTotalCount c A : ℝ) + θ) :=
      div_pos (by linarith) hnt
    have hlt : ((c x : ℝ) - d) / ((activeTotalCount c A : ℝ) + θ) < hpypProb d θ c A x := by
      unfold hpypProb
      simp only [hcx, ↓reduceIte]
      have hbase : (0 : ℝ) < (θ + d * ((activeSeenTypes c A).card : ℝ)) / (A.card : ℝ) := by
        positivity
      exact div_lt_div_of_pos_right (by linarith) hnt
    have hlog : Real.log (((c x : ℝ) - d) / ((activeTotalCount c A : ℝ) + θ)) <
        Real.log (hpypProb d θ c A x) := Real.log_lt_log hlb_pos hlt
    have hkt : ktProb c A x =
        ((c x : ℝ) + 1 / 2) / ((activeTotalCount c A : ℝ) + (A.card : ℝ) / 2) := rfl
    refine ⟨hlt, by rw [hkt]; linarith, ?_⟩
    have ⟨hhpyp_sum, hhpyp_pos⟩ :=
      (five_smoothers_conservation_and_pos c A hA 1 d θ (by norm_num) hd0 hd1 hθ).2.2.2.1
    have hhpyp_le1 : hpypProb d θ c A x ≤ 1 := by
      rw [← hhpyp_sum]
      exact Finset.single_le_sum (fun y hy => le_of_lt (hhpyp_pos y hy)) hx
    have hlog_hpyp_le0 : Real.log (hpypProb d θ c A x) ≤ 0 :=
      Real.log_nonpos (le_of_lt (hhpyp_pos x hx)) hhpyp_le1
    have hneg_kt : -Real.log (ktProb c A x) =
        Real.log ((2 * (activeTotalCount c A : ℝ) + (A.card : ℝ)) / (2 * (c x : ℝ) + 1)) := by
      rw [← Real.log_inv]
      congr 1
      unfold ktProb
      have h1 : (c x : ℝ) + 1 / 2 ≠ 0 := by positivity
      have h2 : 2 * (c x : ℝ) + 1 ≠ 0 := by positivity
      have h3 : (activeTotalCount c A : ℝ) + (A.card : ℝ) / 2 ≠ 0 := by positivity
      field_simp
    linarith
  · intro d θ n cx hd0 hd1 hθ hcx hcxn
    have heq : ∀ M : ℝ, 1 ≤ M →
        Real.log ((cx - d) / (n + θ)) - Real.log ((cx + 1 / 2) / (n + M / 2)) =
          Real.log (((cx - d) * (2 * n + M)) / ((2 * cx + 1) * (n + θ))) := by
      intro M hM
      have h1 : 0 < (cx - d) / (n + θ) := div_pos (by linarith) (by linarith)
      have h2 : 0 < (cx + 1 / 2) / (n + M / 2) := div_pos (by linarith) (by linarith)
      rw [← Real.log_div (ne_of_gt h1) (ne_of_gt h2)]
      congr 1
      have ha : n + θ ≠ 0 := by linarith
      have hb : n + M / 2 ≠ 0 := by linarith
      have hc : 2 * cx + 1 ≠ 0 := by linarith
      field_simp
    refine ⟨heq, ?_⟩
    intro R
    set C : ℝ := ((2 * cx + 1) * (n + θ)) / (cx - d)
    have hC_pos : 0 < C := div_pos (by nlinarith) (by linarith)
    refine ⟨max 1 (Real.exp R * C + 1), le_max_left _ _, ?_⟩
    intro M hM
    have hM1 : 1 ≤ M := le_trans (le_max_left _ _) hM
    have hM2 : Real.exp R * C < M := lt_of_lt_of_le (by linarith) (le_trans (le_max_right _ _) hM)
    rw [heq M hM1]
    have harg : Real.exp R < ((cx - d) * (2 * n + M)) / ((2 * cx + 1) * (n + θ)) := by
      rw [lt_div_iff₀ (by nlinarith : 0 < (2 * cx + 1) * (n + θ))]
      have hmul := mul_lt_mul_of_pos_left hM2 (by linarith : 0 < cx - d)
      have hsimp : (cx - d) * (Real.exp R * C) = Real.exp R * ((2 * cx + 1) * (n + θ)) := by
        have hcd : cx - d ≠ 0 := by linarith
        simp only [C]
        field_simp [hcd]
      nlinarith
    rw [← Real.log_exp R]
    exact Real.log_lt_log (Real.exp_pos R) harg

/-! =========================================================================
    GROUP 4 (`W3-9B`): Quantized DeltaNet `Γ_c`, Scale-State Feedback & KKT `b_h*`
    ========================================================================= -/

private lemma round_int_add_small (m : ℤ) (δ : ℝ) (hδ : |δ| < 1 / 2) :
    round ((m : ℝ) + δ) = m := by
  rw [round_eq, Int.floor_eq_iff]
  have h1 := (abs_lt.mp hδ).1
  have h2 := (abs_lt.mp hδ).2
  constructor <;> linarith

private lemma widrow_term_le_geom (Γ : ℝ) (k : ℕ) :
    (if k = 0 then (0 : ℝ) else (1 / (k : ℝ)) * Real.exp (-2 * Real.pi ^ 2 * (k : ℝ) ^ 2 * Γ ^ 2)) ≤
      (Real.exp (-2 * Real.pi ^ 2 * Γ ^ 2)) ^ k := by
  by_cases hk : k = 0
  · simp [hk]
  · simp only [hk, ↓reduceIte]
    have hk1 : (1 : ℝ) ≤ (k : ℝ) := Nat.one_le_cast.mpr (Nat.pos_of_ne_zero hk)
    have hinv : (1 : ℝ) / (k : ℝ) ≤ 1 := div_le_one_of_le₀ hk1 (by linarith)
    have hsq : (k : ℝ) ≤ (k : ℝ) ^ 2 := by nlinarith
    have hexp_le : Real.exp (-2 * Real.pi ^ 2 * (k : ℝ) ^ 2 * Γ ^ 2) ≤
        (Real.exp (-2 * Real.pi ^ 2 * Γ ^ 2)) ^ k := by
      rw [← Real.exp_nat_mul]
      apply Real.exp_le_exp.mpr
      have hfac : 0 ≤ 2 * Real.pi ^ 2 * Γ ^ 2 := by positivity
      nlinarith
    calc (1 / (k : ℝ)) * Real.exp (-2 * Real.pi ^ 2 * (k : ℝ) ^ 2 * Γ ^ 2)
        ≤ 1 * Real.exp (-2 * Real.pi ^ 2 * (k : ℝ) ^ 2 * Γ ^ 2) :=
          mul_le_mul_of_nonneg_right hinv (le_of_lt (Real.exp_pos _))
      _ = Real.exp (-2 * Real.pi ^ 2 * (k : ℝ) ^ 2 * Γ ^ 2) := one_mul _
      _ ≤ (Real.exp (-2 * Real.pi ^ 2 * Γ ^ 2)) ^ k := hexp_le

private lemma widrow_summable (Γ : ℝ) (hΓ : 0 < Γ) :
    Summable (fun k : ℕ =>
      if k = 0 then (0 : ℝ) else (1 / (k : ℝ)) * Real.exp (-2 * Real.pi ^ 2 * (k : ℝ) ^ 2 * Γ ^ 2)) := by
  have hq0 : 0 ≤ Real.exp (-2 * Real.pi ^ 2 * Γ ^ 2) := le_of_lt (Real.exp_pos _)
  have hq1 : Real.exp (-2 * Real.pi ^ 2 * Γ ^ 2) < 1 := by
    rw [Real.exp_lt_one_iff]
    have : 0 < 2 * Real.pi ^ 2 * Γ ^ 2 := by positivity
    linarith
  exact Summable.of_nonneg_of_le
    (fun k => by split_ifs <;> positivity)
    (fun k => widrow_term_le_geom Γ k)
    (summable_geometric_of_lt_one hq0 hq1)

private lemma widrow_signed_term_norm_le (Γ u : ℝ) (k : ℕ) :
    ‖(if k = 0 then (0 : ℝ)
      else ((-1 : ℝ) ^ k / (k : ℝ)) * Real.sin (2 * Real.pi * (k : ℝ) * u) *
        Real.exp (-2 * Real.pi ^ 2 * (k : ℝ) ^ 2 * Γ ^ 2))‖ ≤
      (if k = 0 then (0 : ℝ)
        else (1 / (k : ℝ)) * Real.exp (-2 * Real.pi ^ 2 * (k : ℝ) ^ 2 * Γ ^ 2)) := by
  by_cases hk : k = 0
  · simp [hk]
  · simp only [hk, ↓reduceIte, Real.norm_eq_abs, abs_mul, abs_div, abs_pow, abs_neg, abs_one,
      one_pow, abs_of_pos (Real.exp_pos _)]
    have hk_pos : (0 : ℝ) < (k : ℝ) := Nat.cast_pos.mpr (Nat.pos_of_ne_zero hk)
    rw [abs_of_pos hk_pos]
    have hsin : |Real.sin (2 * Real.pi * (k : ℝ) * u)| ≤ 1 := Real.abs_sin_le_one _
    have h1 : 1 / (k : ℝ) * |Real.sin (2 * Real.pi * (k : ℝ) * u)| ≤ 1 / (k : ℝ) * 1 :=
      mul_le_mul_of_nonneg_left hsin (by positivity)
    rw [mul_one] at h1
    exact mul_le_mul_of_nonneg_right h1 (le_of_lt (Real.exp_pos _))

private lemma widrow_signed_summable_norm (Γ u : ℝ) (hΓ : 0 < Γ) :
    Summable (fun k : ℕ =>
      ‖(if k = 0 then (0 : ℝ)
        else ((-1 : ℝ) ^ k / (k : ℝ)) * Real.sin (2 * Real.pi * (k : ℝ) * u) *
          Real.exp (-2 * Real.pi ^ 2 * (k : ℝ) ^ 2 * Γ ^ 2))‖) :=
  Summable.of_nonneg_of_le (fun _ => norm_nonneg _)
    (widrow_signed_term_norm_le Γ u) (widrow_summable Γ hΓ)

theorem thm_W3_9B_1_deadzone_and_widrow_self_dither_threshold :
    (∀ (Δ u : ℝ) (m : ℤ), 0 < Δ → |u| < Δ / 2 →
      ∀ t : ℕ, quantDriftIter Δ u (Δ * (m : ℝ)) t = Δ * (m : ℝ)) ∧
    (∀ Γ : ℝ, 0 < Γ →
      0 < widrowBiasEnvelope Γ ∧
      widrowBiasEnvelope Γ ≤
        Real.exp (-2 * Real.pi ^ 2 * Γ ^ 2) /
          (Real.pi * (1 - Real.exp (-2 * Real.pi ^ 2 * Γ ^ 2))) ∧
      ∀ u : ℝ, |widrowSignedBias Γ u| ≤ widrowBiasEnvelope Γ) ∧
    (∀ Γ₁ Γ₂ : ℝ, 0 < Γ₁ → Γ₁ < Γ₂ → widrowBiasEnvelope Γ₂ < widrowBiasEnvelope Γ₁) ∧
    (∀ ε Γ : ℝ, 0 < ε → gammaCritSelfDither ε ≤ Γ → widrowBiasEnvelope Γ ≤ ε) ∧
    widrowBiasEnvelope (1 / 2 : ℝ) < (3 / 1000 : ℝ) ∧
    (1 / 10 : ℝ) < |widrowSignedBias (184 / 1000 : ℝ) (1 / 4 : ℝ)| ∧
    (1 / 10 : ℝ) < widrowBiasEnvelope (184 / 1000 : ℝ) := by
  have hub : ∀ Γ : ℝ, 0 < Γ →
      0 < widrowBiasEnvelope Γ ∧
      widrowBiasEnvelope Γ ≤
        Real.exp (-2 * Real.pi ^ 2 * Γ ^ 2) /
          (Real.pi * (1 - Real.exp (-2 * Real.pi ^ 2 * Γ ^ 2))) ∧
      ∀ u : ℝ, |widrowSignedBias Γ u| ≤ widrowBiasEnvelope Γ := by
    intro Γ hΓ
    set q : ℝ := Real.exp (-2 * Real.pi ^ 2 * Γ ^ 2)
    have hq0 : 0 < q := Real.exp_pos _
    have hq1 : q < 1 := by
      rw [Real.exp_lt_one_iff]
      have hpos : 0 < 2 * Real.pi ^ 2 * Γ ^ 2 := by positivity
      linarith
    have hs := widrow_summable Γ hΓ
    refine ⟨?_, ?_, ?_⟩
    · unfold widrowBiasEnvelope
      have h1_le : Real.exp (-2 * Real.pi ^ 2 * Γ ^ 2) ≤
          ∑' k : ℕ, (if k = 0 then (0 : ℝ)
            else (1 / (k : ℝ)) * Real.exp (-2 * Real.pi ^ 2 * (k : ℝ) ^ 2 * Γ ^ 2)) := by
        have hle := hs.le_tsum 1 (fun k _ => by split_ifs <;> positivity)
        simpa using hle
      exact mul_pos (by positivity) (lt_of_lt_of_le hq0 h1_le)
    · unfold widrowBiasEnvelope
      have hs_g : Summable (fun k : ℕ => if k = 0 then (0 : ℝ) else q ^ k) :=
        Summable.of_nonneg_of_le (fun k => by split_ifs <;> positivity)
          (fun k => by split_ifs <;> [exact pow_nonneg (le_of_lt hq0) k; exact le_refl _])
          (summable_geometric_of_lt_one (le_of_lt hq0) hq1)
      have htsum_le : (∑' k : ℕ,
            if k = 0 then (0 : ℝ)
            else (1 / (k : ℝ)) * Real.exp (-2 * Real.pi ^ 2 * (k : ℝ) ^ 2 * Γ ^ 2)) ≤
          ∑' k : ℕ, (if k = 0 then (0 : ℝ) else q ^ k) := by
        apply hs.tsum_le_tsum _ hs_g
        intro k
        by_cases hk : k = 0
        · simp [hk]
        · simp only [hk, ↓reduceIte]
          have hle := widrow_term_le_geom Γ k
          simpa [hk, q] using hle
      have hgeom_val : (∑' k : ℕ, (if k = 0 then (0 : ℝ) else q ^ k)) = q / (1 - q) := by
        have hfull := (summable_geometric_of_lt_one (le_of_lt hq0) hq1).tsum_eq_zero_add
        have hshift : (∑' k : ℕ, (if k = 0 then (0 : ℝ) else q ^ k)) = ∑' k : ℕ, q ^ (k + 1) := by
          rw [hs_g.tsum_eq_zero_add]
          simp
        rw [hshift]
        have hfull_val : ∑' k : ℕ, q ^ k = (1 - q)⁻¹ := tsum_geometric_of_lt_one (le_of_lt hq0) hq1
        have hsum_succ : ∑' k : ℕ, q ^ (k + 1) = (1 - q)⁻¹ - 1 := by
          rw [hfull_val] at hfull; simp at hfull; linarith
        rw [hsum_succ]
        have h1q : 1 - q ≠ 0 := by linarith
        field_simp; ring
      have hbound : (1 / Real.pi) * (q / (1 - q)) = q / (Real.pi * (1 - q)) := by
        have h1q : 1 - q ≠ 0 := by linarith
        have hpi : Real.pi ≠ 0 := ne_of_gt Real.pi_pos
        field_simp
      rw [← hbound]
      exact mul_le_mul_of_nonneg_left (le_trans htsum_le (le_of_eq hgeom_val)) (by positivity)
    · intro u
      unfold widrowSignedBias widrowBiasEnvelope
      rw [abs_mul, abs_neg, abs_of_pos (by positivity : (0 : ℝ) < 1 / Real.pi)]
      apply mul_le_mul_of_nonneg_left _ (by positivity)
      have hsn := widrow_signed_summable_norm Γ u hΓ
      have htri : |∑' k : ℕ,
            if k = 0 then (0 : ℝ)
            else ((-1 : ℝ) ^ k / (k : ℝ)) * Real.sin (2 * Real.pi * (k : ℝ) * u) *
              Real.exp (-2 * Real.pi ^ 2 * (k : ℝ) ^ 2 * Γ ^ 2)| ≤
          ∑' k : ℕ,
            ‖(if k = 0 then (0 : ℝ)
              else ((-1 : ℝ) ^ k / (k : ℝ)) * Real.sin (2 * Real.pi * (k : ℝ) * u) *
                Real.exp (-2 * Real.pi ^ 2 * (k : ℝ) ^ 2 * Γ ^ 2))‖ := by
        simpa only [Real.norm_eq_abs] using norm_tsum_le_tsum_norm hsn
      exact le_trans htri (hsn.tsum_le_tsum (widrow_signed_term_norm_le Γ u) hs)
  have hsigned_lb : (1 / 10 : ℝ) < |widrowSignedBias (184 / 1000 : ℝ) (1 / 4 : ℝ)| := by
    set Γ : ℝ := 184 / 1000
    set q : ℝ := Real.exp (-2 * Real.pi ^ 2 * Γ ^ 2)
    have hΓ : 0 < Γ := by norm_num [Γ]
    have hq0 : 0 < q := Real.exp_pos _
    have hpi_lo : (31415 / 10000 : ℝ) < Real.pi := by linarith [Real.pi_gt_d4]
    have hpi_hi : Real.pi < (31416 / 10000 : ℝ) := by linarith [Real.pi_lt_d4]
    have harg_lt : 2 * Real.pi ^ 2 * Γ ^ 2 < 7 / 10 := by
      simp only [Γ]; nlinarith [Real.pi_pos]
    have harg_gt : (66 / 100 : ℝ) < 2 * Real.pi ^ 2 * Γ ^ 2 := by
      simp only [Γ]; nlinarith [Real.pi_pos]
    have hexp_lb : (169 / 400 : ℝ) < q := by
      have h1 : (13 / 20 : ℝ) ≤ Real.exp (-(7 / 20 : ℝ)) := by
        linarith [Real.add_one_le_exp (-(7 / 20 : ℝ))]
      have h2 : (169 / 400 : ℝ) ≤ Real.exp (-(7 / 10 : ℝ)) := by
        have hsq : (13 / 20 : ℝ) ^ 2 ≤ (Real.exp (-(7 / 20 : ℝ))) ^ 2 :=
          pow_le_pow_left₀ (by norm_num) h1 2
        rw [← Real.exp_nat_mul] at hsq
        have heq : ((2 : ℕ) : ℝ) * (-(7 / 20 : ℝ)) = -(7 / 10 : ℝ) := by norm_num
        rw [heq] at hsq
        linarith [show (13 / 20 : ℝ) ^ 2 = 169 / 400 by norm_num]
      exact lt_of_le_of_lt h2 (Real.exp_lt_exp.mpr (by linarith))
    have hq_lt : q < 11 / 20 := by
      have h187 : (187 / 100 : ℝ) < Real.exp (66 / 100 : ℝ) := by
        have h := Real.sum_le_exp_of_nonneg (by norm_num : (0 : ℝ) ≤ 66 / 100) 3
        simp [Finset.sum_range_succ, Nat.factorial] at h
        linarith
      have hneg : q = (Real.exp (2 * Real.pi ^ 2 * Γ ^ 2))⁻¹ := by
        simp only [q, ← Real.exp_neg]; congr 1; ring
      have hinv : (Real.exp (2 * Real.pi ^ 2 * Γ ^ 2))⁻¹ < (187 / 100 : ℝ)⁻¹ :=
        inv_strictAnti₀ (by norm_num) (lt_trans h187 (Real.exp_lt_exp.mpr harg_gt))
      rw [hneg]
      linarith [show (187 / 100 : ℝ)⁻¹ < 11 / 20 by norm_num]
    have hq4_lt : q ^ 4 < 1 / 10 := by
      have h4 : q ^ 4 < (11 / 20 : ℝ) ^ 4 := pow_lt_pow_left₀ hq_lt (le_of_lt hq0) (by norm_num)
      linarith [show (11 / 20 : ℝ) ^ 4 < 1 / 10 by norm_num]
    set f : ℕ → ℝ := fun k =>
      if k = 0 then (0 : ℝ)
      else ((-1 : ℝ) ^ k / (k : ℝ)) * Real.sin (2 * Real.pi * (k : ℝ) * (1 / 4 : ℝ)) *
        Real.exp (-2 * Real.pi ^ 2 * (k : ℝ) ^ 2 * Γ ^ 2)
    have hsn : Summable (fun k => ‖f k‖) := widrow_signed_summable_norm Γ (1 / 4 : ℝ) hΓ
    have hs_f : Summable f := hsn.of_norm
    have hs_f1 : Summable (fun m => f (m + 1)) := hs_f.comp_injective Nat.succ_injective
    have hs_norm2 : Summable (fun m => ‖f (m + 2)‖) :=
      hsn.comp_injective (fun a b hab => by omega)
    have hsplit : ∑' k : ℕ, f k = -q + ∑' m : ℕ, f (m + 2) := by
      rw [hs_f.tsum_eq_zero_add, hs_f1.tsum_eq_zero_add]
      have hf0 : f 0 = 0 := by simp [f]
      have hf1 : f 1 = -q := by
        simp only [f, one_ne_zero, ↓reduceIte, pow_one, Nat.cast_one, div_one, mul_one, one_pow]
        have harg : 2 * Real.pi * (1 / 4 : ℝ) = Real.pi / 2 := by ring
        rw [harg, Real.sin_pi_div_two]
        simp only [q]; ring
      rw [hf0, hf1, zero_add]
    have htail_le : |∑' m : ℕ, f (m + 2)| ≤ (1 / 2 : ℝ) * q ^ 4 / (1 - q ^ 4) := by
      have htri : |∑' m : ℕ, f (m + 2)| ≤ ∑' m : ℕ, ‖f (m + 2)‖ := by
        simpa only [Real.norm_eq_abs] using norm_tsum_le_tsum_norm hs_norm2
      have hgeom_s : Summable (fun m : ℕ => (1 / 2 : ℝ) * q ^ 4 * (q ^ 4) ^ m) :=
        (summable_geometric_of_lt_one (by positivity) (lt_trans hq4_lt (by norm_num))).mul_left _
      have hpt : ∀ m : ℕ, ‖f (m + 2)‖ ≤ (1 / 2 : ℝ) * q ^ 4 * (q ^ 4) ^ m := by
        intro m
        have h1 := widrow_signed_term_norm_le Γ (1 / 4 : ℝ) (m + 2)
        have hne : m + 2 ≠ 0 := by omega
        simp only [hne, ↓reduceIte] at h1
        have hinv_le : 1 / ((m + 2 : ℕ) : ℝ) ≤ 1 / 2 := by
          apply one_div_le_one_div_of_le (by norm_num)
          exact_mod_cast (show 2 ≤ m + 2 by omega)
        have hsq_ge : (4 * (m + 1) : ℝ) ≤ ((m + 2 : ℕ) : ℝ) ^ 2 := by
          push_cast; nlinarith
        have hexp_le : Real.exp (-2 * Real.pi ^ 2 * ((m + 2 : ℕ) : ℝ) ^ 2 * Γ ^ 2) ≤
            q ^ 4 * (q ^ 4) ^ m := by
          have hpow : q ^ 4 * (q ^ 4) ^ m = Real.exp (-(4 * ((m : ℝ) + 1)) * (2 * Real.pi ^ 2 * Γ ^ 2)) := by
            rw [← pow_succ', ← pow_mul]
            simp only [q, ← Real.exp_nat_mul]
            congr 1; push_cast; ring
          rw [hpow]
          apply Real.exp_le_exp.mpr
          have hpos : 0 ≤ 2 * Real.pi ^ 2 * Γ ^ 2 := by positivity
          nlinarith
        calc ‖f (m + 2)‖
            ≤ (1 / ((m + 2 : ℕ) : ℝ)) * Real.exp (-2 * Real.pi ^ 2 * ((m + 2 : ℕ) : ℝ) ^ 2 * Γ ^ 2) := h1
          _ ≤ (1 / 2 : ℝ) * (q ^ 4 * (q ^ 4) ^ m) :=
              mul_le_mul hinv_le hexp_le (le_of_lt (Real.exp_pos _)) (by norm_num)
          _ = (1 / 2 : ℝ) * q ^ 4 * (q ^ 4) ^ m := by ring
      have hsum_eq : ∑' m : ℕ, (1 / 2 : ℝ) * q ^ 4 * (q ^ 4) ^ m =
          (1 / 2 : ℝ) * q ^ 4 / (1 - q ^ 4) := by
        rw [tsum_mul_left, tsum_geometric_of_lt_one (by positivity) (lt_trans hq4_lt (by norm_num))]
        exact (div_eq_mul_inv _ _).symm
      exact le_trans htri (le_trans (hs_norm2.tsum_le_tsum hpt hgeom_s) (le_of_eq hsum_eq))
    have htail_lt : (1 / 2 : ℝ) * q ^ 4 / (1 - q ^ 4) < 1 / 18 := by
      rw [div_lt_iff₀ (by linarith)]
      linarith
    have hval_eq : widrowSignedBias Γ (1 / 4 : ℝ) = (1 / Real.pi) * (q - ∑' m : ℕ, f (m + 2)) := by
      unfold widrowSignedBias
      change -(1 / Real.pi) * (∑' k : ℕ, f k) = (1 / Real.pi) * (q - ∑' m : ℕ, f (m + 2))
      rw [hsplit]; ring
    have hdiff_gt : (169 / 400 - 1 / 18 : ℝ) < q - ∑' m : ℕ, f (m + 2) := by
      have habs : ∑' m : ℕ, f (m + 2) ≤ |∑' m : ℕ, f (m + 2)| := le_abs_self _
      linarith
    have hpos_val : (1 / 10 : ℝ) < widrowSignedBias Γ (1 / 4 : ℝ) := by
      rw [hval_eq, one_div_mul_eq_div, lt_div_iff₀ Real.pi_pos]
      linarith
    exact lt_of_lt_of_le hpos_val (le_abs_self _)
  refine ⟨?_, hub, ?_, ?_, ?_, hsigned_lb,
    lt_of_lt_of_le hsigned_lb ((hub (184 / 1000 : ℝ) (by norm_num)).2.2 (1 / 4 : ℝ))⟩
  · intro Δ u m hΔ hu t
    induction t with
    | zero => rfl
    | succ t ih =>
      simp only [quantDriftIter, ih, uniformRTN]
      have hdiv : (Δ * (m : ℝ) + u) / Δ = (m : ℝ) + u / Δ := by
        have hΔne : Δ ≠ 0 := ne_of_gt hΔ
        field_simp
      have hu' : |u / Δ| < 1 / 2 := by
        rw [abs_div, abs_of_pos hΔ, div_lt_iff₀ hΔ]
        linarith
      rw [hdiv, round_int_add_small m (u / Δ) hu']
  · intro Γ₁ Γ₂ hΓ₁ hΓ12
    unfold widrowBiasEnvelope
    apply mul_lt_mul_of_pos_left _ (by positivity)
    apply (widrow_summable Γ₂ (lt_trans hΓ₁ hΓ12)).tsum_lt_tsum (i := 1)
    · intro k
      by_cases hk : k = 0
      · simp [hk]
      · simp only [hk, ↓reduceIte]
        apply mul_le_mul_of_nonneg_left _ (by positivity)
        apply Real.exp_le_exp.mpr
        have hsq : Γ₁ ^ 2 < Γ₂ ^ 2 := by nlinarith
        have hc : 0 ≤ 2 * Real.pi ^ 2 * (k : ℝ) ^ 2 := by positivity
        nlinarith
    · simp only [one_ne_zero, ↓reduceIte, Nat.cast_one, div_one, one_mul, one_pow, mul_one]
      apply Real.exp_lt_exp.mpr
      have hsq : Γ₁ ^ 2 < Γ₂ ^ 2 := by nlinarith
      have hc : 0 < 2 * Real.pi ^ 2 := by positivity
      nlinarith
    · exact widrow_summable Γ₁ hΓ₁
  · intro ε Γ hε hΓ
    have hlog_pos : 0 < Real.log (1 + 1 / (Real.pi * ε)) := by
      apply Real.log_pos
      have hpos : 0 < 1 / (Real.pi * ε) := by positivity
      linarith
    have hgc_pos : 0 < gammaCritSelfDither ε := by
      unfold gammaCritSelfDither
      exact Real.sqrt_pos.mpr (div_pos hlog_pos (by positivity))
    have hΓ_pos : 0 < Γ := lt_of_lt_of_le hgc_pos hΓ
    have hsq : Real.log (1 + 1 / (Real.pi * ε)) / (2 * Real.pi ^ 2) ≤ Γ ^ 2 := by
      have h1 : (gammaCritSelfDither ε) ^ 2 ≤ Γ ^ 2 := by nlinarith
      unfold gammaCritSelfDither at h1
      rwa [Real.sq_sqrt (le_of_lt (div_pos hlog_pos (by positivity)))] at h1
    have h2pi : Real.log (1 + 1 / (Real.pi * ε)) ≤ 2 * Real.pi ^ 2 * Γ ^ 2 := by
      have := (div_le_iff₀ (by positivity : (0 : ℝ) < 2 * Real.pi ^ 2)).mp hsq
      linarith
    set q : ℝ := Real.exp (-2 * Real.pi ^ 2 * Γ ^ 2)
    have hq_le : q ≤ 1 / (1 + 1 / (Real.pi * ε)) := by
      have h1 : 1 + 1 / (Real.pi * ε) ≤ Real.exp (2 * Real.pi ^ 2 * Γ ^ 2) := by
        rw [← Real.exp_log (by positivity : (0 : ℝ) < 1 + 1 / (Real.pi * ε))]
        exact Real.exp_le_exp.mpr h2pi
      have hneg : q = (Real.exp (2 * Real.pi ^ 2 * Γ ^ 2))⁻¹ := by
        simp only [q, ← Real.exp_neg]; congr 1; ring
      rw [hneg, one_div]
      exact inv_anti₀ (by positivity) h1
    have hq1 : q < 1 := by
      rw [Real.exp_lt_one_iff]
      have hpos : 0 < 2 * Real.pi ^ 2 * Γ ^ 2 := by positivity
      linarith
    have hbound := (hub Γ hΓ_pos).2.1
    have hq_ub : q / (Real.pi * (1 - q)) ≤ ε := by
      rw [div_le_iff₀ (mul_pos Real.pi_pos (by linarith))]
      have hstep : q * (1 + 1 / (Real.pi * ε)) ≤ 1 := by
        have := mul_le_mul_of_nonneg_right hq_le (by positivity : (0 : ℝ) ≤ 1 + 1 / (Real.pi * ε))
        rwa [one_div_mul_cancel (by positivity)] at this
      have hmul : q * (1 + 1 / (Real.pi * ε)) * (Real.pi * ε) ≤ 1 * (Real.pi * ε) :=
        mul_le_mul_of_nonneg_right hstep (by positivity)
      have hsimp : q * (1 + 1 / (Real.pi * ε)) * (Real.pi * ε) = q * (Real.pi * ε) + q := by
        have hne : Real.pi * ε ≠ 0 := by positivity
        field_simp
      linarith
    exact le_trans hbound hq_ub
  · -- widrowBiasEnvelope (1/2) < 3/1000
    have hbound := (hub (1 / 2 : ℝ) (by norm_num)).2.1
    set q : ℝ := Real.exp (-2 * Real.pi ^ 2 * (1 / 2 : ℝ) ^ 2)
    have hpi_lo : (31415 / 10000 : ℝ) < Real.pi := by linarith [Real.pi_gt_d4]
    have hexp_arg : (49 / 10 : ℝ) < 2 * Real.pi ^ 2 * (1 / 2 : ℝ) ^ 2 := by nlinarith
    have h116 : (116 : ℝ) < Real.exp (49 / 10 : ℝ) := by
      have hstep : (161 / 100 : ℝ) ≤ Real.exp (49 / 100 : ℝ) := by
        have h := Real.sum_le_exp_of_nonneg (by norm_num : (0 : ℝ) ≤ 49 / 100) 3
        simp [Finset.sum_range_succ, Nat.factorial] at h
        linarith
      have hpow : Real.exp (49 / 10 : ℝ) = (Real.exp (49 / 100 : ℝ)) ^ 10 := by
        rw [← Real.exp_nat_mul]; congr 1; norm_num
      rw [hpow]
      have h10 : (161 / 100 : ℝ) ^ 10 ≤ (Real.exp (49 / 100 : ℝ)) ^ 10 :=
        pow_le_pow_left₀ (by norm_num) hstep 10
      exact lt_of_lt_of_le (by norm_num) h10
    have hq_lt : q < 1 / 116 := by
      have hneg : q = (Real.exp (2 * Real.pi ^ 2 * (1 / 2 : ℝ) ^ 2))⁻¹ := by
        simp only [q, ← Real.exp_neg]; congr 1; ring
      have hinv : (Real.exp (2 * Real.pi ^ 2 * (1 / 2 : ℝ) ^ 2))⁻¹ < (116 : ℝ)⁻¹ :=
        inv_strictAnti₀ (by norm_num) (lt_trans h116 (Real.exp_lt_exp.mpr hexp_arg))
      rw [hneg]
      simpa only [one_div] using hinv
    have hq1 : q < 1 := lt_trans hq_lt (by norm_num)
    have hfinal : q / (Real.pi * (1 - q)) < 3 / 1000 := by
      rw [div_lt_iff₀ (mul_pos Real.pi_pos (by linarith))]
      nlinarith
    exact lt_of_le_of_lt hbound hfinal

private lemma scaleFeedbackVar_closed (g α_q σu2 v0 : ℝ) (t : ℕ) :
    scaleFeedbackVar g α_q σu2 v0 t =
      ((1 + α_q) * g ^ 2) ^ t * v0 +
        ((1 + α_q) * σu2) * ∑ j ∈ Finset.range t, ((1 + α_q) * g ^ 2) ^ j := by
  induction t with
  | zero => simp [scaleFeedbackVar]
  | succ t ih =>
    simp only [scaleFeedbackVar, ih, Finset.sum_range_succ']
    set r : ℝ := (1 + α_q) * g ^ 2
    have hmul : (1 + α_q) * (g ^ 2 * (r ^ t * v0 + (1 + α_q) * σu2 * ∑ j ∈ Finset.range t, r ^ j) + σu2) =
        r ^ (t + 1) * v0 + (1 + α_q) * σu2 * (r * ∑ j ∈ Finset.range t, r ^ j + 1) := by
      simp only [r, pow_succ]; ring
    rw [hmul, Finset.mul_sum]
    congr 2; congr 1
    apply Finset.sum_congr rfl; intro j _; rw [pow_succ]; ring

theorem thm_W3_9B_2_scale_state_feedback_stability_and_spiky_needle :
    (∀ g α_q σu2 v0 : ℝ, 0 < g → g < 1 → 0 ≤ α_q → 0 < σu2 → 0 ≤ v0 →
      (((1 + α_q) * g ^ 2 < 1 ↔ α_q < (g ^ 2)⁻¹ - 1) ∧
       ((1 + α_q) * g ^ 2 < 1 →
         Filter.Tendsto (scaleFeedbackVar g α_q σu2 v0) Filter.atTop
           (nhds ((1 + α_q) * σu2 / (1 - (1 + α_q) * g ^ 2))) ∧
         ∀ t : ℕ, scaleFeedbackVar g α_q σu2 v0 t ≤
           max v0 ((1 + α_q) * σu2 / (1 - (1 + α_q) * g ^ 2))) ∧
       (1 ≤ (1 + α_q) * g ^ 2 →
         ∀ t : ℕ, v0 + (t : ℝ) * (1 + α_q) * σu2 ≤ scaleFeedbackVar g α_q σu2 v0 t))) ∧
    (∀ (g : ℝ) (T : ℕ), g ^ 2 ≠ 1 → finiteHorizonGain g T = (1 - g ^ (2 * T)) / (1 - g ^ 2)) ∧
    (∀ (g CF σ qmax : ℝ) (T : ℕ), 0 < σ → 0 < qmax →
      needleJitterMSE g CF σ qmax T = finiteHorizonGain g T * (CF ^ 2 / (12 * qmax ^ 2))) ∧
    (∀ (g CF₁ CF₂ σ qmax : ℝ) (T : ℕ), 1 ≤ T → 0 < σ → 0 < qmax → 0 < CF₁ → CF₁ < CF₂ →
      needleJitterMSE g CF₁ σ qmax T < needleJitterMSE g CF₂ σ qmax T) ∧
    (∀ (g σ qmax : ℝ) (T : ℕ), 1 ≤ T → 0 < σ → 0 < qmax →
      0 < needleJitterMSE g 1 σ qmax T ∧
      needleJitterMSE g 20 σ qmax T = 400 * needleJitterMSE g 1 σ qmax T ∧
      needleJitterMSE g 50 σ qmax T = 2500 * needleJitterMSE g 1 σ qmax T) := by
  have hneedle_eq : ∀ (g CF σ qmax : ℝ) (T : ℕ), 0 < σ → 0 < qmax →
      needleJitterMSE g CF σ qmax T = finiteHorizonGain g T * (CF ^ 2 / (12 * qmax ^ 2)) := by
    intro g CF σ qmax T hσ hq
    unfold needleJitterMSE uniformQuantVar sharedBlockStep
    have hσne : σ ≠ 0 := ne_of_gt hσ
    have hqne : qmax ≠ 0 := ne_of_gt hq
    field_simp
  have hH_pos_of_ge1 : ∀ (g : ℝ) (T : ℕ), 1 ≤ T → 0 < finiteHorizonGain g T := by
    intro g T hT
    unfold finiteHorizonGain
    have h0 : 0 ∈ Finset.range T := Finset.mem_range.mpr (by omega)
    have hterm : ∀ t ∈ Finset.range T, 0 ≤ g ^ (2 * t) := fun t _ => by
      rw [pow_mul]; exact pow_nonneg (sq_nonneg g) t
    have h1 : (1 : ℝ) ≤ ∑ t ∈ Finset.range T, g ^ (2 * t) := by
      have := Finset.single_le_sum hterm h0
      simpa using this
    linarith
  refine ⟨?_, ?_, hneedle_eq, ?_, ?_⟩
  · intro g α_q σu2 v0 hg0 hg1 hα hσ hv0
    set r : ℝ := (1 + α_q) * g ^ 2
    set b : ℝ := (1 + α_q) * σu2
    have hg2 : 0 < g ^ 2 := by positivity
    have hr0 : 0 ≤ r := by positivity
    have hb0 : 0 < b := by positivity
    refine ⟨?_, ?_, ?_⟩
    · constructor
      · intro h
        have hmul := mul_lt_mul_of_pos_right h (inv_pos.mpr hg2)
        have h1 : 1 + α_q < (g ^ 2)⁻¹ := by
          have : r * (g ^ 2)⁻¹ = 1 + α_q := by
            simp only [r]; rw [mul_assoc, mul_inv_cancel₀ (ne_of_gt hg2), mul_one]
          linarith
        linarith
      · intro h
        have h1 : 1 + α_q < (g ^ 2)⁻¹ := by linarith
        have hmul := mul_lt_mul_of_pos_right h1 hg2
        rwa [inv_mul_cancel₀ (ne_of_gt hg2)] at hmul
    · intro hr1
      have h1r : 0 < 1 - r := by linarith
      have hclosed_lt : ∀ t : ℕ, scaleFeedbackVar g α_q σu2 v0 t =
          r ^ t * (v0 - b / (1 - r)) + b / (1 - r) := by
        intro t
        rw [scaleFeedbackVar_closed]
        have hgs : ∑ j ∈ Finset.range t, r ^ j = (1 - r ^ t) / (1 - r) := by
          rw [geom_sum_eq (ne_of_lt hr1)]
          have hne : r - 1 ≠ 0 := by linarith
          have hne' : 1 - r ≠ 0 := by linarith
          field_simp; ring
        change r ^ t * v0 + b * ∑ j ∈ Finset.range t, r ^ j = r ^ t * (v0 - b / (1 - r)) + b / (1 - r)
        rw [hgs]
        have hne' : 1 - r ≠ 0 := ne_of_gt h1r
        field_simp; ring
      constructor
      · have hfn : scaleFeedbackVar g α_q σu2 v0 =
            fun t => r ^ t * (v0 - b / (1 - r)) + b / (1 - r) := funext hclosed_lt
        rw [hfn]
        have ht0 := tendsto_pow_atTop_nhds_zero_of_lt_one hr0 hr1
        have hlim := (ht0.mul_const (v0 - b / (1 - r))).add_const (b / (1 - r))
        simpa using hlim
      · intro t
        rw [hclosed_lt t]
        set M := max v0 (b / (1 - r))
        have hrt0 : 0 ≤ r ^ t := pow_nonneg hr0 t
        have hrt1 : r ^ t ≤ 1 := pow_le_one₀ hr0 (le_of_lt hr1)
        have h1 : v0 ≤ M := le_max_left _ _
        have h2 : b / (1 - r) ≤ M := le_max_right _ _
        nlinarith
    · intro hr1 t
      rw [scaleFeedbackVar_closed]
      have hpow : 1 ≤ r ^ t := one_le_pow₀ hr1
      have hsum : (t : ℝ) ≤ ∑ j ∈ Finset.range t, r ^ j := by
        calc (t : ℝ) = ∑ _j ∈ Finset.range t, (1 : ℝ) := by simp
          _ ≤ ∑ j ∈ Finset.range t, r ^ j := Finset.sum_le_sum (fun j _ => one_le_pow₀ hr1)
      have h1 : v0 ≤ r ^ t * v0 := by nlinarith
      have h2 : (t : ℝ) * b ≤ b * ∑ j ∈ Finset.range t, r ^ j := by nlinarith
      change v0 + (t : ℝ) * (1 + α_q) * σu2 ≤ r ^ t * v0 + b * ∑ j ∈ Finset.range t, r ^ j
      have htb : (t : ℝ) * (1 + α_q) * σu2 = (t : ℝ) * b := by simp only [b]; ring
      linarith
  · intro g T hg2
    unfold finiteHorizonGain
    have hpow : ∀ t : ℕ, g ^ (2 * t) = (g ^ 2) ^ t := fun t => pow_mul g 2 t
    simp_rw [hpow, geom_sum_eq hg2]
    have h1 : g ^ 2 - 1 ≠ 0 := sub_ne_zero.mpr hg2
    have h2 : 1 - g ^ 2 ≠ 0 := sub_ne_zero.mpr hg2.symm
    rw [← pow_mul]
    field_simp; ring
  · intro g CF₁ CF₂ σ qmax T hT hσ hq hcf1 hcf12
    rw [hneedle_eq g CF₁ σ qmax T hσ hq, hneedle_eq g CF₂ σ qmax T hσ hq]
    apply mul_lt_mul_of_pos_left _ (hH_pos_of_ge1 g T hT)
    apply div_lt_div_of_pos_right _ (by positivity)
    nlinarith
  · intro g σ qmax T hT hσ hq
    rw [hneedle_eq g 1 σ qmax T hσ hq, hneedle_eq g 20 σ qmax T hσ hq, hneedle_eq g 50 σ qmax T hσ hq]
    have hH := hH_pos_of_ge1 g T hT
    refine ⟨by positivity, by ring, by ring⟩

theorem thm_W3_9B_3_kkt_bit_alloc_global_optimality
    {H : ℕ} (hH : 1 ≤ H) (W : Fin H → ℝ) (hW : ∀ h, 0 < W h) (bBar : ℝ) :
    (∑ h : Fin H, kktBitAlloc W bBar h = (H : ℝ) * bBar) ∧
    (∀ h₁ h₂ : Fin H,
      W h₁ * (2 : ℝ) ^ (-2 * kktBitAlloc W bBar h₁) =
        W h₂ * (2 : ℝ) ^ (-2 * kktBitAlloc W bBar h₂)) ∧
    (∀ b : Fin H → ℝ, (∑ h : Fin H, b h = (H : ℝ) * bBar) →
      multiHeadDistortion W (kktBitAlloc W bBar) ≤ multiHeadDistortion W b ∧
      (multiHeadDistortion W (kktBitAlloc W bBar) = multiHeadDistortion W b ↔
        b = kktBitAlloc W bBar)) ∧
    ((∃ h₁ h₂ : Fin H, W h₁ ≠ W h₂) →
      multiHeadDistortion W (kktBitAlloc W bBar) < multiHeadDistortion W (fun _ => bBar)) := by
  have hH_pos : (0 : ℝ) < (H : ℝ) := Nat.cast_pos.mpr (by omega)
  have hH_ne : (H : ℝ) ≠ 0 := ne_of_gt hH_pos
  have hlog2_pos : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have hlog2_ne : Real.log 2 ≠ 0 := ne_of_gt hlog2_pos
  set avgLogW : ℝ := (∑ j : Fin H, Real.log (W j)) / (H : ℝ)
  set Dstar : ℝ := Real.exp (-2 * Real.log 2 * bBar + avgLogW)
  have hDstar_pos : 0 < Dstar := Real.exp_pos _
  have hterm_star : ∀ h : Fin H, W h * (2 : ℝ) ^ (-2 * kktBitAlloc W bBar h) = Dstar := by
    intro h
    rw [Real.rpow_def_of_pos (by norm_num : (0 : ℝ) < 2), ← Real.exp_log (hW h), ← Real.exp_add]
    congr 1
    unfold kktBitAlloc
    change Real.log (W h) + Real.log 2 * (-2 * (bBar + (Real.log (W h) - avgLogW) / (2 * Real.log 2))) =
      -2 * Real.log 2 * bBar + avgLogW
    field_simp [hlog2_ne]; ring
  have hsum_star : ∑ h : Fin H, kktBitAlloc W bBar h = (H : ℝ) * bBar := by
    unfold kktBitAlloc
    rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
      ← Finset.sum_div, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
      nsmul_eq_mul, mul_div_cancel₀ _ hH_ne, sub_self, zero_div, add_zero]
  have hopt : ∀ b : Fin H → ℝ, (∑ h : Fin H, b h = (H : ℝ) * bBar) →
      multiHeadDistortion W (kktBitAlloc W bBar) ≤ multiHeadDistortion W b ∧
      (multiHeadDistortion W (kktBitAlloc W bBar) = multiHeadDistortion W b ↔
        b = kktBitAlloc W bBar) := by
    intro b hb
    set δ : Fin H → ℝ := fun h => -2 * Real.log 2 * (b h - kktBitAlloc W bBar h)
    have hsum_δ : ∑ h : Fin H, δ h = 0 := by
      simp only [δ, ← Finset.mul_sum, Finset.sum_sub_distrib, hb, hsum_star, sub_self, mul_zero]
    have hterm_b : ∀ h : Fin H, W h * (2 : ℝ) ^ (-2 * b h) = Dstar * Real.exp (δ h) := by
      intro h
      rw [← hterm_star h, Real.rpow_def_of_pos (by norm_num : (0 : ℝ) < 2),
        Real.rpow_def_of_pos (by norm_num : (0 : ℝ) < 2), mul_assoc, ← Real.exp_add]
      congr 2
      simp only [δ]; ring
    have hJ_star : multiHeadDistortion W (kktBitAlloc W bBar) = ∑ h : Fin H, Dstar * (1 + δ h) := by
      unfold multiHeadDistortion
      simp_rw [hterm_star]
      rw [← Finset.mul_sum, Finset.sum_add_distrib, hsum_δ, add_zero, Finset.sum_const,
        Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, nsmul_eq_mul,
        mul_one, mul_comm]
    have hJ_b : multiHeadDistortion W b = ∑ h : Fin H, Dstar * Real.exp (δ h) := by
      unfold multiHeadDistortion
      exact Finset.sum_congr rfl (fun h _ => hterm_b h)
    have hpt : ∀ h : Fin H, Dstar * (1 + δ h) ≤ Dstar * Real.exp (δ h) := fun h =>
      mul_le_mul_of_nonneg_left (by linarith [Real.add_one_le_exp (δ h)]) (le_of_lt hDstar_pos)
    constructor
    · rw [hJ_star, hJ_b]
      exact Finset.sum_le_sum (fun h _ => hpt h)
    · constructor
      · intro heq
        rw [hJ_star, hJ_b] at heq
        have hall : ∀ h ∈ (Finset.univ : Finset (Fin H)), Dstar * (1 + δ h) = Dstar * Real.exp (δ h) :=
          (Finset.sum_eq_sum_iff_of_le (fun h _ => hpt h)).mp heq
        funext h
        have hheq := mul_left_cancel₀ (ne_of_gt hDstar_pos) (hall h (Finset.mem_univ h))
        have hδ0 : δ h = 0 := by
          by_contra hne
          have hlt := Real.add_one_lt_exp hne
          linarith
        have hsub0 : b h - kktBitAlloc W bBar h = 0 := by
          have : -2 * Real.log 2 ≠ 0 := by positivity
          have hmul : (-2 * Real.log 2) * (b h - kktBitAlloc W bBar h) = 0 := hδ0
          rcases mul_eq_zero.mp hmul with h1 | h2
          · linarith
          · exact h2
        linarith
      · intro hbeq; rw [hbeq]
  refine ⟨hsum_star, fun h₁ h₂ => by rw [hterm_star h₁, hterm_star h₂], hopt, ?_⟩
  · intro ⟨h₁, h₂, hne⟩
    have hunif_sum : ∑ _h : Fin H, bBar = (H : ℝ) * bBar := by
      rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    obtain ⟨hle, hiff⟩ := hopt (fun _ => bBar) hunif_sum
    apply lt_of_le_of_ne hle
    intro heq
    have hfun := hiff.mp heq
    have h1 : bBar = kktBitAlloc W bBar h₁ := congrFun hfun h₁
    have h2 : bBar = kktBitAlloc W bBar h₂ := congrFun hfun h₂
    have hlog_eq : Real.log (W h₁) = Real.log (W h₂) := by
      unfold kktBitAlloc at h1 h2
      have hdiv_eq : (Real.log (W h₁) - (∑ j : Fin H, Real.log (W j)) / (H : ℝ)) / (2 * Real.log 2) =
          (Real.log (W h₂) - (∑ j : Fin H, Real.log (W j)) / (H : ℝ)) / (2 * Real.log 2) := by
        linarith
      have hmul := congrArg (· * (2 * Real.log 2)) hdiv_eq
      rw [div_mul_cancel₀ _ (by positivity), div_mul_cancel₀ _ (by positivity)] at hmul
      linarith
    exact hne ((Real.log_injOn_pos (hW h₁) (hW h₂)) hlog_eq)

theorem thm_W3_9B_4_kkt_bit_alloc_monotonicity_in_pole_and_cf
    {H : ℕ} (hH : 1 ≤ H) (bBar : ℝ) :
    (∀ (g₁ g₂ : ℝ) (T : ℕ), 2 ≤ T → 0 < g₁ → g₁ < g₂ →
      finiteHorizonGain g₁ T < finiteHorizonGain g₂ T) ∧
    (∀ (W : Fin H → ℝ), (∀ h, 0 < W h) → ∀ h₁ h₂ : Fin H,
      W h₁ < W h₂ ↔ kktBitAlloc W bBar h₁ < kktBitAlloc W bBar h₂) ∧
    (∀ (g : Fin H → ℝ) (w0 : ℝ) (T : ℕ), 0 < w0 → 2 ≤ T →
      (∀ h, 0 < g h) →
      ∀ h₁ h₂ : Fin H, g h₁ < g h₂ →
        kktBitAlloc (fun h => w0 * finiteHorizonGain (g h) T) bBar h₁ <
          kktBitAlloc (fun h => w0 * finiteHorizonGain (g h) T) bBar h₂) ∧
    (∀ (W : Fin H → ℝ), (∀ h, 0 < W h) → ∀ (h₁ h₂ : Fin H) (CF₁ CF₂ : ℝ),
      0 < CF₁ → 0 < CF₂ → W h₂ / W h₁ = (CF₂ / CF₁) ^ 2 →
      kktBitAlloc W bBar h₂ - kktBitAlloc W bBar h₁ = Real.log (CF₂ / CF₁) / Real.log 2) := by
  have _ := hH
  have hlog2_pos : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have hH_mono : ∀ (g₁ g₂ : ℝ) (T : ℕ), 2 ≤ T → 0 < g₁ → g₁ < g₂ →
      finiteHorizonGain g₁ T < finiteHorizonGain g₂ T := by
    intro g₁ g₂ T hT hg₁ hg12
    unfold finiteHorizonGain
    apply Finset.sum_lt_sum
    · intro t _
      exact pow_le_pow_left₀ (le_of_lt hg₁) (le_of_lt hg12) (2 * t)
    · refine ⟨1, Finset.mem_range.mpr (by omega), ?_⟩
      simp only [mul_one]
      nlinarith
  have hW_mono : ∀ (W : Fin H → ℝ), (∀ h, 0 < W h) → ∀ h₁ h₂ : Fin H,
      W h₁ < W h₂ ↔ kktBitAlloc W bBar h₁ < kktBitAlloc W bBar h₂ := by
    intro W hW h₁ h₂
    unfold kktBitAlloc
    rw [← Real.log_lt_log_iff (hW h₁) (hW h₂)]
    have h2l : 0 < 2 * Real.log 2 := by positivity
    constructor
    · intro hlt
      linarith [div_lt_div_of_pos_right (show Real.log (W h₁) - (∑ j : Fin H, Real.log (W j)) / (H : ℝ) <
          Real.log (W h₂) - (∑ j : Fin H, Real.log (W j)) / (H : ℝ) by linarith) h2l]
    · intro hlt
      have h1 : (Real.log (W h₁) - (∑ j : Fin H, Real.log (W j)) / (H : ℝ)) / (2 * Real.log 2) <
          (Real.log (W h₂) - (∑ j : Fin H, Real.log (W j)) / (H : ℝ)) / (2 * Real.log 2) := by
        linarith
      have h2 := (div_lt_div_iff_of_pos_right h2l).mp h1
      linarith
  refine ⟨hH_mono, hW_mono, ?_, ?_⟩
  · intro g w0 T hw0 hT hg h₁ h₂ hlt
    have hpos : ∀ h : Fin H, 0 < w0 * finiteHorizonGain (g h) T := by
      intro h
      apply mul_pos hw0
      unfold finiteHorizonGain
      have h0 : 0 ∈ Finset.range T := Finset.mem_range.mpr (by omega)
      have h1 : (1 : ℝ) ≤ ∑ t ∈ Finset.range T, (g h) ^ (2 * t) := by
        have := Finset.single_le_sum (fun t _ => pow_nonneg (le_of_lt (hg h)) (2 * t)) h0
        simpa using this
      linarith
    exact (hW_mono _ hpos h₁ h₂).mp (mul_lt_mul_of_pos_left (hH_mono _ _ T hT (hg h₁) hlt) hw0)
  · intro W hW h₁ h₂ CF₁ CF₂ hCF₁ hCF₂ hrat
    unfold kktBitAlloc
    have hsub : bBar + (Real.log (W h₂) - (∑ j : Fin H, Real.log (W j)) / (H : ℝ)) / (2 * Real.log 2) -
        (bBar + (Real.log (W h₁) - (∑ j : Fin H, Real.log (W j)) / (H : ℝ)) / (2 * Real.log 2)) =
        (Real.log (W h₂) - Real.log (W h₁)) / (2 * Real.log 2) := by ring
    rw [hsub, ← Real.log_div (ne_of_gt (hW h₂)) (ne_of_gt (hW h₁)), hrat, Real.log_pow]
    push_cast
    have hne : Real.log 2 ≠ 0 := ne_of_gt hlog2_pos
    field_simp

/-! =========================================================================
    GROUP 1 (`W3-13B`): Weyl-Golden `bf16_weyl_dwa`, Sawtooth Parseval,
    Fejér Kernel Positivity & Ostrowski / Hurwitz Discrepancy Optimality
    ========================================================================= -/

private lemma poly_bernoulli_two_eval (y : ℝ) :
    (Polynomial.map (algebraMap ℚ ℝ) (Polynomial.bernoulli 2)).eval y =
      y ^ 2 - y + (1 / 6 : ℝ) := by
  have hb2 : Polynomial.bernoulli 2 =
      Polynomial.C (1 / 6 : ℚ) + Polynomial.monomial 1 (-1 : ℚ) + Polynomial.monomial 2 (1 : ℚ) := by
    rw [Polynomial.bernoulli]
    simp only [Finset.sum_range_succ, Finset.range_zero, Finset.sum_empty, zero_add,
      Nat.sub_zero, Nat.choose_zero_right, Nat.choose_one_right, Nat.choose_self,
      Nat.cast_one, Nat.cast_ofNat, bernoulli_zero, bernoulli_one, bernoulli_two]
    ext n
    simp only [Polynomial.coeff_add, Polynomial.coeff_monomial, Polynomial.coeff_C]
    rcases n with _ | _ | _ | n <;> norm_num
  rw [hb2]
  simp only [Polynomial.map_add, Polynomial.map_C, Polynomial.map_monomial,
    Polynomial.eval_add, Polynomial.eval_C, Polynomial.eval_monomial]
  norm_num; ring

private lemma cos_two_pi_nat_mul_fract (k : ℕ) (x : ℝ) :
    Real.cos (2 * Real.pi * (k : ℝ) * x) = Real.cos (2 * Real.pi * (k : ℝ) * Int.fract x) := by
  have hx : x = Int.fract x + (⌊x⌋ : ℝ) := by rw [Int.fract]; ring
  conv_lhs => rw [hx]
  have harg : 2 * Real.pi * (k : ℝ) * (Int.fract x + (⌊x⌋ : ℝ)) =
      2 * Real.pi * (k : ℝ) * Int.fract x + ((k : ℤ) * ⌊x⌋ : ℤ) * (2 * Real.pi) := by
    push_cast; ring
  rw [harg, Real.cos_add_int_mul_two_pi]

private lemma sawtooth_autocov_hasSum (x : ℝ) :
    HasSum (fun k : ℕ => Real.cos (2 * Real.pi * (k : ℝ) * x) / (2 * Real.pi ^ 2 * (k : ℝ) ^ 2))
      (sawtoothAutocov x) := by
  have hy : Int.fract x ∈ Set.Icc (0 : ℝ) 1 := ⟨Int.fract_nonneg x, le_of_lt (Int.fract_lt_one x)⟩
  have hbase := hasSum_one_div_nat_pow_mul_cos one_ne_zero hy
  simp only [mul_one] at hbase
  rw [poly_bernoulli_two_eval] at hbase
  have hscaled := hbase.div_const (2 * Real.pi ^ 2)
  convert hscaled using 1
  · ext k
    rw [cos_two_pi_nat_mul_fract k x]
    ring
  · unfold sawtoothAutocov
    simp only [Nat.factorial, Nat.reduceAdd]
    have hpi : Real.pi ≠ 0 := ne_of_gt Real.pi_pos
    field_simp; ring

private lemma fract_add_fract_eq (u x : ℝ) :
    Int.fract (u + x) = Int.fract (u + Int.fract x) := by
  have h : u + x = (u + Int.fract x) + (⌊x⌋ : ℝ) := by rw [Int.fract]; ring
  rw [h, Int.fract_add_intCast]

private lemma centeredSawtooth_periodic : Function.Periodic centeredSawtooth 1 := by
  intro x
  unfold centeredSawtooth
  rw [show x + 1 = x + ((1 : ℤ) : ℝ) by norm_num, Int.fract_add_intCast]

private lemma intervalIntegral_sawtooth_prod (x : ℝ) :
    ∫ u in (0 : ℝ)..1, centeredSawtooth u * centeredSawtooth (u + x) = sawtoothAutocov x := by
  set y : ℝ := Int.fract x
  have hy0 : 0 ≤ y := Int.fract_nonneg x
  have hy1 : y < 1 := Int.fract_lt_one x
  let p1 : ℝ → ℝ := fun u => (u - 1 / 2) * (u + y - 1 / 2)
  let p2 : ℝ → ℝ := fun u => (u - 1 / 2) * (u + y - 3 / 2)
  let F1 : ℝ → ℝ := fun u => u ^ 3 / 3 + (y - 1) * u ^ 2 / 2 + (1 / 4 - y / 2) * u
  let F2 : ℝ → ℝ := fun u => u ^ 3 / 3 + (y - 2) * u ^ 2 / 2 + (3 / 4 - y / 2) * u
  have hderiv1 : ∀ u : ℝ, HasDerivAt F1 (p1 u) u := by
    intro u
    have h1 : HasDerivAt (fun t : ℝ => t ^ 3 / 3) (u ^ 2) u := by
      have := (hasDerivAt_pow 3 u).div_const (3 : ℝ)
      convert this using 1; ring
    have h2 : HasDerivAt (fun t : ℝ => (y - 1) * t ^ 2 / 2) ((y - 1) * u) u := by
      have := ((hasDerivAt_pow 2 u).const_mul (y - 1)).div_const (2 : ℝ)
      convert this using 1; ring
    have h3 : HasDerivAt (fun t : ℝ => (1 / 4 - y / 2) * t) (1 / 4 - y / 2) u := by
      simpa using (hasDerivAt_id u).const_mul (1 / 4 - y / 2)
    convert (h1.add h2).add h3 using 1; simp only [p1]; ring
  have hderiv2 : ∀ u : ℝ, HasDerivAt F2 (p2 u) u := by
    intro u
    have h1 : HasDerivAt (fun t : ℝ => t ^ 3 / 3) (u ^ 2) u := by
      have := (hasDerivAt_pow 3 u).div_const (3 : ℝ)
      convert this using 1; ring
    have h2 : HasDerivAt (fun t : ℝ => (y - 2) * t ^ 2 / 2) ((y - 2) * u) u := by
      have := ((hasDerivAt_pow 2 u).const_mul (y - 2)).div_const (2 : ℝ)
      convert this using 1; ring
    have h3 : HasDerivAt (fun t : ℝ => (3 / 4 - y / 2) * t) (3 / 4 - y / 2) u := by
      simpa using (hasDerivAt_id u).const_mul (3 / 4 - y / 2)
    convert (h1.add h2).add h3 using 1; simp only [p2]; ring
  have hcont1 : Continuous p1 := by fun_prop
  have hcont2 : Continuous p2 := by fun_prop
  have hae1 : ∀ᵐ u ∂MeasureTheory.volume, u ∈ Set.uIoc (0 : ℝ) (1 - y) →
      centeredSawtooth u * centeredSawtooth (u + x) = p1 u := by
    have hne : ∀ᵐ u ∂MeasureTheory.volume, u ≠ 1 - y :=
      MeasureTheory.ae_iff.mpr (by simp [MeasureTheory.measure_singleton])
    filter_upwards [hne] with u hu hmem
    rw [Set.uIoc_of_le (by linarith)] at hmem
    have hu0 : 0 < u := hmem.1
    have hu_lt : u < 1 - y := lt_of_le_of_ne hmem.2 hu
    have hu1 : u < 1 := by linarith
    have huy0 : 0 ≤ u + y := by linarith
    have huy1 : u + y < 1 := by linarith
    unfold centeredSawtooth
    rw [fract_add_fract_eq, Int.fract_eq_self.mpr ⟨le_of_lt hu0, hu1⟩,
      Int.fract_eq_self.mpr ⟨huy0, huy1⟩]
  have hae2 : ∀ᵐ u ∂MeasureTheory.volume, u ∈ Set.uIoc (1 - y) (1 : ℝ) →
      centeredSawtooth u * centeredSawtooth (u + x) = p2 u := by
    have hne : ∀ᵐ (u : ℝ) ∂MeasureTheory.volume, u ≠ (1 : ℝ) :=
      MeasureTheory.ae_iff.mpr (by simp)
    filter_upwards [hne] with u hu hmem
    rw [Set.uIoc_of_le (by linarith)] at hmem
    have hu_gt : 1 - y < u := hmem.1
    have hu1 : u < 1 := lt_of_le_of_ne hmem.2 hu
    have hu0 : 0 ≤ u := by linarith
    have huy0 : 0 ≤ u + y - 1 := by linarith
    have huy1 : u + y - 1 < 1 := by linarith
    unfold centeredSawtooth
    rw [fract_add_fract_eq, Int.fract_eq_self.mpr ⟨hu0, hu1⟩,
      show u + y = (u + y - 1) + ((1 : ℤ) : ℝ) by norm_num,
      Int.fract_add_intCast, Int.fract_eq_self.mpr ⟨huy0, huy1⟩]
    simp only [p2]; ring
  have hint1 : IntervalIntegrable (fun u => centeredSawtooth u * centeredSawtooth (u + x))
      MeasureTheory.volume 0 (1 - y) :=
    (hcont1.intervalIntegrable 0 (1 - y)).congr_ae
      ((MeasureTheory.ae_restrict_iff' measurableSet_uIoc).mpr
        (by filter_upwards [hae1] with u hu hmem; exact (hu hmem).symm))
  have hint2 : IntervalIntegrable (fun u => centeredSawtooth u * centeredSawtooth (u + x))
      MeasureTheory.volume (1 - y) 1 :=
    (hcont2.intervalIntegrable (1 - y) 1).congr_ae
      ((MeasureTheory.ae_restrict_iff' measurableSet_uIoc).mpr
        (by filter_upwards [hae2] with u hu hmem; exact (hu hmem).symm))
  rw [← intervalIntegral.integral_add_adjacent_intervals hint1 hint2,
    intervalIntegral.integral_congr_ae hae1, intervalIntegral.integral_congr_ae hae2,
    intervalIntegral.integral_eq_sub_of_hasDerivAt (fun u _ => hderiv1 u)
      (hcont1.intervalIntegrable 0 (1 - y)),
    intervalIntegral.integral_eq_sub_of_hasDerivAt (fun u _ => hderiv2 u)
      (hcont2.intervalIntegrable (1 - y) 1)]
  simp only [F1, F2, sawtoothAutocov, y]
  ring

theorem thm_W3_13B_1_sawtooth_parseval_and_autocov :
    HasSum (fun k : ℕ => if k = 0 then (0 : ℝ) else 1 / (2 * Real.pi ^ 2 * (k : ℝ) ^ 2)) (1 / 12 : ℝ) ∧
    (∫ u in (0 : ℝ)..1, (u - 1 / 2) ^ 2 = (1 / 12 : ℝ)) ∧
    (∀ x : ℝ,
      HasSum
        (fun k : ℕ =>
          if k = 0 then (0 : ℝ) else Real.cos (2 * Real.pi * (k : ℝ) * x) / (2 * Real.pi ^ 2 * (k : ℝ) ^ 2))
        (sawtoothAutocov x) ∧
      (∫ u in (0 : ℝ)..1, centeredSawtooth u * centeredSawtooth (u + x) = sawtoothAutocov x)) := by
  refine ⟨?_, ?_, fun x => ⟨?_, intervalIntegral_sawtooth_prod x⟩⟩
  · have h0 := sawtooth_autocov_hasSum 0
    convert h0 using 1
    · ext k
      split_ifs with hk
      · subst hk; simp
      · simp
    · unfold sawtoothAutocov; norm_num
  · let F : ℝ → ℝ := fun u => (u - 1 / 2) ^ 3 / 3
    have hd : ∀ u : ℝ, HasDerivAt F ((u - 1 / 2) ^ 2) u := by
      intro u
      have hsub : HasDerivAt (fun t : ℝ => t - (1 / 2 : ℝ)) 1 u := by
        simpa using (hasDerivAt_id u).sub_const (1 / 2 : ℝ)
      have hpow := (hsub.pow 3).div_const (3 : ℝ)
      convert hpow using 1; ring
    have hc : Continuous (fun u : ℝ => (u - 1 / 2) ^ 2) := by fun_prop
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt (fun u _ => hd u) (hc.intervalIntegrable 0 1)]
    simp only [F]; norm_num
  · convert sawtooth_autocov_hasSum x using 1
    ext k
    split_ifs with hk
    · subst hk; simp
    · rfl

private lemma mul_fejerKernel_eq_trigSumNormSq (N : ℕ) (hN : 1 ≤ N) (θ : ℝ) :
    (N : ℝ) * fejerKernel N θ = trigSumNormSq N θ := by
  have haux : ∀ n : ℕ, 1 ≤ n →
      (n : ℝ) + 2 * ∑ k ∈ Finset.Ico 1 n, ((n : ℝ) - (k : ℝ)) * Real.cos ((k : ℝ) * θ) =
        trigSumNormSq n θ := by
    intro n hn
    induction n with
    | zero => omega
    | succ m ih =>
      by_cases hm0 : m = 0
      · subst hm0; simp [trigSumNormSq]
      · have hm1 : 1 ≤ m := Nat.pos_of_ne_zero hm0
        have ihm := ih hm1
        have hstep_rhs : trigSumNormSq (m + 1) θ =
            trigSumNormSq m θ + 1 + 2 * ∑ t ∈ Finset.range m, Real.cos (((m : ℝ) - (t : ℝ)) * θ) := by
          unfold trigSumNormSq
          rw [Finset.sum_range_succ, Finset.sum_range_succ]
          have hexp :
              (∑ t ∈ Finset.range m, Real.cos ((t : ℝ) * θ) + Real.cos ((m : ℝ) * θ)) ^ 2 +
              (∑ t ∈ Finset.range m, Real.sin ((t : ℝ) * θ) + Real.sin ((m : ℝ) * θ)) ^ 2 =
              ((∑ t ∈ Finset.range m, Real.cos ((t : ℝ) * θ)) ^ 2 +
               (∑ t ∈ Finset.range m, Real.sin ((t : ℝ) * θ)) ^ 2) +
              (Real.cos ((m : ℝ) * θ) ^ 2 + Real.sin ((m : ℝ) * θ) ^ 2) +
              2 * ((∑ t ∈ Finset.range m, Real.cos ((t : ℝ) * θ)) * Real.cos ((m : ℝ) * θ) +
                   (∑ t ∈ Finset.range m, Real.sin ((t : ℝ) * θ)) * Real.sin ((m : ℝ) * θ)) := by
            ring
          rw [hexp, Real.cos_sq_add_sin_sq]
          congr 2
          rw [Finset.sum_mul, Finset.sum_mul, ← Finset.sum_add_distrib]
          apply Finset.sum_congr rfl
          intro t _
          rw [sub_mul, Real.cos_sub]
          ring
        have hreindex : ∑ t ∈ Finset.range m, Real.cos (((m : ℝ) - (t : ℝ)) * θ) =
            ∑ k ∈ Finset.Ico 1 (m + 1), Real.cos ((k : ℝ) * θ) := by
          apply Finset.sum_bij (fun t _ => m - t)
          · intro t ht; rw [Finset.mem_range] at ht; rw [Finset.mem_Ico]; omega
          · intro t₁ ht₁ t₂ ht₂ heq
            rw [Finset.mem_range] at ht₁ ht₂; omega
          · intro k hk
            rw [Finset.mem_Ico] at hk
            exact ⟨m - k, Finset.mem_range.mpr (by omega), by omega⟩
          · intro t ht
            rw [Finset.mem_range] at ht
            rw [Nat.cast_sub (le_of_lt ht)]
        have hstep_lhs : ∑ k ∈ Finset.Ico 1 (m + 1), (((m + 1 : ℕ) : ℝ) - (k : ℝ)) * Real.cos ((k : ℝ) * θ) =
            (∑ k ∈ Finset.Ico 1 m, ((m : ℝ) - (k : ℝ)) * Real.cos ((k : ℝ) * θ)) +
            ∑ k ∈ Finset.Ico 1 (m + 1), Real.cos ((k : ℝ) * θ) := by
          have htop : Finset.Ico 1 (m + 1) = insert m (Finset.Ico 1 m) := by
            ext k; simp only [Finset.mem_Ico, Finset.mem_insert]; omega
          have hm_not : m ∉ Finset.Ico 1 m := by simp
          rw [htop, Finset.sum_insert hm_not, Finset.sum_insert hm_not]
          have hsplit : ∑ k ∈ Finset.Ico 1 m, (((m + 1 : ℕ) : ℝ) - (k : ℝ)) * Real.cos ((k : ℝ) * θ) =
              (∑ k ∈ Finset.Ico 1 m, ((m : ℝ) - (k : ℝ)) * Real.cos ((k : ℝ) * θ)) +
              ∑ k ∈ Finset.Ico 1 m, Real.cos ((k : ℝ) * θ) := by
            rw [← Finset.sum_add_distrib]
            apply Finset.sum_congr rfl; intro k _; push_cast; ring
          rw [hsplit]; push_cast; ring
        rw [hstep_lhs, hstep_rhs, hreindex, ← ihm]
        push_cast; ring
  have h1 := haux N hN
  unfold fejerKernel
  rw [mul_add, mul_one, ← mul_assoc, mul_comm (N : ℝ) 2, mul_assoc, Finset.mul_sum]
  have hcongr : ∑ k ∈ Finset.Ico 1 N, (N : ℝ) * ((1 - (k : ℝ) / (N : ℝ)) * Real.cos ((k : ℝ) * θ)) =
      ∑ k ∈ Finset.Ico 1 N, ((N : ℝ) - (k : ℝ)) * Real.cos ((k : ℝ) * θ) := by
    apply Finset.sum_congr rfl
    intro k _
    have hNne : (N : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
    field_simp
  rw [hcongr]
  exact h1

private lemma trig_sum_telescoping (N : ℕ) (θ : ℝ) :
    2 * Real.sin (θ / 2) * (∑ t ∈ Finset.range N, Real.cos ((t : ℝ) * θ)) =
      Real.sin (((N : ℝ) - 1 / 2) * θ) + Real.sin (θ / 2) ∧
    2 * Real.sin (θ / 2) * (∑ t ∈ Finset.range N, Real.sin ((t : ℝ) * θ)) =
      Real.cos (θ / 2) - Real.cos (((N : ℝ) - 1 / 2) * θ) := by
  induction N with
  | zero =>
    simp only [Finset.range_zero, Finset.sum_empty, mul_zero, Nat.cast_zero, zero_sub]
    have h1 : (-(1 / 2 : ℝ)) * θ = -(θ / 2) := by ring
    rw [h1, Real.sin_neg, Real.cos_neg]
    constructor <;> ring
  | succ m ih =>
    rw [Finset.sum_range_succ, Finset.sum_range_succ, mul_add, mul_add, ih.1, ih.2]
    constructor
    · have hprod : 2 * Real.sin (θ / 2) * Real.cos ((m : ℝ) * θ) =
          Real.sin (((m : ℝ) + 1 - 1 / 2) * θ) - Real.sin (((m : ℝ) - 1 / 2) * θ) := by
        have ha : ((m : ℝ) + 1 - 1 / 2) * θ = (m : ℝ) * θ + θ / 2 := by ring
        have hb : ((m : ℝ) - 1 / 2) * θ = (m : ℝ) * θ - θ / 2 := by ring
        rw [ha, hb, Real.sin_add, Real.sin_sub]; ring
      push_cast; linarith
    · have hprod : 2 * Real.sin (θ / 2) * Real.sin ((m : ℝ) * θ) =
          Real.cos (((m : ℝ) - 1 / 2) * θ) - Real.cos (((m : ℝ) + 1 - 1 / 2) * θ) := by
        have ha : ((m : ℝ) + 1 - 1 / 2) * θ = (m : ℝ) * θ + θ / 2 := by ring
        have hb : ((m : ℝ) - 1 / 2) * θ = (m : ℝ) * θ - θ / 2 := by ring
        rw [ha, hb, Real.cos_add, Real.cos_sub]; ring
      push_cast; linarith

private lemma intervalIntegral_sawtooth_shifted_prod (c₁ c₂ : ℝ) :
    ∫ u in (0 : ℝ)..1, centeredSawtooth (u + c₁) * centeredSawtooth (u + c₂) =
      sawtoothAutocov (c₂ - c₁) := by
  have hper : Function.Periodic (fun u => centeredSawtooth u * centeredSawtooth (u + (c₂ - c₁))) 1 := by
    intro u
    simp only [centeredSawtooth_periodic u,
      show u + 1 + (c₂ - c₁) = (u + (c₂ - c₁)) + 1 by ring,
      centeredSawtooth_periodic (u + (c₂ - c₁))]
  have hcomp : ∫ u in (0 : ℝ)..1, centeredSawtooth (u + c₁) * centeredSawtooth (u + c₂) =
      ∫ u in c₁..(c₁ + 1), centeredSawtooth u * centeredSawtooth (u + (c₂ - c₁)) := by
    have h1 := intervalIntegral.integral_comp_add_right
      (fun u => centeredSawtooth u * centeredSawtooth (u + (c₂ - c₁))) c₁ (a := (0 : ℝ)) (b := 1)
    simp only [zero_add, add_comm (1 : ℝ) c₁] at h1
    convert h1 using 2
    ext u; congr 2; ring
  rw [hcomp, hper.intervalIntegral_add_eq c₁ 0, zero_add]
  exact intervalIntegral_sawtooth_prod (c₂ - c₁)

private lemma centeredSawtooth_shift_intervalIntegrable (c : ℝ) :
    IntervalIntegrable (fun u => centeredSawtooth (u + c)) MeasureTheory.volume 0 1 := by
  set y : ℝ := Int.fract c
  have hy0 : 0 ≤ y := Int.fract_nonneg c
  have hy1 : y < 1 := Int.fract_lt_one c
  have h1 : IntervalIntegrable (fun u => centeredSawtooth (u + c)) MeasureTheory.volume 0 (1 - y) := by
    apply (Continuous.intervalIntegrable (by fun_prop : Continuous (fun u : ℝ => u + y - 1 / 2)) 0 (1 - y)).congr_ae
    change ∀ᵐ u ∂(MeasureTheory.volume.restrict (Set.uIoc (0 : ℝ) (1 - y))),
      u + y - 1 / 2 = centeredSawtooth (u + c)
    rw [MeasureTheory.ae_restrict_iff' measurableSet_uIoc]
    have hne : ∀ᵐ (u : ℝ) ∂MeasureTheory.volume, u ≠ 1 - y :=
      MeasureTheory.ae_iff.mpr (by simp)
    filter_upwards [hne] with u hu hmem
    rw [Set.uIoc_of_le (by linarith)] at hmem
    unfold centeredSawtooth
    rw [fract_add_fract_eq, Int.fract_eq_self.mpr ⟨by linarith [hmem.1], by linarith [lt_of_le_of_ne hmem.2 hu]⟩]
  have h2 : IntervalIntegrable (fun u => centeredSawtooth (u + c)) MeasureTheory.volume (1 - y) 1 := by
    apply (Continuous.intervalIntegrable (by fun_prop : Continuous (fun u : ℝ => u + y - 3 / 2)) (1 - y) 1).congr_ae
    change ∀ᵐ u ∂(MeasureTheory.volume.restrict (Set.uIoc (1 - y) (1 : ℝ))),
      u + y - 3 / 2 = centeredSawtooth (u + c)
    rw [MeasureTheory.ae_restrict_iff' measurableSet_uIoc]
    have hne : ∀ᵐ (u : ℝ) ∂MeasureTheory.volume, u ≠ (1 : ℝ) :=
      MeasureTheory.ae_iff.mpr (by simp)
    filter_upwards [hne] with u hu hmem
    rw [Set.uIoc_of_le (by linarith)] at hmem
    unfold centeredSawtooth
    rw [fract_add_fract_eq, show u + y = (u + y - 1) + ((1 : ℤ) : ℝ) by norm_num,
      Int.fract_add_intCast,
      Int.fract_eq_self.mpr ⟨by linarith [hmem.1], by linarith [lt_of_le_of_ne hmem.2 hu]⟩]
    ring
  exact h1.trans h2

private lemma centeredSawtooth_shift_prod_intervalIntegrable (c₁ c₂ : ℝ) :
    IntervalIntegrable (fun u => centeredSawtooth (u + c₁) * centeredSawtooth (u + c₂))
      MeasureTheory.volume 0 1 := by
  have hbdd : ∀ u : ℝ, ‖centeredSawtooth (u + c₁)‖ ≤ 1 := by
    intro u
    rw [Real.norm_eq_abs, abs_le]
    unfold centeredSawtooth
    constructor <;> linarith [Int.fract_nonneg (u + c₁), Int.fract_lt_one (u + c₁)]
  have hmeas : MeasureTheory.AEStronglyMeasurable (fun u => centeredSawtooth (u + c₁))
      (MeasureTheory.volume.restrict (Set.Ioc (0 : ℝ) 1)) :=
    (centeredSawtooth_shift_intervalIntegrable c₁).1.aestronglyMeasurable
  have hint2 := centeredSawtooth_shift_intervalIntegrable c₂
  refine ⟨?_, ?_⟩
  · exact MeasureTheory.Integrable.bdd_mul hint2.1 hmeas (Filter.Eventually.of_forall hbdd)
  · simp

private lemma intervalIntegral_finset_sum_01 {ι : Type*} (s : Finset ι) (f : ι → ℝ → ℝ)
    (hf : ∀ i ∈ s, IntervalIntegrable (f i) MeasureTheory.volume 0 1) :
    ∫ u in (0 : ℝ)..1, (∑ i ∈ s, f i u) = ∑ i ∈ s, ∫ u in (0 : ℝ)..1, f i u := by
  classical
  induction s using Finset.induction_on with
  | empty => simp
  | insert a s ha ih =>
    have hf_a : IntervalIntegrable (f a) MeasureTheory.volume 0 1 := hf a (Finset.mem_insert_self a s)
    have hf_s : ∀ i ∈ s, IntervalIntegrable (f i) MeasureTheory.volume 0 1 :=
      fun i hi => hf i (Finset.mem_insert_of_mem hi)
    have hsum_int : IntervalIntegrable (fun u => ∑ i ∈ s, f i u) MeasureTheory.volume 0 1 := by
      convert IntervalIntegrable.sum s hf_s using 1
      ext u; simp [Finset.sum_apply]
    simp_rw [Finset.sum_insert ha]
    rw [intervalIntegral.integral_add hf_a hsum_int, ih hf_s]

private lemma weyl_sum_sq_integral (N : ℕ) (hN : 1 ≤ N) (α : ℝ) :
    (1 / (N : ℝ)) * (∫ u in (0 : ℝ)..1, (∑ t ∈ Finset.range N, centeredSawtooth (u + (t : ℝ) * α)) ^ 2) =
      sawtoothAutocov 0 + 2 * ∑ k ∈ Finset.Ico 1 N, (1 - (k : ℝ) / (N : ℝ)) * sawtoothAutocov ((k : ℝ) * α) := by
  have haux : ∀ n : ℕ, 1 ≤ n →
      ∫ u in (0 : ℝ)..1, (∑ t ∈ Finset.range n, centeredSawtooth (u + (t : ℝ) * α)) ^ 2 =
        (n : ℝ) * sawtoothAutocov 0 +
          2 * ∑ k ∈ Finset.Ico 1 n, ((n : ℝ) - (k : ℝ)) * sawtoothAutocov ((k : ℝ) * α) := by
    intro n hn
    induction n with
    | zero => omega
    | succ m ih =>
      by_cases hm0 : m = 0
      · subst hm0
        simp only [Nat.zero_add, Finset.range_one, Finset.sum_singleton, Nat.cast_zero, zero_mul,
          add_zero, Nat.cast_one, one_mul, Finset.Ico_self, Finset.sum_empty, mul_zero]
        have hsq : (fun u => centeredSawtooth u ^ 2) = (fun u => centeredSawtooth u * centeredSawtooth (u + 0)) := by
          ext u; simp [sq]
        rw [hsq, intervalIntegral_sawtooth_prod 0]
      · have hm1 : 1 ≤ m := Nat.pos_of_ne_zero hm0
        have ihm := ih hm1
        have hInt_sq : ∀ k : ℕ, IntervalIntegrable
            (fun u => (∑ t ∈ Finset.range k, centeredSawtooth (u + (t : ℝ) * α)) ^ 2)
            MeasureTheory.volume 0 1 := by
          intro k
          have heq : (fun u => (∑ t ∈ Finset.range k, centeredSawtooth (u + (t : ℝ) * α)) ^ 2) =
              fun u => ∑ t₁ ∈ Finset.range k, ∑ t₂ ∈ Finset.range k,
                centeredSawtooth (u + (t₁ : ℝ) * α) * centeredSawtooth (u + (t₂ : ℝ) * α) := by
            ext u; rw [sq, Finset.sum_mul]; apply Finset.sum_congr rfl; intro t₁ _; rw [Finset.mul_sum]
          rw [heq]
          convert IntervalIntegrable.sum (Finset.range k) (fun t₁ _ =>
            IntervalIntegrable.sum (Finset.range k) (fun t₂ _ =>
              centeredSawtooth_shift_prod_intervalIntegrable ((t₁ : ℝ) * α) ((t₂ : ℝ) * α))) using 1
          ext u; simp [Finset.sum_apply]
        have hInt_cross : IntervalIntegrable
            (fun u => 2 * ∑ t ∈ Finset.range m,
              centeredSawtooth (u + (t : ℝ) * α) * centeredSawtooth (u + (m : ℝ) * α))
            MeasureTheory.volume 0 1 := by
          have hsum : IntervalIntegrable
              (fun u => ∑ t ∈ Finset.range m,
                centeredSawtooth (u + (t : ℝ) * α) * centeredSawtooth (u + (m : ℝ) * α))
              MeasureTheory.volume 0 1 := by
            convert IntervalIntegrable.sum (Finset.range m) (fun t _ =>
              centeredSawtooth_shift_prod_intervalIntegrable ((t : ℝ) * α) ((m : ℝ) * α)) using 1
            ext u; simp [Finset.sum_apply]
          exact hsum.const_mul 2
        have hInt_last : IntervalIntegrable
            (fun u => centeredSawtooth (u + (m : ℝ) * α) * centeredSawtooth (u + (m : ℝ) * α))
            MeasureTheory.volume 0 1 :=
          centeredSawtooth_shift_prod_intervalIntegrable _ _
        have hexp : (fun u => (∑ t ∈ Finset.range (m + 1), centeredSawtooth (u + (t : ℝ) * α)) ^ 2) =
            fun u =>
              ((∑ t ∈ Finset.range m, centeredSawtooth (u + (t : ℝ) * α)) ^ 2 +
               centeredSawtooth (u + (m : ℝ) * α) * centeredSawtooth (u + (m : ℝ) * α)) +
              2 * ∑ t ∈ Finset.range m,
                centeredSawtooth (u + (t : ℝ) * α) * centeredSawtooth (u + (m : ℝ) * α) := by
          ext u
          rw [Finset.sum_range_succ, add_sq]
          have hmul : (∑ t ∈ Finset.range m, centeredSawtooth (u + (t : ℝ) * α)) *
              centeredSawtooth (u + (m : ℝ) * α) =
              ∑ t ∈ Finset.range m,
                centeredSawtooth (u + (t : ℝ) * α) * centeredSawtooth (u + (m : ℝ) * α) :=
            Finset.sum_mul _ _ _
          linarith [sq (centeredSawtooth (u + (m : ℝ) * α))]
        rw [hexp, intervalIntegral.integral_add ((hInt_sq m).add hInt_last) hInt_cross,
          intervalIntegral.integral_add (hInt_sq m) hInt_last, ihm,
          intervalIntegral_sawtooth_shifted_prod ((m : ℝ) * α) ((m : ℝ) * α), sub_self,
          intervalIntegral.integral_const_mul,
          intervalIntegral_finset_sum_01 (Finset.range m) _
            (fun t _ => centeredSawtooth_shift_prod_intervalIntegrable _ _)]
        have hsum_cross : ∑ t ∈ Finset.range m,
            ∫ u in (0 : ℝ)..1, centeredSawtooth (u + (t : ℝ) * α) * centeredSawtooth (u + (m : ℝ) * α) =
            ∑ k ∈ Finset.Ico 1 (m + 1), sawtoothAutocov ((k : ℝ) * α) := by
          have h1 : ∑ t ∈ Finset.range m,
              ∫ u in (0 : ℝ)..1, centeredSawtooth (u + (t : ℝ) * α) * centeredSawtooth (u + (m : ℝ) * α) =
              ∑ t ∈ Finset.range m, sawtoothAutocov (((m : ℝ) - (t : ℝ)) * α) := by
            apply Finset.sum_congr rfl; intro t _
            rw [intervalIntegral_sawtooth_shifted_prod, ← sub_mul]
          rw [h1]
          apply Finset.sum_bij (fun t _ => m - t)
          · intro t ht; rw [Finset.mem_range] at ht; rw [Finset.mem_Ico]; omega
          · intro t₁ ht₁ t₂ ht₂ heq; rw [Finset.mem_range] at ht₁ ht₂; omega
          · intro k hk; rw [Finset.mem_Ico] at hk
            exact ⟨m - k, Finset.mem_range.mpr (by omega), by omega⟩
          · intro t ht; rw [Finset.mem_range] at ht; rw [Nat.cast_sub (le_of_lt ht)]
        rw [hsum_cross]
        have htop : Finset.Ico 1 (m + 1) = insert m (Finset.Ico 1 m) := by
          ext k; simp only [Finset.mem_Ico, Finset.mem_insert]; omega
        have hm_not : m ∉ Finset.Ico 1 m := by simp
        have hsplit : ∑ k ∈ Finset.Ico 1 (m + 1), (((m + 1 : ℕ) : ℝ) - (k : ℝ)) * sawtoothAutocov ((k : ℝ) * α) =
            (∑ k ∈ Finset.Ico 1 m, ((m : ℝ) - (k : ℝ)) * sawtoothAutocov ((k : ℝ) * α)) +
            ∑ k ∈ Finset.Ico 1 (m + 1), sawtoothAutocov ((k : ℝ) * α) := by
          rw [htop, Finset.sum_insert hm_not, Finset.sum_insert hm_not]
          have hsub : ∑ k ∈ Finset.Ico 1 m, (((m + 1 : ℕ) : ℝ) - (k : ℝ)) * sawtoothAutocov ((k : ℝ) * α) =
              (∑ k ∈ Finset.Ico 1 m, ((m : ℝ) - (k : ℝ)) * sawtoothAutocov ((k : ℝ) * α)) +
              ∑ k ∈ Finset.Ico 1 m, sawtoothAutocov ((k : ℝ) * α) := by
            rw [← Finset.sum_add_distrib]
            apply Finset.sum_congr rfl; intro k _; push_cast; ring
          rw [hsub]; push_cast; ring
        rw [hsplit]; push_cast; ring
  rw [haux N hN]
  have hNne : (N : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
  rw [mul_add, ← mul_assoc, one_div_mul_cancel hNne, one_mul,
    ← mul_assoc, mul_comm (1 / (N : ℝ)) 2, mul_assoc, Finset.mul_sum]
  congr 2
  apply Finset.sum_congr rfl
  intro k _
  field_simp

theorem thm_W3_13B_2_fejer_kernel_positivity_and_closed_form (N : ℕ) (hN : 1 ≤ N) :
    (∀ θ : ℝ,
      fejerKernel N θ = trigSumNormSq N θ / (N : ℝ) ∧
      0 ≤ fejerKernel N θ ∧
      fejerKernel N θ ≤ (N : ℝ)) ∧
    fejerKernel N 0 = (N : ℝ) ∧
    (∀ θ : ℝ, Real.sin (θ / 2) ≠ 0 →
      fejerKernel N θ =
        (Real.sin ((N : ℝ) * θ / 2)) ^ 2 / ((N : ℝ) * (Real.sin (θ / 2)) ^ 2)) ∧
    (∀ α : ℝ,
      HasSum
        (fun k : ℕ =>
          if k = 0 then (0 : ℝ)
          else fejerKernel N (2 * Real.pi * (k : ℝ) * α) / (2 * Real.pi ^ 2 * (k : ℝ) ^ 2))
        ((1 / (N : ℝ)) *
          ∫ u in (0 : ℝ)..1, (∑ t ∈ Finset.range N, centeredSawtooth (u + (t : ℝ) * α)) ^ 2)) := by
  have hN_pos : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr (by omega)
  have hN_ne : (N : ℝ) ≠ 0 := ne_of_gt hN_pos
  have hfejer_eq : ∀ θ : ℝ, fejerKernel N θ = trigSumNormSq N θ / (N : ℝ) := by
    intro θ
    rw [eq_div_iff hN_ne, mul_comm]
    exact mul_fejerKernel_eq_trigSumNormSq N hN θ
  have hfejer_zero : fejerKernel N 0 = (N : ℝ) := by
    rw [hfejer_eq 0]
    unfold trigSumNormSq
    simp only [mul_zero, Real.cos_zero, Real.sin_zero, Finset.sum_const, Finset.card_range,
      nsmul_eq_mul, mul_one, mul_zero, zero_pow (by norm_num : 2 ≠ 0), add_zero]
    field_simp
  refine ⟨?_, hfejer_zero, ?_, ?_⟩
  · intro θ
    refine ⟨hfejer_eq θ, ?_, ?_⟩
    · rw [hfejer_eq θ]; unfold trigSumNormSq; positivity
    · rw [← hfejer_zero]
      unfold fejerKernel
      have hsum : ∑ k ∈ Finset.Ico 1 N, (1 - (k : ℝ) / (N : ℝ)) * Real.cos ((k : ℝ) * θ) ≤
          ∑ k ∈ Finset.Ico 1 N, (1 - (k : ℝ) / (N : ℝ)) * Real.cos ((k : ℝ) * 0) := by
        apply Finset.sum_le_sum
        intro k hk
        rw [Finset.mem_Ico] at hk
        have hcoef : 0 ≤ 1 - (k : ℝ) / (N : ℝ) := by
          have hkN : (k : ℝ) ≤ (N : ℝ) := Nat.cast_le.mpr (le_of_lt hk.2)
          have : (k : ℝ) / (N : ℝ) ≤ 1 := (div_le_one hN_pos).mpr hkN
          linarith
        rw [mul_zero, Real.cos_zero, mul_one]
        calc (1 - (k : ℝ) / (N : ℝ)) * Real.cos ((k : ℝ) * θ)
            ≤ (1 - (k : ℝ) / (N : ℝ)) * 1 := mul_le_mul_of_nonneg_left (Real.cos_le_one _) hcoef
          _ = 1 - (k : ℝ) / (N : ℝ) := mul_one _
      linarith
  · intro θ hsin
    rw [hfejer_eq θ]
    obtain ⟨hc, hs⟩ := trig_sum_telescoping N θ
    have h4 : 4 * (Real.sin (θ / 2)) ^ 2 * trigSumNormSq N θ =
        4 * (Real.sin ((N : ℝ) * θ / 2)) ^ 2 := by
      have hsq : 4 * (Real.sin (θ / 2)) ^ 2 * trigSumNormSq N θ =
          (2 * Real.sin (θ / 2) * ∑ t ∈ Finset.range N, Real.cos ((t : ℝ) * θ)) ^ 2 +
          (2 * Real.sin (θ / 2) * ∑ t ∈ Finset.range N, Real.sin ((t : ℝ) * θ)) ^ 2 := by
        unfold trigSumNormSq; ring
      rw [hsq, hc, hs]
      set A : ℝ := ((N : ℝ) - 1 / 2) * θ
      set B : ℝ := θ / 2
      have hAB : A + B = (N : ℝ) * θ := by simp only [A, B]; ring
      have hcos_add := Real.cos_add A B
      rw [hAB] at hcos_add
      have hscA := Real.sin_sq_add_cos_sq A
      have hscB := Real.sin_sq_add_cos_sq B
      have hhalf : Real.cos ((N : ℝ) * θ) = 1 - 2 * (Real.sin ((N : ℝ) * θ / 2)) ^ 2 := by
        have h2 := Real.cos_two_mul ((N : ℝ) * θ / 2)
        have hsc := Real.sin_sq_add_cos_sq ((N : ℝ) * θ / 2)
        rw [show 2 * ((N : ℝ) * θ / 2) = (N : ℝ) * θ by ring] at h2
        linarith
      nlinarith
    have hden : 4 * (Real.sin (θ / 2)) ^ 2 ≠ 0 := by
      have : (Real.sin (θ / 2)) ^ 2 ≠ 0 := pow_ne_zero 2 hsin
      positivity
    have htrig : trigSumNormSq N θ = (Real.sin ((N : ℝ) * θ / 2)) ^ 2 / (Real.sin (θ / 2)) ^ 2 := by
      rw [eq_div_iff (pow_ne_zero 2 hsin)]
      linarith
    rw [htrig, div_div, mul_comm ((Real.sin (θ / 2)) ^ 2) (N : ℝ)]
  · intro α
    rw [weyl_sum_sq_integral N hN α]
    have h0 := sawtooth_autocov_hasSum 0
    have hsum_fin : HasSum
        (fun k : ℕ => ∑ j ∈ Finset.Ico 1 N,
          (1 - (j : ℝ) / (N : ℝ)) *
            (Real.cos (2 * Real.pi * (k : ℝ) * ((j : ℝ) * α)) / (2 * Real.pi ^ 2 * (k : ℝ) ^ 2)))
        (∑ j ∈ Finset.Ico 1 N, (1 - (j : ℝ) / (N : ℝ)) * sawtoothAutocov ((j : ℝ) * α)) :=
      hasSum_sum (fun j _ => (sawtooth_autocov_hasSum ((j : ℝ) * α)).mul_left (1 - (j : ℝ) / (N : ℝ)))
    have hcomb := h0.add (hsum_fin.mul_left 2)
    convert hcomb using 1
    ext k
    split_ifs with hk
    · subst hk; simp
    · unfold fejerKernel
      rw [add_div, mul_div_assoc, Finset.sum_div]
      simp only [mul_zero, Real.cos_zero]
      congr 2
      apply Finset.sum_congr rfl
      intro j _
      have harg : (j : ℝ) * (2 * Real.pi * (k : ℝ) * α) = 2 * Real.pi * (k : ℝ) * ((j : ℝ) * α) := by ring
      rw [harg]; ring

private lemma phiInv_eq : phiInv = (Real.sqrt 5 - 1) / 2 := by
  rw [phiInv, Real.inv_goldenRatio, Real.goldenConj]; ring

private lemma phiInv_sq : phiInv ^ 2 = 1 - phiInv := by
  rw [phiInv, Real.inv_goldenRatio]
  have h := Real.goldenConj_sq
  nlinarith

private lemma fib_golden_residual (m : ℕ) (hm : 1 ≤ m) :
    (Nat.fib m : ℝ) * phiInv - (Nat.fib (m - 1) : ℝ) = (-1 : ℝ) ^ (m + 1) * phiInv ^ m := by
  induction m with
  | zero => omega
  | succ k ih =>
    cases k with
    | zero =>
      simp only [Nat.sub_self, Nat.fib_zero, Nat.cast_zero, sub_zero]
      norm_num
    | succ j =>
      cases j with
      | zero =>
        simp only [show (2 : ℕ) - 1 = 1 by rfl, Nat.fib_one, Nat.cast_one]
        have hsq := phiInv_sq
        norm_num; linarith
      | succ r =>
        have ih1 := ih (by omega)
        have hrec : (Nat.fib (r + 3) : ℝ) = (Nat.fib (r + 2) : ℝ) + (Nat.fib (r + 1) : ℝ) := by
          have h' : Nat.fib (r + 3) = Nat.fib (r + 2) + Nat.fib (r + 1) := by
            rw [show r + 3 = (r + 1) + 2 by omega, Nat.fib_add_two, add_comm]
          exact_mod_cast h'
        -- Check step: F_{n+1} φ⁻¹ - F_n = (F_n + F_{n-1}) φ⁻¹ - F_n = -(F_n (1 - φ⁻¹) - F_{n-1} φ⁻¹)
        -- = -(F_n φ⁻¹² - F_{n-1} φ⁻¹) = -φ⁻¹ (F_n φ⁻¹ - F_{n-1})!
        have hstep : (Nat.fib (r + 3) : ℝ) * phiInv - (Nat.fib (r + 2) : ℝ) =
            -phiInv * ((Nat.fib (r + 2) : ℝ) * phiInv - (Nat.fib (r + 1) : ℝ)) := by
          rw [hrec]
          have hsq := phiInv_sq
          nlinarith
        rw [show r + 1 + 1 + 1 = r + 3 by omega, show r + 3 - 1 = r + 2 by omega]
        rw [hstep]
        have ih1' : (Nat.fib (r + 2) : ℝ) * phiInv - (Nat.fib (r + 1) : ℝ) =
            (-1 : ℝ) ^ (r + 3) * phiInv ^ (r + 2) := by
          simpa only [show r + 1 + 1 = r + 2 by omega, show r + 2 - 1 = r + 1 by omega] using ih1
        rw [ih1']
        rw [pow_succ (-1 : ℝ), pow_succ phiInv]
        ring

private lemma cassini_even_int (j : ℕ) (hj : 1 ≤ j) :
    ((Nat.fib (2 * j - 1) : ℤ) ^ 2 + (Nat.fib (2 * j) : ℤ) * (Nat.fib (2 * j - 1) : ℤ) -
      (Nat.fib (2 * j) : ℤ) ^ 2) = 1 := by
  have hall : ∀ n : ℕ, 1 ≤ n →
      (Nat.fib (n - 1) : ℤ) ^ 2 + (Nat.fib n : ℤ) * (Nat.fib (n - 1) : ℤ) - (Nat.fib n : ℤ) ^ 2 =
        (-1 : ℤ) ^ n := by
    intro n hn
    induction n with
    | zero => omega
    | succ k ih =>
      cases k with
      | zero => simp
      | succ r =>
        have ihr := ih (by omega)
        have hrec : (Nat.fib (r + 2) : ℤ) = (Nat.fib (r + 1) : ℤ) + (Nat.fib r : ℤ) := by
          have h := Nat.fib_add_two (n := r)
          have h' : Nat.fib (r + 2) = Nat.fib (r + 1) + Nat.fib r := by omega
          exact_mod_cast h'
        simp only [show r + 1 + 1 - 1 = r + 1 by omega] at ihr ⊢
        simp only [show r + 1 - 1 = r by omega] at ihr
        rw [hrec, pow_succ (-1 : ℤ)]
        nlinarith
  have h := hall (2 * j) (by omega)
  rw [pow_mul, neg_one_sq, one_pow] at h
  exact h

private lemma farey_hurwitz_triple (α : ℝ) (hα : Irrational α)
    (p₁ p₂ : ℤ) (q₁ q₂ : ℕ) (hq₁ : 1 ≤ q₁) (hq₂ : 1 ≤ q₂)
    (hdet : p₂ * (q₁ : ℤ) - p₁ * (q₂ : ℤ) = 1)
    (hlo : (p₁ : ℝ) / (q₁ : ℝ) < α) (hhi : α < (p₂ : ℝ) / (q₂ : ℝ)) :
    |(q₁ : ℝ) * α - (p₁ : ℝ)| < 1 / (Real.sqrt 5 * (q₁ : ℝ)) ∨
    |(q₂ : ℝ) * α - (p₂ : ℝ)| < 1 / (Real.sqrt 5 * (q₂ : ℝ)) ∨
    |((q₁ + q₂ : ℕ) : ℝ) * α - ((p₁ + p₂ : ℤ) : ℝ)| <
      1 / (Real.sqrt 5 * ((q₁ + q₂ : ℕ) : ℝ)) := by
  by_contra hnone
  push Not at hnone
  obtain ⟨h1, h2, h3⟩ := hnone
  have hq1_pos : (0 : ℝ) < (q₁ : ℝ) := Nat.cast_pos.mpr (by omega)
  have hq2_pos : (0 : ℝ) < (q₂ : ℝ) := Nat.cast_pos.mpr (by omega)
  have hq3_pos : (0 : ℝ) < ((q₁ + q₂ : ℕ) : ℝ) := by positivity
  have hs5 : (0 : ℝ) < Real.sqrt 5 := by positivity
  have hdet_r : (p₂ : ℝ) * (q₁ : ℝ) - (p₁ : ℝ) * (q₂ : ℝ) = 1 := by exact_mod_cast hdet
  have h1' : 1 / (Real.sqrt 5 * (q₁ : ℝ) ^ 2) ≤ α - (p₁ : ℝ) / (q₁ : ℝ) := by
    have habs : |(q₁ : ℝ) * α - (p₁ : ℝ)| = (q₁ : ℝ) * α - (p₁ : ℝ) := by
      apply abs_of_pos
      have := (div_lt_iff₀ hq1_pos).mp hlo; linarith
    rw [habs] at h1
    have hdiv := div_le_div_of_nonneg_right h1 (le_of_lt hq1_pos)
    have hlhs : 1 / (Real.sqrt 5 * (q₁ : ℝ)) / (q₁ : ℝ) = 1 / (Real.sqrt 5 * (q₁ : ℝ) ^ 2) := by
      field_simp
    have hrhs : ((q₁ : ℝ) * α - (p₁ : ℝ)) / (q₁ : ℝ) = α - (p₁ : ℝ) / (q₁ : ℝ) := by
      field_simp
    linarith
  have h2' : 1 / (Real.sqrt 5 * (q₂ : ℝ) ^ 2) ≤ (p₂ : ℝ) / (q₂ : ℝ) - α := by
    have habs : |(q₂ : ℝ) * α - (p₂ : ℝ)| = (p₂ : ℝ) - (q₂ : ℝ) * α := by
      rw [abs_of_neg]
      · ring
      · have := (lt_div_iff₀ hq2_pos).mp hhi; linarith
    rw [habs] at h2
    have hdiv := div_le_div_of_nonneg_right h2 (le_of_lt hq2_pos)
    have hlhs : 1 / (Real.sqrt 5 * (q₂ : ℝ)) / (q₂ : ℝ) = 1 / (Real.sqrt 5 * (q₂ : ℝ) ^ 2) := by
      field_simp
    have hrhs : ((p₂ : ℝ) - (q₂ : ℝ) * α) / (q₂ : ℝ) = (p₂ : ℝ) / (q₂ : ℝ) - α := by
      field_simp
    linarith
  have hgap12 : (p₂ : ℝ) / (q₂ : ℝ) - (p₁ : ℝ) / (q₁ : ℝ) = 1 / ((q₁ : ℝ) * (q₂ : ℝ)) := by
    field_simp; linarith
  have hsum12 : (q₂ : ℝ) / (q₁ : ℝ) + (q₁ : ℝ) / (q₂ : ℝ) ≤ Real.sqrt 5 := by
    have hadd : 1 / (Real.sqrt 5 * (q₁ : ℝ) ^ 2) + 1 / (Real.sqrt 5 * (q₂ : ℝ) ^ 2) ≤
        1 / ((q₁ : ℝ) * (q₂ : ℝ)) := by linarith
    have hmul := mul_le_mul_of_nonneg_left hadd (by positivity : (0 : ℝ) ≤ Real.sqrt 5 * ((q₁ : ℝ) * (q₂ : ℝ)))
    have hlhs : Real.sqrt 5 * ((q₁ : ℝ) * (q₂ : ℝ)) *
        (1 / (Real.sqrt 5 * (q₁ : ℝ) ^ 2) + 1 / (Real.sqrt 5 * (q₂ : ℝ) ^ 2)) =
        (q₂ : ℝ) / (q₁ : ℝ) + (q₁ : ℝ) / (q₂ : ℝ) := by field_simp
    have hrhs : Real.sqrt 5 * ((q₁ : ℝ) * (q₂ : ℝ)) * (1 / ((q₁ : ℝ) * (q₂ : ℝ))) = Real.sqrt 5 := by
      field_simp
    linarith
  have hne3 : α ≠ ((p₁ + p₂ : ℤ) : ℝ) / ((q₁ + q₂ : ℕ) : ℝ) := by
    intro heq
    have hrat : α = (((p₁ + p₂ : ℤ) / ((q₁ + q₂ : ℕ) : ℚ) : ℚ) : ℝ) := by
      push_cast at heq ⊢; exact heq
    exact hα ⟨((p₁ + p₂ : ℤ) / ((q₁ + q₂ : ℕ) : ℚ) : ℚ), hrat.symm⟩
  -- Symmetric core: x + 1/x ≤ √5 and (1+x) + 1/(1+x) ≤ √5 is impossible for rational x > 0!
  have hno_both : ∀ a b : ℕ, 1 ≤ a → 1 ≤ b →
      (b : ℝ) / (a : ℝ) + (a : ℝ) / (b : ℝ) ≤ Real.sqrt 5 →
      ((a + b : ℕ) : ℝ) / (a : ℝ) + (a : ℝ) / ((a + b : ℕ) : ℝ) ≤ Real.sqrt 5 → False := by
    intro a b ha hb h_ab h_sab
    set x : ℝ := (b : ℝ) / (a : ℝ)
    have hx_pos : 0 < x := by positivity
    have hx_eq : ((a + b : ℕ) : ℝ) / (a : ℝ) = 1 + x := by
      push_cast; simp only [x]; field_simp
    have h1x : 1 + x + 1 / (1 + x) ≤ Real.sqrt 5 := by
      have : (a : ℝ) / ((a + b : ℕ) : ℝ) = 1 / (1 + x) := by
        rw [← hx_eq]; field_simp
      linarith
    have hx1 : x + 1 / x ≤ Real.sqrt 5 := by
      have : (a : ℝ) / (b : ℝ) = 1 / x := by simp only [x]; field_simp
      linarith
    have hmul1 : (1 + x) ^ 2 + 1 ≤ Real.sqrt 5 * (1 + x) := by
      have h := mul_le_mul_of_nonneg_right h1x (by linarith : 0 ≤ 1 + x)
      have : (1 + x + 1 / (1 + x)) * (1 + x) = (1 + x) ^ 2 + 1 := by field_simp
      linarith
    have hmul2 : x ^ 2 + 1 ≤ Real.sqrt 5 * x := by
      have h := mul_le_mul_of_nonneg_right hx1 (le_of_lt hx_pos)
      have : (x + 1 / x) * x = x ^ 2 + 1 := by field_simp
      linarith
    -- From hmul1: (2(1+x) - √5)² ≤ 1, so 1 + x ≤ (√5 + 1)/2, i.e., x ≤ (√5 - 1)/2.
    -- From hmul2: (2x - √5)² ≤ 1, so x ≥ (√5 - 1)/2.
    -- Thus x = (√5 - 1)/2 = phiInv, contradicting irrationality of √5!
    have hsq5 : (Real.sqrt 5) ^ 2 = 5 := Real.sq_sqrt (by norm_num)
    have hhi_x : 2 * x ≤ Real.sqrt 5 - 1 := by nlinarith
    have hlo_x : Real.sqrt 5 - 1 ≤ 2 * x := by nlinarith
    have hxeq : 2 * x + 1 = Real.sqrt 5 := by linarith
    have hirr5 : Irrational (Real.sqrt 5) :=
      Nat.Prime.irrational_sqrt (show Nat.Prime 5 by norm_num)
    have hrat5 : Real.sqrt 5 = ((2 * ((b : ℚ) / (a : ℚ)) + 1 : ℚ) : ℝ) := by
      push_cast; simp only [x] at hxeq; linarith
    exact hirr5 ⟨2 * ((b : ℚ) / (a : ℚ)) + 1, hrat5.symm⟩
  rcases lt_or_gt_of_ne hne3 with hlt3 | hgt3
  · -- p1/q1 < α < p3/q3: pair (1) and (3)
    have h3' : 1 / (Real.sqrt 5 * ((q₁ + q₂ : ℕ) : ℝ) ^ 2) ≤
        ((p₁ + p₂ : ℤ) : ℝ) / ((q₁ + q₂ : ℕ) : ℝ) - α := by
      have habs : |((q₁ + q₂ : ℕ) : ℝ) * α - ((p₁ + p₂ : ℤ) : ℝ)| =
          ((p₁ + p₂ : ℤ) : ℝ) - ((q₁ + q₂ : ℕ) : ℝ) * α := by
        rw [abs_of_neg]
        · ring
        · have := (lt_div_iff₀ hq3_pos).mp hlt3; linarith
      rw [habs] at h3
      have hdiv := div_le_div_of_nonneg_right h3 (le_of_lt hq3_pos)
      have hlhs : 1 / (Real.sqrt 5 * ((q₁ + q₂ : ℕ) : ℝ)) / ((q₁ + q₂ : ℕ) : ℝ) =
          1 / (Real.sqrt 5 * ((q₁ + q₂ : ℕ) : ℝ) ^ 2) := by field_simp
      have hrhs : (((p₁ + p₂ : ℤ) : ℝ) - ((q₁ + q₂ : ℕ) : ℝ) * α) / ((q₁ + q₂ : ℕ) : ℝ) =
          ((p₁ + p₂ : ℤ) : ℝ) / ((q₁ + q₂ : ℕ) : ℝ) - α := by field_simp
      linarith
    have hgap13 : ((p₁ + p₂ : ℤ) : ℝ) / ((q₁ + q₂ : ℕ) : ℝ) - (p₁ : ℝ) / (q₁ : ℝ) =
        1 / ((q₁ : ℝ) * ((q₁ + q₂ : ℕ) : ℝ)) := by
      push_cast; field_simp; linarith
    have hsum13 : ((q₁ + q₂ : ℕ) : ℝ) / (q₁ : ℝ) + (q₁ : ℝ) / ((q₁ + q₂ : ℕ) : ℝ) ≤ Real.sqrt 5 := by
      have hadd : 1 / (Real.sqrt 5 * (q₁ : ℝ) ^ 2) + 1 / (Real.sqrt 5 * ((q₁ + q₂ : ℕ) : ℝ) ^ 2) ≤
          1 / ((q₁ : ℝ) * ((q₁ + q₂ : ℕ) : ℝ)) := by linarith
      have hmul := mul_le_mul_of_nonneg_left hadd
        (by positivity : (0 : ℝ) ≤ Real.sqrt 5 * ((q₁ : ℝ) * ((q₁ + q₂ : ℕ) : ℝ)))
      have hlhs : Real.sqrt 5 * ((q₁ : ℝ) * ((q₁ + q₂ : ℕ) : ℝ)) *
          (1 / (Real.sqrt 5 * (q₁ : ℝ) ^ 2) + 1 / (Real.sqrt 5 * ((q₁ + q₂ : ℕ) : ℝ) ^ 2)) =
          ((q₁ + q₂ : ℕ) : ℝ) / (q₁ : ℝ) + (q₁ : ℝ) / ((q₁ + q₂ : ℕ) : ℝ) := by field_simp
      have hrhs : Real.sqrt 5 * ((q₁ : ℝ) * ((q₁ + q₂ : ℕ) : ℝ)) *
          (1 / ((q₁ : ℝ) * ((q₁ + q₂ : ℕ) : ℝ))) = Real.sqrt 5 := by field_simp
      linarith
    exact hno_both q₁ q₂ hq₁ hq₂ hsum12 hsum13
  · -- p3/q3 < α < p2/q2: pair (3) and (2)
    have h3' : 1 / (Real.sqrt 5 * ((q₁ + q₂ : ℕ) : ℝ) ^ 2) ≤
        α - ((p₁ + p₂ : ℤ) : ℝ) / ((q₁ + q₂ : ℕ) : ℝ) := by
      have habs : |((q₁ + q₂ : ℕ) : ℝ) * α - ((p₁ + p₂ : ℤ) : ℝ)| =
          ((q₁ + q₂ : ℕ) : ℝ) * α - ((p₁ + p₂ : ℤ) : ℝ) := by
        apply abs_of_pos
        have := (div_lt_iff₀ hq3_pos).mp hgt3; linarith
      rw [habs] at h3
      have hdiv := div_le_div_of_nonneg_right h3 (le_of_lt hq3_pos)
      have hlhs : 1 / (Real.sqrt 5 * ((q₁ + q₂ : ℕ) : ℝ)) / ((q₁ + q₂ : ℕ) : ℝ) =
          1 / (Real.sqrt 5 * ((q₁ + q₂ : ℕ) : ℝ) ^ 2) := by field_simp
      have hrhs : (((q₁ + q₂ : ℕ) : ℝ) * α - ((p₁ + p₂ : ℤ) : ℝ)) / ((q₁ + q₂ : ℕ) : ℝ) =
          α - ((p₁ + p₂ : ℤ) : ℝ) / ((q₁ + q₂ : ℕ) : ℝ) := by field_simp
      linarith
    have hgap32 : (p₂ : ℝ) / (q₂ : ℝ) - ((p₁ + p₂ : ℤ) : ℝ) / ((q₁ + q₂ : ℕ) : ℝ) =
        1 / ((q₂ : ℝ) * ((q₁ + q₂ : ℕ) : ℝ)) := by
      push_cast; field_simp; linarith
    have hsum32 : ((q₂ + q₁ : ℕ) : ℝ) / (q₂ : ℝ) + (q₂ : ℝ) / ((q₂ + q₁ : ℕ) : ℝ) ≤ Real.sqrt 5 := by
      have hcomm : ((q₂ + q₁ : ℕ) : ℝ) = ((q₁ + q₂ : ℕ) : ℝ) := by push_cast; ring
      rw [hcomm]
      have hadd : 1 / (Real.sqrt 5 * ((q₁ + q₂ : ℕ) : ℝ) ^ 2) + 1 / (Real.sqrt 5 * (q₂ : ℝ) ^ 2) ≤
          1 / ((q₂ : ℝ) * ((q₁ + q₂ : ℕ) : ℝ)) := by linarith
      have hmul := mul_le_mul_of_nonneg_left hadd
        (by positivity : (0 : ℝ) ≤ Real.sqrt 5 * ((q₂ : ℝ) * ((q₁ + q₂ : ℕ) : ℝ)))
      have hlhs : Real.sqrt 5 * ((q₂ : ℝ) * ((q₁ + q₂ : ℕ) : ℝ)) *
          (1 / (Real.sqrt 5 * ((q₁ + q₂ : ℕ) : ℝ) ^ 2) + 1 / (Real.sqrt 5 * (q₂ : ℝ) ^ 2)) =
          ((q₁ + q₂ : ℕ) : ℝ) / (q₂ : ℝ) + (q₂ : ℝ) / ((q₁ + q₂ : ℕ) : ℝ) := by field_simp; ring
      have hrhs : Real.sqrt 5 * ((q₂ : ℝ) * ((q₁ + q₂ : ℕ) : ℝ)) *
          (1 / ((q₂ : ℝ) * ((q₁ + q₂ : ℕ) : ℝ))) = Real.sqrt 5 := by field_simp
      linarith
    exact hno_both q₂ q₁ hq₂ hq₁ (by linarith) hsum32

private lemma exists_farey_straddle_large (α : ℝ) (hα : Irrational α) (K : ℕ) :
    ∃ (p₁ p₂ : ℤ) (q₁ q₂ : ℕ), 1 ≤ q₁ ∧ 1 ≤ q₂ ∧ K + 2 ≤ q₁ + q₂ ∧
      p₂ * (q₁ : ℤ) - p₁ * (q₂ : ℤ) = 1 ∧
      (p₁ : ℝ) / (q₁ : ℝ) < α ∧ α < (p₂ : ℝ) / (q₂ : ℝ) := by
  induction K with
  | zero =>
    refine ⟨⌊α⌋, ⌊α⌋ + 1, 1, 1, le_refl 1, le_refl 1, le_refl 2, by ring, ?_, ?_⟩
    · simp only [Nat.cast_one, div_one]
      apply lt_of_le_of_ne (Int.floor_le α)
      intro heq
      exact hα ⟨(⌊α⌋ : ℚ), by push_cast; exact heq⟩
    · simp only [Nat.cast_one, div_one]; push_cast; exact Int.lt_floor_add_one α
  | succ k ih =>
    obtain ⟨p₁, p₂, q₁, q₂, hq₁, hq₂, hsum, hdet, hlo, hhi⟩ := ih
    have hne : α ≠ ((p₁ + p₂ : ℤ) : ℝ) / ((q₁ + q₂ : ℕ) : ℝ) := by
      intro heq
      exact hα ⟨((p₁ + p₂ : ℤ) / ((q₁ + q₂ : ℕ) : ℚ) : ℚ), by push_cast at heq ⊢; exact heq.symm⟩
    rcases lt_or_gt_of_ne hne with hlt | hgt
    · refine ⟨p₁, p₁ + p₂, q₁, q₁ + q₂, hq₁, by omega, by omega, ?_, hlo, hlt⟩
      push_cast; linarith
    · refine ⟨p₁ + p₂, p₂, q₁ + q₂, q₂, by omega, hq₂, by omega, ?_, hgt, hhi⟩
      push_cast; linarith

theorem thm_W3_13B_3_golden_diophantine_and_hurwitz_optimality :
    (∀ k : ℕ, 1 ≤ k → ∀ m : ℤ,
      2 / (Real.sqrt 5 * (k : ℝ) + Real.sqrt (5 * (k : ℝ) ^ 2 + 4)) ≤ |(k : ℝ) * phiInv - (m : ℝ)| ∧
      1 / (Real.sqrt 5 * (k : ℝ) + 1 / 2) ≤ |(k : ℝ) * phiInv - (m : ℝ)|) ∧
    (∀ j : ℕ, 1 ≤ j →
      |(Nat.fib (2 * j) : ℝ) * phiInv - (Nat.fib (2 * j - 1) : ℝ)| =
        2 / (Real.sqrt 5 * (Nat.fib (2 * j) : ℝ) + Real.sqrt (5 * (Nat.fib (2 * j) : ℝ) ^ 2 + 4))) ∧
    (∀ α : ℝ, Irrational α → ∀ Q : ℕ, 1 ≤ Q →
      ∃ (q : ℕ) (p : ℤ), Q ≤ q ∧ |(q : ℝ) * α - (p : ℝ)| < 1 / (Real.sqrt 5 * (q : ℝ))) := by
  have hsq5 : (Real.sqrt 5) ^ 2 = 5 := Real.sq_sqrt (by norm_num)
  refine ⟨?_, ?_, ?_⟩
  · intro k hk m
    have hk_pos : (0 : ℝ) < (k : ℝ) := Nat.cast_pos.mpr (by omega)
    set Nz : ℤ := m ^ 2 + (k : ℤ) * m - (k : ℤ) ^ 2
    have hNz_ne : Nz ≠ 0 := by
      intro h0
      have h4 : (2 * m + (k : ℤ)) ^ 2 = 5 * (k : ℤ) ^ 2 := by
        have hmul0 : 4 * Nz = 0 := by rw [h0]; norm_num
        simp only [Nz] at hmul0
        linarith
      have hrat : Real.sqrt 5 = (|((2 * m + (k : ℤ) : ℚ) / (k : ℚ))| : ℝ) := by
        have hk_ne : (k : ℝ) ≠ 0 := ne_of_gt hk_pos
        have hsq : (|((2 * m + (k : ℤ) : ℚ) / (k : ℚ))| : ℝ) ^ 2 = 5 := by
          rw [sq_abs]
          push_cast
          have h4r : (2 * (m : ℝ) + (k : ℝ)) ^ 2 = 5 * (k : ℝ) ^ 2 := by exact_mod_cast h4
          field_simp [hk_ne]; linarith
        have hnn : 0 ≤ (|((2 * m + (k : ℤ) : ℚ) / (k : ℚ))| : ℝ) := by positivity
        nlinarith [Real.sqrt_nonneg 5]
      exact (Nat.Prime.irrational_sqrt (show Nat.Prime 5 by norm_num))
        ⟨|((2 * m + (k : ℤ) : ℚ) / (k : ℚ))|, by push_cast at hrat ⊢; exact hrat.symm⟩
    have hNz_abs : (1 : ℝ) ≤ |(Nz : ℝ)| := by
      have : (1 : ℤ) ≤ |Nz| := Int.one_le_abs hNz_ne
      exact_mod_cast this
    have hprod : ((m : ℝ) - (k : ℝ) * phiInv) * ((m : ℝ) + (k : ℝ) * Real.goldenRatio) = (Nz : ℝ) := by
      simp only [Nz]; push_cast
      rw [phiInv_eq, Real.goldenRatio]
      nlinarith [hsq5]
    set δ : ℝ := (k : ℝ) * phiInv - (m : ℝ)
    have hconj : (m : ℝ) + (k : ℝ) * Real.goldenRatio = (k : ℝ) * Real.sqrt 5 - δ := by
      simp only [δ, phiInv_eq, Real.goldenRatio]; ring
    have hnorm : (1 : ℝ) ≤ |δ| * (Real.sqrt 5 * (k : ℝ) + |δ|) := by
      have h1 : |(Nz : ℝ)| = |δ| * |(k : ℝ) * Real.sqrt 5 - δ| := by
        rw [← hprod, abs_mul, show (m : ℝ) - (k : ℝ) * phiInv = -δ by simp only [δ]; ring,
          abs_neg, hconj]
      have h2 : |(k : ℝ) * Real.sqrt 5 - δ| ≤ Real.sqrt 5 * (k : ℝ) + |δ| := by
        calc |(k : ℝ) * Real.sqrt 5 - δ|
            ≤ |(k : ℝ) * Real.sqrt 5| + |δ| := abs_sub _ _
          _ = Real.sqrt 5 * (k : ℝ) + |δ| := by rw [abs_of_pos (by positivity)]; ring
      have h3 : |δ| * |(k : ℝ) * Real.sqrt 5 - δ| ≤ |δ| * (Real.sqrt 5 * (k : ℝ) + |δ|) :=
        mul_le_mul_of_nonneg_left h2 (abs_nonneg δ)
      linarith
    have hsq_rad : (Real.sqrt (5 * (k : ℝ) ^ 2 + 4)) ^ 2 = 5 * (k : ℝ) ^ 2 + 4 :=
      Real.sq_sqrt (by positivity)
    have hrad_le : Real.sqrt (5 * (k : ℝ) ^ 2 + 4) ≤ 2 * |δ| + Real.sqrt 5 * (k : ℝ) := by
      have hsq_ge : (Real.sqrt (5 * (k : ℝ) ^ 2 + 4)) ^ 2 ≤ (2 * |δ| + Real.sqrt 5 * (k : ℝ)) ^ 2 := by
        rw [hsq_rad]; nlinarith [hsq5, hnorm]
      have hposB : 0 ≤ 2 * |δ| + Real.sqrt 5 * (k : ℝ) := by positivity
      nlinarith [Real.sqrt_nonneg (5 * (k : ℝ) ^ 2 + 4), hposB, hsq_ge]
    have hden_pos : 0 < Real.sqrt 5 * (k : ℝ) + Real.sqrt (5 * (k : ℝ) ^ 2 + 4) := by positivity
    have hlb1 : 2 / (Real.sqrt 5 * (k : ℝ) + Real.sqrt (5 * (k : ℝ) ^ 2 + 4)) ≤ |δ| := by
      rw [div_le_iff₀ hden_pos]
      have hdiff : (Real.sqrt (5 * (k : ℝ) ^ 2 + 4) - Real.sqrt 5 * (k : ℝ)) *
          (Real.sqrt 5 * (k : ℝ) + Real.sqrt (5 * (k : ℝ) ^ 2 + 4)) = 4 := by
        nlinarith [hsq5, hsq_rad]
      nlinarith
    have hlb2 : 1 / (Real.sqrt 5 * (k : ℝ) + 1 / 2) ≤
        2 / (Real.sqrt 5 * (k : ℝ) + Real.sqrt (5 * (k : ℝ) ^ 2 + 4)) := by
      rw [div_le_div_iff₀ (by positivity) hden_pos]
      have hk1 : (1 : ℝ) ≤ (k : ℝ) := Nat.one_le_cast.mpr hk
      have hs5_gt : (2 : ℝ) < Real.sqrt 5 := by rw [Real.lt_sqrt (by norm_num)]; norm_num
      have hrad_ub : Real.sqrt (5 * (k : ℝ) ^ 2 + 4) ≤ Real.sqrt 5 * (k : ℝ) + 1 := by
        nlinarith [Real.sqrt_nonneg (5 * (k : ℝ) ^ 2 + 4)]
      linarith
    exact ⟨hlb1, le_trans hlb2 hlb1⟩
  · intro j hj
    have hres := fib_golden_residual (2 * j) (by omega)
    have hsign : (-1 : ℝ) ^ (2 * j + 1) = -1 := by
      rw [pow_succ, pow_mul, neg_one_sq, one_pow]; norm_num
    rw [hsign] at hres
    have hphi_pos : 0 < phiInv := by rw [phiInv]; exact inv_pos.mpr Real.goldenRatio_pos
    have hneg : (Nat.fib (2 * j) : ℝ) * phiInv - (Nat.fib (2 * j - 1) : ℝ) < 0 := by
      rw [hres]; have : 0 < phiInv ^ (2 * j) := pow_pos hphi_pos _; linarith
    set δ : ℝ := (Nat.fib (2 * j - 1) : ℝ) - (Nat.fib (2 * j) : ℝ) * phiInv
    have hδ_pos : 0 < δ := by simp only [δ]; linarith
    have habs : |(Nat.fib (2 * j) : ℝ) * phiInv - (Nat.fib (2 * j - 1) : ℝ)| = δ := by
      rw [abs_of_neg hneg]; simp only [δ]; ring
    rw [habs]
    have hcas : ((Nat.fib (2 * j - 1) : ℝ) ^ 2 +
        (Nat.fib (2 * j) : ℝ) * (Nat.fib (2 * j - 1) : ℝ) - (Nat.fib (2 * j) : ℝ) ^ 2) = 1 := by
      exact_mod_cast cassini_even_int j hj
    have hprod : δ * (δ + Real.sqrt 5 * (Nat.fib (2 * j) : ℝ)) = 1 := by
      have hconj : δ + Real.sqrt 5 * (Nat.fib (2 * j) : ℝ) =
          (Nat.fib (2 * j - 1) : ℝ) + (Nat.fib (2 * j) : ℝ) * Real.goldenRatio := by
        simp only [δ, phiInv_eq, Real.goldenRatio]; ring
      rw [hconj]
      simp only [δ, phiInv_eq, Real.goldenRatio]
      nlinarith [hsq5, hcas]
    have hden_pos : 0 < Real.sqrt 5 * (Nat.fib (2 * j) : ℝ) +
        Real.sqrt (5 * (Nat.fib (2 * j) : ℝ) ^ 2 + 4) := by positivity
    rw [eq_div_iff (ne_of_gt hden_pos)]
    have hsq_rad : (Real.sqrt (5 * (Nat.fib (2 * j) : ℝ) ^ 2 + 4)) ^ 2 =
        5 * (Nat.fib (2 * j) : ℝ) ^ 2 + 4 := Real.sq_sqrt (by positivity)
    have hrad_eq : Real.sqrt (5 * (Nat.fib (2 * j) : ℝ) ^ 2 + 4) =
        2 * δ + Real.sqrt 5 * (Nat.fib (2 * j) : ℝ) := by
      have hpos_r : 0 ≤ 2 * δ + Real.sqrt 5 * (Nat.fib (2 * j) : ℝ) := by positivity
      have hsq_eq : (2 * δ + Real.sqrt 5 * (Nat.fib (2 * j) : ℝ)) ^ 2 =
          5 * (Nat.fib (2 * j) : ℝ) ^ 2 + 4 := by nlinarith [hsq5, hprod]
      nlinarith [Real.sqrt_nonneg (5 * (Nat.fib (2 * j) : ℝ) ^ 2 + 4)]
    rw [hrad_eq]; linarith
  · intro α hα Q hQ
    -- Construct positive lower margin δ_Q > 0 separating α from all rationals with denominator < Q
    have hmargin : ∃ δ : ℝ, 0 < δ ∧
        ∀ (q : ℕ) (p : ℤ), 1 ≤ q → q < Q → δ ≤ |α - (p : ℝ) / (q : ℝ)| := by
      have hstep : ∀ M : ℕ, ∃ δ : ℝ, 0 < δ ∧
          ∀ (q : ℕ) (p : ℤ), 1 ≤ q → q < M → δ ≤ |α - (p : ℝ) / (q : ℝ)| := by
        intro M
        induction M with
        | zero => exact ⟨1, one_pos, fun _ _ _ h => absurd h (Nat.not_lt_zero _)⟩
        | succ m ih =>
          obtain ⟨δ₀, hδ₀, hih⟩ := ih
          by_cases hm0 : m = 0
          · subst hm0; exact ⟨1, one_pos, fun q _ hq1 hqm => by omega⟩
          · have hm_pos : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr (Nat.pos_of_ne_zero hm0)
            let p0 : ℤ := round ((m : ℝ) * α)
            have hp0_pos : 0 < |α - (p0 : ℝ) / (m : ℝ)| := by
              rw [abs_pos, sub_ne_zero]
              intro heq
              exact hα ⟨((p0 : ℚ) / (m : ℚ)), by push_cast; exact heq.symm⟩
            refine ⟨min δ₀ |α - (p0 : ℝ) / (m : ℝ)|, lt_min hδ₀ hp0_pos, ?_⟩
            intro q p hq1 hqm
            rcases Nat.lt_or_eq_of_le (Nat.lt_succ_iff.mp hqm) with hlt | rfl
            · exact le_trans (min_le_left _ _) (hih q p hq1 hlt)
            · apply le_trans (min_le_right _ _)
              have hnearest : |(q : ℝ) * α - (p0 : ℝ)| ≤ |(q : ℝ) * α - (p : ℝ)| := by
                have h1 : |(q : ℝ) * α - (p0 : ℝ)| ≤ 1 / 2 := abs_sub_round ((q : ℝ) * α)
                by_cases hpp : p = p0
                · rw [hpp]
                · have hdist : (1 : ℝ) ≤ |(p : ℝ) - (p0 : ℝ)| := by
                    have : (1 : ℤ) ≤ |p - p0| := Int.one_le_abs (sub_ne_zero.mpr hpp)
                    exact_mod_cast this
                  have htri : |(p : ℝ) - (p0 : ℝ)| ≤ |(q : ℝ) * α - (p : ℝ)| + |(q : ℝ) * α - (p0 : ℝ)| := by
                    calc |(p : ℝ) - (p0 : ℝ)|
                        = |((q : ℝ) * α - (p0 : ℝ)) - ((q : ℝ) * α - (p : ℝ))| := by ring_nf
                      _ ≤ |(q : ℝ) * α - (p0 : ℝ)| + |(q : ℝ) * α - (p : ℝ)| := abs_sub _ _
                      _ = |(q : ℝ) * α - (p : ℝ)| + |(q : ℝ) * α - (p0 : ℝ)| := add_comm _ _
                  linarith
              have hdiv := div_le_div_of_nonneg_right hnearest (le_of_lt hm_pos)
              have hl : |(q : ℝ) * α - (p0 : ℝ)| / (q : ℝ) = |α - (p0 : ℝ) / (q : ℝ)| := by
                calc |(q : ℝ) * α - (p0 : ℝ)| / (q : ℝ)
                    = |(q : ℝ) * α - (p0 : ℝ)| / |(q : ℝ)| := by rw [abs_of_pos hm_pos]
                  _ = |((q : ℝ) * α - (p0 : ℝ)) / (q : ℝ)| := (abs_div _ _).symm
                  _ = |α - (p0 : ℝ) / (q : ℝ)| := by congr 1; field_simp
              have hr : |(q : ℝ) * α - (p : ℝ)| / (q : ℝ) = |α - (p : ℝ) / (q : ℝ)| := by
                calc |(q : ℝ) * α - (p : ℝ)| / (q : ℝ)
                    = |(q : ℝ) * α - (p : ℝ)| / |(q : ℝ)| := by rw [abs_of_pos hm_pos]
                  _ = |((q : ℝ) * α - (p : ℝ)) / (q : ℝ)| := (abs_div _ _).symm
                  _ = |α - (p : ℝ) / (q : ℝ)| := by congr 1; field_simp
              linarith
      exact hstep Q
    obtain ⟨δ, hδ_pos, hδ_lb⟩ := hmargin
    set K : ℕ := Nat.ceil (1 / δ) + 1
    obtain ⟨p₁, p₂, q₁, q₂, hq₁, hq₂, hsum, hdet, hlo, hhi⟩ := exists_farey_straddle_large α hα K
    have hprod_ge : K + 1 ≤ q₁ * q₂ := by
      have : (q₁ - 1) * (q₂ - 1) ≥ 0 := Nat.zero_le _
      have hmul : q₁ * q₂ + 1 ≥ q₁ + q₂ := by nlinarith
      omega
    have hgap_lt : 1 / ((q₁ : ℝ) * (q₂ : ℝ)) < δ := by
      have hK_gt : 1 / δ < (K + 1 : ℕ) := by
        have h1 : 1 / δ ≤ (Nat.ceil (1 / δ) : ℝ) := Nat.le_ceil _
        simp only [K]; push_cast; linarith
      have hprod_r : ((K + 1 : ℕ) : ℝ) ≤ (q₁ : ℝ) * (q₂ : ℝ) := by exact_mod_cast hprod_ge
      have h1 : 1 / δ < (q₁ : ℝ) * (q₂ : ℝ) := lt_of_lt_of_le hK_gt hprod_r
      rw [div_lt_iff₀ (by positivity)]
      have h2 := (div_lt_iff₀ hδ_pos).mp h1
      linarith
    have hgap_eq : (p₂ : ℝ) / (q₂ : ℝ) - (p₁ : ℝ) / (q₁ : ℝ) = 1 / ((q₁ : ℝ) * (q₂ : ℝ)) := by
      have hdet_r : (p₂ : ℝ) * (q₁ : ℝ) - (p₁ : ℝ) * (q₂ : ℝ) = 1 := by exact_mod_cast hdet
      have hq1_ne : (q₁ : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
      have hq2_ne : (q₂ : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
      field_simp; linarith
    have hq₁_ge : Q ≤ q₁ := by
      by_contra hlt; push Not at hlt
      have hlb := hδ_lb q₁ p₁ hq₁ hlt
      rw [abs_of_pos (by linarith)] at hlb
      linarith
    have hq₂_ge : Q ≤ q₂ := by
      by_contra hlt; push Not at hlt
      have hlb := hδ_lb q₂ p₂ hq₂ hlt
      rw [abs_of_neg (by linarith)] at hlb
      linarith
    rcases farey_hurwitz_triple α hα p₁ p₂ q₁ q₂ hq₁ hq₂ hdet hlo hhi with h1 | h2 | h3
    · exact ⟨q₁, p₁, hq₁_ge, h1⟩
    · exact ⟨q₂, p₂, hq₂_ge, h2⟩
    · exact ⟨q₁ + q₂, p₁ + p₂, by omega, h3⟩

private lemma fib_ge_golden_pow (k : ℕ) (hk : 2 ≤ k) :
    Real.goldenRatio ^ (k - 2) ≤ (Nat.fib k : ℝ) := by
  induction k using Nat.strong_induction_on with
  | ind n ih =>
    rcases n with _ | _ | r
    · omega
    · omega
    · rcases r with _ | _ | s
      · simp
      · simp [Nat.fib_add_two]
        linarith [Real.goldenRatio_lt_two]
      · have h1 := ih (s + 3) (by omega) (by omega)
        have h2 := ih (s + 2) (by omega) (by omega)
        have hrec : (Nat.fib (s + 4) : ℝ) = (Nat.fib (s + 3) : ℝ) + (Nat.fib (s + 2) : ℝ) := by
          have h' : Nat.fib (s + 4) = Nat.fib (s + 3) + Nat.fib (s + 2) := by
            rw [show s + 4 = (s + 2) + 2 by omega, Nat.fib_add_two, add_comm]
          exact_mod_cast h'
        have hpow : Real.goldenRatio ^ (s + 2) =
            Real.goldenRatio ^ (s + 1) + Real.goldenRatio ^ s := by
          have := Real.goldenRatio_pow_sub_goldenRatio_pow s
          linarith
        simp only [show s + 1 + 1 + 2 = s + 4 by omega, show s + 4 - 2 = s + 2 by omega]
        simp only [show s + 3 - 2 = s + 1 by omega] at h1
        simp only [show s + 2 - 2 = s by omega] at h2
        linarith

private lemma zeckendorf_head_ge_two_mul_len :
    ∀ l : List ℕ, l.IsZeckendorfRep → ∀ k tail, l = k :: tail → 2 * l.length ≤ k := by
  intro l
  induction l with
  | nil => intro _ _ _ h; cases h
  | cons a tl ih =>
    intro hrep k tail heq
    cases heq
    cases tl with
    | nil =>
      have ha2 : 2 ≤ a := by
        simpa [List.IsZeckendorfRep] using hrep
      simp; omega
    | cons b tl' =>
      simp only [List.IsZeckendorfRep, List.cons_append, List.isChain_cons_cons] at hrep
      have htail_rep : (b :: tl').IsZeckendorfRep := by
        simp only [List.IsZeckendorfRep, List.cons_append]
        exact hrep.2
      have hgap : b + 2 ≤ a := hrep.1
      have htl := ih htail_rep b tl' rfl
      simp only [List.length_cons] at htl ⊢
      omega

private lemma fib_mul_phiInv_pow_lt_one (m : ℕ) (_hm : 2 ≤ m) :
    (Nat.fib m : ℝ) * phiInv ^ m < 1 := by
  rw [Real.coe_fib_eq]
  have hphi_pos : 0 < Real.goldenRatio := Real.goldenRatio_pos
  have hphi_gt1 : 1 < Real.goldenRatio := Real.one_lt_goldenRatio
  have h1 : Real.goldenRatio ^ m * phiInv ^ m = 1 := by
    rw [← mul_pow, phiInv, mul_inv_cancel₀ (ne_of_gt hphi_pos), one_pow]
  have h2 : |Real.goldenConj ^ m * phiInv ^ m| ≤ 1 := by
    rw [← mul_pow, abs_pow, abs_mul, phiInv, Real.inv_goldenRatio, abs_neg]
    have hlt : |Real.goldenConj| < 1 := by
      rw [abs_lt]; exact ⟨Real.neg_one_lt_goldenConj, by linarith [Real.goldenConj_neg]⟩
    have hprod : |Real.goldenConj| * |Real.goldenConj| ≤ 1 := by nlinarith [abs_nonneg Real.goldenConj]
    exact pow_le_one₀ (by positivity) hprod
  have hs5 : (2 : ℝ) < Real.sqrt 5 := by rw [Real.lt_sqrt (by norm_num)]; norm_num
  have hexp : (Real.goldenRatio ^ m - Real.goldenConj ^ m) / Real.sqrt 5 * phiInv ^ m =
      (1 - Real.goldenConj ^ m * phiInv ^ m) / Real.sqrt 5 := by
    rw [div_mul_eq_mul_div, sub_mul, h1]
  rw [hexp, div_lt_one (by positivity)]
  linarith [(abs_le.mp h2).1]

private lemma uniform_grid_plus_same_sign_perturb_discrepancy
    (M : ℕ) (hM : 1 ≤ M) (r : ℕ) (hcop : Nat.Coprime r M)
    (x0 a b : ℝ) (ha : 0 ≤ a) (hab : a ≤ b) (hb : b ≤ 1)
    (ε : ℕ → ℝ) (hε_sign : (∀ t < M, 0 ≤ ε t ∧ ε t < 1 / (M : ℝ)) ∨
                            (∀ t < M, -(1 / (M : ℝ)) < ε t ∧ ε t ≤ 0)) :
    |(((Finset.range M).filter (fun t : ℕ =>
        a ≤ Int.fract (x0 + (t : ℝ) * ((r : ℝ) / (M : ℝ)) + ε t) ∧
        Int.fract (x0 + (t : ℝ) * ((r : ℝ) / (M : ℝ)) + ε t) < b)).card : ℝ) -
      (M : ℝ) * (b - a)| ≤ 2 := by
  have hM_pos : (0 : ℝ) < (M : ℝ) := Nat.cast_pos.mpr (by omega)
  have hM_ne : (M : ℝ) ≠ 0 := ne_of_gt hM_pos
  set y0 : ℝ := Int.fract x0
  set z0 : ℤ := ⌈(M : ℝ) * (a - y0)⌉
  -- Map each t ∈ Finset.range M to its unique aligned index i ∈ Finset.range M such that
  -- (z0 + i) ≡ t * r (mod M), i.e., u_t := y0 + (z0 + i)/M ∈ [a, a + 1) and fract(u_t) = fract(x0 + t*r/M)!
  have hbij : ∃ σ : ℕ → ℕ,
      (∀ t ∈ Finset.range M, σ t ∈ Finset.range M) ∧
      (∀ t₁ ∈ Finset.range M, ∀ t₂ ∈ Finset.range M, σ t₁ = σ t₂ → t₁ = t₂) ∧
      (∀ i ∈ Finset.range M, ∃ t ∈ Finset.range M, σ t = i) ∧
      (∀ t ∈ Finset.range M,
        Int.fract (x0 + (t : ℝ) * ((r : ℝ) / (M : ℝ)) + ε t) =
          Int.fract (y0 + ((z0 + (σ t : ℤ) : ℤ) : ℝ) / (M : ℝ) + ε t)) := by
    let σ : ℕ → ℕ := fun t => Int.toNat (((t : ℤ) * (r : ℤ) - z0) % (M : ℤ))
    have hM_zpos : (0 : ℤ) < (M : ℤ) := Int.natCast_pos.mpr (by omega)
    have hσ_mem : ∀ t ∈ Finset.range M, σ t ∈ Finset.range M := by
      intro t _
      rw [Finset.mem_range]
      have h1 : 0 ≤ ((t : ℤ) * (r : ℤ) - z0) % (M : ℤ) := Int.emod_nonneg _ (ne_of_gt hM_zpos)
      have h2 : ((t : ℤ) * (r : ℤ) - z0) % (M : ℤ) < (M : ℤ) := Int.emod_lt_of_pos _ hM_zpos
      simp only [σ]; omega
    have hσ_mod : ∀ t : ℕ, ((z0 + (σ t : ℤ)) : ℤ) ≡ (t : ℤ) * (r : ℤ) [ZMOD (M : ℤ)] := by
      intro t
      have h1 : 0 ≤ ((t : ℤ) * (r : ℤ) - z0) % (M : ℤ) := Int.emod_nonneg _ (ne_of_gt hM_zpos)
      have hcoe : (σ t : ℤ) = ((t : ℤ) * (r : ℤ) - z0) % (M : ℤ) := Int.toNat_of_nonneg h1
      rw [Int.ModEq, hcoe, Int.add_emod, Int.emod_emod, ← Int.add_emod]
      congr 1; ring
    have hσ_inj : ∀ t₁ ∈ Finset.range M, ∀ t₂ ∈ Finset.range M, σ t₁ = σ t₂ → t₁ = t₂ := by
      intro t₁ ht₁ t₂ ht₂ heq
      rw [Finset.mem_range] at ht₁ ht₂
      have hm1 := hσ_mod t₁
      have hm2 := hσ_mod t₂
      rw [heq] at hm1
      have htr : (t₁ : ℤ) * (r : ℤ) ≡ (t₂ : ℤ) * (r : ℤ) [ZMOD (M : ℤ)] := hm1.symm.trans hm2
      have hdiv : (M : ℤ) ∣ ((t₁ : ℤ) - (t₂ : ℤ)) * (r : ℤ) := by
        have h := Int.modEq_iff_dvd.mp htr.symm
        convert h using 1; ring
      have hcop_z : IsCoprime (M : ℤ) (r : ℤ) := (Nat.coprime_comm.mp hcop).isCoprime
      have hdiv' : (M : ℤ) ∣ (t₁ : ℤ) - (t₂ : ℤ) := hcop_z.dvd_of_dvd_mul_right hdiv
      have hlt : |(t₁ : ℤ) - (t₂ : ℤ)| < (M : ℤ) := by
        rw [abs_lt]; constructor <;> omega
      have hzero : (t₁ : ℤ) - (t₂ : ℤ) = 0 := by
        obtain ⟨c, hc⟩ := hdiv'
        by_contra hne
        have hcne : c ≠ 0 := by intro hc0; rw [hc0, mul_zero] at hc; exact hne hc
        have hc1 : 1 ≤ |c| := Int.one_le_abs hcne
        have hmul : (M : ℤ) ≤ |(t₁ : ℤ) - (t₂ : ℤ)| := by
          rw [hc, abs_mul, abs_of_pos hM_zpos]; nlinarith
        omega
      omega
    have hσ_surj : ∀ i ∈ Finset.range M, ∃ t ∈ Finset.range M, σ t = i := by
      have himg : (Finset.range M).image σ = Finset.range M := by
        apply Finset.eq_of_subset_of_card_le
        · intro y hy; obtain ⟨t, ht, rfl⟩ := Finset.mem_image.mp hy; exact hσ_mem t ht
        · rw [Finset.card_image_of_injOn (fun t₁ ht₁ t₂ ht₂ h => hσ_inj t₁ ht₁ t₂ ht₂ h)]
      intro i hi
      rw [← himg] at hi
      exact Finset.mem_image.mp hi
    refine ⟨σ, hσ_mem, hσ_inj, hσ_surj, ?_⟩
    intro t _
    have hmod := hσ_mod t
    obtain ⟨q, hq⟩ := Int.modEq_iff_dvd.mp hmod.symm
    have hdiff : x0 + (t : ℝ) * ((r : ℝ) / (M : ℝ)) + ε t =
        (y0 + ((z0 + (σ t : ℤ) : ℤ) : ℝ) / (M : ℝ) + ε t) + ((⌊x0⌋ - q : ℤ) : ℝ) := by
      have hqr : (z0 : ℝ) + (σ t : ℝ) - (t : ℝ) * (r : ℝ) = (M : ℝ) * (q : ℝ) := by
        have hq' : ((z0 + (σ t : ℤ) - (t : ℤ) * (r : ℤ) : ℤ) : ℝ) = (((M : ℤ) * q : ℤ) : ℝ) := by
          exact_mod_cast hq
        push_cast at hq'; linarith
      have hx0 : x0 = y0 + (⌊x0⌋ : ℝ) := by simp only [y0, Int.fract]; ring
      push_cast
      conv_lhs => rw [hx0]
      field_simp [hM_ne]
      linarith
    rw [hdiff, Int.fract_add_intCast]
  obtain ⟨σ, hσ_mem, hσ_inj, hσ_surj, hσ_eq⟩ := hbij
  let u : ℕ → ℝ := fun i => y0 + ((z0 + (i : ℤ) : ℤ) : ℝ) / (M : ℝ)
  have hu_step : ∀ i : ℕ, u i = u 0 + (i : ℝ) / (M : ℝ) := by
    intro i; simp only [u]; push_cast; ring
  have hu0_lo : a ≤ u 0 := by
    simp only [u, Nat.cast_zero, add_zero]
    have hceil : (M : ℝ) * (a - y0) ≤ (z0 : ℝ) := Int.le_ceil _
    have hdiv := div_le_div_of_nonneg_right hceil (le_of_lt hM_pos)
    rw [mul_div_cancel_left₀ _ hM_ne] at hdiv
    linarith
  have hu0_hi : u 0 < a + 1 / (M : ℝ) := by
    simp only [u, Nat.cast_zero, add_zero]
    have hceil : (z0 : ℝ) < (M : ℝ) * (a - y0) + 1 := Int.ceil_lt_add_one _
    have hdiv := div_lt_div_of_pos_right hceil hM_pos
    have : ((M : ℝ) * (a - y0) + 1) / (M : ℝ) = a - y0 + 1 / (M : ℝ) := by field_simp
    linarith
  have hu_lt_a1 : ∀ i < M, u i < a + 1 := by
    intro i hi
    rw [hu_step i]
    have hi1 : (i : ℝ) ≤ (M : ℝ) - 1 := by
      have : i + 1 ≤ M := hi
      have : (i : ℝ) + 1 ≤ (M : ℝ) := by exact_mod_cast this
      linarith
    have hdiv : (i : ℝ) / (M : ℝ) ≤ 1 - 1 / (M : ℝ) := by
      rw [show 1 - 1 / (M : ℝ) = ((M : ℝ) - 1) / (M : ℝ) by field_simp]
      exact div_le_div_of_nonneg_right hi1 (le_of_lt hM_pos)
    linarith
  -- Key characterization of fract x ∈ [a, b) for x ∈ [a, a + 1):
  have hfract_iff : ∀ x : ℝ, a ≤ x → x < a + 1 →
      ((a ≤ Int.fract x ∧ Int.fract x < b) ↔ x < b) := by
    intro x hax hxa1
    by_cases hx1 : x < 1
    · rw [Int.fract_eq_self.mpr ⟨by linarith, hx1⟩]
      exact ⟨fun h => h.2, fun h => ⟨hax, h⟩⟩
    · push Not at hx1
      have hfx : Int.fract x = x - 1 := by
        have hstep : x = (x - 1) + ((1 : ℤ) : ℝ) := by push_cast; ring
        conv_lhs => rw [hstep]
        rw [Int.fract_add_intCast, Int.fract_eq_self.mpr ⟨by linarith, by linarith⟩]
      rw [hfx]
      constructor
      · intro ⟨h1, _⟩; linarith
      · intro hxb; linarith
  -- Count of unperturbed aligned points u i < b for i < M:
  let S_unif := (Finset.range M).filter (fun i : ℕ => u i < b)
  have h_unif_bound : |((S_unif.card : ℝ)) - (M : ℝ) * (b - a)| ≤ 1 := by
    set w : ℤ := ⌈(M : ℝ) * (b - y0)⌉
    have hz_le_w : z0 ≤ w := Int.ceil_mono (mul_le_mul_of_nonneg_left (by linarith) (le_of_lt hM_pos))
    have hw_sub_le : w - z0 ≤ (M : ℤ) := by
      have h1 : (M : ℝ) * (b - y0) ≤ (M : ℝ) * (a - y0) + (M : ℝ) := by nlinarith
      have h2 : (M : ℝ) * (b - y0) ≤ ((z0 + (M : ℤ) : ℤ) : ℝ) := by
        have := Int.le_ceil ((M : ℝ) * (a - y0))
        push_cast; linarith
      have h3 : w ≤ z0 + (M : ℤ) := Int.ceil_le.mpr h2
      omega
    set K : ℕ := Int.toNat (w - z0)
    have hK_le : K ≤ M := by omega
    have hK_eq : (K : ℤ) = w - z0 := Int.toNat_of_nonneg (by omega)
    have hS_eq : S_unif = Finset.range K := by
      ext i
      simp only [S_unif, Finset.mem_filter, Finset.mem_range]
      constructor
      · intro ⟨hiM, hub⟩
        have hlt : (z0 : ℝ) + (i : ℝ) < (M : ℝ) * (b - y0) := by
          simp only [u] at hub
          have h1 := (div_lt_iff₀ hM_pos).mp (by linarith : ((z0 + (i : ℤ) : ℤ) : ℝ) / (M : ℝ) < b - y0)
          push_cast at h1; linarith
        have hzi : z0 + (i : ℤ) < w := by
          by_contra hge; push Not at hge
          have h1 : (M : ℝ) * (b - y0) ≤ (w : ℝ) := Int.le_ceil _
          have h2 : (w : ℝ) ≤ (z0 : ℝ) + (i : ℝ) := by
            have : (w : ℝ) ≤ ((z0 + (i : ℤ) : ℤ) : ℝ) := by exact_mod_cast hge
            push_cast at this; exact this
          linarith
        omega
      · intro hiK
        refine ⟨by omega, ?_⟩
        simp only [u]
        have hzi : z0 + (i : ℤ) < w := by omega
        have hlt : ((z0 + (i : ℤ) : ℤ) : ℝ) < (M : ℝ) * (b - y0) := by
          by_contra hge; push Not at hge
          have hle : w ≤ z0 + (i : ℤ) := Int.ceil_le.mpr hge
          omega
        have hdiv := div_lt_div_of_pos_right hlt hM_pos
        rw [mul_div_cancel_left₀ _ hM_ne] at hdiv
        linarith
    rw [hS_eq, Finset.card_range]
    have hKr : (K : ℝ) = (w : ℝ) - (z0 : ℝ) := by exact_mod_cast hK_eq
    rw [hKr]
    have hz1 : (M : ℝ) * (a - y0) ≤ (z0 : ℝ) := Int.le_ceil _
    have hz2 : (z0 : ℝ) < (M : ℝ) * (a - y0) + 1 := Int.ceil_lt_add_one _
    have hw1 : (M : ℝ) * (b - y0) ≤ (w : ℝ) := Int.le_ceil _
    have hw2 : (w : ℝ) < (M : ℝ) * (b - y0) + 1 := Int.ceil_lt_add_one _
    rw [abs_le]
    constructor <;> linarith
  -- Compare perturbed count to unperturbed count S_unif.card via σ: |cnt_pert - S_unif.card| ≤ 1!
  let S_pert := (Finset.range M).filter (fun t : ℕ =>
      a ≤ Int.fract (x0 + (t : ℝ) * ((r : ℝ) / (M : ℝ)) + ε t) ∧
      Int.fract (x0 + (t : ℝ) * ((r : ℝ) / (M : ℝ)) + ε t) < b)
  let S_pert_img := S_pert.image σ
  have hcard_img : S_pert_img.card = S_pert.card := by
    apply Finset.card_image_of_injOn
    intro t₁ ht₁ t₂ ht₂ h
    exact hσ_inj t₁ (Finset.mem_filter.mp ht₁).1 t₂ (Finset.mem_filter.mp ht₂).1 h
  have hdiff_le_one : |(S_pert.card : ℝ) - (S_unif.card : ℝ)| ≤ 1 := by
    rw [← hcard_img]
    have hdiff_nat : S_pert_img.card ≤ S_unif.card + 1 ∧ S_unif.card ≤ S_pert_img.card + 1 := by
      rcases hε_sign with hpos_ε | hneg_ε
      · -- Case 1: 0 ≤ ε t < 1/M for all t < M
        constructor
        · -- S_pert_img ⊆ insert (M - 1) S_unif
          have hsub : S_pert_img ⊆ insert (M - 1) S_unif := by
            intro i hi
            obtain ⟨t, ht, rfl⟩ := Finset.mem_image.mp hi
            have htM : t < M := Finset.mem_range.mp (Finset.mem_filter.mp ht).1
            have hmem_in := (Finset.mem_filter.mp ht).2
            rw [hσ_eq t (Finset.mem_range.mpr htM)] at hmem_in
            have hσM : σ t < M := Finset.mem_range.mp (hσ_mem t (Finset.mem_range.mpr htM))
            by_cases hlast : σ t = M - 1
            · rw [hlast]; exact Finset.mem_insert_self _ _
            · apply Finset.mem_insert_of_mem
              rw [Finset.mem_filter, Finset.mem_range]
              refine ⟨hσM, ?_⟩
              have hσ_le : (σ t : ℝ) ≤ (M : ℝ) - 2 := by
                have : σ t + 2 ≤ M := by omega
                have : (σ t : ℝ) + 2 ≤ (M : ℝ) := by exact_mod_cast this
                linarith
              have hu_eps_lt : u (σ t) + ε t < a + 1 := by
                rw [hu_step (σ t)]
                have hdiv : (σ t : ℝ) / (M : ℝ) ≤ 1 - 2 / (M : ℝ) := by
                  rw [show 1 - 2 / (M : ℝ) = ((M : ℝ) - 2) / (M : ℝ) by field_simp]
                  exact div_le_div_of_nonneg_right hσ_le (le_of_lt hM_pos)
                have h2M : 2 / (M : ℝ) = 1 / (M : ℝ) + 1 / (M : ℝ) := by ring
                linarith [(hpos_ε t htM).2, hu0_hi, hdiv, h2M]
              have hu_ge : a ≤ u (σ t) + ε t := by
                rw [hu_step (σ t)]
                have : 0 ≤ (σ t : ℝ) / (M : ℝ) := by positivity
                linarith [(hpos_ε t htM).1, hu0_lo]
              have hlt_b : u (σ t) + ε t < b := (hfract_iff _ hu_ge hu_eps_lt).mp hmem_in
              linarith [(hpos_ε t htM).1]
          calc S_pert_img.card ≤ (insert (M - 1) S_unif).card := Finset.card_le_card hsub
            _ ≤ S_unif.card + 1 := Finset.card_insert_le _ _
        · -- S_unif ⊆ insert (S_unif.card - 1) S_pert_img (only the largest i with u i < b can cross b!)
          have hsub : S_unif ⊆ insert (S_unif.card - 1) S_pert_img := by
            intro i hi
            have hiM : i < M := Finset.mem_range.mp (Finset.mem_filter.mp hi).1
            have hui_b : u i < b := (Finset.mem_filter.mp hi).2
            -- If i + 1 ∈ S_unif, then u i + 1/M = u (i + 1) < b, so u i + ε t < b!
            by_cases hnext : i + 1 < M ∧ u (i + 1) < b
            · apply Finset.mem_insert_of_mem
              obtain ⟨t, htM_mem, hσt⟩ := hσ_surj i (Finset.mem_range.mpr hiM)
              have htM : t < M := Finset.mem_range.mp htM_mem
              refine Finset.mem_image.mpr ⟨t, ?_, hσt⟩
              rw [Finset.mem_filter]
              refine ⟨htM_mem, ?_⟩
              rw [hσ_eq t htM_mem, hσt]
              have hu_next : u (i + 1) = u i + 1 / (M : ℝ) := by
                rw [hu_step (i + 1), hu_step i]; push_cast; ring
              have hu_ge : a ≤ u i + ε t := by
                rw [hu_step i]; have : 0 ≤ (i : ℝ) / (M : ℝ) := by positivity
                linarith [(hpos_ε t htM).1, hu0_lo]
              have hu_lt_b : u i + ε t < b := by linarith [(hpos_ε t htM).2, hnext.2]
              exact (hfract_iff _ hu_ge (by linarith)).mpr hu_lt_b
            · -- Otherwise i is the UNIQUE maximum element of S_unif, so i = S_unif.card - 1!
              -- Since S_unif is downward-closed (u j is strictly increasing in j), S_unif = range (i + 1)!
              have hS_eq : S_unif = Finset.range (i + 1) := by
                ext j
                simp only [S_unif, Finset.mem_filter, Finset.mem_range]
                constructor
                · intro ⟨hjM, huj⟩
                  by_contra hge; push Not at hge
                  have hi1M : i + 1 < M := by omega
                  have hi1_le : u (i + 1) ≤ u j := by
                    rw [hu_step (i + 1), hu_step j]
                    have : ((i + 1 : ℕ) : ℝ) ≤ (j : ℝ) := Nat.cast_le.mpr hge
                    have := div_le_div_of_nonneg_right this (le_of_lt hM_pos)
                    linarith
                  exact hnext ⟨hi1M, lt_of_le_of_lt hi1_le huj⟩
                · intro hji
                  refine ⟨by omega, ?_⟩
                  have hj_le : u j ≤ u i := by
                    rw [hu_step j, hu_step i]
                    have : (j : ℝ) ≤ (i : ℝ) := Nat.cast_le.mpr (by omega)
                    have := div_le_div_of_nonneg_right this (le_of_lt hM_pos)
                    linarith
                  exact lt_of_le_of_lt hj_le hui_b
              have hcard_i : S_unif.card = i + 1 := by rw [hS_eq, Finset.card_range]
              rw [show S_unif.card - 1 = i by omega]
              exact Finset.mem_insert_self _ _
          calc S_unif.card ≤ (insert (S_unif.card - 1) S_pert_img).card := Finset.card_le_card hsub
            _ ≤ S_pert_img.card + 1 := Finset.card_insert_le _ _
      · -- Case 2: -1/M < ε t ≤ 0 for all t < M
        constructor
        · -- S_pert_img ⊆ insert S_unif.card S_unif (only the first point above b, i = S_unif.card, can enter!)
          have hsub : S_pert_img ⊆ insert S_unif.card S_unif := by
            intro i hi
            obtain ⟨t, ht, rfl⟩ := Finset.mem_image.mp hi
            have htM : t < M := Finset.mem_range.mp (Finset.mem_filter.mp ht).1
            have hmem_in := (Finset.mem_filter.mp ht).2
            rw [hσ_eq t (Finset.mem_range.mpr htM)] at hmem_in
            have hσM : σ t < M := Finset.mem_range.mp (hσ_mem t (Finset.mem_range.mpr htM))
            by_cases hin : u (σ t) < b
            · exact Finset.mem_insert_of_mem (Finset.mem_filter.mpr ⟨Finset.mem_range.mpr hσM, hin⟩)
            · push Not at hin
              -- Since u (σ t) ≥ b and u (σ t) + ε t < a + 1, we must have σ t = S_unif.card!
              -- First check u (σ t) + ε t ≥ a: if σ t = 0 and u 0 + ε t < a, could it wrap?
              -- Wait: u 0 ≥ a and ε t > -1/M, so if u 0 + ε t < a then a - 1/M < u 0 + ε t < a;
              -- since a ≤ b ≤ 1, fract(u 0 + ε t) is either u 0 + ε t < a (if ≥ 0) or u 0 + ε t + 1 ≥ 1 - 1/M;
              -- wait if a = 0 and u 0 + ε t < 0, fract = u 0 + ε t + 1 ∈ (1 - 1/M, 1) which COULD be < b if b = 1!
              -- If b = 1 and a = 0, then S_unif.card = M, so S_pert_img.card ≤ M ≤ M + 1 trivially!
              -- Handle b - a = 1? Wait: if σ t = 0 and u 0 ≥ b, then b ≤ u 0 < a + 1/M, so S_unif = ∅ (card = 0 = σ t)!
              by_cases hσ0 : σ t = 0
              · -- Since u 0 ≥ b, S_unif = ∅, so S_unif.card = 0 = σ t!
                have hS_empty : S_unif = ∅ := by
                  ext j; simp only [S_unif, Finset.mem_filter, Finset.notMem_empty, iff_false, not_and]
                  intro _
                  rw [hu_step j]
                  have : 0 ≤ (j : ℝ) / (M : ℝ) := by positivity
                  rw [hσ0] at hin; linarith
                rw [hS_empty, Finset.card_empty, hσ0]
                exact Finset.mem_insert_self _ _
              · -- σ t ≥ 1, so u (σ t) + ε t ≥ u 1 - 1/M = u 0 ≥ a!
                have hu_ge : a ≤ u (σ t) + ε t := by
                  rw [hu_step (σ t)]
                  have h1 : (1 : ℝ) ≤ (σ t : ℝ) := Nat.one_le_cast.mpr (by omega)
                  have hdiv : 1 / (M : ℝ) ≤ (σ t : ℝ) / (M : ℝ) :=
                    div_le_div_of_nonneg_right h1 (le_of_lt hM_pos)
                  linarith [(hneg_ε t htM).1, hu0_lo]
                have hu_lt_a1 : u (σ t) + ε t < a + 1 := by
                  linarith [(hneg_ε t htM).2, hu_lt_a1 (σ t) hσM]
                have hlt_b : u (σ t) + ε t < b := (hfract_iff _ hu_ge hu_lt_a1).mp hmem_in
                have hprev_lt : u (σ t - 1) < b := by
                  have hstep : u (σ t) = u (σ t - 1) + 1 / (M : ℝ) := by
                    rw [hu_step (σ t), hu_step (σ t - 1)]
                    have hsub : ((σ t - 1 : ℕ) : ℝ) = (σ t : ℝ) - 1 := by
                      rw [Nat.cast_sub (by omega)]; simp
                    rw [hsub]; ring
                  linarith [(hneg_ε t htM).1]
                -- Thus S_unif = Finset.range (σ t), so S_unif.card = σ t!
                have hS_eq : S_unif = Finset.range (σ t) := by
                  ext j
                  simp only [S_unif, Finset.mem_filter, Finset.mem_range]
                  constructor
                  · intro ⟨_, huj⟩
                    by_contra hge; push Not at hge
                    have hle : u (σ t) ≤ u j := by
                      rw [hu_step (σ t), hu_step j]
                      have : (σ t : ℝ) ≤ (j : ℝ) := Nat.cast_le.mpr hge
                      have := div_le_div_of_nonneg_right this (le_of_lt hM_pos)
                      linarith
                    linarith
                  · intro hj
                    refine ⟨by omega, ?_⟩
                    have hle : u j ≤ u (σ t - 1) := by
                      rw [hu_step j, hu_step (σ t - 1)]
                      have : (j : ℝ) ≤ ((σ t - 1 : ℕ) : ℝ) := Nat.cast_le.mpr (by omega)
                      have := div_le_div_of_nonneg_right this (le_of_lt hM_pos)
                      linarith
                    exact lt_of_le_of_lt hle hprev_lt
                rw [hS_eq, Finset.card_range]
                exact Finset.mem_insert_self _ _
          calc S_pert_img.card ≤ (insert S_unif.card S_unif).card := Finset.card_le_card hsub
            _ ≤ S_unif.card + 1 := Finset.card_insert_le _ _
        · -- S_unif ⊆ insert 0 S_pert_img (only i = 0 can drop below a!)
          have hsub : S_unif ⊆ insert 0 S_pert_img := by
            intro i hi
            have hiM : i < M := Finset.mem_range.mp (Finset.mem_filter.mp hi).1
            have hui_b : u i < b := (Finset.mem_filter.mp hi).2
            by_cases hi0 : i = 0
            · rw [hi0]; exact Finset.mem_insert_self _ _
            · apply Finset.mem_insert_of_mem
              obtain ⟨t, htM_mem, hσt⟩ := hσ_surj i (Finset.mem_range.mpr hiM)
              have htM : t < M := Finset.mem_range.mp htM_mem
              refine Finset.mem_image.mpr ⟨t, ?_, hσt⟩
              rw [Finset.mem_filter]
              refine ⟨htM_mem, ?_⟩
              rw [hσ_eq t htM_mem, hσt]
              have hu_ge : a ≤ u i + ε t := by
                rw [hu_step i]
                have h1 : (1 : ℝ) ≤ (i : ℝ) := Nat.one_le_cast.mpr (by omega)
                have hdiv : 1 / (M : ℝ) ≤ (i : ℝ) / (M : ℝ) :=
                  div_le_div_of_nonneg_right h1 (le_of_lt hM_pos)
                linarith [(hneg_ε t htM).1, hu0_lo]
              have hu_lt_b : u i + ε t < b := by linarith [(hneg_ε t htM).2]
              exact (hfract_iff _ hu_ge (by linarith)).mpr hu_lt_b
          calc S_unif.card ≤ (insert 0 S_pert_img).card := Finset.card_le_card hsub
            _ ≤ S_pert_img.card + 1 := Finset.card_insert_le _ _
    have h1 : (S_pert_img.card : ℝ) ≤ (S_unif.card : ℝ) + 1 := by exact_mod_cast hdiff_nat.1
    have h2 : (S_unif.card : ℝ) ≤ (S_pert_img.card : ℝ) + 1 := by exact_mod_cast hdiff_nat.2
    rw [abs_le]; constructor <;> linarith
  have htri : |(S_pert.card : ℝ) - (M : ℝ) * (b - a)| ≤
      |(S_pert.card : ℝ) - (S_unif.card : ℝ)| + |(S_unif.card : ℝ) - (M : ℝ) * (b - a)| := by
    calc |(S_pert.card : ℝ) - (M : ℝ) * (b - a)|
        = |((S_pert.card : ℝ) - (S_unif.card : ℝ)) + ((S_unif.card : ℝ) - (M : ℝ) * (b - a))| := by
          ring_nf
      _ ≤ |(S_pert.card : ℝ) - (S_unif.card : ℝ)| + |(S_unif.card : ℝ) - (M : ℝ) * (b - a)| :=
          abs_add_le _ _
  linarith

private lemma weylCount_fib_block_discrepancy (m : ℕ) (hm : 2 ≤ m)
    (x0 a b : ℝ) (ha : 0 ≤ a) (hab : a ≤ b) (hb : b ≤ 1) :
    |(weylCount phiInv x0 a b (Nat.fib m) : ℝ) - (Nat.fib m : ℝ) * (b - a)| ≤ 2 := by
  have hM : 1 ≤ Nat.fib m := Nat.fib_pos.mpr (by omega)
  have hcop : Nat.Coprime (Nat.fib (m - 1)) (Nat.fib m) := by
    unfold Nat.Coprime
    rw [← Nat.fib_gcd]
    have hgcd : Nat.gcd (m - 1) m = 1 := by
      have h : m = (m - 1) + 1 := by omega
      conv_lhs => rw [h]
      exact Nat.gcd_self_add_right (m - 1) 1 |>.trans (by simp)
    rw [hgcd, Nat.fib_one]
  have hres := fib_golden_residual m (by omega)
  have hphi_lt := fib_mul_phiInv_pow_lt_one m hm
  have hM_pos : (0 : ℝ) < (Nat.fib m : ℝ) := Nat.cast_pos.mpr (by omega)
  let ε : ℕ → ℝ := fun t => (t : ℝ) * ((-1 : ℝ) ^ (m + 1) * phiInv ^ m) / (Nat.fib m : ℝ)
  have hphi_pos : 0 < phiInv := by rw [phiInv]; exact inv_pos.mpr Real.goldenRatio_pos
  have hrewrite : ∀ t : ℕ,
      x0 + (t : ℝ) * phiInv = x0 + (t : ℝ) * ((Nat.fib (m - 1) : ℝ) / (Nat.fib m : ℝ)) + ε t := by
    intro t
    simp only [ε]
    have hphi : phiInv = (Nat.fib (m - 1) : ℝ) / (Nat.fib m : ℝ) +
        ((-1 : ℝ) ^ (m + 1) * phiInv ^ m) / (Nat.fib m : ℝ) := by
      have hne : (Nat.fib m : ℝ) ≠ 0 := ne_of_gt hM_pos
      field_simp; linarith
    conv_lhs => rw [hphi]
    ring
  have hsign : (∀ t < Nat.fib m, 0 ≤ ε t ∧ ε t < 1 / (Nat.fib m : ℝ)) ∨
               (∀ t < Nat.fib m, -(1 / (Nat.fib m : ℝ)) < ε t ∧ ε t ≤ 0) := by
    rcases Nat.even_or_odd (m + 1) with hev | hodd
    · left
      intro t ht
      have hs : (-1 : ℝ) ^ (m + 1) = 1 := hev.neg_one_pow
      simp only [ε, hs, one_mul]
      constructor
      · positivity
      · have ht_r : (t : ℝ) < (Nat.fib m : ℝ) := Nat.cast_lt.mpr ht
        have hnum : (t : ℝ) * phiInv ^ m < 1 := by
          calc (t : ℝ) * phiInv ^ m < (Nat.fib m : ℝ) * phiInv ^ m :=
                mul_lt_mul_of_pos_right ht_r (pow_pos hphi_pos m)
            _ < 1 := hphi_lt
        exact div_lt_div_of_pos_right hnum hM_pos
    · right
      intro t ht
      have hs : (-1 : ℝ) ^ (m + 1) = -1 := hodd.neg_one_pow
      simp only [ε, hs, neg_one_mul]
      constructor
      · have ht_r : (t : ℝ) < (Nat.fib m : ℝ) := Nat.cast_lt.mpr ht
        have hnum : (t : ℝ) * phiInv ^ m < 1 := by
          calc (t : ℝ) * phiInv ^ m < (Nat.fib m : ℝ) * phiInv ^ m :=
                mul_lt_mul_of_pos_right ht_r (pow_pos hphi_pos m)
            _ < 1 := hphi_lt
        have hdiv : (t : ℝ) * phiInv ^ m / (Nat.fib m : ℝ) < 1 / (Nat.fib m : ℝ) :=
          div_lt_div_of_pos_right hnum hM_pos
        have heq : (t : ℝ) * -phiInv ^ m / (Nat.fib m : ℝ) = -((t : ℝ) * phiInv ^ m / (Nat.fib m : ℝ)) := by ring
        linarith
      · have : 0 ≤ (t : ℝ) * phiInv ^ m / (Nat.fib m : ℝ) := by positivity
        have heq : (t : ℝ) * -phiInv ^ m / (Nat.fib m : ℝ) = -((t : ℝ) * phiInv ^ m / (Nat.fib m : ℝ)) := by ring
        linarith
  have hmain := uniform_grid_plus_same_sign_perturb_discrepancy
    (Nat.fib m) hM (Nat.fib (m - 1)) hcop x0 a b ha hab hb ε hsign
  have hcard_eq : weylCount phiInv x0 a b (Nat.fib m) =
      ((Finset.range (Nat.fib m)).filter (fun t : ℕ =>
        a ≤ Int.fract (x0 + (t : ℝ) * ((Nat.fib (m - 1) : ℝ) / (Nat.fib m : ℝ)) + ε t) ∧
        Int.fract (x0 + (t : ℝ) * ((Nat.fib (m - 1) : ℝ) / (Nat.fib m : ℝ)) + ε t) < b)).card := by
    unfold weylCount
    congr 1; ext t
    simp only [Finset.mem_filter, hrewrite]
  rw [hcard_eq]
  exact hmain

private lemma weylCount_eq_filter_card (α x0 a b : ℝ) (N : ℕ) :
    weylCount α x0 a b N =
      ((Finset.range N).filter (fun t : ℕ =>
        a ≤ Int.fract (x0 + (t : ℝ) * α) ∧ Int.fract (x0 + (t : ℝ) * α) < b)).card := by
  unfold weylCount
  congr 1; ext t
  simp only [Finset.mem_filter]

private lemma weylCount_add (α x0 a b : ℝ) (N₁ N₂ : ℕ) :
    weylCount α x0 a b (N₁ + N₂) =
      weylCount α x0 a b N₁ + weylCount α (x0 + (N₁ : ℝ) * α) a b N₂ := by
  rw [weylCount_eq_filter_card, weylCount_eq_filter_card, weylCount_eq_filter_card]
  have hsplit : Finset.range (N₁ + N₂) = Finset.range N₁ ∪ (Finset.range N₂).image (· + N₁) := by
    ext t
    simp only [Finset.mem_range, Finset.mem_union, Finset.mem_image]
    constructor
    · intro ht
      by_cases h1 : t < N₁
      · exact Or.inl h1
      · exact Or.inr ⟨t - N₁, by omega, by omega⟩
    · rintro (h1 | ⟨s, hs, rfl⟩) <;> omega
  have hdisj : Disjoint
      ((Finset.range N₁).filter (fun t : ℕ =>
        a ≤ Int.fract (x0 + (t : ℝ) * α) ∧ Int.fract (x0 + (t : ℝ) * α) < b))
      (((Finset.range N₂).image (· + N₁)).filter (fun t : ℕ =>
        a ≤ Int.fract (x0 + (t : ℝ) * α) ∧ Int.fract (x0 + (t : ℝ) * α) < b)) := by
    rw [Finset.disjoint_left]
    intro t ht₁ ht₂
    have h1 : t < N₁ := Finset.mem_range.mp (Finset.mem_filter.mp ht₁).1
    obtain ⟨s, _, rfl⟩ := Finset.mem_image.mp (Finset.mem_filter.mp ht₂).1
    omega
  rw [hsplit, Finset.filter_union, Finset.card_union_of_disjoint hdisj]
  congr 1
  rw [Finset.filter_image, Finset.card_image_of_injective _ (fun _ _ h => by omega)]
  congr 1; ext s
  have harg : x0 + ((s + N₁ : ℕ) : ℝ) * α = x0 + (N₁ : ℝ) * α + (s : ℝ) * α := by
    push_cast; ring
  simp only [Finset.mem_filter, harg]

theorem thm_W3_13B_4_ostrowski_golden_discrepancy_bound :
    (∀ m : ℕ, 1 ≤ m →
      (Nat.fib m : ℝ) * phiInv - (Nat.fib (m - 1) : ℝ) = (-1 : ℝ) ^ (m + 1) * phiInv ^ m) ∧
    (∀ N : ℕ, 1 ≤ N →
      ((Nat.zeckendorf N).length : ℝ) ≤ 1 + Real.log (N : ℝ) / (2 * Real.log Real.goldenRatio)) ∧
    (∀ N : ℕ, 1 ≤ N → ∀ x0 a b : ℝ, 0 ≤ a → a ≤ b → b ≤ 1 →
      |(weylCount phiInv x0 a b N : ℝ) - (N : ℝ) * (b - a)| ≤
        2 + Real.log (N : ℝ) / Real.log Real.goldenRatio) := by
  have hlen : ∀ N : ℕ, 1 ≤ N →
      ((Nat.zeckendorf N).length : ℝ) ≤ 1 + Real.log (N : ℝ) / (2 * Real.log Real.goldenRatio) := by
    intro N hN
    set L := Nat.zeckendorf N
    have hrep : L.IsZeckendorfRep := Nat.isZeckendorfRep_zeckendorf N
    have hsum : (L.map Nat.fib).sum = N := Nat.sum_zeckendorf_fib N
    cases hL : L with
    | nil =>
      rw [hL] at hsum; simp at hsum; omega
    | cons k tail =>
      have hk_ge : 2 * (k :: tail).length ≤ k := by
        have h := zeckendorf_head_ge_two_mul_len L hrep k tail hL
        rwa [hL] at h
      have hk2 : 2 ≤ k := by simp only [List.length_cons] at hk_ge; omega
      have hfib_le_N : Nat.fib k ≤ N := by
        rw [← hsum, hL, List.map_cons, List.sum_cons]; omega
      have hpow_le : Real.goldenRatio ^ (2 * (k :: tail).length - 2) ≤ (N : ℝ) := by
        have h1 : Real.goldenRatio ^ (2 * (k :: tail).length - 2) ≤ Real.goldenRatio ^ (k - 2) :=
          pow_le_pow_right₀ (le_of_lt Real.one_lt_goldenRatio) (by omega)
        have h2 : Real.goldenRatio ^ (k - 2) ≤ (Nat.fib k : ℝ) := fib_ge_golden_pow k hk2
        have h3 : (Nat.fib k : ℝ) ≤ (N : ℝ) := Nat.cast_le.mpr hfib_le_N
        linarith
      have hlog_phi : 0 < Real.log Real.goldenRatio := Real.log_pos Real.one_lt_goldenRatio
      have hlog := Real.log_le_log (pow_pos Real.goldenRatio_pos _) hpow_le
      rw [Real.log_pow] at hlog
      have hsub : ((2 * (k :: tail).length - 2 : ℕ) : ℝ) = 2 * ((k :: tail).length : ℝ) - 2 := by
        have hge2 : 2 ≤ 2 * (k :: tail).length := by simp only [List.length_cons]; omega
        rw [Nat.cast_sub hge2]; push_cast; ring
      rw [hsub] at hlog
      have hdiv := div_le_div_of_nonneg_right hlog (by positivity : (0 : ℝ) ≤ 2 * Real.log Real.goldenRatio)
      have hlhs : (2 * ((k :: tail).length : ℝ) - 2) * Real.log Real.goldenRatio /
          (2 * Real.log Real.goldenRatio) = ((k :: tail).length : ℝ) - 1 := by
        have hne : Real.log Real.goldenRatio ≠ 0 := ne_of_gt hlog_phi
        field_simp
      linarith
  refine ⟨fib_golden_residual, hlen, ?_⟩
  intro N hN x0 a b ha hab hb
  -- Partition N along Nat.zeckendorf N (list of Fibonacci indices all ≥ 2)
  have hlist_disc : ∀ l : List ℕ, (∀ m ∈ l, 2 ≤ m) → ∀ y0 : ℝ,
      |(weylCount phiInv y0 a b (l.map Nat.fib).sum : ℝ) - ((l.map Nat.fib).sum : ℝ) * (b - a)| ≤
        2 * (l.length : ℝ) := by
    intro l
    induction l with
    | nil =>
      intro _ y0
      simp [weylCount]
    | cons m tl ih =>
      intro hall y0
      have hm2 : 2 ≤ m := hall m List.mem_cons_self
      have htl2 : ∀ k ∈ tl, 2 ≤ k := fun k hk => hall k (List.mem_cons_of_mem m hk)
      simp only [List.map_cons, List.sum_cons, List.length_cons]
      rw [weylCount_add]
      have h1 := weylCount_fib_block_discrepancy m hm2 y0 a b ha hab hb
      have h2 := ih htl2 (y0 + (Nat.fib m : ℝ) * phiInv)
      rw [Nat.cast_add, Nat.cast_add, Nat.cast_add, Nat.cast_one]
      have htri : |((weylCount phiInv y0 a b (Nat.fib m) : ℝ) +
            (weylCount phiInv (y0 + (Nat.fib m : ℝ) * phiInv) a b (tl.map Nat.fib).sum : ℝ)) -
            ((Nat.fib m : ℝ) + ((tl.map Nat.fib).sum : ℝ)) * (b - a)| ≤
          |(weylCount phiInv y0 a b (Nat.fib m) : ℝ) - (Nat.fib m : ℝ) * (b - a)| +
          |(weylCount phiInv (y0 + (Nat.fib m : ℝ) * phiInv) a b (tl.map Nat.fib).sum : ℝ) -
            ((tl.map Nat.fib).sum : ℝ) * (b - a)| := by
        calc _ = |((weylCount phiInv y0 a b (Nat.fib m) : ℝ) - (Nat.fib m : ℝ) * (b - a)) +
                  ((weylCount phiInv (y0 + (Nat.fib m : ℝ) * phiInv) a b (tl.map Nat.fib).sum : ℝ) -
                    ((tl.map Nat.fib).sum : ℝ) * (b - a))| := by ring_nf
          _ ≤ _ := abs_add_le _ _
      linarith
  have hall2 : ∀ m ∈ Nat.zeckendorf N, 2 ≤ m := by
    have hrep := Nat.isZeckendorfRep_zeckendorf N
    have haux : ∀ l : List ℕ, l.IsZeckendorfRep → ∀ m ∈ l, 2 ≤ m := by
      intro l
      induction l with
      | nil => intro _ _ h; cases h
      | cons k tl ih =>
        intro hr m hm
        rcases List.mem_cons.mp hm with rfl | hmem
        · cases tl with
          | nil => simpa [List.IsZeckendorfRep] using hr
          | cons b tl' =>
            simp only [List.IsZeckendorfRep, List.cons_append, List.isChain_cons_cons] at hr
            have htl_rep : (b :: tl').IsZeckendorfRep := by
              simp only [List.IsZeckendorfRep, List.cons_append]; exact hr.2
            have hb := ih htl_rep b List.mem_cons_self
            omega
        · apply ih _ m hmem
          cases tl with
          | nil => cases hmem
          | cons b tl' =>
            simp only [List.IsZeckendorfRep, List.cons_append, List.isChain_cons_cons] at hr
            simp only [List.IsZeckendorfRep, List.cons_append]; exact hr.2
    exact haux (Nat.zeckendorf N) hrep
  have hd := hlist_disc (Nat.zeckendorf N) hall2 x0
  rw [Nat.sum_zeckendorf_fib N] at hd
  have hl := hlen N hN
  have h2l : 2 * ((Nat.zeckendorf N).length : ℝ) ≤ 2 + Real.log (N : ℝ) / Real.log Real.goldenRatio := by
    have hlog_ne : Real.log Real.goldenRatio ≠ 0 := ne_of_gt (Real.log_pos Real.one_lt_goldenRatio)
    have hmul := mul_le_mul_of_nonneg_left hl (by norm_num : (0 : ℝ) ≤ 2)
    have hrhs : 2 * (1 + Real.log (N : ℝ) / (2 * Real.log Real.goldenRatio)) =
        2 + Real.log (N : ℝ) / Real.log Real.goldenRatio := by field_simp
    linarith
  exact le_trans hd h2l

private lemma weylAr1Term_nonneg (ρ α : ℝ) (hρ0 : 0 < ρ) (hρ1 : ρ < 1) (k : ℕ) :
    0 ≤ weylAr1Term ρ α k := by
  unfold weylAr1Term
  split_ifs with hk
  · exact le_refl 0
  · have hden : 0 < 1 - 2 * ρ * Real.cos (2 * Real.pi * (k : ℝ) * α) + ρ ^ 2 := by
      have hc : Real.cos (2 * Real.pi * (k : ℝ) * α) ≤ 1 := Real.cos_le_one _
      nlinarith
    positivity

private lemma weylAr1Term_summable (ρ α : ℝ) (hρ0 : 0 < ρ) (hρ1 : ρ < 1) :
    Summable (weylAr1Term ρ α) := by
  have hdom : Summable (fun k : ℕ => 1 / (2 * Real.pi ^ 2 * (1 - ρ) ^ 2) * (1 / (k : ℝ) ^ 2)) :=
    hasSum_zeta_two.summable.mul_left _
  apply Summable.of_nonneg_of_le (weylAr1Term_nonneg ρ α hρ0 hρ1) _ hdom
  intro k
  unfold weylAr1Term
  split_ifs with hk
  · positivity
  · have hk_pos : (0 : ℝ) < (k : ℝ) ^ 2 := by
      have : (0 : ℝ) < (k : ℝ) := Nat.cast_pos.mpr (Nat.pos_of_ne_zero hk); positivity
    have hden_lb : (1 - ρ) ^ 2 ≤ 1 - 2 * ρ * Real.cos (2 * Real.pi * (k : ℝ) * α) + ρ ^ 2 := by
      have hc := Real.cos_le_one (2 * Real.pi * (k : ℝ) * α)
      nlinarith
    have h1 : 0 < 2 * Real.pi ^ 2 * (k : ℝ) ^ 2 * (1 - ρ) ^ 2 := by positivity
    have h2 : 2 * Real.pi ^ 2 * (k : ℝ) ^ 2 * (1 - ρ) ^ 2 ≤
        2 * Real.pi ^ 2 * (k : ℝ) ^ 2 * (1 - 2 * ρ * Real.cos (2 * Real.pi * (k : ℝ) * α) + ρ ^ 2) :=
      mul_le_mul_of_nonneg_left hden_lb (by positivity)
    have hdiv := one_div_le_one_div_of_le h1 h2
    have heq : 1 / (2 * Real.pi ^ 2 * (k : ℝ) ^ 2 * (1 - ρ) ^ 2) =
        1 / (2 * Real.pi ^ 2 * (1 - ρ) ^ 2) * (1 / (k : ℝ) ^ 2) := by
      have h1ρ : 1 - ρ ≠ 0 := by linarith
      have hpi : Real.pi ≠ 0 := ne_of_gt Real.pi_pos
      have hk_ne : (k : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hk
      field_simp
    linarith

private lemma abs_sin_pi_ge_two_dist (x : ℝ) :
    2 * |x - (round x : ℝ)| ≤ |Real.sin (Real.pi * x)| := by
  set δ : ℝ := x - (round x : ℝ)
  have hδ_le : |δ| ≤ 1 / 2 := abs_sub_round x
  have harg : Real.pi * x = Real.pi * δ + (round x : ℝ) * Real.pi := by simp only [δ]; ring
  have hsin_eq : |Real.sin (Real.pi * x)| = Real.sin (Real.pi * |δ|) := by
    rw [harg, Real.sin_add_int_mul_pi, abs_mul, abs_zpow, abs_neg, abs_one, one_zpow, one_mul]
    rcases le_total 0 δ with hnn | hnp
    · rw [abs_of_nonneg hnn, abs_of_nonneg]
      exact Real.sin_nonneg_of_nonneg_of_le_pi (by positivity)
        (by nlinarith [Real.pi_pos, abs_of_nonneg hnn])
    · rw [abs_of_nonpos hnp, mul_neg, Real.sin_neg, abs_of_nonpos]
      have h1 : 0 ≤ -δ := by linarith
      have h2 : -δ ≤ 1 / 2 := by rwa [abs_of_nonpos hnp] at hδ_le
      have hpos : 0 ≤ Real.sin (Real.pi * (-δ)) :=
        Real.sin_nonneg_of_nonneg_of_le_pi (by positivity) (by nlinarith [Real.pi_pos])
      rw [mul_neg, Real.sin_neg] at hpos
      linarith
  rw [hsin_eq]
  have h := Real.mul_le_sin (x := Real.pi * |δ|) (by positivity) (by nlinarith [Real.pi_pos])
  have hpi : Real.pi ≠ 0 := ne_of_gt Real.pi_pos
  have hsimp : 2 / Real.pi * (Real.pi * |δ|) = 2 * |δ| := by field_simp
  linarith

private lemma dyadic_block_golden_bound (ρ : ℝ) (hρ0 : 0 < ρ) (hρ1 : ρ < 1) (M : ℕ) (hM : 1 ≤ M) :
    ∑ k ∈ Finset.Ico M (2 * M), weylAr1Term ρ phiInv k ≤ 27 / (8 * Real.pi ^ 2 * ρ) := by
  have hM_pos : (0 : ℝ) < (M : ℝ) := Nat.cast_pos.mpr (by omega)
  have hgold := thm_W3_13B_3_golden_diophantine_and_hurwitz_optimality.1
  have hs5_lt : Real.sqrt 5 < 5 / 2 := by rw [Real.sqrt_lt' (by norm_num)]; norm_num
  -- Distance of k * phiInv to nearest integer: d_k = |k * phiInv - round(k * phiInv)| = min(fract, 1 - fract)
  let distZ : ℕ → ℝ := fun k => |(k : ℝ) * phiInv - (round ((k : ℝ) * phiInv) : ℝ)|
  -- Lower bound on distZ k for k ∈ [M, 2M): distZ k ≥ 1 / (6 M)
  have hdist_min : ∀ k ∈ Finset.Ico M (2 * M), 1 / (6 * (M : ℝ)) ≤ distZ k := by
    intro k hk
    rw [Finset.mem_Ico] at hk
    have h1 := (hgold k (by omega) (round ((k : ℝ) * phiInv))).2
    have h2 : Real.sqrt 5 * (k : ℝ) + 1 / 2 ≤ 6 * (M : ℝ) := by
      have hk_le : (k : ℝ) ≤ 2 * (M : ℝ) := by exact_mod_cast le_of_lt hk.2
      have hM1 : (1 : ℝ) ≤ (M : ℝ) := Nat.one_le_cast.mpr hM
      nlinarith
    exact le_trans (one_div_le_one_div_of_le (by positivity) h2) h1
  -- Separation between distinct k₁, k₂ ∈ [M, 2M): |fract(k₁ φ⁻¹) - fract(k₂ φ⁻¹)| ≥ 1 / (3 M)
  have hsep : ∀ k₁ ∈ Finset.Ico M (2 * M), ∀ k₂ ∈ Finset.Ico M (2 * M), k₁ ≠ k₂ →
      1 / (3 * (M : ℝ)) ≤ |Int.fract ((k₁ : ℝ) * phiInv) - Int.fract ((k₂ : ℝ) * phiInv)| := by
    intro k₁ hk₁ k₂ hk₂ hne
    rw [Finset.mem_Ico] at hk₁ hk₂
    have hdiff_ne : ∀ a b : ℕ, a < b → b - a < M →
        1 / (3 * (M : ℝ)) ≤ |Int.fract ((b : ℝ) * phiInv) - Int.fract ((a : ℝ) * phiInv)| := by
      intro a b hab hba
      set d : ℕ := b - a
      have hd1 : 1 ≤ d := by omega
      have hdm : (d : ℝ) ≤ (M : ℝ) := Nat.cast_le.mpr (le_of_lt hba)
      set m : ℤ := ⌊(b : ℝ) * phiInv⌋ - ⌊(a : ℝ) * phiInv⌋
      have heq : Int.fract ((b : ℝ) * phiInv) - Int.fract ((a : ℝ) * phiInv) =
          (d : ℝ) * phiInv - (m : ℝ) := by
        simp only [m, Int.fract, d]
        rw [Nat.cast_sub (le_of_lt hab)]; push_cast; ring
      rw [heq]
      have h1 := (hgold d hd1 m).2
      have h2 : Real.sqrt 5 * (d : ℝ) + 1 / 2 ≤ 3 * (M : ℝ) := by
        have hM1 : (1 : ℝ) ≤ (M : ℝ) := Nat.one_le_cast.mpr hM
        nlinarith
      exact le_trans (one_div_le_one_div_of_le (by positivity) h2) h1
    rcases lt_or_gt_of_ne hne with hlt | hgt
    · rw [abs_sub_comm]; exact hdiff_ne k₁ k₂ hlt (by omega)
    · exact hdiff_ne k₂ k₁ hgt (by omega)
  -- Each term in [M, 2M) is bounded by 1 / (32 π² ρ M² distZ(k)²)
  have hterm_ub : ∀ k ∈ Finset.Ico M (2 * M),
      weylAr1Term ρ phiInv k ≤ 1 / (32 * Real.pi ^ 2 * ρ * (M : ℝ) ^ 2 * (distZ k) ^ 2) := by
    intro k hk
    have hk_ge : M ≤ k := (Finset.mem_Ico.mp hk).1
    have hk_ne : k ≠ 0 := by omega
    unfold weylAr1Term
    simp only [hk_ne, ↓reduceIte]
    have hcos_id : 1 - 2 * ρ * Real.cos (2 * Real.pi * (k : ℝ) * phiInv) + ρ ^ 2 =
        (1 - ρ) ^ 2 + 4 * ρ * (Real.sin (Real.pi * ((k : ℝ) * phiInv))) ^ 2 := by
      have h2 := Real.cos_two_mul (Real.pi * ((k : ℝ) * phiInv))
      have hsc := Real.sin_sq_add_cos_sq (Real.pi * ((k : ℝ) * phiInv))
      rw [show 2 * (Real.pi * ((k : ℝ) * phiInv)) = 2 * Real.pi * (k : ℝ) * phiInv by ring] at h2
      nlinarith
    rw [hcos_id]
    have hsin_lb := abs_sin_pi_ge_two_dist ((k : ℝ) * phiInv)
    have hsin_sq : 4 * (distZ k) ^ 2 ≤ (Real.sin (Real.pi * ((k : ℝ) * phiInv))) ^ 2 := by
      have h1 : (2 * distZ k) ^ 2 ≤ |Real.sin (Real.pi * ((k : ℝ) * phiInv))| ^ 2 :=
        pow_le_pow_left₀ (by positivity) hsin_lb 2
      rw [sq_abs] at h1; linarith
    have hk_sq : (M : ℝ) ^ 2 ≤ (k : ℝ) ^ 2 := by
      have : (M : ℝ) ≤ (k : ℝ) := Nat.cast_le.mpr hk_ge
      nlinarith
    have hd_pos : 0 < distZ k := lt_of_lt_of_le (by positivity) (hdist_min k hk)
    have hden_pos : 0 < 32 * Real.pi ^ 2 * ρ * (M : ℝ) ^ 2 * (distZ k) ^ 2 := by positivity
    apply one_div_le_one_div_of_le hden_pos
    have hcore : 16 * ρ * (distZ k) ^ 2 ≤ (1 - ρ) ^ 2 + 4 * ρ * (Real.sin (Real.pi * ((k : ℝ) * phiInv))) ^ 2 := by
      nlinarith [sq_nonneg (1 - ρ)]
    have hmul : 2 * Real.pi ^ 2 * (M : ℝ) ^ 2 * (16 * ρ * (distZ k) ^ 2) ≤
        2 * Real.pi ^ 2 * (k : ℝ) ^ 2 * ((1 - ρ) ^ 2 + 4 * ρ * (Real.sin (Real.pi * ((k : ℝ) * phiInv))) ^ 2) := by
      apply mul_le_mul (by nlinarith [Real.pi_pos]) hcore (by positivity) (by positivity)
    linarith
  -- Partition [M, 2M) by shell index j(k) = ⌊3 M * distZ k⌋ ∈ [0, 2M]:
  let shell : ℕ → ℕ := fun k => Nat.floor (3 * (M : ℝ) * distZ k)
  have hshell_lt : ∀ k ∈ Finset.Ico M (2 * M), shell k < 2 * M := by
    intro k _
    have hd_le : distZ k ≤ 1 / 2 := abs_sub_round _
    have hlt : 3 * (M : ℝ) * distZ k < (2 * M : ℕ) := by push_cast; nlinarith
    exact (Nat.floor_lt (by positivity)).mpr hlt
  -- At most 2 elements of [M, 2M) lie in each shell j (at most 1 with fract = distZ, at most 1 with 1 - fract = distZ)
  have hshell_card : ∀ j : ℕ, ((Finset.Ico M (2 * M)).filter (fun k => shell k = j)).card ≤ 2 := by
    intro j
    set S := (Finset.Ico M (2 * M)).filter (fun k => shell k = j)
    let S1 := S.filter (fun k : ℕ => Int.fract ((k : ℝ) * phiInv) ≤ 1 / 2)
    let S2 := S.filter (fun k : ℕ => ¬ Int.fract ((k : ℝ) * phiInv) ≤ 1 / 2)
    have hS1_le : S1.card ≤ 1 := by
      rw [Finset.card_le_one]
      intro k₁ hk₁ k₂ hk₂
      by_contra hne
      have hk₁_in : k₁ ∈ Finset.Ico M (2 * M) := (Finset.mem_filter.mp (Finset.mem_filter.mp hk₁).1).1
      have hk₂_in : k₂ ∈ Finset.Ico M (2 * M) := (Finset.mem_filter.mp (Finset.mem_filter.mp hk₂).1).1
      have hs1 : shell k₁ = j := (Finset.mem_filter.mp (Finset.mem_filter.mp hk₁).1).2
      have hs2 : shell k₂ = j := (Finset.mem_filter.mp (Finset.mem_filter.mp hk₂).1).2
      have hf1 : Int.fract ((k₁ : ℝ) * phiInv) = distZ k₁ := by
        have h := abs_sub_round_eq_min ((k₁ : ℝ) * phiInv)
        have hle := (Finset.mem_filter.mp hk₁).2
        simp only [distZ]; rw [h, min_eq_left (by linarith)]
      have hf2 : Int.fract ((k₂ : ℝ) * phiInv) = distZ k₂ := by
        have h := abs_sub_round_eq_min ((k₂ : ℝ) * phiInv)
        have hle := (Finset.mem_filter.mp hk₂).2
        simp only [distZ]; rw [h, min_eq_left (by linarith)]
      have h1a : (j : ℝ) ≤ 3 * (M : ℝ) * distZ k₁ := by
        rw [← hs1]; exact Nat.floor_le (by positivity)
      have h1b : 3 * (M : ℝ) * distZ k₁ < (j : ℝ) + 1 := by
        rw [← hs1]; exact Nat.lt_floor_add_one _
      have h2a : (j : ℝ) ≤ 3 * (M : ℝ) * distZ k₂ := by
        rw [← hs2]; exact Nat.floor_le (by positivity)
      have h2b : 3 * (M : ℝ) * distZ k₂ < (j : ℝ) + 1 := by
        rw [← hs2]; exact Nat.lt_floor_add_one _
      have hclose : |Int.fract ((k₁ : ℝ) * phiInv) - Int.fract ((k₂ : ℝ) * phiInv)| < 1 / (3 * (M : ℝ)) := by
        rw [hf1, hf2, abs_lt]
        have h3M : 0 < 3 * (M : ℝ) := by positivity
        constructor
        · rw [← neg_div, div_lt_iff₀ h3M]; linarith
        · rw [lt_div_iff₀ h3M]; linarith
      linarith [hsep k₁ hk₁_in k₂ hk₂_in hne]
    have hS2_le : S2.card ≤ 1 := by
      rw [Finset.card_le_one]
      intro k₁ hk₁ k₂ hk₂
      by_contra hne
      have hk₁_in : k₁ ∈ Finset.Ico M (2 * M) := (Finset.mem_filter.mp (Finset.mem_filter.mp hk₁).1).1
      have hk₂_in : k₂ ∈ Finset.Ico M (2 * M) := (Finset.mem_filter.mp (Finset.mem_filter.mp hk₂).1).1
      have hs1 : shell k₁ = j := (Finset.mem_filter.mp (Finset.mem_filter.mp hk₁).1).2
      have hs2 : shell k₂ = j := (Finset.mem_filter.mp (Finset.mem_filter.mp hk₂).1).2
      have hf1 : 1 - Int.fract ((k₁ : ℝ) * phiInv) = distZ k₁ := by
        have h := abs_sub_round_eq_min ((k₁ : ℝ) * phiInv)
        have hgt : 1 / 2 < Int.fract ((k₁ : ℝ) * phiInv) := not_le.mp (Finset.mem_filter.mp hk₁).2
        simp only [distZ]; rw [h, min_eq_right (by linarith)]
      have hf2 : 1 - Int.fract ((k₂ : ℝ) * phiInv) = distZ k₂ := by
        have h := abs_sub_round_eq_min ((k₂ : ℝ) * phiInv)
        have hgt : 1 / 2 < Int.fract ((k₂ : ℝ) * phiInv) := not_le.mp (Finset.mem_filter.mp hk₂).2
        simp only [distZ]; rw [h, min_eq_right (by linarith)]
      have h1a : (j : ℝ) ≤ 3 * (M : ℝ) * distZ k₁ := by
        rw [← hs1]; exact Nat.floor_le (by positivity)
      have h1b : 3 * (M : ℝ) * distZ k₁ < (j : ℝ) + 1 := by
        rw [← hs1]; exact Nat.lt_floor_add_one _
      have h2a : (j : ℝ) ≤ 3 * (M : ℝ) * distZ k₂ := by
        rw [← hs2]; exact Nat.floor_le (by positivity)
      have h2b : 3 * (M : ℝ) * distZ k₂ < (j : ℝ) + 1 := by
        rw [← hs2]; exact Nat.lt_floor_add_one _
      have hclose : |Int.fract ((k₁ : ℝ) * phiInv) - Int.fract ((k₂ : ℝ) * phiInv)| < 1 / (3 * (M : ℝ)) := by
        have hrew : Int.fract ((k₁ : ℝ) * phiInv) - Int.fract ((k₂ : ℝ) * phiInv) = distZ k₂ - distZ k₁ := by
          linarith
        rw [hrew, abs_lt]
        have h3M : 0 < 3 * (M : ℝ) := by positivity
        constructor
        · rw [← neg_div, div_lt_iff₀ h3M]; linarith
        · rw [lt_div_iff₀ h3M]; linarith
      linarith [hsep k₁ hk₁_in k₂ hk₂_in hne]
    have htot : S1.card + S2.card = S.card := by
      have h := Finset.sum_filter_add_sum_filter_not S (fun k => Int.fract ((k : ℝ) * phiInv) ≤ 1 / 2)
        (fun _ => (1 : ℕ))
      simpa [S1, S2] using h
    omega
  -- Fiberwise sum over shells j ∈ range (2 * M):
  have hfiber : ∑ k ∈ Finset.Ico M (2 * M), weylAr1Term ρ phiInv k =
      ∑ j ∈ Finset.range (2 * M),
        ∑ k ∈ (Finset.Ico M (2 * M)).filter (fun k => shell k = j), weylAr1Term ρ phiInv k :=
    (Finset.sum_fiberwise_of_maps_to (fun k hk => Finset.mem_range.mpr (hshell_lt k hk)) _).symm
  rw [hfiber]
  have hshell_ub : ∀ j ∈ Finset.range (2 * M),
      ∑ k ∈ (Finset.Ico M (2 * M)).filter (fun k => shell k = j), weylAr1Term ρ phiInv k ≤
        if j = 0 then 72 / (32 * Real.pi ^ 2 * ρ)
        else (18 / (32 * Real.pi ^ 2 * ρ)) * (1 / (j : ℝ) ^ 2) := by
    intro j _
    by_cases hj : j = 0
    · simp only [hj, ↓reduceIte]
      calc ∑ k ∈ (Finset.Ico M (2 * M)).filter (fun k => shell k = 0), weylAr1Term ρ phiInv k
          ≤ ∑ _k ∈ (Finset.Ico M (2 * M)).filter (fun k => shell k = 0),
              36 / (32 * Real.pi ^ 2 * ρ) := by
            apply Finset.sum_le_sum
            intro k hk
            have hk_in := (Finset.mem_filter.mp hk).1
            have h1 := hterm_ub k hk_in
            have hd := hdist_min k hk_in
            have hd_pos : 0 < distZ k := lt_of_lt_of_le (by positivity) hd
            have hd_sq : (1 / (6 * (M : ℝ))) ^ 2 ≤ (distZ k) ^ 2 :=
              pow_le_pow_left₀ (by positivity) hd 2
            have hden : (M : ℝ) ^ 2 * (1 / (6 * (M : ℝ))) ^ 2 = 1 / 36 := by field_simp; ring
            have hle : 1 / (32 * Real.pi ^ 2 * ρ * (M : ℝ) ^ 2 * (distZ k) ^ 2) ≤
                36 / (32 * Real.pi ^ 2 * ρ) := by
              rw [div_le_div_iff₀ (by positivity) (by positivity)]
              have hpos : 0 < 32 * Real.pi ^ 2 * ρ := by positivity
              have hmul : (M : ℝ) ^ 2 * (1 / (6 * (M : ℝ))) ^ 2 ≤ (M : ℝ) ^ 2 * (distZ k) ^ 2 :=
                mul_le_mul_of_nonneg_left hd_sq (by positivity)
              nlinarith
            exact le_trans h1 hle
        _ = (((Finset.Ico M (2 * M)).filter (fun k => shell k = 0)).card : ℝ) *
              (36 / (32 * Real.pi ^ 2 * ρ)) := by rw [Finset.sum_const, nsmul_eq_mul]
        _ ≤ 2 * (36 / (32 * Real.pi ^ 2 * ρ)) :=
            mul_le_mul_of_nonneg_right (Nat.cast_le.mpr (hshell_card 0)) (by positivity)
        _ = 72 / (32 * Real.pi ^ 2 * ρ) := by ring
    · simp only [hj, ↓reduceIte]
      have hj_pos : (0 : ℝ) < (j : ℝ) := Nat.cast_pos.mpr (Nat.pos_of_ne_zero hj)
      calc ∑ k ∈ (Finset.Ico M (2 * M)).filter (fun k => shell k = j), weylAr1Term ρ phiInv k
          ≤ ∑ _k ∈ (Finset.Ico M (2 * M)).filter (fun k => shell k = j),
              (9 / (32 * Real.pi ^ 2 * ρ)) * (1 / (j : ℝ) ^ 2) := by
            apply Finset.sum_le_sum
            intro k hk
            have hk_in := (Finset.mem_filter.mp hk).1
            have hsk : shell k = j := (Finset.mem_filter.mp hk).2
            have h1 := hterm_ub k hk_in
            have hd_pos : 0 < distZ k := lt_of_lt_of_le (by positivity) (hdist_min k hk_in)
            have hd_ge : (j : ℝ) / (3 * (M : ℝ)) ≤ distZ k := by
              rw [div_le_iff₀ (by positivity)]
              have hfl := Nat.floor_le (by positivity : 0 ≤ 3 * (M : ℝ) * distZ k)
              simp only [shell] at hsk
              rw [hsk] at hfl; linarith
            have hd_sq : ((j : ℝ) / (3 * (M : ℝ))) ^ 2 ≤ (distZ k) ^ 2 :=
              pow_le_pow_left₀ (by positivity) hd_ge 2
            have hle : 1 / (32 * Real.pi ^ 2 * ρ * (M : ℝ) ^ 2 * (distZ k) ^ 2) ≤
                (9 / (32 * Real.pi ^ 2 * ρ)) * (1 / (j : ℝ) ^ 2) := by
              have hrew : (9 / (32 * Real.pi ^ 2 * ρ)) * (1 / (j : ℝ) ^ 2) =
                  9 / (32 * Real.pi ^ 2 * ρ * (j : ℝ) ^ 2) := by ring
              rw [hrew, div_le_div_iff₀ (by positivity) (by positivity)]
              have hM_sq : (M : ℝ) ^ 2 * ((j : ℝ) / (3 * (M : ℝ))) ^ 2 = (j : ℝ) ^ 2 / 9 := by
                field_simp; ring
              have hmul : (M : ℝ) ^ 2 * ((j : ℝ) / (3 * (M : ℝ))) ^ 2 ≤ (M : ℝ) ^ 2 * (distZ k) ^ 2 :=
                mul_le_mul_of_nonneg_left hd_sq (by positivity)
              have hpos : 0 < 32 * Real.pi ^ 2 * ρ := by positivity
              nlinarith
            exact le_trans h1 hle
        _ = (((Finset.Ico M (2 * M)).filter (fun k => shell k = j)).card : ℝ) *
              ((9 / (32 * Real.pi ^ 2 * ρ)) * (1 / (j : ℝ) ^ 2)) := by
            rw [Finset.sum_const, nsmul_eq_mul]
        _ ≤ 2 * ((9 / (32 * Real.pi ^ 2 * ρ)) * (1 / (j : ℝ) ^ 2)) :=
            mul_le_mul_of_nonneg_right (Nat.cast_le.mpr (hshell_card j)) (by positivity)
        _ = (18 / (32 * Real.pi ^ 2 * ρ)) * (1 / (j : ℝ) ^ 2) := by ring
  have hsum_inv_sq : ∑ j ∈ Finset.Ico 1 (2 * M), (1 / (j : ℝ) ^ 2) ≤ 2 := by
    have hle := hasSum_zeta_two.summable.sum_le_tsum (Finset.Ico 1 (2 * M)) (fun _ _ => by positivity)
    rw [hasSum_zeta_two.tsum_eq] at hle
    have hpi : Real.pi < 315 / 100 := by linarith [Real.pi_lt_d2]
    nlinarith [Real.pi_pos]
  calc ∑ j ∈ Finset.range (2 * M),
        ∑ k ∈ (Finset.Ico M (2 * M)).filter (fun k => shell k = j), weylAr1Term ρ phiInv k
      ≤ ∑ j ∈ Finset.range (2 * M),
          (if j = 0 then 72 / (32 * Real.pi ^ 2 * ρ)
           else (18 / (32 * Real.pi ^ 2 * ρ)) * (1 / (j : ℝ) ^ 2)) :=
        Finset.sum_le_sum hshell_ub
    _ = 72 / (32 * Real.pi ^ 2 * ρ) +
        (18 / (32 * Real.pi ^ 2 * ρ)) * ∑ j ∈ Finset.Ico 1 (2 * M), (1 / (j : ℝ) ^ 2) := by
        have hsplit : Finset.range (2 * M) = insert 0 (Finset.Ico 1 (2 * M)) := by
          ext j; simp only [Finset.mem_range, Finset.mem_insert, Finset.mem_Ico]; omega
        rw [hsplit, Finset.sum_insert (by simp)]
        simp only [↓reduceIte]
        congr 1
        rw [Finset.mul_sum]
        apply Finset.sum_congr rfl
        intro j hj
        have hj0 : j ≠ 0 := by rw [Finset.mem_Ico] at hj; omega
        simp [hj0]
    _ ≤ 72 / (32 * Real.pi ^ 2 * ρ) + (18 / (32 * Real.pi ^ 2 * ρ)) * 2 := by
        have hpos : 0 ≤ 18 / (32 * Real.pi ^ 2 * ρ) := by positivity
        nlinarith
    _ = 27 / (8 * Real.pi ^ 2 * ρ) := by ring

private lemma tail_inv_sq_le (M : ℕ) (hM : 1 ≤ M) :
    (∑' k : ℕ, (1 / ((k + M : ℕ) : ℝ) ^ 2)) ≤ 2 / (M : ℝ) := by
  by_cases hM1 : M = 1
  · subst hM1
    have hshift : (∑' k : ℕ, (1 / ((k + 1 : ℕ) : ℝ) ^ 2)) = Real.pi ^ 2 / 6 := by
      have h0 := hasSum_zeta_two.summable.tsum_eq_zero_add
      rw [hasSum_zeta_two.tsum_eq] at h0
      simp only [Nat.cast_zero, zero_pow (by norm_num : 2 ≠ 0), div_zero, zero_add] at h0
      exact h0.symm
    rw [hshift]
    have hpi : Real.pi < 315 / 100 := by linarith [Real.pi_lt_d2]
    nlinarith [Real.pi_pos]
  · have hM2 : 2 ≤ M := by omega
    -- Compare 1/(k+M)^2 ≤ 1/((k+M-1)(k+M)) = 1/(k+M-1) - 1/(k+M), which telescopes to 1/(M-1) ≤ 2/M!
    let tele : ℕ → ℝ := fun k => 1 / ((k + (M - 1) : ℕ) : ℝ) - 1 / ((k + M : ℕ) : ℝ)
    have htele_hasSum : HasSum tele (1 / ((M - 1 : ℕ) : ℝ)) := by
      rw [hasSum_iff_tendsto_nat_of_nonneg]
      · have hpart : ∀ n : ℕ, ∑ k ∈ Finset.range n, tele k =
            1 / ((M - 1 : ℕ) : ℝ) - 1 / ((n + (M - 1) : ℕ) : ℝ) := by
          intro n
          induction n with
          | zero => simp
          | succ m ih =>
            rw [Finset.sum_range_succ, ih]
            simp only [tele]
            have h1 : m + M = (m + 1) + (M - 1) := by omega
            rw [h1]; ring
        simp_rw [hpart]
        have hlim : Filter.Tendsto (fun n : ℕ => 1 / ((n + (M - 1) : ℕ) : ℝ)) Filter.atTop (nhds 0) := by
          have h1 : Filter.Tendsto (fun n : ℕ => ((n : ℝ) + ((M - 1 : ℕ) : ℝ))⁻¹) Filter.atTop (nhds 0) :=
            tendsto_inv_atTop_zero.comp (tendsto_natCast_atTop_atTop.atTop_add tendsto_const_nhds)
          simpa [one_div] using h1
        simpa using tendsto_const_nhds.sub hlim
      · intro k
        simp only [tele]
        have h1 : (0 : ℝ) < ((k + (M - 1) : ℕ) : ℝ) := Nat.cast_pos.mpr (by omega)
        have h2 : ((k + (M - 1) : ℕ) : ℝ) ≤ ((k + M : ℕ) : ℝ) := Nat.cast_le.mpr (by omega)
        have := one_div_le_one_div_of_le h1 h2
        linarith
    have hs_lhs : Summable (fun k : ℕ => (1 / ((k + M : ℕ) : ℝ) ^ 2)) :=
      (summable_nat_add_iff M).mpr hasSum_zeta_two.summable
    have hpt : ∀ k : ℕ, 1 / ((k + M : ℕ) : ℝ) ^ 2 ≤ tele k := by
      intro k
      simp only [tele]
      have h1 : (0 : ℝ) < ((k + (M - 1) : ℕ) : ℝ) := Nat.cast_pos.mpr (by omega)
      have h2 : (0 : ℝ) < ((k + M : ℕ) : ℝ) := Nat.cast_pos.mpr (by omega)
      have hdiff : ((k + M : ℕ) : ℝ) - ((k + (M - 1) : ℕ) : ℝ) = 1 := by
        have : k + M = k + (M - 1) + 1 := by omega
        rw [this]; push_cast; ring
      have hsub : 1 / ((k + (M - 1) : ℕ) : ℝ) - 1 / ((k + M : ℕ) : ℝ) =
          1 / (((k + (M - 1) : ℕ) : ℝ) * ((k + M : ℕ) : ℝ)) := by
        field_simp; linarith
      rw [hsub]
      apply one_div_le_one_div_of_le (by positivity)
      have : ((k + (M - 1) : ℕ) : ℝ) ≤ ((k + M : ℕ) : ℝ) := Nat.cast_le.mpr (by omega)
      nlinarith
    have hle := hs_lhs.tsum_le_tsum hpt htele_hasSum.summable
    rw [htele_hasSum.tsum_eq] at hle
    have hM2_le : 1 / ((M - 1 : ℕ) : ℝ) ≤ 2 / (M : ℝ) := by
      rw [div_le_div_iff₀ (Nat.cast_pos.mpr (by omega)) (Nat.cast_pos.mpr (by omega))]
      have : ((M - 1 : ℕ) : ℝ) = (M : ℝ) - 1 := by rw [Nat.cast_sub (by omega)]; simp
      have hM2r : (2 : ℝ) ≤ (M : ℝ) := Nat.cast_le.mpr hM2
      linarith
    exact le_trans hle hM2_le

theorem thm_W3_13B_5_weyl_ar1_separation_rtn_rational_vs_golden :
    (∀ ρ : ℝ, 0 < ρ → ρ < 1 → weylAr1Var ρ 0 = rtnAr1Var ρ) ∧
    (∀ ρ : ℝ, 0 < ρ → ρ < 1 → ∀ (p : ℤ) (q : ℕ), 1 ≤ q →
      1 / (12 * (q : ℝ) ^ 2 * (1 - ρ) ^ 2) ≤ weylAr1Var ρ ((p : ℝ) / (q : ℝ))) ∧
    (∀ ρ : ℝ, (1 / 2 : ℝ) ≤ ρ → ρ < 1 →
      weylAr1Var ρ phiInv ≤
        (27 / (8 * Real.pi ^ 2 * ρ)) * (1 + 2 * Real.log (1 / (1 - ρ)) / Real.log 2) +
          1 / Real.pi ^ 2) ∧
    ((∫ v in (0 : ℝ)..1, v * (1 - v) = (1 / 6 : ℝ)) ∧
      ∃ ρ₀ : ℝ, 0 < ρ₀ ∧ ρ₀ < 1 ∧
        ∀ ρ : ℝ, ρ₀ < ρ → ρ < 1 →
          weylAr1Var ρ phiInv < srAr1Var ρ ∧ srAr1Var ρ < rtnAr1Var ρ ∧
          2 * weylAr1Var ρ phiInv < nonsubSrAr1Var ρ ∧ nonsubSrAr1Var ρ < rtnAr1Var ρ) ∧
    (∀ (p : ℤ) (q : ℕ), 1 ≤ q →
      ∃ ρq : ℝ, 0 < ρq ∧ ρq < 1 ∧
        ∀ ρ : ℝ, ρq < ρ → ρ < 1 → weylAr1Var ρ phiInv < weylAr1Var ρ ((p : ℝ) / (q : ℝ))) := by
  have hgolden_ub : ∀ ρ : ℝ, (1 / 2 : ℝ) ≤ ρ → ρ < 1 →
      weylAr1Var ρ phiInv ≤
        (27 / (8 * Real.pi ^ 2 * ρ)) * (1 + 2 * Real.log (1 / (1 - ρ)) / Real.log 2) +
          1 / Real.pi ^ 2 := by
    intro ρ hρ_half hρ1
    have hρ0 : 0 < ρ := by linarith
    have h1ρ : 0 < 1 - ρ := by linarith
    set R : ℕ := Nat.ceil (2 * Real.log (1 / (1 - ρ)) / Real.log 2)
    have hlog2_pos : 0 < Real.log 2 := Real.log_pos (by norm_num)
    have harg_nn : 0 ≤ 2 * Real.log (1 / (1 - ρ)) / Real.log 2 := by
      have hgt1 : 1 ≤ 1 / (1 - ρ) := by rw [le_div_iff₀ h1ρ]; linarith
      have := Real.log_nonneg hgt1
      positivity
    have hR_le : (R : ℝ) ≤ 1 + 2 * Real.log (1 / (1 - ρ)) / Real.log 2 := by
      have := Nat.ceil_lt_add_one harg_nn
      linarith
    have h2R_ge : 1 / (1 - ρ) ^ 2 ≤ (2 : ℝ) ^ R := by
      have hceil : 2 * Real.log (1 / (1 - ρ)) / Real.log 2 ≤ (R : ℝ) := Nat.le_ceil _
      have hmul : 2 * Real.log (1 / (1 - ρ)) ≤ (R : ℝ) * Real.log 2 :=
        (div_le_iff₀ hlog2_pos).mp hceil
      have hlog_lhs : Real.log (1 / (1 - ρ) ^ 2) = 2 * Real.log (1 / (1 - ρ)) := by
        rw [show 1 / (1 - ρ) ^ 2 = (1 / (1 - ρ)) ^ 2 by field_simp, Real.log_pow]; norm_num
      have hlog_rhs : Real.log ((2 : ℝ) ^ R) = (R : ℝ) * Real.log 2 := Real.log_pow 2 R
      rw [← Real.exp_log (by positivity : 0 < 1 / (1 - ρ) ^ 2),
        ← Real.exp_log (by positivity : (0 : ℝ) < (2 : ℝ) ^ R)]
      exact Real.exp_le_exp.mpr (by linarith)
    -- Split weylAr1Var ρ phiInv at 2^R: head [0, 2^R) + tail [2^R, ∞)
    have hs := weylAr1Term_summable ρ phiInv hρ0 hρ1
    have hsplit : weylAr1Var ρ phiInv =
        (∑ k ∈ Finset.range (2 ^ R), weylAr1Term ρ phiInv k) +
        ∑' k : ℕ, weylAr1Term ρ phiInv (k + 2 ^ R) := by
      unfold weylAr1Var
      exact (hs.sum_add_tsum_nat_add (2 ^ R)).symm
    rw [hsplit]
    -- Head = sum of R dyadic blocks [2^r, 2^{r+1}) (since term at k=0 is 0)
    have hhead : ∑ k ∈ Finset.range (2 ^ R), weylAr1Term ρ phiInv k ≤
        (R : ℝ) * (27 / (8 * Real.pi ^ 2 * ρ)) := by
      have hdyad : ∀ n : ℕ, ∑ k ∈ Finset.range (2 ^ n), weylAr1Term ρ phiInv k ≤
          (n : ℝ) * (27 / (8 * Real.pi ^ 2 * ρ)) := by
        intro n
        induction n with
        | zero => simp [weylAr1Term]
        | succ m ih =>
          have hpow : 2 ^ (m + 1) = 2 ^ m + 2 ^ m := by rw [pow_succ]; ring
          have hrange : Finset.range (2 ^ (m + 1)) =
              Finset.range (2 ^ m) ∪ Finset.Ico (2 ^ m) (2 * 2 ^ m) := by
            ext k; simp only [Finset.mem_range, Finset.mem_union, Finset.mem_Ico]; omega
          have hdisj : Disjoint (Finset.range (2 ^ m)) (Finset.Ico (2 ^ m) (2 * 2 ^ m)) := by
            rw [Finset.disjoint_left]; intro k h1 h2
            rw [Finset.mem_range] at h1; rw [Finset.mem_Ico] at h2; omega
          rw [hrange, Finset.sum_union hdisj]
          have hblk := dyadic_block_golden_bound ρ hρ0 hρ1 (2 ^ m) (Nat.one_le_two_pow)
          push_cast; linarith
      exact hdyad R
    -- Tail ≤ 1 / (2 π² (1-ρ)²) * (2 / 2^R) ≤ 1 / π²
    have htail : ∑' k : ℕ, weylAr1Term ρ phiInv (k + 2 ^ R) ≤ 1 / Real.pi ^ 2 := by
      have hs_tail : Summable (fun k : ℕ => weylAr1Term ρ phiInv (k + 2 ^ R)) :=
        (summable_nat_add_iff (2 ^ R)).mpr hs
      have hs_dom : Summable (fun k : ℕ =>
          1 / (2 * Real.pi ^ 2 * (1 - ρ) ^ 2) * (1 / ((k + 2 ^ R : ℕ) : ℝ) ^ 2)) :=
        ((summable_nat_add_iff (2 ^ R)).mpr hasSum_zeta_two.summable).mul_left _
      have hle1 : ∑' k : ℕ, weylAr1Term ρ phiInv (k + 2 ^ R) ≤
          1 / (2 * Real.pi ^ 2 * (1 - ρ) ^ 2) * ∑' k : ℕ, (1 / ((k + 2 ^ R : ℕ) : ℝ) ^ 2) := by
        rw [← tsum_mul_left]
        apply hs_tail.tsum_le_tsum _ hs_dom
        intro k
        unfold weylAr1Term
        have h2R_pos : 1 ≤ 2 ^ R := Nat.one_le_two_pow
        have hne : k + 2 ^ R ≠ 0 := by omega
        simp only [hne, ↓reduceIte]
        have hden_lb : (1 - ρ) ^ 2 ≤
            1 - 2 * ρ * Real.cos (2 * Real.pi * ((k + 2 ^ R : ℕ) : ℝ) * phiInv) + ρ ^ 2 := by
          have := Real.cos_le_one (2 * Real.pi * ((k + 2 ^ R : ℕ) : ℝ) * phiInv); nlinarith
        have hk_pos : (0 : ℝ) < ((k + 2 ^ R : ℕ) : ℝ) ^ 2 := by
          have : (0 : ℝ) < ((k + 2 ^ R : ℕ) : ℝ) := Nat.cast_pos.mpr (by omega); positivity
        have hdiv := one_div_le_one_div_of_le (by positivity : 0 < 2 * Real.pi ^ 2 * ((k + 2 ^ R : ℕ) : ℝ) ^ 2 * (1 - ρ) ^ 2)
          (mul_le_mul_of_nonneg_left hden_lb (by positivity))
        have heq : 1 / (2 * Real.pi ^ 2 * ((k + 2 ^ R : ℕ) : ℝ) ^ 2 * (1 - ρ) ^ 2) =
            1 / (2 * Real.pi ^ 2 * (1 - ρ) ^ 2) * (1 / ((k + 2 ^ R : ℕ) : ℝ) ^ 2) := by
          have hpi : Real.pi ≠ 0 := ne_of_gt Real.pi_pos
          have h1ρne : 1 - ρ ≠ 0 := ne_of_gt h1ρ
          have hkne : ((k + 2 ^ R : ℕ) : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hne
          field_simp
        linarith
      have hle2 := tail_inv_sq_le (2 ^ R) Nat.one_le_two_pow
      have h2R_cast : ((2 ^ R : ℕ) : ℝ) = (2 : ℝ) ^ R := by push_cast; rfl
      rw [h2R_cast] at hle2
      have hle3 : 1 / (2 * Real.pi ^ 2 * (1 - ρ) ^ 2) * (2 / (2 : ℝ) ^ R) ≤ 1 / Real.pi ^ 2 := by
        have hprod : 1 / (2 * Real.pi ^ 2 * (1 - ρ) ^ 2) * (2 / (2 : ℝ) ^ R) =
            1 / (Real.pi ^ 2 * ((1 - ρ) ^ 2 * (2 : ℝ) ^ R)) := by
          have hpi : Real.pi ≠ 0 := ne_of_gt Real.pi_pos
          have h1ρne : 1 - ρ ≠ 0 := ne_of_gt h1ρ
          have h2ne : (2 : ℝ) ^ R ≠ 0 := by positivity
          field_simp
        rw [hprod]
        apply one_div_le_one_div_of_le (by positivity)
        have h1 : 1 ≤ (1 - ρ) ^ 2 * (2 : ℝ) ^ R := by
          have := (div_le_iff₀ (by positivity : 0 < (1 - ρ) ^ 2)).mp h2R_ge
          linarith
        nlinarith [sq_pos_of_pos Real.pi_pos]
      exact le_trans hle1 (le_trans (mul_le_mul_of_nonneg_left hle2 (by positivity)) hle3)
    have hhead2 : (R : ℝ) * (27 / (8 * Real.pi ^ 2 * ρ)) ≤
        (27 / (8 * Real.pi ^ 2 * ρ)) * (1 + 2 * Real.log (1 / (1 - ρ)) / Real.log 2) := by
      rw [mul_comm (27 / (8 * Real.pi ^ 2 * ρ))]
      exact mul_le_mul_of_nonneg_right hR_le (by positivity)
    linarith
  have hrat_lb : ∀ ρ : ℝ, 0 < ρ → ρ < 1 → ∀ (p : ℤ) (q : ℕ), 1 ≤ q →
      1 / (12 * (q : ℝ) ^ 2 * (1 - ρ) ^ 2) ≤ weylAr1Var ρ ((p : ℝ) / (q : ℝ)) := by
    intro ρ hρ0 hρ1 p q hq
    have hq_pos : (0 : ℝ) < (q : ℝ) := Nat.cast_pos.mpr (by omega)
    have hq_ne : (q : ℝ) ≠ 0 := ne_of_gt hq_pos
    have hinj : Function.Injective (fun m : ℕ => m * q) := by
      intro m₁ m₂ heq; exact Nat.eq_of_mul_eq_mul_right (by omega) heq
    have hs := weylAr1Term_summable ρ ((p : ℝ) / (q : ℝ)) hρ0 hρ1
    have hsub : ∑' m : ℕ, weylAr1Term ρ ((p : ℝ) / (q : ℝ)) (m * q) ≤ weylAr1Var ρ ((p : ℝ) / (q : ℝ)) := by
      unfold weylAr1Var
      exact tsum_comp_le_tsum_of_inj hs (weylAr1Term_nonneg ρ ((p : ℝ) / (q : ℝ)) hρ0 hρ1) hinj
    have hval : (fun m : ℕ => weylAr1Term ρ ((p : ℝ) / (q : ℝ)) (m * q)) =
        fun m : ℕ => (1 / (m : ℝ) ^ 2) / (2 * Real.pi ^ 2 * (q : ℝ) ^ 2 * (1 - ρ) ^ 2) := by
      ext m
      unfold weylAr1Term
      by_cases hm : m = 0
      · simp [hm]
      · have hmq : m * q ≠ 0 := Nat.mul_ne_zero hm (by omega)
        simp only [hmq, ↓reduceIte]
        have harg : 2 * Real.pi * ((m * q : ℕ) : ℝ) * ((p : ℝ) / (q : ℝ)) =
            (((m : ℤ) * p : ℤ) : ℝ) * (2 * Real.pi) := by
          push_cast; field_simp [hq_ne]
        rw [harg, show (((m : ℤ) * p : ℤ) : ℝ) * (2 * Real.pi) = 0 + (((m : ℤ) * p : ℤ) : ℝ) * (2 * Real.pi) by ring,
          Real.cos_add_int_mul_two_pi, Real.cos_zero, mul_one]
        push_cast
        have hsq : 1 - 2 * ρ + ρ ^ 2 = (1 - ρ) ^ 2 := by ring
        rw [hsq]
        have hpi : Real.pi ≠ 0 := ne_of_gt Real.pi_pos
        have h1ρ : 1 - ρ ≠ 0 := by linarith
        have hmne : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hm
        field_simp
    have hsum_val := (hasSum_zeta_two.div_const (2 * Real.pi ^ 2 * (q : ℝ) ^ 2 * (1 - ρ) ^ 2)).tsum_eq
    rw [hval, hsum_val] at hsub
    have hrhs : Real.pi ^ 2 / 6 / (2 * Real.pi ^ 2 * (q : ℝ) ^ 2 * (1 - ρ) ^ 2) =
        1 / (12 * (q : ℝ) ^ 2 * (1 - ρ) ^ 2) := by
      have hpi : Real.pi ≠ 0 := ne_of_gt Real.pi_pos
      have h1ρ : 1 - ρ ≠ 0 := by linarith
      field_simp; ring
    linarith
  have hlog2_lb_shared : (1 / 2 : ℝ) < Real.log 2 := by
    rw [Real.lt_log_iff_exp_lt (by norm_num)]
    have h14 : Real.exp (1 / 4 : ℝ) ≤ 4 / 3 := by
      have h := Real.add_one_le_exp (-(1 / 4 : ℝ))
      rw [Real.exp_neg] at h
      have hpos : (0 : ℝ) < Real.exp (1 / 4 : ℝ) := Real.exp_pos _
      have hmul := mul_le_mul_of_nonneg_right (show (3 / 4 : ℝ) ≤ (Real.exp (1 / 4 : ℝ))⁻¹ by linarith) (le_of_lt hpos)
      rw [inv_mul_cancel₀ (ne_of_gt hpos)] at hmul
      linarith
    have hsq : Real.exp (1 / 2 : ℝ) = (Real.exp (1 / 4 : ℝ)) ^ 2 := by
      rw [← Real.exp_nat_mul]; congr 1; norm_num
    rw [hsq]
    have h16 := pow_le_pow_left₀ (le_of_lt (Real.exp_pos _)) h14 2
    exact lt_of_le_of_lt h16 (by norm_num)
  refine ⟨?_, hrat_lb, hgolden_ub, ?_, ?_⟩
  · intro ρ hρ0 hρ1
    unfold weylAr1Var rtnAr1Var
    have hbase := hasSum_zeta_two.div_const (2 * Real.pi ^ 2 * (1 - ρ) ^ 2)
    have heq : weylAr1Term ρ 0 = fun k : ℕ => (1 / (k : ℝ) ^ 2) / (2 * Real.pi ^ 2 * (1 - ρ) ^ 2) := by
      ext k
      unfold weylAr1Term
      split_ifs with hk
      · simp [hk]
      · simp only [mul_zero, Real.cos_zero, mul_one]
        have hsq : 1 - 2 * ρ + ρ ^ 2 = (1 - ρ) ^ 2 := by ring
        rw [hsq]
        have hpi : Real.pi ≠ 0 := ne_of_gt Real.pi_pos
        have h1ρ : 1 - ρ ≠ 0 := by linarith
        have hkne : (k : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hk
        field_simp
    rw [heq, hbase.tsum_eq]
    have hpi : Real.pi ≠ 0 := ne_of_gt Real.pi_pos
    have h1ρ : 1 - ρ ≠ 0 := by linarith
    field_simp; ring
  · constructor
    · have hd : ∀ v : ℝ, HasDerivAt (fun x : ℝ => x ^ 2 / 2 - x ^ 3 / 3) (v * (1 - v)) v := by
        intro v
        have h1 : HasDerivAt (fun x : ℝ => x ^ 2 / 2) v v := by
          convert (hasDerivAt_pow 2 v).div_const (2 : ℝ) using 1
          norm_num
        have h2 : HasDerivAt (fun x : ℝ => x ^ 3 / 3) (v ^ 2) v := by
          convert (hasDerivAt_pow 3 v).div_const (3 : ℝ) using 1
          norm_num
        convert h1.sub h2 using 1
        ring
      have hc : Continuous (fun v : ℝ => v * (1 - v)) := by fun_prop
      rw [intervalIntegral.integral_eq_sub_of_hasDerivAt (fun v _ => hd v) (hc.intervalIntegrable 0 1)]
      norm_num
    · -- Pick concrete ρ₀ = 9999 / 10000: for ρ ∈ (ρ₀, 1), x = 1/(1-ρ) > 10000
      refine ⟨9999 / 10000, by norm_num, by norm_num, ?_⟩
      intro ρ hρ0 hρ1
      have hρ_half : (1 / 2 : ℝ) ≤ ρ := by linarith
      have h1ρ : 0 < 1 - ρ := by linarith
      set x : ℝ := 1 / (1 - ρ)
      have hx_gt : (10000 : ℝ) < x := by
        simp only [x]; rw [lt_div_iff₀ h1ρ]; linarith
      have hub := hgolden_ub ρ hρ_half hρ1
      have hlog_x : Real.log x ≤ x / 1000 + 10 := by
        have h1 : Real.log (x / 1000) ≤ x / 1000 - 1 := Real.log_le_sub_one_of_pos (by linarith)
        have h2 : Real.log 1000 < 10 := by
          rw [Real.log_lt_iff_lt_exp (by norm_num)]
          have hstep : (2 : ℝ) ≤ Real.exp 1 := by linarith [Real.add_one_le_exp (1 : ℝ)]
          have hpow : (2 : ℝ) ^ 10 ≤ (Real.exp 1) ^ 10 := pow_le_pow_left₀ (by norm_num) hstep 10
          rw [← Real.exp_nat_mul] at hpow
          have heq : ((10 : ℕ) : ℝ) * 1 = 10 := by norm_num
          rw [heq] at hpow
          linarith [show (1000 : ℝ) < (2 : ℝ) ^ 10 by norm_num]
        have hsplit : Real.log x = Real.log (x / 1000) + Real.log 1000 := by
          rw [← Real.log_mul (by linarith) (by norm_num)]; congr 1; ring
        linarith
      have hpi_lb : (3 : ℝ) < Real.pi := by linarith [Real.pi_gt_d2]
      have hcoef : 27 / (8 * Real.pi ^ 2 * ρ) < 1 := by
        rw [div_lt_one (by positivity)]; nlinarith
      have htail_lt : 1 / Real.pi ^ 2 < 1 := by
        rw [div_lt_one (by positivity)]; nlinarith
      have hratio_log : 2 * Real.log x / Real.log 2 ≤ 4 * (x / 1000 + 10) := by
        have hlog_nn : 0 ≤ Real.log x := Real.log_nonneg (by linarith)
        rw [div_le_iff₀ (by linarith : 0 < Real.log 2)]
        nlinarith
      have hgold_lt : weylAr1Var ρ phiInv < 1 * (1 + 4 * (x / 1000 + 10)) + 1 := by
        have h1 : (27 / (8 * Real.pi ^ 2 * ρ)) * (1 + 2 * Real.log x / Real.log 2) <
            1 * (1 + 4 * (x / 1000 + 10)) := by
          have hpos_r : 0 < 1 + 2 * Real.log x / Real.log 2 := by
            have : 0 ≤ 2 * Real.log x / Real.log 2 := by
              have := Real.log_nonneg (show (1 : ℝ) ≤ x by linarith)
              positivity
            linarith
          nlinarith
        linarith
      have hsr_lb : x / 24 < srAr1Var ρ := by
        unfold srAr1Var
        have h1ρ2 : 0 < 1 - ρ ^ 2 := by nlinarith
        have hfac : 1 - ρ ^ 2 = (1 - ρ) * (1 + ρ) := by ring
        have hlt2 : 1 + ρ < 2 := by linarith
        rw [div_lt_div_iff₀ (by norm_num) (by positivity)]
        have hx_mul : x * (1 - ρ) = 1 := by simp only [x]; field_simp
        nlinarith
      have hgold_lt_sr : weylAr1Var ρ phiInv < srAr1Var ρ := by linarith
      have h2sr : nonsubSrAr1Var ρ = 2 * srAr1Var ρ := by
        unfold nonsubSrAr1Var srAr1Var
        have h1ρ2 : 1 - ρ ^ 2 ≠ 0 := by nlinarith
        field_simp; ring
      refine ⟨hgold_lt_sr, ?_, by linarith, ?_⟩
      · unfold srAr1Var rtnAr1Var
        apply one_div_lt_one_div_of_lt (by positivity)
        nlinarith
      · unfold nonsubSrAr1Var rtnAr1Var
        apply one_div_lt_one_div_of_lt (by positivity)
        nlinarith
  · -- Strict asymptotic dominance of α = φ⁻¹ over EVERY rational step p / q (q ≥ 1)
    intro p q hq
    have hq_ge1 : (1 : ℝ) ≤ (q : ℝ) := Nat.one_le_cast.mpr hq
    have hq2_ge1 : (1 : ℝ) ≤ (q : ℝ) ^ 2 := by nlinarith
    set ρq : ℝ := 1 - 1 / (73 * (q : ℝ) ^ 2)
    have hρq_ge_half : (1 / 2 : ℝ) < ρq := by
      simp only [ρq]
      have : 1 / (73 * (q : ℝ) ^ 2) < (1 / 2 : ℝ) := by
        rw [div_lt_div_iff₀ (by positivity) (by norm_num)]; linarith
      linarith
    have hρq_lt1 : ρq < 1 := by
      simp only [ρq]
      have hpos_eps : 0 < 1 / (73 * (q : ℝ) ^ 2) := by positivity
      linarith
    refine ⟨ρq, by linarith, hρq_lt1, ?_⟩
    intro ρ hρq hρ1
    have hρ_half : (1 / 2 : ℝ) ≤ ρ := by linarith
    have hρ0 : 0 < ρ := by linarith
    have h1ρ : 0 < 1 - ρ := by linarith
    set x : ℝ := 1 / (1 - ρ)
    have hx_gt : 73 * (q : ℝ) ^ 2 < x := by
      simp only [x]
      rw [lt_div_iff₀ h1ρ]
      have hlt : 1 - ρ < 1 / (73 * (q : ℝ) ^ 2) := by simp only [ρq] at hρq; linarith
      have hmul := mul_lt_mul_of_pos_left hlt (by positivity : (0 : ℝ) < 73 * (q : ℝ) ^ 2)
      rw [mul_one_div_cancel (by positivity : 73 * (q : ℝ) ^ 2 ≠ 0)] at hmul
      linarith
    have hx_pos : 0 < x := by linarith
    have hlog_x : Real.log x ≤ x := by linarith [Real.log_le_sub_one_of_pos hx_pos]
    have hpi_lb : (3 : ℝ) < Real.pi := by linarith [Real.pi_gt_d2]
    have hcoef : 27 / (8 * Real.pi ^ 2 * ρ) < 1 := by
      rw [div_lt_one (by positivity)]; nlinarith
    have htail_lt : 1 / Real.pi ^ 2 < 1 := by
      rw [div_lt_one (by positivity)]; nlinarith
    have hratio_log : 2 * Real.log x / Real.log 2 ≤ 4 * x := by
      have hlog_nn : 0 ≤ Real.log x := Real.log_nonneg (by linarith)
      rw [div_le_iff₀ (by linarith : 0 < Real.log 2)]
      nlinarith
    have hub := hgolden_ub ρ hρ_half hρ1
    have hgold_lt : weylAr1Var ρ phiInv < 6 * x := by
      have h1 : (27 / (8 * Real.pi ^ 2 * ρ)) * (1 + 2 * Real.log x / Real.log 2) < 1 * (1 + 4 * x) := by
        have hpos_r : 0 < 1 + 2 * Real.log x / Real.log 2 := by
          have : 0 ≤ 2 * Real.log x / Real.log 2 := by
            have := Real.log_nonneg (show (1 : ℝ) ≤ x by linarith)
            positivity
          linarith
        nlinarith
      linarith
    have hlb := hrat_lb ρ hρ0 hρ1 p q hq
    have hrat_eq : 1 / (12 * (q : ℝ) ^ 2 * (1 - ρ) ^ 2) = x ^ 2 / (12 * (q : ℝ) ^ 2) := by
      simp only [x]
      have hqne : (q : ℝ) ≠ 0 := by linarith
      have h1ρne : 1 - ρ ≠ 0 := ne_of_gt h1ρ
      field_simp
    have hsep : 6 * x < x ^ 2 / (12 * (q : ℝ) ^ 2) := by
      rw [lt_div_iff₀ (by positivity)]
      nlinarith
    linarith

end Wave3Analytic
