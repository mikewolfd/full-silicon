/-
  D4LiuAjjanagadde.lean
  =====================
  Complete pure-kernel Lean 4.36 proof of:
    1. `ajjanagadde_circular_cone_concavity` (exact `D4LiuSpec` signature #4):
       For every dimension `d ≥ 2`, `Ω ↦ (gCone d Ω)^(-d / 2)` is concave on `(0, A_d / 2)`.
    2. `G_sphere_lt_liuFacetBound` and `G_sphere_lt_G_liu_univ` (strict improvement of
       Tianle Liu's facet bound over the Euclidean sphere lower bound `G(B_d)`).
    3. `liuFacetBound_antitone`: monotonicity `m₁ ≤ m₂ → liuFacetBound d m₂ ≤ liuFacetBound d m₁`
       for `3 ≤ m₁`, reducing `liu_theorem_B_universal_lower_bound` directly to
       `liu_theorem_B_facet_lower_bound` + `minkowski_voronoi_facet_upper_bound`.

  ZERO `sorry`, ZERO `admit`, ZERO `native_decide`, ZERO custom axioms.
-/

import D4LiuDefs
import Mathlib.Analysis.SpecialFunctions.Gamma.BohrMollerup
import Mathlib.Analysis.SpecialFunctions.Integrals.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.ArctanDeriv
import Mathlib.Analysis.SpecialFunctions.Pow.Deriv
import Mathlib.Analysis.Calculus.Deriv.Inverse
import Mathlib.Analysis.Convex.Deriv
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus

open Set Filter Topology

/-! ### 1. Positivity & Exact Hemisphere Solid-Angle Identity -/

lemma unitBallVol_pos (d : ℕ) : 0 < unitBallVol d := by
  unfold unitBallVol
  have hpi : 0 < Real.pi ^ ((d : ℝ) / 2) := Real.rpow_pos_of_pos Real.pi_pos _
  have hgam : 0 < Real.Gamma (1 + (d : ℝ) / 2) := Real.Gamma_pos_of_pos (by positivity)
  exact div_pos hpi hgam

lemma unitSphereArea_pos {d : ℕ} (hd : 1 ≤ d) : 0 < unitSphereArea d := by
  unfold unitSphereArea
  have hd_pos : (0 : ℝ) < (d : ℝ) := by exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hd)
  exact mul_pos hd_pos (unitBallVol_pos d)

lemma integral_sin_pow_zero_pi_div_two :
    ∀ n : ℕ,
      ∫ θ in (0 : ℝ)..(Real.pi / 2), Real.sin θ ^ n =
        Real.sqrt Real.pi * Real.Gamma (((n : ℝ) + 1) / 2) /
          (2 * Real.Gamma ((n : ℝ) / 2 + 1)) := by
  intro n
  induction n using Nat.strongRecOn with
  | ind n ih =>
    match n with
    | 0 =>
      simp only [pow_zero, Nat.cast_zero, zero_add, zero_div, intervalIntegral.integral_const,
        smul_eq_mul, sub_zero, mul_one, Real.Gamma_one_half_eq, Real.Gamma_one]
      rw [Real.mul_self_sqrt Real.pi_pos.le]
    | 1 =>
      simp only [pow_one, Nat.cast_one, integral_sin, Real.cos_pi_div_two, Real.cos_zero, sub_zero]
      have h1 : ((1 : ℝ) + 1) / 2 = 1 := by norm_num
      have h2 : (1 : ℝ) / 2 + 1 = (1 / 2 : ℝ) + 1 := by ring
      rw [h1, h2, Real.Gamma_one, Real.Gamma_add_one (by norm_num : (1 / 2 : ℝ) ≠ 0),
        Real.Gamma_one_half_eq]
      have hsq : Real.sqrt Real.pi ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr Real.pi_pos)
      field_simp [hsq]
    | k + 2 =>
      rw [integral_sin_pow]
      have htrig :
          (Real.sin 0 ^ (k + 1) * Real.cos 0 -
            Real.sin (Real.pi / 2) ^ (k + 1) * Real.cos (Real.pi / 2)) / ((k : ℝ) + 2) = 0 := by
        simp [Real.sin_zero, Real.cos_pi_div_two]
      rw [htrig, zero_add, ih k (by omega)]
      have harg1 : (((k + 2 : ℕ) : ℝ) + 1) / 2 = (((k : ℝ) + 1) / 2) + 1 := by
        push_cast; ring
      have harg2 : (((k + 2 : ℕ) : ℝ)) / 2 + 1 = ((k : ℝ) / 2 + 1) + 1 := by
        push_cast; ring
      rw [harg1, harg2]
      have hne1 : (((k : ℝ) + 1) / 2) ≠ 0 := by positivity
      have hne2 : ((k : ℝ) / 2 + 1) ≠ 0 := by positivity
      rw [Real.Gamma_add_one hne1, Real.Gamma_add_one hne2]
      have hg2 : Real.Gamma ((k : ℝ) / 2 + 1) ≠ 0 :=
        ne_of_gt (Real.Gamma_pos_of_pos (by positivity))
      have hk2 : ((k : ℝ) + 2) ≠ 0 := by positivity
      field_simp [hg2, hk2]

lemma hemisphere_solid_angle_eq {d : ℕ} (hd : 2 ≤ d) :
    ((d : ℝ) - 1) * unitBallVol (d - 1) *
      (∫ θ in (0 : ℝ)..(Real.pi / 2), Real.sin θ ^ (d - 2)) =
    unitSphereArea d / 2 := by
  obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le' hd
  have hsub1 : k + 2 - 1 = k + 1 := by omega
  have hsub2 : k + 2 - 2 = k := by omega
  rw [hsub1, hsub2, integral_sin_pow_zero_pi_div_two k]
  unfold unitSphereArea unitBallVol
  have hpi_pos : 0 < Real.pi := Real.pi_pos
  have hpi_pow : Real.pi ^ (((k + 1 : ℕ) : ℝ) / 2) * Real.sqrt Real.pi =
      Real.pi ^ (((k + 2 : ℕ) : ℝ) / 2) := by
    rw [Real.sqrt_eq_rpow, ← Real.rpow_add hpi_pos]
    congr 1; push_cast; ring
  have hg1 : Real.Gamma (1 + ((k + 1 : ℕ) : ℝ) / 2) =
      (((k : ℝ) + 1) / 2) * Real.Gamma (((k : ℝ) + 1) / 2) := by
    have h : 1 + ((k + 1 : ℕ) : ℝ) / 2 = (((k : ℝ) + 1) / 2) + 1 := by push_cast; ring
    rw [h, Real.Gamma_add_one (by positivity)]
  have hg2 : Real.Gamma (1 + ((k + 2 : ℕ) : ℝ) / 2) =
      ((k : ℝ) / 2 + 1) * Real.Gamma ((k : ℝ) / 2 + 1) := by
    have h : 1 + ((k + 2 : ℕ) : ℝ) / 2 = ((k : ℝ) / 2 + 1) + 1 := by push_cast; ring
    rw [h, Real.Gamma_add_one (by positivity)]
  rw [hg1, hg2]
  have hne1 : Real.Gamma (((k : ℝ) + 1) / 2) ≠ 0 :=
    ne_of_gt (Real.Gamma_pos_of_pos (by positivity))
  have hne2 : Real.Gamma ((k : ℝ) / 2 + 1) ≠ 0 :=
    ne_of_gt (Real.Gamma_pos_of_pos (by positivity))
  have hk1 : ((k : ℝ) + 1) ≠ 0 := by positivity
  have hk2 : ((k : ℝ) + 2) ≠ 0 := by positivity
  have hcast1 : (((k + 2 : ℕ) : ℝ) - 1) = (k : ℝ) + 1 := by push_cast; ring
  have hcast2 : (((k + 2 : ℕ) : ℝ)) = (k : ℝ) + 2 := by push_cast; ring
  rw [hcast1, hcast2]
  calc ((k : ℝ) + 1) *
        (Real.pi ^ (((k + 1 : ℕ) : ℝ) / 2) /
          ((((k : ℝ) + 1) / 2) * Real.Gamma (((k : ℝ) + 1) / 2))) *
        (Real.sqrt Real.pi * Real.Gamma (((k : ℝ) + 1) / 2) /
          (2 * Real.Gamma ((k : ℝ) / 2 + 1)))
      = (Real.pi ^ (((k + 1 : ℕ) : ℝ) / 2) * Real.sqrt Real.pi) /
          Real.Gamma ((k : ℝ) / 2 + 1) := by
        field_simp [hne1, hne2, hk1]
    _ = Real.pi ^ (((k + 2 : ℕ) : ℝ) / 2) / Real.Gamma ((k : ℝ) / 2 + 1) := by rw [hpi_pow]
    _ = ((k : ℝ) + 2) *
          (Real.pi ^ (((k + 2 : ℕ) : ℝ) / 2) /
            (((k : ℝ) / 2 + 1) * Real.Gamma ((k : ℝ) / 2 + 1))) / 2 := by
        field_simp [hne2, hk2]
    _ = ((k : ℝ) + 2) *
          (Real.pi ^ (((k : ℝ) + 2) / 2) /
            (((k : ℝ) / 2 + 1) * Real.Gamma ((k : ℝ) / 2 + 1))) / 2 := by
        rw [← hcast2]

/-! ### 2. Smoothness, Strict Monotonicity, and Inverse Derivative of `coneSolidAngle` -/

lemma coneSolidAngle_zero (d : ℕ) : coneSolidAngle d 0 = 0 := by
  simp [coneSolidAngle, Real.arctan_zero]

lemma coneSolidAngle_hasDerivAt {d : ℕ} (hd : 2 ≤ d) (r : ℝ) :
    HasDerivAt (coneSolidAngle d)
      (((d : ℝ) - 1) * unitBallVol (d - 1) *
        (Real.sin (Real.arctan r) ^ (d - 2) * (1 / (1 + r ^ 2)))) r := by
  unfold coneSolidAngle
  have hcont : Continuous (fun θ : ℝ => Real.sin θ ^ (d - 2)) := by fun_prop
  have hint_deriv :
      HasDerivAt (fun u : ℝ => ∫ θ in (0 : ℝ)..u, Real.sin θ ^ (d - 2))
        (Real.sin (Real.arctan r) ^ (d - 2)) (Real.arctan r) :=
    intervalIntegral.integral_hasDerivAt_right (hcont.intervalIntegrable _ _)
      hcont.stronglyMeasurable.stronglyMeasurableAtFilter hcont.continuousAt
  have hcomp := hint_deriv.comp r (Real.hasDerivAt_arctan r)
  exact hcomp.const_mul (((d : ℝ) - 1) * unitBallVol (d - 1))

lemma coneSolidAngle_deriv_simp {d : ℕ} (hd : 2 ≤ d) {r : ℝ} (hr : 0 < r) :
    ((d : ℝ) - 1) * unitBallVol (d - 1) *
      (Real.sin (Real.arctan r) ^ (d - 2) * (1 / (1 + r ^ 2))) =
    ((d : ℝ) - 1) * unitBallVol (d - 1) * (r ^ (d - 2) * (1 + r ^ 2) ^ (-(d : ℝ) / 2)) := by
  have h1r : 0 < 1 + r ^ 2 := by positivity
  rw [Real.sin_arctan, div_pow]
  have hsq : Real.sqrt (1 + r ^ 2) ^ (d - 2) = (1 + r ^ 2) ^ (((d - 2 : ℕ) : ℝ) / 2) := by
    rw [Real.sqrt_eq_rpow, ← Real.rpow_natCast, ← Real.rpow_mul h1r.le]
    congr 1; ring
  rw [hsq]
  have hpow : (1 + r ^ 2) ^ (-(d : ℝ) / 2) =
      ((1 + r ^ 2) ^ (((d - 2 : ℕ) : ℝ) / 2))⁻¹ * (1 + r ^ 2)⁻¹ := by
    rw [← Real.rpow_neg h1r.le, ← Real.rpow_neg_one (1 + r ^ 2), ← Real.rpow_add h1r]
    congr 1
    have hcast : ((d - 2 : ℕ) : ℝ) = (d : ℝ) - 2 := Nat.cast_sub hd
    rw [hcast]; ring
  rw [hpow]
  ring

lemma coneSolidAngle_deriv_pos {d : ℕ} (hd : 2 ≤ d) {r : ℝ} (hr : 0 < r) :
    0 < ((d : ℝ) - 1) * unitBallVol (d - 1) * (r ^ (d - 2) * (1 + r ^ 2) ^ (-(d : ℝ) / 2)) := by
  have hd1 : (0 : ℝ) < (d : ℝ) - 1 := by
    have : (2 : ℝ) ≤ (d : ℝ) := by exact_mod_cast hd
    linarith
  have hv : 0 < unitBallVol (d - 1) := unitBallVol_pos (d - 1)
  have hrp : 0 < r ^ (d - 2) := pow_pos hr _
  have h1r : 0 < (1 + r ^ 2) ^ (-(d : ℝ) / 2) := Real.rpow_pos_of_pos (by positivity) _
  positivity

lemma coneSolidAngle_continuous {d : ℕ} (hd : 2 ≤ d) : Continuous (coneSolidAngle d) :=
  continuous_iff_continuousAt.mpr fun r => (coneSolidAngle_hasDerivAt hd r).continuousAt

lemma coneSolidAngle_strictMonoOn_Ici {d : ℕ} (hd : 2 ≤ d) :
    StrictMonoOn (coneSolidAngle d) (Ici 0) := by
  refine strictMonoOn_of_deriv_pos (convex_Ici 0) (coneSolidAngle_continuous hd).continuousOn ?_
  intro r hr
  rw [interior_Ici] at hr
  rw [(coneSolidAngle_hasDerivAt hd r).deriv, coneSolidAngle_deriv_simp hd hr]
  exact coneSolidAngle_deriv_pos hd hr

lemma coneSolidAngle_tendsto_half_area {d : ℕ} (hd : 2 ≤ d) :
    Tendsto (coneSolidAngle d) atTop (𝓝 (unitSphereArea d / 2)) := by
  rw [← hemisphere_solid_angle_eq hd]
  unfold coneSolidAngle
  have hcont : Continuous (fun u : ℝ => ∫ θ in (0 : ℝ)..u, Real.sin θ ^ (d - 2)) := by
    refine continuous_iff_continuousAt.mpr fun u => ?_
    have hc : Continuous (fun θ : ℝ => Real.sin θ ^ (d - 2)) := by fun_prop
    exact (intervalIntegral.integral_hasDerivAt_right (hc.intervalIntegrable _ _)
      hc.stronglyMeasurable.stronglyMeasurableAtFilter hc.continuousAt).continuousAt
  have hcomp : Tendsto (fun r : ℝ => ∫ θ in (0 : ℝ)..(Real.arctan r), Real.sin θ ^ (d - 2))
      atTop (𝓝 (∫ θ in (0 : ℝ)..(Real.pi / 2), Real.sin θ ^ (d - 2))) :=
    (hcont.tendsto (Real.pi / 2)).comp
      (Real.tendsto_arctan_atTop.mono_right nhdsWithin_le_nhds)
  exact hcomp.const_mul (((d : ℝ) - 1) * unitBallVol (d - 1))

lemma exists_unique_coneRadius {d : ℕ} (hd : 2 ≤ d) {Ω : ℝ}
    (hΩ : Ω ∈ Ioo 0 (unitSphereArea d / 2)) :
    ∃ r : ℝ, 0 < r ∧ coneSolidAngle d r = Ω := by
  have htend := coneSolidAngle_tendsto_half_area hd
  have hev : ∀ᶠ R in atTop, Ω < coneSolidAngle d R :=
    htend.eventually (Ioi_mem_nhds hΩ.2)
  obtain ⟨R, hR⟩ := (hev.and (eventually_gt_atTop (0 : ℝ))).exists
  have hIVT : Ω ∈ Icc (coneSolidAngle d 0) (coneSolidAngle d R) := by
    rw [coneSolidAngle_zero]
    exact ⟨hΩ.1.le, hR.1.le⟩
  obtain ⟨r, hr_Icc, hr_eq⟩ :=
    intermediate_value_Icc hR.2.le (coneSolidAngle_continuous hd).continuousOn hIVT
  have hr_pos : 0 < r := by
    rcases eq_or_lt_of_le hr_Icc.1 with rfl | hpos
    · rw [coneSolidAngle_zero] at hr_eq; linarith [hΩ.1]
    · exact hpos
  exact ⟨r, hr_pos, hr_eq⟩

lemma coneRadiusOfSolidAngle_spec {d : ℕ} (hd : 2 ≤ d) {Ω : ℝ}
    (hΩ : Ω ∈ Ioo 0 (unitSphereArea d / 2)) :
    0 < coneRadiusOfSolidAngle d Ω ∧ coneSolidAngle d (coneRadiusOfSolidAngle d Ω) = Ω := by
  obtain ⟨r, hr_pos, hr_eq⟩ := exists_unique_coneRadius hd hΩ
  have hgreatest : IsGreatest { x : ℝ | 0 ≤ x ∧ coneSolidAngle d x ≤ Ω } r := by
    refine ⟨⟨hr_pos.le, hr_eq.le⟩, ?_⟩
    rintro x ⟨hx0, hxle⟩
    rw [← hr_eq] at hxle
    exact (coneSolidAngle_strictMonoOn_Ici hd).le_iff_le hx0 hr_pos.le |>.mp hxle
  have heq : coneRadiusOfSolidAngle d Ω = r := hgreatest.csSup_eq
  rw [heq]
  exact ⟨hr_pos, hr_eq⟩

lemma coneRadiusOfSolidAngle_eq_of_eq {d : ℕ} (hd : 2 ≤ d) {r Ω : ℝ}
    (hr : 0 < r) (hΩ : coneSolidAngle d r = Ω) :
    coneRadiusOfSolidAngle d Ω = r := by
  have hgreatest : IsGreatest { x : ℝ | 0 ≤ x ∧ coneSolidAngle d x ≤ Ω } r := by
    refine ⟨⟨hr.le, hΩ.le⟩, ?_⟩
    rintro x ⟨hx0, hxle⟩
    rw [← hΩ] at hxle
    exact (coneSolidAngle_strictMonoOn_Ici hd).le_iff_le hx0 hr.le |>.mp hxle
  exact hgreatest.csSup_eq

lemma coneRadiusOfSolidAngle_strictMonoOn {d : ℕ} (hd : 2 ≤ d) :
    StrictMonoOn (coneRadiusOfSolidAngle d) (Ioo 0 (unitSphereArea d / 2)) := by
  intro Ω₁ hΩ₁ Ω₂ hΩ₂ hlt
  obtain ⟨hr1_pos, hr1_eq⟩ := coneRadiusOfSolidAngle_spec hd hΩ₁
  obtain ⟨hr2_pos, hr2_eq⟩ := coneRadiusOfSolidAngle_spec hd hΩ₂
  by_contra hge
  push_neg at hge
  have hle : coneSolidAngle d (coneRadiusOfSolidAngle d Ω₂) ≤
      coneSolidAngle d (coneRadiusOfSolidAngle d Ω₁) :=
    (coneSolidAngle_strictMonoOn_Ici hd).monotoneOn hr2_pos.le hr1_pos.le hge
  rw [hr1_eq, hr2_eq] at hle
  linarith

lemma coneRadiusOfSolidAngle_continuousAt {d : ℕ} (hd : 2 ≤ d) {Ω : ℝ}
    (hΩ : Ω ∈ Ioo 0 (unitSphereArea d / 2)) :
    ContinuousAt (coneRadiusOfSolidAngle d) Ω := by
  obtain ⟨hr_pos, hr_eq⟩ := coneRadiusOfSolidAngle_spec hd hΩ
  let r := coneRadiusOfSolidAngle d Ω
  rw [Metric.continuousAt_iff]
  intro ε hε
  let δr : ℝ := min (ε / 2) (r / 2)
  have hδr_pos : 0 < δr := lt_min (half_pos hε) (half_pos hr_pos)
  have hr_lo_pos : 0 < r - δr := by
    have : δr ≤ r / 2 := min_le_right _ _
    linarith
  have hΩ_lo : coneSolidAngle d (r - δr) < Ω := by
    rw [← hr_eq]
    exact coneSolidAngle_strictMonoOn_Ici hd (mem_Ici.mpr hr_lo_pos.le) (mem_Ici.mpr hr_pos.le) (by linarith)
  have hΩ_hi : Ω < coneSolidAngle d (r + δr) := by
    rw [← hr_eq]
    exact coneSolidAngle_strictMonoOn_Ici hd (mem_Ici.mpr hr_pos.le) (mem_Ici.mpr (by linarith)) (by linarith)
  have hΩ_lo_pos : 0 < coneSolidAngle d (r - δr) := by
    rw [← coneSolidAngle_zero d]
    exact coneSolidAngle_strictMonoOn_Ici hd (mem_Ici.mpr le_rfl) (mem_Ici.mpr hr_lo_pos.le) hr_lo_pos
  have hΩ_hi_lt : coneSolidAngle d (r + δr) < unitSphereArea d / 2 := by
    have htend := coneSolidAngle_tendsto_half_area hd
    have hlt_all : ∀ x > r + δr, coneSolidAngle d (r + δr) < coneSolidAngle d x :=
      fun x hx => coneSolidAngle_strictMonoOn_Ici hd (mem_Ici.mpr (by linarith))
        (mem_Ici.mpr (by linarith)) hx
    have hstrict : coneSolidAngle d (r + δr) < coneSolidAngle d (r + δr + 1) :=
      hlt_all (r + δr + 1) (by linarith)
    have hle_lim2 : coneSolidAngle d (r + δr + 1) ≤ unitSphereArea d / 2 :=
      ge_of_tendsto htend ((eventually_gt_atTop (r + δr + 1)).mono fun x hx =>
        (coneSolidAngle_strictMonoOn_Ici hd (mem_Ici.mpr (by linarith))
          (mem_Ici.mpr (by linarith)) hx).le)
    linarith
  let δ : ℝ := min (Ω - coneSolidAngle d (r - δr)) (coneSolidAngle d (r + δr) - Ω)
  have hδ_pos : 0 < δ := lt_min (sub_pos.mpr hΩ_lo) (sub_pos.mpr hΩ_hi)
  refine ⟨δ, hδ_pos, fun Ω' hdist => ?_⟩
  rw [Real.dist_eq] at hdist ⊢
  have hΩ'_lo : coneSolidAngle d (r - δr) < Ω' := by
    have : δ ≤ Ω - coneSolidAngle d (r - δr) := min_le_left _ _
    linarith [(abs_lt.mp hdist).1]
  have hΩ'_hi : Ω' < coneSolidAngle d (r + δr) := by
    have : δ ≤ coneSolidAngle d (r + δr) - Ω := min_le_right _ _
    linarith [(abs_lt.mp hdist).2]
  have hΩ'_mem : Ω' ∈ Ioo 0 (unitSphereArea d / 2) :=
    ⟨lt_trans hΩ_lo_pos hΩ'_lo, lt_trans hΩ'_hi hΩ_hi_lt⟩
  have hlo_mem : coneSolidAngle d (r - δr) ∈ Ioo 0 (unitSphereArea d / 2) :=
    ⟨hΩ_lo_pos, lt_trans hΩ_lo hΩ.2⟩
  have hhi_mem : coneSolidAngle d (r + δr) ∈ Ioo 0 (unitSphereArea d / 2) :=
    ⟨lt_trans hΩ.1 hΩ_hi, hΩ_hi_lt⟩
  have hr'_lo : r - δr < coneRadiusOfSolidAngle d Ω' := by
    rw [← coneRadiusOfSolidAngle_eq_of_eq hd hr_lo_pos rfl]
    exact coneRadiusOfSolidAngle_strictMonoOn hd hlo_mem hΩ'_mem hΩ'_lo
  have hr'_hi : coneRadiusOfSolidAngle d Ω' < r + δr := by
    rw [← coneRadiusOfSolidAngle_eq_of_eq hd (by linarith : 0 < r + δr) rfl]
    exact coneRadiusOfSolidAngle_strictMonoOn hd hΩ'_mem hhi_mem hΩ'_hi
  have hδr_lt_ε : δr < ε := lt_of_le_of_lt (min_le_left _ _) (half_lt_self hε)
  rw [abs_lt]
  constructor <;> linarith

lemma coneRadiusOfSolidAngle_hasDerivAt {d : ℕ} (hd : 2 ≤ d) {Ω : ℝ}
    (hΩ : Ω ∈ Ioo 0 (unitSphereArea d / 2)) :
    HasDerivAt (coneRadiusOfSolidAngle d)
      ((((d : ℝ) - 1) * unitBallVol (d - 1) *
        ((coneRadiusOfSolidAngle d Ω) ^ (d - 2) *
          (1 + (coneRadiusOfSolidAngle d Ω) ^ 2) ^ (-(d : ℝ) / 2)))⁻¹) Ω := by
  obtain ⟨hr_pos, _⟩ := coneRadiusOfSolidAngle_spec hd hΩ
  have hΩ_deriv : HasDerivAt (coneSolidAngle d)
      (((d : ℝ) - 1) * unitBallVol (d - 1) *
        ((coneRadiusOfSolidAngle d Ω) ^ (d - 2) *
          (1 + (coneRadiusOfSolidAngle d Ω) ^ 2) ^ (-(d : ℝ) / 2)))
      (coneRadiusOfSolidAngle d Ω) := by
    rw [← coneSolidAngle_deriv_simp hd hr_pos]
    exact coneSolidAngle_hasDerivAt hd (coneRadiusOfSolidAngle d Ω)
  have hderiv_ne :
      ((d : ℝ) - 1) * unitBallVol (d - 1) *
        ((coneRadiusOfSolidAngle d Ω) ^ (d - 2) *
          (1 + (coneRadiusOfSolidAngle d Ω) ^ 2) ^ (-(d : ℝ) / 2)) ≠ 0 :=
    ne_of_gt (coneSolidAngle_deriv_pos hd hr_pos)
  have hev : ∀ᶠ Ω' in 𝓝 Ω, coneSolidAngle d (coneRadiusOfSolidAngle d Ω') = Ω' := by
    filter_upwards [isOpen_Ioo.mem_nhds hΩ] with Ω' hΩ'
    exact (coneRadiusOfSolidAngle_spec hd hΩ').2
  exact hΩ_deriv.of_local_left_inverse (coneRadiusOfSolidAngle_continuousAt hd hΩ) hderiv_ne hev

/-! ### 3. Closed-Form Derivative of `ψ_d(Ω) = g_d(Ω)^(-d / 2)` and Ajjanagadde Concavity -/

/-- The auxiliary radial factor `x ↦ (1 + x)^(d/2) * (1 + ((d-1)/(d+1)) x)^(-d/2 - 1) * (1 - x/(d+1))`. -/
private noncomputable def ajjFactor (d : ℕ) (x : ℝ) : ℝ :=
  (1 + x) ^ ((d : ℝ) / 2) *
    (1 + ((d : ℝ) - 1) / ((d : ℝ) + 1) * x) ^ (-(d : ℝ) / 2 - 1) *
    (1 - x / ((d : ℝ) + 1))

private lemma ajjFactor_hasDerivAt {d : ℕ} (hd : 2 ≤ d) {x : ℝ} (hx : 0 < x) :
    HasDerivAt (ajjFactor d)
      (-((d : ℝ) * ((d : ℝ) + 2) / ((d : ℝ) + 1) ^ 2) * x *
        (1 + x) ^ ((d : ℝ) / 2 - 1) *
        (1 + ((d : ℝ) - 1) / ((d : ℝ) + 1) * x) ^ (-(d : ℝ) / 2 - 2)) x := by
  have hd2 : (2 : ℝ) ≤ (d : ℝ) := by exact_mod_cast hd
  let α : ℝ := ((d : ℝ) - 1) / ((d : ℝ) + 1)
  have hα_pos : 0 < α := div_pos (by linarith) (by linarith)
  have hA_pos : 0 < 1 + x := by linarith
  have hB_pos : 0 < 1 + α * x := by positivity
  have h1 : HasDerivAt (fun t : ℝ => (1 + t) ^ ((d : ℝ) / 2))
      (1 * ((d : ℝ) / 2) * (1 + x) ^ ((d : ℝ) / 2 - 1)) x :=
    ((hasDerivAt_id x).const_add 1).rpow_const (Or.inl hA_pos.ne')
  have h2 : HasDerivAt (fun t : ℝ => (1 + α * t) ^ (-(d : ℝ) / 2 - 1))
      (α * (-(d : ℝ) / 2 - 1) * (1 + α * x) ^ (-(d : ℝ) / 2 - 1 - 1)) x := by
    have hlin : HasDerivAt (fun t : ℝ => 1 + α * t) α x := by
      simpa using ((hasDerivAt_id x).const_mul α).const_add 1
    exact hlin.rpow_const (Or.inl hB_pos.ne')
  have h3 : HasDerivAt (fun t : ℝ => 1 - t / ((d : ℝ) + 1)) (-(1 / ((d : ℝ) + 1))) x := by
    have hlin : HasDerivAt (fun t : ℝ => t / ((d : ℝ) + 1)) (1 / ((d : ℝ) + 1)) x :=
      (hasDerivAt_id x).div_const ((d : ℝ) + 1)
    simpa using hlin.const_sub 1
  have hprod : HasDerivAt (ajjFactor d)
      (((1 * ((d : ℝ) / 2) * (1 + x) ^ ((d : ℝ) / 2 - 1)) * (1 + α * x) ^ (-(d : ℝ) / 2 - 1) +
        (1 + x) ^ ((d : ℝ) / 2) *
          (α * (-(d : ℝ) / 2 - 1) * (1 + α * x) ^ (-(d : ℝ) / 2 - 1 - 1))) *
          (1 - x / ((d : ℝ) + 1)) +
        ((1 + x) ^ ((d : ℝ) / 2) * (1 + α * x) ^ (-(d : ℝ) / 2 - 1)) *
          (-(1 / ((d : ℝ) + 1)))) x :=
    (h1.mul h2).mul h3
  convert hprod using 1
  have hA_split : (1 + x) ^ ((d : ℝ) / 2) = (1 + x) ^ ((d : ℝ) / 2 - 1) * (1 + x) := by
    rw [← Real.rpow_add_one hA_pos.ne']; congr 1; ring
  have hB_split : (1 + α * x) ^ (-(d : ℝ) / 2 - 1) =
      (1 + α * x) ^ (-(d : ℝ) / 2 - 2) * (1 + α * x) := by
    rw [← Real.rpow_add_one hB_pos.ne']; congr 1; ring
  have hexp_eq : -(d : ℝ) / 2 - 1 - 1 = -(d : ℝ) / 2 - 2 := by ring
  rw [hexp_eq, hA_split, hB_split]
  have hd1_ne : ((d : ℝ) + 1) ≠ 0 := by linarith
  dsimp only [α]
  field_simp [hd1_ne]
  ring

private lemma ajjFactor_strictAntiOn_Ici {d : ℕ} (hd : 2 ≤ d) :
    StrictAntiOn (ajjFactor d) (Ici 0) := by
  have hd2 : (2 : ℝ) ≤ (d : ℝ) := by exact_mod_cast hd
  have hcont : ContinuousOn (ajjFactor d) (Ici 0) := by
    intro x hx
    have hx0 : 0 ≤ x := hx
    have hA_ne : 1 + x ≠ 0 := by linarith
    have hα_pos : 0 < ((d : ℝ) - 1) / ((d : ℝ) + 1) := div_pos (by linarith) (by linarith)
    have hB_ne : 1 + ((d : ℝ) - 1) / ((d : ℝ) + 1) * x ≠ 0 := by positivity
    have hc1 : ContinuousAt (fun t : ℝ => (1 + t) ^ ((d : ℝ) / 2)) x :=
      ((continuousAt_const.add continuousAt_id).rpow_const (Or.inl hA_ne))
    have hc2 : ContinuousAt
        (fun t : ℝ => (1 + ((d : ℝ) - 1) / ((d : ℝ) + 1) * t) ^ (-(d : ℝ) / 2 - 1)) x :=
      ((continuousAt_const.add (continuousAt_const.mul continuousAt_id)).rpow_const (Or.inl hB_ne))
    have hc3 : ContinuousAt (fun t : ℝ => 1 - t / ((d : ℝ) + 1)) x :=
      continuousAt_const.sub (continuousAt_id.div_const _)
    exact ((hc1.mul hc2).mul hc3).continuousWithinAt
  refine strictAntiOn_of_deriv_neg (convex_Ici 0) hcont ?_
  intro x hx
  rw [interior_Ici] at hx
  rw [(ajjFactor_hasDerivAt hd hx).deriv]
  have hx_pos : 0 < x := hx
  have hA_pos : 0 < (1 + x) ^ ((d : ℝ) / 2 - 1) := Real.rpow_pos_of_pos (by linarith) _
  have hα_pos : 0 < ((d : ℝ) - 1) / ((d : ℝ) + 1) := div_pos (by linarith) (by linarith)
  have hB_pos : 0 < (1 + ((d : ℝ) - 1) / ((d : ℝ) + 1) * x) ^ (-(d : ℝ) / 2 - 2) :=
    Real.rpow_pos_of_pos (by positivity) _
  have hc_pos : 0 < (d : ℝ) * ((d : ℝ) + 2) / ((d : ℝ) + 1) ^ 2 := by positivity
  nlinarith [mul_pos (mul_pos hc_pos hx_pos) (mul_pos hA_pos hB_pos)]

private lemma ajjFactor_zero (d : ℕ) : ajjFactor d 0 = 1 := by
  simp [ajjFactor]

lemma coneNSMByRadius_rpow_eq {d : ℕ} (hd : 2 ≤ d) {r : ℝ} (hr : 0 < r) :
    (coneNSMByRadius d r) ^ (-(d : ℝ) / 2) =
      (((d : ℝ) + 2) ^ ((d : ℝ) / 2) * unitBallVol (d - 1) / (d : ℝ)) *
        (r ^ (d - 1) * (1 + ((d : ℝ) - 1) / ((d : ℝ) + 1) * r ^ 2) ^ (-(d : ℝ) / 2)) := by
  have hd2 : (2 : ℝ) ≤ (d : ℝ) := by exact_mod_cast hd
  have hd_pos : (0 : ℝ) < (d : ℝ) := by linarith
  have hV_pos : 0 < coneVol d r := by
    unfold coneVol
    have hv := unitBallVol_pos (d - 1)
    have hrp : 0 < r ^ (d - 1) := pow_pos hr _
    positivity
  have hnum_pos : 0 < 1 + ((d : ℝ) - 1) / ((d : ℝ) + 1) * r ^ 2 := by
    have : 0 < ((d : ℝ) - 1) / ((d : ℝ) + 1) := div_pos (by linarith) (by linarith)
    positivity
  have hden_pos : 0 < ((d : ℝ) + 2) * (coneVol d r) ^ ((2 : ℝ) / (d : ℝ)) := by
    have : 0 < (coneVol d r) ^ ((2 : ℝ) / (d : ℝ)) := Real.rpow_pos_of_pos hV_pos _
    positivity
  unfold coneNSMByRadius
  rw [Real.div_rpow hnum_pos.le hden_pos.le]
  have hden_neg :
      (((d : ℝ) + 2) * (coneVol d r) ^ ((2 : ℝ) / (d : ℝ))) ^ (-(d : ℝ) / 2) =
      ((((d : ℝ) + 2) ^ ((d : ℝ) / 2) * coneVol d r))⁻¹ := by
    have hexp : -(d : ℝ) / 2 = -((d : ℝ) / 2) := by ring
    rw [hexp, Real.rpow_neg hden_pos.le,
      Real.mul_rpow (by linarith : (0 : ℝ) ≤ (d : ℝ) + 2) (Real.rpow_nonneg hV_pos.le _),
      ← Real.rpow_mul hV_pos.le]
    have hmul : (2 : ℝ) / (d : ℝ) * ((d : ℝ) / 2) = 1 := by field_simp [hd_pos.ne']
    rw [hmul, Real.rpow_one]
  rw [hden_neg, div_inv_eq_mul]
  unfold coneVol
  ring

private lemma psiRadius_hasDerivAt {d : ℕ} (hd : 2 ≤ d) {r : ℝ} (hr : 0 < r) :
    HasDerivAt
      (fun t : ℝ =>
        (((d : ℝ) + 2) ^ ((d : ℝ) / 2) * unitBallVol (d - 1) / (d : ℝ)) *
          (t ^ (d - 1) * (1 + ((d : ℝ) - 1) / ((d : ℝ) + 1) * t ^ 2) ^ (-(d : ℝ) / 2)))
      ((((d : ℝ) + 2) ^ ((d : ℝ) / 2) * unitBallVol (d - 1) / (d : ℝ)) *
        (((d : ℝ) - 1) * r ^ (d - 2) * (1 - r ^ 2 / ((d : ℝ) + 1)) *
          (1 + ((d : ℝ) - 1) / ((d : ℝ) + 1) * r ^ 2) ^ (-(d : ℝ) / 2 - 1))) r := by
  have hd2 : (2 : ℝ) ≤ (d : ℝ) := by exact_mod_cast hd
  let α : ℝ := ((d : ℝ) - 1) / ((d : ℝ) + 1)
  have hα_pos : 0 < α := div_pos (by linarith) (by linarith)
  have hB_pos : 0 < 1 + α * r ^ 2 := by positivity
  have h1 : HasDerivAt (fun t : ℝ => t ^ (d - 1)) (((d - 1 : ℕ) : ℝ) * r ^ (d - 1 - 1)) r :=
    hasDerivAt_pow (d - 1) r
  have h2 : HasDerivAt (fun t : ℝ => (1 + α * t ^ 2) ^ (-(d : ℝ) / 2))
      ((α * (2 * r)) * (-(d : ℝ) / 2) * (1 + α * r ^ 2) ^ (-(d : ℝ) / 2 - 1)) r := by
    have hq : HasDerivAt (fun t : ℝ => 1 + α * t ^ 2) (α * (2 * r)) r := by
      have hsq : HasDerivAt (fun t : ℝ => t ^ 2) (2 * r) r := by
        simpa using hasDerivAt_pow 2 r
      simpa using (hsq.const_mul α).const_add 1
    exact hq.rpow_const (Or.inl hB_pos.ne')
  have hprod := (h1.mul h2).const_mul
    (((d : ℝ) + 2) ^ ((d : ℝ) / 2) * unitBallVol (d - 1) / (d : ℝ))
  convert hprod using 1
  congr 1
  have hB_split : (1 + α * r ^ 2) ^ (-(d : ℝ) / 2) =
      (1 + α * r ^ 2) ^ (-(d : ℝ) / 2 - 1) * (1 + α * r ^ 2) := by
    rw [← Real.rpow_add_one hB_pos.ne']; congr 1; ring
  have hsub_eq : d - 1 - 1 = d - 2 := by omega
  have hr_split : r ^ (d - 1) = r ^ (d - 2) * r := by
    have h : d - 1 = (d - 2) + 1 := by omega
    rw [h, pow_succ]
  have hcast : ((d - 1 : ℕ) : ℝ) = (d : ℝ) - 1 := Nat.cast_sub (by omega)
  rw [hsub_eq, hr_split, hcast, hB_split]
  have hd1_ne : ((d : ℝ) + 1) ≠ 0 := by linarith
  dsimp only [α]
  field_simp [hd1_ne]
  ring

lemma gCone_rpow_hasDerivAt {d : ℕ} (hd : 2 ≤ d) {Ω : ℝ}
    (hΩ : Ω ∈ Ioo 0 (unitSphereArea d / 2)) :
    HasDerivAt (fun t => (gCone d t) ^ (-(d : ℝ) / 2))
      ((((d : ℝ) + 2) ^ ((d : ℝ) / 2) / (d : ℝ)) *
        ajjFactor d (coneRadiusOfSolidAngle d Ω ^ 2)) Ω := by
  obtain ⟨hr_pos, _⟩ := coneRadiusOfSolidAngle_spec hd hΩ
  let r := coneRadiusOfSolidAngle d Ω
  let ψr : ℝ → ℝ := fun t =>
    (((d : ℝ) + 2) ^ ((d : ℝ) / 2) * unitBallVol (d - 1) / (d : ℝ)) *
      (t ^ (d - 1) * (1 + ((d : ℝ) - 1) / ((d : ℝ) + 1) * t ^ 2) ^ (-(d : ℝ) / 2))
  have hcomp := (psiRadius_hasDerivAt hd hr_pos).comp Ω (coneRadiusOfSolidAngle_hasDerivAt hd hΩ)
  have hev : (fun t => (gCone d t) ^ (-(d : ℝ) / 2)) =ᶠ[𝓝 Ω]
      (ψr ∘ coneRadiusOfSolidAngle d) := by
    filter_upwards [isOpen_Ioo.mem_nhds hΩ] with t ht
    have htr_pos : 0 < coneRadiusOfSolidAngle d t := (coneRadiusOfSolidAngle_spec hd ht).1
    exact coneNSMByRadius_rpow_eq hd htr_pos
  refine (hcomp.congr_of_eventuallyEq hev).congr_deriv ?_
  have hd2 : (2 : ℝ) ≤ (d : ℝ) := by exact_mod_cast hd
  have hd1_ne : ((d : ℝ) - 1) ≠ 0 := by linarith
  have hv_ne : unitBallVol (d - 1) ≠ 0 := ne_of_gt (unitBallVol_pos (d - 1))
  have hr_pow_ne : r ^ (d - 2) ≠ 0 := pow_ne_zero _ hr_pos.ne'
  have h1r_pos : 0 < 1 + r ^ 2 := by positivity
  have hinv_rpow : ((1 + r ^ 2) ^ (-(d : ℝ) / 2))⁻¹ = (1 + r ^ 2) ^ ((d : ℝ) / 2) := by
    have hexp : -(d : ℝ) / 2 = -((d : ℝ) / 2) := by ring
    rw [hexp, Real.rpow_neg h1r_pos.le, inv_inv]
  unfold ajjFactor
  change ((((d : ℝ) + 2) ^ ((d : ℝ) / 2) * unitBallVol (d - 1) / (d : ℝ)) *
      (((d : ℝ) - 1) * r ^ (d - 2) * (1 - r ^ 2 / ((d : ℝ) + 1)) *
        (1 + ((d : ℝ) - 1) / ((d : ℝ) + 1) * r ^ 2) ^ (-(d : ℝ) / 2 - 1))) *
      (((d : ℝ) - 1) * unitBallVol (d - 1) *
        (r ^ (d - 2) * (1 + r ^ 2) ^ (-(d : ℝ) / 2)))⁻¹ =
    (((d : ℝ) + 2) ^ ((d : ℝ) / 2) / (d : ℝ)) *
      ((1 + r ^ 2) ^ ((d : ℝ) / 2) *
        (1 + ((d : ℝ) - 1) / ((d : ℝ) + 1) * r ^ 2) ^ (-(d : ℝ) / 2 - 1) *
        (1 - r ^ 2 / ((d : ℝ) + 1)))
  rw [mul_inv, mul_inv, mul_inv, hinv_rpow]
  field_simp [hd1_ne, hv_ne, hr_pow_ne]

/-- **Ajjanagadde Circular-Cone Concavity Conjecture (exact `D4LiuSpec` signature #4):**
For every dimension `d ≥ 2`, `Ω ↦ g_d(Ω)^(-d / 2)` is concave on `(0, A_d / 2)`. -/
theorem ajjanagadde_circular_cone_concavity_proof (d : ℕ) (hd : 2 ≤ d) :
    ConcaveOn ℝ (Set.Ioo (0 : ℝ) (unitSphereArea d / 2))
      (fun Ω => (gCone d Ω) ^ (-(d : ℝ) / 2)) := by
  let D := Set.Ioo (0 : ℝ) (unitSphereArea d / 2)
  have hD_conv : Convex ℝ D := convex_Ioo 0 (unitSphereArea d / 2)
  have hdiff : DifferentiableOn ℝ (fun Ω => (gCone d Ω) ^ (-(d : ℝ) / 2)) (interior D) := by
    rw [interior_Ioo]
    intro Ω hΩ
    exact (gCone_rpow_hasDerivAt hd hΩ).differentiableAt.differentiableWithinAt
  have hcont : ContinuousOn (fun Ω => (gCone d Ω) ^ (-(d : ℝ) / 2)) D := fun Ω hΩ =>
    (gCone_rpow_hasDerivAt hd hΩ).continuousAt.continuousWithinAt
  have hanti : AntitoneOn (deriv (fun Ω => (gCone d Ω) ^ (-(d : ℝ) / 2))) (interior D) := by
    rw [interior_Ioo]
    intro Ω₁ hΩ₁ Ω₂ hΩ₂ hle
    rw [(gCone_rpow_hasDerivAt hd hΩ₁).deriv, (gCone_rpow_hasDerivAt hd hΩ₂).deriv]
    have hc_nonneg : 0 ≤ ((d : ℝ) + 2) ^ ((d : ℝ) / 2) / (d : ℝ) := by positivity
    refine mul_le_mul_of_nonneg_left ?_ hc_nonneg
    have hr1_pos : 0 < coneRadiusOfSolidAngle d Ω₁ := (coneRadiusOfSolidAngle_spec hd hΩ₁).1
    have hr_le : coneRadiusOfSolidAngle d Ω₁ ≤ coneRadiusOfSolidAngle d Ω₂ :=
      (coneRadiusOfSolidAngle_strictMonoOn hd).monotoneOn hΩ₁ hΩ₂ hle
    have hsq_le : coneRadiusOfSolidAngle d Ω₁ ^ 2 ≤ coneRadiusOfSolidAngle d Ω₂ ^ 2 := by
      nlinarith
    exact (ajjFactor_strictAntiOn_Ici hd).antitoneOn
      (mem_Ici.mpr (sq_nonneg _)) (mem_Ici.mpr (sq_nonneg _)) hsq_le
  exact hanti.concaveOn_of_deriv hD_conv hcont hdiff

/-! ### 4. Strict Sphere Gap & Monotonicity in Facet Count `m` -/

lemma coneRadiusOfSolidAngle_tendsto_zero {d : ℕ} (hd : 2 ≤ d) :
    Tendsto (coneRadiusOfSolidAngle d) (𝓝[>] 0) (𝓝 0) := by
  rw [Metric.tendsto_nhdsWithin_nhds]
  intro ε hε
  let δ : ℝ := coneSolidAngle d (ε / 2)
  have hδ_pos : 0 < δ := by
    rw [← coneSolidAngle_zero d]
    exact coneSolidAngle_strictMonoOn_Ici hd (mem_Ici.mpr le_rfl) (mem_Ici.mpr (half_pos hε).le) (half_pos hε)
  have hδ_lt : δ < unitSphereArea d / 2 := by
    have htend := coneSolidAngle_tendsto_half_area hd
    have hle : coneSolidAngle d (ε / 2 + 1) ≤ unitSphereArea d / 2 :=
      ge_of_tendsto htend ((eventually_gt_atTop (ε / 2 + 1)).mono fun x hx =>
        (coneSolidAngle_strictMonoOn_Ici hd (mem_Ici.mpr (by linarith))
          (mem_Ici.mpr (by linarith)) hx).le)
    have hlt : δ < coneSolidAngle d (ε / 2 + 1) :=
      coneSolidAngle_strictMonoOn_Ici hd (mem_Ici.mpr (half_pos hε).le)
        (mem_Ici.mpr (by linarith)) (by linarith)
    linarith
  refine ⟨δ, hδ_pos, fun Ω hΩ_pos hdist => ?_⟩
  rw [Real.dist_eq, sub_zero, abs_of_pos hΩ_pos] at hdist
  have hΩ_mem : Ω ∈ Ioo 0 (unitSphereArea d / 2) := ⟨hΩ_pos, lt_trans hdist hδ_lt⟩
  have hδ_mem : δ ∈ Ioo 0 (unitSphereArea d / 2) := ⟨hδ_pos, hδ_lt⟩
  have hr_pos : 0 < coneRadiusOfSolidAngle d Ω := (coneRadiusOfSolidAngle_spec hd hΩ_mem).1
  have hr_lt : coneRadiusOfSolidAngle d Ω < ε / 2 := by
    rw [← coneRadiusOfSolidAngle_eq_of_eq hd (half_pos hε) rfl]
    exact coneRadiusOfSolidAngle_strictMonoOn hd hΩ_mem hδ_mem hdist
  rw [Real.dist_eq, sub_zero, abs_of_pos hr_pos]
  linarith

/-- Extended `ψ_d` equal to `0` at `Ω = 0` and `(gCone d Ω)^(-d/2)` for `Ω > 0`. -/
noncomputable def psiExt (d : ℕ) (Ω : ℝ) : ℝ :=
  if Ω ≤ 0 then 0 else (gCone d Ω) ^ (-(d : ℝ) / 2)

lemma psiExt_continuousOn_Ico {d : ℕ} (hd : 2 ≤ d) :
    ContinuousOn (psiExt d) (Ico 0 (unitSphereArea d / 2)) := by
  intro Ω hΩ
  rcases eq_or_lt_of_le hΩ.1 with rfl | hpos
  · -- Continuity from the right at `0`: `ψ_d(Ω) → 0` as `Ω → 0⁺`.
    rw [ContinuousWithinAt, show psiExt d 0 = 0 by simp [psiExt]]
    have htend_Ioi : Tendsto (psiExt d) (𝓝[>] 0) (𝓝 0) := by
      have hψr_cont : ContinuousAt
          (fun t : ℝ =>
            (((d : ℝ) + 2) ^ ((d : ℝ) / 2) * unitBallVol (d - 1) / (d : ℝ)) *
              (t ^ (d - 1) * (1 + ((d : ℝ) - 1) / ((d : ℝ) + 1) * t ^ 2) ^ (-(d : ℝ) / 2))) 0 := by
        have h1 : ContinuousAt (fun t : ℝ => t ^ (d - 1)) 0 := (continuous_pow (d - 1)).continuousAt
        have hbase : ContinuousAt (fun t : ℝ => 1 + ((d : ℝ) - 1) / ((d : ℝ) + 1) * t ^ 2) 0 := by
          fun_prop
        have h2 : ContinuousAt
            (fun t : ℝ => (1 + ((d : ℝ) - 1) / ((d : ℝ) + 1) * t ^ 2) ^ (-(d : ℝ) / 2)) 0 :=
          hbase.rpow_const (Or.inl (by norm_num))
        exact (h1.mul h2).const_mul _
      have hval0 :
          (((d : ℝ) + 2) ^ ((d : ℝ) / 2) * unitBallVol (d - 1) / (d : ℝ)) *
            ((0 : ℝ) ^ (d - 1) * (1 + ((d : ℝ) - 1) / ((d : ℝ) + 1) * (0 : ℝ) ^ 2) ^ (-(d : ℝ) / 2)) = 0 := by
        have hne : d - 1 ≠ 0 := by omega
        simp [zero_pow hne]
      have hψr_tend : Tendsto (fun t : ℝ =>
          (((d : ℝ) + 2) ^ ((d : ℝ) / 2) * unitBallVol (d - 1) / (d : ℝ)) *
            (t ^ (d - 1) * (1 + ((d : ℝ) - 1) / ((d : ℝ) + 1) * t ^ 2) ^ (-(d : ℝ) / 2)))
          (𝓝 0) (𝓝 0) := by
        have ht := hψr_cont.tendsto
        rw [hval0] at ht
        exact ht
      have hcomp := hψr_tend.comp (coneRadiusOfSolidAngle_tendsto_zero hd)
      refine hcomp.congr' ?_
      have hApos : 0 < unitSphereArea d / 2 := half_pos (unitSphereArea_pos (by omega))
      filter_upwards [Ioo_mem_nhdsGT hApos] with t ht
      have ht_not_le : ¬ t ≤ 0 := not_le.mpr ht.1
      simp only [Function.comp_apply, psiExt, if_neg ht_not_le, gCone]
      exact (coneNSMByRadius_rpow_eq hd (coneRadiusOfSolidAngle_spec hd ht).1).symm
    rw [Metric.tendsto_nhdsWithin_nhds] at htend_Ioi ⊢
    intro ε hε
    obtain ⟨δ, hδ, hball⟩ := htend_Ioi ε hε
    refine ⟨δ, hδ, fun t ht hdist => ?_⟩
    rcases eq_or_lt_of_le ht.1 with rfl | ht_pos
    · simpa [psiExt] using hε
    · exact hball ht_pos hdist
  · have hmem : Ω ∈ Ioo 0 (unitSphereArea d / 2) := ⟨hpos, hΩ.2⟩
    have hev : psiExt d =ᶠ[𝓝 Ω] (fun t => (gCone d t) ^ (-(d : ℝ) / 2)) := by
      filter_upwards [isOpen_Ioo.mem_nhds hmem] with t ht
      simp [psiExt, not_le.mpr ht.1]
    exact ((gCone_rpow_hasDerivAt hd hmem).continuousAt.congr hev.symm).continuousWithinAt

lemma psi_lt_deriv_zero_mul {d : ℕ} (hd : 2 ≤ d) {Ω : ℝ}
    (hΩ : Ω ∈ Ioo 0 (unitSphereArea d / 2)) :
    (gCone d Ω) ^ (-(d : ℝ) / 2) < (((d : ℝ) + 2) ^ ((d : ℝ) / 2) / (d : ℝ)) * Ω := by
  have hsub : Icc 0 Ω ⊆ Ico 0 (unitSphereArea d / 2) := fun x hx => ⟨hx.1, lt_of_le_of_lt hx.2 hΩ.2⟩
  have hcont : ContinuousOn (psiExt d) (Icc 0 Ω) := (psiExt_continuousOn_Ico hd).mono hsub
  have hdiff : ∀ x ∈ Ioo 0 Ω, HasDerivAt (psiExt d)
      ((((d : ℝ) + 2) ^ ((d : ℝ) / 2) / (d : ℝ)) *
        ajjFactor d (coneRadiusOfSolidAngle d x ^ 2)) x := by
    intro x hx
    have hx_mem : x ∈ Ioo 0 (unitSphereArea d / 2) := ⟨hx.1, lt_trans hx.2 hΩ.2⟩
    have hev : psiExt d =ᶠ[𝓝 x] (fun t => (gCone d t) ^ (-(d : ℝ) / 2)) := by
      filter_upwards [isOpen_Ioo.mem_nhds hx_mem] with t ht
      simp [psiExt, not_le.mpr ht.1]
    exact (gCone_rpow_hasDerivAt hd hx_mem).congr_of_eventuallyEq hev
  obtain ⟨c, hc_Ioo, hc_eq⟩ := exists_hasDerivAt_eq_slope (psiExt d) _ hΩ.1 hcont hdiff
  have hψ0 : psiExt d 0 = 0 := by simp [psiExt]
  have hψΩ : psiExt d Ω = (gCone d Ω) ^ (-(d : ℝ) / 2) := by simp [psiExt, not_le.mpr hΩ.1]
  rw [hψ0, hψΩ, sub_zero, sub_zero] at hc_eq
  have hc_mem : c ∈ Ioo 0 (unitSphereArea d / 2) := ⟨hc_Ioo.1, lt_trans hc_Ioo.2 hΩ.2⟩
  have hrc_pos : 0 < coneRadiusOfSolidAngle d c := (coneRadiusOfSolidAngle_spec hd hc_mem).1
  have hF_lt : ajjFactor d (coneRadiusOfSolidAngle d c ^ 2) < 1 := by
    rw [← ajjFactor_zero d]
    exact ajjFactor_strictAntiOn_Ici hd (mem_Ici.mpr le_rfl)
      (mem_Ici.mpr (sq_nonneg _)) (sq_pos_of_pos hrc_pos)
  have hc_pos : 0 < ((d : ℝ) + 2) ^ ((d : ℝ) / 2) / (d : ℝ) := by positivity
  have hslope_lt : (gCone d Ω) ^ (-(d : ℝ) / 2) / Ω < ((d : ℝ) + 2) ^ ((d : ℝ) / 2) / (d : ℝ) := by
    rw [← hc_eq]
    calc (((d : ℝ) + 2) ^ ((d : ℝ) / 2) / (d : ℝ)) *
          ajjFactor d (coneRadiusOfSolidAngle d c ^ 2)
        < (((d : ℝ) + 2) ^ ((d : ℝ) / 2) / (d : ℝ)) * 1 :=
          mul_lt_mul_of_pos_left hF_lt hc_pos
      _ = ((d : ℝ) + 2) ^ ((d : ℝ) / 2) / (d : ℝ) := mul_one _
  exact (div_lt_iff₀ hΩ.1).mp hslope_lt

lemma gCone_pos {d : ℕ} (hd : 2 ≤ d) {Ω : ℝ}
    (hΩ : Ω ∈ Ioo 0 (unitSphereArea d / 2)) :
    0 < gCone d Ω := by
  unfold gCone coneNSMByRadius coneVol
  have hr_pos := (coneRadiusOfSolidAngle_spec hd hΩ).1
  have hd2 : (2 : ℝ) ≤ (d : ℝ) := by exact_mod_cast hd
  have hv_pos := unitBallVol_pos (d - 1)
  have hvol_pos : 0 < unitBallVol (d - 1) * coneRadiusOfSolidAngle d Ω ^ (d - 1) / (d : ℝ) := by
    positivity
  have hnum_pos : 0 < 1 + ((d : ℝ) - 1) / ((d : ℝ) + 1) * coneRadiusOfSolidAngle d Ω ^ 2 := by
    have : 0 < ((d : ℝ) - 1) / ((d : ℝ) + 1) := div_pos (by linarith) (by linarith)
    positivity
  have hden_pos : 0 < ((d : ℝ) + 2) *
      (unitBallVol (d - 1) * coneRadiusOfSolidAngle d Ω ^ (d - 1) / (d : ℝ)) ^ ((2 : ℝ) / (d : ℝ)) := by
    have := Real.rpow_pos_of_pos hvol_pos ((2 : ℝ) / (d : ℝ))
    positivity
  exact div_pos hnum_pos hden_pos

lemma liuFacetBound_rpow_eq {d m : ℕ} (hd : 2 ≤ d) (hm : 3 ≤ m) :
    (liuFacetBound d m) ^ (-(d : ℝ) / 2) =
      (m : ℝ) * (gCone d (unitSphereArea d / (m : ℝ))) ^ (-(d : ℝ) / 2) := by
  have hd_pos : (0 : ℝ) < (d : ℝ) := by exact_mod_cast (by omega : 0 < d)
  have hm_pos : (0 : ℝ) < (m : ℝ) := by exact_mod_cast (by omega : 0 < m)
  have hA_pos : 0 < unitSphereArea d := unitSphereArea_pos (by omega)
  have hΩ_mem : unitSphereArea d / (m : ℝ) ∈ Ioo 0 (unitSphereArea d / 2) := by
    refine ⟨div_pos hA_pos hm_pos, ?_⟩
    have hm2 : (2 : ℝ) < (m : ℝ) := by exact_mod_cast (by omega : 2 < m)
    exact div_lt_div_of_pos_left hA_pos (by norm_num) hm2
  have hg_pos : 0 < gCone d (unitSphereArea d / (m : ℝ)) := gCone_pos hd hΩ_mem
  unfold liuFacetBound
  rw [Real.mul_rpow (Real.rpow_nonneg hm_pos.le _) hg_pos.le, ← Real.rpow_mul hm_pos.le]
  have hexp : -(2 : ℝ) / (d : ℝ) * (-(d : ℝ) / 2) = 1 := by field_simp [hd_pos.ne']
  rw [hexp, Real.rpow_one]

/-- Strict improvement of Tianle Liu's facet bound over the Euclidean sphere bound `G(B_d)`
for every `d ≥ 2` and every finite facet count `m ≥ 3`. -/
theorem G_sphere_lt_liuFacetBound {d m : ℕ} (hd : 2 ≤ d) (hm : 3 ≤ m) :
    G_sphere d < liuFacetBound d m := by
  have hd_pos : (0 : ℝ) < (d : ℝ) := by exact_mod_cast (by omega : 0 < d)
  have hm_pos : (0 : ℝ) < (m : ℝ) := by exact_mod_cast (by omega : 0 < m)
  have hA_pos : 0 < unitSphereArea d := unitSphereArea_pos (by omega)
  have hΩ_mem : unitSphereArea d / (m : ℝ) ∈ Ioo 0 (unitSphereArea d / 2) := by
    refine ⟨div_pos hA_pos hm_pos, ?_⟩
    have hm2 : (2 : ℝ) < (m : ℝ) := by exact_mod_cast (by omega : 2 < m)
    exact div_lt_div_of_pos_left hA_pos (by norm_num) hm2
  have hGs_pos : 0 < G_sphere d := by
    unfold G_sphere
    have := Real.rpow_pos_of_pos (unitBallVol_pos d) ((2 : ℝ) / (d : ℝ))
    positivity
  have hL_pos : 0 < liuFacetBound d m := by
    unfold liuFacetBound
    exact mul_pos (Real.rpow_pos_of_pos hm_pos _) (gCone_pos hd hΩ_mem)
  have hGs_rpow : (G_sphere d) ^ (-(d : ℝ) / 2) =
      (((d : ℝ) + 2) ^ ((d : ℝ) / 2) / (d : ℝ)) * unitSphereArea d := by
    unfold G_sphere unitSphereArea
    have hV_pos := unitBallVol_pos d
    have hden_pos : 0 < ((d : ℝ) + 2) * (unitBallVol d) ^ ((2 : ℝ) / (d : ℝ)) := by
      have := Real.rpow_pos_of_pos hV_pos ((2 : ℝ) / (d : ℝ))
      positivity
    rw [one_div, Real.inv_rpow hden_pos.le]
    have hexp : -(d : ℝ) / 2 = -((d : ℝ) / 2) := by ring
    rw [hexp, Real.rpow_neg hden_pos.le, inv_inv,
      Real.mul_rpow (by positivity) (Real.rpow_nonneg hV_pos.le _),
      ← Real.rpow_mul hV_pos.le]
    have hmul : (2 : ℝ) / (d : ℝ) * ((d : ℝ) / 2) = 1 := by field_simp [hd_pos.ne']
    rw [hmul, Real.rpow_one]
    field_simp [hd_pos.ne']
  have hlt_rpow : (liuFacetBound d m) ^ (-(d : ℝ) / 2) < (G_sphere d) ^ (-(d : ℝ) / 2) := by
    rw [liuFacetBound_rpow_eq hd hm, hGs_rpow]
    have hpsi := psi_lt_deriv_zero_mul hd hΩ_mem
    calc (m : ℝ) * (gCone d (unitSphereArea d / (m : ℝ))) ^ (-(d : ℝ) / 2)
        < (m : ℝ) * ((((d : ℝ) + 2) ^ ((d : ℝ) / 2) / (d : ℝ)) * (unitSphereArea d / (m : ℝ))) :=
          mul_lt_mul_of_pos_left hpsi hm_pos
      _ = (((d : ℝ) + 2) ^ ((d : ℝ) / 2) / (d : ℝ)) * unitSphereArea d := by
          field_simp [hm_pos.ne']
  -- Invert the strictly decreasing power `x ↦ x^(-d/2)` using `x ↦ x^(-2/d)`.
  have h1 : ((G_sphere d) ^ (-(d : ℝ) / 2)) ^ (-(2 : ℝ) / (d : ℝ)) = G_sphere d := by
    rw [← Real.rpow_mul hGs_pos.le]
    have : -(d : ℝ) / 2 * (-(2 : ℝ) / (d : ℝ)) = 1 := by field_simp [hd_pos.ne']
    rw [this, Real.rpow_one]
  have h2 : ((liuFacetBound d m) ^ (-(d : ℝ) / 2)) ^ (-(2 : ℝ) / (d : ℝ)) = liuFacetBound d m := by
    rw [← Real.rpow_mul hL_pos.le]
    have : -(d : ℝ) / 2 * (-(2 : ℝ) / (d : ℝ)) = 1 := by field_simp [hd_pos.ne']
    rw [this, Real.rpow_one]
  rw [← h1, ← h2]
  have hneg : -(2 : ℝ) / (d : ℝ) < 0 := div_neg_of_neg_of_pos (by norm_num) hd_pos
  exact Real.rpow_lt_rpow_of_neg (Real.rpow_pos_of_pos hL_pos _) hlt_rpow hneg

theorem G_sphere_lt_G_liu_univ (d : ℕ) (hd : 2 ≤ d) :
    G_sphere d < G_liu_univ d := by
  unfold G_liu_univ
  have hm : 3 ≤ 2 * (2 ^ d - 1) := by
    have h4 : 4 ≤ 2 ^ d := by
      calc 4 = 2 ^ 2 := by norm_num
        _ ≤ 2 ^ d := Nat.pow_le_pow_right (by norm_num) hd
    omega
  exact G_sphere_lt_liuFacetBound hd hm

/-- Concavity of `psiExt d` on `[0, A_d / 2)` (extending `ajjanagadde_circular_cone_concavity` to `0`). -/
lemma psiExt_concaveOn_Ico {d : ℕ} (hd : 2 ≤ d) :
    ConcaveOn ℝ (Ico 0 (unitSphereArea d / 2)) (psiExt d) := by
  have hD_conv : Convex ℝ (Ico 0 (unitSphereArea d / 2)) := convex_Ico 0 (unitSphereArea d / 2)
  have hcont := psiExt_continuousOn_Ico hd
  have hdiff : DifferentiableOn ℝ (psiExt d) (interior (Ico 0 (unitSphereArea d / 2))) := by
    rw [interior_Ico]
    intro Ω hΩ
    have hev : psiExt d =ᶠ[𝓝 Ω] (fun t => (gCone d t) ^ (-(d : ℝ) / 2)) := by
      filter_upwards [isOpen_Ioo.mem_nhds hΩ] with t ht
      simp [psiExt, not_le.mpr ht.1]
    exact ((gCone_rpow_hasDerivAt hd hΩ).congr_of_eventuallyEq hev).differentiableAt.differentiableWithinAt
  have hanti : AntitoneOn (deriv (psiExt d)) (interior (Ico 0 (unitSphereArea d / 2))) := by
    rw [interior_Ico]
    intro Ω₁ hΩ₁ Ω₂ hΩ₂ hle
    have h1 : deriv (psiExt d) Ω₁ =
        (((d : ℝ) + 2) ^ ((d : ℝ) / 2) / (d : ℝ)) *
          ajjFactor d (coneRadiusOfSolidAngle d Ω₁ ^ 2) := by
      have hev : psiExt d =ᶠ[𝓝 Ω₁] (fun t => (gCone d t) ^ (-(d : ℝ) / 2)) := by
        filter_upwards [isOpen_Ioo.mem_nhds hΩ₁] with t ht
        simp [psiExt, not_le.mpr ht.1]
      exact ((gCone_rpow_hasDerivAt hd hΩ₁).congr_of_eventuallyEq hev).deriv
    have h2 : deriv (psiExt d) Ω₂ =
        (((d : ℝ) + 2) ^ ((d : ℝ) / 2) / (d : ℝ)) *
          ajjFactor d (coneRadiusOfSolidAngle d Ω₂ ^ 2) := by
      have hev : psiExt d =ᶠ[𝓝 Ω₂] (fun t => (gCone d t) ^ (-(d : ℝ) / 2)) := by
        filter_upwards [isOpen_Ioo.mem_nhds hΩ₂] with t ht
        simp [psiExt, not_le.mpr ht.1]
      exact ((gCone_rpow_hasDerivAt hd hΩ₂).congr_of_eventuallyEq hev).deriv
    rw [h1, h2]
    refine mul_le_mul_of_nonneg_left ?_ (by positivity)
    have hr1_pos := (coneRadiusOfSolidAngle_spec hd hΩ₁).1
    have hr_le := (coneRadiusOfSolidAngle_strictMonoOn hd).monotoneOn hΩ₁ hΩ₂ hle
    exact (ajjFactor_strictAntiOn_Ici hd).antitoneOn
      (mem_Ici.mpr (sq_nonneg _)) (mem_Ici.mpr (sq_nonneg _)) (by nlinarith)
  exact hanti.concaveOn_of_deriv hD_conv hcont hdiff

/-- Monotonicity of `liuFacetBound d m` in the facet count `m ≥ 3`. -/
theorem liuFacetBound_antitone {d m₁ m₂ : ℕ} (hd : 2 ≤ d) (hm₁ : 3 ≤ m₁) (hle : m₁ ≤ m₂) :
    liuFacetBound d m₂ ≤ liuFacetBound d m₁ := by
  have hd_pos : (0 : ℝ) < (d : ℝ) := by exact_mod_cast (by omega : 0 < d)
  have hm₁_pos : (0 : ℝ) < (m₁ : ℝ) := by exact_mod_cast (by omega : 0 < m₁)
  have hm₂_pos : (0 : ℝ) < (m₂ : ℝ) := by exact_mod_cast (by omega : 0 < m₂)
  have hm_leR : (m₁ : ℝ) ≤ (m₂ : ℝ) := by exact_mod_cast hle
  have hA_pos : 0 < unitSphereArea d := unitSphereArea_pos (by omega)
  have hΩ₁ : unitSphereArea d / (m₁ : ℝ) ∈ Ioo 0 (unitSphereArea d / 2) := by
    refine ⟨div_pos hA_pos hm₁_pos, ?_⟩
    have : (2 : ℝ) < (m₁ : ℝ) := by exact_mod_cast (by omega : 2 < m₁)
    exact div_lt_div_of_pos_left hA_pos (by norm_num) this
  have hΩ₂ : unitSphereArea d / (m₂ : ℝ) ∈ Ioo 0 (unitSphereArea d / 2) := by
    refine ⟨div_pos hA_pos hm₂_pos, ?_⟩
    have : (2 : ℝ) < (m₂ : ℝ) := by exact_mod_cast (by omega : 2 < m₂)
    exact div_lt_div_of_pos_left hA_pos (by norm_num) this
  let a : ℝ := (m₁ : ℝ) / (m₂ : ℝ)
  let b : ℝ := 1 - a
  have ha0 : 0 ≤ a := div_nonneg hm₁_pos.le hm₂_pos.le
  have hb0 : 0 ≤ b := sub_nonneg.mpr ((div_le_one hm₂_pos).mpr hm_leR)
  have hab : a + b = 1 := by ring
  have hconc := (psiExt_concaveOn_Ico hd).2
    (Ioo_subset_Ico_self hΩ₁)
    ⟨le_rfl, half_pos hA_pos⟩ ha0 hb0 hab
  have hcomb : a • (unitSphereArea d / (m₁ : ℝ)) + b • (0 : ℝ) = unitSphereArea d / (m₂ : ℝ) := by
    simp only [smul_eq_mul, mul_zero, add_zero, a]
    field_simp [hm₁_pos.ne', hm₂_pos.ne']
  rw [hcomb, show psiExt d 0 = 0 by simp [psiExt],
      show psiExt d (unitSphereArea d / (m₁ : ℝ)) =
        (gCone d (unitSphereArea d / (m₁ : ℝ))) ^ (-(d : ℝ) / 2) by
          simp [psiExt, not_le.mpr hΩ₁.1],
      show psiExt d (unitSphereArea d / (m₂ : ℝ)) =
        (gCone d (unitSphereArea d / (m₂ : ℝ))) ^ (-(d : ℝ) / 2) by
          simp [psiExt, not_le.mpr hΩ₂.1]] at hconc
  simp only [smul_eq_mul, mul_zero, add_zero, a] at hconc
  have hrpow_le : (liuFacetBound d m₁) ^ (-(d : ℝ) / 2) ≤ (liuFacetBound d m₂) ^ (-(d : ℝ) / 2) := by
    rw [liuFacetBound_rpow_eq hd hm₁, liuFacetBound_rpow_eq hd (le_trans hm₁ hle)]
    have hmul := mul_le_mul_of_nonneg_left hconc hm₂_pos.le
    calc (m₁ : ℝ) * (gCone d (unitSphereArea d / (m₁ : ℝ))) ^ (-(d : ℝ) / 2)
        = (m₂ : ℝ) * ((m₁ : ℝ) / (m₂ : ℝ) *
            (gCone d (unitSphereArea d / (m₁ : ℝ))) ^ (-(d : ℝ) / 2)) := by
          field_simp [hm₂_pos.ne']
      _ ≤ (m₂ : ℝ) * (gCone d (unitSphereArea d / (m₂ : ℝ))) ^ (-(d : ℝ) / 2) := hmul
  have hL1_pos : 0 < liuFacetBound d m₁ := by
    unfold liuFacetBound
    exact mul_pos (Real.rpow_pos_of_pos hm₁_pos _) (gCone_pos hd hΩ₁)
  have hL2_pos : 0 < liuFacetBound d m₂ := by
    unfold liuFacetBound
    exact mul_pos (Real.rpow_pos_of_pos hm₂_pos _) (gCone_pos hd hΩ₂)
  have h1 : ((liuFacetBound d m₁) ^ (-(d : ℝ) / 2)) ^ (-(2 : ℝ) / (d : ℝ)) = liuFacetBound d m₁ := by
    rw [← Real.rpow_mul hL1_pos.le]
    have : -(d : ℝ) / 2 * (-(2 : ℝ) / (d : ℝ)) = 1 := by field_simp [hd_pos.ne']
    rw [this, Real.rpow_one]
  have h2 : ((liuFacetBound d m₂) ^ (-(d : ℝ) / 2)) ^ (-(2 : ℝ) / (d : ℝ)) = liuFacetBound d m₂ := by
    rw [← Real.rpow_mul hL2_pos.le]
    have : -(d : ℝ) / 2 * (-(2 : ℝ) / (d : ℝ)) = 1 := by field_simp [hd_pos.ne']
    rw [this, Real.rpow_one]
  rw [← h1, ← h2]
  have hneg : -(2 : ℝ) / (d : ℝ) ≤ 0 := (div_neg_of_neg_of_pos (by norm_num) hd_pos).le
  exact Real.rpow_le_rpow_of_nonpos (Real.rpow_pos_of_pos hL1_pos _) hrpow_le hneg
