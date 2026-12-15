import ServingControlAnalyticDefs

/-!
# ServingControlAnalyticProofs — Complete Mathlib Analytic Leaf Proofs for Wave-3 Core-3

Zero `sorry`, zero `admit`, zero `native_decide`, zero custom axioms.
Every public theorem signature matches `ServingControlAnalyticSpec.lean` verbatim.
-/

open ServingControlAnalytic
open scoped BigOperators

/-! ### 1. `U5.2(1)` — Split-Sample Crossover `M_crit^FST` -/

theorem u5_2_fst_split_crossover_iff (α ρ M S : ℝ)
    (hα0 : 0 < α) (hα1 : α < 1) (hρ0 : 0 < ρ) (hρ1 : ρ < 1) (hM : 0 < M)
    (hbnd : fstExponent ρ S α = 0) :
    (gridExponent S M α < fstExponent ρ S α ↔ mCritFst α ρ < M) ∧
    (gridExponent S M α = fstExponent ρ S α ↔ mCritFst α ρ = M) ∧
    (fstExponent ρ S α < gridExponent S M α ↔ M < mCritFst α ρ) := by
  let _ := hα1
  let _ := hρ0
  have h1ρ : 0 < 1 - ρ := by linarith
  have h1ρ_ne : (1 - ρ) ≠ 0 := ne_of_gt h1ρ
  have hS : S = -Real.log α / (1 - ρ) := by
    unfold fstExponent at hbnd
    rw [one_div, Real.log_inv] at hbnd
    have hmul : (1 - ρ) * S = -Real.log α := by linarith
    field_simp [h1ρ_ne]
    linarith
  have hgrid : gridExponent S M α = Real.log (mCritFst α ρ) - Real.log M := by
    unfold gridExponent mCritFst
    rw [hS, Real.log_div (ne_of_gt hM) (ne_of_gt hα0), Real.log_rpow hα0]
    field_simp [h1ρ_ne]
    ring
  have hmc_pos : 0 < mCritFst α ρ := Real.rpow_pos_of_pos hα0 _
  rw [hbnd, hgrid]
  refine ⟨?_, ?_, ?_⟩
  · constructor
    · intro h
      have hlog : Real.log (mCritFst α ρ) < Real.log M := by linarith
      exact (Real.log_lt_log_iff hmc_pos hM).mp hlog
    · intro h
      have hlog : Real.log (mCritFst α ρ) < Real.log M := (Real.log_lt_log_iff hmc_pos hM).mpr h
      linarith
  · constructor
    · intro h
      have hlog : Real.log (mCritFst α ρ) = Real.log M := by linarith
      exact Real.log_injOn_pos (Set.mem_Ioi.mpr hmc_pos) (Set.mem_Ioi.mpr hM) hlog
    · intro h
      rw [h]; ring
  · constructor
    · intro h
      have hlog : Real.log M < Real.log (mCritFst α ρ) := by linarith
      exact (Real.log_lt_log_iff hM hmc_pos).mp hlog
    · intro h
      have hlog : Real.log M < Real.log (mCritFst α ρ) := (Real.log_lt_log_iff hM hmc_pos).mpr h
      linarith

theorem u5_2_fst_crossover_numeric_and_cyclic :
    ((mCritFst (1 / 20) (1 / 4)) ^ 3 = 20 ∧
     (271 / 100 : ℝ) < mCritFst (1 / 20) (1 / 4) ∧
     mCritFst (1 / 20) (1 / 4) < (272 / 100 : ℝ)) ∧
    (∀ α ρ L : ℝ, 0 < α → α < 1 → 0 < ρ → ρ < 1 → 1 < L →
      mCritFst α ρ < mCritCyclic α ρ L) := by
  have hcube : (mCritFst (1 / 20) (1 / 4)) ^ 3 = 20 := by
    unfold mCritFst
    rw [← Real.rpow_natCast, ← Real.rpow_mul (by norm_num : (0 : ℝ) ≤ 1 / 20)]
    have hexp : -(1 / 4 : ℝ) / (1 - 1 / 4) * (3 : ℕ) = -1 := by norm_num
    rw [hexp, Real.rpow_neg_one]
    norm_num
  have hpos : 0 < mCritFst (1 / 20) (1 / 4) := Real.rpow_pos_of_pos (by norm_num) _
  have hlo : (271 / 100 : ℝ) < mCritFst (1 / 20) (1 / 4) := by
    by_contra hle
    push Not at hle
    have hpow : (mCritFst (1 / 20) (1 / 4)) ^ 3 ≤ (271 / 100 : ℝ) ^ 3 :=
      pow_le_pow_left₀ (le_of_lt hpos) hle 3
    rw [hcube] at hpow
    norm_num at hpow
  have hhi : mCritFst (1 / 20) (1 / 4) < (272 / 100 : ℝ) := by
    by_contra hge
    push Not at hge
    have hpow : (272 / 100 : ℝ) ^ 3 ≤ (mCritFst (1 / 20) (1 / 4)) ^ 3 :=
      pow_le_pow_left₀ (by norm_num) hge 3
    rw [hcube] at hpow
    norm_num at hpow
  refine ⟨⟨hcube, hlo, hhi⟩, ?_⟩
  intro α ρ L hα0 _ _ hρ1 hL
  unfold mCritCyclic
  have hexp : 0 < 1 / (1 - ρ) := div_pos zero_lt_one (by linarith)
  have hLpow : 1 < L ^ (1 / (1 - ρ)) := Real.one_lt_rpow hL hexp
  have hmc : 0 < mCritFst α ρ := Real.rpow_pos_of_pos hα0 _
  nlinarith

/-! ### 2. `U7.2(1)` — Green's Exact Discrete Zipfian Kleinrock-Power Bifurcation (`I2`) -/

private theorem hasDerivAt_psi (x : ℝ) :
    HasDerivAt psi ((1 - 2 * x) * Real.exp (-x)) x := by
  unfold psi
  have h1 : HasDerivAt (fun t : ℝ => 1 + 2 * t) 2 x := by
    have := ((hasDerivAt_id x).const_mul (2 : ℝ)).const_add (1 : ℝ)
    simpa using this
  have h2 : HasDerivAt (fun t : ℝ => Real.exp (-t)) (-Real.exp (-x)) x := by
    have := (hasDerivAt_id x).neg.exp
    simpa using this
  have h3 := (h1.mul h2).sub_const (1 : ℝ)
  convert h3 using 1
  ring

private theorem psi_half_eq : psi (1 / 2) = rCritUniform := by
  unfold psi rCritUniform
  have hsqrt : Real.sqrt (Real.exp 1) = Real.exp (1 / 2) := by
    rw [Real.sqrt_eq_iff_mul_self_eq (le_of_lt (Real.exp_pos 1)) (le_of_lt (Real.exp_pos (1 / 2)))]
    rw [← Real.exp_add]
    norm_num
  rw [hsqrt, Real.exp_neg, ← div_eq_mul_inv]
  norm_num

private theorem psi_lt_of_ne_half {x : ℝ} (hx : x ≠ 1 / 2) : psi x < rCritUniform := by
  rw [← psi_half_eq]
  unfold psi
  have ht : x - 1 / 2 ≠ 0 := sub_ne_zero.mpr hx
  have hexp : (x - 1 / 2) + 1 < Real.exp (x - 1 / 2) := Real.add_one_lt_exp ht
  have hmul : (1 + 2 * x) * Real.exp (-x) < (2 * Real.exp (x - 1 / 2)) * Real.exp (-x) := by
    apply mul_lt_mul_of_pos_right (by linarith) (Real.exp_pos (-x))
  have hcombine : 2 * Real.exp (x - 1 / 2) * Real.exp (-x) = (1 + 2 * (1 / 2)) * Real.exp (-(1 / 2)) := by
    rw [mul_assoc, ← Real.exp_add]
    have he : x - 1 / 2 + -x = -(1 / 2) := by ring
    rw [he]; ring
  linarith

private theorem psi_le_rCritUniform (x : ℝ) : psi x ≤ rCritUniform := by
  by_cases hx : x = 1 / 2
  · rw [hx, psi_half_eq]
  · exact le_of_lt (psi_lt_of_ne_half hx)

theorem u7_2_psi_deriv_and_unique_max :
    (∀ x : ℝ, HasDerivAt psi ((1 - 2 * x) * Real.exp (-x)) x) ∧
    psi (1 / 2) = rCritUniform ∧
    (∀ x : ℝ, x ≠ 1 / 2 → psi x < rCritUniform) ∧
    StrictMonoOn psi (Set.Iic (1 / 2 : ℝ)) ∧
    StrictAntiOn psi (Set.Ici (1 / 2 : ℝ)) := by
  have hcont : Continuous psi := continuous_iff_continuousAt.mpr (fun x => (hasDerivAt_psi x).continuousAt)
  refine ⟨hasDerivAt_psi, psi_half_eq, fun _ hx => psi_lt_of_ne_half hx, ?_, ?_⟩
  · apply strictMonoOn_of_deriv_pos (convex_Iic (1 / 2 : ℝ)) hcont.continuousOn
    intro x hx
    rw [interior_Iic] at hx
    rw [(hasDerivAt_psi x).deriv]
    exact mul_pos (by linarith [Set.mem_Iio.mp hx]) (Real.exp_pos (-x))
  · apply strictAntiOn_of_deriv_neg (convex_Ici (1 / 2 : ℝ)) hcont.continuousOn
    intro x hx
    rw [interior_Ici] at hx
    rw [(hasDerivAt_psi x).deriv]
    exact mul_neg_of_neg_of_pos (by linarith [Set.mem_Ioi.mp hx]) (Real.exp_pos (-x))

private theorem zipfLam_pos {p_e : ℝ} (hp0 : 0 < p_e) (hp1 : p_e < 1) : 0 < zipfLam p_e := by
  unfold zipfLam
  have hlog : Real.log (1 - p_e) < 0 := Real.log_neg (by linarith) (by linarith)
  linarith

private theorem activeFrac_nonneg {E : ℕ} (p : Fin E → ℝ)
    (hp0 : ∀ e, 0 < p e) (hp1 : ∀ e, p e < 1) {B : ℝ} (hB : 0 ≤ B) :
    0 ≤ activeFrac p B := by
  unfold activeFrac
  apply mul_nonneg (inv_nonneg.mpr (Nat.cast_nonneg E))
  apply Finset.sum_nonneg
  intro e _
  have hlam := zipfLam_pos (hp0 e) (hp1 e)
  have hle : Real.exp (-B * zipfLam (p e)) ≤ 1 := by
    rw [Real.exp_le_one_iff]
    nlinarith
  linarith

private theorem hasDerivAt_activeFrac {E : ℕ} (p : Fin E → ℝ) (B : ℝ) :
    HasDerivAt (activeFrac p)
      (((E : ℝ)⁻¹) * ∑ e : Fin E, zipfLam (p e) * Real.exp (-B * zipfLam (p e))) B := by
  unfold activeFrac
  have hterm : ∀ e ∈ (Finset.univ : Finset (Fin E)),
      HasDerivAt (fun b : ℝ => 1 - Real.exp (-b * zipfLam (p e)))
        (zipfLam (p e) * Real.exp (-B * zipfLam (p e))) B := by
    intro e _
    have hlin : HasDerivAt (fun b : ℝ => -b * zipfLam (p e)) (-zipfLam (p e)) B := by
      have := ((hasDerivAt_id B).neg).mul_const (zipfLam (p e))
      simpa using this
    have hexp : HasDerivAt (fun b : ℝ => Real.exp (-b * zipfLam (p e)))
        (Real.exp (-B * zipfLam (p e)) * (-zipfLam (p e))) B := hlin.exp
    have hsub : HasDerivAt (fun b : ℝ => 1 - Real.exp (-b * zipfLam (p e)))
        (0 - Real.exp (-B * zipfLam (p e)) * (-zipfLam (p e))) B :=
      (hasDerivAt_const B (1 : ℝ)).sub hexp
    convert hsub using 1
    ring
  have hsum := HasDerivAt.fun_sum hterm
  exact hsum.const_mul ((E : ℝ)⁻¹)

theorem u7_2_zipf_kleinrock_deriv_and_stationarity {E : ℕ} (hE : 0 < E)
    (p : Fin E → ℝ) (hp0 : ∀ e, 0 < p e) (hp1 : ∀ e, p e < 1)
    (r : ℝ) (hr : 0 < r) (B : ℝ) (hB : 0 ≤ B) :
    0 < r + activeFrac p B ∧
    HasDerivAt (kleinrockPower p r)
      ((r - zipfPsiAvg p B) / (r + activeFrac p B) ^ 3) B ∧
    (((r - zipfPsiAvg p B) / (r + activeFrac p B) ^ 3 = 0) ↔ r = zipfPsiAvg p B) ∧
    ((0 < (r - zipfPsiAvg p B) / (r + activeFrac p B) ^ 3) ↔ zipfPsiAvg p B < r) := by
  let _ := hE
  have hg_nn : 0 ≤ activeFrac p B := activeFrac_nonneg p hp0 hp1 hB
  have hrg_pos : 0 < r + activeFrac p B := by linarith
  have hrg_ne : r + activeFrac p B ≠ 0 := ne_of_gt hrg_pos
  have hrg_sq_ne : (r + activeFrac p B) ^ 2 ≠ 0 := pow_ne_zero 2 hrg_ne
  have hrg_cube_pos : 0 < (r + activeFrac p B) ^ 3 := pow_pos hrg_pos 3
  let g' : ℝ := ((E : ℝ)⁻¹) * ∑ e : Fin E, zipfLam (p e) * Real.exp (-B * zipfLam (p e))
  have hg_deriv : HasDerivAt (activeFrac p) g' B := hasDerivAt_activeFrac p B
  have hden_deriv : HasDerivAt (fun b : ℝ => (r + activeFrac p b) ^ 2)
      (2 * (r + activeFrac p B) * g') B := by
    have hadd : HasDerivAt (fun b : ℝ => r + activeFrac p b) g' B := hg_deriv.const_add r
    have hpow := hadd.pow 2
    convert hpow using 1
    ring
  have hquot : HasDerivAt (kleinrockPower p r)
      ((1 * (r + activeFrac p B) ^ 2 - B * (2 * (r + activeFrac p B) * g')) /
        ((r + activeFrac p B) ^ 2) ^ 2) B := by
    unfold kleinrockPower
    exact (hasDerivAt_id B).div hden_deriv hrg_sq_ne
  have hnum_id : activeFrac p B - 2 * B * g' = -zipfPsiAvg p B := by
    unfold activeFrac zipfPsiAvg g' psi
    have hmul_sum : (2 : ℝ) * B * ((E : ℝ)⁻¹ * ∑ e : Fin E, zipfLam (p e) * Real.exp (-B * zipfLam (p e))) =
        (E : ℝ)⁻¹ * ∑ e : Fin E, (2 * B * zipfLam (p e) * Real.exp (-B * zipfLam (p e))) := by
      rw [← mul_assoc, mul_comm ((2 : ℝ) * B) ((E : ℝ)⁻¹), mul_assoc, Finset.mul_sum]
      congr 1
      apply Finset.sum_congr rfl
      intro e _
      ring
    rw [hmul_sum, ← mul_sub, ← Finset.sum_sub_distrib, ← mul_neg, ← Finset.sum_neg_distrib]
    congr 1
    apply Finset.sum_congr rfl
    intro e _
    have hexp_eq : -(B * zipfLam (p e)) = -B * zipfLam (p e) := by ring
    rw [hexp_eq]
    ring
  have hderiv : HasDerivAt (kleinrockPower p r)
      ((r - zipfPsiAvg p B) / (r + activeFrac p B) ^ 3) B := by
    convert hquot using 1
    have hsplit : r - zipfPsiAvg p B = r + (activeFrac p B - 2 * B * g') := by linarith
    rw [hsplit]
    field_simp [hrg_ne]
    ring
  refine ⟨hrg_pos, hderiv, ?_, ?_⟩
  · rw [div_eq_zero_iff]
    constructor
    · intro h
      rcases h with h0 | hden0
      · linarith
      · exact absurd hden0 (ne_of_gt hrg_cube_pos)
    · intro h; left; linarith
  · rw [div_pos_iff_of_pos_right hrg_cube_pos]
    constructor <;> intro h <;> linarith

private theorem exp_ge_taylor5 {u : ℝ} (hu : 0 ≤ u) :
    1 + u + u ^ 2 / 2 + u ^ 3 / 6 + u ^ 4 / 24 + u ^ 5 / 120 ≤ Real.exp u := by
  have h := Real.sum_le_exp_of_nonneg hu 6
  simp only [Finset.sum_range_succ, Finset.sum_range_zero, Nat.factorial] at h
  norm_num at h
  linarith

private theorem rCritUniform_pos : 0 < rCritUniform := by
  unfold rCritUniform
  have hsqrt_lt : Real.sqrt (Real.exp 1) < 2 := by
    rw [Real.sqrt_lt' (by norm_num)]
    have hexp_lt : Real.exp 1 < 4 := by
      have hb := Real.exp_bound (x := (1 : ℝ)) (by norm_num) (n := 4) (by norm_num)
      simp only [Finset.sum_range_succ, Finset.sum_range_zero, Nat.factorial] at hb
      norm_num at hb
      linarith [(abs_le.mp hb).2]
    linarith
  have hsqrt_pos : 0 < Real.sqrt (Real.exp 1) := Real.sqrt_pos.mpr (Real.exp_pos 1)
  have hdiv : 1 < 2 / Real.sqrt (Real.exp 1) := (one_lt_div hsqrt_pos).mpr hsqrt_lt
  linarith

private theorem psi_two_neg : psi 2 < 0 := by
  unfold psi
  have hexp : (1 : ℝ) + 2 + 2 ^ 2 / 2 + 2 ^ 3 / 6 + 2 ^ 4 / 24 + 2 ^ 5 / 120 ≤ Real.exp 2 :=
    exp_ge_taylor5 (by norm_num)
  have hexp_gt5 : (5 : ℝ) < Real.exp 2 := by norm_num at hexp; linarith
  rw [Real.exp_neg]
  have hpos : 0 < Real.exp 2 := Real.exp_pos 2
  have hlt : (1 + 2 * (2 : ℝ)) * (Real.exp 2)⁻¹ < 1 := by
    rw [← div_eq_mul_inv, div_lt_one hpos]
    linarith
  linarith

theorem u7_2_zipf_kleinrock_universal_envelope_and_strict_drop {E : ℕ} (hE : 0 < E)
    (p : Fin E → ℝ) (hp0 : ∀ e, 0 < p e) (hp1 : ∀ e, p e < 1) :
    (∀ B : ℝ, 0 ≤ B → zipfPsiAvg p B ≤ rCritUniform) ∧
    (∀ r : ℝ, rCritUniform < r → StrictMonoOn (kleinrockPower p r) (Set.Ici (0 : ℝ))) ∧
    ((∀ e₁ e₂ : Fin E, p e₁ = p e₂) → ∃ B : ℝ, 0 < B ∧ zipfPsiAvg p B = rCritUniform) ∧
    ((∃ e₁ e₂ : Fin E, p e₁ ≠ p e₂) →
      ∃ r_max : ℝ, r_max < rCritUniform ∧ ∀ B : ℝ, 0 ≤ B → zipfPsiAvg p B ≤ r_max) := by
  have hE_pos : (0 : ℝ) < (E : ℝ) := Nat.cast_pos.mpr hE
  have hE_ne : (E : ℝ) ≠ 0 := ne_of_gt hE_pos
  have henv : ∀ B : ℝ, 0 ≤ B → zipfPsiAvg p B ≤ rCritUniform := by
    intro B _
    unfold zipfPsiAvg
    have hsum : ∑ e : Fin E, psi (B * zipfLam (p e)) ≤ ∑ _e : Fin E, rCritUniform :=
      Finset.sum_le_sum (fun e _ => psi_le_rCritUniform _)
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at hsum
    have hmul := mul_le_mul_of_nonneg_left hsum (inv_nonneg.mpr (le_of_lt hE_pos))
    rwa [← mul_assoc, inv_mul_cancel₀ hE_ne, one_mul] at hmul
  refine ⟨henv, ?_, ?_, ?_⟩
  · intro r hr
    have hr_pos : 0 < r := lt_trans rCritUniform_pos hr
    have hcont : ContinuousOn (kleinrockPower p r) (Set.Ici (0 : ℝ)) := by
      intro B hB
      exact ((u7_2_zipf_kleinrock_deriv_and_stationarity hE p hp0 hp1 r hr_pos B
        (Set.mem_Ici.mp hB)).2.1).continuousAt.continuousWithinAt
    apply strictMonoOn_of_deriv_pos (convex_Ici (0 : ℝ)) hcont
    intro B hB
    rw [interior_Ici] at hB
    have hB0 : 0 ≤ B := le_of_lt (Set.mem_Ioi.mp hB)
    have hst := u7_2_zipf_kleinrock_deriv_and_stationarity hE p hp0 hp1 r hr_pos B hB0
    rw [hst.2.1.deriv]
    exact hst.2.2.2.mpr (lt_of_le_of_lt (henv B hB0) hr)
  · intro hunif
    let e₀ : Fin E := ⟨0, hE⟩
    have hlam0 : 0 < zipfLam (p e₀) := zipfLam_pos (hp0 e₀) (hp1 e₀)
    refine ⟨1 / (2 * zipfLam (p e₀)), div_pos zero_lt_one (by linarith), ?_⟩
    unfold zipfPsiAvg
    have hsum : ∑ e : Fin E, psi ((1 / (2 * zipfLam (p e₀))) * zipfLam (p e)) =
        ∑ _e : Fin E, rCritUniform := by
      apply Finset.sum_congr rfl
      intro e _
      rw [hunif e e₀]
      have harg : (1 / (2 * zipfLam (p e₀))) * zipfLam (p e₀) = 1 / 2 := by
        field_simp [ne_of_gt hlam0]
      rw [harg, psi_half_eq]
    rw [hsum]
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp [hE_ne]
  · intro ⟨e₁, e₂, hne⟩
    have hlam_ne : zipfLam (p e₁) ≠ zipfLam (p e₂) := by
      intro heq
      unfold zipfLam at heq
      have hlog : Real.log (1 - p e₁) = Real.log (1 - p e₂) := by linarith
      have h1 : 1 - p e₁ = 1 - p e₂ :=
        Real.log_injOn_pos (Set.mem_Ioi.mpr (by linarith [hp1 e₁]))
          (Set.mem_Ioi.mpr (by linarith [hp1 e₂])) hlog
      exact hne (by linarith)
    -- Compactness cutoff B_hi = 2 / min_e λ_e
    have huniv_ne : (Finset.univ : Finset (Fin E)).Nonempty := ⟨⟨0, hE⟩, Finset.mem_univ _⟩
    let S_lam := (Finset.univ : Finset (Fin E)).image (fun e => zipfLam (p e))
    have hS_ne : S_lam.Nonempty := huniv_ne.image _
    let lamMin := S_lam.min' hS_ne
    have hlamMin_mem : lamMin ∈ S_lam := Finset.min'_mem S_lam hS_ne
    have hlamMin_pos : 0 < lamMin := by
      obtain ⟨e, _, heq⟩ := Finset.mem_image.mp hlamMin_mem
      rw [← heq]; exact zipfLam_pos (hp0 e) (hp1 e)
    have hlamMin_le : ∀ e : Fin E, lamMin ≤ zipfLam (p e) := fun e =>
      Finset.min'_le S_lam _ (Finset.mem_image.mpr ⟨e, Finset.mem_univ e, rfl⟩)
    let B_hi : ℝ := 2 / lamMin
    have hBhi_pos : 0 < B_hi := div_pos (by norm_num) hlamMin_pos
    -- Tail bound: for B ≥ B_hi, zipfPsiAvg p B ≤ 0
    have htail : ∀ B : ℝ, B_hi ≤ B → zipfPsiAvg p B ≤ 0 := by
      intro B hB
      unfold zipfPsiAvg
      apply mul_nonpos_of_nonneg_of_nonpos (inv_nonneg.mpr (le_of_lt hE_pos))
      apply Finset.sum_nonpos
      intro e _
      have harg : (2 : ℝ) ≤ B * zipfLam (p e) := by
        have h1 : B_hi * lamMin = 2 := by
          unfold B_hi; field_simp [ne_of_gt hlamMin_pos]
        have h2 : B_hi * lamMin ≤ B * zipfLam (p e) :=
          mul_le_mul hB (hlamMin_le e) (le_of_lt hlamMin_pos) (le_trans (le_of_lt hBhi_pos) hB)
        linarith
      have hanti := (u7_2_psi_deriv_and_unique_max).2.2.2.2
      by_cases heq2 : B * zipfLam (p e) = 2
      · rw [heq2]; exact le_of_lt psi_two_neg
      · have hlt := hanti (Set.mem_Ici.mpr (by norm_num : (1 / 2 : ℝ) ≤ 2))
          (Set.mem_Ici.mpr (by linarith)) (lt_of_le_of_ne harg (Ne.symm heq2))
        exact le_of_lt (lt_trans hlt psi_two_neg)
    -- Compact maximum on [0, B_hi]
    have hcont_avg : Continuous (zipfPsiAvg p) := by
      rw [continuous_iff_continuousAt]
      intro B
      unfold zipfPsiAvg
      have hterm : ∀ e ∈ (Finset.univ : Finset (Fin E)),
          HasDerivAt (fun b : ℝ => psi (b * zipfLam (p e)))
            (((1 - 2 * (B * zipfLam (p e))) * Real.exp (-(B * zipfLam (p e)))) * zipfLam (p e)) B := by
        intro e _
        have hc := (hasDerivAt_psi (B * zipfLam (p e))).comp B ((hasDerivAt_id B).mul_const (zipfLam (p e)))
        simpa only [Function.comp_def, id_eq, one_mul] using hc
      exact ((HasDerivAt.fun_sum hterm).const_mul ((E : ℝ)⁻¹)).continuousAt
    obtain ⟨BStar, hBStar_mem, hBStar_max⟩ :=
      isCompact_Icc.exists_isMaxOn (Set.nonempty_Icc.mpr (le_of_lt hBhi_pos))
        hcont_avg.continuousOn
    -- Strict inequality at BStar: cannot have BStar * lam e₁ = 1/2 AND BStar * lam e₂ = 1/2
    have hstrict_at_BStar : zipfPsiAvg p BStar < rCritUniform := by
      have hex_ne : ∃ e : Fin E, BStar * zipfLam (p e) ≠ 1 / 2 := by
        by_cases h1 : BStar * zipfLam (p e₁) = 1 / 2
        · refine ⟨e₂, ?_⟩
          intro h2
          have hBne : BStar ≠ 0 := by
            intro h0; rw [h0, zero_mul] at h1; norm_num at h1
          exact hlam_ne (mul_left_cancel₀ hBne (h1.trans h2.symm))
        · exact ⟨e₁, h1⟩
      obtain ⟨eStar, heStar⟩ := hex_ne
      unfold zipfPsiAvg
      have hsum_lt : ∑ e : Fin E, psi (BStar * zipfLam (p e)) < ∑ _e : Fin E, rCritUniform := by
        apply Finset.sum_lt_sum (fun e _ => psi_le_rCritUniform _)
        exact ⟨eStar, Finset.mem_univ eStar, psi_lt_of_ne_half heStar⟩
      simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at hsum_lt
      have hmul := mul_lt_mul_of_pos_left hsum_lt (inv_pos.mpr hE_pos)
      rwa [← mul_assoc, inv_mul_cancel₀ hE_ne, one_mul] at hmul
    refine ⟨max (zipfPsiAvg p BStar) 0, max_lt hstrict_at_BStar rCritUniform_pos, ?_⟩
    intro B hB
    by_cases hle : B ≤ B_hi
    · exact le_trans (hBStar_max ⟨hB, hle⟩) (le_max_left _ _)
    · exact le_trans (htail B (le_of_not_ge hle)) (le_max_right _ _)

/-! ### 3. Concrete Two-Tier 6:1 Skewed 5-Expert Witness (`< 13/100` globally, `> 1148/10000` at `17/(100c)`) -/

private theorem psi_le_of_taylor5 {u : ℝ} (hu : 0 ≤ u) :
    psi u ≤ (1 + 2 * u) / (1 + u + u ^ 2 / 2 + u ^ 3 / 6 + u ^ 4 / 24 + u ^ 5 / 120) - 1 := by
  unfold psi
  have hpoly_pos : 0 < 1 + u + u ^ 2 / 2 + u ^ 3 / 6 + u ^ 4 / 24 + u ^ 5 / 120 := by positivity
  have hexp := exp_ge_taylor5 hu
  rw [Real.exp_neg, ← div_eq_mul_inv]
  have hdiv : (1 + 2 * u) / Real.exp u ≤
      (1 + 2 * u) / (1 + u + u ^ 2 / 2 + u ^ 3 / 6 + u ^ 4 / 24 + u ^ 5 / 120) :=
    div_le_div_of_nonneg_left (by linarith) hpoly_pos hexp
  linarith

private theorem hasDerivAt_psiDeriv (x : ℝ) :
    HasDerivAt (fun t : ℝ => (1 - 2 * t) * Real.exp (-t)) ((2 * x - 3) * Real.exp (-x)) x := by
  have h1 : HasDerivAt (fun t : ℝ => 1 - 2 * t) (-2) x := by
    have h := (hasDerivAt_const x (1 : ℝ)).fun_sub ((hasDerivAt_id x).const_mul (2 : ℝ))
    have hfun : (fun i : ℝ => 1 - 2 * id i) = (fun t : ℝ => 1 - 2 * t) := rfl
    rw [hfun] at h
    convert h using 1
    ring
  have h2 : HasDerivAt (fun t : ℝ => Real.exp (-t)) (-Real.exp (-x)) x := by
    have := (hasDerivAt_id x).neg.exp
    simpa using this
  have h3 := h1.mul h2
  convert h3 using 1
  ring

private theorem psi_concave_tangent {u v : ℝ}
    (hu0 : 0 ≤ u) (hu1 : u ≤ 3 / 2) (hv0 : 0 ≤ v) (hv1 : v ≤ 3 / 2) :
    psi u ≤ psi v + ((1 - 2 * v) * Real.exp (-v)) * (u - v) := by
  let dpsi : ℝ → ℝ := fun t => (1 - 2 * t) * Real.exp (-t)
  have hdpsi_cont : Continuous dpsi :=
    continuous_iff_continuousAt.mpr (fun t => (hasDerivAt_psiDeriv t).continuousAt)
  have hdpsi_anti : AntitoneOn dpsi (Set.Icc (0 : ℝ) (3 / 2)) := by
    apply antitoneOn_of_deriv_nonpos (convex_Icc (0 : ℝ) (3 / 2)) hdpsi_cont.continuousOn
    · exact fun x _ => (hasDerivAt_psiDeriv x).differentiableAt.differentiableWithinAt
    · intro x hx
      rw [interior_Icc] at hx
      rw [(hasDerivAt_psiDeriv x).deriv]
      exact mul_nonpos_of_nonpos_of_nonneg (by linarith [hx.2]) (le_of_lt (Real.exp_pos (-x)))
  let h : ℝ → ℝ := fun t => psi v + dpsi v * (t - v) - psi t
  have hh_deriv : ∀ t : ℝ, HasDerivAt h (dpsi v - dpsi t) t := by
    intro t
    have hlin : HasDerivAt (fun s : ℝ => psi v + dpsi v * (s - v)) (dpsi v) t := by
      have := (((hasDerivAt_id t).sub_const v).const_mul (dpsi v)).const_add (psi v)
      simpa using this
    exact hlin.sub (hasDerivAt_psi t)
  have hh_cont : Continuous h :=
    continuous_iff_continuousAt.mpr (fun t => (hh_deriv t).continuousAt)
  have hv_zero : h v = 0 := by unfold h; ring
  have hnn : 0 ≤ h u := by
    by_cases huv : v ≤ u
    · have hmono : MonotoneOn h (Set.Icc v (3 / 2)) := by
        apply monotoneOn_of_deriv_nonneg (convex_Icc v (3 / 2)) hh_cont.continuousOn
        · exact fun x _ => (hh_deriv x).differentiableAt.differentiableWithinAt
        · intro x hx
          rw [interior_Icc] at hx
          rw [(hh_deriv x).deriv]
          have hle := hdpsi_anti ⟨hv0, hv1⟩ ⟨by linarith [hx.1], le_of_lt hx.2⟩ (le_of_lt hx.1)
          linarith
      rw [← hv_zero]
      exact hmono ⟨le_refl v, hv1⟩ ⟨huv, hu1⟩ huv
    · have huv' : u ≤ v := le_of_not_ge huv
      have hanti : AntitoneOn h (Set.Icc (0 : ℝ) v) := by
        apply antitoneOn_of_deriv_nonpos (convex_Icc (0 : ℝ) v) hh_cont.continuousOn
        · exact fun x _ => (hh_deriv x).differentiableAt.differentiableWithinAt
        · intro x hx
          rw [interior_Icc] at hx
          rw [(hh_deriv x).deriv]
          have hle := hdpsi_anti ⟨le_of_lt hx.1, by linarith [hx.2]⟩ ⟨hv0, hv1⟩ (le_of_lt hx.2)
          linarith
      rw [← hv_zero]
      exact hanti ⟨hu0, huv'⟩ ⟨hv0, le_refl v⟩ huv'
  unfold h dpsi at hnn
  linarith

private theorem zipf6to1_eval (c B : ℝ) :
    zipfPsiAvg (zipf6to1 c) B = (1 / 5 : ℝ) * psi (6 * (c * B)) + (4 / 5 : ℝ) * psi (c * B) := by
  unfold zipfPsiAvg zipf6to1 zipfLam
  rw [Fin.sum_univ_five]
  simp only [Fin.val_zero, Fin.val_one, Fin.val_two,
    show (3 : Fin 5).val = 3 from rfl, show (4 : Fin 5).val = 4 from rfl,
    ↓reduceIte, Nat.reduceEqDiff, sub_sub_cancel, Real.log_exp, neg_mul, neg_neg]
  have h6 : B * (6 * c) = 6 * (c * B) := by ring
  have h1 : B * c = c * B := by ring
  rw [h6, h1]
  ring

private theorem zipf6to1_scalar_lt_013 {x : ℝ} (hx : 0 ≤ x) :
    (1 / 5 : ℝ) * psi (6 * x) + (4 / 5 : ℝ) * psi x < (13 / 100 : ℝ) := by
  have hmono := (u7_2_psi_deriv_and_unique_max).2.2.2.1
  have hanti := (u7_2_psi_deriv_and_unique_max).2.2.2.2
  by_cases h1 : x ≤ 1 / 4
  · -- Region 1: x ∈ [0, 1/4] — concavity tangent at x₀ = 17/100!
    have ht6 := psi_concave_tangent (u := 6 * x) (v := 102 / 100)
      (by linarith) (by linarith) (by norm_num) (by norm_num)
    have ht1 := psi_concave_tangent (u := x) (v := 17 / 100)
      hx (by linarith) (by norm_num) (by norm_num)
    let A0 : ℝ :=
      (1 / 5 : ℝ) * (psi (102 / 100) + ((1 - 2 * (102 / 100)) * Real.exp (-(102 / 100))) * (0 - 102 / 100)) +
      (4 / 5 : ℝ) * (psi (17 / 100) + ((1 - 2 * (17 / 100)) * Real.exp (-(17 / 100))) * (0 - 17 / 100))
    let A1 : ℝ :=
      (1 / 5 : ℝ) * (psi (102 / 100) + ((1 - 2 * (102 / 100)) * Real.exp (-(102 / 100))) * (6 * (1 / 4) - 102 / 100)) +
      (4 / 5 : ℝ) * (psi (17 / 100) + ((1 - 2 * (17 / 100)) * Real.exp (-(17 / 100))) * (1 / 4 - 17 / 100))
    have hlin_le : (1 / 5 : ℝ) * psi (6 * x) + (4 / 5 : ℝ) * psi x ≤
        (1 - 4 * x) * A0 + (4 * x) * A1 := by
      have hcomb : (1 / 5 : ℝ) * (psi (102 / 100) + ((1 - 2 * (102 / 100)) * Real.exp (-(102 / 100))) * (6 * x - 102 / 100)) +
          (4 / 5 : ℝ) * (psi (17 / 100) + ((1 - 2 * (17 / 100)) * Real.exp (-(17 / 100))) * (x - 17 / 100)) =
        (1 - 4 * x) * A0 + (4 * x) * A1 := by
        unfold A0 A1; ring
      linarith
    -- Upper-bound exp(-102/100) and exp(-17/100) using Taylor degree-5 lower bounds
    have he102 : Real.exp (-(102 / 100 : ℝ)) ≤
        1 / (1 + (102 / 100) + (102 / 100) ^ 2 / 2 + (102 / 100) ^ 3 / 6 +
          (102 / 100) ^ 4 / 24 + (102 / 100) ^ 5 / 120) := by
      rw [Real.exp_neg, one_div]
      exact inv_anti₀ (by norm_num) (exp_ge_taylor5 (by norm_num))
    have he17 : Real.exp (-(17 / 100 : ℝ)) ≤
        1 / (1 + (17 / 100) + (17 / 100) ^ 2 / 2 + (17 / 100) ^ 3 / 6 +
          (17 / 100) ^ 4 / 24 + (17 / 100) ^ 5 / 120) := by
      rw [Real.exp_neg, one_div]
      exact inv_anti₀ (by norm_num) (exp_ge_taylor5 (by norm_num))
    have hend0 : A0 < (13 / 100 : ℝ) := by
      unfold A0 psi
      have hsimp : (1 / 5 : ℝ) * (((1 + 2 * (102 / 100)) * Real.exp (-(102 / 100)) - 1) +
            ((1 - 2 * (102 / 100)) * Real.exp (-(102 / 100))) * (0 - 102 / 100)) +
          (4 / 5 : ℝ) * (((1 + 2 * (17 / 100)) * Real.exp (-(17 / 100)) - 1) +
            ((1 - 2 * (17 / 100)) * Real.exp (-(17 / 100))) * (0 - 17 / 100)) =
          (1 / 5 : ℝ) * (41008 / 10000) * Real.exp (-(102 / 100)) +
          (4 / 5 : ℝ) * (12278 / 10000) * Real.exp (-(17 / 100)) - 1 := by ring
      rw [hsimp]
      norm_num at he102 he17
      linarith
    have hend1 : A1 < (13 / 100 : ℝ) := by
      unfold A1 psi
      have hsimp : (1 / 5 : ℝ) * (((1 + 2 * (102 / 100)) * Real.exp (-(102 / 100)) - 1) +
            ((1 - 2 * (102 / 100)) * Real.exp (-(102 / 100))) * (6 * (1 / 4) - 102 / 100)) +
          (4 / 5 : ℝ) * (((1 + 2 * (17 / 100)) * Real.exp (-(17 / 100)) - 1) +
            ((1 - 2 * (17 / 100)) * Real.exp (-(17 / 100))) * (1 / 4 - 17 / 100)) =
          (1 / 5 : ℝ) * (25408 / 10000) * Real.exp (-(102 / 100)) +
          (4 / 5 : ℝ) * (13928 / 10000) * Real.exp (-(17 / 100)) - 1 := by ring
      rw [hsimp]
      norm_num at he102 he17
      linarith
    have hw0 : 0 ≤ 1 - 4 * x := by linarith
    have hw1 : 0 ≤ 4 * x := by linarith
    have hconv : (1 - 4 * x) * A0 + (4 * x) * A1 < (13 / 100 : ℝ) := by
      by_cases hx0 : x = 0
      · rw [hx0]; linarith
      · have hw1_pos : 0 < 4 * x := by
          have : 0 < x := lt_of_le_of_ne hx (Ne.symm hx0)
          linarith
        have hp0 : (1 - 4 * x) * A0 ≤ (1 - 4 * x) * (13 / 100) :=
          mul_le_mul_of_nonneg_left (le_of_lt hend0) hw0
        have hp1 : (4 * x) * A1 < (4 * x) * (13 / 100) :=
          mul_lt_mul_of_pos_left hend1 hw1_pos
        linarith
    linarith
  · push Not at h1
    by_cases h2 : x ≤ 3 / 10
    · -- Region 2: x ∈ (1/4, 3/10]
      have h6_le : psi (6 * x) ≤ psi (3 / 2) :=
        hanti.antitoneOn (Set.mem_Ici.mpr (by norm_num : (1 / 2 : ℝ) ≤ 3 / 2))
          (Set.mem_Ici.mpr (by linarith)) (by linarith)
      have h1_le : psi x ≤ psi (3 / 10) :=
        hmono.monotoneOn (Set.mem_Iic.mpr (by linarith : x ≤ 1 / 2))
          (Set.mem_Iic.mpr (by norm_num : (3 / 10 : ℝ) ≤ 1 / 2)) h2
      have ht6 := psi_le_of_taylor5 (u := 3 / 2) (by norm_num)
      have ht1 := psi_le_of_taylor5 (u := 3 / 10) (by norm_num)
      norm_num at ht6 ht1
      linarith
    · push Not at h2
      by_cases h3 : x ≤ 1 / 2
      · -- Region 3: x ∈ (3/10, 1/2]
        have h6_le : psi (6 * x) ≤ psi (9 / 5) :=
          hanti.antitoneOn (Set.mem_Ici.mpr (by norm_num : (1 / 2 : ℝ) ≤ 9 / 5))
            (Set.mem_Ici.mpr (by linarith)) (by linarith)
        have h1_le : psi x ≤ psi (1 / 2) := by
          rw [psi_half_eq]; exact psi_le_rCritUniform x
        have ht6 := psi_le_of_taylor5 (u := 9 / 5) (by norm_num)
        have ht1 := psi_le_of_taylor5 (u := 1 / 2) (by norm_num)
        norm_num at ht6 ht1
        linarith
      · push Not at h3
        -- Region 4: x > 1/2
        have h6_le : psi (6 * x) ≤ psi 3 :=
          hanti.antitoneOn (Set.mem_Ici.mpr (by norm_num : (1 / 2 : ℝ) ≤ 3))
            (Set.mem_Ici.mpr (by linarith)) (by linarith)
        have h1_le : psi x ≤ psi (1 / 2) := by
          rw [psi_half_eq]; exact psi_le_rCritUniform x
        have ht6 := psi_le_of_taylor5 (u := 3) (by norm_num)
        have ht1 := psi_le_of_taylor5 (u := 1 / 2) (by norm_num)
        norm_num at ht6 ht1
        linarith

theorem u7_2_zipf_6to1_witness_below_013 (c : ℝ) (hc : 0 < c) :
    (∀ e : Fin 5, 0 < zipf6to1 c e ∧ zipf6to1 c e < 1) ∧
    (∀ B : ℝ, 0 ≤ B → zipfPsiAvg (zipf6to1 c) B < (13 / 100 : ℝ)) ∧
    ((1148 / 10000 : ℝ) < zipfPsiAvg (zipf6to1 c) (17 / (100 * c))) := by
  refine ⟨?_, ?_, ?_⟩
  · intro e
    unfold zipf6to1
    split_ifs
    · have h1 : Real.exp (-6 * c) < 1 := Real.exp_lt_one_iff.mpr (by linarith)
      have h0 : 0 < Real.exp (-6 * c) := Real.exp_pos _
      exact ⟨by linarith, by linarith⟩
    · have h1 : Real.exp (-c) < 1 := Real.exp_lt_one_iff.mpr (by linarith)
      have h0 : 0 < Real.exp (-c) := Real.exp_pos _
      exact ⟨by linarith, by linarith⟩
  · intro B hB
    rw [zipf6to1_eval c B]
    exact zipf6to1_scalar_lt_013 (mul_nonneg (le_of_lt hc) hB)
  · rw [zipf6to1_eval c (17 / (100 * c))]
    have harg : c * (17 / (100 * c)) = 17 / 100 := by
      field_simp [ne_of_gt hc]
    rw [harg]
    have h6 : (6 : ℝ) * (17 / 100) = 102 / 100 := by norm_num
    rw [h6]
    -- Upper-bound exp(51/100) and exp(17/100) via Mathlib's `Real.exp_bound` (n = 4)
    have hb51 := Real.exp_bound (x := (51 / 100 : ℝ)) (by norm_num) (n := 4) (by norm_num)
    simp only [Finset.sum_range_succ, Finset.sum_range_zero, Nat.factorial] at hb51
    norm_num at hb51
    have hexp51 : Real.exp (51 / 100 : ℝ) ≤ 167 / 100 := by linarith [(abs_le.mp hb51).2]
    have hexp102 : Real.exp (102 / 100 : ℝ) ≤ (167 / 100 : ℝ) ^ 2 := by
      have hsq : Real.exp (102 / 100 : ℝ) = Real.exp (51 / 100 : ℝ) * Real.exp (51 / 100 : ℝ) := by
        rw [← Real.exp_add]; norm_num
      rw [hsq, sq]
      exact mul_le_mul hexp51 hexp51 (le_of_lt (Real.exp_pos _)) (by norm_num)
    have hb17 := Real.exp_bound (x := (17 / 100 : ℝ)) (by norm_num) (n := 4) (by norm_num)
    simp only [Finset.sum_range_succ, Finset.sum_range_zero, Nat.factorial] at hb17
    norm_num at hb17
    have hexp17 : Real.exp (17 / 100 : ℝ) ≤ 119 / 100 := by linarith [(abs_le.mp hb17).2]
    unfold psi
    rw [Real.exp_neg, Real.exp_neg, ← div_eq_mul_inv, ← div_eq_mul_inv]
    have hlb102 : (1 + 2 * (102 / 100 : ℝ)) / ((167 / 100 : ℝ) ^ 2) ≤
        (1 + 2 * (102 / 100 : ℝ)) / Real.exp (102 / 100 : ℝ) :=
      div_le_div_of_nonneg_left (by norm_num) (Real.exp_pos _) hexp102
    have hlb17 : (1 + 2 * (17 / 100 : ℝ)) / (119 / 100 : ℝ) ≤
        (1 + 2 * (17 / 100 : ℝ)) / Real.exp (17 / 100 : ℝ) :=
      div_le_div_of_nonneg_left (by norm_num) (Real.exp_pos _) hexp17
    norm_num at hlb102 hlb17
    linarith
