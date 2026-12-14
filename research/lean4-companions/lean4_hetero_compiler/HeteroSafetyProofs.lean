import HeteroSafetyDefs
import Mathlib.Tactic
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.Calculus.MeanValue

/-!
# HeteroSafetyProofs
Complete Mathlib v4.36.0 proofs matching every frozen signature in `HeteroSafetySpec.lean`
(`fs-yyqg` Cluster A).

ZERO `sorry`, ZERO `admit`, ZERO `native_decide`, ZERO `Lean.ofReduceBool`.
Axioms strictly within `[propext, Classical.choice, Quot.sound]`.
-/

open scoped BigOperators

namespace HeteroCompiler.Safety

/-! ## Theorem A1: `SLQ` `EAR`–`TV`–Pinsker–Fisher–Rao–`RTAQ` Chain -/

/-- Elementary Pinsker kernel inequality (`x ≥ 0`):
    `3 (x - 1)² ≤ (2x + 4)(x ln x - x + 1)`.
    Proved by two elementary derivative monotonicity checks on `(0, ∞)` using
    `ln(1/t) ≤ 1/t - 1`. -/
private theorem pinsker_pointwise (x : ℝ) (hx : 0 ≤ x) :
    3 * (x - 1) ^ 2 ≤ (2 * x + 4) * (x * Real.log x - x + 1) := by
  rcases eq_or_lt_of_le hx with rfl | hxpos
  · simp; norm_num
  · let h : ℝ → ℝ := fun t => (t + 1) * Real.log t - 2 * (t - 1)
    let g : ℝ → ℝ := fun t => (2 * t + 4) * (t * Real.log t - t + 1) - 3 * (t - 1) ^ 2
    have hh_deriv : ∀ t : ℝ, 0 < t → HasDerivAt h (Real.log t + 1 / t - 1) t := by
      intro t ht
      have htne : t ≠ 0 := ne_of_gt ht
      have h1 : HasDerivAt (fun u : ℝ => u + 1) 1 t := (hasDerivAt_id' t).add_const (1 : ℝ)
      have h2 : HasDerivAt Real.log t⁻¹ t := Real.hasDerivAt_log htne
      have h3 : HasDerivAt (fun u : ℝ => (u + 1) * Real.log u)
          (1 * Real.log t + (t + 1) * t⁻¹) t := h1.mul h2
      have h4 : HasDerivAt (fun u : ℝ => 2 * (u - 1)) (2 * 1) t :=
        ((hasDerivAt_id' t).sub_const (1 : ℝ)).const_mul 2
      have h5 := h3.sub h4
      convert h5 using 1
      field_simp [htne]
      ring
    have hh_mono : MonotoneOn h (Set.Ioi 0) := by
      apply monotoneOn_of_deriv_nonneg (convex_Ioi 0)
      · intro t ht
        exact (hh_deriv t ht).continuousAt.continuousWithinAt
      · intro t ht
        rw [interior_Ioi] at ht
        exact (hh_deriv t ht).differentiableAt.differentiableWithinAt
      · intro t ht
        rw [interior_Ioi] at ht
        rw [(hh_deriv t ht).deriv]
        have hinv : 0 < 1 / t := one_div_pos.mpr ht
        have hlog := Real.log_le_sub_one_of_pos hinv
        rw [Real.log_div one_ne_zero (ne_of_gt ht), Real.log_one, zero_sub] at hlog
        linarith
    have hh1 : h 1 = 0 := by simp [h]
    have hg_deriv : ∀ t : ℝ, 0 < t → HasDerivAt g (4 * h t) t := by
      intro t ht
      have htne : t ≠ 0 := ne_of_gt ht
      have h2t : HasDerivAt (fun u : ℝ => 2 * u + 4) 2 t := by
        have := ((hasDerivAt_id' t).const_mul 2).add_const (4 : ℝ)
        simpa using this
      have hlogt : HasDerivAt (fun u : ℝ => u * Real.log u - u + 1) (Real.log t) t := by
        have hm : HasDerivAt (fun u : ℝ => u * Real.log u) (1 * Real.log t + t * t⁻¹) t :=
          (hasDerivAt_id' t).mul (Real.hasDerivAt_log htne)
        have hs : HasDerivAt (fun u : ℝ => u * Real.log u - u + 1)
            (1 * Real.log t + t * t⁻¹ - 1) t :=
          (hm.sub (hasDerivAt_id' t)).add_const (1 : ℝ)
        convert hs using 1
        field_simp [htne]
        ring
      have hprod := h2t.mul hlogt
      have hsq : HasDerivAt (fun u : ℝ => 3 * (u - 1) ^ 2) (6 * (t - 1)) t := by
        have hsub : HasDerivAt (fun u : ℝ => u - 1) 1 t := (hasDerivAt_id' t).sub_const (1 : ℝ)
        have hp := hsub.pow 2
        have hcm := hp.const_mul 3
        convert hcm using 1
        ring
      have hsubg := hprod.sub hsq
      convert hsubg using 1
      dsimp only [h]
      ring
    have hg1 : g 1 = 0 := by simp [g]
    have hgx_nn : 0 ≤ g x := by
      rcases le_total x 1 with hxle | hxge
      · have hg_anti : AntitoneOn g (Set.Ioc 0 1) := by
          apply antitoneOn_of_deriv_nonpos (convex_Ioc 0 1)
          · intro t ht
            exact (hg_deriv t ht.1).continuousAt.continuousWithinAt
          · intro t ht
            rw [interior_Ioc] at ht
            exact (hg_deriv t ht.1).differentiableAt.differentiableWithinAt
          · intro t ht
            rw [interior_Ioc] at ht
            rw [(hg_deriv t ht.1).deriv]
            have hht : h t ≤ h 1 := hh_mono ht.1 (by norm_num : (0 : ℝ) < 1) (le_of_lt ht.2)
            linarith
        have hle := hg_anti ⟨hxpos, hxle⟩ ⟨by norm_num, le_refl 1⟩ hxle
        linarith
      · have hg_mono : MonotoneOn g (Set.Ici 1) := by
          apply monotoneOn_of_deriv_nonneg (convex_Ici 1)
          · intro t ht
            have htpos : 0 < t := lt_of_lt_of_le (by norm_num : (0 : ℝ) < 1) ht
            exact (hg_deriv t htpos).continuousAt.continuousWithinAt
          · intro t ht
            rw [interior_Ici] at ht
            have htpos : 0 < t := lt_trans (by norm_num : (0 : ℝ) < 1) ht
            exact (hg_deriv t htpos).differentiableAt.differentiableWithinAt
          · intro t ht
            rw [interior_Ici] at ht
            have htpos : 0 < t := lt_trans (by norm_num : (0 : ℝ) < 1) ht
            rw [(hg_deriv t htpos).deriv]
            have hht : h 1 ≤ h t := hh_mono (by norm_num : (0 : ℝ) < 1) htpos (le_of_lt ht)
            linarith
        have hge := hg_mono (Set.mem_Ici.mpr (le_refl 1)) (Set.mem_Ici.mpr hxge) hxge
        linarith
    dsimp only [g] at hgx_nn
    linarith

/-- Discrete Pinsker inequality `dTV(P, Q)² ≤ KL(P ‖ Q) / 2` proved from
    `pinsker_pointwise` + finite Cauchy–Schwarz. -/
private theorem pinsker_discrete {V : ℕ} (P Q : Fin V → ℝ)
    (hP : IsProbDist P) (hQ : IsProbDist Q)
    (hAC : ∀ v : Fin V, P v = 0 ∨ 0 < Q v) :
    dTV P Q ^ 2 ≤ klDiv P Q / 2 := by
  let a : Fin V → ℝ := fun v =>
    if Q v = 0 then 0 else |P v - Q v| / Real.sqrt (2 * P v + 4 * Q v)
  let b : Fin V → ℝ := fun v => Real.sqrt (2 * P v + 4 * Q v)
  have hab : ∀ v : Fin V, |P v - Q v| = a v * b v := by
    intro v
    dsimp only [a, b]
    by_cases hq0 : Q v = 0
    · have hp0 : P v = 0 := (hAC v).resolve_right (by linarith)
      simp [hq0, hp0]
    · have hqpos : 0 < Q v := lt_of_le_of_ne (hQ.1 v) (Ne.symm hq0)
      have hden_pos : 0 < 2 * P v + 4 * Q v := by linarith [hP.1 v]
      have hsqrt_ne : Real.sqrt (2 * P v + 4 * Q v) ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr hden_pos)
      simp only [hq0, ↓reduceIte]
      exact (div_mul_cancel₀ _ hsqrt_ne).symm
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ a b
  have hsum_ab : ∑ v : Fin V, a v * b v = ∑ v : Fin V, |P v - Q v| := by
    apply Finset.sum_congr rfl; intro v _; exact (hab v).symm
  have hsum_b2 : ∑ v : Fin V, b v ^ 2 = 6 := by
    have hsq : ∀ v : Fin V, b v ^ 2 = 2 * P v + 4 * Q v := by
      intro v
      dsimp only [b]
      exact Real.sq_sqrt (by linarith [hP.1 v, hQ.1 v])
    simp_rw [hsq]
    rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, hP.2, hQ.2]
    norm_num
  have ha2_bound : ∀ v : Fin V,
      3 * a v ^ 2 ≤ (if P v = 0 then 0 else P v * Real.log (P v / Q v)) - P v + Q v := by
    intro v
    dsimp only [a]
    by_cases hq0 : Q v = 0
    · have hp0 : P v = 0 := (hAC v).resolve_right (by linarith)
      simp [hq0, hp0]
    · have hqpos : 0 < Q v := lt_of_le_of_ne (hQ.1 v) (Ne.symm hq0)
      have hqne : Q v ≠ 0 := ne_of_gt hqpos
      have hden_pos : 0 < 2 * P v + 4 * Q v := by linarith [hP.1 v]
      simp only [hq0, ↓reduceIte]
      rw [div_pow, sq_abs, Real.sq_sqrt (le_of_lt hden_pos)]
      have hpt := pinsker_pointwise (P v / Q v) (div_nonneg (hP.1 v) (le_of_lt hqpos))
      have hmul := mul_le_mul_of_nonneg_left hpt (sq_nonneg (Q v))
      have hlhs : Q v ^ 2 * (3 * (P v / Q v - 1) ^ 2) = 3 * (P v - Q v) ^ 2 := by
        field_simp [hqne]
      have hterm_eq : (if P v = 0 then 0 else P v * Real.log (P v / Q v)) =
          P v * Real.log (P v / Q v) := by
        split_ifs with hp0
        · simp [hp0]
        · rfl
      have hrhs : Q v ^ 2 * ((2 * (P v / Q v) + 4) * ((P v / Q v) * Real.log (P v / Q v) - (P v / Q v) + 1)) =
          (2 * P v + 4 * Q v) * (P v * Real.log (P v / Q v) - P v + Q v) := by
        field_simp [hqne]
      rw [hlhs, hrhs] at hmul
      rw [hterm_eq]
      have hdiv := (div_le_iff₀ hden_pos).mpr (by linarith : 3 * (P v - Q v) ^ 2 ≤
        (P v * Real.log (P v / Q v) - P v + Q v) * (2 * P v + 4 * Q v))
      have hrew : 3 * ((P v - Q v) ^ 2 / (2 * P v + 4 * Q v)) =
          (3 * (P v - Q v) ^ 2) / (2 * P v + 4 * Q v) := by ring
      linarith
  have hsum_a2 : 3 * ∑ v : Fin V, a v ^ 2 ≤ klDiv P Q := by
    have h1 : ∑ v : Fin V, 3 * a v ^ 2 ≤
        ∑ v : Fin V, ((if P v = 0 then 0 else P v * Real.log (P v / Q v)) - P v + Q v) :=
      Finset.sum_le_sum (fun v _ => ha2_bound v)
    rw [← Finset.mul_sum] at h1
    have h2 : ∑ v : Fin V, ((if P v = 0 then 0 else P v * Real.log (P v / Q v)) - P v + Q v) =
        klDiv P Q - ∑ v : Fin V, P v + ∑ v : Fin V, Q v := by
      unfold klDiv
      rw [Finset.sum_add_distrib, Finset.sum_sub_distrib]
    rw [h2, hP.2, hQ.2] at h1
    linarith
  rw [hsum_ab, hsum_b2] at hcs
  unfold dTV
  nlinarith

theorem slq_ear_tv_pinsker_fisher_rao_rtaq_chain {V : ℕ}
    (P Q : Fin V → ℝ) (hP : IsProbDist P) (hQ : IsProbDist Q)
    (hAC : ∀ v : Fin V, P v = 0 ∨ 0 < Q v)
    (T : Finset (Fin V))
    (c_H E_F : ℝ)
    (hFR : klDiv P Q ≤ c_H * E_F) :
    exactEAR P Q = 1 - dTV P Q ∧
    |subsetMass P T - subsetMass Q T| ≤ dTV P Q ∧
    dTV P Q ^ 2 ≤ klDiv P Q / 2 ∧
    subsetMass P T - (1 - exactEAR P Q) ≤ subsetMass Q T ∧
    1 - exactEAR P Q ≤ Real.sqrt (c_H * E_F / 2) ∧
    subsetMass P T - Real.sqrt (c_H * E_F / 2) ≤ subsetMass Q T := by
  have hEAR : exactEAR P Q = 1 - dTV P Q := by
    unfold exactEAR dTV
    have hmin : ∀ v : Fin V, min (P v) (Q v) = (P v + Q v - |P v - Q v|) / 2 := fun v => by
      rw [min_def]
      split_ifs with h
      · have hle : P v - Q v ≤ 0 := by linarith
        rw [abs_of_nonpos hle]; ring
      · have hge : 0 ≤ P v - Q v := by linarith
        rw [abs_of_nonneg hge]; ring
    simp_rw [hmin]
    rw [← Finset.sum_div, Finset.sum_sub_distrib, Finset.sum_add_distrib, hP.2, hQ.2]
    ring
  have hsub : |subsetMass P T - subsetMass Q T| ≤ dTV P Q := by
    unfold subsetMass dTV
    have hcomp : (∑ v ∈ T, (P v - Q v)) + (∑ v ∈ Tᶜ, (P v - Q v)) = 0 := by
      rw [Finset.sum_add_sum_compl, Finset.sum_sub_distrib, hP.2, hQ.2, sub_self]
    have h1 : |∑ v ∈ T, (P v - Q v)| ≤ ∑ v ∈ T, |P v - Q v| :=
      Finset.abs_sum_le_sum_abs _ _
    have h2 : |∑ v ∈ Tᶜ, (P v - Q v)| ≤ ∑ v ∈ Tᶜ, |P v - Q v| :=
      Finset.abs_sum_le_sum_abs _ _
    have heq_abs : |∑ v ∈ T, (P v - Q v)| = |∑ v ∈ Tᶜ, (P v - Q v)| := by
      have hneg : ∑ v ∈ T, (P v - Q v) = -(∑ v ∈ Tᶜ, (P v - Q v)) := by linarith
      rw [hneg, abs_neg]
    have hsum_all : (∑ v ∈ T, |P v - Q v|) + (∑ v ∈ Tᶜ, |P v - Q v|) =
        ∑ v : Fin V, |P v - Q v| := Finset.sum_add_sum_compl _ _
    have hdiff_eq : ∑ v ∈ T, P v - ∑ v ∈ T, Q v = ∑ v ∈ T, (P v - Q v) := by
      rw [Finset.sum_sub_distrib]
    rw [hdiff_eq]
    linarith
  have hPinsker : dTV P Q ^ 2 ≤ klDiv P Q / 2 := pinsker_discrete P Q hP hQ hAC
  have hdtv_nn : 0 ≤ dTV P Q := by
    unfold dTV
    apply mul_nonneg (by norm_num)
    exact Finset.sum_nonneg (fun v _ => abs_nonneg _)
  have hdtv_le : dTV P Q ≤ Real.sqrt (c_H * E_F / 2) := by
    have hsq : dTV P Q ^ 2 ≤ c_H * E_F / 2 := by linarith
    have h1 := Real.sqrt_le_sqrt hsq
    rwa [Real.sqrt_sq hdtv_nn] at h1
  have hmass_ge : subsetMass P T - (1 - exactEAR P Q) ≤ subsetMass Q T := by
    have hle := (abs_le.mp hsub).2
    linarith
  refine ⟨hEAR, hsub, hPinsker, hmass_ge, by linarith, by linarith⟩

/-! ## Theorem A2: `DRQ` Anti-Lobotomy Anchor Law `α*` & `α = 0` Lobotomy Control -/

theorem anti_lobotomy_anchor_weight_alpha_star_and_negctrl
    (α E_dom E_gen E_ood c_H kappa_shift eps_OOD : ℝ)
    (hα0 : 0 < α) (hα1 : α ≤ 1)
    (hdom : 0 ≤ E_dom) (hgen : 0 ≤ E_gen)
    (h_ood_nn : 0 ≤ E_ood)
    (hood : E_ood ≤ kappa_shift * E_gen)
    (hcH : 0 < c_H) (hkap : 0 < kappa_shift) (heps : 0 < eps_OOD) :
    let E_cal := (1 - α) * E_dom + α * E_gen
    E_ood ≤ (kappa_shift / α) * E_cal ∧
    (alphaStar c_H kappa_shift E_cal eps_OOD ≤ α →
      Real.sqrt (c_H * E_ood / 2) ≤ eps_OOD) ∧
    alphaStar 1 2 (1 / 2000) (1 / 20) = (1 / 5 : ℝ) ∧
    (∀ M : ℝ, ∃ e_dom e_gen : ℝ,
      0 ≤ e_dom ∧ 0 ≤ e_gen ∧ (1 - (0 : ℝ)) * e_dom + (0 : ℝ) * e_gen = 0 ∧ M < e_gen) := by
  intro E_cal
  have _ := hgen
  have _ := h_ood_nn
  have h1m : 0 ≤ (1 - α) * E_dom := mul_nonneg (by linarith) hdom
  have hEgen_le : E_gen ≤ E_cal / α := by
    rw [le_div_iff₀ hα0]
    dsimp only [E_cal]
    linarith
  have hEood_le : E_ood ≤ (kappa_shift / α) * E_cal := by
    have hmul : kappa_shift * E_gen ≤ kappa_shift * (E_cal / α) :=
      mul_le_mul_of_nonneg_left hEgen_le (le_of_lt hkap)
    calc E_ood ≤ kappa_shift * E_gen := hood
      _ ≤ kappa_shift * (E_cal / α) := hmul
      _ = (kappa_shift / α) * E_cal := by ring
  refine ⟨hEood_le, ?_, ?_, ?_⟩
  · intro hαstar
    unfold alphaStar at hαstar
    have h2eps : 0 < 2 * eps_OOD ^ 2 := by positivity
    have hmul1 : c_H * kappa_shift * E_cal ≤ α * (2 * eps_OOD ^ 2) := by
      have := (div_le_iff₀ h2eps).mp hαstar
      linarith
    have hEood_bound : c_H * E_ood / 2 ≤ eps_OOD ^ 2 := by
      have h1 : c_H * E_ood ≤ c_H * ((kappa_shift / α) * E_cal) :=
        mul_le_mul_of_nonneg_left hEood_le (le_of_lt hcH)
      have h2 : c_H * ((kappa_shift / α) * E_cal) / 2 ≤ eps_OOD ^ 2 := by
        have h2a : 0 < 2 * α := by positivity
        have hrew : c_H * ((kappa_shift / α) * E_cal) / 2 =
            (c_H * kappa_shift * E_cal) / (2 * α) := by
          field_simp [ne_of_gt hα0]
        rw [hrew, div_le_iff₀ h2a]
        linarith
      linarith
    calc Real.sqrt (c_H * E_ood / 2)
        ≤ Real.sqrt (eps_OOD ^ 2) := Real.sqrt_le_sqrt hEood_bound
      _ = eps_OOD := Real.sqrt_sq (le_of_lt heps)
  · unfold alphaStar; norm_num
  · intro M
    refine ⟨0, max 0 (M + 1), le_refl 0, le_max_left _ _, by ring, ?_⟩
    exact lt_of_lt_of_le (by linarith) (le_max_right 0 (M + 1))

/-! ## Theorem A3: Multi-Domain KKT Waterfilling & GM Phase Boundary -/

private theorem finset_prod_rpow_eq {ι : Type*} [DecidableEq ι] (s : Finset ι)
    (f : ι → ℝ) (hf : ∀ i ∈ s, 0 ≤ f i) (p : ℝ) :
    (∏ i ∈ s, f i) ^ p = ∏ i ∈ s, (f i) ^ p := by
  induction s using Finset.induction_on with
  | empty => simp [Real.one_rpow]
  | insert a t ha ih =>
      rw [Finset.prod_insert ha, Finset.prod_insert ha]
      have ha_nn : 0 ≤ f a := hf a (Finset.mem_insert_self a t)
      have ht_nn : 0 ≤ ∏ i ∈ t, f i :=
        Finset.prod_nonneg (fun i hi => hf i (Finset.mem_insert_of_mem hi))
      rw [Real.mul_rpow ha_nn ht_nn, ih (fun i hi => hf i (Finset.mem_insert_of_mem hi))]

private theorem geomMeanVec_pos {L : ℕ} (w : Fin L → ℝ) (hw : ∀ l, 0 < w l) :
    0 < geomMeanVec w := by
  unfold geomMeanVec
  apply Real.rpow_pos_of_pos
  exact Finset.prod_pos (fun l _ => hw l)

private theorem geomMeanVec_mul_const {L : ℕ} (hL : 1 ≤ L) (c : ℝ) (hc : 0 < c)
    (w : Fin L → ℝ) (hw : ∀ l, 0 < w l) :
    geomMeanVec (fun l => c * w l) = c * geomMeanVec w := by
  unfold geomMeanVec
  have hLpos : (0 : ℝ) < (L : ℝ) := by exact_mod_cast (show 0 < L by omega)
  have hLne : (L : ℝ) ≠ 0 := ne_of_gt hLpos
  rw [Finset.prod_mul_distrib, Finset.prod_const, Finset.card_univ, Fintype.card_fin]
  have hprod_nn : 0 ≤ ∏ l : Fin L, w l := Finset.prod_nonneg (fun l _ => le_of_lt (hw l))
  rw [Real.mul_rpow (pow_nonneg (le_of_lt hc) L) hprod_nn]
  rw [← Real.rpow_natCast c L, ← Real.rpow_mul (le_of_lt hc)]
  have hexp : (L : ℝ) * (1 / (L : ℝ)) = 1 := by field_simp [hLne]
  rw [hexp, Real.rpow_one]

private theorem geomMeanVec_concave {M L : ℕ} (hM : 1 ≤ M) (hL : 1 ≤ L)
    (s : Fin M → Fin L → ℝ) (hs : ∀ m l, 0 < s m l) :
    (1 / (M : ℝ)) * ∑ m : Fin M, geomMeanVec (s m) ≤ geomMeanVec (avgDomainSens s) := by
  have hMpos : (0 : ℝ) < (M : ℝ) := by exact_mod_cast (show 0 < M by omega)
  have hLpos : (0 : ℝ) < (L : ℝ) := by exact_mod_cast (show 0 < L by omega)
  have hMne : (M : ℝ) ≠ 0 := ne_of_gt hMpos
  have hLne : (L : ℝ) ≠ 0 := ne_of_gt hLpos
  have : Nonempty (Fin M) := ⟨⟨0, by omega⟩⟩
  have hsbar_pos : ∀ l : Fin L, 0 < avgDomainSens s l := by
    intro l
    unfold avgDomainSens
    apply mul_pos (by positivity)
    exact Finset.sum_pos (fun m _ => hs m l) Finset.univ_nonempty
  have hgm_bar_pos : 0 < geomMeanVec (avgDomainSens s) := geomMeanVec_pos _ hsbar_pos
  have hdom : ∀ m : Fin M,
      geomMeanVec (s m) / geomMeanVec (avgDomainSens s) ≤
        (1 / (L : ℝ)) * ∑ l : Fin L, (s m l / avgDomainSens s l) := by
    intro m
    have hw_nn : ∀ l ∈ (Finset.univ : Finset (Fin L)), (0 : ℝ) ≤ 1 / (L : ℝ) := fun _ _ => by positivity
    have hw_sum : ∑ _l ∈ (Finset.univ : Finset (Fin L)), (1 / (L : ℝ)) = 1 := by
      simp [Finset.sum_const, nsmul_eq_mul, hLne]
    have hz_nn : ∀ l ∈ (Finset.univ : Finset (Fin L)), (0 : ℝ) ≤ s m l / avgDomainSens s l :=
      fun l _ => le_of_lt (div_pos (hs m l) (hsbar_pos l))
    have hamgm := Real.geom_mean_le_arith_mean_weighted Finset.univ
      (fun _ => (1 / (L : ℝ))) (fun l => s m l / avgDomainSens s l) hw_nn hw_sum hz_nn
    have hlhs : ∏ l : Fin L, (s m l / avgDomainSens s l) ^ (1 / (L : ℝ)) =
        geomMeanVec (s m) / geomMeanVec (avgDomainSens s) := by
      unfold geomMeanVec
      rw [← finset_prod_rpow_eq Finset.univ (fun l => s m l / avgDomainSens s l)
        (fun l _ => le_of_lt (div_pos (hs m l) (hsbar_pos l)))]
      rw [Finset.prod_div_distrib]
      exact Real.div_rpow (Finset.prod_nonneg (fun l _ => le_of_lt (hs m l)))
        (Finset.prod_nonneg (fun l _ => le_of_lt (hsbar_pos l))) _
    have hrhs : ∑ l : Fin L, (1 / (L : ℝ)) * (s m l / avgDomainSens s l) =
        (1 / (L : ℝ)) * ∑ l : Fin L, (s m l / avgDomainSens s l) := by
      rw [← Finset.mul_sum]
    rw [hlhs, hrhs] at hamgm
    exact hamgm
  have havg_le : (1 / (M : ℝ)) * ∑ m : Fin M, (geomMeanVec (s m) / geomMeanVec (avgDomainSens s)) ≤ 1 := by
    calc (1 / (M : ℝ)) * ∑ m : Fin M, (geomMeanVec (s m) / geomMeanVec (avgDomainSens s))
        ≤ (1 / (M : ℝ)) * ∑ m : Fin M, ((1 / (L : ℝ)) * ∑ l : Fin L, (s m l / avgDomainSens s l)) := by
            apply mul_le_mul_of_nonneg_left _ (by positivity)
            exact Finset.sum_le_sum (fun m _ => hdom m)
      _ = (1 / (L : ℝ)) * ∑ l : Fin L, ((1 / (M : ℝ)) * ∑ m : Fin M, s m l) / avgDomainSens s l := by
            rw [← Finset.mul_sum, Finset.sum_comm,
              ← mul_assoc, mul_comm (1 / (M : ℝ)) (1 / (L : ℝ)), mul_assoc]
            congr 1
            rw [Finset.mul_sum]
            apply Finset.sum_congr rfl
            intro l _
            rw [← Finset.sum_div, mul_div_assoc]
      _ = (1 / (L : ℝ)) * ∑ l : Fin L, (1 : ℝ) := by
            congr 1
            apply Finset.sum_congr rfl
            intro l _
            change avgDomainSens s l / avgDomainSens s l = 1
            exact div_self (ne_of_gt (hsbar_pos l))
      _ = 1 := by
            simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
            field_simp [hLne]
  have hpull : (1 / (M : ℝ)) * ∑ m : Fin M, (geomMeanVec (s m) / geomMeanVec (avgDomainSens s)) =
      ((1 / (M : ℝ)) * ∑ m : Fin M, geomMeanVec (s m)) / geomMeanVec (avgDomainSens s) := by
    rw [← Finset.sum_div, mul_div_assoc]
  rw [hpull, div_le_one hgm_bar_pos] at havg_le
  exact havg_le

theorem domain_divergence_gm_phase_boundary
    {M L : ℕ} (hM : 1 ≤ M) (hL : 1 ≤ L)
    (s : Fin M → Fin L → ℝ) (hs : ∀ m l, 0 < s m l)
    (B : ℝ) :
    (∀ (w : Fin L → ℝ), (∀ l, 0 < w l) →
      (∀ R : Fin L → ℝ, (∑ l : Fin L, R l = B) → waterfillMin w B ≤ rdDistortion w R) ∧
      (∃ R_opt : Fin L → ℝ, (∑ l : Fin L, R_opt l = B) ∧ rdDistortion w R_opt = waterfillMin w B)) ∧
    ((1 / (M : ℝ)) * ∑ m : Fin M, waterfillMin (s m) B ≤
      waterfillMin (avgDomainSens s) B) ∧
    (∀ (c : Fin M → ℝ) (s0 : Fin L → ℝ),
      (∀ m, 0 < c m) → (∀ l, 0 < s0 l) →
      (∀ m l, s m l = c m * s0 l) →
      (1 / (M : ℝ)) * ∑ m : Fin M, waterfillMin (s m) B =
        waterfillMin (avgDomainSens s) B) ∧
    (∀ (η δ : ℝ), 0 ≤ η → η < 1 → 0 < δ →
      let s_sym : Fin 2 → Fin 2 → ℝ := fun m l => if m = l then 1 + η else 1 - η
      waterfillMin (avgDomainSens s_sym) B / ((1 / 2 : ℝ) * ∑ m : Fin 2, waterfillMin (s_sym m) B) =
        1 / Real.sqrt (1 - η ^ 2) ∧
      (1 + δ < waterfillMin (avgDomainSens s_sym) B /
          ((1 / 2 : ℝ) * ∑ m : Fin 2, waterfillMin (s_sym m) B) ↔
        1 - 1 / (1 + δ) ^ 2 < η ^ 2)) ∧
    (¬ (1 - 1 / (1 + (1 / 20 : ℝ)) ^ 2 < (3 / 10 : ℝ) ^ 2) ∧
      (1 - 1 / (1 + (1 / 20 : ℝ)) ^ 2 < (31 / 100 : ℝ) ^ 2)) := by
  have hMpos : (0 : ℝ) < (M : ℝ) := by exact_mod_cast (show 0 < M by omega)
  have hLpos : (0 : ℝ) < (L : ℝ) := by exact_mod_cast (show 0 < L by omega)
  have hMne : (M : ℝ) ≠ 0 := ne_of_gt hMpos
  have hLne : (L : ℝ) ≠ 0 := ne_of_gt hLpos
  have h2pos : (0 : ℝ) < 2 := by norm_num
  have hpowB_pos : 0 < (2 : ℝ) ^ (-2 * B / (L : ℝ)) := Real.rpow_pos_of_pos h2pos _
  refine ⟨?_, ?_, ?_, ?_, by norm_num⟩
  · -- Part (i): KKT waterfilling lower bound + exact attainment
    intro w hw
    have hgm_pos : 0 < geomMeanVec w := geomMeanVec_pos w hw
    constructor
    · intro R hsumR
      have hw_nn : ∀ l ∈ (Finset.univ : Finset (Fin L)), (0 : ℝ) ≤ 1 / (L : ℝ) := fun _ _ => by positivity
      have hw_sum : ∑ _l ∈ (Finset.univ : Finset (Fin L)), (1 / (L : ℝ)) = 1 := by
        simp [Finset.sum_const, nsmul_eq_mul, hLne]
      have hz_nn : ∀ l ∈ (Finset.univ : Finset (Fin L)), (0 : ℝ) ≤ w l * (2 : ℝ) ^ (-2 * R l) :=
        fun l _ => le_of_lt (mul_pos (hw l) (Real.rpow_pos_of_pos h2pos _))
      have hamgm := Real.geom_mean_le_arith_mean_weighted Finset.univ
        (fun _ => (1 / (L : ℝ))) (fun l => w l * (2 : ℝ) ^ (-2 * R l)) hw_nn hw_sum hz_nn
      have hlhs : ∏ l : Fin L, (w l * (2 : ℝ) ^ (-2 * R l)) ^ (1 / (L : ℝ)) =
          (2 : ℝ) ^ (-2 * B / (L : ℝ)) * geomMeanVec w := by
        rw [← finset_prod_rpow_eq Finset.univ (fun l => w l * (2 : ℝ) ^ (-2 * R l))
          (fun l _ => hz_nn l (Finset.mem_univ l))]
        rw [Finset.prod_mul_distrib]
        have hprod2 : ∏ l : Fin L, (2 : ℝ) ^ (-2 * R l) = (2 : ℝ) ^ (-2 * B) := by
          rw [← Real.rpow_sum_of_pos h2pos, ← Finset.mul_sum, hsumR]
        rw [hprod2]
        have hprod_nn : 0 ≤ ∏ l : Fin L, w l := Finset.prod_nonneg (fun l _ => le_of_lt (hw l))
        rw [Real.mul_rpow hprod_nn (le_of_lt (Real.rpow_pos_of_pos h2pos _))]
        rw [← Real.rpow_mul (le_of_lt h2pos)]
        have hexp : (-2 * B) * (1 / (L : ℝ)) = -2 * B / (L : ℝ) := by ring
        rw [hexp, mul_comm]
        rfl
      have hrhs : ∑ l : Fin L, (1 / (L : ℝ)) * (w l * (2 : ℝ) ^ (-2 * R l)) =
          (1 / (L : ℝ)) * rdDistortion w R := by
        unfold rdDistortion; rw [← Finset.mul_sum]
      rw [hlhs, hrhs] at hamgm
      unfold waterfillMin
      have hmul := mul_le_mul_of_nonneg_left hamgm (le_of_lt hLpos)
      have hLcancel : (L : ℝ) * ((1 / (L : ℝ)) * rdDistortion w R) = rdDistortion w R := by
        field_simp [hLne]
      rw [hLcancel] at hmul
      linarith
    · -- Exact attainment: `R_opt l = B / L + (1/2) * Real.logb 2 (w l / geomMeanVec w)`
      let R_opt : Fin L → ℝ := fun l => B / (L : ℝ) + (1 / 2 : ℝ) * Real.logb 2 (w l / geomMeanVec w)
      refine ⟨R_opt, ?_, ?_⟩
      · have hlog_sum : ∑ l : Fin L, Real.logb 2 (w l / geomMeanVec w) = 0 := by
          have hprod_eq : ∏ l : Fin L, (w l / geomMeanVec w) = 1 := by
            rw [Finset.prod_div_distrib, Finset.prod_const, Finset.card_univ, Fintype.card_fin]
            unfold geomMeanVec
            rw [← Real.rpow_natCast _ L, ← Real.rpow_mul (Finset.prod_nonneg (fun l _ => le_of_lt (hw l)))]
            have hexp : (1 / (L : ℝ)) * (L : ℝ) = 1 := by field_simp [hLne]
            rw [hexp, Real.rpow_one]
            exact div_self (ne_of_gt (Finset.prod_pos (fun l _ => hw l)))
          have hsum_log : ∑ l : Fin L, Real.log (w l / geomMeanVec w) =
              Real.log (∏ l : Fin L, (w l / geomMeanVec w)) := by
            rw [Real.log_prod (fun l _ => ne_of_gt (div_pos (hw l) hgm_pos))]
          simp only [Real.logb, ← Finset.sum_div, hsum_log, hprod_eq, Real.log_one, zero_div]
        dsimp only [R_opt]
        rw [Finset.sum_add_distrib, ← Finset.mul_sum, hlog_sum, mul_zero, add_zero]
        simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        field_simp [hLne]
      · unfold rdDistortion waterfillMin
        have hterm : ∀ l : Fin L,
            w l * (2 : ℝ) ^ (-2 * R_opt l) = (2 : ℝ) ^ (-2 * B / (L : ℝ)) * geomMeanVec w := by
          intro l
          dsimp only [R_opt]
          have hexp : -2 * (B / (L : ℝ) + (1 / 2 : ℝ) * Real.logb 2 (w l / geomMeanVec w)) =
              (-2 * B / (L : ℝ)) + (-Real.logb 2 (w l / geomMeanVec w)) := by ring
          rw [hexp, Real.rpow_add h2pos, Real.rpow_neg (le_of_lt h2pos),
            Real.rpow_logb h2pos (by norm_num) (div_pos (hw l) hgm_pos)]
          field_simp [ne_of_gt (hw l), ne_of_gt hgm_pos]
        simp_rw [hterm]
        simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        ring
  · -- Part (ii): Universal-vs-Specialized concavity
    unfold waterfillMin
    have hpull : (1 / (M : ℝ)) * ∑ m : Fin M, ((L : ℝ) * (2 : ℝ) ^ (-2 * B / (L : ℝ)) * geomMeanVec (s m)) =
        (L : ℝ) * (2 : ℝ) ^ (-2 * B / (L : ℝ)) * ((1 / (M : ℝ)) * ∑ m : Fin M, geomMeanVec (s m)) := by
      rw [← Finset.mul_sum]; ring
    rw [hpull]
    exact mul_le_mul_of_nonneg_left (geomMeanVec_concave hM hL s hs) (by positivity)
  · -- Part (ii) equality control: proportional domains give exact equality
    intro c s0 hc hs0 hprop
    have : Nonempty (Fin M) := ⟨⟨0, by omega⟩⟩
    unfold waterfillMin
    have havg : avgDomainSens s = fun l => ((1 / (M : ℝ)) * ∑ m : Fin M, c m) * s0 l := by
      funext l
      unfold avgDomainSens
      simp_rw [hprop, ← Finset.sum_mul]
      ring
    have hc_avg_pos : 0 < (1 / (M : ℝ)) * ∑ m : Fin M, c m :=
      mul_pos (by positivity) (Finset.sum_pos (fun m _ => hc m) Finset.univ_nonempty)
    have hgm_m : ∀ m : Fin M, geomMeanVec (s m) = c m * geomMeanVec s0 := by
      intro m
      have hfn : s m = fun l => c m * s0 l := funext (hprop m)
      rw [hfn]
      exact geomMeanVec_mul_const hL (c m) (hc m) s0 hs0
    rw [havg, geomMeanVec_mul_const hL _ hc_avg_pos s0 hs0]
    simp_rw [hgm_m]
    have hpull1 : ∑ m : Fin M, ((L : ℝ) * (2 : ℝ) ^ (-2 * B / (L : ℝ)) * (c m * geomMeanVec s0)) =
        ((L : ℝ) * (2 : ℝ) ^ (-2 * B / (L : ℝ)) * geomMeanVec s0) * ∑ m : Fin M, c m := by
      rw [Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro m _; ring
    rw [hpull1]; ring
  · -- Part (iii): Exact 2-domain symmetric phase boundary linked directly to `waterfillMin`
    intro η δ hη0 hη1 hδ s_sym
    have h1m_pos : 0 < 1 - η ^ 2 := by nlinarith
    have hsqrt_pos : 0 < Real.sqrt (1 - η ^ 2) := Real.sqrt_pos.mpr h1m_pos
    have h1d_pos : 0 < 1 + δ := by linarith
    have hpow2_pos : 0 < (2 : ℝ) ^ (-2 * B / ((2 : ℕ) : ℝ)) := Real.rpow_pos_of_pos h2pos _
    have havg_sym : avgDomainSens s_sym = fun _ => (1 : ℝ) := by
      funext l
      unfold avgDomainSens
      fin_cases l <;> simp [Fin.sum_univ_two, s_sym] <;> ring
    have hgm_avg : geomMeanVec (avgDomainSens s_sym) = 1 := by
      rw [havg_sym]
      unfold geomMeanVec
      simp [Real.one_rpow]
    have hgm_m : ∀ m : Fin 2, geomMeanVec (s_sym m) = Real.sqrt (1 - η ^ 2) := by
      intro m
      unfold geomMeanVec
      have hprod : ∏ l : Fin 2, s_sym m l = 1 - η ^ 2 := by
        fin_cases m <;> simp [Fin.prod_univ_two, s_sym] <;> ring
      rw [hprod]
      have hhalf : (1 : ℝ) / ((2 : ℕ) : ℝ) = (1 / 2 : ℝ) := by norm_num
      rw [hhalf, ← Real.sqrt_eq_rpow]
    have hratio :
        waterfillMin (avgDomainSens s_sym) B /
          ((1 / 2 : ℝ) * ∑ m : Fin 2, waterfillMin (s_sym m) B) =
          1 / Real.sqrt (1 - η ^ 2) := by
      unfold waterfillMin
      rw [hgm_avg, Fin.sum_univ_two, hgm_m 0, hgm_m 1]
      have hfactor_ne : ((2 : ℕ) : ℝ) * (2 : ℝ) ^ (-2 * B / ((2 : ℕ) : ℝ)) ≠ 0 := by positivity
      field_simp [hfactor_ne, ne_of_gt hsqrt_pos]
      ring
    refine ⟨hratio, ?_⟩
    rw [hratio]
    constructor
    · intro h
      have h1 : (1 + δ) * Real.sqrt (1 - η ^ 2) < 1 := (lt_div_iff₀ hsqrt_pos).mp h
      have hsq : ((1 + δ) * Real.sqrt (1 - η ^ 2)) ^ 2 < 1 ^ 2 := by
        nlinarith [mul_pos h1d_pos hsqrt_pos]
      rw [mul_pow, Real.sq_sqrt (le_of_lt h1m_pos)] at hsq
      have h2 : 1 - η ^ 2 < 1 / (1 + δ) ^ 2 := by
        rw [lt_div_iff₀ (by positivity)]
        linarith
      linarith
    · intro h
      have h2 : 1 - η ^ 2 < 1 / (1 + δ) ^ 2 := by linarith
      have hsq : (1 + δ) ^ 2 * (1 - η ^ 2) < 1 := by
        have := (lt_div_iff₀ (by positivity : (0 : ℝ) < (1 + δ) ^ 2)).mp h2
        linarith
      have h1 : (1 + δ) * Real.sqrt (1 - η ^ 2) < 1 := by
        have hnn : 0 ≤ (1 + δ) * Real.sqrt (1 - η ^ 2) := by positivity
        have hsq' : ((1 + δ) * Real.sqrt (1 - η ^ 2)) ^ 2 < 1 ^ 2 := by
          rw [mul_pow, Real.sq_sqrt (le_of_lt h1m_pos)]; linarith
        nlinarith
      exact (lt_div_iff₀ hsqrt_pos).mpr h1

end HeteroCompiler.Safety
