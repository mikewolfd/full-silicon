/-
  Paper8OCRProofs.lean
  ====================
  Pure-kernel Lean 4.36 machine-checked proofs for all 12 frozen Paper #8 theorems
  in `Paper8OCRSpec.lean`, aligned 1-to-1 with `research/08-gated-vlms-attention-hallucination/main.tex`
  (Theorem 1 Parts 1–3, Theorem 2, Proposition 2.1 Parts 1–2b, and Proposition 2.2).

  Companion T2B-track proofs (outside Paper #8's published `main.tex`) are preserved
  in `Paper8T2BCompanionProofs.lean`.

  Zero `sorry`, zero `admit`, zero `native_decide`, zero custom axioms.
-/

import Paper8OCRDefs
import Mathlib.Analysis.SpecialFunctions.Log.Basic

open scoped BigOperators

private lemma p8_sum_div {ι : Type*} (s : Finset ι) (f : ι → ℝ) (a : ℝ) :
    (∑ i ∈ s, f i) / a = ∑ i ∈ s, f i / a := by
  simp_rw [div_eq_mul_inv, Finset.sum_mul]

/-! ### Private Helpers: Hyperbolic Identities, AM-GM Optimization, and Euclidean Norm -/

private lemma p8_tanh_eq_exp_ratio (u : ℝ) :
    Real.tanh u = (Real.exp (2 * u) - 1) / (Real.exp (2 * u) + 1) := by
  rw [Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq]
  have hpos : 0 < Real.exp u := Real.exp_pos u
  have h2u : Real.exp (2 * u) = Real.exp u * Real.exp u := by rw [two_mul, Real.exp_add]
  have hne1 : Real.exp u + Real.exp (-u) ≠ 0 := by positivity
  have hne2 : Real.exp (2 * u) + 1 ≠ 0 := by positivity
  rw [Real.exp_neg, h2u]
  field_simp [hpos.ne', hne1, hne2]

private lemma p8_amgm_opt (K u u₀ : ℝ) (_hK : 0 < K) (hu : 0 < u) (_hu0 : 0 < u₀)
    (hsq : u₀ ^ 2 = K) :
    2 * u₀ ≤ u + K / u := by
  have h : (u - u₀) ^ 2 / u = u + K / u - 2 * u₀ := by
    rw [← hsq]; field_simp [hu.ne']; ring
  have hnn : 0 ≤ (u - u₀) ^ 2 / u := div_nonneg (sq_nonneg _) hu.le
  linarith

private lemma p8_u_plus_K_div_u_monotone (K u₁ u₂ : ℝ) (_hK : 0 ≤ K) (h1 : 0 < u₁)
    (h12 : u₁ ≤ u₂) (hbound : K ≤ u₁ * u₂) :
    u₁ + K / u₁ ≤ u₂ + K / u₂ := by
  have h2 : 0 < u₂ := lt_of_lt_of_le h1 h12
  have hdiff : (u₂ + K / u₂) - (u₁ + K / u₁) = (u₂ - u₁) * (u₁ * u₂ - K) / (u₁ * u₂) := by
    field_simp [h1.ne', h2.ne']; ring
  have hnn : 0 ≤ (u₂ - u₁) * (u₁ * u₂ - K) / (u₁ * u₂) :=
    div_nonneg (mul_nonneg (by linarith) (by linarith)) (by positivity)
  linarith

private lemma p8_u_plus_K_div_u_antitone (K u₁ u₂ : ℝ) (h1 : 0 < u₁)
    (h12 : u₁ ≤ u₂) (hbound : u₁ * u₂ ≤ K) :
    u₂ + K / u₂ ≤ u₁ + K / u₁ := by
  have h2 : 0 < u₂ := lt_of_lt_of_le h1 h12
  have hdiff : (u₁ + K / u₁) - (u₂ + K / u₂) = (u₂ - u₁) * (K - u₁ * u₂) / (u₁ * u₂) := by
    field_simp [h1.ne', h2.ne']; ring
  have hnn : 0 ≤ (u₂ - u₁) * (K - u₁ * u₂) / (u₁ * u₂) :=
    div_nonneg (mul_nonneg (by linarith) (by linarith)) (by positivity)
  linarith

private lemma p8Norm_nonneg {d : ℕ} (u : Fin d → ℝ) : 0 ≤ p8Norm u := Real.sqrt_nonneg _

private lemma p8Norm_sq {d : ℕ} (u : Fin d → ℝ) : (p8Norm u) ^ 2 = ∑ c : Fin d, (u c) ^ 2 :=
  Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)

private lemma p8Norm_add_le {d : ℕ} (u v : Fin d → ℝ) :
    p8Norm (fun c => u c + v c) ≤ p8Norm u + p8Norm v := by
  have hcs : (∑ c : Fin d, u c * v c) ^ 2 ≤ (∑ c : Fin d, (u c) ^ 2) * (∑ c : Fin d, (v c) ^ 2) := by
    have h0 : 0 ≤ ∑ i : Fin d, ∑ j : Fin d, (u i * v j - u j * v i) ^ 2 :=
      Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _
    have hid : ∑ i : Fin d, ∑ j : Fin d, (u i * v j - u j * v i) ^ 2 =
        2 * ((∑ i : Fin d, (u i) ^ 2) * (∑ j : Fin d, (v j) ^ 2) - (∑ i : Fin d, u i * v i) ^ 2) := by
      have hexp : ∀ i : Fin d, ∑ j : Fin d, (u i * v j - u j * v i) ^ 2 =
          (u i) ^ 2 * (∑ j : Fin d, (v j) ^ 2) - 2 * (u i * v i) * (∑ j : Fin d, u j * v j) +
          (v i) ^ 2 * (∑ j : Fin d, (u j) ^ 2) := fun i => by
        calc ∑ j : Fin d, (u i * v j - u j * v i) ^ 2
            = ∑ j : Fin d, ((u i) ^ 2 * (v j) ^ 2 - 2 * (u i * v i) * (u j * v j) +
                (v i) ^ 2 * (u j) ^ 2) := Finset.sum_congr rfl fun j _ => by ring
          _ = _ := by
              rw [Finset.sum_add_distrib, Finset.sum_sub_distrib,
                  ← Finset.mul_sum, ← Finset.mul_sum, ← Finset.mul_sum]
      rw [Finset.sum_congr rfl fun i _ => hexp i, Finset.sum_add_distrib, Finset.sum_sub_distrib,
          ← Finset.sum_mul, ← Finset.sum_mul, ← Finset.sum_mul, ← Finset.mul_sum]
      ring
    linarith
  have hdot : ∑ c : Fin d, u c * v c ≤ p8Norm u * p8Norm v := by
    have hsq : (∑ c : Fin d, u c * v c) ^ 2 ≤ (p8Norm u * p8Norm v) ^ 2 := by
      rw [mul_pow, p8Norm_sq, p8Norm_sq]; exact hcs
    nlinarith [mul_nonneg (p8Norm_nonneg u) (p8Norm_nonneg v)]
  have hsq_add : ∑ c : Fin d, (u c + v c) ^ 2 ≤ (p8Norm u + p8Norm v) ^ 2 := by
    have hexp : ∑ c : Fin d, (u c + v c) ^ 2 =
        (∑ c : Fin d, (u c) ^ 2) + 2 * (∑ c : Fin d, u c * v c) + (∑ c : Fin d, (v c) ^ 2) := by
      rw [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun c _ => by ring
    rw [hexp, add_sq, p8Norm_sq, p8Norm_sq]
    linarith
  calc p8Norm (fun c => u c + v c) = Real.sqrt (∑ c : Fin d, (u c + v c) ^ 2) := rfl
    _ ≤ Real.sqrt ((p8Norm u + p8Norm v) ^ 2) := Real.sqrt_le_sqrt hsq_add
    _ = p8Norm u + p8Norm v := Real.sqrt_sq (add_nonneg (p8Norm_nonneg u) (p8Norm_nonneg v))

private lemma p8Norm_smul {d : ℕ} (a : ℝ) (u : Fin d → ℝ) :
    p8Norm (fun c => a * u c) = |a| * p8Norm u := by
  unfold p8Norm
  have h : (∑ c : Fin d, (a * u c) ^ 2) = a ^ 2 * ∑ c : Fin d, (u c) ^ 2 := by
    rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun c _ => by ring
  rw [h, Real.sqrt_mul (sq_nonneg a), Real.sqrt_sq_eq_abs]

private lemma p8Norm_sum_le {ι : Type*} (s : Finset ι) {d : ℕ} (f : ι → Fin d → ℝ) :
    p8Norm (fun c => ∑ i ∈ s, f i c) ≤ ∑ i ∈ s, p8Norm (f i) := by
  classical
  induction s using Finset.induction_on with
  | empty => simp [p8Norm]
  | insert a s ha ih =>
    have heq : (fun c => ∑ i ∈ insert a s, f i c) = (fun c => f a c + ∑ i ∈ s, f i c) := by
      ext c; exact Finset.sum_insert ha
    rw [heq, Finset.sum_insert ha]
    exact (p8Norm_add_le (f a) (fun c => ∑ i ∈ s, f i c)).trans (add_le_add le_rfl ih)

private lemma p8Norm_mul_le {d : ℕ} (g u : Fin d → ℝ) (M : ℝ)
    (hg : ∀ c : Fin d, |g c| ≤ M) (hM : 0 ≤ M) :
    p8Norm (fun c => g c * u c) ≤ M * p8Norm u := by
  have hsq : ∑ c : Fin d, (g c * u c) ^ 2 ≤ (M * p8Norm u) ^ 2 := by
    rw [mul_pow, p8Norm_sq, Finset.mul_sum]
    refine Finset.sum_le_sum fun c _ => ?_
    rw [mul_pow]
    have hg2 : (g c) ^ 2 ≤ M ^ 2 := by
      rw [← sq_abs (g c)]; exact pow_le_pow_left₀ (abs_nonneg _) (hg c) 2
    exact mul_le_mul_of_nonneg_right hg2 (sq_nonneg _)
  calc p8Norm (fun c => g c * u c)
      ≤ Real.sqrt ((M * p8Norm u) ^ 2) := Real.sqrt_le_sqrt hsq
    _ = M * p8Norm u := Real.sqrt_sq (mul_nonneg hM (p8Norm_nonneg u))

/-! ### Group 1: Theorem 1 — Sharp Softmax TV Envelope `Φ(α, Δ_z)` & Gated Output Bound -/

private lemma phiBranchF_le_opt {a b α x : ℝ}
    (ha : 1 < a) (hab : a * b = 1) (hα0 : 0 < α) (hα1 : α < 1)
    (hx0 : 0 ≤ x) (hxα : x ≤ α) :
    phiBranchF a b α x ≤
      phiBranchF a b α (min α (max 0 ((Real.sqrt (a * ((1 - α) + α * b)) - ((1 - α) + α * b)) / (a - b)))) := by
  have hb_pos : 0 < b := by nlinarith
  have hb_lt1 : b < 1 := by nlinarith
  have hd_pos : 0 < a - b := by linarith
  set c0 := (1 - α) + α * b
  set d := a - b
  have hc0_pos : 0 < c0 := by dsimp only [c0]; nlinarith
  set u0 := Real.sqrt (a * c0)
  have hu0_pos : 0 < u0 := Real.sqrt_pos.mpr (mul_pos (by linarith) hc0_pos)
  have hu0_sq : u0 ^ 2 = a * c0 := Real.sq_sqrt (mul_pos (by linarith) hc0_pos).le
  set x1 := min α (max 0 ((u0 - c0) / d))
  have hx1_0 : 0 ≤ x1 := le_min hα0.le (le_max_left _ _)
  have hrew : ∀ t : ℝ, 0 ≤ t → phiBranchF a b α t = (a + c0) / d - (c0 + d * t + a * c0 / (c0 + d * t)) / d := by
    intro t ht
    unfold phiBranchF
    change a * t / (c0 + d * t) - t = (a + c0) / d - (c0 + d * t + a * c0 / (c0 + d * t)) / d
    have hden : 0 < c0 + d * t := by nlinarith
    field_simp [hd_pos.ne', hden.ne']; ring
  rw [hrew x hx0, hrew x1 hx1_0]
  suffices hgoal : c0 + d * x1 + a * c0 / (c0 + d * x1) ≤ c0 + d * x + a * c0 / (c0 + d * x) by
    have := div_le_div_of_nonneg_right hgoal hd_pos.le; linarith
  set u := c0 + d * x
  set u1 := c0 + d * x1
  have hu_pos : 0 < u := by dsimp only [u]; nlinarith
  have hu1_pos : 0 < u1 := by dsimp only [u1]; nlinarith
  by_cases hlow : u0 ≤ c0
  · have hx1_eq : x1 = 0 := by
      dsimp only [x1]
      have hneg : (u0 - c0) / d ≤ 0 := div_nonpos_of_nonpos_of_nonneg (by linarith) hd_pos.le
      rw [max_eq_left hneg, min_eq_right hα0.le]
    have hu1_eq : u1 = c0 := by dsimp only [u1]; rw [hx1_eq]; ring
    have hu1_le_u : u1 ≤ u := by rw [hu1_eq]; dsimp only [u]; nlinarith
    have hK_le : a * c0 ≤ u1 * u := by
      rw [← hu0_sq]; nlinarith [hu1_eq, hu1_le_u, hlow]
    exact p8_u_plus_K_div_u_monotone (a * c0) u1 u (by positivity) hu1_pos hu1_le_u hK_le
  · have hlow' : c0 < u0 := lt_of_not_ge hlow
    by_cases hhigh : c0 + d * α ≤ u0
    · have hx1_eq : x1 = α := by
        dsimp only [x1]
        have hge : α ≤ (u0 - c0) / d := (le_div_iff₀ hd_pos).mpr (by linarith)
        rw [max_eq_right (hα0.le.trans hge), min_eq_left hge]
      have hu1_eq : u1 = c0 + d * α := by dsimp only [u1]; rw [hx1_eq]
      have hu_le_u1 : u ≤ u1 := by rw [hu1_eq]; dsimp only [u]; nlinarith
      have hle_K : u * u1 ≤ a * c0 := by
        rw [← hu0_sq]; nlinarith [hu1_eq, hu_le_u1, hhigh]
      exact p8_u_plus_K_div_u_antitone (a * c0) u u1 hu_pos hu_le_u1 hle_K
    · have hhigh' : u0 < c0 + d * α := lt_of_not_ge hhigh
      have hx1_eq : x1 = (u0 - c0) / d := by
        dsimp only [x1]
        have hpos : 0 ≤ (u0 - c0) / d := div_nonneg (by linarith) hd_pos.le
        have hle : (u0 - c0) / d ≤ α := (div_le_iff₀ hd_pos).mpr (by linarith)
        rw [max_eq_right hpos, min_eq_right hle]
      have hu1_eq : u1 = u0 := by
        dsimp only [u1]; rw [hx1_eq]; field_simp [hd_pos.ne']; ring
      rw [hu1_eq]
      have hmin_eq : u0 + a * c0 / u0 = 2 * u0 := by
        rw [← hu0_sq]; field_simp [hu0_pos.ne']; ring
      rw [hmin_eq]
      exact p8_amgm_opt (a * c0) u u0 (by positivity) hu_pos hu0_pos hu0_sq

private lemma phiBranchG_le_opt {a b α y : ℝ}
    (ha : 1 < a) (hab : a * b = 1) (hα0 : 0 < α) (hα1 : α < 1)
    (hy0 : 0 ≤ y) (hyα : y ≤ α) :
    phiBranchG a b α y ≤
      phiBranchG a b α (min α (max 0 (((1 - α) + α * a - Real.sqrt (b * ((1 - α) + α * a))) / (a - b)))) := by
  have hb_pos : 0 < b := by nlinarith
  have hb_lt1 : b < 1 := by nlinarith
  have hd_pos : 0 < a - b := by linarith
  set c1 := (1 - α) + α * a
  set d := a - b
  have hc1_pos : 0 < c1 := by dsimp only [c1]; nlinarith
  have hc1_sub_pos : ∀ t : ℝ, t ≤ α → 0 < c1 - d * t := fun t ht => by
    dsimp only [c1, d]; nlinarith
  set v0 := Real.sqrt (b * c1)
  have hv0_pos : 0 < v0 := Real.sqrt_pos.mpr (mul_pos hb_pos hc1_pos)
  have hv0_sq : v0 ^ 2 = b * c1 := Real.sq_sqrt (mul_pos hb_pos hc1_pos).le
  set y2 := min α (max 0 ((c1 - v0) / d))
  have hy2_α : y2 ≤ α := min_le_left _ _
  have hrew : ∀ t : ℝ, t ≤ α → phiBranchG a b α t = (c1 + b) / d - (c1 - d * t + b * c1 / (c1 - d * t)) / d := by
    intro t ht
    unfold phiBranchG
    change t * (1 - b / (c1 - d * t)) = (c1 + b) / d - (c1 - d * t + b * c1 / (c1 - d * t)) / d
    have hden := hc1_sub_pos t ht
    have hmul : d * (c1 - d * t) ≠ 0 := mul_ne_zero hd_pos.ne' hden.ne'
    apply mul_right_cancel₀ hmul
    have hA : (b / (c1 - d * t)) * (c1 - d * t) = b := div_mul_cancel₀ _ hden.ne'
    have hB : (b * c1 / (c1 - d * t)) * (c1 - d * t) = b * c1 := div_mul_cancel₀ _ hden.ne'
    have hC : ((c1 + b) / d) * d = c1 + b := div_mul_cancel₀ _ hd_pos.ne'
    have hD : ((c1 - d * t + b * c1 / (c1 - d * t)) / d) * d = c1 - d * t + b * c1 / (c1 - d * t) :=
      div_mul_cancel₀ _ hd_pos.ne'
    have hL : t * (1 - b / (c1 - d * t)) * (d * (c1 - d * t)) = t * d * (c1 - d * t - b) := by
      have : t * (1 - b / (c1 - d * t)) * (d * (c1 - d * t)) =
          t * d * ((c1 - d * t) - (b / (c1 - d * t)) * (c1 - d * t)) := by ring
      rw [this, hA]
    have hR : ((c1 + b) / d - (c1 - d * t + b * c1 / (c1 - d * t)) / d) * (d * (c1 - d * t)) =
        (c1 + b) * (c1 - d * t) - ((c1 - d * t) ^ 2 + b * c1) := by
      have h1 : ((c1 + b) / d - (c1 - d * t + b * c1 / (c1 - d * t)) / d) * (d * (c1 - d * t)) =
          (((c1 + b) / d) * d) * (c1 - d * t) -
          (((c1 - d * t + b * c1 / (c1 - d * t)) / d) * d) * (c1 - d * t) := by ring
      rw [h1, hC, hD]
      have h2 : (c1 - d * t + b * c1 / (c1 - d * t)) * (c1 - d * t) =
          (c1 - d * t) ^ 2 + (b * c1 / (c1 - d * t)) * (c1 - d * t) := by ring
      rw [h2, hB]
    rw [hL, hR]; ring
  rw [hrew y hyα, hrew y2 hy2_α]
  suffices hgoal : c1 - d * y2 + b * c1 / (c1 - d * y2) ≤ c1 - d * y + b * c1 / (c1 - d * y) by
    have := div_le_div_of_nonneg_right hgoal hd_pos.le; linarith
  set v := c1 - d * y
  set v2 := c1 - d * y2
  have hv_pos : 0 < v := hc1_sub_pos y hyα
  have hv2_pos : 0 < v2 := hc1_sub_pos y2 hy2_α
  by_cases hlow : c1 ≤ v0
  · have hy2_eq : y2 = 0 := by
      dsimp only [y2]
      have hneg : (c1 - v0) / d ≤ 0 := div_nonpos_of_nonpos_of_nonneg (by linarith) hd_pos.le
      rw [max_eq_left hneg, min_eq_right hα0.le]
    have hv2_eq : v2 = c1 := by dsimp only [v2]; rw [hy2_eq]; ring
    have hv_le_v2 : v ≤ v2 := by rw [hv2_eq]; dsimp only [v]; nlinarith
    have hle_K : v * v2 ≤ b * c1 := by
      rw [← hv0_sq]; nlinarith [hv2_eq, hv_le_v2, hlow]
    exact p8_u_plus_K_div_u_antitone (b * c1) v v2 hv_pos hv_le_v2 hle_K
  · have hlow' : v0 < c1 := lt_of_not_ge hlow
    by_cases hhigh : v0 ≤ c1 - d * α
    · have hy2_eq : y2 = α := by
        dsimp only [y2]
        have hge : α ≤ (c1 - v0) / d := (le_div_iff₀ hd_pos).mpr (by linarith)
        rw [max_eq_right (hα0.le.trans hge), min_eq_left hge]
      have hv2_eq : v2 = c1 - d * α := by dsimp only [v2]; rw [hy2_eq]
      have hv2_le_v : v2 ≤ v := by rw [hv2_eq]; dsimp only [v]; nlinarith
      have hK_le : b * c1 ≤ v2 * v := by
        rw [← hv0_sq]; nlinarith [hv2_eq, hv2_le_v, hhigh]
      exact p8_u_plus_K_div_u_monotone (b * c1) v2 v (by positivity) hv2_pos hv2_le_v hK_le
    · have hhigh' : c1 - d * α < v0 := lt_of_not_ge hhigh
      have hy2_eq : y2 = (c1 - v0) / d := by
        dsimp only [y2]
        have hpos : 0 ≤ (c1 - v0) / d := div_nonneg (by linarith) hd_pos.le
        have hle : (c1 - v0) / d ≤ α := (div_le_iff₀ hd_pos).mpr (by linarith)
        rw [max_eq_right hpos, min_eq_right hle]
      have hv2_eq : v2 = v0 := by
        dsimp only [v2]; rw [hy2_eq]; field_simp [hd_pos.ne']; ring
      rw [hv2_eq]
      have hmin_eq : v0 + b * c1 / v0 = 2 * v0 := by
        rw [← hv0_sq]; field_simp [hv0_pos.ne']; ring
      rw [hmin_eq]
      exact p8_amgm_opt (b * c1) v v0 (by positivity) hv_pos hv0_pos hv0_sq

private lemma phiBranch_le_tanh {a b α t : ℝ}
    (ha : 1 < a) (hab : a * b = 1) (hα0 : 0 < α) (hα1 : α ≤ 1)
    (ht0 : 0 ≤ t) (htα : t ≤ α) :
    phiBranchF a b α t ≤ (a - 1) / (a + 1) ∧ phiBranchG a b α t ≤ (a - 1) / (a + 1) := by
  have hb_pos : 0 < b := by nlinarith
  have hb_lt1 : b < 1 := by nlinarith
  have hd_pos : 0 < a - b := by linarith
  have h1a : 0 < a + 1 := by linarith
  have ha0 : a ≠ 0 := by linarith
  have h1a0 : a + 1 ≠ 0 := h1a.ne'
  constructor
  · have hc0_ge : b ≤ (1 - α) + α * b := by nlinarith
    have hden1 : 0 < b + (a - b) * t := by nlinarith
    have hden2 : 0 < (1 - α) + α * b + (a - b) * t := by linarith
    have hf_le1 : phiBranchF a b α t ≤ (a * t) / (b + (a - b) * t) - t := by
      unfold phiBranchF; dsimp only
      have hdiv := div_le_div_of_nonneg_left (mul_nonneg (by linarith : (0 : ℝ) ≤ a) ht0)
        hden1 (by linarith : b + (a - b) * t ≤ (1 - α) + α * b + (a - b) * t)
      linarith
    have hsq : (a - 1) / (a + 1) - ((a * t) / (b + (a - b) * t) - t) =
        (a - 1) * ((a + 1) * t - 1) ^ 2 / (a * (a + 1) * (b + (a - b) * t)) := by
      field_simp [h1a0, hden1.ne', ha0]
      have hid : a * ((a - 1) * (b + (a - b) * t) - (a + 1) * (a * t - t * (b + (a - b) * t))) -
          (a - 1) * ((a + 1) * t - 1) ^ 2 =
          (a * b - 1) * ((a - 1) + 2 * t - (a + 1) * t ^ 2) := by ring
      rw [hab] at hid; linarith
    have hnn : 0 ≤ (a - 1) * ((a + 1) * t - 1) ^ 2 / (a * (a + 1) * (b + (a - b) * t)) :=
      div_nonneg (mul_nonneg (by linarith) (sq_nonneg _)) (by positivity)
    linarith
  · have hc1_le : (1 - α) + α * a ≤ a := by nlinarith
    have hden1 : 0 < (1 - α) + α * a - (a - b) * t := by nlinarith
    have hden2 : 0 < a - (a - b) * t := by linarith
    have hg_le1 : phiBranchG a b α t ≤ t * (1 - b / (a - (a - b) * t)) := by
      unfold phiBranchG; dsimp only
      have hdiv : b / (a - (a - b) * t) ≤ b / ((1 - α) + α * a - (a - b) * t) :=
        div_le_div_of_nonneg_left hb_pos.le hden1 (by linarith)
      nlinarith
    have hsq : (a - 1) / (a + 1) - t * (1 - b / (a - (a - b) * t)) =
        (a - 1) * ((a + 1) * t - a) ^ 2 / (a * (a + 1) * (a - (a - b) * t)) := by
      have hmul : a * (a + 1) * (a - (a - b) * t) ≠ 0 := by positivity
      apply mul_right_cancel₀ hmul
      have hA : ((a - 1) / (a + 1)) * (a + 1) = a - 1 := div_mul_cancel₀ _ h1a0
      have hB : (b / (a - (a - b) * t)) * (a - (a - b) * t) = b := div_mul_cancel₀ _ hden2.ne'
      have hC : ((a - 1) * ((a + 1) * t - a) ^ 2 / (a * (a + 1) * (a - (a - b) * t))) *
          (a * (a + 1) * (a - (a - b) * t)) = (a - 1) * ((a + 1) * t - a) ^ 2 :=
        div_mul_cancel₀ _ hmul
      have hL : ((a - 1) / (a + 1) - t * (1 - b / (a - (a - b) * t))) *
          (a * (a + 1) * (a - (a - b) * t)) =
          a * ((a - 1) * (a - (a - b) * t) - (a + 1) * (t * (a - (a - b) * t - b))) := by
        have h1 : ((a - 1) / (a + 1) - t * (1 - b / (a - (a - b) * t))) *
            (a * (a + 1) * (a - (a - b) * t)) =
            (((a - 1) / (a + 1)) * (a + 1)) * (a * (a - (a - b) * t)) -
            a * (a + 1) * t * ((a - (a - b) * t) - (b / (a - (a - b) * t)) * (a - (a - b) * t)) := by ring
        rw [h1, hA, hB]; ring
      rw [hL, hC]
      have hid : a * ((a - 1) * (a - (a - b) * t) - (a + 1) * (t * (a - (a - b) * t - b))) -
          (a - 1) * ((a + 1) * t - a) ^ 2 =
          (a * b - 1) * (2 * a * t - (a + 1) * t ^ 2) := by ring
      rw [hab] at hid; linarith
    have hnn : 0 ≤ (a - 1) * ((a + 1) * t - a) ^ 2 / (a * (a + 1) * (a - (a - b) * t)) :=
      div_nonneg (mul_nonneg (by linarith) (sq_nonneg _)) (by positivity)
    linarith

private lemma phiEnvelope_of_nonpos {α Δ : ℝ} (h : α ≤ 0 ∨ Δ ≤ 0) :
    phiEnvelope α Δ = 0 := by
  unfold phiEnvelope; simp [h]

private lemma phiEnvelope_of_ge_one {α Δ : ℝ} (hα : 0 < α) (hΔ : 0 < Δ) (h1 : 1 ≤ α) :
    phiEnvelope α Δ = Real.tanh (Δ / 2) := by
  unfold phiEnvelope
  have hc1 : ¬(α ≤ 0 ∨ Δ ≤ 0) := by rintro (h | h) <;> linarith
  simp [hc1, h1]

private lemma phiEnvelope_of_interior {α Δ : ℝ} (hα : 0 < α) (hα1 : α < 1) (hΔ : 0 < Δ) :
    phiEnvelope α Δ =
      max (phiBranchF (Real.exp Δ) (Real.exp (-Δ)) α (phiX1Star α Δ))
          (phiBranchG (Real.exp Δ) (Real.exp (-Δ)) α (phiY2Star α Δ)) := by
  unfold phiEnvelope
  have hc1 : ¬(α ≤ 0 ∨ Δ ≤ 0) := by rintro (h | h) <;> linarith
  have hc2 : ¬(1 ≤ α) := by linarith
  simp [hc1, hc2]

theorem phi_envelope_boundary_and_monotone (α₁ α₂ Δ : ℝ)
    (hα1 : 0 ≤ α₁) (h12 : α₁ ≤ α₂) (hα2 : α₂ ≤ 1) (hΔ : 0 ≤ Δ) :
    phiEnvelope 0 Δ = 0 ∧
    phiEnvelope α₁ 0 = 0 ∧
    phiEnvelope 1 Δ = Real.tanh (Δ / 2) ∧
    phiEnvelope α₁ Δ ≤ phiEnvelope α₂ Δ := by
  have h0 : phiEnvelope 0 Δ = 0 := phiEnvelope_of_nonpos (Or.inl le_rfl)
  have hΔ0 : phiEnvelope α₁ 0 = 0 := phiEnvelope_of_nonpos (Or.inr le_rfl)
  have h1 : phiEnvelope 1 Δ = Real.tanh (Δ / 2) := by
    by_cases hΔz : Δ ≤ 0
    · have hEq : Δ = 0 := le_antisymm hΔz hΔ
      rw [hEq, phiEnvelope_of_nonpos (Or.inr le_rfl)]; simp [Real.tanh_eq_sinh_div_cosh]
    · exact phiEnvelope_of_ge_one (by norm_num) (not_le.mp hΔz) le_rfl
  refine ⟨h0, hΔ0, h1, ?_⟩
  by_cases hΔz : Δ ≤ 0
  · have hEq : Δ = 0 := le_antisymm hΔz hΔ
    subst hEq
    rw [phiEnvelope_of_nonpos (Or.inr le_rfl), phiEnvelope_of_nonpos (Or.inr le_rfl)]
  have hΔ_pos : 0 < Δ := not_le.mp hΔz
  have ha : 1 < Real.exp Δ := Real.one_lt_exp_iff.mpr hΔ_pos
  have hab : Real.exp Δ * Real.exp (-Δ) = 1 := by rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
  have htanh_eq : Real.tanh (Δ / 2) = (Real.exp Δ - 1) / (Real.exp Δ + 1) := by
    rw [p8_tanh_eq_exp_ratio, show 2 * (Δ / 2) = Δ by ring]
  have hphi_nn : ∀ α : ℝ, 0 ≤ α → α ≤ 1 → 0 ≤ phiEnvelope α Δ := by
    intro α _ _
    by_cases hαz : α ≤ 0
    · rw [phiEnvelope_of_nonpos (Or.inl hαz)]
    · by_cases hαone : 1 ≤ α
      · rw [phiEnvelope_of_ge_one (not_le.mp hαz) hΔ_pos hαone, htanh_eq]
        exact div_nonneg (by linarith) (by linarith)
      · rw [phiEnvelope_of_interior (not_le.mp hαz) (not_le.mp hαone) hΔ_pos]
        have hF0 : phiBranchF (Real.exp Δ) (Real.exp (-Δ)) α 0 = 0 := by
          unfold phiBranchF; simp
        have hle := phiBranchF_le_opt ha hab (not_le.mp hαz) (not_le.mp hαone) le_rfl (not_le.mp hαz).le
        rw [hF0] at hle
        exact hle.trans (le_max_left _ _)
  by_cases hα1z : α₁ ≤ 0
  · have hEq : α₁ = 0 := le_antisymm hα1z hα1
    rw [hEq, h0]; exact hphi_nn α₂ (hα1.trans h12) hα2
  have hα1_pos : 0 < α₁ := not_le.mp hα1z
  have hα2_pos : 0 < α₂ := lt_of_lt_of_le hα1_pos h12
  by_cases hα1_one : 1 ≤ α₁
  · have heq : α₁ = α₂ := le_antisymm h12 (hα2.trans hα1_one)
    rw [heq]
  have hα1_lt1 : α₁ < 1 := not_le.mp hα1_one
  by_cases hα2_one : 1 ≤ α₂
  · have heq2 : α₂ = 1 := le_antisymm hα2 hα2_one
    rw [heq2, h1, htanh_eq, phiEnvelope_of_interior hα1_pos hα1_lt1 hΔ_pos]
    exact max_le
      (phiBranch_le_tanh ha hab hα1_pos hα1_lt1.le (le_min hα1_pos.le (le_max_left _ _)) (min_le_left _ _)).1
      (phiBranch_le_tanh ha hab hα1_pos hα1_lt1.le (le_min hα1_pos.le (le_max_left _ _)) (min_le_left _ _)).2
  have hα2_lt1 : α₂ < 1 := not_le.mp hα2_one
  rw [phiEnvelope_of_interior hα1_pos hα1_lt1 hΔ_pos, phiEnvelope_of_interior hα2_pos hα2_lt1 hΔ_pos]
  dsimp only [phiX1Star, phiY2Star]
  set a := Real.exp Δ
  set b := Real.exp (-Δ)
  have hb_pos : 0 < b := Real.exp_pos _
  have hb_lt1 : b < 1 := by nlinarith
  have hd_pos : 0 < a - b := by linarith
  set x1 := min α₁ (max 0 ((Real.sqrt (a * ((1 - α₁) + α₁ * b)) - ((1 - α₁) + α₁ * b)) / (a - b)))
  set y1 := min α₁ (max 0 (((1 - α₁) + α₁ * a - Real.sqrt (b * ((1 - α₁) + α₁ * a))) / (a - b)))
  have hx1_0 : 0 ≤ x1 := le_min hα1_pos.le (le_max_left _ _)
  have hx1_1 : x1 ≤ α₁ := min_le_left _ _
  have hy1_0 : 0 ≤ y1 := le_min hα1_pos.le (le_max_left _ _)
  have hy1_1 : y1 ≤ α₁ := min_le_left _ _
  have hF_mono : phiBranchF a b α₁ x1 ≤ phiBranchF a b α₂ x1 := by
    unfold phiBranchF; dsimp only
    have hden2 : 0 < (1 - α₂) + α₂ * b + (a - b) * x1 := by
      have h1 : 0 < (1 - α₂) + α₂ * b := by nlinarith
      have h2 : 0 ≤ (a - b) * x1 := mul_nonneg hd_pos.le hx1_0
      linarith
    have hden_le : (1 - α₂) + α₂ * b + (a - b) * x1 ≤ (1 - α₁) + α₁ * b + (a - b) * x1 := by nlinarith
    have hdiv := div_le_div_of_nonneg_left (mul_nonneg (by linarith : (0 : ℝ) ≤ a) hx1_0) hden2 hden_le
    linarith
  have hG_mono : phiBranchG a b α₁ y1 ≤ phiBranchG a b α₂ y1 := by
    unfold phiBranchG; dsimp only
    have hden1 : 0 < (1 - α₁) + α₁ * a - (a - b) * y1 := by
      have h1 : (1 - α₁) + α₁ * b ≤ (1 - α₁) + α₁ * a - (a - b) * y1 := by nlinarith
      nlinarith
    have hden_le : (1 - α₁) + α₁ * a - (a - b) * y1 ≤ (1 - α₂) + α₂ * a - (a - b) * y1 := by nlinarith
    have hdiv := div_le_div_of_nonneg_left hb_pos.le hden1 hden_le
    nlinarith
  exact max_le
    ((hF_mono.trans (phiBranchF_le_opt ha hab hα2_pos hα2_lt1 hx1_0 (hx1_1.trans h12))).trans (le_max_left _ _))
    ((hG_mono.trans (phiBranchG_le_opt ha hab hα2_pos hα2_lt1 hy1_0 (hy1_1.trans h12))).trans (le_max_right _ _))

theorem softmax_subset_tv_le_phi_envelope {V : ℕ} [NeZero V]
    (S : Finset (Fin V)) (z Δz : Fin V → ℝ) (Δ : ℝ) (hΔ : 0 ≤ Δ)
    (hzero : ∀ j : Fin V, j ∉ S → Δz j = 0)
    (hbound : ∀ j : Fin V, j ∈ S → |Δz j| ≤ Δ) :
    p8TVDist (p8Softmax (fun j => z j + Δz j)) (p8Softmax z) ≤
      phiEnvelope (∑ j ∈ S, p8Softmax z j) Δ := by
  set p := p8Softmax z
  set q := p8Softmax (fun j => z j + Δz j)
  set α := ∑ j ∈ S, p j
  have hZp_pos : 0 < ∑ i : Fin V, Real.exp (z i) :=
    Finset.sum_pos (fun _ _ => Real.exp_pos _) Finset.univ_nonempty
  have hp_pos : ∀ j : Fin V, 0 < p j := fun j => div_pos (Real.exp_pos _) hZp_pos
  have hp_sum : ∑ j : Fin V, p j = 1 := by
    dsimp only [p, p8Softmax]; rw [← p8_sum_div, div_self hZp_pos.ne']
  have hα_nn : 0 ≤ α := Finset.sum_nonneg fun j _ => (hp_pos j).le
  have hα_le1 : α ≤ 1 := by
    rw [← hp_sum]; exact Finset.sum_le_univ_sum_of_nonneg fun j => (hp_pos j).le
  by_cases hΔ0 : Δ = 0
  · subst hΔ0
    have hΔz0 : ∀ j : Fin V, Δz j = 0 := by
      intro j
      by_cases hj : j ∈ S
      · exact abs_nonpos_iff.mp (hbound j hj)
      · exact hzero j hj
    have hqp : q = p := by
      dsimp only [q, p]; congr 1; ext j; rw [hΔz0 j, add_zero]
    rw [hqp]
    have htv0 : p8TVDist p p = 0 := by simp [p8TVDist]
    rw [htv0, phiEnvelope_of_nonpos (Or.inr le_rfl)]
  have hΔ_pos : 0 < Δ := lt_of_le_of_ne hΔ (Ne.symm hΔ0)
  by_cases hS_empty : S = ∅
  · subst hS_empty
    have hΔz0 : ∀ j : Fin V, Δz j = 0 := fun j => hzero j (Finset.notMem_empty j)
    have hqp : q = p := by
      dsimp only [q, p]; congr 1; ext j; rw [hΔz0 j, add_zero]
    rw [hqp]
    have htv0 : p8TVDist p p = 0 := by simp [p8TVDist]
    have hα0 : α = 0 := by simp [α]
    rw [htv0, hα0, phiEnvelope_of_nonpos (Or.inl le_rfl)]
  have hS_ne : S.Nonempty := Finset.nonempty_iff_ne_empty.mpr hS_empty
  have hα_pos : 0 < α := Finset.sum_pos (fun j _ => hp_pos j) hS_ne
  set a := Real.exp Δ
  set b := Real.exp (-Δ)
  set d := a - b
  have ha : 1 < a := Real.one_lt_exp_iff.mpr hΔ_pos
  have hab : a * b = 1 := by dsimp only [a, b]; rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
  have hb_pos : 0 < b := Real.exp_pos _
  have hb_lt1 : b < 1 := by nlinarith
  have hd_pos : 0 < d := by dsimp only [d]; linarith
  set c : Fin V → ℝ := fun j => Real.exp (Δz j)
  set Z' := ∑ j : Fin V, p j * c j
  have hc_pos : ∀ j, 0 < c j := fun j => Real.exp_pos _
  have hc_bounds : ∀ j ∈ S, b ≤ c j ∧ c j ≤ a := fun j hj =>
    ⟨Real.exp_le_exp.mpr (abs_le.mp (hbound j hj)).1,
     Real.exp_le_exp.mpr (abs_le.mp (hbound j hj)).2⟩
  have hc_out : ∀ j, j ∉ S → c j = 1 := fun j hj => by
    dsimp only [c]; rw [hzero j hj, Real.exp_zero]
  have hZ'_pos : 0 < Z' := Finset.sum_pos (fun j _ => mul_pos (hp_pos j) (hc_pos j)) Finset.univ_nonempty
  have hq_eq : ∀ j : Fin V, q j = p j * c j / Z' := by
    intro j
    have hrel : ∀ i : Fin V, Real.exp (z i + Δz i) = (∑ k : Fin V, Real.exp (z k)) * (p i * c i) := by
      intro i; dsimp only [p, p8Softmax, c]; rw [Real.exp_add]; field_simp [hZp_pos.ne']
    dsimp only [q, p8Softmax]
    rw [hrel j]
    have hsum : ∑ i : Fin V, Real.exp (z i + Δz i) = (∑ k : Fin V, Real.exp (z k)) * Z' := by
      dsimp only [Z']; rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => hrel i
    rw [hsum]; field_simp [hZp_pos.ne', hZ'_pos.ne']
  set wp : Fin V → ℝ := fun j => p j * (c j - b) / d
  set wm : Fin V → ℝ := fun j => p j * (a - c j) / d
  set αp := ∑ j ∈ S, wp j
  set αm := ∑ j ∈ S, wm j
  have hwp_nn : ∀ j ∈ S, 0 ≤ wp j := fun j hj =>
    div_nonneg (mul_nonneg (hp_pos j).le (sub_nonneg.mpr (hc_bounds j hj).1)) hd_pos.le
  have hwm_nn : ∀ j ∈ S, 0 ≤ wm j := fun j hj =>
    div_nonneg (mul_nonneg (hp_pos j).le (sub_nonneg.mpr (hc_bounds j hj).2)) hd_pos.le
  have hαp_nn : 0 ≤ αp := Finset.sum_nonneg hwp_nn
  have hαm_nn : 0 ≤ αm := Finset.sum_nonneg hwm_nn
  have hab_ne : a - b ≠ 0 := hd_pos.ne'
  have hα_sum : αp + αm = α := by
    dsimp only [αp, αm, α, wp, wm]
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    dsimp only [d]; field_simp [hab_ne]; ring
  have hαp_le : αp ≤ α := by linarith
  have hαm_le : αm ≤ α := by linarith
  have hZ'_split : Z' = (1 - α) + a * αp + b * αm := by
    have hsplit_univ := Finset.sum_add_sum_compl S (fun j => p j * c j)
    have hout : ∑ j ∈ Sᶜ, p j * c j = 1 - α := by
      have h1 : ∑ j ∈ Sᶜ, p j * c j = ∑ j ∈ Sᶜ, p j :=
        Finset.sum_congr rfl fun j hj => by rw [hc_out j (Finset.mem_compl.mp hj), mul_one]
      rw [h1]
      have h2 := Finset.sum_add_sum_compl S p
      linarith
    have hin : ∑ j ∈ S, p j * c j = a * αp + b * αm := by
      dsimp only [αp, αm, wp, wm]
      rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun j _ => ?_
      dsimp only [d]; field_simp [hab_ne]; ring
    dsimp only [Z']; linarith
  have hZ'_ge_b : b ≤ Z' := by rw [hZ'_split]; nlinarith
  have hZ'_le_a : Z' ≤ a := by rw [hZ'_split]; nlinarith
  have htv_le_2pt : p8TVDist q p ≤
      (1 / 2 : ℝ) * (αp * |a / Z' - 1| + αm * |b / Z' - 1| + (1 - α) * |1 / Z' - 1|) := by
    unfold p8TVDist
    refine mul_le_mul_of_nonneg_left ?_ (by norm_num)
    rw [← Finset.sum_add_sum_compl S (fun j => |q j - p j|)]
    have hS_le : ∑ j ∈ S, |q j - p j| ≤ αp * |a / Z' - 1| + αm * |b / Z' - 1| := by
      dsimp only [αp, αm]
      rw [Finset.sum_mul, Finset.sum_mul, ← Finset.sum_add_distrib]
      refine Finset.sum_le_sum fun j hj => ?_
      have hlin : q j - p j = wp j * (a / Z' - 1) + wm j * (b / Z' - 1) := by
        rw [hq_eq j]; dsimp only [wp, wm, d]; field_simp [hab_ne, hZ'_pos.ne']; ring
      rw [hlin]
      calc |wp j * (a / Z' - 1) + wm j * (b / Z' - 1)|
          ≤ |wp j * (a / Z' - 1)| + |wm j * (b / Z' - 1)| := abs_add_le _ _
        _ = wp j * |a / Z' - 1| + wm j * |b / Z' - 1| := by
            rw [abs_mul, abs_mul, abs_of_nonneg (hwp_nn j hj), abs_of_nonneg (hwm_nn j hj)]
    have hSc_eq : ∑ j ∈ Sᶜ, |q j - p j| = (1 - α) * |1 / Z' - 1| := by
      have hpt : ∀ j ∈ Sᶜ, |q j - p j| = p j * |1 / Z' - 1| := fun j hj => by
        rw [hq_eq j, hc_out j (Finset.mem_compl.mp hj), mul_one]
        have h1 : p j / Z' - p j = p j * (1 / Z' - 1) := by ring
        rw [h1, abs_mul, abs_of_nonneg (hp_pos j).le]
      rw [Finset.sum_congr rfl hpt, ← Finset.sum_mul]
      have h2 := Finset.sum_add_sum_compl S p
      have hSc_sum : ∑ j ∈ Sᶜ, p j = 1 - α := by linarith
      rw [hSc_sum]
    linarith
  have h2pt_le_max :
      (1 / 2 : ℝ) * (αp * |a / Z' - 1| + αm * |b / Z' - 1| + (1 - α) * |1 / Z' - 1|) ≤
        max (phiBranchF a b α αp) (phiBranchG a b α αm) := by
    have haZ : 0 ≤ a / Z' - 1 := by rw [sub_nonneg, one_le_div hZ'_pos]; exact hZ'_le_a
    have hbZ : b / Z' - 1 ≤ 0 := by rw [sub_nonpos, div_le_one hZ'_pos]; exact hZ'_ge_b
    rw [abs_of_nonneg haZ, abs_of_nonpos hbZ]
    by_cases hZ1 : 1 ≤ Z'
    · have h1Z : 1 / Z' - 1 ≤ 0 := by rw [sub_nonpos, div_le_one hZ'_pos]; exact hZ1
      rw [abs_of_nonpos h1Z]
      have hZ_c0 : Z' = (1 - α) + α * b + (a - b) * αp := by
        rw [hZ'_split]; nlinarith [hα_sum]
      have heq : (1 / 2 : ℝ) * (αp * (a / Z' - 1) + αm * -(b / Z' - 1) + (1 - α) * -(1 / Z' - 1)) =
          phiBranchF a b α αp := by
        unfold phiBranchF; dsimp only
        rw [← hZ_c0]
        have hsum_Z : αp * a + αm * b + (1 - α) = Z' := by linarith [hZ'_split]
        have hZmul : αp * Z' + αm * Z' = α * Z' := by rw [← add_mul, hα_sum]
        field_simp [hZ'_pos.ne']
        linarith [hsum_Z, hZmul]
      rw [heq]; exact le_max_left _ _
    · have hZ1' : Z' ≤ 1 := le_of_not_ge hZ1
      have h1Z : 0 ≤ 1 / Z' - 1 := by rw [sub_nonneg, one_le_div hZ'_pos]; exact hZ1'
      rw [abs_of_nonneg h1Z]
      have hZ_c1 : Z' = (1 - α) + α * a - (a - b) * αm := by
        rw [hZ'_split]; nlinarith [hα_sum]
      have heq : (1 / 2 : ℝ) * (αp * (a / Z' - 1) + αm * -(b / Z' - 1) + (1 - α) * (1 / Z' - 1)) =
          phiBranchG a b α αm := by
        unfold phiBranchG; dsimp only
        rw [← hZ_c1]
        have hsum_Z : αp * a + αm * b + (1 - α) = Z' := by linarith [hZ'_split]
        have hZmul : αp * Z' + αm * Z' = α * Z' := by rw [← add_mul, hα_sum]
        field_simp [hZ'_pos.ne']
        linarith [hsum_Z, hZmul]
      rw [heq]; exact le_max_right _ _
  have hmax_le_phi : max (phiBranchF a b α αp) (phiBranchG a b α αm) ≤ phiEnvelope α Δ := by
    by_cases hαone : 1 ≤ α
    · rw [phiEnvelope_of_ge_one hα_pos hΔ_pos hαone]
      have htanh : Real.tanh (Δ / 2) = (a - 1) / (a + 1) := by
        rw [p8_tanh_eq_exp_ratio, show 2 * (Δ / 2) = Δ by ring]
      rw [htanh]
      exact max_le
        (phiBranch_le_tanh ha hab hα_pos hα_le1 hαp_nn hαp_le).1
        (phiBranch_le_tanh ha hab hα_pos hα_le1 hαm_nn hαm_le).2
    · have hα_lt1 : α < 1 := not_le.mp hαone
      rw [phiEnvelope_of_interior hα_pos hα_lt1 hΔ_pos]; dsimp only [phiX1Star, phiY2Star]
      exact max_le
        ((phiBranchF_le_opt ha hab hα_pos hα_lt1 hαp_nn hαp_le).trans (le_max_left _ _))
        ((phiBranchG_le_opt ha hab hα_pos hα_lt1 hαm_nn hαm_le).trans (le_max_right _ _))
  exact (htv_le_2pt.trans h2pt_le_max).trans hmax_le_phi

private lemma phiBranchG_lt_phiBranchF_interior {α Δ : ℝ}
    (hα0 : 0 < α) (hα1 : α < 1) (hΔ : 0 < Δ) :
    phiBranchG (Real.exp Δ) (Real.exp (-Δ)) α (phiY2Star α Δ) <
      phiBranchF (Real.exp Δ) (Real.exp (-Δ)) α (phiX1Star α Δ) := by
  set a := Real.exp Δ
  set b := Real.exp (-Δ)
  set d := a - b
  set c0 := (1 - α) + α * b
  set c1 := (1 - α) + α * a
  have ha : 1 < a := Real.one_lt_exp_iff.mpr hΔ
  have hab : a * b = 1 := by dsimp only [a, b]; rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
  have hb_pos : 0 < b := Real.exp_pos _
  have hb_lt1 : b < 1 := by nlinarith
  have hd_pos : 0 < d := by dsimp only [d]; linarith
  have hc0_pos : 0 < c0 := by dsimp only [c0]; nlinarith
  have hc0_lt1 : c0 < 1 := by dsimp only [c0]; nlinarith
  have hc1_gt1 : 1 < c1 := by dsimp only [c1]; nlinarith
  have hc1_pos : 0 < c1 := by linarith
  have hD_pos : 0 < (a - 1) * (1 - b) := mul_pos (by linarith) (by linarith)
  have hD_eq : a + b - 2 = (a - 1) * (1 - b) := by nlinarith [hab]
  have hc0c1_eq : c0 * c1 = 1 + α * (1 - α) * ((a - 1) * (1 - b)) := by
    dsimp only [c0, c1]; nlinarith [hab]
  have hc0c1_gt1 : 1 < c0 * c1 := by
    have hprod : 0 < α * (1 - α) * ((a - 1) * (1 - b)) :=
      mul_pos (mul_pos hα0 (by linarith)) hD_pos
    linarith [hc0c1_eq, hprod]
  have hc0_plus_c1 : c0 + c1 = 2 + α * ((a - 1) * (1 - b)) := by
    dsimp only [c0, c1]; linarith [hD_eq]
  have hc0_add_dα : c0 + d * α = c1 := by dsimp only [c0, c1, d]; ring
  have hc1_sub_dα : c1 - d * α = c0 := by dsimp only [c0, c1, d]; ring
  set u0 := Real.sqrt (a * c0)
  set v0 := Real.sqrt (b * c1)
  have hu0_pos : 0 < u0 := Real.sqrt_pos.mpr (mul_pos (by linarith) hc0_pos)
  have hv0_pos : 0 < v0 := Real.sqrt_pos.mpr (mul_pos hb_pos hc1_pos)
  have hu0_sq : u0 ^ 2 = a * c0 := Real.sq_sqrt (mul_pos (by linarith) hc0_pos).le
  have hv0_sq : v0 ^ 2 = b * c1 := Real.sq_sqrt (mul_pos hb_pos hc1_pos).le
  by_cases hsat : c1 ^ 2 ≤ a * c0
  · -- Case 1: x1* = α, which also forces y2* = α since c0 * c1 > 1.
    have hu0_ge_c1 : c1 ≤ u0 := by
      have : c1 ^ 2 ≤ u0 ^ 2 := by rw [hu0_sq]; exact hsat
      nlinarith
    have hx1_eq : phiX1Star α Δ = α := by
      unfold phiX1Star; dsimp only
      change min α (max 0 ((u0 - c0) / d)) = α
      have hge : α ≤ (u0 - c0) / d := (le_div_iff₀ hd_pos).mpr (by linarith [hc0_add_dα])
      rw [max_eq_right (hα0.le.trans hge), min_eq_left hge]
    have hbc1_lt : b * c1 < c0 ^ 2 := by
      have hac0_pos : 0 < a * c0 := mul_pos (by linarith) hc0_pos
      have h1 : c1 ^ 2 < (a * c0) * (c0 * c1) :=
        lt_of_le_of_lt hsat (lt_mul_of_one_lt_right hac0_pos hc0c1_gt1)
      have h2 : c1 * c1 < (a * c0 ^ 2) * c1 := by linarith [show c1 ^ 2 = c1 * c1 by ring,
        show (a * c0) * (c0 * c1) = (a * c0 ^ 2) * c1 by ring]
      have hmul : c1 < a * c0 ^ 2 := lt_of_mul_lt_mul_right h2 hc1_pos.le
      have hbmul : b * c1 < b * (a * c0 ^ 2) := mul_lt_mul_of_pos_left hmul hb_pos
      have hba : b * (a * c0 ^ 2) = c0 ^ 2 := by
        calc b * (a * c0 ^ 2) = (a * b) * c0 ^ 2 := by ring
          _ = c0 ^ 2 := by rw [hab, one_mul]
      linarith
    have hv0_lt_c0 : v0 < c0 := by
      have : v0 ^ 2 < c0 ^ 2 := by rw [hv0_sq]; exact hbc1_lt
      nlinarith
    have hy2_eq : phiY2Star α Δ = α := by
      unfold phiY2Star; dsimp only
      change min α (max 0 ((c1 - v0) / d)) = α
      have hge : α ≤ (c1 - v0) / d := (le_div_iff₀ hd_pos).mpr (by linarith [hc1_sub_dα])
      rw [max_eq_right (hα0.le.trans hge), min_eq_left hge]
    rw [hx1_eq, hy2_eq]
    have hfα : phiBranchF a b α α = α * (1 - α) * (a - 1) / c1 := by
      unfold phiBranchF; dsimp only
      change a * α / (c0 + d * α) - α = α * (1 - α) * (a - 1) / c1
      rw [hc0_add_dα]
      field_simp [hc1_pos.ne']
      dsimp only [c1]; ring
    have hgα : phiBranchG a b α α = α * (1 - α) * (a - 1) / (a * c0) := by
      unfold phiBranchG; dsimp only
      change α * (1 - b / (c1 - d * α)) = α * (1 - α) * (a - 1) / (a * c0)
      rw [hc1_sub_dα]
      have ha_ne : a ≠ 0 := by linarith
      field_simp [hc0_pos.ne', ha_ne]
      have hid : α * (c0 - b) * a - α * (1 - α) * (a - 1) = -α * (1 - α) * (a * b - 1) := by
        dsimp only [c0]; ring
      rw [hab] at hid; linarith
    rw [hfα, hgα]
    have hnum_pos : 0 < α * (1 - α) * (a - 1) := by positivity
    have hc1_lt_sq : c1 < c1 ^ 2 := by
      have h : c1 * 1 < c1 * c1 := mul_lt_mul_of_pos_left hc1_gt1 hc1_pos
      linarith [show c1 ^ 2 = c1 * c1 by ring]
    have hc1_lt_ac0 : c1 < a * c0 := lt_of_lt_of_le hc1_lt_sq hsat
    exact div_lt_div_of_pos_left hnum_pos hc1_pos hc1_lt_ac0
  · -- Case 2: a * c0 < c1^2, so x1* is strictly interior.
    have hnsat : a * c0 < c1 ^ 2 := lt_of_not_ge hsat
    have hu0_lt_c1 : u0 < c1 :=
      lt_of_pow_lt_pow_left₀ 2 hc1_pos.le (by rw [hu0_sq]; exact hnsat)
    have hc0_lt_u0 : c0 < u0 :=
      lt_of_pow_lt_pow_left₀ 2 hu0_pos.le
        (by rw [hu0_sq, sq]; exact mul_lt_mul_of_pos_right (by linarith) hc0_pos)
    have hx1_eq : phiX1Star α Δ = (u0 - c0) / d := by
      unfold phiX1Star; dsimp only
      change min α (max 0 ((u0 - c0) / d)) = (u0 - c0) / d
      have hpos : 0 ≤ (u0 - c0) / d := div_nonneg (by linarith) hd_pos.le
      have hle : (u0 - c0) / d ≤ α := (div_le_iff₀ hd_pos).mpr (by linarith [hc0_add_dα])
      rw [max_eq_right hpos, min_eq_right hle]
    have hf_val : phiBranchF a b α (phiX1Star α Δ) = (a + c0 - 2 * u0) / d := by
      rw [hx1_eq]; unfold phiBranchF; dsimp only
      change a * ((u0 - c0) / d) / (c0 + d * ((u0 - c0) / d)) - (u0 - c0) / d = (a + c0 - 2 * u0) / d
      have hden : c0 + d * ((u0 - c0) / d) = u0 := by field_simp [hd_pos.ne']; ring
      rw [hden]
      field_simp [hd_pos.ne', hu0_pos.ne']
      have hid : a * (u0 - c0) - (u0 - c0) * u0 - (a + c0 - 2 * u0) * u0 = u0 ^ 2 - a * c0 := by ring
      rw [hu0_sq] at hid; linarith
    have hy2_le : phiY2Star α Δ ≤ α := by
      unfold phiY2Star; dsimp only; exact min_le_left _ _
    set y2 := phiY2Star α Δ
    set v := c1 - d * y2
    have hv_pos : 0 < v := by
      have hle : d * y2 ≤ d * α := mul_le_mul_of_nonneg_left hy2_le hd_pos.le
      dsimp only [v]; linarith [hc1_sub_dα]
    have hg_rew : phiBranchG a b α y2 = (c1 + b) / d - (v + b * c1 / v) / d := by
      unfold phiBranchG; dsimp only
      change y2 * (1 - b / v) = (c1 + b) / d - (v + b * c1 / v) / d
      have hv_eq : d * y2 = c1 - v := by dsimp only [v]; ring
      field_simp [hd_pos.ne', hv_pos.ne']
      have hid : y2 * (v - b) * d - ((c1 + b) * v - (v ^ 2 + b * c1)) =
          (d * y2 - (c1 - v)) * (v - b) := by ring
      rw [hv_eq] at hid; linarith
    have hamgm : 2 * v0 ≤ v + b * c1 / v :=
      p8_amgm_opt (b * c1) v v0 (mul_pos hb_pos hc1_pos) hv_pos hv0_pos hv0_sq
    have hg_ub : phiBranchG a b α y2 ≤ (c1 + b - 2 * v0) / d := by
      rw [hg_rew, sub_div]
      have hdiv := div_le_div_of_nonneg_right hamgm hd_pos.le
      linarith
    -- Now prove (c1 + b - 2 * v0) < (a + c0 - 2 * u0) via (√c1 - √b)^2 < (√a - √c0)^2.
    have hsq_f : (Real.sqrt a - Real.sqrt c0) ^ 2 = a + c0 - 2 * u0 := by
      have h1 : Real.sqrt a * Real.sqrt c0 = u0 := by
        dsimp only [u0]; rw [← Real.sqrt_mul (by linarith)]
      have h2 : Real.sqrt a ^ 2 = a := Real.sq_sqrt (by linarith)
      have h3 : Real.sqrt c0 ^ 2 = c0 := Real.sq_sqrt hc0_pos.le
      rw [sub_sq, h2, h3, mul_assoc, h1]; ring
    have hsq_g : (Real.sqrt c1 - Real.sqrt b) ^ 2 = c1 + b - 2 * v0 := by
      have h1 : Real.sqrt b * Real.sqrt c1 = v0 := by
        dsimp only [v0]; rw [← Real.sqrt_mul hb_pos.le]
      have h2 : Real.sqrt c1 ^ 2 = c1 := Real.sq_sqrt hc1_pos.le
      have h3 : Real.sqrt b ^ 2 = b := Real.sq_sqrt hb_pos.le
      have h1' : Real.sqrt c1 * Real.sqrt b = v0 := by linarith
      rw [sub_sq, h2, h3, mul_assoc, h1']; ring
    have hrt_a_b : Real.sqrt a * Real.sqrt b = 1 := by
      rw [← Real.sqrt_mul (by linarith), hab, Real.sqrt_one]
    have hrt_c0c1 : Real.sqrt c0 * Real.sqrt c1 = Real.sqrt (c0 * c1) := by
      rw [← Real.sqrt_mul hc0_pos.le]
    have hsum_lt : Real.sqrt c0 + Real.sqrt c1 < Real.sqrt a + Real.sqrt b := by
      set D := (a - 1) * (1 - b)
      have hinner : 2 * Real.sqrt (c0 * c1) < 2 + (1 - α) * D := by
        have hsq_lt : (2 * Real.sqrt (c0 * c1)) ^ 2 < (2 + (1 - α) * D) ^ 2 := by
          have hL : (2 * Real.sqrt (c0 * c1)) ^ 2 = 4 * (c0 * c1) := by
            rw [mul_pow, Real.sq_sqrt (mul_pos hc0_pos hc1_pos).le]; ring
          rw [hL, hc0c1_eq]
          have hdiff : (2 + (1 - α) * D) ^ 2 - 4 * (1 + α * (1 - α) * D) =
              (1 - α) ^ 2 * D * (4 + D) := by ring
          have hpos' : 0 < (1 - α) ^ 2 * D * (4 + D) := by positivity
          linarith
        exact lt_of_pow_lt_pow_left₀ 2 (by positivity) hsq_lt
      have hsq_sum : (Real.sqrt c0 + Real.sqrt c1) ^ 2 < (Real.sqrt a + Real.sqrt b) ^ 2 := by
        have hL : (Real.sqrt c0 + Real.sqrt c1) ^ 2 = c0 + c1 + 2 * Real.sqrt (c0 * c1) := by
          rw [add_sq, Real.sq_sqrt hc0_pos.le, Real.sq_sqrt hc1_pos.le]
          linarith [hrt_c0c1]
        have hR : (Real.sqrt a + Real.sqrt b) ^ 2 = a + b + 2 := by
          rw [add_sq, Real.sq_sqrt (by linarith), Real.sq_sqrt hb_pos.le]
          linarith [hrt_a_b]
        rw [hL, hR, hc0_plus_c1]
        linarith [hD_eq, hinner]
      exact lt_of_pow_lt_pow_left₀ 2 (by positivity) hsq_sum
    have hdiff_lt : Real.sqrt c1 - Real.sqrt b < Real.sqrt a - Real.sqrt c0 := by linarith
    have hdiff_g_nn : 0 ≤ Real.sqrt c1 - Real.sqrt b :=
      sub_nonneg.mpr (Real.sqrt_le_sqrt (by linarith))
    have hnum_lt : c1 + b - 2 * v0 < a + c0 - 2 * u0 := by
      rw [← hsq_g, ← hsq_f]
      exact pow_lt_pow_left₀ hdiff_lt hdiff_g_nn (by norm_num)
    have hdiv_lt : (c1 + b - 2 * v0) / d < (a + c0 - 2 * u0) / d :=
      div_lt_div_of_pos_right hnum_lt hd_pos
    rw [hf_val]
    exact lt_of_le_of_lt hg_ub hdiv_lt

theorem phi_envelope_two_point_attainment (α Δ : ℝ)
    (hα0 : 0 < α) (hα1 : α ≤ 1) (hΔ : 0 < Δ) :
    phiBranchG (Real.exp Δ) (Real.exp (-Δ)) α (phiY2Star α Δ) ≤
      phiBranchF (Real.exp Δ) (Real.exp (-Δ)) α (phiX1Star α Δ) ∧
    (α < 1 →
      phiBranchG (Real.exp Δ) (Real.exp (-Δ)) α (phiY2Star α Δ) <
        phiBranchF (Real.exp Δ) (Real.exp (-Δ)) α (phiX1Star α Δ)) ∧
    ∃ (V : ℕ) (_ : NeZero V) (S : Finset (Fin V)) (z Δz : Fin V → ℝ),
      S.card ≤ 2 ∧
      (∀ j : Fin V, j ∉ S → Δz j = 0) ∧
      (∀ j : Fin V, j ∈ S → Δz j = Δ ∨ Δz j = -Δ) ∧
      (∑ j ∈ S, p8Softmax z j = α) ∧
      p8TVDist (p8Softmax (fun j => z j + Δz j)) (p8Softmax z) = phiEnvelope α Δ := by
  set a := Real.exp Δ
  set b := Real.exp (-Δ)
  set d := a - b
  have ha : 1 < a := Real.one_lt_exp_iff.mpr hΔ
  have hab : a * b = 1 := by dsimp only [a, b]; rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
  have hb_pos : 0 < b := Real.exp_pos _
  have hb_lt1 : b < 1 := by nlinarith
  have hd_pos : 0 < d := by dsimp only [d]; linarith
  have hdom_strict : α < 1 → phiBranchG a b α (phiY2Star α Δ) < phiBranchF a b α (phiX1Star α Δ) :=
    fun hlt => phiBranchG_lt_phiBranchF_interior hα0 hlt hΔ
  have hdom_le : phiBranchG a b α (phiY2Star α Δ) ≤ phiBranchF a b α (phiX1Star α Δ) := by
    rcases lt_or_eq_of_le hα1 with hlt | rfl
    · exact (hdom_strict hlt).le
    · -- α = 1: both branches equal (a - 1) / (a + 1)
      have ha1_pos : 0 < a + 1 := by linarith
      have hx1_1 : phiX1Star 1 Δ = 1 / (a + 1) := by
        unfold phiX1Star; dsimp only
        have hmul : a * ((1 - 1) + 1 * b) = 1 := by linarith [hab]
        rw [hmul, Real.sqrt_one]
        have hfrac : (1 - ((1 - 1) + 1 * b)) / (a - b) = 1 / (a + 1) := by
          rw [div_eq_div_iff hd_pos.ne' ha1_pos.ne']; nlinarith [hab]
        rw [hfrac]
        have h0 : 0 ≤ 1 / (a + 1) := by positivity
        have h1 : 1 / (a + 1) ≤ 1 := by rw [div_le_one ha1_pos]; linarith
        rw [max_eq_right h0, min_eq_right h1]
      have hy2_1 : phiY2Star 1 Δ = a / (a + 1) := by
        unfold phiY2Star; dsimp only
        have hmul : b * ((1 - 1) + 1 * a) = 1 := by nlinarith [hab]
        rw [hmul, Real.sqrt_one]
        have hfrac : ((1 - 1) + 1 * a - 1) / (a - b) = a / (a + 1) := by
          rw [div_eq_div_iff hd_pos.ne' ha1_pos.ne']; nlinarith [hab]
        rw [hfrac]
        have h0 : 0 ≤ a / (a + 1) := by positivity
        have h1 : a / (a + 1) ≤ 1 := by rw [div_le_one ha1_pos]; linarith
        rw [max_eq_right h0, min_eq_right h1]
      have hf1 : phiBranchF a b 1 (phiX1Star 1 Δ) = (a - 1) / (a + 1) := by
        rw [hx1_1]; unfold phiBranchF; dsimp only
        have hden : (1 - 1) + 1 * b + (a - b) * (1 / (a + 1)) = 1 := by
          field_simp [ha1_pos.ne']; nlinarith [hab]
        rw [hden]; field_simp [ha1_pos.ne']
      have hg1 : phiBranchG a b 1 (phiY2Star 1 Δ) = (a - 1) / (a + 1) := by
        rw [hy2_1]; unfold phiBranchG; dsimp only
        have hden : (1 - 1) + 1 * a - (a - b) * (a / (a + 1)) = 1 := by
          field_simp [ha1_pos.ne']; nlinarith [hab]
        rw [hden]; field_simp [ha1_pos.ne']; nlinarith [hab]
      rw [hf1, hg1]
  refine ⟨hdom_le, hdom_strict, ?_⟩
  rcases eq_or_lt_of_le hα1 with rfl | hα_lt1
  · -- Witness at α = 1: V = 2, S = univ, p = ![1/(a+1), a/(a+1)], Δz = ![Δ, -Δ]
    have ha1_pos : 0 < a + 1 := by linarith
    refine ⟨2, inferInstance, Finset.univ,
      ![Real.log (1 / (a + 1)), Real.log (a / (a + 1))], ![Δ, -Δ], ?_, ?_, ?_, ?_, ?_⟩
    · simp
    · intro j hj; exact absurd (Finset.mem_univ j) hj
    · intro j _; fin_cases j <;> simp
    · have hp0 : 0 < 1 / (a + 1) := by positivity
      have hp1 : 0 < a / (a + 1) := by positivity
      have hZ : ∑ y' : Fin 2, Real.exp ((![Real.log (1 / (a + 1)), Real.log (a / (a + 1))] : Fin 2 → ℝ) y') = 1 := by
        rw [Fin.sum_univ_two]
        simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Real.exp_log hp0, Real.exp_log hp1]
        field_simp [ha1_pos.ne']; ring
      rw [Fin.sum_univ_two]
      unfold p8Softmax
      rw [hZ]
      simp only [Matrix.cons_val_zero, Matrix.cons_val_one, div_one, Real.exp_log hp0, Real.exp_log hp1]
      field_simp [ha1_pos.ne']; ring
    · have hp0 : 0 < 1 / (a + 1) := by positivity
      have hp1 : 0 < a / (a + 1) := by positivity
      have hZ : ∑ y' : Fin 2, Real.exp ((![Real.log (1 / (a + 1)), Real.log (a / (a + 1))] : Fin 2 → ℝ) y') = 1 := by
        rw [Fin.sum_univ_two]
        simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Real.exp_log hp0, Real.exp_log hp1]
        field_simp [ha1_pos.ne']; ring
      have hZ' : ∑ y' : Fin 2, Real.exp
          ((![Real.log (1 / (a + 1)), Real.log (a / (a + 1))] : Fin 2 → ℝ) y' + (![Δ, -Δ] : Fin 2 → ℝ) y') = 1 := by
        rw [Fin.sum_univ_two]
        simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Real.exp_add, Real.exp_log hp0, Real.exp_log hp1]
        change (1 / (a + 1)) * a + (a / (a + 1)) * b = 1
        field_simp [ha1_pos.ne']; nlinarith [hab]
      rw [phiEnvelope_of_ge_one zero_lt_one hΔ le_rfl, p8_tanh_eq_exp_ratio, show 2 * (Δ / 2) = Δ by ring]
      unfold p8TVDist p8Softmax
      rw [Fin.sum_univ_two, hZ, hZ']
      simp only [Matrix.cons_val_zero, Matrix.cons_val_one, div_one, Real.exp_add,
        Real.exp_log hp0, Real.exp_log hp1]
      change (1 / 2 : ℝ) * (|(1 / (a + 1)) * a - 1 / (a + 1)| + |(a / (a + 1)) * b - a / (a + 1)|) =
        (a - 1) / (a + 1)
      have h1 : (1 / (a + 1)) * a - 1 / (a + 1) = (a - 1) / (a + 1) := by field_simp [ha1_pos.ne']
      have h2 : (a / (a + 1)) * b - a / (a + 1) = -((a - 1) / (a + 1)) := by
        field_simp [ha1_pos.ne']; nlinarith [hab]
      have hpos : 0 ≤ (a - 1) / (a + 1) := div_nonneg (by linarith) ha1_pos.le
      rw [h1, h2, abs_neg, abs_of_nonneg hpos]
      ring
  · -- Interior α ∈ (0, 1): phiEnvelope α Δ = phiBranchF a b α (phiX1Star α Δ)
    have hphi_eq : phiEnvelope α Δ = phiBranchF a b α (phiX1Star α Δ) := by
      rw [phiEnvelope_of_interior hα0 hα_lt1 hΔ, max_eq_left (hdom_strict hα_lt1).le]
    set c0 := (1 - α) + α * b
    set c1 := (1 - α) + α * a
    have hc0_pos : 0 < c0 := by dsimp only [c0]; nlinarith
    have hc0_lt1 : c0 < 1 := by dsimp only [c0]; nlinarith
    have hc1_gt1 : 1 < c1 := by dsimp only [c1]; nlinarith
    have h1mα : 0 < 1 - α := by linarith
    set x1 := phiX1Star α Δ
    have hx1_pos : 0 < x1 := by
      dsimp only [x1, phiX1Star]
      have hu0_gt_c0 : c0 < Real.sqrt (a * c0) := by
        have hsq : c0 ^ 2 < Real.sqrt (a * c0) ^ 2 := by
          rw [Real.sq_sqrt (mul_pos (by linarith) hc0_pos).le]; nlinarith
        nlinarith [Real.sqrt_nonneg (a * c0)]
      have hq_pos : 0 < (Real.sqrt (a * c0) - c0) / d := div_pos (by linarith) hd_pos
      exact lt_min hα0 (lt_max_of_lt_right hq_pos)
    have hx1_le_α : x1 ≤ α := by dsimp only [x1, phiX1Star]; exact min_le_left _ _
    rcases eq_or_lt_of_le hx1_le_α with hx1_eq | hx1_lt
    · -- Subcase A: x1* = α. Take V = 2, S = {0}, p = ![α, 1 - α], Δz = ![Δ, 0].
      refine ⟨2, inferInstance, {0}, ![Real.log α, Real.log (1 - α)], ![Δ, 0], ?_, ?_, ?_, ?_, ?_⟩
      · simp
      · intro j hj; fin_cases j
        · exact absurd (by simp) hj
        · rfl
      · intro j hj; simp only [Finset.mem_singleton] at hj; subst hj; exact Or.inl rfl
      · have hZ : ∑ y' : Fin 2, Real.exp ((![Real.log α, Real.log (1 - α)] : Fin 2 → ℝ) y') = 1 := by
          rw [Fin.sum_univ_two]
          simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Real.exp_log hα0, Real.exp_log h1mα]
          ring
        rw [Finset.sum_singleton]
        unfold p8Softmax
        rw [hZ]
        simp [Real.exp_log hα0]
      · have hZ : ∑ y' : Fin 2, Real.exp ((![Real.log α, Real.log (1 - α)] : Fin 2 → ℝ) y') = 1 := by
          rw [Fin.sum_univ_two]
          simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Real.exp_log hα0, Real.exp_log h1mα]
          ring
        have hZ' : ∑ y' : Fin 2, Real.exp
            ((![Real.log α, Real.log (1 - α)] : Fin 2 → ℝ) y' + (![Δ, 0] : Fin 2 → ℝ) y') = c1 := by
          rw [Fin.sum_univ_two]
          simp only [Matrix.cons_val_zero, Matrix.cons_val_one, add_zero, Real.exp_add,
            Real.exp_log hα0, Real.exp_log h1mα]
          dsimp only [c1, a]; ring
        rw [hphi_eq, hx1_eq]
        unfold p8TVDist p8Softmax phiBranchF
        rw [Fin.sum_univ_two, hZ, hZ']
        simp only [Matrix.cons_val_zero, Matrix.cons_val_one, add_zero, div_one, Real.exp_add,
          Real.exp_log hα0, Real.exp_log h1mα]
        change (1 / 2 : ℝ) * (|α * a / c1 - α| + |(1 - α) / c1 - (1 - α)|) =
          a * α / (c0 + d * α) - α
        have hc0d : c0 + d * α = c1 := by dsimp only [c0, c1, d]; ring
        rw [hc0d]
        have h1 : 0 ≤ α * a / c1 - α := by
          have : α * c1 ≤ α * a := by dsimp only [c1]; nlinarith
          rw [sub_nonneg, le_div_iff₀ (by linarith)]; linarith
        have h2 : (1 - α) / c1 - (1 - α) ≤ 0 := by
          rw [sub_nonpos, div_le_iff₀ (by linarith)]; nlinarith
        rw [abs_of_nonneg h1, abs_of_nonpos h2]
        field_simp [(by linarith : c1 ≠ 0)]
        dsimp only [c1]; ring
    · -- Subcase B: 0 < x1* < α. Take V = 3, S = {0, 1}, p = ![x1*, α - x1*, 1 - α], Δz = ![Δ, -Δ, 0].
      have hαmx1 : 0 < α - x1 := by linarith
      have hx1_val : x1 = (Real.sqrt (a * c0) - c0) / d := by
        dsimp only [x1, phiX1Star] at hx1_lt ⊢
        have hlt_max : max 0 ((Real.sqrt (a * c0) - c0) / d) < α := by
          by_contra hge
          push Not at hge
          rw [min_eq_left hge] at hx1_lt
          exact lt_irrefl α hx1_lt
        rw [min_eq_right hlt_max.le]
        have hu0_gt_c0 : c0 < Real.sqrt (a * c0) := by
          have hsq : c0 ^ 2 < Real.sqrt (a * c0) ^ 2 := by
            rw [Real.sq_sqrt (mul_pos (by linarith) hc0_pos).le]; nlinarith
          nlinarith [Real.sqrt_nonneg (a * c0)]
        exact max_eq_right (div_nonneg (by linarith) hd_pos.le)
      set Z' := c0 + d * x1
      have hZ'_eq_sqrt : Z' = Real.sqrt (a * c0) := by
        dsimp only [Z']; rw [hx1_val]; field_simp [hd_pos.ne']; ring
      have hZ'_gt1 : 1 < Z' := by
        rw [hZ'_eq_sqrt]
        have hac0_gt1 : 1 < a * c0 := by dsimp only [c0]; nlinarith [hab]
        have : 1 ^ 2 < Real.sqrt (a * c0) ^ 2 := by
          rw [Real.sq_sqrt (mul_pos (by linarith) hc0_pos).le]; linarith
        nlinarith [Real.sqrt_nonneg (a * c0)]
      have hZ'_lt_a : Z' < a := by
        rw [hZ'_eq_sqrt]
        have : Real.sqrt (a * c0) ^ 2 < a ^ 2 := by
          rw [Real.sq_sqrt (mul_pos (by linarith) hc0_pos).le]; nlinarith
        nlinarith [Real.sqrt_nonneg (a * c0)]
      have hZ'_pos : 0 < Z' := by linarith
      refine ⟨3, inferInstance, {0, 1},
        ![Real.log x1, Real.log (α - x1), Real.log (1 - α)], ![Δ, -Δ, 0], ?_, ?_, ?_, ?_, ?_⟩
      · decide
      · intro j hj; fin_cases j
        · exact absurd (by simp) hj
        · exact absurd (by simp) hj
        · rfl
      · intro j hj; simp only [Finset.mem_insert, Finset.mem_singleton] at hj
        rcases hj with rfl | rfl
        · exact Or.inl rfl
        · exact Or.inr rfl
      · have hZ : ∑ y' : Fin 3, Real.exp ((![Real.log x1, Real.log (α - x1), Real.log (1 - α)] : Fin 3 → ℝ) y') = 1 := by
          rw [Fin.sum_univ_three]
          simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two,
            Matrix.head_cons, Matrix.tail_cons,
            Real.exp_log hx1_pos, Real.exp_log hαmx1, Real.exp_log h1mα]
          ring
        rw [Finset.sum_pair (by decide : (0 : Fin 3) ≠ 1)]
        unfold p8Softmax
        rw [hZ]
        simp only [Matrix.cons_val_zero, Matrix.cons_val_one, div_one,
          Real.exp_log hx1_pos, Real.exp_log hαmx1]
        ring
      · have hZ : ∑ y' : Fin 3, Real.exp ((![Real.log x1, Real.log (α - x1), Real.log (1 - α)] : Fin 3 → ℝ) y') = 1 := by
          rw [Fin.sum_univ_three]
          simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two,
            Matrix.head_cons, Matrix.tail_cons,
            Real.exp_log hx1_pos, Real.exp_log hαmx1, Real.exp_log h1mα]
          ring
        have hZ' : ∑ y' : Fin 3, Real.exp
            ((![Real.log x1, Real.log (α - x1), Real.log (1 - α)] : Fin 3 → ℝ) y' + (![Δ, -Δ, 0] : Fin 3 → ℝ) y') = Z' := by
          rw [Fin.sum_univ_three]
          simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two,
            Matrix.head_cons, Matrix.tail_cons, add_zero,
            Real.exp_add, Real.exp_log hx1_pos, Real.exp_log hαmx1, Real.exp_log h1mα]
          dsimp only [Z', c0, d, a, b]; ring
        rw [hphi_eq]
        unfold p8TVDist p8Softmax phiBranchF
        rw [Fin.sum_univ_three, hZ, hZ']
        simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two,
          Matrix.head_cons, Matrix.tail_cons, add_zero,
          div_one, Real.exp_add, Real.exp_log hx1_pos, Real.exp_log hαmx1, Real.exp_log h1mα]
        change (1 / 2 : ℝ) * (|x1 * a / Z' - x1| + |(α - x1) * b / Z' - (α - x1)| + |(1 - α) / Z' - (1 - α)|) =
          a * x1 / Z' - x1
        have h0 : 0 ≤ x1 * a / Z' - x1 := by
          rw [sub_nonneg, le_div_iff₀ hZ'_pos]; nlinarith
        have h1 : (α - x1) * b / Z' - (α - x1) ≤ 0 := by
          rw [sub_nonpos, div_le_iff₀ hZ'_pos]; nlinarith
        have h2 : (1 - α) / Z' - (1 - α) ≤ 0 := by
          rw [sub_nonpos, div_le_iff₀ hZ'_pos]; nlinarith
        rw [abs_of_nonneg h0, abs_of_nonpos h1, abs_of_nonpos h2]
        field_simp [hZ'_pos.ne']
        have hZ'_exp : Z' = x1 * a + (α - x1) * b + (1 - α) := by dsimp only [Z', c0, d]; ring
        linarith [hZ'_exp]

theorem phi_envelope_small_alpha_bound (Δ : ℝ) (hΔ : 0 ≤ Δ) :
    (∀ α : ℝ, 0 ≤ α → α ≤ 1 →
      α * (Real.exp Δ - 1) - Real.exp Δ * (Real.exp Δ - 1) * α ^ 2 ≤ phiEnvelope α Δ ∧
      phiEnvelope α Δ ≤ α * (Real.exp Δ - 1)) ∧
    Filter.Tendsto (fun α : ℝ => phiEnvelope α Δ / α)
      (nhdsWithin 0 (Set.Ioi 0)) (nhds (Real.exp Δ - 1)) := by
  set a := Real.exp Δ
  set b := Real.exp (-Δ)
  have hsand : ∀ α : ℝ, 0 ≤ α → α ≤ 1 →
      α * (a - 1) - a * (a - 1) * α ^ 2 ≤ phiEnvelope α Δ ∧
      phiEnvelope α Δ ≤ α * (a - 1) := by
    intro α hα0 hα1
    rcases eq_or_lt_of_le hΔ with rfl | hΔ_pos
    · rw [phiEnvelope_of_nonpos (Or.inr le_rfl)]
      simp [a]
    have ha : 1 < a := Real.one_lt_exp_iff.mpr hΔ_pos
    have hab : a * b = 1 := by dsimp only [a, b]; rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
    rcases eq_or_lt_of_le hα0 with rfl | hα_pos
    · rw [phiEnvelope_of_nonpos (Or.inl le_rfl)]; simp
    rcases eq_or_lt_of_le hα1 with rfl | hα_lt1
    · rw [phiEnvelope_of_ge_one zero_lt_one hΔ_pos le_rfl, p8_tanh_eq_exp_ratio, show 2 * (Δ / 2) = Δ by ring]
      have ha1_pos : 0 < a + 1 := by linarith
      constructor
      · have hneg : 1 * (a - 1) - a * (a - 1) * 1 ^ 2 ≤ 0 := by nlinarith
        have hpos : 0 ≤ (a - 1) / (a + 1) := div_nonneg (by linarith) ha1_pos.le
        linarith
      · rw [div_le_iff₀ ha1_pos]; nlinarith
    · -- Interior 0 < α < 1, Δ > 0
      have hdom := phiBranchG_lt_phiBranchF_interior hα_pos hα_lt1 hΔ_pos
      have hphi_eq : phiEnvelope α Δ = phiBranchF a b α (phiX1Star α Δ) := by
        rw [phiEnvelope_of_interior hα_pos hα_lt1 hΔ_pos, max_eq_left hdom.le]
      rw [hphi_eq]
      set c0 := (1 - α) + α * b
      set c1 := (1 - α) + α * a
      set d := a - b
      have hb_pos : 0 < b := Real.exp_pos _
      have hb_lt1 : b < 1 := by nlinarith
      have hd_pos : 0 < d := by dsimp only [d]; linarith
      have hc0_pos : 0 < c0 := by dsimp only [c0]; nlinarith
      have hc0_lt1 : c0 < 1 := by dsimp only [c0]; nlinarith
      have hc1_pos : 0 < c1 := by dsimp only [c1]; nlinarith
      constructor
      · -- Lower bound via phiBranchF a b α α ≤ phiBranchF a b α (phiX1Star α Δ)
        have hle_opt : phiBranchF a b α α ≤ phiBranchF a b α (phiX1Star α Δ) :=
          phiBranchF_le_opt ha hab hα_pos hα_lt1 hα_pos.le le_rfl
        have hfα : phiBranchF a b α α = α * (1 - α) * (a - 1) / c1 := by
          unfold phiBranchF; dsimp only
          have hc0d : c0 + d * α = c1 := by dsimp only [c0, c1, d]; ring
          change a * α / (c0 + d * α) - α = α * (1 - α) * (a - 1) / c1
          rw [hc0d]; field_simp [hc1_pos.ne']; dsimp only [c1]; ring
        have hlb : α * (a - 1) - a * (a - 1) * α ^ 2 ≤ α * (1 - α) * (a - 1) / c1 := by
          rw [le_div_iff₀ hc1_pos]
          have hdiff : α * (1 - α) * (a - 1) - (α * (a - 1) - a * (a - 1) * α ^ 2) * c1 =
              a * (a - 1) ^ 2 * α ^ 3 := by dsimp only [c1]; ring
          have hnn : 0 ≤ a * (a - 1) ^ 2 * α ^ 3 := by positivity
          linarith
        exact hlb.trans (hfα ▸ hle_opt)
      · -- Upper bound: c0 + d * x1* ≥ 1 implies a * x1* / (c0 + d * x1*) - x1* ≤ x1* * (a - 1) ≤ α * (a - 1)
        set x1 := phiX1Star α Δ
        have hx1_nn : 0 ≤ x1 := by dsimp only [x1, phiX1Star]; exact le_min hα_pos.le (le_max_left _ _)
        have hx1_le : x1 ≤ α := by dsimp only [x1, phiX1Star]; exact min_le_left _ _
        have hden_ge1 : 1 ≤ c0 + d * x1 := by
          dsimp only [x1, phiX1Star]
          by_cases hsat : α ≤ max 0 ((Real.sqrt (a * c0) - c0) / d)
          · rw [min_eq_left hsat]
            have : c0 + d * α = c1 := by dsimp only [c0, c1, d]; ring
            rw [this]; dsimp only [c1]; nlinarith
          · have hlt : max 0 ((Real.sqrt (a * c0) - c0) / d) < α := lt_of_not_ge hsat
            rw [min_eq_right hlt.le]
            have hu0_gt_c0 : c0 < Real.sqrt (a * c0) := by
              have hsq : c0 ^ 2 < Real.sqrt (a * c0) ^ 2 := by
                rw [Real.sq_sqrt (mul_pos (by linarith) hc0_pos).le]; nlinarith
              nlinarith [Real.sqrt_nonneg (a * c0)]
            rw [max_eq_right (div_nonneg (by linarith) hd_pos.le)]
            have hsimp : c0 + d * ((Real.sqrt (a * c0) - c0) / d) = Real.sqrt (a * c0) := by
              field_simp [hd_pos.ne']; ring
            rw [hsimp]
            have hac0_ge1 : 1 ≤ a * c0 := by dsimp only [c0]; nlinarith [hab]
            have : 1 ^ 2 ≤ Real.sqrt (a * c0) ^ 2 := by
              rw [Real.sq_sqrt (mul_pos (by linarith) hc0_pos).le]; linarith
            nlinarith [Real.sqrt_nonneg (a * c0)]
        unfold phiBranchF; dsimp only
        change a * x1 / (c0 + d * x1) - x1 ≤ α * (a - 1)
        have hdiv_le : a * x1 / (c0 + d * x1) ≤ a * x1 :=
          div_le_self (mul_nonneg (by linarith) hx1_nn) hden_ge1
        nlinarith
  refine ⟨hsand, ?_⟩
  -- Squeeze Φ(α, Δ) / α between (a - 1) - a * (a - 1) * α and (a - 1) on Ioo 0 1 ∈ nhdsWithin 0 (Ioi 0)
  have hmem : Set.Ioo (0 : ℝ) 1 ∈ nhdsWithin (0 : ℝ) (Set.Ioi 0) := Ioo_mem_nhdsGT zero_lt_one
  have hlow_ev : (fun α : ℝ => (a - 1) - a * (a - 1) * α) ≤ᶠ[nhdsWithin 0 (Set.Ioi 0)]
      (fun α : ℝ => phiEnvelope α Δ / α) := by
    filter_upwards [hmem] with α hα
    have h1 := (hsand α hα.1.le hα.2.le).1
    rw [le_div_iff₀ hα.1]
    nlinarith
  have hhigh_ev : (fun α : ℝ => phiEnvelope α Δ / α) ≤ᶠ[nhdsWithin 0 (Set.Ioi 0)]
      (fun _ : ℝ => a - 1) := by
    filter_upwards [hmem] with α hα
    have h2 := (hsand α hα.1.le hα.2.le).2
    rw [div_le_iff₀ hα.1]
    nlinarith
  have ht_low : Filter.Tendsto (fun α : ℝ => (a - 1) - a * (a - 1) * α)
      (nhdsWithin 0 (Set.Ioi 0)) (nhds (a - 1)) := by
    have hcont : Continuous (fun α : ℝ => (a - 1) - a * (a - 1) * α) :=
      continuous_const.sub (continuous_const.mul continuous_id)
    have ht : Filter.Tendsto (fun α : ℝ => (a - 1) - a * (a - 1) * α)
        (nhdsWithin 0 (Set.Ioi 0)) (nhds ((a - 1) - a * (a - 1) * (0 : ℝ))) :=
      (hcont.continuousAt (x := (0 : ℝ))).tendsto.mono_left nhdsWithin_le_nhds
    simpa using ht
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le' ht_low tendsto_const_nhds hlow_ev hhigh_ev

theorem gated_attention_output_perturbation_bound {V d : ℕ}
    (S_vis : Finset (Fin V)) (p₁ p₂ : Fin V → ℝ)
    (v₁ v₂ : Fin V → Fin d → ℝ) (g : Fin d → ℝ)
    (g_tilde M_V Δ_V : ℝ)
    (hp2_nn : ∀ j : Fin V, 0 ≤ p₂ j)
    (hg : ∀ c : Fin d, |g c| ≤ g_tilde) (hg_nn : 0 ≤ g_tilde)
    (hM : ∀ j : Fin V, p8Norm (v₁ j) ≤ M_V)
    (hΔ : ∀ j ∈ S_vis, p8Norm (fun c => v₂ j c - v₁ j c) ≤ Δ_V)
    (hfix : ∀ j : Fin V, j ∉ S_vis → v₂ j = v₁ j) :
    p8Norm (fun c => g c * (∑ j : Fin V, p₂ j * v₂ j c) - g c * (∑ j : Fin V, p₁ j * v₁ j c)) ≤
      g_tilde * ((∑ j ∈ S_vis, p₂ j) * Δ_V + 2 * M_V * p8TVDist p₂ p₁) := by
  set diff : Fin d → ℝ := fun c => (∑ j : Fin V, p₂ j * v₂ j c) - (∑ j : Fin V, p₁ j * v₁ j c)
  have hg_scale : p8Norm (fun c => g c * (∑ j : Fin V, p₂ j * v₂ j c) -
      g c * (∑ j : Fin V, p₁ j * v₁ j c)) ≤ g_tilde * p8Norm diff := by
    have heq : (fun c => g c * (∑ j : Fin V, p₂ j * v₂ j c) - g c * (∑ j : Fin V, p₁ j * v₁ j c)) =
        (fun c => g c * diff c) := by ext c; dsimp only [diff]; ring
    rw [heq]
    exact p8Norm_mul_le g diff g_tilde hg hg_nn
  have hdiff_split : diff = fun c =>
      (∑ j ∈ S_vis, p₂ j * (v₂ j c - v₁ j c)) + (∑ j : Fin V, (p₂ j - p₁ j) * v₁ j c) := by
    ext c; dsimp only [diff]
    have hsub : (∑ j ∈ S_vis, p₂ j * (v₂ j c - v₁ j c)) =
        ∑ j : Fin V, p₂ j * (v₂ j c - v₁ j c) := by
      refine Finset.sum_subset (Finset.subset_univ S_vis) fun j _ hj => ?_
      rw [hfix j hj, sub_self, mul_zero]
    rw [hsub, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun j _ => by ring
  have hterm1 : p8Norm (fun c => ∑ j ∈ S_vis, p₂ j * (v₂ j c - v₁ j c)) ≤
      (∑ j ∈ S_vis, p₂ j) * Δ_V := by
    calc p8Norm (fun c => ∑ j ∈ S_vis, p₂ j * (v₂ j c - v₁ j c))
        ≤ ∑ j ∈ S_vis, p8Norm (fun c => p₂ j * (v₂ j c - v₁ j c)) := p8Norm_sum_le S_vis _
      _ = ∑ j ∈ S_vis, p₂ j * p8Norm (fun c => v₂ j c - v₁ j c) := by
          refine Finset.sum_congr rfl fun j _ => ?_
          rw [p8Norm_smul, abs_of_nonneg (hp2_nn j)]
      _ ≤ ∑ j ∈ S_vis, p₂ j * Δ_V :=
          Finset.sum_le_sum fun j hj => mul_le_mul_of_nonneg_left (hΔ j hj) (hp2_nn j)
      _ = (∑ j ∈ S_vis, p₂ j) * Δ_V := (Finset.sum_mul _ _ _).symm
  have hterm2 : p8Norm (fun c => ∑ j : Fin V, (p₂ j - p₁ j) * v₁ j c) ≤
      2 * M_V * p8TVDist p₂ p₁ := by
    calc p8Norm (fun c => ∑ j : Fin V, (p₂ j - p₁ j) * v₁ j c)
        ≤ ∑ j : Fin V, p8Norm (fun c => (p₂ j - p₁ j) * v₁ j c) := p8Norm_sum_le Finset.univ _
      _ = ∑ j : Fin V, |p₂ j - p₁ j| * p8Norm (v₁ j) :=
          Finset.sum_congr rfl fun j _ => p8Norm_smul _ _
      _ ≤ ∑ j : Fin V, |p₂ j - p₁ j| * M_V :=
          Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (hM j) (abs_nonneg _)
      _ = (∑ j : Fin V, |p₂ j - p₁ j|) * M_V := (Finset.sum_mul _ _ _).symm
      _ = 2 * M_V * p8TVDist p₂ p₁ := by unfold p8TVDist; ring
  have hdiff_le : p8Norm diff ≤ (∑ j ∈ S_vis, p₂ j) * Δ_V + 2 * M_V * p8TVDist p₂ p₁ := by
    rw [hdiff_split]
    exact (p8Norm_add_le _ _).trans (add_le_add hterm1 hterm2)
  exact hg_scale.trans (mul_le_mul_of_nonneg_left hdiff_le hg_nn)

theorem gated_attention_output_perturbation_with_gate_drift {V d : ℕ} [NeZero V]
    (S_vis : Finset (Fin V)) (z Δz : Fin V → ℝ)
    (v₁ v₂ : Fin V → Fin d → ℝ) (g₁ g₂ : Fin d → ℝ)
    (g_tilde Δ_g M_V Δ_V Δ_z : ℝ)
    (hΔz_nn : 0 ≤ Δ_z)
    (hΔz_zero : ∀ j : Fin V, j ∉ S_vis → Δz j = 0)
    (hΔz_bound : ∀ j : Fin V, j ∈ S_vis → |Δz j| ≤ Δ_z)
    (hg₁ : ∀ c : Fin d, |g₁ c| ≤ g_tilde) (hg_nn : 0 ≤ g_tilde)
    (hΔg : ∀ c : Fin d, |g₂ c - g₁ c| ≤ Δ_g) (hΔg_nn : 0 ≤ Δ_g)
    (hM₁ : ∀ j : Fin V, p8Norm (v₁ j) ≤ M_V)
    (hM₂ : ∀ j : Fin V, p8Norm (v₂ j) ≤ M_V)
    (hΔV : ∀ j ∈ S_vis, p8Norm (fun c => v₂ j c - v₁ j c) ≤ Δ_V)
    (hfix : ∀ j : Fin V, j ∉ S_vis → v₂ j = v₁ j) :
    p8Norm (fun c =>
        g₂ c * (∑ j : Fin V, p8Softmax (fun i => z i + Δz i) j * v₂ j c) -
        g₁ c * (∑ j : Fin V, p8Softmax z j * v₁ j c)) ≤
      g_tilde * ((∑ j ∈ S_vis, p8Softmax (fun i => z i + Δz i) j) * Δ_V +
        2 * M_V * phiEnvelope (∑ j ∈ S_vis, p8Softmax z j) Δ_z) + Δ_g * M_V := by
  set p₁ := p8Softmax z
  set p₂ := p8Softmax (fun i => z i + Δz i)
  have hZ2_pos : 0 < ∑ i : Fin V, Real.exp (z i + Δz i) :=
    Finset.sum_pos (fun _ _ => Real.exp_pos _) Finset.univ_nonempty
  have hp2_nn : ∀ j : Fin V, 0 ≤ p₂ j := fun j => div_nonneg (Real.exp_pos _).le hZ2_pos.le
  have hp2_sum : ∑ j : Fin V, p₂ j = 1 := by
    dsimp only [p₂, p8Softmax]; rw [← p8_sum_div, div_self hZ2_pos.ne']
  have hM_nn : 0 ≤ M_V := (p8Norm_nonneg (v₁ (0 : Fin V))).trans (hM₁ 0)
  have hsplit : (fun c => g₂ c * (∑ j : Fin V, p₂ j * v₂ j c) - g₁ c * (∑ j : Fin V, p₁ j * v₁ j c)) =
      (fun c =>
        (g₁ c * (∑ j : Fin V, p₂ j * v₂ j c) - g₁ c * (∑ j : Fin V, p₁ j * v₁ j c)) +
        (g₂ c - g₁ c) * (∑ j : Fin V, p₂ j * v₂ j c)) := by
    ext c; ring
  rw [hsplit]
  have htermA := gated_attention_output_perturbation_bound S_vis p₁ p₂ v₁ v₂ g₁ g_tilde M_V Δ_V
    hp2_nn hg₁ hg_nn hM₁ hΔV hfix
  have htv := softmax_subset_tv_le_phi_envelope S_vis z Δz Δ_z hΔz_nn hΔz_zero hΔz_bound
  have htermA' : p8Norm (fun c => g₁ c * (∑ j : Fin V, p₂ j * v₂ j c) - g₁ c * (∑ j : Fin V, p₁ j * v₁ j c)) ≤
      g_tilde * ((∑ j ∈ S_vis, p₂ j) * Δ_V + 2 * M_V * phiEnvelope (∑ j ∈ S_vis, p₁ j) Δ_z) := by
    refine htermA.trans (mul_le_mul_of_nonneg_left ?_ hg_nn)
    have hmul : 2 * M_V * p8TVDist p₂ p₁ ≤ 2 * M_V * phiEnvelope (∑ j ∈ S_vis, p₁ j) Δ_z :=
      mul_le_mul_of_nonneg_left htv (by linarith)
    linarith
  have htermB : p8Norm (fun c => (g₂ c - g₁ c) * (∑ j : Fin V, p₂ j * v₂ j c)) ≤ Δ_g * M_V := by
    have h1 := p8Norm_mul_le (fun c => g₂ c - g₁ c) (fun c => ∑ j : Fin V, p₂ j * v₂ j c) Δ_g hΔg hΔg_nn
    have h2 : p8Norm (fun c => ∑ j : Fin V, p₂ j * v₂ j c) ≤ M_V := by
      calc p8Norm (fun c => ∑ j : Fin V, p₂ j * v₂ j c)
          ≤ ∑ j : Fin V, p8Norm (fun c => p₂ j * v₂ j c) := p8Norm_sum_le Finset.univ _
        _ = ∑ j : Fin V, p₂ j * p8Norm (v₂ j) := by
            refine Finset.sum_congr rfl fun j _ => ?_
            rw [p8Norm_smul, abs_of_nonneg (hp2_nn j)]
        _ ≤ ∑ j : Fin V, p₂ j * M_V :=
            Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (hM₂ j) (hp2_nn j)
        _ = (∑ j : Fin V, p₂ j) * M_V := (Finset.sum_mul _ _ _).symm
        _ = M_V := by rw [hp2_sum, one_mul]
    exact h1.trans (mul_le_mul_of_nonneg_left h2 hΔg_nn)
  exact (p8Norm_add_le _ _).trans (add_le_add htermA' htermB)

/-! ### Group 2: Theorem 2 & Propositions 2.1–2.2 — Split-CRC, SCRC-I-DKW, SCRC-PAC & Oracle Floor -/

theorem split_crc_finite_sample_exchangeable_bound (n : ℕ)
    (s l : Fin (n + 1) → ℝ) (α B : ℝ)
    (hl0 : ∀ i : Fin (n + 1), 0 ≤ l i)
    (hlB : ∀ i : Fin (n + 1), l i ≤ B)
    (hα : 0 ≤ α) :
    (∑ k : Fin (n + 1),
      crcEvalStrictLt (s k) (l k) (crcCalibrateLeftCont (Finset.univ.erase k) s l α B)) /
      ((n + 1 : ℕ) : ℝ) ≤ α := by
  classical
  have hm_pos : (0 : ℝ) < ((n + 1 : ℕ) : ℝ) := by positivity
  rw [div_le_iff₀ hm_pos]
  set rhs := ((n + 1 : ℕ) : ℝ) * α
  by_cases htot : ∑ i : Fin (n + 1), l i ≤ rhs
  · have hle : ∀ k : Fin (n + 1),
        crcEvalStrictLt (s k) (l k) (crcCalibrateLeftCont (Finset.univ.erase k) s l α B) ≤ l k := by
      intro k
      cases crcCalibrateLeftCont (Finset.univ.erase k) s l α B with
      | posInf => exact le_rfl
      | negInf => exact hl0 k
      | finite u =>
        unfold crcEvalStrictLt; dsimp only
        split_ifs
        · exact le_rfl
        · exact hl0 k
    exact (Finset.sum_le_sum fun k _ => hle k).trans (by linarith)
  have htot' : rhs < ∑ i : Fin (n + 1), l i := lt_of_not_ge htot
  set S_full := (Finset.univ.image s).filter (fun u =>
    ∑ i ∈ Finset.univ.filter (fun j => s j < u), l i ≤ rhs)
  have hmem_full : ∀ (k : Fin (n + 1)) (u : ℝ),
      crcCalibrateLeftCont (Finset.univ.erase k) s l α B = CRCLambda.finite u → u ∈ S_full := by
    intro k u hcal
    unfold crcCalibrateLeftCont at hcal
    dsimp only at hcal
    have hnot_pos : ¬((∑ i ∈ Finset.univ.erase k, l i) + B ≤ ((n + 1 : ℕ) : ℝ) * α) := by
      have hsum_split : (∑ i ∈ Finset.univ.erase k, l i) + l k = ∑ i : Fin (n + 1), l i :=
        Finset.sum_erase_add Finset.univ l (Finset.mem_univ k)
      dsimp only [rhs] at htot'
      linarith [hlB k]
    split_ifs at hcal with hfk
    · have hu_eq : _ = u := CRCLambda.finite.inj hcal
      have hu_mem := hu_eq ▸ Finset.max'_mem _ hfk
      have hu_filt := Finset.mem_filter.mp hu_mem
      have hu_img : u ∈ Finset.univ.image s :=
        Finset.image_subset_image (Finset.erase_subset k Finset.univ) hu_filt.1
      refine Finset.mem_filter.mpr ⟨hu_img, ?_⟩
      have hsum_le : ∑ i ∈ Finset.univ.filter (fun j => s j < u), l i ≤
          (∑ i ∈ (Finset.univ.erase k).filter (fun j => s j < u), l i) + B := by
        have hfilt_eq : (Finset.univ.erase k).filter (fun j => s j < u) =
            (Finset.univ.filter (fun j => s j < u)).erase k := by
          ext j; simp [and_comm]
        rw [hfilt_eq]
        by_cases hku : s k < u
        · have hk_mem : k ∈ Finset.univ.filter (fun j => s j < u) :=
            Finset.mem_filter.mpr ⟨Finset.mem_univ k, hku⟩
          have hadd := Finset.sum_erase_add (Finset.univ.filter (fun j => s j < u)) l hk_mem
          linarith [hlB k]
        · have hk_nmem : k ∉ Finset.univ.filter (fun j => s j < u) := by
            simp [hku]
          rw [Finset.erase_eq_of_notMem hk_nmem]
          linarith [hl0 k, hlB k]
      exact hsum_le.trans hu_filt.2
  have hnot_posInf : ∀ k : Fin (n + 1),
      crcCalibrateLeftCont (Finset.univ.erase k) s l α B ≠ CRCLambda.posInf := by
    intro k hcal
    unfold crcCalibrateLeftCont at hcal
    dsimp only at hcal
    have hnot_pos : ¬((∑ i ∈ Finset.univ.erase k, l i) + B ≤ ((n + 1 : ℕ) : ℝ) * α) := by
      have hsum_split := Finset.sum_erase_add Finset.univ l (Finset.mem_univ k)
      dsimp only [rhs] at htot'
      linarith [hlB k]
    split_ifs at hcal
  by_cases hSf : S_full.Nonempty
  · set u_max := S_full.max' hSf
    have hu_max_bound : ∑ i ∈ Finset.univ.filter (fun j => s j < u_max), l i ≤ rhs :=
      (Finset.mem_filter.mp (Finset.max'_mem S_full hSf)).2
    have hpoint : ∀ k : Fin (n + 1),
        crcEvalStrictLt (s k) (l k) (crcCalibrateLeftCont (Finset.univ.erase k) s l α B) ≤
          if s k < u_max then l k else 0 := by
      intro k
      cases hcal : crcCalibrateLeftCont (Finset.univ.erase k) s l α B with
      | posInf => exact absurd hcal (hnot_posInf k)
      | negInf =>
        unfold crcEvalStrictLt; dsimp only
        split_ifs
        · exact hl0 k
        · exact le_rfl
      | finite u =>
        have hu_le : u ≤ u_max := Finset.le_max' S_full u (hmem_full k u hcal)
        unfold crcEvalStrictLt; dsimp only
        split_ifs with h1 h2
        · exact le_rfl
        · exact absurd (lt_of_lt_of_le h1 hu_le) h2
        · exact hl0 k
        · exact le_rfl
    have hsum_ite : (∑ k : Fin (n + 1), if s k < u_max then l k else 0) =
        ∑ i ∈ Finset.univ.filter (fun j => s j < u_max), l i := by
      rw [Finset.sum_filter]
    calc ∑ k : Fin (n + 1),
          crcEvalStrictLt (s k) (l k) (crcCalibrateLeftCont (Finset.univ.erase k) s l α B)
        ≤ ∑ k : Fin (n + 1), (if s k < u_max then l k else 0) :=
          Finset.sum_le_sum fun k _ => hpoint k
      _ = ∑ i ∈ Finset.univ.filter (fun j => s j < u_max), l i := hsum_ite
      _ ≤ rhs := hu_max_bound
      _ = α * ((n + 1 : ℕ) : ℝ) := by dsimp only [rhs]; ring
  · have hzero_all : ∀ k : Fin (n + 1),
        crcEvalStrictLt (s k) (l k) (crcCalibrateLeftCont (Finset.univ.erase k) s l α B) = 0 := by
      intro k
      cases hcal : crcCalibrateLeftCont (Finset.univ.erase k) s l α B with
      | posInf => exact absurd hcal (hnot_posInf k)
      | negInf => rfl
      | finite u => exact absurd ⟨u, hmem_full k u hcal⟩ hSf
    simp_rw [hzero_all, Finset.sum_const_zero]
    exact mul_nonneg hα hm_pos.le

theorem split_crc_negative_controls_violate :
    (1 / 4 : ℝ) <
      (∑ k : Fin 2,
        crcEvalStrictLt ((![0, 1] : Fin 2 → ℝ) k) ((![0, 1] : Fin 2 → ℝ) k)
          (crcCalibrateLeftCont (Finset.univ.erase k) ![0, 1] ![0, 1] (1 / 4 : ℝ) 0)) / 2 ∧
    (1 / 2 : ℝ) <
      (∑ k : Fin 2,
        crcEvalNonStrictLe ((![0, 0] : Fin 2 → ℝ) k) ((![1, 1] : Fin 2 → ℝ) k)
          (crcCalibrateRightContSup (Finset.univ.erase k) ![0, 0] ![1, 1] (1 / 2 : ℝ) 1)) / 2 := by
  classical
  constructor
  · have h1_cal : crcCalibrateLeftCont (Finset.univ.erase (1 : Fin 2)) ![0, 1] ![0, 1] (1 / 4 : ℝ) 0 =
        CRCLambda.posInf := by
      unfold crcCalibrateLeftCont
      have herase : (Finset.univ.erase (1 : Fin 2)) = {0} := by decide
      rw [herase]
      simp only [Finset.sum_singleton, Matrix.cons_val_zero, add_zero]
      split_ifs with h
      · rfl
      · norm_num at h
      · norm_num at h
    have h0_nn : 0 ≤ crcEvalStrictLt ((![0, 1] : Fin 2 → ℝ) 0) ((![0, 1] : Fin 2 → ℝ) 0)
        (crcCalibrateLeftCont (Finset.univ.erase (0 : Fin 2)) ![0, 1] ![0, 1] (1 / 4 : ℝ) 0) := by
      cases crcCalibrateLeftCont (Finset.univ.erase (0 : Fin 2)) ![0, 1] ![0, 1] (1 / 4 : ℝ) 0 with
      | posInf => norm_num [crcEvalStrictLt]
      | negInf => norm_num [crcEvalStrictLt]
      | finite u => unfold crcEvalStrictLt; dsimp only; split_ifs <;> norm_num
    have h1_val : crcEvalStrictLt ((![0, 1] : Fin 2 → ℝ) 1) ((![0, 1] : Fin 2 → ℝ) 1)
        CRCLambda.posInf = 1 := rfl
    rw [Fin.sum_univ_two, h1_cal, h1_val]
    linarith [h0_nn]
  · have hcal_rc : ∀ k : Fin 2,
        crcCalibrateRightContSup (Finset.univ.erase k) ![0, 0] ![1, 1] (1 / 2 : ℝ) 1 =
          CRCLambda.finite 0 := by
      intro k
      unfold crcCalibrateRightContSup
      have hcard1 : ∃ j : Fin 2, Finset.univ.erase k = {j} := by
        fin_cases k
        · exact ⟨1, by decide⟩
        · exact ⟨0, by decide⟩
      rcases hcard1 with ⟨j, hj⟩
      rw [hj]
      have hlj : (![1, 1] : Fin 2 → ℝ) j = 1 := by fin_cases j <;> rfl
      have hsj : (![0, 0] : Fin 2 → ℝ) j = 0 := by fin_cases j <;> rfl
      dsimp only
      have hsum_eq : (∑ i ∈ ({j} : Finset (Fin 2)), (![1, 1] : Fin 2 → ℝ) i) = 1 := by
        rw [Finset.sum_singleton, hlj]
      have hnot1 : ¬((∑ i ∈ ({j} : Finset (Fin 2)), (![1, 1] : Fin 2 → ℝ) i) + 1 ≤
          ((2 : ℕ) : ℝ) * (1 / 2 : ℝ)) := by
        rw [hsum_eq]; norm_num
      have hnot2 : ¬(((2 : ℕ) : ℝ) * (1 / 2 : ℝ) < 1) := by norm_num
      have hviol : (({j} : Finset (Fin 2)).image (![0, 0] : Fin 2 → ℝ)).filter (fun u =>
          ((2 : ℕ) : ℝ) * (1 / 2 : ℝ) <
            (∑ i ∈ ({j} : Finset (Fin 2)).filter (fun j' => (![0, 0] : Fin 2 → ℝ) j' ≤ u),
              (![1, 1] : Fin 2 → ℝ) i) + 1) = {0} := by
        rw [Finset.image_singleton, hsj]
        ext u
        simp only [Finset.mem_filter, Finset.mem_singleton]
        constructor
        · exact fun h => h.1
        · intro hu; subst hu
          refine ⟨rfl, ?_⟩
          have hf : ({j} : Finset (Fin 2)).filter (fun j' => (![0, 0] : Fin 2 → ℝ) j' ≤ 0) = {j} := by
            ext x; simp only [Finset.mem_filter, Finset.mem_singleton]
            exact ⟨fun h => h.1, fun hx => ⟨hx, by rw [hx, hsj]⟩⟩
          rw [hf, hsum_eq]; norm_num
      simp only [hnot1, hnot2, ↓reduceIte, hviol, Finset.singleton_nonempty, ↓reduceDIte,
        Finset.min'_singleton]
    rw [Fin.sum_univ_two, hcal_rc 0, hcal_rc 1]
    simp [crcEvalNonStrictLe]
    norm_num

theorem scrc_i_dkw_event_reduction {Ω : ℕ}
    (P F_cov L_cond L_crc : Fin Ω → ℝ)
    (A G : Fin Ω → Prop) [DecidablePred A] [DecidablePred G]
    (α B δ ξ_lcb : ℝ)
    (hP : p8IsProbDist P)
    (hB : 0 ≤ B) (hδ : 0 ≤ δ) (hξ : 0 < ξ_lcb) (hα_bd : B * δ ≤ α)
    (hF_nn : ∀ ω : Fin Ω, 0 ≤ F_cov ω)
    (hL_nn : ∀ ω : Fin Ω, 0 ≤ L_cond ω)
    (hL_crc_nn : ∀ ω : Fin Ω, 0 ≤ L_crc ω)
    (hSel_le_B : ∀ ω : Fin Ω, A ω → L_cond ω ≤ B * F_cov ω)
    (hAG_cov : ∀ ω : Fin Ω, A ω → G ω → ξ_lcb ≤ F_cov ω)
    (hAG_le_crc : ∀ ω : Fin Ω, A ω → G ω → L_cond ω ≤ L_crc ω)
    (hGc : (∑ ω : Fin Ω, if ¬ G ω then P ω else 0) ≤ δ)
    (hCRC : (∑ ω : Fin Ω, P ω * L_crc ω) ≤ max 0 ((α - B * δ) * ξ_lcb)) :
    (∑ ω : Fin Ω, P ω * (if A ω then L_cond ω / F_cov ω else 0)) ≤ α := by
  have _ : 0 ≤ δ := hδ
  have hpt : ∀ ω : Fin Ω,
      P ω * (if A ω then L_cond ω / F_cov ω else 0) ≤
        P ω * L_crc ω / ξ_lcb + B * (if ¬ G ω then P ω else 0) := by
    intro ω
    have hPω := hP.1 ω
    have hcrc_nn : 0 ≤ P ω * L_crc ω / ξ_lcb :=
      div_nonneg (mul_nonneg hPω (hL_crc_nn ω)) hξ.le
    by_cases hA : A ω
    · simp only [hA, ↓reduceIte]
      by_cases hG : G ω
      · simp only [hG, not_true_eq_false, ↓reduceIte, mul_zero, add_zero]
        have hF_ge := hAG_cov ω hA hG
        have hF_pos : 0 < F_cov ω := lt_of_lt_of_le hξ hF_ge
        have hdiv1 : L_cond ω / F_cov ω ≤ L_cond ω / ξ_lcb :=
          div_le_div_of_nonneg_left (hL_nn ω) hξ hF_ge
        have hdiv2 : L_cond ω / ξ_lcb ≤ L_crc ω / ξ_lcb :=
          div_le_div_of_nonneg_right (hAG_le_crc ω hA hG) hξ.le
        have hle := mul_le_mul_of_nonneg_left (hdiv1.trans hdiv2) hPω
        linarith [mul_div_assoc (P ω) (L_crc ω) ξ_lcb]
      · simp only [hG, not_false_eq_true, ↓reduceIte]
        have hsel_le : L_cond ω / F_cov ω ≤ B := by
          rcases eq_or_lt_of_le (hF_nn ω) with hF0 | hFpos
          · rw [← hF0, div_zero]; exact hB
          · exact (div_le_iff₀ hFpos).mpr (hSel_le_B ω hA)
        have hmul : P ω * (L_cond ω / F_cov ω) ≤ P ω * B :=
          mul_le_mul_of_nonneg_left hsel_le hPω
        linarith
    · simp only [hA, ↓reduceIte, mul_zero]
      have hB_nn : 0 ≤ B * (if ¬ G ω then P ω else 0) := by
        by_cases hG : G ω
        · simp [hG]
        · simp only [hG, not_false_eq_true, ↓reduceIte]
          exact mul_nonneg hB hPω
      linarith
  have hsum := Finset.sum_le_sum fun ω (_ : ω ∈ Finset.univ) => hpt ω
  rw [Finset.sum_add_distrib, ← p8_sum_div, ← Finset.mul_sum] at hsum
  have hmax_eq : max 0 ((α - B * δ) * ξ_lcb) = (α - B * δ) * ξ_lcb :=
    max_eq_right (mul_nonneg (by linarith) hξ.le)
  rw [hmax_eq] at hCRC
  have hterm1 : (∑ ω : Fin Ω, P ω * L_crc ω) / ξ_lcb ≤ α - B * δ := by
    rw [div_le_iff₀ hξ]; exact hCRC
  have hterm2 : B * (∑ ω : Fin Ω, if ¬ G ω then P ω else 0) ≤ B * δ :=
    mul_le_mul_of_nonneg_left hGc hB
  linarith

theorem scrc_pac_rcps_event_reduction {Ω K : ℕ}
    (P : Fin Ω → ℝ) (R_sel : Fin K → ℝ)
    (N : Fin Ω → Fin K → ℕ) (UCB : Fin Ω → Fin K → ℝ)
    (sel : Fin Ω → Option (Fin K)) (α δ : ℝ)
    (hP : p8IsProbDist P) (hα : 0 ≤ α) (hδ : 0 ≤ δ)
    (hgrid : ∀ k : Fin K,
      (∑ ω : Fin Ω, if N ω k ≥ 1 ∧ UCB ω k < R_sel k then P ω else 0) ≤ δ / (K : ℝ))
    (hsel : ∀ (ω : Fin Ω) (k : Fin K), sel ω = some k → N ω k ≥ 1 ∧ UCB ω k ≤ α) :
    (∀ ω : Fin Ω, (∀ k : Fin K, N ω k ≥ 1 → R_sel k ≤ UCB ω k) →
      (match sel ω with | none => (0 : ℝ) | some k => R_sel k) ≤ α) ∧
    1 - δ ≤ ∑ ω : Fin Ω,
      if (match sel ω with | none => (0 : ℝ) | some k => R_sel k) ≤ α then P ω else 0 := by
  have hdet : ∀ ω : Fin Ω, (∀ k : Fin K, N ω k ≥ 1 → R_sel k ≤ UCB ω k) →
      (match sel ω with | none => (0 : ℝ) | some k => R_sel k) ≤ α := by
    intro ω hgood
    cases hsel_eq : sel ω with
    | none => exact hα
    | some k =>
      have hk := hsel ω k hsel_eq
      exact (hgood k hk.1).trans hk.2
  refine ⟨hdet, ?_⟩
  set risk : Fin Ω → ℝ := fun ω => match sel ω with | none => (0 : ℝ) | some k => R_sel k
  have hbad_le : ∀ ω : Fin Ω,
      (if ¬ risk ω ≤ α then P ω else 0) ≤
        ∑ k : Fin K, (if N ω k ≥ 1 ∧ UCB ω k < R_sel k then P ω else 0) := by
    intro ω
    by_cases hbad : ¬ risk ω ≤ α
    · simp only [hbad]
      have hex : ∃ k : Fin K, N ω k ≥ 1 ∧ UCB ω k < R_sel k := by
        by_contra hnone
        push Not at hnone
        exact hbad (hdet ω hnone)
      rcases hex with ⟨k₀, hk₀⟩
      calc P ω = (if N ω k₀ ≥ 1 ∧ UCB ω k₀ < R_sel k₀ then P ω else 0) := by simp [hk₀]
        _ ≤ ∑ k : Fin K, (if N ω k ≥ 1 ∧ UCB ω k < R_sel k then P ω else 0) :=
            Finset.single_le_sum
              (f := fun k : Fin K => if N ω k ≥ 1 ∧ UCB ω k < R_sel k then P ω else 0)
              (fun k _ => by split_ifs <;> [exact hP.1 ω; exact le_rfl]) (Finset.mem_univ k₀)
    · simp only [hbad, ite_false]
      exact Finset.sum_nonneg fun k _ => by split_ifs <;> [exact hP.1 ω; exact le_rfl]
  have hbad_sum : (∑ ω : Fin Ω, if ¬ risk ω ≤ α then P ω else 0) ≤ δ := by
    calc (∑ ω : Fin Ω, if ¬ risk ω ≤ α then P ω else 0)
        ≤ ∑ ω : Fin Ω, ∑ k : Fin K, (if N ω k ≥ 1 ∧ UCB ω k < R_sel k then P ω else 0) :=
          Finset.sum_le_sum fun ω _ => hbad_le ω
      _ = ∑ k : Fin K, ∑ ω : Fin Ω, (if N ω k ≥ 1 ∧ UCB ω k < R_sel k then P ω else 0) :=
          Finset.sum_comm
      _ ≤ ∑ _k : Fin K, (δ / (K : ℝ)) := Finset.sum_le_sum fun k _ => hgrid k
      _ = (K : ℝ) * (δ / (K : ℝ)) := by simp
      _ ≤ δ := by
        by_cases hK : K = 0
        · subst hK; simp [hδ]
        · have hKpos : (K : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hK
          rw [mul_div_cancel₀ δ hKpos]
  have hpart : (∑ ω : Fin Ω, if risk ω ≤ α then P ω else 0) +
      (∑ ω : Fin Ω, if ¬ risk ω ≤ α then P ω else 0) = 1 := by
    rw [← Finset.sum_add_distrib]
    have heq : ∀ ω : Fin Ω,
        (if risk ω ≤ α then P ω else 0) + (if ¬ risk ω ≤ α then P ω else 0) = P ω := fun ω => by
      by_cases h : risk ω ≤ α <;> simp [h]
    rw [Finset.sum_congr rfl fun ω _ => heq ω, hP.2]
  linarith

theorem scrc_pac_dkw_layer_cake_and_ratio (M : ℕ) (hM : 0 < M)
    (B L ε_f ε_L α num den num_hat den_hat : ℝ)
    (G G_hat : Fin M → ℝ)
    (hB : 0 < B) (hL0 : 0 ≤ L) (hLB : L ≤ B)
    (hG_dkw : ∀ m : Fin M, G m - G_hat m ≤ ε_L)
    (hnum_nn : 0 ≤ num)
    (hnum_le : num ≤ (B / (M : ℝ)) * ∑ m : Fin M, G m)
    (hnum_hat : num_hat = (B / (M : ℝ)) * ∑ m : Fin M, G_hat m)
    (hden_dkw : den_hat - den ≤ ε_f)
    (hden_pos : 0 < den_hat - ε_f)
    (hratio : (num_hat + B * ε_L) / (den_hat - ε_f) ≤ α) :
    L ≤ (B / (M : ℝ)) * ∑ m : Fin M, (if ((m : ℕ) : ℝ) * B / (M : ℝ) < L then (1 : ℝ) else 0) ∧
    (B / (M : ℝ)) * ∑ m : Fin M, (if ((m : ℕ) : ℝ) * B / (M : ℝ) < L then (1 : ℝ) else 0) =
      (B / (M : ℝ)) * (Nat.ceil ((M : ℝ) * L / B) : ℝ) ∧
    num ≤ num_hat + B * ε_L ∧
    num / den ≤ α := by
  have _ : 0 ≤ L := hL0
  have hM_pos : (0 : ℝ) < (M : ℝ) := by exact_mod_cast hM
  set k : ℕ := Nat.ceil ((M : ℝ) * L / B)
  have hk_le_M : k ≤ M := by
    refine Nat.ceil_le.mpr ?_
    rw [div_le_iff₀ hB]
    exact mul_le_mul_of_nonneg_left hLB hM_pos.le
  have hiff : ∀ m : Fin M, (((m : ℕ) : ℝ) * B / (M : ℝ) < L) ↔ (m : ℕ) < k := by
    intro m
    rw [Nat.lt_ceil, div_lt_iff₀ hM_pos, lt_div_iff₀ hB]
    constructor <;> intro h <;> linarith
  have hsum_eq : (∑ m : Fin M, (if ((m : ℕ) : ℝ) * B / (M : ℝ) < L then (1 : ℝ) else 0)) = (k : ℝ) := by
    have hcongr : ∑ m : Fin M, (if ((m : ℕ) : ℝ) * B / (M : ℝ) < L then (1 : ℝ) else 0) =
        ∑ m : Fin M, (if (m : ℕ) < k then (1 : ℝ) else 0) :=
      Finset.sum_congr rfl fun m _ => by simp [hiff m]
    rw [hcongr, Finset.sum_boole]
    have hcard : (Finset.univ.filter (fun m : Fin M => (m : ℕ) < k)).card = k := by
      have hbij : (Finset.univ.filter (fun m : Fin M => (m : ℕ) < k)).card = (Finset.range k).card := by
        refine Finset.card_bij (fun m _ => (m : ℕ)) ?_ ?_ ?_
        · intro m hm; exact Finset.mem_range.mpr (Finset.mem_filter.mp hm).2
        · intro m₁ _ m₂ _ h; exact Fin.ext h
        · intro j hj
          have hjk : j < k := Finset.mem_range.mp hj
          exact ⟨⟨j, lt_of_lt_of_le hjk hk_le_M⟩, Finset.mem_filter.mpr ⟨Finset.mem_univ _, hjk⟩, rfl⟩
      rw [hbij, Finset.card_range]
    exact_mod_cast hcard
  have hlayer_eq : (B / (M : ℝ)) * ∑ m : Fin M, (if ((m : ℕ) : ℝ) * B / (M : ℝ) < L then (1 : ℝ) else 0) =
      (B / (M : ℝ)) * (k : ℝ) := by rw [hsum_eq]
  have hL_le : L ≤ (B / (M : ℝ)) * (k : ℝ) := by
    have hceil : (M : ℝ) * L / B ≤ (k : ℝ) := Nat.le_ceil _
    have hmul := mul_le_mul_of_nonneg_left hceil (div_nonneg hB.le hM_pos.le)
    have hsimp : (B / (M : ℝ)) * ((M : ℝ) * L / B) = L := by
      field_simp [hB.ne', hM_pos.ne']
    linarith
  have hnum_bound : num ≤ num_hat + B * ε_L := by
    have hG_sum : ∑ m : Fin M, G m ≤ (∑ m : Fin M, G_hat m) + (M : ℝ) * ε_L := by
      have h1 : ∑ m : Fin M, G m ≤ ∑ m : Fin M, (G_hat m + ε_L) :=
        Finset.sum_le_sum fun m _ => by linarith [hG_dkw m]
      rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at h1
      exact h1
    have hmul := mul_le_mul_of_nonneg_left hG_sum (div_nonneg hB.le hM_pos.le)
    have hBM : (B / (M : ℝ)) * ((M : ℝ) * ε_L) = B * ε_L := by field_simp [hM_pos.ne']
    rw [mul_add, ← hnum_hat, hBM] at hmul
    exact hnum_le.trans hmul
  have hden_ge : den_hat - ε_f ≤ den := by linarith
  have hratio_le : num / den ≤ α := by
    have h1 : num / den ≤ num / (den_hat - ε_f) := div_le_div_of_nonneg_left hnum_nn hden_pos hden_ge
    have h2 : num / (den_hat - ε_f) ≤ (num_hat + B * ε_L) / (den_hat - ε_f) :=
      div_le_div_of_nonneg_right hnum_bound hden_pos.le
    exact (h1.trans h2).trans hratio
  exact ⟨hlayer_eq ▸ hL_le, hlayer_eq, hnum_bound, hratio_le⟩

theorem oracle_selective_risk_impossibility {Ω : ℕ}
    (P A L : Fin Ω → ℝ) (ξ α : ℝ)
    (hP : p8IsProbDist P)
    (hA0 : ∀ ω : Fin Ω, 0 ≤ A ω) (hA1 : ∀ ω : Fin Ω, A ω ≤ 1)
    (hL0 : ∀ ω : Fin Ω, 0 ≤ L ω) (hL1 : ∀ ω : Fin Ω, L ω ≤ 1)
    (hξ0 : 0 < ξ) (hcov : ξ ≤ ∑ ω : Fin Ω, P ω * A ω) :
    max 0 (1 - (1 - ∑ ω : Fin Ω, P ω * L ω) / ξ) ≤
      (∑ ω : Fin Ω, P ω * A ω * L ω) / (∑ ω : Fin Ω, P ω * A ω) ∧
    (1 - (1 - α) * ξ < ∑ ω : Fin Ω, P ω * L ω →
      α < (∑ ω : Fin Ω, P ω * A ω * L ω) / (∑ ω : Fin Ω, P ω * A ω)) := by
  set p_err := ∑ ω : Fin Ω, P ω * L ω
  set c := ∑ ω : Fin Ω, P ω * A ω
  set joint := ∑ ω : Fin Ω, P ω * A ω * L ω
  have hc_pos : 0 < c := lt_of_lt_of_le hξ0 hcov
  have hp_le1 : p_err ≤ 1 := by
    calc p_err = ∑ ω : Fin Ω, P ω * L ω := rfl
      _ ≤ ∑ ω : Fin Ω, P ω * 1 := Finset.sum_le_sum fun ω _ => mul_le_mul_of_nonneg_left (hL1 ω) (hP.1 ω)
      _ = 1 := by simp [hP.2]
  have hjoint_nn : 0 ≤ joint :=
    Finset.sum_nonneg fun ω _ => mul_nonneg (mul_nonneg (hP.1 ω) (hA0 ω)) (hL0 ω)
  have hjoint_ge : c + p_err - 1 ≤ joint := by
    have hpt : ∀ ω : Fin Ω, P ω * A ω + P ω * L ω - P ω ≤ P ω * A ω * L ω := fun ω => by
      have hprod : 0 ≤ P ω * ((1 - A ω) * (1 - L ω)) :=
        mul_nonneg (hP.1 ω) (mul_nonneg (by linarith [hA1 ω]) (by linarith [hL1 ω]))
      linarith
    have hsum := Finset.sum_le_sum fun ω (_ : ω ∈ Finset.univ) => hpt ω
    rw [Finset.sum_sub_distrib, Finset.sum_add_distrib, hP.2] at hsum
    exact hsum
  have hR_nn : 0 ≤ joint / c := div_nonneg hjoint_nn hc_pos.le
  have hR_ge_c : 1 - (1 - p_err) / c ≤ joint / c := by
    have h1 : 1 - (1 - p_err) / c = (c + p_err - 1) / c := by field_simp [hc_pos.ne']; ring
    rw [h1]
    exact div_le_div_of_nonneg_right hjoint_ge hc_pos.le
  have hmono : (1 - p_err) / c ≤ (1 - p_err) / ξ :=
    div_le_div_of_nonneg_left (by linarith) hξ0 hcov
  have hfloor : max 0 (1 - (1 - p_err) / ξ) ≤ joint / c :=
    max_le hR_nn (by linarith)
  refine ⟨hfloor, ?_⟩
  intro himp
  have hα_lt : α < 1 - (1 - p_err) / ξ := by
    have h1 : (1 - p_err) / ξ < 1 - α := (div_lt_iff₀ hξ0).mpr (by linarith)
    linarith
  exact lt_of_lt_of_le hα_lt ((le_max_right _ _).trans hfloor)
